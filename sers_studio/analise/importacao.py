"""Importação de lotes de espectros: leitores, fontes, molde de nome e ficha do lote.

Formatos
  · texto de duas colunas (.txt/.csv/.dat/.tsv), separador tab, vírgula, ponto e vírgula ou
    espaço; vírgula decimal detectada; linhas de cabeçalho ignoradas (e guardadas);
  · CSV multicoluna: um eixo + N espectros (nomes do cabeçalho, se houver);
  · JCAMP-DX 4.24/5: ##XYDATA=(X++(Y..Y)) em AFFN ou ASDF (SQZ/DIF/DUP) e ##XYPOINTS=(XY..XY);
  · opcionais: Renishaw .wdf (pacote ``renishawWiRE``) e Princeton .spe (leitor próprio,
    SPE 2.x com calibração do cabeçalho; SPE 3.0 sem eixo → índice de pixel).

Fontes: pasta, .zip ou lista de arquivos. Cada espectro guarda origem e SHA-256 do arquivo.
"""
from __future__ import annotations

import hashlib
import io
import re
import struct
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..nucleo.parametros import Parametro, Procedencia, ficha

EXTENSOES_TEXTO = {".txt", ".csv", ".dat", ".tsv", ".asc", ".prn"}
EXTENSOES_JCAMP = {".jdx", ".dx", ".jcamp", ".jcm"}
EXTENSOES = EXTENSOES_TEXTO | EXTENSOES_JCAMP | {".wdf", ".spe"}


class ErroImportacao(Exception):
    """Erro de leitura com mensagem para o usuário."""


@dataclass
class Espectro:
    nome: str
    x: np.ndarray
    y: np.ndarray
    origem: str = ""                 # caminho do arquivo (ou "zip!membro")
    sha256: str = ""
    formato: str = ""
    cabecalho: dict = field(default_factory=dict)


# ====================================================================== texto
_NUM = re.compile(r"^[+-]?(\d+([.,]\d*)?|[.,]\d+)([eE][+-]?\d+)?$")


def _separador(linhas: list[str]) -> str:
    amostra = [l for l in linhas if l.strip()][:200]
    texto = "\n".join(amostra)
    if "\t" in texto:
        return "\t"
    if ";" in texto:
        return ";"
    # vírgula como separador só se cada linha numérica tiver o mesmo nº de vírgulas e houver ponto
    # ou se não houver espaços entre números
    linhas_num = [l for l in amostra if re.search(r"\d", l)]
    if linhas_num and all("," in l for l in linhas_num):
        if all(re.search(r"\d\s+[+-]?\d", l.strip()) is None for l in linhas_num):
            return ","
    return " "


def _decimal_virgula(linhas: list[str], sep: str) -> bool:
    if sep == ",":
        return False
    for l in linhas[:200]:
        if re.search(r"\d,\d", l):
            return True
    return False


def _campos(l: str, sep: str) -> list[str]:
    return l.strip().split() if sep == " " else [c.strip() for c in l.strip().split(sep)]


def ler_texto(texto: str, nome: str = "espectro") -> list[Espectro]:
    """Lê texto de duas colunas ou multicoluna. Devolve um Espectro por coluna de intensidade."""
    linhas = texto.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    sep = _separador(linhas)
    dec_virg = _decimal_virgula(linhas, sep)
    cab, dados, nomes_col = [], [], None
    for l in linhas:
        s = l.strip()
        if not s:
            continue
        cs = [c for c in _campos(s, sep) if c != ""]
        if dec_virg:
            cs = [c.replace(",", ".") for c in cs]
        if cs and all(_NUM.match(c) for c in cs) and len(cs) >= 2:
            dados.append([float(c) for c in cs])
        else:
            if not dados:
                cab.append(s)
                if len(cs) >= 2 and not s.startswith("#"):
                    nomes_col = cs
            # linhas não numéricas depois dos dados (rodapé) são ignoradas
    if not dados:
        raise ErroImportacao(f"{nome}: nenhuma linha numérica com duas colunas ou mais")
    ncol = max(len(d) for d in dados)
    dados = [d for d in dados if len(d) == ncol]
    a = np.asarray(dados, float)
    x = a[:, 0]
    ordem = np.argsort(x, kind="stable")
    if not np.all(ordem == np.arange(len(x))):
        a = a[ordem]
        x = a[:, 0]
    meta = {"separador": {"\t": "tab", ";": "ponto e vírgula", ",": "vírgula", " ": "espaço"}[sep],
            "decimal": "vírgula" if dec_virg else "ponto", "linhas_cabecalho": cab[:20]}
    if ncol == 2:
        return [Espectro(nome, x, a[:, 1], formato="texto 2 colunas", cabecalho=meta)]
    out = []
    for j in range(1, ncol):
        nj = nomes_col[j] if nomes_col and len(nomes_col) == ncol else f"{nome}_col{j}"
        out.append(Espectro(nj, x, a[:, j].copy(), formato="texto multicoluna", cabecalho=dict(meta, coluna=j)))
    return out


# ====================================================================== JCAMP-DX
_SQZ = {"@": 0, **{c: i + 1 for i, c in enumerate("ABCDEFGHI")}, **{c: -(i + 1) for i, c in enumerate("abcdefghi")}}
_DIF = {"%": 0, **{c: i + 1 for i, c in enumerate("JKLMNOPQR")}, **{c: -(i + 1) for i, c in enumerate("jklmnopqr")}}
_DUP = {**{c: i + 1 for i, c in enumerate("STUVWXYZ")}, "s": 9}


def _asdf_tokens(linha: str):
    """Tokens (tipo, texto) de uma linha ASDF/AFFN: tipo ∈ {abs, dif, dup}."""
    toks, i, n = [], 0, len(linha)
    while i < n:
        c = linha[i]
        if c in " \t,":
            i += 1
            continue
        if c in "+-" or c.isdigit() or c == ".":
            j = i + 1
            while j < n and (linha[j].isdigit() or linha[j] == "." or
                             (linha[j] in "eE" and j + 1 < n and (linha[j + 1].isdigit() or linha[j + 1] in "+-"))
                             or (linha[j] in "+-" and linha[j - 1] in "eE")):
                j += 1
            toks.append(("abs", linha[i:j]))
            i = j
            continue
        for tabela, tipo in ((_SQZ, "abs"), (_DIF, "dif"), (_DUP, "dup")):
            if c in tabela:
                j = i + 1
                while j < n and linha[j].isdigit():
                    j += 1
                toks.append((tipo, str(tabela[c]) + linha[i + 1:j] if tabela[c] >= 0 else
                             "-" + str(-tabela[c]) + linha[i + 1:j]))
                i = j
                break
        else:
            i += 1          # caractere desconhecido (comentário $$ já removido)
    return toks


def _asdf_linha(linha: str):
    """Decodifica uma linha (X++(Y..Y)) → (x, [y...], terminou_em_dif)."""
    toks = _asdf_tokens(linha)
    if not toks:
        return None, [], False
    x = float(toks[0][1])
    ys, ultimo_dif, ultimo_val = [], False, None
    for tipo, t in toks[1:]:
        if tipo == "abs":
            v = float(t)
            ys.append(v)
            ultimo_dif, ultimo_val = False, v
        elif tipo == "dif":
            v = ys[-1] + float(t)
            ys.append(v)
            ultimo_dif, ultimo_val = True, float(t)
        else:  # dup: repete o último token (valor ou diferença) mais n−1 vezes
            for _ in range(int(t) - 1):
                ys.append(ys[-1] + ultimo_val if ultimo_dif else ys[-1])
    return x, ys, ultimo_dif


def ler_jcamp(texto: str, nome: str = "espectro") -> list[Espectro]:
    ldr, blocos, atual = {}, [], None
    for bruta in texto.replace("\r", "").split("\n"):
        l = bruta.split("$$")[0].rstrip()
        if l.startswith("##"):
            k, _, v = l[2:].partition("=")
            k = re.sub(r"[\s\-/_]", "", k).upper()
            v = v.strip()
            if k in ("XYDATA", "XYPOINTS", "PEAKTABLE"):
                atual = {"tipo": k, "forma": v.replace(" ", "").upper(), "linhas": []}
                blocos.append(atual)
            else:
                atual = None if k != "END" else None
                ldr[k] = v
        elif atual is not None and l.strip():
            atual["linhas"].append(l)
    if not blocos:
        raise ErroImportacao(f"{nome}: JCAMP sem ##XYDATA nem ##XYPOINTS")
    f = lambda k, d=None: float(ldr[k]) if k in ldr and ldr[k] not in ("", "?") else d
    xf, yf = f("XFACTOR", 1.0), f("YFACTOR", 1.0)
    b = blocos[0]
    if b["tipo"] == "XYDATA" and "X++" in b["forma"]:
        ys, prev_dif = [], False
        for l in b["linhas"]:
            x0, yl, dif = _asdf_linha(l)
            if x0 is None:
                continue
            if prev_dif and ys and yl:
                yl = yl[1:]     # verificação de Y: 1º valor repete o último da linha anterior
            ys.extend(yl)
            prev_dif = dif
        y = np.asarray(ys, float) * yf
        n = int(f("NPOINTS", len(y)))
        y = y[:n]
        x0, x1 = f("FIRSTX"), f("LASTX")
        if x0 is None or x1 is None:
            raise ErroImportacao(f"{nome}: JCAMP sem ##FIRSTX/##LASTX")
        x = np.linspace(x0, x1, len(y))
    else:
        nums = []
        for l in b["linhas"]:
            nums.extend(float(t) for t in re.split(r"[\s,;]+", l.strip()) if t)
        a = np.asarray(nums, float).reshape(-1, 2)
        x, y = a[:, 0] * xf, a[:, 1] * yf
    o = np.argsort(x, kind="stable")
    meta = {k.lower(): v for k, v in ldr.items() if k in ("TITLE", "XUNITS", "YUNITS", "DATATYPE", "JCAMPDX", "ORIGIN",
                                                          "OWNER", "LONGDATE", "DATE")}
    meta["forma"] = b["forma"]
    titulo = ldr.get("TITLE", "").strip()
    return [Espectro(titulo or nome if not nome else nome, x[o], y[o], formato="JCAMP-DX", cabecalho=meta)]


# ====================================================================== binários opcionais
def ler_wdf(caminho: str, nome: str) -> list[Espectro]:
    try:
        from renishawWiRE import WDFReader
    except ImportError as e:
        raise ErroImportacao("Para abrir arquivos Renishaw .wdf instale o pacote opcional: "
                             "pip install renishawWiRE (no venv do SERS-Studio).") from e
    r = WDFReader(caminho)
    x = np.asarray(r.xdata, float)
    S = np.asarray(r.spectra, float)
    S = S.reshape(-1, S.shape[-1])
    o = np.argsort(x)
    return [Espectro(nome if len(S) == 1 else f"{nome}_{i + 1}", x[o], s[o], formato="Renishaw WDF",
                     cabecalho={"laser_nm": getattr(r, "laser_length", None)}) for i, s in enumerate(S)]


_SPE_TIPOS = {0: "<f4", 1: "<i4", 2: "<i2", 3: "<u2", 5: "<f8", 6: "<u1", 8: "<u4"}


def ler_spe(dados: bytes, nome: str) -> list[Espectro]:
    """Princeton SPE 2.x (eixo pelo polinômio de calibração do cabeçalho) e 3.0 (sem eixo)."""
    if len(dados) < 4100:
        raise ErroImportacao(f"{nome}: arquivo .spe curto demais")
    xdim = struct.unpack_from("<H", dados, 42)[0]
    tipo = struct.unpack_from("<h", dados, 108)[0]
    ydim = struct.unpack_from("<H", dados, 656)[0]
    nfr = struct.unpack_from("<i", dados, 1446)[0]
    versao = struct.unpack_from("<f", dados, 1992)[0]
    if tipo not in _SPE_TIPOS:
        raise ErroImportacao(f"{nome}: tipo de dado SPE {tipo} não suportado")
    dt = np.dtype(_SPE_TIPOS[tipo])
    n = xdim * max(ydim, 1) * max(nfr, 1)
    arr = np.frombuffer(dados, dt, count=n, offset=4100).astype(float).reshape(max(nfr, 1), max(ydim, 1), xdim)
    pix = np.arange(xdim, dtype=float)
    x, unidade = pix, "pixel"
    if versao < 3.0:
        ordem = dados[3101]
        coef = struct.unpack_from("<6d", dados, 3263)
        if 0 < ordem <= 5 and any(coef):
            x = sum(coef[k] * (pix + 1) ** k for k in range(ordem + 1))
            unidade = "calibração do cabeçalho"
    out = []
    S = arr.reshape(-1, xdim)
    for i, s in enumerate(S):
        out.append(Espectro(nome if len(S) == 1 else f"{nome}_{i + 1}", x, s, formato=f"Princeton SPE {versao:.1f}",
                            cabecalho={"eixo": unidade}))
    return out


# ====================================================================== arquivo / fonte
def ler_bytes(dados: bytes, nome_arquivo: str, origem: str = "") -> list[Espectro]:
    ext = Path(nome_arquivo).suffix.lower()
    stem = Path(nome_arquivo).stem
    h = hashlib.sha256(dados).hexdigest()
    if ext == ".wdf":
        if not origem or "!" in origem:
            import tempfile
            with tempfile.NamedTemporaryFile(suffix=".wdf", delete=False) as t:
                t.write(dados)
                caminho = t.name
        else:
            caminho = origem
        esp = ler_wdf(caminho, stem)
    elif ext == ".spe":
        esp = ler_spe(dados, stem)
    else:
        txt = dados.decode("utf-8", errors="replace")
        if ext in EXTENSOES_JCAMP or txt.lstrip().startswith("##"):
            esp = ler_jcamp(txt, stem)
        else:
            esp = ler_texto(txt, stem)
    for e in esp:
        e.origem, e.sha256 = origem or nome_arquivo, h
    return esp


def ler_arquivo(caminho) -> list[Espectro]:
    p = Path(caminho)
    return ler_bytes(p.read_bytes(), p.name, str(p))


def _membros_zip(z: zipfile.ZipFile):
    for n in sorted(z.namelist()):
        if n.endswith("/") or "__MACOSX" in n or Path(n).name.startswith("."):
            continue
        if Path(n).suffix.lower() in EXTENSOES:
            yield n


def listar_fonte(fonte) -> list[tuple[str, str]]:
    """[(rótulo, origem)] dos arquivos de uma fonte (pasta, .zip ou lista)."""
    if isinstance(fonte, (list, tuple)):
        return [(Path(f).name, str(f)) for f in fonte]
    p = Path(fonte)
    if p.is_dir():
        return [(f.name, str(f)) for f in sorted(p.iterdir()) if f.is_file() and f.suffix.lower() in EXTENSOES]
    if p.suffix.lower() == ".zip":
        with zipfile.ZipFile(p) as z:
            return [(Path(n).name, f"{p}!{n}") for n in _membros_zip(z)]
    return [(p.name, str(p))]


@dataclass
class Lote:
    espectros: list[Espectro]
    fonte: str = ""
    erros: list[str] = field(default_factory=list)

    @property
    def nomes(self):
        return [e.nome for e in self.espectros]

    def por_nome(self, nome) -> Espectro:
        for e in self.espectros:
            if e.nome == nome:
                return e
        raise KeyError(nome)

    def arquivos(self) -> list[dict]:
        vistos, out = set(), []
        for e in self.espectros:
            if e.origem not in vistos:
                vistos.add(e.origem)
                out.append({"origem": e.origem, "sha256": e.sha256})
        return out


def ler_lote(fonte, progresso=None) -> Lote:
    """Lê todos os espectros de uma pasta, .zip ou lista de arquivos (ordem alfabética)."""
    itens = listar_fonte(fonte)
    esp, erros = [], []
    zf = None
    if not isinstance(fonte, (list, tuple)) and Path(fonte).suffix.lower() == ".zip":
        zf = zipfile.ZipFile(fonte)
    try:
        for i, (rot, origem) in enumerate(itens):
            try:
                if zf is not None:
                    membro = origem.split("!", 1)[1]
                    esp.extend(ler_bytes(zf.read(membro), rot, origem))
                else:
                    esp.extend(ler_arquivo(origem))
            except (ErroImportacao, ValueError, OSError) as e:
                erros.append(f"{rot}: {e}")
            if progresso:
                progresso(i + 1, len(itens))
    finally:
        if zf is not None:
            zf.close()
    # nomes repetidos ganham sufixo
    cont = {}
    for e in esp:
        if e.nome in cont:
            cont[e.nome] += 1
            e.nome = f"{e.nome}~{cont[e.nome]}"
        else:
            cont[e.nome] = 1
    return Lote(esp, str(fonte) if not isinstance(fonte, (list, tuple)) else "lista de arquivos", erros)


def sha256_arquivo(origem: str) -> str:
    if "!" in origem and origem.split("!", 1)[0].lower().endswith(".zip"):
        z, m = origem.split("!", 1)
        with zipfile.ZipFile(z) as zf:
            return hashlib.sha256(zf.read(m)).hexdigest()
    return hashlib.sha256(Path(origem).read_bytes()).hexdigest()


# ====================================================================== molde de nome
_DIVISOR_CONC = {"": 1.0, "m": 1e3, "u": 1e6, "µ": 1e6, "μ": 1e6, "n": 1e9, "p": 1e12}   # dividir é exato: 10/1e6 = 1e-5
_TIPOS = {
    "str": r"[^_\-]+",
    "texto": r".+?",
    "alfa": r"[A-Za-z]+",
    "int": r"\d+",
    "float": r"\d+(?:[.,]\d+)?(?:[eE][-+]?\d+)?",
    "conc": r"\d+(?:[.,]\d+)?(?:[eE][-+]?\d+)?[munpµμ]?",
}


class Molde:
    """Leitor de nome de arquivo por molde.

    Sintaxe: ``{campo}`` texto sem '-' nem '_'; ``{campo:int}``, ``{campo:float}``,
    ``{campo:alfa}`` (só letras), ``{campo:texto}`` (qualquer coisa), ``{campo:conc}``
    (número com expoente ou prefixo m/u/n/p, em mol/L quando seguido de ``M``),
    ``{campo:flag=TEXTO}`` (verdadeiro se TEXTO aparece ali); ``[ ... ]`` = trecho opcional.
    Exemplo (lote fwraman):
    ``{vidro:alfa}-{ag:int}AG[-{tratamento:flag=12h}][-{rodamina:flag=Rod}][-{conc_M:conc}M]_{replica:int}``
    """

    def __init__(self, texto: str):
        self.texto = texto
        self.campos: list[tuple[str, str, str]] = []      # (nome, tipo, argumento)
        self.regex = re.compile("^" + self._traduzir(texto) + "$")

    def _traduzir(self, t: str) -> str:
        out, i, prof = [], 0, 0
        while i < len(t):
            c = t[i]
            if c == "{":
                j = t.index("}", i)
                corpo = t[i + 1:j]
                nome, _, tipo = corpo.partition(":")
                nome = nome.strip()
                tipo = tipo.strip() or "str"
                arg = ""
                if tipo.startswith("flag"):
                    _, _, arg = tipo.partition("=")
                    if not arg:
                        raise ValueError(f"molde: flag sem texto em {{{corpo}}} (use flag=TEXTO)")
                    padrao = re.escape(arg)
                    tipo = "flag"
                elif tipo in _TIPOS:
                    padrao = _TIPOS[tipo]
                else:
                    raise ValueError(f"molde: tipo desconhecido '{tipo}' (use {', '.join(_TIPOS)} ou flag=TEXTO)")
                if not re.match(r"^[A-Za-z_]\w*$", nome):
                    raise ValueError(f"molde: nome de campo inválido '{nome}'")
                if any(nome == c[0] for c in self.campos):
                    raise ValueError(f"molde: campo repetido '{nome}'")
                self.campos.append((nome, tipo, arg))
                out.append(f"(?P<{nome}>{padrao})")
                i = j + 1
            elif c == "[":
                out.append("(?:")
                prof += 1
                i += 1
            elif c == "]":
                if prof == 0:
                    raise ValueError("molde: ']' sem '['")
                out.append(")?")
                prof -= 1
                i += 1
            else:
                out.append(re.escape(c))
                i += 1
        if prof:
            raise ValueError("molde: '[' sem ']'")
        return "".join(out)

    def interpretar(self, nome: str) -> dict | None:
        """Metadados do nome, ou None se não casar."""
        m = self.regex.match(nome)
        if not m:
            return None
        d = {"nome": nome}
        for campo, tipo, _ in self.campos:
            v = m.group(campo)
            if tipo == "flag":
                d[campo] = v is not None
            elif v is None:
                d[campo] = None
            elif tipo == "int":
                d[campo] = int(v)
            elif tipo == "float":
                d[campo] = float(v.replace(",", "."))
            elif tipo == "conc":
                mm = re.match(r"^(.*?)([munpµμ]?)$", v)
                d[campo] = float(mm.group(1).replace(",", ".")) / _DIVISOR_CONC[mm.group(2)]
            else:
                d[campo] = v
        return d

    def tabela(self, nomes) -> list[dict]:
        """Uma linha por nome: metadados + 'ok' (False se o nome não casou)."""
        out = []
        for n in nomes:
            d = self.interpretar(n)
            out.append(dict(d, ok=True) if d is not None else {"nome": n, "ok": False})
        return out


MOLDE_FWRAMAN = "{vidro:alfa}-{ag:int}AG[-{tratamento:flag=12h}][-{rodamina:flag=Rod}][-{conc_M:conc}M]_{replica:int}"


def grupo_de(meta: dict, fatores: list[str]) -> tuple:
    return tuple(meta.get(f) for f in fatores)


# ====================================================================== ficha do lote
def ficha_lote_padrao() -> list[Parametro]:
    """Campos da ficha de metadados do lote (editável; vai para o projeto)."""
    E = Procedencia.ESTIMADO
    return [
        ficha("laser_nm", "laser", 0.0, "nm", "Comprimento de onda de excitação.",
              "Converte deslocamento Raman em nm (luminescência) e decide ressonância (SERRS).", E, minimo=0, maximo=2000),
        ficha("potencia_mW", "potência na amostra", 0.0, "mW", "Potência do laser no plano da amostra.",
              "Escala o sinal e o risco de dano/fotodegradação.", E, minimo=0),
        ficha("objetiva", "objetiva", "", "", "Aumento e tipo da objetiva (ex.: 50× LWD).", "", E),
        ficha("NA", "abertura numérica", 0.0, "", "NA da objetiva.", "Define o tamanho do foco e a coleta.", E,
              minimo=0, maximo=1.6),
        ficha("tempo_s", "tempo de integração", 0.0, "s", "Tempo de cada aquisição.", "Sinal ∝ t; ruído ∝ √t.", E,
              minimo=0),
        ficha("acumulacoes", "acumulações", 0, "", "Número de aquisições somadas.", "", E, minimo=0),
        ficha("grade", "grade", "", "linhas/mm", "Rede de difração do espectrógrafo.",
              "Define resolução e janela espectral.", E),
        ficha("analito", "analito", "", "", "Molécula sonda/analito.", "", E),
        ficha("conc_analito", "concentração do analito", "", "M", "Concentração da solução depositada.", "", E),
        ficha("solvente", "solvente", "", "", "Solvente do analito.", "", E),
        ficha("data", "data / sessão", "", "", "Quando o lote foi medido.", "", E),
    ]


@dataclass
class FichaLote:
    campos: list[Parametro]
    notas: dict = field(default_factory=dict)        # chave → como foi inferido

    @classmethod
    def padrao(cls, valores: dict | None = None) -> "FichaLote":
        f = cls(ficha_lote_padrao())
        if valores:
            f.atualizar(valores)
        return f

    def atualizar(self, valores: dict):
        """valores: {chave: valor} ou {chave: {valor, procedencia, fonte/nota}}."""
        idx = {p.chave: i for i, p in enumerate(self.campos)}
        for k, v in valores.items():
            if k not in idx:
                continue
            p = self.campos[idx[k]]
            if isinstance(v, dict):
                nota = v.get("nota", v.get("fonte", p.fonte))
                p = p.com(padrao=v.get("valor", p.padrao), procedencia=v.get("procedencia", p.procedencia), fonte=nota)
                if nota:
                    self.notas[k] = nota
            else:
                p = p.com(padrao=v, procedencia=Procedencia.MEDIDO if v not in ("", 0, 0.0, None) else p.procedencia)
            self.campos[idx[k]] = p

    def valor(self, chave, padrao=None):
        for p in self.campos:
            if p.chave == chave:
                return p.padrao if p.padrao not in ("", None) else padrao
        return padrao

    def campo(self, chave) -> Parametro:
        return next(p for p in self.campos if p.chave == chave)

    def informado(self, chave) -> bool:
        p = self.campo(chave)
        return p.padrao not in ("", None, 0, 0.0)

    def ressalvas(self) -> list[str]:
        out = []
        for p in self.campos:
            if p.procedencia == Procedencia.ESTIMADO and p.padrao not in ("", None, 0, 0.0):
                out.append(f"{p.rotulo} = {p.padrao} {p.unidade}".rstrip() + f" (estimado: {p.fonte or 'sem nota'})")
            elif p.padrao in ("", None, 0, 0.0) and p.chave in ("laser_nm",):
                out.append(f"{p.rotulo} não informado")
        return out

    def para_dict(self) -> dict:
        return {p.chave: {"valor": p.padrao, "procedencia": p.procedencia.value, "nota": p.fonte} for p in self.campos}
