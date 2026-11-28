"""Arquivo de projeto .sersproj: pasta (ou .zip) com projeto.yaml + CSVs de resultados.

projeto.yaml guarda o método completo (receita após edição), a ficha do lote, versões do
programa e das bibliotecas, semente, e caminho + SHA-256 de cada arquivo de entrada.
Reabrir e reanalisar com os mesmos arquivos dá CSVs idênticos byte a byte; trocar uma
escolha e reanalisar mostra o diff dos parâmetros que mudaram.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import platform
import shutil
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .. import __version__
from . import receitas as RC
from . import relatorio as RL
from .analisador import Analise, Resultado
from .importacao import FichaLote, ler_lote, sha256_arquivo

FORMATO = "sersproj/1"


def versoes() -> dict:
    import matplotlib
    import numpy
    import scipy
    return {"sers_studio": __version__, "python": platform.python_version(), "numpy": numpy.__version__,
            "scipy": scipy.__version__, "matplotlib": matplotlib.__version__}


def hash_receita(r: dict) -> str:
    return hashlib.sha256(RC.para_texto(r).encode()).hexdigest()


@dataclass
class Projeto:
    receita: dict
    ficha: FichaLote
    fonte: str
    arquivos: list = field(default_factory=list)       # [{origem, sha256}]
    receita_original: dict | None = None               # para o diff
    versoes: dict = field(default_factory=dict)
    criado: str = ""
    caminho: str = ""

    def para_dict(self) -> dict:
        return {"formato": FORMATO, "criado": self.criado or dt.datetime.now().isoformat(timespec="seconds"),
                "versoes": self.versoes or versoes(), "semente": self.receita.get("semente", 0),
                "fonte": self.fonte, "arquivos": self.arquivos, "receita_hash": hash_receita(self.receita),
                "receita": RC.copia(self.receita),
                "receita_original": RC.copia(self.receita_original or self.receita),
                "ficha_lote": self.ficha.para_dict()}

    def diff(self) -> list:
        return RC.diff(self.receita_original or self.receita, self.receita)

    def conferir_arquivos(self) -> list[str]:
        """Arquivos que sumiram ou mudaram desde que o projeto foi salvo."""
        prob = []
        for a in self.arquivos:
            try:
                h = sha256_arquivo(a["origem"])
            except (OSError, KeyError, zipfile.BadZipFile) as e:
                prob.append(f"{a['origem']}: não encontrado ({e.__class__.__name__})")
                continue
            if h != a["sha256"]:
                prob.append(f"{a['origem']}: conteúdo mudou (SHA-256 diferente)")
        return prob

    def lote(self):
        if self.fonte and self.fonte != "lista de arquivos" and Path(self.fonte).exists():
            return ler_lote(self.fonte)
        return ler_lote([a["origem"] for a in self.arquivos])

    def reanalisar(self, progresso=None) -> Resultado:
        return Analise(self.receita, self.lote(), self.ficha).rodar(progresso)


def salvar(caminho, receita: dict, ficha: FichaLote, resultado: Resultado | None, lote=None,
           receita_original: dict | None = None) -> Path:
    """Grava a pasta .sersproj (ou .sersproj.zip / .zip). Devolve o caminho."""
    caminho = Path(caminho)
    lote = lote if lote is not None else (resultado._lote if resultado is not None else None)
    arquivos = lote.arquivos() if lote is not None else []
    fonte = lote.fonte if lote is not None else ""
    proj = Projeto(RC.copia(receita), ficha, fonte, arquivos, receita_original, versoes())
    zipado = caminho.suffix.lower() == ".zip"
    destino = Path(tempfile.mkdtemp(prefix="sersproj_")) if zipado else caminho
    if not zipado and destino.exists():
        for f in destino.glob("*.csv"):
            f.unlink()
    destino.mkdir(parents=True, exist_ok=True)
    d = proj.para_dict()
    if resultado is not None:
        d["resultados"] = RL.escrever_csvs(resultado, destino)
        d["resumo"] = resumo_numerico(resultado)
    (destino / "projeto.yaml").write_text(yaml.safe_dump(d, allow_unicode=True, sort_keys=False, width=110),
                                          encoding="utf-8")
    if zipado:
        with zipfile.ZipFile(caminho, "w", zipfile.ZIP_DEFLATED) as z:
            for f in sorted(destino.iterdir()):
                z.write(f, f.name)
        shutil.rmtree(destino, ignore_errors=True)
    return caminho


def abrir(caminho) -> Projeto:
    caminho = Path(caminho)
    if caminho.is_file() and caminho.suffix.lower() == ".zip":
        with zipfile.ZipFile(caminho) as z:
            d = yaml.safe_load(z.read("projeto.yaml").decode("utf-8"))
    else:
        d = yaml.safe_load((caminho / "projeto.yaml").read_text(encoding="utf-8"))
    if d.get("formato") != FORMATO:
        raise ValueError(f"formato de projeto desconhecido: {d.get('formato')}")
    RC.validar(d["receita"])
    ficha = FichaLote.padrao()
    ficha.atualizar(d.get("ficha_lote") or {})
    return Projeto(RC.copia(d["receita"]), ficha, d.get("fonte", ""), d.get("arquivos", []),
                   RC.copia(d.get("receita_original") or d["receita"]),
                   d.get("versoes", {}), d.get("criado", ""), str(caminho))


def ler_csv_projeto(caminho, nome) -> bytes:
    caminho = Path(caminho)
    if caminho.is_file():
        with zipfile.ZipFile(caminho) as z:
            return z.read(nome)
    return (caminho / nome).read_bytes()


def resumo_numerico(res: Resultado) -> dict:
    """Números-chave (vão no projeto.yaml para leitura rápida)."""
    L = res.qc_lote
    d = {"n_espectros": len(res.nomes), "offset_mediana": round(L["offset_mediana"], 4),
         "laser_c": round(L["laser_c_mediana"], 4), "discrepantes": sorted(res.discrepantes)}
    if res.testes:
        d["testes_significativos"] = [f"{t['descritor']}: {t['contraste']} (p = {t['p_welch']:.3g})"
                                      for t in res.testes if t["significativo"]]
    for nd, g in res.ganhos.items():
        d[f"ganho_{nd}"] = {"amplitude": round(g["ganho_amplitude"], 4), "razao": round(g["ganho_razao"], 4)}
    return d
