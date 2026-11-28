"""Pré-processamento como pipeline visível.

Cada etapa é um objeto serializável: ``parametros`` (fichas ``Parametro``), ``aplicar(x, y)``,
``explicar()`` (conteúdo do painel "Como foi calculado") e ``diagnostico`` (o que mudou na
última aplicação). Um ``Pipeline`` é uma lista ordenada de etapas que podem ser ligadas,
desligadas e reordenadas.
"""
from __future__ import annotations

import copy

import numpy as np
from scipy import sparse
from scipy.ndimage import grey_opening, uniform_filter1d
from scipy.signal import medfilt, savgol_filter
from scipy.sparse.linalg import spsolve

from ..nucleo.parametros import Parametro, Procedencia, ficha

P_ = Procedencia.PADRAO
trapz = getattr(np, "trapezoid", None) or np.trapz      # NumPy < 2 só tem trapz
FONTE_REL = "raman_analysis.py (relatório Analise_Raman_TGZ)"


def _sel(x, a, b):
    """Janela aberta (a, b) — mesma convenção do script do relatório."""
    return (x > a) & (x < b)


# ====================================================================== algoritmos
def als(y, lam=1e5, p=0.01, niter=15):
    """Mínimos quadrados assimétricos (Eilers & Boelens 2005)."""
    L = len(y)
    D = sparse.diags([1.0, -2.0, 1.0], [0, -1, -2], shape=(L, L - 2))
    DD = lam * D.dot(D.T)
    w = np.ones(L)
    z = y
    for _ in range(int(niter)):
        W = sparse.diags(w, 0, shape=(L, L))
        z = spsolve(sparse.csc_matrix(W + DD), w * y)
        w = p * (y > z) + (1 - p) * (y < z)
    return z


def arpls(y, lam=1e5, razao=1e-6, niter=50):
    """ALS reponderado assimetricamente (Baek et al., Analyst 140 (2015) 250)."""
    L = len(y)
    D = sparse.diags([1.0, -2.0, 1.0], [0, -1, -2], shape=(L, L - 2))
    H = lam * D.dot(D.T)
    w = np.ones(L)
    z = y
    for _ in range(int(niter)):
        W = sparse.diags(w, 0, shape=(L, L))
        z = spsolve(sparse.csc_matrix(W + H), w * y)
        d = y - z
        dn = d[d < 0]
        if len(dn) < 2:
            break
        m, s = dn.mean(), dn.std() + 1e-12
        wt = 1.0 / (1.0 + np.exp(np.clip(2 * (d - (2 * s - m)) / s, -50, 50)))
        if np.linalg.norm(w - wt) / (np.linalg.norm(w) + 1e-12) < razao:
            break
        w = wt
    return z


def snip(y, meia_janela_pts=40, lls=True):
    """SNIP (Ryan et al. 1988; Morháč 1997) com operador log-log-raiz opcional."""
    y = np.asarray(y, float)
    off = min(y.min(), 0.0)
    v = y - off
    if lls:
        v = np.log(np.log(np.sqrt(v + 1) + 1) + 1)
    n = len(v)
    for p in range(1, int(meia_janela_pts) + 1):
        a = v.copy()
        m = 0.5 * (v[:n - 2 * p] + v[2 * p:])
        a[p:n - p] = np.minimum(v[p:n - p], m)
        v = a
    if lls:
        v = (np.exp(np.exp(v) - 1) - 1) ** 2 - 1
    return v + off


def rolling_ball(y, raio_pts=50, suavizar_pts=0):
    """Abertura morfológica com elemento esférico (bola de raio em pontos, altura na escala do sinal)."""
    y = np.asarray(y, float)
    r = max(int(raio_pts), 1)
    t = np.arange(-r, r + 1)
    escala = (np.percentile(y, 95) - np.percentile(y, 5)) or 1.0
    bola = escala * (np.sqrt(np.clip(1 - (t / r) ** 2, 0, None)) - 1)
    z = grey_opening(y, structure=bola)
    if suavizar_pts and suavizar_pts > 1:
        z = uniform_filter1d(z, int(suavizar_pts), mode="nearest")
    return np.minimum(z, y)


def polinomio_ancoras(x, y, ordem=3, janelas=((880, 1050),)):
    sel = np.zeros_like(x, bool)
    for a, b in janelas:
        sel |= _sel(x, a, b)
    if sel.sum() <= ordem:
        raise ValueError("pontos de ancoragem insuficientes para o polinômio")
    xc = x.mean()
    c = np.polyfit(x[sel] - xc, y[sel], int(ordem))
    return np.polyval(c, x - xc)


def despike(y, limiar=10.0, janela=5):
    """Remove picos de 1 pixel acima de limiar × MAD do resíduo da mediana móvel."""
    y = np.array(y, float)
    res = y - medfilt(y, int(janela))
    mad = 1.4826 * np.median(np.abs(res)) + 1e-12
    trocados = []
    for i in np.where(res > limiar * mad)[0]:
        if 2 <= i < len(y) - 2 and res[i - 1] < limiar * mad and res[i + 1] < limiar * mad:
            y[i] = np.median(y[i - 2:i + 3])
            trocados.append(int(i))
    return y, trocados


def _janelas(texto) -> list[tuple[float, float]]:
    """'880-1050; 1800-2000' → [(880, 1050), (1800, 2000)]; aceita listas."""
    if isinstance(texto, (list, tuple)):
        out = []
        for j in texto:
            if isinstance(j, str):
                out += _janelas(j)
            else:
                out.append((float(j[0]), float(j[1])))
        return out
    out = []
    for parte in str(texto).replace(",", ";").split(";"):
        parte = parte.strip()
        if not parte:
            continue
        import re
        m = re.match(r"^\s*(-?[\d.]+)\s*(?:-|–|a|:)\s*(-?[\d.]+)\s*$", parte)
        if not m:
            raise ValueError(f"janela inválida: {parte!r} (use 'início-fim; início-fim')")
        out.append((float(m.group(1)), float(m.group(2))))
    return out


# ====================================================================== etapas
REGISTRO: dict[str, type] = {}


def registrar(cls):
    REGISTRO[cls.TIPO] = cls
    return cls


class Etapa:
    TIPO = "etapa"
    NOME = "etapa"
    FICHAS: list[Parametro] = []

    def __init__(self, ativa=True, **valores):
        self.ativa = ativa
        self.parametros: dict[str, Parametro] = {f.chave: copy.copy(f) for f in self.FICHAS}
        self.diagnostico: dict = {}
        self.definir(**valores)

    # ---------------------------------------------------------------- valores
    def definir(self, **valores):
        for k, v in valores.items():
            if k not in self.parametros:
                raise KeyError(f"etapa {self.TIPO}: parâmetro desconhecido '{k}' "
                               f"(conhecidos: {', '.join(self.parametros)})")
            f = self.parametros[k]
            if isinstance(f.padrao, bool):
                v = bool(v)
            elif isinstance(f.padrao, int) and not isinstance(f.padrao, bool):
                v = int(v)
            elif isinstance(f.padrao, float) and v is not None:
                v = float(v)
            self.parametros[k] = f.com(padrao=v)
        return self

    def v(self, k):
        return self.parametros[k].padrao

    def valores(self) -> dict:
        return {k: f.padrao for k, f in self.parametros.items()}

    # ---------------------------------------------------------------- serialização
    def para_dict(self) -> dict:
        d = {"tipo": self.TIPO}
        if not self.ativa:
            d["ativa"] = False
        d.update(self.valores())
        return d

    @staticmethod
    def de_dict(d: dict) -> "Etapa":
        d = dict(d)
        tipo = d.pop("tipo")
        if tipo not in REGISTRO:
            raise KeyError(f"etapa desconhecida '{tipo}' (conhecidas: {', '.join(REGISTRO)})")
        ativa = d.pop("ativa", True)
        return REGISTRO[tipo](ativa=ativa, **d)

    # ---------------------------------------------------------------- uso
    def aplicar(self, x, y, ctx: dict | None = None):
        raise NotImplementedError

    def explicar(self) -> dict:
        return {"titulo": self.NOME, "parametros": list(self.parametros.values())}

    def resumo(self) -> str:
        return self.NOME


@registrar
class CorteFaixa(Etapa):
    TIPO = "corte"
    NOME = "Corte de faixa (filtro de borda)"
    FICHAS = [
        ficha("x_min", "início", 150.0, "cm⁻¹",
              "Abaixo disto o filtro de borda (edge) corta o sinal Raman; os pontos são descartados.",
              "Maior: perde bandas baixas; menor: entra a subida do filtro como falsa banda.", P_,
              "relatório, fig. 1d: meia subida do filtro em ~150 cm⁻¹"),
        ficha("x_max", "fim", 1e9, "cm⁻¹", "Pontos acima disto são descartados (1e9 = até o fim do eixo).", "", P_),
    ]

    def aplicar(self, x, y, ctx=None):
        s = (x >= self.v("x_min")) & (x <= self.v("x_max"))
        self.diagnostico = {"pontos_removidos": int((~s).sum())}
        return x[s], y[s]

    def resumo(self):
        hi = self.v("x_max")
        return f"corte {self.v('x_min'):g}–{'fim' if hi >= 1e8 else f'{hi:g}'} cm⁻¹"

    def explicar(self):
        return {**super().explicar(), "equacao": "mantém x_min ≤ x ≤ x_max",
                "passos": ["Descarta os pontos fora da faixa útil (antes do filtro de borda e depois do fim)."],
                "validade": ["Cortar antes do despike muda o desvio robusto usado por ele."]}


@registrar
class SubtracaoOffset(Etapa):
    TIPO = "offset"
    NOME = "Subtração do offset do detector"
    FICHAS = [ficha("limite", "limite da região escura", -15.0, "cm⁻¹",
                    "O offset é a mediana dos pontos antes deste deslocamento (sem luz).",
                    "Perto de 0 inclui a asa do laser e superestima o offset.", P_, FONTE_REL)]

    def aplicar(self, x, y, ctx=None):
        s = x < self.v("limite")
        if s.sum() > 3:
            off = float(np.median(y[s]))
            como = f"mediana de {int(s.sum())} pontos"
        else:
            off = float(np.percentile(y, 1))
            como = "percentil 1 (sem região escura)"
        self.diagnostico = {"offset": off, "como": como}
        return x, y - off

    def resumo(self):
        return f"offset (x < {self.v('limite'):g})"

    def explicar(self):
        return {**super().explicar(), "equacao": "y ← y − mediana{ y(x) : x < limite }",
                "passos": ["Mede o nível do detector sem luz e subtrai de todo o espectro."],
                "hipoteses": ["O offset é constante ao longo do detector."],
                "validade": ["Se o eixo começa depois do limite, usa o percentil 1 (pode subtrair sinal)."]}


@registrar
class Despike(Etapa):
    TIPO = "despike"
    NOME = "Remoção de raios cósmicos"
    FICHAS = [ficha("limiar", "limiar", 10.0, "× desvio robusto",
                    "Pico de 1 pixel com resíduo da mediana móvel acima de limiar × 1,4826·MAD é trocado pela mediana local.",
                    "Menor: remove mais (risco de cortar banda estreita); maior: deixa raios fracos.", P_, FONTE_REL),
              ficha("janela", "janela da mediana", 5, "pontos", "Largura da mediana móvel (ímpar).", "", P_, FONTE_REL,
                    minimo=3, maximo=51)]

    def aplicar(self, x, y, ctx=None):
        yy, tr = despike(y, self.v("limiar"), self.v("janela"))
        self.diagnostico = {"pontos_trocados": len(tr), "posicoes_cm": [float(x[i]) for i in tr]}
        return x, yy

    def resumo(self):
        return f"despike ({self.v('limiar'):g}·MAD)"

    def explicar(self):
        return {**super().explicar(), "equacao": ["r = y − mediana₅(y);  σ = 1,4826·mediana|r|",
                                                  "y_i ← mediana(y_{i−2..i+2}) se r_i > k·σ e vizinhos < k·σ"],
                "passos": ["Calcula o resíduo da mediana móvel.", "Marca picos isolados de 1 pixel.",
                           "Substitui pelo valor mediano local."],
                "hipoteses": ["Raio cósmico ocupa 1 pixel; banda Raman ocupa vários."],
                "validade": ["Raios de 2+ pixels passam.", "Bandas mais finas que ~2 pixels podem ser cortadas."]}


@registrar
class SavitzkyGolay(Etapa):
    TIPO = "savgol"
    NOME = "Suavização Savitzky-Golay"
    FICHAS = [ficha("janela", "janela", 9, "pontos", "Número de pontos do polinômio local (ímpar).",
                    "Maior: menos ruído e bandas mais largas/baixas.", P_, FONTE_REL, minimo=3, maximo=201),
              ficha("ordem", "ordem", 2, "", "Grau do polinômio local.", "Maior: preserva picos, suaviza menos.", P_,
                    FONTE_REL, minimo=0, maximo=6)]

    def aplicar(self, x, y, ctx=None):
        j = int(self.v("janela"))
        j = j + 1 if j % 2 == 0 else j
        o = min(int(self.v("ordem")), j - 1)
        ys = savgol_filter(y, j, o)
        self.diagnostico = {"rms_removido": float(np.sqrt(np.mean((y - ys) ** 2)))}
        return x, ys

    def resumo(self):
        return f"Savitzky-Golay ({self.v('janela')}, {self.v('ordem')})"

    def explicar(self):
        return {**super().explicar(), "equacao": "ŷ_i = Σ_k c_k·y_{i+k}  (mínimos quadrados de grau p em 2m+1 pontos)",
                "passos": ["Ajusta um polinômio em cada janela móvel e toma o valor central."],
                "hipoteses": ["Passo do eixo aproximadamente uniforme na janela."],
                "validade": ["Janela maior que a FWHM da banda achata e alarga a banda."],
                "referencias": ["Savitzky & Golay, Anal. Chem. 36 (1964) 1627"]}


METODOS_BASE = ["als", "arpls", "snip", "polinomio", "rolling_ball", "mediana_janela", "nenhuma"]


@registrar
class LinhaBase(Etapa):
    TIPO = "linha_base"
    NOME = "Linha de base"
    FICHAS = [
        ficha("metodo", "método", "als", "", "Como a linha de base (fundo largo) é estimada.",
              "Cada método supõe uma forma diferente para o fundo; veja 'Como foi calculado'.", P_, opcoes=METODOS_BASE),
        ficha("lam", "λ (rigidez)", 1e5, "", "ALS/arPLS: peso da suavidade da linha de base.",
              "Maior: linha de base mais rígida (segue menos as bandas largas).", P_, FONTE_REL, log=True),
        ficha("p", "p (assimetria)", 0.01, "", "ALS: peso dos pontos acima da linha de base.",
              "Menor: linha de base passa mais por baixo do sinal.", P_, FONTE_REL, minimo=1e-5, maximo=0.5),
        ficha("niter", "iterações", 15, "", "ALS/arPLS: número de reponderações.", "", P_, minimo=1, maximo=200),
        ficha("regiao_min", "região (início)", -1e9, "cm⁻¹",
              "A linha de base é estimada só dentro da região; fora dela é estendida pelo valor da borda.",
              "Restringir a região evita que a linha do laser ou bordas distorçam o ajuste.", P_),
        ficha("regiao_max", "região (fim)", 1e9, "cm⁻¹", "Fim da região de estimativa.", "", P_),
        ficha("meia_janela", "meia janela (SNIP/bola)", 100.0, "cm⁻¹",
              "SNIP: meia largura do recorte; rolling ball: raio da bola.",
              "Deve ser maior que a banda mais larga a preservar.", P_),
        ficha("ordem", "ordem do polinômio", 3, "", "Polinômio: grau ajustado às janelas de ancoragem.", "", P_,
              minimo=0, maximo=9),
        ficha("ancoras", "janelas de ancoragem", "880-1050", "cm⁻¹",
              "Polinômio: janelas sem banda ('a-b; c-d'). Mediana em janela: usa a 1ª janela.",
              "Janelas com banda puxam a linha de base para cima.", P_, FONTE_REL),
        ficha("alerta_pct", "alerta de área", 50.0, "%",
              "Avisa se a área removida passar desta fração da área do sinal corrigido.",
              "Uma 'linha de base' grande pode ser luminescência real — informação física.", P_),
    ]

    def aplicar(self, x, y, ctx=None):
        m = self.v("metodo")
        a, b = self.v("regiao_min"), self.v("regiao_max")
        reg = (x > a) & (x < b) if (a > -1e8 or b < 1e8) else np.ones_like(x, bool)
        xr, yr = x[reg], y[reg]
        passo = float(np.median(np.diff(x))) if len(x) > 1 else 1.0
        if m == "nenhuma":
            z = np.zeros_like(yr)
        elif m == "als":
            z = als(yr, self.v("lam"), self.v("p"), self.v("niter"))
        elif m == "arpls":
            z = arpls(yr, self.v("lam"), niter=max(self.v("niter"), 20))
        elif m == "snip":
            z = snip(yr, max(1, round(self.v("meia_janela") / passo)))
        elif m == "rolling_ball":
            z = rolling_ball(yr, max(1, round(self.v("meia_janela") / passo)))
        elif m == "polinomio":
            z = polinomio_ancoras(xr, yr, self.v("ordem"), _janelas(self.v("ancoras")))
        elif m == "mediana_janela":
            j = _janelas(self.v("ancoras"))[0]
            s = _sel(xr, *j)
            z = np.full_like(yr, float(np.median(yr[s])) if s.any() else 0.0)
        else:
            raise ValueError(f"método de linha de base desconhecido: {m}")
        base = np.interp(x, xr, z) if not reg.all() else z
        yc = y - base
        a_base = float(trapz(np.abs(base[reg]), x[reg])) if reg.sum() > 1 else 0.0
        a_sig = float(trapz(np.clip(yc[reg], 0, None), x[reg])) if reg.sum() > 1 else 0.0
        frac = 100 * a_base / a_sig if a_sig > 0 else float("inf")
        self.diagnostico = {"area_linha_base": a_base, "area_sinal": a_sig, "fracao_pct": frac,
                            "alerta": bool(frac > self.v("alerta_pct") and m not in ("nenhuma",))}
        if ctx is not None:
            ctx["linha_base"] = base
            ctx["x_linha_base"] = x
        return x, yc

    def resumo(self):
        m = self.v("metodo")
        det = {"als": f"ALS λ={self.v('lam'):.3g} p={self.v('p'):g}", "arpls": f"arPLS λ={self.v('lam'):.3g}",
               "snip": f"SNIP {self.v('meia_janela'):g} cm⁻¹", "rolling_ball": f"bola {self.v('meia_janela'):g} cm⁻¹",
               "polinomio": f"polinômio {self.v('ordem')} em {self.v('ancoras')}",
               "mediana_janela": f"mediana em {self.v('ancoras')}", "nenhuma": "sem linha de base"}[m]
        a, b = self.v("regiao_min"), self.v("regiao_max")
        return det + (f" [{a:g}–{b:g}]" if (a > -1e8 or b < 1e8) else "")

    def explicar(self):
        m = self.v("metodo")
        eq = {"als": "z = argmin Σ wᵢ(yᵢ − zᵢ)² + λ Σ(Δ²zᵢ)²;  wᵢ = p se yᵢ > zᵢ, senão 1 − p",
              "arpls": "como o ALS, com pesos logísticos wᵢ = 1/(1+exp(2(dᵢ − (2σ⁻ − μ⁻))/σ⁻)) dos resíduos negativos",
              "snip": "v_p(i) = min(v(i), [v(i−p) + v(i+p)]/2),  p = 1…m, em v = log(log(√(y+1)+1)+1)",
              "rolling_ball": "z = abertura morfológica de y por uma bola de raio r (erosão seguida de dilatação)",
              "polinomio": "z = polinômio de grau n ajustado por mínimos quadrados só nas janelas de ancoragem",
              "mediana_janela": "z = constante = mediana de y na janela de ancoragem",
              "nenhuma": "z = 0"}[m]
        hip = {"als": ["O fundo varia mais devagar que as bandas.", "A maior parte dos pontos está perto do fundo."],
               "arpls": ["Ruído aproximadamente gaussiano abaixo do fundo."],
               "snip": ["Bandas mais estreitas que 2m pontos."],
               "rolling_ball": ["O fundo é côncavo na escala da bola."],
               "polinomio": ["As janelas de ancoragem não têm banda."],
               "mediana_janela": ["O fundo é plano na faixa analisada (aproximação grosseira)."],
               "nenhuma": []}[m]
        refs = {"als": ["Eilers & Boelens, Leiden Univ. Med. Centre report (2005)"],
                "arpls": ["Baek et al., Analyst 140 (2015) 250"],
                "snip": ["Ryan et al., NIM B 34 (1988) 396; Morháč et al., NIM A 401 (1997) 113"],
                "rolling_ball": ["Sternberg, Computer 16 (1983) 22"], "polinomio": ["Lieber & Mahadevan-Jansen, Appl. "
                                                                                    "Spectrosc. 57 (2003) 1363"],
                "mediana_janela": [FONTE_REL], "nenhuma": []}[m]
        return {**super().explicar(), "titulo": f"Linha de base — {m}", "equacao": eq,
                "passos": ["Estima o fundo largo dentro da região escolhida.",
                           "Estende para fora da região pelo valor da borda.", "Subtrai do espectro.",
                           "Compara a área removida com a área do sinal (alerta de luminescência)."],
                "hipoteses": hip,
                "validade": ["Se a área removida for grande, o 'fundo' pode ser luminescência real; guarde-o como "
                             "descritor em vez de descartá-lo.",
                             "λ grande demais deixa fundo; pequeno demais come bandas largas (vidro)."],
                "referencias": refs}


@registrar
class Normalizacao(Etapa):
    TIPO = "normalizacao"
    NOME = "Normalização"
    FICHAS = [ficha("modo", "modo", "nenhuma", "", "Como as intensidades são postas na mesma escala.",
                    "Área e vetor apagam diferenças absolutas; banda usa um padrão interno.", P_,
                    opcoes=["nenhuma", "area", "banda", "vetor"]),
              ficha("banda", "banda de referência", 750.0, "cm⁻¹",
                    "Modo 'banda': divide pela altura nesta posição (ex.: 750 cm⁻¹ do vidro como padrão interno).",
                    "", P_),
              ficha("janela_min", "janela (início)", 150.0, "cm⁻¹", "Modo 'área'/'vetor': faixa usada.", "", P_),
              ficha("janela_max", "janela (fim)", 1e9, "cm⁻¹", "", "", P_)]

    def aplicar(self, x, y, ctx=None):
        m = self.v("modo")
        if m == "nenhuma":
            k = 1.0
        elif m == "banda":
            k = float(np.interp(self.v("banda"), x, y))
        else:
            s = (x > self.v("janela_min")) & (x < self.v("janela_max"))
            k = float(trapz(y[s], x[s])) if m == "area" else float(np.linalg.norm(y[s]))
        if k == 0 or not np.isfinite(k):
            raise ValueError(f"normalização por {m}: divisor nulo")
        self.diagnostico = {"divisor": k}
        return x, y / k

    def resumo(self):
        m = self.v("modo")
        return "sem normalização" if m == "nenhuma" else (f"÷ altura em {self.v('banda'):g}" if m == "banda" else f"÷ {m}")

    def explicar(self):
        return {**super().explicar(),
                "equacao": {"nenhuma": "y ← y", "area": "y ← y / ∫y dx", "banda": "y ← y / y(x_ref)",
                            "vetor": "y ← y / ‖y‖₂"}[self.v("modo")],
                "hipoteses": ["Banda de referência: intensidade dela não muda entre amostras (padrão interno)."],
                "validade": ["Se o padrão interno muda com o tratamento (ex.: H750 cai 4–9× com 12 h), as razões "
                             "deixam de ser comparáveis em escala absoluta."]}


@registrar
class Interpolacao(Etapa):
    TIPO = "interpolacao"
    NOME = "Interpolação para eixo comum"
    FICHAS = [ficha("x_min", "início", 150.0, "cm⁻¹", "Início do eixo comum.", "", P_),
              ficha("x_max", "fim", 3700.0, "cm⁻¹", "Fim do eixo comum.", "", P_),
              ficha("passo", "passo", 1.0, "cm⁻¹", "Passo do eixo comum.",
                    "Menor que o passo do detector não acrescenta informação.", P_, minimo=0.01)]

    def aplicar(self, x, y, ctx=None):
        xn = np.arange(self.v("x_min"), self.v("x_max") + 0.5 * self.v("passo"), self.v("passo"))
        self.diagnostico = {"pontos": len(xn)}
        return xn, np.interp(xn, x, y)

    def resumo(self):
        return f"eixo comum {self.v('x_min'):g}–{self.v('x_max'):g} / {self.v('passo'):g}"

    def explicar(self):
        return {**super().explicar(), "equacao": "y(xₙ) por interpolação linear",
                "validade": ["Fora do eixo original repete o valor da borda."]}


# ====================================================================== pipeline
class Pipeline:
    def __init__(self, etapas: list[Etapa] | None = None, nome=""):
        self.etapas = list(etapas or [])
        self.nome = nome

    @classmethod
    def de_lista(cls, lista: list[dict], nome="") -> "Pipeline":
        return cls([Etapa.de_dict(d) for d in lista], nome)

    def para_lista(self) -> list[dict]:
        return [e.para_dict() for e in self.etapas]

    def copia(self) -> "Pipeline":
        return Pipeline.de_lista(self.para_lista(), self.nome)

    def aplicar(self, x, y, intermediarios=False):
        """Aplica as etapas ativas. Devolve (x, y, ctx); com intermediários, ctx['passos'] = [(nome, x, y)]."""
        ctx = {"passos": [("entrada", x, y)] if intermediarios else []}
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        for e in self.etapas:
            if not e.ativa:
                continue
            x, y = e.aplicar(x, y, ctx)
            if intermediarios:
                ctx["passos"].append((e.resumo(), x, y))
        ctx["diagnosticos"] = [(e.resumo(), dict(e.diagnostico)) for e in self.etapas if e.ativa]
        return x, y, ctx

    def resumo(self) -> str:
        return " → ".join(e.resumo() for e in self.etapas if e.ativa) or "(vazio)"
