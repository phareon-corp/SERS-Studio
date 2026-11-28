"""Ajuste de bandas com restrições, incerteza e comparação de modelos.

Formas (todas parametrizadas por ALTURA a, centro c e FWHM w):
  gauss      a·exp(−4 ln2 (x−c)²/w²)
  lorentz    a·(w/2)² / ((x−c)² + (w/2)²)
  voigt      a·V(x−c; σ, γ)/V(0; σ, γ),  σ = w_G/(2√(2 ln2)), γ = w_L/2    (parâmetros w e wl)
  pvoigt     a·[η·L(x; c, w) + (1−η)·G(x; c, w)]                            (parâmetro eta ∈ [0, 1])
  bwf        a·[1 + 2(x−c)/(q·w)]² / [1 + (2(x−c)/w)²]                       (parâmetro q; banda G do carbono)

Restrições: faixa de posição, largura compartilhada, amplitudes ≥ 0, parâmetros fixos.
Incerteza: covariância do ajuste (escalada pela variância residual) e, opcionalmente,
bootstrap dos resíduos com semente fixa. Qualidade: R², RSS, AIC, BIC; matriz de correlação
com aviso |ρ| > 0,95 (parâmetros não identificáveis); comparação N−1 / N / N+1 bandas.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml
from scipy.optimize import curve_fit
from scipy.special import voigt_profile

from .etapas import trapz

PASTA_BANDAS = Path(__file__).resolve().parent.parent / "dados" / "bandas"
LN2 = np.log(2.0)
FORMAS = ("gauss", "lorentz", "voigt", "pvoigt", "bwf")


# ====================================================================== formas
def f_gauss(x, a, c, w):
    return a * np.exp(-4 * LN2 * (x - c) ** 2 / w ** 2)


def f_lorentz(x, a, c, w):
    return a * (0.5 * w) ** 2 / ((x - c) ** 2 + (0.5 * w) ** 2)


def f_voigt(x, a, c, w, wl):
    s = max(w, 1e-9) / (2 * np.sqrt(2 * LN2))
    g = max(wl, 1e-9) / 2
    return a * voigt_profile(x - c, s, g) / voigt_profile(0.0, s, g)


def f_pvoigt(x, a, c, w, eta):
    return a * (eta * f_lorentz(x, 1.0, c, w) + (1 - eta) * f_gauss(x, 1.0, c, w))


def f_bwf(x, a, c, w, q):
    e = 2 * (x - c) / w
    return a * (1 + e / q) ** 2 / (1 + e ** 2)


def forma(nome, x, a, c, w, extra=None):
    if nome == "gauss":
        return f_gauss(x, a, c, w)
    if nome == "lorentz":
        return f_lorentz(x, a, c, w)
    if nome == "voigt":
        return f_voigt(x, a, c, w, extra)
    if nome == "pvoigt":
        return f_pvoigt(x, a, c, w, extra)
    if nome == "bwf":
        return f_bwf(x, a, c, w, extra)
    raise ValueError(f"forma desconhecida: {nome} (use {', '.join(FORMAS)})")


def area_banda(nome, a, c, w, extra=None):
    if nome == "gauss":
        return a * w * np.sqrt(np.pi / (4 * LN2))
    if nome == "lorentz":
        return a * np.pi * w / 2
    if nome == "pvoigt":
        return extra * a * np.pi * w / 2 + (1 - extra) * a * w * np.sqrt(np.pi / (4 * LN2))
    xx = np.linspace(c - 40 * max(w, 1), c + 40 * max(w, 1), 20001)
    return float(trapz(forma(nome, xx, a, c, w, extra), xx))


_EXTRA = {"voigt": ("wl", 10.0, 0.01, 1e4), "pvoigt": ("eta", 0.5, 0.0, 1.0), "bwf": ("q", -10.0, -1e4, 1e4)}


# ====================================================================== especificação
@dataclass
class Banda:
    nome: str
    centro: float
    forma: str = "gauss"
    folga: float = 10.0               # posição livre em centro ± folga
    w0: float = 30.0                  # FWHM inicial
    w_min: float = 2.0
    w_max: float = 300.0
    a0: float | None = None           # altura inicial (None = sinal interpolado × fator_a0)
    extra0: float | None = None       # wl / eta / q inicial
    fixos: tuple = ()                 # nomes de parâmetros fixos: 'a', 'c', 'w', 'extra'

    @classmethod
    def de_dict(cls, d) -> "Banda":
        from dataclasses import fields as _f
        nomes = {f.name for f in _f(cls)}
        d = {k: v for k, v in dict(d).items() if k in nomes}
        d["nome"] = str(d.get("nome", d.get("centro")))
        if "fixos" in d:
            d["fixos"] = tuple(d["fixos"])
        return cls(**d)


@dataclass
class Modelo:
    bandas: list[Banda]
    janela: tuple = (0.0, 4000.0)
    largura_compartilhada: bool = False
    amplitudes_nao_negativas: bool = True
    ordem_base: int = 1
    centro_base: float | None = None  # x de referência do polinômio de base (None = centro da janela)
    base_lim: dict = field(default_factory=dict)    # {"b1": [lo, hi]}
    fator_a0: float = 1.0
    w_comp0: float | None = None      # largura compartilhada inicial
    w_comp_lim: tuple | None = None
    metodo: str = "auto"              # auto | lm | trf
    b0_janela: tuple | None = None    # chute do fundo = mediana de y nesta janela (None = início da janela)

    @classmethod
    def de_dict(cls, d: dict) -> "Modelo":
        d = dict(d)
        molde = d.pop("molde", None)
        bandas = d.pop("bandas", None)
        forma_padrao = d.pop("forma", None)
        comuns = {k: d.pop(k) for k in ("folga", "w0", "w_min", "w_max") if k in d}
        if molde and not bandas:
            m = carregar_molde(molde)
            bandas = m["bandas"]
            for k in ("largura_compartilhada", "ordem_base", "centro_base", "w_comp0", "w_comp_lim", "fator_a0",
                      "b0_janela"):
                if k in m and k not in d:
                    d[k] = m[k]
            forma_padrao = forma_padrao or m.get("forma")
        bl = []
        for b in bandas or []:
            b = dict(b)
            if forma_padrao and "forma" not in b:
                b["forma"] = forma_padrao
            for k, v in comuns.items():
                b.setdefault(k, v)
            bl.append(Banda.de_dict(b))
        if "janela" in d:
            d["janela"] = tuple(float(v) for v in d["janela"])
        if d.get("b0_janela") is not None:
            d["b0_janela"] = tuple(d["b0_janela"])
        if "w_comp_lim" in d and d["w_comp_lim"] is not None:
            d["w_comp_lim"] = tuple(d["w_comp_lim"])
        return cls(bl, **d)


def listar_moldes() -> list[str]:
    return sorted(p.stem for p in PASTA_BANDAS.glob("*.yaml"))


def carregar_molde(nome_ou_caminho) -> dict:
    p = Path(nome_ou_caminho)
    if not p.suffix:
        p = PASTA_BANDAS / f"{nome_ou_caminho}.yaml"
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f)


# ====================================================================== montagem
@dataclass
class _Par:
    nome: str
    valor: float
    lo: float
    hi: float
    fixo: bool = False


def _montar(mod: Modelo, x, y, x_tudo=None, y_tudo=None):
    pars: list[_Par] = []
    xc = mod.centro_base if mod.centro_base is not None else 0.5 * (mod.janela[0] + mod.janela[1])
    if mod.largura_compartilhada:
        w0 = mod.w_comp0 or float(np.mean([b.w0 for b in mod.bandas]))
        lim = mod.w_comp_lim or (min(b.w_min for b in mod.bandas), max(b.w_max for b in mod.bandas))
        pars.append(_Par("w", w0, lim[0], lim[1]))
    for i, b in enumerate(mod.bandas):
        a0 = b.a0 if b.a0 is not None else max(float(np.interp(b.centro, x, y)) * mod.fator_a0, 1.0)
        lo_a = 0.0 if mod.amplitudes_nao_negativas else -np.inf
        pars.append(_Par(f"a{i}", a0, lo_a, np.inf, "a" in b.fixos))
        pars.append(_Par(f"c{i}", b.centro, b.centro - b.folga, b.centro + b.folga, "c" in b.fixos or b.folga == 0))
        if not mod.largura_compartilhada:
            pars.append(_Par(f"w{i}", b.w0, b.w_min, b.w_max, "w" in b.fixos))
        if b.forma in _EXTRA:
            nm, v0, lo, hi = _EXTRA[b.forma]
            pars.append(_Par(f"x{i}", b.extra0 if b.extra0 is not None else v0, lo, hi, "extra" in b.fixos))
    for k in range(mod.ordem_base + 1):
        if k == 0 and mod.b0_janela is not None and x_tudo is not None:
            s_ = (x_tudo > mod.b0_janela[0]) & (x_tudo < mod.b0_janela[1])
            v0 = float(np.median(y_tudo[s_])) if s_.any() else 0.0
        elif k == 0:
            v0 = float(np.median(y[:max(3, len(y) // 20)])) if len(y) else 0.0
        else:
            v0 = 0.0
        lo, hi = mod.base_lim.get(f"b{k}", (-np.inf, np.inf))
        pars.append(_Par(f"b{k}", v0, lo, hi))
    return pars, xc


def _avaliar(mod: Modelo, x, valores: dict, xc, componentes=False):
    comps = []
    total = np.zeros_like(x, float)
    for i, b in enumerate(mod.bandas):
        w = valores["w"] if mod.largura_compartilhada else valores[f"w{i}"]
        ex = valores.get(f"x{i}")
        yi = forma(b.forma, x, valores[f"a{i}"], valores[f"c{i}"], w, ex)
        comps.append(yi)
        total = total + yi
    base = np.zeros_like(x, float)
    for k in range(mod.ordem_base + 1):
        base = base + valores[f"b{k}"] * (x - xc) ** k
    total = total + base
    return (total, comps, base) if componentes else total


# ====================================================================== resultado
@dataclass
class ResultadoAjuste:
    modelo: Modelo
    valores: dict
    erros: dict
    erros_bootstrap: dict
    x: np.ndarray
    y: np.ndarray
    ajuste: np.ndarray
    componentes: list
    base: np.ndarray
    r2: float
    rss: float
    aic: float
    bic: float
    n_livres: int
    nomes_livres: list
    correlacao: np.ndarray
    avisos: list
    convergiu: bool = True

    def bandas(self) -> list[dict]:
        """Uma linha por banda: centro, FWHM, altura, área (± erro)."""
        out = []
        m = self.modelo
        for i, b in enumerate(m.bandas):
            kw = "w" if m.largura_compartilhada else f"w{i}"
            a, c, w = self.valores[f"a{i}"], self.valores[f"c{i}"], self.valores[kw]
            ex = self.valores.get(f"x{i}")
            ar = area_banda(b.forma, a, c, w, ex)
            ea, ew = self.erros.get(f"a{i}", 0.0), self.erros.get(kw, 0.0)
            e_ar = abs(ar) * np.sqrt((ea / a) ** 2 + (ew / w) ** 2) if a and w else float("nan")
            d = {"banda": b.nome, "forma": b.forma, "centro": c, "centro_erro": self.erros.get(f"c{i}", 0.0),
                 "fwhm": w, "fwhm_erro": ew, "altura": a, "altura_erro": ea, "area": ar, "area_erro": e_ar}
            if ex is not None:
                d[_EXTRA[b.forma][0]] = ex
                d[_EXTRA[b.forma][0] + "_erro"] = self.erros.get(f"x{i}", 0.0)
            if self.erros_bootstrap:
                d["centro_erro_boot"] = self.erros_bootstrap.get(f"c{i}", float("nan"))
                d["altura_erro_boot"] = self.erros_bootstrap.get(f"a{i}", float("nan"))
                d["fwhm_erro_boot"] = self.erros_bootstrap.get(kw, float("nan"))
            out.append(d)
        tot = sum(d["area"] for d in out)
        for d in out:
            d["area_rel"] = d["area"] / tot if tot else float("nan")
        return out

    def pares_correlacionados(self, limiar=0.95):
        out = []
        n = len(self.nomes_livres)
        for i in range(n):
            for j in range(i + 1, n):
                r = self.correlacao[i, j]
                if np.isfinite(r) and abs(r) > limiar:
                    out.append((self.nomes_livres[i], self.nomes_livres[j], float(r)))
        return out


def ajustar(mod: Modelo, x, y, bootstrap=0, semente=0, maxfev=40000) -> ResultadoAjuste:
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    sel = (x > mod.janela[0]) & (x < mod.janela[1])
    xx, yy = x[sel], y[sel]
    if len(xx) < 5:
        raise ValueError(f"janela {mod.janela} tem só {len(xx)} pontos")
    pars, xc = _montar(mod, xx, yy, x, y)
    livres = [p for p in pars if not p.fixo]
    fixos = {p.nome: p.valor for p in pars if p.fixo}
    nomes = [p.nome for p in livres]

    def f(xv, *pv):
        v = dict(fixos)
        v.update(zip(nomes, pv))
        return _avaliar(mod, xv, v, xc)

    p0 = np.array([p.valor for p in livres])
    lo = np.array([p.lo for p in livres])
    hi = np.array([p.hi for p in livres])
    with np.errstate(invalid="ignore"):
        lo_in = np.where(np.isfinite(lo), lo + 1e-9 * (1 + np.abs(np.nan_to_num(lo))), lo)
        hi_in = np.where(np.isfinite(hi), hi - 1e-9 * (1 + np.abs(np.nan_to_num(hi))), hi)
    p0 = np.clip(p0, lo_in, hi_in)
    com_limites = np.any(np.isfinite(lo)) or np.any(np.isfinite(hi))
    metodo = mod.metodo if mod.metodo != "auto" else ("trf" if com_limites else "lm")
    avisos = []
    convergiu = True
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            if metodo == "lm":
                po, pc = curve_fit(f, xx, yy, p0=p0, maxfev=maxfev)
            else:
                po, pc = curve_fit(f, xx, yy, p0=p0, bounds=(lo, hi), maxfev=maxfev)
        except RuntimeError as e:
            po, pc = p0, np.full((len(p0), len(p0)), np.nan)
            avisos.append(f"o ajuste não convergiu: {e}")
            convergiu = False
    vals = dict(fixos)
    vals.update(zip(nomes, po))
    total, comps, base = _avaliar(mod, xx, vals, xc, componentes=True)
    r = yy - total
    rss = float(np.sum(r ** 2))
    tss = float(np.sum((yy - yy.mean()) ** 2))
    n, k = len(yy), len(po)
    r2 = 1 - rss / tss if tss > 0 else float("nan")
    aic = n * np.log(rss / n) + 2 * k if rss > 0 else -np.inf
    bic = n * np.log(rss / n) + k * np.log(n) if rss > 0 else -np.inf
    err = np.sqrt(np.clip(np.diag(pc), 0, None)) if np.all(np.isfinite(pc)) else np.full(k, np.nan)
    erros = {nm: float(e) for nm, e in zip(nomes, err)}
    erros.update({nm: 0.0 for nm in fixos})
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = pc / np.outer(err, err) if np.all(np.isfinite(err)) and np.all(err > 0) else np.full((k, k), np.nan)
    # parâmetros na borda
    for p, v in zip(livres, po):
        if np.isfinite(p.lo) and abs(v - p.lo) <= 1e-6 * (1 + abs(p.lo)) and not p.nome.startswith("a"):
            avisos.append(f"{p.nome} parou no limite inferior ({p.lo:g})")
        if np.isfinite(p.hi) and abs(v - p.hi) <= 1e-6 * (1 + abs(p.hi)):
            avisos.append(f"{p.nome} parou no limite superior ({p.hi:g})")
    boot = {}
    if bootstrap and convergiu:
        rng = np.random.default_rng(semente)
        amostras = []
        for _ in range(int(bootstrap)):
            yb = total + rng.choice(r, size=len(r), replace=True)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    if metodo == "lm":
                        pb, _ = curve_fit(f, xx, yb, p0=po, maxfev=maxfev)
                    else:
                        pb, _ = curve_fit(f, xx, yb, p0=np.clip(po, lo, hi), bounds=(lo, hi), maxfev=maxfev)
                    amostras.append(pb)
                except RuntimeError:
                    pass
        if len(amostras) >= 5:
            A = np.array(amostras)
            boot = {nm: float(s) for nm, s in zip(nomes, A.std(axis=0, ddof=1))}
    res = ResultadoAjuste(mod, {k_: float(v) for k_, v in vals.items()}, erros, boot, xx, yy, total, comps, base, r2,
                          rss, float(aic), float(bic), k, nomes, corr, avisos, convergiu)
    pares = res.pares_correlacionados()
    if pares:
        res.avisos.append("parâmetros pouco identificáveis (|ρ| > 0,95): " +
                          ", ".join(f"{a}↔{b} ({r_:+.2f})" for a, b, r_ in pares[:6]))
    return res


def comparar_n(mod: Modelo, x, y) -> list[dict]:
    """Ajusta N−1, N e N+1 bandas e compara AIC/BIC (menor é melhor).

    N−1: remove a banda de menor área. N+1: acrescenta uma banda da mesma forma no ponto de
    maior resíduo positivo."""
    base = ajustar(mod, x, y)
    linhas = [{"n_bandas": len(mod.bandas), "modelo": "N (receita)", "aic": base.aic, "bic": base.bic, "r2": base.r2}]
    if len(mod.bandas) > 1:
        areas = [abs(d["area"]) for d in base.bandas()]
        i = int(np.argmin(areas))
        m1 = Modelo([b for j, b in enumerate(mod.bandas) if j != i], **_kw(mod))
        r1 = ajustar(m1, x, y)
        linhas.append({"n_bandas": len(m1.bandas), "modelo": f"N−1 (sem {mod.bandas[i].nome})", "aic": r1.aic,
                       "bic": r1.bic, "r2": r1.r2})
    res = base.y - base.ajuste
    j = int(np.argmax(res))
    b0 = mod.bandas[0]
    nova = Banda(f"extra@{base.x[j]:.0f}", float(base.x[j]), b0.forma, max(b0.folga, 15.0), b0.w0, b0.w_min, b0.w_max)
    m2 = Modelo(list(mod.bandas) + [nova], **_kw(mod))
    r2_ = ajustar(m2, x, y)
    linhas.append({"n_bandas": len(m2.bandas), "modelo": f"N+1 (+{nova.nome})", "aic": r2_.aic, "bic": r2_.bic,
                   "r2": r2_.r2})
    melhor = min(linhas, key=lambda d: d["bic"])
    for d in linhas:
        d["delta_bic"] = d["bic"] - melhor["bic"]
        d["preferido"] = d is melhor
    return linhas


def _kw(mod: Modelo) -> dict:
    return {"janela": mod.janela, "largura_compartilhada": mod.largura_compartilhada,
            "amplitudes_nao_negativas": mod.amplitudes_nao_negativas, "ordem_base": mod.ordem_base,
            "centro_base": mod.centro_base, "base_lim": mod.base_lim, "fator_a0": mod.fator_a0,
            "w_comp0": mod.w_comp0, "w_comp_lim": mod.w_comp_lim, "metodo": mod.metodo, "b0_janela": mod.b0_janela}


METODO_AJUSTE = {
    "titulo": "Ajuste de bandas",
    "equacao": ["y(x) = Σₖ fₖ(x; aₖ, cₖ, wₖ) + Σⱼ bⱼ·(x − x₀)ʲ      (mínimos quadrados não lineares)",
                "R² = 1 − RSS/TSS;  AIC = n·ln(RSS/n) + 2k;  BIC = n·ln(RSS/n) + k·ln n",
                "erro(θ) = √diag[(JᵀJ)⁻¹·RSS/(n−k)];  ρᵢⱼ = Cᵢⱼ/(σᵢσⱼ)"],
    "passos": ["Recorta a janela do ajuste.", "Chuta alturas pelo sinal interpolado em cada centro do molde.",
               "Ajusta com Levenberg-Marquardt (sem limites) ou região de confiança (com limites).",
               "Calcula erros pela covariância e, se pedido, por bootstrap dos resíduos (semente fixa).",
               "Avisa parâmetros parados no limite e pares com |ρ| > 0,95.",
               "Compara N−1/N/N+1 bandas por BIC (ΔBIC > 6: evidência forte)."],
    "hipoteses": ["Ruído independente e de variância constante na janela.",
                  "Cada banda tem a forma escolhida; o fundo restante é polinomial na janela."],
    "validade": ["Bandas muito sobrepostas (vidro TGZ) tornam alturas e larguras correlacionadas — leia as áreas "
                 "relativas, não os parâmetros individuais.",
                 "Parâmetro no limite = restrição ativa: o erro reportado não vale.",
                 "A deconvolução gaussiana do vidro é ilustrativa (o relatório diz isso)."],
    "referencias": ["Press et al., Numerical Recipes, cap. 15", "Ferrari & Robertson, PRB 61 (2000) 14095 (BWF, banda G)",
                    "Burnham & Anderson, Model Selection and Multimodel Inference (2002) — AIC/BIC"],
}
