"""Base de materiais ópticos: constantes medidas, fórmulas de dispersão e meios efetivos.

Todo material devolve o índice complexo m(λ) = n + i k (convenção exp(-iωt)) para λ em nm.
Cada material carrega a procedência (``fonte``), a faixa em que o dado foi medido
(``faixa_nm``), se é medida ou estimativa (``medido``) e notas de ressalva. Fora da faixa
medida o valor é extrapolado pela borda e ``fora_da_faixa`` avisa.

Fontes medidas vêm do banco público refractiveindex.info (CC0), arquivos originais em
``dados/nk`` com a referência bibliográfica de cada um no cabeçalho.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.interpolate import PchipInterpolator

from .constantes import EV_NM

DADOS = Path(__file__).resolve().parent.parent / "dados"


# --------------------------------------------------------------------------- base
@dataclass
class Material:
    nome: str
    categoria: str                     # metal | vidro | polimero | solgel | liquido | dieletrico | corante
    fonte: str = ""
    faixa_nm: tuple[float, float] = (200.0, 2000.0)
    medido: bool = True
    notas: str = ""

    def nk(self, lam_nm) -> np.ndarray:       # pragma: no cover - abstrato
        raise NotImplementedError

    def eps(self, lam_nm) -> np.ndarray:
        return self.nk(lam_nm) ** 2

    def fora_da_faixa(self, lam_nm) -> bool:
        lam = np.atleast_1d(np.asarray(lam_nm, float))
        return bool(np.any(lam < self.faixa_nm[0] - 1e-9) or np.any(lam > self.faixa_nm[1] + 1e-9))

    def descricao(self) -> dict:
        return {"nome": self.nome, "categoria": self.categoria, "fonte": self.fonte,
                "faixa_nm": list(self.faixa_nm), "medido": self.medido, "notas": self.notas}


def _arr(lam_nm):
    return np.asarray(lam_nm, float)


def _ret(lam_nm, val):
    return val if np.ndim(lam_nm) else complex(np.asarray(val).ravel()[0])


# ------------------------------------------------------------------ tabelas e fórmulas
class Constante(Material):
    def __init__(self, nome, n, k=0.0, categoria="dieletrico", **kw):
        kw.setdefault("medido", False)
        kw.setdefault("faixa_nm", (100.0, 1e5))
        super().__init__(nome, categoria, **kw)
        self.m = complex(n, k)

    def nk(self, lam_nm):
        lam = _arr(lam_nm)
        return _ret(lam_nm, np.full(lam.shape, self.m, complex))


class TabelaNK(Material):
    """n e k tabelados, interpolação PCHIP (monotônica, sem oscilações entre pontos)."""

    def __init__(self, nome, categoria, lam_nm, n, k, **kw):
        super().__init__(nome, categoria, **kw)
        o = np.argsort(lam_nm)
        lam, n, k = np.asarray(lam_nm, float)[o], np.asarray(n, float)[o], np.asarray(k, float)[o]
        lam, i = np.unique(lam, return_index=True)
        self._lam, self._n, self._k = lam, n[i], k[i]
        self._fn = PchipInterpolator(lam, n[i], extrapolate=False)
        self._fk = PchipInterpolator(lam, k[i], extrapolate=False)
        self.faixa_nm = (float(lam[0]), float(lam[-1]))

    def nk(self, lam_nm):
        lam = np.clip(_arr(lam_nm), self._lam[0], self._lam[-1])
        return _ret(lam_nm, self._fn(lam) + 1j * np.maximum(self._fk(lam), 0.0))


class Formula(Material):
    """Fórmulas de dispersão do refractiveindex.info (λ em µm), com k tabelado opcional."""

    def __init__(self, nome, categoria, tipo, coef, faixa_um, k_tab=None, **kw):
        super().__init__(nome, categoria, faixa_nm=(faixa_um[0] * 1e3, faixa_um[1] * 1e3), **kw)
        self.tipo, self.c = int(tipo), list(map(float, coef))
        self._k = None
        if k_tab is not None and len(k_tab):
            kt = np.asarray(k_tab, float)
            self._k = PchipInterpolator(kt[:, 0] * 1e3, kt[:, 1], extrapolate=False)
            self._kl = (kt[0, 0] * 1e3, kt[-1, 0] * 1e3)

    def _n(self, lam_um):
        c, L = self.c + [0.0] * 20, lam_um
        if self.tipo == 1:
            s = c[0] + sum(c[i] * L ** 2 / (L ** 2 - c[i + 1] ** 2) for i in range(1, len(self.c) - 1, 2))
            return np.sqrt(1 + s)
        if self.tipo == 2:
            s = c[0] + sum(c[i] * L ** 2 / (L ** 2 - c[i + 1]) for i in range(1, len(self.c) - 1, 2))
            return np.sqrt(1 + s)
        if self.tipo == 3:
            s = c[0] + sum(c[i] * L ** c[i + 1] for i in range(1, len(self.c) - 1, 2))
            return np.sqrt(s)
        if self.tipo == 4:
            s = c[0] + c[1] * L ** c[2] / (L ** 2 - c[3] ** c[4]) + c[5] * L ** c[6] / (L ** 2 - c[7] ** c[8])
            s = s + sum(c[i] * L ** c[i + 1] for i in range(9, len(self.c) - 1, 2))
            return np.sqrt(s)
        if self.tipo == 5:
            return c[0] + sum(c[i] * L ** c[i + 1] for i in range(1, len(self.c) - 1, 2))
        raise ValueError(f"fórmula {self.tipo} não suportada")

    def nk(self, lam_nm):
        lam = _arr(lam_nm)
        lc = np.clip(lam, *self.faixa_nm)
        n = self._n(lc / 1e3)
        k = 0.0
        if self._k is not None:
            k = np.nan_to_num(self._k(np.clip(lam, *self._kl)))
        return _ret(lam_nm, n + 1j * np.maximum(k, 0.0))


class Cauchy(Material):
    """n(λ) = A + B/λ² ajustado a n_d (587,6 nm) e número de Abbe V_d; k constante opcional."""

    def __init__(self, nome, categoria, n_d, V_d, k=0.0, **kw):
        kw.setdefault("medido", False)
        kw.setdefault("faixa_nm", (400.0, 1600.0))
        super().__init__(nome, categoria, **kw)
        lf, lc, ld = 486.13e-3, 656.27e-3, 587.56e-3
        self.B = (n_d - 1.0) / V_d / (1 / lf ** 2 - 1 / lc ** 2)
        self.A = n_d - self.B / ld ** 2
        self.n_d, self.V_d, self.k = n_d, V_d, k

    def nk(self, lam_nm):
        L = np.clip(_arr(lam_nm), 300.0, 3000.0) / 1e3
        return _ret(lam_nm, self.A + self.B / L ** 2 + 1j * self.k)


class Funcao(Material):
    """Material definido por uma função arbitrária λ[nm] → m (para modelos derivados)."""

    def __init__(self, nome, categoria, fn: Callable, **kw):
        super().__init__(nome, categoria, **kw)
        self.fn = fn

    def nk(self, lam_nm):
        return _ret(lam_nm, np.asarray(self.fn(_arr(lam_nm)), complex))


# --------------------------------------------------------------------- leitor yml
def _ler_yml(caminho: Path):
    import yaml
    d = yaml.safe_load(caminho.read_text(encoding="utf-8"))
    ref = " ".join(str(d.get("REFERENCES", "")).split())
    import re
    ref = re.sub(r"<[^>]+>", "", ref)
    return d, ref


def de_yml(arquivo: str, nome: str, categoria: str, notas: str = "") -> Material:
    d, ref = _ler_yml(DADOS / "nk" / arquivo)
    blocos = d["DATA"]
    ktab = None
    form = None
    tab = None
    for b in blocos:
        t = b["type"]
        if t == "tabulated nk":
            tab = np.array([list(map(float, l.split())) for l in b["data"].strip().splitlines()])
        elif t == "tabulated k":
            ktab = np.array([list(map(float, l.split())) for l in b["data"].strip().splitlines()])
        elif t.startswith("formula") and t.split()[1].isdigit():
            form = (int(t.split()[1]), b["coefficients"].split(), list(map(float, b["wavelength_range"].split())))
    fonte = f"{ref} [refractiveindex.info: {arquivo}]"
    if tab is not None:
        return TabelaNK(nome, categoria, tab[:, 0] * 1e3, tab[:, 1], tab[:, 2], fonte=fonte, notas=notas)
    if form is not None:
        return Formula(nome, categoria, form[0], form[1], form[2], k_tab=ktab, fonte=fonte, notas=notas)
    raise ValueError(f"{arquivo}: formato não reconhecido")


# --------------------------------------------------------- metal com correção de tamanho
# Parâmetros de Drude para a parte intrabanda (ħωp, ħγ em eV; vF em m/s).
# Kreibig & Vollmer, "Optical Properties of Metal Clusters" (Springer, 1995);
# Coronado & Schatz, J. Chem. Phys. 119, 3926 (2003) — L_eff = 4V/S (= 4a/3 na esfera).
DRUDE = {
    "Au": dict(wp=9.03, gamma=0.072, vF=1.40e6),
    "Ag": dict(wp=9.17, gamma=0.021, vF=1.39e6),
    "Cu": dict(wp=8.76, gamma=0.096, vF=1.57e6),
    "Al": dict(wp=14.98, gamma=0.60, vF=2.03e6),
}


class MetalTamanho(Material):
    """ε(ω, L) = ε_bulk(ω) + ωp²/(ω²+iγω) − ωp²/(ω²+iγ(L)ω), γ(L) = γ + A·ħvF/L_eff.

    Corrige o amortecimento por espalhamento de elétrons na superfície em partículas
    menores que o livre caminho médio (~40–50 nm em Au/Ag). A ≈ 0,1–2 (depende da
    interface química; Kreibig 1995); padrão 1,0.
    """

    def __init__(self, base: Material, simbolo: str, L_eff_nm: float, A: float = 1.0):
        super().__init__(f"{base.nome} (L_eff={L_eff_nm:.1f} nm, A={A:g})", "metal", fonte=base.fonte
                         + f"; correção de tamanho de Kreibig com ħωp={DRUDE[simbolo]['wp']} eV, "
                         f"ħγ={DRUDE[simbolo]['gamma']} eV, vF={DRUDE[simbolo]['vF']:.2e} m/s",
                         faixa_nm=base.faixa_nm, medido=base.medido,
                         notas="Correção de amortecimento superficial (modelo de Drude); A é incerto (0,1–2).")
        p = DRUDE[simbolo]
        self.base, self.wp, self.g0 = base, p["wp"], p["gamma"]
        hbar_ev_s = 6.582119569e-16
        self.dg = A * hbar_ev_s * p["vF"] / (L_eff_nm * 1e-9) if L_eff_nm > 0 else 0.0

    def nk(self, lam_nm):
        lam = _arr(lam_nm)
        w = EV_NM / lam
        e = np.asarray(self.base.eps(lam), complex)
        e = e + self.wp ** 2 / (w ** 2 + 1j * self.g0 * w) - self.wp ** 2 / (w ** 2 + 1j * (self.g0 + self.dg) * w)
        m = np.sqrt(e)
        m = np.where(m.imag < 0, -m, m)
        return _ret(lam_nm, m)


# ------------------------------------------------------------------- meios efetivos
def _bruggeman(ei, eh, f):
    b = (3 * f - 1) * ei + (2 - 3 * f) * eh
    r = np.sqrt(b * b + 8 * ei * eh)
    e1, e2 = (b + r) / 4, (b - r) / 4
    # raiz física: Im(ε) ≥ 0 e, se ambas, a de Re(ε) maior
    ok1 = (e1.imag >= -1e-12)
    ok2 = (e2.imag >= -1e-12)
    return np.where(ok1 & ~ok2, e1, np.where(ok2 & ~ok1, e2, np.where(e1.real >= e2.real, e1, e2)))


def eps_efetivo(ei, eh, f, modelo="bruggeman"):
    """ε efetivo de inclusões esféricas (ε_i, fração f) num hospedeiro (ε_h).

    maxwell-garnett: inclusões diluídas e isoladas (f ≲ 0,3), mantém a ressonância das
    partículas — use para vidro com partículas metálicas nucleadas.
    bruggeman: componentes simétricos, válido em qualquer f — use para porosidade de sol-gel.
    looyenga: ε^(1/3) = f ε_i^(1/3) + (1−f) ε_h^(1/3), bom para poros em matriz dielétrica.
    """
    ei, eh = np.asarray(ei, complex), np.asarray(eh, complex)
    if modelo == "maxwell-garnett":
        beta = (ei - eh) / (ei + 2 * eh)
        return eh * (1 + 2 * f * beta) / (1 - f * beta)
    if modelo == "bruggeman":
        return _bruggeman(ei, eh, f)
    if modelo == "looyenga":
        return (f * ei ** (1 / 3) + (1 - f) * eh ** (1 / 3)) ** 3
    raise ValueError(modelo)


class MeioEfetivo(Material):
    def __init__(self, nome, hospedeiro: Material, inclusao: Material, fracao: float,
                 modelo="bruggeman", categoria="solgel"):
        super().__init__(nome, categoria, fonte=f"{modelo}: {hospedeiro.nome} + {fracao:.0%} {inclusao.nome}",
                         faixa_nm=(max(hospedeiro.faixa_nm[0], inclusao.faixa_nm[0]),
                                   min(hospedeiro.faixa_nm[1], inclusao.faixa_nm[1])),
                         medido=False,
                         notas="Meio efetivo: válido para inclusões muito menores que λ no meio.")
        self.h, self.i, self.f, self.modelo = hospedeiro, inclusao, float(fracao), modelo

    def nk(self, lam_nm):
        e = eps_efetivo(self.i.eps(_arr(lam_nm)), self.h.eps(_arr(lam_nm)), self.f, self.modelo)
        m = np.sqrt(e)
        m = np.where(m.imag < 0, -m, m)
        return _ret(lam_nm, m)


# ------------------------------------------------------------------- Ag2S (manchamento)
def _ag2s():
    # Bennett, Stanford & Bennett, JOSA 60, 224 (1970) — filmes de manchamento ~40 nm:
    # n=2,10 k=1,09 em 300 nm; n=2,64 k=1,21 em 400 nm. Acima de 500 nm o volume tem
    # n≈2,2–2,6 e k cai (gap direto ~1,0 eV no volume, absorção forte < 500 nm).
    lam = np.array([300, 400, 500, 600, 700, 800, 1000, 1500.0])
    n = np.array([2.10, 2.64, 2.70, 2.62, 2.55, 2.50, 2.45, 2.40])
    k = np.array([1.09, 1.21, 0.95, 0.70, 0.52, 0.40, 0.25, 0.10])
    return TabelaNK("Ag₂S (manchamento)", "dieletrico", lam, n, k,
                    fonte="Bennett et al., JOSA 60, 224 (1970) para 300–400 nm; acima, curva suave até valores "
                          "de volume (n≈2,2–2,6, k≈0,5–1,0 no visível)",
                    medido=False,
                    notas="ESTIMATIVA: só os pontos de 300 e 400 nm são medidos; o resto é interpolação "
                          "de ordem de grandeza. Substituir por elipsometria se o manchamento for o foco.")


# ------------------------------------------------------------------------- registro
def _tgz(n_d=2.00, V_d=18.0):
    return Cauchy("TGZ (telureto–germanato–zinco)", "vidro", n_d, V_d,
                  fonte="Cauchy ajustado a n_d e V_d. Padrão n_d=2,00 (valor usado no dossiê) e V_d=18 "
                        "(típico de teluretos, 15–22)",
                  notas="ESTIMATIVA: o índice do TGZ não foi medido. Medir por prisma, Brewster ou elipsometria "
                        "e entrar n_d e V_d aqui; a ressonância da Ag desloca ~+50 nm por +0,1 em n.")


_REG: dict[str, Callable[[], Material]] = {
    # metais (medidos)
    "Au": lambda: de_yml("Au_Johnson.yml", "Au (Johnson & Christy)", "metal"),
    "Ag": lambda: de_yml("Ag_Johnson.yml", "Ag (Johnson & Christy)", "metal"),
    "Cu": lambda: de_yml("Cu_Johnson.yml", "Cu (Johnson & Christy)", "metal"),
    "Al": lambda: de_yml("Al_Rakic.yml", "Al (Rakić)", "metal"),
    "Au-McPeak": lambda: de_yml("Au_McPeak.yml", "Au (McPeak 2015, filme moldado)", "metal"),
    "Ag-McPeak": lambda: de_yml("Ag_McPeak.yml", "Ag (McPeak 2015, filme moldado)", "metal"),
    # vidros
    "SiO2": lambda: de_yml("SiO2_Malitson.yml", "Sílica fundida (Malitson)", "vidro"),
    "BK7": lambda: de_yml("NBK7_Schott.yml", "N-BK7 (Schott)", "vidro"),
    "soda-cal": lambda: de_yml("SodaLime_Rubin.yml", "Vidro soda-cal de lâmina (Rubin)", "vidro"),
    "TGZ": _tgz,
    "GeO2": lambda: de_yml("GeO2_Fleming.yml", "GeO₂ vítreo (Fleming)", "vidro"),
    "fosfato": lambda: Cauchy("Vidro fosfato", "vidro", 1.53, 64.0,
                              fonte="Cauchy, n_d=1,53, V_d=64 (típico de fosfatos ópticos)",
                              notas="ESTIMATIVA genérica; usar a composição real se houver."),
    "TeO2-cristal": lambda: de_yml("TeO2_Uchida-o.yml", "TeO₂ paratelurita, raio ordinário (Uchida)", "dieletrico",
                                   notas="Cristal, não vidro: serve só de limite superior para teluretos."),
    # dielétricos
    "TiO2": lambda: de_yml("TiO2_Sarkar.yml", "TiO₂ (Sarkar)", "dieletrico"),
    "ZnO": lambda: de_yml("ZnO_Bond-o.yml", "ZnO (Bond, ordinário)", "dieletrico"),
    "Si3N4": lambda: de_yml("Si3N4_Luke.yml", "Si₃N₄ (Luke)", "dieletrico"),
    "ZrO2": lambda: de_yml("ZrO2_Synowicki.yml", "ZrO₂ (Synowicki)", "dieletrico"),
    "Ta2O5": lambda: de_yml("Ta2O5_Gao.yml", "Ta₂O₅ (Gao)", "dieletrico"),
    "Ag2S": _ag2s,
    "silica-casca": lambda: Constante("Sílica de Stöber (casca)", 1.45, 0.0, "dieletrico",
                                      fonte="n≈1,43–1,46 para sílica Stöber (porosidade residual)",
                                      notas="Valor típico; a casca real pode ser mais porosa."),
    "monocamada": lambda: Constante("Monocamada orgânica (repórter/SAM)", 1.50, 0.0, "dieletrico",
                                    fonte="n≈1,45–1,55 típico de SAMs aromáticas",
                                    notas="Parâmetro efetivo de uma camada de ~1 nm."),
    # polímeros
    "PMMA": lambda: de_yml("PMMA_Sultanova.yml", "PMMA (Sultanova)", "polimero"),
    "PS": lambda: de_yml("PS_Sultanova.yml", "Poliestireno (Sultanova)", "polimero"),
    "PC": lambda: de_yml("PC_Sultanova.yml", "Policarbonato (Sultanova)", "polimero"),
    "PDMS": lambda: de_yml("PDMS_Schneider.yml", "PDMS Sylgard 184 (Schneider)", "polimero"),
    "PVA": lambda: de_yml("PVA_Schnepf.yml", "PVA (Schnepf)", "polimero"),
    # líquidos e meios
    "ar": lambda: Constante("Ar", 1.0003, 0.0, "liquido", fonte="—", medido=True),
    "agua": lambda: de_yml("H2O_Daimon24.yml", "Água 24 °C (Daimon)", "liquido"),
    "etanol": lambda: de_yml("Etanol_Rheims.yml", "Etanol (Rheims)", "liquido"),
    "PBS": lambda: de_yml("PBS_Barroso.yml", "PBS (Barroso)", "liquido"),
    "citoplasma": lambda: Constante("Meio celular/citoplasma", 1.37, 0.0, "liquido",
                                    fonte="n≈1,36–1,39 (citoplasma; literatura de biofotônica)",
                                    notas="Valor típico; núcleo ~1,39, membrana ~1,46."),
    # corante
    "R6G-filme": lambda: de_yml("R6G_Seckin.yml", "Rodamina 6G, filme (Seckin)", "corante",
                                notas="Filme sólido: inclui absorção (k) da banda em ~530 nm."),
}


def sol_gel(base="SiO2", porosidade=0.3, preenchimento="ar", modelo="bruggeman") -> Material:
    """Filme sol-gel: matriz (SiO2, TiO2, ZrO2…) com poros preenchidos (ar, água, etanol)."""
    return MeioEfetivo(f"Sol-gel de {base} ({porosidade:.0%} poros com {preenchimento})", obter(base),
                       obter(preenchimento), porosidade, modelo, "solgel")


def metal_em_matriz(metal="Ag", matriz="TGZ", fracao=1e-3, modelo="maxwell-garnett") -> Material:
    """Vidro/polímero com partículas metálicas diluídas (Maxwell-Garnett por padrão)."""
    return MeioEfetivo(f"{matriz} com {fracao:.2%} vol. de {metal}", obter(matriz), obter(metal), fracao,
                       modelo, "vidro")


@lru_cache(maxsize=None)
def obter(chave: str) -> Material:
    if chave not in _REG:
        raise KeyError(f"material desconhecido: {chave}. Disponíveis: {', '.join(_REG)}")
    return _REG[chave]()


def registrar(chave: str, fabrica: Callable[[], Material]):
    _REG[chave] = fabrica
    obter.cache_clear()


def listar(categoria: str | None = None) -> list[str]:
    out = []
    for k in _REG:
        if categoria is None or obter(k).categoria == categoria:
            out.append(k)
    return out


def com_tamanho(chave_metal: str, raio_nm: float, A: float = 1.0) -> Material:
    """Metal com correção de Kreibig para esfera de raio a (L_eff = 4a/3)."""
    simb = chave_metal.split("-")[0]
    return MetalTamanho(obter(chave_metal), simb, 4.0 * raio_nm / 3.0, A)


def indice_real(material: Material | str, lam_nm: float) -> float:
    m = obter(material) if isinstance(material, str) else material
    return float(np.real(m.nk(lam_nm)))


def de_arquivo_usuario(caminho: str | Path, nome: str | None = None, categoria="dieletrico") -> Material:
    """Lê n,k medidos pelo usuário: colunas λ[nm] n [k] (CSV ou espaço)."""
    p = Path(caminho)
    txt = p.read_text(encoding="utf-8", errors="replace").replace(";", " ").replace(",", " ")
    linhas = [l.split() for l in txt.splitlines() if l.strip() and not l.lstrip().startswith("#")]
    linhas = [l for l in linhas if all(_eh_num(x) for x in l)]
    a = np.array([[float(x) for x in l[:3]] + [0.0] * (3 - len(l[:3])) for l in linhas])
    lam = a[:, 0] * (1e3 if a[:, 0].max() < 20 else 1.0)
    return TabelaNK(nome or p.stem, categoria, lam, a[:, 1], a[:, 2], fonte=f"medida do usuário: {p.name}")


def _eh_num(s):
    try:
        float(s)
        return True
    except ValueError:
        return False
