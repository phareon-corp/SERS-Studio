"""Peças comuns aos modelos de dispositivo: resultado padronizado, ressalvas e funções de
intensificação reutilizáveis (esfera isolada, esfera enterrada sob uma interface, dímero)."""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from ..fisica import mie
from ..fisica import materiais as M
from ..fisica.constantes import deslocamento_para_nm


@dataclass
class Resultado:
    nome: str
    valores: dict = field(default_factory=dict)        # escalares principais (com unidade no nome)
    curvas: dict = field(default_factory=dict)         # nome → (x, y, rótulo_x, rótulo_y)
    distribuicoes: dict = field(default_factory=dict)  # nome → (amostras, pesos)
    avisos: list = field(default_factory=list)
    ressalvas: list = field(default_factory=list)
    parametros: dict = field(default_factory=dict)
    celula: object = None

    def resumo(self) -> str:
        linhas = [f"== {self.nome}"]
        for k, v in self.valores.items():
            linhas.append(f"  {k}: {v:.4g}" if isinstance(v, (int, float, np.floating)) else f"  {k}: {v}")
        for a in self.avisos:
            linhas.append(f"  ! {a}")
        return "\n".join(linhas)


def n_real(mat, lam):
    if isinstance(mat, (int, float, complex)):
        return float(np.real(mat))
    return float(np.real(M.obter(mat).nk(lam)))


def lam_stokes(laser_nm, shift_cm):
    return float(deslocamento_para_nm(laser_nm, shift_cm))


@lru_cache(maxsize=512)
def ef_esfera(metal: str, raio: float, meio_n: float, lam_L: float, lam_R: float, d: float = 1.0,
              correcao_tamanho: bool = True) -> tuple:
    """(⟨EF⟩ superfície, EF máx, ⟨|E|²⟩ laser) para esfera isolada a d nm da superfície."""
    mat = M.com_tamanho(metal, raio) if correcao_tamanho else metal
    e = mie.Esfera.simples(raio, mat, meio_n)
    r = mie.intensificacao_superficie(e, lam_L, lam_R, d, n_theta=24, n_phi=48)
    return r["EF_medio"], r["EF_max"], r["I_laser_medio"]


@lru_cache(maxsize=2048)
def ef_area_enterrada(metal: str, raio: float, n_hosp: float, n_sup: float, prof_nm: float,
                      lam_L: float, lam_R: float, correcao_tamanho=True, n_rho=40) -> float:
    """Área efetiva extra (nm²) de intensificação que uma esfera enterrada a 'prof_nm' (do topo
    da esfera à superfície) produz sobre o plano da superfície:
        A_ef = ∫ (EF(ρ) − 1) dA, no plano z = topo + prof.
    Campo calculado por Mie no meio hospedeiro (vidro) — a interface entra pela condição de
    contorno local: E tangencial contínuo, E normal × ε_hosp/ε_sup para a molécula do lado de
    fora. A reflexão múltipla pela interface (imagem) é desprezada — ver ressalvas."""
    mat = M.com_tamanho(metal, raio) if correcao_tamanho else metal
    e = mie.Esfera.simples(raio, mat, n_hosp)
    z = raio + prof_nm + 0.3
    rho_max = max(4 * raio, 3 * (raio + prof_nm))
    rho = np.concatenate([[0.0], np.geomspace(0.5, rho_max, n_rho)])
    phis = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    R, PH = np.meshgrid(rho, phis, indexing="ij")
    P = np.stack([R * np.cos(PH), R * np.sin(PH), np.full_like(R, z)], -1).reshape(-1, 3)
    fator_n = (n_hosp / n_sup) ** 2
    out = []
    for lam in (lam_L, lam_R):
        s = mie.resolver(e, lam, extra_campo=8)
        E = s.campo(P)
        E[:, 2] *= fator_n
        # normaliza pelo campo que a molécula teria na superfície sem partícula (mesmo fator)
        I = np.sum(abs(E) ** 2, 1).reshape(R.shape).mean(axis=1)
        out.append(I)
    ef = out[0] * out[1]
    integrando = (ef - 1.0) * 2 * np.pi * rho
    return float(np.trapezoid(integrando, rho))


_CACHE_DIMERO = {}


def dimero_tabela(metal: str, raio: float, meio_n: float, lam_L: float, lam_R: float, gaps=None, d=1.0):
    chave = (metal, round(raio, 3), round(meio_n, 4), round(lam_L, 2), round(lam_R, 2),
             tuple(np.round(gaps, 3)) if gaps is not None else None, d)
    if chave not in _CACHE_DIMERO:
        _CACHE_DIMERO[chave] = _dimero_tabela(metal, raio, meio_n, lam_L, lam_R, gaps, d)
    return _CACHE_DIMERO[chave]


def _dimero_tabela(metal, raio, meio_n, lam_L, lam_R, gaps=None, d=1.0):
    """EF médio de superfície e EF no gap de um dímero, para polarização ∥ e ⟂ ao eixo,
    em função do gap (multiesfera exato). Usado pelos modelos de coloide e nanotag."""
    from ..fisica import multiesfera as ME
    gaps = np.asarray(gaps if gaps is not None else [1, 2, 4, 8, 16, 35, 70], float)
    mat = M.com_tamanho(metal, raio)
    e = mie.Esfera.simples(raio, mat, meio_n)
    linhas = []
    for g in gaps:
        c = ME.Cadeia.dimero(e, g)
        res = {}
        for nome, pol in (("par", (0, 0, 1)), ("perp", (0, 1, 0))):
            sL = ME.resolver(c, lam_L, kdir=(1, 0, 0), pol=pol)
            sR = ME.resolver(c, lam_R, kdir=(1, 0, 0), pol=pol)
            sup = ME.ef_superficie_dimero(sL, sR, d, n_theta=32, n_phi=24)
            res[nome] = (sup["EF_medio"], sup["EF_max"])
            if nome == "par":
                res["gap"] = ME.ef_gap(sL, sR)
        linhas.append((g, res["par"][0], res["perp"][0], res["par"][1], res["gap"]))
    a = np.array(linhas)
    return {"gap_nm": a[:, 0], "EF_medio_par": a[:, 1], "EF_medio_perp": a[:, 2], "EF_max_par": a[:, 3],
            "EF_centro_gap": a[:, 4]}


def lognormal_quadratura(r_g, sigma_g, n=9):
    """Nós e pesos de Gauss-Hermite para raios lognormais."""
    x, w = np.polynomial.hermite_e.hermegauss(n)
    r = r_g * np.exp(np.log(max(sigma_g, 1.0001)) * x)
    return r, w / w.sum()


RESSALVAS_LOTE = [
    "λ do laser não registrado nos arquivos; 532 nm é inferido da emissão da R6G (confirmar no equipamento).",
    "Sem padrão interno (Si 520,7 cm⁻¹) nas sessões: intensidades absolutas entre grupos não são comparáveis.",
    "Rodamina depositada concentrada (multicamadas): a razão Raman/fluorescência medida é piso do EF.",
    "n = 1–2 espectros por grupo com rodamina: comparações de SERRS são descritivas.",
    "Significado dos rótulos 00/05/10/50 (teor de AgNO₃?) e temperatura do tratamento de 12 h a confirmar.",
    "Índice do TGZ não medido (n_d = 2,0 estimado): a LSPR calculada desloca ~50 nm por 0,1 de índice.",
]
