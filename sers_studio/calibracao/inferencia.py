"""Modelo de multicamada de corante e inferência bayesiana do fator de intensificação a partir
do ganho medido na razão Raman/fluorescência — com as ressalvas do lote como incertezas.

Modelo (generaliza a seção 5.1 do relatório). Uma gota deixa N camadas de corante
(N = c·V·N_A·a/A). Uma fração φ da superfície é metal acessível; a camada k fica a
d_k = (k − ½)·t do metal. Raman e fluorescência de cada camada:
    R_k = φ·EF(d_k) + (1 − φ) ;   F_k = φ·Q(d_k) + (1 − φ)
com EF(d) e Q(d) (intensificação de fluorescência: excitação × rendimento modificado)
calculados por Mie para a partícula escolhida e multiplicados por um fator livre M de
"hot spot/química" que só atua no Raman (Q não tem o fator químico). Para N < 1, a cobertura
é parcial (θ = N) e adsorve primeiro onde há metal com probabilidade p_ads.
Ganho na razão contra o vidro sem metal:  G = (Σ R_k / Σ F_k).

Inferência: amostragem por importância a partir das prioris (log-uniformes), verossimilhança
log-normal no G observado. Saída: posterior de EF_1 = M·EF(d_1) (EF da 1ª camada sobre metal),
de φ, e previsão da série diluída com bandas de credibilidade.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..fisica import fluorescencia as FL
from ..fisica import mie
from ..fisica import materiais as M
from ..dispositivos.base import lam_stokes

NA = 6.02214076e23


def camadas_de_gota(conc_M, volume_uL=10.0, diametro_mm=5.0, area_molecula_nm2=1.5):
    n = conc_M * volume_uL * 1e-6 * NA
    A = np.pi * (diametro_mm * 1e6 / 2) ** 2
    return n * area_molecula_nm2 / A


@dataclass
class PerfisDistancia:
    d_nm: np.ndarray
    EF: np.ndarray       # EF eletromagnético médio na superfície a d (sem M)
    Q: np.ndarray        # intensificação de fluorescência média a d

    @classmethod
    def calcular(cls, metal="Ag", raio=15.0, n_meio=1.5, laser_nm=532.0, shift_cm=1363.0, lam_em_nm=555.0,
                 q0=0.95, d_max=60.0, n=28):
        d = np.concatenate([[0.5], np.geomspace(0.8, d_max, n - 1)])
        e = mie.Esfera.simples(raio, M.com_tamanho(metal, raio), n_meio)
        lamR = lam_stokes(laser_nm, shift_cm)
        EF, Q = [], []
        for dd in d:
            EF.append(mie.intensificacao_superficie(e, laser_nm, lamR, dd, n_theta=20, n_phi=40)["EF_medio"])
            Q.append(FL.intensificacao_fluorescencia(e, laser_nm, lam_em_nm, dd, q0, n_theta=20, n_phi=40)["F_medio"])
        return cls(d, np.array(EF), np.array(Q))

    def em(self, d):
        ld = np.log(np.clip(d, self.d_nm[0], None))
        EF = np.exp(np.interp(ld, np.log(self.d_nm), np.log(self.EF), right=0.0))
        Q = np.exp(np.interp(ld, np.log(self.d_nm), np.log(np.maximum(self.Q, 1e-6)), right=0.0))
        far = d > self.d_nm[-1]
        return np.where(far, 1.0, EF), np.where(far, 1.0, Q)


def ganho_razao(perfis: PerfisDistancia, N, phi, Mhs, t_camada=0.8, p_ads=1.0, kmax=400):
    """G para arrays (vetorizado em N, φ, M)."""
    N = np.atleast_1d(np.asarray(N, float))
    phi = np.atleast_1d(np.asarray(phi, float))
    Mhs = np.atleast_1d(np.asarray(Mhs, float))
    N, phi, Mhs = np.broadcast_arrays(N, phi, Mhs)
    k = np.arange(1, kmax + 1)
    d = (k - 0.5) * t_camada
    EF, Q = perfis.em(d)
    G = np.zeros(N.shape)
    for idx in np.ndindex(N.shape):
        n = N[idx]
        nint = int(np.floor(n))
        frac = n - nint
        pesos = np.ones(min(nint, kmax))
        if nint < kmax:
            pesos = np.concatenate([pesos, [frac]])
        kk = len(pesos)
        if kk == 0:
            continue
        f = phi[idx]
        if n < 1:                      # submonocamada: adsorção preferencial no metal
            f = min(1.0, f * (p_ads / max(n, 1e-9)) if p_ads > 1 else f)
        ef_k = Mhs[idx] * EF[:kk]
        R = np.sum(pesos * (f * ef_k + (1 - f)))
        F = np.sum(pesos * (f * Q[:kk] + (1 - f)))
        G[idx] = R / F
    return G


@dataclass
class Priori:
    phi: tuple = (1e-4, 0.3)          # fração da superfície que é metal acessível
    M: tuple = (1.0, 1e4)             # multiplicador de hot spot/química sobre o EF da esfera
    n_camadas: tuple = (30.0, 300.0)  # do relatório (10⁻³–10⁻⁴ M concentrado)


@dataclass
class Posterior:
    amostras: dict
    pesos: np.ndarray
    G_obs: float
    sigma_ln: float
    perfis: PerfisDistancia
    t_camada: float = 0.8
    info: dict = field(default_factory=dict)

    def quantis(self, chave, q=(0.05, 0.5, 0.95)):
        x = self.amostras[chave]
        o = np.argsort(x)
        c = np.cumsum(self.pesos[o])
        c /= c[-1]
        return [float(x[o][np.searchsorted(c, qq)]) for qq in q]

    @property
    def n_eff(self):
        return float(1 / np.sum(self.pesos ** 2))

    def previsao_diluicao(self, concs=(1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8), volume_uL=10.0, diametro_mm=5.0,
                          area_molecula_nm2=1.5, n_amostras=400, semente=0):
        rng = np.random.default_rng(semente)
        idx = rng.choice(len(self.pesos), size=n_amostras, p=self.pesos)
        Ns = camadas_de_gota(np.asarray(concs), volume_uL, diametro_mm, area_molecula_nm2)
        Gs = np.array([ganho_razao(self.perfis, Ns, self.amostras["phi"][i], self.amostras["M"][i], self.t_camada)
                       for i in idx])
        q = np.percentile(Gs, [5, 50, 95], axis=0)
        return {"conc_M": np.asarray(concs), "camadas": Ns, "G_q05": q[0], "G_med": q[1], "G_q95": q[2]}


def inferir(G_obs=4.2, sigma_ln=0.45, perfis: PerfisDistancia | None = None, priori=Priori(), n=6000,
            t_camada=0.8, semente=1) -> Posterior:
    rng = np.random.default_rng(semente)
    perfis = perfis or PerfisDistancia.calcular()
    lu = lambda a, b, k: np.exp(rng.uniform(np.log(a), np.log(b), k))
    phi = lu(*priori.phi, n)
    Mh = lu(*priori.M, n)
    N = lu(*priori.n_camadas, n)
    G = ganho_razao(perfis, N, phi, Mh, t_camada)
    logL = -0.5 * ((np.log(np.maximum(G, 1e-9)) - np.log(G_obs)) / sigma_ln) ** 2
    w = np.exp(logL - logL.max())
    w /= w.sum()
    EF1 = Mh * perfis.em(np.array([0.5 * t_camada]))[0][0]
    return Posterior({"phi": phi, "M": Mh, "n_camadas": N, "G": G, "EF_1a_camada": EF1, "phi_EF": phi * EF1},
                     w, G_obs, sigma_ln, perfis, t_camada,
                     {"EF_esfera_1a_camada": float(perfis.em(np.array([0.5 * t_camada]))[0][0])})
