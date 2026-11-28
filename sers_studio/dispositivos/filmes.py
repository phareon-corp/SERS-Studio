"""Substratos em filme: polímero com nanopartículas e sol-gel poroso com nanopartículas.

Polímero: NPs embutidas com perfil de profundidade (uniforme ou segregado na superfície); o
analito fica na superfície ou penetra δ nm se o polímero incha no solvente. O campo que
chega às partículas inclui a interferência do filme (matriz de transferência).
Sol-gel: matriz porosa (meio efetivo de Bruggeman com os poros cheios do solvente do analito);
a fração de NPs acessíveis vem da conectividade dos poros (percolação); o analito adsorve na
superfície das NPs acessíveis.
Fundo Raman do próprio filme incluído (biblioteca), proporcional à espessura iluminada.
"""
from __future__ import annotations

import numpy as np

from ..fisica import materiais as M
from ..fisica import tmm
from ..geometria import geradores as G
from .base import Resultado, ef_area_enterrada, ef_esfera, lam_stokes, lognormal_quadratura, n_real


def _fator_interferencia(filme, espessura, substrato, superior, lamL, lamR, z):
    P = tmm.Pilha.simples(superior, [(filme, espessura)], substrato)
    return tmm.fator_superficie(P, lamL, lamR, z)["fator"]


def polimero(polimero="PMMA", metal="Ag", raio_medio=15.0, sigma_g=1.25, fracao_vol=1e-3, espessura=200.0,
             perfil="superficie", segregacao_nm=15.0, penetracao_nm=0.0, substrato="BK7", meio="ar",
             laser_nm=785.0, shift_cm=1077.0, n_raios=5) -> Resultado:
    lamL, lamR = float(laser_nm), lam_stokes(laser_nm, shift_cm)
    n_p, n_s = n_real(polimero, lamL), n_real(meio, lamL)
    nv = G.densidade_numerica(fracao_vol, raio_medio, sigma_g)
    rs, ws = lognormal_quadratura(raio_medio, sigma_g, n_raios)
    hs = np.concatenate([[0.0], np.geomspace(0.3, min(espessura, 8 * raio_medio), 16)])
    # densidade de profundidade do topo das partículas (por nm)
    if perfil == "superficie":
        dens = np.exp(-hs / segregacao_nm) / segregacao_nm
    else:
        dens = np.full_like(hs, 1.0 / espessura)
    S_bur, S_pen = 0.0, 0.0
    for r, w in zip(rs, ws):
        A = np.array([ef_area_enterrada(metal, round(float(r), 2), round(n_p, 4), round(n_s, 4), round(float(h), 3),
                                         lamL, lamR) for h in hs])
        Ntot = nv * espessura
        S_bur += w * Ntot * np.trapezoid(A * dens, hs)
        if penetracao_nm > 0:      # analito dentro do polímero até δ: toca as partículas rasas
            ef_m = ef_esfera(metal, round(float(r), 2), round(n_p, 4), lamL, lamR)[0]
            frac = np.trapezoid(np.where(hs < penetracao_nm, dens, 0), hs)
            S_pen += w * Ntot * frac * 4 * np.pi * r * r * (ef_m - 1)
    fi = _fator_interferencia(polimero, espessura, substrato, meio, lamL, lamR, -0.1)
    fi0 = _fator_interferencia(polimero, 1e-6, substrato, meio, lamL, lamR, -0.1)
    EF = (1 + S_bur + S_pen)
    res = Resultado(f"Filme de {polimero} ({espessura:g} nm) com {metal}")
    res.valores = {"EF do substrato (monocamada uniforme)": EF, "contribuição das partículas rasas": S_bur,
                   "contribuição por penetração do analito": S_pen,
                   "fator de interferência do filme": fi / fi0, "EF incluindo interferência": EF * fi / fi0}
    res.ressalvas = ["Polímero tratado como meio homogêneo; inchamento e rugosidade não modelados além de δ.",
                     "Fundo Raman do polímero entra no espectro virtual (biblioteca), não no EF.",
                     "Limiar de dano do polímero é menor que o do vidro: confira a densidade de potência."]
    return res


def solgel(matriz="SiO2", porosidade=0.35, solvente="agua", metal="Ag", raio_medio=10.0, sigma_g=1.2,
           fracao_vol=5e-3, espessura=150.0, substrato="BK7", laser_nm=532.0, shift_cm=1077.0,
           percolacao=0.29) -> Resultado:
    lamL, lamR = float(laser_nm), lam_stokes(laser_nm, shift_cm)
    filme = M.sol_gel(matriz, porosidade, solvente)
    n_f = float(np.real(filme.nk(lamL)))
    nv = G.densidade_numerica(fracao_vol, raio_medio, sigma_g)
    # acessibilidade: probabilidade de a NP tocar o aglomerado de poros que percola até a superfície
    p = porosidade
    acesso = 0.0 if p <= 0.6 * percolacao else float(np.clip((p - 0.6 * percolacao) / (1 - 0.6 * percolacao), 0, 1) ** 0.4)
    rs, ws = lognormal_quadratura(raio_medio, sigma_g, 5)
    soma = 0.0
    for r, w in zip(rs, ws):
        ef_m = ef_esfera(metal, round(float(r), 2), round(n_f, 4), lamL, lamR)[0]
        soma += w * 4 * np.pi * r * r * ef_m
    # interferência: campo médio na profundidade do filme
    P = tmm.Pilha.simples(solvente, [(filme, espessura)], substrato)
    zs = np.linspace(1, espessura - 1, 25)
    IL = tmm.campo_z(tmm.resolver(P, lamL), zs)
    IR = tmm.campo_z(tmm.resolver(P, lamR), zs)
    fz = float(np.mean(IL * IR))
    sinal_por_area = nv * espessura * acesso * soma * fz        # ∝ moléculas adsorvidas × EF
    area_interna = nv * espessura * acesso * np.sum(ws * 4 * np.pi * rs ** 2)
    res = Resultado(f"Sol-gel de {matriz} ({porosidade:.0%} poros) com {metal}")
    res.valores = {"índice efetivo do filme": n_f, "fração de NPs acessíveis": acesso,
                   "⟨EF⟩ nas NPs acessíveis": soma / np.sum(ws * 4 * np.pi * rs ** 2),
                   "área metálica acessível por área de filme": area_interna,
                   "fator de interferência médio no filme": fz,
                   "sinal relativo a monocamada em vidro liso": sinal_por_area}
    zz = np.linspace(-50, espessura + 50, 200)
    res.curvas["|E|² no filme (laser)"] = (zz, tmm.campo_z(tmm.resolver(P, lamL), zz), "z (nm)", "|E/E₀|²")
    res.ressalvas = ["Acessibilidade por percolação de poros esféricos sobrepostos (limiar ≈ 0,29) — modelo de "
                     "ordem de grandeza; medir por adsorção de corante ou elipsometria porosimétrica.",
                     "Partículas com o meio efetivo do filme em volta (poros cheios de solvente)."]
    return res
