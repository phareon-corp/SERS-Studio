"""Nanotags SERS (Linha 2) e leitor de poucos canais.

Nanotag: núcleo metálico + camada de repórter + casca (sílica/PEG) num meio (citoplasma,
tampão). O EF é avaliado DENTRO da camada do repórter (Mie multicamada exato). O brilho por
tag é N_rep · σ · EF; a dispersão de brilho do lote vem da distribuição de tamanhos e da
fração de agregados (dímeros com gap metal–metal = 2·(repórter + casca), multiesfera).

Leitor: repórteres (lorentzianas) convoluídos com a resolução, filtros passa-banda
gaussianos de largura w, matriz de contaminação A (canais × repórteres), número de condição
κ(A) e propagação de ruído Cov(ĉ) = σ²(AᵀA)⁻¹ (dossiê, seção 14).
"""
from __future__ import annotations

import itertools

import numpy as np

from ..espectros import biblioteca as bib
from ..fisica import mie
from ..fisica import materiais as M
from ..fisica.constantes import deslocamento_para_nm
from .base import Resultado, dimero_tabela, lam_stokes, n_real


def nanotag(metal="Au", raio_nucleo=30.0, sigma_g=1.08, reporter="4-MBA", camada_rep_nm=1.0, casca_nm=10.0,
            casca="silica-casca", meio="citoplasma", laser_nm=785.0, fracao_dimeros=0.05, n_mc=4000,
            semente=0, correcao_tamanho=True) -> Resultado:
    mol = bib.molecula(reporter)
    shift = mol.banda_principal
    lamL, lamR = float(laser_nm), lam_stokes(laser_nm, shift)
    rng = np.random.default_rng(semente)

    def ef_tag(rc):
        mat = M.com_tamanho(metal, rc) if correcao_tamanho else metal
        e = mie.Esfera([mie.Camada(rc, mat), mie.Camada(rc + camada_rep_nm, "monocamada"),
                        mie.Camada(rc + camada_rep_nm + casca_nm, casca)], meio)
        r = mie.intensificacao_superficie(e, lamL, lamR, raio_avaliacao_nm=rc + camada_rep_nm / 2,
                                          n_theta=24, n_phi=48)
        return r["EF_medio"], r["EF_max"]

    rq = raio_nucleo * np.exp(np.log(sigma_g) * np.linspace(-2.5, 2.5, 9))
    efq = np.array([ef_tag(r)[0] for r in rq])
    ef0, efmax = ef_tag(raio_nucleo)
    # dímeros: núcleos nus num meio com o índice da casca (gap preenchido por sílica)
    n_casca = n_real(casca, lamL)
    gap = 2 * (camada_rep_nm + casca_nm)
    tab = dimero_tabela(metal, raio_nucleo, n_casca, lamL, lamR, gaps=[gap], d=camada_rep_nm / 2)
    ef_dim = 0.375 * (tab["EF_medio_par"][0] + tab["EF_medio_perp"][0]) + 0.25 * ef0
    # Monte Carlo de brilho por partícula
    r = raio_nucleo * np.exp(np.log(sigma_g) * rng.standard_normal(n_mc))
    ef = np.exp(np.interp(np.log(r), np.log(rq), np.log(efq)))
    nrep = 4 * np.pi * (r + camada_rep_nm / 2) ** 2 / mol.area_nm2
    brilho = nrep * ef
    dim = rng.random(n_mc) < fracao_dimeros
    brilho[dim] = 2 * nrep[dim] * ef_dim * ef[dim] / ef0
    cv = np.std(brilho) / np.mean(brilho)
    sig_ln = np.std(np.log(brilho))
    res = Resultado(f"Nanotag {metal} Ø{2 * raio_nucleo:g} nm + {reporter} + {casca_nm:g} nm de casca em {meio}")
    res.valores = {"⟨EF⟩ na camada do repórter": ef0, "EF máximo no repórter": efmax,
                   "repórteres por tag": float(4 * np.pi * (raio_nucleo + camada_rep_nm / 2) ** 2 / mol.area_nm2),
                   "EF médio de dímero (gap preenchido)": float(ef_dim), "gap metal–metal no dímero (nm)": gap,
                   "CV do brilho do lote": float(cv), "σ log-normal do brilho": float(sig_ln),
                   "brilho relativo médio (N·EF)": float(np.mean(brilho))}
    res.distribuicoes["brilho por tag (N·EF)"] = (brilho, None)
    res.curvas["⟨EF⟩ × raio do núcleo"] = (rq, efq, "raio do núcleo (nm)", "⟨EF⟩ no repórter")
    lams = np.arange(400, 1001, 5.0)
    e = mie.Esfera([mie.Camada(raio_nucleo, metal), mie.Camada(raio_nucleo + camada_rep_nm, "monocamada"),
                    mie.Camada(raio_nucleo + camada_rep_nm + casca_nm, casca)], meio)
    res.curvas["extinção do tag"] = (lams, mie.espectro(e, lams)["Qext"], "λ (nm)", "Q_ext")
    res.ressalvas = ["Dímero calculado com núcleos nus num meio de índice da casca (a interface casca/meio externo "
                     "é desprezada no cálculo do par).",
                     "σ do repórter e área por molécula são valores de literatura (biblioteca) — medir por lote.",
                     "A σ log-normal do brilho alimenta o modelo de Poisson composto do ensaio celular."]
    return res


# ------------------------------------------------------------------ leitor
def matriz_canais(reporters, laser_nm=785.0, largura_filtro_nm=3.5, fwhm_banda_cm=15.0, centros_nm=None,
                  eixo_cm=None):
    """A[i,k] = fração do sinal do repórter k no canal i. Canais centrados na banda 'privativa'
    de cada repórter (a mais forte que menos coincide com as dos outros), se não dados."""
    eixo = np.arange(300, 2400, 0.5) if eixo_cm is None else eixo_cm
    lam = deslocamento_para_nm(laser_nm, eixo)
    S = []
    for k in reporters:
        m = bib.molecula(k)
        s = m.espectro(eixo)
        b = [bb for bb in m.bandas]
        S.append(s / np.trapezoid(s, lam))
    S = np.array(S)
    if centros_nm is None:
        centros = []
        for i, k in enumerate(reporters):
            m = bib.molecula(k)
            outros = S[[j for j in range(len(reporters)) if j != i]].sum(0) if len(reporters) > 1 else 0
            melhor, val = None, -np.inf
            for bb in m.bandas:
                l = deslocamento_para_nm(laser_nm, bb.pos)
                sc = bb.rel - 0.8 * np.interp(l, lam[::-1], (outros if np.ndim(outros) else np.zeros_like(lam))[::-1]) / S[i].max()
                if sc > val:
                    melhor, val = l, sc
            centros.append(melhor)
    else:
        centros = list(centros_nm)
    sigma = largura_filtro_nm / 2.3548
    A = np.zeros((len(centros), len(reporters)))
    dl = np.abs(np.gradient(lam))
    for i, c in enumerate(centros):
        T = np.exp(-0.5 * ((lam - c) / sigma) ** 2)
        for k in range(len(reporters)):
            A[i, k] = np.sum(S[k] * T * dl)
    return A, np.array(centros), S, lam


def leitor(reporters=("MGITC", "DTNB", "4-MPy"), laser_nm=785.0, larguras_nm=(1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8),
           ruido_relativo=0.05) -> Resultado:
    res = Resultado(f"Leitor de {len(reporters)} canais em {laser_nm:g} nm")
    conds, retidos = [], []
    for w in larguras_nm:
        A, c, _, _ = matriz_canais(reporters, laser_nm, w)
        conds.append(np.linalg.cond(A))
        retidos.append(float(np.mean(np.diag(A))))
    i = int(np.argmin(np.array(conds) / np.sqrt(np.array(retidos))))
    A, centros, S, lam = matriz_canais(reporters, laser_nm, larguras_nm[i])
    An = A / A.sum(axis=0, keepdims=True)
    cov = ruido_relativo ** 2 * np.linalg.inv(A.T @ A)
    res.valores = {"largura ótima (nm)": float(larguras_nm[i]), "κ na largura ótima": float(conds[i]),
                   "sinal retido no canal próprio": float(retidos[i]),
                   "amplificação de ruído média": float(np.sqrt(np.mean(np.diag(cov))) / ruido_relativo)}
    res.curvas["número de condição"] = (np.array(larguras_nm), np.array(conds), "largura do filtro (nm)", "κ(A)")
    res.curvas["sinal retido"] = (np.array(larguras_nm), 100 * np.array(retidos), "largura do filtro (nm)", "% no canal")
    res.parametros = {"reporters": list(reporters), "centros_nm": centros.tolist(), "matriz": An.tolist()}
    return res


def melhor_conjunto(candidatos, n, laser_nm=785.0, largura_nm=3.0):
    """Busca exaustiva do conjunto de n repórteres com menor κ (como o dossiê, Tabela da seção 3)."""
    melhor = None
    for comb in itertools.combinations(candidatos, n):
        A, *_ = matriz_canais(comb, laser_nm, largura_nm)
        k = np.linalg.cond(A)
        if melhor is None or k < melhor[1]:
            melhor = (comb, k)
    return melhor
