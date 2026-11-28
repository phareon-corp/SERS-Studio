"""Estatística de SERS: hot spots, uniformidade de mapas, planejamento de experimentos,
limites de detecção e ensaio celular imuno-SERS.

Referências: Le Ru, Etchegoin & Meyer, J. Chem. Phys. 125, 204701 (2006) — estatística de
hot spots; Natan, Faraday Discuss. 132, 321 (2006) — uniformidade; IUPAC (Currie 1995) —
LOD; dossiê do projeto, seções 18 e 20.
"""
from __future__ import annotations

import numpy as np
from scipy import stats
from scipy.optimize import brentq

# ------------------------------------------------------------------ hot spots

def lei_potencia_truncada(EF_max=1.9e10, EF_medio=6.7e7, n=2_000_000, semente=0, k=None):
    """Distribuição p(EF) ∝ EF^{−(1+k)} em [EF_min, EF_max] (Le Ru 2006). Se k não for dado,
    ajusta k e EF_min para reproduzir EF_max e a média; devolve amostras e a curva
    'fração do sinal × fração das moléculas mais intensas'."""
    rng = np.random.default_rng(semente)

    def media(kk, emin):
        if abs(kk - 1) < 1e-9:
            return emin * np.log(EF_max / emin) / (1 - emin / EF_max)
        return kk / (kk - 1) * (emin ** kk * (EF_max ** (1 - kk) - emin ** (1 - kk))) / (1 - (emin / EF_max) ** kk) * -1
    if k is None:
        k = 0.128
    emin = brentq(lambda e: media(k, e) - EF_medio, 1e-3, EF_medio * 0.999)
    u = rng.random(n)
    a = emin ** -k
    b = EF_max ** -k
    ef = (a - u * (a - b)) ** (-1 / k)
    s = np.sort(ef)[::-1]
    frac_sinal = np.cumsum(s) / s.sum()
    frac_mol = np.arange(1, n + 1) / n
    i80 = int(np.searchsorted(frac_sinal, 0.8))
    return {"amostras": ef, "k": k, "EF_min": emin, "frac_moleculas_80pct": float(frac_mol[i80]),
            "curva": (frac_mol[::max(n // 2000, 1)], frac_sinal[::max(n // 2000, 1)]),
            "max_sobre_media": float(EF_max / np.mean(ef))}


def sinal_por_ponto(ef_amostras, moleculas_por_ponto, n_pontos=2000, semente=0):
    """Soma de EF de N moléculas por ponto (N Poisson) — mostra por que pontos com poucas
    moléculas são dominados por eventos raros de hot spot."""
    rng = np.random.default_rng(semente)
    out = np.zeros(n_pontos)
    for i in range(n_pontos):
        N = rng.poisson(moleculas_por_ponto)
        if N:
            out[i] = np.sum(rng.choice(ef_amostras, N))
    return out


# ------------------------------------------------------------------ uniformidade / mapas

def mapa_uniformidade(centros_xy, ef_por_particula, L_nm, diametro_spot_um=1.0, n_grade=20, ruido_cv=0.0,
                      semente=0):
    """Mapa de intensidade SERS varrendo um spot gaussiano sobre a célula (periódica).
    Devolve o mapa e o RSD — a métrica que separa substrato utilizável de curiosidade."""
    rng = np.random.default_rng(semente)
    c = np.asarray(centros_xy, float)
    ef = np.asarray(ef_por_particula, float)
    xs = np.linspace(0, L_nm, n_grade, endpoint=False)
    w = diametro_spot_um * 1e3 / 2.3548 * 2 / 2      # σ ≈ FWHM/2,3548 com FWHM = diâmetro
    M = np.zeros((n_grade, n_grade))
    for i, x in enumerate(xs):
        for j, y in enumerate(xs):
            d = c - np.array([x, y])
            d -= L_nm * np.round(d / L_nm)
            M[j, i] = np.sum(ef * np.exp(-0.5 * np.sum(d * d, 1) / w ** 2))
    if ruido_cv > 0:
        M *= 1 + ruido_cv * rng.standard_normal(M.shape)
    return {"mapa": M, "RSD": float(np.std(M) / np.mean(M)), "x_nm": xs}


def rsd_por_tamanho_de_spot(centros_xy, ef_por_particula, L_nm, spots_um=(0.3, 0.5, 1, 2, 5, 10)):
    out = []
    for s in spots_um:
        out.append(mapa_uniformidade(centros_xy, ef_por_particula, max(L_nm, 3 * s * 1e3), s, 12)["RSD"])
    return np.array(spots_um), np.array(out)


def rsd_esperado(ef_por_particula, densidade_por_um2, diametro_spot_um):
    """RSD analítico de um processo de Poisson marcado num spot gaussiano:
    RSD² = ⟨EF²⟩ / (⟨EF⟩² · n · A_ef), A_ef = 2π σ²·... (área efetiva do spot gaussiano = 2πσ²·2 para o
    quadrado do peso). Útil para conferir a simulação do mapa."""
    ef = np.asarray(ef_por_particula, float)
    s = diametro_spot_um / 2.3548
    A_ef = np.pi * s ** 2 * 4 / 1     # ∫w² = πσ²; (∫w)²/∫w² = 4πσ²
    return float(np.sqrt(np.mean(ef ** 2) / np.mean(ef) ** 2 / (densidade_por_um2 * A_ef)))


# ------------------------------------------------------------------ planejamento

def poder_welch(delta_rel, cv_a, cv_b, n, alfa=0.05, m_testes=1):
    """Poder do teste t de Welch para detectar diferença relativa delta entre médias, com CVs
    dados e n por grupo (correção de Bonferroni para m testes)."""
    a = alfa / m_testes
    s2 = (cv_a ** 2 + cv_b ** 2 * (1 + delta_rel) ** 2) / n
    se = np.sqrt(s2)
    df = s2 ** 2 / ((cv_a ** 2 / n) ** 2 / (n - 1) + ((cv_b * (1 + delta_rel)) ** 2 / n) ** 2 / (n - 1))
    tc = stats.t.ppf(1 - a / 2, df)
    nc = delta_rel / se
    return float(1 - stats.nct.cdf(tc, df, nc) + stats.nct.cdf(-tc, df, nc))


def n_necessario(delta_rel, cv_a, cv_b, poder=0.8, alfa=0.05, m_testes=1, n_max=500):
    for n in range(2, n_max + 1):
        if poder_welch(delta_rel, cv_a, cv_b, n, alfa, m_testes) >= poder:
            return n
    return None


def lod_curva(concs, sinais, branco_sd, k=3.0):
    """LOD pela curva de calibração log-log (ajuste linear em log) e critério k·σ do branco."""
    c = np.asarray(concs, float)
    s = np.asarray(sinais, float)
    ok = s > 0
    p = np.polyfit(np.log10(c[ok]), np.log10(s[ok]), 1)
    alvo = k * branco_sd
    lod = 10 ** ((np.log10(alvo) - p[1]) / p[0])
    return {"inclinacao_loglog": float(p[0]), "LOD_M": float(lod), "ajuste": p}


def isoterma_langmuir(conc_M, K_M=1e6, s_max=1.0):
    """Cobertura de adsorção do analito na superfície metálica (θ = Kc/(1 + Kc))."""
    c = np.asarray(conc_M, float)
    return s_max * K_M * c / (1 + K_M * c)


# ------------------------------------------------------------------ ensaio celular imuno-SERS

def ocupacao_langmuir(C_M, Kd_M, t_s=None, kon=3e5):
    """θ de equilíbrio ou no tempo t (cinética de 1ª ordem)."""
    C = np.asarray(C_M, float)
    theta_eq = C / (C + Kd_M)
    if t_s is None:
        return theta_eq
    koff = kon * Kd_M
    return theta_eq * (1 - np.exp(-(kon * C + koff) * np.asarray(t_s, float)))


def capacidade_esterica(diametro_celula_um=15.0, diametro_tag_nm=60.0, empacotamento=0.547):
    A = np.pi * diametro_celula_um ** 2 * 1e6
    return float(empacotamento * A / (np.pi * (diametro_tag_nm / 2) ** 2))


def simular_celulas(n_celulas, epitopos_medio, cv_epitopos, theta, eficiencia_marcacao, cap_esterica,
                    sigma_brilho, inespecifico_medio, semente=0):
    """Tags por célula: Poisson(min(epítopos·θ·η, capacidade) + inespecífico); brilho lognormal.
    Devolve sinal do canal alvo e do canal isotipo (mesmo inespecífico, sem epítopos)."""
    rng = np.random.default_rng(semente)
    ep = rng.lognormal(np.log(max(epitopos_medio, 1e-9)), cv_epitopos, n_celulas) if epitopos_medio > 0 else np.zeros(n_celulas)
    lam = np.minimum(ep * theta * eficiencia_marcacao, cap_esterica) + inespecifico_medio
    N = rng.poisson(lam)
    Ni = rng.poisson(inespecifico_medio, n_celulas)

    def soma(Nv):
        out = np.zeros(len(Nv))
        for i, nn in enumerate(Nv):
            if nn:
                out[i] = rng.lognormal(-sigma_brilho ** 2 / 2, sigma_brilho, nn).sum()
        return out
    return {"alvo": soma(N), "isotipo": soma(Ni), "tags": N}


def cv_poisson_composto(n_tags, sigma_brilho):
    return np.sqrt(np.exp(np.asarray(sigma_brilho, float) ** 2) / np.asarray(n_tags, float))


def roc(pos, neg):
    """Curva ROC e AUC (Mann-Whitney)."""
    pos, neg = np.asarray(pos), np.asarray(neg)
    lim = np.unique(np.r_[pos, neg])[::-1]
    tpr = np.array([np.mean(pos >= t) for t in lim])
    fpr = np.array([np.mean(neg >= t) for t in lim])
    auc = stats.mannwhitneyu(pos, neg).statistic / (len(pos) * len(neg))
    return {"fpr": np.r_[0, fpr, 1], "tpr": np.r_[0, tpr, 1], "AUC": float(auc)}


def bonferroni(pvals, alfa=0.05):
    p = np.asarray(pvals, float)
    return p < alfa / len(p)


def welch(a, b):
    r = stats.ttest_ind(a, b, equal_var=False)
    return {"t": float(r.statistic), "p": float(r.pvalue)}
