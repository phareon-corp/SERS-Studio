"""Rotas A, B e C do plano de mestrado: vidro com metal nucleado (encapsulado), exposto por
ataque químico, e coloide ancorado na superfície. Inclui a evolução temporal (manchamento da
prata, contaminação do ouro) para a série de 1, 7, 30 e 90 dias.

Modelo da rota A/B (estereologia + campo calculado):
  • partículas esféricas de raio lognormal (r_g, σ_g), centros uniformes no volume com
    densidade n_v = f/⟨V⟩; superfície polida em z = 0, superfície atacada em z = −e;
  • cortadas pelo polimento (|z_c| < r): face metálica plana exposta, área π(r² − z_c²);
  • expostas pelo ataque: calota de área 2πr·h_exp; soltam-se se a parte ancorada < f_anc·2r;
  • enterradas a profundidade h: área efetiva A_ef(h) = ∫(EF − 1)dA sobre a superfície;
  • EF do substrato para uma monocamada que cobre tudo:
        EF_sub = 1 + [Σ_expostas A·(⟨EF⟩ − 1) + n_v ∫ A_ef(h) dh] / A
  Partículas expostas: Mie com meio efetivo n_ef = (n_vidro + n_sup)/2 (aproximação usual de
  partícula em interface). Partículas enterradas: Mie no vidro + condição de contorno.
"""
from __future__ import annotations

import numpy as np

from ..fisica import mie
from ..fisica import materiais as M
from ..geometria import geradores as G
from .base import (RESSALVAS_LOTE, Resultado, dimero_tabela, ef_area_enterrada, ef_esfera, lam_stokes,
                   lognormal_quadratura, n_real)


def _ef_exposta(metal, r, n_ef, lamL, lamR, d=1.0):
    return ef_esfera(metal, round(float(r), 2), round(float(n_ef), 4), lamL, lamR, d)


def vidro_nucleado(metal="Ag", vidro="TGZ", meio_superior="ar", raio_medio=15.0, sigma_g=1.3,
                   fracao_vol=1e-4, ataque_nm=0.0, frac_ancoragem=0.5, laser_nm=532.0, shift_cm=1363.0,
                   n_raios=7, n_prof=18, espessura_cupom_mm=2.0) -> Resultado:
    lamL, lamR = float(laser_nm), lam_stokes(laser_nm, shift_cm)
    n_g, n_s = n_real(vidro, lamL), n_real(meio_superior, lamL)
    n_ef = 0.5 * (n_g + n_s)
    nv = G.densidade_numerica(fracao_vol, raio_medio, sigma_g)          # 1/nm³
    rs, ws = lognormal_quadratura(raio_medio, sigma_g, n_raios)
    e = float(ataque_nm)
    S_exp = 0.0            # Σ A(⟨EF⟩−1) por nm² de superfície
    A_metal = 0.0          # área metálica exposta por nm²
    n_exp = 0.0
    n_solta = 0.0
    S_bur = 0.0
    for r, w in zip(rs, ws):
        ef_m, ef_x, _ = _ef_exposta(metal, r, n_ef, lamL, lamR)
        zc = np.linspace(-r - e, r, 200)            # centros que podem tocar a superfície atacada
        dz = zc[1] - zc[0]
        top = np.minimum(zc + r, 0.0)               # o polimento aparou tudo acima de 0
        h_exp = top - (-e)                           # altura exposta acima da superfície atual
        ancorada = (-e) - (zc - r)
        existe = (zc - r) < 0
        cortada0 = (zc + r) > 0                      # cortada pelo polimento: face plana em z = 0
        exposta = existe & ((h_exp > 0) | cortada0)
        solta = exposta & (ancorada < frac_ancoragem * 2 * r)
        fica = exposta & ~solta
        # área metálica exposta: face plana (se cortada) + calota lateral acima da superfície
        cortada = (zc + r) > 0
        face = np.where(cortada, np.pi * np.maximum(r * r - zc ** 2, 0), 0.0)
        # calota entre z = −e e z = top: área lateral 2πr·altura
        calota = 2 * np.pi * r * np.clip(h_exp, 0, None)
        area = np.where(fica, face + calota, 0.0)
        S_exp += w * nv * np.sum(area) * dz * (ef_m - 1)
        A_metal += w * nv * np.sum(area) * dz
        n_exp += w * nv * np.sum(fica) * dz
        n_solta += w * nv * np.sum(solta) * dz
        # enterradas: topo abaixo de −e, profundidade h = −e − (zc + r)
        hs = np.concatenate([[0.0], np.geomspace(0.3, 8 * r, n_prof)])
        Aef = np.array([ef_area_enterrada(metal, round(float(r), 2), round(n_g, 4), round(n_s, 4),
                                          round(float(h), 3), lamL, lamR) for h in hs])
        S_bur += w * nv * np.trapezoid(Aef, hs)
    EF_sub = 1.0 + S_exp + S_bur
    res = Resultado(f"Vidro {vidro} com {metal} nucleada" + (f" + ataque de {e:g} nm" if e > 0 else ""))
    res.valores = {
        "EF do substrato (monocamada uniforme)": EF_sub,
        "contribuição das expostas": S_exp,
        "contribuição das enterradas": S_bur,
        "⟨EF⟩ na superfície metálica exposta": ef_esfera(metal, round(raio_medio, 2), round(n_ef, 4), lamL, lamR)[0],
        "partículas expostas por µm²": n_exp * 1e6,
        "partículas soltas no ataque por µm²": n_solta * 1e6,
        "fração da área que é metal exposto": A_metal,
        "densidade volumétrica (por µm³)": nv * 1e9,
        "λ Stokes (nm)": lamR,
    }
    res.parametros = dict(metal=metal, vidro=vidro, meio_superior=meio_superior, raio_medio=raio_medio,
                          sigma_g=sigma_g, fracao_vol=fracao_vol, ataque_nm=ataque_nm,
                          frac_ancoragem=frac_ancoragem, laser_nm=laser_nm, shift_cm=shift_cm)
    # espectro de extinção previsto do cupom (UV-Vis) — partículas independentes no vidro
    lams = np.arange(320, 901, 5.0)
    cext = np.zeros_like(lams)
    for r, w in zip(rs, ws):
        esf = mie.Esfera.simples(r, M.com_tamanho(metal, r), vidro)
        cext += w * mie.espectro(esf, lams)["Cext"]
    absorb = nv * cext * espessura_cupom_mm * 1e6 / np.log(10)     # nm⁻³·nm²·nm
    res.curvas["UV-Vis previsto"] = (lams, absorb, "λ (nm)", f"absorbância (cupom de {espessura_cupom_mm} mm)")
    res.valores["pico LSPR no vidro (nm)"] = float(lams[np.argmax(cext)])
    res.valores["absorbância no pico"] = float(absorb.max())
    if absorb.max() > 4:
        res.avisos.append("Absorbância > 4 no pico: o cupom seria opaco na LSPR; o UV-Vis precisa de lâmina fina.")
    if res.valores["pico LSPR no vidro (nm)"] and abs(res.valores["pico LSPR no vidro (nm)"] - laser_nm) > 80:
        res.avisos.append("LSPR longe do laser: intensificação eletromagnética fraca nesse λ.")
    res.ressalvas = [
        "Interface tratada por condição de contorno local; reflexão múltipla (dipolo-imagem) desprezada.",
        "Partículas expostas modeladas como esferas num meio efetivo (n_vidro + n_sup)/2; a borda da face polida "
        "pode concentrar mais campo que a média da esfera (use DDA na aba Solvers para a forma real).",
        "Interação entre partículas desprezada (válido para separação ≫ raio; f ≲ 1%).",
    ] + RESSALVAS_LOTE
    return res


def curva_ataque(profundidades=(0, 2, 5, 10, 15, 20, 30, 40), **kw) -> Resultado:
    """Entregável do plano: EF em função da profundidade de ataque químico (rota B)."""
    efs, nexp, nsol = [], [], []
    for e in profundidades:
        r = vidro_nucleado(ataque_nm=e, **kw)
        efs.append(r.valores["EF do substrato (monocamada uniforme)"])
        nexp.append(r.valores["partículas expostas por µm²"])
        nsol.append(r.valores["partículas soltas no ataque por µm²"])
    res = Resultado("Curva EF × profundidade de ataque (rota B)")
    p = np.array(profundidades, float)
    res.curvas["EF do substrato"] = (p, np.array(efs), "profundidade de ataque (nm)", "EF do substrato")
    res.curvas["partículas expostas"] = (p, np.array(nexp), "profundidade de ataque (nm)", "partículas/µm²")
    res.curvas["partículas soltas"] = (p, np.array(nsol), "profundidade de ataque (nm)", "partículas/µm²")
    i = int(np.argmax(efs))
    res.valores = {"ataque ótimo (nm)": float(p[i]), "EF máximo": float(efs[i]), "EF sem ataque": float(efs[0])}
    res.ressalvas = ["Ataque uniforme, sem rugosidade adicional; a remoção real deve ser medida por AFM (degrau)."]
    return res


# ------------------------------------------------------------------ rota C
def coloide_ancorado(metal="Au", raio_medio=30.0, sigma_g=1.08, cobertura=0.15, substrato="TGZ", meio="ar",
                     laser_nm=785.0, shift_cm=1077.0, L=1500.0, semente=2, tabela=None) -> Resultado:
    lamL, lamR = float(laser_nm), lam_stokes(laser_nm, shift_cm)
    n_ef = 0.5 * (n_real(substrato, lamL) + n_real(meio, lamL))
    cel, est = G.coloide_ancorado(L, raio_medio, sigma_g, cobertura, metal, substrato, meio, semente=semente)
    gaps = est["gaps_nm"]
    tab = tabela or dimero_tabela(metal, raio_medio, n_ef, lamL, lamR)
    ef_iso = ef_esfera(metal, round(raio_medio, 2), round(n_ef, 4), lamL, lamR)[0]
    lg = np.log(tab["gap_nm"])
    # polarização aleatória no plano: ⟨cos⁴⟩ = ⟨sin⁴⟩ = 3/8 (termos cruzados desprezados)
    efp = np.exp(np.interp(np.log(np.clip(gaps, tab["gap_nm"][0], None)), lg, np.log(tab["EF_medio_par"])))
    efq = np.exp(np.interp(np.log(np.clip(gaps, tab["gap_nm"][0], None)), lg, np.log(tab["EF_medio_perp"])))
    ef_part = np.where(gaps > tab["gap_nm"][-1], ef_iso, 0.375 * efp + 0.375 * efq + 0.25 * ef_iso)
    area_part = 4 * np.pi * np.array([o.raio for o in cel.objetos]) ** 2
    ef_superficie_metal = float(np.sum(ef_part * area_part) / np.sum(area_part))
    A = L * L
    EF_sub = 1 + np.sum(area_part * (ef_part - 1)) / A
    res = Resultado(f"Coloide de {metal} ancorado em {substrato} (cobertura {est['cobertura']:.2f})")
    res.valores = {"EF do substrato (monocamada uniforme)": float(EF_sub),
                   "⟨EF⟩ na superfície metálica": ef_superficie_metal, "⟨EF⟩ esfera isolada": ef_iso,
                   "partículas por µm²": est["densidade_por_um2"], "cobertura": est["cobertura"],
                   "gap mediano (nm)": float(np.median(gaps)), "fração com gap < 5 nm": float(np.mean(gaps < 5))}
    res.distribuicoes["EF por partícula"] = (ef_part, area_part / area_part.sum())
    res.distribuicoes["gaps (nm)"] = (gaps, None)
    res.curvas["EF médio do dímero ∥"] = (tab["gap_nm"], tab["EF_medio_par"], "gap (nm)", "⟨EF⟩")
    res.curvas["EF no centro do gap"] = (tab["gap_nm"], tab["EF_centro_gap"], "gap (nm)", "EF")
    res.celula = cel
    res.ressalvas = ["Pares tratados como dímeros isolados com o vizinho mais próximo (trímeros e cadeias ignorados).",
                     "Substrato via meio efetivo (n_sub + n_sup)/2; para a interface rigorosa use DDA com imagem ou FDFD.",
                     "Polarização média ⟨cos⁴⟩ = 3/8; termos cruzados ∥/⟂ desprezados."]
    return res


# ------------------------------------------------------------------ evolução temporal
def espessura_mancha_nm(t_dias, taxa_1dia=0.45, expoente=0.75):
    """Ag₂S em ar de laboratório: 0,1 nm em 1 h, 0,3–0,6 nm em 1 dia, 1,5–3 nm em 1 semana,
    ≥6 nm em 1 mês (Bennett et al., J. Appl. Phys. 40, 3351, 1969). Lei de potência ajustada."""
    return taxa_1dia * np.power(np.maximum(np.asarray(t_dias, float), 0), expoente)


def estabilidade(metal="Ag", raio=15.0, meio="ar", n_ef=1.5, laser_nm=532.0, shift_cm=1363.0,
                 dias=None, taxa_1dia=0.45, expoente=0.75, contaminacao_nm=1.0, tau_contam_dias=3.0,
                 protegida=False) -> Resultado:
    """EF(t) de uma partícula exposta: Ag forma casca de Ag₂S (consome prata: expansão 1,665×);
    Au acumula contaminação orgânica c(t) = c∞(1 − e^{−t/τ}) que afasta o analito.
    'protegida' = enterrada (rota A): não muda."""
    lamL, lamR = float(laser_nm), lam_stokes(laser_nm, shift_cm)
    dias = np.asarray(dias if dias is not None else np.r_[0, np.geomspace(1 / 24, 90, 30)], float)
    ef = []
    esp = []
    for t in dias:
        if protegida:
            s, core, casca = 0.0, raio, None
        elif metal.startswith("Ag"):
            s = float(espessura_mancha_nm(t, taxa_1dia, expoente))
            core = max(raio - s / 1.665, 1.0)
            casca = (core + s, "Ag2S")
        else:
            s = contaminacao_nm * (1 - np.exp(-t / tau_contam_dias))
            core = raio
            casca = (raio + s, "monocamada") if s > 0.01 else None
        mat = M.com_tamanho(metal, core)
        camadas = [mie.Camada(core, mat)] + ([mie.Camada(*casca)] if casca else [])
        e = mie.Esfera(camadas, n_ef)
        r = mie.intensificacao_superficie(e, lamL, lamR, 1.0, n_theta=24, n_phi=48)
        ef.append(r["EF_medio"])
        esp.append(s)
    ef = np.array(ef)
    res = Resultado(f"Estabilidade de {metal} {'enterrada' if protegida else 'exposta'} ({raio:g} nm)")
    res.curvas["EF relativo"] = (dias, ef / ef[0], "tempo (dias)", "EF(t)/EF(0)")
    res.curvas["camada (nm)"] = (dias, np.array(esp), "tempo (dias)", "espessura (nm)")
    for d in (1, 7, 30, 90):
        res.valores[f"EF relativo em {d} d"] = float(np.interp(d, dias, ef / ef[0]))
    res.ressalvas = ["Taxa de manchamento depende de H₂S/COS do ambiente (até 5× maior em ambiente doméstico); "
                     "a série de 90 dias mede o valor real.",
                     "Índice do Ag₂S só medido em 300–400 nm (Bennett 1970); acima é estimativa."]
    return res
