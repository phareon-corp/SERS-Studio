"""Processos dependentes do tempo que mudam o sinal SERS.

1. Crescimento das partículas no tratamento térmico (maturação de Ostwald, LSW):
       ⟨r⟩³ − r₀³ = K(T)·t ,  K = K₀ exp(−E_a/k_BT) ,  n_v ∝ 1/t (metal conservado)
   Lifshitz & Slyozov (1961); Wagner (1961). K e E_a não foram medidos para o TGZ: entram
   como parâmetros e o programa ajusta K a uma posição/largura de LSPR medida, se houver.
2. Aquecimento plasmônico sob o laser (Govorov & Richardson, Nano Today 2, 30, 2007):
       ΔT_partícula = σ_abs I / (4π κ R)
       ΔT_coletivo (spot de raio w, densidade areal n_A) ≈ σ_abs I n_A w / (2 κ_ef)
3. Fotodegradação do corante (1ª ordem) e formação de carbono amorfo:
       dN/dt = −σ_abs,mol · φ_b · F · N        (F = fluxo de fótons local, × |E|² perto do metal)
   φ_b da R6G ~ 10⁻⁶–10⁻⁷ em solução (fotoestável); seco sobre metal aquecido é maior —
   parâmetro. Carbono: taxa de Arrhenius na temperatura local (limiar efetivo).
4. Cinética de ligação de nanotags (Langmuir) — ver estatistica.analises.ocupacao_langmuir.
"""
from __future__ import annotations

import numpy as np

from . import mie
from . import materiais as M
from .constantes import H, C, KB

KAPPA = {"agua": 0.6, "TGZ": 0.8, "SiO2": 1.4, "BK7": 1.1, "soda-cal": 1.0, "ar": 0.026,
         "PMMA": 0.19, "PDMS": 0.15, "PS": 0.14, "PVA": 0.2}       # W/(m·K), valores de manual


def ostwald(r0_nm=2.0, K_nm3_h=500.0, t_h=None, sigma_lsw=1.0):
    """Raio médio, densidade relativa e distribuição LSW normalizada ao longo do tempo."""
    t = np.asarray(t_h if t_h is not None else np.linspace(0, 24, 49), float)
    r = (r0_nm ** 3 + K_nm3_h * t) ** (1 / 3)
    nv_rel = (r0_nm / r) ** 3
    return {"t_h": t, "raio_medio_nm": r, "densidade_relativa": nv_rel}


def distribuicao_lsw(u):
    """Distribuição assintótica de Lifshitz-Slyozov-Wagner em u = r/⟨r⟩ (suporte u < 1,5)."""
    u = np.asarray(u, float)
    out = np.zeros_like(u)
    s = (u > 0) & (u < 1.5)
    us = u[s]
    out[s] = (4 / 9) * us ** 2 * (3 / (3 + us)) ** (7 / 3) * (1.5 / (1.5 - us)) ** (11 / 3) * np.exp(-us / (1.5 - us))
    return out / np.trapezoid(out, u) if out.sum() > 0 else out


def evolucao_tratamento(metal="Ag", vidro="TGZ", r0_nm=2.0, K_nm3_h=500.0, fracao_vol=1e-5, t_h=None,
                        laser_nm=532.0, lams=None, espessura_mm=1.0):
    """Espectro de extinção e EF de superfície ao longo do tratamento térmico."""
    ev = ostwald(r0_nm, K_nm3_h, t_h)
    lams = np.arange(320, 801, 4.0) if lams is None else lams
    u = np.linspace(0.05, 1.49, 15)
    pu = distribuicao_lsw(u)
    pu = pu / pu.sum()
    ext, ef = [], []
    for rm in ev["raio_medio_nm"]:
        c = np.zeros_like(lams)
        e_ = 0.0
        vol = np.sum(pu * (u * rm) ** 3) * 4 / 3 * np.pi
        nv = fracao_vol / vol
        for ui, pi in zip(u, pu):
            r = max(ui * rm, 0.5)
            esf = mie.Esfera.simples(r, M.com_tamanho(metal, r), vidro)
            c += pi * mie.espectro(esf, lams)["Cext"]
        ext.append(nv * c * espessura_mm * 1e6 / np.log(10))
        esf = mie.Esfera.simples(rm, M.com_tamanho(metal, rm), vidro)
        ef.append(mie.intensificacao_superficie(esf, laser_nm, laser_nm * 1.05, 1.0, 16, 32)["EF_medio"])
    ev.update({"lam_nm": lams, "absorbancia": np.array(ext), "EF_medio": np.array(ef),
               "pico_nm": lams[np.argmax(np.array(ext), axis=1)]})
    return ev


def ajustar_K(t_h_medido, pico_nm_medido, metal="Ag", vidro="TGZ", r0_nm=2.0, Ks=None):
    """Escolhe K que melhor reproduz posições de pico de LSPR medidas em diferentes tempos."""
    Ks = np.geomspace(10, 1e5, 25) if Ks is None else Ks
    erros = []
    for K in Ks:
        ev = evolucao_tratamento(metal, vidro, r0_nm, K, t_h=np.asarray(t_h_medido, float), lams=np.arange(330, 701, 3.0))
        erros.append(np.mean((ev["pico_nm"] - np.asarray(pico_nm_medido)) ** 2))
    i = int(np.argmin(erros))
    return {"K_nm3_h": float(Ks[i]), "rms_nm": float(np.sqrt(erros[i])), "Ks": Ks, "erros": np.array(erros)}


def aquecimento(metal="Ag", raio_nm=15.0, meio="TGZ", laser_nm=532.0, potencia_mW=1.0, diametro_spot_um=1.0,
                densidade_por_um2=10.0):
    esf = mie.Esfera.simples(raio_nm, M.com_tamanho(metal, raio_nm), meio)
    cabs = mie.resolver(esf, laser_nm).secoes()["Cabs"] * 1e-18                  # m²
    I = potencia_mW * 1e-3 / (np.pi * (diametro_spot_um * 1e-6 / 2) ** 2)         # W/m²
    k = KAPPA.get(meio, 1.0)
    dT1 = cabs * I / (4 * np.pi * k * raio_nm * 1e-9)
    w = diametro_spot_um * 1e-6 / 2
    nA = densidade_por_um2 * 1e12
    dTc = cabs * I * nA * w / (2 * k)
    return {"C_abs_nm2": cabs * 1e18, "I_W_cm2": I * 1e-4, "dT_particula_K": float(dT1), "dT_coletivo_K": float(dTc)}


def fotodegradacao(t_s, potencia_mW=1.0, diametro_spot_um=1.0, laser_nm=532.0, eps_M_cm=116000.0,
                   phi_b=1e-6, fator_campo=1.0, T_local_K=300.0, Ea_carbono_eV=1.0, A_carbono_s=1e12):
    """Fração de corante restante e fração carbonizada ao longo do tempo de exposição."""
    t = np.asarray(t_s, float)
    sigma = 3.82e-21 * eps_M_cm                  # cm² (σ = 1000 ln10 ε / N_A)
    F = potencia_mW * 1e-3 / (np.pi * (diametro_spot_um * 1e-4 / 2) ** 2) / (H * C / (laser_nm * 1e-9))
    k_b = sigma * phi_b * F * fator_campo
    k_c = A_carbono_s * np.exp(-Ea_carbono_eV * 1.602e-19 / (KB * T_local_K))
    restante = np.exp(-(k_b + k_c) * t)
    carbono = k_c / max(k_b + k_c, 1e-300) * (1 - restante)
    return {"t_s": t, "corante_restante": restante, "carbono": carbono, "k_bleach_s": k_b, "k_carbono_s": k_c,
            "fluxo_fotons_cm2_s": F}


def serie_temporal_espectros(n=10, t_cada_s=1.0, **kw):
    """Protocolo do relatório: 10 espectros consecutivos no mesmo ponto — intensidade relativa
    da banda 1363 e da banda G do carbono esperadas em cada um."""
    t = (np.arange(n) + 0.5) * t_cada_s
    r = fotodegradacao(t, **kw)
    return {"espectro": np.arange(1, n + 1), "banda_R6G_rel": r["corante_restante"], "carbono_rel": r["carbono"]}
