"""Emissor dipolar perto de uma esfera (homogênea ou multicamada): taxas e rendimento quântico.

Solução exata de Mie para as taxas de decaimento total e radiativa de um dipolo radial (⊥) ou
tangencial (∥) a distância r do centro (fora da esfera):
    Kim, Leung & George, Surf. Sci. 195, 1 (1988); Ruppin, J. Chem. Phys. 76, 1681 (1982).
Com B_n = −a_n e A_n = −b_n (coeficientes de BH com o sinal de "reflexão"):
    Γ⊥/Γ0   = 1 + (3/2) Re Σ n(n+1)(2n+1) B_n [h_n(y)/y]²
    Γ∥/Γ0   = 1 + (3/4) Re Σ (2n+1) { A_n h_n(y)² + B_n ([y h_n]'/y)² }
    Γ⊥r/Γ0  = (3/2) Σ n(n+1)(2n+1) |(j_n + B_n h_n)/y|²
    Γ∥r/Γ0  = (3/4) Σ (2n+1) { |j_n + A_n h_n|² + |([y j_n]' + B_n [y h_n]')/y|² }
O sinal é conferido no teste: para esfera sem perdas, Γ_total = Γ_radiativa.

Rendimento modificado (Γ_int = taxa não radiativa intrínseca, inalterada pelo metal):
    q = Γr / (Γtot + Γ0 (1 − q0)/q0)
Intensificação de fluorescência para orientação aleatória e excitação pelo campo local:
    F = (|E_r|² q⊥ + |E_t|² q∥) / (|E0|² q0)
"""
from __future__ import annotations

import numpy as np
from scipy.special import spherical_jn, spherical_yn

from . import mie


def _h(n, y):
    return spherical_jn(n, y) + 1j * spherical_yn(n, y)


def _dyh(n, y):          # [y h_n(y)]'
    return _h(n, y) + y * (spherical_jn(n, y, True) + 1j * spherical_yn(n, y, True))


def _dyj(n, y):
    return spherical_jn(n, y) + y * spherical_jn(n, y, True)


def taxas(esfera: mie.Esfera, lam_emissao_nm: float, r_nm, nmax: int | None = None) -> dict:
    """Taxas normalizadas à taxa radiativa no meio livre, para r (escalar ou array, nm)."""
    r = np.atleast_1d(np.asarray(r_nm, float))
    s = mie.resolver(esfera, lam_emissao_nm, nmax=nmax, extra_campo=25)
    n = np.arange(1, s.nmax + 1)[:, None]
    y = s.k * r[None, :]
    B = -s.a[:, None]
    A = -s.b[:, None]
    h, dh, j, dj = _h(n, y), _dyh(n, y), spherical_jn(n, y), _dyj(n, y)
    perp_t = 1 + 1.5 * np.real(np.sum(n * (n + 1) * (2 * n + 1) * B * (h / y) ** 2, axis=0))
    par_t = 1 + 0.75 * np.real(np.sum((2 * n + 1) * (A * h ** 2 + B * (dh / y) ** 2), axis=0))
    perp_r = 1.5 * np.sum(n * (n + 1) * (2 * n + 1) * abs((j + B * h) / y) ** 2, axis=0)
    par_r = 0.75 * np.sum((2 * n + 1) * (abs(j + A * h) ** 2 + abs((dj + B * dh) / y) ** 2), axis=0)
    return {"r_nm": r, "perp_total": perp_t, "par_total": par_t, "perp_rad": perp_r, "par_rad": par_r,
            "perp_nr": perp_t - perp_r, "par_nr": par_t - par_r}


def rendimento(t: dict, q0: float) -> dict:
    """Rendimento quântico modificado (⊥, ∥, média isotrópica) para rendimento intrínseco q0."""
    gi = (1 - q0) / q0
    qp = t["perp_rad"] / (t["perp_total"] + gi)
    qa = t["par_rad"] / (t["par_total"] + gi)
    return {"q_perp": qp, "q_par": qa, "q_iso": (qp + 2 * qa) / 3}


def intensificacao_fluorescencia(esfera: mie.Esfera, lam_exc_nm: float, lam_em_nm: float,
                                 distancia_nm: float, q0: float, n_theta=32, n_phi=64) -> dict:
    """F médio sobre a superfície a uma distância d (orientação aleatória dos emissores)."""
    R = esfera.raio + distancia_nm
    P, W = mie.pontos_esfera(R, n_theta, n_phi)
    sE = mie.resolver(esfera, lam_exc_nm, extra_campo=10)
    E = sE.campo(P)
    u = P / R
    Er2 = abs(np.sum(E * u, axis=1)) ** 2
    Et2 = np.sum(abs(E) ** 2, axis=1) - Er2
    t = taxas(esfera, lam_em_nm, R)
    q = rendimento(t, q0)
    F = (Er2 * q["q_perp"][0] + Et2 * q["q_par"][0]) / q0
    return {"F_medio": float(np.sum(F * W)), "F_max": float(F.max()), "q_perp": float(q["q_perp"][0]),
            "q_par": float(q["q_par"][0]), "excitacao_media": float(np.sum((Er2 + Et2) * W)),
            "taxa_total_iso": float((t["perp_total"][0] + 2 * t["par_total"][0]) / 3)}
