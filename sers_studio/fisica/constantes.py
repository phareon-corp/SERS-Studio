"""Constantes físicas (CODATA 2018 via scipy) e conversões espectrais usadas no programa.

Convenção de tempo em todo o pacote: exp(-i ω t) (Bohren & Huffman), portanto índice
complexo m = n + i k com k >= 0 para meio absorvente e ε = m².
"""
from __future__ import annotations

import numpy as np
from scipy import constants as _c

H = _c.h                      # J s
HBAR = _c.hbar
C = _c.c                      # m/s
KB = _c.k                     # J/K
E = _c.e                      # C
EPS0 = _c.epsilon_0
ME = _c.m_e
NA = _c.N_A
EV_NM = H * C / E * 1e9       # 1239.84 eV·nm


def nm_para_ev(lam_nm):
    return EV_NM / np.asarray(lam_nm, float)


def ev_para_nm(e_ev):
    return EV_NM / np.asarray(e_ev, float)


def deslocamento_para_nm(laser_nm, shift_cm):
    """Comprimento de onda Stokes (nm) para um deslocamento Raman em cm⁻¹."""
    return 1.0 / (1.0 / np.asarray(laser_nm, float) - np.asarray(shift_cm, float) * 1e-7)


def nm_para_deslocamento(laser_nm, lam_nm):
    return 1e7 * (1.0 / np.asarray(laser_nm, float) - 1.0 / np.asarray(lam_nm, float))


def energia_foton_J(lam_nm):
    return H * C / (np.asarray(lam_nm, float) * 1e-9)


def razao_antistokes_stokes(laser_nm, shift_cm, T=295.0):
    """I_aS/I_S = [(ν0+νv)/(ν0−νv)]⁴ · exp(−h c ν̃ / kT)."""
    nu0 = 1e7 / laser_nm
    v = np.asarray(shift_cm, float)
    return ((nu0 + v) / (nu0 - v)) ** 4 * np.exp(-H * C * v * 100 / (KB * T))
