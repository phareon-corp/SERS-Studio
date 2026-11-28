"""Física do espalhamento Raman molecular: ν⁴, ressonância eletrônica (SERRS) e combinação
dos fatores de intensificação.

Ressonância: teoria de transformada (Tonks & Page, Chem. Phys. Lett. 66, 449, 1979;
Hizhnyakov & Tehver 1967). Para um modo de deslocamento ħω_v acoplado à transição eletrônica
cujo espectro de absorção é σ_A(E):
    σ_R(E_L) ∝ E_L · E_S³ · |Φ(E_L) − Φ(E_L − ħω_v)|²
    Φ(E) = P∫ σ_A(E') / [E'(E' − E)] dE' + iπ σ_A(E)/E
Dá o perfil de excitação relativo a partir da absorção medida (PhotochemCAD/FPbase); o valor
absoluto é ancorado numa seção de choque de referência conhecida num λ.

Fatores do SERS (Le Ru & Etchegoin, "Principles of SERS", 2009):
    EF_total = EF_EM · EF_químico   (o químico não é calculado aqui: parâmetro, tipicamente 10–100)
    σ_efetiva = σ_Raman(λ_L) · EF_total
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .constantes import EV_NM

DADOS = Path(__file__).resolve().parent.parent / "dados" / "espectros"


def fator_nu4(lam_ref_nm, lam_nm, shift_cm=1300.0):
    """Razão do fator (ν_L − ν_v)⁴ entre dois lasers (sinal em contagens de fótons ∝ ν_L ν_S³)."""
    def f(lam):
        nuL = 1e7 / lam
        return nuL * (nuL - shift_cm) ** 3
    return f(lam_nm) / f(lam_ref_nm)


def carregar_absorcao(arquivo: str):
    """Espectro de absorção PhotochemCAD (λ nm, ε M⁻¹cm⁻¹)."""
    a = np.loadtxt(DADOS / arquivo, comments="#")
    return a[:, 0], a[:, 1]


def perfil_excitacao(lam_abs_nm, abs_val, shift_cm, lams_laser_nm, n_grade=4000):
    """Perfil de excitação Raman relativo (teoria de transformada), para os λ de laser pedidos."""
    E = EV_NM / np.asarray(lam_abs_nm, float)
    o = np.argsort(E)
    E, s = E[o], np.clip(np.asarray(abs_val, float)[o], 0, None)
    Eg = np.linspace(max(E.min(), 0.5), E.max() * 1.6, n_grade)
    sg = np.interp(Eg, E, s, left=0, right=0)
    dE = Eg[1] - Eg[0]

    def Phi(Ex):
        Ex = np.atleast_1d(Ex)
        out = np.zeros(len(Ex), complex)
        for i, e in enumerate(Ex):
            den = Eg * (Eg - e)
            sing = np.abs(Eg - e) < dE / 2
            integ = np.where(sing, 0.0, sg / np.where(sing, 1, den))
            out[i] = np.sum(integ) * dE + 1j * np.pi * np.interp(e, Eg, sg) / e
        return out

    EL = EV_NM / np.asarray(lams_laser_nm, float)
    ev = shift_cm * 1.23984193e-4
    ES = EL - ev
    return EL * ES ** 3 * np.abs(Phi(EL) - Phi(EL - ev)) ** 2


def fator_ressonancia(lam_abs_nm, abs_val, shift_cm, lam_laser_nm, lam_ref_nm):
    """σ(λ_laser)/σ(λ_ref) pela teoria de transformada (inclui ν⁴)."""
    p = perfil_excitacao(lam_abs_nm, abs_val, shift_cm, [lam_laser_nm, lam_ref_nm])
    return float(p[0] / p[1])


def ef_total(ef_em, ef_quimico=1.0):
    return ef_em * ef_quimico


def decaimento_distancia(r_nm, raio_nm, expoente=12):
    """Regra de decaimento de campo de dipolo: EF(d) ∝ [a/(a+d)]¹² (Kennedy et al. 1999).

    Só como referência analítica: o programa calcula o campo de verdade (Mie/DDA)."""
    return (raio_nm / (raio_nm + np.asarray(r_nm, float))) ** expoente
