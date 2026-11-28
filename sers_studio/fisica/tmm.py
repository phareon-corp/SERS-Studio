"""Matriz de transferência para pilhas de filmes finos (substrato/filme/sol-gel/polímero/ar).

Calcula reflectância, transmitância e o perfil de campo |E(z)|² dentro da pilha para
polarizações s e p e qualquer ângulo. É o que decide quanto campo chega à superfície de um
filme (interferência: "Raman intensificado por interferência", Connell et al. 1980) e quanto
do Raman é coletado.

Geometria: luz incidente vinda do meio 0 (topo, z < 0), camadas finitas 1..N-2, meio N-1
semi-infinito (fundo). z = 0 na primeira interface, crescendo para dentro da pilha.
Formalismo de Byrnes (arXiv:1603.02720) com amplitudes progressiva/regressiva por camada.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import materiais as _mat


def _m(mat, lam):
    if isinstance(mat, (int, float, complex)):
        return complex(mat)
    if isinstance(mat, str):
        mat = _mat.obter(mat)
    return complex(mat.nk(lam))


@dataclass
class Pilha:
    materiais: list          # topo (incidência) ... fundo
    espessuras_nm: list      # mesmo comprimento; np.inf nas extremidades

    @classmethod
    def simples(cls, topo, camadas: list[tuple], fundo):
        return cls([topo] + [c[0] for c in camadas] + [fundo], [np.inf] + [c[1] for c in camadas] + [np.inf])


def _fresnel(pol, n1, n2, c1, c2):
    if pol == "s":
        r = (n1 * c1 - n2 * c2) / (n1 * c1 + n2 * c2)
        t = 2 * n1 * c1 / (n1 * c1 + n2 * c2)
    else:
        r = (n2 * c1 - n1 * c2) / (n2 * c1 + n1 * c2)
        t = 2 * n1 * c1 / (n2 * c1 + n1 * c2)
    return r, t


def resolver(pilha: Pilha, lam_nm: float, angulo_graus: float = 0.0, pol: str = "s") -> dict:
    ns = np.array([_m(m, lam_nm) for m in pilha.materiais])
    d = np.array(pilha.espessuras_nm, float)
    N = len(ns)
    th0 = np.deg2rad(angulo_graus)
    s0 = ns[0] * np.sin(th0)
    cos_t = np.sqrt(1 - (s0 / ns) ** 2 + 0j)
    # ramo correto: onda decai/propaga para +z
    cos_t = np.where(np.imag(ns * cos_t) < 0, -cos_t, cos_t)
    kz = 2 * np.pi * ns * cos_t / lam_nm
    delta = kz * np.where(np.isfinite(d), d, 0)
    M = np.eye(2, dtype=complex)
    Ms = []
    for i in range(N - 1):
        r, t = _fresnel(pol, ns[i], ns[i + 1], cos_t[i], cos_t[i + 1])
        if i == 0:
            Mi = np.array([[1, r], [r, 1]], complex) / t
        else:
            Mi = np.array([[np.exp(-1j * delta[i]), 0], [0, np.exp(1j * delta[i])]], complex) @ \
                 np.array([[1, r], [r, 1]], complex) / t
        Ms.append(Mi)
        M = M @ Mi
    rr = M[1, 0] / M[0, 0]
    tt = 1 / M[0, 0]
    # amplitudes (v_i: progressiva, w_i: regressiva) no início de cada camada
    vw = np.zeros((N, 2), complex)
    vw[-1] = [tt, 0]
    for i in range(N - 2, 0, -1):
        vw[i] = Ms[i] @ vw[i + 1]
    vw[0] = [1, rr]
    if pol == "s":
        R = abs(rr) ** 2
        T = abs(tt) ** 2 * np.real(ns[-1] * cos_t[-1]) / np.real(ns[0] * cos_t[0])
    else:
        R = abs(rr) ** 2
        T = abs(tt) ** 2 * np.real(ns[-1] * np.conj(cos_t[-1])) / np.real(ns[0] * np.conj(cos_t[0]))
    return {"r": rr, "t": tt, "R": float(R), "T": float(T), "A": float(1 - R - T), "ns": ns, "cos": cos_t,
            "kz": kz, "vw": vw, "d": d, "pol": pol, "lam": lam_nm, "angulo": angulo_graus}


def campo_z(sol: dict, z_nm) -> np.ndarray:
    """|E(z)|² normalizado ao incidente (z=0 na 1ª interface; z<0 no meio de incidência).

    Só para polarização s (que em incidência normal é igual à p)."""
    if sol["pol"] != "s" and abs(sol["angulo"]) > 1e-9:
        raise ValueError("perfil de campo implementado para pol. s (ou incidência normal)")
    z = np.atleast_1d(np.asarray(z_nm, float))
    d = sol["d"]
    fronteiras = np.concatenate([[0.0], np.cumsum(d[1:-1])])
    out = np.zeros(len(z))
    for i, zz in enumerate(z):
        if zz < 0:
            camada, zl = 0, zz
        else:
            camada = int(np.searchsorted(fronteiras, zz, side="right"))
            zl = zz - fronteiras[camada - 1]
        v, w = sol["vw"][camada]
        kz = sol["kz"][camada]
        Ef = v * np.exp(1j * kz * zl)
        Eb = w * np.exp(-1j * kz * zl)
        out[i] = abs(Ef + Eb) ** 2          # componente tangencial (pol. s; = p em incidência normal)
    return out


def fator_superficie(pilha: Pilha, lam_laser: float, lam_stokes: float, z_nm: float = 0.0,
                     angulo_graus=0.0) -> dict:
    """Intensificação por interferência no ponto z (|E_L|² · |E_R|², incidência e coleta
    normais, recíproco). Para um analito na face de cima (z = 0⁻) de um filme sobre substrato."""
    sL = resolver(pilha, lam_laser, angulo_graus, "s")
    sR = resolver(pilha, lam_stokes, angulo_graus, "s")
    IL, IR = campo_z(sL, [z_nm])[0], campo_z(sR, [z_nm])[0]
    return {"I_laser": IL, "I_stokes": IR, "fator": IL * IR, "R_laser": sL["R"]}
