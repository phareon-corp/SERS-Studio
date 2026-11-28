"""FDTD 2-D no domínio do tempo (Yee, TM: Hy, Ex, Ez) com metais dispersivos.

O metal é descrito por um modelo de Drude + pólos de Lorentz AJUSTADO às constantes medidas
(Johnson & Christy etc.) na faixa de interesse, por mínimos quadrados — e integrado pelo
método de equação diferencial auxiliar (ADE; Taflove & Hagness, 3ª ed., cap. 9).
Fonte: pulso gaussiano modulado injetado por TF/SF de linha (onda plana em −z). Contornos:
PML (CPML simplificado por absorção graduada) em z e periódico em x.

Serve para ver a luz no tempo (vídeos do pulso acendendo a ressonância, decaimento do
plasmon ~ fs) e obter espectros de banda larga por FFT numa só simulação.
Unidades: comprimento em nm, tempo em fs.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from . import materiais as _mat

C_NM_FS = 299.792458        # nm/fs


@dataclass
class ModeloDispersivo:
    eps_inf: float
    wp: float                 # rad/fs
    gamma: float              # rad/fs
    lorentz: list             # [(Δε, ω0, γ)] em rad/fs

    def eps(self, w):
        w = np.asarray(w, float)
        e = self.eps_inf - self.wp ** 2 / (w ** 2 + 1j * self.gamma * w)
        for de, w0, g in self.lorentz:
            e = e + de * w0 ** 2 / (w0 ** 2 - w ** 2 - 1j * g * w)
        return e


def ajustar_modelo(material, lam_min=400.0, lam_max=1000.0, n_lorentz=2) -> ModeloDispersivo:
    """Ajuste de Drude + n pólos de Lorentz às constantes do material na faixa dada."""
    mat = _mat.obter(material) if isinstance(material, str) else material
    lam = np.linspace(lam_min, lam_max, 80)
    w = 2 * np.pi * C_NM_FS / lam
    alvo = mat.eps(lam)

    def unpack(p):
        lo = [(p[3 + 3 * i], p[4 + 3 * i], p[5 + 3 * i]) for i in range(n_lorentz)]
        return ModeloDispersivo(p[0], p[1], p[2], lo)

    def res(p):
        e = unpack(p).eps(w)
        r = (e - alvo) / (np.abs(alvo) + 1)
        return np.r_[r.real, r.imag]
    p0 = [3.0, 13.8, 0.1] + sum([[1.0, 2 * np.pi * C_NM_FS / (lam_min * 0.8 + 100 * i), 1.0] for i in range(n_lorentz)], [])
    lb = [1.0, 1.0, 1e-4] + [0.0, 1.0, 1e-3] * n_lorentz
    ub = [20.0, 30.0, 5.0] + [50.0, 30.0, 20.0] * n_lorentz
    r = least_squares(res, p0, bounds=(lb, ub), max_nfev=20000)
    m = unpack(r.x)
    m.erro_rms = float(np.sqrt(np.mean(np.abs((m.eps(w) - alvo) / alvo) ** 2)))
    return m


@dataclass
class Quadro:
    t_fs: float
    Hy: np.ndarray
    I: np.ndarray            # |E|² instantâneo


class FDTD2D:
    """Grade nz × nx (z para cima). eps_fn(X, Z) → ('d', ε real) ou ('m', ModeloDispersivo)."""

    def __init__(self, Lx, Lz, dx, regioes, eps_fundo=1.0, n_pml=30, courant=0.5):
        self.dx = dx
        self.nx, self.nz = int(round(Lx / dx)), int(round(Lz / dx))
        self.x = (np.arange(self.nx) + 0.5) * dx
        self.z = (np.arange(self.nz) + 0.5) * dx
        X, Z = np.meshgrid(self.x, self.z)
        self.dt = courant * dx / C_NM_FS / np.sqrt(2)
        self.eps = np.full((self.nz, self.nx), float(eps_fundo))
        self.mascaras = []          # [(mask, modelo)]
        for fn, val in regioes:
            m = fn(X, Z)
            if isinstance(val, ModeloDispersivo):
                self.mascaras.append((m, val))
                self.eps[m] = val.eps_inf
            else:
                self.eps[m] = float(val)
        self.n_pml = n_pml
        sig = np.zeros(self.nz)
        d = np.arange(n_pml)[::-1] / n_pml
        smax = 0.8 * 4 / (dx)
        sig[:n_pml] = smax * d ** 3
        sig[-n_pml:] = smax * d[::-1] ** 3
        self.sig = sig[:, None] * C_NM_FS          # 1/fs

    def rodar(self, lam0_nm=600.0, banda_nm=300.0, t_max_fs=60.0, quadros=60, sonda=None, progresso=None):
        nz, nx, dx, dt = self.nz, self.nx, self.dx, self.dt
        Hy = np.zeros((nz, nx))
        Ex = np.zeros((nz, nx))
        Ez = np.zeros((nz, nx))
        # ADE: polarizações por pólo
        J = []
        for m, mod in self.mascaras:
            pols = [("drude", np.zeros((m.sum(),)), np.zeros((m.sum(),)), None)]
            J.append((m, mod, {"Jdx": np.zeros(m.sum()), "Jdz": np.zeros(m.sum()),
                               "Px": [np.zeros(m.sum()) for _ in mod.lorentz], "Pxo": [np.zeros(m.sum()) for _ in mod.lorentz],
                               "Pz": [np.zeros(m.sum()) for _ in mod.lorentz], "Pzo": [np.zeros(m.sum()) for _ in mod.lorentz]}))
        w0 = 2 * np.pi * C_NM_FS / lam0_nm
        dw = 2 * np.pi * C_NM_FS * banda_nm / lam0_nm ** 2
        tau = 2.0 / dw
        t0 = 3 * tau
        js = nz - self.n_pml - 8
        decay = np.exp(-self.sig * dt)
        nsteps = int(t_max_fs / dt)
        cada = max(nsteps // quadros, 1)
        out = []
        serie = []
        eps0 = 1.0
        for n in range(nsteps):
            t = n * dt
            # H (Hy) a partir de E:  ∂Hy/∂t = c (∂Ex/∂z − ∂Ez/∂x)   (unidades normalizadas, η0 = 1)
            dExdz = np.zeros_like(Ex)
            dExdz[:-1] = (Ex[1:] - Ex[:-1]) / dx
            dEzdx = (np.roll(Ez, -1, axis=1) - Ez) / dx
            Hy = decay * Hy + C_NM_FS * dt * (dExdz - dEzdx)
            # fonte suave (lâmina de corrente magnética)
            s = np.exp(-((t - t0) / tau) ** 2) * np.sin(w0 * (t - t0))
            Hy[js, :] += s * C_NM_FS * dt / dx
            # E a partir de H:  ε ∂E/∂t = c ∇×H − J/ε0
            dHydz = np.zeros_like(Hy)
            dHydz[1:] = (Hy[1:] - Hy[:-1]) / dx
            dHydx = (Hy - np.roll(Hy, 1, axis=1)) / dx
            Ex_new = decay * Ex + C_NM_FS * dt / self.eps * dHydz
            Ez_new = decay * Ez - C_NM_FS * dt / self.eps * dHydx
            for m, mod, st in J:
                ex, ez = Ex[m], Ez[m]
                # Drude: dJ/dt + γJ = ε0 ωp² E  (J em unidades de ∂P/∂t)
                a = (1 - mod.gamma * dt / 2) / (1 + mod.gamma * dt / 2)
                b = mod.wp ** 2 * dt / (1 + mod.gamma * dt / 2)
                Jx_old, Jz_old = st["Jdx"].copy(), st["Jdz"].copy()
                st["Jdx"] = a * st["Jdx"] + b * ex
                st["Jdz"] = a * st["Jdz"] + b * ez
                corr_x = 0.5 * (st["Jdx"] + Jx_old)
                corr_z = 0.5 * (st["Jdz"] + Jz_old)
                # Lorentz: P'' + γP' + ω0²P = Δε ω0² E
                for i, (de, wl, gl) in enumerate(mod.lorentz):
                    for comp, e_ in (("x", ex), ("z", ez)):
                        P, Po = st["P" + comp][i], st["P" + comp + "o"][i]
                        Pn = ((2 - wl ** 2 * dt ** 2) * P - (1 - gl * dt / 2) * Po + de * wl ** 2 * dt ** 2 * e_) / (1 + gl * dt / 2)
                        if comp == "x":
                            corr_x = corr_x + (Pn - P) / dt
                        else:
                            corr_z = corr_z + (Pn - P) / dt
                        st["P" + comp + "o"][i], st["P" + comp][i] = P, Pn
                Ex_new[m] -= dt / mod.eps_inf * corr_x / eps0
                Ez_new[m] -= dt / mod.eps_inf * corr_z / eps0
            Ex, Ez = Ex_new, Ez_new
            if sonda is not None:
                iz, ix = sonda
                serie.append((Ex[iz, ix], Ez[iz, ix]))
            if n % cada == 0:
                out.append(Quadro(t, Hy.copy(), Ex ** 2 + Ez ** 2))
                if progresso:
                    progresso(n, nsteps)
        return {"quadros": out, "dt": dt, "serie": np.array(serie), "w0": w0, "tau": tau, "t0": t0}
