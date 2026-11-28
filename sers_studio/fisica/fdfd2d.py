"""Diferenças finitas no domínio da frequência (FDFD) em 2-D: célula unitária com PML.

Seção transversal xz de estruturas invariantes em y (fios, grades, partículas cortadas por
interfaces, filmes rugosos, poros) — o equivalente ao estudo "Frequency Domain" 2-D do COMSOL
com contorno periódico (Floquet) em x e camadas perfeitamente casadas (PML) em z.

Polarizações:
  TM (H_y fora do plano, E no plano xz) — excita plasmons em fios/partículas; é a que
      importa para SERS em seção transversal.
  TE (E_y fora do plano).
Malha de Yee uniforme; 1/ε médio harmônico nas faces (TM); PML por coordenadas esticadas
com perfil polinomial (Berenger/Gedney), s = 1 + iσ/ω (convenção exp(−iωt)).
Fonte: lâmina de corrente em z_fonte emitindo onda plana; a amplitude incidente é obtida de
uma segunda solução com o domínio todo preenchido pelo meio superior (normalização exata
na mesma discretização). Incidência de cima para baixo (−z).

Validação: sem estrutura, R coincide com a matriz de transferência (Fresnel); cilindro
isolado (PML em x também) reproduz a teoria de Mie para cilindro infinito.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from . import materiais as _mat


def _m(mat, lam):
    if isinstance(mat, (int, float, complex)):
        return complex(mat)
    if isinstance(mat, str):
        mat = _mat.obter(mat)
    return complex(mat.nk(lam))


@dataclass
class Celula2D:
    """Domínio x∈[0,Lx), z∈[0,Lz) (z cresce para cima). eps_fn(X, Z, lam) → ε complexo.

    meio_topo / meio_fundo: materiais das regiões de PML (devem coincidir com eps_fn lá).
    """
    Lx_nm: float
    Lz_nm: float
    dx_nm: float
    eps_fn: object
    meio_topo: object = "ar"
    meio_fundo: object = "ar"
    periodico: bool = True
    n_pml: int = 30

    def grade(self):
        nx = int(round(self.Lx_nm / self.dx_nm))
        nz = int(round(self.Lz_nm / self.dx_nm))
        x = (np.arange(nx) + 0.5) * self.dx_nm
        z = (np.arange(nz) + 0.5) * self.dx_nm
        return x, z


def _sfactor(n, npml, w, dx, R0=1e-8, m=3):
    """s(ξ) nos centros e faces para PML nas duas pontas de um eixo com n células."""
    L = npml * dx
    smax = -(m + 1) * np.log(R0) / (2 * L) if npml > 0 else 0
    def s_at(pos):
        if npml == 0:
            return np.ones_like(pos, dtype=complex)
        d = np.zeros_like(pos)
        d = np.where(pos < L, (L - pos) / L, d)
        d = np.where(pos > n * dx - L, (pos - (n * dx - L)) / L, d)
        d = np.clip(d, 0, 1)
        sig = smax * d ** m
        return 1 + 1j * sig / w
    centros = (np.arange(n) + 0.5) * dx
    faces = np.arange(n + 1) * dx
    return s_at(centros), s_at(faces)


def _deriv(n, dx, periodico, fase=1.0):
    """Operadores de diferença centro→face (D_f, (n+1)×n) e face→centro (D_c, n×(n+1))."""
    if periodico:
        # n faces (face 0 ≡ face n)
        e = np.ones(n)
        Df = sp.diags([e, -e], [0, -1], shape=(n, n), format="lil").astype(complex)
        Df[0, n - 1] = -1.0 / fase
        Df = (Df / dx).tocsr()           # face i entre centro i-1 e i
        Dc = sp.diags([-e, e], [0, 1], shape=(n, n), format="lil").astype(complex)
        Dc[n - 1, 0] = fase
        Dc = (Dc / dx).tocsr()           # centro i entre face i e i+1
        return Df, Dc
    e = np.ones(n + 1)
    Df = sp.diags([e[:n], -e[:n]], [0, -1], shape=(n + 1, n), format="csr").astype(complex) / dx
    Dc = sp.diags([-np.ones(n), np.ones(n)], [0, 1], shape=(n, n + 1), format="csr").astype(complex) / dx
    return Df, Dc


@dataclass
class Solucao2D:
    x: np.ndarray
    z: np.ndarray
    lam_nm: float
    pol: str
    campo: np.ndarray        # H_y (TM) ou E_y (TE), formato (nz, nx)
    Ex: np.ndarray
    Ey: np.ndarray
    Ez: np.ndarray
    eps: np.ndarray
    E0: float                # |E| incidente (normalização)
    R: float = np.nan
    T: float = np.nan

    @property
    def I(self):
        return (abs(self.Ex) ** 2 + abs(self.Ey) ** 2 + abs(self.Ez) ** 2) / self.E0 ** 2


def _resolver_bruto(cel: Celula2D, lam_nm, pol, angulo_graus, eps):
    x, z = cel.grade()
    nx, nz = len(x), len(z)
    dx = cel.dx_nm
    k0 = 2 * np.pi / lam_nm
    w = k0
    n_top = np.real(np.sqrt(eps[-1, nx // 2]))
    kx = k0 * n_top * np.sin(np.deg2rad(angulo_graus))
    fase = np.exp(1j * kx * cel.Lx_nm)
    npx = 0 if cel.periodico else cel.n_pml
    sxc, sxf = _sfactor(nx, npx, w, dx)
    szc, szf = _sfactor(nz, cel.n_pml, w, dx)
    if cel.periodico:
        sxf = sxf[:nx]
    Dfx, Dcx = _deriv(nx, dx, cel.periodico, fase)
    Dfz, Dcz = _deriv(nz, dx, False)
    Ix, Iz = sp.identity(nx, format="csr"), sp.identity(nz, format="csr")
    # operadores 2-D (índice = iz*nx + ix)
    DXf, DXc = sp.kron(Iz, Dfx), sp.kron(Iz, Dcx)
    DZf, DZc = sp.kron(Dfz, Ix), sp.kron(Dcz, Ix)
    nxf = DXf.shape[0] // nz
    Sxc = sp.diags(np.tile(1 / sxc, nz))
    Sxf = sp.diags(np.tile(1 / sxf, nz))
    Szc = sp.diags(np.repeat(1 / szc, nx))
    Szf = sp.diags(np.repeat(1 / szf, nx))
    epsv = eps.ravel()
    # fonte: lâmina em z_fonte (logo abaixo da PML de cima)
    jz = nz - cel.n_pml - 5
    src = np.zeros(nz * nx, complex)
    src[jz * nx:(jz + 1) * nx] = np.exp(1j * kx * x) / dx
    if pol == "TE":
        A = Sxc @ DXc @ Sxf @ DXf + Szc @ DZc @ Szf @ DZf + k0 ** 2 * sp.diags(epsv)
        u = splu(A.tocsc()).solve(-src)
        U = u.reshape(nz, nx)
        Ey = U
        return U, np.zeros_like(U), Ey, np.zeros_like(U)
    # TM: médias harmônicas de 1/ε nas faces
    inv = 1 / eps
    if cel.periodico:
        invx = 0.5 * (inv + np.roll(inv, 1, axis=1))
    else:
        invx = np.concatenate([inv[:, :1], 0.5 * (inv[:, 1:] + inv[:, :-1]), inv[:, -1:]], axis=1)
    invz = np.concatenate([inv[:1], 0.5 * (inv[1:] + inv[:-1]), inv[-1:]], axis=0)
    A = (Sxc @ DXc @ Sxf @ sp.diags(invx.ravel()) @ DXf + Szc @ DZc @ Szf @ sp.diags(invz.ravel()) @ DZf
         + k0 ** 2 * sp.identity(nz * nx))
    h = splu(A.tocsc()).solve(-src)
    H = h.reshape(nz, nx)
    # E = (i/(k0 ε)) ∇×H : Ex = −(i/(k0 ε)) ∂z H ; Ez = (i/(k0 ε)) ∂x H  (nos centros)
    dHz = np.gradient(H, dx, axis=0) / np.repeat(szc, nx).reshape(nz, nx)
    if cel.periodico:
        Hp = np.concatenate([H[:, -1:] / fase, H, H[:, :1] * fase], axis=1)
        dHx = (Hp[:, 2:] - Hp[:, :-2]) / (2 * dx)
    else:
        dHx = np.gradient(H, dx, axis=1)
    dHx = dHx / np.tile(sxc, nz).reshape(nz, nx)
    Ex = -1j / (k0 * eps) * dHz
    Ez = 1j / (k0 * eps) * dHx
    return H, Ex, np.zeros_like(H), Ez


def resolver(cel: Celula2D, lam_nm: float, pol: str = "TM", angulo_graus: float = 0.0) -> Solucao2D:
    x, z = cel.grade()
    X, Z = np.meshgrid(x, z)
    eps = np.asarray(cel.eps_fn(X, Z, lam_nm), complex) * np.ones_like(X, dtype=complex)
    U, Ex, Ey, Ez = _resolver_bruto(cel, lam_nm, pol, angulo_graus, eps)
    eps0 = np.full_like(eps, eps[-1, len(x) // 2])
    U0, Ex0, Ey0, Ez0 = _resolver_bruto(cel, lam_nm, pol, angulo_graus, eps0)
    nz = len(z)
    jref = nz - cel.n_pml - 15                 # entre a fonte e a estrutura
    I0 = abs(Ex0) ** 2 + abs(Ey0) ** 2 + abs(Ez0) ** 2
    E0 = float(np.sqrt(np.mean(I0[cel.n_pml + 5:jref, len(x) // 2])))
    sol = Solucao2D(x, z, lam_nm, pol, U, Ex, Ey, Ez, eps, E0)
    if cel.periodico:
        # R: campo refletido = total − incidente na linha de referência (onda plana, incidência normal)
        f, f0 = (U, U0)
        jr = jref
        jt = cel.n_pml + 5
        refl = np.mean(f[jr] - f0[jr])
        inc = np.mean(f0[jr])
        sol.R = float(abs(refl / inc) ** 2)
        n_top = np.real(np.sqrt(eps[-1, 0]))
        n_bot = np.real(np.sqrt(eps[0, 0]))
        tr = np.mean(f[jt]) / inc
        # fluxo: TE ∝ n|E|², TM ∝ |H|²/n (H normalizado)
        sol.T = float(abs(tr) ** 2 * (n_bot / n_top if pol == "TE" else n_top / n_bot)) if np.imag(eps[0, 0]) == 0 else 0.0
    return sol


def intensificacao(cel: Celula2D, lam_laser, lam_stokes, pol="TM"):
    """Mapa EF = |E_L|²|E_R|² normalizado (formato (nz, nx))."""
    sL = resolver(cel, lam_laser, pol)
    sR = resolver(cel, lam_stokes, pol) if abs(lam_stokes - lam_laser) > 1e-9 else sL
    return sL, sR, sL.I * sR.I


# ------------------------------------------------------------ cilindro analítico
def mie_cilindro(m_rel: complex, x: float, caso="TM", nmax=None):
    """Eficiências de um cilindro infinito em incidência normal (Bohren & Huffman, cap. 8).

    TM aqui = E no plano transversal (caso II de BH); TE = E paralelo ao eixo (caso I)."""
    from scipy.special import jv, jvp, hankel1, h1vp
    nmax = nmax or int(np.ceil(x + 4 * x ** (1 / 3) + 4))
    n = np.arange(0, nmax + 1)
    mx = m_rel * x
    if caso == "TE":
        c = (jv(n, mx) * jvp(n, x) - m_rel * jvp(n, mx) * jv(n, x)) / (jv(n, mx) * h1vp(n, x) - m_rel * jvp(n, mx) * hankel1(n, x))
    else:
        c = (m_rel * jv(n, mx) * jvp(n, x) - jvp(n, mx) * jv(n, x)) / (m_rel * jv(n, mx) * h1vp(n, x) - jvp(n, mx) * hankel1(n, x))
    qext = 2 / x * np.real(c[0] + 2 * np.sum(c[1:]))
    qsca = 2 / x * (abs(c[0]) ** 2 + 2 * np.sum(abs(c[1:]) ** 2))
    return {"Qext": float(qext), "Qsca": float(qsca), "Qabs": float(qext - qsca)}


def absorcao(sol: Solucao2D, mascara=None) -> float:
    """Seção de absorção por comprimento (nm) = k0 ∫ Im(ε)|E/E0|² dA / n_meio."""
    k0 = 2 * np.pi / sol.lam_nm
    dA = (sol.x[1] - sol.x[0]) ** 2
    im = np.imag(sol.eps) * (mascara if mascara is not None else 1)
    n = np.real(np.sqrt(sol.eps[-1, 0]))
    return float(k0 * np.sum(im * sol.I) * dA / n)
