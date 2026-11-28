"""Aproximação de dipolos discretos (DDA) para partículas de forma arbitrária.

O alvo é discretizado numa rede cúbica de passo d; cada célula vira um dipolo com
polarizabilidade de relação de dispersão de rede (LDR, Draine & Goodman, ApJ 405, 685, 1993).
O sistema (α⁻¹ − G) P = E_inc é resolvido por GMRES, com o produto G·P feito por FFT
(convolução de Toeplitz em bloco, Goodman, Draine & Flatau, Opt. Lett. 16, 1198, 1991).
Unidades gaussianas no meio hospedeiro (k = 2π n_meio/λ).

Substrato (opcional): interface plana z = z_s com o semiespaço de índice n_sub. Interação
pela aproximação de dipolos-imagem quase-estática (fator Δ = (ε_s − ε_m)/(ε_s + ε_m)) e
incidência normal de cima com a reflexão de Fresnel exata. É a aproximação usual para
partículas sobre lâmina (erro cresce para partículas > ~λ/4 do substrato em metal) e deve ser
lida como estimativa; o FDFD 2D trata a interface de forma rigorosa em seção transversal.

Limites (avisados pelo programa): |m| k d ≲ 1 para espectros; campo próximo confiável a mais de
~2 d da superfície; gaps menores que ~3 d não são resolvidos (use ``multiesfera`` para esferas).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres

from . import materiais as _mat

B1, B2, B3 = -1.8915316, 0.1648469, -1.7700004


@dataclass
class Alvo:
    """Dipolos numa rede cúbica. ijk: índices inteiros (N,3); mat: índice no vetor materiais."""
    ijk: np.ndarray
    mat: np.ndarray
    materiais: list
    d_nm: float
    origem_nm: np.ndarray = field(default_factory=lambda: np.zeros(3))

    @property
    def pontos(self):
        return self.origem_nm + self.ijk * self.d_nm

    @property
    def N(self):
        return len(self.ijk)

    def volume_nm3(self):
        return self.N * self.d_nm ** 3

    def raio_equivalente(self):
        return (3 * self.volume_nm3() / (4 * np.pi)) ** (1 / 3)

    @classmethod
    def de_mascara(cls, mascara_fn, caixa_min, caixa_max, d_nm, materiais, mat_fn=None):
        """mascara_fn(x,y,z) → bool; mat_fn(x,y,z) → índice do material (padrão 0)."""
        mn, mx = np.asarray(caixa_min, float), np.asarray(caixa_max, float)
        n = np.maximum(np.ceil((mx - mn) / d_nm).astype(int), 1)
        g = [mn[i] + (np.arange(n[i]) + 0.5) * d_nm for i in range(3)]
        X, Y, Z = np.meshgrid(*g, indexing="ij")
        M = mascara_fn(X, Y, Z)
        ijk = np.argwhere(M)
        P = np.stack([X[M], Y[M], Z[M]], -1)
        mat = mat_fn(P[:, 0], P[:, 1], P[:, 2]).astype(int) if mat_fn else np.zeros(len(P), int)
        return cls(ijk, mat, list(materiais), d_nm, mn + 0.5 * d_nm)


def _m(mat, lam):
    if isinstance(mat, (int, float, complex)):
        return complex(mat)
    if isinstance(mat, str):
        mat = _mat.obter(mat)
    return complex(mat.nk(lam))


def polarizabilidade_ldr(m_rel, k, d, S=0.0):
    eps = m_rel ** 2
    a_cm = 3 * d ** 3 / (4 * np.pi) * (eps - 1) / (eps + 2)
    corr = 1 + (a_cm / d ** 3) * ((B1 + eps * B2 + eps * B3 * S) * (k * d) ** 2 - 2j / 3 * (k * d) ** 3)
    return a_cm / corr


def _tensor_G(R, k):
    """Componentes (xx,xy,xz,yy,yz,zz) do propagador diádico em deslocamentos R (...,3)."""
    r = np.linalg.norm(R, axis=-1)
    zero = r == 0
    r = np.where(zero, 1.0, r)
    u = R / r[..., None]
    e = np.exp(1j * k * r)
    t1 = e * k ** 2 / r
    t2 = e * (1 / r ** 3 - 1j * k / r ** 2)
    comps = []
    for a, b in ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)):
        delta = 1.0 if a == b else 0.0
        g = t1 * (delta - u[..., a] * u[..., b]) + t2 * (3 * u[..., a] * u[..., b] - delta)
        comps.append(np.where(zero, 0, g))
    return comps


class Operador:
    def __init__(self, alvo: Alvo, k, imagem=None):
        self.alvo, self.k = alvo, k
        ijk = alvo.ijk - alvo.ijk.min(axis=0)
        self.ijk = ijk
        self.n = ijk.max(axis=0) + 1
        nx, ny, nz = self.n
        self.shape2 = (2 * nx, 2 * ny, 2 * nz)
        d = alvo.d_nm
        ax = [np.fft.fftfreq(2 * s, 1 / (2 * s)).astype(int) for s in self.n]   # deslocamentos −n..n−1
        DX, DY, DZ = np.meshgrid(*ax, indexing="ij")
        R = np.stack([DX, DY, DZ], -1) * d
        self.Gf = [np.fft.fftn(g) for g in _tensor_G(R, k)]
        self.img = None
        if imagem is not None:
            # imagem: (Δ, z_s). Deslocamento em z: z_j + z_k − 2 z_s.
            delta, zs = imagem
            z0 = alvo.origem_nm[2] + alvo.ijk.min(axis=0)[2] * d
            DZi = (np.fft.fftfreq(2 * nz, 1 / (2 * nz)).astype(int))
            # iz_j + iz_k = (iz_j − iz') + (nz − 1), com iz' = nz − 1 − iz_k
            soma = DZi + (nz - 1)
            Zimg = soma * d + 2 * z0 - 2 * zs
            DXi, DYi, ZZ = np.meshgrid(ax[0], ax[1], Zimg, indexing="ij")
            Ri = np.stack([DXi * d, DYi * d, ZZ], -1)
            self.img = (delta, [np.fft.fftn(g) for g in _tensor_G(Ri, k)])

    def _conv(self, P, Gf, flip=False, sinal=None):
        nx, ny, nz = self.n
        out = np.zeros_like(P)
        grids = []
        for c in range(3):
            g = np.zeros(self.shape2, complex)
            ijk = self.ijk.copy()
            v = P[:, c]
            if flip:
                ijk[:, 2] = nz - 1 - ijk[:, 2]
                v = v * sinal[c]
            g[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = v
            grids.append(np.fft.fftn(g))
        idx = {(0, 0): 0, (0, 1): 1, (0, 2): 2, (1, 1): 3, (1, 2): 4, (2, 2): 5}
        for a in range(3):
            acc = np.zeros(self.shape2, complex)
            for b in range(3):
                acc += Gf[idx[(min(a, b), max(a, b))]] * grids[b]
            res = np.fft.ifftn(acc)
            out[:, a] = res[self.ijk[:, 0], self.ijk[:, 1], self.ijk[:, 2]]
        return out

    def G(self, P):
        out = self._conv(P, self.Gf)
        if self.img is not None:
            delta, Gi = self.img
            # dipolo-imagem: p' = Δ(−px, −py, pz)
            out += delta * self._conv(P, Gi, flip=True, sinal=(-1, -1, 1))
        return out


@dataclass
class SolucaoDDA:
    alvo: Alvo
    lam_nm: float
    k: float
    P: np.ndarray
    alpha: np.ndarray
    E_inc_fn: object
    imagem: tuple | None
    iteracoes: int
    residuo: float

    def secoes(self):
        Einc = self.E_inc_fn(self.alvo.pontos)
        k = self.k
        cext = 4 * np.pi * k * np.sum(np.imag(np.conj(Einc) * self.P))
        ainv = 1 / self.alpha
        cabs = 4 * np.pi * k * np.sum(np.imag(self.P * np.conj(ainv[:, None] * self.P))
                                      - 2 / 3 * k ** 3 * abs(self.P) ** 2)
        return {"Cext": float(cext), "Cabs": float(cabs), "Csca": float(cext - cabs)}

    def campo(self, pontos, lado_interface="meio", bloco=2000):
        """Campo total em pontos fora do alvo. Com substrato, lado_interface='substrato' aplica
        a condição de contorno para moléculas logo do outro lado da interface (E_n·ε_m/ε_s)."""
        Q = np.atleast_2d(np.asarray(pontos, float))
        E = self.E_inc_fn(Q).astype(complex)
        X = self.alvo.pontos
        for i in range(0, len(Q), bloco):
            q = Q[i:i + bloco]
            R = q[:, None, :] - X[None, :, :]
            g = _tensor_G(R, self.k)
            Pm = self.P[None, :, :]
            E[i:i + bloco, 0] += np.sum(g[0] * Pm[..., 0] + g[1] * Pm[..., 1] + g[2] * Pm[..., 2], axis=1)
            E[i:i + bloco, 1] += np.sum(g[1] * Pm[..., 0] + g[3] * Pm[..., 1] + g[4] * Pm[..., 2], axis=1)
            E[i:i + bloco, 2] += np.sum(g[2] * Pm[..., 0] + g[4] * Pm[..., 1] + g[5] * Pm[..., 2], axis=1)
            if self.imagem is not None:
                delta, zs, _ = self.imagem
                Xi = X.copy()
                Xi[:, 2] = 2 * zs - Xi[:, 2]
                Pi = self.P * np.array([-1, -1, 1]) * delta
                R = q[:, None, :] - Xi[None, :, :]
                g = _tensor_G(R, self.k)
                Pm = Pi[None]
                E[i:i + bloco, 0] += np.sum(g[0] * Pm[..., 0] + g[1] * Pm[..., 1] + g[2] * Pm[..., 2], axis=1)
                E[i:i + bloco, 1] += np.sum(g[1] * Pm[..., 0] + g[3] * Pm[..., 1] + g[4] * Pm[..., 2], axis=1)
                E[i:i + bloco, 2] += np.sum(g[2] * Pm[..., 0] + g[4] * Pm[..., 1] + g[5] * Pm[..., 2], axis=1)
        if self.imagem is not None and lado_interface == "substrato":
            E[:, 2] *= self.imagem[2]
        return E


def resolver(alvo: Alvo, lam_nm: float, meio="agua", pol=(1, 0, 0), kdir=(0, 0, 1),
             substrato=None, z_substrato_nm: float | None = None, tol=1e-5, maxiter=400) -> SolucaoDDA:
    """Resolve o alvo. Com substrato, a incidência é normal vinda de +z (kdir=(0,0,-1))."""
    n_m = np.real(_m(meio, lam_nm))
    k = 2 * np.pi * n_m / lam_nm
    ms = np.array([_m(mt, lam_nm) for mt in alvo.materiais]) / n_m
    alpha = polarizabilidade_ldr(ms[alvo.mat], k, alvo.d_nm)
    pol = np.asarray(pol, complex)
    imagem = None
    if substrato is not None:
        n_s = _m(substrato, lam_nm)
        eps_r = (n_s / n_m) ** 2
        delta = (eps_r - 1) / (eps_r + 1)
        zs = z_substrato_nm
        r = (n_m - n_s) / (n_m + n_s)
        kdir = np.array([0, 0, -1.0])

        def Einc(P):
            z = P[:, 2] - zs
            f = np.exp(-1j * k * z) + r * np.exp(1j * k * z)
            return pol[None, :] * f[:, None]
        imagem = (complex(delta), zs, complex(1 / eps_r))
        op = Operador(alvo, k, (complex(delta), zs))
    else:
        kdir = np.asarray(kdir, float) / np.linalg.norm(kdir)

        def Einc(P):
            return pol[None, :] * np.exp(1j * k * (P @ kdir))[:, None]
        op = Operador(alvo, k)
    N = alvo.N
    b = (alpha[:, None] * Einc(alvo.pontos)).ravel()

    def mv(x):
        P = x.reshape(N, 3)
        return (P - alpha[:, None] * op.G(P)).ravel()

    A = LinearOperator((3 * N, 3 * N), matvec=mv, dtype=complex)
    it = [0]

    def cb(_):
        it[0] += 1
    x, info = gmres(A, b, rtol=tol, restart=60, maxiter=maxiter, callback=cb, callback_type="pr_norm")
    res = float(np.linalg.norm(mv(x) - b) / np.linalg.norm(b))
    return SolucaoDDA(alvo, lam_nm, k, x.reshape(N, 3), alpha, Einc, imagem, it[0], res)


def esfera_alvo(raio_nm, material, d_nm, centro=(0, 0, 0)):
    c = np.asarray(centro, float)
    R = raio_nm
    return Alvo.de_mascara(lambda X, Y, Z: (X - c[0]) ** 2 + (Y - c[1]) ** 2 + (Z - c[2]) ** 2 <= R * R,
                           c - R, c + R, d_nm, [material])


def resolver_extrapolado(fabrica_alvo, d_nm: float, lam_nm: float, **kw) -> dict:
    """Richardson em d: resolve com passos d e 2d e extrapola as seções de choque para d → 0
    (o erro do DDA em metais é ~linear em d). Devolve também a estimativa de erro relativo.

    fabrica_alvo(d) → Alvo. O campo próximo deve vir da solução fina (``sol``)."""
    fina = resolver(fabrica_alvo(d_nm), lam_nm, **kw)
    grossa = resolver(fabrica_alvo(2 * d_nm), lam_nm, **kw)
    sf, sg = fina.secoes(), grossa.secoes()
    ext = {k: 2 * sf[k] - sg[k] for k in sf}
    erro = {k: abs(sf[k] - ext[k]) / max(abs(ext[k]), 1e-30) for k in sf}
    return {"secoes": ext, "fina": sf, "grossa": sg, "erro_relativo_fina": erro, "sol": fina}
