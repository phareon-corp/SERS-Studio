"""Teoria de Mie para esferas homogêneas e multicamadas, com campo próximo vetorial.

Convenções (Bohren & Huffman, "Absorption and Scattering of Light by Small Particles", 1983):
onda plana incidente polarizada em x, propagando em +z no meio hospedeiro, amplitude 1,
dependência temporal exp(-iωt). Campos expandidos em harmônicos esféricos vetoriais
M_o1n e N_e1n com E_n = iⁿ(2n+1)/(n(n+1)).

Multicamadas: para cada ordem n e cada tipo (M ou N) as condições de continuidade de E e H
tangenciais nas interfaces formam um sistema linear pequeno (2L incógnitas para L camadas),
resolvido diretamente com equilíbrio de colunas. Para uma camada o resultado coincide com
os coeficientes a_n, b_n de BH (testado). Em cada região a base radial é (j_n, y_n); fora,
(j_n, h_n⁽¹⁾). Assim o mesmo conjunto de coeficientes dá o campo em qualquer ponto — inclusive
dentro de cascas (o repórter de um nanotag fica entre o núcleo de Au e a casca de sílica).

Validade: exato para esferas concêntricas em meio não absorvente. Interfaces planas
(substrato) e partículas vizinhas não entram aqui — ver ``multiesfera``, ``dda`` e ``fdfd2d``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.special import spherical_jn, spherical_yn

from . import materiais as _mat


# ----------------------------------------------------------------- funções básicas
def n_max_wiscombe(x: float, extra: int = 0) -> int:
    x = abs(x)
    return int(np.ceil(x + 4.05 * x ** (1 / 3) + 2)) + extra


def _jn(n, z, d=False):
    return spherical_jn(n, z, derivative=d)


def _yn(n, z, d=False):
    return spherical_yn(n, z, derivative=d)


def _base(f, n, z):
    """Devolve (z_n(ρ), ψ(ρ)=ρ z_n, ψ'(ρ)) para f ∈ {'j','y','h'}."""
    if f == "j":
        v, dv = _jn(n, z), _jn(n, z, True)
    elif f == "y":
        v, dv = _yn(n, z), _yn(n, z, True)
    else:
        v, dv = _jn(n, z) + 1j * _yn(n, z), _jn(n, z, True) + 1j * _yn(n, z, True)
    return v, z * v, v + z * dv


def pi_tau(mu, nmax):
    """π_n(μ), τ_n(μ) para n = 1..nmax; mu pode ser array. Formato (nmax, ...)."""
    mu = np.asarray(mu, float)
    pi = np.zeros((nmax + 1,) + mu.shape)
    tau = np.zeros_like(pi)
    pi[1] = 1.0
    if nmax >= 2:
        pi[2] = 3 * mu
    for n in range(3, nmax + 1):
        pi[n] = ((2 * n - 1) * mu * pi[n - 1] - n * pi[n - 2]) / (n - 1)
    for n in range(1, nmax + 1):
        tau[n] = n * mu * pi[n] - (n + 1) * pi[n - 1]
    return pi[1:], tau[1:]


# ---------------------------------------------------------- esfera homogênea (BH)
def coeficientes_esfera(m: complex, x: float, nmax: int | None = None):
    """a_n, b_n de BH pelo algoritmo com derivada logarítmica descendente (estável)."""
    nmax = nmax or n_max_wiscombe(x)
    mx = m * x
    nstart = int(max(nmax, abs(mx)) + 16)
    D = np.zeros(nstart + 1, complex)
    for n in range(nstart, 0, -1):
        D[n - 1] = n / mx - 1.0 / (D[n] + n / mx)
    n = np.arange(1, nmax + 1)
    psi = x * _jn(n, x)
    psi1 = x * _jn(n - 1, x)
    xi = x * (_jn(n, x) + 1j * _yn(n, x))
    xi1 = x * (_jn(n - 1, x) + 1j * _yn(n - 1, x))
    Dn = D[1:nmax + 1]
    a = ((Dn / m + n / x) * psi - psi1) / ((Dn / m + n / x) * xi - xi1)
    b = ((m * Dn + n / x) * psi - psi1) / ((m * Dn + n / x) * xi - xi1)
    return a, b


# --------------------------------------------------------------- esfera multicamada
@dataclass
class Camada:
    raio_externo_nm: float
    material: object            # Material ou chave do registro ou índice complexo

    def m(self, lam_nm):
        mat = self.material
        if isinstance(mat, str):
            mat = _mat.obter(mat)
        if isinstance(mat, (complex, float, int)):
            return complex(mat)
        return complex(mat.nk(lam_nm))


@dataclass
class Esfera:
    """Esfera de L camadas concêntricas num hospedeiro. camadas[0] é o núcleo."""
    camadas: list
    meio: object = "agua"

    @classmethod
    def simples(cls, raio_nm, material, meio="agua"):
        return cls([Camada(raio_nm, material)], meio)

    @classmethod
    def nucleo_casca(cls, raio_nucleo, material_nucleo, espessura_casca, material_casca, meio="agua"):
        return cls([Camada(raio_nucleo, material_nucleo),
                    Camada(raio_nucleo + espessura_casca, material_casca)], meio)

    @property
    def raio(self):
        return self.camadas[-1].raio_externo_nm

    def m_meio(self, lam_nm) -> float:
        mat = self.meio
        if isinstance(mat, str):
            mat = _mat.obter(mat)
        if isinstance(mat, (complex, float, int)):
            return float(np.real(mat))
        return float(np.real(mat.nk(lam_nm)))

    def indices(self, lam_nm):
        return [c.m(lam_nm) for c in self.camadas]


@dataclass
class SolucaoMie:
    lam_nm: float
    n_meio: float
    k: float                    # número de onda no meio (1/nm)
    raios: np.ndarray           # raios das interfaces (nm)
    ms: list                    # índices das camadas
    nmax: int
    cM: list                    # por região: dict base→array(nmax)
    cN: list
    a: np.ndarray = field(default=None)
    b: np.ndarray = field(default=None)

    @property
    def x(self):
        return self.k * self.raios[-1]

    # eficiências e seções de choque (nm²)
    def eficiencias(self):
        n = np.arange(1, self.nmax + 1)
        x = self.x
        qext = 2 / x ** 2 * np.sum((2 * n + 1) * np.real(self.a + self.b))
        qsca = 2 / x ** 2 * np.sum((2 * n + 1) * (abs(self.a) ** 2 + abs(self.b) ** 2))
        qback = abs(np.sum((2 * n + 1) * (-1) ** n * (self.a - self.b))) ** 2 / x ** 2
        g = 0.0
        if qsca > 0:
            an, bn = self.a, self.b
            t1 = np.sum(n[:-1] * (n[:-1] + 2) / (n[:-1] + 1) * np.real(an[:-1] * np.conj(an[1:]) + bn[:-1] * np.conj(bn[1:])))
            t2 = np.sum((2 * n + 1) / (n * (n + 1)) * np.real(an * np.conj(bn)))
            g = 4 / (x ** 2 * qsca) * (t1 + t2)
        return {"Qext": qext, "Qsca": qsca, "Qabs": qext - qsca, "Qback": qback, "g": g}

    def secoes(self):
        e = self.eficiencias()
        A = np.pi * self.raios[-1] ** 2
        return {"Cext": e["Qext"] * A, "Csca": e["Qsca"] * A, "Cabs": e["Qabs"] * A}

    def amplitudes(self, theta):
        """S1(θ), S2(θ) de BH (campo distante)."""
        mu = np.cos(np.asarray(theta, float))
        pi, tau = pi_tau(mu, self.nmax)
        n = np.arange(1, self.nmax + 1)
        f = ((2 * n + 1) / (n * (n + 1)))[:, None] if pi.ndim > 1 else (2 * n + 1) / (n * (n + 1))
        a = self.a[:, None] if pi.ndim > 1 else self.a
        b = self.b[:, None] if pi.ndim > 1 else self.b
        S1 = np.sum(f * (a * pi + b * tau), axis=0)
        S2 = np.sum(f * (a * tau + b * pi), axis=0)
        return S1, S2

    # campo próximo --------------------------------------------------------------
    def regiao(self, r):
        return np.searchsorted(self.raios, r, side="right")   # 0..L ; L = meio externo

    def campo(self, pontos_nm) -> np.ndarray:
        """Campo elétrico total (complexo, cartesiano) em pontos (N,3) em nm; |E0| = 1."""
        P = np.atleast_2d(np.asarray(pontos_nm, float))
        x, y, z = P[:, 0], P[:, 1], P[:, 2]
        r = np.sqrt(x * x + y * y + z * z)
        r = np.where(r < 1e-9, 1e-9, r)
        ct = np.clip(z / r, -1, 1)
        st = np.sqrt(1 - ct * ct)
        ph = np.arctan2(y, x)
        cp, sp = np.cos(ph), np.sin(ph)
        nmax = self.nmax
        n = np.arange(1, nmax + 1)[:, None]
        En = (1j ** n) * (2 * n + 1) / (n * (n + 1))
        pi, tau = pi_tau(ct, nmax)
        Er = np.zeros(len(r), complex)
        Et = np.zeros(len(r), complex)
        Ep = np.zeros(len(r), complex)
        reg = self.regiao(r)
        L = len(self.raios)
        for j in np.unique(reg):
            sel = reg == j
            mj = self.ms[j] if j < L else self.n_meio
            kj = 2 * np.pi * mj / self.lam_nm
            rho = kj * r[sel]
            for f in self.cM[j]:
                if j == L and f == "j":
                    # A onda incidente NÃO é somada pela série truncada em n_max: a expansão
                    # em harmônicos esféricos só converge para k·r ≲ n_max (fora disso o erro
                    # é ~1, p.ex. nanojato de microesfera). Ela entra exata abaixo.
                    continue
                zf, psi, dpsi = _base(f, n, rho[None, :])
                cm = self.cM[j][f][:, None]
                cn = self.cN[j][f][:, None]
                pis, taus = pi[:, sel], tau[:, sel]
                zr = zf / rho[None, :]
                dr = dpsi / rho[None, :]
                Er[sel] += np.sum(En * (-1j * cn) * n * (n + 1) * st[sel] * pis * zr, axis=0) * cp[sel]
                Et[sel] += np.sum(En * (cm * pis * zf + (-1j * cn) * taus * dr), axis=0) * cp[sel]
                Ep[sel] += np.sum(En * (-cm * taus * zf - (-1j * cn) * pis * dr), axis=0) * sp[sel]
        Ex = Er * st * cp + Et * ct * cp - Ep * sp
        Ey = Er * st * sp + Et * ct * sp + Ep * cp
        Ez = Er * ct - Et * st
        fora = reg == L
        Ex[fora] += np.exp(1j * self.k * z[fora])      # incidente exato, x-polarizado, ao longo de +z
        return np.stack([Ex, Ey, Ez], axis=1)

    def campo_incidente(self, pontos_nm):
        P = np.atleast_2d(np.asarray(pontos_nm, float))
        E = np.zeros((len(P), 3), complex)
        E[:, 0] = np.exp(1j * self.k * P[:, 2])
        return E


def resolver(esfera: Esfera, lam_nm: float, nmax: int | None = None, extra_campo: int = 0) -> SolucaoMie:
    """Resolve a esfera (1 ou mais camadas) em um comprimento de onda."""
    nm_ = esfera.m_meio(lam_nm)
    k = 2 * np.pi * nm_ / lam_nm
    raios = np.array([c.raio_externo_nm for c in esfera.camadas], float)
    ms = esfera.indices(lam_nm)
    x = k * raios[-1]
    xm = max([abs(m) * k / nm_ * R for m, R in zip(ms, raios)] + [x])
    nmax = nmax or max(n_max_wiscombe(xm) + extra_campo, 8)
    L = len(raios)
    nn = np.arange(1, nmax + 1)

    if L == 1:
        a, b = coeficientes_esfera(ms[0] / nm_, x, nmax)
        # coeficientes internos de BH (c_n, d_n)
        m = ms[0] / nm_
        mx = m * x
        jx, jmx = _jn(nn, x), _jn(nn, mx)
        hx = jx + 1j * _yn(nn, x)
        dpx = jx + x * _jn(nn, x, True)
        dpmx = jmx + mx * _jn(nn, mx, True)
        dhx = hx + x * (_jn(nn, x, True) + 1j * _yn(nn, x, True))
        # BH eq. 4.52–4.53 com μ = μ1 = 1 (funções esféricas, não de Riccati)
        c = (jx * dhx - hx * dpx) / (jmx * dhx - hx * dpmx)
        d = (m * jx * dhx - m * hx * dpx) / (m * m * jmx * dhx - hx * dpmx)
        cM = [{"j": c}, {"j": np.ones(nmax, complex), "h": -b}]
        cN = [{"j": d}, {"j": np.ones(nmax, complex), "h": -a}]
        return SolucaoMie(lam_nm, nm_, k, raios, ms, nmax, cM, cN, a, b)

    # multicamada: incógnitas [core_j, (s_j, s_y) para cada casca, out_h]
    k_reg = [2 * np.pi * m / lam_nm for m in ms] + [k]
    bases = [["j"]] + [["j", "y"] for _ in range(L - 1)] + [["j", "h"]]
    cM = [{f: np.zeros(nmax, complex) for f in bs} for bs in bases]
    cN = [{f: np.zeros(nmax, complex) for f in bs} for bs in bases]
    idx = {}
    col = 0
    for j, bs in enumerate(bases):
        for f in bs:
            if j == L and f == "j":
                continue
            idx[(j, f)] = col
            col += 1
    nunk = col
    for tipo in ("M", "N"):
        for i_n, n in enumerate(nn):
            A = np.zeros((2 * L, nunk), complex)
            rhs = np.zeros(2 * L, complex)
            for s in range(L):                       # interface s entre regiões s e s+1
                R = raios[s]
                for lado, j in ((+1, s), (-1, s + 1)):
                    kj = k_reg[j]
                    for f in bases[j]:
                        _, psi, dpsi = _base(f, n, kj * R)
                        if tipo == "M":
                            e1, e2 = psi / kj, dpsi
                        else:
                            e1, e2 = dpsi / kj, psi
                        if j == L and f == "j":       # incidente (coef. 1, conhecido) → lado direito
                            rhs[2 * s] += e1
                            rhs[2 * s + 1] += e2
                            continue
                        A[2 * s, idx[(j, f)]] += lado * e1
                        A[2 * s + 1, idx[(j, f)]] += lado * e2
            # Σ_interna − Σ_externa = 0, com o incidente passado para a direita
            esc = np.max(np.abs(A), axis=0)
            esc[esc == 0] = 1
            sol = np.linalg.solve(A / esc, rhs) / esc
            alvo = cM if tipo == "M" else cN
            for (j, f), c_ in idx.items():
                alvo[j][f][i_n] = sol[c_]
    for alvo in (cM, cN):
        alvo[L]["j"][:] = 1.0
    b = -cM[L]["h"]
    a = -cN[L]["h"]
    return SolucaoMie(lam_nm, nm_, k, raios, ms, nmax, cM, cN, a, b)


# ------------------------------------------------------------------ espectros e SERS
def espectro(esfera: Esfera, lams_nm) -> dict:
    """Eficiências e seções de choque em função de λ."""
    out = {k: [] for k in ("Qext", "Qsca", "Qabs", "Cext", "Csca", "Cabs")}
    for lam in np.atleast_1d(lams_nm):
        s = resolver(esfera, float(lam))
        e, c = s.eficiencias(), s.secoes()
        for k in ("Qext", "Qsca", "Qabs"):
            out[k].append(e[k])
        for k in ("Cext", "Csca", "Cabs"):
            out[k].append(c[k])
    return {k: np.array(v) for k, v in out.items()} | {"lam_nm": np.atleast_1d(np.asarray(lams_nm, float))}


def pontos_esfera(raio_nm, n_theta=48, n_phi=96):
    """Pontos de quadratura numa superfície esférica (Gauss-Legendre em cosθ, uniforme em φ)."""
    mu, w = np.polynomial.legendre.leggauss(n_theta)
    ph = np.linspace(0, 2 * np.pi, n_phi, endpoint=False)
    MU, PH = np.meshgrid(mu, ph, indexing="ij")
    st = np.sqrt(1 - MU ** 2)
    P = raio_nm * np.stack([st * np.cos(PH), st * np.sin(PH), MU], axis=-1).reshape(-1, 3)
    W = (np.repeat(w[:, None], n_phi, axis=1) * (2 * np.pi / n_phi) / (4 * np.pi)).ravel()
    return P, W


def intensificacao_superficie(esfera: Esfera, lam_laser_nm: float, lam_stokes_nm: float | None = None,
                              distancia_nm: float = 1.0, raio_avaliacao_nm: float | None = None,
                              n_theta=48, n_phi=96) -> dict:
    """Fator de intensificação eletromagnético SERS sobre uma esfera de avaliação.

    EF(r) = |E(λ_L, r)|² · |E(λ_R, r)|²  (aproximação de Kerker / "|E|⁴" generalizada para
    o deslocamento Stokes; Le Ru & Etchegoin, Principles of SERS, 2009, cap. 4).
    Devolve o máximo, a média de superfície ⟨EF⟩ e os valores por ponto (com pesos).
    raio_avaliacao_nm permite avaliar dentro de uma casca (posição do repórter).
    """
    R = raio_avaliacao_nm if raio_avaliacao_nm is not None else esfera.raio + distancia_nm
    P, W = pontos_esfera(R, n_theta, n_phi)
    sL = resolver(esfera, lam_laser_nm, extra_campo=10)
    IL = np.sum(abs(sL.campo(P)) ** 2, axis=1)
    if lam_stokes_nm is None or abs(lam_stokes_nm - lam_laser_nm) < 1e-9:
        IR = IL
    else:
        sR = resolver(esfera, lam_stokes_nm, extra_campo=10)
        IR = np.sum(abs(sR.campo(P)) ** 2, axis=1)
    ef = IL * IR
    return {"EF_max": float(ef.max()), "EF_medio": float(np.sum(ef * W)), "EF": ef, "pesos": W,
            "I_laser_medio": float(np.sum(IL * W)), "pontos": P, "raio_nm": R}


def mapa_plano(sol: SolucaoMie, extensao_nm: float, n: int = 201, plano="xz"):
    """|E|² num plano que passa pelo centro (xz contém a polarização e a propagação)."""
    u = np.linspace(-extensao_nm, extensao_nm, n)
    U, V = np.meshgrid(u, u, indexing="xy")
    Z0 = np.zeros_like(U)
    if plano == "xz":
        P = np.stack([U, Z0, V], -1)
    elif plano == "xy":
        P = np.stack([U, V, Z0], -1)
    else:
        P = np.stack([Z0, U, V], -1)
    E = sol.campo(P.reshape(-1, 3)).reshape(n, n, 3)
    return u, np.sum(abs(E) ** 2, axis=-1)


def polarizabilidade_dipolar(esfera: Esfera, lam_nm: float) -> complex:
    """α elétrico dinâmico a partir de a₁: α = 6πi a₁ / k³ (nm³, unidades do meio)."""
    s = resolver(esfera, lam_nm)
    return 6j * np.pi * s.a[0] / s.k ** 3


def pico_lspr(esfera: Esfera, lam_min=300, lam_max=1100, passo=2.0, grandeza="Qext"):
    lams = np.arange(lam_min, lam_max + passo, passo)
    e = espectro(esfera, lams)
    i = int(np.argmax(e[grandeza]))
    if 0 < i < len(lams) - 1:         # refinamento parabólico
        y0, y1, y2 = e[grandeza][i - 1:i + 2]
        den = y0 - 2 * y1 + y2
        dl = 0.5 * (y0 - y2) / den * passo if den != 0 else 0.0
        return float(lams[i] + dl), float(y1)
    return float(lams[i]), float(e[grandeza][i])
