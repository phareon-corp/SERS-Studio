"""Espalhamento múltiplo exato por esferas alinhadas num eixo (dímeros, trímeros, cadeias).

Método de T-matriz por superposição (Mie generalizado), com uma particularidade numérica:
as matrizes de translação não vêm de fórmulas de adição fechadas — são obtidas projetando,
por quadratura de Gauss-Legendre, o campo emitido por cada multipolo de uma esfera sobre a
superfície da outra. Com as esferas no eixo z (geometria coaxial) cada ordem azimutal m se
desacopla, e o problema vira um sistema pequeno por m mesmo com n_max ~ 60–100, o que permite
gaps de ~1 nm entre partículas de 40–80 nm (o regime dos hot spots).

Para evitar estouro numérico, as amplitudes são escalonadas pelo campo na superfície de cada
esfera: a regular por j_n(ka), a emitida por h_n(ka). A matriz T fica na forma de razão
b_n h_n/j_n, calculada por razões de funções de Bessel (sem produtos de números enormes).

Validação (testes): esferas muito afastadas reproduzem Mie isolado; para esferas sem perdas
a extinção pelo teorema óptico iguala o espalhamento integrado em campo distante (conservação
de energia, sensível a qualquer erro de translação).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import assoc_legendre_p_all, spherical_jn, spherical_yn

from . import mie


# ------------------------------------------------------------------ utilidades
def _legendre(nmax, m, ct):
    """P̄_n^|m|(cosθ), dP̄/dθ e P̄/sinθ normalizados, n = 0..nmax. Formato (nmax+1, N)."""
    am = abs(m)
    ct = np.clip(ct, -1 + 1e-12, 1 - 1e-12)
    st = np.sqrt(np.maximum(1 - ct * ct, 1e-300))
    r = assoc_legendre_p_all(nmax, am, ct, norm=True, diff_n=1)
    P = r[0, :, am]
    dPdz = r[1, :, am]
    return P, -st * dPdz, P / st


def _razoes_h(nmax, z):
    """r_n = h_n(z)/h_{n-1}(z), n=1..nmax, por recorrência ascendente (estável para h)."""
    z = np.asarray(z, complex)
    h0 = -1j * np.exp(1j * z) / z
    h1 = -np.exp(1j * z) * (z + 1j) / z ** 2          # h_1(z) = −(z + i) e^{iz}/z²
    r = np.zeros((nmax + 1,) + z.shape, complex)
    r[1] = h1 / h0
    for n in range(1, nmax):
        r[n + 1] = (2 * n + 1) / z - 1.0 / r[n]
    return r, h0


def _razao_hankel(nmax, z_num, z_den):
    """h_n(z_num)/h_n(z_den) para n=0..nmax e as razões r_n(z_num) (para derivadas)."""
    rn, h0n = _razoes_h(nmax, z_num)
    rd, h0d = _razoes_h(nmax, z_den)
    out = np.zeros((nmax + 1,) + np.shape(z_num), complex)
    out[0] = h0n / h0d
    for n in range(1, nmax + 1):
        out[n] = out[n - 1] * rn[n] / rd[n]
    return out, rn


def _razoes_j(nmax, z):
    """Rψ_n = ψ_{n-1}/ψ_n = j_{n-1}/j_n · (1)… por recorrência descendente (estável)."""
    z = complex(z)
    ns = nmax + int(abs(z)) + 30
    q = 0j  # j_{n+1}/j_n
    out = np.zeros(nmax + 2, complex)
    for n in range(ns, 0, -1):
        q = z / (2 * n + 1 - z * q)        # j_n / j_{n-1}
        if n <= nmax + 1:
            out[n] = 1.0 / q               # j_{n-1}/j_n
    return out


def matriz_T_escalonada(esfera: mie.Esfera, lam_nm, nmax):
    """t̃M_n = -b_n h_n/j_n e t̃N_n = -a_n ψ'_h/ψ'_j em ka (forma escalonada pela superfície)."""
    nm_ = esfera.m_meio(lam_nm)
    k = 2 * np.pi * nm_ / lam_nm
    a_ = esfera.raio
    x = k * a_
    n = np.arange(1, nmax + 1)
    Rj = _razoes_j(nmax, x)[1:nmax + 1]          # j_{n-1}/j_n
    rh, _ = _razoes_h(nmax, np.array(x))
    Rh = 1.0 / rh[1:nmax + 1]                    # h_{n-1}/h_n
    if len(esfera.camadas) == 1:
        m = esfera.camadas[0].m(lam_nm) / nm_
        mx = m * x
        nstart = int(max(nmax, abs(mx)) + 30)
        D = np.zeros(nstart + 1, complex)
        for i in range(nstart, 0, -1):
            D[i - 1] = i / mx - 1.0 / (D[i] + i / mx)
        Dn = D[1:nmax + 1]
        Ab = m * Dn + n / x
        Aa = Dn / m + n / x
        b_rat = (Ab - Rj) / (Ab - Rh)            # b_n ξ_n/ψ_n
        a_rat = (Aa - Rj) / (Aa - Rh)            # a_n ξ_n/ψ_n
    else:
        s = mie.resolver(esfera, lam_nm, nmax=nmax)
        jn = spherical_jn(n, x)
        hn = jn + 1j * spherical_yn(n, x)
        with np.errstate(all="ignore"):
            b_rat = np.nan_to_num(s.b * hn / jn)
            a_rat = np.nan_to_num(s.a * hn / jn)
    # ψ'_f/ψ_f = R_f − n/x
    dj = Rj - n / x
    dh = Rh - n / x
    tM = -b_rat
    tN = -a_rat * dh / dj
    return tM, tN


def _campo_saida(nmax, m, k, a, r, ct, st_pol=None):
    """Campos dos multipolos emitidos (escalonados na superfície r=a) em pontos (r, θ) com φ=0.

    Devolve (Mr, Mt, Mp, Nr, Nt, Np) com formato (nmax, N) — componentes esféricas locais
    para o modo e^{imφ} avaliado em φ = 0.
    """
    P, dP, Ps = _legendre(nmax, m, ct)
    ratio, rn = _razao_hankel(nmax, k * r, np.full_like(r, k * a, dtype=float))
    n = np.arange(nmax + 1)[:, None]
    rho, rho_a = k * r, k * a
    n1 = np.arange(nmax + 1)
    rna, _ = _razoes_h(nmax, np.array(rho_a, complex))
    with np.errstate(all="ignore"):
        fac = 1.0 / rn - n / rho                      # ψ'_h(ρ)/(ρ h_n(ρ))
        fac_a = (1.0 / rna - n1 / rho_a)[:, None]
    fac[0] = 0
    fac_a[0] = 1
    # M: tangencial ∝ h_n(kr)/h_n(ka)
    Mt = ratio * (1j * m * Ps)
    Mp = ratio * (-dP)
    Mr = np.zeros_like(Mt)
    # N: tangencial ∝ [ψ'_h(kr)/kr]/[ψ'_h(ka)/ka] ; radial ∝ n(n+1) h_n(kr)/kr / [ψ'_h(ka)/ka]
    with np.errstate(all="ignore"):
        nt = ratio * fac / fac_a
        nr = ratio * n * (n + 1) / rho / fac_a
    Nt = nt * dP
    Np = nt * (1j * m * Ps)
    Nr = nr * P
    sl = slice(1, nmax + 1)
    return Mr[sl], Mt[sl], Mp[sl], Nr[sl], Nt[sl], Np[sl]


@dataclass
class Cadeia:
    """Esferas no eixo z. posicoes_z_nm: centro de cada esfera (nm)."""
    esferas: list
    posicoes_z_nm: list
    meio: object = "agua"

    @classmethod
    def dimero(cls, esfera: mie.Esfera, gap_nm: float, meio=None, esfera2: mie.Esfera | None = None):
        e2 = esfera2 or esfera
        d = esfera.raio + e2.raio + gap_nm
        return cls([esfera, e2], [-d / 2, d / 2], meio or esfera.meio)

    def n_meio(self, lam):
        return self.esferas[0].m_meio(lam)


@dataclass
class SolucaoCadeia:
    cadeia: Cadeia
    lam_nm: float
    k: float
    nmax: int
    ms: list
    p: dict            # (s, m) -> array nmax  (M emitido, escalonado)
    q: dict            # (s, m) -> array nmax  (N emitido, escalonado)
    kdir: np.ndarray
    pol: np.ndarray

    def campo_espalhado(self, pontos):
        P = np.atleast_2d(np.asarray(pontos, float))
        E = np.zeros((len(P), 3), complex)
        for s, (esf, zc) in enumerate(zip(self.cadeia.esferas, self.cadeia.posicoes_z_nm)):
            x, y, z = P[:, 0], P[:, 1], P[:, 2] - zc
            r = np.sqrt(x * x + y * y + z * z)
            r = np.maximum(r, esf.raio * 1.0000001)
            ct = z / r
            st = np.sqrt(np.maximum(1 - ct * ct, 0))
            ph = np.arctan2(y, x)
            Er = np.zeros(len(P), complex)
            Et = np.zeros(len(P), complex)
            Ep = np.zeros(len(P), complex)
            for m in self.ms:
                Mr, Mt, Mp, Nr, Nt, Np = _campo_saida(self.nmax, m, self.k, esf.raio, r, ct)
                ps = self.p[(s, m)][:, None]
                qs = self.q[(s, m)][:, None]
                fase = np.exp(1j * m * ph)
                Er += fase * np.sum(qs * Nr, axis=0)
                Et += fase * np.sum(ps * Mt + qs * Nt, axis=0)
                Ep += fase * np.sum(ps * Mp + qs * Np, axis=0)
            cp, sp = np.cos(ph), np.sin(ph)
            E[:, 0] += Er * st * cp + Et * ct * cp - Ep * sp
            E[:, 1] += Er * st * sp + Et * ct * sp + Ep * cp
            E[:, 2] += Er * ct - Et * st
        return E

    def campo_incidente(self, pontos):
        P = np.atleast_2d(np.asarray(pontos, float))
        return self.pol[None, :] * np.exp(1j * self.k * (P @ self.kdir))[:, None]

    def campo(self, pontos):
        """Campo total fora das esferas (dentro delas não é calculado)."""
        return self.campo_incidente(pontos) + self.campo_espalhado(pontos)

    def secoes(self, n_theta=60, n_phi=60):
        """C_ext pelo teorema óptico e C_sca pela integração do campo distante (nm²)."""
        Rfar = 1e6 * 2 * np.pi / self.k
        F = lambda dirs: self.campo_espalhado(Rfar * dirs) * Rfar * np.exp(-1j * self.k * Rfar)
        Ff = F(self.kdir[None, :])[0]
        cext = 4 * np.pi / self.k * np.imag(np.vdot(self.pol, Ff))
        mu, w = np.polynomial.legendre.leggauss(n_theta)
        ph = np.linspace(0, 2 * np.pi, n_phi, endpoint=False)
        MU, PH = np.meshgrid(mu, ph, indexing="ij")
        st = np.sqrt(1 - MU ** 2)
        D = np.stack([st * np.cos(PH), st * np.sin(PH), MU], -1).reshape(-1, 3)
        W = np.repeat(w[:, None], n_phi, axis=1).ravel() * 2 * np.pi / n_phi
        csca = float(np.sum(np.sum(abs(F(D)) ** 2, axis=1) * W))
        return {"Cext": float(cext), "Csca": csca, "Cabs": float(cext) - csca}


def resolver(cadeia: Cadeia, lam_nm: float, kdir=(1, 0, 0), pol=(0, 0, 1), nmax: int | None = None,
             mmax: int | None = None, n_quad: int | None = None) -> SolucaoCadeia:
    """Resolve a cadeia. Padrão: incidência ⟂ ao eixo, polarização ao longo do eixo (modo
    longitudinal, o que acende o hot spot do gap).

    nmax: ordem multipolar (padrão escolhido pelo menor gap relativo); mmax: ordens azimutais
    (o incidente excita todas, mas só |m| ≤ mmax têm amplitude relevante para x pequeno).
    """
    kdir = np.asarray(kdir, float)
    kdir /= np.linalg.norm(kdir)
    pol = np.asarray(pol, complex)
    pol = pol - kdir * np.dot(kdir, pol)
    pol /= np.linalg.norm(pol)
    S = len(cadeia.esferas)
    nm_ = cadeia.n_meio(lam_nm)
    k = 2 * np.pi * nm_ / lam_nm
    zs = np.asarray(cadeia.posicoes_z_nm, float)
    raios = np.array([e.raio for e in cadeia.esferas])
    if nmax is None:
        gmin = np.inf
        for i in range(S):
            for j in range(i + 1, S):
                gmin = min(gmin, abs(zs[j] - zs[i]) - raios[i] - raios[j])
        rel = max(gmin, 0.05) / raios.min()
        nmax = int(np.clip(mie.n_max_wiscombe(k * raios.max()) + 9 / np.sqrt(rel), 12, 110))
    xmax = k * raios.max()
    mmax = mmax if mmax is not None else int(min(nmax, max(4, np.ceil(xmax + 4 * xmax ** (1 / 3) + 3))))
    nq = n_quad or (2 * nmax + 20)
    mu, w = np.polynomial.legendre.leggauss(nq)
    Tm = [matriz_T_escalonada(e, lam_nm, nmax) for e in cadeia.esferas]
    ms = list(range(-mmax, mmax + 1))
    nphi = 2 * mmax + 8
    phis = np.linspace(0, 2 * np.pi, nphi, endpoint=False)
    p, q = {}, {}

    def projetar(Et, Ep, m, ct_):
        """Projeta (Eθ, Eφ) (formato (nq,) em φ-modo m) sobre X_n, Y_n normalizados."""
        P, dP, Ps = _legendre(nmax, m, ct_)
        X_t, X_p = 1j * m * Ps, -dP
        Y_t, Y_p = dP, 1j * m * Ps
        n = np.arange(nmax + 1)[:, None]
        norma = np.where(n > 0, n * (n + 1.0), 1.0)          # ∫(|X|²) sinθ dθ = n(n+1) com P̄ normalizado
        e = np.sum(w[None, :] * (np.conj(X_t) * Et[None] + np.conj(X_p) * Ep[None]), axis=1) / norma[:, 0]
        f = np.sum(w[None, :] * (np.conj(Y_t) * Et[None] + np.conj(Y_p) * Ep[None]), axis=1) / norma[:, 0]
        e[np.arange(nmax + 1) < max(abs(m), 1)] = 0
        f[np.arange(nmax + 1) < max(abs(m), 1)] = 0
        return e[1:], f[1:]

    # incidente: avalia na superfície de cada esfera, FFT em φ, projeção em θ
    inc = {}
    for s in range(S):
        a = raios[s]
        st = np.sqrt(1 - mu ** 2)
        PT = np.stack([np.outer(st, np.cos(phis)), np.outer(st, np.sin(phis)), np.outer(mu, np.ones(nphi))], -1) * a
        Pg = PT.reshape(-1, 3) + np.array([0, 0, zs[s]])
        E = (pol[None, :] * np.exp(1j * k * (Pg @ kdir))[:, None]).reshape(nq, nphi, 3)
        TH, PH = np.meshgrid(np.arccos(mu), phis, indexing="ij")
        th_v = np.stack([np.cos(TH) * np.cos(PH), np.cos(TH) * np.sin(PH), -np.sin(TH)], -1)
        ph_v = np.stack([-np.sin(PH), np.cos(PH), np.zeros_like(PH)], -1)
        Et = np.sum(E * th_v, -1)
        Ep = np.sum(E * ph_v, -1)
        Etm = np.fft.fft(Et, axis=1) / nphi       # coeficiente de e^{imφ}
        Epm = np.fft.fft(Ep, axis=1) / nphi
        for m in ms:
            inc[(s, m)] = projetar(Etm[:, m % nphi], Epm[:, m % nphi], m, mu)

    # translações por projeção (coaxial: m se conserva) e solução por bloco m
    for m in ms:
        nb = nmax
        tam = S * 2 * nb
        A = np.eye(tam, dtype=complex)
        rhs = np.zeros(tam, complex)
        for s in range(S):
            e_inc, f_inc = inc[(s, m)]
            tM, tN = Tm[s]
            o = s * 2 * nb
            rhs[o:o + nb] = tM * e_inc
            rhs[o + nb:o + 2 * nb] = tN * f_inc
            ct_t = mu
            a_t = raios[s]
            for s2 in range(S):
                if s2 == s:
                    continue
                # pontos da superfície da esfera s no referencial de s2
                rho_c = a_t * np.sqrt(1 - ct_t ** 2)
                z_rel = a_t * ct_t + zs[s] - zs[s2]
                r2 = np.sqrt(rho_c ** 2 + z_rel ** 2)
                ct2 = z_rel / r2
                st2 = rho_c / r2
                st_t = np.sqrt(1 - ct_t ** 2)
                Mr, Mt, Mp, Nr, Nt, Np = _campo_saida(nmax, m, k, raios[s2], r2, ct2)

                def para_s(Fr, Ft, Fp):
                    Erho = Fr * st2 + Ft * ct2
                    Ez = Fr * ct2 - Ft * st2
                    return Erho * ct_t - Ez * st_t, Fp      # (Eθ, Eφ) no referencial de s

                o2 = s2 * 2 * nb
                tM, tN = Tm[s]
                for nn in range(nb):
                    Et_, Ep_ = para_s(Mr[nn], Mt[nn], Mp[nn])
                    e, f = projetar(Et_, Ep_, m, ct_t)
                    A[o:o + nb, o2 + nn] -= tM * e
                    A[o + nb:o + 2 * nb, o2 + nn] -= tN * f
                    Et_, Ep_ = para_s(Nr[nn], Nt[nn], Np[nn])
                    e, f = projetar(Et_, Ep_, m, ct_t)
                    A[o:o + nb, o2 + nb + nn] -= tM * e
                    A[o + nb:o + 2 * nb, o2 + nb + nn] -= tN * f
        sol = np.linalg.solve(A, rhs)
        for s in range(S):
            o = s * 2 * nb
            p[(s, m)] = sol[o:o + nb]
            q[(s, m)] = sol[o + nb:o + 2 * nb]
    return SolucaoCadeia(cadeia, lam_nm, k, nmax, ms, p, q, kdir, pol)


def ef_gap(sol: SolucaoCadeia, sol_stokes: SolucaoCadeia | None = None) -> float:
    """EF no centro do gap entre as duas primeiras esferas."""
    c = sol.cadeia
    zg = (c.posicoes_z_nm[0] + c.esferas[0].raio + c.posicoes_z_nm[1] - c.esferas[1].raio) / 2
    p = np.array([[0, 0, zg]])
    IL = np.sum(abs(sol.campo(p)) ** 2)
    IR = IL if sol_stokes is None else np.sum(abs(sol_stokes.campo(p)) ** 2)
    return float(IL * IR)


def ef_superficie_dimero(sol: SolucaoCadeia, sol_stokes=None, distancia_nm=1.0, n_theta=60, n_phi=48):
    """Distribuição do EF sobre as superfícies (a distância d) das esferas da cadeia."""
    efs, ws = [], []
    for s, (esf, zc) in enumerate(zip(sol.cadeia.esferas, sol.cadeia.posicoes_z_nm)):
        P, W = mie.pontos_esfera(esf.raio + distancia_nm, n_theta, n_phi)
        P = P + np.array([0, 0, zc])
        # descarta pontos que caem dentro de outra esfera
        ok = np.ones(len(P), bool)
        for s2, (e2, z2) in enumerate(zip(sol.cadeia.esferas, sol.cadeia.posicoes_z_nm)):
            if s2 != s:
                ok &= np.linalg.norm(P - np.array([0, 0, z2]), axis=1) > e2.raio
        IL = np.sum(abs(sol.campo(P[ok])) ** 2, axis=1)
        IR = IL if sol_stokes is None else np.sum(abs(sol_stokes.campo(P[ok])) ** 2, axis=1)
        efs.append(IL * IR)
        ws.append(W[ok] * esf.raio ** 2)
    ef = np.concatenate(efs)
    w = np.concatenate(ws)
    w = w / w.sum()
    return {"EF": ef, "pesos": w, "EF_medio": float(np.sum(ef * w)), "EF_max": float(ef.max())}
