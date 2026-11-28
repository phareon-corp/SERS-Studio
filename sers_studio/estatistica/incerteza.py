"""Propagação de incerteza e análise de sensibilidade para qualquer modelo do programa.

Parâmetros recebem distribuições (fixo, normal, lognormal, uniforme, log-uniforme,
triangular). Amostragem por hipercubo latino; índices de Sobol de 1ª ordem e totais pelos
estimadores de Saltelli (2010) / Jansen (1999) — dizem qual parâmetro mais pesa no resultado,
isto é, o que medir primeiro.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats
from scipy.stats import qmc


@dataclass
class Dist:
    tipo: str = "fixo"            # fixo | normal | lognormal | uniforme | loguniforme | triangular
    a: float = 0.0                # fixo: valor; normal: média; lognormal: mediana; uniforme: mín; tri: mín
    b: float = 0.0                # normal: dp; lognormal: σ_g (fator); uniforme: máx; tri: moda
    c: float = 0.0                # triangular: máx

    def ppf(self, u):
        u = np.clip(u, 1e-12, 1 - 1e-12)
        if self.tipo == "fixo":
            return np.full_like(u, self.a, dtype=float)
        if self.tipo == "normal":
            return stats.norm.ppf(u, self.a, self.b)
        if self.tipo == "lognormal":
            return self.a * np.exp(np.log(self.b) * stats.norm.ppf(u))
        if self.tipo == "uniforme":
            return self.a + (self.b - self.a) * u
        if self.tipo == "loguniforme":
            return np.exp(np.log(self.a) + (np.log(self.b) - np.log(self.a)) * u)
        if self.tipo == "triangular":
            c = (self.b - self.a) / (self.c - self.a)
            return stats.triang.ppf(u, c, loc=self.a, scale=self.c - self.a)
        raise ValueError(self.tipo)

    def __str__(self):
        return {"fixo": f"{self.a:g}", "normal": f"N({self.a:g}, {self.b:g})",
                "lognormal": f"LN(med {self.a:g}, ×{self.b:g})", "uniforme": f"U({self.a:g}, {self.b:g})",
                "loguniforme": f"logU({self.a:g}, {self.b:g})",
                "triangular": f"T({self.a:g}, {self.b:g}, {self.c:g})"}[self.tipo]


def amostrar(dists: dict, n: int, semente=0) -> dict:
    nomes = [k for k, d in dists.items() if d.tipo != "fixo"]
    u = qmc.LatinHypercube(d=max(len(nomes), 1), seed=semente).random(n)
    out = {}
    for k, d in dists.items():
        out[k] = d.ppf(u[:, nomes.index(k)]) if k in nomes else np.full(n, d.a)
    return out


def propagar(modelo, dists: dict, n=200, semente=0, saida=None, progresso=None) -> dict:
    """modelo(**params) → float ou dict. Devolve amostras de entrada e saída e quantis."""
    X = amostrar(dists, n, semente)
    ys = []
    for i in range(n):
        p = {k: float(v[i]) for k, v in X.items()}
        r = modelo(**p)
        ys.append(r[saida] if saida is not None and isinstance(r, dict) else r)
        if progresso:
            progresso(i + 1, n)
    y = np.asarray(ys, float)
    return {"entradas": X, "saida": y, "q05": float(np.nanpercentile(y, 5)), "mediana": float(np.nanmedian(y)),
            "q95": float(np.nanpercentile(y, 95)), "media": float(np.nanmean(y)), "dp": float(np.nanstd(y))}


def sobol(modelo, dists: dict, n=128, semente=0, log_saida=False, progresso=None) -> dict:
    """Índices de Sobol S1 e ST (Saltelli/Jansen). Custo: n·(k + 2) avaliações."""
    nomes = [k for k, d in dists.items() if d.tipo != "fixo"]
    k = len(nomes)
    sob = qmc.Sobol(d=2 * k, scramble=True, seed=semente).random(n)
    A, B = sob[:, :k], sob[:, k:]

    def avaliar(U):
        out = []
        for row in U:
            p = {kk: (dists[kk].ppf(np.array([row[nomes.index(kk)]]))[0] if kk in nomes else dists[kk].a)
                 for kk in dists}
            v = float(modelo(**p))
            out.append(np.log(max(v, 1e-300)) if log_saida else v)
        return np.array(out)
    total = n * (k + 2)
    cont = [0]

    def prog(m):
        cont[0] += m
        if progresso:
            progresso(cont[0], total)
    fA = avaliar(A); prog(n)
    fB = avaliar(B); prog(n)
    V = np.var(np.r_[fA, fB])
    S1, ST = {}, {}
    for i, nome in enumerate(nomes):
        ABi = A.copy()
        ABi[:, i] = B[:, i]
        fABi = avaliar(ABi); prog(n)
        S1[nome] = float(np.mean(fB * (fABi - fA)) / V)
        ST[nome] = float(0.5 * np.mean((fA - fABi) ** 2) / V)
    return {"S1": S1, "ST": ST, "variancia": float(V), "avaliacoes": total}
