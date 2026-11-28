"""Célula unitária: objetos geométricos com materiais, domínio, periodicidade e exportação.

Uma Celula guarda primitivas (esferas multicamada, elipsoides, bastões, estrelas, caixas e
camadas planas) num domínio retangular, com contornos periódicos opcionais em x e y. Ela
alimenta todos os motores:
    → dda.Alvo (voxelização)              → fdfd2d (corte xz, ε(x, z))
    → multiesfera (se forem esferas num eixo) → mie (esfera isolada)
e exporta para ferramentas externas: CSV (x,y,z,r,material), STL (malha de cada objeto,
importável no COMSOL/Lumerical/Blender), alvo do DDSCAT (shape.dat) e JSON reprodutível.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np


# ------------------------------------------------------------------ primitivas
@dataclass
class Prim:
    tipo: str
    material: str
    centro: tuple = (0.0, 0.0, 0.0)
    rotulo: str = ""

    def contem(self, X, Y, Z):            # pragma: no cover
        raise NotImplementedError

    def caixa(self):                       # pragma: no cover
        raise NotImplementedError


@dataclass
class EsferaP(Prim):
    raio: float = 20.0
    cascas: list = field(default_factory=list)      # [(espessura, material), ...] de dentro p/ fora

    def __init__(self, centro, raio, material, cascas=None, rotulo=""):
        super().__init__("esfera", material, tuple(map(float, centro)), rotulo)
        self.raio, self.cascas = float(raio), [(float(e), str(m)) for e, m in (cascas or [])]

    @property
    def raio_externo(self):
        return self.raio + sum(c[0] for c in self.cascas)

    def contem(self, X, Y, Z):
        c = self.centro
        return (X - c[0]) ** 2 + (Y - c[1]) ** 2 + (Z - c[2]) ** 2 <= self.raio_externo ** 2

    def material_em(self, X, Y, Z):
        c = self.centro
        r = np.sqrt((X - c[0]) ** 2 + (Y - c[1]) ** 2 + (Z - c[2]) ** 2)
        mat = np.full(np.shape(r), self.material, dtype=object)
        R = self.raio
        for esp, m in self.cascas:
            mat = np.where((r > R) & (r <= R + esp), m, mat)
            R += esp
        return mat

    def caixa(self):
        c, R = np.array(self.centro), self.raio_externo
        return c - R, c + R


@dataclass
class ElipsoideP(Prim):
    semi_eixos: tuple = (20.0, 10.0, 10.0)

    def __init__(self, centro, semi_eixos, material, rotulo=""):
        super().__init__("elipsoide", material, tuple(map(float, centro)), rotulo)
        self.semi_eixos = tuple(map(float, semi_eixos))

    def contem(self, X, Y, Z):
        c, a = self.centro, self.semi_eixos
        return ((X - c[0]) / a[0]) ** 2 + ((Y - c[1]) / a[1]) ** 2 + ((Z - c[2]) / a[2]) ** 2 <= 1

    def caixa(self):
        c, a = np.array(self.centro), np.array(self.semi_eixos)
        return c - a, c + a


@dataclass
class BastaoP(Prim):
    """Esferocilindro (nanobastão) ao longo de x: comprimento total L, raio r."""
    comprimento: float = 60.0
    raio: float = 10.0

    def __init__(self, centro, comprimento, raio, material, rotulo=""):
        super().__init__("bastao", material, tuple(map(float, centro)), rotulo)
        self.comprimento, self.raio = float(comprimento), float(raio)

    def contem(self, X, Y, Z):
        c = self.centro
        h = self.comprimento / 2 - self.raio
        xc = np.clip(X - c[0], -h, h)
        return (X - c[0] - xc) ** 2 + (Y - c[1]) ** 2 + (Z - c[2]) ** 2 <= self.raio ** 2

    def caixa(self):
        c = np.array(self.centro)
        e = np.array([self.comprimento / 2, self.raio, self.raio])
        return c - e, c + e


@dataclass
class EstrelaP(Prim):
    """Nanoestrela: núcleo esférico + n pontas cônicas de ponta arredondada (direções de Fibonacci)."""
    raio_nucleo: float = 20.0
    n_pontas: int = 12
    comprimento_ponta: float = 15.0
    raio_base: float = 6.0
    raio_ponta: float = 1.5

    def __init__(self, centro, raio_nucleo, n_pontas, comprimento_ponta, raio_base, material, raio_ponta=1.5, rotulo=""):
        super().__init__("estrela", material, tuple(map(float, centro)), rotulo)
        self.raio_nucleo, self.n_pontas = float(raio_nucleo), int(n_pontas)
        self.comprimento_ponta, self.raio_base, self.raio_ponta = float(comprimento_ponta), float(raio_base), float(raio_ponta)

    def direcoes(self):
        i = np.arange(self.n_pontas) + 0.5
        phi = np.arccos(1 - 2 * i / self.n_pontas)
        th = np.pi * (1 + 5 ** 0.5) * i
        return np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], -1)

    def contem(self, X, Y, Z):
        c = self.centro
        P = np.stack([X - c[0], Y - c[1], Z - c[2]], -1)
        dentro = np.sum(P ** 2, -1) <= self.raio_nucleo ** 2
        L = self.raio_nucleo + self.comprimento_ponta
        for u in self.direcoes():
            t = P @ u
            perp = np.sqrt(np.maximum(np.sum(P ** 2, -1) - t ** 2, 0))
            frac = np.clip(t / L, 0, 1)
            rloc = self.raio_base * (1 - frac) + self.raio_ponta * frac
            dentro |= (t >= 0) & (t <= L - self.raio_ponta) & (perp <= rloc)
            tip = u * (L - self.raio_ponta)
            dentro |= np.sum((P - tip) ** 2, -1) <= self.raio_ponta ** 2
        return dentro

    def caixa(self):
        c = np.array(self.centro)
        L = self.raio_nucleo + self.comprimento_ponta
        return c - L, c + L


@dataclass
class CaixaP(Prim):
    tamanho: tuple = (10.0, 10.0, 10.0)

    def __init__(self, centro, tamanho, material, rotulo=""):
        super().__init__("caixa", material, tuple(map(float, centro)), rotulo)
        self.tamanho = tuple(map(float, tamanho))

    def contem(self, X, Y, Z):
        c, s = self.centro, np.array(self.tamanho) / 2
        return (abs(X - c[0]) <= s[0]) & (abs(Y - c[1]) <= s[1]) & (abs(Z - c[2]) <= s[2])

    def caixa(self):
        c, s = np.array(self.centro), np.array(self.tamanho) / 2
        return c - s, c + s


@dataclass
class Camada:
    """Camada plana infinita em x,y entre z_min e z_max (substrato, filme, analito)."""
    material: str
    z_min: float
    z_max: float
    rotulo: str = ""


# ------------------------------------------------------------------ célula
@dataclass
class Celula:
    tamanho: tuple = (200.0, 200.0, 200.0)       # Lx, Ly, Lz (nm); domínio [0,L)
    periodico: tuple = (False, False)
    meio: str = "agua"
    objetos: list = field(default_factory=list)
    camadas: list = field(default_factory=list)
    descricao: str = ""
    semente: int | None = None

    # ---- consultas
    def esferas(self):
        return [o for o in self.objetos if isinstance(o, EsferaP)]

    def material_em(self, X, Y, Z):
        """Material (rótulo do registro) em cada ponto; ordem: meio → camadas → objetos."""
        mat = np.full(np.shape(X), self.meio, dtype=object)
        for c in self.camadas:
            mat = np.where((Z >= c.z_min) & (Z < c.z_max), c.material, mat)
        for o in self.objetos:
            Xs, Ys = X, Y
            m = o.contem(Xs, Ys, Z)
            if any(self.periodico):
                for dx in ((-1, 0, 1) if self.periodico[0] else (0,)):
                    for dy in ((-1, 0, 1) if self.periodico[1] else (0,)):
                        if dx == dy == 0:
                            continue
                        m |= o.contem(X + dx * self.tamanho[0], Y + dy * self.tamanho[1], Z)
            if isinstance(o, EsferaP) and o.cascas:
                mat = np.where(m, o.material_em(X, Y, Z), mat)
            else:
                mat = np.where(m, o.material, mat)
        return mat

    def fracao_volume(self, material, n=60):
        L = np.array(self.tamanho)
        g = [np.linspace(0, L[i], n, endpoint=False) + L[i] / (2 * n) for i in range(3)]
        X, Y, Z = np.meshgrid(*g, indexing="ij")
        return float(np.mean(self.material_em(X, Y, Z) == material))

    # ---- para os motores
    def para_dda(self, d_nm, materiais_metal=None, so_objetos=True):
        """Voxeliza os objetos (não as camadas/meio) para o DDA."""
        from ..fisica.dda import Alvo
        mins = np.array([o.caixa()[0] for o in self.objetos]).min(axis=0)
        maxs = np.array([o.caixa()[1] for o in self.objetos]).max(axis=0)
        n = np.maximum(np.ceil((maxs - mins) / d_nm).astype(int), 1)
        g = [mins[i] + (np.arange(n[i]) + 0.5) * d_nm for i in range(3)]
        X, Y, Z = np.meshgrid(*g, indexing="ij")
        dentro = np.zeros(X.shape, bool)
        mat = np.full(X.shape, None, dtype=object)
        for o in self.objetos:
            m = o.contem(X, Y, Z)
            dentro |= m
            mo = o.material_em(X, Y, Z) if isinstance(o, EsferaP) and o.cascas else np.full(X.shape, o.material, dtype=object)
            mat = np.where(m, mo, mat)
        ijk = np.argwhere(dentro)
        mats = mat[dentro]
        nomes = sorted(set(mats))
        idx = np.array([nomes.index(m) for m in mats])
        return Alvo(ijk, idx, nomes, d_nm, mins + 0.5 * d_nm)

    def eps_corte_xz(self, y0=None):
        """Função ε(X, Z, λ) do corte y = y0 para o FDFD 2D."""
        from ..fisica import materiais as M
        y0 = self.tamanho[1] / 2 if y0 is None else y0

        def eps(X, Z, lam):
            mats = self.material_em(X, np.full_like(X, y0), Z)
            out = np.zeros(X.shape, complex)
            for m in set(mats.ravel()):
                out[mats == m] = complex(M.obter(m).eps(lam))
            return out
        return eps

    # ---- serialização
    def to_dict(self):
        def prim(o):
            d = {k: v for k, v in o.__dict__.items()}
            d["classe"] = type(o).__name__
            return d
        return {"tamanho": list(self.tamanho), "periodico": list(self.periodico), "meio": self.meio,
                "descricao": self.descricao, "semente": self.semente,
                "objetos": [prim(o) for o in self.objetos], "camadas": [asdict(c) for c in self.camadas]}

    @classmethod
    def from_dict(cls, d):
        objs = []
        for o in d["objetos"]:
            k = o["classe"]
            if k == "EsferaCortadaP":
                from .geradores import EsferaCortadaP
                objs.append(EsferaCortadaP(o["centro"], o["raio"], o["material"], o["z_corte"], o.get("cascas"),
                                           o.get("rotulo", "")))
            elif k == "EsferaP":
                objs.append(EsferaP(o["centro"], o["raio"], o["material"], o.get("cascas"), o.get("rotulo", "")))
            elif k == "ElipsoideP":
                objs.append(ElipsoideP(o["centro"], o["semi_eixos"], o["material"], o.get("rotulo", "")))
            elif k == "BastaoP":
                objs.append(BastaoP(o["centro"], o["comprimento"], o["raio"], o["material"], o.get("rotulo", "")))
            elif k == "EstrelaP":
                objs.append(EstrelaP(o["centro"], o["raio_nucleo"], o["n_pontas"], o["comprimento_ponta"],
                                     o["raio_base"], o["material"], o.get("raio_ponta", 1.5), o.get("rotulo", "")))
            elif k == "CaixaP":
                objs.append(CaixaP(o["centro"], o["tamanho"], o["material"], o.get("rotulo", "")))
        return cls(tuple(d["tamanho"]), tuple(d["periodico"]), d["meio"], objs,
                   [Camada(**c) for c in d.get("camadas", [])], d.get("descricao", ""), d.get("semente"))

    def salvar_json(self, caminho):
        Path(caminho).write_text(json.dumps(self.to_dict(), indent=1, ensure_ascii=False, default=float))

    @classmethod
    def ler_json(cls, caminho):
        return cls.from_dict(json.loads(Path(caminho).read_text()))

    def exportar_csv(self, caminho):
        linhas = ["tipo,x_nm,y_nm,z_nm,raio_nm,raio_externo_nm,material,cascas"]
        for o in self.objetos:
            r = getattr(o, "raio", getattr(o, "raio_nucleo", 0.0))
            re_ = o.raio_externo if isinstance(o, EsferaP) else r
            cas = ";".join(f"{e}:{m}" for e, m in getattr(o, "cascas", []))
            linhas.append(f"{o.tipo},{o.centro[0]:.4f},{o.centro[1]:.4f},{o.centro[2]:.4f},{r:.4f},{re_:.4f},{o.material},{cas}")
        Path(caminho).write_text("\n".join(linhas) + "\n")

    def exportar_stl(self, caminho, resolucao=2):
        """STL ASCII: icosfera por esfera (camada externa), malha marching-cubes simplificada
        para as demais formas (via voxel). Unidades: nm."""
        tri = []
        V, F = _icosfera(resolucao)
        for o in self.objetos:
            if isinstance(o, EsferaP):
                v = V * o.raio_externo + np.array(o.centro)
                tri += [v[f] for f in F]
            else:
                tri += _malha_voxel(o, passo=max(0.5, min(np.array(o.caixa()[1]) - np.array(o.caixa()[0])) / 40))
        with open(caminho, "w") as fh:
            fh.write("solid sers_studio\n")
            for t in tri:
                nrm = np.cross(t[1] - t[0], t[2] - t[0])
                nn = np.linalg.norm(nrm)
                nrm = nrm / nn if nn else nrm
                fh.write(f" facet normal {nrm[0]:.6e} {nrm[1]:.6e} {nrm[2]:.6e}\n  outer loop\n")
                for p in t:
                    fh.write(f"   vertex {p[0]:.6e} {p[1]:.6e} {p[2]:.6e}\n")
                fh.write("  endloop\n endfacet\n")
            fh.write("endsolid sers_studio\n")
        return len(tri)

    def exportar_ddscat(self, caminho, d_nm):
        """Arquivo de alvo do DDSCAT 7 (shape.dat, opção FROM_FILE)."""
        alvo = self.para_dda(d_nm)
        ijk = alvo.ijk - alvo.ijk.min(axis=0) + 1
        with open(caminho, "w") as fh:
            fh.write(f">SERS-Studio: {self.descricao or 'alvo'}; d = {d_nm} nm; materiais: {', '.join(alvo.materiais)}\n")
            fh.write(f"{alvo.N} = NAT\n1.0 0.0 0.0 = A_1 vector\n0.0 1.0 0.0 = A_2 vector\n"
                     "1.0 1.0 1.0 = lattice spacings (d_x,d_y,d_z)/d\n0.0 0.0 0.0 = lattice offset\n"
                     "JA IX IY IZ ICOMP(x,y,z)\n")
            for j, (p, m) in enumerate(zip(ijk, alvo.mat), 1):
                c = m + 1
                fh.write(f"{j} {p[0]} {p[1]} {p[2]} {c} {c} {c}\n")
        return alvo.N


def _icosfera(sub=2):
    t = (1 + 5 ** 0.5) / 2
    V = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
         (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    F = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6),
         (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10),
         (8, 6, 7), (9, 8, 1)]
    V = [np.array(v) / np.linalg.norm(v) for v in V]
    for _ in range(sub):
        cache, F2 = {}, []

        def mid(a, b):
            k = tuple(sorted((a, b)))
            if k not in cache:
                m = (V[a] + V[b]) / 2
                V.append(m / np.linalg.norm(m))
                cache[k] = len(V) - 1
            return cache[k]
        for a, b, c in F:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            F2 += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        F = F2
    return np.array(V), np.array(F)


def _malha_voxel(o, passo):
    """Faces externas dos voxels (malha fechada em degraus; suficiente para importar e remalhar)."""
    mn, mx = o.caixa()
    n = np.ceil((np.array(mx) - np.array(mn)) / passo).astype(int) + 2
    g = [mn[i] - passo + (np.arange(n[i]) + 0.5) * passo for i in range(3)]
    X, Y, Z = np.meshgrid(*g, indexing="ij")
    M = o.contem(X, Y, Z)
    tris = []
    h = passo / 2
    for ax in range(3):
        for s in (-1, 1):
            viz = np.roll(M, -s, axis=ax)
            face = M & ~viz
            for i, j, k in np.argwhere(face):
                c = np.array([g[0][i], g[1][j], g[2][k]])
                c[ax] += s * h
                u = [a for a in range(3) if a != ax]
                q = []
                for du, dv in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                    p = c.copy()
                    p[u[0]] += du * h
                    p[u[1]] += dv * h
                    q.append(p)
                tris += [np.array([q[0], q[1], q[2]]), np.array([q[0], q[2], q[3]])]
    return tris
