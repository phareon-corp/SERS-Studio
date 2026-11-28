"""Descritores sem modelo, definidos por receita (janelas editáveis).

Tipos: altura · razao_alturas · relativa · area · centroide · fwhm · media · centroide_nm ·
area_linha_base · razao (entre descritores). Cada descritor lê a saída de um ramo do pipeline.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..nucleo.parametros import Procedencia
from .etapas import trapz

TIPOS = {
    "altura": "Altura do sinal (interpolada) numa posição.",
    "razao_alturas": "Razão entre as alturas em duas posições.",
    "relativa": "Altura numa posição dividida pela altura numa banda de referência.",
    "area": "Área (regra do trapézio) numa janela.",
    "centroide": "Centroide Σx·y/Σy numa janela (posição média ponderada pela intensidade).",
    "fwhm": "Largura a meia altura empírica do máximo dentro da janela (sem modelo).",
    "media": "Média do sinal numa janela (ex.: nível de luminescência).",
    "centroide_nm": "Centroide do sinal (parte positiva) numa janela, convertido em nm pelo laser declarado.",
    "area_linha_base": "Área da linha de base removida numa janela (guarda a luminescência como informação).",
    "razao": "Razão entre dois descritores (com piso opcional no denominador).",
}


@dataclass
class Descritor:
    nome: str
    tipo: str
    ramo: str = ""
    posicao: float | None = None
    referencia: float | None = None
    janela: tuple | None = None
    num: str | None = None
    den: str | None = None
    den_min: float | None = None
    central: str = "media"            # estatística de grupo: media | mediana
    rotulo: str = ""
    unidade: str = ""
    significado: str = ""
    extra: dict = field(default_factory=dict)

    @classmethod
    def de_dict(cls, d: dict) -> "Descritor":
        d = dict(d)
        conhecidos = {"nome", "tipo", "ramo", "posicao", "referencia", "janela", "num", "den", "den_min", "central",
                      "rotulo", "unidade", "significado"}
        extra = {k: d.pop(k) for k in list(d) if k not in conhecidos}
        if d.get("tipo") not in TIPOS:
            raise ValueError(f"descritor {d.get('nome')}: tipo desconhecido '{d.get('tipo')}' "
                             f"(use {', '.join(TIPOS)})")
        if d.get("janela") is not None:
            d["janela"] = tuple(float(v) for v in d["janela"])
        if isinstance(d.get("posicao"), list):        # razao_alturas: [p1, p2]
            extra["posicoes"] = [float(v) for v in d.pop("posicao")]
        return cls(**d, extra=extra)

    def para_dict(self) -> dict:
        d = {"nome": self.nome, "tipo": self.tipo}
        for k in ("ramo", "posicao", "referencia", "num", "den", "den_min", "rotulo", "unidade", "significado"):
            v = getattr(self, k)
            if v not in (None, ""):
                d[k] = v
        if self.janela is not None:
            d["janela"] = list(self.janela)
        if self.central != "media":
            d["central"] = self.central
        d.update(self.extra)
        return d

    @property
    def procedencia(self):
        return Procedencia.MEDIDO

    def definicao(self) -> str:
        t = self.tipo
        j = f"{self.janela[0]:g}–{self.janela[1]:g} cm⁻¹" if self.janela else ""
        if t == "altura":
            return f"y({self.posicao:g} cm⁻¹) no ramo {self.ramo}"
        if t == "razao_alturas":
            p = self.extra.get("posicoes", [self.posicao, self.referencia])
            return f"y({p[0]:g}) / y({p[1]:g}) no ramo {self.ramo}"
        if t == "relativa":
            return f"y({self.posicao:g}) / y({self.referencia:g}) no ramo {self.ramo}"
        if t == "area":
            return f"∫y dx em {j} (ramo {self.ramo})"
        if t == "centroide":
            return f"Σx·y/Σy em {j} (ramo {self.ramo})"
        if t == "fwhm":
            return f"FWHM empírica do máximo em {j} (ramo {self.ramo})"
        if t == "media":
            return f"média de y em {j} (ramo {self.ramo})"
        if t == "centroide_nm":
            return f"centroide de max(y,0) em {j} → nm pelo laser (ramo {self.ramo})"
        if t == "area_linha_base":
            return f"∫(linha de base) dx em {j} (ramo {self.ramo})"
        if t == "razao":
            return f"{self.num} / " + (f"max({self.den}, {self.den_min:g})" if self.den_min is not None else str(self.den))
        return t


def _sel(x, j):
    return (x > j[0]) & (x < j[1])


def fwhm_empirica(x, y, janela):
    s = _sel(x, janela)
    xx, yy = x[s], y[s]
    if len(xx) < 3:
        return float("nan")
    i = int(np.argmax(yy))
    h = yy[i] / 2
    if h <= 0:
        return float("nan")
    esq = np.where(yy[:i] < h)[0]
    dir_ = np.where(yy[i:] < h)[0]
    if not len(esq) or not len(dir_):
        return float("nan")
    a = esq[-1]
    xa = np.interp(h, [yy[a], yy[a + 1]], [xx[a], xx[a + 1]])
    b = i + dir_[0]
    xb = np.interp(h, [yy[b], yy[b - 1]], [xx[b], xx[b - 1]])
    return float(xb - xa)


def calcular(desc: list[Descritor], ramos: dict, laser_nm: float | None = None) -> dict:
    """ramos: {nome_ramo: (x, y, ctx)}. Devolve {nome_descritor: valor} na ordem das dependências."""
    out = {}
    pendentes = list(desc)
    for _ in range(len(desc) + 1):
        resto = []
        for d in pendentes:
            if d.tipo == "razao":
                if d.num in out and d.den in out:
                    den = out[d.den]
                    if d.den_min is not None:
                        den = max(den, d.den_min)
                    out[d.nome] = out[d.num] / den if den != 0 else float("nan")
                else:
                    resto.append(d)
                continue
            x, y, ctx = ramos[d.ramo]
            t = d.tipo
            if t == "altura":
                v = np.interp(d.posicao, x, y)
            elif t == "razao_alturas":
                p = d.extra.get("posicoes", [d.posicao, d.referencia])
                v = np.interp(p[0], x, y) / np.interp(p[1], x, y)
            elif t == "relativa":
                v = np.interp(d.posicao, x, y) / np.interp(d.referencia, x, y)
            elif t == "area":
                s = _sel(x, d.janela)
                v = trapz(y[s], x[s])
            elif t == "centroide":
                s = _sel(x, d.janela)
                v = np.sum(x[s] * y[s]) / np.sum(y[s])
            elif t == "fwhm":
                v = fwhm_empirica(x, y, d.janela)
            elif t == "media":
                v = np.mean(y[_sel(x, d.janela)])
            elif t == "centroide_nm":
                s = _sel(x, d.janela)
                yc = np.clip(y[s], 0, None)
                c = np.sum(x[s] * yc) / np.sum(yc) if yc.sum() > 0 else float("nan")
                v = 1e7 / (1e7 / laser_nm - c) if laser_nm else float("nan")
                out[d.nome + "_cm"] = float(c)
            elif t == "area_linha_base":
                b = ctx.get("linha_base")
                xb = ctx.get("x_linha_base", x)
                if b is None:
                    v = float("nan")
                else:
                    s = _sel(xb, d.janela)
                    v = trapz(b[s], xb[s])
            else:
                raise ValueError(t)
            out[d.nome] = float(v)
        if not resto:
            break
        if len(resto) == len(pendentes):
            raise ValueError("descritores com dependência circular ou inexistente: " + ", ".join(r.nome for r in resto))
        pendentes = resto
    return out


def explicar(desc: list[Descritor]) -> dict:
    return {"titulo": "Descritores sem modelo",
            "equacao": ["altura: y(x₀) por interpolação linear",
                        "centroide: x̄ = Σ xᵢ·yᵢ / Σ yᵢ  (soma direta sobre os pontos da janela aberta)",
                        "área: ∫ y dx (trapézios)   ·   FWHM: cruzamentos de y = y_max/2 interpolados",
                        "λ_em(nm) = 10⁷ / (10⁷/λ_laser − Δν̃)"],
            "passos": [f"{d.nome}: {d.definicao()}" + (f" — {d.significado}" if d.significado else "") for d in desc],
            "hipoteses": ["As janelas isolam a banda ou região de interesse.",
                          "O centroide usa soma direta (não ∫): com passo variável (4,9 → 3,0 cm⁻¹ no lote fwraman) "
                          "pontos de passo maior pesam um pouco menos, como no relatório."],
            "validade": ["Alturas são sensíveis à linha de base; razões cancelam ganho do instrumento mas não "
                         "mudanças de forma.",
                         "Centroide com sinal negativo na janela (linha de base alta demais) perde sentido."],
            "referencias": ["Relatório Analise_Raman_TGZ, seção 3 (definições dos descritores do vidro)"]}
