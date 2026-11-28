"""Estilo dos gráficos a partir dos tokens Phareon (temas claro e escuro).

Regras (Design/decisoes, ADR-001..003; padrão já aprovado no MOS-Studio):
  • laranja #FF4A1C = a série principal simulada / o resultado (sinal), com parcimônia;
  • séries de comparação em tinta, tinta-dim e o azul de campo do MOS (#2a78d6/#3987e5);
  • dado MEDIDO em tinta neutra com marcadores (o ciano --beam segue reservado, ADR-002);
  • mapas de intensidade: escala sequencial do fundo até o laranja (sem arco-íris);
    campos com sinal: divergente azul ↔ neutro ↔ laranja;
  • texto em Geist / Geist Mono quando instalados.
"""
from __future__ import annotations

import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap, to_rgba

from ..ui.theme import tokens

_TEMA = {"nome": tokens.DEFAULT_THEME}


def _rgba(s):
    s = s.strip()
    if s.startswith("rgba"):
        r, g, b, a = [float(x) for x in s[s.index("(") + 1:s.index(")")].split(",")]
        return (r / 255, g / 255, b / 255, a / 255 if a > 1 else a)
    return to_rgba(s)


def paleta(tema=None):
    return tokens.palette(tema or _TEMA["nome"])


def cores_series(tema=None):
    c = paleta(tema)
    return [c["accent"], c["ink"], c["field-neg"], c["ink-dim"], c["amber"], c["ink-faint"]]


def cmap_intensidade(tema=None):
    """Sequencial neutra que só chega ao laranja no topo (hot spots) — orçamento do ADR-001."""
    c = paleta(tema)
    escuro = (tema or _TEMA["nome"]) == "escuro"
    paradas = [c["bg-2"], c["ink-faint"], c["ink-dim"], c["accent"], "#FFD9C7" if escuro else "#7A1E05"]
    return LinearSegmentedColormap.from_list("phareon_seq", list(zip([0, 0.35, 0.7, 0.92, 1.0], paradas)))


def cmap_divergente(tema=None):
    c = paleta(tema)
    return LinearSegmentedColormap.from_list("phareon_div", [c["field-neg"], c["field-mid"], c["field-pos"]])


def cor_material(chave: str, tema=None):
    """Cores de materiais nas células (neutras, metais em tons próprios; laranja não)."""
    c = paleta(tema)
    escuro = (tema or _TEMA["nome"]) == "escuro"
    tabela = {"Au": "#C9A227", "Ag": "#C8CCD2" if escuro else "#8E949C", "Cu": "#B87333", "Al": "#A0A4A8",
              "Ag2S": "#4A4036"}
    base = chave.split("-")[0].split(":")[0]
    if base in tabela:
        return tabela[base]
    if base in ("monocamada",):
        return c["accent"]
    if base in ("silica-casca", "SiO2", "solgel"):
        return c["field-neg"]
    return c["ink-faint"]


def aplicar(tema: str | None = None):
    """Aplica o estilo global do matplotlib para o tema pedido."""
    if tema:
        _TEMA["nome"] = tema
    c = paleta()
    sans = _familia("sans")
    mpl.rcParams.update({
        "figure.facecolor": c["bg"], "axes.facecolor": c["bg"], "savefig.facecolor": c["bg"],
        "axes.edgecolor": _rgba(c["line-strong"]), "axes.labelcolor": c["ink-dim"], "text.color": c["ink"],
        "xtick.color": c["ink-dim"], "ytick.color": c["ink-dim"], "grid.color": _rgba(c["line"]),
        "axes.grid": True, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "axes.prop_cycle": mpl.cycler(color=cores_series()), "lines.linewidth": 1.6,
        "font.family": [sans, "DejaVu Sans"], "font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5,
        "axes.titleweight": "regular", "axes.titlecolor": c["ink"], "axes.titlelocation": "left",
        "legend.frameon": False, "legend.fontsize": 8.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "image.cmap": "viridis", "figure.dpi": 100, "savefig.dpi": 160, "mathtext.fontset": "dejavusans",
    })
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mpl.colormaps.register(cmap_intensidade(), name="phareon_seq", force=True)
        mpl.colormaps.register(cmap_divergente(), name="phareon_div", force=True)
    mpl.rcParams["image.cmap"] = "phareon_seq"
    return c


def _familia(papel):
    """Primeira família da cadeia do design instalada (sem depender do Qt)."""
    from matplotlib import font_manager
    disp = {f.name.lower() for f in font_manager.fontManager.ttflist}
    for f in tokens.font_stack(papel):
        if f.lower() in disp:
            return f
    return "DejaVu Sans"


def tema_atual():
    return _TEMA["nome"]
