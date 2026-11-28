"""Visualizadores 2-D e 3-D (matplotlib, tema Phareon). Todas as funções desenham numa Figure
recebida — servem tanto à interface (FigureCanvasQTAgg) quanto à exportação e aos vídeos."""
from __future__ import annotations

import numpy as np
from matplotlib.colors import LogNorm, Normalize
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from . import estilo


def _eixo(fig, pos=111, **kw):
    return fig.add_subplot(pos, **kw)


# --------------------------------------------------------------- resultados genéricos
def resultado(fig, res, max_paineis=4):
    """Painel automático para um Resultado de dispositivo: curvas e distribuições."""
    fig.clear()
    c = estilo.paleta()
    itens = list(res.curvas.items())[:max_paineis]
    dist = list(res.distribuicoes.items())[:max(0, max_paineis - len(itens))]
    n = max(len(itens) + len(dist), 1)
    cols = 2 if n > 1 else 1
    rows = int(np.ceil(n / cols))
    k = 1
    for nome, (x, y, lx, ly) in itens:
        ax = fig.add_subplot(rows, cols, k)
        ax.plot(x, y, color=c["accent"] if k == 1 else c["ink"])
        ax.set_xlabel(lx)
        ax.set_ylabel(ly)
        ax.set_title(nome)
        y = np.asarray(y)
        if np.all(y > 0) and y.max() / max(y.min(), 1e-300) > 300:
            ax.set_yscale("log")
        k += 1
    for nome, (amostras, pesos) in dist:
        ax = fig.add_subplot(rows, cols, k)
        a = np.asarray(amostras, float)
        a = a[np.isfinite(a)]
        log = a.min() > 0 and a.max() / max(a.min(), 1e-300) > 100
        bins = np.geomspace(a.min(), a.max(), 40) if log else 40
        ax.hist(a, bins=bins, weights=pesos, color=c["ink-dim"], alpha=0.85)
        if log:
            ax.set_xscale("log")
        ax.set_title(nome)
        k += 1
    if not itens and not dist:
        ax = fig.add_subplot(111)
        ax.axis("off")
        ax.text(0.02, 0.98, res.resumo(), va="top", family="monospace", fontsize=8.5)
    fig.tight_layout()


# --------------------------------------------------------------- espectros
def espectro_extincao(fig, lams, curvas: dict, laser_nm=None, stokes_nm=None):
    fig.clear()
    ax = _eixo(fig)
    c = estilo.paleta()
    for i, (nome, y) in enumerate(curvas.items()):
        ax.plot(lams, y, label=nome, color=estilo.cores_series()[i % 6])
    for l, rot in ((laser_nm, "laser"), (stokes_nm, "Stokes")):
        if l:
            ax.axvline(l, color=c["ink-faint"], ls="--", lw=0.9)
            ax.text(l, ax.get_ylim()[1], f" {rot} {l:.0f} nm", color=c["ink-faint"], va="top", fontsize=8)
    ax.set_xlabel("comprimento de onda (nm)")
    ax.set_ylabel("eficiência")
    ax.legend()
    fig.tight_layout()
    return ax


def espectro_raman(fig, x, y, partes=None, medido=None, titulo=""):
    fig.clear()
    ax = _eixo(fig)
    c = estilo.paleta()
    if medido is not None:
        ax.plot(medido[0], medido[1], color=c["ink"], lw=0.8, marker=".", ms=2.5, label="medido")
    ax.plot(x, y, color=c["accent"], lw=1.0, label="simulado")
    if partes:
        for i, (n, p) in enumerate(partes.items()):
            ax.plot(x, p, lw=0.8, ls="--", color=estilo.cores_series()[(i + 2) % 6], label=n)
    ax.set_xlabel("deslocamento Raman (cm⁻¹)")
    ax.set_ylabel("contagens")
    ax.set_title(titulo)
    ax.legend(ncol=2)
    fig.tight_layout()
    return ax


# --------------------------------------------------------------- mapas de campo
def mapa_campo(fig, u, v, I, titulo="|E/E₀|²", log=True, contornos=None, rotulos=("x (nm)", "z (nm)"),
               vmin=None, vmax=None, cbar_rotulo="|E/E₀|²", mascara=None):
    """mascara: True onde NÃO desenhar (interior do metal)."""
    fig.clear()
    ax = _eixo(fig)
    ax.set_facecolor(estilo.paleta()["bg-3"])
    I = np.array(I, float)
    if mascara is not None:
        I[np.asarray(mascara, bool)] = np.nan
    norm = LogNorm(vmin=vmin or max(np.nanpercentile(I, 1), 1e-3), vmax=vmax or np.nanmax(I)) if log else Normalize(vmin, vmax)
    im = ax.pcolormesh(u, v, I, shading="auto", cmap="phareon_seq", norm=norm, rasterized=True)
    if contornos is not None:
        ax.contour(u, v, contornos, levels=[0.5], colors=[estilo.paleta()["ink"]], linewidths=0.7)
    ax.set_aspect("equal")
    ax.set_anchor("C")
    ax.set_xlabel(rotulos[0])
    ax.set_ylabel(rotulos[1])
    ax.set_title(titulo)
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label(cbar_rotulo)
    fig.tight_layout()
    return ax, im


def mapa_fasor(fig, u, v, campo_complexo, fase, titulo="Re[E e^{−iωt}]", vmax=None, contornos=None):
    """Campo instantâneo (para animações harmônicas): Re[E e^{−iφ}] com escala divergente."""
    fig.clear()
    ax = _eixo(fig)
    F = np.real(campo_complexo * np.exp(-1j * fase))
    vm = vmax or np.nanmax(np.abs(campo_complexo))
    im = ax.pcolormesh(u, v, F, shading="auto", cmap="phareon_div", vmin=-vm, vmax=vm, rasterized=True)
    if contornos is not None:
        ax.contour(u, v, contornos, levels=[0.5], colors=[estilo.paleta()["ink"]], linewidths=0.7)
    ax.set_aspect("equal")
    ax.set_title(titulo)
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    fig.tight_layout()
    return ax


# --------------------------------------------------------------- 3-D
def _esfera_malha(c, r, n=14):
    u = np.linspace(0, 2 * np.pi, n)
    v = np.linspace(0, np.pi, n // 2 + 1)
    x = c[0] + r * np.outer(np.cos(u), np.sin(v))
    y = c[1] + r * np.outer(np.sin(u), np.sin(v))
    z = c[2] + r * np.outer(np.ones_like(u), np.cos(v))
    return x, y, z


def celula_3d(fig, cel, max_objetos=400, mostrar_camadas=True, elev=22, azim=-60, titulo=None):
    """Célula unitária em 3-D: objetos (esferas com casca externa translúcida, demais por voxel
    de superfície) e camadas planas como placas translúcidas."""
    fig.clear()
    ax = fig.add_subplot(111, projection="3d")
    c = estilo.paleta()
    ax.set_facecolor(c["bg"])
    for p in (ax.xaxis, ax.yaxis, ax.zaxis):
        p.set_pane_color(estilo._rgba(c["bg-2"]))
    from ..geometria.celula import EsferaP
    objs = cel.objetos[:max_objetos]
    for o in objs:
        if isinstance(o, EsferaP):
            x, y, z = _esfera_malha(o.centro, o.raio)
            zc = getattr(o, "z_corte", None)
            if zc is not None:
                z = np.minimum(z, zc)
            ax.plot_surface(x, y, z, color=estilo.cor_material(o.material), linewidth=0, shade=True, alpha=1.0)
            if o.cascas:
                x, y, z = _esfera_malha(o.centro, o.raio_externo)
                ax.plot_surface(x, y, z, color=estilo.cor_material(o.cascas[-1][1]), linewidth=0, alpha=0.18)
        else:
            mn, mx = o.caixa()
            passo = max(np.min(np.array(mx) - np.array(mn)) / 18, 0.5)
            g = [np.arange(mn[i], mx[i] + passo, passo) for i in range(3)]
            X, Y, Z = np.meshgrid(*g, indexing="ij")
            M = o.contem(X, Y, Z)
            ax.voxels(X[:-1, :-1, :-1] * 0 + M[:-1, :-1, :-1], facecolors=estilo.cor_material(o.material),
                      edgecolor="none") if False else None
            pts = np.argwhere(M)
            P = np.stack([X[M], Y[M], Z[M]], -1)
            ax.scatter(P[:, 0], P[:, 1], P[:, 2], s=4, color=estilo.cor_material(o.material), depthshade=True)
    L = np.array(cel.tamanho, float)
    zs = [o.caixa()[0][2] for o in objs] + [o.caixa()[1][2] for o in objs]
    zmin, zmax = (min(zs), max(zs)) if zs else (0, L[2])
    if mostrar_camadas:
        for cam in cel.camadas:
            z0 = max(cam.z_min, zmin - 20)
            z1 = min(cam.z_max, zmax + 10)
            if z1 <= z0:
                continue
            xs = [0, L[0], L[0], 0]
            ys = [0, 0, L[1], L[1]]
            for zz in (z1,):
                verts = [list(zip(xs, ys, [zz] * 4))]
                pc = Poly3DCollection(verts, alpha=0.12, facecolor=estilo.cor_material(cam.material),
                                      edgecolor=estilo._rgba(c["line-strong"]))
                ax.add_collection3d(pc)
    ax.set_xlim(0 if cel.periodico[0] else -L[0] / 2, L[0] if cel.periodico[0] else L[0] / 2)
    ax.set_ylim(0 if cel.periodico[1] else -L[1] / 2, L[1] if cel.periodico[1] else L[1] / 2)
    ax.set_zlim(zmin - 20, zmax + 20)
    try:
        ax.set_box_aspect((1, 1, max((zmax - zmin + 40) / max(L[0], 1), 0.15)))
    except Exception:
        pass
    ax.set_xlabel("x (nm)")
    ax.set_ylabel("y (nm)")
    ax.set_zlabel("z (nm)")
    ax.view_init(elev, azim)
    ax.set_title(titulo or cel.descricao, fontsize=9)
    return ax


def esfera_ef_3d(fig, pontos, ef, raio, elev=20, azim=-60, titulo="EF na superfície"):
    """Superfície de uma esfera colorida pelo EF local (log)."""
    fig.clear()
    ax = fig.add_subplot(111, projection="3d")
    c = estilo.paleta()
    ax.set_facecolor(c["bg"])
    ax.scatter(pontos[:, 0], pontos[:, 1], pontos[:, 2], c=np.log10(np.maximum(ef, 1e-3)), cmap="phareon_seq",
               s=14, depthshade=False)
    import matplotlib as mpl
    sm = mpl.cm.ScalarMappable(norm=Normalize(np.log10(max(ef.min(), 1e-3)), np.log10(ef.max())), cmap="phareon_seq")
    fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.08, label="log₁₀ EF")
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev, azim)
    ax.set_title(titulo)
    for p in (ax.xaxis, ax.yaxis, ax.zaxis):
        p.set_pane_color(estilo._rgba(c["bg-2"]))
    return ax


def corte_celula(fig, cel, y0=None, n=300, titulo="corte xz da célula"):
    """Mapa de materiais no plano y = y0 (o que o FDFD 2-D enxerga)."""
    fig.clear()
    ax = _eixo(fig)
    L = np.array(cel.tamanho)
    y0 = L[1] / 2 if y0 is None else y0
    zs = [o.caixa()[0][2] for o in cel.objetos] + [o.caixa()[1][2] for o in cel.objetos] or [0, L[2]]
    zmin, zmax = min(zs) - 30, max(zs) + 30
    x = np.linspace(0, L[0], n) if cel.periodico[0] else np.linspace(-L[0] / 2, L[0] / 2, n)
    z = np.linspace(zmin, zmax, n)
    X, Z = np.meshgrid(x, z)
    mats = cel.material_em(X, np.full_like(X, y0), Z)
    nomes = sorted(set(mats.ravel()))
    idx = np.vectorize(lambda m: nomes.index(m))(mats)
    from matplotlib.colors import ListedColormap
    cm = ListedColormap([estilo.cor_material(m) if m != cel.meio else estilo.paleta()["bg-2"] for m in nomes])
    ax.pcolormesh(x, z, idx, cmap=cm, vmin=-0.5, vmax=len(nomes) - 0.5, shading="auto", rasterized=True)
    for i, m in enumerate(nomes):
        ax.plot([], [], "s", color=cm(i), label=m)
    ax.legend(loc="upper right", fontsize=7)
    ax.set_aspect("equal")
    ax.set_xlabel("x (nm)")
    ax.set_ylabel("z (nm)")
    ax.set_title(titulo)
    ax.grid(False)
    fig.tight_layout()
    return ax


# --------------------------------------------------------------- calibração / estatística
def posterior(fig, post, chaves=("EF_1a_camada", "phi", "phi_EF")):
    fig.clear()
    c = estilo.paleta()
    rot = {"EF_1a_camada": "EF da 1ª camada sobre metal", "phi": "fração de metal acessível φ",
           "phi_EF": "φ · EF (o que os dados fixam)", "M": "multiplicador de hot spot", "n_camadas": "camadas"}
    for i, k in enumerate(chaves, 1):
        ax = fig.add_subplot(1, len(chaves), i)
        x = post.amostras[k]
        bins = np.geomspace(x.min(), x.max(), 40)
        ax.hist(x, bins=bins, weights=post.pesos, color=c["accent"] if k == "phi_EF" else c["ink-dim"])
        ax.hist(x, bins=bins, color=c["ink-faint"], histtype="step", density=False,
                weights=np.full(len(x), 1 / len(x)), lw=0.8)
        ax.set_xscale("log")
        q = post.quantis(k)
        ax.set_title(f"{rot.get(k, k)}\nmediana {q[1]:.3g} [{q[0]:.2g}–{q[2]:.2g}]", fontsize=8.5)
        ax.set_yticks([])
    fig.tight_layout()


def previsao_diluicao(fig, prev, observado=None):
    fig.clear()
    ax = _eixo(fig)
    c = estilo.paleta()
    x = prev["conc_M"]
    ax.fill_between(x, prev["G_q05"], prev["G_q95"], color=estilo._rgba(c["accent-soft"]), lw=0)
    ax.plot(x, prev["G_med"], color=c["accent"], marker="o", ms=3, label="previsto (mediana, 90%)")
    if observado:
        ax.errorbar([observado[0]], [observado[1]], yerr=[[observado[1] - observado[2]], [observado[3] - observado[1]]],
                    color=c["ink"], marker="s", ms=5, ls="none", label="medido (lote concentrado)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.invert_xaxis()
    ax.set_xlabel("concentração da gota (M)")
    ax.set_ylabel("ganho na razão Raman/fluorescência")
    ax.set_title("O que a série diluída deve mostrar")
    ax.legend()
    fig.tight_layout()


def sobol_barras(fig, res):
    fig.clear()
    ax = _eixo(fig)
    c = estilo.paleta()
    nomes = list(res["S1"])
    o = np.argsort([res["ST"][n] for n in nomes])
    y = np.arange(len(nomes))
    ax.barh(y - 0.18, [res["ST"][nomes[i]] for i in o], 0.36, color=c["accent"], label="total (S_T)")
    ax.barh(y + 0.18, [res["S1"][nomes[i]] for i in o], 0.36, color=c["ink-dim"], label="1ª ordem (S₁)")
    ax.set_yticks(y)
    ax.set_yticklabels([nomes[i] for i in o])
    ax.set_xlabel("fração da variância do resultado")
    ax.set_title("O que medir primeiro: sensibilidade de Sobol")
    ax.legend()
    fig.tight_layout()


def mapa_uniformidade(fig, mapa, L_nm, rsd):
    fig.clear()
    ax = _eixo(fig)
    im = ax.imshow(mapa / mapa.mean(), origin="lower", extent=[0, L_nm / 1e3, 0, L_nm / 1e3], cmap="phareon_seq")
    ax.set_title(f"mapa SERS simulado — RSD {100 * rsd:.1f}%")
    ax.set_xlabel("x (µm)")
    ax.set_ylabel("y (µm)")
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="I / ⟨I⟩", fraction=0.046)
    fig.tight_layout()
