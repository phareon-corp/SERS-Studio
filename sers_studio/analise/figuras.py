"""Figuras do Analisador (Matplotlib puro, sem Qt): usadas pela tela e pelo relatório.

Codificação dos grupos: cor e marcador pelo 1º fator (paleta categórica ``cat-1…5`` validada,
em ordem fixa); preenchimento/traço pelo 2º fator (cheio/contínuo = 1º nível, vazado/
tracejado = 2º). Pontos clicáveis levam ``artist.nomes`` (lista de espectros) para o pick.
"""
from __future__ import annotations

import numpy as np

from ..nucleo.parametros import Procedencia
from ..viz import estilo
from . import estatistica as ES

MARCADORES = ["o", "s", "D", "^", "v", "P", "X", "*"]
X_ROT = "deslocamento Raman (cm⁻¹)"


def cores_categoricas():
    c = estilo.paleta()
    return [c[f"cat-{i}"] for i in range(1, 6)]


def carimbo(fig, procedencia=Procedencia.MEDIDO, nota=""):
    """Selo de procedência no canto da figura (letra + nome, cor do token)."""
    p = Procedencia.de(procedencia)
    c = estilo.paleta()
    cor = c.get({"padrao_do_programa": "prov-padrao"}.get(p.value, f"prov-{p.value}"), c["ink-dim"])
    fig.text(0.995, 0.995, f"[{p.letra}] {p.rotulo}" + (f" · {nota}" if nota else ""), ha="right", va="top",
             fontsize=7, color=cor, family="monospace")


def estilo_grupos(meta: dict, nomes, fatores):
    """{chave_grupo: dict(cor, marcador, cheio, ls, rotulo)} em ordem fixa dos níveis."""
    f1 = fatores[0] if fatores else None
    f2 = fatores[1] if len(fatores) > 1 else None
    n1 = sorted({meta[n].get(f1) for n in nomes}, key=lambda v: (v is None, v)) if f1 else [None]
    n2 = sorted({meta[n].get(f2) for n in nomes}, key=lambda v: (v is None, v)) if f2 else [None]
    cores = cores_categoricas()
    out = {}
    for i, a in enumerate(n1):
        for j, b in enumerate(n2):
            rot = " · ".join(ES.rotulo_nivel(f, v) for f, v in ((f1, a), (f2, b)) if f is not None)
            cor = cores[i] if i < len(cores) else estilo.paleta()["ink-dim"]     # >5 níveis: neutro + marcador
            out[(a, b)] = {"cor": cor, "marcador": MARCADORES[i % len(MARCADORES)], "cheio": j == 0,
                           "ls": "-" if j == 0 else "--", "rotulo": rot or "todos"}
    return out


def chave(meta_n, fatores):
    return (meta_n.get(fatores[0]) if fatores else None, meta_n.get(fatores[1]) if len(fatores) > 1 else None)


def _fatores(res):
    est = res.receita.get("estatistica") or {}
    return est.get("fatores") or []


# ====================================================================== lote
def lote(fig, res, ramo, modo="sobreposto", ocultos=frozenset(), nomes=None, faixa=None):
    fig.clear()
    c = estilo.paleta()
    fat = _fatores(res)
    nomes = nomes or res.nomes
    est = estilo_grupos(res.meta, nomes, fat)
    ax = fig.add_subplot(111)
    visiveis = [n for n in nomes if chave(res.meta[n], fat) not in ocultos]
    if modo == "mapa":
        xs = None
        Y = []
        for n in visiveis:
            x, y, _ = res.ramo(n, ramo)
            if xs is None:
                lo, hi = (faixa or (x.min(), x.max()))
                xs = np.linspace(max(lo, x.min()), min(hi, x.max()), 800)
            Y.append(np.interp(xs, x, y))
        if Y:
            Y = np.array(Y)
            Yn = Y / (np.abs(Y).max(axis=1, keepdims=True) + 1e-12)
            im = ax.imshow(Yn, aspect="auto", origin="lower", extent=[xs[0], xs[-1], -0.5, len(Y) - 0.5],
                           cmap=estilo.cmap_intensidade(), interpolation="nearest")
            ax.set_yticks(range(len(visiveis)))
            ax.set_yticklabels([v.replace("TGZ-", "") for v in visiveis], fontsize=6)
            ax.grid(False)
            fig.colorbar(im, ax=ax, fraction=0.03, label="intensidade / máximo do espectro")
        ax.set_xlabel(X_ROT)
        ax.set_title(f"mapa de calor — ramo {ramo}", loc="left")
        carimbo(fig)
        return {}
    passo_cascata = 0.0
    if modo == "cascata":
        mx = [np.nanmax(res.ramo(n, ramo)[1]) for n in visiveis] or [1.0]
        passo_cascata = 0.6 * float(np.median(mx))
    linhas = {}
    for k, n in enumerate(visiveis):
        x, y, _ = res.ramo(n, ramo)
        if faixa:
            s = (x >= faixa[0]) & (x <= faixa[1])
            x, y = x[s], y[s]
        g = est[chave(res.meta[n], fat)]
        alvo = n in res.discrepantes
        (ln,) = ax.plot(x, y + k * passo_cascata, color=g["cor"], lw=0.9 if not alvo else 0.6, ls=g["ls"],
                        alpha=0.85 if not alvo else 0.4)
        ln.nomes = [n]
        ln.set_picker(4)
        linhas.setdefault(chave(res.meta[n], fat), []).append(ln)
        if modo == "cascata":
            ax.text(x[-1], y[-1] + k * passo_cascata, " " + n.replace("TGZ-", ""), fontsize=5.5, color=c["ink-dim"],
                    va="center")
    handles = []
    from matplotlib.lines import Line2D
    for kk, g in est.items():
        h = Line2D([], [], color=g["cor"], ls=g["ls"], lw=1.6, marker=g["marcador"], ms=5,
                   mfc=g["cor"] if g["cheio"] else "none", alpha=0.25 if kk in ocultos else 1.0,
                   label=g["rotulo"] + (" (oculto)" if kk in ocultos else ""))
        h.chave_grupo = kk
        handles.append(h)
    leg = ax.legend(handles=handles, fontsize=7, ncol=2 if len(handles) > 4 else 1, loc="upper right")
    for h_leg, h in zip(leg.get_lines(), handles):
        h_leg.set_picker(6)
        h_leg.chave_grupo = h.chave_grupo
    ax.set_xlabel(X_ROT)
    ax.set_ylabel("contagens" + (" (deslocadas)" if modo == "cascata" else ""))
    ax.set_title(f"lote — ramo {ramo} · {len(visiveis)} espectros (clique na legenda para ligar/desligar grupos)",
                 loc="left", fontsize=9)
    carimbo(fig)
    return linhas


# ====================================================================== QC
def qc(fig, res):
    fig.clear()
    c = estilo.paleta()
    q = res.qc
    cor_e = {"ok": c["qc-ok"], "aviso": c["qc-aviso"], "falha": c["qc-falha"]}
    ax = fig.add_subplot(221)
    for est_, mk in (("ok", "o"), ("aviso", "^"), ("falha", "X")):
        qq = [x for x in q if x.estado == est_]
        if qq:
            sc = ax.scatter([x.offset for x in qq], [x.ruido_escuro for x in qq], s=22, color=cor_e[est_], marker=mk,
                            label=f"{est_} ({len(qq)})", picker=5)
            sc.nomes = [x.nome for x in qq]
    ax.set_xlabel("offset do detector (contagens)")
    ax.set_ylabel("ruído de escuro (DP)")
    ax.legend(fontsize=7)
    L = res.qc_lote
    ax.set_title(f"offset {L['offset_mediana']:.1f}; ruído {L['ruido_escuro_mediana']:.2f}", loc="left", fontsize=9)
    ax = fig.add_subplot(222)
    idx = np.arange(len(q))
    sc = ax.scatter(idx, [x.laser_c for x in q], s=14, color=c["ink"], picker=5)
    sc.nomes = [x.nome for x in q]
    ax.axhline(0, color=c["ink-faint"], lw=0.6, ls=":")
    ax.set_xlabel("espectro (ordem do lote)")
    ax.set_ylabel("centro da linha do laser (cm⁻¹)")
    ax.set_title(f"laser {L['laser_c_mediana']:.2f} ± {L['laser_c_dp']:.2f} cm⁻¹; FWHM {L['laser_fwhm_mediana']:.1f}",
                 loc="left", fontsize=9)
    ax = fig.add_subplot(223)
    x, _ = res.bruto(res.nomes[0])
    ax.plot(x[1:], np.diff(x), color=c["field-neg"], lw=1.4)
    ax.set_xlabel(X_ROT)
    ax.set_ylabel("passo entre pixels (cm⁻¹)")
    ax.set_title(f"eixo {L['x_min']:.1f} a {L['x_max']:.1f}, {L['n_pontos']} pontos", loc="left", fontsize=9)
    ax = fig.add_subplot(224)
    o = np.argsort([x.snr for x in q])
    cols = [cor_e[q[i].estado] for i in o]
    bars = ax.barh(np.arange(len(q)), [q[i].snr for i in o], color=cols, height=0.7)
    if len(q) <= 24:
        ax.set_yticks(np.arange(len(q)))
        ax.set_yticklabels([q[i].nome.replace("TGZ-", "") for i in o], fontsize=6)
    else:
        ax.set_yticks([])
        ax.set_ylabel("espectros (ordenados pela SNR; nomes na tabela)")
    cfg = res.receita.get("qc") or {}
    ax.axvline(cfg.get("snr_min", 10), color=c["ink-faint"], lw=0.8, ls="--")
    ax.set_xlabel(f"SNR na banda {cfg.get('snr_banda', 750):g} cm⁻¹")
    ax.set_title("SNR por espectro (cor = semáforo)", loc="left", fontsize=9)
    fig.tight_layout()
    carimbo(fig)


# ====================================================================== pipeline
def passos(fig, passos_ctx, i_antes=0, i_depois=-1, linha_base=None, x_lb=None, faixa=None):
    """Antes (tinta), depois (laranja) e resíduo (antes − depois) de um espectro."""
    fig.clear()
    c = estilo.paleta()
    na, xa, ya = passos_ctx[i_antes]
    nd, xd, yd = passos_ctx[i_depois]
    g = fig.add_gridspec(2, 1, height_ratios=[2.2, 1], hspace=0.08)
    ax = fig.add_subplot(g[0])
    ax.plot(xa, ya, color=c["ink-dim"], lw=0.9, label=f"antes: {na}")
    ax.plot(xd, yd, color=c["accent"], lw=1.0, label=f"depois: {nd}")
    if linha_base is not None:
        xb = x_lb if x_lb is not None else xd
        ax.plot(xb, linha_base, color=c["field-neg"], lw=0.9, ls="--", label="linha de base removida")
    ax.legend(fontsize=7, loc="upper right")
    ax.set_ylabel("contagens")
    ax.tick_params(labelbottom=False)
    ax2 = fig.add_subplot(g[1], sharex=ax)
    r = np.interp(xd, xa, ya) - yd
    ax2.plot(xd, r, color=c["ink"], lw=0.8)
    ax2.axhline(0, color=c["ink-faint"], lw=0.5)
    ax2.set_ylabel("removido")
    ax2.set_xlabel(X_ROT)
    if faixa:
        ax.set_xlim(*faixa)
    carimbo(fig)


# ====================================================================== descritores
def descritor(fig, res, nome, log=None):
    fig.clear()
    c = estilo.paleta()
    fat = _fatores(res)
    est = res.receita.get("estatistica") or {}
    from .analisador import _casa
    nomes = [n for n in res.nomes if _casa(res.meta[n], est.get("filtro"))]
    eg = estilo_grupos(res.meta, nomes, fat)
    ax = fig.add_subplot(111)
    rng = np.random.default_rng(1)
    chaves = list(eg)
    for i, k in enumerate(chaves):
        g = eg[k]
        ns = [n for n in nomes if chave(res.meta[n], fat) == k]
        ok = [n for n in ns if n not in res.discrepantes and n not in res.excluidos]
        ruins = [n for n in ns if n in res.discrepantes]
        v = np.array([res.descritores[n][nome] for n in ok])
        xs = i + rng.uniform(-0.12, 0.12, len(v))
        sc = ax.scatter(xs, v, s=34, color=g["cor"], marker=g["marcador"],
                        facecolors=g["cor"] if g["cheio"] else "none", edgecolors=g["cor"], linewidths=1.2,
                        picker=6, zorder=3)
        sc.nomes = ok
        if len(v):
            ax.hlines(np.median(v) if any(d.nome == nome and d.central == "mediana" for d in res.descritores_usados())
                      else v.mean(), i - 0.25, i + 0.25, colors=c["ink"], lw=1.4, zorder=4)
        if ruins:
            vr = [res.descritores[n][nome] for n in ruins]
            sc2 = ax.scatter([i] * len(vr), vr, s=40, marker="x", color=c["ink-faint"], picker=6, zorder=3)
            sc2.nomes = ruins
    ax.set_xticks(range(len(chaves)))
    ax.set_xticklabels([eg[k]["rotulo"] for k in chaves], rotation=30, ha="right", fontsize=7)
    d = next((d for d in res.descritores_usados() if d.nome == nome), None)
    ax.set_ylabel((d.rotulo or nome) + (f" ({d.unidade})" if d and d.unidade else "") if d else nome)
    vals = [res.descritores[n][nome] for n in nomes]
    if log or (log is None and np.all(np.array(vals) > 0) and max(vals) / max(min(vals), 1e-12) > 30):
        ax.set_yscale("log")
    ax.set_title(f"{nome}: pontos por réplica, traço = valor central do grupo, × = discrepante · clique para "
                 "abrir o espectro", loc="left", fontsize=8.5)
    carimbo(fig)


def mapa_parametros(fig, res):
    fig.clear()
    est = res.receita.get("estatistica") or {}
    ks = est.get("descritores") or [d.nome for d in res.descritores_usados()]
    linhas = res.linhas_estatistica()
    if not linhas:
        return
    X = np.array([[l[k] for k in ks] for l in linhas], float)
    Z = (X - np.nanmean(X, 0)) / (np.nanstd(X, 0, ddof=1) + 1e-12)
    ax = fig.add_subplot(111)
    im = ax.imshow(Z, aspect="auto", cmap=estilo.cmap_divergente(), vmin=-3, vmax=3, interpolation="nearest")
    ax.set_xticks(range(len(ks)))
    ax.set_xticklabels(ks, rotation=30, ha="right", fontsize=7)
    ax.set_yticks(range(len(linhas)))
    ax.set_yticklabels([l["nome"].replace("TGZ-", "") for l in linhas], fontsize=6)
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.04, label="escore z (desvios da média do lote)")
    ax.set_title("descritores normalizados (z) por espectro", loc="left", fontsize=9)
    carimbo(fig)


def pca(fig, res):
    fig.clear()
    c = estilo.paleta()
    p = res.pca
    ax = fig.add_subplot(121)
    if not p:
        ax.text(0.5, 0.5, "PCA indisponível (menos de 3 espectros ou 2 descritores)", ha="center",
                transform=ax.transAxes)
        return
    fat = _fatores(res)
    eg = estilo_grupos(res.meta, p["nomes"], fat)
    for k, g in eg.items():
        idx = [i for i, n in enumerate(p["nomes"]) if chave(res.meta[n], fat) == k and p["validos"][i]]
        if not idx:
            continue
        sc = ax.scatter(p["escores"][idx, 0], p["escores"][idx, 1], s=38, color=g["cor"], marker=g["marcador"],
                        facecolors=g["cor"] if g["cheio"] else "none", edgecolors=g["cor"], linewidths=1.2,
                        label=g["rotulo"], picker=6)
        sc.nomes = [p["nomes"][i] for i in idx]
    ax.axhline(0, color=c["ink-faint"], lw=0.5)
    ax.axvline(0, color=c["ink-faint"], lw=0.5)
    ax.set_xlabel(f"CP1 ({100 * p['variancia'][0]:.0f}% da variância)")
    ax.set_ylabel(f"CP2 ({100 * p['variancia'][1]:.0f}%)")
    ax.legend(fontsize=6.5, ncol=2)
    ax.set_title("PCA dos descritores (z) · clique num ponto", loc="left", fontsize=9)
    ax2 = fig.add_subplot(122)
    yy = np.arange(len(p["descritores"]))
    ax2.barh(yy - 0.18, p["cargas"][:, 0], height=0.34, color=c["ink"], label="CP1")
    ax2.barh(yy + 0.18, p["cargas"][:, 1], height=0.34, color=c["field-neg"], label="CP2")
    ax2.set_yticks(yy)
    ax2.set_yticklabels(p["descritores"], fontsize=7)
    ax2.axvline(0, color=c["ink-faint"], lw=0.5)
    ax2.legend(fontsize=7)
    ax2.set_title("cargas", loc="left", fontsize=9)
    fig.tight_layout()
    carimbo(fig)


# ====================================================================== ajuste
def ajuste(fig, r, titulo=""):
    fig.clear()
    c = estilo.paleta()
    if isinstance(r, Exception) or r is None:
        ax = fig.add_subplot(111)
        ax.axis("off")
        ax.text(0.02, 0.5, f"sem ajuste: {r}", color=c["accent"])
        return
    g = fig.add_gridspec(2, 1, height_ratios=[2.6, 1], hspace=0.06)
    ax = fig.add_subplot(g[0])
    ax.plot(r.x, r.y, ".", ms=3, color=c["ink-dim"], label="medido")
    ax.plot(r.x, r.ajuste, color=c["accent"], lw=1.3, label=f"soma (R² = {r.r2:.4f})")
    cores = cores_categoricas()
    for i, (b, yi) in enumerate(zip(r.modelo.bandas, r.componentes)):
        ax.plot(r.x, r.base + yi, lw=0.8, ls="--", color=cores[i % len(cores)],
                label=f"{b.nome}: {r.valores[f'c{i}']:.1f}")
    ax.plot(r.x, r.base, lw=0.7, color=c["ink-faint"], label="fundo")
    ax.legend(fontsize=6, ncol=2, loc="upper left")
    ax.set_ylabel("contagens")
    ax.tick_params(labelbottom=False)
    ax.set_title(titulo + f"  ·  AIC {r.aic:.1f}  BIC {r.bic:.1f}", loc="left", fontsize=9)
    ax2 = fig.add_subplot(g[1], sharex=ax)
    ax2.plot(r.x, r.y - r.ajuste, color=c["ink"], lw=0.8)
    ax2.axhline(0, color=c["ink-faint"], lw=0.5)
    ax2.set_ylabel("resíduo")
    ax2.set_xlabel(X_ROT)
    carimbo(fig, Procedencia.AJUSTADO)


def correlacao(fig, r):
    fig.clear()
    ax = fig.add_subplot(111)
    if isinstance(r, Exception) or r is None:
        return
    im = ax.imshow(r.correlacao, cmap=estilo.cmap_divergente(), vmin=-1, vmax=1)
    ax.set_xticks(range(len(r.nomes_livres)))
    ax.set_xticklabels(r.nomes_livres, rotation=90, fontsize=6)
    ax.set_yticks(range(len(r.nomes_livres)))
    ax.set_yticklabels(r.nomes_livres, fontsize=6)
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.04, label="ρ")
    ax.set_title("correlação entre parâmetros (|ρ| > 0,95 = não identificável)", loc="left", fontsize=9)
    carimbo(fig, Procedencia.AJUSTADO)


# ====================================================================== detecção
def deteccao(fig, res, nome_det):
    fig.clear()
    c = estilo.paleta()
    L = res.deteccao.get(nome_det) or {}
    if not L:
        return
    fat = _fatores(res)
    eg = estilo_grupos(res.meta, list(L), fat)
    chaves = list(eg)
    for j, (campo, rot, lg) in enumerate((("amplitude", "amplitude do filtro casado (contagens)", True),
                                          ("razao_pct", "Raman / fluorescência (%)", False))):
        ax = fig.add_subplot(1, 2, j + 1)
        for i, k in enumerate(chaves):
            g = eg[k]
            ns = [n for n in L if chave(res.meta[n], fat) == k]
            if not ns:
                continue
            v = [L[n][campo] for n in ns]
            if lg:
                v = [max(a, 0.3) for a in v]
            mk = ["x" if L[n]["excluido"] else g["marcador"] for n in ns]
            for n, vv, m in zip(ns, v, mk):
                if m == "x":
                    sc = ax.scatter([i], [vv], s=34, marker="x", color=g["cor"], picker=6)
                else:
                    sc = ax.scatter([i], [vv], s=34, marker=m, facecolors=g["cor"] if g["cheio"] else "none",
                                    edgecolors=g["cor"], linewidths=1.2, picker=6)
                sc.nomes = [n]
        ax.set_xticks(range(len(chaves)))
        ax.set_xticklabels([eg[k]["rotulo"] for k in chaves], rotation=30, ha="right", fontsize=7)
        if lg:
            ax.set_yscale("log")
        ax.set_ylabel(rot)
        G = res.ganhos.get(nome_det)
        if G and j == 1:
            ax.axhline(G["razao_ref"], color=c["ink-faint"], ls=":", lw=0.8)
        ax.set_title(("amplitude (× = excluído)" if j == 0 else "razão R/F (linha = referência)"), loc="left",
                     fontsize=9)
    fig.tight_layout()
    carimbo(fig)


def espectro_deteccao(fig, res, nome_det, nome):
    """Resíduo sem linha de base e molde escalado pela amplitude."""
    from .deteccao import MoldeFiltro
    fig.clear()
    c = estilo.paleta()
    spec = next(d for d in res.receita["deteccao"] if d["nome"] == nome_det)
    x, y, ctx = res.ramo(nome, spec["ramo"])
    g0, g1, _ = spec.get("grade", (900, 2000, 0.5))
    s = (x > g0 - 50) & (x < g1 + 50)
    ax = fig.add_subplot(111)
    ax.plot(x[s], y[s], ".-", ms=2.5, lw=0.7, color=c["ink-dim"], label=f"{nome} sem linha de base")
    m = MoldeFiltro.de_molde(spec["molde"])
    xx = np.linspace(g0, g1, 1500)
    L = res.deteccao[nome_det][nome]
    ax.plot(xx, m.avaliar(xx) * L["amplitude"], color=c["accent"], lw=1.1,
            label=f"molde × {L['amplitude']:.1f} (z = {L['z']:.2f}, p = {L['p']:.3f})")
    for p in m.posicoes:
        ax.axvline(p, color=c["ink-faint"], lw=0.5, ls=":")
    ax.set_xlabel(X_ROT)
    ax.set_ylabel("contagens")
    ax.legend(fontsize=7)
    carimbo(fig)


def serie(fig, S):
    fig.clear()
    if not S or not S["resumo"]:
        ax = fig.add_subplot(111)
        ax.axis("off")
        ax.text(0.02, 0.5, "sem série diluída (nenhum nome com concentração)")
        return
    cores = cores_categoricas()
    grupos = sorted({r["grupo"] for r in S["resumo"]}, key=str)
    ax1, ax2 = fig.add_subplot(121), fig.add_subplot(122)
    for i, g in enumerate(grupos):
        rs = sorted([r for r in S["resumo"] if r["grupo"] == g], key=lambda r: r["conc_M"])
        cc = [r["conc_M"] for r in rs]
        cor = cores[i % len(cores)]
        k = S["inclinacao"].get(g)
        ax1.loglog(cc, [max(r["amp_mediana"], 0.1) for r in rs], marker=MARCADORES[i % 8], color=cor,
                   label=f"{g}" + (f" (incl. {k:.2f})" if k is not None else ""))
        ax2.semilogx(cc, [r["frac_deteccao"] for r in rs], marker=MARCADORES[i % 8], color=cor, label=g)
    ax1.set_xlabel("concentração (M)")
    ax1.set_ylabel("amplitude (mediana)")
    ax1.legend(fontsize=7)
    ax1.set_title("resposta (inclinação 1 = linear)", loc="left", fontsize=9)
    ax2.axhline(0.5, color=estilo.paleta()["ink-faint"], ls="--", lw=0.8)
    ax2.set_xlabel("concentração (M)")
    ax2.set_ylabel("fração detectada (p ≤ limiar)")
    ax2.set_title("LOD = menor C com ≥ 50 % detectados", loc="left", fontsize=9)
    fig.tight_layout()
    carimbo(fig)
