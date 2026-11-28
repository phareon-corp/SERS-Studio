"""Cálculos despachados pela interface. Cada função roda fora do laço do Qt e devolve:
    {"espectro": fn(fig), "campo": fn(fig), "superficie": fn(fig), "valores": {...},
     "avisos": [...], "ressalvas": [...], "video": fn(caminho, tema, progresso)}
"""
from __future__ import annotations

import numpy as np

from ..fisica import dda, fdfd2d, fdtd2d, mie, multiesfera, tmm
from ..fisica import materiais as M
from ..fisica.constantes import deslocamento_para_nm
from ..viz import graficos as Gr
from ..viz import video as V


def _esfera(raio, material, casca_nm, casca_mat, meio, kreibig):
    mat = M.com_tamanho(material, raio) if kreibig and M.obter(material).categoria == "metal" else material
    camadas = [mie.Camada(raio, mat)]
    if casca_nm > 0:
        camadas.append(mie.Camada(raio + casca_nm, casca_mat))
    return mie.Esfera(camadas, meio)


def rodar_mie(raio, material, casca_nm, casca_mat, meio, kreibig, lam, shift, lmin, lmax, progresso=None):
    e = _esfera(raio, material, casca_nm, casca_mat, meio, kreibig)
    lams = np.linspace(lmin, lmax, 220)
    esp = mie.espectro(e, lams)
    lamR = float(deslocamento_para_nm(lam, shift))
    sup = mie.intensificacao_superficie(e, lam, lamR, 1.0, 40, 80)
    s = mie.resolver(e, lam, extra_campo=10)
    R = e.raio
    ext = 2.4 * R
    u = np.linspace(-ext, ext, 181)
    U, W = np.meshgrid(u, u)
    P = np.stack([U, 0 * U, W], -1).reshape(-1, 3)
    E = s.campo(P).reshape(181, 181, 3)
    I = np.sum(abs(E) ** 2, -1)
    dentro = (U ** 2 + W ** 2) <= raio ** 2
    pico = lams[np.argmax(esp["Qext"])]
    val = {"pico de extinção (nm)": float(pico), "Q_ext em λ": float(s.eficiencias()["Qext"]),
           "Q_abs em λ": float(s.eficiencias()["Qabs"]), "⟨EF⟩ a 1 nm": sup["EF_medio"], "EF máx a 1 nm": sup["EF_max"],
           "λ Stokes (nm)": lamR, "n_max usado": s.nmax}
    av = []
    if not M.obter(material).categoria == "metal":
        pass
    elif abs(pico - lam) > 100:
        av.append(f"LSPR ({pico:.0f} nm) longe do laser ({lam:.0f} nm): esfera isolada intensifica pouco nesse λ.")
    contorno = (U ** 2 + W ** 2 <= R ** 2).astype(float)
    return {
        "espectro": lambda fig: Gr.espectro_extincao(fig, lams, {"Q_ext": esp["Qext"], "Q_sca": esp["Qsca"],
                                                                 "Q_abs": esp["Qabs"]}, lam, lamR),
        "campo": lambda fig: Gr.mapa_campo(fig, u, u, I, f"|E/E₀|² em {lam:.0f} nm (plano xz; E ∥ x, k ∥ z)",
                                           contornos=contorno, mascara=dentro),
        "superficie": lambda fig: Gr.esfera_ef_3d(fig, sup["pontos"], sup["EF"], sup["raio_nm"],
                                                  titulo=f"EF a 1 nm — ⟨EF⟩ = {sup['EF_medio']:.3g}"),
        "valores": val, "avisos": av,
        "ressalvas": ["Esfera isolada em meio homogêneo; substrato e vizinhas não incluídos."],
        "video": lambda caminho, tema=None, progresso=None: V.animacao_harmonica(
            caminho, u, u, np.where(dentro, np.nan, E[..., 0]), contorno, 48, f"Eₓ, {lam:.0f} nm", tema=tema,
            progresso=progresso),
    }


def rodar_dimero(raio, material, gap, meio, lam, shift, pol, progresso=None):
    mat = M.com_tamanho(material, raio)
    e = mie.Esfera.simples(raio, mat, meio)
    c = multiesfera.Cadeia.dimero(e, gap)
    pv = (0, 0, 1) if pol.startswith("ao") else (0, 1, 0)
    lamR = float(deslocamento_para_nm(lam, shift))
    sL = multiesfera.resolver(c, lam, kdir=(1, 0, 0), pol=pv)
    sR = multiesfera.resolver(c, lamR, kdir=(1, 0, 0), pol=pv)
    sup = multiesfera.ef_superficie_dimero(sL, sR, 1.0, 48, 40)
    efg = multiesfera.ef_gap(sL, sR)
    # espectro rápido
    lams = np.linspace(400, 1000, 31)
    cext = []
    for i, l in enumerate(lams):
        cext.append(multiesfera.resolver(c, l, kdir=(1, 0, 0), pol=pv, nmax=min(max(sL.nmax // 2, 12), 30), mmax=4).secoes()["Cext"])
        if progresso:
            progresso(i + 1, len(lams) + 1)
    cext = np.array(cext)
    d = raio + gap / 2
    ext = 2.2 * raio
    u = np.linspace(-ext, ext, 161)
    w = np.linspace(-(d + raio) * 1.3, (d + raio) * 1.3, 201)
    U, W = np.meshgrid(u, w)
    dentro = ((U ** 2 + (W + d) ** 2) < raio ** 2) | ((U ** 2 + (W - d) ** 2) < raio ** 2)
    P = np.stack([U, 0 * U, W], -1).reshape(-1, 3)
    E = np.full((len(P), 3), np.nan, complex)
    E[~dentro.ravel()] = sL.campo(P[~dentro.ravel()])
    E = E.reshape(U.shape + (3,))
    I = np.sum(abs(E) ** 2, -1)
    comp = 2 if pv == (0, 0, 1) else 1
    val = {"EF no centro do gap": efg, "⟨EF⟩ na superfície (1 nm)": sup["EF_medio"], "EF máx (1 nm)": sup["EF_max"],
           "n_max": sL.nmax, "C_ext em λ (nm²)": sL.secoes()["Cext"], "pico de C_ext (nm)": float(lams[np.argmax(cext)])}
    return {
        "espectro": lambda fig: Gr.espectro_extincao(fig, lams, {"C_ext (nm²)": cext}, lam, lamR),
        "campo": lambda fig: Gr.mapa_campo(fig, u, w, I, f"|E/E₀|² dímero, gap {gap:g} nm, {lam:.0f} nm", mascara=dentro),
        "superficie": lambda fig: _hist_ef(fig, sup["EF"], sup["pesos"]),
        "valores": val,
        "ressalvas": ["Solução exata (T-matriz por superposição) para esferas no eixo; convergência em n_max conferida "
                      "nos testes (variação < 1% de 50 para 70)."],
        "video": lambda caminho, tema=None, progresso=None: V.animacao_harmonica(
            caminho, u, w, E[..., comp], dentro.astype(float), 48, "E ao longo do eixo", tema=tema, progresso=progresso),
    }


def _hist_ef(fig, ef, w):
    fig.clear()
    ax = fig.add_subplot(111)
    bins = np.geomspace(max(ef.min(), 1e-2), ef.max(), 50)
    ax.hist(ef, bins=bins, weights=w)
    ax.set_xscale("log")
    ax.set_xlabel("EF local (1 nm da superfície)")
    ax.set_ylabel("fração da área")
    s = np.sort(ef)[::-1]
    o = np.argsort(ef)[::-1]
    cs = np.cumsum(ef[o] * w[o]) / np.sum(ef * w)
    a = np.cumsum(w[o])
    i = np.searchsorted(cs, 0.8)
    ax.set_title(f"distribuição do EF — 80% do sinal vem de {100 * a[min(i, len(a) - 1)]:.2g}% da área")
    fig.tight_layout()


def rodar_dda(celula, d, meio, lam, substrato, richardson, progresso=None):
    alvo = celula.para_dda(d)
    kw = {}
    if substrato != "nenhum":
        kw = {"substrato": substrato, "z_substrato_nm": 0.0}
    if richardson:
        r = dda.resolver_extrapolado(lambda dd: celula.para_dda(dd), d, lam, meio=meio, **kw)
        sol = r["sol"]
        sec = r["secoes"]
        erro = r["erro_relativo_fina"]["Cext"]
    else:
        sol = dda.resolver(alvo, lam, meio=meio, **kw)
        sec = sol.secoes()
        erro = None
    P = alvo.pontos
    mn, mx = P.min(0) - 3 * d, P.max(0) + 3 * d
    cy = 0.5 * (mn[1] + mx[1])
    u = np.linspace(mn[0] - 20, mx[0] + 20, 110)
    w = np.linspace(mn[2] - 20, mx[2] + 20, 110)
    U, W = np.meshgrid(u, w)
    Q = np.stack([U, np.full_like(U, cy), W], -1).reshape(-1, 3)
    # pontos a menos de 1,5 d de um dipolo ficam de fora (campo de DDA não confiável ali)
    from scipy.spatial import cKDTree
    dist, _ = cKDTree(P).query(Q)
    longe = dist > 1.5 * d
    I = np.full(len(Q), np.nan)
    if longe.any():
        I[longe] = np.sum(abs(sol.campo(Q[longe])) ** 2, 1)
    I = I.reshape(U.shape)
    val = {"dipolos": alvo.N, "iterações GMRES": sol.iteracoes, "resíduo": sol.residuo, "C_ext (nm²)": sec["Cext"],
           "C_abs (nm²)": sec["Cabs"], "C_sca (nm²)": sec["Csca"], "raio equivalente (nm)": alvo.raio_equivalente(),
           "|m|kd (deve ser ≲ 1)": float(max(abs(complex(M.obter(mt).nk(lam))) for mt in alvo.materiais)
                                     * 2 * np.pi / lam * d)}
    if erro is not None:
        val["erro relativo estimado da corrida fina"] = erro
    av = []
    if val["|m|kd (deve ser ≲ 1)"] > 1:
        av.append("|m|kd > 1: rede grossa demais para este material; reduza o passo.")
    if alvo.N > 150000:
        av.append("Muitos dipolos: tempo e memória altos.")
    return {"campo": lambda fig: Gr.mapa_campo(fig, u, w, I, f"|E/E₀|² (DDA, {lam:.0f} nm, y = {cy:.0f} nm)",
                                               mascara=~longe.reshape(U.shape)),
            "valores": val, "avisos": av,
            "ressalvas": ["DDA em metais converge ~linearmente em d (erro de 3–60% conforme o material e o λ); "
                          "use a extrapolação de Richardson para seções de choque.",
                          "Substrato por dipolos-imagem quase-estáticos (aproximação)."]}


def rodar_fdfd(celula, dx, lam, shift, pol, margem, progresso=None):
    L = celula.tamanho
    objs = celula.objetos
    zs = [o.caixa()[0][2] for o in objs] + [o.caixa()[1][2] for o in objs] or [0.0, 0.0]
    z0, z1 = min(zs) - margem, max(zs) + margem
    Lz = z1 - z0
    Lx = L[0]
    per = celula.periodico[0]
    x0 = 0.0 if per else -Lx / 2
    eps_corte = celula.eps_corte_xz()
    eps_fn = lambda X, Z, l: eps_corte(X + x0, Z + z0, l)
    cel = fdfd2d.Celula2D(Lx, Lz, dx, eps_fn, celula.meio, celula.meio, periodico=per, n_pml=max(int(40 / dx), 12))
    lamR = float(deslocamento_para_nm(lam, shift))
    sL, sR, ef = fdfd2d.intensificacao(cel, lam, lamR, pol)
    x = sL.x + x0
    z = sL.z + z0
    metal = np.imag(sL.eps) > 0.5
    val = {"R (refletância)": sL.R, "T": sL.T, "EF máx no corte": float(np.nanmax(np.where(metal, np.nan, ef))),
           "|E/E₀|² máx (laser)": float(np.nanmax(np.where(metal, np.nan, sL.I))), "células da malha": sL.I.size}
    return {"campo": lambda fig: Gr.mapa_campo(fig, x, z, sL.I, f"|E/E₀|² FDFD {pol}, {lam:.0f} nm (corte y = L/2)",
                                               mascara=metal),
            "superficie": lambda fig: Gr.mapa_campo(fig, x, z, ef, "EF = |E_L|²|E_R|²", mascara=metal,
                                                    cbar_rotulo="EF"),
            "valores": val,
            "ressalvas": ["Estrutura 2-D: o corte é tratado como invariante em y (fios, não esferas) — os campos "
                          "de esferas são menores que os de fios do mesmo raio.",
                          "Plasmônica em TM converge com o passo (4,5% em 0,5 nm no cilindro de Au de teste)."],
            "video": lambda caminho, tema=None, progresso=None: V.animacao_harmonica(
                caminho, x, z, np.where(metal, np.nan, sL.Ex), metal.astype(float), 48, "Eₓ (FDFD)",
                tema=tema, progresso=progresso)}


def rodar_tmm(topo, camadas, fundo, angulo, lam, progresso=None):
    cs = []
    for item in str(camadas).split(","):
        if ":" in item:
            m, e = item.split(":")
            cs.append((m.strip(), float(e)))
    P = tmm.Pilha.simples(topo, cs, fundo)
    lams = np.linspace(350, 1100, 300)
    R = np.array([tmm.resolver(P, l, angulo, "s")["R"] for l in lams])
    Rp = np.array([tmm.resolver(P, l, angulo, "p")["R"] for l in lams])
    T = np.array([tmm.resolver(P, l, angulo, "s")["T"] for l in lams])
    tot = sum(e for _, e in cs)
    z = np.linspace(-150, tot + 150, 500)
    s = tmm.resolver(P, lam, angulo, "s")
    I = tmm.campo_z(s, z)

    def esp(fig):
        fig.clear()
        ax = fig.add_subplot(111)
        ax.plot(lams, R, label="R (s)")
        ax.plot(lams, Rp, label="R (p)")
        ax.plot(lams, T, label="T (s)")
        ax.axvline(lam, ls="--", lw=0.8, color="gray")
        ax.set_xlabel("λ (nm)")
        ax.legend()
        ax.set_title("pilha: " + " / ".join([str(topo)] + [f"{m} {e:g} nm" for m, e in cs] + [str(fundo)]))
        fig.tight_layout()

    def perfil(fig):
        fig.clear()
        ax = fig.add_subplot(111)
        ax.plot(z, I)
        zc = 0.0
        for m, e in cs:
            ax.axvspan(zc, zc + e, alpha=0.08, color="gray")
            ax.text(zc + e / 2, ax.get_ylim()[1] * 0.95 if ax.get_ylim()[1] else 1, m, ha="center", fontsize=8)
            zc += e
        ax.set_xlabel("z (nm) — 0 = primeira interface")
        ax.set_ylabel("|E/E₀|²")
        ax.set_title(f"perfil de campo em {lam:.0f} nm")
        fig.tight_layout()
    return {"espectro": esp, "campo": perfil, "valores": {"R (s) em λ": s["R"], "T (s) em λ": s["T"], "A em λ": s["A"],
                                                          "|E|² na superfície": float(tmm.campo_z(s, [-0.01])[0])}}


def rodar_fdtd(forma, raio, gap, material, dx, lam0, banda, tmax, quadros, progresso=None):
    mod = fdtd2d.ajustar_modelo(material, max(lam0 - banda, 300), lam0 + banda)
    Lx = 6 * raio + (gap + 2 * raio if forma != "cilindro" else 0) + 80
    Lz = Lx + 150
    cx, cz = Lx / 2, Lz / 2 - 40
    if forma == "cilindro":
        reg = [(lambda X, Z: (X - cx) ** 2 + (Z - cz) ** 2 <= raio ** 2, mod)]
        sonda_x = cx + raio + 2
    else:
        o = raio + gap / 2
        reg = [(lambda X, Z: ((X - cx + o) ** 2 + (Z - cz) ** 2 <= raio ** 2) | ((X - cx - o) ** 2 + (Z - cz) ** 2 <= raio ** 2), mod)]
        sonda_x = cx
    sim = fdtd2d.FDTD2D(Lx, Lz, dx, reg, 1.0)
    sim0 = fdtd2d.FDTD2D(Lx, Lz, dx, [], 1.0)
    sonda = (int(cz / dx), int(sonda_x / dx))
    out = sim.rodar(lam0, banda, tmax, quadros, sonda=sonda, progresso=progresso)
    out0 = sim0.rodar(lam0, banda, tmax, 2, sonda=sonda)
    n = len(out["serie"]) * 8
    f = np.fft.rfftfreq(n, out["dt"])
    lam = 2 * np.pi * fdtd2d.C_NM_FS / np.maximum(2 * np.pi * f, 1e-9)
    Sp = lambda s: np.abs(np.fft.rfft(s[:, 0], n)) ** 2 + np.abs(np.fft.rfft(s[:, 1], n)) ** 2
    ganho = Sp(out["serie"]) / np.maximum(Sp(out0["serie"]), 1e-30)
    sel = (lam > lam0 - banda) & (lam < lam0 + banda)
    X, Z = np.meshgrid(sim.x, sim.z)
    contorno = np.zeros_like(X)
    for fn, _ in reg:
        contorno = np.maximum(contorno, fn(X, Z).astype(float))

    def esp(fig):
        fig.clear()
        ax = fig.add_subplot(111)
        ax.plot(lam[sel], ganho[sel])
        ax.set_xlabel("λ (nm)")
        ax.set_ylabel("|E/E₀|² na sonda (FFT)")
        ax.set_title("espectro de campo próximo do pulso")
        fig.tight_layout()
    q = out["quadros"]
    imax = int(np.argmax([qq.I.max() for qq in q]))
    return {"espectro": esp,
            "campo": lambda fig: Gr.mapa_campo(fig, sim.x, sim.z, q[imax].I, f"|E|² em t = {q[imax].t_fs:.1f} fs",
                                               log=False, contornos=contorno, cbar_rotulo="u.a."),
            "valores": {"pico do campo próximo (nm)": float(lam[sel][np.argmax(ganho[sel])]),
                        "erro do ajuste Drude-Lorentz": mod.erro_rms, "passo de tempo (fs)": out["dt"],
                        "quadros": len(q)},
            "ressalvas": ["2-D (fios infinitos). Metal por Drude + 2 Lorentz ajustado às constantes medidas na banda do pulso."],
            "video": lambda caminho, tema=None, progresso=None: V.animacao_fdtd(caminho, sim, out, contorno, tema=tema,
                                                                               progresso=progresso)}
