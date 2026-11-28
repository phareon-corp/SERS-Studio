"""Gera um conjunto de demonstração (figuras, células, vídeos, espectros) — `sers-studio --exemplos PASTA`."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


def _fig(tam=(8, 5)):
    f = Figure(figsize=tam)
    FigureCanvasAgg(f)
    return f


def gerar(pasta, tema="escuro"):
    from .calibracao import inferencia as INF
    from .calibracao import medidas as MD
    from .dispositivos import nanotag, vidro
    from .espectros import biblioteca as bib
    from .espectros import instrumento as I
    from .espectros import sintese as S
    from .fisica import dinamica as D
    from .fisica import mie, multiesfera
    from .fisica import materiais as M
    from .geometria import geradores as G
    from .ui.calculos import rodar_fdtd
    from .viz import estilo, graficos as Gr, video as V
    pasta = Path(pasta)
    pasta.mkdir(parents=True, exist_ok=True)
    estilo.aplicar(tema)
    log = {}

    def salvar(fig, nome):
        fig.savefig(pasta / nome)
        print("  ", nome)

    print("1. Mie: Ag e Au no TGZ, campo próximo")
    lams = np.linspace(350, 900, 220)
    curvas = {}
    for met, r in (("Ag", 15), ("Ag", 25), ("Au", 30)):
        e = mie.Esfera.simples(r, M.com_tamanho(met, r), "TGZ")
        curvas[f"{met} Ø{2 * r} nm no TGZ"] = mie.espectro(e, lams)["Qext"]
    f = _fig()
    Gr.espectro_extincao(f, lams, curvas, 532, 573.6)
    salvar(f, "01_extincao_TGZ.png")
    s = mie.resolver(mie.Esfera.simples(15, "Ag", "TGZ"), 532, extra_campo=8)
    u = np.linspace(-40, 40, 161)
    U, W = np.meshgrid(u, u)
    P = np.stack([U, 0 * U, W], -1).reshape(-1, 3)
    E = s.campo(P).reshape(161, 161, 3)
    dentro = U ** 2 + W ** 2 <= 225
    f = _fig((6.5, 6))
    Gr.mapa_campo(f, u, u, np.sum(abs(E) ** 2, -1), "Ag Ø30 nm no TGZ, 532 nm", mascara=dentro)
    salvar(f, "02_campo_Ag_TGZ.png")

    print("2. Dímero de Au: hot spot e vídeo do campo")
    e = mie.Esfera.simples(30, "Au", "agua")
    so = multiesfera.resolver(multiesfera.Cadeia.dimero(e, 2.0), 650)
    u = np.linspace(-60, 60, 141)
    w = np.linspace(-80, 80, 181)
    U, W = np.meshgrid(u, w)
    dentro = (U ** 2 + (W + 31) ** 2 < 900) | (U ** 2 + (W - 31) ** 2 < 900)
    P = np.stack([U, 0 * U, W], -1).reshape(-1, 3)
    Ed = np.full((len(P), 3), np.nan, complex)
    Ed[~dentro.ravel()] = so.campo(P[~dentro.ravel()])
    Ed = Ed.reshape(U.shape + (3,))
    f = _fig((6, 7))
    Gr.mapa_campo(f, u, w, np.sum(abs(Ed) ** 2, -1), "Dímero Au Ø60 nm, gap 2 nm, 650 nm", mascara=dentro)
    salvar(f, "03_dimero_hotspot.png")
    log["EF_gap_dimero_2nm_650"] = multiesfera.ef_gap(so)
    V.animacao_harmonica(pasta / "03_dimero_campo.mp4", u, w, Ed[..., 2], dentro.astype(float), 48,
                         "E_z no dímero (ciclo óptico)", tema=tema)
    print("   03_dimero_campo.mp4")

    print("3. Célula da rota A/B: 3-D, corte, vídeo de rotação")
    cel, est = G.vidro_nucleado(Lxy=400, fracao_vol=3e-3, ataque_nm=8)
    cel.salvar_json(pasta / "04_celula_vidro.json")
    cel.exportar_stl(pasta / "04_celula_vidro.stl")
    cel.exportar_csv(pasta / "04_celula_vidro.csv")
    f = _fig((7, 6))
    Gr.celula_3d(f, cel)
    salvar(f, "04_celula_vidro_3d.png")
    V.rotacao_3d(pasta / "04_celula_vidro_360.mp4", lambda fig, elev, azim: Gr.celula_3d(fig, cel, elev=elev, azim=azim),
                 n_quadros=60, tema=tema, tamanho=(7, 6))
    print("   04_celula_vidro_360.mp4")
    col, _ = G.coloide_ancorado(L=800, cobertura_alvo=0.3)
    f = _fig((7, 6))
    Gr.celula_3d(f, col)
    salvar(f, "05_celula_coloide_3d.png")

    print("4. Rota B: EF × ataque; estabilidade em 90 dias")
    r = vidro.curva_ataque((0, 2, 5, 10, 15, 20, 30), fracao_vol=1e-5)
    f = _fig()
    Gr.resultado(f, r)
    salvar(f, "06_rota_B_ataque.png")
    log["rota_B"] = r.valores
    estA = vidro.estabilidade("Ag", 15, n_ef=1.5)
    estC = vidro.estabilidade("Au", 30, laser_nm=785, shift_cm=1077)
    estP = vidro.estabilidade("Ag", 15, protegida=True)
    f = _fig()
    ax = f.add_subplot(111)
    for nome, rr in (("Ag exposta (rota B)", estA), ("Au ancorado (rota C)", estC), ("Ag enterrada (rota A)", estP)):
        t, y, *_ = rr.curvas["EF relativo"]
        ax.plot(t, y, label=nome)
    for d in (1, 7, 30, 90):
        ax.axvline(d, ls=":", lw=0.6, color=estilo.paleta()["ink-faint"])
    ax.set_xscale("log")
    ax.set_xlabel("dias de armazenamento")
    ax.set_ylabel("EF(t)/EF(0)")
    ax.set_title("Série de estabilidade prevista (1, 7, 30, 90 dias)")
    ax.legend()
    f.tight_layout()
    salvar(f, "07_estabilidade_90d.png")
    log["estabilidade"] = {"Ag": estA.valores, "Au": estC.valores}

    print("5. Tratamento térmico: Ostwald → LSPR e EF (vídeo)")
    t = np.linspace(0, 24, 25)
    ev = D.evolucao_tratamento("Ag", "TGZ", 2.0, 500.0, 1e-5, t, 532.0)

    def quadro(fig, i):
        fig.clear()
        a1 = fig.add_subplot(121)
        for j in range(0, i + 1, 3):
            a1.plot(ev["lam_nm"], ev["absorbancia"][j], color=estilo.paleta()["ink-faint"], lw=0.7)
        a1.plot(ev["lam_nm"], ev["absorbancia"][i], color=estilo.paleta()["accent"])
        a1.axvline(532, ls="--", lw=0.7, color=estilo.paleta()["ink-dim"])
        a1.set_xlabel("λ (nm)")
        a1.set_ylabel("absorbância (1 mm)")
        a1.set_title(f"t = {t[i]:.0f} h · ⟨r⟩ = {ev['raio_medio_nm'][i]:.1f} nm")
        a2 = fig.add_subplot(122)
        a2.plot(t, ev["EF_medio"], color=estilo.paleta()["ink-dim"], lw=1)
        a2.plot(t[:i + 1], ev["EF_medio"][:i + 1], color=estilo.paleta()["accent"])
        a2.set_yscale("log")
        a2.set_xlabel("tempo de tratamento (h)")
        a2.set_title("⟨EF⟩ em 532 nm")
        fig.tight_layout()
    V.gravar(pasta / "08_tratamento_termico.mp4", quadro, len(t), fps=6, tamanho=(10, 4.5), tema=tema)
    print("   08_tratamento_termico.mp4")

    print("6. FDTD: pulso num dímero de fios de Ag (vídeo)")
    r = rodar_fdtd("dímero de cilindros", 20.0, 5.0, "Ag", 2.0, 450.0, 300.0, 40.0, 80)
    r["video"](pasta / "09_fdtd_pulso_dimero.mp4", tema=tema)
    f = _fig()
    r["espectro"](f)
    salvar(f, "09_fdtd_espectro.png")
    print("   09_fdtd_pulso_dimero.mp4")

    print("7. Calibração com o lote medido")
    try:
        c = MD.Conjunto.abrir()
        g, gs, rf = c.ganho_razao()
        perf = INF.PerfisDistancia.calcular()
        post = INF.inferir(g, 0.45, perf, n=5000)
        prev = post.previsao_diluicao(n_amostras=200)
        f = _fig((11, 3.8))
        Gr.posterior(f, post)
        salvar(f, "10_posterior_EF.png")
        f = _fig()
        Gr.previsao_diluicao(f, prev, (1e-3, g, min(gs) / np.mean(rf), max(gs) / np.mean(rf)))
        salvar(f, "11_previsao_serie_diluida.png")
        log["calibracao"] = {"ganho_obs": g, "phi_EF": post.quantis("phi_EF"), "EF_1a": post.quantis("EF_1a_camada")}
        x, y = c.espectros["TGZ-10AG-12h-Rod_1"]
    except FileNotFoundError:
        x = y = None

    print("8. Espectro virtual × medido")
    ins = I.Instrumento(I.Laser(532, 1.0), I.Objetiva(0.5))
    eixo = I.eixo_espectrometro(532)
    mol = bib.molecula("R6G")
    comps = [S.componente_molecula(eixo, mol, 6.0e3, ins.fwhm_instr_cm()),
             S.componente_emissao(eixo, 532, "083-ems.txt", 2.3e6, 25, 1.3),
             S.componente_matriz(eixo, bib.matriz("TGZ"), 1.6e4, ins.fwhm_instr_cm()),
             S.componente_gaussiana_nm(eixo, 532, 610, 70, 3e4)]
    sim = S.sintetizar(ins, comps, S.Aquisicao(1.0, 1, semente=1), eixo)
    S.salvar_txt(pasta / "12_TGZ-10AG-12h-Rod-sim_1.txt", sim["x"], sim["y"])
    f = _fig((9, 5))
    Gr.espectro_raman(f, sim["x"], sim["y"], None, (x, y) if x is not None else None, "R6G em Ag 10 + 12 h: simulado × medido")
    salvar(f, "12_espectro_virtual_vs_medido.png")

    print("9. Nanotag")
    r = nanotag.nanotag()
    f = _fig()
    Gr.resultado(f, r)
    salvar(f, "13_nanotag.png")
    log["nanotag"] = r.valores
    (pasta / "resumo.json").write_text(json.dumps(log, indent=1, ensure_ascii=False, default=float))
    print(f"pronto: {pasta}")
    return 0
