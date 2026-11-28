"""Telas: Calibração (dados medidos), Estatística, Validação."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtWidgets import (QComboBox, QFileDialog, QHBoxLayout, QHeaderView, QTableWidget, QTableWidgetItem,
                               QTabWidget, QVBoxLayout, QWidget)

from ..calibracao import inferencia as INF
from ..calibracao import medidas as MD
from ..dispositivos import nanotag, vidro
from ..estatistica import analises as A
from ..estatistica import incerteza as U
from ..geometria import geradores as G
from ..viz import graficos as Gr
from .comum import (P, CaixaNotas, Execucao, Formulario, PainelFigura, TabelaValores, Tela, botao, erro_dialogo,
                    rotulo)
from . import theme


class TelaCalibracao(Tela):
    titulo = "Calibração"
    eyebrow = "dados medidos · lote fwraman"
    descricao = ("Reanalisa os espectros com o mesmo método do relatório e infere o EF pelo modelo de multicamada, "
                 "com as ressalvas do lote entrando como incerteza.")

    def __init__(self, janela):
        super().__init__(janela)
        self.lado.addWidget(botao("abrir pasta ou .zip de espectros…", "ghost", self.abrir))
        self.origem = rotulo("—", "hint")
        self.lado.addWidget(self.origem)
        self.lado.addWidget(rotulo("Referência para o ganho", "eyebrow"))
        self.ref = QComboBox()
        self.ref.addItems(["Ag 00 sem tratamento com corante detectado (fluor. > 200)", "média do relatório (0,67 %)"])
        self.lado.addWidget(self.ref)
        self.form = Formulario([
            P("metal", "metal", "Ag", opcoes=["Ag", "Au"]), P("raio", "raio da partícula", 15.0, 1, 100, unidade="nm"),
            P("n_meio", "índice em volta", 1.5, 1, 2.5, 0.05), P("laser", "laser", 532.0, 400, 1100, unidade="nm",
                                                                   dica="Ressalva: 532 é inferido; teste 514,5.",
                                                                   significado="Comprimento de onda de excitação.",
                                                                   procedencia="estimado",
                                                                   fonte="inferido da emissão da R6G (relatório, seção 4)"),
            P("q0", "rendimento quântico do corante", 0.95, 0.01, 1, 0.01),
            P("camadas_min", "camadas (mín.)", 30.0, 0.1, 1e4), P("camadas_max", "camadas (máx.)", 300.0, 0.1, 1e4),
            P("sigma_ln", "incerteza do ganho (σ log)", 0.45, 0.05, 2, 0.05), P("n", "amostras", 6000, 500, 100000)])
        self.lado.addWidget(self.form)
        self.lado.addWidget(botao("reanalisar e inferir", "primary", self.rodar))
        self.lado.addStretch(1)
        self.abas = QTabWidget()
        self.tabela = QTableWidget(0, 7)
        self.tabela.setHorizontalHeaderLabels(["espectro", "Ag", "12 h", "amplitude", "z", "fluorescência", "razão %"])
        self.tabela.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.tabela.verticalHeader().hide()
        self.f_post = PainelFigura()
        self.f_dil = PainelFigura()
        self.f_esp = PainelFigura()
        self.abas.addTab(self.tabela, "reanálise")
        self.abas.addTab(self.f_esp, "espectros")
        self.abas.addTab(self.f_post, "posterior do EF")
        self.abas.addTab(self.f_dil, "previsão da série diluída")
        self.corpo.addWidget(self.abas, 1)
        h = QHBoxLayout()
        self.tab = TabelaValores()
        self.notas = CaixaNotas(altura=170)
        h.addWidget(self.tab, 1)
        h.addWidget(self.notas, 1)
        w = QWidget()
        w.setLayout(h)
        w.setMaximumHeight(180)
        self.corpo.addWidget(w)
        self.conj = None
        self.notas.mostrar(ressalvas=[f"{r.texto} → {r.impacto}" for r in MD.RESSALVAS])
        try:
            self.conj = MD.Conjunto.abrir()
            self.origem.setText(self.conj.origem)
        except FileNotFoundError:
            pass

    def abrir(self):
        p = QFileDialog.getExistingDirectory(self, "Pasta de espectros", str(Path.home()))
        if not p:
            p, _ = QFileDialog.getOpenFileName(self, "ou um .zip", str(Path.home()), "Zip (*.zip)")
        if p:
            self.conj = MD.Conjunto.abrir(p)
            self.origem.setText(p)

    def rodar(self):
        if self.conj is None:
            self.status("abra o conjunto de espectros primeiro")
            return
        v = self.form.valores()
        usa_relatorio = self.ref.currentIndex() == 1

        def trabalho(progresso=None):
            tab = self.conj.tabela_rodamina()
            g, gs, rf = self.conj.ganho_razao()
            G_obs = float(np.mean(gs) / 0.6719) if usa_relatorio else g
            perfis = INF.PerfisDistancia.calcular(v["metal"], v["raio"], v["n_meio"], v["laser"], 1363.0,
                                                  v["laser"] + 23, v["q0"])
            post = INF.inferir(G_obs, v["sigma_ln"], perfis, INF.Priori(n_camadas=(v["camadas_min"], v["camadas_max"])),
                               n=int(v["n"]))
            prev = post.previsao_diluicao(n_amostras=200)
            return tab, G_obs, gs, rf, post, prev
        self.status("reanalisando e inferindo…")
        Execucao(trabalho, self.mostrar, lambda tb: erro_dialogo(self, tb), self.barra)

    def mostrar(self, r):
        tab, G_obs, gs, rf, post, prev = r
        self.tabela.setRowCount(0)
        for n, d in sorted(tab.items(), key=lambda kv: -kv[1]["amplitude"]):
            i = self.tabela.rowCount()
            self.tabela.insertRow(i)
            for j, val in enumerate([n, d.get("ag"), "sim" if d.get("tratamento") else "não", f"{d['amplitude']:.1f}",
                                     f"{d['z']:.2f}", f"{d['fluorescencia']:.0f}", f"{d['razao_pct']:.2f}"]):
                it = QTableWidgetItem(str(val))
                it.setFont(theme.font("mono", "small"))
                self.tabela.setItem(i, j, it)
        x_ = self.conj

        def esp(fig):
            fig.clear()
            ax = fig.add_subplot(111)
            c = Gr.estilo.paleta()
            for n in ("TGZ-10AG-12h-Rod_1", "TGZ-10AG-12h-Rod_2", "TGZ-00AG-Rod_2"):
                if n in x_.espectros:
                    x, y = x_.espectros[n]
                    sel = (x > 1000) & (x < 1800)
                    d = tab[n]
                    yb = (y - np.median(y[x < -15]))[sel] - d["linha_base"][sel]
                    ax.plot(x[sel], yb, lw=0.9, marker=".", ms=2, label=n,
                            color=c["ink"] if "10AG" in n else c["ink-faint"])
            xx = np.linspace(1000, 1800, 800)
            ax.plot(xx, MD.molde_r6g(xx) * tab["TGZ-10AG-12h-Rod_1"]["amplitude"], color=c["accent"], lw=1,
                    label="padrão R6G × amplitude")
            ax.set_xlabel("deslocamento Raman (cm⁻¹)")
            ax.set_ylabel("contagens sem linha de base")
            ax.legend()
            ax.set_title("medido (tinta) e molde do filtro casado (laranja)")
            fig.tight_layout()
        self.f_esp.desenhar(esp)
        self.f_post.desenhar(lambda fig: Gr.posterior(fig, post))
        conc_lote = 1e-3
        self.f_dil.desenhar(lambda fig: Gr.previsao_diluicao(fig, prev, (conc_lote, G_obs, min(gs) / np.mean(rf),
                                                                          max(gs) / np.mean(rf))))
        q = post.quantis("phi_EF")
        q1 = post.quantis("EF_1a_camada")
        self.tab.preencher({"ganho observado na razão": G_obs, "réplicas Ag10+12h (%)": gs, "referência (%)": rf,
                            "φ·EF mediana": q[1], "φ·EF 90%": f"{q[0]:.3g} – {q[2]:.3g}",
                            "EF 1ª camada mediana": q1[1], "EF 1ª camada 90%": f"{q1[0]:.3g} – {q1[2]:.3g}",
                            "EF da esfera isolada a 0,4 nm": post.info["EF_esfera_1a_camada"],
                            "amostras efetivas": post.n_eff})
        self.notas.mostrar(
            avisos=["A referência de 0,67% do relatório inclui espectros Ag 00 + 12 h sem corante detectável "
                    "(fluorescência 3–86); contra o Ag 00 sem tratamento com corante, o ganho é ~4×, não ~10×."],
            ressalvas=[f"{rr.texto} → {rr.impacto}" for rr in MD.RESSALVAS])
        self.abas.setCurrentIndex(2)
        self.status("calibração pronta")


class TelaEstatistica(Tela):
    titulo = "Estatística"
    eyebrow = "incerteza, sensibilidade, planejamento"
    descricao = "Propaga a incerteza dos parâmetros, diz qual deles mais pesa (Sobol) e quantos pontos medir."

    def __init__(self, janela):
        super().__init__(janela)
        self.analise = QComboBox()
        self.analise.addItems(["Sobol: rota A (o que medir primeiro)", "Monte Carlo: nanotag (brilho do lote)",
                               "Hot spots: lei de potência (Le Ru)", "Mapa de uniformidade: rota C",
                               "Poder estatístico: quantos pontos", "Ensaio celular: ROC alvo/isotipo"])
        self.analise.currentIndexChanged.connect(self.trocar)
        self.lado.addWidget(self.analise)
        self.caixa = QVBoxLayout()
        self.lado.addLayout(self.caixa)
        self.form = None
        self.lado.addWidget(botao("rodar", "primary", self.rodar))
        self.lado.addStretch(1)
        self.fig = PainelFigura()
        self.corpo.addWidget(self.fig, 1)
        self.tab = TabelaValores()
        self.tab.setMaximumHeight(170)
        self.corpo.addWidget(self.tab)
        self.trocar()

    ESPECS = [
        [P("n", "amostras base (custo n·(k+2))", 24, 8, 2048), P("raio_min", "raio mín.", 8.0, 1, 100, unidade="nm"),
         P("raio_max", "raio máx.", 30.0, 1, 200, unidade="nm"), P("f_min", "fração mín.", 1e-6, log=True),
         P("f_max", "fração máx.", 1e-4, log=True), P("n_min", "n do vidro mín.", 1.9, 1.3, 2.5, 0.05),
         P("n_max", "n do vidro máx.", 2.1, 1.3, 2.5, 0.05), P("laser", "laser", 532.0, 300, 1100, unidade="nm")],
        [P("n", "tags simulados", 4000, 100, 10 ** 6), P("raio_nucleo", "raio", 30.0, 2, 200, unidade="nm"),
         P("sigma_g", "σ do lote", 1.08, 1, 2, 0.01), P("fracao_dimeros", "dímeros", 0.05, 0, 1, 0.01),
         P("casca_nm", "casca", 10.0, 0, 100, unidade="nm"), P("laser", "laser", 785.0, 400, 1100, unidade="nm")],
        [P("EF_max", "EF máximo", 1.9e10, log=True), P("EF_medio", "EF médio", 6.7e7, log=True),
         P("moleculas", "moléculas por ponto", 100, 1, 10 ** 7)],
        [P("raio_medio", "raio", 30.0, 2, 200, unidade="nm"), P("cobertura", "cobertura", 0.15, 0.01, 0.54, 0.01),
         P("L", "lado do mapa", 6000.0, 500, 30000, unidade="nm"), P("spot", "diâmetro do spot", 1.0, 0.2, 20, unidade="µm"),
         P("laser", "laser", 785.0, 400, 1100, unidade="nm")],
        [P("delta", "diferença a detectar", 0.3, 0.01, 10, 0.05), P("cv_a", "CV do grupo A", 0.6, 0.01, 3, 0.05),
         P("cv_b", "CV do grupo B", 0.2, 0.01, 3, 0.05), P("testes", "nº de contrastes (Bonferroni)", 1, 1, 200),
         P("poder", "poder desejado", 0.8, 0.5, 0.99, 0.05)],
        [P("epitopos", "epítopos (positivas)", 3e4, log=True), P("cv_ep", "dispersão de expressão (σ log)", 0.5, 0, 3, 0.05),
         P("C_pM", "tags", 100.0, 1, 1e5, unidade="pM"), P("Kd_nM", "K_d", 1.0, 0.001, 1000, unidade="nM"),
         P("t_min", "incubação", 60.0, 1, 2000, unidade="min"), P("efic", "eficiência de marcação", 0.1, 0, 1, 0.01),
         P("sigma_b", "σ do brilho", 0.5, 0, 3, 0.05), P("inesp", "tags inespecíficos por célula", 20.0, 0, 1e4),
         P("n", "células por grupo", 500, 10, 100000)],
    ]

    def trocar(self):
        if self.form:
            self.form.setParent(None)
        self.form = Formulario(self.ESPECS[self.analise.currentIndex()])
        self.caixa.addWidget(self.form)

    def rodar(self):
        i = self.analise.currentIndex()
        v = self.form.valores()
        fn = [self._sobol, self._mc_tag, self._hotspot, self._mapa, self._poder, self._roc][i]
        self.status("rodando…")
        Execucao(fn, self.mostrar, lambda tb: erro_dialogo(self, tb), self.barra, **v)

    def mostrar(self, r):
        self.fig.desenhar(r["fig"])
        self.tab.preencher(r["valores"])
        self.status("pronto")

    @staticmethod
    def _sobol(n, raio_min, raio_max, f_min, f_max, n_min, n_max, laser, progresso=None):
        from ..fisica import materiais as M

        def modelo(raio_medio, fracao_vol, n_vidro, sigma_g):
            chave = f"TGZ-n{n_vidro:.3f}"
            if chave not in M._REG:
                M.registrar(chave, lambda nv=n_vidro: M.Cauchy(f"TGZ n_d={nv:.3f}", "vidro", nv, 18.0))
            r = vidro.vidro_nucleado(vidro=chave, raio_medio=raio_medio, fracao_vol=fracao_vol, sigma_g=sigma_g,
                                     laser_nm=laser, n_raios=3, n_prof=8)
            return r.valores["EF do substrato (monocamada uniforme)"] - 1
        d = {"raio_medio": U.Dist("uniforme", raio_min, raio_max), "fracao_vol": U.Dist("loguniforme", f_min, f_max),
             "n_vidro": U.Dist("uniforme", n_min, n_max), "sigma_g": U.Dist("uniforme", 1.1, 1.6)}
        s = U.sobol(modelo, d, n=int(n), log_saida=True, progresso=progresso)
        return {"fig": lambda fig: Gr.sobol_barras(fig, s),
                "valores": {f"S_T {k}": vv for k, vv in s["ST"].items()} | {f"S₁ {k}": vv for k, vv in s["S1"].items()}
                | {"avaliações": s["avaliacoes"]}}

    @staticmethod
    def _mc_tag(n, raio_nucleo, sigma_g, fracao_dimeros, casca_nm, laser, progresso=None):
        r = nanotag.nanotag(raio_nucleo=raio_nucleo, sigma_g=sigma_g, fracao_dimeros=fracao_dimeros, casca_nm=casca_nm,
                            laser_nm=laser, n_mc=int(n))
        b, _ = r.distribuicoes["brilho por tag (N·EF)"]
        sig = r.valores["σ log-normal do brilho"]
        ns = np.geomspace(3, 1000, 40)

        def fig(f):
            f.clear()
            ax = f.add_subplot(121)
            ax.hist(b / np.median(b), bins=np.geomspace(0.05, max(b.max() / np.median(b), 2), 60))
            ax.set_xscale("log")
            ax.set_title("brilho por tag / mediana")
            ax2 = f.add_subplot(122)
            ax2.plot(ns, 100 * A.cv_poisson_composto(ns, sig), label=f"σ = {sig:.2f} (este lote)")
            ax2.plot(ns, 100 * A.cv_poisson_composto(ns, 1.5), ls="--", label="σ = 1,5 (lote ruim)")
            ax2.set_xscale("log")
            ax2.set_xlabel("tags por célula")
            ax2.set_ylabel("CV do sinal por célula (%)")
            ax2.legend()
            f.tight_layout()
        return {"fig": fig, "valores": r.valores | {"tags p/ CV 20%": float(np.exp(sig ** 2) / 0.04)}}

    @staticmethod
    def _hotspot(EF_max, EF_medio, moleculas, progresso=None):
        r = A.lei_potencia_truncada(EF_max, EF_medio, n=600000)
        pts = A.sinal_por_ponto(r["amostras"], moleculas, 1500)

        def fig(f):
            f.clear()
            ax = f.add_subplot(121)
            x, y = r["curva"]
            ax.plot(x, y)
            ax.set_xscale("log")
            ax.set_xlabel("fração das moléculas mais intensificadas")
            ax.set_ylabel("fração do sinal")
            ax.set_title(f"80% do sinal em {100 * r['frac_moleculas_80pct']:.2g}% das moléculas")
            ax2 = f.add_subplot(122)
            p = pts[pts > 0]
            ax2.hist(p / np.mean(p), bins=np.geomspace(max(p.min() / np.mean(p), 1e-3), p.max() / np.mean(p), 50))
            ax2.set_xscale("log")
            ax2.set_title(f"sinal por ponto ({moleculas:g} moléculas)")
            f.tight_layout()
        return {"fig": fig, "valores": {"expoente k": r["k"], "EF mínimo": r["EF_min"], "máx/média": r["max_sobre_media"],
                                        "CV entre pontos": float(np.std(pts) / np.mean(pts))}}

    @staticmethod
    def _mapa(raio_medio, cobertura, L, spot, laser, progresso=None):
        res = vidro.coloide_ancorado(raio_medio=raio_medio, cobertura=cobertura, L=L, laser_nm=laser)
        cel = res.celula
        cxy = np.array([o.centro[:2] for o in cel.objetos])
        ef, _ = res.distribuicoes["EF por partícula"]
        m = A.mapa_uniformidade(cxy, ef, L, spot, 24)
        spots, rsds = A.rsd_por_tamanho_de_spot(cxy, ef, L)

        def fig(f):
            f.clear()
            ax = f.add_subplot(121)
            im = ax.imshow(m["mapa"] / m["mapa"].mean(), origin="lower", extent=[0, L / 1e3, 0, L / 1e3], cmap="phareon_seq")
            ax.set_title(f"mapa, spot {spot:g} µm — RSD {100 * m['RSD']:.1f}%")
            ax.grid(False)
            f.colorbar(im, ax=ax, fraction=0.046)
            ax2 = f.add_subplot(122)
            ax2.plot(spots, 100 * rsds, marker="o")
            ax2.set_xscale("log")
            ax2.set_xlabel("diâmetro do spot (µm)")
            ax2.set_ylabel("RSD (%)")
            ax2.set_title("uniformidade × tamanho do spot")
            f.tight_layout()
        return {"fig": fig, "valores": {"RSD no spot escolhido": m["RSD"], "partículas": len(cel.objetos),
                                        "EF do substrato": res.valores["EF do substrato (monocamada uniforme)"]}}

    @staticmethod
    def _poder(delta, cv_a, cv_b, testes, poder, progresso=None):
        ns = np.arange(2, 61)
        pw = [A.poder_welch(delta, cv_a, cv_b, int(n), 0.05, int(testes)) for n in ns]
        nn = A.n_necessario(delta, cv_a, cv_b, poder, 0.05, int(testes))

        def fig(f):
            f.clear()
            ax = f.add_subplot(111)
            ax.plot(ns, pw)
            ax.axhline(poder, ls="--", color="gray", lw=0.8)
            if nn:
                ax.axvline(nn, ls=":", color="gray", lw=0.8)
            ax.set_xlabel("pontos (ou réplicas) por grupo")
            ax.set_ylabel("poder")
            ax.set_title(f"detectar {100 * delta:.0f}% com CVs {cv_a:g}/{cv_b:g}: n = {nn}")
            f.tight_layout()
        return {"fig": fig, "valores": {"n necessário": nn, "poder com n = 2": pw[0], "poder com n = 20": pw[18]}}

    @staticmethod
    def _roc(epitopos, cv_ep, C_pM, Kd_nM, t_min, efic, sigma_b, inesp, n, progresso=None):
        th = float(A.ocupacao_langmuir(C_pM * 1e-12, Kd_nM * 1e-9, t_min * 60))
        cap = A.capacidade_esterica()
        pos = A.simular_celulas(int(n), epitopos, cv_ep, th, efic, cap, sigma_b, inesp, 1)
        neg = A.simular_celulas(int(n), 0, cv_ep, th, efic, cap, sigma_b, inesp, 2)
        Rp = pos["alvo"] / (pos["isotipo"] + 1)
        Rn = neg["alvo"] / (neg["isotipo"] + 1)
        rr = A.roc(Rp, Rn)
        ra = A.roc(pos["alvo"], neg["alvo"])

        def fig(f):
            f.clear()
            ax = f.add_subplot(121)
            ax.plot(rr["fpr"], rr["tpr"], label=f"razão alvo/isotipo (AUC {rr['AUC']:.3f})")
            ax.plot(ra["fpr"], ra["tpr"], ls="--", label=f"só o alvo (AUC {ra['AUC']:.3f})")
            ax.plot([0, 1], [0, 1], color="gray", lw=0.6)
            ax.set_xlabel("1 − especificidade")
            ax.set_ylabel("sensibilidade")
            ax.legend()
            ax2 = f.add_subplot(122)
            b = np.geomspace(1e-2, max(Rp.max(), Rn.max(), 1) * 1.1, 60)
            ax2.hist(Rn + 1e-2, bins=b, alpha=0.7, label="negativas")
            ax2.hist(Rp + 1e-2, bins=b, alpha=0.7, label="positivas")
            ax2.set_xscale("log")
            ax2.set_title("razão alvo/isotipo por célula")
            ax2.legend()
            f.tight_layout()
        return {"fig": fig, "valores": {"ocupação θ": th, "capacidade estérica (tags)": cap,
                                        "tags médios (positivas)": float(np.mean(pos["tags"])), "AUC razão": rr["AUC"],
                                        "AUC só alvo": ra["AUC"]}}


class TelaValidacao(Tela):
    titulo = "Validação"
    eyebrow = "cada motor contra a solução conhecida"
    descricao = "Roda a bateria de validação (a mesma dos testes) e mostra o erro de cada motor contra a referência."

    def __init__(self, janela):
        super().__init__(janela)
        self.lado.addWidget(botao("rodar validação", "primary", self.rodar))
        self.lado.addWidget(rotulo("Leva ~1–3 min. O relatório também é gravado em docs/validacao.md.", "hint"))
        self.lado.addStretch(1)
        self.tabela = QTableWidget(0, 5)
        self.tabela.setHorizontalHeaderLabels(["motor", "caso", "calculado", "referência", "situação"])
        self.tabela.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.tabela.verticalHeader().hide()
        self.corpo.addWidget(self.tabela, 1)

    def rodar(self):
        from .. import validacao
        Execucao(validacao.rodar, self.mostrar, lambda tb: erro_dialogo(self, tb), self.barra)

    def mostrar(self, linhas):
        self.tabela.setRowCount(0)
        for l in linhas:
            i = self.tabela.rowCount()
            self.tabela.insertRow(i)
            for j, k in enumerate(("motor", "caso", "calculado", "referencia", "situacao")):
                it = QTableWidgetItem(str(l[k]))
                it.setFont(theme.font("mono", "small"))
                self.tabela.setItem(i, j, it)
        self.status(f"validação: {sum(l['ok'] for l in linhas)}/{len(linhas)} dentro da tolerância")
