"""Telas: Início, Materiais, Célula unitária, Solvers."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QComboBox, QFileDialog, QGridLayout, QHBoxLayout, QLabel, QListWidget,
                               QListWidgetItem, QSplitter, QTabWidget, QVBoxLayout, QWidget)

from ..fisica import materiais as M
from ..geometria import geradores as G
from ..geometria.celula import Celula
from ..viz import graficos as Gr
from ..viz import video as V
from .comum import (P, CaixaNotas, Execucao, Formulario, PainelFigura, TabelaValores, Tela, botao, erro_dialogo,
                    pedir_caminho_saida, rotulo, titulo_secao)
from . import theme


# ======================================================================= Início
class TelaInicio(QWidget):
    def __init__(self, janela):
        super().__init__()
        self.janela = janela
        from .comum import rolavel
        externo = QVBoxLayout(self)
        externo.setContentsMargins(0, 0, 0, 0)
        conteudo = QWidget()
        externo.addWidget(rolavel(conteudo))
        v = QVBoxLayout(conteudo)
        v.setContentsMargins(56, 48, 56, 40)
        v.setSpacing(theme.space("8"))
        e = QLabel("PHAREON · PESQUISA SERS")
        e.setProperty("role", "eyebrow-accent")
        t = QLabel("SERS-Studio")
        t.setProperty("role", "display")
        s = QLabel("Simular o substrato e o nanotag antes de fundir o vidro.")
        s.setProperty("role", "serif")
        v.addWidget(e)
        v.addWidget(t)
        v.addWidget(s)
        v.addWidget(rotulo(
            "Motores próprios e validados — Mie multicamada, dímero exato por multipolos, DDA 3-D, FDFD 2-D com célula "
            "periódica e PML, FDTD 2-D com metal dispersivo, matriz de transferência — sobre constantes ópticas "
            "medidas. Os modelos de dispositivo (vidro nucleado, ataque, coloide ancorado, polímero, sol-gel, "
            "nanotag, leitor) são calibrados contra os espectros do lote fwraman, com as ressalvas do relatório "
            "entrando como incerteza, não como nota de rodapé."))
        g = QGridLayout()
        g.setSpacing(theme.space("6"))
        self.grade, self.cartoes = g, []
        cards = [
            ("01", "Célula unitária", "gerar, ver em 3-D, exportar STL/DDSCAT", 2),
            ("02", "Solvers", "campo, espectro e EF por Mie, dímero, DDA, FDFD, FDTD", 3),
            ("03", "Dispositivos", "rotas A/B/C, polímero, sol-gel, nanotag, leitor", 4),
            ("04", "Tempo", "manchamento, tratamento térmico, aquecimento, vídeos", 5),
            ("05", "Espectrômetro", "espectros virtuais no formato do lote", 6),
            ("06", "Calibração", "reanálise do lote e posterior do EF", 7),
            ("07", "Estatística", "Monte Carlo, Sobol, mapas, poder, ensaio celular", 8),
            ("08", "Validação", "cada motor contra a solução analítica", 9),
        ]
        for i, (n, tt, dd, idx) in enumerate(cards):
            w = QWidget()
            w.setProperty("surface", "raised")
            w.setMinimumHeight(190)
            lv = QVBoxLayout(w)
            lv.setContentsMargins(16, 14, 16, 14)
            a = QLabel(n)
            a.setProperty("role", "metric")
            b = QLabel(tt)
            b.setProperty("role", "title")
            c = rotulo(dd)
            bt = botao("abrir", "small", lambda _=False, k=idx: janela.ir(k))
            lv.addWidget(a)
            lv.addWidget(b)
            lv.addWidget(c)
            lv.addWidget(bt, 0, Qt.AlignmentFlag.AlignLeft)
            self.cartoes.append(w)
        self._colunas = 0
        self._refluir()
        v.addLayout(g)
        from ..calibracao.medidas import locais_padrao
        locs = locais_padrao()
        v.addWidget(rotulo(("Lote medido encontrado: " + str(locs[0])) if locs else
                           "Lote medido não encontrado — abra a pasta ou o .zip na tela Calibração.", "hint"))
        v.addWidget(rotulo(f"Saídas (figuras, vídeos, células, espectros): {Path.home() / 'Documentos/Phareon/Pesquisa-SERS/simulacoes'}", "hint"))
        v.addStretch(1)

    def _refluir(self):
        n = 4 if self.width() >= 1300 else 2
        if n == self._colunas:
            return
        self._colunas = n
        for w in self.cartoes:
            self.grade.removeWidget(w)
        for i, w in enumerate(self.cartoes):
            self.grade.addWidget(w, i // n, i % n)

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self._refluir()


# ======================================================================= Materiais
class TelaMateriais(Tela):
    titulo = "Materiais"
    eyebrow = "constantes ópticas"
    descricao = "Índice complexo de cada material, com procedência e faixa medida. Fora da faixa o valor é extrapolado."

    def __init__(self, janela):
        super().__init__(janela)
        self.lista = QListWidget()
        for k in M._REG:
            m = M.obter(k)
            it = QListWidgetItem(f"{k}  ·  {m.categoria}{'' if m.medido else '  (estimativa)'}")
            it.setData(Qt.ItemDataRole.UserRole, k)
            self.lista.addItem(it)
        self.lista.setMinimumHeight(260)
        self.lista.currentItemChanged.connect(lambda *_: self.mostrar())
        self.lado.addWidget(self.lista)
        self.form = Formulario([P("lmin", "λ mínimo", 300.0, 150, 3000, unidade="nm"),
                                P("lmax", "λ máximo", 1000.0, 200, 5000, unidade="nm"),
                                P("grandeza", "mostrar", "n e k", opcoes=["n e k", "ε₁ e ε₂"]),
                                P("raio_kreibig", "raio p/ correção de tamanho (metais)", 0.0, 0, 500, unidade="nm",
                                  dica="0 = volume. Para metais aplica a correção de Kreibig (L_eff = 4a/3)."),
                                ])
        self.form.alterado.connect(self.mostrar)
        self.lado.addWidget(self.form)
        self.lado.addWidget(rotulo("Meio efetivo (sol-gel / vidro com partículas)", "eyebrow"))
        chaves = list(M._REG)
        self.form_me = Formulario([P("hosp", "hospedeiro", "SiO2", opcoes=chaves),
                                   P("incl", "inclusão", "ar", opcoes=chaves),
                                   P("f", "fração da inclusão", 0.3, 0, 1, 0.05),
                                   P("modelo", "modelo", "bruggeman", opcoes=["bruggeman", "maxwell-garnett", "looyenga"])])
        self.lado.addWidget(self.form_me)
        self.lado.addWidget(botao("registrar meio efetivo", "ghost", self.registrar_me))
        self.lado.addWidget(botao("importar n,k medido (CSV/TXT)…", "ghost", self.importar))
        self.lado.addStretch(1)
        self.fig = PainelFigura()
        self.corpo.addWidget(self.fig, 1)
        self.notas = CaixaNotas(altura=110)
        self.corpo.addWidget(self.notas)
        self.lista.setCurrentRow(0)

    def chave(self):
        it = self.lista.currentItem()
        return it.data(Qt.ItemDataRole.UserRole) if it else "Au"

    def mostrar(self):
        k = self.chave()
        m = M.obter(k)
        v = self.form.valores()
        if v["raio_kreibig"] > 0 and m.categoria == "metal":
            m = M.com_tamanho(k, v["raio_kreibig"])
        lam = np.linspace(v["lmin"], v["lmax"], 400)
        nk = m.nk(lam)

        def d(fig):
            fig.clear()
            ax = fig.add_subplot(111)
            if v["grandeza"] == "n e k":
                ax.plot(lam, nk.real, label="n")
                ax.plot(lam, nk.imag, label="k")
            else:
                e = nk ** 2
                ax.plot(lam, e.real, label="ε₁")
                ax.plot(lam, e.imag, label="ε₂")
            f0, f1 = m.faixa_nm
            ax.axvspan(max(f0, lam[0]), min(f1, lam[-1]), color=fig.get_facecolor(), alpha=0)
            if f0 > lam[0]:
                ax.axvspan(lam[0], f0, alpha=0.08, color="gray")
            if f1 < lam[-1]:
                ax.axvspan(f1, lam[-1], alpha=0.08, color="gray")
            ax.set_xlabel("λ (nm)")
            ax.set_title(m.nome)
            ax.legend()
            fig.tight_layout()
        self.fig.desenhar(d)
        self.notas.setPlainText(f"Fonte: {m.fonte}\nFaixa medida: {m.faixa_nm[0]:.0f}–{m.faixa_nm[1]:.0f} nm · "
                                f"{'medido' if m.medido else 'ESTIMATIVA'}\n{m.notas}\n"
                                f"n(532) = {complex(m.nk(532)):.4f}   n(633) = {complex(m.nk(633)):.4f}   "
                                f"n(785) = {complex(m.nk(785)):.4f}")

    def registrar_me(self):
        v = self.form_me.valores()
        chave = f"{v['modelo'][:4]}:{v['hosp']}+{v['f']:.2f}{v['incl']}"
        M.registrar(chave, lambda v=v: M.MeioEfetivo(f"{v['hosp']} + {v['f']:.0%} {v['incl']} ({v['modelo']})",
                                                     M.obter(v['hosp']), M.obter(v['incl']), v['f'], v['modelo']))
        it = QListWidgetItem(f"{chave}  ·  meio efetivo")
        it.setData(Qt.ItemDataRole.UserRole, chave)
        self.lista.addItem(it)
        self.lista.setCurrentItem(it)

    def importar(self):
        p, _ = QFileDialog.getOpenFileName(self, "n,k medido", str(Path.home()), "Dados (*.csv *.txt *.dat)")
        if not p:
            return
        m = M.de_arquivo_usuario(p)
        chave = "usuario:" + Path(p).stem
        M.registrar(chave, lambda m=m: m)
        it = QListWidgetItem(f"{chave}  ·  medido (usuário)")
        it.setData(Qt.ItemDataRole.UserRole, chave)
        self.lista.addItem(it)
        self.lista.setCurrentItem(it)


# ======================================================================= Célula
GERADORES = {
    "Vidro com metal nucleado (rotas A/B)": (G.vidro_nucleado, [
        P("Lxy", "lado da célula", 400.0, 50, 3000, unidade="nm"), P("profundidade", "profundidade", 150.0, 10, 2000, unidade="nm"),
        P("raio_medio", "raio médio", 15.0, 1, 200, unidade="nm"), P("sigma_g", "σ geométrico", 1.3, 1.0, 3.0, 0.05),
        P("fracao_vol", "fração volumétrica de metal", 3e-3, log=True), P("ataque_nm", "ataque químico", 0.0, 0, 200, unidade="nm"),
        P("frac_ancoragem", "fração ancorada mínima", 0.5, 0, 1, 0.05), P("metal", "metal", "Ag", opcoes=["Ag", "Au", "Cu"]),
        P("vidro", "vidro", "TGZ", opcoes=["TGZ", "SiO2", "BK7", "soda-cal", "fosfato", "GeO2"]),
        P("meio_superior", "meio acima", "ar", opcoes=["ar", "agua", "etanol"]), P("semente", "semente", 1, 0, 10 ** 6)]),
    "Coloide ancorado por RSA (rota C)": (G.coloide_ancorado, [
        P("L", "lado da célula", 1000.0, 100, 5000, unidade="nm"), P("raio_medio", "raio médio", 30.0, 2, 200, unidade="nm"),
        P("sigma_g", "σ geométrico", 1.1, 1.0, 2.0, 0.02), P("cobertura_alvo", "cobertura", 0.2, 0.01, 0.54, 0.01),
        P("metal", "metal", "Au", opcoes=["Au", "Ag"]), P("substrato", "substrato", "TGZ", opcoes=["TGZ", "SiO2", "BK7", "soda-cal"]),
        P("meio", "meio", "ar", opcoes=["ar", "agua"]), P("espessura_silano", "silano", 1.0, 0, 10, unidade="nm"),
        P("semente", "semente", 2, 0, 10 ** 6)]),
    "Rede litográfica": (G.rede, [
        P("periodo", "período", 150.0, 20, 2000, unidade="nm"), P("raio", "raio", 40.0, 2, 500, unidade="nm"),
        P("tipo", "rede", "quadrada", opcoes=["quadrada", "hexagonal"]), P("metal", "metal", "Ag", opcoes=["Ag", "Au"]),
        P("substrato", "substrato", "BK7", opcoes=["BK7", "SiO2", "TGZ"]), P("meio", "meio", "ar", opcoes=["ar", "agua"])]),
    "Sol-gel poroso com NPs": (G.solgel_poroso, [
        P("L", "lado", 300.0, 50, 2000, unidade="nm"), P("espessura", "espessura do filme", 150.0, 10, 2000, unidade="nm"),
        P("porosidade", "porosidade", 0.3, 0, 0.8, 0.05), P("raio_np", "raio das NPs", 10.0, 1, 100, unidade="nm"),
        P("fracao_np", "fração de NPs", 0.01, log=True), P("matriz", "matriz", "SiO2", opcoes=["SiO2", "TiO2", "ZrO2"]),
        P("metal", "metal", "Ag", opcoes=["Ag", "Au"]), P("semente", "semente", 3, 0, 10 ** 6)]),
    "Polímero com NPs": (G.polimero_com_np, [
        P("L", "lado", 300.0, 50, 2000, unidade="nm"), P("espessura", "espessura", 200.0, 10, 5000, unidade="nm"),
        P("polimero", "polímero", "PMMA", opcoes=["PMMA", "PS", "PC", "PDMS", "PVA"]), P("metal", "metal", "Ag", opcoes=["Ag", "Au"]),
        P("raio", "raio", 15.0, 1, 200, unidade="nm"), P("fracao_vol", "fração", 5e-3, log=True),
        P("perfil", "perfil", "uniforme", opcoes=["uniforme", "superficie"]), P("segregacao_nm", "segregação", 20.0, 1, 500, unidade="nm"),
        P("semente", "semente", 4, 0, 10 ** 6)]),
    "Nanotag (núcleo + repórter + casca)": (G.nanotag, [
        P("raio_nucleo", "raio do núcleo", 30.0, 2, 200, unidade="nm"), P("metal", "metal", "Au", opcoes=["Au", "Ag"]),
        P("repórter_nm", "camada do repórter", 1.0, 0.2, 5, unidade="nm"), P("casca_nm", "casca", 10.0, 0, 100, unidade="nm"),
        P("casca", "material da casca", "silica-casca", opcoes=["silica-casca", "TiO2", "PVA"]),
        P("meio", "meio", "citoplasma", opcoes=["citoplasma", "agua", "PBS"])]),
    "Agregado de nanotags": (G.agregado_tags, [
        P("n", "número de tags", 2, 2, 8), P("raio_nucleo", "raio do núcleo", 30.0, 2, 200, unidade="nm"),
        P("casca_nm", "casca", 10.0, 0, 100, unidade="nm"), P("metal", "metal", "Au", opcoes=["Au", "Ag"])]),
    "Dímero": (G.dimero, [P("raio", "raio", 30.0, 2, 200, unidade="nm"), P("gap", "gap", 2.0, 0.3, 200, unidade="nm"),
                          P("metal", "metal", "Au", opcoes=["Au", "Ag", "Cu"]), P("meio", "meio", "agua", opcoes=["agua", "ar", "citoplasma"])]),
    "Nanoestrela": (G.estrela, [P("raio_nucleo", "raio do núcleo", 20.0, 2, 200, unidade="nm"), P("n_pontas", "pontas", 12, 1, 60),
                                P("comprimento", "comprimento da ponta", 15.0, 1, 200, unidade="nm"),
                                P("raio_base", "raio da base", 6.0, 0.5, 50, unidade="nm"), P("raio_ponta", "raio da ponta", 1.5, 0.3, 20, unidade="nm"),
                                P("metal", "metal", "Au", opcoes=["Au", "Ag"])]),
}


class TelaCelula(Tela):
    titulo = "Célula unitária"
    eyebrow = "geometria"
    descricao = "Gera a geometria com base física (nucleação, RSA, percolação), mostra em 3-D e em corte, e exporta."

    def __init__(self, janela):
        super().__init__(janela)
        self.tipo = QComboBox()
        self.tipo.addItems(list(GERADORES))
        self.tipo.currentIndexChanged.connect(self.trocar_tipo)
        self.lado.addWidget(self.tipo)
        self.caixa_form = QVBoxLayout()
        self.lado.addLayout(self.caixa_form)
        self.form = None
        self.lado.addWidget(botao("gerar célula", "primary", self.gerar))
        h = QHBoxLayout()
        for txt, fn in (("JSON", self.exp_json), ("CSV", self.exp_csv), ("STL", self.exp_stl), ("DDSCAT", self.exp_dd)):
            h.addWidget(botao(txt, "small", fn))
        self.lado.addWidget(rotulo("exportar", "eyebrow"))
        self.lado.addLayout(h)
        self.lado.addWidget(botao("abrir célula JSON…", "ghost", self.abrir))
        self.lado.addWidget(botao("vídeo: girar a célula 360°", "ghost", self.video))
        self.lado.addStretch(1)
        self.abas = QTabWidget()
        self.fig3d = PainelFigura(tamanho=(7, 6))
        self.figcorte = PainelFigura()
        self.abas.addTab(self.fig3d, "3-D")
        self.abas.addTab(self.figcorte, "corte xz")
        self.corpo.addWidget(self.abas, 1)
        self.tab = TabelaValores()
        self.tab.setMaximumHeight(170)
        self.corpo.addWidget(self.tab)
        self.trocar_tipo()

    def trocar_tipo(self):
        if self.form:
            self.form.setParent(None)
        fn, esp = GERADORES[self.tipo.currentText()]
        self.form = Formulario(esp)
        self.caixa_form.addWidget(self.form)

    def gerar(self):
        fn, _ = GERADORES[self.tipo.currentText()]
        v = self.form.valores()
        self.status("gerando célula…")
        Execucao(fn, self._pronto, lambda tb: erro_dialogo(self, tb), self.barra, **v)

    def _pronto(self, r):
        cel, est = r
        self.janela.celula = cel
        self.fig3d.desenhar(lambda fig: Gr.celula_3d(fig, cel))
        self.figcorte.desenhar(lambda fig: Gr.corte_celula(fig, cel))
        resumo = {"objetos": len(cel.objetos), "camadas": ", ".join(c.material for c in cel.camadas) or "—",
                  "tamanho (nm)": cel.tamanho, "periódica": cel.periodico}
        for k, v in est.items():
            if isinstance(v, np.ndarray):
                if len(v):
                    resumo[k + " (mediana)"] = float(np.median(v))
            else:
                resumo[k] = v
        self.tab.preencher(resumo)
        self.status(cel.descricao)

    def _cel(self):
        if self.janela.celula is None:
            self.status("gere uma célula primeiro")
        return self.janela.celula

    def exp_json(self):
        c = self._cel()
        p = c and pedir_caminho_saida(self, "celula.json", "JSON (*.json)")
        if p:
            c.salvar_json(p)
            self.status(f"salvo: {p}")

    def exp_csv(self):
        c = self._cel()
        p = c and pedir_caminho_saida(self, "celula.csv", "CSV (*.csv)")
        if p:
            c.exportar_csv(p)
            self.status(f"salvo: {p}")

    def exp_stl(self):
        c = self._cel()
        p = c and pedir_caminho_saida(self, "celula.stl", "STL (*.stl)")
        if p:
            n = c.exportar_stl(p)
            self.status(f"salvo: {p} ({n} triângulos; unidades em nm — importar no COMSOL com escala 1e-9)")

    def exp_dd(self):
        c = self._cel()
        p = c and pedir_caminho_saida(self, "shape.dat", "DDSCAT (*.dat)")
        if p:
            n = c.exportar_ddscat(p, 1.0)
            self.status(f"salvo: {p} ({n} dipolos, d = 1 nm)")

    def abrir(self):
        p, _ = QFileDialog.getOpenFileName(self, "Célula", str(Path.home()), "JSON (*.json)")
        if p:
            self._pronto((Celula.ler_json(p), {}))

    def video(self):
        c = self._cel()
        p = c and pedir_caminho_saida(self, "celula_360.mp4", "Vídeo (*.mp4 *.webm *.gif)")
        if p:
            self.status("renderizando vídeo…")
            Execucao(V.rotacao_3d, lambda r: self.status(f"vídeo: {r}"), lambda tb: erro_dialogo(self, tb), self.barra,
                     caminho=p, desenhar_3d=lambda fig, elev, azim: Gr.celula_3d(fig, c, elev=elev, azim=azim),
                     n_quadros=72, tema=theme.current())


# ======================================================================= Solvers
class TelaSolvers(Tela):
    titulo = "Solvers"
    eyebrow = "eletromagnetismo"
    descricao = ("Escolha o motor. Mie: esferas e cascas, exato. Dímero: esferas num eixo, exato (gaps de ~1 nm). "
                 "DDA: forma arbitrária da célula atual. FDFD 2-D: corte da célula com contorno periódico e PML. "
                 "Filmes: matriz de transferência. FDTD: pulso no tempo.")

    MOTORES = {
        "Mie — esfera/multicamada": [P("raio", "raio do núcleo", 30.0, 0.5, 2000, unidade="nm"),
                                     P("material", "núcleo", "Au", opcoes=list(M._REG)),
                                     P("casca_nm", "casca", 0.0, 0, 500, unidade="nm"),
                                     P("casca_mat", "material da casca", "silica-casca", opcoes=list(M._REG)),
                                     P("meio", "meio", "agua", opcoes=list(M._REG)),
                                     P("kreibig", "correção de tamanho", True),
                                     P("lam", "λ do mapa / laser", 532.0, 200, 2000, unidade="nm"),
                                     P("shift", "deslocamento Raman", 1363.0, 0, 4000, unidade="cm⁻¹"),
                                     P("lmin", "espectro de", 350.0, 200, 2000, unidade="nm"),
                                     P("lmax", "até", 900.0, 250, 3000, unidade="nm")],
        "Dímero exato (multiesfera)": [P("raio", "raio", 30.0, 1, 200, unidade="nm"), P("material", "metal", "Au", opcoes=["Au", "Ag", "Cu", "Al"]),
                                       P("gap", "gap", 2.0, 0.3, 300, unidade="nm"), P("meio", "meio", "agua", opcoes=list(M._REG)),
                                       P("lam", "λ do laser", 633.0, 300, 2000, unidade="nm"),
                                       P("shift", "deslocamento Raman", 1077.0, 0, 4000, unidade="cm⁻¹"),
                                       P("pol", "polarização", "ao longo do eixo", opcoes=["ao longo do eixo", "perpendicular"])],
        "DDA — célula atual": [P("d", "passo da rede", 2.0, 0.25, 20, unidade="nm"), P("meio", "meio", "agua", opcoes=list(M._REG)),
                               P("lam", "λ", 600.0, 200, 2000, unidade="nm"),
                               P("substrato", "substrato (imagem)", "nenhum", opcoes=["nenhum"] + list(M._REG)),
                               P("richardson", "extrapolar d → 0 (2 corridas)", False)],
        "FDFD 2-D — corte da célula atual": [P("dx", "passo", 2.0, 0.25, 20, unidade="nm"), P("lam", "λ do laser", 532.0, 200, 2000, unidade="nm"),
                                             P("shift", "deslocamento Raman", 1363.0, 0, 4000, unidade="cm⁻¹"),
                                             P("pol", "polarização", "TM", opcoes=["TM", "TE"]),
                                             P("margem", "margem em z", 150.0, 40, 2000, unidade="nm")],
        "Filmes — matriz de transferência": [P("topo", "meio de incidência", "ar", opcoes=list(M._REG)),
                                             P("camadas", "camadas (material:espessura, …)", "TiO2:80, SiO2:100"),
                                             P("fundo", "substrato", "BK7", opcoes=list(M._REG)),
                                             P("angulo", "ângulo", 0.0, 0, 89, unidade="°"), P("lam", "λ do perfil", 532.0, 200, 3000, unidade="nm")],
        "FDTD 2-D — pulso": [P("forma", "estrutura", "cilindro", opcoes=["cilindro", "dímero de cilindros"]),
                             P("raio", "raio", 20.0, 2, 200, unidade="nm"), P("gap", "gap (dímero)", 5.0, 1, 100, unidade="nm"),
                             P("material", "metal", "Ag", opcoes=["Ag", "Au", "Cu"]), P("dx", "passo", 2.0, 0.5, 10, unidade="nm"),
                             P("lam0", "λ central do pulso", 450.0, 250, 1500, unidade="nm"),
                             P("banda", "largura de banda", 300.0, 20, 1000, unidade="nm"), P("tmax", "duração", 40.0, 5, 300, unidade="fs"),
                             P("quadros", "quadros", 60, 10, 400)],
    }

    def __init__(self, janela):
        super().__init__(janela)
        self.motor = QComboBox()
        self.motor.addItems(list(self.MOTORES))
        self.motor.currentIndexChanged.connect(self.trocar)
        self.lado.addWidget(self.motor)
        self.caixa = QVBoxLayout()
        self.lado.addLayout(self.caixa)
        self.form = None
        self.lado.addWidget(botao("rodar", "primary", self.rodar))
        self.lado.addWidget(botao("vídeo da simulação", "ghost", self.video))
        self.lado.addWidget(botao("salvar figura", "ghost", self.salvar_fig))
        self.lado.addStretch(1)
        self.abas = QTabWidget()
        self.f1, self.f2, self.f3 = PainelFigura(), PainelFigura(), PainelFigura(tamanho=(6, 6))
        self.abas.addTab(self.f1, "espectro")
        self.abas.addTab(self.f2, "campo")
        self.abas.addTab(self.f3, "superfície / 3-D")
        self.corpo.addWidget(self.abas, 1)
        h = QHBoxLayout()
        self.tab = TabelaValores()
        self.notas = CaixaNotas(altura=150)
        h.addWidget(self.tab, 1)
        h.addWidget(self.notas, 1)
        w = QWidget()
        w.setLayout(h)
        w.setMaximumHeight(170)
        self.corpo.addWidget(w)
        self.ultimo = None
        self.trocar()

    def trocar(self):
        if self.form:
            self.form.setParent(None)
        self.form = Formulario(self.MOTORES[self.motor.currentText()])
        self.caixa.addWidget(self.form)

    def rodar(self):
        m = self.motor.currentText()
        v = self.form.valores()
        from . import calculos as C
        fn = {"Mie": C.rodar_mie, "Dím": C.rodar_dimero, "DDA": C.rodar_dda, "FDF": C.rodar_fdfd,
              "Fil": C.rodar_tmm, "FDT": C.rodar_fdtd}[m[:3]]
        if m.startswith(("DDA", "FDFD")):
            if self.janela.celula is None:
                self.status("gere uma célula na tela Célula unitária primeiro")
                return
            v["celula"] = self.janela.celula
        self.status(f"rodando {m}…")
        Execucao(fn, self.mostrar, lambda tb: erro_dialogo(self, tb), self.barra, **v)

    def mostrar(self, r):
        self.ultimo = r
        for fig, chave in ((self.f1, "espectro"), (self.f2, "campo"), (self.f3, "superficie")):
            if r.get(chave):
                fig.desenhar(r[chave])
        self.tab.preencher(r.get("valores", {}))
        self.notas.mostrar(r.get("avisos", []), r.get("ressalvas", []))
        self.abas.setCurrentIndex(1 if r.get("campo") else 0)
        self.status("pronto")

    def salvar_fig(self):
        p = pedir_caminho_saida(self, "figura.png", "Imagem (*.png *.pdf *.svg)")
        if p:
            [self.f1, self.f2, self.f3][self.abas.currentIndex()].salvar(p)

    def video(self):
        r = self.ultimo
        if not r or not r.get("video"):
            self.status("rode uma simulação com campo (Mie, dímero, FDFD ou FDTD) antes")
            return
        p = pedir_caminho_saida(self, "simulacao.mp4", "Vídeo (*.mp4 *.webm *.gif)")
        if p:
            self.status("renderizando vídeo…")
            Execucao(r["video"], lambda x: self.status(f"vídeo: {x}"), lambda tb: erro_dialogo(self, tb), self.barra,
                     caminho=p, tema=theme.current())
