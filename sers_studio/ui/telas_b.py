"""Telas: Dispositivos, Tempo (com vídeos), Espectrômetro virtual."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox, QFileDialog, QHBoxLayout, QSlider, QTabWidget, QVBoxLayout, QWidget

from ..dispositivos import filmes, nanotag, vidro
from ..espectros import biblioteca as bib
from ..espectros import instrumento as I
from ..espectros import processamento as pr
from ..espectros import sintese as S
from ..fisica import dinamica as D
from ..fisica import materiais as M
from ..viz import graficos as Gr
from ..viz import video as V
from .comum import (P, CaixaNotas, Execucao, Formulario, PainelFigura, TabelaValores, Tela, botao, erro_dialogo,
                    pedir_caminho_saida, rotulo)
from . import theme

VIDROS = ["TGZ", "SiO2", "BK7", "soda-cal", "fosfato", "GeO2"]
MOLS = list(bib.MOLECULAS)

DISPOSITIVOS = {
    "Rota A/B — vidro com metal nucleado": (vidro.vidro_nucleado, [
        P("metal", "metal", "Ag", opcoes=["Ag", "Au", "Cu"]), P("vidro", "vidro", "TGZ", opcoes=VIDROS),
        P("meio_superior", "meio acima", "ar", opcoes=["ar", "agua", "etanol"]),
        P("raio_medio", "raio médio", 15.0, 1, 200, unidade="nm"), P("sigma_g", "σ geométrico", 1.3, 1, 3, 0.05),
        P("fracao_vol", "fração volumétrica reduzida", 1e-5, log=True,
          dica="Restrinja pelo UV-Vis: o cupom precisa ser transparente fora da LSPR."),
        P("ataque_nm", "ataque químico", 0.0, 0, 200, unidade="nm"), P("frac_ancoragem", "fração ancorada mínima", 0.5, 0, 1, 0.05),
        P("laser_nm", "laser", 532.0, 300, 1100, unidade="nm"), P("shift_cm", "banda", 1363.0, 100, 3500, unidade="cm⁻¹"),
        P("espessura_cupom_mm", "espessura do cupom (UV-Vis)", 2.0, 0.01, 20, unidade="mm")]),
    "Rota B — curva EF × ataque": (vidro.curva_ataque, [
        P("metal", "metal", "Ag", opcoes=["Ag", "Au"]), P("vidro", "vidro", "TGZ", opcoes=VIDROS),
        P("raio_medio", "raio médio", 15.0, 1, 200, unidade="nm"), P("sigma_g", "σ geométrico", 1.3, 1, 3, 0.05),
        P("fracao_vol", "fração volumétrica", 1e-5, log=True), P("laser_nm", "laser", 532.0, 300, 1100, unidade="nm"),
        P("shift_cm", "banda", 1363.0, 100, 3500, unidade="cm⁻¹")]),
    "Rota C — coloide ancorado": (vidro.coloide_ancorado, [
        P("metal", "metal", "Au", opcoes=["Au", "Ag"]), P("raio_medio", "raio médio", 30.0, 2, 200, unidade="nm"),
        P("sigma_g", "σ geométrico", 1.08, 1, 2, 0.02), P("cobertura", "cobertura", 0.15, 0.01, 0.54, 0.01),
        P("substrato", "substrato", "TGZ", opcoes=VIDROS), P("meio", "meio", "ar", opcoes=["ar", "agua"]),
        P("laser_nm", "laser", 785.0, 300, 1100, unidade="nm"), P("shift_cm", "banda", 1077.0, 100, 3500, unidade="cm⁻¹"),
        P("semente", "semente", 2, 0, 10 ** 6)]),
    "Polímero com nanopartículas": (filmes.polimero, [
        P("polimero", "polímero", "PMMA", opcoes=["PMMA", "PS", "PC", "PDMS", "PVA"]), P("metal", "metal", "Ag", opcoes=["Ag", "Au"]),
        P("raio_medio", "raio médio", 15.0, 1, 200, unidade="nm"), P("fracao_vol", "fração", 1e-3, log=True),
        P("espessura", "espessura", 200.0, 10, 5000, unidade="nm"), P("perfil", "perfil", "superficie", opcoes=["superficie", "uniforme"]),
        P("segregacao_nm", "segregação", 15.0, 1, 500, unidade="nm"), P("penetracao_nm", "penetração do analito", 0.0, 0, 500, unidade="nm"),
        P("laser_nm", "laser", 785.0, 300, 1100, unidade="nm"), P("shift_cm", "banda", 1077.0, 100, 3500, unidade="cm⁻¹")]),
    "Sol-gel poroso": (filmes.solgel, [
        P("matriz", "matriz", "SiO2", opcoes=["SiO2", "TiO2", "ZrO2"]), P("porosidade", "porosidade", 0.35, 0, 0.8, 0.05),
        P("solvente", "solvente nos poros", "agua", opcoes=["agua", "ar", "etanol"]), P("metal", "metal", "Ag", opcoes=["Ag", "Au"]),
        P("raio_medio", "raio médio", 10.0, 1, 100, unidade="nm"), P("fracao_vol", "fração de metal", 5e-3, log=True),
        P("espessura", "espessura", 150.0, 10, 3000, unidade="nm"), P("laser_nm", "laser", 532.0, 300, 1100, unidade="nm"),
        P("shift_cm", "banda", 1077.0, 100, 3500, unidade="cm⁻¹")]),
    "Nanotag SERS": (nanotag.nanotag, [
        P("metal", "núcleo", "Au", opcoes=["Au", "Ag"]), P("raio_nucleo", "raio do núcleo", 30.0, 2, 200, unidade="nm"),
        P("sigma_g", "σ do lote", 1.08, 1, 2, 0.01), P("reporter", "repórter", "4-MBA", opcoes=MOLS),
        P("casca_nm", "casca", 10.0, 0, 100, unidade="nm"), P("casca", "material da casca", "silica-casca", opcoes=["silica-casca", "TiO2", "PVA"]),
        P("meio", "meio", "citoplasma", opcoes=["citoplasma", "agua", "PBS"]), P("laser_nm", "laser", 785.0, 400, 1100, unidade="nm"),
        P("fracao_dimeros", "fração de dímeros", 0.05, 0, 1, 0.01)]),
    "Leitor de poucos canais": (nanotag.leitor, [
        P("reporters", "repórteres (vírgula)", "MGITC, DTNB, 4-MPy"), P("laser_nm", "laser", 785.0, 400, 1100, unidade="nm"),
        P("ruido_relativo", "ruído por canal", 0.05, 0.001, 1, 0.01)]),
}


class TelaDispositivos(Tela):
    titulo = "Dispositivos"
    eyebrow = "modelos de substrato e de tag"
    descricao = "Combina geometria, materiais e campo calculado num número que se mede: EF do substrato, brilho por tag, κ do leitor."

    def __init__(self, janela):
        super().__init__(janela)
        self.tipo = QComboBox()
        self.tipo.addItems(list(DISPOSITIVOS))
        self.tipo.currentIndexChanged.connect(self.trocar)
        self.lado.addWidget(self.tipo)
        self.caixa = QVBoxLayout()
        self.lado.addLayout(self.caixa)
        self.form = None
        self.lado.addWidget(botao("calcular", "primary", self.rodar))
        self.lado.addWidget(botao("mandar a célula para a tela Célula", "ghost", self.para_celula))
        self.lado.addWidget(botao("salvar figura", "ghost", lambda: self._salvar()))
        self.lado.addStretch(1)
        self.fig = PainelFigura()
        self.corpo.addWidget(self.fig, 1)
        h = QHBoxLayout()
        self.tab = TabelaValores()
        self.notas = CaixaNotas(altura=190)
        h.addWidget(self.tab, 1)
        h.addWidget(self.notas, 1)
        w = QWidget()
        w.setLayout(h)
        w.setMaximumHeight(200)
        self.corpo.addWidget(w)
        self.res = None
        self.trocar()

    def trocar(self):
        if self.form:
            self.form.setParent(None)
        self.form = Formulario(DISPOSITIVOS[self.tipo.currentText()][1])
        self.caixa.addWidget(self.form)

    def rodar(self):
        fn, _ = DISPOSITIVOS[self.tipo.currentText()]
        v = self.form.valores()
        if "reporters" in v:
            v["reporters"] = tuple(x.strip() for x in str(v["reporters"]).split(",") if x.strip())
        self.status("calculando…")
        Execucao(fn, self.mostrar, lambda tb: erro_dialogo(self, tb), self.barra, **v)

    def mostrar(self, res):
        self.res = res
        self.janela.resultados[res.nome] = res
        if "matriz" in res.parametros:
            A = np.array(res.parametros["matriz"])
            rep = res.parametros["reporters"]

            def d(fig):
                fig.clear()
                ax1 = fig.add_subplot(121)
                x, y, lx, ly = res.curvas["número de condição"]
                ax1.plot(x, y)
                ax2 = ax1.twinx()
                x2, y2, *_ = res.curvas["sinal retido"]
                ax2.plot(x2, y2, ls="--", color=Gr.estilo.paleta()["ink-dim"])
                ax2.set_ylabel("% do sinal no canal próprio")
                ax1.set_xlabel(lx)
                ax1.set_ylabel(ly)
                ax1.set_title("compromisso de largura do filtro")
                ax = fig.add_subplot(122)
                im = ax.imshow(A, cmap="phareon_seq", vmin=0, vmax=1)
                ax.set_xticks(range(len(rep)))
                ax.set_xticklabels(rep, rotation=30)
                ax.set_yticks(range(len(rep)))
                ax.set_yticklabels(rep)
                for i in range(len(rep)):
                    for j in range(len(rep)):
                        ax.text(j, i, f"{A[i, j]:.2f}", ha="center", va="center", fontsize=8)
                ax.set_title("matriz de canais (repórter → canal)")
                ax.grid(False)
                fig.tight_layout()
            self.fig.desenhar(d)
        else:
            self.fig.desenhar(lambda fig: Gr.resultado(fig, res))
        self.tab.preencher(res.valores)
        self.notas.mostrar(res.avisos, res.ressalvas)
        self.status(res.nome)

    def para_celula(self):
        if self.res is not None and self.res.celula is not None:
            self.janela.celula = self.res.celula
            self.janela.ir(2)
            self.janela.telas[2]._pronto((self.res.celula, {}))

    def _salvar(self):
        p = pedir_caminho_saida(self, "dispositivo.png", "Imagem (*.png *.pdf *.svg)")
        if p:
            self.fig.salvar(p)


# ======================================================================= Tempo
PROCESSOS = {
    "Estabilidade: manchamento / contaminação (dias)": [
        P("metal", "metal", "Ag", opcoes=["Ag", "Au"]), P("raio", "raio", 15.0, 1, 200, unidade="nm"),
        P("n_ef", "índice efetivo em volta", 1.5, 1, 2.5, 0.05), P("laser_nm", "laser", 532.0, 300, 1100, unidade="nm"),
        P("taxa_1dia", "Ag₂S em 1 dia", 0.45, 0.01, 5, 0.05, unidade="nm"), P("expoente", "expoente da lei", 0.75, 0.3, 1.2, 0.05),
        P("protegida", "partícula enterrada (rota A)", False)],
    "Tratamento térmico: crescimento de Ostwald (horas)": [
        P("metal", "metal", "Ag", opcoes=["Ag", "Au"]), P("vidro", "vidro", "TGZ", opcoes=VIDROS),
        P("r0_nm", "raio inicial", 2.0, 0.5, 20, unidade="nm"), P("K_nm3_h", "constante K", 500.0, 1, 1e6, unidade="nm³/h", log=True),
        P("fracao_vol", "fração de metal", 1e-5, log=True), P("laser_nm", "laser", 532.0, 300, 1100, unidade="nm"),
        P("t_max", "duração", 24.0, 1, 500, unidade="h")],
    "Laser: aquecimento e fotodegradação (s)": [
        P("metal", "metal", "Ag", opcoes=["Ag", "Au"]), P("raio_nm", "raio", 15.0, 1, 200, unidade="nm"),
        P("meio", "meio", "TGZ", opcoes=["TGZ", "SiO2", "BK7", "agua", "PMMA", "PDMS"]), P("laser_nm", "laser", 532.0, 300, 1100, unidade="nm"),
        P("potencia_mW", "potência na amostra", 1.0, 0.001, 500, unidade="mW"), P("diametro_spot_um", "diâmetro do spot", 1.0, 0.3, 200, unidade="µm"),
        P("densidade_por_um2", "partículas por µm²", 10.0, 0, 1e4), P("phi_b", "rendimento de fotodegradação", 1e-7, log=True),
        P("t_max", "tempo de exposição", 10.0, 0.01, 1000, unidade="s")],
    "Nanotags: cinética de ligação (min)": [
        P("C_pM", "concentração de tags", 100.0, 1, 1e5, unidade="pM"), P("Kd_nM", "K_d efetivo", 1.0, 0.001, 1000, unidade="nM"),
        P("kon", "k_on", 3e5, unidade="M⁻¹s⁻¹", log=True), P("t_max", "incubação", 240.0, 1, 5000, unidade="min")],
    "FDTD: pulso acendendo a ressonância": [
        P("forma", "estrutura", "dímero de cilindros", opcoes=["cilindro", "dímero de cilindros"]),
        P("raio", "raio", 20.0, 2, 100, unidade="nm"), P("gap", "gap", 5.0, 1, 50, unidade="nm"),
        P("material", "metal", "Ag", opcoes=["Ag", "Au"]), P("dx", "passo", 2.0, 0.5, 10, unidade="nm"),
        P("lam0", "λ central", 450.0, 250, 1200, unidade="nm"), P("banda", "banda", 300.0, 20, 800, unidade="nm"),
        P("tmax", "duração", 40.0, 5, 300, unidade="fs"), P("quadros", "quadros", 80, 10, 400)],
}


def _tempo_estabilidade(metal, raio, n_ef, laser_nm, taxa_1dia, expoente, protegida, progresso=None):
    r = vidro.estabilidade(metal=metal, raio=raio, n_ef=n_ef, laser_nm=laser_nm, taxa_1dia=taxa_1dia,
                           expoente=expoente, protegida=protegida)
    t, y, *_ = r.curvas["EF relativo"]
    _, s, *_ = r.curvas["camada (nm)"]
    return {"t": t, "series": {"EF(t)/EF(0)": y, "camada (nm)": s}, "rot_t": "tempo (dias)", "log_t": True,
            "valores": r.valores, "ressalvas": r.ressalvas, "marcas": [1, 7, 30, 90]}


def _tempo_ostwald(metal, vidro, r0_nm, K_nm3_h, fracao_vol, laser_nm, t_max, progresso=None):
    t = np.linspace(0, t_max, 25)
    ev = D.evolucao_tratamento(metal, vidro, r0_nm, K_nm3_h, fracao_vol, t, laser_nm)
    return {"t": t, "series": {"raio médio (nm)": ev["raio_medio_nm"], "pico LSPR (nm)": ev["pico_nm"],
                               "⟨EF⟩ em λ_laser": ev["EF_medio"]},
            "rot_t": "tempo de tratamento (h)", "log_t": False, "espectros": (ev["lam_nm"], ev["absorbancia"]),
            "valores": {"t de EF máximo (h)": float(t[np.argmax(ev["EF_medio"])]), "EF máximo": float(ev["EF_medio"].max()),
                        "raio em t_max (nm)": float(ev["raio_medio_nm"][-1])},
            "ressalvas": ["K e E_a do crescimento não medidos para o TGZ: ajuste K à posição da LSPR medida por UV-Vis "
                          "em dois ou três tempos (dinamica.ajustar_K).", "Distribuição LSW assintótica em todos os tempos."]}


def _tempo_laser(metal, raio_nm, meio, laser_nm, potencia_mW, diametro_spot_um, densidade_por_um2, phi_b, t_max, progresso=None):
    a = D.aquecimento(metal, raio_nm, meio, laser_nm, potencia_mW, diametro_spot_um, densidade_por_um2)
    T = 295 + a["dT_particula_K"] + a["dT_coletivo_K"]
    t = np.geomspace(1e-3, t_max, 80)
    f = D.fotodegradacao(t, potencia_mW, diametro_spot_um, laser_nm, phi_b=phi_b, T_local_K=T)
    return {"t": t, "series": {"corante restante": f["corante_restante"], "fração carbonizada": f["carbono"]},
            "rot_t": "tempo de exposição (s)", "log_t": True,
            "valores": {"intensidade (W/cm²)": a["I_W_cm2"], "ΔT por partícula (K)": a["dT_particula_K"],
                        "ΔT coletivo no spot (K)": a["dT_coletivo_K"], "T local (K)": T,
                        "taxa de fotodegradação (1/s)": f["k_bleach_s"], "taxa de carbonização (1/s)": f["k_carbono_s"],
                        "meia-vida do corante (s)": float(np.log(2) / max(f["k_bleach_s"] + f["k_carbono_s"], 1e-30))},
            "ressalvas": ["φ_b e a cinética de carbonização são parâmetros (ordem de grandeza): calibrar com 10 espectros "
                          "consecutivos no mesmo ponto (protocolo do relatório).",
                          "Aquecimento coletivo: modelo de disco quente (Govorov & Richardson 2007)."]}


def _tempo_ligacao(C_pM, Kd_nM, kon, t_max, progresso=None):
    from ..estatistica import analises as A
    t = np.linspace(0, t_max, 200)
    th = A.ocupacao_langmuir(C_pM * 1e-12, Kd_nM * 1e-9, t * 60, kon)
    tau = 1 / (kon * C_pM * 1e-12 + kon * Kd_nM * 1e-9) / 60
    return {"t": t, "series": {"ocupação θ": th}, "rot_t": "tempo (min)", "log_t": False,
            "valores": {"θ de equilíbrio": float(th[-1] / max(1 - np.exp(-t_max / tau), 1e-12)), "τ (min)": tau,
                        "t para 90% (min)": 2.303 * tau}, "ressalvas": ["Langmuir de 1ª ordem; avidez multivalente reduz K_d efetivo."]}


class TelaTempo(Tela):
    titulo = "Tempo"
    eyebrow = "simulações dinâmicas"
    descricao = "Processos que mudam o sinal: dias de prateleira, horas de forno, segundos de laser, minutos de incubação, femtossegundos de luz."

    def __init__(self, janela):
        super().__init__(janela)
        self.tipo = QComboBox()
        self.tipo.addItems(list(PROCESSOS))
        self.tipo.currentIndexChanged.connect(self.trocar)
        self.lado.addWidget(self.tipo)
        self.caixa = QVBoxLayout()
        self.lado.addLayout(self.caixa)
        self.form = None
        self.lado.addWidget(botao("simular", "primary", self.rodar))
        self.lado.addWidget(botao("gerar vídeo", "ghost", self.video))
        self.lado.addStretch(1)
        self.fig = PainelFigura()
        self.corpo.addWidget(self.fig, 1)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.valueChanged.connect(self._quadro)
        self.corpo.addWidget(self.slider)
        h = QHBoxLayout()
        self.tab = TabelaValores()
        self.notas = CaixaNotas(altura=150)
        h.addWidget(self.tab, 1)
        h.addWidget(self.notas, 1)
        w = QWidget()
        w.setLayout(h)
        w.setMaximumHeight(160)
        self.corpo.addWidget(w)
        self.r = None
        self.trocar()

    def trocar(self):
        if self.form:
            self.form.setParent(None)
        self.form = Formulario(PROCESSOS[self.tipo.currentText()])
        self.caixa.addWidget(self.form)

    def rodar(self):
        k = self.tipo.currentText()
        v = self.form.valores()
        if k.startswith("FDTD"):
            from .calculos import rodar_fdtd
            fn = rodar_fdtd
        else:
            fn = {"Est": _tempo_estabilidade, "Tra": _tempo_ostwald, "Las": _tempo_laser, "Nan": _tempo_ligacao}[k[:3]]
        self.status("simulando…")
        Execucao(fn, self.mostrar, lambda tb: erro_dialogo(self, tb), self.barra, **v)

    def mostrar(self, r):
        self.r = r
        if "quadros" not in str(r.get("valores", {})) and "t" in r:
            self.slider.setRange(0, len(r["t"]) - 1)
            self.slider.setValue(len(r["t"]) - 1)
        elif "video" in r:
            self.slider.setRange(0, 0)
            self.fig.desenhar(r["campo"])
        self.tab.preencher(r.get("valores", {}))
        self.notas.mostrar(r.get("avisos", []), r.get("ressalvas", []))
        self._quadro(self.slider.value())

    def _desenhar_estado(self, fig, i):
        r = self.r
        fig.clear()
        t = r["t"]
        series = r["series"]
        n = len(series) + (1 if "espectros" in r else 0)
        k = 1
        if "espectros" in r:
            lam, A = r["espectros"]
            ax = fig.add_subplot(1, n, k)
            for j in range(0, i + 1, max(1, len(t) // 8)):
                ax.plot(lam, A[j], color=Gr.estilo.paleta()["ink-faint"], lw=0.7)
            ax.plot(lam, A[i], color=Gr.estilo.paleta()["accent"])
            ax.set_xlabel("λ (nm)")
            ax.set_ylabel("absorbância")
            ax.set_title(f"t = {t[i]:.3g}")
            k += 1
        for nome, y in series.items():
            ax = fig.add_subplot(1, n, k)
            ax.plot(t, y, color=Gr.estilo.paleta()["ink-dim"], lw=1)
            ax.plot(t[:i + 1], y[:i + 1], color=Gr.estilo.paleta()["accent"])
            ax.plot([t[i]], [y[i]], "o", color=Gr.estilo.paleta()["accent"])
            for m in r.get("marcas", []):
                ax.axvline(m, color=Gr.estilo.paleta()["ink-faint"], lw=0.6, ls=":")
            if r.get("log_t"):
                ax.set_xscale("log")
            ax.set_xlabel(r["rot_t"])
            ax.set_title(nome)
            k += 1
        fig.tight_layout()

    def _quadro(self, i):
        if self.r is None or "t" not in self.r:
            return
        self.fig.desenhar(lambda fig, i=i: self._desenhar_estado(fig, i))

    def video(self):
        if self.r is None:
            self.status("simule primeiro")
            return
        p = pedir_caminho_saida(self, "processo.mp4", "Vídeo (*.mp4 *.webm *.gif)")
        if not p:
            return
        self.status("renderizando vídeo…")
        if "video" in self.r:
            Execucao(self.r["video"], lambda x: self.status(f"vídeo: {x}"), lambda tb: erro_dialogo(self, tb), self.barra,
                     caminho=p, tema=theme.current())
        else:
            n = len(self.r["t"])
            Execucao(V.gravar, lambda x: self.status(f"vídeo: {x}"), lambda tb: erro_dialogo(self, tb), self.barra,
                     caminho=p, desenhar=self._desenhar_estado, n_quadros=n, fps=8, tamanho=(10, 4.5),
                     tema=theme.current())


# ======================================================================= Espectrômetro virtual
class TelaEspectrometro(Tela):
    titulo = "Espectrômetro virtual"
    eyebrow = "o que o instrumento vai registrar"
    descricao = ("Compõe SERS/SERRS, fluorescência, fundo do substrato, luminescência e ruído do detector, no mesmo "
                 "formato .txt do lote fwraman — os scripts de análise do projeto leem sem mudança.")

    def __init__(self, janela):
        super().__init__(janela)
        self.form = Formulario([
            P("laser", "laser", 532.0, 300, 1100, unidade="nm"), P("potencia", "potência", 1.0, 0.001, 500, unidade="mW"),
            P("NA", "abertura numérica", 0.5, 0.05, 1.4, 0.05), P("detector", "detector", list(I.DETECTORES)[0], opcoes=list(I.DETECTORES)),
            P("tempo", "integração", 1.0, 0.001, 600, unidade="s"), P("acum", "acumulações", 1, 1, 1000),
            P("molecula", "molécula", "R6G", opcoes=MOLS), P("n_mol", "moléculas no foco", 1e6, log=True),
            P("EF", "EF por molécula", 300.0, log=True), P("sigma", "dσ/dΩ (vazio = biblioteca)", 0.0, log=True),
            P("fluor", "fluorescência (e⁻/s)", 3000.0, log=True), P("fluor_desvio", "desvio da emissão", 25.0, -50, 100, unidade="nm"),
            P("matriz", "fundo do substrato", "TGZ", opcoes=["nenhum"] + list(bib.MATRIZES)),
            P("fundo", "fundo do substrato (e⁻/s)", 300.0, log=True), P("lumin", "luminescência larga (e⁻/s)", 200.0, log=True),
            P("semente", "semente do ruído", 0, 0, 10 ** 6)])
        self.lado.addWidget(self.form)
        self.lado.addWidget(botao("sintetizar", "primary", self.rodar))
        self.lado.addWidget(botao("sobrepor espectro medido…", "ghost", self.sobrepor))
        self.lado.addWidget(botao("salvar .txt (formato do lote)", "ghost", self.salvar))
        self.lado.addWidget(rotulo("Série diluída virtual", "eyebrow"))
        self.form_serie = Formulario([P("concs", "concentrações (M, vírgula)", "1e-4, 1e-5, 1e-6, 1e-7, 1e-8"),
                                      P("pontos", "pontos por depósito", 9, 1, 100), P("ag", "rótulo Ag", 10, 0, 99)])
        self.lado.addWidget(self.form_serie)
        self.lado.addWidget(botao("gerar pasta de série diluída", "ghost", self.serie))
        self.lado.addStretch(1)
        self.fig = PainelFigura()
        self.corpo.addWidget(self.fig, 1)
        self.tab = TabelaValores()
        self.tab.setMaximumHeight(170)
        self.corpo.addWidget(self.tab)
        self.medido = None
        self.ultimo = None

    def _instr(self, v):
        return I.Instrumento(I.Laser(v["laser"], v["potencia"]), I.Objetiva(v["NA"]), detector=I.Detector(v["detector"]))

    def _sintetizar(self, v, n_mol=None, fluor=None, semente=None):
        ins = self._instr(v)
        eixo = I.eixo_espectrometro(v["laser"])
        mol = bib.molecula(v["molecula"])
        sigma = v["sigma"] if v["sigma"] > 0 else mol.sigma_ref
        if mol.absorcao:
            from ..fisica import raman
            l, a = raman.carregar_absorcao(mol.absorcao)
            sigma = sigma * raman.fator_ressonancia(l, a, mol.banda_principal, v["laser"], mol.lam_ref_nm)
        else:
            from ..fisica import raman
            sigma = sigma * raman.fator_nu4(mol.lam_ref_nm, v["laser"], mol.banda_principal)
        taxa = ins.taxa_sinal(n_mol if n_mol is not None else v["n_mol"], sigma, v["EF"], mol.banda_principal)
        comps = [S.componente_molecula(eixo, mol, taxa, ins.fwhm_instr_cm())]
        fl = v["fluor"] if fluor is None else fluor
        if mol.emissao and fl > 0:
            comps.append(S.componente_emissao(eixo, v["laser"], mol.emissao, fl, v["fluor_desvio"], 1.3))
        if v["matriz"] != "nenhum":
            comps.append(S.componente_matriz(eixo, bib.matriz(v["matriz"]), v["fundo"], ins.fwhm_instr_cm()))
        if v["lumin"] > 0:
            comps.append(S.componente_gaussiana_nm(eixo, v["laser"], v["laser"] + 78, 70, v["lumin"]))
        aq = S.Aquisicao(v["tempo"], v["acum"], semente=v["semente"] if semente is None else semente)
        r = S.sintetizar(ins, comps, aq, eixo)
        r["taxa_banda"] = taxa
        r["sigma_efetiva"] = sigma
        r["avisos"] = ins.avisos_dano(corante=mol.tipo == "corante")
        r["densidade_W_cm2"] = ins.densidade_potencia_W_cm2()
        return r

    def rodar(self):
        v = self.form.valores()
        r = self._sintetizar(v)
        self.ultimo = r
        med = self.medido
        partes = {k: p * v["tempo"] * v["acum"] + 766 for k, p in r["partes"].items()}
        self.fig.desenhar(lambda fig: Gr.espectro_raman(fig, r["x"], r["y"], partes, med,
                                                         f"{v['molecula']} · EF {v['EF']:g} · {v['laser']:.0f} nm"))
        self.tab.preencher({"sinal na banda principal (e⁻/s)": r["taxa_banda"], "dσ/dΩ efetiva (cm²/sr)": r["sigma_efetiva"],
                            "densidade de potência (W/cm²)": r["densidade_W_cm2"], "contagem máxima": float(r["y"].max()),
                            "avisos": " | ".join(r["avisos"]) or "—"})

    def sobrepor(self):
        p, _ = QFileDialog.getOpenFileName(self, "Espectro medido", str(Path.home()), "Texto (*.txt *.csv)")
        if p:
            self.medido = pr.ler_espectro(p)
            self.rodar()

    def salvar(self):
        if self.ultimo is None:
            return
        p = pedir_caminho_saida(self, "TGZ-10AG-12h-Rod-sim_1.txt", "Texto (*.txt)")
        if p:
            S.salvar_txt(p, self.ultimo["x"], self.ultimo["y"])
            self.status(f"salvo: {p}")

    def serie(self):
        v = self.form.valores()
        s = self.form_serie.valores()
        pasta = QFileDialog.getExistingDirectory(self, "Pasta da série", str(Path.home() / "Documentos"))
        if not pasta:
            return
        concs = [float(c) for c in str(s["concs"]).split(",")]
        c0 = max(concs)
        n = 0
        for c in concs:
            for k in range(s["pontos"]):
                r = self._sintetizar(v, n_mol=v["n_mol"] * c / c0, fluor=v["fluor"] * c / c0, semente=n)
                S.salvar_txt(Path(pasta) / S.nome_arquivo("TGZ", s["ag"], True, True, c, k + 1), r["x"], r["y"])
                n += 1
        self.status(f"{n} espectros em {pasta} — rode raman_serie_diluicao.py nessa pasta")
