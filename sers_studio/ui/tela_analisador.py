"""Tela Analisador: submete um lote (pasta, .zip ou arquivos), mostra QC, pré-processamento
etapa por etapa, descritores, ajustes com incerteza, detecção do analito, estatística entre
grupos e relatório. Tudo vem de uma receita YAML editável e vai para um projeto .sersproj."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QHBoxLayout,
                               QHeaderView, QLineEdit, QListWidget, QListWidgetItem, QPlainTextEdit, QSplitter, QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout,
                               QWidget)

from ..analise import ajuste as AJ
from ..analise import analisador as AN
from ..analise import deteccao as DT
from ..analise import estatistica as ES
from ..analise import etapas as ET
from ..analise import figuras as FG
from ..analise import importacao as IM
from ..analise import projeto as PJ
from ..analise import qc as QCm
from ..analise import receitas as RC
from ..analise import relatorio as RL
from ..analise.descritores import explicar as explicar_desc
from ..nucleo.parametros import Procedencia
from . import theme
from .comum import (PASTA_SAIDA, Execucao, Formulario, PainelFigura, PainelMetodo, Tela, botao, erro_dialogo,
                    legenda_selos, pedir_caminho_saida, rolavel, rotulo)


# ====================================================================== peças
def tabela(colunas, esticar=True):
    t = QTableWidget(0, len(colunas))
    t.setHorizontalHeaderLabels(colunas)
    t.verticalHeader().hide()
    t.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
    t.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
    t.setAlternatingRowColors(False)
    hh = t.horizontalHeader()
    hh.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    hh.setStretchLastSection(True)
    t.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
    return t


def _txt(v):
    if v is None:
        return "—"
    if isinstance(v, (bool, np.bool_)):
        return "sim" if v else "não"
    if isinstance(v, (float, np.floating)):
        v = float(v)
        if not np.isfinite(v):
            return "—"
        return f"{v:.4g}"
    return str(v)


def preencher(t: QTableWidget, linhas, selos=None, cores=None):
    """linhas: listas de valores; selos: Procedencia por linha (última coluna 'procedência')."""
    t.setRowCount(0)
    mono = theme.font("mono", "small")
    for i, l in enumerate(linhas):
        t.insertRow(i)
        for j, v in enumerate(l):
            it = QTableWidgetItem(_txt(v))
            it.setFont(mono)
            if cores and cores[i]:
                it.setForeground(QColor(theme.color(cores[i])))
            t.setItem(i, j, it)
        if selos is not None:
            p = Procedencia.de(selos[i])
            it = QTableWidgetItem(f"{p.letra} {p.rotulo}")
            it.setForeground(QColor(theme.color({"padrao_do_programa": "prov-padrao"}.get(p.value, f"prov-{p.value}"))))
            it.setToolTip(p.explicacao)
            t.setItem(i, len(l), it)


class Figura(QWidget):
    """PainelFigura + botão de exportar PNG/SVG + eventos de clique (pick)."""

    def __init__(self, ao_clicar=None, tamanho=(7, 4.5)):
        super().__init__()
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(2)
        self.painel = PainelFigura(tamanho=tamanho)
        v.addWidget(self.painel, 1)
        h = QHBoxLayout()
        h.addStretch(1)
        h.addWidget(botao("exportar figura (PNG/SVG)…", "ghost", self.exportar))
        v.addLayout(h)
        self.ao_clicar = ao_clicar
        self.painel.canvas.mpl_connect("pick_event", self._pick)

    def desenhar(self, fn):
        self.painel.desenhar(fn)

    def _pick(self, ev):
        if self.ao_clicar:
            self.ao_clicar(ev)

    def exportar(self):
        p = pedir_caminho_saida(self, "figura.png", "PNG (*.png);;SVG (*.svg);;PDF (*.pdf)")
        if p:
            self.painel.salvar(p)


class EditorTexto(QDialog):
    def __init__(self, parent, titulo, texto):
        super().__init__(parent)
        self.setWindowTitle(titulo)
        self.resize(820, 700)
        v = QVBoxLayout(self)
        self.ed = QPlainTextEdit(texto)
        self.ed.setProperty("role", "mono")
        v.addWidget(self.ed, 1)
        self.erro = rotulo("", "error")
        v.addWidget(self.erro)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)


class Inspetor(QDialog):
    """Espectro, ramos, ajustes e resíduo de uma medida (aberto ao clicar num ponto)."""

    def __init__(self, parent, res: AN.Resultado, nome: str):
        super().__init__(parent)
        self.setWindowTitle(f"Medida {nome}")
        self.resize(1000, 760)
        v = QVBoxLayout(self)
        self.fig = Figura(tamanho=(9, 6))
        v.addWidget(self.fig, 1)
        info = []
        m = res.meta.get(nome, {})
        info.append(" · ".join(f"{k} = {_txt(val)}" for k, val in m.items() if k not in ("nome", "molde_ok")))
        if nome in res.discrepantes:
            info.append("DISCREPANTE: " + "; ".join(res.discrepantes[nome]))
        if nome in res.excluidos:
            info.append("EXCLUÍDO: " + res.excluidos[nome])
        q = next((q for q in res.qc if q.nome == nome), None)
        if q is not None:
            info.append(f"QC: {q.estado}" + (f" — {'; '.join(q.motivos)}" if q.motivos else ""))
        info.append("Descritores: " + ", ".join(f"{k} = {_txt(val)}" for k, val in res.descritores[nome].items()))
        for nd, L in res.deteccao.items():
            if nome in L:
                l = L[nome]
                info.append(f"{nd}: amplitude {l['amplitude']:.3g} (z = {l['z']:.2f}, p = {l['p']:.3f}); "
                            f"razão R/F {_txt(l['razao_pct'])} %")
        t = QPlainTextEdit("\n".join(info))
        t.setReadOnly(True)
        t.setMaximumHeight(150)
        t.setProperty("role", "mono")
        v.addWidget(t)
        ajs = [(na, rs[nome]) for na, rs in res.ajustes.items() if nome in rs and not isinstance(rs[nome], Exception)]

        def desenho(fig):
            from ..viz import estilo
            fig.clear()
            c = estilo.paleta()
            n = 1 + len(ajs)
            ax = fig.add_subplot(n, 1, 1)
            x, y = res.bruto(nome)
            off = q.offset if q else 0
            ax.plot(x, y - off, color=c["ink-faint"], lw=0.7, label="bruto − offset")
            cores = FG.cores_categoricas()
            for k, rn in enumerate(res.receita["ramos"]):
                xr, yr, _ = res.ramo(nome, rn)
                ax.plot(xr, yr, lw=0.9, color=cores[k % len(cores)], label=f"ramo {rn}")
            ax.legend(fontsize=7)
            ax.set_xlabel(FG.X_ROT)
            ax.set_title(nome, loc="left")
            for i, (na, r) in enumerate(ajs):
                a2 = fig.add_subplot(n, 1, i + 2)
                a2.plot(r.x, r.y, ".", ms=2.5, color=c["ink-dim"], label="medido")
                a2.plot(r.x, r.ajuste, color=c["accent"], lw=1.1, label=f"{na} (R² {r.r2:.4f})")
                a2.plot(r.x, r.y - r.ajuste + r.y.min() - 0.05 * np.ptp(r.y), color=c["ink"], lw=0.7,
                        label="resíduo (deslocado)")
                a2.legend(fontsize=7)
            fig.tight_layout()
            FG.carimbo(fig)
        self.fig.desenhar(desenho)


# ====================================================================== tela
class TelaAnalisador(Tela):
    titulo = "Analisador Raman"
    eyebrow = "lote → QC → pré-processamento → parâmetros → estatística"
    descricao = ("Submeta uma pasta ou .zip de espectros. Cada número diz o que é, de onde vem e como foi calculado; "
                 "tudo é ajustável e vai para um projeto reproduzível.")

    def __init__(self, janela):
        super().__init__(janela)
        self.receita = RC.carregar("vidro_TGZ_R6G")
        self.receita_original = RC.copia(self.receita)
        self.lote: IM.Lote | None = None
        self.res: AN.Resultado | None = None
        self.ficha = IM.FichaLote.padrao(self.receita.get("lote"))
        self.ocultos = set()
        self._montar_lado()
        self._montar_abas()
        self._recarregar_receita_ui()
        from ..calibracao.medidas import locais_padrao
        loc = locais_padrao()                        # lote anexado localmente, se houver
        if loc:
            self._abrir_fonte(str(loc[0]))

    # ------------------------------------------------------------------ lateral
    def _montar_lado(self):
        L = self.lado
        L.addWidget(rotulo("Receita", "eyebrow"))
        self.cb_receita = QComboBox()
        self.cb_receita.addItems(RC.listar())
        self.cb_receita.setCurrentText(self.receita["nome"])
        self.cb_receita.activated.connect(lambda _: self._trocar_receita(self.cb_receita.currentText()))
        L.addWidget(self.cb_receita)
        h = QHBoxLayout()
        h.addWidget(botao("YAML…", "ghost", self.editar_receita))
        h.addWidget(botao("abrir…", "ghost", self.abrir_receita))
        h.addWidget(botao("salvar…", "ghost", self.salvar_receita))
        L.addLayout(h)
        L.addWidget(rotulo("Lote de espectros", "eyebrow"))
        h = QHBoxLayout()
        h.addWidget(botao("pasta…", "ghost", self.abrir_pasta))
        h.addWidget(botao(".zip…", "ghost", self.abrir_zip))
        h.addWidget(botao("arquivos…", "ghost", self.abrir_arquivos))
        L.addLayout(h)
        self.lb_fonte = rotulo("nenhum lote aberto", "hint")
        L.addWidget(self.lb_fonte)
        L.addWidget(rotulo("Molde do nome do arquivo", "eyebrow"))
        self.ed_molde = QLineEdit()
        self.ed_molde.setProperty("role", "mono")
        self.ed_molde.setToolTip(IM.Molde.__doc__)
        self.ed_molde.textChanged.connect(self._molde_mudou)
        L.addWidget(self.ed_molde)
        self.lb_molde = rotulo("", "hint")
        L.addWidget(self.lb_molde)
        L.addWidget(botao("analisar o lote", "primary", self.analisar))
        L.addWidget(rotulo("Projeto", "eyebrow"))
        h = QHBoxLayout()
        h.addWidget(botao("salvar projeto…", "ghost", self.salvar_projeto))
        h.addWidget(botao("abrir projeto…", "ghost", self.abrir_projeto))
        L.addLayout(h)
        L.addWidget(botao("exportar relatório (PDF, HTML, CSV)…", "ghost", self.exportar))
        L.addWidget(rotulo("Procedência", "eyebrow"))
        L.addWidget(legenda_selos())
        L.addStretch(1)

    # ------------------------------------------------------------------ abas
    def _montar_abas(self):
        self.abas = QTabWidget()
        self.corpo.addWidget(self.abas, 1)
        self.abas.addTab(self._aba_lote(), "lote")
        self.abas.addTab(self._aba_qc(), "QC")
        self.abas.addTab(self._aba_pre(), "pré-processamento")
        self.abas.addTab(self._aba_desc(), "descritores")
        self.abas.addTab(self._aba_ajuste(), "ajustes")
        self.abas.addTab(self._aba_det(), "detecção")
        self.abas.addTab(self._aba_est(), "estatística")
        self.abas.addTab(self._aba_proj(), "ressalvas e projeto")

    def _divisor(self, a, b, vertical=True, tamanhos=(600, 300)):
        s = QSplitter(Qt.Orientation.Vertical if vertical else Qt.Orientation.Horizontal)
        s.addWidget(a)
        s.addWidget(b)
        s.setSizes(list(tamanhos))
        s.setChildrenCollapsible(False)
        return s

    def _baixo(self, conteudo, metodo):
        """Tabela(s) à esquerda com a altura toda; 'Como foi calculado' à direita."""
        return self._divisor(conteudo, metodo, False, (760, 420))

    def _aba_lote(self):
        w = QWidget()
        v = QVBoxLayout(w)
        h = QHBoxLayout()
        h.addWidget(rotulo("ramo", "hint"))
        self.cb_ramo_lote = QComboBox()
        self.cb_ramo_lote.currentIndexChanged.connect(lambda _: self._desenhar_lote())
        h.addWidget(self.cb_ramo_lote)
        h.addWidget(rotulo("vista", "hint"))
        self.cb_modo = QComboBox()
        self.cb_modo.addItems(["sobreposto", "cascata", "mapa"])
        self.cb_modo.currentIndexChanged.connect(lambda _: self._desenhar_lote())
        h.addWidget(self.cb_modo)
        h.addWidget(rotulo("espectros", "hint"))
        self.cb_filtro_lote = QComboBox()
        self.cb_filtro_lote.addItems(["os da estatística", "os da detecção", "todos"])
        self.cb_filtro_lote.currentIndexChanged.connect(lambda _: self._desenhar_lote())
        h.addWidget(self.cb_filtro_lote)
        h.addStretch(1)
        v.addLayout(h)
        self.fig_lote = Figura(self._pick)
        esq = QWidget()
        ve = QVBoxLayout(esq)
        ve.setContentsMargins(0, 0, 0, 0)
        ve.addWidget(rotulo("Como cada nome foi lido (vermelho = não casou com o molde)", "hint"))
        self.tb_nomes = tabela(["nome"])
        ve.addWidget(self.tb_nomes, 1)
        dir_ = QWidget()
        vd = QVBoxLayout(dir_)
        vd.setContentsMargins(0, 0, 0, 0)
        vd.addWidget(rotulo("Ficha do lote (vai para o projeto; campo vazio fica 'estimado')", "hint"))
        self.caixa_ficha = QVBoxLayout()
        vd.addLayout(self.caixa_ficha)
        vd.addStretch(1)
        self.form_ficha = None
        baixo = self._divisor(esq, rolavel(dir_), False, (700, 420))
        v.addWidget(self._divisor(self.fig_lote, baixo, True, (520, 330)), 1)
        return w

    def _aba_qc(self):
        self.fig_qc = Figura(self._pick)
        self.tb_qc = tabela(["espectro", "semáforo", "offset", "ruído", "laser (cm⁻¹)", "FWHM laser", "raios", "SNR",
                             "motivos", "procedência"])
        self.met_qc = PainelMetodo(altura=10000)
        self.met_qc.mostrar(QCm.METODO_QC)
        return self._divisor(self.fig_qc, self._baixo(self.tb_qc, self.met_qc), True, (470, 390))

    def _aba_pre(self):
        w = QWidget()
        h = QHBoxLayout(w)
        esq = QWidget()
        esq.setMaximumWidth(380)
        v = QVBoxLayout(esq)
        v.setContentsMargins(0, 0, 0, 0)
        v.addWidget(rotulo("Ramo (cada número da receita lê de um ramo)", "hint"))
        self.cb_ramo = QComboBox()
        self.cb_ramo.currentIndexChanged.connect(lambda _: self._carregar_ramo())
        v.addWidget(self.cb_ramo)
        v.addWidget(rotulo("Etapas — arraste para reordenar; caixa liga/desliga", "hint"))
        self.lista = QListWidget()
        self.lista.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self.lista.model().rowsMoved.connect(lambda *a: self._lista_mudou())
        self.lista.itemChanged.connect(lambda *_: self._lista_mudou())
        self.lista.currentRowChanged.connect(lambda _: self._etapa_sel())
        self.lista.setMaximumHeight(170)
        v.addWidget(self.lista)
        hb = QHBoxLayout()
        self.cb_nova = QComboBox()
        for t, cls in ET.REGISTRO.items():
            self.cb_nova.addItem(cls.NOME, t)
        hb.addWidget(self.cb_nova, 1)
        hb.addWidget(botao("+", "ghost", self._add_etapa))
        hb.addWidget(botao("−", "ghost", self._rem_etapa))
        v.addLayout(hb)
        self.caixa_etapa = QVBoxLayout()
        ww = QWidget()
        ww.setLayout(self.caixa_etapa)
        v.addWidget(rolavel(ww), 1)
        self.form_etapa = None
        h.addWidget(esq)
        dir_ = QWidget()
        vd = QVBoxLayout(dir_)
        vd.setContentsMargins(0, 0, 0, 0)
        hh = QHBoxLayout()
        hh.addWidget(rotulo("espectro", "hint"))
        self.cb_esp = QComboBox()
        self.cb_esp.currentIndexChanged.connect(lambda _: self._agendar())
        hh.addWidget(self.cb_esp, 1)
        hh.addWidget(rotulo("comparar", "hint"))
        self.cb_antes = QComboBox()
        self.cb_antes.addItems(["entrada × saída", "antes × depois da etapa selecionada"])
        self.cb_antes.currentIndexChanged.connect(lambda _: self._agendar())
        hh.addWidget(self.cb_antes)
        vd.addLayout(hh)
        self.fig_pre = Figura()
        vd.addWidget(self.fig_pre, 1)
        self.lb_diag = rotulo("", "hint")
        vd.addWidget(self.lb_diag)
        ha = QHBoxLayout()
        self.lb_alerta = rotulo("", "error")
        ha.addWidget(self.lb_alerta, 1)
        self.bt_guardar = botao("guardar linha de base como descritor", "ghost", self._guardar_lb)
        self.bt_guardar.hide()
        ha.addWidget(self.bt_guardar)
        ha.addWidget(botao("aplicar ao lote", "primary", self.analisar))
        vd.addLayout(ha)
        self.met_pre = PainelMetodo(altura=180)
        vd.addWidget(self.met_pre)
        h.addWidget(dir_, 1)
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setInterval(250)
        self.timer.timeout.connect(self._previa)
        return w

    def _aba_desc(self):
        w = QWidget()
        v = QVBoxLayout(w)
        h = QHBoxLayout()
        h.addWidget(rotulo("descritor", "hint"))
        self.cb_desc = QComboBox()
        self.cb_desc.currentIndexChanged.connect(lambda _: self._desenhar_desc())
        h.addWidget(self.cb_desc)
        self.cb_vista_desc = QComboBox()
        self.cb_vista_desc.addItems(["pontos por grupo", "mapa de calor (todos os descritores)"])
        self.cb_vista_desc.currentIndexChanged.connect(lambda _: self._desenhar_desc())
        h.addWidget(self.cb_vista_desc)
        h.addStretch(1)
        v.addLayout(h)
        self.fig_desc = Figura(self._pick)
        self.tb_desc = tabela(["espectro"])
        self.met_desc = PainelMetodo(altura=10000)
        v.addWidget(self._divisor(self.fig_desc, self._baixo(self.tb_desc, self.met_desc), True, (450, 390)), 1)
        return w

    def _aba_ajuste(self):
        w = QWidget()
        v = QVBoxLayout(w)
        h = QHBoxLayout()
        h.addWidget(rotulo("ajuste", "hint"))
        self.cb_aj = QComboBox()
        self.cb_aj.currentIndexChanged.connect(lambda _: self._popular_esp_aj())
        h.addWidget(self.cb_aj)
        h.addWidget(rotulo("espectro", "hint"))
        self.cb_aj_esp = QComboBox()
        self.cb_aj_esp.currentIndexChanged.connect(lambda _: self._desenhar_aj())
        h.addWidget(self.cb_aj_esp, 1)
        self.cb_aj_vista = QComboBox()
        self.cb_aj_vista.addItems(["ajuste e resíduo", "correlação dos parâmetros"])
        self.cb_aj_vista.currentIndexChanged.connect(lambda _: self._desenhar_aj())
        h.addWidget(self.cb_aj_vista)
        h.addWidget(botao("comparar N−1 / N / N+1", "ghost", self._comparar_n))
        h.addWidget(botao("bootstrap (200)", "ghost", self._bootstrap))
        v.addLayout(h)
        self.fig_aj = Figura()
        self.tb_aj = tabela(["banda", "forma", "centro (cm⁻¹)", "FWHM (cm⁻¹)", "altura", "área rel.", "procedência"])
        self.lb_aj = rotulo("", "hint")
        self.met_aj = PainelMetodo(altura=10000)
        self.met_aj.mostrar(AJ.METODO_AJUSTE)
        b = QWidget()
        vb = QVBoxLayout(b)
        vb.setContentsMargins(0, 0, 0, 0)
        vb.addWidget(self.tb_aj, 1)
        vb.addWidget(self.lb_aj)
        v.addWidget(self._divisor(self.fig_aj, self._baixo(b, self.met_aj), True, (450, 390)), 1)
        return w

    def _aba_det(self):
        w = QWidget()
        v = QVBoxLayout(w)
        h = QHBoxLayout()
        h.addWidget(rotulo("detecção", "hint"))
        self.cb_det = QComboBox()
        self.cb_det.currentIndexChanged.connect(lambda _: self._desenhar_det())
        h.addWidget(self.cb_det)
        h.addWidget(rotulo("vista", "hint"))
        self.cb_det_vista = QComboBox()
        self.cb_det_vista.addItems(["amplitude e razão por grupo", "espectro selecionado com o molde",
                                    "série diluída"])
        self.cb_det_vista.currentIndexChanged.connect(lambda _: self._desenhar_det())
        h.addWidget(self.cb_det_vista)
        h.addStretch(1)
        h.addWidget(botao("inferir φ·EF", "ghost", self._inferir))
        h.addWidget(botao("gerar série diluída virtual", "ghost", self._serie_virtual))
        v.addLayout(h)
        self.fig_det = Figura(self._pick_det)
        self.tb_det = tabela(["espectro", "amplitude", "z", "p", "fluorescência", "razão R/F (%)", "detectado",
                              "pico de emissão (nm)", "procedência"])
        self.tb_det.currentCellChanged.connect(lambda r, *_: self._desenhar_det() if self.cb_det_vista.currentIndex()
                                               == 1 else None)
        self.lb_det = rotulo("", "dim")
        self.met_det = PainelMetodo(altura=10000)
        self.met_det.mostrar(DT.METODO_DETECCAO)
        b = QWidget()
        vb = QVBoxLayout(b)
        vb.setContentsMargins(0, 0, 0, 0)
        vb.addWidget(self.lb_det)
        vb.addWidget(self.tb_det, 1)
        v.addWidget(self._divisor(self.fig_det, self._baixo(b, self.met_det), True, (420, 420)), 1)
        return w

    def _aba_est(self):
        w = QWidget()
        v = QVBoxLayout(w)
        h = QHBoxLayout()
        h.addWidget(rotulo("correção para comparações múltiplas", "hint"))
        self.cb_corr = QComboBox()
        for k in ES.CORRECOES:
            self.cb_corr.addItem(ES.NOME_CORRECAO[k], k)
        self.cb_corr.activated.connect(lambda _: self._recalc_testes())
        h.addWidget(self.cb_corr)
        self.cb_so_sig = QComboBox()
        self.cb_so_sig.addItems(["todos os testes", "só p < 0,05", "só significativos após correção"])
        self.cb_so_sig.currentIndexChanged.connect(lambda _: self._preencher_testes())
        h.addWidget(self.cb_so_sig)
        h.addStretch(1)
        v.addLayout(h)
        self.fig_pca = Figura(self._pick)
        self.tb_grp = tabela(["grupo"])
        self.tb_tst = tabela(["descritor", "contraste", "n", "diferença", "p (Welch)", "p ajustado", "sig.",
                              "g de Hedges [IC 95 %]", "réplicas p/ 80 % de poder"])
        self.lb_est = rotulo("", "hint")
        self.met_est = PainelMetodo(altura=10000)
        self.met_est.mostrar(ES.METODO_ESTATISTICA)
        b = QWidget()
        vb = QVBoxLayout(b)
        vb.setContentsMargins(0, 0, 0, 0)
        vb.addWidget(self.lb_est)
        vb.addWidget(self._divisor(self.tb_grp, self.tb_tst, True, (180, 300)), 1)
        v.addWidget(self._divisor(self.fig_pca, self._baixo(b, self.met_est), True, (340, 520)), 1)
        return w

    def _aba_proj(self):
        w = QWidget()
        v = QVBoxLayout(w)
        v.addWidget(rotulo("Ressalvas do lote e alertas da análise", "eyebrow"))
        self.tx_ress = QPlainTextEdit()
        self.tx_ress.setReadOnly(True)
        self.tx_ress.setProperty("role", "mono")
        v.addWidget(self.tx_ress, 2)
        v.addWidget(rotulo("Parâmetros que mudaram em relação à receita carregada (diff)", "eyebrow"))
        self.tb_diff = tabela(["parâmetro", "antes", "agora"])
        v.addWidget(self.tb_diff, 1)
        v.addWidget(rotulo("Tempo de cada fase", "eyebrow"))
        self.lb_tempos = rotulo("", "hint")
        v.addWidget(self.lb_tempos)
        return w

    # ------------------------------------------------------------------ receita
    def _recarregar_receita_ui(self):
        self.ed_molde.blockSignals(True)
        self.ed_molde.setText(self.receita.get("molde_nome", "{nome:texto}"))
        self.ed_molde.setCursorPosition(0)
        self.ed_molde.blockSignals(False)
        for cb in (self.cb_ramo, self.cb_ramo_lote):
            cb.blockSignals(True)
            cb.clear()
            cb.addItems(list(self.receita["ramos"]))
            cb.blockSignals(False)
        self.ficha = IM.FichaLote.padrao(self.receita.get("lote"))
        self._montar_ficha()
        self._carregar_ramo()
        self._molde_mudou()
        self._atualizar_diff()

    def _trocar_receita(self, nome):
        try:
            self.receita = RC.carregar(nome)
        except Exception as e:
            erro_dialogo(self, str(e))
            return
        self.receita_original = RC.copia(self.receita)
        self._recarregar_receita_ui()
        self.status(f"receita {nome} carregada — clique em analisar")

    def editar_receita(self):
        d = EditorTexto(self, f"Receita {self.receita['nome']} (YAML)", RC.para_texto(self.receita))
        while d.exec() == QDialog.DialogCode.Accepted:
            try:
                self.receita = RC.de_texto(d.ed.toPlainText())
                self._recarregar_receita_ui()
                self.status("receita atualizada — clique em analisar")
                return
            except Exception as e:
                d.erro.setText(f"receita inválida: {e}")

    def abrir_receita(self):
        p, _ = QFileDialog.getOpenFileName(self, "Receita", str(RC.PASTA_RECEITAS), "YAML (*.yaml *.yml)")
        if p:
            self._trocar_receita(p)

    def salvar_receita(self):
        p, _ = QFileDialog.getSaveFileName(self, "Salvar receita", str(PASTA_SAIDA / f"{self.receita['nome']}.yaml"),
                                           "YAML (*.yaml)")
        if p:
            RC.salvar(self._receita_atual(), p)
            self.status(f"receita salva: {p}")

    def _receita_atual(self):
        r = RC.copia(self.receita)
        r["molde_nome"] = self.ed_molde.text().strip() or "{nome:texto}"
        r["lote"] = {k: v for k, v in self._ficha_atual().para_dict().items() if v["valor"] not in ("", None, 0, 0.0)}
        return r

    # ------------------------------------------------------------------ ficha
    def _montar_ficha(self):
        if self.form_ficha is not None:
            self.form_ficha.setParent(None)
        self.form_ficha = Formulario(self.ficha.campos)
        self.caixa_ficha.addWidget(self.form_ficha)

    def _ficha_atual(self) -> IM.FichaLote:
        vals = self.form_ficha.valores() if self.form_ficha else {}
        f = IM.FichaLote([p.com() for p in self.ficha.campos], dict(self.ficha.notas))
        mud = {}
        for p in f.campos:
            v = vals.get(p.chave, p.padrao)
            if v != p.padrao:
                mud[p.chave] = {"valor": v, "procedencia": "medido", "nota": "informado na ficha do lote"}
        f.atualizar(mud)
        return f

    # ------------------------------------------------------------------ lote
    def abrir_pasta(self):
        p = QFileDialog.getExistingDirectory(self, "Pasta de espectros", str(Path.home()))
        if p:
            self._abrir_fonte(p)

    def abrir_zip(self):
        p, _ = QFileDialog.getOpenFileName(self, ".zip de espectros", str(Path.home()), "Zip (*.zip)")
        if p:
            self._abrir_fonte(p)

    def abrir_arquivos(self):
        ps, _ = QFileDialog.getOpenFileNames(self, "Espectros", str(Path.home()),
                                             "Espectros (*.txt *.csv *.dat *.tsv *.jdx *.dx *.wdf *.spe);;Todos (*)")
        if ps:
            self._abrir_fonte(ps)

    def _abrir_fonte(self, fonte):
        try:
            self.lote = IM.ler_lote(fonte)
        except Exception as e:
            erro_dialogo(self, str(e))
            return
        n = len(self.lote.espectros)
        self.lb_fonte.setText(f"{self.lote.fonte} — {n} espectros" +
                              (f"; {len(self.lote.erros)} arquivo(s) com erro" if self.lote.erros else ""))
        if self.lote.erros:
            self.lb_fonte.setToolTip("\n".join(self.lote.erros))
        self.cb_esp.blockSignals(True)
        self.cb_esp.clear()
        self.cb_esp.addItems(self.lote.nomes)
        self.cb_esp.blockSignals(False)
        self._molde_mudou()
        self._agendar()

    def _molde_mudou(self):
        txt = self.ed_molde.text().strip()
        try:
            m = IM.Molde(txt or "{nome:texto}")
        except ValueError as e:
            self.lb_molde.setText(f"molde inválido: {e}")
            return
        if self.lote is None:
            self.lb_molde.setText(f"campos: {', '.join(c[0] for c in m.campos)}")
            return
        t = m.tabela(self.lote.nomes)
        campos = [c[0] for c in m.campos]
        self.tb_nomes.setColumnCount(1 + len(campos))
        self.tb_nomes.setHorizontalHeaderLabels(["nome"] + campos)
        preencher(self.tb_nomes, [[r["nome"]] + [r.get(c) for c in campos] for r in t],
                  cores=[None if r["ok"] else "qc-falha" for r in t])
        falhas = sum(not r["ok"] for r in t)
        self.lb_molde.setText(f"{len(t) - falhas} de {len(t)} nomes interpretados" +
                              (f"; {falhas} em vermelho na aba lote" if falhas else ""))

    # ------------------------------------------------------------------ análise
    def analisar(self):
        if self.lote is None:
            self.status("abra um lote primeiro")
            return
        try:
            receita = self._receita_atual()
            RC.validar(receita)
        except Exception as e:
            erro_dialogo(self, str(e))
            return
        self.receita = receita
        ficha = self._ficha_atual()
        lote = self.lote

        def trabalho(progresso=None):
            return AN.Analise(receita, lote, ficha).rodar(progresso)
        self.status("analisando o lote…")
        Execucao(trabalho, self._mostrar, lambda tb: erro_dialogo(self, tb), self.barra)

    def _mostrar(self, res: AN.Resultado):
        self.res = res
        self.ocultos = set()
        self._desenhar_lote()
        self._mostrar_qc()
        self._mostrar_desc()
        self._mostrar_aj()
        self._mostrar_det()
        self._mostrar_est()
        self._mostrar_ressalvas()
        self._atualizar_diff()
        self._agendar()
        self.status(f"análise pronta em {res.tempos['total']:.1f} s — {len(res.nomes)} espectros, "
                    f"{len(res.discrepantes)} discrepante(s)")

    # ------------------------------------------------------------------ lote/QC
    def _desenhar_lote(self):
        if self.res is None:
            return
        ramo = self.cb_ramo_lote.currentText() or next(iter(self.receita["ramos"]))
        modo = self.cb_modo.currentText()
        res, ocultos = self.res, frozenset(self.ocultos)
        f = self.cb_filtro_lote.currentIndex()
        filtro = None
        if f == 0:
            filtro = (res.receita.get("estatistica") or {}).get("filtro")
        elif f == 1 and res.receita.get("deteccao"):
            filtro = res.receita["deteccao"][0].get("filtro")
        nomes = [n for n in res.nomes if AN._casa(res.meta[n], filtro)] or res.nomes
        self.fig_lote.desenhar(lambda fig: FG.lote(fig, res, ramo, modo, ocultos, nomes, (100, 3700)))

    def _mostrar_qc(self):
        res = self.res
        self.fig_qc.desenhar(lambda fig: FG.qc(fig, res))
        cor = {"ok": "qc-ok", "aviso": "qc-aviso", "falha": "qc-falha"}
        preencher(self.tb_qc, [[q.nome, {"ok": "● ok", "aviso": "▲ aviso", "falha": "✖ falha"}[q.estado], q.offset,
                                q.ruido_escuro, q.laser_c, q.laser_fwhm, q.raios, q.snr, "; ".join(q.motivos)]
                               for q in res.qc], [Procedencia.MEDIDO] * len(res.qc),
                  [cor[q.estado] for q in res.qc])

    # ------------------------------------------------------------------ pré-processamento
    def _pipeline(self) -> ET.Pipeline:
        ramo = self.cb_ramo.currentText()
        return ET.Pipeline.de_lista(self.receita["ramos"].get(ramo, []), ramo)

    def _carregar_ramo(self):
        p = self._pipeline()
        self.lista.blockSignals(True)
        self.lista.clear()
        for e in p.etapas:
            it = QListWidgetItem(e.resumo())
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsDragEnabled)
            it.setCheckState(Qt.CheckState.Checked if e.ativa else Qt.CheckState.Unchecked)
            it.setData(Qt.ItemDataRole.UserRole, e.para_dict())
            self.lista.addItem(it)
        self.lista.blockSignals(False)
        if self.lista.count():
            self.lista.setCurrentRow(0)
        self._etapa_sel()
        self._agendar()

    def _lista_mudou(self):
        """Lê a lista (ordem + ligada/desligada) de volta para a receita."""
        etapas = []
        for i in range(self.lista.count()):
            it = self.lista.item(i)
            d = dict(it.data(Qt.ItemDataRole.UserRole))
            d.pop("ativa", None)
            if it.checkState() != Qt.CheckState.Checked:
                d["ativa"] = False
            etapas.append(d)
        self.receita["ramos"][self.cb_ramo.currentText()] = etapas
        self._atualizar_diff()
        self._agendar()

    def _etapa_sel(self):
        if self.form_etapa is not None:
            self.form_etapa.setParent(None)
            self.form_etapa = None
        i = self.lista.currentRow()
        if i < 0:
            self.met_pre.mostrar({})
            return
        e = ET.Etapa.de_dict(self.lista.item(i).data(Qt.ItemDataRole.UserRole))
        self.form_etapa = Formulario(list(e.parametros.values()))
        self.form_etapa.alterado.connect(self._etapa_mudou)
        self.caixa_etapa.addWidget(self.form_etapa)
        self.met_pre.mostrar(e.explicar())
        self._agendar()

    def _etapa_mudou(self):
        i = self.lista.currentRow()
        if i < 0 or self.form_etapa is None:
            return
        it = self.lista.item(i)
        d = it.data(Qt.ItemDataRole.UserRole)
        try:
            e = ET.Etapa.de_dict(d)
            e.definir(**self.form_etapa.valores())
        except (ValueError, KeyError) as err:
            self.lb_diag.setText(f"valor inválido: {err}")
            return
        e.ativa = it.checkState() == Qt.CheckState.Checked
        self.lista.blockSignals(True)
        it.setData(Qt.ItemDataRole.UserRole, e.para_dict())
        it.setText(e.resumo())
        self.lista.blockSignals(False)
        self.met_pre.mostrar(e.explicar())
        self._lista_mudou()

    def _add_etapa(self):
        t = self.cb_nova.currentData()
        e = ET.REGISTRO[t]()
        it = QListWidgetItem(e.resumo())
        it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsDragEnabled)
        it.setCheckState(Qt.CheckState.Checked)
        it.setData(Qt.ItemDataRole.UserRole, e.para_dict())
        self.lista.addItem(it)
        self.lista.setCurrentItem(it)
        self._lista_mudou()

    def _rem_etapa(self):
        i = self.lista.currentRow()
        if i >= 0:
            self.lista.takeItem(i)
            self._lista_mudou()
            self._etapa_sel()

    def _agendar(self):
        self.timer.start()

    def _previa(self):
        if self.lote is None or not self.cb_esp.currentText():
            return
        try:
            e = self.lote.por_nome(self.cb_esp.currentText())
        except KeyError:
            return
        p = self._pipeline()
        try:
            x, y, ctx = p.aplicar(e.x, e.y, intermediarios=True)
        except Exception as err:
            self.lb_diag.setText(f"a etapa falhou: {err}")
            return
        passos = ctx["passos"]
        i_a, i_d = 0, -1
        if self.cb_antes.currentIndex() == 1 and self.lista.currentRow() >= 0:
            ativas = [k for k, et in enumerate(p.etapas) if et.ativa]
            sel = self.lista.currentRow()
            if sel in ativas:
                pos = ativas.index(sel)
                i_a, i_d = pos, pos + 1
        lb = ctx.get("linha_base")
        xlb = ctx.get("x_linha_base")
        self.fig_pre.desenhar(lambda fig: FG.passos(fig, passos, i_a, i_d, lb, xlb))
        diag = [f"{n}: " + ", ".join(f"{k} = {_txt(v)}" for k, v in d.items() if k not in ("posicoes_cm",))
                for n, d in ctx["diagnosticos"]]
        self.lb_diag.setText(" | ".join(diag))
        alerta = [d for _, d in ctx["diagnosticos"] if d.get("alerta")]
        if alerta:
            self.lb_alerta.setText(f"A linha de base removida tem {alerta[0]['fracao_pct']:.0f}% da área do sinal: pode "
                                   "ser luminescência real (informação física), não fundo a descartar.")
            self.bt_guardar.show()
        else:
            self.lb_alerta.setText("")
            self.bt_guardar.hide()

    def _guardar_lb(self):
        ramo = self.cb_ramo.currentText()
        nome = f"fundo_{ramo}"
        if any(d["nome"] == nome for d in self.receita["descritores"]):
            self.status(f"o descritor {nome} já existe")
            return
        lb = next((e for e in self.receita["ramos"][ramo] if e.get("tipo") == "linha_base"), {})
        a, b = lb.get("regiao_min", 150.0), lb.get("regiao_max", 3700.0)
        a, b = (max(a, 150.0), min(b, 3700.0))
        self.receita["descritores"].append({"nome": nome, "tipo": "area_linha_base", "ramo": ramo, "janela": [a, b],
                                            "rotulo": f"área da linha de base ({ramo})", "unidade": "contagens·cm⁻¹",
                                            "significado": "Fundo removido guardado como dado (luminescência)."})
        self._atualizar_diff()
        self.status(f"descritor {nome} acrescentado à receita — clique em aplicar ao lote")

    # ------------------------------------------------------------------ descritores
    def _mostrar_desc(self):
        res = self.res
        descs = res.descritores_usados()
        self.cb_desc.blockSignals(True)
        atual = self.cb_desc.currentText()
        self.cb_desc.clear()
        self.cb_desc.addItems([d.nome for d in descs])
        if atual in [d.nome for d in descs]:
            self.cb_desc.setCurrentText(atual)
        self.cb_desc.blockSignals(False)
        ks = [d.nome for d in descs]
        self.tb_desc.setColumnCount(len(ks) + 3)
        self.tb_desc.setHorizontalHeaderLabels(["espectro"] + ks + ["situação", "procedência"])
        preencher(self.tb_desc, [[n] + [res.descritores[n].get(k) for k in ks] +
                                 ["; ".join(res.discrepantes.get(n, [])) or res.excluidos.get(n, "") or "ok"]
                                 for n in res.nomes], [Procedencia.MEDIDO] * len(res.nomes),
                  ["qc-aviso" if n in res.discrepantes else None for n in res.nomes])
        self.met_desc.mostrar(explicar_desc(descs))
        self._desenhar_desc()

    def _desenhar_desc(self):
        if self.res is None:
            return
        res, k = self.res, self.cb_desc.currentText()
        if self.cb_vista_desc.currentIndex() == 1:
            self.fig_desc.desenhar(lambda fig: FG.mapa_parametros(fig, res))
        elif k:
            self.fig_desc.desenhar(lambda fig: FG.descritor(fig, res, k))

    # ------------------------------------------------------------------ ajustes
    def _mostrar_aj(self):
        self.cb_aj.blockSignals(True)
        self.cb_aj.clear()
        for a in self.res.receita.get("ajustes") or []:
            self.cb_aj.addItem(a.get("rotulo", a["nome"]), a["nome"])
        self.cb_aj.blockSignals(False)
        self._popular_esp_aj()

    def _popular_esp_aj(self):
        if self.res is None:
            return
        na = self.cb_aj.currentData()
        self.cb_aj_esp.blockSignals(True)
        self.cb_aj_esp.clear()
        if na:
            self.cb_aj_esp.addItems([n for n in self.res.nomes if n in self.res.ajustes.get(na, {})])
        self.cb_aj_esp.blockSignals(False)
        self._desenhar_aj()

    def _aj_atual(self):
        na, n = self.cb_aj.currentData(), self.cb_aj_esp.currentText()
        if self.res is None or not na or not n:
            return None, None, None
        return na, n, self.res.ajustes[na].get(n)

    def _desenhar_aj(self, r=None):
        na, n, r0 = self._aj_atual()
        r = r or r0
        if r is None:
            return
        if self.cb_aj_vista.currentIndex() == 1:
            self.fig_aj.desenhar(lambda fig: FG.correlacao(fig, r))
        else:
            self.fig_aj.desenhar(lambda fig: FG.ajuste(fig, r, n))
        if isinstance(r, Exception):
            preencher(self.tb_aj, [])
            self.lb_aj.setText(str(r))
            return
        bs = r.bandas()
        pm = lambda v, e: f"{v:.4g} ± {e:.2g}" if np.isfinite(e) else f"{v:.4g}"
        preencher(self.tb_aj, [[b["banda"], b["forma"], pm(b["centro"], b["centro_erro"]),
                                pm(b["fwhm"], b["fwhm_erro"]), pm(b["altura"], b["altura_erro"]), b["area_rel"]]
                               for b in bs], [Procedencia.AJUSTADO] * len(bs))
        boot = " · bootstrap: " + ", ".join(f"σ(c{i}) = {b.get('centro_erro_boot', np.nan):.2g}" for i, b in
                                            enumerate(bs)) if r.erros_bootstrap else ""
        self.lb_aj.setText(f"R² = {r.r2:.5f} · AIC {r.aic:.1f} · BIC {r.bic:.1f} · {r.n_livres} parâmetros livres"
                           + boot + ("\n! " + "\n! ".join(r.avisos) if r.avisos else ""))

    def _spec_aj(self, na):
        a = next(a for a in self.res.receita["ajustes"] if a["nome"] == na)
        spec = {k: v for k, v in a.items() if k not in ("nome", "ramo", "filtro", "excluir_discrepantes", "bootstrap",
                                                          "comparar_n", "rotulo")}
        return a, AJ.Modelo.de_dict(spec)

    def _comparar_n(self):
        na, n, r = self._aj_atual()
        if r is None or isinstance(r, Exception):
            return
        a, mod = self._spec_aj(na)
        x, y, _ = self.res.ramo(n, a["ramo"])

        def trabalho(progresso=None):
            return AJ.comparar_n(mod, x, y)

        def fim(linhas):
            t = "\n".join(f"{'★' if l['preferido'] else ' '} {l['modelo']}: {l['n_bandas']} bandas, BIC {l['bic']:.1f} "
                          f"(ΔBIC {l['delta_bic']:.1f}), AIC {l['aic']:.1f}, R² {l['r2']:.5f}" for l in linhas)
            self.lb_aj.setText(t + "\nΔBIC > 6: evidência forte contra o modelo; < 2: indistinguível.")
        Execucao(trabalho, fim, lambda tb: erro_dialogo(self, tb), self.barra)

    def _bootstrap(self):
        na, n, r = self._aj_atual()
        if r is None or isinstance(r, Exception):
            return
        a, mod = self._spec_aj(na)
        x, y, _ = self.res.ramo(n, a["ramo"])
        semente = self.res.receita.get("semente", 0)

        def trabalho(progresso=None):
            return AJ.ajustar(mod, x, y, bootstrap=200, semente=semente)
        Execucao(trabalho, lambda rb: self._desenhar_aj(rb), lambda tb: erro_dialogo(self, tb), self.barra)

    # ------------------------------------------------------------------ detecção
    def _mostrar_det(self):
        self.cb_det.blockSignals(True)
        self.cb_det.clear()
        self.cb_det.addItems(list(self.res.deteccao))
        self.cb_det.blockSignals(False)
        self._preencher_det()
        self._desenhar_det()

    def _preencher_det(self):
        nd = self.cb_det.currentText()
        if not nd:
            preencher(self.tb_det, [])
            self.lb_det.setText("a receita não tem detecção")
            return
        L = self.res.deteccao[nd]
        ns = list(L)
        preencher(self.tb_det, [[n + (" (excluído)" if L[n]["excluido"] else ""), L[n]["amplitude"], L[n]["z"],
                                 L[n]["p"], L[n]["fluorescencia"], L[n]["razao_pct"], L[n]["detectado"],
                                 L[n].get("em_pico_nm")] for n in ns], [Procedencia.MEDIDO] * len(ns),
                  [None if L[n]["detectado"] else "ink-faint" for n in ns])
        g = self.res.ganhos.get(nd)
        laser = self.res.ficha.campo("laser_nm")
        txt = []
        if g:
            txt.append(f"Ganho na amplitude: {g['ganho_amplitude']:.3g}×   ·   na razão R/F: {g['ganho_razao']:.3g}× "
                       f"(referência {len(g['referencia'])} espectros)   ·   só referência com fluorescência acima "
                       f"do mínimo: {_txt(g['ganho_razao_fluor_ok'])}×")
        txt.append(f"Pico de emissão em nm usa o laser da ficha: {laser.padrao} nm [{laser.procedencia.rotulo}]")
        self.lb_det.setText("\n".join(txt))

    def _desenhar_det(self):
        if self.res is None:
            return
        nd = self.cb_det.currentText()
        if not nd:
            return
        res = self.res
        v = self.cb_det_vista.currentIndex()
        if v == 0:
            self.fig_det.desenhar(lambda fig: FG.deteccao(fig, res, nd))
        elif v == 1:
            r = self.tb_det.currentRow()
            ns = list(res.deteccao[nd])
            n = ns[r] if 0 <= r < len(ns) else ns[0]
            self.fig_det.desenhar(lambda fig: FG.espectro_deteccao(fig, res, nd, n))
        else:
            S = res.series.get(nd)
            self.fig_det.desenhar(lambda fig: FG.serie(fig, S))

    def _pick_det(self, ev):
        nomes = getattr(ev.artist, "nomes", None)
        if nomes and self.cb_det_vista.currentIndex() == 0:
            ns = list(self.res.deteccao[self.cb_det.currentText()])
            if nomes[0] in ns:
                self.tb_det.selectRow(ns.index(nomes[0]))
            Inspetor(self, self.res, nomes[0]).show()

    def _inferir(self):
        if self.res is None or not self.res.ganhos:
            self.status("rode uma receita com detecção e ganho primeiro")
            return
        g = next(iter(self.res.ganhos.values()))
        laser = float(self.res.ficha.valor("laser_nm", 532.0) or 532.0)
        G = g["ganho_razao"]
        from ..calibracao import inferencia as INF

        def trabalho(progresso=None):
            perfis = INF.PerfisDistancia.calcular("Ag", 15.0, 1.5, laser, 1363.0, laser + 23)
            return INF.inferir(G, 0.45, perfis)

        def fim(post):
            q = post.quantis("phi_EF")
            q1 = post.quantis("EF_1a_camada")
            self.lb_det.setText(f"φ·EF (a partir do ganho na razão {G:.3g}×): mediana {q[1]:.3g}, 90 % entre {q[0]:.3g} "
                                f"e {q[2]:.3g}  ·  EF da 1ª camada: {q1[1]:.3g} ({q1[0]:.3g}–{q1[2]:.3g})  ·  modelo: Ag "
                                f"r = 15 nm em n = 1,5, laser {laser:g} nm, σ_ln = 0,45 (padrões do programa; ajuste "
                                "na tela Calibração).")
        self.status("inferindo φ·EF…")
        Execucao(trabalho, fim, lambda tb: erro_dialogo(self, tb), self.barra)

    def _serie_virtual(self):
        jan = self.janela
        if jan is None:
            return
        from .janela import NAV
        esp = jan.telas[NAV.index("Espectrômetro")]
        laser = self.res.ficha.valor("laser_nm") if self.res else self.ficha.valor("laser_nm")
        if laser:
            esp.form.definir(laser=float(laser))
        analito = (self.res.ficha if self.res else self.ficha).valor("analito")
        if analito and analito in [esp.form.campos["molecula"].itemText(i) for i in
                                   range(esp.form.campos["molecula"].count())]:
            esp.form.definir(molecula=analito)
        esp.serie()

    # ------------------------------------------------------------------ estatística
    def _mostrar_est(self):
        res = self.res
        est = res.receita.get("estatistica") or {}
        self.cb_corr.setCurrentIndex(max(0, list(ES.CORRECOES).index(est.get("correcao", "bonferroni"))))
        fat, ks = est.get("fatores", []), est.get("descritores", [])
        self.tb_grp.setColumnCount(len(ks) + 3)
        self.tb_grp.setHorizontalHeaderLabels(["grupo", "n"] + [f"{k} (± DP)" for k in ks] + ["procedência"])
        cent = {d.nome: d.central for d in res.descritores_usados()}
        linhas = []
        for g in res.grupos:
            rot = " · ".join(ES.rotulo_nivel(f, g[f]) for f in fat)
            linhas.append([rot, g["n"]] + [f"{g[k]:.4g} ± {g[k + '_sd']:.2g}" + (" (med.)" if cent.get(k) == "mediana"
                                                                                  else "")
                                           if np.isfinite(g[k + "_sd"]) else f"{g[k]:.4g}" for k in ks])
        preencher(self.tb_grp, linhas, [Procedencia.MEDIDO] * len(linhas),
                  ["qc-aviso" if g["n"] < 3 else None for g in res.grupos])
        self._preencher_testes()
        self.fig_pca.desenhar(lambda fig: FG.pca(fig, res))

    def _recalc_testes(self):
        if self.res is None or not self.res.receita.get("estatistica"):
            return
        est = dict(self.res.receita["estatistica"])
        est["correcao"] = self.cb_corr.currentData()
        self.receita.setdefault("estatistica", {})["correcao"] = est["correcao"]
        linhas = self.res.linhas_estatistica()
        t, info = ES.contrastes(linhas, est["fatores"], est["descritores"], est.get("contrastes") or
                                [{"fator": f} for f in est["fatores"]], est["correcao"], est.get("alfa", 0.05),
                                est.get("confianca", 0.95), est.get("poder", 0.8))
        self.res.testes, self.res.testes_info = t, dict(self.res.testes_info, **info)
        self.res.receita["estatistica"]["correcao"] = est["correcao"]
        self._preencher_testes()
        self._atualizar_diff()

    def _preencher_testes(self):
        if self.res is None:
            return
        f = self.cb_so_sig.currentIndex()
        ts = sorted(self.res.testes, key=lambda t: t["p_welch"])
        if f == 1:
            ts = [t for t in ts if t["p_welch"] < 0.05]
        elif f == 2:
            ts = [t for t in ts if t["significativo"]]
        preencher(self.tb_tst, [[t["descritor"], t["contraste"], f"{t['n_a']}/{t['n_b']}", t["dif"], t["p_welch"],
                                 t["p_ajustado"], "✔" if t["significativo"] else "",
                                 f"{t['hedges_g']:.3g} [{t['g_ic_inf']:.3g}, {t['g_ic_sup']:.3g}]",
                                 t["n_para_poder"] if t["n_para_poder"] else "> 1000"] for t in ts],
                  cores=["accent-ink" if t["significativo"] else ("qc-aviso" if t["aviso_n"] else None) for t in ts])
        info = self.res.testes_info
        n3 = info.get("grupos_n_menor_3") or []
        self.lb_est.setText(f"{info.get('m', 0)} testes de Welch · {ES.NOME_CORRECAO[info.get('correcao', 'bonferroni')]}"
                            f" · α = {info.get('alfa', 0.05)}" + (f" (α por teste = {info['alfa_por_teste']:.2g})"
                                                                  if info.get("correcao") == "bonferroni" else "")
                            + f" · {sum(t['significativo'] for t in self.res.testes)} significativo(s)"
                            + (f" · ATENÇÃO: {len(n3)} grupo(s) com n < 3 (linhas em âmbar)" if n3 else ""))

    # ------------------------------------------------------------------ ressalvas / diff
    def _mostrar_ressalvas(self):
        res = self.res
        linhas = ["RESSALVAS"] + [f"· {r}" for r in res.ressalvas] + ["", "ALERTAS"] + [f"! {a}" for a in res.alertas]
        linhas += ["", "DISCREPANTES"] + [f"{n}: {'; '.join(m)}" for n, m in res.discrepantes.items()]
        linhas += [f"{n}: {m} (excluído pela receita)" for n, m in res.excluidos.items()]
        if res.calibracao:
            linhas += ["", f"CALIBRAÇÃO DO EIXO ({res.calibracao['padrao']}): {res.calibracao['achadas']} — resíduo "
                       f"{res.calibracao['residuo_rms']:.2f} cm⁻¹"]
        self.tx_ress.setPlainText("\n".join(linhas))
        self.lb_tempos.setText(" · ".join(f"{k}: {v:.2f} s" for k, v in res.tempos.items()))

    def _atualizar_diff(self):
        try:
            d = RC.diff(self.receita_original, self._receita_atual() if self.form_ficha else self.receita)
        except Exception:
            d = []
        d = [x for x in d if not x[0].startswith("lote.")]
        preencher(self.tb_diff, [[k, a, b] for k, a, b in d])

    # ------------------------------------------------------------------ projeto
    def salvar_projeto(self):
        if self.lote is None:
            self.status("abra um lote primeiro")
            return
        p, _ = QFileDialog.getSaveFileName(self, "Salvar projeto", str(PASTA_SAIDA / "analise.sersproj"),
                                           "Projeto (*.sersproj);;Projeto zipado (*.zip)")
        if not p:
            return
        try:
            PJ.salvar(p, self._receita_atual(), self._ficha_atual(), self.res, self.lote, self.receita_original)
            self.status(f"projeto salvo: {p}")
        except Exception as e:
            erro_dialogo(self, str(e))

    def abrir_projeto(self):
        p = QFileDialog.getExistingDirectory(self, "Projeto .sersproj (pasta)", str(PASTA_SAIDA))
        if not p:
            p, _ = QFileDialog.getOpenFileName(self, "ou projeto zipado", str(PASTA_SAIDA), "Zip (*.zip)")
        if not p:
            return
        try:
            pj = PJ.abrir(p)
        except Exception as e:
            erro_dialogo(self, str(e))
            return
        prob = pj.conferir_arquivos()
        self.receita = pj.receita
        self.receita_original = pj.receita_original or RC.copia(pj.receita)
        self._recarregar_receita_ui()
        self.ficha = pj.ficha
        self._montar_ficha()
        try:
            self._abrir_fonte(pj.fonte if pj.fonte and pj.fonte != "lista de arquivos" and Path(pj.fonte).exists()
                              else [a["origem"] for a in pj.arquivos])
        except Exception as e:
            erro_dialogo(self, str(e))
            return
        self.status("projeto aberto" + (f" — ATENÇÃO: {len(prob)} arquivo(s) mudaram ou sumiram: {prob[0]}" if prob
                                        else " — arquivos conferidos por SHA-256; clique em analisar para reanalisar"))

    def exportar(self):
        if self.res is None:
            self.status("analise o lote primeiro")
            return
        pasta = QFileDialog.getExistingDirectory(self, "Pasta do relatório", str(PASTA_SAIDA))
        if not pasta:
            return
        res = self.res

        def trabalho(progresso=None):
            return RL.exportar_tudo(res, pasta)
        Execucao(trabalho, lambda r: self.status(f"relatório: {r['pdf']}, {r['html']} e {len(r['csv'])} CSVs"),
                 lambda tb: erro_dialogo(self, tb), self.barra)

    # ------------------------------------------------------------------ cliques
    def _pick(self, ev):
        a = ev.artist
        if hasattr(a, "chave_grupo"):
            k = a.chave_grupo
            self.ocultos.symmetric_difference_update({k})
            self._desenhar_lote()
            return
        nomes = getattr(a, "nomes", None)
        if not nomes or self.res is None:
            return
        idx = getattr(ev, "ind", None)
        n = nomes[int(idx[0])] if idx is not None and len(idx) and len(nomes) > 1 else nomes[0]
        Inspetor(self, self.res, n).show()
