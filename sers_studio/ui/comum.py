"""Componentes comuns da interface: formulário de parâmetros, painel de figura com
redesenho por tema, execução em segundo plano, tabela de valores e caixa de ressalvas."""
from __future__ import annotations

import traceback
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtCore import QObject, QThread, Qt, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QFrame, QHBoxLayout,
                               QHeaderView, QLabel, QLineEdit, QPlainTextEdit, QProgressBar, QPushButton,
                               QScrollArea, QSizePolicy, QSpinBox, QTableWidget, QTableWidgetItem, QTextBrowser,
                               QVBoxLayout, QWidget)

from ..nucleo.metodo import metodo_html
from ..nucleo.parametros import Parametro, Procedencia
from ..viz import estilo
from . import theme

PASTA_SAIDA = Path.home() / "Documentos" / "Phareon" / "Pesquisa-SERS" / "simulacoes"


# ------------------------------------------------------------------ parâmetros
class P(Parametro):
    """Parâmetro de formulário = ficha do núcleo (``nucleo.parametros.Parametro``).

    Mesma ordem posicional de antes (chave, rótulo, padrão, mín., máx., passo, opções,
    unidade, log, dica, decimais); significado, efeito, procedência, fonte e incerteza são
    opcionais."""


# ------------------------------------------------------------------ procedência e ajuda
class Selo(QLabel):
    """Selo colorido de procedência (letra + cor; a explicação no tooltip)."""

    def __init__(self, procedencia=Procedencia.PADRAO, nota="", parent=None, texto_longo=False):
        super().__init__(parent)
        self.setProperty("role", "selo")
        self.setFixedHeight(18)
        self.setMinimumWidth(18)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.definir(procedencia, nota, texto_longo)

    def definir(self, procedencia, nota="", texto_longo=False):
        p = Procedencia.de(procedencia)
        self.procedencia = p
        self.setText(p.rotulo if texto_longo else p.letra)
        self.setProperty("prov", p.value)
        self.setToolTip(f"{p.rotulo}: {p.explicacao}" + (f"\n{nota}" if nota else ""))
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        theme.restyle(self)


def legenda_selos(por_linha=3) -> QWidget:
    """Os seis selos com o nome de cada um (em grade, para caber na barra lateral)."""
    from PySide6.QtWidgets import QGridLayout
    w = QWidget()
    g = QGridLayout(w)
    g.setContentsMargins(0, 0, 0, 0)
    g.setHorizontalSpacing(theme.space("3"))
    g.setVerticalSpacing(theme.space("2"))
    for i, p in enumerate(Procedencia):
        r, c = divmod(i, por_linha)
        g.addWidget(Selo(p), r, 2 * c)
        lb = QLabel(p.rotulo)
        lb.setProperty("role", "hint")
        g.addWidget(lb, r, 2 * c + 1)
    g.setColumnStretch(2 * por_linha, 1)
    return w


class BotaoAjuda(QPushButton):
    """Botão "?" que abre a ficha do parâmetro num balão; o mesmo texto vai no tooltip."""

    def __init__(self, ficha: Parametro | str, parent=None):
        super().__init__("?", parent)
        self.setProperty("variant", "ajuda")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.texto = ficha.ajuda() if isinstance(ficha, Parametro) else str(ficha)
        self.titulo = ficha.rotulo if isinstance(ficha, Parametro) else "Ajuda"
        self.setToolTip(self.texto)
        self.clicked.connect(self.abrir)

    def abrir(self):
        from PySide6.QtWidgets import QMessageBox
        m = QMessageBox(self)
        m.setWindowTitle(self.titulo)
        m.setText(self.texto)
        m.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        m.open()


class PainelMetodo(QFrame):
    """"Como foi calculado": equação (Unicode), passos, hipóteses, validade e referências.

    Rolável e recolhível. ``mostrar(dict)`` aceita as chaves ``titulo``, ``equacao``,
    ``passos``, ``hipoteses``, ``validade``, ``referencias`` e ``parametros`` (lista de
    Parametro, que aparece com selo e valor)."""

    def __init__(self, parent=None, titulo="Como foi calculado", altura=220):
        super().__init__(parent)
        self.setProperty("role", "painel-metodo")
        v = QVBoxLayout(self)
        v.setContentsMargins(theme.space("6"), theme.space("4"), theme.space("6"), theme.space("4"))
        v.setSpacing(theme.space("2"))
        topo = QHBoxLayout()
        self.bt = QPushButton("▾ " + titulo)
        self.bt.setProperty("variant", "ghost")
        self.bt.setCheckable(True)
        self.bt.setChecked(True)
        self.bt.toggled.connect(self._alternar)
        self._titulo = titulo
        topo.addWidget(self.bt)
        topo.addStretch(1)
        v.addLayout(topo)
        self.texto = QTextBrowser()
        self.texto.setOpenExternalLinks(False)
        self.texto.setFrameShape(QFrame.Shape.NoFrame)
        self.texto.setMinimumHeight(80)
        self.texto.setMaximumHeight(altura)
        v.addWidget(self.texto)
        self.conteudo = {}

    def _alternar(self, aberto):
        self.texto.setVisible(aberto)
        self.bt.setText(("▾ " if aberto else "▸ ") + self._titulo)

    def mostrar(self, d: dict):
        self.conteudo = dict(d or {})
        self.texto.setHtml(metodo_html(self.conteudo, theme.color("ink-dim")))


class Formulario(QWidget):
    alterado = Signal()

    def __init__(self, especs: list[P], parent=None):
        super().__init__(parent)
        self.especs = {e.chave: e for e in especs}
        self.campos = {}
        self.selos = {}
        lay = QFormLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setVerticalSpacing(theme.space("4"))
        lay.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        for e in especs:
            w = self._campo(e)
            self.campos[e.chave] = w
            rot = QLabel(e.rotulo + (f" ({e.unidade})" if e.unidade else ""))
            rot.setProperty("role", "dim")
            rot.setWordWrap(True)
            rot.setFixedWidth(138)
            ajuda = e.ajuda() if isinstance(e, Parametro) else e.dica
            rot.setToolTip(ajuda)
            w.setToolTip(ajuda)
            linha = QWidget()
            hl = QHBoxLayout(linha)
            hl.setContentsMargins(0, 0, 0, 0)
            hl.setSpacing(theme.space("2"))
            hl.addWidget(w, 1)
            selo = Selo(getattr(e, "procedencia", Procedencia.PADRAO), getattr(e, "fonte", ""))
            self.selos[e.chave] = selo
            hl.addWidget(selo, 0, Qt.AlignmentFlag.AlignVCenter)
            hl.addWidget(BotaoAjuda(e), 0, Qt.AlignmentFlag.AlignVCenter)
            lay.addRow(rot, linha)

    def _campo(self, e: P):
        if e.opcoes is not None:
            w = QComboBox()
            for o in e.opcoes:
                w.addItem(str(o), o)
            i = [str(o) for o in e.opcoes].index(str(e.padrao)) if str(e.padrao) in [str(o) for o in e.opcoes] else 0
            w.setCurrentIndex(i)
            w.currentIndexChanged.connect(self.alterado)
            return w
        if isinstance(e.padrao, bool):
            w = QCheckBox()
            w.setChecked(e.padrao)
            w.toggled.connect(self.alterado)
            return w
        if isinstance(e.padrao, int) and not isinstance(e.padrao, bool):
            w = QSpinBox()
            w.setRange(int(e.minimo if e.minimo is not None else -10 ** 9), int(e.maximo if e.maximo is not None else 10 ** 9))
            w.setSingleStep(int(e.passo or 1))
            w.setValue(e.padrao)
            w.valueChanged.connect(self.alterado)
            return w
        if isinstance(e.padrao, float):
            if e.log or (e.padrao != 0 and abs(e.padrao) < 1e-2):
                w = QLineEdit(f"{e.padrao:g}")
                w.setProperty("role", "mono")
                w.editingFinished.connect(self.alterado)
                return w
            w = QDoubleSpinBox()
            dec = e.decimais
            if e.passo is not None and e.passo >= 1 or (e.passo is None and abs(e.padrao) >= 100):
                dec = 1
            elif e.passo is not None and e.passo >= 0.05:
                dec = 2
            elif e.passo is None and (float(e.padrao).is_integer() or abs(e.padrao) >= 10):
                dec = 1
            w.setDecimals(dec)
            w.setRange(e.minimo if e.minimo is not None else -1e12, e.maximo if e.maximo is not None else 1e12)
            w.setSingleStep(e.passo or max(abs(e.padrao) / 10, 0.01))
            w.setValue(e.padrao)
            w.valueChanged.connect(self.alterado)
            return w
        w = QLineEdit(str(e.padrao))
        w.editingFinished.connect(self.alterado)
        return w

    def valores(self) -> dict:
        out = {}
        for k, w in self.campos.items():
            e = self.especs[k]
            if isinstance(w, QComboBox):
                out[k] = w.currentData()
            elif isinstance(w, QCheckBox):
                out[k] = w.isChecked()
            elif isinstance(w, (QSpinBox, QDoubleSpinBox)):
                out[k] = w.value()
            else:
                t = w.text().strip()
                if isinstance(e.padrao, float):
                    try:
                        out[k] = float(t.replace(",", "."))
                    except ValueError:
                        out[k] = e.padrao
                elif isinstance(e.padrao, (list, tuple)):
                    out[k] = [x.strip() for x in t.split(",") if x.strip()]
                else:
                    out[k] = t
        return out

    def definir(self, **kw):
        for k, v in kw.items():
            w = self.campos.get(k)
            if w is None:
                continue
            if isinstance(w, QComboBox):
                i = w.findData(v)
                if i >= 0:
                    w.setCurrentIndex(i)
            elif isinstance(w, QCheckBox):
                w.setChecked(bool(v))
            elif isinstance(w, (QSpinBox, QDoubleSpinBox)):
                w.setValue(v)
            else:
                w.setText(f"{v:g}" if isinstance(v, float) else str(v))


# ------------------------------------------------------------------ figura
class PainelFigura(QWidget):
    """Canvas matplotlib que guarda a última função de desenho e redesenha ao mudar o tema."""
    vivos = []

    def __init__(self, parent=None, tamanho=(7, 5), barra=True):
        super().__init__(parent)
        self.fig = Figure(figsize=tamanho)
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self._lay = lay
        self.barra = None
        self._tema_barra = None
        if barra:
            self._nova_barra()
        lay.addWidget(self.canvas, 1)
        self._desenho = None
        self.canvas.mpl_connect("resize_event", lambda ev: self._reajustar())
        PainelFigura.vivos.append(self)

    def _reajustar(self):
        """Recalcula margens ao redimensionar (rótulos não cortam em janelas pequenas)."""
        import warnings
        if any(getattr(a, "name", "") == "3d" for a in self.fig.axes):
            return
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                self.fig.tight_layout()
            except Exception:
                pass

    def _nova_barra(self):
        """A barra do matplotlib escolhe ícones claros/escuros pela paleta do widget na criação."""
        from PySide6.QtGui import QPalette
        if self.barra is not None:
            self._lay.removeWidget(self.barra)
            self.barra.deleteLater()
        pal = self.palette()
        pal.setColor(QPalette.ColorRole.Window, theme.qcolor("bg"))
        pal.setColor(QPalette.ColorRole.Button, theme.qcolor("bg"))
        pal.setColor(QPalette.ColorRole.WindowText, theme.qcolor("ink"))
        self.setPalette(pal)
        self.barra = NavigationToolbar2QT(self.canvas, self)
        self.barra.setIconSize(self.barra.iconSize() * 0.8)
        self._lay.insertWidget(0, self.barra)
        self._tema_barra = theme.current()

    def desenhar(self, fn):
        """fn(fig) — guardada para redesenho no outro tema."""
        self._desenho = fn
        self.redesenhar()

    def redesenhar(self):
        estilo.aplicar(theme.current())
        if self.barra is not None and self._tema_barra != theme.current():
            self._nova_barra()
        self.fig.set_facecolor(estilo.paleta()["bg"])
        if self._desenho:
            try:
                self._desenho(self.fig)
            except Exception as e:
                self.fig.clear()
                ax = self.fig.add_subplot(111)
                ax.axis("off")
                ax.text(0.02, 0.5, f"erro ao desenhar: {e}", color=estilo.paleta()["accent"])
        self.canvas.draw_idle()

    def salvar(self, caminho):
        """PNG em 300 dpi; PDF/SVG vetoriais (pela extensão)."""
        self.fig.savefig(caminho, facecolor=self.fig.get_facecolor(), dpi=300, bbox_inches="tight")

    @classmethod
    def redesenhar_todos(cls):
        for p in list(cls.vivos):
            try:
                p.redesenhar()
            except RuntimeError:
                cls.vivos.remove(p)


# ------------------------------------------------------------------ execução em segundo plano
class _Trabalhador(QObject):
    terminou = Signal(object)
    falhou = Signal(str)
    progresso = Signal(int, int)

    def __init__(self, fn, kwargs):
        super().__init__()
        self.fn, self.kwargs = fn, kwargs

    def rodar(self):
        try:
            if "progresso" in self.fn.__code__.co_varnames if hasattr(self.fn, "__code__") else False:
                r = self.fn(progresso=lambda i, n: self.progresso.emit(int(i), int(n)), **self.kwargs)
            else:
                r = self.fn(**self.kwargs)
            self.terminou.emit(r)
        except Exception:
            self.falhou.emit(traceback.format_exc())


class Execucao(QObject):
    """Roda fn(**kwargs) numa QThread; chama ao_terminar(resultado) no laço principal."""
    ativos = []

    def __init__(self, fn, ao_terminar, ao_falhar=None, barra: QProgressBar | None = None, **kwargs):
        super().__init__()
        self.th = QThread()
        self.w = _Trabalhador(fn, kwargs)
        self.w.moveToThread(self.th)
        self.th.started.connect(self.w.rodar)
        self.w.terminou.connect(ao_terminar)
        self.w.falhou.connect(ao_falhar or (lambda tb: print(tb)))
        self.w.terminou.connect(self._fim)
        self.w.falhou.connect(self._fim)
        self.barra = barra
        if barra is not None:
            barra.setRange(0, 0)
            barra.show()
            self.w.progresso.connect(self._prog)
        Execucao.ativos.append(self)
        self.th.start()

    def _prog(self, i, n):
        if self.barra is not None:
            self.barra.setRange(0, n)
            self.barra.setValue(i)

    def _fim(self, *_):
        if self.barra is not None:
            self.barra.setRange(0, 1)
            self.barra.setValue(1)
            self.barra.hide()
        self.th.quit()
        self.th.wait()
        if self in Execucao.ativos:
            Execucao.ativos.remove(self)


# ------------------------------------------------------------------ peças de texto
def rotulo(texto, papel="dim", wrap=True):
    l = QLabel(texto)
    l.setProperty("role", papel)
    l.setWordWrap(wrap)
    l.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    return l


def titulo_secao(eyebrow, titulo, texto=None):
    w = QWidget()
    v = QVBoxLayout(w)
    v.setContentsMargins(0, 0, 0, theme.space("6"))
    v.setSpacing(theme.space("2"))
    e = QLabel(eyebrow.upper())
    e.setProperty("role", "eyebrow")
    t = QLabel(titulo)
    t.setProperty("role", "title")
    t.setWordWrap(True)
    v.addWidget(e)
    v.addWidget(t)
    if texto:
        v.addWidget(rotulo(texto))
    return w


def botao(texto, variante="ghost", ao_clicar=None):
    b = QPushButton(texto)
    b.setProperty("variant", variante)
    b.setCursor(Qt.CursorShape.PointingHandCursor)
    if ao_clicar:
        b.clicked.connect(ao_clicar)
    return b


class TabelaValores(QTableWidget):
    def __init__(self, parent=None):
        super().__init__(0, 2, parent)
        self.setHorizontalHeaderLabels(["grandeza", "valor"])
        self.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.verticalHeader().hide()
        self.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)

    def preencher(self, d: dict):
        self.setRowCount(0)
        for k, v in d.items():
            r = self.rowCount()
            self.insertRow(r)
            self.setItem(r, 0, QTableWidgetItem(str(k)))
            if isinstance(v, (float, np.floating)):
                s = f"{v:.4g}"
            elif isinstance(v, (list, tuple, np.ndarray)):
                s = ", ".join(f"{x:.3g}" if isinstance(x, (float, np.floating)) else str(x) for x in list(v)[:8])
            else:
                s = str(v)
            it = QTableWidgetItem(s)
            it.setFont(theme.font("mono", "small"))
            self.setItem(r, 1, it)


class CaixaNotas(QPlainTextEdit):
    def __init__(self, parent=None, altura=120):
        super().__init__(parent)
        self.setReadOnly(True)
        self.setMaximumHeight(altura)
        self.setProperty("role", "mono")

    def mostrar(self, avisos=(), ressalvas=(), extra=""):
        linhas = []
        for a in avisos:
            linhas.append(f"! {a}")
        for r in ressalvas:
            linhas.append(f"· {r}")
        if extra:
            linhas.append(extra)
        self.setPlainText("\n".join(linhas))


def rolavel(w):
    s = QScrollArea()
    s.setWidgetResizable(True)
    s.setWidget(w)
    s.setFrameShape(QFrame.Shape.NoFrame)
    return s


def pedir_caminho_saida(parent, sugestao, filtro):
    PASTA_SAIDA.mkdir(parents=True, exist_ok=True)
    p, _ = QFileDialog.getSaveFileName(parent, "Salvar", str(PASTA_SAIDA / sugestao), filtro)
    return p


def erro_dialogo(parent, tb):
    from PySide6.QtWidgets import QMessageBox
    m = QMessageBox(parent)
    m.setWindowTitle("A simulação falhou")
    m.setText(tb.strip().splitlines()[-1] if tb else "erro")
    m.setDetailedText(tb)
    m.exec()


class Tela(QWidget):
    """Base: barra lateral de parâmetros (rolável) + área principal."""
    titulo = "Tela"
    eyebrow = ""
    descricao = ""

    def __init__(self, janela=None):
        super().__init__()
        self.janela = janela
        raiz = QHBoxLayout(self)
        raiz.setContentsMargins(0, 0, 0, 0)
        raiz.setSpacing(0)
        lado = QWidget()
        lado.setProperty("surface", "raised")
        lado.setMinimumWidth(250)
        self.lado = QVBoxLayout(lado)
        self.lado.setContentsMargins(theme.space("10"), theme.space("10"), theme.space("10"), theme.space("10"))
        self.lado.setSpacing(theme.space("6"))
        self.lado.addWidget(titulo_secao(self.eyebrow, self.titulo, self.descricao))
        sc = rolavel(lado)
        sc.setMinimumWidth(270)
        sc.setMaximumWidth(theme.dimension("sidebar-width") + 120)
        sc.viewport().setProperty("surface", "raised")
        sc.setProperty("surface", "raised")
        from PySide6.QtWidgets import QSplitter
        self.divisor = QSplitter(Qt.Orientation.Horizontal)
        self.divisor.setChildrenCollapsible(False)
        self.divisor.addWidget(sc)
        self.principal = QWidget()
        self.corpo = QVBoxLayout(self.principal)
        self.corpo.setContentsMargins(theme.space("10"), theme.space("8"), theme.space("10"), theme.space("8"))
        self.corpo.setSpacing(theme.space("6"))
        self.divisor.addWidget(self.principal)
        self.divisor.setStretchFactor(0, 0)
        self.divisor.setStretchFactor(1, 1)
        self.divisor.setSizes([theme.dimension("sidebar-width") + 30, 1100])
        raiz.addWidget(self.divisor, 1)
        self.barra = QProgressBar()
        self.barra.hide()
        self.corpo.addWidget(self.barra)

    def status(self, msg):
        if self.janela is not None:
            self.janela.status(msg)
