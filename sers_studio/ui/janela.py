"""Janela principal: cabeçalho com marca e alternância de tema, navegação lateral, telas."""
from __future__ import annotations

from PySide6.QtCore import QSettings, Qt
from PySide6.QtWidgets import (QApplication, QButtonGroup, QHBoxLayout, QLabel, QMainWindow, QPushButton,
                               QStackedWidget, QVBoxLayout, QWidget)

from . import theme
from .comum import PainelFigura
from .telas_a import TelaCelula, TelaInicio, TelaMateriais, TelaSolvers
from .telas_b import TelaDispositivos, TelaEspectrometro, TelaTempo
from .tela_analisador import TelaAnalisador
from .telas_c import TelaCalibracao, TelaEstatistica, TelaValidacao

NAV = ["Início", "Materiais", "Célula", "Solvers", "Dispositivos", "Tempo", "Espectrômetro", "Analisador", "Calibração",
       "Estatística", "Validação"]


class Janela(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SERS-Studio")
        self.setMinimumSize(960, 640)
        self.celula = None
        self.resultados = {}
        raiz = QWidget()
        v = QVBoxLayout(raiz)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        # cabeçalho
        cab = QWidget()
        cab.setProperty("surface", "chrome")
        cab.setFixedHeight(theme.dimension("header-height"))
        h = QHBoxLayout(cab)
        h.setContentsMargins(20, 0, 20, 0)
        marca = QLabel("SERS-Studio")
        marca.setProperty("role", "brand")
        h.addWidget(marca)
        self.sub = QLabel("PHAREON · simulação de substratos e nanotags SERS")
        self.sub.setProperty("role", "eyebrow")
        h.addWidget(self.sub)
        h.addStretch(1)
        self.bt_tema = QPushButton()
        self.bt_tema.setProperty("variant", "ghost")
        self.bt_tema.clicked.connect(self.alternar_tema)
        h.addWidget(self.bt_tema)
        v.addWidget(cab)
        # navegação
        nav = QWidget()
        nav.setProperty("surface", "raised")
        nav.setFixedHeight(theme.dimension("nav-height"))
        hn = QHBoxLayout(nav)
        hn.setContentsMargins(12, 0, 12, 0)
        hn.setSpacing(2)
        self.grupo = QButtonGroup(self)
        self.grupo.setExclusive(True)
        for i, n in enumerate(NAV):
            b = QPushButton(n)
            b.setProperty("variant", "nav")
            b.setCheckable(True)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            self.grupo.addButton(b, i)
            hn.addWidget(b)
        hn.addStretch(1)
        self.grupo.idClicked.connect(self.ir)
        v.addWidget(nav)
        self.pilha = QStackedWidget()
        self.telas = [TelaInicio(self), TelaMateriais(self), TelaCelula(self), TelaSolvers(self), TelaDispositivos(self),
                      TelaTempo(self), TelaEspectrometro(self), TelaAnalisador(self), TelaCalibracao(self), TelaEstatistica(self),
                      TelaValidacao(self)]
        for t in self.telas:
            self.pilha.addWidget(t)
        v.addWidget(self.pilha, 1)
        self.setCentralWidget(raiz)
        self.statusBar().showMessage("pronto")
        self.ir(0)
        self._rotulo_tema()

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self.sub.setVisible(self.width() >= 1200)

    def ir(self, i):
        self.pilha.setCurrentIndex(i)
        b = self.grupo.button(i)
        if b:
            b.setChecked(True)

    def status(self, msg):
        self.statusBar().showMessage(str(msg), 15000)

    def _rotulo_tema(self):
        self.bt_tema.setText("tema escuro" if theme.current() == "claro" else "tema claro")

    def alternar_tema(self):
        novo = "escuro" if theme.current() == "claro" else "claro"
        theme.apply(QApplication.instance(), novo)
        QSettings("Phareon", "SERS-Studio").setValue("tema", novo)
        self._rotulo_tema()
        PainelFigura.redesenhar_todos()
