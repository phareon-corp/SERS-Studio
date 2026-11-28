"""Ponto de entrada: interface gráfica e linha de comando.

    sers-studio                      abre a interface
    sers-studio --validar            roda a bateria de validação e grava docs/validacao.md
    sers-studio --exemplos PASTA     gera figuras, células e vídeos de demonstração
    sers-studio --capturar PASTA     capturas das telas (claro e escuro), sem abrir janela
    sers-studio --diagnostico        monta a janela fora da tela e confere dependências
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _app(tema=None):
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication
    from .ui import theme
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("SERS-Studio")
    app.setOrganizationName("Phareon")
    app.setDesktopFileName("io.phareon.SersStudio")
    tema = tema or QSettings("Phareon", "SERS-Studio").value("tema", "claro")
    theme.apply(app, tema)
    return app


def gui(tema=None):
    app = _app(tema)
    from .ui.janela import Janela
    j = Janela()
    j.show()
    return app.exec()


def validar():
    from .validacao import rodar
    L = rodar()
    for l in L:
        print(f"[{'ok' if l['ok'] else 'FORA'}] {l['motor']:12s} {l['caso']}: {l['calculado']} (ref. {l['referencia']})")
    print(f"{sum(l['ok'] for l in L)}/{len(L)} dentro da tolerância — docs/validacao.md")
    return 0 if all(l["ok"] for l in L) else 1


def diagnostico():
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    probs = []
    for mod in ("numpy", "scipy", "matplotlib", "PySide6", "yaml", "PIL"):
        try:
            __import__(mod)
        except Exception as e:
            probs.append(f"falta {mod}: {e}")
    try:
        app = _app()
        from .ui.janela import Janela
        j = Janela()
        for i in range(len(j.telas)):
            j.ir(i)
            app.processEvents()
    except Exception as e:
        import traceback
        probs.append(traceback.format_exc())
    from .viz.video import codificadores
    enc = codificadores()
    print("codificadores de vídeo:", ", ".join(sorted(enc)) or "nenhum (vídeos saem em GIF)")
    for p in probs:
        print("PROBLEMA:", p)
    print("ok" if not probs else "com problemas")
    return 0 if not probs else 1


def capturar(pasta):
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pasta = Path(pasta)
    pasta.mkdir(parents=True, exist_ok=True)
    from .ui import theme
    app = _app("claro")
    from .ui.janela import Janela, NAV
    from .ui.comum import PainelFigura
    j = Janela()
    j.resize(1440, 900)
    j.show()
    for tema in ("claro", "escuro"):
        theme.apply(app, tema)
        j._rotulo_tema()
        PainelFigura.redesenhar_todos()
        for i, n in enumerate(NAV):
            j.ir(i)
            for _ in range(5):
                app.processEvents()
            j.grab().save(str(pasta / f"{i:02d}-{n.lower()}-{tema}.png"))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="sers-studio")
    ap.add_argument("--validar", action="store_true")
    ap.add_argument("--diagnostico", action="store_true")
    ap.add_argument("--capturar", metavar="PASTA")
    ap.add_argument("--exemplos", metavar="PASTA")
    ap.add_argument("--tema", choices=["claro", "escuro"])
    a = ap.parse_args(argv)
    if a.validar:
        return validar()
    if a.diagnostico:
        return diagnostico()
    if a.capturar:
        return capturar(a.capturar)
    if a.exemplos:
        from .exemplos import gerar
        return gerar(a.exemplos, a.tema or "escuro")
    return gui(a.tema)


if __name__ == "__main__":
    sys.exit(main())
