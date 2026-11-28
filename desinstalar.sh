#!/usr/bin/env bash
# Remove lançador, menu, ícone e o ambiente Python. Não apaga este diretório nem as simulações salvas.
set -e
rm -f "$HOME/.local/bin/sers-studio" "$HOME/.local/share/applications/io.phareon.SersStudio.desktop" \
      "$HOME/.local/share/icons/hicolor/scalable/apps/io.phareon.SersStudio.svg"
rm -rf "${XDG_DATA_HOME:-$HOME/.local/share}/sers-studio"
echo "SERS-Studio desinstalado (o código e ~/Documentos/Phareon/Pesquisa-SERS/simulacoes ficaram)."
