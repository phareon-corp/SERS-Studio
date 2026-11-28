#!/usr/bin/env bash
# ============================================================================
#  instalar.sh — instala o SERS-Studio no Linux, sem root.
#
#  1. cria um ambiente Python próprio (~/.local/share/sers-studio/venv) com
#     PySide6, numpy, scipy, matplotlib, PyYAML e Pillow;
#  2. cria o lançador "sers-studio", a entrada de menu e o ícone;
#  3. roda o diagnóstico (monta a janela fora da tela) e a validação rápida.
#
#  O lançador aponta para ESTE diretório (os dados ópticos vivem em
#  sers_studio/dados). Mover a pasta exige rodar ./instalar.sh de novo.
#  Rodar de novo é seguro. Vídeo: usa o ffmpeg do sistema se houver
#  (libopenh264/libx264 para MP4, libvpx-vp9 para WebM); sem ele, GIF.
# ============================================================================
set -euo pipefail
RAIZ="$(cd "$(dirname "$0")" && pwd)"
APPID="io.phareon.SersStudio"
BIN="$HOME/.local/bin"
DESK="$HOME/.local/share/applications"
ICONES="$HOME/.local/share/icons/hicolor/scalable/apps"
DADOS="${XDG_DATA_HOME:-$HOME/.local/share}/sers-studio"
VENV="$DADOS/venv"
etapa() { printf '\n\033[1m>> %s\033[0m\n' "$*"; }
info()  { printf '   %s\n' "$*"; }
aviso() { printf '   \033[33mATENÇÃO:\033[0m %s\n' "$*"; }
falha() { printf '\n\033[31m!! %s\033[0m\n' "$*" >&2; exit 1; }
mkdir -p "$DADOS"

etapa "1/3  Python e dependências (em $VENV)"
PY="${PYTHON:-python3}"
"$PY" -c 'import sys; sys.exit(sys.version_info < (3, 10))' || falha "é preciso Python 3.10+"
if ! "$VENV/bin/python" -c 'import PySide6, numpy, scipy, matplotlib, yaml, PIL' >/dev/null 2>&1; then
  rm -rf "$VENV"
  "$PY" -m venv "$VENV" || falha "não consegui criar o ambiente (falta python3-venv?)"
  "$VENV/bin/python" -m pip install -q --disable-pip-version-check --upgrade pip
  info "baixando PySide6, numpy, scipy, matplotlib, PyYAML e Pillow (~200 MB na primeira vez)"
  "$VENV/bin/python" -m pip install -q --disable-pip-version-check \
     "PySide6-Essentials>=6.5" "numpy>=1.24" "scipy>=1.11" "matplotlib>=3.8" "pyyaml>=6" "pillow>=10" \
     || falha "o pip não conseguiu instalar as dependências (sem internet?)"
fi
info "$("$VENV/bin/python" -c 'import sys, PySide6, scipy, matplotlib; print(f"Python {sys.version.split()[0]}, PySide6 {PySide6.__version__}, SciPy {scipy.__version__}, Matplotlib {matplotlib.__version__}")')"
command -v ffmpeg >/dev/null 2>&1 && info "ffmpeg: $(ffmpeg -hide_banner -encoders 2>/dev/null | grep -oE 'libopenh264|libx264|libvpx-vp9' | sort -u | tr '\n' ' ')" \
  || aviso "sem ffmpeg: os vídeos saem em GIF"

etapa "2/3  lançador, menu e ícone"
mkdir -p "$BIN" "$DESK" "$ICONES"
cat > "$BIN/sers-studio" <<EOF2
#!/usr/bin/env bash
# Gerado por instalar.sh do SERS-Studio. Não edite à mão.
export PYTHONPATH="$RAIZ\${PYTHONPATH:+:\$PYTHONPATH}"
exec "$VENV/bin/python" -m sers_studio "\$@"
EOF2
chmod +x "$BIN/sers-studio"
cat > "$DESK/$APPID.desktop" <<EOF2
[Desktop Entry]
Type=Application
Name=SERS-Studio
GenericName=Simulador SERS
Comment=Substratos SERS (vidro, polímero, sol-gel) e nanotags: Mie, dímero, DDA, FDFD, FDTD, calibração e estatística
Exec=$BIN/sers-studio
Icon=$APPID
Terminal=false
Categories=Science;Physics;Chemistry;Education;
Keywords=SERS;Raman;plasmônica;Mie;DDA;FDTD;FDFD;nanotag;vidro;telureto;
StartupNotify=true
StartupWMClass=SERS-Studio
Actions=validar;diagnostico;

[Desktop Action validar]
Name=Validar os motores
Exec=$BIN/sers-studio --validar

[Desktop Action diagnostico]
Name=Diagnóstico da instalação
Exec=$BIN/sers-studio --diagnostico
EOF2
cp "$RAIZ/data/$APPID.svg" "$ICONES/$APPID.svg"
command -v gtk-update-icon-cache >/dev/null 2>&1 && gtk-update-icon-cache -f "$HOME/.local/share/icons/hicolor" >/dev/null 2>&1 || true
command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database "$DESK" >/dev/null 2>&1 || true
command -v kbuildsycoca6 >/dev/null 2>&1 && kbuildsycoca6 --noincremental >/dev/null 2>&1 || true
info "lançador: $BIN/sers-studio"

etapa "3/3  conferência"
if QT_QPA_PLATFORM=offscreen timeout 300 "$BIN/sers-studio" --diagnostico >"$DADOS/diagnostico.log" 2>&1; then
  info "a interface monta sem erro"
else
  aviso "diagnóstico com problema — veja $DADOS/diagnostico.log"
fi
case ":$PATH:" in *":$BIN:"*) ;; *) aviso "$BIN não está no PATH; use o menu." ;; esac
printf '\n\033[32m>> pronto.\033[0m Procure "SERS-Studio" no menu, ou rode:  sers-studio\n'
printf '   Validação completa dos motores (1–3 min):  sers-studio --validar\n'
