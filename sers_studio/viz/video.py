"""Vídeos e animações das simulações (MP4/WebM/GIF).

O ffmpeg do Fedora não traz libx264: o MP4 sai em H.264 pelo libopenh264 (com taxa de bits,
não aceita -crf); WebM pelo libvpx-vp9; GIF pelo Pillow como último recurso.
Cada função recebe uma função desenhar(fig, i) e o número de quadros.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import matplotlib
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

from . import estilo


def codificadores():
    if not shutil.which("ffmpeg"):
        return set()
    out = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    return {c for c in ("libopenh264", "libx264", "libvpx-vp9", "gif") if f" {c} " in out}


def gravar(caminho, desenhar, n_quadros, fps=24, tamanho=(8, 5), dpi=120, tema=None, progresso=None,
           taxa="4M"):
    """Renderiza n quadros com desenhar(fig, i) e grava em .mp4, .webm ou .gif."""
    estilo.aplicar(tema)
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    fig = Figure(figsize=tamanho, dpi=dpi)
    canvas = FigureCanvasAgg(fig)
    ext = caminho.suffix.lower()
    enc = codificadores()
    quadros_png = None
    if ext == ".gif" or not enc:
        from PIL import Image
        imgs = []
        for i in range(n_quadros):
            desenhar(fig, i)
            canvas.draw()
            imgs.append(Image.frombuffer("RGBA", canvas.get_width_height(), bytes(canvas.buffer_rgba())).convert("RGB"))
            if progresso:
                progresso(i + 1, n_quadros)
        if ext != ".gif":
            caminho = caminho.with_suffix(".gif")
        imgs[0].save(caminho, save_all=True, append_images=imgs[1:], duration=int(1000 / fps), loop=0, optimize=True)
        return caminho
    w, h = canvas.get_width_height()
    w2, h2 = w - w % 2, h - h % 2
    if ext == ".webm":
        vc = ["-c:v", "libvpx-vp9", "-b:v", taxa, "-pix_fmt", "yuv420p"]
    else:
        codec = "libx264" if "libx264" in enc else "libopenh264"
        vc = ["-c:v", codec, "-b:v", taxa, "-pix_fmt", "yuv420p"]
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{w}x{h}",
           "-r", str(fps), "-i", "-", "-vf", f"crop={w2}:{h2}:0:0"] + vc + [str(caminho)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for i in range(n_quadros):
            desenhar(fig, i)
            canvas.draw()
            p.stdin.write(bytes(canvas.buffer_rgba()))
            if progresso:
                progresso(i + 1, n_quadros)
    finally:
        p.stdin.close()
        p.wait()
    if p.returncode != 0:
        raise RuntimeError(f"ffmpeg falhou (código {p.returncode})")
    return caminho


# ------------------------------------------------------------ animações prontas
def animacao_harmonica(caminho, u, v, campo, contornos=None, n_quadros=48, titulo="campo", **kw):
    """Oscilação de um campo harmônico ao longo de um ciclo óptico (Re[E e^{−iωt}])."""
    from . import graficos
    import numpy as np
    vmax = float(np.nanmax(np.abs(campo)))

    def d(fig, i):
        fase = 2 * np.pi * i / n_quadros
        graficos.mapa_fasor(fig, u, v, campo, fase, f"{titulo} — fase {np.degrees(fase):.0f}°", vmax, contornos)
    return gravar(caminho, d, n_quadros, **kw)


def animacao_fdtd(caminho, sim, resultado, contornos=None, log=False, **kw):
    """Quadros de |E|² de uma corrida FDTD."""
    import numpy as np
    from . import graficos
    qs = resultado["quadros"]
    vmax = max(q.I.max() for q in qs)

    def d(fig, i):
        q = qs[i]
        graficos.mapa_campo(fig, sim.x, sim.z, np.maximum(q.I, vmax * 1e-6) if log else q.I,
                            f"FDTD — t = {q.t_fs:.1f} fs", log=log, contornos=contornos,
                            vmin=vmax * 1e-4 if log else 0, vmax=vmax, cbar_rotulo="|E|² (u.a.)")
    return gravar(caminho, d, len(qs), **kw)


def animacao_serie(caminho, xs, desenhar_estado, n_quadros=None, **kw):
    """Anima uma sequência de estados (ex.: dias de manchamento, profundidades de ataque)."""
    n = n_quadros or len(xs)
    return gravar(caminho, lambda fig, i: desenhar_estado(fig, xs[i]), n, **kw)


def rotacao_3d(caminho, desenhar_3d, n_quadros=72, elev=22, **kw):
    """Gira uma cena 3-D 360° (célula unitária, superfície de EF)."""
    def d(fig, i):
        desenhar_3d(fig, elev=elev, azim=-60 + 360 * i / n_quadros)
    return gravar(caminho, d, n_quadros, **kw)
