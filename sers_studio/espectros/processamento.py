"""Pré-processamento e métricas de espectros — mesmas escolhas do raman_analysis.py do projeto.

offset pela região sem luz (x < −15 cm⁻¹) · remoção de picos de 1 pixel (> 10 desvios
robustos) · Savitzky-Golay · linha de base ALS (Eilers & Boelens 2005) · ajuste de
lorentzianas de largura comum · filtro casado com teste nulo empírico (filtro deslocado).
"""
from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.optimize import curve_fit
from scipy.signal import medfilt, savgol_filter
from scipy.sparse.linalg import spsolve


def _eh_arquivo(v) -> bool:
    """True se v aponta para um arquivo existente. Texto com várias linhas nunca é caminho;
    em Python ≤ 3.11, Path(texto_longo).exists() levanta OSError (ENAMETOOLONG)."""
    if isinstance(v, Path):
        return v.exists()
    if isinstance(v, str) and "\n" not in v and len(v) < 4096:
        try:
            return Path(v).exists()
        except (OSError, ValueError):
            return False
    return False


def ler_espectro(caminho_ou_texto) -> tuple[np.ndarray, np.ndarray]:
    if _eh_arquivo(caminho_ou_texto):
        txt = Path(caminho_ou_texto).read_text(errors="replace")
    else:
        txt = str(caminho_ou_texto)
    a = np.loadtxt(io.StringIO(txt.replace(",", " ").replace(";", " ")))
    return a[:, 0], a[:, 1]


def ler_conjunto(origem) -> dict:
    """Lê uma pasta ou .zip de .txt de duas colunas. Devolve {nome: (x, y)}."""
    p = Path(origem)
    out = {}
    if p.suffix.lower() == ".zip":
        with zipfile.ZipFile(p) as z:
            for n in sorted(z.namelist()):
                if n.lower().endswith(".txt"):
                    out[Path(n).stem] = ler_espectro(z.read(n).decode(errors="replace"))
    else:
        for f in sorted(p.glob("*.txt")):
            out[f.stem] = ler_espectro(f)
    return out


_PAD = re.compile(r"(?P<vidro>[A-Za-z]+)-(?P<ag>\d\d)AG(?P<tt>-12h)?(?P<rod>-Rod)?(?:-(?P<conc>[0-9.eE+-]+)M)?_(?P<rep>\d+)")


def metadados_nome(nome: str) -> dict:
    """Interpreta nomes como TGZ-10AG-12h-Rod_1 ou TGZ-10AG-12h-Rod-1e-6M_3."""
    m = _PAD.match(nome)
    if not m:
        return {"nome": nome}
    d = m.groupdict()
    return {"nome": nome, "vidro": d["vidro"], "ag": int(d["ag"]), "tratamento": bool(d["tt"]),
            "rodamina": bool(d["rod"]), "conc_M": float(d["conc"]) if d["conc"] else None, "replica": int(d["rep"])}


def offset(x, y, limite=-15.0):
    sel = x < limite
    return float(np.median(y[sel])) if sel.sum() > 3 else float(np.percentile(y, 1))


def despike(y, thr=10.0):
    y = np.array(y, float)
    res = y - medfilt(y, 5)
    mad = 1.4826 * np.median(np.abs(res)) + 1e-12
    for i in np.where(res > thr * mad)[0]:
        if 2 <= i < len(y) - 2 and res[i - 1] < thr * mad and res[i + 1] < thr * mad:
            y[i] = np.median(y[i - 2:i + 3])
    return y


def als(y, lam=3e3, p=0.02, niter=15):
    L = len(y)
    D = sparse.diags([1.0, -2.0, 1.0], [0, -1, -2], shape=(L, L - 2))
    DD = lam * D.dot(D.T)
    w = np.ones(L)
    z = y
    for _ in range(niter):
        W = sparse.diags(w, 0, shape=(L, L))
        z = spsolve(sparse.csc_matrix(W + DD), w * y)
        w = p * (y > z) + (1 - p) * (y < z)
    return z


def suavizar(y, janela=9, ordem=2):
    return savgol_filter(y, janela, ordem)


def lorentz(x, c, w):
    return (0.5 * w) ** 2 / ((x - c) ** 2 + (0.5 * w) ** 2)


def ajustar_bandas(x, y, posicoes, janela=(1120, 1720), folga=10.0, w0=30.0):
    """Ajuste de lorentzianas de largura comum (posições livres ± folga) + reta."""
    sel = (x > janela[0]) & (x < janela[1])
    xx, yy = x[sel], y[sel]
    n = len(posicoes)

    def mod(xv, *p):
        w = p[0]
        out = p[1 + 2 * n] + p[2 + 2 * n] * (xv - xv.mean())
        for i in range(n):
            out = out + p[1 + i] * lorentz(xv, p[1 + n + i], w)
        return out
    p0 = [w0] + [max(np.interp(c, xx, yy), 1) for c in posicoes] + list(posicoes) + [0, 0]
    lo = [5] + [-np.inf] * n + [c - folga for c in posicoes] + [-np.inf, -np.inf]
    hi = [80] + [np.inf] * n + [c + folga for c in posicoes] + [np.inf, np.inf]
    p, cov = curve_fit(mod, xx, yy, p0=p0, bounds=(lo, hi), maxfev=20000)
    return {"largura": p[0], "amplitudes": p[1:1 + n], "posicoes": p[1 + n:1 + 2 * n],
            "erro_amp": np.sqrt(np.diag(cov))[1:1 + n], "modelo": mod(xx, *p), "x": xx}


def filtro_casado(x, y, molde_fn, janela=(1120, 1720), deslocamentos=None):
    """Amplitude por mínimos quadrados do molde + teste nulo empírico (molde deslocado).

    molde_fn(x, s) → molde deslocado de s cm⁻¹. Devolve amplitude, z empírico e p."""
    sel = (x > janela[0]) & (x < janela[1])
    xx, yy = x[sel], y[sel] - np.median(y[sel])

    def amp(s):
        t = molde_fn(xx, s)
        t = t - t.mean()
        return float(np.dot(t, yy) / np.dot(t, t))
    a0 = amp(0.0)
    desl = deslocamentos if deslocamentos is not None else np.r_[np.arange(-180, -24, 3), np.arange(25, 181, 3)]
    nulo = np.array([amp(s) for s in desl])
    z = (a0 - nulo.mean()) / (nulo.std() + 1e-12)
    p = (np.sum(nulo >= a0) + 1) / (len(nulo) + 1)
    return {"amplitude": a0, "z": float(z), "p": float(p), "nulo": nulo}


def preprocessar(x, y, offset_lim=-15.0):
    y = despike(y - offset(x, y, offset_lim))
    return y


def razao_raman_fluorescencia(x, y, molde_fn, banda=1363.0, janela=(850, 2100)):
    """Métrica robusta do lote: amplitude do filtro casado / nível de fluorescência na banda."""
    sel = (x > janela[0]) & (x < janela[1])
    base = np.zeros_like(y)
    base[sel] = als(y[sel])
    yb = y - base
    fc = filtro_casado(x, yb, molde_fn)
    fl = float(np.interp(banda, x, base))
    return {"amplitude": fc["amplitude"], "z": fc["z"], "p": fc["p"], "fluorescencia": fl,
            "razao_pct": 100 * fc["amplitude"] / fl if fl > 0 else np.nan, "linha_base": base}
