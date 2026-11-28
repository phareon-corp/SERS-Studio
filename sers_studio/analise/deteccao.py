"""Detecção do analito: filtro casado com nulo empírico, razão Raman/fluorescência, emissão
e série diluída (porte de raman_serie_diluicao.py, sem pandas).

Filtro casado (mesmo do relatório): o resíduo sem linha de base é interpolado numa grade
fina; a amplitude é a projeção por mínimos quadrados do molde (média removida, só onde o
molde > máscara·máximo). O nulo é a mesma amplitude com o molde deslocado para longe das
bandas (±25…180 cm⁻¹ de 3 em 3 → 104 posições); z e p empíricos vêm desse nulo.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
from scipy.signal import savgol_filter

from .ajuste import carregar_molde, f_lorentz


# ====================================================================== molde
@dataclass
class MoldeFiltro:
    posicoes: np.ndarray
    rel: np.ndarray
    fwhm: float
    nome: str = ""

    @classmethod
    def de_molde(cls, nome) -> "MoldeFiltro":
        m = carregar_molde(nome)
        pos = np.array([b.get("pos_medida", b["centro"]) for b in m["bandas"]], float)
        rel = np.array([b.get("rel", 1.0) for b in m["bandas"]], float)
        return cls(pos, rel, float(m.get("filtro_fwhm", m["bandas"][0].get("w0", 20))), m.get("nome", str(nome)))

    def avaliar(self, x, s=0.0):
        return sum(a * f_lorentz(x, 1.0, c + s, self.fwhm) for a, c in zip(self.rel, self.posicoes))


def deslocamentos_padrao(de=25.0, ate=180.0, passo=3.0):
    """Deslocamentos do nulo: −ate…−de e de…ate, de 'passo' em 'passo' (relatório: 104 posições)."""
    return np.r_[np.arange(-ate, -de + 1, passo), np.arange(de, ate + 1, passo)]


def filtro_casado(x, r, molde: MoldeFiltro, grade=(900.0, 2000.0, 0.5), mascara=0.02, deslocamentos=None):
    """Amplitude do molde no resíduo r(x), z e p empíricos. Igual ao raman_analysis.py."""
    g = np.arange(grade[0], grade[1], grade[2])
    rr0 = np.interp(g, x, r)

    def amp(s):
        t = molde.avaliar(g, s)
        m_ = t > mascara
        tt = t - t[m_].mean()
        rr = rr0 - rr0[m_].mean()
        return float(np.dot(rr[m_], tt[m_]) / np.dot(tt[m_], tt[m_]))
    a0 = amp(0.0)
    desl = deslocamentos if deslocamentos is not None else deslocamentos_padrao()
    nulo = np.array([amp(s) for s in desl])
    z = (a0 - nulo.mean()) / (nulo.std() + 1e-300)
    p = (np.sum(nulo >= a0) + 1) / (len(nulo) + 1)
    return {"amplitude": a0, "z": float(z), "p": float(p), "nulo": nulo, "n_nulo": int(len(nulo))}


def pico_emissao(x, y, laser_nm=None, sg=(41, 2), faixa=(200.0, 3790.0)):
    ys = savgol_filter(y, int(sg[0]), int(sg[1]))
    mm = (x > faixa[0]) & (x < faixa[1])
    i = int(np.argmax(np.where(mm, ys, -1e300)))
    c = float(x[i])
    nm = 1e7 / (1e7 / laser_nm - c) if laser_nm else float("nan")
    return {"em_pico_cm": c, "em_pico_contagens": float(ys[i]), "em_pico_nm": nm}


# ====================================================================== série diluída
_UNID = {"m": 1e-3, "u": 1e-6, "µ": 1e-6, "μ": 1e-6, "n": 1e-9, "p": 1e-12}


def interpretar_serie(nome: str) -> dict:
    """Mesmas regras de raman_serie_diluicao.py: NNAG, -<n>h, -Rod, 1e-6M / 10uM / 100nM, _<réplica>."""
    d = {"nome": nome}
    m = re.search(r"(\d\d)AG", nome, re.I)
    d["ag"] = int(m.group(1)) if m else None
    m = re.search(r"-(\d+)h", nome)
    d["ht_h"] = int(m.group(1)) if m else 0
    d["rod"] = bool(re.search(r"-Rod", nome, re.I))
    m = re.search(r"(\d+(?:[.,]\d+)?)[eE]([-+]?\d+)\s*M", nome)
    if m:
        d["conc_M"] = float(m.group(1).replace(",", ".")) * 10 ** int(m.group(2))
    else:
        m = re.search(r"(\d+(?:[.,]\d+)?)\s*([munpµμ])M", nome)
        d["conc_M"] = float(m.group(1).replace(",", ".")) * _UNID[m.group(2)] if m else None
    m = re.search(r"_(\d+)$", nome)
    d["rep"] = int(m.group(1)) if m else 1
    return d


def resumo_serie(linhas: list[dict], chave_grupo="grupo", limiar_p=0.02, fluor_min=200.0) -> dict:
    """linhas: dicts com grupo, conc_M, amplitude, p, fluorescencia, razao_pct, em_pico_nm.

    Devolve {'resumo': [...], 'lod': {grupo: M}, 'ef': [...], 'inclinacao': {grupo: k}}."""
    from collections import defaultdict
    G = defaultdict(list)
    for l in linhas:
        if l.get("conc_M") is None or not np.isfinite(l.get("conc_M", np.nan)):
            continue
        G[(l[chave_grupo], l["conc_M"])].append(l)
    resumo = []
    for (g, c), ls in sorted(G.items(), key=lambda kv: (str(kv[0][0]), kv[0][1])):
        amp = np.array([l["amplitude"] for l in ls])
        det = np.array([l["p"] <= limiar_p for l in ls])
        fl = np.array([l["fluorescencia"] for l in ls])
        ok = fl > fluor_min
        rz = np.array([l["razao_pct"] for l in ls])[ok]
        em = np.array([l.get("em_pico_nm", np.nan) for l in ls])[ok]
        resumo.append({"grupo": g, "conc_M": c, "n": len(ls), "amp_mediana": float(np.median(amp)),
                       "amp_cv": float(amp.std(ddof=1) / abs(amp.mean())) if len(amp) > 1 and amp.mean() else np.nan,
                       "frac_deteccao": float(det.mean()), "fluor_mediana": float(np.median(fl)),
                       "razao_mediana": float(np.median(rz)) if len(rz) else np.nan,
                       "em_nm_mediana": float(np.median(em)) if len(em) else np.nan, "n_fluor": int(ok.sum())})
    lod, incl = {}, {}
    for g in sorted({r["grupo"] for r in resumo}, key=str):
        rs = sorted([r for r in resumo if r["grupo"] == g], key=lambda r: r["conc_M"])
        det = [r["conc_M"] for r in rs if r["frac_deteccao"] >= 0.5]
        lod[g] = min(det) if det else None
        pos = [r for r in rs if r["amp_mediana"] > 0]
        if len(pos) >= 3:
            incl[g] = float(np.polyfit(np.log10([r["conc_M"] for r in pos]), np.log10([r["amp_mediana"] for r in pos]),
                                       1)[0])
    # EF analítico contra a referência sem metal (grupo que começa com '00AG')
    ef = []
    ref = sorted([r for r in resumo if str(r["grupo"]).startswith("00AG")], key=lambda r: r["conc_M"])
    if ref:
        okref = [r for r in ref if r["frac_deteccao"] >= 0.5]
        r0 = okref[-1] if okref else ref[-1]
        obs = "referência detectada" if okref else "REFERÊNCIA NÃO DETECTADA: EF é limite inferior indicativo"
        a0 = max(r0["amp_mediana"], 1e-9)
        for r in resumo:
            if str(r["grupo"]).startswith("00AG"):
                continue
            ef.append({"grupo": r["grupo"], "conc_M": r["conc_M"],
                       "EF_analitico": (r["amp_mediana"] / r["conc_M"]) / (a0 / r0["conc_M"]),
                       "referencia": f"{r0['grupo']} @ {r0['conc_M']:g} M", "obs": obs,
                       "referencia_ok": bool(okref)})
    return {"resumo": resumo, "lod": lod, "ef": ef, "inclinacao": incl}


METODO_DETECCAO = {
    "titulo": "Detecção do analito",
    "equacao": ["A = Σ (r − r̄)(t − t̄) / Σ (t − t̄)²  sobre a grade onde t > máscara",
                "z = (A₀ − média(A_nulo)) / DP(A_nulo);   p = (#{A_nulo ≥ A₀} + 1)/(N + 1)",
                "razão R/F (%) = 100 · A / F(1363),  F = linha de base ALS na banda",
                "EF analítico = (I_SERS / C_SERS) / (I_ref / C_ref)"],
    "passos": ["Remove a linha de base do ramo escolhido (ALS na janela do analito).",
               "Interpola o resíduo numa grade fina e projeta o molde (média removida).",
               "Repete com o molde deslocado para longe das bandas → distribuição nula empírica.",
               "Lê a fluorescência como o valor da linha de base na banda principal.",
               "Série diluída: detecção = p ≤ limiar; LOD = menor concentração com ≥ 50 % detectados; "
               "inclinação log-log da amplitude; EF contra o grupo sem metal."],
    "hipoteses": ["O molde (posições, larguras e proporções) vale para todas as amostras.",
                  "Deslocar o molde ±25–180 cm⁻¹ amostra só ruído e fundo (sem outras bandas do analito)."],
    "validade": ["Com só 104 deslocamentos, p mínimo = 1/105 ≈ 0,0095.",
                 "Bandas do substrato que caiam sob o molde deslocado inflam o nulo (z menor).",
                 "A razão R/F é piso do EF se o corante está em multicamada (só a 1ª camada é intensificada).",
                 "EF analítico sem referência detectada é só limite inferior."],
    "referencias": ["Relatório Analise_Raman_TGZ, seção 5", "raman_serie_diluicao.py",
                    "Le Ru et al., J. Phys. Chem. C 111 (2007) 13794 — definições de EF"],
}
