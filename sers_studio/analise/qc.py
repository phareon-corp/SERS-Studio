"""Controle de qualidade por espectro e por lote, e calibração opcional por padrão.

Por espectro: offset do detector e ruído de escuro (região antes do laser), linha do laser
(gaussiana + constante), saturação, raios cósmicos, SNR de uma banda, passo do eixo.
Por lote: semáforo e lista de discrepantes com motivo.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import curve_fit
from scipy.signal import medfilt

from ..nucleo.parametros import Parametro, Procedencia, ficha

P_ = Procedencia.PADRAO
FICHAS_QC = [
    ficha("offset_limite", "limite da região escura", -15.0, "cm⁻¹",
          "Pontos com deslocamento abaixo deste valor (antes da linha do laser) medem o offset e o ruído do detector.",
          "Mais negativo: menos pontos, estimativa mais ruidosa; perto de zero: a asa do laser contamina.", P_,
          "raman_analysis.py (relatório Analise_Raman_TGZ)"),
    ficha("laser_min", "janela do laser (mín.)", -30.0, "cm⁻¹", "Início da janela onde a linha do laser é ajustada.",
          "", P_),
    ficha("laser_max", "janela do laser (máx.)", 40.0, "cm⁻¹", "Fim da janela onde a linha do laser é ajustada.", "", P_),
    ficha("saturacao", "limite de saturação", 0.0, "contagens",
          "Contagem a partir da qual o detector satura. 0 = detectar platô (≥ 3 pontos iguais ao máximo).",
          "Espectros saturados têm alturas e razões erradas.", P_),
    ficha("despike_limiar", "limiar de raio cósmico", 10.0, "× desvio robusto",
          "Um pico de 1 pixel acima de limiar × 1,4826·MAD do resíduo da mediana móvel é raio cósmico.",
          "Menor: pega mais picos (e pode cortar banda fina); maior: deixa passar raios fracos.", P_,
          "raman_analysis.py"),
    ficha("snr_banda", "banda para SNR", 750.0, "cm⁻¹", "Banda onde a razão sinal/ruído é medida.", "", P_),
    ficha("snr_meia_janela", "meia janela da SNR", 60.0, "cm⁻¹",
          "Meia largura da janela da banda; a linha de base local é a reta entre as bordas.", "", P_),
    ficha("snr_min", "SNR mínima", 10.0, "", "Abaixo disto o espectro recebe aviso.", "", P_),
]


def fichas_qc(valores: dict | None = None) -> list[Parametro]:
    v = valores or {}
    return [f.com(padrao=type(f.padrao)(v[f.chave])) if f.chave in v else f for f in FICHAS_QC]


def _gauss_c(x, a, c, w, b):
    return a * np.exp(-0.5 * ((x - c) / w) ** 2) + b


def contar_raios(y, limiar=10.0, janela=5, x=None, excluir=None, local=31):
    """Índices de raios cósmicos: picos de 1 pixel acima de limiar × ruído robusto LOCAL.

    O despike do relatório usa o MAD global (dominado pelas regiões planas); sobre bandas
    fortes o ruído de disparo é maior e ele troca pontos que não são raios. Aqui o ruído é
    estimado por segundas diferenças, σ = 1,4826·mediana|Δ²y|/√6, numa janela móvel de
    ``local`` pontos (o resíduo da mediana móvel dá zero em encostas e não serve), e a
    janela do laser é ignorada."""
    from scipy.ndimage import median_filter
    y = np.asarray(y, float)
    res = y - medfilt(y, janela)
    d2 = np.abs(np.convolve(y, [1.0, -2.0, 1.0], mode="same"))
    d2[0] = d2[-1] = np.median(d2)
    sig = 1.4826 * median_filter(d2, size=int(local), mode="nearest") / np.sqrt(6.0)
    sig = np.maximum(sig, 1e-12)
    out = []
    for i in np.where(res > limiar * sig)[0]:
        if not (2 <= i < len(y) - 2):
            continue
        if res[i - 1] < limiar * sig[i] and res[i + 1] < limiar * sig[i]:
            if x is not None and excluir is not None and excluir[0] < x[i] < excluir[1]:
                continue
            out.append(int(i))
    return out


def saturacao(y, limite=0.0):
    """(saturado, n_pontos). limite > 0: pontos ≥ limite; 0: platô de ≥ 3 pontos iguais ao máximo."""
    y = np.asarray(y, float)
    if limite and limite > 0:
        n = int(np.sum(y >= limite))
        return n > 0, n
    m = y.max()
    eq = np.isclose(y, m, rtol=0, atol=1e-9)
    # maior sequência contígua no máximo
    best = cur = 0
    for v in eq:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best >= 3, int(eq.sum()) if best >= 3 else 0


def snr_banda(x, y, centro, meia):
    """Altura da banda sobre a reta entre as bordas, dividida pelo ruído (segundas diferenças)."""
    sel = (x > centro - meia) & (x < centro + meia)
    if sel.sum() < 5:
        return float("nan"), float("nan"), float("nan")
    xx, yy = x[sel], y[sel]
    base = np.interp(xx, [xx[0], xx[-1]], [yy[:3].mean(), yy[-3:].mean()])
    alt = float(np.interp(centro, xx, yy - base))
    ruido = float(1.4826 * np.median(np.abs(np.diff(yy, 2))) / np.sqrt(6)) + 1e-12
    return alt / ruido, alt, ruido


@dataclass
class QCEspectro:
    nome: str
    offset: float
    ruido_escuro: float
    laser_c: float
    laser_fwhm: float
    laser_amp: float
    saturado: bool
    n_saturados: int
    raios: int
    snr: float
    passo_ini: float
    passo_fim: float
    n_pontos: int
    x_min: float
    x_max: float
    estado: str = "ok"
    motivos: list = field(default_factory=list)

    def linha(self) -> dict:
        return {"nome": self.nome, "offset": self.offset, "ruido_escuro": self.ruido_escuro, "laser_c": self.laser_c,
                "laser_fwhm": self.laser_fwhm, "laser_amp": self.laser_amp, "saturado": self.saturado,
                "n_saturados": self.n_saturados, "raios_cosmicos": self.raios, "snr": self.snr,
                "passo_ini": self.passo_ini, "passo_fim": self.passo_fim, "n_pontos": self.n_pontos,
                "x_min": self.x_min, "x_max": self.x_max, "estado": self.estado, "motivos": "; ".join(self.motivos)}


def qc_espectro(nome, x, y, cfg: dict | None = None) -> QCEspectro:
    c = {f.chave: f.padrao for f in FICHAS_QC}
    c.update(cfg or {})
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    pre = x < c["offset_limite"]
    motivos = []
    if pre.sum() > 3:
        off = float(np.median(y[pre]))
        sd = float(np.std(y[pre] - off))
    else:
        off, sd = float(np.percentile(y, 1)), float("nan")
        motivos.append("sem região escura antes do laser: offset pelo percentil 1")
    lz = (x > c["laser_min"]) & (x < c["laser_max"])
    lc = lf = la = float("nan")
    if lz.sum() >= 5:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                po, _ = curve_fit(_gauss_c, x[lz], y[lz], p0=[y[lz].max() - off, 0, 3, off], maxfev=5000)
            lc, lf, la = float(po[1]), float(2.3548 * abs(po[2])), float(po[0])
        except (RuntimeError, ValueError):
            motivos.append("linha do laser não ajustou")
    else:
        motivos.append("eixo não cobre a linha do laser")
    sat, nsat = saturacao(y, c["saturacao"])
    raios = contar_raios(y - off, c["despike_limiar"], x=x, excluir=(c["laser_min"], c["laser_max"]))
    snr, _, _ = snr_banda(x, y - off, c["snr_banda"], c["snr_meia_janela"])
    estado = "ok"
    if sat:
        estado = "falha"
        motivos.append(f"saturado ({nsat} pontos)")
    if raios:
        motivos.append(f"{len(raios)} raio(s) cósmico(s) — removidos pelo despike")
    if np.isfinite(snr) and snr < c["snr_min"]:
        motivos.append(f"SNR {snr:.1f} < {c['snr_min']:g} na banda {c['snr_banda']:g}")
    if estado == "ok" and motivos:
        estado = "aviso"
    return QCEspectro(nome, off, sd, lc, lf, la, sat, nsat, len(raios), float(snr), float(x[1] - x[0]),
                      float(x[-1] - x[-2]), int(len(x)), float(x.min()), float(x.max()), estado, motivos)


def resumo_lote(qcs: list[QCEspectro]) -> dict:
    """Medianas do lote e checagem de consistência (offset e eixo)."""
    if not qcs:
        return {}
    off = np.array([q.offset for q in qcs])
    lc = np.array([q.laser_c for q in qcs])
    r = {"n": len(qcs),
         "offset_mediana": float(np.median(off)), "offset_dp": float(np.std(off, ddof=1)) if len(off) > 1 else 0.0,
         "ruido_escuro_mediana": float(np.nanmedian([q.ruido_escuro for q in qcs])),
         "laser_c_mediana": float(np.nanmedian(lc)), "laser_c_dp": float(np.nanstd(lc, ddof=1)) if len(lc) > 1 else 0.0,
         "laser_fwhm_mediana": float(np.nanmedian([q.laser_fwhm for q in qcs])),
         "x_min": float(np.median([q.x_min for q in qcs])), "x_max": float(np.median([q.x_max for q in qcs])),
         "n_pontos": int(np.median([q.n_pontos for q in qcs])),
         "passo_ini": float(np.median([q.passo_ini for q in qcs])), "passo_fim": float(np.median([q.passo_fim for q in qcs])),
         "saturados": [q.nome for q in qcs if q.saturado], "com_raios": [q.nome for q in qcs if q.raios]}
    eixos = {(q.n_pontos, round(q.x_min, 3), round(q.x_max, 3)) for q in qcs}
    r["eixo_comum"] = len(eixos) == 1
    # offset muito fora do lote → aviso
    md = r["offset_mediana"]
    mad = 1.4826 * np.median(np.abs(off - md)) + 1e-9
    for q in qcs:
        if abs(q.offset - md) > 8 * mad and abs(q.offset - md) > 5:
            q.motivos.append(f"offset {q.offset:.1f} fora do lote (mediana {md:.1f})")
            if q.estado == "ok":
                q.estado = "aviso"
    r["semaforo"] = {s: sum(q.estado == s for q in qcs) for s in ("ok", "aviso", "falha")}
    return r


METODO_QC = {
    "titulo": "Controle de qualidade",
    "equacao": ["offset = mediana{ y(x) : x < x_escuro }      ruído de escuro = DP{ y − offset : x < x_escuro }",
                "laser: y = A·exp(−(x−c)²/2w²) + b em [x₁, x₂];  FWHM = 2√(2 ln 2)·w ≈ 2,3548·w",
                "SNR = altura da banda sobre a reta das bordas / σ,   σ = 1,4826·mediana|Δ²y|/√6 (robusto a inclinação)"],
    "passos": ["Mede offset e ruído na região antes do laser (o filtro de borda corta o sinal ali).",
               "Ajusta a linha do laser para conferir a calibração do eixo (centro deve ficar perto de 0).",
               "Procura platô no máximo (saturação) e picos de 1 pixel (raios cósmicos).",
               "Mede a SNR da banda escolhida.",
               "Compara cada espectro com as medianas do lote (semáforo)."],
    "hipoteses": ["A região antes do laser não recebe luz (só offset e ruído de leitura/escuro).",
                  "A linha do laser vazada pelo filtro é aproximadamente gaussiana."],
    "validade": ["Se o eixo começar depois de x_escuro, o offset cai no percentil 1 do espectro (aviso).",
                 "Raios cósmicos de 2+ pixels não são contados (o despike só remove 1 pixel).",
                 "Bandas com curvatura forte na escala de 2 pontos inflam σ (segundas diferenças)."],
    "referencias": ["Relatório Analise_Raman_TGZ (seção 2) e raman_analysis.py",
                    "Whitaker & Hayes, Chemom. Intell. Lab. Syst. 179 (2018) 82 — despike por escore robusto"],
}


# ====================================================================== calibração por padrão
PADROES_EIXO = {
    "Si": {"bandas": [520.7], "fonte": "Si cristalino, 520,7 cm⁻¹ (valor de uso corrente em calibração Raman)"},
    "poliestireno": {"bandas": [620.9, 795.8, 1001.4, 1031.8, 1155.3, 1450.5, 1583.1, 1602.3, 2852.4, 2904.5, 3054.3],
                     "fonte": "ASTM E1840 como tabulado em McCreery (2000), tab. 10.1 — confirmar no padrão"},
    "ciclo-hexano": {"bandas": [384.1, 426.3, 801.3, 1028.3, 1157.6, 1266.4, 1444.4, 2664.4, 2852.9, 2923.8, 2938.3],
                     "fonte": "ASTM E1840 como tabulado em McCreery (2000), tab. 10.1 — confirmar no padrão"},
}


def _lor_c(x, a, c, w, b0, b1):
    return a * (0.5 * w) ** 2 / ((x - c) ** 2 + (0.5 * w) ** 2) + b0 + b1 * (x - c)


def calibrar_eixo(x, y, padrao="poliestireno", tolerancia=12.0, grau=None):
    """Acha as bandas do padrão, ajusta lorentzianas e devolve a correção do eixo.

    Retorna {'achadas': [(ref, medido)], 'coef': polinômio medido→referência, 'residuo_rms', 'corrigir': fn}."""
    p = PADROES_EIXO[padrao]
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    achadas = []
    for ref in p["bandas"]:
        sel = (x > ref - 3 * tolerancia) & (x < ref + 3 * tolerancia)
        if sel.sum() < 6:
            continue
        xx, yy = x[sel], y[sel]
        i = np.argmax(yy)
        if abs(xx[i] - ref) > tolerancia:
            continue
        try:
            po, _ = curve_fit(_lor_c, xx, yy, p0=[yy[i] - yy.min(), xx[i], 8, yy.min(), 0], maxfev=5000)
            if abs(po[1] - ref) <= tolerancia and po[0] > 0:
                achadas.append((ref, float(po[1])))
        except (RuntimeError, ValueError):
            pass
    if not achadas:
        raise ValueError(f"nenhuma banda de {padrao} encontrada (tolerância {tolerancia} cm⁻¹)")
    med = np.array([a[1] for a in achadas])
    ref = np.array([a[0] for a in achadas])
    g = grau if grau is not None else (0 if len(achadas) == 1 else (1 if len(achadas) < 5 else 2))
    if g == 0:
        coef = np.array([1.0, float(np.mean(ref - med))])   # x' = x + Δ
        corr = lambda xv: np.asarray(xv) + coef[1]
    else:
        coef = np.polyfit(med, ref, g)
        corr = lambda xv: np.polyval(coef, xv)
    res = ref - corr(med)
    return {"padrao": padrao, "achadas": achadas, "grau": g, "coef": coef.tolist(),
            "residuo_rms": float(np.sqrt(np.mean(res ** 2))), "corrigir": corr, "fonte": p["fonte"]}


def corrigir_intensidade(laser_nm, x, y, srm_medido):
    """Correção de resposta relativa pelo certificado NIST (SRM 2241/2242a/2244/2246a)."""
    from ..espectros import instrumento as I
    return np.asarray(y) * I.correcao_resposta(laser_nm, x, srm_medido)
