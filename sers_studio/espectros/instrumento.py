"""Instrumento Raman virtual: laser, objetiva, espectrógrafo, detector, filtros e calibração.

Orçamento de fótons (contagens de fotoelétrons por segundo, banda integrada):
    S = (P/hν_L)/A_foco · N_mol · (dσ/dΩ) · EF · Ω_col · T_ópt · QE(λ_S)
com Ω_col = 2π(1 − cos θ), sin θ = NA/n (coleta de um emissor isotrópico; para dipolos
na superfície metálica a distribuição angular difere — fator de ordem 1).
Ruído: SNR = S t / √[(S + B) t + D t + R²] (dossiê, seção 13).

Correção de resposta: padrões NIST de intensidade relativa — coeficientes certificados
copiados dos certificados em dados/nist (SRM 2241: 785 nm; 2242a: 532 nm; 2246a: 830 nm;
2244: 1064 nm).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..fisica.constantes import H, C, deslocamento_para_nm

DADOS = Path(__file__).resolve().parent.parent / "dados"


# ------------------------------------------------------------------ NIST SRMs
def _poli(A):
    return lambda v: sum(a * np.asarray(v, float) ** i for i, a in enumerate(A))


def _lognormal(H_, w, rho, x0, m, b):
    def f(v):
        v = np.asarray(v, float)
        arg = (v - x0) * (rho ** 2 - 1) / (w * rho) + 1
        with np.errstate(invalid="ignore", divide="ignore"):
            core = np.where(arg > 0, np.exp(-np.log(2) / np.log(rho) ** 2 * np.log(np.where(arg > 0, arg, 1)) ** 2), 0)
        return H_ * core + m * v + b
    return f


SRM = {
    785: dict(nome="NIST SRM 2241 (785 nm)", faixa=(200, 3500),
              f=_poli([9.71937e-02, 2.28325e-04, -5.86762e-08, 2.16023e-10, -9.77171e-14, 1.15596e-17])),
    532: dict(nome="NIST SRM 2242a (532 nm)", faixa=(150, 4000),
              f=_lognormal(9.9747e-01, 3.1006e+03, 1.1573, 2.9721e+03, -3.7168e-06, 1.2864e-02)),
    830: dict(nome="NIST SRM 2246a (830 nm)", faixa=(110, 3000),
              f=_lognormal(1.0178, 3.0823e+03, 9.8252e-01, 2.3531e+03, -1.1825e-07, -1.7500e-02)),
    1064: dict(nome="NIST SRM 2244 (1064 nm)", faixa=(100, 3500),
               f=_poli([0.405953, 5.20345e-04, 5.30390e-07, -6.84463e-10, 2.10286e-13, -2.05741e-17])),
}


def srm_certificado(laser_nm: int, shift_cm):
    """Espectro certificado relativo do padrão NIST para o laser (máximo ≈ 1)."""
    s = SRM[int(round(laser_nm))]
    return s["f"](shift_cm)


def correcao_resposta(laser_nm, shift_cm, srm_medido):
    """Curva de correção I_corr = I_SRM,certificado / S_SRM,medido (aplicar multiplicando)."""
    cert = srm_certificado(laser_nm, shift_cm)
    return cert / np.clip(srm_medido, 1e-12, None)


# ------------------------------------------------------------------ detectores
def _qe_fpbase(chave):
    d = np.load(DADOS / "espectros" / "fpbase_spectra.npz")[chave]
    lam, qe = d[:, 0], d[:, 1]
    if qe.max() > 1.5:
        qe = qe / 100
    return lam, qe


DETECTORES = {
    "CCD BV-DD resfriado (Andor Newton 920 BV)": dict(qe="QE_Newton920BV", escuro=0.002, leitura=4.0, ganho=1.0),
    "sCMOS (Hamamatsu Flash 4)": dict(qe="QE_FlashV4", escuro=0.06, leitura=1.6, ganho=1.0),
    "CMOS industrial (Sony IMX249)": dict(qe="QE_IMX249", escuro=5.0, leitura=7.0, ganho=1.0),
    "Fotodiodo de Si (canal fixo)": dict(qe=None, escuro=50.0, leitura=20.0, ganho=1.0),
}


@dataclass
class Detector:
    nome: str = "CCD BV-DD resfriado (Andor Newton 920 BV)"

    def qe(self, lam_nm):
        p = DETECTORES[self.nome]
        if p["qe"] is None:   # fotodiodo de Si: curva típica (0,8 A/W a 900 nm ≈ QE 0,9 de pico)
            lam = np.asarray(lam_nm, float)
            return np.clip(0.9 * np.exp(-((lam - 850) / 330) ** 2), 0, 1)
        l, q = _qe_fpbase(p["qe"])
        return np.interp(lam_nm, l, q, left=0, right=0)

    @property
    def escuro(self):          # e⁻/s/pixel (ou canal)
        return DETECTORES[self.nome]["escuro"]

    @property
    def leitura(self):         # e⁻ rms
        return DETECTORES[self.nome]["leitura"]


# ------------------------------------------------------------------ componentes
@dataclass
class Laser:
    lam_nm: float = 532.0
    potencia_mW: float = 1.0
    largura_linha_cm: float = 1.0      # VBG < 1,5; multimodo 15–30


@dataclass
class Objetiva:
    NA: float = 0.5
    aumento: float = 50.0
    imersao_n: float = 1.0
    diametro_foco_um: float | None = None   # se None: limite de difração 1,22 λ/NA

    def foco_um(self, lam_nm):
        return self.diametro_foco_um or 1.22 * lam_nm * 1e-3 / self.NA

    def area_foco_cm2(self, lam_nm):
        d = self.foco_um(lam_nm) * 1e-4
        return np.pi * d ** 2 / 4

    def angulo_solido(self):
        th = np.arcsin(min(self.NA / self.imersao_n, 0.9999))
        return 2 * np.pi * (1 - np.cos(th))

    def profundidade_foco_um(self, lam_nm):
        return 2 * self.imersao_n * lam_nm * 1e-3 / self.NA ** 2


@dataclass
class Espectrografo:
    linhas_mm: float = 1200
    focal_mm: float = 300
    fenda_um: float = 50
    cos_beta: float = 0.85
    ordem: int = 1
    pixels: int = 1024
    pixel_um: float = 26.0

    def dispersao_nm_mm(self):
        d_nm = 1e6 / self.linhas_mm
        return d_nm * self.cos_beta / (self.ordem * self.focal_mm)

    def resolucao_nm(self):
        return max(self.fenda_um, 2 * self.pixel_um) * 1e-3 * self.dispersao_nm_mm()

    def resolucao_cm(self, lam_nm):
        return 1e7 * self.resolucao_nm() / lam_nm ** 2

    def janela_nm(self):
        return self.pixels * self.pixel_um * 1e-3 * self.dispersao_nm_mm()


@dataclass
class Instrumento:
    laser: Laser = field(default_factory=Laser)
    objetiva: Objetiva = field(default_factory=Objetiva)
    espectrografo: Espectrografo = field(default_factory=Espectrografo)
    detector: Detector = field(default_factory=Detector)
    transmissao_optica: float = 0.3
    borda_filtro_cm: float = 150.0      # meia subida do filtro de borda (medido: ~150 cm⁻¹)
    offset_contagens: float = 766.0     # medido no lote fwraman
    resolucao_cm_medida: float | None = 13.2   # FWHM da linha do laser no lote fwraman

    def fwhm_instr_cm(self, shift_cm=1300.0):
        if self.resolucao_cm_medida:
            return self.resolucao_cm_medida
        lam_s = deslocamento_para_nm(self.laser.lam_nm, shift_cm)
        return float(np.hypot(self.espectrografo.resolucao_cm(lam_s), self.laser.largura_linha_cm))

    def densidade_potencia_W_cm2(self):
        return self.laser.potencia_mW * 1e-3 / self.objetiva.area_foco_cm2(self.laser.lam_nm)

    def fluxo_fotons_cm2_s(self):
        return self.densidade_potencia_W_cm2() / (H * C / (self.laser.lam_nm * 1e-9))

    def filtro_borda(self, shift_cm):
        s = np.asarray(shift_cm, float)
        w = 25.0
        return 1 / (1 + np.exp(-(s - self.borda_filtro_cm) / w))

    def eficiencia_coleta(self, shift_cm):
        lam_s = deslocamento_para_nm(self.laser.lam_nm, shift_cm)
        return self.objetiva.angulo_solido() * self.transmissao_optica * self.detector.qe(lam_s) * self.filtro_borda(shift_cm)

    def taxa_sinal(self, n_moleculas, sigma_cm2_sr, ef=1.0, shift_cm=1300.0):
        """Fotoelétrons/s na banda inteira."""
        return self.fluxo_fotons_cm2_s() * n_moleculas * sigma_cm2_sr * ef * self.eficiencia_coleta(shift_cm)

    def snr(self, S, B, t, n_pixels=1):
        D = self.detector.escuro * n_pixels
        R2 = self.detector.leitura ** 2 * n_pixels
        return S * t / np.sqrt((S + B) * t + D * t + R2)

    def tempo_para_snr(self, S, B, snr_alvo=10.0, n_pixels=1):
        D = self.detector.escuro * n_pixels
        R2 = self.detector.leitura ** 2 * n_pixels
        a = S ** 2
        b = -snr_alvo ** 2 * (S + B + D)
        c = -snr_alvo ** 2 * R2
        return float((-b + np.sqrt(b * b - 4 * a * c)) / (2 * a))

    def limite_deteccao(self, B, t, k=3.0, n_pixels=1):
        """Menor taxa de sinal (e⁻/s) detectável a k·σ do fundo (IUPAC)."""
        D = self.detector.escuro * n_pixels
        R2 = self.detector.leitura ** 2 * n_pixels
        return k * np.sqrt((B + D) * t + R2) / t

    def avisos_dano(self, corante=False):
        """Avisos a partir da densidade de potência (o lote fwraman mostrou carbono em 1 espectro)."""
        I = self.densidade_potencia_W_cm2()
        av = []
        if corante and I > 1e4:
            av.append(f"{I:.1e} W/cm²: corante seco sobre metal tende a carbonizar acima de ~10⁴ W/cm² "
                      "(bandas D/G em ~1370/1590 — visto em 00AG-12h-Rod_1).")
        if I > 1e6:
            av.append(f"{I:.1e} W/cm²: risco de dano térmico/fotoquímico mesmo sem corante; reduzir potência ou desfocar.")
        if I > 5e2 and not corante and self.laser.lam_nm < 600:
            av.append("Material biológico fixado: dossiê recomenda ~10² W/cm² (10 mW em 100 µm).")
        return av


def eixo_espectrometro(laser_nm=532.0, cm_min=-140.83, cm_max=3789.38, n=1024):
    """Eixo linear em comprimento de onda (como o detector), expresso em cm⁻¹ — mesmo formato
    do lote fwraman (1024 pontos, −140,8 a 3789,4 cm⁻¹)."""
    l0 = deslocamento_para_nm(laser_nm, cm_min)
    l1 = deslocamento_para_nm(laser_nm, cm_max)
    lam = np.linspace(l0, l1, n)
    return 1e7 * (1 / laser_nm - 1 / lam)
