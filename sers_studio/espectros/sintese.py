"""Espectrômetro virtual: compõe o espectro que o instrumento registraria.

Contribuições (taxas em fotoelétrons/s integradas na banda/componente) são distribuídas nos
pixels do eixo; o detector soma offset, ruído de contagem (Poisson), corrente de escuro,
ruído de leitura e raios cósmicos; o filtro de borda corta o lado de baixo deslocamento; a
linha do laser vaza com a largura instrumental. O arquivo gerado tem o MESMO formato do lote
fwraman (duas colunas, cm⁻¹ e contagens), de modo que os scripts de análise do projeto
(raman_analysis.py, raman_serie_diluicao.py) leem os espectros simulados sem mudança.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..fisica.constantes import deslocamento_para_nm, nm_para_deslocamento
from . import biblioteca as bib
from .instrumento import Instrumento, eixo_espectrometro


@dataclass
class Componente:
    nome: str
    forma: np.ndarray          # forma no eixo (qualquer escala)
    taxa_e_s: float            # fotoelétrons/s integrados na componente


def _normaliza(forma):
    s = np.sum(np.clip(forma, 0, None))
    return forma / s if s > 0 else forma


def componente_molecula(eixo, mol: bib.Molecula, taxa_banda_principal, fwhm_instr):
    """taxa_banda_principal: e⁻/s na banda mais forte; as demais seguem as intensidades relativas."""
    f = mol.espectro(eixo, fwhm_instr)
    # a área da banda principal define a escala
    b = max(mol.bandas, key=lambda q: q.rel)
    w = np.sqrt(b.fwhm ** 2 + fwhm_instr ** 2)
    dx = np.abs(np.gradient(eixo))
    area_principal = np.pi * w / 2       # área de lorentziana de altura 1 (em cm⁻¹)
    taxa_total = taxa_banda_principal * np.sum(f * dx) / area_principal
    return Componente(mol.nome, f, taxa_total)


def componente_matriz(eixo, mat: bib.Matriz, taxa, fwhm_instr):
    return Componente(mat.nome, mat.espectro(eixo, fwhm_instr), taxa)


def componente_emissao(eixo, laser_nm, arquivo_ems, taxa, desvio_nm=0.0, alargamento=1.0):
    """Fluorescência de corante (PhotochemCAD), deslocada (agregação/superfície) e alargada."""
    l, e = bib.emissao_corante(arquivo_ems)
    lam = deslocamento_para_nm(laser_nm, eixo)
    lp = l[np.argmax(e)]
    lam_src = lp + (lam - lp - desvio_nm) / alargamento
    forma = np.interp(lam_src, l, e, left=0, right=0)
    # densidade por pixel: o eixo é ~linear em λ, então a forma em λ já é por pixel
    return Componente(f"emissão {arquivo_ems}", forma, taxa)


def componente_gaussiana_nm(eixo, laser_nm, centro_nm, fwhm_nm, taxa, nome="luminescência"):
    lam = deslocamento_para_nm(laser_nm, eixo)
    return Componente(nome, np.exp(-4 * np.log(2) * ((lam - centro_nm) / fwhm_nm) ** 2), taxa)


@dataclass
class Aquisicao:
    tempo_s: float = 1.0
    acumulacoes: int = 1
    raios_cosmicos_por_s: float = 0.02
    vazamento_laser: float = 100.0          # contagens de pico da linha residual do laser (lote fwraman: ~10²)
    semente: int | None = None


def sintetizar(instr: Instrumento, componentes: list[Componente], aq: Aquisicao = Aquisicao(),
               eixo=None, sem_ruido=False) -> dict:
    eixo = eixo_espectrometro(instr.laser.lam_nm) if eixo is None else np.asarray(eixo, float)
    rng = np.random.default_rng(aq.semente)
    filtro = instr.filtro_borda(eixo)
    lam = deslocamento_para_nm(instr.laser.lam_nm, eixo)
    qe_rel = instr.detector.qe(lam) / max(instr.detector.qe(deslocamento_para_nm(instr.laser.lam_nm, 1300.0)), 1e-6)
    taxa_px = np.zeros_like(eixo)
    partes = {}
    for c in componentes:
        f = _normaliza(c.forma) * c.taxa_e_s
        taxa_px += f
        partes[c.nome] = f * filtro * np.clip(qe_rel, 0, 5)
    taxa_px = taxa_px * filtro * np.clip(qe_rel, 0, 5)
    t = aq.tempo_s * aq.acumulacoes
    esperado = taxa_px * t + instr.detector.escuro * t
    fw = instr.fwhm_instr_cm(0)
    laser = aq.vazamento_laser * aq.acumulacoes * np.exp(-4 * np.log(2) * (eixo / fw) ** 2)
    if sem_ruido:
        y = esperado + laser
    else:
        y = rng.poisson(np.clip(esperado + laser, 0, None)).astype(float)
        y += rng.normal(0, instr.detector.leitura * np.sqrt(aq.acumulacoes), len(eixo))
        n_cr = rng.poisson(aq.raios_cosmicos_por_s * aq.tempo_s * aq.acumulacoes)
        for _ in range(n_cr):
            i = rng.integers(0, len(eixo))
            y[i] += rng.uniform(200, 3000)
    y += instr.offset_contagens
    return {"x": eixo, "y": y, "esperado": esperado + laser + instr.offset_contagens, "partes": partes,
            "taxa_px": taxa_px}


def salvar_txt(caminho, x, y):
    """Duas colunas como no lote fwraman (cm⁻¹ e contagens)."""
    Path(caminho).parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(caminho, np.column_stack([x, y]), fmt=["%.11f", "%.12f"], delimiter="\t")


def nome_arquivo(vidro="TGZ", ag=10, tratamento=True, rodamina=True, conc_M=None, replica=1):
    s = f"{vidro}-{ag:02d}AG" + ("-12h" if tratamento else "") + ("-Rod" if rodamina else "")
    if conc_M is not None:
        s += f"-{conc_M:.0e}M".replace("e-0", "e-")
    return s + f"_{replica}.txt"
