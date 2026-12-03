"""Biblioteca espectral: repórteres Raman, analitos-sonda, matrizes (vidros, polímeros, célula).

Cada entrada separa explicitamente o que é MEDIDO (neste projeto ou em base pública) do que é
NOMINAL da literatura (posições de banda usadas no dossiê) ou ORDEM DE GRANDEZA (seções de
choque). As seções de choque absolutas de SERS/SERRS variam uma ou duas ordens entre fontes e
condições: por isso entram com faixa, e a camada estatística as trata como incertas.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DADOS = Path(__file__).resolve().parent.parent / "dados"


@dataclass
class Banda:
    pos: float          # cm⁻¹
    rel: float          # intensidade relativa (pico mais forte = 1)
    fwhm: float = 15.0  # cm⁻¹ (largura própria, antes da resolução instrumental)


@dataclass
class Molecula:
    chave: str
    nome: str
    bandas: list
    sigma_ref: float                 # dσ/dΩ da banda mais forte (cm² sr⁻¹), molécula livre
    lam_ref_nm: float                # λ em que sigma_ref vale
    sigma_faixa: tuple               # (mín, máx) plausível no mesmo λ
    area_nm2: float = 0.5            # área ocupada na superfície (monocamada)
    absorcao: str | None = None      # arquivo PhotochemCAD (perfil de ressonância)
    emissao: str | None = None
    q_fluor: float = 0.0             # rendimento quântico de fluorescência em solução
    eps_pico: float = 0.0            # M⁻¹cm⁻¹
    tipo: str = "reporter"           # reporter | sonda | corante
    procedencia: str = "nominal"     # medido | nominal | misto
    fonte: str = ""
    notas: str = ""

    def espectro(self, eixo_cm, fwhm_instr=0.0):
        """Soma de lorentzianas (larguras somadas em quadratura com a resolução instrumental)."""
        x = np.asarray(eixo_cm, float)
        y = np.zeros_like(x)
        for b in self.bandas:
            w = np.sqrt(b.fwhm ** 2 + fwhm_instr ** 2)
            y += b.rel * (0.5 * w) ** 2 / ((x - b.pos) ** 2 + (0.5 * w) ** 2)
        return y

    @property
    def banda_principal(self):
        return max(self.bandas, key=lambda b: b.rel).pos


def _b(lista, w=15.0):
    return [Banda(p, r, w) for p, r in lista]


# R6G: posições e amplitudes relativas MEDIDAS neste projeto (Ag 10 + 12 h, duas réplicas,
# ajuste de seis lorentzianas de largura comum 34 cm⁻¹, que já inclui ~13 cm⁻¹ do instrumento;
# Analise_Raman_TGZ, seção 5). Bandas 612/774 de literatura (fora da janela ajustada).
_R6G_MED = [(1184.8, 0.48), (1319.2, 0.29), (1365.9, 1.00), (1509.0, 0.73), (1575.0, 0.63), (1652.3, 0.23)]

MOLECULAS = {m.chave: m for m in [
    Molecula("R6G", "Rodamina 6G", _b(_R6G_MED, 31.0) + _b([(612, 0.55), (774, 0.35)], 15.0),
             sigma_ref=1e-25, lam_ref_nm=532, sigma_faixa=(1e-26, 1e-24), area_nm2=1.5,
             absorcao="083-abs.txt", emissao="083-ems.txt", q_fluor=0.95, eps_pico=116000,
             tipo="corante", procedencia="misto",
             fonte="Bandas 1185–1650: medidas neste projeto (fwraman, Ag10+12h). Absorção/emissão e q: "
                   "PhotochemCAD (Birge 1987; Kubin 1982). σ: ordem de grandeza de SERRS em 532 nm.",
             notas="Ressonante em 532 nm (absorve 525–530): SERRS. As posições 1509/1575 aparecem puxadas "
                   "para 1519/1565 no ajuste por causa da resolução de ~13 cm⁻¹."),
    Molecula("CV", "Cristal violeta", _b([(914, 0.35), (1174, 0.7), (1375, 0.45), (1587, 0.8), (1620, 1.0)]),
             sigma_ref=1e-27, lam_ref_nm=633, sigma_faixa=(1e-28, 1e-26), area_nm2=1.2,
             absorcao="048-abs.txt", tipo="sonda", procedencia="nominal",
             fonte="Posições do plano de mestrado (1174, 1375, 1587, 1620). Absorção: PhotochemCAD.",
             notas="Pré-ressonante em 633; degrada sob 532 nm em potência alta."),
    Molecula("4-MBA", "Ácido 4-mercaptobenzoico", _b([(1077, 1.0), (1180, 0.15), (1588, 0.9)]),
             sigma_ref=1e-29, lam_ref_nm=785, sigma_faixa=(3e-30, 1e-28), area_nm2=0.25, procedencia="nominal",
             fonte="Bandas 1077/1588 (plano de mestrado; literatura de SERS).",
             notas="Não ressonante: separa o ganho plasmônico do ganho de ressonância do corante."),
    Molecula("4-MPy", "4-mercaptopiridina", _b([(1004, 0.8), (1096, 1.0), (1580, 0.6), (1610, 0.7)]),
             sigma_ref=1e-29, lam_ref_nm=785, sigma_faixa=(3e-30, 1e-28), area_nm2=0.25, procedencia="nominal",
             fonte="Posições nominais de literatura (dossiê, Fig. 4a)."),
    Molecula("DTNB", "DTNB/TNB", _b([(1062, 0.35), (1149, 0.25), (1333, 1.0), (1556, 0.4)]),
             sigma_ref=1e-29, lam_ref_nm=785, sigma_faixa=(3e-30, 1e-28), area_nm2=0.4, procedencia="nominal",
             fonte="Posições nominais (dossiê); banda NO₂ simétrica em 1333."),
    Molecula("MGITC", "Isotiocianato de verde malaquita", _b([(1175, 0.8), (1220, 0.3), (1295, 0.35), (1365, 0.6),
                                                              (1590, 0.5), (1616, 1.0)]),
             sigma_ref=1e-27, lam_ref_nm=633, sigma_faixa=(1e-28, 1e-26), area_nm2=1.2,
             absorcao="030-abs.txt", procedencia="nominal",
             fonte="Posições nominais (dossiê). Absorção do verde malaquita: PhotochemCAD (Green 1990).",
             notas="Ressonante em 633, pré-ressonante em 785."),
    Molecula("TFMBA", "Ácido 4-(trifluorometil)benzoico tiolado", _b([(1075, 0.8), (1325, 0.6), (1586, 1.0)]),
             sigma_ref=1e-29, lam_ref_nm=785, sigma_faixa=(3e-30, 1e-28), area_nm2=0.3, procedencia="nominal",
             fonte="Posições nominais (dossiê)."),
    Molecula("2-NT", "2-naftalenotiol", _b([(765, 0.5), (1065, 0.6), (1380, 1.0), (1620, 0.5)]),
             sigma_ref=1e-29, lam_ref_nm=785, sigma_faixa=(3e-30, 1e-28), area_nm2=0.35, procedencia="nominal",
             fonte="Posições nominais (dossiê)."),
    Molecula("alcino", "Repórter de alcino (janela silenciosa)", _b([(2205, 1.0)], 12.0),
             sigma_ref=3e-30, lam_ref_nm=785, sigma_faixa=(1e-30, 1e-29), area_nm2=0.3, procedencia="nominal",
             fonte="Janela silenciosa 1800–2800 cm⁻¹ (dossiê, seção 14)."),
    Molecula("nitrila", "Repórter de nitrila", _b([(2225, 1.0)], 12.0),
             sigma_ref=3e-30, lam_ref_nm=785, sigma_faixa=(1e-30, 1e-29), area_nm2=0.3, procedencia="nominal",
             fonte="Janela silenciosa (dossiê)."),
    Molecula("azul-prussia", "Azul da Prússia (C≡N)", _b([(2150, 1.0)], 14.0),
             sigma_ref=3e-30, lam_ref_nm=785, sigma_faixa=(1e-30, 1e-29), area_nm2=0.5, procedencia="nominal",
             fonte="Janela silenciosa (dossiê)."),
]}


@dataclass
class Matriz:
    """Fundo Raman de um sólido/meio. 'escala' = intensidade relativa por volume à sílica fundida."""
    chave: str
    nome: str
    bandas: list
    escala: float
    procedencia: str
    fonte: str
    notas: str = ""
    largura_gauss: bool = True

    def espectro(self, eixo_cm, fwhm_instr=0.0):
        x = np.asarray(eixo_cm, float)
        y = np.zeros_like(x)
        for b in self.bandas:
            w = np.sqrt(b.fwhm ** 2 + fwhm_instr ** 2)
            if self.largura_gauss:
                y += b.rel * np.exp(-4 * np.log(2) * ((x - b.pos) / w) ** 2)
            else:
                y += b.rel * (0.5 * w) ** 2 / ((x - b.pos) ** 2 + (0.5 * w) ** 2)
        return y / max(y.max(), 1e-30)


def _tgz_medido():
    """Seis gaussianas da deconvolução MEDIDA do TGZ (média Ag 00 sem tratamento).
    Os dados medidos não vão no repositório; sem eles, usa o molde ilustrativo (bandas/vidro_TGZ)."""
    import csv
    from ..calibracao.medidas import pasta_dados
    p = pasta_dados() / "medidas" / "raman_deconvolucao_vidro.csv"
    if not p.exists():
        return _tgz_ilustrativo()
    linhas = [r for r in csv.DictReader(open(p)) if r["ag"] == "0" and r["ht"] == "False"]
    bandas = []
    for c in ("350", "445", "495", "665", "745", "800"):
        pos = np.mean([float(r[f"c{c}"]) for r in linhas])
        w = np.mean([float(r[f"fwhm{c}"]) for r in linhas])
        A = np.mean([float(r[f"A{c}"]) for r in linhas])
        bandas.append(Banda(pos, A / w, w))     # altura ∝ área/largura
    mx = max(b.rel for b in bandas)
    for b in bandas:
        b.rel /= mx
    return bandas


def _tgz_ilustrativo():
    """Centros e largura inicial do molde de bandas do TGZ, alturas iguais (sem dados medidos)."""
    import yaml
    d = yaml.safe_load((DADOS / "bandas" / "vidro_TGZ.yaml").read_text())
    return [Banda(float(b["centro"]), 1.0, float(b["w0"])) for b in d["bandas"]]


MATRIZES = {
    "TGZ": lambda: Matriz("TGZ", "Vidro TGZ (medido)", _tgz_medido(), 30.0, "medido",
                          "Deconvolução em 6 gaussianas dos espectros Ag 00 sem tratamento (este projeto); "
                          "escala ~30× sílica (dossiê, estimativa)",
                          "A escala absoluta é estimativa; a forma é medida."),
    "SiO2": lambda: Matriz("SiO2", "Sílica fundida", [Banda(440, 1.0, 140), Banda(490, 0.45, 25), Banda(606, 0.3, 30),
                                                      Banda(800, 0.25, 70), Banda(1060, 0.12, 60), Banda(1200, 0.06, 80)],
                           1.0, "nominal", "Bandas de literatura da sílica vítrea (D1 490, D2 606)"),
    "soda-cal": lambda: Matriz("soda-cal", "Lâmina de vidro soda-cal", [Banda(550, 1.0, 180), Banda(780, 0.35, 90),
                                                                        Banda(1090, 0.8, 90)],
                               3.0, "nominal", "Forma típica de lâmina de microscopia (fundo 400–1100, dossiê)"),
    "PMMA": lambda: Matriz("PMMA", "PMMA", [Banda(600, 0.3, 15), Banda(812, 1.0, 15), Banda(988, 0.4, 15),
                                            Banda(1450, 0.6, 20), Banda(1730, 0.35, 20), Banda(2950, 1.6, 40)],
                           2.0, "nominal", "Bandas de literatura do PMMA", largura_gauss=False),
    "PS": lambda: Matriz("PS", "Poliestireno", [Banda(621, 0.3, 10), Banda(1001, 1.0, 8), Banda(1031, 0.3, 10),
                                                Banda(1155, 0.2, 12), Banda(1583, 0.2, 10), Banda(1602, 0.4, 10),
                                                Banda(3054, 1.2, 25)],
                         4.0, "nominal", "Padrão ASTM E1840 (1001,4; 1031,8; 1602,3)", largura_gauss=False),
    "PDMS": lambda: Matriz("PDMS", "PDMS", [Banda(488, 0.8, 18), Banda(708, 1.0, 15), Banda(1262, 0.2, 15),
                                            Banda(1410, 0.25, 20), Banda(2905, 1.8, 25), Banda(2965, 1.2, 25)],
                           2.0, "nominal", "Bandas de literatura do PDMS", largura_gauss=False),
    "PVA": lambda: Matriz("PVA", "PVA", [Banda(850, 0.6, 30), Banda(1090, 0.5, 40), Banda(1440, 1.0, 30),
                                         Banda(2910, 2.0, 50)], 1.5, "nominal", "Bandas de literatura do PVA",
                          largura_gauss=False),
    "celula": lambda: Matriz("celula", "Célula fixada", [Banda(785, 0.5, 15), Banda(1003, 0.8, 10), Banda(1250, 0.6, 50),
                                                         Banda(1450, 1.0, 30), Banda(1655, 0.9, 40),
                                                         Banda(2850, 1.2, 30), Banda(2935, 2.0, 40)],
                             0.5, "nominal", "Bandas da Tabela 19 do dossiê", largura_gauss=False),
    "parafina": lambda: Matriz("parafina", "Parafina residual", [Banda(1063, 0.6, 12), Banda(1133, 0.6, 12),
                                                                 Banda(1296, 0.8, 12), Banda(1441, 1.0, 15),
                                                                 Banda(2850, 2.0, 20), Banda(2883, 2.2, 20)],
                               2.0, "nominal", "Dossiê, seção 17.4", largura_gauss=False),
    "carbono": lambda: Matriz("carbono", "Carbono amorfo (corante queimado)", [Banda(1373.9, 1.0, 304), Banda(1584.0, 1.0, 101)],
                              50.0, "medido", "Ajuste D/G em 00AG-12h-Rod_1 (este projeto)", largura_gauss=False),
}


def molecula(chave) -> Molecula:
    return MOLECULAS[chave]


def matriz(chave) -> Matriz:
    return MATRIZES[chave]()


def emissao_corante(arquivo: str):
    a = np.loadtxt(DADOS / "espectros" / arquivo, comments="#")
    return a[:, 0], a[:, 1] / a[:, 1].max()


# padrões de deslocamento Raman (ASTM E1840; calibração de eixo)
PADROES_EIXO = {
    "silicio": [520.7],
    "ciclo-hexano": [801.3, 1028.3, 1266.4, 1444.4, 2852.9],
    "poliestireno": [620.9, 1001.4, 1031.8, 1155.3, 1583.1, 1602.3, 3054.3],
    "paracetamol": [797.2, 857.9, 1168.5, 1236.8, 1323.9, 1371.5, 1561.5, 1648.4],
}
