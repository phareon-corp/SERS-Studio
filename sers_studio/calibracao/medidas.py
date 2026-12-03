"""Leitura e reanálise dos espectros medidos (formato do lote fwraman) e registro de ressalvas.

A reanálise usa os mesmos passos do relatório Analise_Raman_TGZ (offset, despike, ALS em
850–2100 cm⁻¹, filtro casado com o padrão de seis lorentzianas de 10AG-12h-Rod_1, teste nulo
empírico, razão Raman/fluorescência em 1363 cm⁻¹) — o teste de regressão confere que os
números do relatório são reproduzidos.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..espectros import processamento as pr

# padrão medido (relatório, seção 5): posições, amplitudes do ajuste de 10AG-12h-Rod_1, largura comum
POS_R6G = np.array([1185.769, 1317.452, 1365.358, 1519.0, 1565.144, 1653.592])
AMP_R6G = np.array([214.665, 117.85, 406.364, 303.276, 260.652, 141.852])
LARG_R6G = 33.747


def molde_r6g(x, s=0.0):
    return sum(a * pr.lorentz(x, c + s, LARG_R6G) for a, c in zip(AMP_R6G / AMP_R6G.max(), POS_R6G))


def pasta_dados() -> Path:
    """Pasta local dos dados medidos do projeto (NÃO vão no repositório: são anexados por quem
    tem o lote). Padrão ~/Documentos/Phareon/Pesquisa-SERS/dados; muda com SERS_STUDIO_DADOS."""
    return Path(os.environ.get("SERS_STUDIO_DADOS") or
                Path.home() / "Documentos" / "Phareon" / "Pesquisa-SERS" / "dados").expanduser()


def locais_padrao():
    """Onde o lote fwraman pode estar nesta máquina (pasta ou .zip)."""
    cands = [pasta_dados() / "fwraman", pasta_dados() / "fwraman.zip",
             Path.home() / "Downloads" / "fwraman.zip"]
    cands += list((Path.home() / ".claude-science").glob("orgs/*/workspaces/*/fwraman"))
    return [c for c in cands if c.exists()]


def pasta_gabarito() -> Path | None:
    """Números do relatório (raman_numbers.json etc.) usados como gabarito, se anexados."""
    p = pasta_dados() / "medidas"
    return p if (p / "raman_numbers.json").exists() else None


@dataclass
class Conjunto:
    espectros: dict                     # nome → (x, y)
    origem: str = ""
    metadados: dict = field(default_factory=dict)

    @classmethod
    def abrir(cls, origem=None):
        origem = origem or (locais_padrao()[0] if locais_padrao() else None)
        if origem is None:
            raise FileNotFoundError("nenhum conjunto de espectros encontrado; indique a pasta ou o .zip")
        # leitura e metadados pelo núcleo do Analisador (mesmos valores; o molde do fwraman
        # reproduz pr.metadados_nome — teste test_molde_fwraman_reproduz_metadados_nome)
        from ..analise import importacao as IM
        lote = IM.ler_lote(origem)
        esp = {e.nome: (e.x, e.y) for e in lote.espectros}
        molde = IM.Molde(IM.MOLDE_FWRAMAN)
        meta = {n: molde.interpretar(n) or pr.metadados_nome(n) for n in esp}
        return cls(esp, str(origem), meta)

    def nomes(self, **filtro):
        out = []
        for n, m in self.metadados.items():
            if all(m.get(k) == v for k, v in filtro.items()):
                out.append(n)
        return out

    def analisar_rodamina(self, nome) -> dict:
        x, y = self.espectros[nome]
        yy = pr.preprocessar(x, y)
        r = pr.razao_raman_fluorescencia(x, yy, molde_r6g)
        r.update(self.metadados.get(nome, {}))
        return r

    def tabela_rodamina(self):
        return {n: self.analisar_rodamina(n) for n in self.nomes(rodamina=True)}

    def ganho_razao(self, grupo=dict(ag=10, tratamento=True), referencia=dict(ag=0, tratamento=False)):
        """Ganho na razão Raman/fluorescência de um grupo contra a referência (como no relatório)."""
        t = self.tabela_rodamina()
        g = [v["razao_pct"] for n, v in t.items() if all(v.get(k) == w for k, w in grupo.items())]
        rf = [v["razao_pct"] for n, v in t.items() if all(v.get(k) == w for k, w in referencia.items())
              and v["fluorescencia"] > 200]
        return float(np.mean(g) / np.mean(rf)), g, rf


@dataclass
class Ressalva:
    chave: str
    texto: str
    impacto: str
    parametro: str | None = None        # parâmetro do modelo que a ressalva torna incerto
    faixa: tuple | None = None


RESSALVAS = [
    Ressalva("laser", "λ do laser não registrado; 532 nm inferido da emissão da R6G.",
             "Muda a ressonância (SERRS) e a sobreposição com a LSPR.", "laser_nm", (514.5, 532.0)),
    Ressalva("padrao_interno", "Sem Si 520,7 cm⁻¹ nas sessões.", "Intensidades absolutas entre grupos não "
             "comparáveis; usar só razões internas ao espectro.", None),
    Ressalva("concentrado", "R6G concentrada (multicamada).", "Ganho na razão é piso do EF por molécula.",
             "n_camadas", (30.0, 300.0)),
    Ressalva("replicas", "1–2 réplicas por grupo com corante.", "Incerteza da razão ~±40% (log).",
             "sigma_ln_obs", (0.3, 0.6)),
    Ressalva("rotulos", "00/05/10/50 = teor de AgNO₃ a confirmar; temperatura do tratamento desconhecida.",
             "Não se converte rótulo em fração de metal sem o dado de composição.", "fracao_vol", (1e-6, 1e-3)),
    Ressalva("indice_tgz", "Índice do TGZ estimado (n_d = 2,0).", "LSPR desloca ~50 nm por 0,1 de índice.",
             "n_vidro", (1.9, 2.1)),
]
