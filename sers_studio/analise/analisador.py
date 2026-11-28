"""Orquestrador do Analisador: receita + lote → Resultado.

Ordem: metadados (molde) → QC → ramos de pré-processamento → descritores → discrepantes →
estatística → ajustes → detecção (+ série diluída e ganhos) → ressalvas.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from ..nucleo.parametros import Procedencia
from . import ajuste as AJ
from . import deteccao as DT
from . import estatistica as ES
from . import qc as QC
from .descritores import Descritor, calcular
from .etapas import Pipeline
from .importacao import FichaLote, Lote, Molde

VERSAO_ANALISADOR = "1.1.0"


def _casa(meta: dict, filtro: dict | None) -> bool:
    if not filtro:
        return True
    for k, v in filtro.items():
        mv = meta.get(k)
        if isinstance(v, list):
            if mv not in v:
                return False
        elif mv != v:
            return False
    return True


@dataclass
class Resultado:
    receita: dict
    ficha: FichaLote
    nomes: list
    meta: dict
    qc: list
    qc_lote: dict
    descritores: dict
    discrepantes: dict
    excluidos: dict
    grupos: list
    testes: list
    testes_info: dict
    pca: dict | None
    ajustes: dict
    deteccao: dict
    ganhos: dict
    series: dict
    alertas: list
    ressalvas: list
    alertas_linha_base: dict
    tempos: dict
    calibracao: dict | None = None
    _ramos: dict = field(default_factory=dict, repr=False)
    _lote: Lote | None = field(default=None, repr=False)

    def ramo(self, nome_espectro, ramo):
        """(x, y, ctx) do espectro num ramo (com cache)."""
        k = (nome_espectro, ramo)
        if k not in self._ramos:
            e = self._lote.por_nome(nome_espectro)
            self._ramos[k] = Pipeline.de_lista(self.receita["ramos"][ramo], ramo).aplicar(e.x, e.y)
        return self._ramos[k]

    def bruto(self, nome):
        e = self._lote.por_nome(nome)
        return e.x, e.y

    def descritores_usados(self) -> list[Descritor]:
        return [Descritor.de_dict(d) for d in self.receita["descritores"]]

    def linhas_estatistica(self) -> list[dict]:
        est = self.receita.get("estatistica") or {}
        out = []
        for n in self.nomes:
            if n in self.discrepantes or n in self.excluidos or not _casa(self.meta[n], est.get("filtro")):
                continue
            out.append({**self.meta[n], **self.descritores[n], "nome": n})
        return out


class Analise:
    def __init__(self, receita: dict, lote: Lote, ficha: FichaLote | None = None):
        self.receita = receita
        self.lote = lote
        self.ficha = ficha or FichaLote.padrao(receita.get("lote"))

    def rodar(self, progresso=None) -> Resultado:
        R = self.receita
        t0 = time.perf_counter()
        tempos = {}
        nomes = list(self.lote.nomes)
        n = len(nomes)
        etapas_total = 6
        passo = [0]

        def avanca():
            passo[0] += 1
            if progresso:
                progresso(passo[0], etapas_total)

        # ---------------------------------------------------------- metadados
        molde = Molde(R.get("molde_nome") or "{nome:texto}")
        meta = {}
        for nm in nomes:
            d = molde.interpretar(nm)
            meta[nm] = dict(d, molde_ok=True) if d is not None else {"nome": nm, "molde_ok": False}
        # ---------------------------------------------------------- QC
        cfg_qc = R.get("qc") or {}
        qcs = [QC.qc_espectro(e.nome, e.x, e.y, cfg_qc) for e in self.lote.espectros]
        qc_lote = QC.resumo_lote(qcs)
        tempos["qc"] = time.perf_counter() - t0
        avanca()
        # ---------------------------------------------------------- ramos + descritores
        t = time.perf_counter()
        pipes = {k: Pipeline.de_lista(v, k) for k, v in R["ramos"].items()}
        ramos_cache = {}
        descs = [Descritor.de_dict(d) for d in R["descritores"]]
        ramos_desc = {d.ramo for d in descs if d.tipo != "razao"}
        alertas_lb = {}
        laser = self.ficha.valor("laser_nm") or None
        D = {}
        for e in self.lote.espectros:
            ramos_usados = set(ramos_desc)
            for a in (R.get("ajustes") or []) + (R.get("deteccao") or []):
                if _casa(meta[e.nome], a.get("filtro")):
                    ramos_usados.add(a["ramo"])
                    if a.get("emissao"):
                        ramos_usados.add(a["emissao"].get("ramo", a["ramo"]))
            for rn in sorted(ramos_usados):
                xr, yr, ctx = pipes[rn].aplicar(e.x, e.y)
                ramos_cache[(e.nome, rn)] = (xr, yr, ctx)
                for nome_et, dg in ctx["diagnosticos"]:
                    if dg.get("alerta"):
                        alertas_lb.setdefault(rn, []).append((e.nome, dg["fracao_pct"]))
            D[e.nome] = calcular(descs, {rn: ramos_cache[(e.nome, rn)] for rn in ramos_desc}, laser)
        tempos["pipeline_descritores"] = time.perf_counter() - t
        avanca()
        # ---------------------------------------------------------- exclusões e discrepantes
        excluidos = {}
        for ex in R.get("excluir") or []:
            if ex["nome"] in meta:
                excluidos[ex["nome"]] = ex.get("motivo", "excluído pela receita")
        discrep = {}
        for q in qcs:
            if q.estado == "falha":
                discrep.setdefault(q.nome, []).append("QC: " + "; ".join(q.motivos))
        for regra in R.get("discrepantes") or []:
            k = regra["descritor"]
            for nm in nomes:
                if not _casa(meta[nm], regra.get("filtro")):
                    continue
                v = D[nm].get(k, np.nan)
                if ("maior_que" in regra and v > regra["maior_que"]) or ("menor_que" in regra and v < regra["menor_que"]):
                    discrep.setdefault(nm, []).append(
                        f"{regra.get('motivo', k)} ({k} = {v:.3g}"
                        + (f" > {regra['maior_que']:g})" if "maior_que" in regra else f" < {regra['menor_que']:g})"))
        # ---------------------------------------------------------- estatística
        t = time.perf_counter()
        grupos, testes, info, pc = [], [], {}, None
        est = R.get("estatistica")
        if est:
            linhas = [{**meta[nm], **D[nm], "nome": nm} for nm in nomes
                      if nm not in discrep and nm not in excluidos and _casa(meta[nm], est.get("filtro"))]
            centrais = {d.nome: d.central for d in descs}
            grupos = ES.tabela_grupos(linhas, est["fatores"], est["descritores"], centrais)
            testes, info = ES.contrastes(linhas, est["fatores"], est["descritores"], est.get("contrastes") or
                                         [{"fator": f} for f in est["fatores"]], est.get("correcao", "bonferroni"),
                                         est.get("alfa", 0.05), est.get("confianca", 0.95), est.get("poder", 0.8))
            if len(linhas) >= 3 and len(est["descritores"]) >= 2:
                pc = ES.pca(linhas, est["descritores"])
                if pc is not None:
                    pc["nomes"] = [l["nome"] for l in linhas]
            info["grupos_n_menor_3"] = [g for g in grupos if g["n"] < 3]
        tempos["estatistica"] = time.perf_counter() - t
        avanca()
        # ---------------------------------------------------------- ajustes
        t = time.perf_counter()
        ajustes = {}
        for a in R.get("ajustes") or []:
            spec = {k: v for k, v in a.items() if k not in ("nome", "ramo", "filtro", "excluir_discrepantes",
                                                              "bootstrap", "comparar_n", "rotulo")}
            mod = AJ.Modelo.de_dict(spec)
            res = {}
            for nm in nomes:
                if not _casa(meta[nm], a.get("filtro")) or nm in excluidos:
                    continue
                if a.get("excluir_discrepantes") and nm in discrep:
                    continue
                x, y, _ = ramos_cache[(nm, a["ramo"])]
                try:
                    res[nm] = AJ.ajustar(mod, x, y, bootstrap=a.get("bootstrap", 0), semente=R.get("semente", 0))
                except (ValueError, RuntimeError) as err:
                    res[nm] = err
            ajustes[a["nome"]] = res
        tempos["ajustes"] = time.perf_counter() - t
        avanca()
        # ---------------------------------------------------------- detecção
        t = time.perf_counter()
        deteccao, ganhos, series = {}, {}, {}
        for d in R.get("deteccao") or []:
            mf = DT.MoldeFiltro.de_molde(d["molde"])
            ds = d.get("deslocamentos") or {}
            desl = DT.deslocamentos_padrao(ds.get("de", 25.0), ds.get("ate", 180.0), ds.get("passo", 3.0))
            grade = tuple(d.get("grade", (900.0, 2000.0, 0.5)))
            banda = d.get("banda_fluorescencia", 1363.0)
            fmin = d.get("fluor_min", 200.0)
            em = d.get("emissao")
            linhas = {}
            for nm in nomes:
                if not _casa(meta[nm], d.get("filtro")):
                    continue
                x, y, ctx = ramos_cache[(nm, d["ramo"])]
                fc = DT.filtro_casado(x, y, mf, grade, d.get("mascara", 0.02), desl)
                lb = ctx.get("linha_base")
                fl = float(np.interp(banda, ctx.get("x_linha_base", x), lb)) if lb is not None else np.nan
                l = {"amplitude": fc["amplitude"], "z": fc["z"], "p": fc["p"], "n_nulo": fc["n_nulo"],
                     "fluorescencia": fl, "razao_pct": 100 * fc["amplitude"] / fl if fl and fl > 0 else np.nan,
                     "fluor_ok": bool(fl > fmin), "detectado": bool(fc["p"] <= d.get("limiar_p", 0.02)),
                     "excluido": nm in excluidos}
                if em:
                    xb, yb, _ = ramos_cache[(nm, em.get("ramo", d["ramo"]))]
                    l.update(DT.pico_emissao(xb, yb, laser, em.get("sg", (41, 2)), em.get("faixa", (200.0, 3790.0))))
                linhas[nm] = l
            deteccao[d["nome"]] = linhas
            g = d.get("ganho")
            if g:
                ok = {nm: v for nm, v in linhas.items() if not v["excluido"]}
                gs = [nm for nm in ok if _casa(meta[nm], g["grupo"])]
                rs = [nm for nm in ok if _casa(meta[nm], g["referencia"])]
                rs_fl = [nm for nm in rs if ok[nm]["fluor_ok"]]
                if gs and rs:
                    am_g = np.mean([ok[nm]["amplitude"] for nm in gs])
                    am_r = np.mean([ok[nm]["amplitude"] for nm in rs])
                    rz_g = np.mean([ok[nm]["razao_pct"] for nm in gs])
                    rz_r = np.mean([ok[nm]["razao_pct"] for nm in rs])
                    ganhos[d["nome"]] = {
                        "grupo": gs, "referencia": rs, "amp_grupo": float(am_g), "amp_ref": float(am_r),
                        "razao_grupo": float(rz_g), "razao_ref": float(rz_r),
                        "ganho_amplitude": float(am_g / am_r) if am_r else np.nan,
                        "ganho_razao": float(rz_g / rz_r) if rz_r else np.nan,
                        "razao_ref_fluor_ok": float(np.mean([ok[nm]["razao_pct"] for nm in rs_fl])) if rs_fl else np.nan,
                        "ganho_razao_fluor_ok": float(rz_g / np.mean([ok[nm]["razao_pct"] for nm in rs_fl]))
                        if rs_fl else np.nan, "referencia_fluor_ok": rs_fl}
            # série diluída: se houver concentrações nos nomes
            com_conc = [nm for nm in linhas if meta[nm].get("conc_M") not in (None,)]
            if com_conc:
                fat = d.get("serie_grupo", ["ag", "tratamento"])
                ls = []
                for nm in com_conc:
                    m_ = meta[nm]
                    grp = (f"{int(m_.get('ag') or 0):02d}AG-" + ("12h" if m_.get("tratamento") else "0h")
                           if fat == ["ag", "tratamento"] else "-".join(str(m_.get(f)) for f in fat))
                    ls.append({**linhas[nm], "grupo": grp, "conc_M": m_["conc_M"]})
                series[d["nome"]] = DT.resumo_serie(ls, "grupo", d.get("limiar_p", 0.02), fmin)
        tempos["deteccao"] = time.perf_counter() - t
        avanca()
        # ---------------------------------------------------------- calibração e ressalvas
        calib = None
        ressalvas = list(R.get("ressalvas") or [])
        c = R.get("calibracao") or {}
        if c.get("espectro_padrao") and c["espectro_padrao"] in nomes:
            x, y = self.lote.por_nome(c["espectro_padrao"]).x, self.lote.por_nome(c["espectro_padrao"]).y
            try:
                calib = QC.calibrar_eixo(x, y - QC.qc_espectro("p", x, y).offset, c.get("padrao", "Si"))
                calib.pop("corrigir", None)
            except ValueError as err:
                ressalvas.append(f"calibração do eixo falhou: {err}")
        else:
            ressalvas.append("Sem espectro de padrão de deslocamento (Si 520,7 cm⁻¹, poliestireno ou ciclo-hexano) "
                             "no lote: o eixo não foi calibrado; posições absolutas valem ± o erro do instrumento.")
        if not c.get("srm_intensidade"):
            ressalvas.append("Sem padrão de intensidade (NIST SRM): a resposta espectral não foi corrigida; "
                             "compare só razões e posições.")
        ressalvas += self.ficha.ressalvas()
        alertas = []
        for rn, lst in alertas_lb.items():
            alertas.append(f"Ramo '{rn}': em {len(lst)} espectro(s) a linha de base removida é maior que "
                           f"{_lim_alerta(R['ramos'][rn]):g}% da área do sinal (ex.: {lst[0][0]}, {lst[0][1]:.0f}%). "
                           "Isso pode ser luminescência real — guarde-a como descritor (tipo area_linha_base).")
        if info.get("grupos_n_menor_3"):
            alertas.append("Grupos com n < 3: " + ", ".join(
                "/".join(ES.rotulo_nivel(f, g[f]) for f in est["fatores"]) + f" (n={g['n']})"
                for g in info["grupos_n_menor_3"]) + " — testes desses grupos têm poder muito baixo.")
        falhou = [nm for nm, v in meta.items() if not v["molde_ok"]]
        if falhou:
            alertas.append(f"{len(falhou)} nome(s) não casaram com o molde: " + ", ".join(falhou[:5]))
        tempos["total"] = time.perf_counter() - t0
        res = Resultado(R, self.ficha, nomes, meta, qcs, qc_lote, D, discrep, excluidos, grupos, testes, info, pc,
                        ajustes, deteccao, ganhos, series, alertas, ressalvas, alertas_lb, tempos, calib,
                        ramos_cache, self.lote)
        return res


def _lim_alerta(etapas):
    for e in etapas:
        if e.get("tipo") == "linha_base":
            return e.get("alerta_pct", 50.0)
    return 50.0


def procedencia_resultado(chave: str) -> Procedencia:
    """Procedência dos resultados do Analisador (para os selos nas tabelas)."""
    if chave.startswith(("ajuste", "fit", "centro", "fwhm", "area", "altura")):
        return Procedencia.AJUSTADO
    return Procedencia.MEDIDO
