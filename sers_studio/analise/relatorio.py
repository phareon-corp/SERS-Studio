"""Saídas do Analisador: CSVs determinísticos, PDF (PdfPages) e HTML.

CSVs: descritores_por_espectro, resumo_por_grupo, ajustes, testes, qc, deteccao,
serie_resumo (se houver), ganhos, parametros_vidro. Formatação fixa (10 algarismos
significativos, ordem estável) para que a reanálise dê arquivos idênticos byte a byte.
"""
from __future__ import annotations

import base64
import csv
import html
import io
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from ..nucleo.metodo import metodo_html
from ..nucleo.parametros import Procedencia
from . import ajuste as AJ
from . import deteccao as DT
from . import estatistica as ES
from . import figuras as FG
from . import qc as QCm
from .descritores import explicar as explicar_desc
from .etapas import Pipeline


def fmt(v) -> str:
    if v is None:
        return ""
    if isinstance(v, (bool, np.bool_)):
        return "True" if v else "False"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        v = float(v)
        if not np.isfinite(v):
            return "nan" if np.isnan(v) else ("inf" if v > 0 else "-inf")
        s = format(v, ".10g")
        return "0" if s == "-0" else s
    if isinstance(v, (list, tuple)):
        return ";".join(fmt(x) for x in v)
    return str(v)


def escrever_csv(caminho, linhas: list[dict], colunas: list[str] | None = None):
    colunas = colunas or list(dict.fromkeys(k for l in linhas for k in l))
    with open(caminho, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(colunas)
        for l in linhas:
            w.writerow([fmt(l.get(c)) for c in colunas])


# ====================================================================== tabelas
def _meta_cols(res):
    campos = []
    for n in res.nomes:
        for k in res.meta[n]:
            if k not in campos and k not in ("nome", "molde_ok"):
                campos.append(k)
    return campos


def tabela_descritores(res) -> list[dict]:
    mc = _meta_cols(res)
    out = []
    for n in res.nomes:
        d = {"nome": n, **{k: res.meta[n].get(k) for k in mc}}
        d.update(res.descritores[n])
        d["discrepante"] = n in res.discrepantes
        d["motivo"] = "; ".join(res.discrepantes.get(n, [])) or res.excluidos.get(n, "")
        out.append(d)
    return out


def tabela_grupos(res) -> list[dict]:
    est = res.receita.get("estatistica") or {}
    ks = est.get("descritores", [])
    cols = list(est.get("fatores", [])) + ["n"]
    for k in ks:
        cols += [k, k + "_sd"]
    return [{c: g.get(c) for c in cols} for g in res.grupos]


def tabela_ajustes(res) -> list[dict]:
    out = []
    for nome_aj in sorted(res.ajustes):
        for n in res.nomes:
            r = res.ajustes[nome_aj].get(n)
            if r is None:
                continue
            if isinstance(r, Exception):
                out.append({"ajuste": nome_aj, "espectro": n, "erro": str(r)})
                continue
            for b in r.bandas():
                out.append({"ajuste": nome_aj, "espectro": n, **b, "r2": r.r2, "aic": r.aic, "bic": r.bic,
                            "avisos": " | ".join(r.avisos), "procedencia": Procedencia.AJUSTADO.value})
    return out


def tabela_testes(res) -> list[dict]:
    cols = ["descritor", "contraste", "n_a", "n_b", "media_a", "media_b", "dif", "t", "p_welch", "p_ajustado",
            "significativo", "hedges_g", "g_ic_inf", "g_ic_sup", "n_para_poder", "aviso_n"]
    return [{c: t.get(c) for c in cols} for t in res.testes]


def tabela_qc(res) -> list[dict]:
    return [q.linha() for q in res.qc]


def tabela_deteccao(res) -> list[dict]:
    out = []
    for nd in sorted(res.deteccao):
        for n in res.nomes:
            l = res.deteccao[nd].get(n)
            if l is not None:
                out.append({"deteccao": nd, "espectro": n, **l})
    return out


def tabela_parametros_vidro(res) -> list[dict]:
    """Áreas relativas da deconvolução do vidro por espectro (formato documentado em docs/analisador.md)."""
    nome_aj = res.receita.get("exportar_vidro")
    if not nome_aj or nome_aj not in res.ajustes:
        return []
    mc = _meta_cols(res)
    out = []
    for n in res.nomes:
        r = res.ajustes[nome_aj].get(n)
        if r is None or isinstance(r, Exception):
            continue
        d = {"espectro": n, **{k: res.meta[n].get(k) for k in mc}, "r2": r.r2}
        for b in r.bandas():
            d[f"area_rel_{b['banda']}"] = b["area_rel"]
            d[f"centro_{b['banda']}"] = b["centro"]
            d[f"fwhm_{b['banda']}"] = b["fwhm"]
        out.append(d)
    return out


def tabela_ganhos(res) -> list[dict]:
    out = []
    for nd, g in sorted(res.ganhos.items()):
        out.append({"deteccao": nd, **{k: v for k, v in g.items() if not isinstance(v, list)},
                    "grupo": ";".join(g["grupo"]), "referencia": ";".join(g["referencia"])})
    return out


def escrever_csvs(res, pasta) -> list[str]:
    pasta = Path(pasta)
    pasta.mkdir(parents=True, exist_ok=True)
    arqs = {"descritores_por_espectro.csv": tabela_descritores(res), "resumo_por_grupo.csv": tabela_grupos(res),
            "ajustes.csv": tabela_ajustes(res), "testes.csv": tabela_testes(res), "qc.csv": tabela_qc(res),
            "deteccao.csv": tabela_deteccao(res), "ganhos.csv": tabela_ganhos(res),
            "parametros_vidro.csv": tabela_parametros_vidro(res)}
    for nd, S in sorted(res.series.items()):
        arqs[f"serie_resumo_{nd}.csv"] = S["resumo"]
        arqs[f"serie_EF_{nd}.csv"] = S["ef"]
        arqs[f"serie_LOD_{nd}.csv"] = [{"grupo": g, "LOD_M": v, "inclinacao_loglog": S["inclinacao"].get(g)}
                                       for g, v in sorted(S["lod"].items(), key=lambda kv: str(kv[0]))]
    escritos = []
    for nome, linhas in arqs.items():
        if not linhas:
            continue
        escrever_csv(pasta / nome, linhas)
        escritos.append(nome)
    return sorted(escritos)


# ====================================================================== método
def descricao_metodo(res) -> list[dict]:
    """Blocos do método completo (cada um vira um painel 'Como foi calculado')."""
    out = [QCm.METODO_QC]
    for nome, et in res.receita["ramos"].items():
        p = Pipeline.de_lista(et, nome)
        passos = [e.resumo() for e in p.etapas if e.ativa]
        pars = [f for e in p.etapas if e.ativa for f in e.parametros.values()
                if not (e.TIPO == "linha_base" and f.chave not in _usados_lb(e))]
        out.append({"titulo": f"Ramo de pré-processamento '{nome}'", "passos": passos, "parametros": pars})
    out.append(explicar_desc(res.descritores_usados()))
    if res.testes:
        out.append(ES.METODO_ESTATISTICA)
    if res.ajustes:
        out.append(AJ.METODO_AJUSTE)
    if res.deteccao:
        out.append(DT.METODO_DETECCAO)
    return out


def _usados_lb(e):
    m = e.v("metodo")
    base = {"metodo", "regiao_min", "regiao_max", "alerta_pct"}
    return base | {"als": {"lam", "p", "niter"}, "arpls": {"lam", "niter"}, "snip": {"meia_janela"},
                   "rolling_ball": {"meia_janela"}, "polinomio": {"ordem", "ancoras"},
                   "mediana_janela": {"ancoras"}, "nenhuma": set()}[m]


# ====================================================================== figuras
def _figuras(res, tema="claro"):
    from ..viz import estilo
    estilo.aplicar(tema)
    figs = []

    def nova(titulo, fn, tam=(10, 6)):
        f = Figure(figsize=tam)
        FigureCanvasAgg(f)
        f.set_facecolor(estilo.paleta()["bg"])
        try:
            fn(f)
            figs.append((titulo, f))
        except Exception as e:      # uma figura com problema não derruba o relatório
            figs.append((f"{titulo} (falhou: {e})", f))
    nova("Controle de qualidade", lambda f: FG.qc(f, res))
    ramo_principal = next(iter(res.receita["ramos"]))
    est = res.receita.get("estatistica") or {}
    from .analisador import _casa
    nomes_f = [n for n in res.nomes if _casa(res.meta[n], est.get("filtro"))] or None
    nova(f"Lote — ramo {ramo_principal}", lambda f: FG.lote(f, res, ramo_principal, nomes=nomes_f, faixa=(150, 1800)))
    for k in est.get("descritores", []):
        nova(f"Descritor {k}", lambda f, k=k: FG.descritor(f, res, k), (8, 4.5))
    if res.pca:
        nova("PCA", lambda f: FG.pca(f, res))
        nova("Mapa de descritores", lambda f: FG.mapa_parametros(f, res), (8, 7))
    for nd in res.deteccao:
        nova(f"Detecção {nd}", lambda f, nd=nd: FG.deteccao(f, res, nd))
    for nd, S in res.series.items():
        nova(f"Série diluída {nd}", lambda f, S=S: FG.serie(f, S))
    for na, rs in res.ajustes.items():
        primeiro = next((n for n in res.nomes if n in rs and not isinstance(rs[n], Exception)), None)
        if primeiro:
            nova(f"Ajuste {na} — {primeiro}", lambda f, r=rs[primeiro], t=primeiro: FG.ajuste(f, r, t))
    return figs


# ====================================================================== PDF
def _pagina_texto(pdf, titulo, linhas, tam=(8.27, 11.69)):
    import textwrap
    quebradas = []
    for l in linhas:
        ind = len(l) - len(l.lstrip())
        quebradas += textwrap.wrap(l, 125, subsequent_indent=" " * (ind + 4)) or [""]
    linhas = quebradas
    por_pag = 62
    for i in range(0, max(len(linhas), 1), por_pag):
        f = Figure(figsize=tam)
        FigureCanvasAgg(f)
        f.text(0.06, 0.96, titulo + (" (cont.)" if i else ""), fontsize=12, weight="bold", va="top")
        y = 0.92
        for l in linhas[i:i + por_pag]:
            f.text(0.06, y, l, fontsize=7, va="top", family="monospace")
            y -= 0.0142
        pdf.savefig(f)


def _tabela_texto(linhas: list[dict], cols: list[str], larg=11) -> list[str]:
    def c(v):
        s = fmt(v)
        try:
            s = f"{float(s):.4g}" if s not in ("", "True", "False") and not s.isalpha() else s
        except ValueError:
            pass
        return s[:larg].ljust(larg)
    out = ["".join(cc[:larg].ljust(larg) for cc in cols)]
    for l in linhas:
        out.append("".join(c(l.get(cc)) for cc in cols))
    return out


def relatorio_pdf(res, caminho, tema="claro"):
    from matplotlib.backends.backend_pdf import PdfPages
    R = res.receita
    with PdfPages(caminho) as pdf:
        cab = [f"Receita: {R['nome']} (versão {R.get('versao', 1)})", f"Espectros: {len(res.nomes)}", "",
               "Ficha do lote:"]
        for p in res.ficha.campos:
            if p.padrao not in ("", None, 0, 0.0):
                cab.append(f"  [{p.procedencia.letra}] {p.rotulo}: {p.padrao} {p.unidade}  {p.fonte}")
        cab += ["", "Ressalvas:"] + [f"  · {r}" for r in res.ressalvas] + ["", "Alertas:"] + \
               [f"  ! {a}" for a in res.alertas] + ["", "Discrepantes:"] + \
               [f"  {n}: {'; '.join(m)}" for n, m in res.discrepantes.items()] + \
               [f"  {n}: {m} (excluído)" for n, m in res.excluidos.items()]
        L = res.qc_lote
        cab += ["", "QC do lote:", f"  offset mediano {L['offset_mediana']:.2f}; ruído de escuro {L['ruido_escuro_mediana']:.3f}",
                f"  laser {L['laser_c_mediana']:.2f} ± {L['laser_c_dp']:.2f} cm⁻¹; FWHM {L['laser_fwhm_mediana']:.2f}",
                f"  eixo {L['x_min']:.1f} a {L['x_max']:.1f} cm⁻¹, {L['n_pontos']} pontos; semáforo {L['semaforo']}"]
        _pagina_texto(pdf, "SERS-Studio · Analisador Raman", cab)
        met = []
        for b in descricao_metodo(res):
            met.append(f"■ {b.get('titulo', '')}")
            for e in (b.get("equacao") if isinstance(b.get("equacao"), list) else [b.get("equacao")] if b.get("equacao") else []):
                met.append(f"    {e}")
            for s in b.get("passos", []) or []:
                met.append(f"   – {s}")
            for p in b.get("parametros", []) or []:
                met.append(f"     [{p.procedencia.letra}] {p.rotulo} = {p.padrao} {p.unidade}")
            for h in b.get("hipoteses", []) or []:
                met.append(f"   hipótese: {h}")
            for v in b.get("validade", []) or []:
                met.append(f"   onde quebra: {v}")
            met.append("")
        _pagina_texto(pdf, "Método (com procedência dos parâmetros)", met)
        if res.grupos:
            est = R["estatistica"]
            cols = list(est["fatores"]) + ["n"] + est["descritores"]
            _pagina_texto(pdf, "Descritores por grupo (valor central)", _tabela_texto(res.grupos, cols))
        if res.testes:
            info = res.testes_info
            lin = [f"{info['m']} testes; correção {ES.NOME_CORRECAO[info['correcao']]}; α = {info['alfa']}", ""]
            lin += _tabela_texto(sorted(res.testes, key=lambda t: t["p_welch"])[:50],
                                 ["descritor", "contraste", "dif", "p_welch", "p_ajustado", "significativo", "hedges_g",
                                  "n_para_poder"], 14)
            _pagina_texto(pdf, "Testes entre grupos (50 menores p)", lin)
        if res.ganhos:
            lin = []
            for nd, g in res.ganhos.items():
                lin += [f"{nd}: ganho na amplitude {g['ganho_amplitude']:.3g}×; na razão {g['ganho_razao']:.3g}× "
                        f"(referência com fluorescência > mínimo: {g['ganho_razao_fluor_ok']:.3g}×)"]
            lin += [""] + _tabela_texto(tabela_deteccao(res), ["espectro", "amplitude", "z", "p", "fluorescencia",
                                                               "razao_pct", "em_pico_nm"], 16)
            _pagina_texto(pdf, "Detecção do analito", lin)
        for titulo, f in _figuras(res, tema):
            f.suptitle(titulo, x=0.01, ha="left", fontsize=10)
            pdf.savefig(f)
    return caminho


# ====================================================================== HTML
def _png64(f) -> str:
    b = io.BytesIO()
    f.savefig(b, format="png", dpi=110, facecolor=f.get_facecolor(), bbox_inches="tight")
    return base64.b64encode(b.getvalue()).decode()


def _tabela_html(linhas, cols, selo=None):
    e = html.escape
    h = "<table><tr>" + "".join(f"<th>{e(c)}</th>" for c in cols) + ("<th>procedência</th>" if selo else "") + "</tr>"
    for l in linhas:
        h += "<tr>" + "".join(f"<td>{e(_curto(l.get(c)))}</td>" for c in cols)
        if selo:
            h += f"<td class='selo {selo.value}'>{selo.letra} {e(selo.rotulo)}</td>"
        h += "</tr>"
    return h + "</table>"


def _curto(v):
    if isinstance(v, (float, np.floating)):
        return f"{float(v):.4g}"
    return fmt(v)


def relatorio_html(res, caminho, tema="claro"):
    R = res.receita
    e = html.escape
    partes = [f"<h1>Analisador Raman — {e(R['nome'])}</h1>",
              f"<p>{len(res.nomes)} espectros. {e(R.get('descricao', ''))}</p>", "<h2>Ficha do lote</h2><ul>"]
    for p in res.ficha.campos:
        if p.padrao not in ("", None, 0, 0.0):
            partes.append(f"<li><span class='selo {p.procedencia.value}'>{p.procedencia.letra}</span> "
                          f"<b>{e(p.rotulo)}</b>: {e(str(p.padrao))} {e(p.unidade)} <i>{e(p.fonte)}</i></li>")
    partes.append("</ul><h2>Ressalvas e alertas</h2><ul>")
    partes += [f"<li>{e(r)}</li>" for r in res.ressalvas] + [f"<li><b>!</b> {e(a)}</li>" for a in res.alertas]
    partes.append("</ul><h2>Discrepantes</h2><ul>")
    partes += [f"<li>{e(n)}: {e('; '.join(m))}</li>" for n, m in res.discrepantes.items()]
    partes += [f"<li>{e(n)}: {e(m)} (excluído)</li>" for n, m in res.excluidos.items()]
    partes.append("</ul><h2>Método</h2>")
    for b in descricao_metodo(res):
        partes.append(f"<div class='metodo'>{metodo_html(b)}</div>")
    if res.grupos:
        est = R["estatistica"]
        partes.append("<h2>Descritores por grupo</h2>")
        cols = list(est["fatores"]) + ["n"] + [c for k in est["descritores"] for c in (k, k + "_sd")]
        partes.append(_tabela_html(res.grupos, cols, Procedencia.MEDIDO))
    if res.testes:
        partes.append(f"<h2>Testes ({res.testes_info['m']}, {ES.NOME_CORRECAO[res.testes_info['correcao']]})</h2>")
        partes.append(_tabela_html(sorted(res.testes, key=lambda t: t["p_welch"]),
                                   ["descritor", "contraste", "n_a", "n_b", "dif", "p_welch", "p_ajustado",
                                    "significativo", "hedges_g", "g_ic_inf", "g_ic_sup", "n_para_poder"]))
    if res.deteccao:
        partes.append("<h2>Detecção</h2>")
        for nd, g in res.ganhos.items():
            partes.append(f"<p>{e(nd)}: ganho na amplitude {g['ganho_amplitude']:.3g}×, na razão "
                          f"{g['ganho_razao']:.3g}× (só referência com fluorescência: {g['ganho_razao_fluor_ok']:.3g}×)</p>")
        partes.append(_tabela_html(tabela_deteccao(res), ["deteccao", "espectro", "amplitude", "z", "p",
                                                          "fluorescencia", "razao_pct", "detectado", "em_pico_nm"],
                                   Procedencia.MEDIDO))
    aj = tabela_ajustes(res)
    if aj:
        partes.append("<h2>Ajustes</h2>")
        partes.append(_tabela_html(aj, ["ajuste", "espectro", "banda", "centro", "centro_erro", "fwhm", "fwhm_erro",
                                        "area_rel", "r2"], Procedencia.AJUSTADO))
    partes.append("<h2>Controle de qualidade</h2>")
    partes.append(_tabela_html(tabela_qc(res), ["nome", "estado", "offset", "ruido_escuro", "laser_c", "laser_fwhm",
                                                "raios_cosmicos", "snr", "motivos"], Procedencia.MEDIDO))
    partes.append("<h2>Figuras</h2>")
    for titulo, f in _figuras(res, tema):
        partes.append(f"<figure><img alt='{e(titulo)}' src='data:image/png;base64,{_png64(f)}'>"
                      f"<figcaption>{e(titulo)}</figcaption></figure>")
    css = ("body{font-family:system-ui,sans-serif;max-width:1100px;margin:2em auto;padding:0 16px;background:#EFECE4;"
           "color:#0A0A0D}table{border-collapse:collapse;font-size:12px;margin:1em 0;display:block;overflow-x:auto}"
           "td,th{border-bottom:1px solid #ccc;padding:2px 6px;text-align:right}th{text-align:left}"
           "img{max-width:100%}.metodo{border:1px solid #ccc;border-radius:8px;padding:6px 12px;margin:8px 0;"
           "background:#F6F4EE}.selo{font-family:monospace;font-size:11px}.medido{color:#1E7A4C}"
           ".literatura{color:#2a78d6}.estimado{color:#A86400}.ajustado{color:#7B4FB8}"
           ".padrao_do_programa{color:#4A463D}.esquematico{color:#B8300B}")
    Path(caminho).write_text(f"<!doctype html><meta charset='utf-8'><title>Analisador — {e(R['nome'])}</title>"
                             f"<style>{css}</style>" + "\n".join(partes), encoding="utf-8")
    return caminho


def exportar_tudo(res, pasta, tema="claro") -> dict:
    pasta = Path(pasta)
    pasta.mkdir(parents=True, exist_ok=True)
    csvs = escrever_csvs(res, pasta)
    pdf = relatorio_pdf(res, pasta / "relatorio.pdf", tema)
    htm = relatorio_html(res, pasta / "relatorio.html", tema)
    return {"csv": csvs, "pdf": str(pdf), "html": str(htm)}
