"""Descrição de método ("como foi calculado") em HTML simples, sem Qt."""
from __future__ import annotations

from .parametros import Parametro


def metodo_html(d: dict, cor_dim="#666") -> str:
    """HTML simples do painel de método (também usado no relatório HTML)."""
    import html as _h
    esc = lambda t: _h.escape(str(t))
    out = []
    if d.get("titulo"):
        out.append(f"<p><b>{esc(d['titulo'])}</b></p>")
    if d.get("equacao"):
        eqs = d["equacao"] if isinstance(d["equacao"], (list, tuple)) else [d["equacao"]]
        out.append("".join(f"<p style='font-family:monospace'>{esc(e)}</p>" for e in eqs))
    for chave, nome in (("passos", "Passos"), ("hipoteses", "Hipóteses"), ("validade", "Onde quebra"),
                        ("referencias", "Referências")):
        itens = d.get(chave)
        if not itens:
            continue
        if isinstance(itens, str):
            itens = [itens]
        tag = "ol" if chave == "passos" else "ul"
        out.append(f"<p style='color:{cor_dim}'>{nome}</p><{tag}>" + "".join(f"<li>{esc(i)}</li>" for i in itens)
                   + f"</{tag}>")
    pars = d.get("parametros") or []
    if pars:
        out.append(f"<p style='color:{cor_dim}'>Parâmetros</p><ul>")
        for p in pars:
            if isinstance(p, Parametro):
                u = f" {p.unidade}" if p.unidade else ""
                out.append(f"<li><b>{esc(p.rotulo)}</b> = {esc(p.padrao)}{esc(u)} "
                           f"<i>[{esc(p.procedencia.rotulo)}]</i>"
                           + (f" — {esc(p.significado)}" if p.significado else "") + "</li>")
            else:
                out.append(f"<li>{esc(p)}</li>")
        out.append("</ul>")
    return "".join(out) or "<p>—</p>"
