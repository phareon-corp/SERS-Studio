"""Estatística do lote: tabela por grupo, contrastes com Welch e correção para comparações
múltiplas, tamanho de efeito (Hedges g) com IC, PCA e poder estatístico."""
from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy import stats

CORRECOES = ("bonferroni", "holm", "bh", "nenhuma")
NOME_CORRECAO = {"bonferroni": "Bonferroni", "holm": "Holm", "bh": "Benjamini-Hochberg", "nenhuma": "sem correção"}


def rotulo_nivel(fator, v) -> str:
    """Rótulo curto de um nível (como no relatório: Ag00, 12h/0h)."""
    if fator == "ag":
        return f"Ag{int(v):02d}"
    if fator == "tratamento":
        return "12h" if v else "0h"
    if isinstance(v, bool):
        return f"{fator}={'sim' if v else 'não'}"
    return f"{fator}={v}"


def tabela_grupos(linhas: list[dict], fatores: list[str], descritores: list[str], centrais: dict | None = None):
    """linhas: {meta..., descritor: valor}. Devolve [{fatores..., n, X, X_sd, X_mediana, X_media}] ordenado."""
    centrais = centrais or {}
    grupos = {}
    for l in linhas:
        grupos.setdefault(tuple(l.get(f) for f in fatores), []).append(l)
    out = []
    for chave in sorted(grupos, key=lambda t: tuple((v is None, v) for v in t)):
        ls = grupos[chave]
        d = dict(zip(fatores, chave))
        d["n"] = len(ls)
        for k in descritores:
            v = np.array([l[k] for l in ls], float)
            v = v[np.isfinite(v)]
            media = float(v.mean()) if len(v) else np.nan
            med = float(np.median(v)) if len(v) else np.nan
            d[k] = med if centrais.get(k) == "mediana" else media
            d[k + "_sd"] = float(v.std(ddof=1)) if len(v) > 1 else np.nan
            d[k + "_media"] = media
            d[k + "_mediana"] = med
        out.append(d)
    return out


def hedges_g(a, b, conf=0.95):
    """g de Hedges (b − a) e IC aproximado (Hedges & Olkin 1985)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    if sp == 0:
        return np.nan, (np.nan, np.nan)
    d = (b.mean() - a.mean()) / sp
    J = 1 - 3 / (4 * (na + nb) - 9)
    g = J * d
    se = np.sqrt((na + nb) / (na * nb) + g ** 2 / (2 * (na + nb)))
    zc = stats.norm.ppf(0.5 + conf / 2)
    return float(g), (float(g - zc * se), float(g + zc * se))


def poder_t(d, n, alfa):
    """Poder do teste t bilateral de duas amostras iguais (n por grupo), efeito padronizado d."""
    if n < 2 or not np.isfinite(d):
        return np.nan
    df = 2 * n - 2
    nc = abs(d) * np.sqrt(n / 2)
    tc = stats.t.ppf(1 - alfa / 2, df)
    return float(1 - stats.nct.cdf(tc, df, nc) + stats.nct.cdf(-tc, df, nc))


def n_para_poder(d, alfa, poder=0.8, n_max=1000):
    """Réplicas por grupo para detectar o efeito d com o poder pedido (α já corrigido)."""
    if not np.isfinite(d) or d == 0:
        return None
    for n in range(2, n_max + 1):
        if poder_t(d, n, alfa) >= poder:
            return n
    return None


def corrigir(pvals, metodo="bonferroni", alfa=0.05):
    """(p ajustados, significativo?) para Bonferroni, Holm ou Benjamini-Hochberg."""
    p = np.asarray(pvals, float)
    m = len(p)
    if m == 0:
        return p, np.zeros(0, bool)
    if metodo == "nenhuma":
        return p.copy(), p < alfa
    if metodo == "bonferroni":
        adj = np.minimum(p * m, 1.0)
        return adj, p < alfa / m
    o = np.argsort(p)
    if metodo == "holm":
        adj_o = np.maximum.accumulate((m - np.arange(m)) * p[o])
    elif metodo == "bh":
        q = p[o] * m / np.arange(1, m + 1)
        adj_o = np.minimum.accumulate(q[::-1])[::-1]
    else:
        raise ValueError(f"correção desconhecida: {metodo} (use {', '.join(CORRECOES)})")
    adj = np.empty(m)
    adj[o] = np.minimum(adj_o, 1.0)
    return adj, adj < alfa


def _montar_contrastes(linhas, fatores, spec):
    """spec: {fator, referencia (opcional), por (fator de estratificação, opcional)}.

    Com referência: cada nível contra a referência. Sem: todos os pares do fator."""
    f = spec["fator"]
    por = spec.get("por")
    niveis = sorted({l.get(f) for l in linhas}, key=lambda v: (v is None, v))
    estratos = sorted({l.get(por) for l in linhas}, key=lambda v: (v is None, v)) if por else [None]
    pares = []
    if "referencia" in spec and spec["referencia"] is not None:
        ref = spec["referencia"]
        pares = [(ref, n) for n in niveis if n != ref]
    else:
        pares = list(combinations(niveis, 2))
    out = []
    for e in estratos:
        for a, b in pares:
            out.append((f, a, b, por, e))
    return out


def contrastes(linhas: list[dict], fatores: list[str], descritores: list[str], specs: list[dict],
               correcao="bonferroni", alfa=0.05, conf=0.95, poder_alvo=0.8):
    """Welch para cada (descritor × contraste), correção sobre a família inteira."""
    testes = []
    for k in descritores:
        for spec in specs:
            for f, a, b, por, e in _montar_contrastes(linhas, fatores, spec):
                sa = [l[k] for l in linhas if l.get(f) == a and (por is None or l.get(por) == e)]
                sb = [l[k] for l in linhas if l.get(f) == b and (por is None or l.get(por) == e)]
                sa = np.array([v for v in sa if np.isfinite(v)])
                sb = np.array([v for v in sb if np.isfinite(v)])
                if len(sa) < 2 or len(sb) < 2:
                    continue
                t, p = stats.ttest_ind(sb, sa, equal_var=False)
                g, ic = hedges_g(sa, sb, conf)
                rot = f"{rotulo_nivel(f, b)} − {rotulo_nivel(f, a)}" + (f" | {rotulo_nivel(por, e)}" if por else "")
                testes.append({"descritor": k, "contraste": rot, "fator": f, "nivel_a": a, "nivel_b": b,
                               "estrato_fator": por, "estrato": e, "n_a": len(sa), "n_b": len(sb),
                               "media_a": float(sa.mean()), "media_b": float(sb.mean()),
                               "dif": float(sb.mean() - sa.mean()), "t": float(t), "p_welch": float(p),
                               "hedges_g": g, "g_ic_inf": ic[0], "g_ic_sup": ic[1],
                               "aviso_n": bool(len(sa) < 3 or len(sb) < 3)})
    adj, sig = corrigir([t["p_welch"] for t in testes], correcao, alfa)
    m = len(testes)
    alfa_ef = alfa / m if correcao in ("bonferroni",) and m else alfa
    for t, pa, s in zip(testes, adj, sig):
        t["p_ajustado"] = float(pa)
        t["significativo"] = bool(s)
        t["n_para_poder"] = n_para_poder(t["hedges_g"], alfa_ef, poder_alvo)
    return testes, {"m": m, "correcao": correcao, "alfa": alfa, "alfa_por_teste": alfa_ef}


def pca(linhas: list[dict], descritores: list[str], n_comp=2):
    """PCA dos descritores padronizados (z-score). Devolve escores, cargas e variância explicada."""
    X = np.array([[l[k] for k in descritores] for l in linhas], float)
    ok = np.all(np.isfinite(X), axis=1)
    Xo = X[ok]
    if len(Xo) < 3:
        return None
    mu, sd = Xo.mean(0), Xo.std(0, ddof=1)
    sd[sd == 0] = 1.0
    Z = (Xo - mu) / sd
    U, S, Vt = np.linalg.svd(Z, full_matrices=False)
    # sinal determinístico: maior carga absoluta de cada componente positiva
    for i in range(len(Vt)):
        j = np.argmax(np.abs(Vt[i]))
        if Vt[i, j] < 0:
            Vt[i] *= -1
            U[:, i] *= -1
    esc = U[:, :n_comp] * S[:n_comp]
    var = S ** 2 / np.sum(S ** 2)
    escores = np.full((len(X), n_comp), np.nan)
    escores[ok] = esc
    return {"escores": escores, "cargas": Vt[:n_comp].T, "variancia": var[:n_comp], "descritores": descritores,
            "validos": ok}


METODO_ESTATISTICA = {
    "titulo": "Estatística entre grupos",
    "equacao": ["t = (x̄_b − x̄_a) / √(s_a²/n_a + s_b²/n_b),  graus de liberdade de Welch-Satterthwaite",
                "Bonferroni: significativo se p < α/m;  Holm: p₍ᵢ₎·(m − i + 1);  BH: p₍ᵢ₎·m/i (FDR)",
                "g = J·(x̄_b − x̄_a)/s_p,  J = 1 − 3/(4(n_a+n_b) − 9);  EP(g) ≈ √((n_a+n_b)/(n_a n_b) + g²/(2(n_a+n_b)))",
                "poder: t não central com δ = |g|·√(n/2), gl = 2n − 2"],
    "passos": ["Agrupa os espectros pelos fatores (ex.: teor de Ag × tratamento), sem os discrepantes.",
               "Para cada descritor e contraste, faz Welch (não supõe variâncias iguais).",
               "Corrige para a família inteira de m testes.",
               "Calcula g de Hedges com IC e quantas réplicas dariam 80 % de poder para esse efeito.",
               "PCA dos descritores padronizados para ver a separação dos grupos."],
    "hipoteses": ["Réplicas independentes (pontos diferentes, não reaquisições do mesmo ponto).",
                  "Distribuição aproximadamente normal dentro do grupo."],
    "validade": ["Com n = 2 ou 3 por grupo, o Welch tem pouquíssimos graus de liberdade: p pequenos são frágeis e o "
                 "poder é baixo — o número de réplicas sugerido diz quanto falta.",
                 "Com efeitos enormes e n mínimo (n=2), o g e o seu IC ficam instáveis.",
                 "Bonferroni é conservador com m grande (60 testes no relatório)."],
    "referencias": ["Welch, Biometrika 34 (1947) 28", "Holm, Scand. J. Stat. 6 (1979) 65",
                    "Benjamini & Hochberg, JRSS B 57 (1995) 289", "Hedges & Olkin, Statistical Methods for "
                    "Meta-Analysis (1985)"],
}
