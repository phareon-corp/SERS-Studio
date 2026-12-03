"""Bateria de validação: cada motor contra uma solução analítica, um limite conhecido ou um
número publicado/medido. A mesma bateria roda nos testes e na tela Validação, e grava
docs/validacao.md com a data e os valores."""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent


def _linha(motor, caso, calc, ref, tol_rel=None, tol_abs=None, nota=""):
    calc_f, ref_f = float(calc), float(ref)
    if tol_abs is not None:
        ok = abs(calc_f - ref_f) <= tol_abs
    else:
        ok = abs(calc_f - ref_f) <= tol_rel * max(abs(ref_f), 1e-300)
    return {"motor": motor, "caso": caso, "calculado": f"{calc_f:.5g}", "referencia": f"{ref_f:.5g}",
            "situacao": ("ok" if ok else "FORA") + (f" — {nota}" if nota else ""), "ok": bool(ok)}


def rodar(rapido=False, gravar=True, progresso=None):
    from .fisica import dda, fdfd2d, fluorescencia, mie, multiesfera, tmm
    from .fisica import materiais as M
    L = []
    # ---- Mie
    e = mie.Esfera.simples(10, 1.5 + 0j, 1.0)
    a = 4 * np.pi * 10 ** 3 * (1.5 ** 2 - 1) / (1.5 ** 2 + 2)
    L.append(_linha("Mie", "limite de Rayleigh: α de esfera r=10 nm, m=1,5, λ=2000 nm",
                    np.real(mie.polarizabilidade_dipolar(e, 2000)), a, 0.01))
    for d, ref in ((20, 523), (40, 527), (60, 535), (100, 570)):
        p, _ = mie.pico_lspr(mie.Esfera.simples(d / 2, "Au", "agua"), 450, 650, 1)
        L.append(_linha("Mie", f"pico LSPR Au {d} nm em água (dossiê, J&C)", p, ref, tol_abs=3))
    p, _ = mie.pico_lspr(mie.Esfera.simples(20, "Ag", 2.0), 400, 650, 1)
    L.append(_linha("Mie", "pico LSPR Ag 40 nm em n=2,0 (dossiê)", p, 513, tol_abs=3))
    s = mie.resolver(mie.Esfera.simples(30, "Au", "agua"), 552, extra_campo=10)
    L.append(_linha("Mie", "EF a 1 nm no polo, Au 60 nm, 552 nm (dossiê: 2,2e3)",
                    np.sum(abs(s.campo([[31.0, 0, 0]])) ** 2) ** 2, 2.2e3, 0.06))
    s = mie.resolver(mie.Esfera.simples(30, 1.333, 1.333), 500, nmax=30)
    P = np.array([[5.0, 3, 40], [-20, 10, -10]])
    L.append(_linha("Mie", "esfera de índice igual ao meio = onda plana (erro máx.)",
                    np.max(abs(s.campo(P) - s.campo_incidente(P))), 0.0, tol_abs=1e-10))
    s = mie.resolver(mie.Esfera.simples(1500, 1.333, 1.333), 785)
    P = np.array([[0.0, 0, 3000], [0, 0, 6000], [800, -500, 9000]])
    L.append(_linha("Mie", "esfera invisível de 3 µm = onda plana longe (k·r ≫ n_max)",
                    np.max(abs(s.campo(P) - s.campo_incidente(P))), 0.0, tol_abs=1e-8))
    s = mie.resolver(mie.Esfera.simples(1500, 1.45, 1.333), 785)
    zz = np.linspace(1600, 6000, 2201)
    I = np.sum(abs(s.campo(np.c_[0 * zz, 0 * zz, zz])) ** 2, axis=1)
    L.append(_linha("Mie", "nanojato: esfera 3 µm n=1,45 em água, 785 nm, foco z (µm; série BH e miepython: 3,648)",
                    zz[np.argmax(I)] / 1e3, 3.648, tol_abs=0.01))
    L.append(_linha("Mie", "nanojato: idem, |E|² no foco (série BH e miepython: 11,9)", I.max(), 11.9, 0.02))
    e1 = mie.Esfera.simples(30, "Au", "agua")
    e2 = mie.Esfera([mie.Camada(15, "Au"), mie.Camada(30, "Au")], "agua")
    L.append(_linha("Mie", "multicamada com camadas iguais = homogênea (Q_ext, 520 nm)",
                    mie.resolver(e2, 520).eficiencias()["Qext"], mie.resolver(e1, 520).eficiencias()["Qext"], 1e-9))
    # ---- fluorescência
    t = fluorescencia.taxas(mie.Esfera.simples(50, 2.0, 1.0), 600, [60.0])
    L.append(_linha("Emissor", "esfera sem perdas: Γ_total = Γ_rad (⊥)", t["perp_total"][0], t["perp_rad"][0], 1e-9))
    # ---- dímero
    e = mie.Esfera.simples(20, "Au", "agua")
    so = multiesfera.resolver(multiesfera.Cadeia([e], [0.0]), 530, kdir=(0, 0, 1), pol=(1, 0, 0), nmax=12)
    sm = mie.resolver(e, 530, nmax=12)
    Q = np.array([[25.0, 3, 4], [0, 22, -5]])
    L.append(_linha("Dímero", "uma esfera só = Mie (erro máx. de campo)", np.max(abs(so.campo(Q) - sm.campo(Q))), 0, tol_abs=1e-9))
    so = multiesfera.resolver(multiesfera.Cadeia.dimero(mie.Esfera.simples(30, 2.5, 1.33), 3), 600)
    sc = so.secoes()
    L.append(_linha("Dímero", "dímero sem perdas: C_ext (teorema óptico) = C_sca (campo distante)", sc["Cext"], sc["Csca"], 1e-3))
    if not rapido:
        a1 = multiesfera.ef_gap(multiesfera.resolver(multiesfera.Cadeia.dimero(mie.Esfera.simples(30, "Au", "agua"), 2), 633, nmax=50))
        a2 = multiesfera.ef_gap(multiesfera.resolver(multiesfera.Cadeia.dimero(mie.Esfera.simples(30, "Au", "agua"), 2), 633, nmax=70))
        L.append(_linha("Dímero", "convergência em n_max: EF no gap 2 nm (50 vs 70)", a1, a2, 0.01))
    # ---- TMM
    L.append(_linha("Filmes", "Fresnel ar/vidro n=1,5 em incidência normal", tmm.resolver(tmm.Pilha.simples(1.0, [], 1.5), 600)["R"], 0.04, 1e-9))
    n = np.sqrt(1.5)
    L.append(_linha("Filmes", "antirrefletor λ/4", tmm.resolver(tmm.Pilha.simples(1.0, [(n, 600 / (4 * n))], 1.5), 600)["R"], 0, tol_abs=1e-12))
    # ---- FDFD
    cel = fdfd2d.Celula2D(50, 1200, 5, lambda X, Z, l: np.where(Z < 500, 1.5 ** 2, 1.0), "ar", 1.5)
    L.append(_linha("FDFD 2-D", "interface ar/vidro (TE): R = 0,04", fdfd2d.resolver(cel, 600, "TE").R, 0.04, 0.02))
    lam, r = 550, 20
    m = complex(M.obter("Au").nk(lam))
    cel = fdfd2d.Celula2D(320, 320, 1.0, lambda X, Z, l: np.where((X - 160) ** 2 + (Z - 160) ** 2 <= r * r, m ** 2, 1.333 ** 2),
                          1.333, 1.333, periodico=False, n_pml=35)
    an = fdfd2d.mie_cilindro(m / 1.333, 2 * np.pi * 1.333 / lam * r, "TE")["Qabs"] * 2 * r
    L.append(_linha("FDFD 2-D", "cilindro de Au r=20 nm, TE: C_abs vs Mie de cilindro", fdfd2d.absorcao(fdfd2d.resolver(cel, lam, "TE")), an, 0.02))
    an = fdfd2d.mie_cilindro(m / 1.333, 2 * np.pi * 1.333 / lam * r, "TM")["Qabs"] * 2 * r
    L.append(_linha("FDFD 2-D", "cilindro de Au r=20 nm, TM (plasmon) dx=1 nm", fdfd2d.absorcao(fdfd2d.resolver(cel, lam, "TM")), an, 0.15,
                    nota="erro de escada; converge com dx"))
    # ---- DDA
    a = dda.esfera_alvo(20, "Au", 2.0)
    s = dda.resolver(a, 520, "agua")
    ref = mie.resolver(mie.Esfera.simples(a.raio_equivalente(), "Au", "agua"), 520).secoes()["Cext"]
    L.append(_linha("DDA", "esfera de Au r=20 nm, d=2 nm, 520 nm: C_ext vs Mie", s.secoes()["Cext"], ref, 0.06))
    if not rapido:
        r = dda.resolver_extrapolado(lambda d: dda.esfera_alvo(20, "Au", d), 1.0, 600, meio="agua")
        ref = mie.resolver(mie.Esfera.simples(20, "Au", "agua"), 600).secoes()["Cext"]
        L.append(_linha("DDA", "Au r=20 nm, 600 nm, Richardson (1 e 2 nm)", r["secoes"]["Cext"], ref, 0.06))
    # ---- estatística
    from .estatistica import analises as A
    h = A.lei_potencia_truncada(n=400000)
    L.append(_linha("Estatística", "hot spots: % de moléculas com 80% do sinal (Le Ru 2006: 0,64%)", 100 * h["frac_moleculas_80pct"], 0.64, 0.05))
    L.append(_linha("Estatística", "CV Poisson composto, 100 tags, σ=0,5 (dossiê: 11,3%)", 100 * A.cv_poisson_composto(100, 0.5), 11.3, 0.01))
    # ---- dados medidos
    try:
        from .calibracao.medidas import Conjunto
        c = Conjunto.abrir()
        t = c.analisar_rodamina("TGZ-10AG-12h-Rod_1")
        L.append(_linha("Reanálise", "razão Raman/fluorescência de 10AG-12h-Rod_1 (relatório: 8,04%)", t["razao_pct"], 8.04, 0.08))
        L.append(_linha("Reanálise", "fluorescência em 1363 de 10AG-12h-Rod_1 (relatório: 4892)", t["fluorescencia"], 4892, 0.01))
    except FileNotFoundError:
        pass
    # ---- Analisador (receita vidro_TGZ_R6G contra raman_numbers.json)
    from .calibracao.medidas import locais_padrao
    lote = next(iter(locais_padrao()), None)          # o lote é anexado localmente; não vem no repositório
    if lote is not None:
        from .analise import analisador as AN, importacao as IM, receitas as RC
        res = AN.Analise(RC.carregar("vidro_TGZ_R6G"), IM.ler_lote(lote)).rodar()
        L.append(_linha("Analisador", "offset mediano do detector (relatório: 766,2)", res.qc_lote["offset_mediana"],
                        766.22, tol_abs=0.5))
        esperado = {"TGZ-00AG-12h_1", "TGZ-50AG-12h_3"}
        L.append(_linha("Analisador", "discrepantes por luminescência = exatamente 00AG-12h_1 e 50AG-12h_3 (erros)",
                        len(set(res.discrepantes) ^ esperado), 0, tol_abs=0))
        p = {(t["descritor"], t["contraste"]): t for t in res.testes}
        t = p[("H750", "12h − 0h | Ag50")]
        L.append(_linha("Analisador", "p de Welch H750 12h − 0h | Ag50 (relatório: 5,2e-4; significativo com "
                        "Bonferroni em 60)", t["p_welch"], 5.2e-4, 0.10,
                        nota="" if t["significativo"] and res.testes_info["m"] == 60 else "Bonferroni não confere"))
        L.append(_linha("Analisador", "amplitude R6G do filtro casado, 10AG-12h-Rod_1 (relatório: 393,5)",
                        res.deteccao["R6G"]["TGZ-10AG-12h-Rod_1"]["amplitude"], 393.5, 0.03))
    if gravar:
        _gravar(L)
    return L


def _gravar(L):
    p = RAIZ / "docs" / "validacao.md"
    p.parent.mkdir(parents=True, exist_ok=True)
    ok = sum(l["ok"] for l in L)
    linhas = [f"# Validação dos motores — {dt.date.today().isoformat()}", "",
              f"{ok} de {len(L)} casos dentro da tolerância. Gerado por `sers-studio --validar`.", "",
              "| motor | caso | calculado | referência | situação |", "|---|---|---|---|---|"]
    for l in L:
        linhas.append(f"| {l['motor']} | {l['caso']} | {l['calculado']} | {l['referencia']} | {l['situacao']} |")
    p.write_text("\n".join(linhas) + "\n", encoding="utf-8")
