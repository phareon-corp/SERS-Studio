"""Geradores de células unitárias com base física e estatística declarada.

Cada gerador devolve uma Celula reprodutível (semente registrada) e um dicionário de
estatísticas da realização (cobertura, gaps, frações expostas...), para comparar a
realização com o valor esperado analítico (estereologia, RSA).
"""
from __future__ import annotations

import numpy as np

from .celula import Camada, Celula, EsferaP, EstrelaP

M_AG = 107.8682            # g/mol
RHO_AG = 10.49             # g/cm³
NA = 6.02214076e23
V_ATOMO_AG_NM3 = M_AG / RHO_AG / NA * 1e21    # 0,01707 nm³


class EsferaCortadaP(EsferaP):
    """Esfera truncada por polimento: só a parte com z ≤ z_corte existe."""

    def __init__(self, centro, raio, material, z_corte, cascas=None, rotulo=""):
        super().__init__(centro, raio, material, cascas, rotulo)
        self.tipo = "esfera_cortada"
        self.z_corte = float(z_corte)

    def contem(self, X, Y, Z):
        return super().contem(X, Y, Z) & (Z <= self.z_corte)

    def caixa(self):
        mn, mx = super().caixa()
        mx = mx.copy()
        mx[2] = min(mx[2], self.z_corte)
        return mn, mx


# ------------------------------------------------------------ composição do vidro
def prata_no_vidro(teor_AgNO3_pct_massa: float, densidade_vidro_g_cm3: float = 5.3,
                   fracao_reduzida: float = 0.1) -> dict:
    """Ag disponível e fração volumétrica de metal se uma fração for reduzida e precipitada.

    teor em % em massa de AgNO₃ na batelada (os rótulos 00/05/10/50 do lote ainda precisam ser
    confirmados — ver ressalvas). Densidade padrão de teluretos 5,0–5,6 g/cm³ (estimativa)."""
    w_ag = teor_AgNO3_pct_massa / 100 * M_AG / 169.87
    n_ag = w_ag * densidade_vidro_g_cm3 / M_AG * NA          # átomos/cm³
    f_max = n_ag * V_ATOMO_AG_NM3 * 1e-21
    return {"atomos_Ag_cm3": n_ag, "fracao_vol_max": f_max, "fracao_vol_metal": f_max * fracao_reduzida,
            "fracao_reduzida": fracao_reduzida}


def densidade_numerica(fracao_vol: float, raio_medio_nm: float, sigma_g: float = 1.3) -> float:
    """n_v (partículas/nm³) para fração f e raios lognormais (média geométrica r_g, σ_g):
    ⟨r³⟩ = r_g³ exp(4,5 ln²σ_g)."""
    r3 = raio_medio_nm ** 3 * np.exp(4.5 * np.log(sigma_g) ** 2)
    return fracao_vol / (4 / 3 * np.pi * r3)


def _lognormal(rng, n, r_g, sigma_g, rmin=1.0):
    return np.maximum(rng.lognormal(np.log(r_g), np.log(max(sigma_g, 1.0001)), n), rmin)


# ------------------------------------------------------------ rota A/B: nucleação no volume
def vidro_nucleado(Lxy=400.0, profundidade=150.0, raio_medio=15.0, sigma_g=1.3, fracao_vol=2e-3,
                   ataque_nm=0.0, frac_ancoragem=0.5, metal="Ag", vidro="TGZ", meio_superior="ar",
                   semente=1, folga=0.5) -> tuple[Celula, dict]:
    """Partículas esféricas nucleadas aleatoriamente no volume (processo de esferas duras),
    superfície polida em z = 0 (vidro em z < 0) e, opcionalmente, ataque químico que remove
    'ataque_nm' de vidro (as partículas não são atacadas).

    Polimento: partículas cruzando z = 0 são cortadas (EsferaCortada). Ataque: a superfície
    desce para z = −e; partículas com mais que (1 − frac_ancoragem) do diâmetro acima da nova
    superfície se soltam (perdem ancoragem) e são removidas.
    """
    rng = np.random.default_rng(semente)
    zmin = -profundidade - ataque_nm
    vol = Lxy * Lxy * (profundidade + 2 * raio_medio * 3)
    nv = densidade_numerica(fracao_vol, raio_medio, sigma_g)
    N = rng.poisson(nv * vol)
    raios = np.sort(_lognormal(rng, N, raio_medio, sigma_g))[::-1]
    pos = []
    rr = []
    for r in raios:                                   # adição sequencial (esferas duras, periódica em xy)
        for _ in range(60):
            p = np.array([rng.uniform(0, Lxy), rng.uniform(0, Lxy), rng.uniform(zmin, 2 * raio_medio * 3)])
            ok = True
            for q, s in zip(pos, rr):
                d = p - q
                d[:2] -= Lxy * np.round(d[:2] / Lxy)
                if np.dot(d, d) < (r + s + folga) ** 2:
                    ok = False
                    break
            if ok:
                pos.append(p)
                rr.append(r)
                break
    pos, rr = np.array(pos).reshape(-1, 3), np.array(rr)
    # polimento em z = 0 remove tudo acima; depois o ataque rebaixa a superfície para −e
    z_sup = -ataque_nm
    objetos, cortadas, expostas, soltas, enterradas = [], 0, 0, 0, []
    for p, r in zip(pos, rr):
        topo, base = p[2] + r, p[2] - r
        if base >= 0:                                  # estava acima do plano polido: removida
            continue
        if topo > 0:                                   # cortada pelo polimento
            if ataque_nm > 0 and (0 - z_sup) > 0:
                pass
            altura_exposta = min(topo, 0) - z_sup
            if altura_exposta > (1 - frac_ancoragem) * 2 * r:
                soltas += 1
                continue
            objetos.append(EsferaCortadaP(p, r, metal, 0.0, rotulo="cortada"))
            cortadas += 1
            expostas += 1
            continue
        if topo > z_sup:                               # exposta pelo ataque
            if topo - z_sup > (1 - frac_ancoragem) * 2 * r:
                soltas += 1
                continue
            objetos.append(EsferaP(p, r, metal, rotulo="exposta"))
            expostas += 1
        else:
            objetos.append(EsferaP(p, r, metal, rotulo="enterrada"))
            enterradas.append(z_sup - topo)
    cel = Celula((Lxy, Lxy, profundidade + 100), (True, True), meio_superior, objetos,
                 [Camada(vidro, -1e9, z_sup, "vidro")],
                 f"{vidro} com {metal} nucleada (r_g={raio_medio} nm, σ_g={sigma_g}, f={fracao_vol:.1e}), "
                 f"ataque {ataque_nm} nm", semente)
    area_um2 = (Lxy * 1e-3) ** 2
    est = {"n_particulas": len(objetos), "densidade_nv_um3": nv * 1e9, "expostas": expostas, "cortadas": cortadas,
           "soltas_no_ataque": soltas, "expostas_por_um2": expostas / area_um2,
           "esperado_cortadas_por_um2": nv * 2 * np.mean(rr) * 1e6 if len(rr) else 0.0,
           "profundidades_enterradas_nm": np.array(enterradas), "superficie_z": z_sup}
    return cel, est


# ------------------------------------------------------------ rota C: coloide ancorado (RSA 2D)
def coloide_ancorado(L=1000.0, raio_medio=30.0, sigma_g=1.1, cobertura_alvo=0.2, metal="Au",
                     substrato="TGZ", meio="ar", espessura_silano=1.0, semente=2, max_tentativas=200000):
    """Adsorção sequencial aleatória (RSA) de esferas num plano (Feder 1980; jamming 0,547).

    As partículas não se sobrepõem nem se movem depois de ancoradas (silano). Devolve a
    distribuição de gaps superfície-a-superfície do vizinho mais próximo — que define os
    hot spots (dímeros com gap pequeno) do substrato."""
    rng = np.random.default_rng(semente)
    pos, rr, area = [], [], 0.0
    alvo = cobertura_alvo * L * L
    tent = 0
    while area < alvo and tent < max_tentativas:
        tent += 1
        r = float(_lognormal(rng, 1, raio_medio, sigma_g)[0])
        p = rng.uniform(0, L, 2)
        ok = True
        for q, s in zip(pos, rr):
            d = p - q
            d -= L * np.round(d / L)
            if d @ d < (r + s) ** 2:
                ok = False
                break
        if ok:
            pos.append(p)
            rr.append(r)
            area += np.pi * r * r
    pos, rr = np.array(pos), np.array(rr)
    z0 = espessura_silano
    objs = [EsferaP((p[0], p[1], z0 + r), r, metal) for p, r in zip(pos, rr)]
    gaps = []
    for i in range(len(pos)):
        d = pos - pos[i]
        d -= L * np.round(d / L)
        dist = np.sqrt(np.sum(d * d, 1)) - rr - rr[i]
        dist[i] = np.inf
        gaps.append(dist.min())
    cel = Celula((L, L, 4 * raio_medio), (True, True), meio, objs,
                 [Camada(substrato, -1e9, 0.0, "substrato"), Camada("monocamada", 0.0, z0, "silano")],
                 f"Coloide de {metal} (r_g={raio_medio} nm) por RSA, cobertura {area / L / L:.3f}", semente)
    return cel, {"cobertura": area / L / L, "n": len(objs), "gaps_nm": np.array(gaps),
                 "densidade_por_um2": len(objs) / (L * 1e-3) ** 2, "tentativas": tent}


# ------------------------------------------------------------ redes (litografia)
def rede(periodo=150.0, raio=40.0, altura=None, tipo="quadrada", metal="Ag", substrato="BK7", meio="ar"):
    """Célula de uma rede periódica de partículas (esferas ou discos) — redes de Badan 2022."""
    if tipo == "quadrada":
        L = (periodo, periodo)
        centros = [(periodo / 2, periodo / 2)]
    else:
        L = (periodo, periodo * np.sqrt(3))
        centros = [(periodo / 2, L[1] / 4), (0.0, 3 * L[1] / 4), (periodo, 3 * L[1] / 4)]
    objs = [EsferaP((x, y, raio), raio, metal) for x, y in centros]
    return Celula((L[0], L[1], 4 * raio), (True, True), meio, objs, [Camada(substrato, -1e9, 0.0, "substrato")],
                  f"Rede {tipo} período {periodo} nm, {metal} r={raio} nm"), {"periodo": periodo}


# ------------------------------------------------------------ sol-gel poroso
def solgel_poroso(L=300.0, espessura=150.0, porosidade=0.3, raio_poro=4.0, sigma_g=1.3, np_metal=True,
                  raio_np=10.0, fracao_np=0.01, matriz="SiO2", metal="Ag", substrato="BK7", semente=3):
    """Filme sol-gel com poros esféricos aleatórios e nanopartículas metálicas na matriz.

    Os poros são representados estatisticamente (meio efetivo de Bruggeman no filme, ver
    materiais.sol_gel) — o número de poros de ~4 nm numa célula de 300 nm é alto demais para
    objetos explícitos; as nanopartículas metálicas são explícitas. A acessibilidade do
    analito a cada partícula é a probabilidade de a partícula tocar a rede de poros conectada
    (percolação em p > ~0,3 para poros esféricos sobrepostos)."""
    rng = np.random.default_rng(semente)
    objs = []
    if np_metal:
        nv = densidade_numerica(fracao_np, raio_np, 1.2)
        N = rng.poisson(nv * L * L * espessura)
        for r in _lognormal(rng, N, raio_np, 1.2):
            z = rng.uniform(r, espessura - r) if espessura > 2 * r else espessura / 2
            objs.append(EsferaP((rng.uniform(0, L), rng.uniform(0, L), z), r, metal))
    chave_filme = f"solgel:{matriz}:{porosidade}"
    from ..fisica import materiais as M
    if chave_filme not in M._REG:
        M.registrar(chave_filme, lambda: M.sol_gel(matriz, porosidade, "ar"))
    p_perc = 0.29                     # limiar de percolação contínua para esferas sobrepostas (≈0,29)
    acesso = float(np.clip((porosidade - p_perc * 0.6) / (1 - p_perc * 0.6), 0, 1)) if porosidade > 0 else 0.0
    cel = Celula((L, L, espessura + 100), (True, True), "ar", objs,
                 [Camada(substrato, -1e9, 0.0, "substrato"), Camada(chave_filme, 0.0, espessura, "sol-gel")],
                 f"Sol-gel de {matriz} (porosidade {porosidade:.0%}, poros {raio_poro} nm) com {metal}", semente)
    return cel, {"n_np": len(objs), "fracao_acessivel_estimada": acesso, "chave_filme": chave_filme}


# ------------------------------------------------------------ polímero
def polimero_com_np(L=300.0, espessura=200.0, polimero="PMMA", metal="Ag", raio=15.0, sigma_g=1.25,
                    fracao_vol=5e-3, perfil="uniforme", segregacao_nm=20.0, substrato="BK7", semente=4):
    """Filme polimérico com NPs: perfil 'uniforme' ou 'superficie' (segregadas com decaimento
    exponencial de comprimento segregacao_nm a partir da superfície livre)."""
    rng = np.random.default_rng(semente)
    nv = densidade_numerica(fracao_vol, raio, sigma_g)
    N = rng.poisson(nv * L * L * espessura)
    objs = []
    for r in _lognormal(rng, N, raio, sigma_g):
        if perfil == "superficie":
            prof = min(rng.exponential(segregacao_nm) + r, espessura - r)
        else:
            prof = rng.uniform(r, max(espessura - r, r + 1e-3))
        objs.append(EsferaP((rng.uniform(0, L), rng.uniform(0, L), espessura - prof), r, metal))
    cel = Celula((L, L, espessura + 100), (True, True), "ar", objs,
                 [Camada(substrato, -1e9, 0.0, "substrato"), Camada(polimero, 0.0, espessura, "polímero")],
                 f"{polimero} {espessura} nm com {metal} ({perfil})", semente)
    prof = np.array([espessura - o.centro[2] - o.raio for o in objs])
    return cel, {"n": len(objs), "profundidades_nm": prof}


# ------------------------------------------------------------ nanotags
def nanotag(raio_nucleo=30.0, metal="Au", repórter_nm=1.0, casca_nm=10.0, casca="silica-casca", meio="citoplasma"):
    o = EsferaP((0, 0, 0), raio_nucleo, metal, [(repórter_nm, "monocamada"), (casca_nm, casca)], "nanotag")
    R = o.raio_externo
    return Celula((3 * R, 3 * R, 3 * R), (False, False), meio, [o], [], f"Nanotag {metal} {2*raio_nucleo:.0f} nm "
                  f"+ repórter {repórter_nm} nm + {casca} {casca_nm} nm"), {"raio_externo": R}


def agregado_tags(n=2, raio_nucleo=30.0, casca_nm=10.0, metal="Au", meio="citoplasma"):
    """Cadeia de n tags encostados pela casca (gap metal–metal = 2·(repórter + casca))."""
    R = raio_nucleo + 1.0 + casca_nm
    objs = [EsferaP((0, 0, i * 2 * R), raio_nucleo, metal, [(1.0, "monocamada"), (casca_nm, "silica-casca")])
            for i in range(n)]
    return Celula((3 * R, 3 * R, 2 * R * n + R), (False, False), meio, objs, [],
                  f"Agregado de {n} nanotags"), {"gap_metal_nm": 2 * (1.0 + casca_nm)}


def dimero(raio=30.0, gap=2.0, metal="Au", meio="agua"):
    objs = [EsferaP((0, 0, -(raio + gap / 2)), raio, metal), EsferaP((0, 0, raio + gap / 2), raio, metal)]
    return Celula((4 * raio, 4 * raio, 6 * raio), (False, False), meio, objs, [], f"Dímero {metal} r={raio} gap={gap}"), {}


def estrela(raio_nucleo=20.0, n_pontas=12, comprimento=15.0, raio_base=6.0, raio_ponta=1.5, metal="Au", meio="agua"):
    o = EstrelaP((0, 0, 0), raio_nucleo, n_pontas, comprimento, raio_base, metal, raio_ponta)
    L = 2 * (raio_nucleo + comprimento) + 20
    return Celula((L, L, L), (False, False), meio, [o], [], f"Nanoestrela {n_pontas} pontas"), {}


# ------------------------------------------------------------ estatística das realizações
def gaps_vizinhos(centros, raios, L=None):
    c = np.asarray(centros, float)
    r = np.asarray(raios, float)
    out = np.full(len(c), np.inf)
    for i in range(len(c)):
        d = c - c[i]
        if L is not None:
            d[:, :2] -= np.asarray(L)[:2] * np.round(d[:, :2] / np.asarray(L)[:2])
        g = np.sqrt(np.sum(d * d, 1)) - r - r[i]
        g[i] = np.inf
        out[i] = g.min()
    return out
