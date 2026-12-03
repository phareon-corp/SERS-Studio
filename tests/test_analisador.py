"""Critérios de aceitação do Analisador Raman (pacote 1) contra o gabarito do relatório
(<dados>/medidas: raman_numbers.json, raman_resumo_por_grupo.csv, raman_deconvolucao_vidro.csv,
raman_rodamina.csv) e o lote <dados>/fwraman. Esses dados NÃO vão no repositório: quem os tem
anexa em ~/Documentos/Phareon/Pesquisa-SERS/dados (ou SERS_STUDIO_DADOS); sem eles, os testes
que dependem do lote são pulados."""
import csv
import filecmp
import json
import os
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

from sers_studio.analise import ajuste as AJ
from sers_studio.analise import analisador as AN
from sers_studio.analise import deteccao as DT
from sers_studio.analise import estatistica as ES
from sers_studio.analise import etapas as ET
from sers_studio.analise import importacao as IM
from sers_studio.analise import projeto as PJ
from sers_studio.analise import qc as QC
from sers_studio.analise import receitas as RC
from sers_studio.analise import relatorio as RL
from sers_studio.calibracao import medidas as MD
from sers_studio.espectros.processamento import metadados_nome
from sers_studio.nucleo.parametros import Parametro, Procedencia

LOTE = next((c for c in MD.locais_padrao() if c.is_dir()), None)
GAB = MD.pasta_gabarito()
NUM = json.loads((GAB / "raman_numbers.json").read_text()) if GAB else None
ZIP_COMPLETO = next((c for c in MD.locais_padrao() if c.suffix == ".zip"), None)
precisa_lote = unittest.skipUnless(LOTE, "lote fwraman não anexado (ver docstring)")
precisa_gabarito = unittest.skipUnless(LOTE and GAB, "lote fwraman ou gabarito do relatório não anexados")

_CACHE = {}


def resultado(receita="vidro_TGZ_R6G"):
    if receita not in _CACHE:
        lote = IM.ler_lote(LOTE)
        _CACHE[receita] = AN.Analise(RC.carregar(receita), lote).rodar()
    return _CACHE[receita]


class TestQC(unittest.TestCase):
    @precisa_lote
    def test_numeros_do_lote(self):
        L = resultado().qc_lote
        self.assertAlmostEqual(L["offset_mediana"], 766.2, delta=0.5)
        self.assertAlmostEqual(L["ruido_escuro_mediana"], 0.41, delta=0.05)
        self.assertAlmostEqual(L["laser_c_mediana"], 1.33, delta=0.2)
        self.assertAlmostEqual(L["laser_c_dp"], 0.33, delta=0.1)
        self.assertAlmostEqual(L["laser_fwhm_mediana"], 13.2, delta=0.5)
        self.assertAlmostEqual(L["x_min"], -140.8, delta=0.05)
        self.assertAlmostEqual(L["x_max"], 3789.4, delta=0.05)
        self.assertEqual(L["n_pontos"], 1024)
        self.assertTrue(L["eixo_comum"])

    @precisa_lote
    def test_discrepantes_por_luminescencia(self):
        self.assertEqual(sorted(resultado().discrepantes), ["TGZ-00AG-12h_1", "TGZ-50AG-12h_3"])

    def test_saturado_e_raio_cosmico_sinteticos(self):
        x = np.linspace(-140, 3790, 1024)
        rng = np.random.default_rng(3)
        y = 766 + 500 * np.exp(-0.5 * (x / 5.6) ** 2) + 300 * np.exp(-0.5 * ((x - 750) / 30) ** 2) + rng.normal(0, 1, x.size)
        y[600] += 400                                     # raio cósmico de 1 pixel
        q = QC.qc_espectro("raio", x, y)
        self.assertEqual(q.raios, 1)
        self.assertFalse(q.saturado)
        ys = y.copy()
        ys[300:306] = ys.max() + 50                       # platô no máximo = saturação
        q = QC.qc_espectro("sat", x, ys)
        self.assertTrue(q.saturado)
        self.assertEqual(q.estado, "falha")
        q = QC.qc_espectro("sat2", x, y, {"saturacao": 1000.0})
        self.assertTrue(q.saturado)


@precisa_gabarito
class TestDescritores(unittest.TestCase):
    def test_resumo_por_grupo(self):
        res = resultado()
        gab = list(csv.DictReader(open(GAB / "raman_resumo_por_grupo.csv")))
        grupos = {(g["ag"], g["tratamento"]): g for g in res.grupos}
        self.assertEqual(len(grupos), len(gab))
        for g in gab:
            m = grupos[(int(g["ag"]), g["ht"] == "True")]
            self.assertEqual(m["n"], int(g["n"]))
            self.assertAlmostEqual(m["H750"] / float(g["H750"]), 1, delta=0.01)
            for k in ("r440_750", "r750_665"):
                self.assertAlmostEqual(m[k], float(g[k]), delta=0.005, msg=k)
            for k in ("cent_low", "cent_high"):
                self.assertAlmostEqual(m[k], float(g[k]), delta=0.3, msg=k)
            self.assertAlmostEqual(m["lum_rel"] / float(g["lum_rel"]), 1, delta=0.05)


class TestEstatistica(unittest.TestCase):
    @precisa_gabarito
    def test_welch_bonferroni(self):
        res = resultado()
        self.assertEqual(res.testes_info["m"], 60)
        self.assertAlmostEqual(res.testes_info["alfa_por_teste"], 0.05 / 60)
        sig = [t for t in res.testes if t["significativo"]]
        self.assertEqual(len(sig), 2)
        d = {(t["descritor"], t["contraste"]): t["p_welch"] for t in sig}
        self.assertAlmostEqual(d[("H750", "12h − 0h | Ag50")] / 5.2e-4, 1, delta=0.10)
        self.assertAlmostEqual(d[("cent_low", "Ag50 − Ag00 | 0h")] / 4.9e-4, 1, delta=0.10)
        todos = {(t["descritor"], t["contraste"]): t["p_welch"] for t in res.testes}
        for t in NUM["testes_sig"]:
            self.assertAlmostEqual(todos[(t["metric"], t["contraste"])] / t["p_welch"], 1, delta=0.10)

    def test_correcoes(self):
        p = [0.01, 0.04, 0.03, 0.005]
        np.testing.assert_allclose(ES.corrigir(p, "bonferroni")[0], [0.04, 0.16, 0.12, 0.02])
        np.testing.assert_allclose(ES.corrigir(p, "holm")[0], [0.03, 0.06, 0.06, 0.02])
        np.testing.assert_allclose(ES.corrigir(p, "bh")[0], [0.02, 0.04, 0.04, 0.02])

    def test_poder_e_hedges(self):
        self.assertAlmostEqual(ES.poder_t(1.0, 17, 0.05), 0.8, delta=0.02)    # n ≈ 17 por grupo para d = 1
        self.assertEqual(ES.n_para_poder(1.0, 0.05), 17)
        g, ic = ES.hedges_g([0, 1, 2], [2, 3, 4])
        self.assertGreater(g, 1)
        self.assertLess(ic[0], g)

    @precisa_lote
    def test_aviso_n_menor_3(self):
        self.assertTrue(any("n < 3" in a for a in resultado().alertas))


@precisa_gabarito
class TestR6G(unittest.TestCase):
    def test_filtro_casado_e_razao(self):
        D = resultado().deteccao["R6G"]
        self.assertAlmostEqual(D["TGZ-10AG-12h-Rod_1"]["amplitude"] / 393.5, 1, delta=0.03)
        self.assertAlmostEqual(D["TGZ-10AG-12h-Rod_2"]["amplitude"] / 381.2, 1, delta=0.03)
        self.assertAlmostEqual(D["TGZ-10AG-12h-Rod_1"]["fluorescencia"], 4892, delta=50)
        self.assertAlmostEqual(D["TGZ-10AG-12h-Rod_1"]["razao_pct"], 8.04, delta=0.7)
        self.assertAlmostEqual(D["TGZ-10AG-12h-Rod_2"]["razao_pct"], 5.30, delta=0.5)
        self.assertEqual(D["TGZ-10AG-12h-Rod_1"]["n_nulo"], 104)

    def test_ganhos(self):
        g = resultado().ganhos["R6G"]
        self.assertAlmostEqual(g["ganho_amplitude"] / 54.46, 1, delta=0.03)
        self.assertAlmostEqual(g["ganho_razao"] / 9.93, 1, delta=0.03)
        self.assertAlmostEqual(g["ganho_razao_fluor_ok"], 4.2, delta=0.3)

    def test_ajuste_bandas_r6g(self):
        r = resultado().ajustes["r6g_bandas"]["TGZ-10AG-12h-Rod_1"]
        self.assertAlmostEqual(r.valores["w"], 33.7, delta=0.1)
        pos = [d["centro"] for d in r.bandas()]
        ref = list(NUM["serrs"]["pos_10AG12h_Rod1"].values())
        np.testing.assert_allclose(pos, ref, atol=0.1)

    def test_deconvolucao_vidro(self):
        aj = resultado().ajustes["vidro_deconv"]
        gab = list(csv.DictReader(open(GAB / "raman_deconvolucao_vidro.csv")))
        self.assertEqual(len([r for r in aj.values() if not isinstance(r, Exception)]), len(gab))
        for g in gab:
            b = aj[g["name"]].bandas()
            for d, k in zip(b, ("350", "445", "495", "665", "745", "800")):
                self.assertAlmostEqual(d["centro"], float(g["c" + k]), delta=0.5, msg=f"{g['name']} {k}")
                self.assertAlmostEqual(d["area"] / float(g["A" + k]), 1, delta=0.02, msg=f"{g['name']} {k}")


@precisa_lote
class TestCarbono(unittest.TestCase):
    def test_d_g(self):
        res = resultado("carbono_amorfo")
        r = res.ajustes["carbono_DG"]["TGZ-00AG-12h-Rod_1"]
        D, G = r.bandas()
        self.assertAlmostEqual(D["centro"], 1373.9, delta=2.2)
        self.assertAlmostEqual(G["centro"], 1584.0, delta=0.9)
        self.assertAlmostEqual(D["fwhm"] / 304, 1, delta=0.05)
        self.assertAlmostEqual(G["fwhm"] / 101, 1, delta=0.05)
        self.assertAlmostEqual(D["altura"] / G["altura"], 1.0, delta=0.1)
        self.assertAlmostEqual(D["area"] / G["area"] / 3.0, 1, delta=0.1)
        self.assertAlmostEqual(D["centro_erro"], 2.21, delta=0.1)


@precisa_lote
class TestProjeto(unittest.TestCase):
    def test_reanalise_identica_e_diff(self):
        res = resultado()
        with tempfile.TemporaryDirectory() as d:
            p1 = Path(d) / "a.sersproj"
            PJ.salvar(p1, res.receita, res.ficha, res)
            pj = PJ.abrir(p1)
            self.assertEqual(pj.conferir_arquivos(), [])
            r2 = pj.reanalisar()
            p2 = Path(d) / "b.sersproj"
            PJ.salvar(p2, pj.receita, pj.ficha, r2)
            csvs = sorted(f.name for f in p1.glob("*.csv"))
            self.assertGreaterEqual(len(csvs), 5)
            for f in csvs:
                self.assertTrue(filecmp.cmp(p1 / f, p2 / f, shallow=False), f)
            for k in ("descritores_por_espectro.csv", "resumo_por_grupo.csv", "ajustes.csv", "testes.csv", "qc.csv"):
                self.assertIn(k, csvs)
            pj.receita["ramos"]["r6g"][2]["lam"] = 1e4
            self.assertEqual(pj.diff(), [("ramos.r6g[2].lam", 3000.0, 10000.0)])
            # .zip
            pz = Path(d) / "c.sersproj.zip"
            PJ.salvar(pz, res.receita, res.ficha, res)
            self.assertEqual(PJ.ler_csv_projeto(pz, "testes.csv"), (p1 / "testes.csv").read_bytes())
            self.assertEqual(PJ.abrir(pz).receita, res.receita)

    def test_relatorio_e_parametros_vidro(self):
        with tempfile.TemporaryDirectory() as d:
            out = RL.exportar_tudo(resultado(), d)
            self.assertTrue(Path(out["pdf"]).stat().st_size > 50_000)
            self.assertIn("Método", Path(out["html"]).read_text())
            pv = list(csv.DictReader(open(Path(d) / "parametros_vidro.csv")))
            self.assertEqual(len(pv), 25)          # 41 − 14 com corante − 2 discrepantes
            soma = sum(float(pv[0][f"area_rel_{k}"]) for k in ("350", "445", "495", "665", "745", "800"))
            self.assertAlmostEqual(soma, 1.0, places=6)


class TestImportacao(unittest.TestCase):
    @precisa_lote
    def test_molde_fwraman_reproduz_metadados_nome(self):
        m = IM.Molde(IM.MOLDE_FWRAMAN)
        nomes = [p.stem for p in LOTE.glob("*.txt")] + ["TGZ-10AG-12h-Rod-1e-6M_3", "TGZ-00AG-Rod-1E-5M_2"]
        for n in nomes:
            self.assertEqual(m.interpretar(n), metadados_nome(n), n)

    def test_molde_generico_e_erros(self):
        m = IM.Molde("{amostra}[-{conc:conc}M]_{rep:int}")
        self.assertEqual(m.interpretar("AuNP-10uM_2"), {"nome": "AuNP-10uM_2", "amostra": "AuNP", "conc": 1e-5, "rep": 2})
        self.assertEqual(m.interpretar("AuNP_2")["conc"], None)
        self.assertIsNone(m.interpretar("sem_padrao_x"))
        t = m.tabela(["A_1", "??"])
        self.assertEqual([r["ok"] for r in t], [True, False])
        for ruim in ("{a:xyz}", "{a}[", "{a}]", "{a:flag}", "{a}{a}"):
            with self.assertRaises(ValueError):
                IM.Molde(ruim)

    def test_csv_virgula_decimal_e_cabecalho(self):
        txt = "# espectrômetro X\nShift;Intensidade\n100,5;10,25\n101,5;11,5\n102,5;12,0\n"
        e = IM.ler_texto(txt, "a")[0]
        np.testing.assert_allclose(e.x, [100.5, 101.5, 102.5])
        np.testing.assert_allclose(e.y, [10.25, 11.5, 12.0])
        self.assertEqual(e.cabecalho["decimal"], "vírgula")
        e = IM.ler_texto("x,y\n3,1.5\n1,0.5\n2,1.0\n", "b")[0]
        np.testing.assert_allclose(e.x, [1, 2, 3])          # eixo decrescente/fora de ordem é ordenado
        e = IM.ler_texto("1 2\n3 4\n", "c")[0]
        np.testing.assert_allclose(e.y, [2, 4])

    def test_multicoluna(self):
        es = IM.ler_texto("eixo\tA\tB\n1\t10\t20\n2\t11\t21\n", "m")
        self.assertEqual([e.nome for e in es], ["A", "B"])
        np.testing.assert_allclose(es[1].y, [20, 21])

    def test_jcamp_affn_asdf_xypoints(self):
        base = "##TITLE=t\n##JCAMP-DX=4.24\n##XUNITS=1/CM\n##FIRSTX=100\n##LASTX=107\n##NPOINTS=8\n##YFACTOR=0.5\n"
        affn = base + "##XYDATA=(X++(Y..Y))\n100 10 11 12 12\n104 12 11 10 9\n##END=\n"
        e = IM.ler_jcamp(affn, "a")[0]
        np.testing.assert_allclose(e.y, 0.5 * np.array([10, 11, 12, 12, 12, 11, 10, 9]))
        np.testing.assert_allclose(e.x, np.arange(100, 108))
        # DIF + DUP + verificação de Y (1º valor da linha repete o último da anterior)
        asdf = base + "##XYDATA=(X++(Y..Y))\n100A0JJ%\n103A2%jjU\n##END=\n"
        e = IM.ler_jcamp(asdf, "b")[0]
        np.testing.assert_allclose(e.y, 0.5 * np.array([10, 11, 12, 12, 12, 11, 10, 9]))
        pts = "##TITLE=p\n##XYPOINTS=(XY..XY)\n200, 1.0; 100, 3.0\n150, 2.0\n##END=\n"
        e = IM.ler_jcamp(pts, "c")[0]
        np.testing.assert_allclose(e.x, [100, 150, 200])
        np.testing.assert_allclose(e.y, [3, 2, 1])

    def test_spe_sintetico(self):
        import struct
        h = bytearray(4100)
        struct.pack_into("<H", h, 42, 5)            # xdim
        struct.pack_into("<h", h, 108, 3)           # uint16
        struct.pack_into("<H", h, 656, 1)           # ydim
        struct.pack_into("<i", h, 1446, 1)          # quadros
        struct.pack_into("<f", h, 1992, 2.5)        # versão
        h[3101] = 1                                 # ordem do polinômio
        struct.pack_into("<6d", h, 3263, 100.0, 2.0, 0, 0, 0, 0)
        dados = bytes(h) + np.array([10, 20, 30, 40, 50], "<u2").tobytes()
        e = IM.ler_bytes(dados, "a.spe")[0]
        np.testing.assert_allclose(e.x, [102, 104, 106, 108, 110])
        np.testing.assert_allclose(e.y, [10, 20, 30, 40, 50])

    def test_wdf_sem_biblioteca_da_mensagem_amigavel(self):
        try:
            import renishawWiRE  # noqa: F401
            self.skipTest("renishawWiRE instalado")
        except ImportError:
            with self.assertRaises(IM.ErroImportacao) as c:
                IM.ler_wdf("x.wdf", "x")
            self.assertIn("pip install renishawWiRE", str(c.exception))

    @precisa_lote
    def test_pasta_zip_lista(self):
        a = IM.ler_lote(LOTE)
        self.assertEqual(len(a.espectros), 41)
        self.assertEqual(a.erros, [])
        b = IM.ler_lote(sorted(LOTE.glob("*.txt"))[:3])
        self.assertEqual(len(b.espectros), 3)
        self.assertEqual(len(a.espectros[0].sha256), 64)

    @unittest.skipUnless(LOTE and ZIP_COMPLETO, "fwraman.zip completo não anexado")
    def test_zip_completo_igual_a_pasta(self):
        z = IM.ler_lote(ZIP_COMPLETO)
        p = IM.ler_lote(LOTE)
        self.assertEqual(z.nomes, p.nomes)
        self.assertEqual([e.sha256 for e in z.espectros], [e.sha256 for e in p.espectros])

    def test_ficha_lote(self):
        f = IM.FichaLote.padrao({"laser_nm": {"valor": 532.0, "procedencia": "estimado", "nota": "inferido"}})
        self.assertEqual(f.campo("laser_nm").procedencia, Procedencia.ESTIMADO)
        self.assertTrue(any("estimado" in r for r in f.ressalvas()))
        f.atualizar({"potencia_mW": 2.0})
        self.assertEqual(f.campo("potencia_mW").procedencia, Procedencia.MEDIDO)


class TestEtapas(unittest.TestCase):
    def test_metodos_de_linha_de_base(self):
        x = np.linspace(150, 2000, 900)
        fundo = 200 + 0.05 * x + 50 * np.exp(-((x - 1200) / 600) ** 2)
        banda = 100 * np.exp(-0.5 * ((x - 1000) / 8) ** 2)
        y = fundo + banda
        for m in ET.METODOS_BASE:
            e = ET.LinhaBase(metodo=m, lam=1e6, p=0.01, ancoras="150-800; 1300-2000", meia_janela=80.0, ordem=3)
            xx, yy = e.aplicar(x, y)
            if m in ("als", "arpls", "snip", "polinomio"):
                self.assertAlmostEqual(float(np.interp(1000, xx, yy)), 100, delta=12, msg=m)
            self.assertIn("fracao_pct", e.diagnostico)
            self.assertTrue(e.explicar()["equacao"])

    @precisa_lote
    def test_serializacao_e_alerta(self):
        p = ET.Pipeline.de_lista(RC.carregar("vidro_TGZ_R6G")["ramos"]["r6g"])
        self.assertEqual(ET.Pipeline.de_lista(p.para_lista()).para_lista(), p.para_lista())
        e = IM.ler_arquivo(LOTE / "TGZ-10AG-12h-Rod_1.txt")[0]
        x, y, ctx = p.aplicar(e.x, e.y)
        alerta = [d for _, d in ctx["diagnosticos"] if "alerta" in d][0]
        self.assertTrue(alerta["alerta"])               # fluorescência ≫ sinal Raman: avisa
        with self.assertRaises(KeyError):
            ET.Etapa.de_dict({"tipo": "offset", "inexistente": 1})
        p.etapas[1].ativa = False
        self.assertNotIn("despike", p.resumo())

    def test_normalizacao_e_interpolacao(self):
        x = np.linspace(100, 1000, 500)
        y = 2 + np.exp(-0.5 * ((x - 750) / 20) ** 2)
        _, yn = ET.Normalizacao(modo="banda", banda=750.0).aplicar(x, y)
        self.assertAlmostEqual(float(np.interp(750, x, yn)), 1.0, places=3)
        xi, yi = ET.Interpolacao(x_min=200.0, x_max=800.0, passo=2.0).aplicar(x, y)
        self.assertEqual(len(xi), 301)


class TestFicha(unittest.TestCase):
    def test_parametro(self):
        p = Parametro("lam", "λ", 1e5, significado="rigidez", efeito="mais rígido", procedencia="literatura",
                      fonte="Eilers 2005", incerteza="10%")
        t = p.ajuda()
        for s in ("rigidez", "mais rígido", "literatura", "Eilers 2005", "10%"):
            self.assertIn(s, t)
        self.assertEqual(Parametro.de_dict(p.para_dict()).procedencia, Procedencia.LITERATURA)
        with self.assertRaises(ValueError):
            Procedencia.de("inventado")


class TestSerieDiluida(unittest.TestCase):
    def test_lod_inclinacao_ef(self):
        linhas = []
        for g, k in (("00AG-12h", 0.01), ("10AG-12h", 1.0)):
            for c in (1e-8, 1e-7, 1e-6, 1e-5):
                for r in range(3):
                    a = k * 100 * (c / 1e-5)
                    linhas.append({"grupo": g, "conc_M": c, "amplitude": a, "p": 0.01 if a > 0.5 else 0.5,
                                   "fluorescencia": 500.0, "razao_pct": a / 5, "em_pico_nm": 560.0})
        S = DT.resumo_serie(linhas)
        self.assertEqual(S["lod"]["10AG-12h"], 1e-7)
        self.assertAlmostEqual(S["inclinacao"]["10AG-12h"], 1.0, places=6)
        ef = [e for e in S["ef"] if e["conc_M"] == 1e-6][0]
        self.assertAlmostEqual(ef["EF_analitico"], 100.0, places=6)
        self.assertTrue(ef["referencia_ok"])
        self.assertEqual(DT.interpretar_serie("TGZ-00AG-Rod-10uM_1")["conc_M"], 1e-5)


@precisa_lote
class TestDesempenho(unittest.TestCase):
    def test_lote_em_menos_de_10_s(self):
        t = time.perf_counter()
        AN.Analise(RC.carregar("vidro_TGZ_R6G"), IM.ler_lote(LOTE)).rodar()
        self.assertLess(time.perf_counter() - t, 10.0)


class TestReceitas(unittest.TestCase):
    @precisa_lote
    def test_todas_carregam_e_rodam(self):
        lote = IM.ler_lote(sorted(LOTE.glob("*.txt"))[:4])
        for n in RC.listar():
            r = RC.carregar(n)
            RC.validar(RC.de_texto(RC.para_texto(r)))
            AN.Analise(r, lote).rodar()

    def test_receita_invalida(self):
        r = RC.carregar("vidro_TGZ_R6G")
        r["descritores"].append({"nome": "x", "tipo": "altura", "ramo": "nao_existe", "posicao": 1})
        with self.assertRaises(RC.ErroReceita):
            RC.validar(r)


if __name__ == "__main__":
    unittest.main()
