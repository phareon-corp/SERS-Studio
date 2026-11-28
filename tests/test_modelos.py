"""Testes dos modelos de dispositivo, calibração, estatística, geometria, espectros e interface."""
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from sers_studio.calibracao import inferencia as INF
from sers_studio.calibracao import medidas as MD
from sers_studio.dispositivos import nanotag, vidro
from sers_studio.espectros import biblioteca as bib
from sers_studio.espectros import instrumento as I
from sers_studio.espectros import sintese as S
from sers_studio.estatistica import analises as A
from sers_studio.estatistica import incerteza as U
from sers_studio.geometria import geradores as G
from sers_studio.geometria.celula import Celula


class TestGeometria(unittest.TestCase):
    def test_rsa_sem_sobreposicao(self):
        cel, est = G.coloide_ancorado(L=600, cobertura_alvo=0.3)
        self.assertTrue(np.all(est["gaps_nm"] >= -1e-9))
        self.assertAlmostEqual(est["cobertura"], 0.3, delta=0.02)

    def test_json_ida_e_volta(self):
        cel, _ = G.nanotag()
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "c.json"
            cel.salvar_json(p)
            c2 = Celula.ler_json(p)
            self.assertEqual(len(c2.objetos), 1)
            self.assertEqual(c2.objetos[0].cascas, cel.objetos[0].cascas)
            self.assertGreater(cel.exportar_stl(Path(d) / "c.stl"), 100)
            self.assertGreater(cel.exportar_ddscat(Path(d) / "s.dat", 2.0), 100)

    def test_estereologia(self):
        """Densidade de cortadas por área ≈ n_v·⟨2r⟩ (média de várias realizações)."""
        reais, esper = [], None
        for s in range(6):
            _, e = G.vidro_nucleado(Lxy=500, fracao_vol=3e-3, semente=s, sigma_g=1.05)
            reais.append(e["cortadas"] / 0.25)
            esper = e["esperado_cortadas_por_um2"]
        self.assertAlmostEqual(np.mean(reais) / esper, 1, delta=0.5)


class TestDispositivos(unittest.TestCase):
    def test_vidro_monotono_em_f(self):
        a = vidro.vidro_nucleado(fracao_vol=1e-6, n_raios=3, n_prof=8).valores["EF do substrato (monocamada uniforme)"]
        b = vidro.vidro_nucleado(fracao_vol=1e-4, n_raios=3, n_prof=8).valores["EF do substrato (monocamada uniforme)"]
        self.assertGreater(b, a)
        self.assertGreater(a, 1.0)

    def test_estabilidade(self):
        r = vidro.estabilidade("Ag", 15, dias=[0, 1, 90])
        self.assertLess(r.valores["EF relativo em 90 d"], 0.5)
        p = vidro.estabilidade("Ag", 15, dias=[0, 90], protegida=True)
        self.assertAlmostEqual(p.valores["EF relativo em 90 d"], 1.0, places=6)

    def test_leitor(self):
        r = nanotag.leitor(("MGITC", "DTNB", "4-MPy"))
        self.assertLess(r.valores["κ na largura ótima"], 5)


class TestCalibracao(unittest.TestCase):
    def test_camadas(self):
        self.assertAlmostEqual(INF.camadas_de_gota(1e-3, 10, 5, 1.5), 460, delta=5)

    def test_ganho_sem_metal(self):
        P = INF.PerfisDistancia(np.array([0.5, 1, 10, 60]), np.array([100, 50, 2, 1.0]), np.array([0.1, 0.3, 1, 1.0]))
        G0 = INF.ganho_razao(P, 50, 0.0, 10.0)
        self.assertAlmostEqual(float(G0[0]), 1.0)

    @unittest.skipUnless(MD.locais_padrao(), "lote fwraman não encontrado nesta máquina")
    def test_reanalise_reproduz_relatorio(self):
        c = MD.Conjunto.abrir()
        t = c.analisar_rodamina("TGZ-10AG-12h-Rod_1")
        self.assertAlmostEqual(t["fluorescencia"], 4892, delta=50)
        self.assertAlmostEqual(t["razao_pct"], 8.04, delta=0.7)
        t = c.analisar_rodamina("TGZ-10AG-12h-Rod_2")
        self.assertAlmostEqual(t["razao_pct"], 5.30, delta=0.5)


class TestEstatistica(unittest.TestCase):
    def test_lerU(self):
        h = A.lei_potencia_truncada(n=300000)
        self.assertAlmostEqual(h["frac_moleculas_80pct"], 0.0064, delta=0.0006)

    def test_poisson_composto(self):
        np.testing.assert_allclose(A.cv_poisson_composto(100, [0.5, 1.0, 1.5]), [0.113, 0.165, 0.308], atol=0.002)

    def test_sobol_aditivo(self):
        f = lambda a, b: 3 * a + b
        s = U.sobol(f, {"a": U.Dist("uniforme", 0, 1), "b": U.Dist("uniforme", 0, 1)}, n=512)
        self.assertAlmostEqual(s["ST"]["a"], 0.9, delta=0.08)


class TestEspectros(unittest.TestCase):
    def test_srm(self):
        for l in (532, 785, 830, 1064):
            v = np.linspace(*I.SRM[l]["faixa"], 300)
            self.assertAlmostEqual(I.srm_certificado(l, v).max(), 1.0, delta=0.02)

    def test_sintese_formato(self):
        ins = I.Instrumento()
        eixo = I.eixo_espectrometro(532)
        r = S.sintetizar(ins, [S.componente_molecula(eixo, bib.molecula("R6G"), 1e3, 13)], S.Aquisicao(semente=0), eixo)
        self.assertEqual(len(r["x"]), 1024)
        self.assertAlmostEqual(np.median(r["y"][r["x"] < -15]), 766, delta=10)


class TestInterface(unittest.TestCase):
    def test_janela_monta(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from sers_studio.app import _app
        from sers_studio.ui.janela import Janela
        app = _app("escuro")
        j = Janela()
        for i in range(len(j.telas)):
            j.ir(i)
            app.processEvents()
        j.alternar_tema()
        self.assertEqual(len(j.telas), 11)
        from sers_studio.ui.tela_analisador import TelaAnalisador
        self.assertIsInstance(j.telas[7], TelaAnalisador)


if __name__ == "__main__":
    unittest.main()
