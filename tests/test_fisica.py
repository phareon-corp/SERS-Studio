"""Testes dos motores físicos — contra soluções analíticas e números do projeto.

Rodar:  python -m unittest discover -s tests -t .
"""
import unittest

import numpy as np

from sers_studio.fisica import dda, fdfd2d, fluorescencia, mie, multiesfera, tmm
from sers_studio.fisica import materiais as M


class TestMateriais(unittest.TestCase):
    def test_registro_completo(self):
        for k in M._REG:
            m = M.obter(k)
            v = complex(m.nk(600.0))
            self.assertTrue(np.isfinite(v.real) and v.real > 0, k)
            self.assertGreaterEqual(v.imag, 0, k)

    def test_valores_conhecidos(self):
        self.assertAlmostEqual(complex(M.obter("SiO2").nk(589.3)).real, 1.4585, places=3)
        self.assertAlmostEqual(complex(M.obter("BK7").nk(587.6)).real, 1.5168, places=3)

    def test_meio_efetivo_limites(self):
        e = M.eps_efetivo(4.0, 1.0, 0.0)
        self.assertAlmostEqual(complex(e).real, 1.0)
        e = M.eps_efetivo(4.0, 1.0, 1.0)
        self.assertAlmostEqual(complex(e).real, 4.0)

    def test_kreibig_alarga(self):
        a = M.obter("Ag").eps(450)
        b = M.com_tamanho("Ag", 3.0).eps(450)
        self.assertGreater(b.imag, a.imag)


class TestMie(unittest.TestCase):
    def test_rayleigh(self):
        e = mie.Esfera.simples(10, 1.5, 1.0)
        a = 4 * np.pi * 1000 * (1.5 ** 2 - 1) / (1.5 ** 2 + 2)
        self.assertAlmostEqual(np.real(mie.polarizabilidade_dipolar(e, 2000)) / a, 1, places=2)

    def test_picos_dossie(self):
        for d, ref in ((20, 523), (60, 535), (100, 570)):
            p, _ = mie.pico_lspr(mie.Esfera.simples(d / 2, "Au", "agua"), 450, 650, 1)
            self.assertLess(abs(p - ref), 3)

    def test_onda_plana(self):
        s = mie.resolver(mie.Esfera.simples(30, 1.333, 1.333), 500, nmax=30)
        P = np.random.default_rng(0).uniform(-50, 50, (6, 3))
        self.assertLess(np.max(abs(s.campo(P) - s.campo_incidente(P))), 1e-10)

    def test_onda_plana_longe(self):
        # a série do incidente truncada em n_max diverge para k·r > n_max; o campo externo
        # tem de usar a onda plana exata (microesferas, nanojato)
        s = mie.resolver(mie.Esfera.simples(1500, 1.333, 1.333), 785)
        P = np.array([[0.0, 0, 3000], [0, 0, 6000], [800, -500, 9000]])
        self.assertLess(np.max(abs(s.campo(P) - s.campo_incidente(P))), 1e-8)

    def test_nanojato_silica(self):
        s = mie.resolver(mie.Esfera.simples(1500, 1.45, 1.333), 785)
        z = np.linspace(1600, 6000, 2201)
        I = np.sum(abs(s.campo(np.c_[0 * z, 0 * z, z])) ** 2, axis=1)
        self.assertAlmostEqual(z[np.argmax(I)] / 1e3, 3.648, delta=0.01)
        self.assertAlmostEqual(I.max(), 11.9, delta=0.2)

    def test_continuidade_multicamada(self):
        e = mie.Esfera.nucleo_casca(20, "Au", 10, "silica-casca", "agua")
        s = mie.resolver(e, 600, extra_campo=10)
        u = np.array([np.sin(0.7), 0.1, np.cos(0.7)])
        u /= np.linalg.norm(u)
        for R in (20.0, 30.0):
            Ei = s.campo([(R - 1e-7) * u])[0]
            Eo = s.campo([(R + 1e-7) * u])[0]
            ti, to = Ei - u * (Ei @ u), Eo - u * (Eo @ u)
            self.assertLess(np.linalg.norm(ti - to), 1e-5)

    def test_camadas_iguais(self):
        e1 = mie.Esfera.simples(30, "Au", "agua")
        e2 = mie.Esfera([mie.Camada(10, "Au"), mie.Camada(20, "Au"), mie.Camada(30, "Au")], "agua")
        a = mie.resolver(e1, 540).eficiencias()["Qext"]
        b = mie.resolver(e2, 540).eficiencias()["Qext"]
        self.assertAlmostEqual(a, b, places=8)


class TestEmissor(unittest.TestCase):
    def test_sem_perdas(self):
        t = fluorescencia.taxas(mie.Esfera.simples(50, 2.0, 1.0), 600, [55, 80])
        np.testing.assert_allclose(t["perp_total"], t["perp_rad"], rtol=1e-9)
        np.testing.assert_allclose(t["par_total"], t["par_rad"], rtol=1e-9)

    def test_longe_tende_a_um(self):
        t = fluorescencia.taxas(mie.Esfera.simples(30, "Au", 1.333), 600, [3000])
        self.assertAlmostEqual(t["perp_total"][0], 1.0, places=3)


class TestDimero(unittest.TestCase):
    def test_uma_esfera(self):
        e = mie.Esfera.simples(20, "Au", "agua")
        so = multiesfera.resolver(multiesfera.Cadeia([e], [0.0]), 530, kdir=(0, 0, 1), pol=(1, 0, 0), nmax=12)
        sm = mie.resolver(e, 530, nmax=12)
        P = np.array([[25.0, 3, 4], [0, 22, -5], [-30, 10, 10]])
        self.assertLess(np.max(abs(so.campo(P) - sm.campo(P))), 1e-9)

    def test_energia(self):
        so = multiesfera.resolver(multiesfera.Cadeia.dimero(mie.Esfera.simples(30, 2.5, 1.33), 3), 600)
        s = so.secoes()
        self.assertAlmostEqual(s["Cext"] / s["Csca"], 1.0, places=3)

    def test_afastadas(self):
        e = mie.Esfera.simples(20, "Au", "agua")
        so = multiesfera.resolver(multiesfera.Cadeia.dimero(e, 2000), 530, nmax=8, mmax=4)
        self.assertAlmostEqual(so.secoes()["Cext"] / (2 * mie.resolver(e, 530).secoes()["Cext"]), 1, places=2)


class TestFilmesFDFD(unittest.TestCase):
    def test_fresnel(self):
        self.assertAlmostEqual(tmm.resolver(tmm.Pilha.simples(1.0, [], 1.5), 600)["R"], 0.04, places=10)

    def test_fdfd_interface(self):
        cel = fdfd2d.Celula2D(50, 1200, 5, lambda X, Z, l: np.where(Z < 500, 2.25, 1.0), "ar", 1.5)
        self.assertAlmostEqual(fdfd2d.resolver(cel, 600, "TE").R, 0.04, delta=0.002)

    def test_fdfd_cilindro_te(self):
        lam, r = 550, 20
        m = complex(M.obter("Au").nk(lam))
        cel = fdfd2d.Celula2D(320, 320, 1.0, lambda X, Z, l: np.where((X - 160) ** 2 + (Z - 160) ** 2 <= r * r, m ** 2, 1.333 ** 2),
                              1.333, 1.333, periodico=False, n_pml=35)
        an = fdfd2d.mie_cilindro(m / 1.333, 2 * np.pi * 1.333 / lam * r, "TE")["Qabs"] * 2 * r
        self.assertAlmostEqual(fdfd2d.absorcao(fdfd2d.resolver(cel, lam, "TE")) / an, 1, delta=0.02)


class TestDDA(unittest.TestCase):
    def test_esfera(self):
        a = dda.esfera_alvo(20, "Au", 2.0)
        s = dda.resolver(a, 520, "agua")
        ref = mie.resolver(mie.Esfera.simples(a.raio_equivalente(), "Au", "agua"), 520).secoes()["Cext"]
        self.assertAlmostEqual(s.secoes()["Cext"] / ref, 1, delta=0.06)


if __name__ == "__main__":
    unittest.main()
