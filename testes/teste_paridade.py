import unittest

from naive_bayes_engine import ClassificadorMultinomial
from validacao.paridade import converter_previsao_binaria


class TesteParidade(unittest.TestCase):
    def test_preserva_desempate_e_margem_do_contrato_binario(self):
        classificador = ClassificadorMultinomial()
        classificador.treinar([({"x": 2}, "z"), ({"y": 2}, "a")])
        empate = converter_previsao_binaria(classificador, {}, ["z", "a"])
        self.assertEqual(empate.rotulo, "z")
        self.assertEqual(empate.confianca, 0.5)
        previsao = converter_previsao_binaria(classificador, {"x": 1}, ["z", "a"])
        self.assertAlmostEqual(previsao.confianca, 5 / 6)
