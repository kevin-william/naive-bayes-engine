import unittest

from naive_bayes_engine import ClassificadorMultinomial


class TesteClassificador(unittest.TestCase):
    def test_calcula_escores_para_tres_classes(self):
        classificador = ClassificadorMultinomial()
        classificador.treinar([({"a": 2}, "um"), ({"b": 2}, "dois"), ({"c": 2}, "tres")])
        previsao = classificador.prever({"a": 1, "inedito": 4})
        self.assertEqual(previsao.rotulo, "um")
        self.assertAlmostEqual(previsao.escores["um"], 5 / 7)
        self.assertEqual(classificador.prever_lote([{"a": 1}]), [previsao])

    def test_desempata_pelo_rotulo(self):
        classificador = ClassificadorMultinomial(frequencia_minima=2)
        classificador.treinar([({"a": 100}, "z"), ({}, "a")])
        self.assertEqual(classificador.prever({"a": 1}).rotulo, "a")

    def test_rejeita_previsao_e_treino_invalidos(self):
        classificador = ClassificadorMultinomial()
        with self.assertRaises(ValueError):
            classificador.prever({})
        with self.assertRaises(ValueError):
            classificador.treinar([({"a": -1}, "um")])
        with self.assertRaises(ValueError):
            classificador.treinar([({}, "um")])
