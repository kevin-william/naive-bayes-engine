import unittest

from naive_bayes_engine import Previsao
from naive_bayes_engine.avaliacao import avaliar, dividir_estratificado
from naive_bayes_engine.revisao import PoliticaDeRevisao, medir_revisao


class TesteAvaliacao(unittest.TestCase):
    def test_mede_tres_classes(self):
        medidas = avaliar(["a", "b", "c"], ["a", "a", "c"])
        self.assertAlmostEqual(medidas["f1_macro"], 5 / 9)
        self.assertEqual(medidas["matriz_de_confusao"]["b"]["a"], 1)
        with self.assertRaises(ValueError):
            avaliar(["a"], [])

    def test_reserva_classes_raras_para_treino(self):
        exemplos = [(numero, "comum") for numero in range(20)] + [(20, "raro")]
        treino, validacao, teste = dividir_estratificado(exemplos)
        self.assertEqual([len(treino), len(validacao), len(teste)], [15, 3, 3])
        self.assertIn((20, "raro"), treino)
        self.assertEqual((treino, validacao, teste), dividir_estratificado(exemplos))

    def test_revisao_preserva_escores(self):
        previsao = Previsao("a", {"a": 0.7, "b": 0.3}, {})
        aceitar = PoliticaDeRevisao(0.7).decidir(previsao)
        revisar = PoliticaDeRevisao(0.8).decidir(previsao)
        self.assertFalse(aceitar.encaminhar_para_revisao)
        self.assertTrue(revisar.encaminhar_para_revisao)
        self.assertIs(revisar.previsao, previsao)
        self.assertEqual(medir_revisao(["a", "b"], [aceitar, revisar]), {
            "cobertura": 0.5, "acerto_entre_aceitos": 1.0,
        })
