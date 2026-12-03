import unittest

from naive_bayes_engine import ClassificadorMultinomial
from naive_bayes_engine.campos import ClassificadorDeCampos


class TesteCampos(unittest.TestCase):
    def test_pondera_sem_cruzar_campos(self):
        classificador = ClassificadorDeCampos(
            {"titulo": 0.5, "descricao": 1, "ignorado": 0}, (2, 2)
        )
        atributos = classificador._extrair_atributos(
            {"titulo": "um dois", "descricao": "tres", "ignorado": "quatro cinco"}
        )
        self.assertEqual(list(atributos.values()), [0.5])

    def test_rejeita_peso_invalido(self):
        with self.assertRaises(ValueError):
            ClassificadorDeCampos({"titulo": float("nan")})

    def test_explica_diferenca_entre_duas_classes(self):
        classificador = ClassificadorMultinomial()
        classificador.treinar([({"a": 2}, "a"), ({"b": 2}, "b"), ({"c": 2}, "c")])
        previsao = classificador.prever({"a": 1, "ignorado": 2})
        self.assertEqual(list(previsao.contribuicoes), ["a"])
        self.assertGreater(previsao.contribuicoes["a"], 0)
