import unittest

from naive_bayes_engine.texto import ClassificadorDeTexto


class TesteTexto(unittest.TestCase):
    def test_reconhece_acentos_e_equivalencia_unicode(self):
        classificador = ClassificadorDeTexto()
        classificador.treinar([("café", "comida"), ("joia", "objeto")])
        self.assertEqual(classificador.prever("CAFE\u0301").rotulo, "comida")
        self.assertEqual(classificador.prever("inédito"), classificador.prever(""))

    def test_usa_as_mesmas_funcoes_no_treino_e_na_previsao(self):
        classificador = ClassificadorDeTexto(
            preprocessar=str.strip, tokenizar=lambda texto: texto.split("|")
        )
        classificador.treinar([("a|b", "um"), ("c|d", "dois")])
        self.assertEqual(classificador.prever(" a ").rotulo, "um")
