import unittest

from validacao.paridade import ResultadoComparavel
from validacao.regras import aplicar_regra


class TesteRegra(unittest.TestCase):
    def test_muda_decisao_preservando_escores_estatisticos(self):
        previsao = ResultadoComparavel("outros", {"outros": 0.8, "relevante": 0.2}, 0.7)
        decisao = aplicar_regra(previsao, "relevante")
        self.assertEqual(decisao.resultado_legado.rotulo, "relevante")
        self.assertEqual(decisao.resultado_legado.confianca, 0.99)
        self.assertEqual(decisao.resultado_legado.escores["relevante"], 0.9999)
        self.assertEqual(decisao.previsao.escores["relevante"], 0.2)
