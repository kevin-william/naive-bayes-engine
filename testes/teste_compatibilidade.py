import unittest

from validacao.compatibilidade import formatar_resultado
from validacao.paridade import ResultadoComparavel


class TesteCompatibilidade(unittest.TestCase):
    def test_formata_saida_legada_e_ordena_atributos(self):
        previsao = ResultadoComparavel(
            "outros", {"relevante": 0.2, "outros": 0.8}, 0.75, 1.3862,
            {"projeto": 0.4, "oferta": -1.5},
        )
        resultado = formatar_resultado(previsao, ["relevante", "outros"])
        self.assertEqual(resultado["predicted_label"], "outros")
        self.assertEqual(resultado["raw_probability"], 0.8)
        self.assertEqual(resultado["log_diff"], 1.386)
        self.assertEqual(resultado["top_features"][0]["feature"], "oferta")
