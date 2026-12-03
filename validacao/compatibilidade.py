"""Executa a CLI existente com o classificador novo em um processo local."""

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys
from unittest.mock import patch

from naive_bayes_engine import ClassificadorMultinomial
from validacao.comparar_motor import carregar_referencia
from validacao.paridade import converter_previsao_binaria
from validacao.regras import aplicar_regra


@dataclass
class ClassificadorCompativel:
    referencia: object
    classificador: ClassificadorMultinomial
    regra: str | None

    def predict_single(self, documento):
        rotulos = self.referencia.CLASSES
        atributos = self.referencia.extract_features(documento)
        previsao = converter_previsao_binaria(self.classificador, atributos, rotulos)
        resultado = previsao
        if self.regra is not None and getattr(self.referencia, self.regra)(
            documento.get("from", "")
        ):
            resultado = aplicar_regra(previsao, rotulos[0]).resultado_legado
        return formatar_resultado(resultado, rotulos)


def formatar_resultado(resultado, rotulos):
    contribuicoes = sorted(
        resultado.contribuicoes.items(), key=lambda item: item[1],
        reverse=resultado.rotulo == rotulos[0],
    )
    return {
        "predicted_label": resultado.rotulo,
        "confidence": round(resultado.confianca, 4),
        "raw_probability": round(resultado.escores[resultado.rotulo], 4),
        "probabilities": {
            rotulo: round(escore, 4) for rotulo, escore in resultado.escores.items()
        },
        "log_diff": round(resultado.margem, 3),
        "top_features": [
            {"feature": nome, "log_odds": round(valor, 3)}
            for nome, valor in contribuicoes[:6]
        ],
    }


def executar():
    analisador = argparse.ArgumentParser(description=__doc__)
    analisador.add_argument("pasta_do_motor", type=Path)
    analisador.add_argument("--regra")
    opcoes, argumentos_legados = analisador.parse_known_args()
    pasta = opcoes.pasta_do_motor.resolve()
    referencia = carregar_referencia(pasta / "engine.py")

    def carregar(caminho):
        legado = referencia.NaiveBayesEngine.load(caminho)
        classificador = ClassificadorMultinomial(legado.alpha, legado.min_df)
        classificador._definir_contagens(
            legado.class_doc_counts,
            {
                rotulo: {
                    nome: peso for nome, peso in legado.class_feature_counts[rotulo].items()
                    if nome in legado.vocab and peso > 0
                }
                for rotulo in referencia.CLASSES
            },
        )
        return ClassificadorCompativel(referencia, classificador, opcoes.regra)

    with patch.dict(sys.modules, {"engine": referencia}):
        interface = carregar_referencia(pasta / "classifier_cli.py")
        with patch.object(interface, "NaiveBayesEngine") as motor:
            motor.load.side_effect = carregar
            with patch.object(sys, "argv", [str(pasta / "classifier_cli.py"), *argumentos_legados]):
                interface.main()


if __name__ == "__main__":
    executar()
