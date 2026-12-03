"""Comparação de decisões de integração com a saída estatística preservada."""

from dataclasses import dataclass, replace
from unittest.mock import patch

from validacao.paridade import ResultadoComparavel, comparar_particao


@dataclass(frozen=True)
class DecisaoDaIntegracao:
    previsao: ResultadoComparavel
    resultado_legado: ResultadoComparavel


def aplicar_regra(previsao, rotulo_prioritario):
    escores_legados = {
        rotulo: max(escore, 0.9999) if rotulo == rotulo_prioritario else min(escore, 0.0001)
        for rotulo, escore in previsao.escores.items()
    }
    return DecisaoDaIntegracao(previsao, replace(
        previsao, rotulo=rotulo_prioritario, escores=escores_legados,
        confianca=max(previsao.confianca, 0.99),
    ))


def comparar_com_regra(referencia, legado, classificador, documentos, nome_da_regra):
    regra = getattr(referencia, nome_da_regra)
    rotulo_prioritario = referencia.CLASSES[0]

    def decidir(documento, previsao):
        if regra(documento.get("from", "")):
            return aplicar_regra(previsao, rotulo_prioritario).resultado_legado
        return previsao

    resultado_final = comparar_particao(
        referencia, legado, classificador, documentos, decidir
    )
    extrair_atributos = referencia.extract_features

    def prever_sem_decisao(documento):
        atributos = extrair_atributos(documento)
        with patch.object(referencia, "extract_features", return_value=atributos):
            with patch.object(referencia, nome_da_regra, return_value=False):
                return legado.predict_single(documento)

    resultado_estatistico = comparar_particao(
        referencia, legado, classificador, documentos, prever_legado=prever_sem_decisao
    )
    return {"decisao_final": resultado_final, "estatistico": resultado_estatistico}
