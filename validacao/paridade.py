"""Comparação sobre partições idênticas e atributos do consumidor."""

from collections.abc import Callable
from dataclasses import dataclass, field
from math import exp

from naive_bayes_engine import ClassificadorMultinomial
from naive_bayes_engine.avaliacao import avaliar
from naive_bayes_engine.classificador import selecionar_atributos


@dataclass(frozen=True)
class ResultadoComparavel:
    rotulo: str
    escores: dict[str, float]
    confianca: float
    margem: float = 0.0
    contribuicoes: dict[str, float] = field(default_factory=dict)


def converter_previsao_binaria(classificador, atributos, rotulos):
    """Adapta a saída binária para consumidores que usam margem logarítmica."""
    if len(rotulos) != 2 or set(rotulos) != classificador._documentos.keys():
        raise ValueError("Informe a ordem dos dois rótulos do modelo.")
    conhecidos = {
        nome: peso for nome, peso in selecionar_atributos(atributos).items()
        if nome in classificador._vocabulario
    }
    logaritmos = classificador._calcular_logaritmos(conhecidos)
    maior = max(logaritmos.values())
    exponenciais = {
        rotulo: exp(max(logaritmos[rotulo] - maior, -50)) for rotulo in rotulos
    }
    total = sum(exponenciais.values())
    escores = {rotulo: valor / total for rotulo, valor in exponenciais.items()}
    margem = abs(logaritmos[rotulos[0]] - logaritmos[rotulos[1]])
    confianca = 1 / (1 + exp(-margem / max(len(conhecidos), 1) ** 0.5))
    contribuicoes = classificador._explicar(conhecidos, rotulos[0], rotulos[1])
    return ResultadoComparavel(
        max(rotulos, key=escores.__getitem__), escores, confianca, margem, contribuicoes
    )


def treinar_referencia(referencia, treino, suavizacao, frequencia_minima):
    legado = referencia.NaiveBayesEngine(alpha=suavizacao, min_df=frequencia_minima)
    legado.fit(treino)
    classificador = ClassificadorMultinomial(suavizacao, frequencia_minima)
    classificador.treinar(
        (referencia.extract_features(documento), documento["label"]) for documento in treino
    )
    return legado, classificador


def comparar_particao(
    referencia, legado, classificador, documentos,
    decidir: Callable | None = None,
    prever_legado: Callable | None = None,
) -> dict:
    esperados, anteriores, atuais = [], [], []
    divergencias = 0
    maior_diferenca_de_confianca = 0.0
    for documento in documentos:
        anterior = (prever_legado or legado.predict_single)(documento)
        atual = converter_previsao_binaria(
            classificador, referencia.extract_features(documento), referencia.CLASSES
        )
        if decidir is not None:
            atual = decidir(documento, atual)
        esperados.append(documento["label"])
        anteriores.append(anterior["predicted_label"])
        atuais.append(atual.rotulo)
        divergencias += anterior["predicted_label"] != atual.rotulo
        maior_diferenca_de_confianca = max(
            maior_diferenca_de_confianca, abs(anterior["confidence"] - atual.confianca)
        )
    return {
        "documentos": len(documentos),
        "divergencias": divergencias,
        "maior_diferenca_de_confianca": maior_diferenca_de_confianca,
        "legado": avaliar(esperados, anteriores),
        "novo": avaliar(esperados, atuais),
    }
