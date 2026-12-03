"""Divisão estratificada e métricas de classificação."""

from collections import Counter, defaultdict
from collections.abc import Iterable
from random import Random
from typing import TypeVar

from .classificador import validar_rotulo

Documento = TypeVar("Documento")


def dividir_estratificado(
    exemplos: Iterable[tuple[Documento, str]], semente: int = 42
) -> tuple[list[tuple[Documento, str]], ...]:
    """Retém cada classe no treino e aproxima 70/15/15 por classe."""
    grupos = defaultdict(list)
    for exemplo in exemplos:
        validar_rotulo(exemplo[1])
        grupos[exemplo[1]].append(exemplo)
    sorteio = Random(semente)
    treino, validacao, teste = [], [], []
    for rotulo in sorted(grupos):
        grupo = grupos[rotulo]
        sorteio.shuffle(grupo)
        total = len(grupo)
        if total < 3:
            tamanho_treino = 1
            tamanho_validacao = 0
        else:
            tamanho_treino = min(total - 2, max(1, round(total * 0.70)))
            tamanho_validacao = min(
                total - tamanho_treino - 1, max(1, round(total * 0.15))
            )
        limite = tamanho_treino + tamanho_validacao
        treino.extend(grupo[:tamanho_treino])
        validacao.extend(grupo[tamanho_treino:limite])
        teste.extend(grupo[limite:])
    for particao in (treino, validacao, teste):
        sorteio.shuffle(particao)
    return treino, validacao, teste


def avaliar(rotulos_esperados: Iterable[str], rotulos_previstos: Iterable[str]) -> dict:
    pares = list(zip(rotulos_esperados, rotulos_previstos, strict=True))
    contagens = Counter(pares)
    rotulos = sorted({rotulo for par in pares for rotulo in par})
    matriz = {
        esperado: {previsto: contagens[esperado, previsto] for previsto in rotulos}
        for esperado in rotulos
    }
    por_classe = {}
    for rotulo in rotulos:
        por_classe[rotulo] = _medir_classe(
            matriz[rotulo][rotulo], sum(matriz[rotulo].values()),
            sum(linha[rotulo] for linha in matriz.values()),
        )
    return {
        "matriz_de_confusao": matriz,
        "por_classe": por_classe,
        "acuracia": _dividir(sum(matriz[rotulo][rotulo] for rotulo in rotulos), len(pares)),
        "f1_macro": _dividir(sum(medidas["f1"] for medidas in por_classe.values()), len(rotulos)),
    }


def _dividir(numerador: float, denominador: float) -> float:
    return numerador / denominador if denominador else 0.0


def _medir_classe(acertos: int, esperados: int, previstos: int) -> dict:
    precisao = _dividir(acertos, previstos)
    revocacao = _dividir(acertos, esperados)
    return {
        "precisao": precisao, "revocacao": revocacao,
        "f1": _dividir(2 * precisao * revocacao, precisao + revocacao),
        "suporte": esperados,
    }
