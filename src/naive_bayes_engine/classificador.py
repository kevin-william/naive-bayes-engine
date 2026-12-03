"""Treino e previsão sobre atributos esparsos."""

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from math import exp, fsum, isfinite, log


@dataclass(frozen=True)
class Previsao:
    rotulo: str
    escores: dict[str, float]
    contribuicoes: dict[str, float]


def validar_rotulo(rotulo: str) -> None:
    if not isinstance(rotulo, str) or not rotulo.strip():
        raise ValueError("Informe um rótulo textual não vazio.")


def validar_peso(peso: float) -> None:
    if type(peso) not in (int, float) or not isfinite(peso) or peso < 0:
        raise ValueError("O peso deve ser um número finito não negativo.")


def selecionar_atributos(atributos: Mapping[str, float]) -> dict[str, float]:
    if not isinstance(atributos, Mapping):
        raise ValueError("Informe um mapeamento de atributos.")
    for nome, peso in atributos.items():
        if not isinstance(nome, str) or not nome:
            raise ValueError("Os atributos precisam de nomes textuais não vazios.")
        validar_peso(peso)
    return {nome: peso for nome, peso in atributos.items() if peso > 0}


class ClassificadorMultinomial:
    def __init__(
        self, suavizacao: float = 0.5, frequencia_minima: int = 1
    ) -> None:
        validar_peso(suavizacao)
        if suavizacao == 0:
            raise ValueError("A suavização deve ser positiva.")
        if type(frequencia_minima) is not int or frequencia_minima < 1:
            raise ValueError("A frequência mínima deve ser um inteiro positivo.")
        self._suavizacao = suavizacao
        self._frequencia_minima = frequencia_minima
        self._documentos: dict[str, int] = {}
        self._contagens: dict[str, dict[str, float]] = {}
        self._vocabulario: frozenset[str] = frozenset()
        self._denominadores: dict[str, float] = {}

    def treinar(
        self, exemplos: Iterable[tuple[Mapping[str, float], str]]
    ) -> None:
        documentos: Counter[str] = Counter()
        frequencias: Counter[str] = Counter()
        contagens: dict[str, Counter[str]] = {}
        for atributos, rotulo in exemplos:
            validar_rotulo(rotulo)
            atributos_positivos = selecionar_atributos(atributos)
            documentos[rotulo] += 1
            frequencias.update(atributos_positivos.keys())
            contagens.setdefault(rotulo, Counter()).update(atributos_positivos)
        vocabulario = frozenset(
            nome for nome, frequencia in frequencias.items()
            if frequencia >= self._frequencia_minima
        )
        self._definir_contagens(dict(documentos), {
            rotulo: {
                nome: peso for nome, peso in contagens[rotulo].items()
                if nome in vocabulario
            }
            for rotulo in sorted(documentos)
        })

    def _definir_contagens(
        self, documentos: dict[str, int], contagens: dict[str, dict[str, float]]
    ) -> None:
        if len(documentos) < 2:
            raise ValueError("O treino requer pelo menos dois rótulos distintos.")
        vocabulario = frozenset(
            nome for atributos in contagens.values() for nome in atributos
        )
        complemento = max(len(vocabulario), 1) * self._suavizacao
        denominadores = {
            rotulo: fsum(atributos.values()) + complemento
            for rotulo, atributos in contagens.items()
        }
        if not all(isfinite(valor) for valor in denominadores.values()):
            raise ValueError("As contagens excedem o limite numérico.")
        self._documentos = documentos
        self._contagens = contagens
        self._vocabulario = vocabulario
        self._denominadores = denominadores

    def _logaritmo_condicional(self, rotulo: str, nome: str) -> float:
        numerador = self._contagens[rotulo].get(nome, 0) + self._suavizacao
        return log(numerador) - log(self._denominadores[rotulo])

    def _calcular_logaritmos(self, atributos: Mapping[str, float]) -> dict[str, float]:
        if not self._documentos:
            raise ValueError("Treine o classificador antes da previsão.")
        return {
            rotulo: log(self._documentos[rotulo] + 1) + fsum(
                peso * self._logaritmo_condicional(rotulo, nome)
                for nome, peso in atributos.items()
            )
            for rotulo in sorted(self._documentos)
        }

    def prever(self, atributos: Mapping[str, float]) -> Previsao:
        conhecidos = {
            nome: peso for nome, peso in selecionar_atributos(atributos).items()
            if nome in self._vocabulario
        }
        logaritmos = self._calcular_logaritmos(conhecidos)
        vencedor = max(logaritmos, key=logaritmos.__getitem__)
        maior = logaritmos[vencedor]
        if not isfinite(maior):
            raise ValueError("Os atributos excedem o limite numérico.")
        exponenciais = {
            rotulo: exp(valor - maior) for rotulo, valor in logaritmos.items()
        }
        total = fsum(exponenciais.values())
        segunda = max(
            (rotulo for rotulo in logaritmos if rotulo != vencedor),
            key=logaritmos.__getitem__,
        )
        contribuicoes = self._explicar(conhecidos, vencedor, segunda)
        return Previsao(vencedor, {
            rotulo: valor / total for rotulo, valor in exponenciais.items()
        }, contribuicoes)

    def _explicar(
        self, atributos: dict[str, float], vencedor: str, segunda: str
    ) -> dict[str, float]:
        return {
            nome: peso * (
                self._logaritmo_condicional(vencedor, nome)
                - self._logaritmo_condicional(segunda, nome)
            )
            for nome, peso in atributos.items()
        }

    def prever_lote(self, exemplos: Iterable[Mapping[str, float]]) -> list[Previsao]:
        return [self.prever(atributos) for atributos in exemplos]
