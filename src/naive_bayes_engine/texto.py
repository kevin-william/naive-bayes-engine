"""Vetorização de texto para o classificador multinomial."""

import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterable

from .classificador import ClassificadorMultinomial, Previsao


def normalizar_texto(texto: str) -> str:
    return unicodedata.normalize("NFC", texto).casefold()


def separar_palavras(texto: str) -> list[str]:
    return re.findall(r"[^\W_]+", texto)


class ClassificadorDeTexto:
    def __init__(
        self,
        suavizacao: float = 0.5,
        frequencia_minima: int = 1,
        preprocessar: Callable[[str], str] = normalizar_texto,
        tokenizar: Callable[[str], Iterable[str]] = separar_palavras,
    ) -> None:
        self._classificador = ClassificadorMultinomial(suavizacao, frequencia_minima)
        self._preprocessar = preprocessar
        self._tokenizar = tokenizar

    def _separar_unidades(self, texto: str) -> list[str]:
        if not isinstance(texto, str):
            raise ValueError("Informe uma entrada textual.")
        unidades = list(self._tokenizar(self._preprocessar(texto)))
        if any(not isinstance(unidade, str) or not unidade for unidade in unidades):
            raise ValueError("A tokenização deve produzir unidades textuais não vazias.")
        return unidades

    def _extrair_atributos(self, texto: str) -> Counter[str]:
        return Counter(self._separar_unidades(texto))

    def treinar(self, exemplos: Iterable[tuple[str, str]]) -> None:
        self._classificador.treinar(
            (self._extrair_atributos(texto), rotulo) for texto, rotulo in exemplos
        )

    def prever(self, texto: str) -> Previsao:
        return self._classificador.prever(self._extrair_atributos(texto))

    def prever_lote(self, textos: Iterable[str]) -> list[Previsao]:
        return self._classificador.prever_lote(
            self._extrair_atributos(texto) for texto in textos
        )
