"""Extração de atributos com pesos por campo."""

from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from json import dumps

from .classificador import validar_peso
from .texto import ClassificadorDeTexto, normalizar_texto, separar_palavras


class ClassificadorDeCampos(ClassificadorDeTexto):
    def __init__(
        self,
        pesos: Mapping[str, float],
        intervalo_de_gramas: tuple[int, int] = (1, 1),
        *,
        suavizacao: float = 0.5,
        frequencia_minima: int = 1,
        preprocessar: Callable[[str], str] = normalizar_texto,
        tokenizar: Callable[[str], Iterable[str]] = separar_palavras,
    ) -> None:
        super().__init__(suavizacao, frequencia_minima, preprocessar, tokenizar)
        menor, maior = intervalo_de_gramas
        if type(menor) is not int or type(maior) is not int or not 1 <= menor <= maior:
            raise ValueError("Informe um intervalo crescente de tamanhos positivos.")
        for campo, peso in pesos.items():
            if not isinstance(campo, str) or not campo:
                raise ValueError("Informe nomes textuais de campos.")
            validar_peso(peso)
        self._pesos = dict(pesos)
        self._intervalo_de_gramas = (menor, maior)

    def _extrair_atributos(self, campos: Mapping[str, str]) -> Counter[str]:
        if not isinstance(campos, Mapping):
            raise ValueError("Informe um mapeamento de campos.")
        atributos: Counter[str] = Counter()
        for campo, peso in self._pesos.items():
            if peso == 0 or campo not in campos:
                continue
            unidades = self._separar_unidades(campos[campo])
            menor, maior = self._intervalo_de_gramas
            for tamanho in range(menor, min(maior, len(unidades)) + 1):
                for inicio in range(len(unidades) - tamanho + 1):
                    grama = unidades[inicio:inicio + tamanho]
                    atributos[dumps([campo, grama], ensure_ascii=False)] += peso
        return atributos
