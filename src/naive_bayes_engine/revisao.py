"""Política de revisão aplicada à saída estatística."""

from collections.abc import Iterable
from dataclasses import dataclass

from .classificador import Previsao, validar_peso


@dataclass(frozen=True)
class DecisaoDeRevisao:
    previsao: Previsao
    encaminhar_para_revisao: bool


@dataclass(frozen=True)
class PoliticaDeRevisao:
    limiar: float | None = None

    def __post_init__(self) -> None:
        if self.limiar is not None:
            validar_peso(self.limiar)
            if self.limiar > 1:
                raise ValueError("O limiar de revisão deve estar entre zero e um.")

    def decidir(self, previsao: Previsao) -> DecisaoDeRevisao:
        escore = previsao.escores[previsao.rotulo]
        return DecisaoDeRevisao(
            previsao, self.limiar is not None and escore < self.limiar
        )


def medir_revisao(
    rotulos_esperados: Iterable[str], decisoes: Iterable[DecisaoDeRevisao]
) -> dict:
    pares = list(zip(rotulos_esperados, decisoes, strict=True))
    aceitos = [
        (rotulo, decisao.previsao.rotulo) for rotulo, decisao in pares
        if not decisao.encaminhar_para_revisao
    ]
    return {
        "cobertura": len(aceitos) / len(pares) if pares else 0.0,
        "acerto_entre_aceitos": (
            sum(esperado == previsto for esperado, previsto in aceitos) / len(aceitos)
            if aceitos else None
        ),
    }
