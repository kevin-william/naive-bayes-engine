"""Classificação em lote por JSON em UTF-8."""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from .persistencia import carregar_modelo
from .revisao import PoliticaDeRevisao


def _ler_entradas(caminho: Path | None) -> list:
    texto = (
        caminho.read_text(encoding="utf-8-sig") if caminho is not None
        else sys.stdin.buffer.read().decode("utf-8-sig")
    )
    entradas = json.loads(texto)
    if not isinstance(entradas, list):
        raise ValueError("Informe uma lista de entradas.")
    return entradas


def executar(argumentos: list[str] | None = None) -> int:
    analisador = argparse.ArgumentParser(description=__doc__)
    analisador.add_argument("--modelo", type=Path, required=True)
    origem = analisador.add_mutually_exclusive_group()
    origem.add_argument("--entrada", type=Path, help="Arquivo com lista JSON.")
    origem.add_argument("--stdin-json", action="store_true", help="Ler da entrada padrão.")
    analisador.add_argument("--limiar", type=float, help="Limiar opcional para revisão.")
    opcoes = analisador.parse_args(argumentos)
    try:
        modelo = carregar_modelo(opcoes.modelo)
        politica = PoliticaDeRevisao(opcoes.limiar)
        previsoes = modelo.prever_lote(_ler_entradas(opcoes.entrada))
        resposta = [asdict(politica.decidir(previsao)) for previsao in previsoes]
        saida = json.dumps(resposta, ensure_ascii=True, allow_nan=False)
    except (ValueError, OSError, OverflowError) as erro:
        print(f"Erro: {erro}", file=sys.stderr)
        return 2
    print(saida)
    return 0


if __name__ == "__main__":
    raise SystemExit(executar())
