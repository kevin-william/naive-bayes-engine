"""Executa o comparativo local com um motor Python confiável."""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

from validacao.paridade import comparar_particao, treinar_referencia
from validacao.regras import comparar_com_regra


def carregar_referencia(caminho: Path):
    especificacao = importlib.util.spec_from_file_location("referencia_local", caminho)
    if especificacao is None or especificacao.loader is None:
        raise ValueError("Indique o arquivo Python do motor de referência.")
    referencia = importlib.util.module_from_spec(especificacao)
    especificacao.loader.exec_module(referencia)
    return referencia


def fabricar_amostra(rotulos: list[str]) -> list[dict]:
    return [
        {
            "label": rotulo,
            "subject": assunto,
            "textBody": f"{assunto} acompanhamento {numero}",
            "from": "contato@example.invalid",
        }
        for rotulo, assunto in zip(rotulos, ("projeto contrato", "oferta desconto"), strict=True)
        for numero in range(20)
    ]


def executar() -> int:
    analisador = argparse.ArgumentParser(description=__doc__)
    analisador.add_argument("referencia", type=Path)
    analisador.add_argument("--amostra", type=Path, help="Lista JSON local de documentos rotulados.")
    analisador.add_argument("--suavizacao", type=float, default=0.5)
    analisador.add_argument("--frequencia-minima", type=int, default=1)
    analisador.add_argument("--regra", help="Nome da função de prioridade no motor local.")
    analisador.add_argument("--remetente-de-teste", help="Entrada sintética para exercitar a regra.")
    opcoes = analisador.parse_args()
    referencia = carregar_referencia(opcoes.referencia)
    documentos = (
        json.loads(opcoes.amostra.read_text(encoding="utf-8-sig")) if opcoes.amostra
        else fabricar_amostra(referencia.CLASSES)
    )
    if opcoes.remetente_de_teste and not opcoes.amostra:
        for documento in documentos[::4]:
            documento["from"] = opcoes.remetente_de_teste
    treino, _, teste = referencia.stratified_split_70_15_15(documentos, seed=42)
    legado, classificador = treinar_referencia(
        referencia, treino, opcoes.suavizacao, opcoes.frequencia_minima
    )
    if opcoes.regra:
        resultado = comparar_com_regra(
            referencia, legado, classificador, teste, opcoes.regra
        )
        divergencias = sum(relatorio["divergencias"] for relatorio in resultado.values())
    else:
        resultado = comparar_particao(referencia, legado, classificador, teste)
        divergencias = resultado["divergencias"]
    print(json.dumps(resultado, ensure_ascii=True, indent=2))
    return int(not teste or divergencias > 0)


if __name__ == "__main__":
    sys.exit(executar())
