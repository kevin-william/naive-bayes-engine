import argparse
from pathlib import Path

from naive_bayes_engine.persistencia import carregar_modelo, salvar_modelo
from naive_bayes_engine.texto import ClassificadorDeTexto


def executar():
    analisador = argparse.ArgumentParser()
    analisador.add_argument("--modelo", type=Path, help="Caminho para salvar o modelo.")
    caminho = analisador.parse_args().modelo
    classificador = ClassificadorDeTexto()
    classificador.treinar([
        ("Senha bloqueada no acesso", "acesso"),
        ("Fatura com cobrança duplicada", "financeiro"),
        ("Impressora com falha no papel", "equipamento"),
    ])
    if caminho is not None:
        caminho.parent.mkdir(parents=True, exist_ok=True)
        salvar_modelo(classificador, caminho)
        classificador = carregar_modelo(caminho)
    print(classificador.prever("COBRANÇA duplicada"))


if __name__ == "__main__":
    executar()
