"""Formato JSON versionado para modelos treinados."""

import json
from pathlib import Path

from .campos import ClassificadorDeCampos
from .classificador import ClassificadorMultinomial, selecionar_atributos, validar_rotulo
from .texto import ClassificadorDeTexto, normalizar_texto, separar_palavras

VERSAO_DO_FORMATO = 1


def _descrever_entrada(modelo) -> dict:
    if isinstance(modelo, ClassificadorMultinomial):
        return {"tipo": "atributos"}
    entrada = {
        "tipo": "texto",
        "preprocessamento_personalizado": modelo._preprocessar is not normalizar_texto,
        "tokenizacao_personalizada": modelo._tokenizar is not separar_palavras,
    }
    if isinstance(modelo, ClassificadorDeCampos):
        entrada.update(
            tipo="campos", pesos=modelo._pesos,
            intervalo_de_gramas=modelo._intervalo_de_gramas,
        )
    return entrada


def salvar_modelo(
    modelo: ClassificadorMultinomial | ClassificadorDeTexto, caminho: str | Path
) -> None:
    entrada = _descrever_entrada(modelo)
    classificador = modelo if entrada["tipo"] == "atributos" else modelo._classificador
    if not classificador._documentos:
        raise ValueError("Treine o modelo antes de salvar.")
    estado = {
        "versao": VERSAO_DO_FORMATO,
        "entrada": entrada,
        "suavizacao": classificador._suavizacao,
        "frequencia_minima": classificador._frequencia_minima,
        "documentos_por_rotulo": classificador._documentos,
        "contagens_por_rotulo": classificador._contagens,
        "vocabulario": sorted(classificador._vocabulario),
    }
    Path(caminho).write_text(
        json.dumps(estado, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _resolver_funcao(personalizada: bool, funcao, padrao):
    if type(personalizada) is not bool or personalizada != (funcao is not None):
        raise ValueError("Forneça exatamente as funções personalizadas exigidas pelo modelo.")
    if funcao is not None and not callable(funcao):
        raise ValueError("A função personalizada deve ser chamável.")
    return padrao if funcao is None else funcao


def _criar_modelo(estado: dict, preprocessar, tokenizar):
    entrada = estado["entrada"]
    tipo = entrada["tipo"]
    parametros = {
        "suavizacao": estado["suavizacao"],
        "frequencia_minima": estado["frequencia_minima"],
    }
    if tipo == "atributos":
        if preprocessar is not None or tokenizar is not None:
            raise ValueError("O modelo de atributos recebe apenas atributos preparados.")
        return ClassificadorMultinomial(**parametros)
    if tipo not in ("texto", "campos"):
        raise ValueError("Tipo de entrada desconhecido.")
    parametros.update(
        preprocessar=_resolver_funcao(
            entrada["preprocessamento_personalizado"], preprocessar, normalizar_texto
        ),
        tokenizar=_resolver_funcao(
            entrada["tokenizacao_personalizada"], tokenizar, separar_palavras
        ),
    )
    if tipo == "campos":
        return ClassificadorDeCampos(
            entrada["pesos"], tuple(entrada["intervalo_de_gramas"]), **parametros
        )
    return ClassificadorDeTexto(**parametros)


def _restaurar_contagens(classificador: ClassificadorMultinomial, estado: dict) -> None:
    documentos = estado["documentos_por_rotulo"]
    contagens = estado["contagens_por_rotulo"]
    if not isinstance(documentos, dict) or not isinstance(contagens, dict):
        raise ValueError("As contagens devem ser mapeamentos por rótulo.")
    if documentos.keys() != contagens.keys():
        raise ValueError("As contagens devem cobrir os mesmos rótulos.")
    for rotulo, total in documentos.items():
        validar_rotulo(rotulo)
        if type(total) is not int or total < 1:
            raise ValueError("Cada rótulo deve ter pelo menos um documento.")
    atributos = {
        rotulo: selecionar_atributos(pesos) for rotulo, pesos in contagens.items()
    }
    vocabulario = sorted({nome for pesos in atributos.values() for nome in pesos})
    if estado["vocabulario"] != vocabulario:
        raise ValueError("O vocabulário não corresponde às contagens.")
    classificador._definir_contagens(documentos, atributos)


def carregar_modelo(caminho: str | Path, *, preprocessar=None, tokenizar=None):
    try:
        estado = json.loads(Path(caminho).read_text(encoding="utf-8"))
        if not isinstance(estado, dict) or type(estado.get("versao")) is not int:
            raise ValueError("Informe a versão do formato do modelo.")
        if estado["versao"] != VERSAO_DO_FORMATO:
            raise ValueError("Versão do formato do modelo incompatível.")
        modelo = _criar_modelo(estado, preprocessar, tokenizar)
        classificador = (
            modelo if isinstance(modelo, ClassificadorMultinomial)
            else modelo._classificador
        )
        _restaurar_contagens(classificador, estado)
        return modelo
    except (KeyError, TypeError, AttributeError, OverflowError) as erro:
        raise ValueError("Estrutura do modelo inválida.") from erro
