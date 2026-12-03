import json
import unittest
from pathlib import Path
from suporte import diretorio_temporario

from naive_bayes_engine import ClassificadorMultinomial
from naive_bayes_engine.campos import ClassificadorDeCampos
from naive_bayes_engine.persistencia import carregar_modelo, salvar_modelo
from naive_bayes_engine.texto import ClassificadorDeTexto


class TestePersistencia(unittest.TestCase):
    def test_preserva_previsao_nos_tres_formatos_de_entrada(self):
        formatos = [
            (ClassificadorMultinomial(), {"a": 1}, {"b": 2}),
            (ClassificadorDeTexto(), "a", "b"),
            (ClassificadorDeCampos({"titulo": 2}), {"titulo": "a"}, {"titulo": "b"}),
        ]
        with diretorio_temporario() as diretorio:
            caminho = Path(diretorio) / "modelo.json"
            for modelo, primeira, segunda in formatos:
                modelo.treinar([(primeira, "a"), (segunda, "b")])
                salvar_modelo(modelo, caminho)
                self.assertEqual(carregar_modelo(caminho).prever(primeira), modelo.prever(primeira))

    def test_exige_funcao_personalizada(self):
        modelo = ClassificadorDeTexto(preprocessar=str.upper)
        modelo.treinar([("a", "a"), ("b", "b")])
        with diretorio_temporario() as diretorio:
            caminho = Path(diretorio) / "modelo.json"
            salvar_modelo(modelo, caminho)
            with self.assertRaises(ValueError):
                carregar_modelo(caminho)
            self.assertEqual(carregar_modelo(caminho, preprocessar=str.upper).prever("a"), modelo.prever("a"))

    def test_rejeita_modelo_invalido(self):
        with diretorio_temporario() as diretorio:
            caminho = Path(diretorio) / "modelo.json"
            for estado in ["{", json.dumps({"versao": 2}), json.dumps({"versao": 1})]:
                caminho.write_text(estado, encoding="utf-8")
                with self.assertRaises(ValueError):
                    carregar_modelo(caminho)
