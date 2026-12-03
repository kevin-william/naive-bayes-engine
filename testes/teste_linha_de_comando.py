import json
import subprocess
import sys
import unittest
from pathlib import Path

from naive_bayes_engine.persistencia import salvar_modelo
from naive_bayes_engine.texto import ClassificadorDeTexto
from suporte import diretorio_temporario


class TesteLinhaDeComando(unittest.TestCase):
    def test_lote_por_entrada_padrao_e_arquivo(self):
        with diretorio_temporario() as diretorio:
            caminho = Path(diretorio) / "modelo.json"
            classificador = ClassificadorDeTexto()
            classificador.treinar([("fatura", "financeiro"), ("senha", "acesso")])
            salvar_modelo(classificador, caminho)
            comando = [
                sys.executable, "-m", "naive_bayes_engine.linha_de_comando",
                "--modelo", str(caminho),
            ]
            entradas = '["senha", "fatura"]'
            resultado = subprocess.run(
                comando + ["--stdin-json"], input=entradas, text=True, capture_output=True
            )
            self.assertEqual(resultado.returncode, 0, resultado.stderr)
            self.assertEqual(
                [item["previsao"]["rotulo"] for item in json.loads(resultado.stdout)],
                ["acesso", "financeiro"],
            )
            arquivo = Path(diretorio) / "entradas.json"
            arquivo.write_text(entradas, encoding="utf-8")
            resultado_arquivo = subprocess.run(
                comando + ["--entrada", str(arquivo)], capture_output=True, text=True
            )
            self.assertEqual(resultado_arquivo.stdout, resultado.stdout)
            invalido = subprocess.run(comando, input="{", text=True, capture_output=True)
            self.assertEqual(invalido.returncode, 2)
            self.assertEqual(invalido.stdout, "")
            self.assertTrue(invalido.stderr)
