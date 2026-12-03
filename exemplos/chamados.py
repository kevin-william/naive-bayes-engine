from naive_bayes_engine.texto import ClassificadorDeTexto


classificador = ClassificadorDeTexto()
classificador.treinar([
    ("Senha bloqueada no acesso", "acesso"),
    ("Fatura com cobrança duplicada", "financeiro"),
    ("Impressora com falha no papel", "equipamento"),
])
print(classificador.prever("COBRANÇA duplicada"))
