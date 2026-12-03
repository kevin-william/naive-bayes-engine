from naive_bayes_engine.campos import ClassificadorDeCampos


classificador = ClassificadorDeCampos(
    {"titulo": 3, "descricao": 1}, intervalo_de_gramas=(1, 2)
)
classificador.treinar([
    ({"titulo": "segunda via", "descricao": "emitir fatura"}, "financeiro"),
    ({"titulo": "senha esquecida", "descricao": "recuperar acesso"}, "acesso"),
])
print(classificador.prever({"titulo": "segunda via"}))
