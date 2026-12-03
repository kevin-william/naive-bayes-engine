# Naive Bayes Engine

Classificador multinomial em Python puro. A API usa nomes em português.

Instalação local: `python -m pip install .`. Para desenvolver, use
`python -m pip install -e .` e `python -m unittest discover -s testes`.

O núcleo aceita pares de mapeamento de atributos e rótulo no treino.
Atributos têm nomes textuais e pesos finitos não negativos.

## Modo simples

Execute exemplos/chamados.py para experimentar três classes. A suavização controla o peso de atributos raros. Funções personalizadas são aplicadas no treino e na previsão.
