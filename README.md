# Naive Bayes Engine

Classificador multinomial em Python puro. A API usa nomes em português.

Instalação local: `python -m pip install .`. Para desenvolver, use
`python -m pip install -e .` e `python -m unittest discover -s testes -p "teste_*.py"`.

O núcleo aceita pares de mapeamento de atributos e rótulo no treino.
Atributos têm nomes textuais e pesos finitos não negativos.

## Modo simples

Execute `python exemplos/chamados.py --modelo modelos/treinado.json` para treinar três classes, salvar e recarregar o modelo que será usado no exemplo da linha de comando. A suavização controla o peso de atributos raros. Funções personalizadas são aplicadas no treino e na previsão.

## Modo avançado

Execute exemplos/campos_ponderados.py para ver pesos por campo e n-gramas. A contribuição compara as duas classes mais bem colocadas. Valores positivos favorecem a vencedora.

## Persistência

Use salvar_modelo(modelo, caminho) e carregar_modelo(caminho) de naive_bayes_engine.persistencia. Passe novamente as funções personalizadas ao carregar. Trate o JSON treinado como parte dos dados de origem, pois ele contém vocabulário e contagens.

## Avaliação e revisão

Use dividir_estratificado para reservar treino, validação e teste. Observe a distribuição de classes raras. Compare pesos e tamanhos de n-gramas na validação com avaliar. Escolha o limiar com medir_revisao, observando cobertura e acerto entre aceitos. Avalie uma vez no teste reservado. Os escores são normalizados e precisam de validação para estimar acerto real.
 
## Linha de comando

```powershell
'["senha", "fatura"]' | naive-bayes-engine --modelo modelos/treinado.json --stdin-json
naive-bayes-engine --modelo modelos/treinado.json --entrada entradas.json
```

Envie uma lista em JSON com o tipo de entrada do modelo. A saída é uma lista
na mesma ordem, com previsão e decisão de revisão em cada item. Use
`--limiar` para ativar a revisão. Modelos com funções Python personalizadas
devem ser carregados pela API Python.

No TypeScript, use `spawnSync("naive-bayes-engine", argumentos,
{ input: JSON.stringify(entradas), encoding: "utf8" })`. Verifique `error`
e `status` antes de interpretar `stdout`. O código 2 indica erro de entrada,
modelo ou argumento. As mensagens de erro ficam em `stderr`.

## Comparação com um motor existente

Execute python -m validacao.comparar_motor CAMINHO_DO_MOTOR. O script carrega apenas um arquivo Python local confiável, gera dados sintéticos e compara os modelos na mesma partição de teste. A opção --amostra recebe um JSON rotulado local. Mantenha entradas e relatórios privados fora do Git.

Se a integração usa uma regra de prioridade por remetente, informe --regra NOME_DA_FUNCAO. O comparador apresenta a decisão final e o resultado estatístico em seções separadas. Use --remetente-de-teste para cobrir a regra com dados sintéticos.

Para validar o contrato JSON antigo com um modelo existente, execute python -m validacao.compatibilidade PASTA_DO_MOTOR --stdin-json. Encaminhe o payload antigo pela entrada padrão. Caminhos e argumentos legados continuam configuráveis e --regra habilita a prioridade opcional. Esse adaptador roda fora do pacote e usa a interface local existente.
