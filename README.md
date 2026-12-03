# Naive Bayes Engine

Classificador multinomial em Python puro. A API usa nomes em português.

Instalação local: `python -m pip install .`. Para desenvolver, use
`python -m pip install -e .` e `python -m unittest discover -s testes -p "teste_*.py"`.

O núcleo aceita pares de mapeamento de atributos e rótulo no treino.
Atributos têm nomes textuais e pesos finitos não negativos.

## Fluxo da aplicação

A aplicação funciona como um classificador Naive Bayes Multinomial e pode
trabalhar com atributos, textos ou campos separados.

```text
Entrada
  ↓
Pré-processamento e tokenização
  ↓
Extração de atributos
  ↓
Treino ou previsão
  ↓
Cálculo dos escores por rótulo
  ↓
Rótulo vencedor
  ↓
Opcional: decisão de revisão humana
```

### Processamento de texto

`ClassificadorDeTexto` é responsável pela adaptação entre textos humanos e o
classificador multinomial:

1. `normalizar_texto()` aplica normalização Unicode com NFC e converte o texto
   para minúsculas com `casefold()`.
2. `separar_palavras()` divide o texto em unidades textuais.
3. `_extrair_atributos()` transforma o texto em um `Counter`, registrando a
   quantidade de vezes que cada palavra aparece.
4. `treinar()` envia os atributos extraídos e seus rótulos para o classificador
   central.
5. `prever()` extrai os atributos da entrada e solicita o rótulo ao
   classificador.
6. `prever_lote()` repete esse processo para uma coleção de textos.

Por exemplo:

```text
"COBRANÇA duplicada"
  → normalização
"cobrança duplicada"
  → tokenização
["cobrança", "duplicada"]
  → contagem
Counter({"cobrança": 1, "duplicada": 1})
```

### Treino

Durante o treino, o classificador:

1. conta quantos documentos existem por rótulo;
2. conta quantas vezes cada atributo aparece em cada rótulo;
3. constrói o vocabulário;
4. remove atributos cuja frequência é inferior à configuração;
5. calcula os denominadores utilizados na previsão;
6. aplica suavização para evitar probabilidade igual a zero.

Os exemplos de treino são pares compostos por atributos e rótulo:

```python
("Senha bloqueada no acesso", "acesso")
("Fatura com cobrança duplicada", "financeiro")
```

É necessário haver pelo menos dois rótulos distintos no conjunto de treino.

### Previsão

Durante a previsão, o classificador:

1. elimina atributos com peso zero;
2. mantém apenas atributos presentes no vocabulário aprendido;
3. calcula um logaritmo para cada rótulo;
4. escolhe o rótulo com maior valor;
5. converte os logaritmos em probabilidades normalizadas;
6. calcula as contribuições dos atributos que diferenciam o vencedor do
   segundo rótulo mais provável.

O objeto `Previsao` contém:

- `rotulo`: rótulo vencedor;
- `escores`: probabilidade normalizada de cada rótulo;
- `contribuicoes`: contribuição de cada atributo na diferença entre os dois
  rótulos mais prováveis.

Valores positivos em `contribuicoes` favorecem o rótulo vencedor.

### Recursos complementares

- `ClassificadorDeTexto` processa textos simples.
- `ClassificadorDeCampos` permite pesos por campo e n-gramas.
- `ClassificadorMultinomial` concentra treino, cálculo estatístico e previsão.
- `salvar_modelo()` e `carregar_modelo()` persistem e restauram modelos em JSON.
- `dividir_estratificado()` separa exemplos entre treino, validação e teste.
- `avaliar()` produz matriz de confusão, métricas por classe e acurácia.
- `PoliticaDeRevisao` encaminha previsões para revisão humana com base em um
  limiar.
- A linha de comando recebe uma lista em JSON e retorna uma previsão com a
  decisão de revisão para cada entrada.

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


## Guia de uso

### 1. Instalar e configurar

Use Python 3.10 ou superior com `pip`. O motor usa apenas a biblioteca padrão em execução. Para instalar a partir do código-fonte, o `pip` prepara o `setuptools>=77` como dependência de build, etapa que pode precisar de acesso ao índice de pacotes.

```powershell
git clone https://github.com/kevin-william/naive-bayes-engine.git
Set-Location naive-bayes-engine
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install .
.\.venv\Scripts\naive-bayes-engine.exe --help
```

No Linux e no macOS, os caminhos equivalentes são `./.venv/bin/python` e `./.venv/bin/naive-bayes-engine`. Para desenvolver, use `python -m pip install -e .` com o Python do ambiente virtual.

**Variáveis de ambiente.** A execução dispensa arquivo `.env`, variáveis de ambiente específicas, credenciais, serviços externos e banco de dados. A ativação do ambiente virtual é opcional quando os executáveis são chamados pelos caminhos acima.

### 2. Rodar o primeiro exemplo

```powershell
.\.venv\Scripts\python.exe exemplos/chamados.py --modelo modelos/treinado.json
'["senha bloqueada", "fatura duplicada"]' | .\.venv\Scripts\naive-bayes-engine.exe --modelo modelos/treinado.json --stdin-json
```

O primeiro comando treina um modelo com três categorias de chamados fictícios, grava o JSON e carrega o modelo para uma previsão. O segundo classifica duas entradas em lote. A CLI usa um modelo já treinado. Para treinar com seus dados, use a API Python.

### 3. Alimentar o motor com seus dados

No treino, cada exemplo é um par `(entrada, rotulo)`. Use rótulos textuais não vazios e pelo menos dois rótulos distintos. Na previsão, envie apenas a entrada, com o mesmo formato usado para treinar o modelo.

| Modo | Entrada de um documento | Quando usar |
| --- | --- | --- |
| Texto | `"Senha bloqueada no portal"` | Chamados, comentários ou outros documentos textuais |
| Campos | `{"titulo": "Senha bloqueada", "descricao": "Falha no portal"}` | Partes do documento com pesos diferentes |
| Atributos | `{"senha": 2, "bloqueio": 1}` | Contagens ou pesos finitos não negativos calculados pela integração |

#### Treinar a partir de um CSV

Salve `treino.csv` em UTF-8 na raiz do projeto. Neste exemplo, o separador é vírgula. Para uma planilha exportada com ponto e vírgula, passe `delimiter=";"` ao `csv.DictReader`.

```csv
texto,rotulo
Não consigo entrar no portal,acesso
Minha senha foi bloqueada,acesso
A fatura veio duplicada,financeiro
Preciso da segunda via da cobrança,financeiro
A impressora está sem papel,equipamento
O monitor não liga,equipamento
```

Salve este script como `treinar.py`. Para uso real, reúna exemplos representativos de cada classe e reserve dados rotulados para avaliar o modelo.

```python
import csv
from pathlib import Path

from naive_bayes_engine.persistencia import salvar_modelo
from naive_bayes_engine.texto import ClassificadorDeTexto

with Path("treino.csv").open(encoding="utf-8-sig", newline="") as arquivo:
    exemplos = [(linha["texto"], linha["rotulo"]) for linha in csv.DictReader(arquivo)]

classificador = ClassificadorDeTexto(suavizacao=0.5, frequencia_minima=1)
classificador.treinar(exemplos)

caminho = Path("modelos/meu_modelo.json")
caminho.parent.mkdir(parents=True, exist_ok=True)
salvar_modelo(classificador, caminho)
```

```powershell
.\.venv\Scripts\python.exe treinar.py
```

Para dar pesos diferentes a título e descrição, veja o [exemplo de campos ponderados](exemplos/campos_ponderados.py). Para usar atributos calculados pela sua integração, instancie `ClassificadorMultinomial` e passe a `treinar()` pares com o mapeamento de pesos e o rótulo.

### 4. Classificar um lote em JSON

Salve `entradas.json` em UTF-8 na raiz do projeto. Para o modelo de texto acima, use uma lista de strings.

```json
["Preciso desbloquear minha senha", "A cobrança veio em duplicidade"]
```

```powershell
.\.venv\Scripts\naive-bayes-engine.exe --modelo modelos/meu_modelo.json --entrada entradas.json
```

Para um modelo de campos, use uma lista de objetos como `[{"titulo": "Acesso", "descricao": "Senha bloqueada"}]`. Para um modelo de atributos, use uma lista de mapeamentos como `[{"senha": 2, "bloqueio": 1}]`. Use as chaves definidas pela sua representação de treino. Prefira um arquivo UTF-8 para entradas com acentos no PowerShell e evite depender da codificação do pipe.

A saída mantém a ordem das entradas. Cada item contém `previsao`, com `rotulo`, `escores` e `contribuicoes`, e a decisão `encaminhar_para_revisao`. Para ativar a revisão, acrescente `--limiar 0.75`. Nesse exemplo, a previsão vai para revisão se o escore do rótulo vencedor ficar abaixo de `0.75`. Escolha o limiar com dados de validação.

Pela API Python, chame `carregar_modelo("modelos/meu_modelo.json")` de `naive_bayes_engine.persistencia` e use `prever(entrada)` ou `prever_lote(entradas)`. Se o modelo foi treinado com funções personalizadas de pré-processamento ou tokenização, forneça as mesmas funções ao carregá-lo pela API Python.
