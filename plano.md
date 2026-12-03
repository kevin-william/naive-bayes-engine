# Plano do motor Naive Bayes reutilizável

O projeto oferecerá um classificador Multinomial Naive Bayes para documentos de qualquer domínio. Zimbra e Plennus têm o mesmo cálculo em Python puro e diferem nos atributos, pesos e regras finais. O Zimbra é a referência de cálculo. O código público será original onde o direito de reutilização estiver indefinido.

Os modos simples e avançado compartilham o núcleo. Leitura de caixas, autenticação, regras e ações sobre mensagens pertencem às integrações. Dados, modelos e relatórios privados ficam nos ambientes autorizados. Os escores do modelo precisam de validação antes de serem usados como estimativas de acerto.

Os caminhos de implementação são propostos para um projeto novo. A sequência e os commits constam no [índice de tarefas](tarefas/index.md).

## Entregas

### NB-01 Núcleo multiclasse

Criar pacote instalável com layout src e núcleo em Python puro. Treinar com rótulos inferidos dos dados e atributos esparsos com pesos finitos não negativos. Prever em lote ou individualmente em espaço logarítmico. Iniciar com alpha=0.5 e min_df=1, como nos dois motores originais. Definir desempate estável e usar os escores a priori quando faltar evidência conhecida.

### NB-02 Modo simples

Aceitar pares de texto e rótulo no treino e texto na previsão. Usar unigramas por padrão, permitir suavização configurável e funções de pré-processamento e tokenização substituíveis. Documentar treino e previsão com chamados sintéticos de três classes.

### NB-03 Modo avançado e explicações

Aceitar campos com pesos, intervalos de n-gramas e atributos preparados pelo consumidor. Explicar a previsão pelas contribuições à diferença de escore entre as duas primeiras classes. Documentar um exemplo com título e descrição ponderados.

### NB-04 Persistência em JSON

Persistir esquema versionado, classes, vocabulário, contagens e configuração. Validar o esquema no carregamento, exigindo que as funções customizadas sejam fornecidas novamente. Completar o tutorial com salvamento e carregamento.

### NB-05 Avaliação e revisão opcional

Implementar divisão estratificada 70/15/15 reproduzível, matriz de confusão, precisão, recall, F1 por classe e F1 macro. Adicionar limiar de revisão opcional, desativado por padrão, sem alterar os escores. Documentar ajuste de pesos e limiar na validação e avaliação no teste reservado, com cobertura e acerto entre os casos aceitos.

### NB-06 CLI de classificação

Classificar com modelo salvo via JSON no stdin ou em arquivo. Reservar stdout para o resultado e stderr para diagnósticos. Documentar consumo por subprocesso TypeScript.

### NB-07 Paridade do Zimbra

Criar verificador parametrizado por referências locais. Comparar com o Zimbra usando as mesmas partições, atributos ponderados e rótulos. Preservar o contrato TypeScript via adaptador, incluindo escore legado quando usado pelo consumidor.

### NB-08 Paridade da Plennus

Verificar previsão estatística e decisão final separadamente. Manter a regra de remetente na integração, preservar escore original e verificar compatibilidade da saída legada. Registrar diferenças de métricas no teste reservado.

### NB-09 Empacotamento da primeira versão

Consolidar documentação, exemplos sintéticos e licença compatível com os direitos de reutilização. Construir a distribuição e revisar conteúdo e histórico para impedir a inclusão de mensagens, credenciais, regras internas e modelos privados. Publicar futuramente em uma ação separada.
