# Laboratório de Inferência Local com Ollama

**Trabalho da 3ª etapa — Inteligência Artificial**  
**Autor:** Carlos Eduardo Santos Almeida  
**Curso:** Ciência da Computação — UNIPAC, Barbacena/MG  
**Professor:** Felipe Roncalli de Paula Carneiro  
**Data dos experimentos:** 24 de novembro de 2026

## 1. Apresentação

Este projeto reúne a investigação teórica sobre a evolução das Redes Neurais Recorrentes (RNNs) para os Transformers e os Modelos de Linguagem de Grande Escala (LLMs), bem como uma atividade prática de inferência local com o Ollama.

A aplicação Python foi desenvolvida a partir do script disponibilizado pelo professor. Ela permite enviar instruções a um modelo de linguagem quantizado, acompanhar a geração em tempo real, controlar hiperparâmetros e armazenar automaticamente as respostas e as métricas experimentais.

O relatório acadêmico, elaborado no Overleaf com o template SBC, apresenta os fundamentos teóricos, a metodologia, os testes, os resultados e as limitações da investigação.

## 2. Objetivos

- Compreender o gargalo sequencial das RNNs e a contribuição da autoatenção para a paralelização do processamento.
- Investigar o funcionamento de Query, Key e Value, a tokenização BPE, os embeddings, o pré-treinamento, o SFT e as técnicas de alinhamento RLHF e DPO.
- Executar localmente um LLM quantizado no formato GGUF, sem depender de um serviço externo de inferência.
- Implementar comunicação HTTP entre Python e Ollama, com streaming de respostas.
- Permitir o controle dinâmico de `temperature`, `top_p` e `num_predict`.
- Registrar as respostas em TXT e as métricas em JSON, preservando as evidências originais.
- Comparar criticamente os resultados de uma mesma tarefa de programação com diferentes temperaturas.

## 3. Ambiente experimental

As especificações abaixo correspondem ao ambiente utilizado nos experimentos; não constituem requisitos mínimos universais.

| Componente | Configuração utilizada |
| --- | --- |
| Sistema operacional | Windows |
| Processador | AMD Ryzen 5 5600X (6 núcleos, 12 threads) |
| Memória RAM | 16 GB |
| GPU | NVIDIA GeForce RTX 4060 Ti |
| VRAM | 8 GB |
| Python | 3.12.3 |
| Ollama | 0.40.18 (versão registrada no ambiente) |
| Requests | 2.34.2 |
| Editor | Visual Studio Code |
| Ambiente virtual | `.venv` |

### 3.1. Modelo de linguagem

| Propriedade | Especificação observada |
| --- | --- |
| Identificador | `qwen2.5-coder:7b` |
| Arquitetura | `qwen2` |
| Parâmetros | 7,6 bilhões |
| Formato | GGUF |
| Quantização | `Q4_K_M` |
| Contexto máximo informado | 32.768 tokens |
| Contexto ativo observado | 4.096 tokens |
| Dimensão dos embeddings | 3.584 |
| Tamanho carregado observado | 4,8 GB |
| Processamento observado em `ollama ps` | 100% GPU |
| Licença informada | Apache 2.0 |

A quantização reduz os requisitos de memória e armazenamento do modelo, favorecendo a execução local. Os valores de contexto ativo, ocupação e processamento correspondem às observações do ambiente experimental e podem variar em outras configurações.

## 4. Organização do projeto

Estrutura recomendada para a organização final do repositório. A pasta `docs/` e o nome padronizado do PDF são propostas de organização; o versionamento ainda não foi realizado nesta etapa.

```text
Trabalho3Etapa/
├── main.py
├── Exemplo Script Python.py
├── requirements.txt
├── README.md
├── .gitignore
├── resultados/
│   ├── resposta_<identificador>.txt
│   └── metricas_<identificador>.json
└── docs/
    ├── relatorio.pdf
    ├── main.tex
    ├── sbc-template.bib
    ├── sbc-template.sty
    └── sbc.bst
```

- `main.py`: aplicação Python final, desenvolvida e validada localmente.
- `Exemplo Script Python.py`: script de referência fornecido pelo professor, preservado separadamente caso seja incluído no repositório.
- `requirements.txt`: dependências versionadas do ambiente.
- `resultados/`: respostas originais e métricas das execuções concluídas.
- `docs/`: relatório acadêmico aprovado e, se disponibilizados, arquivos-fonte do Overleaf.
- `.venv/`: ambiente virtual local, que não deve ser versionado.

## 5. Instalação e preparação do ambiente

Os comandos a seguir utilizam PowerShell no Windows, a partir da raiz do projeto. Para reprodução, recomenda-se utilizar as versões registradas acima. A instalação inicial das ferramentas, dependências e do modelo pode exigir acesso à internet.

### 5.1. Verificar as ferramentas

```powershell
py --version
ollama --version
```

Caso o Ollama ainda não esteja instalado, consulte <https://ollama.com/download>. O serviço local deve estar em execução antes de utilizar a aplicação.

### 5.2. Baixar e inspecionar o modelo

```powershell
ollama pull qwen2.5-coder:7b
ollama list
ollama show qwen2.5-coder:7b
```

Para consultar os metadados pela API local:

```powershell
Invoke-RestMethod -Method Post `
    -Uri 'http://localhost:11434/api/show' `
    -ContentType 'application/json' `
    -Body (@{model='qwen2.5-coder:7b'} | ConvertTo-Json)
```

A inspeção realizada durante o desenvolvimento confirmou o formato GGUF e a quantização `Q4_K_M`.

### 5.3. Testar a inferência local

```powershell
ollama run qwen2.5-coder:7b "Escreva um algoritmo de ordenação Bubble Sort em C bem documentado."
```

Para verificar o modelo carregado, em outro terminal enquanto ele estiver ativo:

```powershell
ollama ps
```

Durante o desenvolvimento, o autor confirmou a realização de um teste de inferência com a conexão à internet desativada. Para reproduzir essa verificação, baixe previamente o modelo, mantenha o serviço Ollama em execução, desconecte a internet e repita o comando de inferência.

### 5.4. Criar e ativar o ambiente virtual

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Confirme a versão do Python e o interpretador utilizado:

```powershell
py -c "import sys; print(sys.version); print(sys.executable)"
```

O interpretador deve apontar para a pasta `.venv` do projeto. Se houver múltiplas versões de Python instaladas, selecione o Python 3.12 ao criar o ambiente para reproduzir a configuração registrada.

### 5.5. Instalar as dependências

Para reproduzir o projeto final, utilize:

```powershell
py -m pip install -r requirements.txt
py -c "import requests; print(requests.__version__)"
```

Durante a construção inicial, a biblioteca Requests foi instalada e as versões foram registradas com:

```powershell
py -m pip install requests
py -m pip freeze > requirements.txt
```

Dependências registradas durante o desenvolvimento:

```text
certifi==2026.11.20
charset-normalizer==3.5.3
idna==3.20
requests==2.34.2
urllib3==2.8.0
```

Na reprodução, dê preferência ao `requirements.txt` original. Não é necessário executar novamente o comando `pip freeze` se o objetivo for preservar o ambiente versionado.

### 5.6. Verificar a comunicação HTTP

A aplicação utiliza o endpoint:

```text
http://localhost:11434/api/generate
```

Exemplo de verificação independente, equivalente ao teste inicial de comunicação:

```powershell
py -c "import requests; r=requests.post('http://localhost:11434/api/generate', json={'model':'qwen2.5-coder:7b','prompt':'Quanto é 2 + 2? Responda apenas o resultado.','stream':False}, timeout=120); print(r.status_code); r.raise_for_status(); print(r.json()['response'])"
```

O teste realizado durante a configuração retornou HTTP 200 e a resposta `4`.

Se o serviço não estiver ativo, abra o Ollama ou, em um terminal separado, execute `ollama serve`. Não inicie uma segunda instância caso o serviço já esteja utilizando a porta 11434.

## 6. Execução da aplicação

Com o ambiente virtual ativo e o Ollama em execução:

```powershell
py .\main.py
```

A aplicação solicita quatro entradas, nesta ordem:

1. Prompt — instrução textual não vazia.
2. Temperatura — número entre 0.0 e 2.0.
3. `top_p` — número entre 0.0 e 1.0.
4. `num_predict` — número inteiro positivo.

Exemplo de valores a serem digitados quando solicitados:

```text
Escreva um algoritmo de ordenação Bubble Sort em C bem documentado.
0.9
0.9
1500
```

O resultado é exibido progressivamente no terminal. Após a conclusão da geração, a aplicação salva a resposta e as métricas em arquivos separados na pasta `resultados/`.

O script envia uma requisição HTTP POST com o modelo, o prompt, as opções de inferência e `stream=True`. Os fragmentos JSON recebidos são processados à medida que chegam, acumulando o conteúdo textual até a conclusão da geração.

### 6.1. Hiperparâmetros

| Parâmetro | Finalidade |
| --- | --- |
| `temperature` | Altera a concentração da distribuição utilizada na seleção de tokens. Temperatura zero é uma configuração especial de seleção, não uma garantia de veracidade ou de reprodutibilidade integral. |
| `top_p` | Limita o conjunto de candidatos por probabilidade acumulada, conforme a técnica de Nucleus Sampling. |
| `num_predict` | Define o limite de tokens de saída. Um limite baixo pode interromper uma resposta antes de sua conclusão. |
| `stream` | Permite receber fragmentos da resposta progressivamente. Na aplicação, permanece habilitado. |

### 6.2. Arquivos gerados

Cada execução concluída recebe um identificador temporal no formato `AAAAMMDD_HHMMSS_microssegundos`:

```text
resultados/resposta_<identificador>.txt
resultados/metricas_<identificador>.json
```

O TXT contém o conteúdo produzido pelo modelo, em UTF-8. O JSON registra, entre outros dados:

- data da execução, modelo e prompt;
- temperatura, `top_p` e `num_predict`;
- tokens de entrada e de saída;
- duração total e duração da geração, em segundos;
- velocidade de geração, em tokens por segundo;
- motivo de finalização e caminho do TXT correspondente.

A velocidade de geração é calculada dividindo `eval_count` pela duração de geração (`eval_duration`, convertida de nanossegundos para segundos). Ela não corresponde necessariamente ao número de tokens dividido pelo tempo total da requisição.

O motivo `stop` indica encerramento reportado pela API sem atingimento do limite de geração; não garante, por si só, a correção ou completude semântica da resposta.

Para visualizar os resultados:

```powershell
Get-ChildItem .\resultados
Get-Content .\resultados\resposta_20261126_231652_566165.txt -Encoding UTF8
Get-Content .\resultados\metricas_20261126_231652_566165.json -Encoding UTF8
```

## 7. Histórico do desenvolvimento e das validações

| Etapa | Trabalho realizado |
| --- | --- |
| 1. Planejamento | Leitura do enunciado, definição das etapas, dos requisitos e dos critérios de avaliação. |
| 2. Fundamentação teórica | Estudo e aprovação dos quatro tópicos teóricos, incluindo as equações de atenção. |
| 3. Ambiente | Instalação/configuração do Ollama, download do modelo, verificação do GGUF, uso da GPU, teste HTTP e ambiente virtual Python. A inferência desconectada foi confirmada pelo autor. |
| 4. Aplicação | Teste do script do professor, expansão incremental dos parâmetros, streaming, persistência TXT/JSON, validação de entradas e tratamento de exceções. |
| 5. Experimentação | Três temperaturas principais e uma repetição complementar, mantendo os parâmetros informados constantes. |
| 6. Análise | Comparação quantitativa e inspeção estática dos códigos C, com identificação de inconsistências e limitações. |
| 7. Documentação | Relatório no Overleaf, revisão SBC, nove referências, exemplos de código e aprovação do PDF de 17 páginas; elaboração deste README. |
| 8. Auditoria dos entregáveis | Pendente de organização e conferência do pacote final e do versionamento. |

### 7.1. Evolução do script

O desenvolvimento partiu do exemplo do professor, copiado para `main.py` no ambiente local. Foram incorporados progressivamente:

- leitura dinâmica do prompt e da temperatura;
- controle de `top_p` e `num_predict`;
- validação das entradas e nova solicitação em caso de erro;
- criação automática da pasta de resultados;
- salvamento da resposta em TXT, com identificação temporal;
- registro separado de métricas em JSON;
- tratamento de falhas HTTP, conexão, tempo limite, JSON inválido, acesso a arquivos, interrupção pelo usuário e término incompleto do streaming.

O script inicial, limitado a 300 tokens, apresentou uma resposta interrompida. Um teste posterior com limite de 1500 tokens gerou 1007 tokens e apresentou uma resposta aparentemente concluída. A execução integrada após a correção de entradas inválidas gerou 734 tokens, com duração total de 34,93 s e velocidade de 29,39 tokens/s, além de confirmar o salvamento dos arquivos.

Esses testes de desenvolvimento não fazem parte das quatro execuções comparadas na seção 8.

### 7.2. Testes negativos

| ID | Verificação | Entrada/condição | Resultado registrado |
| --- | --- | --- | --- |
| CT-01 | Prompt vazio | Enter | Aprovado |
| CT-02 | Temperatura negativa | `-1` | Aprovado |
| CT-03 | Top-P fora do intervalo | `2` | Aprovado |
| CT-04 | Limite de tokens não numérico | `abc` | Aprovado |
| CT-05 | Nova solicitação de entrada | Correção do valor | Aprovado |
| CT-06 | Ausência de traceback durante a validação | Entrada inválida | Aprovado |
| CT-07 | Geração após correção | Entradas válidas | Aprovado |

As sete verificações foram aprovadas no teste de entradas. Os tratamentos de falhas de comunicação, tempo limite e interrupção do fluxo foram implementados, mas não foram submetidos a testes específicos de falha. Os códigos C produzidos pelo modelo também não foram compilados ou executados nesta investigação.

## 8. Experimentos com temperatura

### 8.1. Configuração

**Modelo:** `qwen2.5-coder:7b`  
**Prompt idêntico:** `Escreva um algoritmo de ordenação Bubble Sort em C bem documentado.`

| Cenário | Temperatura | `top_p` | `num_predict` |
| --- | ---: | ---: | ---: |
| A — original | 0.0 | 0.9 | 1500 |
| A — repetição complementar | 0.0 | 0.9 | 1500 |
| B — intermediária | 0.9 | 0.9 | 1500 |
| C — elevada | 1.5 | 0.9 | 1500 |

Para reproduzir, execute `py .\main.py` separadamente para cada configuração, mantendo o prompt e os demais parâmetros indicados. Novas execuções gerarão arquivos próprios e poderão apresentar resultados diferentes dos registrados.

### 8.2. Evidências originais

Todos os arquivos a seguir pertencem à pasta `resultados/`. Os identificadores permitem relacionar cada resposta às respectivas métricas.

| Cenário | Resposta TXT | Métricas JSON |
| --- | --- | --- |
| A | `resposta_20261126_231652_566165.txt` | `metricas_20261126_231652_566165.json` |
| A (repetição) | `resposta_20261126_232403_503713.txt` | `metricas_20261126_232403_503713.json` |
| B | `resposta_20261126_232545_955484.txt` | `metricas_20261126_232545_955484.json` |
| C | `resposta_20261126_232714_343142.txt` | `metricas_20261126_232714_343142.json` |

As respostas originais não devem ser corrigidas, substituídas ou sobrescritas. Outras execuções de desenvolvimento devem ser preservadas separadamente da comparação principal; a execução adicional de identificador `20261126_232045_507655` não foi analisada na comparação consolidada.

### 8.3. Resultados quantitativos

| Métrica | A | A (repetição) | B | C |
| --- | ---: | ---: | ---: | ---: |
| Temperatura | 0,0 | 0,0 | 0,9 | 1,5 |
| Tokens gerados | 794 | 742 | 810 | 612 |
| Tempo total (s) | 41,93 | 31,74 | 33,57 | 21,57 |
| Velocidade (tokens/s) | 24,07 | 23,43 | 24,18 | 28,46 |
| Finalização | `stop` | `stop` | `stop` | `stop` |

Fonte: resultados experimentais registrados em 26/11/2026 e consolidados no relatório acadêmico aprovado.

### 8.4. Resultados qualitativos

| Critério (inspeção estática) | A | A (repetição) | B | C |
| --- | --- | --- | --- | --- |
| Sintaxe adequada | Sim | Sim | Sim | Sim |
| Correção lógica | Sim | Sim | Sim | Sim |
| Documentação | Adequada | Adequada | Estruturada | Adequada |
| Interrupção antecipada | Não | Não | Sim | Não |
| Precisão da complexidade informada | Incorreta | Incorreta | Correta | Não informada |
| Variável não utilizada | Não | Não | Não | Sim |
| Colapso sintático identificado | Não | Não | Não | Não |
| Compilação e execução testadas | Não | Não | Não | Não |

### 8.5. Complexidade dos algoritmos gerados

| Complexidade | A | A (repetição) | B | C |
| --- | --- | --- | --- | --- |
| Melhor caso | Θ(n²) | Θ(n²) | Θ(n) | Θ(n²) |
| Caso médio | Θ(n²) | Θ(n²) | Θ(n²) | Θ(n²) |
| Pior caso | Θ(n²) | Θ(n²) | Θ(n²) | Θ(n²) |
| Espaço auxiliar | O(1) | O(1) | O(1) | O(1) |

**Cenário A:** ambas as respostas atribuíram complexidade O(n) ao melhor caso, embora o código não possuísse interrupção antecipada. Os laços realizam todas as comparações previstas, inclusive para um vetor previamente ordenado.

**Cenário B:** a implementação utiliza a variável booleana `swapped` e a condição `if (!swapped) break;`, permitindo terminar a ordenação quando nenhuma troca ocorre em uma passada. A análise de complexidade fornecida pelo modelo correspondeu ao código.

**Cenário C:** o modelo produziu uma implementação convencional, com uma variável não utilizada e pequenas imprecisões nos comentários. Não foi identificado colapso sintático na resposta analisada. O modelo não apresentou análise de complexidade.

Para um vetor ordenado de 100 elementos, as implementações convencionais realizariam 4950 comparações, enquanto o cenário B realizaria 99. Esses números são derivados matematicamente da estrutura dos algoritmos e não constituem medições de execução dos códigos C.

## 9. Discussão e conclusão

No conjunto de respostas analisado, o cenário B (temperatura 0,9) apresentou o melhor equilíbrio entre correção conceitual, eficiência algorítmica e documentação. As duas execuções com temperatura zero apresentaram a mesma inconsistência de complexidade e diferenças textuais entre si. A execução com temperatura elevada não apresentou o colapso sintático que poderia ser esperado nessa configuração.

O cenário C apresentou o menor tempo total e a maior velocidade de geração observados. Entretanto, essas diferenças não podem ser atribuídas exclusivamente à temperatura.

Os resultados demonstram que uma temperatura baixa não garante precisão técnica e que uma temperatura elevada não implica necessariamente a geração de respostas incorretas. A avaliação crítica do conteúdo gerado permanece indispensável.

### 9.1. Limitações

- Utilização de um único modelo e um único prompt técnico.
- Número reduzido e não balanceado de execuções por cenário.
- Ausência de controle explícito da semente aleatória (`seed`) e de todos os fatores de inferência.
- Possível influência do carregamento do modelo e das condições computacionais nas métricas.
- Avaliação dos códigos C exclusivamente por inspeção estática.
- Ausência de testes específicos de falhas de comunicação e streaming.
- Controle dinâmico de `top_p` validado funcionalmente, mas sem investigação isolada de seu efeito sobre a qualidade das respostas na comparação principal.

As conclusões são específicas ao ambiente e às execuções observadas. Não estabelecem uma temperatura universalmente superior nem garantem reprodutibilidade textual integral.

## 10. Relatório acadêmico e referências

Título do relatório: **Dos Modelos Recorrentes aos Grandes Modelos de Linguagem: Fundamentação Teórica e Experimentação de Inferência Local com Ollama**.

A versão acadêmica aprovada contém 17 páginas, nove referências bibliográficas, nove tabelas, sete equações, um gráfico e dois trechos de código comparativos. O documento foi elaborado no Overleaf conforme o template SBC e contém declaração de uso de inteligência artificial. A organização do PDF e de seus fontes no repositório será realizada na próxima etapa.

Referências utilizadas no relatório:

1. Goodfellow, Bengio e Courville (2016). *Deep Learning*. MIT Press. <https://www.deeplearningbook.org/>
2. Vaswani et al. (2017). *Attention Is All You Need*. NeurIPS.
3. Sennrich, Haddow e Birch (2016). *Neural Machine Translation of Rare Words with Subword Units*. ACL.
4. Brown et al. (2020). *Language Models Are Few-Shot Learners*. NeurIPS.
5. Bender et al. (2021). *On the Dangers of Stochastic Parrots: Can Language Models Be Too Big?* FAccT.
6. Ouyang et al. (2022). *Training Language Models to Follow Instructions with Human Feedback*. NeurIPS.
7. Rafailov et al. (2023). *Direct Preference Optimization: Your Language Model Is Secretly a Reward Model*. NeurIPS.
8. Holtzman et al. (2020). *The Curious Case of Neural Text Degeneration*. ICLR. <https://arxiv.org/abs/1904.09751>
9. Ollama. *Ollama API Documentation: Generate a response*. Documentação sem data de publicação informada, consultada em 27/11/2026. <https://docs.ollama.com/api/generate>

Os registros bibliográficos completos estão no arquivo `sbc-template.bib` do relatório.

## 11. Declaração de utilização de inteligência artificial

O ChatGPT foi utilizado como ferramenta de apoio à compreensão dos conceitos, à identificação de referências, à estruturação e revisão da redação, ao desenvolvimento incremental do script Python e à análise dos resultados. Este README também foi elaborado com apoio do ChatGPT a partir das etapas realizadas e dos resultados registrados.

As respostas analisadas foram geradas pelo Qwen2.5-Coder:7b, executado localmente no Ollama. A configuração do ambiente, a execução dos comandos e experimentos, a coleta das métricas e a validação das etapas foram realizadas pelo autor, com acompanhamento da ferramenta de inteligência artificial.