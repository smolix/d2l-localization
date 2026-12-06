<!--en:b3547dfe-->
# Funções e Classes Utilitárias

<!--en:716ee7e7-->
Esta seção contém as implementações das funções e classes utilitárias usadas neste livro. Uma célula marcada com `#@save` é copiada para o pacote `d2l`, de modo que qualquer seção pode chamar suas funções como `d2l.plot`, `d2l.set_figsize` e assim por diante.

<!--en:d31c7403-->
## Utilitários de Hiperparâmetros

<!--en:2152a294-->
## Progresso e Gráficos

<!--en:b4b4870b-->
A maioria dos gráficos deste livro vem de `d2l.plot`, que traça uma ou mais curvas em um mesmo conjunto de eixos. A primeira célula define o formato e o tamanho de uma figura (`use_svg_display`, `set_figsize`) e os rótulos, intervalos e escalas de seus eixos (`set_axes`). Em um eixo logarítmico, `set_log_ticks` rotula todas as marcações principais em um único formato.

<!--en:eecf68ce-->
A maior parte do código de `plot` coloca suas entradas na forma de uma lista de curvas.

<!--en:99808721-->
O `ProgressBoard` da :numref:`sec_oo-design` desenha na própria thread chamadora. `show` renderiza todas as curvas em uma nova figura e substitui o quadro anterior do mesmo painel na saída do notebook. Na compilação sem interface gráfica (headless) do livro, apenas a chamada final é renderizada, de modo que um notebook executado registra uma única figura por painel. As perdas ficam no eixo esquerdo e as acurácias em um segundo eixo à direita; nesse caso, a legenda move-se para cima do gráfico para não encobrir nenhum dos conjuntos de curvas. Os pontos de validação — e qualquer curva que tenha um único ponto — são marcados com pontos, para que uma execução de uma única época continue visível.

<!--en:f857136c-->
`show_trace_2d` desenha as iteradas de uma regra de atualização bidimensional, tais como `d2l.train_2d` da :numref:`sec_gd` as retorna, sobre as curvas de nível da função objetivo `f`. A janela cobre o ponto inicial $(-5, -2)$ e o mínimo na origem, alargando-se para acomodar a trajetória. Ambos os eixos compartilham uma mesma escala, a menos que a trajetória tenha divergido ao longo de um deles.

<!--en:5d93bf09-->
`plot_intervals` desenha estimativas com seus intervalos, como acurácias com barras de bootstrap. `series` mapeia um rótulo para três sequências do mesmo comprimento de `x`: as estimativas e os extremos inferior e superior de seus intervalos; um `nan` omite o ponto correspondente. Com `kind='errorbar'`, cada estimativa é um marcador com uma barra, e as séries ficam lado a lado em cada `x` para que nenhuma barra esconda outra; com `kind='band'`, cada série é uma linha com uma faixa sombreada. `x` contém números ou nomes de categorias. `reference` desenha uma linha horizontal tracejada, como a acurácia ao acaso ou zero, e `xscale` aceita `'linear'`, `'log'` ou `'log2'`. A série $i$ é desenhada na cor `Ci`, e a função retorna os eixos para que quem a chama possa adicionar linhas correspondentes. `marks` acrescenta mais pontos às séries, como um segundo estimador: mapeia um nome para um formato do matplotlib (`'--'`, `'D'`) e, por rótulo de série, os pontos `(xs, ys)`, desenhados na cor da série e listados uma única vez na legenda, em preto.

<!--en:8c7c700c-->
## Utilitários de Aprendizado por Reforço

<!--en:699fc9ea-->
`run_seeds` executa um gerador de treinamento uma vez por semente e empilha as curvas produzidas em um único array de forma (semente, passo, ...), a entrada esperada por `plot_curves`. Agentes fora da política (off-policy) registram resultados uma vez por episódio, e diferentes sementes concluem números diferentes de episódios; `on_grid` coloca esses registros por episódio em uma grade comum de passos do ambiente, para que eles também possam ser empilhados e traçados.

<!--en:896c846c-->
As implementações em JAX dos agentes de aprendizado por reforço agem sobre um estado por vez e atualizam em lotes cujo comprimento muda de um lote para o seguinte. O código compilado é indexado pela estrutura da rede, pelas formas de suas entradas e pelo otimizador; por isso, três funções auxiliares mantêm pequeno o número de compilações. `forward_np` compila uma única passagem direta por estrutura de rede e lê os parâmetros correntes da rede a cada chamada, de modo que os passos do otimizador não exigem recompilação. `_pad` e `_bucket` preenchem um lote até a próxima potência de dois (pelo menos 64 linhas), reutilizando uma atualização compilada entre lotes de diferentes comprimentos; `padded` preenche juntos vários arrays de um mesmo lote e adiciona uma máscara que marca as linhas reais, para que uma atualização possa excluir o preenchimento de suas médias. `shared_adam` mantém um `optax.adam` por taxa de aprendizado, de modo que agentes criados com a mesma taxa de aprendizado compartilham suas atualizações compiladas, e `plain_sgd` faz o mesmo para o SGD simples, que alguns experimentos usam no lugar do Adam.

<!--en:5c6c9a8f-->
## Redes de Características para Pontuação de Imagens

<!--en:614c641d-->
Os capítulos sobre modelos geradores avaliam imagens nas características de um pequeno classificador de CIFAR-10 (:numref:`sec_dcgan`). `load_cifar10_arrays` retorna as imagens de treinamento e de teste do CIFAR-10, reescaladas para $[-1, 1]$, com seus rótulos. `FeatureCNN` é um classificador de três blocos convolucionais, cada um com normalização em lote, ReLU e pooling máximo de $2 \times 2$, seguidos por pooling médio global e uma cabeça linear; seu método `features` retorna as características agregadas por pooling, e seu argumento `resolution` define o tamanho para o qual ele primeiro redimensiona suas entradas, aplicando um filtro passa-baixas quando as reduz. `train_feature_cnn` treina essa rede com o Adam sob um escalonamento de taxa de aprendizado de ciclo único (one-cycle) com espelhamentos horizontais aleatórios e, opcionalmente, deslocamentos aleatórios.

<!--en:65ea0bc6-->
## Utilitários de Treinamento

<!--en:5cefc575-->
As funções auxiliares legadas a seguir são mantidas para compatibilidade retroativa:

<!--en:6d02b03e-->
`show_heatmaps` desenha matrizes como grades de células coloridas, um painel por matriz. Seu argumento tem a forma (linhas de painéis, colunas de painéis, altura, largura). Por padrão, todos os painéis compartilham uma mesma escala de cores e uma única barra de cores; `cbar='each'` dá a cada painel sua própria escala e barra de cores, e `cbar=False` não desenha nenhuma. As marcações indicam linhas e colunas inteiras, e `xticklabels` e `yticklabels` dão nomes a elas, por exemplo, por token. Essa função exibe a matriz de confusão da :numref:`sec_softmax_scratch` e os pesos de atenção do :numref:`chap_attention`.

<!--en:8ef60936-->
## Utilitários de Sequências e Atenção

<!--en:d129838e-->
### Gradientes de Embedding para Vocabulários Pequenos

<!--en:1ef3045b-->
O gradiente de uma consulta de embedding soma o gradiente de cada posição à linha correspondente ao token daquela posição, e o XLA executa essas adições com operações atômicas. Em um minilote de texto, milhares de posições contêm os mesmos poucos tokens frequentes, como os bytes de um espaço e de `e`. Suas adições à mesma linha aguardam umas pelas outras e, em uma GPU, a soma pode levar dezenas de vezes mais tempo do que para tokens aleatórios. Para vocabulários de até 1024 tokens, `Embed` calcula a mesma soma como um único produto matricial das linhas one-hot dos tokens pelos gradientes. Nos demais casos, trata-se de um `nnx.Embed`, e os modelos em JAX do livro o utilizam para suas tabelas de tokens.

<!--en:d06b6a5e-->
## Uma Nota sobre a Cobertura de Frameworks

<!--en:f2d42956-->
As funções auxiliares legadas desta seção (`train_ch6`, `train_seq2seq`, `predict_seq2seq`, `MaskedSoftmaxCELoss`) são mantidas por paridade com a implementação original do D2L, anterior à classe unificada `d2l.Trainer` introduzida nesta edição. Elas não são fornecidas para JAX. Se você estiver lendo a aba JAX, os capítulos correspondentes usam `d2l.Trainer.fit(model, data)` de ponta a ponta; a lógica correspondente por lote é implementada em `Trainer.fit_epoch` e nas extensões `@d2l.add_to_class` definidas junto a ela. `evaluate_accuracy` existe nos quatro frameworks: PyTorch e JAX definem `evaluate_accuracy(model, batches)` na :numref:`sec_test_models`, e as abas MXNet e TensorFlow mantêm a versão legada `evaluate_accuracy(net, data_iter)` acima.

<!--en:756f8ff0-->
[Discussões](https://d2l.discourse.group/t/36849)

<!--en:7d8a4697-->
Funções e Classes Utilitárias: A Estrutura Interna do Pacote `d2l`<br>**HyperParameters · plot e ProgressBoard · faixas de incerteza · agregação de sementes em RL e bucketing JIT no JAX · FeatureCNN · Embed com custom_vjp**

<!--en:ac41e0bf-->
::: {.slide title="Por Que a Biblioteca d2l Existe e Como Ela É Construída"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:ec2b78d6-->
- **Zero mágica oculta:** cada função auxiliar em `d2l` (`plot`, `ProgressBoard`, `Trainer`, `FeatureCNN`, `Embed`) é definida em uma célula executável de notebook marcada com `#@save`.

<!--en:12f8cbb3-->
- **Extração automática (`make lib`):** gera `d2l/torch.py`, `d2l/jax.py`, `d2l/tensorflow.py` e `d2l/mxnet.py` diretamente a partir dos arquivos-fonte dos capítulos.

<!--en:b8f09b09-->
- **Utilitários ativos vs. legados:** a §{sec_utils} reúne os principais utilitários de gráficos, RL e visão em PyTorch/JAX ao lado de laços legados de MXNet/TF (`train_ch6`).

<!--en:5b76091b-->
::: {.slide title="Introspecção Automática de Construtores: HyperParameters"}

<!--en:c834f204-->
[Mecânica da Classe Base]{.kicker}

<!--en:ba9c4cc4-->
Cada `d2l.Module`, `d2l.DataModule` e `d2l.Trainer` herda de `d2l.HyperParameters` para que subclasses vinculem argumentos do construtor sem código repetitivo do tipo `self.x = x`:

<!--en:82a4415a-->
- **Inspeção do quadro de pilha (`inspect.currentframe().f_back`):**
  - lê o dicionário de variáveis locais do `__init__` chamador via `inspect.getargvalues(frame)`.
  - filtra `'self'`, nomes privados iniciados por `'_'` e quaisquer nomes listados em `ignore`.
  - armazena o dicionário limpo em `self.hparams` e vincula cada chave como atributo de instância via `setattr(self, k, v)`.

<!--en:229da384-->
::: {.slide title="Gráficos com Qualidade de Publicação: d2l.plot e Formatação de Eixos Logarítmicos"}

<!--en:d365bbe0-->
[Primitivas de Visualização]{.kicker}

<!--en:e38d1696-->
- **Normalização flexível de curvas (`d2l.plot`):** transmite um `X` compartilhado sobre múltiplas curvas `Y`, infere eixos x de índices quando `Y is None` e estende automaticamente os 4 formatos padrão de linha por `C0`–`C9` para 5+ curvas.

<!--en:8da75a69-->
- **Marcações logarítmicas em faixa estreita (`set_log_ticks`):** posiciona marcações principais em **$1, 2, 5$ por década** sempre que $\text{hi} < 100 \cdot \text{lo}$, para que eixos logarítmicos estreitos nunca colapsem em um único rótulo.

<!--en:5a8c1cba-->
::: {.slide title="Curvas Transmitidas ao Vivo: ProgressBoard.show e _plot"}

<!--en:df56dac6-->
[Telemetria de Treinamento]{.kicker}

<!--en:f7e294a5-->
- **Perda e acurácia em duplo eixo (`_plot`):** traça as perdas no eixo esquerdo (`ax`) e qualquer série terminada em `'acc'` em um eixo direito secundário (`ax.twinx()`) com legenda superior compartilhada.

<!--en:b2003c72-->
- **Marcadores de ponto único e controle de build (`show`):** desenha `marker='o'` em séries de 1 ponto ou `val_*` e pula redesenhos intermediários quando `D2L_NB_CAPTURE=1`, para que a compilação do livro armazene apenas o quadro final.

<!--en:1143ae47-->
::: {.slide title="Trajetórias de Otimização 2D e Grades de Imagens/Mapas de Calor" only="pytorch,jax"}

<!--en:e3a4d4a8-->
[Visualização Espacial]{.kicker}

<!--en:2f14ccf6-->
- **`show_trace_2d(f, results)`:** avalia `f` em uma grade de curvas de nível $100 \times 100$ alargada automaticamente com proporção igual (`set_aspect('equal')`) para que os gradientes apareçam ortogonais aos conjuntos de nível.

<!--en:f7f0b5bd-->
- **`show_images` e `show_heatmaps`:** converte tensores via `d2l.numpy` e fixa grades 4D de mapas de calor `(rows, cols, H, W)` em uma **escala de cores `Normalize(min, max)` compartilhada** e barra de cores única (`cbar=True`).

<!--en:c6e3e1d3-->
::: {.slide title="Gráficos de Incerteza Estatística: plot_intervals" only="pytorch"}

<!--en:23d58a44-->
[Barras e Faixas de Confiança]{.kicker}

<!--en:77b9e6e4-->
- **Verificação de continência e dois modos (`kind`):** verifica $\text{lo} \le \text{mean} \le \text{hi}$; renderiza envelopes translúcidos com `fill_between` (`kind='band'`) ou barras de erro deslocadas horizontalmente no espaço linear/log (`kind='errorbar'`).

<!--en:c44b361c-->
- **Baselines e estimadores secundários:** oferece suporte a linhas tracejadas `reference`, rótulos categóricos em x rotacionados automaticamente e sobreposições secundárias com `marks`.

<!--en:1b576db0-->
::: {.slide title="Visualização em RL e Agregação de Múltiplas Sementes" only="pytorch,jax"}

<!--en:53350ec9-->
[Utilitários dos Capítulos de RL]{.kicker}

<!--en:f17039da-->
- **Pipeline de múltiplas sementes (`run_seeds` $\to$ `on_grid` $\to$ `plot_curves`):** executa $K$ rodadas com sementes distintas, interpola episódios de comprimento variável sobre uma grade comum de passos com suavização causal e traça a **mediana entre sementes** com faixas **IQR (25–75%)** ou **mín–máx**.

<!--en:6dab85d5-->
- **Distribuições e mundos em grade:** `plot_hist` sobrepõe histogramas de retorno e `show_grid` renderiza mapas de calor de $V(s)$ com setas da ação gulosa $\pi(s)$.

<!--en:160241a2-->
::: {.slide title="Evitando Tempestades de Recompilação do XLA em RL com JAX" only="jax"}

<!--en:9626b84e-->
[Engenharia de JIT no JAX]{.kicker}

<!--en:2b0f28ac-->
- **Inferência em NumPy sem recompilação (`forward_np`):** divide `nnx.Module` em `(graph, tree)` uma única vez e lê as folhas ativas via `get_raw_value()` a cada passo.

<!--en:393009bd-->
- **Agrupamento de lotes em potências de dois (`_bucket`, `padded`):** preenche com zeros lotes de episódios variáveis até $\{64, 128, 256, 512, 1024\}$ com uma `mask` binária float32, de modo que **no máximo 5 kernels XLA** atendam a todos os comprimentos de lote $1\dots 1{,}024$.

<!--en:0280ddcc-->
::: {.slide title="FeatureCNN: Pontuação Perceptual de Imagens no CIFAR-10" only="pytorch,jax"}

<!--en:c4160b29-->
[Avaliação de Modelos Geradores]{.kicker}

<!--en:870baa3f-->
- **Conjunto de dados verificado na GPU (`load_cifar10_arrays`):** verifica somas de verificação SHA-1, reescala pixels para $[-1, 1]$ e coloca o CIFAR-10 diretamente na GPU no layout nativo de imagens do framework.

<!--en:331fb100-->
- **Características perceptuais de 128-D (`FeatureCNN`):** redimensiona entradas para $32 \times 32$ ao longo de 3 blocos Conv-BN-ReLU-MaxPool ($[32, 64, 128]$) e treina por 15 épocas com o Adam One-Cycle usando fluxos locais isolados de PRNG.

<!--en:f3935fd8-->
::: {.slide title="Gradientes de Embedding com VJP Personalizado para Vocabulários Pequenos" only="jax"}

<!--en:7b6efe39-->
[Correção de Contenção de Kernel na GPU]{.kicker}

<!--en:2b8f960b-->
- **O gargalo do scatter-add atômico:** em modelos de bytes/caracteres ($V \le 1{,}024$), milhares de tokens `' '` ou `'e'` disputam atomicamente a mesma linha de embedding durante `backward()`, tornando os gradientes $10\text{--}50\times$ mais lentos.

<!--en:02a0f8cf-->
- **VJP personalizado com GEMM one-hot (`d2l.Embed`):** para $V \le 1{,}024$, substitui adições esparsas atômicas por uma contração densa paralela nos Tensor Cores (`einsum`), recorrendo a `nnx.Embed` quando $V > 1{,}024$.

<!--en:243bd110-->
::: {.slide title="Cache de Dados, Mascaramento de Sequências e Paridade Legada"}

<!--en:d4ed1d1e-->
[E/S e Cobertura de Frameworks]{.kicker}

<!--en:bd9e0394-->
- **Cache atômico de conjuntos de dados com SHA-1 (`download_extract`):** transmite downloads para `tempfile.mkstemp`, verifica blocos SHA-1 de 1 MB contra `DATA_HUB`, substitui atomicamente via `os.replace` e grava um marcador `.extracted`.

<!--en:9a0bc8f2-->
- **Mascaramento e laços legados:** `sequence_mask` e `MaskedSoftmaxCELoss` zeram tokens de preenchimento, enquanto funções auxiliares legadas (`train_ch6`, `train_seq2seq`) preservam a compatibilidade com abas mais antigas de MXNet/TF.

<!--en:5e0c30b8-->
::: {.slide title="Teste de Conceitos: Estrutura Interna dos Utilitários d2l" only="jax"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:c15f1f46-->
Teste seu entendimento dos truques numéricos e de sistemas dentro de `d2l`:

<!--en:0c2f1323-->
1. Em `d2l.ProgressBoard.show()`, por que o método verifica `os.environ.get('D2L_NB_CAPTURE') == '1'` e pula a renderização sempre que `final=False`?

<!--en:7a4580ad-->
2. No aprendizado por reforço em JAX, um agente chama `d2l.padded(states, actions, rewards)` em três lotes consecutivos de episódios com comprimentos $n = 19$, $n = 47$ e $n = 58$. Quantas formas distintas de arrays preenchidos são produzidas, e por que a `mask` retornada deve ser passada para a função de perda?

<!--en:d0f6a0a6-->
3. Por que `d2l.Embed` volta do produto matricial one-hot para o `nnx.Embed` padrão com scatter-add quando o tamanho do vocabulário ultrapassa $1{,}024$?

<!--en:034be31e-->
::: {.slide title="Teste de Conceitos: Estrutura Interna dos Utilitários d2l (cont.)" only="jax"}

<!--en:929b7671-2-->
[Verifique Seu Entendimento]{.kicker}

<!--en:557b98b6-->
**Respostas:**

<!--en:80b52324-->
1. Durante execuções interativas de notebooks, `show(final=False)` atualiza a figura SVG ao vivo a cada poucos minilotes. Durante a compilação automatizada do livro (`D2L_NB_CAPTURE=1`), pular redesenhos intermediários evita executar o matplotlib centenas de vezes por época e garante que a saída salva do notebook armazene apenas **uma única figura final limpa por painel**.

<!--en:b4e1bc19-->
2. **Apenas 1 forma (`size = 64`).** Como `_bucket(n) = 1 << max(6, (n - 1).bit_length())` arredonda todo $n \in [1, 64]$ para $64$, o XLA compila o passo de atualização **uma única vez**. A `mask` binária (1 para linhas reais $0 \dots n-1$, 0 para linhas de preenchimento $n \dots 63$) garante que as linhas fictícias preenchidas com zeros não corrompam a média do lote nem a perda TD.

<!--en:3fc327ed-->
3. Materializar um tensor one-hot $\mathbf{O}$ de forma `(B, T, V)` custa $O(BTV)$ de memória e $O(BTVd)$ FLOPs: barato em $V = 256\text{--}1024$ (onde a contenção atômica é pior), mas proibitivo em $V = 32{,}000\text{--}128{,}000$ (onde as frequências dos tokens também ficam mais dispersas entre as linhas).

<!--en:6d3f6571-->
::: {.slide title="Teste de Conceitos: Estrutura Interna dos Utilitários d2l" except="jax"}

<!--en:929b7671-3-->
[Verifique Seu Entendimento]{.kicker}

<!--en:c15f1f46-2-->
Teste seu entendimento dos truques numéricos e de sistemas dentro de `d2l`:

<!--en:ea8bb0fd-->
Em `d2l.ProgressBoard.show()`, por que o método verifica `os.environ.get('D2L_NB_CAPTURE') == '1'` e pula a renderização sempre que `final=False`?

<!--en:b09bdd3e-->
**Resposta:** durante execuções interativas de notebooks, `show(final=False)` atualiza a figura SVG ao vivo a cada poucos minilotes. Durante a compilação automatizada do livro (`D2L_NB_CAPTURE=1`), pular redesenhos intermediários evita executar o matplotlib centenas de vezes por época e garante que a saída salva do notebook armazene apenas **uma única figura final limpa por painel**.

<!--en:9bf3fd5a-->
::: {.slide title="Resumo: Utilitários Principais na Seção §{num:sec_utils}"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:14d9315f-->
| Categoria | Símbolos principais (`d2l.*`) | Mecanismo principal de engenharia |

<!--en:292e2397-->
| **Introspecção** | `HyperParameters.save_hyperparameters` | Inspeciona o quadro de pilha chamador `f_back` para vincular argumentos de `__init__` em `self.hparams` |

<!--en:e830811c-->
| **Gráficos e eixos** | `plot`, `set_axes`, `set_log_ticks`, `ProgressBoard` | Saída em SVG, marcações logarítmicas $1,2,5$ em faixas estreitas, layout de duplo eixo perda/acurácia, filtragem de quadros no build |

<!--en:e3cb32ee-->
| **Espacial e intervalos** | `show_trace_2d`, `show_images`, `show_heatmaps`, `plot_intervals` | Normalização compartilhada de cores em mapas de calor, grades adaptativas de curvas de nível, barras e faixas de erro log/lineares lado a lado |

<!--en:7c6a2c5d-->
| **RL e JIT no JAX** | `run_seeds`, `on_grid`, `plot_curves`, `show_grid`, `forward_np`, `padded` | Faixas de mediana/IQR entre múltiplas sementes, setas de política em mundos em grade, bucketing de lotes em potências de dois para reuso no XLA |

<!--en:c6bbed7a-->
| **Visão e PLN** | `FeatureCNN`, `Embed`, `sequence_mask`, `download_extract` | Características perceptuais no CIFAR-10, passagem reversa de embedding one-hot com `@jax.custom_vjp`, cache atômico com SHA-1 |
