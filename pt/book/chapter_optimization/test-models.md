<!--en:dde63904-->
# Dois Modelos de Teste

<!--en:c7ed911c-->
Modelos analíticos como o vale quadrático bidimensional explicam como a curvatura e o ruído de gradiente governam regras simples de atualização, mas avaliar otimizadores modernos exige medições empíricas em redes neurais reais. Por que o AdamW supera o SGD por ampla margem em Transformers enquanto oferece uma vantagem muito menor em redes convolucionais? Responder a tais questões exige treinar modelos reais sob um protocolo experimental controlado.

<!--en:520d4aa5-->
Como execuções estocásticas de treinamento variam conforme inicializações aleatórias e sorteios de minilote, uma diferença entre duas configurações de otimizador só é significativa se exceder a variação entre execuções de uma única configuração. Esta seção define as duas arquiteturas de benchmark usadas ao longo do restante deste capítulo: o modelo de linguagem Transformer em nível de byte `TinyLM` ($470{,}784$ parâmetros) e o classificador convolucional `FashionCNN` ($421{,}642$ parâmetros), juntamente com nosso laço compartilhado de treinamento, o arcabouço de varredura de taxa de aprendizado, as medições de baseline do SGD e os limiares de significância.

<!--en:4bfce7ff-->
## O Modelo de Linguagem TinyLM

<!--en:92b2a721-->
`TinyLM` é um modelo de linguagem autorregressivo em nível de byte que prevê o próximo byte UTF-8 ($V = 256$) dada uma janela de contexto de $64$ bytes consecutivos (:numref:`sec_text-sequence`). Uma execução padrão de $2{,}000$ passos com minilotes de $64$ janelas processa $2{,}000 \times 64 \times 64 \approx 8.2 \times 10^6$ bytes-alvo. Para evitar repetir exemplos de treinamento (o que confundiria velocidade de otimização com memorização), treinamos no primeiro fragmento do WikiText-103 :cite:`Merity.Xiong.Bradbury.ea.2016` ($\sim 2.7 \times 10^8$ bytes UTF-8 de artigos da Wikipédia). Cada minilote de treinamento amostra $64$ janelas em deslocamentos aleatórios de bytes, de modo que uma execução de $2{,}000$ passos vê apenas $\sim 3\%$ do corpus e cada passo de treinamento avalia texto inédito. A perplexidade de validação é medida em janelas consecutivas não sobrepostas da partição de validação de $1.1 \times 10^6$ bytes.

<!--en:85b3351e-->
Instanciar `WikiText103(batch_size=64, num_steps=64)` baixa os fragmentos de treinamento e validação e decodifica os primeiros $300$ bytes do corpus:

<!--en:82de5a9a-->
### Arquitetura e Grupos de Parâmetros

<!--en:0e93031e-->
`TinyLM` é um Transformer somente decodificador de dois blocos (:numref:`chap_transformers`) com largura de embedding $d_{\text{model}} = 128$, $2$ cabeças de atenção causal e um MLP GELU de duas camadas com largura oculta $4 d_{\text{model}} = 512$ por bloco. Cada subcamada é precedida por LayerNorm (:numref:`subsec_layer-normalization-in-bn`) e envolvida em uma conexão residual, seguida por uma LayerNorm final e uma cabeça linear de saída que projeta para $256$ logits de bytes. As linhas de embedding são inicializadas a partir de $\mathcal{N}(0, 1)$, e todos os pesos e vieses lineares são sorteados uniformemente de $[-1/\sqrt{\text{fan-in}}, 1/\sqrt{\text{fan-in}}]$.

<!--en:1577e145-->
Para um otimizador, os $470{,}784$ parâmetros de `TinyLM` dividem-se em três grupos estruturais distintos que seções posteriores tratam de maneira diferente (por exemplo, para decaimento de pesos desacoplado na :numref:`sec_adamw` e ortogonalização de matrizes na :numref:`sec_muon`):

<!--en:aea00d9d-->
* **Embeddings ($9\%$):** tabelas de consulta (`token_emb`, `pos_emb`) cujas linhas recebem gradientes esparsos proporcionais à frequência dos tokens.

<!--en:f8920a74-->
* **Matrizes de pesos ($90\%$):** matrizes densas 2D de projeção (`qkv`, `proj`, as duas camadas do MLP por bloco e `head`).

<!--en:ab5bee45-->
* **Vetores 1D ($<1\%$):** vieses lineares e vetores de escala/deslocamento da LayerNorm.

<!--en:db57fa92-->
## O Classificador de Imagens FashionCNN

<!--en:7a6b8dd0-->
Como a classificação de otimizadores em Transformers difere acentuadamente daquela em redes convolucionais, nosso segundo benchmark é `FashionCNN`, um classificador para imagens $28 \times 28$ do Fashion-MNIST (:numref:`sec_fashion_mnist`). Dois estágios de convolução $3 \times 3$ + ReLU + max-pooling $2 \times 2$ ($32$ e $64$ canais) reduzem a resolução espacial para $64 \times 7 \times 7$, seguidos por duas camadas lineares ($3{,}136 \to 128 \to 10$). Todas as camadas utilizam inicialização uniforme $\pm 1/\sqrt{\text{fan-in}}$, totalizando $421{,}642$ parâmetros.

<!--en:3108b759-->
Verificamos com `d2l.num_params` que `FashionCNN` possui $421{,}642$ parâmetros treináveis:

<!--en:a1705428-->
Com tamanho de lote $256$, uma execução de $2{,}000$ passos realiza $\sim 8.5$ passagens sobre as $60{,}000$ imagens de treinamento do Fashion-MNIST, de modo que reportamos a acurácia de teste retida ao lado da perda de treinamento via `evaluate_accuracy`:

<!--en:b1886d7f-->
## Arcabouço de Treinamento e Auxiliares de Avaliação

<!--en:022079bf-->
Ambos os modelos mapeiam um minilote para logits e minimizam a perda média de entropia cruzada ao longo de um orçamento fixo de passos. A :numref:`tab_test-models-helpers` resume o laço de treinamento e os utilitários de avaliação salvos em `d2l`.

<!--en:0088b011-->
:Funções compartilhadas de treinamento e avaliação salvas em `d2l`.

<!--en:ef8bc5c6-->
| Função | Finalidade |

<!--en:5b24ab20-->
| `train_steps` | Treinar por `num_steps` passos (ou até `stop(step)` valer) e retornar as perdas de entropia cruzada por passo |

<!--en:0ef63dc5-->
| `lm_perplexity` | Calcular a perplexidade por token $\exp(\text{mean cross-entropy})$ sobre um iterador de lotes (:numref:`sec_language-model`) |

<!--en:6b82c432-->
| `evaluate_accuracy` | Calcular a acurácia de classificação sobre um iterador de lotes |

<!--en:bee000c7-->
| `final_loss` | Média das últimas $k=100$ perdas por passo (`inf` se divergiu) |

<!--en:45cbf257-->
| `smooth` | Média em blocos sobre janelas consecutivas de $k=25$ perdas para traçar gráficos |

<!--en:ac7179ca-->
| `steps_to_reach` | Primeiro passo em que a perda suavizada em $25$ passos cai até `target` (ou `None`) |

<!--en:f3b83a5f-->
| `lr_sweep` | Treinar a partir de pesos iniciais idênticos em uma lista de taxas de aprendizado e retornar curvas de perda e pontuações de avaliação |

<!--en:13fddbea-->
Implementamos primeiro `train_steps`, que minimiza a entropia cruzada média ao longo de `num_steps` minilotes (ignorando o rótulo de preenchimento `-100`) ou até que um predicado opcional `stop(step)` seja satisfeito:

<!--en:040ec40d-->
Em seguida, `lm_perplexity` avalia um modelo de linguagem em modo de inferência sobre um iterador de minilotes e retorna $\exp(\text{mean cross-entropy})$ por token:

<!--en:e22848ec-->
Para resumir e traçar históricos ruidosos de perda por passo, `final_loss` calcula a média das últimas $k = 100$ perdas por passo, `smooth` calcula médias em blocos de $25$ passos e `steps_to_reach` encontra o primeiro passo em que a perda suavizada atinge `target`:

<!--en:c563d9f3-->
Por fim, `lr_sweep` treina um novo modelo a partir da mesma `seed` aleatória para cada taxa de aprendizado em `lrs`, executando opcionalmente `evaluate(model)` a cada `every` passos:

<!--en:9c701936-->
## Execuções de Baseline do SGD em Minilote e Protocolo Experimental

<!--en:259b797c-->
Estabelecemos agora nosso baseline com o SGD em minilote de taxa constante ($2{,}000$ passos, sem momento nem decaimento de pesos). Em `TinyLM`, um modelo sem treinamento começa ligeiramente acima da entropia cruzada da distribuição uniforme $\ln 256 \approx 5.55$ nats/byte (em $\sim 5.71$ nats/byte devido à variância inicial dos logits; Exercício :exref:`ex_test-models-initial-loss`). Como marcos de referência no WikiText-103, uma tabela de frequências de unigramas de bytes atinge $\sim 3.2$ nats/byte e uma tabela de pares de bigramas de bytes atinge $\sim 2.5$ nats/byte (Exercício :exref:`ex_test-models-landmarks`). A :numref:`fig_opt_loss_landmarks` posiciona esses marcos em uma mesma escala; todas as perdas neste capítulo podem ser lidas em relação a ela.

<!--en:78c7f4d1-->
![Marcos de perda para modelagem de linguagem em nível de byte no WikiText-103. Cinza: o `TinyLM` sem treinamento e o palpite uniforme. Azul: tabelas de bytes de unigramas e bigramas. Laranja: `TinyLM` após $2{,}000$ passos do SGD, medido abaixo, e após as melhores execuções ajustadas mais adiante neste capítulo.](../img/mdl-opt-loss-landmarks.svg)

<!--en:494e346f-->
Definimos primeiro as funções fábrica do modelo e do SGD simples `make_lm`, `sgd` e `new_seed`:

<!--en:8eabc941-->
Executar `lr_sweep` em `TinyLM` sobre $\eta \in \{0.1, 0.5, 2.5\}$ e traçar as perdas por passo contra o baseline do palpite uniforme $\ln 256$ exibe os três regimes canônicos de taxa de aprendizado:

<!--en:6d311fc4-->
* **Alta demais ($\eta = 2.5$):** excede o limiar local de estabilidade $2/L$ após o primeiro passo e diverge para `inf` em até dez passos.

<!--en:181111b7-->
* **Baixa demais ($\eta = 0.1$):** desce de forma suave porém lenta, atingindo apenas $\sim 2.5$ nats/byte (nível de bigrama) no passo $2{,}000$.

<!--en:82af186b-->
* **Bem ajustada ($\eta = 0.5$):** sofre breves picos transitórios iniciais enquanto a rede atravessa regiões iniciais de alta curvatura, depois se recupera e atinge cerca de $2.1$ nats/byte.

<!--en:36867443-->
Na `FashionCNN`, o SGD simples em $\eta = 0.3$ atinge uma perda de treinamento de $\sim 0.22$ e uma acurácia de teste retida de $\sim 90\%$:

<!--en:1853090e-->
### Protocolo de Comparação e Limiares de Significância

<!--en:6343c31a-->
Seguindo o *Deep Learning Tuning Playbook* :cite:`Godbole.Dahl.Gilmer.ea.2023`, comparar dois otimizadores de forma justa exige tratar a taxa de aprendizado $\eta$ como um **hiperparâmetro incômodo** que deve ser varrido independentemente para cada método (`lr_sweep` sobre uma grade espaçada logaritmicamente a partir de pesos iniciais compartilhados), em vez de comparar dois otimizadores em uma taxa de aprendizado compartilhada arbitrária :cite:`Schmidt.Schneider.Hennig.2021`. Ao lado da perda mínima alcançada na melhor taxa de aprendizado de cada otimizador, acompanhamos sua **faixa utilizável de taxa de aprendizado** (pontos da grade que terminam a até $0.15$ nats do ótimo).

<!--en:30e270a5-->
Ao longo de $5$ sementes aleatórias independentes em uma taxa de aprendizado bem ajustada, a perda de treinamento nos últimos $100$ passos (`final_loss`) e a perda de validação de `TinyLM` variam em uma amplitude de $\sim 0.01\text{--}0.015$ nats, enquanto `FashionCNN` varia em $\sim 0.02$ na perda de treinamento e $\sim 1\%$ na acurácia de teste. Adotando uma margem conservadora de $3\times$ a amplitude, tratamos uma diferença em execução única como estatisticamente significativa apenas se ela exceder **$0.05$ nats** em `TinyLM` ou **$0.06$ na perda de treinamento ($3\%$ na acurácia de teste)** em `FashionCNN`; diferenças menores são tratadas como empates, a menos que confirmadas em múltiplas sementes.

<!--en:30ac03ff-->
## Resumo

<!--en:470421c0-->
Nossas comparações empíricas combinam dois benchmarks complementares de redes neurais: `TinyLM` ($470{,}784$ parâmetros: $90\%$ matrizes 2D de projeção, $9\%$ embeddings e $<1\%$ vetores 1D), que treina em regime de fluxo de passagem única sobre janelas aleatórias de $64$ bytes do WikiText-103 para que uma execução de $2{,}000$ passos avalie texto inédito a cada passo, e `FashionCNN` ($421{,}642$ parâmetros), que treina por $\sim 8.5$ épocas em minilotes de $256$ imagens do Fashion-MNIST e é avaliada tanto pela perda de treinamento quanto pela acurácia de teste retida. As entropias de bytes em forma fechada uniforme, de unigrama e de bigrama ancoram a escala de perda de `TinyLM` antes que qualquer treinamento ocorra. Para separar melhorias algorítmicas genuínas da sensibilidade a hiperparâmetros e sementes, toda comparação varre a taxa de aprendizado $\eta$ independentemente para cada otimizador a partir de pesos iniciais idênticos, reportando tanto a perda ótima quanto a faixa utilizável de taxa de aprendizado frente a um limiar de significância entre sementes de $0.05$ nats em `TinyLM` ($0.06$ de perda ou $3\%$ de acurácia em `FashionCNN`).

<!--en:2294243a-->
## Exercícios

<!--en:2ba63d7a-->
1. **Perda inicial antes do treinamento.**
   :exlabel:`ex_test-models-initial-loss`
    1. Se os logits $z_1, \ldots, z_V$ são sorteados i.i.d. de $\mathcal{N}(0, s^2)$ independentemente do alvo, use $\sum_{i=1}^V e^{z_i} \approx V \mathbb{E}[e^{z_i}] = V e^{s^2/2}$ para mostrar que a entropia cruzada inicial esperada é aproximadamente $\ln V + s^2 / 2$.
    1. Dadas saídas de LayerNorm com média $0$ e variância $1$ e pesos/vieses da cabeça sorteados de $\mathcal{U}(-1/\sqrt{128}, 1/\sqrt{128})$, mostre que $s^2 = 129/384 \approx 1/3$ e $\ln 256 + 1/6 \approx 5.71$ nats, coincidindo com a perda no passo $1$ de `TinyLM`. Qual é a perda inicial se os pesos e o viés da cabeça forem inicializados com zero?

<!--en:b5b43baf-->
1. [code] **Diagnosticando curvas de perda na `FashionCNN`.** Treine `FashionCNN` com o SGD simples em $\eta \in \{0.003, 0.03, 0.3, 1.0\}$ e trace as perdas por passo em um eixo logarítmico de passos contra o baseline uniforme $\ln 10 \approx 2.3026$. Para a execução que estagna perto de $\ln 10$, inspecione a fração de ativações ReLU mortas em um minilote para explicar por que os gradientes desaparecem.
   :exlabel:`ex_test-models-diagnosis`

<!--en:055aec60-->
1. [code] **O limiar de divergência no `TinyLM`.** Varra o SGD simples em `TinyLM` sobre $\eta \in \{0.7, 1.0, 1.4, 2.0\}$ ao longo de $5$ sementes (`lr_sweep(..., verbose=False)`). Registre a taxa de sobrevivência, o passo em que as execuções divergentes falham e a menor perda sobrevivente.
   :exlabel:`ex_test-models-edge`

<!--en:f4f8c6ab-->
1. [code] **Dispersão entre sementes e erro padrão.** ● Execute $20$ sementes de `TinyLM` com o AdamW (:numref:`sec_adam`) em $\eta = 3 \times 10^{-3}$ (`weight_decay=0`), compare o desvio padrão amostral $\sigma$ de `final_loss` com o estimador normal pela amplitude $\text{range}/3.7$ e calcule quantas sementes $k$ são necessárias para detectar uma diferença de $0.005$ nat com dois erros padrão ($\sigma\sqrt{2/k}$).
   :exlabel:`ex_test-models-range`

<!--en:1ba2a463-->
1. [code] **Perda de treinamento vs. perda de validação e sobreajuste em corpora pequenos.**
   :exlabel:`ex_test-models-held-out`
    1. Explique por que `final_loss` (média dos últimos $100$ passos de treinamento) é ligeiramente maior ($0.02\text{--}0.03$ nats) do que a perda de validação após o passo $2000$ no `TinyLM`, e verifique avaliando o checkpoint final em janelas retidas de treinamento.
    1. Restrinja o corpus a $100{,}000$ bytes via `WikiText103(batch_size=64, num_steps=64, num_train=100000)` ($\sim 80$ épocas em $2{,}000$ passos) e trace a perda de treinamento contra a de validação a cada $250$ passos (`every=250`).

<!--en:e0b83862-->
1. [code] **Marcos de $n$-gramas baseados em contagens.** Calcule a entropia empírica de unigramas de bytes ($\sim 3.2$ nats) e as entropias cruzadas de bigramas ($\sim 2.5$ nats) e trigramas com suavização soma-um a partir dos primeiros $10^7$ bytes de treinamento de `WikiText103`, avaliadas na partição de validação, e compare-as com as perdas em $2{,}000$ passos de `TinyLM` sob o SGD (cerca de $2.1$ nats) e o AdamW ($1.59$ nats, :numref:`sec_adam`).
   :exlabel:`ex_test-models-landmarks`

<!--en:700b0975-->
[Discussões](https://d2l.discourse.group/t/36884)

<!--en:220a2215-->
Dois Modelos de Teste: TinyLM e FashionCNN<br>**Transformer em nível de byte · classificador convolucional · marcos baseados em contagens · protocolo de varredura de taxas de aprendizado · significância entre sementes**

<!--en:c4792d67-->
::: {.slide title="De Quadráticas Solúveis a Benchmarks em Redes Neurais"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:f31c97d2-->
- **Por que quadráticas não bastam:** redes neurais apresentam nitidez evolutiva $\lambda_{\max}(\mathbf{x}_t)$, disparidades de $40\times$ nos gradientes entre camadas e variância estocástica entre sementes.

<!--en:3c69060d-->
- **Três pilares experimentais:**
  1. **Dois modelos complementares:** `TinyLM` (Transformer de bytes em passagem única) e `FashionCNN` (CNN de imagens em múltiplas épocas).
  2. **Marcos de perda sem treinamento:** entropias de bytes em forma fechada uniforme, de unigrama e de bigrama.
  3. **Protocolo justo de ajuste:** varredura independente da taxa de aprendizado por método a partir de semente compartilhada, com limiares de significância de $3\times$ a dispersão entre sementes.

<!--en:dc37875f-->
::: {.slide title="Benchmark 1: TinyLM em Bytes do WikiText-103 em Passagem Única"}

<!--en:a94e4287-->
[Benchmark de Modelagem de Linguagem]{.kicker}

<!--en:758186fe-->
- **Previsão autorregressiva de bytes ($V = 256$):** prevê o próximo byte UTF-8 dada uma janela de contexto de $64$ bytes consecutivos.

<!--en:1228b174-->
- **Regime de fluxo em passagem única:**
  - Corpus: primeiro fragmento do WikiText-103 ($\sim 2.7 \times 10^8$ bytes UTF-8 de artigos da Wikipédia).
  - Minilote: $b = 64$ janelas de $64$ bytes ($4{,}096$ bytes-alvo/passo) amostradas em deslocamentos aleatórios de bytes.
  - Uma execução de $2{,}000$ passos processa $8.2 \times 10^6$ bytes ($\sim 3\%$ do corpus), de modo que cada passo de treinamento avalia texto novo e não visto, sem memorização.

<!--en:6785d680-->
::: {.slide title="Por Dentro do TinyLM: Arquitetura Transformer Somente Decodificador"}

<!--en:e2318e9f-->
[Estrutura do Transformer]{.kicker}

<!--en:12d364fc-->
- **Embeddings:** $\mathbf{H}_0 = \mathbf{E}_{\text{tok}}(\mathbf{X}) + \mathbf{E}_{\text{pos}}(0..63) \in \mathbb{R}^{B \times 64 \times 128}$, inicializados a partir de $\mathcal{N}(\mathbf{0}, \mathbf{I})$.

<!--en:12fc287a-->
- **Dois blocos residuais pré-normalizados ($d_{\text{model}} = 128, 2\text{ heads}$):**
  $$\mathbf{H} \leftarrow \mathbf{H} + \text{CausalMHA}(\text{LN}_1(\mathbf{H}))$$
  $$\mathbf{H} \leftarrow \mathbf{H} + \text{MLP}_{\text{GELU}}(\text{LN}_2(\mathbf{H}))$$

<!--en:ba0680d6-->
- **Cabeça de leitura:** $\text{Linear}_{128 \to 256}(\text{LN}(\mathbf{H}))$ inicializada a partir de $\mathcal{U}(-1/\sqrt{\text{fan-in}}, 1/\sqrt{\text{fan-in}})$.

<!--en:b988fbac-->
::: {.slide title="Censo de Parâmetros do TinyLM: Três Grupos Estruturais"}

<!--en:02b290ea-->
[Onde Vivem os Parâmetros]{.kicker}

<!--en:ee465477-->
Para um otimizador, os $470{,}784$ parâmetros de `TinyLM` particionam-se em três grupos estruturais distintos:

<!--en:162a45a9-->
- **1. Matrizes densas 2D de pesos ($425{,}984$ parâmetros, $90.5\%$):** quatro matrizes de bloco por camada (`qkv` $128 \to 384$, `proj` $128 \to 128$, `mlp` $128 \to 512 \to 128$) mais a saída `head` ($128 \to 256$). Sofrem decaimento no AdamW (§{sec_adam}); as matrizes internas são ortogonalizadas no Muon (§{sec_muon}).

<!--en:c23d8e09-->
- **2. Tabelas de consulta de embeddings ($40{,}960$ parâmetros, $8.7\%$):** `token_emb` ($256 \times 128$) e `pos_emb` ($64 \times 128$); recebem gradientes esparsos por linha proporcionais à frequência dos bytes.

<!--en:841fe259-->
- **3. Vetores 1D ($3{,}840$ parâmetros, $0.8\%$):** vieses lineares e escalas/deslocamentos de LayerNorm.

<!--en:7629fbcb-->
::: {.slide title="Censo de Parâmetros do TinyLM: Três Grupos Estruturais (cont.)" layout="tall-output"}

<!--en:02b290ea-2-->
[Onde Vivem os Parâmetros]{.kicker}

<!--en:a3cf562e-->
O censo lista cada tensor de parâmetros com sua forma e tamanho, seguidos dos totais dos três grupos:

<!--en:7ae2af0e-->
::: {.slide title="Benchmark 2: FashionCNN em Imagens do Fashion-MNIST"}

<!--en:8958999d-->
[Classificador Convolucional]{.kicker}

<!--en:beb410b2-->
- **Por que uma segunda arquitetura?** Diferenças entre otimizadores que são amplas em Transformers frequentemente diminuem em redes convolucionais.

<!--en:d5aa8d00-->
- **Arquitetura ($421{,}642$ parâmetros):**
  - `conv1` ($1 \to 32$, $3 \times 3$, ReLU, max-pool $2 \times 2$ $\to 32 \times 14 \times 14$): $320$ parâmetros.
  - `conv2` ($32 \to 64$, $3 \times 3$, ReLU, max-pool $2 \times 2$ $\to 64 \times 7 \times 7$): $18{,}496$ parâmetros.
  - `fc1` ($3{,}136 \to 128$, ReLU): $401{,}536$ parâmetros (**$95\%$ do total**).
  - `fc2` ($128 \to 10$ logits): $1{,}290$ parâmetros.

<!--en:7dad6f1f-->
::: {.slide title="Comparando Nossos Dois Benchmarks Neurais Lado a Lado"}

<!--en:fdeedfc1-->
[Regimes Complementares]{.kicker}

<!--en:1d5a9879-->
- **Exposição em passagem única vs. múltiplas épocas ($2{,}000$ passos):**
  - `TinyLM` vê $0.03$ épocas ($3\%$ de $270\text{M}$ de bytes) — texto novo não visto a cada passo, sem memorização.
  - `FashionCNN` vê $8.5$ épocas ($512\text{K}$ avaliações sobre $60\text{K}$ imagens) e exige acurácia de teste retida para monitorar o sobreajuste.

<!--en:c1da6721-->
- **Geometria complementar de parâmetros:**
  - `TinyLM` distribui $90.5\%$ dos pesos entre $9$ matrizes de Transformer mais embeddings esparsos; `FashionCNN` concentra $95\%$ dos pesos em `fc1`.

<!--en:69e4e941-->
::: {.slide title="Arcabouço Compartilhado de Treinamento e Utilitários de Avaliação"}

<!--en:f3b6b203-->
[Infraestrutura Experimental]{.kicker}

<!--en:4713b686-->
- **Varredura e laço controlados (`lr_sweep`, `train_steps`):** clonam uma inicialização aleatória compartilhada ao longo de uma grade de $\eta$ espaçada logaritmicamente e executam $T = 2{,}000$ minilotes.

<!--en:366e23cb-->
- **Métricas de trajetória suavizada (`final_loss`, `steps_to_reach`):** calculam a média das últimas $k = 100$ perdas por passo e encontram o primeiro bloco de $25$ passos que atinge um limiar-alvo.

<!--en:2f8bb849-->
- **Avaliação retida (`lm_perplexity`, `evaluate_accuracy`):** pontuam $1.1\text{M}$ de bytes de validação ou $10{,}000$ imagens de teste em modo de avaliação.

<!--en:04419847-->
::: {.slide title="Marcos de Teoria da Informação Antes de Qualquer Treinamento"}

<!--en:897bf9d4-->
[Calibrando a Escala de Perda]{.kicker}

<!--en:2a46ed1d-->
- **Passo 1 sem treinamento ($\approx 5.71$ nats):** logits aleatórios da cabeça $z_i \sim \mathcal{N}(0, s^2)$ com $s^2 \approx 1/3$ adicionam uma penalidade de variância $s^2/2 \approx 0.17$ acima da uniforme.

<!--en:18a5a3ee-->
- **Palpite aleatório uniforme ($5.55$ nats):** $\ln 256$ ($\ln 10 \approx 2.30$ na `FashionCNN`).

<!--en:5e0ace5b-->
- **Frequência de unigrama de bytes ($\approx 3.18$ nats):** contagens marginais UTF-8 sem contexto.

<!--en:99b50ddd-->
- **Tabela de bigramas ($\approx 2.50$ nats):** probabilidade condicional $p(b_t \mid b_{t-1})$; superar $2.50$ nats demonstra aprendizado de contexto com múltiplos bytes.

<!--en:36fd5241-->
::: {.slide title="Baseline do SGD em Minilote no TinyLM em Três Taxas"}

<!--en:72836ade-->
[Três Regimes Canônicos]{.kicker}

<!--en:d89bfaad-->
- Varrer o SGD simples em minilote (sem momento, sem decaimento de pesos, $2{,}000$ passos) em $\eta \in \{0.1, 0.5, 2.5\}$ a partir de pesos iniciais idênticos revela três trajetórias distintas:
  - **$\eta = 0.1$ (azul):** descida suave e monotônica que termina em **cerca de $2.5$ nats** — mal alcançando o marco da tabela de bigramas ($2.5$).
  - **$\eta = 0.5$ (laranja):** apresenta pico acima de $>1$ nat nos primeiros $30$ passos, depois se recupera e atinge **cerca de $2.1$ nats**.
  - **$\eta = 2.5$ (verde):** cai no passo 1, explode acima de $6$ nats no passo 2 e diverge para **`inf`** em até $10$ passos.

<!--en:03a3bafa-->
::: {.slide title="Diagnosticando Modos de Falha da Taxa de Aprendizado pelas Curvas de Perda"}

<!--en:b6ed3036-->
[Lendo Registros de Treinamento]{.kicker}

<!--en:f7919ea4-->
- **$\eta = 0.1$ (deslocamento subdimensionado):** descida suave ainda caindo no passo $2{,}000$; o deslocamento acumulado $B_T = \eta T = 200$ é pequeno demais $\to$ **eleve $\eta$**.

<!--en:4e0effa8-->
- **$\eta = 0.5$ (próximo ao limiar inicial de nitidez $2/L$):** pico inicial $>1$ nat nos passos $1\text{--}30$, seguido de descida rápida até cerca de $2.1$ nats $\to$ **adicione aquecimento (§{sec_scheduler}) ou corte (§{sec_practice})**.

<!--en:4dfe1837-->
- **$\eta = 2.5$ (excede $2/\lambda_{\max}$):** o passo 1 ultrapassa o vale rumo a uma bacia mais íngreme e diverge para `inf` $\to$ **reduza $\eta$**.

<!--en:9f254e8b-->
::: {.slide title="Baseline do SGD em Minilote na FashionCNN"}

<!--en:97e37b0e-->
[Baseline de Classificação]{.kicker}

<!--en:c1318232-->
- Executar exatamente o mesmo laço `train_steps` de $2{,}000$ passos na `FashionCNN` ($b = 256$ imagens) com o SGD simples em $\eta = 0.3$ estabelece nosso baseline de classificação de imagens:
  - **Perda final de treinamento:** $\approx 0.22\text{--}0.23$ nats (abaixo do uniforme $\ln 10 \approx 2.30$).
  - **Acurácia de teste retida:** $\approx 89.5\%\text{--}90.5\%$.

<!--en:4db63b4c-->
- Juntos, **`TinyLM` (cerca de $2.1$ nats sob o SGD simples)** e **`FashionCNN` ($0.22$ de perda / $90\%$ de acurácia de teste)** servem como baselines de referência da §{sec_momentum} à §{sec_practice}.

<!--en:9ff6b5fc-->
::: {.slide title="Comparações Justas: O Protocolo do Parâmetro Incômodo"}

<!--en:0663da23-->
[Projeto Experimental]{.kicker}

<!--en:48de5ec1-->
- **Por que comparações com $\eta$ fixo falham:** o SGD simples multiplica gradientes brutos ($\eta^\star \approx 0.5$), ao passo que o AdamW normaliza o comprimento dos passos ($\eta^\star \approx 3 \times 10^{-3}$).

<!--en:4f06b001-->
- **Ajuste de hiperparâmetro incômodo (Godbole et al., 2023):** varra $\eta$ independentemente em uma grade espaçada logaritmicamente para cada otimizador a partir de pesos iniciais compartilhados.

<!--en:00643857-->
- **Reporte tanto o pico quanto a largura:** extraia a pontuação ajustada em $\eta^\star$ *e* a faixa utilizável da taxa de aprendizado que termina a até $+0.15$ nats de $\eta^\star$.

<!--en:344a5c0f-->
::: {.slide title="Reportando Tanto o Desempenho de Pico Quanto a Faixa Utilizável de LR"}

<!--en:83d1b931-->
[Robustez vs. Pontuação de Pico]{.kicker}

<!--en:b9a56cf1-->
Ao avaliar uma varredura de taxa de aprendizado `lr_sweep` em uma grade espaçada logaritmicamente (por exemplo, fatores de $\sim 3\times$), extraímos duas métricas distintas para cada otimizador:

<!--en:665eaf1a-->
- **1. Pontuação ajustada no ótimo da grade $\eta^\star$:** o menor `final_loss` (ou perda de validação) alcançado entre os pontos testados na grade, partindo de pesos iniciais idênticos.

<!--en:c28894b8-->
- **2. Faixa utilizável de taxa de aprendizado:** o intervalo de taxas de aprendizado da grade que terminam a até **$+0.15$ nats** do ótimo ($>10\times$ a dispersão entre sementes).
  - *Exemplo no `TinyLM`:* sob o SGD simples em $\{0.1, 0.5, 2.5\}$, apenas um único ponto da grade ($\eta = 0.5$, com cerca de $2.1$ nats) é utilizável ($\eta = 0.1$ fica cerca de $0.35$ nats pior; $\eta = 2.5$ diverge para `inf`).
  - Como veremos da §{sec_adam} à §{sec_muon}, otimizadores adaptativos e ortogonalizados ampliam essa janela utilizável por uma ordem de grandeza (de $10^{-3}$ a $10^{-2}$ ou $3 \times 10^{-2}$).

<!--en:afa251ce-->
::: {.slide title="Dispersão entre Sementes e o Limiar de Significância de 3×"}

<!--en:cc684e1e-->
[Rigor Estatístico]{.kicker}

<!--en:bce57f3d-->
- **Variação entre execuções por semente:** pesos iniciais e sorteios de minilote diferentes deslocam as amplitudes em 5 sementes em $0.010\text{--}0.015$ nats no `TinyLM` e $0.8\%\text{--}1.0\%$ de acurácia na `FashionCNN`.

<!--en:c6f0da15-->
- **Limiar de decisão de $3\times$ em execução única:**
  - **`TinyLM`:** exigir melhora **$\ge 0.05$ nats/byte**.
  - **`FashionCNN`:** exigir melhora **$\ge 0.06$ na perda** ou **$\ge 3.0\%$ na acurácia**.

<!--en:557db4b6-->
- Diferenças menores em execução única são tratadas como **empates estatísticos**, a menos que obtidas pela média em múltiplas sementes.

<!--en:07bfd2db-->
::: {.slide title="Teste de Conceitos: Marcos, Diagnóstico de Curvas e Sementes"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:8a74d102-->
Aplique o protocolo experimental desta seção a três questões concretas:

<!--en:be732bd0-->
1. **Cabeça inicializada com zeros:** no Exercício 1, um `TinyLM` sem treinamento com pesos aleatórios padrão na cabeça ($s^2 \approx 1/3$) inicia em $\ln 256 + s^2/2 \approx 5.71$ nats. Qual é sua perda no passo 1 se os pesos e vieses da cabeça de saída forem inicializados com zeros exatos?

<!--en:88ea756d-->
2. **Resultado ou empate estatístico?** Em uma única execução de $2{,}000$ passos a partir de pesos iniciais compartilhados, o Otimizador A termina em $1.57$ nats no `TinyLM` e $90.4\%$ de acurácia na `FashionCNN`, enquanto o Otimizador B termina em $1.59$ nats e $89.6\%$ de acurácia. Qual otimizador vence?

<!--en:525fd026-->
3. **Perda de treinamento vs. validação no `TinyLM`:** por que a perda de validação de `TinyLM` após o passo $2{,}000$ é tipicamente $0.02\text{--}0.03$ nats *menor* do que `final_loss`?

<!--en:6fe2cdb5-->
::: {.slide title="Teste de Conceitos: Marcos, Diagnóstico de Curvas e Sementes (Respostas)"}

<!--en:929b7671-2-->
[Verifique Seu Entendimento]{.kicker}

<!--en:557b98b6-->
**Respostas:**

<!--en:055c1cea-->
1. Pesos e vieses nulos na cabeça produzem logits nulos ($\mathbf{z} = \mathbf{0}$), resultando em uma distribuição uniforme exata $p_i = 1/256$ e perda inicial **$\ln 256 \approx 5.545$ nats** ($0.17$ nats menor desde o passo 1).

<!--en:4bb73f1f-->
2. **Ambos são empates.** No `TinyLM`, $|1.57 - 1.59| = 0.02 < 0.05$ nats; na `FashionCNN`, $|90.4\% - 89.6\%| = 0.8\% < 3.0\%$. Resolver uma diferença de $0.02$ nat exige tirar a média em múltiplas sementes.

<!--en:dab91ca2-->
3. Como `TinyLM` vê texto inédito a cada passo (sem sobreajuste) e ainda está melhorando entre os passos $1{,}900$ e $2{,}000$, `final_loss` calcula a média dos passos $1{,}901\text{--}2{,}000$, ao passo que a validação avalia os pesos finais do passo $2{,}000$.

<!--en:92bbb21b-->
::: {.slide title="Resumo: Modelos de Teste, Marcos e Protocolo de Ajuste"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:346214f9-->
| Componente | Especificação | Números-chave para lembrar | Papel pedagógico |

<!--en:744a2a8b-->
| **`TinyLM` no WikiText-103** | Transformer de 2 blocos, $d=128$, $2$ cabeças, lotes de $64 \times 64$ bytes | $470{,}784$ parâmetros ($90\%$ matrizes, $9\%$ emb, $1\%$ vetores); $3\%$ do corpus em $2{,}000$ passos | Benchmark de pré-treinamento em passagem única sem memorização |

<!--en:1a782340-->
| **`FashionCNN` no Fashion-MNIST** | 2 estágios Conv-ReLU-Pool + 2 camadas FC, $b = 256$ imagens | $421{,}642$ parâmetros ($95\%$ em `fc1`); $8.5$ épocas em $2{,}000$ passos | Benchmark de classificação em múltiplas épocas com acurácia retida |

<!--en:54410060-->
| **Marcos de perda sem treinamento** | Preditores de bytes em forma fechada / baseados em contagens | Sem treinamento $5.71 \to$ uniforme $5.55 \to$ unigrama $3.2 \to$ bigrama $2.5$ nats | Ancora semanticamente o significado de um dado valor em nats/byte |

<!--en:8dd29da3-->
| **Baselines do SGD simples** | $2{,}000$ passos, $\eta$ constante, ajustado em grade | `TinyLM` em $\eta=0.5$: **$\approx 2.1$ nats**; `FashionCNN` em $\eta=0.3$: **$0.22$ de perda / $90\%$ de acurácia** | Patamar de referência que momento, AdamW e Muon precisam superar |

<!--en:845f8f4b-->
| **Comparação e significância** | Varredura independente da taxa de aprendizado por método a partir de semente compartilhada | Limiar em execução única: **$0.05$ nats** (`TinyLM`), **$0.06$ de perda / $3\%$ de acurácia** (`FashionCNN`) | Separa ganhos algorítmicos de ajuste de hiperparâmetro incômodo e ruído de semente |
