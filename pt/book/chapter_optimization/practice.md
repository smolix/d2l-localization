<!--en:8e3f998d-->
# Prática

<!--en:060e9ca8-->
Em nossos pequenos experimentos até aqui, o treinamento levava alguns segundos por execução, permitindo varrer grades de taxas de aprendizado e repetir execuções sempre que uma atualização divergia. Execuções de treinamento em produção são diferentes: quando uma única execução leva dias ou semanas, a maioria das configurações precisa ser fixada com antecedência, um único pico desprotegido de gradiente pode corromper horas de progresso e o checkpoint final não pode depender da sorte do último sorteio de minilote.

<!--en:39b19ec8-->
Mesmo em escala extrema (como o modelo PaLM de $540$ bilhões de parâmetros treinado em $6{,}144$ chips TPU, que sofreu cerca de $20$ picos súbitos de perda apesar do corte ativo de gradiente :cite:`chowdhery2022palm`), o treinamento confiável apoia-se em três pilares operacionais:

<!--en:01e4dbf6-->
1. **Salvaguardas contra instabilidades transitórias:** o **corte de gradiente** por norma global (:numref:`sec_rnn-scratch`) limita passos anômalos sob o SGD e protege o acumulador de segundo momento $\mathbf{v}_t$ do AdamW contra picos transitórios de gradiente, combinado com recuperação por salvamento e rebobinamento de checkpoint.

<!--en:9253ca9b-->
2. **Suavização das iteradas:** manter uma **média móvel exponencial (EMA)** dos pesos do modelo elimina flutuações de alta frequência da bola de ruído sem exigir um decaimento completo da taxa de aprendizado até zero.

<!--en:c96c8651-->
3. **Calibração sistemática a partir de execuções curtas de referência:** selecionar o tamanho do lote a partir da vazão do dispositivo e de $b_{\text{noise}}$ (:numref:`sec_batch_size`), adotar padrões consolidados de otimizador e calibrar a taxa de aprendizado de pico em uma execução curta ($10\%$ do horizonte) antes de executar o cronograma completo de aquecimento e decaimento (:numref:`sec_scheduler`).

<!--en:b4c5e360-->
Nesta seção, examinamos cada um desses três pilares e os reunimos em uma configuração completa de ponta a ponta para um `TinyLM` não ajustado de $3.3$ milhões de parâmetros e $4$ blocos.

<!--en:87bd8eb7-->
## Corte de Gradiente e Recuperação de Picos

<!--en:36d967f9-->
Conforme introduzido para redes recorrentes na :numref:`sec_rnn-scratch`, o **corte de gradiente** por norma global trata o gradiente concatenado de todos os parâmetros como um único vetor $\mathbf{g}$ e o reescala sempre que sua norma euclidiana $\|\mathbf{g}\|_2$ excede um limiar $\theta$:

<!--en:2fab7803-->
Como o fator de escala $\theta / \|\mathbf{g}\|_2$ é global, o corte preserva a direção relativa entre todas as camadas enquanto limita a $\theta$ a norma euclidiana do gradiente entregue ao otimizador.

<!--en:349acad3-->
### O Corte como Salvaguarda vs. Freio Constante

<!--en:dae9801e-->
Na :numref:`sec_adam`, o SGD com momento $0.9$ em `TinyLM` divergiu para `inf` em $\eta = 1.0$ já nos primeiros $20$ passos. Será $\eta = 1.0$ grande demais para toda a superfície de perda, ou apenas durante os passos transitórios iniciais em que pesos recém-inicializados produzem gradientes elevados? Carregamos primeiro o fluxo `WikiText103` ($b = 64$, comprimento de janela $64$):

<!--en:fee13756-->
Em seguida, `run(seed, lr, max_norm)` treina `TinyLM` por $2{,}000$ passos do SGD com momento $0.9$ cortado em `max_norm`, retornando tanto as perdas por passo quanto as normas de gradiente antes do corte:

<!--en:743056b6-->
Testamos agora $(\eta, \theta) \in \{(1.0, \infty), (1.0, 1.0), (0.3, \infty), (3.0, 1.0)\}$ em duas sementes, registrando quantos passos acionam o corte ($\|\mathbf{g}_t\|_2 > \theta$), o último passo em que o corte dispara e a norma mediana do gradiente:

<!--en:4e44306d-->
Em $\eta = 1.0$, o corte em $\theta = 1.0$ dispara apenas nas primeiras dezenas de passos (todos antes do passo $50$) e nunca mais dispara ao longo dos $1{,}950$ passos restantes (nos quais a norma mediana do gradiente é $\sim 0.25$), resgatando a execução de `inf` para $\sim 1.61\text{--}1.64$ nats. Aqui o corte atua como uma **salvaguarda**: ele intervém em $<2\%$ dos passos para evitar a explosão transitória inicial (e lidar com ruído de gradiente de cauda pesada :cite:`Zhang.Karimireddy.Veit.ea.2020`). Em contrapartida, em $\eta = 3.0$, o corte dispara em todos os passos enquanto a norma do gradiente permanece finita, e a execução ainda assim falha em treinar (sua perda estagna em $100\text{--}200$ nats ou transborda para `inf`): quando o corte fica permanentemente ativo como um **freio**, a taxa de aprendizado $\eta$ é simplesmente grande demais :cite:`Godbole.Dahl.Gilmer.ea.2023`. Na prática, defina $\theta$ cerca de $3\text{--}5\times$ acima da norma mediana do gradiente em regime estacionário (tipicamente $\theta = 1.0$) e monitore a fração de corte.

<!--en:261fb223-->
### Corte sob o AdamW e Recuperação Operacional de Picos

<!--en:b20c82c5-->
Sob o AdamW (:numref:`sec_adam`), um único gradiente anômalo $g \gg \sqrt{v_{t-1}}$ já produz um passo limitado de no máximo $\eta(1-\beta_1)/\sqrt{1-\beta_2}$ ($\approx 3.2\,\eta$ em $\beta_2 = 0.999$, ou $0.45\,\eta$ em $\beta_2 = 0.95$). Em vez de limitar o passo imediato, **o corte sob o AdamW protege o estado de segundo momento $\mathbf{v}_t$**: um pico não cortado de $100\times$ no gradiente injeta $(1-\beta_2) \times 10^4$ vezes o gradiente quadrático normal em $v_t$, inflando o denominador $\sqrt{\hat{v}_t}$ e paralisando o aprendizado pelos próximos $\sim 1/(1-\beta_2)$ passos ($1{,}000$ passos em $\beta_2 = 0.999$; $20$ passos em $\beta_2 = 0.95$).

<!--en:a9c6171a-->
Quando ocorre um pico súbito de perda apesar do corte de gradiente (e de regularizadores auxiliares de logits como a perda-$z$ $10^{-4}\log^2(\sum_j e^{o_j})$ do PaLM; Exercício :exref:`ex_practice-logit-drift`), o remédio operacional padrão :cite:`chowdhery2022palm,zhang2022opt` consiste em **rebobinar para um checkpoint salvo $\sim 100$ passos antes do pico e pular os $200\text{--}500$ minilotes ao redor do gatilho**, o que exige salvar periodicamente em checkpoints os pesos do modelo, os momentos do otimizador $(\mathbf{m}_t, \mathbf{v}_t)$, o contador de passos do agendador e o cursor do fluxo de dados.

<!--en:d7a7e8d2-->
## Média Móvel de Pesos (EMA)

<!--en:6ff92b20-->
Com uma taxa de aprendizado constante ou não nula, as iteradas estocásticas flutuam continuamente em torno do ótimo dentro da bola de ruído (:numref:`sec_sgd`), na qual um modo de curvatura $\lambda_{\text{curv}}$ possui tempo de autocorrelação de $\sim 1/(\eta\lambda_{\text{curv}})$ passos. Manter uma **média móvel exponencial (EMA)** $\bar{\mathbf{x}}_t$ dos parâmetros ativos $\mathbf{x}_t$ com coeficiente de decaimento $\alpha \in [0.99, 0.9999]$ :cite:`Polyak.Juditsky.1992`,

<!--en:c4f42261-->
calcula a média sobre uma janela móvel de $1/(1-\alpha)$ passos para cancelar flutuações da bola de ruído no momento da avaliação sem alterar a trajetória ativa de treinamento.

<!--en:4696c73e-->
Comparamos o SGD com taxa constante ($\eta = 0.3$) com e sem EMA de pesos ($\alpha = 0.999$, janela de $1{,}000$ passos $\approx 4.2$ épocas, iniciada após a época $5$ para evitar atraso inicial) contra o decaimento em cosseno da taxa de aprendizado ao longo de $15$ épocas ($3{,}525$ passos) em `FashionCNN`. Primeiro carregamos `FashionMNIST` ($b = 256$) e definimos o auxiliar de acurácia de validação `test_acc`:

<!--en:6b98a3f9-->
Em seguida, definimos o auxiliar de cronograma `warmup_cosine` e uma EMA de pesos:

<!--en:a5506f4b-->
`torch.optim.swa_utils.AveragedModel` do PyTorch mantém a EMA, de modo que apenas o cronograma precisa ser definido aqui.

<!--en:1e8688a2-->
`ema_of_weights` é uma transformação do optax que mantém a EMA no estado do otimizador, e `averaged` clona o modelo com esses pesos.

<!--en:f6379990-->
O laço de treinamento `train_fashion` executa o SGD simples sob `schedule(t)` por `num_epochs=15` épocas, registrando a acurácia de teste retida ao final de cada época tanto para os pesos ativos quanto para sua EMA (iniciada na época `start=5`):

<!--en:5b76685d-->
Executamos `train_fashion` em duas sementes tanto para uma taxa de aprendizado constante ($\eta = 0.3$) quanto para o decaimento em cosseno ($\eta: 0.3 \to 0$), comparando o intervalo das acurácias ativas nas últimas cinco épocas com a acurácia final da EMA:

<!--en:5d7c9265-->
Traçar época a época as trajetórias da acurácia de teste na primeira semente permite visualizar como a EMA sob taxa constante elimina a oscilação da bola de ruído nos pesos ativos:

<!--en:abd3eb0a-->
Sob taxa de aprendizado constante, os pesos ativos oscilam em uma faixa de acurácia de teste de alguns pontos percentuais ao longo das últimas cinco épocas, e ocasionalmente bem mais quando uma única época corre mal, ao passo que sua EMA sobe suavemente pelo topo da faixa até cerca de $91\%$ — igualando a acurácia final da execução com decaimento em cosseno sem jamais reduzir a taxa de aprendizado. Assim, durante o platô constante de um cronograma WSD, a EMA de pesos é uma aproximação barata de um ramo de resfriamento (:numref:`subsec_scheduler-branching`): ela não custa passos extras. Não é, porém, um substituto completo. Em modelos de linguagem, tirar a média ao longo do platô recupera parte do ganho do resfriamento, mas não todo ele :cite:`Hagele.Bakouch.Kosson.ea.2024`.

<!--en:4458ad3a-->
## Uma Configuração Completa de Ponta a Ponta

<!--en:a5efbb5a-->
Sintetizamos agora todo o capítulo para configurar uma execução de treinamento de $3{,}000$ passos para um `TinyLM` não ajustado de $4$ blocos, largura $256$ e $4$ cabeças ($3.3$ milhões de parâmetros). A :numref:`tab_practice_recipes` resume as configurações publicadas de otimizador de quatro pré-treinamentos de fronteira, e a :numref:`tab_practice_symptoms` fornece uma tabela de consulta diagnóstica que associa sintomas registrados no treinamento às suas soluções.

<!--en:d46501c2-->
:Configurações publicadas de otimizador para quatro pré-treinamentos de grandes modelos de linguagem.

<!--en:34906255-->
| Modelo | Otimizador | $\beta_1, \beta_2$ | Taxa de pico e cronograma | Aquecimento | Corte $\theta$ | Decaimento de pesos $\lambda$ | Tamanho do lote |

<!--en:f972e312-->
| Llama 3 (405B) :cite:`Grattafiori.Dubey.Jauhri.ea.2024` | AdamW | — | $8{\times}10^{-5}$, cosseno até $8{\times}10^{-7}$ | 8k passos | — | — | rampa 4M $\to$ 16M tokens |

<!--en:6db75bf6-->
| DeepSeek-V3 :cite:`Liu.Feng.Xue.ea.2024` | AdamW | 0.9, 0.95 | $2.2{\times}10^{-4}$, cosseno WSD até $2.2{\times}10^{-5}$ | 2k passos | 1.0 | 0.1 | rampa 3072 $\to$ 15 360 seqs |

<!--en:00aefb2f-->
| OLMo 2 7B :cite:`OLMo.2025` | AdamW | 0.9, 0.95 | $3{\times}10^{-4}$, cosseno até $3{\times}10^{-5}$ | 2k passos | 1.0 | 0.1 (sem emb) | 1024 seqs |

<!--en:747ef2b9-->
| Kimi K2 :cite:`Kimi.Team.2025` | MuonClip | — | $2{\times}10^{-4}$, cosseno WSD até $2{\times}10^{-5}$ | 500 passos | — | 0.1 | 67M tokens |

<!--en:0d0dc48b-->
:Diagnosticando falhas de otimização a partir de métricas registradas (perda, norma do gradiente pré-corte, fração de corte e tamanho relativo do passo $\|\Delta\mathbf{W}\|_{\text{RMS}}/\|\mathbf{W}\|_{\text{RMS}}$).

<!--en:4e72506d-->
| Sintoma registrado | Diagnóstico | Solução principal |

<!--en:46cd5967-->
| A perda diverge nos primeiros passos com normas explosivas de gradiente | O tamanho do passo excede a nitidez local inicial $2/L$ | Adicionar aquecimento linear ou corte por norma global |

<!--en:8cb1edae-->
| A perda estagna alta sob o Adam; atualizações relativas iniciais dos pesos $>10\%$ | O passo de partida a frio corrompe a inicialização | Adicionar aquecimento linear ($1\%\text{--}5\%$ dos passos) |

<!--en:485f3061-->
| A perda estagna alta sob o Adam mesmo após o aquecimento | Taxa de aprendizado de pico $\eta_0$ grande demais | Reduzir $\eta_0$ em $2\text{--}3\times$ |

<!--en:9be8f6a7-->
| O corte dispara em $>20\%\text{--}50\%$ dos passos ao longo do treinamento | O corte está atuando como freio constante | Reduzir $\eta_0$ antes de ajustar $\theta$ |

<!--en:770325ae-->
| A perda atinge um platô precoce com alta variância passo a passo | Bola de ruído estacionária na razão $\eta / b$ vigente | Decair $\eta_t \to 0$, avaliar a EMA de pesos ou aumentar $b$ |

<!--en:0d0cd917-->
| A perda desce suavemente com inclinação constante até o passo final | Deslocamento acumulado $B_T$ subdimensionado | Aumentar o pico $\eta_0$ ou o total de passos $T$ |

<!--en:e983568b-->
Seguindo a :numref:`tab_practice_recipes`, configuramos nosso `TinyLM` de $3.3\text{M}$ de parâmetros com:

<!--en:3669c16f-->
1. **Tamanho do lote:** $b = 256$ sequências (ponto em que a vazão do hardware satura e comparável à escala de ruído do gradiente pós-aquecimento $b_{\text{noise}} \sim 100\text{--}200$).

<!--en:7c87a104-->
2. **Otimizador e salvaguardas:** AdamW com $(\beta_1, \beta_2) = (0.9, 0.95)$, decaimento de pesos desacoplado $\lambda = 0.1$ aplicado exclusivamente às matrizes ocultas 2D (:numref:`subsec_adamw-what-not-to-decay`), corte de gradiente por norma global em $\theta = 1.0$ e EMA de pesos de janela curta ($\alpha = 0.995$).

<!--en:c44b9075-->
3. **Calibração da taxa de aprendizado de pico:** três execuções de teste de $300$ passos ($10\%$ do horizonte) em $\eta \in \{10^{-3}, 3 \times 10^{-3}, 10^{-2}\}$ identificam $\eta_0 = 3 \times 10^{-3}$ como ótima (com $<5\%$ dos passos cortados, confirmando que $\theta = 1.0$ atua puramente como salvaguarda).

<!--en:7c368a3b-->
4. **Cronograma:** aquecimento linear de $60$ passos ($2\%$ de $T = 3{,}000$) seguido de decaimento em cosseno até zero, reduzindo a perda de validação em $0.05\text{--}0.06$ nats abaixo do baseline de taxa constante (dispersão entre sementes $<0.01$ nat).

<!--en:aa305fa2-->
Definimos primeiro `tiny_lm(seed)` para instanciar o `TinyLM` de $4$ blocos, largura $256$ e $4$ cabeças, e `sample_lm(b)` para sortear janelas aleatórias de treinamento para a estimação da escala de ruído:

<!--en:46534a27-->
O arcabouço `train(seed, schedule, num_steps)` configura o AdamW com $(\beta_1, \beta_2) = (0.9, 0.95)$ e decaimento de pesos $0.1$ restrito a matrizes 2D que não são de embedding, envolve-o com corte por norma global (`max_norm=1.0`) e EMA de pesos (`alpha=0.995`) e retorna as perdas, o modelo ativo, o modelo com EMA e a taxa de corte:

<!--en:1ed556d6-->
Em $b = 256$, medimos `d2l.noise_scale` na inicialização, executamos três testes proxy de $300$ passos ($10\%$ do horizonte) em $\eta \in \{10^{-3}, 3 \times 10^{-3}, 10^{-2}\}$ para selecionar a taxa de aprendizado de pico `peak` e reestimamos `noise_scale` após $300$ passos:

<!--en:b2f61dd7-->
Por fim, executamos o treinamento completo de $3{,}000$ passos em duas sementes, comparando nosso cronograma configurado (`warmup_cosine(peak, 60, 3000)`) e sua EMA de pesos com um baseline de taxa constante em `peak`:

<!--en:30ac03ff-->
## Resumo

<!--en:9fcc0871-->
O **corte de gradiente por norma global** ($\mathbf{g} \leftarrow \min(1, \theta/\|\mathbf{g}\|_2)\mathbf{g}$) atua como uma **salvaguarda** quando dispara em uma pequena fração ($<5\%$) de passos iniciais ou anômalos, prevenindo a explosão inicial sob o SGD e protegendo o acumulador de segundo momento $\mathbf{v}_t$ do AdamW contra picos de gradiente, ao passo que disparos contínuos indicam que $\eta$ é grande demais e que o corte se tornou um **freio**. A **média móvel exponencial (EMA)** dos pesos do modelo ($\bar{\mathbf{x}}_t = \alpha\bar{\mathbf{x}}_{t-1} + (1-\alpha)\mathbf{x}_t$) suaviza flutuações estacionárias da bola de ruído sem modificar a trajetória ativa, igualando a acurácia de um decaimento completo em cosseno em execuções com taxa constante. O treinamento confiável em larga escala combina tamanhos de lote saturados no hardware posicionados próximos de $b_{\text{noise}}$, o AdamW com $(\beta_1, \beta_2) = (0.9, 0.95)$ e decaimento de pesos desacoplado $\lambda = 0.1$ restrito às matrizes de pesos 2D, corte por norma global em $\theta = 1.0$, calibração de curto horizonte da taxa de aprendizado de pico e aquecimento linear seguido de resfriamento em cosseno ou WSD.

<!--en:2294243a-->
## Exercícios

<!--en:235de320-->
1. [code] **Regimes de corte: salvaguarda vs. freio.** Varra $\theta \in \{0.01, 0.1, 0.5, 1.0, 4.0, \infty\}$ em $\eta = 1.0$ com `run` no `TinyLM`, registrando a perda final e a fração de corte, e compare o corte com a substituição do corte por um aquecimento linear de $20$ ou $100$ passos.
   :exlabel:`ex_practice-clipping-regimes`

<!--en:49367563-->
1. **Deriva dos logits do softmax e perda-$z$ do PaLM.** Para logits de saída $\mathbf{o} \in \mathbb{R}^V$ e função de partição $Z = \sum_{j=1}^V e^{o_j}$, mostre que o gradiente da entropia cruzada tem soma nula ($\mathbf{1}^\top \nabla_{\mathbf{o}}\ell_{\text{CE}} = 0$), ao passo que adicionar a penalidade auxiliar $10^{-4}\log^2 Z$ :cite:`chowdhery2022palm` introduz um gradiente restaurador $2 \times 10^{-4}(\log Z)\,\mathbf{p}$ que puxa $\log Z$ em direção a $0$ sem alterar a invariância por deslocamento uniforme de $\mathbf{p} = \operatorname{softmax}(\mathbf{o})$.
   :exlabel:`ex_practice-logit-drift`

<!--en:d24be433-->
1. [code] **Janela e instante inicial da EMA de pesos.** Varra o decaimento da EMA $\alpha \in \{0.9, 0.99, 0.999, 0.9999\}$ e a época inicial `start` $\in \{0, 5, 10\}$ em `train_fashion` com $\eta = 0.3$ constante, relacionando as trajetórias de acurácia à janela efetiva $1/(1-\alpha)$ em épocas.
   :exlabel:`ex_practice-averaging-window`

<!--en:c5909aa5-->
1. [code] **Ablação da configuração completa.** ● No `TinyLM` de $4$ blocos e largura $256$ de `train`, execute ablações com duas sementes testando: (a) decaimento linear final WSD vs. decaimento em cosseno, (b) remoção do aquecimento ou remoção do corte de gradiente, (c) deslocamento da taxa de pico para $10^{-3}$ ou $10^{-2}$ e (d) avaliação da EMA de pesos do baseline de taxa constante em $\alpha \in \{0.995, 0.999\}$.
   :exlabel:`ex_practice-worked-configuration`

<!--en:aafc6861-->
[Discussões](https://d2l.discourse.group/t/36767)

<!--en:3d62da30-->
Diagnósticos Práticos e Receitas de Otimização<br>**corte de gradiente por norma global · salvaguarda vs. freio · recuperação de picos no AdamW · EMA de pesos · configuração de ponta a ponta**

<!--en:3fe1acab-->
::: {.slide title="Três Pilares de um Pré-Treinamento em Produção"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:81ff8147-->
- **1. Salvaguardas contra instabilidades transitórias:** o corte por norma global ($\theta = 1.0$) evita explosões iniciais de alta curvatura sob o SGD e protege o segundo momento $\mathbf{v}_t$ do AdamW contra picos, combinado com $\beta_2 = 0.95$ e rebobinamento de checkpoint.

<!--en:ce8b0df6-->
- **2. Suavização das iteradas (EMA de pesos):** calcular exponencialmente a média dos pesos ativos cancela a oscilação final da bola de ruído sem decair $\eta_t \to 0$.

<!--en:01eae6e3-->
- **3. Calibração por proxy de curto horizonte:** calibre o pico $\eta_0$ e $b_{\text{noise}}$ ao longo de $10\%$ dos passos ($300$ de $3{,}000$) antes de lançar a execução completa.

<!--en:c92723d8-->
::: {.slide title="Corte de Gradiente por Norma Global: Limite que Preserva a Direção"}

<!--en:8f9cfca1-->
[Mecânica do Corte]{.kicker}

<!--en:096e6590-->
O corte de gradiente por norma global trata o gradiente concatenado de todos os parâmetros como um único vetor $\mathbf{g} \in \mathbb{R}^d$ e o reescala sempre que sua norma euclidiana $\|\mathbf{g}\|_2$ excede um limiar $\theta > 0$:

<!--en:48e67730-->
- **Preserva magnitudes relativas entre camadas:** diferentemente do corte elemento a elemento (que distorce a direção de cada camada em um vetor de sinais), o corte por norma global multiplica o gradiente de cada parâmetro pelo mesmo escalar $\theta / \|\mathbf{g}\|_2 < 1$.

<!--en:f618c7fc-->
- **Limita o comprimento do passo do SGD:** sob o SGD simples, nenhuma atualização de parâmetros pode exceder o comprimento euclidiano $\eta\theta$.

<!--en:f72a19f7-->
::: {.slide title="Testando Duas Hipóteses para a Divergência do SGD em η = 1.0"}

<!--en:4bc3ab9a-->
[Experimento Salvaguarda vs. Freio]{.kicker}

<!--en:be0ef14f-->
- Por que o SGD com momento ($\beta = 0.9$) em `TinyLM` treinou em $\eta = 0.3$, mas divergiu em até $20$ passos em $\eta = 1.0$?

<!--en:87fb9e83-->
- **Hipótese A — Nitidez inicial transitória:** $\eta = 1.0$ é grande demais apenas nos passos iniciais; o corte em $\theta = 1.0$ dispara nas **primeiras dezenas de passos** e depois silencia (**salvaguarda**).

<!--en:62dc0546-->
- **Hipótese B — Taxa de aprendizado globalmente excessiva:** $\eta$ excede $2/L$ em toda parte; o corte dispara em **quase todos os passos** ($>50\text{--}100\%$, **freio constante**).

<!--en:ec703f37-->
::: {.slide title="O Corte Dispara em <2% dos Passos e Resgata η = 1.0"}

<!--en:10b5deac-->
[Diagnósticos Empíricos de Corte no TinyLM]{.kicker}

<!--en:3a478c34-->
- Executar $2{,}000$ passos em $(\eta, \theta) \in \{(1.0, \infty), (1.0, 1.0), (0.3, \infty), (3.0, 1.0)\}$ com duas sementes confirma a **Hipótese A** em $\eta = 1.0$:
  - **Em $\eta = 1.0, \theta = \infty$:** diverge para `inf` em até $20$ passos.
  - **Em $\eta = 1.0, \theta = 1.0$ (salvaguarda):** o corte dispara em apenas **$14\text{--}17$ passos (todos antes do passo $30$)**, nunca mais dispara nos $1{,}970$ passos restantes (mediana $\|\mathbf{g}_t\|_2 \approx 0.25$) e atinge **$1.61\text{--}1.63$ nats** (superando $\eta = 0.3$ sem corte).
  - **Em $\eta = 3.0, \theta = 1.0$ (freio):** dispara em **todos os passos** até transbordar ou estagnar acima de $100$ nats.

<!--en:302a8528-->
::: {.slide title="Distinguindo Salvaguarda de Freio nos Registros de Treinamento"}

<!--en:9d552a1e-->
[Definindo o Limiar de Corte θ]{.kicker}

<!--en:9e916c15-->
- **Salvaguarda saudável ($\eta = 1.0, \theta = 1.0$):**
  - Dispara em **$<2\%\text{--}5\%$ dos passos** (transitório inicial ou picos raros); mediana estacionária $\|\mathbf{g}_t\|_2 \approx 0.25 \approx \theta/4$.

<!--en:65914da3-->
- **Freio constante ($\eta = 3.0, \theta = 1.0$):**
  - Dispara em **$>50\%\text{--}100\%$ dos passos**, transformando o otimizador em descida normalizada de passo fixo.

<!--en:bcd57174-->
- **Regra de engenharia:** quando o corte dispara em $>20\%\text{--}50\%$ dos passos, **reduza primeiro a taxa de aprendizado $\eta$** antes de ajustar $\theta$.

<!--en:ea97656f-->
::: {.slide title="Por Que o Corte sob o AdamW Protege o Segundo Momento v_t"}

<!--en:6f43d5c0-->
[Dinâmica de Picos no AdamW]{.kicker}

<!--en:75cdb908-->
- **O passo imediato já é limitado:** no AdamW, um pico $g_t \gg \sqrt{v_{t-1}}$ aparece tanto em $\mathbf{m}_t$ quanto em $\sqrt{\mathbf{v}_t}$, limitando $|\Delta x_t| \approx \eta\frac{1-\beta_1}{\sqrt{1-\beta_2}} \le 3.16\eta$.

<!--en:8b30696d-->
- **O corte protege o estado do denominador $\mathbf{v}_t$:**
  - Um pico não cortado de $100\times$ injeta $(1-\beta_2)10^4$ em $v_t$: com $\beta_2 = 0.999$, $v_t$ salta $11\times$, encolhendo as taxas de aprendizado efetivas subsequentes para $30\%$ por **$2{,}300$ passos**.
  - Cortar em $\theta = 4\times$ a norma mediana limita a injeção a menos de $2\%$, e **$\beta_2 = 0.95$** reduz o tempo de recuperação em $20\times$ ($\sim 120$ passos).

<!--en:a3db385c-->
::: {.slide title="Recuperação Operacional de Picos e Perda-z do Softmax"}

<!--en:661cfd78-->
[Sobrevivendo a Instabilidades no Meio do Treinamento]{.kicker}

<!--en:d77d8557-->
- **Por que ocorrem picos no meio da execução (PaLM, Chowdhery et al., 2022):** acionados pela coincidência de um estado marginal de parâmetros com um lote específico de dados anômalos.

<!--en:837bfb9f-->
- **Protocolo operacional de recuperação:**
  1. **Rebobine** para um checkpoint $\sim 100$ passos antes do pico (restaurando pesos, $\mathbf{m}_t, \mathbf{v}_t$ e o passo $t$).
  2. **Pule** os $200\text{--}500$ minilotes ao redor do pico.

<!--en:d11d8b7f-->
- **Perda-$z$ do softmax ($10^{-4}\log^2 Z$):** puxa $\log Z \to 0$ via gradiente restaurador $2{\times}10^{-4}(\log Z)\mathbf{p}$ sem alterar $\mathbf{p}$.

<!--en:1fbb1496-->
::: {.slide title="Média Móvel de Pesos (EMA): Suavizando a Bola de Ruído"}

<!--en:adb5b7fb-->
[Média de Iteradas de Polyak–Ruppert]{.kicker}

<!--en:676ebd52-->
- Em qualquer taxa de aprendizado não nula $\eta$, os pesos ativos $\mathbf{x}_t$ representam um único sorteio aleatório da bola de ruído estacionária (§{sec_sgd}).

<!--en:044b8a13-->
- Manter uma **média móvel exponencial (EMA)** $\bar{\mathbf{x}}_t$ dos parâmetros ativos com decaimento $\alpha \in [0.99, 0.9999]$ (Polyak & Juditsky, 1992):
  $$\bar{\mathbf{x}}_t = \alpha\,\bar{\mathbf{x}}_{t-1} + (1 - \alpha)\,\mathbf{x}_t$$
  calcula a média sobre uma janela móvel de **$\tau_{\text{EMA}} = \frac{1}{1 - \alpha}$ passos** sem alterar a trajetória ativa de treinamento.

<!--en:405079fa-->
- **Escolhendo $\alpha$ e o passo inicial:** $\tau_{\text{EMA}}$ deve exceder o tempo de autocorrelação da bola de ruído $\frac{1}{\eta\lambda_{\text{curv}}}$ (por exemplo, $\alpha = 0.999 \implies 1{,}000$ passos), e a média deve começar após a fase inicial de descida rápida para que os primeiros pesos de perda elevada não atrasem a média.

<!--en:6c9f392d-->
::: {.slide title="EMA de Pesos com Taxa Constante vs. Pesos Ativos na FashionCNN"}

<!--en:5d926074-->
[Eliminando a Oscilação entre Épocas]{.kicker}

<!--en:683d83ae-->
- Treinando `FashionCNN` por $15$ épocas ($235$ passos/época $= 3{,}525$ passos) com o SGD simples sob taxa de aprendizado constante $\eta = 0.3$:
  - **Pesos ativos (azul):** ricocheteiam dentro da bola de ruído, oscilando em uma **faixa de acurácia de teste de vários pontos percentuais** abaixo de $\approx 91\%$ nas últimas cinco épocas, com quedas ocasionais mais acentuadas em uma época.
  - **EMA de pesos ($\alpha = 0.999$, iniciada na época 5, laranja):** sobe suavemente pelo topo da faixa até **cerca de $91\%$ de acurácia de teste**, igualando a trajetória completa com decaimento em cosseno (verde).

<!--en:542af48b-->
::: {.slide title="A EMA de Pesos Iguala o Decaimento em Cosseno sem Reduzir η"}

<!--en:dea8463b-->
[Comparação Quantitativa em Duas Sementes]{.kicker}

<!--en:66fec9d0-->
- Comparando o SGD com taxa constante ($\eta = 0.3$) contra o decaimento em cosseno ($\eta: 0.3 \to 0$) em duas sementes na `FashionCNN`:
  - **Sob taxa de aprendizado constante:** a EMA melhora a acurácia final de teste em cerca de $0.5\text{--}2$ pontos percentuais sobre o checkpoint ativo ruidoso, igualando a acurácia de **$\approx 91\%$** de um decaimento completo em cosseno.
  - **Após decaimento em cosseno até zero:** os pesos ativos já se acomodaram no centro da bola de ruído ($\eta_T = 0$), portanto aplicar EMA sobre uma execução totalmente decaída não acrescenta nada (ou fica alguns décimos de ponto atrás).

<!--en:7d3a7ff8-->
- **Quando usar EMA de pesos:** durante o treinamento com taxa constante / platô WSD para obter um modelo utilizável a qualquer passo sem aguardar um ramo de resfriamento (em modelos de linguagem ela recupera parte, mas não a totalidade, do ganho de resfriamento; Hägele et al., 2024).

<!--en:a081d708-->
::: {.slide title="Receitas Publicadas de Pré-Treinamento de Fronteira: O Que Converge"}

<!--en:e4fdd2d1-->
[Configurações de Referência da Indústria]{.kicker}

<!--en:0b1217c4-->
- **DeepSeek-V3 671B, OLMo 2 7B e Kimi K2 1T concordam sempre que publicam um valor (Llama 3 (405B) não informa $\beta$, $\theta$ nem $\lambda$):**
  - **Momentos:** $(\beta_1, \beta_2) = (0.9, 0.95)$ para recuperação rápida de picos.
  - **Decaimento de pesos desacoplado:** $\lambda = 0.1$ apenas em matrizes 2D (vieses e normas 1D isentos; o OLMo 2 também isenta embeddings).
  - **Corte por norma global:** $\theta = 1.0$.
  - **Cronograma e política de lote:** $500\text{--}8{,}000$ passos de aquecimento + resfriamento em cosseno ou WSD até $0.01\text{--}0.1\eta_0$, combinados com rampas de lote de vários milhões de tokens.

<!--en:50f2ec01-->
::: {.slide title="Guia de Diagnóstico: Lendo Assinaturas de Falha nos Registros"}

<!--en:4046c42d-->
[Da Telemetria à Ação]{.kicker}

<!--en:40ae6857-->
- **Registre sempre 4 curvas:** perda, $\|\mathbf{g}_t\|_2$ pré-corte, indicador de corte ($\|\mathbf{g}_t\|_2 > \theta$) e passo relativo $\|\Delta\mathbf{W}\|_{\text{RMS}}/\|\mathbf{W}\|_{\text{RMS}}$:
  - **Explode nos passos 1–20 / salto no passo 1 $>10\%$:** adicione aquecimento linear ($1\text{--}5\%$) e corte ($\theta = 1.0$).
  - **Estagna alto após o aquecimento ou corta $>20\%$:** o pico $\eta_0$ está alto demais $\to$ **reduza $\eta_0$ em $2\text{--}3\times$**.
  - **Estabiliza em platô com alta oscilação:** decaia $\eta_t \to 0$, use EMA de pesos ou aumente $b$.
  - **Inclinação constante no passo $T$:** orçamento insuficiente $B_T \to$ eleve $\eta_0$ ou estenda $T$.

<!--en:6ccd0c1c-->
::: {.slide title="Estudo de Caso: Configurando um TinyLM de 3.3M de Parâmetros"}

<!--en:a43d38d8-->
[Reunindo Todas as 10 Seções]{.kicker}

<!--en:abde942d-->
Configuramos um treinamento de $3{,}000$ passos para um novo `TinyLM` de $4$ blocos, largura $256$ e $4$ cabeças ($3.3\text{M}$ de parâmetros, $7\times$ maior que nosso modelo de $2$ blocos) sem repetir a execução completa de $3{,}000$ passos em uma grade:

<!--en:b9b8eaca-->
1. **Tamanho do lote ($b = 256$ sequências):** escolhido onde a vazão da GPU satura e comparável ao $b_{\text{noise}} \sim 100$ pós-aquecimento.

<!--en:3d6fc6b5-->
2. **Otimizador e salvaguardas:** AdamW com $(\beta_1, \beta_2) = (0.9, 0.95)$, decaimento de pesos desacoplado $\lambda = 0.1$ apenas em matrizes 2D, corte por norma global $\theta = 1.0$ e EMA de pesos ($\alpha = 0.995$).

<!--en:a90f6af5-->
3. **Calibração da taxa de aprendizado de pico em curto horizonte ($10\%$ do orçamento):** varrer $\eta \in \{10^{-3}, 3{\times}10^{-3}, 10^{-2}\}$ por $300$ passos.

<!--en:39bc6a07-->
4. **Cronograma:** aquecimento linear de $60$ passos ($2\%$) + decaimento em cosseno até zero.

<!--en:2c5be643-->
::: {.slide title="Calibração Proxy em 300 Passos da LR de Pico e da Escala de Ruído"}

<!--en:d3df39b0-->
[Calibração em 10% do Horizonte]{.kicker}

<!--en:e567b1b3-->
- Antes de lançar a execução de $3{,}000$ passos, realizamos três execuções de teste de $300$ passos ($900$ passos no total, $30\%$ de uma execução completa) em $\eta \in \{10^{-3}, 3{\times}10^{-3}, 10^{-2}\}$:
  - **$\eta = 10^{-3}$:** lento ($\approx 1.88$ nats, $2\text{--}3\%$ cortados).
  - **$\eta = 3 \times 10^{-3}$:** **ótimo ($\approx 1.75$ nats, $3\%$ dos passos cortados, uma salvaguarda saudável)**.
  - **$\eta = 10^{-2}$:** estagna em $\approx 2.5$ nats ($6\%$ cortados).

<!--en:f770ecc5-->
- **Verificação da escala de ruído:** $b_{\text{noise}}$ cresce de $\approx 2$ sequências no passo 0 para $\sim 150$ sequências no passo 300, confirmando que $b = 256$ fica próximo ao joelho do tamanho crítico de lote.

<!--en:f849cf79-->
::: {.slide title="Verificação Completa de 3000 Passos entre Sementes"}

<!--en:08781ffc-->
[Receita Configurada vs. Baseline de Taxa Constante]{.kicker}

<!--en:f17a0e1d-->
- Executando o cronograma completo de $3{,}000$ passos com aquecimento + cosseno na taxa de pico calibrada $\eta_0 = 3 \times 10^{-3}$ em duas sementes independentes:
  - **Receita configurada:** atinge **$\approx 1.25$ nats de validação**, superando o baseline de taxa constante ($\approx 1.30$) em **$0.05\text{--}0.06$ nats** (várias vezes a dispersão entre sementes de $<0.01$ nat).
  - **Verificação da salvaguarda:** o corte dispara em apenas **$0.5\text{--}0.6\%$ dos passos** ($\sim 15\text{--}18$ passos em $3{,}000$).
  - **EMA pós-decaimento:** coincide com os pesos ativos em menos de $0.001$ nat porque o decaimento em cosseno já reduziu $\eta_T \to 0$.

<!--en:17efe40a-->
::: {.slide title="Teste de Conceitos: Corte, Recuperação de Picos e EMA de Pesos"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:a2e0fcc8-->
Diagnostique e resolva cada cenário prático de treinamento:

<!--en:16a1e25d-->
1. **Diagnosticando uma execução estagnada do AdamW:** no `TinyLM` de $3.3\text{M}$ de parâmetros em $\eta = 10^{-2}$ com corte em $\theta = 1.0$, a perda estagna perto de $2.5$ nats e o corte dispara em $6\%$ dos passos, duas vezes mais do que nas taxas menores. Um colega propõe reduzir o limiar de corte para $\theta = 0.2$ a fim de encurtar os passos. Isso resolverá a estagnação?

<!--en:83fc1f30-->
2. **Tempo de recuperação do segundo momento no AdamW:** suponha que um pico de gradiente não cortado de $100\times$ a magnitude normal atinja o AdamW e multiplique $v_t$ por $1 + (1-\beta_2)10^4$. Quantos passos leva para essa contribuição excedente em $v_t$ decair por $e^{-3} \approx 5\%$ sob $\beta_2 = 0.999$ versus $\beta_2 = 0.95$?

<!--en:19c807f0-->
3. **Quando a EMA de pesos não traz ganho algum?** Em nossa tabela final de verificação de $3{,}000$ passos, por que os pesos ativos da execução configurada e sua EMA de pesos atingiram a mesma perda de validação com diferença inferior a $0.001$ nat?

<!--en:71dd5bec-->
::: {.slide title="Teste de Conceitos: Corte, Recuperação de Picos e EMA de Pesos (Respostas)"}

<!--en:929b7671-2-->
[Verifique Seu Entendimento]{.kicker}

<!--en:557b98b6-->
**Respostas:**

<!--en:54002266-->
1. **Não.** Como o AdamW divide $\hat{\mathbf{m}}_t$ por $\sqrt{\hat{\mathbf{v}}_t}$, reescalar $\mathbf{g}_t$ por um limiar global de corte mais apertado $\theta = 0.2$ reescala tanto o numerador quanto o denominador e deixa inalterado o comprimento estacionário do passo por coordenada $\approx \eta$. Você deve **reduzir a taxa de aprendizado $\eta$** (por exemplo, para $3 \times 10^{-3}$).

<!--en:983b6fdf-->
2. O decaimento por $e^{-3}$ leva $3\,\tau_2 = \frac{3}{1 - \beta_2}$ passos: **$3{,}000$ passos em $\beta_2 = 0.999$** contra apenas **$60$ passos em $\beta_2 = 0.95$** (recuperação $50\times$ mais rápida).

<!--en:4be3e303-->
3. Porque a execução configurada terminou com **decaimento em cosseno até $\eta_T = 0$**, a bola de ruído já havia encolhido para zero nos passos finais; a EMA de pesos se destaca ao avaliar **checkpoints não resfriados de taxa constante ou de platô WSD**.

<!--en:61e3245e-->
::: {.slide title="Resumo: Diagnósticos Práticos e Receitas de Otimização"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:7918086e-->
| Pilar operacional | Regra / mecanismo matemático | Meta saudável de telemetria | Papel em produção |

<!--en:b68fc8b2-->
| **Corte por norma global** | $\mathbf{g} \leftarrow \min\!\left(1, \frac{\theta}{\|\mathbf{g}\|_2}\right)\mathbf{g}$ ($\theta = 1.0$) | Dispara em $<2\%\text{--}5\%$ dos passos (salvaguarda); se $>20\%$, reduza $\eta$ | Limita passos iniciais do SGD; protege $\mathbf{v}_t$ do AdamW contra picos |

<!--en:671d0021-->
| **$\beta_2 = 0.95$ e rebobinamento** | $\tau_2 = \frac{1}{1-\beta_2} = 20$ passos (vs. $1{,}000$ em $0.999$) | Rebobinar $\sim 100$ passos e pular $200\text{--}500$ lotes em picos | Impede que um único pico paralise $\sqrt{\hat{\mathbf{v}}_t}$ por $2{,}300$ passos |

<!--en:e3fe1f97-->
| **Média móvel de pesos (EMA)** | $\bar{\mathbf{x}}_t = \alpha\bar{\mathbf{x}}_{t-1} + (1-\alpha)\mathbf{x}_t$ ($\alpha \in [0.995, 0.9999]$) | Janela $\frac{1}{1-\alpha} > \frac{1}{\eta\lambda_{\text{curv}}}$; iniciar após a descida inicial | Iguala a acurácia do decaimento em cosseno em trajetórias de taxa constante |

<!--en:298f512f-->
| **Calibração em execução curta** | Varrer $\eta_0$ em $10\%$ do horizonte ($300$ de $3{,}000$ passos) | Escolher $\eta_0$ $3\times$ abaixo do limiar de estagnação; checar $b_{\text{noise}}$ | Calibra a taxa de aprendizado de pico por $30\%$ do custo de uma única execução completa |

<!--en:c2525580-->
| **Receita padrão moderna** | AdamW $(0.9, 0.95)$, $\lambda = 0.1$ só em matrizes, corte $1.0$ | Aquecimento linear de $1\text{--}5\%$ + cosseno ou WSD até $\le 0.1\eta_0$ | Baseline confiável em Transformers e redes profundas modernas |
