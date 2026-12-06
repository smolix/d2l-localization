<!--en:74dd50bf-->
# Modelos Seletivos de Espaço de Estados

<!--en:71a1a449-->
A camada S4D da :numref:`sec_ssm` trata todos os tokens na defasagem $k$ de maneira idêntica: uma entrada ocorrida $k$ passos atrás contribui para a saída atual com o peso de convolução fixo $K_k$, quer essa entrada tenha sido o substantivo principal de um parágrafo ou uma vírgula. A linguagem natural exige *seleção baseada em conteúdo*: a maioria dos tokens pode ser descartada rapidamente, ao passo que alguns tokens críticos precisam ser escritos com força e mantidos por centenas de passos em posições que variam de frase para frase. Um modelo de espaço de estados consegue decidir, token a token, o que manter e por quanto tempo?

<!--en:3df61953-->
Dois modelos de seções anteriores detêm, cada um, metade da resposta:

<!--en:d6694381-->
- `MinGRU` (:numref:`sec_linear-recurrence`) calcula sua porta de decaimento a partir do token de entrada atual, podendo assim reter um token e sobrescrever o seguinte, mas suas portas começam com meia-vida de um único passo e cada canal armazena apenas um estado escalar.

<!--en:f8e4f3e1-->
- `S4D` (:numref:`sec_ssm`) começa com meias-vidas cobrindo de $1$ a $\sim 700$ passos ao longo de $N$ estados por canal, mas sua dinâmica é invariante no tempo.

<!--en:c765368b-->
Modelos de espaço de estados *seletivos*, introduzidos com a arquitetura Mamba por :citet:`Gu.Dao.2023`, unificam os dois: o tamanho de passo $\Delta_t$ do SSM discretizado, juntamente com o vetor de escrita $\mathbf{B}_t$ e o vetor de leitura $\mathbf{C}_t$, passa a ser função da entrada atual $\mathbf{x}_t$. Fazer $\Delta_t \to 0$ congela o estado e ignora um token de preenchimento pouco informativo; escolher um $\Delta_t$ grande escreve um token relevante e faz decair o que o estado continha antes. Como a dinâmica agora varia a cada passo, a convolução via FFT deixa de se aplicar, mas a varredura associativa paralela da :numref:`sec_linear-recurrence` ainda treina a camada em $O(\log_2 T)$ rodadas. A seguir, avaliamos `S4D` e `MinGRU` na cópia seletiva, mostramos que um SSM seletivo de 1 estado é matematicamente equivalente a uma porta de `MinGRU`, construímos `SelectiveSSM` e `Mamba` com uma varredura reversa personalizada eficiente em memória (`adjoint_scan`), inspecionamos como uma camada Mamba treinada preenche seu estado e a avaliamos no WikiText-103 em nível de bytes.

<!--en:f8143667-->
## Cópia Seletiva

<!--en:7291086b-->
O benchmark sintético de *cópia seletiva* de :citet:`Gu.Dao.2023` isola a retenção dependente de conteúdo (:numref:`fig_selective_copy`). Em nossa configuração, uma sequência consiste em $1{,}024$ tokens de preenchimento (`0`), nos quais $4$ símbolos marcados (sorteados uniformemente dentre os tokens `2..9`) são inseridos em posições *aleatórias*, seguidos por $4$ tokens de consulta (`1`) ao final. No $j$-ésimo token de consulta, o modelo deve produzir o $j$-ésimo símbolo marcado em ordem (acurácia de acaso $1/8 = 0.125$). Como as posições dos símbolos variam aleatoriamente de sequência para sequência, qualquer filtro invariante no tempo que pondere entradas exclusivamente pela defasagem $T - s$ inevitavelmente falhará.

<!--en:07424092-->
![A tarefa de cópia seletiva. Alguns símbolos marcados (coloridos) são espalhados entre tokens de preenchimento (cinza) em posições que mudam de sequência para sequência; nos tokens de consulta, o modelo deve produzir os símbolos na ordem em que apareceram.](../img/mdl-modernrnn-selective-copy.svg)

<!--en:6f064d9f-->
Para avaliar modelos na cópia seletiva, `train_copy` treina uma rede por 1500 passos do Adam (`lr=3e-3`, tamanho de lote 64) usando `d2l.train_queries` e mede a acurácia de consulta em 1024 novas sequências de teste:

<!--en:dd4944da-->
A função encapsuladora `copy_runs` treina `num_runs=2` sementes independentes de uma arquitetura, exibe sua contagem de parâmetros e acurácias de teste e retorna os modelos treinados:

<!--en:24462ae2-->
Avaliamos primeiro modelos `d2l.SeqLM` de dois blocos com largura $d = 48$ usando `d2l.S4D` invariante no tempo contra `d2l.MinGRU` seletiva na entrada como misturador de sequência:

<!--en:ecb89d7b-->
Como previsto, o `S4D` invariante no tempo permanece próximo do acaso ($\le 0.20$), enquanto a `minGRU` seletiva na entrada alcança entre cerca de $0.75$ e $0.95$, dependendo da execução. Observe por que `minGRU` tem êxito aqui apesar de começar com meias-vidas de porta de um único passo (que falharam na recuperação com atraso fixo de 1000 passos na :numref:`sec_ssm`): na cópia seletiva, símbolos marcados ocasionalmente caem perto das consultas, fornecendo gradientes de horizonte curto que ensinam progressivamente as portas a reter símbolos por intervalos mais longos de preenchimento (Exercício :exref:`ex_mamba-short-memories`).

<!--en:c7b30ca8-->
## Dinâmica Seletiva

<!--en:13ac8514-->
### Tamanhos de Passo Dependentes da Entrada

<!--en:d15b8501-->
Construímos o SSM seletivo em duas etapas. Primeiro, considere um único canal com um único estado ($N = 1$) à taxa $\lambda = -1$ sob retenção de ordem zero (:numref:`subsec_zoh`): $h_t = e^{-\Delta} h_{t-1} + (1 - e^{-\Delta}) x_t$. Em vez de tratar $\Delta$ como um parâmetro fixo, calcule $\Delta_t = \textrm{softplus}(s_t) = \log(1 + e^{s_t}) > 0$ a partir de uma projeção linear $s_t = \mathbf{w}^\top \mathbf{x}_t + b$ do token atual. Exponenciar $-\Delta_t$ produz uma identidade algébrica exata:

<!--en:1e1018f9-->
Definir $z_t = \sigma(-s_t)$ transforma a atualização ZOH em $h_t = z_t h_{t-1} + (1 - z_t) x_t$, exatamente a combinação convexa de `MinGRU` (:numref:`subsec_mingru`, Teorema 1 de :citet:`Gu.Dao.2023`). Quando um token de preenchimento produz $s_t = -4.6$, temos $\Delta_t \approx 0.01$ e $z_t = 0.99$ (retendo $99\%$ do estado, meia-vida de 69 passos); quando um símbolo marcado produz $s_t = 2$, temos $\Delta_t \approx 2.1$ e $z_t \approx 0.12$ (sobrescrevendo o estado com o novo símbolo). Parametrizar a porta por meio de $\Delta_t = \textrm{softplus}(s_t)$ também torna imediata a inicialização em múltiplas escalas de tempo do S4D: escolher o viés $b$ de modo que $\textrm{softplus}(b) \in [0.001, 0.1]$ inicia a porta com meias-vidas de $7$ a $693$ passos e, crucialmente, um único tamanho de passo do canal $\Delta_{t,c}$ pode acionar simultaneamente $N$ estados com taxas distintas $\lambda_1, \ldots, \lambda_N$.

<!--en:b5f04c69-->
### Vetores de Escrita e Leitura

<!--en:3bac1b6d-->
Atribua agora a cada um dos $H$ canais da camada ($H = 2d$ no Mamba) um vetor de estado $N$-dimensional $\mathbf{h}_t^{(c)} \in \mathbb{R}^N$ com taxas $\boldsymbol{\lambda} = (\lambda_1, \ldots, \lambda_N)^\top$ inicializadas em $(-1, \ldots, -N)^\top$. A partir da entrada atual $H$-dimensional $\mathbf{x}_t$, a camada calcula tamanhos de passo por canal $\boldsymbol{\Delta}_t \in \mathbb{R}_+^H$, juntamente com uma direção de escrita compartilhada $\mathbf{B}_t \in \mathbb{R}^N$ e uma direção de leitura compartilhada $\mathbf{C}_t \in \mathbb{R}^N$:

<!--en:6dcae741-->
Cada canal $c \in \{1, \ldots, H\}$ atualiza então seus $N$ estados e lê sua saída por meio de:

<!--en:e9179c3d-->
![Um passo do SSM seletivo. A partir da entrada $\mathbf{x}_t$ de $H$ canais, três projeções calculam os tamanhos de passo $\boldsymbol{\Delta}_t$ (um por canal), o vetor de escrita $\mathbf{B}_t$ e o vetor de leitura $\mathbf{C}_t$ (cada um de comprimento $N$). A linha $c$ do estado $H \times N$ decai por $e^{\Delta_{t,c}\boldsymbol{\lambda}}$ e recebe $\Delta_{t,c}\, x_{t,c}\, \mathbf{B}_t$; a saída $y_{t,c}$ lê essa linha com $\mathbf{C}_t$ e soma o termo de atalho $D_c\, x_{t,c}$.](../img/mdl-modernrnn-selective-ssm.svg)

<!--en:5947f02d-->
A :numref:`fig_selective_ssm` mostra onde atuam as três projeções: $\boldsymbol{\Delta}_t$ escalona as linhas do estado, um canal por linha, enquanto $\mathbf{B}_t$ e $\mathbf{C}_t$ atuam ao longo de suas colunas e são compartilhados por todos os canais. Seguindo :citet:`Gu.Dao.2023`, a :eqref:`eq_selective_ssm` preserva o decaimento ZOH exato $e^{\Delta_{t,c}\boldsymbol{\lambda}}$ enquanto aproxima o peso de entrada ZOH $(e^{\Delta\lambda} - 1)/\lambda$ pelo peso de Euler de primeira ordem $\Delta_{t,c}$ (que coincide quando $\Delta|\lambda| \ll 1$ e permite que passos grandes $\Delta_{t,c}$ escrevam com peso superior a $1/|\lambda|$; veja o Exercício :exref:`ex_mamba-approximate-write`). As formas de todas as grandezas na :eqref:`eq_selective_ssm` estão resumidas abaixo:

<!--en:46679d73-->
| Grandeza | Forma | Calculada a partir de |

<!--en:2e3f1cfe-->
| entrada $\mathbf{x}_t$ | $H$ | a entrada da camada no passo $t$ |

<!--en:835819c6-->
| tamanhos de passo $\boldsymbol{\Delta}_t$ | $H$, um por canal | $\mathbf{x}_t$, via $\mathbf{W}_\Delta \in \mathbb{R}^{H \times H}$ fatorada de posto $R$ |

<!--en:5eddf2e4-->
| vetores de escrita e leitura $\mathbf{B}_t$, $\mathbf{C}_t$ | $N$ cada, compartilhados por todos os canais | $\mathbf{x}_t$, via $\mathbf{W}_B, \mathbf{W}_C \in \mathbb{R}^{N \times H}$ |

<!--en:10a71d35-->
| taxas $\boldsymbol{\lambda}$ | $N$ por canal | parâmetros aprendidos inicializados em $-1, \ldots, -N$ |

<!--en:f54727a9-->
| estado $\mathbf{h}_t^{(1)}, \ldots, \mathbf{h}_t^{(H)}$ | $H \times N$ | a recorrência da :eqref:`eq_selective_ssm` |

<!--en:0a63a890-->
| saída $\mathbf{y}_t$ | $H$ | leitura com $\mathbf{C}_t$ mais atalho $D_c x_{t,c}$ |

<!--en:11df5dd5-->
## A Camada Mamba

<!--en:7838f754-->
### Projeções, Convolução e Porta

<!--en:dd8885ff-->
O bloco `Mamba` :cite:`Gu.Dao.2023` envolve o SSM seletivo em projeções de mistura de canais, uma convolução causal separável em profundidade de largura 4 e uma porta multiplicativa de saída ao estilo SwiGLU (:numref:`fig_mamba_block`):

<!--en:11710b31-->
1. Uma projeção de entrada $\mathbf{W}_\textrm{in}$ expande a entrada $d$-dimensional em dois ramos de largura $H = 2d$.

<!--en:68104803-->
2. O primeiro ramo passa por uma convolução causal separável em profundidade de largura 4 e ativação SiLU antes de entrar no SSM seletivo — permitindo que $\boldsymbol{\Delta}_t, \mathbf{B}_t, \mathbf{C}_t$ dependam de uma janela local de 4 tokens em vez de um único token isolado.

<!--en:9b3c8a18-->
3. A saída do SSM é multiplicada elemento a elemento pela SiLU do segundo ramo e projetada de volta para a largura $d$ via $\mathbf{W}_\textrm{out}$.

<!--en:fde4c352-->
4. Para economizar parâmetros, $\mathbf{W}_\Delta \in \mathbb{R}^{H \times H}$ é fatorada por meio de um gargalo de posto $R = \lceil d / 16 \rceil$.

<!--en:ce92a697-->
![A camada Mamba. A entrada é projetada em dois ramos de largura $H = 2d$; um passa por uma convolução causal curta, uma SiLU e o SSM seletivo, cujos tamanhos de passo e vetores de escrita e leitura são calculados a partir de sua entrada; o outro, através de uma SiLU, modula o resultado. Uma projeção final retorna à largura $d$.](../img/mdl-modernrnn-mamba-block.svg)

<!--en:7f9cb1aa-->
### Treinando com uma Varredura

<!--en:b56096ab-->
Como a :eqref:`eq_selective_ssm` continua sendo uma recorrência afim $\mathbf{h}_t = \mathbf{a}_t \odot \mathbf{h}_{t-1} + \mathbf{b}_t$ sobre o estado $H \times N$ em cada passo, `d2l.linear_scan` avalia todos os $T$ estados em paralelo. Contudo, expandir o estado para $H \times N$ números por token multiplica a memória de ativações por $2N$: diferenciar ingenuamente através de $\lceil \log_2 T \rceil$ rodadas de uma varredura por duplicação retém $\sim 2\lceil \log_2 T \rceil$ tensores de forma $(B, T, H, N)$ (já $\sim 2\textrm{ GB}$ por camada em nosso pequeno modelo de cópia, e centenas de gigabytes em escala de LLM).

<!--en:75fe9810-->
Podemos evitar armazenar as rodadas intermediárias da varredura observando que o gradiente retropropagado do estado $\mathbf{g}_t = \partial \ell / \partial \mathbf{h}_t$ satisfaz a recorrência afim em tempo reverso:

<!--en:ba632191-->
com gradientes dos parâmetros $\partial \ell / \partial \mathbf{b}_t = \mathbf{g}_t$ e $\partial \ell / \partial \mathbf{a}_t = \mathbf{g}_t \odot \mathbf{h}_{t-1}$. Assim, a passagem reversa resume-se a uma segunda chamada a `linear_scan` executada em tempo reverso, exigindo apenas os decaimentos diretos $\mathbf{a}$ e os estados $\mathbf{h}$ (dois tensores em vez de $\sim 20$; o kernel CUDA fundido do Mamba dá mais um passo ao manter $\mathbf{h}$ na SRAM do chip e recalculá-lo durante a passagem reversa, conforme discutido na :numref:`sec_memory_precision`). Implementemos `adjoint_scan` com uma passagem reversa personalizada e verifiquemos o resultado contra o autograd padrão.

<!--en:887f27cc-->
Verificamos em sequências aleatórias de comprimento $T = 100$ que diferenciar `adjoint_scan` coincide com o autograd padrão aplicado a `d2l.linear_scan` em precisão float32:

<!--en:d4f06fae-->
O gradiente personalizado da varredura em tempo reverso coincide com o autograd até $\sim 10^{-6}$.

<!--en:869d223f-->
### Implementação

<!--en:70333e7b-->
`SelectiveSSM` implementa a :eqref:`eq_selective_ssm`, inicializando `dt_bias` para que $\textrm{softplus}(\textrm{dt\_bias})$ fique distribuído log-uniformemente em $[\textrm{dt\_min}, \textrm{dt\_max}] = [0.001, 0.1]$. Passar `selective=False` substitui $\boldsymbol{\Delta}_t, \mathbf{B}_t, \mathbf{C}_t$ por constantes aprendidas por canal (um controle LTI exatamente dentro do mesmo bloco Mamba).

<!--en:4ffe2f84-->
Adicionamos em seguida `log_coefficients` para calcular os log-decaimentos por passo $\Delta_{t,c}\boldsymbol{\lambda}$ e as escritas $\Delta_{t,c} u_{t,c}\mathbf{B}_t$ de forma `(batch_size, T, H, N)`, bem como a passagem direta da camada para executar `adjoint_scan` e contrair os estados com $\mathbf{C}_t$:

<!--en:0ec0e493-->
O módulo `Mamba` envolve `SelectiveSSM` na arquitetura de dois ramos da :numref:`fig_mamba_block`, expandindo a largura $d$ para $2H = 4d$ via `W_in`, aplicando a `conv` causal separável em profundidade e SiLU no ramo do SSM, modulando com `silu(Z)` e projetando de volta via `W_out`:

<!--en:4134d059-->
## Modelos Mamba Treinados

<!--en:6b8f7e8a-->
### Cópia Seletiva com o Mamba

<!--en:9d5b5988-->
Treinamos agora o `Mamba` ($N = 4$ estados por canal) ao lado de sua ablação não seletiva `Mamba, not selective` (`selective=False`, mantendo exatamente as mesmas projeções, convolução de largura 4 e porta SiLU) na cópia seletiva:

<!--en:2a4d0b44-->
O `Mamba` copia quase todos os símbolos: sua acurácia é de $95\%$ ou mais e geralmente próxima de $100\%$, à frente de `minGRU`. O controle não seletivo perde mais de $30$ pontos percentuais e varia amplamente de execução para execução, reproduzindo a ablação reportada em :citet:`Gu.Dao.2023`. As projeções, a convolução e a porta são idênticas em ambos os modelos, de modo que a diferença se deve exclusivamente à seleção. O Exercício :exref:`ex_mamba-longer-sequences` testa a extrapolação de comprimento zero-shot até $4{,}096$ tokens de preenchimento.

<!--en:d256100e-->
### Contribuições para o Estado

<!--en:26e52489-->
Para ver *como* o `Mamba` retém os quatro símbolos marcados enquanto ignora o preenchimento, decompomos o estado final no primeiro token de consulta na contribuição de cada posição anterior $s \le T$. Na recorrência desenrolada $\mathbf{h}_T = \sum_{s=1}^T (\prod_{r=s+1}^T \mathbf{a}_r) \odot \mathbf{b}_s$, a norma euclidiana do termo decaído da posição $s$, $\|\exp(\sum_{r=s+1}^T \log \mathbf{a}_r) \odot \mathbf{b}_s\|_2$, mede quanto da escrita realizada na posição $s$ sobrevive no estado no passo $T$.

<!--en:6d8bc512-->
Adicionar `log_coefficients` a `d2l.S4D` expõe seus log-decaimentos e escritas por passo no mesmo formato `(batch_size, T, d, N)` de `SelectiveSSM`:

<!--en:ca84bbf6-->
Qual das duas camadas devemos examinar? Nada no treinamento diz ao modelo onde realizar a seleção; por isso, sondamos ambas. `layer_contributions` executa os blocos abaixo de uma dada camada, extrai os log-decaimentos e escritas dessa camada em uma sequência de teste `X` truncada no primeiro token de consulta (`X[:, :-3]`) e avalia `state_contributions`. Aplicamos a função a ambas as camadas do `S4D` e das duas execuções treinadas do `Mamba`:

<!--en:6a43e6bd-->
Como a convolução causal de largura 4 espalha cada símbolo marcado por até 4 posições consecutivas, `symbol_windows` coleta a janela de 4 posições iniciada em cada símbolo ($\le 1.6\%$ da sequência). Para cada camada, imprimimos a fração do estado final que se origina nessas janelas. Em seguida, para cada modelo, traçamos a contribuição de todas as $1{,}025$ posições na camada com maior fração:

<!--en:dd011d86-->
Essa fração depende de onde os símbolos calham de cair em uma dada sequência. Uma medida local é a *razão de pico*: a contribuição máxima dentro da janela de 4 passos de um símbolo, dividida pela contribuição do token de preenchimento imediatamente anterior. Calculamos sua mediana sobre os símbolos de 64 novas sequências de teste, novamente em ambas as camadas:

<!--en:cb5123e9-->
O perfil do `S4D` segue a recência: ele cresce suavemente em direção ao final da sequência, e as janelas dos símbolos respondem por apenas alguns por cento do estado, não muito acima de sua proporção de posições. Um símbolo de fato se destaca em relação ao preenchimento anterior, por um fator de no máximo algumas dezenas, pois um filtro fixo pode responder mais fortemente a um token do que a outro. Ele não consegue, porém, reter esse token por mais tempo. No `Mamba`, uma camada que seleciona eleva os símbolos acima dos preenchimentos vizinhos por um fator de várias centenas a dezenas de milhares, e as quatro janelas respondem por grande parte de seu estado, frequentemente pela maioria dele. O treinamento não decide de antemão qual camada cumpre esse papel. Em algumas execuções ambas as camadas selecionam; em outras apenas uma o faz, podendo ser qualquer uma das duas, e a razão de pico da outra camada não é então maior que a do `S4D`. É por isso que as tabelas listam ambas as camadas e o gráfico mostra a mais seletiva.

<!--en:b5f6e63a-->
Como uma camada produz semelhante pico? O palpite natural seria dar um passo grande em cada símbolo, escrevendo o símbolo e limpando os preenchimentos anteriores. Os tamanhos de passo dos modelos treinados mostram o contrário. Na média sobre os $H = 96$ canais, o passo em um símbolo normalmente não é maior que o passo em um preenchimento. A seleção é obra de pouquíssimos canais: cada símbolo é carregado por dois ou três deles. Nos preenchimentos, esses canais dão passos $\Delta_{t,c}$ de cerca de $10^{-5}$, de modo que nem decaem nem escrevem, mantendo seu estado congelado. No símbolo, esses mesmos canais dão passos entre cerca de $0.1$ e $1.5$ e, como a escrita $\Delta_{t,c}\, x_{t,c}\, \mathbf{B}_t$ é proporcional ao passo, o símbolo entra no estado com força total. Um passo desses também faz decair o que o canal guardava antes, mas apenas por um fator pequeno, e apagar os preenchimentos anteriores contribui pouco para o pico. A seleção aqui é uma escrita forte em poucos canais congelados, e não uma limpeza do estado.

<!--en:adb5ad39-->
### Modelagem de Linguagem

<!--en:986607fd-->
Por fim, comparamos `Mamba`, `minGRU` e `attention` em nosso benchmark WikiText-103 em nível de bytes (`d2l.SeqLM`, 4 blocos com largura $d = 256$, janelas de 128 bytes, 1000 passos). Carregamos primeiro o fluxo `WikiText103` de 128 bytes:

<!--en:ac9e82df-->
Em seguida, definimos `text_model(mixer, d)` e configuramos as quatro variantes experimentais `arms`, incluindo uma `minGRU, d=309` pareada em parâmetros ($3.99\textrm{M}$ parâmetros) que iguala a contagem de parâmetros com canais expandidos do `Mamba`:

<!--en:6d9eadb8-->
Chamar `d2l.text_table` treina duas sementes de cada arquitetura por $1{,}000$ passos e tabula a perda de validação por faixa de posição na janela ao lado da latência por passo:

<!--en:72084a19-->
O `Mamba` atinge $1.30$ nats/byte — igualando a `LSTM` e a `GRU` completas da :numref:`subsec_deep-rnn` enquanto treina por varredura paralela, e superando a `minGRU` de mesma largura em $0.05$ nats/byte e a `minGRU, d=309` pareada em parâmetros em $0.03$ nats/byte. Como o `Mamba` faz a varredura de um estado de $H \times N = 512 \times 16 = 8{,}192$ números por token ($32\times$ maior que o estado de 256 números de `minGRU`), seu passo de treinamento não fundido leva de $2\times$ a $4\times$ mais tempo que `minGRU`, embora na inferência esse estado de $32d$ números (mais $6d$ números do buffer da convolução de largura 4) equivalha ao cache KV de apenas 19 tokens de atenção multicabeça. Além disso, enxergar o estado $H \times N$ do Mamba como uma memória matricial de produto externo $\mathbf{S}_t$ atualizada por $(\boldsymbol{\Delta}_t \odot \mathbf{x}_t)\mathbf{B}_t^\top$ e consultada por $\mathbf{C}_t$ conduz diretamente às recorrências de estado matricial e ao treinamento em blocos por multiplicação de matrizes da :numref:`sec_matrix-state`.

<!--en:30ac03ff-->
## Resumo

<!--en:f723656f-->
Modelos de espaço de estados invariantes no tempo ponderam entradas passadas unicamente pela defasagem e falham em tarefas seletivas por conteúdo, como a cópia seletiva. Modelos seletivos de espaço de estados calculam tamanhos de passo por canal $\boldsymbol{\Delta}_t = \textrm{softplus}(\mathbf{W}_\Delta \mathbf{x}_t + \mathbf{b}_\Delta)$ e vetores compartilhados de escrita e leitura $\mathbf{B}_t, \mathbf{C}_t$ a partir de cada token de entrada. Para um único estado ($N = 1$), $e^{-\textrm{softplus}(s_t)} = \sigma(-s_t)$ recupera a porta de atualização de `MinGRU`; com $N$ estados inicializados nas taxas $-1, \ldots, -N$ e vieses de $\Delta$ log-uniformes, o `Mamba` combina seleção por conteúdo com memória em múltiplas escalas de tempo. Diferenciar a varredura paralela por meio de uma varredura em tempo reverso (`adjoint_scan`) evita armazenar as $O(\log_2 T)$ rodadas intermediárias de duplicação. Na cópia seletiva, o `Mamba` alcança $95\%$ de acurácia ou mais (caindo $>30$ pontos quando a seletividade é desativada), graças a poucos canais que permanecem congelados nos preenchimentos e escrevem cada símbolo com um passo grande, e no WikiText-103 em nível de bytes ele iguala a LSTM e a GRU completas enquanto supera uma `MinGRU` pareada em parâmetros em $0.03$ nats/byte.

<!--en:2294243a-->
## Exercícios

<!--en:a04cb1a8-->
1. **A escrita aproximada.** O Mamba mantém o decaimento $e^{\Delta\lambda}$ da
   retenção de ordem zero, mas escreve com peso $\Delta$ em vez de
   $(e^{\Delta\lambda} - 1)/\lambda$.
   :exlabel:`ex_mamba-approximate-write`
    1. Para $\lambda = -1$, encontre o maior $\Delta$ para o qual os dois
       pesos diferem por menos de 10%.
    1. Para um estado com $\lambda = -1$, vetor de escrita 1 e o peso exato,
       mostre que um estado iniciado em zero permanece dentro do intervalo gerado
       por zero e pelas entradas que viu. Encontre uma sequência de entradas em $[-1,
       1]$ para a qual o estado com peso $\Delta$ sai desse intervalo. O que
       mantém os valores de um modelo Mamba treinado sob controle?

<!--en:bc69a30c-->
1. **Memória da varredura.** Para uma camada Mamba com $H$ canais e $N$
   estados, um minilote de $B$ sequências de comprimento $T$ e números de 32 bits,
   conte os bytes que a retropropagação armazena para a varredura: (a) através das
   rodadas da varredura por duplicação, (b) com a varredura adjunta e (c) com um
   kernel que armazena apenas as entradas da camada e recalcula os
   estados. Avalie os três casos para $H = 4096$, $N = 16$, $B = 8$ e $T =
   8192$, e compare com a memória de uma GPU.

<!--en:690e2632-->
1. [code] **Sequências mais longas.** Avalie o modelo Mamba treinado com
   1024 posições antes das consultas em sequências com 2048 e 4096
   (`num_fillers`), sem retreinar.
   :exlabel:`ex_mamba-longer-sequences`
    1. Ele ainda copia os símbolos? Compare com a minGRU.
    1. Para cada canal da camada mais seletiva, calcule o decaimento de
       seu estado mais lento ao longo de 1000 tokens de preenchimento. Quantos canais conseguem
       transportar um símbolo através de 4096 preenchimentos?

<!--en:1c64297d-->
1. [code] **Qual parte precisa ser seletiva?** ●
    1. Entre os dois modelos Mamba desta seção existem mais dois:
       tamanhos de passo dependentes da entrada com vetores fixos de escrita e leitura
       $\mathbf{B}$ e $\mathbf{C}$, e tamanhos de passo fixos com
       $\mathbf{B}_t$ e $\mathbf{C}_t$ dependentes da entrada. Treine ambos,
       duas vezes cada. Quais deles resolvem a tarefa? Relacione o resultado às
       razões de pico medidas acima.
    1. No modelo Mamba treinado, substitua os tamanhos de passo de ambas as camadas
       nas quatro posições iniciadas em cada símbolo (as janelas medidas
       acima) pela mediana deles sobre as posições de preenchimento, de modo que nenhuma camada
       possa escrever os símbolos com um passo grande. Quanto cai a acurácia?
       Repita substituindo os tamanhos de passo em todas as demais posições pela
       mediana deles sobre as janelas, de modo que nenhuma camada possa ignorar os
       preenchimentos. Em seguida, intervenha em uma camada por vez. O resultado
       concorda com as frações medidas acima?

<!--en:81b109d3-->
1. [code] **Geração.** Adicione um método `step` a `SelectiveSSM` e a
   `Mamba` que processe um único token, dados o estado do SSM e as
   últimas três entradas da convolução, retornando a saída e o
   novo estado. Verifique que avançar token a token por uma sequência reproduz as
   saídas da passagem direta. Quantos números a camada carrega de um
   token para o seguinte?

<!--en:c8772a6f-->
1. [code] **Memórias iniciais curtas.** A minGRU aprendeu a copiar embora
   suas portas comecem com uma memória de cerca de um passo. Teste a explicação
   de que os símbolos mais próximos das consultas ensinam as portas.
   :exlabel:`ex_mamba-short-memories`
    1. Registre as portas da minGRU em tokens de preenchimento antes e depois do
       treinamento e, para o modelo treinado, sua acurácia em cada consulta
       separadamente, ordenada pela distância entre o símbolo e sua
       consulta. Quais símbolos ela copia melhor?
    1. Treine o modelo Mamba com tamanhos de passo inicializados entre 0.5 e 1
       (`dt_min=0.5, dt_max=1.0`), de modo que cada estado comece com uma memória
       de no máximo dois passos. Ele aprende a copiar os símbolos dentro do
       orçamento de treinamento? Em caso afirmativo, trace os tamanhos de passo da primeira camada em
       tokens de preenchimento antes e depois do treinamento.
    1. Repita ambos os testes com 4096 posições antes das consultas, onde um símbolo
       próximo de uma consulta é mais raro, e com a minGRU inicializada como no
       experimento de recuperação de longo alcance da :numref:`sec_ssm`.

<!--en:5b6bf7a0-->
[Discussões](https://d2l.discourse.group/t/36782)

<!--en:c42b91b5-->
Modelos Seletivos de Espaço de Estados (Mamba)<br>**cópia seletiva · tamanhos de passo dependentes da entrada · dualidade softplus–sigmoide · VJP adjunto por varredura reversa · contribuições ao estado**

<!--en:8c4b3d87-->
::: {.slide title="Por Que SSMs Invariantes no Tempo Falham na Seleção por Conteúdo"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:79883ac6-->
- **A falha dos kernels fixos por defasagem:** na §{sec_ssm}, `S4D` pondera qualquer token situado $k$ passos atrás pelo coeficiente fixo de convolução $K_k$, tenha sido esse token uma entidade-chave ou um preenchimento sem informação.

<!--en:73347de6-->
- **A linguagem natural é seletiva por conteúdo:** um leitor precisa gravar fortemente substantivos relevantes na memória e mantê-los ao longo de orações de comprimento variável enquanto ignora tokens de preenchimento intermediários.

<!--en:8308fd11-->
- **Por que nenhuma convolução LTI resolve a cópia seletiva:** quando símbolos-alvo surgem em posições aleatórias que mudam de sequência para sequência, nenhum peso fixo por defasagem $K_k$ consegue alinhar-se aos alvos.

<!--en:3197f7d5-->
::: {.slide title="Combinando a Seletividade da minGRU com as Múltiplas Escalas do S4D"}

<!--en:ed2509af-->
[Unificando Dois Paradigmas]{.kicker}

<!--en:3653a55f-->
- **O que `MinGRU` (§{sec_linear-recurrence}) tem:** porta dependente da entrada $\mathbf{z}_t(\mathbf{x}_t)$, mas apenas $N = 1$ escalar por canal iniciando em $\tau_{1/2} = 1$.

<!--en:6dc38fc1-->
- **O que `S4D` (§{sec_ssm}) tem:** $N = 16$ taxas de decaimento $-1, \ldots, -16$ por canal com passos log-uniformes entre canais (meias-vidas de $0.4$ a $693$ entre canais), mas tamanho de passo LTI fixo $\Delta_c$.

<!--en:3eed9347-->
- **O que `Mamba` (§{sec_mamba}) unifica:** $(\boldsymbol{\Delta}_t, \mathbf{B}_t, \mathbf{C}_t)$ dependentes do token sobre um estado $H \times N$ em múltiplas escalas de tempo, treinado por varreduras paralela + adjunta.

<!--en:97bc5d37-->
::: {.slide title="O Benchmark de Cópia Seletiva: Defasagens Aleatórias de Símbolos"}

<!--en:00ffc4b0-->
[Teste Sintético de Estresse]{.kicker}

<!--en:0f986767-->
`copy_batch` testa a seleção baseada em conteúdo em um horizonte de $1{,}028$ tokens:

<!--en:2393cf88-->
- **Estrutura da sequência:** $1{,}024$ tokens de preenchimento (`0`) nos quais $4$ símbolos marcados (sorteados uniformemente dentre os tokens `2..9`) são espalhados em **posições aleatórias**, seguidos por $4$ tokens de consulta (`1`) nos passos $1{,}025 \ldots 1{,}028$.

<!--en:b06ff76c-->
- **Alvo de predição:** no $j$-ésimo token de consulta, produzir o $j$-ésimo símbolo marcado em ordem (acurácia de acaso $= 1/8 = 0.125$).

<!--en:5ad85082-->
::: {.slide title="Teste de Referência: S4D Invariante no Tempo vs. minGRU Seletiva"}

<!--en:d48e8fc2-->
[Resultados de Referência]{.kicker}

<!--en:c6827c56-->
Treinando um `SeqLM` de 2 blocos ($d = 48$) por $1{,}500$ passos do Adam ($\text{lr} = 3 \times 10^{-3}$, tamanho de lote $64$, duas execuções de cada):

<!--en:498aa7b0-->
- **`S4D` permanece perto do acaso ($\le 0.20$):** pesos fixos por defasagem não conseguem rastrear símbolos cujas posições mudam aleatoriamente entre sequências.

<!--en:d747e48e-->
- **Por que `minGRU` tem êxito ($\approx 0.75$–$0.95$) apesar das portas iniciais de 1 passo:** diferentemente da recuperação com atraso fixo de $1{,}000$ passos (§{sec_ssm}), o posicionamento aleatório ocasionalmente coloca símbolos marcados poucos passos antes das consultas — gerando gradientes de curto alcance que ensinam progressivamente as portas a permanecer fechadas nos tokens de preenchimento `0`.

<!--en:8aaa421c-->
::: {.slide title="Dualidade Exata: Tamanhos de Passo Softplus São Portas Sigmoides"}

<!--en:55c9f799-->
[Teorema 1 (Gu & Dao, 2023)]{.kicker}

<!--en:1c97577e-->
- **Equivalência 1D exata ($N = 1, \lambda = -1$):** discretizar $h'(t) = -h(t) + x(t)$ com passo $\Delta_t = \textrm{softplus}(s_t)$ produz $h_t = z_t h_{t-1} + (1 - z_t)x_t$ (`MinGRU`).

<!--en:ee45d29d-->
- **Modulação de relógio:** tokens de preenchimento ($s_t = -4.6 \implies \Delta_t \approx 0.01, z_t \approx 0.99$) congelam o estado; símbolos marcados ($s_t = +2.0 \implies \Delta_t \approx 2.13, z_t \approx 0.12$) o sobrescrevem.

<!--en:45d00d72-->
::: {.slide title="Dinâmica do SSM Seletivo: Δt, Bt e Ct por Token"}

<!--en:34f219aa-->
[As Equações do SSM Seletivo]{.kicker}

<!--en:48b69c47-->
- **Projeções dependentes da entrada:** a partir de $\mathbf{x}_t \in \mathbb{R}^H$, calcula tamanhos de passo de posto $R$, $\boldsymbol{\Delta}_t \in \mathbb{R}_+^H$, além de $\mathbf{B}_t, \mathbf{C}_t \in \mathbb{R}^N$ compartilhados.

<!--en:0377c6c0-->
- **Fator de escrita de Euler:** mantém o decaimento ZOH exato $e^{\Delta_{t,c}\boldsymbol{\lambda}}$ com escrita de primeira ordem $\Delta_{t,c} x_{t,c}\mathbf{B}_t$.

<!--en:8cfe9031-->
::: {.slide title="Formas dos Tensores e Projeção de Posto Baixo dos Tamanhos de Passo"}

<!--en:b6285020-->
[Detalhes da Parametrização]{.kicker}

<!--en:c164efbf-->
Cada tensor em `SelectiveSSM` desempenha um papel estrutural claro ao longo dos $H = 2d$ canais expandidos e das $N$ dimensões de estado:

<!--en:94d07df3-->
| Grandeza | Forma | Como é parametrizada / calculada |

<!--en:0d86ba93-->
| **Entrada de canal** $\mathbf{x}_t$ | $(H,)$ | Saída da convolução causal de largura 4 + SiLU no ramo expandido |

<!--en:646bbaa1-->
| **Tamanhos de passo** $\boldsymbol{\Delta}_t$ | $(H,)$ | $\textrm{softplus}(\mathbf{W}_\Delta \mathbf{x}_t + \mathbf{b}_\Delta)$ com gargalo de posto $R$, $\mathbf{W}_\Delta \in \mathbb{R}^{H \times R} \times \mathbb{R}^{R \times H}$, $R = \lceil d/16 \rceil$ |

<!--en:e8bcd9a2-->
| **Viés inicial** $\mathbf{b}_\Delta$ | $(H,)$ | Escolhido para que $\textrm{softplus}(\mathbf{b}_\Delta) \in [0.001, 0.1]$ log-uniformemente (`dt + log(-expm1(-dt))`) |

<!--en:b8c2ab85-->
| **Escrita e leitura** $\mathbf{B}_t, \mathbf{C}_t$ | $(N,)$ cada | Projeções lineares $\mathbf{W}_B \mathbf{x}_t$ e $\mathbf{W}_C \mathbf{x}_t$ compartilhadas entre todos os $H$ canais |

<!--en:ef5a1a73-->
| **Taxas de decaimento** $\boldsymbol{\lambda}$ | $(H, N)$ | $-\exp(\text{log\_neg\_rate})$, inicializadas em $-1, -2, \ldots, -N$ em cada canal |

<!--en:6789646f-->
| **Estado recorrente** $\mathbf{h}_t$ | $(H, N)$ | Atualizado por decaimento elemento a elemento $e^{\Delta_{t,c}\lambda_{c,n}}$ e escrita externa de posto 1 $(\boldsymbol{\Delta}_t \odot \mathbf{x}_t)\mathbf{B}_t^\top$ |

<!--en:59c4e371-->
::: {.slide title="Anatomia do Bloco Mamba Completo"}

<!--en:25c78882-->
[Arquitetura do Bloco]{.kicker}

<!--en:8a324631-->
1. **Expansão de entrada ($\mathbf{W}_\textrm{in}$):** projeta a largura $d$ em dois ramos $(\mathbf{U}, \mathbf{Z})$, cada um com largura expandida $H = 2d$.

<!--en:9c5b3585-->
2. **Convolução causal curta:** uma `Conv1d` causal separável em profundidade de largura $4$ seguida por $\textrm{SiLU}$ mistura $4$ tokens consecutivos antes de calcular $\boldsymbol{\Delta}_t, \mathbf{B}_t, \mathbf{C}_t$, permitindo que a seleção inspecione o contexto local.

<!--en:490d7a79-->
3. **SSM seletivo e porta estilo SwiGLU:** multiplica $\textrm{SSM}(\mathbf{U}) \odot \textrm{SiLU}(\mathbf{Z})$ e projeta de volta à largura $d$ via $\mathbf{W}_\textrm{out}$.

<!--en:a776225f-->
::: {.slide title="Armadilha: Explosão de Memória de Ativações em Varreduras 4D"}

<!--en:2fc3255e-->
[Gargalo de Sistemas]{.kicker}

<!--en:97b78b22-->
- **Sem atalho por FFT:** $\boldsymbol{\Delta}_t$ variante no tempo rompe a convolução LTI, exigindo uma varredura paralela 4D sobre $(B, T, H, N)$.

<!--en:7681259a-->
- **Expansão de estado de 32× ($H = 2d, N = 16$):** o autograd ingênuo armazena $\sim 20$ tensores intermediários das rodadas de duplicação — consumindo $\sim 2\text{ GB}$/camada em execuções pequenas e $\sim 190\text{ GB}$/camada em escala de LLM.

<!--en:879dbab0-->
::: {.slide title="A Varredura Adjunta: Diferenciando via uma Varredura Reversa"}

<!--en:30b2cfb2-->
[Retropropagação Eficiente em Memória]{.kicker}

<!--en:2966c4d5-->
- **Recorrência linear em tempo reverso:** avalia $\mathbf{g}_{T:1}$ por meio de uma chamada reversa a `linear_scan`.

<!--en:63d58673-->
- **Redução de memória de 10× (`adjoint_scan`):** salva apenas $2$ tensores $(\mathbf{a}, \mathbf{h})$ em vez de $\sim 20$ rodadas intermediárias da varredura.

<!--en:2e4a6ea6-->
::: {.slide title="Verificando a Varredura Adjunta com VJP Personalizado contra o Autograd"}

<!--en:5a9f82c4-->
[Verificação de Gradiente]{.kicker}

<!--en:859ae12c-->
Comparando os gradientes $\partial \ell / \partial \mathbf{a}$ e $\partial \ell / \partial \mathbf{b}$ de `adjoint_scan` com o autograd padrão através de `linear_scan` em um lote com $T = 100$:

<!--en:785bef0c-->
A varredura adjunta em tempo reverso produz exatamente os mesmos gradientes até a precisão de `float32` ($\sim 10^{-6}$) com uma fração da memória de ativações.

<!--en:9310a8a7-->
::: {.slide title="Cópia Seletiva: Mamba vs. Ablação Não Seletiva"}

<!--en:337d8cee-->
[Ablação Controlada]{.kicker}

<!--en:86e36aea-->
Treinamos `Mamba` de 2 blocos ($N = 4$) ao lado de `Mamba, not selective` (`selective=False`, mantendo exatamente as mesmas projeções de entrada/saída, convolução causal de largura 4 e porta de saída SiLU, mas fixando $\boldsymbol{\Delta}, \mathbf{B}, \mathbf{C}$ como constantes aprendidas por canal):

<!--en:569bfac3-->
**A seletividade é o mecanismo decisivo:** `Mamba` alcança **$0.95$ de acurácia ou mais**, geralmente perto de $1.00$, enquanto congelar $\boldsymbol{\Delta}, \mathbf{B}, \mathbf{C}$ dentro do mesmo bloco reduz a acurácia em **$>30$ pontos percentuais** (com grande dispersão entre sementes).

<!--en:6f6c6828-->
::: {.slide title="Decompondo o Estado Final por Posição de Token"}

<!--en:0d7e8d09-->
[Interpretabilidade Mecanística]{.kicker}

<!--en:a7348a4c-->
- **Norma sobrevivente por posição:** `state_contributions` mede a norma euclidiana da escrita decaída da posição $s$ dentro de $\mathbf{h}_T$.

<!--en:e093d374-->
- **Janelas da convolução de largura 4:** cada símbolo marcado espalha-se por $\{s, \ldots, s+3\}$ ($\le 1.6\%$ dos $1{,}025$ tokens).

<!--en:7f0da91b-->
::: {.slide title="O Mamba Apresenta Picos nos Símbolos Marcados; o S4D Segue a Recência"}

<!--en:ac37ff83-->
[Perfil de Contribuição ao Estado]{.kicker}

<!--en:350b591a-->
Fração do estado final originada nas janelas dos símbolos ($1.6\%$ das posições), em cada camada, e a contribuição de todas as $1{,}025$ posições na camada mais seletiva de cada modelo:

<!--en:a315ceb3-->
::: {.slide title="Quantificando a Seleção: A Razão de Pico Símbolo-Preenchimento"}

<!--en:5acea507-->
[Passos Grandes em Poucos Canais]{.kicker}

<!--en:094e1515-->
A **razão de pico** é a contribuição máxima dentro da janela de 4 tokens de um símbolo, dividida pela contribuição do token de preenchimento imediatamente anterior. Mediana sobre os símbolos de $64$ sequências de teste, em ambas as camadas:

<!--en:e7522159-->
- **Amplificação de ordens de magnitude:** em uma camada que seleciona, os símbolos de `Mamba` ficam **centenas a dezenas de milhares de vezes** acima dos preenchimentos adjacentes. `S4D` chega no máximo a algumas dezenas: um filtro fixo pode responder mais fortemente a um token do que a outro, mas não consegue retê-lo por mais tempo. Ambas as camadas podem selecionar, ou apenas uma, variando de execução para execução.

<!--en:416bdf3d-->
- **Poucos canais fazem o controle:** cada símbolo é transportado por **dois ou três dos $H = 96$ canais**. Nos preenchimentos eles adotam $\Delta_{t,c} \approx 10^{-5}$, congelando seu estado e quase não escrevendo; no símbolo adotam $\Delta_{t,c} \approx 0.1$ a $1.5$, o que **o escreve fortemente** ($\Delta_{t,c} x_{t,c}\mathbf{B}_t$). Esse passo atenua o estado anterior apenas por um fator pequeno: o pico resulta de uma escrita forte em canais congelados, e não de uma limpeza.

<!--en:403564a1-->
::: {.slide title="Mamba no WikiText-103 em Nível de Bytes vs. minGRU e Atenção"}

<!--en:a94e4287-->
[Benchmark de Modelagem de Linguagem]{.kicker}

<!--en:0d92956e-->
Comparando `Mamba`, `minGRU`, `attention` causal ($d = 256$) e uma `minGRU, d=309` pareada em parâmetros ($3.99\text{M}$ parâmetros), todos de 4 blocos, em janelas de 128 bytes do WikiText-103:

<!--en:323f8488-->
`Mamba` atinge **$1.30$ nats/byte** — igualando a LSTM e a GRU sequenciais completas da §{sec_lstm} enquanto treina por varredura paralela, e superando `minGRU, d=309` pareada em parâmetros em **$0.03$ nats/byte**.

<!--en:dfd1fd50-->
::: {.slide title="Teste de Conceitos: Portas Softplus, Tamanho do Estado e Adjunto"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:aa6b5a39-->
Resolva as três questões a seguir:

<!--en:a6c53d9c-->
1. Em um SSM seletivo de 1 estado ($N = 1, \lambda = -1$), qual pré-ativação de tamanho de passo $s_t$ produz um fator discreto de retenção $z_t = e^{-\textrm{softplus}(s_t)} = 0.999$ (meia-vida $\approx 693$ passos)?

<!--en:5c336082-->
2. Para uma camada `Mamba` com largura de modelo $d = 256$ ($H = 2d = 512$, $N = 16$, convolução causal de largura 4), quantos números no total a camada carrega por sequência durante a geração autorregressiva, e a quantos tokens de um cache KV de atenção ($2d$ números/token) isso equivale?

<!--en:10174a7c-->
3. Por que `adjoint_scan` reduz a memória de ativações da varredura de $O(B T H N \log_2 T)$ para $O(B T H N)$?

<!--en:557b98b6-->
**Respostas:**

<!--en:eff4cdaf-->
1. Como $e^{-\textrm{softplus}(s_t)} = \sigma(-s_t) = 0.999$, precisamos de $-s_t = \log(0.999 / 0.001) = \log 999 \approx 6.91 \implies \mathbf{s_t \approx -6.91}$ ($\Delta_t \approx 0.001$).

<!--en:e716cf2a-->
2. O estado do SSM armazena $H \times N = 512 \times 16 = 8{,}192 = 32d$ números ($16$ tokens de cache KV), mais as últimas $3$ entradas da convolução de largura $H = 2d$ ($3 \times 2d = 6d$ números, ou $3$ tokens de cache KV): **$38d = 9{,}728$ números no total, equivalendo a apenas $19$ tokens de cache KV de atenção** em qualquer comprimento de sequência.

<!--en:f22b1e91-->
3. O autograd padrão salva a saída de cada rodada de duplicação ($\lceil \log_2 T \rceil$ rodadas), ao passo que `adjoint_scan` salva apenas os estados diretos finais $\mathbf{h}$ e os decaimentos $\mathbf{a}$, calculando $\mathbf{g}_t = \mathbf{g}_t^{\text{direct}} + \mathbf{a}_{t+1}\odot \mathbf{g}_{t+1}$ por meio de uma única varredura reversa.

<!--en:d63c43f8-->
::: {.slide title="Resumo: Modelos Seletivos de Espaço de Estados (Mamba)"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:2d580cec-->
| Componente / modelo | Mecanismo matemático | Capacidade principal e resultado empírico |

<!--en:2e27813e-->
| **Identidade softplus–porta** | $e^{-\textrm{softplus}(s_t)} = \sigma(-s_t)$ | Conecta o tamanho de passo contínuo $\Delta_t$ à porta de atualização $z_t$ de `MinGRU` |

<!--en:43566dd1-->
| **SSM seletivo (`Mamba`)** | $\mathbf{h}_t^{(c)} = e^{\Delta_{t,c}\boldsymbol{\lambda}} \odot \mathbf{h}_{t-1}^{(c)} + \Delta_{t,c} x_{t,c}\mathbf{B}_t$ | $\boldsymbol{\Delta}_t, \mathbf{B}_t, \mathbf{C}_t$ dependentes do token + taxas em múltiplas escalas $\lambda_n = -n$ |

<!--en:22e64d30-->
| **VJP por varredura adjunta** | $\mathbf{g}_t = \nabla_{\mathbf{h}_t}\ell + \mathbf{a}_{t+1} \odot \mathbf{g}_{t+1}$ | Diferencia a varredura via varredura em tempo reverso; salva $2$ tensores em vez de $\sim 20$ |

<!--en:bd861032-->
| **Cópia seletiva** | $4$ símbolos em posições aleatórias em $1{,}024$ preenchimentos | `Mamba` obtém **$0.95$ ou mais** (`S4D` $\le 0.20$; Mamba não seletivo cai $>30$ pts) |

<!--en:f2045d14-->
| **Bytes do WikiText-103** | `SeqLM` de 4 blocos ($d = 256$, $128$ bytes) | `Mamba` atinge **$1.30$ nats/byte** (iguala LSTM/GRU; supera `minGRU, d=309` em $0.03$) |
