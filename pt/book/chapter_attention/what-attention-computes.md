<!--en:07a5ff2e-->
# Circuitos de Atenção

<!--en:8fb72da2-->
Como observado na :numref:`sec_queries-keys-values`, um mapa de calor de atenção é uma hipótese sobre o que uma camada calcula, e não uma prova. O mapa de calor mostra para onde uma cabeça olha, o que constitui apenas metade de seu cálculo; o que a cabeça de fato escreve na saída depende de suas projeções de valor e de saída. Uma cabeça que atende fortemente a um token pode copiar a identidade desse token, extrair uma única característica de subespaço ou contribuir com um vetor desprezível.

<!--en:5483a8f3-->
Para entender o que cabeças de atenção treinadas calculam, adotamos a formulação mecanicista de circuitos de :citet:`Elhage.Nanda.Olsson.ea.2021` no modelo de linguagem apenas com atenção `TinyCharLM` (:numref:`sec_positional-information`). Cada cabeça fatora-se em dois operadores bilineares/lineares de posto $d_h$ sobre o *fluxo residual* (residual stream): um *circuito QK*, que determina quais posições recebem atenção, e um *circuito OV*, que determina como os vetores atendidos alteram os logits de saída. Usando essa decomposição, mostramos por que um modelo de uma única camada consegue expressar bigramas e trigramas com salto (*skip-trigrams*, incluindo a cópia de um único token), mas não consegue realizar completamento de padrões em contexto ($[\mathrm{A}][\mathrm{B}] \ldots
[\mathrm{A}] \to [\mathrm{B}]$), ao passo que um modelo de duas camadas pode compor uma *cabeça de token anterior* com uma *cabeça de correspondência e cópia* para formar uma *cabeça de indução* :cite:`Olsson.Elhage.Nanda.ea.2022`. Por fim, testamos essa hipótese de circuito por meio de inspeção de pesos e ablações causais de cabeças.

<!--en:a0d5299d-->
## Circuitos e o Fluxo Residual

<!--en:97dde2ec-->
### Circuitos QK e OV

<!--en:6520a2c0-->
Em `TinyCharLM` (:numref:`subsec_tinycharlm`), os embeddings de tokens $\mathbf{e}_{x_i} \in \mathbb{R}^d$ ($d = 128$) passam por $N$ blocos residuais, cada um composto por $H = 4$ cabeças de atenção causal de largura $d_h =
d/H = 32$, sem MLP, normalização ou termos de viés, seguidos por uma projeção de desincorporação compartilhada $\mathbf{E} \in \mathbb{R}^{|\mathcal{V}| \times d}$.

<!--en:fc500027-->
Escrevendo os vetores de tokens como vetores-coluna $\mathbf{h}_j \in \mathbb{R}^d$, cada cabeça projeta $\mathbf{h}_j$ via $\mathbf{W}_v \in \mathbb{R}^{d_h \times d}$ e forma a soma ponderada $\sum_{j \le i} \alpha_{ij} \mathbf{W}_v
\mathbf{h}_j$. Particionar a matriz de saída do bloco em $H$ fatias de colunas $\mathbf{W}_o \in \mathbb{R}^{d \times d_h}$ (uma por cabeça) expressa a etapa de concatenação e projeção como uma soma de contribuições independentes das cabeças:

<!--en:a0c5bf54-->
De modo análogo, a pontuação pré-softmax entre a posição de consulta $i$ e a posição de chave $j$ é $(\mathbf{W}_q \mathbf{h}_i)^\top (\mathbf{W}_k \mathbf{h}_j) /
\sqrt{d_h}$, com $\mathbf{W}_q, \mathbf{W}_k \in \mathbb{R}^{d_h \times d}$. Cada cabeça é, portanto, completamente caracterizada por duas matrizes $d \times d$ de posto no máximo $d_h$ :cite:`Elhage.Nanda.Olsson.ea.2021`:

<!--en:0ad8fe51-->
* O **circuito QK** $\mathbf{W}_{\mathrm{QK}}$ (ou $\mathbf{W}_q^\top
  \mathbf{R}_{j-i} \mathbf{W}_k$ sob RoPE, :numref:`subsec_pos-rope`) governa *onde* a cabeça presta atenção.

<!--en:b1ec01dc-->
* O **circuito OV** $\mathbf{W}_{\mathrm{OV}}$ governa *qual* vetor a cabeça escreve na posição de destino quando uma posição de origem recebe atenção.

<!--en:884a1a25-->
Estudar os produtos $\mathbf{W}_{\mathrm{QK}}$ e $\mathbf{W}_{\mathrm{OV}}$ em vez dos fatores individuais elimina a liberdade de calibre ($\mathbf{W}_o \mathbf{G}^{-1}$ e $\mathbf{G}\mathbf{W}_v$ produzem exatamente o mesmo $\mathbf{W}_{\mathrm{OV}}$ para qualquer $\mathbf{G} \in \mathbb{R}^{d_h \times d_h}$ invertível) e torna explícito o gargalo de subespaço de posto $d_h$.

<!--en:7e9f97de-->
### Representações Residuais ao Longo das Camadas

<!--en:9dc74be1-->
Definindo $\mathbf{h}_i^{(0)} = \mathbf{e}_{x_i}$, o bloco $\ell \in \{1, \ldots,
N\}$ atualiza aditivamente a representação na posição $i$:

<!--en:0f0d95f2-->
e a cabeça de saída compartilhada produz os logits $\mathbf{z}_i = \mathbf{E}\,
\mathbf{h}_i^{(N)}$. A sequência $\mathbf{h}_i^{(0)}, \ldots,
\mathbf{h}_i^{(N)}$ é o *fluxo residual* na posição $i$ (:numref:`fig_residual-stream`): um canal de comunicação compartilhado no qual cada cabeça lê e escreve de forma aditiva.

<!--en:e75097b9-->
![O fluxo residual. Cada posição transporta um vetor desde seu embedding até os logits de saída. O circuito QK determina os pesos de atenção $\alpha_{3j}$, e o circuito OV determina a contribuição de cada vetor atendido para o fluxo de destino.](../img/mdl-attention-residual-stream.svg)

<!--en:8f2af948-->
### Bigramas, Trigramas com Salto e os Limites de uma Camada

<!--en:47f2be2d-->
Expandir a :eqref:`eq_stream-update` por profundidade revela quais funções $N$ camadas de atenção conseguem expressar:

<!--en:30bdff45-->
* **Zero blocos ($N = 0$):** $\mathbf{z}_i = \mathbf{E}\,\mathbf{e}_{x_i}$, modelando apenas logits restritos de bigramas de tokens por meio da matriz de Gram simétrica e positiva semidefinida $\mathbf{E}\mathbf{E}^\top$ (Exercício :exref:`ex_what-attention-computes-tied-bigrams`).

<!--en:510045ab-->
* **Um bloco ($N = 1$):**

  $$
  \mathbf{z}_i = \mathbf{E}\,\mathbf{e}_{x_i} + \sum_{m=1}^{H} \sum_{j \leq i} \alpha_{ij}^{m}\; \mathbf{E}\,\mathbf{W}_{\mathrm{OV}}^{m}\,\mathbf{e}_{x_j}.
  $$
  :eqlabel:`eq_one-layer-paths`

  Cada termo de cabeça implementa uma regra de *trigrama com salto* da forma $x_j \ldots
  x_i \to x_{\textrm{next}}$ (por exemplo, atendendo a partir de *“in”* a um *“keep”* anterior e reforçando *“mind”*, ou *copiando* ao reforçar o próprio $x_j$).

<!--en:da2791f3-->
* **Dois blocos ($N = 2$) e a cabeça de indução:** suponha que um contexto contenha $[\mathrm{A}][\mathrm{B}] \ldots [\mathrm{A}]$ e que o modelo precise prever $[\mathrm{B}]$ por busca em contexto. Um modelo de um bloco não consegue fazer isso por correspondência de conteúdo: para copiar $[\mathrm{B}]$ da posição $j$, uma cabeça precisa atender à posição $j$, mas na :eqref:`eq_one-layer-paths` a chave na posição $j$ depende apenas de $\mathbf{e}_{x_j} = \mathbf{e}_{[\mathrm{B}]}$ e nada sabe sobre seu predecessor $x_{j-1} =
  [\mathrm{A}]$.

  Dois blocos resolvem isso via *composição K* (:numref:`fig_induction-circuit`, Exercício :exref:`ex_what-attention-computes-paths`): no bloco 1, uma *cabeça de token anterior* atende ao deslocamento $-1$ e escreve $x_{j-1} =
  [\mathrm{A}]$ no fluxo residual $\mathbf{h}_j^{(1)}$ na posição $j$; no bloco 2, uma *cabeça de indução* compara sua consulta $[\mathrm{A}]$ com essa característica de chave em $\mathbf{h}_j^{(1)}$ e usa seu circuito OV para copiar $x_j = [\mathrm{B}]$ para os logits de predição.

<!--en:ec65f413-->
![O circuito de indução abrange duas camadas. Na camada 1, uma cabeça de token anterior escreve o predecessor de cada token em seu fluxo, de modo que a chave na posição de B pode anunciar “segue A”. Na camada 2, o circuito QK da cabeça de indução compara o A atual com esse anúncio, e seu circuito OV copia B para a predição.](../img/mdl-attention-induction-circuit.svg)

<!--en:988058d1-->
## Cópia e Indução

<!--en:dadd9db6-->
### Uma Tarefa de Sequências Repetidas

<!--en:fd2b32de-->
Para testar se a descida de gradiente descobre esse circuito de duas camadas, treinamos em sequências sintéticas de *tokens aleatórios repetidos*: cada sequência sorteia uniformemente um padrão aleatório de comprimento $L \in [L_{\min}, L_{\max}]$ a partir de um vocabulário de tamanho $64$ e o repete lado a lado até o comprimento $64$. Como cada padrão é sorteado do zero, a primeira cópia ($t < L$) é imprevisível (entropia cruzada ao acaso $\log 64
\approx 4.16$ nats). O mesmo vale para o token na posição $t = L$, onde o padrão recomeça: nada em seu contexto se repetiu ainda, e o modelo não tem como saber $L$. Contamos, portanto, os alvos $t \le L$ como a primeira cópia. As cópias posteriores ($t > L$) podem ser previstas a partir do contexto por busca em contexto.

<!--en:e7df75f3-->
`eval_copy` mede a entropia cruzada na primeira cópia ($t \le L$), a entropia cruzada nas cópias posteriores ($t > L$) e a acurácia top-1 nas cópias posteriores:

<!--en:af51fdbb-->
### Uma Solução por Deslocamento Fixo

<!--en:3fc218c8-->
Antes de testar períodos variáveis, suponha que o período do padrão seja fixado em $L = 32$. Um modelo de *um bloco* (`num_blks=1, bias=True`) atinge facilmente $100\%$ de acurácia na segunda cópia:

<!--en:b3b2bfad-->
Como uma única camada consegue copiar o sucessor quando nossa análise de circuitos argumentou que a indução baseada em conteúdo requer duas camadas? Quando $L = 32$ é constante, o token alvo na posição $i + 1$ é sempre igual ao token no deslocamento fixo $j = i - 31$. Uma única cabeça RoPE com consultas e chaves de viés constante pode atender puramente pelo deslocamento relativo $-31$, sem comparar nenhum conteúdo (Exercício :exref:`ex_what-attention-computes-shortcut-bias`). Avaliar `model_shortcut` em padrões de período $L = 24$ (nos quais o alvo está no deslocamento $-23$) expõe imediatamente o atalho: a atenção permanece travada no deslocamento $-31$ e a acurácia desaba para o nível do acaso ($1/64 \approx 0.02$):

<!--en:a3bd48f8-->
### Um Circuito de Indução de Dois Blocos

<!--en:19b936d7-->
Amostrar o período do padrão uniformemente de $L \in \{16, \ldots, 32\}$ elimina qualquer atalho de deslocamento fixo. Treinamos três modelos independentes de dois blocos e um controle de um bloco (todos com `bias=False`) por $5{,}000$ passos:

<!--en:dad9bbc2-->
Todas as três execuções de dois blocos alcançam mais de $90\%$ de acurácia nas cópias posteriores (perdas de aproximadamente $0.2$–$0.4$ nats), enquanto o modelo de um bloco estagna acima de $3$ nats ($\sim 10\%$ de acurácia, limitando-se a reforçar o conjunto de unigramas dos tokens presentes no contexto). A perda na primeira cópia termina ligeiramente *acima* do valor ao acaso $\log 64$ em todas as execuções. Os quatro modelos aprenderam a favorecer tokens que já ocorreram no contexto e, no primeiro período, essa confiança é mal direcionada: quando um token se repete ali por acaso, um modelo de dois blocos prevê seu sucessor anterior. Além disso, a curva de treinamento exibe uma transição de fase abrupta após um platô inicial:

<!--en:74cb450f-->
## Evidências para o Circuito

<!--en:75d397ff-->
Para verificar se `model_two` de fato implementa o circuito de indução em duas etapas da :numref:`fig_induction-circuit`, inspecionamos (1) seus mapas de atenção, (2) suas matrizes de cópia OV e (3) ablações de cabeças.

<!--en:7d300a69-->
### Padrões de Atenção das Cabeças Aprendidas

<!--en:a3111dc1-->
Em uma sequência de teste de período $L = 24$, nosso circuito prevê que pelo menos uma cabeça do bloco 1 deve atender uma posição para trás ($j = i - 1$), e que as cabeças do bloco 2 devem atender ao alvo de indução $j = i + 1 - L = i - 23$ assim que $i \ge
24$:

<!--en:a5a6cfd6-->
Para quantificar ambos os papéis ao longo de comprimentos variáveis de padrão $L \in \{16, \ldots,
32\}$ e nas três execuções, `head_scores` calcula o peso médio de atenção de cada cabeça no token anterior ($j = i - 1$) e no alvo de indução ($j = i + 1 - L$ para $i \ge L$):

<!--en:8d20f638-->
Em cada execução, entre uma e três cabeças do bloco 1 especializam-se como cabeças de token anterior, enquanto as cabeças do bloco 2 concentram a atenção no alvo de indução $j = i + 1

<!--en:f21f8c94-->
- L$.

<!--en:1c548db7-->
### A Matriz de Cópia

<!--en:3b1569b2-->
Atender à posição $j$ só prevê $x_j$ se o circuito OV do bloco 2 reforçar o logit do token $x_j$. Seja

<!--en:ed1a3e57-->
o reforço de logit atribuído ao token $b$ quando o circuito OV somado de um bloco lê o vetor médio do fluxo residual $\bar{\mathbf{h}}_a$ nas posições que contêm o token $a$ (ou o embedding bruto $\mathbf{e}_a$). Um circuito OV copiador apresenta o máximo de cada linha na diagonal ($b = a$) em quase todas as $64$ linhas (contra $1/64 \approx 0.02$ ao acaso):

<!--en:5c509a52-->
Avaliar `diagonal_share(copy_matrix(...))` ao longo das três execuções de treinamento de dois blocos (tanto no fluxo residual médio do bloco 1 $\bar{\mathbf{h}}_a$ quanto nos embeddings brutos dos tokens $\mathbf{e}_a$), bem como no modelo de controle de um bloco, mostra que o circuito OV forma uma matriz de cópia quase diagonal:

<!--en:81054cb5-->
Observe duas sutilezas instrutivas: (1) o controle de um bloco *também* aprende uma matriz de cópia OV diagonal, mostrando que a cópia OV sem composição K no circuito QK não recupera sucessores em contexto (veja o Exercício :exref:`ex_what-attention-computes-k-composition`); e (2) o bloco 2 copia com mais confiabilidade a partir do fluxo do bloco 1 $\bar{\mathbf{h}}_a$ do que apenas dos embeddings brutos $\mathbf{e}_a$, nos quais a fração diagonal varia amplamente entre execuções.

<!--en:ae39b506-->
### Ablação de Cabeças

<!--en:44e946a9-->
Para testar a necessidade causal, `ablate` zera a fatia de projeção de saída $\mathbf{W}_o^m$ de cabeças selecionadas em um bloco. Comparamos a remoção das cabeças de token anterior do bloco 1 (pontuação $> 0.2$), a remoção das demais cabeças do bloco 1 e a remoção cumulativa das cabeças de indução do bloco 2, da mais forte para a mais fraca:

<!--en:2f113c13-->
Aplicar `ablate` aos três modelos treinados de dois blocos quantifica o quanto a entropia cruzada e a acurácia de cópia nas cópias posteriores se degradam quando removemos as cabeças de token anterior do bloco 1 em comparação com as principais cabeças de indução do bloco 2:

<!--en:b721adcb-->
A ablação das cabeças de token anterior do bloco 1 derruba a acurácia nas cópias posteriores para menos de $0.2$, o nível do modelo de um bloco, confirmando sua necessidade. Curiosamente, ablar as *outras* cabeças do bloco 1 também quebra a recuperação: como `copy_matrix` apoiava-se no fluxo transformado pelo bloco 1 (e a ablação por zero desloca as normas do fluxo em uma rede sem normalização; veja o Exercício :exref:`ex_what-attention-computes-circuit-ablation` sobre ablação pela média), o bloco 2 depende dessas cabeças também. No bloco 2, as quatro cabeças dividem o trabalho de indução de forma redundante, exigindo a ablação de múltiplas cabeças antes que a acurácia caia ao nível do acaso.

<!--en:6a9930c4-->
## Aprendizado em Contexto

<!--en:c68500e1-->
### Generalização para Padrões Não Vistos

<!--en:8684f784-->
Como existem $64^{16} \approx 8 \times 10^{28}$ padrões possíveis, toda sequência de teste é inédita e todos os pares de tokens são igualmente prováveis na distribuição de treinamento. O circuito de indução vincula cada token ao seu sucessor em tempo de execução a partir de uma única exposição na janela de contexto — uma instância mínima de *aprendizado em contexto*:

<!--en:52f1826f-->
A acurácia salta de $1/64$ na primeira cópia (e na fronteira de reinício $t = 24$, onde a correspondência de conteúdo ainda não viu um token repetido) para cerca de $0.8$ na posição $25$ e acima de $0.9$ poucas posições adiante.

<!--en:efbdf9fd-->
O que explica o erro restante após o reinício? Quando um token aparece $K > 1$ vezes dentro do padrão de $L$ tokens com sucessores diferentes, fazer a correspondência apenas pelo token atual é ambíguo: escolher uniformemente entre as $K$ ocorrências acerta com probabilidade $1/K$. Para $L = 24$ e $p = 1/64$, um token repete-se no padrão com probabilidade $1 - (63/64)^{23} \approx 0.30$, e a correspondência uniforme por um único token prevê uma acurácia global de

<!--en:ba2e09f9-->
e de $\approx 0.47$ apenas nos tokens repetidos. Separar as posições de teste entre $K = 1$ (únicos) e $K > 1$ (repetidos) mostra que as três execuções atingem $0.97$ ou mais nos tokens únicos e aproximadamente $0.7$–$0.9$ nos tokens repetidos, bem acima do baseline de $0.47$ de um único token. Uma razão plausível, que não testamos aqui, é que o modelo também compara contextos mais longos de $n$-gramas e prefere certos deslocamentos RoPE (Exercício :exref:`ex_what-attention-computes-paths`):

<!--en:b32a8533-->
### Cabeças de Indução em Modelos Maiores

<!--en:0c8550c3-->
:citet:`Olsson.Elhage.Nanda.ea.2022` demonstraram que cabeças de indução formam-se durante uma transição de fase abrupta em modelos de linguagem em diferentes escalas, coincidindo com a emergência do aprendizado em contexto geral (Exercício :exref:`ex_what-attention-computes-text`). Além da cópia e do completamento aproximado de padrões, camadas de atenção também podem implementar passos de descida de gradiente em contexto em tarefas de regressão (Exercício :exref:`ex_what-attention-computes-in-context-regression`, :cite:`Oswald.Niklasson.Randazzo.ea.2023`), embora seja objeto de debate se modelos de linguagem pré-treinados aprendem em contexto dessa maneira :cite:`Shen.Mishra.Khashabi.2024`.

<!--en:9f19e80d-->
Nossa análise apoiou-se em um modelo sem normalização e sem MLP, ao passo que um bloco de transformer real (:numref:`chap_transformers`) possui ambos. Cada um altera o método sem alterar a ideia. A normalização de camada reescalona o fluxo por sua própria norma, de modo que o mapeamento do fluxo para os logits só é linear uma vez mantida fixa essa escala; análises de circuitos congelam-na em seu valor observado e tratam o restante como antes. Os MLPs adicionam caminhos que não passam por nenhum padrão de atenção, e a saída de uma cabeça pode ser reescrita por um MLP antes que uma cabeça posterior a leia. Por fim, cabeças de indução em modelos de linguagem treinados fazem correspondência aproximada: elas completam $[\mathrm{A}^*][\mathrm{B}^*] \ldots [\mathrm{A}] \to [\mathrm{B}]$ para tokens que são apenas semelhantes, e não idênticos, aos observados anteriormente.

<!--en:2c4350f5-->
## Pesos de Atenção como Explicações

<!--en:7f9ed73a-->
Nossa investigação ilustra por que mapas de calor de atenção, por si sós, são insuficientes como explicações mecanicistas:

<!--en:1c4952b0-->
* **Cabeças importantes podem ter mapas discretos:** as cabeças do bloco 1 que não eram de token anterior pareciam inertes nos mapas de calor, mas sua ablação quebrou a recuperação do bloco 2.

<!--en:74426518-->
* **Mapas nítidos podem ter efeito desprezível:** em modelos de linguagem pré-treinados, cabeças ociosas frequentemente concentram a maior parte de seu peso no primeiro token (um *sumidouro de atenção* ou *attention sink*), cujo vetor OV tem norma próxima de zero :cite:`Xiao.Tian.Chen.ea.2024,Gu.Pang.Du.ea.2025`.

<!--en:c4d031e1-->
A :numref:`tab_induction-evidence` resume a hierarquia de evidências usada para validar o circuito de indução.

<!--en:53e70893-->
:Evidências para a interpretação de cabeça de indução, por nível.

<!--en:513c843a-->
| verificação nesta seção | nível de evidência | conclusão sustentada | limitação restante |

<!--en:7bd7c8ae-->
| perda nas cópias posteriores | comportamental | dois blocos resolvem a tarefa de tokens repetidos; um não | não identifica nenhum componente |

<!--en:dc1997fb-->
| mudança de período | intervenção na entrada | o modelo de período fixo usa posição, não conteúdo | altera a tarefa além da entrada |

<!--en:43077ecc-->
| pontuações das cabeças | ativação | as cabeças atendem com os deslocamentos previstos | omite a transformação dos valores |

<!--en:3bf5165d-->
| matriz de cópia | pesos e ativações médias | os circuitos OV do bloco 2 copiam tokens | também presente em um modelo que não recupera |

<!--en:1bce30ca-->
| ablação de cabeças | intervenção em componentes | a predição nas cópias posteriores exige todo o bloco 1, não apenas suas cabeças de token anterior, e as cabeças de indução do bloco 2 | zerar desloca o fluxo para fora de sua distribuição de treinamento |

<!--en:30ac03ff-->
## Resumo

<!--en:063b2e90-->
Cada cabeça de atenção atua sobre o fluxo residual por meio de duas matrizes de posto no máximo $d_h$: um **circuito QK** $\mathbf{W}_q^\top \mathbf{W}_k$, que governa onde ela presta atenção, e um **circuito OV** $\mathbf{W}_o \mathbf{W}_v$, que governa qual vetor ela escreve na posição de destino. Uma única camada de atenção consegue representar bigramas e trigramas com salto (incluindo cópia de um único token), ao passo que completar padrões inéditos em contexto $[\mathrm{A}][\mathrm{B}] \ldots [\mathrm{A}] \to [\mathrm{B}]$ exige pelo menos duas camadas para que uma **cabeça de token anterior** e uma **cabeça de indução** de correspondência e cópia possam compor-se através do fluxo residual. Treinado em padrões aleatórios repetidos de período variável, um modelo de dois blocos passa por uma transição de fase abrupta até superar $90\%$ de acurácia em contexto, enquanto um período fixo permite que um modelo de um bloco explore um atalho posicional frágil. Estabelecer o que uma cabeça calcula na prática exige, portanto, combinar sondas de padrões de atenção, inspeção de pesos OV e ablações causais de cabeças.

<!--en:2294243a-->
## Exercícios

<!--en:b68fb3bc-->
1. **Bigramas com pesos compartilhados.** Com zero blocos, o logit do token $b$ após o token $a$ é $\mathbf{e}_b^\top \mathbf{e}_a$, de modo que apenas a geometria dos embeddings determina qual sucessor o modelo prefere. Chame $b$ de *principal sucessor* de $a$ quando $\mathbf{e}_b^\top \mathbf{e}_a$ for o maior logit daquela linha, e suponha que não haja empates.
    1. Mostre que, se todos os embeddings tiverem a mesma norma, o principal sucessor de cada token será o próprio token.
    1. Abandone a hipótese de normas iguais. Mostre que um token $b \neq a$ só pode ser o principal sucessor de $a$ se $\|\mathbf{e}_b\| >
       \|\mathbf{e}_a\|$, e conclua que os principais sucessores não podem formar um ciclo $a_1 \to a_2 \to \cdots \to a_k \to a_1$ com $k \geq 2$.
    1. Suponha que em um corpus o sucessor mais frequente do caractere `t` seja `h`, o de `h` seja `e`, o de `e` seja o espaço e o do espaço seja `t`. Mostre que nenhum modelo de zero blocos reproduz os quatro como principais sucessores, por mais tempo que seja treinado.
    1. Em um modelo de um bloco, toda cabeça na primeira posição atende apenas a essa posição. Escreva os logits ali como $\mathbf{E}\mathbf{M}
       \mathbf{e}_{x_0}$ para uma matriz $\mathbf{M}$ construída a partir dos circuitos OV, e explique por que nenhuma das restrições dos itens anteriores se aplica a $\mathbf{E}\mathbf{M}\mathbf{E}^\top$.
   :exlabel:`ex_what-attention-computes-tied-bigrams`

<!--en:40336399-->
1. **Caminhos através de dois blocos.** Fixe os padrões de atenção de um modelo com $N$ blocos de $H$ cabeças em uma sequência de $T$ tokens, e escreva $\mathbf{A}^{\ell m}$ para a matriz $T \times T$ cujos elementos são $\alpha_{ij}^{\ell m}$.
    1. Expanda os logits da :eqref:`eq_stream-update` para $N = 2$ em uma soma de termos de caminho. Mostre que o caminho através da cabeça $m$ do bloco 1 e da cabeça $m'$ do bloco 2 atua como uma única cabeça com padrão $\mathbf{A}^{2m'}\mathbf{A}^{1m}$ e circuito OV $\mathbf{W}_{\mathrm{OV}}^{2m'}\mathbf{W}_{\mathrm{OV}}^{1m}$, e limite o posto desse circuito.
    1. Conte os termos de caminho para $N$ blocos e avalie essa contagem para `model_two`.
    1. Em um modelo treinado, os padrões do bloco 2 não são fixos: eles dependem de $\mathbf{h}^{(1)}$ por meio do circuito QK do bloco 2. Substitua $\mathbf{h}_i^{(1)}$ e $\mathbf{h}_j^{(1)}$ na pontuação da :eqref:`eq_qkov` e agrupe os termos conforme o lado da consulta, o lado da chave ou ambos contenham a saída de uma cabeça do bloco 1. Esses termos são chamados de *composição Q* e *composição K*, e o caminho do primeiro item é a *composição V* :cite:`Elhage.Nanda.Olsson.ea.2021`. De qual tipo de termo depende o circuito de indução da :numref:`fig_induction-circuit`?
    1. Mostre que dois blocos conseguem fazer correspondência pelo prefixo de dois tokens $(x_{i-1}, x_i)$ quando o bloco 1 contém cabeças que atendem aos deslocamentos $-1$ e $-2$, e dê o nome do termo de composição que transporta cada metade da correspondência.
   :exlabel:`ex_what-attention-computes-paths`

<!--en:4af21001-->
1. [code] **O atalho sem vieses.** O modelo de deslocamento fixo da :numref:`subsec_fixed-offset-shortcut` possui vieses nas projeções.
    1. Sejam a consulta e a chave de uma cabeça antes da rotação os mesmos vetores constantes $\mathbf{q}$ e $\mathbf{k}$ em todas as posições. Mostre, usando $\mathbf{R}_i^\top \mathbf{R}_j = \mathbf{R}_{j-i}$, que a pontuação depende apenas do deslocamento $j - i$, e explique como $\mathbf{q}$ e $\mathbf{k}$ podem ser escolhidos para que a pontuação seja máxima no deslocamento $-31$.
    1. Sem vieses, toda consulta e chave é uma função linear do fluxo. O que os embeddings dos tokens precisam conter para que uma cabeça produza consultas e chaves quase constantes?
    1. Treine três vezes o modelo de um bloco do texto com `bias=False` e relate a acurácia na segunda cópia e a atenção de cada cabeça no deslocamento 31. Com que confiabilidade o atalho se forma sem vieses, e ele sobrevive à sonda de período 24?
   :exlabel:`ex_what-attention-computes-shortcut-bias`

<!--en:3fe27ab2-->
1. **Pesos que não mudam nada.** A saída de uma cabeça na consulta $i$ é $\mathbf{W}_{\mathrm{OV}} \sum_j \alpha_{ij}\, \mathbf{h}_j$ pela :eqref:`eq_stream-update`, e o softmax torna positivo cada peso $\alpha_{ij}$ em uma chave não mascarada. :citet:`Jain.Wallace.2019` constataram que, em classificadores de texto treinados, distribuições de atenção bastante diferentes frequentemente deixam a predição inalterada, e concluíram que pesos de atenção não explicam predições.
    1. Mostre que as distribuições de atenção sobre $n$ chaves que produzem a mesma saída da cabeça que $\boldsymbol{\alpha}_i$ contêm, em torno de $\boldsymbol{\alpha}_i$, um pedaço de subespaço afim de dimensão pelo menos $n - 1 - d_h$. Avalie essa cota para a última consulta de uma entrada de 63 tokens em `model_two`.
    1. As alternativas do primeiro item são construídas para uma entrada por vez, assim como as de :citet:`Jain.Wallace.2019`. :citet:`Wiegreffe.Pinter.2019` argumentaram que uma alternativa só depõe contra uma explicação se um único modelo treinado produzir tais alternativas em todas as entradas mantendo quase as mesmas predições. Explique por que a contagem de dimensões do primeiro item nada diz sobre a existência de tal modelo, e descreva um experimento que decidiria essa questão para `model_two`.

<!--en:e95788ec-->
1. [code] **Ablação por zero e pela média.** As ablações da :numref:`subsec_head-ablation` zeram a saída de uma cabeça.
    1. Explique por que zerar as colunas de `proj` correspondentes a uma cabeça remove exatamente a contribuição daquela cabeça para o fluxo residual. Quando uma cabeça do bloco 1 é removida, quais padrões de atenção permanecem inalterados e quais podem mudar?
    1. A saída de uma cabeça nunca é zero no treinamento, de modo que zerá-la leva o fluxo a estados que o modelo não viu. A *ablação pela média* substitui a saída $\mathbf{o}_m$ da cabeça $m$ por sua média $\bar{\mathbf{o}}_m$ sobre posições e sequências. Implemente-a: construa um `TinyCharLM` com `bias=True`, copie para ele os pesos de `model_two` com vieses nulos em `qkv`, zere as colunas da cabeça $m$ em `proj` e defina o viés de `proj` como o produto dessas colunas, antes de zerá-las, por $\bar{\mathbf{o}}_m$. Repita as ablações do texto. Remover as cabeças do bloco 1 que não são de token anterior ainda quebra a recuperação, e qual das duas leituras da :numref:`subsec_head-ablation` a resposta sustenta?
    1. Remova isoladamente a segunda cabeça de indução mais forte do bloco 2. Compare a soma dos dois aumentos individuais na perda das cópias posteriores com o aumento obtido quando ambas as cabeças são removidas juntas. O que essa comparação indica sobre como as cabeças dividem o trabalho?
    1. Quais limitações na :numref:`tab_induction-evidence` a ablação pela média elimina, e quais permanecem?
   :exlabel:`ex_what-attention-computes-circuit-ablation`

<!--en:88d071d9-->
1. [code] **Composição K nos pesos.** ● A correspondência da cabeça de indução funciona porque o circuito QK do bloco 2 lê o que o circuito OV do bloco 1 escreveu no fluxo.
    1. Para cada par formado pela cabeça $m$ do bloco 1 e pela cabeça $m'$ do bloco 2 de `model_two`, calcule a matriz $64 \times 64$
       $$\mathbf{E}\, \mathbf{W}_{\mathrm{QK}}^{2m'}\, \mathbf{W}_{\mathrm{OV}}^{1m}\, \mathbf{E}^\top,$$
       cujo elemento $(a, b)$ pontua um token de consulta $a$ contra uma chave cujo predecessor foi $b$. Meça a fração de linhas cujo maior elemento está na diagonal, tal como o teste de cópia da :eqref:`eq_copy-matrix` faz para a cópia.
    1. Compare com o caminho direto $\mathbf{E}\,
       \mathbf{W}_{\mathrm{QK}}^{2m'}\, \mathbf{E}^\top$ das mesmas cabeças do bloco 2. Quais pares de cabeças transportam a correspondência, e eles concordam com as pontuações baseadas em atenção de `head_scores`?
    1. Esse cálculo ignora a rotação que o RoPE aplica dentro do circuito QK. Inclua a rotação relativa $\mathbf{R}_{j-i}$ para um deslocamento fixo e verifique se fazer isso no deslocamento $-23$ altera a ordenação dos pares.
   :exlabel:`ex_what-attention-computes-k-composition`

<!--en:d7c763f0-->
1. [code] **Uma cabeça que dá um passo de gradiente.** ● Cabeças de indução aprendem a partir do contexto copiando. Um modelo também pode inferir uma regra a partir de exemplos rotulados em seu contexto. Considere uma sequência contendo pares $(\mathbf{x}_i,
   y_i)$, $i = 1, \ldots, n$, com $\mathbf{x}_i \in
   \mathbb{R}^p$ normal padrão e $y_i = \mathbf{w}^\top \mathbf{x}_i$ para um vetor $\mathbf{w}$ sorteado do zero a cada sequência, seguidos por uma consulta $\mathbf{x}_q$ cujo rótulo deve ser previsto.
    1. Mostre que um passo de descida de gradiente em $\frac{1}{2}\sum_i (y_i -
       \mathbf{w}^\top \mathbf{x}_i)^2$, iniciado em $\mathbf{w} =
       \mathbf{0}$ com taxa de aprendizado $\eta$, prevê $\hat{y}_q = \eta
       \sum_i y_i\, \mathbf{x}_i^\top \mathbf{x}_q$. Leia essa expressão como atenção sem softmax: o que faz o papel da consulta, das chaves e dos valores? Compare-a com a atenção linear da :numref:`sec_windowed-linear-attention` com mapa de características $\phi(\mathbf{x}) = \mathbf{x}$.
    1. Atribua a cada exemplo o token $\mathbf{z}_i = [\mathbf{x}_i; y_i] \in
       \mathbb{R}^{p+1}$ e à consulta o token $\mathbf{z}_q =
       [\mathbf{x}_q; 0]$. Escolha os mapeamentos de consulta, chave e valor de uma cabeça sem softmax de modo que sua saída no token de consulta seja $\hat{y}_q$. Por que não importa o fato de o token de consulta também atender a si mesmo? Implemente a cabeça e confira-a contra o passo de gradiente. Os pesos da cabeça dependem de $\mathbf{w}$?
    1. Com $\eta = 1/n$, mostre que o passo resulta em $\mathbf{w}_1 =
       \big(\frac{1}{n}\sum_i \mathbf{x}_i \mathbf{x}_i^\top\big)
       \mathbf{w}$ e que $\mathbb{E}\,\|\mathbf{w}_1 - \mathbf{w}\|^2 =
       \frac{p+1}{n}\|\mathbf{w}\|^2$. Dica: para $\mathbf{x}$ normal padrão, $\mathbb{E}[(\mathbf{x}^\top \mathbf{w})^2
       \|\mathbf{x}\|^2] = (p+2)\|\mathbf{w}\|^2$. Conclua que o erro quadrático esperado de $\hat{y}_q$, relativo à variância de $y_q$, é $(p+1)/n$.
    1. Para $p = 8$, meça o erro relativo sobre 500 sequências para $n =
       10$, 100 e 1000 e compare-o com a predição $9/n$. Para $n =
       10$, como a cabeça se compara com prever sempre zero?
   :exlabel:`ex_what-attention-computes-in-context-regression`

<!--en:dabe3f69-->
1. [extended] **Cabeças de indução em texto.** ●● :citet:`Olsson.Elhage.Nanda.ea.2022` associam a formação de cabeças de indução em modelos de linguagem a um ganho abrupto de aprendizado em contexto, medido como a queda na perda das posições iniciais para as posições finais do contexto. Teste isso no modelo em nível de bytes da :numref:`subsec_pos-experiment`.
    1. Treine `d2l.TinyCharLM` com `pos='rope'` nos bytes do WikiText-103 da :numref:`subsec_pos-experiment` em 30 rodadas de 100 passos de `d2l.train_steps`. Após cada rodada, registre duas grandezas. A primeira é a maior pontuação de alvo de indução de uma cabeça do bloco 2 em sequências aleatórias repetidas sobre o vocabulário do texto com comprimentos de padrão de 16 a 32, calculada com `head_scores`. A segunda é o ganho em contexto: a perda de validação nas posições-alvo de 0 a 15 menos a perda nas posições de 96 a 127.
    1. Trace ambas as grandezas em função do passo de treinamento. A pontuação de indução e o ganho em contexto sobem na mesma janela?
    1. Após o treinamento, remova com `ablate` as cabeças do bloco 2 com as maiores pontuações de indução e meça novamente o ganho em contexto e a perda de validação. Quanto desse ganho essas cabeças carregam?
    1. As sequências aleatórias repetidas não contêm estrutura além da repetição, enquanto o texto repete palavras e expressões a distâncias irregulares. Quais de seus resultados mudariam se o texto não contivesse palavras repetidas, e por quê?
   :exlabel:`ex_what-attention-computes-text`

<!--en:03980222-->
[Discussões](https://d2l.discourse.group/t/36773)

<!--en:9e19b826-->
Circuitos de Atenção: O Fluxo Residual, Decomposição QK/OV e Cabeças de Indução<br>**fluxo residual · circuitos QK e OV · trigramas com salto · cabeças de indução de duas camadas · ablação causal de cabeças · aprendizado em contexto**

<!--en:1bfbdb4d-->
::: {.slide title="Por Que Mapas de Calor de Atenção Sozinhos Não Explicam uma Cabeça"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:fb9908ea-->
- **Um atalho posicional pode imitar a recuperação:** um modelo de 1 bloco treinado em sequências de 64 tokens que repetem um padrão aleatório de 32 tokens alcança **$100\%$ de acurácia** na segunda cópia olhando $31$ posições para trás.

<!--en:10bc21cc-->
- **Testar no período 24 expõe a ilusão:** avaliado em padrões de 24 tokens, sua acurácia cai para **$1.6\%$ (acaso)** porque suas cabeças continuam olhando cegamente para o deslocamento $-31$.

<!--en:52559156-->
::: {.slide title="Decompondo a Saída Multicabeça em uma Soma sobre Cabeças"}

<!--en:04d93862-->
[Decomposição Aditiva por Cabeças]{.kicker}

<!--en:fb205b2d-->
- Particionar $\mathbf{W}_o \in \mathbb{R}^{d \times H d_h}$ em $H$ fatias de colunas $\mathbf{W}_o^m \in \mathbb{R}^{d \times d_h}$ reescreve a atenção multicabeça como uma soma de $H$ atualizações independentes:
  $$\sum_{m=1}^H \mathbf{W}_o^m \mathbf{u}_m = \sum_{m=1}^H \sum_{j \le i} \alpha_{ij}^m\,\big(\mathbf{W}_o^m \mathbf{W}_v^m\big)\,\mathbf{h}_j$$

<!--en:fe47a2e6-->
- **Apenas o produto $\mathbf{W}_o^m \mathbf{W}_v^m$ importa:** a projeção de valor $\mathbf{W}_v^m$ e a fatia de saída $\mathbf{W}_o^m$ atuam exclusivamente por meio de seu produto de posto $d_h$.

<!--en:2cc4a47a-->
::: {.slide title="Cada Cabeça Corresponde a Duas Matrizes de Posto d_h: QK e OV"}

<!--en:8475a0cd-->
[Circuitos QK e OV]{.kicker}

<!--en:4a6019dd-->
- Cada cabeça de atenção de largura $d_h$ é completamente especificada por duas matrizes $d \times d$ de posto $\le d_h$ (Elhage et al., 2021):
  $$\mathbf{W}_{\mathrm{QK}} = \mathbf{W}_q^\top \mathbf{W}_k, \qquad \mathbf{W}_{\mathrm{OV}} = \mathbf{W}_o \mathbf{W}_v$$

<!--en:5eeec445-->
- **Circuito QK ($\mathbf{W}_{\mathrm{QK}}$):** forma bilinear que governa *onde* a cabeça presta atenção ($\alpha_{ij}$).

<!--en:8c094dee-->
- **Circuito OV ($\mathbf{W}_{\mathrm{OV}}$):** operador linear que governa *qual* vetor $\mathbf{W}_{\mathrm{OV}}\mathbf{h}_j$ é somado ao destino $i$.

<!--en:f02695e8-->
::: {.slide title="O Fluxo Residual como Barramento de Comunicação Compartilhado"}

<!--en:50f47a36-->
[O Fluxo Residual]{.kicker}

<!--en:40e02f78-->
- Partindo do embedding do token $\mathbf{h}_i^{(0)} = \mathbf{e}_{x_i}$, cada bloco $\ell = 1, \ldots, N$ soma as saídas de suas cabeças diretamente a um vetor acumulado na posição $i$:
  $$\mathbf{h}_i^{(\ell)} = \mathbf{h}_i^{(\ell-1)} + \sum_{m=1}^H \sum_{j \le i} \alpha_{ij}^{\ell m}\,\mathbf{W}_{\mathrm{OV}}^{\ell m}\,\mathbf{h}_j^{(\ell-1)}$$

<!--en:27aba8c1-->
- **Canal compartilhado de leitura e escrita:** cada cabeça lê subespaços de $\mathbf{h}^{(\ell-1)}$ por meio de seus circuitos QK e OV e soma seu resultado de volta em $\mathbf{h}^{(\ell)}$, terminando nos logits de saída compartilhados $\mathbf{z}_i = \mathbf{E}\,\mathbf{h}_i^{(N)}$.

<!--en:19d34c3d-->
![Cada cabeça lê fluxos residuais anteriores por meio de seu circuito QK e escreve aditivamente por meio de seu circuito OV.](../img/mdl-attention-residual-stream.svg){.nostretch width=100%}

<!--en:d2c382f2-->
::: {.slide title="O Que 0 e 1 Camadas de Atenção Conseguem Expressar"}

<!--en:f7765c9c-->
[Expressividade por Profundidade]{.kicker}

<!--en:9453bd78-->
- Expandir o fluxo residual para $N = 1$ revela termos de bigramas de 0 camadas e de trigramas com salto de 1 camada:
  $$\mathbf{z}_i = \mathbf{E}\,\mathbf{e}_{x_i} + \sum_{m=1}^H \sum_{j \le i} \alpha_{ij}^m\,\mathbf{E}\,\mathbf{W}_{\mathrm{OV}}^m\,\mathbf{e}_{x_j}$$

<!--en:16e7e78b-->
- **Zero blocos ($N = 0$):** tabela simétrica $\mathbf{E}\mathbf{E}^\top$ (incapaz de expressar ciclos assimétricos).

<!--en:059fe3a8-->
- **Um bloco ($N = 1$):** trigramas com salto $x_j \ldots x_i \to x_{\textrm{next}}$, mas **incapaz** de completar padrões inéditos $[\mathrm{A}][\mathrm{B}] \ldots [\mathrm{A}] \to [\mathrm{B}]$ porque a chave de $[\mathrm{B}]$ nada sabe sobre seu predecessor $[\mathrm{A}]$.

<!--en:cf3141ad-->
::: {.slide title="Duas Camadas Formam uma Cabeça de Indução via Composição K"}

<!--en:b7379725-->
[O Circuito de Indução de Duas Camadas]{.kicker}

<!--en:d1b9888c-->
- Completar $[\mathrm{A}][\mathrm{B}] \ldots [\mathrm{A}]$ $\to$ $[\mathrm{B}]$ requer **duas camadas compondo-se pelo caminho das chaves (composição K)**:

<!--en:cae5455d-->
- **Camada 1 (cabeça de token anterior):** usa a preferência de deslocamento do RoPE para atender $1$ passo atrás ($j - 1$) e escreve $\mathbf{W}_{\mathrm{OV}}^{1}\,\mathbf{e}_{[\mathrm{A}]}$ no fluxo residual $\mathbf{h}_j^{(1)}$ na posição $j$ de $[\mathrm{B}]$.

<!--en:e2490500-->
- **Camada 2 (cabeça de indução):** seu circuito QK compara a consulta atual $\mathbf{e}_{[\mathrm{A}]}$ com essa característica de chave gravada em $\mathbf{h}_j^{(1)}$ ($\mathbf{e}_{[\mathrm{A}]}^\top \mathbf{W}_{\mathrm{QK}}^{2}\mathbf{W}_{\mathrm{OV}}^{1}\mathbf{e}_{[\mathrm{A}]}$), e seu circuito OV copia $x_j = [\mathrm{B}]$ para os logits de saída.

<!--en:aa649f97-->
![Um circuito de indução de duas camadas compõe uma cabeça de token anterior na camada 1 com uma cabeça de correspondência e cópia na camada 2.](../img/mdl-attention-induction-circuit.svg){.nostretch width=100%}

<!--en:5331eb5f-->
::: {.slide title="Benchmark Sintético: Padrões Repetidos de Tokens Aleatórios"}

<!--en:49023aac-->
[Isolando a Recuperação em Contexto]{.kicker}

<!--en:2a268c83-->
A descida de gradiente encontra esse circuito? Cada sequência repete lado a lado um padrão aleatório de comprimento $L \in [L_{\min}, L_{\max}]$ ao longo de $64$ tokens:

<!--en:9f9025b6-->
- **Primeira cópia imprevisível ($t \le L$):** cada padrão é novo, de modo que o primeiro período permanece no nível do acaso (entropia cruzada $\log 64 \approx 4.16\text{ nats}$, acurácia $1/64 \approx 1.6\%$). O mesmo ocorre no token de reinício em $t = L$: nada se repetiu ainda.

<!--en:2fcd1fab-->
- **Cópias posteriores previsíveis ($t > L$):** uma vez que o padrão se repete, cada token pode ser previsto a partir do contexto buscando-se a ocorrência anterior.

<!--en:8bda1cd7-->
::: {.slide title="Armadilha: O Atalho Posicional de Deslocamento Fixo"}

<!--en:03853197-->
[Por Que Períodos Fixos Enganam]{.kicker}

<!--en:cf794029-->
O que acontece se treinarmos um modelo de **um bloco** (`num_blks=1, bias=True`) em sequências com período de padrão *fixo* $L = 32$?

<!--en:0f4800bc-->
**Armadilha mecanicista:** em $L = 32$, o modelo de 1 bloco atinge acurácia $1.00$ (cerca de $0.1\text{ nats}$) usando consultas e chaves de viés constante sob RoPE para atender puramente ao deslocamento fixo $j - i = -31$. Testado no período $L = 24$ (alvo no deslocamento $-23$), suas cabeças ainda colocam mais de $0.9$ de sua massa no deslocamento $-31$ e a acurácia cai para $0.02$, que é o nível do acaso.

<!--en:3fc4e0a1-->
::: {.slide title="Períodos Variáveis Forçam a Indução Baseada em Conteúdo"}

<!--en:6b1f0238-->
[Experimento de 1 Bloco vs. 2 Blocos]{.kicker}

<!--en:83be1b7a-->
Amostrar o período uniformemente de $L \in \{16, \ldots, 32\}$ a cada sequência destrói qualquer atalho de deslocamento fixo. Treinamos três execuções de 2 blocos e um controle de 1 bloco (`bias=False`) por $5{,}000$ passos do Adam:

<!--en:cb4da30b-->
- **Dois blocos resolvem a recuperação:** todas as três sementes de 2 blocos caem abaixo de $1\text{ nat}$ entre os passos $1{,}000$ e $3{,}000$, alcançando cerca de $0.2$–$0.4\text{ nats}$ e mais de $90\%$ de acurácia nas cópias posteriores.

<!--en:ab685f42-->
- **Um bloco falha:** o controle de 1 bloco estagna acima de $3.5\text{ nats}$ (cerca de $10\%$ de acurácia) — tudo o que ele consegue fazer é reforçar o conjunto de unigramas dos tokens que apareceram em algum ponto do prefixo.

<!--en:035588c3-->
::: {.slide title="Transição de Fase Durante a Formação da Cabeça de Indução"}

<!--en:e7406901-->
[Dinâmica de Treinamento]{.kicker}

<!--en:3476cd74-->
- **Queda abrupta da perda:** por bem mais de mil passos, o modelo de 2 blocos permanece em um platô próximo de $4\text{ nats}$, mal abaixo do acaso; assim que a saída OV do bloco 1 alinha-se ao circuito QK do bloco 2, a perda nas cópias posteriores despenca mais de $3\text{ nats}$.

<!--en:3fccc64c-->
- **Efeito colateral na primeira cópia:** a perda na primeira cópia *sobe* ligeiramente acima de $\log 64 \approx 4.16$ exatamente na transição de fase: uma vez que a indução dispara, um token que se repita por acaso dentro do primeiro período faz o modelo prever seu sucessor anterior.

<!--en:d6b70a45-->
::: {.slide title="Nível de Evidência 1: Inspecionando Mapas de Calor de Atenção"}

<!--en:a33ee4fe-->
[Padrões de Ativação]{.kicker}

<!--en:c2c76712-->
- Avaliar `model_two` em uma sequência de teste de período $L = 24$ revela duas assinaturas geométricas distintas nos dois blocos:

<!--en:7ece2c6d-->
- **Bloco 1 (linha superior):** várias cabeças formam uma faixa subdiagonal em $j = i - 1$ (**cabeças de token anterior**).

<!--en:92758ec7-->
- **Bloco 2 (linha inferior):** assim que a segunda cópia começa em $i \ge 24$, todas as quatro cabeças formam uma faixa diagonal paralela em $j = i + 1 - L = i - 23$ (**cabeças de indução**).

<!--en:4e7cc7bd-->
::: {.slide title="Quantificando Pontuações de Cabeças de Token Anterior e de Indução" layout="tall-output"}

<!--en:d8f4914a-->
[Métricas Agregadas de Atenção]{.kicker}

<!--en:0db6a195-->
`head_scores` calcula a média do peso de atenção de cada cabeça no token anterior ($j = i - 1$) e no alvo variável de indução ($j = i + 1 - L$ para $i \ge L$) sobre $256$ sequências com $L \in \{16, \ldots, 32\}$:

<!--en:88a56f13-->
- **Divisão clara de tarefas:** em todas as execuções, o bloco 1 tem $1$–$3$ cabeças de token anterior (pontuações de cerca de $0.3$ a $0.99$) e no máximo $0.02$ de pontuação de indução, enquanto as cabeças do bloco 2 concentram até $\approx 0.6$ de sua massa diretamente no alvo móvel $i + 1 - L$ (contra $\approx 0.025$ ao acaso uniforme).

<!--en:5d95262c-->
::: {.slide title="Nível de Evidência 2: Lendo a Matriz de Cópia OV"}

<!--en:2c4e4ec6-->
[Análise de Circuitos no Espaço de Pesos]{.kicker}

<!--en:c01b2198-->
- Atender à posição $j$ só prevê o token $x_j$ se o circuito OV do bloco 2 reforçar o logit de $x_j$:
  $$C_{ab} \stackrel{\textrm{def}}{=} \mathbf{e}_b^\top \mathbf{W}_{\mathrm{OV}}\,\bar{\mathbf{h}}_a$$

<!--en:e96216e6-->
- **Assinatura de cópia:** se o circuito OV copia a identidade do token, o maior elemento na linha $a$ fica na diagonal ($b = a$) em quase $100\%$ dos $64$ tokens (contra $1/64 \approx 0.02$ na inicialização aleatória).

<!--en:586f71ce-->
::: {.slide title="Resultados da Matriz de Cópia OV e Duas Sutilezas Cruciais" layout="tight"}

<!--en:d10a7fc2-->
[Resultados da Inspeção de Pesos]{.kicker}

<!--en:f9c0b043-->
- **Sutileza 1 (fluxo vs. embeddings):** a matriz OV do bloco 2 copia quase perfeitamente (fração diagonal de $0.9$–$1.0$) no fluxo do bloco 1 $\bar{\mathbf{h}}_a$, mas com menor confiabilidade (variando de $0.3$ a quase $1.0$) nos embeddings brutos $\mathbf{e}_a$ — o bloco 2 também lê características transformadas pelos circuitos OV do bloco 1 (**composição V**).

<!--en:56a41d84-->
- **Sutileza 2 (cópia $\neq$ recuperação):** o modelo de 1 bloco *também* possui uma matriz de cópia OV quase perfeitamente diagonal (fração $\approx 1.00$), mas obtém apenas $10\%$ de acurácia porque seu circuito QK não consegue localizar o alvo.

<!--en:11ee6dbd-->
::: {.slide title="Nível de Evidência 3: Ablações Causais de Cabeças"}

<!--en:698dec90-->
[Intervenções em Componentes]{.kicker}

<!--en:550489bb-->
Correlação em mapas de atenção ou pesos não é causalidade. Para testar quais cabeças são causalmente necessárias, `ablate` zera a fatia de projeção de saída $\mathbf{W}_o^m$ das cabeças selecionadas:

<!--en:dbe88289-->
- **Remoção aditiva exata:** como o bloco $\ell$ soma $\sum_{m=1}^H \mathbf{W}_o^m \mathbf{u}_m$ ao fluxo residual, zerar $\mathbf{W}_o^m$ remove a contribuição da cabeça $m$ mantendo todas as demais cabeças intactas.

<!--en:1bf71c52-->
- **Desenho experimental:** no bloco 1, comparamos a remoção das cabeças de token anterior (pontuação $> 0.2$) com a remoção de todas as *demais* cabeças do bloco 1; no bloco 2, removemos cumulativamente as $k \in \{1, 2, 3, 4\}$ principais cabeças de indução.

<!--en:dbf62909-->
::: {.slide title="Resultados da Ablação: Necessidade, Redundância e Surpresas" layout="tall-output"}

<!--en:9396f57c-->
[Interpretando Intervenções]{.kicker}

<!--en:4e79ed2a-->
- **1. As cabeças de token anterior do bloco 1 são necessárias:** removê-las reduz a acurácia de mais de $0.9$ para menos de $0.2$.

<!--en:ec1d9ea7-->
- **2. Surpresa — as cabeças “inertes” do bloco 1 também são necessárias:** removê-las reduz a acurácia para menos de $0.15$: o circuito de cópia OV do bloco 2 depende da transformação de fluxo realizada por elas (a ablação por zero também desloca as normas do fluxo para fora da distribuição).

<!--en:7e284b42-->
- **3. Redundância no bloco 2:** remover apenas a cabeça de indução mais forte mantém a acurácia em $0.7$–$0.9$; todas as quatro cabeças do bloco 2 dividem a carga de indução e precisam ser removidas em conjunto para cair ao nível do acaso.

<!--en:feb78033-->
::: {.slide title="Aprendizado em Contexto: Generalizando para Padrões Não Vistos"}

<!--en:aa006219-->
[Completamento de Padrões com uma Exposição]{.kicker}

<!--en:0f3c7333-->
- Com $64^{24} \approx 2.2 \times 10^{43}$ padrões possíveis de comprimento $24$, o modelo nunca viu nenhum padrão de teste durante o treinamento, e todas as transições de tokens são igualmente prováveis a priori.

<!--en:33c9b25f-->
- **Primeira cópia ($t < 24$):** a acurácia permanece no baseline do acaso $1/64 \approx 0.016$.

<!--en:d253f70d-->
- **Segunda cópia ($t \ge 25$):** salta de imediato para cerca de $0.8$ e supera $0.90$ em poucas posições, a partir de uma *única* exposição em contexto. (No reinício exato $t = 24$, a correspondência de conteúdo ainda não viu um token repetido.)

<!--en:51737fdf-->
::: {.slide title="Dissecando o Erro Restante: Tokens Repetidos"}

<!--en:2362901c-->
[Além da Correspondência de um Único Token]{.kicker}

<!--en:1e62e7eb-->
Por que a acurácia após o reinício estabiliza alguns pontos abaixo de $100\%$? Quando um token ocorre $K > 1$ vezes dentro do padrão de $L$ tokens com diferentes sucessores, comparar apenas o token atual é ambíguo:

<!--en:a5c9ca9c-->
Nos tokens únicos do padrão ($K = 1$, $70\%$ das posições), `model_two` alcança **$0.97$–$1.00$ de acurácia**; nos tokens repetidos ($K > 1$, $30\%$ das posições), atinge cerca de **$0.7$–$0.9$**, superando a correspondência uniforme de token único ($0.47$) ao combinar contexto de prefixo de múltiplos tokens e preferências de distância do RoPE.

<!--en:798a8699-->
::: {.slide title="Descida de Gradiente em Contexto via Atenção Linear"}

<!--en:164612c3-->
[Além da Cópia]{.kicker}

<!--en:799acb9d-->
- Uma única cabeça de atenção linear também pode executar **um passo de descida de gradiente** em uma tarefa de regressão em contexto $\mathcal{D} = \{(\mathbf{x}_i, y_i)\}_{i=1}^n$ (Oswald et al., 2023):
  $$\mathbf{w}_1 = \eta \sum_{i=1}^n y_i\,\mathbf{x}_i \;\Longrightarrow\; \hat{y}_q = \sum_{i=1}^n (\mathbf{x}_q^\top \mathbf{x}_i)\,(\eta y_i)$$

<!--en:1beea685-->
- Empacotar os exemplos como $\mathbf{z}_i = [\mathbf{x}_i; y_i]$ e a consulta como $\mathbf{z}_q = [\mathbf{x}_q; 0]$ calcula $\hat{y}_q$ em uma única passagem direta sem atualizar os pesos do modelo.

<!--en:3dc26334-->
::: {.slide title="Hierarquia de Evidências Mecanicistas"}

<!--en:2f9a0648-->
[Metodologia de Interpretabilidade]{.kicker}

<!--en:ef6d62ff-->
Nossa investigação sobre cabeças de indução ilustra por que estabelecer o que um circuito calcula exige uma hierarquia de evidências em múltiplos níveis:

<!--en:2afb821a-->
| Sonda diagnóstica | Nível de evidência | O que estabelece | O que deixa em aberto / limitação |

<!--en:165f6123-->
| **1. Perda nas cópias posteriores** | Comportamental | Dois blocos resolvem repetição de período variável; um não consegue | Não identifica nenhum componente ou algoritmo interno |

<!--en:198df1a6-->
| **2. Mudança de período ($32$ $\to$ $24$)** | Intervenção na entrada | Expõe o atalho de deslocamento fixo $-31$ do modelo de 1 bloco | Altera a distribuição de entrada junto com a sonda |

<!--en:ece3421d-->
| **3. Pontuações das cabeças de atenção** | Sonda de ativação | Bloco 1 atende a $i-1$; bloco 2 atende a $i+1-L$ | Mostra *para onde* as cabeças olham, não *o que* seus valores transmitem |

<!--en:d67fa1b7-->
| **4. Matriz de cópia OV ($\mathbf{C}$)** | Pesos + fluxo | O circuito OV do bloco 2 reforça o logit do token atendido | Também é diagonal ($\approx 1.00$) no controle de 1 bloco que falha |

<!--en:3fbcb68d-->
| **5. Ablação por zero / média** | Intervenção causal | Ambos os grupos do bloco 1 e as cabeças do bloco 2 são causalmente necessários | A ablação por zero desloca as normas do fluxo (use ablação pela média para verificar) |

<!--en:cb69810b-->
::: {.slide title="Teste de Conceitos: Circuitos, Composição e Sumidouros"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:46d623a0-->
Teste sua compreensão sobre circuitos QK/OV e intervenções mecanicistas:

<!--en:e0190e48-->
1. **Composição Q, K e V:** quando uma cabeça do bloco 2 calcula a pontuação $\mathbf{h}_i^{(1)\top}\mathbf{W}_{\mathrm{QK}}^{2}\mathbf{h}_j^{(1)}$, por que o circuito de indução depende de **composição K** ($\mathbf{e}_{x_i}^\top \mathbf{W}_{\mathrm{QK}}^{2} \mathbf{W}_{\mathrm{OV}}^{1} \mathbf{e}_{x_{j-1}}$) em vez de composição Q?

<!--en:be054e6e-->
2. **Sumidouros de atenção:** em LLMs pré-treinados, muitas cabeças colocam $> 80\%$ de seu peso de atenção logo no primeiro token (`<bos>`) em quase todas as consultas. Quais duas grandezas você deve medir antes de afirmar que `<bos>` carrega informação semântica crítica?

<!--en:80a9ac2a-->
3. **Ciclos de bigramas com zero blocos:** por que um modelo de 0 blocos com logits de embedding/desincorporação compartilhados $\mathbf{z}_i = \mathbf{E}\,\mathbf{e}_{x_i}$ jamais consegue fazer de `t` $\to$ `h` $\to$ `e` $\to$ `␣` $\to$ `t` o principal sucessor previsto de cada token?

<!--en:557b98b6-->
**Respostas:**

<!--en:cb459024-->
1. Porque a consulta no destino $i$ é o próprio token atual $x_i = [\mathrm{A}]$ ($\mathbf{e}_{x_i}$), ao passo que a *chave* na posição de origem $j$ ($x_j = [\mathrm{B}]$) precisa conter a saída OV do bloco 1 codificando que seu predecessor foi $x_{j-1} = [\mathrm{A}]$.

<!--en:5f082b48-->
2. (1) A norma do vetor de saída OV $\|\mathbf{W}_{\mathrm{OV}}\mathbf{h}_{\langle\mathrm{bos}\rangle}\|$ (que é próxima de zero em um **sumidouro de atenção** que absorve massa ociosa do softmax) e (2) a variação na perda sob ablação da cabeça.

<!--en:03759624-->
3. Para que $b \neq a$ supere o autologit de $a$, $\mathbf{e}_a^\top\mathbf{e}_a$, Cauchy–Schwarz exige $\|\mathbf{e}_b\| > \|\mathbf{e}_a\|$, o que não pode valer ao longo de um ciclo fechado $\|\mathbf{e}_{\texttt{t}}\| < \|\mathbf{e}_{\texttt{h}}\| < \|\mathbf{e}_{\texttt{e}}\| < \|\mathbf{e}_{\texttt{␣}}\| < \|\mathbf{e}_{\texttt{t}}\|$.

<!--en:983eec02-->
::: {.slide title="Resumo: Circuitos de Atenção e Cabeças de Indução"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:aeaee6e3-->
| Conceito / circuito | Expressão matemática | Requisito de posto / profundidade | Papel mecanicista em modelos de sequência |

<!--en:1e60822f-->
| **Circuito QK** | $\mathbf{W}_{\mathrm{QK}} = \mathbf{W}_q^\top \mathbf{W}_k$ (ou $\mathbf{W}_q^\top \mathbf{R}_{j-i}\mathbf{W}_k$) | Posto $\le d_h$ ($d \times d$) | Determina *onde* uma cabeça presta atenção ($\alpha_{ij}$) |

<!--en:fdced10b-->
| **Circuito OV** | $\mathbf{W}_{\mathrm{OV}} = \mathbf{W}_o \mathbf{W}_v$ | Posto $\le d_h$ ($d \times d$) | Determina *qual* vetor $\mathbf{W}_{\mathrm{OV}}\mathbf{h}_j$ é escrito no destino $i$ |

<!--en:c27e0c05-->
| **Fluxo residual** | $\mathbf{h}_i^{(\ell)} = \mathbf{h}_i^{(\ell-1)} + \sum_{m, j \le i} \alpha_{ij}^{\ell m}\mathbf{W}_{\mathrm{OV}}^{\ell m}\mathbf{h}_j^{(\ell-1)}$ | Barramento vetorial compartilhado de largura $d$ | Permite que camadas posteriores leiam e componham saídas de cabeças anteriores |

<!--en:de8c0681-->
| **Trigrama com salto** | $\mathbf{E}\,\mathbf{W}_{\mathrm{OV}}^m\,\mathbf{e}_{x_j}$ ponderado por $\alpha_{ij}^m$ | $N = 1$ camada de atenção | Implementa $x_j \ldots x_i \to x_{\textrm{next}}$ e cópia de token único |

<!--en:e6cb6b33-->
| **Circuito de indução** | Composição K $\mathbf{e}_{x_i}^\top \mathbf{W}_{\mathrm{QK}}^{2m'} \mathbf{W}_{\mathrm{OV}}^{1m} \mathbf{e}_{x_{j-1}}$ | **$N \ge 2$ camadas de atenção** | Completa padrões inéditos em contexto $[\mathrm{A}][\mathrm{B}] \ldots [\mathrm{A}]$ $\to$ $[\mathrm{B}]$ |

<!--en:e0c67418-->
| **Matriz de cópia e ablação** | $C_{ab} = \mathbf{e}_b^\top \mathbf{W}_{\mathrm{OV}}\bar{\mathbf{h}}_a$; zerar/tirar média de $\mathbf{W}_o^m$ | Pesos + intervenção | Separa circuitos causais genuínos de sumidouros de atenção e atalhos |
