<!--en:400213f5-->
# Autoatenção e Múltiplas Cabeças

<!--en:cc5898f1-->
Nos exemplos da :numref:`sec_attention-scoring-functions`, as consultas vinham de uma sequência e as chaves e os valores de outra. Um modelo de linguagem apenas decodificador possui uma única sequência: para contextualizar cada token, consultas, chaves e valores precisam todos ser obtidos dessa própria sequência.

<!--en:8d797dd7-->
Considere a frase *“Alice gave Bob the book”*. Interpretar *gave* exige identificar quem deu (*Alice*), quem recebeu (*Bob*) e o objeto entregue (*book*). Na *autoatenção* :cite:`Cheng.Dong.Lapata.2016,Lin.Feng.Santos.ea.2017,Vaswani.Shazeer.Parmar.ea.2017`, cada token projeta sua representação em uma consulta, uma chave e um valor, permitindo que *gave* consulte as demais palavras da frase e agregue seus valores.

<!--en:1a0dcb62-->
Contudo, uma única busca de atenção produz apenas *uma* distribuição de probabilidade por consulta e retorna um único vetor misturado. Como um token pode recuperar vários argumentos distintos sem colapsá-los em uma única média? Primeiro rastreamos uma única cabeça de autoatenção em nossa frase de cinco palavras, depois provamos uma cota inferior de teoria da informação mostrando por que uma cabeça não consegue recuperar dois valores independentes e, por fim, construímos a *atenção multicabeça* e a *atenção de consultas agrupadas* (GQA).

<!--en:0c2e5121-->
## Autoatenção

<!--en:3f14d969-->
Na autoatenção, cada representação de token $\mathbf{x}_i \in \mathbb{R}^d$ (linha $i$ de $\mathbf{X} \in \mathbb{R}^{n \times d}$) desempenha três papéis distintos por meio de projeções lineares aprendidas $\mathbf{W}_q, \mathbf{W}_k \in
\mathbb{R}^{d \times d_h}$ e $\mathbf{W}_v \in \mathbb{R}^{d \times d_v}$: a *consulta* $\mathbf{x}_i\mathbf{W}_q$ especifica o que o token procura, a *chave* $\mathbf{x}_i\mathbf{W}_k$ especifica o que ele oferece a outras consultas e o *valor* $\mathbf{x}_i\mathbf{W}_v$ especifica o conteúdo retornado quando selecionado. Aplicar a atenção de produto escalar escalonado produz uma *cabeça* de atenção de largura $d_h$:

<!--en:2f2a914f-->
### Uma Cabeça em uma Frase

<!--en:e3e04557-->
Para rastrear concretamente a :eqref:`eq_self-attention`, represente cada palavra de *“Alice gave Bob the book”* por um vetor de 9 dimensões que concatena um papel gramatical one-hot 4D (pessoa, ação, coisa ou palavra funcional) e uma identidade de palavra one-hot 5D. Defina $\mathbf{W}_q$ e $\mathbf{W}_k$ para ler apenas o papel 4D em $d_h = 2$ dimensões, e $\mathbf{W}_v$ para extrair o indicador 5D da palavra:

<!--en:23607dad-->
| papel | consulta | chave |

<!--en:18adebdb-->
| pessoa (Alice, Bob) | $(1, -1)$ | $(1, 1)$ |

<!--en:1081ffe0-->
| ação (*gave*) | $(1, 1)$ | $(1, -1)$ |

<!--en:e4a3936a-->
| coisa (book) | $(1, -1)$ | $(1, 1)$ |

<!--en:d3658a0d-->
| palavra funcional (“the”) | $(0, 0)$ | $(0, 0)$ |

<!--en:a236f130-->
Para *gave*, a consulta $(1, 1)$ tem produto escalar $2$ com a chave $(1, 1)$ de cada substantivo e $0$ com *gave* e *“the”*. Dividir por $\sqrt{2}$ fornece pontuações escalonadas de $1.41$ em cada substantivo e $0$ nos demais tokens, que o softmax converte em pesos $e^{1.41}/(3e^{1.41} + 2) \approx 0.29$ por substantivo e $0.07$ em *gave* e *“the”* (:numref:`fig_self-attention`).

<!--en:53fe71d5-->
![Uma cabeça de autoatenção em “Alice gave Bob the book”, com os mapeamentos definidos à mão no código acima ($d_h = 2$). Cada token emite uma consulta, uma chave e um valor. A consulta de *gave*, $(1, 1)$, é pontuada contra cada chave por $\mathbf{q} \cdot \mathbf{k}/\sqrt{2}$; o softmax transforma as pontuações $1.41$ e $0$ nos pesos $0.29$ e $0.07$; a saída de *gave* é a soma ponderada dos valores, que identificam as cinco palavras.](../img/mdl-attention-self-attention.svg)

<!--en:a840f332-->
Inversamente, a consulta $(1, -1)$ de cada substantivo pontua $1.41$ em *gave* (peso $0.51$) e $0$ nos demais tokens, enquanto *“the”* tem consulta nula e atende uniformemente ($0.20$ em todas as cinco palavras). Aplicar uma máscara causal restringe *gave* a *Alice* e a si mesmo, renormalizando suas pontuações $(1.41, 0)$ para $(0.80, 0.20)$.

<!--en:17631875-->
### Mapeamentos Separados para Consultas e Chaves

<!--en:2c869620-->
Por que usar matrizes separadas $\mathbf{W}_q$ e $\mathbf{W}_k$? Se uma única projeção $\mathbf{u}_i = \mathbf{x}_i\mathbf{W}$ servisse tanto como consulta quanto como chave, a matriz de pontuações $s_{ij} = \mathbf{u}_i^\top \mathbf{u}_j / \sqrt{d_h}$ seria simétrica e semidefinida positiva, satisfazendo $s_{ij} \le
\sqrt{s_{ii}\, s_{jj}} \le \max(s_{ii}, s_{jj})$ por Cauchy–Schwarz. Duas coisas tornam-se então impossíveis. Um verbo não poderia procurar um substantivo mais fortemente do que o substantivo procura o verbo, já que $s_{ij} = s_{ji}$. E dois tokens jamais poderiam pontuar um ao outro acima de si mesmos: um verbo só pode preferir substantivos a si próprio se os substantivos tiverem norma maior, mas nesse caso os substantivos preferem a si próprios ao verbo. Projeções separadas para consultas, chaves e valores desacoplam *quem procura*, *quem é encontrado* e *qual conteúdo é transmitido adiante*.

<!--en:99a0ff66-->
## Limites de uma Única Cabeça

<!--en:07b351d6-->
Em nossa frase de cinco palavras, *gave* misturou *Alice*, *Bob* e *book* em uma única média ponderada. Para quantificar o gargalo de ter apenas uma distribuição de atenção por consulta, considere a *tarefa copiar-ambos*: duas posições de origem guardam vetores de valor gaussianos padrão independentes $\mathbf{v}_1,
\mathbf{v}_2 \in \mathbb{R}^{d_v}$ com chaves fixas baseadas apenas em posição, e uma única consulta deve produzir sua concatenação $\mathbf{t} = [\mathbf{v}_1;
\mathbf{v}_2] \in \mathbb{R}^{2d_v}$ por meio de uma leitura linear.

<!--en:37b9ab15-->
Como as chaves dependem apenas da posição, uma única cabeça atribui pesos fixos de softmax $(\alpha_1, \alpha_2)$ com $\alpha_1 + \alpha_2 = 1$ e entrega uma única mistura $\mathbf{m} = \alpha_1 \mathbf{v}_1 + \alpha_2 \mathbf{v}_2
\in \mathbb{R}^{d_v}$ à leitura linear.

<!--en:859946c7-->
**Proposição.** Para uma cabeça de atenção com duas chaves fixas baseadas apenas em posição, valores gaussianos padrão independentes $\mathbf{v}_1, \mathbf{v}_2 \in
\mathbb{R}^{d_v}$ e uma leitura linear, o menor erro quadrático relativo atingível na tarefa copiar-ambos é $1/2$ para todo par de pesos do softmax $(\alpha_1, \alpha_2)$.

<!--en:ece735db-->
**Demonstração.** Dado $\mathbf{m} = \alpha_1 \mathbf{v}_1 + \alpha_2 \mathbf{v}_2$, o estimador de erro quadrático médio mínimo de $\mathbf{v}_1$ é a esperança condicional $\mathbb{E}[\mathbf{v}_1 \mid \mathbf{m}] =
\tfrac{\alpha_1}{\alpha_1^2 + \alpha_2^2}\, \mathbf{m}$, que é linear em $\mathbf{m}$ e deixa variância residual $1 - \tfrac{\alpha_1^2}{\alpha_1^2

<!--en:50fc153a-->
+ \alpha_2^2} = \tfrac{\alpha_2^2}{\alpha_1^2 + \alpha_2^2}$ por coordenada. Por simetria, estimar $\mathbf{v}_2$ deixa variância residual $\tfrac{\alpha_1^2}{\alpha_1^2 + \alpha_2^2}$ por coordenada. A soma de ambas é $1$ por coordenada de uma variância total do alvo igual a $2$ por coordenada, resultando em um erro quadrático relativo de $1/2$ independentemente de $(\alpha_1, \alpha_2)$. $\blacksquare$

<!--en:f7b1f6f6-->
Resolver a tarefa copiar-ambos exige dois ingredientes: (1) pelo menos duas *ponderações* linearmente independentes sobre as chaves e (2) *dimensão de saída* suficiente (espaço) para acomodar todas as $2d_v$ coordenadas recuperadas (Exercício :exref:`ex_multihead-what-the-bound-counts`). Verificamos a cota de erro quadrático médio relativo $\sqrt{1/2}
\approx 0.707$ para uma cabeça e mostramos que duas cabeças com ponderações distintas — mesmo suaves, como $(0.88, 0.12)$ e $(0.12, 0.88)$ — permitem que uma leitura linear inverta a matriz de mistura $2 \times 2$ até a precisão de ponto flutuante (:numref:`fig_one-head-averages`).

<!--en:2f2c9c93-->
![Uma ponderação por consulta contra duas. Uma única cabeça atende à tarefa copiar-ambos com uma única ponderação de softmax, de modo que sua saída mistura os dois valores solicitados. Duas cabeças com ponderações diferentes fornecem duas misturas, a partir das quais uma leitura linear recupera ambos os valores.](../img/mdl-attention-one-head-averages.svg)

<!--en:ebcc7705-->
## Atenção Multicabeça

<!--en:da5595ab-->
### Cabeças Projetadas

<!--en:2d09fb9b-->
A *atenção multicabeça* :cite:`Vaswani.Shazeer.Parmar.ea.2017` executa $H$ cabeças independentes de atenção em paralelo, cada uma com suas próprias projeções de consulta, chave e valor $\mathbf{W}_i^{(q)}, \mathbf{W}_i^{(k)}, \mathbf{W}_i^{(v)}
\in \mathbb{R}^{d \times d_h}$:

<!--en:212ce8a9-->
e concatena suas saídas antes de aplicar uma projeção linear final $\mathbf{W}_o \in \mathbb{R}^{H d_h \times d}$ (:numref:`fig_multi-head-attention`):

<!--en:498d5312-->
![Atenção multicabeça. Cada cabeça lê as mesmas consultas, chaves e valores, projeta-os em seu próprio subespaço e aplica atenção ali; as saídas das cabeças são concatenadas e recombinadas por uma única projeção de saída.](../img/mdl-attention-multi-head.svg)

<!--en:4a9bfc4f-->
### Contagem de Parâmetros e FLOPs

<!--en:60cddb2b-->
Definir a largura da cabeça como $d_h = d/H$ mantém a dimensão total entre todas as cabeças igual a $H d_h = d$. Empilhadas lado a lado, as $H$ projeções de consulta formam uma única matriz $d \times d$, assim como as projeções de chave, de valor e de saída. Contando uma operação de multiplicação e soma como $2$ FLOPs, uma camada de autoatenção multicabeça sobre $n$ tokens exige

<!--en:8eea6b05-->
Para uma camada do GPT-2 small ($d = 768$, $n = 1{,}024$), isso equivale a $4.8$ GFLOPs para projeções, $3.2$ GFLOPs para pontuações e mistura de valores e $2.4 \times 10^6$ parâmetros. Notavelmente, nem a contagem de parâmetros nem a contagem dominante de FLOPs dependem do número de cabeças $H$: dividir $d$ em $H$ cabeças reduz o produto interno de cada cabeça por $1/H$ enquanto executa $H$ cabeças em paralelo (apenas o custo extra $O(Hn^2)$ do softmax escala com $H$). Em contrapartida, $d_h$ não pode tornar-se arbitrariamente pequeno: em $d_h = 1$, pontuações escalares $q k_j$ são monotônicas em $k_j$, de modo que uma consulta só consegue concentrar-se nas chaves extremas (Exercício :exref:`ex_multihead-narrow-heads`). Na prática, $d_h \in \{64, 128\}$ é padrão.

<!--en:518a9550-->
### Comparação com Convolução e Recorrência

<!--en:87722c23-->
A :numref:`fig_cnn-rnn-self-attention` e a :numref:`tab_cnn-rnn-attn` comparam a convolução 1D (:numref:`chap_cnn`), a recorrência (:numref:`sec_rnn`) e a autoatenção como camadas sequência a sequência sobre $n$ tokens de largura $d$.

<!--en:7facde17-->
![Conectividade de camadas de sequência para cinco tokens. As arestas destacadas mostram como as entradas alcançam a terceira saída em uma única camada: uma convolução com tamanho de kernel $k = 3$ enxerga seus vizinhos, uma recorrência transmite informação passo a passo ao longo da cadeia e a autoatenção conecta diretamente todas as posições. Abaixo de cada painel aparecem o comprimento do caminho entre tokens distantes e se as saídas são calculadas em paralelo.](../img/mdl-attention-cnn-rnn-self-attention.svg)

<!--en:59403698-->
:Custo por camada para mapear $n$ tokens de dimensão $d$ em $n$ tokens de dimensão $d$.

<!--en:83a8eff7-->
| tipo de camada | complexidade | operações sequenciais | comprimento máximo de caminho |

<!--en:9e063211-->
| convolução (kernel $k$) | $O(knd^2)$ | $O(1)$ | $O(n/k)$ |

<!--en:dc1110ce-->
| recorrência | $O(nd^2)$ | $O(n)$ | $O(n)$ |

<!--en:30537b51-->
| autoatenção | $O(nd^2+n^2d)$ | $O(1)$ | $O(1)$ |

<!--en:9dbc3cf4-->
A autoatenção combina $O(1)$ passos sequenciais (paralelismo total no treinamento) com comprimento máximo de caminho $O(1)$ entre qualquer par de tokens, eliminando a cadeia recorrente de gradientes de $O(n)$ passos (:numref:`sec_bptt`). O preço é o termo quadrático $4n^2 d$ de pontuação e mistura, que supera o custo de projeção $8nd^2$ assim que $n > 2d$ ($n > 1{,}536$ no GPT-2 small).

<!--en:869d223f-->
### Implementação

<!--en:a10417bb-->
Em `MultiHeadAttention`, uma única camada linear calcula as projeções de todas as $H$ cabeças de uma só vez, e `split_heads` remodela `(batch, length, H * d_h)` em `(batch, H, length, d_h)` para que `DotProductAttention` execute todas as cabeças em uma única operação em lote (:numref:`fig_head-split`). As projeções omitem vieses aditivos por padrão (`bias=False`), seguindo as convenções modernas de transformers. O parâmetro `num_kv_heads` oferece suporte ao compartilhamento de cabeças de chave–valor (:numref:`subsec_kv-head-sharing`).

<!--en:c0a58c1c-->
![Cabeças como fatias de uma única projeção. As consultas projetadas de $n$ tokens são cortadas em $H$ fatias de colunas de largura $d_h = d/H$, que passam a formar um eixo separado de cabeças; cada cabeça aplica atenção por conta própria, e as saídas das cabeças voltam a ser colocadas lado a lado antes da projeção de saída $\mathbf{W}_o$. Chaves e valores são divididos da mesma maneira.](../img/mdl-attention-head-split.svg)

<!--en:fd005a61-->
As duas funções auxiliares de remodelagem e transposição `split_heads` e `merge_heads` (:numref:`fig_head-split`) dobram a última dimensão $H d_h$ em um eixo explícito de cabeças `(batch, num_heads, length, width)` antes da atenção e voltam a concatenar as saídas das $H$ cabeças em seguida:

<!--en:5e388f4e-->
### Cabeças Aprendidas na Tarefa Copiar-Ambos

<!--en:3f1d9e60-->
Testamos agora `MultiHeadAttention` de largura $d = 16$ na tarefa copiar-ambos ($d_v = 8$, preenchido com zeros até largura $16$; chaves $\mathbf{e}_1,
\mathbf{e}_2$ e consulta $\mathbf{e}_3$).

<!--en:31a7ba14-->
Treinar duas sementes em cada número de cabeças $H \in \{1, 2, 4\}$ (todas compartilhando a mesma largura total $d = 16$ e a mesma contagem de parâmetros $1{,}024$) compara seu erro relativo de reconstrução e o peso de atenção $\alpha_1$ que cada cabeça atribui ao primeiro vetor de valor $\mathbf{v}_1$:

<!--en:d114c806-->
Todas as configurações têm $4 \times 16^2 = 1{,}024$ parâmetros. Como previsto pela nossa proposição, $H = 1$ estagna na cota $\sqrt{1/2} \approx 0.71$, enquanto $H \in \{2, 4\}$ aprende ponderações distintas entre as cabeças e reduz o erro para $\sim 10^{-7}$.

<!--en:beca7c1b-->
### Chaves e Valores Compartilhados

<!--en:464dc5de-->
Durante a geração autorregressiva, chaves e valores passados ficam em cache na memória para que cada novo token possa atender a todas as posições anteriores sem recalcular suas projeções (:numref:`sec_kv-cache`). A *atenção de consultas agrupadas* (GQA) :cite:`Ainslie.Lee-Thorp.Jong.ea.2023` reduz esse cache por um fator de $H /
H_\textrm{kv}$ ao compartilhar cada cabeça de chave–valor entre um grupo de $H /
H_\textrm{kv}$ cabeças de consulta; definir $H_\textrm{kv} = 1$ produz a *atenção multiconsulta* (MQA) :cite:`Shazeer.2019`.

<!--en:bd0eb6e6-->
Na tarefa copiar-ambos, as cabeças compartilhadas de valor geram um subespaço de no máximo $H_\textrm{kv}
d_h$ coordenadas por valor, de modo que recuperar um valor de dimensão $d_v$ exige $H_\textrm{kv} d_h \ge d_v$ (Exercício :exref:`ex_multihead-sharing-keys-and-values`). Com $d = 16$ e $d_v = 8$, as configurações $(H, H_\textrm{kv}) = (2, 1)$ e $(4, 2)$ têm $H_\textrm{kv} d_h =
8$ e resolvem a tarefa até a precisão fp32, ao passo que $(4, 1)$ tem $H_\textrm{kv}
d_h = 4$ e retorna ao gargalo de $0.71$ apesar de aprender ponderações distintas em suas quatro cabeças de consulta:

<!--en:b43e5cd7-->
## Atenção Cruzada

<!--en:55b15d40-->
Enquanto a autoatenção passa a mesma sequência $\mathbf{X}$ como consultas, chaves e valores (`attention(X, X, X)`), a *atenção cruzada* extrai consultas de uma sequência alvo $\mathbf{A}$ e chaves e valores de uma sequência de origem $\mathbf{B}$ (`attention(A, B, B)`), produzindo uma linha de saída por token de $\mathbf{A}$. Transformers codificador–decodificador usam atenção cruzada para ler uma frase de origem codificada durante a tradução, e modelos multimodais a utilizam para permitir que tokens de texto consultem características visuais :cite:`alayrac2022flamingo`.

<!--en:69f61a19-->
Mesmo com múltiplas cabeças, porém, a autoatenção permanece cega à ordem das palavras: trocar *Alice* e *Bob* em *“Alice gave Bob the book”* deixa inalterada a saída em *gave*. Injetar a ordem da sequência é o tema da :numref:`sec_positional-information`.

<!--en:30ac03ff-->
## Resumo

<!--en:656c96ac-->
A autoatenção projeta cada token de uma sequência em uma consulta, uma chave e um valor, conectando todos os pares de posições em $O(1)$ passos sequenciais e comprimento de caminho $O(1)$ com $O(nd^2 + n^2d)$ FLOPs. Como uma única cabeça forma apenas uma mistura convexa de valores por consulta, qualquer cabeça isolada incorre em erro quadrático relativo de pelo menos $1/2$ quando encarregada de recuperar dois valores independentes simultaneamente. A atenção multicabeça supera esse gargalo executando $H$ cabeças em subespaços de largura $d_h = d/H$ em paralelo e combinando suas saídas por meio de $\mathbf{W}_o$, exigindo $4d^2$ parâmetros e $8nd^2 + 4n^2d$ FLOPs independentemente de $H$. A atenção de consultas agrupadas e a multiconsulta compartilham $H_\textrm{kv} < H$ cabeças de chave–valor entre grupos de consultas para encolher os caches de geração por um fator de $H/H_\textrm{kv}$, preservando a capacidade de recuperação sempre que a largura compartilhada de valores $H_\textrm{kv} d_h$ comportar as características recuperadas.

<!--en:2294243a-->
## Exercícios

<!--en:f62bba76-->
1. [code] **Cabeças estreitas.** Com $d_h = d/H$, a contagem dominante da :eqref:`eq_multihead-flops` não depende de $H$, de modo que aumentar o número de cabeças parece gratuito até $H = d$. Considere uma cabeça com pontuações $\mathbf{q}^\top \mathbf{k}_j / \sqrt{d_h}$ sobre chaves $\mathbf{k}_1,
   \ldots, \mathbf{k}_m \in \mathbb{R}^{d_h}$ e sem máscara. Diga que uma consulta é nítida na chave $j$ quando seus pesos se concentram em $\mathbf{k}_j$ conforme a consulta é multiplicada por um fator que cresce ilimitadamente.
    1. Para $d_h = 1$ e chaves escalares distintas, mostre que os pesos de toda consulta são monotônicos em $k_j$. Conclua que as consultas de tal cabeça só podem ser nítidas na maior ou na menor chave.
    1. Mostre que, para $d_h = 2$, as chaves e as consultas podem ser escolhidas de modo que cada uma de $n$ consultas seja nítida em uma chave de sua própria escolha, para qualquer atribuição de consultas a chaves.
    1. Use esses dois resultados para indicar de quais padrões de atenção uma camada abre mão à medida que $H$ se aproxima de $d$.
    1. Cronometre a passagem direta de `MultiHeadAttention` com dropout 0 para autoatenção com $d = 256$ e $n = 512$ em um minilote de $8$ sequências para $H \in \{1, 2, 4, 8, 16, 32, 64\}$. Faça primeiro uma chamada de aquecimento e aguarde o resultado antes de parar o cronômetro. Relate a razão entre a configuração mais lenta e a mais rápida. Identifique o custo que cresce com $H$ e que a :eqref:`eq_multihead-flops` deixa de fora, e verifique que ele explica a tendência observada.
   :exlabel:`ex_multihead-narrow-heads`

<!--en:2bd25bf1-->
1. [code] **Cabeças como fatias.** `MultiHeadAttention` calcula uma única projeção de largura $d$ para cada grupo de consultas, chaves e valores e a divide em cabeças com `split_heads`.
    1. A cabeça $i$ possui uma fatia das características de saída de `W_q`, `W_k` e `W_v`. Determine quais características de entrada de `W_o` recebem a saída dessa cabeça. Escreva uma passagem direta que percorra as cabeças em um laço, aplique as projeções fatiadas e chame `d2l.DotProductAttention` uma vez por cabeça. Verifique em entradas aleatórias com máscara de preenchimento que ela coincide com `MultiHeadAttention` com dropout 0, e estenda seu laço para `num_kv_heads < num_heads`.
    1. Substitua o corpo de `split_heads` por `X.reshape(X.shape[0], num_heads, X.shape[1], -1)`, que retorna um tensor da mesma forma. Descreva quais números cada “cabeça” passa a guardar, mostre em entradas aleatórias que a saída muda e explique por que nenhuma verificação de forma consegue detectar o erro. Quais comprimentos e larguras de entrada, se houver, fazem as duas versões coincidirem?

<!--en:88289fc0-->
1. **Permutação da origem.** Na atenção cruzada, as consultas vêm de $\mathbf{A} \in \mathbb{R}^{n \times d}$ e as chaves e os valores vêm de $\mathbf{B} \in \mathbb{R}^{m \times d}$, nenhum deles carregando informação posicional. Seja $\boldsymbol{\Pi}$ uma matriz de permutação $m \times m$.
    1. Mostre que substituir $\mathbf{B}$ por $\boldsymbol{\Pi}\mathbf{B}$ tanto no argumento das chaves quanto no dos valores mantém inalterada a saída de `MultiHeadAttention` quando nenhuma máscara é aplicada, e que substituí-lo apenas no argumento das chaves altera a saída em geral.
    1. Agora suponha que uma máscara de preenchimento marque apenas as primeiras $\ell$ linhas de $\mathbf{B}$ como válidas. Quais permutações deixam a saída inalterada quando a máscara permanece fixa?
   :exlabel:`ex_multihead-permuting-the-source`

<!--en:eb00465c-->
1. [code] **Cabeças quase idênticas.** ● Duas cabeças com pesos $(0.5 + \epsilon, 0.5 - \epsilon)$ e $(0.5 - \epsilon, 0.5 +
   \epsilon)$ fornecem duas misturas distintas, de modo que a leitura linear as inverte exatamente para todo $\epsilon > 0$.
    1. Escreva a matriz de mistura $2 \times 2$, calcule seus autovalores e autovetores e expresse seu número de condicionamento em função de $\epsilon$.
    1. Adicione ruído gaussiano independente de desvio padrão $\sigma = 0.01$ a ambas as misturas e meça o erro com `readout_error` para $\epsilon \in \{0.4, 0.1, 0.03, 0.01, 0.003, 0.001\}$. Trace o erro em função de $\epsilon$ em eixos logarítmicos, leia a inclinação onde a curva é reta e explique-a com o número de condicionamento do item (a).
    1. Toda cabeça de uma camada recém-inicializada pondera as duas posições da tarefa copiar-ambos perto de $(0.5, 0.5)$. Modifique `train_copy_both` para registrar o erro relativo e os pesos de cada cabeça a cada 20 passos, e trace ambos para $H = 2$. Use o condicionamento da matriz de mistura para explicar o formato da curva de erro nas primeiras centenas de passos. Repita para $H = 8$ e classifique as cabeças finais entre aquelas que são quase one-hot, aquelas que são suaves porém distintas e aquelas que quase duplicam outra cabeça.
   :exlabel:`ex_multihead-nearly-identical-heads`

<!--en:9c826093-->
1. **O que a cota contabiliza.** ● A proposição da :numref:`subsec_one-mixture-bottleneck` fixa os pesos do softmax, mas sua cota de erro apoia-se em um fato mais fraco: a leitura recebe um único vetor $\mathbf{m} \in \mathbb{R}^{d_v}$ e precisa produzir o alvo $\mathbf{t} \in \mathbb{R}^{2d_v}$.
    1. Seja $\mathbf{m} \in \mathbb{R}^{d_v}$ qualquer função de $\mathbf{v}_1$ e $\mathbf{v}_2$, incluindo uma mistura cujos pesos dependam dos valores, e seja $\mathbf{W}_o \in \mathbb{R}^{d_v
       \times 2d_v}$ qualquer matriz. Mostre que
       $$\mathbb{E}\,\|\mathbf{m}\mathbf{W}_o - \mathbf{t}\|^2 \geq \tfrac{1}{2}\, \mathbb{E}\,\|\mathbf{t}\|^2.$$
       Conclua que chaves dependentes do conteúdo, mais camadas ou uma conexão residual mantêm essa cota válida enquanto a leitura for linear e receber $d_v$ números.
    1. Uma camada de largura $d$ com duas cabeças de largura $d_h = d/2$ recebe os valores $\mathbf{v}_1, \mathbf{v}_2 \in \mathbb{R}^{d/2}$ preenchidos com zeros até largura $d$. Forneça os pesos de atenção de cada cabeça, projeções de valores $\mathbf{W}_i^{(v)}$ e uma projeção de saída $\mathbf{W}_o$ que resolvam a tarefa exatamente. Compare seus pesos com aqueles impressos na :numref:`subsec_copy-both-learned`.
    1. Generalize a proposição para $k$ posições de origem com valores gaussianos padrão independentes $\mathbf{v}_1, \ldots, \mathbf{v}_k \in
       \mathbb{R}^{d_v}$ e o alvo $[\mathbf{v}_1; \ldots;
       \mathbf{v}_k]$. Cada uma das $H$ cabeças aplica pesos fixos aos valores, os pesos da cabeça $i$ formam a linha $i$ de uma matriz $\mathbf{A} \in \mathbb{R}^{H \times k}$, e uma leitura linear enxerga todas as $H$ misturas. Mostre que o menor erro quadrático relativo possível é
       $$1 - \frac{\operatorname{rank}(\mathbf{A})}{k},$$
       e que pesos de softmax, cujos elementos são todos positivos, podem atingir $\operatorname{rank}(\mathbf{A}) = \min(H, k)$.
   :exlabel:`ex_multihead-what-the-bound-counts`

<!--en:a3a272ee-->
1. [code] **Compartilhamento de chaves e valores na tarefa copiar-ambos.** ● Considere uma camada de largura $d$ com $H$ cabeças de consulta de largura $d_h = d/H$ e $H_\textrm{kv} < H$ cabeças de chave–valor.
    1. Use a contagem do Exercício :exref:`ex_multihead-what-the-bound-counts` para mostrar que ela só pode resolver a tarefa se $H_\textrm{kv} d_h \ge d_v$, e que essa condição é suficiente.
    1. Treine uma camada com `train_copy_both(2, 1)`, na qual duas cabeças de consulta compartilham uma cabeça de chave–valor. Identifique os parâmetros que diferem entre as duas cabeças e aqueles que elas compartilham, e explique a partir da tarefa copiar-ambos por que a diferença precisa estar onde você a encontrou.
   :exlabel:`ex_multihead-sharing-keys-and-values`

<!--en:8c0660d6-->
[Discussões](https://d2l.discourse.group/t/36770)

<!--en:fb0a1644-->
Autoatenção, Atenção Multicabeça e Compartilhamento de Chaves e Valores<br>**autoatenção · gargalo de mistura de cabeça única · cabeças paralelas em subespaços · contagem de FLOPs e parâmetros · GQA e MQA**

<!--en:629dbed1-->
::: {.slide title="Por Que uma Sequência Precisa Consultar a Si Mesma de Múltiplas Formas"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:913159b7-->
- **Múltiplos argumentos sintáticos:** em *“Alice gave Bob the book”*, interpretar o verbo *gave* exige identificar quem deu (*Alice*), quem recebeu (*Bob*) e o objeto (*book*).

<!--en:b1a1ec0c-->
- **O gargalo de cabeça única:** uma única cabeça de atenção calcula *uma* distribuição de probabilidade por consulta e retorna um único vetor misturado ($64$ floats no GPT-2 small), tirando a média de todos os argumentos atendidos juntos.

<!--en:289c384d-->
- **Cabeças paralelas em subespaços:** executar $H$ buscas independentes em paralelo permite que um token recupere múltiplos argumentos distintos simultaneamente.

<!--en:23178c32-->
::: {.slide title="Autoatenção: Três Projeções Aprendidas por Token"}

<!--en:bbfaf4b0-->
[Formulação da Autoatenção]{.kicker}

<!--en:860561a9-->
- **Três papéis distintos a partir de uma única entrada $\mathbf{X} \in \mathbb{R}^{n \times d}$:**
  $$\textrm{SelfAttention}(\mathbf{X}) = \mathrm{softmax}\!\left(\frac{(\mathbf{X}\mathbf{W}_q)(\mathbf{X}\mathbf{W}_k)^\top}{\sqrt{d_h}}\right)\mathbf{X}\mathbf{W}_v$$

<!--en:99dc0daf-->
- **Consulta ($\mathbf{q}_i = \mathbf{x}_i \mathbf{W}_q$):** quais características contextuais a posição $i$ procura.

<!--en:1ea92cb9-->
- **Chave ($\mathbf{k}_j = \mathbf{x}_j \mathbf{W}_k$) e valor ($\mathbf{v}_j = \mathbf{x}_j \mathbf{W}_v$):** o que a posição $j$ anuncia e qual vetor de conteúdo ela retorna quando selecionada.

<!--en:8852c9e9-->
::: {.slide title="Por Que Consultas e Chaves Exigem Matrizes Separadas"}

<!--en:ecf8bbbc-->
[Assimetria da Busca]{.kicker}

<!--en:75e169c3-->
- **Armadilha simétrica semidefinida positiva ($\mathbf{W}_q = \mathbf{W}_k = \mathbf{W}$):** definir $\mathbf{u}_i = \mathbf{x}_i \mathbf{W}$ torna a matriz de pontuações $s_{ij} = \mathbf{u}_i^\top \mathbf{u}_j / \sqrt{d_h}$ simétrica e semidefinida positiva.

<!--en:cd99b9cb-->
- **Cota de autoafinidade de Cauchy–Schwarz:**
  $$s_{ij} \le \sqrt{s_{ii}\,s_{jj}}$$

<!--en:2cc5405c-->
- **Modo de falha linguístico:** as pontuações são simétricas ($s_{ij} = s_{ji}$) e, como $s_{ij} \le \max(s_{ii}, s_{jj})$, um verbo e um substantivo jamais podem preferir *cada um* o outro a si mesmo. Matrizes separadas $\mathbf{W}_q \neq \mathbf{W}_k$ removem ambos os limites.

<!--en:28f93a01-->
::: {.slide title="Exemplo Resolvido: Uma Cabeça em uma Frase de Cinco Palavras"}

<!--en:97c38671-->
[Rastreando a Autoatenção]{.kicker}

<!--en:02917136-->
Represente cada palavra de *“Alice gave Bob the book”* por um vetor $9\text{D}$ concatenando um papel gramatical one-hot $4\text{D}$ e um indicador de palavra one-hot $5\text{D}$, com largura de cabeça $d_h = 2$:

<!--en:861bbde8-->
| Token(s) | Papel gramatical | Consulta $\mathbf{x}_i\mathbf{W}_q$ | Chave $\mathbf{x}_i\mathbf{W}_k$ |

<!--en:8f58c532-->
| *Alice, Bob* | Pessoa | $(1, -1)$ | $(1, 1)$ |

<!--en:a78be9d0-->
| *gave* | Ação (verbo) | $(1, 1)$ | $(1, -1)$ |

<!--en:a27ce4fd-->
| *book* | Coisa | $(1, -1)$ | $(1, 1)$ |

<!--en:cbe2064b-->
| *the* | Palavra funcional | $(0, 0)$ | $(0, 0)$ |

<!--en:f527de4c-->
- **Pontuando *gave*:** sua consulta $(1, 1)$ tem produto escalar $2$ com a chave $(1, 1)$ de cada substantivo e $0$ com *gave* e *the*.

<!--en:3b0018f6-->
- **Escalonamento e softmax:** dividir por $\sqrt{2}$ produz pontuações $1.41$ nos três substantivos e $0$ nos demais, resultando em pesos $e^{1.41}/(3e^{1.41}+2) \approx \mathbf{0.29}$ por substantivo e $\mathbf{0.07}$ em *gave* e *the*.

<!--en:ea20b190-->
::: {.slide title="Visualizando uma Cabeça em ‘Alice gave Bob the book’"}

<!--en:064c597f-->
[Geometria e Mascaramento Causal]{.kicker}

<!--en:aba99a9a-->
![Uma cabeça de autoatenção pontuando “gave” contra todas as cinco palavras.](../img/mdl-attention-self-attention.svg){.nostretch width=90%}

<!--en:e9abe0bc-->
::: {.slide title="Calculando uma Cabeça em ‘Alice gave Bob the book’"}

<!--en:064c597f-2-->
[Geometria e Mascaramento Causal]{.kicker}

<!--en:92f06108-->
::: {.slide title="O Gargalo de Cabeça Única: A Tarefa Copiar-Ambos"}

<!--en:b8e68af2-->
[Limite de Teoria da Informação]{.kicker}

<!--en:cb15d985-->
Em nossa frase, *gave* recebeu uma mistura igual $0.29\,\mathbf{v}_{\textrm{Alice}} + 0.29\,\mathbf{v}_{\textrm{Bob}} + 0.29\,\mathbf{v}_{\textrm{book}}$. Para quantificar por que uma cabeça não consegue desembaraçar múltiplos argumentos, defina a **tarefa copiar-ambos**:

<!--en:bb10351d-->
- **Configuração:** duas posições de origem guardam valores gaussianos independentes $\mathbf{v}_1, \mathbf{v}_2 \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{d_v})$ com chaves fixas baseadas apenas em posição; uma consulta deve produzir $\mathbf{t} = [\mathbf{v}_1; \mathbf{v}_2] \in \mathbb{R}^{2d_v}$ via leitura linear.

<!--en:141693ee-->
- **Gargalo de mistura única:** como as chaves são fixas, uma única cabeça atribui pesos fixos $(\alpha_1, \alpha_2)$ e entrega à leitura apenas *um* vetor de dimensão $d_v$, $\mathbf{m} = \alpha_1 \mathbf{v}_1 + \alpha_2 \mathbf{v}_2$.

<!--en:3cb86014-->
![Uma cabeça produz uma única mistura combinada; duas cabeças fornecem duas misturas independentes.](../img/mdl-attention-one-head-averages.svg){.nostretch width=100%}

<!--en:71066c75-->
::: {.slide title="Teorema: Qualquer Cabeça Única Perde Metade da Variância"}

<!--en:4967cfe6-->
[Demonstração da Cota Inferior]{.kicker}

<!--en:48151b9e-->
- **Estimador ótimo de Bayes:** dado $\mathbf{m} = \alpha_1 \mathbf{v}_1 + \alpha_2 \mathbf{v}_2$, o estimador de EQM mínimo de $\mathbf{v}_1$ é $\mathbb{E}[\mathbf{v}_1 \mid \mathbf{m}] = \frac{\alpha_1}{\alpha_1^2 + \alpha_2^2}\,\mathbf{m}$, deixando variância residual $\frac{\alpha_2^2}{\alpha_1^2 + \alpha_2^2}$.

<!--en:878adbad-->
- **Conservação do erro:** estimar $\mathbf{v}_2$ deixa variância residual $\frac{\alpha_1^2}{\alpha_1^2 + \alpha_2^2}$; a soma das duas é $1$ de uma variância total do alvo igual a $2$, resultando em EQM relativo **$1/2$** (erro RMS $\sqrt{1/2} \approx 0.707$) para *todo* $(\alpha_1, \alpha_2)$.

<!--en:1c8e1201-->
- **Duas cabeças invertem exatamente:** duas ponderações distintas formam uma matriz de mistura $2 \times 2$ invertível.

<!--en:6d32d664-->
::: {.slide title="Duas Cabeças Invertem a Mistura até a Precisão de Máquina"}

<!--en:63718f6d-->
[Verificação Empírica]{.kicker}

<!--en:4b35ed12-->
Duas cabeças com ponderações distintas (mesmo suaves, como $(0.88, 0.12)$ e $(0.12, 0.88)$) fornecem duas misturas linearmente independentes $[\mathbf{m}_1; \mathbf{m}_2] \in \mathbb{R}^{2d_v}$ que uma leitura linear inverte até a precisão `float32`:

<!--en:867609d4-->
Recuperar $k$ valores independentes de dimensão $d_v$ exige dois recursos simultaneamente: (1) **pelo menos $k$ ponderações de atenção linearmente independentes** ($\operatorname{rank}(\mathbf{A}) = k$) e (2) **pelo menos $k\,d_v$ coordenadas totais de saída** (espaço).

<!--en:35d1c339-->
::: {.slide title="Atenção Multicabeça: Buscas Paralelas em Subespaços"}

<!--en:63cf87bb-->
[Arquitetura Multicabeça]{.kicker}

<!--en:72ec7b7c-->
- **Projeções em subespaços ($i = 1, \ldots, H$):** cada cabeça $i$ projeta $\mathbf{X} \in \mathbb{R}^{n \times d}$ para largura $d_h = d/H$ via $\mathbf{W}_i^{(q)}, \mathbf{W}_i^{(k)}, \mathbf{W}_i^{(v)} \in \mathbb{R}^{d \times d_h}$:
  $$\mathbf{Z}_i = \mathrm{softmax}\!\left(\frac{(\mathbf{X}\mathbf{W}_i^{(q)})(\mathbf{X}\mathbf{W}_i^{(k)})^\top}{\sqrt{d_h}}\right)\mathbf{X}\mathbf{W}_i^{(v)}$$

<!--en:f5f4b316-->
- **Concatenação e projeção de saída:** concatene as saídas de todas as $H$ cabeças em $n \times H d_h$ e misture entre cabeças com $\mathbf{W}_o \in \mathbb{R}^{H d_h \times d}$:
  $$\textrm{MHA}(\mathbf{X}) = [\mathbf{Z}_1, \ldots, \mathbf{Z}_H]\,\mathbf{W}_o \in \mathbb{R}^{n \times d}$$

<!--en:097d2bc0-->
![A atenção multicabeça executa H buscas paralelas em subespaços e projeta suas saídas concatenadas.](../img/mdl-attention-multi-head.svg){.nostretch width=100%}

<!--en:2ae790b2-->
::: {.slide title="Contagens de Parâmetros e FLOPs Independem de H"}

<!--en:0b56ca18-->
[Complexidade Computacional]{.kicker}

<!--en:f70d4a42-->
- **Complexidade dominante (com $d_h = d / H$):**
  $$\textrm{Params} = 4d^2, \qquad \textrm{FLOPs} = 8nd^2 + 4n^2 d$$

<!--en:652f4034-->
- **Camada do GPT-2 small ($d = 768, n = 1{,}024$):** $2.36\text{M}$ parâmetros, $4.83\text{ GFLOPs}$ para projeções e $3.22\text{ GFLOPs}$ para pontuações e mistura de valores — idênticos quer seja $H = 1$ ou $H = 12$.

<!--en:b6e0d5c7-->
- **Por que não $H = d$ ($d_h = 1$)?** Em $d_h = 1$, pontuações escalares $q_i k_j$ são monotônicas em $k_j$, de modo que as consultas só conseguem concentrar-se em chaves extremas.

<!--en:08ed6180-->
::: {.slide title="Comparando Convolução, Recorrência e Atenção"}

<!--en:4bd45711-->
[Taxonomia de Camadas de Sequência]{.kicker}

<!--en:3ab708a0-->
| Tipo de camada | Complexidade em FLOPs | Passos sequenciais | Maior comprimento de caminho |

<!--en:425f27f4-->
| **Conv 1D (kernel $k$)** | $O(knd^2)$ | $O(1)$ | $O(n/k)$ |

<!--en:638c75be-->
| **Recorrência (RNN)** | $O(nd^2)$ | $O(n)$ | $O(n)$ |

<!--en:93ee534e-->
| **Autoatenção** | $O(nd^2 + n^2d)$ | **$O(1)$** | **$O(1)$** |

<!--en:5aed5527-->
- A autoatenção atinge simultaneamente profundidade paralela de treinamento $O(1)$ e comprimento direto de caminho token a token $O(1)$; seu termo $4n^2d$ só ultrapassa $8nd^2$ quando $n > 2d$.

<!--en:370a67c4-->
![Conectividade, comprimento de caminho e paralelismo da convolução, da recorrência e da autoatenção.](../img/mdl-attention-cnn-rnn-self-attention.svg){.nostretch width=100%}

<!--en:fa2722e1-->
::: {.slide title="Vetorizando Cabeças via Remodelagem e Transposição de Tensores"}

<!--en:db66b284-->
[Eixo de Cabeças em Lote]{.kicker}

<!--en:ddaf6310-->
- Em vez de lançar $H$ multiplicações matriciais separadas em um laço Python, projetamos todas as cabeças de uma vez em `(batch, n, H * d_h)`.

<!--en:55afb9a1-->
- **`split_heads`:** remodela o eixo de características em `(batch, n, H, d_h)` e transpõe os eixos `1` e `2` para `(batch, H, n, d_h)` para que `H` atue como dimensão de lote.

<!--en:334952a6-->
- **`merge_heads`:** troca de volta os eixos `1` e `2` e achata `(H, d_h)` em `H * d_h` antes de $\mathbf{W}_o$.

<!--en:6af436e6-->
![Dividindo um tensor projetado (n, d) em H cabeças de largura d_h = d/H.](../img/mdl-attention-head-split.svg){.nostretch width=100%}

<!--en:ce33121d-->
::: {.slide title="Implementando MultiHeadAttention"}

<!--en:f18ec381-->
[Implementação do Módulo]{.kicker}

<!--en:ca0b4701-->
Um único módulo cobre a atenção multicabeça (`num_kv_heads = num_heads`) e a atenção de consultas agrupadas (`num_kv_heads < num_heads`). O construtor dimensiona as projeções de chave e de valor para `num_kv_heads`:

<!--en:df85fa8b-->
::: {.slide title="Implementando MultiHeadAttention (cont.)"}

<!--en:f18ec381-2-->
[Implementação do Módulo]{.kicker}

<!--en:03e5b86b-->
A passagem direta divide as cabeças, repete cada cabeça de chave–valor ao longo de seu grupo de consultas e aplica a atenção:

<!--en:9c538dbd-->
::: {.slide title="Armadilha: Remodelar Diretamente para (B, H, n, d_h)"}

<!--en:8d193ffc-->
[Bug Silencioso em Tensores]{.kicker}

<!--en:9095a8ae-->
- **Correto (remodelar e depois trocar os eixos 1 e 2):** divide o vetor de dimensão $d$ de cada token em $H$ blocos de largura $d_h$.

<!--en:97d83595-->
- **Incorreto (`X.reshape(B, H, n, d_h)`):** como a memória segue a ordem por linhas ao longo do eixo de sequência $n$, remodelar diretamente empacota os primeiros $n/H$ *tokens* na “cabeça 0”.

<!--en:8c07284f-->
- **Coincidência traiçoeira de forma:** ambos retornam `(B, H, n, d_h)`, de modo que nenhuma verificação de forma detecta o bug.

<!--en:cd3e01aa-->
::: {.slide title="Camadas Multicabeça Treinadas na Tarefa Copiar-Ambos"}

<!--en:63718f6d-2-->
[Verificação Empírica]{.kicker}

<!--en:34c1f832-->
Treinamos `MultiHeadAttention` ($d = 16$, valores $d_v = 8$ preenchidos até $16$, todos os modelos com $4 \times 16^2 = 1{,}024$ parâmetros) por $2{,}000$ passos do Adam na tarefa copiar-ambos:

<!--en:b7a9f3b2-->
- **$H = 1$ cabeça:** estagna no erro relativo $0.71 \approx \sqrt{1/2}$ com pesos de atenção próximos de $(0.50, 0.50)$, confirmando nosso teorema.

<!--en:c5aa7129-->
- **$H \in \{2, 4\}$ cabeças:** especializam-se automaticamente (uma cabeça concentra peso $> 0.80$ em $\mathbf{v}_1$ enquanto outra coloca $< 0.20$ em $\mathbf{v}_1$), levando o erro relativo até o arredondamento de `float32` ($\sim 10^{-7}$).

<!--en:6e99c590-->
::: {.slide title="Atenção de Consultas Agrupadas (GQA) e Multiconsulta (MQA)"}

<!--en:88e40e22-->
[Compartilhamento de Cabeças Chave–Valor]{.kicker}

<!--en:6067d522-->
- **O gargalo na geração:** a decodificação autorregressiva armazena chaves e valores passados em cache na memória da GPU ($2 \cdot H \cdot d_h$ floats por token por camada).

<!--en:5e53a177-->
- **GQA ($H_{\textrm{kv}} < H$) e MQA ($H_{\textrm{kv}} = 1$):** compartilham cada cabeça de chave–valor entre um grupo de $H / H_{\textrm{kv}}$ cabeças de consulta, reduzindo o cache KV por $H / H_{\textrm{kv}}$ (por exemplo, $36\text{ KiB} \to 12\text{ KiB}$/token no GPT-2 small em 16 bits quando $12 \to 4$).

<!--en:e79e3c2e-->
- **Condição de capacidade do subespaço:** cabeças compartilhadas de valor geram $H_{\textrm{kv}} d_h$ coordenadas por token, logo copiar valores de dimensão $d_v$ exige $H_{\textrm{kv}} d_h \ge d_v$:

<!--en:11758bf4-->
![Topologias de compartilhamento de cabeças chave–valor em MHA, GQA e MQA.](../img/mdl-transformers-gqa.svg){.nostretch width=100%}

<!--en:eb302660-->
::: {.slide title="Testando o Compartilhamento de Cabeças Chave–Valor em Copiar-Ambos"}

<!--en:63a4df4c-->
[Experimentos com GQA e MQA]{.kicker}

<!--en:3d36885e-->
Avaliar $(H, H_{\textrm{kv}}) \in \{(2, 1), (4, 2), (4, 1)\}$ com $d = 16$ e $d_v = 8$ verifica o limiar de capacidade do subespaço $H_{\textrm{kv}} d_h \ge d_v$:

<!--en:656fed8b-->
- **Largura suficiente de valores ($(2, 1)$ e $(4, 2)$):** ambos têm $H_{\textrm{kv}} d_h = 8 = d_v$ e resolvem a tarefa copiar-ambos até a precisão de máquina ($\sim 10^{-7}$) usando apenas $768$ parâmetros em vez de $1{,}024$.

<!--en:17410334-->
- **Gargalo de valores ($(4, 1)$):** possui quatro cabeças de consulta (quatro ponderações distintas), mas apenas $H_{\textrm{kv}} d_h = 1 \times 4 = 4 < 8$ coordenadas compartilhadas de valor, retornando à cota de erro de $0.71$.

<!--en:cf220479-->
::: {.slide title="Autoatenção vs. Atenção Cruzada"}

<!--en:0bb26711-->
[Roteamento de Entradas]{.kicker}

<!--en:2bb81190-->
- **Autoatenção (`attention(X, X, X)`):** consultas, chaves e valores vêm todos da mesma sequência $\mathbf{X} \in \mathbb{R}^{n \times d}$, produzindo uma matriz de pontuações $n \times n$.

<!--en:1a3e9b40-->
- **Atenção cruzada (`attention(A, B, B)`):** as consultas vêm do alvo $\mathbf{A} \in \mathbb{R}^{n \times d}$ enquanto chaves e valores vêm da origem $\mathbf{B} \in \mathbb{R}^{m \times d}$, produzindo uma matriz de pontuações $n \times m$.

<!--en:2d72d086-->
- **Invariância a permutações na origem:** na atenção cruzada sem máscara, permutar as linhas de $\mathbf{B} \mapsto \boldsymbol{\Pi}\mathbf{B}$ deixa inalterada a saída em cada consulta de $\mathbf{A}$.

<!--en:21aa31d3-->
::: {.slide title="Teste de Conceitos: Cabeças, FLOPs e Capacidade no GQA"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:805ea78e-->
Teste seu entendimento do escalonamento multicabeça e das cotas de capacidade:

<!--en:5f1d915c-->
1. **Ponto de cruzamento de FLOPs:** para uma camada com largura oculta $d = 4{,}096$ e $H = 32$ cabeças ($d_h = 128$), em qual comprimento de sequência $n$ a contagem quadrática de FLOPs de pontuação e mistura ($4n^2 d$) iguala a contagem linear de FLOPs das projeções QKVO ($8nd^2$)? Mudar $H$ para $64$ altera esse ponto de cruzamento?

<!--en:ef42c541-->
2. **Cota geral para cópia de $k$ valores:** se uma única consulta usa $H$ cabeças com matriz fixa de pesos de atenção $\mathbf{A} \in \mathbb{R}^{H \times k}$ para recuperar $k$ valores gaussianos independentes $[\mathbf{v}_1; \ldots; \mathbf{v}_k]$, qual é o erro quadrático relativo mínimo?

<!--en:9fe3f06f-->
3. **Invariância à ordem das palavras:** se trocarmos *Alice* e *Bob* formando *“Bob gave Alice the book”*, a saída da autoatenção sem máscara em *gave* muda com $H = 12$ cabeças?

<!--en:557b98b6-->
**Respostas:**

<!--en:95eb8e22-->
1. **$n = 2d = 8{,}192$ tokens** ($4n^2d = 8nd^2 \iff n = 2d$). Mudar $H$ para $64$ mantém inalteradas tanto as duas contagens dominantes de FLOPs quanto o ponto de cruzamento.

<!--en:205a0e31-->
2. **$1 - \operatorname{rank}(\mathbf{A}) / k$** (desde que a saída tenha espaço $H d_h \ge k d_v$); para $H = 1$ e $k = 2$, $\operatorname{rank}(\mathbf{A}) = 1$ resulta em $1 - 1/2 = 1/2$.

<!--en:abe3e9d3-->
3. **Não.** Trocar dois tokens permuta juntos suas chaves e seus valores em todas as cabeças, de modo que a soma ponderada em *gave* permanece idêntica — motivando as codificações posicionais (§{sec_positional-information}).

<!--en:0492d443-->
::: {.slide title="Resumo: Autoatenção e Múltiplas Cabeças"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:f1d94201-->
| Conceito / variante | Forma matemática / dimensão | Parâmetros e FLOPs | Capacidade / gargalo principal |

<!--en:b08a16e8-->
| **Cabeça única ($H=1$)** | $\mathrm{softmax}\!\left(\frac{\mathbf{X}\mathbf{W}_q(\mathbf{X}\mathbf{W}_k)^\top}{\sqrt{d_h}}\right)\mathbf{X}\mathbf{W}_v$ | $3d d_h$ parâmetros; $O(nd d_h + n^2 d_h)$ | Forma 1 mistura por consulta; EQM $\ge 1/2$ na cópia de 2 valores |

<!--en:9bf608b4-->
| **$\mathbf{W}_q \neq \mathbf{W}_k$ separadas** | Matriz assimétrica de pontuações $\mathbf{Q}\mathbf{K}^\top$ | Desacopla os subespaços de consulta e chave | Escapa da cota PSD $s_{ij} \le \sqrt{s_{ii}s_{jj}}$ de mapas compartilhados |

<!--en:cdfc0045-->
| **Multicabeça (MHA)** | $[\mathbf{Z}_1, \ldots, \mathbf{Z}_H]\mathbf{W}_o$, $d_h = d/H$ | **$4d^2$ parâmetros; $8nd^2 + 4n^2d$ FLOPs** | $H$ misturas distintas por consulta a custo independente de $H$ |

<!--en:3d0b6926-->
| **Consultas agrupadas (GQA)** | $H$ cabeças de consulta compartilham $H_{\textrm{kv}}$ cabeças KV | $(2 + 2 H_{\textrm{kv}}/H)d^2$ parâmetros | Reduz o cache KV na geração por $H/H_{\textrm{kv}}$; exige $H_{\textrm{kv}}d_h \ge d_v$ |

<!--en:a1ea2100-->
| **Multiconsulta (MQA)** | Todas as $H$ cabeças de consulta compartilham $H_{\textrm{kv}} = 1$ cabeça KV | $(2 + 2/H)d^2$ parâmetros | Redução máxima de $H\times$ no cache KV |

<!--en:a2172bd7-->
| **Atenção cruzada** | `attention(A, B, B)` ($n$ consultas, $m$ chaves) | $O((n+m)d^2 + nmd)$ FLOPs | Roteia informação da origem $\mathbf{B}$ para o alvo $\mathbf{A}$ |
