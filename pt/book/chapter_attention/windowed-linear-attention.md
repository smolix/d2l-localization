<!--en:2665d492-->
# Atenção em Janela e Atenção Linear

<!--en:41521434-->
Kernels fundidos (:numref:`sec_attention-at-scale`) eliminam a matriz intermediária de pontuações de tamanho $O(n^2)$, mas tanto sua contagem de FLOPs $\Theta(n^2 d)$ quanto seu cache chave–valor continuam crescendo com o comprimento da sequência $n$. Ao processar um documento de 100 000 tokens, contudo, a maioria dos tokens depende principalmente do contexto local, enquanto apenas buscas ocasionais exigem recuperação de longo alcance.

<!--en:db30ddfc-->
Duas estratégias arquiteturais principais reduzem o custo computacional da atenção para $O(n)$:

<!--en:be450e5b-->
1. **Atenção por janela deslizante** :cite:`child2019generating,beltagy2020longformer` restringe cada consulta às suas $w$ chaves mais recentes, reduzindo o trabalho por camada para $O(nw)$ e limitando o cache chave–valor a $w$ tokens.

<!--en:44fd3ece-->
2. **Atenção linear** :cite:`Katharopoulos.Vyas.Pappas.ea.2020` substitui o kernel do softmax $\exp(\mathbf{q}^\top\mathbf{k}/\sqrt{d_h})$ por um kernel fatorado $\phi(\mathbf{q})^\top \phi(\mathbf{k})$, permitindo acumular chaves e valores em uma matriz de estado recorrente de tamanho fixo $d_h \times d_v$.

<!--en:535cd64b-->
Ambas as abordagens calculam uma função diferente da atenção softmax densa. Esta seção analisa como janelas deslizantes trocam alcance em um único salto por esparsidade de blocos (tiles), deduz as formas paralela, recorrente e em segmentos (chunked) da atenção linear e demonstra por que mapas de características fatorados carecem da temperatura de nitidez do softmax.

<!--en:bb9568e1-->
## Atenção por Janela Deslizante

<!--en:f7acf14d-->
### A Máscara em Faixa

<!--en:095cd014-->
Na *atenção por janela deslizante* causal de largura $w$, a consulta $i$ atende à chave $j$ somente se $j \le i$ e $i - j < w$. Essa conjunção de causalidade e localidade substitui o triângulo inferior de $n(n+1)/2$ pares ativos por uma faixa diagonal de no máximo $nw$ pares:

<!--en:f90d5f37-->
### Crescimento do Campo Receptivo com a Profundidade

<!--en:32100ae2-->
Assim como convoluções empilhadas expandem seu campo receptivo com a profundidade (:numref:`chap_cnn`), empilhar $L$ camadas de janela deslizante de largura $w$ permite que a informação se propague $w - 1$ passos para trás por camada, produzindo um campo receptivo teórico de

<!--en:1878f4e7-->
tokens. Por exemplo, o Mistral 7B v0.1 :cite:`Jiang.Sablayrolles.Mensch.ea.2023` utilizou $w = 4{,}096$ ao longo de $L = 32$ camadas, abrangendo até $131{,}041$ tokens. Contudo, alcance teórico difere de recuperação direta: enquanto a autoatenção completa conecta quaisquer dois tokens em um único salto, uma pilha de janelas exige $\lceil \Delta / (w - 1) \rceil$ saltos sequenciais entre camadas para retransmitir uma informação através da distância $\Delta$. Uma informação retransmitida também é diluída a cada salto. A :numref:`fig_window-receptive-field` mostra o menor caso: sob média uniforme na janela ($w = 4$, $L = 4$), um token na fronteira $\Delta = 12$ chega ao longo de um único caminho de quatro saltos com peso $(1/4)^4 = 1/256$, contra $1/13$ em uma única camada global.

<!--en:ed7cdccc-->
![Janelas empilhadas contra uma camada global. À esquerda: com quatro camadas em janela de largura $w = 4$, a saída no canto superior direito depende de um cone de posições anteriores, e a entrada $\Delta = 12$ posições atrás chega até ela por um único caminho de quatro saltos (azul), com peso $(1/4)^4 = 1/256$ sob pesos de atenção uniformes. À direita: uma única camada global conecta as mesmas duas posições em um salto, com peso $1/13$.](../img/mdl-attention-window-receptive-field.svg)

<!--en:82b6aa27-->
### Camadas Globais

<!--en:a67aff3c-->
Para preservar a recuperação de longo alcance em um salto mantendo a maior parte da economia de memória e computação das janelas locais, arquiteturas modernas de contexto longo intercalam $r$ camadas em janela com uma camada de atenção completa (*global*) — por exemplo, o Gemma 3 usa $r = 5$ camadas em janela ($w = 1{,}024$) por camada global :cite:`Gemma.Team.2025`. Como uma camada em janela armazena no cache apenas os últimos $\min(n, w)$ pares de chaves e valores durante a geração (:numref:`sec_kv-cache`), a intercalação reduz o cache KV total à fração

<!--en:36f18588-->
de uma pilha inteiramente global ($\approx 27\%$ em $n = 8{,}192$ e $1/6$ assintoticamente para $r = 5, w = 1{,}024$).

<!--en:93d6aeee-->
### Blocos em um Kernel Fundido

<!--en:6f238f9d-->
Aplicar `window_mask` dentro de uma multiplicação densa de matrizes $n \times n$ ainda calcula todas as $n^2$ pontuações. Para alcançar tempo e memória $O(nw)$, uma implementação precisa avaliar apenas a faixa ativa — por exemplo, agrupando consultas em blocos de tamanho $w$ e atendendo apenas ao bloco de chaves atual e ao imediatamente anterior ($2nw$ pontuações no total):

<!--en:5d535bd9-->
Em um kernel de GPU em blocos como FlashAttention ou FlexAttention :cite:`Dong.Feng.Guessous.ea.2025`, o cálculo avança em blocos $b \times b$ ($b = 128$ por padrão no FlexAttention), e um bloco só é ignorado quando *todos* os seus $b^2$ elementos estão mascarados. Para $n = 2{,}048$ e $b = w = 128$, a máscara causal visita $T(T+1)/2$ dos $T^2$ blocos ($53.1\%$ para $T = n/b = 16$), enquanto a janela deslizante visita apenas o bloco diagonal e seu vizinho à esquerda em cada linha de blocos ($2T - 1 = 31$ blocos, ou $12.1\%$; :numref:`fig_window-tiles`):

<!--en:3abe58c9-->
![Blocos visitados por um kernel fundido, para $T = 16$ linhas de blocos. Os elementos sólidos indicam pontuações permitidas, e o restante claro de um quadrado marca um bloco cortado pela máscara, mas que o kernel ainda precisa visitar. A máscara causal (à esquerda) visita $T(T+1)/2 = 136$ blocos e corta apenas os $16$ da diagonal. A janela de largura $w = b$ (à direita) visita o bloco diagonal e seu vizinho à esquerda em cada linha, $2T - 1 = 31$ blocos, cortando cada um deles.](../img/mdl-attention-window-tiles.svg)

<!--en:520c915c-->
Tanto `windowed_attention` quanto o kernel fundido de janela deslizante do framework coincidem com a definição densa mascarada até o erro de arredondamento em float32:

<!--en:c89c427d-->
O kernel fundido é `flex_attention` com `create_block_mask`.

<!--en:b1dc7d9b-->
O kernel fundido é `dot_product_attention` com `local_window_size=(w - 1, 0)`.

<!--en:10b9afdb-->
### Comparação entre Kernels em Janela e Densos

<!--en:75e43f39-->
Com $T = n / 128$ linhas de blocos, a razão entre blocos causais ativos e blocos ativos em janela ($w = b = 128$) é $T(T + 1) / (2(2T - 1)) \approx T/4$, prevendo uma redução teórica de $64\times$ nos blocos para $n = 32{,}768$ ($T =
256$). Avaliamos ambas as máscaras dentro do mesmo kernel fundido em bfloat16 para $n \in [512, 32{,}768]$ ($H = 32$ cabeças, $d_h = 64$):

<!--en:d5394fd5-->
Acima de $n \approx 2{,}048$, o tempo de execução causal denso escala quadraticamente, enquanto o tempo em janela escala linearmente, alcançando uma aceleração $> 30\times$ em $n =
32{,}768$. Isso corresponde a algo entre metade e três quartos dos $64\times$ previstos pela contagem de blocos. A contagem trata cada bloco visitado como a mesma quantidade de trabalho; logo, é uma cota superior para o ganho, e não uma estimativa dele.

<!--en:0005a3d1-->
No FlexAttention, todo bloco visitado de uma faixa de largura $b$ é cortado pela fronteira da máscara (:numref:`fig_window-tiles`) e paga o custo do mascaramento elemento a elemento, enquanto os blocos internos do triângulo causal executam sem máscara.

<!--en:e92c71e0-->
A cuDNN não documenta como divide a matriz de pontuações em blocos, de modo que $b = 128$ é nossa suposição aqui.

<!--en:245ed4f7-->
## Atenção Linear

<!--en:5dddedf6-->
### Kernelizando a Pontuação

<!--en:837adff3-->
Em vez de restringir quais pares são pontuados, a *atenção linear* :cite:`Katharopoulos.Vyas.Pappas.ea.2020` substitui a similaridade exponencial $\exp(\mathbf{q}^\top\mathbf{k}/\sqrt{d_h})$ por um kernel fatorado $K(\mathbf{q}, \mathbf{k}) = \phi(\mathbf{q})^\top \phi(\mathbf{k})$ usando um mapa de características não negativo elemento a elemento $\phi: \mathbb{R}^{d_h} \to
\mathbb{R}_+^{d_h}$. Pela associatividade da multiplicação de matrizes,

<!--en:90221679-->
evitando a matriz $n \times n$ $\phi(\mathbf{Q})\phi(\mathbf{K})^\top$ em favor de uma matriz-resumo $d_h \times d_v$. Sob uma máscara causal ($s \le t$), colocar $\phi(\mathbf{q}_t)^\top$ em evidência nas somas do numerador e do denominador produz

<!--en:ca86aed8-->
Seguindo :citet:`Katharopoulos.Vyas.Pappas.ea.2020`, escolhemos $\phi(x) =
\mathrm{elu}(x) + 1 > 0$ elemento a elemento (com um pequeno $\epsilon = 10^{-6}$ no denominador contra *underflow* em float32). As somas de prefixos $(\mathbf{S}_t,
\mathbf{z}_t)$ satisfazem a recorrência linear

<!--en:715e1249-->
transformando a atenção causal em uma RNN cujo estado oculto é uma matriz de memória associativa $d_h \times d_v$ atualizada por produtos externos (um *programador de pesos rápidos*, :cite:`Schlag.Irie.Schmidhuber.2021`). Podemos avaliar a :eqref:`eq_linear-attn` tanto em paralelo via somas cumulativas (`cumsum`) quanto de forma recorrente, passo a passo, em memória $O(d_h d_v)$:

<!--en:5dbd7fcc-->
### Computação em Segmentos

<!--en:077f177e-->
Durante o treinamento em GPUs, materializar todas as $n$ matrizes intermediárias $\mathbf{S}_t \in \mathbb{R}^{d_h \times d_v}$ em `linear_attention_parallel` consome memória $O(n d_h d_v)$ (256 MiB por cabeça para $n = 16{,}384, d_h = d_v
= 64$), enquanto `linear_attention_recurrent` executa $n$ passos vetoriais sequenciais que subutilizam os núcleos matriciais da GPU. Particionar a sequência em segmentos (chunks) de comprimento $c$ :cite:`Yang.Wang.Shen.ea.2024` combina o melhor dos dois: para um segmento iniciando em $t_0$ com estado anterior $(\mathbf{S}, \mathbf{z})$,

<!--en:1ffb2719-->
de modo que tanto a atenção intrassegmento ($c \times c$) quanto a propagação de estado intersegmentos utilizam multiplicações densas de matrizes em $O(nc(d_h + d_v) + n d_h d_v)$ FLOPs e armazenam apenas $n/c$ estados de segmento:

<!--en:b56ce3a6-->
Todas as três formas calculam exatamente as mesmas saídas até o arredondamento em float32, e o estado recorrente ocupa constantes 16 KiB por cabeça ($64 \times 64 + 64$ valores float), independentemente do comprimento da sequência:

<!--en:15de51ec-->
### Capacidade e Nitidez

<!--en:546a03e8-->
Comprimir um número arbitrário de pares chave–valor em uma matriz de estado $d_h \times d_v$ impõe dois custos fundamentais:

<!--en:7f2398c8-->
1. **Capacidade associativa finita:** como $\phi(\mathbf{k}_s) \in
   \mathbb{R}_+^{d_h}$ é não negativo, uma consulta só consegue isolar um único valor armazenado sem interferência cruzada (crosstalk) se os vetores de características das chaves forem quase ortogonais (suportes quase disjuntos), limitando a recuperação exata a no máximo $d_h$ chaves.

<!--en:d4398c65-->
2. **Ausência de nitidez por temperatura:** na atenção softmax, reescalonar uma consulta por $\beta > 1$ exponencia as diferenças de pontuação ($e^{\beta \Delta}$), levando a distribuição a uma busca *one-hot* quando $\beta \to \infty$. Na atenção linear com $\phi(x) = \mathrm{elu}(x) + 1$, reescalonar $\mathbf{q}$ por um $\beta$ grande resulta em $\phi(\beta \mathbf{q}) \approx \beta\,
   \mathrm{relu}(\mathbf{q})$, de modo que o fator de escala $\beta$ se cancela entre numerador e denominador (Exercício :exref:`ex_attention-at-scale-feature-map`):

<!--en:29ab3538-->
### Revocação sob Cada Mecanismo

<!--en:e6db1d18-->
Ambos os limites, bem como o limite de uma janela, aparecem na busca mais simples que podemos formular. Armazenamos $N$ pares chave–valor aleatórios de largura $d_h = 64$, consultamos com uma das chaves armazenadas e contamos um acerto quando a saída tem maior produto interno com o valor correto do que com qualquer outro valor armazenado. Quatro mecanismos respondem à consulta: atenção softmax densa; uma janela que vê apenas os últimos $w = 16$ pares; atenção linear com o mapa de características elu+1; e o *estado de produtos externos* $\mathbf{q}^\top \sum_i \mathbf{k}_i \mathbf{v}_i^\top$, que corresponde à atenção linear com mapa de características identidade e sem normalizador. Este último deixa de lado o mapa de características, isolando por si só a capacidade de um estado $d_h
\times d_v$:

<!--en:f41101d4-->
A atenção softmax encontra o par para todo $N$. A janela só o encontra quando o par está entre os últimos $w$, de modo que sua revocação é cerca de $w/N$: perfeita em $N = 16$, um quarto em $N = 64$ e poucos pontos percentuais em $N = 1{,}024$. Mais impressionante é a atenção linear com elu+1, que falha já em $N = 16$, onde o estado tem quatro vezes mais linhas do que há pares para armazenar. Seus pesos não conseguem ganhar nitidez; assim, a saída fica próxima da média de todos os valores armazenados, e o valor correto mal se destaca.

<!--en:39c07a5c-->
O estado de produtos externos sai-se muito melhor e exibe o limite de capacidade com clareza. Para a consulta $\mathbf{q} = \mathbf{k}_j$, sua saída é $\|\mathbf{k}_j\|^2\, \mathbf{v}_j \approx d_h \mathbf{v}_j$ mais a interferência cruzada $\sum_{i \ne j} (\mathbf{k}_j^\top \mathbf{k}_i)\, \mathbf{v}_i$ proveniente dos outros pares. Cada coeficiente de interferência cruzada tem ordem de grandeza $\sqrt{d_h}$, de modo que o ruído em relação ao sinal é cerca de $\sqrt{(N - 1)/d_h}$. A revocação é quase perfeita até $N \approx d_h$, cai para cerca de dois terços em $N = 4 d_h$ e já entrou em colapso em $N = 16 d_h$. A atenção softmax preserva todos os $N$ pares e os recupera em qualquer $N$; um estado de tamanho fixo só recupera enquanto $N$ permanece próximo de sua largura.

<!--en:e1c036ad-->
## Escolhendo um Mecanismo

<!--en:06b82224-->
* **Atenção exata fundida** é o padrão para contextos curtos a médios, oferecendo recuperação exata em um salto com memória de trabalho $O(n)$.

<!--en:0d13a5f4-->
* **Camadas intercaladas de janela deslizante e globais** são o padrão em transformers de contexto longo (por exemplo, Gemma 3), reduzindo a memória do cache KV e os FLOPs em blocos nas camadas locais, enquanto preservam o roteamento global em um salto nas camadas globais periódicas.

<!--en:a42e3a7f-->
* **Atenção linear** requer portas de decaimento dependentes dos dados (para que elementos antigos possam ser esquecidos; veja o Exercício :exref:`ex_attention-at-scale-decaying-state` e o :numref:`chap_modern_rnn`) e intercalação híbrida com camadas completas de softmax (por exemplo, MiniMax-01, :cite:`MiniMax.2025`) para lidar com revocação associativa exata :cite:`Arora.Eyuboglu.Zhang.ea.2024,Yang.Wang.Shen.ea.2024`.

<!--en:30ac03ff-->
## Resumo

<!--en:1bd57f3e-->
A atenção por janela deslizante restringe cada consulta às $w$ chaves mais recentes, reduzindo a aritmética para $O(nw)$ e a memória de cache para $O(w)$, enquanto expande seu campo receptivo efetivo para $1 + L(w - 1)$ tokens ao longo de $L$ camadas; modelos modernos de contexto longo intercalam essas camadas locais com camadas periódicas de atenção global para preservar a recuperação em um único salto. Em GPUs, kernels em blocos concretizam essa aceleração pulando blocos $b \times b$ de pontuações inteiramente mascarados, a menos do custo extra de mascaramento nas fronteiras. A atenção linear segue, em vez disso, um caminho algébrico, substituindo a pontuação exponencial por um kernel de similaridade fatorado $\phi(\mathbf{q})^\top \phi(\mathbf{k})$ que reduz a atenção causal a uma recorrência $O(n)$ sobre um estado matricial fixo $d_h \times d_v$, treinável em segmentos paralelos. Como um estado de tamanho fixo com características não negativas não consegue aumentar a nitidez dos pesos por escalonamento da consulta nem armazenar mais que $O(d_h)$ chaves ortogonais sem interferência cruzada, arquiteturas práticas de atenção linear incorporam portas de decaimento dependentes dos dados e camadas híbridas de softmax.

<!--en:2294243a-->
## Exercícios

<!--en:5486f914-->
1. [code] **Blocos de um kernel fundido.** Um kernel fundido opera sobre blocos de pontuações $b \times b$ e só pula um bloco se a máscara o excluir por completo. Seja $T = n/b$.
    1. Mostre que uma máscara causal mantém $T(T+1)/2$ dos $T^2$ blocos, e que uma janela de largura $w = kb$, para um inteiro $k < T$, mantém $T(k + 1) - k(k + 1)/2$. Confira ambas as contagens com `tiles_visited`. Como a contagem muda quando $w$ não é múltiplo de $b$?
    1. Vários documentos são empacotados em uma única sequência de $n = 2048$ tokens, e a máscara combina causalidade com “mesmo documento”, como nas máscaras da :numref:`sec_attention-scoring-functions`. Usando `tiles_visited` com $b = 128$, compare quatro documentos de 512 tokens com documentos de 1000, 600, 300 e 148 tokens. Explique por que documentos cujas fronteiras não coincidem com fronteiras de blocos custam mais blocos.

<!--en:371f2083-->
1. [code] **O mapa de características.** O mapa de características $\phi(x) =
   \mathrm{elu}(x) + 1$ em `phi` é uma escolha entre muitas. Compare-o com $\phi(x) = \mathrm{relu}(x)$ e $\phi(x) = \exp(x)$, ambos aplicados elemento a elemento, em $n = 512$ consultas e chaves aleatórias de largura `d_h`.
    1. Para cada mapa, calcule a matriz de pesos da atenção linear causal com elementos
       $$\frac{\phi(\mathbf{q}_t)^\top \phi(\mathbf{k}_s)}{\sum_{s' \leq t} \phi(\mathbf{q}_t)^\top \phi(\mathbf{k}_{s'})}, \qquad s \leq t,$$
       e meça sua diferença absoluta máxima em relação à matriz de pesos do softmax causal `d2l.masked_softmax(Q @ K.T / math.sqrt(d_h), d2l.causal_mask(n))`, bem como a entropia média de suas linhas.
    1. Sob qual condição sobre $\mathbf{q}_t$ e as chaves $\mathbf{k}_1, \ldots, \mathbf{k}_t$ o mapa ReLU produz uma linha indefinida? Deduza a probabilidade desse evento na linha $t$ quando todos os elementos são normais padrão independentes, e avalie-a para $t = 1$ na largura $64$ e na largura $4$.
    1. A seção reescalonou as consultas por $\beta \in \{1, 4, 16\}$ e observou o maior peso. Faça o mesmo para os mapas ReLU e exponencial, medindo em vez disso a entropia média das linhas. Deduza, para cada um dos três mapas, o limite dos pesos normalizados quando $\beta \to \infty$, e explique por que nenhum deles se torna *one-hot* onde o softmax se torna.
   :exlabel:`ex_attention-at-scale-feature-map`

<!--en:ffa857b6-->
1. **Um mapa de características exato.** ● O kernel do softmax $K(\mathbf{q},
   \mathbf{k}) = \exp(\mathbf{q}^\top \mathbf{k} / \sqrt{d_h})$ também se fatora, mas apenas com infinitas características.
    1. Expanda $K$ em sua série de Taylor e mostre que o termo de grau $p$ é igual a $\phi_p(\mathbf{q})^\top \phi_p(\mathbf{k})$ para um mapa de características $\phi_p$ de dimensão $d_h^p$ construído a partir do produto tensorial de ordem $p$ de seu argumento.
    1. Trunque a série após o grau $2$. Mostre que o kernel truncado é positivo para todo par de $\mathbf{q}$ e $\mathbf{k}$, de modo que o normalizador da :eqref:`eq_linear-attn` não pode se anular, e dê a dimensão do mapa de características que concatena $\phi_0$, $\phi_1$ e $\phi_2$. Para $d_h = 64$ e valores de largura $64$, calcule o tamanho do estado $(\mathbf{S}, \mathbf{z})$ em precisão simples e o comprimento $n$ no qual o cache chave–valor de uma cabeça softmax atinge o mesmo tamanho. Um truncamento desse tipo é o mapa de características do Based :cite:`Arora.Eyuboglu.Zhang.ea.2024`.
    1. Tome como dado que a matriz $n \times n$ com elementos $K(\mathbf{x}_i, \mathbf{x}_j)$ é positiva definida para pontos distintos $\mathbf{x}_1, \ldots, \mathbf{x}_n$. Mostre que nenhum mapa de características de dimensão $D < n$ reproduz $K$ exatamente nesses pontos quando consultas e chaves coincidem.

<!--en:e3fd15be-->
1. [code] **Um estado com decaimento.** ● Atribua ao estado da :eqref:`eq_linear-attn-recurrence` um decaimento escalar $\gamma \in (0, 1)$,
   $$\mathbf{S}_t = \gamma\, \mathbf{S}_{t-1} + \phi(\mathbf{k}_t)\,\mathbf{v}_t^\top, \qquad \mathbf{z}_t = \gamma\, \mathbf{z}_{t-1} + \phi(\mathbf{k}_t).$$
    1. Mostre que a forma paralela passa a ponderar a contribuição da posição $s$ para a saída em $t$ por $\gamma^{t-s}$, e implemente-a reescalonando as somas cumulativas de `linear_attention_parallel` com potências de $\gamma$.
    1. Adicione o decaimento a `linear_attention_recurrent` e verifique que as duas formas concordam para $n = 512$ e $\gamma = 0.99$.
    1. O reescalonamento multiplica a posição $s$ por $\gamma^{-s}$ antes da soma cumulativa. Para qual $n$ isso causa *overflow* em precisão simples quando $\gamma = 0.9$ e quando $\gamma = 0.5$?
    1. Adicione o decaimento a `linear_attention_chunked`: reescalone cada posição em relação ao início de seu segmento e transporte o estado de um segmento ao seguinte com a recorrência decaída. Mostre que nenhum fator maior que $\gamma^{-c}$ aparece, execute o resultado para $\gamma = 0.5$, $n = 512$ e $c = 64$, e compare-o com a forma recorrente.
    1. Calcule o atraso no qual o peso $\gamma^{t-s}$ cai abaixo de $0.01$ para $\gamma = 0.99$. Uma tarefa exige lembrar um token situado $2000$ posições atrás, enquanto os tokens intermediários são irrelevantes. Explique por que nenhum $\gamma$ fixo atende simultaneamente a esse token e ao preenchimento intermediário, e o que um decaimento calculado a partir da própria entrada de cada token poderia fazer em vez disso.
   :exlabel:`ex_attention-at-scale-decaying-state`

<!--en:d968aeda-->
[Discussões](https://d2l.discourse.group/t/36882)

<!--en:5c10d5ce-->
Atenção em Janela, Esparsa e Linear<br>**máscaras de janela deslizante · campos receptivos em múltiplos saltos · esparsidade de blocos · atenção linear kernelizada · formas recorrente e em segmentos**

<!--en:d039d0df-->
::: {.slide title="Por Que a Atenção Exata Fundida Ainda Custa Tempo O(n²)"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:d9617a11-->
- O FlashAttention elimina a matriz de pontuações $O(n^2)$ na HBM, mas para $n = 32{,}768$ ($T = 256$ linhas de blocos com $b = 128$) ele ainda visita $T(T+1)/2 = \mathbf{32{,}896}$ blocos e mantém no cache todos os $32{,}768$ tokens KV.

<!--en:2069a223-->
- Para reduzir a aritmética abaixo de $\Theta(n^2 d)$ e limitar a memória na geração, precisamos **pontuar menos pares** (janelas: $511$ blocos) ou **fatorar o kernel de similaridade** (atenção linear: estado $d_h \times d_v$).

<!--en:c512d92b-->
::: {.slide title="Duas Rotas Arquiteturais para Atenção O(n)"}

<!--en:5d233c39-->
[Contrapartidas de Projeto]{.kicker}

<!--en:c4f28ad4-->
- **Rota 1 — Atenção por janela deslizante:** restringe cada consulta $i$ às suas $w$ chaves mais recentes ($i - w < j \le i$), preservando localmente a nitidez exata do softmax com custo $O(nw)$.

<!--en:9d141887-->
- **Rota 2 — Atenção linear:** substitui $\exp(\mathbf{q}^\top\mathbf{k}/\sqrt{d_h})$ por um produto de mapas de características não negativos $\phi(\mathbf{q})^\top\phi(\mathbf{k})$, comprimindo todas as chaves e valores passados em uma matriz de estado fixa $d_h \times d_v$.

<!--en:4013534e-->
::: {.slide title="Atenção por Janela Deslizante: A Máscara Causal em Faixa"}

<!--en:b0d9df37-->
[Atenção Local]{.kicker}

<!--en:2edb9e62-->
Uma janela deslizante causal de largura $w$ permite que a consulta $i$ atenda à chave $j$ se, e somente se, $j \le i$ (causalidade) e $i - j < w$ (localidade):

<!--en:2e3195dd-->
- **Conjunção booleana:** `window_mask(n, w)` é o E lógico (`&`) entre `d2l.causal_mask(n)` e a restrição de deslocamento `i[:, None] - i[None, :] < w`.

<!--en:3838cff9-->
- **Contagem linear de pares:** enquanto o triângulo causal retém $n(n+1)/2$ pares ativos, a faixa deslizante retém no máximo $nw$ pares ($\approx 4.2 \times 10^6$ contra $5.4 \times 10^8$ para $n = 32{,}768, w = 128$).

<!--en:27a1a8a5-->
::: {.slide title="Crescimento do Campo Receptivo em Camadas Empilhadas de Janela"}

<!--en:74d84392-->
[Propagação em Múltiplos Saltos]{.kicker}

<!--en:44a7314d-->
- Empilhar $L$ camadas de janela deslizante de largura $w$ avança até $w - 1$ posições para trás por camada:
  $$\textrm{Receptive Field}(L, w) = 1 + L(w - 1)$$

<!--en:5fa10706-->
- **Alcance teórico vs. atenuação efetiva:** alcançar a distância $\Delta$ requer $\lceil \Delta / (w - 1) \rceil$ saltos entre camadas; sob pesos uniformes na janela ($w = 4, L = 4$), um token de fronteira em $\Delta = 12$ chega com peso $(1/4)^4 = 1/256$.

<!--en:19fbeaa7-->
::: {.slide title="Intercalando Camadas de Atenção em Janela e Globais"}

<!--en:e878e77c-->
[Arquiteturas Híbridas de Contexto Longo]{.kicker}

<!--en:ac07ac06-->
- Transformers modernos de contexto longo intercalam $r$ camadas em janela com $1$ camada global completa:
  $$\frac{\textrm{Hybrid Cache}}{\textrm{All-Global Cache}} = \frac{r \min(n, w) + n}{(r + 1)\,n} \;\xrightarrow{\;n \gg w\;}\; \frac{1}{r + 1}$$

<!--en:5f253d61-->
- **Gemma 3 ($r = 5, w = 1{,}024$):** reduz o cache KV para **$17.3\%$** em $n = 128\text{K}$, garantindo um caminho de atenção global de 1 salto a cada 6 camadas.

<!--en:8bb505fb-->
::: {.slide title="Alcançando Custo O(nw) via Avaliação da Faixa em Blocos"}

<!--en:bc1cb38c-->
[Implementação em Blocos]{.kicker}

<!--en:d4e67c74-->
Passar `window_mask(n, w)` para um produto denso de matrizes $n \times n$ ainda calcula todas as $n^2$ pontuações. Para executar em tempo e memória genuinamente $O(nw)$, `windowed_attention` agrupa as consultas em blocos de tamanho $w$ e pontua cada bloco apenas contra seu próprio bloco de chaves e o anterior ($2nw$ pontuações):

<!--en:0f2239b1-->
::: {.slide title="Como Kernels Fundidos Exploram Esparsidade de Blocos na Máscara"}

<!--en:507b5f02-->
[Salto de Blocos em Hardware]{.kicker}

<!--en:acca214e-->
- Kernels de GPU em blocos (FlashAttention, kernels no estilo FlexAttention, cuDNN) particionam a matriz de pontuações $n \times n$ em blocos $b \times b$ (tipicamente $b = 128$) e pulam um bloco **somente se todos os seus $b^2$ elementos estiverem mascarados**.

<!--en:03709e14-->
- Para $n = 2{,}048$ e $b = w = 128$ ($T = n/b = 16$ linhas de blocos):
  - **Máscara causal:** visita $T(T+1)/2 = 136$ de $256$ blocos (**$53.1\%$**).
  - **Janela deslizante ($w = 128$):** visita apenas o bloco diagonal e seu vizinho imediato à esquerda por linha: $2T - 1 = 31$ blocos (**$12.1\%$**).

<!--en:07b4d257-->
::: {.slide title="Avaliando Kernels em Janela vs. Causais Densos" layout="tight"}

<!--en:56da99b6-->
[Escalonamento de Tempo Real até 32K]{.kicker}

<!--en:2dc398dd-->
- Medimos o tempo da atenção causal densa contra a atenção por janela deslizante ($w = 128$) dentro do mesmo kernel fundido compilado em `bfloat16` ($H = 32, d_h = 64$) de $n = 512$ a $n = 32{,}768$:

<!--en:d7ba6423-->
- **Inclinação linear vs. quadrática:** acima de $n = 2{,}048$, o tempo denso quadruplica a cada duplicação de $n$, enquanto o tempo em janela cresce linearmente ($2\times$ por duplicação).

<!--en:37e4d4b6-->
- **Aceleração $> 30\times$ em $32\text{K}$:** entre metade e três quartos da razão de blocos de $64.4\times$. A contagem de blocos trata cada bloco visitado como trabalho igual; logo, é uma cota superior para o ganho.

<!--en:6a9ac9a5-->
::: {.slide title="Atenção Linear: Fatorando o Kernel de Similaridade"}

<!--en:eb42d192-->
[Kernels Fatorados]{.kicker}

<!--en:10813951-->
- **Atenção linear** (Katharopoulos et al., 2020) substitui $\exp(\mathbf{q}^\top\mathbf{k}/\sqrt{d_h})$ por $K(\mathbf{q}, \mathbf{k}) = \phi(\mathbf{q})^\top \phi(\mathbf{k})$, em que $\phi(x) = \mathrm{elu}(x) + 1 > 0$:
  $$\bigl(\phi(\mathbf{Q})\,\phi(\mathbf{K})^\top\bigr)\,\mathbf{V} \;=\; \phi(\mathbf{Q})\,\bigl(\phi(\mathbf{K})^\top \mathbf{V}\bigr)$$

<!--en:2e7187ec-->
- **O truque da associatividade:** calcular $\phi(\mathbf{K})^\top \mathbf{V} \in \mathbb{R}^{d_h \times d_v}$ primeiro reduz o custo de $\Theta(n^2 d_h)$ para **$\Theta(n d_h d_v)$** sem jamais formar uma matriz $n \times n$.

<!--en:632b15be-->
::: {.slide title="Atenção Linear Causal como uma RNN de Pesos Rápidos"}

<!--en:6cf6f5bb-->
[Estado Matricial Recorrente]{.kicker}

<!--en:e39a46e9-->
- Sob uma máscara causal ($s \le t$), colocar $\phi(\mathbf{q}_t)^\top$ em evidência nas somas transforma a atenção linear causal em uma recorrência exata:
  $$\mathbf{o}_t^\top = \frac{\phi(\mathbf{q}_t)^\top \mathbf{S}_t}{\phi(\mathbf{q}_t)^\top \mathbf{z}_t + \epsilon}, \qquad \mathbf{S}_t = \mathbf{S}_{t-1} + \phi(\mathbf{k}_t)\,\mathbf{v}_t^\top$$

<!--en:818751a9-->
- **Estado constante na geração:** $(\mathbf{S}_t, \mathbf{z}_t)$ tem tamanho fixo $d_h d_v + d_h$ ($16.25\text{ KiB}$ em `float32` para $d_h = d_v = 64$) para qualquer comprimento de sequência $n$.

<!--en:ebf61ddf-->
::: {.slide title="Atenção Linear Paralela e Recorrente em Código"}

<!--en:3e003ea9-->
[Duas Avaliações Equivalentes]{.kicker}

<!--en:70efb962-->
Como a recorrência de estado $\mathbf{S}_t = \sum_{s \le t} \phi(\mathbf{k}_s)\mathbf{v}_s^\top$ é uma soma de prefixos, podemos avaliá-la em paralelo via `cumsum` ou sequencialmente passo a passo. A forma paralela (treinamento):

<!--en:f1f2d486-->
::: {.slide title="Atenção Linear Paralela e Recorrente em Código (cont.)"}

<!--en:3e003ea9-2-->
[Duas Avaliações Equivalentes]{.kicker}

<!--en:d9e27076-->
A forma recorrente (geração) mantém um estado $(d_h, d_v)$ e o atualiza token a token:

<!--en:47f458fd-->
::: {.slide title="Atenção Linear em Segmentos: Treinamento Eficiente em Hardware"}

<!--en:2be2e366-->
[Forma Paralela por Segmentos]{.kicker}

<!--en:dc37a9db-->
- **Decomposição em segmentos (Yang et al., 2024):** divide a sequência em $n/c$ segmentos de comprimento $c$ ($c = 64$); para um segmento iniciando em $t_0$ com estado anterior $(\mathbf{S}, \mathbf{z})$:
  $$\mathbf{o}_t^\top = \frac{\phi(\mathbf{q}_t)^\top \mathbf{S} + \sum_{t_0 \le s \le t} \big(\phi(\mathbf{q}_t)^\top\phi(\mathbf{k}_s)\big)\,\mathbf{v}_s^\top}{\phi(\mathbf{q}_t)^\top \mathbf{z} + \sum_{t_0 \le s \le t} \phi(\mathbf{q}_t)^\top\phi(\mathbf{k}_s) + \epsilon}$$

<!--en:11ae8593-->
- Executa tanto os termos intersegmentos ($\mathbf{Q}_p \mathbf{S}$) quanto os intrassegmento ($\mathrm{tril}(\mathbf{Q}_p \mathbf{K}_p^\top)\mathbf{V}_c$) como GEMMs densas em Tensor Cores, armazenando apenas $n/c$ estados de segmento.

<!--en:78c1bba5-->
::: {.slide title="Implementando e Verificando a Atenção Linear em Segmentos"}

<!--en:7c74fdb6-->
[Código em Segmentos e Equivalência]{.kicker}

<!--en:0cab97ec-->
`linear_attention_chunked` coincide com as outras duas formas até a precisão de `float32` ($\sim 10^{-7}$):

<!--en:9b0ee779-->
::: {.slide title="Comparação dos Três Modos de Execução da Atenção Linear"}

<!--en:eb93d8b3-->
[Comparação de Sistemas]{.kicker}

<!--en:86d14685-->
- **Paralelo (`cumsum`):** materializa todas as $n$ matrizes de estado ($256\text{ MiB}$ em $n = 16\text{K}$); útil apenas para sequências curtas de depuração.

<!--en:f301ba9f-->
- **Laço recorrente:** estado constante de $16\text{ KiB}$ ($O(1)$ por passo); ideal para geração token a token.

<!--en:ad504271-->
- **Em segmentos ($c = 64$):** combina GEMMs em Tensor Cores com memória de estado $64\times$ menor para treinamento paralelo e *prefill* rápidos.

<!--en:c822fc80-->
::: {.slide title="Limites da Atenção Linear: Capacidade e Nitidez"}

<!--en:beae4b52-->
[Limitações Fundamentais]{.kicker}

<!--en:a260c2f9-->
Comprimir um histórico ilimitado de pares chave–valor em uma matriz fixa $d_h \times d_v$ com um mapa de características finito $\phi$ impõe duas penalidades fundamentais de recuperação:

<!--en:a2443622-->
- **1. Capacidade ortogonal finita ($\le d_h$ chaves):** como $\mathbf{S}_t = \sum_{s \le t} \phi(\mathbf{k}_s)\mathbf{v}_s^\top$ soma produtos externos em $\mathbb{R}^{d_h \times d_v}$, recuperar $\mathbf{v}_s$ sem interferência cruzada exige que $\phi(\mathbf{q}_t)$ seja ortogonal a $\phi(\mathbf{k}_{s'})$ para $s' \neq s$ — o que é possível para no máximo $d_h$ chaves.

<!--en:da78c2d3-->
- **2. Sem nitidez por temperatura:** no softmax, reescalonar $\mathbf{q} \mapsto \beta \mathbf{q}$ exponencia as diferenças de pontuação ($e^{\beta\Delta} \to \infty$), convergindo para uma busca *1-hot*. Para $\phi(x) = \mathrm{elu}(x) + 1$, um $\beta$ grande produz $\phi(\beta \mathbf{q}) \approx \beta\,\mathrm{relu}(\mathbf{q})$, e $\beta$ **cancela-se entre numerador e denominador**.

<!--en:aa1a6cf0-->
::: {.slide title="Guia de Engenharia: Escolhendo um Mecanismo de Atenção"}

<!--en:79da16e4-->
[Guia de Decisão Arquitetural]{.kicker}

<!--en:611485e1-->
- **Contextos curtos/médios ($n \le 32\text{K}$):** FlashAttention exato fundido (tempo $\Theta(n^2 d)$, revocação completa em 1 salto).

<!--en:9aa817bd-->
- **Contextos longos ($n = 128\text{K}\text{--}1\text{M}$):** janela deslizante intercalada + camadas globais periódicas (por exemplo, o esquema $5{:}1$ do Gemma 3 reduz o cache KV para $17\%$).

<!--en:10dee32b-->
- **Streaming com estado constante:** atenção linear com portas / RNNs modernas com portas de decaimento dependentes da entrada $\gamma_t$ + camadas híbridas de softmax.

<!--en:0ace03ab-->
::: {.slide title="Teste de Conceitos: Blocos, Caches e Kernels Lineares"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:e2f7e05b-->
1. **Largura de janela menor que o bloco:** em um kernel fundido com tamanho de bloco $b = 128$ para comprimento de sequência $n = 2{,}048$ ($T = 16$ linhas de blocos), uma janela causal de largura $w = 128$ visita $2T - 1 = 31$ blocos. Quantos blocos $128 \times 128$ o kernel visita se você reduzir a janela para $w = 32$?

<!--en:dacbd070-->
2. **Escalonamento com mapa de características ReLU:** se você usar $\phi(x) = \mathrm{relu}(x)$ na atenção linear e multiplicar um vetor de consulta $\mathbf{q}_t$ por $\beta = 16$ (supondo $\phi(\mathbf{q}_t)^\top \mathbf{z}_t > 0$), o quanto mudam os pesos de atenção?

<!--en:d80f2efd-->
3. **Mapa de características de Taylor de grau 2 (Based):** expandir $\exp(\mathbf{q}^\top\mathbf{k}/\sqrt{d_h}) \approx 1 + \frac{\mathbf{q}^\top\mathbf{k}}{\sqrt{d_h}} + \frac{(\mathbf{q}^\top\mathbf{k})^2}{2d_h}$ fatora-se em um mapa de características de dimensão $D = 1 + d_h + d_h^2$. Para $d_h = 64$, qual é o tamanho do estado $\mathbf{S}_t \in \mathbb{R}^{D \times d_v}$ ($d_v = 64$), e a partir de qual comprimento de sequência $n$ o cache KV do softmax o ultrapassa?

<!--en:07dcea37-->
::: {.slide title="Teste de Conceitos: Blocos, Caches e Kernels Lineares (Respostas)"}

<!--en:929b7671-2-->
[Verifique Seu Entendimento]{.kicker}

<!--en:557b98b6-->
**Respostas:**

<!--en:bc4d5998-->
1. **Ainda $31$ blocos.** Como o kernel só pula blocos $128 \times 128$ completamente vazios, qualquer janela $2 \le w \le 128$ cruza a fronteira para o bloco vizinho à esquerda e visita exatamente os mesmos $2T - 1 = 31$ blocos.

<!--en:31cbd9c5-->
2. **Mudança zero.** Como $\mathrm{relu}(16x) = 16\,\mathrm{relu}(x)$ é positivamente homogênea de grau 1, o fator $16$ cancela-se identicamente entre numerador e denominador.

<!--en:356a13ac-->
3. **$D = 1 + 64 + 4{,}096 = 4{,}161$**, de modo que $\mathbf{S}_t$ armazena $4{,}161 \times 64$ valores float ($1.02\text{ MiB}$ em fp32), igualando o cache KV do softmax ($2 \times 64$ valores float/token) em **$n = 2{,}081$ tokens**.

<!--en:7da8e1ec-->
::: {.slide title="Resumo: Atenção em Janela e Atenção Linear"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:51cbf751-->
| Conceito / variante | Regra matemática | Custo de tempo e memória | Principal contrapartida / lição de engenharia |

<!--en:dd7faa32-->
| **Janela deslizante causal** | $j \le i$ e $i - j < w$ | $\Theta(nwd)$ FLOPs, cache $O(wd)$ | $L$ camadas alcançam $1 + L(w-1)$ tokens por retransmissão em múltiplos saltos |

<!--en:bd018e26-->
| **Híbrida janela + global** | $r$ camadas em janela para $1$ global | Fração do cache $\to \dfrac{1}{r+1}$ para $n \gg w$ | Preserva recuperação de longo alcance em 1 salto com uma fração do cache KV |

<!--en:2a9e9fbf-->
| **Esparsidade em blocos** | Pula bloco $b \times b$ se todos os $b^2$ elementos forem `False` | Janela $w=b$ visita $2T-1$ vs. $T(T+1)/2$ blocos | Aceleração $> 30\times$ em $n=32\text{K}$; alinhe $w$ e documentos empacotados ao tamanho de bloco $b$ |

<!--en:b76af88d-->
| **Atenção linear** | $\mathbf{o}_t^\top = \dfrac{\phi(\mathbf{q}_t)^\top \mathbf{S}_t}{\phi(\mathbf{q}_t)^\top \mathbf{z}_t + \epsilon}$ | $\Theta(n d_h d_v)$ FLOPs, **estado $O(d_h d_v)$** | A associatividade $(\phi(\mathbf{Q})\phi(\mathbf{K})^\top)\mathbf{V} = \phi(\mathbf{Q})(\phi(\mathbf{K})^\top\mathbf{V})$ elimina $n^2$ |

<!--en:1ed986e8-->
| **Forma linear em segmentos** | Intrassegmento $c \times c$ + intersegmentos $\mathbf{Q}_p\mathbf{S}$ | $\Theta(nc d_h + n d_h d_v)$ FLOPs | Executa em Tensor Cores de GPU sem armazenar $n$ matrizes completas de estado |

<!--en:42af3a35-->
| **Capacidade e nitidez** | $\operatorname{rank}(\mathbf{S}_t) \le d_h$; $\beta$ cancela-se para $\mathrm{elu}+1$ | Armazena no máximo $d_h$ chaves ortogonais | Requer portas de decaimento dependentes dos dados $\gamma_t$ e camadas híbridas de softmax |
