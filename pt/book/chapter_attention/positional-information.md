<!--en:eaf2b34b-->
# Informação Posicional

<!--en:81c8f7a4-->
As frases *“dog bites man”* e *“man bites dog”* contêm as mesmas três palavras. Passadas pela camada de autoatenção sem máscara da :numref:`sec_multihead-attention`, elas produzem exatamente os mesmos vetores de saída em ordem permutada, pois os pesos de atenção dependem unicamente do conteúdo dos tokens. Para distinguir a ordem das palavras, a informação posicional precisa ser injetada na representação ou na regra de pontuação.

<!--en:9437f17f-->
Os esquemas posicionais dividem-se em três famílias principais: somar um vetor de posição $\mathbf{p}_i$ ao embedding de cada token, rotacionar consultas e chaves por ângulos dependentes da posição (*embeddings posicionais rotacionais*, RoPE) ou subtrair uma penalidade de distância das pontuações de atenção (*ALiBi*). Embora todos os três distingam posições dentro do comprimento de contexto do treinamento, eles se comportam de modo muito diferente quando solicitados a extrapolar para sequências mais longas. Primeiro formalizamos a simetria de permutação da autoatenção e, em seguida, construímos e comparamos cinco esquemas posicionais em um modelo de linguagem em nível de bytes de duas camadas apenas com atenção (`TinyCharLM`), treinado no comprimento $128$ e avaliado até o comprimento $512$.

<!--en:d55116c7-->
## Equivariância a Permutações

<!--en:bbac62b1-->
Seja $\mathbf{X} \in \mathbb{R}^{n \times d}$ a matriz com $n$ vetores de tokens e seja $f(\mathbf{X}) = \mathrm{softmax}(\mathbf{S})\,\mathbf{X}\mathbf{W}_v$, com $\mathbf{S} = \mathbf{X}\mathbf{W}_q(\mathbf{X}\mathbf{W}_k)^\top/\sqrt{d_h}$, a autoatenção sem máscara (:numref:`sec_multihead-attention`) com dropout desativado. Reordenar os $n$ tokens corresponde a multiplicar $\mathbf{X}$ pela esquerda por uma matriz de permutação $n \times n$, $\boldsymbol{\Pi}$.

<!--en:588907e2-->
**Proposição (Equivariância a Permutações).** Para toda matriz de permutação $\boldsymbol{\Pi}$, vale $f(\boldsymbol{\Pi} \mathbf{X}) = \boldsymbol{\Pi}
f(\mathbf{X})$.

<!--en:1e186a78-->
**Demonstração.** Como as projeções lineares atuam linha a linha, $(\boldsymbol{\Pi}\mathbf{X})\mathbf{W} = \boldsymbol{\Pi}(\mathbf{X}\mathbf{W})$ para $\mathbf{W}_q, \mathbf{W}_k, \mathbf{W}_v$. A matriz de pontuações torna-se $\boldsymbol{\Pi} \mathbf{S} \boldsymbol{\Pi}^\top$. Como o softmax por linha comuta com permutações de linhas e colunas, $\mathrm{softmax}(\boldsymbol{\Pi} \mathbf{S} \boldsymbol{\Pi}^\top) =
\boldsymbol{\Pi}\, \mathrm{softmax}(\mathbf{S})\, \boldsymbol{\Pi}^\top$. Multiplicar pelos valores permutados $\boldsymbol{\Pi}\mathbf{X}\mathbf{W}_v$ e usar $\boldsymbol{\Pi}^\top \boldsymbol{\Pi} = \mathbf{I}$ produz $\boldsymbol{\Pi} f(\mathbf{X})$. Concatenar cabeças e aplicar $\mathbf{W}_o$ linha a linha preserva a equivariância. $\blacksquare$

<!--en:a448c398-->
Verificamos numericamente a equivariância a permutações em uma camada `MultiHeadAttention` de quatro cabeças:

<!--en:7794bbee-->
Empilhar camadas equivariantes ou MLPs por token preserva a equivariância. Note, porém, que uma *máscara causal* quebra a simetria de permutação porque a posição $i$ atende sobre $i+1$ predecessores — uma assimetria explorada pelo *NoPE* adiante.

<!--en:8ed36138-->
## Embeddings Posicionais Absolutos

<!--en:8953f510-->
O Transformer original :cite:`Vaswani.Shazeer.Parmar.ea.2017` quebra a simetria de permutação na entrada somando um vetor de posição $\mathbf{p}_i
\in \mathbb{R}^d$ (linha $i$ de $\mathbf{P}$) ao embedding de cada token $\mathbf{x}_i$: embaralhar os tokens leva $\mathbf{X} + \mathbf{P}$ em $\boldsymbol{\Pi}\mathbf{X} + \mathbf{P} \neq
\boldsymbol{\Pi}(\mathbf{X} + \mathbf{P})$.

<!--en:f0d50527-->
### Posições Aprendidas

<!--en:7382974a-->
Modelos como o BERT :cite:`Devlin.Chang.Lee.ea.2018` e o GPT-2 :cite:`Radford.Wu.Child.ea.2019` tratam $\mathbf{P} \in \mathbb{R}^{L_{\max}
\times d}$ como uma tabela treinável de embeddings com uma linha de parâmetros por posição até um comprimento máximo fixo $L_{\max}$. Como as linhas além do comprimento de contexto do treinamento nunca recebem gradientes, uma tabela aprendida não consegue extrapolar para posições não vistas.

<!--en:b383b8bf-->
### Codificações Senoidais

<!--en:66cb9e89-->
Para definir vetores de posição para comprimentos arbitrários sem parâmetros aprendidos, :citet:`Vaswani.Shazeer.Parmar.ea.2017` preenchem a linha $i$ de $\mathbf{P}$ com senos e cossenos em $d/2$ frequências geometricamente espaçadas $\omega_m =
10000^{-2m/d}$:

<!--en:aa50e297-->
À medida que $\omega_m$ diminui de $1$ radiano por token ($m = 0$) em direção a $10^{-4}$ ($m = d/2 - 1$), os pares de colunas atuam como um análogo contínuo de um contador binário: colunas de índice baixo oscilam rapidamente para separar posições vizinhas, enquanto colunas de índice alto variam lentamente ao longo de regiões amplas.

<!--en:bcda5c59-->
Exibir a matriz completa de codificação $60 \times 32$ `P` como um mapa de calor mostra como pares de alta frequência que oscilam rapidamente à esquerda dão lugar a pares de baixa frequência que variam lentamente à direita, de modo muito semelhante aos dígitos binários de um contador inteiro:

<!--en:69b3a8eb-->
### Codificações Senoidais como Rotações

<!--en:d9fb6f03-->
Pelas identidades trigonométricas de adição de arcos, deslocar a posição $i$ por um deslocamento $\delta$ aplica uma rotação $2 \times 2$ dependente apenas de $\delta$ a cada par de frequências $(2m, 2m+1)$:

<!--en:ff9ec4d9-->
Todavia, como $\mathbf{p}_i$ é *somado* a $\mathbf{x}_i$, a pontuação bilinear de atenção com $\mathbf{A} = \mathbf{W}_q \mathbf{W}_k^\top /
\sqrt{d_h}$ expande-se em quatro termos:

<!--en:cff8dc2e-->
Os dois termos cruzados acoplam conteúdo à posição *absoluta* (variando quando $i$ e $j$ se deslocam juntos), e até mesmo $\mathbf{p}_i^\top \mathbf{A}\,
\mathbf{p}_j$ só depende puramente de $j - i$ se $\mathbf{A}$ for bloco-diagonal com blocos $2 \times 2$ de rotação escalonada (Exercício :exref:`ex_positional-information-additive-codes`).

<!--en:31aead68-->
## Embeddings Posicionais Rotacionais

<!--en:c5810dcc-->
Os *embeddings posicionais rotacionais* (RoPE) :cite:`Su.Lu.Pan.ea.2021` aplicam transformações de posição de forma *multiplicativa* às consultas e às chaves, de modo que toda pontuação dependa apenas do deslocamento relativo $j - i$:

<!--en:5fdb4a90-->
Exigir $\mathbf{R}_i^\top \mathbf{R}_j = \mathbf{R}_{j-i}$ com $\mathbf{R}_0$ de posto completo implica: (1) $\mathbf{R}_0 = \mathbf{I}$ (a partir de $\mathbf{R}_0^\top
\mathbf{R}_0 = \mathbf{R}_0$); (2) $\mathbf{R}_i^\top \mathbf{R}_i =
\mathbf{I}$, de modo que toda $\mathbf{R}_i$ é ortogonal e preserva normas; e (3) $\mathbf{R}_{i+j} = \mathbf{R}_i \mathbf{R}_j$, logo $\mathbf{R}_i =
\mathbf{R}_1^i$. Em uma base ortonormal apropriada (absorvível em $\mathbf{W}_q, \mathbf{W}_k$), toda matriz ortogonal $\mathbf{R}_1$ decompõe-se em rotações planas $2 \times 2$. O RoPE particiona as $d_h$ coordenadas de cada consulta e chave em $d_h/2$ pares e rotaciona o par $m$ na posição $i$ por $i\omega_m$ com $\omega_m = 10000^{-2m/d_h}$ (:numref:`fig_rope-rotation`):

<!--en:5c2cf492-->
Os valores não são rotacionados, garantindo que a saída da camada permaneça invariante a deslocamentos globais de posição. O RoPE é a codificação posicional padrão nos modelos modernos de linguagem de pesos abertos.

<!--en:71e13ed8-->
![Embeddings rotacionais rotacionam cada par bidimensional de características da consulta e da chave por um ângulo proporcional à posição. Deslocar ambas as posições pela mesma quantidade, aqui por 3, rotaciona ambos os vetores juntos e mantém inalterado o ângulo entre eles ($2\theta + \varphi$ em ambos os painéis) — e, portanto, a pontuação de atenção. Aqui $\theta = \omega_m$ é o ângulo pelo qual o par $m$ gira por posição, e $\varphi$ é o ângulo entre a consulta e a chave sem rotação.](../img/mdl-attention-rope-rotation.svg)

<!--en:ebe96f42-->
Deslocar todas as posições por um deslocamento arbitrário deixa as pontuações do RoPE idênticas até o arredondamento de float32, ao passo que as pontuações senoidais aditivas mudam em $O(1)$ devido aos termos cruzados conteúdo–posição da :eqref:`eq_pos-four-terms`:

<!--en:8af2b07b-->
## Penalidades de Distância e Ausência de Codificação

<!--en:34a5e94e-->
Dois esquemas adicionais deixam intocados os vetores de token, de consulta e de chave:

<!--en:20be502d-->
* **ALiBi** (*Attention with Linear Biases*, :cite:`Press.Smith.Lewis.2022`) subtrai uma penalidade linear de distância diretamente das pontuações causais de atenção na cabeça $h \in \{1, \ldots, H\}$:

  $$
  \mathrm{score}_{ij} = \frac{\mathbf{q}_i^\top \mathbf{k}_j}{\sqrt{d_h}} - m_h\,(i - j), \qquad m_h = 2^{-8h/H}.
  $$
  :eqlabel:`eq_alibi-def`

  As inclinações geométricas $m_h$ (por exemplo, $1/4, 1/16, 1/64, 1/256$ para $H = 4$) dotam cabeças diferentes de diferentes horizontes de recência e não exigem tamanho fixo de tabela.

<!--en:e425cbf7-->
* **NoPE** (*No Positional Encoding*, :cite:`Kazemnejad.Padhi.Ramamurthy.ea.2023`) não adiciona nenhum sinal posicional explícito, apoiando-se unicamente na máscara causal (que expõe $i + 1$ chaves na posição $i$) para quebrar a simetria de permutação.

<!--en:9d2f8ab2-->
## Extrapolação Além do Comprimento de Treinamento

<!--en:8fa07ec4-->
Para comparar como esses cinco esquemas se saem dentro da distribuição e ao extrapolar para contextos mais longos, treinamos no comprimento $L = 128$ bytes e avaliamos a perplexidade nos comprimentos $128$, $256$ e $512$.

<!--en:10838bd3-->
### O Modelo de Linguagem TinyCharLM

<!--en:a32739ea-->
`TinyCharLM` representa os 256 valores de byte em largura $d = 128$, aplica dois blocos causais de autoatenção ($H = 4$ cabeças de largura $d_h = 32$, sem camadas de MLP nem de normalização, para que a posição entre exclusivamente por `pos`) e projeta de volta para logits de bytes via pesos de embedding compartilhados :cite:`Press.Wolf.2017`.

<!--en:bc8f79b0-->
Em `embed`, a tabela senoidal é escalonada por $1/\sqrt{d}$ para que seus elementos acompanhem a escala dos embeddings de tokens $\mathcal{N}(0, 0.02^2)$ sem alterar os logits de saída compartilhados:

<!--en:ad338f01-->
Em `attend`, o RoPE rotaciona consultas e chaves, enquanto o ALiBi soma o viés de distância $-m_h(i - j)$ às pontuações antes do softmax:

<!--en:060eb7bf-->
### O Experimento

<!--en:336100b8-->
Treinamos três sementes de cada esquema por $3{,}000$ passos do AdamW em janelas de 128 bytes de `d2l.WikiText103` (:numref:`subsec_tinylm`).

<!--en:9d0ab10b-->
Avaliamos a perplexidade de validação nos mesmos bytes de validação reagrupados em janelas de $n \in \{128, 256, 512\}$, ao lado de um baseline fechado de bigrama de bytes.

<!--en:f4880414-->
Para ancorar esses números, calculamos a perplexidade exata do bigrama em nível de bytes nas mesmas janelas de validação a partir das contagens empíricas de transição com suavização de Laplace sobre o corpus de treinamento:

<!--en:cd2e6a1f-->
No comprimento de treinamento ($n = 128$), o RoPE atinge a menor perplexidade ($7.3$), à frente dos esquemas aprendido ($9.6$), senoidal ($9.7$--$9.8$) e ALiBi ($9.9$--$10.0$), todos superando o baseline de bigrama de bytes ($11.6$); o NoPE permanece no nível de bigrama neste pequeno modelo de dois blocos.

<!--en:4bcb9820-->
Em $n = 512$, os três esquemas cujas representações encontram valores fora da faixa de treinamento degradam-se acentuadamente: embeddings aprendidos atingem linhas não treinadas ($128$--$511$), colunas lentas senoidais assumem valores nunca vistos e os pares de baixa frequência do RoPE giram até ângulos inéditos no treinamento. A perplexidade do ALiBi permanece estável em $9.9$. Para entender por quê, medimos a fração do peso de atenção que as quatro cabeças do ALiBi atribuem a chaves a distância $\ge 128$ e comparamos contra o mascaramento de todas as chaves a distância $\ge 128$:

<!--en:9876812d-->
Confirmamos isso diretamente com `WindowedALiBi`, que copia os pesos treinados do ALiBi e mascara rigidamente todas as chaves a distância $\ge 128$ (`window=train_len`) ao avaliar no comprimento $T = 512$:

<!--en:7a33f43c-->
Remover todas as chaves a distância $\ge 128$ deixa inalterada a perplexidade do ALiBi: suas cabeças íngremes já ignoram chaves distantes, e suas cabeças suaves calculam uma média ampla ponderada por recência que nada ganha com bytes além da posição 128. Assim, uma curva plana de extrapolação indica que um esquema evita quebrar diante de chaves distantes, e não necessariamente que extrai delas informação de longo alcance.

<!--en:a0e5a8a0-->
### Estendendo o Contexto de um Modelo Treinado

<!--en:3430fec0-->
Por que o RoPE quebra além do comprimento de treinamento $L = 128$, e como podemos corrigi-lo? Para largura de cabeça $d_h = 32$, os $16$ pares de coordenadas têm períodos $2\pi / \omega_m = 2\pi \cdot 10000^{m/16}$. Os primeiros $6$ pares *rápidos* têm períodos $\le 112 < 128$ e já completam rotações inteiras dentro da janela de treinamento; os $10$ pares *lentos* restantes têm períodos de $199$ a $35{,}000$ e giram para regiões angulares nunca vistas em $n = 512$.

<!--en:16186e4c-->
A *interpolação de posições* :cite:`Chen.Wong.Chen.ea.2023` multiplica todos os ângulos por $128 / 512 = 1/4$ para mapear a nova faixa de contexto de volta ao intervalo treinado $[0, 128)$. Contudo, reescalar os pares rápidos sem ajuste fino destrói as diferenças locais de fase usadas para distinguir bytes vizinhos. Deixar intocados os pares rápidos e reescalar *apenas* os pares lentos — ideia central do *YaRN* :cite:`Peng.Quesnelle.Fan.ea.2024` e do *escalonamento ciente de NTK* (que aumenta a base $b \mapsto b\, s^{d_h/(d_h - 2)}$) — recupera a maior parte da perplexidade na extrapolação sem nenhum custo de treinamento:

<!--en:ec44e8a7-->
Reescalar apenas os pares lentos reduz a perplexidade no comprimento 512 de cerca de $27$ para cerca de $9$ sem atualizar um único peso, e um breve ajuste fino no comprimento alvo elimina a diferença restante (Exercício :exref:`ex_positional-information-position-interpolation`).

<!--en:30ac03ff-->
## Resumo

<!--en:767d02ff-->
A autoatenção sem máscara é equivariante a permutações, satisfazendo $f(\boldsymbol{\Pi} \mathbf{X}) = \boldsymbol{\Pi} f(\mathbf{X})$ para toda permutação de tokens $\boldsymbol{\Pi}$. Embeddings posicionais aditivos (aprendidos ou senoidais) quebram essa simetria na entrada, mas introduzem termos cruzados conteúdo–posição atrelados a índices absolutos e degradam-se além do comprimento de treinamento. Exigir que as pontuações de atenção dependam unicamente do deslocamento relativo $j - i$ impõe rotações planas ortogonais sobre consultas e chaves (*RoPE*), ao passo que o *ALiBi* subtrai uma penalidade linear de distância por cabeça $-m_h(i - j)$. Além da janela de treinamento, o RoPE degrada-se especificamente nos pares de coordenadas de baixa frequência cujos comprimentos de onda excedem o comprimento de treinamento, e interpolar seletivamente esses pares lentos mantendo intactos os pares de alta frequência restaura o desempenho em contextos longos.

<!--en:2294243a-->
## Exercícios

<!--en:f3b22fbe-->
1. **Posições distintas, códigos distintos.** Seja $\mathbf{p}_i$ a linha $i$ da tabela senoidal da :eqref:`eq_sinusoidal-def` de largura $d$, com as frequências $\omega_m = 1/10000^{2m/d}$.
    1. Mostre que
       $$\mathbf{p}_i^\top \mathbf{p}_{i+\delta} = \sum_{m=0}^{d/2-1} \cos(\delta\,\omega_m),$$
       deduza $\|\mathbf{p}_i - \mathbf{p}_{i+\delta}\|^2$ a partir disso e conclua que ambas as grandezas dependem exclusivamente do deslocamento $\delta$.
    1. Conclua que $\mathbf{p}_i = \mathbf{p}_{i'}$ somente se $(i - i')\,\omega_m$ for múltiplo de $2\pi$ para todo $m$, e que nenhum par de posições inteiras distintas compartilha uma mesma linha, qualquer que seja o valor de `max_len`.
    1. O par mais rápido tem período $2\pi$, de modo que quase se repete em deslocamentos inteiros próximos de múltiplos de $2\pi$. Encontre o deslocamento $\delta < 512$ no qual seu ângulo chega mais perto de um múltiplo de $2\pi$ e informe o ângulo residual. Para $d = 32$, compare $\|\mathbf{p}_i - \mathbf{p}_{i+\delta}\|$ nesse deslocamento com seu valor em $\delta = 1$, indique quais pares mantêm separadas as duas posições da quase repetição e relacione a resposta à contagem binária da :numref:`subsec_pos-sinusoidal`.
   :exlabel:`ex_positional-information-distinct-positions-distinct-codes`

<!--en:0de0f84e-->
1. **Códigos aditivos na pontuação.** Com a codificação aditiva da :numref:`subsec_pos-sinusoidal`, uma cabeça da primeira camada pontua as entradas nas posições $i$ e $j$ pelos quatro termos da :eqref:`eq_pos-four-terms`, com $\mathbf{A} = \mathbf{W}_q \mathbf{W}_k^\top / \sqrt{d_h}$.
    1. Seja $\mathbf{J}$ a rotação do plano por $\pi/2$. Usando a :eqref:`eq_sinusoidal-rotation`, mostre que o termo posição–posição $\mathbf{p}_i^\top \mathbf{A}\, \mathbf{p}_j$ depende apenas de $j - i$ quando $\mathbf{A}$ é bloco-diagonal com blocos $2 \times 2$ da forma $a_m \mathbf{I} + b_m \mathbf{J}$, um por par de frequências. O Exercício :exref:`ex_positional-information-distinct-positions-distinct-codes` trata o caso $\mathbf{A} = \mathbf{I}$. Em seguida, mostre que um único elemento não nulo de $\mathbf{A}$ que acople dois pares distintos de frequências destrói essa propriedade.
    1. Determine quando o termo conteúdo–posição $\mathbf{x}_i^\top \mathbf{A}\, \mathbf{p}_j$ permanece inalterado para todo deslocamento de $j$. Use a resposta para explicar a variação na pontuação da codificação aditiva no teste de deslocamento da :numref:`subsec_pos-rope`, bem como por que o RoPE não possui termo conteúdo–posição.
   :exlabel:`ex_positional-information-additive-codes`

<!--en:b50c4679-->
1. [code] **Onde a extrapolação falha.** As perplexidades da :numref:`subsec_pos-experiment` no contexto 512 tiram a média da perda sobre todas as posições de cada sequência.
    1. Verifique numericamente que, em cada um dos cinco modelos, os logits nas posições de 0 a 127 de uma sequência de comprimento 512 coincidem, a menos do arredondamento de ponto flutuante, com aqueles calculados apenas a partir de seus primeiros 128 tokens. Quais duas propriedades de `TinyCharLM` garantem isso para qualquer esquema?
    1. Calcule a perda de validação em cada posição das sequências de comprimento 512 para os cinco modelos, tire sua média em janelas de 16 posições e trace o gráfico em função da posição. Para cada esquema, onde a curva deixa o patamar mantido abaixo da posição 128, e a perda salta na posição 128 ou cresce gradualmente?
    1. Restrinja cada consulta de `models['rope']` às 128 chaves mais recentes, incluindo a própria posição, adicionando uma restrição de banda à máscara causal em uma subclasse que sobrescreva `attend`, copie os pesos treinados para ela e repita a medição. Compare a curva janelada além da posição 128 com a curva sem janela abaixo dela. Deslocamentos além de 127 explicam a degradação do RoPE no contexto 512?
   :exlabel:`ex_positional-information-where-extrapolation-fails`

<!--en:dcdade14-->
1. **Vieses que preservam a simetria.** ● Suponha que uma matriz fixa $\mathbf{B} \in \mathbb{R}^{n \times n}$ seja somada à matriz de pontuações $\mathbf{S}$ da demonstração antes do softmax, de modo que a camada de autoatenção (:numref:`sec_multihead-attention`) calcule $\mathrm{softmax}(\mathbf{S} + \mathbf{B})\, \mathbf{X}\mathbf{W}_v$.
    1. Mostre que a proposição continua válida para toda matriz de permutação $\boldsymbol{\Pi}$ que satisfaça $\boldsymbol{\Pi}^\top \mathbf{B}
       \boldsymbol{\Pi} = \mathbf{B}$.
    1. Encontre todas as matrizes $\mathbf{B}$ que satisfazem essa condição para toda permutação e descreva como cada uma delas altera os pesos de atenção.
    1. Sem a máscara causal, o viés ALiBi da :eqref:`eq_alibi-def` estende-se simetricamente para $B_{ij} = -m_h\,|i - j|$. Determine as permutações que preservam essa matriz e indique o que o resultado implica para uma camada sem máscara que receba esse viés e nenhum outro sinal posicional. Explique por que o ALiBi causal da :eqref:`eq_alibi-def` não compartilha essa simetria.

<!--en:2d2411b9-->
1. **Preferência por deslocamento no RoPE.** ● Divida uma consulta $\mathbf{q}$ e uma chave $\mathbf{k}$ nos $d_h/2$ pares bidimensionais $\mathbf{q}^{(m)},
   \mathbf{k}^{(m)} \in \mathbb{R}^2$ sobre os quais atua a :eqref:`eq_rope-def`, e seja $\delta = j - i$ o deslocamento da posição da chave $j$ em relação à posição da consulta $i$.
    1. Mostre que a pontuação do RoPE na :eqref:`eq_rope-goal` é igual a
       $$\sum_{m=0}^{d_h/2-1} \|\mathbf{q}^{(m)}\|\, \|\mathbf{k}^{(m)}\| \cos(\delta\,\omega_m - \psi_m),$$
       em que $\psi_m$ é o ângulo de $\mathbf{k}^{(m)}$ até $\mathbf{q}^{(m)}$ (o $\varphi$ da :numref:`fig_rope-rotation` com sinal oposto).
    1. Escolha os ângulos $\psi_m$ para que cada par atinja sua contribuição máxima no deslocamento $\delta = -1$, o token anterior. Com todos os produtos $\|\mathbf{q}^{(m)}\|\, \|\mathbf{k}^{(m)}\|$ iguais a $c$, mostre que a pontuação, vista como função de $\delta$, é $c$ vezes uma cópia deslocada do produto escalar $\mathbf{p}_i^\top
       \mathbf{p}_{i+\delta}$ do Exercício :exref:`ex_positional-information-distinct-positions-distinct-codes` para uma tabela senoidal de largura $d_h$.
    1. Tome $d_h = 32$ e a consulta na posição 127, que atende aos deslocamentos $\delta = -127, \ldots, 0$. Faça os logits de atenção iguais a essas pontuações, com o fator $1/\sqrt{d_h}$ absorvido em $c$. Encontre o valor de $c$ no qual o deslocamento $-1$ recebe metade do peso do softmax e identifique os deslocamentos que mais competem com ele. Quais pares definem a diferença entre a pontuação em $-1$ e as pontuações em seus vizinhos?
   :exlabel:`ex_positional-information-offset-preference-rope`

<!--en:317a171f-->
1. [extended] **Interpolação de posições.** ● A última célula da :numref:`subsec_pos-context-extension` reescala os ângulos dos modelos RoPE treinados sem nenhum treinamento adicional. Este problema explica esse resultado, acrescenta a mudança de base do escalonamento ciente de NTK e completa a receita com um ajuste fino.
    1. Mostre que um par que completa uma volta inteira dentro dos deslocamentos de treinamento de 0 a 127 já encontrou, a menos de $\omega_m/2$ módulo $2\pi$, todo ângulo produzido por um deslocamento mais longo. Calcule a diferença do Exercício :exref:`ex_positional-information-offset-preference-rope` entre a pontuação no deslocamento $-1$ e as pontuações em seus vizinhos para $d_h = 32$, antes do reescalonamento, após o reescalonamento uniforme por $128/512$ e após o reescalonamento apenas dos pares cujo período excede 128 posições. Relacione o resultado às perplexidades no contexto 128 observadas na célula.
    1. Mostre que a base $b' = b\, s^{d_h/(d_h-2)}$ mantém $\omega_0$ inalterado e divide $\omega_{d_h/2-1}$ por $s$. Defina `rope_base` de `models['rope']` com essa base para $s = 4$, avalie em 128, 256 e 512 sem treinar e compare com os dois reescalonamentos da célula.
    1. Faça um ajuste fino por algumas centenas de passos no contexto 512, sobre `d2l.WikiText103(batch_size=16, num_steps=512)`, com cada um dos dois reescalonamentos da célula, partindo cada vez de uma cópia do modelo treinado `models['rope']`. Reavalie em 128, 256 e 512, e compare com o modelo sem reescalonamento e com o modelo ALiBi do experimento na :numref:`subsec_pos-experiment` nos mesmos comprimentos.
   :exlabel:`ex_positional-information-position-interpolation`

<!--en:b1c6e1ed-->
[Discussões](https://d2l.discourse.group/t/36771)

<!--en:5b235496-->
Informação Posicional: Senoidal, Aprendida, RoPE e ALiBi<br>**equivariância a permutações · embeddings absolutos · embeddings rotacionais (RoPE) · ALiBi e NoPE · extrapolação de comprimento**

<!--en:7169724b-->
::: {.slide title="Por Que a Autoatenção Isolada É Cega à Ordem das Palavras"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:04bc160b-->
- **Cegueira à ordem:** as frases *“dog bites man”* e *“man bites dog”* contêm as mesmas três palavras; passadas pela autoatenção sem máscara, produzem exatamente os mesmos vetores de saída em posições permutadas.

<!--en:7ffa190c-->
- **O desafio da extrapolação de comprimento:** modelos como o GPT-2 small aprendem uma tabela fixa de busca de $1{,}024$ vetores de posição — o token $1{,}025$ não possui representação treinada.

<!--en:75d51c34-->
- **Nosso objetivo:** injetar informação posicional que preserve distâncias relativas e generalize além do comprimento de contexto do treinamento.

<!--en:5339050d-->
::: {.slide title="Teorema: A Autoatenção sem Máscara É Equivariante"}

<!--en:2eb43f08-->
[Simetria de Permutação]{.kicker}

<!--en:8d858e88-->
- **Equivariância a permutações:** para qualquer matriz de permutação $n \times n$, $\boldsymbol{\Pi}$ ($\boldsymbol{\Pi}^\top \boldsymbol{\Pi} = \mathbf{I}$):
  $$f(\boldsymbol{\Pi}\mathbf{X}) = \boldsymbol{\Pi} f(\mathbf{X})$$

<!--en:4d6468e6-->
- **Mecanismo em quatro etapas:** projeções por linha comutam com $\boldsymbol{\Pi}$, as pontuações transformam-se como $\boldsymbol{\Pi}\mathbf{S}\boldsymbol{\Pi}^\top$, o softmax por linha preserva $\boldsymbol{\Pi}\mathbf{A}\boldsymbol{\Pi}^\top$ e multiplicar por $\boldsymbol{\Pi}\mathbf{V}$ cancela $\boldsymbol{\Pi}^\top\boldsymbol{\Pi} = \mathbf{I}$.

<!--en:06011a8a-->
- **Invariância em profundidade:** empilhar qualquer número de camadas sem máscara de atenção e MLP preserva a equivariância a permutações.

<!--en:916900c4-->
::: {.slide title="Verificando em Código a Equivariância a Permutações"}

<!--en:7484a6ca-->
[Verificação Empírica]{.kicker}

<!--en:5b455e43-->
Passar $8$ vetores aleatórios de tokens por uma camada `MultiHeadAttention` de $4$ cabeças antes e depois de uma permutação aleatória produz saídas idênticas a menos do arredondamento de `float32`:

<!--en:0a33d6a6-->
Observe que uma **máscara causal** quebra a simetria de permutação mesmo sem vetores de posição (**NoPE**), pois a consulta $i$ tira a média sobre $i + 1$ predecessores.

<!--en:be01a357-->
::: {.slide title="Embeddings Posicionais Absolutos: Tabelas Aprendidas"}

<!--en:542058a6-->
[Codificações Absolutas]{.kicker}

<!--en:5b60b768-->
- **Quebrando a simetria na entrada:** somar um vetor de posição $\mathbf{p}_i \in \mathbb{R}^d$ (linha $i$ de $\mathbf{P}$) a cada token $\mathbf{x}_i$ quebra a equivariância:
  $$\boldsymbol{\Pi}\mathbf{X} + \mathbf{P} \neq \boldsymbol{\Pi}(\mathbf{X} + \mathbf{P})$$

<!--en:832853f3-->
- **Tabelas aprendidas de posições (BERT, GPT-2):** tratam $\mathbf{P} \in \mathbb{R}^{L_{\max} \times d}$ como uma matriz livre de parâmetros.

<!--en:d32a8900-->
- **Falha de extrapolação por gradiente zero:** quando treinado no comprimento $L = 128$, as linhas $128, \ldots, L_{\max}-1$ recebem gradiente zero e permanecem como ruído aleatório.

<!--en:7107bb2b-->
::: {.slide title="Codificações Posicionais Senoidais ao Longo das Frequências"}

<!--en:385c3c56-->
[Códigos Absolutos Determinísticos]{.kicker}

<!--en:07d2de36-->
- Vaswani et al. (2017) preenchem a linha $i$ de $\mathbf{P} \in \mathbb{R}^{n \times d}$ com senos e cossenos em $d/2$ frequências geometricamente espaçadas $\omega_m = 10000^{-2m/d}$:
  $$p_{i, 2m} = \sin(i\,\omega_m)$$
  $$p_{i, 2m+1} = \cos(i\,\omega_m)$$

<!--en:a76addc7-->
- **Comprimentos de onda geométricos:** os períodos $2\pi / \omega_m$ progridem de $2\pi \approx 6.28$ tokens ($m = 0$) em direção a $2\pi \times 10^4$ tokens (cerca de $35{,}000$ em $m = d/2 - 1$ para $d = 32$).

<!--en:a9bd3a1d-->
::: {.slide title="Senoides como um Contador Binário Contínuo"}

<!--en:50843f62-->
[Geometria Multiescala]{.kicker}

<!--en:5d4fefb7-->
- **Contador binário contínuo:** em binário, o bit menos significativo alterna a cada passo, o seguinte a cada $2$ passos, o próximo a cada $4$. Os pares de colunas senoidais fazem o mesmo suavemente sobre o círculo unitário.

<!--en:ca38b7ce-->
- **Produto interno dependente apenas do deslocamento:** o produto escalar entre duas linhas senoidais depende unicamente de seu deslocamento relativo $\delta$:
  $$\mathbf{p}_i^\top \mathbf{p}_{i+\delta} = \sum_{m=0}^{d/2-1} \cos(\delta\,\omega_m)$$

<!--en:5769ecc9-->
::: {.slide title="Deslocamentos de Posição como Rotações Planas 2×2"}

<!--en:1c761583-->
[Identidade Trigonométrica de Deslocamento]{.kicker}

<!--en:0920a24c-->
- **Operador linear de deslocamento:** pelas identidades de adição de arcos, deslocar $i \mapsto i + \delta$ aplica uma rotação $2 \times 2$ que depende *apenas* de $\delta$:
  $$\begin{bmatrix} \cos(\delta \omega_m) & \sin(\delta \omega_m) \\ -\sin(\delta \omega_m) & \cos(\delta \omega_m) \end{bmatrix} \begin{bmatrix} \sin(i \omega_m) \\ \cos(i \omega_m) \end{bmatrix} = \begin{bmatrix} p_{i+\delta, 2m} \\ p_{i+\delta, 2m+1} \end{bmatrix}$$

<!--en:0a82d622-->
- **Deslocamentos relativos vivem dentro de $\mathbf{P}$:** para cada par de frequências $m$, o código em $i + \delta$ é uma rotação linear fixa do código em $i$.

<!--en:b6e30302-->
::: {.slide title="Por Que Somar Vetores de Posição Polui a Pontuação"}

<!--en:80cb6803-->
[A Expansão em Quatro Termos]{.kicker}

<!--en:e5f0f791-->
- **Expandir $(\mathbf{x}_i + \mathbf{p}_i)^\top \mathbf{A}\,(\mathbf{x}_j + \mathbf{p}_j)$** com $\mathbf{A} = \mathbf{W}_q \mathbf{W}_k^\top / \sqrt{d_h}$ produz quatro termos bilineares.

<!--en:4883efba-->
- **Acoplamento absoluto nos termos cruzados:** os termos cruzados $\mathbf{x}_i^\top \mathbf{A}\,\mathbf{p}_j$ e $\mathbf{p}_i^\top \mathbf{A}\,\mathbf{x}_j$ acoplam diretamente o conteúdo dos tokens aos vetores de posição *absoluta*, variando sempre que $i$ e $j$ se deslocam juntos.

<!--en:5edffb21-->
- **Mistura entre frequências:** até $\mathbf{p}_i^\top \mathbf{A}\,\mathbf{p}_j$ perde invariância a deslocamentos quando $\mathbf{A}$ mistura pares distintos de frequências.

<!--en:3d021a65-->
::: {.slide title="Deduzindo o RoPE a Partir da Invariância ao Deslocamento Relativo"}

<!--en:973e861d-->
[Embeddings Posicionais Rotacionais (RoPE)]{.kicker}

<!--en:07b02b83-->
Em vez de somar $\mathbf{p}_i$ a $\mathbf{x}_i$, os **Embeddings Posicionais Rotacionais** (Su et al., 2021) transformam consultas e chaves de forma *multiplicativa* por matrizes $\mathbf{R}_i$, de modo que todo produto interno dependa exclusivamente de $j - i$:

<!--en:766f7427-->
- **1. Identidade em zero ($i = j = 0$):** $\mathbf{R}_0^\top \mathbf{R}_0 = \mathbf{R}_0$; exigir posto completo força $\mathbf{R}_0 = \mathbf{I}$.

<!--en:73702c1b-->
- **2. Ortogonalidade ($i = j$):** $\mathbf{R}_i^\top \mathbf{R}_i = \mathbf{R}_0 = \mathbf{I}$, de modo que toda $\mathbf{R}_i$ é ortogonal e preserva as normas de consultas e chaves.

<!--en:220abbf2-->
- **3. Homomorfismo de grupo:** $\mathbf{R}_{-i} = \mathbf{R}_i^\top$ e $\mathbf{R}_{i+j} = \mathbf{R}_i \mathbf{R}_j$, o que força $\mathbf{R}_i = \mathbf{R}_1^i$ (potências de um único gerador ortogonal $\mathbf{R}_1$, que se decompõe em rotações planas $2 \times 2$).

<!--en:adbef69c-->
::: {.slide title="RoPE: Rotações Planas 2×2 Bloco-Diagonais"}

<!--en:1f4fdb09-->
[Geometria do RoPE]{.kicker}

<!--en:03977158-->
- Particione $\mathbf{q}, \mathbf{k} \in \mathbb{R}^{d_h}$ em $d_h/2$ pares de coordenadas $(2m, 2m+1)$ e rotacione o par $m$ na posição $i$ pelo ângulo $i\,\omega_m$ com $\omega_m = 10000^{-2m/d_h}$:
  $$R(i\omega_m) = \begin{bmatrix} \cos(i\omega_m) & -\sin(i\omega_m) \\ \sin(i\omega_m) & \cos(i\omega_m) \end{bmatrix}$$

<!--en:cdc192dd-->
- **Invariância a deslocamentos:** deslocar ambas as posições por $+3$ rotaciona $\mathbf{q}$ e $\mathbf{k}$ exatamente pelo mesmo ângulo $3\omega_m$, deixando inalterado o ângulo entre eles (e seu produto escalar).

<!--en:efdf3e51-->
- **Valores permanecem sem rotação:** apenas consultas e chaves são rotacionadas, mantendo os vetores de valor invariantes a deslocamentos.

<!--en:7456c787-->
![O RoPE rotaciona cada par 2D de características por um ângulo proporcional à posição, preservando ângulos relativos sob deslocamentos.](../img/mdl-attention-rope-rotation.svg){.nostretch width=100%}

<!--en:fce52cc3-->
::: {.slide title="Implementando o RoPE e Testando a Invariância a Deslocamentos"}

<!--en:8e3495db-->
[Código e Verificação]{.kicker}

<!--en:a2f437e0-->
- `rope` separa coordenadas pares (`0::2`) e ímpares (`1::2`), aplica a rotação $2 \times 2$ usando ângulos em `float32` convertidos para `x.dtype` e volta a intercalar os pares.

<!--en:60825335-->
- Deslocar todas as $32$ posições por $1$, $17$ ou $480$ altera as pontuações do RoPE apenas pelo arredondamento de `float32` ($\sim 10^{-6}$ a $10^{-5}$), ao passo que as pontuações senoidais aditivas mudam em $2.7$.

<!--en:12c12710-->
::: {.slide title="Penalidades de Distância (ALiBi) e Apenas Máscara (NoPE)"}

<!--en:a58c6a2f-->
[Esquemas Alternativos]{.kicker}

<!--en:97ca71f3-->
- **ALiBi (Press et al., 2022):** subtrai uma penalidade linear de distância das pontuações causais pré-softmax na cabeça $h$:
  $$\mathrm{score}_{ij}^{(h)} = \frac{\mathbf{q}_i^\top \mathbf{k}_j}{\sqrt{d_h}} - m_h\,(i - j), \quad m_h = 2^{-8h/H}$$

<!--en:f7b00ff2-->
- **Inclinações com múltiplos horizontes:** cabeças íngremes ($m_1 = 1/4$) focam localmente, enquanto cabeças suaves ($m_4 = 1/256$) integram de forma ampla.

<!--en:6642e74d-->
- **NoPE (Kazemnejad et al., 2023):** apoia-se puramente na máscara causal (expondo $i + 1$ chaves na posição $i$) para quebrar a simetria.

<!--en:d2cd6ea1-->
::: {.slide title="Cinco Esquemas Posicionais no TinyCharLM"}

<!--en:d1dbc8f7-->
[Arquitetura Experimental]{.kicker}

<!--en:02e9aeb1-->
- **Modelo de referência (`TinyCharLM`):** modelo de linguagem em bytes de dois blocos apenas com atenção ($d = 128, H = 4, d_h = 32$, cabeça de saída compartilhada), treinado no WikiText-103 em $n = 128$.

<!--en:206e2518-->
- **Esquemas na entrada (`learned`, `sinusoidal`):** somam vetores de posição uma única vez dentro de `embed(X)`.

<!--en:4bb9935a-->
- **Esquemas na camada de atenção (`rope`, `alibi`, `none`):** deixam os embeddings intocados e atuam dentro da chamada `attend` de cada bloco.

<!--en:f19504de-->
::: {.slide title="Implementando embed, alibi e attend"}

<!--en:0b473ed6-->
[Implementação do TinyCharLM]{.kicker}

<!--en:285cd9c6-->
O RoPE rotaciona `q` e `k` em cada bloco; o ALiBi soma o viés `-m_h * (i - j)` às pontuações:

<!--en:aebe575f-->
::: {.slide title="Treinar Curto (128), Testar Longo (128, 256, 512)"}

<!--en:4934aaaa-->
[Benchmark de Extrapolação]{.kicker}

<!--en:4e1116ab-->
Após treinar $3$ sementes de cada esquema por $3{,}000$ passos do AdamW no contexto $n = 128$, avaliamos a perplexidade de validação em bytes nos mesmos bytes do WikiText-103 reagrupados em janelas de $n \in \{128, 256, 512\}$:

<!--en:d504b150-->
::: {.slide title="Analisando a Perplexidade Dentro e Fora da Faixa"}

<!--en:de1bc839-->
[Por Que a Extrapolação Falha]{.kicker}

<!--en:f8f859e3-->
Como o mascaramento causal garante que as posições $0 \ldots 127$ calculem logits idênticos independentemente do comprimento total da janela, todo aumento de perplexidade em $n \in \{256, 512\}$ provém das posições $\ge 128$:

<!--en:0f2a51f8-->
- **O RoPE vence na faixa ($7.3$ em $n = 128$), mas degrada em $512$ ($\approx 27$):** rotações puras por deslocamento oferecem o viés indutivo mais forte dentro da janela treinada, mas em deslocamentos $> 127$ os pares de baixa frequência giram para setores angulares nunca vistos no treinamento.

<!--en:041727e7-->
- **Aprendido ($9.6 \to 20$–$25$) e senoidal ($\approx 9.7 \to \approx 15.5$):** embeddings aprendidos encontram linhas aleatórias não treinadas $128 \ldots 511$; colunas lentas senoidais assumem combinações inéditas que conflitam com os termos cruzados conteúdo–posição.

<!--en:b7f585cf-->
- **O NoPE estaciona no baseline de bigrama de bytes ($11.6$):** sem código explícito de posição, um modelo de dois blocos apenas com atenção prevê quase inteiramente a partir do byte atual no fluxo residual.

<!--en:7b6c3b50-->
::: {.slide title="Armadilha: Perplexidade Plana Significa Uso de Longo Alcance?"}

<!--en:866a7db4-->
[Sondando o ALiBi Além da Janela]{.kicker}

<!--en:6ba9a296-->
A perplexidade do ALiBi permanece completamente plana em $\approx 9.9$ de $n = 128$ a $n = 512$. O ALiBi realmente extrai informação útil de bytes $\ge 128$ posições atrás, ou simplesmente os ignora?

<!--en:2fe4c0bc-->
**Nota diagnóstica:** mascarar rigidamente todas as chaves a distância $\ge 128$ (`WindowedALiBi`) mantém inalterada a perplexidade do ALiBi em $512$ ($9.9$). Cabeças íngremes ($1, 2$) atribuem peso $0.000$ além da posição $128$, enquanto cabeças suaves ($3, 4$) calculam uma média ampla por recência. Uma curva plana de extrapolação mostra que um esquema *evita quebrar* diante de chaves distantes, e não que *recupera informação* delas.

<!--en:b42514ca-->
::: {.slide title="Por Que o RoPE Quebra: Pares de Frequência Rápidos vs. Lentos"}

<!--en:ef8b95ed-->
[Decomposição em Frequências]{.kicker}

<!--en:92dc3930-->
- **6 pares rápidos ($m = 0 \ldots 5$, períodos $\le 112 < 128$):** completam voltas inteiras de $2\pi$ dentro da janela de treinamento de $128$ bytes; todo ângulo no deslocamento $400$ já foi visto módulo $2\pi$.

<!--en:e41f760c-->
- **10 pares lentos ($m = 6 \ldots 15$, períodos de $199$ a $35{,}000 > 128$):** giram para regiões angulares inéditas em $n = 512$, corrompendo os produtos escalares QK.

<!--en:cdda6d8a-->
- **Escalonamento seletivo dos pares lentos:** mantenha os pares rápidos em escala $1.0$ (preservando fases locais entre bytes) e escale apenas os pares lentos por $128/512 = 0.25$.

<!--en:821a05f7-->
::: {.slide title="Extensão Zero-Shot de Contexto Escalonando Pares Lentos"}

<!--en:880d147a-->
[Interpolação Seletiva]{.kicker}

<!--en:4e52af0e-->
Deixar intocados os $6$ pares rápidos (`scale = 1.0`) e multiplicar *apenas* os $10$ pares lentos por $128/512 = 0.25$ recupera a perplexidade no comprimento $512$ de $\approx 27$ para $\approx 9$ **sem atualizar um único peso do modelo**:

<!--en:d280c1fc-->
Escalar uniformemente todos os pares (`all pairs`) sem ajuste fino arruína a resolução local entre bytes em qualquer comprimento de contexto (perplexidade $\sim 40\text{--}41$, pior que um bigrama), enquanto o escalonamento seletivo dos pares lentos preserva as fases locais e comprime apenas os ângulos lentos fora da distribuição.

<!--en:62ac33bb-->
::: {.slide title="Receitas de Produção: YaRN e Escalonamento Ciente de NTK"}

<!--en:5ab26556-->
[Engenharia de LLMs de Contexto Longo]{.kicker}

<!--en:6fc3f2cc-->
Modelos modernos de linguagem de pesos abertos estendem contextos RoPE de $4\text{K}$/$8\text{K}$ para $128\text{K}+$ usando duas técnicas estreitamente relacionadas de escalonamento de frequências:

<!--en:5704506c-->
- **Escalonamento de base ciente de NTK:** substitui a base do RoPE $b = 10000$ por $b' = b \cdot s^{d_h / (d_h - 2)}$ para um fator de extensão de contexto $s = L_{\textrm{new}} / L_{\textrm{train}}$.
  - O par $m = 0$ mantém frequência $\omega_0 = (b')^0 = 1$ radiano/token (resolução local preservada).
  - O par mais lento $m = (d_h - 2)/2$ tem sua frequência dividida por $(b'/b)^{(d_h-2)/d_h} = s$, encaixando o contexto $s$ vezes mais longo dentro do arco angular treinado.

<!--en:6d49bda8-->
- **YaRN (Yet another RoPE extensioN, Peng et al., 2024):** mantém inalteradas as frequências rápidas ($\text{scale} = 1$), interpola linearmente as frequências lentas ($\text{scale} = 1/s$), combina frequências intermediárias com uma rampa suave e aplica uma escala de temperatura no softmax, seguida de um breve ajuste fino.

<!--en:2c379d9a-->
::: {.slide title="Teste de Conceitos: Simetria, RoPE e Extrapolação"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:fbc3c5d2-->
Teste seu domínio sobre codificações posicionais e extensão de contexto:

<!--en:b47fd322-->
1. **Ângulo relativo no RoPE:** o par $m = 0$ gira por $\omega_0 = 1\text{ rad/token}$. Se uma consulta e uma chave compartilham vetores idênticos sem rotação no par $0$, qual ângulo separa seus vetores do par $0$ quando a consulta está em $i = 3$ e a chave está em $j = 5$? E se $i = 1{,}003$ e $j = 1{,}005$?

<!--en:0dc7c8f7-->
2. **Termos cruzados aditivos:** em $(\mathbf{x}_i + \mathbf{p}_i)^\top \mathbf{A}\,(\mathbf{x}_j + \mathbf{p}_j)$, quais termos mudam quando deslocamos ambos os tokens em $+17$ posições ($i \mapsto i+17$, $j \mapsto j+17$)?

<!--en:463de279-->
3. **Cálculo da base ciente de NTK:** para estender uma cabeça de largura $d_h = 64$ de $4\text{K}$ para $16\text{K}$ tokens ($s = 4$) via escalonamento ciente de NTK a partir da base $b = 10{,}000$, qual é a nova base $b'$?

<!--en:557b98b6-->
**Respostas:**

<!--en:2f75b359-->
1. **$2\text{ radians}$ em ambos os casos** ($(5 - 3)\omega_0 = (1005 - 1003)\omega_0 = 2$). Apenas o deslocamento relativo $j - i$ afeta o ângulo e o produto escalar.

<!--en:464c366f-->
2. **Os termos cruzados conteúdo–posição** $\mathbf{x}_i^\top\mathbf{A}\mathbf{p}_j$ e $\mathbf{p}_i^\top\mathbf{A}\mathbf{x}_j$ (além de $\mathbf{p}_i^\top\mathbf{A}\mathbf{p}_j$, a menos que $\mathbf{A}$ seja bloco-diagonal com rotações escalonadas $2 \times 2$).

<!--en:88789151-->
3. **$b' = 10{,}000 \times 4^{64/62} \approx 41{,}826$**, o que mantém $\omega_0 = 1$ inalterado enquanto divide a frequência mais lenta $\omega_{31}$ por $4$.

<!--en:963d3627-->
::: {.slide title="Resumo: Informação Posicional na Atenção"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:037bce8a-->
| Esquema | Regra de injeção | Invariante ao deslocamento relativo? | PPL na faixa ($128$) | PPL extrap. ($512$) | Ponto forte e limitação principal |

<!--en:771888a7-->
| **NoPE** | Apenas máscara causal $j \le i$ | N/A | $\approx 11.7$ | $\approx 11.8$ | Custo zero, mas baixa resolução posicional em modelos rasos |

<!--en:037bbfdf-->
| **Aprendido** | $\mathbf{x}_i + \mathbf{p}_i$ (tabela treinável) | Não | $9.6$ | $20$–$25$ | Simples e flexível na faixa; linhas $\ge L_{\textrm{train}}$ recebem gradiente zero |

<!--en:aa6ceb2c-->
| **Senoidal** | $\mathbf{x}_i + \mathbf{p}_i/\sqrt{d}$ (senos fixos) | Não (termos cruzados) | $\approx 9.7$ | $\approx 15.5$ | Contador sem parâmetros; termos cruzados aditivos quebram sob deslocamentos |

<!--en:c5d3ea58-->
| **ALiBi** | $s_{ij} - m_h(i - j)$ | Sim | $\approx 10$ | **$9.9$** | Extrapolação plana por viés de recência; atenua chaves distantes |

<!--en:e797bed4-->
| **RoPE** | $(\mathbf{R}_i\mathbf{q}_i)^\top(\mathbf{R}_j\mathbf{k}_j) = \mathbf{q}_i^\top\mathbf{R}_{j-i}\mathbf{k}_j$ | **Sim (exato)** | **$7.3$** | $\approx 27 \to \mathbf{\approx 9}^*$ | Melhor qualidade na faixa; $*$escalonamento de pares lentos / YaRN recupera contextos longos |
