<!--en:eff35701-->
# Pontuação de Atenção e Mascaramento

<!--en:79bcc1ee-->
Na :numref:`sec_attention-pooling`, os pesos de atenção eram determinados por um kernel gaussiano fixo sobre a distância euclidiana no espaço de entrada. Em um modelo de sequências, porém, a similaridade precisa ser aprendida: um verbo que procura seu sujeito precisa da palavra que desempenha esse papel sintático, e não do embedding bruto mais próximo. Transformar a busca suave em uma camada treinável de rede levanta duas questões: qual função de pontuação $a(\mathbf{q}, \mathbf{k})$ a camada deve calcular, e quais pares consulta–chave devem ser excluídos da busca?

<!--en:765f696d-->
Como uma cabeça que lê $n = 1{,}024$ tokens avalia $n^2 = 1{,}048{,}576$ pares consulta–chave por sequência, a pontuação deve ser barata e mapear de forma limpa para o hardware de multiplicação de matrizes. Além disso, pares inválidos — como tokens de preenchimento em um minilote de comprimento variável ou tokens futuros em um modelo de linguagem autorregressivo — devem ser zerados antes da normalização.

<!--en:360b0c97-->
Esta seção deduz a *atenção de produto escalar escalonado* ($\mathbf{q}^\top\mathbf{k}/\sqrt{d}$), explica como o fator $1/\sqrt{d}$ evita a saturação do softmax na inicialização, implementa o mascaramento booleano e a composição de máscaras, e demonstra como a atenção aprendida recupera alinhamentos entre sequências apenas a partir da supervisão na saída.

<!--en:cc1a6ca7-->
## Atenção de Produto Escalar

<!--en:e084fc70-->
Expandir o negativo da distância quadrática do kernel gaussiano de largura de banda unitária da :numref:`sec_attention-pooling` revela um produto interno somado a duas normas ao quadrado:

<!--en:2d46eee9-->
Como $-\tfrac{1}{2}\|\mathbf{q}\|^2$ é constante em todas as chaves $i$, a normalização do softmax cancela esse termo. Se todas as chaves tiverem a mesma norma, $-\tfrac{1}{2}\|\mathbf{k}_i\|^2$ também se cancela. Descartar ambos os termos de norma mesmo quando as normas das chaves variam produz a *pontuação de produto escalar* $\mathbf{q}^\top
\mathbf{k}_i$. Diferentemente do kernel gaussiano, que penaliza $\|\mathbf{k}_i\|$ grande, o produto escalar permite que a norma de uma chave atue como uma distribuição a priori multiplicativa: uma chave mais longa atrai peso maior de toda consulta alinhada a ela (Exercício :exref:`ex_queries-keys-values-average-two-values`c).

<!--en:eedb06e3-->
Os primeiros modelos neurais de tradução automática usavam, em vez disso, um MLP de uma única camada oculta conhecido como *atenção aditiva* :cite:`Bahdanau.Cho.Bengio.2014`:

<!--en:8f9827da-->
com matrizes aprendidas $\mathbf{W}_q \in \mathbb{R}^{r \times d_q}$, $\mathbf{W}_k \in \mathbb{R}^{r \times d_k}$ e vetor de pesos $\mathbf{w}_v \in \mathbb{R}^{r}$. Embora a pontuação aditiva e a de produto escalar tenham contagens assintóticas de operações semelhantes ($O(nmr)$ contra $O(nmd)$ para $n$ consultas e $m$ chaves), a atenção aditiva precisa materializar um tensor $n \times m
\times r$ de ativações ocultas e aplicar $\tanh$ elemento a elemento. A atenção de produto escalar calcula todas as $n \times m$ pontuações em uma única multiplicação matricial $\mathbf{Q}\mathbf{K}^\top$. Uma pontuação bilinear é menos geral que um MLP, mas essa perda não tem consequência prática quando as próprias consultas e chaves são produzidas por projeções aprendidas $(\mathbf{W}_q \mathbf{q})^\top (\mathbf{W}_k \mathbf{k})$ (veja também o Exercício :exref:`ex_attention-scoring-additive-near-zero`).

<!--en:71931340-->
Resta um fator de escala crucial. Suponha que as coordenadas de $\mathbf{q},
\mathbf{k} \in \mathbb{R}^d$ sejam variáveis aleatórias independentes com média $0$ e variância $1$. Então cada parcela $q_j k_j$ tem média $0$ e variância $1$, de modo que a soma $\mathbf{q}^\top \mathbf{k}$ tem média $0$ e variância $d$ (desvio padrão $8$ em $d = 64$). Para impedir que produtos escalares grandes empurrem o softmax para regiões de desaparecimento de gradientes quando $d$ é grande, :citet:`Vaswani.Shazeer.Parmar.ea.2017` dividem por $\sqrt{d}$ para restaurar a variância unitária, obtendo a pontuação de *produto escalar escalonado*:

<!--en:f42d7a71-->
Aqui $1/\sqrt{d}$ desempenha o papel da temperatura inversa $1/\sigma^2$ na :numref:`sec_attention-pooling`, calibrada automaticamente para a largura vetorial $d$. A normalização via softmax fornece então os pesos de atenção

<!--en:1adb1c4c-->
e a saída $\sum_{i=1}^m \alpha(\mathbf{q}, \mathbf{k}_i)\, \mathbf{v}_i$.

<!--en:7bf4dd3f-->
### Um Exemplo Resolvido

<!--en:5b1b13f5-->
Seja $d = 4$ (logo $1/\sqrt{d} = 1/2$) com duas consultas e três pares chave–valor:

<!--en:f0c0bafc-->
1. *Pontuações:* $\mathbf{q}_1$ tem produtos escalares brutos $(4, 0, 0)$ com as três chaves; $\mathbf{q}_2$ tem $(0, 2, 2)$.

<!--en:505fc8f6-->
2. *Escalonamento:* dividir por $\sqrt{4} = 2$ resulta em $(2, 0, 0)$ e $(0, 1, 1)$.

<!--en:fdae2e2b-->
3. *Softmax:* $\mathbf{q}_1$ atribui os pesos $\big(e^2/(e^2 + 2),\, 1/(e^2 + 2),\, 1/(e^2 + 2)\big) \approx
   (0.787, 0.107, 0.107)$; $\mathbf{q}_2$ atribui $\big(1/(1 + 2e),\, e/(1 + 2e),\, e/(1 + 2e)\big) \approx
   (0.155, 0.422, 0.422)$.

<!--en:3b6ef542-->
4. *Soma ponderada:* $\mathbf{o}_1 = 0.787\,\mathbf{v}_1 + 0.107\,\mathbf{v}_2
   + 0.107\,\mathbf{v}_3 \approx (0.893, 0.213)$ e $\mathbf{o}_2 \approx
   (0.578, 0.845)$.

<!--en:916f53f1-->
Mesmo uma chave ortogonal recebe peso não nulo no softmax ($0.107$), e chaves que empatam nas coordenadas ativas de uma consulta ($\mathbf{k}_2$ e $\mathbf{k}_3$ sob $\mathbf{q}_2$) dividem igualmente o peso restante. Omitir o fator de escala $1/2$ concentraria o peso de $\mathbf{q}_1$ sobre $\mathbf{k}_1$ de $0.787$ para $e^4/(e^4 + 2) \approx 0.96$.

<!--en:7502f5a3-->
### Variância das Pontuações e o Fator $1/\sqrt{d}$

<!--en:31410242-->
Quando uma pontuação supera todas as demais por ampla margem, o vetor de pesos $\boldsymbol{\alpha}$ aproxima-se de um vetor one-hot e o softmax *satura*. A jacobiana de $\boldsymbol{\alpha} = \mathrm{softmax}(\mathbf{a})$,

<!--en:0e391e57-->
converge para a matriz nula à medida que $\boldsymbol{\alpha}$ se torna one-hot (Exercício :exref:`ex_attention-scoring-softmax-jacobian`). Em uma linha saturada, os gradientes retropropagados em relação às pontuações desaparecem, dificultando que chaves não selecionadas ganhem peso durante o treinamento.

<!--en:347a7a9e-->
Podemos medir esse efeito em consultas normais padrão aleatórias ($2{,}048$ consultas, cada uma atendendo sobre $64$ chaves aleatórias) ao longo das dimensões $d \in
\{4, \ldots, 512\}$, comparando pontuações sem escala contra pontuações escaladas por $1/\sqrt{d}$. Pesos uniformes sobre $64$ chaves têm entropia $\log 64 \approx
4.16$ nats, enquanto uma distribuição one-hot tem entropia $0$.

<!--en:8c243bad-->
Varrer a largura da cabeça $d$ de $4$ a $512$ em um eixo logarítmico mostra que a atenção de produto escalar sem escala sofre um rápido colapso de entropia conforme $d$ cresce, ao passo que escalar por $1/\sqrt{d}$ mantém constante a entropia da atenção em todas as larguras:

<!--en:3ca69b1c-->
A tabela abaixo informa a entropia, a média do peso máximo e a média da norma de Frobenius da jacobiana do softmax em cinco larguras.

<!--en:72db801b-->
Com o escalonamento por $1/\sqrt{d}$, a entropia permanece próxima de $\log 64 - \tfrac{1}{2}
\approx 3.66$ nats em todas as larguras (Exercício :exref:`ex_attention-scoring-entropy-of-random-scores`), com peso máximo $\approx 0.11$ e norma da jacobiana $\approx 0.18$. Sem escalonamento, o desvio padrão das pontuações cresce como $\sqrt{d}$: em $d = 512$, a entropia despenca para $\approx 0.2$ nats, a chave principal captura mais de $90\%$ do peso já na inicialização aleatória e a norma da jacobiana cai pela metade. Escalar por $1/\sqrt{d}$ desacopla a nitidez inicial do softmax da largura da cabeça, deixando as projeções aprendidas livres para concentrar os pesos durante o treinamento (quando consultas e chaves se alinham, os produtos escalares crescem como $O(d)$, motivando o escalonamento por $1/d$ na parametrização de atualização máxima, :numref:`sec_scaling`). Muitos modelos recentes sequer deixam a temperatura a cargo das projeções: eles normalizam consultas e chaves para comprimento unitário e aprendem a escala das pontuações como um parâmetro separado, um projeto chamado *QK-norm* que encontraremos na :numref:`sec_transformer-block`.

<!--en:a2344bb8-->
O escalonamento corrige a nitidez em relação à largura $d$, mas não em relação ao número de chaves $m$. Com pontuações de variância unitária, a entropia vale cerca de $\log m -
\tfrac{1}{2}$, de modo que os pesos se espalham por aproximadamente $0.6\,m$ chaves: uma fração fixa do contexto, por mais longo que ele seja. Uma busca dilui-se da mesma maneira. Se a chave correspondente supera cada uma das outras $m - 1$ chaves por uma diferença de pontuação $g$, ela recebe peso $1/(1 + (m-1)e^{-g})$. Uma diferença $g = 9$ produz cerca de $0.9$ entre $1{,}000$ chaves e menos de $0.1$ entre $100{,}000$. Para continuar nítida, a diferença precisa crescer como $\log m$. Um modelo treinado em um comprimento de contexto distribui, portanto, sua atenção de modo mais difuso em um contexto mais longo, razão pela qual alguns modelos aumentam a escala das pontuações com o comprimento do contexto (:numref:`sec_attention-further-reading`).

<!--en:c4d98b0a-->
## Mascaramento

<!--en:919f31c0-->
Duas condições padrão excluem pares consulta–chave específicos da atenção:

<!--en:41702b19-->
1. **Preenchimento:** quando sequências de comprimentos desiguais recebem preenchimento com tokens `<blank>` para formar um minilote, nenhuma consulta deve atender a posições de preenchimento.

<!--en:1ba4e8fa-->
2. **Causalidade:** na modelagem autorregressiva de linguagem, a consulta na posição $t$ só pode atender a chaves em posições $j \le t$.

<!--en:9e038af0-->
Ambas as restrições são representadas por um tensor booleano de *máscara* que vale `True` onde a consulta $i$ tem permissão para atender à chave $j$.

<!--en:f30dd2a1-->
### A Operação de Softmax Mascarado

<!--en:f87fde03-->
Para preservar formas densas de tensores, o *softmax mascarado* substitui pontuações excluídas (`~mask`) por um número negativo grande antes de chamar `softmax`. A escolha do valor de preenchimento exige cuidado entre diferentes formatos de ponto flutuante:

<!--en:441091d6-->
* Uma constante fixa como $-10^6$ causa estouro em float16 (cuja maior magnitude finita é $65{,}504$).

<!--en:dad43285-->
* O valor literal $-\infty$ produz `NaN` sempre que uma linha inteira de consulta é mascarada, pois o softmax numericamente estável subtrai o máximo da linha $-\infty$ e forma $-\infty - (-\infty) = \mathrm{NaN}$.

<!--en:d0d9c4e6-->
* Usar o valor *finito* mais negativo do tipo de dados do tensor (`finfo(dtype).min`) leva as exponenciais excluídas exatamente a zero por subfluxo em float16, bfloat16 e float32 sem produzir `NaN`. Para qualquer linha de consulta em que todas as chaves estejam mascaradas (`~mask.any(-1)`), `masked_softmax` zera explicitamente os pesos resultantes.

<!--en:4991cabf-->
Como `mask` só precisa fazer broadcasting contra `X`, uma máscara de preenchimento compartilhada por todas as consultas de uma sequência pode ser armazenada com forma `(batch, 1, keys)`.

<!--en:774c6325-->
Em um lote de duas sequências de pontuações nulas de comprimento $4$ com comprimentos válidos $2$ e $3$, `masked_softmax` distribui o peso uniformemente sobre o prefixo válido de cada linha:

<!--en:7e834401-->
### Mascaramento Causal

<!--en:a39c5cd9-->
Uma máscara causal permite que a consulta $i$ atenda à chave $j$ somente se $j \le i$, formando uma matriz triangular inferior que exclui $n(n-1)/2$ dos $n^2$ pares ($523{,}776$ pares em $n = 1{,}024$). Quando `num_queries < num_keys` (como durante a geração com cache), `causal_mask` alinha as consultas às posições finais da sequência.

<!--en:d6d880d9-->
### Compondo Máscaras

<!--en:bec7b2ad-->
Quando múltiplas restrições se aplicam simultaneamente, um par só é válido se todas as restrições o permitirem; por isso, máscaras booleanas compõem-se via E lógico (`&`) sob broadcasting (:numref:`fig_mask-algebra`).

<!--en:cc20a6ce-->
![As máscaras compõem-se por E lógico. Para uma sequência de comprimento 6 com comprimento válido 3, a máscara de preenchimento armazena uma linha de chaves, que o broadcasting repete para cada consulta (em tom claro); a máscara causal é um triângulo inferior; seu E lógico só permite um par se ambas o permitirem. As linhas são consultas, as colunas são chaves e os elementos preenchidos são permitidos.](../img/mdl-attention-mask-algebra.svg)

<!--en:2eb80812-->
Combinar uma máscara de preenchimento (comprimentos válidos $6$ e $3$) com uma máscara causal sobre pontuações iguais produz um triângulo causal completo para a primeira sequência e trunca todas as linhas da segunda sequência na chave $3$:

<!--en:ae1132a4-->
Na sequência mais curta, as próprias consultas de $4$ a $6$ são posições de preenchimento e, ainda assim, cada uma conserva chaves válidas, porque um triângulo causal sempre alcança de volta até a chave $1$. Essa é uma propriedade da forma da máscara, e não do operador E. Se tivéssemos combinado a máscara de preenchimento com uma *janela deslizante*, que deixa cada consulta ver apenas suas poucas chaves mais recentes, uma consulta cuja janela caísse inteiramente dentro do preenchimento não reteria nenhuma chave válida. Máscaras inofensivas isoladamente podem deixar uma linha vazia quando combinadas, e é exatamente esse caso que `masked_softmax` zera.

<!--en:8ad5fdf3-->
A mesma álgebra booleana trata *sequências empacotadas*, nas quais múltiplos documentos curtos são concatenados em uma única linha para evitar desperdício com preenchimento. Aplicar o E lógico entre um indicador de mesmo documento `doc[:, None] == doc[None, :]` e `causal_mask` produz uma máscara causal bloco-diagonal:

<!--en:03ac08ca-->
## Atenção para um Minilote

<!--en:041d0186-->
Empilhar $n$ consultas em $\mathbf{Q} \in \mathbb{R}^{n \times d}$, $m$ chaves em $\mathbf{K} \in \mathbb{R}^{m \times d}$ e $m$ valores em $\mathbf{V} \in \mathbb{R}^{m \times d_v}$ expressa a atenção de produto escalar escalonado como duas multiplicações de matrizes e um softmax por linha (:numref:`fig_attention-shapes`):

<!--en:6e5479e4-->
![Formas na atenção de produto escalar escalonado. $\mathbf{Q}\mathbf{K}^\top/\sqrt{d}$ guarda as pontuações de todos os $n \times m$ pares consulta–chave; o mascaramento e um softmax sobre cada linha convertem-nas nos pesos $\mathbf{A}$ (aqui com máscara causal, que deixa vazio o triângulo superior); multiplicar por $\mathbf{V}$ produz uma soma ponderada de valores por consulta.](../img/mdl-attention-shapes.svg)

<!--en:c9b7dd2c-->
Para entradas em lote com eixos iniciais de lote (e de cabeça), o produto matricial em lote `@` opera sobre as duas últimas dimensões e faz broadcasting automático dos eixos iniciais. Para uma cabeça do GPT-2 small ($n = m = 1{,}024$, $d = d_v =
64$), a matriz de pontuações contém $1{,}048{,}576$ floats (4 MiB em fp32) e os dois produtos exigem $4n^2 d \approx 0.27$ GFLOPs — ambos quadráticos em $n$.

<!--en:e41b5f81-->
### A Classe DotProductAttention

<!--en:639f1439-->
`DotProductAttention` implementa a :eqref:`eq_softmax_QK_V` com mascaramento opcional e dropout nos pesos de atenção (padrão $0.0$), armazenando os pesos de atenção mais recentes em `attention_weights` para inspeção.

<!--en:e3a903ad-->
Avaliar `DotProductAttention` nos vetores da :numref:`subsec_attention-worked-example` reproduz nosso cálculo feito à mão:

<!--en:375cc14a-->
### Correspondendo as Letras de Duas Palavras

<!--en:2cc0b42d-->
Para ver o que a correspondência de conteúdo sem projeção consegue ou não distinguir, atribua a cada letra distinta em `"attention"` e `"translation"` um embedding normal padrão aleatório $\mathbf{e} \in \mathbb{R}^{32}$ e faça as letras de `"attention"` consultarem as letras de `"translation"`. Letras idênticas têm pontuação escalonada esperada $\mathbb{E}[\|\mathbf{e}\|^2]/\sqrt{32} = \sqrt{32}
\approx 5.7$, enquanto letras distintas têm pontuação esperada $0$ e variância unitária.

<!--en:a795a189-->
Três comportamentos se destacam:

<!--en:01396aaa-->
1. Correspondências únicas (`i`, `o`) concentram quase todo o peso em sua parceira.

<!--en:0eab7449-->
2. Correspondências repetidas (`a`, `t`, `n`) dividem seu peso igualmente entre todas as ocorrências da letra em `"translation"`, pois chaves baseadas apenas em conteúdo não carregam identidade posicional.

<!--en:4c759120-->
3. Consultas sem correspondência (`e`) espalham sua massa de probabilidade por chaves aleatórias, pois os pesos do softmax precisam somar um mesmo quando não existe chave relevante (em modelos de linguagem treinados, o token inicial frequentemente absorve essa massa ociosa como um *sumidouro de atenção* (attention sink), :cite:`Xiao.Tian.Chen.ea.2024`).

<!--en:63642c6b-->
## Atenção como Alinhamento Aprendido

<!--en:c9e9ee37-->
A atenção aprendida surgiu na tradução automática neural :cite:`Bahdanau.Cho.Bengio.2014` para aliviar o gargalo do vetor de tamanho fixo das RNNs sequência a sequência (:numref:`sec_seq2seq`). A cada passo de decodificação, o decodificador consultava todos os estados do codificador, e os pesos de atenção aprendidos recuperavam espontaneamente alinhamentos de palavras entre os idiomas de origem e de destino: uma diagonal monotônica com cruzamentos fora da diagonal onde a ordem das palavras diferia (por exemplo, inglês *“black cat”* contra francês *“chat noir”*).

<!--en:3c0d6ec8-->
Podemos observar o surgimento do alinhamento em um modelo mínimo `ToyAligner`. As sequências de entrada consistem em $8$ tokens sorteados de um vocabulário de tamanho $16$, e a sequência alvo aplica uma permutação fixa $\pi$ que troca as posições $3$ e $4$. Cada posição de saída $j$ possui um vetor de consulta aprendido; cada chave de origem é uma projeção linear da concatenação do token one-hot com a posição de origem one-hot; e os valores são os tokens de origem one-hot.

<!--en:6c8b229e-->
Treinamos `ToyAligner` com o Adam por 100 passos minimizando a log-verossimilhança negativa dos tokens alvo permutados.

<!--en:16659da1-->
Comparar um modelo não treinado contra três execuções independentes de treinamento em $1{,}000$ sequências de teste mostra que a descida de gradiente converge de forma confiável para $100\%$ de acurácia, alocando mais de $99\%$ do peso em $\pi(j)$, em média sobre as posições de saída:

<!--en:866a051d-->
Visualizar a matriz de pesos de atenção na primeira sequência de teste antes e depois do treinamento confirma que `ToyAligner` transforma uma distribuição inicial desestruturada na matriz de permutação exata de $\pi$ (com a troca fora da diagonal nas posições $3$ e $4$):

<!--en:4372bdd8-->
O mapa de calor da atenção treinada recupera a matriz de permutação exata de $\pi$, mesmo quando tokens se repetem na sequência de entrada, porque as chaves codificam a posição ao lado da identidade do token. Na modelagem geral de sequências, entretanto, as consultas precisam ser obtidas da própria sequência, uma única posição pode precisar recuperar múltiplos valores distintos simultaneamente (:numref:`sec_multihead-attention`) e as codificações posicionais precisam generalizar entre diferentes comprimentos de sequência (:numref:`sec_positional-information`).

<!--en:30ac03ff-->
## Resumo

<!--en:a38a4d0f-->
A pontuação de produto escalar escalonado $a(\mathbf{q}, \mathbf{k}) = \mathbf{q}^\top \mathbf{k} / \sqrt{d}$ descarta as penalidades quadráticas de norma do kernel gaussiano e avalia todas as pontuações entre pares em uma única multiplicação matricial $\mathbf{Q}\mathbf{K}^\top$. Dividir por $\sqrt{d}$ preserva variância unitária nas pontuações para entradas de variância unitária, evitando a saturação do softmax e o desaparecimento dos gradientes das pontuações conforme cresce a largura da cabeça $d$. Restrições estruturais como preenchimento de sequências e decodificação causal são impostas por máscaras booleanas compostas sob E lógico, usando `finfo(dtype).min` aliado ao zeramento explícito de linhas vazias para evitar estouro em `float16` e propagação de `NaN`. Por fim, chaves baseadas apenas em conteúdo dividem a atenção igualmente entre tokens duplicados, ao passo que chaves cientes de posição permitem aprender alinhamentos de sequências de ponta a ponta.

<!--en:2294243a-->
## Exercícios

<!--en:e148c7aa-->
1. **Invariâncias da pontuação.** Tanto a pontuação gaussiana da :eqref:`eq_gaussian-expansion` quanto o produto escalar escalonado da :eqref:`eq_dot_product_attention` definem pesos de atenção por meio do softmax da :eqref:`eq_attn-scoring-alpha`.
    1. Para cada uma das duas pontuações, determine quais das seguintes transformações deixam os pesos inalterados: somar um mesmo vetor $\mathbf{c}$ a todas as chaves; somar $\mathbf{c}$ à consulta e a todas as chaves; multiplicar a consulta e todas as chaves por uma mesma matriz ortogonal.
    1. Consultas e chaves costumam ser calculadas a partir das entradas por transformações afins, $\mathbf{q} = \mathbf{W}_q \mathbf{x} + \mathbf{b}_q$ e $\mathbf{k}_i = \mathbf{W}_k \mathbf{y}_i + \mathbf{b}_k$. Expanda $\mathbf{q}^\top \mathbf{k}_i$ em quatro termos e mostre que os pesos não dependem de $\mathbf{b}_k$. Qual é o gradiente da perda em relação a $\mathbf{b}_k$?
    1. Por meio de qual dos quatro termos $\mathbf{b}_q$ afeta os pesos, e que preferência sobre as chaves ele pode expressar que a pontuação sem viés não consegue?

<!--en:32df9b25-->
1. [code] **A jacobiana do softmax.** `jacobian_norm` mede a norma de Frobenius da jacobiana na :eqref:`eq_softmax-jacobian`.
    1. Deduza a :eqref:`eq_softmax-jacobian` a partir da :eqref:`eq_attn-scoring-alpha`, mostre que para pontuações finitas seu núcleo (espaço nulo) é gerado pelo vetor de uns e confira a fórmula contra a diferenciação automática em um vetor aleatório de pontuações.
    1. Calcule a norma para pesos distribuídos uniformemente sobre $k$ das $m$ chaves, encontre o valor de $k$ que a maximiza e confirme, amostrando vetores aleatórios de pesos, que nenhum ultrapassa esse máximo. Use o resultado para explicar por que a norma sem escala na tabela sobe de $d = 4$ para $d = 16$ e depois cai.
   :exlabel:`ex_attention-scoring-softmax-jacobian`

<!--en:d9a976bb-->
1. **Linhas totalmente mascaradas.** `masked_softmax` sobrescreve pontuações excluídas com o valor finito mais negativo do dtype e depois zera as linhas das consultas que não possuem nenhuma chave válida.
    1. Construa uma linha de quatro pontuações na qual todas as chaves sejam excluídas. Preencha-a com $-10^6$ em float16, com $-\infty$ em float32 e com `finfo(dtype).min` em float32, e aplique o softmax do framework a cada caso, sem o zeramento final de `masked_softmax`. Relate o que você obtém e acompanhe cada resultado ao longo da subtração do máximo da linha.
    1. Em uma camada de autoatenção cujas consultas, chaves e valores vêm todos da mesma sequência, suponha que uma consulta em posição de preenchimento não tenha chave válida — como podem produzir as máscaras compostas da :numref:`subsec_composing-masks` — e que as pontuações excluídas sejam sobrescritas com $-\infty$, de modo que a saída naquela posição seja NaN. Essa saída é descartada e, na camada de atenção seguinte, toda consulta válida exclui a posição de preenchimento como chave. Explique por que, ainda assim, o NaN corrompe as saídas de todas as posições válidas daquela sequência na camada seguinte.

<!--en:f8004b14-->
1. **Máscaras compostas.** A :numref:`subsec_composing-masks` combina máscaras por E lógico e alerta que máscaras inofensivas isoladamente podem deixar uma consulta sem chave válida. Uma janela deslizante causal de largura $w$ permite que a consulta na posição $t$ atenda às chaves nas posições $t - w + 1, \ldots,
   t$.
    1. Para uma sequência de comprimento $6$ com comprimento válido $3$, escreva a máscara de preenchimento e a janela deslizante causal de largura $2$ como matrizes booleanas $6 \times 6$. Verifique que cada uma deixa ao menos uma chave para cada consulta e encontre as consultas cuja linha no E lógico fica vazia.
    1. Mostre que um E lógico de máscaras não tem nenhuma linha vazia se toda máscara permitir que cada consulta atenda à sua própria posição. Quais dentre as máscaras de preenchimento, causal, de janela deslizante e de sequências empacotadas satisfazem essa condição, e o que a resposta diz sobre as linhas vazias que você encontrou?
    1. Algumas implementações somam uma matriz de viés com elementos $0$ para pares permitidos e $c < 0$ para pares excluídos, compondo máscaras pela soma de seus vieses. Tome para $c$ o valor finito mais negativo em precisão simples, cerca de $-3.4 \times 10^{38}$. Calcule a soma de dois desses vieses em precisão simples e determine o que o softmax retorna para uma linha na qual toda chave é excluída por ambas as máscaras e para uma linha na qual toda chave é excluída, mas algumas chaves o são por apenas uma máscara.
   :exlabel:`ex_attention-scoring-composite-masks`

<!--en:ef81a0c6-->
1. **Entropia de pontuações aleatórias.** ● A curva de entropia com escala acima permanece próxima de $3.7$ nats, abaixo do valor uniforme $\log 64 \approx 4.16$. Fixe uma consulta $\mathbf{q} \in \mathbb{R}^d$ e sorteie $m$ chaves com coordenadas normais padrão independentes, como faz `softmax_weights`.
    1. Mostre que as pontuações escalonadas $a_i = \mathbf{q}^\top \mathbf{k}_i /
       \sqrt{d}$ são variáveis normais independentes com média $0$ e variância $s^2 = \|\mathbf{q}\|^2 / d$, e calcule o valor esperado de $s^2$ quando $\mathbf{q}$ é sorteada como em `softmax_weights`.
    1. A entropia dos pesos é $H = \log Z - \sum_i \alpha_i a_i$ com $Z = \sum_j \exp(a_j)$. Para $m$ grande, substitua $Z/m$ e $\sum_i \exp(a_i)\, a_i / m$ por seus valores esperados e deduza
       $$H \approx \log m - \frac{s^2}{2}.$$
       Avalie a aproximação para $m = 64$ e $s = 1$.
    1. A aproximação exige que $Z$ se concentre em torno de sua média. Calcule o desvio padrão relativo de $Z$ em função de $s$ e $m$ e deduza a partir dele uma condição sobre $s^2$ sob a qual a aproximação vale. Pontuações sem escala têm $s^2 = \|\mathbf{q}\|^2$, cujo valor esperado é $d$. Avalie o desvio padrão relativo para $m = 64$ em $s^2 = 4$ e $s^2 = 8$, e compare a aproximação com as entropias sem escala traçadas acima para $d = 4$ e $d = 8$.
   :exlabel:`ex_attention-scoring-entropy-of-random-scores`

<!--en:3b849c69-->
1. [code] **Pontuações aditivas perto de zero.** ● A pontuação aditiva da :eqref:`eq_additive-attn` soma a consulta projetada e a chave projetada dentro de uma $\tanh$.
    1. Substitua $\tanh$ pela identidade e mostre que os pesos de atenção deixam então de depender da consulta.
    1. Expanda $\tanh$ até a terceira ordem em torno de zero, identifique os termos de menor ordem por meio dos quais os pesos dependem da consulta e indique como essa dependência escala quando $\mathbf{W}_q$ e $\mathbf{W}_k$ são ambas multiplicadas por um pequeno fator $\epsilon$.
    1. Implemente a pontuação aditiva para $3$ consultas e $6$ chaves em $\mathbb{R}^8$ com elementos normais padrão e largura oculta $r = 16$, sorteando $\mathbf{W}_q$, $\mathbf{W}_k$ e $\mathbf{w}_v$ com elementos normais padrão divididos pela raiz quadrada de sua largura de entrada. Multiplique $\mathbf{W}_q$ e $\mathbf{W}_k$ por $\epsilon \in \{1, 0.3, 0.1, 0.03\}$, meça a maior diferença entre as linhas de pesos das três consultas, em média sobre muitos sorteios, e verifique o escalonamento que você deduziu. Para quais dessas escalas os pesos dependem de forma apreciável da consulta?
   :exlabel:`ex_attention-scoring-additive-near-zero`

<!--en:c83eee72-->
1. [code] **Variantes de alinhamento.** ● `ToyAligner`, na :numref:`subsec_learned-alignment`, aprende a permutação $\pi$ a partir de uma consulta aprendida por posição de saída e chaves que carregam o token e a posição.
    1. Remova das chaves a posição one-hot, para que dependam apenas do token. Preveja, antes de treinar, se a posição de saída $j$ ainda consegue concentrar seu peso em $\pi(j)$ e aproximadamente que acurácia o modelo pode alcançar; em seguida, treine-o e compare. Relacione o resultado às letras da :numref:`subsec_cross-attention-alignment`.
    1. Substitua a pontuação pela regra aditiva da :eqref:`eq_additive-attn` e compare o número de passos de que cada modelo precisa para atingir $99\%$ de acurácia. Antes de treinar, use o Exercício :exref:`ex_attention-scoring-additive-near-zero` para prever como o modelo aditivo começa quando suas projeções são inicializadas pequenas, e teste a previsão.
    1. Dê às consultas e chaves largura $d \in \{16, 256, 1024\}$ com inicialização normal padrão, e treine com e sem o fator $1/\sqrt{d}$. Relacione as curvas de treinamento à entropia dos pesos na inicialização.
    1. Mostre que `ToyAligner` não consegue aprender uma reordenação que dependa dos tokens, como trocar dois vizinhos apenas quando o primeiro pertence a um subconjunto designado do vocabulário. (Dica: sua pontuação é um termo de token compartilhado por todas as posições mais um termo de posição; compare as pontuações dos dois vizinhos.) Indique do que a consulta, ou as chaves, precisariam depender.

<!--en:647c3ed8-->
[Discussões](https://d2l.discourse.group/t/36769)

<!--en:6eabebea-->
Funções de Pontuação de Atenção, Produto Escalar Escalonado e Mascaramento<br>**pontuação de produto escalar vs. aditiva · escalonamento de variância por 1/√d · jacobiana do softmax · álgebra de máscaras booleanas · alinhamento aprendido**

<!--en:12f3d0f5-->
::: {.slide title="Dois Requisitos para uma Camada de Atenção Treinável"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:823659a1-->
- **1. Pontuação rápida e treinável ($n^2$ pares):** uma única cabeça de atenção lendo $n = 1{,}024$ tokens avalia $1{,}024^2 = 1{,}048{,}576$ pares consulta–chave por camada; a regra de pontuação $a(\mathbf{q}, \mathbf{k})$ deve mapear diretamente para o hardware denso de multiplicação de matrizes da GPU.

<!--en:466d31de-->
- **2. Exclusão de pares inválidos (mascaramento):** minilotes com preenchimento contêm tokens `<blank>`, e modelos causais de linguagem precisam bloquear $n(n-1)/2 = 523{,}776$ pares futuros para que a posição $t$ não espie tokens $> t$.

<!--en:3bb14460-->
::: {.slide title="Da Distância Gaussiana à Pontuação de Produto Escalar"}

<!--en:74227c94-->
[Deduzindo a Pontuação]{.kicker}

<!--en:a63b8a29-->
- **Expansão da distância gaussiana:**
  $$-\frac{1}{2}\|\mathbf{q} - \mathbf{k}_i\|^2 = \mathbf{q}^\top \mathbf{k}_i - \frac{1}{2}\|\mathbf{k}_i\|^2 - \frac{1}{2}\|\mathbf{q}\|^2$$

<!--en:19f1b5e3-->
- **A norma da consulta se cancela:** como $-\frac{1}{2}\|\mathbf{q}\|^2$ é constante em todas as chaves $i$, a invariância a translações do softmax a elimina.

<!--en:6c88bd63-->
- **Comprimento da chave como a priori:** descartar $-\frac{1}{2}\|\mathbf{k}_i\|^2$ fornece $a(\mathbf{q}, \mathbf{k}_i) = \mathbf{q}^\top \mathbf{k}_i$, permitindo que $\|\mathbf{k}_i\|$ atue como uma distribuição a priori multiplicativa de saliência.

<!--en:920268df-->
::: {.slide title="Pontuação Aditiva (MLP) vs. Produto Escalar"}

<!--en:5c3066c9-->
[Eficiência em Hardware]{.kicker}

<!--en:aed405b2-->
- **Atenção aditiva (Bahdanau et al., 2014):** $a_{\textrm{add}}(\mathbf{q}, \mathbf{k}) = \mathbf{w}_v^\top \tanh(\mathbf{W}_q \mathbf{q} + \mathbf{W}_k \mathbf{k})$ materializa um tensor 3D intermediário $(n, m, r)$ de ativações.

<!--en:21b28dfd-->
- **Risco com pesos pequenos:** perto de $0$, $\tanh(u) \approx u$ é linear, de modo que os termos da consulta $\mathbf{W}_q\mathbf{q}$ se cancelam entre as chaves no softmax.

<!--en:1284c47d-->
- **Produto escalar escalonado ($\mathbf{Q}\mathbf{K}^\top / \sqrt{d}$):** calcula todas as $n \times m$ pontuações em uma única GEMM nos Tensor Cores e acopla $\mathbf{q}$ e $\mathbf{k}$ de forma bilinear em todas as escalas.

<!--en:be5ae169-->
::: {.slide title="Por Que Produtos Escalares sem Escala Crescem como √d"}

<!--en:5b01b6a8-->
[Calibração de Variância]{.kicker}

<!--en:8cae2414-->
- **Crescimento linear da variância:** para coordenadas independentes de variância unitária $q_j, k_j$:
  $$\mathbb{E}[\mathbf{q}^\top \mathbf{k}] = 0, \qquad \textrm{Var}(\mathbf{q}^\top \mathbf{k}) = d$$

<!--en:744c09b4-->
- **Dispersão crescente:** produtos escalares sem escala têm desvio padrão $\sqrt{d}$ ($8$ em $d = 64$; $22.6$ em $d = 512$), empurrando o softmax para a saturação.

<!--en:665ea0f3-->
- **Temperatura automática ($1/\sqrt{d}$):** dividir por $\sqrt{d}$ restaura variância unitária das pontuações em todas as larguras de cabeça $d$.

<!--en:a8c64602-->
::: {.slide title="Exemplo Resolvido: Produto Escalar Escalonado à Mão"}

<!--en:525a8730-->
[Rastreamento Passo a Passo]{.kicker}

<!--en:219d3499-->
- **Configuração ($d = 4$, escala $1/\sqrt{4} = 1/2$):** as consultas $\mathbf{q}_1 = (2,2,0,0)$, $\mathbf{q}_2 = (0,0,2,0)$ atendem às chaves $\mathbf{k}_1 = (1,1,0,0)$, $\mathbf{k}_2 = (0,0,1,1)$, $\mathbf{k}_3 = (0,0,1,-1)$.

<!--en:085448f3-->
- **Chaves ortogonais ainda recebem peso:** as chaves $\mathbf{k}_2, \mathbf{k}_3$ têm produto escalar $0$ com $\mathbf{q}_1$, mas $e^0 = 1$ confere $10.7\%$ de peso a cada uma.

<!--en:d7a137ef-->
- **Efeito do escalonamento:** omitir o fator de escala $1/2$ eleva o peso de $\mathbf{q}_1$ sobre $\mathbf{k}_1$ de $0.787$ para $0.965$.

<!--en:20344e8d-->
::: {.slide title="Saturação do Softmax e a Jacobiana do Softmax"}

<!--en:1edfba85-->
[Dinâmica de Gradientes]{.kicker}

<!--en:8dd8a272-->
- **Jacobiana simétrica do softmax:**
  $$\frac{\partial \boldsymbol{\alpha}}{\partial \mathbf{a}} = \mathrm{diag}(\boldsymbol{\alpha}) - \boldsymbol{\alpha}\boldsymbol{\alpha}^\top$$

<!--en:2ec8c15e-->
- **Desaparecimento nos vértices one-hot:** quando $\boldsymbol{\alpha} \to \mathbf{e}_{i^*}$, todo elemento diagonal $\alpha_i(1 - \alpha_i) \to 0$ e fora da diagonal $-\alpha_i \alpha_j \to 0$.

<!--en:bd314f0b-->
- **Consequência no treinamento:** em uma linha saturada, os gradientes retropropagados das pontuações $\partial \mathcal{L} / \partial \mathbf{a}$ desaparecem, congelando as chaves não selecionadas.

<!--en:06d3586d-->
::: {.slide title="Medindo o Colapso de Entropia ao Longo das Larguras de Cabeça"}

<!--en:63718f6d-->
[Verificação Empírica]{.kicker}

<!--en:06c69923-->
- **Configuração experimental:** $2{,}048$ consultas normais padrão atendem sobre $m = 64$ chaves normais padrão ao longo das larguras $d \in \{4, \ldots, 512\}$.

<!--en:0fcbacf4-->
- **Invariância com escala:** com $1/\sqrt{d}$, a entropia dos pesos permanece estável perto de $\log 64 - \frac{1}{2} \approx 3.66$ nats (um conjunto efetivo de $\approx 39$ chaves) em todas as larguras.

<!--en:fd6ad26a-->
- **Colapso sem escala:** sem $1/\sqrt{d}$, a entropia despenca para $\approx 0.2$ nats em $d = 512$, tornando-se quase one-hot antes de uma única atualização de gradiente.

<!--en:5f2ccfe6-->
::: {.slide title="Maior Peso e Norma da Jacobiana vs. Dimensão d"}

<!--en:2a7ab2ed-->
[Diagnósticos Quantitativos]{.kicker}

<!--en:7e57ca84-->
Comparar a média do peso máximo $\max_i \alpha_i$ e a média da norma de Frobenius $\|\mathrm{diag}(\boldsymbol{\alpha}) - \boldsymbol{\alpha}\boldsymbol{\alpha}^\top\|_F$ confirma como $1/\sqrt{d}$ estabiliza os gradientes:

<!--en:1a0f193b-->
Por que a norma da jacobiana sem escala sobe de $d = 4$ ($\approx 0.26$) para $d = 16$ ($\approx 0.29$) antes de cair? $\|\mathbf{J}\|_F$ atinge o máximo quando o peso se divide igualmente entre $k = 2$ chaves concorrentes ($\|\mathbf{J}\|_F = 1/2$), o que ocorre transitoriamente enquanto os pesos transitam do regime uniforme ($m = 64$) para o one-hot ($k = 1$).

<!--en:393e1afa-->
::: {.slide title="Por Que Modelos de Sequências Precisam de Máscaras Booleanas de Atenção"}

<!--en:f9fefd89-->
[Mascaramento de Atenção]{.kicker}

<!--en:1c74b1e4-->
A multiplicação densa de matrizes na GPU avalia todos os $n \times m$ pares consulta–chave de uma só vez; assim, restrições estruturais são impostas mascarando-se os pares proibidos antes da normalização via softmax:

<!--en:fd603f17-->
- **1. Máscaras de preenchimento (lotes de comprimento variável):** quando sequências de comprimentos $2, 3, 4$ recebem preenchimento com tokens `<blank>` para compartilhar um tensor `(batch, 4)`, nenhuma consulta deve jamais ler uma chave `<blank>`.

<!--en:cd085010-->
- A forma com broadcasting `(batch, 1, keys)` aplica o mesmo prefixo de chaves válidas a todas as consultas de uma sequência.

<!--en:f26f02fa-->
- **2. Máscaras causais (decodificação autorregressiva):** ao prever o token $t + 1$ a partir das posições $\le t$, a consulta $i$ só pode atender à chave $j$ se $j \le i$.

<!--en:1386f54c-->
- Uma matriz booleana triangular inferior de forma `(queries, keys)` exclui todos os $n(n-1)/2$ pares futuros do triângulo superior.

<!--en:9d84bd89-->
::: {.slide title="Armadilha: Escolhendo o Valor de Preenchimento no Softmax Mascarado"}

<!--en:15f6abbb-->
[Riscos em Ponto Flutuante]{.kicker}

<!--en:8aa8c519-->
- **`-1e6` fixo no código:** causa estouro numérico em `float16` (cuja maior magnitude finita é $65{,}504$).

<!--en:c273622f-->
- **`-inf` literal:** em qualquer linha totalmente mascarada (`all False`), o máximo da linha é $-\infty$, de modo que a subtração do máximo avalia $-\infty - (-\infty) = \mathrm{NaN}$ e contamina todos os tokens na GEMM da camada seguinte.

<!--en:8cc88e4e-->
- **`finfo(dtype).min` + zeramento:** leva as exponenciais excluídas a `0.0` por subfluxo em `float16`, `bfloat16` e `float32`, enquanto `where(mask.any(-1))` zera linhas vazias de forma limpa.

<!--en:62edf891-->
::: {.slide title="Implementando Softmax Mascarado Seguro e Máscaras de Preenchimento"}

<!--en:ce0f4436-->
[Implementação]{.kicker}

<!--en:adab0fa1-->
`masked_softmax` preenche elementos excluídos com `finfo(X.dtype).min` e zera explicitamente qualquer linha de consulta sem chaves válidas:

<!--en:cb017247-->
::: {.slide title="Compondo Máscaras via Álgebra Booleana (E Lógico)"}

<!--en:89b6052d-->
[Composição de Máscaras]{.kicker}

<!--en:650106e1-->
- **Regra da conjunção:** quando múltiplas restrições valem simultaneamente, a consulta $i$ pode atender à chave $j$ se e somente se *toda* restrição permitir $(i, j)$:
  $$\texttt{mask} = \texttt{padding\_mask} \;\mathbin{\&}\; \texttt{causal\_mask}$$

<!--en:d060c208-->
- **Interseção com broadcasting:** uma máscara de preenchimento `(batch, 1, n)` e uma máscara causal `(n, n)` combinam-se sob `&` formando `(batch, n, n)` de forma limpa.

<!--en:aebfc18b-->
![Máscaras de preenchimento e causais compõem-se via E lógico sob broadcasting.](../img/mdl-attention-mask-algebra.svg){.nostretch width=100%}

<!--en:029f94bf-->
::: {.slide title="Visualizando uma Máscara Composta Causal e de Preenchimento"}

<!--en:3450d0fe-->
[Mapas de Calor de Máscaras]{.kicker}

<!--en:c9078cc3-->
- **Preenchimento `&` causal:** sobre pontuações nulas uniformes, a linha $i$ tira a média sobre $\min(i+1, \ell_{\textrm{valid}})$ chaves, truncando a segunda sequência na chave $3$.

<!--en:b8c656b8-->
::: {.slide title="Visualizando uma Máscara de Documentos Empacotados"}

<!--en:3450d0fe-2-->
[Mapas de Calor de Máscaras]{.kicker}

<!--en:6c7e3f1b-->
- **Empacotamento de documentos:** concatenar documentos curtos `doc = [0,0,0, 1,1, 2]` em uma única linha e calcular `(doc[:, None] == doc[None, :]) & causal_mask(6)` forma uma máscara causal bloco-diagonal sem vazamento entre documentos.

<!--en:a2a0418b-->
::: {.slide title="Atenção em Lote como Duas Multiplicações de Matrizes"}

<!--en:a276c29b-->
[Formulação Matricial]{.kicker}

<!--en:497641d8-->
- Empilhar $n$ consultas em $\mathbf{Q} \in \mathbb{R}^{n \times d}$, $m$ chaves em $\mathbf{K} \in \mathbb{R}^{m \times d}$ e $m$ valores em $\mathbf{V} \in \mathbb{R}^{m \times d_v}$ calcula todas as $n$ buscas em duas GEMMs:
  $$\textrm{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \mathrm{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d}}\right)\mathbf{V} \in \mathbb{R}^{n \times d_v}$$

<!--en:7cbf99a2-->
- **Cabeça do GPT-2 small ($n=m=1{,}024, d=d_v=64$):** a matriz de pontuações guarda $1{,}024^2 = 1{,}048{,}576$ floats ($4\text{ MiB}$ em `float32`); os dois produtos custam $4n^2 d \approx 0.27\text{ GFLOPs}$.

<!--en:045d84f0-->
![Formas dos tensores na atenção de produto escalar escalonado em lote.](../img/mdl-attention-shapes.svg){.nostretch width=100%}

<!--en:1b29bfcf-->
::: {.slide title="O Módulo DotProductAttention"}

<!--en:f18ec381-->
[Implementação do Módulo]{.kicker}

<!--en:b6700a0e-->
Operando nos dois últimos eixos, `DotProductAttention` propaga automaticamente quaisquer eixos iniciais de lote e de cabeça:

<!--en:724d1b22-->
::: {.slide title="Verificando em Código o Cálculo Feito à Mão"}

<!--en:a7f9a231-->
[Verificação de Sanidade]{.kicker}

<!--en:9f5cbd64-->
Passar as duas consultas $4\text{D}$ e as três chaves $4\text{D}$ do nosso exemplo resolvido para `DotProductAttention` reproduz exatamente os pesos e saídas calculados à mão:

<!--en:0713de01-->
Verifique sempre módulos personalizados de atenção e mascaramento em entradas pequenas com saídas fechadas conhecidas do softmax antes de treinar em escala.

<!--en:f38af194-->
::: {.slide title="O Que a Correspondência Apenas por Conteúdo Faz e Não Faz"}

<!--en:3e2f79c9-->
[Busca Apenas por Conteúdo]{.kicker}

<!--en:4ddfd593-->
- Atribua a cada letra distinta em `"attention"` e `"translation"` um embedding aleatório $\mathbf{e} \in \mathbb{R}^{32}$ (letras idênticas pontuam $\approx \sqrt{32} \approx 5.7$; letras distintas pontuam $\approx 0 \pm 1$):

<!--en:edecf18a-->
- **Correspondências únicas (`i`, `o`):** concentram quase $100\%$ de seu peso na letra correspondente.

<!--en:6ca907e1-->
- **Correspondências repetidas (`a`, `t`, `n`):** dividem o peso *igualmente* entre todas as cópias — o conteúdo sozinho não distingue posições.

<!--en:21bc5566-->
- **Consulta sem correspondência (`e`):** obrigada a somar $1$, espalhando massa entre chaves aleatórias (motivando **sumidouros de atenção** em LLMs).

<!--en:0c81e89e-->
::: {.slide title="Aprendendo Alinhamentos de Sequências de Ponta a Ponta"}

<!--en:70791179-->
[Alinhamento Aprendido]{.kicker}

<!--en:830e82e7-->
A descida de gradiente consegue descobrir uma reordenação de palavras apenas pela supervisão na saída? Em `ToyAligner`, a posição de saída $j$ deve copiar o token de origem $\pi(j)$, em que $\pi = (0, 1, 2, 4, 3, 5, 6, 7)$ troca as posições $3$ e $4$:

<!--en:309f8fff-->
- **Arquitetura do modelo:** cada posição de saída $j$ mantém uma consulta treinável $\mathbf{q}_j \in \mathbb{R}^{16}$.

<!--en:4e94faa9-->
- **Chaves cientes de posição:** a posição de origem $i$ concatena seu token one-hot ($16\text{D}$) e sua posição one-hot ($8\text{D}$) antes de multiplicar por $\mathbf{W}_k \in \mathbb{R}^{24 \times 16}$.

<!--en:8d3af678-->
- **Valores:** tokens de origem one-hot, de modo que a saída da atenção fornece diretamente a distribuição prevista sobre os tokens.

<!--en:4dc63da9-->
::: {.slide title="Aprendendo Alinhamentos de Sequências de Ponta a Ponta (cont.)"}

<!--en:70791179-2-->
[Alinhamento Aprendido]{.kicker}

<!--en:19c8173f-->
`ToyAligner` constrói as chaves cientes de posição e deixa `DotProductAttention` ler os valores one-hot:

<!--en:4c9df242-->
::: {.slide title="Emergência da Matriz de Permutação no ToyAligner"}

<!--en:cba18bb6-->
[Resultados do Treinamento]{.kicker}

<!--en:4317ee1a-->
- Após $100$ passos do Adam minimizando a log-verossimilhança negativa em sequências aleatórias, todas as três execuções atingem $100\%$ de acurácia de teste e concentram mais de $99\%$ de seu peso em $\pi(j)$ em média:

<!--en:7ed93b49-->
- Mesmo quando tokens de origem se repetem, a projeção aprendida das chaves direciona cada consulta de forma limpa para $\pi(j)$, visível como a troca fora da diagonal nas posições $3$ e $4$ (contando a partir de $0$).

<!--en:ee26445c-->
::: {.slide title="Teste de Conceitos: Escalonamento, Mascaramento e Invariâncias"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:5cdb4b26-->
Teste seu entendimento da pontuação de produto escalar escalonado e do mascaramento booleano:

<!--en:8d24e785-->
1. **Razão de pesos sem escalonamento:** em uma cabeça de largura $d = 64$, duas chaves estão separadas por um desvio padrão na pontuação bruta de produto escalar ($\Delta = \sqrt{64} = 8$). Qual é a razão entre seus pesos no softmax sem $1/\sqrt{d}$ contra com $1/\sqrt{d}$?

<!--en:fa4d3979-->
2. **Invariância ao viés afim das chaves:** suponha que as chaves sejam produzidas por uma camada afim $\mathbf{k}_i = \mathbf{W}_k \mathbf{y}_i + \mathbf{b}_k$. Por que o vetor de viés $\mathbf{b}_k$ tem gradiente nulo ($\nabla_{\mathbf{b}_k} \mathcal{L} = \mathbf{0}$) na atenção de produto escalar?

<!--en:d823655e-->
3. **Risco da máscara composta janela + preenchimento:** suponha que a sequência 2 tenha comprimento válido $3$ em um tensor preenchido de comprimento $6$, e apliquemos `padding_mask & sliding_window(w=2)`. O que acontece com a linha da máscara para a posição de consulta $i = 5$?

<!--en:557b98b6-->
**Respostas:**

<!--en:d8029ce2-->
1. **Sem escala:** $e^8 \approx 2{,}981 : 1$. **Escalonado por $1/\sqrt{64} = 1/8$:** $\Delta' = 1$, resultando em $e^1 \approx 2.72 : 1$.

<!--en:74402cec-->
2. Expandir $\mathbf{q}^\top(\mathbf{W}_k\mathbf{y}_i + \mathbf{b}_k) = \mathbf{q}^\top\mathbf{W}_k\mathbf{y}_i + \mathbf{q}^\top\mathbf{b}_k$ mostra que $\mathbf{q}^\top\mathbf{b}_k$ independe do índice da chave $i$; logo, a invariância a translações do softmax cancela esse termo identicamente.

<!--en:2aa6f810-->
3. **A linha $i = 5$ fica completamente vazia (`all False`).** A janela permite as chaves $\{4, 5\}$ enquanto o preenchimento permite $\{0, 1, 2\}$, cuja interseção é $\emptyset$ — razão pela qual `masked_softmax` precisa zerar linhas vazias com segurança.

<!--en:deddbddb-->
::: {.slide title="Resumo: Pontuação de Atenção e Mascaramento"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:0f5d90b3-->
- **Produto escalar escalonado ($\mathbf{q}^\top\mathbf{k} / \sqrt{d}$):** avalia todos os $n \times m$ pares em uma única GEMM ($2nmd$ FLOPs) mantendo $\textrm{Var}(a) = 1$, de modo que a jacobiana do softmax $\mathrm{diag}(\boldsymbol{\alpha}) - \boldsymbol{\alpha}\boldsymbol{\alpha}^\top$ não desapareça na inicialização.

<!--en:a9850760-->
- **Pontuação aditiva:** lida com $d_q \neq d_k$ via $\mathbf{w}_v^\top \tanh(\mathbf{W}_q\mathbf{q} + \mathbf{W}_k\mathbf{k})$ ao custo de memória $O(nmr)$.

<!--en:e82be382-->
- **Álgebra segura de máscaras:** combina máscaras de preenchimento e causais via `&` booleano e preenche pontuações proibidas antes do softmax.
