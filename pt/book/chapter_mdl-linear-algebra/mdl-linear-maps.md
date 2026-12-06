<!--en:ec9b42f4-->
# Matrizes como Transformações Lineares

<!--en:8d05172a-->
Na :numref:`sec_mdl-geometry-linear-algebraic-ops`, lemos um produto matriz–vetor $\mathbf{A}\mathbf{x}$ uma linha de cada vez: o elemento $i$ é o produto escalar da linha $i$ com $\mathbf{x}$, um único teste de hiperplano. Essa visão por linhas mostra o que uma matriz calcula para um vetor de entrada isolado, mas oculta o que ela faz a todo o espaço de entrada de uma só vez. Em particular, ela não revela se a transformação preserva informação ou a descarta, nem se seu efeito pode algum dia ser desfeito.

<!--en:7ea5b28d-->
Essa pergunta surge assim que uma camada de rede neural é mais estreita do que sua entrada. Uma camada totalmente conectada que leva os 784 pixels de uma imagem do Fashion-MNIST em 256 características ocultas é uma matriz $256 \times 784$. Como sua saída contém menos números que sua entrada, ela inevitavelmente colapsa o espaço: por uma contagem que tornaremos precisa em instantes, pelo menos $784 - 256 = 528$ direções independentes de entrada são enviadas em zero, de modo que imagens distintas podem produzir características idênticas antes mesmo de qualquer não linearidade atuar sobre elas.

<!--en:bc99ff47-->
Até uma matriz quadrada pode perder informação. Considere a matriz recorrente deste capítulo, $\mathbf{A} = \left(\begin{smallmatrix}1 & 2\\ -1 & 3\end{smallmatrix}\right)$. Ela leva $(2, -1)$ em $(0, -5)$, e existe outra matriz que leva $(0, -5)$ diretamente de volta a $(2, -1)$. De fato, essa segunda matriz desfaz $\mathbf{A}$ em toda entrada, de modo que $\mathbf{A}$ não perde nada. Compare isso com $\mathbf{B} = \left(\begin{smallmatrix}2 & 1\\ 4 & 2\end{smallmatrix}\right)$, que leva tanto $(1, 1)$ quanto $(0, 3)$ em $(3, 6)$. Dada apenas a saída $(3, 6)$, não há como saber qual entrada a produziu, de modo que nenhuma matriz pode inverter $\mathbf{B}$.

<!--en:bdcd5eb9-->
Saber se uma transformação linear pode ser desfeita determina se uma camada descarta informação, se um sistema linear possui solução única e como uma densidade de probabilidade é reescalonada sob mudança de variáveis (:numref:`subsec_mdl-change-of-variables`). Para responder a essa pergunta de modo limpo, passamos das linhas para as colunas. A coluna $j$ de uma matriz é simplesmente para onde ela envia o $j$-ésimo eixo coordenado, e essas imagens sozinhas determinam toda a transformação. Contar quantas colunas são linearmente independentes nos diz quantas dimensões de entrada sobrevivem à transformação, enquanto medir o volume com sinal do cubo unitário transformado fornece um único número capaz de detectar se alguma dimensão foi perdida. Desenvolvemos ambas as ideias primeiro em duas dimensões, onde cada afirmação é uma figura, e depois as estendemos para $n$ dimensões.

<!--en:7ed4149e-->
Três resultados organizam a seção: o balanço entre dimensões sobreviventes e colapsadas, as condições exatas sob as quais uma matriz quadrada possui inversa e a regra que descreve como a escala de volume se comporta quando duas transformações são compostas. A construção geral do determinante em dimensão $n$ (:numref:`subsec_mdl-determinant-general`) é a parte mais técnica e pode ser lida rapidamente em uma primeira passagem.

<!--en:0aa5f6f0-->
## Transformações Lineares

<!--en:d7834f5d-->
### Colunas como Imagens dos Eixos

<!--en:2c4655a8-->
Uma matriz atua sobre infinitos vetores de entrada, mas é armazenada como uma tabela finita de números. Como apenas quatro números conseguem fixar a saída para todos os vetores do plano? Tome uma matriz $2 \times 2$ $\mathbf{A}$ de elementos $p, q, r, s$ e aplique-a a $\mathbf{x} = (x, y)$. Agrupar os termos que multiplicam $x$ e os que multiplicam $y$ fornece

<!--en:4c9c261d-->
Assim, $\mathbf{A}\mathbf{x}$ é simplesmente uma soma ponderada das duas colunas de $\mathbf{A}$, usando as coordenadas de $\mathbf{x}$ como pesos. Como $\mathbf{A}\mathbf{e}_1 = (p, r)$ e $\mathbf{A}\mathbf{e}_2 = (q, s)$, as colunas são as imagens dos vetores da base canônica $\mathbf{e}_1 = (1, 0)$ e $\mathbf{e}_2 = (0, 1)$. Uma vez sabido onde esses dois eixos vão parar, a imagem de qualquer outro vetor do plano fica inteiramente determinada.

<!--en:9a5dd830-->
Para nossa matriz recorrente ($p = 1$, $q = 2$, $r = -1$, $s = 3$), os dois eixos vão para $\mathbf{A}\mathbf{e}_1 = (1, -1)$ e $\mathbf{A}\mathbf{e}_2 = (2, 3)$. Como a entrada $\mathbf{v} = (2, -1)$ é $2\mathbf{e}_1 - \mathbf{e}_2$, sua imagem é exatamente a mesma combinação das colunas:

<!--en:de1ab8bb-->
Conferir pelas linhas confirma o resultado: $(1, 2)\cdot(2, -1) = 0$ e $(-1, 3)\cdot(2, -1) = -5$. Ambas as visões calculam o mesmo produto, mas a visão por colunas deixa enxergar o que $\mathbf{A}$ faz ao plano inteiro de uma só vez. A :numref:`fig_mdl-la-linear-map` ilustra essa geometria: o quadrado unitário gerado por $\mathbf{e}_1$ e $\mathbf{e}_2$ é levado no paralelogramo gerado pelas duas colunas, e o ponto da grade $\mathbf{v}$ cai no ponto correspondente $\mathbf{A}\mathbf{v}$ da grade transformada.

<!--en:b98fd90b-->
![A matriz recorrente $\mathbf{A} = \left(\begin{smallmatrix}1 & 2\\ -1 & 3\end{smallmatrix}\right)$ atuando no plano. (a) A grade de entrada, o quadrado unitário sombreado, os vetores da base e a entrada $\mathbf{v} = (2, -1)$. (b) Sua imagem: $\mathbf{e}_1$ vai para $(1, -1)$, $\mathbf{e}_2$ para $(2, 3)$ e $\mathbf{v}$ para $(0, -5)$. Retas permanecem retas, a origem permanece fixa e pontos igualmente espaçados continuam igualmente espaçados. O quadrado sombreado é levado no paralelogramo sombreado, cuja área conduz ao determinante. O painel (b) está desenhado a um terço da escala de (a).](../img/mdl-la-linear-map.svg)

<!--en:77bad75b-->
A mesma interpretação por colunas vale em qualquer dimensão. Uma matriz $m \times n$ leva vetores de $\mathbb{R}^n$ em vetores de $\mathbb{R}^m$, e ela é *linear*:

<!--en:9256b810-->
Em palavras, a imagem de uma soma ponderada é a mesma soma ponderada das imagens. Escrever qualquer entrada como $\mathbf{x} = \sum_j x_j \mathbf{e}_j$ fornece $\mathbf{A}\mathbf{x} = \sum_j x_j\,\mathbf{A}\mathbf{e}_j$, em que multiplicar por $\mathbf{e}_j$ seleciona a coluna $j$. Reciprocamente, toda transformação $f : \mathbb{R}^n \to \mathbb{R}^m$ que obedece a essa regra de linearidade pode ser escrita como uma matriz cuja $j$-ésima coluna é $f(\mathbf{e}_j)$, pois $f(\mathbf{x}) = f(\sum_j x_j\mathbf{e}_j) = \sum_j x_j f(\mathbf{e}_j)$. Transformações lineares de $\mathbb{R}^n$ em $\mathbb{R}^m$ e matrizes $m \times n$ são, portanto, duas maneiras de descrever o mesmo objeto.

<!--en:9027c71d-->
A linearidade também é o que faz a grade na :numref:`fig_mdl-la-linear-map` continuar parecendo uma grade. Toda reta $\mathbf{p} + t\mathbf{u}$ é levada em $\mathbf{A}\mathbf{p} + t\,\mathbf{A}\mathbf{u}$, que é novamente uma reta (ou um único ponto se $\mathbf{A}\mathbf{u} = \mathbf{0}$), e a origem nunca se move: $\mathbf{A}\mathbf{0} = \mathbf{0}$.

<!--en:07b295aa-->
Nada aqui exige que a matriz seja quadrada. Uma matriz $2 \times 3$ leva $\mathbb{R}^3$ no espaço gerado por suas três colunas em $\mathbb{R}^2$, preenchendo todo o plano de saída desde que pelo menos duas colunas sejam linearmente independentes. No sentido oposto, uma matriz $3 \times 2$ leva o plano em $\mathbb{R}^3$, onde suas saídas formam um plano pela origem, uma reta ou apenas a origem, dependendo de suas duas colunas. Toda camada totalmente conectada em uma rede neural é uma transformação retangular desse tipo, seguida de um deslocamento de viés e de uma não linearidade.

<!--en:29ed95bc-->
Para formar intuição visual, a :numref:`fig_mdl-la-map-gallery` exibe seis matrizes $2 \times 2$ por meio de seu efeito sobre o quadrado unitário. Uma rotação anti-horária de $90^\circ$ leva $\mathbf{e}_1$ em $\mathbf{e}_2$ e $\mathbf{e}_2$ em $-\mathbf{e}_1$, de modo que suas colunas são $(0, 1)$ e $(-1, 0)$. Um cisalhamento horizontal deixa $\mathbf{e}_1$ intocado e inclina $\mathbf{e}_2$ até $(1, 1)$, deslizando cada reta horizontal lateralmente em proporção à sua altura. Os dois últimos painéis são qualitativamente diferentes: perdem uma dimensão, achatando todo o quadrado — e com ele o plano inteiro — sobre uma única reta.

<!--en:670bef09-->
![Seis maneiras pelas quais uma matriz $2 \times 2$ pode transformar o quadrado unitário (tracejado). Em cada painel, as setas mostram as colunas, que são as imagens de $\mathbf{e}_1$ (azul) e $\mathbf{e}_2$ (laranja), e a região sombreada é a imagem do quadrado. Os painéis (e) e (f) colapsam o plano sobre uma reta; em (f), ambas as colunas são $(1, 1)$.](../img/mdl-la-map-gallery.svg)

<!--en:66696db6-->
Uma operação familiar está notavelmente ausente dessa galeria: uma translação $\mathbf{x} \mapsto \mathbf{x} + \mathbf{c}$ com $\mathbf{c} \neq \mathbf{0}$. Como ela move a origem, não é linear. Uma camada afim $\mathbf{W}\mathbf{x} + \mathbf{b}$ em uma rede neural é, portanto, uma transformação linear seguida de uma translação.

<!--en:1ff253c3-->
### Composição

<!--en:e33bdbbe-->
Duas camadas lineares colocadas em sequência, sem não linearidade entre elas, colapsam em uma única transformação linear. Qual matriz representa essa transformação combinada? Testemos isso em duas transformações concretas da :numref:`fig_mdl-la-map-gallery`: a rotação de $90^\circ$ $\mathbf{R}_{90}$ e o cisalhamento $\mathbf{T}$ (assim chamado pela forma como inclina o eixo vertical),

<!--en:8c001347-->
Ambas as matrizes reaparecerão ao longo do capítulo. Acompanhemos para onde vão os vetores da base canônica em cada ordem. Se cisalharmos primeiro, $\mathbf{e}_1$ permanece em $(1, 0)$ e a rotação o leva a $(0, 1)$; enquanto isso, $\mathbf{e}_2$ sofre cisalhamento para $(1, 1)$ e gira até $(-1, 1)$. Assim, “cisalhar e depois rotacionar” tem colunas $(0, 1)$ e $(-1, 1)$. Na ordem oposta, rotacionar envia $\mathbf{e}_1$ a $(0, 1)$, que o cisalhamento move para $(1, 1)$, e envia $\mathbf{e}_2$ a $(-1, 0)$, que o cisalhamento mantém inalterado. As duas compostas são, portanto,

<!--en:f81e810c-->
Elas não são a mesma transformação, como a :numref:`fig_mdl-la-composition` deixa claro.

<!--en:f255d43c-->
![A ordem da composição importa. (a) Aplicar o cisalhamento $\mathbf{T}$ (contorno pontilhado) seguido da rotação $\mathbf{R}_{90}$ produz $\mathbf{R}_{90}\mathbf{T}$. (b) Aplicar a rotação (contorno pontilhado) seguida do cisalhamento produz $\mathbf{T}\mathbf{R}_{90}$. Os rótulos indicam as imagens finais de $\mathbf{e}_1$ (azul) e $\mathbf{e}_2$ (laranja). Produtos matriciais são sempre lidos da direita para a esquerda.](../img/mdl-la-composition.svg)

<!--en:55b4de63-->
A multiplicação de matrizes é a regra algébrica que calcula tais compostas. Para quaisquer duas matrizes $\mathbf{A}$ e $\mathbf{B}$ de dimensões compatíveis, aplique $\mathbf{B}$ a $\mathbf{v}$, depois $\mathbf{A}$ ao resultado e inspecione o elemento $i$:

<!--en:5d2f384c-->
Aplicar as duas transformações em sequência é idêntico a aplicar a única matriz $\mathbf{A}\mathbf{B}$, cujo elemento $(i, k)$ é o produto escalar da linha $i$ de $\mathbf{A}$ com a coluna $k$ de $\mathbf{B}$. Repare na ordem: o produto $\mathbf{A}\mathbf{B}$ significa “aplique $\mathbf{B}$ primeiro e depois $\mathbf{A}$”, lido da direita para a esquerda exatamente como na composição de funções $f(g(x))$. Fazer $\mathbf{v} = \mathbf{e}_j$ na :eqref:`eq_mdl-composition` também fornece uma regra útil por colunas: a coluna $j$ de $\mathbf{A}\mathbf{B}$ é $\mathbf{A}\mathbf{b}_j$, a imagem por $\mathbf{A}$ da coluna $j$ de $\mathbf{B}$. Usaremos esse fato quando estudarmos o determinante.

<!--en:e63e4e3e-->
Ver a multiplicação como composição explica sua definição à primeira vista estranha. A fórmula linha vezes coluna não é uma convenção arbitrária; é simplesmente o que resulta de compor duas transformações lineares. Ela também torna imediatas as propriedades algébricas. A multiplicação matricial é associativa, $(\mathbf{A}\mathbf{B})\mathbf{C} = \mathbf{A}(\mathbf{B}\mathbf{C})$, porque a composição de funções é associativa: ambos os lados aplicam $\mathbf{C}$, depois $\mathbf{B}$ e por fim $\mathbf{A}$. E não é comutativa em geral, pois executar duas operações geométricas em ordens opostas costuma levar a resultados distintos. No NumPy, a multiplicação de matrizes usa o operador `@`. Verifiquemos que ele reproduz ambas as compostas da rotação e do cisalhamento (armazenados abaixo como `R90` e `S`).

<!--en:38117d12-->
É claro que alguns pares de matrizes comutam. Duas rotações no plano comutam, já que girar por $\phi$ e depois por $\psi$ resulta em uma rotação por $\phi + \psi$ em qualquer ordem. Duas matrizes diagonais também comutam, pois cada uma reescala independentemente os eixos coordenados. O Exercício :exref:`ex_mdl-linear-maps-commute-rotation` caracteriza todas as matrizes $2 \times 2$ que comutam com $\mathbf{R}_{90}$.

<!--en:3972634c-->
### Matrizes Ortogonais

<!--en:de43d63c-->
Algumas transformações lineares movem o espaço rigidamente, deixando intactos todos os comprimentos e todos os ângulos. Quais matrizes possuem essa propriedade? Considere uma rotação anti-horária por um ângulo $\phi$ no plano. Ela leva $\mathbf{e}_1$ em $(\cos\phi, \sin\phi)$ e $\mathbf{e}_2$ em $(-\sin\phi, \cos\phi)$, de modo que sua matriz é

<!--en:298911c8-->
Suas colunas têm comprimento unitário, $\sqrt{\cos^2\phi + \sin^2\phi} = 1$, e produto escalar nulo, $-\cos\phi\sin\phi + \sin\phi\cos\phi = 0$. Elas são ortonormais, condição que escrevemos na :numref:`sec_mdl-geometry-linear-algebraic-ops` como $\mathbf{R}_\phi^\top\mathbf{R}_\phi = \mathbf{I}$. Tomar $\phi = 90^\circ$ recupera $\mathbf{R}_{90}$, que envia $(3, 2)$ a $(-2, 3)$; ambos os vetores têm comprimento $\sqrt{13}$. A reflexão $\operatorname{diag}(1, -1)$ em torno do eixo $x$ também tem colunas ortonormais.

<!--en:9bea61dc-->
Em qualquer dimensão, uma matriz quadrada $\mathbf{Q}$ é chamada de *ortogonal* quando suas colunas são ortonormais, isto é,

<!--en:479c4f8d-->
Vale destacar duas sutilezas nessa definição. Primeiro, colunas apenas perpendiculares não bastam: $\operatorname{diag}(1, 10)$ tem colunas perpendiculares de comprimentos $1$ e $10$, mas deforma o ângulo de $90^\circ$ entre $(1, 1)$ e $(1, -1)$ em $\arccos(-99/101) \approx 169^\circ$ (Exercício :exref:`ex_mdl-geometry-linear-algebraic-ops-angle-preserving`). Segundo, o nome “ortogonal” é reservado a matrizes quadradas. Uma matriz alta $n \times k$ com $k < n$ colunas ortonormais ainda preserva comprimentos, mas imerge $\mathbb{R}^k$ em um espaço maior $\mathbb{R}^n$ e, portanto, não possui inversa bilateral (:numref:`subsec_mdl-inverses`).

<!--en:9cf2615b-->
Uma transformação ortogonal preserva todo produto escalar:

<!--en:cb5fdbe3-->
Fazer $\mathbf{y} = \mathbf{x}$ fornece $\|\mathbf{Q}\mathbf{x}\| = \|\mathbf{x}\|$, de modo que os comprimentos permanecem inalterados; e como os ângulos dependem apenas de produtos escalares e comprimentos, os ângulos também permanecem inalterados. Se você rotacionar todo um conjunto de vetores de embedding pela mesma matriz ortogonal, todas as similaridades de cosseno entre pares permanecem idênticas.

<!--en:b044b8c2-->
A equação definidora $\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}$ diz que aplicar $\mathbf{Q}^\top$ *depois* de $\mathbf{Q}$ desfaz sua ação. Para uma matriz quadrada $\mathbf{Q}$, verifica-se que $\mathbf{Q}^\top$ também desfaz $\mathbf{Q}$ quando aplicada *antes* dela, $\mathbf{Q}\mathbf{Q}^\top = \mathbf{I}$, o que significa que as linhas de $\mathbf{Q}$ também são ortonormais e $\mathbf{Q}^{-1} =
\mathbf{Q}^\top$. Isso não é óbvio apenas pela definição; decorre de um teorema geral sobre matrizes quadradas que demonstraremos na :numref:`subsec_mdl-inverses`.

<!--en:95304685-->
Em duas dimensões, rotações e reflexões são as únicas matrizes ortogonais. A primeira coluna deve ser um vetor unitário $(\cos\phi, \sin\phi)$, o que deixa apenas dois vetores unitários perpendiculares a ele para a segunda coluna: $\pm(-\sin\phi, \cos\phi)$. O sinal positivo fornece a rotação $\mathbf{R}_\phi$. O sinal negativo fornece $\mathbf{R}_\phi\operatorname{diag}(1, -1)$, uma reflexão em torno do eixo $x$ seguida de uma rotação, que é ela própria uma reflexão em torno de uma reta pela origem. Mais adiante, o sinal do determinante separará rotações de reflexões em um relance (:numref:`subsec_mdl-multiplicativity`).

<!--en:41701e97-->
### Tensores e Notação de Somatório de Einstein

<!--en:e42e6072-->
Em um transformer, a autoatenção compara cada consulta com cada chave, ao longo de todas as cabeças de atenção e de todas as sequências de um lote. Indexando o lote por $b$, a cabeça por $h$, a posição da consulta por $i$, a posição da chave por $t$ e a dimensão de características dentro de uma cabeça por $j$, as pontuações de atenção são

<!--en:7728644c-->
em que $q_{bhij}$ e $k_{bhtj}$ são elementos dos tensores de consultas e chaves de quatro eixos (:numref:`sec_ndarray`). Cada pontuação é um produto escalar ao longo do eixo de características $j$, avaliado para cada combinação dos outros quatro índices. A notação matricial padrão não oferece uma maneira limpa de escrever essa contração de quatro índices; chamá-la de “uma multiplicação matricial em lote com transposição nos dois últimos eixos” obscurece qual eixo está de fato sendo somado.

<!--en:245002e0-->
Dê um passo atrás e repare que todos os produtos que encontramos até aqui seguem exatamente o mesmo padrão. O produto escalar, o produto matriz–vetor, o produto matricial e o *traço* $\operatorname{tr}(\mathbf{A})$ (a soma dos elementos diagonais de uma matriz quadrada) escrevem-se todos como

<!--en:6ab0e659-->
O traço é novidade aqui e retornará na :numref:`sec_mdl-eigendecompositions` como a soma dos autovalores de uma matriz. Cada uma dessas quatro fórmulas multiplica elementos entre si e soma sobre um índice que aparece duas vezes. A *notação de Einstein* transforma esse padrão em convenção: omita o símbolo de somatório e some automaticamente sobre todo índice repetido. Sob essa regra, $\mathbf{v}\cdot\mathbf{w} = v_i w_i$ e $(\mathbf{A}\mathbf{B})_{ik} = a_{ij}b_{jk}$.

<!--en:35c936fa-->
As pontuações de atenção mostram onde a convenção clássica deixa a desejar: os índices de lote e de cabeça $b$ e $h$ aparecem em ambos os fatores, mas queremos mantê-los em vez de somá-los. As bibliotecas numéricas resolvem isso em `einsum` pedindo que você nomeie explicitamente os índices mantidos. Você passa uma string listando os índices de entrada, uma seta `->` e os índices de saída; qualquer índice omitido do lado direito é somado. Expressemos nossos quatro produtos básicos dessa maneira e verifiquemo-los em nossas matrizes recorrentes.

<!--en:5dac6180-->
Todas as saídas coincidem com nossos cálculos manuais anteriores, incluindo $\operatorname{tr}\mathbf{A} = 1 + 3 = 4$. As pontuações de atenção ocupam apenas uma linha na mesma notação. Abaixo, calculamo-las com `einsum`, verificamos que concordam com um produto matricial em lote contra as chaves transpostas e contamos o número total de operações de multiplicação e soma.

<!--en:7d187bba-->
A saída tem forma $(2, 3, 4, 5)$, produzindo uma tabela de pontuações $4 \times 5$ por sequência e por cabeça. Ambas as expressões concordam, e a contração realiza $2 \cdot 3 \cdot 4 \cdot 5 \cdot 8 = 960$ multiplicações e somas, que é simplesmente o produto dos tamanhos de todos os cinco índices.

<!--en:1e54b0a7-->
Além do código, a notação de índices permite demonstrações imediatas em uma única linha. Para quaisquer $\mathbf{A} \in \mathbb{R}^{m \times n}$ e $\mathbf{B} \in \mathbb{R}^{n \times m}$, tanto $\mathbf{A}\mathbf{B}$ quanto $\mathbf{B}\mathbf{A}$ são quadradas, e seus traços satisfazem

<!--en:bd2c4877-->
O passo intermediário apenas troca a ordem de dois números escalares mantendo os índices intactos. Surpreendentemente, o traço de um produto não depende da ordem dos dois fatores, mesmo quando $\mathbf{A}\mathbf{B} \neq \mathbf{B}\mathbf{A}$ e mesmo quando os dois produtos nem sequer têm as mesmas dimensões. Uma consequência imediata será importante quando estudarmos autovalores: se $\mathbf{V}$ possui inversa $\mathbf{V}^{-1}$ (:numref:`subsec_mdl-inverses`), então $\operatorname{tr}(\mathbf{V}\mathbf{A}\mathbf{V}^{-1}) =
\operatorname{tr}(\mathbf{A}\mathbf{V}^{-1}\mathbf{V}) =
\operatorname{tr}(\mathbf{A})$. Como $\mathbf{V}\mathbf{A}\mathbf{V}^{-1}$ representa a mesma transformação linear $\mathbf{A}$ escrita em outro sistema de coordenadas, o traço é uma propriedade intrínseca da transformação, e não um artefato das coordenadas escolhidas. Veremos que o determinante compartilha essa invariância (:numref:`subsec_mdl-multiplicativity`).

<!--en:33c60a7f-->
Um aviso prático: quando uma expressão `einsum` combina três ou mais tensores, a string especifica o resultado matemático, mas não a ordem em que as contrações entre pares são executadas — e essa ordem pode fazer uma diferença enorme de velocidade. Para matrizes $n \times n$, calcular $(\mathbf{A}\mathbf{B})\mathbf{v}$ exige cerca de $n^3$ multiplicações e somas, ao passo que calcular $\mathbf{A}(\mathbf{B}\mathbf{v})$ exige apenas $2n^2$.

<!--en:b62cae67-->
## Posto e Invertibilidade

<!--en:81442481-->
### Espaço Coluna e Espaço Nulo

<!--en:6520a88f-->
Quais saídas uma matriz realmente consegue produzir, e quais entradas ela apaga? Para enxergar ambas as coisas de uma só vez, examine nosso exemplo singular

<!--en:8ddfbd47-->
Suas colunas são $\mathbf{b}_1 = (2, 4)$ e $\mathbf{b}_2 = (1, 2)$, de modo que uma é simplesmente o dobro da outra: $\mathbf{b}_1 = 2\mathbf{b}_2$. Como toda saída de $\mathbf{B}$ é uma soma ponderada de suas colunas, toda saída colapsa em um múltiplo escalar de $\mathbf{b}_2$:

<!--en:dfd3a224-->
Assim, $\mathbf{B}$ leva todo o plano bidimensional sobre a única reta $y = 2x$ que passa por $(1, 2)$. Inevitavelmente, entradas distintas colidem sobre essa reta: tanto $(1, 1)$ quanto $(0, 3)$ caem em $(3, 6)$. Por linearidade, sua diferença $(1, -2)$ deve ser levada na diferença de suas saídas, $\mathbf{B}(1, -2) = \mathbf{0}$. A visão por linhas oferece uma segunda maneira de entender o motivo: ambas as linhas de $\mathbf{B}$, $(2, 1)$ e $(4, 2)$, são perpendiculares a $(1, -2)$, de modo que ambos os testes de hiperplano retornam zero. A :numref:`fig_mdl-la-null-collapse` mostra ambas as retas lado a lado.

<!--en:cffb5146-->
![A matriz $\mathbf{B} = \left(\begin{smallmatrix}2 & 1\\ 4 & 2\end{smallmatrix}\right)$ colapsando o plano. (a) No plano de entrada, a reta tracejada do espaço nulo passando por $(1, -2)$ é perpendicular à direção das linhas $(2, 1)$; três entradas estão marcadas: $\mathbf{x}_1 = (1, 1)$, $\mathbf{x}_2 = (0, 3)$ e $\mathbf{x}_3 = (1, -2)$ sobre a reta do espaço nulo. (b) No plano de saída (mesma escala), toda saída cai no espaço coluna, a reta $y = 2x$ gerada por $\mathbf{b}_1$ e $\mathbf{b}_2$; tanto $\mathbf{x}_1$ quanto $\mathbf{x}_2$ vão para $(3, 6)$, enquanto $\mathbf{x}_3$ colapsa na origem. Como entradas distintas compartilham a mesma imagem, não pode existir inversa.](../img/mdl-la-null-collapse.svg)

<!--en:b18cd841-->
Esse exemplo ilustra dois subespaços fundamentais associados a toda matriz $m \times n$ $\mathbf{A}$. O *espaço coluna*, denotado por $\operatorname{col}\mathbf{A}$, é o espaço gerado pelas colunas de $\mathbf{A}$. Como $\mathbf{A}\mathbf{x}$ é uma combinação ponderada das colunas com pesos $x_1, \ldots, x_n$, o espaço coluna é exatamente o conjunto de todas as saídas alcançáveis. O *espaço nulo*, também chamado de *núcleo* e denotado por $\ker\mathbf{A}$, é o conjunto de todas as entradas que $\mathbf{A}$ envia em zero:

<!--en:8e1d0ad9-->
Trata-se de um subespaço de $\mathbb{R}^n$: se $\mathbf{A}\mathbf{x} = \mathbf{A}\mathbf{y} = \mathbf{0}$, então $\mathbf{A}(\alpha\mathbf{x} + \beta\mathbf{y}) = \alpha\mathbf{A}\mathbf{x} +
\beta\mathbf{A}\mathbf{y} = \mathbf{0}$. Para $\mathbf{B}$, o espaço coluna é a reta $y = 2x$ no plano de saída, e o espaço nulo é a reta que passa por $(1, -2)$ no plano de entrada. (O fato de ambos viverem em $\mathbb{R}^2$ é apenas um acidente de $\mathbf{B}$ ser quadrada; em geral, $\ker\mathbf{A} \subseteq
\mathbb{R}^n$ e $\operatorname{col}\mathbf{A} \subseteq \mathbb{R}^m$.)

<!--en:b1f0e692-->
Três fatos gerais decorrem diretamente desse exemplo:

<!--en:66a70d10-->
1. *O espaço nulo consiste em todas as entradas perpendiculares a cada linha.* Na visão por linhas, $(\mathbf{A}\mathbf{x})_i$ é o produto escalar da linha $i$ com $\mathbf{x}$, de modo que todos os elementos de $\mathbf{A}\mathbf{x}$ se anulam se e somente se $\mathbf{x}$ for ortogonal a cada linha.

<!--en:1dd63d5f-->
2. *As colunas são linearmente dependentes se e somente se o espaço nulo contém um vetor não nulo.* Uma dependência não trivial $\sum_j x_j\mathbf{a}_j = \mathbf{0}$ entre as colunas $\mathbf{a}_j$ diz simplesmente que $\mathbf{A}\mathbf{x} = \mathbf{0}$ para um vetor não nulo $\mathbf{x}$, e ler a equação de trás para frente fornece a recíproca. Para $\mathbf{B}$, a relação $\mathbf{b}_1 - 2\mathbf{b}_2 = \mathbf{0}$ fornece o vetor nulo $(1, -2)$.

<!--en:26344982-->
3. *Duas entradas produzem a mesma saída se e somente se diferem por um vetor do espaço nulo.* De fato, $\mathbf{A}\mathbf{x} = \mathbf{A}\mathbf{y}$ equivale a $\mathbf{A}(\mathbf{x} - \mathbf{y}) = \mathbf{0}$. O conjunto de todas as entradas que $\mathbf{B}$ leva em $(3, 6)$ é a reta transladada $(1, 1) + t(1, -2)$, que passa por $(0, 3)$ em $t = -1$. Sempre que $\ker\mathbf{A}$ contiver um vetor não nulo, entradas distintas colidem e nenhuma inversa pode existir.

<!--en:95d5b50a-->
### Posto

<!--en:d2570392-->
Quantas dimensões de entrada sobrevivem a uma transformação linear? O *posto* de uma matriz é a dimensão de seu espaço coluna ou, equivalentemente, o número máximo de colunas linearmente independentes:

<!--en:af8230d1-->
Nossa matriz $\mathbf{B}$ tem posto $1$: suas duas colunas são dependentes, e nenhuma delas é nula. Para um exemplo mais rico, considere a matriz $4 \times 5$

<!--en:83f02ff8-->
que tem posto $2$: suas duas primeiras colunas são linearmente independentes, mas cada uma das $\binom{5}{3} = 10$ trincas de colunas é linearmente dependente.

<!--en:6ba10b7a-->
Notavelmente, o número de dimensões que sobrevivem à transformação e o número de dimensões esmagadas em zero sempre somam a dimensão do espaço de entrada.

<!--en:dba456de-->
**Proposição (posto-nulidade).** *Para uma matriz $m \times n$ $\mathbf{A}$,*

<!--en:8a3871ca-->
**Demonstração.** Escolha uma base $\mathbf{w}_1, \ldots, \mathbf{w}_k$ de $\ker\mathbf{A}$ e estenda-a a uma base $\mathbf{w}_1, \ldots,
\mathbf{w}_k, \mathbf{u}_1, \ldots, \mathbf{u}_{n-k}$ de $\mathbb{R}^n$. (Que toda lista linearmente independente pode ser estendida a uma base, e que todas as bases de um subespaço têm o mesmo tamanho, são fatos padrão que usamos sem demonstração.) As imagens $\mathbf{A}\mathbf{u}_1, \ldots,
\mathbf{A}\mathbf{u}_{n-k}$ geram $\operatorname{col}\mathbf{A}$, pois qualquer entrada $\mathbf{x} \in \mathbb{R}^n$ é uma combinação da base completa e os $\mathbf{w}_j$ se anulam sob $\mathbf{A}$. Elas também são linearmente independentes: se $\sum_i c_i \mathbf{A}\mathbf{u}_i = \mathbf{0}$, então $\sum_i c_i \mathbf{u}_i$ pertence a $\ker\mathbf{A}$ e pode, portanto, ser escrito como combinação de $\mathbf{w}_1, \ldots, \mathbf{w}_k$. Dentro de uma base, isso é impossível a menos que todo $c_i = 0$. Logo, $\operatorname{col}\mathbf{A}$ tem dimensão $n - k$. $\blacksquare$

<!--en:62aaeace-->
A :numref:`fig_mdl-la-rank-nullity` mostra a base construída na demonstração. Cada um de seus $n$ vetores ou se anula sob $\mathbf{A}$ ou contribui com uma dimensão para o espaço coluna, e nenhum vetor faz ambas as coisas.

<!--en:b3dd1291-->
![A base na demonstração do teorema do posto-nulidade. Os $k$ vetores $\mathbf{w}_1, \ldots, \mathbf{w}_k$ geram $\ker\mathbf{A}$ e são enviados em $\mathbf{0}$. Os $n-k$ vetores $\mathbf{u}_1, \ldots, \mathbf{u}_{n-k}$ completam-nos a uma base de $\mathbb{R}^n$, e suas imagens formam uma base de $\operatorname{col}\mathbf{A}$.](../img/mdl-la-rank-nullity.svg)

<!--en:dbe21616-->
Verifiquemos essa conservação de dimensões em nossos exemplos. Para $\mathbf{B}$, obtemos $1 + 1 = 2$. Para a camada $256 \times 784$ do Fashion-MNIST da abertura, o posto não pode exceder as $256$ coordenadas de saída, de modo que o espaço nulo deve ter dimensão de pelo menos $784 - 256 = 528$. Para $\mathbf{C}$, o espaço nulo deve ter dimensão $5 - 2 = 3$, o que significa que quaisquer três vetores linearmente independentes do espaço nulo formam uma base de $\ker\mathbf{C}$. Abaixo, verificamos que $(3, -1, 3, 0, 0)$, $(1, 0, 0, 1, 0)$ e $(0, 0, 1, 0, 1)$ vão todos para zero sob $\mathbf{C}$ e conferimos o posto da matriz `Z` que os armazena como colunas.

<!--en:fd672a89-->
Os postos de $\mathbf{B}$ e $\mathbf{C}$ resultam em $1$ e $2$, o maior elemento de $|\mathbf{C}\mathbf{Z}|$ é zero e as três colunas de `Z` têm posto $3$, confirmando $2 + 3 = 5$.

<!--en:f24b82e8-->
E se lermos uma matriz por linhas em vez de colunas? Seu *posto linha*, o número máximo de linhas linearmente independentes, conta quantos testes de hiperplano independentes a matriz executa. Em $\mathbf{C}$, a linha 3 é a linha 1 mais a linha 2 e a linha 4 é a linha 1 menos a linha 2, de modo que o posto linha é $2$, coincidindo com o posto coluna. Essa igualdade é universal.

<!--en:4459dcaf-->
**Proposição (o posto linha é igual ao posto coluna).** *Para toda matriz $\mathbf{A}$, o maior número de linhas linearmente independentes é igual ao maior número de colunas linearmente independentes.*

<!--en:bb6e9dc3-->
**Demonstração.** Seja $r = \operatorname{rank}\mathbf{A}$, e disponha uma base de $\operatorname{col}\mathbf{A}$ nas colunas de uma matriz $m \times r$ $\mathbf{G}$. Como cada coluna de $\mathbf{A}$ é combinação linear das colunas de $\mathbf{G}$, armazenar os coeficientes da coluna $j$ de $\mathbf{A}$ na coluna $j$ de uma matriz $r \times n$ $\mathbf{H}$ fornece a fatoração

<!--en:06c0e30f-->
Agora leia esse mesmo produto por linhas. A linha $i$ de $\mathbf{A}$ é $\sum_k g_{ik}\,(\textrm{row } k \textrm{ of } \mathbf{H})$, de modo que toda linha de $\mathbf{A}$ pertence ao espaço gerado pelas $r$ linhas de $\mathbf{H}$. Assim, o posto linha de $\mathbf{A}$ é no máximo $r$. Repetir o argumento para $\mathbf{A}^\top$, cujas colunas são as linhas de $\mathbf{A}$, mostra que o posto coluna é no máximo o posto linha; logo, os dois devem ser iguais. $\blacksquare$

<!--en:a38c1a44-->
A fatoração $\mathbf{A} = \mathbf{G}\mathbf{H}$ é mais do que um artifício de demonstração. Ela revela que toda matriz de posto $r$ passa sua entrada por um gargalo de largura $r$: $\mathbf{H}$ comprime $\mathbf{x} \in \mathbb{R}^n$ em $r$ números, e $\mathbf{G}$ expande esses $r$ números de volta a $\mathbb{R}^m$. Quando $r$ é muito menor que $m$ e $n$, armazenar $\mathbf{G}$ e $\mathbf{H}$ requer apenas $r(m + n)$ parâmetros em vez de $mn$, ideia central por trás das atualizações de baixo posto da :numref:`subsec_mdl-low-rank-updates`.

<!--en:1e9b5d6d-->
Na prática, encontrar o posto testando subconjuntos de colunas levaria um tempo exponencial. À mão, usa-se eliminação gaussiana (que este capítulo não aborda). Bibliotecas numéricas como `np.linalg.matrix_rank`, em vez disso, contam quantos *valores singulares* (:numref:`sec_mdl-svd-low-rank`) superam uma pequena tolerância. Uma tolerância é inevitável porque o posto não é uma função contínua dos elementos da matriz: uma perturbação minúscula pode fazer o posto saltar de deficiente para completo (:numref:`subsec_mdl-det-limits`).

<!--en:ac9be38f-->
### Inversas

<!--en:4a94a451-->
Dada uma saída $\mathbf{A}\mathbf{x}$, quando podemos recuperar com segurança a entrada $\mathbf{x}$? Uma *inversa* de uma matriz quadrada $\mathbf{A}$ é uma matriz $\mathbf{A}^{-1}$ que desfaz $\mathbf{A}$ de ambos os lados:

<!--en:15deea9f-->
de modo que $\mathbf{x} = \mathbf{A}^{-1}(\mathbf{A}\mathbf{x})$ para toda entrada $\mathbf{x}$. Para uma matriz $2 \times 2$ de elementos $p, q, r, s$ satisfazendo $ps - qr \neq 0$, existe uma fórmula explícita:

<!--en:cd540cf2-->
Uma multiplicação rápida confirma isso: multiplicar $\left(\begin{smallmatrix}s & -q\\ -r & p\end{smallmatrix}\right)$ por $\mathbf{A}$ em qualquer ordem produz $(ps - qr)\,\mathbf{I}$, e dividir por $ps - qr$ deixa $\mathbf{I}$. A condição $ps - qr \neq 0$ não pode ser descartada. Se $ps - qr = 0$, esse produto é a matriz nula; multiplicar ambos os lados por uma inversa hipotética $\mathbf{A}^{-1}$ forçaria $\left(\begin{smallmatrix}s & -q\\ -r & p\end{smallmatrix}\right) =
\mathbf{0}$ e, portanto, $\mathbf{A} = \mathbf{0}$, que evidentemente não tem inversa. Reencontraremos a grandeza $ps - qr$ como área com sinal na :numref:`subsec_mdl-parallelogram-area`. Para nossa matriz recorrente, $ps - qr = 3 + 2 = 5$, logo

<!--en:dae5ae27-->
De fato, $\mathbf{A}^{-1}$ inverte o exemplo resolvido da :numref:`subsec_mdl-column-view`.

<!--en:6affe084-->
Sempre que uma inversa existe, ela é única. Melhor ainda, qualquer inversa à esquerda e qualquer inversa à direita de uma mesma matriz precisam coincidir: se $\mathbf{L}\mathbf{A} = \mathbf{I}$ e $\mathbf{A}\mathbf{X} = \mathbf{I}$, então, por associatividade,

<!--en:5f4903b1-->
Quando existe inversa em geral? Para uma matriz quadrada, a resposta requer apenas o espaço nulo e o teorema do posto-nulidade, e o restante deste capítulo apoia-se nesse resultado mais do que em qualquer outro desta seção.

<!--en:4dbfadfc-->
**Proposição (matrizes invertíveis).** *Para uma matriz $n \times n$ $\mathbf{A}$, as seguintes afirmações são equivalentes:*
(i) *$\mathbf{A}$ é invertível;*
(ii) *as colunas de $\mathbf{A}$ são linearmente independentes;*
(iii) *$\ker\mathbf{A} = \{\mathbf{0}\}$;*
(iv) *$\operatorname{rank}\mathbf{A} = n$.*

<!--en:080621ee-->
**Demonstração.** As afirmações (ii) e (iii) são equivalentes pelo fato 2 da :numref:`subsec_mdl-column-null-space`, e (iii) e (iv) são equivalentes pelo teorema do posto-nulidade. Se $\mathbf{A}$ é invertível e $\mathbf{A}\mathbf{x} =
\mathbf{0}$, multiplicar à esquerda por $\mathbf{A}^{-1}$ fornece $\mathbf{x} = \mathbf{A}^{-1}\mathbf{A}\mathbf{x} = \mathbf{0}$, de modo que (i) implica (iii).

<!--en:57fd92da-->
A recíproca dá mais trabalho porque precisamos de fato construir a inversa. Por (iv), o espaço coluna é um subespaço $n$-dimensional de $\mathbb{R}^n$, que precisa ser todo o $\mathbb{R}^n$: acrescentar qualquer vetor externo a uma base de $\operatorname{col}\mathbf{A}$ produziria $n + 1$ vetores linearmente independentes em $\mathbb{R}^n$, o que é impossível. Assim, todo vetor alvo em $\mathbb{R}^n$ é alcançado. Por (iii) e pelo fato 3, nunca duas entradas são levadas na mesma saída. Podemos, portanto, definir a coluna $j$ de uma matriz $\mathbf{X}$ como a única solução de $\mathbf{A}\mathbf{x} =
\mathbf{e}_j$. Por construção, $\mathbf{A}\mathbf{X} = \mathbf{I}$. Para ver que $\mathbf{X}$ também funciona à esquerda, tome qualquer $\mathbf{x} \in
\mathbb{R}^n$: como $\mathbf{A}(\mathbf{X}\mathbf{A}\mathbf{x}) =
(\mathbf{A}\mathbf{X})\mathbf{A}\mathbf{x} = \mathbf{A}\mathbf{x}$ e entradas distintas não colidem, devemos ter $\mathbf{X}\mathbf{A}\mathbf{x} = \mathbf{x}$. Logo, $\mathbf{X}\mathbf{A} = \mathbf{I}$ também vale, e $\mathbf{X} =
\mathbf{A}^{-1}$. $\blacksquare$

<!--en:1a3131cd-->
Isso resolve de imediato a afirmação deixada em aberto na :numref:`subsec_mdl-orthogonal-matrices`. Para uma matriz ortogonal quadrada $\mathbf{Q}$ (satisfazendo $\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}$), se $\mathbf{Q}\mathbf{c} = \mathbf{0}$, então $\mathbf{c} = \mathbf{Q}^\top\mathbf{Q}\mathbf{c} = \mathbf{0}$, logo $\ker\mathbf{Q} = \{\mathbf{0}\}$. Pela proposição, $\mathbf{Q}$ é invertível, sua inversa à esquerda $\mathbf{Q}^\top$ precisa coincidir com $\mathbf{Q}^{-1}$ e, portanto, $\mathbf{Q}\mathbf{Q}^\top = \mathbf{I}$.

<!--en:80f54214-->
Uma matriz quadrada que não possui inversa é chamada de *singular*; $\mathbf{B}$ é nosso exemplo padrão. Matrizes retangulares nunca possuem inversa bilateral. O posto de uma matriz $m \times n$ é no máximo $\min(m, n)$. Quando $m > n$, o espaço coluna tem dimensão no máximo $n < m$, de modo que a transformação não é *sobrejetora*: certos alvos em $\mathbb{R}^m$ jamais são atingidos. Quando $n > m$, o teorema do posto-nulidade força um espaço nulo de dimensão pelo menos $n - m > 0$, de modo que a transformação não é *injetora*: entradas distintas colidem. Inverter uma transformação exige ambas as propriedades, e a beleza da proposição acima está em que, para uma matriz quadrada, qualquer uma das duas garante a outra.

<!--en:80ba2e75-->
### Resolvendo Sistemas Lineares na Prática

<!--en:93ac79a0-->
A inversa matricial é uma ferramenta indispensável na álgebra e nas demonstrações, mas em computação numérica quase nunca a formamos explicitamente. Quando você precisar resolver $\mathbf{A}\mathbf{x} = \mathbf{b}$, use `np.linalg.solve(A, b)` em vez de `np.linalg.inv(A) @ b`.

<!--en:afc834f5-->
Há duas razões principais: velocidade e acurácia. Primeiro, `solve` fatora $\mathbf{A}$ uma única vez em matrizes triangulares (uma *fatoração LU*, custando cerca de $n^3/3$ multiplicações e somas) e resolve dois sistemas triangulares rápidos. Formar $\mathbf{A}^{-1}$ explicitamente custa cerca de $n^3$ multiplicações e somas, o triplo do trabalho, antes mesmo de multiplicar por $\mathbf{b}$. Segundo, `solve` é *retroestável*: sua solução calculada é a solução exata de um sistema levemente perturbado cujos elementos diferem de $\mathbf{A}$ e $\mathbf{b}$ apenas na escala do arredondamento de ponto flutuante. Consequentemente, seu resíduo $\|\mathbf{A}\mathbf{x} - \mathbf{b}\|$ permanece na ordem da precisão de máquina vezes $\|\mathbf{A}\|\,\|\mathbf{x}\|$ (usando a norma espectral da :numref:`subsec_lin-algebra-norms`). Calcular `inv(A) @ b` não traz tal garantia; seu resíduo pode ser maior por um fator de até o *número de condicionamento* $\kappa(\mathbf{A})$, que mede quão próxima $\mathbf{A}$ está de ser singular (:numref:`subsec_mdl-condition-number`).

<!--en:e22b1ab1-->
Quão perto uma matriz está da singularidade é uma propriedade do próprio problema, e não do algoritmo. Em precisão dupla (cerca de dezesseis dígitos decimais), ambos os métodos podem perder até cerca de $\log_{10}\kappa(\mathbf{A})$ dígitos de acurácia na solução $\mathbf{x}$. Essa é uma cota de pior caso, e não uma previsão exata para um lado direito específico; vejamos, então, quão perto um exemplo notório chega dela. A *matriz de Hilbert*, de elementos $h_{ij} = 1/(i + j - 1)$, é um caso de teste clássico de matriz quase singular. Tomamos $\mathbf{x}_{\textrm{true}} = \mathbf{1}$, formamos $\mathbf{b} = \mathbf{H}\mathbf{1}$ para a matriz de Hilbert $10 \times 10$ $\mathbf{H}$ e tentamos recuperar $\mathbf{x}$ das duas maneiras.

<!--en:38fe2c05-->
O número de condicionamento é $\kappa(\mathbf{H}) \approx 1.6 \cdot 10^{13}$, alertando-nos de que até treze dígitos podem desaparecer. Como prometido, `solve` mantém seu resíduo próximo da precisão de máquina, enquanto `inv` sofre um resíduo cerca de onze ordens de grandeza maior, bem em linha com o fator $\kappa$. Repare, porém, que um resíduo minúsculo não garante uma solução acurada. Ambos os caminhos perdem doze ou mais dos dezesseis dígitos, aproximando-se da cota de pior caso, com `inv` ainda pior por mais de uma ordem de grandeza.

<!--en:54f467c6-->
Matrizes esparsas acrescentam uma terceira razão decisiva para jamais inverter. Uma matriz de um milhão por um milhão com apenas cinco milhões de elementos não nulos cabe confortavelmente na memória, ao passo que sua inversa é tipicamente toda densa, exigindo cerca de $10^{12}$ elementos.

<!--en:9bb07281-->
## O Determinante

<!--en:5ebbc395-->
### Área de um Paralelogramo

<!--en:f15aecbb-->
Por qual fator uma matriz reescala áreas? Volte à :numref:`fig_mdl-la-linear-map`: nossa matriz recorrente $\mathbf{A}$ envia o quadrado unitário (arestas $\mathbf{e}_1$ e $\mathbf{e}_2$, área $1$) no paralelogramo de arestas $\mathbf{a}_1 = (1, -1)$ e $\mathbf{a}_2 = (2, 3)$ e vértices $(0, 0)$, $(1, -1)$, $(3, 2)$ e $(2, 3)$. Esse paralelogramo encaixa-se exatamente dentro da caixa delimitadora $[0, 3] \times [-1, 3]$ de área $12$. A parte não utilizada da caixa consiste em quatro triângulos retângulos de catetos $1$ e $1$, $2$ e $3$, $1$ e $1$, e $2$ e $3$, cujas áreas somam $\tfrac12 + 3 + \tfrac12 + 3 = 7$. Subtraindo, resta uma área de $12 - 7 = 5$ (:numref:`fig_mdl-la-parallelogram-area`, painel (a)). A matriz $\mathbf{A}$ multiplica a área do quadrado unitário por $5$.

<!--en:129271ae-->
![A imagem do quadrado unitário sob $\mathbf{A}$ tem área $5$. (a) Método da caixa delimitadora: a caixa $[0, 3] \times [-1, 3]$ de área $12$ menos quatro triângulos retângulos de área total $7$. (b) Base vezes altura: a base $\mathbf{a}_1 = (1, -1)$ tem comprimento $\sqrt{2}$, a normal unitária $\mathbf{n} = (1, 1)/\sqrt{2}$ é perpendicular a ela, e a altura de $\mathbf{a}_2 = (2, 3)$ acima da reta da base é $\mathbf{a}_2\cdot\mathbf{n} = 5/\sqrt{2}$.](../img/mdl-la-parallelogram-area.svg)

<!--en:c6b28fb4-->
Recortar triângulos funciona para uma figura, mas cada nova disposição de vértices exigiria um novo diagrama. Base vezes altura resolve todos os casos de uma só vez. Sejam $\mathbf{u} = (p, r)$ e $\mathbf{w} = (q, s)$ as arestas do paralelogramo, isto é, as duas colunas de uma matriz $2 \times 2$ geral. Sua base tem comprimento $\|\mathbf{u}\|$. Girar $\mathbf{u}$ no sentido anti-horário por $90^\circ$ fornece $\mathbf{R}_{90}\mathbf{u} = (-r, p)$, de modo que

<!--en:a641a54d-->
é um vetor unitário perpendicular à base. Pela :numref:`sec_mdl-geometry-linear-algebraic-ops`, a componente com sinal de $\mathbf{w}$ ao longo de um vetor unitário $\mathbf{n}$ é o produto escalar $\mathbf{w}\cdot\mathbf{n}$. Geometricamente, trata-se da altura do paralelogramo acima de sua base, dotada de sinal: positiva quando $\mathbf{w}$ está no lado anti-horário de $\mathbf{u}$, e negativa quando está no lado horário. Multiplicar a base pela altura com sinal fornece

<!--en:1922899e-->
Convenientemente, os comprimentos $\|\mathbf{u}\|$ se cancelam, deixando um polinômio limpo nos quatro elementos da matriz sem necessidade de separar casos de sinal. Para nossa matriz recorrente, $\|\mathbf{u}\| = \sqrt{2}$, $\mathbf{n} = (1, 1)/\sqrt{2}$ e $\mathbf{w}\cdot\mathbf{n} = 5/\sqrt{2}$, dando área com sinal igual a $5$ (painel (b)), positiva porque $\mathbf{a}_2$ está no sentido anti-horário a partir de $\mathbf{a}_1$.

<!--en:de3a2cca-->
Definimos o *determinante* de uma matriz $2 \times 2$ como essa área com sinal da imagem do quadrado unitário:

<!--en:0d456609-->
Sua magnitude $|\det\mathbf{A}|$ é o fator pelo qual a transformação reescala áreas, e seu sinal registra se as imagens de $\mathbf{e}_1$ e $\mathbf{e}_2$ preservam sua orientação anti-horária. Para $\mathbf{A}$, obtemos $1 \cdot 3 - 2 \cdot (-1) = 5$. Trocar as duas colunas de $\mathbf{A}$ produz $\left(\begin{smallmatrix}2 & 1\\ 3 & -1\end{smallmatrix}\right)$, que gera exatamente o mesmo paralelogramo com suas arestas listadas na ordem inversa, e seu determinante inverte o sinal para $-2 - 3 = -5$. Para a matriz singular $\mathbf{B}$, obtemos $2 \cdot 2 - 1 \cdot 4 = 0$: o quadrado unitário achata-se sobre o segmento de reta de $\mathbf{0}$ até $(3, 6)$, que tem área zero.

<!--en:848ef966-->
A :numref:`fig_mdl-la-determinant` contrasta os três regimes: um determinante positivo preserva a orientação, um determinante negativo a inverte e um determinante nulo colapsa o quadrado.

<!--en:4a9f4d35-->
![O determinante como área com sinal para nossos três exemplos $2 \times 2$. O quadrado unitário (tracejado) é levado na região gerada pelas colunas. (a) $\mathbf{A}$, com determinante $5$: as colunas mantêm sua ordem anti-horária (seta curva). (b) $\mathbf{A}$ com suas colunas trocadas, determinante $-5$: o mesmo paralelogramo com orientação invertida. (c) $\mathbf{B}$, determinante $0$: o quadrado colapsa sobre um segmento da reta $y = 2x$. O painel (c) está desenhado à metade da escala de (a) e (b).](../img/mdl-la-determinant.svg)

<!--en:17e36f2d-->
Base vezes altura resolve o plano. Para passar a $n$ dimensões, precisamos do volume com sinal de uma caixa $n$-dimensional.

<!--en:19deaac8-->
### O Determinante em Geral

<!--en:50bf9252-->
Como definir o volume com sinal da caixa gerada por $n$ colunas em $\mathbb{R}^n$? Em vez de tentar calcular volumes em alta dimensão fatiando figuras, seguimos um caminho mais limpo: escrevemos as três propriedades geométricas que qualquer volume com sinal deve satisfazer e deixamos que essas propriedades determinem a fórmula de maneira única. Visto como função das colunas $\mathbf{a}_1, \ldots, \mathbf{a}_n$ de uma matriz $n \times n$, o determinante é:

<!--en:01dbaee4-->
1. **Multilinear**: linear em cada coluna separadamente enquanto as demais colunas são mantidas fixas. (Reescalonar uma aresta de uma caixa reescala seu volume pelo mesmo fator; escrever uma aresta como soma decompõe o volume de forma correspondente.)

<!--en:e03a4d28-->
2. **Alternado**: igual a zero sempre que duas colunas forem idênticas. (Quando duas arestas coincidem, a caixa colapsa em uma fatia de dimensão menor e volume zero.)

<!--en:956b805b-->
3. **Normalizado**: $\det \mathbf{I} = 1$. (O cubo unitário tem volume $1$.)

<!--en:b6e0b864-->
Confira que nossa fórmula $2 \times 2$, $ps - qr$, satisfaz as três propriedades: é linear em $(p, r)$ e em $(q, s)$, anula-se sempre que $(p, r) = (q, s)$ e vale $1$ em $\mathbf{I}$. Duas consequências poderosas decorrem imediatamente apenas desses três axiomas: uma regra para troca de colunas e uma fórmula explícita provando que no máximo uma função pode satisfazer os três.

<!--en:e81896dc-->
Primeiro, **trocar quaisquer duas colunas inverte o sinal do determinante**. Para ver por quê, coloque $\mathbf{u} + \mathbf{w}$ em duas posições de coluna e expanda usando multilinearidade:

<!--en:fb1d0fad-->
O lado esquerdo, o primeiro termo e o último termo têm todos duas colunas idênticas, logo se anulam pela propriedade alternada. O que resta é

<!--en:1985a9c6-->
Trocar duas arestas da caixa inverte sua orientação, exatamente como vimos no painel (b) da :numref:`fig_mdl-la-determinant`.

<!--en:d0745cfc-->
Segundo, as três propriedades determinam completamente uma fórmula. Expanda cada coluna na base canônica como $\mathbf{a}_j = \sum_i a_{ij}\,\mathbf{e}_i$ e aplique a multilinearidade coluna por coluna. Isso transforma $\det\mathbf{A}$ em uma grande soma de termos $a_{i_1 1} a_{i_2 2} \cdots a_{i_n n}\, \det(\mathbf{e}_{i_1}, \ldots,
\mathbf{e}_{i_n})$, um para cada escolha de um índice de linha $i_j$ em cada coluna $j$. Sempre que dois índices de linha escolhidos forem iguais, o termo se anula pela propriedade alternada. Quando todos os $n$ índices de linha são distintos, a lista $\mathbf{e}_{i_1}, \ldots, \mathbf{e}_{i_n}$ é apenas um reordenamento das colunas de $\mathbf{I}$, de modo que trocas sucessivas de colunas reduzem $\det(\mathbf{e}_{i_1}, \ldots, \mathbf{e}_{i_n})$ a $\pm 1$.

<!--en:5410d3d0-->
No caso $2 \times 2$, com colunas $\mathbf{a}_1 = p\,\mathbf{e}_1 +
r\,\mathbf{e}_2$ e $\mathbf{a}_2 = q\,\mathbf{e}_1 + s\,\mathbf{e}_2$, a expansão tem quatro termos. Os dois com vetor da base repetido desaparecem, restando

<!--en:6c7fa41c-->
recuperando a área com sinal que deduzimos à mão. Em geral, $\det\mathbf{A}$ é uma soma com sinal sobre todas as maneiras de escolher um elemento de cada linha e de cada coluna. Escrevendo $\sigma(j)$ para a linha escolhida na coluna $j$, obtemos a *fórmula de permutação*:

<!--en:b9681263-->
em que $\sigma$ percorre todas as $n!$ permutações de $\{1, \ldots, n\}$, e $\operatorname{sgn}(\sigma) = \det(\mathbf{e}_{\sigma(1)}, \ldots,
\mathbf{e}_{\sigma(n)})$ vale $+1$ se $\sigma$ requer um número par de trocas e $-1$ se requer um número ímpar. Como qualquer função que satisfaça os três axiomas precisa coincidir com essa fórmula, pode existir no máximo um determinante.

<!--en:51ea03c0-->
Não demonstramos a existência por completo aqui. O ponto sutil é que $\operatorname{sgn}(\sigma)$ está bem definido (nenhuma permutação pode ser obtida tanto com um número par quanto com um número ímpar de trocas), fato padrão que tomamos de :cite:`Horn.Johnson.2012`. Uma vez estabelecido esse fato de paridade, a fórmula satisfaz os três axiomas: cada termo contém um elemento de cada coluna (fornecendo a multilinearidade), apenas a permutação identidade sobrevive para $\mathbf{I}$ (fornecendo a normalização) e a propriedade alternada decorre do mesmo argumento de paridade (que omitimos).

<!--en:2a8a6a19-->
Repare que a normalização entrou apenas no finalzinho da dedução. Essa observação nos dá uma ferramenta mais afiada que usaremos na próxima subseção: se $f$ for *qualquer* função multilinear e alternada das colunas, aplicam-se a mesma regra de troca e a mesma expansão, transformando cada fator $f(\mathbf{e}_{\sigma(1)}, \ldots, \mathbf{e}_{\sigma(n)})$ em $\operatorname{sgn}(\sigma)\,f(\mathbf{I})$. Consequentemente,

<!--en:4377af8b-->
Em suma, toda função multilinear e alternada das colunas é simplesmente um múltiplo escalar do determinante.

<!--en:17f8019e-->
Para pequenos cálculos à mão, agrupar os termos da :eqref:`eq_mdl-det-permutation` segundo a linha escolhida na coluna $1$ produz a *expansão em cofatores*: cada elemento $a_{i1}$ multiplica o determinante da submatriz $(n-1) \times (n-1)$ obtida ao remover a linha $i$ e a coluna $1$, ponderado pelo sinal alternado $(-1)^{i+1}$. Para a matriz $3 \times 3$

<!--en:651fa5cf-->
expandir pela primeira coluna fornece

<!--en:4d867e72-->
Assim, $\mathbf{M}$ leva o cubo unitário de $\mathbb{R}^3$ em uma caixa de volume $8$.

<!--en:438e7575-->
Para uma matriz triangular, o determinante simplifica-se drasticamente: é apenas o produto dos elementos diagonais. De todas as regras para calcular determinantes, esta é a que vale guardar. Suponha que $\mathbf{U}$ seja triangular superior, de modo que $u_{ij} = 0$ sempre que $i > j$. Na fórmula de permutação, um termo não nulo precisa escolher um elemento de cada coluna, todos em linhas distintas. Na coluna $1$, o único elemento não nulo está na linha $1$. Na coluna $2$, a linha $1$ já foi usada e as linhas $3, \ldots, n$ são zero, forçando-nos a escolher a linha $2$. Prosseguindo pelas colunas, apenas a permutação diagonal sobrevive, e ela requer zero trocas; logo,

<!--en:bffb2d81-->
Repetir o mesmo argumento de trás para frente a partir da coluna $n$ cobre as matrizes triangulares inferiores. Melhor ainda, o argumento estende-se a blocos. Considere uma matriz *triangular superior em blocos* $\left(\begin{smallmatrix}\mathbf{D}_1 & *\\ \mathbf{0} &
\mathbf{D}_2\end{smallmatrix}\right)$ cujos blocos diagonais quadrados $\mathbf{D}_1$ e $\mathbf{D}_2$ não precisam ser eles próprios triangulares. Qualquer termo de permutação não nulo deve escolher seus elementos nas colunas de $\mathbf{D}_1$ a partir das linhas de $\mathbf{D}_1$, pois tudo abaixo é zero. Isso consome todas as linhas de $\mathbf{D}_1$, forçando as colunas restantes a escolher nas linhas de $\mathbf{D}_2$; o bloco fora da diagonal $*$ jamais contribui. Cada permutação sobrevivente decompõe-se em um par de permutações independentes nos dois blocos, seus sinais se multiplicam e a soma fatora-se de forma limpa:

<!--en:3f8d92cb-->
A :numref:`fig_mdl-la-triangular-det` destaca os elementos que sobrevivem em cada caso.

<!--en:b0f5f31c-->
![Elementos que entram no determinante. (a) Em uma matriz triangular superior, os zeros abaixo da diagonal eliminam todas as permutações exceto a diagonal, de modo que o determinante é o produto dos elementos diagonais. (b) Em uma matriz triangular superior em blocos, o bloco nulo confina toda permutação sobrevivente aos blocos diagonais $\mathbf{D}_1$ e $\mathbf{D}_2$. Os elementos marcados com $*$ nunca entram.](../img/mdl-la-triangular-det.svg)

<!--en:fb686b2e-->
Essas duas regras são essenciais no aprendizado de máquina moderno, e não apenas em cálculos manuais. Um fluxo normalizador transforma uma variável aleatória simples por meio de uma rede neural invertível e precisa avaliar o log-determinante da jacobiana da rede a cada passo, pois uma mudança de variáveis divide a densidade de probabilidade pelo fator local de escala de volume (:numref:`subsec_mdl-change-of-variables`). Por isso, os fluxos são projetados de modo que cada camada tenha jacobiana triangular ou triangular em blocos: o log-determinante reduz-se então a uma soma de $n$ logaritmos escalares, evitando as cerca de $n^3/3$ multiplicações e somas exigidas para uma matriz geral.

<!--en:35df33fe-->
Outra simetria útil é que a transposição mantém o determinante inalterado: $\det\mathbf{A}^\top = \det\mathbf{A}$. Na fórmula de permutação para $\mathbf{A}^\top$, cada termo é $\operatorname{sgn}(\sigma)\prod_j a_{j\sigma(j)}$. Fazer $j = \sigma^{-1}(i)$ reescreve o produto como $\prod_i a_{\sigma^{-1}(i)\, i}$, que é o termo de $\mathbf{A}$ correspondente à permutação inversa $\sigma^{-1}$. Como desfazer uma sequência de trocas exige exatamente o mesmo número de trocas, $\operatorname{sgn}(\sigma^{-1}) = \operatorname{sgn}(\sigma)$. As duas somas contêm, portanto, exatamente os mesmos termos, o que significa que toda afirmação sobre as colunas de um determinante vale igualmente para as linhas.

<!--en:d9c2034b-->
Com $n!$ termos, a fórmula de permutação é uma ferramenta estritamente teórica e jamais é usada numericamente além de matrizes minúsculas. As bibliotecas calculam determinantes fatorando a matriz em fatores triangulares (como em `solve`) e multiplicando seus elementos diagonais, ajustando o sinal para eventuais trocas de linhas, ao custo de cerca de $n^3/3$ multiplicações e somas.

<!--en:7bcbc3b1-->
### Multiplicatividade

<!--en:baa6705a-->
Se $\mathbf{B}$ reescala áreas por $\det\mathbf{B}$ e $\mathbf{A}$ as reescala por $\det\mathbf{A}$, então aplicar $\mathbf{B}$ seguida de $\mathbf{A}$ deve reescalar áreas pelo produto dos dois fatores. Verifiquemos dois exemplos. Para nossa matriz recorrente, $\mathbf{A}^2 =
\left(\begin{smallmatrix}-1 & 8\\ -4 & 7\end{smallmatrix}\right)$, que tem $\det\mathbf{A}^2 = -7 + 32 = 25 = 5^2$. Para a composta da :numref:`subsec_mdl-composition`, $\det(\mathbf{R}_{90}\mathbf{T}) = 0 \cdot
1 - (-1) \cdot 1 = 1$, coincidindo com $\det\mathbf{R}_{90} \cdot \det\mathbf{T} =
1 \cdot 1$.

<!--en:b1af69b0-->
Uma imagem simples de ladrilhamento explica por que isso deve valer em geral. Cubra qualquer região plana com uma grade fina de quadradinhos minúsculos. Como uma transformação linear atua uniformemente por todo o espaço, ela leva cada quadradinho em um paralelogramo cuja área é $|\det\mathbf{A}|$ vezes a do quadrado original. Consequentemente, uma transformação linear reescala a área de *qualquer* figura por $|\det\mathbf{A}|$. Aplicar $\mathbf{B}$ a uma região de área $V$ produz área $|\det\mathbf{B}|\,V$, e aplicar $\mathbf{A}$ em seguida a reescala para $|\det\mathbf{A}|\,|\det\mathbf{B}|\,V$. Como a composta $\mathbf{A}\mathbf{B}$ é ela própria uma única transformação linear, seu fator de escala precisa ser esse produto. Usando a caracterização da :numref:`subsec_mdl-determinant-general`, podemos transformar essa intuição em uma demonstração de três linhas que também dá conta dos sinais.

<!--en:d7840a6a-->
**Proposição (multiplicatividade do determinante).** *Para matrizes quadradas $\mathbf{A}$ e $\mathbf{B}$ do mesmo tamanho,*

<!--en:4f47ae0f-->
**Demonstração.** Fixe $\mathbf{A}$ e trate $D(\mathbf{B}) = \det(\mathbf{A}\mathbf{B})$ como função das colunas de $\mathbf{B}$. Pela :numref:`subsec_mdl-composition`, a coluna $j$ de $\mathbf{A}\mathbf{B}$ é $\mathbf{A}\mathbf{b}_j$. Como $\mathbf{A}$ é linear e $\det$ é multilinear, $D$ é multilinear nas colunas de $\mathbf{B}$. Se duas colunas de $\mathbf{B}$ coincidem, as colunas correspondentes de $\mathbf{A}\mathbf{B}$ também coincidem, logo $D(\mathbf{B}) = 0$ e $D$ é alternada. Toda função multilinear e alternada das colunas é um múltiplo escalar do determinante (:numref:`subsec_mdl-determinant-general`), o que fornece

<!--en:1260df23-->
Quatro consequências da :eqref:`eq_mdl-det-multiplicative` reaparecem repetidamente ao longo do restante deste capítulo:

<!--en:7f4c4709-->
1. *Determinantes comutam mesmo quando as matrizes não comutam.* Como determinantes são escalares comuns, $\det(\mathbf{A}\mathbf{B}) =
   \det\mathbf{A}\,\det\mathbf{B} = \det\mathbf{B}\,\det\mathbf{A} =
   \det(\mathbf{B}\mathbf{A})$. Para nossa rotação e nosso cisalhamento, $\mathbf{R}_{90}\mathbf{T} \neq \mathbf{T}\mathbf{R}_{90}$, mas ambos os produtos têm determinante $1$.

<!--en:9a085680-->
2. *Invariância por semelhança.* Para qualquer matriz invertível $\mathbf{V}$, aplicar a consequência 1 aos fatores $\mathbf{V}\mathbf{A}$ e $\mathbf{V}^{-1}$ fornece $\det(\mathbf{V}\mathbf{A}\mathbf{V}^{-1}) =
   \det(\mathbf{V}^{-1}\mathbf{V}\mathbf{A}) = \det\mathbf{A}$. A matriz $\mathbf{V}\mathbf{A}\mathbf{V}^{-1}$ é simplesmente a transformação $\mathbf{A}$ escrita no sistema de coordenadas cujos eixos são as colunas de $\mathbf{V}^{-1}$, e mudar de coordenadas não pode alterar o fator de escala de volume.

<!--en:b785ed27-->
3. *Inversas.* Se $\mathbf{A}$ é invertível, tomar $\mathbf{B} =
   \mathbf{A}^{-1}$ produz $\det\mathbf{A}\,\det\mathbf{A}^{-1} =
   \det\mathbf{I} = 1$. Portanto, toda matriz invertível satisfaz $\det\mathbf{A} \neq 0$ e $\det\mathbf{A}^{-1} = 1/\det\mathbf{A}$ (para nossa matriz recorrente, $1/5 = 0.2$).

<!--en:e90cc334-->
4. *Matrizes ortogonais.* Combinar a multiplicatividade com $\det\mathbf{Q}^\top = \det\mathbf{Q}$ em $\mathbf{Q}^\top\mathbf{Q} =
   \mathbf{I}$ fornece

   $$
   \det(\mathbf{Q})^2 = \det(\mathbf{Q}^\top)\det(\mathbf{Q})
    = \det(\mathbf{Q}^\top\mathbf{Q}) = \det(\mathbf{I}) = 1,
   $$

   logo $\det\mathbf{Q} = \pm 1$. Movimentos rígidos nunca alteram o volume, e o sinal distingue rotações que preservam a orientação ($\det = +1$) de reflexões que invertem a orientação ($\det = -1$) no plano (:numref:`subsec_mdl-orthogonal-matrices`).

<!--en:12aa97d1-->
### Invertibilidade e o Determinante

<!--en:d5dc1dea-->
O determinante acrescenta uma quinta condição equivalente ao teorema da invertibilidade da :numref:`subsec_mdl-inverses`, sendo a única expressa como um único número. Em duas dimensões, a equivalência é imediata: a área com sinal $ps - qr$ anula-se se e somente se as duas colunas estiverem sobre uma mesma reta pela origem (ou uma delas for $\mathbf{0}$), isto é, se e somente se as colunas forem linearmente dependentes. O mesmo vale em qualquer dimensão.

<!--en:e980c79b-->
**Proposição (invertibilidade e o determinante).** *Uma matriz $n \times n$ $\mathbf{A}$ é invertível se e somente se $\det\mathbf{A} \neq 0$. Equivalentemente, $\det\mathbf{A} = 0$ se e somente se as colunas de $\mathbf{A}$ são linearmente dependentes.*

<!--en:b77b5779-->
**Demonstração.** Se $\mathbf{A}$ é invertível, então $\det\mathbf{A}\,\det\mathbf{A}^{-1} = 1$ pela consequência 3 da multiplicatividade, logo $\det\mathbf{A} \neq 0$. Reciprocamente, suponha que $\mathbf{A}$ não seja invertível. Pela proposição na :numref:`subsec_mdl-inverses`, suas colunas são linearmente dependentes, de modo que alguma coluna é combinação das demais: $\mathbf{a}_j = \sum_{i \neq j} c_i\mathbf{a}_i$. Expandir a coluna $j$ por multilinearidade fornece $\det\mathbf{A} = \sum_{i \neq j} c_i\det(\ldots, \mathbf{a}_i, \ldots)$, em que $\mathbf{a}_i$ aparece agora tanto na posição $i$ quanto na posição $j$. Cada termo possui duas colunas idênticas e, portanto, se anula pela propriedade alternada. $\blacksquare$

<!--en:b934f937-->
Para nossa matriz recorrente, $\det\mathbf{A} = 5 \neq 0$ certifica a invertibilidade; para $\mathbf{B}$, $\det\mathbf{B} = 0$ confirma a singularidade. Tenha em mente, porém, o que esse teorema *não* promete: um determinante não nulo garante que $\mathbf{A}^{-1}$ existe matematicamente, mas não que seja seguro calculá-la numericamente (:numref:`subsec_mdl-det-limits`).

<!--en:66d12e21-->
### Matrizes em Blocos e Atualizações de Baixo Posto

<!--en:b05022a0-->
Muitas vezes já conhecemos a inversa de uma parte de uma matriz: de um bloco, ou da matriz como ela era antes de uma pequena alteração. Podemos reaproveitá-la? A resposta vem de um único passo de eliminação, executado sobre blocos em vez de números. Particione uma matriz quadrada $\mathbf{M}$ em quatro blocos $\mathbf{M}_{11}$, $\mathbf{M}_{12}$, $\mathbf{M}_{21}$ e $\mathbf{M}_{22}$, com $\mathbf{M}_{11}$ quadrada e invertível. Subtrair $\mathbf{M}_{21}\mathbf{M}_{11}^{-1}$ vezes a primeira linha de blocos da segunda zera o bloco inferior esquerdo, e o mesmo passo nas colunas zera o bloco superior direito. Escrito como produto, isso fica

<!--en:bdd5a9e5-->
como confirma a multiplicação dos três fatores. A matriz $\mathbf{S}$ é o *complemento de Schur* de $\mathbf{M}_{11}$: é o que sobra de $\mathbf{M}_{22}$ depois que o primeiro bloco foi eliminado. Para nossa matriz recorrente com blocos $1 \times 1$, $\mathbf{S} = 3 - (-1) \cdot 1^{-1} \cdot 2
= 5$.

<!--en:8ef1edc6-->
Ambos os fatores externos são triangulares com uns na diagonal, logo cada um tem determinante $1$. A multiplicatividade e a regra de blocos fornecem então $\det\mathbf{M} = \det\mathbf{M}_{11}\,\det\mathbf{S}$ (no exemplo, $1 \cdot 5$), e $\mathbf{M}$ é invertível se e somente se $\mathbf{S}$ o for. Um fator externo é invertido trocando o sinal de seu bloco fora da diagonal. Inverter os três fatores na ordem reversa fornece, portanto,

<!--en:a6773a5a-->
O bloco inferior direito de $\mathbf{M}^{-1}$ é simplesmente $\mathbf{S}^{-1}$, e o bloco superior esquerdo é $\mathbf{M}_{11}^{-1} +
\mathbf{M}_{11}^{-1}\mathbf{M}_{12}\mathbf{S}^{-1}\mathbf{M}_{21}\mathbf{M}_{11}^{-1}$. Nada nos obriga, contudo, a começar pelo canto superior esquerdo. Eliminar $\mathbf{M}_{22}$ primeiro troca os papéis dos blocos, e o bloco superior esquerdo de $\mathbf{M}^{-1}$ surge então como a inversa do outro complemento de Schur, $\mathbf{M}_{11} -
\mathbf{M}_{12}\mathbf{M}_{22}^{-1}\mathbf{M}_{21}$. Essa matriz reaparece como a covariância condicional de uma gaussiana na :numref:`subsec_mdl-mvn-conditioning`.

<!--en:6a979864-->
As duas expressões para o bloco superior esquerdo precisam coincidir, e isso é surpreendentemente útil. Suponha que conheçamos $\mathbf{A}^{-1}$ para uma matriz $n \times n$ $\mathbf{A}$, e que $\mathbf{A}$ sofra em seguida uma alteração por uma matriz de posto $k$, que escrevemos como $\mathbf{U}\mathbf{W}^\top$ com $\mathbf{U}, \mathbf{W} \in \mathbb{R}^{n \times k}$. Escolha os blocos $\mathbf{M}_{11} = \mathbf{A}$, $\mathbf{M}_{12} = -\mathbf{U}$, $\mathbf{M}_{21} = \mathbf{W}^\top$ e $\mathbf{M}_{22} = \mathbf{I}_k$. Um complemento de Schur é então $\mathbf{A} + \mathbf{U}\mathbf{W}^\top$, e o outro é a matriz $k \times k$ $\mathbf{I}_k +
\mathbf{W}^\top\mathbf{A}^{-1}\mathbf{U}$. Igualar os dois blocos superiores esquerdos fornece a *identidade de Woodbury*

<!--en:adcadb91-->
Uma alteração de posto $k$ em uma matriz altera sua inversa por uma matriz de posto no máximo $k$, e encontrar essa alteração requer apenas uma inversa $k \times k$. Com $\mathbf{A}^{-1}$ em mãos, a atualização custa da ordem de $n^2k$ multiplicações e somas em vez das $n^3$ de uma nova inversão do zero. Quando $\mathbf{A}$ é diagonal, resolver um sistema com $\mathbf{A} + \mathbf{U}\mathbf{W}^\top$ custa apenas da ordem de $nk^2$. As duas eliminações também fornecem duas expressões para $\det\mathbf{M}$ e, portanto, $\det(\mathbf{A} + \mathbf{U}\mathbf{W}^\top)
= \det\mathbf{A}\,\det(\mathbf{I}_k +
\mathbf{W}^\top\mathbf{A}^{-1}\mathbf{U})$. Para $k = 1$, a inversa interna reduz-se a uma divisão, e a identidade é conhecida como *fórmula de Sherman–Morrison*:

<!--en:303f7d9e-->
Essa fórmula explica por que um ajuste de mínimos quadrados pode absorver ou descartar um exemplo por vez: cada exemplo altera $\mathbf{X}^\top\mathbf{X}$ por um termo de posto um. O Exercício :exref:`ex_mdl-geometry-linear-algebraic-ops-det-rank-one-update` aplica tanto o determinante quanto a inversa a um fluxo normalizador.

<!--en:0d8038f6-->
### Limites do Determinante

<!--en:2e9891f6-->
Saber que $\det\mathbf{A} \neq 0$ nos diz que uma matriz pode ser invertida, mas não diz nada sobre quão *próxima* ela está de colapsar o espaço, nem ao longo de quais direções. Dois exemplos contundentes mostram isso a partir de extremos opostos. Primeiro, a identidade reescalonada $0.1\,\mathbf{I}_{400}$ é tão bem comportada quanto uma matriz pode ser, com inversa $10\,\mathbf{I}_{400}$, mas seu determinante $10^{-400}$ é tão minúsculo que sofre underflow abaixo do menor número positivo de ponto flutuante em precisão dupla. Segundo, o cisalhamento extremo $\left(\begin{smallmatrix}1 & 10^8\\ 0 & 1\end{smallmatrix}\right)$ tem determinante $1$, mas alterar seu elemento inferior esquerdo por apenas $10^{-8}$ o torna singular (Exercício :exref:`ex_mdl-geometry-linear-algebraic-ops-det-near-singular`).

<!--en:ee7d19fe-->
Abaixo, calculamos ambos os determinantes (usando `slogdet` para o primeiro a fim de obter seu sinal e sua log-magnitude com segurança), juntamente com os valores singulares do cisalhamento. Antes de executar a célula, tente adivinhar qual posto o NumPy informará para o cisalhamento *inalterado*.

<!--en:7f5e9e4c-->
Como esperado, `det` em $0.1\,\mathbf{I}_{400}$ sofre underflow para `0.0`, enquanto `slogdet` calcula $400 \ln 0.1 \approx -921.03$ sem dificuldade. O cisalhamento inalterado tem determinante $1$, e o cisalhamento perturbado tem determinante $0$ a menos de arredondamento, mas `matrix_rank` informa posto $1$ para *ambos*. Em aritmética exata, o cisalhamento inalterado tem posto $2$, porém seus dois valores singulares são da ordem de $10^8$ e $10^{-8}$. O NumPy trata qualquer valor singular como zero assim que ele cai abaixo do maior valor singular multiplicado pelo tamanho da matriz e pela precisão de máquina, aqui $10^8 \cdot 2 \cdot 2.2 \cdot 10^{-16} \approx 4 \cdot
10^{-8}$. Mesmo que os elementos do cisalhamento estejam armazenados de forma exata, a aritmética de ponto flutuante com números da ordem de $10^8$ introduz erros de arredondamento em torno de $10^{-8}$, de modo que numericamente o cisalhamento é indistinguível de uma matriz singular.

<!--en:9b1a240e-->
Um único número simplesmente não consegue capturar como uma matriz estica e comprime o espaço ao longo de diferentes direções. Para enxergar essas direções, precisamos de autovalores e valores singulares. Para nossa matriz recorrente $\mathbf{A}$, os autovalores são $2 \pm i$, cujo produto é $5 = \det\mathbf{A}$ (:numref:`sec_mdl-eigendecompositions`), e os valores singulares são aproximadamente $3.618$ e $1.382$, cujo produto é $5 = |\det\mathbf{A}|$ (:numref:`sec_mdl-svd-low-rank`). De fato, para toda matriz quadrada, o determinante é o produto de seus autovalores (contados com multiplicidade, incluindo pares complexos), e $|\det\mathbf{A}|$ é o produto de seus valores singulares. É a *razão* entre o maior e o menor valor singular, e não o determinante, que mede quão próxima uma matriz está de colapsar o espaço, e encontrar esses fatores direcionais é nossa próxima tarefa.

<!--en:30ac03ff-->
## Resumo

<!--en:fe527adf-->
Uma matriz é uma transformação linear inteiramente determinada por suas colunas, que registram onde vão parar os eixos coordenados canônicos, e a multiplicação matricial é simplesmente a composição de transformações lineares lida da direita para a esquerda. A notação de Einstein e `einsum` unificam produtos escalares, produtos matriciais, traços e contrações tensoriais em múltiplos eixos, como a atenção de transformers, sob uma única regra de índices.

<!--en:65a75cea-->
Toda matriz $m \times n$ define um espaço coluna de saídas alcançáveis e um espaço nulo de entradas enviadas em zero, ligados pelo teorema do posto-nulidade $\operatorname{rank}\mathbf{A} + \dim\ker\mathbf{A} = n$: uma camada $256 \times 784$ necessariamente apaga pelo menos $528$ dimensões de entrada. Para uma matriz quadrada, ter colunas independentes, espaço nulo trivial, posto completo, determinante não nulo e inversa são condições equivalentes. O determinante mede o fator com sinal pelo qual uma transformação reescala volumes; ele se multiplica sob composição e coincide com o produto dos elementos diagonais para qualquer matriz triangular. Um passo de eliminação em blocos produz o complemento de Schur, que fornece o determinante e a inversa de uma matriz em blocos e, por meio da identidade de Woodbury, a inversa de uma matriz após uma alteração de baixo posto. Ainda assim, embora um determinante não nulo garanta que a inversa existe, ele não nos diz quão próxima uma matriz está da singularidade — pergunta que conduz diretamente aos autovalores e valores singulares.

<!--en:2294243a-->
## Exercícios

<!--en:ef3b01db-->
1. **Transformações que preservam ângulos.** Rotacionar todo vetor de embedding pela mesma matriz ortogonal mantém todas as similaridades de cosseno inalteradas. Este problema encontra todas as transformações lineares com essa propriedade.
    1. Encontre a condição sobre as colunas de uma matriz quadrada $\mathbf{A}$ sob a qual $\mathbf{A}\mathbf{e}_1$ e $\mathbf{A}\mathbf{e}_2$ são ortogonais. Mostre que $\mathbf{A} = \operatorname{diag}(1, 10)$ a satisfaz, mas altera o ângulo entre $(1, 1)$ e $(1, -1)$.
    1. Suponha que uma matriz invertível $\mathbf{A}$ preserve o ângulo entre todo par de vetores não nulos. Aplique isso aos pares $\mathbf{e}_i, \mathbf{e}_j$ e $\mathbf{e}_i + \mathbf{e}_j, \mathbf{e}_i - \mathbf{e}_j$ para $i \neq j$ a fim de mostrar que $\mathbf{A}^\top\mathbf{A} = c^2\mathbf{I}$ para algum $c > 0$, de modo que $\mathbf{A} = c\mathbf{Q}$ com $\mathbf{Q}$ ortogonal. Reciprocamente, mostre que toda matriz desse tipo preserva todas as similaridades de cosseno.
    1. Suponha, em vez disso, que $\|\mathbf{A}\mathbf{x}\| = \|\mathbf{x}\|$ para todo $\mathbf{x}$. Expanda $\|\mathbf{x} + \mathbf{y}\|^2$ e $\|\mathbf{x} - \mathbf{y}\|^2$ para mostrar que $\mathbf{A}$ preserva todo produto escalar e conclua que $\mathbf{A}$ é ortogonal.
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-angle-preserving`

<!--en:a04e760e-->
1. **Posto de um produto.** Um autoencoder linear passa uma entrada $d$-dimensional por uma camada oculta de largura $k < d$, $\mathbf{x} \mapsto \mathbf{W}_2\mathbf{W}_1\mathbf{x}$, com $\mathbf{W}_1 \in \mathbb{R}^{k \times d}$ e $\mathbf{W}_2 \in \mathbb{R}^{d \times k}$.
    1. Sejam $\mathbf{A}$ uma matriz $m \times n$ e $\mathbf{B}$ uma matriz $n \times p$. Mostre que o espaço coluna de $\mathbf{A}\mathbf{B}$ está contido no espaço coluna de $\mathbf{A}$, e que o espaço nulo de $\mathbf{B}$ está contido no espaço nulo de $\mathbf{A}\mathbf{B}$. Use o primeiro fato, e o teorema do posto-nulidade com o segundo, para provar $\operatorname{rank}(\mathbf{A}\mathbf{B}) \le
       \min(\operatorname{rank}\mathbf{A}, \operatorname{rank}\mathbf{B})$.
    1. Conclua que $\mathbf{W}_2\mathbf{W}_1$ tem posto no máximo $k$. Qual é a menor dimensão possível de seu espaço nulo? Qual é a maior dimensão de um subespaço sobre o qual o autoencoder reconstrói exatamente toda entrada?
    1. Construa uma matriz $2 \times 3$ e uma matriz $3 \times 2$, ambas de posto dois, cujo produto $2 \times 2$ tenha posto um.
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-rank-of-product`

<!--en:7cb82b50-->
1. **Matrizes que comutam com uma rotação.** Produtos matriciais não comutam em geral. Este problema encontra as exceções para $\mathbf{R}_{90}$.
    1. Encontre todas as matrizes $2 \times 2$ $\mathbf{X}$ com $\mathbf{X}\mathbf{R}_{90} = \mathbf{R}_{90}\mathbf{X}$ e mostre que elas são da forma $\left(\begin{smallmatrix}p & -q\\ q & p\end{smallmatrix}\right)
       = p\mathbf{I} + q\mathbf{R}_{90}$.
    1. Usando $\mathbf{R}_{90}^2 = -\mathbf{I}$, mostre que $(p\mathbf{I} + q\mathbf{R}_{90})(r\mathbf{I} + s\mathbf{R}_{90}) =
       (pr - qs)\,\mathbf{I} + (ps + qr)\,\mathbf{R}_{90}$, de modo que essas matrizes se multiplicam como os números complexos $p + qi$.
    1. Para $(p, q) \neq (0, 0)$, mostre que $p\mathbf{I} + q\mathbf{R}_{90} =
       \sqrt{p^2 + q^2}\,\mathbf{R}_\phi$ para o ângulo $\phi$ com $(\cos\phi, \sin\phi) = (p, q)/\sqrt{p^2 + q^2}$, isto é, uma rotação reescalonada. Calcule seu determinante e conclua que ela é invertível a menos que $p = q = 0$.
    1. A matriz recorrente $\mathbf{A}$ comuta com $\mathbf{R}_{90}$? Calcule ambos os produtos.
   :exlabel:`ex_mdl-linear-maps-commute-rotation`

<!--en:05419465-->
1. **Reflexões de Householder.** Sejam $\mathbf{u}$ um vetor unitário em $\mathbb{R}^n$ e $\mathbf{H} = \mathbf{I} - 2\mathbf{u}\mathbf{u}^\top$.
    1. Mostre que $\mathbf{H}$ é simétrica e ortogonal, que $\mathbf{H}\mathbf{u} = -\mathbf{u}$ e que $\mathbf{H}\mathbf{x} =
       \mathbf{x}$ para todo $\mathbf{x}$ perpendicular a $\mathbf{u}$, de modo que $\mathbf{H}$ reflete em torno do hiperplano de normal $\mathbf{u}$.
    1. Escreva $\mathbf{H} = \mathbf{I} - 2\mathbf{P}$ com $\mathbf{P} = \mathbf{u}\mathbf{u}^\top$ e explique a fórmula usando a projeção sobre $\mathbf{u}$ da :numref:`sec_mdl-geometry-linear-algebraic-ops`: o que $\mathbf{x} - 2\mathbf{P}\mathbf{x}$ faz à componente de $\mathbf{x}$ ao longo de $\mathbf{u}$?
    1. Prove $\det\mathbf{H} = -1$. Estenda $\mathbf{u}$ a uma base ortonormal, formando as colunas de uma matriz ortogonal $\mathbf{Q} = [\mathbf{u}\
       \mathbf{q}_2 \cdots \mathbf{q}_n]$, calcule $\mathbf{Q}^\top\mathbf{H}\mathbf{Q}$ e use a multiplicatividade.
    1. Encontre o vetor unitário $\mathbf{u}$ cuja reflexão leva $(3, 4)$ em $(5, 0)$ (dica: $\mathbf{u}$ é paralelo a $(3, 4) - (5, 0)$), escreva $\mathbf{H}$ explicitamente e confira $\det\mathbf{H} = -1$. Reflexões desse tipo, aplicadas coluna por coluna, são o método pelo qual as bibliotecas fatoram uma matriz em um fator ortogonal e um fator triangular.
   :exlabel:`ex_mdl-linear-maps-householder`

<!--en:c1a671fe-->
1. [code] **Determinante e quase singularidade.** Uma matriz quadrada é invertível se e somente se seu determinante é não nulo. Quão bem o tamanho do determinante mede o quão próxima uma matriz está de ser singular?
    1. Use a multilinearidade para provar $\det(c\mathbf{A}) = c^n\det\mathbf{A}$ para uma matriz $n \times n$ $\mathbf{A}$ e um escalar $c$, e verifique a identidade em código para a matriz $\mathbf{M}$ da :eqref:`eq_mdl-det-3x3` com $c = 2$.
    1. Sorteie uma matriz triangular inferior $n \times n$ com elementos gaussianos padrão independentes na diagonal e abaixo dela, para $n = 20$, $100$ e $1000$. Compare o logaritmo retornado por `np.linalg.slogdet` com a soma dos logaritmos dos valores absolutos dos elementos diagonais, que a regra triangular torna exata a menos de arredondamento. A partir de qual $n$ os dois resultados discordam, e por quanto em $n = 1000$? Calcule `np.linalg.cond` para $n = 20$ e $n = 100$ e explique a falha. (A rotina não sabe que a matriz é triangular; ela a fatora com trocas de linhas, como qualquer outra matriz.)
    1. O texto afirma que uma alteração de $10^{-8}$ no elemento inferior esquerdo torna singular o cisalhamento $\left(\begin{smallmatrix}1 & 10^8\\ 0 &
       1\end{smallmatrix}\right)$. Verifique isso e mostre que nenhuma alteração menor em um único elemento produz o mesmo efeito.
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-det-near-singular`

<!--en:054f5081-->
1. **Determinante de uma atualização de posto um.** ● Um *fluxo planar* :cite:`rezende2015variational` transforma $\mathbf{z} \in \mathbb{R}^d$ segundo $f(\mathbf{z}) = \mathbf{z} + \mathbf{u}\,h(\mathbf{w}\cdot\mathbf{z} + b)$ para vetores $\mathbf{u}, \mathbf{w}$, um escalar $b$ e uma não linearidade escalar $h$. Calcular a densidade de $f(\mathbf{z})$ requer o determinante da jacobiana $\mathbf{I} + h'(\mathbf{w}\cdot\mathbf{z} + b)\,\mathbf{u}\mathbf{w}^\top$.
    1. Use a multilinearidade e a propriedade alternada para mostrar que $\det(\mathbf{u}\mathbf{w}^\top) = 0$ para matrizes $n \times n$ com $n \ge 2$.
    1. Verifique as duas fatorações
       $$\begin{aligned}\begin{bmatrix}\mathbf{I} & -\mathbf{u}\\ \mathbf{w}^\top & 1\end{bmatrix} &= \begin{bmatrix}\mathbf{I} & \mathbf{0}\\ \mathbf{w}^\top & 1\end{bmatrix}\begin{bmatrix}\mathbf{I} & -\mathbf{u}\\ \mathbf{0}^\top & 1 + \mathbf{w}\cdot\mathbf{u}\end{bmatrix} \\ &= \begin{bmatrix}\mathbf{I} & -\mathbf{u}\\ \mathbf{0}^\top & 1\end{bmatrix}\begin{bmatrix}\mathbf{I} + \mathbf{u}\mathbf{w}^\top & \mathbf{0}\\ \mathbf{w}^\top & 1\end{bmatrix}.\end{aligned}$$
       Use a fórmula de permutação da :eqref:`eq_mdl-det-permutation` para mostrar que uma matriz cuja última coluna é $\mathbf{e}_{n+1}$ tem o mesmo determinante de seu bloco superior esquerdo $n \times n$. Deduza $\det(\mathbf{I} + \mathbf{u}\mathbf{w}^\top) = 1 + \mathbf{w}\cdot\mathbf{u}$ a partir da :eqref:`eq_mdl-det-multiplicative` e da regra triangular.
    1. Escreva o logaritmo do valor absoluto do determinante da jacobiana de um fluxo planar e compare o custo de avaliá-lo com o custo de um determinante $d \times d$ geral. Para $h = \tanh$, quais valores de $\mathbf{u}\cdot\mathbf{w}$ mantêm a jacobiana invertível em todo $\mathbf{z}$?
    1. Use a fórmula de Sherman–Morrison da :eqref:`eq_mdl-sherman-morrison` para escrever a inversa da jacobiana $\mathbf{I} + c\,\mathbf{u}\mathbf{w}^\top$, em que $c = h'(\mathbf{w}\cdot\mathbf{z} + b)$. Confira que a fórmula deixa de valer nos mesmos valores de $c$ em que o determinante se anula, e conte as multiplicações e somas necessárias para aplicar a inversa a um vetor. A jacobiana inversa não inverte $f$ em si: mostre que recuperar $\mathbf{z}$ a partir de $f(\mathbf{z})$ reduz-se a resolver uma única equação escalar para $\mathbf{w}\cdot\mathbf{z}$.
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-det-rank-one-update`

<!--en:55a1533f-->
1. [code] **Somatório de Einstein para atenção.** Sejam $(n_b, n_h, n_q, d_h)$, $(n_b, n_h, n_k, d_h)$ e $(n_b, n_h, n_k, d_h)$ as formas dos tensores de consultas, chaves e valores.
    1. Escreva as strings de `einsum` para as pontuações $s_{bhit} = \sum_j
       q_{bhij}k_{bhtj}$ e para a soma ponderada de valores $o_{bhij} =
       \sum_t p_{bhit}\,v_{bhtj}$, em que $p_{bhit}$ são os pesos de atenção, e confira ambas contra `@` com `swapaxes`.
    1. Conte as multiplicações e somas de cada contração como produto dos tamanhos. Compare-as com as multiplicações e somas necessárias para aplicar uma transformação linear $d_h \times d_h$ a cada consulta, e encontre o número de chaves $n_k$ a partir do qual as pontuações custam mais.
    1. Escreva $\operatorname{tr}(\mathbf{A}^\top\mathbf{A})$, $\operatorname{tr}(\mathbf{A}\mathbf{A}^\top)$ e $\sum_{ij}
       a_{ij}^2$ como uma chamada `einsum` cada para uma matriz aleatória $3 \times 5$ e verifique que coincidem. Qual das duas igualdades é um caso particular da :eqref:`eq_mdl-trace-cyclic`, e por que vale a outra?
   :exlabel:`ex_mdl-linear-maps-einsum-attention`

<!--en:883f609c-->
[Discussões](https://d2l.discourse.group/t/36855)

<!--en:3a462572-->
Matrizes como Transformações Lineares<br>**geometria das colunas · composição e einsum · posto-nulidade · invertibilidade · determinantes e escala de volume**

<!--en:2ccd0091-->
::: {.slide title="Quando uma Camada Linear Destrói Informação?"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:a4515305-->
- **Das linhas para as colunas:** ler $\mathbf{A}\mathbf{x}$ por linhas mostra $m$ testes de hiperplano, enquanto ler por colunas mostra onde vão parar os eixos coordenados de entrada.

<!--en:7dd06f83-->
- **Gargalos dimensionais:** uma camada $256 \times 784$ no Fashion-MNIST produz menos números do que recebe, colapsando pelo menos $784 - 256 = 528$ direções em zero.

<!--en:f88f65a6-->
- **Invertível vs. singular:** a matriz recorrente $\mathbf{A} = \left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$ é reversível, enquanto $\mathbf{B} = \left(\begin{smallmatrix}2&1\\4&2\end{smallmatrix}\right)$ funde $(1, 1)$ e $(0, 3)$ em $(3, 6)$.

<!--en:7a50eed7-->
::: {.slide title="As Colunas São as Imagens dos Eixos Coordenados"}

<!--en:7378b465-->
[Geometria das Colunas]{.kicker}

<!--en:c95d81c5-->
- **Ação sobre os vetores da base:** escrever $\mathbf{x} = x\mathbf{e}_1 + y\mathbf{e}_2$ mostra que $\mathbf{A}\mathbf{x}$ é uma combinação ponderada das colunas de $\mathbf{A}$:
  $$\mathbf{A}\mathbf{x} = x\,\mathbf{A}\mathbf{e}_1 + y\,\mathbf{A}\mathbf{e}_2$$

<!--en:5c606fcd-->
- **Matriz recorrente $\mathbf{A}$:** a coluna 1 é $\mathbf{A}\mathbf{e}_1 = (1, -1)$ e a coluna 2 é $\mathbf{A}\mathbf{e}_2 = (2, 3)$, logo $\mathbf{v} = (2, -1)$ é levado em $2(1, -1) - (2, 3) = (0, -5)$.

<!--en:f7483625-->
- **Preservação da grade:** como $\mathbf{A}(\alpha\mathbf{x} + \beta\mathbf{y}) = \alpha\mathbf{A}\mathbf{x} + \beta\mathbf{A}\mathbf{y}$, retas permanecem retas, a origem fica fixa ($\mathbf{A}\mathbf{0} = \mathbf{0}$) e o quadrado unitário transforma-se em um paralelogramo.

<!--en:6856f3c0-->
::: {.slide title="Seis Ações Geométricas sobre o Quadrado Unitário"}

<!--en:0dc7da6f-->
[Galeria de Transformações Lineares]{.kicker}

<!--en:0e50d297-->
- **Transformações de posto completo vs. deficientes de posto:** escala, rotação $\mathbf{R}_{90} = \left(\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right)$, cisalhamento $\mathbf{T} = \left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$ e reflexão levam o quadrado unitário a um paralelogramo 2D, enquanto a projeção (e) e colunas dependentes (f) achatam todo o plano em uma reta 1D.

<!--en:cde0f5df-->
- **Camadas afins ($\mathbf{W}\mathbf{x} + \mathbf{b}$):** uma translação por viés não nulo move a origem ($\mathbf{0} \mapsto \mathbf{b}$), fazendo de uma camada afim uma transformação linear seguida de um deslocamento.

<!--en:92d5d6a9-->
::: {.slide title="Multiplicação de Matrizes É Composição de Transformações"}

<!--en:bfe139b3-->
[Composição]{.kicker}

<!--en:997c5c2b-->
- **Composição da direita para a esquerda:** aplicar $\mathbf{B}$ primeiro e $\mathbf{A}$ depois a $\mathbf{v}$ equivale a aplicar o produto $\mathbf{A}\mathbf{B}$, cuja $j$-ésima coluna é $\mathbf{A}\mathbf{b}_j$:
  $$\bigl(\mathbf{A}(\mathbf{B}\mathbf{v})\bigr)_i = \sum_k \Bigl(\sum_j a_{ij} b_{jk}\Bigr) v_k = \bigl((\mathbf{A}\mathbf{B})\mathbf{v}\bigr)_i$$

<!--en:1c505a47-->
- **A ordem importa ($\mathbf{R}_{90}\mathbf{T} \neq \mathbf{T}\mathbf{R}_{90}$):** cisalhar e depois rotacionar envia $\mathbf{e}_1 \mapsto (0, 1)$, enquanto rotacionar e depois cisalhar envia $\mathbf{e}_1 \mapsto (1, 1)$.

<!--en:3dc4cd27-->
- **Associatividade:** $(\mathbf{A}\mathbf{B})\mathbf{C} = \mathbf{A}(\mathbf{B}\mathbf{C})$ vale automaticamente porque a composição de funções é associativa.

<!--en:de1a609b-->
::: {.slide title="Matrizes Ortogonais Preservam Comprimentos e Ângulos"}

<!--en:06b2e4b5-->
[Movimentos Rígidos]{.kicker}

<!--en:a4cbebd2-->
- **Colunas ortonormais ($\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}$):** $\mathbf{Q}$ quadrada preserva produtos escalares $(\mathbf{Q}\mathbf{x})\cdot(\mathbf{Q}\mathbf{y}) = \mathbf{x}^\top\mathbf{Q}^\top\mathbf{Q}\mathbf{y} = \mathbf{x}\cdot\mathbf{y}$, comprimentos e ângulos.

<!--en:a02cd1ee-->
- **Inversa bilateral ($\mathbf{Q}^{-1} = \mathbf{Q}^\top$):** em $\mathbb{R}^2$, apenas rotações $\mathbf{R}_\phi$ e reflexões são ortogonais.

<!--en:d8d9bdc3-->
- **Comprimentos iguais são essenciais:** $\operatorname{diag}(1, 10)$ tem colunas perpendiculares, mas deforma $90^\circ$ em $169^\circ$.

<!--en:ce3a1bc9-->
::: {.slide title="O Somatório de Einstein Unifica Contrações Tensoriais"}

<!--en:a85bae55-->
[Notação de Índices]{.kicker}

<!--en:c58ab825-->
- **Uma única regra para todo produto:** multiplique os elementos e some sobre os índices omitidos após `->`.

<!--en:ceabed54-->
- **Invariância cíclica do traço:** $\operatorname{tr}(\mathbf{A}\mathbf{B}) = \sum_{i,j} a_{ij}b_{ji} = \operatorname{tr}(\mathbf{B}\mathbf{A})$, logo $\operatorname{tr}(\mathbf{V}\mathbf{A}\mathbf{V}^{-1}) = \operatorname{tr}(\mathbf{A})$.

<!--en:303d5503-->
::: {.slide title="Contrações de Atenção Multicabeça com einsum"}

<!--en:1a9930ea-->
[Notação de Índices na Prática]{.kicker}

<!--en:5bfc4938-->
- **Eixos mantidos vs. somados nomeados:** `'bhij,bhtj->bhit'` mantém lote $b$, cabeça $h$, consulta $i$ e chave $t$, somando a largura de características $j$.

<!--en:a865184c-->
- **Armadilha da ordem de contração:** avaliar $\mathbf{A}(\mathbf{B}\mathbf{v})$ leva $2n^2$ operações contra $n^3$ para $(\mathbf{A}\mathbf{B})\mathbf{v}$.

<!--en:9fa0b371-->
::: {.slide title="Espaço Coluna e Espaço Nulo de uma Matriz"}

<!--en:43a8f470-->
[Subespaços Fundamentais]{.kicker}

<!--en:5dac562f-->
- **Espaço coluna ($\operatorname{col}\mathbf{A} \subseteq \mathbb{R}^m$):** o espaço gerado pelas colunas de $\mathbf{A}$, que coincide exatamente com o conjunto das saídas alcançáveis $\{\mathbf{A}\mathbf{x} : \mathbf{x} \in \mathbb{R}^n\}$.

<!--en:fffa38c6-->
- **Espaço nulo / núcleo ($\ker\mathbf{A} \subseteq \mathbb{R}^n$):** o subespaço das entradas esmagadas em zero, $\{\mathbf{x} \in \mathbb{R}^n : \mathbf{A}\mathbf{x} = \mathbf{0}\}$, formado por todos os vetores ortogonais a cada linha de $\mathbf{A}$.

<!--en:9562901d-->
- **Exemplo singular $\mathbf{B} = \left(\begin{smallmatrix}2&1\\4&2\end{smallmatrix}\right)$:** como $\mathbf{b}_1 = 2\mathbf{b}_2$, $\operatorname{col}\mathbf{B}$ é a reta $y = 2x$ e $\ker\mathbf{B}$ é a reta por $(1, -2)$: as entradas $(1, 1)$ e $(0, 3)$ diferem por $(1, -2)$ e colidem em $(3, 6)$.

<!--en:4f686ff0-->
::: {.slide title="O Teorema do Posto-Nulidade: Conservação da Dimensão"}

<!--en:dcd9166e-->
[Posto e Dimensão]{.kicker}

<!--en:510fc8af-->
- **Conservação da dimensão:** para toda $\mathbf{A} \in \mathbb{R}^{m \times n}$, $\operatorname{rank}\mathbf{A} + \dim\ker\mathbf{A} = n$.

<!--en:0daece81-->
- **Demonstração por extensão de base:** estender uma base $\mathbf{w}_1, \ldots, \mathbf{w}_k$ de $\ker\mathbf{A}$ com $\mathbf{u}_1, \ldots, \mathbf{u}_{n-k}$ produz imagens independentes $\mathbf{A}\mathbf{u}_i$ que geram $\operatorname{col}\mathbf{A}$.

<!--en:0fe5068b-->
- **Camadas de gargalo:** uma camada $256 \times 784$ tem $\operatorname{rank}\mathbf{A} \le 256$, forçando $\dim\ker\mathbf{A} \ge 528$.

<!--en:feed87e7-->
::: {.slide title="Posto Linha Igual ao Posto Coluna e Fatores de Gargalo"}

<!--en:68730bc0-->
[Posto e Gargalos]{.kicker}

<!--en:666c3ae6-->
- **Fatoração de posto $r$ ($\mathbf{A} = \mathbf{G}\mathbf{H}$):** $\mathbf{G} \in \mathbb{R}^{m \times r}$ guarda uma base do espaço coluna e $\mathbf{H} \in \mathbb{R}^{r \times n}$ guarda coeficientes na base do espaço linha, provando que o posto linha é igual ao posto coluna.

<!--en:da617ab1-->
- **Armazenamento de baixo posto:** $\mathbf{G}\mathbf{H}$ armazena $r(m+n)$ números em vez de $mn$.

<!--en:a677fb01-->
::: {.slide title="Inversas Matriciais e a Fórmula Explícita 2×2"}

<!--en:f61c5022-->
[Invertibilidade]{.kicker}

<!--en:2a2425ac-->
- **Inversa bilateral ($\mathbf{A}^{-1}\mathbf{A} = \mathbf{A}\mathbf{A}^{-1} = \mathbf{I}$):** recupera as entradas de forma única via $\mathbf{x} = \mathbf{A}^{-1}(\mathbf{A}\mathbf{x})$.

<!--en:3803a2fc-->
- **Regra explícita $2 \times 2$:** quando $ps - qr \neq 0$, $\mathbf{A}^{-1} = \frac{1}{ps - qr}\left(\begin{smallmatrix}s & -q \\ -r & p\end{smallmatrix}\right)$.

<!--en:2273acbd-->
- **Matriz recorrente $\mathbf{A}$:** $ps - qr = 5$ fornece $\mathbf{A}^{-1} = \frac{1}{5}\left(\begin{smallmatrix}3&-2\\1&1\end{smallmatrix}\right)$, levando $(0, -5) \mapsto (2, -1)$.

<!--en:c0c943b4-->
::: {.slide title="O Teorema da Matriz Invertível para Transformações Quadradas"}

<!--en:f61c5022-2-->
[Invertibilidade]{.kicker}

<!--en:67096cfd-->
Para uma matriz quadrada $n \times n$ $\mathbf{A}$, ser injetora e ser sobrejetora em $\mathbb{R}^n$ são propriedades equivalentes, unificando nossas condições de subespaços:

<!--en:41657c37-->
**Proposição (matrizes invertíveis).** Para uma matriz $n \times n$ $\mathbf{A}$, as seguintes afirmações são equivalentes:
(i) $\mathbf{A}$ é invertível; (ii) as colunas de $\mathbf{A}$ são linearmente independentes; (iii) $\ker\mathbf{A} = \{\mathbf{0}\}$; (iv) $\operatorname{rank}\mathbf{A} = n$.

<!--en:b4af9dcc-->
- **Construindo $\mathbf{A}^{-1}$ coluna por coluna:** quando $\operatorname{rank}\mathbf{A} = n$, temos $\operatorname{col}\mathbf{A} = \mathbb{R}^n$ e $\ker\mathbf{A} = \{\mathbf{0}\}$, logo $\mathbf{A}\mathbf{x} = \mathbf{e}_j$ tem solução única $\mathbf{x}_j$ para cada eixo; montar $\mathbf{X} = [\mathbf{x}_1 \cdots \mathbf{x}_n]$ fornece $\mathbf{A}\mathbf{X} = \mathbf{I}$ e $\mathbf{X}\mathbf{A} = \mathbf{I}$.

<!--en:75e16ae6-->
- **Por que matrizes retangulares não têm inversa bilateral:** se $m > n$ (alta), $\operatorname{rank}\mathbf{A} \le n < m$ e a transformação nunca é sobrejetora; se $n > m$ (larga), $\dim\ker\mathbf{A} \ge n - m > 0$ e entradas distintas sempre colidem.

<!--en:f6ba87ed-->
::: {.slide title="Regra Numérica: Resolva Sistemas Lineares, Não Inverta"}

<!--en:23e7d6f0-->
[Álgebra Linear Numérica]{.kicker}

<!--en:6014bc63-->
- **Velocidade e retroestabilidade:** `np.linalg.solve(A, b)` fatora $\mathbf{A}$ via LU em $\sim n^3/3$ operações e garante resíduo na precisão de máquina $\|\mathbf{A}\hat{\mathbf{x}} - \mathbf{b}\|$, enquanto `np.linalg.inv(A) @ b` custa $\sim n^3$ operações e infla o resíduo por até $\kappa(\mathbf{A})$:

<!--en:bf2bbb4a-->
**Condicionamento vs. estabilidade:** na matriz de Hilbert $10 \times 10$ mal condicionada ($\kappa \approx 1.6 \times 10^{13}$), `solve` atinge resíduo de $10^{-16}$ enquanto `inv` deixa resíduo de $10^{-5}$ — e, para matrizes esparsas, `inv` destrói a esparsidade ao preencher a memória com elementos densos.

<!--en:ba3adce1-->
::: {.slide title="O Determinante 2×2 como Área com Sinal do Paralelogramo"}

<!--en:a2f35155-->
[O Determinante]{.kicker}

<!--en:f86ef4d2-->
- **Base vezes altura com sinal:** para colunas $\mathbf{u} = (p, r)$ e $\mathbf{w} = (q, s)$, girar $\mathbf{u}$ de $+90^\circ$ produz a normal unitária $\mathbf{n} = (-r, p)/\|\mathbf{u}\|$.

<!--en:4928f5e1-->
- **Os comprimentos cancelam-se de forma limpa:** projetar $\mathbf{w}$ sobre $\mathbf{n}$ dá a altura com sinal, logo a área é:
  $$\det\begin{bmatrix}p & q \\ r & s\end{bmatrix} = \|\mathbf{u}\|(\mathbf{w}\cdot\mathbf{n}) = ps - qr$$

<!--en:1410ea70-->
- **Matriz recorrente ($\det\mathbf{A} = 5$):** caixa delimitadora $12$ menos triângulos retângulos externos $7$ resulta em $5$, coincidindo com $1(3) - 2(-1) = 5$.

<!--en:d63303c8-->
::: {.slide title="Sinal de Orientação e Colapso de Volume"}

<!--en:fd5c72fe-->
[Regimes Geométricos]{.kicker}

<!--en:5e7fd4a8-->
- **Três regimes geométricos:** $|\det\mathbf{A}|$ é o fator de escala de área: $\det > 0$ preserva a orientação anti-horária (a), $\det < 0$ inverte a orientação quando colunas são trocadas (b) e $\det = 0$ colapsa o quadrado em um segmento de reta de área zero (c).

<!--en:fd5eae36-->
::: {.slide title="Três Axiomas Definem o Determinante n-Dimensional"}

<!--en:ca855df1-->
[Determinante Geral]{.kicker}

<!--en:db49ba99-->
- **1. Multilinear em cada coluna:** escalonar ou somar na coluna $j$ escalona ou soma o volume com sinal.

<!--en:8598049d-->
- **2. Alternado ($\det = 0$ em colunas iguais):** colunas coincidentes achatam a caixa; trocar quaisquer duas colunas inverte o sinal.

<!--en:b22da505-->
- **3. Normalizado ($\det\mathbf{I} = 1$):** impõe de forma única a soma sobre $n!$ permutações $\det\mathbf{A} = \sum_\sigma \operatorname{sgn}(\sigma)\prod_j a_{\sigma(j)j}$.

<!--en:da3abd08-->
::: {.slide title="Matrizes Triangulares, Regras em Blocos e Cofatores"}

<!--en:7b3213d5-->
[Calculando Determinantes]{.kicker}

<!--en:21a305e5-->
- **Atalho triangular:** apenas $\sigma(j) = j$ evita zeros, logo $\det\mathbf{U} = \prod_i u_{ii}$ e $\det\left(\begin{smallmatrix}\mathbf{D}_1 & * \\ \mathbf{0} & \mathbf{D}_2\end{smallmatrix}\right) = \det\mathbf{D}_1\det\mathbf{D}_2$.

<!--en:41328772-->
- **Simetria por transposição:** $\det\mathbf{A}^\top = \det\mathbf{A}$.

<!--en:70de0145-->
- **Fluxos normalizadores:** jacobianas triangulares transformam $\log|\det\mathbf{J}| = \sum_i \log|J_{ii}|$ em uma soma $O(d)$ em vez de $O(d^3)$.

<!--en:3f46eb86-->
::: {.slide title="Multiplicatividade: Escala de Volume sob Composição"}

<!--en:17bc2979-->
[Multiplicatividade]{.kicker}

<!--en:b86c4527-->
- **Multiplicatividade ($\det(\mathbf{A}\mathbf{B}) = \det\mathbf{A}\det\mathbf{B}$):** $D(\mathbf{B}) = \det(\mathbf{A}\mathbf{B})$ é multilinear e alternada nas colunas de $\mathbf{B}$, logo $D(\mathbf{B}) = D(\mathbf{I})\det\mathbf{B}$.

<!--en:453372a8-->
- **Corolários principais:** comutatividade escalar $\det(\mathbf{A}\mathbf{B}) = \det(\mathbf{B}\mathbf{A})$, invariância por semelhança $\det(\mathbf{V}\mathbf{A}\mathbf{V}^{-1}) = \det\mathbf{A}$, $\det(\mathbf{A}^{-1}) = 1/\det\mathbf{A}$ e $\det\mathbf{Q} = \pm 1$.

<!--en:c27bee65-->
::: {.slide title="Critério de Invertibilidade: det A ≠ 0"}

<!--en:49dee9dc-->
[Invertibilidade e Volume]{.kicker}

<!--en:2639c398-->
**Proposição (invertibilidade via determinante).** Uma matriz $n \times n$ $\mathbf{A}$ é invertível se e somente se $\det\mathbf{A} \neq 0$. Equivalentemente, $\det\mathbf{A} = 0$ se e somente se as colunas de $\mathbf{A}$ são linearmente dependentes.

<!--en:70050730-->
- **Demonstração (ambas as direções):**
  - Se $\mathbf{A}$ é invertível, $\det(\mathbf{A})\det(\mathbf{A}^{-1}) = \det\mathbf{I} = 1$, tornando $\det\mathbf{A} = 0$ impossível.
  - Se $\mathbf{A}$ não é invertível, uma coluna é combinação linear das demais, $\mathbf{a}_j = \sum_{i \neq j} c_i \mathbf{a}_i$; expandir a coluna $j$ por multilinearidade produz uma soma de determinantes em que cada parcela tem duas colunas idênticas $\mathbf{a}_i$ e, portanto, se anula.

<!--en:74baa303-->
- **Cinco equivalências unificadas para matrizes $n \times n$:** invertível $\iff$ colunas independentes $\iff$ $\ker\mathbf{A} = \{\mathbf{0}\}$ $\iff$ $\operatorname{rank}\mathbf{A} = n$ $\iff$ $\det\mathbf{A} \neq 0$.

<!--en:3db4b4b5-->
::: {.slide title="Por Que o Tamanho do Determinante Não Mede o Condicionamento"}

<!--en:a6dc8563-->
[Armadilhas Numéricas]{.kicker}

<!--en:4503e8cf-->
- **Dois modos opostos de falha:** um determinante minúsculo não significa necessariamente uma matriz quase singular, e $\det = 1$ não significa necessariamente uma matriz bem condicionada:

<!--en:53e7fd3c-->
- **Underflow vs. mau condicionamento:** $0.1\,\mathbf{I}_{400}$ é perfeitamente condicionada ($\kappa = 1$, inversa $10\,\mathbf{I}_{400}$), mas `det` sofre underflow para `0.0` ($10^{-400}$, exigindo `slogdet`), enquanto o cisalhamento extremo $\left(\begin{smallmatrix}1&10^8\\0&1\end{smallmatrix}\right)$ tem $\det = 1$, mas valores singulares $10^8$ e $10^{-8}$, a apenas $10^{-8}$ da singularidade.

<!--en:281d13cb-->
::: {.slide title="Prévia: Autovalores vs. Valores Singulares"}

<!--en:84a4f31e-->
[Olhando Adiante]{.kicker}

<!--en:bd5b86d1-->
- **Por que um único escalar não basta:** o determinante multiplica os estiramentos direcionais ao longo das $n$ dimensões em um único produto, escondendo se uma matriz estica todos os eixos por igual ou esmaga um eixo enquanto explode outro.

<!--en:6919740e-->
- **Matriz recorrente $\mathbf{A} = \left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$:**
  - Seus autovalores são $\lambda_{1,2} = 2 \pm i$, cujo produto é $(2+i)(2-i) = 5 = \det\mathbf{A}$ (§{sec_mdl-eigendecompositions}).
  - Seus valores singulares são $\sigma_1 \approx 3.618$ e $\sigma_2 \approx 1.382$, cujo produto é $3.618 \times 1.382 = 5 = |\det\mathbf{A}|$ (§{sec_mdl-svd-low-rank}).

<!--en:d5ad3b48-->
- **Verdadeira proximidade à singularidade:** a razão $\kappa(\mathbf{A}) = \sigma_1/\sigma_n$, e não $\det\mathbf{A}$, mede quão próxima uma matriz está de colapsar o espaço.

<!--en:bb2516b3-->
::: {.slide title="Teste de Conceitos: Transformações Lineares, Posto e Determinantes"}

<!--en:26a317d8-->
[Teste de Conceitos]{.kicker}

<!--en:104562fe-->
1. **Teste de comutatividade:** $\mathbf{D} = \operatorname{diag}(2, 1)$ e a rotação de $90^\circ$ $\mathbf{R}_{90} = \left(\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right)$ comutam? Teste ambos os produtos em $\mathbf{e}_1 = (1, 0)$.

<!--en:1dff751f-->
2. **Posto-nulidade em ação:** para $\mathbf{M} = \left(\begin{smallmatrix}1&1\\2&2\end{smallmatrix}\right)$, quais são seu espaço coluna, um vetor de base para seu espaço nulo, seu posto e seu determinante?

<!--en:099cff9e-->
3. **Gargalo de autoencoder:** um autoencoder linear $\mathbf{W}_2\mathbf{W}_1$ leva $\mathbb{R}^{100} \to \mathbb{R}^{16} \to \mathbb{R}^{100}$. Qual é a menor dimensão possível de $\ker(\mathbf{W}_2\mathbf{W}_1)$?

<!--en:7cbf5152-->
**Respostas:**
**1.** Não: $\mathbf{R}_{90}\mathbf{D}\mathbf{e}_1 = \mathbf{R}_{90}(2, 0) = (0, 2)$, ao passo que $\mathbf{D}\mathbf{R}_{90}\mathbf{e}_1 = \mathbf{D}(0, 1) = (0, 1)$.
**2.** Ambas as colunas são $(1, 2)$, logo $\operatorname{col}\mathbf{M}$ é a reta $y = 2x$, $\ker\mathbf{M} = \operatorname{span}\{(1, -1)\}$, $\operatorname{rank}\mathbf{M} = 1$ e $\det\mathbf{M} = 2 - 2 = 0$.
**3.** O espaço intermediário tem dimensão $16$, logo $\operatorname{rank}(\mathbf{W}_2\mathbf{W}_1) \le 16$ e $\dim\ker(\mathbf{W}_2\mathbf{W}_1) \ge 100 - 16 = 84$.

<!--en:1d9ec1c6-->
::: {.slide title="Resumo: Matrizes como Transformações Lineares"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:af6f9890-->
| Conceito | Regra matemática | Significado geométrico e papel no aprendizado profundo |

<!--en:629cc03b-->
| **Visão por colunas** | $\mathbf{A}\mathbf{x} = \sum_{j=1}^n x_j \mathbf{a}_j$, $\mathbf{a}_j = \mathbf{A}\mathbf{e}_j$ | As colunas são as imagens dos eixos coordenados; fixam a ação em toda a grade de entrada |

<!--en:8bfd1242-->
| **Composição e `einsum`** | $(\mathbf{A}\mathbf{B})_{ik} = \sum_j a_{ij}b_{jk}$ | Aplica $\mathbf{B}$ e depois $\mathbf{A}$; `einsum` generaliza contrações para tensores 4D de atenção |

<!--en:2e0f8046-->
| **Matriz ortogonal** | $\mathbf{Q}^\top\mathbf{Q} = \mathbf{I} \iff \mathbf{Q}^{-1} = \mathbf{Q}^\top$ | Rotação/reflexão rígida que preserva produtos escalares, normas euclidianas e ângulos |

<!--en:b3423e44-->
| **Teorema do posto-nulidade** | $\operatorname{rank}\mathbf{A} + \dim\ker\mathbf{A} = n$ | Dimensões sobreviventes ($\operatorname{col}\mathbf{A}$) mais apagadas ($\ker\mathbf{A}$) somam a largura $n$ |

<!--en:43c9ccb4-->
| **Invertibilidade e `solve`** | $\ker\mathbf{A} = \{\mathbf{0}\} \iff \operatorname{rank}\mathbf{A} = n \iff \det\mathbf{A} \neq 0$ | Transformação quadrada bijetora; use sempre `solve(A, b)` ($n^3/3$), nunca `inv(A)` |

<!--en:291b4b39-->
| **Volume do determinante** | $\det(\mathbf{A}\mathbf{B}) = \det\mathbf{A}\det\mathbf{B}$, $\det\mathbf{U} = \prod_i u_{ii}$ | Fator de escala de volume com sinal; jacobianas triangulares dão `slogdet` em $O(n)$ em fluxos |
