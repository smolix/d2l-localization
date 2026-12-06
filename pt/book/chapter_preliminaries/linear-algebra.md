<!--en:5a7d784a-->
# Álgebra Linear

<!--en:a2ee5897-->
Dividir um minilote de imagens por $255$ reescala cada pixel isoladamente, ao passo que um modelo preditivo precisa combinar centenas ou milhares de características de entrada em uma decisão. A *álgebra linear* é a linguagem matemática dessas combinações ponderadas, permitindo expressar a passagem direta de uma camada inteira sobre um minilote em uma única equação compacta e prever de antemão sua forma de saída e seu custo em ponto flutuante.

<!--en:461edbe0-->
Considere um classificador linear de imagens que separa fotografias de roupas em tons de cinza de $28 \times 28$ (:numref:`chap_classification`) em $10$ categorias. Achatar cada fotografia produz $28 \times 28 = 784$ pixels. Empilhando um minilote de $256$ imagens achatadas como as linhas de uma matriz de dados $\mathbf{X} \in \mathbb{R}^{256 \times 784}$, dispondo os $784$ pesos de cada uma das $10$ categorias como as colunas de $\mathbf{W} \in \mathbb{R}^{784 \times 10}$ e reunindo os $10$ deslocamentos de categoria em $\mathbf{b} \in \mathbb{R}^{10}$ ($7{,}850$ parâmetros ao todo), todas as $256 \times 10 = 2{,}560$ pontuações de categoria no minilote são dadas por

<!--en:81a6ff34-->
em que $\mathbf{b}$ é somado a cada linha por broadcasting (:numref:`fig_la_matmul`).

<!--en:937a7676-->
![As pontuações de um classificador linear para um minilote de 256 imagens e 10 categorias. A linha $i$ de $\mathbf{X}$ contém a imagem $i$, a coluna $j$ de $\mathbf{W}$ contém os pesos da categoria $j$, e ambas se encontram na pontuação $o_{ij}$.](../img/linear-algebra-matmul.svg)

<!--en:d4361331-->
Nesta seção, construímos o caminho até $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$ partindo de escalares, vetores, matrizes e tensores, passando por reduções, produtos escalares e produtos matriciais, e concluímos com *normas* e *autovalores* (as convenções de notação estão resumidas no :numref:`chap_notation`).

<!--en:2a9f53fc-->
## Escalares, Vetores, Matrizes e Tensores

<!--en:c7b8c99c-->
Já criamos e remodelamos arrays de ordem $0^\textrm{th}$, $1^\textrm{st}$, $2^\textrm{nd}$ e $4^\textrm{th}$ na :numref:`sec_ndarray`; aqui associamos cada ordem (`ndim` no código) ao seu nome e à sua notação matemática padrão.

<!--en:3899e623-->
### Escalares

<!--en:3968eed2-->
Números isolados são chamados de *escalares*, denotados por letras minúsculas comuns em itálico ($x, y, z$). Escrever $x \in \mathbb{R}$ indica que $x$ é um número real. No código, um escalar é um tensor de ordem $0^\textrm{th}$ com forma vazia `()`:

<!--en:c5566523-->
### Vetores

<!--en:051856e6-->
Um *vetor* é um array 1D de comprimento fixo formado por escalares (seus *elementos* ou *componentes*), denotado por letras minúsculas em negrito ($\mathbf{x}, \mathbf{y}, \mathbf{w}$). Escrevemos $\mathbf{x} \in \mathbb{R}^n$ para um vetor real $n$-dimensional, tratado por padrão como um *vetor coluna*:

<!--en:51083aca-->
ou escrito em linha como $\mathbf{x} = (x_1, \ldots, x_n)$. No código, um vetor é um tensor de ordem $1^\textrm{st}$:

<!--en:ccce12fe-->
Enquanto a notação matemática usa indexação baseada em 1 ($x_1, \ldots, x_n$), o Python usa indexação baseada em 0, de modo que a terceira componente $x_3$ é acessada via `x[2]`:

<!--en:4a1cb6f9-->
A *dimensionalidade* $n$ de um vetor (seu número de componentes) é retornada pela função nativa `len(x)` do Python ou como o único elemento de sua forma em 1-tupla `x.shape`:

<!--en:4d0ee512-->
Para evitar confusão quando “dimensão” é usado informalmente, reservamos *ordem* (`ndim`) para o número de eixos de um tensor e *dimensionalidade* para o número de componentes de um vetor.

<!--en:ffb9bb37-->
### Matrizes

<!--en:12b176ce-->
*Matrizes* são tensores de ordem $2^\textrm{nd}$, denotados por letras maiúsculas em negrito ($\mathbf{A}, \mathbf{X}, \mathbf{W}$). Escrever $\mathbf{A} \in \mathbb{R}^{m \times n}$ indica $m$ linhas e $n$ colunas (quando $m = n$, $\mathbf{A}$ é *quadrada*), com o elemento $a_{ij}$ na linha $i$ e coluna $j$:

<!--en:5c7f3f90-->
Matrizes tabulares e de minilotes achatados $\mathbf{X} \in \mathbb{R}^{n \times d}$ armazenam um exemplo por linha e uma característica por coluna. Abaixo, construímos uma matriz $2 \times 3$ `A`:

<!--en:fd02dfe6-->
Trocar as linhas e as colunas de uma matriz produz sua *transposta* $\mathbf{A}^\top \in \mathbb{R}^{n \times m}$, com $[\mathbf{A}^\top]_{ij} = a_{ji}$, acessada em código via `.T`:

<!--en:ca183af4-->
No TensorFlow, use `tf.transpose(A)`.

<!--en:1907be66-->
Uma matriz quadrada é *simétrica* se $\mathbf{S} = \mathbf{S}^\top$ ($s_{ij} = s_{ji}$ para todo $i, j$):

<!--en:643e0fff-->
### Tensores de Ordem Superior

<!--en:0a1e06b5-->
Tensores com três ou mais eixos são denotados por letras maiúsculas sem serifa ($\mathsf{X}, \mathsf{Y}, \mathsf{Z}$). Abaixo, geramos um minilote sintético 4D de imagens `images` de forma $(256, 1, 28, 28)$ com elementos em $[0, 1]$ e achatamos cada imagem para formar a matriz 2D $\mathbf{X} \in \mathbb{R}^{256 \times 784}$:

<!--en:0311aff7-->
## Operações Elemento a Elemento e Reduções

<!--en:0c83abb3-->
### Operações Elemento a Elemento e o Produto de Hadamard

<!--en:cff3b51a-->
O produto elemento a elemento de duas matrizes de mesma forma $\mathbf{A}, \mathbf{B} \in \mathbb{R}^{m \times n}$ é seu *produto de Hadamard* $\mathbf{A} \odot \mathbf{B}$, com elementos $[\mathbf{A} \odot \mathbf{B}]_{ij} = a_{ij} b_{ij}$, calculado em código com `*`:

<!--en:73c269a9-->
### Reduções ao Longo de Eixos

<!--en:6efc58b8-->
Passar `axis=0` para `.sum()` soma ao longo das linhas para produzir um vetor de somas das colunas ($\sum_{i=1}^m a_{ij}$), ao passo que `axis=1` soma ao longo das colunas para produzir um vetor de somas das linhas ($\sum_{j=1}^n a_{ij}$); omitir `axis` soma todos os elementos (:numref:`fig_la_reduce`):

<!--en:acbfb0a9-->
![Reduções de uma matriz $2 \times 3$. Somar sobre o eixo 0 deixa uma soma por coluna, e somar sobre o eixo 1 deixa uma soma por linha; o eixo reduzido desaparece da forma. Com `keepdims=True`, as somas das linhas mantêm a forma $(2, 1)$, de modo que o broadcasting as estende pelas três colunas e a divisão `A / sum_A` reescala cada linha para somar 1.](../img/linear-algebra-reduce-axes.svg)

<!--en:474bb3c2-->
### Mantendo o Eixo Reduzido para Broadcasting

<!--en:0e6ab631-->
Para normalizar cada linha de `A` (forma `(2, 3)`) pela soma de sua linha, `A.sum(axis=1)` (forma `(2,)`) não pode fazer broadcasting com `(2, 3)` porque as dimensões finais $2$ e $3$ entram em conflito. Passar `keepdims=True` preserva o eixo reduzido com comprimento $1$ para que `sum_A` tenha forma `(2, 1)`:

<!--en:8140f768-->
O PyTorch aceita tanto `dim`/`keepdim` quanto os apelidos do NumPy `axis`/`keepdims`.

<!--en:7ffcb41b-->
Os tensores do TensorFlow não possuem métodos `.sum` nem `.mean`: use `tf.reduce_sum(A, axis=1)` e `tf.reduce_mean(X, axis=1)`.

<!--en:5519a55b-->
Como `sum_A` tem forma `(2, 1)`, a divisão `A / sum_A` estende por broadcasting a soma de cada linha pelas três colunas, de modo que cada linha da matriz $2 \times 3$ resultante soma $1$:

<!--en:0e6774b4-->
Em nosso minilote $\mathbf{X}$ de $256 \times 784$, subtrair as médias das colunas por pixel (`axis=0`, forma `(784,)`) faz broadcasting diretamente, ao passo que subtrair as médias das linhas por imagem (`axis=1`) exige `keepdims=True` (forma `(256, 1)`):

<!--en:f4df3712-->
Cuidado: se $\mathbf{X}$ por acaso for quadrada ($784 \times 784$), omitir `keepdims=True` em `X - X.mean(axis=1)` não gera erro algum e subtrai silenciosamente a média da imagem $j$ da coluna $j$ de todas as imagens (Exercício :exref:`ex_linear-algebra-shape-prediction`).

<!--en:a7d9b6e0-->
## Produtos

<!--en:e3d2789e-->
### Produtos Escalares

<!--en:7ffcd610-->
Dados dois vetores $\mathbf{x}, \mathbf{y} \in \mathbb{R}^d$, seu *produto escalar* (ou *produto interno*) $\mathbf{x}^\top \mathbf{y}$ (também escrito $\langle \mathbf{x}, \mathbf{y} \rangle$) soma os produtos dos elementos correspondentes:

<!--en:d52c7195-->
No código, calculamos diretamente o produto escalar de dois vetores 1D `x` e `y` com a função `dot` do framework:

<!--en:c060483d-->
O TensorFlow o calcula com `tf.tensordot(x, y, axes=1)`.

<!--en:0c4b0fe5-->
De forma equivalente, podemos multiplicar `x * y` elemento a elemento e somar os produtos resultantes com `sum` (retornando $\sum_i x_i = 0 + 1 + 2 = 3$ quando $\mathbf{y} = \mathbf{1}$):

<!--en:ca72f865-->
### Produtos Matriz–Vetor

<!--en:d2aaa11d-->
Particionando $\mathbf{A} \in \mathbb{R}^{m \times n}$ em seus $m$ vetores linha $\mathbf{a}_1^\top, \ldots, \mathbf{a}_m^\top \in \mathbb{R}^n$, o *produto matriz–vetor* $\mathbf{A}\mathbf{x}$ com $\mathbf{x} \in \mathbb{R}^n$ é o vetor de comprimento $m$ formado pelos produtos escalares das linhas (:numref:`fig_la_matvec`):

<!--en:b9b0d86b-->
![O produto matriz–vetor $\mathbf{A}\mathbf{x}$ calcula um produto escalar por linha de $\mathbf{A}$, de modo que uma matriz $2\times3$ leva um vetor de comprimento 3 em um vetor de comprimento 2. A primeira linha fornece $0 \cdot 0 + 1 \cdot 1 + 2 \cdot 2 = 5$.](../img/linear-algebra-matvec.svg)

<!--en:6932d4c5-->
Em Python, o operador infixo `@` calcula tanto produtos matriz–vetor quanto produtos matriz–matriz:

<!--en:eae97a09-->
No TensorFlow, `@` exige matrizes 2D, de modo que produtos matriz–vetor usam `tf.linalg.matvec(A, x)`:

<!--en:4376ef49-->
Visto coluna a coluna, $\mathbf{A}\mathbf{x} = \sum_{j=1}^n x_j (\mathbf{A}\mathbf{e}_j)$ é uma combinação linear das colunas de $\mathbf{A}$, em que a coluna $j^\textrm{th}$ $\mathbf{A}\mathbf{e}_j$ é a imagem do vetor da base canônica $j^\textrm{th}$ $\mathbf{e}_j$. Em $\mathbb{R}^2$, uma matriz $2 \times 2$ leva o quadrado unitário gerado por $\mathbf{e}_1, \mathbf{e}_2$ no paralelogramo gerado por suas colunas (:numref:`fig_la_maps`).

<!--en:329f7bbe-->
![Uma matriz $2 \times 2$ leva o quadrado unitário (tracejado) no paralelogramo gerado por suas colunas $\mathbf{A}\mathbf{e}_1$ e $\mathbf{A}\mathbf{e}_2$. Da esquerda para a direita: uma rotação de $90^\circ$, um escalonamento por 2 ao longo de $\mathbf{e}_1$ e por $1/2$ ao longo de $\mathbf{e}_2$, e um cisalhamento.](../img/mdl-prelim-linear-maps.svg)

<!--en:0ecd0b86-->
### Produtos Matriz–Matriz

<!--en:9c0abb6f-->
Dadas $\mathbf{A} \in \mathbb{R}^{m \times k}$ e $\mathbf{B} \in \mathbb{R}^{k \times n}$, seu produto matricial $\mathbf{C} = \mathbf{A}\mathbf{B} \in \mathbb{R}^{m \times n}$ tem elemento $(i, j)$ igual ao produto escalar da linha $i$ de $\mathbf{A}$ pela coluna $j$ de $\mathbf{B}$:

<!--en:32fdda9b-->
Podemos agora avaliar nosso classificador linear de 10 classes $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$ no minilote `X` de $256 \times 784$ e escolher a categoria de maior pontuação de cada imagem via `argmax` ao longo do eixo $1$:

<!--en:38effaa7-->
Multiplicar uma matriz $m \times k$ por uma matriz $k \times n$ calcula $mn$ produtos escalares de comprimento $k$, custando $\approx 2mkn$ FLOPs ($2 \times 256 \times 784 \times 10 \approx 4 \times 10^6$ FLOPs para `X @ W`, ou $2n^3$ FLOPs contra apenas $3n^2$ elementos na memória para duas matrizes $n \times n$; veja o :numref:`chap_performance`). Duas matrizes quadradas especiais reaparecem por toda a álgebra linear: a *matriz identidade* $\mathbf{I} \in \mathbb{R}^{n \times n}$ ($1$s na diagonal principal e $0$s fora dela), que deixa qualquer vetor inalterado ($\mathbf{I}\mathbf{x} = \mathbf{x}$), e a *inversa* $\mathbf{A}^{-1}$ de uma matriz invertível $\mathbf{A}$, definida por $\mathbf{A}^{-1}\mathbf{A} = \mathbf{A}\mathbf{A}^{-1} = \mathbf{I}$ (:numref:`subsec_mdl-inverses`).

<!--en:7e144df5-->
Modelos posteriores multiplicam toda uma pilha de matrizes de uma só vez, uma para cada exemplo do minilote. O operador `@` faz isso sem laço: em tensores com mais de dois eixos, ele multiplica ao longo dos dois últimos e faz broadcasting sobre os eixos iniciais (:numref:`subsec_broadcasting`). Onde `@` não se encaixa, `einsum` permite escrever a soma da :eqref:`eq_matmul` índice por índice. A string `'bil,lj->bij'` nomeia os eixos de cada fator e do resultado, e um índice ausente no resultado, aqui `l`, é somado. Empilhamos três múltiplos de `A` e multiplicamos todos por `B`:

<!--en:de5eb4a1-->
O resultado contém três produtos $2 \times 4$, um por matriz da pilha, e `einsum` coincide com `@` em todos os elementos.

<!--en:5c071cc4-->
## Normas

<!--en:9cdebe33-->
As *normas* medem a magnitude de um vetor ou de uma matriz, servindo no aprendizado de máquina tanto como *funções de perda* (medindo o erro de previsão $\hat{\mathbf{y}} - \mathbf{y}$) quanto como *penalidades de regularização* (restringindo a magnitude dos pesos).

<!--en:5343bea0-->
### Comprimento Euclidiano e Ângulo

<!--en:b17eba08-->
A *norma $\ell_2$* (ou *norma euclidiana*) de $\mathbf{x} \in \mathbb{R}^n$ é

<!--en:fc956649-->
frequentemente abreviada por $\|\mathbf{x}\|$. Para dois vetores planos $\mathbf{x}, \mathbf{y}$ separados por um ângulo $\theta$, igualar a lei dos cossenos $\|\mathbf{x} - \mathbf{y}\|^2 = \|\mathbf{x}\|^2 + \|\mathbf{y}\|^2 - 2\|\mathbf{x}\|\|\mathbf{y}\|\cos\theta$ à expansão bilinear $(\mathbf{x} - \mathbf{y})^\top(\mathbf{x} - \mathbf{y}) = \|\mathbf{x}\|^2 - 2\mathbf{x}^\top\mathbf{y} + \|\mathbf{y}\|^2$ produz (:numref:`fig_la_dot`)

<!--en:9894b2b0-->
Em dimensão arbitrária $d$, lemos a :eqref:`eq_dot_cos` no sentido inverso para definir a *similaridade de cosseno* entre vetores não nulos:

<!--en:a0f8c0a5-->
que depende apenas da direção e varia de $+1$ (alinhados), passando por $0$ (ortogonais), até $-1$ (opostos) (:numref:`fig_la_cosine`).

<!--en:86550ed3-->
![O produto escalar $\mathbf{x}^\top\mathbf{y} = \|\mathbf{x}\|\|\mathbf{y}\|\cos\theta$ é o comprimento de $\mathbf{x}$ vezes o comprimento com sinal $\|\mathbf{y}\|\cos\theta$ da projeção de $\mathbf{y}$ sobre a reta que passa por $\mathbf{x}$.](../img/linear-algebra-dot.svg)

<!--en:c8ee7197-->
![Dois vetores unitários em ângulo $\theta$: seu produto escalar é igual a $\cos\theta$, variando de $1$ (alinhados), passando por $0$ (perpendiculares), até $-1$ (opostos).](../img/mdl-prelim-cosine.svg)

<!--en:d016a4b3-->
A *desigualdade de Cauchy–Schwarz* garante que $|\mathbf{x}^\top\mathbf{y}| \leq \|\mathbf{x}\|\|\mathbf{y}\|$ (portanto $\cos\theta \in [-1, 1]$): para vetores unitários $\mathbf{u} = \mathbf{x}/\|\mathbf{x}\|$ e $\mathbf{v} = \mathbf{y}/\|\mathbf{y}\|$, expandir $0 \leq \|\mathbf{u} \mp \mathbf{v}\|^2 = 2 \mp 2\mathbf{u}^\top\mathbf{v}$ resulta em $|\mathbf{u}^\top\mathbf{v}| \leq 1$.

<!--en:b97a9d32-->
### As Normas $\ell_1$, $\ell_p$ e de Frobenius

<!--en:9ffe2932-->
A *norma $\ell_1$* (ou *distância de Manhattan*) soma os valores absolutos das componentes (:numref:`fig_la_norms`):

<!--en:1f37d52b-->
![A norma $\ell_2$ de $\mathbf{x}$ é o comprimento do caminho reto até $\mathbf{x}$; a norma $\ell_1$ é o comprimento do caminho ao longo da grade.](../img/linear-algebra-norms.svg)

<!--en:626727cd-->
Como $\ell_2$ eleva as componentes ao quadrado enquanto $\ell_1$ não o faz, a perda $\ell_1$ é mais robusta a grandes erros discrepantes, e penalidades $\ell_1$ sobre pesos levam pesos a zero exato (esparsidade). Ambas pertencem à família das *normas $\ell_p$* $\|\mathbf{x}\|_p = (\sum_{i=1}^n |x_i|^p)^{1/p}$ ($p \geq 1$), com $\|\mathbf{x}\|_\infty = \max_i |x_i|$ quando $p \to \infty$. Toda norma válida satisfaz (i) homogeneidade absoluta $\|\alpha\mathbf{x}\| = |\alpha|\|\mathbf{x}\|$, (ii) desigualdade triangular $\|\mathbf{x} + \mathbf{y}\| \leq \|\mathbf{x}\| + \|\mathbf{y}\|$ e (iii) definição positiva ($\|\mathbf{x}\| > 0$ para $\mathbf{x} \neq \mathbf{0}$).

<!--en:2913f1cb-->
Para uma matriz $\mathbf{A}$ de $m \times n$, a *norma de Frobenius* calcula a norma $\ell_2$ de seus $mn$ elementos:

<!--en:3f7ac19a-->
O PyTorch separa `torch.linalg.vector_norm` de `torch.linalg.matrix_norm`; esta última trata um tensor 3D como um lote de matrizes 2D.

<!--en:6149495a-->
## Autovetores e Autovalores

<!--en:d5e0b636-->
O que acontece quando uma rede de 50 camadas multiplica repetidamente um vetor de entrada $\mathbf{x}$ por matrizes? Um vetor não nulo $\mathbf{v} \neq \mathbf{0}$ é um *autovetor* de $\mathbf{A} \in \mathbb{R}^{n \times n}$ com *autovalor* escalar $\lambda$ se a multiplicação por $\mathbf{A}$ simplesmente reescalar $\mathbf{v}$ sem girá-lo:

<!--en:e072f8c3-->
Para nossa matriz simétrica $\mathbf{S} = \left[\begin{smallmatrix} 2 & 1 \\ 1 & 2 \end{smallmatrix}\right]$, $(1, 1)$ é um autovetor com $\lambda = 3$ e $(-1, 1)$ é um autovetor com $\lambda = 1$ (:numref:`fig_la_eigen`).

<!--en:248b1828-->
![Esquerda: $\mathbf{S}$ leva o círculo unitário (tracejado) em uma elipse cujos eixos são seus autovetores, esticados por $\lambda = 3$ e $\lambda = 1$, enquanto $\mathbf{e}_1$ é levado em $\mathbf{S}\mathbf{e}_1 = (2, 1)$. Direita: as direções de $\mathbf{S}^k\mathbf{e}_1$ para $k = 0, \ldots, 4$ aproximam-se do autovetor $(1, 1)$ associado ao maior autovalor.](../img/mdl-prelim-eigen.svg)

<!--en:d62cfc4f-->
Calculamos os autovalores e autovetores unitários de uma matriz real simétrica usando `linalg.eigh`:

<!--en:ef21e9f5-->
Pelo *teorema espectral* (:numref:`sec_mdl-eigendecompositions`), toda matriz real simétrica $\mathbf{A}$ de $n \times n$ possui $n$ autovalores reais e uma base ortonormal completa de autovetores $\mathbf{v}_1, \ldots, \mathbf{v}_n$. Expandir qualquer vetor $\mathbf{x} = \sum_{i=1}^n c_i \mathbf{v}_i$ (com $c_i = \mathbf{v}_i^\top \mathbf{x}$) resulta em

<!--en:9921cce4-->
Conforme $k$ cresce, o termo com o maior $|\lambda_i|$ domina: $\mathbf{A}^k\mathbf{x}$ alinha-se ao autovetor dominante e cresce por $\max_i |\lambda_i|$ a cada passo (*iteração de potência*). Para uma matriz simétrica, essa taxa de crescimento também é o maior fator pelo qual a matriz pode esticar qualquer vetor, sua *norma espectral* $\|\mathbf{A}\|_2 = \max_{\mathbf{x}\neq\mathbf{0}} \|\mathbf{A}\mathbf{x}\|/\|\mathbf{x}\|$.

<!--en:3abbe95e-->
Voltando ao nosso experimento mental de 50 camadas: para $\mathbf{M} = \left[\begin{smallmatrix} 1 & 0.1 \\ 0.1 & 1 \end{smallmatrix}\right]$, cujos autovalores $\lambda_1 = 1.1$ e $\lambda_2 = 0.9$ diferem de $1$ em apenas $10\%$, multiplicar seus dois autovetores unitários por $\mathbf{M}$ $50$ vezes amplifica o primeiro por $1.1^{50} \approx 117.4$ e encolhe o segundo para $0.9^{50} \approx 0.0052$:

<!--en:dd011050-->
As matrizes de pesos de uma rede não são simétricas, e a maioria nem sequer é quadrada. Os autovalores ainda nos dizem o quanto uma matriz dessas estica um vetor? Não dizem. Ambos os autovalores de $\mathbf{A} = \left[\begin{smallmatrix} 0 & 2 \\ 0 & 0 \end{smallmatrix}\right]$ valem $0$, e $\mathbf{A}^2 = \mathbf{0}$, mas ainda assim $\mathbf{A}$ leva $\mathbf{e}_2$ em $2\mathbf{e}_1$ e portanto dobra seu comprimento. Como $\|\mathbf{A}\mathbf{x}\|_2^2 = \mathbf{x}^\top\mathbf{A}^\top\mathbf{A}\mathbf{x}$, o estiramento é governado pela matriz simétrica $\mathbf{A}^\top\mathbf{A}$. As raízes quadradas de seus autovalores, $\sigma_i = \sqrt{\lambda_i(\mathbf{A}^\top\mathbf{A})}$, são os *valores singulares* de $\mathbf{A}$, e existem para toda matriz, quadrada ou não. Calculamo-los para $\mathbf{S}$ e para $\mathbf{A}$:

<!--en:01e9fe22-->
Para a matriz simétrica $\mathbf{S}$, os valores singulares são $3$ e $1$ (a menos de arredondamento), as magnitudes de seus autovalores: para uma matriz simétrica, as duas noções coincidem. Para $\mathbf{A}$, eles valem $2$ e $0$, e os autovalores de $\mathbf{A}^\top\mathbf{A}$ retornam os mesmos dois números em ordem crescente. O maior valor singular é a norma espectral de qualquer matriz. O número de valores singulares não nulos é seu *posto*, o número de direções independentes que sobrevivem à multiplicação, igual a um para $\mathbf{A}$. Ambos os fatos decorrem da decomposição em valores singulares (:numref:`sec_mdl-svd-low-rank`).

<!--en:4f7d783d-->
A menos que a matriz de pesos de cada camada mantenha os comprimentos dos vetores próximos de $1$ em média, as ativações e os gradientes *explodem* ou *desaparecem* exponencialmente com a profundidade (:numref:`sec_numerical_stability`).

<!--en:30ac03ff-->
## Resumo

<!--en:2339a129-->
A álgebra linear expressa de forma compacta modelos sobre minilotes inteiros: empilhar $256$ imagens achatadas como $\mathbf{X} \in \mathbb{R}^{256 \times 784}$ calcula todas as $2{,}560$ pontuações de categoria via $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$. As reduções agregam valores ao longo de eixos especificados (`keepdims=True` preserva o eixo com comprimento $1$ para broadcasting). Produtos escalares $\mathbf{x}^\top\mathbf{y} = \sum_i x_i y_i$ constroem produtos matriz–vetor $\mathbf{A}\mathbf{x}$ e produtos matriz–matriz $\mathbf{A}\mathbf{B}$ (custando $\approx 2mkn$ FLOPs). Normas ($\ell_2$, $\ell_1$, $\ell_p$, de Frobenius e espectral) medem magnitudes de vetores e matrizes, produtos escalares normalizados fornecem a similaridade de cosseno $\cos\theta = \mathbf{x}^\top\mathbf{y}/(\|\mathbf{x}\|\|\mathbf{y}\|)$ e autovetores ($\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$) explicam por que a multiplicação matricial repetida reescala componentes como $\lambda^k$. Para uma matriz que não é simétrica, os valores singulares medem o estiramento, e o maior deles é a norma espectral.

<!--en:2294243a-->
## Exercícios

<!--en:e403b4d6-->
1. **Transpostas e produtos matriciais.** Prove as seguintes identidades algébricas:
    1. Mostre que a transposta de um produto matricial inverte a ordem dos fatores: $(\mathbf{A}\mathbf{B})^\top = \mathbf{B}^\top\mathbf{A}^\top$ sempre que $\mathbf{A}\mathbf{B}$ estiver definido. (Escreva explicitamente o elemento $(i, j)$ de ambos os lados usando a :eqref:`eq_matmul`.)
    1. Mostre que, para *qualquer* matriz retangular $\mathbf{X} \in \mathbb{R}^{m \times n}$, o produto $\mathbf{X}\mathbf{X}^\top$ é sempre quadrado e simétrico (e analogamente para $\mathbf{X}^\top\mathbf{X}$). Para nosso minilote de imagens $\mathbf{X}$ de $256 \times 784$, qual é a forma de $\mathbf{X}\mathbf{X}^\top$, e o que seu elemento $(i, j)$ mede?

<!--en:6a7bcb2e-->
2. [code] **Prevendo formas de redução e broadcasting.** Sem executar código algum, preveja a forma (ou o erro) de cada expressão abaixo para `images` de forma $(256, 1, 28, 28)$ e `X` de forma $(256, 784)$, e depois verifique suas respostas em código:
    1. O que `len(images)` retorna? Quais são as formas de `images.sum(axis=(2, 3))` com `keepdims=False` versus `keepdims=True`? Qual das duas pode dividir `images` diretamente via broadcasting, e o que `images / images.sum(axis=(2, 3), keepdims=True)` calcula?
    1. O que acontece quando você avalia `X - X.mean(axis=1)` em nossa matriz `X` de $256 \times 784$, e como `keepdims=True` corrige o problema?
    1. Suponha agora que seu minilote contenha por acaso $n = 784$ imagens, de modo que `X` seja uma matriz quadrada $784 \times 784$. Mostre que `X - X.mean(axis=1)` é executada *sem levantar erro algum*. Escreva explicitamente o que o elemento $(i, j)$ de `X - X.mean(axis=1)` de fato calcula em termos dos elementos de `X`, e explique por que um bug silencioso de broadcasting em uma matriz quadrada é muito mais perigoso do que um erro de forma.
   :exlabel:`ex_linear-algebra-shape-prediction`

<!--en:16b2fba5-->
2. [code] **Prevendo formas de redução e broadcasting.** Sem executar código algum, preveja a forma (ou o erro) de cada expressão abaixo para `images` de forma $(256, 1, 28, 28)$ (convertido para `float32`) e `X` de forma $(256, 784)$, e depois verifique suas respostas em código:
    1. O que `len(images)` retorna? Quais são as formas de `tf.reduce_sum(images, axis=(2, 3))` com `keepdims=False` versus `keepdims=True`? Qual das duas pode dividir `images` diretamente via broadcasting, e o que `images / tf.reduce_sum(images, axis=(2, 3), keepdims=True)` calcula?
    1. O que acontece quando você avalia `X - tf.reduce_mean(X, axis=1)` em nossa matriz `X` de $256 \times 784$, e como `keepdims=True` corrige o problema?
    1. Suponha agora que seu minilote contenha por acaso $n = 784$ imagens, de modo que `X` seja uma matriz quadrada $784 \times 784$. Mostre que `X - tf.reduce_mean(X, axis=1)` é executada *sem levantar erro algum*. Escreva explicitamente o que o elemento $(i, j)$ de `X - tf.reduce_mean(X, axis=1)` de fato calcula em termos dos elementos de `X`, e explique por que um bug silencioso de broadcasting em uma matriz quadrada é muito mais perigoso do que um erro de forma.
   :exlabel:`ex_linear-algebra-shape-prediction`

<!--en:ea2255e8-->
3. **Quão mutuamente obtuso pode ser um conjunto de vetores?** As questões a seguir exploram quão negativos podem ser simultaneamente todos os produtos escalares par a par entre $k$ vetores.
    1. Três vetores $\mathbf{u}, \mathbf{v}, \mathbf{w} \in \mathbb{R}^2$ no plano podem satisfazer simultaneamente $\mathbf{u}^\top\mathbf{v} < 0$, $\mathbf{v}^\top\mathbf{w} < 0$ e $\mathbf{u}^\top\mathbf{w} < 0$? Forneça um exemplo numérico concreto, ou prove que nenhum existe.
    1. Suponha que $k \geq 2$ vetores unitários $\mathbf{u}_1, \ldots, \mathbf{u}_k \in \mathbb{R}^d$ ($d \geq k - 1$) estejam dispostos simetricamente de modo que todo par distinto tenha exatamente o mesmo produto escalar $\mathbf{u}_i^\top\mathbf{u}_j = c$ para todo $i \neq j$. Expandindo $0 \leq \|\mathbf{u}_1 + \cdots + \mathbf{u}_k\|_2^2$, prove que $c \geq -\frac{1}{k - 1}$. O que essa cota implica sobre a similaridade de cosseno par a par de $10$ modelos de classe de comprimento unitário em um classificador de 10 classes quando todos os $10$ modelos estão separados por ângulos iguais?

    *Adaptado de MIT 18.06, [Problem Set 1](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/22297c2a6dcf06d82e93ee4af115e91a_MIT18_06S10_pset1_s10_soln.pdf), Seção 1.2, Problema 28.*

<!--en:24c49717-->
1. [code] **Normas em múltiplos tensores de parâmetros.** As rotinas de norma vetorial introduzidas nesta seção também podem ser aplicadas a tensores de ordem superior.
    1. Avalie a norma vetorial com argumentos padrão em um tensor 3D de forma $(2, 3, 4)$, enuncie em palavras qual fórmula matemática ela calcula e confirme sua resposta elevando ao quadrado, somando e extraindo manualmente a raiz quadrada dos elementos.
    1. Uma rede neural profunda armazena seus parâmetros treináveis em uma lista de tensores de pesos e vieses de ordens e formas variadas. Ao monitorar o treinamento ou cortar gradientes (:numref:`sec_rnn-scratch`), frequentemente precisamos de uma única norma global $\ell_2$ de todos os parâmetros concatenados em um único vetor gigante. Expresse essa norma global $\ell_2$ em termos das normas individuais dos tensores sem achatar nem concatenar os tensores, e verifique sua fórmula em código sobre três tensores de formas $(3, 4)$, $(4,)$ e $(2, 3, 5)$.

<!--en:d06354fd-->
1. **Associatividade da multiplicação matricial e custo computacional.** Embora a multiplicação de matrizes seja associativa, isto é, $(\mathbf{A}\mathbf{B})\mathbf{C} = \mathbf{A}(\mathbf{B}\mathbf{C})$ matematicamente, a ordem em que você agrupa por parênteses uma cadeia de produtos matriciais pode alterar seu custo computacional em ordens de grandeza. Dadas $\mathbf{A} \in \mathbb{R}^{1000 \times 50000}$, $\mathbf{B} \in \mathbb{R}^{50000 \times 20}$ e $\mathbf{C} \in \mathbb{R}^{20 \times 10000}$, calcule a contagem total de FLOPs e o número de elementos na matriz intermediária do produto sob $(\mathbf{A}\mathbf{B})\mathbf{C}$ e sob $\mathbf{A}(\mathbf{B}\mathbf{C})$. Por quais fatores as duas ordens de avaliação diferem em trabalho aritmético e em memória intermediária?

<!--en:561876fb-->
1. [code] **Matriz de distâncias euclidianas entre todos os pares sem laços.** ● Dadas duas coleções de $50$ vetores em $\mathbb{R}^8$ empilhadas como as linhas de $\mathbf{X} \in \mathbb{R}^{50 \times 8}$ e $\mathbf{Y} \in \mathbb{R}^{50 \times 8}$, queremos calcular a matriz $50 \times 50$ $\mathbf{D}$ das distâncias euclidianas quadráticas $D_{ij} = \|\mathbf{x}_i - \mathbf{y}_j\|_2^2$ sem laços em Python:
    1. Calcule $\mathbf{D}$ primeiro via broadcasting 3D: remodele $\mathbf{X}$ para $(50, 1, 8)$ e $\mathbf{Y}$ para $(1, 50, 8)$, subtraia, eleve ao quadrado e some ao longo do último eixo. Em segundo lugar, calcule $\mathbf{D}$ via expansão quadrática $\|\mathbf{x}_i - \mathbf{y}_j\|_2^2 = \|\mathbf{x}_i\|_2^2 + \|\mathbf{y}_j\|_2^2 - 2\mathbf{x}_i^\top\mathbf{y}_j$, o que exige apenas reduções de norma por linha, broadcasting 2D e uma única multiplicação matricial $\mathbf{X}\mathbf{Y}^\top$. Verifique que ambos os resultados coincidem até a precisão de ponto flutuante.
    1. Quando $\mathbf{X}$ e $\mathbf{Y}$ contêm cada uma $10{,}000$ vetores em $\mathbb{R}^{128}$, quantos números intermediários em ponto flutuante o método de broadcasting 3D precisa alocar em comparação com o método por produto matricial? Qual método você deve usar em larga escala?
    1. Explique por que o arredondamento em ponto flutuante em $\|\mathbf{x}_i\|_2^2 + \|\mathbf{y}_j\|_2^2 - 2\mathbf{x}_i^\top\mathbf{y}_j$ pode ocasionalmente produzir números negativos minúsculos (como $-10^{-7}$) quando $\mathbf{x}_i = \mathbf{y}_j$, e mostre como limitar inferiormente a saída antes de extrair a raiz quadrada.

    *Adaptado de Stanford CS231n, [Assignment 1](https://cs231n.github.io/assignments2026/assignment1/) (distâncias de $k$ vizinhos mais próximos), e fast.ai, [Deep Learning from the Foundations](https://github.com/fastai/course-v3/blob/master/files/dl-2019/notes/notes-2-8.md), Lição 8.*

<!--en:ffed3a72-->
1. [code] **Iteração de potência e taxa de convergência.** ● Implemente a iteração de potência normalizada, atualizando repetidamente $\mathbf{v}_{k+1} = \mathbf{A}\mathbf{v}_k / \|\mathbf{A}\mathbf{v}_k\|_2$ a partir de um vetor unitário aleatório $\mathbf{v}_0$, sobre a matriz simétrica $3 \times 3$

   $$\mathbf{A} = \begin{bmatrix} 1 & 2 & 3 \\ 2 & 0 & 4 \\ 3 & 4 & 5 \end{bmatrix}.$$

    1. Registre a primeira iteração $k$ na qual a similaridade absoluta de cosseno $|\mathbf{v}_k^\top \mathbf{v}_{k-1}|$ entre iterados consecutivos excede $0.999$. Compare seu vetor convergido $\mathbf{v}_k$ com o autovetor dominante retornado por `eigh(A)`, e explique por que os dois vetores podem diferir por um sinal global $\pm 1$.
    1. A cada passo, meça o seno do ângulo entre $\mathbf{v}_k$ e o autovetor dominante verdadeiro $\mathbf{u}_{\max}$, $\sin\theta_k = \sqrt{1 - (\mathbf{v}_k^\top \mathbf{u}_{\max})^2}$, e calcule a razão de contração por passo $\sin\theta_{k+1} / \sin\theta_k$. Expresse essa razão assintótica em termos dos autovalores de $\mathbf{A}$ usando a :eqref:`eq_matrix_power`, e utilize-a para explicar por que a iteração de potência convergiu em tão poucos passos.
    1. Execute agora a iteração de potência na matriz deslocada $\mathbf{B} = \mathbf{A} - 9\mathbf{I}$. Para qual autovalor e autovetor de $\mathbf{A}$ a iteração de potência converge agora, o que acontece com o sinal de iterados consecutivos $\mathbf{v}_k$ e $\mathbf{v}_{k+1}$, e por quê?

    *Adaptado de MIT 18.06, [Problem Set 1](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/22297c2a6dcf06d82e93ee4af115e91a_MIT18_06S10_pset1_s10_soln.pdf), Seção 2.1, Problemas 29–30.*

<!--en:1743a7e9-->
[Discussões](https://d2l.discourse.group/t/30)

<!--en:d3a8635e-->
[Discussões](https://d2l.discourse.group/t/31)

<!--en:a8812ecb-->
[Discussões](https://d2l.discourse.group/t/196)

<!--en:cf6c98e6-->
[Discussões](https://d2l.discourse.group/t/17968)

<!--en:375e7c9a-->
Álgebra Linear: O Motor Computacional do Aprendizado Profundo<br>**tensores e simetria · reduções por eixo · projeções e produtos matriciais · normas · dinâmica espectral**

<!--en:e3ca9289-->
::: {.slide title="Por Que a Álgebra Linear Impulsiona o Aprendizado Profundo"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:17e9bb10-->
- **Alternância entre mapas lineares e não lineares:** toda camada densa, convolucional e de atenção alterna entre **transformações lineares** ($\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$) e **ativações não lineares**.

<!--en:4d810f12-->
- **De vetores isolados a lotes em hardware:** empilhar $256$ imagens achatadas do Fashion-MNIST em $\mathbf{X} \in \mathbb{R}^{256 \times 784}$ e $10$ modelos de classe em $\mathbf{W} \in \mathbb{R}^{784 \times 10}$ executa $256$ avaliações como **um único produto matricial** nos Tensor Cores da GPU.

<!--en:3eae8dd3-->
- **Formas e custo previsíveis:** a forma de saída $(256, 10)$ e o trabalho ($2 \times 256 \times 784 \times 10 \approx 4.0 \times 10^6\text{ FLOPs}$) são conhecidos antes da execução.

<!--en:5ee600cb-->
::: {.slide title="Escalares, Vetores e Dimensionalidade vs. Ordem de um Tensor"}

<!--en:b47479c8-->
[Blocos Fundamentais]{.kicker}

<!--en:3cca4604-->
- **Escalares ($x \in \mathbb{R}$):** tensores de ordem $0^\textrm{th}$ com forma vazia `()` (por exemplo, perda $\mathcal{L}$ ou taxa de aprendizado $\eta$).

<!--en:a2ecb13e-->
- **Vetores ($\mathbf{x} \in \mathbb{R}^d$):** tensores de ordem $1^\textrm{st}$ com forma `(d,)`, tratados matematicamente como vetores coluna $\mathbf{x} = [x_1, \ldots, x_d]^\top$.

<!--en:e6868c4a-->
- **Armadilha terminológica:** a **dimensionalidade** $d$ de um vetor é seu comprimento ao longo do eixo 0 (`len(x)`), ao passo que a **ordem** de um tensor é seu número de eixos (`ndim`). Um vetor $784$-D é um tensor de ordem $1^\textrm{st}$.

<!--en:b2da0c9f-->
::: {.slide title="Matrizes, Transposição e Simetria"}

<!--en:a1481f02-->
[Representações 2D]{.kicker}

<!--en:1815c456-->
- **Matrizes de projeto ($\mathbf{X} \in \mathbb{R}^{n \times d}$):** armazenam um exemplo por linha $i$ e uma característica por coluna $j$.

<!--en:889ecfb2-->
- **Transposta ($[\mathbf{A}^\top]_{ij} = a_{ji}$):** reflete os elementos em torno da diagonal principal, convertendo $(m, n) \to (n, m)$.

<!--en:daf1a779-->
- **Simétricas ($\mathbf{S} = \mathbf{S}^\top$):** covariâncias $\frac{1}{n}\mathbf{X}^\top\mathbf{X}$ e hessianas $\nabla^2 \mathcal{L}$.

<!--en:36dfe6ca-->
::: {.slide title="Tensores de Ordem Superior e Aritmética Elemento a Elemento (Hadamard)"}

<!--en:8b9aed76-->
[Tensores e Produto de Hadamard]{.kicker}

<!--en:52cb22fd-->
- **Tensores de ordem superior:** sequências 3D de tokens `(B, T, d)` e imagens 4D `(256, 1, 28, 28)` desdobram-se em matrizes 2D via `reshape(256, -1)`.

<!--en:d579cab2-->
- **Produto de Hadamard ($\mathbf{A} \odot \mathbf{B}$, `A * B`):** multiplica elementos correspondentes $[\mathbf{A} \odot \mathbf{B}]_{ij} = a_{ij} b_{ij}$ em portas multiplicativas (LSTMs, SwiGLU), distinto do produto matricial `A @ B`.

<!--en:57b5e3d0-->
::: {.slide title="Reduções por Eixo: Colapsando Dimensões"}

<!--en:412006fb-->
[Reduções]{.kicker}

<!--en:5350aca3-->
- Reduções (`.sum()`, `.mean()`) agregam elementos ao longo de um eixo escolhido e **removem esse eixo da forma**:
  - **Todos os eixos (`A.sum()`):** colapsa `(2, 3) -> ()`, um escalar.
  - **Ao longo das linhas (`axis=0`):** $c_j = \sum_{i=1}^m a_{ij}$ deixa totais por coluna com forma **`(3,)`**.
  - **Ao longo das colunas (`axis=1`):** $r_i = \sum_{j=1}^n a_{ij}$ deixa totais por linha com forma **`(2,)`**.

<!--en:4d4b8410-->
::: {.slide title="Somas sem Redução de Eixo (keepdims=True) e Normalização por Broadcasting"}

<!--en:de5a2274-->
[Redução + Broadcasting]{.kicker}

<!--en:a3d926ef-->
- **Por que `A / A.sum(axis=1)` falha:** dividir `(2, 3)` por `(2,)` alinha pela direita como `(2, 3)` vs. `(1, 2)` — as dimensões finais $3 \neq 2$ colidem.

<!--en:89e78bf5-->
- **`keepdims=True` preserva comprimento 1 (`(2, 1)`):** agora `A / sum_A` faz broadcasting pelas colunas para que cada linha some $1$ (**softmax**, **atenção**).

<!--en:92140e49-->
- **Centralizando $\mathbf{X} \in \mathbb{R}^{256 \times 784}$:** médias por pixel (`axis=0`, `(784,)`) fazem broadcasting direto; médias por imagem (`axis=1`, `(256, 1)`) exigem `keepdims=True` (**LayerNorm**).

<!--en:4a076fd7-->
::: {.slide title="O Produto Escalar: Somas Ponderadas e Projeção Geométrica"}

<!--en:fc1c769f-->
[Produtos Internos]{.kicker}

<!--en:7f04b0d4-->
- Dados $\mathbf{x}, \mathbf{y} \in \mathbb{R}^d$, seu **produto escalar** (produto interno) soma os produtos das coordenadas correspondentes:
  $$\mathbf{x}^\top \mathbf{y} = \langle \mathbf{x}, \mathbf{y} \rangle = \sum_{i=1}^{d} x_i y_i = \|\mathbf{x}\|_2 \|\mathbf{y}\|_2 \cos\theta$$

<!--en:57eda7b1-->
- **Papel no aprendizado profundo:** a pré-ativação de um único neurônio $\mathbf{w}^\top \mathbf{x} + b$ é um produto escalar deslocado; quando $w_i \geq 0$ e $\sum_i w_i = 1$, $\mathbf{w}^\top \mathbf{x}$ calcula uma média ponderada convexa.

<!--en:a866b490-->
::: {.slide title="Similaridade de Cosseno e a Desigualdade de Cauchy–Schwarz"}

<!--en:3dda3eba-->
[Ângulos em Altas Dimensões]{.kicker}

<!--en:5e1a83b4-->
- Dividir pelos comprimentos euclidianos define a **similaridade de cosseno** em qualquer dimensão $d$:
  $$\cos\theta = \frac{\mathbf{x}^\top \mathbf{y}}{\|\mathbf{x}\|_2 \|\mathbf{y}\|_2} \in [-1, 1]$$

<!--en:3a97012c-->
- **Invariância de escala:** reescalar o brilho ou a magnitude do embedding (`2 * x`) deixa $\cos\theta$ inalterado — tornando-o a medida padrão de similaridade para embeddings de tokens, imagens e recuperação.

<!--en:2e7af27c-->
- **Cauchy–Schwarz ($|\mathbf{x}^\top\mathbf{y}| \leq \|\mathbf{x}\|_2\|\mathbf{y}\|_2$):** decorre diretamente de $0 \leq \|\mathbf{u} \mp \mathbf{v}\|_2^2 = 2 \mp 2\mathbf{u}^\top\mathbf{v}$ em vetores unitários $\mathbf{u}, \mathbf{v}$.

<!--en:5361ae52-->
::: {.slide title="Produtos Matriz–Vetor: Mapas Lineares em Espaços de Características"}

<!--en:43ed7a0c-->
[Produtos Matriz–Vetor]{.kicker}

<!--en:d0b78abd-->
- Uma matriz $\mathbf{A} \in \mathbb{R}^{m \times n}$ define um mapa linear $\mathbb{R}^n \to \mathbb{R}^m$, com duas visões complementares:
  1. **Por linhas ($m$ produtos escalares em paralelo):** $[\mathbf{A}\mathbf{x}]_i = \mathbf{a}_i^\top \mathbf{x}$ projeta a entrada $\mathbf{x}$ sobre cada um dos $m$ modelos de linha de $\mathbf{A}$.
  2. **Por colunas (combinação da base):** $\mathbf{A}\mathbf{x} = \sum_{j=1}^n x_j \mathbf{a}_{:,j}$ forma uma combinação linear das colunas de $\mathbf{A}$ ponderada pelas coordenadas de $\mathbf{x}$.

<!--en:c18351a7-->
::: {.slide title="Visão Geométrica: Como as Matrizes Transformam o Espaço"}

<!--en:34234143-->
[Geometria Linear]{.kicker}

<!--en:f40b1d19-->
- Como $\mathbf{A}\mathbf{e}_j$ extrai a coluna $j^\textrm{th}$ de $\mathbf{A}$, as colunas mostram onde aterrissam os vetores da base canônica $\mathbf{e}_1, \mathbf{e}_2$:
  - **Rotações, reescalonamentos de eixos e cisalhamentos** deformam o quadrado unitário tracejado no paralelogramo gerado por $\mathbf{A}\mathbf{e}_1$ e $\mathbf{A}\mathbf{e}_2$.
  - Ao longo das camadas de uma rede neural, cada matriz de pesos $\mathbf{W}$ gira, estica e projeta o espaço de características para que classes entrelaçadas tornem-se linearmente separáveis.

<!--en:5a5f4987-->
::: {.slide title="Multiplicação Matriz–Matriz: Processando Camadas Lineares em Lote"}

<!--en:ec5e4916-->
[Produtos Matriz–Matriz]{.kicker}

<!--en:44e5aac2-->
- Para $\mathbf{A} \in \mathbb{R}^{m \times k}$ e $\mathbf{B} \in \mathbb{R}^{k \times n}$, $\mathbf{C} = \mathbf{A}\mathbf{B} \in \mathbb{R}^{m \times n}$ (`A @ B`) calcula $mn$ produtos escalares de comprimento $k$:
  $$c_{ij} = \mathbf{a}_i^\top \mathbf{b}_{:,j} = \sum_{l=1}^{k} a_{il}\, b_{lj}$$

<!--en:14b7fe90-->
- **Regra de forma:** $(m, k) \times (k, n) \to (m, n)$ — as dimensões internas $k$ devem coincidir e se contraem.

<!--en:a67cd923-->
- **Processamento em lote de um classificador de 10 classes ($\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$):** `(256, 784) @ (784, 10) + (10,) -> (256, 10)` avalia todos os $2{,}560$ logits de uma só vez; `argmax` ao longo do eixo 1 prevê a classe de cada imagem:

<!--en:0bdf452c-->
::: {.slide title="Complexidade Computacional e Intensidade Aritmética da Multiplicação Matricial"}

<!--en:e7fe691c-->
[Sistemas e FLOPs]{.kicker}

<!--en:311c2dee-->
- **Contagem de FLOPs:** multiplicar $(m, k) \times (k, n)$ calcula $mn$ produtos escalares de comprimento $k$, custando **$\approx 2mkn\text{ FLOPs}$**.

<!--en:8d62184e-->
- **$O(n^2)$ bytes vs. $O(n^3)$ FLOPs:** operações elemento a elemento ($0.33\text{ FLOP/el}$) e produtos matriz–vetor com um único vetor ($2\text{ FLOP/el}$) ficam limitados pela largura de banda da HBM.

<!--en:652c5047-->
- **Por que processamos em lote:** agrupar vetores em uma matriz $\mathbf{X}\mathbf{W}$ eleva a intensidade aritmética para $O(n)$ ($2{,}730\text{ FLOP/el}$ em $n=4096$), saturando os Tensor Cores da GPU.

<!--en:8631da31-->
::: {.slide title="Teste de Conceitos: Prevendo Formas de Redução, Broadcasting e Multiplicação Matricial"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:2d84dbac-->
Dados o minilote achatado `X` de forma `(256, 784)` e a matriz de pesos `W_T` armazenada por linhas com forma `(10, 784)`:

<!--en:5fc52908-->
1. Por que `X @ W_T` falha, e qual expressão calcula a matriz de logits `(256, 10)`?

<!--en:0788f94f-->
2. Quais são as formas de `X.sum(axis=0)` e `X.sum(axis=1, keepdims=True)`?

<!--en:304dc4e8-->
3. Suponha que um minilote contenha por acaso $n = 784$ imagens, de modo que `X` seja quadrada `(784, 784)`. O que acontece se você avaliar `X - X.mean(axis=1)` *sem* `keepdims=True`?

<!--en:557b98b6-->
**Respostas:**

<!--en:1039b8e9-->
1. As dimensões internas $784 \neq 10$ são incompatíveis; transpor via **`X @ W_T.T`** alinha `(256, 784) @ (784, 10) -> (256, 10)`.

<!--en:e627917e-->
2. `X.sum(axis=0)` tem forma **`(784,)`** (totais por pixel); `X.sum(axis=1, keepdims=True)` tem forma **`(256, 1)`** (totais por imagem).

<!--en:4c5a1955-->
3. **Bug silencioso de broadcasting:** `X.mean(axis=1)` tem forma `(784,)`, que se alinha pela direita como `(1, 784)` e subtrai *a média da imagem $j$ do pixel $j$ de todas as imagens* sem levantar erro.

<!--en:7d06e264-->
::: {.slide title="Normas Vetoriais e Matriciais: Medindo Magnitude"}

<!--en:b39d105e-->
[Normas]{.kicker}

<!--en:a19b37a7-->
- Toda norma $\|\cdot\|$ satisfaz $\|\alpha\mathbf{x}\| = |\alpha|\|\mathbf{x}\|$, $\|\mathbf{x} + \mathbf{y}\| \leq \|\mathbf{x}\| + \|\mathbf{y}\|$ e $\|\mathbf{x}\| > 0$ para $\mathbf{x} \neq \mathbf{0}$:
  - **Euclidiana ($\ell_2$):** $\|\mathbf{x}\|_2 = \sqrt{\sum_i x_i^2}$ (para $(3, -4)$, $\|\mathbf{x}\|_2 = 5$).
  - **Manhattan ($\ell_1$):** $\|\mathbf{x}\|_1 = \sum_i |x_i|$ (para $(3, -4)$, $\|\mathbf{x}\|_1 = 7$).
  - **$\ell_p$ e Frobenius:** $\|\mathbf{x}\|_p = (\sum_i |x_i|^p)^{1/p}$, $\|\mathbf{A}\|_\textrm{F} = \sqrt{\sum_{i,j} a_{ij}^2}$.

<!--en:e2f67264-->
::: {.slide title="Por Que a Escolha da Norma Importa: Discrepantes, Decaimento de Pesos e Esparsidade"}

<!--en:e6689021-->
[Normas no Aprendizado de Máquina]{.kicker}

<!--en:25657f5a-->
- **Valores discrepantes (perda $\ell_2^2$ vs. $\ell_1$):** em $\mathbf{r} = (1, -1, 1, -1, 10)$, o único valor discrepante $10$ domina **$96\%$** de $\|\mathbf{r}\|_2^2$ (inclinação $2r$), contra **$71\%$** de $\|\mathbf{r}\|_1$ (inclinação limitada $\pm 1$).

<!--en:f2189057-->
- **Decaimento de pesos ($\frac{\lambda}{2}\|\mathbf{W}\|_\textrm{F}^2$):** a bola redonda $\ell_2$ encolhe os pesos suavemente em direção a zero.

<!--en:130d50e6-->
- **Esparsidade ($\lambda\|\mathbf{w}\|_1$):** os cantos agudos nos eixos do losango $\ell_1$ levam pesos irrelevantes a **zero exato**.

<!--en:a04776c7-->
::: {.slide title="Autodecomposição: Direções Invariantes e o Teorema Espectral"}

<!--en:54cce930-->
[Autodecomposição]{.kicker}

<!--en:1465fe79-->
- Um vetor não nulo $\mathbf{v}$ é um **autovetor** de $\mathbf{A} \in \mathbb{R}^{n \times n}$ com **autovalor** $\lambda$ se $\mathbf{A}\mathbf{v} = \lambda \mathbf{v} \Longrightarrow \mathbf{A}^k \mathbf{v} = \lambda^k \mathbf{v}$.

<!--en:d2bdf815-->
- **Teorema espectral:** toda matriz real simétrica $\mathbf{S} = \mathbf{S}^\top$ possui $n$ **autovalores reais** e uma **autobase ortonormal** (`linalg.eigh`).

<!--en:8efc277b-->
::: {.slide title="Iteração de Potência e a Norma Espectral"}

<!--en:bfa75699-->
[Multiplicação Matricial Repetida]{.kicker}

<!--en:5ef7357f-->
- Expandir qualquer entrada $\mathbf{x} = \sum_{i=1}^n c_i \mathbf{v}_i$ na autobase ortonormal mostra como evolui a multiplicação repetida:
  $$\mathbf{A}^k \mathbf{x} = \sum_{i=1}^n c_i \lambda_i^k \mathbf{v}_i$$

<!--en:4bc6f80d-->
- **Iteração de potência:** conforme $k$ cresce, o termo com o maior $|\lambda_i|$ domina — alinhando $\mathbf{A}^k\mathbf{x}$ ao autovetor dominante e esticando sua norma por $\max_i |\lambda_i|$ a cada passo.

<!--en:345f04ce-->
- Para $\mathbf{A}$ simétrica, $\max_i |\lambda_i|$ coincide com a **norma espectral** $\|\mathbf{A}\|_2 = \max_{\mathbf{x}\neq\mathbf{0}} \|\mathbf{A}\mathbf{x}\|_2 / \|\mathbf{x}\|_2$ (fator máximo de estiramento).

<!--en:ca91fb4d-->
::: {.slide title="Dinâmica Espectral em Redes Profundas: Sinais Explosivos e Desvanecentes"}

<!--en:e4de5c27-->
[Por Que Inicialização e Normalização Importam]{.kicker}

<!--en:e5f6e025-->
- Ao longo de $L = 50$ camadas, mesmo um desvio de $10\%$ nos autovalores ($\lambda_1 = 1.1$, $\lambda_2 = 0.9$) explode como $1.1^{50} \approx \mathbf{117.4\times}$ ou desaparece como $0.9^{50} \approx \mathbf{0.0052\times}$.

<!--en:4e5674a7-->
- Manter os fatores de estiramento de cada camada (seus valores singulares) próximos de $1$ motiva a **inicialização de Xavier/He**, as **conexões residuais** e a **LayerNorm**.

<!--en:dc9c827f-->
::: {.slide title="Resumo: Operações de Álgebra Linear, Formas e Papéis"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:78c9afef-->
| Operação | Forma | Regra de forma | FLOPs | Papel no aprendizado profundo |

<!--en:34b7c196-->
| **Produto de Hadamard** | $\mathbf{A} \odot \mathbf{B}$ (`A * B`) | $(m, n) \to (m, n)$ | $mn$ | Portas em LSTMs, SwiGLU, máscaras |

<!--en:df28d43e-->
| **Redução por eixo** | `sum(axis=1, keepdims=True)` | $(m, n) \to (m, 1)$ | $mn$ | Normalização softmax, LayerNorm |

<!--en:27eb2724-->
| **Produto escalar e cosseno** | $\mathbf{x}^\top\mathbf{y} = \|\mathbf{x}\|_2\|\mathbf{y}\|_2\cos\theta$ | $(d,), (d,) \to ()$ | $2d$ | Logit de neurônio, similaridade consulta–chave |

<!--en:b49749e0-->
| **Matriz–vetor** | $\mathbf{A}\mathbf{x}$ (`A @ x`) | $(m, n) \times (n,) \to (m,)$ | $2mn$ | Mapa linear de um único exemplo |

<!--en:20ce1c9b-->
| **Matriz–matriz** | $\mathbf{C} = \mathbf{X}\mathbf{W}$ (`X @ W`) | $(n, k) \times (k, m) \to (n, m)$ | $2nkm$ | Camadas densas e de atenção em lote |

<!--en:2b77318a-->
| **Normas ($\ell_2, \ell_1, \textrm{F}$)** | $\|\mathbf{x}\|_2, \|\mathbf{x}\|_1, \|\mathbf{W}\|_\textrm{F}$ | Qualquer tensor $\to ()$ | $2N$ | Perda MSE/MAE, decaimento de pesos, corte |

<!--en:555bc743-->
| **Autodecomposição** | $\mathbf{A}\mathbf{v} = \lambda\mathbf{v} \Rightarrow \mathbf{A}^k\mathbf{v} = \lambda^k\mathbf{v}$ | $(n, n) \to (\lambda_i, \mathbf{v}_i)$ | $O(n^3)$ | Sinais explosivos/desvanecentes, curvatura |
