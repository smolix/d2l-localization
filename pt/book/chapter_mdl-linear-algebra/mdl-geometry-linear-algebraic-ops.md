<!--en:9c9d630d-->
# Vetores, Ângulos e Projeções

<!--en:5bc50d68-->
Ao longo dos capítulos de *Fundamentos*, representamos cada entrada como um vetor: uma imagem tornou-se uma lista de valores de pixels e uma palavra tornou-se um embedding. No fundo, modelos de aprendizado de máquina executam três operações geométricas sobre esses vetores. Eles os *comparam*, como quando medimos se dois embeddings são semelhantes; os *ajustam*, como quando buscamos a combinação de características que melhor aproxima um conjunto de alvos; e os *separam*, como quando um classificador decide de que lado de uma fronteira cai uma entrada. No plano bidimensional, cada uma dessas operações corresponde a uma imagem familiar de comprimentos, ângulos e sombras. Entradas reais, contudo, vivem em espaços de centenas ou milhares de dimensões que ninguém consegue desenhar. Será que essas imagens geométricas ainda fazem sentido lá?

<!--en:7ee4d288-->
Distinguir camisetas de calças oferece um teste concreto. Cada imagem $28 \times 28$ do Fashion-MNIST (:numref:`sec_fashion_mnist`) é uma lista de $784$ intensidades de pixels, sendo portanto um ponto em $\mathbb{R}^{784}$. Considere a regra mais simples imaginável: calcule a camiseta média e a calça média, e atribua cada nova imagem à média que estiver mais próxima. No plano, “mais próxima” é algo que podemos verificar a olho nu; em $\mathbb{R}^{784}$, torna-se um cálculo que exige um único produto escalar por imagem. Nas $2{,}000$ imagens de teste dessas duas classes, essa regra acerta cerca de $92\%$ das vezes. O fato de uma regra tão simples funcionar tão bem indica que as duas nuvens de pontos estão bem separadas e que noções geométricas como distância continuam significativas mesmo onde não podemos vê-las.

<!--en:cbcdeee9-->
O que leva a geometria do plano para dimensões arbitrárias é o produto escalar. Comprimentos são raízes quadradas de produtos escalares, a sombra de um vetor sobre outro é uma razão de produtos escalares, e o ângulo entre dois vetores define-se diretamente a partir deles. Desenvolvemos essa geometria em três etapas. Primeiro, estudamos um par de vetores: a projeção sobre uma reta, o ângulo entre eles e a desigualdade de Cauchy–Schwarz, que a :numref:`sec_linear-algebra` demonstrou algebricamente e que demonstramos novamente aqui a partir de um triângulo retângulo. Segundo, introduzimos a linguagem de subespaços (espaço gerado, independência, base e dimensão) na qual o restante do capítulo se apoia, e resolvemos mínimos quadrados como uma projeção, tendo a fatoração QR como ferramenta computacional. Terceiro, levamos essas ideias a imagens de alta dimensão, perguntando quão semelhantes são vetores sem relação entre si em $\mathbb{R}^d$ e interpretando um classificador linear como um hiperplano.

<!--en:0182e39c-->
Três resultados destacam-se acima dos demais: o resíduo de uma projeção é ortogonal à reta ou ao subespaço sobre o qual projetamos, sendo exatamente isso que torna a projeção o ponto mais próximo; a desigualdade de Cauchy–Schwarz, que garante que ângulos continuem bem definidos em qualquer dimensão; e a escala típica $1/\sqrt{d}$ do cosseno entre direções aleatórias em $\mathbb{R}^d$. À parte o carregamento do conjunto de dados, todo o código desta seção usa apenas NumPy puro e roda de forma idêntica entre frameworks.

<!--en:43823348-->
## Vetores e Sua Geometria

<!--en:d7802703-->
### Pontos e Direções

<!--en:cb61033d-->
Podemos enxergar um vetor de duas maneiras complementares. Visto como *ponto*, $\mathbf{v} = (3, 2)$ marca a posição $3$ unidades à direita da *origem* e $2$ unidades para cima. Esse ponto de vista transforma todo um conjunto de dados em uma nuvem de pontos, convertendo uma tarefa de classificação como separar camisetas de calças no problema geométrico de separar duas nuvens. Visto como *direção* (ou deslocamento), o mesmo vetor nos instrui a avançar $3$ passos para a direita e $2$ passos para cima. Como um deslocamento pode partir de qualquer lugar, todas as setas paralelas na :numref:`fig_mdl-la-vectors` representam o mesmo vetor.

<!--en:95cb6fca-->
![Duas maneiras de ler um vetor: como um *ponto* de coordenadas $(x, y)$ (à esquerda) ou como uma *direção*, uma seta que pode começar em qualquer lugar, de modo que todas as setas exibidas representam o mesmo vetor $(3, 2)$ (à direita).](../img/mdl-la-vectors.svg)

<!--en:6427ec43-->
A visão como direção torna imediata a soma de vetores: siga a primeira seta e, a partir de sua ponta, siga a segunda, como mostra a :numref:`fig_mdl-la-vector-add`.

<!--en:32984767-->
![Soma de vetores visualizada ponta com origem: siga a primeira seta e, em seguida, siga a segunda a partir de onde a primeira termina.](../img/mdl-la-vector-add.svg)

<!--en:5e069ed1-->
A subtração funciona da mesma maneira. Como $\mathbf{u} = \mathbf{v} + (\mathbf{u}-\mathbf{v})$, a diferença $\mathbf{u}-\mathbf{v}$ é simplesmente a seta de deslocamento que leva do ponto $\mathbf{v}$ ao ponto $\mathbf{u}$.

<!--en:63536ed4-->
Todo o restante desta seção nasce de uma única operação, o *produto escalar* introduzido na :numref:`sec_linear-algebra`. Dados dois vetores $\mathbf{u}, \mathbf{v} \in \mathbb{R}^d$, ele multiplica seus elementos correspondentes e soma os resultados:

<!--en:d4c9e49e-->
Como o produto escalar é simétrico, $\mathbf{u}^\top\mathbf{v} = \mathbf{v}^\top\mathbf{u}$, muitas vezes o escrevemos como $\mathbf{u}\cdot\mathbf{v}$: usando o ponto quando imaginamos duas setas e a transposta quando o produto aparece dentro de uma expressão matricial. Para $\mathbf{u} = (1, 3)$ e $\mathbf{v} = (2, 1)$, temos $\mathbf{u}\cdot\mathbf{v} = 2 + 3 = 5$, e o comprimento ao quadrado de $\mathbf{u}$ é $\mathbf{u}\cdot\mathbf{u} = 1 + 9 = 10$.

<!--en:4f07e707-->
### Projeção sobre uma Reta

<!--en:fb98743b-->
Quanto de um vetor $\mathbf{v}$ aponta na direção de outro vetor $\mathbf{w}$? Equivalentemente, qual múltiplo escalar $t\mathbf{w}$ chega mais perto de $\mathbf{v}$? Esse é o problema de ajuste mais simples da álgebra linear: aproximamos $\mathbf{v}$ usando uma única direção e procuramos o melhor coeficiente $t$.

<!--en:7fb2c9c3-->
Testemos isso em nosso par $\mathbf{v} = (1, 3)$ e $\mathbf{w} = (2, 1)$ experimentando alguns valores de $t$. Para $t = 1$, o erro $\mathbf{v} - t\mathbf{w} = (-1, 2)$ tem comprimento ao quadrado $5$. Para $t = 0.5$, o erro é $(0, 2.5)$ com comprimento ao quadrado $6.25$; para $t = 1.5$, é $(-2, 1.5)$, novamente com comprimento ao quadrado $6.25$. O mínimo ocorre em $t = 1$, fornecendo o ponto mais próximo $(2, 1)$. Chamamos o erro restante de *resíduo*. Aqui o resíduo é $\mathbf{r} = (-1, 2)$, e repare em seu produto escalar com $\mathbf{w}$: $\mathbf{r}\cdot\mathbf{w} = -2 + 2 = 0$. O menor erro encontra a reta em ângulo reto. Melhor ainda, os comprimentos ao quadrado obedecem a uma relação de triângulo retângulo: $\|\mathbf{v}\|^2 = 10$, o ponto mais próximo tem comprimento ao quadrado $5$, o resíduo tem comprimento ao quadrado $5$, e $10 = 5 + 5$.

<!--en:78ef8837-->
Esse padrão mantém-se em toda dimensão.

<!--en:f11f6e46-->
**Proposição (projeção ortogonal).** *Seja $\mathbf{w} \neq \mathbf{0}$. O múltiplo de $\mathbf{w}$ mais próximo de $\mathbf{v}$ é*

<!--en:b4cb8a0e-->
*e o resíduo $\mathbf{r} = \mathbf{v} - \operatorname{proj}_{\mathbf{w}}\mathbf{v}$ satisfaz $\mathbf{r}\cdot\mathbf{w} = 0$.*

<!--en:7392742b-->
**Demonstração.** Minimizamos o erro quadrático como função de $t$. Expandir o produto escalar de $\mathbf{v} - t\mathbf{w}$ consigo mesmo produz uma função quadrática em $t$,

<!--en:ad464355-->
Como seu coeficiente dominante $\|\mathbf{w}\|^2$ é positivo, $q(t)$ tem um único mínimo onde sua derivada $q'(t) = 2\|\mathbf{w}\|^2 t - 2\,\mathbf{v}\cdot\mathbf{w}$ se anula, a saber, em $t^\star = (\mathbf{v}\cdot\mathbf{w}) / (\mathbf{w}\cdot\mathbf{w})$. Substituir $t^\star$ fornece a :eqref:`eq_mdl-projection`. Verificando o resíduo, encontramos $\mathbf{r}\cdot\mathbf{w} = \mathbf{v}\cdot\mathbf{w} - t^\star\,\mathbf{w}\cdot\mathbf{w} = 0$. $\blacksquare$

<!--en:64f6be81-->
Em nosso exemplo, $q(t) = 5t^2 - 10t + 10$, que atinge seu valor mínimo $5$ em $t^\star = 5/5 = 1$, confirmando os valores que testamos. Chamamos $\operatorname{proj}_{\mathbf{w}}\mathbf{v}$ de *projeção*, ou *sombra*, de $\mathbf{v}$ sobre $\mathbf{w}$. A projeção captura a parte de $\mathbf{v}$ alinhada a $\mathbf{w}$, enquanto o resíduo captura a parte perpendicular a ele. Note por que exigimos $\mathbf{w} \neq \mathbf{0}$: o vetor nulo não define direção alguma, e tomar $\mathbf{w} = \mathbf{0}$ dividiria por zero.

<!--en:3c8c7e7e-->
Esse ângulo reto é a razão pela qual os comprimentos ao quadrado se somam de modo limpo. Dois vetores $\mathbf{a}$ e $\mathbf{b}$ são *ortogonais* sempre que $\mathbf{a}\cdot\mathbf{b} = 0$. Expandir o comprimento ao quadrado de sua soma fornece então o *teorema de Pitágoras*,

<!--en:17fcc80b-->
Em qualquer dimensão, componentes ortogonais somam-se em comprimento ao quadrado sem termo cruzado. Aplicar isso à decomposição $\mathbf{v} = \operatorname{proj}_{\mathbf{w}}\mathbf{v} + \mathbf{r}$ fornece $\|\mathbf{v}\|^2 = \|\operatorname{proj}_{\mathbf{w}}\mathbf{v}\|^2 + \|\mathbf{r}\|^2$, que é $10 = 5 + 5$ em nosso exemplo.

<!--en:6bd8ab0a-->
Também precisaremos do comprimento da sombra acompanhado de um sinal indicando se ela aponta no mesmo sentido de $\mathbf{w}$ ou no sentido oposto. Multiplicar o coeficiente $t^\star$ por $\|\mathbf{w}\|$ fornece esse *comprimento com sinal*:

<!--en:e2b6348d-->
Em nosso exemplo, ele vale $5/\sqrt{5} = \sqrt{5}$, o comprimento de $(2, 1)$. Esse comprimento com sinal reaparecerá no final da seção como a distância com sinal de um ponto a um hiperplano. A :numref:`fig_mdl-la-projection` ilustra toda a geometria.

<!--en:68c6ab69-->
![(a) A projeção (sombra) de $\mathbf{v}=(1, 3)$ sobre $\mathbf{w}=(2, 1)$ é $(2, 1)$; o resíduo $(-1, 2)$ encontra $\mathbf{w}$ em ângulo reto, logo $\|\mathbf{v}\|^2 = 10 = 5 + 5$. (b) O caso de igualdade em Cauchy–Schwarz: $\mathbf{v}$ é colinear a $\mathbf{w}$ e o resíduo se anula.](../img/mdl-la-projection.svg)

<!--en:5157fe18-->
### Cauchy–Schwarz e o Ângulo

<!--en:5034ed7d-->
Em $784$ dimensões não há transferidor. “O ângulo entre duas imagens” ainda pode significar alguma coisa? Surpreendentemente, a resposta vem de uma pergunta bem mais simples: a sombra de um vetor pode ser mais comprida que o próprio vetor? O painel (a) da :numref:`fig_mdl-la-projection` diz que não, pois a sombra é um cateto de um triângulo retângulo cuja hipotenusa é $\mathbf{v}$. O teorema de Pitágoras transforma essa figura em uma demonstração que vale em toda dimensão.

<!--en:20fd32c9-->
**Proposição (Cauchy–Schwarz).** *Para todos os vetores $\mathbf{v}, \mathbf{w}$,*

<!--en:c2873e0f-->
*ocorrendo igualdade se e somente se $\mathbf{v}$ e $\mathbf{w}$ são colineares (um é múltiplo escalar do outro).*

<!--en:9c1f295e-->
**Demonstração.** Se $\mathbf{w} = \mathbf{0}$, ambos os lados se anulam e os vetores são colineares. Caso contrário, decomponha $\mathbf{v}$ em sua projeção sobre $\mathbf{w}$ e seu resíduo ortogonal $\mathbf{r}$. Pelo teorema de Pitágoras na :eqref:`eq_mdl-pythagoras`,

<!--en:cd096625-->
Multiplicar ambos os lados por $\|\mathbf{w}\|^2$ e extrair raízes quadradas fornece a desigualdade. A igualdade ocorre precisamente quando $\mathbf{r} = \mathbf{0}$, o que significa $\mathbf{v} = t^\star\mathbf{w}$. Reciprocamente, se $\mathbf{v} = t\mathbf{w}$, então $|\mathbf{v}\cdot\mathbf{w}| = |t|\,\|\mathbf{w}\|^2 = \|\mathbf{v}\|\,\|\mathbf{w}\|$. $\blacksquare$

<!--en:fa7a1120-->
Em termos diretos, a sombra de um vetor nunca é maior que o próprio vetor e só iguala seu comprimento quando nada sobra no resíduo. Enquanto a :numref:`sec_linear-algebra` demonstrou Cauchy–Schwarz algebricamente, aqui ela decorre diretamente do painel (a) da :numref:`fig_mdl-la-projection`, com o painel (b) exibindo o caso de igualdade.

<!--en:ad1703e5-->
Agora podemos definir ângulos em qualquer dimensão. No plano, a lei dos cossenos fornece $\mathbf{v}\cdot\mathbf{w} = \|\mathbf{v}\|\|\mathbf{w}\|\cos\theta$ (:numref:`sec_linear-algebra`). Em $\mathbb{R}^d$, não temos um triângulo físico para medir, de modo que transformamos essa identidade em definição. Para vetores não nulos $\mathbf{v}, \mathbf{w} \in \mathbb{R}^d$, o *ângulo* entre eles é

<!--en:6d39c8db-->
Como $\arccos$ só está definido em $[-1, 1]$, essa fórmula só faz sentido se a razão pertencer a esse intervalo, e Cauchy–Schwarz garante que isso sempre ocorre. Assim, o ângulo fica bem definido em toda dimensão, e a fórmula plana do produto escalar passa a valer em toda parte como consequência imediata:

<!--en:e027dd9b-->
Os dois casos de igualdade em Cauchy–Schwarz correspondem a $\theta = 0$ (vetores apontando no mesmo sentido) e $\theta = \pi$ (vetores apontando em sentidos opostos).

<!--en:fd46839c-->
Surge uma objeção natural: essa definição algébrica concorda com o ângulo que um transferidor mediria de fato? Concorda. Quaisquer dois vetores estão contidos em um único plano (ou em uma reta, se forem colineares), e dentro desse plano vale a geometria usual. A projeção nos fornece coordenadas retangulares para esse plano: defina $\mathbf{q}_1 = \mathbf{w}/\|\mathbf{w}\|$ e, desde que $\mathbf{r} \neq \mathbf{0}$, defina $\mathbf{q}_2 = \mathbf{r}/\|\mathbf{r}\|$. Esses dois vetores têm comprimento unitário e são ortogonais, de modo que produtos escalares de suas combinações comportam-se exatamente como produtos escalares em $\mathbb{R}^2$. Nesse sistema de coordenadas, $\mathbf{w} = (\|\mathbf{w}\|, 0)$ e $\mathbf{v} = (\mathbf{v}\cdot\mathbf{w}/\|\mathbf{w}\|,\ \|\mathbf{r}\|)$. O ângulo que um transferidor mede entre essas duas setas planas tem cosseno $(\mathbf{v}\cdot\mathbf{w}/\|\mathbf{w}\|)/\|\mathbf{v}\|$, coincidindo com a :eqref:`eq_mdl-angle_formula`. Para nosso par resolvido $\mathbf{v} = (1, 3)$ e $\mathbf{w} = (2, 1)$, obtemos $\cos\theta = 5/(\sqrt{10}\sqrt{5}) = 1/\sqrt{2}$, logo $\theta = 45^\circ$.

<!--en:c37d00ee-->
Para vetores não nulos, ortogonalidade significa $\theta = \pi/2$. Definir ortogonalidade por $\mathbf{v}\cdot\mathbf{w} = 0$ traz a pequena conveniência de incluir também o vetor nulo: ele é ortogonal a todo vetor, embora nenhum ângulo esteja definido para ele.

<!--en:5ee71a04-->
Transformar a :eqref:`eq_mdl-angle_formula` em código leva apenas duas linhas, com uma salvaguarda prática digna de nota. Vamos testá-la em nosso par resolvido e em um par colinear deliberadamente delicado, $\mathbf{v} = (10^8 + 1, 3, 7)$ e $3\mathbf{v}$, cujo cosseno verdadeiro é $1$ e cujo ângulo verdadeiro é $0$. Para o par colinear, imprimimos também o cosseno bruto menos $1$ e o `arccos` sem recorte.

<!--en:3f9251d9-->
O primeiro número é $0.785 = \pi/4$, coincidindo com o ângulo de $45^\circ$ do nosso par resolvido. Os três valores seguintes mostram por que `np.clip` é essencial. Em aritmética exata, Cauchy–Schwarz mantém a razão dentro de $[-1, 1]$. Em aritmética de ponto flutuante, o arredondamento pode empurrá-la para além da fronteira por uma unidade na última casa: aqui o par colinear produz $1 + 2.2 \times 10^{-16}$, fazendo `np.arccos` retornar `nan`. Limitar o valor a $[-1, 1]$ restaura a resposta correta, $0$.

<!--en:7e89e81d-->
Cauchy–Schwarz também mostra que o comprimento de uma soma nunca excede a soma dos comprimentos. Expandir $\|\mathbf{v} + \mathbf{w}\|^2$ e limitar o termo cruzado $2\,\mathbf{v}\cdot\mathbf{w}$ por $2\,\|\mathbf{v}\|\|\mathbf{w}\|$ via :eqref:`eq_mdl-cauchy-schwarz` fornece a *desigualdade triangular*, $\|\mathbf{v} + \mathbf{w}\| \le \|\mathbf{v}\| + \|\mathbf{w}\|$, exatamente como na :numref:`sec_linear-algebra`.

<!--en:1b1046c8-->
## Subespaços e Mínimos Quadrados

<!--en:d3495f0e-->
### Espaço Gerado, Bases e Subespaços

<!--en:419d5f9e-->
Suponha que meçamos uma grandeza três vezes, em $t = 0, 1, 2$, e queiramos ajustar a melhor reta $C + Dt$ aos nossos dados. Empilhe as medições em um vetor $\mathbf{y} \in \mathbb{R}^3$, reúna os instantes em $\mathbf{t} = (0, 1, 2)$ e seja $\mathbf{1} = (1, 1, 1)$. Avaliar a reta nos três instantes produz o vetor $C\mathbf{1} + D\mathbf{t}$. Encontrar a melhor reta significa, portanto, encontrar o vetor da forma $C\mathbf{1} + D\mathbf{t}$ mais próximo de $\mathbf{y}$. Conforme $C$ e $D$ percorrem todos os números reais, esses vetores candidatos varrem um plano que passa pela origem em $\mathbb{R}^3$. A projeção sobre uma reta tratou de uma única direção; para lidar com planos e suas contrapartidas de dimensão superior, precisamos de um pequeno vocabulário padrão. Quem já estiver familiarizado com espaço gerado, bases e subespaços pode pular diretamente para a próxima subseção, na qual concluímos o ajuste da reta.

<!--en:bef40482-->
Uma soma ponderada $a_1\mathbf{v}_1 + \cdots + a_k\mathbf{v}_k$ é chamada de *combinação linear* de $\mathbf{v}_1, \ldots, \mathbf{v}_k$. A coleção de todas essas combinações é seu *espaço gerado* (span),

<!--en:a9e21417-->
Em $\mathbb{R}^2$ (:numref:`fig_mdl-la-span`), o espaço gerado por um único vetor não nulo é a reta pela origem ao longo de sua direção, enquanto o espaço gerado por dois vetores que não pertencem a uma mesma reta pela origem é o plano inteiro. Em nosso problema de ajuste de reta, o conjunto de todos os ajustes candidatos é $\operatorname{span}(\mathbf{1}, \mathbf{t})$.

<!--en:e12cb16d-->
![À esquerda: o espaço gerado por um único vetor não nulo $\mathbf{v}$ é o conjunto de todos os seus múltiplos escalares, formando uma reta pela origem e, portanto, um subespaço unidimensional. À direita: dois vetores fora de uma reta comum pela origem geram o plano inteiro; o paralelogramo tracejado decompõe $\mathbf{x}$ como $2\mathbf{u} + \mathbf{w}$, com coordenadas únicas porque $\mathbf{u}$ e $\mathbf{w}$ são linearmente independentes.](../img/mdl-la-span.svg)

<!--en:b5eefee7-->
Repare que um espaço gerado é sempre fechado sob adição e multiplicação por escalar: somar duas combinações lineares ou multiplicar uma delas por um número real produz outra combinação linear. Qualquer conjunto não vazio de vetores com essas duas propriedades de fechamento é chamado de *subespaço*. Todo subespaço deve conter o vetor nulo $\mathbf{0}$ (basta multiplicar qualquer elemento por $0$), o que significa que uma reta ou plano que não passa pela origem não é um subespaço. Em $\mathbb{R}^2$, os únicos subespaços são a própria origem, as retas pela origem e o próprio $\mathbb{R}^2$; em $\mathbb{R}^3$, os planos pela origem juntam-se à lista.

<!--en:db1a9cbc-->
Uma lista de vetores que gera um subespaço pode conter redundâncias. Sempre que um vetor já pertence ao espaço gerado pelos demais, podemos descartá-lo sem reduzir esse espaço. Uma lista de vetores é *linearmente independente* quando não há tal redundância, o que significa que a única combinação linear $a_1\mathbf{v}_1 + \cdots + a_k\mathbf{v}_k$ igual a $\mathbf{0}$ é a trivial, com todos os $a_i = 0$. Nossos vetores $\mathbf{1}$ e $\mathbf{t}$ são linearmente independentes: $a_1\mathbf{1} + a_2\mathbf{t} = (a_1,\, a_1 + a_2,\, a_1 + 2a_2)$ só se anula quando $a_1 = a_2 = 0$.

<!--en:67c38f91-->
Uma *base* de um subespaço é uma lista linearmente independente de vetores que o gera. Os vetores familiares $\mathbf{e}_1 = (1, 0)$ e $\mathbf{e}_2 = (0, 1)$ formam a *base canônica* de $\mathbb{R}^2$, embora o par inclinado na :numref:`fig_mdl-la-span` seja uma base igualmente válida. Um teorema fundamental da álgebra linear (que usamos sem demonstração) garante que toda base de um dado subespaço tem o mesmo número de vetores; essa contagem comum é a *dimensão* do subespaço. Isso confere um significado preciso ao $d$ em “espaço $d$-dimensional”: $\mathbb{R}^d$ tem dimensão $d$ porque $\mathbf{e}_1, \ldots, \mathbf{e}_d$ é uma base. Da mesma forma, nossos ajustes de reta candidatos formam um subespaço bidimensional de $\mathbb{R}^3$.

<!--en:317ca8f8-->
A independência linear é o que confere coordenadas únicas a cada ponto de um subespaço. Se $\mathbf{v}_1, \ldots, \mathbf{v}_k$ é uma base de um subespaço $S$, então todo $\mathbf{x} \in S$ pode ser escrito como $\mathbf{x} = a_1\mathbf{v}_1 + \cdots + a_k\mathbf{v}_k$ de uma única maneira. Existe pelo menos uma representação porque a base gera $S$. Se existissem duas representações com coeficientes $a_i$ e $b_i$, subtraí-las daria $\sum_i (a_i - b_i)\,\mathbf{v}_i = \mathbf{0}$, e a independência força $a_i = b_i$ para todo $i$.

<!--en:ad2b1e90-->
Uma vez fixada uma base, um subespaço de dimensão $k$ comporta-se exatamente como $\mathbb{R}^k$: cada ponto é identificado de forma única por sua tupla de coeficientes $(a_1, \ldots, a_k)$. No nosso ajuste de reta, essas coordenadas são simplesmente o intercepto $C$ e a inclinação $D$.

<!--en:629b53ef-->
### Projeção sobre um Subespaço

<!--en:381ab7b6-->
Voltemos ao ajuste de reta com medições concretas $\mathbf{y} = (6, 0, 0)$. Queremos o ponto $C\mathbf{1} + D\mathbf{t}$ no plano $\operatorname{span}(\mathbf{1}, \mathbf{t})$ mais próximo de $\mathbf{y}$. Quando projetamos sobre uma única reta, o ponto mais próximo deixou um resíduo ortogonal a essa reta. Projetar sobre um plano deve deixar um resíduo ortogonal ao plano inteiro e, portanto, ortogonal tanto a $\mathbf{1}$ quanto a $\mathbf{t}$ (fato que demonstraremos em instantes). Igualar ambos os produtos escalares a zero fornece duas equações lineares a duas incógnitas:

<!--en:223d0bdd-->
Subtrair a primeira equação da segunda resulta em $2D = -6$, logo $D = -3$ e $C = 5$. A reta de melhor ajuste é $5 - 3t$. Seus valores previstos em $t = 0, 1, 2$ são $(5, 2, -1)$, deixando o resíduo $\mathbf{r} = \mathbf{y} - (5, 2, -1) = (1, -2, 1)$. Ambas as verificações de ortogonalidade se confirmam: $\mathbf{r}\cdot\mathbf{1} = 1 - 2 + 1 = 0$ e $\mathbf{r}\cdot\mathbf{t} = 0 - 2 + 2 = 0$. O teorema de Pitágoras divide novamente de modo exato o comprimento ao quadrado de $\mathbf{y}$: $36 = 30 + 6$. Em comparação, projetar $\mathbf{y}$ apenas sobre $\mathbf{1}$ produz o ajuste constante $\mathbf{y}\cdot\mathbf{1}/\mathbf{1}\cdot\mathbf{1} = 2$ (a média amostral), cujo resíduo $(4, -2, -2)$ tem comprimento ao quadrado $24$. Permitir uma inclinação ao longo de $\mathbf{t}$ reduz o erro quadrático de $24$ para $6$. A :numref:`fig_mdl-la-least-squares` mostra essa projeção em $\mathbb{R}^3$.

<!--en:5881c1fd-->
![Mínimos quadrados como projeção: as medições $\mathbf{y}=(6, 0, 0)$ estão fora do plano das retas candidatas $C\mathbf{1}+D\mathbf{t}$; o ponto mais próximo no plano é $(5, 2, -1)$ (a reta $5-3t$), e o resíduo $(1, -2, 1)$ é perpendicular tanto a $\mathbf{1}$ quanto a $\mathbf{t}$.](../img/mdl-la-least-squares.svg)

<!--en:806b6db2-->
Para enunciar e demonstrar o resultado geral de forma limpa, convém escolher uma base cujos vetores sejam mutuamente ortogonais e tenham comprimento unitário. Uma base $\mathbf{q}_1, \ldots, \mathbf{q}_k$ de um subespaço $S \subseteq \mathbb{R}^n$ é *ortonormal* quando todo vetor satisfaz $\|\mathbf{q}_i\| = 1$ e vetores distintos satisfazem $\mathbf{q}_i\cdot\mathbf{q}_j = 0$. Toda lista geradora finita admite uma base desse tipo: a :numref:`subsec_mdl-gram-schmidt` constrói uma usando nada além de projeção sobre uma reta. Se dispusermos esses vetores da base como colunas de uma matriz $n \times k$ $\mathbf{Q}$, a ortonormalidade assume a forma compacta $\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}_k$, pois o elemento $(i, j)$ de $\mathbf{Q}^\top\mathbf{Q}$ é $\mathbf{q}_i\cdot\mathbf{q}_j$. Ao longo de todo este capítulo, reservamos a letra $\mathbf{Q}$ para matrizes de colunas ortonormais. A proposição a seguir é a ferramenta fundamental à qual o restante do capítulo mais recorre.

<!--en:1065ae07-->
**Proposição (projeção sobre um subespaço).** *Seja $\mathbf{Q}$ uma matriz de colunas ortonormais que geram $S$, e defina $\mathbf{P} =
\mathbf{Q}\mathbf{Q}^\top$. Então, para todo $\mathbf{x} \in \mathbb{R}^n$:*
(i) *$\mathbf{P}\mathbf{x} \in S$, e o resíduo $\mathbf{x} -
\mathbf{P}\mathbf{x}$ é ortogonal a todo vetor de $S$;*
(ii) *$\mathbf{P}\mathbf{x}$ é o único ponto de $S$ mais próximo de $\mathbf{x}$;*
(iii) *$\mathbf{P}^2 = \mathbf{P}$ e $\mathbf{P}^\top = \mathbf{P}$.*

<!--en:ac543032-->
**Demonstração.** Para (i), $\mathbf{P}\mathbf{x} = \mathbf{Q}(\mathbf{Q}^\top\mathbf{x})$ é uma combinação linear das colunas de $\mathbf{Q}$, logo pertence a $S$. Multiplicar o resíduo à esquerda por $\mathbf{Q}^\top$ produz

<!--en:0d321c20-->
de modo que o resíduo é ortogonal a toda coluna $\mathbf{q}_i$ e, portanto, a toda combinação linear delas. Para (ii), tome qualquer $\mathbf{s} \in S$ e escreva $\mathbf{x} - \mathbf{s} = (\mathbf{x} - \mathbf{P}\mathbf{x}) + (\mathbf{P}\mathbf{x} - \mathbf{s})$. Como $\mathbf{P}\mathbf{x} - \mathbf{s}$ pertence a $S$ enquanto $\mathbf{x} - \mathbf{P}\mathbf{x}$ é ortogonal a $S$, o teorema de Pitágoras na :eqref:`eq_mdl-pythagoras` fornece

<!--en:70de726d-->
ocorrendo igualdade apenas quando $\mathbf{s} = \mathbf{P}\mathbf{x}$. Para (iii), $\mathbf{P}^2 = \mathbf{Q}(\mathbf{Q}^\top\mathbf{Q})\mathbf{Q}^\top =
\mathbf{Q}\mathbf{Q}^\top = \mathbf{P}$ e $\mathbf{P}^\top = (\mathbf{Q}^\top)^\top\mathbf{Q}^\top = \mathbf{P}$. $\blacksquare$

<!--en:bbf24b27-->
Reciprocamente, a condição de ortogonalidade em (i) identifica de forma única o ponto mais próximo. Se algum $\mathbf{s} \in S$ deixa um resíduo $\mathbf{x} - \mathbf{s}$ ortogonal a $S$, então a diferença $\mathbf{P}\mathbf{x} - \mathbf{s} = (\mathbf{x} - \mathbf{s}) - (\mathbf{x} - \mathbf{P}\mathbf{x})$ tanto pertence a $S$ quanto é ortogonal a $S$, logo é ortogonal a si mesma, o que força $\mathbf{s} = \mathbf{P}\mathbf{x}$. Por isso, resolver as duas equações de ortogonalidade em nosso ajuste de reta tinha garantia de produzir o ponto mais próximo.

<!--en:6b0a66d2-->
Cada metade da propriedade (iii) tem um significado geométrico claro. A identidade $\mathbf{P}^2 = \mathbf{P}$ diz que projetar uma segunda vez não muda nada, pois a primeira projeção já caiu em $S$. A simetria, $\mathbf{P}^\top = \mathbf{P}$, é o que torna a projeção *ortogonal*. Uma matriz que satisfaz $\mathbf{P}^2 = \mathbf{P}$ sem simetria é um projetor *oblíquo*: ela leva vetores a seu espaço coluna ao longo de uma direção inclinada e, em geral, não atinge o ponto mais próximo (Exercício :exref:`ex_mdl-geometry-linear-algebraic-ops-projectors`). No caso unidimensional $k = 1$, tomar a única coluna unitária $\mathbf{q} = \mathbf{w}/\|\mathbf{w}\|$ reduz $\mathbf{P} = \mathbf{q}\mathbf{q}^\top$ diretamente à nossa projeção sobre reta da :eqref:`eq_mdl-projection`.

<!--en:b116e9c4-->
Nosso ajuste de reta é um exemplo de *mínimos quadrados*, o problema de otimização no coração da regressão linear. Seja $\mathbf{A}$ uma matriz de dados cujas linhas são exemplos e cujas colunas são características, e seja $\mathbf{y}$ o vetor de alvos. O método de mínimos quadrados busca o vetor de coeficientes $\mathbf{x}$ que minimiza o erro quadrático:

<!--en:2ea316d1-->
Conforme $\mathbf{x}$ percorre todos os vetores de coeficientes, $\mathbf{A}\mathbf{x}$ descreve o espaço gerado pelas colunas de $\mathbf{A}$, conhecido como seu *espaço coluna* $\operatorname{col}(\mathbf{A})$. Mínimos quadrados pede, portanto, o ponto em $\operatorname{col}(\mathbf{A})$ mais próximo de $\mathbf{y}$. Pela nossa proposição de projeção, esse ponto é aquele cujo resíduo $\mathbf{y} - \mathbf{A}\hat{\mathbf{x}}$ é ortogonal a toda coluna de $\mathbf{A}$. Escrever essa condição de ortogonalidade como $\mathbf{A}^\top(\mathbf{y} - \mathbf{A}\hat{\mathbf{x}}) = \mathbf{0}$ produz as *equações normais*,

<!--en:24a0a268-->
Essa é a forma matricial do sistema $2 \times 2$ que resolvemos à mão: para o ajuste de reta, $\mathbf{A} = [\mathbf{1}\ \mathbf{t}]$ fornece $\mathbf{A}^\top\mathbf{A} = \left(\begin{smallmatrix}3&3\\3&5\end{smallmatrix}\right)$ e $\mathbf{A}^\top\mathbf{y} = (6, 0)$. Sempre que as colunas de $\mathbf{A}$ são linearmente independentes, $\mathbf{A}^\top\mathbf{A}$ é invertível e os coeficientes ótimos $\hat{\mathbf{x}}$ são únicos. Mesmo quando as colunas são dependentes, o vetor ajustado $\mathbf{A}\hat{\mathbf{x}}$ permanece único por continuar sendo o ponto mais próximo em $\operatorname{col}(\mathbf{A})$, embora mais de um vetor de coeficientes $\hat{\mathbf{x}}$ possa produzi-lo.

<!--en:e863250c-->
Em código, temos portanto duas maneiras de calcular o ajuste $5 - 3t$: resolver diretamente as equações normais ou projetar usando $\mathbf{P} = \mathbf{Q}\mathbf{Q}^\top$. Para obter $\mathbf{Q}$, chamamos `np.linalg.qr`, que constrói uma base ortonormal para o espaço coluna de uma matriz de colunas independentes (construiremos uma à mão na próxima subseção).

<!--en:9b7ccddf-->
Ambos os caminhos recuperam nosso cálculo manual: os coeficientes $C = 5$ e $D = -3$, os valores projetados $(5, 2, -1)$ e o resíduo $(1, -2, 1)$. As duas normas de verificação na segunda linha anulam-se até o arredondamento de ponto flutuante, confirmando $\mathbf{P}^2 = \mathbf{P}$ e $\mathbf{Q}^\top\mathbf{r} = \mathbf{0}$.

<!--en:f30c7218-->
Em um problema minúsculo e bem-comportado como este, os dois métodos concordam por completo. Quando as colunas de $\mathbf{A}$ são quase dependentes, contudo, formar $\mathbf{A}^\top\mathbf{A}$ eleva ao quadrado o número de condicionamento do problema, isto é, sua sensibilidade a erros de arredondamento (como mostraremos na :numref:`subsec_mdl-condition-number`). Por essa razão, resolvedores de mínimos quadrados de produção evitam as equações normais e trabalham com uma base ortonormal do espaço coluna.

<!--en:1e921c1c-->
### Gram–Schmidt e QR

<!--en:96f1ccae-->
Como construímos de fato uma base ortonormal? Por projeções repetidas. Dados dois vetores linearmente independentes, mantenha a direção do primeiro e subtraia do segundo sua sombra ao longo do primeiro. Pela nossa proposição de projeção, o que resta é ortogonal ao primeiro vetor.

<!--en:792335e2-->
Executemos isso em $\mathbf{a}_1 = (3, 4)$ e $\mathbf{a}_2 = (1, 0)$. Normalizar $\mathbf{a}_1$ fornece $\mathbf{q}_1 = \mathbf{a}_1/5 = (0.6, 0.8)$. A sombra de $\mathbf{a}_2$ sobre $\mathbf{q}_1$ é $(\mathbf{q}_1\cdot\mathbf{a}_2)\,\mathbf{q}_1 = 0.6\,(0.6, 0.8) = (0.36, 0.48)$. Subtraí-la deixa $(1, 0) - (0.36, 0.48) = (0.64, -0.48)$, um vetor de comprimento $0.8$ que é de fato ortogonal a $\mathbf{q}_1$ ($0.384 - 0.384 = 0$). Normalizar esse resto fornece $\mathbf{q}_2 = (0.8, -0.6)$. Ler os passos de trás para a frente expressa cada vetor original em termos da nova base ortonormal:

<!--en:c1400eeb-->
Em notação matricial, isso é $\mathbf{A} = \mathbf{Q}\mathbf{R}$, em que $\mathbf{A} = [\mathbf{a}_1\ \mathbf{a}_2]$, $\mathbf{Q} = [\mathbf{q}_1\ \mathbf{q}_2]$ e $\mathbf{R} = \left(\begin{smallmatrix}5&0.6\\0&0.8\end{smallmatrix}\right)$ reúne os produtos escalares $\mathbf{q}_i\cdot\mathbf{a}_j$. Note por que $\mathbf{R}$ é triangular superior: por construção, cada $\mathbf{a}_j$ depende apenas de $\mathbf{q}_1, \ldots, \mathbf{q}_j$.

<!--en:bf691021-->
Estender essa ideia a qualquer lista linearmente independente $\mathbf{a}_1, \ldots, \mathbf{a}_k$ fornece o *processo de Gram–Schmidt*. Processamos os vetores em ordem: para cada $\mathbf{a}_j$, subtraímos suas projeções da :eqref:`eq_mdl-projection` sobre os vetores unitários $\mathbf{q}_1, \ldots, \mathbf{q}_{j-1}$ já construídos e normalizamos o resto para obter $\mathbf{q}_j$. O resultado é tanto uma base ortonormal de $\operatorname{span}(\mathbf{a}_1, \ldots, \mathbf{a}_k)$ quanto a *fatoração QR* $\mathbf{A} = \mathbf{Q}\mathbf{R}$, em que $\mathbf{Q}$ tem colunas ortonormais e $\mathbf{R}$ é triangular superior com elementos diagonais positivos. A independência linear é essencial para a fatoração, pois um vetor que já pertença ao espaço gerado por seus predecessores deixa resto nulo, que não pode ser normalizado. Se quisermos apenas uma base ortonormal para o espaço gerado, basta pular qualquer vetor com resto nulo e prosseguir. Toda lista geradora finita produz, assim, uma base ortonormal, justificando a afirmação de existência em que nos apoiamos antes.

<!--en:9979f561-->
As bibliotecas numéricas calculam a fatoração QR usando outro algoritmo baseado em reflexões, que se comporta muito melhor em aritmética de ponto flutuante. Sua saída coincide com Gram–Schmidt apenas a menos de sinais: trocar o sinal de uma coluna de $\mathbf{Q}$ junto com a linha correspondente de $\mathbf{R}$ mantém o produto $\mathbf{Q}\mathbf{R}$ inalterado. Quando $\mathbf{A}$ tem colunas independentes, essas trocas de sinal são a única ambiguidade. Comparemos nosso cálculo de Gram–Schmidt em dois passos com `np.linalg.qr` e verifiquemos que ambos produzem as mesmas colunas a menos de sinal.

<!--en:78f737a8-->
O método de Gram–Schmidt produz $(0.6, 0.8)$ e $(0.8, -0.6)$, enquanto `np.linalg.qr` retorna o oposto de ambas as colunas juntamente com os elementos diagonais $-5$ e $-0.8$ em $\mathbf{R}$: a mesma base e, a menos de sinal, os mesmos produtos escalares $5$, $0.6$ e $0.8$ que encontramos à mão. Em ponto flutuante, a ordem em que realizamos as subtrações também importa. Em colunas quase dependentes, a formulação acima, conhecida como Gram–Schmidt *clássico*, perde gradualmente a ortogonalidade (Exercício :exref:`ex_mdl-geometry-linear-algebraic-ops-gram-schmidt`).

<!--en:fb799edf-->
## Similaridade em Alta Dimensão

<!--en:3e11721f-->
Até este ponto, cada resultado veio acompanhado de uma figura em $\mathbb{R}^2$ ou $\mathbb{R}^3$. Passamos agora a espaços em que nenhuma figura é possível, perguntando quão semelhantes são duas imagens reais e que similaridade devemos esperar entre vetores sem relação por puro acaso. Carregamos o conjunto de dados Fashion-MNIST (:numref:`sec_fashion_mnist`) por meio de `d2l.FashionMNIST` como arrays NumPy, achatando cada imagem em uma linha de $784$ pixels reescalonada para $[0, 1]$.

<!--en:9a18cdc3-->
Cada uma dessas $70{,}000$ imagens é agora um ponto em $\mathbb{R}^{784}$.

<!--en:cdacda60-->
### Similaridade de Cosseno

<!--en:baaf30d4-->
A razão dentro da :eqref:`eq_mdl-angle_formula` é a *similaridade de cosseno* (:numref:`sec_linear-algebra`),

<!--en:dd159002-->
A similaridade de cosseno compara direções ignorando comprimentos: uma imagem e uma cópia dela escurecida para $10\%$ do brilho ficam distantes na distância euclidiana, mas sua similaridade de cosseno continua igual a $1$.

<!--en:f92b2d05-->
Essa invariância à escala torna a similaridade de cosseno a métrica padrão para busca de vizinhos mais próximos sobre embeddings e para funções objetivo de aprendizado contrastivo como o SimCLR :cite:`Chen.Kornblith.Norouzi.ea.2020`, que alinham as direções dos embeddings produzidos a partir de duas vistas da mesma imagem. A camada de atenção do transformer original faz uma escolha diferente: usa o produto escalar *não normalizado* multiplicado por $1/\sqrt{d}$ (por razões que deduziremos em breve), de modo que os comprimentos dos vetores permanecem informativos ali. Muitos modelos posteriores normalizam primeiro consultas e chaves (:numref:`subsec_qk-norm`), o que transforma a pontuação novamente em um cosseno escalonado.

<!--en:1aa17ceb-->
### Quase Ortogonalidade de Direções Aleatórias

<!--en:301e8003-->
Suponha que escolhamos duas imagens sem relação entre si ou dois embeddings não relacionados. Que similaridade de cosseno devemos esperar entre eles por puro acaso? Sem um baseline, não podemos julgar se um cosseno observado é significativamente alto. O baseline mais limpo é uma direção escolhida uniformemente ao acaso na esfera unitária, sem preferência por nenhuma região do espaço.

<!--en:3b1a9ff9-->
**Proposição (quase ortogonalidade).** *Fixe um vetor unitário $\mathbf{u} \in
\mathbb{R}^d$ e seja $\mathbf{v}$ sorteado uniformemente na esfera unitária de $\mathbb{R}^d$. Então $\cos\theta = \mathbf{u}\cdot\mathbf{v}$ satisfaz*

<!--en:fe1ec783-->
**Demonstração.** Como a distribuição uniforme na esfera é invariante por rotações, podemos rotacionar as coordenadas para que $\mathbf{u} = \mathbf{e}_1$; então $\cos\theta = v_1$. A distribuição também permanece inalterada pela inversão de sinal $\mathbf{v} \mapsto -\mathbf{v}$, logo $\mathbb{E}[v_1] = 0$. Por simetria, todas as coordenadas têm o mesmo segundo momento $\mathbb{E}[v_i^2]$. Como $\sum_{i=1}^d v_i^2 = \|\mathbf{v}\|^2 = 1$, tomar esperanças produz $d\,\mathbb{E}[v_1^2] = \mathbb{E}\bigl[\sum_{i=1}^d v_i^2\bigr] = 1$ e, portanto, $\textrm{Var}(\cos\theta) = \mathbb{E}[v_1^2] = 1/d$. A cota de cauda decorre imediatamente da desigualdade de Chebyshev, $\Pr(|X - \mathbb{E}[X]| \ge \varepsilon) \le \textrm{Var}(X)/\varepsilon^2$ (:numref:`sec_prob`). $\blacksquare$

<!--en:caf824ff-->
O cosseno típico entre duas direções aleatórias é, portanto, da ordem de $1/\sqrt{d}$. Em $d = 784$, o desvio padrão é $1/28 \approx 0.036$, o que significa que duas direções aleatórias no espaço das imagens estão quase sempre a poucos graus da ortogonalidade. A desigualdade de Chebyshev limita a probabilidade de observar $|\cos\theta| \ge 0.1$ por $1/(784 \cdot 0.01) \approx 0.13$, enquanto a probabilidade verdadeira é inferior a $0.01$. A cota de Chebyshev é folgada por usar apenas a variância; cotas exponenciais mais finas aparecem na :numref:`sec_mdl-concentration-generalization`.

<!--en:9f0ccbbb-->
Em baixas dimensões, o cenário é completamente diferente (:numref:`fig_mdl-la-cosine-highd`). No plano ($d = 2$), o ângulo entre uma direção fixa e uma aleatória é uniforme em $[0, \pi]$, de modo que cair a menos de $0.1$ radiano da ortogonalidade é tão provável quanto cair a menos de $0.1$ radiano da colinearidade (cerca de $6\%$ cada). Ainda assim, o *cosseno* acumula-se perto de $\pm 1$, pois $\cos\theta$ achata-se perto de $\theta = 0$ e $\theta = \pi$: a probabilidade de $|\cos\theta| > 0.9$ é cerca de $0.29$, contra apenas $0.06$ para $|\cos\theta| < 0.1$. Em $d = 3$, o cosseno é uniforme em $[-1, 1]$, resultado clássico já conhecido por Arquimedes. A partir de $d = 4$, a densidade passa a ter pico em $0$; em $d = 10$, forma um sino de largura $1/\sqrt{10} \approx 0.32$; e em $d = 1000$ já se estreitou em um pico agudo de largura aproximada $0.03$.

<!--en:bacff0e4-->
![Histogramas do cosseno entre vetores unitários aleatórios independentes nas dimensões $d = 2$, $10$ e $1000$. Em $d = 2$, o cosseno acumula-se perto de $\pm 1$ mesmo sendo o ângulo uniforme. Em $d = 10$, forma um sino em torno de $0$, e em $d = 1000$ concentra-se em um pico estreito de largura $\approx 1/\sqrt{d}$, confirmando a proposição.](../img/mdl-la-cosine-highd.svg)

<!--en:3d0eff3b-->
Verifiquemos por simulação esse baseline isotrópico em $d = 784$. Como a distribuição de um vetor gaussiano padrão é invariante por rotações, normalizá-lo produz um vetor unitário uniformemente aleatório. Na mesma célula, estimamos também uma variância da qual precisaremos em instantes para a atenção: a variância de $\mathbf{q}\cdot\mathbf{k}$ para vetores normais padrão independentes em $64$ dimensões.

<!--en:d5b6876d-->
O desvio padrão empírico coincide com $1/\sqrt{784} \approx 0.036$, e a variância do produto escalar não normalizado fica próxima de $64$, a dimensão.

<!--en:a55c9d3d-->
Dados reais, porém, raramente parecem isotrópicos. Duas imagens não relacionadas do Fashion-MNIST comportam-se como vetores quase ortogonais? Sorteemos $5{,}000$ pares aleatórios de imagens de teste e meçamos seus cossenos, primeiro nos pixels brutos e depois após subtrair a imagem média de treinamento.

<!--en:bdc7c618-->
Nem de longe. Imagens brutas têm cosseno médio em torno de $0.6$ com desvio padrão de cerca de $0.18$, bem distante de $0 \pm 0.036$. O motivo é simples: as intensidades de pixels são não negativas, de modo que toda imagem vive no mesmo ortante positivo de $\mathbb{R}^{784}$, tornando impossíveis produtos escalares negativos. Subtrair a imagem média centraliza os cossenos em $0$, mas seu desvio padrão, cerca de $0.34$, ainda é quase dez vezes o valor isotrópico. Pela nossa proposição, uma dispersão de $0.34$ corresponde a direções aleatórias em apenas oito ou nove dimensões ($1/0.34^2$ fica entre $8$ e $9$). Julgadas por seus cossenos, as imagens centralizadas comportam-se como uma nuvem contida em menos de dez dimensões em vez de $784$, um primeiro vislumbre da estrutura de baixo posto que estudaremos na :numref:`sec_mdl-svd-low-rank`. Na prática, isso significa que um cosseno só conta como grande quando se destaca acima da dispersão de pares não relacionados do *mesmo* conjunto de dados; treinar um modelo de embeddings é justamente o que empurra pares relacionados para cima desse pano de fundo.

<!--en:c078f0e2-->
### A Escala das Pontuações de Atenção

<!--en:aa1c0d22-->
A atenção por produto escalar (:numref:`sec_attention-scoring-functions`) pontua uma consulta $\mathbf{q} \in \mathbb{R}^d$ contra chaves $\mathbf{k}_1, \mathbf{k}_2, \ldots$ usando $\mathbf{q}\cdot\mathbf{k}_j/\sqrt{d}$ e passa essas pontuações por um softmax :cite:`Vaswani.Shazeer.Parmar.ea.2017`. Um breve cálculo de variância explica de onde vem o fator $\sqrt{d}$. Suponha que todos os $2d$ elementos de $\mathbf{q}$ e $\mathbf{k}$ sejam mutuamente independentes, com média $0$ e variância $1$. Cada produto $q_i k_i$ tem então média $0$ e variância $\mathbb{E}[q_i^2]\,\mathbb{E}[k_i^2] = 1$, e termos distintos são não correlacionados porque $\mathbb{E}[(q_i k_i)(q_j k_j)] = \mathbb{E}[q_i]\,\mathbb{E}[k_i]\,\mathbb{E}[q_j]\,\mathbb{E}[k_j] = 0$ para $i \neq j$. As variâncias dos $d$ termos portanto se somam:

<!--en:b15a3f27-->
Assim, os produtos escalares brutos têm desvio padrão $\sqrt{d}$, que cresce com a dimensão da cabeça; dividir por $\sqrt{d}$ restaura a variância unitária. Sem esse reescalonamento, o softmax satura em pesos quase *one-hot*. Para $d = 64$, pontuações brutas têm desvio padrão $8$, e duas pontuações separadas por $8$ recebem pesos softmax de $0.9997$ e $0.0003$; dividir por $\sqrt{d} = 8$ devolve os pesos a valores saudáveis de $0.73$ e $0.27$. A geometria fornece exatamente a mesma escala: cada vetor tem comprimento aproximado $\sqrt{d}$, enquanto o cosseno entre direções sem relação é cerca de $1/\sqrt{d}$, de modo que seu produto escalar tem magnitude típica $\sqrt{d}\cdot\sqrt{d}\cdot (1/\sqrt{d}) = \sqrt{d}$.

<!--en:4e03ff86-->
A quase ortogonalidade não torna inofensivas, contudo, chaves não relacionadas quando há muitas delas. Embora qualquer cosseno isolado sem relação tenha escala $1/\sqrt{d}$, o *maior* cosseno entre $n$ chaves independentes cresce, em ordem dominante, como $\sqrt{2\ln n / d}$. Em um grande índice de busca, essa coincidência de fundo de pior caso é várias vezes maior que $1/\sqrt{d}$, de modo que uma chave relevante precisa superar um patamar bem mais alto — e é exatamente isso que o treinamento promove (o Exercício :exref:`ex_mdl-geometry-linear-algebraic-ops-random-cosines` coloca números concretos nesse efeito).

<!--en:f9f996c7-->
## Hiperplanos e Fronteiras de Decisão

<!--en:09326fa0-->
Um classificador linear faz duas perguntas geométricas sobre uma entrada $\mathbf{x}$: de que lado de uma fronteira de decisão ela cai, e a que distância ela está dessa fronteira? Ao longo desta seção, escrevemos a fronteira como $\mathbf{w}\cdot\mathbf{x} + b = 0$.

<!--en:267a7007-->
### Hiperplanos e Distância com Sinal

<!--en:ded15950-->
No plano, essa equação define uma reta, e um exemplo rápido mostra os papéis de $\mathbf{w}$ e $b$. Tome $\mathbf{w} = (2, 1)$ e $b = -1$. Os pontos que satisfazem $2x + y - 1 = 0$ formam a reta $y = 1 - 2x$. Todo ponto $\mathbf{x}$ sobre essa reta satisfaz $\mathbf{w}\cdot\mathbf{x} = -b$, de modo que sua sombra sobre $\mathbf{w}$ tem sempre o mesmo comprimento com sinal da :eqref:`eq_mdl-signed-length`:

<!--en:de579ee2-->
Geometricamente, a reta é perpendicular a $\mathbf{w}$ e o cruza na posição com sinal $-b/\|\mathbf{w}\|$, à distância $|b|/\|\mathbf{w}\| = 1/\sqrt{5} \approx 0.45$ da origem.

<!--en:5b710d5e-->
Nada muda em dimensões mais altas. Um *hiperplano* em $\mathbb{R}^d$ é um conjunto $\{\mathbf{x} : \mathbf{w}\cdot\mathbf{x} + b = 0\}$ com $\mathbf{w} \neq \mathbf{0}$; chamamos $\mathbf{w}$ de seu vetor *normal* e $b$ de seu *deslocamento* (offset). Trata-se simplesmente de uma cópia transladada do subespaço $\mathbf{w}\cdot\mathbf{x} = 0$, que tem dimensão $d - 1$ (:numref:`subsec_mdl-rank`): uma reta em $\mathbb{R}^2$, um plano em $\mathbb{R}^3$ e uma folha plana de dimensão $783$ dentro do espaço das imagens. O hiperplano particiona $\mathbb{R}^d$ em dois *semiespaços*, $\mathbf{w}\cdot\mathbf{x} + b > 0$ e $\mathbf{w}\cdot\mathbf{x} + b < 0$. Ajustar $b$ translada o hiperplano paralelamente a si mesmo ao longo de $\mathbf{w}$ sem incliná-lo.

<!--en:b183d8d7-->
A que distância está um ponto arbitrário $\mathbf{x}$ do hiperplano? Escolha qualquer ponto $\mathbf{x}_0$ pertencente ao hiperplano, de modo que $\mathbf{w}\cdot\mathbf{x}_0 = -b$. A distância de $\mathbf{x}$ ao hiperplano é o comprimento com sinal da sombra do deslocamento $\mathbf{x} - \mathbf{x}_0$ sobre a normal $\mathbf{w}$, fornecendo a *distância com sinal*

<!--en:6df46c96-->
Repare que $\mathbf{x}_0$ desaparece por completo: a distância com sinal depende apenas de $\mathbf{x}$, $\mathbf{w}$ e $b$. Ela é positiva do lado para o qual $\mathbf{w}$ aponta, negativa do lado oposto e nula sobre o próprio hiperplano. Em nosso exemplo plano, a origem fica à distância com sinal $-1/\sqrt{5}$, enquanto o ponto $(1, 1)$ tem pontuação $\mathbf{w}\cdot\mathbf{x} + b = 2$, situando-se à distância com sinal $+2/\sqrt{5} \approx 0.89$ do lado positivo; seu ponto mais próximo na reta é $(1, 1) - (2/5)(2, 1) = (0.2, 0.6)$. O ponto $(0, 1)$ tem pontuação $0$ e está diretamente sobre a reta (:numref:`fig_mdl-la-hyperplane`).

<!--en:9318899b-->
![O hiperplano $\mathbf{w}\cdot\mathbf{x}+b=0$ com normal $\mathbf{w}$. À esquerda: para $\mathbf{w}=(2, 1)$ e $b=-1$, o hiperplano é a reta $2x+y=1$ à distância $1/\sqrt{5}$ da origem; o ponto $(1, 1)$ está à distância com sinal $2/\sqrt{5}$ do lado para o qual $\mathbf{w}$ aponta, e o semiplano sombreado é $\mathbf{w}\cdot\mathbf{x}+b>0$. À direita: em três dimensões, a mesma equação define um plano.](../img/mdl-la-hyperplane.svg)

<!--en:07751cce-->
Para um exemplo rotulado $(\mathbf{x}, y)$ com $y \in \{-1, +1\}$, também queremos saber se ele cai do lado *correto*. Multiplicar a distância com sinal pelo rótulo define a *margem*, $y\,(\mathbf{w}\cdot\mathbf{x} + b)/\|\mathbf{w}\|$, que é positiva quando a classificação está correta e cresce quanto mais fundo o ponto estiver dentro de seu próprio semiespaço. Reescalonar $(\mathbf{w}, b) \to (c\mathbf{w}, cb)$ para qualquer $c > 0$ deixa tanto o hiperplano quanto a margem inalterados, enquanto multiplica a pontuação bruta $\mathbf{w}\cdot\mathbf{x} + b$ por $c$. Qualquer função objetivo de aprendizado que maximize a pontuação bruta precisa, portanto, restringir a escala de $\mathbf{w}$.

<!--en:18cd2177-->
### O Classificador da Média Mais Próxima

<!--en:894b69eb-->
Qual hiperplano devemos escolher para separar duas classes? A regra mais simples não exige nenhum treinamento iterativo: atribua $\mathbf{x}$ à classe cuja média estiver mais próxima. Notavelmente, essa regra é ela própria um único hiperplano. Sejam $\bar{\mathbf{x}}_0$ e $\bar{\mathbf{x}}_1$ as médias das duas classes. Expandindo ambas as distâncias ao quadrado, o termo quadrático $\|\mathbf{x}\|^2$ cancela-se dos dois lados:

<!--en:9317fa38-->
Usando a identidade $\|\mathbf{a}\|^2 - \|\mathbf{c}\|^2 = (\mathbf{a} - \mathbf{c})\cdot(\mathbf{a} + \mathbf{c})$, a desigualdade final torna-se $\mathbf{w}\cdot\mathbf{x} + b > 0$ com

<!--en:3f565447-->
Portanto, a regra da “média mais próxima” nada mais é do que o hiperplano mediatriz: sua normal aponta de uma média para a outra, e ele passa exatamente pelo ponto médio entre elas. Não há nenhum limiar a ajustar manualmente, e a regra é invariante a reescalonamentos uniformes dos pixels: multiplicar cada pixel por $c > 0$ leva $\mathbf{w} \to c\mathbf{w}$ e $b \to c^2 b$, multiplicando todas as pontuações por $c^2$ sem alterar uma única previsão (o Exercício :exref:`ex_mdl-geometry-linear-algebraic-ops-nearest-centroid` estende essa invariância a rotações e translações, além de construir um reescalonamento por pixel que *altera* as previsões).

<!--en:bed05b0b-->
Antes de testar esse classificador em camisetas e calças, inspecionemos as médias das duas classes e calculemos o ângulo entre elas.

<!--en:caaa38a9-->
Ambas as imagens médias são borradas, mas imediatamente reconhecíveis. Elas estão separadas por apenas cerca de $33^\circ$ (um cosseno de $0.84$), longe da ortogonalidade, pois ambas as peças ocupam o centro claro do quadro. Ver as duas médias tão próximas em ângulo poderia nos deixar pessimistas, mas o classificador da média mais próxima não exige médias ortogonais; ele depende apenas de sua *diferença*. Vamos avaliá-lo em todas as $2{,}000$ imagens de teste de camisetas e calças.

<!--en:25abcf77-->
A regra classifica corretamente cerca de $92\%$ das imagens de teste, colocando apenas $169$ das $2{,}000$ do lado errado. Tudo o que fizemos foi tirar a média de cada classe e verificar de que lado de um único hiperplano cai cada imagem de teste.

<!--en:302a4735-->
Para entender de onde vêm os erros restantes, comprimimos cada imagem de teste em um único número, sua distância com sinal da :eqref:`eq_mdl-signed-distance` até a fronteira, e traçamos o histograma de cada classe.

<!--en:ede3ffaa-->
As duas classes formam modas distintas cujas caudas atravessam a fronteira. As camisetas formam uma corcova larga centrada perto de $-4$, enquanto as calças formam um pico mais estreito perto de $+4$ com uma longa cauda estendendo-se até zero. Em média, cada classe situa-se perto da distância com sinal de sua média de treinamento, $\mp\|\mathbf{w}\|/2 \approx \mp 3.2$. Quantifiquemos esse quadro calculando o desvio padrão de cada classe ao longo de $\mathbf{w}$ e contando quantos exemplos caem do lado errado.

<!--en:f7018da8-->
Ao longo de $\mathbf{w}$, as camisetas têm desvio padrão de cerca de $2.4$ e as calças de cerca de $1.7$, com $101$ camisetas e $68$ calças classificadas incorretamente. Como o centro de cada classe está a menos de dois desvios padrão da fronteira, uma taxa de erro de vários pontos percentuais é perfeitamente esperada. Repare na limitação intrínseca da regra do ponto médio: ela olha apenas para as médias das duas classes e não tem como levar em conta o tamanho ou o formato de nenhuma das duas nuvens. O que acontece quando a aplicamos a pares mais difíceis e visualmente bem mais parecidos, como camisetas contra camisas ou suéteres contra casacos?

<!--en:12d45569-->
A acurácia cai drasticamente: camisetas contra camisas recua para cerca de $79\%$, e suéteres contra casacos para cerca de $72\%$. As colunas restantes explicam o motivo. Cada média de treinamento fica à distância $\|\mathbf{w}\|/2$ da fronteira, e o que governa a sobreposição é essa distância medida em unidades do desvio padrão de cada classe ao longo de $\mathbf{w}$. Para camisetas e calças, a folga é de $1.4$ a $1.9$ desvios padrão. Para os dois pares mais difíceis, ela encolhe para apenas $0.6$ a $1.0$ desvio padrão, de modo que uma fronteira posicionada no ponto médio corta em cheio o corpo principal de ambas as classes. O remédio é inclinar $\mathbf{w}$ para longe das direções ao longo das quais as classes variam muito, que é a ideia por trás do discriminante linear de Fisher (Exercício :exref:`ex_mdl-geometry-linear-algebraic-ops-fisher-direction`). A regressão softmax dá um passo além ao aprender tanto a inclinação quanto o deslocamento diretamente dos dados, enquanto uma rede profunda transforma as próprias entradas em uma representação na qual as classes se tornam quase separáveis por um único hiperplano.

<!--en:9e773092-->
### Camadas como Hiperplanos Empilhados

<!--en:dba2c88b-->
Uma camada linear de rede neural executa muitos testes de hiperplano em paralelo. O elemento $i$ do produto matriz–vetor $\mathbf{A}\mathbf{x}$ é o produto escalar da linha $i$ de $\mathbf{A}$ com $\mathbf{x}$, uma pontuação $\mathbf{a}_i\cdot\mathbf{x}$ contra a normal $\mathbf{a}_i$, e somar um vetor de viés transforma cada elemento em uma pontuação de hiperplano. Por exemplo, a camada softmax de dez classes da :numref:`sec_softmax` no Fashion-MNIST armazena dez normais $\mathbf{w}_1, \ldots, \mathbf{w}_{10}$ e dez deslocamentos. Como ela prevê a classe de maior pontuação, a fronteira de decisão que separa as classes $i$ e $j$ é o hiperplano $(\mathbf{w}_i - \mathbf{w}_j)\cdot\mathbf{x} + (b_i - b_j) = 0$, onde suas duas pontuações empatam.

<!--en:f52205a0-->
Para ver isso concretamente, tome a matriz recorrente deste capítulo, $\mathbf{A} = \left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$, e a entrada $\mathbf{x} = (2, -1)$. A primeira linha produz $1\cdot 2 + 2\cdot(-1) = 0$, significando que $\mathbf{x}$ está diretamente sobre o hiperplano pela origem com normal $(1, 2)$. A segunda linha produz $-2 - 3 = -5$, colocando $\mathbf{x}$ no lado negativo do hiperplano de normal $(-1, 3)$ à distância com sinal $-5/\sqrt{10} \approx -1.58$. Empilhar ambos os resultados fornece $\mathbf{A}\mathbf{x} = (0, -5)$.

<!--en:18123cee-->
Enxergar $\mathbf{A}\mathbf{x}$ linha por linha revela uma camada linear como uma pilha de testes de hiperplano, mas deixa sem resposta duas perguntas essenciais: quais entradas a transformação colapsa em zero, e quando sua ação pode ser invertida? Ler exatamente o mesmo produto coluna por coluna responde a ambas as perguntas na :numref:`sec_mdl-linear-maps`.

<!--en:30ac03ff-->
## Resumo

<!--en:95f216a3-->
O produto escalar estende comprimentos, ângulos e projeções do plano para qualquer dimensão usando exatamente as mesmas fórmulas. Projetar sobre uma reta ou um subespaço produz o único ponto mais próximo, caracterizado por um resíduo ortogonal ao espaço alvo; desse único fato geométrico decorrem a desigualdade de Cauchy–Schwarz (que torna bem definidos os ângulos em alta dimensão) e as equações normais de mínimos quadrados. O processo de Gram–Schmidt converte qualquer lista geradora em uma base ortonormal, produzindo o fator $\mathbf{Q}$ da fatoração QR. Embora direções aleatórias em $\mathbb{R}^d$ sejam quase ortogonais com cossenos típicos da ordem de $1/\sqrt{d}$, conjuntos reais de imagens passam longe da isotropia, de modo que um cosseno observado só é significativo em relação a pares não relacionados da mesma distribuição. Por fim, o classificador da média mais próxima define um único hiperplano mediatriz entre as médias das duas classes: alcança cerca de $92\%$ de acurácia em camisetas contra calças, mas cai para $72\%$–$79\%$ em pares visualmente semelhantes, nos quais a dispersão das classes ao longo da normal à fronteira faz diferença.

<!--en:2294243a-->
## Exercícios

<!--en:2f3f25a5-->
1. [code] **Cossenos entre vetores aleatórios.**
    1. Amostre $1{,}000$ pares de vetores unitários aleatórios independentes em $d = 10{,}000$ dimensões normalizando vetores gaussianos padrão e calcule o cosseno de cada par. Compare o desvio padrão empírico com a previsão $1/\sqrt{d} = 0.01$ da proposição de quase ortogonalidade e informe o maior $|\cos\theta|$ observado.
    1. Um sistema de busca compara uma consulta contra $n$ chaves e retorna a chave de maior cosseno. Modele a consulta e as chaves como vetores unitários aleatórios independentes em $d = 256$ dimensões. Calcule o máximo dos $n$ cossenos para $n = 10$, $10^3$ e $10^5$, e compare-o com $\sqrt{2\ln n / d}$, a estimativa de ordem dominante para o máximo de $n$ sorteios gaussianos independentes de variância $1/d$. Quão grande é o cosseno alcançado por uma chave sem relação como melhor resultado entre $10^5$ chaves? Como deve escalar com $n$ e $d$ um limiar para declarar dois embeddings relacionados?
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-random-cosines`

<!--en:ea01aada-->
1. **Médias mais próximas e invariância.** A regra da média mais próxima atribui $\mathbf{x}$ à classe $1$ quando $\mathbf{w}\cdot\mathbf{x} + b > 0$, em que $\mathbf{w} = \bar{\mathbf{x}}_1 - \bar{\mathbf{x}}_0$ e $b = -\mathbf{w}\cdot\tfrac12(\bar{\mathbf{x}}_0 + \bar{\mathbf{x}}_1)$.
    1. Suponha que toda imagem de treinamento e de teste sofra a mesma transformação $\mathbf{x} \mapsto c\mathbf{Q}\mathbf{x} + \mathbf{z}$, em que $c > 0$, $\mathbf{Q}$ é quadrada com $\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}$ e $\mathbf{z}$ é um vetor fixo, e que recalculemos as médias das classes e $b$. Mostre que nenhuma previsão muda e conecte isso ao reescalonamento $\mathbf{w} \to c\mathbf{w}$, $b \to c^2 b$ discutido no texto.
    1. Padronizar cada pixel para variância unitária substitui $\mathbf{x}$ por $\mathbf{D}\mathbf{x}$ para uma matriz diagonal positiva $\mathbf{D}$. Construa duas médias de classe e um ponto de teste em $\mathbb{R}^2$ cuja classe prevista se inverta sob uma matriz $\mathbf{D}$ desse tipo.
    1. Com $q$ classes sob a regra da média mais próxima, mostre que a região atribuída à classe $i$ é a interseção dos $q - 1$ semiespaços $(\bar{\mathbf{x}}_i - \bar{\mathbf{x}}_j)\cdot\mathbf{x} + b_{ij} > 0$ para $j \neq i$, e determine $b_{ij}$. Compare isso com as fronteiras entre pares $(\mathbf{w}_i - \mathbf{w}_j)\cdot\mathbf{x} + (b_i - b_j) = 0$ de uma camada softmax: qual escolha de pesos e vieses faz uma camada softmax reproduzir o classificador da média mais próxima?
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-nearest-centroid`

<!--en:21bae1e5-->
1. **Projetores ortogonais e oblíquos.**
    1. Seja $\mathbf{P}$ uma matriz que satisfaz $\mathbf{P}^2 = \mathbf{P}$ e $\mathbf{P}^\top = \mathbf{P}$. Mostre que, para todo $\mathbf{x}$, $\mathbf{P}\mathbf{x}$ pertence ao espaço coluna de $\mathbf{P}$ e $\mathbf{x} - \mathbf{P}\mathbf{x}$ é ortogonal a ele. Deduza pelo teorema de Pitágoras que $\mathbf{P}\mathbf{x}$ é o ponto mais próximo no espaço coluna, sem recorrer a uma base ortonormal.
    1. A matriz $\mathbf{P}_{\mathrm{o}} = \left(\begin{smallmatrix}1&1\\0&0\end{smallmatrix}\right)$ satisfaz $\mathbf{P}_{\mathrm{o}}^2 = \mathbf{P}_{\mathrm{o}}$, mas não é simétrica. Para $\mathbf{x} = (1, 1)$, calcule $\mathbf{P}_{\mathrm{o}}\mathbf{x}$ e a projeção ortogonal de $\mathbf{x}$ sobre o mesmo espaço coluna (o primeiro eixo coordenado), juntamente com a distância de cada uma até $\mathbf{x}$. Ao longo de que direção $\mathbf{P}_{\mathrm{o}}$ projeta os pontos?
    1. Mostre que qualquer matriz $\mathbf{P}$ com $\mathbf{P}^2 = \mathbf{P}$ decompõe todo $\mathbf{x}$ como $\mathbf{P}\mathbf{x} + (\mathbf{x} - \mathbf{P}\mathbf{x})$, com o primeiro termo no espaço coluna de $\mathbf{P}$ e o segundo em seu espaço nulo $\{\mathbf{z} : \mathbf{P}\mathbf{z} = \mathbf{0}\}$. Mostre que esses dois subespaços são ortogonais se e somente se $\mathbf{P}^\top = \mathbf{P}$.
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-projectors`

<!--en:eef7d563-->
1. [code] **Inclinando a fronteira.** ● A normal da diferença das médias $\boldsymbol{\Delta} = \bar{\mathbf{x}}_1 - \bar{\mathbf{x}}_0$ ignora como as imagens de cada classe se espalham em torno de sua média. Seja $\mathbf{C}$ a média das duas matrizes de covariância intraclasse no conjunto de treinamento. O discriminante linear de Fisher :cite:`Fisher.1936` seleciona a normal $\mathbf{w}$ que maximiza

   $$
   J(\mathbf{w}) = \frac{(\mathbf{w}\cdot\boldsymbol{\Delta})^2}{\mathbf{w}^\top\mathbf{C}\mathbf{w}},
   $$

   a separação ao quadrado entre as médias projetadas das classes dividida pela variância intraclasse das projeções. Quando $\mathbf{C}$ é definida positiva ($\mathbf{v}^\top\mathbf{C}\mathbf{v} > 0$ para todo $\mathbf{v} \neq \mathbf{0}$), sua inversa $\mathbf{C}^{-1}$ existe e o maximizador satisfaz $\mathbf{w} \propto \mathbf{C}^{-1}\boldsymbol{\Delta}$. (Este exercício utiliza a inversa matricial da :numref:`subsec_mdl-inverses`, a definição positiva da :numref:`subsec_mdl-psd` e o número de condicionamento da :numref:`subsec_mdl-condition-number`.)
    1. Mostre que $J(c\mathbf{w}) = J(\mathbf{w})$ para todo $c \neq 0$. Quando $\mathbf{C} = s^2\mathbf{I}$, aplique Cauchy–Schwarz para mostrar que $\boldsymbol{\Delta}$ maximiza $J$.
    1. Usando os arrays `X0` e `X1` de camisetas e calças do texto, calcule $\mathbf{C}$ e seja $\bar s^2 = \operatorname{tr}(\mathbf{C})/784$ a variância média dos pixels. Para essas imagens, $\mathbf{C}$ tem número de condicionamento de cerca de $10^9$ porque alguns pixels da borda são quase constantes. Para $\gamma \in \{10^{-4}, 10^{-2}, 1, 10^{2}, 10^{4}\}$, forme a normal regularizada $\mathbf{w}_\gamma = (\mathbf{C} + \gamma\bar s^2\mathbf{I})^{-1}\boldsymbol{\Delta}$, posicione a fronteira no ponto médio das duas médias e avalie a acurácia de treinamento e de teste. Em seguida, separe $1{,}000$ imagens de treinamento por classe para validação, recalcule $\mathbf{C}$ e as médias das classes nas imagens restantes, escolha $\gamma$ pela acurácia de validação no conjunto separado e trace novamente o histograma das distâncias com sinal usando esse $\mathbf{w}_\gamma$.
    1. Por que $\mathbf{w}_\gamma$ alinha-se a $\boldsymbol{\Delta}$ quando $\gamma \to \infty$? Por que multiplicar o regularizador por $\bar s^2$ em vez de somar um múltiplo fixo de $\mathbf{I}$?
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-fisher-direction`

<!--en:a770551a-->
1. [code] **Gram–Schmidt em ponto flutuante.** ● O processo de Gram–Schmidt pode ser executado em duas ordens algebricamente equivalentes. O Gram–Schmidt clássico (CGS) calcula $\mathbf{q}_j$ normalizando $\mathbf{a}_j - \sum_{i<j}(\mathbf{q}_i\cdot\mathbf{a}_j)\,\mathbf{q}_i$, como em nosso exemplo de dois vetores. O Gram–Schmidt modificado (MGS) inicializa $\mathbf{v} = \mathbf{a}_j$, atualiza $\mathbf{v} \leftarrow \mathbf{v} - (\mathbf{q}_i\cdot\mathbf{v})\,\mathbf{q}_i$ sequencialmente para $i = 1, \ldots, j-1$ e, por fim, normaliza $\mathbf{v}$.
    1. Mostre que CGS e MGS produzem vetores idênticos em aritmética exata.
    1. Implemente ambos os algoritmos e execute-os nas matrizes de Hilbert $\mathbf{H}_n$ de elementos $1/(i + j - 1)$ para $n = 4, 6, 8, 10, 12$, cujas colunas são quase linearmente dependentes. Trace a norma de Frobenius $\|\mathbf{Q}^\top\mathbf{Q} - \mathbf{I}\|_F$ em função de $n$ para CGS, MGS e `np.linalg.qr`. Para cada método, em qual $n$ a matriz $\mathbf{P} = \mathbf{Q}\mathbf{Q}^\top$ deixa de atuar como projetor, conforme medido por $\|\mathbf{P}^2 - \mathbf{P}\|_F$?
    1. Aplique duas vezes a etapa de subtração do CGS a cada coluna, executando a segunda passagem sobre o vetor deixado pela primeira. Quão próximas da ortonormalidade ficam as colunas resultantes em comparação com uma única passagem do CGS e com o MGS? Explique a melhora comparando o tamanho das componentes ao longo de $\mathbf{q}_1, \ldots, \mathbf{q}_{j-1}$ que entram na primeira passagem contra as que entram na segunda.
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-gram-schmidt`

<!--en:582ab067-->
1. [extended] **Empacotando direções quase ortogonais.** ●● Embora $\mathbb{R}^d$ comporte no máximo $d$ direções mutuamente ortogonais, ele pode acomodar muitíssimo mais direções cujos cossenos entre pares permaneçam pequenos. :citet:`Elhage.Hume.Olsson.ea.2022` usam essa geometria para explicar como uma camada de largura $d$ pode representar mais do que $d$ características em *superposição* como direções quase ortogonais. Suas características são *esparsas*: cada uma ativa apenas em uma pequena fração das entradas, de modo que somente algumas precisam ser lidas ao mesmo tempo. Sejam $\mathbf{u}_1, \ldots, \mathbf{u}_n$ vetores unitários em $\mathbb{R}^d$, empilhados como linhas de $\mathbf{U} \in \mathbb{R}^{n \times d}$, e seja $\mu = \max_{i \neq j}|\mathbf{u}_i\cdot\mathbf{u}_j|$ sua pior interferência entre pares.
    1. Expanda $\sum_{i,j}(\mathbf{u}_i\cdot\mathbf{u}_j)^2$ em coordenadas e mostre que ela é igual a $\sum_{k,l}\bigl(\sum_i u_{ik}u_{il}\bigr)^2$, a soma dos quadrados dos elementos da matriz $d \times d$ $\mathbf{U}^\top\mathbf{U}$. Limite essa soma por baixo usando seus $d$ termos diagonais juntamente com Cauchy–Schwarz na forma $\sum_{k=1}^d a_k^2 \ge \bigl(\sum_k a_k\bigr)^2/d$, observando que $\sum_k (\mathbf{U}^\top\mathbf{U})_{kk} = n$. Limite a soma original por cima por $n + n(n-1)\mu^2$ para deduzir a *cota de Welch* :cite:`Welch.1974`:

       $$
       \mu^2 \ge \frac{n - d}{d\,(n - 1)}.
       $$

       Avalie essa cota para $d = 32$ com $n = 64$ e $n = 512$.
    1. Uma cota da união sobre todos os pares mostra que direções aleatórias independentes mantêm $\mu \le \varepsilon$ para $n$ da ordem de $e^{d\varepsilon^2/4}$ (:numref:`sec_mdl-concentration-generalization`). Para $d = 32$ e $n \in \{64, 128, 256, 512\}$, calcule $\mu$ para vetores unitários aleatórios e compare-o com a cota de Welch.
    1. Reduza $\mu$ diretamente por otimização: minimize $\sum_{i \neq j}(\mathbf{u}_i\cdot\mathbf{u}_j)^{p}$ para uma potência par como $p = 10$ por meio de passos de gradiente sobre $\mathbf{U}$, renormalizando cada linha após cada passo. Para $d \in \{16, 32, 48, 64\}$ e $n \in \{d, 2d, 4d, 8d, 16d\}$, trace $\mu$ em função de $n$ para vetores aleatórios, vetores otimizados e a cota de Welch.
    1. Use essas curvas para estimar, para cada $d$, o maior $n$ para o qual as direções otimizadas mantêm $\mu \le 0.2$. Como essa capacidade cresce com $d$ em comparação com a taxa $e^{d\varepsilon^2/4}$ das direções aleatórias? Como mudariam suas conclusões se algumas características fossem mais importantes que outras, ou se muitas características ativassem simultaneamente?
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-packing-directions`

<!--en:95b92a21-->
[Discussões](https://d2l.discourse.group/t/410)

<!--en:c42dea04-->
[Discussões](https://d2l.discourse.group/t/1084)

<!--en:b4721c01-->
[Discussões](https://d2l.discourse.group/t/1085)

<!--en:b4721c01-2-->
[Discussões](https://d2l.discourse.group/t/1085)

<!--en:15467fc6-->
Vetores, Ângulos e Projeções<br>**produtos escalares · sombras ortogonais · Cauchy–Schwarz · subespaços e QR · cossenos em alta dimensão · hiperplanos**

<!--en:a9c1ec6a-->
::: {.slide title="Um Único Produto Escalar Classifica 92% das Imagens de Teste"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:47056570-->
- **Três operações geométricas em ML:** os modelos *comparam* representações (similaridade), *ajustam* alvos (projeção de mínimos quadrados) e *separam* classes (fronteiras por hiperplanos).

<!--en:fa0bc20e-->
- **Um teste concreto em $\mathbb{R}^{784}$:** cada imagem $28 \times 28$ do Fashion-MNIST é um ponto em um espaço de $784$ dimensões onde nenhum desenho é possível.

<!--en:415ac22a-->
- **O classificador mais simples:** tire a média de todas as camisetas e de todas as calças de treinamento e atribua cada imagem de teste à média mais próxima — regra que se reduz a um único produto escalar e alcança **$92\%$ de acurácia de teste**.

<!--en:cd796efe-->
::: {.slide title="Vetores como Pontos e como Deslocamentos"}

<!--en:bbf06bea-->
[Geometria Vetorial]{.kicker}

<!--en:4b544592-->
- **Visão como ponto:** um vetor $\mathbf{v} = (3, 2)$ indica uma posição fixa de coordenadas em relação à origem $\mathbf{0}$, transformando um conjunto de $n$ exemplos em uma nuvem de $n$ pontos em $\mathbb{R}^d$.

<!--en:c0b51f40-->
- **Visão como direção:** o mesmo vetor representa um deslocamento ($3$ passos para a direita, $2$ passos para cima) que pode começar em qualquer ponto; todas as setas paralelas de mesmo comprimento representam o mesmo vetor.

<!--en:ec195854-->
- **O motor do produto escalar:** toda grandeza geométrica em $\mathbb{R}^d$ nasce de uma operação simétrica ($|\mathbf{u}| = \sqrt{\mathbf{u}\cdot\mathbf{u}}$):
  $$\mathbf{u}^\top\mathbf{v} = \mathbf{u}\cdot\mathbf{v} = \sum_{i=1}^d u_i v_i$$

<!--en:6a5e329f-->
::: {.slide title="Soma Ponta com Origem e Deslocamento Relativo"}

<!--en:bbf06bea-2-->
[Geometria Vetorial]{.kicker}

<!--en:721efa3d-->
- **Soma vetorial ($\mathbf{u} + \mathbf{v}$):** na visão de deslocamento, somar dois vetores significa seguir a seta $\mathbf{u}$ e depois seguir a seta $\mathbf{v}$ a partir de sua ponta.

<!--en:8ee882f2-->
- **Subtração vetorial ($\mathbf{u} - \mathbf{v}$):** como $\mathbf{u} = \mathbf{v} + (\mathbf{u} - \mathbf{v})$, a diferença $\mathbf{u} - \mathbf{v}$ é exatamente a seta de deslocamento que leva o ponto $\mathbf{v}$ ao ponto $\mathbf{u}$.

<!--en:be628cf2-->
- **Distância euclidiana:** a distância entre dois pontos de dados $\mathbf{u}, \mathbf{v} \in \mathbb{R}^d$ é simplesmente o comprimento de sua seta diferença, $\|\mathbf{u} - \mathbf{v}\| = \sqrt{(\mathbf{u} - \mathbf{v})\cdot(\mathbf{u} - \mathbf{v})}$.

<!--en:99d89c25-->
::: {.slide title="Projeção sobre uma Reta: Múltiplo Mais Próximo"}

<!--en:0b4c6a7e-->
[Projeção Ortogonal]{.kicker}

<!--en:51eb74eb-->
- **Problema de ajuste 1D:** dados $\mathbf{v} = (1, 3)$ e uma direção $\mathbf{w} = (2, 1)$, qual múltiplo escalar $t\mathbf{w}$ chega mais perto de $\mathbf{v}$?

<!--en:7481d346-->
- **Curva quadrática de erro:** expandir o erro ao quadrado produz uma parábola convexa em $t$:
  $$q(t) = \|\mathbf{v} - t\mathbf{w}\|^2 = \|\mathbf{w}\|^2 t^2 - 2(\mathbf{v}\cdot\mathbf{w})t + \|\mathbf{v}\|^2$$

<!--en:eb149cb2-->
- **Mínimo único ($q'(t^\star) = 0$):** impor $2\|\mathbf{w}\|^2 t - 2(\mathbf{v}\cdot\mathbf{w}) = 0$ fornece $t^\star = (\mathbf{v}\cdot\mathbf{w})/(\mathbf{w}\cdot\mathbf{w})$. Em nosso par, $t^\star = 5/5 = 1$, dando sombra $(2, 1)$ e resíduo $\mathbf{r} = (-1, 2)$.

<!--en:aa1da602-->
::: {.slide title="Ortogonalidade e Pitágoras em Qualquer Dimensão"}

<!--en:0b4c6a7e-2-->
[Projeção Ortogonal]{.kicker}

<!--en:32adf452-->
- **Fórmula da projeção ortogonal:** o múltiplo de $\mathbf{w} \neq \mathbf{0}$ mais próximo de $\mathbf{v}$ é $\operatorname{proj}_{\mathbf{w}}\mathbf{v} = \frac{\mathbf{v}\cdot\mathbf{w}}{\mathbf{w}\cdot\mathbf{w}}\mathbf{w}$, deixando resíduo $\mathbf{r} = \mathbf{v} - \operatorname{proj}_{\mathbf{w}}\mathbf{v} \perp \mathbf{w}$.

<!--en:75c44c55-->
- **Teorema de Pitágoras ($\mathbf{a}\cdot\mathbf{b} = 0$):** os termos cruzados se anulam, logo $\|\mathbf{v}\|^2 = \|\operatorname{proj}_{\mathbf{w}}\mathbf{v}\|^2 + \|\mathbf{r}\|^2$ ($10 = 5 + 5$).

<!--en:dd179828-->
- **Comprimento da sombra com sinal:** multiplicar $t^\star$ por $\|\mathbf{w}\|$ fornece $(\mathbf{v}\cdot\mathbf{w})/\|\mathbf{w}\|$.

<!--en:e74383dd-->
::: {.slide title="Cauchy–Schwarz a Partir de um Triângulo Retângulo"}

<!--en:3dda3eba-->
[Ângulos em Alta Dimensão]{.kicker}

<!--en:735768a9-->
- **Desigualdade de Cauchy–Schwarz:** para todos $\mathbf{v}, \mathbf{w} \in \mathbb{R}^d$, $|\mathbf{v}\cdot\mathbf{w}| \le \|\mathbf{v}\|\,\|\mathbf{w}\|$, com igualdade se e só se $\mathbf{v}$ e $\mathbf{w}$ são colineares.

<!--en:c9875454-->
- **Demonstração em uma linha:** descartar $\|\mathbf{r}\|^2 \ge 0$ em Pitágoras fornece $\|\mathbf{v}\|^2 \ge \|\operatorname{proj}_{\mathbf{w}}\mathbf{v}\|^2 = (\mathbf{v}\cdot\mathbf{w})^2/\|\mathbf{w}\|^2$.

<!--en:56b84b5e-->
- **Desigualdade triangular:** limitar $2\mathbf{v}\cdot\mathbf{w} \le 2\|\mathbf{v}\|\|\mathbf{w}\|$ demonstra $\|\mathbf{v} + \mathbf{w}\| \le \|\mathbf{v}\| + \|\mathbf{w}\|$.

<!--en:0ad26fec-->
::: {.slide title="Definindo Ângulos e Protegendo contra Arredondamento"}

<!--en:3dda3eba-2-->
[Ângulos em Alta Dimensão]{.kicker}

<!--en:b9cf4381-->
- **Ângulo em alta dimensão:** Cauchy–Schwarz mantém a razão do cosseno em $[-1, 1]$, definindo $\theta = \arccos\!\left(\frac{\mathbf{v}\cdot\mathbf{w}}{\|\mathbf{v}\|\|\mathbf{w}\|}\right) \in [0, \pi]$.

<!--en:468639e4-->
- **Proteção em ponto flutuante:** vetores colineares podem arredondar para $1 + 2.2\times 10^{-16}$; envolva sempre as razões em `np.clip(cos, -1, 1)`.

<!--en:964e9d13-->
::: {.slide title="Espaço Gerado, Independência Linear, Base e Dimensão"}

<!--en:7ad73785-->
[Subespaços]{.kicker}

<!--en:9fdf5347-->
- **Espaço gerado e subespaços:** o conjunto de todas as combinações lineares $\operatorname{span}(\mathbf{v}_1, \ldots, \mathbf{v}_k) = \{\sum_{i=1}^k a_i \mathbf{v}_i\}$ é fechado por soma e multiplicação escalar, formando um *subespaço* que passa pela origem $\mathbf{0}$.

<!--en:0d82d0cf-->
- **Independência linear:** os vetores $\mathbf{v}_1, \ldots, \mathbf{v}_k$ são independentes quando nenhum vetor é redundante — a única combinação que produz $\sum_i a_i \mathbf{v}_i = \mathbf{0}$ é $a_1 = \cdots = a_k = 0$.

<!--en:72814f4c-->
- **Base e coordenadas únicas:** uma base de um subespaço $S$ é um conjunto gerador independente; seu número de vetores é a *dimensão* $\dim S$, e todo $\mathbf{x} \in S$ possui coordenadas únicas $(a_1, \ldots, a_k)$.

<!--en:6a09de9d-->
::: {.slide title="Ajustar uma Reta É Projetar sobre um Plano"}

<!--en:9d5ad7d6-->
[Mínimos Quadrados]{.kicker}

<!--en:acc27e82-->
- **Subespaço candidato em $\mathbb{R}^3$:** ajustar $C + Dt$ a $\mathbf{y} = (6, 0, 0)$ nos instantes $\mathbf{t} = (0, 1, 2)$ busca o vetor mais próximo $C\mathbf{1} + D\mathbf{t}$ no plano 2D $S = \operatorname{span}(\mathbf{1}, \mathbf{t})$.

<!--en:a3266051-->
- **Equações de ortogonalidade:** o resíduo $\mathbf{r} = \mathbf{y} - C\mathbf{1} - D\mathbf{t}$ deve ser perpendicular a todo o plano $S$ e, portanto, a ambos os vetores da base ($\mathbf{1}\cdot\mathbf{r} = 6 - 3C - 3D = 0$ e $\mathbf{t}\cdot\mathbf{r} = -3C - 5D = 0$):
  $$3C + 3D = 6 \implies C = 5, \; D = -3$$

<!--en:331334c2-->
- **Solução e decomposição do erro:** a melhor reta $5 - 3t$ fornece o vetor previsto $(5, 2, -1)$ e o resíduo $\mathbf{r} = (1, -2, 1)$, com $\|\mathbf{y}\|^2 = 36 = 30 + 6$.

<!--en:a60abbaa-->
::: {.slide title="Matriz de Projeção em Subespaço P = QQᵀ"}

<!--en:9d5ad7d6-2-->
[Mínimos Quadrados]{.kicker}

<!--en:37ced6b3-->
- **Matriz de base ortonormal $\mathbf{Q} \in \mathbb{R}^{n \times k}$:** as colunas $\mathbf{q}_1, \ldots, \mathbf{q}_k$ geram $S$ com $\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}_k$.

<!--en:642e838f-->
- **Único ponto mais próximo:** $\mathbf{P} = \mathbf{Q}\mathbf{Q}^\top$ projeta sobre $S$ com $\mathbf{x} - \mathbf{P}\mathbf{x} \perp S$, minimizando $\|\mathbf{x} - \mathbf{s}\|^2 = \|\mathbf{x} - \mathbf{P}\mathbf{x}\|^2 + \|\mathbf{P}\mathbf{x} - \mathbf{s}\|^2$.

<!--en:cac1d6b3-->
- **Álgebra de projetores:** idempotente ($\mathbf{P}^2 = \mathbf{P}$) e simétrica ($\mathbf{P}^\top = \mathbf{P}$).

<!--en:e0ac8e4d-->
::: {.slide title="Equações Normais vs. Projeção Ortonormal"}

<!--en:9d5ad7d6-3-->
[Mínimos Quadrados]{.kicker}

<!--en:7568ce8f-->
- **Equações normais:** $\mathbf{A}^\top(\mathbf{y} - \mathbf{A}\hat{\mathbf{x}}) = \mathbf{0} \implies \mathbf{A}^\top\mathbf{A}\hat{\mathbf{x}} = \mathbf{A}^\top\mathbf{y}$.

<!--en:8bc4ca03-->
- **Por que os resolvedores preferem QR:** formar $\mathbf{A}^\top\mathbf{A}$ eleva $\kappa(\mathbf{A})$ ao quadrado, enquanto $\mathbf{A} = \mathbf{Q}\mathbf{R}$ preserva o condicionamento.

<!--en:ff4ca9b1-->
::: {.slide title="Gram–Schmidt e a Fatoração QR"}

<!--en:3c63ed48-->
[Ortonormalização]{.kicker}

<!--en:7a6282f0-->
- **Projeção sequencial:** subtraia as projeções sobre $\mathbf{q}_1, \ldots, \mathbf{q}_{j-1}$ e normalize: $\mathbf{v}_j = \mathbf{a}_j - \sum_{i<j}(\mathbf{q}_i\cdot\mathbf{a}_j)\mathbf{q}_i$, $\mathbf{q}_j = \mathbf{v}_j/\|\mathbf{v}_j\|$.

<!--en:daa4d4fb-->
- **Par $2 \times 2$ resolvido:** $\mathbf{a}_1 = (3, 4) \implies \mathbf{q}_1 = (0.6, 0.8)$; $\mathbf{a}_2 = (1, 0) \implies \mathbf{v}_2 = (0.64, -0.48) \implies \mathbf{q}_2 = (0.8, -0.6)$.

<!--en:6da00f6f-->
- **Forma triangular superior $\mathbf{A} = \mathbf{Q}\mathbf{R}$:** inverter os passos fornece $r_{ij} = \mathbf{q}_i\cdot\mathbf{a}_j$ ($i \le j$).

<!--en:286e457d-->
::: {.slide title="Gram–Schmidt à Mão vs. QR de Householder"}

<!--en:3c63ed48-2-->
[Ortonormalização]{.kicker}

<!--en:7b10f373-->
Comparar nossa ortogonalização de Gram–Schmidt em dois passos com `np.linalg.qr` confirma que ambos constroem a mesma base ortonormal a menos de inversões de sinal nas colunas:

<!--en:b997392c-->
**Reflexões em ponto flutuante:** as bibliotecas numéricas calculam $\mathbf{A} = \mathbf{Q}\mathbf{R}$ usando reflexões de Householder em vez das subtrações do Gram–Schmidt clássico, preservando a ortogonalidade até a precisão de máquina mesmo quando as colunas são quase colineares.

<!--en:dad93edf-->
::: {.slide title="Similaridade de Cosseno em Espaço de Alta Dimensão"}

<!--en:2c8c006e-->
[Geometria em Alta Dimensão]{.kicker}

<!--en:fcad341a-->
- **Métrica direcional invariante à escala:** a similaridade de cosseno $\cos\theta = (\mathbf{v}\cdot\mathbf{w})/(\|\mathbf{v}\|\|\mathbf{w}\|) \in [-1, 1]$ mede alinhamento puramente direcional.

<!--en:58e0fc94-->
- **Invariância ao brilho:** escurecer uma imagem para $10\%$ altera a distância euclidiana, mas mantém $\cos\theta = 1$.

<!--en:bbc6f58c-->
- **Busca vs. atenção:** o aprendizado contrastivo (SimCLR, CLIP) normaliza os vetores, enquanto a atenção usa $\mathbf{q}\cdot\mathbf{k}/\sqrt{d}$.

<!--en:f448c7b3-->
::: {.slide title="Direções Aleatórias em ℝᵈ São Quase Ortogonais"}

<!--en:b61e1bca-->
[Concentração de Medida]{.kicker}

<!--en:4ad33aaa-->
- **Baseline isotrópico:** fixe um vetor unitário $\mathbf{u} \in \mathbb{R}^d$ e sorteie $\mathbf{v}$ uniformemente na esfera unitária. Por invariância rotacional, tome $\mathbf{u} = \mathbf{e}_1$ para ter $\cos\theta = v_1$.

<!--en:6c0b2989-->
- **Média e variância:** a simetria de sinal dá $\mathbb{E}[\cos\theta] = \mathbb{E}[v_1] = 0$, e a simetria entre coordenadas em $\sum_{i=1}^d v_i^2 = 1$ força $d\,\mathbb{E}[v_1^2] = 1$:
  $$\operatorname{Var}(\cos\theta) = \mathbb{E}[v_1^2] = \frac{1}{d}$$

<!--en:f6f01709-->
- **Pico de concentração:** cossenos aleatórios típicos escalam como $1/\sqrt{d}$ ($\approx 0.036$ em $\mathbb{R}^{784}$), concentrando-se em um pico estreito em torno de $0$ ($90^\circ$).

<!--en:da8845d5-->
::: {.slide title="Simulando Cossenos Aleatórios vs. de Imagens Reais"}

<!--en:b61e1bca-2-->
[Concentração de Medida]{.kicker}

<!--en:9e0232b9-->
Normalizar vetores gaussianos padrão confirma a dispersão $1/\sqrt{784} \approx 0.036$, ao passo que imagens reais de teste do Fashion-MNIST comportam-se de modo bem diferente:

<!--en:0b9f0e27-->
::: {.slide title="Simulando Cossenos Aleatórios vs. de Imagens Reais (cont.)"}

<!--en:b61e1bca-3-->
[Concentração de Medida]{.kicker}

<!--en:afc91a62-->
::: {.slide title="Por Que Dados Reais Afastam-se do Baseline Isotrópico"}

<!--en:dd90cc28-->
[Geometria dos Dados]{.kicker}

<!--en:e90f7b36-->
- **Deslocamento para o ortante positivo ($\approx 0.60 \pm 0.18$):** pixels brutos em $[0, 1]^{784}$ pertencem ao ortante não negativo, onde produtos escalares nunca são negativos.

<!--en:ec842e69-->
- **Baixa dimensão efetiva após centralizar ($\approx 0.00 \pm 0.34$):** subtrair a imagem média centraliza os cossenos em $0$, mas a dispersão de $0.34$ corresponde a $d_{\text{eff}} = 1/0.34^2 \approx 8.6$ dimensões.

<!--en:d4d1d8aa-->
- **Regra de benchmark em busca:** compare sempre os cossenos com pares aleatórios da *mesma* distribuição de dados.

<!--en:7afc305b-->
::: {.slide title="Por Que a Atenção por Produto Escalar Divide por √d"}

<!--en:ab6d2e14-->
[Geometria de Transformers]{.kicker}

<!--en:eab1533c-->
- **Crescimento da variância ($\operatorname{Var}(\mathbf{q}\cdot\mathbf{k}) = d$):** para elementos independentes de variância unitária, $d$ produtos não correlacionados $q_i k_i$ somam desvio padrão $\sqrt{d}$.

<!--en:1120da0b-->
- **Evitando a saturação do softmax:** em $d = 64$, pontuações brutas têm $\sigma = 8$, levando uma diferença de $1\sigma$ para $(0.9997, 0.0003)$; dividir por $\sqrt{d} = 8$ restaura $(0.73, 0.27)$.

<!--en:6e319573-->
- **Limiar de busca entre $n$ chaves:** o maior cosseno de fundo entre $n$ chaves aleatórias escala como $\sqrt{2\ln n / d}$.

<!--en:eb0e7757-->
::: {.slide title="Hiperplanos e Distância com Sinal até a Fronteira"}

<!--en:a376ac07-->
[Fronteiras de Decisão Lineares]{.kicker}

<!--en:2e7febb2-->
- **Equação do hiperplano:** em $\mathbb{R}^d$, $\{\mathbf{x} : \mathbf{w}\cdot\mathbf{x} + b = 0\}$ com normal $\mathbf{w} \neq \mathbf{0}$ e deslocamento $b$ é uma folha plana $(d-1)$-dimensional que divide o espaço em dois semiespaços ($\gtrless 0$).

<!--en:c2267dda-->
- **Fórmula da distância com sinal:** escolher qualquer $\mathbf{x}_0$ sobre o hiperplano ($\mathbf{w}\cdot\mathbf{x}_0 = -b$) e projetar $\mathbf{x} - \mathbf{x}_0$ sobre $\mathbf{w}$ fornece:
  $$\text{dist}(\mathbf{x}) = \frac{\mathbf{w}\cdot(\mathbf{x} - \mathbf{x}_0)}{\|\mathbf{w}\|} = \frac{\mathbf{w}\cdot\mathbf{x} + b}{\|\mathbf{w}\|}$$

<!--en:09a59ef3-->
- **Margem geométrica:** para rótulo $y \in \{-1, +1\}$, a margem $y(\mathbf{w}\cdot\mathbf{x} + b)/\|\mathbf{w}\|$ é positiva quando a classificação está correta e invariante à escala sob $(\mathbf{w}, b) \mapsto (c\mathbf{w}, cb)$.

<!--en:82739b85-->
::: {.slide title="A Classificação pela Média Mais Próxima É um Único Hiperplano"}

<!--en:61e48d66-->
[Classificadores Lineares]{.kicker}

<!--en:8dbf045f-->
- **Cancelamento quadrático:** em $\|\mathbf{x} - \bar{\mathbf{x}}_1\|^2 < \|\mathbf{x} - \bar{\mathbf{x}}_0\|^2$, o termo $\|\mathbf{x}\|^2$ cancela-se em ambos os lados.

<!--en:5eb1a43a-->
- **Hiperplano mediatriz:** a normal $\mathbf{w} = \bar{\mathbf{x}}_1 - \bar{\mathbf{x}}_0$ e o deslocamento no ponto médio $b = -\mathbf{w}\cdot\tfrac{1}{2}(\bar{\mathbf{x}}_0 + \bar{\mathbf{x}}_1)$ alcançam $92\%$ de acurácia em camisetas vs. calças.

<!--en:5470f574-->
::: {.slide title="Histograma da Distância com Sinal e Sobreposição de Classes"}

<!--en:445e312d-->
[Análise de Erros]{.kicker}

<!--en:c26972f0-->
- **Projeção 1D ao longo de $\mathbf{w}$:** projetar todas as $2{,}000$ imagens de teste sobre a normal $\mathbf{w} = \bar{\mathbf{x}}_1 - \bar{\mathbf{x}}_0$ comprime cada imagem de $784$ pixels em sua distância com sinal $(\mathbf{w}\cdot\mathbf{x} + b)/\|\mathbf{w}\|$ até a fronteira.

<!--en:981006e8-->
- **Médias das classes em $\mp\|\mathbf{w}\|/2 \approx \mp 3.2$ (picos perto de $\mp 4$):** as camisetas formam uma corcova larga ($\sigma \approx 2.4$) no lado negativo e as calças formam um pico mais estreito ($\sigma \approx 1.7$) no lado positivo.

<!--en:5ac9a725-->
- **Sobreposição das caudas ($169$ erros):** como a fronteira fica a $1.4\sigma$–$1.9\sigma$ do centro de cada classe, as caudas cruzam o zero ($101$ camisetas e $68$ calças classificadas incorretamente).

<!--en:2e2673f0-->
::: {.slide title="Por Que a Média Mais Próxima Falha em Pares de Alta Variância"}

<!--en:fecb6f23-->
[Limitações do Classificador]{.kicker}

<!--en:6621ae01-->
- **Razão entre sinal e dispersão:** a regra do ponto médio olha apenas para os centroides das classes $\bar{\mathbf{x}}_0, \bar{\mathbf{x}}_1$ e ignora o quanto cada nuvem se espalha ao longo de $\mathbf{w}$:

<!--en:36b1ca05-->
- **De $92\%$ para $72\%$:** em peças visualmente parecidas (camiseta vs. camisa, suéter vs. casaco), a semidistância $\|\mathbf{w}\|/2$ encolhe para $0.6\sigma$–$1.0\sigma$, cortando em cheio ambas as nuvens.

<!--en:f189fd46-->
- **Camadas como hiperplanos empilhados:** uma camada linear $\mathbf{A}\mathbf{x} + \mathbf{b}$ avalia $m$ pontuações de hiperplano em paralelo (uma por linha), e o aprendizado via discriminante de Fisher, regressão softmax ou representações profundas inclina as normais para longe das direções de alta variância.

<!--en:7ed1e7fb-->
::: {.slide title="Teste de Conceitos: Projeções, Cossenos e Hiperplanos"}

<!--en:26a317d8-->
[Teste de Conceitos]{.kicker}

<!--en:6bb59b70-->
1. **Projeção e Pitágoras:** projete $\mathbf{v} = (3, 2)$ sobre $\mathbf{w} = (2, 1)$, encontre o resíduo $\mathbf{r}$ e verifique $\|\mathbf{v}\|^2 = \|\operatorname{proj}_{\mathbf{w}}\mathbf{v}\|^2 + \|\mathbf{r}\|^2$.

<!--en:327acaa2-->
2. **Escala da atenção:** em uma cabeça de transformer com dimensão $d = 100$ e elementos de consulta/chave de variância unitária, qual é o desvio padrão dos produtos escalares brutos $\mathbf{q}\cdot\mathbf{k}$ antes do reescalonamento?

<!--en:fc0cdb87-->
3. **Visão por linhas de hiperplanos:** para $\mathbf{A} = \left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$ e $\mathbf{x} = (2, -1)$, quais são as distâncias com sinal de $\mathbf{x}$ aos dois hiperplanos pela origem definidos pelas linhas de $\mathbf{A}$?

<!--en:c334d885-->
**Respostas:**
**1.** $t^\star = \frac{8}{5} = 1.6$, logo $\operatorname{proj}_{\mathbf{w}}\mathbf{v} = (3.2, 1.6)$ e $\mathbf{r} = (-0.2, 0.4)$, com $\mathbf{r}\cdot\mathbf{w} = 0$ e $13 = 12.8 + 0.2$.
**2.** $\operatorname{Std}(\mathbf{q}\cdot\mathbf{k}) = \sqrt{d} = 10$, razão pela qual a atenção divide as pontuações por $\sqrt{100} = 10$.
**3.** A linha 1 dá $\mathbf{a}_1\cdot\mathbf{x} = 0$ (está exatamente sobre o hiperplano 1); a linha 2 dá $\mathbf{a}_2\cdot\mathbf{x} = -5$, logo a distância com sinal é $-5/\sqrt{10} \approx -1.58$.

<!--en:a1a0ae70-->
::: {.slide title="Resumo: Vetores, Ângulos e Projeções"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:f51ab8b6-->
| Conceito | Fórmula matemática | Propriedade-chave / papel no aprendizado profundo |

<!--en:c3d67178-->
| **Projeção em reta** | $\operatorname{proj}_{\mathbf{w}}\mathbf{v} = \frac{\mathbf{v}\cdot\mathbf{w}}{\mathbf{w}\cdot\mathbf{w}}\mathbf{w}$ | Resíduo $\mathbf{r} = \mathbf{v} - \operatorname{proj}_{\mathbf{w}}\mathbf{v} \perp \mathbf{w}$; Pitágoras $\|\mathbf{v}\|^2 = \|\operatorname{proj}\|^2 + \|\mathbf{r}\|^2$ |

<!--en:f162a735-->
| **Cauchy–Schwarz e ângulo** | $|\mathbf{v}\cdot\mathbf{w}| \le \|\mathbf{v}\|\|\mathbf{w}\|$, $\cos\theta = \frac{\mathbf{v}\cdot\mathbf{w}}{\|\mathbf{v}\|\|\mathbf{w}\|}$ | Mantém o cosseno em $[-1, 1]$ em qualquer dimensão; limite a $[-1, 1]$ em aritmética de ponto flutuante |

<!--en:8937a78b-->
| **Projetor em subespaço** | $\mathbf{P} = \mathbf{Q}\mathbf{Q}^\top$ ($\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}_k$) | Único ponto mais próximo em $S$; idempotente ($\mathbf{P}^2 = \mathbf{P}$) e simétrico ($\mathbf{P}^\top = \mathbf{P}$) |

<!--en:e358e2c3-->
| **Mínimos quadrados e QR** | $\mathbf{A}^\top\mathbf{A}\hat{\mathbf{x}} = \mathbf{A}^\top\mathbf{y}$, $\mathbf{A} = \mathbf{Q}\mathbf{R}$ | QR por Gram–Schmidt / Householder evita elevar $\kappa(\mathbf{A})$ ao quadrado nas equações normais |

<!--en:70268dc5-->
| **Cossenos aleatórios em $\mathbb{R}^d$** | $\mathbb{E}[\cos\theta] = 0$, $\operatorname{Var}(\cos\theta) = 1/d$ | Direções aleatórias ficam a $\pm 1/\sqrt{d}$ da ortogonalidade; a atenção reescala por $1/\sqrt{d}$ |

<!--en:fc4fcee6-->
| **Hiperplano e média mais próxima** | $\text{dist}(\mathbf{x}) = \frac{\mathbf{w}\cdot\mathbf{x} + b}{\|\mathbf{w}\|}$, $\mathbf{w} = \bar{\mathbf{x}}_1 - \bar{\mathbf{x}}_0$ | O hiperplano mediatriz atinge $92\%$ em camisetas vs. calças; camadas lineares empilham $m$ hiperplanos |
