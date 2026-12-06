<!--en:79fa9fa0-->
# A Regra da Cadeia em Grafos Computacionais

<!--en:9b276d51-->
Todo passo de treinamento neste livro começa com uma única chamada, `backward()` ou `grad`, que retorna a inclinação da perda em relação a cada peso da rede. Na :numref:`sec_mdl-multivariable_calculus`, vimos o que essas inclinações significam: juntas, elas formam o gradiente, o vetor que prevê como a perda varia sob qualquer pequeno deslocamento conjunto dos parâmetros. O que ainda não explicamos é como um programa calcula milhões dessas inclinações em aproximadamente o tempo necessário para avaliar a rede algumas vezes. A abordagem ingênua, deslocando um peso por vez e reexecutando a rede para cada perturbação, exige uma passagem separada por peso e rapidamente se torna inviável.

<!--en:1cc5c285-->
A regra da cadeia faz muito melhor, e o motivo é fácil de enxergar antes mesmo de escrever qualquer álgebra. Uma rede neural é uma composição profunda de funções simples, de modo que as derivadas em relação aos seus muitos pesos compartilham quase todo o trabalho: a influência de cada peso precisa percorrer as camadas posteriores para alcançar a perda. Uma única fórmula aninhada esconde essa estrutura compartilhada, ao passo que um *grafo computacional* a expõe claramente: um nó para cada valor intermediário e uma aresta direcionada para cada dependência direta. Vista em um grafo, a regra da cadeia torna-se uma soma sobre caminhos, e aproveitar o trabalho compartilhado resume-se a escolher como agrupar essa soma. Agrupar os caminhos da saída para trás fornece a derivada em relação a todas as entradas em uma única passagem. Esse agrupamento é a retropropagação.

<!--en:d586f615-->
Para tornar cada etapa concreta e fácil de verificar à mão, trabalhamos ao longo de toda a seção com pequenos grafos de variáveis escalares com valores inteiros. Todo o desenvolvimento apoia-se em um único fato da :numref:`sec_mdl-multivariable_calculus`: perto de qualquer ponto em que uma função é diferenciável, sua variação é aproximada pelo produto escalar do deslocamento com seu gradiente, o modelo linear da :numref:`subsec_mdl-gradient`. A extensão dessa ideia para camadas que levam vetores em vetores e a medição de seu custo computacional em redes reais vêm nas duas seções seguintes.

<!--en:c290ea67-->
## A Regra da Cadeia como Soma sobre Caminhos

<!--en:1672aa14-->
### Um Grafo de Escalares

<!--en:d0d323f9-->
Comecemos com um exemplo concreto pequeno o suficiente para ser acompanhado inteiramente à mão. Quatro entradas escalares $w, x, y, z$ atravessam duas camadas de variáveis intermediárias para produzir uma única saída escalar:

<!--en:8e2b508f-->
Essas equações definem um grafo acíclico direcionado (:numref:`fig_mdl-chain-1`), no qual cada nó guarda um valor intermediário e cada seta indica uma dependência funcional direta. Não há nada de especial nas operações de elevar ao quadrado; nós as escolhemos simplesmente porque mantêm todos os valores intermediários e derivadas como inteiros exatos. Ao longo desta seção, $f$ denota a saída escalar do grafo em estudo.

<!--en:77989587-->
![O grafo de dependências da :eqref:`eq_mdl-multi_func_def`: cada nó representa uma variável e cada aresta direcionada representa uma dependência funcional direta.](../img/mdl-cal-chain-net1.svg)

<!--en:1a33eb2a-->
### Dois Caminhos em um Único Passo

<!--en:e8af79fb-->
Antes de abordar o grafo inteiro, considere apenas seu passo composto final, $f(u(a,b), v(a,b))$, e pergunte como $f$ responde quando deslocamos $a$ por uma pequena quantidade $\epsilon$. Ambos os nós intermediários sentem a perturbação de acordo com suas derivadas parciais: $u$ desloca-se para $u + \epsilon\frac{\partial u}{\partial a}$, e $v$ desloca-se para $v + \epsilon\frac{\partial v}{\partial a}$. Substituir ambos os deslocamentos na aproximação linear de primeira ordem (:numref:`subsec_mdl-gradient`) de $f$ produz

<!--en:e949353b-->
Ler o coeficiente de $\epsilon$ fornece a derivada da função composta em relação a $a$, que é a regra da cadeia multivariável:

<!--en:50a33455-->
Observe os dois símbolos diferentes para diferenciação; vamos mantê-los estritamente separados daqui em diante. O símbolo curvo $\partial$ denota a derivada da função definidora de um único nó em relação a um de seus argumentos diretos, mantendo seus demais argumentos fixos. O símbolo reto $\mathrm{d}$ denota a derivada *total* $\mathrm{d}f/\mathrm{d}a$, que permite que todas as variáveis a jusante de $a$ respondam. (Para um nó de entrada, a derivada total coincide com a derivada parcial ordinária de $f$ vista como função apenas das entradas.) Geometricamente, existem dois *caminhos* direcionados pelos quais $a$ influencia $f$, a saber, $a \to u \to f$ e $a \to v \to f$. Cada caminho contribui com o produto das derivadas ao longo de suas arestas, e a derivada total soma essas contribuições sobre todos os caminhos.

<!--en:2b3a028d-->
Essa dedução espelha a demonstração em uma variável da regra da cadeia (:numref:`sec_mdl-derivative_table`): inserimos a variação linear das funções internas no modelo linear da função externa. Como duas variáveis se movem simultaneamente, porém, $f$ precisa ser *diferenciável* em $(u, v)$, e não apenas possuir derivadas parciais. Lembre o contraexemplo $2xy/(x^2+y^2)$ da :numref:`subsec_mdl-gradient`: ao longo da diagonal $x = y = t$, ambas as derivadas parciais se anulam na origem, de modo que a regra da cadeia preveria derivada igual a $0$ em $t = 0$, embora a função salte descontinuamente de $0$ para $1$ nesse ponto.

<!--en:c5d798b3-->
### Derivadas de Aresta e Derivadas Totais

<!--en:f322f94e-->
O mesmo raciocínio estende-se por indução a qualquer grafo acíclico direcionado. Defina a *derivada de aresta* de um nó em relação a um de seus pais como a derivada parcial da função daquele nó em relação a esse pai, mantendo todos os outros pais fixos. Então a derivada total de uma saída $f$ em relação a uma entrada $x$ é

<!--en:61a80f28-->
Em palavras, cada caminho direcionado de $x$ até $f$ multiplica as taxas locais de variação ao longo de suas arestas, e a derivada total soma esses produtos de caminho.

<!--en:8dbb8527-->
Um grafo com uma conexão de salto deixa claro por que derivadas de aresta e derivadas totais jamais devem ser confundidas. Considere o sistema de cinco nós

<!--en:aef4de5c-->
Aqui $f$ depende de $r$ e $s$, e também diretamente de $p$ por meio de uma aresta de salto (:numref:`fig_mdl-chain-2`). Consequentemente, a entrada $y$ alcança $f$ por três caminhos distintos: $y \to p \to r \to f$, o atalho $y \to p \to f$ e $y \to q \to s \to f$. As derivadas locais de aresta são $\partial f/\partial r = \partial f/\partial p = \partial f/\partial s = 1$, $\partial r/\partial p = 2p$, $\partial s/\partial q = 2q$, $\partial p/\partial y = 1$ e $\partial q/\partial y = -1$. Somar os três produtos de caminho resulta em

<!--en:fc5cf4d8-->
Podemos conferir isso diretamente substituindo tudo em $f$: $f = (x+y)^2 + (x+y) + (x-y)^2$, cuja derivada em relação a $y$ é de fato $1 + 4y$. Em $(x, y) = (1, 2)$, temos $p = 3$ e $q = -1$, de modo que os três caminhos contribuem com $6 + 1 + 2 = 9 = 1 + 4 \cdot 2$. Observe a distinção nítida no nó $p$: a derivada de *aresta* $\partial f/\partial p$ vale apenas $1$ (mantendo $r$ fixo), ao passo que a derivada *total* $\mathrm{d}f/\mathrm{d}p$ leva em conta tanto a aresta de salto quanto a rota indireta via $r$, resultando em $2p + 1 = 7$. Confundir essas duas grandezas é o erro mais comum ao aplicar a regra da cadeia multivariável.

<!--en:9d185778-->
![O grafo de dependências da :eqref:`eq_mdl-multi_func_def_2`: a entrada $y$ alcança $f$ por três caminhos, a saber, $y\to p\to r\to f$, a aresta de salto $y\to p\to f$ e $y\to q\to s\to f$.](../img/mdl-cal-chain-net2.svg)

<!--en:1d9f6bb7-->
Esse ponto de vista de soma sobre caminhos também explica como os gradientes percorrem arquiteturas profundas. Mecanismos que abrem ou fecham caminhos, como os portões em uma LSTM (:numref:`sec_lstm`) ou as conexões de salto em uma rede residual (:numref:`sec_resnet`), moldam diretamente o aprendizado ao controlar quais caminhos levam o sinal de gradiente de volta às camadas iniciais.

<!--en:c3c9823b-->
## Retropropagação

<!--en:5cbd0f46-->
Como identidade matemática, a soma sobre caminhos :eqref:`eq_mdl-chain-rule-paths` é completamente geral: ela fornece toda derivada de todo grafo computacional. Como algoritmo literal, porém, ela é inviável, pois o número de caminhos pode crescer exponencialmente com a profundidade. Mesmo uma simples cadeia de $m$ estágios com dois nós paralelos por estágio já contém $2^m$ caminhos do início ao fim. Felizmente, esses caminhos se sobrepõem fortemente, e qualquer subproduto compartilhado por muitos caminhos precisa ser calculado apenas uma vez. A ordem em que colocamos em evidência esses subprodutos compartilhados determina o custo computacional.

<!--en:b052fdcc-->
### Modo Direto

<!--en:0d53ea45-->
Vamos comparar duas maneiras de fatorar a soma em nossa função de quatro entradas :eqref:`eq_mdl-multi_func_def` no ponto $(w, x, y, z) = (1, 1, -2, 1)$. Uma *passagem direta* avalia os nós em ordem topológica: $a = 1^2 = 1$, $b = 3^2 = 9$, $u = 10^2 = 100$, $v = (-8)^2 = 64$ e $f = 164^2 = 26896$. A partir desses valores nos nós, lemos todas as derivadas locais de aresta:

<!--en:6fe669d2-->
Cada derivada de aresta é um número local calculado unicamente a partir de um nó e de seus pais imediatos.

<!--en:0de02097-->
Para encontrar $\mathrm{d}f/\mathrm{d}w$, observe que todos os quatro caminhos de $w$ até $f$ passam primeiro por $a$ ou $b$ e depois por $u$ ou $v$. Fatorar os caminhos da entrada $w$ para frente através do grafo fornece

<!--en:fc39b061-->
As duas somas entre parênteses são simplesmente $\mathrm{d}u/\mathrm{d}w = 160$ e $\mathrm{d}v/\mathrm{d}w = 64$, as derivadas totais dos nós intermediários em relação a $w$. Propagar a sensibilidade a uma entrada adiante pelo grafo dessa maneira chama-se *modo direto*. Podemos verificar esse cálculo em Python puro:

<!--en:01324504-->
O modo direto retorna $\mathrm{d}f/\mathrm{d}w = 73472$, mas nenhuma de suas derivadas intermediárias pode ser reutilizada para $x$, $y$ ou $z$: tanto $\mathrm{d}u/\mathrm{d}w$ quanto $\mathrm{d}v/\mathrm{d}w$ estão vinculadas apenas a $w$. Como treinar uma rede neural exige a derivada de uma única perda escalar em relação a cada parâmetro, calculá-las uma entrada por vez deixa sem uso a maior parte da estrutura compartilhada.

<!--en:bdf523ee-->
### Adjuntos e a Passagem Reversa

<!--en:d99fe186-->
A solução consiste em inverter a perspectiva: manter fixa a saída em vez da entrada. O modo direto fixava uma entrada e perguntava como cada nó a jusante respondia a ela. Agora fixamos a única saída $f$ e perguntamos como ela responde a cada nó a montante. Defina o *adjunto* $\bar{n}$ de um nó $n$ como a derivada total $\mathrm{d}f/\mathrm{d}n$ da saída em relação a $n$: a soma dos produtos das derivadas de aresta sobre todos os caminhos direcionados de $n$ até $f$. Todo caminho desse tipo precisa sair de $n$ por um de seus filhos imediatos $c$, e os caminhos restantes de $c$ até $f$ somam $\bar{c}$. Agrupar a soma sobre caminhos :eqref:`eq_mdl-chain-rule-paths` por essa primeira aresta transforma-a em uma recursão simples:

<!--en:d431eb95-->
Apenas derivadas locais de aresta e os adjuntos de nós a jusante aparecem no lado direito. Partindo de $\bar f = 1$ e visitando os nós em ordem topológica reversa, o adjunto de cada filho já é conhecido no momento em que precisamos dele. No grafo com aresta de salto :eqref:`eq_mdl-multi_func_def_2`, por exemplo, a recursão fornece $\bar r = 1$ e $\bar p = \bar r \cdot 2p + \bar f \cdot 1 = 7$, coincidindo com a derivada total que encontramos antes. Aplicar a mesma varredura ao nosso grafo de quatro entradas fornece:

<!--en:058ba842-->
* $\bar{a} = \bar{u}\cdot 20 + \bar{v}\cdot(-16) = 1312$ e
  $\bar{b} = \bar{u}\cdot 20 + \bar{v}\cdot 16 = 11808$;

<!--en:febc6148-->
* $\bar{w} = \bar{x} = \bar{a}\cdot 2 + \bar{b}\cdot 6 = 73472$ e
  $\bar{y} = \bar{z} = \bar{a}\cdot 2 - \bar{b}\cdot 6 = -68224$.

<!--en:f6c81987-->
Uma única *passagem reversa* produz assim, de uma só vez, as derivadas parciais em relação a todas as quatro entradas (:numref:`fig_mdl-cal-backward-sweep`). Vamos executar essa varredura reversa em Python, reutilizando as derivadas de aresta da célula anterior.

<!--en:154bbe90-->
![(a) A passagem direta registra o valor de cada nó e a derivada local de cada aresta. (b) A passagem reversa acumula os adjuntos a partir de $\bar f = 1$, resultando em $\bar a = 328\cdot 20 + 328\cdot(-16) = 1312$ e $\bar w = 1312\cdot 2 + 11808\cdot 6 = 73472$.](../img/mdl-cal-backward-sweep.svg)

<!--en:91d07a0e-->
As derivadas em relação a $w$ e $x$ coincidem, assim como aquelas em relação a $y$ e $z$, pois $f$ depende de suas entradas apenas por meio das combinações $w + x$ e $y + z$.

<!--en:5f9e192e-->
Uma rápida contagem de operações torna a vantagem concreta. O modo direto precisa de seis multiplicações por entrada (duas para cada uma dentre $\mathrm{d}u/\mathrm{d}w$, $\mathrm{d}v/\mathrm{d}w$ e $\mathrm{d}f/\mathrm{d}w$), ou $24$ no total para todas as quatro entradas. A passagem reversa precisa de quatro multiplicações para calcular $\bar a$ e $\bar b$ e depois duas por entrada, ou $12$ no total, porque percorre a parte superior compartilhada do grafo apenas uma vez. Um fator de dois em um grafo de brinquedo é modesto, mas a diferença cresce rapidamente com o número de entradas: cada entrada adicional custa ao modo direto uma passagem inteira pelo grafo, enquanto a passagem reversa precisa de apenas mais duas multiplicações.

<!--en:c4e1ee21-->
### Retropropagação em um Framework

<!--en:7d234ed0-->
Calcular derivadas propagando adjuntos da saída de volta às entradas é a *retropropagação* :cite:`Rumelhart.Hinton.Williams.ea.1988`, que a :numref:`sec_backprop` aplica a perceptrons multicamadas. Todo motor moderno de diferenciação automática executa exatamente essas duas passagens: registra valores intermediários (ou as operações necessárias para formar derivadas de aresta) durante a passagem direta e, em seguida, acumula adjuntos durante a passagem reversa. Vamos conferir nosso cálculo manual contra a diferenciação automática do framework nas mesmas quatro entradas.

<!--en:b511dc74-->
O framework retorna $(73472, 73472, -68224, -68224)$, coincidindo com os adjuntos do nosso cálculo manual. A concordância é exata e não aproximada porque todo número intermediário é um inteiro menor que $2^{24}$, que a precisão simples representa sem erro de arredondamento.

<!--en:674d3790-->
Até aqui cada nó em nossos grafos foi um escalar, e pudemos contar multiplicações de cabeça. Em uma rede neural real, cada camada leva um vetor em um vetor, de modo que as derivadas de aresta tornam-se matrizes e a ordem em que essas matrizes são multiplicadas importa muito mais do que a ordem das multiplicações escalares. Damos esse passo na :numref:`sec_mdl-matrix-calculus`.

<!--en:30ac03ff-->
## Resumo

<!--en:80fc84f9-->
Em um grafo computacional, a derivada total de uma saída em relação a uma entrada é igual à soma, sobre todos os caminhos direcionados entre elas, dos produtos das derivadas locais de aresta. O adjunto de um nó, a derivada total da saída em relação àquele nó, reúne todos os caminhos que partem dele. Fatorar esses caminhos por sua primeira aresta de saída produz uma recursão que, executada de trás para frente a partir da saída, calcula todos os adjuntos em uma única passagem. Essa acumulação reversa é a retropropagação. Propagar uma entrada para frente, em contrapartida, calcula apenas a derivada daquela entrada, razão pela qual diferenciar uma perda escalar em relação a muitos parâmetros é sempre feito de trás para frente.

<!--en:2294243a-->
## Exercícios

<!--en:fd8d1db7-->
1. [code] **Passagem reversa para duas unidades tanh.** Uma rede com uma entrada $x$, duas unidades ocultas e uma saída calcula, para um alvo $t$,

   $$h_i = \tanh(w_i x + b_i) \quad (i = 1, 2), \qquad f = v_1 h_1 + v_2 h_2, \qquad \ell = \tfrac12 (f - t)^2.$$

    1. Desenhe o grafo de dependências de $\ell$. Em Python puro, escreva uma passagem direta que armazene cada valor intermediário e uma passagem reversa que retorne as derivadas parciais de $\ell$ em relação a todos os seis parâmetros $w_1, b_1, w_2, b_2, v_1, v_2$. Confira-as contra a diferenciação automática em $x = 1.5$, $t = 0.5$ e $(w_1, b_1, w_2, b_2, v_1, v_2) = (0.5, 0, -1, 0.2, 1, -0.5)$. Qual derivada intermediária é reutilizada por todas as seis derivadas parciais?
    1. Defina $w_1 = 5$ e $x = 2$, mantendo os demais valores. Calcule $\partial \ell / \partial w_1$ com a passagem reversa em Python puro e explique sua ordem de grandeza a partir do produto das derivadas de aresta ao longo de seu caminho. Compare-o com o valor retornado pela diferenciação automática em precisão simples e explique a diferença. O que isso implica para o treinamento de uma unidade cuja pré-ativação é grande?
    1. Defina $w_1 = w_2$, $b_1 = b_2$ e $v_1 = v_2$. Mostre pela passagem reversa que ambas as unidades recebem gradientes idênticos, de modo que a descida de gradiente as mantém idênticas em todos os passos. O que isso implica para a inicialização das unidades ocultas?

<!--en:f18a9b71-->
1. **Caminhos em uma pilha residual.** ● Em um modelo unidimensional das redes residuais da :numref:`sec_resnet`, blocos escalares calculam $x_{l+1} = x_l + g_l(x_l)$ para $l = 0, \ldots, m-1$ com funções diferenciáveis $g_l$.
    1. Use a regra da cadeia para escrever $\partial x_m / \partial x_0$ como um produto de $m$ fatores.
    1. Expanda o produto e associe cada termo a um caminho direcionado de $x_0$ até $x_m$ no grafo de dependências. Quantos caminhos existem, e quantos deles passam por exatamente $k$ das funções $g_l$? Compare o número de caminhos com o número de multiplicações de que uma passagem reversa precisa para calcular $\partial x_m / \partial x_0$.
    1. Para uma rede treinada com $m = 54$ blocos residuais, :citet:`Veit.Wilber.Belongie.2016` constataram que quase todo o gradiente flui pelos caminhos que atravessam de $5$ a $17$ blocos. Que fração de todos os caminhos eles representam? Suponha agora que $g_l'(x_l) = c > 0$ para todo bloco. Qual valor de $c$ faz os caminhos através de cerca de $11$ blocos contribuírem mais para $\partial x_m / \partial x_0$, e que parcela da derivada os caminhos através de $5$ a $17$ blocos passam então a carregar?

<!--en:94a5ffd8-->
1. [code] **Verificações de gradiente em precisão simples.** ● Uma verificação de gradiente compara uma passagem reversa com a diferença central $\bigl(f(w + h, x, y, z) - f(w - h, x, y, z)\bigr) / (2h)$. Seja $f$ a função da :eqref:`eq_mdl-multi_func_def`, cuja derivada parcial exata em $(w, x, y, z) = (1, 1, -2, 1)$ é $\partial f / \partial w = 73472$.
    1. Implemente $f$ em NumPy e calcule a diferença central nesse ponto para $h = 10^{-1}, 10^{-2}, \ldots, 10^{-12}$, uma vez em `float64` e outra em `float32`. Trace o erro relativo em função de $h$ em eixos log-log para ambas as precisões e leia o melhor $h$ e o menor erro relativo de cada uma.
    1. O erro da diferença central compõe-se de uma parcela de truncamento de ordem $h^2$ mais uma parcela de arredondamento de ordem $\varepsilon_{\textrm{mach}} |f| / h$, em que o épsilon de máquina $\varepsilon_{\textrm{mach}}$ vale cerca de $2.2 \times 10^{-16}$ para `float64` e $1.2 \times 10^{-7}$ para `float32`. Por quais fatores o melhor $h$ e o menor erro relativo devem mudar de `float64` para `float32`? Compare os fatores previstos com o gráfico.
    1. Qual tolerância sobre o erro relativo uma verificação de gradiente em `float32` pode usar sem rejeitar uma passagem reversa correta? Por que verificações de gradiente são executadas em precisão dupla?
    1. Por que a estimativa em `float32` torna-se exatamente zero para os menores valores de $h$?
   :exlabel:`ex_mdl-multivariable-calculus-gradient-check`

<!--en:c1136f50-->
[Discussões](https://d2l.discourse.group/t/36877)

<!--en:6517b282-->
A Regra da Cadeia em Grafos Computacionais<br>**DAGs de dependência · derivadas de aresta vs. totais · soma sobre caminhos · modo direto · adjuntos e retropropagação**

<!--en:93948f9f-->
::: {.slide title="Por Que Uma Passagem Reversa Substitui um Milhão de Perturbações"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:5cfd0b5d-->
- **Gargalo da perturbação:** deslocar $N = 10^8$ parâmetros um por vez exige $10^8$ passagens diretas separadas.

<!--en:1368ff45-->
- **Subcaminhos compartilhados a jusante:** o efeito de cada parâmetro inicial percorre exatamente as mesmas camadas superiores para alcançar a perda escalar $f$.

<!--en:72a78c07-->
- **Retropropagação como fatoração de caminhos:** agrupar a regra da cadeia de soma sobre caminhos de $f$ para trás reutiliza cada derivada a jusante em todas as entradas.

<!--en:8eb9ca3e-->
::: {.slide title="Representando uma Função como um Grafo Computacional"}

<!--en:438da543-->
[Grafos Acíclicos Direcionados]{.kicker}

<!--en:0932638a-->
- **Benchmark concreto inteiro de 4 entradas:** quatro entradas $(w, x, y, z)$ passam pelos nós da Camada 1 $a = (w + x + y + z)^2$ e $b = (w + x - y - z)^2$, depois pelos nós da Camada 2 $u = (a + b)^2$ e $v = (a - b)^2$, para produzir a saída escalar:
  $$f(u, v) = (u + v)^2$$

<!--en:67869503-->
- **Nós e arestas direcionadas:** cada nó armazena uma variável intermediária, e uma aresta direcionada $n \to c$ indica que a fórmula definidora do nó $c$ recebe $n$ diretamente como argumento.

<!--en:4504860f-->
- **Aritmética inteira exata:** elevar ao quadrado mantém todos os valores de nós e derivadas como inteiros exatos, permitindo verificar cada passo sem arredondamento de ponto flutuante.

<!--en:7affa82f-->
::: {.slide title="Propagando uma Perturbação por Ramos Paralelos"}

<!--en:27498137-->
[Regra da Cadeia Multivariável]{.kicker}

<!--en:38f697ae-->
- **1. Perturbar filhos intermediários:** deslocar $a \mapsto a + \epsilon$ altera $u$ em $\Delta u \approx \epsilon\frac{\partial u}{\partial a}$ e $v$ em $\Delta v \approx \epsilon\frac{\partial v}{\partial a}$.

<!--en:a85ed1ea-->
- **2. Substituir no modelo linear de $f(u, v)$:** $\Delta f \approx \frac{\partial f}{\partial u}\Delta u + \frac{\partial f}{\partial v}\Delta v$.

<!--en:d98145bd-->
- **3. Somar ramos paralelos:** $\frac{\mathrm{d}f}{\mathrm{d}a} = \frac{\partial f}{\partial u}\frac{\partial u}{\partial a} + \frac{\partial f}{\partial v}\frac{\partial v}{\partial a}$.

<!--en:e6dae895-->
::: {.slide title="Derivadas de Aresta (∂) vs. Derivadas Totais (d)"}

<!--en:1fcc4bdb-->
[Notação e Semântica]{.kicker}

<!--en:77a0a0c5-->
- **Derivada de aresta $\frac{\partial c}{\partial n}$:** derivada parcial local da fórmula do filho $c$ em relação ao pai $n$, mantendo **todos os outros pais diretos de $c$ fixos**.

<!--en:5d5ec7d4-->
- **Derivada total (adjunto) $\bar{n} = \frac{\mathrm{d}f}{\mathrm{d}n}$:** taxa total de variação da saída final $f$ quando o nó $n$ é deslocado e **todos os nós a jusante respondem** ao longo de cada caminho direcionado $n \to \cdots \to f$.

<!--en:8e055180-->
::: {.slide title="A Regra da Cadeia Geral como Soma sobre Caminhos"}

<!--en:45b0fbda-->
[Fórmula da Soma sobre Caminhos]{.kicker}

<!--en:9709fb0f-->
- **Regra da cadeia por soma de caminhos:** $\frac{\mathrm{d}f}{\mathrm{d}x} = \sum_{\text{paths } x \to \cdots \to f} \prod_{(u \to v)} \frac{\partial v}{\partial u}$ (multiplica-se ao longo das arestas de cada caminho, soma-se entre caminhos paralelos).

<!--en:a9cf7fbd-->
- **Explosão exponencial da enumeração ingênua:** um grafo de $m$ estágios com 2 nós paralelos por estágio tem $2^m$ caminhos; a programação dinâmica (AD) fatora nós compartilhados em tempo $O(|\text{Edges}|)$.

<!--en:8a58818e-->
::: {.slide title="Conexões de Salto e Interferência entre Múltiplos Caminhos"}

<!--en:b02ff776-->
[Exemplo Resolvido]{.kicker}

<!--en:44e25374-->
- **Um DAG de 5 nós com aresta de salto:** sejam $p = x + y$, $q = x - y$, $r = p^2$, $s = q^2$ e $f(r, p, s) = r + p + s$.

<!--en:c869085c-->
- **Três caminhos de $y$ até $f$:** o caminho $y \to p \to r \to f$ contribui com $1 \cdot 2p \cdot 1 = 2p$, a aresta de salto $y \to p \to f$ contribui com $1 \cdot 1 = 1$, e o caminho $y \to q \to s \to f$ contribui com $1 \cdot 2q \cdot (-1) = -2q$:
  $$\frac{\mathrm{d}f}{\mathrm{d}y} = 2p + 1 - 2q = 1 + 4y$$

<!--en:404c69f0-->
- **Em $(x, y) = (1, 2)$ ($p = 3, q = -1$):** os três caminhos contribuem com $6 + 1 + 2 = 9 = 1 + 4(2)$.

<!--en:0e5cc713-->
- **Aresta vs. total no nó $p$:** a aresta direta de salto tem $\frac{\partial f}{\partial p} = 1$ (mantendo $r$ fixo), ao passo que a derivada total vale $\frac{\mathrm{d}f}{\mathrm{d}p} = 2p + 1 = 7$.

<!--en:321b69d6-->
::: {.slide title="Lição Arquitetural: ResNets e Portões Moldam Caminhos"}

<!--en:8db841f9-->
[Conexão com o Aprendizado Profundo]{.kicker}

<!--en:35b09515-->
- **Pilha residual ($x_{l+1} = x_l + g_l(x_l)$):** cada bloco bifurca-se em uma aresta de salto identidade (inclinação $1$) e um ramo residual (inclinação $g_l'$), resultando em $\frac{\mathrm{d}x_m}{\mathrm{d}x_0} = \prod_{l=0}^{m-1}(1 + g_l'(x_l))$.

<!--en:2b648add-->
- **Ensemble de caminhos ($2^m$ caminhos):** expandir o produto fornece $\binom{m}{k}$ caminhos que atravessam $k$ blocos não lineares e saltam $m - k$ blocos com inclinação unitária (Veit et al., 2016).

<!--en:122b468d-->
::: {.slide title="Passagem Direta e Derivadas Locais de Aresta"}

<!--en:9b873311-->
[Rastreamento Manual: Passo 1]{.kicker}

<!--en:4945d9ff-->
- **Valores diretos em $(1, 1, -2, 1)$:** a Camada 1 produz $a = 1^2 = 1$ e $b = 3^2 = 9$; a Camada 2 produz $u = 10^2 = 100$ e $v = (-8)^2 = 64$; a saída é $f = 164^2 = 26{,}896$.

<!--en:ca63b1e8-->
- **Todas as 14 inclinações de aresta conhecidas imediatamente:** as parciais locais ($\partial a/\partial w = 2$, $\partial b/\partial w = 6$, $\partial u/\partial a = 20$, $\partial v/\partial a = -16$, $\partial f/\partial u = 328$) dependem apenas de cada nó e de seus pais imediatos.

<!--en:8665f67e-->
::: {.slide title="Modo Direto: Fatorando Caminhos de Uma Entrada para Fora"}

<!--en:7ce6ceb6-->
[Acumulação Direta]{.kicker}

<!--en:e7cd3689-->
- **Empurrar a sensibilidade de uma entrada adiante:** fixando $w$, calculamos $\mathrm{d}a/\mathrm{d}w = 2, \mathrm{d}b/\mathrm{d}w = 6 \implies \mathrm{d}u/\mathrm{d}w = 160, \mathrm{d}v/\mathrm{d}w = 64 \implies \mathrm{d}f/\mathrm{d}w = 328(160 + 64) = 73{,}472$.

<!--en:860f9882-->
- **Por que o modo direto escala mal com $N$:** as tangentes intermediárias $\mathrm{d}u/\mathrm{d}w$ e $\mathrm{d}v/\mathrm{d}w$ são específicas de $w$, exigindo $N$ varreduras separadas ($4 \times 6 = 24$ multiplicações) para $N$ entradas.

<!--en:13504114-->
::: {.slide title="Executando o Modo Direto em Python Puro"}

<!--en:f989df99-->
[Verificação em Código]{.kicker}

<!--en:cd26a198-->
Executar a passagem direta e empurrar adiante a sensibilidade a $w$ em Python confirma $\mathrm{d}f/\mathrm{d}w = 73472$ ao custo de $6$ multiplicações para essa única entrada:

<!--en:dcf580d5-->
::: {.slide title="Executando o Modo Direto em Python Puro (cont.)"}

<!--en:f989df99-2-->
[Verificação em Código]{.kicker}

<!--en:592d05ac-->
Calcular o gradiente completo sobre todas as $4$ entradas pelo modo direto exige $4 \times 6 = 24$ multiplicações ($N$ varreduras diretas separadas para $N$ entradas).

<!--en:05832826-->
::: {.slide title="Adjuntos e Fatoração de Caminhos em Modo Reverso"}

<!--en:9efce640-->
[Acumulação Reversa]{.kicker}

<!--en:8c634445-->
- **Inverta a perspectiva — fixe a saída $f$:** defina o **adjunto** $\bar{n} = \frac{\mathrm{d}f}{\mathrm{d}n}$ do nó $n$ como a derivada total da saída final $f$ em relação a $n$, inicializada em $\bar{f} = 1$.

<!--en:5e555481-->
- **Agrupe caminhos pela primeira aresta de saída:** todo caminho de $n$ até $f$ precisa avançar primeiro para algum filho imediato $c$ de $n$, e os caminhos restantes de $c$ até $f$ somam $\bar{c}$:
  $$\bar{n} = \sum_{c \in \mathrm{children}(n)} \bar{c}\,\frac{\partial c}{\partial n}$$

<!--en:d5d3e295-->
- **Uma varredura reversa para todas as entradas:** visitar os nós em ordem topológica reversa garante que cada adjunto filho $\bar{c}$ esteja pronto antes do cálculo de $\bar{n}$.

<!--en:c41ef000-->
::: {.slide title="Rastreando a Varredura Reversa por Todos os Nós"}

<!--en:ec6dc05e-->
[Rastreamento Manual: Passo 2]{.kicker}

<!--en:2b5a03c6-->
- **Recursão de adjuntos do topo à base ($\bar{n} = \sum_c \bar{c}\frac{\partial c}{\partial n}$):** inicialize $\bar{f} = 1 \implies \bar{u} = \bar{v} = 328 \implies \bar{a} = 1{,}312, \bar{b} = 11{,}808$.

<!--en:1312de57-->
- **Todas as 4 entradas em 12 multiplicações:** $\bar{w} = \bar{x} = 1312(2) + 11808(6) = 73{,}472$ e $\bar{y} = \bar{z} = 1312(2) - 11808(6) = -68{,}224$.

<!--en:2eb455af-->
::: {.slide title="Executando a Varredura Reversa em Python Puro"}

<!--en:f989df99-3-->
[Verificação em Código]{.kicker}

<!--en:1052c74e-->
Como $\bar{a} = 1312$ e $\bar{b} = 11808$ já resumem toda a parte superior do grafo, cada entrada adicional custa apenas $2$ multiplicações na camada inferior:

<!--en:d69a416f-->
Verificação de simetria: $w$ e $x$ entram em $a$ e $b$ apenas por meio de $w + x$, logo $\bar{w} = \bar{x} = 73472$; analogamente, $y$ e $z$ entram apenas por meio de $y + z$ com sinal negativo em $b$, logo $\bar{y} = \bar{z} = -68224$.

<!--en:fd1a39e6-->
::: {.slide title="Verificando os Adjuntos Manuais com o Autograd do Framework"}

<!--en:9964fa76-->
[Execução no Framework]{.kicker}

<!--en:63e288a5-->
Todo motor moderno de diferenciação automática executa exatamente esse algoritmo em duas fases — registrando valores durante a passagem direta e acumulando adjuntos durante `backward()`:

<!--en:427a0e63-->
O framework retorna `[73472., 73472., -68224., -68224.]`, coincidindo bit a bit com nosso cálculo manual porque todo valor intermediário inteiro está abaixo de $2^{24} \approx 1.68 \times 10^7$, o limite exato para inteiros do padrão IEEE 754 `float32`.

<!--en:61726cf6-->
::: {.slide title="Armadilha Prática: Verificação de Gradientes em Float32"}

<!--en:1b718c47-->
[Verificação Numérica]{.kicker}

<!--en:184a2502-->
- **Erros concorrentes em diferenças centrais:** o erro de truncamento escala como $O(h^2)$ para $h$ grande, enquanto o cancelamento subtrativo escala como $O(\varepsilon_{\text{mach}}|f|/h)$ para $h$ pequeno, resultando em $h^\star \propto \varepsilon_{\text{mach}}^{1/3}$ ótimo e erro mínimo $O(\varepsilon_{\text{mach}}^{2/3})$.

<!--en:fc0dffbe-->
- **Por que `float64` é obrigatório:** `float64` atinge erro relativo de $\sim 10^{-11}$ em $h^\star \approx 10^{-5}$, ao passo que `float32` estagna em $\sim 10^{-4}$ e sofre underflow em $w + h == w$, zerando a diferença para $h \le 10^{-8}$.

<!--en:56d4b52f-->
::: {.slide title="Teste de Conceitos: Regra da Cadeia em Grafos Computacionais"}

<!--en:b6d9a92f-->
[Revisão e Prática]{.kicker}

<!--en:e76c05a1-->
Resolva estas três questões sobre grafos computacionais e adjuntos:

<!--en:417a71d1-->
1. **Derivada de aresta vs. derivada total:** no grafo $p = x + y$, $r = p^2$, $f = r + 3p$, quais são a derivada de aresta $\frac{\partial f}{\partial p}$ e a derivada total (adjunto) $\bar{p} = \frac{\mathrm{d}f}{\mathrm{d}p}$ em $p = 4$?

<!--en:a47c490d-->
2. **Adjunto intermediário compartilhado:** em uma rede com duas unidades ocultas $h_1, h_2$, previsão $f = v_1 h_1 + v_2 h_2$ e perda $\ell = \tfrac{1}{2}(f - t)^2$, qual adjunto é calculado uma única vez e reutilizado por todos os pesos da rede?

<!--en:b73da965-->
3. **Armadilha de simetria (inicialização de pesos):** se duas unidades ocultas $h_1 = \tanh(w_1 x + b_1)$ e $h_2 = \tanh(w_2 x + b_2)$ forem inicializadas identicamente ($w_1 = w_2$, $b_1 = b_2$, $v_1 = v_2$), o que acontece com seus adjuntos $\bar{w}_1, \bar{w}_2$ durante a retropropagação?

<!--en:557b98b6-->
**Respostas:**

<!--en:5bfb03e0-->
1. A derivada direta de aresta mantendo $r$ fixo é $\frac{\partial f}{\partial p} = 3$. A derivada total soma ambos os caminhos que saem de $p$: $\bar{p} = \frac{\partial f}{\partial r}\frac{\partial r}{\partial p} + \frac{\partial f}{\partial p} = 1(2p) + 3 = 2(4) + 3 = 11$.

<!--en:29209686-->
2. Todo caminho de parâmetro até $\ell$ passa por $f$, de modo que o adjunto da previsão $\bar{f} = \frac{\mathrm{d}\ell}{\mathrm{d}f} = f - t$ é calculado uma única vez e compartilhado por todos os parâmetros.

<!--en:fb20f7c0-->
3. Como os dois caminhos são simétricos, $\bar{h}_1 = \bar{h}_2$, $\bar{w}_1 = \bar{w}_2$ e $\bar{b}_1 = \bar{b}_2$ em todos os passos, de modo que a descida de gradiente atualiza ambas as unidades de forma idêntica para sempre. As unidades ocultas devem ser inicializadas com assimetria aleatória.

<!--en:ccb5a959-->
::: {.slide title="Resumo: Grafos Computacionais e Retropropagação"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:6d283e1c-->
| Conceito / método | Fórmula matemática | Papel computacional e arquitetural |

<!--en:f1f67057-->
| **Derivada de aresta ($\partial$)** | $\frac{\partial c}{\partial n}$ (outros pais diretos de $c$ fixos) | Sensibilidade local de uma única operação elementar |

<!--en:d4f5c287-->
| **Derivada total ($\mathrm{d}$ / $\bar{n}$)** | $\bar{n} = \frac{\mathrm{d}f}{\mathrm{d}n}$ (todos os nós a jusante respondem) | Sensibilidade verdadeira da saída final $f$ ao nó intermediário $n$ |

<!--en:62309da6-->
| **Regra da cadeia por caminhos** | $\frac{\mathrm{d}f}{\mathrm{d}x} = \sum_{\text{paths } x \to f} \prod_{(u \to v)} \frac{\partial v}{\partial u}$ | Explica as vias expressas de gradiente em conexões de salto ($2^m$ caminhos em ResNets) |

<!--en:dbf5df8e-->
| **Varredura em modo direto** | $\dot{n} = \frac{\mathrm{d}n}{\mathrm{d}x_j} = \sum_{p \in \mathrm{parents}(n)} \frac{\partial n}{\partial p}\dot{p}$ | Propaga uma semente de entrada adiante; exige $N$ varreduras para $N$ parâmetros |

<!--en:2b231e80-->
| **Modo reverso (retroprop.)** | $\bar{f} = 1$, $\bar{n} = \sum_{c \in \mathrm{children}(n)} \bar{c}\frac{\partial c}{\partial n}$ | Propaga uma semente de saída para trás; calcula todos os $N$ gradientes em $1$ varredura |

<!--en:326e6598-->
| **Teste por diferença central** | $\frac{f(w+h)-f(w-h)}{2h} = f'(w) + O(h^2) + O(\frac{\varepsilon_{\text{mach}}}{h})$ | Deve rodar em `float64` ($h \approx 10^{-5}$) para evitar o piso de arredondamento de `float32` |
