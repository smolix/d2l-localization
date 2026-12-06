<!--en:9042de8d-->
# Cálculo Multivariável

<!--en:d665c952-->
Na seção anterior, estudamos uma perda como função de um único peso enquanto mantínhamos todos os outros pesos fixos. O treinamento real nunca funciona assim. Cada passo da descida de gradiente desloca todos os pesos de uma só vez; portanto, precisamos saber como a perda responde a um movimento conjunto e qual movimento conjunto a reduz mais rapidamente. Ter um milhão de inclinações separadas, uma para cada peso, não responde por si só a nenhuma das duas perguntas.

<!--en:9609d42b-->
Ainda assim, sob uma hipótese modesta, essas inclinações respondem a ambas. Quando a perda é diferenciável, o vetor de inclinações, chamado de *gradiente*, prevê em primeira ordem o efeito de qualquer pequeno movimento conjunto de uma só vez e aponta na direção de máxima subida. Para ir além e distinguir um mínimo local de uma sela, precisamos de uma tabela simétrica de segundas derivadas, a *hessiana*, que mede como a superfície se curva. Esta seção desenvolve o que esses dois objetos nos dizem sobre uma função de muitas variáveis. Como um programa de fato calcula um gradiente para uma rede grande é um problema separado, que a :numref:`sec_mdl-chain-rule-graphs` aborda a seguir.

<!--en:e339dc63-->
A :numref:`sec_calculus` já enunciou as regras de diferenciação e colocou o gradiente em prática. Aqui fornecemos os fundamentos, assim como a :numref:`sec_mdl-single_variable_calculus` fez para uma variável: demonstramos quando a aproximação linear é válida e como as segundas derivadas classificam pontos críticos. Dois resultados sustentam toda a seção: o modelo linear multivariável e o teste da segunda derivada. A breve subseção sobre planos tangentes e o material final sobre multiplicadores de Lagrange podem ser pulados com segurança em uma primeira leitura. Ao longo do texto, testaremos cada ideia em um exemplo recorrente: a função log-soma-exp de duas variáveis $f(x, y) = \log(e^x + e^y)$ avaliada em $(0, \log 2)$. Veremos que seu gradiente é o conhecido softmax.

<!--en:b50c0c6c-->
## Derivadas Parciais e o Gradiente

<!--en:7133f178-->
### Derivadas Parciais

<!--en:5dc90f87-->
Se congelarmos todos os pesos exceto $w_1$, a perda torna-se uma função de uma única variável. Sua derivada ordinária é a *derivada parcial* $\partial\ell/\partial w_1$ da :numref:`sec_calculus`: geometricamente, é a inclinação da fatia unidimensional do gráfico de $\ell$ obtida ao variar apenas $w_1$. Assim como no cálculo de uma variável, essa inclinação prevê o efeito de uma pequena variação $\epsilon_1$ apenas em $w_1$,

<!--en:75602cac-->
Vamos calcular as derivadas parciais de nosso exemplo recorrente $f(x, y) = \log(e^x + e^y)$. Mantendo $y$ fixo e diferenciando em relação a $x$, obtemos $\partial f/\partial x = e^x/(e^x+e^y)$ e, por simetria, $\partial f/\partial y = e^y/(e^x+e^y)$. No ponto $(0, \log 2)$, temos $e^x = 1$ e $e^y = 2$, de modo que $f(0, \log 2) = \log 3 \approx 1.0986$, $\partial f/\partial x = \tfrac13$ e $\partial f/\partial y = \tfrac23$. Em outras palavras, deslocar apenas $y$ eleva $f$ duas vezes mais rápido do que deslocar apenas $x$.

<!--en:7a74358f-->
### Diferenciabilidade e o Gradiente

<!--en:21c17cf5-->
As derivadas parciais nos informam a inclinação ao longo de cada eixo coordenado, um de cada vez. Elas não nos dizem automaticamente o que acontece quando todas as coordenadas se movem juntas, por exemplo, quando damos um passo a partir de $(0, \log 2)$ por $\boldsymbol{\epsilon} = (0.01, -0.03)$. É tentador supor que as duas variações coordenada a coordenada simplesmente se somam, resultando em $\tfrac13 \cdot 0.01 + \tfrac23 \cdot (-0.03)$. Esse palpite é, na verdade, uma afirmação forte sobre como $f$ se comporta perto do ponto e requer uma hipótese.

<!--en:5cf303bd-->
A hipótese é que, perto de $\mathbf{w}$, a função $\ell$ se parece linear a menos de um erro que se anula mais rápido do que o tamanho do passo. Formalmente, dizemos que $\ell$ é *diferenciável* em $\mathbf{w}$ se existir uma transformação linear $\Lambda$ tal que

<!--en:866dcc0f-->
em que $o(\|\boldsymbol{\epsilon}\|)$ denota qualquer resto que, quando dividido por $\|\boldsymbol{\epsilon}\|$, tende a zero à medida que $\boldsymbol{\epsilon} \to \mathbf{0}$.

<!--en:5f3438e4-->
Sempre que tal transformação linear $\Lambda$ existe, as derivadas parciais a determinam por completo. Tomando $\boldsymbol{\epsilon} = h\mathbf{e}_i$ na :eqref:`eq_mdl-differentiable`, dividindo ambos os lados por $h$ e fazendo $h \to 0$, forçamos $\Lambda(\mathbf{e}_i) = \partial\ell/\partial w_i$. Como $\Lambda$ é linear, sua ação sobre qualquer passo conjunto $\boldsymbol{\epsilon}$ fica então fixada:

<!--en:9f29497a-->
Chamamos esse vetor coluna $\nabla_{\mathbf{w}}\ell$ de derivadas parciais de *gradiente* de $\ell$. Substituindo-o de volta na :eqref:`eq_mdl-differentiable`, obtemos a aproximação linear multivariável

<!--en:036a5e0b-->
Compare isso com a aproximação de uma variável $f(x+\epsilon) \approx f(x) + \epsilon f'(x)$: a forma é idêntica, com a inclinação escalar substituída por um vetor e a multiplicação ordinária substituída por um produto escalar. O gradiente é o único vetor cujo produto escalar com um passo fornece a variação de primeira ordem em $\ell$. De todas as maneiras de pensar em um gradiente, esta é a que vale guardar. Ao longo deste livro, tratamos o gradiente como um vetor coluna.

<!--en:9064f264-->
Voltando ao nosso exemplo recorrente em $(0, \log 2)$, temos $\nabla f = [\tfrac13, \tfrac23]^\top$. Substituindo $\boldsymbol{\epsilon} = (0.01, -0.03)$ na :eqref:`eq_mdl-nabla_use`, prevemos $f(0.01, \log 2 - 0.03) \approx \log 3 + \tfrac13 \cdot 0.01 - \tfrac23 \cdot 0.03 \approx 1.081946$. Note que em *todo* ponto $(x, y)$, os dois elementos de $\nabla f$ são positivos e somam um: o gradiente da log-soma-exp é o softmax $\mathbf{p} = \operatorname{softmax}(x, y)$, com elementos $e^x/(e^x+e^y)$ e $e^y/(e^x+e^y)$.

<!--en:95cb5786-->
Vale a pena fazer uma pausa para entender por que a diferenciabilidade exige mais do que a mera existência de derivadas parciais. Considere $f(x, y) = 2xy/(x^2+y^2)$ com $f(0, 0) = 0$. Ao longo de ambos os eixos coordenados, $f$ é identicamente nula, de modo que ambas as derivadas parciais na origem são $0$, deixando a função constante $0$ como o único modelo linear possível. No entanto, ao longo da diagonal $x = y \neq 0$, temos $f(x, x) = 1$ não importa o quão perto cheguemos da origem, de modo que nenhuma aproximação linear pode valer ali. Aqui $f$ nem sequer é contínua na origem, e o Exercício :exref:`ex_mdl-multivariable-calculus-no-gradient` mostra que mesmo uma função contínua pode ter todas as derivadas parciais e ainda assim deixar de ser diferenciável.

<!--en:4bb642c6-->
Felizmente, raramente precisamos verificar a :eqref:`eq_mdl-differentiable` diretamente. Uma condição suficiente conveniente é que todas as derivadas parciais existam em uma vizinhança de $\mathbf{w}$ e sejam contínuas em $\mathbf{w}$ :cite:`Rudin.1976`. Como as derivadas parciais da log-soma-exp são contínuas em toda parte, ela é diferenciável em toda parte.

<!--en:00caad63-->
A definição de diferenciabilidade promete apenas que o erro de aproximação é $o(\|\boldsymbol{\epsilon}\|)$, o que significa que ele diminui mais rápido do que $\|\boldsymbol{\epsilon}\|$. Quão mais rápido ele diminui na prática? Antes de executar a próxima célula, tente adivinhar por qual fator o erro do modelo linear diminui quando reduzimos o passo $\boldsymbol{\epsilon} = (0.01, -0.03)$ por um fator de dez. O experimento abaixo usa NumPy puro para verificar.

<!--en:e161ad41-->
Em $\|\boldsymbol{\epsilon}\| \approx 0.03$, o modelo linear erra o valor verdadeiro por $1.79 \times 10^{-4}$ (apenas na quarta casa decimal), e cada redução de dez vezes no passo diminui a diferença por um fator de cem. Isso significa que o erro é de segunda ordem no passo, o que é consideravelmente mais apertado do que apenas a diferenciabilidade garante. Em breve, a hessiana nos permitirá prever essa diferença com precisão (:numref:`subsec_mdl-second-order-taylor`).

<!--en:f2122ebd-->
### Derivadas Direcionais

<!--en:fab1b612-->
Até agora usamos o gradiente para prever pequenos passos. Ele também fornece a inclinação instantânea exata ao longo de qualquer direção, não apenas ao longo dos eixos coordenados. Tome qualquer vetor unitário $\mathbf{u}$, substitua $\boldsymbol{\epsilon} = h\mathbf{u}$ na :eqref:`eq_mdl-nabla_use`, divida por $h$ e faça $h \to 0$. O resto $o(\|h\mathbf{u}\|)$ se anula, restando

<!--en:66f78010-->
O limite à esquerda é a *derivada direcional* de $\ell$ ao longo de $\mathbf{u}$; o lado direito diz que ela é simplesmente a projeção do gradiente sobre $\mathbf{u}$. Um único vetor codifica, portanto, a inclinação em todas as direções possíveis de uma só vez.

<!--en:5d5cd1b1-->
Três direções para nosso exemplo recorrente em $(0, \log 2)$ ilustram toda a gama de comportamentos. Ao longo da diagonal $\mathbf{u} = (1, 1)/\sqrt{2}$, a inclinação é $(\tfrac13 + \tfrac23)/\sqrt{2} = 1/\sqrt{2} \approx 0.707$. De fato, essa inclinação é a mesma em *todo* ponto, pois $f(x+t, y+t) = \log\bigl(e^t(e^x+e^y)\bigr) = f(x, y) + t$: avançar uma distância $\sqrt{2}\,t$ ao longo da diagonal sempre eleva $f$ em $t$. Apontar diretamente contra o gradiente, ao longo de $\mathbf{u} = -(1, 2)/\sqrt{5}$, fornece a inclinação $-(\tfrac13 + \tfrac43)/\sqrt{5} = -\sqrt{5}/3 \approx -0.745$. Por fim, ao longo de $\mathbf{u} = (2, -1)/\sqrt{5}$, a inclinação é $(\tfrac23 - \tfrac23)/\sqrt{5} = 0$, de modo que, em primeira ordem, $f$ não varia nada nessa direção.

<!--en:a4ad7a20-->
## A Geometria dos Gradientes

<!--en:500b6622-->
### Máxima Descida

<!--en:d27dcf6d-->
A descida de gradiente (:numref:`sec_linear_regression`) desloca os parâmetros por uma curta distância na direção ao longo da qual a perda cai mais rapidamente. Pela :eqref:`eq_mdl-directional-derivative`, procuramos o vetor unitário $\mathbf{v}$ cuja projeção $\mathbf{v}\cdot\nabla\ell$ seja a mais negativa possível. A :numref:`sec_calculus` identificou essa direção a partir do cosseno do ângulo entre $\mathbf{v}$ e o gradiente; a desigualdade de Cauchy–Schwarz oferece uma demonstração ainda mais limpa e confirma que a direção é única.

<!--en:e8815def-->
**Proposição (máxima subida e descida).** *Em qualquer ponto onde $\nabla \ell \neq \mathbf{0}$, entre todos os vetores unitários $\mathbf{v}$, a derivada direcional $\mathbf{v}\cdot\nabla \ell$ é maximizada por $\mathbf{v} = \nabla\ell/\|\nabla\ell\|$ e minimizada por $\mathbf{v} = -\nabla\ell/\|\nabla\ell\|$. Assim, $+\nabla \ell$ é a direção de máxima subida e $-\nabla \ell$ é a direção de máxima descida.*

<!--en:d5b6b0f0-->
**Demonstração.** A desigualdade de Cauchy–Schwarz (:numref:`sec_mdl-geometry-linear-algebraic-ops`) afirma que $|\mathbf{v}\cdot\mathbf{g}| \le \|\mathbf{v}\|\|\mathbf{g}\|$, com igualdade se e somente se $\mathbf{v}$ e $\mathbf{g}$ forem colineares. Para um vetor unitário $\mathbf{v}$ e $\mathbf{g} = \nabla \ell$, isso se escreve como

<!--en:e1cca1c3-->
Cada limitante é atingido unicamente por um vetor unitário colinear com $\nabla \ell$: o limitante superior por $\mathbf{v} = \nabla \ell/\|\nabla \ell\|$ e o limitante inferior por $\mathbf{v} = -\nabla \ell/\|\nabla \ell\|$. $\blacksquare$

<!--en:46f8d59e-->
Em nosso exemplo recorrente em $(0, \log 2)$, a direção de máxima descida é $-(1, 2)/\sqrt{5}$, com inclinação $-\|\nabla f\| = -\sqrt{5}/3 \approx -0.745$, a mais negativa das três inclinações que calculamos há pouco. Dar um passo ao longo de $-\nabla_{\mathbf{w}} \ell$ produz a conhecida atualização da descida de gradiente

<!--en:20cbf4ef-->
Note que a atualização não normaliza o gradiente. O comprimento do passo é $\eta\|\nabla\ell\|$, que encolhe naturalmente à medida que o gradiente diminui perto de um mínimo.

<!--en:5472a183-->
É fácil deixar passar que “unitário” na proposição significa comprimento *euclidiano* unitário, e que isso é uma escolha de modelagem e não uma lei da natureza. Se, em vez disso, restringirmos cada coordenada do passo a ter magnitude no máximo um, o passo de máxima descida passa a ser $-\operatorname{sign}(\nabla \ell)$ aplicado coordenada a coordenada. Em $(0, \log 2)$, esse passo é $(-1, -1)$, com inclinação $-(\tfrac13 + \tfrac23) = -1$. Otimizadores adaptativos como o Adam, que dividem cada coordenada da atualização por uma estimativa móvel de sua escala (:numref:`chap_optimization`), comportam-se muito mais como esse passo de sinal do que como a máxima descida euclidiana. O Exercício :exref:`ex_mdl-gradient-based-optimization-steepest-other-norms` explora a máxima descida sob outras normas.

<!--en:73afaf3f-->
### Gradientes e Conjuntos de Nível

<!--en:7da5b9ec-->
Também podemos ler o gradiente diretamente em um mapa de curvas de nível, sem sequer falar em passos. Um *conjunto de nível* de $\ell$ é a coleção de todos os pontos onde $\ell$ assume um valor fixo $c$. Como mover-se ao longo de um conjunto de nível mantém $\ell$ constante, a derivada direcional ao longo de qualquer direção tangente deve se anular.

<!--en:dde884f0-->
**Proposição (gradientes são normais aos conjuntos de nível).** *Seja $\ell$ diferenciável em $\mathbf{x}$. Então $\nabla \ell(\mathbf{x})$ é ortogonal a toda direção tangente em $\mathbf{x}$ ao conjunto de nível $\{\mathbf{x}' : \ell(\mathbf{x}') = c\}$ que passa por $\mathbf{x}$.*

<!--en:2e27f53d-->
**Demonstração.** Um vetor $\mathbf{v}$ é *tangente* ao conjunto de nível em $\mathbf{x}$ se $\mathbf{v} = \boldsymbol{\gamma}'(0)$ para alguma curva diferenciável $\boldsymbol{\gamma}(t)$ contida no conjunto de nível com $\boldsymbol{\gamma}(0) = \mathbf{x}$. Ao longo de tal curva, $\ell(\boldsymbol{\gamma}(t)) = c$ para todo $t$, de modo que a derivada de $t \mapsto \ell(\boldsymbol{\gamma}(t))$ em $t = 0$ deve ser zero. Em primeira ordem, $\boldsymbol{\gamma}(t) = \mathbf{x} + t\mathbf{v} + o(t)$; logo, a :eqref:`eq_mdl-nabla_use` nos diz que essa derivada é igual a $\mathbf{v}\cdot\nabla \ell(\mathbf{x})$. Portanto, $\mathbf{v}\cdot\nabla \ell(\mathbf{x}) = 0$. $\blacksquare$

<!--en:5183af45-->
Vamos verificar isso em nosso exemplo recorrente. O conjunto de nível de $f$ que passa por $(0, \log 2)$ é a curva $e^x + e^y = 3$. Diferenciando ao longo dela, obtemos $e^x\,dx + e^y\,dy = 0$, de modo que a direção tangente em $(0, \log 2)$ é $(e^y, -e^x) = (2, -1)$. Tomando o produto escalar com o gradiente, confirmamos $(2, -1)\cdot(\tfrac13, \tfrac23) = 0$, a direção de inclinação nula que encontramos anteriormente.

<!--en:af3ecb54-->
Em um mapa de curvas de nível, o gradiente cruza, portanto, cada curva de nível em ângulo reto e aponta para valores maiores. Além disso, se curvas de nível vizinhas diferem por $\Delta c$ e estão separadas por uma distância $d$, a inclinação entre elas é aproximadamente $\Delta c/d$, de modo que o gradiente é mais longo onde as curvas de nível estão mais próximas entre si (:numref:`fig_mdl-cal-gradient-field`).

<!--en:6bb54c29-->
![Curvas de nível de uma perda $\ell$ (cinza) com $\nabla \ell$ em vários pontos. Cada gradiente é normal à sua curva de nível, aponta para valores maiores e é mais longo onde as curvas de nível estão mais próximas entre si.](../img/mdl-cal-gradient-field.svg)

<!--en:52d86457-->
### Planos Tangentes

<!--en:e52694e6-->
Se descartarmos o termo de erro na aproximação linear da :eqref:`eq_mdl-nabla_use` e escrevermos a altura prevista como $z$, obteremos o *plano tangente* ao gráfico de $f$ em $\mathbf{x}_0$,

<!--en:08cb7848-->
Para nosso exemplo recorrente em $(0, \log 2)$, esse plano é $z = \log 3 + \tfrac13 x + \tfrac23 (y - \log 2)$. Reescrever a :eqref:`eq_mdl-tangent_plane` como $\nabla f(\mathbf{x}_0)\cdot(\mathbf{x}-\mathbf{x}_0) - (z - f(\mathbf{x}_0)) = 0$ mostra imediatamente que o vetor $[\nabla f(\mathbf{x}_0), -1]^\top$ é normal ao plano tangente no espaço $(\mathbf{x}, z)$. Descartar sua coordenada de altura deixa $\nabla f(\mathbf{x}_0)$, que é a normal à curva de nível no plano da base (:numref:`fig_mdl-tangent-plane`).

<!--en:ae25551e-->
![Uma superfície $z = f(\mathbf{x})$ (azul) com seu plano tangente em um ponto (laranja). O vetor $[-\nabla f, 1]$, o oposto de $[\nabla f, -1]$, é normal ao plano (seta preta). Descartar a coordenada de altura deixa um múltiplo de $\nabla f$, que no plano da base (seta laranja) é normal à curva de nível que passa pelo ponto (preta).](../img/mdl-cal-tangent-plane.svg)

<!--en:bba23847-->
### Pontos Críticos

<!--en:786f5445-->
As perdas do aprendizado profundo são complicadas demais para serem minimizadas em forma fechada; ainda assim, o modelo linear fornece uma condição necessária que todo mínimo deve obedecer, e a descida de gradiente estaciona exatamente onde essa condição vale. Ao longo desta discussão, suponha que $f$ esteja definida em todo $\mathbb{R}^n$ e seja diferenciável em $\mathbf{x}_0$.

<!--en:063e4186-->
Se $\nabla f(\mathbf{x}_0) \neq \mathbf{0}$, podemos dar um passo no sentido oposto definindo $\boldsymbol{\epsilon} = -\eta\nabla f(\mathbf{x}_0)$ com $\eta > 0$. Pela :eqref:`eq_mdl-nabla_use`, a variação resultante em $f$ é $-\eta\|\nabla f(\mathbf{x}_0)\|^2 + o(\eta)$, que é estritamente negativa para todo $\eta$ suficientemente pequeno. Assim, $\mathbf{x}_0$ não pode ser um mínimo local; repetir o argumento com $+\eta$ mostra que tampouco pode ser um máximo local. Portanto, **em qualquer mínimo ou máximo local, $\nabla f(\mathbf{x}_0) = \mathbf{0}$.** Os pontos onde o gradiente se anula são chamados de *pontos críticos*. Essa condição de primeira ordem é necessária, não suficiente, e o próximo exemplo mostra o que mais precisamos para ter certeza de que encontramos um extremo global.

<!--en:547e3db0-->
Considere $\psi(x, y) = x e^{-x^2-y^2}$, uma superfície com uma colina positiva para $x > 0$ e uma depressão negativa simétrica para $x < 0$. Suas derivadas parciais são

<!--en:7971326b-->
Igualar a segunda derivada parcial a zero força $x = 0$ ou $y = 0$. Como $x = 0$ torna a primeira derivada parcial igual a $e^{-y^2} \neq 0$, devemos ter $y = 0$, e então $1 - 2x^2 = 0$ fornece $x = \pm 1/\sqrt{2}$. Os dois pontos críticos têm valores $\psi(\mp 1/\sqrt{2}, 0) = \mp e^{-1/2}/\sqrt{2} \approx \mp 0.4289$.

<!--en:04843eea-->
Para concluir que $(-1/\sqrt{2}, 0)$ é o mínimo *global*, contudo, também precisamos saber que um mínimo global de fato existe. Fora do disco de raio $R = 2$, o decaimento exponencial força $|\psi| \le R e^{-R^2} < 0.04$, enquanto dentro do disco $\psi(-1/\sqrt{2}, 0) \approx -0.43$. Como $\psi$ é contínua, ela atinge seu mínimo no disco fechado; como esse mínimo está abaixo de $-0.04$, ele não pode estar na fronteira e deve ser um mínimo global de $\psi$ em todo $\mathbb{R}^2$, logo um ponto crítico. Comparar nossos dois candidatos identifica $(-1/\sqrt{2}, 0)$ como o mínimo global, e o mesmo argumento identifica $(+1/\sqrt{2}, 0)$ como o máximo global. Se pularmos a verificação de existência, a lógica desmorona: $x^3$ tem um único ponto crítico, mas nenhum mínimo em parte alguma.

<!--en:1bd324ae-->
Note também o que a informação de primeira ordem não consegue fazer: tanto o mínimo quanto o máximo têm gradiente nulo, de modo que o gradiente sozinho não consegue diferenciá-los. Para isso, recorremos às segundas derivadas (:numref:`subsec_mdl-second-derivative-test`).

<!--en:02e03698-->
## A Hessiana

<!--en:2afa2b9f-->
### Simetria da Hessiana

<!--en:b49b02b8-->
O modelo linear captura apenas o comportamento de primeira ordem. Saber se um ponto crítico é um mínimo, um máximo ou nenhum dos dois depende de como a superfície se curva para longe de seu plano tangente, e a curvatura é medida pelas segundas derivadas. Uma função de $n$ variáveis possui $n^2$ segundas derivadas parciais,

<!--en:0c3bccd8-->
que reunimos na matriz *hessiana*

<!--en:82a7531b-->
O elemento $(i, j)$ mede quão rapidamente a $j$-ésima inclinação varia quando nos movemos ao longo da coordenada $x_i$. A hessiana também é escrita como $\nabla^2 f$ e, quando a função e o ponto são claros pelo contexto, escrevemos simplesmente $\mathbf{H}$.

<!--en:134409d4-->
Para a log-soma-exp, vamos escrever $(x_1, x_2) = (x, y)$ e diferenciar mais uma vez os elementos do softmax $p_i = e^{x_i}/(e^{x_1}+e^{x_2})$. Aplicando a regra do quociente, obtemos $\partial p_i/\partial x_j = p_i\delta_{ij} - p_ip_j$, em que $\delta_{ij}$ vale $1$ quando $i = j$ e $0$ caso contrário. Em forma matricial,

<!--en:75497027-->
Essa matriz $2 \times 2$ possui autovalor $0$ ao longo de $(1, 1)$ e autovalor $\tfrac49$ ao longo de $(1, -1)$. O autovalor nulo coincide com o que já vimos: ao longo da diagonal $(1, 1)$, $f(x+t, y+t) = f(x, y) + t$ é completamente linear e não tem curvatura alguma. Reencontraremos essa hessiana semidefinida positiva e singular no teste da segunda derivada.

<!--en:92ea69bb-->
Os $n^2$ elementos de uma hessiana não são independentes. Sempre que $f$ é duas vezes continuamente diferenciável, a ordem de diferenciação não importa e a hessiana é simétrica, um resultado clássico conhecido como teorema de Clairaut–Schwarz :cite:`Rudin.1976`. Essa simetria é crucial: ela garante autovalores reais e autovetores ortogonais pelo teorema espectral (:numref:`sec_mdl-eigendecompositions`), o que torna possível o teste da segunda derivada.

<!--en:103ee04b-->
**Proposição (simetria da hessiana; Clairaut–Schwarz).** *Suponha que as primeiras derivadas parciais de $f$ e as parciais mistas $\frac{\partial^2 f}{\partial x_i \partial x_j}$ e $\frac{\partial^2 f}{\partial x_j \partial x_i}$ existam perto de $\mathbf{x}$, e suponha que as parciais mistas sejam contínuas em $\mathbf{x}$. Então*

<!--en:ee15da65-->
*Quando isso vale para todos $i, j$, a hessiana é simétrica: $\mathbf{H}_f = \mathbf{H}_f^\top$.*

<!--en:e3e96e43-->
**Demonstração.** A ideia é obter ambas as parciais mistas como limites da *mesma* quantidade, a segunda diferença simétrica

<!--en:c6a7b59c-->
que permanece visivelmente inalterada se trocarmos $i$ e $j$. Nossa tarefa é expressar $\Delta_h$ como uma parcial mista avaliada em um ponto próximo. Defina a função de uma variável $\varphi(t) = f(\mathbf{x}+t\mathbf{e}_i+h\mathbf{e}_j) - f(\mathbf{x}+t\mathbf{e}_i)$, de modo que $h^2\Delta_h = \varphi(h)-\varphi(0)$. Aplicando o teorema do valor médio (:numref:`sec_mdl-mvt`) duas vezes, primeiro a $\varphi$ e depois ao longo de $x_j$ à diferença de primeiras parciais dentro de $\varphi'$, obtemos números $\tau$ e $\sigma$ entre $0$ e $h$ tais que

<!--en:272b6d9c-->
Assim, $\Delta_h = \frac{\partial^2 f}{\partial x_j \partial x_i}(\boldsymbol{\xi}_h)$ em um ponto $\boldsymbol{\xi}_h$ dentro do quadrado de vértices $\mathbf{x}$ e $\mathbf{x} + h\mathbf{e}_i + h\mathbf{e}_j$, a uma distância de no máximo $\sqrt{2}\,|h|$ de $\mathbf{x}$. Trocar os papéis de $i$ e $j$ mantém $\Delta_h$ inalterada e fornece $\Delta_h = \frac{\partial^2 f}{\partial x_i \partial x_j}(\boldsymbol{\xi}'_h)$ em outro ponto do mesmo quadrado. Fazendo $h \to 0$, a continuidade das parciais mistas em $\mathbf{x}$ leva as duas expressões às duas parciais mistas em $\mathbf{x}$. Como elas coincidem para todo $h$, seus limites também devem coincidir. $\blacksquare$

<!--en:11f2dc33-->
A hipótese de continuidade é estritamente necessária: existem funções cujas parciais mistas existem em toda parte, mas deixam de ser contínuas na origem, onde discordam.

<!--en:1dff931d-->
### A Aproximação de Taylor de Segunda Ordem

<!--en:c69bc4fe-->
Assim como o gradiente fornece a melhor aproximação linear para $f$, a hessiana fornece a melhor aproximação *quadrática*. Para ver de onde vêm os coeficientes, ajuda lê-los primeiro em uma função quadrática exata. Tome $f(x_1, x_2) = a + b_1x_1 + b_2x_2 + c_{11}x_1^{2} + c_{12}x_1x_2 + c_{22}x_2^{2}$. Avaliar seu valor, seu gradiente e sua hessiana da :eqref:`eq_mdl-hess_def` na origem fornece

<!--en:07fb403d-->
e reunir essas peças recupera o polinômio exatamente: $f(\mathbf{x}) = f(\mathbf{0}) + \nabla f(\mathbf{0}) \cdot \mathbf{x} + \tfrac12\mathbf{x}^\top \mathbf{H}_f(\mathbf{0})\, \mathbf{x}$. O fator de $\tfrac12$ simplesmente cancela o fator de $2$ produzido quando diferenciamos um quadrado.

<!--en:16751e39-->
Para uma função geral $f$, essa quadrática deixa de ser exata, mas restringir $f$ a um segmento de reta mostra quão precisa ela é. Suponha que $f$ seja duas vezes continuamente diferenciável perto do segmento que liga $\mathbf{x}_0$ a $\mathbf{x}$. Escreva o deslocamento como $\boldsymbol{\delta} = \mathbf{x} - \mathbf{x}_0$ e considere a fatia de uma variável $\varphi(t) = f(\mathbf{x}_0 + t\boldsymbol{\delta})$. Pelo modelo linear da :eqref:`eq_mdl-nabla_use`, sua primeira derivada é $\varphi'(t) = \sum_i \frac{\partial f}{\partial x_i}(\mathbf{x}_0 + t\boldsymbol{\delta})\,\delta_i$. Como cada derivada parcial nessa soma é por sua vez diferenciável, aplicar o mesmo passo mais uma vez fornece a segunda derivada: $\varphi''(t) = \sum_{i,j} \delta_j\frac{\partial^2 f}{\partial x_j\partial x_i}(\mathbf{x}_0 + t\boldsymbol{\delta})\,\delta_i = \boldsymbol{\delta}^\top \mathbf{H}_f(\mathbf{x}_0 + t\boldsymbol{\delta})\,\boldsymbol{\delta}$.

<!--en:ef94d952-->
Agora aplique o teorema de Taylor de uma variável com resto de Lagrange (:numref:`subsec_mdl-taylor-series`) de grau um a $\varphi$ entre $0$ e $1$: existe algum $\tau \in (0, 1)$ tal que $\varphi(1) = \varphi(0) + \varphi'(0) + \tfrac12\varphi''(\tau)$. Traduzindo de volta para $f$, obtemos

<!--en:a0630ce3-->
Essa identidade é exata, ao custo de avaliar a hessiana em um ponto intermediário desconhecido $\boldsymbol{\xi}$ no segmento, em vez de em $\mathbf{x}_0$. Como as segundas derivadas parciais são contínuas, substituir $\mathbf{H}_f(\boldsymbol{\xi})$ por $\mathbf{H}_f(\mathbf{x}_0)$ altera o termo quadrático em no máximo $\tfrac12\|\mathbf{H}_f(\boldsymbol{\xi}) - \mathbf{H}_f(\mathbf{x}_0)\|\,\|\boldsymbol{\delta}\|^2 = o(\|\boldsymbol{\delta}\|^2)$. Isso resulta na *aproximação de Taylor de segunda ordem*:

<!--en:e7499c49-->
Esse modelo quadrático difere de $f$ apenas por um erro que se anula mais rápido do que o quadrado do tamanho do passo, e é a única função quadrática com essa propriedade. Sempre que $f$ possui três derivadas contínuas, o erro é de terceira ordem no passo.

<!--en:90c65b03-->
Ao longo de qualquer direção única $\mathbf{v}$, um passo $t\mathbf{v}$ produz um termo quadrático igual a $\tfrac{t^2}{2}\mathbf{v}^\top\mathbf{H}\mathbf{v}$. O número $\mathbf{v}^\top\mathbf{H}\mathbf{v} = \tfrac{d^2}{dt^2}f(\mathbf{x}_0 + t\mathbf{v})\big|_{t=0}$ é a *segunda derivada direcional*: ele mede a curvatura da fatia de $f$ ao longo de $\mathbf{v}$.

<!--en:7e6611aa-->
Podemos agora explicar a diferença deixada pelo modelo linear em nossa primeira célula de código. Para o passo $\boldsymbol{\epsilon} = (0.01, -0.03)$ a partir de $(0, \log 2)$, a hessiana da :eqref:`eq_mdl-lse-hessian` prevê uma correção de segunda ordem de $\tfrac12\boldsymbol{\epsilon}^\top\mathbf{H}\boldsymbol{\epsilon} = \tfrac19(\epsilon_1 - \epsilon_2)^2 = \tfrac19 (0.04)^2 \approx 1.78 \times 10^{-4}$, o que coincide de perto com a diferença medida de $1.786 \times 10^{-4}$. Vamos verificar tanto os autovalores de $\mathbf{H}$ quanto as diferenças previstas em código.

<!--en:8acdc02d-->
Tanto a matriz quanto seus autovalores, $0$ e $\tfrac49$, coincidem com a :eqref:`eq_mdl-lse-hessian`. As diferenças previstas de $1.7778 \times 10^{-4}$ e $1.7778 \times 10^{-6}$ concordam com os valores medidos $1.786 \times 10^{-4}$ e $1.779 \times 10^{-6}$ em dois ou três algarismos significativos. O pequeno resíduo de cerca de $10^{-6}$ na primeira diferença provém do termo de terceira ordem e, quando o passo diminui por um fator de dez, esse resíduo cai aproximadamente mil vezes, desaparecendo abaixo dos dígitos impressos.

<!--en:bb925f99-->
No exemplo da log-soma-exp, uma direção era completamente plana. Vejamos uma função que se curva em ambas as direções: $\psi(x, y) = xe^{-x^2-y^2}$ no ponto base $\mathbf{x}_0 = (-1, 0)$. Das derivadas parciais que calculamos anteriormente, $\psi(-1, 0) = -e^{-1}$ e $\nabla \psi(-1, 0) = (-e^{-1}, 0)$, e diferenciar mais uma vez fornece $\mathbf{H}_\psi(-1, 0) = 2e^{-1}\mathbf{I}$. Substituindo esses valores na :eqref:`eq_mdl-second_taylor`, obtemos o modelo quadrático $q(x, y) = e^{-1}\bigl(-1 - (x+1) + (x+1)^2 + y^2\bigr)$. Como mostra a :numref:`fig_mdl-taylor-quadratic`, a superfície e sua aproximação quadrática são quase indistinguíveis perto de $(-1, 0)$ antes de se afastarem mais adiante.

<!--en:6b6b4742-->
![A superfície $z = xe^{-x^2-y^2}$ (azul) e sua quadrática de Taylor de segunda ordem no ponto base $(-1, 0)$ (laranja). As duas coincidem em valor, inclinação e curvatura nesse ponto, de modo que são quase indistinguíveis perto do ponto base e se separam mais longe.](../img/mdl-cal-taylor-quadratic.svg)

<!--en:c8a7b475-->
Se o erro desse modelo quadrático for de fato de terceira ordem, dobrar o tamanho do passo deve multiplicar a diferença por cerca de oito. A próxima célula avalia $\psi$ e $q$ em passos de tamanho $d$ em cada coordenada a partir de $(-1, 0)$ para verificar.

<!--en:db07343c-->
Como esperado, a diferença se anula no ponto base, e dobrar o passo de $0.05$ para $0.1$ a multiplica por pouco menos de oito (de $0.000119$ para $0.000921$), em acordo com um resto de terceira ordem. Ajustar essa quadrática local e saltar diretamente para o *seu* mínimo a cada passo é o método de Newton, que a :numref:`subsec_mdl-newton` introduziu em uma variável e que a :numref:`subsec_gd-newton` desenvolve como um otimizador multivariável.

<!--en:9c91f467-->
### O Teste da Segunda Derivada

<!--en:dc9e1acd-->
Em um ponto crítico $\mathbf{x}_0$, o termo linear na :eqref:`eq_mdl-second_taylor` desaparece. Perto de $\mathbf{x}_0$, a função comporta-se, portanto, como seu termo quadrático a menos de um erro de $o(\|\mathbf{x} - \mathbf{x}_0\|^2)$, de modo que saber se $f$ sobe ou desce quando nos afastamos em uma direção $\mathbf{v}$ é governado pelo sinal de $\mathbf{v}^\top\mathbf{H}\mathbf{v}$, desde que essa curvatura seja não nula.

<!--en:c8fc0703-->
Os autovalores de $\mathbf{H}$ organizam esses sinais de forma limpa. Como $\mathbf{H}$ é simétrica, o teorema espectral (:numref:`sec_mdl-eigendecompositions`) garante uma base ortonormal de autovetores $\mathbf{q}_i$ com autovalores reais $\lambda_i$. Expandida nessa base, a forma quadrática torna-se uma simples soma ponderada de quadrados:

<!--en:17c69ad4-->
A partir dessa fórmula, podemos ler a geometria local de imediato. Se todo $\lambda_i > 0$, a curvatura é estritamente positiva em todas as direções e vale pelo menos $\lambda_{\min}\|\mathbf{v}\|^2$. Se os autovalores tiverem sinais mistos, a superfície curva-se para cima ao longo de alguns autovetores e para baixo ao longo de outros.

<!--en:d90e5c7f-->
**Proposição (condições de segunda ordem).** *Seja $f$ duas vezes continuamente diferenciável perto de um ponto crítico $\mathbf{x}_0$, e escreva $\mathbf{H} = \mathbf{H}_f(\mathbf{x}_0)$.*

<!--en:e2a9cbcb-->
1. *Se $\mathbf{x}_0$ é um mínimo local, então $\mathbf{H} \succeq 0$ (todos os autovalores são $\ge 0$).*

<!--en:cb1fc083-->
2. *Se $\mathbf{H} \succ 0$ (todos os autovalores são $> 0$), então $\mathbf{x}_0$ é um mínimo local estrito.*

<!--en:6bd2b7a4-->
3. *Se $\mathbf{H}$ possui autovalores de ambos os sinais, então $\mathbf{x}_0$ não é nem mínimo local nem máximo local, independentemente de quaisquer autovalores nulos: é um ponto de sela.*

<!--en:c7980fe2-->
*As afirmações correspondentes para máximos decorrem da aplicação da proposição a $-f$. Quando $\mathbf{H}$ é singular e semidefinida, nem o caso 2 nem o caso 3 se aplicam, e o teste da segunda derivada é inconclusivo.*

<!--en:e74fe08c-->
**Demonstração.** (1) Suponha, ao contrário, que $\mathbf{v}^\top\mathbf{H}\mathbf{v} < 0$ para alguma direção $\mathbf{v}$. A fatia de uma variável $\varphi(t) = f(\mathbf{x}_0 + t\mathbf{v})$ satisfaz $\varphi'(0) = \nabla f(\mathbf{x}_0)\cdot\mathbf{v} = 0$ e $\varphi''(0) = \mathbf{v}^\top\mathbf{H}\mathbf{v} < 0$. Pelo teste da segunda derivada em uma variável, $\varphi$ tem um máximo local estrito em $t = 0$, de modo que $f$ assume valores estritamente abaixo de $f(\mathbf{x}_0)$ arbitrariamente perto de $\mathbf{x}_0$, contradizendo a hipótese de que $\mathbf{x}_0$ seja um mínimo local.

<!--en:268cc3ef-->
(2) Este é o passo que exige cuidado, pois precisamos controlar o resto uniformemente em todas as direções ao mesmo tempo. Usando a identidade exata de Taylor com $\nabla f(\mathbf{x}_0) = \mathbf{0}$, temos $f(\mathbf{x}_0 + \boldsymbol{\delta}) - f(\mathbf{x}_0) = \tfrac12 \boldsymbol{\delta}^\top\mathbf{H}_f(\boldsymbol{\xi})\boldsymbol{\delta}$ para algum $\boldsymbol{\xi}$ no segmento de $\mathbf{x}_0$ até $\mathbf{x}_0 + \boldsymbol{\delta}$. Decomponha a hessiana como $\mathbf{H}_f(\boldsymbol{\xi}) = \mathbf{H} + \bigl(\mathbf{H}_f(\boldsymbol{\xi}) - \mathbf{H}\bigr)$. Pela :eqref:`eq_mdl-quadform-eig`, o termo dominante satisfaz $\boldsymbol{\delta}^\top\mathbf{H}\boldsymbol{\delta} \ge \lambda_{\min}\|\boldsymbol{\delta}\|^2$. Pela continuidade das segundas derivadas parciais, $\|\mathbf{H}_f(\boldsymbol{\xi}) - \mathbf{H}\| \le \tfrac12\lambda_{\min}$ para todo $\boldsymbol{\delta}$ suficientemente pequeno. Combinar os dois limitantes fornece $f(\mathbf{x}_0 + \boldsymbol{\delta}) - f(\mathbf{x}_0) \ge \tfrac12\bigl(\lambda_{\min} - \tfrac12\lambda_{\min}\bigr)\|\boldsymbol{\delta}\|^2 = \tfrac14\lambda_{\min}\|\boldsymbol{\delta}\|^2 > 0$ para todo $\boldsymbol{\delta} \neq \mathbf{0}$ suficientemente pequeno.

<!--en:982c362b-->
(3) Ao longo de um autovetor com $\lambda > 0$, a fatia $\varphi$ satisfaz $\varphi'(0) = 0$ e $\varphi''(0) = \lambda > 0$, de modo que $f$ assume valores estritamente maiores do que $f(\mathbf{x}_0)$ arbitrariamente perto de $\mathbf{x}_0$. Ao longo de um autovetor com $\lambda < 0$, ela assume valores estritamente menores. $\blacksquare$

<!--en:38887e85-->
Das três afirmações, a segunda é a que vale guardar e a única cuja demonstração exige trabalho real. Note também que o caso inconclusivo não é apenas uma nota de rodapé teórica: ao longo de um autovetor associado ao zero, o modelo quadrático é completamente plano, deixando os termos de ordem superior no comando. Por exemplo, $x^2 + y^4$ e $x^2 - y^4$ compartilham a mesma hessiana $\operatorname{diag}(2, 0)$ na origem; contudo, a primeira tem um mínimo estrito ali, enquanto a segunda tem uma sela (o Exercício :exref:`ex_mdl-multivariable-calculus-flat` leva esse fenômeno ainda mais longe). A :numref:`fig_mdl-cal-second-derivative-test` ilustra os quatro casos nos modelos quadráticos de nossos exemplos recorrentes.

<!--en:c2d40d5c-->
![Curvas de nível do modelo quadrático $\tfrac12\mathbf{v}^\top\mathbf{H}\mathbf{v}$ (cinza), direções de seus autovetores com os respectivos autovalores (tracejado) e setas de descida $-\mathbf{H}\mathbf{v}$ (vermelho). (a) $\mathbf{H}\succ 0$: um mínimo, todas as setas de descida apontam para dentro. (b) $\mathbf{H}\prec 0$: um máximo. (c) Indefinida: uma sela; a descida flui para dentro ao longo de um autovetor e para fora ao longo do outro. (d) Singular e semidefinida: o modelo quadrático é plano ao longo do autovetor associado ao zero, e a segunda ordem é inconclusiva.](../img/mdl-cal-second-derivative-test.svg)

<!--en:70d2d1a3-->
Na :numref:`fig_mdl-cal-second-derivative-test`, o painel (a) mostra a hessiana de $\psi$ em $(-1/\sqrt{2}, 0)$, que é igual a $e^{-1/2}\operatorname{diag}(2\sqrt{2}, \sqrt{2})$, enquanto o painel (b) mostra sua oposta em $(+1/\sqrt{2}, 0)$. O painel (c) mostra a origem de $x^4 + y^4 - 4xy$, cuja hessiana é $\left(\begin{smallmatrix} 0 & -4 \\ -4 & 0 \end{smallmatrix}\right)$. O painel (d) reutiliza a hessiana da log-soma-exp da :eqref:`eq_mdl-lse-hessian` puramente como matriz de exemplo: a própria log-soma-exp não possui ponto crítico, pois seu gradiente, o softmax, nunca se anula.

<!--en:668d5c21-->
O que acontece quando implementamos o teste da segunda derivada numericamente e o executamos em uma direção plana? Uma hessiana construída por diferenças finitas quase nunca produz um autovalor exatamente igual a zero; por isso, precisamos escolher uma tolerância abaixo da qual um autovalor seja tratado como zero. Na próxima célula, a diferença mista centrada `fxy` é a segunda diferença da :eqref:`eq_mdl-second-difference` com passo $2h$ ancorada em $(x-h, y-h)$.

<!--en:b10167e7-->
Em $(-1/\sqrt{2}, 0)$, os autovalores resultam em $0.858$ e $1.716$ (coincidindo com $\sqrt{2}e^{-1/2}$ e $2\sqrt{2}e^{-1/2}$), confirmando o mínimo global que encontramos anteriormente. Em $(+1/\sqrt{2}, 0)$, ambos invertem de sinal, confirmando um máximo. Na origem de $x^4 + y^4 - 4xy$, os autovalores são $\pm 4$, produzindo uma sela cujas direções de subida e descida, $(1, -1)$ e $(1, 1)$, estão rotacionadas em relação aos eixos coordenados. O quarto ponto é o mais instrutivo. Na origem de $x^2 + y^4$, as diferenças finitas retornam $2h^2 = 2 \times 10^{-8}$ ao longo da direção plana; como esse valor fica abaixo de nossa tolerância, o programa informa corretamente “inconclusivo”, muito embora a origem seja um mínimo estrito. A informação de segunda ordem simplesmente não consegue enxergar o crescimento quártico, e apenas a tolerância impede que o teste numérico afirme o contrário.

<!--en:f99c801e-->
### Selas em Alta Dimensão

<!--en:fd6c0cb3-->
Em $n$ dimensões, um mínimo local exige que todos os $n$ autovalores da hessiana sejam não negativos, e um mínimo não degenerado exige que todos os $n$ sejam estritamente positivos. Se os sinais dos autovalores em um ponto crítico aleatório se comportassem como lançamentos independentes de moeda, todos os $n$ cairiam positivos com probabilidade $2^{-n}$, já incrivelmente pequena quando $n$ é grande.

<!--en:f6774257-->
Surpreendentemente, essa heurística de lançamentos de moeda na verdade *superestima* a chance de encontrar um mínimo. Considere matrizes simétricas aleatórias do conjunto ortogonal gaussiano, cujos elementos diagonais têm o dobro da variância dos elementos fora da diagonal. Mesmo para $n = 2$, a probabilidade exata de ambos os autovalores serem positivos é $(1 - 1/\sqrt{2})/2 \approx 0.146$, em vez de $0.25$ (Exercício :exref:`ex_mdl-multivariable-calculus-random-hessians`). Para $n$ grande, a probabilidade decai muito mais rápido do que exponencialmente, como $\exp\bigl(-\tfrac{\ln 3}{4}n^2\bigr)$ :cite:`Dean.Majumdar.2006`, porque os autovalores de uma matriz simétrica aleatória se repelem mutuamente e quase nunca se aglomeram de um mesmo lado do zero.

<!--en:f3f27090-->
Em paisagens aleatórias de alta dimensão, portanto, os pontos críticos em valores típicos (altos) da função são esmagadoramente selas. Somente em valores baixos da função a hessiana se desloca para autovalores positivos, de modo que os mínimos passam a dominar :cite:`Bray.Dean.2007`. Redes neurais exibem o mesmo comportamento: quando o método de Newton localiza pontos críticos nas superfícies de perda de redes pequenas, os pontos críticos de perda elevada são selas :cite:`Dauphin.Pascanu.Gulcehre.ea.2014`. Na prática, quando um otimizador estagna em perda elevada, um mínimo local ruim é a explicação menos provável. O otimizador pode estar demorando perto de uma sela ou, com frequência ainda maior, atravessando uma região mal condicionada na qual o gradiente nem sequer é pequeno.

<!--en:74573f56-->
## Otimização com Restrições e Multiplicadores de Lagrange

<!--en:92f59f8e-->
Até aqui, nossas variáveis eram livres para se mover em qualquer direção. Muitos problemas de aprendizado de máquina, em vez disso, restringem os parâmetros a uma superfície: pesos normalizados para comprimento unitário, probabilidades restritas a somar um ou o ponto de uma curva mais próximo da origem. Em todos esses casos, queremos minimizar $f(\mathbf{x})$ sujeito a uma restrição $g(\mathbf{x}) = c$. A condição irrestrita $\nabla f = \mathbf{0}$ deixa de valer, pois no melhor ponto viável $\nabla f$ não precisa se anular; basta que não produza decréscimo de primeira ordem ao longo de movimentos que permaneçam sobre a superfície de restrição. Notavelmente, o que substitui $\nabla f = \mathbf{0}$ decorre diretamente da geometria dos conjuntos de nível, sem nenhuma segunda derivada.

<!--en:20b5305b-->
Suponha que $f$ e $g$ sejam diferenciáveis. Em um ponto viável, os movimentos infinitesimais admissíveis são as direções $\mathbf{v}$ tangentes à superfície de restrição $\{g = c\}$. Em um minimizador local restrito $\mathbf{x}^\star$, nenhum movimento admissível pode diminuir $f$ em primeira ordem, de modo que $\mathbf{v}\cdot\nabla f(\mathbf{x}^\star) \ge 0$ para toda direção tangente $\mathbf{v}$. Como $-\mathbf{v}$ também é tangente, devemos ter igualdade: $\nabla f(\mathbf{x}^\star)$ é ortogonal a toda direção tangente. Pela nossa proposição sobre conjuntos de nível, $\nabla g(\mathbf{x}^\star)$ também é ortogonal a toda direção tangente, o que força os dois gradientes a se alinharem.

<!--en:af1fec9d-->
**Proposição (condição de Lagrange).** *Seja $\mathbf{x}^\star$ um minimizador local de $f$ sobre $\{\mathbf{x} : g(\mathbf{x}) = c\}$. Suponha que $f$ seja diferenciável em $\mathbf{x}^\star$, que $g$ seja continuamente diferenciável perto de $\mathbf{x}^\star$ e que $\nabla g(\mathbf{x}^\star) \neq \mathbf{0}$. Então existe um escalar $\mu$, chamado de multiplicador de Lagrange, tal que*

<!--en:f5ce028e-->
**Demonstração.** A demonstração apoia-se em um fato geométrico sobre o conjunto de restrição. Sob as duas últimas hipóteses, $\{g = c\}$ é uma superfície suave perto de $\mathbf{x}^\star$, e todo vetor $\mathbf{v}$ que satisfaz $\nabla g(\mathbf{x}^\star)\cdot\mathbf{v} = 0$ é a velocidade $\boldsymbol{\gamma}'(0)$ de uma curva diferenciável $\boldsymbol{\gamma}$ contida em $\{g = c\}$ com $\boldsymbol{\gamma}(0) = \mathbf{x}^\star$ :cite:`Rudin.1976`. Ao longo de tal curva, a função de uma variável $t \mapsto f(\boldsymbol{\gamma}(t))$ tem um mínimo local em $t = 0$, de modo que sua derivada nesse ponto deve se anular. Exatamente como na demonstração sobre conjuntos de nível, essa derivada é igual a $\mathbf{v}\cdot\nabla f(\mathbf{x}^\star)$. Consequentemente, $\nabla f(\mathbf{x}^\star)$ é ortogonal a todo o hiperplano de vetores $\mathbf{v}$ ortogonais a $\nabla g(\mathbf{x}^\star)$. Os únicos vetores ortogonais a esse hiperplano são múltiplos escalares de $\nabla g(\mathbf{x}^\star)$, logo $\nabla f(\mathbf{x}^\star) = \mu\nabla g(\mathbf{x}^\star)$. $\blacksquare$

<!--en:2568b0a5-->
Geometricamente, em um ótimo restrito os gradientes de $f$ e $g$ são paralelos, o que significa que o conjunto de nível de $f$ que passa por $\mathbf{x}^\star$ é tangente à superfície de restrição. Algebricamente, combinar as $n$ equações da :eqref:`eq_mdl-lagrange-condition` com a restrição $g(\mathbf{x}) = c$ fornece $n + 1$ equações nas $n + 1$ incógnitas $\mathbf{x}$ e $\mu$.

<!--en:6f721060-->
Como exemplo concreto, vamos encontrar os pontos da hipérbole $xy = 1$ mais próximos da origem: queremos minimizar $f(x, y) = x^2 + y^2$ sujeito a $g(x, y) = xy = 1$. Os gradientes são $\nabla f = (2x, 2y)$ e $\nabla g = (y, x)$, e $\nabla g \neq \mathbf{0}$ em toda a hipérbole. A condição de Lagrange fornece $2x = \mu y$ e $2y = \mu x$. Substituir a segunda equação na primeira resulta em $4x = \mu^2 x$, ou $x(4 - \mu^2) = 0$. Como $x = 0$ é impossível sobre $xy = 1$, devemos ter $\mu = \pm 2$. Escolher $\mu = -2$ força $y = -x$ e, portanto, $xy = -x^2 = 1$, que não possui solução real. Resta $\mu = 2$ e $x = y$, fornecendo os dois candidatos $(1, 1)$ e $(-1, -1)$, ambos com $f = 2$. Como $f = x^2 + 1/x^2$ cresce ilimitadamente quando $x \to 0$ ou $|x| \to \infty$ em cada ramo, um mínimo global deve existir, de modo que esses dois pontos são de fato os mais próximos. Em $(1, 1)$, o círculo $x^2 + y^2 = 2$ toca a hipérbole tangencialmente e $\nabla f = (2, 2) = 2\,\nabla g$ (:numref:`fig_mdl-lagrange-tangency`).

<!--en:4fce73a6-->
![O ponto de $xy = 1$ mais próximo da origem. Em $(1, 1)$, o círculo $x^2+y^2=2$ é tangente à hipérbole e $\nabla f = (2,2) = 2\nabla g$, logo $\mu = 2$; a solução simétrica $(-1,-1)$ está fora do quadro. Em um ponto viável que não é ótimo, os dois gradientes apontam em direções diferentes e $\nabla f$ mantém uma componente ao longo da restrição.](../img/mdl-cal-lagrange-tangency.svg)

<!--en:a8a6a271-->
A hipérbole torna a geometria fácil de desenhar, mas a mesma ferramenta nos leva diretamente de volta ao nosso exemplo recorrente. Considere maximizar $\mathbf{z}\cdot\mathbf{p} - \sum_i p_i\log p_i$ sobre vetores de probabilidade $\mathbf{p}$ sujeitos a $\sum_i p_i = 1$. Escrever a condição de Lagrange fornece $z_i - \log p_i - 1 = \mu$ para cada coordenada $i$, o que implica $p_i \propto e^{z_i}$. A distribuição ótima é, portanto, o softmax, e o valor máximo atingido é a log-soma-exp (:numref:`sec_mdl-lagrangian-duality`).

<!--en:d64b21bc-->
A hipótese de regularidade $\nabla g(\mathbf{x}^\star) \neq \mathbf{0}$ não pode ser descartada: sem ela, um multiplicador de Lagrange pode nem sequer existir (o Exercício :exref:`ex_mdl-multivariable-calculus-rayleigh` apresenta um contraexemplo claro). Mais adiante, a :numref:`sec_mdl-constrained-optimization-duality` estende essa condição a restrições de desigualdade por meio das condições KKT, e a :numref:`sec_mdl-lagrangian-duality` desenvolve o problema dual.

<!--en:f272a6fc-->
Todos os resultados desta seção tomaram o gradiente como já conhecido. Para uma fórmula de duas variáveis no quadro-negro, calculá-lo à mão não exige esforço. Para uma rede neural com um milhão de pesos, obter o gradiente de forma eficiente é a parte difícil.

<!--en:30ac03ff-->
## Resumo

<!--en:c5a25a9a-->
Uma função diferenciável varia, em primeira ordem, pelo produto escalar do passo com seu gradiente; ter apenas derivadas parciais não garante isso. Geometricamente, o oposto do gradiente aponta na direção de máxima descida, e o gradiente é normal a todo conjunto de nível. Uma ordem acima, a hessiana simétrica define a aproximação quadrática local: em um ponto crítico, os sinais de seus autovalores distinguem mínimos, máximos e selas, enquanto uma hessiana semidefinida singular deixa o teste inconclusivo. Quando as variáveis ficam restritas a uma superfície de restrição $g(\mathbf{x}) = c$, a geometria dos conjuntos de nível substitui $\nabla f = \mathbf{0}$ pela condição de Lagrange $\nabla f = \mu\nabla g$.

<!--en:2294243a-->
## Exercícios

<!--en:9541909e-->
1. **Derivadas direcionais sem gradiente.** Seja $f(x, y) = x^2 y / (x^2 + y^2)$ para $(x, y) \neq (0, 0)$ e $f(0, 0) = 0$.
    1. Mostre que $f$ é contínua na origem.
    1. Calcule as duas derivadas parciais de $f$ na origem e a derivada direcional nesse ponto ao longo de todo vetor unitário $\mathbf{u} = [\cos\theta, \sin\theta]^\top$.
    1. Mostre que nenhum vetor $\mathbf{g}$ fornece essas derivadas direcionais como $\mathbf{u}\cdot\mathbf{g}$, de modo que $f$ não é diferenciável na origem. Qual hipótese da condição suficiente para diferenciabilidade na :numref:`subsec_mdl-gradient` falha? O que esta função mostra que o contraexemplo $2xy/(x^2+y^2)$ apresentado lá não mostra?
   :exlabel:`ex_mdl-multivariable-calculus-no-gradient`

<!--en:472b9572-->
1. **Gradientes de uma bacia alongada.** Seja $f(x, y) = x^2 + \kappa y^2$ com $\kappa \ge 1$. Seu minimizador é a origem, e $\kappa$ mede o quanto $f$ se curva mais fortemente ao longo de $y$ do que ao longo de $x$.
    1. Encontre uma direção tangente à curva de nível de $f$ que passa por $(1, 1)$, verifique que ela é ortogonal a $\nabla f(1, 1)$ e calcule o ângulo entre $-\nabla f(1, 1)$ e a direção $-[1, 1]^\top$ de $(1, 1)$ até o minimizador. Em quais pontos $(x, y) \neq (0, 0)$ o oposto do gradiente aponta para o minimizador?
    1. Encontre o menor valor do cosseno desse ângulo sobre todos os pontos $(x, y) \neq (0, 0)$ e os pontos onde ele é atingido. (Dica: defina $\rho = y/x$ e minimize sobre $\rho$.) Avalie-o para $\kappa = 10$. O que o resultado implica para um passo da descida de gradiente em uma perda desse tipo à medida que $\kappa$ cresce?

<!--en:01af43f9-->
1. **Direções planas.**
    1. Dê três funções de $(x, y)$ que tenham um ponto crítico na origem com hessiana $\operatorname{diag}(2, 0)$ nesse ponto: uma com mínimo local estrito, uma com mínimo local não estrito e uma sem mínimo local.
    1. A função $f(x, y) = (x - y^2)(x - 2y^2)$ também tem hessiana $\operatorname{diag}(2, 0)$ na origem. Mostre que sua restrição a toda reta que passa pela origem tem um mínimo local estrito ali. Esboce a região do plano em que $f < 0$ e mostre que, ainda assim, a origem não é um mínimo local de $f$. O que isso implica para testar um ponto crítico sondando a perda ao longo de algumas direções?
    1. A *sela de macaco* $f(x, y) = x^3 - 3xy^2$ tem um ponto crítico na origem. Calcule sua hessiana nesse ponto, escreva $f$ em coordenadas polares e encontre as direções ao longo das quais $f$ decresce. Como $\|\nabla f\|$ escala com a distância até a origem, em comparação com a sela $x^2 - y^2$? O que isso implica para a descida de gradiente iniciada perto de cada uma das duas selas?
   :exlabel:`ex_mdl-multivariable-calculus-flat`

<!--en:31a5798a-->
1. [code] **Hessianas aleatórias.** ● Um mínimo local exige que todos os $n$ autovalores da hessiana sejam não negativos, e um mínimo não degenerado exige que todos sejam positivos; a heurística de lançamentos de moeda da seção estima este último caso em $2^{-n}$. Teste essa heurística em matrizes simétricas aleatórias $\mathbf{A} = (\mathbf{G} + \mathbf{G}^\top)/\sqrt{2}$, em que a matriz $n \times n$ dada por $\mathbf{G}$ possui elementos normais padrão independentes.
    1. Para $n = 2$, mostre que $s = (a_{11} + a_{22})/2$, $d = (a_{11} - a_{22})/2$ e $a_{12}$ são variáveis normais padrão independentes, e que $\mathbf{A} \succ 0$ exatamente quando $s > \sqrt{d^2 + a_{12}^2}$. Use a simetria rotacional da distribuição normal padrão em três dimensões para calcular $P(\mathbf{A} \succ 0)$ exatamente e compare o resultado com $2^{-2}$.
    1. Estime $P(\mathbf{A} \succ 0)$ por Monte Carlo para $n = 1, \ldots, 6$, com $10^6$ sorteios para $n \le 5$ e $10^7$ sorteios, gerados em lotes, para $n = 6$. Trace $\log P$ em função de $n$ juntamente com $\log 2^{-n}$ e ajuste uma quadrática em $n$ às suas estimativas. :citet:`Dean.Majumdar.2006` demonstram que $\log P \approx -\tfrac{\ln 3}{4} n^2$ para $n$ grande. Compare esse coeficiente com o coeficiente quadrático do seu ajuste. A heurística superestima ou subestima a probabilidade de um mínimo, e qual propriedade dos autovalores ela ignora?
    1. Para $n$ grande, o menor autovalor de $\mathbf{A}$ fica próximo de $-2\sqrt{n}$. Para $n = 5, 10, 20$, encontre o deslocamento $\beta$ para o qual metade das matrizes $\mathbf{A} + \beta\mathbf{I}$ são definidas positivas e compare-o com $2\sqrt{n}$. Nas paisagens aleatórias de :citet:`Bray.Dean.2007`, a hessiana em um ponto crítico comporta-se como uma matriz deslocada desse tipo, com um deslocamento que cresce à medida que o valor da função aleatória no ponto crítico diminui. O que seu resultado sugere sobre pontos críticos de baixa perda?
   :exlabel:`ex_mdl-multivariable-calculus-random-hessians`

<!--en:c1f37814-->
1. [extended] **Selas de uma rede linear.** ●● Seja $\mathbf{A}$ uma matriz simétrica $n \times n$ com autovalores $\lambda_1 > \lambda_2 > \cdots > \lambda_n > 0$ e autovetores ortonormais $\mathbf{q}_1, \ldots, \mathbf{q}_n$. Uma rede linear com uma unidade oculta, pesos de entrada $\mathbf{v}$ e pesos de saída $\mathbf{u}$ leva $\mathbf{x}$ a $\mathbf{u}\mathbf{v}^\top\mathbf{x}$. Treinada em entradas branqueadas ($\mathbb{E}[\mathbf{x}\mathbf{x}^\top] = \mathbf{I}$) com alvos $\mathbf{A}\mathbf{x}$, metade do seu erro quadrático esperado é

   $$\ell(\mathbf{u}, \mathbf{v}) = \tfrac12 \|\mathbf{A} - \mathbf{u}\mathbf{v}^\top\|_F^2.$$

   :citet:`Baldi.Hornik.1989` mostraram que os mínimos locais de tais redes lineares são globais. Este problema deduz o conjunto completo de pontos críticos e o compara com a relação entre perda e índice que :citet:`Dauphin.Pascanu.Gulcehre.ea.2014` mediram para redes não lineares; o *índice* de um ponto crítico é a fração de autovalores negativos de sua hessiana.
    1. Calcule $\nabla_{\mathbf{u}} \ell$ e $\nabla_{\mathbf{v}} \ell$. Mostre que os pontos críticos são a origem e os pontos $\mathbf{u} = \alpha\mathbf{q}_i$, $\mathbf{v} = (\lambda_i / \alpha)\mathbf{q}_i$ com $\alpha \neq 0$, e calcule $\ell$ em cada um deles.
    1. Calcule os autovalores da hessiana $2n \times 2n$ no ponto balanceado $\mathbf{u} = \mathbf{v} = \sqrt{\lambda_i}\,\mathbf{q}_i$ e na origem. (Na base de autovetores, a hessiana se decompõe em blocos $2 \times 2$, um para cada par de coordenadas ao longo de $\mathbf{q}_j$ em $\mathbf{u}$ e em $\mathbf{v}$.) Quantos autovalores são negativos em cada ponto crítico? Explique o autovalor nulo por uma simetria de $\ell$ e conclua que todo mínimo local é global.
    1. Tome $n = 4$, $(\lambda_1, \ldots, \lambda_4) = (4, 3, 2, 1)$ e uma base ortonormal aleatória de autovetores. Execute o método de Newton a partir de muitos pontos iniciais aleatórios em diferentes escalas e registre a perda e o índice de todo ponto crítico alcançado. A hessiana é singular em todo ponto crítico diferente da origem; portanto, calcule cada passo de Newton por mínimos quadrados. Trace a perda em função do índice, como na Figura 1 de :citet:`Dauphin.Pascanu.Gulcehre.ea.2014`. Com que frequência o método de Newton termina em cada tipo de ponto crítico, e onde termina a descida de gradiente a partir de inicializações aleatórias pequenas?
    1. Substitua $\mathbf{u}\mathbf{v}^\top$ por $\mathbf{U}\mathbf{V}^\top$ com duas unidades ocultas, de modo que $\mathbf{U}$ e $\mathbf{V}$ sejam matrizes $4 \times 2$. Preveja os valores de perda dos pontos críticos a partir da análise de posto um e confirme-os com o método de Newton. Quantos autovalores nulos a hessiana possui nos pontos críticos e qual simetria os explica? O índice é uma função monótona da perda?

<!--en:477fa8f6-->
1. **Multiplicadores de Lagrange e o quociente de Rayleigh.** Seja $\mathbf{A}$ uma matriz simétrica $n \times n$. Maximize $f(\mathbf{x}) =
   \mathbf{x}^\top\mathbf{A}\mathbf{x}$ sujeito a $g(\mathbf{x}) =
   \|\mathbf{x}\|^2 = 1$.
    1. Escreva a condição de Lagrange e mostre que ela assume a forma $\mathbf{A}\mathbf{x} = \mu\mathbf{x}$: todo ponto crítico restrito é um autovetor unitário, e seu multiplicador é o autovalor.
    1. Mostre que $f(\mathbf{x}) = \mu$ em todo ponto crítico restrito. Por que existe um máximo restrito? Conclua que o máximo é $\lambda_{\max}(\mathbf{A})$ e o mínimo é $\lambda_{\min}(\mathbf{A})$.
    1. Para $\mathbf{A} = \left(\begin{smallmatrix} 2 & 1 \\ 1 & 2 \end{smallmatrix}\right)$, encontre os maximizadores e minimizadores e seus valores, e verifique em um maximizador que o conjunto de nível de $f$ que passa por ele é tangente ao círculo unitário.
    1. Qual hipótese da proposição de Lagrange a função $g(\mathbf{x}) = \|\mathbf{x}\|^2$ satisfaz em todo ponto da esfera unitária? Agora minimize a função linear $\mathbf{c}^\top\mathbf{x}$, com $\mathbf{c} \neq \mathbf{0}$, sujeita a $\|\mathbf{x}\|^2 = 0$. Qual é o minimizador e por que nenhum multiplicador $\mu$ satisfaz $\nabla f = \mu\nabla g$ nesse ponto?
   :exlabel:`ex_mdl-multivariable-calculus-rayleigh`

<!--en:a8c7d176-->
[Discussões](https://d2l.discourse.group/t/413)

<!--en:1ac47d7c-->
[Discussões](https://d2l.discourse.group/t/1090)

<!--en:f7019250-->
[Discussões](https://d2l.discourse.group/t/1091)

<!--en:f7019250-2-->
[Discussões](https://d2l.discourse.group/t/1091)

<!--en:f2a77a06-->
Cálculo Multivariável<br>**derivadas parciais · o gradiente · derivadas direcionais · conjuntos de nível · a hessiana · pontos críticos · multiplicadores de Lagrange**

<!--en:deb05fe5-->
::: {.slide title="Movimentos Conjuntos de Parâmetros em Milhões de Pesos"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:f565375c-->
- **De fatias a passos conjuntos:** a descida de gradiente atualiza todos os $N = 10^6$ pesos simultaneamente por $\boldsymbol{\epsilon} \in \mathbb{R}^N$.

<!--en:6b5f5e37-->
- **Um vetor para inclinações de primeira ordem:** o **gradiente** coluna $\nabla_{\mathbf{w}}\ell$ prevê qualquer pequeno movimento conjunto via $\boldsymbol{\epsilon}\cdot\nabla_{\mathbf{w}}\ell$ e aponta ao longo da máxima subida.

<!--en:720887e0-->
- **Uma matriz para a curvatura da superfície:** a **hessiana** simétrica $\mathbf{H}_\ell$ captura o encurvamento direcional e classifica mínimos vs. pontos de sela.

<!--en:242317d8-->
::: {.slide title="Derivadas Parciais e o Exemplo de Referência Log-Soma-Exp"}

<!--en:965259cb-->
[Fatias Coordenadas]{.kicker}

<!--en:57a9f6f1-->
- **Derivada na fatia coordenada:** congelar todas as coordenadas exceto $w_i$ define a derivada parcial $\partial\ell/\partial w_i$.

<!--en:cf40847b-->
- **Log-soma-exp $f(x, y) = \log(e^x + e^y)$:** $\frac{\partial f}{\partial x} = \frac{e^x}{e^x+e^y}$ e $\frac{\partial f}{\partial y} = \frac{e^y}{e^x+e^y}$ formam o vetor de probabilidades $\mathbf{p} = \operatorname{softmax}(x, y)$.

<!--en:34153e63-->
- **Em $(0, \log 2)$:** $f = \log 3$ e $\nabla f = (\tfrac{1}{3}, \tfrac{2}{3})^\top$.

<!--en:619a6ab1-->
::: {.slide title="Diferenciabilidade Multivariável e o Gradiente"}

<!--en:2e3fe40a-->
[Modelo Linear de Primeira Ordem]{.kicker}

<!--en:e28c9c4b-->
- **Diferenciabilidade multivariável:** $\ell(\mathbf{w} + \boldsymbol{\epsilon}) = \ell(\mathbf{w}) + \boldsymbol{\epsilon}\cdot\nabla_{\mathbf{w}}\ell(\mathbf{w}) + o(\|\boldsymbol{\epsilon}\|)$.

<!--en:980d5a1e-->
- **Por que as parciais fixam a transformação linear:** sondar ao longo de $\boldsymbol{\epsilon} = h\mathbf{e}_i$ força $\Lambda(\mathbf{e}_i) = \partial\ell/\partial w_i$, de modo que $\Lambda(\boldsymbol{\epsilon}) = \sum_i \epsilon_i \frac{\partial\ell}{\partial w_i}$.

<!--en:0f527002-->
- **Previsão conjunta em $(0, \log 2)$:** o passo $\boldsymbol{\epsilon} = (0.01, -0.03)$ prevê $\Delta f \approx \tfrac{1}{3}(0.01) + \tfrac{2}{3}(-0.03) = -0.01667$.

<!--en:2ed3f7f0-->
::: {.slide title="Por Que Apenas as Derivadas Parciais Não Bastam"}

<!--en:2287b2d2-->
[Armadilha de Diferenciabilidade]{.kicker}

<!--en:31485fc9-->
- **Crista patológica $f(x, y) = \frac{2xy}{x^2+y^2}$ ($f(0,0)=0$):** anula-se identicamente ao longo de ambos os eixos ($\partial_x f(0,0) = \partial_y f(0,0) = 0$), mas vale $1$ ao longo da diagonal $y = x \neq 0$.

<!--en:9897e685-->
- **A condição suficiente $C^1$:** se todas as derivadas parciais existem em uma vizinhança de $\mathbf{w}$ e são **contínuas** em $\mathbf{w}$, garante-se que $\ell$ é diferenciável em $\mathbf{w}$.

<!--en:041912a5-->
::: {.slide title="Verificação Empírica: O Erro Linear Diminui como O(‖ε‖²)"}

<!--en:1b718c47-->
[Verificação Numérica]{.kicker}

<!--en:68524fd6-->
A diferenciabilidade promete apenas que o erro da aproximação linear é $o(\|\boldsymbol{\epsilon}\|)$, mas para funções suaves como a log-soma-exp, reduzir o passo $\boldsymbol{\epsilon} = (0.01, -0.03)$ dez vezes reduz a diferença cem vezes:

<!--en:6487f384-->
Em $\|\boldsymbol{\epsilon}\| = 3.2 \times 10^{-2}$, o modelo linear erra por $1.786 \times 10^{-4}$; reduzir $\|\boldsymbol{\epsilon}\|$ em $10\times$ e $100\times$ derruba a diferença para $1.779 \times 10^{-6}$ e $1.778 \times 10^{-8}$, demonstrando decaimento quadrático $O(\|\boldsymbol{\epsilon}\|^2)$ do erro.

<!--en:c81fbf5f-->
::: {.slide title="Derivadas Direcionais: Inclinações ao Longo de Qualquer Raio"}

<!--en:4d2b930e-->
[Projeções do Gradiente]{.kicker}

<!--en:3328504c-->
- **Fórmula da derivada direcional:** para qualquer vetor unitário $\mathbf{u}$ ($\|\mathbf{u}\|_2 = 1$), $D_{\mathbf{u}}\ell(\mathbf{w}) = \lim_{h \to 0}\frac{\ell(\mathbf{w}+h\mathbf{u})-\ell(\mathbf{w})}{h} = \mathbf{u}\cdot\nabla_{\mathbf{w}}\ell(\mathbf{w})$.

<!--en:47c9c10f-->
- **Três raios em $(0, \log 2)$ com $\nabla f = (\tfrac{1}{3}, \tfrac{2}{3})^\top$:**
  - raio de deslocamento $(1, 1)/\sqrt{2}$ fornece $+1/\sqrt{2} \approx +0.707$.
  - máxima descida $-(1, 2)/\sqrt{5}$ fornece $-\sqrt{5}/3 \approx -0.745$.
  - tangente à curva de nível $(2, -1)/\sqrt{5}$ fornece $0$.

<!--en:2b09798f-->
::: {.slide title="Máxima Descida via Cauchy–Schwarz"}

<!--en:106df48d-->
[Otimização de Primeira Ordem]{.kicker}

<!--en:f33723a9-->
- **Limitante de Cauchy–Schwarz sobre inclinações direcionais:** para qualquer vetor unitário $\mathbf{v}$ ($\|\mathbf{v}\|_2 = 1$),
  $$-\|\nabla \ell\|_2 \le \mathbf{v} \cdot \nabla \ell \le \|\nabla \ell\|_2$$

<!--en:c5c10359-->
- **Direções únicas de máxima subida e descida:** o limitante superior é atingido unicamente por $\mathbf{v} = +\nabla \ell / \|\nabla \ell\|_2$ (máxima subida) e o limitante inferior por $\mathbf{v} = -\nabla \ell / \|\nabla \ell\|_2$ (máxima descida).

<!--en:650d5635-->
- **Dependência da norma (SGD vs. Adam):** “máxima” depende da norma que restringe o passo: sob a restrição de caixa $\ell_\infty$ dada por $\|\mathbf{v}\|_\infty \le 1$, o passo de máxima descida é $-\operatorname{sign}(\nabla \ell)$ coordenada a coordenada, o que se assemelha estreitamente às atualizações normalizadas do Adam.

<!--en:180fe76d-->
::: {.slide title="Gradientes São Ortogonais aos Conjuntos de Nível"}

<!--en:33e43f76-->
[Geometria das Curvas de Nível]{.kicker}

<!--en:a4a0c32b-->
- **Demonstração via curvas no conjunto de nível:** para qualquer curva $\boldsymbol{\gamma}(t)$ contida em $\{\ell(\mathbf{x}) = c\}$ com $\boldsymbol{\gamma}(0) = \mathbf{x}$ e velocidade $\mathbf{v} = \boldsymbol{\gamma}'(0)$, diferenciar $\ell(\boldsymbol{\gamma}(t)) = c$ fornece $0 = \mathbf{v}\cdot\nabla\ell(\mathbf{x})$.

<!--en:5a4c17df-->
- **Verificação na log-soma-exp em $(0, \log 2)$:** a curva de nível $e^x + e^y = 3$ tem tangente $\mathbf{v} = (e^y, -e^x) = (2, -1)$, ortogonal a $\nabla f = (\tfrac{1}{3}, \tfrac{2}{3})^\top$.

<!--en:ad11918a-->
::: {.slide title="Planos Tangentes a Superfícies de Perda"}

<!--en:d3267e4f-->
[Linearização de Superfícies]{.kicker}

<!--en:5c66016f-->
- **Gráfico da aproximação linear:** descartar o resto $o(\|\mathbf{x} - \mathbf{x}_0\|)$ da expansão de primeira ordem define o **plano tangente** à superfície $z = f(\mathbf{x})$ em $\mathbf{x}_0$:
  $$z = f(\mathbf{x}_0) + \nabla f(\mathbf{x}_0) \cdot (\mathbf{x} - \mathbf{x}_0)$$

<!--en:7fcb4898-->
- **Normal à superfície 3D vs. normal à curva de nível 2D:** reescrever o plano como $\nabla f(\mathbf{x}_0) \cdot (\mathbf{x} - \mathbf{x}_0) - (z - f(\mathbf{x}_0)) = 0$ mostra que $[\nabla f(\mathbf{x}_0), -1]^\top$ (ou $[-\nabla f(\mathbf{x}_0), 1]^\top$) é normal ao plano tangente no espaço $(\mathbf{x}, z)$.

<!--en:fa432f02-->
- **Fatia horizontal:** projetar essa normal 3D sobre o plano da base descarta a componente $z$ e deixa $\nabla f(\mathbf{x}_0)$ normal à curva de nível.

<!--en:b49993f4-->
::: {.slide title="Pontos Críticos e Verificações de Existência Global"}

<!--en:1bcd4dc3-->
[Otimalidade de Primeira Ordem]{.kicker}

<!--en:753637cc-->
- **Pontos críticos ($\nabla f(\mathbf{x}_0) = \mathbf{0}$):** para $\psi(x, y) = x e^{-x^2 - y^2}$, impor $\nabla\psi = \mathbf{0}$ força $y = 0$ e $x = \pm 1/\sqrt{2}$ ($\psi \approx \mp 0.4289$).

<!--en:20d50000-->
- **Por que verificações globais são obrigatórias:** $\nabla f = \mathbf{0}$ por si só não prova que existe um mínimo ($x^3$ em $0$).

<!--en:b841664c-->
- **Limitante em disco compacto:** fora de $R = 2$, $|\psi| \le 2e^{-4} < 0.04$, de modo que o teorema do valor extremo certifica $(-1/\sqrt{2}, 0)$ como o mínimo global.

<!--en:dad70a1a-->
::: {.slide title="A Matriz Hessiana e a Curvatura da Log-Soma-Exp"}

<!--en:c0496c30-->
[Segundas Derivadas Parciais]{.kicker}

<!--en:3e5b35a0-->
- **Elementos da hessiana:** $[\mathbf{H}_f(\mathbf{x})]_{ij} = \frac{\partial^2 f}{\partial x_i \partial x_j}(\mathbf{x})$ mede como a inclinação $j$ varia ao longo do eixo $i$.

<!--en:135dcc7e-->
- **Hessiana da log-soma-exp:** diferenciar $p_i = e^{x_i}/\sum_k e^{x_k}$ fornece $\mathbf{H}_f(\mathbf{x}) = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$.

<!--en:b190d2df-->
- **Espectro em $(0, \log 2)$:** autovalor $0$ ao longo de $(1, 1)^\top$ (raio de deslocamento plano) e $\tfrac{4}{9}$ ao longo de $(1, -1)^\top$.

<!--en:02a899d7-->
::: {.slide title="Simetria da Hessiana: Teorema de Clairaut–Schwarz"}

<!--en:eb70e62e-->
[Parciais Mistas]{.kicker}

<!--en:4f61e472-->
- **Teorema de Clairaut–Schwarz:** quando as parciais mistas $\partial^2_{ij}f$ e $\partial^2_{ji}f$ são contínuas em $\mathbf{x}$, elas são iguais, de modo que $\mathbf{H}_f(\mathbf{x}) = \mathbf{H}_f(\mathbf{x})^\top$.

<!--en:e775a1aa-->
- **Demonstração pela segunda diferença simétrica:** ambas as ordens são limites da mesma razão nos quatro cantos $\Delta_h$, simétrica em $i \leftrightarrow j$.

<!--en:57e24984-->
- **Ganho pelo teorema espectral:** toda hessiana $C^2$ possui autovalores reais e uma autobase ortonormal.

<!--en:eb0abae3-->
::: {.slide title="A Expansão de Taylor de Segunda Ordem Multivariável"}

<!--en:88aa9790-->
[Aproximação Quadrática]{.kicker}

<!--en:3d4f3430-->
- **Redução à fatia 1D ($\varphi(t) = f(\mathbf{x}_0 + t\boldsymbol{\delta})$):** $\varphi'(t) = \nabla f\cdot\boldsymbol{\delta}$ e $\varphi''(t) = \boldsymbol{\delta}^\top\mathbf{H}_f\boldsymbol{\delta}$.

<!--en:82879b0a-->
- **Forma exata de Lagrange:** $f(\mathbf{x}_0 + \boldsymbol{\delta}) = f(\mathbf{x}_0) + \nabla f(\mathbf{x}_0)\cdot\boldsymbol{\delta} + \tfrac{1}{2}\boldsymbol{\delta}^\top\mathbf{H}_f(\boldsymbol{\xi})\boldsymbol{\delta}$ para $\boldsymbol{\xi}$ no segmento.

<!--en:8fe5c80c-->
- **Bacia quadrática local:** substituir $\mathbf{H}_f(\boldsymbol{\xi})$ por $\mathbf{H}_f(\mathbf{x}_0)$ deixa um resto $o(\|\boldsymbol{\delta}\|^2)$ ($O(\|\boldsymbol{\delta}\|^3)$ para funções $C^3$).

<!--en:9b515222-->
::: {.slide title="Prevendo a Diferença do Modelo Linear com a Hessiana"}

<!--en:fc917b85-->
[Precisão de Segunda Ordem]{.kicker}

<!--en:63962d6f-->
Para a log-soma-exp em $(0, \log 2)$ com passo $\boldsymbol{\epsilon} = (0.01, -0.03)$, o termo quadrático $\tfrac{1}{2}\boldsymbol{\epsilon}^\top \mathbf{H}_f \boldsymbol{\epsilon} = \tfrac{1}{9}(\epsilon_1 - \epsilon_2)^2$ $= \tfrac{1}{9}(0.04)^2$ $\approx 1.7778 \times 10^{-4}$ prevê a diferença medida $1.786 \times 10^{-4}$ com dois dígitos de precisão (dentro de 0.5%):

<!--en:0c325ce8-->
A minúscula diferença residual ($\approx 8 \times 10^{-7}$) entre a diferença verdadeira e $\tfrac{1}{2}\boldsymbol{\epsilon}^\top \mathbf{H}_f \boldsymbol{\epsilon}$ é o termo de Taylor de terceira ordem $O(\|\boldsymbol{\epsilon}\|^3)$, que cai mil vezes quando $\|\boldsymbol{\epsilon}\|$ diminui dez vezes.

<!--en:a055ef9d-->
::: {.slide title="Visualizando uma Superfície Curva e Sua Bacia de Taylor"}

<!--en:a5996e51-->
[Ajuste Quadrático 3D]{.kicker}

<!--en:208711af-->
- **Modelo quadrático de $\psi(x, y) = x e^{-x^2 - y^2}$ em $(-1, 0)$:** com $\psi(-1, 0) = -e^{-1}$, $\nabla \psi(-1, 0) = (-e^{-1}, 0)^\top$ e $\mathbf{H}_\psi(-1, 0) = 2e^{-1}\mathbf{I}$, a quadrática de Taylor de segunda ordem é:
  $$q(x, y) = e^{-1}\bigl(-1 - (x + 1) + (x + 1)^2 + y^2\bigr)$$

<!--en:e4142b94-->
- **Concordância geométrica:** perto de $(-1, 0)$, a superfície $z = \psi(x, y)$ (azul) e seu paraboloide de Taylor $z = q(x, y)$ (laranja) coincidem em valor, gradiente e curvatura.

<!--en:568bfc03-->
::: {.slide title="Verificando a Escala Cúbica do Resto da Bacia de Taylor"}

<!--en:8283c3dc-->
[Resto de Terceira Ordem]{.kicker}

<!--en:06e1dc4b-->
Avaliar $\psi(x, y)$ e sua aproximação quadrática de segunda ordem $q(x, y)$ em passos $(-1 + d, d)$ a partir de $(-1, 0)$ confirma que o resto escala como $O(d^3)$:

<!--en:e8bd4623-->
Dobrar o passo nas coordenadas $d$ de $0.05$ para $0.10$ multiplica a diferença $|\psi - q|$ por quase $8 = 2^3$ ($0.000119 \to 0.000921$). Saltar diretamente para o minimizador desse modelo quadrático local a cada passo é o método de Newton multivariável.

<!--en:2b9d7c63-->
::: {.slide title="O Teste da Segunda Derivada via Autovalores"}

<!--en:4115ea21-->
[Classificação de Pontos Críticos]{.kicker}

<!--en:df1d8a8c-->
Em um ponto crítico $\nabla f(\mathbf{x}_0) = \mathbf{0}$, expandir $\mathbf{v}$ na autobase ortonormal $\{(\lambda_i, \mathbf{q}_i)\}$ da hessiana simétrica $\mathbf{H} = \mathbf{H}_f(\mathbf{x}_0)$ diagonaliza a forma quadrática:

<!--en:b6fb7f74-->
**Proposição (condições de otimalidade de segunda ordem em $\nabla f(\mathbf{x}_0) = \mathbf{0}$):**

<!--en:f1a17e96-->
1. **Condição necessária para um mínimo local:** se $\mathbf{x}_0$ é um mínimo local, então $\mathbf{H} \succeq 0$ (todos os $\lambda_i \ge 0$).

<!--en:5437e4c3-->
2. **Condição suficiente para um mínimo local estrito:** se $\mathbf{H} \succ 0$ (todos os $\lambda_i > 0$), então para $\boldsymbol{\delta} \ne \mathbf{0}$ pequeno, $f(\mathbf{x}_0 + \boldsymbol{\delta}) - f(\mathbf{x}_0) \ge \tfrac{1}{4}\lambda_{\min}\|\boldsymbol{\delta}\|^2 > 0$, logo $\mathbf{x}_0$ é um mínimo local estrito (e se $\mathbf{H} \prec 0$, um máximo local estrito).

<!--en:050c2b4f-->
3. **Ponto de sela:** se $\mathbf{H}$ possui autovalores estritamente positivos e estritamente negativos, $f$ sobe ao longo dos autovetores positivos e desce ao longo dos autovetores negativos, de modo que $\mathbf{x}_0$ é um **ponto de sela**.

<!--en:e1914550-->
::: {.slide title="Quatro Regimes de Curvatura em Pontos Críticos"}

<!--en:b8d63b39-->
[Classificação Geométrica]{.kicker}

<!--en:bf2979a1-->
- **(a) $\mathbf{H} \succ 0$ (mínimo local):** todos os autovalores positivos ($\psi$ em $(-1/\sqrt{2}, 0)$); as curvas de nível são elipses e $-\mathbf{H}\mathbf{v}$ aponta para dentro.

<!--en:9688b44b-->
- **(b) $\mathbf{H} \prec 0$ (máximo local):** todos os autovalores negativos ($\psi$ em $(+1/\sqrt{2}, 0)$); a superfície curva-se para baixo em todas as direções.

<!--en:cc85f50d-->
- **(c) $\mathbf{H}$ indefinida (ponto de sela):** sinais mistos ($\lambda = \pm 4$ em $x^4 + y^4 - 4xy$ em $\mathbf{0}$); curvas de nível hiperbólicas fluem para dentro ao longo de um eixo e para fora ao longo do outro.

<!--en:92161b68-->
- **(d) $\mathbf{H}$ semidefinida singular (inconclusivo):** o autovalor nulo deixa os termos de ordem superior no comando ($x^2 + y^4$ é um mínimo, $x^2 - y^4$ é uma sela, mas ambas têm $\mathbf{H}(\mathbf{0}) = \operatorname{diag}(2, 0)$).

<!--en:2ab5fd70-->
::: {.slide title="Classificação Numérica e Armadilhas de Direções Planas"}

<!--en:de9e7a8c-->
[Hessianas por Diferenças Finitas]{.kicker}

<!--en:c3d2a13b-->
Calcular uma hessiana $2 \times 2$ a partir de segundas diferenças centradas e classificar pontos críticos por seus autovalores exige uma tolerância positiva para o zero `tol`, para que o erro de truncamento das diferenças finitas ao longo de direções quárticas planas não seja confundido com curvatura genuína:

<!--en:27a54583-->
Na calha $x^2 + y^4$ em $(0, 0)$, a segunda derivada parcial verdadeira $\partial_{yy} f(0, 0)$ é $0$, mas diferenças finitas com passo $h = 10^{-4}$ retornam $2h^2 = 2 \times 10^{-8} > 0$. Definir `tol=1e-6` sinaliza corretamente o teste de segunda ordem como **inconclusivo**.

<!--en:22b609ce-->
::: {.slide title="Por Que as Selas Dominam Paisagens de Alta Dimensão"}

<!--en:35911c1c-->
[Teoria de Matrizes Aleatórias]{.kicker}

<!--en:4684577f-->
- **Repulsão de autovalores em hessianas aleatórias:** em $n$ dimensões, um mínimo local exige que todos os $n$ autovalores sejam positivos. Para matrizes simétricas aleatórias do GOE, $P(\mathbf{H} \succ 0) \sim \exp(-\frac{\ln 3}{4}n^2) \ll 2^{-n}$.

<!--en:2c53a462-->
- **Perda vs. índice (Dauphin et al., 2014):** pontos críticos de perda elevada são esmagadoramente pontos de sela (alta fração de $\lambda_i$ negativos), enquanto mínimos locais concentram-se perto do piso de perda do mínimo global.

<!--en:4cd049ec-->
::: {.slide title="Otimização com Restrições e Multiplicadores de Lagrange"}

<!--en:ef374ef9-->
[Superfícies de Restrição]{.kicker}

<!--en:3dc97455-->
- **Restringindo $\mathbf{x}$ a $\{g(\mathbf{x}) = c\}$:** em um ótimo local restrito $\mathbf{x}^\star$, qualquer movimento $\mathbf{v}$ tangente à superfície de restrição deve produzir variação nula de primeira ordem em $f$, de modo que $\mathbf{v} \cdot \nabla f(\mathbf{x}^\star) = 0$.

<!--en:289f71f3-->
- **Os gradientes se alinham na tangência:** como $\nabla g(\mathbf{x}^\star) \ne \mathbf{0}$ é normal à superfície de restrição, todo vetor ortogonal a $\nabla g(\mathbf{x}^\star)$ também é ortogonal a $\nabla f(\mathbf{x}^\star)$, forçando a **condição de Lagrange**:
  $$\nabla f(\mathbf{x}^\star) = \mu\,\nabla g(\mathbf{x}^\star)$$

<!--en:319f81f9-->
- **Exemplo resolvido ($\min x^2 + y^2$ sobre $xy = 1$):** $(2x, 2y) = \mu(y, x)$ com $xy = 1$ fornece $\mu = 2$ e pontos mais próximos $\pm(1, 1)$ à distância quadrática $2$.

<!--en:ba3d41c5-->
::: {.slide title="Teste de Conceitos: Cálculo Multivariável"}

<!--en:b6d9a92f-->
[Revisão e Prática]{.kicker}

<!--en:2102d872-->
Teste sua compreensão de derivadas direcionais, autovalores da hessiana e multiplicadores de Lagrange:

<!--en:f9c4ee5f-->
1. **Derivada direcional e conjuntos de nível:** em $(0, \log 2)$, a log-soma-exp tem $\nabla f = (\tfrac{1}{3}, \tfrac{2}{3})^\top$. Qual é a maior derivada direcional possível $D_{\mathbf{u}}f$ sobre todos os vetores unitários $\mathbf{u}$, e ao longo de qual vetor unitário $\mathbf{u}$ ela ocorre?

<!--en:44261c89-->
2. **Classificação pela hessiana:** suponha que $\nabla f(\mathbf{x}_0) = \mathbf{0}$ e $\mathbf{H}_f(\mathbf{x}_0) = \begin{bmatrix} 1 & 3 \\ 3 & 1 \end{bmatrix}$. O ponto $\mathbf{x}_0$ é um mínimo local, máximo local ou ponto de sela?

<!--en:37c65462-->
3. **Multiplicador de Lagrange para entropia máxima:** maximizar $\mathbf{z} \cdot \mathbf{p} - \sum_i p_i \log p_i$ sujeito a $g(\mathbf{p}) = \sum_i p_i = 1$ resulta em $z_i - \log p_i - 1 = \mu$. Qual distribuição de probabilidade $\mathbf{p}^\star$ resolve esse sistema?

<!--en:557b98b6-->
**Respostas:**

<!--en:d4e69fb7-->
1. Por Cauchy–Schwarz, a derivada direcional máxima é $\|\nabla f\|_2 = \sqrt{(1/3)^2 + (2/3)^2} = \sqrt{5}/3 \approx 0.745$, atingida ao longo de $\mathbf{u} = \nabla f / \|\nabla f\|_2 = \frac{1}{\sqrt{5}}(1, 2)^\top$.

<!--en:a0acc007-->
2. $\mathbf{H}_f(\mathbf{x}_0)$ tem traço $2$ e determinante $1 - 9 = -8 < 0$ (autovalores $\lambda_1 = 4 > 0$ ao longo de $(1,1)^\top$ e $\lambda_2 = -2 < 0$ ao longo de $(1,-1)^\top$). Como os autovalores têm sinais opostos, $\mathbf{x}_0$ é um **ponto de sela**, apesar dos elementos diagonais positivos.

<!--en:53acb240-->
3. Resolver $z_i - \log p_i - 1 = \mu$ fornece $p_i = e^{z_i - 1 - \mu} \propto e^{z_i}$; normalizar de modo que $\sum_i p_i = 1$ produz a distribuição **softmax** $p_i^\star = e^{z_i} / \sum_k e^{z_k}$.

<!--en:7555a790-->
::: {.slide title="Resumo: Caixa de Ferramentas de Cálculo Multivariável"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:3eff081a-->
| Objeto ou regra matemática | Fórmula e condição | Interpretação geométrica e em aprendizado profundo |

<!--en:23f07d28-->
| **Modelo linear multivariável** | $\ell(\mathbf{w}+\boldsymbol{\epsilon}) = \ell(\mathbf{w}) + \boldsymbol{\epsilon}\cdot\nabla_{\mathbf{w}}\ell(\mathbf{w}) + o(\|\boldsymbol{\epsilon}\|)$ | Vale quando as parciais são contínuas ($C^1$); prevê movimentos conjuntos dos pesos |

<!--en:1b16d638-->
| **Derivada direcional** | $D_{\mathbf{u}}\ell(\mathbf{w}) = \mathbf{u} \cdot \nabla_{\mathbf{w}}\ell(\mathbf{w})$ ($\|\mathbf{u}\|_2 = 1$) | Inclinação instantânea ao longo do raio $\mathbf{u}$; limitada em $[-\|\nabla\ell\|_2, +\|\nabla\ell\|_2]$ |

<!--en:68cf66de-->
| **Máxima descida e curvas de nível** | $\mathbf{u}^\star = -\nabla\ell / \|\nabla\ell\|_2$; $\mathbf{v}_{\text{tangent}} \cdot \nabla\ell = 0$ | $-\nabla\ell$ aponta encosta abaixo perpendicularmente aos conjuntos de nível $\{\ell = c\}$ |

<!--en:5ccef131-->
| **Hessiana simétrica $\mathbf{H}_f$** | $[\mathbf{H}_f]_{ij} = \frac{\partial^2 f}{\partial x_i \partial x_j} = \frac{\partial^2 f}{\partial x_j \partial x_i}$ | Captura a curvatura da superfície; para a log-soma-exp, $\mathbf{H} = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$ |

<!--en:d9329394-->
| **Modelo de Taylor de segunda ordem** | $f(\mathbf{x}_0+\boldsymbol{\delta}) \approx f(\mathbf{x}_0) + \nabla f\cdot\boldsymbol{\delta} + \tfrac{1}{2}\boldsymbol{\delta}^\top\mathbf{H}_f\boldsymbol{\delta}$ | Bacia quadrática local; explica a diferença $O(\|\boldsymbol{\delta}\|^2)$ do plano tangente |

<!--en:0045b466-->
| **Teste da segunda derivada** | $\mathbf{v}^\top\mathbf{H}\mathbf{v} = \sum_i \lambda_i (\mathbf{q}_i^\top\mathbf{v})^2$ em $\nabla f(\mathbf{x}_0)=\mathbf{0}$ | $\lambda_i > 0 \Rightarrow$ mín. estrito; $\lambda_i < 0 \Rightarrow$ máx. estrito; sinais mistos $\Rightarrow$ sela |

<!--en:5a5a07b6-->
| **Multiplicadores de Lagrange** | $\nabla f(\mathbf{x}^\star) = \mu\,\nabla g(\mathbf{x}^\star)$ sobre $g(\mathbf{x}) = c$ | O conjunto de nível de $f$ é tangente à superfície de restrição ($\nabla g(\mathbf{x}^\star) \ne \mathbf{0}$) |
