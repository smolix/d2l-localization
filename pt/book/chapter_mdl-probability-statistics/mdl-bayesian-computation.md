<!--en:c8fb8f93-->
# Computação Bayesiana

<!--en:dd8b4548-->
Ao longo da parte Fundamentos deste livro, treinamos cada modelo até obter um único
vetor de parâmetros, seja por máxima verossimilhança ou, com um regularizador, pela
estimativa máximo a posteriori (MAP) no pico da distribuição a posteriori. Na
:numref:`sec_mdl-maximum_likelihood`, demos um passo além e colocamos uma barra
de erro sobre essa estimativa. Ainda assim, nossas previsões continuavam vindo daquele único
vetor, apesar de muitos outros vetores de parâmetros explicarem os dados de
treinamento quase tão bem quanto ele. O quanto esses modelos plausíveis discordam entre si, e o que
devemos prever quando há discordância?

<!--en:a5eeb3dc-->
Considere um exemplo concreto: regressão logística com intercepto e inclinação,
ajustada a vinte pontos rotulados cujas entradas estão entre $0$ e $4$. Em uma entrada
de teste igual a $-3$, bem abaixo dos dados de treinamento, a reta MAP ajustada atribui ao
rótulo $1$ uma probabilidade de cerca de quatro em mil. No entanto, outros vetores de
parâmetros que ajustam os vinte pontos quase tão bem quanto ela discordam nesse ponto por ordens de
grandeza. Se tirarmos a média de suas previsões, ponderando cada vetor pelo quão
plausível ele é dados os dados observados, a probabilidade resultante é quase cinco vezes
maior. Em uma entrada igual a $2$, bem no interior dos dados de treinamento, a previsão de um único
vetor e a previsão média concordam a menos de $0.01$. Para um evento raro, como um
alerta de fraude ou um diagnóstico médico, um fator de cinco na probabilidade
prevista pode mudar a decisão que tomamos.

<!--en:f8a496ba-->
Essa média ponderada é a previsão bayesiana, e calculá-la é um problema
tão antigo quanto a própria regra de Bayes. A distribuição a posteriori divide pela
evidência, uma integral sobre todos os vetores de parâmetros que raramente possui forma fechada.
Em 1774, Laplace contornou a integral substituindo a distribuição a posteriori de uma
proporção pela gaussiana que coincide com seu pico. Em 1953, Metropolis e seus
colaboradores mostraram como fazer um passeio aleatório visitar estados na proporção de uma
distribuição cuja constante normalizadora é desconhecida
:cite:`Metropolis.Rosenbluth.Rosenbluth.ea.1953`. Na década de 1990, pesquisadores também haviam
transformado o problema de integração em um problema de otimização. Um mesmo truque
unificador percorre todos esses métodos: conseguimos tirar médias sobre uma distribuição
conhecida apenas a menos de uma constante normalizadora porque cada método depende exclusivamente de
razões de densidades, nas quais a constante desconhecida se cancela.

<!--en:dc8db4dd-->
Nesta seção, desenvolvemos quatro abordagens fazendo quatro perguntas em sequência.
Primeiro, podemos aproximar a distribuição a posteriori pela gaussiana que coincide com seu pico?
Segundo, podemos sortear de uma distribuição mais simples e corrigir cada sorteio? Terceiro,
pode um passeio aleatório passar tempo em cada região na proporção de sua massa a
posteriori? Quarto, podemos otimizar uma distribuição simples para ficar tão próxima da
distribuição a posteriori quanto possível? Cada um dos três primeiros métodos corrige uma limitação do
anterior, enquanto o quarto substitui a amostragem por otimização. Uma
distribuição a posteriori de baixa dimensão é o cenário mais claro para estudar uma distribuição conhecida apenas
a menos de uma constante, embora as mesmas ideias reapareçam ao longo do livro; a
:numref:`sec_mdl-bayes-decision-map` mapeia onde cada uma retorna. Todos os quatro
métodos visam calcular a distribuição **preditiva a posteriori** de um rótulo
$y_\star$ em uma nova entrada $\mathbf x_\star$,

<!--en:56d3a49b-->
que tira a média das previsões de cada vetor de parâmetros, ponderada por sua
densidade a posteriori dados os dados $\mathcal D$.

<!--en:50b3a1d0-->
## A Distribuição a Posteriori da Regressão Logística Bayesiana

<!--en:3c881b17-->
Para comparar métodos de aproximação de maneira justa, precisamos de uma distribuição a posteriori que não tenha forma
fechada, mas ainda possa ser conferida contra a resposta exata. Lembre-se de que uma distribuição a priori é
*conjugada* a uma verossimilhança quando a distribuição a posteriori permanece na mesma família da
distribuição a priori, assim como uma distribuição Beta sobre uma moeda continua sendo Beta após qualquer número de lançamentos
(veja a :numref:`sec_mdl-exponential-family`). Uma distribuição a priori gaussiana não é conjugada à
verossimilhança logística: podemos avaliar a distribuição a posteriori não normalizada em qualquer
vetor de parâmetros, mas não podemos integrá-la analiticamente. Como nosso exemplo
recorrente tem apenas dois parâmetros, contudo, uma grade bidimensional fina ainda
fornece uma referência exata contra a qual toda aproximação pode ser avaliada.

<!--en:f4e69488-->
### O Modelo e Sua Distribuição a Posteriori Não Normalizada

<!--en:ec26581d-->
Na regressão logística unidimensional, cada rótulo binário $y_i\in\{0,1\}$ tem uma
probabilidade determinada por uma função linear da entrada $x_i$,

<!--en:782f71ac-->
em que $\mathbf z_i=(1,x_i)^\top$. A probabilidade prevista cruza $\tfrac12$
onde a função linear cruza o zero, em $x=-\theta_0/\theta_1$, enquanto a
inclinação $\theta_1$ controla quão abruptamente a curva sobe nesse ponto. Colocamos
distribuições a priori gaussianas independentes $\theta_j\sim\mathcal N(0,\tau^2)$ sobre o intercepto
e a inclinação, com desvio padrão a priori $\tau$. Pela regra de Bayes, a distribuição a posteriori
é proporcional à verossimilhança dos $n$ rótulos multiplicada pela distribuição a priori:

<!--en:29d185d3-->
O produto entre colchetes é a verossimilhança e o fator exponencial é a distribuição
a priori. A constante normalizadora ausente é a **evidência**
$p(\mathcal D)=\int p(\mathcal D,\boldsymbol\theta)\,d\boldsymbol\theta$, uma
integral sobre todos os vetores de parâmetros que não possui forma fechada. Denotamos o
lado direito por $\widetilde p(\boldsymbol\theta)=p(\mathcal D,\boldsymbol\theta)$,
a *distribuição a posteriori não normalizada*, de modo que a distribuição a posteriori normalizada é simplesmente
$\widetilde p/p(\mathcal D)$.

<!--en:40dd6cec-->
Para nosso conjunto de dados recorrente, tomamos $n=20$ entradas sorteadas uniformemente de $[0,4]$ e
geramos rótulos a partir do vetor de parâmetros verdadeiro $\boldsymbol\theta^\star=(-3,1.5)$,
cuja curva de probabilidade cruza $\tfrac12$ em $x=2$ e sobe de
$\operatorname{sigmoid}(-3)\approx0.05$ em $x=0$ até
$\operatorname{sigmoid}(3)\approx0.95$ em $x=4$. Fixamos a variância a priori em
$\tau^2=4$. Com vinte pontos de dados, a distribuição a posteriori permanece larga o suficiente para
que cada efeito de aproximação nesta seção apareça com clareza. Em vez de
sortear um novo conjunto de dados a cada execução, fixamos uma amostra representativa de vinte
pontos (selecionada como a mais típica dentre 1500 conjuntos de dados simulados segundo os
resumos a posteriori medidos abaixo) para podermos citar valores concretos de
referência. Cada amostrador que executamos continua usando novos números aleatórios, de modo que os resultados dos
amostradores são relatados como faixas típicas. No código, `log_joint` avalia
$\log\widetilde p$, usando `logaddexp(0, z)` para $\log(1+e^z)$ a fim de evitar
overflow em logits grandes.

<!--en:2f12e9a6-->
### O Gradiente e a Hessiana

<!--en:6d4ca8a0-->
Vários métodos abaixo dependem da inclinação e da curvatura de $\log\widetilde p$, de modo que
vale a pena deduzi-las de uma vez logo no início. Diferenciar cada termo da log-verossimilhança
$y_i\,\mathbf z_i^\top\boldsymbol\theta-\log(1+e^{\mathbf z_i^\top\boldsymbol\theta})$
fornece $(y_i-p_i)\,\mathbf z_i$, em que
$p_i=\operatorname{sigmoid}(\mathbf z_i^\top\boldsymbol\theta)$, enquanto a
distribuição a priori gaussiana contribui com $-\boldsymbol\theta/\tau^2$. Empilhando as linhas de entrada
$\mathbf z_i^\top$ na matriz $\mathbf Z$ de dimensão $n\times2$, obtemos o
gradiente
$\nabla\log\widetilde p(\boldsymbol\theta)=\mathbf Z^\top(\mathbf y-\mathbf p)-\boldsymbol\theta/\tau^2$.
Sua geometria é transparente: cada ponto de treinamento empurra $\boldsymbol\theta$
ao longo de $\mathbf z_i$ na proporção de seu resíduo de previsão $y_i-p_i$, e a
distribuição a priori puxa suavemente os parâmetros de volta para a origem. Diferenciar uma
segunda vez fornece a hessiana negativa

<!--en:cffc8b91-->
Aqui o termo de dados é uma matriz de Gram ponderada das entradas. Como cada peso
$p_i(1-p_i)\le\tfrac14$ atinge o pico em $p_i=\tfrac12$, os pontos sobre os quais o modelo tem maior
incerteza são os que mais contribuem para a curvatura. Somar o termo a priori
$\tau^{-2}\mathbf I$ eleva todos os autovalores em pelo menos $\tau^{-2}$, de modo que
$\mathbf H(\boldsymbol\theta)$ é estritamente definida positiva em toda parte. Assim,
a log-densidade a posteriori é estritamente côncava e possui um único máximo. Mesmo quando os
dados de treinamento são linearmente separáveis, esse máximo permanece finito, pois a
log-verossimilhança nunca é positiva enquanto a penalidade quadrática a priori cai
ilimitadamente em todas as direções.

<!--en:8c12720e-->
Com apenas dois parâmetros, calcular essas derivadas à mão é imediato. Para
modelos maiores, implementaríamos apenas $\log\widetilde p$ e deixaríamos a diferenciação
automática fornecer o gradiente e a hessiana.

<!--en:da52d37e-->
Observe que todos os métodos desta seção acessam a distribuição a posteriori unicamente por meio de
$\widetilde p$, seja via seus valores, seu gradiente ou sua hessiana.

<!--en:7d140906-->
### A Moda a Posteriori e a Aproximação de Laplace

<!--en:26e0f3c2-->
Nossa primeira aproximação, e a mais barata, apoia-se diretamente em uma otimização que
já sabemos executar. O pico da distribuição a posteriori é a estimativa MAP, o
ajuste penalizado da :numref:`sec_mdl-maximum_likelihood`, e o método de Newton,
$\boldsymbol\theta\leftarrow\boldsymbol\theta+\mathbf H(\boldsymbol\theta)^{-1}\nabla\log\widetilde p(\boldsymbol\theta)$,
alcança esse ponto em apenas poucas iterações. Uma avaliação adicional da hessiana transforma então
essa estimativa pontual em uma distribuição gaussiana.

<!--en:39b55646-->
Especificamente, ajustamos uma gaussiana centrada na moda
$\boldsymbol\theta_{\mathrm{MAP}}$. Expandir $\log\widetilde p$ até segunda
ordem em torno de $\boldsymbol\theta_{\mathrm{MAP}}$, com
$\mathbf H=\mathbf H(\boldsymbol\theta_{\mathrm{MAP}})$, resulta em

<!--en:7036c38f-->
Não há termo linear porque o gradiente se anula na moda. A menos de uma
constante aditiva, o lado direito é simplesmente a log-densidade de uma gaussiana
com média $\boldsymbol\theta_{\mathrm{MAP}}$ e covariância $\mathbf H^{-1}$.
Exponenciar a expressão fornece, portanto, a **aproximação de Laplace**,

<!--en:3b37f64c-->
Para que essa aproximação esteja bem definida, $\log\widetilde p$ precisa ser duas vezes
diferenciável em uma moda interior com hessiana negativa $\mathbf H$ definida positiva,
condições ambas satisfeitas aqui. Intuitivamente, um pico agudo tem grande
curvatura e produz, portanto, uma gaussiana estreita de pequena variância. A
gaussiana reproduz a posição e a curvatura local do pico da distribuição a posteriori, e
nada além disso.

<!--en:faa0870f-->
Um exemplo unidimensional torna esse comportamento imediatamente visível. Considere a
distribuição a posteriori assimétrica $\mathrm{Gamma}(4,1)$, cuja densidade não normalizada é
$\theta^3e^{-\theta}$ para $\theta>0$. Sua log-densidade, $3\log\theta-\theta$,
tem derivada $3/\theta-1$, que se anula na moda $\theta=3$, e
segunda derivada negativa $3/\theta^2=\tfrac13$ nesse ponto. A aproximação de
Laplace é, portanto, $\mathcal N(3,3)$, com desvio padrão
$\sqrt{3}\approx1.73$. Como a distribuição a posteriori exata tem média $4$ e variância
$4$, a gaussiana fica deslocada demais para a esquerda, é estreita demais e chega a colocar
$\Phi(-\sqrt3)\approx4.2\%$ de sua massa abaixo de $\theta=0$, onde a densidade
verdadeira é zero (veja a :numref:`fig_mdl-prob-bayes-laplace`).

<!--en:a1d53f64-->
Aplicar o mesmo cálculo a uma moeda que resultou em 9 caras e 4 coroas sob uma
distribuição a priori uniforme recupera a estimativa de máxima verossimilhança $9/13$ e seu erro
padrão $0.128$ da :numref:`subsec_mdl-coin-error-bar`. Sob uma distribuição a priori uniforme, de
fato, a aproximação de Laplace reduz-se simplesmente ao MLE acompanhado de sua barra de
erro assintótica (Exercício
:exref:`ex_mdl-bayesian-computation-laplace-parameterization`).

<!--en:414bf299-->
![A aproximação de Laplace para uma distribuição a posteriori unidimensional assimétrica, a densidade Gamma(4,1) com moda 3. Esquerda: o ajuste quadrático à log-densidade coincide com seu valor, inclinação e curvatura na moda, e nada além disso. Direita: após exponenciar, a gaussiana de Laplace $\mathcal{N}(3,3)$ coincide com o pico mas perde a assimetria, colocando 4.2% de sua massa (sombreada em laranja) abaixo da fronteira do suporte $\theta=0$, onde a distribuição a posteriori é zero, enquanto subestima a cauda direita; a média verdadeira é 4.](../img/mdl-prob-bayes-laplace.svg)

<!--en:1adf7a25-->
Observe que a evidência desconhecida nunca entra no cálculo:
$\log p(\mathcal D)$ é uma constante aditiva em
$\log p(\boldsymbol\theta\mid\mathcal D)$, portanto desaparece na diferenciação.
Melhor ainda, integrar a exponencial do lado direito da
:eqref:`eq_mdl-bayes-laplace-taylor` fornece até mesmo uma estimativa da própria
evidência,
$p(\mathcal D)\approx\widetilde p(\boldsymbol\theta_{\mathrm{MAP}})(2\pi)^{d/2}\det(\mathbf H)^{-1/2}$
em $d$ dimensões (Exercício :exref:`ex_mdl-bayesian-computation-evidence`).

<!--en:7f32260d-->
Como a aproximação de Laplace usa apenas derivadas locais em um único pico,
ela é cega a assimetria, caudas pesadas, fronteiras do espaço de parâmetros e modas
adicionais, além de centrar a distribuição na moda em vez da média.
A escalabilidade também é um problema: para uma rede neural com $d$ parâmetros, $\mathbf H$
tem $d^2$ elementos, de modo que aplicações práticas costumam reter apenas sua diagonal
ou restringir a aproximação à última camada.

<!--en:a706f670-->
No código, dez passos de Newton partindo da origem localizam a moda, e uma
única inversão matricial fornece a covariância de Laplace.

<!--en:0e9551ad-->
A moda a posteriori está em $(-2.14,\,1.12)$, uma reta menos inclinada que os
parâmetros geradores $(-3,1.5)$. Os desvios padrão de Laplace são $1.00$
para o intercepto e $0.46$ para a inclinação, situando os valores verdadeiros a pouco
menos de um desvio padrão de distância em cada coordenada. Note também a
forte correlação negativa, $-0.86$: uma reta mais íngreme precisa começar mais abaixo para atravessar
a mesma nuvem de pontos.

<!--en:7dc2464a-->
### Uma Referência em Grade

<!--en:615237fb-->
Para ver quão acurada a aproximação de Laplace realmente é, precisamos da distribuição a
posteriori exata como referência. Com apenas dois parâmetros, podemos avaliar
$\log\widetilde p$ em uma grade fina de dimensão $m\times m$, subtrair o máximo por
estabilidade numérica, exponenciar e normalizar os pesos para que somem um. Em
$d$ dimensões, uma malha assim requer $m^d$ avaliações, de modo que a integração em grade
serve puramente como referência em baixa dimensão. Mesmo em duas dimensões precisamos saber
onde posicionar a caixa: centramos a grade em $\boldsymbol\theta_{\mathrm{MAP}}$
e cobrimos sete desvios padrão de Laplace em cada direção, deixando apenas uma
cauda desprezível do lado de fora.

<!--en:55ca50c1-->
A grade revela a assimetria que Laplace não capturou. A média a posteriori da
inclinação, $1.24$, fica um quarto de desvio padrão a posteriori acima da estimativa
MAP de $1.12$, enquanto a média do intercepto, $-2.35$, fica um quinto de
desvio padrão abaixo de seu valor MAP. Os desvios padrão de Laplace são de $4$ a
$5\%$ estreitos demais, e a correlação concorda até dois dígitos. Esses erros de largura
são modestos; a discrepância mais relevante é que a distribuição a posteriori é assimétrica
em direção a retas mais íngremes, de modo que sua média e sua moda não coincidem.

<!--en:30e37a9b-->
### A Previsão Plug-In e a Preditiva a Posteriori

<!--en:b1e61987-->
Podemos agora responder diretamente à nossa pergunta inicial. A previsão *plug-in*
$\operatorname{sigmoid}(\mathbf z_\star^\top\boldsymbol\theta_{\mathrm{MAP}})$
baseia-se apenas na moda, ao passo que a preditiva a posteriori da
:eqref:`eq_mdl-bayes-predictive` tira a média de
$\operatorname{sigmoid}(\mathbf z_\star^\top\boldsymbol\theta)$ sobre a grade
usando os pesos a posteriori. Vamos comparar ambas as previsões em três entradas de
teste, $x_\star\in\{-3,2,7\}$, situadas abaixo, dentro e acima dos dados de
treinamento, juntamente com o intervalo que contém os 90% centrais das previsões entre
vetores de parâmetros plausíveis.

<!--en:93c6f9b2-->
Dentro da faixa de treinamento em $x_\star=2$, as duas previsões ($0.524$ e
$0.529$) concordam a menos de $0.01$, e os vetores de parâmetros plausíveis cobrem um
intervalo moderado de $0.32$ a $0.74$. Bem fora dos dados, em $x_\star=-3$, os
90% centrais das previsões plausíveis espalham-se por mais de três ordens de
grandeza, de $4\times10^{-5}$ a $0.09$, e a preditiva a posteriori
($0.019$) é $4.6$ vezes o valor plug-in ($0.0041$). Em $x_\star=7$, a mesma
amplificação ocorre para a probabilidade do rótulo $0$ ($0.017$ contra $0.003$).
Como probabilidades tão próximas de $0$ ou $1$ são mais fáceis de comparar na
escala de log-chances $\log\frac{P}{1-P}$, traçamos ambas as curvas em um intervalo mais amplo
com as entradas de treinamento marcadas na base do gráfico.

<!--en:f40090dd-->
Na escala de log-chances, a previsão plug-in é simplesmente a reta
$\theta_0+\theta_1x$. Dentro de $[0,4]$, a preditiva a posteriori acompanha essa reta de perto;
fora dos dados de treinamento, ela se curva de volta em direção a zero. Dois efeitos opostos
criam essa diferença. Primeiro, a média a posteriori tem inclinação maior que a estimativa
MAP, o que empurra previsões extremas *para longe* de $\tfrac12$. Segundo,
tirar a média da sigmoide sobre uma dispersão de logits puxa as previsões *em direção a*
$\tfrac12$: longe dos dados, vetores de parâmetros plausíveis com inclinações mais
suaves produzem probabilidades muito maiores que o vetor típico, e essas
probabilidades maiores dominam a média.

<!--en:aac97208-->
Qual efeito vence, e por quanto? Uma conta rápida de aproximação
estima o tamanho do efeito da média. Onde a probabilidade é pequena,
$\operatorname{sigmoid}(a)\approx e^a$, de modo que a probabilidade preditiva é
aproximadamente a média a posteriori de $e^a$ para o logit
$a=\mathbf z_\star^\top\boldsymbol\theta$. Se $a$ fosse gaussiano com média $\mu$
e variância $s^2$, sua função geradora de momentos daria
$\mathbb{E}[e^a]=e^{\mu+s^2/2}$, elevando a log-probabilidade em $s^2/2$ acima
do valor no logit médio. Em $x_\star=-3$, a grade fornece $s^2/2=2.87$,
o que preveria um fator de $e^{2.87}\approx18$. No entanto, o fator real é
$4.6$, uma subida de apenas $1.51$ na escala logarítmica. Para onde foram os $1.36$
nats restantes? As duas últimas linhas do código acima caminham da previsão plug-in até a
preditiva a posteriori um passo de cada vez:

<!--en:1d525b78-->
| etapa em $x_\star=-3$ | log-probabilidade | variação |

<!--en:cf528004-->
| plug-in: o logit na moda | $-5.49$ | |

<!--en:5be0ec2c-->
| a média a posteriori do logit | $-6.06$ | $-0.57$ |

<!--en:26d899a2-->
| somar $s^2/2$, como para um logit gaussiano | $-3.19$ | $+2.87$ |

<!--en:333e3ef5-->
| tirar a média de $e^a$ sobre a distribuição real do logit | $-3.66$ | $-0.47$ |

<!--en:bbc246f9-->
| tirar a média de $\operatorname{sigmoid}(a)$ em vez de $e^a$: a preditiva | $-3.98$ | $-0.32$ |

<!--en:2fcbe33e-->
Três correções para baixo explicam toda a diferença entre $2.87$ e
$1.51$. Primeiro, o ganho de $s^2/2$ parte do logit médio em vez do
logit plug-in, e a média a posteriori mais íngreme fica $0.57$ abaixo. Segundo, o
logit é assimétrico em vez de gaussiano: tem uma cauda longa para valores muito negativos
e uma cauda mais curta em direção a zero, de onde a média de $e^a$ extrai quase
toda a sua massa, descontando mais $0.47$. Terceiro, os vetores que dominam a
média têm probabilidades em $x_\star=-3$ que já não são minúsculas, de modo que a
sigmoide se curva abaixo de $e^a$ e subtrai os $0.32$ finais. Ao todo,
$2.87-0.57-0.47-0.32=1.51$.

<!--en:cb044fdc-->
O cálculo gaussiano é, portanto, um guia útil em vez de uma lei exata:
ele acerta a direção, a ordem de grandeza e a dependência assintótica em
$x_\star$. Especificamente, a variância do logit
$\textrm{Var}(\theta_0)+2x_\star\textrm{Cov}(\theta_0,\theta_1)+x_\star^2\textrm{Var}(\theta_1)$
cresce quadraticamente com a distância aos dados, enquanto o deslocamento da média cresce
apenas linearmente. Longe das entradas de treinamento, o termo de variância vence inevitavelmente,
ao passo que dentro dos dados ambos os efeitos permanecem desprezíveis (Exercício
:exref:`ex_mdl-bayesian-computation-moderated-predictions`).

<!--en:1013a8a4-->
Observe que a maior probabilidade preditiva não está necessariamente mais próxima da
verdade geradora dos dados. A reta verdadeira fornece
$\operatorname{sigmoid}(-3-1.5\cdot3)=\operatorname{sigmoid}(-7.5)\approx0.0006$
em $x_\star=-3$, valor inferior tanto ao plug-in quanto à preditiva a posteriori,
porque vinte pontos não conseguem fixar com precisão a inclinação e a distribuição a priori a encolhe em direção a
zero. Essa probabilidade verdadeira cai confortavelmente dentro do intervalo a posteriori de 90%,
como esperado para um conjunto de dados típico. A preditiva a posteriori não
pretende conhecer o parâmetro verdadeiro; em vez disso, ela fornece a probabilidade exata de
$y_\star=1$ ponderada sobre todos os vetores de parâmetros compatíveis com a distribuição a priori e
com as vinte observações. O restante desta seção investiga como calcular tais
médias quando o espaço de parâmetros é grande demais para uma grade.

<!--en:92689905-->
## Amostragem por Rejeição e por Importância

<!--en:3279fdef-->
A aproximação de Laplace é rápida, mas centra-se na moda e ignora a
assimetria. Se pudéssemos sortear amostras diretamente da distribuição a posteriori exata, sua
média empírica estimaria qualquer esperança a posteriori de modo limpo, capturando
assimetria e caudas automaticamente. Os dois métodos desta seção transformam sorteios
de uma distribuição *proposta* tratável $q$ em sorteios exatos ou ponderados da
distribuição a posteriori, apoiando-se apenas na razão $\widetilde p/q$.

<!--en:3095c9b8-->
### Amostragem por Rejeição

<!--en:f8945dc5-->
O amostrador exato mais simples sorteia candidatos de $q$, aceita alguns e descarta
o restante. Escolha uma proposta $q$ fácil de amostrar e de avaliar, juntamente com
uma constante $M$ tal que $Mq(\boldsymbol\theta)\ge\widetilde p(\boldsymbol\theta)$
para todo $\boldsymbol\theta$, formando uma envoltória acima da distribuição a posteriori
não normalizada. Para cada sorteio $\boldsymbol\theta\sim q$, mantemos o candidato com probabilidade

<!--en:df2d12f8-->
Geometricamente, a probabilidade de aceitação é a razão entre a altura do alvo e
a altura da envoltória no ponto proposto. Cada sorteio aceito é uma amostra
exata de $p(\boldsymbol\theta\mid\mathcal D)$, e a taxa global de aceitação
é $p(\mathcal D)/M$. A verificação leva duas linhas: uma proposta cai
em uma região infinitesimal $d\boldsymbol\theta$ em torno de $\boldsymbol\theta$ com
probabilidade $q(\boldsymbol\theta)\,d\boldsymbol\theta$ e é aceita com
probabilidade $a(\boldsymbol\theta)$, de modo que a probabilidade conjunta de cair ali
e ser mantida é $\widetilde p(\boldsymbol\theta)\,d\boldsymbol\theta/M$.
Integrar sobre todo $\boldsymbol\theta$ fornece a probabilidade marginal de aceitação
$\int\widetilde p/M=p(\mathcal D)/M$, e dividir a densidade conjunta
por essa marginal fornece a densidade condicional de um sorteio aceito,
$\widetilde p(\boldsymbol\theta)/p(\mathcal D)=p(\boldsymbol\theta\mid\mathcal D)$.

<!--en:267bcbee-->
De modo crucial, a evidência desconhecida aparece apenas na taxa de aceitação, nunca na
regra de aceitação ou rejeição em si. Se escolhermos a distribuição a priori como proposta $q$,
então $\widetilde p/q$ reduz-se simplesmente à verossimilhança e $M$ é o seu valor máximo:
sorteamos vetores de parâmetros da distribuição a priori e mantemos cada um com probabilidade igual à
sua verossimilhança dividida pela verossimilhança máxima.

<!--en:27b1ee9c-->
Para ver com que rapidez a amostragem por rejeição se degrada conforme os dados se acumulam, considere a
moeda com 9 caras e 4 coroas sob uma distribuição a priori uniforme. A verossimilhança
$\theta^9(1-\theta)^4$ atinge o pico em $\theta=9/13$ com altura
$M=(9/13)^9(4/13)^4\approx3.3\times10^{-4}$, enquanto a evidência é
$p(\mathcal D)=\int_0^1\theta^9(1-\theta)^4\,d\theta=9!\,4!/14!\approx1.0\times10^{-4}$,
resultando em uma taxa de aceitação de $0.305$. Multiplique os dados por dez (90 caras e 40
coroas) e a taxa de aceitação cai para $0.10$; multiplique por cem e ela
despenca para $0.03$. Como a largura a posteriori encolhe como $1/\sqrt n$ enquanto a
distribuição a priori permanece fixa, a taxa de aceitação decai como $1/\sqrt n$ em uma dimensão
e como $n^{-d/2}$ em $d$ dimensões. Uma rápida simulação com 100 000 sorteios da
distribuição a priori uniforme confirma o cálculo.

<!--en:fe49fcb2-->
Dois obstáculos sérios limitam a amostragem por rejeição na prática. Primeiro, precisamos conhecer
uma cota superior válida $M$, que raramente está disponível fora de modelos simples.
Segundo, mesmo com um número fixo de observações por parâmetro, a taxa de aceitação
decai pelo menos exponencialmente com a dimensão $d$.

<!--en:2dbf84a4-->
### Pesos de Importância

<!--en:46c8db7a-->
A amostragem por rejeição descarta a maior parte dos sorteios que gera. Em vez de
usar a razão $w=\widetilde p/q$ para lançar uma moeda e descartar candidatos, podemos
manter todos os sorteios e ponderá-los por $w$. Para ver por que isso funciona, expresse qualquer
esperança a posteriori como uma razão de duas integrais e multiplique e divida por
$q$ dentro de ambas:

<!--en:dd7c4a0b-->
O denominador $\mathbb{E}_q[w]$ é igual à evidência desconhecida
$p(\mathcal D)=\int\widetilde p$, e nunca precisamos calculá-la explicitamente
porque a mesma constante normalizadora multiplica tanto o numerador quanto o denominador.
Substituir as duas esperanças por médias amostrais sobre sorteios
$\boldsymbol\theta_1,\ldots,\boldsymbol\theta_N\sim q$ fornece a
**amostragem por importância autonormalizada**,
$\sum_sw_sh(\boldsymbol\theta_s)/\sum_sw_s$. Pela lei dos grandes números, essa
razão converge para a esperança a posteriori exata quando $N\to\infty$, embora para
$N$ finito ela carregue um pequeno viés por ser uma razão de duas médias
aleatórias. Como produtos de muitos termos de verossimilhança sofrem underflow rapidamente em ponto
flutuante, sempre calculamos log-pesos e subtraímos o maior log-peso antes de
exponenciar, exatamente como no truque de log-sum-exp. Quando $q$ é a distribuição a priori, o
peso de importância reduz-se à verossimilhança: cada sorteio a priori é ponderado pelo
quão bem ele explica os dados observados.

<!--en:cd1210d6-->
### O Tamanho Efetivo de Amostra

<!--en:b1c35442-->
Manter todos os sorteios não significa que todos ajudem igualmente. Uma amostra ponderada na
qual um único sorteio concentra quase todo o peso equivale, na prática, a apenas um
sorteio, por maior que seja $N$. Para quantificar esse efeito, definimos o
**tamanho efetivo de amostra** (ESS) a partir dos pesos normalizados
$\bar w_s=w_s/\sum_rw_r$:

<!--en:fb7dab73-->
Quando todos os pesos são iguais ($\bar w_s=1/N$), $N_{\mathrm{eff}}=N$; quando um único
sorteio concentra todo o peso, $N_{\mathrm{eff}}=1$. Grosso modo, o ESS
estima a quantos sorteios independentes da distribuição a posteriori exata a amostra
ponderada equivale. Como veremos logo adiante, porém, ele ainda pode enganar de duas
maneiras importantes.

<!--en:3e1b4251-->
**Proposição.** Quando $N\to\infty$,

<!--en:ac0a96ed-->
em que $p$ é a distribuição a posteriori normalizada. Para a mesma proposta $q$, essa eficiência
limite é sempre pelo menos igual à taxa de aceitação $p(\mathcal D)/M$ da
amostragem por rejeição.

<!--en:0a0c04d1-->
**Demonstração.** Dividir numerador e denominador da :eqref:`eq_mdl-bayes-is-ess`
por $N^2$ fornece
$N_{\mathrm{eff}}/N=(\frac1N\sum_sw_s)^2/(\frac1N\sum_sw_s^2)$, e a lei
dos grandes números aplica-se a ambas as médias. Substituir $w=p(\mathcal D)\,p/q$
produz $\mathbb{E}_q[w^2]=p(\mathcal D)^2\int p^2/q$ e
$\mathbb{E}_q[w]=p(\mathcal D)$, resultando na expressão com a divergência $\chi^2$.
Por fim, como $w\le M$, temos $\mathbb{E}_q[w^2]\le M\,\mathbb{E}_q[w]$, de modo que
o limite é pelo menos $\mathbb{E}_q[w]/M=p(\mathcal D)/M$. $\blacksquare$

<!--en:837ca066-->
O ESS é, portanto, uma medida empírica de quão próxima $q$ está de $p$. No
limite de $N$ grande, a amostragem por importância retém pelo menos tantos sorteios
efetivos quantos a amostragem por rejeição aceita, sem jamais precisar de uma cota de envoltória $M$.
Voltando à moeda com proposta igual à distribuição a priori uniforme,
$\mathbb{E}_q[w^2]=\int_0^1\theta^{18}(1-\theta)^8\,d\theta$, o que fornece uma
fração limite de ESS igual a $0.42$, em comparação com a taxa de aceitação da rejeição de
$0.305$. Podemos reutilizar exatamente os mesmos sorteios da célula de rejeição e simplesmente
reponderá-los em vez de descartar dois terços deles.

<!--en:e11f396c-->
A fórmula limite também expõe quão abruptamente uma proposta mal escalonada pode
falhar. Para um alvo gaussiano unidimensional com desvio padrão $s_p$ e uma
proposta gaussiana centrada com desvio padrão $s_q=rs_p$, a fração limite de ESS
é $\sqrt{2r^2-1}/r^2$ (Exercício
:exref:`ex_mdl-bayesian-computation-weight-ess`). Essa curva vale $0.83$ em
$r=0.8$, atinge o máximo de $1$ quando $r=1$ e cai suavemente para $0.66$ em $r=2$ e
$0.46$ em $r=3$. Para $r\le1/\sqrt2$, contudo, ela colapsa abruptamente para zero
porque $\mathbb{E}_q[w^2]=\infty$. Uma proposta estreita demais falha de modo muito
mais catastrófico do que uma proposta larga demais.

<!--en:8647e334-->
Duas condições garantem que a identidade de importância da
:eqref:`eq_mdl-bayes-importance` seja válida: $q(\boldsymbol\theta)>0$ em todo ponto onde
$\widetilde p(\boldsymbol\theta)>0$, e $\mathbb{E}_q|wh|<\infty$. Para um
teorema central do limite e, consequentemente, barras de erro de ordem $O(1/\sqrt N)$, precisamos adicionalmente que
$\mathbb{E}_q[w^2]$ e $\mathbb{E}_q[w^2h^2]$ sejam finitos. Mesmo quando essas
condições valem, o ESS em amostra finita pode ser perigosamente otimista, como
ilustra a :numref:`fig_mdl-prob-bayes-importance`.

<!--en:351a090f-->
![Amostragem por importância de um alvo bimodal usando duas propostas diferentes; as hastes mostram os pesos normalizados de 24 sorteios. Esquerda: uma proposta estreita nunca visita a moda da direita, de modo que seus pesos parecem quase uniformes (ESS 23 de 24), embora sua estimativa esteja seriamente errada. Direita: uma proposta mais ampla cobre ambas as modas; seus pesos são menos uniformes (ESS 17 de 24), mas sua estimativa é muito mais acurada. O ESS mede a desigualdade dos pesos, e não se a proposta encontrou toda a massa a posteriori.](../img/mdl-prob-bayes-importance.svg)

<!--en:0936512a-->
### Propostas para a Distribuição a Posteriori Logística

<!--en:2fec1000-->
Como devemos escolher uma proposta para nossa distribuição a posteriori de regressão logística? Vamos
comparar duas gaussianas, a distribuição a priori com 20 000 sorteios e a aproximação de Laplace
com 5000 sorteios, registrando o ESS como fração dos sorteios, o maior
peso normalizado e o erro na média a posteriori estimada em relação à
referência em grade, medido em unidades de desvios padrão a posteriori.

<!--en:44f1d12f-->
Usar a distribuição a priori como proposta produz um ESS de apenas cerca de 4% dos
sorteios, pois a maioria das amostras a priori cai onde a verossimilhança é desprezível.
Direcionar a proposta para a distribuição a posteriori com a gaussiana de Laplace eleva o ESS
drasticamente: tipicamente de 80% a 90% dos sorteios são efetivos, embora uma
execução ocasional caia muito abaixo disso.
Ambas as propostas costumam estimar a média a posteriori a menos de alguns centésimos de
desvio padrão a posteriori da referência em grade, e raramente erram por mais de
$0.15$.

<!--en:0b19c230-->
Ainda assim, a proposta de Laplace esconde um defeito sutil que um valor impresso típico de ESS
jamais revela. Longe da origem, as caudas da distribuição a posteriori são governadas pela
distribuição a priori: ao longo de qualquer semirreta $\boldsymbol\theta=t\mathbf v$, a log-verossimilhança decai
no máximo linearmente com $t$ (Exercício
:exref:`ex_mdl-bayesian-computation-posterior-tails`), ao passo que a log-densidade a priori
decai quadraticamente como $-t^2/(2\tau^2)$. Consequentemente, para uma proposta gaussiana
$\mathcal N(\mathbf m,\mathbf S)$, a integral
$\mathbb{E}_q[w^2]=\int\widetilde p^2/q$ diverge sempre que algum autovalor de
$\mathbf S$ fica abaixo de $\tau^2/2=2$. Aqui, ambos os autovalores da covariância de
Laplace (aproximadamente $1.17$ e $0.05$) estão bem abaixo de $2$, de modo que os pesos de
importância têm variância infinita em *todas* as direções, e não apenas ao longo de um único
eixo estreito.

<!--en:d406ff38-->
Por que nossa execução de 5000 sorteios pareceu tão saudável? Porque a região onde os
pesos explodem fica a muitos desvios padrão de Laplace de distância, de modo que a maioria das execuções de
5000 sorteios nunca esbarra nela. Em algumas poucas execuções a cada cem, porém, um
único sorteio distante captura uma parcela enorme do peso total e o ESS
despenca. Uma única execução não consegue expor essa instabilidade; apenas execuções repetidas ou uma
análise de caudas conseguem. Duas correções simples restauram a variância finita dos pesos: substituir
a gaussiana por uma proposta $t$ de Student de caudas mais pesadas (Exercício
:exref:`ex_mdl-bayesian-computation-posterior-tails`), ou usar uma *mistura
defensiva* como
$q=0.9\,\mathcal N(\boldsymbol\theta_{\mathrm{MAP}},\mathbf H^{-1})+0.1\,\text{prior}$.
Como a densidade da mistura é sempre de pelo menos um décimo da densidade a priori,
todo peso fica limitado superiormente por dez vezes a verossimilhança, que nunca excede
$1$.

<!--en:5b7007f1-->
A amostragem por importância cancela a evidência desconhecida automaticamente, mas ainda
exige uma única proposta global $q$ que cubra toda a distribuição a posteriori. Em alta
dimensão, nenhuma distribuição global simples consegue fazer isso.

<!--en:7b8ebcaf-->
## Monte Carlo via Cadeias de Markov

<!--en:c12186a0-->
Em vez de buscar uma única proposta global que cubra toda a distribuição a
posteriori, podemos explorar o espaço de parâmetros por movimentos locais, projetando um
passeio aleatório que passe tempo em cada região na proporção de sua massa a
posteriori. Um passeio assim é uma *cadeia de Markov*: seu próximo estado depende apenas de seu
estado atual por meio de uma *regra de transição*
$T(\boldsymbol\theta'\mid\boldsymbol\theta)$, a probabilidade de ir de
$\boldsymbol\theta$ para $\boldsymbol\theta'$. Uma distribuição $\pi$ é
*estacionária* para a cadeia se sortear o estado atual de $\pi$ deixar o
próximo estado também distribuído segundo $\pi$:

<!--en:dbc86a4f-->
em que a soma torna-se uma integral para parâmetros contínuos. Nosso objetivo é
construir uma regra de transição simples cuja distribuição estacionária seja a
distribuição a posteriori.

<!--en:0c305597-->
### A Regra de Metropolis

<!--en:124a16e9-->
O algoritmo de Metropolis constrói essa cadeia a partir de qualquer proposta simétrica
$g(\boldsymbol\theta'\mid\boldsymbol\theta)=g(\boldsymbol\theta\mid\boldsymbol\theta')$,
como um passo gaussiano local
$\boldsymbol\theta'=\boldsymbol\theta+\mathbf L\boldsymbol\epsilon$. A partir do
estado atual $\boldsymbol\theta$, propomos um candidato
$\boldsymbol\theta'\sim g(\cdot\mid\boldsymbol\theta)$. Se o candidato tiver
densidade a posteriori maior ou igual,
$\widetilde p(\boldsymbol\theta')\ge\widetilde p(\boldsymbol\theta)$, sempre nos
movemos para $\boldsymbol\theta'$. Se ele descer em densidade, aceitamo-lo com
probabilidade $\widetilde p(\boldsymbol\theta')/\widetilde p(\boldsymbol\theta)$
e, caso contrário, permanecemos em $\boldsymbol\theta$. De modo crucial, uma proposta
rejeitada repete o estado atual, e essa repetição conta como o próximo estado da
cadeia (veja a :numref:`fig_mdl-prob-bayes-metropolis`).

<!--en:2429edc3-->
![Um passeio aleatório de Metropolis sobre curvas de nível da distribuição a posteriori. A partir do quadrado inicial, cada passo propõe um movimento local: movimentos ascendentes são sempre aceitos (trajetória), movimentos descendentes são aceitos probabilisticamente e propostas rejeitadas (cruzes) mantêm a cadeia no lugar por mais um passo. No longo prazo, a fração de tempo passada em qualquer região coincide com sua massa a posteriori.](../img/mdl-prob-bayes-metropolis.svg)

<!--en:13fe41c9-->
Hastings :cite:`Hastings.1970` generalizou a regra para propostas assimétricas ao
multiplicar a razão de densidades por um fator de correção,
$g(\boldsymbol\theta\mid\boldsymbol\theta')/g(\boldsymbol\theta'\mid\boldsymbol\theta)$,
que compensa qualquer viés direcional na proposta. Um candidato é então
aceito com probabilidade

<!--en:667a55e3-->
Movimentos em direção a estados que a proposta raramente visita são aceitos com mais facilidade e,
quando $g$ é simétrica, o fator de correção vale $1$. Mais uma vez, a
evidência desconhecida se cancela na razão dos valores de $\widetilde p$.

<!--en:ccde05db-->
A menor cadeia possível ilustra por que contabilizar as rejeições é essencial.
Considere dois estados com distribuição alvo $\pi=(\tfrac14,\tfrac34)$ e uma
proposta simétrica que sempre sugere o *outro* estado. A partir do estado $1$, a
razão do alvo é $3$, de modo que a cadeia sempre salta para o estado $2$. A partir do estado $2$,
a razão é $\tfrac13$, de modo que ela salta para o estado $1$ com probabilidade $\tfrac13$
e permanece no estado $2$ com probabilidade $\tfrac23$. Escrevendo a matriz de transição
com as linhas correspondendo ao estado atual, podemos verificar a estacionariedade diretamente:

<!--en:c4b83b45-->
Se descartássemos as rejeições e registrássemos apenas os movimentos aceitos, a sequência
simplesmente alternaria $2, 1, 2, 1$, produzindo $(\tfrac12,\tfrac12)$ em vez de
$(\tfrac14,\tfrac34)$. São justamente as visitas repetidas ao estado $2$ após
rejeições que dão ao estado $2$ o seu peso correto
(veja a :numref:`fig_mdl-prob-bayes-two-state`).

<!--en:bf95b399-->
![A cadeia de Metropolis de dois estados com alvo $\pi=(1/4,3/4)$. O fluxo de probabilidade do estado 1 para o estado 2 é $\frac14\cdot1$ e o fluxo de retorno é $\frac34\cdot\frac13$; ambos valem $1/4$, de modo que a ocupação $(1/4,3/4)$ é preservada a cada passo. O autolaço representa movimentos rejeitados a partir do estado 2; registrar apenas movimentos aceitos produziria $(1/2,1/2)$.](../img/mdl-prob-bayes-two-state.svg)

<!--en:73c56569-->
### Balanço Detalhado e Estacionariedade

<!--en:0b78695d-->
A :numref:`fig_mdl-prob-bayes-two-state` captura o mecanismo central por trás de
Metropolis–Hastings: em um passo, a massa de probabilidade que flui do estado $1$
para o estado $2$ é igual à massa de probabilidade que flui de volta, de modo que nenhum dos estados ganha
nem perde probabilidade. Quando esse equilíbrio entre pares vale para todo par de
estados, garante-se que a distribuição alvo é estacionária. Se você guardar
um único resultado teórico desta seção, que seja este.

<!--en:973278d7-->
**Proposição.** Se uma regra de transição satisfaz o *balanço detalhado*,

<!--en:7acaadf4-->
então $\pi$ é estacionária para a cadeia. Além disso, a cadeia de Metropolis–Hastings
satisfaz o balanço detalhado com $\pi\propto\widetilde p$.

<!--en:961c1997-->
**Demonstração.** Somar ambos os lados da :eqref:`eq_mdl-bayes-detailed-balance` sobre
$\boldsymbol\theta$ produz o lado esquerdo da
:eqref:`eq_mdl-bayes-stationary`, enquanto o lado direito simplifica-se para
$\pi(\boldsymbol\theta')\sum_{\boldsymbol\theta}T(\boldsymbol\theta\mid\boldsymbol\theta')=\pi(\boldsymbol\theta')$,
pois as probabilidades de transição a partir de $\boldsymbol\theta'$ somam $1$. Para
a segunda afirmação, o balanço detalhado é automático quando
$\boldsymbol\theta'=\boldsymbol\theta$. Quando
$\boldsymbol\theta'\ne\boldsymbol\theta$, um movimento ocorre se e somente se
$\boldsymbol\theta'$ for proposto e aceito, logo

<!--en:46fba1f1-->
que é visivelmente simétrico em $\boldsymbol\theta$ e $\boldsymbol\theta'$.
Como a constante normalizadora de $\pi$ se cancela dentro de $\alpha$, podemos
substituir $\pi$ por $\widetilde p$. $\blacksquare$

<!--en:efd6d385-->
O passo algébrico central consiste em passar $\pi g$ para dentro do mínimo, o que revela a
simetria imediatamente. Em um espaço de estados contínuo, a massa pontual dos movimentos
rejeitados exige um pouco mais de cuidado (Exercício
:exref:`ex_mdl-bayesian-computation-mh-acceptance`).

<!--en:17537c07-->
A estacionariedade por si só não garante que uma cadeia convirja para $\pi$ a partir de um
ponto inicial arbitrário. A cadeia também precisa conseguir alcançar toda região de
massa a posteriori positiva e não pode ciclar deterministicamente entre
regiões. Sob essas duas condições brandas, a fração de tempo de longo prazo que a
cadeia passa em qualquer região converge para sua probabilidade a posteriori.

<!--en:d23f8352-->
Implementar o algoritmo de Metropolis leva apenas poucas linhas. Abaixo, moldamos a proposta
gaussiana usando o fator de Cholesky da covariância de Laplace,
$\mathbf L\mathbf L^\top=\mathbf H^{-1}$.

<!--en:3f21c814-->
Iniciamos quatro cadeias independentes de 12 000 passos cada uma a partir de pontos
iniciais sobredispersos, espalhados duas vezes mais que a gaussiana de Laplace,
$\boldsymbol\theta_{\mathrm{MAP}}+2\mathbf L\boldsymbol\epsilon$, propondo
passos de tamanho $1.1\,\mathbf L\boldsymbol\epsilon$. Como os primeiros estados ainda
guardam memória de onde cada cadeia começou, descartamos as primeiras 2000 iterações de cada
cadeia, o período de *aquecimento*, antes de calcular médias.

<!--en:6caf92ff-->
Aproximadamente metade de todas as propostas é aceita em cada cadeia. Lembre-se de que
a regra de aceitação de Metropolis, e não a proposta gaussiana, é o que determina a
distribuição estacionária; assim, uma proposta mal calibrada desaceleraria a cadeia
sem introduzir viés.

<!--en:b096b003-->
### Diagnósticos de Mistura para Cadeias de Markov

<!--en:c308e2ac-->
Diferentemente de amostras independentes, estados consecutivos em uma cadeia de Markov são
correlacionados, e toda cadeia começa onde a inicializamos. Antes de confiar em
qualquer média calculada a partir de uma cadeia, fazemos três perguntas de diagnóstico e respondemos
a cada uma com uma métrica concreta.

<!--en:fda0e09e-->
*As cadeias já esqueceram seus pontos iniciais e convergiram para a mesma
distribuição?* Visualmente, um gráfico de trajetória de cada cadeia expõe travamentos ou deriva,
enquanto $\widehat R$ quantifica a discordância entre cadeias. Dadas múltiplas cadeias
com $N$ estados cada uma, sejam $W$ a variância média dentro de cada cadeia e $B$
igual a $N$ vezes a variância das médias das cadeias. Então

<!--en:69baab83-->
O numerador estima a variância total a posteriori e tende a superestimá-la
enquanto as cadeias permanecem separadas, ao passo que $W$ a subestima enquanto cada
cadeia explorou apenas um pedaço da distribuição a posteriori. Assim, $\widehat R$ compara
duas estimativas de variância e aproxima-se de $1$ conforme as cadeias se misturam. Na
prática, calculamos o **$\widehat R$ dividido** partindo primeiro cada cadeia ao
meio, de modo que até mesmo uma única cadeia em deriva apareça como duas cadeias
discordantes. Ficar a menos de $0.01$ de $1$ é necessário antes de confiar na saída,
embora nunca seja suficiente por si só: cadeias que deixam todas escapar uma mesma moda distante
concordarão tranquilamente umas com as outras.

<!--en:6f702770-->
*A quantos sorteios independentes esses estados correlacionados realmente equivalem?* Seja
$\rho_k$ a autocorrelação entre estados separados por $k$ passos. O tempo integrado
de autocorrelação $\kappa=1+2\sum_{k\ge1}\rho_k$ conta quantos passos da
cadeia carregam a mesma informação que um único sorteio independente. Consequentemente,
$c$ cadeias de $N$ estados cada uma produzem um tamanho efetivo de amostra
$N_{\mathrm{eff}}=cN/\kappa$, com o mesmo significado e símbolo usados na
amostragem por importância.

<!--en:a3055de2-->
O modelo mais simples de correlação serial é o processo autorregressivo de primeira
ordem, AR(1), dado por $x_t=\phi x_{t-1}+\varepsilon_t$ com ruído independente
$\varepsilon_t$ e $|\phi|<1$: a cada passo a cadeia retém uma fração
$\phi$ de seu valor anterior. Sua autocorrelação de defasagem $k$ é $\rho_k=\phi^k$,
o que fornece

<!--en:528dfd5e-->
Em $\phi=0.9$, obtemos $\kappa=19$, o que significa que 10 000 estados valem apenas cerca de
530 sorteios independentes; em $\phi=0.99$, $\kappa=199$, restando mal 50
sorteios independentes.

<!--en:e8f26ee2-->
Como autocorrelações estimadas em defasagens muito grandes são dominadas por ruído,
nossa implementação agrupa-as em pares consecutivos $\rho_{2k}+\rho_{2k+1}$
e trunca a soma no primeiro par negativo. Pacotes de inferência de produção
refinam ainda mais ambos os diagnósticos, usando $\widehat R$ normalizado por postos e
tamanhos efetivos de amostra separados para o corpo central e para as caudas da distribuição.

<!--en:96064404-->
*Quão acurada é nossa média a posteriori estimada?* Pelo teorema central do limite
para cadeias de Markov, o **erro padrão de Monte Carlo** (MCSE) de uma média a
posteriori estimada é o desvio padrão a posteriori dividido por
$\sqrt{N_{\mathrm{eff}}}$.

<!--en:e6ba25a8-->
Vamos pôr esses diagnósticos à prova. Se nossa barra de erro estiver calibrada, a
média de MCMC das quatro cadeias deve ficar a cerca de um MCSE da média exata
em grade. Verificamos também quão perto o tempo de autocorrelação medido $\kappa$
da inclinação acompanha a fórmula AR(1) avaliada na autocorrelação de defasagem 1,
$\rho_1$.

<!--en:caddfb1c-->
Um gráfico de trajetória das primeiras 600 iterações pós-aquecimento para a inclinação completa
nossas verificações diagnósticas.

<!--en:f9785364-->
Os diagnósticos mostram bom comportamento: o $\widehat R$ dividido fica a menos de $0.01$ de $1$, e
os quatro gráficos de trajetória se entrelaçam de perto. O ESS vale cerca de um décimo dos
40 000 estados mantidos, fornecendo $\kappa\approx10$, bem alinhado com a previsão
AR(1) obtida a partir da autocorrelação de defasagem 1, $\rho_1\approx0.8$. O mais reconfortante
é que a média de MCMC difere da média exata em grade em cerca de um MCSE, confirmando
que nossa estimativa de incerteza reflete de fato o verdadeiro erro de estimação.

<!--en:6954678e-->
### Escala da Proposta e Falhas de Mistura

<!--en:9760e788-->
A taxa de aceitação é o número mais fácil de imprimir em uma execução de Metropolis, mas
sozinha ela diz muito pouco. Vamos reexecutar as quatro cadeias ajustando a
escala da proposta para $0.05$ e para $10$, em vez de $1.1$. Antes de olhar para
os números, faça uma pausa e tente adivinhar qual dos dois extremos produz menos sorteios
efetivos.

<!--en:29da28e0-->
Com passos minúsculos (escala $0.05$), cerca de 97% das propostas são aceitas, mas
$\widehat R$ sobe bem acima de $1.01$ e 40 000 iterações rendem apenas algumas
dezenas de sorteios efetivos porque cada passo quase não sai do lugar. Com passos enormes (escala
$10$), apenas cerca de 2% das propostas são aceitas e a cadeia fica presa
repetindo estados por longos trechos, embora ainda alcance algumas centenas de
sorteios efetivos. O tamanho de passo ótimo situa-se confortavelmente entre esses dois
extremos (Exercício :exref:`ex_mdl-bayesian-computation-proposal-scale`). De forma mais
fundamental, um passeio aleatório cego sobe em densidade apenas por sorte, ao passo que uma
proposta guiada pelo gradiente de $\log\widetilde p$ deriva encosta acima por construção.
Esses movimentos informados pelo gradiente surgem da dinâmica de Langevin
(veja a :numref:`sec_mdl-langevin-sampling`), e sua versão ajustada por Metropolis é
desenvolvida no Exercício :exref:`ex_mdl-bayesian-computation-mala`.

<!--en:90c551e8-->
## Inferência Variacional

<!--en:c92e716d-->
Métodos de amostragem estimam cada esperança a posteriori do zero e carregam sempre
ruído de Monte Carlo. A *inferência variacional* segue um caminho fundamentalmente
distinto, transformando integração em otimização. Escolhemos uma família tratável de
distribuições $q_\psi$ indexada por parâmetros variacionais $\psi$, otimizamos
$\psi$ para que $q_\psi$ aproxime a distribuição a posteriori tão bem quanto possível e,
em seguida, calculamos esperanças sob $q_\psi$ seja em forma fechada, seja por amostragem
independente rápida.

<!--en:64feb52c-->
### O Limite Inferior da Evidência

<!--en:daa3fcfc-->
Para otimizar $q_\psi$, precisamos de uma função objetivo que meça a proximidade até a
distribuição a posteriori sem exigir a constante normalizadora desconhecida $p(\mathcal D)$.
Felizmente, já deduzimos uma função objetivo assim na
:numref:`sec_mdl-latent-em-elbo`, em que uma distribuição aproximadora $q$ sobre uma
variável latente forneceu um limite inferior para a log-evidência cuja folga era uma divergência
KL. Tratar o vetor de parâmetros
$\boldsymbol\theta$ como a variável latente e o conjunto de dados $\mathcal D$ como a
observação produz exatamente a mesma identidade:

<!--en:b34126f5-->
Como a divergência KL é sempre não negativa, $\mathcal L(\psi)$ é o
**limite inferior da evidência** (ELBO) de $q_\psi$,

<!--en:0bd810cb-->
Como os dois termos no lado direito da
:eqref:`eq_mdl-bayes-elbo-gap` somam a constante fixa $\log p(\mathcal D)$,
cada aumento unitário em $\mathcal L(\psi)$ diminui
$D_{\textrm{KL}}(q_\psi\,\|\,p(\cdot\mid\mathcal D))$ em exatamente uma unidade.
Maximizar o ELBO em relação a $\psi$ equivale, portanto, a minimizar a divergência
KL, com a evidência desconhecida cancelando-se como uma constante aditiva.
Cada termo dentro da esperança pode ser avaliado ponto a ponto, e a
própria esperança pode ser estimada facilmente usando sorteios de $q_\psi$.

<!--en:ecfac8d0-->
### A Direção da Divergência KL

<!--en:4f863e79-->
Observe a ordem dos argumentos na :eqref:`eq_mdl-bayes-elbo-gap`: a inferência
variacional minimiza $D_{\textrm{KL}}(q\|p)=\int q\log(q/p)$, a divergência KL
*reversa*, com $q$ na primeira posição. Como seu integrando explode onde quer que
$q>0$ enquanto $p\approx0$, a KL reversa penaliza fortemente $q$ por colocar massa
onde a distribuição a posteriori não tem nenhuma. Como resultado, $q$ se retrai das regiões de baixa
densidade e tende a concentrar-se em uma única moda: a KL reversa tem comportamento de *busca de moda*. Em
contrapartida, a divergência *direta* $D_{\textrm{KL}}(p\|q)=\int p\log(p/q)$
penaliza regiões onde $p>0$ e $q\approx0$, forçando $q$ a estender-se sobre
toda a massa da distribuição a posteriori: a KL direta tem comportamento de *cobertura de massa*. Para uma família
gaussiana, minimizar a KL direta simplesmente iguala a média e a
covariância exatas da distribuição a posteriori, mas calculá-la exige esperanças sob a distribuição a
posteriori intratável $p$, ao passo que a KL reversa precisa apenas de esperanças sob $q$.
A :numref:`fig_mdl-prob-bayes-kl-modes` contrasta os dois comportamentos em um alvo
bimodal.

<!--en:c14a657c-->
![A direção da divergência KL determina como uma aproximação excessivamente simples falha. Em um alvo bimodal, a gaussiana de KL reversa encontrada pela inferência variacional concentra-se em uma única moda e subestima a incerteza, enquanto a gaussiana de KL direta cobre ambas as modas e posiciona seu pico no vale de baixa densidade entre elas.](../img/mdl-prob-bayes-kl-modes.svg)

<!--en:7c40c745-->
### Um Ajuste Gaussiano de Campo Médio

<!--en:67e31f22-->
A família variacional mais simples é a gaussiana de *campo médio*
$q=\mathcal N(\mathbf m,\operatorname{diag}(\mathbf s^2))$, que modela os
parâmetros como independentes. Para calcular os gradientes do ELBO em relação a
$\mathbf m$ e $\log\mathbf s$, reparametrizamos um sorteio como
$\boldsymbol\theta=\mathbf m+\mathbf s\odot\boldsymbol\epsilon$ com
$\boldsymbol\epsilon\sim\mathcal N(\mathbf 0,\mathbf I)$. Como a distribuição do
ruído não depende dos parâmetros variacionais, podemos passar o
gradiente para dentro da esperança
(veja a :numref:`subsec_mdl-stochastic-gradient-estimators`). A entropia
$-\mathbb{E}_q[\log q]$ vale $\sum_j\log s_j$ a menos de uma constante aditiva,
fornecendo as fórmulas de gradiente não viesadas

<!--en:382bc2fe-->
em que $\mathbf 1$ provém da diferenciação da entropia $\sum_j\log s_j$ em
relação a $\log\mathbf s$. O primeiro gradiente desloca a média encosta acima em
média; o segundo expande $q$ até que a força expansiva da entropia equilibre a
curvatura descendente da distribuição a posteriori. Antes de executar o otimizador em nossa distribuição a
posteriori logística, podemos prever o que acontecerá resolvendo exatamente o caso de um alvo
gaussiano.

<!--en:14adc6fc-->
**Proposição.** Para um alvo gaussiano
$p=\mathcal N(\boldsymbol\mu,\boldsymbol\Lambda^{-1})$ com matriz de precisão
$\boldsymbol\Lambda$, a gaussiana de campo médio que minimiza
$D_{\textrm{KL}}(q\|p)$ tem média $\boldsymbol\mu$ e variâncias
$s_j^2=1/\Lambda_{jj}$, as variâncias *condicionais* do alvo. Em duas
dimensões com correlação $\rho$, cada $s_j$ vale $\sqrt{1-\rho^2}$ vezes o
desvio padrão marginal verdadeiro.

<!--en:8f33faeb-->
**Demonstração.** Descartando constantes independentes de $q$,
$D_{\textrm{KL}}(q\|p)=-\sum_j\log s_j+\tfrac12\mathbb{E}_q[(\boldsymbol\theta-\boldsymbol\mu)^\top\boldsymbol\Lambda(\boldsymbol\theta-\boldsymbol\mu)]$.
Como as coordenadas são independentes sob $q$ com médias $m_j$ e
variâncias $s_j^2$, todos os termos cruzados nas flutuações se anulam em esperança,
restando
$\sum_j\Lambda_{jj}s_j^2+(\mathbf m-\boldsymbol\mu)^\top\boldsymbol\Lambda(\mathbf m-\boldsymbol\mu)$.
Como $\boldsymbol\Lambda$ é definida positiva, a forma quadrática em $\mathbf m$
é minimizada em $\mathbf m=\boldsymbol\mu$. Igualar a zero a derivada em relação
a $s_j$, $-1/s_j+\Lambda_{jj}s_j=0$, fornece $s_j^2=1/\Lambda_{jj}$.
Para $d=2$, inverter a matriz de covariância de dimensão $2\times2$ resulta em
$1/\Lambda_{jj}=\sigma_j^2(1-\rho^2)$, em que $\sigma_j$ é o desvio
padrão marginal. $\blacksquare$

<!--en:863a0819-->
Uma gaussiana diagonal não consegue girar seus eixos para alinhar-se com uma distribuição a
posteriori correlacionada e, sob a KL reversa, paga uma penalidade severa por invadir
cantos de baixa densidade. Por isso, ela se contrai até a largura de uma fatia condicional
através da distribuição a posteriori, em vez de cobrir toda a largura marginal
(veja a :numref:`fig_mdl-prob-bayes-mean-field`). Observe que essa contração é
especificamente consequência de combinar uma família fatorada com a KL reversa: uma
gaussiana de covariância completa ajustada pela mesmíssima função objetivo ELBO a um alvo
gaussiano recupera-o sem erro. Em nosso exemplo de regressão logística,
$\rho=-0.86$, de modo que a proposição prevê desvios padrão de campo médio
de aproximadamente $\sqrt{1-0.86^2}=0.51$ vezes os desvios padrão marginais
verdadeiros, cerca da metade da largura.

<!--en:6e36d1c7-->
![Gaussianas diagonais ajustadas a uma distribuição a posteriori gaussiana correlacionada com desvios padrão $(1,0.5)$ e correlação $\rho=-0.85$, exibidas como elipses de 2 desvios padrão. Como uma família fatorada não pode inclinar-se, a KL reversa (laranja) contrai-se até a largura condicional, $\sqrt{1-\rho^2}\approx0.53$ vezes o desvio padrão marginal, ao passo que a KL direta (verde) preserva a largura marginal invadindo regiões de baixa densidade.](../img/mdl-prob-bayes-mean-field.svg)

<!--en:dc890e46-->
Vamos verificar essa previsão numericamente. Inicializamos na aproximação de
Laplace e executamos 3000 iterações de subida de gradiente estocástica usando a
:eqref:`eq_mdl-bayes-vi-gradients`, com 256 sorteios reparametrizados por passo e
uma taxa de aprendizado decaindo como $1/\sqrt t$. Tirar a média das 1000 iteradas finais
suaviza o ruído de otimização, permitindo comparar os desvios padrão
ajustados diretamente com a previsão da proposição usando a correlação $\rho$ obtida na
grade.

<!--en:d364ff39-->
A média de campo médio fica a cerca de um décimo de desvio padrão a posteriori
da média em grade, enquanto seus desvios padrão encolhem para cerca de metade das
larguras verdadeiras, coincidindo com nossas previsões analíticas ($0.54$ e $0.25$) a menos
de $2\%$. O otimizador convergiu de forma limpa, portanto a discrepância restante
vem inteiramente da família variacional restritiva. Famílias mais expressivas, como
gaussianas de covariância completa, misturas ou fluxos normalizadores, fecham essa lacuna a
um custo computacional maior. Tenha em mente que um ELBO convergido confirma apenas que
a otimização terminou *dentro da família escolhida*; por si só, ele jamais
certifica que a família realmente se ajusta bem à distribuição a posteriori.

<!--en:d6c685d9-->
## Comparação dos Métodos

<!--en:b6570dc9-->
Temos agora quatro aproximações distintas para exatamente a mesma distribuição a posteriori. Um único gráfico reúne todas lado a lado sobre a densidade marginal da inclinação $\theta_1$: a curva exata em grade, as gaussianas de Laplace e de campo médio e um histograma das amostras de Metropolis.

<!--en:9720b015-->
O histograma de Metropolis acompanha fielmente a distribuição a posteriori exata, incluindo sua assimetria. A curva de Laplace fica centrada na moda, à esquerda da média verdadeira, e é ligeiramente estreita demais. A gaussiana de campo médio tem cerca de metade da largura da marginal exata e, por construção, reporta correlação zero contra o valor verdadeiro $\rho=-0.86$.

<!--en:6d216921-->
| Método | Representação | Diagnóstico principal | Falha característica |

<!--en:7df88fb5-->
| Grade | pontos ponderados em uma malha | massa na borda da grade | custo $m^d$ em dimensão $d$ |

<!--en:0a3449ff-->
| Laplace | uma gaussiana na moda | comparação com amostras | assimetria, caudas, fronteiras, outras modas |

<!--en:ae394a3e-->
| Amostragem por rejeição | sorteios exatos independentes | taxa de aceitação | taxa cai como $n^{-d/2}$; exige uma cota $M$ |

<!--en:608328f8-->
| Amostragem por importância | sorteios ponderados independentes | ESS dos pesos, maior peso, reexecuções | proposta de cauda leve ou mal posicionada |

<!--en:4bcf8211-->
| MCMC | sorteios correlacionados da distribuição a posteriori | traços, $\widehat R$ dividido, ESS, MCSE | mistura lenta, modas não visitadas |

<!--en:d64da247-->
| Inferência variacional | membro otimizado de uma família | comparação com amostras | família estreita demais; $q$ fatorada confiante demais |

<!--en:9ca29cf6-->
A qual método você deve recorrer na prática? Com apenas um punhado de parâmetros, use uma grade. Para uma distribuição a posteriori suave e unimodal, a aproximação de Laplace fornece uma primeira resposta rápida e uma boa proposta inicial. Quando uma esperança exige uma barra de erro confiável, recorra ao MCMC acompanhado de seus três diagnósticos. A inferência variacional se destaca quando a aproximação da distribuição a posteriori precisa ficar dentro de um laço maior de otimização, desde que você se lembre de que famílias fatoradas subestimam a incerteza. Como nenhuma das duas aproximações gaussianas fornece uma verificação própria de acurácia, ambas devem ser validadas contra um amostrador sempre que viável.

<!--en:0793fe94-->
Vale ser franco quanto à escala: nenhum desses quatro métodos escala bem para a distribuição a posteriori completa dos parâmetros de uma grande rede neural. Os pesos de importância colapsam conforme a dimensão cresce, o MCMC de passeio aleatório precisa de progressivamente mais passos por sorteio independente, a hessiana completa tem $d^2$ elementos e a aproximação $q$ de campo médio subestima a incerteza pelo fator de correlação que acabamos de deduzir. Pior ainda, as simetrias arquiteturais de uma rede neural duplicam cada moda a posteriori para cada permutação e inversão de sinal de suas unidades ocultas (Exercício :exref:`ex_mdl-bayesian-computation-two-modes`).

<!--en:2a594ba3-->
Para redes grandes, a resposta mais amplamente usada para a pergunta que abriu esta seção é mais simples do que qualquer um dos quatro métodos. Treinamos a mesma rede várias vezes a partir de diferentes inicializações aleatórias e calculamos a média das probabilidades previstas. Um tal *conjunto profundo* (deep ensemble) :cite:`Lakshminarayanan.Pritzel.Blundell.2017` é uma estimativa bruta de Monte Carlo da distribuição preditiva a posteriori :eqref:`eq_mdl-bayes-predictive`, na qual um punhado de redes treinadas de forma independente faz o papel de sorteios a posteriori. Cada execução estaciona em uma moda diferente, de modo que a média abrange várias modas, algo que um único ajuste de Laplace ou de campo médio não consegue fazer. Onde os membros discordam, tipicamente longe dos dados de treinamento, a previsão média torna-se menos confiante. Os membros não são amostras da distribuição a posteriori, contudo, e nada garante que devam receber pesos iguais. Seus erros também são correlacionados, de modo que adicionar membros ajuda apenas até certo ponto: com correlação par a par $\rho$, a variância da média nunca cai abaixo da fração $\rho$ da variância de um único membro (Exercício :exref:`ex_mdl-random-variables-using-textrmvar-x-y` na :numref:`sec_mdl-joint-distributions`).

<!--en:b69318d0-->
As ideias centrais desta seção, ainda assim, reaparecem por todo o aprendizado profundo sempre que uma distribuição é conhecida apenas a menos de uma constante normalizadora. O limite inferior da evidência treina autoencoders variacionais :cite:`Kingma.Welling.2014` (:numref:`sec_diffusion-latent`), nos quais uma rede codificadora produz $q$, bem como modelos de difusão discretos (:numref:`sec_diffusion-discrete`). Os pesos de importância e o tamanho efetivo de amostra permitem que métodos de gradiente de política reutilizem trajetórias passadas (:numref:`sec_ppo`). E propostas guiadas por gradiente, desprovidas de sua etapa de aceitação–rejeição, tornam-se os amostradores de Langevin que alimentam modelos generativos baseados em escore (:numref:`sec_diffusion-denoising`). Por fim, todo método de amostragem retorna uma média empírica sobre um número finito de sorteios; a próxima seção investiga quão fortemente tais médias de amostras finitas se concentram em torno de suas esperanças quando os sorteios são independentes.

<!--en:30ac03ff-->
## Resumo

<!--en:8a485d4e-->
Treinar um modelo até obter um único vetor de parâmetros trata essa estimativa pontual como se fosse conhecida com certeza. Longe dos dados de treinamento, vetores de parâmetros plausíveis podem discordar por ordens de grandeza, e calcular a média sobre eles na preditiva a posteriori pode deslocar probabilidades de eventos raros por um fator de várias unidades. Calcular essa média exige integrar em relação a uma distribuição a posteriori conhecida apenas a menos de sua constante normalizadora. Todos os quatro métodos desta seção contornam a constante desconhecida trabalhando apenas com razões ou diferenças em que ela se cancela: curvatura local na moda (Laplace), razões de densidades $\widetilde p/q$ (amostragem por rejeição e por importância), razões de aceitação $\widetilde p(\boldsymbol\theta')/\widetilde p(\boldsymbol\theta)$ (Metropolis–Hastings) e um objetivo de otimização que difere da divergência KL reversa por uma constante (inferência variacional). Os amostradores trazem diagnósticos embutidos (ESS dos pesos para amostragem por importância, além de $\widehat R$ dividido, tempo de autocorrelação $\kappa$ e MCSE para MCMC), ao passo que aproximações gaussianas precisam ser verificadas contra amostras. Embora a inferência bayesiana completa permaneça intratável para grandes redes neurais, o limite inferior da evidência, os pesos de importância e a dinâmica de Langevin retornam ao longo do livro sempre que trabalhamos com distribuições não normalizadas.

<!--en:2294243a-->
## Exercícios

<!--en:5840c830-->
1. **Aceitação de Metropolis–Hastings.** A probabilidade de aceitação
   :eqref:`eq_mdl-bayes-mh` transforma qualquer proposta em uma cadeia que tem como alvo a
   distribuição a posteriori.
    1. Em um espaço de estados contínuo, o kernel de transição tem uma parte com densidade
       $g(\boldsymbol\theta'\mid\boldsymbol\theta)\alpha(\boldsymbol\theta,\boldsymbol\theta')$
       e um átomo no estado corrente $\boldsymbol\theta$ com massa
       $r(\boldsymbol\theta)=1-\int g(\boldsymbol\theta'\mid\boldsymbol\theta)\alpha(\boldsymbol\theta,\boldsymbol\theta')\,d\boldsymbol\theta'$,
       a probabilidade de uma rejeição. Mostre que a distribuição a posteriori é
       estacionária, levando o átomo em consideração. *Dica:* o átomo contribui com
       $\pi(\boldsymbol\theta')r(\boldsymbol\theta')$ para a densidade em
       $\boldsymbol\theta'$ após um passo.
    1. Um amostrador de independência propõe $\boldsymbol\theta'\sim q$
       independentemente do estado corrente. Mostre que sua probabilidade de aceitação
       é $\min(1,w(\boldsymbol\theta')/w(\boldsymbol\theta))$, com o
       peso de importância $w$ da :eqref:`eq_mdl-bayes-importance`. O que
       a cadeia faz depois de atingir um estado cujo peso é muito maior do que
       os pesos de propostas típicas?
    1. A regra de Barker aceita uma proposta simétrica com probabilidade
       $\widetilde p(\boldsymbol\theta')/(\widetilde
       p(\boldsymbol\theta)+\widetilde p(\boldsymbol\theta'))$. Mostre que ela
       satisfaz o balanço detalhado. Escreva sua matriz de transição para a
       cadeia de dois estados do texto e mostre que a cadeia de Metropolis se move
       com mais frequência a partir de ambos os estados. Para uma cadeia de dois estados, a autocorrelação
       de qualquer função do estado é $\rho_k=\lambda^k$, em que $\lambda$ é
       o segundo autovalor da matriz de transição. Calcule $\lambda$ e
       $\kappa=(1+\lambda)/(1-\lambda)$ para ambas as regras. Qual delas produz o menor
       erro de Monte Carlo para o mesmo número de passos? *Dica:* Barker fornece
       os elementos fora da diagonal $3/4$ e $1/4$, contra $1$ e
       $1/3$ de Metropolis.
   :exlabel:`ex_mdl-bayesian-computation-mh-acceptance`

<!--en:dbfc9132-->
1. [code] **Escala da proposta.** A função `run_chains` multiplica o
   fator de Cholesky de `laplace_cov` por uma escala, igual a $1.1$ no texto.
    1. Varra a escala sobre $\{0.05,0.2,0.5,1.1,1.7,2.4,3,10\}$, mantendo os
       12 000 passos por cadeia e o aquecimento. Para cada valor, registre a
       taxa de aceitação, o $\widehat R$ dividido e o menor ESS de
       `chain_ess` dividido pelas $48{,}000$ avaliações da log-conjunta das quatro
       cadeias. Trace o gráfico do ESS por avaliação contra a taxa de aceitação. Em
       qual intervalo de taxas de aceitação o ESS por avaliação permanece
       dentro de um fator de dois de seu máximo?
    1. Para um alvo gaussiano padrão $d$-dimensional e a proposta
       $\mathcal N(\boldsymbol\theta,(\ell^2/d)\mathbf I)$,
       :citet:`Roberts.Gelman.Gilks.1997` mostram que, quando $d\to\infty$, a
       eficiência é máxima em $\ell\approx2.38$, ponto em que a taxa de aceitação
       é de cerca de $0.234$. A distribuição a posteriori logística está próxima de sua aproximação
       de Laplace, de modo que o fator de Cholesky a torna aproximadamente padrão. Qual
       escala esse resultado sugere para $d=2$? Como a melhor escala de
       sua varredura e sua taxa de aceitação se comparam a isso?
    1. Quais dos diagnósticos do texto sinalizam problema na execução com escala $0.05$?
       A taxa de aceitação é um deles? Quão distante está a média a posteriori dessa execução
       em relação à média em grade, em unidades de seu próprio MCSE?
   :exlabel:`ex_mdl-bayesian-computation-proposal-scale`

<!--en:b3a197bb-->
1. **Laplace e parametrização.** Uma moeda apresenta 9 caras e 4 coroas. Sob
   uma distribuição a priori uniforme, a distribuição a posteriori de sua probabilidade de cara $\theta$ é
   $\mathrm{Beta}(10,5)$, com média $2/3$, desvio padrão $0.118$ e
   intervalo central de $95\%$ igual a $[0.419,0.872]$.
    1. A aproximação de Laplace :eqref:`eq_mdl-bayes-laplace` no
       parâmetro $\theta$ tem média $9/13$ e desvio padrão $0.128$,
       conforme calculado no texto. Forneça seu intervalo central de $95\%$ e a
       probabilidade que ela atribui fora de $[0,1]$.
    1. Na log-chance $\eta=\log(\theta/(1-\theta))$, a densidade a posteriori
       é proporcional a
       $\operatorname{sigmoid}(\eta)^{10}(1-\operatorname{sigmoid}(\eta))^5$,
       pois o jacobiano $d\theta/d\eta=\theta(1-\theta)$ adiciona uma contagem a
       cada lado. Mostre que sua moda é $\eta=\log2$, calcule a curvatura da
       log-densidade nesse ponto e mapeie o intervalo central de $95\%$ da
       aproximação de Laplace de volta para $\theta$.
    1. Qual das duas aproximações está mais próxima da distribuição a posteriori exata?
       Por que a aproximação de Laplace depende da parametrização,
       enquanto a probabilidade a posteriori exata de um evento como
       $\theta>1/2$ não depende?
   :exlabel:`ex_mdl-bayesian-computation-laplace-parameterization`

<!--en:66c19aae-->
1. [code] **Previsões moderadas.** ● Sob a aproximação de Laplace
   :eqref:`eq_mdl-bayes-laplace`, o logit
   $a=\mathbf z_\star^\top\boldsymbol\theta$ em uma entrada de teste com
   $\mathbf z_\star=(1,x_\star)^\top$ é gaussiano com média
   $\mu_a=\mathbf z_\star^\top\boldsymbol\theta_{\mathrm{MAP}}$ e variância
   $s_a^2=\mathbf z_\star^\top\mathbf H^{-1}\mathbf z_\star$. A aproximação probit
   $\operatorname{sigmoid}(a)\approx\Phi(\lambda a)$ com
   $\lambda^2=\pi/8$, em que $\Phi$ é a função de distribuição acumulada normal padrão, transforma a
   integral preditiva :eqref:`eq_mdl-bayes-predictive` em uma forma fechada
   :cite:`MacKay.1992`.
    1. Mostre que
       $\mathbb{E}[\Phi(\lambda a)]=\Phi\bigl(\lambda\mu_a/\sqrt{1+\lambda^2s_a^2}\bigr)$
       para $a\sim\mathcal N(\mu_a,s_a^2)$. *Dica:* escreva $\Phi(\lambda a)$ como
       $P(U\le\lambda a)$ para uma variável normal padrão independente $U$. Conclua
       que a previsão moderada
       $\operatorname{sigmoid}\bigl(\mu_a/\sqrt{1+\pi s_a^2/8}\bigr)$ situa-se
       entre $\operatorname{sigmoid}(\mu_a)$ e $1/2$.
    1. Calcule as previsões moderadas em $x_\star\in\{-3,2,7\}$ a partir de
       `theta_map` e `laplace_cov`, e compare-as com os valores plug-in e
       preditivos a posteriori impressos por sua execução.
    1. Calcule três quantidades nas mesmas entradas: a previsão plug-in
       $\operatorname{sigmoid}(\mathbf z_\star^\top\boldsymbol\theta_{\mathrm{MAP}})$,
       a previsão na média a posteriori
       $\operatorname{sigmoid}(\mathbf z_\star^\top\mathbb{E}[\boldsymbol\theta\mid\mathcal D])$
       e a preditiva a posteriori
       $\mathbb{E}[\operatorname{sigmoid}(\mathbf z_\star^\top\boldsymbol\theta)\mid\mathcal D]$.
       Qual das duas etapas, da moda para a média e da média na entrada para a média preditiva,
       afasta a previsão de $1/2$, e qual a aproxima dele? Por que
       ambas as etapas são pequenas em $x_\star=2$, mas não em $x_\star=-3$ ou
       $x_\star=7$?
       O que isso implica para o uso da aproximação de Laplace na moderação
       de previsões excessivamente confiantes?
   :exlabel:`ex_mdl-bayesian-computation-moderated-predictions`

<!--en:c3417d5d-->
1. [code] **Prevendo o ESS dos pesos.** ● Pela proposição do texto,
   $N_{\mathrm{eff}}/N$ aproxima-se de $(\mathbb{E}_q[w])^2/\mathbb{E}_q[w^2]$ à medida que
   o número $N$ de sorteios cresce.
    1. Sejam o alvo normalizado $\mathcal N(\mu,s_p^2)$ e a proposta
       $\mathcal N(\nu,s_q^2)$ em uma dimensão, e seja $r=s_q/s_p$. Mostre
       que, para $s_q^2>s_p^2/2$,

       $$\frac{\mathbb{E}_q[w^2]}{(\mathbb{E}_q[w])^2}=\frac{r^2}{\sqrt{2r^2-1}}\exp\!\left(\frac{(\mu-\nu)^2}{2s_q^2-s_p^2}\right),$$

       e que a razão é infinita para $s_q^2\le s_p^2/2$. Qual valor de $r$
       minimiza a razão quando $\mu=\nu$?
    1. Aproxime a distribuição a posteriori por gaussianas independentes com as médias
       e os desvios padrão da grade, ignorando a correlação, de modo que a razão
       se fatore sobre as coordenadas. Preveja o ESS dos 20 000
       sorteios com proposta a priori e compare-o com o valor impresso. Repita para
       as propostas a priori com $\tau=0.5$ e $\tau=10$: defina `prior_var`
       $=\tau^2$ na célula do modelo, reexecute as células até a célula de importância
       e compare previsão e medição. Qual fator da
       fórmula torna uma distribuição a priori estreita uma proposta ruim, e qual torna uma distribuição a priori larga
       uma proposta ruim?
    1. Sob a mesma aproximação, para quais coordenadas de sua execução a
       proposta $\mathcal N(\boldsymbol\theta_{\mathrm{MAP}},0.3\,\mathbf I)$
       tem variância infinita dos pesos? Execute-a dez vezes com 5000 sorteios e
       registre o ESS, o maior peso normalizado e a média a posteriori
       estimada. Por que uma execução cuja estimativa parece plausível não mostra
       que a proposta seja adequada?
    1. A amostragem por rejeição a partir da distribuição a priori mantém um sorteio com probabilidade
       $L(\boldsymbol\theta)/\max L$, em que $L$ é a verossimilhança e $\max L$
       é seu valor na estimativa de máxima verossimilhança (para dados separáveis, seu
       supremo 1). Meça a taxa de aceitação em seus dados e em dados com
       dez vezes mais pontos. Explique o decaimento com $n$ a partir do volume da
       distribuição a posteriori e compare a taxa com a fração de ESS da amostragem por importância
       a partir da mesma distribuição a priori.
   :exlabel:`ex_mdl-bayesian-computation-weight-ess`

<!--en:36facba3-->
1. [code] **Estimando a evidência.** ● Seja $q$ uma proposta normalizada,
   seja $w=p(\mathcal D,\boldsymbol\theta)/q(\boldsymbol\theta)$ e seja
   $\hat Z_N=\frac1N\sum_{s=1}^Nw(\boldsymbol\theta_s)$ para sorteios independentes
   $\boldsymbol\theta_s\sim q$.
    1. Mostre que $\hat Z_N$ é uma estimativa não viesada de $p(\mathcal D)$ e
       que $\mathbb{E}[\log\hat Z_N]\le\log p(\mathcal D)$. Mostre que
       $\mathbb{E}[\log\hat Z_1]$ é o ELBO :eqref:`eq_mdl-bayes-vi-elbo` de
       $q$ e que $\mathbb{E}[\log\hat Z_N]$ não decresce com $N$
       :cite:`Burda.Grosse.Salakhutdinov.2016`.
    1. A função `log_joint` omite a constante normalizadora
       $-\log(2\pi\tau^2)$ da distribuição a priori bidimensional. Adicione-a e calcule
       $\log p(\mathcal D)$ de três maneiras: somando a densidade sobre a
       grade e multiplicando pela área de uma célula da grade, usando $\hat Z_N$ com
       5000 sorteios da proposta de Laplace e pela evidência de Laplace
       $\log\widetilde p(\boldsymbol\theta_{\mathrm{MAP}})+\log2\pi-\tfrac12\log\det\mathbf H$.
       A estimativa de Laplace para $p(\mathcal D)$ resulta alguns pontos percentuais abaixo,
       cerca de $0.04$ em $\log p(\mathcal D)$. Qual característica da
       distribuição a posteriori, observada na célula da grade, explica esse sinal?
    1. Estime o ELBO da aproximação de Laplace e do ajuste de campo médio
       usando $10^5$ sorteios de cada um e reporte o MCSE de cada estimativa. Pela
       :eqref:`eq_mdl-bayes-elbo-gap`, a diferença entre $\log p(\mathcal D)$
       e o ELBO de $q$ é $D_{\textrm{KL}}(q\|p(\cdot\mid\mathcal D))$.
       Compare as duas gaussianas por meio dessa divergência.
   :exlabel:`ex_mdl-bayesian-computation-evidence`

<!--en:7397c8b0-->
1. [code] **Uma distribuição a posteriori com duas modas.** ● Cinquenta observações são sorteadas como
   $y_i\sim\mathcal N(\theta^2,1)$ com valor verdadeiro $\theta=1$, e
   $\theta$ tem distribuição a priori $\mathcal N(0,4)$. A verossimilhança depende de
   $\theta$ apenas por meio de $\theta^2$, exatamente como a perda de uma rede neural
   não muda quando os pesos de entrada, o viés e os pesos de saída
   de uma unidade oculta $\tanh$ invertem de sinal juntos. A distribuição a posteriori é,
   portanto, simétrica sob $\theta\mapsto-\theta$.
    1. Calcule a distribuição a posteriori em uma grade unidimensional. Reporte
       $\mathbb{E}[\theta\mid\mathcal D]$,
       $\mathbb{E}[\theta^2\mid\mathcal D]$ e a razão entre a densidade a posteriori
       em $\theta=0$ e seu valor em uma moda.
    1. Mostre que a gaussiana que minimiza a divergência direta
       $D_{\textrm{KL}}(p\|q)$ iguala a média e a variância de $p$.
       Onde essa gaussiana posiciona sua moda para a presente distribuição a posteriori, e
       quão plausível é esse ponto sob $p$?
    1. Ajuste três aproximações locais: a aproximação de Laplace na
       moda positiva, uma gaussiana unidimensional ajustada pela subida do ELBO da
       célula variacional iniciada em $m=0.5$ e quatro cadeias de Metropolis
       com desvio padrão de proposta $0.2$ iniciadas em
       $\theta\in\{0.5,1,1.5,2\}$. Em seguida, reexecute as cadeias a partir de
       $\theta\in\{-2,-0.5,0.5,2\}$. Quais métodos reportam uma única moda? Para
       cada execução, quais de seus diagnósticos ($\widehat R$ dividido e o ESS para
       as cadeias, o ELBO para o ajuste variacional) revelam o problema?
    1. Quais esperanças a posteriori uma aproximação de moda única ainda
       estima corretamente? Uma rede com $h$ unidades ocultas $\tanh$ possui a
       inversão de sinal deste problema para cada unidade e, além disso, as $h!$
       permutações de suas unidades ocultas (Exercício
       :exref:`ex_mdl-maximum-likelihood-relu-symmetries`). Quantas
       cópias equivalentes de uma moda sua distribuição a posteriori possui sob uma distribuição a priori
       gaussiana isotrópica? O que isso sugere sobre aproximar a
       distribuição a posteriori de uma rede neural por um dos métodos desta seção?
   :exlabel:`ex_mdl-bayesian-computation-two-modes`

<!--en:c17f3a86-->
1. [code] **Caudas da distribuição a posteriori logística.** ●● Um teorema central do limite
   para amostragem por importância exige segundo momento finito dos pesos. A
   proposta de Laplace da célula de importância costuma atingir um ESS alto.
   Ao longo de todo o exercício, $\tau^2=$ `prior_var` $=4$ é a variância a priori na
   distribuição a posteriori :eqref:`eq_mdl-bayes-logistic-posterior`.
    1. Fixe um vetor unitário $\mathbf v$ e seja $\boldsymbol\theta=t\mathbf v$.
       Mostre que a log-verossimilhança na
       :eqref:`eq_mdl-bayes-logistic-posterior` é igual a $-c(\mathbf v)t+O(1)$
       quando $t\to\infty$, em que $c(\mathbf v)$ é a soma de
       $|\mathbf z_i^\top\mathbf v|$ sobre as observações com $y_i=1$ e
       $\mathbf z_i^\top\mathbf v<0$ ou com $y_i=0$ e
       $\mathbf z_i^\top\mathbf v>0$. Para quais conjuntos de dados vale
       $c(\mathbf v)>0$ para todo $\mathbf v$?
    1. Conclua que uma proposta gaussiana $\mathcal N(\mathbf m,\mathbf S)$
       tem $\mathbb{E}_q[w^2]=\infty$ quando algum autovalor de $\mathbf S$ é
       menor que $\tau^2/2$, e $\mathbb{E}_q[w^2]<\infty$ quando todo
       autovalor de $\mathbf S$ excede $\tau^2/2$. Qual das duas
       propostas da célula de importância possui pesos com variância finita?
       Compare essa resposta com aquela que a fórmula da parte (a) do Exercício
       :exref:`ex_mdl-bayesian-computation-weight-ess` fornece para a proposta
       de Laplace quando a distribuição a posteriori é aproximada por uma gaussiana.
    1. Ao longo de cada autovetor de `laplace_cov`, em ambos os sentidos, encontre a
       distância de Mahalanobis a partir de $\boldsymbol\theta_{\mathrm{MAP}}$ além
       da qual $\widetilde p^2/q$ excede seu valor em
       $\boldsymbol\theta_{\mathrm{MAP}}$. Quão provável é que um único
       sorteio da proposta de Laplace caia tão longe? Concilie sua resposta
       com o ESS impresso por sua execução.
    1. :citet:`Geweke.1989` constrói densidades de importância a partir de aproximações
       $t$ de Student multivariadas na moda a posteriori. Use uma proposta
       $t$ de Student com $3$ graus de liberdade, locação
       $\boldsymbol\theta_{\mathrm{MAP}}$ e matriz de escala `laplace_cov`, e
       mostre que seus pesos têm variância finita. Compare-a com a
       proposta de Laplace ao longo de 20 execuções quanto ao ESS e à estimativa da
       probabilidade de cauda $P(\theta_1>\bar\theta_1+3s_1\mid\mathcal D)$, em que
       $\bar\theta_1$ e $s_1$ são a média e o desvio padrão em grade da
       inclinação; como valor de referência, avalie a distribuição a posteriori em uma grade
       duas vezes mais larga. Experimente também a mistura defensiva do texto e explique
       por que seus pesos são limitados.
   :exlabel:`ex_mdl-bayesian-computation-posterior-tails`

<!--en:fcb38077-->
1. [code] **Propostas de Langevin.** ●● O algoritmo de Langevin ajustado por Metropolis
   propõe
   $\boldsymbol\theta'=\boldsymbol\theta+\tfrac{\epsilon^2}{2}\mathbf
   C\nabla\log\widetilde p(\boldsymbol\theta)+\epsilon\,\mathbf
   C^{1/2}\boldsymbol\xi$ com $\boldsymbol\xi\sim\mathcal N(\mathbf
   0,\mathbf I)$ e um precondicionador $\mathbf C$; tome $\mathbf C$ como a
   covariância de Laplace $\mathbf H^{-1}$ e $\mathbf C^{1/2}$ como seu fator de Cholesky.
    1. Escreva a densidade de proposta
       $g(\boldsymbol\theta'\mid\boldsymbol\theta)$ e o fator de Hastings
       da regra de aceitação :eqref:`eq_mdl-bayes-mh`. Por que a proposta não é simétrica?
    1. Implemente o amostrador com `grad_log_joint` e execute quatro cadeias para
       $\epsilon\in\{0.5,1,1.5\}$. Reporte a taxa de aceitação, o
       $\widehat R$ dividido e o ESS por avaliação de gradiente, e compare com
       o ESS por avaliação da log-conjunta do passeio aleatório.
    1. Sem a etapa de aceitação, a cadeia torna-se o algoritmo de Langevin
       não ajustado. Execute-o em $\epsilon=1$ e compare sua média e seus desvios padrão
       com a grade. Qual dos dois erros, o viés da
       discretização ou o erro de Monte Carlo, a etapa de Metropolis
       remove?
   :exlabel:`ex_mdl-bayesian-computation-mala`

<!--en:948b0387-->
[Discussões](https://d2l.discourse.group/t/36833)

<!--en:814a7aa8-->
Computação Bayesiana: Laplace, Amostragem por Importância, MCMC e VI<br>**preditiva a posteriori · aproximação de Laplace · amostragem por importância e ESS · Metropolis–Hastings · diagnósticos de mistura · inferência variacional**

<!--en:97f05614-->
::: {.slide title="Por Que Estimativas Pontuais Falham Longe dos Dados de Treinamento"}

<!--en:25d9aa8a-->
[Motivação e Problema Central]{.kicker}

<!--en:62ca0561-->
- **Regressão logística 1D em $n = 20$ pontos ($x_i \in [0, 4]$):** dentro da faixa de treinamento em $x_\star = 2$, o plug-in MAP ($0.524$) e a média a posteriori ($0.529$) concordam a menos de $0.01$.

<!--en:977be4ff-->
- **Discordância de ordens de grandeza fora dos dados:** em $x_\star = -3$, vetores de parâmetros plausíveis preveem valores que vão de $4 \times 10^{-5}$ a $0.09$.

<!--en:53f39350-->
- **Mudança de cinco vezes em eventos raros:** a média preditiva a posteriori é $0.019$ — cerca de **$4.6\times$ maior** que o plug-in MAP ($0.0041$), curvando a reta de log-chances de volta para zero fora dos dados.

<!--en:22c18a96-->
::: {.slide title="A Preditiva a Posteriori e o Alvo Não Normalizado"}

<!--en:e8756717-->
[O Problema da Integração]{.kicker}

<!--en:251fba46-->
- **Densidade conjunta não normalizada:** na regressão logística bayesiana, $\widetilde{p}(\boldsymbol{\theta}) = p(\mathcal{D} \mid \boldsymbol{\theta})p(\boldsymbol{\theta})$ e suas derivadas $\nabla \log \widetilde{p}, \mathbf{H}(\boldsymbol{\theta})$ são avaliadas em tempo $O(n)$.

<!--en:bd975028-->
- **Como $p(\mathcal{D})$ se cancela:** como a evidência $p(\mathcal{D}) = \int \widetilde{p}(\boldsymbol{\theta})\,d\boldsymbol{\theta}$ é intratável, Laplace, amostragem por importância, MCMC e VI operam todos com razões ou diferenças nas quais $p(\mathcal{D})$ desaparece.

<!--en:cd58bbd6-->
::: {.slide title="Inclinação e Curvatura da Log-Densidade a Posteriori"}

<!--en:5d6bf713-->
[Gradiente e Hessiana Negativa]{.kicker}

<!--en:d1c04b43-->
Diferenciar $\log \widetilde{p}(\boldsymbol{\theta})$ em relação a $\boldsymbol{\theta}$ fornece o gradiente e a matriz hessiana negativa usados pela otimização, por Laplace e por amostradores guiados por gradiente:

<!--en:7ef297a2-->
- **Gradiente guiado pelo resíduo:** cada observação $i$ puxa $\boldsymbol{\theta}$ ao longo de $\mathbf{z}_i$ na proporção de seu erro de previsão $y_i - p_i$, enquanto a distribuição a priori puxa $\boldsymbol{\theta}$ radialmente para a origem.

<!--en:9a7d3ff3-->
- **Curvatura ponderada pela incerteza:** como $p_i(1-p_i) \le 1/4$ atinge o máximo em $p_i = 1/2$, exemplos próximos da fronteira de decisão são os que mais contribuem para a curvatura de $\mathbf{H}(\boldsymbol{\theta})$.

<!--en:78511512-->
- **Log-concavidade estrita:** a distribuição a priori soma $\tau^{-2}\mathbf{I}$, elevando todo autovalor de $\mathbf{H}(\boldsymbol{\theta})$ a pelo menos $\tau^{-2} > 0$, de modo que a distribuição a posteriori possui uma única moda global finita $\boldsymbol{\theta}_{\mathrm{MAP}}$ mesmo em dados linearmente separáveis.

<!--en:1e3faa7b-->
::: {.slide title="A Aproximação de Laplace: Uma Gaussiana na Moda"}

<!--en:026901f8-->
[Método 1: Ajuste Quadrático Local]{.kicker}

<!--en:f7086e65-->
- **Expansão de Taylor de segunda ordem em $\boldsymbol{\theta}_{\mathrm{MAP}}$:** como $\nabla \log \widetilde{p}(\boldsymbol{\theta}_{\mathrm{MAP}}) = \mathbf{0}$, expandir em torno da moda com $\mathbf{H} = \mathbf{H}(\boldsymbol{\theta}_{\mathrm{MAP}})$ fornece:
  $$\log \widetilde{p}(\boldsymbol{\theta}) \approx \log \widetilde{p}(\boldsymbol{\theta}_{\mathrm{MAP}}) - \frac{1}{2}(\boldsymbol{\theta} - \boldsymbol{\theta}_{\mathrm{MAP}})^\top \mathbf{H}(\boldsymbol{\theta} - \boldsymbol{\theta}_{\mathrm{MAP}})$$

<!--en:b74c2367-->
- **Exponenciar produz uma gaussiana:** $p(\boldsymbol{\theta} \mid \mathcal{D}) \approx \mathcal{N}\bigl(\boldsymbol{\theta}_{\mathrm{MAP}},\, \mathbf{H}^{-1}\bigr)$.

<!--en:e2f8c750-->
- **Cega à assimetria e a fronteiras:** em $\mathrm{Gamma}(4,1) \propto \theta^3 e^{-\theta}$ ($\theta > 0$), Laplace ajusta $\mathcal{N}(3, 3)$ na moda $\theta = 3$, errando a média verdadeira $4$ e vazando $4.2\%$ de massa abaixo de $\theta = 0$.

<!--en:3aeb3658-->
::: {.slide title="Calculando a Aproximação de Laplace pelo Método de Newton"}

<!--en:e94df919-->
[Moda e Curvatura em Código]{.kicker}

<!--en:7c718fac-->
Dez passos de Newton $\boldsymbol{\theta} \leftarrow \boldsymbol{\theta} + \mathbf{H}(\boldsymbol{\theta})^{-1}\nabla \log \widetilde{p}(\boldsymbol{\theta})$ a partir da origem localizam $\boldsymbol{\theta}_{\mathrm{MAP}}$, e uma inversão matricial $\mathbf{H}(\boldsymbol{\theta}_{\mathrm{MAP}})^{-1}$ fornece a covariância:

<!--en:5b033b47-->
- **Encolhimento em direção à origem:** a distribuição a priori puxa a moda ajustada $\boldsymbol{\theta}_{\mathrm{MAP}} = (-2.14, 1.12)$ em direção a zero em relação aos parâmetros geradores verdadeiros $\boldsymbol{\theta}^\star = (-3.0, 1.5)$.

<!--en:cad30328-->
- **Forte correlação negativa ($\rho = -0.86$):** como todas as entradas de treinamento $x_i \in [0, 4]$ são positivas, aumentar a inclinação $\theta_1$ exige diminuir o intercepto $\theta_0$ para que a fronteira de decisão $-\theta_0/\theta_1 \approx 2$ permaneça dentro da nuvem de dados.

<!--en:75d1c848-->
::: {.slide title="Referência Exata em Grade: A Assimetria Desloca a Média"}

<!--en:42213f8e-->
[Referência Exata em Baixa Dimensão]{.kicker}

<!--en:c3981d84-->
Com $d = 2$ parâmetros, avaliar $\widetilde{p}(\boldsymbol{\theta})$ em uma malha $241 \times 241$ cobrindo $\boldsymbol{\theta}_{\mathrm{MAP}} \pm 7$ desvios padrão de Laplace fornece uma referência exata:

<!--en:9cbe6d37-->
- **A assimetria separa média e moda:** como inclinações maiores continuam plausíveis quando todos os pontos distantes da fronteira são classificados com probabilidade próxima de $0$ ou $1$, a distribuição a posteriori é assimétrica para inclinações maiores: a inclinação média verdadeira ($1.24$) fica $+0.25$ desvios padrão acima da inclinação MAP ($1.12$).

<!--en:a9c6f4d2-->
- **Maldição da dimensionalidade:** uma malha com $m$ pontos por eixo requer $m^d$ avaliações ($241^2 \approx 5.8 \times 10^4$ em $2\text{D}$, mas $241^{100} \approx 10^{238}$ em $100\text{D}$), tornando a integração em grade puramente uma referência para baixa dimensão.

<!--en:74ceb86c-->
::: {.slide title="Extrapolação Plug-In vs. Preditiva a Posteriori"}

<!--en:e35d94ad-->
[Moderação Preditiva]{.kicker}

<!--en:7a59b12a-->
Comparar o plug-in MAP $\operatorname{sigmoid}(\mathbf{z}_\star^\top \boldsymbol{\theta}_{\mathrm{MAP}})$ com a preditiva a posteriori exata em grade em $x_\star \in \{-3, 2, 7\}$ revela como a incerteza paramétrica modera previsões extremas:

<!--en:a90ce13e-->
- **Por que a incerteza puxa previsões para $1/2$:** para logits negativos $a = \mathbf{z}_\star^\top \boldsymbol{\theta} \ll 0$, $\operatorname{sigmoid}(a) \approx e^a$ é estritamente convexa. Pela desigualdade de Jensen, $\mathbb{E}[e^a] > e^{\mathbb{E}[a]}$: modelos com inclinações mais suaves produzem probabilidades muito maiores em $x_\star = -3$ e dominam a média a posteriori.

<!--en:7ce15002-->
::: {.slide title="Explicando o Deslocamento Preditivo de 1.51 Nat em x = -3"}

<!--en:db89576e-->
[Decompondo a Log-Probabilidade]{.kicker}

<!--en:5591c3d6-->
- **Ganho quadrático de variância ($+2.87$ nats):** um logit gaussiano $a \sim \mathcal{N}(\mu, s^2)$ tem $\log \mathbb{E}[e^a] = \mu + s^2/2$, elevando a log-probabilidade de $-6.06$ para $-3.19$.

<!--en:893b8e82-->
- **Três descontos em sentido oposto ($-1.36$ nats no total):** assimetria da moda para a média ($-0.57$), cauda superior mais curta do logit ($-0.47$) e saturação da sigmoide $\operatorname{sigmoid}(a) < e^a$ ($-0.32$) resultam no ganho líquido de $+1.51$ nat ($4.6\times$).

<!--en:3dd40e9e-->
::: {.slide title="Amostragem por Rejeição e Colapso Dimensional"}

<!--en:a3b4dd2b-->
[Método 2A: Aceitação por Envoltória]{.kicker}

<!--en:8022ba7c-->
Dadas uma proposta tratável $q(\boldsymbol{\theta})$ e uma constante de envoltória superior $M$ tal que $M q(\boldsymbol{\theta}) \ge \widetilde{p}(\boldsymbol{\theta})$ em toda parte, a **amostragem por rejeição** aceita cada sorteio $\boldsymbol{\theta} \sim q$ com probabilidade $a(\boldsymbol{\theta}) = \frac{\widetilde{p}(\boldsymbol{\theta})}{M q(\boldsymbol{\theta})}$:

<!--en:7b4b33a5-->
- **Exatidão sem conhecer $p(\mathcal{D})$:** os sorteios aceitos seguem $\widetilde{p}(\boldsymbol{\theta})/p(\mathcal{D}) = p(\boldsymbol{\theta} \mid \mathcal{D})$ de forma exata, enquanto a evidência desconhecida determina apenas a taxa marginal de aceitação $\int \frac{\widetilde{p}(\boldsymbol{\theta})}{M}\,d\boldsymbol{\theta} = \frac{p(\mathcal{D})}{M}$.

<!--en:cdd573bd-->
- **Colapso exponencial em $d$:** como a distribuição a posteriori contrai em torno de $\boldsymbol{\theta}^\star$ à taxa $n^{-1/2}$ ao longo de cada uma das $d$ coordenadas, seu volume em relação à distribuição a priori encolhe como $n^{-d/2}$ ($30.5\%$ para $9\text{H}, 4\text{T}$ $\to$ $10\%$ para $90\text{H}, 40\text{T}$ $\to$ $3\%$ para $900\text{H}, 400\text{T}$).

<!--en:e028ef08-->
::: {.slide title="Amostragem por Importância Autonormalizada"}

<!--en:f0912c34-->
[Método 2B: Reponderando Todos os Sorteios]{.kicker}

<!--en:5e6ce204-->
Em vez de descartar propostas, a **amostragem por importância** mantém cada sorteio $\boldsymbol{\theta}_1, \dots, \boldsymbol{\theta}_N \sim q$ e o pondera pela razão não normalizada $w(\boldsymbol{\theta}) = \frac{\widetilde{p}(\boldsymbol{\theta})}{q(\boldsymbol{\theta})}$:

<!--en:3c3fd87d-->
em que $\bar{w}_s = \frac{w_s}{\sum_{r=1}^N w_r}$ são os pesos autonormalizados (calculados de forma estável via log-sum-exp) e $\mathbb{E}_q[w] = p(\mathcal{D})$ se cancela na razão:

<!--en:da80690f-->
::: {.slide title="Tamanho Efetivo de Amostra e Divergência Qui-Quadrado"}

<!--en:a19461e1-->
[Diagnosticando Degenerescência de Pesos]{.kicker}

<!--en:af76ffe2-->
- **Tamanho efetivo de amostra (ESS):** quando um único sorteio carrega quase todo o peso, $N$ amostras ponderadas valem apenas um sorteio. O ESS quantifica isso pelos pesos normalizados $\bar{w}_s$:
  $$N_{\mathrm{eff}} = \frac{1}{\sum_{s=1}^N \bar{w}_s^2}$$

<!--en:e9f691e7-->
- **Limite de grandes amostras:** quando $N \to \infty$, $\frac{N_{\mathrm{eff}}}{N} \to \frac{(\mathbb{E}_q[w])^2}{\mathbb{E}_q[w^2]} = \frac{1}{1 + \chi^2(p \,\|\, q)} \ge \frac{p(\mathcal{D})}{M}$, superando sempre a amostragem por rejeição ($42.0\%$ vs. $30.5\%$ na moeda).

<!--en:cb2c40e0-->
- **O perigo da massa não observada:** o ESS empírico mede a desigualdade dos pesos entre os sorteios observados, e não se $q$ cobriu todas as modas de $p$.

<!--en:a37cafea-->
::: {.slide title="Armadilha: Caudas Leves e Variância Infinita dos Pesos"}

<!--en:c609fb25-->
[Caudas da Proposta na Regressão Logística]{.kicker}

<!--en:caac2a71-->
Comparar a distribuição a priori gaussiana ampla ($N = 20{,}000$) com a gaussiana de Laplace direcionada ($N = 5{,}000$) em nossa distribuição a posteriori logística revela um risco crucial de cauda:

<!--en:6175c610-->
- **Por que a proposta de Laplace tem variância infinita dos pesos ($\mathbb{E}_q[w^2] = \infty$):** ao longo de qualquer semirreta $\boldsymbol{\theta} = t\mathbf{v}$, a log-verossimilhança logística decai apenas linearmente com $t$, de modo que as caudas da distribuição a posteriori são gaussianas com a variância da *distribuição a priori* $\tau^2 = 4$. Consequentemente, $\int (\widetilde{p}^2 / q)\,d\boldsymbol{\theta} = \infty$ sempre que algum autovalor da covariância da proposta $\mathbf{S}$ satisfaz $\lambda_{\min}(\mathbf{S}) \le \tau^2/2 = 2$.

<!--en:5e3560f9-->
- **Correções defensivas:** ambos os autovalores de Laplace ($1.17$ e $0.05$) ficam abaixo de $2$, causando colapsos raros e catastróficos do ESS em execuções repetidas. Usar uma **proposta $t$ de Student** de caudas mais pesadas ou uma **mistura defensiva** $q = 0.9\,\mathcal{N}(\boldsymbol{\theta}_{\mathrm{MAP}}, \mathbf{H}^{-1}) + 0.1\,\text{prior}$ garante pesos limitados $w \le 10$.

<!--en:0068e53c-->
::: {.slide title="Monte Carlo via Cadeias de Markov e a Regra de Metropolis"}

<!--en:c229cc50-->
[Método 3: Passeios Aleatórios Locais]{.kicker}

<!--en:dcfb7a04-->
- **Cadeia de Markov estacionária:** em vez de uma única proposta global $q$, o MCMC constrói um kernel de transição $T(\boldsymbol{\theta}' \mid \boldsymbol{\theta})$ que deixa a distribuição a posteriori invariante: $\int \pi(\boldsymbol{\theta})T(\boldsymbol{\theta}' \mid \boldsymbol{\theta})\,d\boldsymbol{\theta} = \pi(\boldsymbol{\theta}')$.

<!--en:a5f7adb9-->
- **Probabilidade de aceitação de Metropolis–Hastings:** a partir do estado $\boldsymbol{\theta}$, proponha $\boldsymbol{\theta}' \sim g(\cdot \mid \boldsymbol{\theta})$ e aceite com probabilidade:
  $$\alpha(\boldsymbol{\theta}, \boldsymbol{\theta}') = \min\!\left(1,\, \frac{\widetilde{p}(\boldsymbol{\theta}')\,g(\boldsymbol{\theta} \mid \boldsymbol{\theta}')}{\widetilde{p}(\boldsymbol{\theta})\,g(\boldsymbol{\theta}' \mid \boldsymbol{\theta})}\right)$$

<!--en:f10761b5-->
- **A evidência se cancela na razão:** para propostas simétricas $g(\boldsymbol{\theta}'\mid\boldsymbol{\theta}) = g(\boldsymbol{\theta}\mid\boldsymbol{\theta}')$, movimentos ascendentes ($\widetilde{p}' \ge \widetilde{p}$) são sempre aceitos e movimentos descendentes são aceitos com probabilidade $\widetilde{p}'/\widetilde{p}$.

<!--en:a8090c4d-->
::: {.slide title="Por Que Propostas Rejeitadas Precisam Repetir o Estado Atual"}

<!--en:35279e42-->
[Exemplo Resolvido de Metropolis com Dois Estados]{.kicker}

<!--en:a61d3d6e-->
- **Alvo $\pi = (1/4, 3/4)$ com proposta de troca:** quando a proposta sempre sugere o *outro* estado, mover de $1 \to 2$ é ascendente ($\widetilde{p}_2/\widetilde{p}_1 = 3 \implies \alpha = 1$), enquanto mover de $2 \to 1$ é descendente ($\alpha = 1/3$).

<!--en:b3238733-->
- **Verificação de estacionariedade:** a matriz de transição $\mathbf{T} = \begin{pmatrix}0 & 1 \\ 1/3 & 2/3\end{pmatrix}$ preserva $\pi$:
  $$\bigl(\tfrac{1}{4},\, \tfrac{3}{4}\bigr)\begin{pmatrix}0 & 1 \\ 1/3 & 2/3\end{pmatrix} = \bigl(\tfrac{1}{4},\, \tfrac{3}{4}\bigr)$$

<!--en:fc257f5c-->
- **Por que as repetições importam:** o autolaço $T_{22} = 2/3$ registra movimentos rejeitados a partir do estado $2$. Descartar rejeições alternaria $2, 1, 2, 1$ e convergiria para $(1/2, 1/2)$.

<!--en:b95ceddc-->
::: {.slide title="O Balanço Detalhado Garante a Estacionariedade a Posteriori"}

<!--en:06ec9fa2-->
[O Teorema Fundamental de MCMC]{.kicker}

<!--en:07795ef0-->
- **Fluxo simétrico sob Metropolis–Hastings:** para $\boldsymbol{\theta}' \ne \boldsymbol{\theta}$, $\pi(\boldsymbol{\theta})g(\boldsymbol{\theta}'\mid\boldsymbol{\theta})\alpha(\boldsymbol{\theta}, \boldsymbol{\theta}') = \min\bigl\{\pi(\boldsymbol{\theta})g(\boldsymbol{\theta}'\mid\boldsymbol{\theta}),\, \pi(\boldsymbol{\theta}')g(\boldsymbol{\theta}\mid\boldsymbol{\theta}')\bigr\}$.

<!--en:116f41e8-->
- **Balanço detalhado $\implies$ estacionariedade:** integrar ambos os lados sobre $\boldsymbol{\theta}$ fornece $\int \pi(\boldsymbol{\theta})T(\boldsymbol{\theta}'\mid\boldsymbol{\theta})\,d\boldsymbol{\theta} = \pi(\boldsymbol{\theta}')$.

<!--en:46959de6-->
::: {.slide title="Implementando o Algoritmo de Metropolis Pré-Condicionado em NumPy"}

<!--en:8c47a1bc-->
[Passeio Aleatório Escalonado por Cholesky]{.kicker}

<!--en:cf3d44b6-->
Moldar propostas gaussianas locais $\boldsymbol{\theta}' = \boldsymbol{\theta} + s\mathbf{L}\boldsymbol{\epsilon}$ com o fator de Cholesky $\mathbf{L}\mathbf{L}^\top = \mathbf{H}^{-1}$ da covariância de Laplace alinha o passeio aleatório com a correlação de $-0.86$ da distribuição a posteriori:

<!--en:38f91ca2-->
Iniciar $4$ cadeias a partir de pontos sobredispersos $\boldsymbol{\theta}_{\mathrm{MAP}} + 2\mathbf{L}\boldsymbol{\epsilon}$ com escala $s = 1.1$ e descartar $2{,}000$ passos de aquecimento produz cerca de $50\%$ de aceitação:

<!--en:94435a23-->
::: {.slide title="Três Diagnósticos para Mistura e Acurácia em MCMC"}

<!--en:3df29087-->
[R-Chapéu Dividido, Tempo de Autocorrelação e MCSE]{.kicker}

<!--en:7062ad56-->
Como estados de cadeias de Markov têm correlação serial e partem longe do equilíbrio, toda execução de MCMC exige três verificações quantitativas:

<!--en:da5e69cc-->
- **1. $\widehat{R}$ dividido (fator potencial de redução de escala):** divida $c$ cadeias de comprimento $N$ em $2c$ meias-cadeias de comprimento $N/2$, e compare a variância entre cadeias $B$ com a variância média dentro das cadeias $W$:
  $$\widehat{R} = \sqrt{\frac{\frac{N-1}{N}W + \frac{1}{N}B}{W}} \qquad (\text{require } \widehat{R} < 1.01)$$

<!--en:ff766be4-->
- **2. Tempo integrado de autocorrelação $\kappa$ e $N_{\mathrm{eff}}$:** com autocorrelação de defasagem $k$ dada por $\rho_k$, $\kappa = 1 + 2\sum_{k \ge 1} \rho_k$ conta quantos passos correlacionados equivalem a um sorteio independente, dando $N_{\mathrm{eff}} = \frac{cN}{\kappa}$. Para uma cadeia AR(1) $x_t = \phi x_{t-1} + \varepsilon_t$, $\rho_k = \phi^k \implies \kappa = \frac{1+\phi}{1-\phi}$ ($\phi = 0.9 \implies \kappa = 19$; $\phi = 0.99 \implies \kappa = 199$).

<!--en:4cbf736e-->
- **3. Erro padrão de Monte Carlo (MCSE):** pelo CLT para cadeias de Markov, o erro padrão da média da cadeia é $\mathrm{MCSE} = \frac{\hat{\sigma}_{\mathrm{post}}}{\sqrt{N_{\mathrm{eff}}}}$.

<!--en:c9233858-->
::: {.slide title="Verificando a Convergência de MCMC na Distribuição a Posteriori Logística"}

<!--en:961ad551-->
[Diagnósticos e Gráficos de Trajetória em Ação]{.kicker}

<!--en:8723366f-->
- **Mistura saudável:** na versão dividida, $\widehat{R} \le 1.002$, e as $4$ cadeias se entrelaçam firmemente no gráfico de trajetória.

<!--en:b8e5d5fc-->
- **Incerteza calibrada:** com $\rho_1 \approx 0.80$, $\kappa \approx 10$ ($N_{\mathrm{eff}} \approx 4{,}000$ de $40{,}000$ passos), e a média de MCMC cai a $\sim 1\ \mathrm{MCSE}$ da média exata em grade.

<!--en:d8b5a917-->
::: {.slide title="A Escala Ideal da Proposta e a Orientação pelo Gradiente"}

<!--en:42d26c77-->
[Contrapartidas do Tamanho de Passo]{.kicker}

<!--en:e1137f85-->
Por que a taxa de aceitação sozinha nunca certifica convergência? Reexecutar as $4$ cadeias em escalas extremas de proposta $s = 0.05$ e $s = 10$ expõe ambos os modos de falha:

<!--en:048c27f1-->
- **Passos minúsculos ($s = 0.05$, aceitação de $97\%$):** quase todos os passos são aceitos, mas o passeio aleatório se difunde tão devagar que $\widehat{R} > 1.04$ e $40{,}000$ passos rendem apenas $\sim 40$ sorteios efetivos.

<!--en:0070a280-->
- **Passos enormes ($s = 10$, aceitação de $2\%$):** as propostas quase sempre saltam para caudas de baixa densidade e são rejeitadas, deixando a cadeia presa no mesmo estado por dezenas de passos.

<!--en:90fa679c-->
- **Escalonamento em alta dimensão e dinâmica de Langevin:** o Metropolis por passeio aleatório exige variância de proposta $O(1/d)$ (mirando $23.4\%$ de aceitação), enquanto **propostas de Langevin** $\boldsymbol{\theta}' = \boldsymbol{\theta} + \frac{\epsilon^2}{2}\mathbf{C}\nabla\log\widetilde{p}(\boldsymbol{\theta}) + \epsilon\mathbf{C}^{1/2}\boldsymbol{\xi}$ usam a deriva do gradiente para subir de forma direcionada.

<!--en:23b839cc-->
::: {.slide title="Inferência Variacional: Integração via Otimização"}

<!--en:166a35ac-->
[Método 4: Maximização Paramétrica do ELBO]{.kicker}

<!--en:540c1792-->
Em vez de sortear amostras correlacionadas, a **inferência variacional (VI)** postula uma família tratável de densidades $q_{\boldsymbol{\psi}}(\boldsymbol{\theta})$ e otimiza $\boldsymbol{\psi}$ para minimizar a divergência KL até a distribuição a posteriori. Tratar $\boldsymbol{\theta}$ como a variável latente na identidade do ELBO da §{sec_mdl-latent-em-elbo} fornece:

<!--en:ff6de8bc-->
- **A evidência desconhecida desaparece:** como $\log p(\mathcal{D})$ não depende de $\boldsymbol{\psi}$, cada aumento de $1$ nat no ELBO calculável $\mathcal{L}(\boldsymbol{\psi})$ reduz $D_{\mathrm{KL}}(q_{\boldsymbol{\psi}} \,\|\, p(\cdot \mid \mathcal{D}))$ em $1$ nat.

<!--en:6652d74c-->
- **Gradientes por reparametrização:** escrever $\boldsymbol{\theta} = \mathbf{m} + \mathbf{s} \odot \boldsymbol{\epsilon}$ com $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ leva $\boldsymbol{\psi} = (\mathbf{m}, \log\mathbf{s})$ para dentro de $\log \widetilde{p}$, fornecendo gradientes estocásticos não viesados de baixa variância $\nabla_{\mathbf{m}}\mathcal{L} = \mathbb{E}[\nabla_{\boldsymbol{\theta}}\log \widetilde{p}]$ e $\nabla_{\log\mathbf{s}}\mathcal{L} = \mathbb{E}[\nabla_{\boldsymbol{\theta}}\log \widetilde{p} \odot \mathbf{s} \odot \boldsymbol{\epsilon}] + \mathbf{1}$.

<!--en:f9404cd1-->
::: {.slide title="KL Reversa (Busca de Moda) vs. KL Direta"}

<!--en:5ee82e8f-->
[Assimetria da Divergência KL]{.kicker}

<!--en:e3ada351-->
- **KL reversa ($D_{\mathrm{KL}}(q \,\|\, p) = \int q \log\frac{q}{p}$, usada em VI):** explode para $+\infty$ onde quer que $p(\boldsymbol{\theta} \mid \mathcal{D}) \approx 0$ e $q(\boldsymbol{\theta}) > 0$. Essa penalidade que **força zeros** (busca de moda) leva $q$ a concentrar-se em uma única moda e subestimar a largura do suporte.

<!--en:3615bacf-->
- **KL direta ($D_{\mathrm{KL}}(p \,\|\, q) = \int p \log\frac{p}{q}$):** explode onde quer que $p > 0$ e $q \approx 0$. Essa penalidade de **cobertura de massa** força $q$ a estender-se sobre todas as modas (colocando seu pico em um vale vazio) e exige esperanças sob a distribuição intratável $p$.

<!--en:038c5e34-->
::: {.slide title="Por Que a VI de Campo Médio Subestima a Incerteza a Posteriori"}

<!--en:577f4f42-->
[Variância Condicional vs. Marginal]{.kicker}

<!--en:7cecf3a6-->
- **Teorema de campo médio em uma gaussiana correlacionada:** quando $p = \mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Lambda}^{-1})$ tem matriz de precisão $\boldsymbol{\Lambda}$ e correlação $\rho$, minimizar $D_{\mathrm{KL}}(q \,\|\, p)$ sobre gaussianas fatoradas $q = \mathcal{N}(\mathbf{m}, \operatorname{diag}(\mathbf{s}^2))$ produz $\mathbf{m} = \boldsymbol{\mu}$ e:
  $$s_j^2 = \frac{1}{\Lambda_{jj}} = \sigma_j^2(1 - \rho^2)$$

<!--en:28f54ae1-->
- **Largura da fatia vs. largura da projeção:** como uma elipse alinhada aos eixos não pode inclinar-se, a KL reversa encolhe cada $s_j$ por $\sqrt{1 - \rho^2}$ ($0.51\times$ para $\rho = -0.86$) a fim de evitar cantos de baixa densidade:

<!--en:69546134-->
::: {.slide title="Comparando Aproximações na Marginal da Inclinação"}

<!--en:ffafbd96-->
[Síntese Lado a Lado]{.kicker}

<!--en:28a3740b-->
- **Metropolis (histograma):** recupera fielmente a marginal exata em grade, incluindo sua assimetria à direita e largura verdadeira.

<!--en:2cfd0af2-->
- **Laplace (laranja):** centrada na moda MAP ($1.12$) à esquerda da média a posteriori ($1.24$), e $4\%$ estreita demais.

<!--en:6c1b5082-->
- **VI de campo médio (verde):** captura com precisão a média a posteriori ($1.22$), mas contrai para metade da largura marginal verdadeira ($s_1 = 0.25$ vs. $0.48$) e supõe $\rho = 0$.

<!--en:d2a43501-->
::: {.slide title="Teste de Conceitos: Computação Bayesiana"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:1359b166-->
1. **Autocorrelação e tamanho efetivo de amostra:** uma cadeia MCMC de $N = 19{,}000$ passos pós-aquecimento comporta-se como um processo AR(1) com autocorrelação de defasagem 1 igual a $\phi = 0.90$. Qual é o seu tempo de autocorrelação integrado $\kappa$ e a quantos sorteios independentes a cadeia equivale?

<!--en:d6f28c6e-->
2. **Diagnosticando uma taxa de aceitação de $97\%$:** por que um passeio aleatório de Metropolis com taxa de aceitação de $97\%$ quase certamente falha em explorar a distribuição a posteriori, e qual diagnóstico revela a falha?

<!--en:b5c9e527-->
3. **Contração de variância em campo médio:** uma distribuição a posteriori gaussiana $2\text{D}$ tem desvios padrão marginais $(\sigma_1, \sigma_2) = (2.0, 1.0)$ e correlação $\rho = -0.80$. Para quais desvios padrão $(s_1, s_2)$ a inferência variacional de campo médio convergirá?

<!--en:557b98b6-->
**Respostas:**

<!--en:5fc2f7e8-->
1. $\kappa = \frac{1 + \phi}{1 - \phi} = \frac{1.90}{0.10} = 19$, logo $N_{\mathrm{eff}} = \frac{19{,}000}{19} = 1{,}000$ sorteios independentes (reduzindo os erros padrão de Monte Carlo por $\sqrt{1000} \approx 31.6$, e não por $\sqrt{19000} \approx 137.8$).

<!--en:c947eb0e-->
2. Uma taxa de aceitação de $97\%$ significa que o tamanho de passo da proposta é minúsculo ($s \ll 1$), de modo que a cadeia se arrasta difusivamente; **estatística dividida $\widehat{R} \gg 1.01$** e um **$N_{\mathrm{eff}}$** minúsculo expõem imediatamente a mistura lenta.

<!--en:14803730-->
3. Por $s_j = \sigma_j\sqrt{1 - \rho^2}$ com $\sqrt{1 - (-0.80)^2} = \sqrt{0.36} = 0.60$, a VI de campo médio converge para $(s_1, s_2) = (1.20, 0.60)$ — subestimando a incerteza marginal em $40\%$.

<!--en:9e36a305-->
::: {.slide title="Resumo: Métodos de Computação Bayesiana"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:bbc2f3a5-->
| Método | Representação da distribuição a posteriori | Como o normalizador $p(\mathcal{D})$ se cancela | Diagnóstico principal | Modo de falha característico |

<!--en:4222d812-->
| **Aproximação de Laplace** | $\mathcal{N}(\boldsymbol{\theta}_{\mathrm{MAP}}, \mathbf{H}^{-1})$ na moda | Constante aditiva $\log p(\mathcal{D})$ anula-se em $\nabla, \nabla^2$ | Comparar com amostras MCMC | Perde assimetria, caudas pesadas, fronteiras, multimodalidade |

<!--en:bb29db69-->
| **Amostragem por rejeição** | Sorteios exatos independentes | Aparece apenas na taxa de aceitação $p(\mathcal{D})/M$ | Taxa empírica de aceitação | Taxa colapsa como $n^{-d/2}$; exige cota global $M$ |

<!--en:ca3ca017-->
| **Amostragem por importância** | Sorteios ponderados $(\boldsymbol{\theta}_s, \bar{w}_s)$ | Cancela-se na razão autonormalizada $\frac{\sum w_s h_s}{\sum w_s}$ | ESS dos pesos $1/\sum \bar{w}_s^2$ e peso máx. | Variância infinita dos pesos se $q$ tem caudas mais leves que $p$ |

<!--en:3f9cbf21-->
| **Metropolis–Hastings** | Estados correlacionados de cadeia de Markov | Cancela-se na razão de aceitação $\frac{\widetilde{p}(\boldsymbol{\theta}')}{\widetilde{p}(\boldsymbol{\theta})}$ | Estatística dividida $\widehat{R} < 1.01$, ESS $cN/\kappa$, MCSE | Mistura lenta de passeio aleatório em $d$ alta; presa em moda única |

<!--en:11f74953-->
| **Inferência variacional** | $q_{\boldsymbol{\psi}}(\boldsymbol{\theta})$ paramétrica otimizada | Desloca o ELBO $\mathcal{L}(\boldsymbol{\psi})$ por constante fixa | Comparar com MCMC / NLL retida | KL reversa buscadora de moda; campo médio encolhe dp por $\sqrt{1-\rho^2}$ |
