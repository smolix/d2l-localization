<!--en:81957c7e-->
# Cálculo Integral

<!--en:73387004-->
Capítulos anteriores utilizaram variáveis aleatórias contínuas sem perguntar como suas probabilidades são calculadas. Descrevemos uma distribuição normal por sua densidade (:numref:`subsec_normal_distribution_and_squared_loss`), escrevemos uma perda esperada como uma média sobre essa densidade e tratamos ambas como dadas. Nesta seção, perguntamos como somar uma grandeza distribuída continuamente ao longo de um intervalo.

<!--en:5dd8cefa-->
A distribuição normal padrão, a familiar curva em sino, mostra por que a soma contínua exige cuidado. Uma variável aleatória normal padrão $Z$ tem densidade $p(z)=e^{-z^2/2}/\sqrt{2\pi}$. Em $z=0$, a curva atinge altura $p(0)\approx 0.40$, mas a probabilidade de cair exatamente em zero é $P(Z=0)=0$, e o mesmo vale para qualquer outro ponto isolado. Intervalos, por outro lado, carregam probabilidade: $P(-1\le Z\le 1)\approx 0.68$. Geometricamente, esse número é a área sob $p$ entre $-1$ e $1$, e $1/\sqrt{2\pi}$ é a constante que torna igual a $1$ a área total sob a curva. De onde vem $\sqrt{2\pi}$, e como calculamos $0.68$?

<!--en:e7ee3c58-->
Essas perguntas vão muito além da curva em sino. Toda probabilidade e toda perda esperada sobre uma variável contínua é uma área desse tipo. Treinar um modelo por meio de amostragem aleatória, como fazem os autoencoders variacionais e os métodos de gradiente de política, também exige diferenciar tal área em relação a um parâmetro do modelo.

<!--en:c8aae28d-->
Nossa estratégia é simples: fatiar a área em tiras finas, somar suas áreas e deixar as tiras encolherem até zero. O limite é a integral. O teorema fundamental do cálculo substitui então essa soma infinita pelo inverso da diferenciação, o que resolve a maioria das integrais em uma única linha. Ele não resolve a curva em sino, cuja constante normalizadora $\sqrt{2\pi}$ exige um desvio por duas dimensões. Três resultados ancoram a seção: o teorema fundamental :eqref:`eq_mdl-ftc`, a fórmula multivariável de mudança de variáveis :eqref:`eq_mdl-change_var_nd` e a integral gaussiana :eqref:`eq_mdl-gaussian-integral`. Se você já domina cálculo de primeiro ano, pode passar rapidamente até a :numref:`subsec_mdl-improper-integrals`. Diferenciar uma integral em relação a um parâmetro apoia-se em todas essas ferramentas e ganha uma seção própria na :numref:`sec_mdl-expectation-gradients`. Deixamos de fora a teoria da medida e a integral de Lebesgue, indicando a :numref:`sec_mdl-calculus-further-reading` aos leitores interessados.

<!--en:2211b404-->
## A Integral Definida

<!--en:af6782fc-->
### Somas de Riemann

<!--en:967307db-->
Uma densidade de probabilidade fornece probabilidade por unidade de comprimento, de modo que, em um pequeno intervalo de largura $\epsilon$, a probabilidade é aproximadamente densidade vezes largura. Em um intervalo mais longo, nós o cortamos em fatias finas, multiplicamos altura por largura em cada fatia e somamos os resultados. Nada nessa ideia é exclusivo de densidades: a mesma receita vale para qualquer função.

<!--en:0ade4caf-->
Comecemos com um caso que podemos resolver à mão. Tome $f(x)=x^2$ em $[0,1]$ e divida o intervalo em $N$ fatias de mesma largura $\epsilon=1/N$. Na $i$-ésima fatia $[i/N,(i+1)/N]$, aproximamos a área por um retângulo cuja altura é o valor de $f$ na extremidade esquerda, $(i/N)^2$. Somar todos os $N$ retângulos fornece

<!--en:93004c0d-->
em que o passo intermediário utiliza a identidade clássica $\sum_{i=0}^{N-1}i^2=(N-1)N(2N-1)/6$. À medida que $N$ cresce, as somas dos retângulos convergem para $\tfrac13$, ficando aquém do limite por cerca de $\tfrac1{2N}$, um erro de primeira ordem na largura da fatia $\epsilon$.

<!--en:2e9ddb04-->
A função auxiliar `left_sum` implementa essa **regra da extremidade esquerda** para qualquer função $f$: dividir $[a,b]$ em fatias de largura $\epsilon$ e avaliar $f$ na extremidade esquerda de cada fatia, como mostrado na :numref:`fig_mdl-riemann`. Usaremos `left_sum` para todas as somas em grade desta seção, começando com uma rápida verificação em $x^2$.

<!--en:e08dedd3-->
As somas numéricas coincidem com a fórmula fechada em todos os dígitos impressos.

<!--en:a9584cc3-->
**A definição.** Nada nessa construção exige fatias de mesma largura nem extremidades esquerdas. Mais geralmente, uma *partição* $P:a=x_0<x_1<\cdots<x_N=b$ corta $[a,b]$ em subintervalos, uma *marcação* $\xi_i\in[x_{i-1},x_i]$ escolhe um ponto amostral dentro de cada fatia, e a *malha* $\|P\|=\max_i(x_i-x_{i-1})$ mede a largura da fatia mais larga. Uma função limitada $f$ é **integrável à Riemann** em $[a,b]$ se existir um único número $I$ do qual toda soma pontilhada se aproxima à medida que a malha encolhe até zero, independentemente de como as marcações sejam escolhidas:

<!--en:8e16c1b6-->
Em resumo, a integral definida é o limite comum das somas de fatias quando as fatias se tornam arbitrariamente finas. Nosso cálculo manual acima estabelece $\int_0^1x^2\,dx=\tfrac13$. Toda função contínua em $[a,b]$ é integrável à Riemann, assim como toda função limitada com um número finito de descontinuidades de salto :cite:`Rudin.1976`. Algumas funções limitadas patológicas, como a indicadora dos números racionais, não possuem integral de Riemann; a integral de Lebesgue (:numref:`sec_mdl-calculus-further-reading`) estende a integração a elas, coincidindo com a integral de Riemann sempre que esta última existe.

<!--en:4ff489cd-->
Duas propriedades elementares decorrem diretamente da definição e sustentarão as demonstrações a seguir. Primeiro, a integral é **monótona**: se $f\le g$ em todo $[a,b]$, então toda soma pontilhada de $f$ é menor ou igual à soma pontilhada correspondente de $g$, e passar ao limite preserva a desigualdade, resultando em $\int_a^b f\,dx\le\int_a^b g\,dx$. Segundo, ela é **aditiva em subintervalos**: para quaisquer $a\le b\le c$, $\int_a^c f\,dx=\int_a^b f\,dx+\int_b^c f\,dx$, pois qualquer partição que inclua o ponto $b$ divide-se de forma limpa em uma partição de $[a,b]$ e uma partição de $[b,c]$.

<!--en:2bba8b76-->
**O exemplo corrente.** Até chegarmos à integral gaussiana, levaremos um exemplo concreto ao longo da seção:

<!--en:776f4223-->
Veremos por que seu valor é $\tfrac12\log5$ assim que estabelecermos a regra de avaliação :eqref:`eq_mdl-ftc-eval`. A :numref:`fig_mdl-riemann` ilustra retângulos pela extremidade esquerda sob essa curva para três larguras de fatia.

<!--en:d4d913a1-->
![Retângulos pela extremidade esquerda sob $f(x)=x/(1+x^2)$ em $[0,2]$ para larguras de fatia $\epsilon=0.5$, $0.2$ e $0.05$. Cada fatia toma a altura de $f$ em sua extremidade esquerda, e as somas dos retângulos aproximam-se da área $\tfrac12\log 5$ quando $\epsilon\to0$.](../img/mdl-cal-riemann.svg)

<!--en:33d74fb0-->
Com que rapidez as somas à esquerda convergem para $\tfrac12\log5$? Para $x^2$ em $[0,1]$, o erro foi $\tfrac1{2N}=\tfrac\epsilon2$. Se a convergência de primeira ordem for típica, tornar as fatias dez vezes mais finas deve reduzir o erro por um fator de dez. Vamos conferir imprimindo o erro ao lado de $0.2\,\epsilon$.

<!--en:2246bccb-->
Cada vez que $\epsilon$ encolhe por um fator de dez, o erro também encolhe por dez, e todas as somas ficam abaixo do valor verdadeiro. A constante $0.2$ coincide exatamente com metade de $f(2)-f(0)=0.4$. Isso não é coincidência, e deduziremos a fórmula por trás disso assim que o teorema fundamental estiver estabelecido.

<!--en:20ce65d1-->
### Área com Sinal

<!--en:42f8d280-->
Retângulos abaixo do eixo horizontal têm altura negativa $f(\xi_i)<0$ e entram na soma de Riemann com sinal negativo. A integral mede, portanto, área *com sinal*: regiões em que $f<0$ contribuem negativamente, como em $\int_0^1(-1)\,dx=-1$. Por convenção, integrar da direita para a esquerda também inverte o sinal do resultado, $\int_b^a f\,dx=-\int_a^b f\,dx$. Essa convenção garante que a aditividade valha independentemente de como $a$, $b$ e $c$ estejam ordenados. A :numref:`fig_mdl-signed-area` ilustra ambas as convenções em uma única curva.

<!--en:dd655c43-->
![Área com sinal. Lóbulos acima do eixo contam positivamente e o lóbulo abaixo conta negativamente, de modo que $\int_a^b f$ totaliza as regiões sombreadas com seus sinais; inverter os limites percorre a mesma área da direita para a esquerda e troca o sinal do total.](../img/mdl-cal-signed-area.svg)

<!--en:3e4441c9-->
## O Teorema Fundamental

<!--en:8b88b7d2-->
### O Teorema

<!--en:2b543337-->
Somar fatias forneceu $\tfrac13$ para $x^2$ apenas porque $\sum i^2$ por sorte possui uma forma fechada. Para nosso exemplo corrente, a soma à esquerda é $\sum_i\epsilon\cdot i\epsilon/(1+i^2\epsilon^2)$, e nenhuma identidade algébrica a simplifica. Precisamos de uma maneira de calcular integrais sem somar fatias.

<!--en:cb3d5695-->
O avanço decisivo vem de tratar o limite superior como variável. Fixe um ponto base $a$ e defina a **função de área acumulada**

<!--en:e90860c0-->
que registra a área com sinal acumulada de $a$ até $x$. Essa única função codifica todas as integrais definidas de $f$: por aditividade, a área sobre qualquer intervalo $[x_1,x_2]$ é simplesmente a diferença entre duas áreas acumuladas,

<!--en:0cad1a8f-->
como mostrado na :numref:`fig_mdl-area-subtract`. Encontrar $F$ resolve, portanto, o problema inteiro.

<!--en:fff7de60-->
![A área sob $f$ de $x_1$ a $x_2$ como a diferença entre duas áreas acumuladas a partir do ponto base $a$ na borda esquerda do gráfico: $\int_{x_1}^{x_2} f\,dx=\int_a^{x_2} f\,dx-\int_a^{x_1} f\,dx$.](../img/mdl-cal-sub-area.svg)

<!--en:28ae0544-->
Como $F$ varia quando deslocamos $x$ ligeiramente para a direita? A :numref:`fig_mdl-ftc-sliver` mostra a área acumulada até $x$ ao lado da tira fina de largura $\epsilon$ acrescentada ao avançar para $x+\epsilon$. Essa tira é quase um retângulo de altura $f(x)$, de modo que $F(x+\epsilon)-F(x)\approx\epsilon f(x)$. Dividir por $\epsilon$ sugere que $F'(x)=f(x)$.

<!--en:235afbdb-->
![A área acumulada $F(x)$ sob $f(y)=y/(1+y^2)$ de $a=0$ até $x=1.2$ (claro), e a tira acrescentada ao avançar para $x+\epsilon$ (escuro). A tira fica próxima do retângulo tracejado de altura $f(x)$, logo $F(x+\epsilon)-F(x)\approx\epsilon f(x)$.](../img/mdl-cal-ftc-sliver.svg)

<!--en:e11e10e8-->
**Teorema (Teorema fundamental do cálculo).** *Seja $f$ integrável à Riemann em $[a,b]$, seja $F(x)=\int_a^x f(y)\,dy$ e seja $f$ contínua em um ponto $x\in(a,b)$. Então $F$ é diferenciável em $x$ e*

<!--en:168c283b-->
*Em palavras, a taxa à qual a área se acumula é igual à altura atual da curva.*

<!--en:e2549c0c-->
**Demonstração.** Desloque $x$ por $\epsilon>0$ e observe a área acrescentada. Pela :eqref:`eq_mdl-area-fn` e por aditividade, a variação é uma única tira fina,

<!--en:bd2f9058-->
Sejam $m_\epsilon = \inf_{[x,x+\epsilon]} f$ e $M_\epsilon = \sup_{[x,x+\epsilon]} f$ as cotas constantes mais justas para $f$ nessa tira; ambas são finitas porque toda função integrável é limitada. Como $m_\epsilon\le f\le M_\epsilon$ em todo $[x,x+\epsilon]$, a monotonicidade da integral prende a área da tira entre dois retângulos de largura $\epsilon$:

<!--en:54357a0c-->
Agora divida toda a expressão por $\epsilon$. Como $f$ é contínua em $x$, para qualquer $\delta>0$ todo o intervalo $[x,x+\epsilon]$ acaba ficando dentro da região em que $|f(y)-f(x)|<\delta$. Tanto $m_\epsilon$ quanto $M_\epsilon$ convergem, portanto, para $f(x)$ quando $\epsilon \to 0$, e o teorema do confronto força $\lim_{\epsilon\to 0}\frac{F(x+\epsilon)-F(x)}{\epsilon}=f(x)$. Quando $\epsilon<0$, a tira fica à esquerda de $x$, e as mesmas cotas continuam válidas com ambas as trocas de sinal se cancelando no quociente de diferenças. Esse limite é $F'(x)$. $\blacksquare$

<!--en:c0757783-->
Observe que a demonstração usou apenas monotonicidade e aditividade, as duas propriedades que lemos diretamente da definição. O teorema transforma o problema de encontrar uma área no problema de encontrar uma **primitiva** (ou antiderivada), uma função $G$ que satisfaz $G'=f$, a qual muitas vezes podemos ler diretamente na tabela de derivadas da :numref:`sec_mdl-derivative_table`. Qualquer primitiva fornece a integral definida pela **regra de avaliação**: *se $f$ é contínua em $[a,b]$ e $G'=f$ em todo $[a,b]$, então*

<!--en:b85506ac-->
Por que qualquer primitiva funciona, e não apenas $F$? Porque $F$ e $G$ compartilham a mesma derivada $f$ em $(a,b)$, de modo que sua diferença $G-F$ tem derivada nula e deve ser constante pelo teorema do valor médio (:numref:`sec_mdl-mvt`). Essa constante aditiva se cancela em $G(b)-G(a)=F(b)-F(a)=\int_a^b f\,dx$.

<!--en:8d02e0d5-->
A exigência “em todo $[a,b]$” é essencial. Como $(-1/x)'=x^{-2}$, aplicar cegamente a regra produz $\int_{-1}^1x^{-2}\,dx=[-1/x]_{-1}^1=-2$, uma resposta negativa para um integrando estritamente positivo. A regra não se aplica aqui porque $G'=f$ falha em $x=0$, onde nenhuma das duas funções está definida; na verdade, a integral diverge (:numref:`subsec_mdl-improper-integrals`).

<!--en:7a88cc9f-->
Lida de trás para frente, toda fórmula de derivação torna-se uma integral: $(y^3)'=3y^2$ fornece $\int_0^1y^2\,dy=\tfrac13$ sem uma única fatia, e $(e^t)'=e^t$ fornece $\int_0^xe^t\,dt=e^x-1$. Para nosso exemplo corrente, experimente $G(x)=\tfrac12\log(1+x^2)$. Pela regra da cadeia, $G'(x)=\tfrac12\cdot\frac{2x}{1+x^2}=\frac{x}{1+x^2}$, logo

<!--en:dda8efd9-->
confirmando o limite do qual nossas somas de Riemann estavam se aproximando.

<!--en:300688aa-->
**O erro da regra à esquerda.** A regra de avaliação também explica de onde veio a constante $0.2$ no erro da soma à esquerda. Na fatia que começa em $x_i$, uma expansão de primeira ordem fornece $f(x)\approx f(x_i)+f'(x_i)(x-x_i)$. Integrar sobre $[x_i,x_i+\epsilon]$ mostra que a área verdadeira da fatia excede seu retângulo $\epsilon f(x_i)$ em aproximadamente $\tfrac{\epsilon^2}2f'(x_i)$. Somar esses excessos triangulares sobre todas as fatias produz $\tfrac\epsilon2$ vezes uma soma à esquerda de $f'$, que aproxima $\tfrac\epsilon2\int_a^bf'\,dx=\tfrac\epsilon2(f(b)-f(a))$. Em primeira ordem em $\epsilon$,

<!--en:31ed91a8-->
Para $x^2$ em $[0,1]$, isso fornece $-\tfrac\epsilon2=-\tfrac1{2N}$, coincidindo com o termo dominante de erro que encontramos à mão. Para o exemplo corrente, $f(0)=0$ e $f(2)=0.4$ fornecem $-0.2\,\epsilon$. Essa estimativa pertence à análise numérica mais do que ao cálculo puro, mas explica o erro residual em mais três experimentos desta seção e serve como o baseline contra o qual a amostragem aleatória é avaliada na :numref:`subsec_mdl-monte-carlo`.

<!--en:d1600935-->
O teorema fundamental na verdade nos diz mais do que $\int_0^2f=G(2)-G(0)$: a função de área acumulada $F(x)$ deve ser igual a $G(x)-G(0)$ em todo $x$. Vamos verificar isso calculando $F$ como uma soma acumulada à esquerda ao longo de $[0,2]$ e comparando-a com $G(x)-G(0)$ em cada ponto da grade. As duas não coincidirão até a precisão de máquina, porque a soma à esquerda em $[0,x]$ carrega o viés $\tfrac\epsilon2\bigl(f(0)-f(x)\bigr)$. Esse viés é máximo onde $f$ atinge o pico, em $x=1$, onde $f(1)=\tfrac12$, de modo que a discrepância máxima ao longo do intervalo deve ser $\tfrac\epsilon4$.

<!--en:771398f4-->
Para cada largura de fatia, a discrepância máxima é $\tfrac\epsilon4$, exatamente como previsto. A soma acumulada acompanha a primitiva ao longo de todo o intervalo, e não apenas na extremidade direita $x=2$.

<!--en:8e74dd3a-->
### Integrais Impróprias

<!--en:6eadbc44-->
As densidades normal, exponencial e muitas outras densidades de probabilidade vivem em domínios ilimitados, ao passo que a :eqref:`eq_mdl-riemann` define integrais apenas em um intervalo finito $[a,b]$. Estendemos a definição da mesma maneira que a construímos, tomando um limite. A **integral imprópria** sobre $[a,\infty)$ é

<!--en:5dc23f38-->
a área acumulada até $b$ no limite em que $b$ cresce indefinidamente. Se esse limite existe e é finito, a integral *converge*; caso contrário, ela *diverge*. Para integrar sobre toda a reta real, dividimos $\int_{-\infty}^\infty f\,dx$ em qualquer ponto conveniente em duas integrais impróprias unilaterais, e *ambas* precisam convergir independentemente. Um limite simétrico não basta: $\int_{-b}^b x\,dx=0$ para todo $b$, mas $\int_0^\infty x\,dx=\infty$, de modo que $\int_{-\infty}^\infty
x\,dx$ não existe.

<!--en:9cf0fe3f-->
A lei de potência $x^{-s}$ (com expoente $s>0$) é o referencial padrão para decidir se uma cauda decai rápido o bastante para encerrar área finita. Aplicar a regra de avaliação em $[1,b]$ e tomar $b\to\infty$ produz

<!--en:32554d86-->
(Em $s=1$, a expressão assume a forma $0/0$; a integral definida vale $\log b$, que é o limite da fórmula quando $s\to 1$ e diverge quando $b\to\infty$.) Assim, $\int_1^\infty x^{-2}\,dx=1$, ao passo que $\int_1^\infty x^{-1}\,dx=\infty$: a linha divisória entre área finita e infinita fica exatamente em $s=1$.

<!--en:e894816c-->
Leis de potência são as distribuições canônicas de **cauda pesada** (:numref:`sec_mdl-random_variables`, que também examina como caudas pesadas afetam médias). Para uma densidade com cauda $p(x)\propto x^{-s}$, a constante normalizadora só é finita quando $s>1$, e a média, testada aplicando-se o mesmo critério a $x\cdot x^{-s}=x^{1-s}$, só é finita quando $s>2$.

<!--en:f39f6695-->
O mesmo recurso de passagem ao limite trata um integrando que explode em uma extremidade: $\int_0^1 f\,dx=\lim_{a\to0^+}\int_a^1 f\,dx$. Para a lei de potência $x^{-s}$, a condição se inverte:

<!--en:702f2a49-->
enquanto a integral diverge para $s\ge1$. Em $s=\tfrac12$, por exemplo, $x^{-1/2}$ dispara para infinito em $0$, mas a área sob ela vale apenas $2$. Perto do infinito, uma lei de potência precisa cair mais rápido que $1/x$ para ter área finita; perto de zero, precisa crescer mais devagar que $1/x$.

<!--en:b26a8fb9-->
Quando aproximamos numericamente uma integral imprópria, entram em jogo dois erros distintos: truncamos o domínio em um $b$ finito e somamos fatias de largura finita $\epsilon$. Para $\int_0^\infty e^{-x}\,dx = 1$, podemos separar os dois. Abaixo imprimimos a integral parcial exata $\int_0^b e^{-x}\,dx = 1-e^{-b}$ (obtida da primitiva $-e^{-x}$) ao lado de uma soma à esquerda com $\epsilon = 10^{-3}$.

<!--en:c1435161-->
As integrais parciais exatas convergem rapidamente para $1$: o *erro de truncamento* ao parar em $b$ vale $e^{-b}$, já abaixo da sexta casa decimal em $b=20$. As somas à esquerda, contudo, estabilizam-se perto de $1.0005$ em vez de $1$. Esse resíduo é *erro de discretização*, nosso viés da regra à esquerda $\tfrac{\epsilon}{2}\bigl(f(0)-f(b)\bigr)\to\tfrac{\epsilon}{2}=0.0005$. Em ordem dominante, os dois erros simplesmente se somam: aumentar $b$ elimina o erro de truncamento, enquanto diminuir $\epsilon$ elimina o erro de discretização.

<!--en:4c957a4a-->
### Integração por Partes

<!--en:6b0f29d6-->
Toda regra de diferenciação, lida através da regra de avaliação, gera uma regra correspondente de integração. A regra do produto torna-se a integração por partes.

<!--en:27a6f6bf-->
Para funções continuamente diferenciáveis $u$ e $v$ em $[a,b]$,

<!--en:ad961390-->
em que $[\,h(x)\,]_a^b$ abrevia $h(b)-h(a)$. A demonstração ocupa uma linha: pela regra do produto, $uv$ é uma primitiva de $u'v + uv'$, de modo que a :eqref:`eq_mdl-ftc-eval` fornece $\int_a^b (u'v + uv')\,dx = [\,u(x)v(x)\,]_a^b$, e subtrair $\int_a^b u'v\,dx$ de ambos os lados resulta na :eqref:`eq_mdl-parts`.

<!--en:7e7f1d5d-->
O que essa fórmula faz é transferir uma derivada de um fator para o outro ao custo de um termo de fronteira. Ela compensa sempre que o novo integrando $u'v$ é mais simples do que $uv'$. Escolhendo $u(x)=x$ e $v'(x)=e^{-x}$ (de modo que $u'=1$ e $v=-e^{-x}$), aplicando a :eqref:`eq_mdl-parts` em $[0,b]$ e fazendo $b\to\infty$, obtemos

<!--en:818d9f3f-->
O termo de fronteira se anula porque $x e^{-x}\to 0$ em ambos os extremos, restando a integral imprópria que acabamos de calcular. Essa integral é a média da distribuição exponencial (:numref:`sec_mdl-distributions`).

<!--en:7d820ae9-->
Como esperanças são integrais de produtos, um artifício recorrente em probabilidade e aprendizado de máquina consiste em transferir uma derivada de um fator intratável para um fator tratável. A curva em sino exibe essa técnica em sua forma mais limpa. Considere o peso não normalizado em sino $w(z)=e^{-z^2/2}$, que satisfaz $w'(z)=-z\,w(z)$. Seja $g$ continuamente diferenciável com $g(z)w(z)\to0$ quando $z\to\pm\infty$, e suponha que as duas integrais abaixo convirjam. Integrar por partes em $[-a,b]$ e depois tomar $a\to\infty$ e $b\to\infty$ separadamente produz

<!--en:49d13c7a-->
Sob o peso em sino, multiplicar por $z$ tem o mesmo efeito que diferenciar $g$. Ambas as hipóteses valem para todo polinômio $g$. Tomar $g(z)=z$ fornece $\int z^2 w\,dz=\int w\,dz$: a média de $z^2$ sob o peso em sino vale $1$, independentemente de qual seja a constante normalizadora $\int w\,dz$ (mostraremos que ela vale $\sqrt{2\pi}$ na :eqref:`eq_mdl-normal-normalizer`). Tomar $g(z)=z^3$ fornece $\int z^4 w\,dz=3\int z^2 w\,dz=3\int w\,dz$, de modo que a média de $z^4$ vale $3$. Uma vez normalizado $w$ na densidade normal padrão $p=w/\sqrt{2\pi}$, isso se torna $\mathbb{E}[g'(Z)]=\mathbb{E}[Z\,g(Z)]$, conhecida como identidade de Stein para a normal padrão. Transferir uma derivada de um fator desconhecido para um fator conhecido é também o passo-chave por trás do pareamento de escore (score matching) (:numref:`sec_mdl-score-matching-diffusion-flow`, :cite:`Hyvarinen.2005`). Em $\mathbb{R}^d$, a regra correspondente move um divergente em vez de uma derivada unidimensional; a :numref:`sec_mdl-dyn-vector-calculus` introduz o divergente, o laplaciano e essa identidade multivariável no ponto em que são necessários pela primeira vez.

<!--en:de0b02a1-->
### Substituição

<!--en:abb50eeb-->
Ler a regra da cadeia de trás para frente por meio da regra de avaliação produz a regra da substituição. Suponha que $u$ seja continuamente diferenciável em $[a,b]$ e que $f$ seja contínua em um intervalo contendo $u([a,b])$, com primitiva $G$. Pela regra da cadeia, $(G\circ u)'(x)=f(u(x))\,u'(x)$, logo

<!--en:b05fe747-->
Lida da direita para a esquerda, esta é a **fórmula de mudança de variáveis**

<!--en:ae4e6292-->
Em palavras, uma integral em $y$ pode ser reescrita como uma integral em $x$, desde que multipliquemos o integrando pelo fator local de estiramento $du/dx$. Observe que $u$ nem sequer precisa ser monótona.

<!--en:3389df6d-->
Uma única fatia fina torna transparente o fator de estiramento. Particione $[a,b]$ em fatias de largura $\epsilon$. A aplicação $u$ leva a fatia em $x$ a uma fatia de largura aproximada $\epsilon\,u'(x)$ em $y=u(x)$, onde a curva tem altura $f(y)=f(u(x))$. Sua área vale, portanto, $f(u(x))\,u'(x)\,\epsilon$, que é exatamente a grandeza somada pela integral em $x$ (:numref:`fig_mdl-rect-transform`).

<!--en:6d9d886b-->
![Uma tira fina sob a substituição $y=u(x)$. À esquerda, o lado de $x$ (o lado direito da fórmula): uma tira de largura $\epsilon$ em $x$ e altura $f(u(x))$. À direita, o lado de $y$: sua imagem, de largura $\epsilon\,u'(x)$ e mesma altura. Igualar as duas áreas exige o fator $du/dx$.](../img/mdl-cal-rect-trans.svg)

<!--en:f8f236fc-->
Na prática, a substituição funciona identificando o padrão $f(u(x))\,u'(x)$ dentro de um integrando. Em $\int_0^1 x\,e^{-x^2}\,dx$, defina $u(x)=x^2$ de modo que $u'(x)=2x$: o integrando é $\tfrac12 e^{-u(x)}u'(x)$, e

<!--en:a7c9b2bc-->
Aqui o fator $x$ forneceu o termo $u'(x)$ de que a substituição precisa. Se removermos esse $x$, restará $\int e^{-x^2}\,dx$, que não possui primitiva elementar e é exatamente a integral por trás do normalizador $1/\sqrt{2\pi}$ da curva em sino. Para calculá-la na :eqref:`eq_mdl-gaussian-integral`, obteremos o fator ausente passando para duas dimensões e mudando para coordenadas polares.

<!--en:ba1369f1-->
## Integrais Múltiplas

<!--en:8734f6e5-->
Daqui em diante citamos sem demonstração dois teoremas clássicos, ambos de :cite:`Folland.1999`: o teorema de Fubini e a fórmula multivariável de mudança de variáveis.

<!--en:09f7dd6b-->
### Integrais Duplas e o Teorema de Fubini

<!--en:ee8a7b57-->
Como nosso caminho até $\int e^{-x^2}\,dx$ passa por duas dimensões, primeiro estendemos a integração de intervalos para regiões do plano. Considere a superfície em sino bidimensional $f(x,y)=e^{-x^2-y^2}$ sobre o quadrado $[-2,2]^2$, que delimita um volume acima do plano da base. Aproximamos esse volume exatamente como aproximamos áreas: ladrilhamos a base com quadrados $\epsilon\times\epsilon$, erguemos sobre cada quadrado uma coluna de altura $f$ e somamos os volumes das colunas (:numref:`fig_mdl-bell-surface`). Para uma função $f$ em um retângulo $R=[a,b]\times[c,d]$, o limite dessas somas de caixas quando $\epsilon\to0$ é a **integral dupla** $\iint_R f(x,y)\,dx\,dy$, o volume com sinal sob a superfície.

<!--en:499ce3ba-->
![A superfície em sino $z=e^{-x^2-y^2}$ sobre o quadrado $[-2,2]^2$. Ladrilhar a base com quadrados $\epsilon\times\epsilon$ ($\epsilon=0.5$) e apoiar uma caixa de altura $f$ sobre cada um aproxima o volume sob a superfície; a coluna destacada de caixas em um $x$ fixo corresponde a uma soma interna no teorema de Fubini.](../img/mdl-cal-bell-surface.svg)

<!--en:6d0f838b-->
Como podemos calcular tal volume usando nossas ferramentas unidimensionais? Qualquer soma finita pode ser totalizada na ordem que preferirmos. Indexando os quadrados da grade por $i$ ao longo de $x$ e por $j$ ao longo de $y$, podemos somar as caixas coluna por coluna (:numref:`fig_mdl-sum-order`):

<!--en:3a56b328-->
A soma interna é a aproximação pela extremidade esquerda de $\int_c^d f(a+\epsilon i,y)\,dy$, a área da seção transversal da superfície em $x=a+\epsilon i$ (a coluna destacada na :numref:`fig_mdl-bell-surface`), e a soma externa integra essa área de fatia ao longo de $x$.

<!--en:e74d833f-->
![Totalizando uma grade de células $\epsilon\times\epsilon$ com canto $(a,c)$, indexadas por $i$ ao longo de $x$ e por $j$ ao longo de $y$. (1) Some cada coluna, para $i$ fixo, sobre $j$. (2) Some os totais das colunas da esquerda para a direita. Reordenar uma soma finita não muda nada; esse fato discreto fundamenta a integração iterada.](../img/mdl-cal-sum-order.svg)

<!--en:30e9bdcd-->
Reordenar uma soma finita em grade é elementar, mas garantir que a igualdade sobreviva ao limite $\epsilon\to0$ exige um teorema e uma hipótese. O **teorema de Fubini** afirma que, se $f$ é **absolutamente integrável** em $R$, isto é, $\iint_R|f(x,y)|\,dx\,dy<\infty$, então a integral dupla é igual a qualquer uma das duas integrais iteradas:

<!--en:efd8535c-->
Em termos geométricos, um volume pode ser calculado fatia por fatia em qualquer direção. Quando $f\ge0$, a mesma igualdade vale sem nenhuma verificação de integrabilidade, permitindo que todos os três membros sejam iguais a $+\infty$ (*teorema de Tonelli*). Densidades de probabilidade, perdas quadráticas e outros integrandos não negativos dispensam, portanto, verificação; para um integrando que muda de sinal, porém, devemos verificar primeiro que $\iint|f|<\infty$. O teorema de Fubini entra em ação sempre que marginalizamos uma variável de uma densidade conjunta ou trocamos uma esperança com outra integral.

<!--en:aaaf16c2-->
O caso particular mais comum é um integrando produto $f(x,y)=g(x)h(y)$. Como $g(x)$ é constante em relação a $y$, ele sai diretamente da integral interna, $\int_c^d g(x)h(y)\,dy=g(x)\int_c^d h(y)\,dy$, restando

<!--en:94765d32-->
Um integrando produto integra-se fator a fator. De modo crucial, o sino bidimensional fatora-se exatamente assim, $e^{-x^2-y^2}=e^{-x^2}e^{-y^2}$, e nosso cálculo da integral gaussiana abaixo apoia-se nessa observação.

<!--en:662d6769-->
A hipótese de integrabilidade absoluta não é mera formalidade. Considere $f(x,y)=(x^2-y^2)/(x^2+y^2)^2$ em $[0,1]^2$. Uma diferenciação rápida mostra que $\partial_y\bigl(y/(x^2+y^2)\bigr)=f(x,y)$, de modo que a regra de avaliação fornece $\int_0^1 f(x,y)\,dy=\frac1{1+x^2}$ para $x>0$, e integrar em relação a $x$ resulta em $\int_0^1\frac{dx}{1+x^2}=\arctan 1=\frac\pi4$. No entanto, $f(x,y)=-f(y,x)$, logo integrar na ordem inversa produz $-\frac\pi4$. As duas ordens discordam porque $\iint|f|=\infty$: perto da origem, $|f|$ cresce como o inverso do quadrado da distância, e seu volume total diverge.

<!--en:2242680f-->
Quando o domínio $D$ não é um retângulo, $\int_D f(\mathbf x)\,d\mathbf x$ é definida por *extensão por zero*: defina $f$ igual a $0$ fora de $D$ e integre sobre qualquer retângulo que contenha $D$.

<!--en:58d9221d-->
### Mudança de Variáveis em Muitas Dimensões

<!--en:5ead0ade-->
O fator unidimensional de estiramento $du/dx$ generaliza-se naturalmente para dimensões superiores, e as transformações lineares já revelam a forma que ele deve assumir. Uma transformação linear multiplica toda área ou volume pelo valor absoluto de seu determinante (:numref:`sec_mdl-linear-maps`), enquanto o sinal do determinante apenas acompanha a orientação. Por exemplo, a aplicação $\boldsymbol\phi(u,v)=(au,bv)$ com $a,b>0$ tem determinante $ab$ e estica o disco unitário (de área $\pi$) na elipse $x^2/a^2+y^2/b^2\le1$, cuja área é, portanto, $\pi ab$.

<!--en:5cd0035a-->
Localmente, uma aplicação suave não linear parece linear, tendo sua matriz jacobiana como aproximação linear; o fator de escala de volume simplesmente varia de ponto a ponto. Seja $\Omega\subseteq\mathbb{R}^n$ aberto e seja $\boldsymbol{\phi}:\Omega\to\mathbb{R}^n$ um **difeomorfismo $C^1$** sobre sua imagem: $\boldsymbol{\phi}$ é continuamente diferenciável e injetora, e sua jacobiana $\mathbf J_{\boldsymbol\phi}$ (a matriz de derivadas parciais da :numref:`sec_mdl-matrix-calculus`) satisfaz $\det\mathbf J_{\boldsymbol\phi}(\mathbf{x})\neq 0$ em todo $\Omega$. A injetividade impede que a aplicação dobre o espaço sobre si mesmo, e o determinante não nulo impede que ela achate uma região em uma dimensão menor. Sob essas condições, para qualquer $f$ absolutamente integrável,

<!--en:584659ed-->
Um cubo infinitesimal de volume $d\mathbf x$ em $\mathbf x$ é levado a um paralelepípedo infinitesimal de volume $|\det\mathbf J_{\boldsymbol\phi}(\mathbf x)|\,d\mathbf x$ em $\mathbf y=\boldsymbol\phi(\mathbf x)$, e o determinante jacobiano ajusta o integrando para compensar essa distorção local. A :numref:`fig_mdl-cov-jacobian` coloca lado a lado os retratos em uma e duas dimensões.

<!--en:6c4f198b-->
![À esquerda: a substituição unidimensional multiplica um segmento de comprimento $\epsilon$ por $u'(x)$. À direita: em duas dimensões, uma transformação linear $\boldsymbol\phi$ leva o quadrado unitário a um paralelogramo cuja área é o fator de volume $|\det\mathbf J_{\boldsymbol\phi}|$.](../img/mdl-cal-cov-jacobian.svg)

<!--en:df3cacee-->
Por que a :eqref:`eq_mdl-change_var_nd` traz o valor absoluto $|\det\mathbf J_{\boldsymbol\phi}|$ em vez de $\det\mathbf J_{\boldsymbol\phi}$? Porque o lado esquerdo integra sobre um conjunto não orientado, e não entre extremos ordenados. Em uma dimensão, a ordem dos limites carrega o sinal: se $u$ é decrescente, os limites na :eqref:`eq_mdl-change_var` ficam invertidos enquanto $u'<0$, de modo que os dois sinais negativos se cancelam e podemos equivalentemente integrar sobre o intervalo imagem com $|u'|$. Regiões em $\mathbb R^n$ não possuem ordenação natural, de modo que apenas essa forma sem sinal se generaliza.

<!--en:040fad8b-->
Quando $f$ é uma densidade de probabilidade, a :eqref:`eq_mdl-change_var_nd` informa como uma densidade se transforma sob uma aplicação suave invertível, que é exatamente como um fluxo normalizador calcula a densidade de sua saída (:numref:`sec_mdl-joint-distributions`).

<!--en:b84cc57e-->
### A Integral Gaussiana

<!--en:5186e4a4-->
A constante normalizadora $1/\sqrt{2\pi}$ da curva em sino provém da integral unidimensional $\int_{-\infty}^\infty e^{-x^2}\,dx$. Aqui o teorema fundamental não nos fornece uma forma fechada: uma primitiva certamente existe porque $e^{-x^2}$ é contínua, mas trata-se de uma função genuinamente nova que não pode ser expressa em termos de funções elementares. Surpreendentemente, a integral sobre toda a reta real ainda pode ser avaliada em forma fechada fazendo-se um desvio por duas dimensões. O argumento ocupa três etapas e é o cálculo mais elegante da seção. (Normalizada, a primitiva é a **função erro** $\operatorname{erf}(x)=\frac2{\sqrt\pi}\int_0^x
e^{-t^2}\,dt$, que tende a $1$ quando $x\to\infty$ pelo resultado que estamos prestes a demonstrar; bibliotecas padrão a fornecem como `math.erf`.)

<!--en:33d9b2c8-->
**I. Elevar ao quadrado e fatorar.** No quadrado $[-b,b]^2$, a regra do produto :eqref:`eq_mdl-fubini-product` fornece $\iint_{[-b,b]^2}e^{-x^2-y^2}\,dx\,dy=\bigl(\int_{-b}^b e^{-x^2}\,dx\bigr)^2$. Fazendo $b\to\infty$ em ambos os lados, obtemos

<!--en:bc724c0e-->
O quadrado da nossa integral unidimensional é simplesmente o volume sob o sino bidimensional, e essa superfície é rotacionalmente simétrica em torno da origem.

<!--en:fcdfe0e2-->
**II. Coordenadas polares.** A simetria rotacional convida ao uso de coordenadas polares, $\boldsymbol{\phi}(r,\theta)=(r\cos\theta, r\sin\theta)$, no conjunto aberto $\Omega=(0,\infty)\times(0,2\pi)$, onde a aplicação é injetora. Seu determinante jacobiano é

<!--en:e5f62053-->
Geometricamente, uma célula polar com lado radial $dr$ e comprimento de arco $r\,d\theta$ tem área aproximada $r\,dr\,d\theta$ (:numref:`fig_mdl-polar-cell`), refletindo o fato de que células mais distantes da origem são mais largas. De modo crucial, esse fator $r$ fornece o fator ausente $x$ do nosso exemplo de substituição $\int_0^1 x\,e^{-x^2}\,dx$.

<!--en:6f513685-->
![Uma grade polar com uma célula sombreada: lado radial $dr$ e lado em arco $r\,d\theta$, resultando em uma área aproximada $r\,dr\,d\theta$. Mudar para coordenadas polares multiplica o integrando por $|\det\mathbf J_{\boldsymbol\phi}|=r$.](../img/mdl-cal-polar-cell.svg)

<!--en:22ad8e1d-->
**III. Integrar.** Aplicando a :eqref:`eq_mdl-change_var_nd` e usando a primitiva $-\tfrac12 e^{-r^2}$ de $r e^{-r^2}$, obtemos

<!--en:5952535a-->
Tomando a raiz quadrada positiva da :eqref:`eq_mdl-gauss-square`, resulta

<!--en:d9296166-->
Assim, a área total sob $e^{-x^2}$ é $\sqrt\pi\approx 1.7725$.

<!--en:678379d4-->
Três pontos técnicos tornam esse argumento completamente rigoroso. Primeiro, como o integrando é não negativo, integrais sobre quadrados em expansão e sobre discos em expansão convergem para o mesmo limite: todo disco cabe dentro de algum quadrado e todo quadrado cabe dentro de algum disco, de modo que o formato da região crescente não importa. Segundo, a aplicação polar omite a semirreta não negativa $\theta=0$, que tem área nula e não contribui em nada para a integral. Terceiro, aplicamos a mudança de variáveis nos retângulos limitados $(0,b)\times(0,2\pi)$, onde o integrando é limitado e contínuo, e fazemos $b\to\infty$ em seguida.

<!--en:f5bd54cd-->
A constante normalizadora da normal padrão decorre agora de uma única substituição. Definindo $z=\sqrt2\,x$ na :eqref:`eq_mdl-change_var`, obtemos

<!--en:5177a623-->
Dividir o sino $e^{-z^2/2}$ por $\sqrt{2\pi}\approx 2.5066$ ajusta sua área total para $1$, dando origem à constante na densidade normal padrão.

<!--en:f6e8e65f-->
Vamos verificar numericamente a etapa I: os quadrados em expansão $[-b,b]^2$ realmente esgotam o plano e convergem para $\pi$? O código abaixo calcula a soma bidimensional em grade sobre $[-b,b]^2$ com $\epsilon=0.01$ ao lado do volume exato no quadrado $\bigl(\int_{-b}^b e^{-x^2}\,dx\bigr)^2=\pi\operatorname{erf}(b)^2$ e do valor limite $\pi$.

<!--en:a54b9382-->
As somas em grade acompanham $\pi\operatorname{erf}(b)^2$ de perto e sobem até $\pi$; em $b=3$, o volume deixado fora do quadrado já é de apenas cerca de $10^{-4}$. A concordância em quatro ou mais casas decimais com $\epsilon=0.01$ tem uma explicação simples: para um integrando par em um intervalo simétrico, o viés de primeira ordem da regra à esquerda $\tfrac\epsilon2\bigl(f(-b)-f(b)\bigr)$ anula-se identicamente.

<!--en:62dbbb81-->
Podemos agora calcular também a probabilidade normal padrão $P(-1\le Z\le1)\approx0.68$. Substituir $z=\sqrt2\,t$ transforma a área sob $p(z)=e^{-z^2/2}/\sqrt{2\pi}$ em uma função erro:

<!--en:90ddfaba-->
Ambas as perguntas que fizemos sobre a curva em sino estão agora respondidas, e o paradoxo aparente de termos $p(0)\approx 0.40$ enquanto $P(Z=0)=0$ desaparece: uma densidade mede probabilidade por unidade de comprimento, e um único ponto é um intervalo de comprimento zero.

<!--en:2db71535-->
Resta aberta uma pergunta da introdução. Treinar um modelo por meio de amostragem aleatória exige saber como uma área desse tipo varia quando um parâmetro da densidade se move e, para isso, precisamos diferenciar uma integral.

<!--en:30ac03ff-->
## Resumo

<!--en:c5d3a035-->
A integral definida é o limite de somas de fatias finas, medindo a área com sinal sob uma curva. O teorema fundamental do cálculo substitui esse limite pela primitivação: como a função de área acumulada satisfaz $F'=f$, qualquer primitiva $G$ fornece $\int_a^b f\,dx=G(b)-G(a)$. A integração por partes e a substituição são as regras do produto e da cadeia lidas de trás para frente. Em múltiplas dimensões, o teorema de Fubini reduz integrais de volume a integrais iteradas unidimensionais, e o fator de estiramento da mudança de variáveis torna-se $|\det\mathbf J_{\boldsymbol\phi}|$, a distorção local de volume; combinado com coordenadas polares, isso produz $\int_{-\infty}^\infty e^{-x^2}\,dx=\sqrt\pi$ e a constante normalizadora da normal padrão $\sqrt{2\pi}$.

<!--en:2294243a-->
## Exercícios

<!--en:70d37b4c-->
1. **Ativações como áreas acumuladas.** Seja $H$ o degrau unitário, com $H(t)=1$ para $t>0$ e $H(t)=0$ para $t\le 0$. Sejam $\phi(t)=e^{-t^2/2}/\sqrt{2\pi}$ a densidade gaussiana padrão e $\Phi(x)=\int_{-\infty}^x \phi(t)\,dt$ sua função de distribuição.
    1. Mostre que $\int_{-\infty}^{x} H(t)\,dt=\mathrm{ReLU}(x)$. Qual hipótese do teorema fundamental :eqref:`eq_mdl-ftc` falha em $x=0$? Quais são as derivadas laterais da integral nesse ponto?
    1. Escreva $\Phi(x)=\Phi(0)+\int_0^x \phi(t)\,dt$ para concluir que $\Phi'=\phi$. Em seguida, substitua $t=\sqrt2\,s$ para mostrar que $\Phi(x)=\tfrac12\bigl(1+\operatorname{erf}(x/\sqrt2)\bigr)$.
    1. A ativação GELU da :numref:`sec_mlp` é $x\Phi(x)$. Deduza sua derivada, encontre os pontos em que a derivada é máxima e mínima e avalie-a nesses pontos com `math.erf`. Em qual intervalo situa-se a inclinação da GELU, e como esse intervalo se compara com as inclinações $0$ e $1$ da ReLU?
   :exlabel:`ex_mdl-integral-calculus-activation-areas`

<!--en:06b2d838-->
1. **Caudas pesadas.** A *densidade de Pareto* com índice de cauda $\alpha>0$ é $p(x)=\alpha x^{-\alpha-1}$ para $x\ge 1$ e $p(x)=0$ caso contrário. A *densidade de Cauchy* é $p(x)=\tfrac{1}{\pi(1+x^2)}$ em $\mathbb R$.
    1. Mostre que a densidade de Pareto é normalizada para todo $\alpha>0$. Para quais valores de $\alpha$ são finitos $\mathbb{E}[X]$ e $\mathbb{E}[X^2]$? Calcule $\mathbb{E}[X]$ onde for finita.
    1. Mostre que a densidade de Cauchy é normalizada, usando a primitiva $\arctan x$ de $\tfrac{1}{1+x^2}$.
    1. Mostre que $\int_{-b}^{b} x\,p(x)\,dx=0$ para a densidade de Cauchy e todo $b>0$. Por que, apesar disso, a densidade de Cauchy não possui média segundo a definição de $\int_{-\infty}^{\infty}$ que segue a :eqref:`eq_mdl-improper`? Com que velocidade $\int_0^b x\,p(x)\,dx$ cresce com $b$?
   :exlabel:`ex_mdl-integral-calculus-heavy-tails`

<!--en:2abfc861-->
1. **Função Gama por partes.** A *função Gama* é $\Gamma(t)=\int_0^\infty u^{t-1}e^{-u}\,du$. Para $t<1$, o integrando é ilimitado em $u=0$, e a integral perto de $0$ é definida por um limite, $\int_0^1=\lim_{a\to 0^+}\int_a^1$, como na :numref:`subsec_mdl-improper-integrals`.
    1. Para quais valores de $t$ a integral converge em $u=0$? Compare a condição com o critério para $\int_0^1x^{-s}\,dx$ na :numref:`subsec_mdl-improper-integrals`.
    1. Integre por partes :eqref:`eq_mdl-parts` para um $t>0$ geral a fim de mostrar que $\Gamma(t+1)=t\,\Gamma(t)$, e conclua que $\Gamma(n+1)=n!$ para todo inteiro $n\ge 0$. Onde o argumento utiliza $t>0$? Use o resultado para calcular a variância da densidade exponencial $e^{-u}$ em $u\ge 0$, cuja média calculamos na :numref:`subsec_mdl-integration-by-parts`.
    1. Substitua $u=x^2$ e use a integral gaussiana :eqref:`eq_mdl-gaussian-integral` para calcular $\Gamma(\tfrac12)$.
    1. A regra do produto :eqref:`eq_mdl-fubini-product`, aplicada $d$ vezes, fornece $\int_{\mathbb R^d}e^{-\|\mathbf x\|^2}\,d\mathbf x=\pi^{d/2}$. Em forma polar, a mesma integral é $S_{d-1}\int_0^\infty r^{d-1}e^{-r^2}\,dr$, em que $S_{d-1}$ é a área superficial da esfera unitária em $\mathbb R^d$. Mostre que a integral radial vale $\tfrac12\Gamma(d/2)$ e deduza $S_{d-1}=2\pi^{d/2}/\Gamma(d/2)$. Integre $S_{d-1}r^{d-1}$ sobre $r\in[0,1]$ para mostrar que a bola unitária tem volume $V_d=\pi^{d/2}/\Gamma(d/2+1)$. Calcule $V_d$ para $d\in\{1,2,3,5,10,20\}$ e explique por que $V_d\to0$. Uma grade de pontos médios com três pontos por eixo no cubo $[-1,1]^{10}$ tem $3^{10}$ pontos; que fração deles cai dentro da bola unitária, e o que isso revela sobre grades em altas dimensões?
   :exlabel:`ex_mdl-integral-calculus-gamma-function`

<!--en:f960e2d3-->
1. **Trocando a ordem.** O teorema de Fubini :eqref:`eq_mdl-fubini`, aliado à extensão por zero para regiões que não são retângulos, permite escolher a ordem de integração.
    1. A integral interna de $\int_0^1\bigl(\int_y^1 e^{-x^2}\,dx\bigr)\,dy$ não possui primitiva elementar. Esboce a região triangular de integração, inverta a ordem e calcule a integral em forma fechada.
    1. Seja $X\ge 0$ com densidade $p$. Escreva $x=\int_0^x dt$ dentro de $\mathbb{E}[X]=\int_0^\infty x\,p(x)\,dx$ e troque as duas integrais para mostrar que $\mathbb{E}[X]=\int_0^\infty P(X>t)\,dt$. Por que a troca é válida mesmo quando $\mathbb{E}[X]=\infty$? Confira a fórmula na densidade $\lambda e^{-\lambda x}$ para $x\ge 0$.
   :exlabel:`ex_mdl-integral-calculus-order-of-integration`

<!--en:b46b3b27-->
1. **Normalizadores e momentos gaussianos.** O texto normaliza a normal padrão e calcula seus momentos com a identidade de Stein :eqref:`eq_mdl-stein-1d` para o peso em sino. Seja $p(x)=\tfrac{1}{\sqrt{2\pi\sigma^2}}\exp\bigl(-\tfrac{(x-\mu)^2}{2\sigma^2}\bigr)$ com $\sigma>0$.
    1. Substitua $x=\mu+\sigma z$ e use a :eqref:`eq_mdl-normal-normalizer` para mostrar que $p$ é normalizada. Quais são os valores de $\mu$ e $\sigma^2$ da densidade $\tfrac{1}{\sqrt\pi}e^{-x^2}$?
    1. Seja $X$ com densidade $p$, e seja $g$ continuamente diferenciável com $g(x)\,p(x)\to 0$ quando $x\to\pm\infty$. Use $p'(x)=-\tfrac{x-\mu}{\sigma^2}\,p(x)$ e integração por partes para mostrar que

       $$\mathbb{E}\bigl[(X-\mu)\,g(X)\bigr]=\sigma^2\,\mathbb{E}\bigl[g'(X)\bigr].$$

       Deduza que $\mathbb{E}[(X-\mu)^2]=\sigma^2$ e $\mathbb{E}[(X-\mu)^4]=3\sigma^4$.
    1. Seja $\boldsymbol\Sigma=\mathbf L\mathbf L^\top$ uma matriz de covariância $d\times d$ com $\mathbf L$ invertível. Use a mudança de variáveis $\mathbf x=\mathbf L\mathbf z$ na :eqref:`eq_mdl-change_var_nd` e a regra do produto :eqref:`eq_mdl-fubini-product` para mostrar que

       $$\int_{\mathbb R^d}\exp\bigl(-\tfrac12\mathbf x^\top\boldsymbol\Sigma^{-1}\mathbf x\bigr)\,d\mathbf x=(2\pi)^{d/2}\,(\det\boldsymbol\Sigma)^{1/2}.$$
   :exlabel:`ex_mdl-integral-calculus-gaussian-normalizers`

<!--en:f9848e28-->
[Discussões](https://d2l.discourse.group/t/414)

<!--en:ef7207b9-->
[Discussões](https://d2l.discourse.group/t/1092)

<!--en:575bcd2a-->
[Discussões](https://d2l.discourse.group/t/1093)

<!--en:575bcd2a-2-->
[Discussões](https://d2l.discourse.group/t/1093)

<!--en:27621000-->
Cálculo Integral<br>**somas de Riemann · teorema fundamental · integrais impróprias · integração por partes e substituição · teorema de Fubini · determinantes jacobianos · integral gaussiana**

<!--en:edca331b-->
::: {.slide title="Por Que Probabilidades Contínuas Exigem Integração"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:48151c5e-->
- **O paradoxo da normal padrão:** para $Z \sim \mathcal{N}(0, 1)$, a altura da densidade atinge pico em $p(0) \approx 0.40$, mas a probabilidade em um único ponto é $P(Z = 0) = 0$; apenas intervalos carregam área positiva ($P(-1 \le Z \le 1) = \int_{-1}^1 p(z)\,dz \approx 0.683$).

<!--en:75e695cd-->
- **Duas questões fundamentais:** como avaliamos integrais definidas por meio de primitivas, e por que $\int_{-\infty}^\infty e^{-z^2/2}\,dz = \sqrt{2\pi}$?

<!--en:36944eab-->
::: {.slide title="Somas de Riemann: Fatiando a Área em Retângulos Finos"}

<!--en:7bf231b4-->
[A Integral Definida]{.kicker}

<!--en:8ff882e6-->
- **Retângulos pela extremidade esquerda em $f(x) = x^2$ sobre $[0, 1]$:** dividir $[0, 1]$ em $N$ fatias de largura $\epsilon = 1/N$ produz a soma exata em forma fechada:
  $$\sum_{i=0}^{N-1} \frac{1}{N}\left(\frac{i}{N}\right)^2 = \frac{1}{3} - \frac{1}{2N} + \frac{1}{6N^2}$$
  que converge para $\tfrac{1}{3}$ com erro de primeira ordem $\approx \tfrac{1}{2N} = \tfrac{\epsilon}{2}$.

<!--en:caa36b8e-->
- **Integral de Riemann geral:** uma função limitada $f$ é **integrável à Riemann** em $[a, b]$ se toda soma de partição pontilhada $\sum_{i=1}^N f(\xi_i)(x_i - x_{i-1})$ convergir para o mesmo limite $\int_a^b f(x)\,dx$ quando a largura máxima das fatias $\|P\| \to 0$.

<!--en:dfb5bd3a-->
::: {.slide title="Erro de Discretização de Primeira Ordem das Somas à Esquerda"}

<!--en:2659a6a2-->
[Taxa de Convergência]{.kicker}

<!--en:fcb33cec-->
Em nossa integral corrente $\int_0^2 \frac{x}{1 + x^2}\,dx = \tfrac{1}{2}\log 5 \approx 0.804719$, reduzir a largura da fatia $\epsilon$ dez vezes reduz o erro da soma à esquerda dez vezes:

<!--en:f234c9c0-->
**Por que o erro vale $\tfrac{\epsilon}{2}(f(a) - f(b)) = -0.2\epsilon$:** somar o excesso triangular $\tfrac{\epsilon^2}{2}f'(x_i)$ acima de cada retângulo à esquerda produz $\tfrac{\epsilon}{2}\int_a^b f'(x)\,dx = \tfrac{\epsilon}{2}(f(b) - f(a))$.

<!--en:3780589b-->
::: {.slide title="Área com Sinal e Monotonicidade da Integral"}

<!--en:0f14c9c2-->
[Propriedades da Integral]{.kicker}

<!--en:ee3352e6-->
- **Área com sinal acima e abaixo do eixo:** lóbulos abaixo do eixo horizontal ($f(\xi_i) < 0$) entram nas somas de Riemann com altura negativa e subtraem da área total.

<!--en:e11b39e4-->
- **Limites orientados:** integrar da direita para a esquerda inverte o sinal das larguras das fatias, de modo que $\int_b^a f(x)\,dx = -\int_a^b f(x)\,dx$.

<!--en:ec2341a2-->
- **Monotonicidade:** se $f(x) \le g(x)$ em todo $[a, b]$, toda soma pontilhada de $f$ é limitada pela de $g$, logo $\int_a^b f(x)\,dx \le \int_a^b g(x)\,dx$.

<!--en:c52ad75a-->
::: {.slide title="Aditividade em Intervalos e a Função de Área Acumulada"}

<!--en:a70c85ab-->
[Área Acumulada]{.kicker}

<!--en:af432810-->
- **Aditividade em subintervalos:** qualquer partição contendo $b \in [a, c]$ divide-se em partições de $[a, b]$ e $[b, c]$, fornecendo $\int_a^c f\,dx = \int_a^b f\,dx + \int_b^c f\,dx$.

<!--en:d359362d-->
- **A função de área acumulada $F(x)$:** fixe um ponto base $a$ e trate a extremidade superior $x$ como variável:
  $$F(x) = \int_a^x f(y)\,dy$$

<!--en:64049371-->
- **Toda integral é uma diferença de $F$:** por aditividade, a área sobre $[x_1, x_2]$ é simplesmente $\int_{x_1}^{x_2} f(x)\,dx = F(x_2) - F(x_1)$.

<!--en:43974c66-->
::: {.slide title="O Teorema Fundamental do Cálculo (TFC)"}

<!--en:9cf82324-->
[Taxa de Acumulação de Área]{.kicker}

<!--en:c5b466c7-->
- **Teorema (TFC Parte 1):** seja $f$ integrável à Riemann em $[a, b]$ e defina $F(x) = \int_a^x f(y)\,dy$. Em qualquer ponto interior $x \in (a, b)$ no qual $f$ seja contínua, $F$ é diferenciável e
  $$\frac{dF}{dx}(x) = f(x)$$

<!--en:cce2750c-->
- **Demonstração pelo confronto via monotonicidade e aditividade:** deslocar $x \mapsto x+\epsilon$ ($\epsilon > 0$) acrescenta uma única tira fina $F(x+\epsilon) - F(x) = \int_x^{x+\epsilon} f(y)\,dy$. Definindo $m_\epsilon = \inf_{[x, x+\epsilon]} f$ e $M_\epsilon = \sup_{[x, x+\epsilon]} f$, a monotonicidade prende a tira entre dois retângulos:
  $$m_\epsilon \le \frac{F(x+\epsilon) - F(x)}{\epsilon} \le M_\epsilon$$
  Pela continuidade de $f$ em $x$, ambos $m_\epsilon, M_\epsilon \to f(x)$ quando $\epsilon \to 0$.

<!--en:26aad0cf-->
::: {.slide title="A Regra de Avaliação e Armadilhas com Primitivas"}

<!--en:08418c91-->
[Calculando Integrais]{.kicker}

<!--en:a4e99498-->
- **Regra de avaliação (TFC Parte 2):** se $f$ é contínua em $[a, b]$ e $G'(x) = f(x)$ para **todo** $x \in [a, b]$, então $\int_a^b f(x)\,dx = G(b) - G(a)$.

<!--en:da638df0-->
- **Exemplo corrente:** $\int_0^2 \frac{x}{1+x^2}\,dx = [\tfrac{1}{2}\log(1+x^2)]_0^2 = \tfrac{1}{2}\log 5$.

<!--en:8afaec73-->
- **Armadilha da primitiva singular:** escrever $\int_{-1}^1 x^{-2}\,dx = [-1/x]_{-1}^1 = -2$ é falso porque $-1/x$ explode em $x = 0 \in [-1, 1]$.

<!--en:fbd21dda-->
::: {.slide title="Verificando a Função de Área Acumulada em [0, 2]"}

<!--en:2997b726-->
[Verificação Numérica]{.kicker}

<!--en:8f470d3b-->
Comparar a soma acumulada pela extremidade esquerda $F(x) = \int_0^x \frac{y}{1+y^2}\,dy$ com $G(x) - G(0) = \tfrac{1}{2}\log(1+x^2)$ ao longo de toda a grade $[0, 2]$ confirma que a maior diferença ocorre em $x = 1$ (onde $f(1) = \tfrac{1}{2}$ atinge o pico) e vale $\tfrac{\epsilon}{2}f(1) = \tfrac{\epsilon}{4}$:

<!--en:df5925d0-->
::: {.slide title="Integrais Impróprias e Leis de Potência de Cauda Pesada"}

<!--en:7306033f-->
[Domínios Ilimitados e Explosões]{.kicker}

<!--en:5b390940-->
- **Limiares de convergência para leis de potência:**
  - Cauda ilimitada $\int_1^\infty x^{-s}\,dx = \frac{1}{s-1}$ converge se e somente se $s > 1$.
  - Explosão na extremidade $\int_0^1 x^{-s}\,dx = \frac{1}{1-s}$ converge se e somente se $s < 1$.

<!--en:103ddd8a-->
- **Existência de momentos em caudas pesadas ($p(x) \propto x^{-s}$):** normalizável para $s > 1$, média finita para $s > 2$ e variância finita para $s > 3$.

<!--en:b3cacb68-->
::: {.slide title="Erro de Truncamento vs. Erro de Discretização"}

<!--en:524a4b8f-->
[Armadilha de Quadratura Numérica]{.kicker}

<!--en:554f5dda-->
Aproximar uma integral imprópria $\int_0^\infty e^{-x}\,dx = 1$ em uma grade finita $[0, b]$ com largura de fatia $\epsilon = 10^{-3}$ introduz dois erros independentes — o **erro de truncamento** do domínio $e^{-b}$ e o **erro de discretização** da fatia $\tfrac{\epsilon}{2} = 0.0005$:

<!--en:ef5683e2-->
Aumentar o corte $b$ de $1$ para $20$ reduz o erro de truncamento $e^{-b}$ para abaixo de $10^{-8}$, mas a soma à esquerda estaciona em $1.000500$: levar $b \to \infty$ nunca reduz o viés de discretização $\tfrac{\epsilon}{2}(f(0) - 0) = 0.0005$.

<!--en:47fefa9b-->
::: {.slide title="Integração por Partes e Identidade de Stein"}

<!--en:56883621-->
[Invertendo a Regra do Produto]{.kicker}

<!--en:34809084-->
- **Integração por partes:** $\int_a^b u(x)v'(x)\,dx = [u(x)v(x)]_a^b - \int_a^b u'(x)v(x)\,dx$.

<!--en:35b43f13-->
- **Identidade de Stein para $w(z) = e^{-z^2/2}$ ($w' = -zw$):** integrar $g'(z)w(z)$ por partes fornece $\mathbb{E}[Z\,g(Z)] = \mathbb{E}[g'(Z)]$ para $Z \sim \mathcal{N}(0, 1)$, produzindo $\mathbb{E}[Z^2] = 1$ e $\mathbb{E}[Z^4] = 3$ sem primitivas.

<!--en:404c679e-->
::: {.slide title="Mudança de Variáveis (Substituição) em 1D"}

<!--en:4d85c067-->
[Invertendo a Regra da Cadeia]{.kicker}

<!--en:93faff63-->
- **Regra da cadeia lida ao contrário:** se $G' = f$, então $(G \circ u)'(x) = f(u(x))\,u'(x)$, de modo que a regra de avaliação fornece a **fórmula de mudança de variáveis em 1D**:
  $$\int_{u(a)}^{u(b)} f(y)\,dy = \int_a^b f(u(x))\,\frac{du}{dx}\,dx$$

<!--en:e4d8fa37-->
- **Fator geométrico de estiramento $du/dx$:** uma fatia de largura $\epsilon$ em $x$ é levada em uma fatia imagem em $y = u(x)$ de largura $\Delta y \approx u'(x)\epsilon$ e altura $f(u(x))$.

<!--en:d3a0c459-->
- **Exemplo resolvido:** em $\int_0^1 x e^{-x^2}\,dx$, definir $y = u(x) = x^2$ ($dy = 2x\,dx$) fornece o fator de derivada $u'(x)$ e resulta em $\tfrac{1}{2}\int_0^1 e^{-y}\,dy = \tfrac{1 - e^{-1}}{2} \approx 0.316$.

<!--en:727073f3-->
::: {.slide title="Integrais Duplas e Volume sob uma Superfície"}

<!--en:63c272e7-->
[Integrais Múltiplas]{.kicker}

<!--en:8a433bfe-->
- **De intervalos a retângulos $R = [a, b] \times [c, d]$:** ladrilhe o plano da base com quadrados $\epsilon \times \epsilon$ de área $\epsilon^2$, erga uma coluna vertical de altura $f(x_i, y_j)$ sobre cada célula e tome o limite quando $\epsilon \to 0$:
  $$\iint_R f(x, y)\,dx\,dy = \lim_{\epsilon \to 0} \sum_{i, j} \epsilon^2 f(x_i, y_j)$$

<!--en:0f081fb1-->
- **Volume com sinal:** assim como em 1D, regiões onde $f(x, y) > 0$ contribuem com volume positivo e regiões onde $f(x, y) < 0$ contribuem com volume negativo.

<!--en:b1b7e542-->
- **Sino gaussiano 2D:** a superfície $z = e^{-x^2 - y^2}$ sobre $[-2, 2]^2$ é rotacionalmente simétrica e fatora-se como $e^{-x^2}e^{-y^2}$.

<!--en:08014634-->
::: {.slide title="Teorema de Fubini e Fatoração de Integrais de Produtos"}

<!--en:a29e0d06-->
[Integração Iterada]{.kicker}

<!--en:e2809f9b-->
- **Teorema de Fubini:** se $f$ é **absolutamente integrável** em $R$ ($\iint_R |f| < \infty$), ou se $f \ge 0$ em toda parte (**teorema de Tonelli**), podemos calcular a integral dupla fatiando em qualquer ordem:
  $$\iint_R f(x,y)\,dx\,dy = \int_a^b\!\left(\int_c^d f(x,y)\,dy\right)dx$$

<!--en:c53c604c-->
- **Integrandos de produto separam-se completamente:** quando $f(x, y) = g(x)h(y)$, o fator interno sai da integral, de modo que $\iint_R g(x)h(y)\,dx\,dy = \bigl(\int_a^b g\,dx\bigr)\bigl(\int_c^d h\,dy\bigr)$.

<!--en:b9a1eaee-->
- **Por que $\iint |f| < \infty$ importa:** para $f(x,y) = \frac{x^2-y^2}{(x^2+y^2)^2}$ em $[0,1]^2$, $\iint |f| = \infty$ e as duas ordens discordam ($+\frac{\pi}{4}$ vs. $-\frac{\pi}{4}$).

<!--en:26d649a0-->
::: {.slide title="Mudança de Variáveis Multivariável e Determinante Jacobiano"}

<!--en:665ad500-->
[Distorção de Volume em R^n]{.kicker}

<!--en:a3a7cdc0-->
- **Do estiramento 1D $|u'(x)|$ ao fator de volume $n$-D $|\det \mathbf{J}_{\boldsymbol{\phi}}|$:** seja $\boldsymbol{\phi} : \Omega \to \mathbb{R}^n$ um difeomorfismo $C^1$ (continuamente diferenciável, injetor, com $\det \mathbf{J}_{\boldsymbol{\phi}}(\mathbf{x}) \ne 0$ em todo o aberto $\Omega$).

<!--en:d4ebffcd-->
- **Teorema de mudança de variáveis:** para qualquer $f$ absolutamente integrável,
  $$\int_{\boldsymbol{\phi}(\Omega)} f(\mathbf{y})\,d\mathbf{y} = \int_{\Omega} f(\boldsymbol{\phi}(\mathbf{x}))\,\bigl|\det \mathbf{J}_{\boldsymbol{\phi}}\bigr|\,d\mathbf{x}$$

<!--en:b8bcabae-->
- **Significado geométrico:** localmente, $\boldsymbol{\phi}$ age como sua matriz jacobiana $\mathbf{J}_{\boldsymbol{\phi}}(\mathbf{x})$, levando um cubo infinitesimal de volume $d\mathbf{x}$ a um paralelepípedo de volume $|\det \mathbf{J}_{\boldsymbol{\phi}}(\mathbf{x})|\,d\mathbf{x}$.

<!--en:47376c4d-->
::: {.slide title="Transformação de Densidades em Fluxos Normalizadores"}

<!--en:4eaa37a6-->
[Modelos Generativos Profundos]{.kicker}

<!--en:7015dbbc-->
- **Conservação de massa de probabilidade ($\mathbf{Y} = \boldsymbol{\phi}(\mathbf{X})$):** $P(\mathbf{Y} \in \boldsymbol{\phi}(\Omega)) = P(\mathbf{X} \in \Omega)$ impõe $p_{\mathbf{Y}}(\boldsymbol{\phi}(\mathbf{x}))\,|\det\mathbf{J}_{\boldsymbol{\phi}}(\mathbf{x})| = p_{\mathbf{X}}(\mathbf{x})$.

<!--en:9f20ada0-->
- **Fórmula exata de log-verossimilhança:** $\log p_{\mathbf{Y}}(\boldsymbol{\phi}(\mathbf{x})) = \log p_{\mathbf{X}}(\mathbf{x}) - \log|\det\mathbf{J}_{\boldsymbol{\phi}}(\mathbf{x})|$.

<!--en:9c46888b-->
- **Impacto arquitetural:** camadas de fluxo triangulares ou de acoplamento avaliam $\log|\det\mathbf{J}_{\boldsymbol{\phi}}|$ em $O(n)$ em vez de $O(n^3)$.

<!--en:513e765a-->
::: {.slide title="Calculando a Integral Gaussiana via Coordenadas Polares"}

<!--en:dfb5f10c-->
[O Normalizador √(2π)]{.kicker}

<!--en:b29c4bfb-->
Como $e^{-x^2}$ não possui primitiva elementar, calculamos $I = \int_{-\infty}^\infty e^{-x^2}\,dx$ elevando-a ao quadrado em uma integral 2D e mudando para coordenadas polares $\boldsymbol{\phi}(r, \theta) = (r\cos\theta, r\sin\theta)$:

<!--en:4676b943-->
- **1. Elevar ao quadrado e fatorar (Fubini):** $I^2 = \iint_{\mathbb{R}^2} e^{-x^2-y^2}\,dx\,dy$.

<!--en:d53f6f0f-->
- **2. Determinante jacobiano polar:** uma célula polar com lados $dr$ e $r\,d\theta$ tem fator de volume $|\det \mathbf{J}_{\boldsymbol{\phi}}(r, \theta)| = r(\cos^2\theta + \sin^2\theta) = r$.

<!--en:42689474-->
- **3. Integrar com o fator $r$ fornecido:**
  $$I^2 = \int_0^{2\pi}\!\!\int_0^\infty r e^{-r^2}\,dr\,d\theta = 2\pi \cdot \frac{1}{2} = \pi$$
  Tomar a raiz quadrada fornece $I = \sqrt{\pi} \approx 1.7725$.

<!--en:963c915f-->
::: {.slide title="Esgotando o Plano e Probabilidades da Normal Padrão"}

<!--en:f989df99-->
[Verificação em Código]{.kicker}

<!--en:29733ffb-->
Substituir $z = \sqrt{2}\,x$ ($dz = \sqrt{2}\,dx$) em $\int_{-\infty}^\infty e^{-x^2}\,dx = \sqrt{\pi}$ produz o normalizador da normal padrão $\int_{-\infty}^\infty e^{-z^2/2}\,dz = \sqrt{2\pi} \approx 2.5066$, além de $P(-1 \le Z \le 1) = \operatorname{erf}(1/\sqrt{2}) \approx 0.6827$:

<!--en:c6ff3f56-->
Por que as somas em grade 2D sobre $[-b, b]^2$ com $\epsilon = 0.01$ coincidem com $\pi\operatorname{erf}(b)^2$ até 6 dígitos, embora a regra à esquerda normalmente seja $O(\epsilon)$? Para um integrando par em um intervalo simétrico $[-b, b]$, o viés de primeira ordem $\tfrac{\epsilon}{2}(f(-b) - f(b))$ cancela-se identicamente a zero.

<!--en:a165e868-->
::: {.slide title="Teste de Conceitos: Cálculo Integral"}

<!--en:b6d9a92f-->
[Revisão e Prática]{.kicker}

<!--en:f1702164-->
Teste seu entendimento do teorema fundamental, da mudança de variáveis e dos momentos gaussianos:

<!--en:d7287dae-->
1. **GELU e ReLU como integrais:** sejam $\phi(t) = \frac{1}{\sqrt{2\pi}}e^{-t^2/2}$ a densidade normal padrão e $\Phi(x) = \int_{-\infty}^x \phi(t)\,dt$ sua FDA. Usando o teorema fundamental e a regra do produto, qual é a derivada da ativação $\mathrm{GELU}$ dada por $\mathrm{GELU}(x) = x\Phi(x)$?

<!--en:6cc9f463-->
2. **Trocando a ordem de integração (Fubini):** a integral interna de $\int_0^1 \bigl(\int_y^1 e^{-x^2}\,dx\bigr)\,dy$ não possui primitiva elementar. Inverta a ordem de integração sobre o triângulo $0 \le y \le x \le 1$ e calcule seu valor em forma fechada.

<!--en:bec54e73-->
3. **Normalizador gaussiano multivariado:** para uma matriz de covariância $d$-dimensional $\boldsymbol{\Sigma} = \mathbf{L}\mathbf{L}^\top$ ($\det \mathbf{L} > 0$), use $\mathbf{x} = \mathbf{L}\mathbf{z}$ para calcular $\int_{\mathbb{R}^d} \exp(-\tfrac{1}{2}\mathbf{x}^\top\boldsymbol{\Sigma}^{-1}\mathbf{x})\,d\mathbf{x}$.

<!--en:557b98b6-->
**Respostas:**

<!--en:8f1e644c-->
1. Pelo teorema fundamental, $\Phi'(x) = \phi(x)$, logo a regra do produto fornece $\mathrm{GELU}'(x) = \Phi(x) + x\phi(x)$.

<!--en:6ef9a3ae-->
2. O triângulo $0 \le y \le x \le 1$ fatia-se verticalmente como $0 \le x \le 1$ e $0 \le y \le x$: $\int_0^1 \bigl(\int_0^x e^{-x^2}\,dy\bigr)\,dx = \int_0^1 x e^{-x^2}\,dx = \tfrac{1}{2}(1 - e^{-1})$, pois a integral interna em $y$ fornece exatamente o fator ausente $x$.

<!--en:292d4801-->
3. Sob $\mathbf{x} = \mathbf{L}\mathbf{z}$, temos $|\det \mathbf{J}| = |\det \mathbf{L}| = (\det \boldsymbol{\Sigma})^{1/2}$ e $\mathbf{x}^\top\boldsymbol{\Sigma}^{-1}\mathbf{x} = \|\mathbf{z}\|_2^2$, de modo que Fubini fatora a integral em $(\det \boldsymbol{\Sigma})^{1/2}\prod_{i=1}^d \int_{-\infty}^\infty e^{-z_i^2/2}\,dz_i = (2\pi)^{d/2}(\det \boldsymbol{\Sigma})^{1/2}$.

<!--en:89076e84-->
::: {.slide title="Resumo: Caixa de Ferramentas de Cálculo Integral"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:9e71216e-->
| Teorema / técnica | Fórmula matemática | Papel em probabilidade e aprendizado profundo |

<!--en:082cdf91-->
| **Integral definida e viés** | $\int_a^b f(x)\,dx = \lim_{\|P\|\to 0}\sum_i f(\xi_i)\Delta x_i$ | O viés da soma à esquerda é $\tfrac{\epsilon}{2}(f(a)-f(b))$; anula-se em curvas simétricas |

<!--en:7954d658-->
| **Teorema fundamental (TFC)** | $\frac{d}{dx}\int_a^x f(y)\,dy = f(x)$; $\int_a^b f(x)\,dx = G(b)-G(a)$ | Substitui a soma de fatias pela primitivação ($G'=f$ em $[a,b]$) |

<!--en:ba75b645-->
| **Teste impróprio de potência** | $\int_1^\infty x^{-s}dx = \frac{1}{s-1}$ ($s>1$); $\int_0^1 x^{-s}dx = \frac{1}{1-s}$ ($s<1$) | Governa quando distribuições de cauda pesada possuem média/variância finitas |

<!--en:8c9a0c3b-->
| **Integração por partes e Stein** | $\int_a^b u v'\,dx = [uv]_a^b - \int_a^b u'v\,dx$; $\mathbb{E}[g'(Z)] = \mathbb{E}[Z g(Z)]$ | Transfere derivadas para fora de densidades desconhecidas (score matching, momentos) |

<!--en:5cb74a5b-->
| **Teorema de Fubini** | $\iint_R f\,dx\,dy = \int_a^b(\int_c^d f\,dy)dx$ ($\iint\|f\|<\infty$ ou $f\ge 0$) | Marginaliza densidades conjuntas; fatora integrais de produtos independentes |

<!--en:5083570e-->
| **Mudança de variáveis $n$-D** | $\int_{\boldsymbol{\phi}(\Omega)} f(\mathbf{y})\,d\mathbf{y} = \int_\Omega f(\boldsymbol{\phi}(\mathbf{x}))\|\det\mathbf{J}_{\boldsymbol{\phi}}(\mathbf{x})\|\,d\mathbf{x}$ | Ajusta densidades por $\log\|\det\mathbf{J}_{\boldsymbol{\phi}}\|$ em fluxos normalizadores |

<!--en:b34ba343-->
| **Integral gaussiana** | $\int_{-\infty}^\infty e^{-x^2}dx = \sqrt{\pi}$ $\implies$ $\int_{-\infty}^\infty e^{-z^2/2}dz = \sqrt{2\pi}$ | Demonstrada via coordenadas polares 2D ($\|\det\mathbf{J}\| = r$); normaliza $\mathcal{N}(0,1)$ |
