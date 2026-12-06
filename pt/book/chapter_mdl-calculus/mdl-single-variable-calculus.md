<!--en:29e87049-->
# Cálculo de Uma Variável

<!--en:0e6811d7-->
Todos os modelos da parte *Fundamentos* foram treinados por descida de gradiente. A cada passo, o otimizador avalia a perda e sua inclinação nos pesos correntes, desloca os pesos um pouco encosta abaixo e repete o processo. Como nunca inspeciona a perda em nenhum outro lugar, cada passo apoia-se em uma previsão local: supõe-se que a inclinação no ponto corrente descreva a perda a uma curta distância dali. Quão precisa é essa previsão e quão grande é o passo que ela pode sustentar com segurança?

<!--en:18aef9f4-->
Um único peso já mostra como é a resposta. Considere um exemplo de treinamento, um peso escalar $w$ e a perda logística $\ell(w)=\log(1+e^{-w})$. Em $w=0$, a perda vale $0.693147$ e sua inclinação é $-\tfrac12$. Se movermos o peso para $w=0.1$, uma reta que passa por $w=0$ com essa inclinação prevê uma perda de $0.693147-0.05=0.643147$. A perda real é $0.644397$, de modo que a previsão linear erra por apenas $0.00125$. Notavelmente, essa pequena diferença tem uma estrutura simples: até os dígitos mostrados, ela vale $\tfrac12\cdot\tfrac14\cdot0.1^2$, em que o fator $\tfrac14$ mede quão acentuadamente o gráfico de $\ell$ se curva em $w=0$. A inclinação faz a previsão, e a curvatura nos diz quão rapidamente essa previsão se desvia à medida que o passo cresce. Deduziremos ambas as constantes em breve, assim que tivermos em mãos as regras de diferenciação.

<!--en:388165f1-->
Esta seção desenvolve o modelo local de reta a partir da primeira derivada e o estende, usando a segunda derivada, a uma parábola que também captura a curvatura. Três resultados ancoram o desenvolvimento: o teorema do valor médio, que conecta inclinações em pontos a variações ao longo de intervalos; o resto de Lagrange, que limita o erro tanto da reta quanto da parábola; e o lema da descida, que transforma um limitante sobre a curvatura em um tamanho de passo seguro garantido para a descida de gradiente. Também encontramos o método de Newton e a quina de $\mathrm{ReLU}$, onde não existe reta tangente, mas a retropropagação ainda precisa retornar um número. Aqui estudamos todas essas ideias em uma variável; sua teoria de otimização multivariável pertence ao :numref:`chap_mdl-optimization`.

<!--en:983f1702-->
Anteriormente, a :numref:`sec_calculus` introduziu a derivada, listou as regras de diferenciação e utilizou a diferenciação automática como ferramenta prática. Aqui revisamos brevemente essas regras e nos concentramos nas demonstrações, na intuição geométrica e nos limitantes de erro. Se você já estiver confortável com as regras de diferenciação, pode pular diretamente para a :numref:`sec_mdl-mvt`. Uma variável é o ponto de partida natural porque toda perda multivariável a contém: manter todos os pesos de $\ell(w_1,\ldots,w_n)$ fixos exceto $w_i$ produz uma fatia unidimensional, e o cálculo de uma variável é o estudo de tais fatias.

<!--en:2a77d3bc-->
Nosso exemplo recorrente ao longo desta seção é a função *softplus*, $s(x)=\log(1+e^{x})$. Ela é a fatia de uma variável $\log(e^0+e^x)$ da função log-soma-exp usada em todo este capítulo, e a perda logística acima é simplesmente $\ell(w)=s(-w)$.

<!--en:b08e5552-->
## A Derivada

<!--en:5e2b1fe9-->
### O Quociente de Diferenças

<!--en:af2dbbe1-->
Amplie suficientemente o gráfico de uma função suave $f$ perto de um ponto $x$, e a curva torna-se indistinguível de uma reta (:numref:`fig_mdl-zoom-sequence`). A inclinação dessa reta é a derivada.

<!--en:5a188680-->
![A curva $\sin(x^x)$ perto de $x_0=2$, mostrada em janelas de meia-largura $0.6$, $0.06$ e $0.006$. À medida que a janela encolhe, a curva (contínua) torna-se indistinguível de sua reta tangente (tracejada).](../img/mdl-cal-zoom-sequence.svg)

<!--en:05e03581-->
Para capturar essa inclinação algebricamente, seguimos a :numref:`sec_calculus` e começamos com a reta *secante* que passa por $(x, f(x))$ e $(x+\epsilon, f(x+\epsilon))$. Sua inclinação é o *quociente de diferenças* $\bigl(f(x+\epsilon)-f(x)\bigr)/\epsilon$. À medida que $\epsilon$ encolhe em direção a zero, a secante gira em direção à reta tangente (:numref:`fig_mdl-secant-to-tangent`).

<!--en:19e73bf2-->
![O quociente de diferenças é a inclinação da secante que passa por $(x, f(x))$ e $(x+\epsilon, f(x+\epsilon))$. Quando $\epsilon \to 0$, essa inclinação aproxima-se da inclinação tangente $f'(x)$.](../img/mdl-cal-secant-to-tangent.svg)

<!--en:35157219-->
Quão pequeno $\epsilon$ deve ser para que a inclinação da secante seja um substituto confiável da inclinação tangente? Infelizmente, não existe um limiar universal: tudo depende inteiramente da função. Considere o polinômio $f(x) = x^2 + 1701(x-4)^3$, cuja inclinação verdadeira em $x=4$ é $8$, e observe quão lentamente a inclinação da secante se estabiliza conforme $\epsilon$ diminui.

<!--en:46ce501a-->
Em $\epsilon=0.1$, a inclinação da secante é $25.11$, mais de três vezes o limite verdadeiro, e os valores impressos só se estabilizam perto de $8$ quando $\epsilon$ atinge $0.001$. Expandir $f(4+\epsilon)-f(4)=8\epsilon+\epsilon^2+1701\epsilon^3$ mostra o motivo: o quociente de diferenças é igual a $8+\epsilon+1701\epsilon^2$, de modo que o termo cúbico soma $17$ em $\epsilon=0.1$, mas apenas $1.7\times10^{-7}$ em $\epsilon=10^{-5}$. O coeficiente grande atrasa a aproximação ao limite sem alterá-lo. A diferenciação automática contorna completamente esse problema: ela nunca escolhe um $\epsilon$, aplicando diretamente as regras de diferenciação (:numref:`sec_mdl-matrix-calculus-autodiff`).

<!--en:6ce719b2-->
### A Derivada e a Aproximação Linear

<!--en:93c5ea4e-->
A **derivada** de $f$ em $x$ é o limite das inclinações das secantes,

<!--en:24672212-->
sempre que esse limite existe, caso em que dizemos que $f$ é *diferenciável* em $x$. Para a função cúbica acima, $f'(4)=8$. Escrevemos $f'$ ou $\frac{df}{dx}$, e $\frac{d}{dx}[\ldots]$ ao diferenciar uma expressão extensa. O limite também pode deixar de existir, como ocorre para $|x|$ em $0$; voltaremos a tais quinas na :numref:`sec_mdl-tangent-fails`.

<!--en:314fa8f1-->
É instrutivo rearranjar essa definição. Seja $r(\epsilon)=f(x+\epsilon)-f(x)-\epsilon f'(x)$ o erro da previsão por reta; o limite da :eqref:`eq_mdl-der_def` diz que $r(\epsilon)/\epsilon\to0$. Escrevendo $o(\epsilon)$ para qualquer quantidade $r(\epsilon)$ que satisfaça $r(\epsilon)/\epsilon\to0$ quando $\epsilon\to0$, obtemos a **aproximação linear**

<!--en:37f67a74-->
Em palavras simples, um pequeno passo $\epsilon$ altera a saída em $\epsilon f'(x)$, a menos de um erro que se anula mais rápido do que $\epsilon$. A recíproca também vale: se $f(x+\epsilon)=f(x)+a\epsilon+o(\epsilon)$ para alguma constante $a$, então dividir por $\epsilon$ e fazer $\epsilon\to0$ prova que $f$ é diferenciável em $x$ com $f'(x)=a$. A expansão da :eqref:`eq_mdl-small_change` e o limite da :eqref:`eq_mdl-der_def` carregam, portanto, a mesma informação, e nossas demonstrações das regras da soma e da cadeia se apoiarão nessa equivalência.

<!--en:c510820e-->
Traçada como função de $x+\epsilon$, a reta $f(x)+\epsilon f'(x)$ é a *tangente* ao gráfico em $x$, o limite das secantes em rotação. Essa é a reta que previu a perda logística em $w=0.1$, e a diferença de $0.00125$ foi seu resto $o(\epsilon)$. Por si só, $o(\epsilon)$ promete muito pouco: um erro de ordem $o(\epsilon)$ poderia diminuir apenas ligeiramente mais rápido do que $\epsilon$. Aqui, no entanto, a diferença diminuiu como $\epsilon^2$ e, como veremos na :numref:`subsec_mdl-taylor-series`, o decaimento quadrático do erro é a regra para toda função duas vezes diferenciável.

<!--en:253cc5ce-->
## Calculando Derivadas

<!--en:4ab56f4d-->
Na prática, ninguém calcula derivadas tomando limites. Em vez disso, como na :numref:`sec_calculus`, combinamos uma pequena tabela de derivadas elementares com regras para somas, produtos e composições. Aqui demonstramos cada regra diretamente a partir da aproximação linear. Entre os itens da tabela, deduzimos a exponencial, o logaritmo e a regra da potência; tomamos as derivadas do seno e do cosseno, juntamente com a existência de uma base cuja exponencial tem inclinação $1$ em $0$, como conhecidas de um primeiro curso de cálculo.

<!--en:24de15c9-->
### Uma Tabela de Derivadas Comuns

<!--en:d440fdad-->
As fórmulas a seguir valem onde quer que os lados direitos estejam definidos: a regra da potência para todo $n$ real quando $x>0$ e para $n$ inteiro onde quer que $x^n$ esteja definido, e o logaritmo para $x>0$.

<!--en:b1b3a2e8-->
* **Derivada de constantes.** $\frac{d}{dx}c = 0$.

<!--en:fa15ae50-->
* **Derivada de funções lineares.** $\frac{d}{dx}(ax) = a$.

<!--en:e4eb0ccb-->
* **Regra da potência.** $\frac{d}{dx}x^n = nx^{n-1}$.

<!--en:6755a5da-->
* **Derivada de exponenciais.** $\frac{d}{dx}e^x = e^x$.

<!--en:c10bac87-->
* **Derivada do logaritmo.** $\frac{d}{dx}\log(x) = \frac{1}{x}$.

<!--en:0e7c9f1f-->
* **Derivada do seno.** $\frac{d}{dx}\sin(x) = \cos(x)$.

<!--en:f37cb09c-->
* **Derivada do cosseno.** $\frac{d}{dx}\cos(x) = -\sin(x)$.

<!--en:fb8b2403-->
A fórmula da exponencial apoia-se em uma observação de uma linha que também revela o que torna a base $e$ especial. Para qualquer $a>0$, o quociente de diferenças de $a^x$ fatora de maneira limpa como

<!--en:b70945e6-->
em que o segundo fator é simplesmente o quociente de diferenças em $0$. Assim, se $a^x$ é diferenciável em $0$ com inclinação $c_a$, então $\frac{d}{dx}a^x=c_a\,a^x$ para todo $x$: a inclinação de uma exponencial é sempre proporcional à sua altura, com uma única constante de proporcionalidade por base. Numericamente, em $\epsilon=10^{-6}$ encontramos $(2^\epsilon-1)/\epsilon=0.69315$ para a base $2$ e $(10^\epsilon-1)/\epsilon=2.30259$ para a base $10$. O número $e$ é definido como a única base cuja constante vale $1$, o que fornece imediatamente $\frac{d}{dx}e^x=e^x$. Assim que tivermos a derivada do logaritmo, a regra da cadeia identificará $c_a$ para todas as outras bases.

<!--en:41076900-->
### Regras para Combinar Derivadas

<!--en:cb555c1f-->
Uma função de perda constrói-se sobre a tabela acima usando somas, produtos, quocientes e composições. Sejam $g$ e $h$ diferenciáveis em $x$ (para a regra da cadeia, suponha que $h$ seja diferenciável em $x$ e $g$ seja diferenciável em $h(x)$). Então:

<!--en:33d9b5f5-->
* **Regra da soma.** $\frac{d}{dx}\bigl(g(x) + h(x)\bigr) = g'(x) + h'(x)$.

<!--en:891a5a0e-->
* **Regra do produto.** $\frac{d}{dx}\bigl(g(x)\, h(x)\bigr) = g(x)h'(x) + g'(x)h(x)$.

<!--en:2c86d27a-->
* **Regra do quociente.** $\frac{d}{dx}\frac{g(x)}{h(x)} = \frac{g'(x)h(x) - g(x)h'(x)}{h(x)^2}$, em que $h(x)\neq 0$.

<!--en:e1d50dcb-->
* **Regra da cadeia.** $\frac{d}{dx}g(h(x)) = g'(h(x))\, h'(x)$.

<!--en:5906e947-->
As regras da soma e do produto são diretas; apenas a regra da cadeia exige cuidado real, pois o argumento ingênuo divide por $h(x+\epsilon)-h(x)$, que pode se anular mesmo quando $\epsilon\neq 0$. Todas as demonstrações apoiam-se em um fato básico: **uma função diferenciável em $x$ é contínua em $x$**, porque $g(x+\epsilon)-g(x)=\epsilon\cdot\frac{g(x+\epsilon)-g(x)}{\epsilon}$ tende a $0\cdot g'(x)=0$ quando $\epsilon\to 0$.

<!--en:042af5eb-->
**Regra da soma.** Somar as aproximações lineares de $g$ e $h$ fornece

<!--en:515deedf-->
já que a soma de duas quantidades que se anulam mais rápido do que $\epsilon$ também se anula mais rápido do que $\epsilon$. Pela recíproca da aproximação linear, o coeficiente de $\epsilon$ é a derivada: variações de primeira ordem simplesmente se somam. $\blacksquare$

<!--en:88994f30-->
**Regra do produto.** Somar e subtrair $g(x+\epsilon)h(x)$ no numerador divide o quociente de diferenças do produto em dois quocientes que já conhecemos:

<!--en:3770ad18-->
Quando $\epsilon\to0$, a continuidade garante $g(x+\epsilon)\to g(x)$, de modo que o lado direito converge para $g(x)h'(x)+h(x)g'(x)$. $\blacksquare$

<!--en:8806c50a-->
**Regra da cadeia.** Em vez de dividir por $h(x+\epsilon)-h(x)$, inserimos a variação da função interna diretamente na aproximação linear da função externa. Como $g$ é diferenciável em $h(x)$, a razão de erro $\rho(t)=\frac{g(h(x)+t)-g(h(x))}{t}-g'(h(x))$ para $t\neq0$, estendida por $\rho(0)=0$, tende a $0$ quando $t\to0$. Para todo $t$, inclusive $t=0$, podemos portanto escrever

<!--en:544fba74-->
Agora defina $t=h(x+\epsilon)-h(x)=\epsilon h'(x)+o(\epsilon)$. Pela continuidade de $h$, $t\to0$ quando $\epsilon\to0$, de modo que $\rho(t)\to0$ também. Substituir esse $t$ resulta em

<!--en:1dac4534-->
pois todo termo além de $g'(h(x))\,\epsilon h'(x)$ contém um fator que se anula mais rápido do que $\epsilon$. Aplicar a recíproca da aproximação linear conclui a demonstração. $\blacksquare$

<!--en:2a9c5998-->
As taxas se multiplicam ao longo de uma composição. Aplicada camada a camada a uma rede neural, a regra da cadeia produz um produto de inclinações locais, e avaliar esse produto de forma eficiente é precisamente o que faz a retropropagação. A regra do quociente decorre imediatamente da aplicação das regras do produto e da cadeia a $g\cdot h^{-1}$.

<!--en:7ccbafce-->
### Funções Inversas

<!--en:656b577f-->
A regra da cadeia também diferencia uma função que desfaz outra. Uma função $g$ que satisfaz $g(f(x))=x$ para todo $x$ perto de um ponto é uma *inversa* de $f$ ali. Suponha que tal $g$ exista e seja diferenciável em $f(x)$; pelo teorema da função inversa :cite:`Rudin.1976`, que usamos sem demonstração, ambas as condições valem sempre que $f'$ é contínua e não nula perto de $x$. Diferenciar ambos os lados de $g(f(x))=x$ pela regra da cadeia fornece

<!--en:65f326dc-->
Em outras palavras, a inclinação da inversa é o recíproco da inclinação de $f$, avaliada no ponto correspondente. Geometricamente, o gráfico de $g$ é o gráfico de $f$ refletido em torno da diagonal, e refletir uma reta em torno da diagonal inverte a razão entre variação vertical e variação horizontal.

<!--en:ad47d45a-->
Como o logaritmo desfaz $e^x$, essa regra fornece $\log'(y)=1/e^{\log y}=1/y$, o quinto item de nossa tabela. Note que a condição $f'(x)\neq0$ é estritamente necessária. Para $f(x)=x^3$, temos $f'(0)=0$, de modo que a fórmula falha em $y=0$; de fato, sua inversa $x^{1/3}$ não é diferenciável em $0$, pois o quociente de diferenças $\epsilon^{1/3}/\epsilon=\epsilon^{-2/3}$ cresce ilimitadamente e o gráfico possui uma tangente vertical nesse ponto.

<!--en:3179a34a-->
Com o logaritmo em mãos, a regra da cadeia resolve os dois itens restantes da tabela. Escrever $a^x=e^{x\log a}$ fornece $\frac{d}{dx}a^x=(\log a)\,a^x$, identificando a constante $c_a=\log a$; de fato, $\log 2=0.69315$ e $\log 10=2.30259$ são as constantes que medimos numericamente acima. Da mesma forma, escrever $x^n=e^{n\log x}$ para $x>0$ produz $\frac{d}{dx}x^n=e^{n\log x}\cdot\frac{n}{x}=nx^{n-1}$ para todo $n$ real.

<!--en:09a05b26-->
### A Softplus, a Sigmoide e o Logit

<!--en:00dfccbc-->
Podemos agora aplicar essas regras à nossa função recorrente, $s(x)=\log(1+e^x)$. Usando a regra da cadeia com função externa $\log$ e função interna $1+e^x$, obtemos

<!--en:0763d7d4-->
de modo que a derivada da softplus é a *sigmoide* $\sigma$. Aplicar a regra da cadeia uma segunda vez a $\sigma(x)=(1+e^{-x})^{-1}$, com função externa $u^{-1}$ e função interna $1+e^{-x}$ de inclinação $-e^{-x}$, resulta em

<!--en:7d261c14-->
uma vez que $1-\sigma(x)=e^{-x}/(1+e^{-x})$. Como um produto $p(1-p)$ é maximizado em $p=\tfrac12$, a sigmoide é mais íngreme na origem, onde $\sigma(0)=\tfrac12$ e $\sigma'(0)=\tfrac14$. A inversa de $\sigma$ é a função *logit* $\mathrm{logit}(p)=\log\frac{p}{1-p}$, e a regra da função inversa fornece imediatamente $\mathrm{logit}'(p)=1/\sigma'(\mathrm{logit}\,p)=\frac{1}{p(1-p)}$. Em $p=\tfrac12$, isso vale $4=1/\tfrac14$, coincidindo com o recíproco da inclinação da sigmoide.

<!--en:2e93abc8-->
Podemos agora verificar as duas constantes do exemplo inicial da perda logística. Como $\ell(w)=s(-w)$, a regra da cadeia fornece $\ell'(w)=-\sigma(-w)$, logo $\ell'(0)=-\tfrac12$. Diferenciar mais uma vez fornece $\ell''(w)=\sigma(-w)\bigl(1-\sigma(-w)\bigr)$ e, portanto, $\ell''(0)=\tfrac14$, a curvatura na origem. Vamos verificar numericamente se a diferença entre $\ell(\epsilon)$ e sua aproximação linear $\ell(0)-\tfrac12\epsilon$ de fato diminui como $\epsilon^2$ com constante dominante $\tfrac12\ell''(0)=\tfrac18$.

<!--en:e2bbc221-->
Com efeito, a diferença cai cem vezes sempre que reduzimos $\epsilon$ por um fator de dez, e $\text{gap}/\epsilon^2$ estabiliza-se em $0.125=\tfrac12\ell''(0)$. O erro da aproximação linear é de fato de segunda ordem, com uma constante dominante governada pela curvatura. Note também que a primeira linha imprime $0.1249$ em vez de $0.1250$: a diferença não é exatamente $\epsilon^2/8$, e a :numref:`subsec_mdl-taylor-series` identificará o termo de ordem superior responsável por essa pequena discrepância.

<!--en:71a2fedb-->
Até aqui, todos os cálculos viveram em uma vizinhança infinitesimal de um único ponto. Perguntar o que a inclinação nos diz sobre uma função ao longo de um intervalo inteiro é uma questão de outra natureza.

<!--en:72edb73a-->
## O Teorema do Valor Médio

<!--en:c50150f1-->
Em otimização, agimos rotineiramente com base em duas intuições: uma inclinação positiva significa que a função está subindo, e um ponto onde a inclinação se anula é um candidato a mínimo. A descida de gradiente apoia-se em ambas. Ainda assim, cada afirmação infere o comportamento de $f$ ao longo de um intervalo a partir de sua derivada em pontos individuais, e nenhuma das duas está embutida na definição de derivada. Demonstramos primeiro a segunda afirmação, por ser a mais simples.

<!--en:66f1e951-->
**Lema (Fermat).** *Se $f$ atinge um máximo local ou um mínimo local em um ponto interior $\xi$ de um intervalo e é diferenciável em $\xi$, então $f'(\xi)=0$.*

<!--en:1101632f-->
**Demonstração.** Em um máximo local, $f(\xi + \epsilon) - f(\xi) \le 0$ para todo $\epsilon$ suficientemente pequeno de qualquer sinal. O quociente de diferenças é, portanto, $\le 0$ para $\epsilon > 0$ e $\ge 0$ para $\epsilon < 0$. Como $f$ é diferenciável em $\xi$, ambos os limites laterais devem ser iguais a $f'(\xi)$, e o único número que é simultaneamente $\le 0$ e $\ge 0$ é zero. O caso de um mínimo local segue pelo mesmo argumento com as desigualdades invertidas. $\blacksquare$

<!--en:d2e325ce-->
A primeira intuição requer uma ferramenta mais profunda: o teorema do valor médio. Todos os limitantes de erro no restante desta seção são obtidos aplicando esse teorema a uma função auxiliar bem escolhida. Geometricamente (:numref:`fig_mdl-mvt`), ele afirma que a corda que une as extremidades do gráfico sobre $[a,b]$ é paralela à reta tangente em algum ponto interior.

<!--en:987cf67a-->
![Ao longo do intervalo de $a$ até $b$, a corda secante que passa pelas extremidades tem inclinação igual à taxa média de variação; o teorema do valor médio garante que algum ponto interior $\xi$ possui uma tangente com essa mesma inclinação, paralela à corda.](../img/mdl-cal-mvt.svg)

<!--en:960c50e5-->
Em um exemplo simples como $f(x)=x^2$ sobre $[0,2]$, a corda tem inclinação $(4-0)/2=2$, e a inclinação tangente $f'(\xi)=2\xi$ coincide com ela no ponto médio $\xi=1$. Note, porém, que o teorema realmente exige diferenciabilidade em todos os pontos interiores. O valor absoluto $|x|$ em $[-1,1]$ satisfaz $f(-1)=f(1)$, de modo que sua corda é horizontal, mas nenhum ponto interior tem inclinação $0$: a inclinação é $-1$ à esquerda, $+1$ à direita e indefinida em $0$.

<!--en:a559f814-->
**Proposição (teorema do valor médio).** *Se $f$ é contínua em $[a,b]$ e diferenciável em $(a,b)$, então existe um ponto $\xi \in (a,b)$ tal que*

<!--en:4bbc1d15-->
**Demonstração.** Considere primeiro o caso plano $f(a) = f(b)$, conhecido como teorema de Rolle. Invocamos um resultado fundamental da análise real, o **teorema do valor extremo**: uma função contínua em um intervalo fechado atinge tanto um máximo quanto um mínimo :cite:`Rudin.1976`. Se ambos os extremos ocorrerem nas extremidades, então $f$ é constante e $f' \equiv 0$ em todo o interior. Caso contrário, pelo menos um extremo ocorre em um ponto interior $\xi$, onde $f'(\xi)=0$ pelo lema de Fermat.

<!--en:c2455f66-->
Para o caso geral, subtraímos a corda para nivelar as extremidades. Defina a função inclinada $\tilde f(x) = f(x) - \frac{f(b)-f(a)}{b-a}(x - a)$. Como $\tilde f(a) = \tilde f(b) = f(a)$, o teorema de Rolle fornece um ponto interior $\xi$ com $\tilde f'(\xi) = 0$, que se rearranja diretamente para a :eqref:`eq_mdl-mvt`. $\blacksquare$

<!--en:4ccf1fe5-->
Em palavras, a taxa média de variação ao longo de um intervalo é sempre realizada como uma taxa instantânea de variação em algum ponto de seu interior. Duas consequências aparecerão repetidamente ao longo do capítulo:

<!--en:69e0c45d-->
1. *Se $f'>0$ em um intervalo, então $f$ é estritamente crescente nele.* Para quaisquer $x_1<x_2$ no intervalo, a :eqref:`eq_mdl-mvt` fornece $f(x_2)-f(x_1)=f'(\xi)(x_2-x_1)>0$ para algum $\xi$ entre eles. Pelo mesmo raciocínio, $f'<0$ implica que $f$ é estritamente decrescente, e $f'=0$ implica que $f$ é constante.

<!--en:9db76619-->
2. *Se $f'<0$ em $(x_0-\delta,x_0)$ e $f'>0$ em $(x_0,x_0+\delta)$ para algum $\delta>0$, e $f$ é contínua em $x_0$, então $x_0$ é um mínimo local estrito.* Aplicar a primeira consequência de cada lado mostra que $f$ desce até $x_0$ pela esquerda e sobe a partir dele pela direita.

<!--en:c6869431-->
Voltando à nossa função recorrente, $s'=\sigma>0$ em toda parte, de modo que a softplus é estritamente crescente em todo $\mathbb R$.

<!--en:695cb818-->
## Descida de Gradiente em Uma Variável

<!--en:6d3aae13-->
### O Passo da Descida de Gradiente

<!--en:614f0fa7-->
A aproximação linear prevê como $f$ responde a qualquer pequeno passo $\epsilon$: $f(x+\epsilon)\approx f(x)+\epsilon f'(x)$. Para diminuir $f$, devemos escolher $\epsilon$ com sinal oposto ao da inclinação. Definindo $\epsilon=-\eta f'(x)$ para um *tamanho de passo* positivo $\eta>0$, o modelo linear prevê a variação

<!--en:077e7236-->
que é estritamente negativa sempre que $f'(x)\neq0$. Independentemente de a inclinação ser positiva ou negativa, dar um passo no sentido oposto reduz o modelo linear em uma quantidade proporcional ao quadrado da inclinação (:numref:`fig_mdl-gd-step`).

<!--en:701cb6a7-->
![Um passo de descida de gradiente em uma bacia 1-D. Em $x$, a reta tangente tem inclinação $f'(x)$; o passo $-\eta f'(x)$ move-se no sentido oposto à inclinação e aterrissa em $x - \eta f'(x)$, mais abaixo na curva, com queda igual a $\eta f'(x)^2$ em primeira ordem.](../img/mdl-cal-gd-step.svg)

<!--en:14aca6f3-->
Iterar essa atualização resulta na **descida de gradiente** unidimensional:

<!--en:f2cd3b8b-->
Cada passo move-se contra a inclinação local, e a iteração estaciona em um *ponto estacionário*, onde $f'(x_t)=0$. Em uma rede neural, cada coordenada da atualização dos pesos $w_i\leftarrow w_i-\eta\,\partial\ell/\partial w_i$ assume essa forma, com todas as coordenadas atualizadas simultaneamente. Em nossa perda logística começando em $w=0$, a inclinação é $\ell'(0)=-\tfrac12$, de modo que um passo de tamanho $\eta$ move o peso por $\epsilon=\eta/2$ e prevê uma queda na perda de $\eta/4$.

<!--en:cd600299-->
Note uma limitação evidente do modelo linear: sua variação prevista $-\eta f'(x)^2$ é negativa para todo $\eta > 0$, por maior que seja. Na realidade, um passo grande demais pode ultrapassar o mínimo e aterrissar mais alto do que onde começou. A reta tangente não pode nos alertar sobre esse perigo porque não sabe nada sobre como a curva se encurva. A bacia mais simples, $f(x)=x^2$, já revela onde a previsão linear falha.

<!--en:623fecc3-->
### O Caso Quadrático

<!--en:78333258-->
Para $f(x)=x^2$, a inclinação é $f'(x)=2x$, de modo que a atualização da descida de gradiente simplifica-se para

<!--en:46b38a21-->
Cada passo multiplica o iterado atual pelo mesmo fator $1-2\eta$, resultando na forma fechada $x_t=(1-2\eta)^t x_0$. Os iterados convergem, portanto, para o mínimo $x = 0$ se e somente se $|1 - 2\eta| < 1$, isto é, $0 < \eta < 1$. Dentro dessa faixa convergente, um $\eta$ pequeno avança monotonicamente até $0$, $\eta = \tfrac12$ atinge o mínimo em um único passo e $\tfrac12 < \eta < 1$ ultrapassa o mínimo e oscila para dentro. Exatamente na fronteira $\eta = 1$, os iterados saltam indefinidamente entre $+x_0$ e $-x_0$ e, para $\eta > 1$, explodem.

<!--en:86cb8db4-->
Vamos executar dez passos a partir de $x_0=1$ para cinco tamanhos de passo, um de cada regime, a fim de observar essas trajetórias lado a lado.

<!--en:e6f7804e-->
Os valores impressos coincidem com as potências em forma fechada $(1-2\eta)^{10}$: o passo cauteloso $\eta=0.05$ desceu lentamente apenas até $0.349$, $\eta=0.9$ desceu em zigue-zague até $0.107$, $\eta=1$ está de volta exatamente em $1$ e $\eta=1.1$ já divergiu para $6.19$. Note que o limiar de estabilidade $\eta=1$ é igual a $2/f''$, pois $f''\equiv2$ para $x^2$. Como veremos na :numref:`subsec_mdl-descent-lemma`, isso não é coincidência: qualquer limitante $L$ sobre a curvatura fornece o limiar seguro de tamanho de passo $2/L$ para toda função suave.

<!--en:e257ac00-->
## Curvatura e Séries de Taylor

<!--en:ac0ef235-->
Até onde podemos confiar na aproximação linear, e quão grande um tamanho de passo permanece seguro? Ambas as perguntas dependem da rapidez com que a própria inclinação muda.

<!--en:85cfe629-->
### A Segunda Derivada

<!--en:64e5738d-->
Como $f'$ é ela própria uma função de $x$, podemos diferenciá-la novamente. O resultado é a *segunda derivada*, $f''=\frac{d^2f}{dx^2}=\frac{d}{dx}\bigl(\frac{df}{dx}\bigr)$, que mede a taxa de variação da inclinação. Repetir esse processo $n$ vezes produz a $n$-ésima derivada,

<!--en:43706672-->
Geometricamente, $f''>0$ significa que a inclinação está crescendo, de modo que o gráfico se curva para cima como uma tigela; $f''<0$ significa que a inclinação está decrescendo, de modo que o gráfico se curva para baixo como uma cúpula. Em um ponto estacionário, esse sinal distingue um mínimo local de um máximo local.

<!--en:f6955fbe-->
**Proposição (teste da segunda derivada).** *Seja $f'(x_0)=0$ e suponha que $f''(x_0)$ exista. Se $f''(x_0)>0$, então $x_0$ é um mínimo local estrito; se $f''(x_0)<0$, é um máximo local estrito.*

<!--en:181a40a8-->
**Demonstração.** Como $f'(x_0)=0$, a definição de $f''(x_0)$ se simplifica para $f''(x_0)=\lim_{\epsilon\to0}f'(x_0+\epsilon)/\epsilon$. Se esse limite é positivo, então o quociente $f'(x_0+\epsilon)/\epsilon$ deve ser positivo para todo $\epsilon\neq0$ suficientemente pequeno. Logo, $f'(x_0+\epsilon)$ tem o mesmo sinal de $\epsilon$: negativo logo à esquerda de $x_0$ e positivo logo à direita. Pela segunda consequência do teorema do valor médio, $x_0$ é um mínimo local estrito. O caso $f''(x_0)<0$ segue de modo idêntico com todos os sinais invertidos. $\blacksquare$

<!--en:a3a17861-->
Repare onde ocorreu o trabalho essencial nessa demonstração: transformar um padrão local de sinais de $f'$ em um mínimo sobre um intervalo exige o teorema do valor médio. Observe também que o teste certifica apenas uma vizinhança de $x_0$, não todo o domínio. Quando passarmos a muitas variáveis, os sinais dos autovalores da matriz de segundas derivadas desempenharão esse mesmo papel.

<!--en:62c75d6e-->
![O teste da segunda derivada. Linhas: $f''(0)>0$ (uma tigela, mínimo), $f''(0)<0$ (uma cúpula, máximo) e $f''(0)=0$, caso em que $x^3$, $x^4$ e $-x^4$ compartilham $f'(0)=f''(0)=0$, mas têm um ponto de inflexão, um mínimo e um máximo em $0$. Colunas: $f''$, $f'$, $f$.](../img/mdl-cal-second-derivative-1d.svg)

<!--en:e12571e4-->
Quando $f''(x_0)=0$ em um ponto estacionário, o teste nada informa (:numref:`fig_mdl-second-derivative-test`, linha inferior): $x^3$, $x^4$ e $-x^4$ satisfazem todas $f'(0)=f''(0)=0$, mas $0$ é um ponto de inflexão para a primeira, um mínimo para a segunda e um máximo para a terceira; derivadas de ordem superior decidem tais pontos estacionários planos.

<!--en:be472720-->
### O Polinômio de Taylor

<!--en:dc8cff66-->
A reta tangente coincide com o valor e a inclinação de $f$ em um ponto base $x_0$. Para capturar também a curvatura, podemos ajustar uma parábola. Uma função quadrática geral $q(x)=ax^2+bx+c$ tem derivadas

<!--en:817a7b36-->
de modo que sua curvatura é a constante $2a$. Igualar a curvatura de $f$ em $x_0$ fixa $a=f''(x_0)/2$, e igualar o valor e a inclinação fixa $b$ e $c$. Para $f(x) = \sin(x)$, em que $\sin'=\cos$ e $\sin''=-\sin$, a parábola de melhor ajuste em $x_0$ é

<!--en:9c1bdaba-->
Como essa parábola acompanha a curvatura da curva seno, ela permanece precisa em um intervalo visivelmente mais amplo do que a reta tangente (:numref:`fig_mdl-best-parabola`, traçada em um ponto base em que $\sin x_0\neq0$ para que a parábola tenha curvatura não nula).

<!--en:d2daa1d7-->
![A curva seno com seus dois modelos locais em $x_0$: a reta tangente coincide em valor e inclinação, enquanto a melhor parábola também coincide em curvatura e permanece precisa em um intervalo mais amplo.](../img/mdl-cal-best-parabola.svg)

<!--en:e8260767-->
Para nossa função recorrente em $x_0=0$, os valores $s(0)=\log2$, $s'(0)=\tfrac12$ e $s''(0)=\tfrac14$ produzem a melhor parábola $\log2+\tfrac{x}{2}+\tfrac{x^2}{8}$. Seu coeficiente quadrático $\tfrac18$ é a constante exata para a qual $\text{gap}/\epsilon^2$ convergiu na perda logística $\ell(w)=s(-w)$.

<!--en:810c233e-->
A mesma ideia se estende a qualquer grau $n$. O **polinômio de Taylor** de grau $n$ de $f$ em $x_0$ é

<!--en:461077b1-->
que é o único polinômio de grau no máximo $n$ cujo valor e primeiras $n$ derivadas coincidem com os de $f$ em $x_0$. Os fatoriais aparecem porque diferenciar $(x-x_0)^i$ exatamente $i$ vezes em $x_0$ produz $i!$, enquanto todos os outros termos se anulam. Nessa notação, $P_1$ é a reta tangente e $P_2$ é a melhor parábola. Para $e^x$ em $x_0=0$, em que toda derivada é igual a $1$, obtemos $P_n(x)=\sum_{i=0}^n x^i/i!$, e cada novo termo permite que o polinômio acompanhe de perto a curva exponencial um pouco mais longe da origem. Para saber exatamente até onde podemos confiar em $P_n$ e quão rápido seu erro cresce além dessa faixa, precisamos de uma fórmula explícita para o resto.

<!--en:3a895ef2-->
### O Resto de Lagrange

<!--en:d8f641d1-->
O teorema do valor médio fornece uma fórmula exata para o erro de $P_n$, expressa em termos de um único ponto interior desconhecido. Esse é o resultado central da seção: tanto o lema da descida quanto a taxa de convergência quadrática de Newton decorrem de seu caso $n=1$.

<!--en:a737bd70-->
**Proposição (resto de Lagrange).** *Se $f$ é $(n+1)$ vezes diferenciável em um intervalo aberto que contém $x_0$ e $x$, com $x\neq x_0$, então*

<!--en:c8c93c52-->
*para algum $\xi$ estritamente entre $x_0$ e $x$. Observe que o caso $n = 0$ recupera o teorema do valor médio, $f(x) = f(x_0) + f'(\xi)(x - x_0)$.*

<!--en:0dbffda6-->
**Demonstração.** O único passo engenhoso é escolher a função auxiliar adequada; tudo depois disso é diferenciação direta. Fixe $x$ e trate o ponto base $t$ como a variável: para $t$ entre $x_0$ e $x$, defina

<!--en:9606649a-->
que é o erro em $x$ do polinômio de Taylor centrado em $t$, menos um termo da forma que esperamos que esse erro tenha. Escolha a constante $M$ de modo que $G(x_0)=0$. A demonstração termina agora em três passos.

<!--en:96a69a50-->
Primeiro, $G$ se anula em ambos os extremos. Nossa escolha de $M$ garante $G(x_0)=0$, enquanto $G(x)=0$ porque toda potência positiva de $(x-t)$ se anula em $t=x$ e o termo $k=0$ deixa $f(x)-f(x)=0$. O teorema de Rolle garante, portanto, um ponto $\xi$ estritamente entre $x_0$ e $x$ no qual $G'(\xi)=0$.

<!--en:b09aec8f-->
Segundo, diferencie $G(t)$ em relação a $t$. Pela regra do produto, cada parcela com $k\geq1$ contribui com

<!--en:664954c3-->
para $G'(t)$, enquanto o termo $k=0$ contribui com $-f'(t)$. Termos adjacentes se cancelam aos pares (a soma é telescópica), restando apenas a derivada de maior ordem e a derivada do termo com $M$:

<!--en:b18a25d9-->
Terceiro, avalie em $t=\xi$. Como $\xi$ está estritamente entre $x_0$ e $x$, temos $(x-\xi)^n\neq0$, de modo que $G'(\xi)=0$ força $M=f^{(n+1)}(\xi)$. Substituindo isso de volta em $G(x_0)=0$, obtemos a :eqref:`eq_mdl-lagrange`. $\blacksquare$

<!--en:0c4020b7-->
O resto tem exatamente o formato do próximo termo do polinômio de Taylor, exceto pelo fato de que a $(n+1)$-ésima derivada é avaliada em um ponto interior desconhecido $\xi$, em vez de em $x_0$. Sempre que $f^{(n+1)}$ permanece limitada perto de $x_0$, o erro escala, portanto, como $|x-x_0|^{n+1}$: cada derivada adicional igualada eleva a ordem de precisão em uma unidade.

<!--en:2854117f-->
Testemos isso em nossa função recorrente. Para a softplus, $s'''=\sigma(1-\sigma)(1-2\sigma)$ se anula em $0$ e $s''''(0)=-\tfrac18$, resultando no polinômio de quarto grau

<!--en:9b5ef4e3-->
Em $x=0.5$, esse polinômio vale $0.974072$ contra o valor verdadeiro $s(0.5)=0.974077$, um erro de apenas $5\times10^{-6}$. Na verdade, o erro é ainda menor do que uma estimativa em $x^5$ sugeriria, porque $s(x)-\tfrac{x}{2}=\log\bigl(2\cosh\tfrac{x}{2}\bigr)$ é uma função par, de modo que todos os termos ímpares de ordem superior se anulam e o próximo termo não nulo é de sexta ordem. Esse termo quártico também explica por que nosso código anterior imprimiu $0.1249$ em vez de $0.1250$ para $\epsilon=0.1$: estávamos observando $\tfrac18-\tfrac{\epsilon^2}{192}=0.12495$.

<!--en:76b8aaa6-->
Podemos verificar a escala em $h^{n+1}$ diretamente em código. Se o erro de pior caso de $P_n$ na janela $|x|\le h$ se comporta como $h^{n+1}$, reduzir $h$ pela metade deve dividir o erro máximo por $2^{n+1}$: por $4$ para a reta tangente, por $8$ para a parábola e por $16$ para o polinômio cúbico. Verifiquemos essa previsão em $e^x$ para $x_0=0$.

<!--en:be6252a3-->
As razões medidas de fato ficam próximas de $4$, $8$ e $16$, e no gráfico log–log as três curvas de erro aparecem como retas com inclinações $2$, $3$ e $4$, coincidindo com $n+1$. As razões superam ligeiramente os valores teóricos nas janelas mais largas porque o fator $e^{\xi}$ no resto é maior ali.

<!--en:7aaf925c-->
O resto de Lagrange também responde quando a série de Taylor infinita reproduz a própria função. Para $e^x$, toda derivada é igual a $e^x$, de modo que a :eqref:`eq_mdl-lagrange` em torno de $x_0=0$ fornece

<!--en:5449b527-->
Para qualquer $x$ fixo, o lado direito tende a zero quando $n\to\infty$ porque os fatoriais acabam superando as potências. Logo,

<!--en:bb1df70a-->
em todo $\mathbb R$. Cuidado, porém: ter infinitas derivadas não garante que uma função seja igual à sua série de Taylor. Para $f(x) = e^{-1/x^2}$ (estendida por $f(0) = 0$), todas as derivadas se anulam em $0$, de modo que sua série de Taylor na origem é identicamente nula e coincide com $f$ apenas em $x=0$ (:numref:`fig_mdl-smooth-not-analytic`). Felizmente, nada do que faremos adiante depende de séries infinitas: trabalhamos exclusivamente com polinômios de Taylor finitos $P_n$, cujo erro a :eqref:`eq_mdl-lagrange` delimita diretamente.

<!--en:4f2faf4a-->
![A função suave $f(x) = e^{-1/x^2}$ tem todas as derivadas iguais a zero na origem, de modo que sua série de Taylor ali é identicamente nula. A série converge em toda parte, mas coincide com $f$ apenas em $x = 0$: ser suave não implica ser analítica.](../img/mdl-cal-smooth-not-analytic.svg)

<!--en:66f81886-->
### O Lema da Descida

<!--en:e4631a26-->
Um limite sobre a curvatura garante que a descida de gradiente reduz qualquer função suave, assim como fez para $x^2$? O resto de Lagrange com $n=1$ responde que sim. Entre todos os resultados desta seção, este é o que a teoria de otimização mais utiliza.

<!--en:814e3ddb-->
**Proposição (lema da descida).** *Seja $f$ duas vezes diferenciável em um intervalo aberto $I$ que contém $x$ e $x-\eta f'(x)$, com $|f''|\le L$ em $I$. Então*

<!--en:32e8fa39-->
*Em particular, $f$ decresce estritamente sempre que $0 < \eta < 2/L$ e $f'(x) \neq 0$, e a redução garantida é maximizada em $\eta = 1/L$, ponto em que vale $f'(x)^2/(2L)$.*

<!--en:990c587d-->
**Demonstração.** Para qualquer passo $u$, o resto de Lagrange com $n=1$ fornece $f(x+u)=f(x)+f'(x)u+\tfrac12f''(\xi)u^2\le f(x)+f'(x)u+\tfrac L2u^2$. Fazendo $u=-\eta f'(x)$, o lado direito se torna $f(x)-\eta(1-L\eta/2)f'(x)^2$. O fator $1-L\eta/2$ é positivo sempre que $\eta<2/L$, e a função quadrática $\eta(1-L\eta/2)$ atinge seu máximo em $\eta=1/L$. $\blacksquare$

<!--en:851c6b1b-->
Geometricamente, o lema substitui a curvatura local desconhecida $f''(\xi)$ por seu limite de pior caso $L$. A função quadrática resultante $f(x)+f'(x)u+\tfrac L2u^2$ atua como uma parábola limitante superior que toca $f$ em $x$ e permanece acima dela em todo $I$. O passo $\eta=1/L$ salta diretamente para o minimizador exato dessa parábola teto (:numref:`fig_mdl-descent-lemma`). Esse limite é a ferramenta central da otimização suave :cite:`Nesterov.2018`. Na verdade, ele nem sequer exige segunda derivada: vale sempre que $f'$ é *$L$-lipschitziana*, o que significa que as inclinações em quaisquer dois pontos diferem em no máximo $L$ vezes a distância entre eles, $|f'(u)-f'(v)|\le L|u-v|$. Essa é a forma usada em otimização multivariável (:numref:`sec_mdl-gradient-based-optimization`), e o exercício :exref:`ex_mdl-single-variable-calculus-logistic-smoothness` a demonstra em uma variável.

<!--en:129d3cee-->
![Para $|f''|\le L$, $f(x) + f'(x)u + \frac{L}{2}u^2$ é um limite superior quadrático no passo $u$ que coincide com $f$ no ponto base. O passo de gradiente com $\eta = 1/L$ minimiza esse limite e garante uma redução de pelo menos $\frac{1}{2L}f'(x)^2$. Aqui $f(x) = \sin(2x)$ com $L = 4$, e a redução real supera a garantia de pior caso.](../img/mdl-cal-descent-lemma.svg)

<!--en:e076e487-->
Verifiquemos o lema em duas funções familiares. Para $x^2$, temos $L=2$, de modo que $2/L=1$ recupera o limiar exato de estabilidade que encontramos pela forma fechada. Para a perda logística, $\ell''(w)=\sigma(-w)\bigl(1-\sigma(-w)\bigr)\le\tfrac14$ com igualdade em $w=0$; logo, $L=\tfrac14$ e todo tamanho de passo $\eta<8$ tem garantia de reduzir $\ell$ a partir de qualquer peso inicial. Partindo de $w=0$ com $\eta=1$, vamos para $w_1=0.5$: o limite garante uma perda de no máximo $0.693147-(1-\tfrac18)\cdot\tfrac14=0.4744$, e o valor real é $\ell(0.5)=0.4741$. O limite é quase justo aqui porque a curvatura permanece próxima de seu máximo $L$ ao longo desse passo curto. Com o passo maior $\eta=4=1/L$, o limite promete $0.1931$, enquanto a perda real cai até $\ell(2)=0.1269$: longe da origem, a curvatura se achata, de modo que a curva desce ainda mais do que o teto de pior caso prevê.

<!--en:af725eeb-->
### Método de Newton

<!--en:9995d277-->
O lema da descida constrói seu modelo quadrático usando a curvatura global de pior caso $L$. Se, em vez disso, usarmos a curvatura local exata $f''(x_t)$ no iterado atual, obteremos um passo que minimiza qualquer função quadrática em um único salto. O modelo local em $x_t$ é o polinômio de Taylor de segunda ordem $P_2$,

<!--en:8ed9abca-->
Sempre que $f''(x_t)>0$, essa parábola tem concavidade voltada para cima e possui um único minimizador. Igualando $q'(x) = f'(x_t) + f''(x_t)(x - x_t) = 0$ e isolando $x$, obtemos a atualização do **método de Newton**:

<!--en:7326a227-->
Trata-se de um passo de gradiente com tamanho de passo local adaptativo $1/f''(x_t)$, e em qualquer parábola voltada para cima ele atinge o minimizador exato em um único passo. A :numref:`fig_mdl-newton-step` ilustra um passo em $f(x)=x^4/4-x$, cujo minimizador é $x^\star=1$. Em $x_t=2$, temos $f(2)=2$, $f'(2)=7$ e $f''(2)=12$, de modo que o minimizador da parábola está em $x_{t+1}=2-7/12=1.4167$.

<!--en:4d0e4fda-->
![Um passo de Newton em $f(x)=x^4/4-x$ a partir de $x_t=2$. A parábola $q$ coincide em valor, inclinação e curvatura com $f$ em $x_t$; seu minimizador é o próximo iterado $x_{t+1}=x_t-f'(x_t)/f''(x_t)=2-7/12$, mais próximo do minimizador $x^\star=1$.](../img/mdl-cal-newton-step.svg)

<!--en:d72c84d8-->
Vejamos quão rápido o método de Newton converge em $x^4/4-x$ a partir de $x_0=2$, e testemos também o que acontece em uma segunda função, $x\arctan x-\tfrac12\log(1+x^2)$, partindo de $x_0=1.4$ e $x_0=1.3$. Analisaremos esse segundo exemplo logo após inspecionar os números.

<!--en:118f3835-->
Em $x^4/4-x$, os erros despencam por $1.0$, $0.42$, $0.11$, $1.1\times10^{-2}$, $1.1\times10^{-4}$ e $1.2\times10^{-8}$: uma vez perto do mínimo, cada passo eleva ao quadrado o erro anterior e praticamente dobra o número de dígitos corretos. Em contraste, a descida de gradiente em $x^2$ reduzia o erro por um fator constante $|1-2\eta|$ por passo, ganhando apenas um número fixo de dígitos a cada iteração.

<!--en:21994308-->
O resto de Lagrange explica por que o erro é elevado ao quadrado. Seja $x^\star$ um ponto estacionário e seja $e_t=x_t-x^\star$ o erro no passo $t$. Aplicando a :eqref:`eq_mdl-lagrange` com $n=1$ a $f'$ em torno do ponto base $x_t$ e avaliando em $x^\star$, obtemos $0=f'(x_t)-f''(x_t)\,e_t+\tfrac12f'''(\xi_t)\,e_t^2$. Dividindo por $f''(x_t)\neq0$ e substituindo a atualização de Newton da :eqref:`eq_mdl-newton`, resta

<!--en:40852cc7-->
para algum $\xi_t$ entre $x_t$ e $x^\star$, desde que $f$ seja três vezes diferenciável. Para $x^4/4-x$, o pré-fator converge para $f'''(1)/(2f''(1))=6/(2\cdot3)=1$, e os erros impressos de fato fornecem $e_{t+1}/e_t^2\approx0.42$, $0.64$, $0.87$ e $0.99$. O teorema geral em muitas variáveis, que garante convergência quadrática a partir de qualquer ponto inicial suficientemente próximo de um minimizador com curvatura positiva, aparece na :numref:`sec_mdl-curvature-methods`.

<!--en:bdfb2ead-->
Essa ressalva “suficientemente próximo” é essencial, mesmo para uma função estritamente convexa. Considere $f(x)=x\arctan x-\tfrac12\log(1+x^2)$, que tem $f'(x)=\arctan x$ e $f''(x)=1/(1+x^2)>0$, sendo portanto estritamente convexa com um único mínimo global em $0$. Partindo de $x_0=1.4$, o segundo laço acima imprime $-1.41, 1.45, -1.55, 1.85, -2.89, 8.71$: o método de Newton diverge abruptamente. Partindo um pouco mais perto, em $x_0=1.3$, ele converge suavemente ($-1.16$, $0.86$, $-0.37$, $0.03$, …), com o limiar entre convergência e divergência próximo de $x_0\approx1.39$.

<!--en:bc982c8c-->
A parábola local explica o que deu errado. Longe da origem, a curvatura $1/(1+x^2)$ torna-se minúscula, de modo que a parábola aproximadora $q$ é quase plana e posiciona seu minimizador muito além de $x^\star$. A correção padrão consiste em reduzir o passo por um fator escolhido para garantir que $f$ de fato diminua, técnica chamada *amortecimento* (damping). Desenvolvemos passos de Newton amortecidos e examinamos o custo de calculá-los em altas dimensões na :numref:`subsec_mdl-why-not-newton`.

<!--en:355856d9-->
## Pontos Não Diferenciáveis

<!--en:78ec9c2c-->
Toda rede $\mathrm{ReLU}$ está repleta de quinas: $\mathrm{ReLU}(x)=\max(0,x)$ não tem derivada em $0$. Ainda assim, a retropropagação retorna um número nesse ponto. Qual número ela escolhe, e em que sentido esse número é uma inclinação válida?

<!--en:65a5eb8f-->
### Derivadas Laterais

<!--en:c941889c-->
O quociente de diferenças da :eqref:`eq_mdl-der_def` expõe o problema imediatamente. Para $f(x) = |x|$ em $x = 0$,

<!--en:66f0f691-->
O quociente é constante de cada lado de $0$, mas as duas constantes discordam. Ao nos aproximarmos pela direita, o gráfico sobe com inclinação $+1$; ao nos aproximarmos pela esquerda, desce com inclinação $-1$. Esses limites são as **derivadas laterais**, $f'_+(0) = +1$ e $f'_-(0) = -1$, e uma derivada ordinária só existe quando ambas coincidem. O mesmo cálculo para $\mathrm{ReLU}$ em $0$ fornece $f'_-(0) = 0$ no lado esquerdo plano e $f'_+(0) = 1$ à direita. Não existe inclinação tangente nessas quinas, mas um mecanismo de diferenciação automática ainda precisa retornar um número. Verifiquemos o que a diferenciação automática de fato retorna.

<!--en:be3cabe4-->
Para $\mathrm{ReLU}'(0)$, o autograd retorna $0$, a inclinação lateral à esquerda. Para $\frac{d}{dx}|x|$ em $0$, retorna um valor fixo escolhido por convenção.

<!--en:f5dcc217-->
Aqui ele retorna $0$, seguindo a convenção $\operatorname{sign}(0)=0$.

<!--en:58bdab3b-->
O JAX retorna $1$, a inclinação lateral à direita.

<!--en:d09bfb56-->
### Subgradientes e Otimalidade

<!--en:be926880-->
Embora uma quina não possua uma única reta tangente, ela possui toda uma família de retas que tocam o gráfico na quina sem nunca subir acima dele. Para uma função *convexa*, aquela cujas cordas ficam todas sobre o gráfico ou acima dele (:numref:`sec_mdl-convexity`), essas retas de suporte assumem o papel da tangente. Um número $g$ é chamado de **subgradiente** de uma função convexa $f$ em $x$ se

<!--en:cda96e2a-->
o que significa que a reta que passa por $(x, f(x))$ com inclinação $g$ permanece em toda parte sobre o gráfico de $f$ ou abaixo dele. O conjunto de todos os subgradientes em $x$ é o **subdiferencial** $\partial f(x)$ :cite:`Rockafellar.1970`. Em qualquer ponto em que $f$ é diferenciável, $\partial f(x)$ contém apenas o único número $f'(x)$. Em uma quina, ele se expande no intervalo fechado entre as derivadas laterais, correspondendo ao feixe de retas de suporte na :numref:`fig_mdl-relu-corner`:

<!--en:134d1b8e-->
Todo valor retornado pelo autograd acima pertence ao intervalo correspondente.

<!--en:8049d886-->
![Duas quinas e seus subdiferenciais: o feixe de retas de suporte pela origem de $|x|$ (esquerda) e de $\mathrm{ReLU}$ (direita), com inclinações percorrendo $\partial|x|(0)$ e $\partial\,\mathrm{ReLU}(0)$, respectivamente. Fora de cada quina há uma única tangente e o subdiferencial se reduz à derivada ordinária.](../img/mdl-cal-relu-corner.svg)

<!--en:24482ece-->
Nossa função recorrente mostra intuitivamente de onde vem esse intervalo. A softplus aguçada $\mathrm{softplus}_\beta(x)=\tfrac1\beta s(\beta x)$ converge para $\mathrm{ReLU}(x)$ quando $\beta\to\infty$, e sua derivada é $\sigma(\beta x)$ (:numref:`fig_mdl-softplus-relu`). Em $x=\pm0.1$, as inclinações valem $0.40$ e $0.60$ para $\beta=4$, e se acentuam para $0.17$ e $0.83$ quando $\beta=16$. O subdiferencial $[0,1]$ é precisamente o conjunto de inclinações das quais essas aproximações suaves se aproximam quando $\beta\to\infty$ e $x\to0$ conjuntamente.

<!--en:340448b2-->
![Suavizando a quina. Esquerda: $\mathrm{softplus}_\beta(x)=\frac1\beta\log(1+e^{\beta x})$ se aproxima de $\mathrm{ReLU}$ conforme $\beta$ cresce. Direita: sua inclinação $\sigma(\beta x)$ torna-se mais íngreme até formar o degrau de $0$ a $1$; perto de $x=0$, as inclinações das aproximações suaves preenchem o intervalo $[0,1]$, o subdiferencial de $\mathrm{ReLU}$ na quina.](../img/mdl-cal-softplus-relu.svg)

<!--en:ad5bda0b-->
Os subgradientes também fornecem um teste limpo de otimalidade. Fazendo $g=0$ na :eqref:`eq_mdl-subgrad`, obtemos $f(y)\ge f(x)$ para todo $y$; assim, um ponto $x$ é um minimizador global de uma função convexa $f$ se, e somente se,

<!--en:165cda7d-->
Ambas as direções da equivalência decorrem imediatamente dessa única linha. Para $|x|$, a pertinência $0 \in [-1,1]$ certifica a origem como mínimo global mesmo sem que exista derivada ali. Sem convexidade, em contraste, $f'(x)=0$ é apenas necessária (lema de Fermat): $x^3$ satisfaz $f'(0)=0$, mas não possui mínimo algum.

<!--en:918a5c38-->
Estenderemos os subgradientes a muitas variáveis na :numref:`sec_mdl-convexity`, mas cabe desde já um aviso: diferentemente de um passo de gradiente verdadeiro, um passo de subgradiente não tem garantia de descida. Exatamente no mínimo de $|x|$, o número $g = \tfrac12$ é um subgradiente válido, mas dar o passo até $x=-\eta/2$ na verdade aumenta $|x|$. Os métodos de subgradiente convergem, portanto, reduzindo gradualmente seus tamanhos de passo, em vez de garantir progresso a cada iteração :cite:`Nesterov.2018`.

<!--en:ccdc6f82-->
### Quinas em uma Rede

<!--en:b48aa6cb-->
Cada quina em uma rede neural tem origem em um bloco construtivo convexo simples, como $|x|$, $\mathrm{ReLU}$ ou a perda hinge. Na quina, o autograd escolhe um elemento fixo do subdiferencial daquele bloco (por exemplo, $\mathrm{ReLU}'(0)=0$) e o propaga pela composição ao redor usando a regra da cadeia. Infelizmente, encadear subgradientes válidos de peças individuais pode produzir um número que não é subgradiente algum da função composta. O contraexemplo mais simples é a função identidade escrita de forma indireta:

<!--en:cc1d3d46-->
Como $\varphi(x)=x$ em toda parte, sua única inclinação verdadeira em $0$ é $1$. Ainda assim, aplicar mecanicamente a regra da cadeia fornece $\varphi'(x) = \mathrm{ReLU}'(x) + \mathrm{ReLU}'(-x)$, que vale $1$ em toda parte exceto em $x=0$, ponto em que a convenção $\mathrm{ReLU}'(0)=0$ produz $0 + 0 = 0$. Verifiquemos que a diferenciação automática de fato faz isso.

<!--en:f156c889-->
Como previsto, o autograd informa inclinação $0$ para a função identidade.

<!--en:83908fe4-->
Para acionar tal erro, é preciso que uma pré-ativação caia exatamente em $0$. Na aritmética real exata, quando os dados e os pesos iniciais são sorteados de distribuições contínuas, isso ocorre com probabilidade zero em qualquer passo fixo. Na aritmética finita de ponto flutuante, porém, zeros exatos ocorrem de fato. :citet:`Bertoin.Bolte.Gerchinovitz.ea.2021` mediram com que frequência em uma pequena rede totalmente conectada. Citamos os números da errata de 2023 dos autores (a versão revisada do artigo no arXiv), que corrige um erro nos experimentos publicados e inverte algumas de suas conclusões. A retropropagação com $\mathrm{ReLU}'(0)=0$ e com $\mathrm{ReLU}'(0)=1$ produziu gradientes diferentes em pelo menos um minilote para todas as inicializações em precisão de 16 bits, para pouco menos da metade das inicializações em precisão de 32 bits e para nenhuma em precisão de 64 bits.

<!--en:6a637d3a-->
Saber se essas discrepâncias afetam o treinamento é outra questão, e a resposta é tranquilizadora: na prática, em nada. Na aritmética de 32 bits, apenas alguns minilotes em um milhão são afetados e, mesmo neles, os dois gradientes diferem em termos relativos por apenas cerca de $10^{-3}$. Nos experimentos corrigidos, qualquer escolha de $\mathrm{ReLU}'(0)$ em $[0,1]$ produz perda de treinamento e acurácia de teste praticamente idênticas; o treinamento só se degrada para escolhas extremas como $\mathrm{ReLU}'(0)=10^4$, e a normalização em lote e o Adam domam até mesmo essas. A convenção é, portanto, uma fonte real de pequenas diferenças numéricas entre execuções, mas inofensiva. O Exercício :exref:`ex_mdl-single-variable-calculus-chained-subgradients` examina esse comportamento em pequena escala.

<!--en:bb2fdc59-->
Tudo nesta seção tratou de um único peso escalar. Uma rede neural tem milhões de pesos movendo-se em conjunto: qual direção conjunta reduz a perda e o que significa curvatura em muitas dimensões são os temas da :numref:`sec_mdl-multivariable_calculus`.

<!--en:30ac03ff-->
## Resumo

<!--en:85f1e1aa-->
A derivada $f'(x)$ é a inclinação da aproximação linear $f(x+\epsilon)=f(x)+\epsilon f'(x)+o(\epsilon)$. Demonstradas a partir dessa aproximação, as regras da soma, do produto e da cadeia permitem diferenciar qualquer composição construída a partir de uma curta tabela de funções elementares, como $s'=\sigma$ para a softplus. Para passar de inclinações em pontos isolados a garantias sobre intervalos, recorremos ao teorema do valor médio e à sua extensão de ordem superior, o resto de Lagrange, que delimita o erro do polinômio de Taylor de grau $n$ por um múltiplo de $|x-x_0|^{n+1}$ sempre que $f^{(n+1)}$ é limitada.

<!--en:967cdbf6-->
Aplicado em ordem $n=1$, o resto de Lagrange fornece o lema da descida: se $|f''|\le L$ no intervalo do passo e $f'(x)\neq0$, todo passo de gradiente com $0<\eta<2/L$ reduz estritamente $f$. Substituir o limite global $L$ pela curvatura local $f''(x_t)$ produz o passo de Newton $-f'/f''$, que eleva o erro ao quadrado perto de um minimizador com $f''>0$, mas pode divergir longe dele, mesmo em uma função estritamente convexa. Por fim, em quinas não diferenciáveis de uma função convexa, o subdiferencial $\partial f(x)$ substitui a derivada e $0\in\partial f(x)$ caracteriza os mínimos globais; o autograd seleciona um elemento por quina e, embora encadear essas escolhas possa deixar de produzir um subgradiente verdadeiro em ponto flutuante, o efeito sobre o treinamento é desprezível.

<!--en:2294243a-->
## Exercícios

<!--en:f54af9d8-->
1. **Suavidade da perda logística.** O lema da descida da :eqref:`eq_mdl-descent` exige um limite $L$ sobre a curvatura.
    1. Use o teorema do valor médio da :eqref:`eq_mdl-mvt` para mostrar que, se $|f''| \le L$ em um intervalo, então $f'$ é $L$-lipschitziana ali. Reciprocamente, mostre pela definição da :eqref:`eq_mdl-der_def` que uma função $f$ duas vezes diferenciável com $f'$ $L$-lipschitziana satisfaz $|f''| \le L$.
    1. A regressão logística com um peso $w$, entradas $a_i \in \mathbb{R}$ e rótulos $y_i \in \{-1, 1\}$ minimiza

       $$\ell(w) = \frac{1}{n}\sum_{i=1}^{n} \log\bigl(1 + e^{-y_i a_i w}\bigr).$$

       Expresse $\ell''$ em termos de $\sigma$. Encontre o menor $L$ para o qual $\ell'$ é $L$-lipschitziana em todo $\mathbb{R}$, bem como os tamanhos de passo para os quais a :eqref:`eq_mdl-descent` garante uma redução a partir de todo ponto inicial.
    1. Demonstre o lema da descida quando $f$ é apenas diferenciável e $f'$ é $L$-lipschitziana no intervalo do passo. Para $u=-\eta f'(x)$, seja $\psi(t)=f(x+tu)-f(x)-tf'(x)u-\tfrac L2t^2u^2$. Mostre que $\psi(0)=0$ e $\psi'(t)=u\,\bigl(f'(x+tu)-f'(x)\bigr)-Ltu^2\le0$ para $t\in[0,1]$, e conclua $\psi(1)\le0$ pelo teorema do valor médio. Essa é a forma do lema que a otimização utiliza para funções de muitas variáveis.
   :exlabel:`ex_mdl-single-variable-calculus-logistic-smoothness`

<!--en:3385ce11-->
1. **Extremos da entropia.** A entropia binária de uma moeda que dá cara com probabilidade $p$ é

   $$H(p) = -p\log p - (1-p)\log(1-p), \qquad 0 < p < 1.$$

    1. Encontre o mínimo de $f(x) = x\log x$ em $x \ge 0$, em que $f(0) = 0$ é o valor limite. Por que o mínimo não está na fronteira $x = 0$?
    1. Mostre que $H'(p) = -\log\frac{p}{1-p}$, o negativo do logit de $p$. Localize o ponto estacionário de $H$ e classifique-o pelo teste da segunda derivada.
    1. Encontre o limite de $H'(p)$ quando $p \to 0$. Em seguida, parametrize a moeda por seu logit $z$, de modo que $p = \sigma(z)$, e calcule $\frac{d}{dz}H(\sigma(z))$. Em qual das duas parametrizações a inclinação de $H$ é lipschitziana em todo o domínio, de modo que a :eqref:`eq_mdl-descent` certifica um único tamanho de passo da descida de gradiente em $-H$ para todo ponto inicial?

<!--en:213fb566-->
1. **Newton em mínimos degenerados.** Para $p > 1$, a função $f_p(x) = |x|^p/p$ é convexa com único mínimo em $x = 0$.
    1. Mostre que $f_p$ é diferenciável em toda parte, inclusive em $0$, com $f_p'(x) = \operatorname{sign}(x)\,|x|^{p-1}$, e calcule $f_p''(x)$ para $x \neq 0$. Para quais valores de $p$ existe $f_p''(0)$, e qual é seu valor?
    1. Mostre que o método de Newton da :eqref:`eq_mdl-newton` leva todo $x_t \neq 0$ em $x_{t+1} = \frac{p-2}{p-1}\,x_t$. Para quais valores de $p$ a iteração converge? Com que velocidade converge para $p = 4$?
    1. Qual hipótese do enunciado de convergência local na :numref:`subsec_mdl-newton` falha para $p = 4/3$, e qual falha para $p = 4$?
    1. Para $p = 4/3$, a atualização amortecida $x_{t+1} = x_t - \alpha f_p'(x_t)/f_p''(x_t)$ encurta o passo de Newton por um fator $\alpha > 0$. Para quais valores de $\alpha$ ela converge a partir de todo $x_0$, e a que taxa?

    *Adaptado do MIT 18.01SC, [Session 33 problems](https://ocw.mit.edu/courses/18-01sc-single-variable-calculus-fall-2010/resources/mit18_01scf10_ex33prb/), “Cube Root of x”.*
   :exlabel:`ex_mdl-single-variable-calculus-newton-degenerate`

<!--en:2906fcd7-->
1. [code] **Minimizadores em quinas.** Uma máquina de vetores de suporte com um peso $x$, decaimento de pesos $\lambda > 0$ e um único exemplo de treinamento cujo produto entre rótulo e entrada vale $1$ minimiza

   $$F(x) = \max(0, 1 - x) + \frac{\lambda}{2}x^2.$$

    1. Calcule o subdiferencial da perda hinge $\max(0, 1-x)$ em todo $x$ a partir da :eqref:`eq_mdl-subgrad`.
    1. Admita que somar uma função convexa diferenciável $q$ a uma função convexa $h$ soma $q'$ a todo subgradiente, $\partial(q + h)(x) = q'(x) + \partial h(x)$. Use a condição de otimalidade da :eqref:`eq_mdl-subopt` para encontrar o minimizador de $F$ para todo $\lambda > 0$. Para quais valores de $\lambda$ ele fica exatamente na quina?
    1. Tome $\lambda = 1/2$ e execute o método do subgradiente $x_{t+1} = x_t - \eta_t g_t$ a partir de $x_0 = 0$ por $10^4$ passos, em que $g_t$ é o valor retornado pelo autograd para $F'(x_t)$ quando a perda hinge é escrita como $\mathrm{ReLU}(1-x)$. Compare os passos constantes $\eta_t = 0.1$ e $\eta_t = 0.01$ com os passos decrescentes $\eta_t = 0.5/\sqrt{t+1}$. Como a distância final até o minimizador depende do cronograma?
    1. A quina $\{x = 1\}$ é um único ponto, que um sorteio de uma densidade atinge com probabilidade zero. O que os itens (b) e (c) implicam para o argumento da :numref:`subsec_mdl-nonsmooth-training` de que o treinamento raramente encontra uma quina?

<!--en:b3beeda4-->
1. [code] **Subgradientes encadeados.** O autograd retorna $\mathrm{ReLU}'(0) = 0$ e encadeia esse valor por toda expressão, como na :numref:`subsec_mdl-nonsmooth-training`.
    1. Sejam $f_1$ e $f_2$ convexas, $g_1 \in \partial f_1(x)$, $g_2 \in \partial f_2(x)$ e $c_1, c_2 \ge 0$. Mostre pela :eqref:`eq_mdl-subgrad` que $c_1 g_1 + c_2 g_2 \in \partial (c_1 f_1 + c_2 f_2)(x)$. Por que esse argumento não cobre $\mathrm{ReLU}(x) - \mathrm{ReLU}(-x)$?
    1. Mostre que, para todo real $c$,

       $$k_c(x) = \mathrm{ReLU}(x) + \mathrm{ReLU}(-x) + c\,\bigl(x - \mathrm{ReLU}(x) + \mathrm{ReLU}(-x)\bigr) = |x|.$$

       Preveja o valor que o autograd retorna para $k_c'(0)$ e verifique a previsão para $c = 0$, $1$ e $5$. Para quais valores de $c$ o valor retornado é um subgradiente de $|x|$ em $0$?
    1. Execute a descida de gradiente com a derivada do autograd em $\varphi(x) = \mathrm{ReLU}(x) - \mathrm{ReLU}(-x)$ por $10$ passos a partir de $x_0 = 0.5$, uma vez com $\eta = 0.125$ e outra com $\eta = 0.1$. O que acontece em cada execução? Por que os dois tamanhos de passo se comportam de modo diferente? O que essa diferença implica para o argumento de probabilidade zero da :numref:`subsec_mdl-nonsmooth-training` em aritmética de ponto flutuante?
   :exlabel:`ex_mdl-single-variable-calculus-chained-subgradients`

<!--en:9eb40e47-->
1. **Descida quártica.** ● O mínimo de $f(x) = x^4/4$ é plano, pois $f''(0) = 0$. A descida de gradiente da :eqref:`eq_mdl-gd-loop` em $f$ escreve-se $x_{t+1} = x_t - \eta x_t^3$.
    1. Usando o problema :exref:`ex_mdl-single-variable-calculus-logistic-smoothness`a, encontre o menor $L$ para o qual $f'$ é $L$-lipschitziana em $[-R, R]$. Quais pontos iniciais $x_0$ o lema da descida da :eqref:`eq_mdl-descent` cobre para um dado $\eta$? Por que nenhum $\eta$ fixo cobre todos eles?
    1. Mostre que os iterados convergem para $0$ se $\eta x_0^2 < 2$ e divergem se $\eta x_0^2 > 2$. O que acontece em $\eta x_0^2 = 2$? Compare esse limiar com os pontos iniciais cobertos em (a).
    1. Mostre que $1/x_{t+1}^2 = 1/x_t^2 + 2\eta + O(x_t^2)$, e conclua que $x_t^2 \approx 1/(x_0^{-2} + 2\eta t)$. Verifique a previsão para $\eta = 0.1$ e $x_0 = 1$ em $t = 10$, $100$ e $1000$. Como essa taxa se compara com a descida de gradiente em $x^2$ e com o método de Newton em $x^4/4$ no problema :exref:`ex_mdl-single-variable-calculus-newton-degenerate`b?
   :exlabel:`ex_mdl-single-variable-calculus-quartic-descent`

<!--en:f8c7e56a-->
1. [code] **Diferenças centrais.** ● A diferença progressiva $D_+f(x)=\frac{f(x+\epsilon)-f(x)}{\epsilon}$ e a diferença central $D_0f(x)=\frac{f(x+\epsilon)-f(x-\epsilon)}{2\epsilon}$ aproximam ambas $f'(x)$.
    1. Use o resto de Lagrange da :eqref:`eq_mdl-lagrange` para mostrar que $D_+f(x)-f'(x)=\tfrac12f''(\xi)\,\epsilon$ e $D_0f(x)-f'(x)=\tfrac16f'''(\xi')\,\epsilon^2$ para certos $\xi$, $\xi'$ próximos de $x$, quando $f$ é três vezes continuamente diferenciável (a continuidade de $f'''$ funde dois pontos de resto em um só). Expanda $f(x\pm\epsilon)$ até a ordem necessária e subtraia.
    1. Para $f(x)=x^2+1701(x-4)^3$ em $x=4$, mostre que os dois erros são $\epsilon+1701\epsilon^2$ e $1701\epsilon^2$. Em $\epsilon=0.1$, eles valem $17.11$ e $17.01$, quase iguais. A diferença central eleva a ordem do erro, o que só ajuda quando $\epsilon$ é pequeno. Para qual $\epsilon$ o erro central é cem vezes menor do que o progressivo?

   Em ponto flutuante, o arredondamento impõe um piso a $\epsilon$. O exercício de verificação de gradiente da :numref:`sec_mdl-chain-rule-graphs` equilibra esse piso com o erro de truncamento de (a).
   :exlabel:`ex_mdl-single-variable-calculus-central-differences`

<!--en:149f6a72-->
1. [code] **Descida de gradiente além de $2/L$.** ●● Em $f(x) = x^2$, todo tamanho de passo $\eta > 2/L$ diverge. Em outras funções, a descida de gradiente além desse limiar pode acomodar-se em uma oscilação :cite:`Chen.Bruna.2023`, uma versão unidimensional da borda de estabilidade :cite:`Cohen.Kaur.Li.ea.2021`. Seja $x^\star$ um minimizador local de uma função $f$ quatro vezes continuamente diferenciável com $f''(x^\star) > 0$, e escreva $T(x) = x - \eta f'(x)$ para um passo da :eqref:`eq_mdl-gd-loop`.
    1. Use a :eqref:`eq_mdl-mvt` para mostrar que iterados iniciados suficientemente perto de $x^\star$ convergem para ele se $\eta < 2/f''(x^\star)$. Mostre que, se $\eta > 2/f''(x^\star)$, todo iterado em alguma vizinhança de $x^\star$, exceto o próprio $x^\star$, é seguido por outro mais distante de $x^\star$.
    1. Uma órbita de período 2 é um par $a \neq b$ com $T(a) = b$ e $T(b) = a$. Mostre que, para toda órbita de período 2, existe um ponto $\xi$ estritamente entre $a$ e $b$ com $f''(\xi) = 2/\eta$.
    1. Seja $\eta = (1 + \delta)\,2/f''(x^\star)$ com um pequeno $\delta > 0$. Expanda $T(T(x))$ em torno de $x^\star$ até terceira ordem e mostre que uma órbita de período 2 próxima de $x^\star$ existe e atrai iterados vizinhos se

       $$3 f'''(x^\star)^2 - f''(x^\star)\, f''''(x^\star) > 0.$$

       Deduza a semilargura $|a - b|/2$ da órbita em ordem dominante em $\delta$.
    1. Execute a descida de gradiente no poço duplo $f(x) = \tfrac14 (x^2 - 1)^2$ a partir de $x_0 = 0.5$ por $5000$ passos para cada tamanho de passo $\eta \in [0.9, 1.5]$, e trace os últimos $100$ iterados em função de $\eta$. Compare a semilargura da órbita perto de $\eta = 1$ com (c). Compare a faixa de $\eta$ com órbita estável de período 2 com a faixa $1 < \eta < \sqrt{4.5} - 1$ na qual :citet:`Chen.Bruna.2023` demonstram convergência para a órbita a partir de quase todo $0 < x_0 < 1$.
    1. Preveja a partir de (c) o que a descida de gradiente com $\eta = 2.02$ faz em $\log\cosh x$ e em $x^2/2 + x^4/4$, ambas com $x^\star = 0$ e $f''(x^\star) = 1$. Confirme as previsões executando ambas a partir de $x_0 = 0.01$ por $500$ passos.

<!--en:ae90a31b-->
[Discussões](https://d2l.discourse.group/t/412)

<!--en:9f4b9bd3-->
[Discussões](https://d2l.discourse.group/t/1088)

<!--en:415a90a4-->
[Discussões](https://d2l.discourse.group/t/1089)

<!--en:415a90a4-2-->
[Discussões](https://d2l.discourse.group/t/1089)

<!--en:3787f670-->
Cálculo de Uma Variável<br>**aproximação linear · regras de diferenciação · teorema do valor médio · resto de Taylor · lema da descida · método de Newton · subgradientes**

<!--en:878a47c1-->
::: {.slide title="Previsão Local pela Inclinação e Desvio por Curvatura"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:2fdd81d5-->
- **Referência de perda logística 1D:** $\ell(w) = \log(1 + e^{-w}) = s(-w)$ em $w = 0$ tem $\ell(0) = \log 2 \approx 0.693147$ e inclinação $\ell'(0) = -\tfrac{1}{2}$.

<!--en:f5a905ad-->
- **Previsão de primeira ordem:** avançar para $w = 0.1$ ao longo da reta tangente prevê $0.693147 - 0.05 = 0.643147$.

<!--en:64689552-->
- **Diferença de curvatura de segunda ordem:** a perda verdadeira $\ell(0.1) \approx 0.644397$ difere por $0.001250 = \tfrac{1}{2}\ell''(0)(0.1)^2$ ($\ell''(0) = 1/4$).

<!--en:4accdc2e-->
::: {.slide title="Ampliando o Gráfico: Curvas Suaves Achatam-se sobre Tangentes"}

<!--en:9914b045-->
[Intuição Geométrica]{.kicker}

<!--en:db1414f0-->
- **Linearidade local:** quando ampliamos o gráfico de uma função suave $f(x)$ em torno de um ponto base $x_0$, a curva se achata até ficar visualmente indistinguível de uma reta.

<!--en:5c406c92-->
- **Encolhendo a janela de visualização:** para $f(x) = \sin(x^x)$ perto de $x_0 = 2$, reduzir a meia-largura dez vezes de $0.6$ para $0.06$ e depois para $0.006$ faz o gráfico curvo (contínuo) colapsar sobre sua reta tangente (tracejada).

<!--en:bd04062e-->
- **A questão central de otimização:** a derivada é a inclinação dessa reta limite, enquanto a segunda derivada mede quão rapidamente a curva se afasta dela conforme a janela se alarga.

<!--en:56712c14-->
::: {.slide title="De Quocientes de Diferenças da Secante às Tangentes"}

<!--en:a8bb29fe-->
[A Derivada]{.kicker}

<!--en:3f749b9b-->
- **Inclinação da secante (quociente de diferenças):** a reta que une $(x, f(x))$ e $(x+\epsilon, f(x+\epsilon))$ tem inclinação:
  $$\frac{f(x+\epsilon) - f(x)}{\epsilon}$$

<!--en:5ae918a8-->
- **Passando ao limite:** quando $\epsilon \to 0$, a reta secante gira até a reta tangente, e sua inclinação limite define a **derivada** $f'(x) = \frac{df}{dx}(x)$.

<!--en:06a32e4d-->
- **Quando o limite existe:** dizemos que $f$ é *diferenciável* em $x$; se os limites laterais à esquerda e à direita das secantes discordarem (como para $|x|$ em $x = 0$), não existe reta tangente.

<!--en:dbc0a3e5-->
::: {.slide title="Por Que os Tamanhos de Passo em Diferenças Finitas São Frágeis"}

<!--en:a6dc8563-->
[Armadilhas Numéricas]{.kicker}

<!--en:61f07584-->
Quão pequeno $\epsilon$ deve ser para que uma diferença finita $(f(x+\epsilon)-f(x))/\epsilon$ estime $f'(x)$ com precisão? Não há limiar universal porque termos de ordem superior podem dominar em tamanhos de passo moderados:

<!--en:9e03d052-->
- **Um polinômio de alta curvatura:** tome $f(x) = x^2 + 1701(x-4)^3$ em $x = 4$, onde a derivada verdadeira é $f'(4) = 2(4) = 8$.

<!--en:b598fc10-->
- **Quociente de diferenças exato:** expandir $f(4+\epsilon) - f(4) = 8\epsilon + \epsilon^2 + 1701\epsilon^3$ produz a inclinação da secante $8 + \epsilon + 1701\epsilon^2$.

<!--en:79ecf355-->
- **Convergência atrasada:** em $\epsilon = 0.1$, o termo cúbico soma $17.01$, resultando em $25.11$ (mais de $3\times$ a inclinação verdadeira). A diferenciação automática evita escolher $\epsilon$ por completo propagando regras exatas de derivação.

<!--en:a075bd49-->
::: {.slide title="Aproximação Linear e Resto o-Pequeno"}

<!--en:d7ff38ac-->
[Modelo de Primeira Ordem]{.kicker}

<!--en:84bed6ed-->
- **Equivalência da aproximação linear:** $f$ é diferenciável em $x$ com derivada $f'(x)$ se e somente se $f(x + \epsilon) = f(x) + \epsilon f'(x) + o(\epsilon)$, em que $\lim_{\epsilon \to 0} r(\epsilon)/\epsilon = 0$.

<!--en:dfbcc6ff-->
- **Demonstração:** dividir $r(\epsilon) = f(x+\epsilon) - f(x) - \epsilon a$ por $\epsilon$ mostra que $r(\epsilon)/\epsilon \to 0 \iff (f(x+\epsilon)-f(x))/\epsilon \to a = f'(x)$.

<!--en:ca911025-->
- **Continuidade:** $f(x+\epsilon) - f(x) = \epsilon f'(x) + o(\epsilon) \to 0$.

<!--en:de0f7cad-->
::: {.slide title="Derivadas Elementares e por Que a Base e É Especial"}

<!--en:e1f0e5a2-->
[Regras de Diferenciação]{.kicker}

<!--en:fe3a86b1-->
- **Primitivas em forma fechada:** a diferenciação automática decompõe toda perda em constantes, potências ($nx^{n-1}$), exponenciais ($e^x$), logaritmos ($1/x$) e funções trigonométricas.

<!--en:9afb68f7-->
- **Por que a base $e$ é única:** fatorar $(a^{x+\epsilon}-a^x)/\epsilon = a^x(a^\epsilon-1)/\epsilon \to (\log a)a^x$ mostra que $e$ é a única base com inclinação unitária em $x = 0$.

<!--en:9f72001b-->
::: {.slide title="Demonstrando Localmente as Regras da Soma, do Produto e da Cadeia"}

<!--en:ec9e5f24-->
[Álgebra de Derivadas]{.kicker}

<!--en:38416a1c-->
- **Regra da soma $(g+h)' = g' + h'$:** somar modelos lineares combina dois restos $o(\epsilon)$ em $o(\epsilon)$.

<!--en:5e9e1d6c-->
- **Regra do produto $(gh)' = gh' + g'h$:** multiplicar modelos lineares faz o termo cruzado $\epsilon^2 g'h' = o(\epsilon)$ se anular.

<!--en:e3076e2b-->
- **Regra da cadeia $(g \circ h)'(x) = g'(h(x))h'(x)$:** a composição multiplica inclinações locais: $\Delta g \approx g'(h(x))\Delta h \approx \epsilon g'(h(x))h'(x)$.

<!--en:e51900fc-->
::: {.slide title="Funções Inversas, Softplus, Sigmoide e Logit"}

<!--en:1e178678-->
[Exemplo Recorrente]{.kicker}

<!--en:c203bec8-->
- **Softplus $\to$ sigmoide:** diferenciar $s(x) = \log(1 + e^x)$ fornece $s'(x) = \frac{e^x}{1+e^x} = \frac{1}{1+e^{-x}} = \sigma(x)$.

<!--en:d0be923e-->
- **Curvatura da sigmoide:** $\sigma'(x) = \sigma(x)(1 - \sigma(x)) \le \tfrac{1}{4}$ (atingindo o pico em $x = 0$).

<!--en:2631420d-->
- **Inversa logit ($\sigma^{-1}(p) = \log\frac{p}{1-p}$):** por $g'(y) = 1/f'(g(y))$, $\mathrm{logit}'(p) = \frac{1}{p(1-p)}$ ($= 4$ em $p = 1/2$).

<!--en:9ff52901-->
::: {.slide title="Verificação Numérica do Decaimento Quadrático do Erro"}

<!--en:7484a6ca-->
[Verificação Empírica]{.kicker}

<!--en:c72ef711-->
Para a perda logística $\ell(w) = s(-w) = \log(1+e^{-w})$, a regra da cadeia fornece $\ell'(0) = -\sigma(0) = -\tfrac{1}{2}$ e curvatura $\ell''(0) = \sigma(0)(1-\sigma(0)) = \tfrac{1}{4}$. Reduzir $\epsilon$ dez vezes reduz a diferença do modelo linear cem vezes:

<!--en:f96fca0b-->
A razão $\text{gap}/\epsilon^2$ converge para $\tfrac{1}{2}\ell''(0) = \tfrac{1}{8} = 0.1250$. A ligeira discrepância $0.1249$ em $\epsilon = 0.1$ provém do termo de Taylor de quarta ordem $-\epsilon^4/192$.

<!--en:0b82647a-->
::: {.slide title="Lema de Fermat e o Teorema do Valor Médio"}

<!--en:28b4e129-->
[De Pontos a Intervalos]{.kicker}

<!--en:09901f36-->
Para inferir o comportamento de uma função ao longo de todo um intervalo $[a, b]$ a partir de derivadas pontuais, o cálculo apoia-se no lema de Fermat e no teorema do valor médio (TVM):

<!--en:3997496a-->
- **Lema de Fermat:** se $f$ atinge um extremo local interior em $\xi$ e é diferenciável ali, os quocientes de diferenças à esquerda e à direita têm sinais opostos, forçando $f'(\xi) = 0$.

<!--en:59f447b2-->
- **Teorema do valor médio:** se $f$ é contínua em $[a,b]$ e diferenciável em $(a,b)$, subtrair a corda secante e aplicar o teorema de Rolle fornece um ponto interior $\xi \in (a,b)$ onde a tangente é paralela à corda:
  $$f'(\xi) = \frac{f(b) - f(a)}{b - a}$$

<!--en:bcea6079-->
- **Diferenciabilidade em todo o interior é essencial:** em $[-1,1]$, $|x|$ possui uma corda horizontal ($|-1|=|1|$), mas nenhum ponto tem inclinação $0$.

<!--en:698c4c59-->
::: {.slide title="Consequências do TVM e Descida de Gradiente 1D"}

<!--en:106df48d-->
[Otimização de Primeira Ordem]{.kicker}

<!--en:dfc583bd-->
- **Garantias em intervalos pelo TVM:** como $f(x_2) - f(x_1) = f'(\xi)(x_2 - x_1)$, $f' > 0$ em um intervalo implica que $f$ é estritamente crescente, $f' < 0$ implica que é estritamente decrescente e uma mudança de sinal de $f'$ de $-$ para $+$ ao atravessar $x_0$ certifica um mínimo local estrito.

<!--en:6efd2909-->
- **Atualização da descida de gradiente 1D:** dar um passo oposto à inclinação por $\epsilon = -\eta f'(x_t)$ com taxa de aprendizado $\eta > 0$ fornece:
  $$x_{t+1} = x_t - \eta\, f'(x_t)$$

<!--en:1ce7d571-->
- **Queda de primeira ordem vs. ultrapassagem:** o modelo linear prevê $f(x - \eta f'(x)) - f(x) \approx -\eta f'(x)^2 < 0$, mas como uma reta ignora a curvatura, um $\eta$ grande demais ultrapassa o vale.

<!--en:a4371cea-->
::: {.slide title="Cinco Regimes de Tamanho de Passo em uma Bacia Quadrática"}

<!--en:1e95c4dc-->
[Limiar de Estabilidade]{.kicker}

<!--en:4fc2dcc6-->
Em $f(x) = x^2$, em que $f'(x) = 2x$ e a curvatura é $f''(x) \equiv 2$, a descida de gradiente obedece à recorrência exata $x_{t+1} = (1 - 2\eta)x_t = (1 - 2\eta)^{t+1}x_0$, convergindo se e somente se $|1 - 2\eta| < 1$ ($0 < \eta < 1 = 2/f''$):

<!--en:02cd92ed-->
- **$0 < \eta < \tfrac{1}{2}$ (monótono cauteloso):** em $\eta = 0.05$, os iterados descem lentamente por um lado da bacia ($x_{10} = 0.349$).

<!--en:fc0c0d59-->
- **$\eta = \tfrac{1}{2} = 1/f''$ (exato em um passo):** aterrissa em $x_1 = 0$ imediatamente.

<!--en:83fea6e5-->
- **$\tfrac{1}{2} < \eta < 1$ (oscilação amortecida):** em $\eta = 0.9$, os iterados saltam de um lado ao outro do vale e decaem ($x_{10} = 0.107$).

<!--en:8a4cd993-->
- **$\eta = 1 = 2/f''$ vs. $\eta > 1$:** em $\eta = 1$, os iterados saltam indefinidamente entre $\pm x_0$; em $\eta = 1.1$, explodem ($x_{10} = +6.19$).

<!--en:fb24896d-->
::: {.slide title="Curvatura e o Teste da Segunda Derivada"}

<!--en:5dac73e9-->
[Geometria de Segunda Ordem]{.kicker}

<!--en:fddd8c7b-->
- **Segunda derivada $f'' = \frac{d^2 f}{dx^2}$:** mede a taxa de variação da inclinação $f'$.

<!--en:6d99243a-->
- **Mínimo local estrito ($f'(x_0)=0, f''(x_0)>0$):** como $\lim_{\epsilon \to 0} f'(x_0+\epsilon)/\epsilon > 0$, a inclinação $f'$ é negativa logo à esquerda de $x_0$ e positiva logo à direita; pelo TVM, $f$ desce até $x_0$ e sobe a partir dele (linha superior: bacia).

<!--en:49723cd0-->
- **Máximo local estrito ($f'(x_0)=0, f''(x_0)<0$):** a inclinação $f'$ passa de $+$ para $-$ (linha do meio: domo).

<!--en:ede60566-->
- **Caso plano inconclusivo ($f''(x_0)=0$):** em $x_0 = 0$, $x^3$ (inflexão), $x^4$ (mínimo) e $-x^4$ (máximo) têm todos $f'(0) = f''(0) = 0$ (linha inferior).

<!--en:7f381acd-->
::: {.slide title="Modelos Locais de Ordem Superior: Polinômios de Taylor"}

<!--en:ae4c2bd3-->
[Expansão de Taylor]{.kicker}

<!--en:1d818021-->
- **Igualando $n$ derivadas em $x_0$:** o único polinômio de grau $n$ cujo valor e primeiras $n$ derivadas coincidem com os de $f$ em $x_0$ é o **polinômio de Taylor**:
  $$P_n(x) = \sum_{i=0}^{n} \frac{f^{(i)}(x_0)}{i!}(x - x_0)^i$$

<!--en:154621db-->
- **Reta tangente ($P_1$) vs. melhor parábola ($P_2$):** para $\sin x$, $P_2(x) = \sin x_0 + \cos x_0(x-x_0) - \tfrac{1}{2}\sin x_0(x-x_0)^2$ acompanha a curvatura em uma janela muito mais ampla do que $P_1$.

<!--en:778b4bd4-->
- **Softplus em $x_0 = 0$:** como $s'''(0) = 0$ e $s^{(4)}(0) = -\tfrac{1}{8}$, $P_4(x) = \log 2 + \tfrac{x}{2} + \tfrac{x^2}{8} - \tfrac{x^4}{192}$, coincidindo com $s(0.5)$ até $5 \times 10^{-6}$.

<!--en:56c1305b-->
::: {.slide title="Resto de Lagrange: Erro Exato via Teorema de Rolle"}

<!--en:58d604fe-->
[Limitantes de Erro]{.kicker}

<!--en:df3257e9-->
- **Resto exato de Lagrange:** para $f$ $(n+1)$ vezes diferenciável, $f(x) = P_n(x) + \frac{f^{(n+1)}(\xi)}{(n+1)!}(x - x_0)^{n+1}$ para algum $\xi$ estritamente entre $x_0$ e $x$.

<!--en:ca3d749c-->
- **Demonstração telescópica:** variar o ponto base $t$ em $G(t)$ e aplicar o teorema de Rolle ($G'(\xi) = 0$) cancela termos adjacentes pela regra do produto.

<!--en:9d0498fa-->
- **Casos especiais centrais:** $n = 0$ é o TVM; $n = 1$ fornece $f(x_0) + f'(x_0)u + \tfrac{1}{2}f''(\xi)u^2$.

<!--en:d5f338b8-->
::: {.slide title="Verificando a Escala do Resto de Taylor em Eixos Log-Log"}

<!--en:078a4810-->
[Ordem de Precisão]{.kicker}

<!--en:875989cc-->
Quando $|f^{(n+1)}|$ é limitada perto de $x_0$, o erro de pior caso de $P_n$ em $|x - x_0| \le h$ escala como $O(h^{n+1})$, de modo que reduzir a janela $h$ pela metade divide o erro por $2^{n+1}$ ($4$ para $P_1$, $8$ para $P_2$ e $16$ para $P_3$):

<!--en:b33fd3b7-->
- **Testando $e^x$ em torno de $x_0 = 0$:** aqui $P_n(x) = \sum_{k=0}^n x^k/k!$ e $|e^x - P_n(x)| = \frac{e^\xi |x|^{n+1}}{(n+1)!}$.

<!--en:ba7a84bb-->
- **Razões ao dividir pela metade:** nas janelas $h \in \{0.4, 0.2, 0.1, 0.05\}$, as razões entre erros consecutivos se aproximam de $2^{n+1} = 4, 8, 16$.

<!--en:8067869d-->
- **Inclinações log-log:** em eixos log-log, $\log(\text{error}) \approx (n+1)\log h + c$ é traçado como retas de inclinações $2$, $3$ e $4$.

<!--en:1e1bb12e-->
::: {.slide title="Funções Analíticas vs. Suaves: Quando as Séries Falham"}

<!--en:f57e5ef5-->
[Armadilha da Analiticidade]{.kicker}

<!--en:449271c6-->
- **Quando a série infinita converge para $f$:** para $e^x$, $|R_n(x)| \le \frac{e^{|x|}|x|^{n+1}}{(n+1)!}$ $\to$ $0$ quando $n \to \infty$ para todo $x \in \mathbb{R}$ porque os fatoriais superam as potências, demonstrando que $e^x = \sum_{n=0}^\infty x^n/n!$.

<!--en:0c75fe6a-->
- **Suave ($C^\infty$) não implica analítica:** a função de vale plano $f(x) = e^{-1/x^2}$ (com $f(0) = 0$) é infinitamente diferenciável em toda parte, mas $f^{(n)}(0) = 0$ para todo $n \ge 0$.

<!--en:50400f0f-->
- **Por que a otimização usa $P_n$ finitos:** sua série de Taylor em $0$ é identicamente $0$, coincidindo com $f$ apenas em $x = 0$. Todas as demonstrações em otimização usam, portanto, $P_1$ ou $P_2$ finitos com o resto de Lagrange exato $R_n$.

<!--en:50ab973e-->
::: {.slide title="O Lema da Descida e Tamanhos de Passo Seguros"}

<!--en:5f0f884a-->
[Garantia de Otimização]{.kicker}

<!--en:6bddbf95-->
Aplicar o resto de Lagrange com $n = 1$ converte um limite $L$ sobre a curvatura ($|f''| \le L$, ou gradiente $L$-lipschitziano $|f'(u)-f'(v)| \le L|u-v|$) em um tamanho de passo seguro garantido para a descida de gradiente:

<!--en:5eaf58c5-->
- **Teto quadrático superior:** como $f''(\xi) \le L$, qualquer passo $u$ obedece a $f(x+u) \le f(x) + f'(x)u + \tfrac{L}{2}u^2$.

<!--en:b30ad441-->
- **Substituindo $u = -\eta f'(x)$:**
  $$f\bigl(x - \eta f'(x)\bigr) \le f(x) - \eta\Bigl(1 - \frac{L\eta}{2}\Bigr)f'(x)^2$$

<!--en:e691d3e9-->
- **Faixa segura e passo ótimo:** a perda decresce estritamente sempre que $0 < \eta < 2/L$ e $f'(x) \ne 0$. A redução garantida é maximizada em $\eta = 1/L$ (o vértice da parábola teto), produzindo uma queda de pelo menos $f'(x)^2/(2L)$.

<!--en:2380a225-->
- **Verificação na perda logística:** como $\ell''(w) \le \tfrac{1}{4} = L$, todo $\eta < 8$ é globalmente seguro e $\eta = 1/L = 4$ é ótimo.

<!--en:8dabf973-->
::: {.slide title="Método de Newton: Saltando para o Mínimo da Parábola"}

<!--en:f20fdef3-->
[Otimização de Segunda Ordem]{.kicker}

<!--en:794223b4-->
- **Usando a curvatura local $f''(x_t)$ em vez do $L$ global:** ajuste a parábola local de Taylor $q(x) = f(x_t) + f'(x_t)(x-x_t) + \tfrac{1}{2}f''(x_t)(x-x_t)^2$.

<!--en:e9803d8e-->
- **Minimizando $q(x)$ quando $f''(x_t) > 0$:** igualar $q'(x) = f'(x_t) + f''(x_t)(x-x_t) = 0$ produz a **atualização de Newton**:
  $$x_{t+1} = x_t - \frac{f'(x_t)}{f''(x_t)}$$

<!--en:48fabfc6-->
- **Convergência quadrática perto de $x^\star$:** expandir $0 = f'(x^\star)$ em torno de $x_t$ até primeira ordem com resto de Lagrange fornece a recorrência do erro $e_{t+1} = \frac{f'''(\xi_t)}{2f''(x_t)}e_t^2$, elevando o erro ao quadrado a cada passo.

<!--en:5ca578e5-->
::: {.slide title="Convergência Quadrática de Newton vs. Divergência Longe do Mínimo"}

<!--en:09c20191-->
[Bacia de Atração]{.kicker}

<!--en:ad81c0e9-->
Perto de um minimizador com $f''(x^\star) > 0$, o método de Newton dobra o número de dígitos corretos por passo — mas longe de $x^\star$, a pequena curvatura local torna a parábola quase plana e arremessa os iterados para fora da bacia de atração:

<!--en:eb3b5d8a-->
Na função estritamente convexa $f(x) = x\arctan x - \tfrac{1}{2}\log(1+x^2)$, em que $f'(x)=\arctan x$ e $f''(x)=1/(1+x^2)$, o método de Newton converge a partir de $x_0 = 1.3$, mas diverge abruptamente a partir de $x_0 = 1.4$ ($|x_0| \gtrsim 1.39$), a menos que o passo seja **amortecido**.

<!--en:5b2be2af-->
::: {.slide title="Quinas Não Diferenciáveis e Subdiferenciais"}

<!--en:5be85ade-->
[Cálculo Não Suave]{.kicker}

<!--en:850c7493-->
- **Inclinações laterais discordantes:** em $x = 0$, $|x|$ tem $f'_-(0) = -1$ e $f'_+(0) = +1$, enquanto $\mathrm{ReLU}(x) = \max(0, x)$ tem $f'_-(0) = 0$ e $f'_+(0) = +1$.

<!--en:2ae52d58-->
- **Subgradientes convexos:** uma inclinação $g$ é um **subgradiente** de uma função convexa $f$ em $x$ se sua reta sustenta o gráfico por baixo para todo $y$:
  $$f(y) \ge f(x) + g\,(y - x)$$

<!--en:b82f3a28-->
- **O subdiferencial $\partial f(x)$:** em uma quina, as inclinações de suporte formam o intervalo $[f'_-(x), f'_+(x)]$, de modo que $\partial |x|(0) = [-1, 1]$ e $\partial\,\mathrm{ReLU}(0) = [0, 1]$.

<!--en:090f45e8-->
- **Otimalidade convexa:** um ponto $x^\star$ é um mínimo global de uma $f$ convexa se, e somente se, $0 \in \partial f(x^\star)$.

<!--en:a573186c-->
::: {.slide title="Suavizar a ReLU Explica o Intervalo do Subdiferencial"}

<!--en:e8c42aee-->
[Inclinações Limite]{.kicker}

<!--en:ce1f4a5d-->
- **Aproximação pela softplus aguçada:** a função suave $\mathrm{softplus}_\beta(x) = \frac{1}{\beta}\log(1 + e^{\beta x})$ converge uniformemente para $\mathrm{ReLU}(x)$ quando $\beta \to \infty$.

<!--en:e90169fc-->
- **As inclinações preenchem $[0, 1]$ perto da quina:** sua derivada é $\sigma(\beta x)$, que faz uma transição suave de $0$ a $1$ ao longo de uma janela de largura $O(1/\beta)$ em torno da origem.

<!--en:f1699632-->
- **Convenção dos frameworks em $x = 0$:** na quina exata $x = 0$, os frameworks retornam um único valor fixo de $\partial f(0)$ por convenção:

<!--en:d674449a-->
::: {.slide title="Peculiaridades de Subgradientes Encadeados em Ponto Flutuante"}

<!--en:e757f247-->
[Autodiff em Quinas]{.kicker}

<!--en:5b545aba-->
Encadear convenções fixas de subgradiente ao longo de um grafo composto pode produzir um número que não é um subgradiente válido da função composta:

<!--en:b319c840-->
- **A função identidade escrita com duas quinas:** para $\varphi(x) = \mathrm{ReLU}(x) - \mathrm{ReLU}(-x) = x$, a derivada verdadeira é $1$ em toda parte, mas em $x = 0$ o encadeamento mecânico com $\mathrm{ReLU}'(0) = 0$ retorna $0 + 0 = 0$:

<!--en:3adad43a-->
**Por que o treinamento com SGD não é afetado (Bertoin et al., 2021, conforme corrigido na errata de 2023):** acionar essa discrepância exige que uma pré-ativação caia exatamente em $0.0$. Na aritmética `float32` de 32 bits, variar $\mathrm{ReLU}'(0)$ dentro de $[0, 1]$ altera os gradientes em apenas alguns minilotes por milhão em $\sim 10^{-3}$, produzindo acurácia de treinamento e de teste idêntica.

<!--en:4f9b1c6d-->
::: {.slide title="Teste de Conceitos: Cálculo de Uma Variável"}

<!--en:b6d9a92f-->
[Revisão e Prática]{.kicker}

<!--en:8ea0808f-->
Resolva estas três questões usando o resto de Taylor, o lema da descida e a definição de subdiferencial:

<!--en:64d55e76-->
1. **Escala do erro de Taylor:** para uma função suave com quarta derivada limitada, por qual fator o erro de pior caso do polinômio de Taylor cúbico $P_3(x)$ em $|x - x_0| \le h$ diminui quando $h$ é reduzido por um fator de $3$?

<!--en:db97c316-->
2. **Taxa de aprendizado segura:** suponha que uma perda $\ell(w)$ satisfaça $|\ell''(w)| \le L = 10$ em toda parte. Quais tamanhos de passo $\eta$ têm garantia pelo lema da descida de reduzir $\ell$, e qual $\eta$ maximiza a queda garantida em um passo?

<!--en:d5a5683c-->
3. **Otimalidade por subgradiente:** para $F(x) = |x| + \frac{1}{2}(x - 1)^2$, use $\partial F(0) = \partial|x|(0) + (0 - 1)$ para verificar se $x = 0$ é o minimizador global.

<!--en:557b98b6-->
**Respostas:**

<!--en:472ef86f-->
1. Pelo resto de Lagrange, $|R_3(x)| \le \frac{\max|f^{(4)}|}{4!}h^4$, de modo que dividir $h$ por $3$ reduz o limite do erro por $3^4 = 81$.

<!--en:a747b200-->
2. Todo tamanho de passo $0 < \eta < 2/L = 0.2$ tem garantia de reduzir $\ell$, e $\eta^\star = 1/L = 0.1$ maximiza a redução garantida $\ell'(w)^2 / (2L) = \ell'(w)^2 / 20$.

<!--en:8bc001c2-->
3. Em $x = 0$, $\partial F(0) = [-1, 1] - 1 = [-2, 0]$. Como $0 \in [-2, 0]$, a condição de otimalidade $0 \in \partial F(0)$ é satisfeita e $x = 0$ é o único minimizador global.

<!--en:4f4afb25-->
::: {.slide title="Resumo: Caixa de Ferramentas do Cálculo de Uma Variável"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:9554c097-->
| Conceito / teorema | Formulação matemática | Papel em aprendizado profundo e otimização |

<!--en:f7a7c904-->
| **Aproximação linear** | $f(x+\epsilon) = f(x) + \epsilon f'(x) + o(\epsilon)$ | Modelo local de inclinação; demonstra as regras da soma, do produto e da cadeia |

<!--en:c5d14e95-->
| **Softplus e sigmoide** | $s(x)=\log(1+e^x)$, $s'=\sigma$, $s''=\sigma(1-\sigma) \le \tfrac{1}{4}$ | Contraparte suave de $\mathrm{ReLU}$; curvatura da perda logística binária |

<!--en:4ada72eb-->
| **Teorema do valor médio** | $f'(\xi) = \frac{f(b)-f(a)}{b-a}$ para algum $\xi \in (a,b)$ | Conecta derivadas pontuais à monotonicidade em intervalos |

<!--en:ee9929c2-->
| **Taylor e $R_n$ de Lagrange** | $f(x) = \sum_{i=0}^n \frac{f^{(i)}(x_0)}{i!}(x-x_0)^i + \frac{f^{(n+1)}(\xi)}{(n+1)!}(x-x_0)^{n+1}$ | Quantifica o erro de truncamento $O(h^{n+1})$ de modelos locais de grau $n$ |

<!--en:270489d6-->
| **Lema da descida** | $f(x-\eta f'(x)) \le f(x) - \eta(1 - \frac{L\eta}{2})f'(x)^2$ | Certifica taxas de aprendizado seguras $0 < \eta < 2/L$ e o passo ótimo $\eta = 1/L$ |

<!--en:1157889c-->
| **Método de Newton** | $x_{t+1} = x_t - f'(x_t)/f''(x_t)$, $e_{t+1} \approx \frac{f'''(x^\star)}{2f''(x^\star)}e_t^2$ | Minimiza a parábola local $P_2$; convergência local quadrática |

<!--en:3cde1152-->
| **Subdiferencial** | $\partial f(x) = \{g : f(y) \ge f(x) + g(y-x)\ \forall y\}$ | Trata quinas de $\mathrm{ReLU}$ e $\|x\|$; mínimo global se, e somente se, $0 \in \partial f(x)$ |
