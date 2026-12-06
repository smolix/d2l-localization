<!--en:3f1a15d6-->
# Esperanças e Seus Gradientes

<!--en:d285a975-->
Quase toda perda que minimizamos até aqui é uma média: sobre um minilote de exemplos, sobre máscaras aleatórias de dropout ou sobre ruído injetado em uma entrada. Enquanto a fonte de aleatoriedade não depender dos parâmetros do modelo, diferenciar tal média é imediato. A derivada de uma média é igual à média das derivadas, de modo que a descida de gradiente em minilotes a calcula diretamente sem nenhum maquinário adicional. A dificuldade surge quando os parâmetros controlam a própria distribuição de probabilidade. Um autoencoder variacional sorteia seu código latente de uma distribuição cuja média e variância são produzidas por seu codificador; um agente de gradiente de política (:numref:`sec_policygradient`) amostra ações da própria política que está tentando aprimorar. Em ambos os casos, a função objetivo é uma esperança sobre amostras cuja distribuição muda com os parâmetros, mas uma amostra, uma vez sorteada, é apenas um número. Ela não carrega memória do parâmetro que a gerou.

<!--en:0e647f2b-->
Considere o problema mais simples desse tipo. Seja $X\sim\mathcal N(\theta,1)$ uma variável aleatória normal com média $\theta$ e variância unitária, e tome a perda quadrática esperada

<!--en:70bed0aa-->
A forma fechada decorre imediatamente escrevendo $X=\theta+Z$ com $Z$ normal padrão: $\mathbb{E}[(\theta+Z)^2]=\theta^2+2\theta\,\mathbb{E}[Z]+\mathbb{E}[Z^2]$, em que $\mathbb{E}[Z]=0$ por simetria e $\mathbb{E}[Z^2]=1$ (:numref:`subsec_mdl-integration-by-parts`). Em $\theta=1.5$, a derivada exata é $\ell'(1.5)=3$. Na prática, contudo, um modelo consegue sortear amostras de $X$, mas não consegue avaliar $\ell(\theta)$ em forma fechada. Como podemos então estimar $\ell'(\theta)$ apenas a partir de amostras?

<!--en:b1d3ee51-->
O cálculo oferece duas respostas fundamentalmente distintas. Ambas expressam a esperança como uma integral (:numref:`sec_mdl-integral_calculus`) e passam a derivada para dentro dela. A partir daí elas divergem: o estimador pela *função escore* diferencia a densidade de probabilidade deixando as amostras intocadas, ao passo que o estimador *por trajetória* (pathwise) diferencia as amostras deixando a densidade do ruído intocada. Nenhum dos métodos domina em todos os cenários, e compará-los (:numref:`subsec_mdl-stochastic-gradient-estimators`) é o objetivo central desta seção. Primeiro, recordamos brevemente como esperanças são escritas como integrais e estabelecemos quando é válido passar uma derivada para dentro de uma integral, pois é nessa etapa que erros sutis podem surgir.

<!--en:9338789b-->
## Esperanças como Integrais

<!--en:3b603a20-->
Antes de diferenciar qualquer expressão, vamos fixar nossa notação para densidades e esperanças. O capítulo de probabilidade desenvolve ambas as noções em detalhes (:numref:`sec_mdl-random_variables`); aqui nós as reenunciamos na linguagem integral da seção anterior. Uma **densidade** de probabilidade em um domínio $\mathcal X$ é uma função não negativa cuja integral total vale $1$:

<!--en:373ce6f4-->
A probabilidade de uma variável aleatória $X$ com densidade $p$ cair em um intervalo $[a, b]$ é a área sob $p$ naquele intervalo, $P(a\le X\le b)=\int_a^b p(x)\,dx$ (:numref:`sec_mdl-random_variables`). Como uma densidade mede probabilidade por unidade de comprimento e não probabilidade em si, seu valor pode exceder $1$; por exemplo, a densidade uniforme em $[0,\tfrac12]$ vale $2$ em todo o seu suporte. Nosso principal exemplo corrente é a distribuição **normal padrão** $\mathcal N(0,1)$, cuja densidade $p(z)=e^{-z^2/2}/\sqrt{2\pi}$ é normalizada pela integral gaussiana da :numref:`sec_mdl-integral_calculus`.

<!--en:d0ccdf79-->
Uma **esperança** calcula a média ponderada de $X$, ou de uma função $g(X)$, ponderando cada resultado por sua densidade de probabilidade:

<!--en:8826562a-->
A esperança $\mathbb{E}[g(X)]$ está bem definida sempre que a integral converge absolutamente, $\int_{\mathcal X}|g(x)|\,p(x)\,dx<\infty$. Distribuições de cauda pesada podem violar essa condição; a densidade de Cauchy no exercício :exref:`ex_mdl-integral-calculus-heavy-tails`, por exemplo, não possui média finita.

<!--en:8228c5e8-->
Em aprendizado profundo, esperanças raramente possuem expressões em forma fechada e frequentemente vivem em milhares de dimensões, onde a quadratura numérica em uma grade está fora de cogitação. Em vez disso, sorteamos amostras independentes $x_1,\ldots,x_n$ de $p$ e formamos a média amostral $\frac1n\sum_{i=1}^n g(x_i)$, conhecida como estimativa de *Monte Carlo*. Se uma única amostra $g(X)$ tem desvio padrão $\sigma$, a média de Monte Carlo tem raiz do erro quadrático médio igual a $\sigma/\sqrt n$, independentemente da dimensão (:numref:`subsec_mdl-monte-carlo`). Ambos os estimadores de gradiente nesta seção são médias de Monte Carlo dessa forma. Como ambos são não viesados para o mesmo gradiente verdadeiro, eles diferem apenas na dispersão de uma única amostra, tornando o desvio padrão de uma amostra $\sigma$ o critério natural para compará-los.

<!--en:e20f990a-->
## Diferenciação sob o Sinal de Integral

<!--en:1477f52a-->
### A Troca de Ordem

<!--en:b5602bf7-->
Nossa perda de exemplo $\ell(\theta)=\mathbb{E}[X^2]$ é uma integral que varia com um parâmetro $\theta$. Em geral, um parâmetro pode afetar uma integral em dois lugares: por meio dos limites de integração, tratados pelo teorema fundamental do cálculo (:numref:`sec_mdl-integral_calculus`), ou por meio do próprio integrando.

<!--en:56d252b2-->
Quando os limites de integração são fixos e apenas o integrando depende de $\theta$, diferenciamos passando a derivada para dentro da integral:

<!--en:fdc5a885-->
Geometricamente, a taxa de variação da área total é igual à integral da taxa pontual de variação da altura. Vamos nos referir a essa comutação entre derivada e integral como a *troca*; ambos os estimadores de gradiente dependem dela. À primeira vista, a identidade parece inofensiva, já que uma derivada é um limite de quocientes de diferenças, uma integral é um limite de somas, e somas e diferenças finitas sempre comutam. Contudo, trocar dois limites nunca é automático e exige condições de regularidade. Em um intervalo limitado de $x$, a continuidade de $\partial_\theta f$ em ambas as variáveis é suficiente. Em um domínio ilimitado, precisamos também de uma função integrável de $x$ que domine $|\partial_\theta f(x,\theta')|$ para todo $\theta'$ próximo de $\theta$ (consequência imediata do teorema da convergência dominada, citado sem demonstração a partir de :cite:`Folland.1999`). Para nosso exemplo corrente $f(x,\theta)=x^2p_\theta(x)$ com densidade normal, tal cota dominante sempre existe porque a cauda gaussiana decai mais rápido do que qualquer polinômio cresce.

<!--en:a40c20bc-->
### A Regra de Leibniz

<!--en:e93e67ef-->
Quando os limites de integração também se movem com $\theta$, a simples troca é incompleta e produz a resposta errada. A regra de Leibniz fornece os termos de fronteira ausentes: a variação interior e as fronteiras em movimento simplesmente se somam (:numref:`fig_mdl-leibniz-boundary`).

<!--en:fe9a187b-->
**Proposição (regra de Leibniz).** *Sejam $f$ e $\partial_\theta f$ contínuas em uma região que contenha $\{(x,\theta):x\in[a(\theta),b(\theta)]\}$ para $\theta$ em um intervalo aberto, e sejam $a$ e $b$ diferenciáveis. Então*

<!--en:169bec48-->
**Demonstração.** Defina $H(\alpha,\beta,\theta)=\int_\alpha^\beta f(x,\theta)\,dx$. Pelo teorema fundamental do cálculo, $\partial_\beta H=f(\beta,\theta)$ e $\partial_\alpha H=-f(\alpha,\theta)$, enquanto a troca no intervalo limitado $[\alpha,\beta]$ fornece $\partial_\theta H=\int_\alpha^\beta\partial_\theta f\,dx$. Como todas as três derivadas parciais são contínuas, a regra da cadeia multivariável (:numref:`sec_mdl-chain-rule-graphs`) aplica-se à composição $\theta\mapsto H(a(\theta),b(\theta),\theta)$ e combina os três termos ponderados por $a'(\theta)$, $b'(\theta)$ e $1$. $\blacksquare$

<!--en:c19a50dc-->
![A regra de Leibniz para $f(x,\theta)=x/\theta$ em $[0,\theta]$, o exemplo uniforme. Quando $\theta$ aumenta em $d\theta$, a curva do integrando desloca-se para $f(\cdot,\theta+d\theta)$ (tracejada; aqui ela desce, de modo que a região hachurada representa área perdida), enquanto a fronteira direita move-se para fora e varre uma faixa de altura $f(b,\theta)$ e largura $b'\,d\theta$.](../img/mdl-cal-leibniz-boundary.svg)

<!--en:247352ce-->
Ignorar o termo de fronteira não é uma pequena imprecisão; isso pode inverter o sinal da derivada. Suponha que $X$ seja uniforme em $[0,\theta]$, com densidade $1/\theta$ nesse intervalo. Sua média é $\mathbb{E}[X]=\int_0^\theta\frac x\theta\,dx=\frac\theta2$, cuja derivada vale $+\tfrac12$. Diferenciar apenas o integrando produz $\int_0^\theta-\frac{x}{\theta^2}\,dx=-\tfrac12$, que tem o sinal errado. Somar a contribuição da fronteira superior $f(\theta,\theta)\,b'(\theta)=\frac\theta\theta\cdot1=1$ restaura a derivada verdadeira, $-\tfrac12+1=+\tfrac12$. Sempre que o suporte de uma distribuição depender do parâmetro, a simples troca sozinha não é válida (o exercício :exref:`ex_mdl-integral-calculus-moving-support` desenvolve o caso de $\mathbb{E}[X^2]$).

<!--en:32f61b8d-->
### Log-Integral-Exp

<!--en:0c269f13-->
A troca também produz o análogo contínuo da função log-soma-exp. Aplicar a regra da cadeia e a :eqref:`eq_mdl-diff-under-integral` a $\log\int e^{\theta x}p(x)\,dx$ resulta em

<!--en:e600e67b-->
O lado direito é a média de $x$ sob a densidade exponencialmente *inclinada* proporcional a $e^{\theta x}p(x)$. Para a densidade normal padrão, completar o quadrado via $\theta z-\tfrac12z^2=\tfrac12\theta^2-\tfrac12(z-\theta)^2$ mostra que a densidade inclinada é $\mathcal N(\theta,1)$ e que $\log\mathbb{E}[e^{\theta Z}]=\theta^2/2$, cuja derivada $\theta$ é de fato a média inclinada. Assim como o gradiente de log-soma-exp é o vetor softmax, o gradiente de log-integral-exp é uma esperança. Reencontraremos essa identidade como a derivada $A'(\eta)$ da função log-partição na :numref:`sec_mdl-exponential-family`.

<!--en:1b3e03ee-->
## Gradientes pela Função Escore e por Trajetória

<!--en:94ff0dca-->
Aplicar a troca a uma perda esperada produz a integral $\int g(x)\,\partial_\theta p_\theta(x)\,dx$. Infelizmente, não podemos estimar essa integral diretamente por amostragem de Monte Carlo: $\partial_\theta p_\theta$ não é uma densidade de probabilidade (assume valores tanto positivos quanto negativos e integra zero), de modo que não podemos sortear amostras dela. Duas identidades simples reescrevem essa integral de volta como uma esperança que amostras conseguem estimar.

<!--en:19b0f589-->
### O Estimador pela Função Escore

<!--en:1dc30004-->
Seja $p_{\boldsymbol\theta}$ uma densidade parametrizada por $\boldsymbol\theta$. Aplicar a regra da cadeia a $\log p_{\boldsymbol\theta}(x)$ fornece a **identidade da derivada logarítmica**:

<!--en:56acc4b3-->
Em palavras, o gradiente de uma densidade é igual à própria densidade multiplicada pelo gradiente de seu logaritmo, um vetor conhecido como **escore** $\nabla_{\boldsymbol\theta}\log p_{\boldsymbol\theta}$. Sempre que a troca é válida e o suporte de $p_{\boldsymbol\theta}$ não se move com $\boldsymbol\theta$, o escore tem esperança nula: $\mathbb{E}[\nabla_{\boldsymbol\theta}\log p_{\boldsymbol\theta}(X)]=\int\nabla_{\boldsymbol\theta}p_{\boldsymbol\theta}\,dx=\nabla_{\boldsymbol\theta}\int p_{\boldsymbol\theta}\,dx=\nabla_{\boldsymbol\theta}1=\mathbf 0$. A densidade uniforme em $[0,\theta]$ mostra por que o suporte fixo é essencial: seu escore é $\partial_\theta\log(1/\theta)=-1/\theta$, cuja esperança vale $-1/\theta\ne0$, pois diferenciar $\int_0^\theta p_\theta(x)\,dx=1$ também captura o termo de fronteira $p_\theta(\theta)=1/\theta$. A propriedade de média zero do escore é também o ponto de partida para a informação de Fisher (:numref:`sec_mdl-maximum_likelihood`).

<!--en:07bc2d7f-->
Multiplicar a :eqref:`eq_mdl-log-derivative` por uma função $g(x)$ que não dependa de $\boldsymbol\theta$ e integrar fornece a **identidade da função escore**:

<!--en:4a3fd967-->
Essa identidade transforma o gradiente de uma perda esperada de volta em uma esperança sob $p_{\boldsymbol\theta}$: a perda $g(x)$ de cada amostra é ponderada pela intensidade com que $\boldsymbol\theta$ aumenta a log-probabilidade daquela amostra. Para estimá-la por Monte Carlo, sorteamos amostras $x_i\sim p_{\boldsymbol\theta}$ e tiramos a média de $g(x_i)\nabla_{\boldsymbol\theta}\log p_{\boldsymbol\theta}(x_i)$. Em aprendizado por reforço, este é o estimador REINFORCE dos métodos de gradiente de política (:numref:`sec_policygradient`) :cite:`Williams.1992`. (Se $g$ também depender diretamente de $\boldsymbol\theta$, a regra do produto simplesmente acrescenta o termo $\mathbb{E}[\nabla_{\boldsymbol\theta}g(X,\boldsymbol\theta)]$.)

<!--en:20003492-->
Como o escore tem média zero, podemos subtrair de $g(X)$ qualquer **baseline** constante $b$ (independente de $x$) sem enviesar o estimador (:numref:`sec_baselines`): $\mathbb{E}[(g(X)-b)\nabla_{\boldsymbol\theta}\log p_{\boldsymbol\theta}(X)]=\mathbb{E}[g(X)\nabla_{\boldsymbol\theta}\log p_{\boldsymbol\theta}(X)]$. Uma boa escolha de $b$ pode reduzir substancialmente a variância da estimativa.

<!--en:973453ba-->
### O Estimador por Trajetória

<!--en:bccdef04-->
A segunda identidade restaura a memória de $\boldsymbol\theta$ na amostra. Muitas vezes, uma amostra de $p_{\boldsymbol\theta}$ pode ser gerada aplicando-se uma transformação determinística $x=T_{\boldsymbol\theta}(\mathbf z)$ a uma variável auxiliar de ruído $\mathbf z\sim q$ cuja distribuição não depende de $\boldsymbol\theta$. Uma variável aleatória normal $\mathcal N(\mu,\sigma^2)$, por exemplo, é simplesmente $\mu+\sigma z$ com $z\sim\mathcal N(0,1)$. Reescrever a esperança como uma integral sobre $\mathbf z$ remove $\boldsymbol\theta$ completamente da densidade, de modo que a troca produz a **identidade por trajetória**:

<!--en:aeefe2e5-->
Em vez de diferenciar a densidade, esse estimador diferencia diretamente através da amostra: a diferenciação automática percorre o caminho de $\boldsymbol\theta$ passando por $T_{\boldsymbol\theta}$ até $g$. Conhecido como *truque de reparametrização*, é assim que os autoencoders variacionais retropropagam através de variáveis latentes gaussianas :cite:`Kingma.Welling.2014,rezende2014stochastic`. O estimador em si é mais antigo: a literatura de simulação já o utilizava há tempos sob os nomes de derivada por trajetória e de perturbação infinitesimal :cite:`Mohamed.Rosca.Figurnov.ea.2020`. Seu uso válido exige que $T_{\boldsymbol\theta}$ seja diferenciável em $\boldsymbol\theta$, que $g$ seja diferenciável ao longo da trajetória (uma função $g$ de Lipschitz basta quando $X$ possui densidade contínua) e que exista uma cota dominante integrável para a troca. Observe que nenhum termo de fronteira jamais aparece, mesmo que o suporte de $X$ se mova com $\boldsymbol\theta$, porque a integral é tomada sobre $\mathbf z$, cuja densidade $q$ permanece fixa.

<!--en:a7c17d2f-->
A exigência de diferenciabilidade sobre $g$ não é uma tecnicalidade que possamos ignorar. Considere a função degrau $g(x)=\mathbf{1}(x>0)$, que vale $1$ para $x$ positivo e $0$ caso contrário, com $X=\theta+z$. A esperança verdadeira $\mathbb{E}[g(X)]=P(z>-\theta)$ tem derivada $\varphi(\theta)=e^{-\theta^2/2}/\sqrt{2\pi}$, que vale cerca de $0.13$ em $\theta=1.5$. No entanto, a amostra por trajetória $\partial_\theta\mathbf{1}(\theta+z>0)$ vale $0$ para todo $z$, exceto no único ponto $z=-\theta$ (um evento de probabilidade nula), de modo que o estimador por trajetória retorna $0$ com probabilidade $1$. Em contrapartida, a amostra pela função escore $\mathbf{1}(x>0)\,z$ tem esperança $\int_{-\theta}^\infty z\,\varphi(z)\,dz=\bigl[-\varphi(z)\bigr]_{-\theta}^\infty=\varphi(\theta)$, recuperando a derivada exata. Como o estimador pela função escore nunca diferencia através de $g$ nem da etapa de amostragem, ele aplica-se igualmente bem a perdas descontínuas e a distribuições discretas, como escolhas de Bernoulli ou categóricas, nas quais não existe caminho diferenciável de $\boldsymbol\theta$ até a amostra.

<!--en:083e36f9-->
### Comparação entre os Dois Estimadores

<!--en:1ad6927b-->
Temos agora dois estimadores não viesados da mesma derivada, e nosso exemplo corrente $\ell(\theta)=\mathbb{E}[X^2]$ com $X=\theta+z$ é simples o bastante para calcularmos a variância de ambos à mão. Para o estimador por trajetória, uma única amostra contribui com $\partial_\theta(\theta+z)^2 = 2X$, cuja variância é $\textrm{Var}(2X)=4$. Para o estimador pela função escore, o escore da família normal de locação é $\partial_\theta\log p_\theta(X)=X-\theta=z$, de modo que uma amostra contribui com $X^2z$, ou $(X^2-b)z$ quando usamos um baseline $b$. Para encontrar a variância de $X^2z$, usamos os momentos da normal padrão $\mathbb{E}[z^2]=1$, $\mathbb{E}[z^4]=3$ e $\mathbb{E}[z^6]=15$, todos decorrentes da identidade de Stein $\mathbb{E}[g'(Z)]=\mathbb{E}[Z\,g(Z)]$ (:numref:`subsec_mdl-integration-by-parts`). Por simetria, todas as potências ímpares de $z$ anulam-se no segundo momento:

<!--en:e07e4c80-->
Subtrair o quadrado da média $(2\theta)^2$ deixa uma variância de $\theta^4+14\theta^2+15$. O baseline constante que minimiza a variância revela-se igual a $b^\star=\theta^2+3$, reduzindo a variância para $8\theta^2+6$ (exercício :exref:`ex_mdl-integral-calculus-quartic-estimators`). Em $\theta=1.5$, os três desvios padrão de uma única amostra são $2$ para o estimador por trajetória, $7.18$ para o estimador simples pela função escore e $4.90$ para o estimador pela função escore com o baseline ótimo. Embora o baseline ajude de forma perceptível, ele não consegue eliminar a diferença para essa perda, já que $8\theta^2+6>4$ para todo $\theta$.

<!--en:ebeef0a1-->
Vamos testar as três previsões em forma fechada em uma única simulação de Monte Carlo. Como a derivada por trajetória é simplesmente $2x_i$, nem sequer precisamos de diferenciação automática aqui. Se nossa álgebra estiver certa, os três desvios padrão amostrais devem cair perto de $2$, $7.18$ e $4.90$, e cada média amostral deve ficar a poucos erros padrão $\mathrm{sd}/\sqrt n$ da derivada verdadeira $3$.

<!--en:e2d6216f-->
Em execuções típicas, todas as três médias ficam a cerca de dois erros padrão de $3$, e os desvios padrão empíricos coincidem com as previsões em forma fechada dentro de poucos pontos percentuais. Para um orçamento fixo de amostras, a estimativa por trajetória é cerca de $3.6$ vezes mais precisa do que a estimativa simples pela função escore; de modo equivalente, o estimador simples pela função escore precisa de aproximadamente treze vezes mais amostras para atingir a mesma precisão.

<!--en:725435cb-->
Seria um erro, contudo, concluir que o estimador por trajetória sempre apresenta menor variância. Considere uma perda oscilante $g(x)=\sin(\omega x)$, para a qual a derivada verdadeira da esperança é $\omega\cos(\omega\theta)e^{-\omega^2/2}$. A amostra por trajetória $\omega\cos(\omega X)$ escala com a frequência $\omega$ e tem desvio padrão próximo de $\omega/\sqrt2$, ao passo que a amostra pela função escore $\sin(\omega X)\,z$ tem desvio padrão no máximo $\sqrt{\mathbb{E}[z^2]}=1$, pois $|\sin|\le1$. Sempre que um integrando oscila rapidamente, sua derivada pode ser enorme mesmo que seus valores permaneçam limitados. Vamos comparar os dois estimadores em $\omega=1$ e $\omega=3$, reutilizando as amostras já sorteadas.

<!--en:c418b70d-->
Mesmo em $\omega=1$, o estimador pela função escore já apresenta menor dispersão (cerca de $0.5$ contra $0.7$), e em $\omega=3$ ele vence por um fator de três (cerca de $0.7$ contra $2.1$). Ambas as médias amostrais concordam com as derivadas exatas dentro de poucos erros padrão.

<!--en:c9dee437-->
Nenhum dos estimadores domina em todos os problemas. O estimador por trajetória diferencia $g$, de modo que sua variância cresce sempre que $g'$ é grande; o estimador pela função escore multiplica $g$ pelo escore, de modo que sua variância cresce sempre que a própria $g$ é grande. Em ambos os casos, o desvio padrão de uma única amostra $\sigma$ governa quantas amostras são necessárias para uma dada precisão. Como $\sigma$ também depende da distribuição da qual sorteamos amostras, escolher uma distribuição proposta que torne $\sigma$ pequeno conduz diretamente à amostragem por importância, tema da :numref:`sec_mdl-bayesian-computation`.

<!--en:30ac03ff-->
## Resumo

<!--en:d111d520-->
Quando os parâmetros de um modelo governam a distribuição de suas amostras, o gradiente de uma perda esperada precisa ser reescrito como uma esperança antes que a amostragem de Monte Carlo possa estimá-lo. Ambas as maneiras de fazê-lo passam a derivada para dentro da integral, etapa que exige uma cota dominante integrável e, sempre que os limites de integração se movem com o parâmetro, os termos de fronteira da regra de Leibniz. A identidade da função escore diferencia a log-densidade; ela funciona para perdas arbitrárias $g$ e variáveis aleatórias discretas, embora suas amostras escalem com a magnitude de $g$ e possam ser ruidosas sem um bom baseline. A identidade por trajetória diferencia através de uma amostra reparametrizada; ela exige $g$ diferenciável e frequentemente, embora nem sempre, alcança variância muito menor. Como ambos os estimadores têm raiz do erro quadrático médio $\sigma/\sqrt n$ (:numref:`subsec_mdl-monte-carlo`), o desvio padrão de uma única amostra $\sigma$ decide qual deles é preferível em um dado problema.

<!--en:2294243a-->
## Exercícios

<!--en:dff04ff2-->
1. **Um suporte móvel.** Seja $X$ uniforme em $[0,\theta]$ com $\theta>0$, de modo que $\ell(\theta)=\mathbb{E}[X^2]=\int_0^\theta \tfrac{x^2}{\theta}\,dx=\tfrac{\theta^2}{3}$ e $\ell'(\theta)=\tfrac{2\theta}{3}$.
    1. Diferencie $\ell$ com a regra de Leibniz :eqref:`eq_mdl-leibniz`. Que parte do resultado a simples troca :eqref:`eq_mdl-diff-under-integral` produz, e que parte ela deixa escapar?
    1. No suporte, $\log p_\theta(x)=-\log\theta$. Calcule a esperança do estimador pela função escore $X^2\,\partial_\theta\log p_\theta(X)$ da :eqref:`eq_mdl-score-function-gradient`. Em seguida, seja $g$ contínua em $[0,\infty)$. Mostre que a média de $g(X)\,\partial_\theta\log p_\theta(X)$ é igual à simples troca :eqref:`eq_mdl-diff-under-integral` aplicada a $\mathbb{E}[g(X)]=\int_0^\theta g(x)\,p_\theta(x)\,dx$. Qual é o seu viés como estimativa de $\frac{d}{d\theta}\mathbb{E}[g(X)]$, em termos de $g(\theta)$ e $\theta$?
    1. Escreva $X=\theta U$ com $U$ uniforme em $[0,1]$ e calcule a esperança do estimador por trajetória da :eqref:`eq_mdl-pathwise-gradient`. Por que ele não precisa de termo de fronteira, embora o suporte de $X$ se mova com $\theta$?
   :exlabel:`ex_mdl-integral-calculus-moving-support`

<!--en:65cfcb7c-->
1. [code] **Variância dos estimadores para uma quártica.** ● Seja $X\sim\mathcal N(\theta,1)$, escreva $X=\theta+z$ e seja $s(X)=\partial_\theta\log p_\theta(X)=z$ o escore.
    1. Tome $g(X)=X^4$, de modo que $\frac{d}{d\theta}\mathbb{E}[X^4]=4\theta^3+12\theta$. Deduza o estimador por trajetória de uma única amostra a partir da :eqref:`eq_mdl-pathwise-gradient` e o estimador pela função escore de uma única amostra a partir da :eqref:`eq_mdl-score-function-gradient`. Use a identidade do exercício :exref:`ex_mdl-integral-calculus-gaussian-normalizers` (b) para mostrar que ambos têm média $4\theta^3+12\theta$.
    1. Para um baseline constante $b$, mostre que a variância de $(g(X)-b)\,s(X)$ é minimizada por $b^\star=\mathbb{E}[g(X)s(X)^2]/\mathbb{E}[s(X)^2]$. Para $g(X)=X^2$, mostre que $b^\star=\theta^2+3$, e use $\mathbb{E}[z^2]=1$, $\mathbb{E}[z^4]=3$, $\mathbb{E}[z^6]=15$ para deduzir as três variâncias $4$, $\theta^4+14\theta^2+15$ e $8\theta^2+6$ citadas no texto.
    1. Calcule $b^\star$ para $g(X)=X^4$. Com $10^6$ amostras em $\theta\in\{0,1,2\}$, estime os desvios padrão do estimador por trajetória, do estimador pela função escore e do estimador pela função escore com baseline. Para qual $\theta$ o ganho do baseline é maior, e ele chega alguma vez a eliminar a diferença para o estimador por trajetória? Explique a ordenação a partir das magnitudes de $g'$ e de $g$.
    1. Tome $g(x)=\mathbf{1}(x>0)$ em $\theta=1.5$. O texto mostra que o estimador por trajetória vale $0$ para quase toda amostra, enquanto o estimador pela função escore $\mathbf{1}(x>0)\,z$ tem a média correta $\varphi(\theta)=0.1295$. Verifique ambos por simulação.
   :exlabel:`ex_mdl-integral-calculus-quartic-estimators`

<!--en:912fec6b-->
1. [extended] **Gradientes através de um cara ou coroa.** ●● Quando $x$ é uma escolha discreta, não há caminho diferenciável de $\theta$ até a amostra, de modo que o estimador por trajetória não existe. Relaxações contínuas como Gumbel-softmax :cite:`Jang.Gu.Poole.2017,Maddison.Mnih.Teh.2017` criam um substituto diferenciável, e estimadores straight-through :cite:`Bengio.Leonard.Courville.2013` usam a amostra discreta na passagem direta e o substituto na passagem reversa; ambos são viesados em relação à função objetivo original. Este problema mede esse viés. :citet:`Tucker.Mnih.Maddison.ea.2017` o ilustram em um problema simples. Uma única variável de Bernoulli $b\in\{0,1\}$ tem $P(b=1)=\sigma(\theta)$ para um logit $\theta$, e a função objetivo é $\ell(\theta)=\mathbb{E}[(b-t)^2]$ com alvo $t=0.45$. Seja $U$ uniforme em $(0,1)$, seja $\zeta=\log U-\log(1-U)$ e, para uma temperatura $\tau>0$, seja $z=\sigma\bigl((\theta+\zeta)/\tau\bigr)$, o caso de duas classes da relaxação Gumbel-softmax.
    1. Calcule $\ell(\theta)$ e $\ell'(\theta)$ em forma fechada. Qual probabilidade $\sigma(\theta)$ minimiza $\ell$, e algum $\theta$ finito a atinge?
    1. Mostre que $b=\mathbf{1}(z>\tfrac12)$ satisfaz $P(b=1)=\sigma(\theta)$ para todo $\tau$.
    1. Implemente três estimadores de uma única amostra para $\ell'(\theta)$: o REINFORCE :eqref:`eq_mdl-score-function-gradient` com baseline $\ell(\theta)$; o estimador relaxado $\frac{d}{d\theta}(z-t)^2$; e o estimador straight-through $2(b-t)\frac{dz}{d\theta}$, que usa a amostra discreta na perda e a amostra relaxada na derivada. Tabule a média e o desvio padrão de cada estimador em comparação com $\ell'(\theta)$ para $\theta\in\{-2,0,2\}$ e $\tau\in\{1,0.5,0.1\}$. Como o viés de cada estimador depende de $\theta$ e de $\tau$?
    1. Execute a descida de gradiente estocástica em $\theta$ a partir de $\theta=0$ com tamanho de passo $1$ por $5000$ passos com o REINFORCE e com os estimadores relaxado e straight-through em cada $\tau$, substituindo o baseline do REINFORCE por uma média móvel exponencial das perdas passadas. Trace $\ell(\theta)$ ao longo de cada execução. Calcule a função objetivo relaxada $R_\tau(\theta)=\mathbb{E}[(z-t)^2]$ por quadratura sobre $U$ e compare seu minimizador com os valores de $\theta$ nos quais as execuções relaxadas se estabilizam. Como diminuir $\tau$ equilibra o viés do estimador relaxado contra sua variância?
   :exlabel:`ex_mdl-integral-calculus-coin-flip`

<!--en:bc62d015-->
[Discussões](https://d2l.discourse.group/t/36878)

<!--en:bc41bda6-->
Esperanças e Seus Gradientes<br>**diferenciação sob o sinal de integral · regra de Leibniz · função escore (REINFORCE) · reparametrização por trajetória · contrapartidas de variância**

<!--en:7bf6c776-->
::: {.slide title="Quando os Parâmetros Governam a Distribuição de Amostragem"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:ddd904f1-->
- **Onde surge a amostragem parametrizada:** VAEs amostram códigos latentes $\mathbf{x} \sim \mathcal{N}(\boldsymbol{\mu}_{\boldsymbol{\theta}}, \operatorname{diag}(\boldsymbol{\sigma}_{\boldsymbol{\theta}}^2))$ e políticas de RL amostram ações $a \sim \pi_{\boldsymbol{\theta}}(a \mid s)$.

<!--en:d5c84a15-->
- **O obstáculo da quebra do grafo:** uma amostra bruta $x_i \sim p_{\boldsymbol{\theta}}$ é apenas um número sem grafo computacional que a conecte a $\boldsymbol{\theta}$.

<!--en:c2bd7d0a-->
- **Benchmark corrente:** para $X \sim \mathcal{N}(\theta, 1)$ e $\ell(\theta) = \mathbb{E}[X^2] = \theta^2 + 1$, a inclinação verdadeira em $\theta = 1.5$ vale $\ell'(1.5) = 2\theta = 3$.

<!--en:9d932056-->
::: {.slide title="Esperanças como Integrais e Erro de Monte Carlo"}

<!--en:c645f0a9-->
[Fundamentos]{.kicker}

<!--en:57ff7198-->
- **Esperança como integral:** $\mathbb{E}_{X \sim p}[g(X)] = \int_{\mathcal{X}} g(x)p(x)\,dx$, aproximada por $\hat{\mu}_n = \frac{1}{n}\sum_{i=1}^n g(x_i)$.

<!--en:e33e26cd-->
- **RMSE livre de dimensão ($\sigma/\sqrt{n}$):** a raiz do erro quadrático médio escala como $\sigma/\sqrt{n}$ independentemente da dimensão $d$.

<!--en:b0ca989b-->
- **O critério de comparação:** a eficiência amostral de qualquer estimador de gradiente não viesado é governada pelo seu desvio padrão em uma única amostra $\sigma$.

<!--en:7ecd8cca-->
::: {.slide title="Diferenciando sob o Sinal de Integral: A Troca"}

<!--en:cd018cc7-->
[Trocando Limites]{.kicker}

<!--en:cf13888c-->
- **A troca no interior:** em um suporte fixo $\mathcal{X}$, $\frac{d}{d\theta}\int_{\mathcal{X}} f(x, \theta)\,dx = \int_{\mathcal{X}} \frac{\partial f}{\partial\theta}(x, \theta)\,dx$.

<!--en:2a64fffd-->
- **Condições de regularidade:** continuidade conjunta de $\partial_\theta f$ em um intervalo limitado $[a, b]$, somada a uma cota dominante integrável $|\partial_\theta f(x, \theta')| \le M(x)$ em $\mathbb{R}$ ilimitado (satisfeita pelas caudas gaussianas).

<!--en:a816b28d-->
::: {.slide title="Log-Integral-Exp e Inclinação na Família Exponencial"}

<!--en:995312ec-->
[Softmax Contínuo]{.kicker}

<!--en:30a12eb6-->
- **Derivada da log-partição:** diferenciar $\log\int e^{\theta x}p(x)\,dx$ pela troca produz a esperança inclinada $\mathbb{E}_{X \sim \tilde{p}_\theta}[X]$ sob $\tilde{p}_\theta(x) \propto e^{\theta x}p(x)$.

<!--en:e84b7451-->
- **Verificação na normal padrão:** para $Z \sim \mathcal{N}(0, 1)$, $\log\mathbb{E}[e^{\theta Z}] = \tfrac{1}{2}\theta^2$ tem derivada $\theta$, coincidindo com a média de $\tilde{p}_\theta = \mathcal{N}(\theta, 1)$.

<!--en:d1c13cdb-->
::: {.slide title="A Regra de Leibniz: Fronteiras de Integração Móveis"}

<!--en:9f17d24d-->
[Suporte Móvel]{.kicker}

<!--en:8e640428-->
- **Deslocamento interior + fronteiras em varredura:** quando $a(\theta)$ e $b(\theta)$ se movem com $\theta$, a área total varia tanto porque o teto do integrando se desloca verticalmente ($\int_a^b \partial_\theta f\,dx$) quanto porque os extremos varrem horizontalmente ($f(b,\theta)b' - f(a,\theta)a'$).

<!--en:1ebebf63-->
- **Demonstração via regra da cadeia multivariável (§{sec_mdl-chain-rule-graphs}):** defina $H(\alpha, \beta, \theta) = \int_\alpha^\beta f(x, \theta)\,dx$. Pelo TFC, $\partial_\beta H = f(\beta, \theta)$ e $\partial_\alpha H = -f(\alpha, \theta)$, enquanto a troca em intervalo limitado fornece $\partial_\theta H = \int_\alpha^\beta \partial_\theta f\,dx$. Avaliar $\frac{d}{d\theta}H(a(\theta), b(\theta), \theta)$ soma todos os três produtos de caminho.

<!--en:dc8fa72c-->
::: {.slide title="Por Que Ignorar os Termos de Fronteira Inverte o Sinal"}

<!--en:66bdb56c-->
[Armadilha do Suporte Móvel]{.kicker}

<!--en:d003adf3-->
- **Média de Uniforme$(0, \theta)$:** $\mathbb{E}[X] = \int_0^\theta \frac{x}{\theta}\,dx = \frac{\theta}{2}$ tem derivada verdadeira $+\frac{1}{2}$.

<!--en:be336091-->
- **A troca ingênua dá o sinal errado:** diferenciar apenas dentro da integral fornece $\int_0^\theta -\frac{x}{\theta^2}\,dx = -\frac{1}{2}$.

<!--en:31bec4da-->
- **Termo de fronteira de Leibniz:** somar a varredura da parede superior $f(\theta, \theta)b'(\theta) = 1 \cdot 1 = +1$ restaura $-\frac{1}{2} + 1 = +\frac{1}{2}$.

<!--en:fd48abe7-->
::: {.slide title="Por Que Derivadas Brutas de Densidades Não Podem Ser Amostradas"}

<!--en:c0dd27ee-->
[O Obstáculo de Monte Carlo]{.kicker}

<!--en:ba7c2eb4-->
- **$\nabla_{\boldsymbol{\theta}}p_{\boldsymbol{\theta}}(x)$ não é uma densidade:** em $\int g(x)\nabla_{\boldsymbol{\theta}}p_{\boldsymbol{\theta}}(x)\,dx$, $\nabla_{\boldsymbol{\theta}}p_{\boldsymbol{\theta}}$ assume valores negativos e tem integral igual a $\mathbf{0}$.

<!--en:053f5925-->
- **Duas saídas de volta para uma esperança:**
  1. *Função escore:* multiplicar e dividir por $p_{\boldsymbol{\theta}}(x)$ ($\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}$).
  2. *Por trajetória:* mudar variáveis para $X = T_{\boldsymbol{\theta}}(\mathbf{z})$ com $\mathbf{z} \sim q(\mathbf{z})$.

<!--en:7e2b12f1-->
::: {.slide title="O Truque da Derivada Logarítmica e a Função Escore"}

<!--en:72fb7940-->
[Identidade da Função Escore]{.kicker}

<!--en:7a4b0e9f-->
- **Identidade REINFORCE:** usar $\nabla_{\boldsymbol{\theta}}p_{\boldsymbol{\theta}} = p_{\boldsymbol{\theta}}\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}$ fornece $\nabla_{\boldsymbol{\theta}}\mathbb{E}_{p_{\boldsymbol{\theta}}}[g(X)] = \mathbb{E}_{p_{\boldsymbol{\theta}}}[g(X)\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}(X)]$.

<!--en:9189fde2-->
- **Escore de média zero:** em suporte fixo, $\mathbb{E}[\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}(X)] = \mathbf{0}$ (para $\mathcal{N}(\theta, 1)$, $s_\theta(X) = X - \theta = Z$).

<!--en:45f7cbbd-->
- **Generalidade:** nunca diferencia $g(x)$, funcionando portanto para ações discretas e recompensas de caixa-preta.

<!--en:b6c73342-->
::: {.slide title="Redução de Variância via Baselines de Variáveis de Controle"}

<!--en:f3d2f84c-->
[Subtração de Baseline]{.kicker}

<!--en:18cf286f-->
- **Subtração não viesada de baseline:** como $\mathbb{E}[s_\theta(X)] = 0$, substituir $g(X)$ por $g(X) - b$ mantém a média inalterada para qualquer constante $b$.

<!--en:25e62144-->
- **Baseline constante ótimo:** $b^\star = \frac{\mathbb{E}[g(X)s_\theta(X)^2]}{\mathbb{E}[s_\theta(X)^2]}$ ($= \theta^2 + 3$ para $g(X) = X^2$), cortando a variância de $O(\theta^4)$ para $8\theta^2 + 6 = O(\theta^2)$.

<!--en:137c921f-->
::: {.slide title="O Estimador por Trajetória (Reparametrização)"}

<!--en:73f03067-->
[Diferenciando Através de Amostras]{.kicker}

<!--en:a38b4a2f-->
- **Reparametrização ($X = T_{\boldsymbol{\theta}}(\mathbf{z})$, $\mathbf{z} \sim q$):** mudar variáveis para um ruído livre de parâmetros $\mathbf{z}$ fornece $\nabla_{\boldsymbol{\theta}}\mathbb{E}_{p_{\boldsymbol{\theta}}}[g(X)] = \mathbb{E}_{\mathbf{z} \sim q}[\nabla_{\boldsymbol{\theta}}g(T_{\boldsymbol{\theta}}(\mathbf{z}))]$.

<!--en:cb4c414d-->
- **Regra da cadeia direta através de $g$:** para $\mathbf{x} = \boldsymbol{\mu} + \boldsymbol{\sigma}\odot\mathbf{z}$, a retropropagação diferencia $g(\boldsymbol{\mu} + \boldsymbol{\sigma}\odot\mathbf{z})$ diretamente com baixa variância.

<!--en:43e28602-->
::: {.slide title="Quando o Estimador por Trajetória Falha: Degraus e Escolhas Discretas"}

<!--en:ff8d5f64-->
[Fronteira de Diferenciabilidade]{.kicker}

<!--en:acea94ab-->
- **Perda em degrau $g(x) = \mathbf{1}(x > 0)$ em $\theta = 1.5$:** a derivada verdadeira de $\Phi(\theta)$ é $\varphi(1.5) \approx 0.1295$.

<!--en:be87e9a8-->
- **Por trajetória retorna $0$ quase certamente:** o degrau $\theta \mapsto \mathbf{1}(\theta + z > 0)$ é constante em toda parte exceto no salto de probabilidade nula $z = -\theta$.

<!--en:9012c708-->
- **A função escore funciona:** $\mathbb{E}[\mathbf{1}(\theta + Z > 0)Z] = \varphi(\theta) \approx 0.1295$.

<!--en:e220ec5d-->
::: {.slide title="Comparação Analítica de Variância em E[X²]"}

<!--en:e8a496ed-->
[Cálculo Exato de Momentos]{.kicker}

<!--en:4f532f01-->
- **Variâncias exatas em $\ell(\theta) = \mathbb{E}[X^2]$ para $\theta = 1.5$:**
  - *Por trajetória ($2X$):* $\operatorname{Var} = 4 \implies \sigma = 2.000$.
  - *Escore + baseline ($b^\star = \theta^2+3$):* $\operatorname{Var} = 8\theta^2+6 \implies \sigma = 4.899$.
  - *REINFORCE simples ($X^2 Z$):* $\operatorname{Var} = \theta^4+14\theta^2+15 \implies \sigma = 7.181$ (variância $12.9\times$ maior).

<!--en:86fef3fb-->
::: {.slide title="Verificação de Monte Carlo: Trajetória vs. REINFORCE"}

<!--en:a55ebaca-->
[Benchmark Empírico]{.kicker}

<!--en:026d42ef-->
Sortear $n = 200{,}000$ amostras em $\theta = 1.5$ confirma que todos os três estimadores são não viesados para $\ell'(1.5) = 3.0000$ e reproduz os desvios padrão teóricos exatos $2.000$, $7.181$ e $4.899$:

<!--en:038e4738-->
::: {.slide title="Quando o Escore Supera a Trajetória: Perdas de Rápida Oscilação"}

<!--en:a0923fa5-->
[Regime de Alta Frequência]{.kicker}

<!--en:bdacecc5-->
O estimador por trajetória sempre tem menor variância do que o estimador pela função escore? **Não.** Considere a perda oscilante $g(x) = \sin(\omega x)$, em que $\frac{d}{d\theta}\mathbb{E}[\sin(\omega X)] = \omega\cos(\omega\theta)e^{-\omega^2/2}$:

<!--en:164bbae1-->
- **A variância por trajetória escala com $|g'|^2 = O(\omega^2)$:** uma amostra por trajetória vale $\omega\cos(\omega X)$, cujo desvio padrão cresce linearmente com a frequência como $\approx \omega/\sqrt{2}$.

<!--en:6e3c9384-->
- **A variância da função escore é limitada por $|g|^2 \le 1$:** uma amostra pelo escore vale $\sin(\omega X)\,Z$; como $|\sin(\omega X)| \le 1$, seu segundo momento é no máximo $\mathbb{E}[Z^2] = 1$, independentemente de quão grande $\omega$ se torne.

<!--en:2376a307-->
::: {.slide title="Guia de Decisão: Escolhendo um Estimador de Gradiente"}

<!--en:5d233c39-->
[Contrapartidas de Projeto]{.kicker}

<!--en:0498280d-->
| Propriedade / requisito | Função escore (REINFORCE) | Por trajetória (reparametrização) | Relaxado / straight-through (ex.: Gumbel-Softmax) |

<!--en:e17bf90c-->
| **Fórmula central** | $g(X)\,\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}(X)$ | $\nabla_{\boldsymbol{\theta}}g(T_{\boldsymbol{\theta}}(\mathbf{z}))$ $= \mathbf{J}_{T}^\top \nabla_x g$ | Diferencia um substituto suave $z_\tau = \sigma((\theta+\zeta)/\tau)$ |

<!--en:f363d4a4-->
| **Exige $g$ diferenciável?** | **Não** (funciona em degraus e recompensas de caixa-preta) | **Sim** ($g$ deve ser diferenciável/Lipschitz) | **Sim** (a perda substituta deve ser diferenciável) |

<!--en:7d373e79-->
| **Aceita $X$ discreta?** | **Sim** (Bernoulli, ações categóricas) | **Não** (sem caminho contínuo $T_{\boldsymbol{\theta}}(\mathbf{z})$) | **Sim** (aproxima escolha discreta na temperatura $\tau$) |

<!--en:3c989dd4-->
| **Viés** | **Não viesado** (em suporte fixo) | **Não viesado** (para $g$ suave) | **Viesado** (o viés encolhe quando $\tau \to 0$, mas a variância explode) |

<!--en:30aea8c3-->
| **Variância por amostra** | Escala com $\|g(X)\|^2$ (precisa de baseline $b$) | Escala com $\|\nabla_x g(X)\|^2$ (baixa para $g$ suave) | Controlada pela temperatura $\tau$ (compromisso entre viés e variância) |

<!--en:62658bfe-->
::: {.slide title="Teste de Conceitos: Diferenciando Esperanças"}

<!--en:b6d9a92f-->
[Revisão e Prática]{.kicker}

<!--en:02d1b095-->
Resolva estas três questões sobre a regra de Leibniz, a função escore e os estimadores por trajetória:

<!--en:14ca7ad6-->
1. **Viés por suporte móvel:** para $X \sim \mathrm{Uniform}(0, \theta)$ com densidade $p_\theta(x) = 1/\theta$ em $[0, \theta]$, o escore é $\partial_\theta \log(1/\theta) = -1/\theta$. Qual é a esperança do estimador pela função escore $X^2 \partial_\theta \log p_\theta(X)$ para $\ell(\theta) = \mathbb{E}[X^2] = \theta^2/3$, e por que ele erra $\ell'(\theta) = 2\theta/3$?

<!--en:fae67e1c-->
2. **Reparametrizando Uniforme$(0, \theta)$:** como reparametrizar $X \sim \mathrm{Uniform}(0, \theta)$ usando $U \sim \mathrm{Uniform}(0, 1)$ para que o estimador por trajetória forneça a derivada exata não viesada $\ell'(\theta) = 2\theta/3$ sem termo de fronteira?

<!--en:5999e77b-->
3. **Comparação de variância em alta dimensão:** se $g(\mathbf{x}) = \|\mathbf{x}\|_2^2$ para $\mathbf{X} \sim \mathcal{N}(\boldsymbol{\theta}, \mathbf{I}_d)$, como escalam com a dimensão $d$ as ordens de grandeza de $g(\mathbf{X})$ (que entra no REINFORCE) e de $\nabla_{\mathbf{x}} g(\mathbf{X}) = 2\mathbf{X}$ (que entra no estimador por trajetória)?

<!--en:b908ffa6-->
::: {.slide title="Teste de Conceitos: Diferenciando Esperanças (cont.)"}

<!--en:b6d9a92f-2-->
[Revisão e Prática]{.kicker}

<!--en:557b98b6-->
**Respostas:**

<!--en:9f92ab87-->
1. $\mathbb{E}[X^2(-1/\theta)] = -\frac{1}{\theta}\frac{\theta^2}{3} = -\frac{\theta}{3}$ — o que coincide com a troca ingênua no interior $\int_0^\theta x^2 \partial_\theta(1/\theta)\,dx$ e omite o termo da fronteira superior de Leibniz $f(\theta, \theta)b'(\theta) = \theta^2(1/\theta)(1) = +\theta$ ($-\frac{\theta}{3} + \theta = +\frac{2\theta}{3}$).

<!--en:06a74c08-->
2. Escreva $X = T_\theta(U) = \theta U$ no suporte fixo $U \in [0, 1]$: o estimador por trajetória é $\partial_\theta(\theta U)^2 = 2\theta U^2$, cuja esperança vale $2\theta\mathbb{E}[U^2] = 2\theta(\tfrac{1}{3}) = \frac{2\theta}{3}$.

<!--en:0bc27b7f-->
3. A perda escalar $g(\mathbf{X}) = \sum_{j=1}^d X_j^2 = O(d)$ multiplica todas as $d$ coordenadas do vetor escore, fazendo a variância do REINFORCE crescer como $O(d^2)$ (ou $O(d)$ com baseline), ao passo que a derivada por trajetória da coordenada $k$ é simplesmente $2X_k$, com variância $O(1)$ independente de $d$.

<!--en:f477f248-->
::: {.slide title="Resumo: Caixa de Ferramentas de Gradientes de Esperanças"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:b61503d9-->
| Regra / estimador | Identidade matemática | Condições e comportamento da variância |

<!--en:ed8ed366-->
| **Troca no interior** | $\frac{d}{d\theta}\int f(x,\theta)\,dx = \int \frac{\partial f}{\partial \theta}(x,\theta)\,dx$ | Limites fixos; $\partial_\theta f$ contínua + cota dominante integrável |

<!--en:03bb6f7f-->
| **Regra de fronteira de Leibniz** | $\frac{d}{d\theta}\int_{a(\theta)}^{b(\theta)} f\,dx = \int_a^b \partial_\theta f\,dx + f(b,\theta)b' - f(a,\theta)a'$ | Necessária sempre que os limites de integração / suporte se movem com $\theta$ |

<!--en:165e5227-->
| **Log-integral-exp** | $\frac{d}{d\theta}\log\int e^{\theta x}p(x)\,dx = \mathbb{E}_{\tilde{p}_\theta}[X]$ ($\tilde{p}_\theta \propto e^{\theta x}p$) | Análogo contínuo de $\nabla\operatorname{LSE}(\mathbf{z}) = \operatorname{softmax}(\mathbf{z})$ |

<!--en:e8962950-->
| **Função escore (REINFORCE)** | $\nabla_{\boldsymbol{\theta}}\mathbb{E}_{p_{\boldsymbol{\theta}}}[g(X)] = \mathbb{E}_{p_{\boldsymbol{\theta}}}\bigl[(g(X)-b)\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}(X)\bigr]$ | Funciona para $g$ descontínua e $X$ discreta; variância escala com $\|g-b\|^2$ |

<!--en:0fd2db34-->
| **Baseline ótimo $b^\star$** | $b^\star = \mathbb{E}[g(X)s_\theta(X)^2] / \mathbb{E}[s_\theta(X)^2]$ | Não viesado porque $\mathbb{E}[\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}(X)] = \mathbf{0}$ em suporte fixo |

<!--en:763f7804-->
| **Por trajetória (reparametrizado)** | $\nabla_{\boldsymbol{\theta}}\mathbb{E}_{p_{\boldsymbol{\theta}}}[g(X)] = \mathbb{E}_{\mathbf{z}\sim q}\bigl[\nabla_{\boldsymbol{\theta}}g(T_{\boldsymbol{\theta}}(\mathbf{z}))\bigr]$ | Exige $g$ suave e $X = T_{\boldsymbol{\theta}}(\mathbf{z})$ contínua; variância escala com $\|\nabla g\|^2$ |
