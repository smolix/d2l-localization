<!--en:ac979613-->
# Equações Diferenciais Ordinárias

<!--en:bd4e339e-->
Um passo de gradiente, um bloco residual e um passo de um amostrador de difusão têm algo em comum, como afirmou a introdução do capítulo: cada um é um movimento curto ao longo de uma seta que diz quão rápido um estado muda. A próxima seção pergunta quão bons são esses passos. Esta pergunta *de quê* eles são passos. Suponha que uma velocidade seja prescrita em cada ponto, como o vento em um mapa meteorológico, e que um balão seja solto nele. Seu caminho está determinado? Dois balões soltos no mesmo ponto poderiam se separar? Podemos saber onde o balão estava há uma hora? E onde ele vai parar?

<!--en:0ee53314-->
As leis de Newton de 1687 são regras desse tipo: dizem como o estado de um corpo muda, não onde ele estará. Que tal regra tenha exatamente uma solução não é automático. O teorema que a garante, demonstrado por Picard e Lindelöf na década de 1890, exige que a velocidade não mude abruptamente demais de um ponto ao seguinte, e encontraremos uma regra de aparência inofensiva que reprova nesse teste.

<!--en:ae83bcd0-->
Os modelos precisam desse teorema. Quando uma rede fornece a velocidade e a saída do modelo é o lugar para o qual o movimento leva sua entrada, a unicidade torna a saída uma função da entrada, e executar o movimento para trás inverte essa função, o que um fluxo generativo exige. Para uma regra linear podemos fazer mais e escrever a solução explicitamente. Os autovalores de sua matriz dizem se o movimento decai, cresce ou gira; a memória de um modelo de espaço de estados (:numref:`sec_ssm`) e a convergência de uma execução de treinamento são lidas a partir deles.

<!--en:e1e96b0c-->
Começamos com dois movimentos que podem ser resolvidos à mão, demonstramos o teorema e então resolvemos as equações lineares por completo. Tudo o que vem depois se apoia em dois resultados: uma regra de velocidade que muda suavemente tem uma única trajetória passando por cada ponto, e as partes reais dos autovalores de uma regra linear decidem se seu movimento decai. As duas últimas subseções, sobre um sistema com decaimento que cresce antes de decair e sobre o pêndulo, podem ser puladas em uma primeira leitura.

<!--en:599e8650-->
## Campos Vetoriais e Fluxos

<!--en:2f9a9cca-->
### Decaimento, Rotação e a Espiral

<!--en:8b01ff8c-->
O movimento mais simples é o *decaimento*. A regra “mova-se em direção a zero a uma velocidade proporcional à distância” é a equação $\dot x=-x$, em que o ponto indica a derivada no tempo. Sua solução a partir de $x(0)=x_0$ é

<!--en:a9000deb-->
como mostra a diferenciação: $\dot x=-e^{-t}x_0=-x$. Cada unidade de tempo multiplica a distância até a origem por $e^{-1}\approx0.37$.

<!--en:667375d6-->
Em seguida vem a *rotação*. No plano, seja a velocidade igual à posição girada de um ângulo reto,

<!--en:f7768700-->
isto é, $\dot x_1=-x_2$ e $\dot x_2=x_1$. A velocidade é perpendicular à posição, pois $\mathbf x^\top\mathbf K\mathbf x=-x_1x_2+x_2x_1=0$, de modo que o comprimento de $\mathbf x$ nunca muda:

<!--en:9ea145aa-->
Um ponto move-se sobre um círculo e, como sua velocidade escalar $\|\mathbf K\mathbf x\|$ é igual ao seu raio $\|\mathbf x\|$, ele gira um radiano por unidade de tempo: uma volta completa leva $2\pi$.

<!--en:966ce3da-->
Somar metade do decaimento à rotação fornece a equação que serve como exemplo recorrente desta seção e das duas seguintes,

<!--en:2ec604b3-->
A parte de rotação não altera o comprimento e a parte de decaimento o encolhe: $\tfrac{d}{dt}\|\mathbf x\|^2=2\mathbf x^\top\mathbf A\mathbf x
=-\|\mathbf x\|^2$. Esta é novamente a equação de decaimento, agora para o quadrado do comprimento, de modo que $\|\mathbf x(t)\|^2=e^{-t}\|\mathbf x_0\|^2$ e $\|\mathbf x(t)\|=e^{-t/2}\|\mathbf x_0\|$. Um ponto perde comprimento à taxa $\tfrac12$ enquanto gira com velocidade unitária: ele espirala em direção à origem (:numref:`fig_mdl-dyn-ode-field`). Os autovalores de $\mathbf A$ são $-0.5\pm\mathrm i$. Sua parte real, $-\tfrac12$, fornece o decaimento, e sua parte imaginária, $\pm1$, a velocidade angular. Isso não é coincidência: a :numref:`sec_mdl-linear-odes-stability` mostra que toda equação linear desse tipo é uma soma de decaimentos, crescimentos e rotações, um para cada autovalor.

<!--en:f91522e7-->
![Uma EDO como um campo de velocidades. As setas suaves da grade são o campo $\mathbf{f}(\mathbf{x})=\mathbf{A}\mathbf{x}$ com $\mathbf{A}=\left(\begin{smallmatrix}-0.5&-1\\1&-0.5\end{smallmatrix}\right)$ e autovalores $-0.5\pm\mathrm{i}$. As duas curvas coloridas são trajetórias: cada uma segue a seta local em cada instante e espirala em direção à origem, o único ponto em que o campo se anula (um ponto fixo).](../img/mdl-dyn-ode-field.svg)

<!--en:8473b749-->
### O Problema de Valor Inicial

<!--en:d8a01198-->
A maioria das regras de movimento não é linear, portanto precisamos de uma forma que abranja todas elas. O problema geral fornece uma regra de velocidade e um ponto de partida:

<!--en:2370ac69-->
Aqui $\mathbf x(t)\in\mathbb R^d$ é o estado. A função $\mathbf f:\mathbb R^d\times\mathbb R\to\mathbb R^d$ é um **campo vetorial**: ela associa uma seta a cada ponto em cada instante. Uma **trajetória** é um caminho diferenciável cuja tangente em cada instante coincide com a seta em sua posição atual.

<!--en:bc7cc0b4-->
O vetor $\mathbf x_0$ é o **valor inicial**, e a :eqref:`eq_mdl-ode-ivp` é chamada de **problema de valor inicial**. Quando $\mathbf f$ não depende de $t$, o sistema é **autônomo**: as setas permanecem fixas e apenas o estado se move. O decaimento, a rotação e a espiral são os campos autônomos $\mathbf f(\mathbf x)=-\mathbf x$, $\mathbf K\mathbf x$ e $\mathbf A\mathbf x$. Um mapa meteorológico não é autônomo, pois o vento muda enquanto o balão voa.

<!--en:b719a2ba-->
Integrar ambos os lados de $0$ a $t$ (:numref:`sec_mdl-integral_calculus`) fornece a **forma integral** equivalente

<!--en:63fe6b33-->
A solução é o ponto de partida mais a velocidade acumulada. O caminho desconhecido aparece em ambos os lados, de modo que isso ainda é uma equação e não uma fórmula, mas a demonstração de existência abaixo trabalha com ela.

<!--en:35f1e2e1-->
### Existência e Unicidade

<!--en:a76ea117-->
Um problema de valor inicial tem solução, e apenas uma? Nem sempre. Considere $\dot x=\sqrt{|x|}$ a partir de $x_0=0$. O caminho constante $x\equiv0$ o resolve. O mesmo vale, para cada tempo de espera $c\ge0$, para

<!--en:278b3773-->
já que $\dot x_c=(t-c)/2=\sqrt{x_c}$ para $t>c$. Uma partícula em repouso pode partir a qualquer momento. As soluções se abrem em leque a partir do eixo, uma para cada instante de partida (painel (a) da :numref:`fig_mdl-dyn-uniqueness-fan`), e chamaremos essa figura de *leque*. Um modelo definido por esse campo não atribuiria uma única saída à sua entrada. A causa é a inclinação de $\sqrt{|x|}$, que é ilimitada em $0$: um pequeno deslocamento $x$ produz a velocidade muito maior $\sqrt{|x|}$.

<!--en:f5768a72-->
![Dois campos que o teorema abaixo não abrange. (a) Soluções de $\dot{x} = \sqrt{|x|}$ passando por $x(0) = 0$: a solução constante $x \equiv 0$ e uma solução parabólica $x_c(t) = (t-c)^2/4$ para cada instante de partida $c$. A inclinação de $\sqrt{|x|}$ é ilimitada na origem, de modo que nenhuma constante limita quão rápido a velocidade muda ali (a condição de Lipschitz do teorema falha), e a solução não é única. (b) Soluções de $\dot x = x^2$ a partir de $x_0 = 2$, $1$ e $1/2$ (pontos). Aqui a inclinação do campo é limitada perto de cada ponto, mas não por uma única constante para todo $x$, e cada solução, $x_0/(1 - x_0 t)$, existe apenas até o instante $t = 1/x_0$ (tracejado), onde atinge o infinito.](../img/mdl-dyn-uniqueness-fan.svg)

<!--en:9d595415-->
Para um campo bem-comportado, uma solução pode ser construída iterando a forma integral da :eqref:`eq_mdl-ode-integral-form`: chute um caminho, leia as velocidades que o campo prescreve ao longo dele, acumule-as desde o início para obter um novo caminho e repita. Essa é a **iteração de Picard**. Para $\dot x=x$ com $x_0=1$, comece pelo caminho constante $\varphi_0\equiv1$ e defina $\varphi_{k+1}(t)=1+\int_0^t\varphi_k(s)\,ds$:

<!--en:7e12dc24-->
As iteradas convergem para a solução $e^t$. Aqui cada iteração acrescenta um termo de Taylor de $e^t$; para outros campos as iteradas têm aparência diferente, mas ainda convergem, desde que o campo não mude abruptamente demais de ponto a ponto. O teorema torna precisa a expressão “abruptamente demais”.

<!--en:cb1256c8-->
**Teorema (Picard–Lindelöf).** *Seja $\mathbf{f}(\mathbf{x}, t)$ contínua em $t$ e globalmente lipschitziana em $\mathbf{x}$: existe um $L$ com*

<!--en:62a8e952-->
*Então o problema de valor inicial da :eqref:`eq_mdl-ode-ivp` tem exatamente uma solução em $[0, T]$, para todo $\mathbf{x}_0$ e todo $T>0$* :cite:`Coddington.Levinson.1955`.

<!--en:46993648-->
Este é o teorema que permite definir um modelo por meio de um campo. A constante $L$ limita quão rápido as setas podem mudar de ponto a ponto. O decaimento tem $L=1$, e um campo linear $\mathbf A\mathbf x$ tem $L=\|\mathbf A\|$, em que a norma de uma matriz é, aqui e no restante da seção, sua norma espectral: o maior fator pelo qual a matriz estica um vetor (:numref:`subsec_mdl-normal-matrices`). O leque é o que acontece quando nenhum tal $L$ existe perto de $0$. A demonstração mostra que as iteradas de Picard convergem, e que convergem para a única solução.

<!--en:28dd6e72-->
**Demonstração.** Um caminho contínuo $\boldsymbol\varphi$ em $[0,\delta]$ resolve o problema se e somente se for um ponto fixo do **operador de Picard**

<!--en:f0293896-->
Em palavras, $P$ é uma rodada da iteração de Picard: ele lê as velocidades ao longo de um caminho chutado e as acumula desde o início. (Uma solução satisfaz a forma integral; reciprocamente, um ponto fixo contínuo é diferenciável pelo teorema fundamental do cálculo, com a derivada correta e o ponto inicial correto.)

<!--en:4055bcbd-->
O passo que não é rotineiro passa a cota de Lipschitz por dentro da integral. Para dois caminhos em $[0,\delta]$, escreva $d(\boldsymbol\varphi,\boldsymbol\psi)=\max_{t\le\delta}\|\boldsymbol\varphi(t)-\boldsymbol\psi(t)\|$. Então, para $t\le\delta$,

<!--en:d089a3c2-->
Com $\delta=1/(2L)$, cada aplicação de $P$ reduz à metade a distância entre dois caminhos candidatos.

<!--en:9df1fa46-->
Comece pelo caminho constante $\boldsymbol\varphi_0\equiv\mathbf x_0$ e defina $\boldsymbol\varphi_{k+1}=P\boldsymbol\varphi_k$. Iteradas consecutivas diferem então por no máximo $2^{-k}d(\boldsymbol\varphi_1,\boldsymbol\varphi_0)$, e essas diferenças somam-se como uma série geométrica. Assim, as iteradas convergem na distância $d$, isto é, uniformemente em $[0,\delta]$, para um caminho $\boldsymbol\varphi$. Aceitamos aqui um fato de análise: um limite uniforme de caminhos contínuos é contínuo. Como $d(P\boldsymbol\varphi_k,P\boldsymbol\varphi)\le\tfrac12d(\boldsymbol\varphi_k,\boldsymbol\varphi)\to0$, os caminhos $P\boldsymbol\varphi_k=\boldsymbol\varphi_{k+1}$ convergem tanto para $P\boldsymbol\varphi$ quanto para $\boldsymbol\varphi$. Logo, $\boldsymbol\varphi=P\boldsymbol\varphi$: o limite é uma solução. Duas soluções $\boldsymbol\varphi,\boldsymbol\psi$ satisfariam $d(\boldsymbol\varphi,\boldsymbol\psi)=d(P\boldsymbol\varphi,P\boldsymbol\psi)\le\tfrac12d(\boldsymbol\varphi,\boldsymbol\psi)$, portanto coincidem.

<!--en:fc07dcde-->
Por fim, reinicie em $t=\delta$ a partir de $\boldsymbol\varphi(\delta)$. O comprimento do passo $1/(2L)$ não depende de onde a solução está, porque $L$ é o mesmo em toda parte, de modo que $\lceil 2LT\rceil$ trechos desse comprimento cobrem $[0,T]$, com uma única solução em cada um. $\blacksquare$

<!--en:75ec1886-->
O teorema pede uma cota de Lipschitz e pede que essa cota valha globalmente, e cada exigência exclui uma falha diferente. O leque mostra o que acontece sem uma cota de Lipschitz. Sem a cota global, a solução pode explodir. O campo $\dot x=x^2$ é suave, e podemos resolvê-lo. Como $\tfrac{d}{dt}(-1/x)=\dot x/x^2=1$, a quantidade $-1/x$ cresce a uma taxa unitária: $-1/x(t)=t-1/x_0$ e, portanto,

<!--en:d2b4e5c3-->
que, a partir de um ponto inicial $x_0>0$, atinge o infinito no tempo finito $t=1/x_0$ (painel (b) da :numref:`fig_mdl-dyn-uniqueness-fan`). O último passo da demonstração explica por que o teorema não o abrange. No intervalo $|x|\le\rho$, o campo é Lipschitz com $L=2\rho$, pois $|x^2-y^2|=|x+y|\,|x-y|$. O comprimento de reinício $1/(2L)=1/(4\rho)$, portanto, encolhe à medida que a solução cresce, e os reinícios podem somar um tempo finito. Um campo que é Lipschitz apenas em conjuntos limitados garante uma solução apenas por algum tempo.

<!--en:0c163fe6-->
### O Mapa de Fluxo

<!--en:7936817d-->
Um modelo generativo move toda uma nuvem de pontos iniciais de uma só vez, portanto fixamos agora o campo e variamos o início. Tomemos primeiro o caso simples, um campo que não muda no tempo; o vento retorna ao final da subseção. Para um campo autônomo e globalmente lipschitziano, escreva

<!--en:ab63f527-->
para o estado no instante $t$ da única trajetória iniciada em $\mathbf x_0$. Esse **mapa de fluxo** $\Phi_t:\mathbb R^d\to\mathbb R^d$ avança todo o espaço por um tempo $t$ ao longo das setas.

<!--en:1d1c4ba7-->
Para o decaimento, o mapa de fluxo é $\Phi_t(x)=e^{-t}x$. Fluir por $s$ e depois por $t$ resulta em $\Phi_t(\Phi_s(x))=e^{-t}e^{-s}x=e^{-(t+s)}x=\Phi_{t+s}(x)$, e $\Phi_{-t}(x)=e^{t}x$ desfaz $\Phi_t$. A mesma lei vale para todo campo autônomo:

<!--en:c7637be7-->
O motivo é que as setas não mudam com o tempo: o caminho $\tau\mapsto\mathbf x(s+\tau)$ começa em $\Phi_s(\mathbf x_0)$ e segue as mesmas setas, logo, por unicidade, é a trajetória a partir daquele ponto. O exemplo do decaimento sugere que a lei também vale para tempos negativos. De fato vale, porque executar um campo para trás é o mesmo teorema aplicado a um segundo campo.

<!--en:f53277a2-->
**Corolário (o mapa de fluxo é uma bijeção).** *Seja $\mathbf f(\mathbf x)$ autônomo e globalmente lipschitziano. Então $\Phi_t$ existe para todo $t\in\mathbb R$, e cada $\Phi_t$ é uma bijeção de $\mathbb R^d$ com inversa $\Phi_{-t}$. Se, em vez disso, $\mathbf f(\mathbf x,t)$ depender do tempo e satisfizer as hipóteses do teorema, então para todo $T>0$ o mapa que leva o estado no instante $0$ ao estado no instante $T$ é uma bijeção de $\mathbb R^d$.*

<!--en:e3cd9d92-->
**Demonstração.** O campo $\mathbf g(\mathbf y)=-\mathbf f(\mathbf y)$ é lipschitziano com o mesmo $L$. Um caminho $\mathbf x(t)$ resolve $\dot{\mathbf x}=\mathbf f$ em $[-T,0]$ se e somente se $\mathbf y(s)=\mathbf x(-s)$ resolve $\dot{\mathbf y}=\mathbf g$ em $[0,T]$, visto que $\dot{\mathbf y}(s)=-\dot{\mathbf x}(-s)=-\mathbf f(\mathbf y(s))$. O teorema aplicado a $\mathbf g$ fornece uma única solução para trás no tempo para cada ponto inicial, de modo que $\Phi_t$ está definido para todo $t$ real. A lei de composição da :eqref:`eq_mdl-ode-flow-group`, cujo argumento não usou o sinal de $s$ nem de $t$, fornece então $\Phi_{-t}\circ\Phi_t=\Phi_t\circ\Phi_{-t}=\Phi_0=\mathrm{id}$.

<!--en:94db6126-->
A reversão não precisava que as setas ficassem paradas. Para um campo que depende do tempo, passe o filme de trás para a frente a partir do instante $T$: um caminho $\mathbf x(t)$ resolve $\dot{\mathbf x}=\mathbf f(\mathbf x,t)$ em $[0,T]$ se e somente se $\mathbf y(s)=\mathbf x(T-s)$ resolve $\dot{\mathbf y}=\mathbf g(\mathbf y,s)$ com $\mathbf g(\mathbf y,s)=-\mathbf f(\mathbf y,T-s)$. Esse $\mathbf g$ é novamente contínuo no tempo e lipschitziano com o mesmo $L$, de modo que, pelo teorema, exatamente um caminho revertido parte de cada ponto $\mathbf z$. Lido para a frente, ele é a única trajetória que termina em $\mathbf z$ no instante $T$: todo estado final provém de exatamente um início. $\blacksquare$

<!--en:c26b9f7b-->
Um campo que muda no tempo perde a lei da :eqref:`eq_mdl-ode-flow-group` apenas nesta forma. Uma hora de vento a partir do meio-dia e uma hora a partir da meia-noite são mapas diferentes, de modo que o mapa depende tanto do instante inicial quanto da duração. Escreva $\Phi_{s\to t}(\mathbf x)$ para o estado no instante $t$ da trajetória que está em $\mathbf x$ no instante $s$. Viajar de $s$ até $r$ e depois de $r$ até $t$ equivale a viajar de $s$ até $t$, pelo mesmo argumento de unicidade de antes:

<!--en:1e330f49-->
Os três instantes podem vir em qualquer ordem, portanto $\Phi_{t\to s}$ inverte $\Phi_{s\to t}$. Para um campo autônomo, $\Phi_{s\to t}=\Phi_{t-s}$, e a :eqref:`eq_mdl-ode-two-time-flow` é a lei anterior. Mantemos o símbolo $\Phi_t$ para um campo que depende do tempo como abreviação de $\Phi_{0\to t}$. A lei de dois tempos não é uma mera formalidade: os amostradores de poucos passos da :numref:`sec_diffusion-few-step` treinam uma rede para imitar o próprio $\Phi_{s\to t}$, e alguns deles tomam essa lei como sinal de treinamento: dois saltos curtos da rede devem compor seu salto longo.

<!--en:d7a7c3a9-->
Uma consequência é que duas trajetórias diferentes nunca estão no mesmo ponto ao mesmo tempo: executando para trás a partir de tal encontro, o teorema permite apenas um caminho. Para um vento lipschitziano, isso responde às três primeiras perguntas da abertura. O caminho do balão está determinado, dois balões soltos juntos permanecem juntos, e executar o mapa meteorológico para trás mostra onde eles estavam há uma hora.

<!--en:bcd2fcda-->
Um mapa invertível de ruído para dados cuja inversa possa ser calculada é o que um fluxo generativo exige, e os campos de muitas redes neurais se qualificam. Um campo construído a partir de aplicações lineares e ativações lipschitzianas, tal como $\mathbf f(\mathbf x)=\mathbf W_2\tanh(\mathbf W_1\mathbf x+\mathbf b_1)+\mathbf b_2$, é globalmente lipschitziano, com $L$ limitado pelo produto das normas dos pesos e das constantes das ativações ($\|\mathbf W_2\|\,\|\mathbf W_1\|$ aqui). O modelo da :numref:`sec_mdl-neural-odes-cnf`, cujo campo também pode depender do tempo, é portanto bem-posto e, pelo corolário, seu mapa da entrada para a saída é uma bijeção.

<!--en:446f45d2-->
## EDOs Lineares e Estabilidade

<!--en:2595a71a-->
A última pergunta da abertura, onde o movimento vai parar, tem uma resposta completa para uma família. Campos lineares podem ser resolvidos em forma fechada, e eles descrevem a maioria dos outros campos perto de um ponto em que o campo se anula.

<!--en:7281cc67-->
### A Exponencial Matricial

<!--en:345cfc3f-->
A equação escalar $\dot x=ax$ é resolvida por $x(t)=e^{at}x_0$. Para um sistema linear

<!--en:ae3221f4-->
procuramos a mesma forma com uma matriz no expoente. Para qualquer matriz quadrada $\mathbf C$, defina a **exponencial matricial** pela série de potências que define $e^z$:

<!--en:1b352714-->
A série converge para toda matriz. Esticar por uma matriz e depois por outra estica por no máximo o produto dos dois fatores, $\|\mathbf C\mathbf D\|\le\|\mathbf C\|\,\|\mathbf D\|$, de modo que $\|\mathbf C^k\| \le \|\mathbf C\|^k$ e, termo a termo, a série é dominada pela série escalar de $e^{\|\mathbf C\|}$, que converge.

<!--en:43a6e932-->
**Proposição (a exponencial matricial resolve EDOs lineares).** *$\mathbf{x}(t) = e^{\mathbf At}\mathbf{x}_0$ é a única solução de $\dot{\mathbf{x}} = \mathbf A\mathbf{x}$, $\mathbf{x}(0) = \mathbf{x}_0$.*

<!--en:ee7a9e8c-->
**Demonstração.** Diferencie a série da :eqref:`eq_mdl-ode-matrix-exp-series` com $\mathbf C = \mathbf At$ termo a termo (o que é legítimo: em qualquer intervalo limitado de $t$, a série diferenciada continua convergindo uniformemente, pela mesma dominação):

<!--en:9e9b1908-->
Assim, $\mathbf{x}(t) = e^{\mathbf At}\mathbf{x}_0$ satisfaz a EDO e, em $t = 0$, a série se reduz a $\mathbf I$, de modo que $\mathbf{x}(0) = \mathbf{x}_0$. A unicidade vem de Picard–Lindelöf: o campo $\mathbf{x} \mapsto \mathbf A\mathbf{x}$ é lipschitziano com $L = \|\mathbf A\|$. $\blacksquare$

<!--en:bc952285-->
Uma série infinita de potências de matriz ainda não é uma fórmula que possamos ler diretamente. A autodecomposição a transforma em $d$ exponenciais escalares. Lembre-se da :numref:`sec_mdl-eigendecompositions` de que, se $\mathbf A$ tem $d$ autovetores independentes $\mathbf v_j$, $\mathbf A\mathbf v_j=\lambda_j\mathbf v_j$, então com $\mathbf V=(\mathbf v_1,\ldots,\mathbf v_d)$ e $\boldsymbol\Lambda=\mathrm{diag}(\lambda_1,\ldots,\lambda_d)$ temos $\mathbf A=\mathbf V\boldsymbol\Lambda\mathbf V^{-1}$.

<!--en:e4f797a5-->
As potências sofrem então cancelamento telescópico, $(\mathbf At)^k = \mathbf V (\boldsymbol\Lambda t)^k \mathbf V^{-1}$, porque cada par adjacente $\mathbf V^{-1} \mathbf V$ se cancela, e somar a série da :eqref:`eq_mdl-ode-matrix-exp-series` fornece

<!--en:77e474f4-->
A seção sobre autovalores citou essa fórmula e deixou seu desenvolvimento para nós. Ela diz que o sistema se desacopla. Expanda o estado inicial na autobase, $\mathbf{x}_0 = \sum_j c_j \mathbf{v}_j$; então

<!--en:bd858bd3-->
Ao longo de cada autodireção, o sistema reduz-se à equação escalar $\dot{x} = \lambda_j x$, evoluindo independentemente das demais. Cada termo $c_je^{\lambda_jt}\mathbf v_j$ é chamado de **modo** do sistema.

<!--en:dbce9cfe-->
Para a espiral, podemos fazer melhor do que a fórmula geral. Sua matriz é uma soma, $\mathbf A=-\tfrac12\mathbf I+\mathbf K$, e gostaríamos de separar a exponencial assim como $e^{p+q}=e^pe^q$ se separa para números. Para matrizes, a regra $e^{\mathbf P+\mathbf Q}=e^{\mathbf P}e^{\mathbf Q}$ vale quando $\mathbf P\mathbf Q=\mathbf Q\mathbf P$, pois nesse caso $(\mathbf P+\mathbf Q)^k$ se expande pelo teorema binomial tal como ocorre para números. A identidade comuta com toda matriz, logo $e^{\mathbf At}=e^{-t/2}e^{\mathbf Kt}$. Como $\mathbf K^2=-\mathbf I$, as potências de $\mathbf K$ ciclam por $\mathbf I,\mathbf K,-\mathbf I,-\mathbf K$, e a série de $e^{\mathbf Kt}$ divide-se em termos pares e ímpares, as séries de $\cos t$ e $\sin t$:

<!--en:df743f23-->
O fluxo encolhe por $e^{-t/2}$ e gira por $t$ radianos, como já havíamos obtido a partir do próprio campo. Partindo de $\mathbf x_0=(2,0)$, em $t=2$ o estado é $e^{-1}(2\cos2,\,2\sin2)=(-0.306,\,0.669)$, com comprimento $2e^{-1}=0.736$. Para essa matriz $\mathbf A$, os autovetores e os autovalores $-0.5\pm\mathrm i$ são complexos, mas o produto $\mathbf Ve^{\boldsymbol\Lambda t}\mathbf V^{-1}$ é real.

<!--en:bea92a39-->
Uma palavra de cautela: quando as duas matrizes não comutam, a separação falha. Para $\mathbf P=\left(\begin{smallmatrix}0&1\\0&0\end{smallmatrix}\right)$ e $\mathbf Q=\mathbf P^\top$, cujos quadrados são nulos, temos $e^{\mathbf P}e^{\mathbf Q}=(\mathbf I+\mathbf P)(\mathbf I+\mathbf Q)
=\left(\begin{smallmatrix}2&1\\1&1\end{smallmatrix}\right)$, ao passo que $e^{\mathbf P+\mathbf Q}$ tem $\cosh1\approx1.54$ em ambos os elementos da diagonal.

<!--en:0efa22f7-->
Há um terceiro caminho até $e^{\mathbf At}$, que não precisa nem de série nem de autovetores: o limite de juros compostos $(\mathbf I+t\mathbf A/n)^n$ quando $n\to\infty$. Cada fator move o estado ao longo do campo pelo tempo curto $t/n$. Com que rapidez o limite é atingido? Na autobase, o produto é $\mathbf V\,\mathrm{diag}\bigl((1+\lambda_jt/n)^n\bigr)\mathbf V^{-1}$, de modo que basta examinar um autovalor. Como $\log(1+z)=z-z^2/2+\cdots$,

<!--en:cfd8262b-->
cada $(1+\lambda_jt/n)^n$ tende a $e^{\lambda_jt}$ e difere dele por uma fração $|\lambda_jt|^2/(2n)$ do seu tamanho. Para a espiral em $t=2$, essa fração é $2.5/n$ para ambos os autovalores, e $|e^{\lambda t}|=e^{-1}$, o que prevê um erro de cerca de $0.9/n$. A célula calcula $e^{\mathbf At}$ pela autodecomposição e compara a capitalização composta com ela em três valores de $n$.

<!--en:8fe34dd5-->
O estado $(-0.3062,\,0.6690)$ e seu comprimento $0.735759$ concordam com os valores calculados à mão. A capitalização composta converge à taxa prevista e não mais rápido: o maior elemento de seu erro, multiplicado por $n$, permanece em $0.90$ de $n=2^{10}$ até $n=2^{24}$. Trata-se de juros compostos com uma taxa de juros matricial. Define bem a exponencial e a calcula mal. Após quase dezessete milhões de períodos de capitalização, o erro ainda é $5\times10^{-8}$.

<!--en:306500e0-->
### Estabilidade a Partir dos Autovalores

<!--en:0aca417e-->
A forma desacoplada nos diz em um relance se um sistema linear se estabiliza. Escreva cada autovalor como $\lambda_j = a_j + \mathrm i\, b_j$. Seu modo tem magnitude $|e^{\lambda_j t}| = e^{a_j t}$, pois $e^{\mathrm i b_jt}=\cos b_jt+\mathrm i\sin b_jt$ tem módulo igual a um. A parte real define crescimento ou decaimento; a parte imaginária define rotação. Para uma matriz $\mathbf A$ diagonalizável, isso fornece a seguinte classificação.

<!--en:d3a7b15d-->
* Se $\operatorname{Re}\lambda_j < 0$ para todo $j$, todos os modos decaem e $\mathbf{x}(t) \to \mathbf{0}$ a partir de qualquer ponto inicial: a origem é **assintoticamente estável**. O modo mais lento define a taxa de decaimento $-\max_j \operatorname{Re}\lambda_j$.

<!--en:99178dfa-->
* Se $\operatorname{Re}\lambda_j > 0$ para algum $j$, esse modo cresce exponencialmente e todo estado inicial com componente ao longo de $\mathbf v_j$ escapa: a origem é **instável**.

<!--en:97cb202f-->
* No caso intermediário, um modo com $\operatorname{Re}\lambda_j=0$ nem cresce nem decai. Permanece parado ou circula indefinidamente, como fez a rotação.

<!--en:a85812f1-->
Um par complexo $a\pm\mathrm ib$ é a espiral com taxas gerais: uma rotação com velocidade angular $b$ que decai ou cresce conforme o sinal de $a$. Para ver isso, escreva o autovetor de $\lambda=a+\mathrm ib$ como $\mathbf v=\mathbf p+\mathrm i\mathbf q$ com $\mathbf p,\mathbf q$ reais (independentes, já que $b\ne0$). As partes real e imaginária de $\mathbf A\mathbf v=(a+\mathrm ib)\mathbf v$ são

<!--en:577c02aa-->
Assim, $\mathbf A$ leva o plano gerado por $\mathbf p$ e $\mathbf q$ em si mesmo e, na base $(\mathbf q,\mathbf p)$, é a matriz $a\mathbf I+b\mathbf K$. O cálculo feito para a espiral fornece então

<!--en:bf71c9cc-->
um escalonamento por $e^{at}$ composto com rotação pelo ângulo $bt$. O mesmo bloco, iterado em tempo discreto em vez de fluído em tempo contínuo, aparece na :numref:`subsec_mdl-complex-rotation`.

<!--en:89cabb74-->
Em duas dimensões restam seis retratos, e a :numref:`fig_mdl-dyn-phase-portraits` desenha um campo de cada tipo. Com autovalores reais, a origem é um **nó estável** (ambos negativos), um **nó instável** (ambos positivos) ou uma **sela** (um de cada sinal). Com um par complexo, ela é uma **espiral estável**, uma **espiral instável** ou, quando a parte real é zero, um **centro**. (Um autovalor nulo foi deixado de fora: ele produz uma reta inteira de pontos em repouso.) A espiral estável é o nosso exemplo recorrente.

<!--en:e6d676d3-->
![Seis sistemas lineares planares. Linha superior, autovalores reais: um nó estável (ambos negativos), um nó instável (ambos positivos) e uma sela (sinais opostos), com as autodireções tracejadas; as trajetórias entram ou saem ao longo delas. Linha inferior, um par complexo $a\pm\mathrm{i}b$: uma espiral estável ($a<0$), uma espiral instável ($a>0$) e um centro ($a=0$, órbitas fechadas).](../img/mdl-dyn-phase-portraits.svg)

<!--en:7f1b4832-->
No treinamento encontramos a linha superior com mais frequência. A descida de gradiente em tempo contínuo sobre uma perda quadrática $\tfrac12\mathbf x^\top\mathbf H\mathbf x$ é o campo linear $\dot{\mathbf x}=-\mathbf H\mathbf x$, e uma matriz simétrica $\mathbf H$ tem autovalores reais, de modo que tal perda produz apenas nós e selas. A rotação exige um campo que não seja um gradiente, como os dois jogadores da menor GAN, que circulam em torno de seu equilíbrio em um centro (:numref:`sec_gan_convergence`).

<!--en:cf9a38ab-->
Quando $\mathbf A$ tem autovetores de menos para ser diagonalizada, os modos ganham fatores polinomiais $t^ke^{\lambda t}$. Eles mudam o veredito apenas para autovalores sobre o eixo imaginário, e o Exercício :exref:`ex_mdl-odes-solvers-repeated-eigenvalue` desenvolve o menor caso.

<!--en:abbd8d90-->
### Sistemas Lineares com Entrada

<!--en:5d616bcb-->
Até agora nada empurrou o sistema de fora. O estado de um modelo de espaço de estados que lê uma sequência (:numref:`sec_ssm`) obedece a uma equação linear com uma entrada $\mathbf u(t)$, que entra no estado por meio de uma matriz $\mathbf B$:

<!--en:f5cf7235-->
A exponencial matricial resolve também essa equação, e uma única observação encontra a solução. Sem a entrada, a quantidade $e^{-\mathbf At}\mathbf x(t)$ permanece parada em $\mathbf x_0$: é o estado transportado de volta ao instante $0$ ao longo do movimento livre. Com a entrada, ela só pode se mover tão rápido quanto a entrada a empurra. De fato, como $\tfrac{d}{dt}e^{-\mathbf At}=-e^{-\mathbf At}\mathbf A$, a regra do produto fornece $\tfrac{d}{dt}\bigl(e^{-\mathbf At}\mathbf x\bigr)
=e^{-\mathbf At}(\dot{\mathbf x}-\mathbf A\mathbf x)
=e^{-\mathbf At}\mathbf B\mathbf u$, e o lado direito já não contém $\mathbf x$. Integrando de $0$ a $t$ e multiplicando por $e^{\mathbf At}$, obtemos

<!--en:31f4da8a-->
Esta é a fórmula de **variação das constantes**, assim chamada porque permitimos que a constante $\mathbf x_0$ da solução livre $e^{\mathbf At}\mathbf x_0$ varie no tempo. O estado é o ponto inicial decaído mais todas as entradas passadas, cada uma decaída pelo tempo decorrido desde que chegou.

<!--en:cfb77810-->
Um modelo de sequência recebe sua entrada à razão de uma amostra por passo, e não a cada instante. Assim, divida o tempo em passos de comprimento $h$, com instantes de grade $t_n=nh$ e estados de grade $\mathbf x_n=\mathbf x(t_n)$, e suponha que a entrada seja constante durante cada passo, $\mathbf u(s)=\mathbf u_n$ para $s\in[t_n,t_n+h)$. Isso é chamado de *retenção de ordem zero*. Aplique a :eqref:`eq_mdl-ode-variation-of-constants` a um passo que parte de $\mathbf x_n$ no instante $t_n$. A constante $\mathbf u_n$ sai da integral e, com $\tau=t_{n+1}-s$, o que resta é $\int_0^he^{\mathbf A\tau}d\tau$, a mesma matriz em todos os passos. Os estados de grade obedecem portanto a uma recorrência linear, sem nenhuma aproximação:

<!--en:c336ec23-->
em que a última forma exige que $\mathbf A$ seja invertível. Em uma dimensão, esses coeficientes são $\bar a=e^{h\lambda}$ e $\bar b=(e^{h\lambda}-1)\,b/\lambda$, sobre os quais são construídos os modelos de espaço de estados da :numref:`subsec_zoh` (lá o passo é $\Delta$ e o estado é $h$).

<!--en:52c33c5b-->
O ponto a lembrar é que $|e^{h\lambda}|=e^{h\operatorname{Re}\lambda}<1$ para todo passo $h>0$ sempre que $\operatorname{Re}\lambda<0$: a recorrência exata é estável sempre que a equação o é. Compare isso com o fator $1+h\lambda$ de um período de capitalização, que segue o campo por um tempo $h$ sem voltar a consultá-lo. Em $\dot x=-50x$ com $h=0.05$, o fator exato é $e^{-2.5}=0.08$, enquanto $1+h\lambda=-1.5$ inverte o sinal do estado e o amplia. Avançar ao longo do campo dessa maneira é o método de Euler, e a :numref:`sec_mdl-euler-runge-kutta` mostra o que o fator $-1.5$ faz com uma execução de treinamento.

<!--en:099e5971-->
A recorrência só é exata enquanto a entrada permanece constante ao longo de cada passo, e um modelo de sequência lê amostras de um sinal que se move entre elas. Quanto custa a retenção nesse caso? A célula executa a recorrência escalar em $\dot x=\lambda x+\sin t$ de $x(0)=1$ até $T=2$, mantendo a entrada fixa em seu valor no início de cada passo, e compara o resultado com a solução em forma fechada. Ela faz isso para uma taxa lenta $\lambda=-1$ e uma rápida $\lambda=-50$, imprimindo $1+h\lambda$ ao lado do fator exato $e^{h\lambda}$.

<!--en:7c3dea74-->
A recorrência em si não aproxima nada, de modo que o único erro é o da retenção, que finge que o seno fica parado durante cada passo. Ele diminui aproximadamente em proporção ao passo: para $\lambda=-1$, vale $0.068$, $0.0097$ e $0.0018$ em $h=0.5$, $0.1$ e $0.02$. A linha que merece estudo é $\lambda=-50$ com $h=0.5$, um passo vinte e cinco vezes maior do que o tempo $1/|\lambda|$ em que o estado esquece. Ali o fator exato é $1.4\times10^{-11}$ e o erro é $0.0016$, onde o fator $1+h\lambda=-24$ teria feito o estado explodir. Os modelos da :numref:`subsec_zoh` apoiam-se nesse fato. Enquanto as taxas permanecerem negativas, nenhum tamanho de passo que o treinamento venha a escolher faz a recorrência crescer.

<!--en:dd19c715-->
### Crescimento Transitório

<!--en:30c707b9-->
Ainda falta uma ressalva ao veredito pelos autovalores. Quando todos os modos decaem, o estado vai a zero, mas seu comprimento $\|\mathbf x(t)\|$ não precisa diminuir pelo caminho. Uma matriz triangular mostra isso:

<!--en:9bc15eb9-->
com autovalores $-1$ e $-2$, ambos negativos. A segunda linha envolve apenas $x_2$, logo $x_2(t)=e^{-2t}$. A primeira linha é então $\dot x_1=-x_1+10e^{-2t}$, uma equação de decaimento com entrada, e a :eqref:`eq_mdl-ode-variation-of-constants` fornece

<!--en:e086a4b3-->
A primeira coordenada começa em $0$ e sobe até que sua derivada $10(2e^{-2t}-e^{-t})$ se anule, em $e^{-t}=\tfrac12$. Nesse ponto, em $t=\log2\approx0.69$, ela vale $10(\tfrac12-\tfrac14)=2.5$, e $x_2=\tfrac14$, de modo que um estado que começou com comprimento $1$ passa a ter comprimento $\sqrt{2.5^2+0.25^2}\approx2.51$. Daí em diante $x_1$ decai, no longo prazo como $10e^{-t}$, à taxa do modo mais lento (:numref:`fig_mdl-dyn-nonnormal-transient`).

<!--en:d21267ac-->
![O comprimento $\|\mathbf x(t)\|$ do estado do sistema triangular, iniciado em $\mathbf x_0=(0,1)$, em escala logarítmica. Ele sobe até $2.51$ em $t=\log 2$ antes de decair como $10e^{-t}$. Tracejado: $\|e^{\boldsymbol\Lambda t}\|_2=e^{-t}$ para $\boldsymbol\Lambda=\mathrm{diag}(-1,-2)$, o maior comprimento que um estado inicial unitário pode ter no instante $t$ sob a matriz diagonal com os mesmos autovalores. As duas curvas terminam com a mesma inclinação, que é tudo o que os autovalores determinam.](../img/mdl-dyn-nonnormal-transient.svg)

<!--en:c485631a-->
O motivo é o mesmo da :numref:`subsec_mdl-transient-growth`, que trata por completo o caso em tempo discreto: os autovetores $\mathbf v_1=(1,0)$ e $\mathbf v_2=(0.995,\,-0.0995)$ geram retas separadas por apenas $5.7^\circ$, de modo que o vetor curto $\mathbf x_0=10.0\,\mathbf v_1-10.05\,\mathbf v_2$ é a diferença de dois vetores longos. Eles decaem a taxas diferentes, e o cancelamento cessa antes que ambos tenham desaparecido. Os autovalores fornecem a taxa assintótica de decaimento, não o tamanho do transitório. Vale lembrar disso diante de uma curva de treinamento: uma execução com momentum que converge pode crescer nos primeiros passos (Exercício :exref:`ex_mdl-odes-solvers-transient-growth`).

<!--en:ae06ad0c-->
### Linearização em Pontos Fixos

<!--en:4fd8dcc1-->
Poucos campos não lineares têm solução em forma fechada, mas perto de um ponto em que o campo se anula eles se comportam como um campo linear. Um **ponto fixo** de um campo autônomo é um estado $\mathbf x^\star$ com $\mathbf f(\mathbf x^\star)=\mathbf 0$: uma partícula colocada ali nunca se move. Para uma $\mathbf f$ continuamente diferenciável e um pequeno deslocamento $\boldsymbol\delta(t)=\mathbf x(t)-\mathbf x^\star$, o teorema de Taylor (:numref:`sec_mdl-multivariable_calculus`) fornece

<!--en:a98974d9-->
Perto do ponto fixo, o campo é o campo linear de sua matriz jacobiana $\mathbf J$, a menos de um resto que se anula mais rápido do que o deslocamento. Podemos ignorar esse resto? Na maioria dos casos, sim. Um ponto fixo é **hiperbólico** se nenhum autovalor de $\mathbf J$ tem parte real nula. Para um ponto fixo hiperbólico, o teorema de Hartman–Grobman :cite:`Hartman.1960,Grobman.1959`, que citamos sem demonstração, afirma que perto de $\mathbf x^\star$ as trajetórias do campo não linear são as de $\dot{\boldsymbol\delta}=\mathbf J\boldsymbol\delta$, a menos de uma mudança contínua de coordenadas. Os autovalores da jacobiana decidem então a estabilidade local pela classificação acima.

<!--en:0dff507b-->
Para a descida de gradiente em tempo contínuo, $\dot{\mathbf x}=-\nabla\mathcal L(\mathbf x)$, trata-se de uma afirmação familiar em novas palavras. Os pontos fixos são os pontos críticos da perda, e a jacobiana é $-\mathbf H$, menos a hessiana. Um mínimo com curvatura positiva em todas as direções é, portanto, um nó estável, e um ponto de sela da perda é uma sela do fluxo.

<!--en:e3d2063f-->
O pêndulo amortecido é o único campo não linear que desenvolvemos em detalhe. Em unidades de tempo que tornam igual a um a razão $g/\ell$ entre gravidade e comprimento, seu ângulo $\phi$ medido a partir do ponto mais baixo obedece a $\ddot\phi=-\sin\phi-c\dot\phi$, com coeficiente de amortecimento $c\ge0$. Com a velocidade angular $\omega=\dot\phi$, ele se torna um sistema de primeira ordem, escrito aqui junto com sua jacobiana:

<!--en:24a31142-->
Os pontos fixos têm $\omega=0$ e $\sin\phi=0$: o pêndulo pendurado para baixo em $\phi=0$ e equilibrado de cabeça para cima em $\phi=\pi$.

<!--en:60785559-->
* Na posição inferior, $\mathbf J$ tem polinômio característico $\lambda^2+c\lambda+1$, com raízes $\lambda=-c/2\pm\mathrm i\sqrt{1-c^2/4}$ para $c<2$. Em $c=0.5$, elas são $-0.25\pm0.97\,\mathrm i$, uma espiral estável. Esse é o amortecimento oscilatório de um pêndulo solto: ele oscila com período de cerca de $2\pi/0.97$ enquanto sua amplitude decai como $e^{-t/4}$.

<!--en:cc525fe9-->
* Na posição superior, o polinômio é $\lambda^2+c\lambda-1$, cujas raízes $(-c\pm\sqrt{c^2+4})/2$ têm produto $-1$, de modo que uma é positiva e a outra é negativa para todo $c$. Em $c=0.5$, elas valem $0.78$ e $-1.28$: uma sela. Apenas os estados iniciais sobre uma curva aproximam-se do topo. Correspondem ao pêndulo lançado para cima exatamente com a velocidade certa, que para equilibrado como um lápis apoiado na ponta.

<!--en:366728f2-->
O mesmo cálculo, uma jacobiana e seus autovalores, classifica os pontos fixos de qualquer campo suave, com uma exceção. Quando nenhum autovalor tem parte real positiva mas algum cai sobre o eixo imaginário, a linearização não decide a estabilidade. Os campos $\dot x=-x^3$ e $\dot x=x^3$ têm ambos jacobiana $0$ na origem. O primeiro é estável, com $x(t)=x_0/\sqrt{1+2x_0^2t}\to0$; o segundo escapa para o infinito em $t=1/(2x_0^2)$.

<!--en:c4e36fcf-->
Só conseguimos distinguir os dois porque sabíamos resolvê-los. A ideia de Lyapunov, de 1892, decide tais casos sem resolver a equação: encontre uma quantidade que o movimento só possa diminuir. Uma **função de Lyapunov** para um ponto fixo $\mathbf x^\star$ é uma função continuamente diferenciável $V$ do estado com $V(\mathbf x^\star)=0$ e $V(\mathbf x)>0$ em todos os outros pontos próximos, cujo valor não cresce ao longo de nenhuma trajetória:

<!--en:876dacfc-->
A expressão do meio é a regra da cadeia, e precisa do campo, mas de nenhuma trajetória. Um estado que começa onde $V$ é pequeno nunca pode alcançar um lugar onde $V$ seja maior, logo permanece perto de $\mathbf x^\star$: o ponto fixo é estável. Se a desigualdade for estrita fora de $\mathbf x^\star$, os estados próximos convergem para ele. Para os dois campos cúbicos, tome $V(x)=x^2$, com derivada $2x\dot x$. Sob $\dot x=-x^3$, isso resulta em $-2x^4$, e a origem é estável. Sob $\dot x=x^3$, resulta em $+2x^4$: agora $x^2$ cresce ao longo de toda trajetória, e a origem é instável.

<!--en:6b03b1f3-->
Na verdade, já usamos essa ideia. Para a espiral, o quadrado do comprimento $V=\|\mathbf x\|^2$ obedecia a $\dot V=-V$. Para a descida de gradiente em tempo contínuo, a perda, medida a partir de seu valor em um mínimo isolado, é uma função de Lyapunov perto desse mínimo, pois $\tfrac{d}{dt}\mathcal L=\nabla\mathcal L^\top\dot{\mathbf x}=-\|\nabla\mathcal L\|^2$ (Exercício :exref:`ex_mdl-odes-solvers-gradient-flow-orbits`). E o pêndulo tem sua energia $E=\tfrac12\omega^2+1-\cos\phi$, cinética mais potencial, que vale zero no ponto mais baixo e varia à taxa

<!--en:7ad57f3f-->
O amortecimento só pode retirar energia. Isso vale para oscilações de qualquer amplitude, longe do ponto mais baixo, onde a jacobiana nada tem a dizer. A desigualdade não é estrita, pois a energia fica parada por um instante em cada ponto de retorno, onde $\omega=0$. Mostrar que o pêndulo amortecido ainda assim chega ao repouso exige mais um argumento, que omitimos. A jacobiana vem com uma receita pronta; uma função de Lyapunov, não. É preciso intuí-la, e uma energia ou uma perda costuma ser o primeiro palpite.

<!--en:2f244db9-->
Até aqui uma fórmula fez todo o trabalho. Para um campo dado por uma rede não há fórmula alguma, e um computador só pode dar passos: ler a seta, avançar um pouco, lê-la de novo. Quão longe esses passos se desviam da trajetória que imitam, e será que eles podem falhar onde a equação não falha?

<!--en:30ac03ff-->
## Resumo

<!--en:6323980f-->
Uma equação diferencial ordinária prescreve uma velocidade em cada ponto, e a primeira pergunta é se isso determina um movimento. Quando o campo é globalmente lipschitziano, determina: uma única trajetória passa por cada ponto, para a frente e para trás no tempo, de modo que o mapa de fluxo é uma bijeção e um modelo pode ser definido por um campo. Sistemas lineares são resolvidos por $e^{\mathbf At}=\mathbf Ve^{\boldsymbol\Lambda t}\mathbf V^{-1}$: as partes reais dos autovalores decidem o decaimento, e as partes imaginárias, a rotação. Uma entrada mantida constante ao longo de cada passo transforma a equação em uma recorrência exata, estável para qualquer tamanho de passo quando a equação é estável. Os autovalores fornecem a taxa de decaimento no longo prazo, não o tamanho do transitório, e em um ponto fixo hiperbólico classificam um campo não linear por meio de sua jacobiana. Onde a jacobiana não decide, ou quando o deslocamento é grande, uma função de Lyapunov decide: uma quantidade como uma energia ou uma perda que nenhuma trajetória pode aumentar. Nada disso calcula uma trajetória quando não existe fórmula fechada.

<!--en:2294243a-->
## Exercícios

<!--en:9dc8c524-->
1. **Um expoente, duas falhas.** Considere $\dot x=|x|^\alpha$ para $\alpha>0$.
    1. Para $0<\alpha<1$, encontre todas as soluções com $x(0)=0$ e verifique que $\alpha=\tfrac12$ produz o leque da :numref:`fig_mdl-dyn-uniqueness-fan`. Qual hipótese do teorema de Picard–Lindelöf falha, e em qual ponto?
    1. Para $\alpha=1$, o teorema se aplica. Qual é o valor de $L$, e qual é a solução a partir de $x(0)=0$?
    1. Para $\alpha>1$ e $x_0>0$, resolva a equação como o texto resolveu $\dot x=x^2$ (diferencie $x^{1-\alpha}$) e encontre o instante em que a solução atinge o infinito. Qual hipótese falha agora? Mostre que a solução a partir de $x(0)=0$ ainda assim é única. (Duas soluções permanecem ambas em $|x|\le1$ por um tempo curto, onde o campo é lipschitziano com constante $\alpha$; aplique o passo de unicidade da demonstração em um intervalo curto e depois reinicie.)
    1. Reverta o tempo no caso $\alpha=\tfrac12$. A equação $\dot x=-\sqrt x$ para $x\ge0$ descreve, em unidades adequadas, o nível de água em um balde que escoa por um furo no fundo (lei de Torricelli). Mostre que toda solução atinge $0$ em tempo finito e permanece lá. Um balde vazio não diz quando secou: qual afirmação do corolário sobre o mapa de fluxo falha?
   :exlabel:`ex_mdl-odes-solvers-uniqueness-exponent`

<!--en:c275d724-->
1. **Separação de trajetórias.** Considere um campo da forma $\mathbf{f}(\mathbf{x}) = \mathbf W_2 \tanh(\mathbf W_1\mathbf{x} + \mathbf{b}_1) + \mathbf{b}_2$, o tipo de campo que uma EDO neural integra (:numref:`sec_mdl-neural-odes-cnf`).
    1. Mostre que $\mathbf{f}$ é lipschitziano com constante $L = \|\mathbf W_2\|\,\|\mathbf W_1\|$ na norma espectral. Qual propriedade de $\tanh$ a demonstração usa? A cota muda quando $\tanh$ é substituída por ReLU?
    1. Sejam $\mathbf{x}(t)$ e $\mathbf{y}(t)$ duas trajetórias de um campo autônomo com constante de Lipschitz $L$. Diferencie $\|\mathbf{x}(t) - \mathbf{y}(t)\|^2$ e mostre que

       $$
       e^{-Lt}\|\mathbf{x}(0) - \mathbf{y}(0)\|
       \le \|\mathbf{x}(t) - \mathbf{y}(t)\|
       \le e^{Lt}\|\mathbf{x}(0) - \mathbf{y}(0)\| .
       $$

       O que a cota inferior implica para duas trajetórias que partem de pontos distintos? O que as duas cotas implicam para as constantes de Lipschitz de $\Phi_T$ e de sua inversa?
   :exlabel:`ex_mdl-odes-solvers-trajectory-separation`

<!--en:7a64e5f0-->
1. **Um autovalor repetido.** A matriz $\mathbf A=\left(\begin{smallmatrix}\lambda&1\\0&\lambda\end{smallmatrix}\right)$ com $\lambda$ real tem um único autovalor e apenas uma autodireção, de modo que a :eqref:`eq_mdl-ode-matrix-exp-eig` não se aplica a ela.
    1. Escreva $\mathbf A=\lambda\mathbf I+\mathbf N$ e use $\mathbf N^2=\mathbf 0$ para mostrar que $e^{\mathbf At}=e^{\lambda t}\left(\begin{smallmatrix}1&t\\0&1\end{smallmatrix}\right)$. Por que a exponencial pode ser separada aqui?
    1. Partindo de $\mathbf x_0=(0,1)$, a primeira coordenada é $te^{\lambda t}$. Para $\lambda<0$, encontre seu pico e o instante em que ele ocorre. Para qual valor de $\lambda$ o fator $t$ muda o veredito que apenas o sinal de $\lambda$ daria?
    1. Faça os dois autovalores da matriz da :numref:`subsec_mdl-ode-transient-growth` se aproximarem um do outro. Para $\left(\begin{smallmatrix}-1&10\\0&-1-\varepsilon\end{smallmatrix}\right)$ e $\mathbf x_0=(0,1)$, calcule $x_1(t)$ e seu limite quando $\varepsilon\to0$. O que acontece com o ângulo entre as duas autodireções nesse limite, e o que isso diz sobre uma matriz que não pode ser diagonalizada?
   :exlabel:`ex_mdl-odes-solvers-repeated-eigenvalue`

<!--en:6c7425ef-->
1. [code] **A retenção de ordem zero.** Considere a equação escalar $\dot x=\lambda x+b\,u(t)$ com $\lambda<0$. (O exercício sobre regras de discretização na :numref:`sec_ssm` compara essa retenção com outras três maneiras de transformar essa equação em uma recorrência.)
    1. Especialize a :eqref:`eq_mdl-ode-zoh` para uma dimensão para obter $\bar a=e^{h\lambda}$ e $\bar b=(e^{h\lambda}-1)\,b/\lambda$, e encontre o limite de $\bar b$ quando $\lambda\to0$. Mostre que, para uma entrada constante, a recorrência e a equação estacionam no mesmo valor.
    1. Nas amostras $u(t_n)$ de uma entrada variável, a recorrência resolve a equação impulsionada por uma função escada. Argumente que essa escada é, em média, a entrada atrasada de $h/2$, e conclua que, em primeira ordem em $h$, o erro no instante $T$ tem tamanho $\tfrac h2\bigl|\int_0^Te^{\lambda(T-s)}\,b\,u'(s)\,ds\bigr|$. Avalie essa expressão para $\lambda=-1$, $b=1$, $u=\sin$ e $T=2$. Quão próxima ela fica dos três erros que a célula da :numref:`subsec_mdl-ode-driven-linear` imprime para $\lambda=-1$?
    1. Modifique a célula daquela subseção para amostrar a entrada no meio de cada passo, $u(t_n+h/2)$. Como o erro para $\lambda=-1$ cai com $h$ agora, e por quê?
   :exlabel:`ex_mdl-odes-solvers-zero-order-hold`

<!--en:af708a52-->
1. [code] **Crescimento transitório e não normalidade.** ● O texto mostra uma matriz com crescimento transitório. Este exercício descobre como o crescimento depende do ângulo entre os autovetores e o reencontra no método do momentum.
    1. Para $\mathbf A_\nu=\left(\begin{smallmatrix}-1&\nu\\0&-2\end{smallmatrix}\right)$ e $\mathbf x_0=(0,1)$, mostre que $x_1(t)=\nu(e^{-t}-e^{-2t})$ e encontre o pico de $x_1$ e o instante em que ele ocorre. Encontre numericamente o menor $\nu$ para o qual $\|\mathbf x(t)\|$ chega a superar $\|\mathbf x_0\|$.
    1. Calcule o ângulo entre os dois autovetores de $\mathbf A_\nu$ em função de $\nu$, expresse $\mathbf x_0$ na autobase e explique o crescimento como o cancelamento de duas componentes grandes.
    1. Calcule $\max_t\|e^{\mathbf A_\nu t}\|_2$ numericamente para $\nu=1,5,10,20$ e compare-o com o pico da trajetória iniciada em $(0,1)$. Por que o primeiro valor nunca pode ser menor do que o segundo?
    1. O momentum de bola pesada sobre $\mathcal L(x)=\tfrac\lambda2x^2$ é a recorrência $x_{k+1}=(1+\beta-\eta\lambda)x_k-\beta x_{k-1}$, que o Exercício :exref:`ex_mdl-odes-solvers-heavy-ball-ode` da :numref:`sec_mdl-euler-runge-kutta` deduz a partir de um oscilador amortecido. Trata-se da aplicação linear $(x_{k+1},x_k)=\mathbf M(x_k,x_{k-1})$ com $\mathbf M=\left(\begin{smallmatrix}1+\beta-\eta\lambda&-\beta\\1&0\end{smallmatrix}\right)$. Mostre que $\mathbf M$ não é normal, isto é, $\mathbf M\mathbf M^\top\ne\mathbf M^\top\mathbf M$ (matrizes normais têm autovetores ortogonais e nenhum crescimento transitório, :numref:`subsec_mdl-transient-growth`). Para $\beta=0.9$, calcule seus autovalores em $\eta\lambda=0.1$ e em $\eta\lambda=3$, e verifique que seu módulo vale $\sqrt\beta\approx0.95$ em ambos os casos. Execute ambos a partir do repouso, $x_0=x_{-1}=1$. Em qual execução $\|(x_{k+1},x_k)\|$ cresce antes de decair, por quantos passos e até qual pico, e o que acontece com a perda em seu primeiro passo? O que isso diz sobre interpretar as primeiras iterações de uma execução com momentum como divergência?
   :exlabel:`ex_mdl-odes-solvers-transient-growth`

<!--en:8c220ea4-->
1. **Um fluxo de gradiente não pode circular.** Seja $\mathcal L$ duas vezes continuamente diferenciável e limitada inferiormente, e considere o fluxo de gradiente $\dot{\mathbf x}=-\nabla\mathcal L(\mathbf x)$.
    1. Mostre que $\tfrac{d}{dt}\mathcal L(\mathbf x(t))=-\|\nabla\mathcal L(\mathbf x(t))\|^2$. Conclua que nenhuma trajetória retorna a um ponto que já deixou, de modo que um fluxo de gradiente não possui órbita fechada nem centro.
    1. Integre a identidade de $0$ a $T$ e mostre que $\min_{t\le T}\|\nabla\mathcal L(\mathbf x(t))\|^2\le(\mathcal L(\mathbf x_0)-\inf\mathcal L)/T$. De quais hipóteses sobre a perda essa cota não precisou?
    1. O jogo $\min_{x_1}\max_{x_2}x_1x_2$, no qual $x_1$ desce e $x_2$ sobe o valor $x_1x_2$, tem o campo $\dot x_1=-x_2$, $\dot x_2=x_1$: a rotação $\mathbf K$. Mostre que esse campo não é o gradiente negativo de nenhuma função. (Compare $\partial f_1/\partial x_2$ com $\partial f_2/\partial x_1$.) O que o item (a) diz então sobre a diferença entre treinar uma única perda e treinar dois jogadores um contra o outro?
   :exlabel:`ex_mdl-odes-solvers-gradient-flow-orbits`

<!--en:08d9d6ed-->
1. **Limites da linearização.**
    1. O campo $\dot x=x^2$ tem jacobiana $0$ na origem, tal como os dois campos cúbicos do texto. Sua solução na :numref:`sec_mdl-ode-existence-uniqueness` vale para todo estado inicial $x_0$. Encontre os pontos iniciais a partir dos quais o estado se aproxima da origem. A origem é estável, instável ou estável apenas por um lado? O que o teorema de Hartman–Grobman diz sobre os três campos?
    1. Para o pêndulo amortecido, encontre o amortecimento $c$ em que o ponto de repouso inferior muda de espiral para nó. Esboce o retrato de fase perto do ponto inferior para $c=0.5$, $c=2$ e $c=4$, e descreva como um pêndulo solto se move em cada caso.
    1. A perda $\mathcal L(w_1,w_2)=\tfrac12(w_1w_2-1)^2$ é a da menor rede linear profunda, um produto de dois pesos ajustado ao alvo $1$. Escreva seu fluxo de gradiente $\dot{\mathbf w}=-\nabla\mathcal L(\mathbf w)$, encontre todos os pontos fixos e classifique a origem. Mostre que em todo ponto da curva $w_1w_2=1$ a jacobiana tem autovalores $0$ e $-(w_1^2+w_2^2)$. Por que nenhum ponto de uma curva de pontos fixos pode ser hiperbólico, e o que o autovalor negativo ainda informa?
   :exlabel:`ex_mdl-odes-solvers-linearization-limits`

<!--en:da2ea984-->
[Discussões](https://d2l.discourse.group/t/36837)

<!--en:e7f22f91-->
Equações Diferenciais Ordinárias, Retratos de Fase e Fluxos<br>**campos vetoriais · unicidade de Picard–Lindelöf · bijeções de fluxo · exponencial matricial · retratos de fase**

<!--en:4e05de68-->
::: {.slide title="Quando um Campo de Velocidades Determina um Movimento Único?"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:654a794b-->
- **Lipschitz global ($\dot{x} = -x, x_0 = 1$):** solução única $x(t) = e^{-t}$ em todo $[0, T]$, definindo um fluxo invertível $\Phi_t(x_0) = e^{-t}x_0$.

<!--en:1979111b-->
- **Não Lipschitz ($\dot{x} = \sqrt{|x|}, x_0 = 0$):** infinitas soluções $x_c(t) = (t-c)^2/4$ ramificam-se a partir de $0$, quebrando a unicidade e a invertibilidade.

<!--en:90374138-->
- **Apenas localmente Lipschitz ($\dot{x} = x^2, x_0 > 0$):** única localmente, mas explode para $\infty$ no tempo finito $t^\star = 1/x_0$.

<!--en:09fd35c3-->
::: {.slide title="Movimentos Elementares: Decaimento Exponencial e Rotação"}

<!--en:b47479c8-->
[Blocos Fundamentais]{.kicker}

<!--en:b2ec6167-->
- **Decaimento radial ($\dot{x} = -x$):** a velocidade aponta para dentro em proporção à distância, encolhendo $|x(t)| = e^{-t}|x_0|$.

<!--en:942c478a-->
- **Rotação ortogonal ($\dot{\mathbf{x}} = \mathbf{K}\mathbf{x}$ com $\mathbf{K} = \left(\begin{smallmatrix}0 & -1 \\ 1 & 0\end{smallmatrix}\right)$):** como $\mathbf{x}^\top\mathbf{K}\mathbf{x} = 0$, a velocidade é perpendicular à posição, conservando o comprimento $\frac{d}{dt}\|\mathbf{x}\|^2 = 0$ com velocidade angular unitária.

<!--en:c054243a-->
- **Espiral planar combinada ($\mathbf{A} = -\tfrac12\mathbf{I} + \mathbf{K}$):** autovalores $\lambda = -0.5 \pm \mathrm{i}$ decaem como $e^{-t/2}$ enquanto giram a $1\text{ rad/s}$.

<!--en:d33fce0d-->
::: {.slide title="Exemplo Recorrente: Decaimento Mais Rotação É uma Espiral"}

<!--en:884f9431-->
[Campos Vetoriais]{.kicker}

<!--en:49299a46-->
Combinar metade da taxa de decaimento com rotação unitária produz nosso sistema planar recorrente $\dot{\mathbf{x}} = \mathbf{A}\mathbf{x}$:

<!--en:da3aab77-->
- **Matriz do sistema:** $\mathbf{A} = -\tfrac{1}{2}\mathbf{I} + \mathbf{K} = \left(\begin{smallmatrix}-0.5 & -1 \\ 1 & -0.5\end{smallmatrix}\right)$.

<!--en:9e1a3119-->
- **Evolução do comprimento:** o termo de rotação $\mathbf{K}$ preserva o comprimento enquanto $-\tfrac{1}{2}\mathbf{I}$ o contrai:
  $$\frac{d}{dt}\|\mathbf{x}\|^2 = 2\,\mathbf{x}^\top \mathbf{A}\mathbf{x} = -\|\mathbf{x}\|^2$$

<!--en:7fa8a8fd-->
- **Trajetória em espiral:** a norma decai como $\|\mathbf{x}(t)\| = e^{-t/2}\|\mathbf{x}_0\|$ enquanto gira a $1$ rad/s em direção ao ponto fixo $\mathbf{x}^\star = \mathbf{0}$.

<!--en:baba7de1-->
- **Assinatura de autovalores:** $\mathbf{A}$ possui autovalores complexos $\lambda = -0.5 \pm \mathrm{i}$ (parte real $=$ taxa de decaimento $-\tfrac{1}{2}$, parte imaginária $=$ velocidade angular $\pm 1$).

<!--en:65c8ab99-->
::: {.slide title="O Problema de Valor Inicial e Sua Forma Integral"}

<!--en:b2ddf5af-->
[Definições Formais]{.kicker}

<!--en:b21552be-->
Uma equação diferencial ordinária geral de primeira ordem prescreve um vetor de velocidade em cada ponto e instante de tempo, acompanhado de um estado inicial:

<!--en:8e5d6e64-->
- **Campo vetorial ($\mathbf{f}: \mathbb{R}^d \times \mathbb{R} \to \mathbb{R}^d$):** associa uma seta de velocidade $\mathbf{f}(\mathbf{x}, t)$ a cada posição $\mathbf{x}$ no instante $t$. O sistema é **autônomo** quando $\mathbf{f}(\mathbf{x})$ independe de $t$ (as setas ficam paradas enquanto as partículas se movem).

<!--en:b783c574-->
- **Trajetória ($\mathbf{x}(t)$):** curva diferenciável passando por $\mathbf{x}_0$ cuja tangente $\dot{\mathbf{x}}(t)$ coincide com a seta local $\mathbf{f}(\mathbf{x}(t), t)$ em cada instante.

<!--en:fee421ef-->
- **Forma integral equivalente:** integrar ambos os lados de $0$ a $t$ pelo teorema fundamental do cálculo expressa o estado como o valor inicial mais a velocidade acumulada:
  $$\mathbf{x}(t) = \mathbf{x}_0 + \int_0^t \mathbf{f}(\mathbf{x}(s), s)\,ds$$

<!--en:f4144cab-->
::: {.slide title="Quando a Unicidade Falha: Ramificação Não Lipschitz"}

<!--en:db490683-->
[Contraexemplo]{.kicker}

<!--en:2d395cab-->
Se a velocidade muda abruptamente demais perto de um ponto, uma única condição inicial pode gerar infinitas trajetórias válidas:

<!--en:2e5e7f0d-->
- **Equação do leque:** considere $\dot{x} = \sqrt{|x|}$ iniciada em repouso ($x_0 = 0$).

<!--en:5a1fcc94-->
- **Infinitas soluções:** além de $x(t) \equiv 0$, uma partícula pode esperar em $0$ até qualquer instante de partida $c \ge 0$ e então sair ao longo de uma parábola:
  $$x_c(t) = \begin{cases} 0, & t \le c \\ (t - c)^2 / 4, & t > c \end{cases}$$

<!--en:1693e18f-->
- **Causa raiz:** a derivada $\frac{d}{dx}\sqrt{x} = \frac{1}{2\sqrt{x}} \to \infty$ quando $x \to 0^+$. Nenhuma constante linear $L$ pode limitar $|f(x) - f(0)| \le L|x - 0|$ perto da origem.

<!--en:4f4bfefe-->
::: {.slide title="Iteração de Picard: Construindo Soluções por Integração"}

<!--en:76c65690-->
[Existência Construtiva]{.kicker}

<!--en:0417702b-->
O **operador integral de Picard** $P$ leva qualquer caminho contínuo $\boldsymbol{\varphi}$ a um caminho refinado:

<!--en:3501dffe-->
- **Equivalência de ponto fixo:** $\boldsymbol{\varphi} = P\boldsymbol{\varphi}$ se e somente se $\boldsymbol{\varphi}$ resolve a EDO.

<!--en:83949e4d-->
- **Contração de Banach:** quando $\mathbf{f}$ é globalmente $L$-Lipschitz, escolher $\delta = 1/(2L)$ reduz à metade a distância entre caminhos a cada passo, e $\lceil 2LT \rceil$ reinícios uniformes cobrem qualquer horizonte $[0, T]$.

<!--en:2cda6d9c-->
::: {.slide title="O Teorema de Existência e Unicidade de Picard–Lindelöf"}

<!--en:0fcbf466-->
[Teorema Central]{.kicker}

<!--en:f041125c-->
Uma cota global sobre quão rápido o campo vetorial muda de ponto a ponto torna o operador de Picard $P$ uma contração estrita:

<!--en:e5fa8317-->
**Teorema (Picard–Lindelöf):** se $\mathbf{f}(\mathbf{x}, t)$ for contínua em $t$ e **globalmente $L$-Lipschitz** em $\mathbf{x}$,
$$\|\mathbf{f}(\mathbf{x}, t) - \mathbf{f}(\mathbf{y}, t)\| \le L\,\|\mathbf{x} - \mathbf{y}\| \qquad \text{for all } \mathbf{x}, \mathbf{y} \in \mathbb{R}^d,\; t \in [0, T],$$
então $\dot{\mathbf{x}} = \mathbf{f}(\mathbf{x}, t)$, $\mathbf{x}(0) = \mathbf{x}_0$ possui **exatamente uma** solução em $[0, T]$ para todo $\mathbf{x}_0$ e todo $T > 0$.

<!--en:3667f4ce-->
- **Contração em intervalos curtos:** medindo a distância entre caminhos por $d(\boldsymbol{\varphi}, \boldsymbol{\psi}) = \max_{t \le \delta}\|\boldsymbol{\varphi}(t) - \boldsymbol{\psi}(t)\|$, passar a constante de Lipschitz por dentro da integral fornece:
  $$d(P\boldsymbol{\varphi}, P\boldsymbol{\psi}) \le \int_0^\delta L\,\|\boldsymbol{\varphi}(s) - \boldsymbol{\psi}(s)\|\,ds \le L\delta\,d(\boldsymbol{\varphi}, \boldsymbol{\psi})$$

<!--en:468633f8-->
- **Extensão global:** escolher $\delta = \frac{1}{2L}$ reduz a distância à metade a cada passo de Picard, garantindo convergência e unicidade em $[0, \delta]$. Como $L$ é global, $\delta$ independe do estado, de modo que $\lceil 2LT \rceil$ reinícios cobrem todo $[0, T]$.

<!--en:80952ad5-->
::: {.slide title="Lipschitz Local sem Cota Global: Explosão em Tempo Finito"}

<!--en:49c0f019-->
[Limites do Teorema]{.kicker}

<!--en:43a03770-->
Quando $f(x) = x^2$ é apenas *localmente* Lipschitz ($L_\rho = 2\rho$ em $|x| \le \rho$), a solução escapa para $+\infty$ em tempo finito:

<!--en:036df52c-->
- **Por que o teorema deixa de valer:** à medida que $x(t)$ cresce, o passo seguro de Picard $\delta_\rho = 1/(2L_\rho) = 1/(4\rho)$ encolhe, e os reinícios podem somar um tempo finito. Eles garantem uma solução apenas por algum tempo; o instante de explosão $t^\star = 1/x_0$ é lido diretamente da fórmula.

<!--en:f72b3a4b-->
::: {.slide title="O Mapa de Fluxo É uma Bijeção Suave do Espaço"}

<!--en:be301acf-->
[Mapas de Fluxo e Invertibilidade]{.kicker}

<!--en:83aadfbc-->
Fixar um campo vetorial globalmente lipschitziano e variar $\mathbf{x}_0$ define o **mapa de fluxo** $\Phi_t(\mathbf{x}_0) = \mathbf{x}(t)$:

<!--en:7c5b9f23-->
- **Bijeção e não cruzamento:** o campo revertido no tempo ($\dot{\mathbf{y}} = -\mathbf{f}(\mathbf{y}, T-s)$) também é globalmente $L$-lipschitziano, de modo que trajetórias distintas nunca podem se cruzar no espaço-tempo e $\Phi_T : \mathbb{R}^d \to \mathbb{R}^d$ é uma bijeção suave.

<!--en:f1777f28-->
::: {.slide title="Sistemas Lineares e a Série da Exponencial Matricial"}

<!--en:9b37e004-->
[EDOs Lineares]{.kicker}

<!--en:68508eaa-->
Assim como $\dot{x} = ax$ é resolvida por $x(t) = e^{at}x_0$, o sistema linear $d$-dimensional $\dot{\mathbf{x}} = \mathbf{A}\mathbf{x}$ é resolvido pela série de potências da **exponencial matricial**:

<!--en:006ccca1-->
- **Convergência universal:** a submultiplicatividade da norma espectral ($\|\mathbf{A}^k\| \le \|\mathbf{A}\|^k$) garante que a série seja dominada termo a termo pela exponencial escalar convergente $e^{\|\mathbf{A}\||t|}$.

<!--en:927b1c1b-->
- **Diferenciação termo a termo:** diferenciar a série mostra que $\mathbf{x}(t) = e^{\mathbf{A}t}\mathbf{x}_0$ é a única solução de Picard–Lindelöf ($L = \|\mathbf{A}\|_2$):
  $$\frac{d}{dt}e^{\mathbf{A}t} = \sum_{k=1}^\infty \frac{\mathbf{A}^k t^{k-1}}{(k-1)!} = \mathbf{A}\sum_{j=0}^\infty \frac{(\mathbf{A}t)^j}{j!} = \mathbf{A}e^{\mathbf{A}t}$$

<!--en:367e8dea-->
::: {.slide title="Desacoplamento Espectral em Automodos Independentes"}

<!--en:54cce930-->
[Autodecomposição]{.kicker}

<!--en:5e432331-->
Diagonalizar $\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1}$ faz o cancelamento telescópico $(\mathbf{A}t)^k = \mathbf{V}(\boldsymbol{\Lambda}t)^k\mathbf{V}^{-1}$ e desacopla a exponencial matricial:

<!--en:18568d64-->
- **Superposição de modos:** expandir $\mathbf{x}_0 = \sum_{j=1}^d c_j\mathbf{v}_j$ desacopla o sistema em $d$ exponenciais escalares independentes $\mathbf{x}(t) = \sum_{j=1}^d c_j e^{\lambda_j t}\mathbf{v}_j$.

<!--en:ecdd5b1d-->
::: {.slide title="Exponencial Matricial em Forma Fechada para a Espiral Planar"}

<!--en:0b66c979-->
[Matrizes Comutantes]{.kicker}

<!--en:5529fb2b-->
Como $-\tfrac12\mathbf{I}$ e $\mathbf{K}$ comutam, $e^{(-\frac12\mathbf{I} + \mathbf{K})t} = e^{-t/2\mathbf{I}}e^{\mathbf{K}t}$:

<!--en:c79b4d08-->
- **Potências cíclicas de $\mathbf{K}$:** como $\mathbf{K}^2 = -\mathbf{I}$, as potências pares somam $\cos t\,\mathbf{I}$ e as potências ímpares somam $\sin t\,\mathbf{K}$.

<!--en:9e1dfab1-->
- **Aviso sobre não comutatividade:** quando $\mathbf{P}\mathbf{Q} \neq \mathbf{Q}\mathbf{P}$, $e^{\mathbf{P}+\mathbf{Q}} \neq e^{\mathbf{P}}e^{\mathbf{Q}}$.

<!--en:8426aec9-->
::: {.slide title="Juros Compostos Matriciais Convergem Apenas em O(1/n)"}

<!--en:1b718c47-->
[Verificação Numérica]{.kicker}

<!--en:15235b60-->
Dar $n$ passos curtos de comprimento $t/n$ ao longo do campo linear produz a aproximação de juros compostos $(\mathbf{I} + t\mathbf{A}/n)^n \approx e^{\mathbf{A}t}$, cujo erro em cada autovalor é regido por $\log(1 + z) = z - z^2/2 + \cdots$:

<!--en:afbe814b-->
::: {.slide title="Espectro de Autovalores e Retratos de Fase Planares"}

<!--en:72437262-->
[Classificação de Estabilidade]{.kicker}

<!--en:81a2caed-->
Escrevendo cada autovalor como $\lambda_j = a_j + \mathrm{i}\,b_j$, a magnitude do modo escala como $|e^{\lambda_j t}| = e^{a_j t}$ enquanto gira com velocidade angular $b_j$:

<!--en:1043917c-->
- **Estabilidade assintótica ($\max_j a_j < 0$):** todos os modos decaem para $\mathbf{0}$ a uma taxa definida pelo autovalor mais lento $-\max_j \operatorname{Re}\lambda_j$.

<!--en:57be10ce-->
- **Instabilidade ($\max_j a_j > 0$):** qualquer estado inicial com componente ao longo de um autovetor em expansão $\mathbf{v}_j$ escapa exponencialmente.

<!--en:53ba49e5-->
- **Fluxos de gradiente vs. jogos:** a descida de gradiente contínua $\dot{\mathbf{x}} = -\mathbf{H}\mathbf{x}$ tem hessiana simétrica $\mathbf{H}$ com autovalores puramente reais (produzindo apenas nós e selas, linha superior); jogos min-max como GANs têm autovalores complexos que circulam em centros ou espirais (linha inferior).

<!--en:a09199eb-->
::: {.slide title="Sistemas Lineares com Entrada e Variação das Constantes"}

<!--en:6f1aa65e-->
[Modelos de Espaço de Estados]{.kicker}

<!--en:9477a65c-->
Em um modelo de espaço de estados (SSM) em tempo contínuo, uma sequência de entrada externa $\mathbf{u}(t)$ impulsiona o estado oculto por meio de uma matriz de entrada $\mathbf{B}$:

<!--en:98b5fe48-->
- **Fator integrante ($e^{-\mathbf{A}t}$):** puxar o estado de volta para $t = 0$ ao longo do movimento livre cancela o termo $\mathbf{A}\mathbf{x}$ pela regra do produto:
  $$\frac{d}{dt}\left(e^{-\mathbf{A}t}\mathbf{x}(t)\right) = e^{-\mathbf{A}t}\big(\dot{\mathbf{x}}(t) - \mathbf{A}\mathbf{x}(t)\big) = e^{-\mathbf{A}t}\mathbf{B}\mathbf{u}(t)$$

<!--en:7e4e36fb-->
- **Fórmula de variação das constantes:** integrar de $0$ a $t$ e multiplicar por $e^{\mathbf{A}t}$ expressa o estado como o início decaído mais uma convolução sobre todas as entradas passadas:
  $$\mathbf{x}(t) = e^{\mathbf{A}t}\mathbf{x}_0 + \int_0^t e^{\mathbf{A}(t-s)}\,\mathbf{B}\mathbf{u}(s)\,ds$$

<!--en:80628228-->
::: {.slide title="Retenção de Ordem Zero: Discretização Exata para SSMs"}

<!--en:8b924e9f-->
[Recorrência Exata]{.kicker}

<!--en:f4f354e6-->
Manter a entrada constante ao longo de cada passo ($\mathbf{u}(s) = \mathbf{u}_n$ em $[t_n, t_n + h)$) produz a **recorrência ZOH exata** para modelos de espaço de estados (S4, Mamba):

<!--en:6d0092e4-->
- **Estabilidade incondicional:** sempre que $\operatorname{Re}\lambda < 0$, vale $|\bar{a}| = e^{h\operatorname{Re}\lambda} < 1$ para *qualquer* tamanho de passo $h > 0$ (em $\lambda = -50, h = 0.05$, $\bar{a} = e^{-2.5} \approx 0.082$, enquanto $1 + h\lambda = -1.5$ de Euler explode).

<!--en:1e1623a0-->
::: {.slide title="Medindo a Retenção de Ordem Zero em Modos Rápidos e Lentos"}

<!--en:f473cea7-->
[Experimento Numérico]{.kicker}

<!--en:7969fa86-->
Integrar $\dot{x} = \lambda x + \sin t$ até $T = 2$ mantendo a entrada constante em cada passo incorre apenas em um erro de retenção $O(h)$ sobre a senoide móvel, jamais em instabilidade — mesmo em $h|\lambda| = 25$:

<!--en:47f3c515-->
Em $\lambda = -50$ e $h = 0.5$, o passo é $25\times$ mais longo que o tempo de relaxação $1/|\lambda|$, mas a recorrência ZOH permanece perfeitamente estável ($e^{h\lambda} = 1.4 \times 10^{-11}$, erro $1.6 \times 10^{-3}$), enquanto $1 + h\lambda = -24$ explode.

<!--en:212a1247-->
::: {.slide title="Matrizes Não Normais e Crescimento Transitório Antes do Decaimento"}

<!--en:c11ee6eb-->
[Dinâmica Transitória]{.kicker}

<!--en:fa2e9b03-->
Quando $\mathbf{A}\mathbf{A}^\top \neq \mathbf{A}^\top\mathbf{A}$, autovetores quase paralelos podem causar um crescimento transitório expressivo antes do decaimento assintótico:

<!--en:bc1fe4fc-->
- **Pico de norma de $2.5\times$:** embora $\lambda_1 = -1, \lambda_2 = -2 < 0$, os autovetores ficam separados por apenas $5.7^\circ$, de modo que $\|\mathbf{x}(t)\|$ sobe até $2.51$ em $t = \log 2$ antes de decair (explicando os picos iniciais do momentum).

<!--en:06620a31-->
::: {.slide title="Linearização Local em Pontos Fixos Hiperbólicos"}

<!--en:8f51ad16-->
[Sistemas Não Lineares]{.kicker}

<!--en:8e2928ec-->
Perto de um ponto fixo $\mathbf{f}(\mathbf{x}^\star) = \mathbf{0}$, uma EDO não linear suave comporta-se como sua linearização jacobiana $\dot{\boldsymbol{\delta}} = \mathbf{J}(\mathbf{x}^\star)\boldsymbol{\delta}$:

<!--en:4a1c5a2d-->
- **Teorema de Hartman–Grobman:** se $\mathbf{x}^\star$ for **hiperbólico** ($\operatorname{Re}\lambda_j \neq 0$ para todo $j$), o fluxo não linear local é topologicamente conjugado a $\dot{\boldsymbol{\delta}} = \mathbf{J}\boldsymbol{\delta}$.

<!--en:2dec53fc-->
- **Pêndulo amortecido ($\ddot{\phi} + 0.5\dot{\phi} + \sin\phi = 0$):** a posição inferior $(0, 0)$ tem $\lambda = -0.25 \pm 0.97\mathrm{i}$ (espiral estável); a posição superior invertida $(\pi, 0)$ tem $\lambda = +0.78, -1.28$ (sela instável).

<!--en:2a22073e-->
::: {.slide title="Teste de Conceitos: Unicidade, Espectros e Discretização"}

<!--en:26a317d8-->
[Teste de Conceitos]{.kicker}

<!--en:807395a5-->
Teste sua compreensão sobre campos vetoriais, exponenciais matriciais e estabilidade local:

<!--en:9936dd28-->
1. **Existência e unicidade globais:** qual dos campos escalares $\dot{x} = \tanh(x)$, $\dot{x} = x^3$ e $\dot{x} = |x|^{1/3}$ garante uma trajetória única em $[0, T]$ a partir de todo ponto inicial $x_0 \in \mathbb{R}$?

<!--en:4d0972e1-->
2. **Retratos de fluxo de gradiente:** a descida de gradiente em tempo contínuo $\dot{\mathbf{x}} = -\nabla\mathcal{L}(\mathbf{x})$ sobre uma perda duas vezes diferenciável $\mathcal{L}$ pode espiralar em torno de um ponto crítico $\mathbf{x}^\star$?

<!--en:c1574285-->
3. **Estabilidade do passo em SSMs:** para $\dot{x} = -100x + u(t)$ discretizada com passo $h = 0.1$, compare o multiplicador de estado ZOH exato $\bar{a}$ com o multiplicador linear ingênuo $1 + h\lambda$.

<!--en:557b98b6-->
**Respostas:**

<!--en:812de3bd-->
1. Apenas $\dot{x} = \tanh(x)$ (globalmente lipschitziano com $L = \max \operatorname{sech}^2(x) = 1$). O campo $x^3$ explode em tempo finito para $x_0 \ne 0$, e $|x|^{1/3}$ viola a unicidade de Lipschitz em $x_0 = 0$.

<!--en:6e02cb6f-->
2. **Não:** em qualquer ponto crítico, a jacobiana de $-\nabla\mathcal{L}$ é menos a hessiana simétrica $-\mathbf{H}(\mathbf{x}^\star)$, cujos autovalores são puramente reais ($\mathrm{i}b_j = 0$). Fluxos de gradiente formam nós e selas, nunca espirais nem centros.

<!--en:484476c9-->
3. A ZOH exata fornece $\bar{a} = e^{-10} \approx 4.5 \times 10^{-5}$ (contração estável), enquanto $1 + h\lambda = 1 - 10 = -9$ explode por um fator de $9\times$ a cada passo.

<!--en:277fad9d-->
::: {.slide title="Resumo: Equações Diferenciais Ordinárias e Fluxos"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:a9beea2b-->
| Conceito | Forma matemática | Papel em aprendizado profundo e sistemas |

<!--en:6e7a2e03-->
| **Teorema de Picard–Lindelöf** | $\|\mathbf{f}(\mathbf{x},t) - \mathbf{f}(\mathbf{y},t)\| \le L\|\mathbf{x} - \mathbf{y}\|$ | Garante trajetórias únicas e sem cruzamentos em $[0, T]$ |

<!--en:9944859b-->
| **Mapa de fluxo bijetor** | $\Phi_T(\mathbf{x}_0) = \mathbf{x}(T)$, $\Phi_T^{-1} = \Phi_{-T}$ | Torna invertíveis as EDOs neurais e os fluxos normalizadores contínuos |

<!--en:3dcc1f3b-->
| **Exponencial matricial** | $e^{\mathbf{A}t} = \mathbf{V}\mathrm{diag}(e^{\lambda_1 t}, \ldots, e^{\lambda_d t})\mathbf{V}^{-1}$ | Desacopla a dinâmica linear em $d$ automodos independentes |

<!--en:5638d654-->
| **Estabilidade por autovalores** | $\lambda_j = a_j + \mathrm{i}b_j \implies |e^{\lambda_j t}| = e^{a_j t}$ | A parte real $a_j < 0$ define a taxa de decaimento; a parte imaginária $b_j$ define a rotação |

<!--en:3bf046c9-->
| **Retenção de ordem zero (ZOH)** | $\mathbf{x}_{n+1} = e^{\mathbf{A}h}\mathbf{x}_n + \mathbf{A}^{-1}(e^{\mathbf{A}h}-\mathbf{I})\mathbf{B}\mathbf{u}_n$ | Recorrência exata e incondicionalmente estável para modelos de espaço de estados |

<!--en:50dcccbc-->
| **Linearização jacobiana** | $\dot{\boldsymbol{\delta}} = \mathbf{J}(\mathbf{x}^\star)\boldsymbol{\delta} + o(\|\boldsymbol{\delta}\|)$ | Classifica pontos fixos (mínimos vs. selas em fluxos de gradiente) |
