<!--en:546b4f5c-->
# Solucionadores Numéricos

<!--en:e43f4612-->
Qualquer pessoa que já treinou uma rede neural já viu uma execução explodir porque a taxa de aprendizado era grande demais. É tentador culpar a superfície de perda, com seus vales estreitos e seus platôs. Ainda assim, a mesma coisa acontece na perda mais simples possível. A descida de gradiente na tigela quadrática $\mathcal L(x)=25x^2$ dá o passo $x\leftarrow x-\eta\cdot 50x$, e para toda taxa de aprendizado acima de $\eta=0.04$ os iterados crescem ilimitadamente, embora a tigela tenha um único mínimo e nada nela seja difícil. Se o problema não está na perda, onde está?

<!--en:91530045-->
A resposta vem de um assunto mais antigo. A descida de gradiente é uma solução passo a passo da equação diferencial $\dot x=-50x$, que diz: desça a ladeira com velocidade proporcional à inclinação. Trata-se da equação de decaimento resolvida na :numref:`sec_mdl-odes-solvers`, cinquenta vezes mais rápida, cuja solução exata $x(t)=e^{-50t}x_0$ decai até zero a partir de qualquer ponto inicial. Em 1768, Euler propôs resolver uma equação desse tipo seguindo a seta por um intervalo curto $h$ e voltando a lê-la em seguida, com a taxa de aprendizado fazendo o papel de $h$. Um passo multiplica $x$ por $1-50h$. Com $h=0.01$, o fator vale $0.5$, e a solução calculada decai como a verdadeira. Com $h=0.05$, o fator vale $-1.5$, onde o fator exato é $e^{-2.5}=0.08$: a solução calculada inverte o sinal e cresce. A equação é estável; os passos não são. Na seção anterior, os autovalores de uma equação determinavam seu movimento exato; aqui, esses mesmos autovalores decidem quão grande pode ser o passo usado para acompanhá-lo.

<!--en:fa89fc08-->
O aprendizado profundo esbarra nessa distância entre uma equação e seus passos discretos onde quer que dê passos: na descida de gradiente (:numref:`sec_gd`), nas camadas de uma rede residual (:numref:`sec_resnet`) e nos amostradores dos modelos de difusão e de flow matching (:numref:`sec_diffusion-samplers`). Um amostrador avalia uma rede uma ou duas vezes por passo, de modo que o número de passos define diretamente o custo de gerar uma imagem.

<!--en:38fc6e00-->
Três perguntas decidem quanto vale uma solução passo a passo: o quanto ela se afasta da solução verdadeira? Como fazê-la desviar menos realizando a mesma quantidade de trabalho? E quão longo pode ser um passo antes que os erros cresçam em vez de desaparecer? Veremos que um único objeto responde às três: o fator pelo qual um passo multiplica a solução — que, para Euler na tigela acima, valia $1-50h$. Ao final, voltamos à descida de gradiente e perguntamos o que um solucionador melhor faria pelo treinamento.

<!--en:645cb1c5-->
## Euler Explícito

<!--en:5d44593e-->
Uma trajetória é seu ponto de partida somado à velocidade acumulada pelo caminho. Em um passo curto, a proposta de Euler é a mais simples possível: fingir que a velocidade mantém durante todo o passo o valor que tinha no início. Vejamos primeiro o que isso produz em uma equação cuja resposta já conhecemos.

<!--en:0f030a11-->
Tome $\dot x=x$ de $x_0=1$ até $T=1$, cuja solução exata é $e=2.718$. Divida o intervalo em $n$ passos de tamanho $h=1/n$ e, em cada passo, avance com a velocidade medida no início: $x\leftarrow x+hx=(1+1/n)x$. Após $n$ passos, $x_n=(1+1/n)^n$. Isso corresponde a um dólar a juros anuais de 100% capitalizados $n$ vezes ao ano:

<!--en:de84b685-->
| erro | 0.718 | 0.468 | 0.277 | 0.153 | 0.080 | 0.041 | 0.0037 |

<!--en:ef86f06a-->
As razões entre erros consecutivos são $1.53,1.69,1.82,1.90,1.95$: dobrar o número de passos chega cada vez mais perto de reduzir o erro pela metade. Mesmo a capitalização diária ainda fica mais de um terço de centavo abaixo de $e$ dólares.

<!--en:e1d340b7-->
Já encontramos esse limite lento antes. A capitalização matricial $(\mathbf I+t\mathbf A/n)^n$ da :numref:`sec_mdl-odes-solvers` já era o método de Euler antes mesmo de receber um nome: $n$ passos de tamanho $t/n$ ao longo de um campo linear. A expansão lá obtida, $(1+\lambda t/n)^n\approx e^{\lambda t}\bigl(1-\tfrac{(\lambda t)^2}{2n}\bigr)$, fornece o erro do dólar fazendo $\lambda t=1$: cerca de $e/(2n)=1.36\,h$. Um erro proporcional a $h$ é o que chamaremos de ordem um.

<!--en:82b26256-->
Para um campo geral $\mathbf f(\mathbf x,t)$, com tamanho de passo $h$ e grade $t_n = nh$ — onde $n$ daqui em diante conta os passos dados até o momento —, o método de **Euler explícito** é

<!--en:6aeaa37c-->
O método segue a seta no ponto atual pelo intervalo $h$ e volta a ler o campo em seguida. De modo equivalente, é a expansão de Taylor da solução verdadeira truncada após o termo linear, sendo o erro de um passo o primeiro termo descartado. Se $\|\ddot{\mathbf{x}}(t)\| \le M$ ao longo da solução, então

<!--en:bc4a5936-->
O resto $\mathbf r_n$ é o **erro local**: o que um único passo perde quando parte exatamente da solução verdadeira. O que queremos conhecer é o **erro global**, a distância até a solução verdadeira após todos os passos até um horizonte fixo $T$. Um erro local de ordem $h^2$ não produz um erro global de ordem $h^2$: chegar a $T$ exige $T/h$ passos, seus erros locais se acumulam, e cada passo pode amplificar o erro já cometido. Perde-se uma potência de $h$. A demonstração é curta, e sua estrutura importa mais do que sua constante.

<!--en:81759ae2-->
**Proposição (Euler converge com ordem 1).** *Seja $\mathbf{f}$ $L$-lipschitziana em $\mathbf{x}$, isto é, $\|\mathbf f(\mathbf x,t)-\mathbf f(\mathbf y,t)\|\le L\|\mathbf x-\mathbf y\|$ para todos $\mathbf x$, $\mathbf y$ e $t$, e suponha que a solução de $\dot{\mathbf x}=\mathbf f(\mathbf x,t)$ a partir de $\mathbf x(0)=\mathbf x_0$ satisfaça $\|\ddot{\mathbf{x}}(t)\| \le M$ em $[0, T]$. Então os iterados de Euler da :eqref:`eq_mdl-ode-euler-update` a partir da mesma partida obedecem a*

<!--en:b42bdd0e-->
**Demonstração.** Defina $\varepsilon_n = \|\mathbf{x}_n - \mathbf{x}(t_n)\|$ e subtraia a identidade de Taylor acima da atualização da :eqref:`eq_mdl-ode-euler-update`:

<!--en:d1761ff8-->
Cada passo multiplica o erro já existente por no máximo $1 + hL$ e acrescenta no máximo $Mh^2/2$. Desenrolar a recursão a partir de $\varepsilon_0 = 0$ soma uma progressão geométrica:

<!--en:9a66f6c6-->
usando $(1 + hL)^n \le e^{nhL} \le e^{LT}$. $\blacksquare$

<!--en:9273439c-->
Para $\dot x=x$ em $[0,1]$, temos $M=\max|\ddot x|=e$ e $L=1$, de modo que o limite fornece $\tfrac e2(e-1)h=2.3\,h$, contra o erro verdadeiro $1.36\,h$: a ordem correta, com uma constante pessimista. Essa mesma estrutura reaparece em todo solucionador: um erro local de ordem $h^{p+1}$ por passo torna-se um erro global de ordem $h^p$ após $T/h$ passos, inflado pelo fator $e^{LT}$ que mede o quanto a dinâmica amplifica erros passados. Um método com erro global de ordem $h^p$ tem **ordem** $p$; o método de Euler tem ordem $1$.

<!--en:019c23f2-->
O fator $e^{LT}$ é a parte grosseira da estimativa. A constante $L$ registra quão íngreme é o campo, mas não para que lado ele aponta; por isso, o limite não distingue um campo que afasta trajetórias de um que as aproxima. Na equação da tigela $\dot x=-50x$ em $[0,1]$, o fator vale $e^{50}\approx5\times10^{21}$, inútil para qualquer passo representável em um computador, embora passos pequenos acompanhem bem o decaimento. Um campo contrativo pede uma análise própria, à qual chegaremos logo após elevar a ordem.

<!--en:60d9f9de-->
## Métodos de Runge–Kutta

<!--en:276d4a4e-->
Euler compromete-se com a inclinação no início do passo enquanto a trajetória se afasta dela em curva. Os métodos de Runge–Kutta medem a inclinação em pontos internos ao passo e combinam essas medições. A :numref:`fig_mdl-dyn-solver-geometry` ilustra um passo de tamanho $h=1$ em $\dot x=x$ a partir de $x=1$.

<!--en:7a3f026f-->
![Um passo de tamanho $h=1$ em $\dot x=x$ a partir de $x=1$. (a) Euler segue a inclinação inicial e chega a $2$. (b) O método do ponto médio dá meio passo apenas para medir ali a inclinação, $1.5$, chegando a $2.5$. (c) O RK4 mede quatro inclinações — $1$, $1.5$, $1.75$ e $2.75$ —, calcula sua média com pesos $\tfrac16(1,2,2,1)$ e chega a $2.708$; o valor exato é $e=2.718$.](../img/mdl-dyn-solver-geometry.svg)

<!--en:30fba58b-->
### Ponto Médio, Heun e RK4

<!--en:3fb3d4fc-->
O aprimoramento mais simples, o **método do ponto médio**, dá meio passo de Euler apenas para medir a inclinação ali e, em seguida, executa o passo completo usando essa inclinação. Escrevendo $\mathbf f(\mathbf x)$ para um campo que independe explicitamente do tempo, temos $\mathbf{x}_{n+1} = \mathbf{x}_n + h\,\mathbf{f}\!\left(\mathbf{x}_n + \tfrac{h}{2}\mathbf{f}(\mathbf{x}_n)\right)$. Uma linha de Taylor em uma dimensão mostra por que isso ajuda:

<!--en:9ac2361f-->
A expansão verdadeira é $x(t+h) = x + h\dot{x} + \tfrac{h^2}{2}\ddot{x} + O(h^3)$ com $\ddot{x} = \tfrac{d}{dt} f(x(t)) = f' f$, de modo que o termo em $h^2$ agora sai exato em vez de ausente. O erro local cai para $O(h^3)$ e a ordem global sobe para $2$, ao custo de duas avaliações do campo por passo.

<!--en:e7c79286-->
O método do ponto médio gasta sua primeira avaliação em meio passo. O **método de Heun** dá um passo provisório completo de Euler e toma a média das inclinações nas duas extremidades do passo:

<!--en:da5f42f5-->
Se o método do ponto médio corresponde à regra do ponto médio para integrais, este corresponde à regra do trapézio. A mesma expansão de Taylor lhe confere a mesma ordem $2$, com as mesmas duas avaliações. Dos dois, o método de Heun é o que vale guardar na memória, pois muitos amostradores de difusão o utilizam (:numref:`sec_diffusion-samplers`).

<!--en:7943ba0a-->
Quatro medições de inclinação fornecem o método clássico de uso geral da computação científica, o **Runge–Kutta clássico (RK4)**, proposto por Kutta em 1901:

<!--en:e6175620-->
A atualização pondera quatro medições de inclinação, atribuindo peso duplo às duas avaliações no ponto médio. São exatamente os pesos da regra de Simpson, $\int_a^b g \approx \tfrac{b-a}{6}\bigl(g(a) + 4g(\tfrac{a+b}{2}) + g(b)\bigr)$, que integra polinômios cúbicos sem erro, com o peso central dividido entre duas medições.

<!--en:811dac54-->
### A Função de Estabilidade

<!--en:0f1418a3-->
Por que ordem $4$? Em um campo linear, um único cálculo responde. Considere a equação escalar $\dot y=\lambda y$, com $\lambda$ real ou complexo. Conhecida como *equação de teste*, ela representa todos os campos lineares simultaneamente: cada modo de $\dot{\mathbf x}=\mathbf A\mathbf x$ obedece a ela, sendo $\lambda$ um autovalor de $\mathbf A$ (:numref:`sec_mdl-odes-solvers`). Sua solução verdadeira multiplica-se pelo fator $e^{h\lambda}$ ao longo de um intervalo $h$. Cada método numérico multiplica $y$ por uma função fixa de $z=h\lambda$ por passo, permitindo compará-la diretamente com $e^z$.

<!--en:c529b63f-->
**Proposição (funções de estabilidade).** *Na equação de teste, com $z=h\lambda$, um passo de cada método multiplica $y$ por sua **função de estabilidade** $R(z)$:*

<!--en:e2bd3ed2-->
**Demonstração.** Para o RK4, as quatro medições valem $k_1=\lambda y$, $k_2=\lambda y(1+\tfrac z2)$, $k_3=\lambda y(1+\tfrac z2+\tfrac{z^2}4)$ e $k_4=\lambda y(1+z+\tfrac{z^2}2+\tfrac{z^3}4)$, cada uma obtida substituindo a anterior. A atualização resulta em $y+\tfrac z6\left(6+3z+z^2+\tfrac{z^3}4\right)y$, igual ao polinômio enunciado multiplicado por $y$. Para Euler, obtém-se $y+zy$. Para o método do ponto médio, $y+h\lambda(y+\tfrac z2y)$, e para Heun, $y+\tfrac z2(y+(1+z)y)$; ambos reduzem-se a $(1+z+\tfrac{z^2}2)y$. $\blacksquare$

<!--en:606372e4-->
Cada $R$ é o polinômio de Taylor do fator exato $e^z$ truncado na ordem do método. Para o RK4, $e^z-R_{\textrm{RK4}}(z)=z^5/120+O(z^6)$, de modo que nessa equação um passo erra por $O(h^5)$ e $T/h$ passos erram por $O(h^4)$. Para campos não lineares quatro vezes continuamente diferenciáveis e lipschitzianos em $\mathbf x$, um pareamento mais longo de Taylor confirma as mesmas ordens: ponto médio e Heun têm ordem $2$, e RK4 tem ordem $4$ :cite:`Hairer.Norsett.Wanner.1993`. Não demonstramos esse caso geral, pois expandir quatro avaliações aninhadas ocupa páginas e pouco acrescenta. A função de estabilidade é o conceito central a reter desta seção: quão de perto ela acompanha $e^z$ perto de $z=0$ define a precisão do método, e quão grande ela fica longe de zero decidirá quais passos são estáveis.

<!--en:f6b8e29a-->
### Ordem a Custo Igual

<!--en:4b9f8926-->
Resta medir empiricamente essas ordens e comparar os métodos com o mesmo número total de avaliações do campo. Em código, os dois extremos da família exigem apenas poucas linhas cada, para um campo `f` que não depende do tempo.

<!--en:565e2302-->
Em eixos log–log, $\textrm{error} \approx C h^p$ aparece como uma reta de inclinação $p$; logo, as inclinações medidas devem ser $1$ e $4$. Testamos isso na espiral $\dot{\mathbf x}=\mathbf A\mathbf x$ da :numref:`fig_mdl-dyn-ode-field`, cujos autovalores são $-0.5\pm\mathrm i$. Nela, um ponto perde comprimento à taxa $\tfrac12$ enquanto gira com velocidade angular unitária; partindo de $\mathbf x_0=(2,0)$, o estado exato em $T=2$ é $e^{-1}(2\cos 2,\,2\sin 2)=(-0.306,\,0.669)$, de comprimento $0.736$ (:numref:`sec_mdl-odes-solvers`).

<!--en:2a614077-->
Em um campo linear, conseguimos prever tanto as constantes quanto as inclinações. Na espiral, um passo de qualquer um dos solucionadores combina uma rotação com um reescalonamento, tal como o movimento exato. Um solucionador cujo fator erre por certa fração em cada modo errará, portanto, pela mesma fração do comprimento $0.736$ do ponto final verdadeiro. Para Euler, essa fração é a mesma obtida na capitalização composta, $|\lambda T|^2/(2n)$. Como aqui $|\lambda T|^2=5$, Euler deve errar por $2.5/n$ do comprimento final, isto é, por $1.84/n$.

<!--en:ada0ab01-->
Para o RK4, a fração decorre diretamente da função de estabilidade: um passo erra pela fração $|z|^5/120$, com $|z|=|\lambda T|/n=\sqrt5/n$, e os erros de $n$ passos se somam, resultando em $5^{5/2}/(120\,n^4)$ do comprimento final, ou $0.343/n^4$. A célula reduz o passo pela metade seis vezes seguidas, indo de $8$ até $512$ passos.

<!--en:182a4789-->
As inclinações ajustadas valem $1.04$ e $4.02$, ligeiramente acima de $1$ e $4$ porque o ajuste inclui passos grosseiros como $h=0.25$, nos quais os termos seguintes das expansões ainda pesam. Com $512$ passos, os erros são $3.6\times10^{-3}$ e $5.0\times10^{-12}$, exatamente o que preveem $1.84/n$ e $0.343/n^4$. As inclinações escondem o custo por passo, contudo: como o RK4 lê o campo quatro vezes por passo, uma comparação justa lhe concede um quarto do número de passos. Com as mesmas $512$ avaliações do campo — isto é, $128$ passos —, o RK4 atinge $1.3\times10^{-9}$, seis ordens de grandeza abaixo de Euler. Para igualar essa precisão, a lei $1.84/n$ de Euler exigiria mais de um bilhão de passos. De modo geral, um método de ordem $p$ precisa de um número de passos proporcional a $\varepsilon^{-1/p}$ para atingir erro $\varepsilon$.

<!--en:55edef41-->
Solucionadores práticos também ajustam o tamanho do passo ao longo do percurso. Um *par encaixado* como o de Dormand–Prince calcula soluções de ordens $4$ e $5$ a partir das mesmas avaliações do campo e usa sua diferença como estimativa do erro local :cite:`Dormand.Prince.1980`, encurtando o passo onde a estimativa é grande e alongando-o onde ela é pequena. O Exercício :exref:`ex_mdl-odes-solvers-adaptive-steps` constrói o controlador mais simples desse tipo.

<!--en:6207ca76-->
Todos esses métodos começam cada passo do zero, descartando as inclinações já medidas no passo anterior. Um método de *passos múltiplos* as reaproveita. O mais simples deles, o **método de Adams–Bashforth** de dois passos, lê o campo apenas uma vez por passo e extrapola a partir das duas últimas leituras:

<!--en:8f796d9e-->
O colchete equivale a $\mathbf f(\mathbf x_n)+\tfrac12[\mathbf f(\mathbf x_n)-\mathbf f(\mathbf x_{n-1})]$: a reta que passa pelas duas leituras prolongada por mais meio passo. Trata-se de uma estimativa da inclinação no meio do próximo passo — isto é, o método do ponto médio obtendo a inclinação central da memória em vez de pagar uma segunda avaliação: ordem $2$ pelo custo de Euler. Duas conveniências se perdem: o primeiro passo não tem predecessor e precisa ser dado por um método de passo único, e os pesos $\tfrac32$ e $-\tfrac12$ valem apenas para passos iguais, exigindo recálculo quando o passo muda. Quando cada avaliação corresponde a uma passagem por uma grande rede neural, a economia compensa folgadamente ambos os detalhes, e os amostradores de passos múltiplos da :numref:`sec_diffusion-samplers` apoiam-se exatamente nessa ideia.

<!--en:eaa695e8-->
## Rigidez e Métodos Implícitos

<!--en:eb60392d-->
A ordem mede quão preciso é um passo quando ele é pequeno. A estabilidade faz outra pergunta: se os erros acumulados ao longo de muitos passos desaparecem ou se multiplicam. Para Euler explícito e RK4, a resposta impõe um teto rígido ao tamanho do passo, por menor que seja a precisão exigida.

<!--en:ad8c863b-->
O menor sistema que expõe o problema tem dois modos desacoplados, $\dot{\mathbf x}=\mathrm{diag}(-50,-1)\,\mathbf x$ partindo de $(1,1)$ até $T=1$. Nesse instante, o modo rápido já decaiu para $e^{-50}\approx10^{-22}$, enquanto o lento vale $e^{-1}=0.368$. Após $t\approx0.1$, resta apenas o modo lento, que passos de tamanho $h=0.1$ acompanhariam com folga. Entretanto, a coordenada rápida obedece à equação $\dot x=-50x$ da abertura, e Euler a multiplica por $1-50h$ em cada passo enquanto durar a integração. Um sistema é **rígido** (stiff) quando certos autovalores da jacobiana têm parte real negativa muito grande em comparação com a escala temporal em que varia a solução de interesse: um modo há muito extinto continua ditando o tamanho do passo.

<!--en:10b3cea0-->
Quais passos são permitidos? A função de estabilidade responde. Na equação de teste $\dot y=\lambda y$, cuja solução decai se, e somente se, $\operatorname{Re}\lambda<0$, um método transforma $y_0$ em $R(z)^ny_0$ após $n$ passos. O modo calculado decai, portanto, se, e somente se, $|R(z)|<1$. Para o Euler explícito, isso significa $|1+z|<1$ e, para $\lambda<0$ real, equivale a $-2<h\lambda<0$, ou seja,

<!--en:05b129df-->
Na tigela da abertura, $2/|\lambda|=2/50=0.04$ é justamente a taxa de aprendizado acima da qual os iterados explodiam.

<!--en:e55b4c44-->
Abaixo desse limite, ganhamos também o que faltava ao limite de erro de Euler: uma análise específica para campos contrativos. Cada passo passa a multiplicar o erro já acumulado por $|1+h\lambda|<1$, onde a demonstração geral só conseguia limitá-lo por $1+hL$. Para $h\le1/|\lambda|$, a soma geométrica daquela demonstração permanece abaixo de $1/(h|\lambda|)$, reduzindo o limite a $Mh/(2|\lambda|)$: o limite antigo sem o fator exponencial. Na equação da tigela a partir de $x_0=1$, em que $M=2500$, isso dá $25\,h$, a menos de um fator três do erro verdadeiro.

<!--en:19b1ec62-->
### Euler Implícito

<!--en:31d5282a-->
Encurtar o passo é uma saída. A outra parece estranha à primeira vista: dar o passo de Euler usando a inclinação medida no *final* do passo,

<!--en:06eda6da-->
Esse é o método de **Euler implícito**. A incógnita $\mathbf x_{n+1}$ aparece dos dois lados da igualdade — um inconveniente que adiamos até ver o que o método conquista.

<!--en:1b9fb10a-->
**Proposição (o Euler implícito é estável para qualquer passo).** *Na equação de teste com $\operatorname{Re}\lambda<0$, o Euler implícito possui função de estabilidade $R(z)=1/(1-z)$, satisfazendo $|R(z)|<1$ para todo passo $h>0$.*

<!--en:a485a3d3-->
**Demonstração.** Um passo escreve-se $y_{n+1}=y_n+h\lambda y_{n+1}$; logo, $y_{n+1}=y_n/(1-z)$, e $|1-z|\ge\operatorname{Re}(1-z)=1-\operatorname{Re}z>1$ sempre que $\operatorname{Re}z<0$. $\blacksquare$

<!--en:37d55f17-->
A razão geométrica dispensa álgebra. O Euler explícito extrapola com a inclinação do ponto onde está; em um modo muito íngreme, manter essa inclinação durante um passo longo o arremessa muito além do zero. Já o Euler implícito procura o ponto cuja própria inclinação aponta de volta para onde estamos: como um ponto que já quase decaiu tem inclinação quase nula, nenhum passo, por maior que seja, consegue ultrapassar o equilíbrio.

<!--en:6a77b7b3-->
Passemos agora ao inconveniente: como o campo é avaliado em um ponto ainda desconhecido, cada passo exige resolver uma equação — um sistema linear quando o campo é linear, ou algumas iterações de Newton caso contrário (Exercício :exref:`ex_mdl-odes-solvers-stiff-newton`). Métodos desse tipo são chamados de *implícitos*; Euler explícito e RK4, que calculam o novo estado por uma fórmula direta, são *explícitos*. Pagar a resolução de um passo implícito compensa quando é a estabilidade, e não a precisão, que limitaria o passo de um método explícito.

<!--en:dfc130dd-->
Executamos agora ambos os métodos no sistema de dois modos em cinco tamanhos de passo, resolvendo um sistema linear por passo no Euler implícito. Você já pode prever a primeira linha: em $h=0.1$, o Euler explícito multiplica a coordenada rápida por $1-5=-4$ dez vezes seguidas.

<!--en:1efc0272-->
Em $h=0.1$, ambos os métodos colocam o modo lento a cerca de $5\%$ do valor verdadeiro ($0.349$ e $0.386$ contra $0.368$), precisão suficiente para muitas aplicações. Ainda assim, o Euler explícito retorna $4^{10}\approx10^6$ na componente rápida, cujo valor exato é $10^{-22}$. Em $h=0.05$, seu fator é o $-1.5$ da abertura, aplicado vinte vezes. Em $h=0.04$, o fator vale $-1$, fazendo a componente rápida alternar de sinal indefinidamente sem jamais encolher. (O zero na linha $h=0.02$ é exato: ali $1-50h=0$, eliminando o modo rápido em um único passo.) O Euler explícito exige $h<0.04$, passo no qual seu modo lento já tem erro próximo de $2\%$: pedimos $5\%$ de precisão, e a estabilidade nos obrigou a pagar por $2\%$.

<!--en:ae40c71a-->
O Euler implícito permanece estável em todos os tamanhos de passo. Seu erro no modo lento continua sendo o erro $O(h)$ de um método de primeira ordem: estabilidade não traz precisão de graça.

<!--en:fded8e25-->
### Regiões de Estabilidade

<!--en:c5efb513-->
O Euler explícito tem teto de passo e o Euler implícito não tem. Onde se situam os demais métodos? Um gráfico do plano complexo $z$ mostra todos de uma só vez. A **região de estabilidade** de um método é o conjunto $\{z:|R(z)|<1\}$ no qual sua atualização decai. Um método é **A-estável** se sua região contém todo o semiplano esquerdo aberto $\operatorname{Re}z<0$: ele faz decair todo modo decrescente, qualquer que seja o tamanho do passo :cite:`Dahlquist.1963`. O Euler implícito é A-estável, pois sua região abrange todo o exterior do disco unitário fechado centrado em $+1$.

<!--en:a0efdaf4-->
A :numref:`fig_mdl-dyn-stability-regions` assinala nossos exemplos. O passo $h=0.05$ da abertura em $\dot x=-50x$ corresponde ao ponto $z=-2.5$, fora do disco de Euler, enquanto $h=0.01$ corresponde a $z=-0.5$, dentro dele. Na espiral, com $\lambda=-0.5\pm\mathrm i$, temos $|1+z|^2=(1-h/2)^2+h^2$, menor que $1$ se, e somente se, $h<0.8$; em $h=0.8$, os dois pontos $-0.4\pm0.8\,\mathrm i$ caem exatamente sobre a circunferência. Uma rotação pura coloca $z$ sobre o eixo imaginário, que toca o disco de Euler apenas na origem; por isso, o Euler explícito amplifica oscilações não amortecidas para qualquer tamanho de passo positivo (Exercícios :exref:`ex_mdl-odes-solvers-rotating-modes` e :exref:`ex_mdl-odes-solvers-symplectic-euler`). O fator exato $e^{z}$ da :numref:`subsec_mdl-ode-driven-linear` tem módulo menor que um em todo o semiplano esquerdo — comportamento que o Euler implícito imita e o Euler explícito não consegue reproduzir.

<!--en:88e11a72-->
![Regiões de estabilidade no plano complexo de $z = h\lambda$ para a equação de teste $\dot{y} = \lambda y$; um modo decrescente situa-se no semiplano esquerdo. O Euler explícito decai apenas dentro do disco $\lvert 1 + z \rvert < 1$, cujo corte real é $-2 < h\lambda < 0$; o RK4 o amplia para uma região lobada que alcança $\approx -2.79$ no eixo real; o Euler implícito é estável em toda parte exceto no disco centrado em $+1$, cobrindo em particular todo o semiplano esquerdo, o que caracteriza a A-estabilidade. Os pontos marcados indicam o passo $h=0.05$ da abertura, o passo $h=0.01$ e a espiral em $h=0.8$, sobre a borda do disco de Euler.](../img/mdl-dyn-stability-regions.svg)

<!--en:16211bed-->
Nenhum método explícito de Runge–Kutta é A-estável, por mais estágios que possua: sua função $R$ é um polinômio (Exercício :exref:`ex_mdl-odes-solvers-rotating-modes`), e todo polinômio não constante cresce ilimitadamente quando $z$ avança pelo semieixo real negativo. Elevar a ordem não cura, portanto, a rigidez. A região do RK4 termina no eixo real em $z=-2.79$, a raiz negativa de $R_{\textrm{RK4}}(z)=1$. Na equação da tigela, ele permite $h<2.79/50=0.056$ onde Euler permite $0.04$, lendo o campo quatro vezes por passo. É por isso que métodos implícitos são reservados a campos rígidos, enquanto métodos explícitos permanecem o padrão em todos os demais casos. O campo rígido que você encontrará com mais frequência neste livro é o gradiente de uma perda cuja curvatura é grande em algumas direções e pequena em outras.

<!--en:cfd6ef4d-->
## A Descida de Gradiente como Solucionador

<!--en:b47892d7-->
A abertura tratou uma única coordenada. Com várias coordenadas, o mesmo fator aparece uma vez para cada autovalor da hessiana. Descer continuamente uma superfície de perda $\mathcal L$, seguindo sempre o negativo do gradiente, define o **fluxo de gradiente**

<!--en:9553715e-->
um campo que se anula nos pontos críticos de $\mathcal L$ e ao longo de cujas trajetórias a perda só pode cair: $\tfrac{d}{dt}\mathcal L(\mathbf{x}(t)) = \nabla \mathcal L^\top \dot{\mathbf{x}} = -\|\nabla \mathcal L\|^2 \le 0$. A descida de gradiente com taxa de aprendizado $\eta$, $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\, \nabla \mathcal L(\mathbf{x}_k)$, é exatamente o Euler explícito da :eqref:`eq_mdl-ode-euler-update` aplicado a esse fluxo com $h = \eta$.

<!--en:851035c2-->
A :numref:`sec_mdl-gradient-based-optimization` deduz o teto da taxa de aprendizado $\eta<2/\lambda_{\max}(\mathbf H)$ em uma função quadrática com hessiana $\mathbf H$ e analisa a velocidade de convergência abaixo dele. Não repetiremos o estudo da velocidade; deduzimos apenas o teto mais uma vez, em três implicações diretas, pois o caminho até ele é justamente o que a visão por solucionadores acrescenta. Escreva $\boldsymbol\delta=\mathbf x-\mathbf x^\star$ para o deslocamento em relação a um mínimo $\mathbf x^\star$ com hessiana $\mathbf H$. Perto do mínimo, o fluxo se lineariza e cada autovalor $\lambda_i$ de $\mathbf H$ torna-se um modo decrescente com taxa $-\lambda_i$, uma cópia da equação de teste:

<!--en:f96333d6-->
O teto da taxa de aprendizado coincide, portanto, com a fronteira do disco de estabilidade de Euler, atingida pelo modo mais íngreme em $z=-\eta\lambda_{\max}=-2$. A primeira seta mantém a hessiana fixa, de modo que o teto vale literalmente para uma quadrática. Em uma rede neural, a hessiana se move durante o treinamento, e uma execução acima desse teto muitas vezes não explode: seu maior autovalor recua em direção a $2/\eta$, e a perda continua caindo no longo prazo, embora não a cada passo (:numref:`subsec_mdl-edge-of-stability`).

<!--en:71f04f56-->
Se essa leitura está correta, o teto vem do método de Euler, e outro solucionador deve apresentar outro teto. Testemos essa previsão no vale em que a :numref:`sec_mdl-gradient-based-optimization` varre a taxa de aprendizado, $\mathcal L(\mathbf x)=\tfrac12\mathbf x^\top\mathbf H\mathbf x$ com $\mathbf H=\mathrm{diag}(10,1)$ (lá a coordenada plana vem listada primeiro). Seu fluxo de gradiente $\dot{\mathbf x}=-\mathbf H\mathbf x$ possui um modo íngreme com taxa $-10$ e um modo plano com taxa $-1$. Partindo de $(1,1)$, executamos $100$ passos de tamanho $\eta$ com três solucionadores. O Euler explícito é a própria descida de gradiente, com teto em $2/10=0.2$. O RK4 avalia o gradiente quatro vezes por passo e, como sua região de estabilidade alcança $-2.79$ no eixo real (:numref:`fig_mdl-dyn-stability-regions`), seu teto deve ser $0.279$. O Euler implícito, $\mathbf x_{k+1}=(\mathbf I+\eta\mathbf H)^{-1}\mathbf x_k$, não deve ter teto algum. Para cada execução, a célula imprime os fatores pelos quais um passo multiplica os dois modos, $R(-10\eta)$ e $R(-\eta)$, bem como o comprimento do iterado após os $100$ passos; os fatores são medidos aplicando-se um passo à matriz identidade.

<!--en:fc2b09ff-->
Cada solucionador exibe seu próprio teto, exatamente onde termina sua região de estabilidade. O Euler explícito converge em $\eta=0.19$, com fator íngreme $-0.9$, e diverge em $\eta=0.21$, com $-1.1$. O RK4 ainda converge em $\eta=0.27$ e diverge em $0.29$. Já o Euler implícito converge tanto em $\eta=0.25$, acima do teto da descida de gradiente, quanto em $\eta=25$, muito acima de ambos, onde seus fatores valem $0.004$ e $0.038$ e cem passos não deixam nada mensurável do iterado. A abertura perguntou onde estava o problema, se não estava na perda. A resposta é que o teto é um quociente: a perda fornece o denominador, $\lambda_{\max}$, e o solucionador fornece o numerador — $2$ para o Euler explícito e $2.79$ para o RK4. O Euler implícito simplesmente não tem teto.

<!--en:ff23c38a-->
Devemos então treinar redes com RK4? Não. Seu teto é apenas $1.4$ vez maior e cada passo exige quatro gradientes, de modo que cada avaliação de gradiente avança o fluxo em no máximo $0.07$, contra $0.2$ na descida de gradiente. Os gradientes extras servem para seguir mais fielmente a trajetória contínua do fluxo de gradiente, mas um otimizador não tem interesse algum no caminho percorrido: importa-lhe apenas onde o caminho termina. Desviar-se da trajetória tampouco é mero defeito: até segunda ordem em $\eta$, os iterados da descida de gradiente seguem exatamente o fluxo de uma perda modificada que penaliza gradientes grandes, fazendo o erro de truncamento de Euler atuar como regularizador implícito (Exercício :exref:`ex_mdl-odes-solvers-implicit-gradient-regularization`).

<!--en:07317821-->
Os dois métodos também falham de maneiras distintas. O fator íngreme de Euler sai da faixa estável passando por $-1$, fazendo o iterado saltar de um lado para o outro do fundo do vale e cair cada vez mais alto. Já o fator do RK4 é positivo em todo o eixo real e sai passando por $+1$: em $\eta=0.29$, vale $1.187$, e o iterado caminha para longe do mínimo pelo mesmo lado, sem nunca trocar de sinal. O zigue-zague clássico pertence, portanto, ao método de Euler. O momentum, remédio habitual contra ele, resolve outra equação diferencial: a bola pesada de Polyak discretiza $m\ddot{\mathbf x}+c\dot{\mathbf x}=-\nabla\mathcal L(\mathbf x)$, o movimento de uma esfera com massa e atrito :cite:`Polyak.1964` (Exercício :exref:`ex_mdl-odes-solvers-heavy-ball-ode`).

<!--en:59ac732b-->
O Euler implícito só melhora à medida que o passo cresce, pois seus fatores $1/(1+\eta\lambda_i)$ encolhem. O entrave está no custo de resolver o passo. A equação $\mathbf x_{k+1}=\mathbf x_k-\eta\nabla\mathcal L(\mathbf x_{k+1})$ afirma que o gradiente de $\mathcal L(\mathbf x)+\tfrac1{2\eta}\|\mathbf x-\mathbf x_k\|^2$ se anula em $\mathbf x_{k+1}$, o que, para uma perda convexa, coincide com o passo proximal $\mathrm{prox}_{\eta\mathcal L}(\mathbf x_k)$ da :numref:`subsec_mdl-proximal-operators` aplicado à própria perda. Na nossa quadrática, isso custa apenas um sistema linear; em uma rede neural, torna-se um problema completo de otimização a cada passo — e, para $\eta$ grande, praticamente o mesmo problema que queríamos resolver de início.

<!--en:326727c5-->
Esse vale nada mais é do que o sistema rígido da :numref:`sec_mdl-stiffness-implicit` em versão mais branda, com taxas $10$ e $1$ no lugar de $50$ e $1$, e $\eta$ no lugar de $h$. Para qualquer $\eta<0.2$, o fator plano $1-\eta$ da descida de gradiente permanece acima de $0.8$ (a tabela imprime $0.81$ em $\eta=0.19$), de modo que a direção plana perde menos de um quinto de seu comprimento por passo, por melhor que vá a direção íngreme. Em geral, ela perde menos do que a fração $2\lambda_{\min}/\lambda_{\max}$, igual a um quinhentos avos quando o número de condicionamento é $1000$. A estabilidade fixa $\eta$ por meio de $\lambda_{\max}$, e $\lambda_{\min}$ dita então a velocidade: o número de condicionamento da hessiana é exatamente a rigidez do fluxo de gradiente. Em uma quadrática, uma taxa de aprendizado divergente é uma instabilidade do solucionador.

<!--en:6a75e3de-->
Conhecíamos os autovalores de todos os campos desta seção antes mesmo do primeiro passo, porque nós mesmos escrevemos cada campo. Quando o campo é uma rede neural, não existe lista prévia de autovalores. A :numref:`sec_mdl-neural-odes-cnf` adota um campo aprendido como o próprio modelo, substituindo camadas por passos do solucionador, e investiga como treinar tal modelo e como ele transforma uma densidade de probabilidade.

<!--en:30ac03ff-->
## Resumo

<!--en:3d6884e8-->
Um solucionador numérico substitui uma trajetória contínua por passos discretos, sendo avaliado por duas propriedades. Sua ordem $p$ indica quão rápido o erro diminui com o passo: um erro local $O(h^{p+1})$ acumula-se em um erro global $O(h^p)$, com $p=1$ para Euler e $p=4$ para RK4. Sua região de estabilidade indica quais passos não explodem: o Euler explícito exige $|1+h\lambda|<1$, o Euler implícito é estável em todo o semiplano esquerdo resolvendo uma equação a cada passo, e um sistema é rígido quando um modo rápido há muito decaído continua limitando o passo. Em um campo linear, ambas as propriedades leem-se diretamente na função de estabilidade $R(h\lambda)$, o fator pelo qual um passo multiplica cada modo. A descida de gradiente é o Euler explícito aplicado a $\dot{\mathbf x}=-\nabla\mathcal L$, de modo que seu teto $\eta<2/\lambda_{\max}(\mathbf H)$ corresponde à borda da região de Euler, e o mau condicionamento equivale à rigidez.

<!--en:2294243a-->
## Exercícios

<!--en:34455f45-->
1. [code] **Tamanho de passo adaptativo.** ● Um par encaixado estima o erro local comparando dois métodos de ordens distintas. O par mais simples utiliza os estágios $\mathbf{k}_1 = \mathbf{f}(\mathbf{x})$ e $\mathbf{k}_2 = \mathbf{f}(\mathbf{x} + h\mathbf{k}_1)$ do método de Heun: o valor de Euler $\mathbf{x} + h\mathbf{k}_1$ e o valor de Heun $\mathbf{x} + \tfrac{h}{2}(\mathbf{k}_1 + \mathbf{k}_2)$ diferem por $\Delta = \tfrac{h}{2}\|\mathbf{k}_2 - \mathbf{k}_1\|$. Um controlador aceita o passo, mantendo o valor de Heun, quando $\Delta \le \texttt{tol}$ e, aceitando ou rejeitando, prossegue com o tamanho de passo

   $$
   h \leftarrow h \min\!\Big(2,\ \max\!\big(0.2,\ 0.9\sqrt{\texttt{tol}/\Delta}\,\big)\Big).
   $$

    1. Qual ordem do erro local o expoente $1/2$ pressupõe?
    1. Implemente o controlador, partindo de $h = 0.1$ e encurtando o último passo para terminar exatamente em $T$. Integre o campo espiral `f` de `x0` até $T = 2$ para $\texttt{tol} = 10^{-2}, 10^{-3}, \ldots, 10^{-6}$. Conte as avaliações do campo, incluindo as de passos rejeitados, e compare o erro com o ponto final exato `x_true`. Como o número de avaliações escala com $\texttt{tol}$?
    1. Integre o campo de `A_stiff` de $(1, 1)$ até $T = 10$ com $\texttt{tol} = 10^{-3}$ e trace os tamanhos de passo aceitos em função do tempo. Em qual patamar eles se estabilizam depois que o modo rápido decai? Explique esse valor usando a função de estabilidade de Heun $1 + z + z^2/2$ da :eqref:`eq_mdl-ode-stability-function`.
   :exlabel:`ex_mdl-odes-solvers-adaptive-steps`

<!--en:2313d4b8-->
1. **Modos rotacionais.** ● O exemplo rígido tinha autovalores reais. Um autovalor complexo $\lambda$ entra por meio de $z = h\lambda$, a coordenada da :numref:`fig_mdl-dyn-stability-regions`, e sua parte imaginária pode decidir se um passo é estável.
    1. Para o campo em espiral da :numref:`fig_mdl-dyn-ode-field`, com autovalores $-0.5 \pm \mathrm i$, o texto mostrou que o Euler explícito decai quando $h < 0.8$. Encontre o maior passo estável correspondente para o método de Heun a partir de sua função de estabilidade na :eqref:`eq_mdl-ode-stability-function` (a condição é uma equação cúbica em $h$; resolva-a numericamente), e também para o RK4. Sabendo que Heun lê o campo duas vezes por passo e o RK4 quatro vezes, qual dos três métodos avança mais tempo por avaliação do campo sem crescer?
    1. Para o campo puramente rotacional $\dot{\mathbf{x}} = \left(\begin{smallmatrix}0&-b\\b&0\end{smallmatrix}\right)\mathbf{x}$, mostre que o Euler explícito multiplica $\|\mathbf{x}\|$ por $\sqrt{1 + h^2 b^2}$ a cada passo e que o Euler implícito o divide pelo mesmo fator. Por qual fator cada método altera $\|\mathbf{x}\|$ ao longo de uma volta completa, isto é, $2\pi/(hb)$ passos, quando $hb = 0.1$?
    1. A função de estabilidade do RK4 é a última fórmula da :eqref:`eq_mdl-ode-stability-function`, e o quadrado de seu módulo sobre o eixo imaginário governa rotações puras. Mostre que $|R(\mathrm iy)|^2 = 1 - y^6/72 + y^8/576$ para $y$ real e determine a faixa de $hb$ na qual o RK4 não amplifica a rotação.
    1. Um método explícito de Runge–Kutta com $s$ estágios calcula $\mathbf{k}_i = \mathbf{f}\big(\mathbf{x}_n + h\sum_{j<i} a_{ij}\mathbf{k}_j\big)$ para $i = 1, \ldots, s$ e $\mathbf{x}_{n+1} = \mathbf{x}_n + h\sum_{i} b_i\mathbf{k}_i$, tal como faz o RK4 na :eqref:`eq_mdl-ode-rk4-update`. Mostre que sua função de estabilidade é um polinômio em $z$ de grau no máximo $s$. Por que isso impede qualquer método explícito de ser A-estável?
   :exlabel:`ex_mdl-odes-solvers-rotating-modes`

<!--en:26e4fb3e-->
1. [code] **Passos implícitos em um campo não linear rígido.** ● O sistema rígido do texto é linear e diagonal, de modo que cada passo de Euler implícito resumia-se a um sistema linear. Considere, em vez disso, o pêndulo amortecido $\dot\phi=\omega$, $\dot\omega=-\sin\phi-c\,\omega$ da :numref:`subsec_mdl-ode-linearization` com amortecimento forte $c=50$, de $(\phi,\omega)=(1,0)$ até $T=2$.
    1. Calcule os autovalores de sua jacobiana $\mathbf J(\phi,\omega)=\left(\begin{smallmatrix}0&1\\-\cos\phi&-c\end{smallmatrix}\right)$ no ponto mais baixo, $(0,0)$, bem como os limites de tamanho de passo que eles implicam para o Euler explícito e o RK4.
    1. Mostre que, passado o transiente rápido, o movimento satisfaz aproximadamente $\dot\phi=-\sin\phi/c$, e calcule $\phi(2)$ a partir dessa equação unidimensional.
    1. Um passo de Euler implícito resolve $\mathbf g(\mathbf y)=\mathbf y-\mathbf x_n-h\mathbf f(\mathbf y)=\mathbf 0$ para $\mathbf y=\mathbf x_{n+1}$. Escreva a iteração de Newton $\mathbf y\leftarrow\mathbf y-(\mathbf I-h\mathbf J(\mathbf y))^{-1}\mathbf g(\mathbf y)$ correspondente e implemente o Euler implícito com três iterações de Newton por passo, iniciadas em $\mathbf x_n$.
    1. Execute o Euler explícito, o RK4 e o Euler implícito com $n=20$, $33$, $36$ e $100$ passos iguais ($h=0.1$, $0.061$, $0.056$ e $0.02$), comparando-os com uma referência calculada por `rk4` com $2^{16}$ passos. Quais execuções explodem, e os limites do item (a) as preveem? Em seguida, encontre para cada método o menor $n$ com erro final abaixo de $10^{-4}$, contando as avaliações do campo e da jacobiana necessárias. Para qual método a precisão define $n$, e para qual método é a estabilidade?
   :exlabel:`ex_mdl-odes-solvers-stiff-newton`

<!--en:b151aa68-->
1. [code] **Euler simplético e decomposição de operadores.** ● O oscilador harmônico $\dot q=p$, $\dot p=-q$ conserva $q^2+p^2$. O Euler explícito espirala para fora de suas órbitas circulares e o Euler implícito espirala para dentro. A atualização do *Euler simplético* avança $q$ usando o $p$ antigo e, em seguida, avança $p$ usando o novo $q$: $q_{n+1}=q_n+hp_n$, $p_{n+1}=p_n-hq_{n+1}$.
    1. Escreva a atualização como uma matriz $\mathbf S_h$ atuando sobre $(q,p)$ e mostre que $\det\mathbf S_h=1$ para todo $h$, preservando área exatamente como faz o fluxo contínuo, enquanto a matriz do Euler explícito tem determinante $1+h^2$.
    1. Mostre que os autovalores de $\mathbf S_h$ são distintos e pertencem ao círculo unitário se, e somente se, $0<h<2$. O que ocorre em $h=2$ e para $h>2$?
    1. Mostre que a forma quadrática $q^2+p^2+hqp$ é conservada exatamente pela atualização. Qual é a forma geométrica de sua curva de nível passando por $(1,0)$, e a que distância máxima da origem pode chegar a órbita calculada para $h=0.5$ e para $h=1$? (Dica: os semieixos da forma quadrática têm comprimentos na razão $\sqrt{(2+h)/(2-h)}$.)
    1. Integre de $(1,0)$ até $T=200$ com Euler explícito, Euler implícito e Euler simplético para $h=0.1$ e $h=1$, reportando o maior e o menor valor de $\|(q,p)\|$ ao longo de cada execução.
    1. A atualização equivale ao fluxo exato de $\dot q=p$ com $p$ congelado durante o tempo $h$, seguido pelo fluxo exato de $\dot p=-q$ com $q$ congelado. Escreva os dois geradores $\mathbf P$ e $\mathbf Q$, cuja soma é a matriz do oscilador, calcule $e^{h\mathbf P}$, $e^{h\mathbf Q}$ e $e^{h(\mathbf P+\mathbf Q)}$, e mostre que $e^{h\mathbf Q}e^{h\mathbf P}=\mathbf S_h$ difere de $e^{h(\mathbf P+\mathbf Q)}$ por termos de ordem $h^2$. Na forma fechada da espiral na :numref:`sec_mdl-odes-solvers`, a exponencial da soma separava-se sem erro algum; qual propriedade usada lá deixa de valer aqui? A decomposição simétrica $e^{h\mathbf Q/2}e^{h\mathbf P}e^{h\mathbf Q/2}$ é o integrador *leapfrog* do Monte Carlo hamiltoniano :cite:`Neal.2011`; qual é sua ordem?
   :exlabel:`ex_mdl-odes-solvers-symplectic-euler`

<!--en:2302f9cb-->
1. [code] **Regularização implícita do gradiente.** ●● A descida de gradiente é o Euler explícito aplicado ao fluxo de gradiente (:numref:`sec_mdl-gd-as-solver`), de modo que cada passo se afasta do fluxo de $\mathcal L$ por $O(\eta^2)$. A análise regressiva de erro procura um campo modificado $\tilde{\mathbf{f}} = \mathbf{f} + \eta\mathbf{f}_1$ cujo fluxo exato em tempo $\eta$ coincida com um passo de Euler até $O(\eta^3)$. :citet:`Barrett.Dherin.2021` mostram que, para a descida de gradiente, esse campo modificado continua sendo um campo gradiente, associado à perda modificada

   $$
   \tilde{\mathcal L}(\mathbf{x}) = \mathcal L(\mathbf{x}) + \frac{\eta}{4}\|\nabla \mathcal L(\mathbf{x})\|^2 .
   $$

    1. Expanda o fluxo exato de $\tilde{\mathbf{f}}$ ao longo do intervalo $\eta$ até segunda ordem e mostre que $\mathbf{f}_1 = -\tfrac12(\partial\mathbf{f}/\partial\mathbf{x})\,\mathbf{f}$. Deduza $\tilde{\mathcal L}$ para $\mathbf{f} = -\nabla \mathcal L$. Quais regiões do espaço de parâmetros o termo adicional penaliza?
    1. Para $\mathcal L(x) = \tfrac{\lambda}{2}x^2$ com $0 < \eta\lambda < 1$, mostre que os iterados da descida de gradiente caem exatamente sobre o fluxo de gradiente de $\tfrac{\tilde{\lambda}}{2}x^2$ com $\tilde{\lambda} = -\log(1 - \eta\lambda)/\eta$. Expanda $\tilde{\lambda}$ em potências de $\eta$ e compare com a curvatura de $\tilde{\mathcal L}$.
    1. Nessa mesma quadrática, a descida de gradiente ainda converge para $1 < \eta\lambda < 2$, mas com iterados que alternam de sinal. Como trajetórias de um campo escalar autônomo lipschitziano não podem se cruzar, o mapa em tempo $\eta$ de qualquer campo desse tipo preserva a ordem; conclua que nenhum campo escalar autônomo passa pelos iterados nos instantes $k\eta$. Para uma quadrática com hessiana $\mathbf H$ em $d$ dimensões, mostre que, para todo ponto inicial com componente não nula ao longo do autovetor principal, os iterados não pertencem ao fluxo de nenhum campo gradiente linear $-\nabla\big(\tfrac12\mathbf{x}^\top\tilde{\mathbf H}\mathbf{x}\big)$ assim que $\eta \ge 1/\lambda_{\max}(\mathbf H)$.
    1. Para $\mathcal L(x) = x^4/4 + x^2/2$ e $x_0 = 1.5$, execute a descida de gradiente até $T = 1$ com $\eta = 0.1, 0.05, 0.025, 0.0125$. Calcule os fluxos de gradiente de $\mathcal L$ e de $\tilde{\mathcal L}$ até $T = 1$ usando `rk4` com muitos passos, avaliando o segundo separadamente para cada $\eta$. Ajuste em escala log–log as inclinações dos dois erros finais da descida de gradiente em função de $\eta$.
   :exlabel:`ex_mdl-odes-solvers-implicit-gradient-regularization`

<!--en:de4ebfaa-->
1. **A bola pesada como EDO discretizada.** ● O momentum de bola pesada $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\nabla \mathcal L(\mathbf{x}_k) + \beta(\mathbf{x}_k - \mathbf{x}_{k-1})$ discretiza a equação $m\ddot{\mathbf{x}} + c\dot{\mathbf{x}} = -\nabla \mathcal L(\mathbf{x})$ de uma esfera com massa $m$ e atrito $c$.
    1. Substitua $\ddot{\mathbf{x}}(t_k)$ pela diferença central $(\mathbf{x}_{k+1} - 2\mathbf{x}_k + \mathbf{x}_{k-1})/h^2$ e $\dot{\mathbf{x}}(t_k)$ pela diferença regressiva $(\mathbf{x}_k - \mathbf{x}_{k-1})/h$. Mostre que o resultado é exatamente a atualização da bola pesada e expresse $\eta$ e $\beta$ em função de $m$, $c$ e $h$.
    1. Para $\mathcal L(x) = \tfrac{\lambda}{2}x^2$, a EDO descreve um oscilador amortecido, criticamente amortecido em $c = 2\sqrt{m\lambda}$. Expresse essa condição em termos de $\eta$, $\beta$ e $\lambda$. A recorrência discreta da bola pesada é criticamente amortecida quando seu polinômio característico $z^2 - (1 + \beta - \eta\lambda)z + \beta$ possui raiz dupla; encontre o $\beta$ correspondente e compare as duas condições para $\eta\lambda$ pequeno.
    1. Nessa quadrática, a recorrência da bola pesada converge se, e somente se, $0 < \eta\lambda < 2(1 + \beta)$ para $0 \le \beta < 1$ (o Exercício :exref:`ex_mdl-gradient-based-optimization-edge-of-stability-momentum`a da :numref:`sec_mdl-gradient-based-optimization` pede a demonstração). Traduza essa condição para $h$, $m$, $c$ e $\lambda$. A EDO contínua decai para todo $\lambda > 0$, mas sua discretização não: qual é o maior passo estável $h$ no limite $c \to 0$, em termos da frequência angular $\sqrt{\lambda/m}$ do oscilador? Qual autovalor da hessiana de uma quadrática mal condicionada determina esse limite de passo?
   :exlabel:`ex_mdl-odes-solvers-heavy-ball-ode`

<!--en:c211ac20-->
[Discussões](https://d2l.discourse.group/t/36897)

<!--en:bbb83c9e-->
Solucionadores Numéricos de EDOs: Precisão, Rigidez e Otimização<br>**Euler e Runge–Kutta · erro local vs. global · função de estabilidade R(z) · rigidez e A-estabilidade · descida de gradiente**

<!--en:ba7c2bbb-->
::: {.slide title="Por Que a Descida de Gradiente Explode em uma Simples Tigela"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:7ea217b6-->
Quando um treinamento diverge sob uma taxa de aprendizado $\eta$ elevada, é tentador culpar uma superfície de perda patológica. Ainda assim, a divergência ocorre já na parábola convexa mais simples $\mathcal{L}(x) = 25x^2$:

<!--en:0d986400-->
- **Descida de gradiente como método de Euler:** a atualização $x_{k+1} = x_k - \eta \cdot 50x_k = (1 - 50\eta)x_k$ é um passo de Euler explícito de tamanho $h = \eta$ na EDO do fluxo de gradiente $\dot{x} = -50x$.

<!--en:908210d3-->
- **Fluxo exato vs. passos discretos:** a trajetória contínua verdadeira $x(t) = e^{-50t}x_0$ decai monotonicamente até zero a partir de qualquer ponto inicial.

<!--en:bb99b826-->
- **Instabilidade pelo tamanho de passo:** em $h = 0.01$, Euler multiplica por $1 - 50(0.01) = 0.5$ e converge; em $h = 0.05$, o fluxo exato encolhe por $e^{-2.5} \approx 0.082$, mas Euler multiplica por $1 - 50(0.05) = -1.5$, invertendo o sinal e explodindo.

<!--en:a82f52d0-->
A equação diferencial $\dot{x} = -50x$ é perfeitamente estável — os **passos numéricos** é que se tornam instáveis sempre que $h > 2/50 = 0.04$.

<!--en:07faf183-->
::: {.slide title="Euler Explícito como Juros Compostos em um Campo Vetorial"}

<!--en:b9a796ef-->
[Solucionador de Primeira Ordem]{.kicker}

<!--en:5c8283f8-->
Com tamanho de passo $h = T/n$ e instantes de grade $t_n = nh$, o **Euler explícito** congela a seta de velocidade medida no início de cada passo:

<!--en:478ff266-->
- **Juros compostos em $\dot{x} = x$ ($x_0 = 1, T = 1$):** $n$ passos calculam $x_n = (1 + 1/n)^n \to e \approx 2.7183$.

<!--en:9f2059d6-->
- **Precisão de primeira ordem ($p = 1$):** dobrar $n$ reduz pela metade o erro no ponto final $|x_n - e| \approx \frac{e}{2n} \approx 1.36\,h$.

<!--en:2f40e769-->
::: {.slide title="Erro Local de Truncamento vs. Acúmulo do Erro Global"}

<!--en:44a9369d-->
[Análise de Erro I]{.kicker}

<!--en:740bea4f-->
- **Erro local de truncamento ($\|\mathbf{r}_n\| \le \frac12 M h^2$):** um único passo de Euler iniciado sobre a trajetória verdadeira erra por $O(h^2)$.

<!--en:c04dd962-->
- **Recursão do erro em um passo:** para um campo $L$-lipschitziano, o erro global $\varepsilon_n = \|\mathbf{x}_n - \mathbf{x}(t_n)\|$ obedece a $\varepsilon_{n+1} \le (1 + hL)\varepsilon_n + \frac12 M h^2$.

<!--en:1c341ff4-->
- **Por que se perde uma potência de $h$:** somar $n = T/h$ passos divide por $h$, resultando em ordem global $p = 1$: $\varepsilon_n \le \frac{Mh}{2L}(e^{LT} - 1) = O(h)$.

<!--en:81157bf2-->
::: {.slide title="Demonstração da Convergência Global de Ordem 1 para Euler"}

<!--en:0c621399-->
[Análise de Erro II]{.kicker}

<!--en:40db3060-->
Desenrolar a recursão $\varepsilon_{n+1} \le (1 + hL)\varepsilon_n + \frac{1}{2}Mh^2$ a partir de $\varepsilon_0 = 0$ ao longo de $n \le T/h$ passos soma uma progressão geométrica:

<!--en:7ffe9e99-->
- **Onde se perde uma potência de $h$:** acumular $T/h$ erros locais de tamanho $O(h^{p+1})$ divide por $h$, produzindo um erro global de **ordem $p$** ($O(h^p)$).

<!--en:23a774b8-->
- **Quando $e^{LT}$ é justo vs. pessimista:** no caso expansivo $\dot{x} = x$ ($L=1, M=e$), o limite dá $2.3h$ frente ao erro real $1.36h$. No caso contrativo $\dot{x} = -50x$, $L = 50$ ignora o sinal da inclinação e prevê $e^{50} \approx 5 \times 10^{21}$, quando passos estáveis na verdade contraem erros antigos por $|1 - 50h| < 1$.

<!--en:4fedd32f-->
::: {.slide title="Sondando Inclinações Dentro do Passo: Geometria Runge–Kutta"}

<!--en:571d3e30-->
[Solucionadores de Ordem Superior]{.kicker}

<!--en:9cdbaa4a-->
O Euler explícito compromete-se com a inclinação inicial enquanto a trajetória se curva. Os **métodos de Runge–Kutta** sondam o campo vetorial em pontos intermediários dentro do passo para cancelar termos superiores de Taylor:

<!--en:79046679-->
Em $\dot{x} = x$ a partir de $x_0 = 1$ com um único passo gigante $h = 1$ (valor exato $e \approx 2.718$): Euler chega a $2.0$, ponto médio chega a $2.5$, e o RK4 de 4 estágios chega a $2.708$ (erro abaixo de $0.4\%$).

<!--en:72a7c90f-->
::: {.slide title="Solucionadores de Segunda Ordem: Ponto Médio e Heun"}

<!--en:48cdf035-->
[Métodos de Ordem 2]{.kicker}

<!--en:0cc698ad-->
Avaliar o campo vetorial **duas vezes por passo** iguala a segunda derivada $O(h^2)$, $\ddot{x} = f'(x)f(x)$, da expansão verdadeira de Taylor, deixando erro local $O(h^3)$ e erro global de **ordem $p = 2$**:

<!--en:c2c62708-->
- **Método explícito do ponto médio:** dá meio passo provisório de Euler para amostrar a inclinação no ponto médio $t_n + h/2$:
  $$\mathbf{x}_{n+1} = \mathbf{x}_n + h\,\mathbf{f}\!\left(\mathbf{x}_n + \frac{h}{2}\mathbf{f}(\mathbf{x}_n)\right)$$

<!--en:40551695-->
- **Verificação por Taylor (1D):**
  $$x + h f\!\left(x + \tfrac{h}{2}f\right) = x + hf + \tfrac{h^2}{2}f'f + O(h^3)$$

<!--en:7ff0d111-->
- **Método de Heun (regra explícita do trapézio):** dá um passo provisório completo de Euler e toma a média entre a inclinação inicial e a final:
  $$\mathbf{x}_{n+1} = \mathbf{x}_n + \frac{h}{2}\Big[\mathbf{f}(\mathbf{x}_n) + \mathbf{f}\big(\mathbf{x}_n + h\mathbf{f}(\mathbf{x}_n)\big)\Big]$$

<!--en:d264344f-->
- **Papel em modelos de difusão:** amostradores modernos de difusão e flow matching (como o EDM) usam o método de Heun para reduzir drasticamente o número de passos.

<!--en:283822c8-->
::: {.slide title="Runge–Kutta Clássico de Quarta Ordem (RK4)"}

<!--en:bfe7f948-->
[O Solucionador Padrão]{.kicker}

<!--en:a70a245a-->
O **RK4 clássico** sonda quatro inclinações por passo (início $\mathbf{k}_1$, dois pontos médios $\mathbf{k}_2, \mathbf{k}_3$ e final $\mathbf{k}_4$) combinadas com os pesos de Simpson:

<!--en:a5848813-->
- **Precisão de quarta ordem ($O(h^4)$):** reduzir $h$ pela metade diminui o erro global em $2^4 = 16\times$ (contra $2\times$ para Euler e $4\times$ para Heun), ao custo de $4$ avaliações do campo por passo.

<!--en:82dc0d4a-->
::: {.slide title="A Função de Estabilidade R(z) na Equação de Teste"}

<!--en:06e0b45b-->
[Polinômio Unificador]{.kicker}

<!--en:6ac81d98-->
Em um automodo escalar $\dot{y} = \lambda y$ ($z = h\lambda$), um passo do solucionador multiplica o estado por sua **função de estabilidade** $y_{n+1} = R(z)y_n$:

<!--en:80c84f4e-->
- **Polinômios explícitos de Taylor:** Euler $R(z) = 1 + z$ ($p=1$); ponto médio/Heun $R(z) = 1 + z + \tfrac12 z^2$ ($p=2$); RK4 trunca $e^z$ até $\frac{1}{24}z^4$ ($p=4$).

<!--en:d4573137-->
- **Dois papéis de $R(z)$:** aproximar $e^z$ perto de $z = 0$ define a **ordem de precisão** $p$; a região $\{|R(z)| < 1\}$ define a **estabilidade numérica**.

<!--en:1436ad64-->
::: {.slide title="Implementando Euler Explícito e RK4 em Código"}

<!--en:a5a60910-->
[Implementação Limpa]{.kicker}

<!--en:28680d2e-->
Ambos os solucionadores explícitos exigem apenas um laço sobre $n$ passos de tamanho $h = T/n$ e avaliações do campo vetorial `f(x)`:

<!--en:fd9db6c2-->
::: {.slide title="Ordem de Precisão sob Mesmo Custo Computacional"}

<!--en:1cf1469e-->
[Benchmark na Espiral]{.kicker}

<!--en:47a8e1a0-->
Na espiral plana $\mathbf{A} = -\frac{1}{2}\mathbf{I} + \mathbf{K}$ ($\lambda = -0.5 \pm \mathrm{i}$, $|\lambda T|^2 = 5$ em $T = 2$), $R(z)$ prevê erros globais de $1.84/n$ para Euler e $0.343/n^4$ para RK4:

<!--en:d9f8dd70-->
- **Inclinações medidas em log–log:** a regressão linear confirma ordem $1.04$ para Euler e $4.02$ para RK4.

<!--en:f15f84e0-->
- **Mesmo orçamento (512 avaliações):** $512$ passos de Euler dão erro $3.6 \times 10^{-3}$, enquanto $128$ passos de RK4 ($4 \times 128 = 512$ avaliações) atingem $1.3 \times 10^{-9}$ — seis ordens de grandeza mais preciso.

<!--en:31451ab8-->
- **Custo de Euler para igualar o RK4:** atingir $1.3 \times 10^{-9}$ com Euler exigiria $n \approx 1.4 \times 10^9$ avaliações.

<!--en:f28a6094-->
::: {.slide title="Tamanhos de Passo Adaptativos e Integradores Simpléticos"}

<!--en:31657a86-->
[Solucionadores Especializados]{.kicker}

<!--en:7a5786de-->
- **Controle adaptativo de passo (Dormand–Prince RK45):** compara ordens encaixadas $p$ e $p+1$ nos mesmos estágios ($\Delta = \|\hat{\mathbf{x}} - \mathbf{x}\|$) e reescalona $h \leftarrow 0.9\,h(\text{tol}/\Delta)^{1/(p+1)}$.

<!--en:f2c8eea6-->
- **Euler simplético e leapfrog (HMC):** atualizar $q_{n+1} = q_n + h p_n$ e em seguida $p_{n+1} = p_n - h q_{n+1}$ em osciladores hamiltonianos preserva exatamente a área no espaço de fase ($\det\mathbf{S}_h = 1$) para todo $h$, mantendo órbitas limitadas para $h < 2$.

<!--en:f4bd28f2-->
::: {.slide title="Rigidez: Modos Rápidos Extintos Ainda Limitam o Passo"}

<!--en:6d547161-->
[O Gargalo da Rigidez]{.kicker}

<!--en:b76babdd-->
Um sistema é **rígido** quando um modo de decaimento rápido impõe passos explícitos minúsculos muito depois de já ter desaparecido:

<!--en:9e46467c-->
- **A armadilha de estabilidade:** em $t = 0.1$, $x_1(t) = e^{-50t}$ já sumiu, e $h = 0.1$ acompanha $e^{-t}$ com erro de $5\%$. Ainda assim, o Euler explícito multiplica $x_1$ por $1 - 50(0.1) = -4$ por passo, explodindo a menos que $h < 2/50 = 0.04$.

<!--en:8994408e-->
::: {.slide title="Euler Implícito e A-Estabilidade Incondicional"}

<!--en:82949b24-->
[Solucionadores Implícitos]{.kicker}

<!--en:dabc3368-->
O **Euler implícito** avalia a seta de velocidade na *extremidade final* do passo:

<!--en:b2d6b740-->
- **A-estabilidade incondicional:** $|(1 - z)^{-1}| < 1$ em todo o semiplano esquerdo $\operatorname{Re}z < 0$ (em $h = 0.1, \lambda = -50$, amortece por $1/6$ a cada passo em vez de explodir).

<!--en:24e4a138-->
- **Contrapartida computacional:** exige resolver um sistema linear ou de Newton a cada passo.

<!--en:9cb54836-->
::: {.slide title="Medindo a Rigidez: Passos Explícitos vs. Implícitos"}

<!--en:f473cea7-->
[Experimento Numérico]{.kicker}

<!--en:82d1b9fa-->
Comparando Euler explícito e implícito em $\dot{\mathbf{x}} = \mathrm{diag}(-50, -1)\mathbf{x}$ em $T = 1$ para tamanhos de passo $h \in [0.01, 0.10]$:

<!--en:6b79e2f9-->
Em $h = 0.10$, ambos os solucionadores acompanham o modo lento $e^{-1} \approx 0.3679$ com erro de até $5\%$ ($0.3487$ e $0.3855$), mas o Euler explícito explode o modo rápido para $1.0 \times 10^6$ enquanto o Euler implícito o amortece para $1.7 \times 10^{-8}$.

<!--en:830cd541-->
::: {.slide title="Regiões de Estabilidade no Plano Complexo z = hλ"}

<!--en:d317149d-->
[A-Estabilidade]{.kicker}

<!--en:456894ca-->
A **região de estabilidade** $\{z \in \mathbb{C} : |R(z)| < 1\}$ de um solucionador indica quais combinações de tamanho de passo $h$ e autovalor $\lambda$ decaem:

<!--en:136fe23c-->
- **Disco do Euler explícito ($|1 + z| < 1$):** disco unitário centrado em $-1$, alcançando $z = -2$ no eixo real. Rotações não amortecidas ($z = \mathrm{i}hb$) ficam fora do disco e espiralam para fora em todo $h > 0$.

<!--en:bac227e0-->
- **Região lobada do RK4:** alcança $z \approx -2.79$ no semieixo real negativo e cobre um segmento do eixo imaginário.

<!--en:0c16df45-->
- **Nenhum método RK explícito é A-estável:** todo método explícito de Runge–Kutta de $s$ estágios possui $R(z)$ polinomial de grau $\le s$, que necessariamente diverge quando $|z| \to \infty$. Apenas solucionadores implícitos como o Euler implícito cobrem todo o semiplano esquerdo $\operatorname{Re}z < 0$ (**A-estabilidade**).

<!--en:85195b7e-->
::: {.slide title="A Descida de Gradiente É Euler Explícito no Fluxo de Gradiente"}

<!--en:1c4ce518-->
[Otimização como Dinâmica]{.kicker}

<!--en:5ee043f2-->
A descida contínua mais íngreme em uma perda $\mathcal{L}(\mathbf{x})$ define o **fluxo de gradiente** $\dot{\mathbf{x}} = -\nabla\mathcal{L}(\mathbf{x})$, ao longo do qual $\frac{d}{dt}\mathcal{L}(\mathbf{x}(t)) = -\|\nabla\mathcal{L}\|^2 \le 0$. A descida de gradiente com taxa de aprendizado $\eta$ equivale ao Euler explícito com $h = \eta$:

<!--en:0d3a0a16-->
- **O teto da taxa de aprendizado:** cada autovalor $\lambda_i > 0$ da hessiana $\mathbf{H}$ evolui com $z_i = -\eta\lambda_i$. A estabilidade $|1 - \eta\lambda_i| < 1$ em todos os modos exige:
  $$\eta < \frac{2}{\lambda_{\max}(\mathbf{H})}$$

<!--en:f57ab85f-->
- **Mau condicionamento é rigidez:** com $\eta$ limitado pela maior curvatura $\lambda_{\max}$, a direção mais plana $\lambda_{\min}$ contrai no máximo $2\lambda_{\min}/\lambda_{\max} = 2/\kappa$ por passo.

<!--en:c16e7de7-->
::: {.slide title="Três Solucionadores em um Vale Quadrático Mal Condicionado"}

<!--en:f473cea7-2-->
[Experimento Numérico]{.kicker}

<!--en:45d0e585-->
Integrando o fluxo de gradiente $\dot{\mathbf{x}} = -\mathbf{H}\mathbf{x}$ em $\mathcal{L}(\mathbf{x}) = \frac{1}{2}\mathbf{x}^\top\mathrm{diag}(10, 1)\mathbf{x}$ por $100$ passos de tamanho $\eta$:

<!--en:d0323da4-->
**O teto é um quociente:** a hessiana da perda fornece o denominador $\lambda_{\max} = 10$, enquanto a fronteira real de estabilidade do solucionador fornece o numerador ($2 / 10 = 0.20$ para Euler, $2.79 / 10 = 0.279$ para RK4 e $\infty$ para o Euler implícito).

<!--en:411d1ff6-->
::: {.slide title="Por Que Otimizadores Usam Euler (e Momentum)"}

<!--en:a723b9bd-->
[Contrapartidas de Sistemas]{.kicker}

<!--en:735171b8-->
- **Tempo máximo de fluxo por gradiente:** para $\lambda_{\max} = 10$, Euler avança $0.200$ unidades de tempo de fluxo por avaliação de gradiente, enquanto o RK4 de 4 estágios avança apenas $0.279/4 = 0.070$ unidades por gradiente.

<!--en:54eb5147-->
- **Pontos finais vs. trajetórias:** a otimização só se importa em chegar a $\mathbf{x}^\star$, e o erro regressivo de Euler regulariza implicitamente $\mathcal{L}(\mathbf{x}) + \frac{\eta}{4}\|\nabla\mathcal{L}(\mathbf{x})\|^2$.

<!--en:97d1095f-->
- **O momentum muda a EDO:** o momentum de bola pesada discretiza um oscilador amortecido de segunda ordem $m\ddot{\mathbf{x}} + c\dot{\mathbf{x}} = -\nabla\mathcal{L}$, atingindo escala $\sqrt{\kappa}$ ao custo de $1$ gradiente/passo.

<!--en:397ebff9-->
::: {.slide title="Teste de Conceitos: Ordem, Rigidez e Regiões de Estabilidade"}

<!--en:26a317d8-->
[Teste de Conceitos]{.kicker}

<!--en:1e5981e1-->
Resolva estas três questões sobre solucionadores:

<!--en:1b0cb434-->
1. **Escala do erro vs. trabalho:** você reduz o tamanho de passo pela metade, $h \to h/2$, em uma EDO suave. Por qual fator cai o erro global para o **método de Heun** e para o **RK4**?

<!--en:250cae3c-->
2. **Teto de passo na espiral:** para a espiral plana com autovalores $\lambda = -0.5 \pm \mathrm{i}$, o Euler explícito tem $|1 + h\lambda|^2 = (1 - 0.5h)^2 + h^2$. Qual é o maior tamanho de passo $h$ para o qual os iterados de Euler decaem?

<!--en:c41a9a82-->
3. **Modo de divergência:** quando $\eta$ ultrapassa ligeiramente o teto de estabilidade em $\dot{x} = -10x$, como a divergência de **Euler** em $\eta = 0.21$ difere visualmente da divergência do **RK4** em $\eta = 0.29$?

<!--en:557b98b6-->
**Respostas:**

<!--en:65ad4bbd-->
1. Heun (ordem 2) cai por $2^2 = 4\times$; RK4 (ordem 4) cai por $2^4 = 16\times$.

<!--en:cd9ec00d-->
3. O multiplicador de Euler $R(-2.1) = 1 - 2.1 = -1.1 < -1$ é negativo, fazendo os iterados **ziguezaguearem** de um lado a outro do vale com amplitude crescente. O polinômio do RK4 $R(-2.9) = +1.187 > 1$ é positivo, fazendo os iterados **subirem monotonicamente** por um único lado sem trocar de sinal.

<!--en:5ec6dc14-->
::: {.slide title="Resumo: Solucionadores Numéricos e Estabilidade"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:dd344759-->
| Solucionador / conceito | Atualização ou fórmula | Ordem $p$ | Condição de estabilidade ($z = h\lambda$) | Papel no aprendizado profundo |

<!--en:6c7f95b6-->
| **Euler explícito** | $\mathbf{x}_{n+1} = \mathbf{x}_n + h\mathbf{f}(\mathbf{x}_n, t_n)$ | $1$ ($O(h)$) | $\|1 + z\| < 1$ ($h < 2/\|\lambda\|$) | Descida de gradiente, blocos ResNet, DDIM |

<!--en:eced7ecc-->
| **Método de Heun** | $\mathbf{x}_n + \frac{h}{2}[\mathbf{f}(\mathbf{x}_n) + \mathbf{f}(\mathbf{x}_n + h\mathbf{f}(\mathbf{x}_n))]$ | $2$ ($O(h^2)$) | $\|1 + z + \frac{1}{2}z^2\| < 1$ | Amostradores de difusão e flow matching de 2 estágios |

<!--en:fe10109e-->
| **RK4 clássico** | $\mathbf{x}_n + \frac{h}{6}(\mathbf{k}_1 + 2\mathbf{k}_2 + 2\mathbf{k}_3 + \mathbf{k}_4)$ | $4$ ($O(h^4)$) | $\|1 + z + \frac{z^2}{2} + \frac{z^3}{6} + \frac{z^4}{24}\| < 1$ | Fluxos normalizadores contínuos de alta precisão |

<!--en:b5539711-->
| **Euler implícito** | $\mathbf{x}_{n+1} = \mathbf{x}_n + h\mathbf{f}(\mathbf{x}_{n+1}, t_{n+1})$ | $1$ ($O(h)$) | $\|(1 - z)^{-1}\| < 1$ (A-estável em $\operatorname{Re}z < 0$) | Sistemas rígidos e otimização proximal |

<!--en:5c013ba7-->
| **Fluxo de gradiente** | $\dot{\mathbf{x}} = -\nabla\mathcal{L}(\mathbf{x})$, $\mathbf{J} = -\mathbf{H}$ | — | $\eta < 2/\lambda_{\max}(\mathbf{H})$ sob Euler | Explica explosão por taxa de aprendizado e número de condicionamento $\kappa$ |
