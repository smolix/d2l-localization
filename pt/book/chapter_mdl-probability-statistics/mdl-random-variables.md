<!--en:59be8661-->
# Variáveis Aleatórias

<!--en:8312be12-->
Na :numref:`sec_prob`, construímos a probabilidade por contagem. Um dado tem seis faces, um rótulo pertence a uma entre dez classes, e a probabilidade de um evento é simplesmente a soma das probabilidades de seus resultados. A maioria dos números com que uma rede neural trabalha não é assim. A intensidade de um pixel, um peso sorteado na inicialização ou o ruído gaussiano que um modelo de difusão soma a uma imagem podem assumir qualquer valor em um intervalo, e há valores demais para listá-los um por um. Qual é, então, a probabilidade de um único valor entre eles?

<!--en:30c68742-->
Pense em um dardo lançado contra um alvo circular de forma tão descuidada que tenha igual probabilidade de cair em qualquer parte do alvo, e suponha que ele pare à metade do raio a partir do centro. Se nos perguntassem quão provável foi isso, arredondaríamos a distância (digamos, para o intervalo entre $0.45$ e $0.55$ raio), o que acontece cerca de uma vez em dez. Pedir mais um dígito de precisão torna a probabilidade dez vezes menor, e mais um dígito a torna dez vezes menor outra vez. Com infinitos dígitos, a probabilidade é zero — e, ainda assim, o dardo claramente caiu em algum lugar.

<!--en:a104fe7b-->
A saída é deixar de perguntar pela probabilidade de um único ponto e perguntar, em vez disso, quão rápido a probabilidade se acumula perto dele. Cada vez que estreitamos o intervalo em dez vezes, sua probabilidade cai dez vezes, de modo que a razão entre probabilidade e largura permanece constante. Essa probabilidade por unidade de comprimento é a *densidade*. Com ela, todas as ferramentas da probabilidade discreta transferem-se para grandezas que variam continuamente, com somas substituídas por integrais.

<!--en:80bd6322-->
Parte do que vem a seguir revisita a :numref:`sec_prob`, agora estendida a variáveis contínuas e apoiada por demonstrações: como já motivamos a média e a variância ali, passamos diretamente às suas formas contínuas e à sua álgebra. Ao lado delas, introduzimos a própria densidade, um método geral para sortear amostras a partir da função de distribuição acumulada, as cotas de cauda de Markov e Chebyshev, e uma densidade em forma de sino cujas caudas são tão pesadas que ambas as cotas falham. Se você guardar apenas dois resultados desta seção, que sejam a relação entre a densidade e a função de distribuição acumulada :eqref:`eq_mdl-cdf_deriv` e a desigualdade de Markov :eqref:`eq_mdl-markov`, da qual descendem as demais cotas de cauda deste capítulo. Acompanhamos o dardo ao longo de toda a seção, concentrando-nos em um único número, sua distância até o centro, e deixamos suas duas coordenadas e as transformações de densidades para a :numref:`sec_mdl-joint-distributions`.

<!--en:dda2e5ce-->
## Densidades

<!--en:57cc73a4-->
Desenvolvemos a ideia de densidade em três etapas: primeiro em um único ponto, como o limite de faixas cada vez mais estreitas; depois sobre um intervalo, como a área sob uma curva; e por fim por meio da função que acumula essa área, a qual também nos oferece uma maneira prática de gerar amostras aleatórias.

<!--en:6498ae3d-->
### De Faixas a uma Densidade

<!--en:103b29bd-->
Para tornar precisa a noção de “probabilidade por unidade de comprimento”, precisamos primeiro da probabilidade de o dardo cair dentro de uma dada faixa de distâncias. Seja $R$ a distância do dardo até o centro de um alvo de raio $1$. O dardo cai a uma distância de no máximo $r$ do centro sempre que atinge o disco de raio $r$. Como todas as partes do alvo são igualmente prováveis, essa probabilidade é simplesmente a fração da área do alvo ocupada por esse disco:

<!--en:508cb5eb-->
Metade do raio concentra apenas um quarto da probabilidade, pois concentra apenas um quarto da área. Uma faixa de largura $\epsilon$ centrada em $0.5$ tem, portanto, probabilidade $(0.5+\epsilon/2)^2-(0.5-\epsilon/2)^2=\epsilon$, o que reproduz os números de nosso exemplo inicial:

<!--en:9d99c0bd-->
| faixa | largura $\epsilon$ | probabilidade | probabilidade $/\ \epsilon$ |

<!--en:7a713eb4-->
Cada estreitamento por um fator de dez divide a probabilidade por dez, mantendo a razão inalterada. Essa razão limite é a grandeza à qual queremos dar nome. A *densidade de probabilidade* de uma variável aleatória $X$ em $x$ é a probabilidade por unidade de comprimento perto de $x$,

<!--en:016cbcc1-->
onde quer que esse limite exista. Equivalentemente, para um intervalo curto, a probabilidade é aproximadamente seu comprimento multiplicado pela densidade,

<!--en:f8774122-->
com um erro que encolhe mais rápido que $\epsilon$. Isso descreve a densidade ponto a ponto, o que basta por enquanto; damos a definição formal em termos de intervalos na próxima subseção. Para nosso dardo a qualquer distância $r$ em $(0,1)$, o intervalo $[r,r+\epsilon)$ tem probabilidade $(r+\epsilon)^2-r^2=2r\epsilon+\epsilon^2$. Dividir pela largura $\epsilon$ fornece $2r+\epsilon$, e fazer $\epsilon\to 0$ resulta em

<!--en:d89b4852-->
A densidade cresce linearmente do centro até a borda, espelhando a circunferência do círculo de raio $r$: há simplesmente mais alvo mais para fora. Em $r=0.5$, a densidade vale $1$, coincidindo com a razão na tabela acima.

<!--en:728a9fed-->
Observe que uma densidade não é uma probabilidade. Em $r=0.9$, a densidade do dardo é $1.8$, e uma variável igualmente provável de cair em qualquer ponto de $[0,0.1]$ tem densidade $10$ nesse intervalo, pois comprime uma probabilidade total igual a $1$ em um comprimento de $0.1$. Uma densidade pode assumir qualquer valor não negativo, embora só possa exceder $10$ em um conjunto de comprimento total inferior a $1/10$, caso contrário a probabilidade desse conjunto excederia $1$. Pense em uma densidade como uma taxa, de modo semelhante à velocidade. A velocidade de um carro informa quão rápido a distância se acumula, e não quão longe o carro já viajou. Da mesma maneira, uma densidade de $1.8$ em $r=0.9$ informa quão rápido a probabilidade se acumula conforme $r$ aumenta além de $0.9$, e não quanta probabilidade reside exatamente no ponto $0.9$.

<!--en:accf86e3-->
Como um único ponto tem comprimento zero, ele também carrega probabilidade zero. Para todo $\epsilon>0$, o ponto $x$ está contido em $[x,x+\epsilon)$, de modo que $P(X=x)$ vale no máximo cerca de $\epsilon\,p(x)$, que tende a zero quando $\epsilon$ encolhe até zero. Assim, para qualquer variável aleatória com densidade,

<!--en:e2863b97-->
Isso resolve nosso quebra-cabeça inicial: o dardo cai à distância $0.5$ com probabilidade zero, assim como ocorre em qualquer outra distância exata, e ainda assim ele precisa cair em algum lugar. Em probabilidade contínua, um evento de probabilidade zero não é impossível.

<!--en:e96f051d-->
Um único ponto que efetivamente carregue probabilidade positiva é chamado de *átomo*. Uma variável com densidade não tem átomos, ao passo que uma variável discreta, como o lançamento de um dado, consiste inteiramente em átomos. Algumas variáveis apresentam ambos. Por exemplo, a saída de uma unidade ReLU alimentada com uma entrada normal padrão vale $0$ com probabilidade $\tfrac12$ (um átomo) e espalha a metade restante de sua probabilidade sobre $(0,\infty)$ por meio de uma densidade (o Exercício :exref:`ex_mdl-random-variables-rectified-gaussian` desenvolve os detalhes).

<!--en:7de9bcf5-->
A tabela acima veio de uma fórmula exata de área, mas uma simulação não precisa de fórmula alguma. Para lançar dardos uniformemente no alvo circular, um computador pode lançá-los uniformemente no quadrado envolvente $[-1,1]^2$ e manter apenas aqueles que caem dentro do círculo, o que deixa todas as partes do alvo igualmente prováveis. Abaixo, contamos a fração de dardos que caem em cada uma de nossas três faixas e dividimos pela largura da faixa.

<!--en:e4425d73-->
Como esperado, cada estreitamento de dez vezes reduz a fração em dez vezes enquanto mantém a razão próxima de $1=p(0.5)$. O que a tabela exata escondia, porém, é quão ruidosa se torna na prática uma faixa muito estreita. Cerca de $3.1$ milhões dos quatro milhões de dardos atingem o alvo, e apenas cerca de $3{,}000$ deles caem na faixa de largura $0.001$, de modo que a razão final oscila em alguns pontos percentuais de uma execução para outra.

<!--en:3400f33b-->
### Probabilidade como Área

<!--en:f94348e3-->
Até aqui lemos a densidade a partir das probabilidades de intervalos minúsculos. Agora vamos inverter a direção: dada uma densidade, como encontramos a probabilidade de um intervalo completo? Particione a reta real em faixas $[\epsilon i,\epsilon(i+1))$ de largura $\epsilon$. Pela :eqref:`eq_mdl-pdf_def`, cada faixa tem probabilidade aproximada $\epsilon\,p(\epsilon i)$, e como as faixas são disjuntas, suas probabilidades se somam. Somar larguras vezes alturas forma uma soma de Riemann, que se aproxima da área sob a curva, isto é, da integral (:numref:`sec_mdl-integral_calculus`), conforme $\epsilon$ encolhe até zero. Como $X$ deve assumir algum valor real, todas as faixas juntas têm probabilidade um:

<!--en:7b9ae1b7-->
Somar apenas as faixas entre $a$ e $b$ sugere que a probabilidade de um intervalo é simplesmente a área sob a densidade acima dele. Estritamente falando, esse argumento é uma motivação, e não uma demonstração: há cerca de $1/\epsilon$ faixas, e seus erros individuais, cada um pequeno em comparação com $\epsilon$, só somam um total desprezível se encolherem uniformemente ao longo de $x$. Para colocar tudo em base firme, transformamos essa fórmula de área em nossa definição formal.

<!--en:24c47a5d-->
**Definição.** Uma variável aleatória $X$ *tem densidade* $p$ quando $p\ge0$ e, para todos $a<b$,

<!--en:90a800ba-->
Fazer $a\to-\infty$ e $b\to\infty$ confirma que a área total sob qualquer densidade é $1$. De fato, essas duas condições — não negatividade ($p\ge 0$) e área total unitária — são tudo de que uma função precisa para se qualificar como densidade válida. A :numref:`fig_mdl-prob-pdf-area` ilustra essa definição para uma densidade com dois picos. Nosso dardo também passa no teste: para $0\le a<b\le 1$, a integral $\int_a^b 2r\,dr=b^2-a^2$ recupera a probabilidade geométrica $P(a<R\le b)$, confirmando que $2r$ é de fato sua densidade. Em particular, a probabilidade de cair na metade externa do raio é $\int_{0.5}^1 2r\,dr=1-0.25=0.75$: nada menos que três quartos do alvo ficam além da metade do raio a partir do centro.

<!--en:de85b065-->
![Uma densidade de probabilidade $p(x)$. A área total sob a curva é $1$; a probabilidade de $X$ cair no intervalo de $a$ até $b$ é a área da região sombreada acima dele, $\int_a^b p(x)\,dx$. A densidade em si não é uma probabilidade (pode exceder $1$); apenas sua integral sobre um intervalo o é.](../img/mdl-prob-pdf-area.svg)

<!--en:b8e5444e-->
### A Função de Distribuição Acumulada

<!--en:079a7c09-->
Muitas vezes é conveniente trabalhar com uma função cujos valores sejam probabilidades genuínas e que trate variáveis discretas e contínuas da mesma maneira. A *função de distribuição acumulada* (CDF) de $X$ fornece a probabilidade de $X$ cair em $x$ ou abaixo dele. Quando $X$ possui densidade, trata-se simplesmente da área sob a densidade à esquerda de $x$:

<!--en:d09f4650-->
Em outras palavras, $F$ varre a reta real da esquerda para a direita, acumulando probabilidade pelo caminho. Ela começa em $0$ quando $x\to-\infty$ e sobe até $1$ quando $x\to\infty$. Nunca pode decrescer, pois a densidade não negativa $p$ apenas acrescenta área, e sempre que $X$ possui densidade, $F$ é contínua. Para nosso dardo, nós a calculamos logo no início: $F(r)=0$ para $r<0$, $F(r)=r^2$ para $0\le r\le 1$ e $F(r)=1$ para $r>1$. Foi dessa função que partimos, e a densidade $2r$ saiu diretamente dela.

<!--en:26458abf-->
Diferentemente de uma densidade, a CDF está definida para toda variável aleatória. Uma moeda justa que reporta $0$ ou $1$ tem

<!--en:73d6689d-->
que é uma *escada* que salta para cima pela probabilidade de cada átomo. Como $F(x)=P(X\le x)$ inclui qualquer átomo situado exatamente em $x$, a função assume o valor superior em cada salto. Mais geralmente, toda CDF é *contínua à direita*, o que significa $\lim_{y\downarrow x}F(y)=F(x)$. Uma variável mista combina ambos os comportamentos: a saída ReLU mencionada anteriormente tem uma CDF igual a $0$ para $x<0$, que salta para $\tfrac12$ em $x=0$ e a partir daí sobe suavemente até $1$. Uma única função unifica, portanto, variáveis aleatórias discretas, contínuas e mistas; a :numref:`fig_mdl-prob-cdf-types` mostra um exemplo de cada tipo.

<!--en:76d489a4-->
![Três funções de distribuição acumulada. (a) A distância do dardo até o centro: $F(r)=r^2$ cresce continuamente de $0$ até $1$. (b) Uma moeda justa reportando $0$ ou $1$: uma escada que salta $\tfrac12$ em cada átomo e assume ali o valor superior (pontos preenchidos). (c) A ReLU de uma gaussiana padrão: $F$ vale $0$ para $x<0$, salta para $\tfrac12$ em $x=0$ e a partir daí segue a CDF gaussiana $\Phi(x)$.](../img/mdl-prob-cdf-types.svg)

<!--en:c2867aa6-->
Quando existe densidade, a CDF e a densidade carregam a mesma informação: integrar $p$ produz $F$, e diferenciar $F$ recupera $p$. Isso retoma nosso limite inicial de faixas cada vez menores, agora estabelecido como teorema.

<!--en:8c227fd5-->
**Proposição (a densidade é a derivada da CDF).** *Se $X$ tem uma densidade $p$ contínua em $x$, então $F$ é diferenciável em $x$ e*

<!--en:3fa09c75-->
*Em particular, a probabilidade por unidade de comprimento $P(x\le X<x+\epsilon)/\epsilon$ tende a $p(x)$ quando $\epsilon\downarrow0$.*

<!--en:33f7c6ac-->
**Demonstração.** Pela :eqref:`eq_mdl-cdf_def`, $F$ é a função de área acumulada de $p$. O teorema fundamental do cálculo afirma que a derivada de uma função de área acumulada é o integrando em todo ponto onde o integrando é contínuo (:numref:`sec_mdl-integral_calculus`). Para a segunda afirmação, o ponto isolado $x$ tem probabilidade de no máximo $\int_{x-\delta}^{x}p(t)\,dt$ para todo $\delta>0$, e essas integrais tendem a zero com $\delta$. Incluir ou excluir uma extremidade não muda nada, portanto $P(x\le X<x+\epsilon)=F(x+\epsilon)-F(x)$, e a razão é simplesmente um quociente de diferenças de $F$. $\blacksquare$

<!--en:e20d9020-->
Para o dardo, $F'(r)=2r$ em $(0,1)$, recuperando a densidade que encontramos pelas faixas. A :numref:`fig_mdl-prob-pdf-cdf` coloca as duas funções lado a lado: a área sombreada $\int_a^b p$ à esquerda é igual à subida vertical $F(b)-F(a)$ à direita.

<!--en:d589375f-->
![À esquerda: uma densidade $p$ com a área sobre o intervalo de $a$ até $b$ sombreada. À direita: a CDF correspondente $F(x)=\int_{-\infty}^x p$, uma curva crescente de $0$ até $1$; a subida $F(b)-F(a)$ é igual à área sombreada à esquerda. A densidade é a inclinação da CDF $\left(F'=p\right)$ e a CDF é a área acumulada sob a densidade.](../img/mdl-prob-pdf-cdf.svg)

<!--en:046ae7f7-->
### Quantis e Amostragem por Transformação Inversa

<!--en:183dd68d-->
Computadores oferecem acesso imediato a números aleatórios igualmente prováveis de cair em qualquer ponto entre $0$ e $1$. Para simular o dardo, ou qualquer outra distribuição contínua, precisamos de uma maneira de transformar esses sorteios uniformes em amostras de nossa distribuição-alvo.

<!--en:c6f80010-->
Nosso bloco básico é a mais simples de todas as densidades. Uma variável aleatória $U$ é *uniforme em $[0,1]$* se sua densidade vale $1$ em $[0,1]$ e $0$ fora dele. Todo subintervalo de $[0,1]$ tem então probabilidade igual ao seu comprimento, e a CDF é simplesmente $F_U(u)=u$ para $0\le u\le 1$.

<!--en:20552630-->
A CDF leva um valor $x$ em um nível de probabilidade $u$. Inverter essa aplicação, perguntando pelo valor abaixo do qual se encontra uma dada fração $u$ da probabilidade, produz a *função quantil*. Sempre que $F$ é contínua e estritamente crescente no intervalo $I$ em que $0<F<1$, ela aplica $I$ bijetivamente sobre $(0,1)$, e sua inversa $F^{-1}:(0,1)\to I$ é a função quantil. Seus valores em $u=0.25, 0.5, 0.75$ são os *quartis*, sendo o quartil central $F^{-1}(0.5)$ chamado de *mediana*. Para nosso dardo, $F(r)=r^2$ inverte-se em $F^{-1}(u)=\sqrt{u}$, fornecendo quartis de $0.5$, $0.707$ e $0.866$. Observe que o dardo mediano cai em $0.707$, bem além da metade do raio, porque três quartos do alvo ficam além de $0.5$.

<!--en:e3299ad4-->
Notavelmente, a função quantil também é um amostrador universal.

<!--en:5b0bf111-->
**Proposição (amostragem por transformação inversa).** *Seja $F$ uma CDF contínua e estritamente crescente no intervalo $I$ em que $0<F<1$, e seja $U$ uniforme em $[0,1]$. Então $X=F^{-1}(U)$ tem CDF $F$.*

<!--en:a501ce81-->
**Demonstração.** Com probabilidade um, $U$ pertence a $(0,1)$, de modo que $X$ está bem definida e pertence a $I$. Para $x$ em $I$, os eventos $F^{-1}(U)\le x$ e $U\le F(x)$ coincidem, pois $F$ é crescente em $I$. Como $U$ é uniforme em $[0,1]$, o segundo evento tem probabilidade igual ao comprimento de $[0,F(x)]$:

<!--en:a93a3515-->
Para $x$ à esquerda de $I$, vale $F(x)=0$ e $X>x$ sempre; para $x$ à direita de $I$, vale $F(x)=1$ e $X\le x$ sempre. $\blacksquare$

<!--en:2cea06af-->
Observe que essa hipótese permite que $F$ seja constante fora de um intervalo, exatamente como acontece com a CDF do dardo ($F=0$ para $r<0$ e $F=1$ para $r>1$). Substituir $F^{-1}$ pela *inversa generalizada* $F^{-}(u)=\min\{x:F(x)\ge u\}$ elimina completamente essa hipótese e amostra inclusive CDFs em escada.

<!--en:4b30b511-->
Para o dardo, a amostragem por transformação inversa fornece $R=\sqrt{U}$. É tentador tomar o atalho $R=U$, e vemos imediatamente por que isso falha sem executar uma única linha de código: $R=U$ coloca metade dos dardos dentro de $r<0.5$, onde cabe apenas um quarto. A :numref:`fig_mdl-prob-inverse-transform` mostra a geometria dessa construção em nossa densidade de dois picos. Onde quer que a densidade seja alta, a CDF sobe de forma íngreme, de modo que um conjunto uniformemente espaçado de níveis no eixo vertical é comprimido em um agrupamento denso de amostras no eixo horizontal.

<!--en:75343d2a-->
![Amostragem por transformação inversa. Níveis uniformes $U$ no eixo vertical (à esquerda) refletem-se na CDF $F$ para valores $x=F^{-1}(U)$ no eixo horizontal. Onde $F$ é íngreme, isto é, onde a densidade $p=F'$ é grande, uma distribuição uniforme de níveis é comprimida em um agrupamento denso de amostras, de modo que o histograma dos pontos refletidos reproduz $p$.](../img/mdl-prob-inverse-transform.svg)

<!--en:cb474090-->
Temos agora duas maneiras completamente diferentes de gerar a distância do dardo: lançar dardos no quadrado mantendo apenas os que caem no alvo, ou simplesmente calcular $\sqrt{U}$. A célula abaixo compara os dois métodos, ao lado do atalho ingênuo $R=U$.

<!--en:5fc29ee2-->
Os dois métodos válidos concordam. Ambos colocam um quarto de suas distâncias abaixo de $0.5$, e ambos têm distância média próxima de $0.667$, número que deduziremos na próxima subseção. O atalho ingênuo $U$ coloca metade de suas amostras abaixo de $0.5$ porque espalha as distâncias uniformemente em $[0,1]$, ignorando o fato de que o alvo tem muito mais área perto da borda do que perto do centro.

<!--en:bab057e7-->
## Média e Variância

<!--en:c06c4294-->
Uma densidade especifica uma distribuição inteira, mas dois números-resumo frequentemente nos dizem quase tudo o que precisamos saber: onde a distribuição se centra e quão amplamente ela se espalha. A :numref:`sec_prob` introduziu ambos para variáveis discretas e motivou seu uso; aqui os estendemos a densidades e demonstramos as regras algébricas nas quais nos apoiamos.

<!--en:a7abf451-->
### A Média

<!--en:16abd423-->
A média pondera os valores de $X$, atribuindo a cada um o peso de sua probabilidade. Para uma variável com densidade, fatiar a reta real em faixas de largura $\epsilon$ como antes mostra que a faixa em $\epsilon
i$ contribui com seu valor $\epsilon
i$ multiplicado por sua probabilidade, aproximadamente $\epsilon\,p(\epsilon i)$, e a soma resultante tende a uma integral. A *média*, ou *esperança*, de $X$ é, portanto,

<!--en:0cacd263-->
Assim como no caso discreto, a média age como ponto de equilíbrio: uma haste fina com densidade linear de massa $p$ ao longo de seu comprimento equilibra-se em $\mu_X$. Para que essa definição faça sentido, exigimos $\sum_i|x_i|\,p_i<\infty$ no caso discreto e $\int|x|\,p(x)\,dx<\infty$ para uma densidade. Quando essa condição falha, a média não existe, e logo encontraremos uma densidade concreta na qual isso ocorre. Usar os mesmos pesos de probabilidade permite calcular diretamente a média de qualquer função $g(X)$,

<!--en:4a3aceff-->
novamente desde que a soma ou integral de $|g|$ seja finita. Observe quão conveniente isso é: ponderamos os valores de $g$ pelas probabilidades de $X$, sem precisar antes determinar a distribuição da variável transformada $g(X)$. Essa regra é famosamente chamada de *lei do estatístico inconsciente*, pois é tão natural aplicá-la que facilmente se esquece que ela é um teorema, e não a definição de $\mathbb{E}[g(X)]$. Tenha em mente que $\mathbb{E}[g(X)]$ em geral difere de $g(\mathbb{E}[X])$; quando $g$ é convexa, a desigualdade de Jensen (:numref:`subsec_mdl-jensen`) informa qual das duas grandezas é maior.

<!--en:9cc3fe99-->
Para nosso dardo,

<!--en:89da6252-->
A distância média é $0.667$, e não $0.5$, novamente porque o alvo tem mais área perto da borda do que perto do centro. Observe também que a média fica ligeiramente abaixo da mediana $0.707$: os relativamente poucos dardos que caem perto do centro puxam a média para baixo mais do que deslocam o valor central.

<!--en:c55e32f7-->
A propriedade da esperança que usamos com maior frequência é a linearidade. Apoiamo-nos nela na :numref:`sec_prob`; aqui a demonstramos.

<!--en:1d547a72-->
**Proposição (linearidade da esperança).** *Para variáveis aleatórias $X,Y$ cujas médias existem e constantes $c,d$,*

<!--en:5db89b9c-->
**Demonstração.** Ambas as identidades decorrem da linearidade da soma (ou integral) que define a média. Para a primeira, $\mathbb{E}[cX+d]=\sum_i(cx_i+d)p_i = c\sum_i x_i p_i + d\sum_i p_i =
c\,\mathbb{E}[X]+d$, usando $\sum_i p_i=1$. Para a segunda, seja $p_{ij}$ a probabilidade de $(X,Y)=(x_i,y_j)$, a distribuição conjunta do par como na :numref:`sec_prob`. Separar a soma e reconhecer as marginais $\sum_j p_{ij}=P(X=x_i)$ e $\sum_i p_{ij}=P(Y=y_j)$ fornece

<!--en:fdc7f154-->
Para densidades, exatamente o mesmo cálculo vale com integrais sobre uma densidade conjunta, a contrapartida contínua de $p_{ij}$, que a :numref:`sec_mdl-joint-distributions` define. $\blacksquare$

<!--en:1c6c0f78-->
Crucialmente, a segunda identidade não exige nenhuma independência: a média de uma soma é igual à soma das médias, não importa quão fortemente $X$ e $Y$ dependam uma da outra. Sempre que escrevemos a perda esperada como uma média sobre um conjunto de dados, estamos usando esse fato.

<!--en:8c574509-->
### Variância e Desvio Padrão

<!--en:ef9bf0db-->
A média informa onde uma distribuição se situa, mas nada diz sobre quão fortemente ela se concentra ali. Como na :numref:`sec_prob`, medimos a dispersão pela distância quadrática média em relação à média, chamada de *variância*,

<!--en:9ee94c83-->
definida sempre que $\mathbb{E}[X^2]<\infty$. Expandir o quadrado e aplicar a linearidade :eqref:`eq_mdl-exp_linear`, tratando $\mu_X$ como constante, produz uma forma quase sempre muito mais fácil de calcular: a média do quadrado menos o quadrado da média,

<!--en:272c24ec-->
Para uma variável com densidade, a média e a variância são, portanto, dadas pelas duas integrais

<!--en:f1c89a4e-->
Para o dardo, $\mathbb{E}[R^2]=\int_0^1 r^2\cdot 2r\,dr=\tfrac12$, logo $\textrm{Var}(R)=\tfrac12-\tfrac49=\tfrac1{18}\approx 0.056$. Para a variável uniforme $U$ em $[0,1]$, $\mu_U=\int_0^1 u\,du=\tfrac12$ e $\textrm{Var}(U)=\tfrac13-\tfrac14=\tfrac1{12}$.

<!--en:3587c835-->
Mudar unidades de escala ou centralizar dados são transformações afins. Sob uma aplicação afim $cX+d$, o deslocamento $d$ desaparece da variância enquanto o fator de escala $c$ sai elevado ao quadrado. De fato, a linearidade fornece $\mu_{cX+d}=c\mu_X+d$, de modo que o desvio em relação à média é $(cX+d)-\mu_{cX+d}=c(X-\mu_X)$; elevar ao quadrado e tomar a esperança produz

<!--en:c21c3ea8-->
Outras duas propriedades merecem atenção. Primeiro, a variância nunca é negativa, e é igual a zero se e somente se $X$ for constante com probabilidade um, pois a esperança da grandeza não negativa $(X-\mu_X)^2$ só pode se anular quando essa grandeza vale zero com probabilidade um. Segundo, variâncias de variáveis aleatórias independentes se somam (:numref:`sec_prob`); demonstraremos isso na :numref:`subsec_mdl-covariance`, juntamente com o termo de covariância que substitui a independência quando as variáveis interagem.

<!--en:c8a2d823-->
Como a variância eleva os desvios ao quadrado, ela carrega unidades ao quadrado, como dólares ao quadrado para um lucro medido em dólares. Extrair sua raiz quadrada restaura as unidades originais e fornece o *desvio padrão*,

<!--en:b7e50e42-->
que escala linearmente sob aplicações afins segundo $\sigma_{cX+d}=|c|\,\sigma_X$. Para nosso dardo, $\sigma_R=\sqrt{1/18}\approx 0.236$, medido em unidades do raio do alvo.

<!--en:c4214046-->
## Caudas

<!--en:a6c8665f-->
O desvio padrão define uma escala natural para flutuações típicas em torno da média. Uma próxima pergunta natural é quanta probabilidade pode ficar bem longe nas caudas quando tudo o que conhecemos é a média, ou a média e a variância. Duas desigualdades clássicas respondem a isso para todas as distribuições de uma só vez. Ambas as cotas são bastante grosseiras, mas surpreendentemente são as mais apertadas possíveis sem suposições extras, como demonstrará uma simples distribuição de três pontos. Em seguida, examinamos uma densidade em forma de sino que não possui nem média nem variância, mostrando do que essas duas hipóteses estavam nos protegendo.

<!--en:659653f3-->
### Desigualdades de Markov e de Chebyshev

<!--en:c8117ae8-->
A primeira cota usa apenas a média e aplica-se a qualquer variável aleatória não negativa. Sua demonstração cabe em uma única linha, mas quase todas as cotas de cauda deste capítulo vêm de aplicá-la a uma função bem escolhida da variável.

<!--en:e0cf3c31-->
**Proposição (desigualdade de Markov).** *Se $X\ge 0$ possui média e $t>0$, então*

<!--en:c8e723be-->
**Demonstração.** Seja $\mathbf{1}_{X\ge t}$ a variável indicadora que vale $1$ quando $X\ge t$ e $0$ caso contrário. Então $X \ge t\,\mathbf{1}_{X\ge t}$ em todos os resultados: quando $X\ge t$, o lado direito vale $t\le X$; caso contrário, vale $0\le X$. Tomar a esperança de ambos os lados e usar $\mathbb{E}[\mathbf{1}_{X\ge t}]=P(X\ge t)$ fornece $\mathbb{E}[X]\ge t\,P(X\ge t)$. $\blacksquare$

<!--en:593c4649-->
Geometricamente, em $[0,\infty)$, a função degrau que vale $0$ abaixo de $t$ e $t$ de $t$ em diante permanece sob a reta $y=x$ (:numref:`fig_mdl-prob-markov-step`), de modo que seu valor médio $t\,P(X\ge t)$ deve permanecer abaixo do valor médio de $X$. Escolher $t$ igual a dez vezes a média fornece uma regra prática imediata: no máximo um décimo de qualquer população não negativa pode exceder dez vezes sua média, quer estejamos olhando para rendas, tamanhos de arquivos ou normas de gradientes.

<!--en:5aebaa75-->
![Geometria da desigualdade de Markov. Para $x\ge0$, a função degrau $t\,\mathbf{1}\{x\geq t\}$ (laranja) fica abaixo da reta $y=x$ (azul), de modo que sua média $t\,P(X\geq t)$ não pode exceder $\mathbb{E}[X]$. A diferença sombreada é a folga cedida pela cota.](../img/mdl-prob-markov-step.svg)

<!--en:a2875b30-->
Como a desigualdade de Markov usa apenas a média, ela é necessariamente grosseira. Aplicá-la ao desvio quadrático $(X-\mu_X)^2$, cuja média é a variância, limita ambas as caudas simultaneamente. Esse resultado deve-se a Bienaymé e Chebyshev :cite:`Chebyshev.1867`.

<!--en:b340c2ab-->
**Proposição (desigualdade de Chebyshev).** *Para qualquer $X$ com variância finita e não nula e qualquer $\alpha>0$,*

<!--en:522deabc-->
**Demonstração.** A variável $Z=(X-\mu_X)^2$ é não negativa com média $\textrm{Var}(X)=\sigma_X^2$, e o evento $|X-\mu_X|\ge\alpha\sigma_X$ é idêntico ao evento $Z\ge\alpha^2\sigma_X^2$. Como $\sigma_X>0$, o limiar $t=\alpha^2\sigma_X^2$ é positivo, de modo que a desigualdade de Markov :eqref:`eq_mdl-markov` fornece $P(|X-\mu_X|\ge\alpha\sigma_X) \le \sigma_X^2/(\alpha^2\sigma_X^2) = 1/\alpha^2$. $\blacksquare$

<!--en:a52c13e5-->
Em particular, no máximo $1\%$ de qualquer distribuição pode situar-se a dez ou mais desvios padrão de sua média. Repetir a mesma demonstração com um limiar absoluto $\epsilon>0$ no lugar de $\alpha\sigma_X$ fornece uma forma equivalente que exige apenas variância finita e também cobre o caso degenerado $\sigma_X=0$:

<!--en:d1130cdf-->
Para nosso dardo, $\mu_R=0.667$ e $\sigma_R=0.236$. Dois desvios padrão abaixo da média correspondem a $0.195$, enquanto dois acima caem inteiramente fora do alvo, logo $P(|R-\mu_R|\ge 2\sigma_R)=P(R\le 0.195)=0.195^2\approx 0.038$, muito menor que a cota de Chebyshev de $\tfrac14$.

<!--en:cf583159-->
Visto quão frouxo é $\tfrac14$ para o dardo, seria possível refinar uma cota válida para todas as distribuições? Não sem suposições adicionais, e uma distribuição concentrada em apenas três pontos demonstra isso. Suponha que $X$ assuma os valores $a-2$ e $a+2$ com probabilidade $q$ cada, e $a$ com a probabilidade restante $1-2q$, em que $0<q\le\tfrac12$. Chamamos essa construção de *exemplo de três átomos*. Por simetria, sua média é $a$, e sua variância é $\textrm{Var}(X)=\mathbb{E}[(X-a)^2]=4q+4q=8q$, logo $\sigma_X=2\sqrt{2q}$. Tome $\alpha=2$. Conforme $q$ encolhe, o limiar $2\sigma_X=4\sqrt{2q}$ encolhe junto, enquanto os dois átomos externos permanecem fixos à distância $2$ de $a$. A :numref:`fig_mdl-prob-chebyshev` mostra os três regimes resultantes. Quando $q>\tfrac18$, o limiar excede $2$, de modo que nenhum átomo externo cai na cauda e a probabilidade é $0$. Em $q=\tfrac18$, o limiar cai exatamente em $2$, resultando em $\sigma_X=1$ e posicionando $a\pm 2$ a dois desvios padrão da média; ambos os átomos externos passam a contar, sua probabilidade total é $2q=\tfrac14$, e a cota de Chebyshev vale com igualdade. Quando $q<\tfrac18$, ambos os átomos externos continuam além do limiar, e sua massa combinada $2q$ fica abaixo de $\tfrac14$.

<!--en:91842d93-->
![Cota de Chebyshev no exemplo de três átomos: massas $q$, $1-2q$, $q$ desenhadas como barras verticais em $a-2$, $a$, $a+2$, com a distância limiar $\alpha\sigma_X=4\sqrt{2q}$ para $\alpha=2$ marcada como um colchete horizontal de $a-\alpha\sigma_X$ a $a+\alpha\sigma_X$. Os três painéis mostram os regimes $q>1/8$, $q=1/8$ (em que a cota é atingida com igualdade) e $q<1/8$. Os átomos em laranja ficam no limiar ou além dele e contam para o evento $|X-a|\ge\alpha\sigma_X$.](../img/mdl-prob-chebyshev.svg)

<!--en:0d2d9b5d-->
A mesma construção resolve todo $\alpha\ge 1$. Escolher $q=1/(2\alpha^2)$, que é no máximo $\tfrac12$, fornece $\sigma_X=2\sqrt{2q}=2/\alpha$, de modo que o limiar $\alpha\sigma_X=2$ recai exatamente sobre os átomos externos e $P(|X-a|\ge\alpha\sigma_X)=2q=1/\alpha^2$. A igualdade vale, provando que nenhuma constante menor que $1/\alpha^2$ pode funcionar para todas as distribuições. (Para $\alpha<1$, a cota excede $1$ e nada informa.)

<!--en:f94bedc0-->
A desigualdade de Chebyshev captura, portanto, o pior caso entre todas as distribuições com uma dada variância. Para as distribuições que encontramos habitualmente, ela é bastante frouxa. Uma gaussiana de média $\mu$ e desvio padrão $\sigma$, a curva em sino de densidade $e^{-(x-\mu)^2/(2\sigma^2)}/(\sigma\sqrt{2\pi})$ estudada em detalhe na :numref:`subsec_mdl-gaussian-clt`, coloca muito menos probabilidade além de dois e três desvios padrão do que Chebyshev permite:

<!--en:6e1398d3-->
| distância até a média | cota de Chebyshev | gaussiana |

<!--en:a6897de4-->
| $2\sigma$ ou mais | $25\%$ | $4.6\%$ |

<!--en:7ab0f230-->
| $3\sigma$ ou mais | $11\%$ | $0.27\%$ |

<!--en:b267edee-->
A distribuição de pior caso concentra toda a massa de cauda em uma única distância, exatamente como faz nosso exemplo de três átomos. Distribuições típicas espalham suas caudas e as afinam rapidamente.

<!--en:4f273728-->
### Caudas Pesadas

<!--en:697471b1-->
A desigualdade de Chebyshev exige variância finita, e a própria média exige $\int|x|\,p(x)\,dx<\infty$. Surpreendentemente, ambas as condições podem falhar para uma curva em sino suave e de aparência inofensiva. A *distribuição de Cauchy* tem densidade

<!--en:77b55ecc-->
Trata-se de uma densidade válida, pois $\int_{-\infty}^\infty\frac{dx}{1+x^2}=[\arctan
x]_{-\infty}^{\infty}=\pi$. Diferentemente de uma gaussiana, cujas caudas despencam como $e^{-x^2/2}$, as caudas de Cauchy decaem apenas algebricamente, como $1/(\pi x^2)$. O segundo momento falha primeiro. Integrar sobre $[-L,L]$ fornece

<!--en:593d6236-->
que vale $5.43$, $62.7$ e $636$ em $L=10$, $100$ e $1000$, crescendo sem limite porque o integrando $x^2/(\pi(1+x^2))$ se aproxima da constante não nula $1/\pi$. Logo $\mathbb{E}[X^2]=\infty$, e a distribuição de Cauchy não tem variância finita.

<!--en:8e29a61c-->
A média falha de maneira mais sutil. Como o integrando $x\,p(x)$ é ímpar, é tentador declarar que a média vale $0$ por simetria, e de fato $\int_{-L}^{L}x\,p(x)\,dx=0$ para todo $L$. No entanto, a definição de esperança exige convergência absoluta, e

<!--en:87e97c99-->
cresce sem limite quando $L\to\infty$. Consequentemente, a média de Cauchy não existe. Sem convergência absoluta, o valor da integral depende de como os limites são tomados: sobre o intervalo assimétrico $[-L,2L]$, por exemplo,

<!--en:b3a9ebff-->
Sem uma média para a qual convergir, o que acontece quando tiramos a média de sorteios independentes de Cauchy? Ainda se poderia esperar que a média de $1000$ sorteios ficasse mais próxima de $0$ do que um único sorteio, que cai fora de $[-1,1]$ com probabilidade $P(|X|>1)=1-\tfrac2\pi\arctan 1=\tfrac12$. A célula abaixo traça a média acumulada de $10^5$ sorteios de Cauchy ao lado da de $10^5$ sorteios gaussianos padrão e, em seguida, conta quantas entre $1000$ médias independentes (cada uma sobre $1000$ sorteios de Cauchy) ainda ficam a uma distância maior que $1$ de $0$.

<!--en:b8b55e4d-->
A média acumulada gaussiana estabiliza-se suavemente em direção a $0$. A média acumulada de Cauchy nunca estabiliza: ela dá guinadas em saltos súbitos, cada um disparado por um único sorteio extremo, e um salto de ordem unitária pode ocorrer em qualquer $n$. Tirar a média não traz melhoria alguma. Cerca de metade das médias de $1000$ sorteios ainda fica a uma distância maior que $1$ de $0$, igualando a fração de um único sorteio. De fato, como enunciamos sem demonstração, a média de $n$ variáveis de Cauchy padrão independentes tem a mesma distribuição que uma única variável de Cauchy padrão.

<!--en:a8fb5974-->
Uma distribuição é chamada de *cauda pesada* quando suas caudas decaem mais lentamente do que toda exponencial $e^{-\lambda t}$ com $\lambda>0$. Caudas em lei de potência, nas quais $P(|X|>t)$ decai como $t^{-\alpha}$, são o exemplo canônico: elas forçam todo momento $\mathbb{E}[|X|^k]$ com $k\ge\alpha$ a ser infinito, correspondendo a distribuição de Cauchy a $\alpha=1$. Caudas pesadas não implicam automaticamente momentos infinitos, porém; a distribuição log-normal, que deduzimos na :numref:`subsec_mdl-change-of-variables`, tem cauda pesada e ainda assim possui todos os momentos finitos. Caudas pesadas importam no aprendizado profundo porque médias amostrais sobre elas convergem lentamente ou deixam de convergir por completo. Já se argumentou, por exemplo, que o ruído de gradiente em minilotes tem cauda pesada :cite:`Simsekli.Sagun.Gurbuzbalaban.2019`, hipótese que o Exercício :exref:`ex_mdl-random-variables-heavy-tail-averages` permite testar.

<!--en:ff82de90-->
Tudo nesta seção tratou de um único número por vez, enquanto nosso dardo cai em um plano e possui duas coordenadas. Essas duas coordenadas revelam-se não correlacionadas, mas longe de serem independentes, e compreender isso exige densidades no plano, tema que abordamos na :numref:`sec_mdl-joint-distributions`.

<!--en:30ac03ff-->
## Resumo

<!--en:91e569fc-->
Uma variável aleatória contínua atribui probabilidade zero a cada valor individual, de modo que descrevemos sua distribuição por meio de uma densidade, a probabilidade por unidade de comprimento. Integrar a densidade sobre um intervalo fornece a probabilidade daquele intervalo, a função de distribuição acumulada acumula essa área da esquerda para a direita com $F'=p$, e inverter a função de distribuição acumulada transforma ruído uniforme em amostras da distribuição. As desigualdades de Markov e de Chebyshev limitam as caudas de qualquer distribuição usando apenas sua média ou sua variância; a cota de Chebyshev é exata no pior caso, porém frouxa para distribuições típicas. Distribuições de cauda pesada como a de Cauchy não possuem nem média nem variância, e tirar a média de seus sorteios em nada reduz sua dispersão. Acima de tudo, leve adiante a desigualdade de Markov: toda cota de cauda na :numref:`sec_mdl-concentration-generalization` descende dela.

<!--en:2294243a-->
## Exercícios

<!--en:798da330-->
1. **Cauda em lei de potência.** Seja $X$ uma variável com densidade $p(x) = 1/x^2$ para $x \ge 1$ e $p(x) = 0$ caso contrário.
    1. Verifique que $p$ é uma densidade, e calcule $P(X > 2)$ e a função de distribuição acumulada $F(x)$ para todo $x$ real.
    1. Encontre a função quantil $F^{-1}(u)$ para $u \in (0, 1)$, a mediana e os outros dois quartis. Escreva o amostrador por transformação inversa $X = F^{-1}(U)$ da :numref:`fig_mdl-prob-inverse-transform` para essa distribuição.
    1. Mostre que $\mathbb{E}[X] = \infty$. Cortar $X$ em um nível $c > 1$, como faz o corte de gradiente para a norma de um gradiente, produz $\min(X, c)$. Calcule $\mathbb{E}[\min(X, c)]$ e descreva como essa esperança cresce com $c$.
    1. Para a densidade de Cauchy $p_C(x) = 1/\bigl(\pi(1+x^2)\bigr)$, deduza os valores de $\int_{-L}^{L} x\,p_C(x)\,dx$ e $\int_{-L}^{2L} x\,p_C(x)\,dx$ citados no texto, bem como seus limites quando $L \to \infty$. O que os dois limites dizem sobre a média da distribuição de Cauchy? Por que nenhuma ambiguidade desse tipo pode surgir para a média da variável não negativa $X$ do item (a)?
   :exlabel:`ex_mdl-random-variables-power-law-tail`

<!--en:fed4817c-->
1. **Gaussiana retificada.** Seja $X \sim \mathcal{N}(0, 1)$ com a densidade gaussiana padrão $p_X(x) = \tfrac{1}{\sqrt{2\pi}}e^{-x^2/2}$ e função de distribuição acumulada $\Phi(x) = \int_{-\infty}^x p_X(t)\,dt$, e seja $Y = \max(0, X)$. Essa é a saída de uma unidade ReLU com pré-ativação normal padrão, um modelo comum de uma unidade na inicialização.
    1. Expresse a função de distribuição acumulada $F_Y$ em termos de $\Phi$ e esboce seu gráfico. Onde $Y$ possui um átomo, e qual é sua massa? A variável $Y$ é discreta, possui densidade ou é mista?
    1. Explique por que $Y$ não possui densidade. Para uma transformação estritamente monótona e continuamente diferenciável $Y = g(X)$, a regra de mudança de variáveis da :numref:`subsec_mdl-change-of-variables` fornece a densidade $p_Y(y) = p_X(g^{-1}(y))\,|(g^{-1})'(y)|$. Qual de suas hipóteses falha para a ReLU?
    1. Cortar no intervalo $[-c, c]$ para um limiar $c > 0$, como faz a ativação hard-tanh para $c = 1$, produz $C = \min(\max(X, -c), c)$. Escreva a função de distribuição acumulada de $C$ e encontre o limiar $c$ no qual os átomos de $C$ juntos concentram $10\%$ da probabilidade. A equação não tem solução em forma fechada; use valores tabelados de $\Phi$, ou `math.erf` com $\Phi(z) = \tfrac12\bigl(1 + \operatorname{erf}(z/\sqrt{2})\bigr)$.
    1. Mostre que $\mathbb{E}[Y^2] = \tfrac12$ e $\mathbb{E}[Y] = 1/\sqrt{2\pi}$. Dica: escreva $X^2 = Y^2 + \min(0, X)^2$ e use a simetria de $X$. A inicialização de He da :numref:`subsec_he_init` multiplica a variância dos pesos por $2$; qual desses dois momentos o fator compensa?
   :exlabel:`ex_mdl-random-variables-rectified-gaussian`

<!--en:b9f4c76a-->
1. [code] **Distribuição logística e calibração.** A distribuição logística tem função de distribuição acumulada $F(x) = \operatorname{sigmoid}(x) = 1/(1 + e^{-x})$.
    1. Encontre sua densidade com a :eqref:`eq_mdl-cdf_deriv` e sua função quantil. Quais são seus quartis?
    1. Seja $X$ uma variável com função de distribuição acumulada $F$ contínua e estritamente crescente. Mostre que $F(X)$ é uniforme em $[0, 1]$. Essa é a recíproca da amostragem por transformação inversa.
    1. Um modelo de regressão probabilística prevê para cada entrada $i$ uma distribuição logística para o alvo $y_i$, centrada na localização correta $\mu_i$, mas com escala $s$, isto é, a função de distribuição acumulada $\operatorname{sigmoid}\bigl((y - \mu_i)/s\bigr)$. Os erros reais $y_i - \mu_i$ seguem a distribuição logística padrão. Sorteie $10^4$ erros usando a função quantil do item (a), calcule $u_i = \operatorname{sigmoid}\bigl((y_i - \mu_i)/s\bigr)$ para $s \in \{0.5, 1, 2\}$ e trace os três histogramas dos $u_i$. Qual formato revela distribuições previstas estreitas demais, e qual revela distribuições largas demais? Tais histogramas constituem uma verificação padrão da calibração de previsões probabilísticas :cite:`Gneiting.Balabdaoui.Raftery.2007`.
   :exlabel:`ex_mdl-random-variables-logistic-calibration`

<!--en:a640d4b3-->
1. **Chebyshev unilateral.** ● A desigualdade de Chebyshev :eqref:`eq_mdl-chebyshev` limita ambas as caudas ao mesmo tempo. A desigualdade de Cantelli limita uma única cauda: para $X$ com média $\mu$ e variância $\sigma^2$, e para todo $t > 0$,

   $$P(X - \mu \ge t) \le \frac{\sigma^2}{\sigma^2 + t^2}.$$

    1. Para todo $u \ge 0$, aplique a desigualdade de Markov :eqref:`eq_mdl-markov` a $(X - \mu + u)^2$ para mostrar que $P(X - \mu \ge t) \le (\sigma^2 + u^2)/(t + u)^2$. Escolha $u$ para demonstrar a desigualdade de Cantelli.
    1. Escreva a cota para $t = \alpha\sigma$ e compare-a com a :eqref:`eq_mdl-chebyshev` em $\alpha = 1$ e $\alpha = 2$.
    1. Dados $\mu$, $\sigma$ e $t$, encontre uma distribuição sobre dois pontos com média $\mu$ e variância $\sigma^2$ que atinja a cota.
   :exlabel:`ex_mdl-random-variables-one-sided-chebyshev`

<!--en:31eae73b-->
1. [extended] **Médias de caudas pesadas.** ●● :citet:`Simsekli.Sagun.Gurbuzbalaban.2019` argumentaram que o ruído de gradiente do SGD em redes profundas tem cauda pesada e é mais bem descrito por uma distribuição $\alpha$-estável, cuja variância é infinita para $\alpha < 2$, do que por uma gaussiana. Este projeto mede como uma média de Monte Carlo se comporta nesse regime e depois testa a premissa em um pequeno modelo. A densidade de Pareto $p(x) = \alpha x^{-\alpha-1}$ em $x \ge 1$, com $\alpha > 0$, contém a densidade do Problema :exref:`ex_mdl-random-variables-power-law-tail` como o caso $\alpha = 1$.
    1. Generalize os itens b e c do Problema :exref:`ex_mdl-random-variables-power-law-tail`b para essa família: mostre que $\mathbb{E}[X^k] < \infty$ exatamente quando $k < \alpha$, calcule a média $\mu$ para $\alpha > 1$ e escreva um amostrador por transformação inversa.
    1. Suponha $1 < \alpha < 2$, de modo que a média é finita, mas a variância não é. Mostre que o maior entre $n$ sorteios independentes excede $t$ com probabilidade próxima de $n t^{-\alpha}$ quando $n t^{-\alpha}$ é pequeno, e encontre a escala $t_n$ tipicamente atingida pelo maior sorteio. Argumente heuristicamente que o erro $|\bar X_n - \mu|$ da média amostral tem ordem $n^{1/\alpha - 1}$ em vez de $n^{-1/2}$. O teorema central do limite generalizado invocado por Simsekli et al. torna esse argumento preciso.
    1. Para $\alpha \in \{1.5, 2.5, 3\}$ e $n \in \{10, 10^2, \ldots, 10^5\}$, estime a mediana de $|\bar X_n - \mu|$ ao longo de $400$ repetições e ajuste a inclinação do logaritmo do erro mediano contra $\log n$. Compare a inclinação em $\alpha = 1.5$ com a taxa $n^{1/\alpha - 1}$ do item (b). Compare as inclinações em $\alpha = 2.5$ e $\alpha = 3$ com a taxa $n^{-1/2}$ válida quando a variância é finita.
    1. Em cada repetição, construa o intervalo $\bar X_n \pm 1.96\,\hat\sigma_n/\sqrt{n}$, em que $\hat\sigma_n$ é o desvio padrão amostral; para médias gaussianas, ele cobre $\mu$ com probabilidade de cerca de $95\%$. Registre com que frequência ele cobre $\mu$. Explique a cobertura em $\alpha = 1.5$ e $n = 10^5$, dado que $\hat\sigma_n$ é finito em todas as execuções. O que isso implica para barras de erro calculadas a partir de amostras de cauda pesada, como gradientes de minilotes?
    1. O estimador de Hill :cite:`Hill.1975` estima o índice de cauda a partir dos $k$ maiores entre $m$ sorteios positivos $X_{(1)} \ge X_{(2)} \ge \cdots \ge X_{(m)}$ como

       $$\hat\alpha_k = \Bigl(\frac1k \sum_{i=1}^k \log\frac{X_{(i)}}{X_{(k+1)}}\Bigr)^{-1}.$$

       Verifique-o em $10^5$ sorteios de Pareto para $\alpha \in \{1.5, 3\}$ e $k \in \{10^2, 10^3, 10^4\}$. Em seguida, treine a regressão softmax da :numref:`sec_softmax_concise`. Nos parâmetros treinados, colete as coordenadas da diferença entre o gradiente do minilote e o gradiente do lote completo ao longo de $1000$ minilotes, para tamanhos de lote $32$ e $256$. Trace $\hat\alpha_k$ de seus valores absolutos contra $k$ para ambos os tamanhos de lote. A estimativa fica abaixo de $2$? O quanto a conclusão depende de $k$?
   :exlabel:`ex_mdl-random-variables-heavy-tail-averages`

<!--en:6f6c53fb-->
[Discussões](https://d2l.discourse.group/t/415)

<!--en:de036e57-->
[Discussões](https://d2l.discourse.group/t/1094)

<!--en:ca58de08-->
[Discussões](https://d2l.discourse.group/t/1095)

<!--en:ca58de08-2-->
[Discussões](https://d2l.discourse.group/t/1095)

<!--en:386e2003-->
Variáveis Aleatórias: Densidades, Distribuições Acumuladas, Momentos e Cotas de Cauda<br>**densidade de probabilidade $p(x)$ · CDF $F'(x) = p(x)$ · amostragem por transformação inversa · esperança e variância · Markov e Chebyshev · caudas pesadas**

<!--en:29590a0b-->
::: {.slide title="Um Dardo Cai à Distância 0.5: Qual Era a Probabilidade?"}

<!--en:d07bc3d4-->
[O Paradoxo Contínuo]{.kicker}

<!--en:20710cfc-->
- **Resultados contínuos:** um dardo que cai uniformemente em um disco unitário tem distância radial $R \in [0, 1]$ com fração de área $P(R \le r) = r^2$.

<!--en:6f4a8802-->
- **Estreitando faixas em torno de $r = 0.5$:** conforme a largura $\epsilon$ da faixa diminui de $0.1 \to 0.01 \to 0.001$, a probabilidade $P(R \in \text{bin})$ diminui na mesma proporção enquanto a razão $P/\epsilon = 1$ permanece constante.

<!--en:1a03e21c-->
- **Probabilidade zero $\ne$ impossibilidade:** cada ponto isolado tem $P(R = r) = 0$ porque um ponto tem largura zero, mas a probabilidade se acumula a uma taxa local finita.

<!--en:618c581d-->
::: {.slide title="Densidade de Probabilidade É Probabilidade por Unidade de Comprimento"}

<!--en:ca85bb87-->
[Taxa Local de Acumulação]{.kicker}

<!--en:72115f0b-->
- **Deduzindo a densidade do dardo:** dividir $P(r \le R < r+\epsilon) = (r+\epsilon)^2 - r^2 = 2r\epsilon + \epsilon^2$ por $\epsilon$ produz $p(r) = 2r$ em $[0, 1]$.

<!--en:a76ecdd4-->
- **Significado geométrico:** a densidade cresce linearmente com $r$ porque a circunferência do anel $2\pi r$ é maior perto da borda externa.

<!--en:e0b74497-->
- **Taxa, não probabilidade:** uma densidade pode exceder $1$ (p. ex., $p(0.9) = 1.8$, ou $p(x) = 10$ em $[0, 0.1]$).

<!--en:aa1f2679-->
::: {.slide title="Probabilidade como Área sob a Curva de Densidade"}

<!--en:43a05416-->
[Definição Integral Formal]{.kicker}

<!--en:5c37f10c-->
- Particionar $(a, b]$ em faixas de largura $\epsilon$ e somar suas probabilidades $\sum_i \epsilon\,p(\epsilon i)$ forma uma soma de Riemann que converge para a integral definida:
  $$P(X \in (a, b]) = \int_a^b p(x)\,dx$$

<!--en:e4382b80-->
- **Duas condições definem qualquer densidade válida:**
  1. **Não negatividade:** $p(x) \ge 0$ para todo $x \in \mathbb{R}$.
  2. **Área total unitária:** $\int_{-\infty}^{\infty} p(x)\,dx = 1$.

<!--en:ed85b3f9-->
- **Anel externo do dardo:** $\int_{0.5}^1 2r\,dr = [r^2]_{0.5}^1 = 0.75$ — três quartos inteiros do alvo ficam além da metade do raio.

<!--en:41f4b958-->
::: {.slide title="Simulando o Alvo de Dardos: De Faixas a Razões"}

<!--en:7213e337-->
[Verificação de Monte Carlo]{.kicker}

<!--en:f6835ce7-->
Para lançar dardos uniformemente no disco unitário sem usar fórmulas, amostramos uniformemente no quadrado delimitador $[-1, 1]^2$, mantemos os pontos em que $x^2 + y^2 \le 1$ e dividimos as frequências nas faixas em $r = 0.5$ pela largura $\epsilon$:

<!--en:edb95232-->
**Ruído de faixas em amostras finitas:** estreitar $\epsilon$ em dez vezes reduz a contagem de acertos em dez vezes (apenas $\sim 3{,}100$ de $3.14 \times 10^6$ dardos caem na faixa com $\epsilon = 0.001$), fazendo a razão empírica oscilar alguns pontos percentuais em torno de $p(0.5) = 1$.

<!--en:fface902-->
::: {.slide title="Átomos, Densidades e Variáveis Mistas no Aprendizado Profundo"}

<!--en:b62ed923-->
[Discretas vs. Contínuas vs. Mistas]{.kicker}

<!--en:fc154e13-->
- **Átomos vs. densidades:** um ponto $x$ com $P(X = x) > 0$ é um **átomo** (rótulos discretos de classe $Y \in \{1,\dots,K\}$), enquanto pesos puramente contínuos $W_{ij} \sim \mathcal{N}(0, \sigma^2)$ têm zero átomos.

<!--en:0bf19e72-->
- **Distribuições mistas (gaussiana retificada / ReLU):** passar $X \sim \mathcal{N}(0, 1)$ por $Y = \max(0, X)$ colapsa todas as entradas negativas em um **átomo $P(Y = 0) = 1/2$**.

<!--en:e6d57d82-->
- **Semirreta positiva:** os $50\%$ restantes da probabilidade espalham-se continuamente sobre $(0, \infty)$ com densidade gaussiana $\frac{1}{\sqrt{2\pi}}e^{-y^2/2}$.

<!--en:e002d1e8-->
::: {.slide title="A Função de Distribuição Acumulada (CDF)"}

<!--en:11cf4499-->
[Unificando Variáveis Discretas, Contínuas e Mistas]{.kicker}

<!--en:4f4fca8b-->
- **Regras universais:** toda CDF é monótona não decrescente, contínua à direita ($\lim_{y \downarrow x} F(y) = F(x)$) e vai de $F(-\infty) = 0$ até $F(+\infty) = 1$.

<!--en:c502767a-->
- **Assinatura visual:** curvas suaves para densidades contínuas ($F(r) = r^2$), escadas para átomos discretos e saltos seguidos de subidas suaves para saídas ReLU mistas.

<!--en:9f22c2ab-->
::: {.slide title="A Densidade É a Derivada da CDF"}

<!--en:6233b93e-->
[Teorema Fundamental do Cálculo]{.kicker}

<!--en:2f199925-->
- **Proposição:** se $X$ tem uma densidade $p$ contínua em $x$, então $F$ é diferenciável em $x$ e
  $$F'(x) = p(x)$$

<!--en:8061002b-->
- **Ideia da demonstração:** como $F(x) = \int_{-\infty}^x p(t)\,dt$ é a função de área acumulada, o Teorema Fundamental do Cálculo fornece $F'(x) = p(x)$. Como pontos isolados têm massa zero,
  $$\frac{P(x \le X < x + \epsilon)}{\epsilon} = \frac{F(x + \epsilon) - F(x)}{\epsilon} \xrightarrow{\epsilon \downarrow 0} F'(x)$$

<!--en:32b91030-->
- **Dualidade área–inclinação:** a área sombreada $\int_a^b p(x)\,dx$ à esquerda é igual à subida vertical $F(b) - F(a)$ à direita.

<!--en:7aea7e7f-->
::: {.slide title="Quantis, Quartis e Amostragem por Transformação Inversa"}

<!--en:c835ea75-->
[Transformando Ruído Uniforme em Amostras-Alvo]{.kicker}

<!--en:f4964554-->
- **Função quantil $F^{-1}(u)$:** enquanto $F$ leva um valor $x$ em um nível de probabilidade $u \in (0, 1)$, sua inversa $F^{-1}(u)$ retorna o limiar abaixo do qual se encontra a fração $u$ da distribuição.
  - Dardo ($F(r) = r^2 \implies F^{-1}(u) = \sqrt{u}$): os quartis são $0.50$, **mediana $\sqrt{0.5} \approx 0.707$** e $0.866$.

<!--en:086537d9-->
- **Proposição (amostragem por transformação inversa):** se $U \sim \mathrm{Unif}(0, 1)$, então $X = F^{-1}(U)$ tem CDF $F$:
  $$P\bigl(F^{-1}(U) \le x\bigr) = P\bigl(U \le F(x)\bigr) = F(x)$$

<!--en:d886314f-->
- Onde $p = F'$ é grande, $F$ sobe de forma íngreme e comprime níveis verticais uniformes em amostras horizontais densas.

<!--en:91607942-->
::: {.slide title="Por Que o Atalho Ingênuo R = U Falha no Disco"}

<!--en:da5fba20-->
[Armadilha de Amostragem e Verificação]{.kicker}

<!--en:70c6bb89-->
Comparando $10^6$ sorteios por transformação inversa $R = \sqrt{U}$ com dardos 2D amostrados por rejeição e com o atalho ingênuo $R = U$:

<!--en:d8ec70e6-->
**Distorção geométrica de $R = U$:** definir $R = U$ espalha as distâncias radiais uniformemente em $[0, 1]$, colocando $50\%$ dos dardos dentro de $r < 0.5$ em vez de $25\%$ e subestimando o raio médio ($0.500$ contra $0.667$).

<!--en:a62f8cb1-->
::: {.slide title="Esperança: O Centro de Massa de uma Distribuição"}

<!--en:b9dd6c54-->
[Primeiro Momento e Lei do Estatístico Inconsciente]{.kicker}

<!--en:015272e4-->
- **Média vs. mediana do dardo:** $\mathbb{E}[R] = \int_0^1 r(2r)\,dr = \frac{2}{3} \approx 0.667$, ligeiramente abaixo da mediana $\sqrt{0.5} \approx 0.707$ porque a longa cauda à esquerda puxa o centro de massa para dentro.

<!--en:93729bed-->
- **LOTUS e existência:** qualquer função $g(X)$ tem sua média calculada diretamente contra $p(x)$ sem deduzir $p_{g(X)}$, desde que $\int |g(x)|\,p(x)\,dx < \infty$.

<!--en:ce7fc577-->
::: {.slide title="A Linearidade da Esperança Não Exige Independência"}

<!--en:f337c0f6-->
[Álgebra da Média]{.kicker}

<!--en:617a9e42-->
**Proposição (Linearidade da Esperança):** para quaisquer variáveis aleatórias $X, Y$ com médias finitas e constantes $c, d \in \mathbb{R}$,

<!--en:f89e5627-->
- **Demonstração da aditividade:** ponderar $x_i + y_j$ pela distribuição conjunta $p_{ij} = P(X=x_i, Y=y_j)$ e marginalizar cada soma separadamente fornece
  $$\sum_{i,j} (x_i + y_j)p_{ij} = \sum_i x_i \underbrace{\sum_j p_{ij}}_{p_X(x_i)} + \sum_j y_j \underbrace{\sum_i p_{ij}}_{p_Y(y_j)}$$

<!--en:c1415628-->
- **Por que isso importa no aprendizado profundo:**
  - $\mathbb{E}[X + Y] = \mathbb{E}[X] + \mathbb{E}[Y]$ vale **mesmo quando $X$ e $Y$ são fortemente dependentes**.
  - A perda média esperada sobre um minilote correlacionado ou sobre uma sequência de tokens é sempre igual à média das perdas esperadas individuais.

<!--en:46148c86-->
::: {.slide title="Variância e Desvio Padrão"}

<!--en:8269df49-->
[Segundo Momento Central]{.kicker}

<!--en:700c48d8-->
- **Regra de transformação afim:** deslocar por $d$ mantém a dispersão inalterada, enquanto escalar por $c$ eleva a variância ao quadrado ($\mathrm{Var}(cX + d) = c^2\,\mathrm{Var}(X)$ e $\sigma_{cX + d} = |c|\,\sigma_X$).

<!--en:c086bfda-->
- **Exemplos resolvidos:** o raio $R$ do dardo tem $\mathbb{E}[R^2] = 1/2 \implies \mathrm{Var}(R) = 1/2 - 4/9 = 1/18$ ($\sigma_R \approx 0.236$); a uniforme $U(0, 1)$ tem $\mathrm{Var}(U) = 1/3 - 1/4 = 1/12$.

<!--en:644c7896-->
::: {.slide title="Desigualdade de Markov: Cotas de Cauda Apenas pela Média"}

<!--en:4fdee0af-->
[A Ancestral de Todas as Cotas de Concentração]{.kicker}

<!--en:51a57a8b-->
- **Demonstração em uma linha:** como $X \ge t\,\mathbf{1}_{X \ge t}$ vale pontualmente para todo resultado $X \ge 0$, tomar esperanças fornece $\mathbb{E}[X] \ge t\,P(X \ge t)$.

<!--en:51b99297-->
- **Regra prática e linhagem:** no máximo $10\%$ de qualquer população não negativa pode exceder $10\times$ sua média; aplicar Markov a $(X-\mu)^2$ fornece Chebyshev, e a $e^{\lambda X}$ fornece Chernoff/Hoeffding.

<!--en:3455cb52-->
::: {.slide title="A Desigualdade de Chebyshev e Sua Exatidão em Três Átomos"}

<!--en:8a5d2a6b-->
[Cota Bilateral de Variância]{.kicker}

<!--en:996deb64-->
- **Proposição (desigualdade de Chebyshev):** para qualquer $X$ com variância finita $\sigma_X^2 > 0$ e qualquer $\alpha > 0$,
  $$P\bigl(|X - \mu_X| \ge \alpha\sigma_X\bigr) \le \frac{1}{\alpha^2}$$

<!--en:425ccea2-->
- **Demonstração:** aplique a desigualdade de Markov à variável não negativa $Z = (X - \mu_X)^2$ (que tem média $\sigma_X^2$) no limiar $t = \alpha^2\sigma_X^2$.

<!--en:9b9cf5a2-->
- **Por que $1/\alpha^2$ não pode ser melhorado:** uma distribuição de três átomos em $a - 2, a, a + 2$ com probabilidades $q, 1-2q, q$ tem $\sigma_X = 2\sqrt{2q}$. Escolher $q = \frac{1}{2\alpha^2}$ posiciona os átomos externos exatamente em $\alpha\sigma_X = 2$, atingindo igualdade exata $P(|X - a| \ge \alpha\sigma_X) = 2q = 1/\alpha^2$.

<!--en:e5bdbc43-->
::: {.slide title="Caudas de Pior Caso vs. Caudas Típicas"}

<!--en:9428249a-->
[Chebyshev vs. Distribuições Suaves]{.kicker}

<!--en:14c0f8d1-->
A desigualdade de Chebyshev precisa cobrir a distribuição de pior caso que concentra toda a sua massa de cauda exatamente no limiar $\pm \alpha\sigma$. Distribuições suaves afinam muito mais rápido:

<!--en:bb5bbe6d-->
| Distância até a média $|X - \mu|$ | Cota superior de Chebyshev ($1/\alpha^2$) | Distância do dardo $R$ ($p(r)=2r$) | Gaussiana $\mathcal{N}(\mu, \sigma^2)$ |

<!--en:cf42b50a-->
| $\ge 3\sigma$ ($\alpha = 3$) | $11.1\%$ | $0.0\%$ (fora de $[0,1]$) | $0.27\%$ |

<!--en:91d272de-->
**Valor das cotas livres de distribuição:** embora $1/\alpha^2$ seja frouxo para uma única gaussiana, aplicá-lo a uma média amostral $\bar{X}_n$ (cuja variância é $\sigma^2/n$) basta para demonstrar a Lei Fraca dos Grandes Números para *qualquer* distribuição de variância finita.

<!--en:de1f58d9-->
::: {.slide title="Caudas Pesadas e a Distribuição de Cauchy"}

<!--en:c273b1d7-->
[Quando os Momentos Deixam de Existir]{.kicker}

<!--en:221a93f8-->
- **Segundo momento infinito ($\mathbb{E}[X^2] = \infty$):** como a cauda decai algebricamente como $1/(\pi x^2)$, vale $\int_{-L}^L x^2 p(x)\,dx = \frac{2}{\pi}(L - \arctan L) \to \infty$.

<!--en:91dcc427-->
- **Média indefinida ($\mathbb{E}[|X|] = \infty$):** como $\int_{-L}^L |x|\,p(x)\,dx = \frac{1}{\pi}\log(1+L^2) \to \infty$, limites assimétricos $[-L, 2L]$ deslocam $\int x\,p(x)\,dx \to \frac{\log 2}{\pi} \approx 0.221$.

<!--en:d1d0b38f-->
::: {.slide title="Quando a Média Falha: Sorteios Gaussianos vs. de Cauchy"}

<!--en:f53a25b4-->
[Quebra da Lei dos Grandes Números]{.kicker}

<!--en:e545dc7a-->
- **Saltos catastróficos:** conforme $n$ cresce até $10^5$, a média acumulada gaussiana converge suavemente para $0$ à taxa $1/\sqrt{n}$, enquanto a média acumulada de Cauchy sofre saltos súbitos de ordem $O(1)$ sempre que surge um único sorteio extremo na cauda.

<!--en:f8cf5308-->
- **Invariância de escala das médias de Cauchy:** a média de $n$ sorteios independentes de Cauchy padrão tem *exatamente a mesma distribuição* que um único sorteio de Cauchy ($P(|\bar{X}_{1000}| > 1) = 0.50$, idêntica a $P(|X_1| > 1) = 0.50$).

<!--en:f6f22062-->
- **Impacto no aprendizado profundo:** quando o ruído de gradiente do SGD em minilotes exibe caudas pesadas em lei de potência ($P(|X| > t) \sim t^{-\alpha}$ com $\alpha < 2$), a média ingênua falha e o corte de gradiente torna-se necessário.

<!--en:d3b10bd0-->
::: {.slide title="Teste de Conceitos: Densidades, Quantis e Cotas de Cauda"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:294413a6-->
Teste sua intuição em três cálculos fundamentais desta seção:

<!--en:f8ca750e-->
1. **Amostrador em lei de potência e corte:** seja $p(x) = 1/x^2$ para $x \ge 1$ ($0$ caso contrário). Quais são sua CDF $F(x)$, seu amostrador por transformação inversa $X = F^{-1}(U)$ e seu valor esperado $\mathbb{E}[X]$?

<!--en:95f93e65-->
2. **Variância afim e Chebyshev:** se $\mathrm{Var}(X) = 2$, quanto vale $\mathrm{Var}(3X - 7)$? Para qualquer variável aleatória com $\sigma_X > 0$, qual é a maior probabilidade possível de $|X - \mu_X| \ge 4\sigma_X$?

<!--en:1e52ac85-->
3. **Inicialização de He e a gaussiana retificada:** para uma saída ReLU $Y = \max(0, X)$ com $X \sim \mathcal{N}(0, 1)$, use simetria ($X^2 = Y^2 + \min(0, X)^2$) para encontrar $\mathbb{E}[Y^2]$. Por que a inicialização de He multiplica a variância dos pesos por $2$?

<!--en:557b98b6-->
**Respostas:**

<!--en:caf5621d-->
1. $F(x) = \int_1^x t^{-2}\,dt = 1 - 1/x$ para $x \ge 1$. Resolver $1 - 1/x = U$ fornece o amostrador **$X = 1/(1 - U)$** (mediana $= 2$). Sua média é $\int_1^\infty x(1/x^2)\,dx = [\log x]_1^\infty = \boldsymbol{\infty}$ (cortar em $c$ resulta em média finita $1 + \log c$).

<!--en:656b584f-->
2. $\mathrm{Var}(3X - 7) = 3^2 \mathrm{Var}(X) = \mathbf{18}$ (o deslocamento desaparece e a escala é elevada ao quadrado). Por Chebyshev, $P(|X - \mu_X| \ge 4\sigma_X) \le 1/4^2 = \mathbf{1/16 = 6.25\%}$.

<!--en:2f250402-->
3. Como $\mathbb{E}[X^2] = 1$ e $Y^2$ tem a mesma distribuição que $\min(0, X)^2$ com $Y \cdot \min(0, X) = 0$, obtemos $2\mathbb{E}[Y^2] = 1 \implies \boldsymbol{\mathbb{E}[Y^2] = 1/2}$. A inicialização de He multiplica a variância dos pesos por $2$ para restaurar o segundo momento unitário das ativações entre camadas.

<!--en:a0938641-->
::: {.slide title="Resumo: Variáveis Aleatórias, Momentos e Caudas"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:b4bb6742-->
| Conceito | Definição / regra matemática | Exemplo do dardo ($R$ no disco unitário) | Papel no aprendizado profundo |

<!--en:4714054b-->
| **Densidade de probabilidade $p(x)$** | $P(a < X \le b) = \int_a^b p(x)\,dx$, $p \ge 0$, $\int p = 1$ | $p(r) = 2r$ em $[0, 1]$ ($P(R = r) = 0$) | Representações contínuas, pesos e ruído |

<!--en:591d6529-->
| **CDF e derivada** | $F(x) = P(X \le x) = \int_{-\infty}^x p(t)\,dt$, $F'(x) = p(x)$ | $F(r) = r^2$, $P(R > 0.5) = 1 - 0.5^2 = 0.75$ | Unifica variáveis contínuas, discretas e mistas (ReLU) |

<!--en:a8bfa667-->
| **Amostrador por transformação inversa** | $X = F^{-1}(U)$ para $U \sim \mathrm{Unif}(0, 1)$ tem CDF $F$ | $R = \sqrt{U}$ (mediana $F^{-1}(0.5) \approx 0.707$) | Amostragem de distribuições 1D arbitrárias e calibração |

<!--en:511f91d9-->
| **Esperança e linearidade** | $\mathbb{E}[g(X)] = \int g(x)p(x)\,dx$; $\mathbb{E}[X+Y] = \mathbb{E}[X]+\mathbb{E}[Y]$ | $\mathbb{E}[R] = \int_0^1 2r^2\,dr = 2/3 \approx 0.667$ | Risco empírico não viesado e gradientes de SGD |

<!--en:579e8d8c-->
| **Variância e escala afim** | $\mathrm{Var}(X) = \mathbb{E}[X^2] - \mu^2$; $\mathrm{Var}(cX+d) = c^2\mathrm{Var}(X)$ | $\mathbb{E}[R^2] = 1/2 \implies \mathrm{Var}(R) = 1/18$ | Controle da escala de ativações e normalização de camada |

<!--en:2a4eacc5-->
| **Cotas de Markov e Chebyshev** | $P(X \ge t) \le \mathbb{E}[X]/t$; $P(\|X-\mu\| \ge \alpha\sigma) \le 1/\alpha^2$ | Cauda exata em $2\sigma$: $3.8\% \le 25\%$ (cota) | Garantias de cauda e convergência livres de distribuição |

<!--en:82b9d9ab-->
| **Caudas pesadas (Cauchy)** | Decaimento algébrico $p(x) \sim x^{-(\alpha+1)}$ ($\mathbb{E}[\|X\|^k] = \infty, k \ge \alpha$) | Cauchy ($\alpha=1$): sem média/var, $\bar{X}_n \stackrel{d}{=} X_1$ | Corte de gradiente sob ruído de SGD de cauda pesada |
