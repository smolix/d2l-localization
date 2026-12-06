<!--en:56381601-->
# Distribuições Conjuntas e Transformações

<!--en:2474da82-->
Na :numref:`sec_mdl-random_variables`, reduzimos o lançamento de nosso dardo em um alvo de raio $1$ a um único número: sua distância $R$ até o centro, que tem densidade $2r$. Na realidade, porém, um dardo aterrissa em um ponto dotado tanto de coordenada horizontal $X$ quanto de coordenada vertical $Y$. A maioria das quantidades que modelamos em aprendizado de máquina chega agrupada dessa forma. Uma imagem consiste em milhares de pixels cujos valores dependem uns dos outros, e todo problema de aprendizado supervisionado pareia uma entrada com um alvo. Conhecer isoladamente a densidade de cada variável não basta, pois densidades separadas nada informam sobre como as variáveis se movem juntas.

<!--en:15bbcff8-->
Duas perguntas nos guiam nesta seção. A primeira é o que uma variável informa sobre outra. Se o dardo cair perto do topo do alvo, em $Y=0.9$, então $X$ precisará estar a até $0.44$ da linha central; logo, observar $Y$ certamente informa algo sobre $X$. Ainda assim, surpreendentemente, constataremos que nosso melhor palpite único para $X$ continua sendo $0$ qualquer que seja $Y$, e que a covariância entre as duas coordenadas vale zero. Dependência, previsibilidade e correlação são três noções distintas, e precisamos da densidade conjunta do par para diferenciá-las. A segunda pergunta indaga o que acontece com uma densidade quando transformamos uma variável aleatória, como quando uma camada de rede neural atua sobre sua entrada ou um amostrador remodela ruído uniforme. Já vimos que a distância do dardo pode ser sorteada como $R=\sqrt U$ a partir de uma variável uniforme $U$, e extrair a raiz quadrada transforma uma densidade plana na densidade linear $2r$. Claramente, uma transformação faz mais a uma densidade do que apenas rebatizar seu eixo.

<!--en:b591a8fe-->
Três resultados desta seção sustentarão boa parte do restante do livro: a lei da variância total :eqref:`eq_mdl-tower`, a média condicional como melhor preditor em erro quadrático :eqref:`eq_mdl-best_predictor` e a fórmula de mudança de variáveis :eqref:`eq_mdl-cov_density`. A matriz de covariância e a observação geométrica de que uma correlação é um cosseno podem ser puladas com segurança em uma primeira leitura.

<!--en:e6724ecb-->
## Densidades Conjuntas e Condicionais

<!--en:a253ea56-->
Tudo o que possamos perguntar sobre um par de variáveis aleatórias contínuas fica capturado por uma única função de dois argumentos. Definamos essa função e vejamos em seguida como extrair dela três quantidades essenciais: a distribuição de uma coordenada isoladamente, a distribuição de uma coordenada após a outra ser observada e a média de uma dada a outra, que é o que um modelo de regressão estima.

<!--en:1debf484-->
### Densidades Conjuntas e Marginais

<!--en:fcbb61a4-->
Assim como uma densidade unidimensional mede probabilidade por unidade de comprimento sobre pequenos intervalos, sua contrapartida bidimensional mede probabilidade por unidade de área sobre pequenos quadrados. A *densidade conjunta* $p_{X,Y}$ de um par $(X,Y)$ expressa a probabilidade de cair em um pequeno quadrado de lado $\epsilon$ em $(x,y)$ aproximadamente como sua área multiplicada pela densidade,

<!--en:cd5b1892-->
Tal como em uma dimensão, ladrilhar uma região $\mathcal D$ do plano com tais quadrados conduz à propriedade que adotamos como definição formal: $p_{X,Y}\ge0$ e $P((X,Y)\in\mathcal{D})=\iint_{\mathcal{D}} p_{X,Y}(x,y)\,dx\,dy$, de modo que o volume total sob a densidade conjunta sobre todo o plano vale $1$. Para $n$ variáveis, a mesma definição vale usando caixas $n$-dimensionais e integrais $n$-uplas.

<!--en:ef023486-->
Para o nosso dardo, todas as partes do disco unitário são igualmente prováveis e o alvo tem área $\pi$, de modo que a densidade conjunta vale $p_{X,Y}(x,y)=1/\pi$ dentro do disco e $0$ fora dele. Repare que, embora essa densidade seja constante sobre o disco, ela não pode ser escrita como o produto de uma função de $x$ por uma função de $y$: a borda circular do alvo acopla as duas coordenadas.

<!--en:00669453-->
Com frequência conhecemos uma densidade conjunta, mas nos interessa apenas a distribuição de uma coordenada isoladamente, chamada sua *distribuição marginal*. Uma faixa vertical fina $X\in[x,x+\epsilon]$ tem probabilidade aproximada $\epsilon\,p_X(x)$. Fatiar essa faixa em pequenos quadrados ao longo de $y$ e somar suas probabilidades fornece

<!--en:7811ed48-->
Cancelando um fator de $\epsilon$ e reconhecendo a soma restante como uma soma de Riemann em $y$, obtemos

<!--en:07fa231a-->
Em palavras, a densidade marginal em $x$ é a densidade conjunta integrada ao longo da faixa vertical em $x$, conforme ilustra a :numref:`fig_mdl-prob-marginal`: simplesmente *integramos* a variável de que não precisamos. Para o dardo, a faixa vertical em $x$ atravessa o alvo de $-\sqrt{1-x^2}$ até $\sqrt{1-x^2}$, fornecendo

<!--en:04bde322-->
que descreve um semicírculo. Como verificação rápida, $\int_{-1}^1\sqrt{1-x^2}\,dx$ é a área da metade do disco unitário, $\pi/2$, de modo que $p_X$ integra de fato $1$. Embora a densidade conjunta seja plana, a densidade marginal é curva: uma faixa vertical pelo meio do alvo é mais comprida do que uma próxima da borda.

<!--en:73138f70-->
![Uma densidade conjunta contínua $p_{X,Y}(x,y)$ representada por suas curvas de nível, com uma faixa vertical em $x$ destacada. Integrar a densidade conjunta ao longo dessa faixa, sobre todo $y$, fornece a altura da densidade marginal $p_X(x)$ traçada ao longo do eixo $\mathit{x}$ abaixo. Varrer a faixa em $x$ descreve toda a marginal.](../img/mdl-prob-marginal.svg)

<!--en:7a29a033-->
### Densidades Condicionais e Independência

<!--en:72fa3869-->
Uma vez observado que $Y=y$, como deve mudar nossa densidade para $X$? Para variáveis discretas, a resposta é simplesmente $P(X=x\mid Y=y)=P(X=x,Y=y)/P(Y=y)$. Com densidades contínuas, porém, essa fórmula divide zero por zero porque $P(Y=y)=0$. A saída é o mesmo argumento limite que definiu a densidade em primeiro lugar: condicionamos em uma faixa horizontal fina $Y\in[y,y+\epsilon]$, que possui probabilidade positiva, e fazemos a faixa encolher. Aplicar nossa aproximação por quadrados ao numerador e a regra de uma variável ao denominador fornece

<!--en:91106c9f-->
Dentro da faixa, a probabilidade de um pequeno intervalo em $x$ é seu comprimento $\epsilon$ multiplicado por $p_{X,Y}(x,y)/p_Y(y)$. Essa razão é a probabilidade por unidade de comprimento de $X$ dado $Y=y$, de modo que definimos a *densidade condicional* como

<!--en:87c8fc54-->
Para cada $y$ fixo com $p_Y(y)>0$, trata-se de uma densidade válida em $x$: é não negativa e, pela regra marginal :eqref:`eq_mdl-marginal`, integra $p_Y(y)/p_Y(y)=1$. Geometricamente, fatiamos a densidade conjunta ao longo da reta horizontal $Y=y$ e reescalonamos essa seção transversal para ter área unitária. Para o dardo, a reta horizontal $Y=y$ corta o alvo segundo a corda $[-\sqrt{1-y^2},\sqrt{1-y^2}]$, logo

<!--en:2d9b9396-->
Dado $Y=y$, a posição horizontal $X$ é uniforme ao longo da corda na altura $y$. Como essa corda encolhe à medida que $|y|$ cresce, observar $Y$ altera a distribuição de $X$.

<!--en:edaa42ce-->
Reorganizar a :eqref:`eq_mdl-cond_density` fornece a *regra da cadeia* $p_{X,Y}(x,y)=p_{X\mid Y}(x\mid y)\,p_Y(y)$. Escrever a densidade conjunta das duas formas, $p_{X\mid Y}\,p_Y=p_{Y\mid X}\,p_X$, e explicitar $p_{X\mid Y}$ resulta na *regra de Bayes para densidades*,

<!--en:123add04-->
Assim como fez o teorema de Bayes para variáveis discretas na :numref:`sec_prob`, essa identidade converte um modelo de como $Y$ é gerado a partir de $X$ em uma distribuição sobre $X$ após observar $Y$.

<!--en:ba1fbb35-->
No caso especial em que observar $Y$ nada acrescenta de novo sobre $X$, isto é, $p_{X\mid Y}(x\mid y)=p_X(x)$ sempre que $p_Y(y)>0$, dizemos que as duas variáveis são *independentes* e escrevemos $X\perp Y$. Pela regra da cadeia, independência equivale a dizer que a densidade conjunta se fatora, $p_{X,Y}(x,y)=p_X(x)\,p_Y(y)$ (a menos de conjuntos de probabilidade zero): multiplique por $p_Y(y)$ para ir em um sentido e divida por ela para voltar no outro.

<!--en:f9d096af-->
Intuitivamente, independência significa que a densidade condicional de $X$ é a mesma função de $x$, com a mesma posição e o mesmo formato, em toda altura $y$. Considere a densidade conjunta $p_{X,Y}(x,y)=4xy$ no quadrado unitário $[0,1]^2$. Sua marginal é $p_Y(y)=\int_0^1 4xy\,dx=2y$, o que fornece $p_{X\mid Y}(x\mid y)=4xy/(2y)=2x$ independentemente de $y$, logo $X\perp Y$. O dardo ilustra o caso oposto: sua densidade condicional é uniforme em todo $y$, mas vive sobre uma corda cujo comprimento depende de $y$.

<!--en:7ed1524b-->
Como mostra a :numref:`fig_mdl-prob-conditional-slice`, apresentar o mesmo formato não basta para independência. Para um par correlacionado, as densidades condicionais em três alturas compartilham o mesmo formato, mas têm centros deslocados, de modo que o par é dependente; somente quando a densidade conjunta se fatora todas as três fatias coincidem.

<!--en:58117802-->
![Condicionamento como fatiamento. Esquerda: uma densidade conjunta com três cortes horizontais em $y_0=-1,0,1$. Direita: cada corte renormalizado para área unitária é a densidade condicional $p(x\mid y_0)$. Acima: um par correlacionado; as três condicionais têm o mesmo formato, mas centros deslocados, logo a condicional depende de $y_0$ e o par é dependente. Abaixo: um par cuja conjunta se fatora; as três condicionais coincidem, caracterizando independência.](../img/mdl-prob-conditional-slice.svg)

<!--en:3f2fe5b1-->
A independência também fornece uma fórmula limpa para a densidade de uma soma. Quando $X\perp Y$, o par $(X,X+Y)$ tem densidade conjunta $p_X(x)\,p_Y(s-x)$ em $(x,s)$, e integrar em $x$ pela :eqref:`eq_mdl-marginal` produz a *convolução* $p_{X+Y}(s)=\int p_X(x)\,p_Y(s-x)\,dx$.

<!--en:10cd18d3-->
### Esperança Condicional

<!--en:582e3abf-->
Um modelo de regressão prevê um alvo a partir de uma entrada. Para manter a consistência com a subseção anterior, conservamos $X$ como o alvo e $Y$ como a entrada observada (enquanto o texto principal escreve o par na ordem inversa). O treinamento com perda quadrática busca uma função $h$ que torne $\mathbb{E}[(X-h(Y))^2]$ tão pequena quanto possível. Qual função é a melhor? Dentro de qualquer faixa fina $Y\approx y$, o modelo precisa prever um único número para toda uma dispersão de possíveis alvos. Para qualquer variável aleatória $X$, a constante $c$ mais próxima dela em distância quadrática média é sua média $\mu_X$, pois expandir o quadrado em torno de $\mu_X$ fornece $\mathbb{E}[(X-c)^2]=\textrm{Var}(X)+(\mu_X-c)^2$. Isso sugere prever a média de $X$ dentro de cada faixa. Assim, a *esperança condicional* de $X$ dado $Y=y$ é a média da densidade condicional,

<!--en:5a4ecc3d-->
Trata-se simplesmente da média de $X$ entre todos os resultados com $Y=y$. Conforme $y$ varia, $\mathbb{E}[X\mid Y{=}y]$ define uma função de $y$; avaliada na variável aleatória $Y$, ela torna-se uma variável aleatória $\mathbb{E}[X\mid Y]$ dependente apenas de $Y$. A mesma média por faixa define $\mathbb{E}[g(X,Y)\mid Y{=}y]=\int g(x,y)\,p_{X\mid Y}(x\mid y)\,dx$ para qualquer função $g$. Como um fator $h(Y)$ é constante dentro de cada faixa, ele sai diretamente para fora da esperança condicional:

<!--en:2859c454-->
De modo análogo, a dispersão de $X$ dentro de uma faixa é a *variância condicional* $\textrm{Var}(X\mid Y)=\mathbb{E}[X^2\mid Y]-(\mathbb{E}[X\mid Y])^2$, que nada mais é do que a identidade computacional da variância da :numref:`sec_mdl-random_variables` aplicada dentro de cada faixa.

<!--en:f7bad574-->
Intuitivamente, tomar a média das médias por faixa deve recuperar a média global, e a variância global deve decompor-se na dispersão dentro das faixas somada à dispersão entre elas. Ambas as afirmações são verdadeiras, e a segunda mostra-se especialmente útil.

<!--en:9035992c-->
**Proposição (leis da esperança total e da variância total).** *Sejam $X,Y$ dotadas de densidade conjunta e tenha $X$ variância finita (para pares discretos, valem as mesmas identidades trocando integrais por somas). Então*

<!--en:5037c2b1-->
**Demonstração.** Para a primeira identidade, conhecida como *propriedade da torre*, explicite a esperança interna e aplique a regra da cadeia $p_{X\mid Y}(x\mid y)\,p_Y(y)=p_{X,Y}(x,y)$ para recompor as faixas na densidade conjunta:

<!--en:957b0169-->
Valores de $y$ com $p_Y(y)=0$, nos quais a densidade condicional não está definida, não contribuem para nenhum dos lados porque $Y$ cai ali com probabilidade zero. O mesmo cálculo com $g(x,y)$ no lugar de $x$ fornece $\mathbb{E}\bigl[\mathbb{E}[g(X,Y)\mid Y]\bigr]=\mathbb{E}[g(X,Y)]$. Para a segunda identidade, expanda ambos os termos do lado direito. Aplicar a propriedade da torre a $X^2$ resulta em

<!--en:a167c9e7-->
Aplicar $\textrm{Var}(Z)=\mathbb{E}[Z^2]-(\mathbb{E}[Z])^2$ (:numref:`sec_mdl-random_variables`) à variável aleatória $\mathbb{E}[X\mid Y]$, cuja média vale $\mathbb{E}[X]$ pela propriedade da torre, fornece

<!--en:486712b7-->
Somando as duas expressões, o termo intermediário $\mathbb{E}[(\mathbb{E}[X\mid Y])^2]$ se cancela, restando $\mathbb{E}[X^2]-\mathbb{E}[X]^2=\textrm{Var}(X)$. $\blacksquare$

<!--en:8c199b27-->
A segunda identidade é muitas vezes chamada *lei de Eva*, em alusão ao padrão E, V, V, E em seu lado direito. Ela divide a variância total de $X$ em duas parcelas: a variância média dentro de cada faixa, que conhecer $Y$ jamais pode eliminar, e a variância das próprias médias por faixa, que é a fração explicada por $Y$. Estatísticos usam essa decomposição para atribuir variação nos dados a grupos sob o nome de análise de variância. Como mostramos agora, a mesma decomposição resolve também nossa pergunta sobre regressão.

<!--en:1ef63c3b-->
**Proposição (a média condicional é o melhor preditor em erro quadrático).** *Tenha $X$ variância finita e seja $h$ qualquer função com $\mathbb{E}[h(Y)^2]<\infty$. Então*

<!--en:5a6743c0-->
**Demonstração.** Escreva $m(Y)=\mathbb{E}[X\mid Y]$ e decomponha o erro de previsão em duas partes, $X-h(Y)=(X-m(Y))+(m(Y)-h(Y))$. Elevar ao quadrado produz dois termos quadráticos e um termo cruzado, sendo que apenas o termo cruzado exige cuidado. A esperança do primeiro quadrado é $\mathbb{E}[\textrm{Var}(X\mid Y)]$ pela propriedade da torre. O termo cruzado $2(X-m(Y))(m(Y)-h(Y))$ tem média condicional nula: o fator $m(Y)-h(Y)$ depende apenas de $Y$ e sai da média na faixa, restando $\mathbb{E}[X-m(Y)\mid Y]=m(Y)-m(Y)=0$. Pela propriedade da torre, sua média global também vale zero. $\blacksquare$

<!--en:90709fae-->
Observe os dois termos à direita. O primeiro não depende em nada de $h$, enquanto o segundo é não negativo e anula-se quando $h(Y)=\mathbb{E}[X\mid Y]$. Assim, a média condicional é o preditor ótimo sob erro quadrático, e nenhum preditor pode atingir erro quadrático esperado menor do que a variância média dentro das faixas. Uma rede treinada com perda quadrática estima, portanto, $\mathbb{E}[\textrm{target}\mid\textrm{input}]$, que é exatamente como a :numref:`sec_linear_regression` interpreta seu modelo (escrito ali como $\mathbb{E}[y\mid\mathbf x]$).

<!--en:07ca21b7-->
Dois exemplos tornam concreta essa decomposição. Primeiro, volte ao dardo e tente prever $X$ a partir de $Y$. Dado $Y=y$, a coordenada horizontal $X$ é uniforme em uma corda simétrica em torno de $0$, logo $\mathbb{E}[X\mid Y=y]=0$. Uma variável uniforme em um intervalo de semilargura $w$ tem variância $w^2/3$, o que fornece $\textrm{Var}(X\mid Y=y)=(1-y^2)/3$. Por simetria, $\mathbb{E}[X^2]=\mathbb{E}[Y^2]=\tfrac12\mathbb{E}[R^2]=\tfrac14$, de modo que a lei de Eva resulta em

<!--en:13234ce1-->
Toda a variância permanece no termo não explicado. Conhecer $Y$ estreita a faixa possível de $X$ sem jamais deslocar seu centro; logo, o melhor preditor em erro quadrático de $X$ a partir de $Y$ é a constante $0$, embora $X$ e $Y$ sejam dependentes.

<!--en:0dc9e2c4-->
Como segundo exemplo, sorteie um rótulo binário $Z$ igual a $1$ com probabilidade $0.2$ e a $0$ com probabilidade $0.8$. Dado $Z=1$, sorteie $X$ da distribuição normal $\mathcal N(3,1)$ com média $3$ e variância $1$; dado $Z=0$, sorteie $X$ de $\mathcal N(-1,1)$. Essa mistura produz a densidade bimodal da :numref:`fig_mdl-prob-pdf-area`. Sua média global é $0.2\cdot3+0.8\cdot(-1)=-0.2$. Dentro de cada componente a variância vale $1$, logo $\mathbb{E}[\textrm{Var}(X\mid Z)]=1$. Entre as componentes, $\mathbb{E}[X\mid
Z]$ assume os valores $3$ e $-1$, cuja variância é $0.2\cdot0.8\cdot(3-(-1))^2=2.56$. A variância total é portanto $3.56$, e o rótulo $Z$ explica $2.56/3.56=72\%$ dela. Em uma amostra de um milhão de sorteios, os termos empíricos dentro das componentes e entre as componentes cairão perto de $1$ e $2.56$. Antes de executar o código, pergunte-se: a soma deles coincidirá com a variância amostral apenas aproximadamente, ou exatamente?

<!--en:a52a0cbd-->
Exatamente. Cada parcela fica próxima de seu valor teórico ($1$ e $2.56$), com ruído amostral na terceira casa decimal, mas a soma de ambas coincide com a variância amostral em toda execução até o arredondamento no último dígito impresso. A lei de Eva é uma identidade exata para a própria amostra, com as frações e variâncias empíricas dos grupos fazendo o papel de probabilidades e variâncias condicionais.

<!--en:ff696632-->
## Covariância e Correlação

<!--en:2a06d896-->
A média condicional descreve como a média de $X$ varia com $Y$, sendo portanto toda uma função. Muitas vezes preferimos um único número-resumo: $X$ e $Y$ tendem a assumir valores grandes juntas, ou uma tende a ser grande quando a outra é pequena? A covariância é esse número. Ela apresenta duas limitações que o restante desta seção trata ou evidencia: carrega as unidades de ambas as variáveis, algo que a correlação elimina, e detecta apenas tendências retilíneas, o que nenhum reescalonamento corrige.

<!--en:a98ec867-->
### Covariância

<!--en:726f2b3e-->
A :numref:`sec_prob` definiu a *covariância* como o produto esperado dos dois desvios em relação às respectivas médias. Para variáveis discretas $X,Y$ assumindo $(x_i,y_j)$ com probabilidade $p_{ij}$, ela vale

<!--en:84c48a11-->
em que a segunda forma decorre da expansão do produto, tal como na forma computacional da variância. Em particular, $\textrm{Cov}(X,X)=\textrm{Var}(X)$. Ao longo de toda esta seção supomos ambas as variâncias finitas; como $|xy|\le(x^2+y^2)/2$, a esperança de $XY$ tem existência garantida.

<!--en:7c52a5eb-->
Como exemplo concreto, sejam $X\in\{1,3\}$ e $Y\in\{-1,3\}$ com probabilidades conjuntas

<!--en:2b28a8d8-->
para um parâmetro $\theta\in[0,1]$. Vamos nos referir a este caso como o *exemplo das quatro células*. Cada variável assume seus dois valores com probabilidade $\tfrac12$, logo $\mu_X=2$ e $\mu_Y=1$. A esperança do produto é

<!--en:bc3285a4-->
o que fornece $\textrm{Cov}(X,Y)=4\theta-2$: vale $+2$ em $\theta=1$, $-2$ em $\theta=0$ e $0$ em $\theta=\tfrac12$.

<!--en:eb468ba1-->
Para variáveis contínuas com densidade conjunta, a soma converte-se em uma integral dupla,

<!--en:2c8bb2ea-->
tomando a média do produto dos desvios sob a densidade conjunta. Para o nosso dardo, ambas as coordenadas têm média $0$ e $\textrm{Cov}(X,Y)=\mathbb{E}[XY]=\frac1\pi\iint_{\textrm{disk}}xy\,dx\,dy=0$, porque o integrando é ímpar em $x$ enquanto o disco é simétrico. Ainda assim, $X$ e $Y$ são dependentes, como mostraram as cordas decrescentes. A covariância procura apenas uma tendência linear, e a dependência circular do dardo não possui nenhuma; logo, covariância nula não implica independência (a :numref:`sec_prob` traz um exemplo discreto, $Y=X^2$). A :numref:`fig_mdl-prob-dart-three-questions` mostra ambos os fatos no disco.

<!--en:28d5f140-->
![As coordenadas do dardo são dependentes, mas imprevisíveis em média e não correlacionadas. (a) A corda na altura $Y=0.9$ restringe $X$ a $|X|\le0.44$, enquanto uma corda próxima do meio é bem mais longa, logo $X$ depende de $Y$. Toda corda é centrada em $x=0$ (pontos verdes), de modo que $\mathbb{E}[X\mid Y]=0$. (b) O produto $xy$ é positivo em dois quadrantes e negativo nos outros dois, todos de mesma área, logo $\mathrm{Cov}(X,Y)=0$.](../img/mdl-prob-dart-three-questions.svg)

<!--en:e772bdfc-->
A covariância carrega também as unidades de ambas as variáveis. Na :numref:`fig_mdl-prob-covariance`, a linha inferior traça exatamente os mesmos sorteios da linha superior, mas com $Y$ expresso em centavos em vez de dólares. Toda covariância amostral salta por um fator de $100$, embora nenhuma das nuvens de pontos mude de formato. Sem as unidades, apenas o sinal de uma covariância tem significado; o coeficiente de correlação a seguir elimina completamente as unidades.

<!--en:816b821d-->
![Linha superior: nuvens de dispersão de pares $(X,Y)$ com covariância ajustada negativa, nula e positiva (da esquerda para a direita), com $Y$ em dólares: covariância negativa inclina a nuvem para baixo e à direita, covariância nula a mantém arredondada, covariância positiva a inclina para cima e à direita. Linha inferior: os mesmos sorteios com $Y$ expresso em centavos. Toda covariância amostral é multiplicada por $100$, enquanto a correlação $\rho$ de cada painel (no canto superior) permanece inalterada: a magnitude da covariância carrega unidades; apenas seu sinal independe de escala.](../img/mdl-prob-covariance.svg)

<!--en:750af7e0-->
A covariância é linear em cada argumento. Somar uma constante desloca na mesma medida tanto a variável quanto sua média, de modo que translações cancelam-se nos desvios, enquanto fatores multiplicativos saem diretamente: $\textrm{Cov}(cX+d,Y)=c\,\textrm{Cov}(X,Y)$. Da mesma forma, o desvio de uma soma é a soma dos desvios, logo $\textrm{Cov}(X+Z,Y)=\textrm{Cov}(X,Y)+\textrm{Cov}(Z,Y)$ pela linearidade da esperança, valendo as mesmas regras na segunda entrada. Além disso, variáveis independentes têm sempre covariância zero: sempre que a densidade conjunta se fatora, a integral dupla de $\mathbb{E}[XY]$ separa-se em $\mathbb{E}[X]\,\mathbb{E}[Y]$.

<!--en:313a8bc3-->
A covariância completa também a regra para a variância de uma soma. Escreva $\tilde X=X-\mu_X$ e $\tilde Y=Y-\mu_Y$. Por linearidade, $X+Y$ tem média $\mu_X+\mu_Y$ e, portanto, desvio $\tilde X+\tilde Y$. Expandir $\mathbb{E}[(\tilde X+\tilde Y)^2]=\mathbb{E}[\tilde X^2]+2\,\mathbb{E}[\tilde X\tilde Y]+\mathbb{E}[\tilde Y^2]$ fornece

<!--en:e96298d3-->
Quando $X$ e $Y$ são independentes, a covariância se anula e as variâncias simplesmente se somam.

<!--en:b629c7a5-->
A consequência mais importante dessa regra aparece quando calculamos a média de muitos sorteios. Expandir da mesma forma o quadrado de uma soma de $n$ desvios produz $\textrm{Var}(\sum_i X_i)=\sum_i\sum_j\textrm{Cov}(X_i,X_j)$. Suponha que $X_1,\ldots,X_n$ sejam independentes com variância comum $\sigma^2$. Todo termo cruzado se anula, de modo que a soma tem variância $n\sigma^2$, e reescalonar por $c=1/n$ divide essa variância por $n^2$. A média $\bar X_n=\frac1n\sum_{i=1}^n X_i$ tem, portanto, variância

<!--en:863fd8b9-->
Tomar a média de $n$ sorteios independentes divide a variância por $n$ e o desvio padrão por $\sqrt n$: para reduzir pela metade o erro típico, são necessários quatro vezes mais sorteios. Esse escalonamento $\sigma/\sqrt n$ sustenta toda estimativa de *Monte Carlo*, na qual uma média de amostras simuladas substitui uma esperança (:numref:`subsec_mdl-monte-carlo`). Para o nosso dardo, a distância média de $n$ lançamentos independentes tem variância $1/(18n)$, de modo que $556$ dardos bastam para reduzir seu desvio padrão a $0.01$. Repare que a taxa $\sigma/\sqrt n$ requer variância finita. Já a própria *lei dos grandes números*, segundo a qual $\bar X_n$ converge para a média, exige apenas média finita (:numref:`sec_mdl-statistics`). A distribuição de Cauchy não possui nem uma nem outra, e médias de seus sorteios jamais se estabilizam por maior que $n$ se torne.

<!--en:41986c8e-->
### Correlação

<!--en:e20db842-->
Saber se a covariância $4\theta-2$ em nosso exemplo das quatro células conta como grande depende das unidades de $X$ e $Y$. Para eliminar as unidades, dividimos pelos dois desvios padrão, que carregam exatamente as mesmas unidades. O *coeficiente de correlação* é

<!--en:ede3a592-->
A :numref:`sec_prob` afirmou que $\rho$ está sempre situado entre $-1$ e $1$. Demonstremos essa cota e vejamos exatamente quando vale a igualdade.

<!--en:f64523fb-->
**Proposição (cota da correlação).** *Para quaisquer $X,Y$ com variâncias finitas e não nulas, vale $-1\le\rho(X,Y)\le 1$. A igualdade ocorre se e somente se $Y=cX+d$ com probabilidade um para constantes $c\ne0$ e $d$, tendo-se $\rho=1$ quando $c>0$ e $\rho=-1$ quando $c<0$.*

<!--en:a6e1aa68-->
**Demonstração.** Uma variância nunca é negativa, logo $\textrm{Var}(tX+Y)\ge 0$ para todo $t$ real. Aplicar a regra da variância de uma soma e a regra de escala afim transforma isso em uma expressão quadrática em $t$,

<!--en:b48674cd-->
Uma quadrática com coeficiente líder positivo que nunca fica abaixo de zero pode ter no máximo uma raiz real, de modo que seu discriminante precisa ser não positivo:

<!--en:537f55d7-->
Dividir ambos os lados por $\sigma_X^2\sigma_Y^2$ fornece $\rho^2\le 1$. Se $\rho^2=1$, o discriminante se anula e a quadrática tem uma raiz dupla $t^\star$ satisfazendo $\textrm{Var}(t^\star X+Y)=0$. Uma variável aleatória de variância nula é constante com probabilidade um, logo $Y=-t^\star X+d$ com probabilidade um, sendo $t^\star\ne0$ porque $\textrm{Var}(Y)>0$. Reciprocamente, se $Y=cX+d$ com $c\ne0$, então $\textrm{Cov}(X,Y)=c\,\textrm{Var}(X)$ e $\sigma_Y=|c|\sigma_X$, resultando em $\rho=c/|c|=\pm1$. $\blacksquare$

<!--en:527cc035-->
A correlação mede quão estreitamente $X$ e $Y$ se concentram ao longo de uma reta, juntamente com o sinal da inclinação dessa reta, mas ignora a magnitude da inclinação: $Y=0.5X$ e $Y=2X$ têm ambas $\rho=1$. No exemplo das quatro células, $\sigma_X=1$ e $\sigma_Y=2$, logo $\rho=(4\theta-2)/2=2\theta-1$, varrendo de $-1$ a $1$ conforme $\theta$ vai de $0$ a $1$. A :numref:`fig_mdl-prob-correlation` destaca dois pontos cegos de $\rho$: duas nuvens de pontos com a mesma correlação mas inclinações diferentes, e uma nuvem situada sobre uma parábola cuja correlação é zero.

<!--en:e110444f-->
![A correlação mede a concentração em torno de uma relação linear e seu sinal, não sua inclinação: (a) e (b) têm o mesmo $\rho\approx0.9$ nas inclinações $0.5$ e $2$. Ela também deixa escapar relações não lineares: em (c), $Y$ é uma função de $X$ e $\rho\approx0$.](../img/mdl-prob-correlation.svg)

<!--en:0a865223-->
Repare que a demonstração acima é a prova clássica da desigualdade de Cauchy–Schwarz $|\mathbf u^\top\mathbf v|\le\|\mathbf u\|\,\|\mathbf v\|$, e isso não é coincidência: a correlação é literalmente um cosseno. No espaço das variáveis aleatórias de média zero e variância finita, o produto esperado atua como um produto interno (identificando duas variáveis quando coincidem com probabilidade um). Para as variáveis centradas $\tilde X$ e $\tilde Y$, esse produto interno é $\langle \tilde X,\tilde Y\rangle=\mathbb{E}[\tilde X\tilde Y]=\textrm{Cov}(X,Y)$, o comprimento induzido é o desvio padrão $\|\tilde X\|=\sqrt{\mathbb{E}[\tilde X^2]}=\sigma_X$, e a correlação é o cosseno $\langle \tilde X,\tilde Y\rangle/(\|\tilde X\|\,\|\tilde Y\|)$. Geometricamente, variáveis não correlacionadas são ortogonais, e $\rho=\pm1$ significa que são paralelas.

<!--en:886db974-->
### A Matriz de Covariância

<!--en:b0501049-->
Quando acompanhamos $n$ variáveis ao mesmo tempo, há uma covariância para cada par, e a forma natural de organizá-las é em uma matriz. Para um vetor aleatório $\mathbf X=(X_1,\ldots,X_n)^\top$ com média $\boldsymbol\mu$, a *matriz de covariância* é o produto externo esperado do desvio consigo mesmo,

<!--en:36a0bb8b-->
Sua diagonal guarda as variâncias individuais, enquanto os elementos fora da diagonal guardam as covariâncias par a par. Como $\textrm{Cov}(X_i,X_j)=\textrm{Cov}(X_j,X_i)$, a matriz é simétrica. Ela também é semidefinida positiva: para qualquer vetor fixo $\mathbf a$, a projeção escalar $\mathbf a^\top\mathbf X=\sum_i a_iX_i$ tem desvio $\mathbf a^\top(\mathbf X-\boldsymbol\mu)$, logo

<!--en:3eb12e1b-->
Em palavras, a forma quadrática $\mathbf a^\top\boldsymbol\Sigma\,\mathbf a$ é simplesmente a variância dos dados projetados na direção $\mathbf a$, e uma variância nunca pode ser negativa. Para o dardo, $\boldsymbol\Sigma=\operatorname{diag}(\tfrac14,\tfrac14)$: suas coordenadas são não correlacionadas e igualmente dispersas. Mais adiante no livro, os autovetores de $\boldsymbol\Sigma$ reaparecem como as direções da análise de componentes principais (:numref:`sec_mdl-svd-low-rank`) e como os eixos das curvas de nível elípticas da gaussiana multivariada (:numref:`sec_mdl-distributions`).

<!--en:e6e593f6-->
## Transformações de Variáveis Aleatórias

<!--en:9f747979-->
O aprendizado de máquina transforma variáveis aleatórias constantemente: uma função de ativação atua sobre uma pré-ativação, um amostrador remodela ruído uniforme e um fluxo normalizador deforma uma gaussiana simples em uma distribuição de dados complexa. Se $X$ tem uma densidade conhecida e definimos $Y=g(X)$, qual é a densidade de $Y$?

<!--en:f2fd984e-->
### A Regra Unidimensional

<!--en:70961cd6-->
O primeiro palpite que você poderia tentar, $p_Y(y)=p_X(g^{-1}(y))$, está errado, e nosso dardo já mostra o porquê. Sua distância pode ser gerada como $R=\sqrt U$ com $U$ uniforme em $[0,1]$, mas essa aplicação transforma a densidade plana de $U$ na densidade inclinada $2r$. A razão é que a massa de probabilidade, e não a altura da densidade, é conservada sob uma transformação. Um intervalo estreito de largura $\Delta x$ em torno de $x$ carrega probabilidade de cerca de $p_X(x)\,\Delta x$, e $g$ o leva a um intervalo de largura de cerca de $\Delta y=|g'(x)|\,\Delta x$ em torno de $y=g(x)$, que deve carregar a mesma probabilidade:

<!--en:2737084e-->
Onde quer que $g$ estique a reta, a mesma probabilidade se espalha por um intervalo mais largo, de modo que a densidade deve diminuir pelo fator de estiramento $|g'(x)|$; onde quer que $g$ comprima a reta, a densidade deve aumentar. A :numref:`fig_mdl-prob-change-of-variables` ilustra essas duas faixas de mesma área para $Y=e^X$.

<!--en:179dff8f-->
![Mudança de variáveis. Um intervalo de largura $\Delta x$ sob $p_X$ (abaixo) é mapeado por $g$ em um intervalo de largura $\Delta y=g'(x)\,\Delta x$ sob $p_Y$ (à esquerda). As duas áreas sombreadas representam a mesma probabilidade, de modo que onde $g$ estica ($\Delta y>\Delta x$) a densidade $p_Y$ deve ser menor pelo fator $|g'(x)|$. Aqui $X\sim\mathcal N(0,1)$ e $Y=e^X$.](../img/mdl-prob-change-of-variables.svg)

<!--en:08601335-->
**Proposição (mudança de variáveis em uma dimensão).** *Seja $X$ uma variável com densidade $p_X$ contínua em um intervalo aberto $I$ com $P(X\in I)=1$, e seja $g:I\to\mathbb{R}$ continuamente diferenciável com $g'\ne0$ em $I$, de modo que $g$ seja estritamente monótona e injetora. Então $Y=g(X)$ tem a densidade*

<!--en:c5c32fc8-->
*no intervalo $g(I)$, e $0$ fora dele.*

<!--en:bdb7ea7b-->
**Demonstração.** Suponha primeiro que $g$ seja crescente. Então $g(X)\le y$ vale precisamente quando $X\le g^{-1}(y)$, de modo que as funções de distribuição acumulada satisfazem $F_Y(y)=F_X(g^{-1}(y))$ para $y\in g(I)$. Diferenciando pela regra da cadeia e usando $F_X' = p_X$ (:numref:`sec_mdl-random_variables`), obtemos $p_Y(y)=p_X(g^{-1}(y))\,\frac{dg^{-1}}{dy}(y)$. Se, em vez disso, $g$ for decrescente, então $g(X)\le y$ vale quando $X\ge g^{-1}(y)$, de modo que $F_Y(y)=1-F_X(g^{-1}(y))$. Sua derivada introduz um sinal de menos, que cancela o sinal negativo de $dg^{-1}/dy$; tomar o valor absoluto cobre ambos os casos de uma só vez. Em qualquer caso, $F_Y$ é continuamente diferenciável em $g(I)$, que concentra toda a probabilidade, logo, pelo teorema fundamental do cálculo, sua derivada é uma densidade de $Y$. $\blacksquare$

<!--en:93dc33ff-->
Em palavras, a nova densidade em $y$ é a densidade antiga avaliada no ponto que é levado em $y$, multiplicada pelo fator de compressão local da aplicação inversa. Como $dg^{-1}/dy=1/g'(x)$ em $x=g^{-1}(y)$, esse é exatamente o mesmo fator $1/|g'(x)|$ que obtivemos pelo argumento de estiramento.

<!--en:8eecd991-->
A amostragem por transformação inversa é uma mudança de variáveis, e a regra recupera imediatamente a densidade da distância do dardo a partir de seu amostrador. Tome $X=U$ uniforme em $I=(0,1)$ e $g(u)=\sqrt u$, de modo que $g^{-1}(r)=r^2$ e $|dg^{-1}/dr|=2r$. A :eqref:`eq_mdl-cov_density_1d` fornece $p_R(r)=1\cdot 2r$, a densidade da distância do dardo.

<!--en:0c493b73-->
Quando $g$ não é injetora, vários pontos de entrada podem ser mapeados na mesma saída $y$, e suas contribuições de probabilidade simplesmente se somam:

<!--en:a4578f88-->
para valores $y$ com um número finito de pré-imagens, cada uma satisfazendo $g'(x)\ne0$. Para $Y=X^2$ e $y>0$, as duas pré-imagens $\pm\sqrt y$ têm ambas $|g'|=2\sqrt y$, logo $p_Y(y)=[p_X(\sqrt y)+p_X(-\sqrt y)]/(2\sqrt y)$. A hipótese $g'\ne0$ realmente importa. A ativação ReLU tem $g'=0$ em toda a semirreta negativa $(-\infty,0)$, colapsando toda essa massa no único ponto $0$ e produzindo um átomo pontual em vez de uma densidade pura (Exercício :exref:`ex_mdl-random-variables-rectified-gaussian`).

<!--en:de8b3d37-->
Como exemplo resolvido, seja $X\sim\mathcal N(0,1)$ com a densidade normal padrão $p_X(x)=e^{-x^2/2}/\sqrt{2\pi}$, e defina $Y=e^X$. Aqui $g^{-1}(y)=\log y$ e $|dg^{-1}/dy|=1/y$ para $y>0$, de modo que a regra de mudança de variáveis produz a densidade *log-normal*

<!--en:d034beba-->
O fator inicial $1/y$ é a correção de mudança de variáveis. Igualar a zero a derivada de $\log p_Y(y)=-\log y-\tfrac12(\log y)^2+\textrm{const}$ resulta em $\log y=-1$, de modo que a densidade verdadeira atinge o pico em $y=e^{-1}\approx0.368$. Em contrapartida, o palpite ingênuo $p_X(\log y)$ atinge o pico em $y=1$ e nem sequer é uma densidade válida: substituindo $y=e^x$, sua área total é $\int p_X(x)\,e^x\,dx=\mathbb{E}[e^X]=e^{1/2}\approx1.65$ (completar o quadrado fornece $x-x^2/2=\tfrac12-\tfrac12(x-1)^2$).

<!--en:c2636c59-->
O mesmo cálculo fornece todos os momentos $\mathbb{E}[Y^k]=\mathbb{E}[e^{kX}]=e^{k^2/2}$, todos eles finitos. Ainda assim, a cauda superior $P(Y>t)=P(X>\log t)$ decai mais lentamente do que qualquer exponencial em $t$. Portanto, a distribuição log-normal tem cauda pesada, mas, diferentemente da distribuição de Cauchy, ainda possui momentos finitos de todas as ordens.

<!--en:1320db2a-->
Vamos traçar um histograma de $10^5$ amostras de $e^X$ ao lado de ambas as curvas candidatas. Já sabemos que a curva ingênua delimita $0.65$ de área em excesso; antes de olhar para a figura, tente adivinhar onde esse excesso se concentra.

<!--en:329a728b-->
O histograma acompanha de perto a densidade log-normal a menos do ruído amostral, com seu pico bem à esquerda de $y=1$, próximo de $e^{-1}$. A curva ingênua coloca o pico no lugar errado: como ela é igual à densidade verdadeira multiplicada por $y$, fica abaixo dos dados para $y<1$ e sobe acima deles para $y>1$, por um fator que continua crescendo ao longo da cauda.

<!--en:79b80949-->
### A Regra Multivariada

<!--en:81674f5d-->
Em várias dimensões, uma transformação estica áreas e volumes em vez de comprimentos, de modo que o fator de estiramento se torna um determinante. Comece pelo caso mais simples, uma aplicação linear $\mathbf Y=\mathbf A\mathbf X$ com $\mathbf A=\operatorname{diag}(2,3)$. Essa aplicação transforma um quadrado unitário em um retângulo $2\times3$ de área $6=\det\mathbf A$. Como o retângulo deve carregar a mesma probabilidade que o quadrado original, a densidade de $\mathbf Y$ deve ser um sexto da densidade de $\mathbf X$ no ponto correspondente: $p_{\mathbf Y}(\mathbf y)=p_{\mathbf X}(\mathbf A^{-1}\mathbf y)/6$.

<!--en:38bbf485-->
Para uma aplicação não linear, o estiramento local varia de ponto para ponto, e o teorema de mudança de variáveis para integrais múltiplas dá conta disso (:numref:`sec_mdl-integral_calculus`). Seja $g$ uma bijeção continuamente diferenciável entre duas regiões de $\mathbb{R}^n$ com inversa continuamente diferenciável, e escreva $J_{g^{-1}}$ para a matriz jacobiana das derivadas parciais da inversa. Localmente, $g^{-1}$ escala o volume por $|\det J_{g^{-1}}|$, de modo que substituir $\mathbf x=g^{-1}(\mathbf y)$ em uma integral sobre a pré-imagem de uma região $\mathcal D$ fornece

<!--en:01b39b8d-->
Agora seja $\mathbf Y=g(\mathbf X)$. O evento $\mathbf Y\in\mathcal D$ é o mesmo que o evento $\mathbf X\in g^{-1}(\mathcal D)$, de modo que aplicar o teorema com $f=p_{\mathbf X}$ produz

<!--en:922bb96c-->
O integrando à direita é, portanto, a densidade de $\mathbf Y$:

<!--en:72f6d9cf-->
A segunda linha usa $J_{g^{-1}}(\mathbf y)=J_g(\mathbf x)^{-1}$. Passar uma amostra por $g$ simplesmente subtrai o logaritmo do estiramento local de volume de sua log-densidade. Como $\log|\det(J_2 J_1)| = \log|\det J_1| + \log|\det J_2|$, uma composição de aplicações subtrai a soma de seus log-determinantes. Esse é exatamente o mecanismo pelo qual os *fluxos normalizadores* calculam verossimilhanças exatas: eles empilham camadas invertíveis cujos log-determinantes são baratos de avaliar :cite:`rezende2015variational`, e a :numref:`sec_mdl-continuous-normalizing-flows` constrói um fluxo cujas camadas são os passos de uma equação diferencial. O Exercício :exref:`ex_mdl-random-variables-affine-coupling` implementa uma camada de acoplamento do zero.

<!--en:7014b062-->
Nosso dardo oferece uma última ilustração. Descreva sua posição em coordenadas polares, a distância $R$ e o ângulo $\Theta$, por meio de $(x,y)=(r\cos\theta,r\sin\theta)$. O determinante jacobiano dessa aplicação de $(r,\theta)$ em $(x,y)$ é $\cos\theta\cdot r\cos\theta-(-r\sin\theta)\sin\theta=r$, de modo que a regra multivariada produz

<!--en:592f35e2-->
A densidade conjunta se fatora de forma limpa. O ângulo $\Theta$ é uniforme em $[0,2\pi)$, a distância $R$ recupera mais uma vez a densidade $2r$ (agora diretamente de um jacobiano), e as duas variáveis são independentes. Em coordenadas cartesianas, as coordenadas $X$ e $Y$ do dardo eram dependentes; no sistema de coordenadas adequado, exatamente o mesmo dardo é descrito por duas variáveis independentes.

<!--en:94f299eb-->
Esta seção deixa em aberto uma questão central sobre médias. Já sabemos que a média de $n$ sorteios independentes tem variância $\sigma^2/n$ :eqref:`eq_mdl-var_mean`, mas ainda não conhecemos sua distribuição. A desigualdade de Chebyshev (:numref:`sec_mdl-random_variables`) transforma essa variância em uma cota de $\sigma^2/(n\epsilon^2)$ sobre a probabilidade de a média errar por $\epsilon$ ou mais; contudo, para sorteios limitados ou gaussianos, essa cota é pessimista demais: a probabilidade real de erro cai exponencialmente rápido com $n$. Determinaremos de qual distribuição uma média se aproxima na :numref:`subsec_mdl-gaussian-clt` e estabeleceremos a taxa de decaimento exponencial na :numref:`sec_mdl-concentration-generalization`. Antes de enfrentar qualquer um dos dois problemas, porém, precisamos de um catálogo de distribuições mais rico do que apenas o dardo.

<!--en:30ac03ff-->
## Resumo

<!--en:7fb01995-->
Densidades marginais surgem ao integrar as variáveis desnecessárias, e densidades condicionais surgem ao fatiar a densidade conjunta ao longo de uma faixa estreita e renormalizar. A média condicional é o preditor ótimo de erro quadrático, e a lei da variância total divide a variância de uma variável entre a parte explicada pela variável condicionante e a parte que ela não consegue explicar. Covariância e correlação medem associação linear em vez de dependência geral, e tirar a média de $n$ sorteios independentes com variância finita reduz a variância para $\sigma^2/n$. Sob uma aplicação invertível suave, uma densidade é dividida pelo estiramento local de volume, dado pelo valor absoluto do determinante jacobiano. Nosso dardo reúne todas essas ideias: suas coordenadas cartesianas são dependentes porém não correlacionadas, enquanto em coordenadas polares elas se tornam duas variáveis independentes.

<!--en:2294243a-->
## Exercícios

<!--en:6d404002-->
1. **Não correlacionadas, mas dependentes.** O branqueamento, por exemplo com os componentes principais da :numref:`sec_mdl-svd-low-rank`, torna as coordenadas não correlacionadas. O par a seguir possui coordenadas gaussianas e covariância nula. Seja $X \sim \mathcal{N}(0, 1)$, seja $S$ um sinal aleatório independente de $X$ com $P(S = 1) = P(S = -1) = \tfrac12$, e seja $Y = SX$.
    1. Mostre que $Y \sim \mathcal{N}(0, 1)$ calculando sua função de distribuição acumulada, e que $\textrm{Cov}(X, Y) = 0$.
    1. Compare $P(|X| \le 1, |Y| \le 1)$ com $P(|X| \le 1)\,P(|Y| \le 1)$. As variáveis $X$ e $Y$ são independentes?
    1. Mostre que $X + Y$ possui um átomo em $0$, de modo que $X + Y$ não é gaussiana. Com probabilidade um, o ponto $(X, Y)$ pertence a uma das duas retas $y = \pm x$, e uma integral dupla sobre uma reta vale zero, porque uma reta não tem área. Conclua que o par $(X, Y)$ não possui densidade conjunta, embora cada coordenada possua uma.
   :exlabel:`ex_mdl-random-variables-uncorrelated-dependent`

<!--en:75527cf1-->
1. **Média de estimativas correlacionadas.** O texto deduz $\textrm{Var}(\bar X_n) = \sigma^2/n$ para sorteios independentes. Médias de estimativas dependentes se comportam de maneira diferente.
    1. Sejam $Y_1, \ldots, Y_n$ variáveis cada uma com variância $\sigma^2$ e correlação $\rho$ entre cada par, como poderiam ser as previsões de $n$ membros de um comitê treinados nos mesmos dados. Mostre que

       $$\textrm{Var}\Bigl(\frac1n\sum_{i=1}^n Y_i\Bigr) = \sigma^2\Bigl(\rho + \frac{1-\rho}{n}\Bigr).$$

       O que a média alcança quando $n \to \infty$?
    1. Use $\mathbf{a}^\top \boldsymbol\Sigma\, \mathbf{a} \ge 0$ para a matriz de covariância $\boldsymbol\Sigma$ de $Y_1, \ldots, Y_n$ para mostrar que $\rho \ge -1/(n-1)$. Dê exemplos de variáveis que atingem essa cota.
   :exlabel:`ex_mdl-random-variables-using-textrmvar-x-y`

<!--en:82ac0693-->
1. [code] **Sigmoide de uma gaussiana.** Seja $X \sim \mathcal{N}(0, s^2)$ a pré-ativação de uma unidade sigmoide, e seja $Y = \operatorname{sigmoid}(X)$, cuja inversa é $\operatorname{logit}(y) = \log\bigl(y/(1-y)\bigr)$.
    1. Use a :eqref:`eq_mdl-cov_density_1d` para encontrar a densidade $p_Y$ em $(0, 1)$.
    1. Para quais valores de $s$ o ponto $y = \tfrac12$ é um mínimo local de $p_Y$? Escrever $\log p_Y$ como função de $z = \operatorname{logit}(y)$ simplifica o cálculo.
    1. Modifique a célula `#random-variables-change-of-variables` para comparar um histograma de $Y$ com $p_Y$ para $s \in \{1, \sqrt{2}, 3\}$. O que o histograma em $s = 3$ implica para a derivada $\operatorname{sigmoid}'(X) = Y(1 - Y)$, pela qual a retropropagação passa o gradiente dessas unidades?
   :exlabel:`ex_mdl-random-variables-sigmoid-gaussian`

<!--en:bcd94d31-->
1. **Variância explicada.** ● Um modelo de regressão $h$ prevê um alvo $X$ a partir de uma entrada $Y$. A fração da variância que ele explica é $R^2 = 1 - \mathbb{E}\bigl[(X - h(Y))^2\bigr]/\textrm{Var}(X)$.
    1. Use a :eqref:`eq_mdl-best_predictor` e a lei da variância total :eqref:`eq_mdl-tower` para mostrar que todo preditor satisfaz $R^2 \le \textrm{Var}\bigl(\mathbb{E}[X \mid Y]\bigr)/\textrm{Var}(X)$. Avalie esse teto para a mistura de dois componentes do texto, prevendo $X$ a partir do rótulo $Z$, e para o dardo, prevendo $X$ a partir de $Y$.
    1. Dada a entrada, o alvo vale $-1$ ou $+1$ com probabilidade $\tfrac12$ cada. Qual previsão minimiza o erro quadrático esperado, e com que frequência o alvo assume esse valor? Quais previsões minimizam o erro absoluto esperado $\mathbb{E}\bigl[|X - h(Y)|\bigr]$?
   :exlabel:`ex_mdl-random-variables-best-predictor`

<!--en:c4dd321f-->
1. [code] **Camada de acoplamento afim e Box–Muller.** ● Fluxos normalizadores empilham aplicações invertíveis cujos log-determinantes na :eqref:`eq_mdl-cov_density` são baratos de calcular. A camada de acoplamento afim do RealNVP :cite:`dinh2017density` leva $\mathbf{x} \in
   \mathbb{R}^2$ em

   $$y_1 = x_1, \qquad y_2 = x_2\, e^{s(x_1)} + t(x_1),$$

   em que $s$ e $t$ são funções arbitrárias, por exemplo pequenas redes neurais.
    1. Escreva a aplicação inversa e o jacobiano $J_g(\mathbf{x})$. Mostre que $\log|\det J_g(\mathbf{x})| = s(x_1)$, por mais complicadas que sejam $s$ e $t$.
    1. Sejam $X_1$ e $X_2$ variáveis normais padrão independentes, e tome $s(x_1) = \tanh(x_1)$ e $t(x_1) = x_1^2/2$. Use a :eqref:`eq_mdl-cov_density` para escrever $\log p_{\mathbf{Y}}(\mathbf{y})$ em forma fechada. Com o NumPy, avalie $p_{\mathbf{Y}}$ em uma grade sobre $[-6, 6] \times [-12, 24]$ com espaçamento $0.02$ e verifique que sua soma de Riemann está próxima de $1$. Confira o log-determinante contra o determinante de um jacobiano por diferenças finitas em alguns pontos aleatórios.
    1. A primeira coordenada atravessa a camada inalterada. Qual é a distribuição de $Y_1$, quaisquer que sejam $s$ e $t$? Como deve ser disposta uma segunda camada de acoplamento para que a composição possa alterar ambas as marginais, e qual é o log-determinante da composição?
    1. Fluxos também podem transformar ruído uniforme em gaussianas. Sejam $U_1, U_2$ independentes e uniformes em $(0, 1)$, e defina $R = \sqrt{-2\log U_1}$, $\Theta = 2\pi U_2$ e $(Z_1, Z_2) = (R\cos\Theta, R\sin\Theta)$. Encontre a densidade de $R$ com a regra unidimensional, depois a densidade conjunta de $(R, \Theta)$, e mude para coordenadas cartesianas com o jacobiano polar do texto para mostrar que $Z_1$ e $Z_2$ são variáveis normais padrão independentes. Esse é o método de Box–Muller. Verifique com $10^5$ amostras que a matriz de covariância amostral de $(Z_1, Z_2)$ está próxima da identidade.
   :exlabel:`ex_mdl-random-variables-affine-coupling`

<!--en:b526d670-->
[Discussões](https://d2l.discourse.group/t/36880)

<!--en:15cc7cd3-->
Distribuições Conjuntas e Transformações: Condicionamento, Covariância e Jacobianos<br>**densidades conjuntas e marginais · fatiamento condicional · lei de Eva · preditor MSE ótimo · covariância e correlação · mudança de variáveis jacobiana**

<!--en:b0049432-->
::: {.slide title="Dependência, Previsibilidade e Correlação Diferem"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:4338afb3-->
- **Dependentes ($p_{X,Y} \ne p_X p_Y$):** no disco unitário, observar $Y = 0.9$ restringe $|X| \le \sqrt{1 - 0.9^2} \approx 0.44$.

<!--en:fcc63a7c-->
- **Imprevisíveis em média ($\mathbb{E}[X \mid Y = y] = 0$):** toda corda horizontal é simétrica em torno de $0$, de modo que conhecer $Y$ estreita a faixa de $X$ sem deslocar seu centro.

<!--en:3d6cf199-->
- **Não correlacionadas ($\mathrm{Cov}(X, Y) = 0$):** independência implica $\mathbb{E}[X \mid Y] = \mathbb{E}[X]$, que por sua vez implica $\mathrm{Cov}(X, Y) = 0$, mas **nenhuma das duas setas se inverte**.

<!--en:4e7f515e-->
::: {.slide title="Densidades Conjuntas: Probabilidade por Unidade de Área"}

<!--en:4bdfe6fd-->
[Densidades Multivariadas]{.kicker}

<!--en:4e19c66b-->
- **Densidade conjunta do dardo:** constante $p_{X,Y}(x, y) = 1/\pi$ dentro do disco unitário $x^2 + y^2 \le 1$ (área $\pi$) e $0$ fora dele.

<!--en:6ad82b1b-->
- **Por que constante $\ne$ fatorada:** embora $1/\pi$ seja constante no interior do disco, a indicadora do suporte circular $\mathbf{1}_{x^2 + y^2 \le 1}$ não se fatora como $a(x)\,b(y)$.

<!--en:ce9d4ca6-->
::: {.slide title="Densidades Marginais: Integrando Variáveis"}

<!--en:ba44c9fe-->
[A Regra da Soma para Densidades Contínuas]{.kicker}

<!--en:b927876b-->
- Para recuperar a densidade de $X$ isoladamente, some as probabilidades de pequenos quadrados $\epsilon^2 p_{X,Y}(x, \epsilon i)$ ao longo da faixa vertical em $x$ e cancele $\epsilon$:
  $$p_X(x) = \int_{-\infty}^{\infty} p_{X,Y}(x, y)\,dy$$

<!--en:b2ccc0a9-->
- **A marginal do dardo é um semicírculo:** na posição horizontal $x \in [-1, 1]$, a faixa vertical cruza o disco de $y = -\sqrt{1-x^2}$ até $+\sqrt{1-x^2}$:
  $$p_X(x) = \int_{-\sqrt{1-x^2}}^{\sqrt{1-x^2}} \frac{1}{\pi}\,dy = \frac{2}{\pi}\sqrt{1 - x^2}$$

<!--en:e232389e-->
- Uma densidade conjunta plana produz uma marginal curva porque cordas pelo centro são mais compridas do que cordas próximas da borda.

<!--en:dffbbf46-->
::: {.slide title="Densidades Condicionais: Fatiando e Renormalizando"}

<!--en:fa630499-->
[Condicionando em Eventos de Probabilidade Zero]{.kicker}

<!--en:98d4d46c-->
- Como $P(Y = y) = 0$, a fórmula discreta $P(X, Y)/P(Y)$ divide zero por zero. Condicionar em uma faixa fina $Y \in [y, y+\epsilon]$ e fazer $\epsilon \downarrow 0$ fornece a **densidade condicional**:
  $$p_{X \mid Y}(x \mid y) = \frac{p_{X,Y}(x, y)}{p_Y(y)} \quad \text{for } p_Y(y) > 0$$

<!--en:78b7673a-->
- **Visão geométrica:** fatie a superfície conjunta $p_{X,Y}$ ao longo da reta horizontal $Y = y$ e divida pela área da fatia $p_Y(y)$ para que o perfil integre $1$.

<!--en:fe1228dc-->
- **Condicional do dardo:** dado $Y = y$, $X$ é uniforme ao longo da corda $[-\sqrt{1-y^2}, \sqrt{1-y^2}]$ com densidade $\frac{1}{2\sqrt{1-y^2}}$.

<!--en:4856a900-->
::: {.slide title="Regra da Cadeia, Regra de Bayes e Independência"}

<!--en:8597ed3e-->
[Fatoração e Soma de Variáveis Independentes]{.kicker}

<!--en:6610dcf4-->
- **Independência ($X \perp Y$):** vale se e somente se $p_{X,Y}(x, y) = p_X(x)\,p_Y(y)$ (p. ex., $4xy = (2x)(2y)$ em $[0, 1]^2$, ao contrário de $1/\pi$ no disco).

<!--en:54e15681-->
- **Convolução de uma soma:** quando $X \perp Y$, marginalizar $(X, X+Y)$ produz $p_{X+Y}(s) = \int_{-\infty}^\infty p_X(x)\,p_Y(s - x)\,dx$.

<!--en:bbc37509-->
::: {.slide title="Esperança Condicional e a Propriedade da Torre"}

<!--en:1f4270a2-->
[Calculando a Média Dentro das Faixas]{.kicker}

<!--en:e491b297-->
A **esperança condicional** $\mathbb{E}[X \mid Y = y]$ é o centro de massa da densidade condicional na fatia $Y = y$:

<!--en:1e05aa85-->
- **Retirando fatores conhecidos:** dentro da faixa $Y = y$, qualquer função $h(Y)$ comporta-se como uma constante:
  $$\mathbb{E}\bigl[h(Y)\,g(X, Y) \mid Y\bigr] = h(Y)\,\mathbb{E}\bigl[g(X, Y) \mid Y\bigr]$$

<!--en:458ec80f-->
- **Lei da esperança total (propriedade da torre):** calcular a média das médias por faixa recupera a média global:
  $$\mathbb{E}\bigl[\mathbb{E}[X \mid Y]\bigr] = \int \left(\int x\,p_{X \mid Y}(x \mid y)\,dx\right) p_Y(y)\,dy = \iint x\,p_{X,Y}(x, y)\,dx\,dy = \mathbb{E}[X]$$

<!--en:e9c045fd-->
::: {.slide title="A Lei da Variância Total (Lei de Eva)"}

<!--en:453d5f49-->
[Separando a Variância nas Partes Dentro das Faixas e entre as Faixas]{.kicker}

<!--en:0b61eb6a-->
- **Não explicada (dentro das faixas):** $\mathbb{E}[\mathrm{Var}(X \mid Y)] = \mathbb{E}[X^2] - \mathbb{E}[(\mathbb{E}[X \mid Y])^2]$ mede a dispersão média remanescente dentro de cada fatia $Y = y$.

<!--en:08cb816c-->
- **Explicada (entre as faixas):** $\mathrm{Var}(\mathbb{E}[X \mid Y]) = \mathbb{E}[(\mathbb{E}[X \mid Y])^2] - (\mathbb{E}[X])^2$ mede o quanto os centros das fatias se movem conforme $Y$ varia.

<!--en:1c3ad360-->
::: {.slide title="A Média Condicional Otimiza o Erro Quadrático"}

<!--en:4c5f8b1e-->
[Fundamento Teórico da Regressão]{.kicker}

<!--en:97614d92-->
- **Decomposição ortogonal:** escrevendo $X - h(Y) = (X - m(Y)) + (m(Y) - h(Y))$ com $m(Y) = \mathbb{E}[X \mid Y]$, o termo cruzado anula-se em toda faixa $Y = y$.

<!--en:93be25d7-->
- **Minimizador único do MSE e teto de $R^2$:** definir $h(Y) = \mathbb{E}[X \mid Y]$ elimina o segundo termo, explicando no máximo a fração $R^2 \le \frac{\mathrm{Var}(\mathbb{E}[X \mid Y])}{\mathrm{Var}(X)}$ de $\mathrm{Var}(X)$.

<!--en:9c4674c5-->
::: {.slide title="A Lei de Eva em Ação: Dardo vs. Mistura Gaussiana"}

<!--en:45d13783-->
[Decomposição Analítica e Empírica da Variância]{.kicker}

<!--en:5516c273-->
- **Dardo no disco ($0\%$ explicado):** cada corda na altura $y$ é simétrica ($\mathbb{E}[X \mid Y=y] = 0$) com variância uniforme $(1 - y^2)/3$. Como $\mathbb{E}[Y^2] = \frac{1}{2}\mathbb{E}[R^2] = \frac{1}{4}$:
  $$\mathrm{Var}(X) = \frac{1 - 1/4}{3} + \mathrm{Var}(0) = \frac{1}{4} + 0$$

<!--en:c4671428-->
- **Mistura de duas componentes ($72\%$ explicados):** o rótulo $Z \sim \mathrm{Bernoulli}(0.2)$ seleciona $\mathcal{N}(3, 1)$ vs. $\mathcal{N}(-1, 1)$. A variância dentro dos grupos vale $1$; a variância entre os grupos vale $0.2(0.8)(3 - (-1))^2 = 2.56$ (total $3.56$).

<!--en:3ea5825c-->
Simular $10^6$ sorteios da mistura confirma que a lei de Eva vale *exatamente* na própria amostra empírica:

<!--en:ca632152-->
::: {.slide title="Covariância: Medindo o Comovimento Linear"}

<!--en:e1f22bb2-->
[Segundo Momento Bivariado]{.kicker}

<!--en:65852c40-->
- A **covariância** calcula a média do produto dos desvios em relação às duas médias:
  $$\sigma_{XY} = \mathrm{Cov}(X, Y) = \mathbb{E}\bigl[(X - \mu_X)(Y - \mu_Y)\bigr] = \mathbb{E}[XY] - \mu_X\mu_Y$$

<!--en:fa987398-->
- **Bilinearidade e invariância por translação:**
  - $\mathrm{Cov}(X, X) = \mathrm{Var}(X)$
  - $\mathrm{Cov}(cX + d, Y) = c\,\mathrm{Cov}(X, Y)$
  - $\mathrm{Cov}(X + Z, Y) = \mathrm{Cov}(X, Y) + \mathrm{Cov}(Z, Y)$

<!--en:58f9b227-->
- **Sensibilidade à escala:** converter $Y$ de dólares para centavos multiplica $\mathrm{Cov}(X, Y)$ por $100$ sem alterar o formato da nuvem de pontos.

<!--en:834f2d65-->
::: {.slide title="Variância de uma Soma e a Taxa de Monte Carlo 1/√n"}

<!--en:53d6e699-->
[Por Que Calcular a Média Reduz o Ruído]{.kicker}

<!--en:75c2caf3-->
- **Sorteios independentes ($\mathrm{Cov} = 0$):** $\mathrm{Var}(\bar{X}_n) = \sigma^2/n \implies \sigma_{\bar{X}_n} = \sigma/\sqrt{n}$ (reduzir o erro pela metade exige $4\times$ mais amostras).

<!--en:03b7789d-->
- **Conjunto correlacionado ($\mathrm{Corr} = \rho$):** $\mathrm{Var}(\bar{Y}_n) = \sigma^2\bigl(\rho + \frac{1-\rho}{n}\bigr) \to \rho\sigma^2$, deixando um piso irredutível de correlação.

<!--en:ed0e8d0b-->
::: {.slide title="Coeficiente de Correlação e Geometria do Cosseno"}

<!--en:40a17cbd-->
[Associação Linear Livre de Escala]{.kicker}

<!--en:b755e695-->
- Dividir por ambos os desvios padrão remove as unidades físicas e define o **coeficiente de correlação**:
  $$\rho(X, Y) = \frac{\mathrm{Cov}(X, Y)}{\sigma_X \sigma_Y} \in [-1, 1]$$

<!--en:1baac071-->
- **Demonstração de $|\rho| \le 1$ (Cauchy–Schwarz):** para todo $t \in \mathbb{R}$,
  $$\mathrm{Var}(tX + Y) = \sigma_X^2 t^2 + 2\,\mathrm{Cov}(X, Y)t + \sigma_Y^2 \ge 0$$
  Uma quadrática não negativa tem discriminante $\Delta \le 0$, fornecendo $\mathrm{Cov}(X,Y)^2 \le \sigma_X^2\sigma_Y^2$, com $\rho = \pm 1 \iff Y = cX + d$.

<!--en:00325cd2-->
- **Visão em espaço de Hilbert:** sob o produto interno $\langle \tilde{X}, \tilde{Y} \rangle = \mathbb{E}[\tilde{X}\tilde{Y}]$, a correlação é literalmente $\cos\angle(\tilde{X}, \tilde{Y})$.

<!--en:9b59911a-->
::: {.slide title="Armadilha: Não Correlacionado Não Significa Independente"}

<!--en:2ee40c19-->
[Três Contraexemplos Clássicos]{.kicker}

<!--en:c41a5a9e-->
- **Por que $\mathrm{Cov}(X, Y) = 0$ é mais fraco do que $X \perp Y$:** covariância zero descarta apenas uma inclinação *linear*; acoplamentos não lineares simétricos mantêm $\mathbb{E}[XY] = \mathbb{E}[X]\mathbb{E}[Y]$ intacta.

<!--en:2b5376b4-->
- **Três contraexemplos:** disco circular ($x^2+y^2 \le 1$), parábola ($Y = X^2$) e gaussiana com sinal aleatório ($Y = SX$ com $|Y| = |X|$).

<!--en:e3bdfde7-->
- **Lição para aprendizado de representações:** branqueamento linear via PCA ($\boldsymbol{\Sigma} = \mathbf{I}$) remove correlação linear, mas não torna as características independentes a menos que sejam *conjuntamente* gaussianas.

<!--en:3f7d28dc-->
::: {.slide title="A Matriz de Covariância e a Variância Direcional"}

<!--en:54563a61-->
[Segundos Momentos de Vetores Aleatórios]{.kicker}

<!--en:ce4fdf05-->
Para um vetor aleatório $\mathbf{X} = (X_1, \dots, X_n)^\top$ com vetor de médias $\boldsymbol{\mu} = \mathbb{E}[\mathbf{X}]$, a **matriz de covariância** $n \times n$ reúne todas as variâncias na diagonal e as covariâncias par a par fora da diagonal:

<!--en:d68df033-->
- **Simetria:** $\boldsymbol{\Sigma}^\top = \boldsymbol{\Sigma}$ porque $\mathrm{Cov}(X_i, X_j) = \mathrm{Cov}(X_j, X_i)$.

<!--en:4af6ccf7-->
- **Semidefinição positiva ($\boldsymbol{\Sigma} \succeq \mathbf{0}$):** projetar $\mathbf{X}$ sobre qualquer vetor fixo de direção $\mathbf{a} \in \mathbb{R}^n$ produz uma variável aleatória escalar $\mathbf{a}^\top \mathbf{X}$ cuja variância é a forma quadrática:
  $$\mathrm{Var}(\mathbf{a}^\top \mathbf{X}) = \mathbb{E}\bigl[\mathbf{a}^\top (\mathbf{X} - \boldsymbol{\mu})(\mathbf{X} - \boldsymbol{\mu})^\top \mathbf{a}\bigr] = \mathbf{a}^\top \boldsymbol{\Sigma}\mathbf{a} \ge 0$$

<!--en:e1903941-->
- **Interpretação espectral:** os autovetores de $\boldsymbol{\Sigma}$ apontam ao longo dos eixos principais de variância (PCA), enquanto, para nosso dardo simétrico no disco unitário, $\boldsymbol{\Sigma} = \mathrm{diag}(1/4, 1/4)$.

<!--en:db475f56-->
::: {.slide title="Mudança de Variáveis 1D: Conservação da Probabilidade"}

<!--en:f55ac4bd-->
[Como Transformações Remodelam uma Densidade]{.kicker}

<!--en:01f8d489-->
- Se $X$ tem densidade $p_X$ e $Y = g(X)$ para uma aplicação suave e estritamente monótona $g$, por que $p_Y(y) \ne p_X(g^{-1}(y))$?

<!--en:048de1b2-->
- **Conserva-se a massa de probabilidade, e não a altura da densidade:** um intervalo de largura $\Delta x$ carrega probabilidade $p_X(x)\Delta x$ e estica-se até a largura $\Delta y \approx |g'(x)|\Delta x$:
  $$p_Y(y)\,\Delta y \approx p_X(x)\,\Delta x \implies p_Y(y) = \frac{p_X(x)}{|g'(x)|}$$

<!--en:f12fc474-->
- **Regra formal 1D:** no intervalo imagem $g(I)$,
  $$p_Y(y) = p_X\bigl(g^{-1}(y)\bigr)\left|\frac{dg^{-1}}{dy}(y)\right|$$

<!--en:999ea26a-->
::: {.slide title="Exemplo Resolvido: Log-Normal vs. Substituição Ingênua"}

<!--en:98f6229e-->
[Por Que o Fator Jacobiano 1/y Desloca o Pico]{.kicker}

<!--en:42b21652-->
- Sejam $X \sim \mathcal{N}(0, 1)$ e $Y = e^X > 0$. Aqui $g^{-1}(y) = \log y$ e $\left|\frac{dg^{-1}}{dy}\right| = \frac{1}{y}$, resultando na densidade **log-normal**:
  $$p_Y(y) = \frac{1}{y\sqrt{2\pi}}\exp\!\left(-\frac{(\log y)^2}{2}\right), \quad y > 0$$

<!--en:1cc2b201-->
- **Deslocamento do pico:** diferenciar $\log p_Y(y) = -\log y - \frac{1}{2}(\log y)^2 + C$ fornece a moda **$y = e^{-1} \approx 0.368$**.

<!--en:6c8d3b92-->
- **Falha da substituição ingênua $p_X(\log y)$:** omitir $1/y$ coloca o pico em $y = 1$ e delimita área total $\int p_X(x)e^x\,dx = \mathbb{E}[e^X] = e^{1/2} \approx 1.65 \ne 1$.

<!--en:4921b61c-->
::: {.slide title="Mudança de Variáveis Multivariada e Fluxos Normalizadores"}

<!--en:bf9e1d7d-->
[Determinantes Jacobianos em Modelos Generativos Profundos]{.kicker}

<!--en:93b71244-->
- **Estiramento local de volume:** uma aplicação invertível $\mathbf{y} = g(\mathbf{x})$ expande o volume por $|\det J_g(\mathbf{x})|$, de modo que empilhar $L$ camadas de fluxo subtrai $\sum_{\ell=1}^L \log|\det J_{g_\ell}|$.

<!--en:6aec98ee-->
- **Acoplamento afim triangular (RealNVP):** definir $y_1 = x_1$ e $y_2 = x_2 e^{s(x_1)} + t(x_1)$ torna $J_g$ triangular inferior com log-determinante $O(1)$ igual a $s(x_1)$.

<!--en:33f16e0f-->
::: {.slide title="Escolha de Coordenadas: O Dardo em Coordenadas Polares"}

<!--en:0ba0afbc-->
[Desfazendo a Dependência via um Jacobiano]{.kicker}

<!--en:cbf6bb36-->
Expresse a posição cartesiana $(x, y)$ do dardo em coordenadas polares $(r, \theta)$ via $(x, y) = (r\cos\theta, r\sin\theta)$:

<!--en:7fa24fdb-->
- **Aplicando a regra multivariada de mudança de variáveis** de $(x, y)$ (em que $p_{X,Y} = 1/\pi$) para $(r, \theta) \in [0, 1] \times [0, 2\pi)$:
  $$p_{R,\Theta}(r, \theta) = p_{X,Y}(r\cos\theta, r\sin\theta)\,\bigl|\det J_g(r, \theta)\bigr| = \frac{1}{\pi}\cdot r = \underbrace{2r}_{p_R(r)} \cdot \underbrace{\frac{1}{2\pi}}_{p_\Theta(\theta)}$$

<!--en:41aa91ae-->
- **Fatoração em coordenadas independentes:** em coordenadas cartesianas, $X$ e $Y$ estavam acopladas pela borda circular; em coordenadas polares, a densidade conjunta se fatora de forma limpa em $R \perp \Theta$ com $p_R(r) = 2r$ e $\Theta \sim \mathrm{Unif}[0, 2\pi)$.

<!--en:962322f8-->
::: {.slide title="Teste de Conceitos: Condicionamento, Variância e Jacobianos"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:6486c975-->
Teste sua compreensão sobre distribuições conjuntas e transformações de densidade em três problemas:

<!--en:7fa350b5-->
1. **Teto da variância explicada ($R^2$):** usando a lei de Eva e a decomposição do preditor ótimo, qual é o máximo $R^2 = 1 - \frac{\mathbb{E}[(X - h(Y))^2]}{\mathrm{Var}(X)}$ que qualquer modelo $h(Y)$ pode alcançar ao prever $X$ a partir de $Y$ no dardo?

<!--en:0032e632-->
2. **Correlação mínima de $n$ variáveis permutáveis:** se $Y_1, \dots, Y_n$ têm cada uma variância $\sigma^2$ e correlação par a par $\rho$, use $\mathrm{Var}(\sum_{i=1}^n Y_i) \ge 0$ para encontrar a menor correlação negativa $\rho$ possível.

<!--en:9256bd60-->
3. **Densidade transformada ilimitada:** se $U \sim \mathrm{Unif}(0, 1)$, qual é a densidade $p_Y(y)$ de $Y = U^2$ em $(0, 1)$? Por que ela diverge perto de $y = 0$ mas ainda integra $1$?

<!--en:557b98b6-->
**Respostas:**

<!--en:e7bfca7d-->
1. $R^2 \le \frac{\mathrm{Var}(\mathbb{E}[X \mid Y])}{\mathrm{Var}(X)}$. Para o dardo, $\mathbb{E}[X \mid Y] = 0$ é constante, logo $\mathrm{Var}(\mathbb{E}[X \mid Y]) = 0$ e o teto é **$R^2 = 0$** para *todo* preditor $h(Y)$.

<!--en:9713c9b2-->
2. $\mathrm{Var}(\sum_{i=1}^n Y_i) = n\sigma^2(1 + (n-1)\rho) \ge 0 \implies \boldsymbol{\rho \ge -\frac{1}{n-1}}$ (atingido quando $\sum_{i=1}^n Y_i = 0$; por exemplo, $Y_2 = -Y_1$ fornece $\rho = -1$ para $n=2$).

<!--en:4bc2abf6-->
3. $g^{-1}(y) = \sqrt{y}$ tem derivada $\frac{1}{2\sqrt{y}}$, logo **$p_Y(y) = \frac{1}{2\sqrt{y}}$** em $(0, 1)$. Elevar ao quadrado comprime fortemente intervalos próximos de $0$, acumulando densidade de probabilidade até $\infty$ quando $y \downarrow 0$, mas $\int_0^1 \frac{1}{2\sqrt{y}}\,dy = [\sqrt{y}]_0^1 = 1$.

<!--en:c9d5841f-->
::: {.slide title="Resumo: Distribuições Conjuntas e Transformações"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:ec071c21-->
| Operação / teorema | Fórmula matemática | Referência do dardo / exemplo | Papel no aprendizado profundo |

<!--en:bf9dc3dc-->
| **Marginalização** | $p_X(x) = \int_{-\infty}^\infty p_{X,Y}(x, y)\,dy$ | Disco plano $1/\pi \to$ semicírculo $\frac{2}{\pi}\sqrt{1-x^2}$ | Integração de variáveis latentes |

<!--en:b21f57ff-->
| **Condicionamento e independência** | $p_{X\mid Y}(x\mid y) = \frac{p_{X,Y}(x,y)}{p_Y(y)}$; $X \perp Y \iff p_{X,Y} = p_X p_Y$ | Uniforme na corda $\|x\| \le \sqrt{1-y^2}$ (dependente) | Modelos discriminativos e autorregressivos |

<!--en:fd457a2f-->
| **Preditor ótimo de EQM** | $\mathbb{E}[(X-h(Y))^2] = \mathbb{E}[\mathrm{Var}(X\mid Y)] + \mathbb{E}[(\mathbb{E}[X\mid Y]-h(Y))^2]$ | Melhor preditor $h^\star(Y) = \mathbb{E}[X \mid Y]$ | Redes neurais treinadas com perda $L_2$ |

<!--en:cca8909e-->
::: {.slide title="Resumo: Distribuições Conjuntas e Transformações (cont.)"}

<!--en:c5a222f8-2-->
[Principais Conclusões]{.kicker}

<!--en:ec071c21-2-->
| Operação / teorema | Fórmula matemática | Referência do dardo / exemplo | Papel no aprendizado profundo |

<!--en:43b91bb6-->
| **Lei da variância total** | $\mathrm{Var}(X) = \mathbb{E}[\mathrm{Var}(X \mid Y)] + \mathrm{Var}(\mathbb{E}[X \mid Y])$ | Mistura: $1.00\text{ (within)} + 2.56\text{ (between)} = 3.56$ | ANOVA, teto de $R^2$ e decomposição de ruído |

<!--en:67f30abd-->
| **Covariância e variância da soma** | $\mathrm{Cov}(X,Y) = \mathbb{E}[XY]-\mu_X\mu_Y$; $\mathrm{Var}(\bar{X}_n) = \sigma^2/n$ | $\mathrm{Cov}(X,Y)=0$ no disco apesar da dependência | Monte Carlo $\sigma/\sqrt{n}$ e diversidade de comitês |

<!--en:d9aba8ea-->
| **Matriz de covariância $\boldsymbol{\Sigma}$** | $\boldsymbol{\Sigma} = \mathbb{E}[(\mathbf{X}-\boldsymbol{\mu})(\mathbf{X}-\boldsymbol{\mu})^\top]$; $\mathrm{Var}(\mathbf{a}^\top\mathbf{X}) = \mathbf{a}^\top\boldsymbol{\Sigma}\mathbf{a} \ge 0$ | Disco $\boldsymbol{\Sigma} = \mathrm{diag}(1/4, 1/4)$ | PCA, branqueamento de características e métricas de Mahalanobis |

<!--en:2997e9d5-->
| **Regra jacobiana de densidade** | $\log p_{\mathbf{Y}}(\mathbf{y}) = \log p_{\mathbf{X}}(\mathbf{x}) - \log\|\det J_g(\mathbf{x})\|$ | Pico log-normal $e^{-1}$; polar $p_{R,\Theta} = 2r \cdot \frac{1}{2\pi}$ | Fluxos normalizadores e densidades reparametrizadas |
