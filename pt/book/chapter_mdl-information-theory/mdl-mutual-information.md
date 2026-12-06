<!--en:101c63b8-->
# Informação Mútua

<!--en:e42daee2-->
As seções anteriores compararam duas distribuições sobre a mesma variável, como uma distribuição de dados e um modelo. Muitas questões no aprendizado profundo dizem respeito, em vez disso, a um par de variáveis: uma imagem e sua legenda, dois recortes da mesma fotografia ou uma frase e sua tradução. Quanto uma variável nos revela sobre a outra?

<!--en:0443e33a-->
A medida padrão de dependência, o coeficiente de correlação, detecta apenas relações lineares. Considere $X\sim\mathcal N(0,1)$ e seja $Y=X^2+0.3\,\epsilon$, em que $\epsilon\sim\mathcal N(0,1)$ é ruído independente. Como $X^3$ é simétrica em torno de zero, $\textrm{Cov}(X,Y)=\mathbb{E}[X^3]=0$, de modo que a correlação entre $X$ e $Y$ vale zero. Ainda assim, $X$ quase determina $Y$: uma vez conhecido $X$, $Y$ varia apenas por um ruído de desvio padrão $0.3$, ao passo que isoladamente $Y$ espalha-se aproximadamente de $0$ a $9$. A grandeza que definimos nesta seção captura essa dependência de imediato: na verdade, atribui a esse par mais informação compartilhada do que a uma gaussiana bivariada com correlação $0.9$.

<!--en:c98899c8-->
O que queremos é uma medida que seja zero se e somente se duas variáveis forem independentes, cresça conforme sua dependência se fortalece e permaneça inalterada quando qualquer uma das variáveis for reexpressa em coordenadas diferentes. Já dispomos da ferramenta exata para construí-la: a divergência KL $D_{\textrm{KL}}(P\|Q)$ da :numref:`sec_mdl-information_theory`, que pela desigualdade de Gibbs é sempre não negativa e só se anula quando $P=Q$. Tomar $P$ como a distribuição conjunta verdadeira do par e $Q$ como a distribuição produto que o par seguiria se suas componentes fossem independentes fornece a *informação mútua* $I(X;Y)$.

<!--en:3d10eb95-->
Definir a informação mútua é direto; seu verdadeiro valor está no que decorre dela. Estabelecemos três resultados fundamentais. Primeiro, processar uma variável não pode aumentar sua informação mútua com mais nada, de modo que nenhuma camada de uma rede neural carrega mais informação sobre a entrada do que a camada abaixo dela. Segundo, um classificador não consegue atingir uma dada taxa de erro a menos que sua entrada carregue uma quantidade mínima de informação sobre o rótulo. Terceiro, a perda de teste de qualquer modelo probabilístico certifica diretamente um limite inferior para essa informação. Passamos então às duas perguntas fundadoras de Shannon (quanta informação um canal ruidoso pode transmitir e quão pouca informação um compressor com perdas precisa manter) e a uma terceira pergunta que nasce da compressão: o que uma representação aprendida deve preservar? Ao longo desta seção, supomos que as distribuições subjacentes sejam conhecidas; estimar a informação mútua apenas a partir de amostras é um problema mais difícil, que abordamos na :numref:`sec_mdl-mi-estimation`.

<!--en:b2cdb548-->
Como antes, trabalhamos em nats, em que $1$ bit $=\ln 2\approx0.693$ nats. Todos os logaritmos são naturais; escrevemos $\log$ em fórmulas gerais e $\ln$ ao avaliar valores numéricos. Denotamos a entropia binária por $H_b(p)=-p\log p-(1-p)\log(1-p)$.

<!--en:fe0861fb-->
## Medidas de Dependência

<!--en:5668d440-->
Para manter concreta cada definição, avaliamo-la primeiro em uma única tabela de probabilidades $2 \times 2$, que retornará como exemplo recorrente ao longo de toda a seção.

<!--en:5c4e12c1-->
### Entropia Conjunta e Condicional

<!--en:eeb1e15c-->
Seja $X$ um bit justo, e seja $Y$ uma cópia de $X$ invertida com probabilidade $\delta=0.1$. Podemos ler $X$ como um bit enviado por uma linha ruidosa e $Y$ como o bit recebido, ou ler $Y$ como um rótulo binário e $X$ como uma característica ruidosa que concorda com ele em $90\%$ das vezes. Como a tabela é simétrica, nada abaixo depende de qual interpretação escolhermos. Com linhas indexando $x\in\{0,1\}$ e colunas indexando $y\in\{0,1\}$, a distribuição conjunta é

<!--en:984850c3-->
e somar linhas e colunas fornece as marginais $p_X=p_Y=(\tfrac12,\tfrac12)$. Chamamos esse par de *bit invertido*. Ao longo do texto, os subscritos indicam as variáveis de uma distribuição, e nós os omitimos quando os argumentos já tornam clara a distribuição, como na condicional $p(y\mid x)$.

<!--en:09415ac1-->
Além das entropias individuais $H(X)$ e $H(Y)$, um par de variáveis aleatórias possui duas entropias naturais, ambas introduzidas na :numref:`subsec_mdl-joint-conditional-entropy`. A *entropia conjunta* é a entropia do par visto como uma única variável aleatória, aqui com quatro resultados:

<!--en:a08f5161-->
Para nossa tabela, $H(X,Y)=-2(0.45\ln0.45)-2(0.05\ln0.05)=1.018$ nats. Esse valor é maior do que os $0.693$ nats de um único bit justo, mas menor do que os $1.386$ nats de dois bits justos independentes.

<!--en:b22fd943-->
A *entropia condicional* mede a surpresa restante em $Y$ uma vez conhecido $X$. É a entropia média das linhas condicionais $p(y\mid x)=p_{X,Y}(x,y)/p_X(x)$:

<!--en:6e1c3fb8-->
Para o bit invertido, as duas linhas são $(0.9,0.1)$ e $(0.1,0.9)$, cada uma com entropia $H_b(0.1)=0.325$ nats, logo $H(Y\mid X)=0.325$ nats. Mesmo após observar $X$, $Y$ ainda retém $0.325$ de seus $0.693$ nats originais de surpresa.

<!--en:cd05760f-->
Observe que os três números satisfazem $1.018=0.693+0.325$. Essa é a regra da cadeia $H(X,Y)=H(X)+H(Y\mid X)$ da :numref:`subsec_mdl-joint-conditional-entropy`: a surpresa no par é igual à surpresa em $X$ mais a surpresa adicional em $Y$ uma vez conhecido $X$.

<!--en:7dc55780-->
### Informação Mútua

<!--en:6b7f5b0a-->
A entropia condicional captura a parte da surpresa em $Y$ que $X$ não consegue explicar. O que queremos agora é a parte compartilhada pelas duas variáveis. Se $X$ e $Y$ fossem independentes, sua distribuição conjunta seria o produto de suas marginais, $P_X \otimes P_Y$, colocando $p_X(x)\,p_Y(y)$ em cada célula. A *informação mútua* é a divergência KL da distribuição conjunta real para esse produto independente:

<!--en:e68b25e0-->
Para o bit invertido, o produto das marginais coloca $0.25$ em cada célula. A razão entre a probabilidade conjunta e o produto independente é, portanto, $0.45/0.25=1.8$ na diagonal, onde $X$ e $Y$ concordam, e $0.05/0.25=0.2$ fora da diagonal, onde discordam. Tomar a média das razões logarítmicas sob a distribuição conjunta resulta em

<!--en:245c58e4-->
Concordâncias ocorrem $1.8$ vez mais frequentemente do que a independência prevê, e discordâncias um quinto das vezes; a informação mútua é simplesmente o logaritmo esperado desse fator. Como uma divergência KL também mede o comprimento extra de código incorrido ao usar o modelo errado (:numref:`sec_mdl-coding-compression`), $I(X;Y)$ é o número de nats por par desperdiçados por um código que trata $X$ e $Y$ como independentes. Encontramos exatamente essa penalidade na :numref:`sec_diffusion-discrete`, quando uma rede prevê dois tokens mascarados de forma independente.

<!--en:98c5546c-->
Também podemos ler a :eqref:`eq_mdl-mut_ent_def` uma linha da tabela por vez. Dividir numerador e denominador por $p_X(x)$ transforma a razão em $p(y\mid x)/p_Y(y)$, reescrevendo a esperança sobre pares como uma média sobre $x$ da divergência KL entre as distribuições condicional e marginal de $Y$:

<!--en:e9d68ba3-->
Nessa forma, a informação mútua mede quão longe, em média, observar $x$ afasta a distribuição de $Y$ de sua marginal. Para o bit invertido, cada linha condicional, $(0.9,0.1)$ ou $(0.1,0.9)$, fica a $0.9\ln1.8+0.1\ln0.2=0.368$ nats da marginal $(0.5,0.5)$. Essa perspectiva assimétrica é particularmente natural quando as duas variáveis desempenham papéis diferentes, como a entrada e a saída de um codificador ruidoso, e retornaremos a ela na :numref:`sec_mdl-information-bottleneck`.

<!--en:48512817-->
**Proposição (propriedades da informação mútua).** *Para qualquer par $(X,Y)$, $I(X;Y)=I(Y;X)\ge0$, com igualdade se e somente se $X$ e $Y$ forem independentes. Quando as entropias envolvidas são finitas,*

<!--en:b650beb7-->
**Demonstração.** Trocar $X$ e $Y$ deixa inalterada a razão na :eqref:`eq_mdl-mut_ent_def`, demonstrando a simetria. A não negatividade e a condição de igualdade decorrem de imediato da desigualdade de Gibbs aplicada a $P_{X,Y}$ e $P_X \otimes P_Y$: a divergência KL é não negativa e anula-se se e somente se $p_{X,Y}(x,y) = p_X(x)\,p_Y(y)$ em toda parte, o que é a definição de independência. Para obter as identidades de entropia, divida o logaritmo da razão em três termos e tome a esperança:

<!--en:cebdd00f-->
Substituir a regra da cadeia em suas duas ordens, $H(X,Y) = H(Y) + H(X \mid Y)=H(X)+H(Y\mid X)$, produz as duas formas restantes. $\blacksquare$

<!--en:40bc1030-->
Assim, $X$ diz exatamente tanto sobre $Y$ quanto $Y$ diz sobre $X$. A identidade final interpreta a informação mútua como redução de incerteza: observar $X$ reduz a surpresa em $Y$ de $H(Y)$ para $H(Y\mid X)$ — para o bit invertido, de $0.693$ para $0.325$ nats. A não negatividade também implica o limite de subaditividade $H(X,Y)\le H(X)+H(Y)$, com igualdade apenas sob independência: um par nunca carrega mais surpresa do que suas componentes tomadas separadamente. A :numref:`fig_mdl-mi-overlap` ilustra visualmente essas relações; cada identidade na proposição é apenas uma maneira diferente de ler a área da interseção.

<!--en:23273e6a-->
![A informação mútua $I(X;Y)$ como a interseção das entropias $H(X)$ e $H(Y)$: as meias-luas são as entropias condicionais $H(X\mid Y)$ e $H(Y\mid X)$, a união é a entropia conjunta $H(X,Y)$, e as três expressões equivalentes para $I(X;Y)$ decorrem diretamente da leitura das áreas.](../img/mdl-it-mi-overlap.svg)

<!--en:59ef5d84-->
A função `mutual_information` abaixo implementa a forma via divergência para qualquer tabela conjunta discreta, e vamos reutilizá-la ao longo da seção. A célula também verifica a identidade $I(X;Y) = H(Y) - H(Y\mid X)$ calculando a média das entropias das linhas.

<!--en:28d26b1e-->
Ambas as expressões retornam $0.3681$ nats, ou $0.531$ bits: uma cópia que inverte o valor uma vez em dez ainda transmite pouco mais de meio bit sobre o original.

<!--en:1e69c8a0-->
### O Par Gaussiano

<!--en:5e9063de-->
Até aqui trabalhamos com tabelas discretas, ao passo que a maioria das variáveis no aprendizado profundo (ativações, gradientes e embeddings) é contínua. Um caso contínuo pode ser calculado inteiramente à mão: a gaussiana bivariada. Ela servirá como nosso segundo exemplo recorrente e formará a base tanto da curva taxa–distorção quanto do gargalo de informação mais adiante nesta seção. Para densidades contínuas, as entropias discretas são substituídas pelas entropias diferenciais $h$ da :numref:`subsec_mdl-differential-entropy`, que podem ser negativas e dependem das unidades de medida. A definição de informação mútua via KL não sofre de nenhuma dessas desvantagens. Como a álgebra da regra da cadeia jamais dependeu do caráter discreto, $I(X;Y)=h(X)+h(Y)-h(X,Y)=h(Y)-h(Y\mid X)$ sempre que essas grandezas forem finitas, em que $h(Y\mid X)$ denota a entropia diferencial da densidade condicional $p(y\mid x)$, tomada em média sobre $x$.

<!--en:e8e3b1c9-->
**Proposição (informação mútua gaussiana).** *Se $(X, Y)$ é gaussiana bivariada com variâncias $\sigma_X^2,\sigma_Y^2>0$ e coeficiente de correlação $\rho$, $\rho^2<1$, então*

<!--en:66c57ba9-->
**Demonstração.** Usamos $I(X;Y)=h(Y)-h(Y\mid X)$. Uma variável gaussiana com variância $\sigma^2$ tem entropia diferencial $\tfrac12\log(2\pi e\sigma^2)$ (:numref:`subsec_mdl-gaussian-max-entropy`), logo $h(Y)=\tfrac12\log(2\pi e\sigma_Y^2)$. Condicionado a $X=x$, $Y$ permanece gaussiana com variância $\sigma_Y^2(1-\rho^2)$, independentemente de $x$. Essa é a variância do resíduo que resta após subtrair a melhor previsão linear de $Y$ a partir de $X$, e para uma gaussiana bivariada esse resíduo é independente de $X$ (:numref:`subsec_mdl-mvn-conditioning`). Portanto, $h(Y\mid X)=\tfrac12\log\big(2\pi e\sigma_Y^2(1-\rho^2)\big)$, e a subtração resulta em $-\tfrac12\log(1-\rho^2)$. $\blacksquare$

<!--en:dcab4b28-->
O resultado depende exclusivamente de $1-\rho^2$, a fração da variância de $Y$ deixada sem explicação por $X$. Observe que as unidades de $Y$ se cancelaram — nosso primeiro vislumbre da invariância por coordenadas demonstrada na :numref:`sec_mdl-mi-nonlinear-correlation`.

<!--en:0c118726-->
Quando $\rho = 0$, as variáveis são independentes e $I(X;Y) = 0$. Quando $\rho \to \pm 1$, a densidade conjunta colapsa sobre uma reta e $I(X;Y) \to \infty$. Entre esses extremos, $\rho = 0.5$ fornece $0.144$ nats, $\rho = 0.9$ fornece $0.830$ nats e $\rho = 0.99$ fornece $1.959$ nats. A gaussiana bivariada com marginais normais padrão e $\rho=0.9$ reaparecerá ao longo de toda esta seção; nos referiremos a ela como o *par gaussiano em $\rho=0.9$*.

<!--en:4b21b2dd-->
Como mostra o limite $\rho \to \pm 1$, a informação mútua pode de fato ser infinita. Esse fenômeno surgirá mais duas vezes adiante: para camadas determinísticas de uma rede neural e para o codificador do gargalo de informação. Se $Y=X$ para uma variável aleatória contínua $X$, conhecer $X$ fixa $Y$ com infinitas casas decimais, e o mesmo vale sempre que $Y$ é uma função determinística de $X$ que não assume nenhum valor individual com probabilidade positiva. Em contrapartida, informação mútua infinita é impossível quando $Y$ é discreta com entropia finita: nesse caso, $I(X;Y)=H(Y)-H(Y\mid X)\le H(Y)$ independentemente de $X$, em que $H(Y\mid X)$ toma a média da entropia de $p(\cdot\mid x)$ sobre $x$. Para $X$ normal padrão, por exemplo, o sinal de $X$ carrega exatamente $\ln 2$ nats. Esse mesmo teto limita a divergência de Jensen–Shannon da :numref:`sec_basic_gan` a $\ln 2$: como mostrado lá, ela é igual à informação mútua entre uma amostra e o rótulo binário que identifica sua origem.

<!--en:b4dc2f6a-->
### Informação Mútua Pontual

<!--en:5f9e5e7b-->
A informação mútua calcula uma média sobre todos os pares de resultados, ocultando quais pares específicos impulsionam a dependência. Muitas vezes um único par é o que nos interessa: ver a palavra *new* torna a próxima palavra *york* muito mais provável do que o acaso? A parcela dentro da :eqref:`eq_mdl-mut_ent_def` responde a isso diretamente. Trata-se da *informação mútua pontual*,

<!--en:197f55d6-->
que compara a frequência com que o par específico $(x, y)$ ocorre com a frequência com que ocorreria se $X$ e $Y$ fossem independentes. Uma pmi positiva indica que os dois resultados se atraem (coocorrem com mais frequência do que o acaso prevê), uma pmi negativa indica que se repelem, e $I(X;Y) = \mathbb{E}_{(x,y) \sim P_{X,Y}}[\textrm{pmi}(x,y)]$ é sua atração média. Para o bit invertido, a pmi vale $\ln1.8=+0.588$ nas duas células concordantes e $\ln0.2=-1.609$ nas duas células discordantes — exatamente os logaritmos cuja média calculamos anteriormente.

<!--en:cf3a3aaf-->
A informação mútua pontual é uma ferramenta clássica no processamento de linguagem natural :cite:`Church.Hanks.1990`, em que separa *colocações*, pares de palavras que naturalmente andam juntos, de palavras que coocorrem apenas porque ambas são comuns. Suponha que contemos pares de palavras consecutivas (bigramas) em um pequeno corpus e registremos com que frequência cada uma das palavras *new*, *machine* e *the* é seguida por *york*, *learning* ou *day*:

<!--en:79e8a1bc-->
| contagem | york | learning | day |

<!--en:800fba53-->
| **new** | 38 | 3 | 9 |

<!--en:b25b4118-->
| **machine** | 1 | 46 | 3 |

<!--en:cc61eb68-->
| **the** | 11 | 21 | 168 |

<!--en:6333785b-->
As contagens brutas enganam aqui. “The day” é de longe o par mais frequente ($168$ ocorrências contra $38$ de “new york”) simplesmente porque *the* e *day* são ambas palavras de alta frequência. O código abaixo divide cada frequência conjunta pelo produto de suas duas frequências marginais de palavras, imprime a pmi resultante para quatro pares e informa a informação mútua da tabela inteira.

<!--en:caa3d330-->
Assim que corrigimos pelas marginais, as verdadeiras colocações sobem ao topo: “new york” atinge $1.52$ nats e “machine learning” atinge $1.37$, enquanto o par frequente “the day” chega a apenas $0.34$. Ao mesmo tempo, “the york” fica negativo em $-1.11$ nats, ocorrendo cerca de três vezes menos do que a independência preveria. A informação mútua da tabela, $0.41$ nats, resume quão fortemente a primeira palavra restringe a segunda em média. Essa mesma correção marginal reaparece nos embeddings aprendidos de palavras ([:numref:`sec_word2vec`]{.content-hidden when-profile="staging"}[:numref:`sec_lm_word_embeddings`]{.content-visible when-profile="staging"}): ao treinar um modelo skip-gram para distinguir pares observados de palavras vizinhas de $K$ pares aleatórios, fatoramos implicitamente a matriz de informações mútuas pontuais deslocadas, $\textrm{pmi}(x,y)-\log K$ :cite:`Levy.Goldberg.2014`, conforme deduz o Exercício :exref:`ex_mdl-mutual-information-negative-sampling-pmi` da :numref:`sec_mdl-mi-estimation`.

<!--en:84bb4f3c-->
### Informação Mútua e Correlação

<!--en:0e5d3d2c-->
O coeficiente de correlação $\rho(X,Y)=\textrm{Cov}(X,Y)/(\sigma_X\sigma_Y)$ da :numref:`sec_mdl-joint-distributions` detecta apenas dependência linear: ter $\rho(X,Y)=0$ não implica independência. A informação mútua, em contrapartida, anula-se se e somente se as variáveis forem independentes. Retornar ao nosso exemplo de abertura torna concreta essa diferença.

<!--en:a3b51e4e-->
Sejam $X \sim \mathcal{N}(0, 1)$ e $Y = X^2 + 0.3\,\epsilon$ com $\epsilon \sim \mathcal{N}(0,1)$ independente, um par cuja correlação é $\rho=0$. Escrever $I(X;Y)=h(Y)-h(Y\mid X)$ permite avaliar a informação mútua por meio de integrais unidimensionais. Condicionado a $X=x$, a única aleatoriedade restante em $Y$ é o ruído aditivo, e deslocar uma distribuição pela constante conhecida $x^2$ mantém inalterada a entropia diferencial, logo $h(Y\mid X)=h(0.3\,\epsilon)=\tfrac12\ln(2\pi e\cdot0.09)=0.215$ nats. Antes de calcular $h(Y)$ numericamente, podemos delimitá-la analiticamente: $Y$ tem variância $\textrm{Var}(X^2)+0.09=2.09$, e entre todas as densidades com uma variância dada a gaussiana maximiza a entropia diferencial (:numref:`subsec_mdl-gaussian-max-entropy`), fornecendo $h(Y)\le\tfrac12\ln(2\pi e\cdot2.09)=1.79$ nats e portanto $I(X;Y)\le1.79-0.215=1.57$ nats. Como a densidade marginal de $Y$ é uma mistura contínua sobre $x$, $p_Y(y)=\int\mathcal N(x;0,1)\,\mathcal N(y;x^2,0.09)\,dx$, sem forma fechada, integramo-la numericamente para obter $h(Y)$.

<!--en:52ac87e2-->
O par compartilha $1.141$ nats. Esse valor fica bem abaixo do nosso limite superior gaussiano de $1.57$ nats porque a densidade de $Y$ — concentrada perto de zero com uma longa cauda à direita — está longe de ser gaussiana. Ao mesmo tempo, ele supera os $0.830$ nats do par gaussiano em $\rho=0.9$, embora sua correlação linear seja zero. A :numref:`fig_mdl-mi-corr-vs-mi` compara os três casos lado a lado.

<!--en:a69280fc-->
![Três pares comparados por correlação e por informação mútua. (a) Um par gaussiano com correlação $0.9$. (b) $Y=X^2+0.3\epsilon$, cuja correlação se anula por simetria embora $X$ quase determine $Y$; observe a escala vertical diferente em (b). (c) Um par independente. A correlação não consegue distinguir (b) de (c), enquanto a informação mútua classifica (b) acima de (a).](../img/mdl-it-mi-corr-vs-mi.svg)

<!--en:190ed4d7-->
Correlação e informação mútua diferem de uma segunda maneira fundamental: seu comportamento sob mudanças de coordenadas. Medir a temperatura em Fahrenheit em vez de Celsius, ou registrar um preço em escala logarítmica, não muda em nada quão informativa aquela variável é sobre qualquer outra coisa; logo, uma medida criteriosa de dependência deve permanecer invariante.

<!--en:c93a9b4c-->
**Proposição (invariância por reparametrização).** *Sejam $\phi$ e $\psi$ aplicações invertíveis dos valores de $X$ e de $Y$. Então $I(\phi(X);\psi(Y))=I(X;Y)$.*

<!--en:23df772b-->
**Demonstração.** Para variáveis discretas, aplicações invertíveis apenas rerrotulam os resultados: a distribuição conjunta de $(\phi(X), \psi(Y))$ atribui as mesmas probabilidades que a de $(X, Y)$ aos resultados rerrotulados, deixando inalterada a soma na :eqref:`eq_mdl-mut_ent_def`. Para variáveis contínuas, demonstramos aqui o caso suave para expor o mecanismo; a :numref:`subsec_mdl-dpi` remove a hipótese de suavidade. Suponha que $\phi$ e $\psi$ sejam continuamente diferenciáveis com inversas continuamente diferenciáveis e mude variáveis via $(x, y) \mapsto (\phi(x), \psi(y))$. A densidade conjunta do par transformado em $(\phi(x),\psi(y))$ é $p_{X,Y}(x,y)\,|\det D\phi(x)|^{-1}|\det D\psi(y)|^{-1}$, enquanto as duas densidades marginais adquirem os fatores $|\det D\phi(x)|^{-1}$ e $|\det D\psi(y)|^{-1}$. Esses fatores jacobianos cancelam-se na razão de densidades, de modo que o integrando da :eqref:`eq_mdl-mut_ent_def` assume o mesmo valor em pontos correspondentes, e sua esperança permanece inalterada. Um conjunto de pontos excepcionais de probabilidade zero, como a origem para $x\mapsto x^3$, não afeta a integral. $\blacksquare$

<!--en:94da0b0b-->
A entropia diferencial não possui essa invariância porque seu fator jacobiano não tem com o que se cancelar, razão pela qual $h$ depende das unidades. A correlação só é preservada por transformações afins (a menos do sinal). Aplicar a transformação invertível $x\mapsto x^3$ à primeira coordenada do par gaussiano em $\rho=0.9$, por exemplo, mantém a informação mútua fixa em $0.830$ nats, enquanto a correlação cai de $0.9$ para $3\rho/\sqrt{15}=0.697$ (já que $\mathbb{E}[X^3Y]=3\rho$ e $\textrm{Var}(X^3)=15$ para $X$ normal padrão). A informação mútua pergunta se duas variáveis carregam informação uma sobre a outra em *quaisquer* coordenadas, e não se por acaso se alinham sobre uma reta.

<!--en:49768418-->
## Processamento e Previsão

<!--en:c38ba4fc-->
Estabelecemos agora os três resultados prometidos na introdução. Os dois primeiros são limites fundamentais: processar dados não pode criar informação, e uma previsão acurada exige uma quantidade mínima dela. Ambos decorrem de uma única identidade, a regra da cadeia para a informação mútua. O terceiro resultado transforma a perda de entropia cruzada de qualquer modelo probabilístico em um limite inferior direto sobre a informação carregada por sua entrada.

<!--en:f53934d2-->
### Informação Mútua Condicional e a Regra da Cadeia

<!--en:5397a8eb-->
Estendamos o bit invertido em mais um passo. Suponha que $Z$ seja produzido invertendo $Y$ mais uma vez, de forma independente, com probabilidade $0.2$ — um bit justo enviado por duas linhas ruidosas em série, ou um rótulo seguido por uma característica ruidosa e uma cópia ruidosa dessa característica (:numref:`fig_mdl-it-bsc-chain`). Duas inversões em série agem como uma única inversão: o bit chega invertido se e somente se exatamente uma das duas linhas o inverter, o que ocorre com probabilidade $0.1\cdot0.8+0.9\cdot0.2=0.26$. O par $(X,Z)$ é, portanto, um bit invertido com $\delta=0.26$, resultando em $I(X;Z)=\ln2-H_b(0.26)=0.120$ nats. A segunda linha ruidosa eliminou dois terços dos $0.368$ nats que $Y$ carregava.

<!--en:22e280fd-->
![Duas inversões em série: um bit justo $X$ é invertido com probabilidade $0.1$ para produzir $Y$, e $Y$ é invertido com probabilidade $0.2$ para produzir $Z$; as duas inversões compõem-se em uma única inversão com probabilidade $0.26$. A segunda inversão remove dois terços da informação, e $I(X;Z\mid Y)=0$ expressa que $Z$ nada sabe sobre $X$ além do que $Y$ já sabe.](../img/mdl-it-bsc-chain.svg)

<!--en:d1a95bb9-->
Com três variáveis, surge uma nova pergunta: quanta informação $X$ e $Y$ compartilham uma vez que $Z$ já é conhecido? Assim como a entropia possui uma versão condicional, a informação mútua também possui:

<!--en:873d43c4-->
em que $H(X\mid Y,Z)$ é a entropia condicional de $X$ dado o par $(Y,Z)$. Escrevendo cada entropia condicional como uma esperança e combinando os logaritmos, obtém-se a forma em divergência $I(X; Y \mid Z) = \mathbb{E}_{z}\big[D_{\textrm{KL}}(P_{X,Y \mid z}\,\|\, P_{X \mid z} \otimes P_{Y \mid z})\big]$, que é simplesmente a informação mútua ordinária tomada em média sobre as distribuições condicionais para cada valor de $z$. Por ser uma esperança de divergências KL, $I(X; Y \mid Z)$ é sempre não negativa e é igual a zero se e somente se $X$ e $Y$ forem condicionalmente independentes dado $Z$.

<!--en:852dd854-->
Essa definição permite dividir a informação que o par $(Y,Z)$ carrega sobre $X$ em duas partes. Subtraindo e somando $H(X\mid Z)$ dentro de $I(X;Y,Z)=H(X)-H(X\mid Y,Z)$, obtemos

<!--en:4e9e1e79-->
Essa identidade é a *regra da cadeia para a informação mútua*, e vale em total generalidade quando cada termo é escrito na forma KL. Em palavras, o que $(Y,Z)$ nos diz sobre $X$ é igual ao que $Z$ nos diz somado ao que $Y$ acrescenta uma vez conhecido $Z$. Podemos igualmente condicionar primeiro em $Y$. Para nossas duas inversões em série, as duas ordenações decompõem o mesmo total de duas maneiras. Como $Z$ é gerado a partir de $Y$ e de ruído independente, uma vez conhecido $Y$, $Z$ não acrescenta mais nada sobre $X$: $I(X;Z\mid Y)=0$, de modo que colocar $Y$ primeiro fornece $I(X;Y,Z)=I(X;Y)+0=0.368$ nats. Colocar $Z$ primeiro divide os mesmos $0.368$ nats como $I(X;Z)+I(X;Y\mid Z)=0.120+I(X;Y\mid Z)$, restando $I(X;Y\mid Z)=0.248$ nats. Aqui, condicionar em $Z$ reduziu o que $Y$ revela sobre $X$, pois $Z$ já detém parte dessa informação. Como veremos na próxima subseção, contudo, o condicionamento também pode *aumentar* a informação mútua.

<!--en:d2282988-->
### A Desigualdade de Processamento de Dados

<!--en:3f8a6e7a-->
Em uma rede neural, cada camada oculta é calculada a partir da camada imediatamente abaixo, que por sua vez é calculada a partir da entrada. Esse processamento pode algum dia criar informação sobre a entrada que a camada anterior já não contivesse? Para as duas linhas ruidosas a resposta foi não, e o motivo nada tem a ver com bits em particular.

<!--en:c14ceaab-->
Três variáveis aleatórias $X, Y, Z$ formam uma *cadeia de Markov*, escrita $X \to Y \to Z$, quando $Z$ depende de $(X, Y)$ unicamente por meio de $Y$, isto é, $p(z \mid x, y) = p(z \mid y)$. Isso captura a estrutura exata do processamento sequencial: $Y$ é produzido a partir de $X$ (uma medição, um mapa de características ou uma camada oculta), e $Z$ é então calculado apenas a partir de $Y$, possivelmente com nova aleatoriedade. De forma equivalente, $X$ e $Z$ são condicionalmente independentes dado $Y$, de modo que $I(X; Z \mid Y) = 0$.

<!--en:0280bcdf-->
**Proposição (desigualdade de processamento de dados).** *Se $X \to Y \to Z$ for uma cadeia de Markov e as entropias envolvidas forem finitas, então*

<!--en:62d792b6-->
*com igualdade se e somente se $I(X; Y \mid Z) = 0$, isto é, se e somente se $X \to Z \to Y$ também for uma cadeia de Markov* :cite:`Cover.Thomas.1999`.

<!--en:29c52487-->
**Demonstração.** Expanda $I(X; Y, Z)$ pela regra da cadeia nas duas ordens:

<!--en:cbde2c4e-->
Pela propriedade de Markov, o último termo se anula, restando $I(X; Z) = I(X; Y) - I(X; Y \mid Z) \leq I(X; Y)$, pois a informação mútua condicional é não negativa. A igualdade vale se e somente se $I(X; Y \mid Z) = 0$. $\blacksquare$

<!--en:77a85d9d-->
Nenhum processamento de $Y$, seja determinístico ou aleatorizado, pode aumentar a informação que ele carrega sobre $X$. Para nossas duas inversões em série, a desigualdade simplesmente diz $0.120 \le 0.368$.

<!--en:16d0730e-->
Note que essa desigualdade depende estritamente da estrutura de cadeia de Markov, e não do condicionamento em geral: fora de uma cadeia de Markov, condicionar pode criar dependência onde não havia nenhuma. Suponha que $X$ e $Y$ sejam bits justos independentes e $Z = X \oplus Y$ seja seu OU exclusivo. Marginalmente, $X$ e $Y$ compartilham informação zero; contudo, assim que $Z$ é revelado, $Y$ determina $X$ por completo. O código a seguir calcula as informações mútuas tanto para as duas inversões em série quanto para essa tripla XOR.

<!--en:c543dbf4-->
Para as duas inversões, $I(X; Z \mid Y) = 0$ confirma numericamente a propriedade de Markov, e ambas as decomposições pela regra da cadeia de $I(X; Y, Z)$ resultam em $0.3681$ nats. Para o OU exclusivo, condicionar em $Z$ eleva a informação mútua entre $X$ e $Y$ de $0$ para o total de $\ln2=0.693$ nats de um bit.

<!--en:e556ae03-->
Quando o processamento não perde informação alguma? Pela proposição, a igualdade vale se e somente se $X\to Z\to Y$ também for uma cadeia de Markov, o que significa que $Z$ retém tudo o que $Y$ nos diz sobre $X$. Uma transformação invertível $Z=g(Y)$ certamente alcança isso, pois $Y$ pode ser recuperado a partir de $Z$. Ainda assim, um mapeamento também pode descartar parte de $Y$ sem perder informação sobre $X$, desde que tudo o que descarte não tenha relação com $X$. Por exemplo, o número total de caras em uma sequência de lançamentos de moeda preserva tudo o que a sequência diz sobre o viés da moeda, porque a ordem dos lançamentos não carrega informação sobre esse viés. Qualquer resumo $T(Y)$ com essa propriedade (de modo que $p(x \mid y)$ dependa de $y$ apenas por meio de $T(y)$ e, portanto, $I(X;T(Y))=I(X;Y)$) é chamado de *estatística suficiente*. As estatísticas suficientes de uma família exponencial (:numref:`sec_mdl-exponential-family`) são precisamente resumos desse tipo, com $Y$ fazendo o papel dos dados e $X$ o do parâmetro $\theta$ (munido de uma distribuição a priori para que $I(\theta;Y)$ seja bem definida).

<!--en:68b7cba0-->
A própria desigualdade de processamento de dados não requer entropias finitas nem densidades. Como a informação mútua é uma divergência KL, e nenhum mapeamento dos dados, aleatório ou determinístico, pode aumentar uma divergência KL (a :numref:`subsec_mdl-f-div-data-processing` demonstra isso para conjuntos enumeráveis, e o resultado vale em total generalidade), o Exercício :exref:`ex_mdl-mutual-information-dpi-from-f-divergence` converte esse fato em uma demonstração geral da desigualdade. Aplicar a desigualdade uma vez a um mapeamento invertível e outra vez à sua inversa também fornece a invariância por reparametrização da :numref:`sec_mdl-mi-nonlinear-correlation` sem exigir suavidade.

<!--en:2e54e127-->
Quando aplicada a redes profundas, a desigualdade de processamento de dados é fácil de interpretar de forma equivocada. As camadas de uma rede formam uma cadeia de Markov $X \to Z_1 \to Z_2 \to \cdots$, logo $I(X; Z_\ell)$ não pode crescer com a profundidade $\ell$. Daqui até o final desta parte, seja $Y$ um rótulo de previsão em vez da variável intermediária de uma cadeia. Tudo o que uma rede sabe sobre o rótulo precisa passar pela entrada, de modo que $Y \to X \to Z_1 \to Z_2 \to \cdots$ também é uma cadeia de Markov, e $I(Y; Z_\ell)$ tampouco pode crescer com $\ell$. Nenhuma arquitetura pode fazer surgir informação sobre o rótulo que estivesse ausente na entrada, e nenhuma camada posterior pode recuperar informação que uma camada anterior tenha descartado.

<!--en:d40c7a80-->
Isso *não* significa que a profundidade seja inútil. Camadas ocultas não acrescentam informação sobre o rótulo; em vez disso, reorganizam a informação existente para que uma camada final simples consiga lê-la. Suponha que o rótulo $Y$ seja um bit justo, e que a entrada $X \in \mathbb{R}^2$ seja uniforme no círculo de raio $1$ quando $Y=0$ e no círculo de raio $2$ quando $Y=1$. A entrada determina o rótulo com exatidão, logo $I(Y;X)=\ln2$, mas nenhuma reta separa dois círculos concêntricos. O melhor classificador linear posiciona sua fronteira de decisão tangente ao círculo interno: ele classifica corretamente todo o círculo interno, juntamente com um terço do círculo externo situado além da reta, alcançando acurácia de $2/3$. Aplique agora uma única característica não linear $Z=\|X\|^2$, que assume apenas os valores $1$ e $4$. Um simples limiar entre eles classifica cada ponto perfeitamente, embora $I(Y;Z)=\ln2$ não seja maior que $I(Y;X)$. A transformação não adicionou informação, mas tornou toda ela linearmente legível. O Exercício :exref:`ex_mdl-mutual-information-usable-information` formaliza uma noção de informação utilizável que contabiliza apenas o que uma família restrita de classificadores consegue extrair.

<!--en:1ad93300-->
Uma cautela final aplica-se à cadeia de entrada $X \to Z_1 \to Z_2 \to \cdots$. Para uma camada determinística, $H(Z_\ell\mid X)=0$. Se a representação for discreta ou quantizada, $I(X;Z_\ell)$ reduz-se simplesmente à entropia $H(Z_\ell)$; se for contínua, $I(X;Z_\ell)$ é tipicamente infinita (:numref:`subsec_mdl-mi-gaussian`). Como medida do quanto uma camada retém sobre sua entrada, $I(X;Z_\ell)$ só faz sentido quando a camada injeta ruído ou produz uma saída discreta.

<!--en:4968dd42-->
### A Desigualdade de Fano

<!--en:91fffbba-->
Uma previsão acurada exige informação mútua. Um classificador que alcança $5\%$ de erro em $1{,}000$ classes precisa receber uma entrada que carregue a maior parte da entropia do rótulo, e a desigualdade de Fano nos diz exatamente quanto.

<!--en:cefdef4c-->
**Proposição (desigualdade de Fano).** *Seja $Y$ uma variável com valores em um conjunto de $k$ elementos, seja $\hat Y=g(X)$ qualquer estimativa de $Y$ calculada a partir de $X$ e assumindo valores no mesmo conjunto, e seja $P_e=P(\hat Y\ne Y)$ sua probabilidade de erro. Então*

<!--en:37450ab4-->
O lado esquerdo tem uma interpretação limpa de codificação como o custo de reparar a estimativa $\hat Y$: são necessários $H_b(P_e)$ nats para especificar se $\hat Y$ está errada e, sempre que estiver errada (com probabilidade $P_e$), no máximo $\log(k-1)$ nats para especificar qual dos $k-1$ rótulos restantes é o correto. Quem dispõe tanto da estimativa quanto do reparo conhece $Y$ com exatidão, de modo que o reparo não pode custar menos que a incerteza sobre $Y$ deixada por $\hat Y$ — a qual, por processamento de dados, é pelo menos a incerteza deixada por $X$.

<!--en:2448cdd3-->
A demonstração transforma essa intuição em um limite exato usando um único artifício: uma variável indicadora que assinala se ocorreu um erro. O restante é apenas a regra da cadeia.

<!--en:116d0fb8-->
**Demonstração.** Seja $W = \mathbf{1}\{\hat Y \neq Y\}$ o indicador de erro. Expandimos $H(W, Y \mid \hat Y)$, a incerteza restante tanto sobre o erro quanto sobre o rótulo verdadeiro dada a estimativa, de duas maneiras. Primeiro, $W$ é completamente determinado por $(Y,\hat Y)$ e, portanto, não adiciona entropia, logo $H(W, Y \mid \hat Y) = H(Y \mid \hat Y)$. Segundo, a regra da cadeia fornece $H(W, Y \mid \hat Y) = H(W \mid \hat Y) + H(Y \mid W, \hat Y)$, e limitamos cada termo separadamente:

<!--en:a03058b1-->
* O condicionamento não pode aumentar a entropia, visto que $H(W)-H(W\mid\hat Y)=I(W;\hat Y)\ge0$. Portanto, $H(W \mid \hat Y) \leq H(W) = H_b(P_e)$.

<!--en:b4727a8a-->
* Quando $W=0$, o rótulo é igual a $\hat Y$ e tem incerteza zero. Quando $W=1$ (o que ocorre com probabilidade $P_e$), o rótulo deve ser um dos $k-1$ valores diferentes de $\hat Y$, de modo que sua entropia é no máximo $\log(k-1)$. Tomando a média sobre $W$, obtém-se $H(Y \mid W, \hat Y) \leq P_e \log(k-1)$.

<!--en:87d032b9-->
Combinando ambos os limites, obtemos $H(Y\mid\hat Y)\le H_b(P_e)+P_e\log(k-1)$. Por fim, como $\hat Y$ é calculada unicamente a partir de $X$, a tripla $Y \to X \to \hat Y$ forma uma cadeia de Markov, e a desigualdade de processamento de dados fornece $I(Y; \hat Y) \leq I(Y; X)$, ou equivalentemente $H(Y \mid \hat Y) \geq H(Y \mid X)$. $\blacksquare$

<!--en:f278d399-->
Observe que a contagem de $k-1$ rótulos restantes no segundo passo depende de $\hat Y$ assumir valores dentro do mesmo conjunto de rótulos. Se ao classificador for permitido responder “abster-se”, então $\log k$ deverá substituir $\log(k-1)$, e a desigualdade enunciada deixa de valer: para um bit justo $Y$ independente de $X$ e um classificador que sempre se abstém, $P_e=1$ e o lado esquerdo torna-se $H_b(1)+\ln1=0$, que fica abaixo de $H(Y\mid X)=\ln2$.

<!--en:9b230c79-->
No caso mais simples, o limite de Fano é exato. Para o bit invertido com a estimativa $\hat Y=X$, temos $P_e=0.1$ e $k=2$, de modo que o lado esquerdo é igual a $H_b(0.1)+0.1\ln1=0.325$, coincidindo exatamente com $H(Y\mid X)$.

<!--en:1b828271-->
Nenhum classificador, independentemente da arquitetura ou do procedimento de treinamento, pode superar o limite de Fano. Para $1{,}000$ classes balanceadas, $H(Y)=\ln1000=6.91$ nats; rearranjando a :eqref:`eq_mdl-fano` para $I(X;Y)$, obtém-se a informação mútua mínima necessária para atingir cada taxa de erro alvo.

<!--en:a594b16d-->
Alcançar $5\%$ de erro exige pelo menos $6.36$ dos $6.91$ nats de entropia do rótulo ($92\%$ do total), e até mesmo um classificador que erra metade das vezes precisa de $2.76$ nats, ou dois quintos do total.

<!--en:eee66f95-->
### O Certificado de Perda

<!--en:44130fe4-->
A desigualdade de Fano converte uma taxa de erro de classificação em um limite inferior sobre a informação mútua. Um modelo de linguagem, porém, não é avaliado por taxa de erro discreta; como quase todo modelo treinado por máxima verossimilhança, ele reporta em vez disso uma perda de entropia cruzada. Essa perda também fornece um limite inferior sobre a informação mútua, e a demonstração leva apenas três linhas.

<!--en:e01c2f93-->
**Proposição (uma perda certifica informação).** *Seja $q(y\mid x)$ qualquer modelo do rótulo dada a entrada, com perda de entropia cruzada $L=\mathbb{E}[-\log q(Y\mid X)]$ sob $P_{X,Y}$. Então*

<!--en:00387ed3-->
*e, para $k$ classes balanceadas, $I(X;Y)\ge\log k-L$.*

<!--en:7d2fe50e-->
**Demonstração.** Por definição, $I(X;Y)=H(Y)-H(Y\mid X)$. Para cada $x$, a entropia cruzada de $q(\cdot\mid x)$ sob $p(\cdot\mid x)$ excede a entropia condicional verdadeira de $p(\cdot\mid x)$ por $D_{\textrm{KL}}(p(\cdot\mid x)\,\|\,q(\cdot\mid x))\ge0$ (:numref:`sec_mdl-information_theory`). Tomando a média sobre $x$, obtém-se $H(Y\mid X)\le L$, e subtrair de $H(Y)$ conclui a demonstração. $\blacksquare$

<!--en:407f8237-->
Como a perda de teste em dados retidos estima $L$, a perda de teste de qualquer classificador ou modelo de linguagem certifica diretamente um limite inferior sobre a informação que sua entrada carrega. Por exemplo, um classificador de $10$ classes em rótulos balanceados com perda de teste de $0.3$ nats certifica que sua entrada carrega pelo menos $\ln10-0.3=2.0$ dos $2.30$ nats do rótulo. O limite vale mesmo que o modelo seja mal calibrado ou mal treinado; um modelo mais fraco simplesmente certifica um limite inferior menor. Esse é o limite variacional de :citet:`Barber.Agakov.2003` com um classificador atuando como decodificador, e a :numref:`sec_mdl-mi-variational-bounds` o desenvolve em uma família mais ampla de estimadores de informação mútua.

<!--en:fddc9ba5-->
O certificado é justo se e somente se $q(y\mid x)$ coincidir com a distribuição condicional verdadeira $p(y\mid x)$. No bit invertido, um modelo que prevê $\hat Y=X$ com confiança $c$ tem perda esperada $L=-0.9\log c-0.1\log(1-c)$, que avaliamos a seguir em quatro níveis de confiança.

<!--en:b5bf877e-->
Apenas o modelo calibrado ($c=0.9$) certifica os $0.368$ nats completos. Um modelo superconfiante ($c=0.99$) paga uma penalidade severa sempre que erra e certifica apenas $0.22$ nats, enquanto um subconfiante ($c=0.6$) certifica $0.14$ nats. Ainda assim, os quatro modelos fazem previsões discretas idênticas e erram $10\%$ das vezes, de modo que a desigualdade de Fano, que enxerga apenas a taxa de erro, certifica os $0.368$ nats completos para todos eles. A perda de entropia cruzada enxerga também as probabilidades previstas e penaliza a má calibração. Ambos os resultados limitam superiormente a mesma entropia condicional $H(Y\mid X)$ (Fano via taxa de erro e o certificado via perda), convertendo cada limite superior em um limite inferior sobre $I(X;Y)$. Na verdade, os dois estão ainda mais intimamente conectados do que parece: o Exercício :exref:`ex_mdl-mutual-information-certificate-and-fano` mostra que o próprio limite de Fano é o certificado de perda de um modelo específico, e que um classificador bem calibrado que sabe quando está incerto pode certificar estritamente mais.

<!--en:a19060e9-->
## Comunicação e Compressão

<!--en:dfe25c75-->
Shannon formulou duas questões fundamentais de engenharia cujas respostas revelam-se um máximo e um mínimo da informação mútua: quanta informação um canal ruidoso pode transmitir de forma confiável e quão pouca informação um compressor com perdas precisa manter. Leitores interessados sobretudo em aprendizado de representações podem passar rapidamente por capacidade de canal em uma primeira leitura, ao passo que a teoria de taxa–distorção é essencial porque a parte final desta seção baseia-se diretamente nela.

<!--en:0efd7e03-->
### Capacidade de Canal

<!--en:8a9e12e9-->
Quanta informação consegue sobreviver a uma linha de comunicação que inverte cada bit independentemente com probabilidade $\delta$? Um *canal* sem memória é especificado por uma distribuição condicional $p(y\mid x)$ aplicada de forma independente a cada símbolo de entrada, contando cada símbolo transmitido como um uso do canal. Nosso bit invertido é exatamente um canal desse tipo, com entrada $X$ e saída $Y$. Embora o ruído do canal seja fixo, o transmissor é livre para escolher a distribuição de entrada $p(x)$. A *capacidade* do canal é a informação mútua máxima alcançável sobre todas as escolhas de distribuição de entrada, medida em nats por uso:

<!--en:56bb54e2-->
Um transmissor que envia majoritariamente zeros subutiliza o canal, já que uma entrada assim carrega pouca entropia desde o início. O teorema de codificação de canal de Shannon confere a essa grandeza seu significado operacional. Definindo a *taxa* de um código como o número de nats de mensagem que ele entrega por uso do canal, Shannon mostrou que, codificando longos blocos de símbolos, é possível transmitir de modo confiável — com probabilidade de erro tão pequena quanto desejado — a qualquer taxa abaixo de $C$, ao passo que a comunicação confiável é impossível a qualquer taxa acima de $C$ :cite:`Shannon.1948,Cover.Thomas.1999`. Enunciamos esse teorema sem demonstração.

<!--en:6cbd7c60-->
Para o canal de inversão de bits, conhecido como *canal binário simétrico*, calcular a capacidade leva uma única linha. Escreva $I(X;Y)=H(Y)-H(Y\mid X)$. Cada linha de $p(y\mid x)$ é $(1-\delta,\delta)$ a menos de ordenação, logo $H(Y\mid X)=H_b(\delta)$ independentemente da distribuição de entrada. Por outro lado, $H(Y)\le\ln2$, com igualdade se e somente se $Y$ for uniforme. Como $P(Y=1)=\delta+P(X=1)(1-2\delta)$, sempre que $\delta\ne\tfrac12$ a saída é uniforme se e somente se a entrada for uniforme. Logo,

<!--en:1625d486-->
alcançada pela entrada uniforme. Em $\delta=0.1$, isso recupera os $0.368$ nats do nosso bit invertido (cuja entrada já era uniforme); para as duas linhas em série ($\delta=0.26$), a capacidade cai para $0.120$ nats. Em $\delta=\tfrac12$, a saída é independente da entrada e a capacidade se anula. Em $\delta=1$, a capacidade retorna aos $\ln2$ nats completos, pois um receptor que sabe que todo bit foi invertido pode simplesmente desinvertê-lo: o ruído destrói informação apenas na medida em que o receptor não consegue predizê-lo. O código a seguir varre primeiro a distribuição de entrada para o canal com $\delta=0.1$ e, em seguida, varre a probabilidade de inversão $\delta$ sob uma entrada uniforme.

<!--en:fd72b7d0-->
Uma entrada que envia $1$ apenas $10\%$ das vezes tem somente $H_b(0.1)=0.325$ nats a oferecer e consegue fazer passar $0.146$ deles — dois quintos do que a entrada uniforme alcança. O painel esquerdo da :numref:`fig_mdl-it-capacity-rd` traça a capacidade como função de $\delta$. Redes neurais contêm canais próprios: o dropout apaga uma característica com probabilidade $\alpha$ e a deixa passar caso contrário, e o Exercício :exref:`ex_mdl-information-theory-binary-channels` mostra que uma característica binária pode transmitir no máximo $(1-\alpha)\ln2$ nats por ele.

<!--en:f3270016-->
![As duas curvas operacionais de Shannon, em nats. Esquerda: a capacidade $C=\ln2-H_b(\delta)$ do canal binário simétrico, com o bit invertido ($\delta=0.1$) e as duas inversões em série ($\delta=0.26$) assinalados; um canal que inverte com probabilidade $1/2$ não transmite nada, enquanto um que sempre inverte transmite os $\ln2$ completos. Direita: a função taxa–distorção gaussiana para uma fonte de variância $\sigma_X^2=1$; a taxa diverge quando $D\to0$ e atinge zero assim que $D$ alcança a variância da fonte.](../img/mdl-it-capacity-rd.svg)

<!--en:f485ea58-->
### Taxa–Distorção

<!--en:e0a42511-->
A compressão sem perdas exige $H(X)$ nats por símbolo (:numref:`sec_mdl-coding-compression`), o que significa que um código exato sem perdas para uma fonte contínua exigiria infinitos nats. Na prática, uma reconstrução aproximada costuma ser tudo de que precisamos: um codec de imagem pode perturbar ligeiramente os pixels, e uma representação aprendida pode descartar deliberadamente detalhes irrelevantes. Suponha que escolhamos uma medida de *distorção* não negativa $d(x,\hat x)\ge0$ que avalie quão bem $\hat x$ reconstrói $x$, e permitamos uma distorção média de no máximo $D$. De quão poucos nats por amostra precisamos? A *função taxa–distorção* responde a isso como a informação mútua mínima que um codificador $p(\hat x\mid x)$ deve reter para permanecer dentro do orçamento de distorção:

<!--en:7d71cff4-->
Um orçamento de distorção mais apertado exige mais informação. O teorema de taxa–distorção de Shannon espelha o teorema de codificação de canal, com a taxa medindo agora os nats que um código gasta por amostra da fonte: códigos de bloco operando a qualquer taxa acima de $R(D)$ conseguem atingir distorção média $D$, ao passo que nenhum código abaixo de $R(D)$ consegue :cite:`Shannon.1959`.

<!--en:ebfc90b1-->
Na prática, costuma ser mais fácil substituir a restrição rígida de distorção por uma penalidade, minimizando $I(X;\hat X)+\lambda\,\mathbb{E}[d(X,\hat X)]$ sobre todos os codificadores para um multiplicador $\lambda>0$. Cada codificador corresponde a um ponto no plano distorção–taxa situado sobre ou acima da curva $R(D)$, e o objetivo penalizado é constante ao longo de retas de inclinação $-\lambda$. Como $R(D)$ é convexa, o mínimo ocorre onde uma reta de inclinação $-\lambda$ toca a curva por baixo: um $\lambda$ maior seleciona menor distorção a uma taxa mais alta. O gargalo de informação da :numref:`sec_mdl-information-bottleneck` é formulado exatamente nessa forma lagrangiana.

<!--en:db6dcac7-->
**Proposição (taxa–distorção gaussiana).** *Para uma fonte $X\sim\mathcal N(0,\sigma_X^2)$ sob erro quadrático $d(x,\hat x)=(x-\hat x)^2$,*

<!--en:32b03cfb-->
Inverter essa fórmula para a distorção fornece $D=\sigma_X^2 e^{-2R}$: cada bit adicional de taxa ($\ln2$ nats) reduz o erro quadrático por um fator de quatro.

<!--en:babea475-->
**Demonstração.** O limite inferior é o passo principal e apoia-se em um único fato da :numref:`subsec_mdl-gaussian-max-entropy`: entre todas as densidades com variância $s^2$, a gaussiana maximiza a entropia diferencial em $\tfrac12\log(2\pi e s^2)$, que cresce com $s^2$. Tome qualquer codificador que satisfaça $\mathbb{E}[(X-\hat X)^2]\le D$. Então

<!--en:3fa9d5f6-->
A segunda igualdade vale porque subtrair o valor conhecido $\hat X$ apenas desloca a densidade condicional sem alterar sua entropia. A primeira desigualdade usa o fato de que condicionar não pode aumentar a entropia, e a segunda aplica o limite gaussiano de entropia máxima, já que o erro de reconstrução $X-\hat X$ tem variância no máximo $\mathbb{E}[(X-\hat X)^2]\le D$. Quando $D\ge\sigma_X^2$, um codificador constante que não transmite nada e sempre produz a média $0$ já atende ao orçamento, logo $R(D)=0$.

<!--en:54a2851c-->
Resta construir um codificador que atinja esse limite para $D<\sigma_X^2$. Fixe $\sigma_X^2=1$ e adicione ruído gaussiano independente: $Z=X+\sigma\epsilon$ com $\epsilon\sim\mathcal N(0,1)$ e $\sigma>0$. Então $\textrm{Cov}(X,Z)=1$ e $\textrm{Var}(Z)=1+\sigma^2$, resultando em correlação ao quadrado $\rho_{XZ}^2=1/(1+\sigma^2)$. Aplicar a :eqref:`eq_mdl-gaussian_mi` fornece a informação mútua retida por esse codificador:

<!--en:930c035d-->
Agora reconstrua $X$ usando a média condicional $\hat X=\mathbb{E}[X\mid Z]=Z/(1+\sigma^2)$, a regressão linear ótima de $X$ em $Z$ com inclinação $\textrm{Cov}(X,Z)/\textrm{Var}(Z)$. Seu erro quadrático médio é a variância condicional $D=1-1/(1+\sigma^2)=\sigma^2/(1+\sigma^2)$, que varre todo o intervalo $(0,1)$ conforme $\sigma$ varia. Como $\hat X$ é um reescalonamento invertível de $Z$, temos $I(X;\hat X)=\tfrac12\log(1+\sigma^{-2})=\tfrac12\log(1/D)$. Para uma variância geral $\sigma_X^2$, basta reescalonar $X$ e $\hat X$. $\blacksquare$

<!--en:b7a7aa6a-->
O codificador usado nesta demonstração — um sinal corrompido por ruído gaussiano independente — é conhecido como *canal gaussiano* com razão sinal-ruído $\sigma^{-2}$, e a :eqref:`eq_mdl-gaussian-channel` é sua capacidade (Exercício :exref:`ex_mdl-mutual-information-gaussian-channel`). O processo direto de adição de ruído de um modelo de difusão (:numref:`chap_diffusion`) é precisamente um canal desse tipo: independentemente da distribuição dos dados, uma coordenada ruidosa com razão sinal-ruído $s$ carrega no máximo $\tfrac12\log(1+s)$ nats sobre seu valor limpo. O código a seguir simula esse codificador em um milhão de amostras para $\sigma^2=1/9$, $1$ e $3$ (correspondentes a $D=0.1$, $0.5$ e $0.75$) e verifica seu erro quadrático.

<!--en:e0c725cf-->
Os erros quadráticos empíricos coincidem com $D$ dentro de poucos milésimos: uma distorção de $D=0.1$ custa $1.15$ nats por amostra, $D=0.5$ custa $0.35$ nats (meio bit) e $D=0.75$ custa $0.14$ nats.

<!--en:5defefa6-->
Tenha em mente que esse codificador ruidoso atinge $R(D)$ como informação mútua, ainda não como tamanho real de arquivo. Um código prático precisa mapear amostras em cadeias discretas de bits e aproxima-se da curva taxa–distorção apenas codificando longos blocos de amostras conjuntamente. Qualquer código escalar que quantize uma amostra por vez permanece estritamente acima da curva. O exemplo mais simples guarda apenas o sinal de $X$: ele gasta $\ln2=0.693$ nats e reconstrói $\pm\sqrt{2/\pi}$ (a média de $|X|$), incorrendo em erro quadrático $1-2/\pi=0.363$, ao passo que a curva taxa–distorção pede apenas $0.506$ nats para essa distorção.

<!--en:2bc2a9e3-->
O painel direito da :numref:`fig_mdl-it-capacity-rd` mostra a curva completa. Quando $D\to0$, a taxa necessária cresce sem limite — refletindo a informação infinita em uma cópia exata de uma variável contínua — e cai a $0$ assim que $D$ atinge $\sigma_X^2$. Essa subida íngreme perto de $D=0$ explica por que geradores modernos de imagens comprimem as imagens antes de modelá-las: os detalhes mais finos e quase imperceptíveis dos pixels consomem a imensa maioria dos bits, de modo que a :numref:`sec_diffusion-latent` os delega a um autoencoder.

<!--en:e756e257-->
## O Gargalo de Informação

<!--en:2a9ea7e5-->
Uma boa representação deve manter o que prevê o rótulo e descartar o restante. À primeira vista, descartar qualquer coisa pode parecer contraproducente, já que a desigualdade de processamento de dados nos diz que jogar informação fora jamais pode melhorar o preditor ótimo de Bayes. Na prática, contudo, detalhes irrelevantes trazem um custo real. Uma fotografia de um cachorro também codifica a iluminação, o gramado e a posição exata no quadro em que o animal aparece. Armazenar todas essas nuances custa nats extras, e um classificador treinado em um número finito de imagens pode facilmente confundi-las com pistas genuínas sobre o rótulo. O gargalo de informação formaliza essa contrapartida usando duas informações mútuas: trata-se de um problema de taxa–distorção no qual o próprio rótulo define a distorção.

<!--en:d301883b-->
### O Objetivo do Gargalo

<!--en:edcfbabd-->
Seja $Z$ uma representação de uma entrada $X$ gerada por um codificador estocástico $p(z\mid x)$, e seja $Y$ o rótulo alvo. Quando $Z$ é contínua, o codificador deve ser estocástico, pois um mapeamento determinístico tipicamente resultaria em $I(X;Z)=\infty$ (:numref:`subsec_mdl-mi-gaussian`). O *gargalo de informação* :cite:`Tishby.Pereira.Bialek.1999` busca uma representação $Z$ que retenha o mínimo possível de $X$ ao mesmo tempo que preserva o máximo possível sobre $Y$:

<!--en:0b1b220c-->
Aqui, $I(X;Z)$ é a taxa — quanta informação a representação mantém sobre a entrada — enquanto $I(Y;Z)$, ponderada por $\beta>0$, é a informação que ela mantém sobre o rótulo. Como o codificador vê apenas $X$, as variáveis formam uma cadeia de Markov $Y\to X\to Z$, e a desigualdade de processamento de dados impõe $I(Y; Z) \leq \min\{I(X; Y),\, I(X; Z)\}$. Uma representação jamais pode saber mais sobre o rótulo do que a entrada sabe, nem pode prever bem sem manter informação da entrada.

<!--en:634e091e-->
O multiplicador $\beta$ governa a contrapartida, e seus dois extremos são fáceis de compreender. Sempre que $\beta\le1$, não manter nada é ótimo: pela desigualdade acima, $I(X;Z)-\beta I(Y;Z)\ge(1-\beta)\,I(X;Z)\ge0$, e um codificador constante que ignora $X$ por completo atinge $I(X;Z)=I(Y;Z)=0$. Quando o codificador constante é ótimo, dizemos que o gargalo *colapsa*. Inversamente, à medida que $\beta$ cresce, o termo do rótulo domina e o codificador preserva tudo o que ajuda a prever $Y$. Nesse limite, $I(Y;Z)$ aproxima-se de seu teto $I(X;Y)$, e a representação aproxima-se de uma *estatística suficiente minimal*: o resumo mais conciso de $X$ que ainda prevê $Y$ tão bem quanto o próprio $X$. É claro que, quando o codificador é restrito a uma família paramétrica — como toda rede neural —, ele pode estacionar aquém desse teto.

<!--en:b183f06e-->
**Proposição (o gargalo como um problema de taxa–distorção).** *Se $Y\to X\to Z$ for uma cadeia de Markov, então*

<!--en:7ed4580c-->
**Demonstração.** Expanda $I(Y;X,Z)$ pela regra da cadeia nas duas ordens: $I(Y;Z)+I(Y;X\mid Z)=I(Y;X)+I(Y;Z\mid X)$. A propriedade de Markov fornece $I(Y;Z\mid X)=0$. Escrever a informação mútua condicional restante na forma KL resulta em $I(Y;X\mid Z)=\mathbb{E}_{(x,z)}\big[D_{\textrm{KL}}(p(y\mid x,z)\,\|\,p(y\mid z))\big]$, e a propriedade de Markov simplifica $p(y\mid x,z)$ para $p(y\mid x)$. $\blacksquare$

<!--en:0870d5ca-->
Substituir a :eqref:`eq_mdl-ib-as-rd` no objetivo transforma a :eqref:`eq_mdl-ib_lagrangian` em $I(X;Z)+\beta\,\mathbb{E}[d(X,Z)]-\beta I(X;Y)$, com distorção $d(x,z)=D_{\textrm{KL}}(p(y\mid x)\,\|\,p(y\mid z))$. Como o último termo $\beta I(X;Y)$ não depende do codificador, o gargalo de informação é precisamente a forma lagrangiana de um problema de taxa–distorção. Em vez de pedir ao projetista que construa manualmente uma métrica de distorção, o rótulo a fornece automaticamente: um código $z$ é uma representação fiel de $x$ sempre que prevê $Y$ com a mesma precisão que $x$. Diferentemente da taxa–distorção ordinária, contudo, essa distorção depende do próprio codificador por meio de $p(y\mid z)$, tornando a otimização consideravelmente mais difícil.

<!--en:208ec15c-->
### O Gargalo de Informação Gaussiano

<!--en:246ec7e3-->
Em um cenário especial, todas as grandezas do gargalo de informação podem ser resolvidas em forma fechada :cite:`Chechik.Globerson.Tishby.ea.2005`. Tome $(X, Y)$ como nosso par gaussiano com $\rho = 0.9$, para o qual $I(X; Y) = 0.830$ nats, e use o codificador de ruído aditivo da :numref:`subsec_mdl-rate-distortion`:

<!--en:65f444da-->
parametrizado unicamente pela escala de ruído $\sigma$. A taxa $I(X;Z)$ já é dada pela :eqref:`eq_mdl-gaussian-channel`. Para o rótulo, $\textrm{Cov}(Y,Z)=\textrm{Cov}(Y,X)=\rho$ e $\textrm{Var}(Z)=1+\sigma^2$, logo $\rho_{YZ}^2=\rho^2/(1+\sigma^2)$. Aplicar a :eqref:`eq_mdl-gaussian_mi` fornece ambas as informações mútuas:

<!--en:0e917b0d-->
Conforme $\sigma$ diminui de $\infty$ até $0$, a representação passa suavemente de não saber nada sobre $X$ para conhecer $X$ com exatidão, e sua informação sobre o rótulo sobe de $0$ até o teto de processamento de dados de $0.830$ nats.

<!--en:0e17b955-->
Para visualizar essa contrapartida diretamente, escreva $u=I(X;Z)$ para a taxa (reservando $R$ para a função taxa–distorção $R(D)$). Inverter a :eqref:`eq_mdl-gaussian-ib-info` fornece $\sigma^{-2}=e^{2u}-1$, donde $1/(1+\sigma^2)=1-e^{-2u}$, expressando a informação sobre o rótulo diretamente como função da taxa:

<!--en:dec7cfba-->
A derivada decresce monotonicamente de $\rho^2$ em $u=0$ rumo a $0$, de modo que a curva é estritamente côncava. Partindo da origem com inclinação $\rho^2=0.81$, o primeiro nat de informação da entrada compra no máximo $0.81$ nats de informação sobre o rótulo, e cada nat subsequente produz retornos decrescentes à medida que $I(Y;Z)$ se aproxima de $I(X;Y)$. :citet:`Chechik.Globerson.Tishby.ea.2005` demonstraram que, para um par gaussiano, nenhum codificador, linear ou não linear, pode superar essa curva, tornando-a a fronteira ótima exata; utilizamos esse resultado sem demonstração. Para qualquer $\beta$ escolhido, o minimizador do lagrangiano seleciona um único *ponto de operação* ao longo dessa fronteira.

<!--en:4390507e-->
**Proposição (ponto de operação e colapso).** *No gargalo gaussiano com $\rho^2<1$, o lagrangiano $u-\beta\,I(Y;Z)$ é convexo em $u$, com derivada $1-\beta\rho^2$ em $u=0$. Para $\beta\le1/\rho^2$, seu mínimo é $u=0$, o codificador constante. Para $\beta>1/\rho^2$, o minimizador e sua informação sobre o rótulo são*

<!--en:bb9b312d-->
**Demonstração.** Como $I(Y;Z)$ é côncava em $u$, o lagrangiano $u-\beta I(Y;Z)$ é convexo, com derivada $1-\beta\rho^2/(\rho^2+(1-\rho^2)e^{2u})$. Em $u=0$, essa derivada vale $1-\beta\rho^2$. Sempre que $\beta\rho^2\le1$, a derivada é não negativa em $u=0$ e estritamente crescente, de modo que o mínimo sobre $u\ge0$ ocorre em $u=0$. Caso contrário, igualar a derivada a zero fornece $\rho^2+(1-\rho^2)e^{2u}=\beta\rho^2$, ou $e^{2u}=\rho^2(\beta-1)/(1-\rho^2)$. Substituir $\rho^2e^{-2u}=(1-\rho^2)/(\beta-1)$ em $I(Y;Z)=-\tfrac12\log(1-\rho^2+\rho^2e^{-2u})$ resulta na segunda expressão. $\blacksquare$

<!--en:1ba7e94f-->
Anteriormente, o argumento geral de processamento de dados garantia o colapso para $\beta\le1$. Para o par gaussiano com $\rho=0.9$, o colapso estende-se na verdade até $\beta\le1/\rho^2=1.235$. Abaixo desse limiar, cada nat de taxa adiciona $1$ ao objetivo enquanto o reduz em no máximo $\beta\rho^2\le1$, pois a inclinação da fronteira jamais excede seu valor inicial $\rho^2$. Acima do limiar, aumentar $\beta$ desliza o ponto de operação fronteira acima em direção ao teto: $\beta=2$ fornece $u^*=\tfrac12\ln(0.81/0.19)=0.725$ nats de taxa e $0.484$ nats de informação sobre o rótulo, enquanto $\beta=16$ atinge $2.079$ e $0.798$ nats. A :numref:`fig_mdl-ib-tradeoff` traça essa fronteira e seus pontos de operação no *plano de informação*, com a taxa $I(X;Z)$ no eixo horizontal e a informação sobre o rótulo $I(Y;Z)$ no eixo vertical.

<!--en:1dd2c63d-->
![O plano de informação do gargalo gaussiano com $\rho = 0.9$. A fronteira côncava descreve o maior valor atingível de $I(Y;Z)$ em cada taxa $I(X;Z)$; a região sombreada acima dela é inviável, e o teto tracejado é o limite de processamento de dados $I(X;Y) = -\tfrac{1}{2}\log(1-\rho^2) \approx 0.830$ nats. A fronteira parte da origem com inclinação $\rho^2$, e o multiplicador seleciona o ponto em que a inclinação vale $1/\beta$; para $\beta\le1/\rho^2\approx1.23$, esse ponto colapsa na origem.](../img/mdl-it-ib-tradeoff.svg)

<!--en:f205f04a-->
Uma transição de fase tão abrupta merece ser verificada numericamente: a proposição prevê que o codificador ótimo não mantém nada em $\beta=1.2$, mas já retém informação em $\beta=1.25$. A seguir, minimizamos o lagrangiano diretamente sobre uma grade de $4{,}001$ escalas de ruído sem invocar a solução em forma fechada.

<!--en:2d026be7-->
A busca em grade e a solução em forma fechada concordam até o milésimo de nat, confirmando o limiar de colapso exatamente como a proposição prevê: em $\beta=1.2$, o codificador constante é ótimo, ao passo que em $\beta=1.25$ o codificador já retém $0.032$ nats. Note que exatamente esse mesmo codificador com escala de ruído $\sigma$ também atinge a curva taxa–distorção $R(D)$ para erro quadrático em $D=\sigma^2/(1+\sigma^2)$. A taxa–distorção avalia o codificador pelo quão bem ele reconstrói $X$, enquanto o gargalo de informação o avalia pelo quão bem ele prevê $Y$.

<!--en:d8c7a5d0-->
### O Gargalo de Informação Variacional

<!--en:0bfdcea0-->
Para um par gaussiano, pudemos calcular analiticamente ambas as informações mútuas no objetivo do gargalo. Em dados reais não conseguimos calcular nenhuma das duas, porque a distribuição conjunta verdadeira é desconhecida: tudo o que observamos são amostras $(x,y)$ pareadas com um codificador $p(z\mid x)$ que escolhemos. O *gargalo de informação variacional* :cite:`Alemi.Fischer.Dillon.ea.2017` torna o objetivo treinável ao substituir cada informação mútua por um limite tratável que pode ser estimado a partir de amostras.

<!--en:c3497264-->
Para o termo do rótulo, já dispomos do limite necessário. Introduza um decodificador $q(y\mid z)$ (um classificador que prevê o rótulo a partir da representação) com perda de entropia cruzada $L_Z=\mathbb{E}[-\log q(Y\mid Z)]$. Aplicar o certificado de perda da :eqref:`eq_mdl-info-certificate` ao par $(Z,Y)$ fornece imediatamente $I(Y;Z)\ge H(Y)-L_Z$.

<!--en:48219d90-->
Como queremos *minimizar* a taxa $I(X;Z)$, precisamos em vez disso de um limite superior para ela. Escreva a taxa na forma condicional da :eqref:`eq_mdl-mi-conditional-form`, $I(X;Z)=\mathbb{E}_x\big[D_{\textrm{KL}}(p(z\mid x)\,\|\,p(z))\big]$. Embora o codificador $p(z\mid x)$ seja conhecido, a marginal agregada $p(z)$ não o é, pois toma a média de $p(z\mid x)$ sobre a distribuição desconhecida dos dados. Substitua $p(z)$ por qualquer densidade a priori fixa $r(z)$ de nossa escolha, como uma normal padrão. Usando a identidade $\log\frac{p(z\mid x)}{r(z)}=\log\frac{p(z\mid x)}{p(z)}+\log\frac{p(z)}{r(z)}$ e tomando esperanças sobre $x$ e $z$, obtemos

<!--en:3b2c638d-->
Qualquer discrepância entre nossa priori escolhida $r$ e a marginal verdadeira $p(z)$ só pode inflar o limite da taxa; o Exercício :exref:`ex_mdl-mutual-information-vae-rate` calcula essa folga explicitamente para um codificador gaussiano. Combinar ambos os limites mostra que o termo KL no lado esquerdo da :eqref:`eq_mdl-vib-rate-bound` somado a $\beta L_Z$ limita superiormente o objetivo do gargalo da :eqref:`eq_mdl-ib_lagrangian` a menos da constante $\beta H(Y)$. Como ambos os termos são esperanças simples sobre exemplos de treinamento, uma rede neural pode minimizar esse limite diretamente com descida de gradiente estocástica.

<!--en:17f259a8-->
Qualquer pessoa que já tenha treinado um autoencoder variacional reconhecerá imediatamente o lado esquerdo da :eqref:`eq_mdl-vib-rate-bound`. Um autoencoder variacional (:numref:`sec_diffusion-latent`) é precisamente essa mesma construção com a entrada servindo como seu próprio rótulo: um codificador $p(z\mid x)$, uma priori fixa $r(z)$ e um decodificador que reconstrói $x$ a partir de $z$ em vez de prever um rótulo de classe separado. Sua perda de treinamento é o erro de reconstrução mais uma penalidade KL ponderada. Vista por nossas lentes, essa penalidade KL é um limite superior sobre a taxa, limitando quantos nats o código latente pode armazenar sobre a entrada, enquanto o erro de reconstrução faz o papel da distorção. Apenas a posição do peso de contrapartida difere: a :eqref:`eq_mdl-ib_lagrangian` multiplica a informação preservada por $\beta$, ao passo que um autoencoder variacional coloca seu peso no termo de taxa KL, de modo que um peso KL grande lá corresponde a um $\beta$ pequeno aqui.

<!--en:951b1d19-->
A perda de entropia cruzada do decodificador e a divergência KL até uma priori são as únicas grandezas nesta seção que podem ser avaliadas apenas a partir de amostras — fornecendo um limite inferior sobre uma informação mútua e um limite superior sobre outra. Todos os demais números que calculamos dependiam de conhecer a distribuição conjunta, algo de que nunca dispomos para imagens ou textos reais. Na :numref:`sec_mdl-mi-estimation`, perguntamos quanto sobre a informação mútua pode ser estimado apenas a partir de amostras.

<!--en:30ac03ff-->
## Resumo

<!--en:4fd3ebe5-->
A informação mútua é a divergência KL entre uma distribuição conjunta e o produto de suas marginais, $I(X;Y)=D_{\textrm{KL}}(P_{X,Y}\,\|\,P_X\otimes P_Y)$; ela se anula se e somente se $X$ e $Y$ forem independentes e é invariante sob reparametrizações invertíveis de qualquer uma das variáveis. Diferentemente da correlação linear, ela detecta dependência não linear — atribuindo $1.14$ nats a $X$ e $Y=X^2+0.3\epsilon$ mesmo que sua correlação seja zero. Pela desigualdade de processamento de dados, o processamento sequencial não pode criar informação, embora camadas de redes neurais possam reorganizar a informação existente para torná-la mais fácil de ser lida por um classificador. A desigualdade de Fano converte qualquer taxa de erro alvo em um requisito mínimo de informação mútua, e a perda de entropia cruzada $L$ de qualquer modelo probabilístico certifica $I(X;Y)\ge H(Y)-L$. A capacidade de canal e a função taxa–distorção de Shannon surgem como o máximo da informação mútua sobre as entradas e o seu mínimo sobre codificadores com perdas. Por fim, o gargalo de informação $\min I(X;Z)-\beta I(Y;Z)$ formula o aprendizado de representações como um problema de taxa–distorção cuja distorção é fornecida pelo rótulo: para um par gaussiano, ele colapsa até que $\beta$ supere $1/\rho^2$ e, em sua forma variacional, sua penalidade de taxa torna-se o conhecido regularizador KL de um autoencoder variacional.

<!--en:2294243a-->
## Exercícios

<!--en:b9514c15-->
1. [code] **Pares raros e PMI.** A informação mútua pontual da :eqref:`eq_mdl-pmi_def` corrige contagens de coocorrência pelas frequências das duas palavras (:numref:`subsec_mdl-pmi`).
    1. Mostre que $\textrm{pmi}(x, y) \leq \min\{-\log p_X(x), -\log p_Y(y)\}$. Quando cada um dos dois limites é atingido?
    1. Estenda `counts` com uma quarta primeira palavra *sri* e uma quarta segunda palavra *lanka* que ocorrem apenas no bigrama “sri lanka”, com contagem $2$. Recalcule a pmi de “new york”, “machine learning”, “the day” e “sri lanka”, e repita com contagem $1$. Contagens nulas produzem $\textrm{pmi} = -\infty$ e fazem `(p * pmi).sum()` retornar `nan`, portanto restrinja as somas às células não nulas, como faz `mutual_information`.
    1. Compare as contribuições $p_{X,Y}(x, y)\,\textrm{pmi}(x, y)$ de “new york” e “sri lanka” para $I(X;Y)$. Em seguida, some $1$ a cada contagem e recalcule ambos os valores de pmi. Qual dessas pontuações você usaria para ranquear colocações, e por quê?
   :exlabel:`ex_mdl-mutual-information-rare-pairs`

<!--en:967370ca-->
1. **Informação versus informação utilizável.** Um rótulo $Y$ é um bit justo. Dado $Y = 0$, a entrada $X \in \mathbb{R}^2$ é uniforme no círculo de raio $1$ e, dado $Y = 1$, é uniforme no círculo de raio $2$. Uma representação calcula $Z = \|X\|^2$.
    1. Mostre que $I(Y;Z) = I(Y;X) = \ln 2$, embora $x \mapsto \|x\|^2$ não seja invertível. Qual condição de igualdade na desigualdade de processamento de dados da :numref:`subsec_mdl-dpi` é satisfeita?
    1. Mostre que nenhum classificador linear $\hat y = \mathbf{1}(\mathbf{w}^\top \mathbf{x} + b > 0)$ classifica todas as entradas corretamente, ao passo que um limiar sobre $Z$ o faz.
    1. As camadas de uma rede formam uma cadeia de Markov $X \to Z_1 \to Z_2 \to \cdots$. Mostre que o erro do melhor classificador de qualquer tipo que lê $Z_\ell$ não pode diminuir conforme $\ell$ cresce. Ainda assim, a acurácia de um classificador linear ajustado a $Z_\ell$ frequentemente aumenta com $\ell$. Por que não há contradição?
    1. :citet:`Xu.Zhao.Song.ea.2020` medem a informação que uma família $\mathcal{V}$ de preditores $q(y \mid x)$ consegue extrair. Seja $H_{\mathcal{V}}(Y \mid X) = \inf_{q \in \mathcal{V}} \mathbb{E}[-\log q(Y \mid X)]$, e seja $H_{\mathcal{V}}(Y)$ o mesmo ínfimo sobre os preditores em $\mathcal{V}$ que ignoram sua entrada. A *informação utilizável* é

       $$I_{\mathcal{V}}(X \to Y) = H_{\mathcal{V}}(Y) - H_{\mathcal{V}}(Y \mid X).$$

       Seja $\mathcal{V}$ a regressão logística sobre a entrada dada. Mostre que $I_{\mathcal{V}}(X \to Y) = 0$ e $I_{\mathcal{V}}(Z \to Y) = \ln 2$. Para $X$, use o fato de que a perda logística esperada é convexa em $(\mathbf{w}, b)$ e permanece inalterada quando $\mathbf{w}$ é rotacionado. Qual desigualdade da :numref:`subsec_mdl-dpi` é violada por $I_{\mathcal{V}}$?
   :exlabel:`ex_mdl-mutual-information-usable-information`

<!--en:d6f095fe-->
1. **Sinergia e o diagrama de Venn.** Sejam $X$ e $Y$ bits justos independentes e $Z = X \oplus Y$ seu OU exclusivo, para os quais a seção calculou $I(X;Y) = 0$ e $I(X;Y \mid Z) = \ln 2$.
    1. Quais das cadeias de Markov $X \to Z \to Y$, $X \to Y \to Z$ e $Y \to X \to Z$ são válidas? O que a desigualdade de processamento de dados diz, portanto, sobre essa tripla?
    1. Em uma versão de três variáveis da :numref:`fig_mdl-mi-overlap`, a área comum aos três discos seria a *informação de interação* $I(X;Y;Z) = I(X;Y) - I(X;Y \mid Z)$. Prove que $I(X;Y;Z) = H(X) + H(Y) + H(Z) - H(X,Y) - H(X,Z) - H(Y,Z) + H(X,Y,Z)$ e conclua que $I(X;Y;Z)$ é simétrica em seus três argumentos.
    1. Avalie $I(X;Y;Z)$ para a tripla do item (a) e para três cópias $X = Y = Z$ de um único bit justo. O que esses dois valores implicam para um diagrama de três discos de entropias?

   *Adaptado de Thomas M. Cover e Joy A. Thomas, [Elements of Information Theory, 2nd ed.](https://www.wiley.com/en-us/Elements+of+Information+Theory%2C+2nd+Edition-p-9780471241959), Exercício 2.25, e David J. C. MacKay, [Information Theory, Inference, and Learning Algorithms](https://www.inference.org.uk/itprnn/book.pdf), Exercício 8.8.*
   :exlabel:`ex_mdl-mutual-information-synergy-conditioning-can-create`

<!--en:da4042cd-->
1. [code] **Processamento de dados a partir de $f$-divergências.** Para qualquer canal $\kappa$ que mapeie uma entrada em uma saída aleatória, e quaisquer duas distribuições $P$ e $Q$ da entrada, as distribuições de saída satisfazem $D_f(P\kappa\,\|\,Q\kappa)\le D_f(P\,\|\,Q)$ para toda $f$-divergência (:numref:`subsec_mdl-f-div-data-processing`). A divergência KL e $\chi^2(P\|Q)=\sum_x p(x)^2/q(x)-1$ são duas delas.
    1. Seja $X\to Y\to Z$ uma cadeia de Markov. Tome $P=P_{X,Y}$, $Q=P_X\otimes P_Y$ e o canal $\kappa$ que mapeia $(x,y)$ em $(x,z)$ com $z\sim p(z\mid y)$. Mostre que $P\kappa=P_{X,Z}$ e $Q\kappa=P_X\otimes P_Z$, e conclua que $I(X;Z)\le I(X;Y)$.
    1. Qual parte da proposição de processamento de dados da seção esse caminho não entrega?
    1. Para as duas inversões em série, com probabilidades $0.1$ e $0.2$, calcule a divergência KL e a divergência $\chi^2$ de cada tabela conjunta em relação ao produto de suas marginais, antes e depois da segunda inversão.
    1. Mostre que, para uma entrada justa passando pelo canal de inversão com probabilidade $\delta$, $\chi^2(P_{X,Y}\,\|\,P_X\otimes P_Y)=(1-2\delta)^2$, e confira seus números do item (c). Conclua que uma nova inversão com probabilidade $\delta'$ multiplica essa divergência por $(1-2\delta')^2$, aqui por $0.36$. A razão $I(X;Z)/I(X;Y)$ do item (c) segue o mesmo fator?
   :exlabel:`ex_mdl-mutual-information-dpi-from-f-divergence`

<!--en:6c786c14-->
1. **Fano e uma recíproca.** ● A desigualdade de Fano na :eqref:`eq_mdl-fano` limita inferiormente o erro de qualquer estimativa $\hat Y = g(X)$ de um rótulo $Y$ com $k$ valores.
    1. Seja $\hat Y(x) = \arg\max_y p(y \mid x)$ o rótulo mais provável. Mostre que seu erro satisfaz $P_e \leq 1 - e^{-H(Y \mid X)}$. Limite $\max_y p(y \mid x)$ por baixo por $\sum_y p(y \mid x)^2=\mathbb{E}[p(Y\mid X)\mid X=x]$ e, em seguida, aplique a desigualdade de Jensen uma vez a $\mathbb{E}[p(Y\mid X)]=\mathbb{E}\big[e^{\log p(Y\mid X)}\big]$.
    1. Uma observação $X$ carrega $I(X;Y) = 9$ nats sobre um rótulo balanceado $Y$ de $10{,}000$ classes. Use a :eqref:`eq_mdl-fano` e o item (a) para enquadrar o erro do melhor classificador. A desigualdade na :eqref:`eq_mdl-fano` não tem solução em forma fechada para $P_e$, portanto resolva-a numericamente. O que a largura desse intervalo diz sobre prever uma taxa de erro em tarefa final a partir de uma informação mútua?
   :exlabel:`ex_mdl-mutual-information-fano-converse`

<!--en:e39471f2-->
1. **O certificado de perda e Fano.** Um classificador de $k=10$ classes balanceadas tem erro de teste $P_e=0.08$ e perda de teste $L=0.30$ nats.
    1. Quantos nats de $I(X;Y)$ a desigualdade de Fano na :eqref:`eq_mdl-fano` certifica, e quantos o certificado de perda na :eqref:`eq_mdl-info-certificate` certifica?
    1. Para qualquer estimativa $\hat Y=g(X)$ com probabilidade de erro $P_e$, faça o modelo $q(y\mid x)$ atribuir probabilidade $1-P_e$ a $y=g(x)$ e distribuir $P_e$ uniformemente sobre os outros $k-1$ rótulos. Mostre que sua perda de entropia cruzada é $H_b(P_e)+P_e\log(k-1)$ e conclua que a desigualdade de Fano é o certificado de perda desse modelo. Qual dos quatro modelos avaliados na :numref:`subsec_mdl-loss-certificate` corresponde a ele?
    1. O classificador do item (a) reporta uma perda menor que o modelo construído no item (b) a partir de suas decisões. O que suas confianças devem fazer para que isso aconteça? Dê um par $(X,Y)$ com rótulo binário e um modelo com taxa de erro $P_e$ que certifique mais do que a desigualdade de Fano.
   :exlabel:`ex_mdl-mutual-information-certificate-and-fano`

<!--en:814ffd62-->
1. **Canais binários.** ● Trabalhe em nats com a entropia binária $H_b$.
    1. Um *canal Z* transmite um $0$ inalterado e transforma um $1$ em $0$ com probabilidade $\tfrac12$. Calcule $I(X;Y)=H(Y)-H(Y\mid X)$ como função de $a=P(X=1)$ e mostre que ela é máxima em $a=\tfrac25$, ponto em que vale $\ln\tfrac54$ nats. Por que a melhor entrada envia o símbolo não confiável menos da metade das vezes, e por que não nunca?
    1. Uma característica assume os valores $\pm 1$ e passa por dropout com taxa $\alpha$, que a substitui por $0$ com probabilidade $\alpha$ e a reescalona caso contrário. Mostre que esse *canal binário de apagamento* tem capacidade $(1 - \alpha)\ln2$ nats.
    1. Encontre a probabilidade de inversão $\delta$ para a qual o canal binário simétrico tem a mesma capacidade que o dropout com $\alpha = 0.5$. Por que um bit invertido custa mais capacidade do que um bit apagado?
   :exlabel:`ex_mdl-information-theory-binary-channels`

<!--en:2eb79670-->
1. **O canal gaussiano.** Seja $Y=X+N$ com ruído $N\sim\mathcal N(0,\sigma_N^2)$ independente de $X$, e suponha que a entrada obedeça à restrição de potência $\mathbb{E}[X^2]\le P$.
    1. Mostre que $I(X;Y)=h(Y)-h(N)$ para qualquer entrada com densidade.
    1. Entre as densidades com variância $s^2$, a gaussiana tem a maior entropia diferencial, $\tfrac12\log(2\pi e s^2)$. Use isso para mostrar que $h(Y)\le\tfrac12\log\big(2\pi e(P+\sigma_N^2)\big)$ e conclua que a capacidade é $C=\tfrac12\log(1+P/\sigma_N^2)$, atingida por uma entrada gaussiana.
    1. Avalie $C$ nas razões sinal-ruído $P/\sigma_N^2=1,10,100$, em nats e em bits. Mostre que, sob alta razão sinal-ruído, cada duplicação de $P$ acrescenta cerca de $\tfrac12\ln2$ nats, meio bit.
    1. Um modelo de difusão substitui uma coordenada $X$ dos dados, escalonada de modo que $\mathbb{E}[X^2]=1$, por $\sqrt{a}\,X+\sqrt{1-a}\,\epsilon$ com $0<a<1$ e $\epsilon\sim\mathcal N(0,1)$ independente. Mostre que a coordenada ruidosa carrega no máximo $\tfrac12\log\frac{1}{1-a}$ nats sobre $X$, qualquer que seja a distribuição de $X$, e avalie o limite em $a=0.5$ e $a=0.01$. Para quais dados ele é atingido?
   :exlabel:`ex_mdl-mutual-information-gaussian-channel`

<!--en:5157012c-->
1. **O limite de taxa de um autoencoder variacional.** Seja $X\sim\mathcal N(0,1)$, seja o codificador $Z=X+\sigma\epsilon$ como na :numref:`subsec_mdl-gaussian-bottleneck`, de modo que $p(z\mid x)=\mathcal N(z;x,\sigma^2)$, e seja a priori $r=\mathcal N(0,1)$. Use $D_{\textrm{KL}}\big(\mathcal N(\mu,s^2)\,\|\,\mathcal N(0,1)\big)=\tfrac12(\mu^2+s^2-1-\log s^2)$.
    1. Calcule os três termos da :eqref:`eq_mdl-vib-rate-bound` e verifique a identidade. Em quantos nats a penalidade KL superestima a taxa em $\sigma=1$?
    1. Reescalone o código para $Z'=Z/\sqrt{1+\sigma^2}$. Mostre que $I(X;Z')=I(X;Z)$ e que o limite agora é uma igualdade.
    1. A taxa não depende das unidades do código, mas o limite depende. Qual priori $r$ torna o limite uma igualdade para um dado codificador? O que minimizar a penalidade KL faz, portanto, ao código, além de reduzir sua taxa?
   :exlabel:`ex_mdl-mutual-information-vae-rate`

<!--en:d2e9212f-->
[Discussões](https://d2l.discourse.group/t/36836)

<!--en:95fa049a-->
Informação Mútua e o Gargalo de Informação<br>**dependência · PMI · processamento de dados · desigualdade de Fano · capacidade de canal · taxa–distorção · IB**

<!--en:7beee3f5-->
::: {.slide title="Por Que a Correlação Perde Dependências Não Lineares"}

<!--en:acee9d16-->
[Motivação: Correlação Zero, Alta Informação]{.kicker}

<!--en:c2c68ba5-->
A correlação linear $\rho(X, Y) = \frac{\textrm{Cov}(X, Y)}{\sigma_X \sigma_Y}$ detecta apenas relações retilíneas. Considere $X \sim \mathcal{N}(0, 1)$ e a parábola ruidosa $Y = X^2 + 0.3\epsilon$ com $\epsilon \sim \mathcal{N}(0, 1)$:

<!--en:473fc21f-->
- Como $X^3$ é simétrica em torno de zero, $\textrm{Cov}(X, Y) = \mathbb{E}[X^3] = 0$ $\implies$ $\rho(X, Y) = 0$; contudo, conhecer $X$ restringe $Y$ a um desvio padrão de $0.3$ e compartilha **$1.14\text{ nats}$**, mais do que a gaussiana bivariada em $\rho = 0.9$ ($0.83\text{ nats}$).

<!--en:d33e01db-->
::: {.slide title="Entropia Conjunta e Condicional no Bit Invertido"}

<!--en:7b67a4e4-->
[Exemplo Recorrente: Canal Binário Simétrico]{.kicker}

<!--en:cd2d76cd-->
Seja $X \in \{0, 1\}$ um bit justo ($H(X) = \ln 2 \approx 0.693\text{ nats}$) invertido com probabilidade $\delta = 0.1$ para produzir $Y$:

<!--en:502e9476-->
- **Entropia condicional e conjunta:** cada linha tem $H(Y \mid X = x) = H_b(0.1) = 0.325\text{ nats}$, logo $H(X, Y) = 0.693 + 0.325 = 1.018\text{ nats}$ e $I(X; Y) = 0.693 - 0.325 = 0.368\text{ nats}$.

<!--en:acb783c7-->
::: {.slide title="Informação Mútua: Divergência KL em Relação à Independência"}

<!--en:55623f5d-->
[Definição Central]{.kicker}

<!--en:3c47a1ee-->
Se $X$ e $Y$ fossem independentes, sua distribuição conjunta seria o produto de suas marginais $P_X \otimes P_Y$. A **informação mútua** é a divergência KL da distribuição conjunta verdadeira para o produto independente:

<!--en:0275e927-->
- **Cálculo no bit invertido ($\delta = 0.1$):** o produto independente coloca $0.25$ em cada célula, logo $p_{X,Y}/(p_X p_Y)$ vale $0.45/0.25 = 1.8$ na diagonal concordante (peso $0.9$) e $0.05/0.25 = 0.2$ fora da diagonal (peso $0.1$):
  $$I(X; Y) = 0.9\ln 1.8 + 0.1\ln 0.2 = 0.529 - 0.161 = 0.368\text{ nats} \approx 0.531\text{ bits}$$

<!--en:c24932c4-->
- **Visão condicional via KL (linha a linha):** como $\frac{p_{X,Y}(x, y)}{p_X(x)p_Y(y)} = \frac{p(y \mid x)}{p_Y(y)}$, $I(X; Y) = \mathbb{E}_{x \sim P_X}\big[D_{\textrm{KL}}(p(y \mid x) \,\|\, p_Y(y))\big]$ mede quão longe observar $x$ desloca $Y$ de sua distribuição marginal a priori $p_Y$.

<!--en:1af8dd7c-->
::: {.slide title="Simetria, Não Negatividade e Interseção de Entropias"}

<!--en:f311954a-->
[Identidades Fundamentais]{.kicker}

<!--en:874ca09c-->
Como a informação mútua conecta-se às entropias individuais, conjunta e condicionais?

<!--en:8b315f4f-->
- **Não negatividade e independência:** pela desigualdade de Gibbs, $I(X; Y) = I(Y; X) \ge 0$, e $I(X; Y) = 0 \iff P_{X,Y} = P_X \otimes P_Y$ ($X$ e $Y$ são independentes).

<!--en:4e8dc7c7-->
- **Três decomposições equivalentes via entropia:** expandir $\log\frac{p(x,y)}{p(x)p(y)}$ produz:
  $$I(X; Y) = H(X) + H(Y) - H(X, Y)$$
  $$I(X; Y) = H(X) - H(X \mid Y) = H(Y) - H(Y \mid X)$$

<!--en:78aafe80-->
- **Redução de incerteza:** no bit invertido, observar $X$ reduz a incerteza de $Y$ em $0.693 - 0.325 = 0.368\text{ nats}$.

<!--en:d7544852-->
::: {.slide title="Verificando a Informação Mútua Discreta em Código"}

<!--en:da8d42f3-->
[Forma KL vs. Redução de Entropia]{.kicker}

<!--en:e344bb1e-->
Avaliar tanto a fórmula da divergência KL quanto a redução de entropia condicional $H(Y) - H(Y \mid X)$ na tabela $2 \times 2$ do bit invertido confirma $I(X; Y) = 0.3681\text{ nats}$ ($0.531\text{ bits}$):

<!--en:25395426-->
::: {.slide title="Verificando a Informação Mútua Discreta em Código (cont.)"}

<!--en:da8d42f3-2-->
[Forma KL vs. Redução de Entropia]{.kicker}

<!--en:6c5248e1-->
Com a tabela conjunta e as duas funções auxiliares prontas, as marginais fornecem $H(Y \mid X)$, e os dois caminhos para $I(X; Y)$ coincidem:

<!--en:29ba9d06-->
::: {.slide title="Informação Mútua de um Par Gaussiano Bivariado"}

<!--en:4b8bedf4-->
[Forma Fechada Exata no Espaço Contínuo]{.kicker}

<!--en:689b667d-->
Para um par gaussiano bivariado $(X, Y)$ com correlação $\rho \in (-1, 1)$, condicionar em $X$ reduz a variância de $Y$ de $\sigma_Y^2$ para $\sigma_Y^2(1 - \rho^2)$:

<!--en:57ef379b-->
- **Lei da variância não explicada:** depende exclusivamente de $1 - \rho^2$ ($0$ nats em $\rho = 0$, $0.830$ nats em $\rho = 0.9$, $1.959$ nats em $\rho = 0.99$ e $\infty$ quando $\rho \to \pm 1$).

<!--en:198eacca-->
::: {.slide title="Informação Mútua Pontual e Colocações"}

<!--en:bbafe2a7-->
[Atração Local vs. Repulsão]{.kicker}

<!--en:1a59ea52-->
Enquanto $I(X; Y)$ calcula a média sobre todos os pares de resultados, a razão logarítmica para um único par $(x, y)$ é a **informação mútua pontual**:

<!--en:3affe2db-->
- Dividir pelas frequências marginais $p_X(x)p_Y(y)$ separa colocações genuínas de palavras (*new york*, *machine learning*) de palavras que coocorrem apenas por serem ambas frequentes (*the day*):

<!--en:7d465a73-->
::: {.slide title="Avaliando a MI Não Linear na Parábola Ruidosa"}

<!--en:f19f3738-->
[Quadratura 1D vs. Limite Superior Gaussiano]{.kicker}

<!--en:f5909264-->
Para $X \sim \mathcal{N}(0, 1)$ e $Y = X^2 + 0.3\epsilon$ ($\rho = 0$), condicionar em $X = x$ deixa apenas o ruído gaussiano aditivo $0.3\epsilon$, logo $h(Y \mid X) = \tfrac12\ln(2\pi e \cdot 0.09) = 0.215\text{ nats}$, enquanto a quadratura numérica 1D de $p_Y(y)$ fornece $h(Y) = 1.356\text{ nats}$ e $I(X; Y) = 1.141\text{ nats}$:

<!--en:dd051826-->
::: {.slide title="Invariância por Reparametrização sob Bijeções"}

<!--en:d70da6fe-->
[Independência de Coordenadas]{.kicker}

<!--en:c80c449c-->
Ao contrário da entropia diferencial $h(X)$ (que se desloca com as unidades) ou da correlação linear $\rho(X, Y)$ (que muda sob deformações não lineares), a informação mútua é invariante sob qualquer transformação invertível das variáveis:

<!--en:f3dc5902-->
- **Por que os jacobianos se cancelam:** para bijeções suaves $\tilde{x} = \phi(x)$ e $\tilde{y} = \psi(y)$, a densidade conjunta transforma-se como $p_{\tilde{X},\tilde{Y}}(\tilde{x}, \tilde{y}) = p_{X,Y}(x, y)|\det D\phi(x)|^{-1}|\det D\psi(y)|^{-1}$, e o produto das marginais $p_{\tilde{X}}(\tilde{x})p_{\tilde{Y}}(\tilde{y})$ adquire exatamente os mesmos dois fatores jacobianos, que se cancelam na razão $\frac{p_{\tilde{X},\tilde{Y}}}{p_{\tilde{X}}p_{\tilde{Y}}}$.

<!--en:94cb1038-->
- **Demonstração concreta no par gaussiano com $\rho = 0.9$:** aplicar a bijeção cúbica $X \mapsto X^3$ mantém $I(X^3; Y) = I(X; Y) = 0.830\text{ nats}$ completamente inalterada, enquanto a correlação linear cai de $\rho = 0.900$ para $\frac{\mathbb{E}[X^3 Y]}{\sqrt{\textrm{Var}(X^3)\textrm{Var}(Y)}} = \frac{3\rho}{\sqrt{15}} = 0.697$.

<!--en:8b20a5b6-->
::: {.slide title="Informação Mútua Condicional e a Regra da Cadeia"}

<!--en:000b53ac-->
[Decomposições com Três Variáveis]{.kicker}

<!--en:606a4192-->
Quanta informação $X$ e $Y$ compartilham uma vez observada uma terceira variável $Z$?

<!--en:a9802757-->
- **Informação mútua condicional:**
  $$I(X; Y \mid Z) = H(X \mid Z) - H(X \mid Y, Z) \ge 0$$
  que é igual a $\mathbb{E}_z[D_{\textrm{KL}}(P_{X,Y\mid z} \| P_{X\mid z}\otimes P_{Y\mid z})]$ e anula-se se e somente se $X \perp Y \mid Z$.

<!--en:59e2e25b-->
- **Regra da cadeia para a informação mútua:**
  $$I(X; Y, Z) = I(X; Z) + I(X; Y \mid Z) = I(X; Y) + I(X; Z \mid Y)$$

<!--en:9400d48e-->
- **Duas inversões em série ($\delta_1 = 0.1, \delta_2 = 0.2 \implies \delta = 0.26$):** $I(X; Y, Z) = 0.368 = 0.120 + 0.248\text{ nats}$.

<!--en:8f4cb2a6-->
::: {.slide title="A Desigualdade de Processamento de Dados (DPI)"}

<!--en:16ea4e4a-->
[Processamento Sequencial Não Cria Informação]{.kicker}

<!--en:c11f3f68-->
Três variáveis formam uma **cadeia de Markov** $X \to Y \to Z$ se $Z$ depende de $(X, Y)$ unicamente por meio de $Y$ ($p(z \mid x, y) = p(z \mid y)$, ou equivalentemente $I(X; Z \mid Y) = 0$).

<!--en:82a7d2dc-->
**Teorema (desigualdade de processamento de dados):** se $X \to Y \to Z$ é uma cadeia de Markov, então
$$I(X; Z) \le I(X; Y)$$
com igualdade se e somente se $I(X; Y \mid Z) = 0$ (isto é, $X \to Z \to Y$ também é uma cadeia de Markov).

<!--en:d7df146b-->
- **Demonstração em duas linhas pela regra da cadeia:** expanda $I(X; Y, Z)$ em ambas as ordens:
  $$\begin{aligned} I(X; Z) + I(X; Y \mid Z) &= I(X; Y, Z) = I(X; Y) + \underbrace{I(X; Z \mid Y)}_{= 0 \text{ (Markov)}} \\ \implies I(X; Z) &= I(X; Y) - \underbrace{I(X; Y \mid Z)}_{\ge 0} \le I(X; Y) \quad \blacksquare \end{aligned}$$

<!--en:53c747b4-->
- **Estatísticas suficientes:** a igualdade $I(X; T(Y)) = I(X; Y)$ vale se e somente se $T(Y)$ retiver tudo o que $Y$ revela sobre $X$ ($p(x \mid y) = p(x \mid T(y))$, p. ex., a contagem total de caras para o viés de uma moeda).

<!--en:1c9ffe2f-->
::: {.slide title="Condicionar Não É Processar: A Sinergia do XOR"}

<!--en:af0f3f9e-->
[Quando o Condicionamento Aumenta a MI]{.kicker}

<!--en:8905644d-->
A desigualdade $I(X; Y \mid Z) \le I(X; Y)$ vale dentro de uma cadeia de Markov $X \to Y \to Z$, mas *não* em geral. Se $X, Y$ forem bits justos independentes e $Z = X \oplus Y$, observar $Z$ faz sua informação compartilhada saltar de $0$ para $\ln 2 = 0.693\text{ nats}$:

<!--en:fefa4e5b-->
::: {.slide title="Camadas de Redes Profundas: Informação Utilizável"}

<!--en:478ba0ba-->
[Interpretando a DPI no Aprendizado Profundo]{.kicker}

<!--en:cc3a9c8e-->
Ao longo de uma rede feed-forward $Y \to X \to Z_1 \to Z_2 \to \cdots$, a desigualdade de processamento de dados garante:

<!--en:7c81ec36-->
- **Por que a profundidade ajuda:** camadas ocultas não podem criar nova informação de Shannon, mas desemaranham variedades concêntricas (por exemplo, $Z_1 = \|X\|_2^2 \in \{1, 4\}$) para que uma leitura linear restrita $\mathcal{V}$ consiga extrair todos os $\ln 2$ nats (**informação utilizável**).

<!--en:40185af0-->
::: {.slide title="Desigualdade de Fano: A Previsão Exige Informação"}

<!--en:bdb5f4d8-->
[Limitando Inferiormente o Erro de Classificação]{.kicker}

<!--en:a3abf1c7-->
Quanta informação mútua $I(X; Y)$ uma entrada $X$ precisa carregar sobre um rótulo $Y$ de $k$ classes para que *qualquer* classificador $\hat{Y} = g(X) \in \{1, \ldots, k\}$ alcance probabilidade de erro $P_e = \Pr(\hat{Y} \neq Y)$?

<!--en:d5cf21ad-->
**Teorema (desigualdade de Fano):** para qualquer alvo $Y$ de $k$ classes e qualquer estimador $\hat{Y} = g(X) \in \{1, \ldots, k\}$ com taxa de erro $P_e = \Pr(\hat{Y} \neq Y)$,
$$H_b(P_e) + P_e \log(k - 1) \ge H(Y \mid X) = H(Y) - I(X; Y)$$

<!--en:f6fe6a32-->
- **Intuição de codificação (reparando $\hat{Y}$):** para reconstruir $Y$ a partir de $\hat{Y}$, enviamos $H_b(P_e)$ nats informando se $\hat{Y}$ errou, mais no máximo $\log(k-1)$ nats indicando qual das outras $k-1$ classes ocorreu sempre que houve erro (probabilidade $P_e$).

<!--en:8942ac01-->
::: {.slide title="Demonstração em Três Passos da Desigualdade de Fano"}

<!--en:b5050e3a-->
[Indicador de Erro e Regra da Cadeia]{.kicker}

<!--en:a5cd4e08-->
Seja $W = \mathbf{1}\{\hat{Y} \neq Y\} \in \{0, 1\}$ o indicador binário de erro ($P(W = 1) = P_e$). Expanda a entropia condicional $H(W, Y \mid \hat{Y})$ em duas ordens:

<!--en:72f63103-->
- **Passo 1 ($W$ é uma função determinística de $Y$ e $\hat{Y}$):**
  $$H(W, Y \mid \hat{Y}) = H(Y \mid \hat{Y}) + \underbrace{H(W \mid Y, \hat{Y})}_{= 0} = H(Y \mid \hat{Y})$$

<!--en:f3a8d82e-->
- **Passo 2 (expandir com $W$ primeiro e limitar ambos os termos):**
  $$H(W, Y \mid \hat{Y}) = \underbrace{H(W \mid \hat{Y})}_{\le H(W) = H_b(P_e)} + \underbrace{H(Y \mid W, \hat{Y})}_{= (1-P_e)\cdot 0 + P_e H(Y \mid W=1, \hat{Y}) \le P_e \log(k-1)}$$

<!--en:1d01ebcc-->
- **Passo 3 (aplicar processamento de dados a $Y \to X \to \hat{Y}$):** como $I(Y; \hat{Y}) \le I(Y; X)$, temos $H(Y \mid X) \le H(Y \mid \hat{Y}) \le H_b(P_e) + P_e \log(k - 1)$. $\blacksquare$

<!--en:1adb090d-->
::: {.slide title="O Certificado da Perda de Teste: I(X; Y) ≥ H(Y) − L"}

<!--en:8ea1d6d6-->
[Certificado Variacional de Barber–Agakov]{.kicker}

<!--en:9a1ac2c9-->
Enquanto a desigualdade de Fano usa a taxa de erro discreta $P_e$, qualquer preditor probabilístico $q(y \mid x)$ com perda de entropia cruzada retida $L = \mathbb{E}_{(x,y) \sim P_{X,Y}}[-\log q(y \mid x)]$ certifica diretamente um limite inferior sobre $I(X; Y)$:

<!--en:2e08dc2e-->
::: {.slide title="As Duas Curvas de Shannon: Capacidade e Taxa–Distorção"}

<!--en:ca5d986f-->
[Extremizando a Informação Mútua]{.kicker}

<!--en:3200c44b-->
Os dois limites operacionais fundamentais de Shannon para comunicação e compressão com perdas são problemas duais de extremo sobre a informação mútua:

<!--en:dbde9b07-->
- **Capacidade de canal (esquerda):** fixe o canal ruidoso $p(y \mid x)$ e *maximize* sobre a distribuição de entrada do transmissor: $C = \max_{p(x)} I(X; Y)$.

<!--en:6371804c-->
- **Taxa–distorção (direita):** fixe a fonte $p(x)$ e *minimize* sobre o codificador com perdas $p(\hat{x} \mid x)$ sujeito ao orçamento de distorção $D$: $R(D) = \inf_{p(\hat{x} \mid x): \mathbb{E}[d(X, \hat{X})] \le D} I(X; \hat{X})$.

<!--en:59c37705-->
::: {.slide title="Capacidade do Canal Binário Simétrico"}

<!--en:bdc88c69-->
[Maximizando Sobre Distribuições de Entrada]{.kicker}

<!--en:4417ed13-->
Para um canal binário simétrico que inverte cada bit transmitido independentemente com probabilidade $\delta \in [0, 1]$, cada linha de $p(y \mid x)$ tem entropia $H_b(\delta)$, logo $I(X; Y) = H(Y) - H_b(\delta)$ é maximizada quando $Y$ (e, portanto, $X$) é uniforme ($\tfrac12, \tfrac12$):

<!--en:3e0b5023-->
::: {.slide title="Taxa–Distorção Gaussiana: 1 Bit Reduz o Erro RMS pela Metade"}

<!--en:ff022d96-->
[Minimizando Sobre Codificadores com Perdas]{.kicker}

<!--en:8a735c16-->
Para uma fonte gaussiana $X \sim \mathcal{N}(0, \sigma_X^2)$ sob distorção de erro quadrático $\mathbb{E}[(X - \hat{X})^2] \le D < \sigma_X^2$, a função taxa–distorção é:

<!--en:a6b4c083-->
- **Demonstração do limite inferior:**
  $$\begin{aligned} I(X; \hat{X}) &= h(X) - h(X - \hat{X} \mid \hat{X}) \ge h(X) - h(X - \hat{X}) \\ &\ge \tfrac12\log(2\pi e\sigma_X^2) - \tfrac12\log(2\pi e D) = \tfrac12\log(\sigma_X^2/D). \end{aligned}$$

<!--en:dacee9a1-->
- **Atingindo o limite via canal gaussiano aditivo:** codifique $Z = X + \sigma\epsilon$ e reconstrua a média a posteriori $\hat{X} = \mathbb{E}[X \mid Z] = \frac{\sigma_X^2}{\sigma_X^2 + \sigma^2}Z$:

<!--en:25032209-->
::: {.slide title="O Gargalo de Informação como Taxa–Distorção"}

<!--en:7785b855-->
[Aprendizado de Representações Relevantes para a Tarefa]{.kicker}

<!--en:775cbdfe-->
Ao longo de $Y \to X \to Z$, o **gargalo de informação** (Tishby et al., 1999) equilibra a taxa de compressão contra a informação preservada sobre o rótulo:

<!--en:fe9e26ce-->
- **Identidade de taxa–distorção:** $I(Y; Z) = I(X; Y) - \mathbb{E}[D_{\textrm{KL}}(p(y \mid x) \| p(y \mid z))]$, e o codificador sempre colapsa ($I(X; Z) = 0$) sempre que $\beta \le 1$.

<!--en:18d47a00-->
::: {.slide title="Solução em Forma Fechada do Gargalo Gaussiano"}

<!--en:f3999d7e-->
[Fronteira Côncava e Transição de Fase]{.kicker}

<!--en:58bd9e8f-->
Para o par gaussiano bivariado $(X, Y)$ com correlação $\rho = 0.9$ ($I(X; Y) = 0.830\text{ nats}$) e codificador aditivo $Z = X + \sigma\epsilon$, escrever a taxa $u = I(X; Z) = \tfrac12\log(1 + \sigma^{-2})$ fornece a fronteira ótima exata:

<!--en:d5cf71e6-->
- **Curva côncava no plano de informação:**
  $$I(Y; Z) = -\frac{1}{2}\log\Big(1 - \rho^2\big(1 - e^{-2u}\big)\Big)$$

<!--en:eaafdacf-->
- **Transição de fase em $\beta_c = 1/\rho^2$:** a fronteira parte de $(0, 0)$ com inclinação $\frac{dI(Y;Z)}{du}\big|_{u=0} = \rho^2 = 0.81$. Para todo $\beta \le 1/\rho^2 \approx 1.235$, o codificador ótimo **colapsa** ($u^* = 0$).

<!--en:da41a32d-->
- **Ponto de operação para $\beta > 1/\rho^2$:**
  $$u^* = \frac{1}{2}\log\frac{\rho^2(\beta - 1)}{1 - \rho^2}$$

<!--en:a5abeba0-->
::: {.slide title="Verificando a Transição de Fase do Gargalo e o VIB"}

<!--en:bb361bb0-->
[Busca em Grade e Autoencoders Variacionais]{.kicker}

<!--en:3a09721b-->
A busca em grade sobre $4{,}001$ escalas de ruído $\sigma$ confirma o colapso em $\beta = 1.20$ e a ativação em $\beta = 1.25$:

<!--en:a03ce4b3-->
- **Gargalo de informação variacional (VIB) e VAEs:** quando $p(z)$ é desconhecida, substituí-la por uma priori $r(z) = \mathcal{N}(0, I)$ limita superiormente a taxa via $\mathbb{E}_x[D_{\textrm{KL}}(p(z \mid x) \| r(z))] = I(X; Z) + D_{\textrm{KL}}(p(z) \| r(z)) \ge I(X; Z)$ — exatamente o regularizador KL de um autoencoder variacional.

<!--en:ec8af6e0-->
::: {.slide title="Teste de Conceitos: Canais em Cascata, Capacidade e IB"}

<!--en:929b7671-->
[Teste de Conceitos]{.kicker}

<!--en:e140a4fa-->
Resolva estes três problemas:

<!--en:90ca82e6-->
1. **Duas linhas ruidosas em série:** um bit justo $X$ passa por um canal de inversão com $\delta_1 = 0.1$ para produzir $Y$, e $Y$ passa por um canal de inversão independente com $\delta_2 = 0.2$ para produzir $Z$. Quais são os valores de $I(X; Y)$, $I(X; Z)$, $I(X; Z \mid Y)$ e $I(X; Y \mid Z)$?

<!--en:10a664c4-->
2. **Capacidade do canal binário simétrico:** por que um BSC com probabilidade de inversão $\delta = 1.0$ tem a mesma capacidade ($\ln 2\text{ nats}$) que um canal sem ruído ($\delta = 0$), enquanto $\delta = 0.5$ tem capacidade $0$?

<!--en:82db2a1b-->
3. **Ponto de operação do gargalo gaussiano:** para o par gaussiano em $\rho = 0.9$ ($\rho^2 = 0.81$), calcule a taxa ótima $u^* = I(X; Z)^*$ e a informação preservada sobre o rótulo $I(Y; Z)^*$ para o multiplicador de contrapartida $\beta = 2$.

<!--en:29b5f4fc-->
::: {.slide title="Teste de Conceitos: Canais em Cascata, Capacidade e IB (cont.)"}

<!--en:929b7671-2-->
[Teste de Conceitos]{.kicker}

<!--en:557b98b6-->
**Respostas:**

<!--en:61ccedf4-->
1. **Inversões em cascata:** $I(X; Y) = \ln 2 - H_b(0.1) = 0.368\text{ nats}$. A probabilidade composta de inversão é $0.1(0.8) + 0.9(0.2) = 0.26$, logo $I(X; Z) = \ln 2 - H_b(0.26) = 0.120\text{ nats}$. Pela cadeia de Markov $X \to Y \to Z$, $I(X; Z \mid Y) = 0$, e a regra da cadeia fornece $I(X; Y \mid Z) = 0.368 - 0.120 = 0.248\text{ nats}$.

<!--en:1c996b23-->
2. **Capacidade do BSC:** $C(\delta) = \ln 2 - H_b(\delta)$. Em $\delta = 1$, cada bit é invertido deterministicamente ($H_b(1) = 0$) e o receptor simplesmente o desinverte; em $\delta = 0.5$, a saída é uma moeda justa independente da entrada ($H_b(0.5) = \ln 2 \implies C = 0$).

<!--en:7fa4c5a5-->
3. **IB gaussiano em $\beta = 2$:** como $\beta = 2 > 1/0.81 = 1.235$, $u^* = \tfrac12\ln\frac{0.81(1)}{0.19} = 0.725\text{ nats}$, e $I(Y; Z)^* = \tfrac12\ln\frac{1}{2(0.19)} = 0.484\text{ nats}$.

<!--en:58236a55-->
::: {.slide title="Resumo: Informação Mútua e Gargalos"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:aa4f0aae-->
| Conceito / teorema | Fórmula matemática | Invariância / limite principal | Papel no aprendizado profundo |

<!--en:ee62a718-->
| **Informação mútua** | $I(X; Y) = D_{\textrm{KL}}(P_{X,Y} \| P_X \otimes P_Y)$ | $I(\phi(X); \psi(Y)) = I(X; Y)$ para bijeções | Mede dependência não linear arbitrária em nats |

<!--en:b2b0f861-->
| **MI gaussiana** | $I(X; Y) = -\tfrac12\log(1 - \rho^2)$ | Depende apenas da variância não explicada $1-\rho^2$ | Referência exata; diverge quando $\rho \to \pm 1$ ($Y = X$) |

<!--en:a02b1212-->
| **MI pontual (PMI)** | $\textrm{pmi}(x, y) = \log\frac{p(x,y)}{p(x)p(y)}$ | $\mathbb{E}_{P_{X,Y}}[\textrm{pmi}] = I(X; Y)$; $\mathbb{E}_{P_X\otimes P_Y}[e^{\textrm{pmi}}] = 1$ | Ranqueamento de colocações em PLN; crítico ótimo em Word2Vec e InfoNCE |

<!--en:ee010d62-->
| **Processamento de dados (DPI)** | $X \to Y \to Z \implies I(X; Z) \le I(X; Y)$ | A folga é $I(X; Y \mid Z) \ge 0$ (0 sse estatística suficiente) | Camadas não criam informação do rótulo; tornam-na linearmente legível |

<!--en:25ba3240-->
| **Fano e certificado de perda** | $H_b(P_e) + P_e\log(k-1) \ge H(Y \mid X)$; $I \ge H(Y) - L$ | Vale para qualquer classificador $\hat{Y} = g(X)$ ou modelo $q(y \mid x)$ | Certifica informação mínima da entrada via acurácia ou NLL de teste |

<!--en:b457bcb6-->
| **Capacidade e taxa–distorção** | $C = \max_{p(x)} I(X; Y)$; $R(D) = \min_{\mathbb{E}d \le D} I(X; \hat{X})$ | BSC: $\ln 2 - H_b(\delta)$; RD gaussiana: $\tfrac12\log(\sigma_X^2/D)$ | Limites fundamentais de canais ruidosos e autoencoders com perdas |

<!--en:d145d996-->
| **Gargalo de informação** | $\min_{p(z\mid x)} I(X; Z) - \beta I(Y; Z)$ | Colapso gaussiano para $\beta \le 1/\rho^2$; taxa VIB $\le \mathbb{E}[D_{\textrm{KL}}(p \| r)]$ | Compressão específica à tarefa; explica o regularizador KL do VAE |
