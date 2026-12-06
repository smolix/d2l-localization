<!--en:8bc79012-->
# A Família Exponencial

<!--en:2b826c43-->
A regressão linear, a regressão logística e a regressão softmax minimizam cada uma uma função de perda diferente. Ainda assim, quando diferenciamos essas perdas em relação aos pesos do modelo, todas as três conduzem exatamente à mesma regra de treinamento: a entrada multiplicada pela diferença entre a previsão e a observação. Quando três deduções aparentemente independentes convergem para uma única fórmula, quase sempre há uma única estrutura por baixo. O catálogo da :numref:`sec_mdl-distributions`, no qual a média e a variância de cada distribuição pareciam exigir seu próprio truque algébrico engenhoso, aponta para a mesma suspeita.

<!--en:87ff74cf-->
Considere a moeda que percorre todo este capítulo, que deu cara 9 vezes em 13 lançamentos. A estimativa natural de seu viés é $9/13\approx0.69$. Se ajustarmos um modelo de regressão logística contendo apenas um termo de viés a esses mesmos 13 lançamentos, ele chega a $9/13$ por um caminho indireto: sua camada final calcula a log-chance $\log(9/4)\approx0.81$, e uma sigmoide mapeia esse número de volta para $9/13$. Por que fazer esse desvio pela log-chance em vez de trabalhar diretamente com a probabilidade?

<!--en:eabb1d2a-->
Uma única ideia explica ambos os enigmas. Quase toda distribuição de nosso catálogo pode ser escrita em uma única forma canônica, na qual os parâmetros comparecem apenas na exponencial de uma combinação linear de poucas estatísticas dos dados. Distribuições com essa estrutura formam a *família exponencial* e, para uma moeda, o parâmetro presente no expoente é precisamente a log-chance. De modo notável, quatro propriedades centrais decorrem unicamente dessa forma: a média e a variância são simplesmente as duas primeiras derivadas de uma mesma função; a máxima verossimilhança torna-se um problema de otimização convexa cujo gradiente é sempre previsão menos observação; o softmax emerge automaticamente quando modelamos rótulos de classe; e uma distribuição a priori da mesma forma é atualizada simplesmente somando contagens.

<!--en:07fb0f7f-->
Para o aprendizado profundo, a segunda propriedade é o resultado central, e a primeira é o que a demonstra (:numref:`subsec_mdl-moment-matching` e :numref:`subsec_mdl-glm`). Juntas, elas nos dizem qual função de perda associar a um novo tipo de rótulo, como uma contagem, e quando um ajuste de máxima verossimilhança não admite solução finita alguma, como ocorre quando uma moeda dá cara em todos os lançamentos. Duas partes desta seção podem ser puladas em uma primeira leitura: a dedução por entropia máxima (:numref:`subsec_mdl-max-entropy-derivation`), que explica de onde vem a forma exponencial, e as deduções alternativas do softmax a partir de escolhas ruidosas e da física estatística.

<!--en:c1b046d8-->
## Uma Única Forma para Muitas Distribuições

<!--en:2db131ca-->
Comecemos pela distribuição mais simples de nosso catálogo, um único lançamento de moeda, e reescrevamo-la até que a log-chance apareça naturalmente. Esse pequeno passo algébrico mostrará qual deve ser a forma geral.

<!--en:3b52c6d0-->
### A Distribuição de Bernoulli na Forma Exponencial

<!--en:b576acb9-->
Uma moeda com viés $p$ dá cara ($x=1$) com probabilidade $p$ e coroa ($x=0$) com probabilidade $1-p$. Na seção anterior escrevemos ambos os casos em uma só expressão, $p^x(1-p)^{1-x}$. Para ver como o resultado $x$ e o parâmetro $p$ interagem, tome o logaritmo e agrupe os termos que contêm $x$:

<!--en:b91082d3-->
Repare quão nitidamente os dois papéis se separam: o resultado entra apenas por meio de $x$ multiplicado pela log-chance $\log\frac{p}{1-p}$, enquanto o segundo termo depende somente de $p$. Demos um nome à log-chance, $\eta=\log\frac{p}{1-p}$, e reescrevamos o segundo termo em função de $\eta$. Explicitar $p$ fornece $p=e^\eta/(1+e^\eta)$, logo $1-p=1/(1+e^\eta)$ e $\log(1-p)=-\log(1+e^\eta)$. Exponenciar ambos os lados resulta em

<!--en:1ef41930-->
A probabilidade da moeda é agora a exponencial de uma função linear de $x$, menos um termo que não depende em nada de $x$. Esse segundo termo é simplesmente o normalizador: os dois pesos não normalizados valem $e^{0}=1$ e $e^\eta$, e somam $1+e^\eta$.

<!--en:f9561e8e-->
Três ingredientes dessa expressão reaparecerão ao longo de toda a seção. A *estatística* $T(x)=x$ é a parte relevante do resultado. O *parâmetro natural* $\eta$ a multiplica; para a distribuição de Bernoulli, trata-se da log-chance, também chamada de *logit*. Por fim, a *função log-partição* $A(\eta)=\log(1+e^\eta)$ é o logaritmo do normalizador, uma função que você talvez reconheça como a *softplus*. Lendo nossa substituição anterior no sentido inverso,

<!--en:0cc4b161-->
A sigmoide da regressão logística nada mais é, portanto, do que o mapeamento que leva o parâmetro natural da moeda de volta à sua média. Ninguém precisou inventá-la.

<!--en:4e89b38b-->
Em nosso exemplo recorrente da moeda, o viés empírico $9/13$ corresponde ao parâmetro natural

<!--en:42a0731c-->
e a sigmoide o devolve diretamente: $\operatorname{sigmoid}(\log\frac94)=\frac{9/4}{1+9/4}=\frac{9}{13}$. Em breve veremos por que $\hat\eta$ é o valor de máxima verossimilhança da log-chance e o que a curvatura da perda em torno de $\hat\eta$ revela sobre quão incerta é essa estimativa.

<!--en:536cf90c-->
### Definição e Membros

<!--en:86e7a195-->
Nossa reescrita da distribuição de Bernoulli continha três partes móveis: uma estatística dos dados, um parâmetro que a multiplica e um normalizador. Generalizar para várias estatísticas ao mesmo tempo, permitindo um peso fixo e livre de parâmetros sobre cada resultado, fornece um único molde que abarca a maior parte de nosso catálogo.

<!--en:18de9a23-->
Uma família de distribuições é uma *família exponencial* se sua função massa ou densidade de probabilidade puder ser escrita como

<!--en:df4eb014-->
Nessa forma, os dados e os parâmetros interagem unicamente por meio do produto interno $\boldsymbol\eta^\top T(\mathbf x)$. A *medida base* $h(\mathbf x)\ge0$ atribui um peso fixo a cada resultado independentemente dos parâmetros, e a região em que $h>0$ define o suporte da distribuição. Os *parâmetros naturais* $\boldsymbol\eta\in\mathbb R^d$ são os parâmetros ajustáveis, e as *estatísticas suficientes* $T(\mathbf x)\in\mathbb R^d$ são as características dos dados que eles multiplicam. A *função log-partição* é o logaritmo da constante normalizadora,

<!--en:f677e5c1-->
com uma integral para densidades contínuas e uma soma para $\mathbf x$ discreto. Em termos simples, $A$ é a constante que faz a :eqref:`eq_mdl-exp_family` integrar ou somar um, e os parâmetros naturais válidos são aqueles para os quais $A(\boldsymbol\eta)$ é finita. A distribuição de Bernoulli é o caso especial $h(x)=1$, $T(x)=x$ e $A(\eta)=\log(1+e^\eta)$.

<!--en:47709c82-->
Por que as características $T(\mathbf x)$ são chamadas de *suficientes*? Porque guardam tudo o que os dados podem informar sobre $\boldsymbol\eta$. Para $n$ observações independentes, a verossimilhança conjunta fatora-se como

<!--en:9bd2ca60-->
Os parâmetros tocam os dados apenas por meio da soma $\sum_i T(\mathbf x_i)$. Quaisquer dois conjuntos de dados que compartilhem a mesma soma produzem verossimilhanças que diferem apenas por um fator constante independente de $\boldsymbol\eta$, levando portanto às mesmas estimativas de parâmetros. Para uma moeda, essa soma é simplesmente o número total de caras. Qualquer permutação dos 13 lançamentos tem a mesma probabilidade sob qualquer viés; assim, uma vez sabido que 9 lançamentos deram cara, a ordem em que ocorreram nada acrescenta sobre a moeda.

<!--en:146d02a0-->
Comparar os termos com a :eqref:`eq_mdl-exp_family` identifica rapidamente os demais membros da família. Para uma distribuição de Poisson com taxa $\lambda$, a probabilidade de $k$ eventos é $\frac{\lambda^k e^{-\lambda}}{k!}=\frac{1}{k!}\exp(k\log\lambda-\lambda)$, de onde lemos $h(k)=1/k!$, $T(k)=k$, $\eta=\log\lambda$ e $A(\eta)=e^\eta=\lambda$. Uma gaussiana com média e variância desconhecidas requer duas estatísticas. Expandir o quadrado em seu expoente e agrupar os termos em $x$ e $x^2$ fornece

<!--en:ff94da24-->
logo $T(x)=(x,x^2)^\top$ e $h(x)=1/\sqrt{2\pi}$. Repare que o segundo parâmetro natural precisa ser estritamente negativo: quando $\eta_2<0$, o fator $e^{\eta_2 x^2}$ assegura o rápido decaimento das caudas gaussianas, ao passo que para $\eta_2\ge0$ a integral normalizadora de $A$ diverge. A :numref:`tab_mdl-exp-family-members` reúne esses e vários outros membros comuns.

<!--en:cfaffde1-->
:Membros da família exponencial. Em cada linha, a probabilidade ou densidade é $h(\mathbf x)\exp(\boldsymbol\eta^\top T(\mathbf x)-A(\boldsymbol\eta))$; a binomial requer um número fixo de tentativas $n$ e a de Laplace uma locação fixa $\mu$.

<!--en:a55d4b51-->
| distribuição | $h(\mathbf x)$ | $T(\mathbf x)$ | $\boldsymbol\eta$ | $A(\boldsymbol\eta)$ |

<!--en:8db143d3-->
| Bernoulli($p$) | $1$ | $x$ | $\log\frac{p}{1-p}$ | $\log(1+e^\eta)$ |

<!--en:dc56212e-->
| Binomial($n,p$) | $\binom nx$ | $x$ | $\log\frac{p}{1-p}$ | $n\log(1+e^\eta)$ |

<!--en:21b7fc9d-->
| Poisson($\lambda$) | $1/k!$ | $k$ | $\log\lambda$ | $e^\eta$ |

<!--en:8c9ad817-->
| Categórica, $\mathbf y$ one-hot | $1$ | $\mathbf y$ | logits $\mathbf z$ | $\log\sum_k e^{z_k}$ |

<!--en:bbbfc8e0-->
| Exponencial($\lambda$) | $1$ para $x\ge0$ | $x$ | $-\lambda$ | $-\log(-\eta)$ |

<!--en:0ee9af8a-->
| Laplace($\mu,b$) | $1$ | $\lvert x-\mu\rvert$ | $-1/b$ | $\log(-2/\eta)$ |

<!--en:9ec2eb22-->
A linha categórica expressa as probabilidades de classe por meio dos logits, dando origem ao softmax, cujas origens exploramos na :numref:`subsec_mdl-softmax-origins`. Outros dois membros vivem em dimensões mais altas: a gaussiana multivariada, com estatísticas suficientes $\mathbf x$ e $\mathbf x\mathbf x^\top$ e parâmetros naturais $\boldsymbol\Sigma^{-1}\boldsymbol\mu$ e $-\frac12\boldsymbol\Sigma^{-1}$, e a multinomial com número fixo de sorteios. Tenha em mente que a separação entre $h$, $\boldsymbol\eta$ e $T$ não é única. A única redundância que importará mais adiante está na linha categórica: como os $K$ elementos de um vetor one-hot sempre somam um, um dos $K$ logits é redundante (:numref:`subsec_mdl-moment-matching`).

<!--en:28675ccd-->
### Distribuições Fora da Família

<!--en:a3f2c92c-->
Nem toda distribuição se encaixa na :eqref:`eq_mdl-exp_family`, e as duas exceções clássicas falham por razões instrutivamente distintas.

<!--en:3051d62e-->
Primeiro, considere a distribuição uniforme $U(0,\theta)$, cuja densidade vale $1/\theta$ em $[0,\theta]$ e zero fora dele. Aqui o próprio suporte move-se com o parâmetro $\theta$. Em contrapartida, toda família exponencial tem suporte fixo, o conjunto em que $h>0$, pois o fator exponencial nunca se anula. Um suporte móvel altera fundamentalmente a estimação. Suponha que observemos três sorteios: $0.1$, $0.2$ e $0.9$. A verossimilhança vale $\theta^{-3}$ sempre que $\theta\ge0.9$ e $0$ sempre que $\theta<0.9$ (um $\theta$ menor jamais poderia ter gerado $0.9$), de modo que a estimativa de máxima verossimilhança é o máximo amostral, $\hat\theta=\max_i x_i=0.9$.

<!--en:01d0b203-->
Dentro de uma família exponencial, como demonstraremos logo adiante, a máxima verossimilhança sempre iguala a média teórica da estatística suficiente no modelo à sua média amostral. Aplicar essa receita aqui iguala a média $\theta/2$ a $\bar x=0.4$, resultando em $\theta=0.8$, um valor sob o qual o sorteio observado $0.9$ é impossível. Como a verossimilhança uniforme depende dos dados por meio de seu máximo e não de uma soma, o maquinário desta seção não se aplica. O Exercício :exref:`ex_mdl-maximum-likelihood-moving-support` na :numref:`sec_mdl-maximum_likelihood` compara o comportamento desses dois estimadores conforme cresce o tamanho da amostra.

<!--en:5d7dce8a-->
Distribuições de cauda pesada ficam fora da família por um segundo motivo. A distribuição *$t$ de Student* surge ao tomarmos uma gaussiana cuja precisão $1/\sigma^2$ é ela própria aleatória; integrar sobre essa precisão substitui as caudas $e^{-x^2}$ de rápido decaimento por caudas polinomiais (o Exercício :exref:`ex_mdl-distributions-student-t` deduz sua densidade). Com escala unitária e $\nu$ graus de liberdade, a verossimilhança de $n$ observações é um produto de fatores $\bigl(1+(x_i-\mu)^2/\nu\bigr)^{-(\nu+1)/2}$, que não pode ser comprimido em nenhum número fixo de somas dos dados. De fato, um teorema clássico de Pitman, Koopman e Darmois afirma que, dentre famílias regulares com suporte fixo, somente famílias exponenciais possuem estatística suficiente de dimensão fixa :cite:`Darmois.1935,Koopman.1936,Pitman.1936`.

<!--en:4faaf7be-->
Como consequência prática, a convexidade da log-verossimilhança negativa — que demonstraremos valer para toda família exponencial — pode ruir fora dela. Para uma distribuição $t$ de Student, quando os dados dividem-se em dois agrupamentos bem separados, a log-verossimilhança negativa para a locação $\mu$ desenvolve um mínimo local distinto perto de cada agrupamento.

<!--en:d5404ca4-->
## Entropia Máxima

<!--en:af6bb889-->
Até aqui, a forma exponencial apareceu simplesmente ao reescrevermos distribuições familiares. Uma pergunta mais profunda indaga de onde surge essa forma em primeiro lugar. Suponha que tudo o que sabemos sobre uma quantidade aleatória seja o valor médio de algumas de suas estatísticas. Qual distribuição devemos escolher? De modo notável, a distribuição que não supõe nada além dessas médias é sempre um membro da família exponencial.

<!--en:7663b62d-->
### Entropia e um Dado Viciado

<!--en:a73fb297-->
Para tornar precisa a ideia de “não supor nada além das médias”, precisamos de uma maneira de medir quão espalhada, ou descomprometida, é uma distribuição. Para uma distribuição $p=(p_1,\dots,p_K)$ em um conjunto finito, a *entropia* é

<!--en:1e129d82-->
medida em nats, adotando a convenção $0\log0=0$. Cada termo pondera a surpresa $-\log p_k$ do resultado $k$ por sua probabilidade, de modo que a entropia é simplesmente a surpresa média. Um dado justo de seis faces atribui a cada face uma surpresa de $\log6$, resultando em uma entropia de $\log6\approx1.79$ nats. Um dado que cai sempre no seis não reserva surpresa alguma e tem entropia $0$. Dentre todas as distribuições sobre $K$ resultados, a distribuição uniforme atinge a maior entropia possível, $\log K$, fato que demonstraremos em instantes.

<!--en:e3ee0141-->
E. T. Jaynes formulou o problema por meio de um enigma concreto :cite:`Jaynes.1957`. Suponha que alguém lhe diga apenas que um dado de seis faces tem média $4.5$ em vez de $3.5$, e mais nada. Muitas distribuições em $\{1,\dots,6\}$ têm média $4.5$. Colocar probabilidade $1/2$ em $3$ e $1/2$ em $6$ é uma delas, mas afirma ousadamente que $1$, $2$, $4$ e $5$ jamais podem ocorrer, algo sem nenhum respaldo no que nos foi informado. Sua entropia é de apenas $\log2\approx0.69$.

<!--en:5f173b7d-->
O *princípio da entropia máxima* de Jaynes seleciona, dentre todas as distribuições compatíveis com as médias conhecidas, aquela de maior entropia — a escolha menos comprometida consistente com o nosso conhecimento. Enunciemos a resposta antes de demonstrá-la. O único maximizador é uma *inclinação exponencial* da distribuição uniforme,

<!--en:115b6a04-->
com $\eta$ ajustado para que a média seja igual a $4.5$. A distribuição concentrada em três e seis abriu mão de $\log6-\log2\approx1.10$ dos $1.79$ nats do dado justo para atingir essa média. Antes de executar o código abaixo, faça uma pausa e tente estimar de quanta entropia a inclinação exponencial precisa abrir mão. Como a média da inclinação cresce monotonicamente com $\eta$, uma simples bisseção encontra o valor exato de $\eta$.

<!--en:9396c2f1-->
A distribuição resultante é geométrica ao longo das faces: cada face é $e^{0.371}\approx1.45$ vez mais provável do que a face imediatamente inferior. Sua entropia é de $1.61$ nats, abrindo mão de apenas $0.18$ nat em comparação com o dado justo, e fazer $\eta=0$ recupera o dado justo. A :numref:`fig_mdl-prob-maxent-die` compara as inclinações exponenciais para três médias exigidas diferentes.

<!--en:729f115b-->
![Distribuições de entropia máxima de um dado cuja média é fixada em $3.5$, $4.5$ e $5.5$ (triângulos pretos). Cada uma é uma inclinação exponencial $p_k\propto e^{\eta k}$ da distribuição uniforme; conforme sobe a média exigida, a inclinação $\eta$ cresce e a entropia $H$ diminui.](../img/mdl-prob-maxent-die.svg)

<!--en:6460058c-->
Observe que essa inclinação já exibe a forma da família exponencial :eqref:`eq_mdl-exp_family`, com $h\equiv1$ nas seis faces, estatística $T(k)=k$ e parâmetro natural $\eta$. Fixar a média de uma estatística e maximizar a entropia levou-nos diretamente à exponencial de um múltiplo dessa estatística. Isso não é coincidência específica do dado.

<!--en:b412bcee-->
### A Proposição da Entropia Máxima

<!--en:3b915aec-->
Para enunciar o teorema geral, precisamos de uma pequena extensão da entropia, pois alguns espaços de resultados carregam pesos de referência naturais. Para uma distribuição $q$ e uma medida base $h$, a *entropia relativa a* $h$ é

<!--en:8b1b8fd5-->
para resultados discretos, com uma integral no lugar da soma para densidades contínuas. Fazer $h\equiv1$ recupera a entropia usual definida acima.

<!--en:cd9c22a7-->
A demonstração compara qualquer distribuição candidata $q$ diretamente contra um membro $p$ da família exponencial. Dadas duas distribuições $p$ e $q$ no mesmo espaço, com $p(\mathbf x)>0$ onde quer que $q(\mathbf x)>0$, a *divergência de Kullback–Leibler* de $q$ em relação a $p$ é $D_{\textrm{KL}}(q\|p)=\sum q\log(q/p)$ somada sobre os resultados com $q>0$, ou a integral correspondente para densidades :cite:`Cover.Thomas.1999`. A :numref:`sec_mdl-information_theory` estuda em profundidade a entropia e essa divergência. Tudo de que precisamos aqui é de um fato elementar, demonstrado por uma única reta tangente: como o logaritmo é côncavo, $\log u\le u-1$ para todo $u>0$, com igualdade apenas em $u=1$ (:numref:`fig_mdl-prob-gibbs-tangent`).

<!--en:5256800a-->
![A cota da reta tangente $\log u\le u-1$. O logaritmo côncavo (azul) permanece abaixo de sua tangente em $u=1$ (laranja) para todo $u>0$ e a toca apenas nesse ponto.](../img/mdl-prob-gibbs-tangent.svg)

<!--en:d3831096-->
**Lema (desigualdade de Gibbs).** *A divergência de Kullback–Leibler nunca é negativa,*

<!--en:3ad9ecc7-->
*com igualdade se e somente se $q=p$.*

<!--en:006d5240-->
**Demonstração.** Aplique a cota da reta tangente $\log u \le u-1$ com $u=p(\mathbf x)/q(\mathbf x)$ e some sobre todos os resultados com $q(\mathbf x)>0$:

<!--en:1831a734-->
A igualdade na primeira desigualdade exige $p=q$ onde quer que $q>0$. Isso força $\sum_{q>0}p=1$, não deixando para $p$ massa de probabilidade restante fora do suporte de $q$, de modo que $p=q$ em toda parte. $\blacksquare$

<!--en:3094e2ff-->
**Proposição (entropia máxima).** *Seja $p(\mathbf x)=h(\mathbf x)\exp(\boldsymbol\eta^\top T(\mathbf x)-A(\boldsymbol\eta))$ um membro de uma família exponencial, e seja $q$ qualquer distribuição (dotada de densidade, no caso contínuo) que se anule onde $h$ se anula, tenha estatística média finita $\mathbb{E}_q[T(\mathbf x)]$ e coincida com $p$ nessa média: $\mathbb{E}_q[T(\mathbf x)]=\mathbb{E}_p[T(\mathbf x)]$. Então $H_h[q]\le H_h[p]$, com igualdade se e somente se $q=p$.*

<!--en:34e90e8d-->
**Demonstração.** Decomponha o logaritmo em $H_h[q]$ inserindo $p$: $\log\frac qh=\log\frac qp+\log\frac ph$. O primeiro termo produz $-D_{\textrm{KL}}(q\|p)\le0$ pela desigualdade de Gibbs, aplicável porque $p>0$ onde quer que $h>0$. O segundo termo é linear na estatística suficiente, $\log\frac ph=\boldsymbol\eta^\top T-A(\boldsymbol\eta)$, de modo que $q$ comparece apenas por meio de sua média de $T$:

<!--en:f1011b40-->
A igualdade intermediária usa a restrição sobre a média, e a última repete o mesmo cálculo com $p$ no lugar de $q$. Combinar os dois termos fornece $H_h[q]=H_h[p]-D_{\textrm{KL}}(q\|p)\le H_h[p]$, com igualdade somente quando $q=p$. $\blacksquare$

<!--en:998eab3a-->
O passo decisivo é o segundo: como $\log(p/h)$ é linear em $T$, o termo cruzado depende de $q$ unicamente por meio de $\mathbb{E}_q[T]$, mantida fixa pela restrição. Em termos diretos, *sempre que um membro da família exponencial satisfaz as restrições de média, ele é a única distribuição de maior entropia dentre todas as distribuições que as satisfazem*. Notavelmente, nenhum multiplicador de Lagrange é necessário, e a demonstração certifica um máximo global em vez de apenas um ponto estacionário.

<!--en:f0f1a02a-->
Para o dado viciado, a inclinação com $\eta\approx0.371$ pertence à família com $h\equiv1$ e $T(k)=k$ e possui média $4.5$, sendo portanto o único maximizador. Três distribuições familiares seguem de imediato como corolários:

<!--en:3798277c-->
* *Sem restrição* ($T\equiv0$): toda $q$ é admissível, e o maximizador é $p\propto h$, desde que $h$ tenha soma finita. Em um conjunto finito com $h\equiv1$, trata-se da distribuição uniforme com entropia $\log K$; o dado justo corresponde ao caso $K=6$.

<!--en:374039aa-->
* *Média e variância em $\mathbb R$*: com $T(x)=(x,x^2)$ e $h$ constante, o maximizador é a gaussiana. Como uma constante $h$ desloca $H_h$ por uma constante fixa, a gaussiana tem a maior entropia dentre todas as densidades com média e variância prescritas.

<!--en:cedb4cf7-->
* *Média nas contagens* $\{0,1,2,\dots\}$ com $T(k)=k$: escolher $h(k)=1/k!$ torna a distribuição de Poisson com taxa $\lambda=m$ o maximizador de $H_h$ com média $m$, ao passo que escolher $h\equiv1$ produz a distribuição geométrica $p_k=(1-r)r^k$ com $r=m/(1+m)$. A medida base decide qual distribuição emerge, conforme explora o Exercício :exref:`ex_mdl-distributions-max-entropy-integers`.

<!--en:4477359b-->
Cuidado para não omitir a hipótese de que algum membro da família atenda às restrições. Suponha que fixemos apenas a média $m$ em toda a reta $\mathbb R$, com $h\equiv1$. A densidade candidata $e^{\eta x}$ não é integrável em $\mathbb R$ para nenhum $\eta$, de modo que nenhum membro existe. Tampouco existe maximizador algum: a gaussiana $\mathcal N(m,s^2)$ tem média $m$ e entropia $\frac12\log(2\pi e s^2)$, que cresce ilimitadamente quando $s\to\infty$.

<!--en:a2e4d3cd-->
## A Função Log-Partição

<!--en:6a878855-->
No catálogo da :numref:`sec_mdl-distributions`, cada média e cada variância pareciam exigir um truque próprio: $X^2=X$ para Bernoulli, uma soma de lançamentos independentes para a binomial, um deslocamento de índice na série para Poisson e integração por partes para a gaussiana. Dentro da família exponencial, todos esses cálculos reduzem-se a uma única operação: diferenciar a função log-partição $A$. A primeira derivada fornece a média, a segunda fornece a variância, e exatamente a mesma função governa a máxima verossimilhança.

<!--en:b49a1e74-->
### A Propriedade dos Momentos

<!--en:2e519c27-->
Lembre-se de que $A(\boldsymbol\eta)$ é o logaritmo de uma integral ou soma de exponenciais $\exp(\boldsymbol\eta^\top T(\mathbf x))$. Diferenciar um tal logaritmo faz descer um fator $T(\mathbf x)$, ponderado pela probabilidade de $\mathbf x$, que é simplesmente a esperança de $T$.

<!--en:7bd98881-->
**Proposição (média das estatísticas suficientes).** *Para uma distribuição da família exponencial :eqref:`eq_mdl-exp_family`,*

<!--en:d509ff8f-->
**Demonstração.** Diferencie a :eqref:`eq_mdl-log_partition` sob o sinal de integração. Essa troca de ordem é justificada no interior do conjunto de parâmetros naturais para os quais $A(\boldsymbol\eta)<\infty$ :cite:`Folland.1999`; esse conjunto é convexo (pela desigualdade de Hölder), e tomamos $\boldsymbol\eta$ em seu interior daqui em diante. Escrevendo $Z(\boldsymbol\eta)=e^{A(\boldsymbol\eta)}=\int h(\mathbf x)e^{\boldsymbol\eta^\top T(\mathbf x)}d\mathbf x$, a regra da cadeia fornece $\nabla A = (\nabla Z)/Z$, em que

<!--en:88381bad-->
Dividir por $Z=e^{A}$ traz o fator $e^{-A}$ para dentro da integral, completando a densidade :eqref:`eq_mdl-exp_family`:

<!--en:86caf876-->
Diferenciar $\nabla A=(\nabla Z)/Z$ uma segunda vez, usando a mesma troca de ordem, produz a matriz de covariância das estatísticas suficientes:

<!--en:7d832733-->
Em suma, a inclinação de $A$ é a média de $T$, e sua curvatura é a covariância de $T$. Como toda matriz de covariância é semidefinida positiva ($\mathbf v^\top\textrm{Cov}(T)\mathbf v=\textrm{Var}(\mathbf v^\top T)\ge0$ para todo $\mathbf v$; :numref:`subsec_mdl-psd`), a função log-partição $A$ é sempre convexa.

<!--en:81ac625a-->
Verifiquemos isso em dois exemplos familiares. Para a moeda, $A(\eta)=\log(1+e^\eta)$ fornece $A'(\eta)=\operatorname{sigmoid}(\eta)=p$, a média de Bernoulli, e $A''(\eta)=\operatorname{sigmoid}(\eta)\bigl(1-\operatorname{sigmoid}(\eta)\bigr)=p(1-p)$, sua variância. Em $\hat\eta=\log\frac94$, esses valores resultam em $9/13\approx0.692$ e $\frac{9}{13}\cdot\frac{4}{13}=\frac{36}{169}\approx0.213$. Para a distribuição de Poisson, $A(\eta)=e^\eta$ é sua própria derivada; logo, em $\lambda=4$ ($\eta=\log4$), tanto $A'$ quanto $A''$ valem $4$. Como os momentos são apenas derivadas, a diferenciação automática os calcula diretamente para qualquer $A$ que saibamos escrever em código. Verifiquemos ambos os casos.

<!--en:1682f1da-->
Ambas as derivadas coincidem com a média e a variância analíticas em todos os quatro dígitos impressos. Repare como a célebre igualdade entre média e variância de Poisson, que exigiu um cálculo por séries de potências no catálogo, reduz-se agora a uma única linha: $A=A'=A''$ para $A(\eta)=e^\eta$.

<!--en:3d6bc368-->
### Máxima Verossimilhança como Casamento de Momentos

<!--en:ef636d4f-->
A propriedade dos momentos converte a máxima verossimilhança em uma condição notavelmente limpa sobre esperanças: o modelo ajustado precisa reproduzir a média amostral das estatísticas suficientes. Dadas observações independentes $\mathbf x_1,\dots,\mathbf x_n$, tomar o logaritmo negativo da verossimilhança produto obtida da :eqref:`eq_mdl-exp_family` fornece

<!--en:bc1d398e-->
Aqui os dados comparecem unicamente por meio da soma $\sum_{i=1}^n T(\mathbf x_i)$. Como $A$ é convexa e o segundo termo é linear em $\boldsymbol\eta$, a log-verossimilhança negativa é convexa em $\boldsymbol\eta$. Igualar seu gradiente a zero e aplicar a propriedade dos momentos :eqref:`eq_mdl-exp_family_moment` resulta em

<!--en:a9492f94-->
A máxima verossimilhança iguala, portanto, a estatística suficiente esperada no modelo à sua média amostral observada, um princípio chamado *casamento de momentos*. E, como o objetivo é convexo, qualquer solução dessa equação é automaticamente um minimizador global.

<!--en:e8072e76-->
Vejamos o que isso produz para nossa moeda com 9 caras em 13 lançamentos. Sua log-verossimilhança negativa é $13A(\eta)-9\eta=13\log(1+e^\eta)-9\eta$. A derivada $13\operatorname{sigmoid}(\eta)-9$ anula-se exatamente onde $\operatorname{sigmoid}(\hat\eta)=9/13$, o que fornece $\hat\eta=\log\frac94\approx0.811$. Nesse mínimo, a perda vale

<!--en:80f9bd29-->
que equivale a 13 vezes a entropia de uma moeda com viés $9/13$, $-\frac9{13}\log\frac9{13}-\frac4{13}\log\frac4{13}\approx0.617$. No ótimo, a perda média por lançamento é igual à entropia da moeda ajustada.

<!--en:87945294-->
Essa identidade vale para toda família exponencial com $h\equiv1$: a log-verossimilhança negativa média em $\hat{\boldsymbol\eta}$ é $A(\hat{\boldsymbol\eta})-\hat{\boldsymbol\eta}^\top\bar T$, enquanto a entropia da distribuição ajustada é $A(\hat{\boldsymbol\eta})-\hat{\boldsymbol\eta}^\top\nabla A(\hat{\boldsymbol\eta})$. Como $\nabla A(\hat{\boldsymbol\eta})=\bar T$, os dois valores coincidem.

<!--en:f459688d-->
A segunda derivada da perda no mínimo vale $13A''(\hat\eta)=13\cdot\frac{36}{169}=\frac{36}{13}\approx2.77$. Curvatura elevada significa que a perda cresce de forma íngreme ao nos afastarmos de $\hat\eta$, fixando com precisão a log-chance. Treze lançamentos deixam bastante margem de incerteza: afastar-se de $1/\sqrt{2.77}\approx0.60$ em relação a $\hat\eta\approx0.81$ eleva a perda em apenas cerca de meio nat. A :numref:`sec_mdl-maximum_likelihood` identifica essa curvatura como a informação de Fisher e a transforma em uma barra de erro. A :numref:`fig_mdl-prob-log-partition` ilustra tanto a tangente de $A$ em $\hat\eta$ quanto o formato da log-verossimilhança negativa.

<!--en:1b322e5c-->
![Esquerda: a função log-partição de Bernoulli $A(\eta)=\log(1+e^\eta)$ com suas assíntotas e sua tangente em $\hat\eta=\log(9/4)$, cuja inclinação é a média $9/13$. Direita: a log-verossimilhança negativa $13A(\eta)-x\eta$ para $x=9$ caras em 13 lançamentos, com mínimo em $\hat\eta$, e para $x=13$ caras, que decresce para todo $\eta$ e não admite minimizador finito.](../img/mdl-prob-log-partition.svg)

<!--en:d41a3653-->
Há uma ressalva importante: a equação de casamento de momentos $\nabla A(\hat{\boldsymbol\eta})=\bar T$ só admite solução se $\bar T$ for uma média que algum membro da família realmente possa atingir. Para uma moeda de Bernoulli, as médias atingíveis são $\operatorname{sigmoid}(\eta)$ para $\eta$ real, isto é, o intervalo aberto $(0,1)$. Se todos os 13 lançamentos derem cara, então $\bar T=1$ cai na fronteira e não é atingível. A log-verossimilhança negativa reduz-se a $13A(\eta)-13\eta=13\log(1+e^{-\eta})$, que decresce monotonicamente para todo $\eta$: vale $9.01$ em $\eta=0$, $0.087$ em $\eta=5$ e $0.0006$ em $\eta=10$. Ela tende a $0$ sem nunca alcançá-lo, de modo que não existe minimizador finito; a probabilidade ajustada tende a $1$ quando $\hat\eta\to\infty$.

<!--en:109e606c-->
A regressão logística esbarra exatamente no mesmo obstáculo sempre que um hiperplano separa as duas classes no conjunto de treinamento: a perda continua diminuindo conforme os pesos aumentam de escala, empurrando-os rumo ao infinito. Adicionar uma distribuição a priori sobre os parâmetros (que introduzimos ao final desta seção) ou usar decaimento de pesos restaura um ótimo finito; o Exercício :exref:`ex_mdl-maximum-likelihood-small-samples-boundary` na :numref:`sec_mdl-maximum_likelihood` detalha esse cálculo.

<!--en:73696a36-->
Quando existe um minimizador, ele é único sempre que a log-verossimilhança negativa for estritamente convexa. Isso ocorre se $\textrm{Cov}(T)$ for definida positiva, o que significa que nenhuma combinação linear não trivial das estatísticas suficientes é constante em todo o suporte. Uma tal parametrização é chamada *minimal*. A distribuição categórica parametrizada por todos os $K$ logits não é minimal: as $K$ coordenadas one-hot somam sempre um, de modo que somar a mesma constante a cada logit mantém inalteradas todas as probabilidades. Em consequência, sua log-verossimilhança negativa é plana ao longo da direção $\mathbf 1$, e seus minimizadores formam uma reta em vez de um ponto. Bibliotecas de aprendizado profundo mantêm ainda assim todos os $K$ logits e exploram essa invariância por translação subtraindo o maior logit antes de exponenciar, em prol da estabilidade numérica (:numref:`sec_softmax_concise`).

<!--en:88369871-->
### Modelos Lineares Generalizados

<!--en:ea490941-->
Modelos de aprendizado supervisionado preveem uma distribuição condicional para um rótulo $y$ dada uma entrada $\mathbf x$. Um *modelo linear generalizado* escolhe essa distribuição em uma família exponencial :eqref:`eq_mdl-exp_family` e faz a entrada entrar por meio de uma aplicação linear $\mathbf W^\top\mathbf x$ (incorporando eventual termo de viés em uma característica constante). A escolha mais limpa iguala diretamente essa aplicação linear ao parâmetro natural, $\boldsymbol\eta = \mathbf W^\top\mathbf x$, um pareamento conhecido como *função de ligação canônica*. Escrevendo $\boldsymbol\mu(\mathbf x) = \nabla A(\boldsymbol\eta) = \mathbb{E}[T(y)\mid\mathbf x]$ para a média prevista pelo modelo para a estatística suficiente, a log-verossimilhança negativa de um único exemplo é $A(\boldsymbol\eta) - \boldsymbol\eta^\top T(y) - \log h(y)$. Pela propriedade dos momentos :eqref:`eq_mdl-exp_family_moment`, seu gradiente em relação a $\boldsymbol\eta$ é simplesmente $\boldsymbol\mu(\mathbf x) - T(y)$. Aplicar a regra da cadeia por meio de $\boldsymbol\eta = \mathbf W^\top\mathbf x$ fornece imediatamente

<!--en:e085ef9d-->
Qualquer que seja a família exponencial, o gradiente é sempre a entrada multiplicada pelo erro de previsão: média prevista menos estatística observada. Com a propriedade dos momentos em mãos, o mistério da abertura desta seção resolve-se em duas linhas. Além disso, a perda é convexa em $\mathbf W$, pois compõe a função convexa $A$ com uma função linear de $\mathbf W$ e soma um termo linear. Note que esse gradiente enxuto pertence especificamente à ligação canônica: o modelo probit na :numref:`subsec_mdl-softmax-origins` passa o mesmo escore linear por uma CDF gaussiana, e seu gradiente ganha um fator extra que varia conforme a previsão. Quatro modelos familiares surgem simplesmente trocando a família exponencial:

<!--en:8675ed42-->
| rótulo $y$ | família | $T(y)$ | média $\boldsymbol\mu(\mathbf x)$ | modelo |

<!--en:7c7f0de8-->
| número real | gaussiana, variância 1 | $y$ | $\eta$ | regressão linear |

<!--en:01e50342-->
| sim ou não | Bernoulli | $y \in \{0, 1\}$ | $\operatorname{sigmoid}(\eta)$ | regressão logística |

<!--en:a24cb1ac-->
| uma dentre $K$ classes | categórica | $\mathbf y$ one-hot | $\mathrm{softmax}(\boldsymbol\eta)$ | regressão softmax |

<!--en:a99e5965-->
| contagem | Poisson | $y$ | $e^{\eta}$ | regressão de Poisson |

<!--en:6e359d6e-->
Para ver a regra em um rótulo menos habitual, considere um modelo de Poisson para dados de contagem. Se o modelo prevê média $e^\eta=3$ para uma entrada e a contagem observada é $y=5$, então o gradiente da perda em relação a $\eta$ vale $3-5=-2$. Um passo de descida de gradiente aumenta, portanto, $\eta$ e empurra a média prevista para cima, rumo a $5$.

<!--en:03db5103-->
Na primeira linha, fixar a variância gaussiana em $1$ incorpora o termo quadrático $e^{-y^2/2}$ à medida base $h(y)$, de modo que a log-verossimilhança negativa reduz-se à perda quadrática da :numref:`sec_linear_regression` a menos de uma constante aditiva. Uma rede neural profunda mantém intacta essa camada final (uma aplicação linear para os parâmetros naturais seguida pela log-verossimilhança negativa da família), substituindo a entrada bruta $\mathbf x$ por representações aprendidas. Embora a perda total deixe de ser convexa nos pesos da rede, seu gradiente em relação aos parâmetros naturais na camada de saída continua sendo previsão menos observação :cite:`Bishop.2006`.

<!--en:33ee911f-->
## Origens do Softmax

<!--en:5b50a897-->
Ao longo do texto principal, classificadores convertem um vetor de $K$ logits $\mathbf z$ em probabilidades de classe usando a *softmax*,

<!--en:5393518e-->
Acabamos de ver esse mapeamento emergir da linha categórica de nossas tabelas da família exponencial. Ele reúne propriedades desejáveis óbvias: cada probabilidade cresce com seu próprio logit, e todas as probabilidades são positivas e somam um. Ainda assim, muitos outros mapeamentos compartilham essas propriedades; normalizar $\log(1+e^{z_k})$ em vez de $e^{z_k}$, por exemplo, também produz probabilidades positivas que preservam a ordenação dos logits. O que distingue o softmax é o fato de diferenças entre logits serem log-chances: $z_i-z_j=\log(p_i/p_j)$. De modo notável, três argumentos independentes vindos de três áreas distintas convergem exatamente para essa fórmula: um modelo de escolhas humanas ruidosas, a distribuição de Boltzmann da física estatística e a família exponencial. O terceiro é o mais curto e o único de que depende o restante desta seção.

<!--en:a1f7832c-->
### Escolhas Ruidosas e Ruído de Gumbel

<!--en:a7bad269-->
O primeiro argumento modela como rótulos discretos são gerados em primeiro lugar. Imagine um tomador de decisão, como um comprador escolhendo um produto ou um anotador rotulando uma imagem, que atribui a cada opção $k$ um escore subjacente $z_k$, mas comete erros ocasionais. Uma forma natural de modelar seleção ruidosa consiste em somar ruído aleatório independente $\epsilon_k$ a cada escore e escolher a opção com maior escore perturbado:

<!--en:2e74d1c1-->
Sob esse modelo, a probabilidade da classe $k$ é a chance de a opção $k$ vencer a disputa ruidosa, de modo que sua fórmula é determinada pela distribuição do ruído. Ruído gaussiano é a primeira tentativa da maioria das pessoas. Com duas opções e $\epsilon_k\sim\mathcal N(0,s^2)$, a opção 1 vence sempre que $\epsilon_2-\epsilon_1<z_1-z_2$. Como a diferença $\epsilon_2-\epsilon_1$ também é gaussiana com variância $2s^2$, a probabilidade de vitória é

<!--en:adcf4f10-->
em que $\Phi$ denota a CDF gaussiana padrão (e $\phi$, sua densidade). Esse é o modelo *probit*: a probabilidade de escolha depende apenas da diferença de escores, medida em unidades da escala de ruído.

<!--en:27834be4-->
Infelizmente, o modelo probit perde sua forma fechada assim que há mais de duas opções. A probabilidade de a opção $k$ superar todas as $K-1$ concorrentes transforma-se em uma integral de um produto de $K-1$ CDFs gaussianas, que não admite fórmula elementar e precisaria ser integrada numericamente, junto com seu gradiente, para cada exemplo de treinamento a cada passo.

<!--en:55934ac7-->
Trocar o ruído gaussiano pelo ruído de Gumbel elimina completamente essa integral. A distribuição padrão de *Gumbel* tem CDF $G(x)=\exp(-e^{-x})$. Ela surge naturalmente na teoria de valores extremos como a distribuição limite do máximo adequadamente deslocado e reescalonado de muitos sorteios independentes oriundos de uma cauda com decaimento exponencial, como uma distribuição gaussiana ou exponencial :cite:`Gumbel.1954`, e :citet:`McFadden.1974` a introduziu para modelar escolhas econômicas.

<!--en:cabb008d-->
**Proposição (o ruído de Gumbel produz o softmax).** *Se $\epsilon_1,\dots,\epsilon_K$ são variáveis aleatórias padrão de Gumbel independentes, então o argmax ruidoso segue a distribuição softmax,*

<!--en:a2153339-->
**Demonstração.** Seja $S=\sum_j e^{z_j}$. Cada escore perturbado $z_j+\epsilon_j$ tem CDF $G(t-z_j)=\exp(-e^{z_j}e^{-t})$. Condicionando ao evento de a opção $k$ atingir um escore $t=z_k+\epsilon_k$, a independência implica que todas as demais $K-1$ opções ficam abaixo de $t$ com probabilidade $\prod_{j\ne k}\exp(-e^{z_j}e^{-t})=\exp\bigl(-(S-e^{z_k})e^{-t}\bigr)$. Multiplicando pela densidade $e^{z_k}e^{-t}\exp(-e^{z_k}e^{-t})$ de $t=z_k+\epsilon_k$, integrando em $t$ e fazendo a substituição $v=e^{-t}$, obtemos

<!--en:b1ca4a39-->
O cálculo funciona porque um produto de CDFs de Gumbel ainda é uma CDF de Gumbel. Considerando todas as $K$ opções, o escore máximo satisfaz $P\bigl(\max_j(z_j+\epsilon_j)\le t\bigr)=\exp(-Se^{-t})=G(t-\log S)$, o que significa que o escore vencedor é simplesmente uma variável padrão de Gumbel deslocada pelo log-sum-exp $\log\sum_j e^{z_j}$. Visto dessa forma, o log-sum-exp atua como um máximo suave dos logits, e seu gradiente — o softmax — fornece a probabilidade de cada opção atingir esse máximo. O Exercício :exref:`ex_mdl-distributions-exponential-races` apresenta uma segunda demonstração da mesma identidade usando tempos de espera exponenciais em competição.

<!--en:892b68b7-->
Lida de trás para frente, a proposição funciona também como um algoritmo de amostragem: para sortear uma categoria de $\mathrm{softmax}(\mathbf z)$, some ruído padrão de Gumbel independente a cada logit e tome o argmax. Esse é o amplamente utilizado *truque Gumbel-max*.

<!--en:9a99b6f2-->
No restante da :numref:`subsec_mdl-softmax-origins`, seguimos o texto principal e usamos $T$ para denotar uma temperatura em vez de uma estatística suficiente. Como $\operatorname{argmax}_k(z_k+T\epsilon_k)=\operatorname{argmax}_k(z_k/T+\epsilon_k)$ para qualquer $T>0$, escalonar o ruído de Gumbel por $T$ amostra de $\mathrm{softmax}(\mathbf z/T)$: decisões mais ruidosas correspondem a temperaturas mais altas. Testemos diretamente o truque Gumbel-max sorteando $10^5$ escolhas sobre quatro logits em $T=1$ e $T=2$ e comparando as taxas empíricas de vitória com as probabilidades exatas do softmax.

<!--en:25c0fed9-->
As frequências empíricas concordam com $\mathrm{softmax}(\mathbf z/T)$ dentro de poucos milésimos, exatamente no patamar de ruído de Monte Carlo para $10^5$ sorteios. Dobrar a escala do ruído achata as taxas de vitória exatamente da mesma maneira que dividir os logits pela metade.

<!--en:2962e934-->
Com duas opções, a diferença entre duas variáveis aleatórias padrão de Gumbel independentes segue a distribuição logística, cuja CDF é $\operatorname{sigmoid}(x)=1/(1+e^{-x})$, de modo que esse modelo *logit* fornece $P(y=1)=\operatorname{sigmoid}(z_1-z_2)$. Como a sigmoide acompanha de perto uma CDF gaussiana reescalonada ($|\operatorname{sigmoid}(1.7x)-\Phi(x)|<0.01$ para todo $x$), modelos probit e logit ajustados produzem probabilidades quase idênticas em exemplos habituais. Onde eles divergem é nas caudas: diante de um ponto discrepante rotulado incorretamente com alta confiança, a perda logit cresce apenas linearmente com a diferença de escores, ao passo que a perda probit cresce quadraticamente, permitindo que pontos discrepantes puxem com muito mais força um ajuste probit (Exercício :exref:`ex_mdl-distributions-probit-logit`).

<!--en:73c2844b-->
### Temperatura e a Distribuição de Boltzmann

<!--en:59ec1010-->
O segundo argumento vem da física estatística, em que exatamente a mesma lei exponencial governa estados de energia. Um sistema físico em equilíbrio térmico à temperatura $T$, como uma molécula em um gás, ocupa um estado $k$ de energia $E_k$ com probabilidade

<!--en:5852bb1f-->
em que $k_{\mathrm B}$ é a constante de Boltzmann. Estados de menor energia são mais prováveis, e a temperatura $T$ controla quão fortemente a probabilidade se concentra neles. Boltzmann descobriu essa distribuição para moléculas de gás, e :citet:`Gibbs.1902` edificou a mecânica estatística sobre ela. Se medirmos a temperatura em unidades de energia (fazendo $k_{\mathrm B}=1$) e identificarmos energias com logits negativos ($E_k=-z_k$), a lei de Boltzmann transforma-se em $\mathrm{softmax}(\mathbf z/T)$. Nessa linguagem, um logit é uma energia negativa, e a classe mais provável é simplesmente o estado de menor energia.

<!--en:e52f6dd0-->
Nossa proposição da entropia máxima deduz a mesma fórmula sem invocar física alguma. Um físico fixa a energia média e não supõe mais nada; em classificação, a restrição análoga fixa o logit médio $\sum_k p_k z_k$. Tome as $K$ classes como resultados com $h\equiv1$ e trate o logit $z_k$ como a estatística. Dentre todas as distribuições sobre as $K$ classes que atingem um logit médio prescrito (estritamente entre o menor e o maior dos elementos de $\mathbf z$), a distribuição de entropia máxima é $p_k\propto e^{\eta z_k}$. Sempre que a média alvo supera a média não ponderada dos logits, tem-se $\eta>0$, e definir $T=1/\eta$ recupera $\mathrm{softmax}(\mathbf z/T)$. Conforme $T$ esfria de $\infty$ até $0$, o logit médio sobe suavemente da média simples dos logits até o seu máximo. Para os logits $\mathbf z=(2,1,0.1,-1)$ de nossa simulação, o softmax padrão ($T=1$) atinge um logit médio de $1.49$, situado entre a média não ponderada $0.525$ e o máximo $2$.

<!--en:2eb0108f-->
### A Categórica como Família Exponencial

<!--en:8b88ca6f-->
O terceiro argumento é aquele que já revelamos antes nesta seção. Codificando um rótulo de classe como um vetor one-hot $\mathbf y$, a distribuição categórica escreve-se $P(\mathbf y)=\exp\bigl(\mathbf z^\top\mathbf y-A(\mathbf z)\bigr)$ com função log-partição $A(\mathbf z)=\log\sum_k e^{z_k}$, uma família exponencial cujos parâmetros naturais são os logits. Pela propriedade dos momentos, sua média é $\nabla A(\mathbf z)=\mathrm{softmax}(\mathbf z)=\mathbb{E}[\mathbf y]$. Sua log-verossimilhança negativa é automaticamente convexa em $\mathbf z$ e, pela :eqref:`eq_mdl-glm-gradient`, seu gradiente é simplesmente $\mathrm{softmax}(\mathbf z)-\mathbf y$.

<!--en:85ae35e7-->
Os três argumentos chegam à mesma função, mas cada um ilumina uma faceta distinta dela: escolhas ruidosas fornecem um amostrador exato, a distribuição de Boltzmann explica o escalonamento por temperatura, e a família exponencial nos entrega uma perda convexa e seu gradiente imediato.

<!--en:878705db-->
## Distribuições a Priori Conjugadas

<!--en:7099f5dc-->
A máxima verossimilhança comprime 9 caras em 13 lançamentos em um único número, $9/13$. Uma estimativa pontual isolada não nos diz quanta confiança depositar nela: 9 caras em 13 lançamentos e 900 caras em 1300 lançamentos produzem exatamente a mesma razão. Representar nosso conhecimento como uma distribuição de probabilidade sobre o viés da moeda captura diretamente essa incerteza e, idealmente, deve absorver cada novo lançamento por meio de uma atualização simples, sem recomeçar do zero.

<!--en:2451d40c-->
Daqui em diante, tratamos o próprio viés como uma quantidade aleatória desconhecida e o denotamos por $\theta$, alinhando-nos à notação das próximas seções. Uma distribuição sobre $\theta$ antes de observar os dados é uma distribuição a priori. A regra de Bayes multiplica a distribuição a priori pela verossimilhança e normaliza o resultado, $p(\theta\mid x)\propto p(\theta)\,P(x\mid\theta)$, produzindo a distribuição a posteriori. Uma distribuição a priori é *conjugada* a uma verossimilhança quando a distribuição a posteriori pertence exatamente à mesma família da distribuição a priori, de modo que observar dados apenas atualiza seus parâmetros.

<!--en:f8b6497e-->
### A Distribuição a Priori Beta para uma Moeda

<!--en:9fe2b8c2-->
Uma distribuição a priori sobre o viés de uma moeda precisa ser uma densidade com suporte em $[0,1]$. Vista como função de $\theta$, a verossimilhança de $x$ caras em $n$ lançamentos é $\theta^x(1-\theta)^{n-x}$, de modo que uma distribuição a priori com a mesma forma algébrica combina-se com ela simplesmente somando expoentes. Sua constante normalizadora utiliza a função Gama $\Gamma(z)=\int_0^\infty t^{z-1}e^{-t}\,dt$ da :numref:`sec_mdl-distributions`, que generaliza o fatorial via $\Gamma(z+1)=z\,\Gamma(z)$ e $\Gamma(n+1)=n!$. A distribuição *Beta* com parâmetros $a,b>0$ tem densidade

<!--en:633edf0f-->
em que o normalizador $B(a,b)=\int_0^1\theta^{a-1}(1-\theta)^{b-1}d\theta$ vale $\Gamma(a)\Gamma(b)/\Gamma(a+b)$. A média decorre sem esforço desse normalizador, já que multiplicar a densidade por $\theta$ apenas incrementa $a$ em uma unidade:

<!--en:0c227b31-->
em que usamos $\Gamma(a+1)=a\,\Gamma(a)$ e $\Gamma(a+b+1)=(a+b)\Gamma(a+b)$ para cancelar os fatores Gama. Aplicar o mesmo truque duas vezes fornece a variância; escrevendo $m=a/(a+b)$ para a média,

<!--en:73a35dad-->
Valores maiores de $a+b$ concentram mais fortemente a densidade em torno de sua média, enquanto $a=b=1$ produz a densidade uniforme plana em $[0,1]$.

<!--en:828727da-->
Suponha agora que observemos $x$ caras em $n$ lançamentos. Multiplicar a densidade a priori pela verossimilhança soma diretamente os expoentes,

<!--en:9d60fd08-->
que, uma vez normalizada, volta a ser uma densidade Beta com parâmetros deslocados pelas contagens observadas:

<!--en:800066a4-->
Essa atualização tem uma interpretação limpa por *pseudocontagens*: $a$ e $b$ atuam como contagens a priori de caras e coroas, e observar $x$ caras e $n-x$ coroas simplesmente as soma ao placar. A média a posteriori,

<!--en:c43bdeb0-->
é a fração de caras após incorporar essas pseudocontagens. Ela situa-se entre a média a priori $a/(a+b)$ e a estimativa de máxima verossimilhança $x/n$, convergindo para $x/n$ conforme $n$ cresce.

<!--en:6718f61f-->
Atenção a uma distinção sutil: quantos lançamentos a distribuição a priori vale depende de qual resumo você calcula. Quando ambos os parâmetros a posteriori excedem $1$, a moda a posteriori vale $(a+x-1)/(a+b+n-2)$, de modo que a distribuição a priori contribui com $a-1$ caras e $b-1$ coroas para a moda. Para fixar a convenção de uma vez por todas: *$a$ e $b$ são as pseudocontagens da média a posteriori, ao passo que $a-1$ e $b-1$ são as da moda a posteriori*. Sob a distribuição a priori uniforme $\mathrm{Beta}(1,1)$, a média inclui uma cara imaginária e uma coroa imaginária, enquanto a moda não inclui nenhuma.

<!--en:0e08e91e-->
Voltando à moeda deste capítulo sob a distribuição a priori uniforme, 9 caras em 13 lançamentos atualizam $\mathrm{Beta}(1,1)$ para $\mathrm{Beta}(10,5)$. Sua média a posteriori é $10/15=2/3$, uma fórmula clássica conhecida como *regra de sucessão de Laplace*, $(x+1)/(n+2)$ :cite:`Laplace.1814`. Sua moda $9/13$ coincide com a estimativa de máxima verossimilhança, e seu desvio padrão é $\sqrt{(2/3)(1/3)/16}\approx0.118$.

<!--en:4eab466e-->
Se, em vez disso, observarmos 90 caras em 130 lançamentos, a distribuição a posteriori estreita-se para $\mathrm{Beta}(91,41)$, com média $0.689$ e desvio padrão $0.040$. Coletar dez vezes mais lançamentos reduz o desvio padrão por um fator de $2.9\approx\sqrt{133/16}$: a incerteza a posteriori diminui à taxa $1/\sqrt n$, o mesmo escalonamento que veremos para erros padrão na :numref:`sec_mdl-statistics`.

<!--en:d17a6c8c-->
Que probabilidade devemos atribuir a sair cara no próximo lançamento? Dado $\theta$, essa probabilidade vale $\theta$; tomar a média sobre nossas crenças a posteriori fornece $P(\text{heads}\mid x)=\int_0^1\theta\,p(\theta\mid x)\,d\theta=\mathbb{E}[\theta\mid x]$. Para a nossa moeda, essa probabilidade preditiva vale $2/3$: a regra de Laplace fornece diretamente a probabilidade da próxima cara.

<!--en:9b62746d-->
A conjugação nos poupou de calcular a integral normalizadora na regra de Bayes. E se a nossa distribuição a priori não for conjugada? Em uma dimensão, basta avaliar o produto entre a densidade a priori e a verossimilhança sobre uma grade fina de valores de $\theta$ e normalizar a soma. Considere uma distribuição a priori gaussiana sobre o parâmetro natural, $\eta\sim\mathcal N(0,1)$, o mesmo tipo de distribuição a priori que a :numref:`sec_mdl-bayesian-computation` impõe aos pesos da regressão logística. Ela expressa a crença de que a moeda provavelmente está próxima de ser justa e não é conjugada à verossimilhança de Bernoulli: por mudança de variáveis, sua densidade em $\theta$ é $\phi(\eta)/\bigl(\theta(1-\theta)\bigr)$, em que $\phi$ é a densidade gaussiana padrão, o que não constitui uma densidade Beta. Calculemos a distribuição a posteriori sob ambas as distribuições a priori na mesma grade e comparemos seus resumos.

<!--en:4c3d0be0-->
Sob a distribuição a priori uniforme, a grade recupera os momentos exatos de $\mathrm{Beta}(10,5)$: média $0.667$, desvio padrão $0.118$ e moda $9/13\approx0.692$. Impor uma distribuição a priori gaussiana sobre a log-chance puxa a distribuição a posteriori para mais perto de uma moeda justa, reduzindo a média para $0.644$, a moda para $0.665$ e o desvio padrão ligeiramente para $0.111$. Uma grade lida com a distribuição a priori não conjugada com a mesma facilidade que com a conjugada, mas apenas porque $\theta$ é escalar; a :numref:`sec_mdl-bayesian-computation` desenvolve métodos que escalam para vetores de parâmetros em alta dimensão. A :numref:`fig_mdl-prob-beta-posterior` visualiza como a distribuição a posteriori Beta se estreita conforme os lançamentos se acumulam.

<!--en:cddbce70-->
![Atualização bayesiana do viés $\theta$ de uma moeda. Esquerda: a distribuição a priori uniforme $\mathrm{Beta}(1,1)$. Centro: a distribuição a posteriori $\mathrm{Beta}(10,5)$ após 9 caras em 13 lançamentos de uma moeda com viés verdadeiro $\theta^\ast=0.7$ (tracejado), com média $2/3$ e desvio padrão $0.12$. Direita: a distribuição a posteriori $\mathrm{Beta}(91,41)$ após 130 lançamentos, com desvio padrão $0.04$. Cada atualização soma caras e coroas observadas às pseudocontagens, e a largura a posteriori encolhe como $1/\sqrt{n}$.](../img/mdl-prob-beta-posterior.svg)

<!--en:3809838a-->
### Conjugação para Toda Família Exponencial

<!--en:82c4ff89-->
À primeira vista, a atualização Beta parece uma feliz coincidência algébrica. Na verdade, trata-se de uma propriedade universal das famílias exponenciais: toda família exponencial admite uma distribuição a priori conjugada, e atualizá-la resume-se sempre a somar as estatísticas suficientes.

<!--en:5e3c2112-->
**Proposição (distribuição a priori conjugada).** *Considere uma verossimilhança :eqref:`eq_mdl-exp_family` e a distribuição a priori sobre seus parâmetros naturais*

<!--en:1dd6cab9-->
*em que $\boldsymbol\nu\in\mathbb R^d$ e $\kappa\in\mathbb R$ são escolhidos de modo que a densidade seja normalizável. Após $n$ observações independentes $\mathbf x_1,\dots,\mathbf x_n$, a distribuição a posteriori conserva exatamente a mesma forma, com $\boldsymbol\nu$ atualizado para $\boldsymbol\nu+\sum_i T(\mathbf x_i)$ e $\kappa$ atualizado para $\kappa+n$.*

<!--en:8873285a-->
**Demonstração.** Descartando fatores que não dependem de $\boldsymbol\eta$, a verossimilhança contribui com $\exp\bigl(\boldsymbol\eta^\top\sum_i T(\mathbf x_i)-nA(\boldsymbol\eta)\bigr)$. Multiplicá-la pela densidade a priori combina os expoentes em uma única linha:

<!--en:0c68e38d-->
Normalizar esse produto fornece a distribuição a posteriori, que pertence portanto à mesma família com os parâmetros atualizados $\boldsymbol\nu+\sum_i T(\mathbf x_i)$ e $\kappa+n$. $\blacksquare$

<!--en:7092ed76-->
Os parâmetros $\boldsymbol\nu$ e $\kappa$ da distribuição a priori, chamados *hiperparâmetros*, comportam-se como *pseudodados*: $\boldsymbol\nu$ atua como uma soma a priori de estatísticas suficientes e $\kappa$ como um tamanho amostral a priori :cite:`Bishop.2006`. Para a moeda de Bernoulli, essa distribuição a priori é escrita em função do logit $\eta=\log\frac{\theta}{1-\theta}$; mudar de variável de $\eta$ para $\theta$ a transforma em $\mathrm{Beta}(\nu,\kappa-\nu)$, e a atualização geral $\nu\to\nu+x$, $\kappa\to\kappa+n$ reproduz a atualização Beta $a\to a+x$, $b\to b+n-x$. O Exercício :exref:`ex_mdl-distributions-conjugate-recipe` desenvolve essa mudança de variáveis, incluindo seu jacobiano.

<!--en:043d51e3-->
### Gama–Poisson e Dirichlet–Multinomial

<!--en:7b679fb7-->
Outros dois pares conjugados amplamente usados seguem o mesmo padrão, um para taxas de eventos e outro para probabilidades categóricas sobre palavras ou classes. Vista como função da taxa $\lambda$, a verossimilhança de $n$ contagens de Poisson $x_1,\dots,x_n$ é proporcional a $\lambda^{\sum_i x_i}e^{-n\lambda}$. A distribuição a priori conjugada correspondente é a distribuição *Gama* com forma $a>0$ e taxa $b>0$, cuja densidade é $\mathrm{Gamma}(\lambda\mid a,b)=\frac{b^a}{\Gamma(a)}\lambda^{a-1}e^{-b\lambda}$ para $\lambda>0$ (com média $a/b$). Multiplicar a densidade a priori pela verossimilhança produz a distribuição a posteriori $\mathrm{Gamma}\bigl(a+\sum_i x_i,\ b+n\bigr)$, de modo que a distribuição a priori codifica $a$ eventos imaginários distribuídos ao longo de $b$ períodos imaginários de tempo. O Exercício :exref:`ex_mdl-distributions-conjugate-recipe` deduz esse par diretamente da proposição geral.

<!--en:ef9a8d64-->
Para generalizar a distribuição a priori Beta de dois resultados para $K$ categorias, usamos a distribuição de *Dirichlet*, uma densidade sobre vetores de probabilidade $\mathbf p$ com $p_k\ge0$ e $\sum_k p_k=1$. Com parâmetros de concentração $a_k>0$, sua densidade é

<!--en:fa121c8f-->
que tem média $\mathbb{E}[p_k]=a_k/\sum_j a_j$ e reduz-se à distribuição Beta quando $K=2$. Observar contagens por categoria $x_1,\dots,x_K$ fornece uma verossimilhança proporcional a $\prod_k p_k^{x_k}$, de modo que a distribuição a posteriori é $\mathrm{Dir}(\mathbf a+\mathbf x)$: a contagem observada de cada categoria é somada à sua pseudocontagem.

<!--en:6281e28b-->
Para ver por que isso importa na prática, suponha que um vocabulário de três palavras produza as contagens $(3,0,1)$. A estimativa de máxima verossimilhança $(0.75,0,0.25)$ atribui probabilidade zero à segunda palavra não observada, o que faria qualquer documento futuro contendo essa palavra parecer impossível. Colocar uma distribuição a priori uniforme $\mathrm{Dir}(1,1,1)$ sobre $\mathbf p$ produz a distribuição a posteriori $\mathrm{Dir}(4,1,2)$, cuja média é $(4/7,1/7,2/7)\approx(0.571,0.143,0.286)$. Somar um a cada contagem antes de normalizar, técnica conhecida como *suavização soma-um* (add-one smoothing), é simplesmente a média a posteriori sob essa distribuição a priori de Dirichlet; o classificador naive Bayes na :numref:`sec_mdl-naive_bayes` utiliza o caso de duas classes.

<!--en:a3d30cc9-->
Distribuições a posteriori em forma fechada são a exceção, e não a regra: fora dos pares conjugados, a inferência bayesiana exige aproximação numérica (:numref:`sec_mdl-bayesian-computation`). Antes de enfrentar isso, porém, precisamos responder a uma pergunta mais básica sobre estimativas pontuais. De 13 lançamentos obtivemos $9/13$, um único número sem barra de erro: quão distante $9/13$ pode estar do viés verdadeiro, e uma moeda com 11 caras em 13 lançamentos difere de fato de outra com 9? A :numref:`sec_mdl-statistics` aborda essas questões.

<!--en:30ac03ff-->
## Resumo

<!--en:9552448f-->
Quase todas as distribuições de nosso catálogo compartilham a forma da família exponencial $h(\mathbf x)\exp(\boldsymbol\eta^\top T(\mathbf x)-A(\boldsymbol\eta))$, na qual dados e parâmetros interagem unicamente por meio do produto interno $\boldsymbol\eta^\top T(\mathbf x)$, e maximizar a entropia sob médias fixas de estatísticas produz exatamente essa forma. Diferenciar a função log-partição $A$ gera momentos: $\nabla A$ é a média de $T$ e $\nabla^2 A$ é sua covariância, o que demonstra de imediato que $A$ é convexa. Consequentemente, a máxima verossimilhança é um problema de otimização convexa que iguala as estatísticas suficientes esperadas no modelo às suas médias amostrais, admitindo solução finita sempre que essa média amostral for atingível. Combinar uma família exponencial com sua ligação canônica produz um modelo linear generalizado cujo gradiente é sempre entrada multiplicada por previsão menos observação, unificando as regressões linear, logística, softmax e de Poisson, além de explicar por que ligações não canônicas como o probit comportam-se de forma diferente. O softmax emerge como o mapeamento de média da família categórica (bem como a partir do ruído de Gumbel e da distribuição de Boltzmann). Por fim, toda família exponencial admite uma distribuição a priori conjugada atualizada simplesmente somando estatísticas suficientes; para uma moeda, $\mathrm{Beta}(a,b)$ contribui com pseudocontagens $a$ e $b$ para a média a posteriori e $a-1$ e $b-1$ para a moda.

<!--en:2294243a-->
## Exercícios

<!--en:a1640575-->
1. **Corridas exponenciais.** Sejam $X_1,\dots,X_m$ independentes com
   $X_i\sim\mathrm{Exp}(\lambda_i)$, por exemplo os tempos de espera até o próximo
   evento em $m$ fluxos independentes de eventos.
    1. Mostre que $\min_i X_i\sim\mathrm{Exp}\bigl(\sum_i\lambda_i\bigr)$.
    1. Mostre que o fluxo de ordem $j$ dispara primeiro com probabilidade
       $P\bigl(X_j=\min_i X_i\bigr)=\lambda_j/\sum_i\lambda_i$.
    1. Sejam $V_1,\dots,V_K$ variáveis independentes $\mathrm{Exp}(1)$ e seja
       $\mathbf z\in\mathbb R^K$ um vetor de logits. Use o item (b) para mostrar que
       $\operatorname{argmax}_k\,(z_k-\log V_k)$ distribui-se segundo
       as probabilidades softmax :eqref:`eq_mdl-exp_family_softmax`. Como
       $-\log V_k$ segue a distribuição padrão de Gumbel, essa é uma segunda
       demonstração de que o ruído de Gumbel produz o softmax.
   :exlabel:`ex_mdl-distributions-exponential-races`

<!--en:7dcf7bc5-->
1. **Entropia máxima nos inteiros.** Considere distribuições
   $(p_0,p_1,p_2,\dots)$ em $\{0,1,2,\dots\}$ com média fixa $m>0$.
    1. Maximize a entropia de Shannon $H[p]=-\sum_k p_k\log p_k$ sujeita a
       $\sum_k p_k=1$ e $\sum_k k\,p_k=m$, usando multiplicadores de Lagrange
       (:numref:`subsec_mdl-lagrange-multipliers`). Mostre que o ponto estacionário
       é uma distribuição geométrica $p_k=(1-r)\,r^k$, e expresse $r$
       em função de $m$.
    1. Repita a dedução para a entropia relativa a $h(k)=1/k!$,
       $H_h[p]=-\sum_k p_k\log\bigl(p_k/h(k)\bigr)$, e mostre que o
       ponto estacionário é $\mathrm{Poisson}(m)$.
    1. Em $m=4$, calcule numericamente a entropia de Shannon de ambas as distribuições.
       Qual delas é maior, e por que precisa ser assim? Compare
       $P(X\ge15)$ sob as duas distribuições. Que hipótese sobre contagens grandes
       a escolha da medida base codifica?
    1. Um ponto estacionário de um lagrangiano não precisa ser um máximo. Use a
       proposição da entropia máxima para demonstrar que as duas distribuições dos itens
       (a) e (b) são os maximizadores globais, exibindo cada uma como membro
       de uma família exponencial cuja média vale $m$.
   :exlabel:`ex_mdl-distributions-max-entropy-integers`

<!--en:e793a596-->
1. **Momentos a partir da log-partição.** A propriedade dos momentos
   :eqref:`eq_mdl-exp_family_moment` e sua forma de segunda ordem
   $\nabla^2A=\textrm{Cov}(T)$ transformam cálculos de momentos em
   diferenciação.
    1. Para a distribuição de Poisson, $A(\eta)=e^\eta$. Deduza a média e a variância
       a partir de $A$. Qual propriedade da função $A$ as torna iguais?
    1. Para a gaussiana, os parâmetros naturais são $\eta_1=\mu/\sigma^2$
       e $\eta_2=-1/(2\sigma^2)$. Mostre que
       $A=-\eta_1^2/(4\eta_2)-\frac12\log(-2\eta_2)$ e diferencie essa expressão para
       recuperar $\mathbb{E}[x]$, $\mathbb{E}[x^2]$, $\textrm{Var}(x)$ e
       $\textrm{Cov}(x,x^2)$.
    1. A distribuição de Laplace com locação fixa $\mu$ e escala $b$ tem
       estatística suficiente $T(x)=|x-\mu|$. Escreva-a na forma da
       :eqref:`eq_mdl-exp_family` e use $A$ para calcular
       $\mathbb{E}\,|x-\mu|$ e $\textrm{Var}|x-\mu|$. Confira o resultado
       contra a variância de Laplace $2b^2$.
    1. Para $n$ observações gaussianas, escreva as duas equações de casamento de momentos
       $\nabla A(\hat{\boldsymbol\eta})=\bar T$ e resolva-as para
       $\hat\mu$ e $\hat\sigma^2$. O que acontece quando $n=1$? Relacione sua
       resposta à condição de $\bar T$ ser uma média atingível.
   :exlabel:`ex_mdl-distributions-log-partition-moments`

<!--en:b67b2ede-->
1. [code] **Probit e logit.** Para duas classes com diferença de escores
   $m=z_1-z_2$, o modelo logit fornece $P(y=1)=\operatorname{sigmoid}(m)$ e
   o modelo probit com escala de ruído $s$ fornece
   $P(y=1)=\Phi\bigl(m/(\sqrt2\,s)\bigr)$.
    1. Mostre que a diferença entre duas variáveis padrão de Gumbel independentes
       tem CDF $\operatorname{sigmoid}(x)$. A distribuição padrão de Gumbel
       tem variância $\pi^2/6$. Encontre a escala $c$ para a qual a
       distribuição com CDF $\operatorname{sigmoid}(cx)$ tem variância 1,
       tal como a gaussiana padrão.
    1. Encontre numericamente a escala $c$ que minimiza
       $\max_x|\operatorname{sigmoid}(cx)-\Phi(x)|$, bem como o valor desse
       máximo. Por que essa escala é menor do que a do item (a)?
    1. Um exemplo da classe 2 encontra-se do lado errado da fronteira de decisão,
       com $m>0$. Mostre que sua log-verossimilhança negativa
       $-\log\operatorname{sigmoid}(-m)$ sob o modelo logit fica entre
       $m$ e $m+e^{-m}$, e que sua derivada em relação a $m$ é
       menor que 1. Use as cotas
       $\frac{x}{1+x^2}\,\phi(x)\le1-\Phi(x)\le\frac{\phi(x)}{x}$ para $x>0$ a fim de
       mostrar que sua log-verossimilhança negativa
       $-\log\Phi\bigl(-m/(\sqrt2\,s)\bigr)$ sob o modelo probit cresce como
       $m^2/(4s^2)$, e que sua derivada cresce linearmente com $m$.
    1. Sorteie 100 entradas $x\sim\mathcal N(1,1)$ da classe 1 e 100 entradas
       $x\sim\mathcal N(-1,1)$ da classe 2, e defina $m=wx+b$. Ajuste $(w,b)$ por
       máxima verossimilhança sob ambos os modelos. Em seguida, adicione três exemplos em
       $x=6$ rotulados como classe 2 e ajuste novamente. Para cada modelo, calcule a
       razão entre a inclinação $w$ com esses exemplos incorretamente rotulados e a inclinação
       sem eles, explicando a diferença entre os modelos a partir do item (c).
       Calcule $\log\Phi$ usando uma rotina numericamente estável como
       `scipy.special.log_ndtr`.
   :exlabel:`ex_mdl-distributions-probit-logit`

<!--en:51ae1622-->
1. **Família categórica minimal.** ● Codifique um resultado categórico como um vetor
   one-hot $\mathbf x\in\{0,1\}^K$ com probabilidades de classe
   $\mathbf p=\mathrm{softmax}(\mathbf z)$, escrito como uma família exponencial
   com $T(\mathbf x)=\mathbf x$, parâmetros naturais $\mathbf z$ e
   $A(\mathbf z)=\log\sum_ke^{z_k}$.
    1. Calcule $\nabla^2 A(\mathbf z)$ e mostre que ele coincide com a
       covariância $\operatorname{diag}(\mathbf p)-\mathbf p\mathbf p^\top$
       do vetor one-hot $\mathbf x$. Todo vetor one-hot satisfaz
       $\mathbf x\mathbf x^\top=\operatorname{diag}(\mathbf x)$. Mostre que
       $\nabla^2A(\mathbf z)\,\mathbf 1=\mathbf 0$ e que o gradiente da
       log-verossimilhança negativa de um conjunto de dados é ortogonal a $\mathbf 1$
       em todo $\mathbf z$. A descida de gradiente com passo pequeno é executada sobre
       os logits a partir de um ponto inicial $\mathbf z_0$, e todas as classes
       ocorrem nos dados. Qual função de $\mathbf z$ a descida de gradiente
       nunca altera? De qual dos minimizadores ela portanto se
       aproxima?
    1. Fixe $z_K=0$. Isso produz uma representação minimal com
       $\boldsymbol\eta=(z_1,\dots,z_{K-1})$ e
       $T(\mathbf x)=(x_1,\dots,x_{K-1})$. Mostre que $\nabla^2A(\boldsymbol\eta)$
       é definida positiva sempre que todo $p_k>0$. Dadas contagens de classe
       $n_1,\dots,n_K$, resolva a condição de casamento de momentos
       $\nabla A(\hat{\boldsymbol\eta})=\bar T$ para a estimativa de máxima verossimilhança
       $\hat{\boldsymbol\eta}$. O que acontece quando alguma classe tem $n_k=0$?
   :exlabel:`ex_mdl-distributions-minimal-categorical`

<!--en:194c095c-->
1. [code] **Regressão de Poisson.** ● Um modelo linear generalizado para contagens
   torna o parâmetro natural de uma distribuição de Poisson uma função afim das
   características: $y_i\mid\mathbf x_i\sim\mathrm{Poisson}(e^{\eta_i})$ com
   $\eta_i=\mathbf w^\top\mathbf x_i+b$.
    1. Use a log-verossimilhança negativa :eqref:`eq_mdl-exp_family_nll` para
       escrever a perda como função de $(\mathbf w,b)$, e calcule seu
       gradiente e sua hessiana. Mostre que a perda é convexa. Quais equações
       um gradiente nulo impõe às médias ajustadas
       $\hat m_i=e^{\hat\eta_i}$?
    1. Gere $n=1000$ exemplos com $\mathbf x_i\sim\mathcal N(\mathbf 0,\mathbf I_2)$,
       $\mathbf w=(-0.3,1.0)$ e $b=0.5$. Partindo de zero, ajuste
       $\mathbf u=(\mathbf w,b)$ pelo método de Newton, que repete
       o passo $\mathbf u\leftarrow\mathbf u-\bigl(\nabla^2L(\mathbf u)\bigr)^{-1}\nabla L(\mathbf u)$
       para a perda $L$, e confira as equações do item (a) na solução obtida.
    1. Multiplique cada taxa por uma variável independente $g_i\sim\mathrm{Gamma}(1,1)$,
       que tem média $1$, de modo que as contagens se tornem sobredispersas enquanto suas
       médias condicionais permanecem $e^{\eta_i}$. Ajuste o modelo de Poisson a $200$
       conjuntos de dados desse tipo e a $200$ conjuntos de dados sem o multiplicador. Compare
       a média e o desvio padrão das estimativas ao longo dos conjuntos de dados.
       Explique o comportamento da média a partir das equações do item (a).
   :exlabel:`ex_mdl-distributions-poisson-regression`

<!--en:a682c82f-->
1. **Distribuições a priori conjugadas a partir dos parâmetros naturais.** ● Para um parâmetro natural
   escalar $\eta$, a distribuição a priori conjugada
   :eqref:`eq_mdl-exp_family_conjugate` escreve-se
   $p(\eta)\propto\exp\bigl(\nu\,\eta-\kappa\,A(\eta)\bigr)$, e $n$
   observações a atualizam por $\nu\to\nu+\sum_i T(x_i)$ e
   $\kappa\to\kappa+n$.
    1. Para a distribuição de Poisson, $\eta=\log\lambda$ e $A(\eta)=e^\eta$. Faça a mudança
       de variáveis de $\eta$ para $\lambda$, incluindo o jacobiano, e mostre
       que a distribuição a priori sobre $\lambda$ é uma distribuição Gama. Identifique sua forma
       e sua taxa, e verifique que a atualização reproduz a distribuição a posteriori Gama
       da :numref:`subsec_mdl-other-conjugate-pairs`.
    1. Para a distribuição de Bernoulli, $\eta=\log\frac{\theta}{1-\theta}$ e
       $A(\eta)=\log(1+e^\eta)$. Mostre que a distribuição a priori sobre $\theta$ é
       $\mathrm{Beta}(\nu,\kappa-\nu)$ e encontre os valores de $(\nu,\kappa)$
       para os quais ela é normalizável.
    1. Tome a distribuição a priori uniforme sobre o logit, $\nu=\kappa=0$. Que densidade sobre
       $\theta$ ela induz, e essa densidade é normalizável? Após $x$
       caras em $n$ lançamentos, quando a distribuição a posteriori é normalizável, e qual é
       sua média? Compare-a com a média da distribuição a posteriori
       :eqref:`eq_mdl-beta_posterior` sob a distribuição a priori uniforme
       $\mathrm{Beta}(1,1)$ em $\theta$. O que essa comparação revela sobre
       a expressão “uma distribuição a priori uniforme”?
   :exlabel:`ex_mdl-distributions-conjugate-recipe`

<!--en:2a77e68d-->
[Discussões](https://d2l.discourse.group/t/36862)

<!--en:c3ce7f3d-->
A Família Exponencial: Estatísticas Suficientes, Cumulantes, Entropia Máxima e Conjugação<br>**forma canônica $h(\mathbf{x})\exp(\boldsymbol{\eta}^\top T(\mathbf{x}) - A(\boldsymbol{\eta}))$ · entropia máxima · $\nabla A = \mathbb{E}[T]$ e $\nabla^2 A = \mathrm{Cov}(T)$ · GLMs · origens do softmax · distribuições a priori conjugadas**

<!--en:75ed21f2-->
::: {.slide title="Quatro Regressões, Quatro Perdas, Um Só Gradiente"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:07628c5b-->
- **Uma regra universal de treinamento:** as regressões linear, logística, softmax e de Poisson compartilham exatamente a mesma fórmula de gradiente porque suas distribuições alvo pertencem à **família exponencial**.

<!--en:0a86fbf5-->
- **Quatro ganhos da forma canônica:** derivadas cumulantes ($\nabla A = \mathbb{E}[T]$, $\nabla^2 A = \mathrm{Cov}(T)$), MLE convexo por casamento de momentos, entropia máxima e distribuições a priori conjugadas aditivas.

<!--en:e5f2fc89-->
::: {.slide title="Reescrevendo a Distribuição de Bernoulli na Forma Exponencial"}

<!--en:734253f8-->
[Como Surgem a Log-Chance e a Softplus]{.kicker}

<!--en:803e3459-->
- **Parâmetro natural (logit):** $\eta = \log\frac{p}{1-p} \in \mathbb{R}$, invertido pela sigmoide logística $p = \mathrm{sigmoid}(\eta) = (1 + e^{-\eta})^{-1}$.

<!--en:4d7d6788-->
- **Log-partição (softplus):** $A(\eta) = -\log(1-p) = \log(1 + e^\eta)$ normaliza $P(X = x) = \exp(\eta x - A(\eta))$.

<!--en:c7a6e133-->
::: {.slide title="A Família Exponencial Canônica"}

<!--en:a89b98d4-->
[Definição Geral e Estatísticas Suficientes]{.kicker}

<!--en:63a52229-->
- **Quatro blocos construtivos:** medida base livre de parâmetros $h(\mathbf{x}) \ge 0$, estatística suficiente $T(\mathbf{x}) \in \mathbb{R}^d$, parâmetro natural $\boldsymbol{\eta} \in \mathbb{R}^d$ e normalizador log-partição $A(\boldsymbol{\eta}) = \log \int h(\mathbf{x})e^{\boldsymbol{\eta}^\top T(\mathbf{x})}\,d\mathbf{x}$.

<!--en:36fd2bb8-->
- **Por que $T(\mathbf{x})$ é suficiente:** ao longo de $n$ sorteios i.i.d., $\boldsymbol{\eta}$ interage com o conjunto de dados unicamente por meio da soma de dimensão fixa $\sum_{i=1}^n T(\mathbf{x}_i)$.

<!--en:b9c0432b-->
::: {.slide title="Catálogo de Membros da Família Exponencial"}

<!--en:fed34223-->
[Unificando Distribuições Discretas e Contínuas]{.kicker}

<!--en:cf9c1f3a-->
Cada linha abaixo escreve $p(\mathbf{x} \mid \boldsymbol{\eta}) = h(\mathbf{x})\exp(\boldsymbol{\eta}^\top T(\mathbf{x}) - A(\boldsymbol{\eta}))$:

<!--en:44cc99cc-->
| Distribuição | Medida base $h(\mathbf{x})$ | Estatística suficiente $T(\mathbf{x})$ | Parâmetro natural $\boldsymbol{\eta}$ | Log-partição $A(\boldsymbol{\eta})$ |

<!--en:6e12c38f-->
| **$\mathrm{Binomial}(n, p)$** ($n$ fixo) | $\binom{n}{x}$ | $x \in \{0, \dots, n\}$ | $\log\frac{p}{1-p}$ | $n\log(1 + e^\eta)$ |

<!--en:d6b14db7-->
| **$\mathrm{Categorical}(\mathbf{p})$** | $1$ | $\mathbf{y} \in \{0, 1\}^K$ one-hot | Logits $\mathbf{z} \in \mathbb{R}^K$ | $\log \sum_{k=1}^K e^{z_k}$ |

<!--en:2ae19f18-->
| **$\mathrm{Laplace}(\mu, b)$** ($\mu$ fixo) | $1$ | $\|x - \mu\|$ | $-1/b < 0$ | $\log(-2/\eta)$ |

<!--en:5bf456a9-->
::: {.slide title="O Que Fica Fora da Família Exponencial?"}

<!--en:dbc1f862-->
[Suporte Móvel e Não Convexidade de Caudas Pesadas]{.kicker}

<!--en:de238aa4-->
- **Suporte móvel ($\mathrm{Unif}(0, \theta)$):** como o suporte $[0, \theta]$ depende de $\theta$, o MLE é o extremo amostral $\hat{\theta}_{\mathrm{MLE}} = \max_i x_i$ em vez de uma média por casamento de momentos.

<!--en:bdb460e7-->
- **Caudas pesadas algébricas ($t_\nu(\mu)$ de Student):** o produto $\prod_{i=1}^n \bigl(1 + (x_i-\mu)^2/\nu\bigr)^{-(\nu+1)/2}$ não admite estatística suficiente de tamanho fixo (teorema de Pitman–Koopman–Darmois), tornando sua NLL **não convexa** com múltiplos mínimos locais.

<!--en:aaa0ffca-->
::: {.slide title="O Dado Viciado de Jaynes e a Entropia Máxima"}

<!--en:656a1723-->
[De Onde Vem a Forma Exponencial]{.kicker}

<!--en:8c2e5588-->
- **A entropia de Shannon** mede a surpresa média (em nats):
  $$H[p] = -\sum_{k=1}^K p_k \log p_k \quad (\text{fair die: } H = \log 6 \approx 1.792)$$

<!--en:aab796fa-->
- **O enigma de Jaynes:** um dado de 6 faces tem média $\mathbb{E}[k] = 4.5$ em vez de $3.5$. Colocar massa $1/2$ em $\{3, 6\}$ atinge média $4.5$, mas supõe impossíveis as faces $\{1, 2, 4, 5\}$ ($H = \log 2 \approx 0.693$).

<!--en:eb855354-->
- **Princípio da entropia máxima:** a distribuição menos comprometida compatível com $\mathbb{E}[k] = 4.5$ é a **inclinação exponencial**:
  $$p_k = \frac{e^{\eta k}}{\sum_{j=1}^6 e^{\eta j}}, \quad \eta \approx 0.371 \quad (H \approx 1.614)$$

<!--en:97aff252-->
::: {.slide title="Encontrando a Inclinação de Entropia Máxima por Bisseção"}

<!--en:5edd62b5-->
[Monotonicidade da Estatística Média]{.kicker}

<!--en:bbd439f7-->
A média do lançamento $\sum_k k\,p_k(\eta)$ cresce estritamente com $\eta$ (derivada $\mathrm{Var}_\eta(k) > 0$), de modo que 50 passos de bisseção encontram $\eta \approx 0.371$:

<!--en:a21bdc60-->
**Sacrifício mínimo de entropia:** a inclinação exponencial abre mão de apenas $\log 6 - 1.614 \approx 0.18\text{ nats}$ de entropia para deslocar a média de $3.5$ para $4.5$, contra $1.10\text{ nats}$ perdidos pela distribuição de dois pontos em $\{3, 6\}$.

<!--en:ff20300f-->
::: {.slide title="Desigualdade de Gibbs: A Divergência KL É Não Negativa"}

<!--en:95148b1d-->
[Uma Reta Tangente Demonstra a Otimalidade Global]{.kicker}

<!--en:ad550695-->
- **Demonstração pela reta tangente ($\log u \le u - 1$):** substituir $u = p(\mathbf{x})/q(\mathbf{x})$ fornece $-D_{\mathrm{KL}}(q \| p) \le \sum_{q>0} q(\mathbf{x})\bigl(\frac{p(\mathbf{x})}{q(\mathbf{x})} - 1\bigr) = \sum_{q>0} p(\mathbf{x}) - 1 \le 0$.

<!--en:fe5c60d1-->
- **Unicidade:** a igualdade $\log u = u - 1$ vale apenas em $u = 1$, forçando $p(\mathbf{x}) = q(\mathbf{x})$ em toda parte.

<!--en:1d938266-->
::: {.slide title="O Teorema da Entropia Máxima e Seus Corolários"}

<!--en:0a73a7e9-->
[Por Que Toda Distribuição MaxEnt com Restrições de Momento Pertence à Família Exponencial]{.kicker}

<!--en:b1997ea0-->
Defina a entropia relativa à medida base $h(\mathbf{x})$ como $H_h[q] = -\sum_{\mathbf{x}} q(\mathbf{x})\log\frac{q(\mathbf{x})}{h(\mathbf{x})}$.

<!--en:12a9ed25-->
**Proposição (entropia máxima):** seja $p(\mathbf{x}) = h(\mathbf{x})\exp(\boldsymbol{\eta}^\top T(\mathbf{x}) - A(\boldsymbol{\eta}))$, e seja $q$ *qualquer* distribuição que coincida com suas estatísticas médias, $\mathbb{E}_q[T(\mathbf{x})] = \mathbb{E}_p[T(\mathbf{x})]$. Então:

<!--en:fda14fd8-->
- **Demonstração em duas linhas:** separe $\log\frac{q}{h} = \log\frac{q}{p} + \log\frac{p}{h}$. A primeira soma é $-D_{\mathrm{KL}}(q \| p) \le 0$. Como $\log\frac{p}{h} = \boldsymbol{\eta}^\top T(\mathbf{x}) - A(\boldsymbol{\eta})$ é linear em $T$, a segunda soma depende de $q$ apenas por meio de sua média restrita: $-\boldsymbol{\eta}^\top\mathbb{E}_q[T] + A(\boldsymbol{\eta}) = -\boldsymbol{\eta}^\top\mathbb{E}_p[T] + A(\boldsymbol{\eta}) = H_h[p]$. $\blacksquare$

<!--en:c635a798-->
- **Corolários célebres:**
  - **Sem restrição ($T \equiv 0$, $h \equiv 1$ em $K$ resultados):** distribuição uniforme ($H = \log K$).
  - **Média $\mu$ e variância $\sigma^2$ fixas em $\mathbb{R}$ ($T(x) = (x, x^2)$, $h \equiv 1$):** gaussiana $\mathcal{N}(\mu, \sigma^2)$.
  - **Média $m$ fixa em $\{0, 1, 2, \dots\}$ ($T(k) = k$):** $\mathrm{Poisson}(m)$ quando $h(k) = 1/k!$, ou $\mathrm{Geometric}$ quando $h(k) = 1$.

<!--en:4e96a6de-->
::: {.slide title="A Propriedade dos Momentos: Derivadas de A(η)"}

<!--en:41fb24d5-->
[Geração de Cumulantes e Convexidade]{.kicker}

<!--en:c1912d00-->
- **Geração de momentos por diferenciação:** diferenciar $A(\boldsymbol{\eta}) = \log \int h(\mathbf{x})e^{\boldsymbol{\eta}^\top T(\mathbf{x})}\,d\mathbf{x}$ uma vez produz a média de $T(\mathbf{x})$; diferenciar duas vezes produz sua matriz de covariância.

<!--en:c930c4ce-->
- **Convexidade universal:** como toda matriz de covariância é semidefinida positiva, $A(\boldsymbol{\eta})$ e a log-verossimilhança negativa são **sempre convexas** em $\boldsymbol{\eta}$.

<!--en:3b5cd594-->
::: {.slide title="Calculando Momentos via Diferenciação Automática"}

<!--en:53c763aa-->
[Verificação Analítica e por Autograd]{.kicker}

<!--en:cd4e1500-->
- **Bernoulli ($A(\eta) = \log(1 + e^\eta)$):** $A'(\eta) = \mathrm{sigmoid}(\eta) = p$ e $A''(\eta) = \mathrm{sigmoid}(\eta)(1 - \mathrm{sigmoid}(\eta)) = p(1 - p)$.

<!--en:77a2b94a-->
- **Poisson ($A(\eta) = e^\eta$ com $\eta = \log\lambda$):** como $e^\eta$ é sua própria derivada, $A'(\eta) = A''(\eta) = e^\eta = \lambda$, explicando em uma linha por que a média de Poisson é igual à sua variância.

<!--en:1e4d1412-->
::: {.slide title="Calculando Momentos via Diferenciação Automática (cont.)"}

<!--en:53c763aa-2-->
[Verificação Analítica e por Autograd]{.kicker}

<!--en:61ce9ed5-->
::: {.slide title="Máxima Verossimilhança como Casamento Convexo de Momentos"}

<!--en:27e361ad-->
[Otimização Global da Log-Verossimilhança]{.kicker}

<!--en:db81be44-->
- Para $n$ observações i.i.d. $\mathbf{x}_1, \dots, \mathbf{x}_n$, a log-verossimilhança negativa (NLL) é convexa em $\boldsymbol{\eta}$:
  $$\mathcal{L}(\boldsymbol{\eta}) = n\,A(\boldsymbol{\eta}) - \boldsymbol{\eta}^\top \sum_{i=1}^n T(\mathbf{x}_i) - \sum_{i=1}^n \log h(\mathbf{x}_i)$$

<!--en:c7596c75-->
- **Condição de otimalidade por casamento de momentos ($\nabla_{\boldsymbol{\eta}} \mathcal{L} = \mathbf{0}$):**
  $$\nabla A(\hat{\boldsymbol{\eta}}) = \bar{T} = \frac{1}{n}\sum_{i=1}^n T(\mathbf{x}_i)$$

<!--en:05776037-->
- **Moeda ($9/13$ caras):** $\mathrm{sigmoid}(\hat{\eta}) = \frac{9}{13} \implies \hat{\eta} = \log\frac{9}{4} \approx 0.811$. Em $\hat{\eta}$, a NLL média coincide com a entropia da moeda ajustada ($0.617\text{ nats/flip}$).

<!--en:01bf27d6-->
::: {.slide title="Divergência na Fronteira e Logits Redundantes"}

<!--en:51edc476-->
[Quando o Casamento de Momentos Não Tem Solução Finita ou Única]{.kicker}

<!--en:9b86decc-->
- **Médias de fronteira inatingíveis ($13/13$ caras):** como $\mathrm{sigmoid}(\eta) \in (0, 1)$ é aberto, $\bar{T} = 1$ não tem solução finita ($\hat{\eta} \to +\infty$, tal como na regressão logística linearmente separável sem decaimento de pesos).

<!--en:cd60726f-->
- **Logits não minimais do softmax:** como coordenadas one-hot somam $\mathbf{1}^\top \mathbf{y} = 1$, deslocar $\mathbf{z} \to \mathbf{z} + c\mathbf{1}$ não altera as probabilidades — propriedade explorada por `logsumexp` ($c = \max_k z_k$) para evitar overflow.

<!--en:a9728f43-->
::: {.slide title="Modelos Lineares Generalizados e Ligações Canônicas"}

<!--en:62f2d42e-->
[Por Que Toda Perda Padrão Tem Gradiente Entrada × (Previsão − Alvo)]{.kicker}

<!--en:f87ef7f3-->
- **Ligação canônica ($\boldsymbol{\eta} = \mathbf{W}^\top\mathbf{x}$):** a regra da cadeia por meio de $\nabla_{\boldsymbol{\eta}} A(\boldsymbol{\eta}) = \boldsymbol{\mu}(\mathbf{x})$ produz entrada multiplicada pelo erro de previsão para toda perda da família exponencial.

<!--en:7c5982ff-->
- **Quatro cabeças de GLM:** identidade $\eta$ (regressão linear), $\mathrm{sigmoid}(\eta)$ (logística), $\mathrm{softmax}(\boldsymbol{\eta})$ (multiclasse) e $e^\eta$ (regressão de contagens de Poisson).

<!--en:a589a4e3-->
::: {.slide title="Origens do Softmax: Utilidade Ruidosa e Gumbel-Max"}

<!--en:5ecb751d-->
[Teoria da Escolha Discreta e Amostragem Categórica Exata]{.kicker}

<!--en:c0eb245f-->
Suponha que um tomador de decisão escolha a classe com o maior escore perturbado por ruído $y = \operatorname{argmax}_{k \in \{1,\dots,K\}}(z_k + \epsilon_k)$:

<!--en:6ea75f09-->
- **Por que o ruído gaussiano ($\epsilon_k \sim \mathcal{N}(0, s^2)$) trava para $K > 2$:** o modelo **probit** $P(y=1) = \Phi\!\left(\frac{z_1 - z_2}{\sqrt{2}s}\right)$ exige uma integral numérica $(K-1)$-dimensional sem forma fechada já a partir de $K \ge 3$.

<!--en:76138d81-->
- **Proposição (ruído de Gumbel gera o softmax):** se $\epsilon_1, \dots, \epsilon_K$ são variáveis i.i.d. padrão de **Gumbel** com CDF $G(t) = \exp(-e^{-t})$, então $z_j + \epsilon_j$ tem CDF $\exp(-e^{z_j}e^{-t})$. Integrar sobre o escore vencedor $t = z_k + \epsilon_k$ com $S = \sum_{j=1}^K e^{z_j}$ e $v = e^{-t}$ fecha analiticamente:
  $$P\Bigl(\operatorname*{argmax}_j (z_j + \epsilon_j) = k\Bigr) = \int_{-\infty}^{\infty} e^{z_k}e^{-t}\exp(-Se^{-t})\,dt = e^{z_k}\int_0^{\infty} e^{-Sv}\,dv = \frac{e^{z_k}}{\sum_{j=1}^K e^{z_j}}$$

<!--en:1c51e145-->
- **Log-sum-exp como máximo suave:** o próprio escore vencedor satisfaz $\max_j(z_j + \epsilon_j) \sim \mathrm{Gumbel}(\log \sum_j e^{z_j})$, e seu gradiente em relação a $\mathbf{z}$ é o vetor softmax.

<!--en:8e1ea261-->
::: {.slide title="O Truque Gumbel-Max e Escalonamento por Temperatura"}

<!--en:57e1ad1c-->
[Três Visões Convergentes do Softmax]{.kicker}

<!--en:269a405a-->
- **1. Amostrador Gumbel-max:** como $\operatorname{argmax}_k(z_k + T\epsilon_k) = \operatorname{argmax}_k(z_k/T + \epsilon_k)$, somar ruído de Gumbel de escala $T > 0$ e tomar o argmax sorteia amostras exatas de $\mathrm{softmax}(\mathbf{z}/T)$.

<!--en:7e204b39-->
- **2. Física estatística (lei de Boltzmann):** à temperatura $T$ com energia de estado $E_k = -z_k$, o equilíbrio térmico atribui $p_k \propto e^{-E_k/T} = e^{z_k/T}$ (também a distribuição MaxEnt para logit esperado fixo $\sum_k p_k z_k$).

<!--en:9a5c56e1-->
- **3. Caudas probit vs. logit:** embora $|\mathrm{sigmoid}(1.7x) - \Phi(x)| < 0.01$, em um ponto discrepante com rótulo errado ($m \gg 0$) a perda logit cresce linearmente ($\sim m$), enquanto a perda probit cresce quadraticamente ($\sim m^2/4s^2$).

<!--en:12909654-->
::: {.slide title="O Truque Gumbel-Max e Escalonamento por Temperatura (cont.)"}

<!--en:57e1ad1c-2-->
[Três Visões Convergentes do Softmax]{.kicker}

<!--en:8d5ec2cc-->
Verificando o amostrador Gumbel-max em $\mathbf{z} = (2, 1, 0.1, -1)$ ao longo de $10^5$ tentativas em $T = 1$ e $T = 2$:

<!--en:2e0f165e-->
::: {.slide title="Atualização Bayesiana e a Distribuição a Priori Conjugada Beta"}

<!--en:b1539098-->
[De Estimativas Pontuais a Distribuições a Posteriori]{.kicker}

<!--en:17bd9033-->
- **Pseudocontagens aditivas:** os parâmetros a priori $(a, b)$ atuam como caras e coroas virtuais somadas diretamente às contagens observadas $(x, n-x)$.

<!--en:8399a6e0-->
- **Média vs. moda:** a média a posteriori $\frac{a+x}{a+b+n}$ usa pseudocontagens $(a, b)$ (fornecendo a regra de Laplace $\frac{x+1}{n+2} = \frac{2}{3}$ sob $\mathrm{Beta}(1,1)$), enquanto a moda $\frac{a+x-1}{a+b+n-2}$ usa $(a-1, b-1)$.

<!--en:c0f2cdd9-->
::: {.slide title="Contração a Posteriori e Distribuições a Priori Não Conjugadas em Grade"}

<!--en:fdd53a3b-->
[Atualização Analítica Beta vs. Integração Numérica 1D]{.kicker}

<!--en:d506b15b-->
- **Contração à taxa $1/\sqrt{n}$:** partindo de $\mathrm{Beta}(1, 1)$, $9/13$ caras geram $\mathrm{Beta}(10, 5)$ ($\mathrm{sd} \approx 0.118$); $90/130$ caras geram $\mathrm{Beta}(91, 41)$ ($\mathrm{sd} \approx 0.040$, menor por $\sqrt{133/16} \approx 2.9\times$).

<!--en:4d084765-->
- **Distribuição a priori não conjugada ($\eta \sim \mathcal{N}(0, 1)$ na log-chance):** por mudança de variáveis, $p(\theta) = \frac{\phi(\eta)}{\theta(1-\theta)}$ não é uma densidade Beta, mas em 1D uma grade fina normaliza $p(\theta)P(x\mid\theta)$ diretamente:

<!--en:7801c83b-->
::: {.slide title="Conjugação Universal e Suavização de Dirichlet"}

<!--en:2fbb70db-->
[Distribuições a Priori Gerais para a Família Exponencial]{.kicker}

<!--en:988f871a-->
**Proposição (distribuição a priori conjugada universal):** toda verossimilhança da família exponencial $p(\mathbf{x} \mid \boldsymbol{\eta}) = h(\mathbf{x})\exp(\boldsymbol{\eta}^\top T(\mathbf{x}) - A(\boldsymbol{\eta}))$ admite uma distribuição a priori conjugada parametrizada pela soma de pseudoestatísticas $\boldsymbol{\nu} \in \mathbb{R}^d$ e pelo pseudotamanho amostral $\kappa > 0$:

<!--en:8906cc36-->
| Par conjugado | Densidade a priori | Dados observados ($n$ sorteios) | Atualização a posteriori | Aplicação prática em ML |

<!--en:7f97e97a-->
| **Beta–Binomial** | $\mathrm{Beta}(\theta \mid a, b)$ | $x$ caras, $n - x$ coroas | $\mathrm{Beta}(a + x,\ b + n - x)$ | Acurácia binária e taxas de cliques A/B |

<!--en:fcf0ad5f-->
| **Gama–Poisson** | $\mathrm{Gamma}(\lambda \mid a, b)$ | Contagem total $\sum_{i=1}^n x_i$ | $\mathrm{Gamma}(a + \sum_i x_i,\ b + n)$ | Estimação de taxa de chegada ($a$ eventos em $b$ janelas) |

<!--en:3aae0783-->
| **Dirichlet–Multinomial** | $\mathrm{Dir}(\mathbf{p} \mid \mathbf{a}) \propto \prod_{k=1}^K p_k^{a_k - 1}$ | Vetor de contagens por classe $\mathbf{x}$ | $\mathrm{Dir}(\mathbf{a} + \mathbf{x})$ | **Suavização soma-um:** contagens $(3,0,1)$ com $\mathrm{Dir}(\mathbf{1}) \to$ média $(4/7, 1/7, 2/7) \ne 0$ |

<!--en:19d0e625-->
::: {.slide title="Teste de Conceitos: Cumulantes, GLMs e Conjugação"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:cad67d0d-->
Teste seu domínio da família exponencial em três problemas:

<!--en:f7aba96d-->
1. **Momentos a partir da log-partição:** a distribuição exponencial $\mathrm{Exp}(\lambda)$ tem $T(x) = x$, parâmetro natural $\eta = -\lambda < 0$ e $A(\eta) = -\log(-\eta)$. Calcule $A'(\eta)$ e $A''(\eta)$ para recuperar $\mathbb{E}[X]$ e $\mathrm{Var}(X)$.

<!--en:dc5fd1c0-->
2. **Passo de gradiente no GLM de Poisson:** um modelo de regressão de Poisson com ligação canônica ($\hat{\lambda} = e^\eta$ com $\eta = \mathbf{w}^\top\mathbf{x}$) prevê $\hat{\lambda} = 3$ para a entrada $\mathbf{x}$ e observa contagem $y = 5$. Qual é o gradiente da NLL em relação a $\eta$ e a $\mathbf{w}$?

<!--en:834924b9-->
3. **Suavização soma-um de Dirichlet:** um vocabulário de 4 palavras apresenta contagens observadas $\mathbf{x} = (5, 0, 1, 0)$ ($n = 6$). Qual é o vetor de probabilidades MLE em comparação com a média a posteriori sob uma distribuição a priori uniforme $\mathrm{Dir}(1, 1, 1, 1)$?

<!--en:557b98b6-->
**Respostas:**

<!--en:a54dffd4-->
1. $A'(\eta) = -\frac{1}{\eta} = \mathbf{\frac{1}{\lambda} = \mathbb{E}[X]}$, e $A''(\eta) = \frac{1}{\eta^2} = \mathbf{\frac{1}{\lambda^2} = \mathrm{Var}(X)}$.

<!--en:3dcfc7a4-->
2. Por $\nabla_\eta \mathcal{L} = \mu - T(y)$, o gradiente em relação a $\eta$ é **$3 - 5 = -2$**, e em relação a $\mathbf{w}$ é **$-2\mathbf{x}$** (logo, a descida de gradiente aumenta $\eta$ e empurra $\hat{\lambda}$ em direção a $5$).

<!--en:a3bdbeb2-->
3. $\hat{\mathbf{p}}_{\mathrm{MLE}} = (5/6, 0, 1/6, 0)$ atribui probabilidade zero às palavras não vistas. A distribuição a posteriori sob $\mathrm{Dir}(1,1,1,1)$ é $\mathrm{Dir}(6, 1, 2, 1)$, com média a posteriori **$(0.6, 0.1, 0.2, 0.1)$**.

<!--en:4f655948-->
::: {.slide title="Resumo: A Família Exponencial"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:0b8311d5-->
| Propriedade central | Formulação matemática | Resultado na moeda / referência | Relevância em aprendizado profundo |

<!--en:8b294cd7-->
| **Forma canônica** | $p(\mathbf{x}\mid\boldsymbol{\eta}) = h(\mathbf{x})\exp(\boldsymbol{\eta}^\top T(\mathbf{x}) - A(\boldsymbol{\eta}))$ | Bernoulli: $\eta = \log\frac{p}{1-p}$, $A(\eta) = \log(1+e^\eta)$ | Unifica Bernoulli, categórica, gaussiana e Poisson |

<!--en:316cb7d6-->
| **Estatísticas suficientes** | $\prod_{i=1}^n p(\mathbf{x}_i\mid\boldsymbol{\eta}) \propto \exp(\boldsymbol{\eta}^\top \sum_i T(\mathbf{x}_i) - nA(\boldsymbol{\eta}))$ | Total de caras $\sum_i x_i = 9$ retém toda a informação | Comprime conjuntos de dados arbitrários em somas de tamanho fixo |

<!--en:695d4855-->
| **Entropia máxima** | $H_h[q] = H_h[p] - D_{\mathrm{KL}}(q \| p) \le H_h[p]$ quando $\mathbb{E}_q[T]=\mathbb{E}_p[T]$ | Dado viciado ($\mathbb{E}=4.5$): inclinação $p_k \propto e^{0.371k}$ | Explica por que surgem gaussiana, Poisson e Boltzmann |

<!--en:388932f6-->
| **Derivadas cumulantes** | $\nabla A(\boldsymbol{\eta}) = \mathbb{E}[T(\mathbf{x})]$; $\nabla^2 A(\boldsymbol{\eta}) = \mathrm{Cov}(T(\mathbf{x})) \succeq \mathbf{0}$ | Poisson $A(\eta) = e^\eta \implies \text{mean} = \text{var} = \lambda$ | Demonstra que $A(\boldsymbol{\eta})$ e a NLL são globalmente convexas |

<!--en:ad1b747e-->
| **Casamento de momentos e GLMs** | $\nabla A(\hat{\boldsymbol{\eta}}) = \bar{T}$; $\nabla_{\mathbf{W}}\mathcal{L} = \mathbf{x}(\boldsymbol{\mu}(\mathbf{x}) - T(y))^\top$ | $\mathrm{sigmoid}(\hat{\eta}) = 9/13$; diverge se $\bar{T} \in \{0, 1\}$ | Gradiente universal na camada de saída entre perdas |

<!--en:6e7283ad-->
| **Softmax e conjugação** | $\operatorname{argmax}_k(z_k + T\epsilon_k) \sim \mathrm{softmax}(\mathbf{z}/T)$; $\boldsymbol{\nu} \to \boldsymbol{\nu}+\sum_i T_i$ | $\mathrm{Beta}(1,1) \to \mathrm{Beta}(10,5)$, média $2/3$ | Amostragem Gumbel-max, temperatura e suavização de Laplace |
