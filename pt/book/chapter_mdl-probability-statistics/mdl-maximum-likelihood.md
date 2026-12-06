<!--en:3644fdb1-->
# Máxima Verossimilhança

<!--en:e92cc6a3-->
Suponha que lancemos uma moeda treze vezes e observemos nove caras e quatro coroas. Qualquer pessoa estimaria a probabilidade de cara como $9/13\approx 0.69$. Contudo, duas perguntas naturais surgem de imediato: por que esse número específico, e o quanto devemos confiar nele? A moeda ainda poderia ser justa?

<!--en:c68c9c18-->
Um único princípio responde a ambas as perguntas: escolha os parâmetros sob os quais os dados observados são mais prováveis. Esse é o princípio da *máxima verossimilhança*, e ele fundamenta quase todas as funções de perda de treinamento neste livro. Para a moeda, ele retorna $9/13$. Para uma rede neural, ele transforma uma suposição sobre o ruído nos alvos na perda que minimizamos: o erro quadrático e a entropia cruzada, que capítulos anteriores adotaram porque funcionam bem, surgem ambos dessa forma. Notavelmente, a mesma perda também nos diz com que precisão os dados determinam os parâmetros. Quanto mais acentuadamente a perda se curva em torno de seu mínimo, menor é a barra de erro, e para nossa moeda essa curvatura nos dirá se treze lançamentos bastam para descartar uma moeda justa.

<!--en:cc540d0a-->
Anteriormente, a :numref:`sec_mdl-statistics` mediu o erro de estimadores dados em forma fechada, como uma média amostral ou uma proporção amostral. Aqui, o estimador é definido por um problema de otimização, e sua barra de erro sai diretamente da própria perda. Primeiro mostramos como as perdas padrão dos capítulos anteriores decorrem da máxima verossimilhança. Em seguida, passamos ao cerne da seção: quão precisa é a estimativa de máxima verossimilhança? Seu resultado principal — que o erro de estimação torna-se gaussiano à medida que a amostra cresce, com variância fixada pela curvatura da perda — é o ponto essencial a guardar. Por fim, observar três caras seguidas mostra o que dá errado quando os dados são escassos, e como uma crença a priori mantida antes de ver os dados se transforma em um regularizador. Modelos nos quais parte de cada observação permanece oculta vêm a seguir na :numref:`sec_mdl-latent-em-elbo`.

<!--en:41bbec26-->
## O Princípio da Máxima Verossimilhança

<!--en:00296956-->
Um modelo probabilístico atribui uma probabilidade a cada conjunto de dados que poderia ter gerado. Uma vez que os dados estão em mãos, invertemos esse ponto de vista: mantemos os dados observados fixos e perguntamos quão prováveis eles são sob cada configuração candidata dos parâmetros.

<!--en:08a25fd0-->
Seja $\boldsymbol{\theta}$ o vetor de parâmetros de um modelo e $X$ o conjunto de dados observado. A **verossimilhança** é a probabilidade dos dados observados (ou, para dados contínuos, sua densidade) vista como função dos parâmetros, $P(X\mid\boldsymbol{\theta})$. O **estimador de máxima verossimilhança** (MLE) — também chamado de estimativa de máxima verossimilhança em uma amostra fixa — é a configuração de parâmetros que maximiza essa função,

<!--en:87107ceb-->
Entre todos os parâmetros candidatos, o MLE é aquele sob o qual o que realmente observamos era mais provável. Observe que essa regra trata $\boldsymbol{\theta}$ como uma constante desconhecida, e não como uma variável aleatória: ela atribui probabilidades a conjuntos de dados, nunca a valores de parâmetros. Essa distinção será importante quando introduzirmos distribuições a priori na :numref:`subsec_mdl-map`.

<!--en:9de53f69-->
### A Moeda

<!--en:72271f94-->
Uma moeda viesada é o modelo mais simples no qual podemos desenvolver o princípio até o fim. Seu único parâmetro é a probabilidade $\theta$ de sair cara. Na :numref:`sec_mdl-distributions`, chamamos esse número de $p$; agora que ele é uma incógnita a ser estimada, escrevemos $\theta$. Como os lançamentos são independentes, suas probabilidades se multiplicam, de modo que uma sequência específica com $n_H$ caras e $n_T$ coroas tem probabilidade

<!--en:b9162c58-->
Vista como função de $\theta$, essa expressão é a verossimilhança. Para nossa sequência de treze lançamentos HHHTHTTHHHHHT, com $n_H=9$ caras e $n_T=4$ coroas, ela é $\theta^9(1-\theta)^4$. Uma moeda justa atribui a essa sequência probabilidade $2^{-13}\approx 1.2\times10^{-4}$, ao passo que uma moeda com $\theta=9/13$ lhe atribui $3.3\times10^{-4}$, cerca de $2.7$ vezes mais.

<!--en:e8a8035e-->
Para localizar o máximo, tomamos primeiro o logaritmo. Como o logaritmo é estritamente crescente, ele mantém inalterada a localização do máximo ao mesmo tempo em que transforma o produto em uma soma fácil de diferenciar. Igualar a derivada a zero fornece

<!--en:f845be7a-->
Os extremos $\theta=0$ e $\theta=1$ atribuem probabilidade zero a qualquer sequência que contenha tanto caras quanto coroas, de modo que o máximo deve estar no interior $(0,1)$, e esse ponto estacionário é de fato o maximizador global. Repetir o mesmo cálculo para a verossimilhança geral :eqref:`eq_mdl-coin-like` resulta em

<!--en:99261961-->
O MLE do viés de uma moeda é simplesmente a frequência observada de caras, exatamente como pede a intuição. Olhe atentamente para a derivada, porém: codificando cada lançamento como $x\in\{0,1\}$ (com $x=1$ para cara e $x=0$ para coroa), a derivada é uma soma de um termo por lançamento, $x/\theta-(1-x)/(1-\theta)$. Cada termo é o gradiente da log-probabilidade de uma única observação, e ocupará o papel central quando medirmos a precisão de $\hat\theta$.

<!--en:cc6aa2b7-->
Suponha agora que a mesma frequência tivesse vindo de dez vezes mais lançamentos, $90$ caras em $130$. A estimativa pontual não pode mudar, pois depende apenas da razão. O que muda é a nitidez com que os dados a destacam. Abaixo, traçamos ambas as verossimilhanças, dividindo cada uma por seu máximo para que as duas curvas compartilhem um único eixo vertical.

<!--en:725f24b2-->
Ambas as curvas atingem o pico em $9/13\approx 0.69$, mas a segunda é cerca de três vezes mais estreita. Mais adiante nesta seção transformaremos a largura desse pico em uma barra de erro precisa.

<!--en:621112da-->
### A Log-Verossimilhança Negativa

<!--en:90c51331-->
A moeda nos deu uma resposta em forma fechada. Um modelo com milhões de parâmetros não tem forma fechada, de modo que precisamos otimizar numericamente, e em aritmética de ponto flutuante a verossimilhança bruta é inutilizável. Com $n$ pontos de dados independentes, ela é um produto de $n$ probabilidades,

<!--en:c899d086-->
cada uma situada em $[0,1]$. Um bilhão de fatores próximos de $1/2$ multiplicam-se para cerca de $(1/2)^{10^9}$, o que sofre underflow para zero em qualquer formato de ponto flutuante muito antes de conseguirmos calcular um gradiente.

<!--en:2f3b9197-->
Tomar o logaritmo transforma esse produto em uma soma que permanece confortavelmente dentro da faixa representável:

<!--en:422baa99-->
Maximizar a verossimilhança é, portanto, equivalente a maximizar a *log-verossimilhança* $\log P(X\mid\boldsymbol{\theta})$. Como rotinas de otimização são escritas para minimizar perdas em vez de maximizar objetivos, invertemos o sinal e definimos a **log-verossimilhança negativa** (NLL):

<!--en:bd443aad-->
A NLL é uma soma de um termo por observação, medindo a surpresa do modelo em cada ponto de dados. Para a moeda, ela se escreve $\ell(\theta) = -\big(n_H\log\theta + n_T\log(1-\theta)\big)$, e nada nos impede de minimizá-la por descida de gradiente como se não existisse forma fechada. Abaixo, executamos a descida de gradiente em quase nove milhões de lançamentos e comparamos o resultado com $n_H/(n_H+n_T)$.

<!--en:f3aa628c-->
A descida de gradiente converge para $0.9713$, coincidindo com a frequência observada em todos os dígitos impressos. A taxa de aprendizado $10^{-9}$ parece minúscula, e somar a perda nos obriga a usá-la: o gradiente de uma perda somada ao longo de quase nove milhões de lançamentos carrega um fator $n$, de modo que o maior tamanho de passo estável encolhe na mesma proporção (:numref:`subsec_mdl-quadratic-model`). É por isso que as perdas em minilotes ao longo deste livro tiram a média sobre os exemplos em vez de somá-los.

<!--en:12d31a22-->
Tomar o logaritmo também confere ao gradiente uma forma aditiva limpa,

<!--en:1514f5ea-->
com um termo independente por exemplo, ao passo que aplicar a regra do produto diretamente à verossimilhança produziria $n$ produtos de $n-1$ fatores. Como resultado, um minilote aleatório de exemplos fornece uma estimativa não viesada de $\nabla\ell$, que é o que torna possível a descida de gradiente estocástica.

<!--en:9dab9615-->
## Perdas como Log-Verossimilhanças Negativas

<!--en:c6d5823b-->
Para a moeda, deduzimos a NLL diretamente de um modelo probabilístico. Nos capítulos anteriores, em contrapartida, escrevemos funções de perda de treinamento como o erro quadrático e a entropia cruzada diretamente e as usamos porque funcionavam. A maioria dessas perdas padrão revela-se log-verossimilhanças negativas disfarçadas, o que significa que escolher uma função de perda equivale a escolher um modelo probabilístico dos dados.

<!--en:c902b856-->
### Entropia Cruzada e o Piso de Entropia

<!--en:0b93d8d9-->
A perda de treinamento de um classificador é uma NLL média, e sua curva de treinamento frequentemente estabiliza em um valor positivo em vez de chegar a zero. Para entender o que esse valor representa e quão baixo ele pode chegar, vamos reescrever a NLL média como uma soma sobre resultados distintos em vez de sobre exemplos individuais. Seja $\hat p_{\textrm{data}}$ a *distribuição empírica* da amostra: um resultado $x$ que aparece $n_x$ vezes entre as $n$ observações recebe probabilidade $\hat p_{\textrm{data}}(x) = n_x/n$, sua frequência observada. Para nossa sequência da moeda, $\hat p_{\textrm{data}}(\textrm{H}) = 9/13$ e $\hat p_{\textrm{data}}(\textrm{T}) = 4/13$.

<!--en:aae716fc-->
Reagrupamos agora a soma sobre pontos de dados em uma soma sobre *resultados distintos*, reunindo todas as observações com $x_i = x$. Na moeda, as nove caras se agrupam em nove cópias de $\log p_{\boldsymbol{\theta}}(\textrm{H})$, de modo que cara entra na média com peso $9/13$ e coroa com peso $4/13$. Em geral,

<!--en:5b13c9f0-->
O lado direito é a *entropia cruzada* da distribuição empírica para o modelo, $\textrm{CE}(p,q)=-\sum_x p(x)\log q(x)$. Como multiplicar pela constante positiva $1/n$ não desloca o minimizador, a máxima verossimilhança para resultados discretos equivale a minimizar a entropia cruzada. Uma linha de reagrupamento explica por que uma perda de classificação recebe esse nome.

<!--en:c1ecf05e-->
Quão baixa pode ser essa entropia cruzada? Ela se divide de forma limpa em uma parcela fixada pelos dados e uma parcela controlada pelo modelo. Lembre-se da :numref:`subsec_mdl-max-entropy-derivation` de que a entropia de uma distribuição $p$ em um conjunto finito é $H(p) = -\sum_x p(x)\log p(x)$, sua surpresa média. A divergência de Kullback–Leibler (KL) $D_{\textrm{KL}}(p\,\|\,q) = \sum_x p(x)\log\frac{p(x)}{q(x)}$ mede a surpresa extra média de usar $q$ quando vale $p$ (a :numref:`sec_mdl-information_theory` desenvolve ambas por completo). Ao longo de todo o texto, usamos logaritmos naturais, de modo que todas as três grandezas são medidas em *nats*. Somar e subtrair $\sum_x p(x)\log p(x)$ fornece

<!--en:cb90934e-->
Observe que a entropia depende apenas de $p$; somente a divergência KL depende do modelo $q$. Pela desigualdade de Gibbs (:numref:`subsec_mdl-max-entropy-derivation`), a divergência KL nunca é negativa e se anula apenas quando $q=p$.

<!--en:1f720c5e-->
Definindo $p=\hat p_{\textrm{data}}$ e $q=p_{\boldsymbol{\theta}}$, vemos que a perda de treinamento nunca pode cair abaixo da entropia das frequências observadas, e só toca esse piso se a família de modelos puder reproduzir exatamente essas frequências. Tudo o que o treinamento pode reduzir é a divergência KL das frequências empíricas para o modelo. Para nossa moeda, o piso é $H(9/13) = -\tfrac{9}{13}\log\tfrac{9}{13}-\tfrac{4}{13}\log\tfrac{4}{13} =
0.617$ nat. Um modelo de moeda justa tem entropia cruzada $\log 2 = 0.693$ nat, deixando uma lacuna KL de $0.076$ nat; um modelo com $\theta=0.9$ deixa uma lacuna de $0.164$ nat. A :numref:`fig_mdl-mle-kl` traça a curva inteira.

<!--en:6969a66f-->
![Entropia cruzada por lançamento para os dados da moeda ($9$ caras e $4$ coroas) em função do viés $\theta$ do modelo. A perda nunca cai abaixo da entropia das frequências observadas, $0.617$ nat (linha tracejada), toca esse piso no MLE $9/13$ e o supera em qualquer outro $\theta$ pela divergência KL das frequências dos dados para o modelo (laranja): $0.076$ nat em $\theta=1/2$ e $0.164$ nat em $\theta=0.9$.](../img/mdl-prob-mle-kl.svg)

<!--en:1fcb2650-->
A mesma identidade aplica-se a um classificador. Um classificador modela $p_{\boldsymbol{\theta}}(y\mid\mathbf x)$, e sua NLL média tira a média de $-\log p_{\boldsymbol{\theta}}(y_i\mid\mathbf x_i)$ sobre o conjunto de treinamento. Agrupar exemplos por sua entrada recupera a decomposição da entropia cruzada em cada entrada distinta, com as frequências empíricas dos rótulos naquela entrada desempenhando o papel de $\hat p_{\textrm{data}}$ (Exercício :exref:`ex_mdl-maximum-likelihood-cross-entropy-floor`). Para rótulos one-hot e uma saída softmax, essa NLL média é precisamente a perda de entropia cruzada softmax da :numref:`sec_softmax`. Em um conjunto de dados típico, cada entrada de treinamento aparece apenas uma vez, de modo que a distribuição empírica de rótulos em cada entrada é one-hot e o piso da perda de treinamento é zero, independentemente de quão ruidosos sejam os rótulos. O piso irredutível encontrado na prática aparece em dados retidos para avaliação, onde a perda esperada não pode cair abaixo da entropia condicional dos rótulos dadas as entradas (:numref:`subsec_mdl-irreducible-loss`).

<!--en:60cc2b99-->
Um modelo de linguagem é o mesmo classificador com um conjunto muito grande de rótulos: a entrada é o texto até o momento, o rótulo é o próximo token, e o treinamento minimiza a NLL média por token. Costuma-se reportá-la por meio de sua exponencial, a *perplexidade* (:numref:`subsec_perplexity`), que é o número de tokens igualmente prováveis que causariam a mesma surpresa média. Aqui, o piso em dados retidos está longe de zero. A maioria das frases pode continuar de muitas maneiras razoáveis, de modo que a entropia condicional do próximo token é grande, e nenhum modelo, por maior que seja, consegue levar sua perda em dados retidos abaixo dela.

<!--en:b83d2ebc-->
### Densidades

<!--en:238fc373-->
Para dados contínuos, definir a verossimilhança exige um passo adicional. A probabilidade de observar qualquer número real exato isolado é zero; portanto, tomada literalmente, a verossimilhança seria $0$ para todo $\boldsymbol{\theta}$ e não distinguiria uma configuração de parâmetros de outra. Em vez disso, pedimos apenas que cada observação coincida dentro de uma pequena tolerância $\epsilon$ e depois observamos que $\epsilon$ desaparece da otimização.

<!--en:d5142451-->
Para observações i.i.d. $x_1,\ldots,x_n$ com densidade $p(x\mid\boldsymbol{\theta})$, a probabilidade de que cada $X_i$ caia em um intervalo de largura $\epsilon$ em torno de $x_i$ é, em primeira ordem em $\epsilon$,

<!--en:674e2ec1-->
Tomar o logaritmo negativo fornece

<!--en:7ccc9105-->
A tolerância $\epsilon$ entra apenas por meio da constante aditiva $-n\log\epsilon$, que não depende de $\boldsymbol{\theta}$. Exigir quatro dígitos de precisão ou quatrocentos desloca essa constante sem mover o minimizador, de modo que a descartamos e minimizamos $-\sum_i \log p(x_i\mid\boldsymbol{\theta})$, exatamente como no caso discreto. Tenha em mente que o valor de uma densidade não é, por si só, uma probabilidade: apenas o produto $\epsilon\, p(x_i\mid\boldsymbol{\theta})$ aproxima uma probabilidade, de modo que $p$ carrega as unidades inversas de $x$ e pode exceder $1$.

<!--en:f9e9c160-->
A forma populacional da identidade da entropia cruzada transfere-se diretamente para dados contínuos. A log-densidade negativa média na amostra continua sendo nossa função objetivo, e sua esperança sob a verdadeira densidade geradora dos dados $p_\star$ é

<!--en:dd145cb3-->
pelo mesmo argumento de somar e subtrair, com integrais no lugar de somas. Como a *entropia diferencial* $h(p_\star)$ não depende de $\boldsymbol{\theta}$, a máxima verossimilhança em nível populacional ainda minimiza uma divergência KL. A identidade em amostras finitas do caso discreto não tem contrapartida contínua, pois a distribuição empírica de $n$ números reais distintos não é uma densidade.

<!--en:665fce96-->
### Ruído Gaussiano e Erro Quadrático

<!--en:8e29cb4f-->
A perda padrão de regressão emerge do mesmo princípio assim que especificamos um modelo para o ruído nos alvos. A :numref:`subsec_normal_distribution_and_squared_loss` deduziu essa conexão para a regressão linear, e nada nessa dedução depende de o modelo ser linear. Suponha que cada alvo seja igual à previsão do modelo mais ruído gaussiano de variância *fixa*, $y_i \sim \mathcal{N}(\hat y_i, \sigma^2)$ com $\hat y_i = f_{\boldsymbol{\theta}}(\mathbf{x}_i)$. Somar o logaritmo negativo da densidade gaussiana $(2\pi\sigma^2)^{-1/2}\exp\!\big(-(y-\hat y)^2/(2\sigma^2)\big)$ sobre $n$ exemplos independentes produz

<!--en:e23d34d0-->
Como a variância $\sigma^2$ é fixa, o segundo termo é constante em $\boldsymbol{\theta}$ e o fator inicial $1/(2\sigma^2)$ é uma constante positiva. Minimizar essa NLL equivale, portanto, a minimizar $\sum_i (y_i-\hat y_i)^2$: a regressão por erro quadrático é máxima verossimilhança sob a suposição de resíduos gaussianos. A mesma receita conecta muitas perdas familiares, incluindo as quatro listadas abaixo, à NLL de uma distribuição condicional $p(y\mid\mathbf x)$. Cada linha decorre de tomar o logaritmo negativo da distribuição e descartar constantes que não dependem de $\boldsymbol{\theta}$.

<!--en:6c9dfe37-->
| Modelo de ruído $p(y\mid\mathbf x)$ | Log-verossimilhança negativa $-\log p(y\mid\mathbf x)$ | Perda no aprendizado profundo |

<!--en:e8053d92-->
| Gaussiano, variância fixa $\sigma^2$ | $\tfrac{1}{2\sigma^2}(y-\hat y)^2 + \textrm{const}$ | erro quadrático médio (MSE) |

<!--en:7165db82-->
| Bernoulli | $-\,y\log\hat p - (1-y)\log(1-\hat p)$ | entropia cruzada binária (BCE) |

<!--en:3b1b3acf-->
| Categórico ($y$ one-hot) | $-\sum_k y_k \log \hat p_k$ | entropia cruzada softmax |

<!--en:a5eb476b-->
| Laplace, escala fixa $s$ | $\tfrac{1}{s}\lvert y-\hat y\rvert + \textrm{const}$ | erro absoluto médio (MAE) |

<!--en:1f419ee2-->
Para todas essas perdas, escolher uma função de perda é escolher um modelo de ruído. Nem toda perda útil surge dessa forma, porém: a perda hinge das máquinas de vetores de suporte não possui constante normalizadora independente da saída do modelo, de modo que ela não é a NLL de nenhuma distribuição condicional, nem mesmo a menos de uma constante aditiva (Exercício :exref:`ex_mdl-maximum-likelihood-losses-not-likelihoods`).

<!--en:94c9ee22-->
A escolha do modelo de ruído faz diferença no instante em que um outlier entra nos dados. Suponha que ajustemos uma única constante $c$ a cinco leituras de sensor $\{1,2,3,4,100\}$, em que a última leitura vem de um sensor defeituoso. Sob ruído gaussiano, minimizamos $\tfrac12\sum_i(y_i-c)^2$, cuja derivada $-\sum_i(y_i-c)$ se anula na média amostral, $c=22$. Sob ruído de Laplace, minimizamos $\sum_i\lvert y_i-c\rvert$, uma soma de curvas em forma de V cuja inclinação em $c$ é igual ao número de leituras abaixo de $c$ menos o número acima. Essa inclinação é negativa à esquerda da mediana e positiva à direita, de modo que o mínimo situa-se na mediana, $c=3$. Se a quinta leitura tivesse sido $5$, ambos os modelos de ruído teriam retornado $3$. Como ilustra a :numref:`fig_mdl-mle-gauss-laplace`, a leitura defeituosa arrasta o ajuste gaussiano até $22$, mas deixa o ajuste de Laplace intacto.

<!--en:e811a738-->
![Ajuste de uma única constante $c$ às leituras $1, 2, 3, 4, 100$. (a) Log-verossimilhança negativa por exemplo em função do resíduo: quadrática para ruído gaussiano, em forma de V para ruído de Laplace. (b) A perda quadrática somada forma uma parábola cujo mínimo, a média $22$, é fortemente puxado em direção ao outlier. (c) A perda absoluta somada apresenta uma quina em cada leitura (marcas pretas) e atinge seu mínimo na mediana $3$; cada ponto puxa $c$ com uma unidade de inclinação, não importa quão distante esteja.](../img/mdl-prob-mle-gauss-laplace.svg)

<!--en:1d135791-->
## Precisão da Estimativa de Máxima Verossimilhança

<!--en:85d0ff97-->
Podemos agora retomar nossa pergunta inicial: quão seguros devemos estar a respeito de $9/13$? Para uma proporção amostral, a :numref:`sec_mdl-statistics` forneceu o erro padrão $\sqrt{\hat\theta(1-\hat\theta)/n}$, que estima o desvio padrão de $\hat\theta$ em amostras repetidas. Em um modelo geral, porém, o MLE não é uma simples média amostral, de modo que precisamos de uma maneira geral de ler uma barra de erro diretamente da perda. Dois ingredientes cumprem essa tarefa: o gradiente por exemplo que encontramos na moeda e a curvatura da NLL.

<!--en:c3704833-->
### O Escore e a Informação de Fisher

<!--en:17c5aa23-->
O **escore** de uma única observação é o gradiente de sua log-probabilidade em relação aos parâmetros,

<!--en:8a3dd1d6-->
Isso generaliza o gradiente por lançamento da moeda para qualquer modelo probabilístico, e a equação $\sum_i s(x_i;\hat{\boldsymbol{\theta}}) = \mathbf 0$ é a condição de otimalidade de primeira ordem que localiza o MLE.

<!--en:007dc6c1-->
Uma propriedade notável do escore é que, no parâmetro verdadeiro, seu valor esperado é zero. Para ver o porquê, diferencie a condição de normalização $\int p(x\mid\boldsymbol{\theta})\,dx = 1$ sob o sinal de integração:

<!--en:2943a4e2-->
em que a terceira igualdade usa a identidade da derivada logarítmica $\nabla_{\boldsymbol{\theta}}\, p = p\,\nabla_{\boldsymbol{\theta}} \log p = p\,s$. Em palavras, tirando a média sobre dados gerados pelo modelo, o gradiente da log-verossimilhança se anula no parâmetro que gerou os dados. Como o escore tem média zero, sua matriz de covariância coincide com seu segundo momento. Essa covariância é a **informação de Fisher** :cite:`Fisher.1925`,

<!--en:9e397d6f-->
A igualdade do meio reflete a propriedade de média zero. A última igualdade é a *identidade da informação*: a variância do escore é igual à curvatura esperada da NLL. Ela decorre de diferenciar $\mathbb{E}_{\boldsymbol{\theta}}[s]=\mathbf 0$ mais uma vez, novamente passando a derivada para dentro da integral. A regra do produto separa a derivada em dois termos,

<!--en:f4f453b5-->
Substituir $\nabla_{\boldsymbol{\theta}}\, p = p\,s$ na segunda integral a transforma em $\mathbb{E}_{\boldsymbol{\theta}}[\,s\,s^\top]$, resultando em

<!--en:fe6e04fd-->
o que se rearranja diretamente na última igualdade da :eqref:`eq_mdl-fisher`. Intuitivamente, uma NLL fortemente curvada determina o parâmetro com firmeza, ao passo que uma curva achatada o deixa frouxamente determinado. A informação de Fisher mede a curvatura da NLL de uma única observação, em média sobre os dados gerados pelo modelo.

<!--en:f0f4b148-->
Ambas as deduções moveram uma derivada para dentro de uma integral sem comentários. Os resultados a seguir apoiam-se em uma curta lista de *condições de regularidade*, que reunimos aqui de uma só vez:

<!--en:8a183e75-->
- a densidade é duas vezes continuamente diferenciável em $\boldsymbol{\theta}$;

<!--en:83e9392f-->
- seu suporte, o conjunto dos $x$ tais que $p(x\mid\boldsymbol{\theta})>0$, não depende de $\boldsymbol{\theta}$;

<!--en:969da502-->
- diferenciação e integração podem ser trocadas de ordem (a ferramenta da :numref:`sec_mdl-expectation-gradients`), o que justifica a segunda igualdade em cada dedução acima e é o passo que um suporte móvel quebraria;

<!--en:92987ba2-->
- o parâmetro verdadeiro pertence ao interior do espaço de parâmetros;

<!--en:2aede1c9-->
- a informação de Fisher é finita e não singular.

<!--en:a26379ff-->
Os Exercícios :exref:`ex_mdl-maximum-likelihood-relu-symmetries` e :exref:`ex_mdl-maximum-likelihood-moving-support` mostram concretamente o que falha quando a informação de Fisher é singular ou quando o suporte se move com o parâmetro.

<!--en:c9a42c40-->
Vamos calcular $I(\theta)$ em três modelos de riqueza crescente. Primeiro, para a moeda, um único lançamento $x\in\{0,1\}$ tem log-verossimilhança $\log p(x\mid\theta) = x\log\theta + (1-x)\log(1-\theta)$, de modo que seu escore e sua segunda derivada são

<!--en:f2ddbe7f-->
Aplicar $-\mathbb{E}[\,\cdot\,]$ com $\mathbb{E}[x]=\theta$ fornece a informação de Fisher por lançamento e sua inversa dividida por $n$,

<!--en:09263b4b-->
Observe que a informação por lançamento é mínima em $\theta = 1/2$: uma moeda justa é a mais difícil de determinar com precisão, porque cada lançamento carrega o mínimo de informação sobre o viés.

<!--en:672e7d8f-->
Em seguida, um modelo de dois parâmetros ilustra a forma matricial. Para uma gaussiana de média $\mu$ e desvio padrão $\sigma$, a NLL de uma observação é $\log\sigma + (x-\mu)^2/(2\sigma^2)$ a menos de uma constante. Sua segunda derivada em relação a $\mu$ é $1/\sigma^2$, enquanto sua segunda derivada em relação a $\sigma$ é $-1/\sigma^2+3(x-\mu)^2/\sigma^4$, que tem esperança $2/\sigma^2$. A derivada mista $2(x-\mu)/\sigma^3$ tem esperança zero, de modo que os elementos fora da diagonal se anulam e $I(\mu,\sigma)=\operatorname{diag}(1/\sigma^2,\,2/\sigma^2)$. A NLL curva-se duas vezes mais acentuadamente em $\sigma$ do que em $\mu$, o que significa que os dados determinam a escala com maior precisão do que a média. A :numref:`fig_mdl-prob-mle-fisher` mostra essa bacia para $30$ sorteios.

<!--en:e968da41-->
![Log-verossimilhança negativa dos parâmetros $(\mu,\sigma)$ de uma gaussiana para $n=30$ sorteios de $\mathcal{N}(1, 1.5^2)$, com o MLE marcado pelo ponto. A elipse tracejada mostra $I(\hat\mu,\hat\sigma)^{-1}/n$: ela acompanha de perto a curva de nível mais interna, onde a NLL fica meia unidade acima de seu mínimo, e é mais larga ao longo de $\mu$ do que ao longo de $\sigma$.](../img/mdl-prob-mle-fisher.svg)

<!--en:0d3907fc-->
Tanto para a moeda quanto para a gaussiana, o MLE é uma média amostral, de modo que poderíamos ter calculado sua dispersão sem recorrer à informação de Fisher. Um modelo cujo MLE não é uma média mostra o que a teoria acrescenta. O *modelo de localização de Cauchy* tem densidade

<!--en:941293b1-->
um sino simétrico centrado em $\theta$ cujas caudas são tão pesadas que, como mostrou a :numref:`sec_mdl-random_variables`, sua média não existe. Escrevendo $u = x-\theta$, o escore é $s = 2u/(1+u^2)$ e sua derivada é $\partial_\theta s = -2(1-u^2)/(1+u^2)^2$. Podemos encontrar a informação de Fisher de imediato por substituição trigonométrica: faça $u=\tan\varphi$. Como $d\varphi = du/(1+u^2)$, o ângulo $\varphi$ de uma variável de Cauchy padrão é uniforme em $(-\pi/2,\pi/2)$, e

<!--en:740bd074-->
Cada observação de Cauchy carrega, portanto, meia unidade de informação sobre seu centro, o mesmo que uma observação gaussiana com $\sigma^2=2$. Observe também que o escore nunca excede $1$ em módulo e decai para zero em pontos distantes, razão pela qual outliers extremos mal deslocam o MLE.

<!--en:a4df8732-->
Mesmo quando não existe truque em forma fechada, a diferenciação automática calcula diretamente ambas as formas de $I$. A célula abaixo sorteia $10{,}000$ observações de Cauchy em $\theta^\star=0$ e imprime o escore médio, a variância do escore e menos a curvatura média. Usando a representação pelo ângulo uniforme, os erros padrão de Monte Carlo dessas três estimativas são de cerca de $0.007$, $0.004$ e $0.008$.

<!--en:7aad83b8-->
O autograd do MXNet não consegue diferenciar esse escore uma segunda vez, de modo que a célula calcula a curvatura por diferença central de dois escores diferenciados automaticamente, em $\theta\pm10^{-3}$.

<!--en:e8ddb529-->
`torch.func.grad` diferencia a log-densidade de uma observação, e `vmap` a aplica às $10{,}000$ observações; aplicar `grad` duas vezes fornece a curvatura.

<!--en:da2443cf-->
Cada observação recebe sua própria cópia de $\theta$, de modo que o gradiente da log-densidade somada em relação a esse vetor é o vetor de escores por exemplo; uma segunda fita diferencia os escores mais uma vez.

<!--en:732cb94b-->
`jax.grad` diferencia a log-densidade de uma observação, e `vmap` a aplica às $10{,}000$ observações; aplicar `grad` duas vezes fornece a curvatura.

<!--en:c431135e-->
As três estimativas amostrais ficam dentro de dois ou três erros padrão de seus valores teóricos $0$, $0.5$ e $0.5$.

<!--en:e527287c-->
### A Barra de Erro da Moeda

<!--en:05279c70-->
A informação de Fisher nos dá a barra de erro para $9/13$ que pedimos no início da seção. Na próxima subseção mostraremos que, para $n$ grande, o MLE tem variância aproximadamente $1/\big(nI(\theta)\big)$. Aceitando esse resultado por um instante, já podemos aplicá-lo. Para a moeda, $1/(nI)=\theta(1-\theta)/n$ pela :eqref:`eq_mdl-coin-fisher`, e substituir o $\theta$ desconhecido por $\hat\theta$ produz o erro padrão estimado

<!--en:549ebac3-->
Assim, $\hat\theta = 0.69 \pm 0.13$. O intervalo de confiança aproximado de $95\%$ dado por $\hat\theta\pm1.96\,\widehat{\textrm{se}}=[0.44,\,0.94]$ contém confortavelmente $1/2$, de modo que treze lançamentos não conseguem distinguir esta moeda de uma moeda justa. Determinar $\theta$ com precisão de $\pm0.05$ a $95\%$ de confiança exigiria cerca de $1.96^2\,\hat\theta(1-\hat\theta)/0.05^2 = 1.96^2\cdot 0.213/0.05^2\approx 330$ lançamentos.

<!--en:d1204c35-->
Crucialmente, exatamente o mesmo número sai direto da própria perda. A segunda derivada da NLL da moeda avaliada em $\hat\theta$ é

<!--en:b1166d15-->
e $1/\sqrt{61.0} = 0.128$. Para a moeda, essa concordância é exata: como $n_H=n\hat\theta$ e $n_T=n(1-\hat\theta)$, a curvatura observada é igual a $n/\big(\hat\theta(1-\hat\theta)\big) = nI(\hat\theta)$. Para qualquer modelo que satisfaça nossas condições de regularidade, a mesma relação vale aproximadamente para $n$ grande. Após ajustar um modelo, podemos calcular a curvatura da NLL em seu mínimo (sua hessiana) e tomar o inverso de sua raiz quadrada como barra de erro. Para um vetor de parâmetros, as barras de erro individuais são as raízes quadradas dos elementos diagonais da hessiana inversa. Uma rede neural profunda viola essas condições de regularidade, e a :numref:`subsec_mdl-mle-limits` explica o que sobrevive dessa receita nesse contexto. A curvatura também explica o gráfico de verossimilhança na abertura da seção: dez vezes mais dados multiplicam a curvatura por dez e estreitam o pico em $\sqrt{10}\approx 3.2$.

<!--en:2e0c278a-->
### Consistência e Normalidade Assintótica

<!--en:4c58fd2b-->
Por que a variância do MLE é aproximadamente $1/(nI)$? Para responder a isso, precisamos primeiro da garantia de que o MLE realmente caminha para o valor correto e, em seguida, de uma descrição de como ele flutua em torno desse alvo. Três ferramentas de seções anteriores fazem o trabalho. Da :numref:`sec_mdl-statistics`, usamos consistência ($\hat{\boldsymbol{\theta}}\xrightarrow{P}\boldsymbol{\theta}^\star$) e a lei fraca dos grandes números. Da :numref:`sec_mdl-distributions`, usamos o teorema central do limite, segundo o qual uma soma de $n$ termos i.i.d. de média zero e variância $v$, dividida por $\sqrt n$, converge em distribuição ($\xrightarrow{d}$) para $\mathcal N(0,v)$.

<!--en:98d30528-->
A identidade da entropia cruzada da :numref:`subsec_mdl-nll-crossentropy` explica por que o MLE se aproxima do parâmetro verdadeiro. Suponha que os dados sejam amostrados do modelo com parâmetro verdadeiro $\boldsymbol{\theta}^\star$. Como a NLL média é uma média de termos i.i.d., a lei dos grandes números implica que ela converge para a NLL populacional,

<!--en:cdb956b6-->
com a entropia diferencial $h$ no lugar de $H$ para densidades contínuas (:numref:`subsec_mdl-mle-densities`). Pela desigualdade de Gibbs (:numref:`subsec_mdl-max-entropy-derivation`), essa função objetivo atinge seu mínimo onde a divergência KL se anula, isto é, em $\boldsymbol{\theta}=\boldsymbol{\theta}^\star$. Esse minimizador é único se o modelo for **identificável**, o que significa que vetores de parâmetros distintos sempre definem distribuições distintas. Redes neurais não são identificáveis: permutar as unidades ocultas de uma camada juntamente com seus pesos de entrada e de saída altera o vetor de parâmetros sem mudar a função calculada. Para tais modelos, consistência é uma afirmação sobre a distribuição ajustada, ou sobre a classe de equivalência de parâmetros que a produz, e não sobre um único vetor de parâmetros.

<!--en:e038f6fc-->
Enunciamos a garantia de consistência sem demonstração :cite:`Wasserman.2013`. O MLE é consistente quando quatro condições valem: os dados são i.i.d. segundo $p_{\boldsymbol{\theta}^\star}$; o modelo é identificável; o ótimo populacional é bem separado, de modo que nenhum $\boldsymbol{\theta}$ distante de $\boldsymbol{\theta}^\star$ chegue arbitrariamente perto do valor ótimo (em um conjunto compacto de parâmetros com objetivo contínuo, a unicidade basta); e a NLL média converge para a NLL populacional uniformemente em $\boldsymbol{\theta}$. A uniformidade é o requisito sutil fácil de deixar passar: a lei dos grandes números garante convergência em cada $\boldsymbol{\theta}$ fixo, e apenas convergência pontual não força os minimizadores a convergir. Para a moeda, é claro, nenhum teorema é necessário: $\hat\theta = n_H/n\to\theta^\star$ diretamente pela lei dos grandes números.

<!--en:1c4a0656-->
A consistência nos diz onde $\hat{\boldsymbol{\theta}}$ aterrissa. Para obter uma barra de erro, precisamos do tamanho e da forma de suas flutuações em torno de $\boldsymbol{\theta}^\star$. Para um parâmetro escalar $\theta$, a dedução leva três passos curtos, e sua única ideia engenhosa é expandir em série de Taylor a condição de otimalidade de primeira ordem em vez da própria NLL. Escreva $S_n(\theta)=\sum_i s(x_i;\theta)$ para o escore total.

<!--en:e173c53d-->
**I.** Por definição, o MLE resolve $S_n(\hat\theta)=0$. Expandir $S_n(\hat\theta)$ em primeira ordem em torno de $\theta^\star$ fornece

<!--en:02743cae-->
**II.** Isolar o erro de estimação e multiplicar por $\sqrt n$ o escreve como uma razão entre duas médias,

<!--en:74f6a75c-->
**III.** O numerador é uma soma de $n$ escores i.i.d., cada um com média zero e variância $I(\theta^\star)$, dividida por $\sqrt n$; pelo teorema central do limite, ele converge em distribuição para $\mathcal N\big(0, I(\theta^\star)\big)$. O denominador é a média de $n$ termos i.i.d. $-\partial_\theta s(x_i;\theta^\star)$ cuja esperança é $I(\theta^\star)$ pela identidade da informação; pela lei dos grandes números, ele converge para $I(\theta^\star)$. Dividir uma gaussiana de variância $I$ pela constante $I$ produz uma gaussiana de variância $I/I^2=1/I$.

<!--en:194d1a4d-->
Observe com que clareza as duas formas da informação de Fisher se encontram aqui: o numerador usa a variância do escore, enquanto o denominador usa a curvatura esperada. A identidade da informação faz com que ambas coincidam no mesmo número $I$, razão pela qual a fórmula final é tão simples. O caso vetorial segue exatamente a mesma álgebra com matrizes, produzindo a covariância $I^{-1}II^{-1}=I^{-1}$. Uma demonstração rigorosa também limita o resto de Taylor, papel cumprido pela cota integrável de curvatura na proposição abaixo.

<!--en:89a847ed-->
**Proposição (normalidade assintótica).** *Sob as condições de regularidade, as condições de consistência acima e uma cota $\lVert\nabla^2_{\boldsymbol{\theta}}\log p(x\mid\boldsymbol{\theta})\rVert\le M(x)$ com $\mathbb{E}_{\boldsymbol{\theta}^\star}[M(x)]<\infty$ para todo $\boldsymbol{\theta}$ próximo de $\boldsymbol{\theta}^\star$,*

<!--en:29e86e25-->
:cite:`Wasserman.2013`. Não demonstraremos esse resultado além dos três passos acima, mas ele é o resultado central da seção: a barra de erro, a eficiência do MLE e os limites da teoria repousam todos sobre ele. Em termos diretos, o erro de estimação do MLE é aproximadamente gaussiano, encolhe à taxa $1/\sqrt n$ e tem covariância dada pela inversa da informação de Fisher. Para $n$ finito, usamos a aproximação $\textrm{Cov}(\hat{\boldsymbol{\theta}})\approx I(\boldsymbol{\theta}^\star)^{-1}/n$, que é a barra de erro aplicada à moeda. Em particular, reduzir a barra de erro pela metade exige quatro vezes mais dados. Quando o modelo está mal especificado, as formas de variância e de curvatura de $I$ deixam de coincidir, e a covariância passa a seguir a fórmula “sanduíche” da :numref:`subsec_mdl-mle-limits`.

<!--en:dea29a37-->
Para testar a normalidade assintótica em um cenário não trivial, precisamos de um modelo cujo MLE não seja uma média amostral, e o modelo de localização de Cauchy serve perfeitamente. Sua equação de verossimilhança $\sum_i 2u_i/(1+u_i^2)=0$ não tem solução em forma fechada, de modo que a resolvemos numericamente com o **escore de Fisher**, que é o método de Newton com a curvatura esperada $nI=n/2$ no lugar da curvatura observada:

<!--en:114265e4-->
Substituir a curvatura observada por $nI$ é mais do que uma conveniência: a curvatura esperada é sempre positiva, enquanto a curvatura observada de uma NLL de Cauchy pode ficar negativa longe do mínimo, fazendo um passo puro de Newton subir a colina. Inicializamos cada execução na mediana amostral, que já está próxima da solução, e ajustamos $4{,}000$ conjuntos de dados de $n=100$ observações em $\theta^\star=0$ usando dez passos de escore em cada um. Se a aproximação assintótica já for precisa em $n=100$, o histograma de $\sqrt n\,\hat\theta$ deverá acompanhar $\mathcal N(0, 1/I)=\mathcal N(0,2)$.

<!--en:d9e232f8-->
O histograma acompanha a curva prevista em centro, largura e altura. Entre execuções, o desvio padrão de $\sqrt n\,\hat\theta$ fica aproximadamente entre $1.40$ e $1.47$, próximo do limite assintótico $\sqrt2\approx 1.41$; em $n=100$, a variância ainda fica alguns pontos percentuais acima de seu valor limite.

<!--en:b312e6ed-->
### O Limite de Cramér–Rao

<!--en:97cd0695-->
Uma variância de $1/(nI)$ é boa, ou um estimador mais engenhoso poderia superá-la? Acontece que a informação de Fisher também impõe um piso rígido que nenhum estimador correto em média consegue romper. Lembre-se da :numref:`sec_mdl-statistics` de que um estimador $\tilde\theta$ é *não viesado* se $\mathbb{E}_\theta[\tilde\theta]=\theta$ para todo $\theta$.

<!--en:c89ef2c6-->
**Proposição (limite de Cramér–Rao).** *Sob as condições de regularidade, qualquer estimador não viesado $\tilde\theta$ de um parâmetro escalar a partir de $n$ observações i.i.d. satisfaz*

<!--en:ba5ad86f-->
:cite:`Cramer.1946,Radhakrishna-Rao.1945`. Em outras palavras, nenhum estimador não viesado pode ser mais preciso do que permite a curvatura da verossimilhança. A demonstração ocupa apenas três linhas, e sua única ideia é correlacionar o estimador com o escore.

<!--en:80c84bc8-->
**Demonstração.** Seja $S_n=\partial_\theta\log P(X\mid\theta)$ o escore do conjunto de dados inteiro, uma soma de $n$ escores independentes por exemplo; ele tem média zero e variância $nI(\theta)$. A ausência de viés afirma que $\int\tilde\theta(X)\,P(X\mid\theta)\,dX=\theta$. Diferenciar ambos os lados sob o sinal de integração e substituir $\partial_\theta P = P\,S_n$ produz

<!--en:ae413624-->
em que a última igualdade usa $\mathbb{E}[S_n]=0$. Aplicar a desigualdade de Cauchy–Schwarz para covariâncias fornece $1\le\textrm{Var}(\tilde\theta)\textrm{Var}(S_n)=\textrm{Var}(\tilde\theta)\,nI(\theta)$. $\blacksquare$

<!--en:ea09bd10-->
A ausência de viés entra por meio do “$1$” no lado esquerdo, enquanto o suporte fixo entra quando diferenciamos sob o sinal de integração; o Exercício :exref:`ex_mdl-maximum-likelihood-moving-support` exibe um estimador não viesado que supera o limite quando o suporte se move com $\theta$. Para um parâmetro vetorial, o limite generaliza-se para $\textrm{Cov}(\tilde{\boldsymbol{\theta}}) \succeq I(\boldsymbol{\theta})^{-1}/n$ na ordem semidefinida positiva.

<!--en:f529d604-->
A variância limite do MLE :eqref:`eq_mdl-asymptotic-normality` atinge exatamente esse piso, tornando o MLE *assintoticamente eficiente*: no limite de grandes amostras, nenhum estimador não viesado alcança variância menor. Para a moeda, o piso é atingido em todo $n$ finito, e não apenas no limite, porque $n_H/n$ é uma média amostral não viesada com variância $\theta(1-\theta)/n = 1/(nI)$. Em geral, porém, o MLE só atinge o piso quando $n\to\infty$. Para $n$ finito ele pode ser viesado, caso em que o limite não se aplica a ele, como veremos a seguir para a variância gaussiana.

<!--en:aaf76e30-->
O quanto a eficiência assintótica importa na prática? No modelo de localização de Cauchy, a mediana amostral é um concorrente natural e a média amostral é o concorrente ingênuo; por simetria, tanto o MLE quanto a mediana são não viesados. O piso de Cramér–Rao para $n$ vezes a variância é $1/I=2$, enquanto a teoria assintótica da mediana prevê $\pi^2/4\approx 2.47$. Antes de ler a saída abaixo, faça uma pausa para adivinhar o que acontecerá com a média amostral. A célula reutiliza nossos $4{,}000$ conjuntos de dados.

<!--en:ae7d8aa4-->
O MLE fica aproximadamente entre $1.9$ e $2.2$, bem perto do piso $2$, enquanto a mediana fica perto de $2.5$; o MLE atinge a mesma barra de erro com cerca de $20\%$ menos observações. A média amostral, por sua vez, exibe uma variância enorme que oscila intensamente de uma execução para outra: a média de $n$ variáveis de Cauchy independentes continua sendo de Cauchy, de modo que tirar a média nunca ajuda em nada.

<!--en:865e4dff-->
### Limites da Teoria

<!--en:5fa48a4b-->
As garantias acima valem sob as condições de regularidade enunciadas e no limite $n\to\infty$. Cada um dos quatro primeiros casos abaixo viola uma dessas condições e é desenvolvido nos exercícios. O quinto caso, um modelo mal especificado, é o regime em que vive todo profissional de aprendizado profundo, razão pela qual o examinamos aqui.

<!--en:bf3ab6c1-->
- *Viés em amostras finitas.* O MLE da variância de uma gaussiana divide a soma dos resíduos quadráticos por $n$, subestimando $\sigma^2$ em média pelo fator $(n-1)/n$ (:numref:`sec_mdl-statistics`). O MLE é ótimo no limite, não necessariamente não viesado em todo $n$.

<!--en:484090d7-->
- *A fronteira.* Quando um parâmetro verdadeiro está perto da borda de seu domínio, como uma moeda com viés $0.95$, a aproximação gaussiana precisa de muito mais dados para se tornar precisa: o que a governa é a contagem esperada do resultado raro, e não apenas $n$. Na própria fronteira, o MLE pode nem sequer existir (Exercício :exref:`ex_mdl-maximum-likelihood-small-samples-boundary`).

<!--en:5f8cb019-->
- *Um suporte que se move com o parâmetro.* Para a distribuição uniforme em $[0,\theta]$, o MLE é $\max_i x_i$. Seu erro encolhe à taxa $1/n$ em vez de $1/\sqrt n$, e um reescalonamento não viesado supera o piso de Cramér–Rao (Exercício :exref:`ex_mdl-maximum-likelihood-moving-support`).

<!--en:40f2c419-->
- *Informação singular.* A simetria de reescalonamento de uma rede ReLU confere à matriz de Fisher $I$ um vetor nulo, de modo que $I^{-1}$ não existe (Exercício :exref:`ex_mdl-maximum-likelihood-relu-symmetries`).

<!--en:f8a74e93-->
*Má especificação.* Quando nenhum membro $p_{\boldsymbol{\theta}}$ da família de modelos coincide com a verdadeira distribuição geradora dos dados, o MLE converge para o parâmetro que minimiza a divergência KL até a distribuição verdadeira :cite:`White.1982`. O escore esperado ainda se anula nesse limite, mas a variância do escore, $B$, e a curvatura esperada da NLL, $A$, deixam de coincidir. O Passo III de nossa dedução fornece então variância $B/A^2$ em vez de $1/I$, ou em forma matricial a covariância *sanduíche* $\mathbf A^{-1}\mathbf B\mathbf A^{-1}$ (Exercício :exref:`ex_mdl-maximum-likelihood-sandwich`). Considere, por exemplo, ajustar um modelo de Poisson com taxa $\lambda$ a contagens superdispersas que têm média $m$ e variância $m+m^2/\alpha$. Como o MLE de Poisson é a média amostral, ele ainda recupera $m$, com variância verdadeira $(m+m^2/\alpha)/n$. No entanto, a informação de Fisher $I=1/\lambda$ do modelo de Poisson prevê variância $m/n$, subestimada pelo fator $1+m/\alpha$, que vale $3$ quando $m=4$ e $\alpha=2$.

<!--en:c9fa697c-->
Uma rede neural profunda é ao mesmo tempo mal especificada e não identificável, de modo que não podemos atribuir barras de erro clássicas a pesos individuais. O que a teoria ainda sustenta são afirmações sobre a distribuição preditiva ajustada, que as simetrias de parâmetros deixam inalterada. A própria matriz de Fisher reaparecerá duas vezes mais adiante neste livro: como a curvatura local (hessiana) da divergência KL entre distribuições vizinhas em uma família paramétrica (:numref:`sec_mdl-divergences-distances`), e como o pré-condicionador usado pela otimização por gradiente natural (:numref:`sec_mdl-adaptive-stochastic-methods`).

<!--en:faa31af0-->
## Estimação MAP e Regularização

<!--en:5097e874-->
Treze lançamentos nos deram uma estimativa razoável; três lançamentos podem quebrar completamente a máxima verossimilhança. Suponha que três lançamentos resultem em HHH. O MLE é $\hat\theta=3/3=1$, que atribui probabilidade zero a coroa, de modo que a primeiríssima coroa observada depois incorre em uma NLL infinita. Qualquer classificador baseado em contagens que encontre uma combinação característica-classe nunca vista durante o treinamento enfrenta exatamente a mesma patologia. Ninguém que já tenha manuseado uma moeda acredita que três caras provem que coroa é impossível. Precisamos de uma forma fundamentada de expressar, antes de ver quaisquer dados, que moedas raramente têm um único lado.

<!--en:6115d930-->
Uma distribuição de probabilidade sobre os parâmetros captura esse conhecimento prévio. A máxima verossimilhança não tinha espaço para isso, pois atribuía probabilidades apenas a conjuntos de dados. Introduzindo uma **distribuição a priori** $p(\boldsymbol{\theta})$, a regra de Bayes combina a distribuição a priori com a verossimilhança para produzir uma distribuição sobre os parâmetros dados os dados observados:

<!--en:3699ef1e-->
O lado esquerdo é a **distribuição a posteriori**, representando nossa crença atualizada após observar os dados. O denominador é a **evidência**, a probabilidade marginal dos dados ponderada sobre todos os valores dos parâmetros; crucialmente, ela não depende de $\boldsymbol{\theta}$. A estimativa **máximo a posteriori** (MAP) é a moda (pico) da distribuição a posteriori. Como a evidência é constante em $\boldsymbol{\theta}$, maximizar a distribuição a posteriori e tomar logaritmos negativos fornece

<!--en:9ad20b90-->
A estimação MAP minimiza, portanto, a NLL já conhecida somada a uma penalidade aditiva, o logaritmo negativo da distribuição a priori. Uma distribuição a priori que atribui baixa probabilidade a valores extremos dos parâmetros os penaliza, desempenhando exatamente o papel de um regularizador. Para HHH, uma distribuição a priori equivalente a acrescentar uma cara imaginária e uma coroa imaginária (a distribuição a priori $\mathrm{Beta}(2,2)$ abaixo) fornece $\hat\theta_{\textrm{MAP}}=(3+1)/(3+2)=4/5$. Uma coroa subsequente custa então $-\log(1/5)=1.6$ nat, uma surpresa finita em vez de infinita.

<!--en:2f0247a8-->
### Distribuição a Priori Gaussiana e Decaimento de Pesos

<!--en:6cc7c691-->
O decaimento de pesos, regularizador padrão no aprendizado profundo, é a penalidade MAP de uma distribuição a priori gaussiana. Isso vale para o decaimento de pesos em sua forma de penalidade $L_2$; a variante desacoplada usada com o Adam (:numref:`sec_adamw`) já não é exatamente uma penalidade MAP. A :numref:`sec_weight_decay` deduziu a correspondência para a regressão linear; aqui a enunciamos na notação desta seção para qualquer modelo com ruído gaussiano nos alvos. Suponha que cada parâmetro seja pequeno e independente a priori, $\theta_j \sim \mathcal{N}(0,\tau^2)$, em que $\tau$ reflete a ordem de grandeza típica esperada. A densidade a priori é proporcional a $\exp\!\big(-\lVert\boldsymbol{\theta}\rVert_2^2/(2\tau^2)\big)$, de modo que seu logaritmo negativo é igual a $\lVert\boldsymbol{\theta}\rVert_2^2/(2\tau^2)$ a menos de uma constante. Combinando isso com a NLL gaussiana :eqref:`eq_mdl-gaussian-nll`, a função objetivo MAP :eqref:`eq_mdl-map` torna-se

<!--en:b9013ff1-->
Multiplicar tudo pela constante positiva $\sigma^2/n$ mantém o minimizador inalterado e recupera a função objetivo de decaimento de pesos da :numref:`sec_weight_decay`,

<!--en:7828932e-->
Deixar o viés $b$ sem penalização, como este livro costuma fazer, corresponde a uma distribuição a priori uniforme sobre $b$. Observe que o peso da penalidade $\lambda$ na perda média encolhe como $1/n$: a distribuição a priori importa sobretudo quando os dados são escassos e desaparece conforme a amostra cresce. A :numref:`subsec_mdl-weight-decay-duality` interpreta a mesma penalidade de forma equivalente como uma restrição sobre a norma dos pesos.

<!--en:08ed1622-->
Substituir a distribuição a priori gaussiana por uma distribuição a priori de *Laplace* $p(\boldsymbol{\theta})\propto e^{-\lVert\boldsymbol{\theta}\rVert_1/s}$ de escala $s$ produz a penalidade $L_1$ dada por $\lVert\boldsymbol{\theta}\rVert_1/s$, cuja quina aguda em zero favorece zeros exatos e, portanto, vetores de parâmetros esparsos. A :numref:`fig_mdl-prob-map-prior` ilustra esse cabo de guerra em uma dimensão: a NLL puxa na direção do MLE, o logaritmo negativo da distribuição a priori puxa na direção da média a priori, e a estimativa MAP se estabelece no meio do caminho.

<!--en:0a294a35-->
![O máximo a posteriori equilibra os dados contra a distribuição a priori. A log-verossimilhança negativa (azul) é minimizada no MLE; somar o logaritmo negativo de uma distribuição a priori gaussiana centrada na média a priori (laranja, tracejada) produz a função objetivo MAP (verde), puxando o mínimo do MLE na direção da média a priori. Uma distribuição a priori mais concentrada ($\tau$ menor) puxa com mais força, enquanto para $\tau\to\infty$ ela se achata e a estimativa MAP se reduz ao MLE.](../img/mdl-prob-map-prior.svg)

<!--en:11276f71-->
O mesmo diagrama torna ambos os casos limites imediatos. Conforme a distribuição a priori se achata ($\tau\to\infty$ ou $s\to\infty$), a penalidade desaparece; e conforme o tamanho amostral $n$ cresce, a NLL se aprofunda proporcionalmente a $n$ enquanto a distribuição a priori permanece fixa. Em qualquer um dos limites, a estimativa MAP converge de volta para o MLE.

<!--en:4deca5c6-->
### Distribuição a Priori Beta e Pseudocontagens

<!--en:9dfaa1a8-->
Para a moeda, o parâmetro $\theta$ vive em $[0,1]$, tornando a família Beta a distribuição a priori natural. Uma distribuição a priori $\mathrm{Beta}(a,b)$ com $a,b>0$ tem densidade proporcional a $\theta^{a-1}(1-\theta)^{b-1}$. Multiplicar pela verossimilhança da moeda :eqref:`eq_mdl-coin-like` simplesmente soma as contagens observadas aos expoentes, de modo que a distribuição a posteriori permanece na família Beta, a atualização conjugada da :numref:`sec_mdl-exponential-family`:

<!--en:c4ec064a-->
Essa distribuição a posteriori tem exatamente a forma funcional da verossimilhança de uma moeda com $n_H+a-1$ caras e $n_T+b-1$ coroas. Sempre que ambos os expoentes são positivos, maximizá-la é idêntico a encontrar o MLE da moeda: “expoente das caras sobre expoente total”:

<!--en:652cccfe-->
Para a moda a posteriori, portanto, a distribuição a priori age como $a-1$ caras imaginárias e $b-1$ coroas imaginárias acrescentadas à amostra antes de calcular a frequência empírica. Isso coincide com a convenção na :numref:`sec_mdl-exponential-family`: $a$ e $b$ são as *pseudocontagens* da média a posteriori, enquanto $a-1$ e $b-1$ são as da moda a posteriori. Uma distribuição a priori $\mathrm{Beta}(2,2)$ acrescenta um lançamento imaginário de cada resultado à moda, deslocando nosso $9/13\approx 0.692$ para $(9+1)/(13+2) = 2/3$ e HHH para $4/5$. Uma distribuição a priori forte $\mathrm{Beta}(30,30)$ ancora a estimativa MAP perto de $1/2$ até que os lançamentos observados superem seus $58$ lançamentos imaginários.

<!--en:371e2b3f-->
Esses dois resumos encontram-se em uma fórmula clássica. Sob a distribuição a priori uniforme $\mathrm{Beta}(1,1)$, a média a posteriori é a regra de sucessão de Laplace, $(n_H+1)/(n+2)$ :cite:`Laplace.1814`, amplamente conhecida em classificadores baseados em contagens como suavização soma-um. Essa mesma razão é a estimativa MAP sob $\mathrm{Beta}(2,2)$, ao passo que a estimativa MAP sob a distribuição a priori uniforme $\mathrm{Beta}(1,1)$ apenas retorna o próprio MLE. A suavização soma-um é, portanto, uma média a posteriori sob distribuição a priori uniforme, e não uma estimativa MAP com distribuição a priori uniforme.

<!--en:02094966-->
### Moda a Posteriori e Distribuição a Posteriori

<!--en:78e21cf6-->
A moda a posteriori tem uma fraqueza sutil: ela depende de como parametrizamos o modelo. Sob uma mudança de variáveis não linear, uma densidade de probabilidade é multiplicada por um fator jacobiano, o que desloca seu pico ainda que as probabilidades de todas as regiões permaneçam idênticas. Uma distribuição a priori $\mathrm{Beta}(1,1)$ é uniforme em $\theta$, mas exatamente a mesma crença expressa em termos das log-chances $\eta=\log\frac{\theta}{1-\theta}$ não é uniforme, e tomar a estimativa MAP em $\eta$ produz $10/15$ em vez de $9/13$ (Exercício :exref:`ex_mdl-maximum-likelihood-map-log-odds`). A verossimilhança não tem jacobiano porque seus valores são probabilidades dos dados associadas diretamente a pontos no espaço de parâmetros. Consequentemente, o MLE é **equivariante**: se $\hat\theta$ é o MLE de $\theta$, então $g(\hat\theta)$ é o MLE de $g(\theta)$ para qualquer transformação injetora $g$ :cite:`Wasserman.2013`. Por exemplo, o MLE das log-chances da moeda é simplesmente $\log\frac{9/13}{4/13}=\log\frac94$. É por isso que a máxima verossimilhança é definida sem distribuição a priori, em vez de como “MAP com distribuição a priori uniforme”, cuja resposta mudaria sempre que reescrevêssemos o parâmetro. A equivariância traz sua própria contrapartida: como mostra o mesmo exercício, nenhum estimador pode ser simultaneamente equivariante e não viesado sob toda reparametrização.

<!--en:271a8c86-->
Uma limitação ainda mais profunda é que a estimativa MAP, assim como o MLE, comprime nosso conhecimento em um único vetor de parâmetros. A distribuição a posteriori completa $p(\boldsymbol{\theta}\mid X)$ captura quanta incerteza resta nos parâmetros após observar os dados. Fazer previsões tirando a média sobre essa incerteza, $\int p(x\mid\boldsymbol{\theta})\,p(\boldsymbol{\theta}\mid X)\,d\boldsymbol{\theta}$, leva em conta a incerteza nos parâmetros, ao passo que substituir apenas a moda a descarta. Como tais integrais raramente têm forma fechada, aproximá-las é o foco da :numref:`sec_mdl-bayesian-computation`.

<!--en:039d9c59-->
Um obstáculo mais imediato aparece antes disso. Tudo nesta seção supôs que conseguimos escrever diretamente a probabilidade de cada observação como função dos parâmetros. Quando cada ponto de dados vem de uma entre várias fontes ocultas e não observamos qual delas, essa probabilidade torna-se uma soma sobre as possibilidades ocultas, e o logaritmo de uma soma já não se decompõe de forma limpa em termos simples. A :numref:`sec_mdl-latent-em-elbo` mostra o que otimizar nesse caso.

<!--en:30ac03ff-->
## Resumo

<!--en:72ca6440-->
A máxima verossimilhança seleciona os parâmetros sob os quais os dados observados são mais prováveis; na prática, isso significa minimizar a log-verossimilhança negativa, uma soma das surpresas por exemplo. A maioria das perdas padrão de treinamento surge dessa forma a partir da escolha de um modelo de ruído: o erro quadrático vem do ruído gaussiano, o erro absoluto vem do ruído de Laplace, e a entropia cruzada vem de resultados discretos, nos quais a perda média nunca pode cair abaixo da entropia das frequências empíricas. A curvatura da mesma perda quantifica a precisão: sob condições de regularidade, o erro do MLE é aproximadamente gaussiano com variância $1/(nI)$, em que a informação de Fisher $I$ é tanto a variância do escore quanto a curvatura esperada da NLL, atingindo o limite inferior de Cramér–Rao para estimadores não viesados. Essas garantias clássicas deixam de valer quando um modelo está mal especificado ou é não identificável, e redes neurais profundas apresentam ambas as propriedades. Por fim, introduzir uma distribuição a priori transforma a estimação MAP na soma da NLL com um regularizador: uma distribuição a priori gaussiana gera decaimento de pesos e uma distribuição a priori Beta acrescenta pseudocontagens, embora a estimativa MAP ainda reduza a distribuição a posteriori a um único ponto.

<!--en:2294243a-->
## Exercícios

<!--en:7607c3bb-->
1. **O piso da entropia cruzada.** Para resultados discretos, a NLL média é igual a $H(\hat p_{\textrm{data}})+D_{\textrm{KL}}(\hat p_{\textrm{data}}\,\|\,p_{\boldsymbol{\theta}})$ pela :numref:`subsec_mdl-nll-crossentropy`, de modo que não pode cair abaixo da entropia empírica.
    1. Avalie esse piso em nats para a sequência da moeda com $9$ caras e $4$ coroas, bem como a lacuna KL do modelo de moeda justa $\theta=1/2$.
    1. Um classificador modela $p(y\mid\mathbf x)$ e pode representar qualquer distribuição sobre rótulos separadamente para cada entrada distinta. Mostre que sua menor NLL média alcançável em um conjunto de treinamento é a entropia condicional empírica $\sum_{\mathbf x}\hat p_{\textrm{data}}(\mathbf x)\,H\big(\hat p_{\textrm{data}}(\cdot\mid\mathbf x)\big)$. Avalie-a para uma tarefa binária na qual cada uma de $100$ entradas distintas ocorre $10$ vezes e recebe o rótulo errado em exatamente uma de suas ocorrências.
    1. Agora suponha que cada entrada de treinamento ocorra uma única vez, como em um conjunto típico de dados de imagens. Qual é o piso do item (b)? Por que uma perda de treinamento próxima de zero nada diz, nesse caso, sobre quão ruidosos são os rótulos? Qual grandeza mensurável tem como piso a entropia condicional populacional $H(Y\mid X)$?
   :exlabel:`ex_mdl-maximum-likelihood-cross-entropy-floor`

<!--en:d1599121-->
1. **Variância do ruído aprendida.** A NLL gaussiana :eqref:`eq_mdl-gaussian-nll` mantém a variância $\sigma^2$ fixa. Aqui, a variância também é aprendida.
    1. Seja uma única $\sigma^2$ compartilhada um parâmetro ao lado de $\boldsymbol{\theta}$. Minimize a NLL sobre $\sigma^2$ para $\boldsymbol{\theta}$ fixo e mostre que a função objetivo restante é $\tfrac n2\log\big(\tfrac1n\sum_i(y_i-\hat y_i)^2\big)$ mais uma constante. O minimizador sobre $\boldsymbol{\theta}$ continua sendo o ajuste de mínimos quadrados?
    1. Uma rede produz uma média $\hat y(\mathbf x)$ e uma variância $\hat\sigma^2(\mathbf x)>0$ para cada entrada. A menos de uma constante aditiva, sua NLL no conjunto de treinamento é

       $$\sum_{i=1}^n\Big[\frac{(y_i-\hat y(\mathbf x_i))^2}{2\hat\sigma^2(\mathbf x_i)}+\frac12\log\hat\sigma^2(\mathbf x_i)\Big].$$

       Mostre que essa função objetivo é ilimitada inferiormente se a rede conseguir ajustar exatamente um ponto de treinamento enquanto encolhe sua variância. Qual propriedade da verossimilhança de mistura gaussiana na :numref:`sec_mdl-latent-em-elbo` tem a mesma causa?
    1. Calcule o gradiente do termo do exemplo $i$ em relação a $\hat y(\mathbf x_i)$. Suponha que a variância prevista acompanhe o resíduo quadrático, $\hat\sigma^2(\mathbf x_i)\approx r_i^2$ com $r_i=y_i-\hat y(\mathbf x_i)$. Como o tamanho do gradiente depende então de $|r_i|$, e como isso se compara ao erro quadrático? O que essa ponderação faz ao ajuste da média em regiões onde o ajuste atual é ruim :cite:`Seitzer.Tavakoli.Antic.ea.2022`?
   :exlabel:`ex_mdl-maximum-likelihood-learned-noise-variance`

<!--en:d5526387-->
1. **Perdas que não são verossimilhanças.** Seja $\phi(y,o)$ uma perda associada a um rótulo $y$ e a uma saída do modelo $o$, e seja $Z(o)=\sum_y e^{-\phi(y,o)}$. Se $Z(o)$ não depender de $o$, então $e^{-\phi(y,o)}/Z$ é uma distribuição condicional de $y$ dado $o$ cuja NLL é $\phi$ mais uma constante, de modo que minimizar $\phi$ equivale à máxima verossimilhança.
    1. Para rótulos $y\in\{-1,+1\}$, mostre que a perda logística $\phi(y,o)=\log(1+e^{-yo})$ tem $Z(o)=1$, e identifique a probabilidade que o modelo atribui a $y=+1$.
    1. Calcule $Z(o)$ para a perda hinge $\phi(y,o)=\max(0,1-yo)$ das máquinas de vetores de suporte, separadamente para $|o|\le1$ e para $|o|>1$. Conclua que a perda hinge não é a NLL, a menos de uma constante, de nenhuma distribuição condicional de $y$ dado $o$. Qual termo deve ser somado à perda hinge para obter a NLL de $e^{-\phi(y,o)}/Z(o)$, e como esse termo se comporta à medida que $|o|$ cresce?
    1. Para um alvo real $y$ e uma previsão $\hat y$, tome qualquer perda função do resíduo, $\phi(y,\hat y)=\rho(y-\hat y)$ com $\int e^{-\rho(r)}\,dr<\infty$, como a perda de Huber. Mostre que $Z(\hat y)=\int e^{-\rho(y-\hat y)}\,dy$ não depende de $\hat y$. Por que a condição deste problema é automática para tais perdas de regressão, mas restritiva para perdas de classificação?
   :exlabel:`ex_mdl-maximum-likelihood-losses-not-likelihoods`

<!--en:d6d0aec3-->
1. [code] **Fronteiras: dados separáveis e resultados raros.** A máxima verossimilhança comporta-se mal quando o melhor parâmetro está na borda de seu domínio.
    1. Dois pontos rotulados, $x=-1$ com $y=0$ e $x=+1$ com $y=1$, são ajustados por regressão logística $P(y=1\mid x)=\operatorname{sigmoid}(wx)$ sem viés. Mostre que a NLL é $2\log(1+e^{-w})$, que ela decresce para todo $w$ e tende a $0$, e que nenhum $w$ finito atinge esse valor. Qual sequência da moeda do texto apresenta o mesmo problema, e o que $w\to\infty$ prevê para um novo ponto em $x=0.1$?
    1. Acrescente a distribuição a priori $w\sim\mathcal N(0,\tau^2)$. Mostre que a estimativa MAP resolve $2\operatorname{sigmoid}(-w)=w/\tau^2$, e resolva essa equação numericamente para $\tau=1$. Generalize: para qualquer conjunto de dados linearmente separável, a NLL logística tem ínfimo $0$ e nenhum minimizador, e uma distribuição a priori gaussiana restaura uma estimativa MAP finita.
    1. Para a moeda, a assimetria de $\hat\theta=n_H/n$ é $(1-2\theta)/\sqrt{n\theta(1-\theta)}$. Avalie-a para $\theta=0.7$ e para $\theta=0.95$ em $n=400$, e encontre o $n$ no qual $\theta=0.95$ atinge a mesma assimetria que $\theta=0.7$ tem em $n=400$. Para $\theta$ próximo de $1$, expresse a assimetria em termos do número esperado de coroas $n(1-\theta)$. Por que é essa contagem, e não $n$, que decide se o limite gaussiano é preciso?
    1. Simule $20{,}000$ conjuntos de dados de $n=400$ lançamentos (`rng.binomial(n, theta, 20000) / n`) e trace o histograma de $\sqrt n(\hat\theta-\theta)$ para $\theta=0.7$ e $\theta=0.95$ contra $\mathcal N\big(0,\theta(1-\theta)\big)$. Descreva como o histograma para $\theta=0.95$ se afasta da curva.
   :exlabel:`ex_mdl-maximum-likelihood-small-samples-boundary`

<!--en:01364979-->
1. **MAP em log-chances.** Parametrize a moeda por suas log-chances $\eta=\log\frac{\theta}{1-\theta}$, de modo que $\theta=\operatorname{sigmoid}(\eta)$ e $\frac{d\theta}{d\eta}=\theta(1-\theta)$. Mantenha a distribuição a priori uniforme $\mathrm{Beta}(1,1)$ sobre $\theta$ e a sequência com $9$ caras e $4$ coroas.
    1. Use a fórmula de mudança de variáveis para densidades, $p_\eta(\eta)=p_\theta(\theta)\,\lvert d\theta/d\eta\rvert$ da :numref:`sec_mdl-joint-distributions`, para encontrar a densidade a priori de $\eta$ implicada por essa crença. Mostre que ela é a densidade logística $e^{-\eta}/(1+e^{-\eta})^2$, a distribuição de $\log\frac{U}{1-U}$ para $U$ uniforme, e explique o resultado usando amostragem por transformação inversa, sem cálculo.
    1. Encontre a estimativa MAP de $\eta$ e converta-a de volta para $\theta$. Compare-a com a estimativa MAP na parametrização em $\theta$, com o MLE $\log\frac94$ da :numref:`subsec_mdl-map-vs-posterior` e com a regra de sucessão de Laplace.
    1. Repita o item (b) para uma distribuição a priori geral $\mathrm{Beta}(a,b)$ e contagens $n_H,n_T$. Qual resumo da distribuição a posteriori sobre $\theta$ a estimativa MAP em log-chances reproduz?
    1. O MLE é equivariante, logo o MLE de $\theta^2$ é $\hat\theta^2$. Mostre que seu viés é $\mathbb{E}[\hat\theta^2]-\theta^2=\textrm{Var}(\hat\theta)=\theta(1-\theta)/n$, e avalie-o em $\theta=9/13$, $n=13$. Conclua que nenhum estimador pode ser simultaneamente equivariante sob todas as reparametrizações suaves injetoras e não viesado para todas elas.
   :exlabel:`ex_mdl-maximum-likelihood-map-log-odds`

<!--en:444bc986-->
1. **Simetrias de uma rede ReLU.** ● Considere a rede $f_{\boldsymbol{\theta}}(x)=\sum_{j=1}^h a_j\,\mathrm{ReLU}(w_jx)$ com entrada escalar $x$ e parâmetros $\boldsymbol{\theta}=(a_1,w_1,\ldots,a_h,w_h)$, e o modelo de regressão $y\sim\mathcal N(f_{\boldsymbol{\theta}}(x),\sigma^2)$ com $\sigma^2$ fixa. Identificabilidade é definida na :numref:`subsec_mdl-mle-estimator-theory`.
    1. Mostre que substituir $(a_j,w_j)$ por $(c\,a_j,\,w_j/c)$ para qualquer $c>0$ deixa $f_{\boldsymbol{\theta}}$ inalterada. Quantos vetores de parâmetros distintos com a mesma função são produzidos ao permutar as unidades ocultas quando não há duas unidades coincidentes?
    1. Mostre a partir da :eqref:`eq_mdl-fisher` que a informação de Fisher desse modelo é $I(\boldsymbol{\theta})=\mathbb{E}_x\big[\nabla_{\boldsymbol{\theta}}f_{\boldsymbol{\theta}}(x)\,\nabla_{\boldsymbol{\theta}}f_{\boldsymbol{\theta}}(x)^\top\big]/\sigma^2$. Diferencie o reescalonamento do item (a) em relação a $c$ em $c=1$ para encontrar um vetor não nulo $\mathbf v$ tal que $I(\boldsymbol{\theta})\mathbf v=\mathbf 0$. Qual hipótese por trás da :eqref:`eq_mdl-asymptotic-normality` falha?
    1. O elemento da hessiana do erro quadrático médio $\tfrac1n\sum_i(y_i-f_{\boldsymbol{\theta}}(x_i))^2$ em relação a $a_j$ é $\tfrac2n\sum_i\mathrm{ReLU}(w_jx_i)^2$. Como esse elemento muda sob o reescalonamento do item (a)? Calcule o elemento relativo a $w_j$ e explique por que, para uma unidade ReLU, ele não contém termo de resíduo (fora das quinas $w_jx_i=0$). Como ele muda sob o reescalonamento? O que isso implica para medidas de planicidade de um mínimo baseadas nos autovalores da hessiana :cite:`Dinh.Pascanu.Bengio.ea.2017`?
   :exlabel:`ex_mdl-maximum-likelihood-relu-symmetries`

<!--en:4923ca9c-->
1. **Um suporte móvel.** ● Sejam $x_1,\ldots,x_n$ independentes e uniformes em $[0,\theta]$ com $\theta>0$ desconhecido. Esse modelo viola uma das condições de regularidade da :numref:`subsec_mdl-mle-estimator-theory`.
    1. Escreva a verossimilhança como função de $\theta$ e mostre que o MLE é $\hat\theta=\max_i x_i$. Por que igualar uma derivada a zero não o encontra?
    1. Mostre que $P\big(n(\theta-\hat\theta)>t\big)=\big(1-\tfrac{t}{n\theta}\big)^n$ para $0\le t\le n\theta$, e encontre o limite quando $n\to\infty$. A que taxa em $n$ o erro encolhe, e o limite é gaussiano?
    1. No suporte, o escore é $s(x;\theta)=-1/\theta$. Calcule $\mathbb{E}_\theta[s]$. Qual passo na dedução da média zero do escore falha (compare com o Exercício :exref:`ex_mdl-integral-calculus-moving-support` da :numref:`sec_mdl-expectation-gradients`)?
    1. O estimador não viesado $\tfrac{n+1}{n}\hat\theta$ tem variância $\theta^2/(n(n+2))$. Compare-a com o valor $1/(n\,\mathbb{E}_\theta[s^2])$ que a :eqref:`eq_mdl-cramer-rao` forneceria como piso. Qual passo da demonstração do limite falha aqui?
   :exlabel:`ex_mdl-maximum-likelihood-moving-support`

<!--en:f136f1ae-->
1. [extended] **Má especificação e a fórmula sanduíche.** ●● Este problema desenvolve a dedução heurística da normalidade assintótica quando as duas formas da informação de Fisher diferem. Quando nenhum membro da família de modelos coincide com a lei geradora dos dados, o MLE converge para o parâmetro pseudoverdadeiro $\boldsymbol{\theta}^\dagger$ que minimiza a divergência KL populacional (:numref:`subsec_mdl-mle-limits`), e sua dispersão deixa de ser $I^{-1}/n$ :cite:`White.1982`. Escreva $\mathbf A=-\mathbb{E}\big[\nabla^2_{\boldsymbol{\theta}}\log p(x\mid\boldsymbol{\theta}^\dagger)\big]$ e $\mathbf B=\mathbb{E}\big[s(x;\boldsymbol{\theta}^\dagger)\,s(x;\boldsymbol{\theta}^\dagger)^\top\big]$, com esperanças tomadas sob a lei geradora dos dados.
    1. Expanda a condição de primeira ordem $\sum_i s(x_i;\hat{\boldsymbol{\theta}})=\mathbf 0$ em primeira ordem em torno de $\boldsymbol{\theta}^\dagger$ e aplique o teorema central do limite a $\tfrac{1}{\sqrt n}\sum_i s(x_i;\boldsymbol{\theta}^\dagger)$ para argumentar que

       $$\sqrt n\,\big(\hat{\boldsymbol{\theta}}-\boldsymbol{\theta}^\dagger\big)\xrightarrow{d}\mathcal N\big(\mathbf 0,\ \mathbf A^{-1}\mathbf B\mathbf A^{-1}\big).$$

       Por que vale $\mathbb{E}\big[s(x;\boldsymbol{\theta}^\dagger)\big]=\mathbf 0$ embora o modelo esteja errado? Mostre que a covariância reduz-se à da :eqref:`eq_mdl-asymptotic-normality` quando o modelo está correto.
    1. Ajuste um modelo de Poisson com taxa $\lambda$ a contagens vindas de uma distribuição binomial negativa com média $m$ e parâmetro de forma $\alpha$, cuja variância é $m+m^2/\alpha$. Encontre $\hat\lambda$, $\lambda^\dagger$, $\mathbf A$ e $\mathbf B$. Por qual fator o inverso da informação de Fisher subestima a variância de $\hat\lambda$?
    1. Ajuste a regressão de Poisson $\log\lambda(x)=w_0+w_1x$ com uma característica pelo método de Newton, que para esse modelo se escreve $\mathbf w\leftarrow\mathbf w+(\mathbf Z^\top\operatorname{diag}(\lambda_i)\mathbf Z)^{-1}\mathbf Z^\top(\mathbf y-\boldsymbol\lambda)$, com linhas $(1, x_i)$ em $\mathbf Z$ e $\lambda_i=\lambda(x_i)$. Uma observação é agora um par $(x_i,y_i)$, e $\log p(y_i\mid x_i,\mathbf w)$ ocupa o lugar de $\log p(x\mid\boldsymbol{\theta})$ em $\mathbf A$ e $\mathbf B$; estime ambas por médias amostrais no vetor ajustado $\hat{\mathbf w}$. Gere $2{,}000$ conjuntos de dados de $n=500$ pares com $x\sim\mathcal N(0,1)$, $\mathbf w=(1,0.5)$ e contagens binomiais negativas com $\alpha=2$: sorteie uma taxa da distribuição Gama com forma $\alpha$ e média $\lambda(x)$ e, em seguida, uma contagem de Poisson com essa taxa. Compare três erros padrão de $\hat w_1$: o do inverso da informação de Fisher, o da fórmula sanduíche e o da dispersão de $\hat w_1$ entre conjuntos de dados. Que fração dos intervalos nominais de $95\%$ dos dois primeiros cobre $w_1=0.5$? Repita com $\alpha=10^6$.
    1. O Exercício :exref:`ex_mdl-distributions-poisson-regression`c da :numref:`sec_mdl-exponential-family` mostra que o ajuste de Poisson ainda recupera $\mathbf w$ quando as contagens são superdispersas. Qual parte do modelo precisaria estar errada para que $\mathbf w^\dagger$ diferisse de $\mathbf w$? Qual parâmetro o intervalo sanduíche do item (c) cobre nesse caso?
   :exlabel:`ex_mdl-maximum-likelihood-sandwich`

<!--en:229f8652-->
[Discussões](https://d2l.discourse.group/t/416)

<!--en:2b46c1c0-->
[Discussões](https://d2l.discourse.group/t/1096)

<!--en:8f59a3a0-->
[Discussões](https://d2l.discourse.group/t/1097)

<!--en:8f59a3a0-2-->
[Discussões](https://d2l.discourse.group/t/1097)

<!--en:3d2f153d-->
Máxima Verossimilhança, Informação de Fisher e Estimação MAP<br>**verossimilhança e NLL · piso KL · modelos de ruído · escore e informação de Fisher · limite de Cramér–Rao · MAP e distribuições a priori**

<!--en:819eec5a-->
::: {.slide title="Nove Caras em Treze Lançamentos: Por Que 9/13?"}

<!--en:25d9aa8a-->
[Motivação e Problema Central]{.kicker}

<!--en:dd32f200-->
- **Qual princípio destaca $\hat{\theta} = 9/13 \approx 0.692$?** Por que a frequência empírica é o estimador correto, e como o mesmo princípio define perdas para redes com $10^9$ parâmetros?

<!--en:d46913ac-->
- **Com que precisão $13$ lançamentos determinam $\theta$?** A curvatura $1/\sqrt{nI(\hat{\theta})} \approx 0.128$ fornece um intervalo de $95\%$ $[0.44, 0.94]$ que ainda abrange uma moeda justa ($\theta = 0.5$).

<!--en:a4f1dd57-->
- **E se $3$ lançamentos resultarem em $\mathrm{HHH}$?** Distribuições a priori (MAP) regularizam amostras pequenas para que coroas nunca sejam declaradas impossíveis ($\hat{\theta} = 1$).

<!--en:76db6728-->
::: {.slide title="O Princípio da Máxima Verossimilhança"}

<!--en:08cb5ebf-->
[A Função de Verossimilhança]{.kicker}

<!--en:6a2951d3-->
- **Probabilidade vs. verossimilhança:** fixar $\boldsymbol{\theta}$ e variar $X$ fornece uma distribuição normalizada sobre conjuntos de dados; fixar o $X$ observado e variar $\boldsymbol{\theta}$ fornece a **verossimilhança** (que não integra $1$ sobre $\boldsymbol{\theta}$).

<!--en:514f665e-->
- **Visão frequentista:** $\boldsymbol{\theta}$ é uma constante fixa desconhecida; o MLE escolhe o vetor de parâmetros sob o qual o conjunto de dados observado $X$ era mais provável.

<!--en:62572eb6-->
::: {.slide title="Exemplo Resolvido: A Verossimilhança da Moeda"}

<!--en:b7088e6c-->
[Máxima Verossimilhança de Bernoulli]{.kicker}

<!--en:8ba05e61-->
- **Lançamentos independentes se multiplicam:** para $n_H$ caras e $n_T$ coroas, a verossimilhança é $P(X \mid \theta) = \theta^{n_H}(1-\theta)^{n_T}$.

<!--en:26625088-->
- **O logaritmo preserva o pico:** diferenciar $\log P(X \mid \theta) = n_H \log \theta + n_T \log(1-\theta)$ fornece:
  $$\frac{n_H}{\theta} - \frac{n_T}{1-\theta} = 0 \implies \hat{\theta} = \frac{n_H}{n_H + n_T}$$

<!--en:2ea82a51-->
- **O tamanho amostral acentua a curvatura:** escalar de $9/13$ para $90/130$ mantém o pico em $\hat{\theta} = 9/13 \approx 0.69$, mas estreita a curva de verossimilhança em $\sqrt{10} \approx 3.2\times$.

<!--en:c0ee66eb-->
::: {.slide title="Underflow em Ponto Flutuante e a NLL"}

<!--en:78345ec6-->
[Estabilidade Numérica]{.kicker}

<!--en:73d58e61-->
- **Underflow de produtos:** multiplicar $10^9$ fatores próximos de $1/2$ produz $(1/2)^{10^9} = \texttt{0.0}$ em `float32` e `float64`, destruindo todo o sinal de gradiente.

<!--en:e3b71d02-->
- **NLL aditiva e SGD:** aplicar $-\log$ transforma produtos em uma soma bem-condicionada cujo gradiente se desacopla em médias não viesadas sobre minilotes.

<!--en:1593669b-->
::: {.slide title="Minimizando a NLL por Descida de Gradiente"}

<!--en:7233da4b-->
[Otimização Numérica]{.kicker}

<!--en:adf19569-->
Mesmo quando existe solução em forma fechada, podemos minimizar numericamente a NLL da moeda $\ell(\theta) = -\bigl(n_H \log \theta + n_T \log(1-\theta)\bigr)$ em $n_H = 8{,}675{,}309$ caras e $n_T = 256{,}245$ coroas:

<!--en:d9b90987-->
**Armadilha de Sistemas (Perda Somada vs. Média):** como $\ell(\theta)$ é *somada* sobre $n \approx 8.9 \times 10^6$ lançamentos, seu gradiente carrega um fator $n$, exigindo uma taxa de aprendizado minúscula `lr = 1e-9`. Dividir por $n$ para minimizar a NLL *média* $\frac{1}{n}\ell(\boldsymbol{\theta})$ mantém o tamanho de passo estável independente do tamanho do lote ou do conjunto de dados.

<!--en:27157b8f-->
::: {.slide title="Entropia Cruzada e o Piso da Entropia Empírica"}

<!--en:aeb9f79b-->
[Visão da Teoria da Informação]{.kicker}

<!--en:062b578f-->
- **Por que curvas de treinamento estabilizam acima de zero:** a entropia empírica $H(\hat{p}_{\mathrm{data}})$ é fixada pelos dados ($0.617$ nat para $9/13$ de caras).

<!--en:410a2cc3-->
- **MLE como projeção KL direta:** minimizar a NLL média equivale a levar $D_{\mathrm{KL}}(\hat{p}_{\mathrm{data}} \,\|\, p_{\boldsymbol{\theta}}) \ge 0$ tão perto de zero quanto a família de modelos permite.

<!--en:07c976a5-->
::: {.slide title="MLE como Minimização da Divergência KL Direta"}

<!--en:3f7996e5-->
[Geometria da Entropia Cruzada]{.kicker}

<!--en:a63971ae-->
- **Piso irredutível dos dados:** para $9$ caras e $4$ coroas, o piso de entropia empírica é $H(9/13) = 0.617$ nat, atingido apenas em $\hat{\theta} = 9/13$.

<!--en:6b2fa11d-->
- **Penalidade KL de parâmetros mal especificados:** uma moeda justa ($\theta = 0.5$) incorre em $\log 2 = 0.693$ nat ($0.076$ nat de divergência KL); $\theta = 0.9$ incorre em $0.164$ nat de lacuna KL.

<!--en:61b705b3-->
- **Piso de treinamento vs. teste em classificação:** quando cada entrada de treinamento $\mathbf{x}_i$ é única, sua distribuição empírica de rótulos é one-hot ($H = 0$), de modo que redes sobreparametrizadas podem levar a NLL de treinamento a $0$ enquanto a NLL de teste retido permanece limitada inferiormente por $H(Y \mid X)$.

<!--en:3992e64f-->
::: {.slide title="Dados Contínuos e Entropia Diferencial"}

<!--en:c401684a-->
[Verossimilhanças Contínuas]{.kicker}

<!--en:6d4e4879-->
Para observações contínuas $x_1, \dots, x_n$ amostradas de uma densidade $p(x \mid \boldsymbol{\theta})$, a probabilidade de atingir qualquer número real exato é zero. Em vez disso, exigimos que cada observação coincida dentro de uma pequena tolerância $\epsilon > 0$:

<!--en:7808da11-->
- **A tolerância de precisão desaparece:** a constante aditiva $-n\log\epsilon$ não depende de $\boldsymbol{\theta}$, de modo que minimizar a log-densidade negativa $-\sum_i \log p(x_i \mid \boldsymbol{\theta})$ independe de $\epsilon$.

<!--en:7096be43-->
- **Densidades podem exceder $1$ (e a NLL pode ser negativa):** como apenas $\epsilon\,p(x \mid \boldsymbol{\theta})$ é uma probabilidade adimensional, uma densidade estreita com pequena variância $\sigma^2 \ll 1$ tem $p(x \mid \boldsymbol{\theta}) > 1$ e $\log p > 0$.

<!--en:f6a9b791-->
- **Objetivo KL populacional:** em nível populacional sob a densidade verdadeira $p_\star$, vale $\mathbb{E}_{x \sim p_\star}[-\log p(x \mid \boldsymbol{\theta})] = h(p_\star) + D_{\mathrm{KL}}(p_\star \,\|\, p_{\boldsymbol{\theta}})$, em que $h(p_\star) = -\int p_\star(x)\log p_\star(x)\,dx$ é a entropia diferencial.

<!--en:4f0f1566-->
::: {.slide title="Modelos de Ruído Ditam as Perdas de Treinamento"}

<!--en:584eb32f-->
[Funções de Perda Probabilísticas]{.kicker}

<!--en:7b9f58ee-->
Supor que os alvos sigam $y_i = f_{\boldsymbol{\theta}}(\mathbf{x}_i) + \varepsilon_i$ com ruído gaussiano $\varepsilon_i \sim \mathcal{N}(0, \sigma^2)$ produz $-\log \prod_i \mathcal{N}(y_i; \hat{y}_i, \sigma^2) = \frac{1}{2\sigma^2}\sum_i (y_i - \hat{y}_i)^2 + \frac{n}{2}\log(2\pi\sigma^2)$. Cada perda de treinamento padrão corresponde a uma distribuição condicional de ruído $p(y \mid \mathbf{x})$:

<!--en:c3c72eab-->
| Modelo de ruído $p(y \mid \mathbf{x})$ | NLL por exemplo $-\log p(y \mid \mathbf{x})$ | Perda no aprendizado profundo |

<!--en:2ba27c3f-->
| **Gaussiano** ($\sigma^2$ fixa) | $\tfrac{1}{2\sigma^2}(y - \hat{y})^2 + \tfrac{1}{2}\log(2\pi\sigma^2)$ | Erro quadrático médio (MSE) |

<!--en:c77be15a-->
| **Bernoulli** ($y \in \{0, 1\}$) | $-y\log \hat{p} - (1-y)\log(1-\hat{p})$ | Entropia cruzada binária (BCE) |

<!--en:530135ec-->
| **Categórico** ($\mathbf{y}$ one-hot) | $-\sum_{k=1}^K y_k \log \hat{p}_k$ | Entropia cruzada softmax |

<!--en:3c9cda8a-->
| **Laplace** (escala $s$ fixa) | $\tfrac{1}{s}\lvert y - \hat{y}\rvert + \log(2s)$ | Erro absoluto médio (MAE / $L_1$) |

<!--en:fdd22e54-->
Nem toda perda é uma log-verossimilhança negativa: a perda hinge de SVM $\max(0, 1 - y\hat{y})$ carece de uma constante normalizadora finita $Z(\hat{y}) = \sum_{y \in \{\pm 1\}} e^{-\phi(y,\hat{y})}$ independente da saída do modelo $\hat{y}$.

<!--en:01416f6e-->
::: {.slide title="Ruído Gaussiano vs. de Laplace sob Outliers"}

<!--en:8e715395-->
[Robustez e Comportamento de Cauda]{.kicker}

<!--en:a63edbfa-->
- **Leituras de sensor $\{1, 2, 3, 4, 100\}$:** suponha que ajustemos uma única constante $c$ quando a quinta leitura é um outlier corrompido.

<!--en:fa00789e-->
- **NLL gaussiana (quadrática):** minimizar $\frac{1}{2}\sum_i (y_i - c)^2$ impõe $\sum_i (c - y_i) = 0$, puxando a estimativa para a **média amostral** $c = 22$ porque o gradiente cresce linearmente com o resíduo.

<!--en:dbc12220-->
- **NLL de Laplace (linear por partes):** minimizar $\sum_i \lvert y_i - c\rvert$ dá a cada ponto inclinação unitária $\pm 1$ independentemente da distância, ancorando a estimativa na **mediana amostral** $c = 3$.

<!--en:95f926bf-->
::: {.slide title="A Função Escore Tem Esperança Zero"}

<!--en:1bcd4dc3-->
[Otimalidade de Primeira Ordem]{.kicker}

<!--en:95b15fd5-->
- **Otimalidade de primeira ordem:** o MLE $\hat{\boldsymbol{\theta}}$ resolve $\sum_{i=1}^n s(x_i; \hat{\boldsymbol{\theta}}) = \mathbf{0}$.

<!--en:764abaa9-->
- **Por que o escore médio se anula em $\boldsymbol{\theta}^\star$:** usando $\nabla_{\boldsymbol{\theta}} p = p\,\nabla_{\boldsymbol{\theta}} \log p$, diferenciar $\int p(x \mid \boldsymbol{\theta})\,dx = 1$ sob o sinal de integração fornece $\mathbb{E}_{\boldsymbol{\theta}}[s(x; \boldsymbol{\theta})] = \nabla_{\boldsymbol{\theta}} 1 = \mathbf{0}$.

<!--en:7cbc2e5d-->
::: {.slide title="Informação de Fisher e a Identidade de Curvatura"}

<!--en:5dac73e9-->
[Geometria de Segunda Ordem]{.kicker}

<!--en:e49f0bf3-->
- **A identidade da informação:** diferenciar $\int s(x;\boldsymbol{\theta})p(x\mid\boldsymbol{\theta})\,dx = \mathbf{0}$ mais uma vez pela regra do produto demonstra $\mathbb{E}[\nabla^2 \log p] + \mathbb{E}[s\,s^\top] = \mathbf{0}$.

<!--en:35dbd72d-->
- **Dualidade:** a informação de Fisher é simultaneamente igual à **variância do gradiente por exemplo** e à **curvatura esperada (hessiana) da NLL**.

<!--en:ec050c55-->
::: {.slide title="Informação de Fisher em Três Modelos"}

<!--en:2988cf19-->
[Matrizes de Fisher Concretas]{.kicker}

<!--en:493ea609-->
- **Moeda de Bernoulli:** $s(x;\theta) = \frac{x}{\theta} - \frac{1-x}{1-\theta}$ e $-s'(x;\theta) = \frac{x}{\theta^2} + \frac{1-x}{(1-\theta)^2}$, de modo que tomar esperanças com $\mathbb{E}[x] = \theta$ fornece:
  $$I(\theta) = \frac{1}{\theta(1-\theta)}$$

<!--en:22f3b576-->
- **Gaussiana $\mathcal{N}(\mu, \sigma^2)$:** $I(\mu, \sigma) = \operatorname{diag}\bigl(\frac{1}{\sigma^2},\, \frac{2}{\sigma^2}\bigr)$, de modo que a NLL se curva duas vezes mais acentuadamente ao longo de $\sigma$ do que ao longo de $\mu$.

<!--en:5bef0488-->
- **Localização de Cauchy:** para $p(x\mid\theta) = \frac{1}{\pi(1+(x-\theta)^2)}$, definir $x-\theta = \tan\varphi$ fornece $s = \sin 2\varphi$ e $I(\theta) = \mathbb{E}[\sin^2 2\varphi] = \frac{1}{2}$.

<!--en:e7a80930-->
::: {.slide title="Verificando a Identidade da Informação via Autodiff"}

<!--en:641f1d8b-->
[Diferenciação Automática]{.kicker}

<!--en:fa75d2ec-->
Quando a integração em forma fechada é trabalhosa, a diferenciação automática por exemplo do escore e de sua derivada avalia diretamente ambas as formas da informação de Fisher em $10{,}000$ sorteios de Cauchy em $\theta^\star = 0$:

<!--en:baef6490-->
Embora a distribuição de Cauchy tenha caudas tão pesadas que sua média e sua variância não existem, seu escore $s(x;\theta) = \frac{2(x-\theta)}{1+(x-\theta)^2}$ é limitado em $[-1, 1]$, produzindo informação de Fisher finita $I = 0.5$ e reduzindo automaticamente o peso de outliers extremos.

<!--en:f1768641-->
::: {.slide title="Lendo Barras de Erro da Curvatura da NLL"}

<!--en:1b605a05-->
[Incerteza na Prática]{.kicker}

<!--en:7d5641f9-->
- **Regra da curvatura observada:** em $\hat{\theta} = 9/13$, $\ell''(\hat{\theta}) = 61.0 \implies \widehat{\mathrm{se}} = 1/\sqrt{61.0} = 0.128$.

<!--en:c9bd95c6-->
- **A moeda justa não é descartada:** o IC de $95\%$ $[0.44, 0.94]$ inclui $\theta = 0.5$; reduzir a semilargura para $\pm 0.05$ exige $n \approx 330$ lançamentos.

<!--en:0de79a1e-->
::: {.slide title="Consistência do Estimador de Máxima Verossimilhança"}

<!--en:82b1d939-->
[Convergência em Grandes Amostras]{.kicker}

<!--en:50bedfea-->
Antes de analisar flutuações em torno de $\boldsymbol{\theta}^\star$, precisamos garantir que $\hat{\boldsymbol{\theta}}_n \xrightarrow{P} \boldsymbol{\theta}^\star$ quando $n \to \infty$. Pela Lei dos Grandes Números, a NLL média empírica converge para a entropia cruzada populacional:

<!--en:5c798d68-->
- **Quatro condições para consistência:** (1) dados i.i.d. de $p_{\boldsymbol{\theta}^\star}$, (2) **identificabilidade** ($p_{\boldsymbol{\theta}} = p_{\boldsymbol{\theta}^\star} \implies \boldsymbol{\theta} = \boldsymbol{\theta}^\star$), (3) mínimo populacional bem separado e (4) **convergência uniforme** de $\frac{1}{n}\ell(\boldsymbol{\theta})$ sobre $\boldsymbol{\theta}$.

<!--en:c2688de7-->
- **Por que convergência pontual não basta:** a LGN vale em cada $\boldsymbol{\theta}$ fixo, mas garantir que o *minimizador* da curva aleatória convirja para o minimizador da curva limite exige convergência uniforme.

<!--en:5d79dd2f-->
- **Não identificabilidade em redes profundas:** permutar unidades ocultas ou reescalonar camadas ReLU altera $\boldsymbol{\theta}$ sem alterar a distribuição preditiva $p_{\boldsymbol{\theta}}(y \mid \mathbf{x})$.

<!--en:05a3ec98-->
::: {.slide title="Normalidade Assintótica do MLE"}

<!--en:817b730c-->
[A Dedução em Três Passos]{.kicker}

<!--en:70781d40-->
- **1. Linearizar o escore em $\boldsymbol{\theta}^\star$:** $0 = S_n(\hat{\theta}) \approx S_n(\theta^\star) + S_n'(\theta^\star)(\hat{\theta} - \theta^\star)$.

<!--en:b26529b7-->
- **2. TCL sobre LGN:** pelo TCL, $S_n(\theta^\star)/\sqrt{n} \xrightarrow{d} \mathcal{N}(0, I(\theta^\star))$; pela LGN, $-S_n'(\theta^\star)/n \xrightarrow{P} I(\theta^\star)$, resultando na variância $I / I^2 = 1/I$.

<!--en:e22043fe-->
::: {.slide title="Escore de Fisher no Modelo de Localização de Cauchy"}

<!--en:63718f6d-->
[Verificação Empírica]{.kicker}

<!--en:031c5195-->
- **Por que Newton puro falha em Cauchy:** longe do mínimo, a segunda derivada observada de Cauchy $\frac{2(1-u^2)}{(1+u^2)^2}$ torna-se negativa para $\lvert u\rvert > 1$, enviando passos de Newton ladeira acima.

<!--en:ad5f0517-->
- **Escore de Fisher:** substituir a curvatura observada pela curvatura esperada $nI = n/2 > 0$ fornece a atualização estável $\theta \leftarrow \theta + \frac{2}{n}S_n(\theta)$.

<!--en:42dc726c-->
- **Ótima aderência em $n = 100$:** ao longo de $4{,}000$ conjuntos de dados, o histograma de $\sqrt{n}(\hat{\theta} - \theta^\star)$ acompanha $\mathcal{N}(0, 1/I) = \mathcal{N}(0, 2)$ ($\mathrm{sd} \approx 1.40$–$1.47$ entre execuções contra o limite $\sqrt{2} \approx 1.41$).

<!--en:a07ce1bd-->
::: {.slide title="O Limite Inferior de Cramér–Rao e a Eficiência"}

<!--en:f9549d60-->
[Otimalidade do MLE]{.kicker}

<!--en:f1aa0b99-->
Pode algum estimador não viesado ($\mathbb{E}_\theta[\tilde{\theta}] = \theta$ para todo $\theta$) alcançar variância menor que $\frac{1}{nI(\theta)}$? Diferenciar $\int \tilde{\theta}(X)\,P(X \mid \theta)\,dX = \theta$ sob o sinal de integração com $\partial_\theta P = P\,S_n$ produz:

<!--en:62f80413-->
Elevar ambos os lados ao quadrado estabelece o **limite de Cramér–Rao** $\operatorname{Var}(\tilde{\theta}) \ge \frac{1}{nI(\theta)}$, provando que o MLE é **assintoticamente eficiente**. Comparar três estimadores de localização de Cauchy em nossos $4{,}000$ conjuntos de dados confirma a diferença:

<!--en:6cd224c6-->
::: {.slide title="Quando a Teoria Clássica do MLE Falha"}

<!--en:9424be2e-->
[Armadilhas Estatísticas e Má Especificação]{.kicker}

<!--en:f9943472-->
Cada condição de regularidade por trás da normalidade assintótica e do limite de Cramér–Rao pode falhar em problemas reais:

<!--en:4efaa4d9-->
- **Viés em amostras finitas e fronteiras:** o MLE da variância gaussiana divide por $n$ ($\mathbb{E}[\hat{\sigma}^2] = \frac{n-1}{n}\sigma^2$); em dados linearmente separáveis de regressão logística ou em lançamentos $\mathrm{HHH}$ da moeda, o ínfimo da NLL fica em $\pm\infty$ ou na fronteira.

<!--en:adc36530-->
- **Suporte dependente do parâmetro:** para $\mathrm{Uniform}(0, \theta)$, $\hat{\theta} = \max_i x_i$ converge à taxa $1/n$ em vez de $1/\sqrt{n}$, e $\frac{n+1}{n}\hat{\theta}$ atinge variância $O(1/n^2)$, superando a fórmula formal de Cramér–Rao porque a diferenciação sob o sinal de integração falha na fronteira móvel $x = \theta$.

<!--en:8a4aa2f4-->
- **Matriz de Fisher singular em redes ReLU:** reescalonar $(a_j, w_j) \mapsto (c a_j, w_j/c)$ deixa $a_j \mathrm{ReLU}(w_j x)$ invariante, criando autovalores nulos em $I(\boldsymbol{\theta})$ de modo que $I(\boldsymbol{\theta})^{-1}$ não existe.

<!--en:eb28f169-->
- **Má especificação e covariância sanduíche:** quando a lei verdadeira dos dados satisfaz $p_\star \notin \{p_{\boldsymbol{\theta}}\}$, o MLE converge para a projeção KL $\boldsymbol{\theta}^\dagger$, mas a variância do escore $\mathbf{B} = \mathbb{E}[s\,s^\top]$ deixa de coincidir com a curvatura esperada $\mathbf{A} = -\mathbb{E}[\nabla^2 \log p]$, produzindo a **covariância sanduíche de Huber–White** $\sqrt{n}(\hat{\boldsymbol{\theta}} - \boldsymbol{\theta}^\dagger) \xrightarrow{d} \mathcal{N}(\mathbf{0}, \mathbf{A}^{-1}\mathbf{B}\mathbf{A}^{-1})$.

<!--en:411ad2b6-->
::: {.slide title="Patologia em Pequenas Amostras e Estimação MAP"}

<!--en:ce677c5b-->
[Distribuições a Priori como Regularizadores]{.kicker}

<!--en:25920106-->
- **Colapso de contagem zero do MLE:** em $3$ caras ($\mathrm{HHH}$), $\hat{\theta}_{\mathrm{MLE}} = 3/3 = 1$, atribuindo NLL infinita ($-\log 0 = \infty$) à primeira coroa futura.

<!--en:772c6878-->
- **Regularização MAP:** uma distribuição a priori $\mathrm{Beta}(2,2)$ acrescenta $1$ cara virtual e $1$ coroa virtual, puxando $\hat{\theta}_{\mathrm{MAP}}$ para $4/5 = 0.80$ ($1.61$ nat em uma coroa futura).

<!--en:d94b19cb-->
::: {.slide title="Distribuições a Priori Gaussiana e de Laplace Geram Penalidades L2 e L1"}

<!--en:0be53040-->
[Decaimento de Pesos e Esparsidade]{.kicker}

<!--en:083e7f88-->
- **Distribuição a priori gaussiana $\to$ decaimento de pesos $L_2$:** uma distribuição a priori isotrópica $\theta_j \sim \mathcal{N}(0, \tau^2)$ soma $-\log p(\boldsymbol{\theta}) = \frac{1}{2\tau^2}\|\boldsymbol{\theta}\|_2^2 + \mathrm{const}$. Combinada com ruído gaussiano nos alvos $\mathcal{N}(\hat{y}_i, \sigma^2)$ e escalada por $\sigma^2 / n$:
  $$\frac{1}{n}\sum_{i=1}^n \frac{1}{2}(y_i - \hat{y}_i)^2 + \frac{\lambda}{2}\|\boldsymbol{\theta}\|_2^2, \quad \lambda = \frac{\sigma^2}{n\tau^2}$$

<!--en:3fd7ff2f-->
- **Distribuição a priori de Laplace $\to$ esparsidade $L_1$:** $p(\boldsymbol{\theta}) \propto e^{-\|\boldsymbol{\theta}\|_1 / s}$ soma $\frac{1}{s}\|\boldsymbol{\theta}\|_1$, cuja quina em $0$ leva pesos pequenos exatamente a zero.

<!--en:ed0b06e8-->
- **Desaparecimento assintótico:** quando $n \to \infty$ ou $\tau \to \infty$, $\lambda \to 0$ e a estimativa MAP converge de volta para o MLE.

<!--en:d960c3de-->
::: {.slide title="Distribuições a Priori Beta, Pseudocontagens e Reparametrização"}

<!--en:3f4ee11a-->
[Distribuições a Priori Conjugadas e Equivariância]{.kicker}

<!--en:d4ff8d2c-->
Multiplicar a verossimilhança da moeda $\theta^{n_H}(1-\theta)^{n_T}$ por uma distribuição a priori conjugada $\mathrm{Beta}(a,b)$ $\propto \theta^{a-1}(1-\theta)^{b-1}$ produz a distribuição a posteriori $\mathrm{Beta}(n_H + a,\, n_T + b)$ $\propto \theta^{n_H+a-1}(1-\theta)^{n_T+b-1}$:

<!--en:4ea2cc29-->
- **A suavização soma-um é uma média a posteriori:** sob a distribuição a priori uniforme $\mathrm{Beta}(1,1)$, a média a posteriori é a regra de sucessão de Laplace $\frac{n_H+1}{n+2}$, enquanto a estimativa MAP sob distribuição a priori uniforme é apenas o MLE bruto $\frac{n_H}{n}$ (que requer $\mathrm{Beta}(2,2)$ para atingir $\frac{n_H+1}{n+2}$).

<!--en:51a8ff31-->
- **A estimativa MAP não é invariante por reparametrização:** sob uma mudança de variáveis $\eta = g(\theta)$, a densidade a posteriori incorpora o fator jacobiano $\lvert d\theta / d\eta\rvert$. Uma distribuição a priori uniforme $\mathrm{Beta}(1,1)$ em $\theta$ torna-se a densidade logística $e^{-\eta}/(1+e^{-\eta})^2$ em log-chances $\eta = \log\frac{\theta}{1-\theta}$, deslocando a estimativa MAP para $9/13$ para $10/15 = 2/3$.

<!--en:422904c8-->
- **O MLE é equivariante:** como a verossimilhança não tem fator jacobiano, o MLE de $g(\theta)$ é sempre $g(\hat{\theta}_{\mathrm{MLE}})$.

<!--en:219d94cd-->
::: {.slide title="Teste de Conceitos: Máxima Verossimilhança, Fisher e MAP"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:a02997fc-->
1. **Tamanho amostral a partir da curvatura de Fisher:** uma moeda apresenta $9$ caras em $13$ lançamentos ($\hat{\theta} \approx 0.69$). Quantos lançamentos são necessários para reduzir o intervalo de confiança de $95\%$ $\hat{\theta} \pm 1.96/\sqrt{nI(\hat{\theta})}$ a uma semilargura de $\pm 0.05$?

<!--en:4bfd5378-->
2. **Três estimadores após $\mathrm{HHH}$:** para $3$ caras em $3$ lançamentos, quais são o MLE, a estimativa MAP sob $\mathrm{Beta}(2,2)$ e a média a posteriori sob $\mathrm{Beta}(1,1)$?

<!--en:8cc4f300-->
3. **Informação de Fisher mal especificada:** suponha que ajustemos um modelo de Poisson ($\operatorname{Var}(X) = \lambda$) a contagens superdispersas com média verdadeira $m = 4$ e variância $m + m^2/\alpha = 12$ ($\alpha = 2$). Por qual fator $(nI)^{-1}$ subestima $\operatorname{Var}(\hat{\lambda}_{\mathrm{MLE}})$?

<!--en:557b98b6-->
**Respostas:**

<!--en:a0a2d9b2-->
1. Igualar $1.96\sqrt{0.69(0.31)/n} = 0.05$ fornece $n = \frac{1.96^2 \cdot 0.2139}{0.05^2} \approx 329$ lançamentos — cerca de $25\times$ mais dados para encolher a barra de erro em $5\times$.

<!--en:e6e2f15a-->
2. $\hat{\theta}_{\mathrm{MLE}} = 1$; $\hat{\theta}_{\mathrm{MAP}} = \frac{3+2-1}{3+2+2-2} = \frac{4}{5}$; e $\mathbb{E}[\theta \mid X] = \frac{3+1}{3+1+1} = \frac{4}{5}$ (regra de sucessão de Laplace).

<!--en:d96ad901-->
3. O MLE de Poisson é $\bar{X}$, com variância verdadeira $12/n$, enquanto a informação de Fisher de Poisson $I = 1/\lambda$ prevê $4/n$ — subestimando a variância verdadeira por um fator de $1 + m/\alpha = 3$ (corrigido pela variância sanduíche $B/A^2$).

<!--en:1d771dd2-->
::: {.slide title="Resumo: Máxima Verossimilhança, Fisher e MAP"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:f932efc8-->
| Conceito | Forma matemática | Papel estatístico e no aprendizado profundo |

<!--en:a9205731-->
| **Log-verossimilhança negativa** | $\ell(\boldsymbol{\theta}) = -\sum_{i=1}^n \log p(x_i \mid \boldsymbol{\theta})$ | Evita underflow; transforma produtos em perdas aditivas por minilote |

<!--en:9993fdb3-->
| **Decomposição entropia–KL** | $\frac{1}{n}\ell(\boldsymbol{\theta}) = H(\hat{p}_{\mathrm{data}}) + D_{\mathrm{KL}}(\hat{p}_{\mathrm{data}} \,\|\, p_{\boldsymbol{\theta}})$ | O MLE minimiza a divergência KL direta acima do piso de entropia dos dados |

<!--en:94f674c7-->
| **Ruído $\to$ perda de treinamento** | $\mathcal{N}(\hat{y}, \sigma^2) \to \mathrm{MSE}$; $\mathrm{Laplace}(\hat{y}, s) \to \mathrm{MAE}$ | A escolha da função de perda codifica uma suposição sobre as caudas dos resíduos |

<!--en:700ebf4b-->
| **Escore e informação de Fisher** | $I(\boldsymbol{\theta}) = \operatorname{Var}[s] = -\mathbb{E}[\nabla^2 \log p(x \mid \boldsymbol{\theta})]$ | Conecta flutuações do gradiente à curvatura esperada da bacia de perda |

<!--en:dc4aaa96-->
| **Normalidade assintótica e CRLB** | $\sqrt{n}(\hat{\boldsymbol{\theta}} - \boldsymbol{\theta}^\star) \xrightarrow{d} \mathcal{N}\bigl(\mathbf{0}, I(\boldsymbol{\theta}^\star)^{-1}\bigr)$ | O MLE atinge o limite inferior de variância de Cramér–Rao quando $n \to \infty$ |

<!--en:21953d12-->
| **Estimação MAP** | $\operatorname{argmin}_{\boldsymbol{\theta}} [\ell(\boldsymbol{\theta}) - \log p(\boldsymbol{\theta})]$ | Distribuição a priori gaussiana gera decaimento de pesos $L_2$ ($\lambda = \frac{\sigma^2}{n\tau^2}$); Beta soma pseudocontagens |
