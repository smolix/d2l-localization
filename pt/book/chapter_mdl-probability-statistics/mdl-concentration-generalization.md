<!--en:55ea9050-->
# Desigualdades de Concentração

<!--en:007949ca-->
Sempre que reportamos a acurácia de teste de um modelo, estamos reportando uma medição feita em uma amostra finita. Na :numref:`sec_mdl-statistics`, associamos uma barra de erro a essa medição, $\pm1.96\,\hat\sigma/\sqrt n$, invocando o teorema central do limite. Essa aproximação gaussiana é conveniente e muitas vezes acurada, mas só é exata no limite $n\to\infty$, além de depender da substituição de um desvio padrão estimado $\hat\sigma$. Antes, na :numref:`sec_mdl-random_variables`, vimos uma cota que vale sem aproximações para todo $n$ finito, a desigualdade de Chebyshev, mas que se mostrou penosamente fraca. Isso nos deixa diante de uma pergunta natural: quão longe o erro em um conjunto de teste pode se afastar da verdade se quisermos uma garantia válida para o tamanho de amostra que realmente temos e que continue útil mesmo quando exigimos que quase nunca falhe?

<!--en:f30d535d-->
Para tornar essa lacuna concreta, considere um classificador que comete 830 erros em 10 000 imagens de teste, resultando em uma taxa de erro observada de 8.3%. A desigualdade de Chebyshev limita a probabilidade de a média de $n$ sorteios independentes afastar-se de sua esperança por $t$ ou mais por $\sigma^2/(nt^2)$. Como um resultado 0/1 tem variância no máximo $\sigma^2\leq\tfrac14$, Chebyshev garante que o erro verdadeiro está dentro de $\pm2.2\%$ em torno de 8.3% com 95% de confiança. Isso já é mais largo do que o intervalo gaussiano e, pior ainda, colapsa quando exigimos alta confiabilidade: peça uma garantia que falhe apenas uma vez em um milhão, e Chebyshev responde $\pm500\%$, o que não informa absolutamente nada. No entanto, a probabilidade verdadeira de uma média de resultados 0/1 afastar-se muito de sua esperança decai *exponencialmente* com $n$, e não como $1/n$. Uma cota que captura esse decaimento exponencial responde $\pm1.4\%$ a 95% de confiança e $\pm2.7\%$ a uma falha em um milhão.

<!--en:5d0fd0fb-->
O truque central por trás dessas cotas mais finas é surpreendentemente simples: aplicar a desigualdade de Markov não à própria média, mas à sua exponencial, o que transforma uma soma de termos independentes em um produto. Sergei Bernstein desenvolveu cotas desse tipo na década de 1920, Herman Chernoff usou o método em 1952 para medir quão rapidamente testes estatísticos se tornam confiáveis, e Wassily Hoeffding apresentou em 1963 a forma limpa usada em todo o aprendizado de máquina :cite:`Hoeffding.1963`.

<!--en:032028a3-->
Por que alguém pediria na prática uma garantia que falha apenas uma vez em um milhão? Na prática, raramente avaliamos apenas um modelo: um algoritmo de aprendizado compara muitos candidatos e mantém o melhor. Garantir que *nenhum* deles pareça bom por acaso exige uma probabilidade de falha minúscula para cada um, e somente uma cauda que encolhe exponencialmente torna isso viável em um tamanho de amostra realista, tema que desenvolveremos por completo na :numref:`sec_mdl-generalization-bounds`. Nesta seção, primeiro usamos cotas exponenciais de cauda para dimensionar um conjunto de teste para uma precisão desejada. Em seguida, aplicamos exatamente o mesmo maquinário às coordenadas de um vetor aleatório em $\mathbb{R}^d$, revelando dois fatos geométricos marcantes: um vetor gaussiano padrão em $\mathbb{R}^{784}$ quase sempre tem comprimento dentro de poucos pontos percentuais de 28, e duas direções aleatórias independentes são quase ortogonais. Ambos os fatos sustentam a inicialização de redes neurais e os embeddings em alta dimensão.

<!--en:a6ba4e13-->
Vale memorizar três resultados desta seção: o método de Chernoff :eqref:`eq_mdl-chernoff`, o intervalo de confiança de Hoeffding :eqref:`eq_mdl-hoeffding-interval` e a concentração da norma euclidiana :eqref:`eq_mdl-norm-concentration`.

<!--en:b33a5b84-->
## Cotas Exponenciais de Cauda

<!--en:807af3c1-->
O intervalo de confiança gaussiano é estreito porque as caudas gaussianas decaem como $e^{-z^2/2}$, uma taxa herdada do teorema central do limite e, portanto, garantida apenas no limite de $n$ grande. Queremos esse mesmo decaimento rápido combinado com uma garantia válida em todo tamanho finito de amostra. Antes de construir tal cota, vejamos quão aquém da verdade fica a desigualdade de Chebyshev.

<!--en:7e9d791b-->
### Taxa de Chebyshev

<!--en:5218419a-->
A cota de Chebyshev é simplesmente a desigualdade de Markov (:numref:`sec_mdl-random_variables`) aplicada a um desvio quadrático. Considere a média amostral $\bar X$ de $n$ sorteios independentes, cada um com média $\mu$ e variância finita $\sigma^2$. Como o desvio quadrático esperado é $\mathbb{E}[(\bar X-\mu)^2]=\textrm{Var}(\bar
X)=\sigma^2/n$, a desigualdade de Markov fornece

<!--en:cf6871db-->
Aqui a probabilidade de desvio encolhe apenas como $1/n$. Para reduzir a probabilidade de falha de $1$ para $10^{-6}$ em um desvio fixo $t$, precisamos aumentar o tamanho da amostra um milhão de vezes.

<!--en:fa242b33-->
Quão pequena é a probabilidade real de desvio? O cenário mais simples em que podemos calculá-la exatamente é o de uma moeda justa. Seja $\hat p$ a fração de caras em $n$ lançamentos independentes e perguntemos pela probabilidade de $\hat p$ afastar-se de $\tfrac12$ por $t=0.1$ ou mais. Cada lançamento tem variância $\tfrac14$, de modo que a cota de Chebyshev é $0.25/(0.01\,n)=25/n$. A probabilidade exata é uma soma de probabilidades binomiais, que avaliamos em escala logarítmica para que $n=5{,}000$ não sofra underflow para zero.

<!--en:92f4ff83-->
Em $n=1{,}000$, Chebyshev permite um desvio em um experimento a cada quarenta. Antes de ler a tabela, tente estimar com que frequência um tal desvio realmente ocorre.

<!--en:8384497e-->
Em $n=10$, a cauda exata é $0.75$, enquanto a cota, $2.5$, é trivial. Em $n=100$, a cota cai para $0.25$, cerca de quatro vezes o valor exato $0.057$. A partir desse ponto, as duas curvas se separam drasticamente. Em $n=1{,}000$, a cauda exata é $2.7\times10^{-10}$, ao passo que Chebyshev ainda permite $0.025$, oito ordens de grandeza maior; em $n=5{,}000$, a diferença já se ampliou para quarenta e duas ordens de grandeza. Cada aumento de dez vezes em $n$ apenas divide a cota de Chebyshev por dez, enquanto a cauda exata perde um número fixo de casas decimais a cada cem lançamentos: em escala logarítmica, ela desce ao longo de uma reta.

<!--en:6a2cf2c9-->
Infelizmente, a cota de Chebyshev não pode ser apertada sem supor mais sobre a distribuição. Como vimos na :numref:`sec_mdl-random_variables`, ela vale com igualdade para uma distribuição concentrada em três pontos, de modo que nenhuma cota apoiada unicamente na média e na variância pode melhorá-la em geral. Um lançamento de moeda, contudo, tem muito mais estrutura do que dois momentos finitos: seus valores são limitados, o que mantém pequenos também todos os seus momentos de ordem superior. Para explorar todos os momentos de uma só vez, recorremos à função geradora de momentos.

<!--en:964149b6-->
### O Método de Chernoff

<!--en:759d4665-->
Para ver como usar momentos de ordem superior, observe o que as desigualdades de Markov e de Chebyshev têm em comum. Suponha que uma função $g$ esteja em toda parte acima da indicadora $\mathbf 1\{x\geq t\}$, isto é, seja uma *majorante* da indicadora. Tomar esperanças fornece imediatamente $P(X\geq t)=\mathbb{E}[\mathbf 1\{X\geq t\}]\leq\mathbb{E}[g(X)]$. A desigualdade de Markov escolhe a majorante linear $g(x)=x/t$ para uma variável não negativa $X$, enquanto a de Chebyshev escolhe a quadrática $g(x)=(x/t)^2$ (aplicada ao desvio centrado $X-\mu$). Note agora que, para qualquer $\lambda>0$, a exponencial $e^{\lambda(x-t)}$ também fica acima da indicadora em toda a reta real. O painel (a) da :numref:`fig_mdl-conc-majorants` compara as três majorantes para uma variável não negativa $X$. Como a cota é simplesmente a média de $g(X)$, o que determina sua precisão é quão pequena $g$ permanece onde a massa de probabilidade de $X$ realmente se concentra.

<!--en:187c8f2f-->
![Uma cota de cauda é a esperança de uma função situada acima da indicadora. (a) Para um limiar $t=2$, a indicadora $\mathbf{1}\{x\geq t\}$ (preto) e três funções acima dela: $x/t$ de Markov, $(x/t)^2$ de Chebyshev e $e^{\lambda(x-t)}$ de Chernoff com $\lambda=1.5$. A saliência sombreada marca onde a massa de $X$ se concentra; cada cota é a média de sua função sob essa massa, e aumentar $\lambda$ torna a exponencial pequena ali. (b) O expoente de Chernoff $-\lambda nt+n\lambda^2/8$ para a média de $n=100$ moedas justas em $t=0.1$. Todo $\lambda>0$ fornece uma cota válida; a melhor, no mínimo $\lambda=4t$ da parábola, é $e^{-2}$.](../img/mdl-prob-conc-majorants.svg)

<!--en:f86ac4d1-->
A esperança dessa exponencial tem um nome padrão. A *função geradora de momentos* (MGF) de $X$ é $\mathbb{E}[e^{\lambda X}]$, vista como função de $\lambda$ onde quer que a esperança seja finita. Para uma moeda justa centrada em zero, $Z\in\{-\tfrac12,\tfrac12\}$, ela é simplesmente $\tfrac12(e^{\lambda/2}+e^{-\lambda/2})=\cosh(\lambda/2)$. A MGF é finita para todo $\lambda$ sempre que $X$ é limitada, mas é infinita para todo $\lambda>0$ quando a cauda direita decai apenas polinomialmente, como ocorre em uma variável $t$ de Student; para tais variáveis de cauda pesada, o método exponencial a seguir não se aplica.

<!--en:d407409d-->
Aplicar a desigualdade de Markov à variável aleatória não negativa $e^{\lambda X}$ fornece a cota em uma linha. Como $x\mapsto e^{\lambda x}$ é estritamente crescente para $\lambda>0$, o evento $\{X\geq t\}$ é idêntico a $\{e^{\lambda X}\geq e^{\lambda t}\}$, logo

<!--en:ac5d0580-->
Cada escolha de $\lambda>0$ produz uma cota superior válida; tomar o ínfimo apenas preserva a mais apertada delas. Essa receita em duas etapas é o *método de Chernoff*.

<!--en:e8e3cfd0-->
Há uma segunda razão, igualmente decisiva, pela qual a exponencial é a majorante certa. Quando $S=X_1+\cdots+X_n$ é uma soma de variáveis aleatórias independentes, $e^{\lambda S}=\prod_{i=1}^n e^{\lambda X_i}$ torna-se um produto de fatores independentes, e a esperança de um produto de variáveis independentes é o produto de suas esperanças:

<!--en:fe91d47f-->
Assim, a função geradora de momentos de uma soma fatora-se no produto das MGFs de suas parcelas, de modo que o logaritmo da cota de Chernoff se divide em uma soma de $n$ partes e escala linearmente com $n$. Nenhuma majorante polinomial goza dessa propriedade: $\mathbb{E}[S^4]$ não se fatora em um produto de quartos momentos. Tudo o que resta é limitar a MGF de uma única parcela.

<!--en:f7e3524a-->
### A Moeda Justa

<!--en:a275b2d1-->
Desenvolvamos o caso da moeda justa até o fim, pois esse exemplo mais simples já contém cada passo da demonstração geral. Um lançamento centrado $Z=X-\tfrac12$ assume os valores $\pm\tfrac12$ com igual probabilidade, de modo que sua MGF é $\mathbb{E}[e^{\lambda Z}]=\cosh(\lambda/2)$. Comparar termo a termo as séries de Taylor de $\cosh u$ e $e^{u^2/2}$ fornece

<!--en:0f0b4527-->
pois $(2k)!\geq2\cdot4\cdots(2k)=2^kk!$: apenas os fatores pares de $(2k)!$ já produzem $2^kk!$, e todo fator ímpar é pelo menos $1$. Fazendo $u=\lambda/2$, vemos que um único lançamento centrado satisfaz $\mathbb{E}[e^{\lambda Z}]\leq e^{\lambda^2/8}$ para todo $\lambda$. Em comparação, uma gaussiana $\mathcal N(0,\sigma^2)$ tem $\mathbb{E}[e^{\lambda X}]=e^{\lambda^2\sigma^2/2}$ (obtida completando o quadrado na integral), de modo que a MGF de uma moeda centrada nunca supera a de uma gaussiana com desvio padrão $\tfrac12$.

<!--en:45ee01a3-->
Considere agora $n$ lançamentos independentes. O evento $\hat p-\tfrac12\geq t$ equivale a $\sum_{i=1}^n Z_i\geq nt$, de modo que o método de Chernoff e a regra do produto fornecem

<!--en:11afdb44-->
O expoente é uma simples parábola em $\lambda$. O painel (b) da :numref:`fig_mdl-conc-majorants` traça seu gráfico para $n=100$ e $t=0.1$, caso em que vale $-10\lambda+12.5\lambda^2$. Qualquer $\lambda>0$ produz uma cota válida, por exemplo $e^{-0.875}\approx0.42$ em $\lambda=0.1$. A cota mais apertada fica no vértice da parábola, $\lambda=4t$, ponto em que o expoente se simplifica para $-4nt^2+2nt^2=-2nt^2$. Por simetria, a cauda inferior obedece à mesma cota, e somar as duas caudas resulta em

<!--en:c3a2cba4-->
A probabilidade de desviar-se por $t$ decai agora exponencialmente com $nt^2$. Em $n=100$ e $t=0.1$, isso fornece $2e^{-2}\approx0.27$, e em $n=1{,}000$ cai para $2e^{-20}\approx4.1\times10^{-9}$, uma melhora expressiva sobre o valor $0.025$ de Chebyshev.

<!--en:85d63a19-->
Por que a majorante exponencial funciona tão bem? No limiar $S=nt$, a função $e^{\lambda(S-nt)}$ vale $1$, enquanto na média $S=0$, onde quase toda a massa de probabilidade se concentra, ela encolhe para $e^{-\lambda nt}$, exponencialmente pequena em $n$. O que nos impede de levar $\lambda$ ao infinito é que a função cresce de forma íngreme para $S>0$, fazendo flutuações para cima receberem peso desproporcional. O produto das MGFs, limitado por $e^{n\lambda^2/8}$, mede essa penalidade, e o valor ótimo $\lambda=4t$ atinge o equilíbrio exato entre os dois efeitos.

<!--en:e45ea395-->
Observe que toda a dedução apoiou-se em apenas uma propriedade da moeda: a MGF de um lançamento centrado é limitada por $e^{\lambda^2/8}$, a MGF de uma gaussiana com desvio padrão $\tfrac12$, metade da amplitude da moeda. O lema de Hoeffding generaliza esse único passo, mostrando que *toda* variável aleatória confinada a um intervalo $[a,b]$ obedece à mesma cota com $(b-a)/2$ no lugar de $\tfrac12$.

<!--en:a77781d1-->
### Lema de Hoeffding e Desigualdade de Hoeffding

<!--en:3e396575-->
A perda em um conjunto de teste raramente se comporta como uma moeda justa. Uma taxa de erro de 8.3% comporta-se como uma moeda fortemente viesada, e uma perda truncada assume um contínuo de valores em vez de apenas $0$ e $1$. Gostaríamos que a cota exponencial da moeda justa valesse para *qualquer* variável aleatória limitada. O lema que garante isso é o principal passo técnico desta seção, e sua demonstração repousa sobre um fato elementar acerca de variâncias.

<!--en:fe825fae-->
**Proposição (variância de uma variável limitada).** *Se $Y$ assume valores em $[a,b]$, então $\textrm{Var}(Y)\leq(b-a)^2/4$, com igualdade quando $Y$ assume os valores $a$ e $b$ com probabilidade $\tfrac12$ cada.*

<!--en:63211349-->
**Demonstração.** A média minimiza o desvio quadrático esperado, pois $\mathbb{E}[(Y-c)^2]=\textrm{Var}(Y)+(\mathbb{E}[Y]-c)^2$ para toda escolha de centro $c$. Tomando $c=(a+b)/2$, cada ponto de $[a,b]$ dista no máximo $(b-a)/2$ do ponto médio, logo

<!--en:5a17d374-->
Ambas as desigualdades tornam-se igualdades quando $Y$ atribui massa igual aos dois extremos $a$ e $b$. $\blacksquare$

<!--en:a7424577-->
A moeda justa em $[0,1]$ é precisamente esse caso extremo, com variância $\tfrac14$. Com essa cota de variância em mãos, podemos demonstrar o lema de Hoeffding.

<!--en:ccf753de-->
**Proposição (lema de Hoeffding).** *Seja $X$ uma variável aleatória com $\mathbb{E}[X]=0$ assumindo valores em $[a,b]$. Então, para todo $\lambda\in\mathbb{R}$,*

<!--en:7fcdc6ac-->
**Demonstração.** Queremos mostrar que a log-MGF $\psi(\lambda)=\log\mathbb{E}[e^{\lambda X}]$ não cresce mais rápido do que a parábola $\lambda^2(b-a)^2/8$. Como $X$ é limitada, $\psi$ é finita e suave em toda a reta, o que nos permite diferenciar sob o sinal de esperança. Em $\lambda=0$, temos $\psi(0)=\log 1=0$ e

<!--en:acfe3fa8-->
Assim como para a função log-partição de uma família exponencial (:numref:`sec_mdl-exponential-family`), a segunda derivada de $\psi$ é uma variância. Defina a distribuição *inclinada* $q_\lambda$ reponderando a distribuição de $X$ por $e^{\lambda x}$ e normalizando. Sob $q_\lambda$, $\psi'(\lambda)$ é a média de $X$, e diferenciar mais uma vez fornece

<!--en:9158a2ab-->
De forma crucial, a inclinação exponencial apenas repondera pontos; ela nunca move massa para fora de $[a,b]$. Nossa cota de variância vale, portanto, para $q_\lambda$ em todo $\lambda$, fornecendo $\psi''(\lambda)\leq(b-a)^2/4$. O teorema de Taylor com resto de Lagrange conclui então a demonstração: para algum $\xi$ entre $0$ e $\lambda$,

<!--en:469c63e6-->
e exponenciar ambos os lados resulta na :eqref:`eq_mdl-hoeffding-lemma`. $\blacksquare$

<!--en:f9b74ef7-->
Em palavras, qualquer variável aleatória limitada e centrada tem função geradora de momentos não superior à de uma gaussiana com desvio padrão $(b-a)/2$. Para uma moeda centrada, $b-a=1$, de modo que o lema recupera imediatamente a cota $\cosh(\lambda/2)\leq e^{\lambda^2/8}$ que demonstramos por série de Taylor. Com esse único ingrediente estabelecido, nossa demonstração da moeda transfere-se literalmente para qualquer média de variáveis limitadas independentes.

<!--en:7be4ebfc-->
**Proposição (desigualdade de Hoeffding).** *Sejam $X_1,\ldots,X_n$ variáveis aleatórias independentes com $X_i\in[a,b]$, e seja $\bar X = \frac1n\sum_i X_i$. Então, para todo $t>0$,*

<!--en:1b9f371f-->
**Demonstração.** Seja $Z_i = X_i - \mathbb{E}[X_i]$. Cada $Z_i$ tem média zero e pertence a um intervalo de comprimento $b-a$, de modo que o lema de Hoeffding se aplica a cada termo. Para qualquer $\lambda>0$, o método de Chernoff :eqref:`eq_mdl-chernoff` e a regra do produto fornecem

<!--en:e2d7d4bc-->
Trata-se da mesma parábola que minimizamos para a moeda, com $(b-a)^2$ no lugar de $1$. Seu mínimo ocorre em $\lambda = 4t/(b-a)^2$, ponto em que o expoente vale $-2nt^2/(b-a)^2$. Aplicar o mesmo argumento a $-Z_i$ limita a cauda inferior pela mesma quantidade, e somar as duas caudas produz o fator $2$. $\blacksquare$

<!--en:50cf3031-->
Assim, a média amostral de $n$ variáveis limitadas independentes afasta-se de sua esperança por $t$ com probabilidade que decai exponencialmente com $nt^2$, sendo $t$ medido em unidades da amplitude $b-a$. Observe o que a cota *não* exige: nenhuma gaussianidade, nenhuma estimativa de variância e nenhum limite assintótico. Ela pede apenas limitação e independência, valendo para todo $n$ finito. A independência, porém, é uma exigência genuína: a cota não se aplica às amostras correlacionadas de uma cadeia de Markov.

<!--en:75e82ffc-->
Releia a demonstração e você notará que em nenhum momento precisamos que todos os intervalos tivessem o mesmo comprimento. Se as variáveis centradas independentes satisfazem $Y_i\in[a_i,b_i]$, o produto das cotas do lema de Hoeffding substitui $n(b-a)^2$ por $\sum_i(b_i-a_i)^2$, e a mesma minimização quadrática fornece

<!--en:c2053c1e-->
Colocaremos essa versão de amplitudes desiguais em ação logo adiante ao analisarmos direções aleatórias em altas dimensões.

<!--en:4443fb29-->
Traduzamos a desigualdade de Hoeffding em um tamanho prático de conjunto de teste. Para perdas em $[0,1]$, temos $b-a=1$, de modo que a probabilidade de falha é no máximo $\delta$ assim que $n\geq\log(2/\delta)/(2t^2)$. Para estimar uma taxa de erro dentro de $t=0.01$ com probabilidade de falha $\delta=0.05$, precisamos de $n\geq\log 40/(2\cdot10^{-4})=18{,}444.4$, ou seja, $18{,}445$ exemplos de teste. Esse é o valor citado na :numref:`chap_classification_generalization`, aproximadamente o dobro dos 9604 exemplos sugeridos pela aproximação gaussiana assintótica.

<!--en:0ef32e6d-->
De forma equivalente, igualar o lado direito da :eqref:`eq_mdl-hoeffding` a $\delta$ e explicitar $t$ fornece a forma de intervalo de confiança usada na prática: com probabilidade de pelo menos $1-\delta$,

<!--en:4feee026-->
Tal como no intervalo gaussiano $\hat\mu\pm1.96\,\hat\sigma/\sqrt n$, a semilargura encolhe à taxa $1/\sqrt n$, mas vem acompanhada de uma garantia estrita em amostras finitas.

<!--en:2398c3e5-->
Voltando ao nosso classificador com 830 erros em 10 000 imagens para $\delta=0.05$, Hoeffding fornece $\pm1.36\%$, em comparação com o intervalo gaussiano $\pm1.96\sqrt{0.083\cdot0.917/10^4}=\pm0.54\%$. Os dois diferem apenas em suas constantes: Hoeffding substitui o desvio padrão empírico $\hat\sigma=0.28$ por seu valor de pior caso $(b-a)/2=0.5$ e substitui o quantil gaussiano $1.96$ por $\sqrt{2\log(2/\delta)}=2.72$, tornando o intervalo $2.5$ vezes mais largo. Sempre que a dispersão real dos dados é muito menor do que sua amplitude total, Hoeffding é inevitavelmente conservador, uma lacuna que a desigualdade de Bernstein fechará logo abaixo.

<!--en:7e5e4b8f-->
Cabe perguntar se a constante $\tfrac18$ no lema de Hoeffding pode ser melhorada. Não pode: uma variável que atribui probabilidade $\tfrac12$ a cada extremo de $[a,b]$ atinge $\tfrac18$ até segunda ordem em $\lambda$ (Exercício :exref:`ex_mdl-concentration-generalization-random-signs`).

<!--en:58aa8009-->
### A Moeda Justa em Números

<!--en:489840b6-->
Vejamos quão próxima a cota de Hoeffding $2e^{-2nt^2}$ chega da cauda exata da moeda justa em $t=0.1$. Imprimimos ambas junto com sua razão e traçamos seus gráficos ao lado da cota de Chebyshev em função de $n$ em escala logarítmica.

<!--en:0cd3e47c-->
Em $n=10$, ambas as cotas excedem $1$ e não são informativas. Em $n=100$, o valor $0.25$ de Chebyshev é na verdade ligeiramente mais apertado do que o $0.27$ de Hoeffding: em amostras pequenas prevalecem as constantes líderes, e Chebyshev se beneficia por conhecer a variância exata $\tfrac14$. Assim que $n$ cresce, contudo, a taxa exponencial domina por completo. Hoeffding permanece dentro de um fator de 15 da cauda exata em $n=1{,}000$ e dentro de um fator de 57 em $n=5{,}000$.

<!--en:43ff527d-->
No gráfico logarítmico, a cauda exata e a cota de Hoeffding descrevem retas quase paralelas. O logaritmo da cota de Hoeffding cai $2t^2=0.02$ por lançamento, enquanto a cauda exata cai cerca de $0.0201$ por lançamento. Essa inclinação mais acentuada é a divergência de Kullback–Leibler $D_{\textrm{KL}}(0.6\|0.5)=0.6\log1.2+0.4\log0.8$ entre uma moeda viesada com probabilidade $0.6$ e uma moeda justa (:numref:`sec_mdl-divergences-distances`). Aplicar o método de Chernoff com a MGF exata de uma variável de Bernoulli recupera exatamente essa taxa (Exercício :exref:`ex_mdl-concentration-generalization-chernoff-coins`).

<!--en:c23553ef-->
É claro que, quando $n$ é minúsculo, nenhuma desigualdade pode criar evidência que não existe. Lembre-se da moeda da introdução do capítulo que deu cara 9 vezes em 13 lançamentos, um desvio de $t=2.5/13$ em relação a $\tfrac12$. A cota de Hoeffding para um tal desvio é $2e^{-2\cdot13\cdot(2.5/13)^2}=2e^{-0.96}\approx0.77$, o que não descarta nada. Mesmo a probabilidade binomial bilateral exata é $0.27$: treze lançamentos simplesmente não bastam para descartar uma moeda justa.

<!--en:d65dbf46-->
### Variáveis Subgaussianas e Subexponenciais

<!--en:d20055f8-->
O intervalo de Hoeffding para o nosso classificador de 8.3% ficou 2.5 vezes mais largo do que o intervalo gaussiano porque conhece apenas a amplitude de uma perda 0/1 e ignora sua pequena variância. A *desigualdade de Bernstein* incorpora ambas as informações.

<!--en:475564f9-->
**Proposição (desigualdade de Bernstein).** *Sejam $X_1,\ldots,X_n$ variáveis independentes com $\textrm{Var}(X_i)\leq\sigma^2$ e $|X_i-\mathbb{E}[X_i]|\leq M$. Então, para todo $t>0$,*

<!--en:0946fa8b-->
Mais uma vez, a demonstração segue o método de Chernoff :cite:`Boucheron.Lugosi.Massart.2013`, combinado a uma cota de MGF que acompanha tanto a variância quanto a amplitude (desenvolvida no Exercício :exref:`ex_mdl-concentration-generalization-bernstein`). Observe os dois regimes no denominador. Quando $t$ é pequeno, $\sigma^2$ domina $Mt/3$ e a cota comporta-se como uma cauda gaussiana com a variância *verdadeira* $\sigma^2$. Quando $t$ é grande, o termo linear $Mt/3$ passa a dominar e a cauda decai apenas exponencialmente com $t$, e não de forma gaussiana com $t^2$.

<!--en:c8dd9145-->
Quanto levar a variância em conta ajuda na prática? Considere um classificador com taxa de erro de 2% em $n=10{,}000$ exemplos de teste: cada perda 0/1 tem variância $\sigma^2=0.02\cdot0.98$, enquanto seu desvio centrado satisfaz $M=1$. Igualar o lado direito da :eqref:`eq_mdl-bernstein` a $\delta$ produz uma equação quadrática em $t$, a saber, $nt^2/(2(\sigma^2+t/3))=\log(2/\delta)$. A seguir, resolvemos essa equação quadrática para $\delta=0.05$ tanto para a taxa de erro de 8.3% quanto para a de 2%, ao lado de Hoeffding e do intervalo gaussiano, calculando tanto a estimativa plug-in (usando a taxa observada na variância) quanto uma versão integralmente garantida que explicamos logo após a saída.

<!--en:7e040978-->
Avaliar `half_widths(p, 10000)` nas taxas de erro de $8.3\%$ e $2.0\%$ compara as semilarguras resultantes de 95% de confiança entre os quatro métodos:

<!--en:743b7a97-->
Em uma taxa de erro de 2%, a semilargura plug-in de Bernstein encolhe para $\pm0.39\%$, contra $\pm1.36\%$ de Hoeffding: cerca de três vezes e meia mais apertada, e dentro de um fator de $1.4$ do valor gaussiano assintótico $\pm0.27\%$. Em 8.3% de erro, o ganho é menor, mas ainda substancial, reduzindo $\pm1.36\%$ para $\pm0.76\%$.

<!--en:8f5269f3-->
A rigor, esses dois números plug-in ($\pm0.39\%$ e $\pm0.76\%$) ainda não constituem garantias verdadeiras em amostras finitas. O código substituiu a taxa observada $\hat p$ na variância $p(1-p)$, ao passo que a desigualdade de Bernstein exige uma cota superior para a variância *verdadeira*, exatamente a mesma objeção plug-in que levantamos contra o intervalo gaussiano. Felizmente, corrigir isso custa pouco. Sempre que a cota vale, a taxa de erro verdadeira é no máximo $\hat p+t$, de modo que basta resolver a mesma equação usando a variância de pior caso $(\hat p+t)(1-\hat p-t)$. Iterar essa equação de ponto fixo (como faz a célula) desloca apenas ligeiramente as semilarguras, chegando aos valores integralmente garantidos $\pm0.43\%$ e $\pm0.79\%$. Isso fornece uma resposta precisa à nossa pergunta inicial: para o classificador com 830 erros em 10 000 imagens, sua taxa de erro verdadeira está a cerca de $0.8\%$ de 8.3% com 95% de confiança. Como modelos práticos costumam operar em taxas de erro de poucos pontos percentuais, cotas sensíveis à variância fazem uma diferença real.

<!--en:56216725-->
Olhando em perspectiva, a demonstração de Hoeffding apoiou-se em uma única propriedade das parcelas: suas funções geradoras de momentos eram limitadas pela de uma gaussiana. Dar nome a essa propriedade nos permite estender a mesma demonstração a variáveis aleatórias ilimitadas e esclarece exatamente onde ela deixa de valer. Uma variável aleatória $X$ é **subgaussiana** com *proxy de variância* $\sigma^2$ se sua MGF centrada nunca excede a de $\mathcal N(0,\sigma^2)$:

<!--en:6a7264a1-->
Qualquer variável subgaussiana tem caudas pelo menos tão leves quanto as de uma gaussiana: aplicar o método de Chernoff com $\lambda=t/\sigma^2$ fornece $P(|X-\mathbb{E}[X]|\geq t)\leq2e^{-t^2/(2\sigma^2)}$. Tenha em mente que $\sigma^2$ aqui é um *proxy*, não necessariamente a variância verdadeira. Comparar ambos os lados da :eqref:`eq_mdl-subgaussian` até segunda ordem em $\lambda$ mostra que o proxy nunca é menor que $\textrm{Var}(X)$, podendo ser bem maior: um resultado 0/1 com 2% de erro tem variância $0.0196$, mas o lema de Hoeffding fornece o proxy $\tfrac14$, razão exata pela qual o intervalo de Hoeffding era tão largo.

<!--en:7780d7b9-->
Três famílias padrão são subgaussianas. Uma gaussiana $\mathcal N(\mu,\sigma^2)$ tem proxy $\sigma^2$ com igualdade; qualquer variável em $[a,b]$ tem proxy $(b-a)^2/4$ pelo lema de Hoeffding; e um sinal aleatório uniforme $\xi\in\{-1,+1\}$ tem proxy $1$, pois $\mathbb{E}[e^{\lambda\xi}]=\cosh\lambda\leq e^{\lambda^2/2}$ por nossa comparação de séries anterior. Melhor ainda, a subgaussianidade é preservada por médias: se $X_1,\ldots,X_n$ são independentes com proxy $\sigma^2$, a regra do produto confere a $\bar X$ o proxy $\sigma^2/n$ e, portanto, $P(|\bar X-\mathbb{E}\bar X|\geq t)\leq2e^{-nt^2/(2\sigma^2)}$.

<!--en:32024fd7-->
Nem toda variável aleatória bem-comportada é subgaussiana, porém, e exatamente a próxima quantidade de que precisamos não o é. O quadrado do comprimento de um vetor gaussiano é uma soma de quadrados de gaussianas padrão e, para uma única gaussiana padrão $x$, completar o quadrado fornece

<!--en:ca5e4aed-->
enquanto a esperança diverge para infinito para todo $\lambda\geq\tfrac12$. Como a MGF explode em $\lambda=\tfrac12$, a :eqref:`eq_mdl-subgaussian` não pode valer para $x^2$ com nenhum proxy de variância: sua cauda direita decai como $e^{-t/2}$, devagar demais para uma cota gaussiana.

<!--en:b49dc61b-->
Ainda assim, uma cota de MGF com formato gaussiano *vale* em uma janela restrita em torno de $\lambda=0$. Dizemos que uma variável aleatória $X$ é **subexponencial** com parâmetros $(\nu,\alpha)$ se

<!--en:549b8bcd-->
Aqui $\nu^2$ atua como um proxy local de variância perto de $\lambda=0$, enquanto $1/\alpha$ fixa a semilargura da janela admissível, limitando quão grande pode ser o $\lambda$ escolhido pelo método de Chernoff. Na :numref:`subsec_mdl-thin-shell`, veremos que $x^2$ é subexponencial com $\nu=2$ e $\alpha=4$. Quando aplicamos o método de Chernoff a uma média de variáveis subexponenciais, a otimização divide-se naturalmente na fronteira dessa janela. Você pode pular a demonstração em uma primeira leitura; a próxima subseção utiliza apenas o enunciado.

<!--en:95c2ab41-->
**Proposição (cota de cauda subexponencial).** *Sejam $X_1,\ldots,X_n$ independentes e $(\nu,\alpha)$-subexponenciais. Então, para todo $t>0$,*

<!--en:a1ee5b0e-->
**Demonstração.** Para qualquer $0<\lambda\leq1/\alpha$, o método de Chernoff e a regra do produto limitam $P(\bar X-\mathbb{E}[\bar X]\geq t)$ por $\exp(-\lambda nt+n\lambda^2\nu^2/2)$. Quando $t\leq\nu^2/\alpha$, o minimizador irrestrito $\lambda=t/\nu^2$ cai dentro da janela e resulta em $e^{-nt^2/(2\nu^2)}$. Quando $t>\nu^2/\alpha$, esse minimizador cai fora da janela, de modo que truncamos $\lambda$ no maior valor admissível, $\lambda=1/\alpha$. O expoente torna-se $-nt/\alpha+n\nu^2/(2\alpha^2)$, que é no máximo $-nt/\alpha+nt/(2\alpha)=-nt/(2\alpha)$ porque $\nu^2/\alpha<t$. Combinar ambos os regimes fornece um expoente de no máximo $-\tfrac n2\min(t^2/\nu^2,t/\alpha)$. A cauda inferior segue de maneira idêntica usando $\lambda\in[-1/\alpha,0)$. $\blacksquare$

<!--en:f699a82d-->
O contraste com médias subgaussianas fica agora cristalino. Médias de variáveis limitadas ou subgaussianas exibem caudas do tipo gaussiano $e^{-ct^2}$ em todas as escalas. Já uma média subexponencial exibe essa mesma cauda gaussiana para desvios moderados abaixo de $\nu^2/\alpha$ e, mais adiante, faz a transição para uma cauda exponencial mais lenta $e^{-nt/(2\alpha)}$.

<!--en:45577ad9-->
## Probabilidade em Alta Dimensão

<!--en:b22ac90a-->
Até aqui, nossas cotas protegeram uma única média amostral. Considere agora um vetor aleatório em $\mathbb{R}^d$ com $d$ coordenadas independentes: tanto o quadrado de seu comprimento quanto seus produtos internos com outros vetores são somas sobre essas $d$ coordenadas. Desigualdades de concentração governam, portanto, a geometria do espaço de alta dimensão. Se você estiver começando a leitura neste ponto, precisará apenas de dois resultados da primeira metade da seção: a cota de cauda subexponencial :eqref:`eq_mdl-subexponential-tail` para quadrados de comprimentos e a cota de Hoeffding para amplitudes desiguais :eqref:`eq_mdl-hoeffding-unequal` para produtos internos.

<!--en:f7630263-->
### A Casca Fina

<!--en:1b2538e2-->
Sorteie um vetor gaussiano padrão $\mathbf x\sim\mathcal N(\mathbf 0,\mathbf
I_{784})$, que possui tantas coordenadas quanto uma imagem $28\times28$. Sua densidade de probabilidade é máxima na origem. Surpreendentemente, porém, a probabilidade de $\mathbf x$ cair a uma distância até 14 da origem (metade de seu comprimento típico) é de cerca de $10^{-110}$, a chance de uma soma de 784 quadrados de gaussianas padrão ser no máximo 196. Nenhuma amostra que você jamais possa sortear em um computador conterá um ponto sequer próximo da moda. Em vez disso, um sorteio típico tem norma $28.0\pm0.7$.

<!--en:99ae31b5-->
A explicação é que $\|\mathbf x\|^2=\sum_{i=1}^d x_i^2$ é uma soma de $d$ termos independentes, cada um com média $1$, de modo que $\|\mathbf x\|^2/d$ é simplesmente uma média amostral. Como $x_i^2$ é ilimitada, a desigualdade de Hoeffding não se aplica, mas nossa cota subexponencial resolve o problema de forma limpa.

<!--en:256dd178-->
**Proposição (concentração da norma).** *Seja $\mathbf x\sim\mathcal N(\mathbf 0,\mathbf I_d)$. Para todo $0<\varepsilon\leq 1$,*

<!--en:18b98dc0-->
**Demonstração.** O argumento avança em três passos curtos. Primeiro, uma comparação de séries de potências (Exercício :exref:`ex_mdl-concentration-generalization-chi-square-tail`) mostra que a MGF de um quadrado centrado, $e^{-\lambda}/\sqrt{1-2\lambda}$, satisfaz

<!--en:99c1f53d-->
Na terminologia da :eqref:`eq_mdl-subexponential`, $x_i^2$ é subexponencial com $\nu=2$ e $\alpha=4$. Segundo, aplicar a cota de cauda subexponencial :eqref:`eq_mdl-subexponential-tail` com $n=d$ e $t=\varepsilon$ fornece

<!--en:96f5249c-->
Terceiro, passamos da norma ao quadrado para a própria norma. Seja $z=\|\mathbf x\|/\sqrt d\geq0$. Sempre que $|z-1|\geq\varepsilon$, temos também $|z^2-1|=|z-1|\,(z+1)\geq\varepsilon$, uma vez que $z+1\geq1$. Assim, o evento relativo à norma está contido no evento relativo à norma ao quadrado e herda sua cota superior. $\blacksquare$

<!--en:cd78359b-->
Em resumo, a probabilidade de o comprimento de um vetor gaussiano padrão afastar-se de $\sqrt d$ por uma fração fixa decai exponencialmente com a dimensão $d$. Note que a restrição $\varepsilon\leq1$ é um artefato de limitar a norma *ao quadrado*, cuja cauda superior além de $\varepsilon=1$ decai apenas exponencialmente como $e^{-d\varepsilon/8}$ (Exercício :exref:`ex_mdl-concentration-generalization-chi-square-tail`). A própria norma conserva uma cauda gaussiana em todas as escalas: superar $(1+\varepsilon)\sqrt d$ força a norma ao quadrado acima de $(1+2\varepsilon+\varepsilon^2)d$, cuja probabilidade é no máximo $e^{-d\min(s,s^2)/8}$ com $s=2\varepsilon+\varepsilon^2$; como $s\geq\varepsilon^2$ e $s^2\geq4\varepsilon^2$, isso é no máximo $e^{-d\varepsilon^2/8}$.

<!--en:977f9d39-->
Qual é a espessura dessa casca de normas típicas? Como $\mathbb{E}[x^4]=3$, o quadrado de cada coordenada tem $\textrm{Var}(x^2)=3-1=2$, resultando em $\textrm{Var}(\|\mathbf x\|^2)=2d$. Linearizar a raiz quadrada em torno de $d$ fornece $\|\mathbf x\|\approx\sqrt d+(\|\mathbf x\|^2-d)/(2\sqrt d)$, de modo que o desvio padrão de $\|\mathbf x\|$ é aproximadamente $\sqrt{2d}/(2\sqrt d)=1/\sqrt2
\approx0.71$, independente da dimensão. De forma notável, uma gaussiana padrão em $\mathbb{R}^d$ concentra-se em uma casca fina de raio $\sqrt d$ cuja espessura permanece de ordem um, por maior que $d$ se torne.

<!--en:6576a568-->
Por que toda a massa de probabilidade fica tão longe da moda? A densidade conjunta $(2\pi)^{-d/2}e^{-\|\mathbf x\|^2/2}$ depende de $\mathbf x$ unicamente por meio de seu raio $r=\|\mathbf x\|$, enquanto a área superficial de uma esfera de raio $r$ cresce como $r^{d-1}$. Multiplicando densidade por área superficial, a distribuição do raio $\|\mathbf x\|$ é proporcional a $r^{d-1}e^{-r^2/2}$. Conforme $r$ cresce, o fator de volume $r^{d-1}$ explode enquanto a densidade $e^{-r^2/2}$ despenca; o produto atinge o pico onde a derivada de $(d-1)\log r-r^2/2$ se anula, isto é, em $r=\sqrt{d-1}$. O painel (a) da :numref:`fig_mdl-conc-shell` ilustra essa competição entre volume e densidade em $d=20$.

<!--en:9152077f-->
Em um ponto típico de norma $\sqrt d$, a densidade pontual vale $e^{-d/2}$ vezes seu valor na origem (um minúsculo $10^{-170}$ quando $d=784$), mas há tanta área superficial a mais no raio $\sqrt d$ que praticamente toda a massa vive ali. O painel (b) exibe a densidade exata de $\|\mathbf x\|$ de $d=2$ até $d=512$: os picos avançam para fora como $\sqrt d$, enquanto suas larguras permanecem fixas perto de $1/\sqrt2$.

<!--en:1fa91c78-->
![A casca fina. (a) Em $d=20$, a densidade gaussiana $e^{-r^2/2}$ cai com o raio $r$, o volume $r^{d-1}$ da casca no raio $r$ cresce, e seu produto, a densidade de $\|\mathbf{x}\|$, atinge o pico em $\sqrt{d-1}$, longe da origem onde a densidade é máxima; cada curva foi reescalonada para máximo 1. (b) A densidade exata de $\|\mathbf{x}\|$ para $\mathbf{x}\sim\mathcal{N}(\mathbf{0},\mathbf{I}_d)$ e $d=2,8,32,128,512$. Os centros deslocam-se para fora como $\sqrt{d}$; as larguras permanecem próximas de $1/\sqrt{2}$.](../img/mdl-prob-conc-shell.svg)

<!--en:214c2c2a-->
Observe que nossa cota captura o escalonamento exponencial em $d$, embora não o valor numérico exato. Uma norma abaixo de 14 em $d=784$ corresponde a $\varepsilon=\tfrac12$, para o qual a :eqref:`eq_mdl-norm-concentration` fornece $2e^{-784/32}=2e^{-24.5}\approx5\times10^{-11}$, em comparação com o valor exato $10^{-110}$. A constante $8$ no denominador é frouxa, mas a conclusão qualitativa — decaimento exponencial com $d$ — é certeira.

<!--en:1aa17ceb-->
### Quase Ortogonalidade de Direções Aleatórias

<!--en:eb86ec4c-->
Na :numref:`sec_mdl-geometry-linear-algebraic-ops`, vimos que o cosseno do ângulo entre um vetor unitário fixo e uma direção aleatória em $\mathbb{R}^d$ tem variância $1/d$. Combinado à desigualdade de Chebyshev, isso forneceu uma cauda fraca de ordem $1/(d\varepsilon^2)$. A concentração refina isso para uma cauda exponencial, o que por sua vez nos permite contar quantas direções aleatórias podem ser simultaneamente quase ortogonais.

<!--en:fb502286-->
Vetores de sinais aleatórios proporcionam o cálculo mais limpo. Fixe qualquer vetor unitário $\mathbf u$ e sorteie sinais uniformes independentes $x_i\in\{-1,+1\}$. Cada termo $u_ix_i$ do produto interno $\langle\mathbf x,\mathbf u\rangle$ tem média zero e pertence a $[-|u_i|,|u_i|]$, um intervalo de comprimento $2|u_i|$. Substituindo essas amplitudes em nossa cota de Hoeffding para amplitudes desiguais :eqref:`eq_mdl-hoeffding-unequal`, o denominador torna-se $4\sum_i u_i^2=4$, restando

<!--en:04f2e2e3-->
O produto interno de um vetor de sinais aleatórios com qualquer vetor unitário fixo permanece de ordem um com cauda gaussiana, pois as contribuições $\pm|u_i|$ em grande parte se cancelam. Enquanto isso, a norma de $\mathbf x$ é $\sqrt d$. Fazer $s=\varepsilon\sqrt d$ fornece imediatamente $P(|\cos(\mathbf x,\mathbf u)|\geq\varepsilon)\leq2e^{-d\varepsilon^2/2}$. Para um vetor gaussiano padrão $\mathbf x$, vale o mesmo comportamento: o produto interno $\langle\mathbf x,\mathbf u\rangle$ é ele próprio uma gaussiana padrão para todo vetor unitário $\mathbf u$, obedecendo portanto exatamente à mesma cauda $2e^{-s^2/2}$, e a casca fina mantém $\|\mathbf x\|$ dentro de poucos pontos percentuais de $\sqrt d$.

<!--en:db8defef-->
Com uma cauda exponencial em mãos, podemos controlar *muitos* pares ao mesmo tempo usando uma ferramenta adicional: a *cota da união*, segundo a qual a probabilidade de ocorrer ao menos um dentre vários eventos é no máximo a soma de suas probabilidades individuais, quer esses eventos sejam independentes ou não. Tome $m$ vetores independentes de sinais aleatórios. Eles formam $m(m-1)/2<m^2/2$ pares distintos, e cada par individual satisfaz $|\cos|\geq\varepsilon$ com probabilidade de no máximo $2e^{-d\varepsilon^2/2}$. Pela cota da união, a probabilidade de *algum* par exceder $\varepsilon$ é no máximo $m^2e^{-d\varepsilon^2/2}$. Consequentemente, com probabilidade de pelo menos $1-\delta$, todos os cossenos par a par ficam abaixo de $\varepsilon$ sempre que $m\leq\sqrt\delta\,e^{d\varepsilon^2/4}$. Em altas dimensões, é possível empacotar *exponencialmente* muitos vetores quase ortogonais em $\mathbb{R}^d$.

<!--en:86b3fd8e-->
Substituamos $d=784$ e $\delta=0.05$. Mesmo essa cota frouxa garante cerca de 570 direções com todos os $|\cos|<0.2$ par a par, e cerca de $10^7$ direções com todos os $|\cos|<0.3$ par a par. E essas são garantias de pior caso sobre todos os pares; um único par típico tem $|\cos|$ muito menor, em torno de $\sqrt{2/(\pi d)}\approx0.028$, o valor absoluto médio de uma gaussiana com desvio padrão $1/\sqrt d$.

<!--en:bd75c022-->
Naturalmente, embeddings aprendidos por redes neurais não são vetores aleatórios independentes, e é exatamente por isso que esse cálculo é útil. Em $d=784$, uma similaridade de cosseno de $0.3$ fica mais de oito desvios padrão ($1/\sqrt{784}=0.036$) acima do que direções aleatórias independentes produzem. Direções aleatórias servem, assim, como o modelo nulo contra o qual se mede estrutura geométrica genuína em embeddings treinados.

<!--en:09fdcf78-->
### A Casca Fina em Números

<!--en:d9c8a1a5-->
Como nossas cotas teóricas trazem constantes frouxas, meçamos diretamente os valores reais. Nosso argumento pela reta tangente prevê que o desvio padrão de $\|\mathbf x\|$ permanece próximo de $1/\sqrt2\approx0.71$ em toda dimensão $d$, enquanto a aproximação gaussiana prevê uma média de $|\cos|$ igual a $\sqrt{2/(\pi d)}$. A seguir, sorteamos 10 000 pares de vetores gaussianos padrão em $d=2,20,200,2000$ para testar ambas as previsões; repare que uma linha não coincidirá.

<!--en:5b86333e-->
Conforme previsto, o desvio padrão da norma fica perto de $0.65$ em $d=2$ e estabiliza-se logo em torno de $0.7$ dali em diante, mesmo enquanto a própria norma sobe de cerca de 1.3 para 45. A única linha que não acompanha a fórmula assintótica é $d=2$, em que a média de $|\cos|$ é cerca de $0.64$: no plano, o ângulo entre dois vetores isotrópicos é uniforme, fornecendo $\mathbb{E}|\cos\theta|=2/\pi$, ao passo que $\sqrt{2/(\pi d)}$ é uma aproximação de alta dimensão. De $d=20$ em diante, os valores medidos (cerca de $0.18$, $0.057$ e $0.018$) concordam com a fórmula dentro de poucos pontos percentuais.

<!--en:688000f7-->
Duas perguntas complementares tornam a geometria ainda mais vívida. Primeiro, que fração da massa de probabilidade reside dentro de 10% da norma típica, no interior da casca $(1\pm0.1)\sqrt d$? Segundo, distâncias euclidianas ainda separam pontos próximos de pontos distantes? Para medir a separação, calculamos o *contraste* de um ponto de consulta, $(d_{\max}-d_{\min})/d_{\min}$ ao longo de suas distâncias a 200 pontos aleatórios, e reportamos o contraste mediano sobre 100 consultas.

<!--en:951b702a-->
Em $d=2$, a casca de 10% captura apenas cerca de 15% da massa; em $d=20$, já captura cerca de 47%, e em $d=200$, cerca de 95%. Esses 95% batem com nossa estimativa pela reta tangente: em $d=200$, a razão $\|\mathbf x\|/\sqrt d$ tem desvio padrão $1/\sqrt{2d}=0.05$, de modo que $\pm0.1$ abrange dois desvios padrão para cada lado da média. Em $d=2000$, todos os 10 000 sorteios caem dentro da casca. Enquanto isso, o contraste mediano de distâncias despenca de cerca de 30 em $d=2$ (flutuando aproximadamente entre 25 e 40 de execução para execução) para cerca de 1.2, 0.27 e finalmente 0.08. Em $d=2000$, para uma consulta típica, o mais distante entre 200 pontos aleatórios está menos de 10% mais longe do que o mais próximo.

<!--en:01e0df53-->
### Consequências para o Aprendizado Profundo

<!--en:a56aa009-->
Três práticas padrão em aprendizado profundo apoiam-se diretamente nessa geometria em alta dimensão.

<!--en:abe06a5f-->
**Inicialização.** A inicialização de LeCun :cite:`LeCun.Bottou.Orr.ea.1998` amostra os elementos de uma matriz de pesos $d\times d$ de forma independente com variância $1/d$, e a inicialização de He :cite:`He.Zhang.Ren.ea.2015` utiliza variância $2/d$ para redes ReLU (:numref:`sec_numerical_stability`). A dedução clássica dessas escalas opera em esperança sobre todos os sorteios aleatórios dos pesos: na escala de LeCun, cada pré-ativação $\langle\mathbf w,\mathbf x\rangle$ tem variância $\|\mathbf x\|^2/d$, que a concentração da norma mantém próxima de $1$ para entradas cujas coordenadas têm variância unitária. Na prática, contudo, inicializamos e treinamos uma *única* rede, e não uma média sobre infinitas redes. A concentração nos diz quando essa esperança descreve de fato o nosso único sorteio.

<!--en:02bebd24-->
Para uma única camada ReLU inicializada segundo He com largura $d$, a razão $\rho=\|\mathbf h_k\|^2/\|\mathbf h_{k-1}\|^2$ entre normas de ativação ao quadrado tem média $1$ e variância $5/d$ (Exercício :exref:`ex_mdl-concentration-generalization-depth-norms`), de modo que uma camada perturba a norma ao quadrado em cerca de $\sqrt{5/d}$, ou aproximadamente 10% em $d=512$. Ao longo de $K$ camadas, essas flutuações multiplicativas somam-se em escala logarítmica, conferindo a $\log(\|\mathbf h_K\|^2/\|\mathbf h_0\|^2)$ uma variância de cerca de $5K/d$. A heurística da variância esperada descreve, portanto, uma rede típica apenas enquanto $K\ll d$. Em $K=50$ e $d=512$, a variância logarítmica atinge cerca de $0.5$, o que significa que a norma ao quadrado de uma rede inicializada típica já se desvia por um fator de dois para cima ou para baixo.

<!--en:a0a3b17d-->
**Distâncias e vizinhos mais próximos.** Para dois sorteios gaussianos padrão independentes, a diferença satisfaz $\mathbf x-\mathbf y\sim\mathcal N(\mathbf 0,2\mathbf I)$, de modo que a concentração da norma aplica-se diretamente a $(\mathbf x-\mathbf y)/\sqrt2$: cada distância par a par cai em $(1\pm\varepsilon)\sqrt{2d}$, exceto com probabilidade $2e^{-d\varepsilon^2/8}$. Aplicar a mesma cota da união que usamos para direções coloca *todas* as distâncias par a par entre $n$ pontos simultaneamente dentro dessa faixa estreita assim que $d\geq(8/\varepsilon^2)\log(n^2/\delta)$, um limiar que cresce apenas logaritmicamente com $n$. Quando todas as distâncias são quase iguais, os vizinhos mais próximo e mais distante diferem apenas por uma pequena margem relativa, exatamente como mostrou nosso experimento de contraste. Embeddings reais aprendidos preservam contraste significativo de distância apenas porque dados reais concentram-se perto de uma estrutura de dimensão muito mais baixa. Por outro lado, esse mesmo cálculo fornece uma ferramenta poderosa: uma projeção aleatória para $k$ dimensões preserva todas as distâncias par a par entre $n$ pontos assim que $k$ é da ordem de $\log n$, independentemente da dimensão ambiente (Exercício :exref:`ex_mdl-concentration-generalization-johnson-lindenstrauss`).

<!--en:95b9cd1a-->
**Códigos latentes.** Um decodificador generativo treinado sobre códigos latentes $\mathbf z\sim\mathcal N(\mathbf 0,\mathbf I_d)$ vê quase exclusivamente entradas cuja norma está próxima de $\sqrt d$. Tanto a média a priori (norma $0$) quanto o ponto médio da corda reta que liga dois códigos independentes (norma próxima de $\sqrt{d/2}$) ficam profundamente imersos no interior vazio onde o decodificador jamais foi treinado. Por essa razão, costuma-se interpolar entre códigos latentes na prática ao longo de um arco esférico em vez de uma linha reta, como ilustra a :numref:`fig_mdl-conc-slerp-vs-lerp` (Exercício :exref:`ex_mdl-concentration-generalization-latent-interpolation`).

<!--en:1812a590-->
![Duas maneiras de interpolar entre códigos latentes $\mathbf{z}_1,\mathbf{z}_2\sim\mathcal{N}(\mathbf{0},\mathbf{I}_d)$. (a) Ambos os códigos residem na casca fina de raio $\sqrt d$ (sombreada) e são quase ortogonais. A corda reta (lerp) corta pelo interior, e seu ponto médio tem norma próxima de $\sqrt{d/2}$; o arco esférico (slerp) permanece na casca. (b) A norma ao longo de cada caminho, dividida por $\sqrt d$, para um par aleatório em $d=512$.](../img/mdl-prob-conc-slerp-vs-lerp.svg)

<!--en:e1c7a56c-->
Resta uma limitação crucial. Todas as cotas desta seção protegem uma única quantidade fixada *antes* do sorteio dos dados. Um algoritmo de aprendizado, em contrapartida, inspeciona os dados e escolhe o melhor modelo dentre muitos candidatos *após* o fato, e a melhor dentre muitas moedas justas sempre parecerá viesada. Na :numref:`sec_mdl-generalization-bounds`, mostramos como estender desigualdades de concentração para levar em conta essa seleção.

<!--en:30ac03ff-->
## Resumo

<!--en:3b512fe2-->
Quão longe a média de $n$ termos independentes pode se afastar de sua esperança em um tamanho finito de amostra $n$? A desigualdade de Chebyshev fornece uma probabilidade de cauda que decai apenas como $1/n$, devagar demais quando precisamos de uma garantia que quase nunca falhe. O método de Chernoff aplica a desigualdade de Markov a $e^{\lambda X}$, transformando a função geradora de momentos de uma soma independente em um produto, e em seguida otimiza em $\lambda$. Combinado ao lema de Hoeffding, isso produz a cauda exponencial $2e^{-2nt^2}$ para perdas em $[0,1]$ e um intervalo de confiança em amostra finita com semilargura $\sqrt{\log(2/\delta)/(2n)}$; a desigualdade de Bernstein aperta substancialmente esse intervalo sempre que a variância é pequena em relação à amplitude. Aplicadas às $d$ coordenadas de um vetor aleatório, as mesmas ideias mostram que uma gaussiana padrão concentra-se em uma casca fina de raio $\sqrt d$ e espessura próxima de $1/\sqrt2$, e que exponencialmente muitas direções aleatórias são quase ortogonais par a par. Juntos, esses resultados indicam como dimensionar conjuntos de teste, quando heurísticas de inicialização valem para uma única rede treinada e como avaliar similaridades de cosseno e distâncias em embeddings de alta dimensão.

<!--en:2294243a-->
## Exercícios

<!--en:227e3d82-->
1. **Sinais aleatórios subgaussianos.** Um sinal aleatório $\xi$ assume os valores $-1$
   e $+1$ com probabilidade $\tfrac12$ cada, de modo que
   $\mathbb{E}[e^{\lambda\xi}]=\cosh\lambda\leq e^{\lambda^2/2}$.
    1. Conclua pelo método de Chernoff :eqref:`eq_mdl-chernoff` que a
       média $\bar\xi$ de $n$ sinais aleatórios independentes satisfaz
       $P(|\bar\xi|\geq t)\leq 2e^{-nt^2/2}$.
    1. O lema de Hoeffding :eqref:`eq_mdl-hoeffding-lemma` com $[a,b]=[-1,1]$
       também fornece um proxy de variância para $\xi$. Compare-o com a cota
       $\cosh\lambda\leq e^{\lambda^2/2}$. Expanda
       $\log\cosh\lambda=\lambda^2/2-\lambda^4/12+\cdots$ em torno de
       $\lambda=0$ e explique por que nenhuma constante menor que $\tfrac18$ pode
       substituir $\tfrac18$ na :eqref:`eq_mdl-hoeffding-lemma` para todas as
       variáveis limitadas.
   :exlabel:`ex_mdl-concentration-generalization-random-signs`

<!--en:125e54b9-->
1. **Interpolação latente.** Um modelo generativo decodifica códigos latentes
   $\mathbf z\sim\mathcal N(\mathbf 0,\mathbf I_d)$ com $d=512$. Sejam
   $\mathbf z_1,\mathbf z_2$ dois códigos independentes e
   $\mathbf z(\gamma)=(1-\gamma)\mathbf z_1+\gamma\mathbf z_2$ para
   $\gamma\in[0,1]$ sua interpolação linear.
    1. Encontre a distribuição de $\mathbf z(\gamma)$ e o valor aproximado
       de $\|\mathbf z(\gamma)\|$. Em qual $\gamma$ a norma é
       mínima?
    1. Use a :eqref:`eq_mdl-norm-concentration` para limitar a probabilidade de
       o ponto médio $\mathbf z(\tfrac12)$ ter norma de pelo menos $0.9\sqrt d$,
       isto é, alcançar a casca $(1\pm 0.1)\sqrt d$ na qual residem os códigos típicos.
       Em seguida, calcule a probabilidade exata, dada por
       $P(\chi^2_{512}\geq 2\cdot0.81\cdot512)$ para uma variável qui-quadrado
       com 512 graus de liberdade (`scipy.stats.chi2.sf`). Por quantas
       ordens de grandeza a cota é frouxa?
    1. A interpolação esférica :cite:`White.2016` substitui a corda pelo
       arco

       $$\tilde{\mathbf z}(\gamma)=\frac{\sin((1-\gamma)\theta)}{\sin\theta}\,\mathbf z_1+\frac{\sin(\gamma\theta)}{\sin\theta}\,\mathbf z_2,$$

       em que $\theta$ é o ângulo entre $\mathbf z_1$ e $\mathbf z_2$.
       Mostre que $\|\tilde{\mathbf z}(\gamma)\|=r$ para todo $\gamma$ quando
       $\|\mathbf z_1\|=\|\mathbf z_2\|=r$. Qual valor $\theta$ assume
       aproximadamente para $d=512$, e por quê?
   :exlabel:`ex_mdl-concentration-generalization-latent-interpolation`

<!--en:bc8f83f3-->
1. [code] **Cota de Chernoff para moedas.** ● Seja $\hat p$ a fração de
   caras em $n$ lançamentos independentes de uma moeda com viés $p$, e seja $a>p$.
    1. Aplique o método de Chernoff :eqref:`eq_mdl-chernoff` a $n\hat p$, cuja
       função geradora de momentos é $(1-p+pe^\lambda)^n$. Otimize em
       $\lambda$ e mostre que $P(\hat p\geq a)\leq e^{-n\,D_{\textrm{KL}}(a\|p)}$,
       em que
       $D_{\textrm{KL}}(a\|p)=a\log\frac ap+(1-a)\log\frac{1-a}{1-p}$.
    1. Mostre que $D_{\textrm{KL}}(a\|p)\geq 2(a-p)^2$ examinando a
       segunda derivada em relação a $a$, de modo que a cota do item (a) nunca é mais fraca
       do que um lado da cota de Hoeffding. Avalie ambos os expoentes para
       $p=\tfrac12$ e $a=0.6$.
    1. Adicione a cota bilateral $2e^{-n\,D_{\textrm{KL}}(0.6\|0.5)}$ como uma
       coluna à tabela da :numref:`subsec_mdl-tail-bounds-numerical`,
       para $n\in\{10,100,1000,5000\}$. A razão entre a cauda exata e essa
       cota ainda decresce com $n$. Como ela escala com $n$, e o que
       esse escalonamento revela sobre o fator perdido pelo método de Chernoff?
   :exlabel:`ex_mdl-concentration-generalization-chernoff-coins`

<!--en:4a53418c-->
1. **Cauda qui-quadrado.** ● A demonstração da :eqref:`eq_mdl-norm-concentration`
   apoia-se na cota :eqref:`eq_mdl-chi2-mgf` para $x^2-1$ com
   $x\sim\mathcal N(0,1)$, enunciada na demonstração sem dedução.
    1. Mostre que $\mathbb{E}[e^{\lambda(x^2-1)}]=e^{-\lambda}/\sqrt{1-2\lambda}$
       para $\lambda<\tfrac12$ completando o quadrado na integral
       gaussiana.
    1. Expanda $\log\mathbb{E}[e^{\lambda(x^2-1)}]$ em série de potências em
       $2\lambda$ e demonstre a :eqref:`eq_mdl-chi2-mgf`. A série começa no
       termo quadrático.
    1. A demonstração da :eqref:`eq_mdl-norm-concentration` toma
       $\lambda=\varepsilon/4$, admissível apenas para
       $\varepsilon\leq 1$. Para $\varepsilon>1$, faça $\lambda=\tfrac14$ e
       limite $P(\|\mathbf x\|^2\geq(1+\varepsilon)d)$. O resultado decai
       como $e^{-c\varepsilon^2}$ ou como $e^{-c\varepsilon}$ em
       $\varepsilon$, e a qual regime da
       :eqref:`eq_mdl-subexponential-tail` ele pertence?
   :exlabel:`ex_mdl-concentration-generalization-chi-square-tail`

<!--en:38ab07cc-->
1. [code] **Normas de ativação ao longo da profundidade.** ● Considere uma rede ReLU de
   largura $d$ e profundidade $K$ sem vieses,
   $\mathbf h_k=\mathrm{ReLU}(\mathbf W_k\mathbf h_{k-1})$, cujos pesos são
   sorteios independentes de $\mathcal N(0,2/d)$ (inicialização de He,
   :numref:`sec_numerical_stability`). Seja
   $\rho_k=\|\mathbf h_k\|^2/\|\mathbf h_{k-1}\|^2$. A maneira como tais normas flutuam
   com a profundidade e a largura foi analisada por :citet:`Hanin.Nica.2020`.
    1. Mostre que, dado $\mathbf h_{k-1}\ne\mathbf 0$, a razão $\rho_k$ tem a
       distribuição de $\frac2d\sum_{j=1}^d\mathrm{ReLU}(g_j)^2$ com
       $g_j\sim\mathcal N(0,1)$ independentes, qualquer que seja a direção de
       $\mathbf h_{k-1}$. Conclua que $\mathbb{E}[\rho_k]=1$ e
       $\textrm{Var}(\rho_k)=5/d$, usando $\mathbb{E}[g^2]=1$ e
       $\mathbb{E}[g^4]=3$.
    1. Escreva $\log(\|\mathbf h_K\|^2/\|\mathbf h_0\|^2)$ como uma soma de $K$
       termos independentes ($\rho_k=0$ tem probabilidade $2^{-d}$ por camada;
       ignore esse evento). Expanda $\log\rho$ até segunda ordem em torno de $1$ e preveja
       a média e a variância dessa soma em termos de $K/d$.
    1. Simule $1{,}000$ redes para cada largura $d\in\{32,128\}$ e profundidade
       $K\in\{1,10,50\}$, cada qual com uma nova entrada gaussiana padrão. Compare
       a média e a variância de $\log(\|\mathbf h_K\|^2/\|\mathbf h_0\|^2)$
       com o item (b), e reporte a média e a mediana da própria razão
       $\|\mathbf h_K\|^2/\|\mathbf h_0\|^2$. O cálculo de variância
       da :numref:`sec_numerical_stability` fornece
       $\mathbb{E}[\|\mathbf h_K\|^2/\|\mathbf h_0\|^2]=1$ em toda profundidade.
       Repita a execução em $K=50$ e $d=32$ várias vezes. Por que a
       média amostral sobre $1{,}000$ redes dispersa-se tão amplamente em torno de $1$? Por que
       a esperança não descreve uma rede típica nesse regime?
   :exlabel:`ex_mdl-concentration-generalization-depth-norms`

<!--en:2c6ee064-->
1. [code] **Projeções aleatórias preservam distâncias.** ● Seja
   $\mathbf A\in\mathbb{R}^{k\times d}$ uma matriz com elementos independentes $\mathcal N(0,1/k)$.
    1. Mostre que, para $\mathbf v\neq\mathbf 0$ fixo, a razão
       $\|\mathbf A\mathbf v\|^2/\|\mathbf v\|^2$ tem a distribuição de
       $\|\mathbf g\|^2/k$ com $\mathbf g\sim\mathcal N(\mathbf 0,\mathbf I_k)$,
       de modo que, pela :eqref:`eq_mdl-norm-concentration`,
       $P(|\|\mathbf A\mathbf v\|/\|\mathbf v\|-1|\geq\varepsilon)\leq
       2e^{-k\varepsilon^2/8}$. Dica: gire o sistema de coordenadas para que $\mathbf v$ fique
       ao longo do primeiro eixo.
    1. Para $n$ pontos, aplique o item (a) às $n(n-1)/2$ diferenças juntamente com uma cota
       da união. Mostre que todas as distâncias par a par são preservadas dentro de um
       fator $1\pm\varepsilon$ com probabilidade de pelo menos $1-\delta$ assim que
       $k\geq(8/\varepsilon^2)\log(n^2/\delta)$, uma cota que não
       depende de $d$. Esse é o lema de Johnson–Lindenstrauss. Avalie-o
       para $n=1{,}000$, $\varepsilon=0.3$ e $\delta=0.05$.
    1. Verifique-o em $1{,}000$ pontos gaussianos padrão em $d=2{,}000$.
       Projete para $k\in\{50,200,800\}$ e reporte a maior distorção
       $|\|\mathbf A(\mathbf x_i-\mathbf x_j)\|/\|\mathbf x_i-\mathbf x_j\|-1|$
       sobre todos os pares, junto com a flutuação típica
       $1/\sqrt{2k}$. Calcule as distâncias par a par a partir da matriz de Gram,
       $\|\mathbf x_i-\mathbf x_j\|^2=\|\mathbf x_i\|^2+\|\mathbf x_j\|^2-2\,
       \mathbf x_i^\top\mathbf x_j$, e não fazendo broadcasting de um
       array de $1{,}000\times1{,}000\times2{,}000$. Explique a razão entre
       os dois números a partir do número de pares. Já em $k=200$ a
       maior distorção fica abaixo de $\varepsilon=0.3$, enquanto o item (b) exigia um
       $k$ muito maior. Qual parte da cota é frouxa: a constante 8 ou
       o fator $\log n$?
   :exlabel:`ex_mdl-concentration-generalization-johnson-lindenstrauss`

<!--en:75b62b2d-->
1. **Desigualdade de Bernstein.** ● Seja $X$ centrada com $|X|\leq M$ e
   $\textrm{Var}(X)=\sigma^2$.
    1. Mostre que $\mathbb{E}[X^k]\leq\sigma^2M^{k-2}$ para $k\geq2$ e,
       portanto, que
       $\mathbb{E}[e^{\lambda X}]\leq1+\sigma^2(e^{\lambda M}-1-\lambda M)/M^2$
       para $\lambda>0$.
    1. Mostre que $e^u-1-u\leq u^2/(2(1-u/3))$ para $0\leq u<3$ comparando
       $u^k/k!$ com $(u^2/2)(u/3)^{k-2}$, isto é, usando
       $k!\geq2\cdot3^{k-2}$. Conclua, com $1+y\leq e^y$, que
       $\mathbb{E}[e^{\lambda X}]\leq\exp(\lambda^2\sigma^2/(2(1-\lambda M/3)))$
       para $0<\lambda<3/M$.
    1. Aplique o método de Chernoff a uma média de $n$ tais variáveis com
       $\lambda=t/c$, em que $c=\sigma^2+Mt/3$. Verifique que $\lambda<3/M$ e
       que $1-\lambda M/3=\sigma^2/c$, e conclua que o expoente vale
       exatamente $-nt^2/(2c)$, o que demonstra a :eqref:`eq_mdl-bernstein`.
    1. Mostre que o item (b) torna $X$ subexponencial no sentido da
       :eqref:`eq_mdl-subexponential` com $\nu^2=2\sigma^2$ e
       $\alpha=2M/3$.
    1. Com $n=10{,}000$ e $\delta=0.05$, mostre que a cota de Bernstein é
       mais fraca do que a de Hoeffding na variância de pior caso $\sigma^2=\tfrac14$
       de um resultado 0/1. Abaixo de qual variância ela vence, e a quais taxas
       de erro isso corresponde?
   :exlabel:`ex_mdl-concentration-generalization-bernstein`

<!--en:f64ec8df-->
[Discussões](https://d2l.discourse.group/t/36834)

<!--en:7d99d695-->
Desigualdades de Concentração e Medida em Alta Dimensão<br>**método de Chernoff · cotas de Hoeffding e Bernstein · caudas subgaussianas e subexponenciais · casca gaussiana fina · quase ortogonalidade**

<!--en:06612cd9-->
::: {.slide title="830 Erros em 10 000 Imagens: Podemos Confiar na Média?"}

<!--en:25d9aa8a-->
[Motivação e Problema Central]{.kicker}

<!--en:dab830e9-->
- **CLT assintótico ($\pm 0.54\%$ a $95\%$):** estreito, mas exato apenas quando $n \to \infty$ e dependente do valor plug-in $\hat{\sigma}$.

<!--en:c93660e1-->
- **Cauda polinomial de Chebyshev ($\sigma^2 / nt^2 \le \delta$):** fornece $\pm 2.24\%$ em $\delta = 0.05$ e explode para um inútil **$\pm 500\%$** em $\delta = 10^{-6}$.

<!--en:ee74bb73-->
- **Concentração exponencial (Hoeffding e Bernstein):** certifica **$\pm 1.36\%$** em $\delta = 0.05$ e **$\pm 2.69\%$** em $\delta = 10^{-6}$ (refinados por Bernstein sensível à variância para **$\pm 0.79\%$** e **$\pm 1.66\%$**).

<!--en:043e3df1-->
::: {.slide title="Por Que a Cauda Polinomial de Chebyshev Fica Aquém"}

<!--en:ef71b7c8-->
[Decaimento Polinomial vs. Exponencial]{.kicker}

<!--en:4d7da2fb-->
Aplicar a desigualdade de Markov ao desvio quadrático $(\bar{X} - \mu)^2$ produz a desigualdade de Chebyshev $P(\lvert\bar{X} - \mu\rvert \ge t) \le \frac{\sigma^2}{nt^2}$, que decai apenas como $1/n$. Comparar $25/n$ de Chebyshev com a cauda binomial exata $P(\lvert\hat{p} - 0.5\rvert \ge 0.1)$ para $n$ lançamentos de moeda justa expõe a lacuna:

<!--en:c56bfa83-->
- **Oito ordens de grandeza frouxa em $n = 1{,}000$:** a cauda exata é $2.7 \times 10^{-10}$, enquanto Chebyshev permite $2.5 \times 10^{-2}$; em $n = 5{,}000$, a diferença chega a $42$ ordens de grandeza.

<!--en:0c067d13-->
- **Por que dois momentos não bastam:** Chebyshev é exata para distribuições discretas de três pontos; superar $1/n$ exige explorar *todos* os momentos superiores simultaneamente via função geradora de momentos.

<!--en:d4f3ac01-->
::: {.slide title="O Método de Chernoff: Majorantes Exponenciais"}

<!--en:4493de6f-->
[Aproveitando Todos os Momentos de uma Só Vez]{.kicker}

<!--en:dc12ae90-->
- **Majorando a indicadora em degrau:** qualquer função não negativa $g(x) \ge \mathbf{1}\{x \ge t\}$ satisfaz $P(X \ge t) \le \mathbb{E}[g(X)]$. Markov usa $x/t$, Chebyshev usa $(x/t)^2$ e Chernoff usa $e^{\lambda(x-t)}$ para $\lambda > 0$:
  $$P(X \ge t) = P\bigl(e^{\lambda X} \ge e^{\lambda t}\bigr) \le \inf_{\lambda > 0}\, e^{-\lambda t}\,\mathbb{E}\bigl[e^{\lambda X}\bigr]$$

<!--en:9de8a3fa-->
- **Somas independentes fatoram-se em produtos:** para $X_1, \dots, X_n$ independentes com $S = \sum_{i=1}^n X_i$, vale $\mathbb{E}[e^{\lambda S}] = \prod_{i=1}^n \mathbb{E}[e^{\lambda X_i}]$, transformando o expoente em uma soma de $n$ termos.

<!--en:342228b7-->
::: {.slide title="Dedução Passo a Passo: A Cauda Exponencial da Moeda Justa"}

<!--en:b20cf19b-->
[Chernoff em Lançamentos Centrados de Moeda]{.kicker}

<!--en:7d72fb04-->
- **1. Cota da MGF de um único lançamento:** para $Z_i \in \{-\frac{1}{2}, +\frac{1}{2}\}$, vale $\mathbb{E}[e^{\lambda Z_i}] = \cosh(\lambda/2) \le e^{\lambda^2/8}$ porque $(2k)! \ge 2^k k!$.

<!--en:8ec68eeb-->
- **2. Fatorar e otimizar:** Chernoff aplicado a $\sum_{i=1}^n Z_i \ge nt$ fornece $\exp(-\lambda nt + n\lambda^2/8)$, minimizado no vértice $\lambda^* = 4t$ para resultar em $e^{-2nt^2}$.

<!--en:6eb220c6-->
::: {.slide title="Lema de Hoeffding para Variáveis Limitadas Gerais"}

<!--en:fa12bedd-->
[Limitando a Função Geradora de Cumulantes]{.kicker}

<!--en:5b9d4717-->
- **Variância máxima em $[a, b]$:** qualquer distribuição em $[a, b]$ satisfaz $\operatorname{Var}(Y) \le (b-a)^2/4$.

<!--en:0b1ddfec-->
- **Cota de curvatura inclinada:** a log-MGF $\psi(\lambda) = \log \mathbb{E}[e^{\lambda X}]$ satisfaz $\psi(0) = \psi'(0) = 0$ e segunda derivada $\psi''(\lambda) = \operatorname{Var}_{q_\lambda}(X) \le (b-a)^2/4$, de modo que o teorema de Taylor fornece $\psi(\lambda) \le \lambda^2(b-a)^2/8$.

<!--en:e9f994a0-->
::: {.slide title="Desigualdade de Hoeffding para Somas Independentes Limitadas"}

<!--en:d72cf239-->
[Garantia de Cauda em Amostras Finitas]{.kicker}

<!--en:1fa03902-->
Aplicar o método de Chernoff com o lema de Hoeffding a variáveis aleatórias independentes $X_1, \dots, X_n \in [a, b]$ e minimizar $-\lambda nt + \frac{n\lambda^2(b-a)^2}{8}$ em $\lambda^* = \frac{4t}{(b-a)^2}$ estabelece a **desigualdade de Hoeffding**:

<!--en:dc57133f-->
- **Zero hipóteses distribucionais além de limitação e independência:** vale em todo tamanho finito de amostra $n$ sem conhecer a variância verdadeira nem invocar o teorema central do limite.

<!--en:b67b4fff-->
- **Extensão para amplitudes desiguais:** quando variáveis centradas independentes satisfazem $Y_i \in [a_i, b_i]$, as cotas individuais de MGF multiplicam-se para substituir $n(b-a)^2$ por $\sum_{i=1}^n (b_i - a_i)^2$:
  $$P\Biggl(\Biggl\lvert\sum_{i=1}^n Y_i\Biggr\rvert \ge s\Biggr) \le 2\exp\!\left(-\frac{2s^2}{\sum_{i=1}^n (b_i - a_i)^2}\right)$$

<!--en:6a149c06-->
::: {.slide title="Dimensionando um Conjunto de Teste com o Intervalo de Confiança de Hoeffding"}

<!--en:a4984420-->
[Complexidade Amostral de Avaliação]{.kicker}

<!--en:d3343867-->
Igualar a probabilidade de falha $2\exp\bigl(-\frac{2nt^2}{(b-a)^2}\bigr) = \delta$ e explicitar seja a semilargura $t$, seja o tamanho de amostra $n$, fornece uma garantia estrita em amostras finitas com probabilidade de pelo menos $1 - \delta$:

<!--en:e3f67938-->
- **Dimensionamento de conjunto de teste de referência ($[a,b] = [0,1]$):** certificar uma taxa de erro dentro de $t = \pm 0.01$ ($1\%$) com $95\%$ de confiança ($\delta = 0.05$) exige $n = \frac{\log 40}{2 \cdot 10^{-4}} = 18{,}445$ exemplos de teste (cerca do dobro do número gaussiano assintótico $9{,}604$).

<!--en:8f711513-->
- **Custo logarítmico de confiança extrema:** elevar a confiabilidade de $\delta = 0.05$ para $\delta = 10^{-6}$ aumenta $\log(2/\delta)$ em menos de $4\times$ ($n = 72{,}544$ exemplos), ao passo que o escalonamento $1/\delta$ de Chebyshev exigiria $2.5 \times 10^9$ exemplos.

<!--en:75c18040-->
::: {.slide title="A Corrida das Caudas em Código: Binomial Exata vs. Hoeffding"}

<!--en:63718f6d-->
[Verificação Empírica]{.kicker}

<!--en:c461ed69-->
- **Decaimento exponencial paralelo:** em um eixo logarítmico, a cota de Hoeffding $2e^{-2nt^2}$ e a cauda binomial exata descrevem retas quase paralelas.

<!--en:2fc78b09-->
- **Taxa de decaimento por lançamento:** Hoeffding cai $2t^2 = 0.0200$ nats por lançamento, acompanhando a taxa KL exata de Cramér–Chernoff $D_{\mathrm{KL}}(0.6 \,\|\, 0.5) = 0.0201$ nats por lançamento com diferença inferior a $1\%$.

<!--en:7a92d8e3-->
- **Regime de $n$ pequeno ($n \le 13$):** para $9$ caras em $13$ lançamentos ($t = 2.5/13$), Hoeffding fornece $0.77$ e a cauda exata é $0.27$ — nenhuma desigualdade consegue fabricar evidência a partir de $13$ lançamentos.

<!--en:dae5ad76-->
::: {.slide title="Variáveis Aleatórias Subgaussianas e Proxies de Variância"}

<!--en:0478e0c1-->
[Generalizando Além do Suporte Limitado]{.kicker}

<!--en:ca128365-->
A demonstração de Hoeffding exigiu apenas que a MGF centrada fosse limitada por uma MGF gaussiana. Uma variável aleatória $X$ é **subgaussiana** com *proxy de variância* $\sigma^2$ se:

<!--en:c631f2bb-->
- **Famílias subgaussianas canônicas:** (1) $\mathcal{N}(\mu, \sigma^2)$ tem proxy $\sigma^2$ com igualdade; (2) qualquer variável limitada $X \in [a,b]$ tem proxy $\sigma^2 = (b-a)^2/4$ pelo lema de Hoeffding; (3) um sinal de Rademacher $\xi \in \{-1, +1\}$ tem proxy $\sigma^2 = 1$.

<!--en:26d0b8e1-->
- **Preservação sob médias:** se $X_1, \dots, X_n$ são independentes e $\sigma^2$-subgaussianas, então $\bar{X}$ é $(\sigma^2/n)$-subgaussiana e satisfaz $P(\lvert\bar{X} - \mathbb{E}[\bar{X}]\rvert \ge t) \le 2e^{-nt^2/(2\sigma^2)}$.

<!--en:af786b82-->
- **Por que $\sigma^2$ é um proxy:** expandir ambos os lados até $O(\lambda^2)$ mostra que $\operatorname{Var}(X) \le \sigma^2$; para uma perda $0/1$ com erro de $2\%$, $\operatorname{Var}(X) = 0.0196$ é $12.7\times$ menor do que o proxy de pior caso $1/4$ de Hoeffding.

<!--en:0aab8484-->
::: {.slide title="Por Que Quadrados de Gaussianas São Apenas Subexponenciais"}

<!--en:0142611c-->
[Cotas de MGF em Dois Regimes]{.kicker}

<!--en:19a017c3-->
- **Polo da MGF em $\lambda = 1/2$:** para $x_i \sim \mathcal{N}(0, 1)$, $\mathbb{E}[e^{\lambda(x_i^2 - 1)}] = e^{-\lambda}/\sqrt{1 - 2\lambda}$ explode em $\lambda \ge 1/2$, sendo portanto limitado por $e^{\lambda^2\nu^2/2}$ apenas dentro de $|\lambda| \le 1/\alpha$.

<!--en:37ac7479-->
- **Dois regimes de cauda:** cauda gaussiana irrestrita $e^{-nt^2/(2\nu^2)}$ para $t \le \nu^2/\alpha$ pequeno; cauda exponencial truncada na fronteira $e^{-nt/(2\alpha)}$ para $t > \nu^2/\alpha$ grande.

<!--en:297be539-->
::: {.slide title="Desigualdade de Bernstein: Explorando Variância Pequena"}

<!--en:3e831985-->
[Concentração Sensível à Variância]{.kicker}

<!--en:b1253bc2-->
Quando variáveis limitadas $\lvert X_i - \mathbb{E}[X_i]\rvert \le M$ também possuem variância pequena $\operatorname{Var}(X_i) \le \sigma^2 \ll M^2$, a **desigualdade de Bernstein** acompanha ambos os momentos para conectar os regimes subgaussiano e subexponencial:

<!--en:f1a42811-->
- **Fechando a lacuna até o CLT:** em uma taxa de erro de $2\%$ sobre $n = 10{,}000$ imagens, resolver a equação de ponto fixo com a variância verdadeira de pior caso $(\hat{p}+t)(1-\hat{p}-t)$ fornece uma semilargura estritamente garantida de **$\pm 0.43\%$** — mais de $3\times$ mais apertada do que os $\pm 1.36\%$ de Hoeffding.

<!--en:41b499c0-->
::: {.slide title="Paradoxo em Alta Dimensão: A Moda Vazia de uma Gaussiana"}

<!--en:8f65deb7-->
[Concentração de Medida em R^d]{.kicker}

<!--en:1ecc0192-->
- **Onde vive $\mathbf{x} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{784})$?** Embora a densidade $(2\pi)^{-d/2}e^{-\|\mathbf{x}\|^2/2}$ seja máxima na origem $\mathbf{0}$, a probabilidade de cair a uma distância até $14$ da origem é $\approx 10^{-110}$.

<!--en:28b6c3fe-->
- **Densidade vs. volume esférico:** integrar sobre cascas esféricas de raio $r = \|\mathbf{x}\|$ multiplica a densidade decrescente $e^{-r^2/2}$ pela área superficial explosiva $\propto r^{d-1}$:
  $$p(r) \propto r^{d-1}e^{-r^2/2}$$

<!--en:6e4a417a-->
- **A casca fina:** a densidade radial atinge o pico em $r_{\mathrm{mode}} = \sqrt{d - 1} \approx \sqrt{d}$. Em $d = 784$, praticamente toda a massa de probabilidade concentra-se em uma casca fina no raio $\sqrt{784} = 28.0 \pm 0.7$.

<!--en:a6f048e8-->
::: {.slide title="Teorema: Concentração da Norma Euclidiana"}

<!--en:6fd8061f-->
[A Cota da Casca Fina]{.kicker}

<!--en:36ddef04-->
Interpretar $\frac{1}{d}\|\mathbf{x}\|^2 = \frac{1}{d}\sum_{i=1}^d x_i^2$ como uma média amostral de $d$ quadrados gaussianos independentes transforma a geometria em alta dimensão em uma desigualdade de concentração:

<!--en:5f353713-->
1. **Coordenadas subexponenciais:** a expansão em série de potências mostra que $\mathbb{E}[e^{\lambda(x_i^2 - 1)}] = \frac{e^{-\lambda}}{\sqrt{1-2\lambda}} \le e^{2\lambda^2}$ para $\lvert\lambda\rvert \le \frac{1}{4}$, de modo que cada $x_i^2$ é $(\nu = 2, \alpha = 4)$-subexponencial.

<!--en:088875f2-->
2. **Concentração da norma ao quadrado:** aplicar nossa cota de cauda subexponencial com $n = d$ e $t = \varepsilon \le 1$ fornece $P\bigl(\bigl\lvert\frac{\|\mathbf{x}\|^2}{d} - 1\bigr\rvert \ge \varepsilon\bigr) \le 2\exp\bigl(-\frac{d}{2}\min(\frac{\varepsilon^2}{4}, \frac{\varepsilon}{4})\bigr) = 2e^{-d\varepsilon^2/8}$.

<!--en:fce6c448-->
3. **Da norma ao quadrado para a norma:** escrevendo $z = \|\mathbf{x}\|/\sqrt{d} \ge 0$, sempre que $\lvert z - 1\rvert \ge \varepsilon$ temos $\lvert z^2 - 1\rvert = \lvert z - 1\rvert(z + 1) \ge \varepsilon$, pois $z + 1 \ge 1$.

<!--en:1a7c2330-->
::: {.slide title="Espessura Constante da Casca em Todas as Dimensões"}

<!--en:4c33ac31-->
[Largura O(1) no Raio sqrt(d)]{.kicker}

<!--en:adabf65b-->
Qual é a espessura da casca em torno do raio $\sqrt{d}$? Como $\mathbb{E}[x_i^4] = 3$, cada coordenada ao quadrado tem variância $\operatorname{Var}(x_i^2) = 3 - 1 = 2$, logo $\operatorname{Var}(\|\mathbf{x}\|^2) = 2d$. Linearizar a raiz quadrada em torno de $d$ mostra que a espessura da casca independe da dimensão:

<!--en:2e9293c4-->
::: {.slide title="Quase Ortogonalidade de Vetores Aleatórios em Alta Dimensão"}

<!--en:9c71e6d5-->
[Ângulos em Alta Dimensão]{.kicker}

<!--en:d40c5224-->
- **Hoeffding com amplitudes desiguais:** para $\mathbf{u}$ unitário e sinais aleatórios $\mathbf{x} \in \{\pm 1\}^d$, $Y_i = u_i x_i \in [-|u_i|, |u_i|]$ tem $\sum (2|u_i|)^2 = 4$, mantendo $\langle\mathbf{x}, \mathbf{u}\rangle = O(1)$ enquanto $\|\mathbf{x}\| = \sqrt{d}$.

<!--en:14e713ce-->
- **Referência para embeddings ($d = 784$):** vetores aleatórios têm $\mathrm{sd}(\cos) = 1/\sqrt{784} = 0.036$ ($90^\circ \pm 2.1^\circ$), de modo que $\cos = 0.30$ é um sinal $>8\sigma$.

<!--en:3a081a62-->
::: {.slide title="Empacotando Exponencialmente Muitos Vetores Quase Ortogonais"}

<!--en:080ca3c6-->
[A Cota da União em R^d]{.kicker}

<!--en:6122c253-->
- **Capacidade ortogonal estrita vs. quase ortogonal:** a ortogonalidade estrita ($\cos = 0$) acomoda no máximo $m = d$ vetores em $\mathbb{R}^d$.

<!--en:0be357c1-->
- **Espaço exponencial em $\mathbb{R}^{784}$:** permitir $|\cos| < \varepsilon$ acomoda $m \approx 570$ vetores em $\varepsilon = 0.2$ e **$m \approx 10^7$ vetores** em $\varepsilon = 0.3$ ($\delta = 0.05$).

<!--en:0a1541d6-->
::: {.slide title="Colapso do Contraste de Distâncias Euclidianas Par a Par"}

<!--en:c7cd27e8-->
[Maldição da Dimensionalidade para Vizinhos Mais Próximos]{.kicker}

<!--en:0e182179-->
Para dois vetores gaussianos independentes $\mathbf{x}, \mathbf{y} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_d)$, sua diferença segue $\mathbf{x} - \mathbf{y} \sim \mathcal{N}(\mathbf{0}, 2\mathbf{I}_d)$, de modo que $\|\mathbf{x} - \mathbf{y}\| / \sqrt{2d}$ concentra-se em torno de $1$ com cauda $2e^{-d\varepsilon^2/8}$:

<!--en:23e97b6c-->
- **Todos os pontos aleatórios tornam-se equidistantes:** por uma cota da união sobre $\binom{n}{2}$ pares, todas as distâncias par a par entre $n$ pontos aleatórios caem em $(1 \pm \varepsilon)\sqrt{2d}$ assim que $d \ge \frac{8}{\varepsilon^2}\log(n^2/\delta)$. Em $d = 2000$, o mais distante dentre $200$ vizinhos aleatórios está apenas $8\%$ mais longe do que o mais próximo.

<!--en:a21608bc-->
::: {.slide title="Consequência 1: Inicialização de Pesos ao Longo da Profundidade"}

<!--en:d2b593aa-->
[Flutuações nas Inicializações de LeCun e de He]{.kicker}

<!--en:73ae2fbd-->
- **Flutuação em uma única camada:** sob a inicialização de He ($W_{ij} \sim \mathcal{N}(0, 2/d)$), uma camada ReLU de largura $d$ flutua por $\operatorname{sd}(\rho_k) = \sqrt{5/d} \approx 10\%$ em $d = 512$.

<!--en:94c20c94-->
- **Razão de aspecto $K/d$:** ao longo da profundidade $K$, $\operatorname{Var}\bigl(\log\frac{\|\mathbf{h}_K\|^2}{\|\mathbf{h}_0\|^2}\bigr) \approx \frac{5K}{d}$, exigindo $K \ll d$ (ou LayerNorm / conexões residuais) para evitar deriva de norma.

<!--en:3c004577-->
::: {.slide title="Johnson–Lindenstrauss e Arcos Latentes Esféricos"}

<!--en:3a8e1700-->
[Projeções Aleatórias e Interpolação Generativa]{.kicker}

<!--en:dabb05d0-->
- **Projeções de Johnson–Lindenstrauss:** uma matriz aleatória $\mathbf{A} \in \mathbb{R}^{k \times d}$ com elementos $\mathcal{N}(0, 1/k)$ preserva todas as distâncias par a par entre $n$ pontos dentro de $1 \pm \varepsilon$ assim que $k \ge \frac{8}{\varepsilon^2}\log\frac{n^2}{\delta}$ (independente de $d$).

<!--en:8d89c60e-->
- **Interpolação esférica (Slerp) vs. Lerp:** como $\mathbf{z}_1, \mathbf{z}_2 \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_d)$ têm norma $\approx \sqrt{d}$ e ângulo $\theta \approx 90^\circ$, seu ponto médio linear tem norma $\sqrt{d/2} \approx 0.71\sqrt{d}$ (caindo no interior vazio), ao passo que Slerp permanece na casca de treinamento $\sqrt{d}$.

<!--en:7defc6e1-->
::: {.slide title="Armadilha: Cotas para uma Única Média Falham Após Seleção"}

<!--en:112320e6-->
[A Ponte para a Convergência Uniforme]{.kicker}

<!--en:e7b1ad81-->
Toda desigualdade de concentração vista nesta seção (cotas de Hoeffding, de Bernstein e de norma subexponencial) repousa sobre uma hipótese crucial:

<!--en:364316d4-->
**A hipótese da variável fixa:** a variável aleatória cuja média é calculada (o classificador $f$ em um conjunto de teste ou o vetor $\mathbf{v}$ projetado) precisa ser escolhida e fixada **antes** de a amostra aleatória $S$ ser sorteada.

<!--en:52e80efc-->
- **O que acontece durante o treinamento e a seleção de modelos?** Um algoritmo de aprendizado inspeciona o conjunto de dados $S$, avalia milhares ou infinitas funções candidatas $f \in \mathcal{F}$ e seleciona a vencedora empírica $\hat{f} = \operatorname{argmin}_{f \in \mathcal{F}} \hat{R}_S(f)$.

<!--en:6309428f-->
- **Viés de seleção do mínimo:** mesmo que todo candidato tenha risco verdadeiro $R(f) = 0.5$, a melhor entre $1{,}000$ médias empíricas em $n = 100$ exemplos cai sistematicamente perto de $0.34$. Certificar uma escolha dependente dos dados $\hat{f}$ exige **convergência uniforme** sobre toda a classe $\mathcal{F}$ (§{sec_mdl-generalization-bounds}).

<!--en:6b26f071-->
::: {.slide title="Comparando Cotas de Cauda de Concentração"}

<!--en:c231a18c-->
[Markov, Chebyshev, Hoeffding, Bernstein, Subexponencial]{.kicker}

<!--en:09ad8349-->
- **Polinomial vs. exponencial:** Markov ($1/\delta$) e Chebyshev ($1/(\delta t^2)$) utilizam apenas um ou dois momentos e explodem para $\delta$ pequeno.

<!--en:2eca162f-->
- **Caudas exponenciais via MGF:** as cotas subexponencial, de Hoeffding e de Bernstein exploram todos os momentos por meio de $e^{\lambda X}$, fazendo o tamanho de amostra escalar logaritmicamente como $\log(2/\delta)$.

<!--en:ad068ac1-->
- **Sensibilidade à variância:** Bernstein substitui a amplitude de pior caso $(b-a)^2$ de Hoeffding pela variância verdadeira $\sigma^2$.

<!--en:650b2a69-->
::: {.slide title="Teste de Conceitos: Concentração e Altas Dimensões"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:9fe435dd-->
1. **Dimensionamento de conjunto de teste para $99\%$ de confiança:** usando a desigualdade de Hoeffding para uma perda de classificação $0/1$, quantos exemplos de teste retidos são necessários para garantir que a acurácia empírica fique dentro de $\pm 1\%$ ($t = 0.01$) da acurácia verdadeira com $99\%$ de confiança ($\delta = 0.01$)?

<!--en:2ccf0686-->
2. **Ponto médio da corda latente vs. casca:** dois vetores latentes independentes $\mathbf{z}_1, \mathbf{z}_2 \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{512})$ têm sua média linear calculada para formar o ponto médio $\mathbf{z}_{\mathrm{mid}} = \frac{1}{2}(\mathbf{z}_1 + \mathbf{z}_2)$. Quais são as normas euclidianas típicas de $\mathbf{z}_1$, $\mathbf{z}_2$ e $\mathbf{z}_{\mathrm{mid}}$?

<!--en:2c616021-->
3. **Por que Bernstein supera Hoeffding em taxas baixas de erro:** para um classificador com taxa de erro de $1\%$ em $n = 10{,}000$ imagens, por que o intervalo de confiança de Hoeffding é mais de $3\times$ mais largo do que o de Bernstein?

<!--en:557b98b6-->
**Respostas:**

<!--en:9f10097e-->
1. $n \ge \frac{\log(2/\delta)}{2t^2} = \frac{\log(200)}{2 \times 10^{-4}} \approx \frac{5.2983}{0.0002} = 26{,}492$ exemplos de teste.

<!--en:32922eda-->
2. Sorteios típicos têm $\|\mathbf{z}_1\| \approx \|\mathbf{z}_2\| \approx \sqrt{512} \approx 22.6 \pm 0.7$, enquanto $\mathbf{z}_{\mathrm{mid}} \sim \mathcal{N}(\mathbf{0}, \frac{1}{2}\mathbf{I}_{512})$ tem norma típica $\sqrt{256} = 16.0 \pm 0.5$, mais de $9$ desvios padrão da casca abaixo da casca de treinamento.

<!--en:6e025eb4-->
3. Hoeffding limita toda variável em $[0,1]$ usando o proxy de variância de pior caso $\sigma^2 = 1/4 = 0.25$ (atingido apenas em $p = 0.5$), ao passo que Bernstein usa a variância de Bernoulli verdadeira $\sigma^2 = 0.01 \times 0.99 \approx 0.01$, que é $25\times$ menor.

<!--en:9a38c6d0-->
::: {.slide title="Resumo: Concentração e Geometria em Alta Dimensão"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:f932efc8-->
| Conceito | Forma matemática | Papel estatístico e em aprendizado profundo |

<!--en:dd3c7004-->
| **Método de Chernoff** | $P(S \ge nt) \le \inf_{\lambda > 0} e^{-\lambda nt}\prod_{i=1}^n \mathbb{E}[e^{\lambda X_i}]$ | Transforma somas independentes em produtos de MGFs para decaimento exponencial |

<!--en:067ca1ef-->
| **Desigualdade de Hoeffding** | $\lvert\bar{X} - \mu\rvert \le (b-a)\sqrt{\frac{\log(2/\delta)}{2n}}$ c.p. $\ge 1-\delta$ | Barra de erro livre de distribuição em amostra finita; $\log(1/\delta)$ viabiliza cotas da união |

<!--en:1858ddd2-->
| **Desigualdade de Bernstein** | $P(\lvert\bar{X} - \mu\rvert \ge t) \le 2\exp\!\left(-\frac{nt^2}{2(\sigma^2 + Mt/3)}\right)$ | Aperta intervalos de confiança quando a variância do erro $\sigma^2 \ll (b-a)^2/4$ |

<!--en:c29b407a-->
| **Casca fina gaussiana** | $P\bigl(\bigl\lvert\frac{\|\mathbf{x}\|}{\sqrt{d}} - 1\bigr\rvert \ge \varepsilon\bigr) \le 2e^{-d\varepsilon^2/8}$; $\operatorname{sd}(\|\mathbf{x}\|) \approx \frac{1}{\sqrt{2}}$ | $\mathcal{N}(\mathbf{0}, \mathbf{I}_d)$ vive em uma casca de raio $\sqrt{d}$ e espessura $O(1)$; exige Slerp |

<!--en:ec227f4e-->
| **Quase ortogonalidade** | $P(\lvert\cos(\mathbf{x}, \mathbf{u})\rvert \ge \varepsilon) \le 2e^{-d\varepsilon^2/2}$ | Exponencialmente muitas ($e^{d\varepsilon^2/4}$) direções quase ortogonais cabem em $\mathbb{R}^d$ |

<!--en:e2b04a0d-->
| **Profundidade e projeções aleatórias** | $\operatorname{Var}\bigl(\log\frac{\|\mathbf{h}_K\|^2}{\|\mathbf{h}_0\|^2}\bigr) \approx \frac{5K}{d}$; JL $k \ge \frac{8}{\varepsilon^2}\log\frac{n^2}{\delta}$ | Explica por que a inicialização de He exige $K \ll d$ e por que projeções $O(\log n)$ preservam distâncias |
