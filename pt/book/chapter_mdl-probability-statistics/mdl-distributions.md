<!--en:347eb5bd-->
# Distribuições

<!--en:9c57a222-->
Na :numref:`sec_mdl-random_variables` e na :numref:`sec_mdl-joint-distributions`, desenvolvemos uma linguagem geral para quantidades aleatórias: funções massa de probabilidade, densidades, esperanças e variâncias. Todo modelo preditivo em aprendizado profundo fala essa linguagem, quer o declare explicitamente ou não. Um classificador binário produz um único número, a probabilidade de o rótulo ser 1. Um modelo de linguagem produz uma probabilidade para cada token de seu vocabulário, restrita a somar um. Uma rede de regressão prevê um número real e é treinada minimizando o erro quadrático. Em cada caso, o modelo escolhe implicitamente uma distribuição de probabilidade para seus rótulos, e essa escolha fixa a função de perda que ele minimiza. Quais são essas distribuições, de onde vêm e como calculamos suas médias e variâncias?

<!--en:24211856-->
Surpreendentemente, um único lançamento de moeda nos conduzirá por quase toda a resposta. Suponha que uma moeda dê cara 9 vezes em 13 lançamentos. Se a moeda for justa, quão incomum é esse resultado? Responder a essa pergunta exige a distribuição do número de caras em lançamentos repetidos, que vem a ser exatamente a mesma distribuição que governa quantos exemplos de teste um classificador acerta. Como veremos em breve, a probabilidade de observar 9 caras é de cerca de 9%.

<!--en:c4e90364-->
A ideia central desta seção é que um punhado de distribuições fundamentais nasce desse único lançamento de moeda. Contar caras ao longo de um número fixo de lançamentos produz a distribuição binomial. Tomar muitos lançamentos nos quais cada um raramente dá cara leva à distribuição de Poisson, e o tempo de espera até o próximo evento raro fornece a distribuição exponencial. Somar muitos lançamentos comuns e reescaloná-los produz a gaussiana. Como cada distribuição é construída a partir de peças mais simples, sua média e sua variância decorrem diretamente da construção, sempre por meio de um argumento curto e revelador.

<!--en:2ce2354e-->
Escolher a distribuição correta não é mera questão de notação. Um modelo de contagem cuja variância seja pequena demais, por exemplo, tornará enganosamente estreita toda barra de erro calculada a partir dele. Três resultados desta seção importam muito além dela: o limite de Poisson e seus tempos de espera, o teorema central do limite e a fórmula de condicionamento para vetores gaussianos. Em contrapartida, as distribuições uniforme discreta, Gama e de Laplace podem ser lidas rapidamente em uma primeira passagem.

<!--en:da4f12a7-->
A :numref:`fig_mdl-prob-family-tree` mapeia como as distribuições que estudaremos são construídas umas a partir das outras.

<!--en:3f030837-->
![Toda distribuição desta seção nasce de um único lançamento de moeda. Setas cheias constroem uma nova distribuição (por meio de uma soma, um tempo de espera, um sinal aleatório, um vetor de coordenadas ou probabilidades iguais), enquanto setas tracejadas tomam um limite conforme cresce o número de tentativas ou de pontos. As distribuições de Poisson e exponencial descrevem o mesmo fluxo de eventos, contados em janelas e cronometrados entre chegadas.](../img/mdl-prob-family-tree.svg)

<!--en:3ff3f687-->
## Distribuições Discretas

<!--en:c3ea68ea-->
Uma variável aleatória discreta assume valores em um conjunto enumerável, como $\{0,1\}$ ou $\{0,1,2,\dots\}$. Sua distribuição é especificada por uma função massa de probabilidade (pmf) $P(X=k)\ge0$ satisfazendo $\sum_k P(X=k)=1$. Sua média é $\mathbb{E}[X]=\sum_k k\,P(X=k)$, e sua variância é $\textrm{Var}(X)=\mathbb{E}[X^2]-\mathbb{E}[X]^2$. A :numref:`fig_mdl-prob-discrete-pmfs` antecipa as distribuições discretas que encontraremos nesta parte, avaliadas em nossos exemplos recorrentes.

<!--en:9b48a888-->
![Quatro funções massa de probabilidade nos exemplos recorrentes. Bernoulli$(9/13)$: um único lançamento de uma moeda ajustada à frequência observada de caras. Binomial$(13,\frac{1}{2})$: o número de caras em 13 lançamentos justos, com a haste laranja destacando $P(X=9)=715/8192\approx0.087$. Poisson$(4)$: requisições por minuto a um servidor a uma taxa média de quatro. Uma distribuição categórica sobre quatro classes produzida pelos logits $(2, 1, 0.1, -1)$, mostrada contra a probabilidade uniforme $1/4$. As distribuições binomial e de Poisson atingem o pico perto de suas médias ($6.5$ e $4$) e compartilham uma escala vertical; os dois painéis com menos resultados compartilham outra.](../img/mdl-prob-discrete-pmfs.svg)

<!--en:0c1a3cab-->
### Bernoulli

<!--en:ed5d7b19-->
A quantidade aleatória mais simples tem apenas dois resultados: uma moeda dá cara ou coroa, um usuário clica em um anúncio ou o ignora, um classificador acerta ou erra um exemplo. Um único número descreve por completo esse experimento: a probabilidade $p$ do resultado que rotulamos como $1$.

<!--en:c658080b-->
Uma variável aleatória de *Bernoulli* $X\sim\mathrm{Bernoulli}(p)$ assume o valor $1$ com probabilidade $p$ e $0$ com probabilidade $1-p$, com $0\le p\le1$. Ambos os casos combinam-se de modo compacto em uma única fórmula:

<!--en:7ae0cbce-->
Aqui o expoente funciona como uma chave seletora: quando $x=1$, a fórmula se reduz a $p$, e quando $x=0$, reduz-se a $1-p$.

<!--en:26c8eb14-->
Os momentos são fáceis de calcular (como na :numref:`sec_prob`). A média é simplesmente $\mathbb{E}[X]=1\cdot p + 0\cdot(1-p)=p$. Como $X$ assume apenas os valores $0$ e $1$, vale $X^2=X$, de modo que $\mathbb{E}[X^2]=p$ também. A variância é, portanto, $\textrm{Var}(X)=p-p^2=p(1-p)$, o produto das probabilidades dos dois resultados. Ela se anula quando o resultado é certo ($p=0$ ou $p=1$) e atinge seu máximo de $\tfrac14$ para uma moeda justa ($p=\tfrac12$).

<!--en:ea17f015-->
Em aprendizado profundo, um classificador binário produz uma estimativa $\hat p$ da probabilidade de o rótulo $y$ ser igual a $1$. Pela :eqref:`eq_mdl-bernoulli_pmf`, a log-probabilidade negativa que ele atribui ao rótulo observado é $-\log P(y)=-y\log\hat p-(1-y)\log(1-\hat p)$, que é a perda de *entropia cruzada binária*. Treinar um classificador com entropia cruzada binária equivale, portanto, a ajustar uma distribuição de Bernoulli a cada rótulo.

<!--en:4ae3db6c-->
Duas moedas diferentes aparecerão a seguir, e convém mantê-las distintas. Nossa pergunta inicial refere-se a uma moeda justa, $p=\tfrac12$. Já a moeda cuja probabilidade coincide com os dados observados tem $p=9/13\approx0.69$, e um único lançamento dela tem variância $\tfrac{9}{13}\cdot\tfrac{4}{13}\approx0.21$.

<!--en:1a7a39c2-->
### Binomial

<!--en:203c61d6-->
Voltando ao nosso enigma inicial, queremos conhecer a distribuição do número de caras em 13 lançamentos justos e, em particular, quão provável é observar 9.

<!--en:328d2b8d-->
Comecemos pelo menor caso não trivial: dois lançamentos. Os quatro resultados possíveis são TT, HT, TH e HH, fornecendo

<!--en:deeb9016-->
O fator $2$ em $P(X=1)$ conta as duas maneiras de dispor uma cara e uma coroa e, pela expansão binomial, as três probabilidades somam $(p+1-p)^2=1$.

<!--en:6f945cdb-->
Em geral, o número de caras em $n$ lançamentos é uma soma de $n$ variáveis indicadoras, uma por lançamento. Se os lançamentos $X_1,\dots,X_n$ são independentes e cada um segue $\mathrm{Bernoulli}(p)$ com o mesmo $p$, sua soma segue a distribuição *binomial*:

<!--en:cf7207ee-->
Há $\binom nk$ maneiras de escolher quais $k$ dentre os $n$ lançamentos dão cara e, por independência, cada ordenação específica tem probabilidade $p^k(1-p)^{n-k}$. Multiplicar o número de ordenações pela probabilidade de uma ordenação qualquer fornece a pmf binomial:

<!--en:f6b93e74-->
Para $n=2$, isso reproduz as três probabilidades acima. Para a nossa moeda justa, 9 caras em 13 lançamentos podem ocorrer em $\binom{13}{9}=715$ ordenações diferentes, cada uma com probabilidade $2^{-13}=1/8192$, logo

<!--en:4b907eb7-->
A probabilidade de observar 9 caras *ou mais* é $(715+286+78+13+1)/8192$, que vale $1093/8192\approx0.133$. Saber se uma probabilidade de cauda de $13.3\%$ basta para pôr em dúvida a honestidade da moeda é uma questão estatística que deixamos de lado por ora.

<!--en:c6670502-->
**Média e variância.** Calcular $\sum_k k\,P(X=k)$ diretamente a partir da pmf seria trabalhoso. Em vez disso, a representação por soma :eqref:`eq_mdl-binomial_sum` fornece ambos os momentos em uma linha. Como a esperança é linear para qualquer coleção de variáveis aleatórias, dependentes ou não,

<!--en:fac42b00-->
Para a variância, lembre-se da :numref:`sec_mdl-joint-distributions` de que variáveis independentes têm covariância zero, de modo que a variância de uma soma de variáveis *independentes* é a soma de suas variâncias:

<!--en:13817f08-->
Assim, $n$ lançamentos independentes têm $n$ vezes a média e $n$ vezes a variância de um único lançamento. Para 13 lançamentos justos, a média é $6.5$, a variância é $3.25$ e o desvio padrão é $\sqrt{3.25}\approx1.80$. Observar 9 caras nos coloca $(9-6.5)/1.80\approx1.4$ desvios padrão acima da média.

<!--en:ecfa16d2-->
Repare que as duas fórmulas de momentos apoiam-se em hipóteses distintas, uma diferença fácil de deixar passar. A média $np$ vale mesmo que os lançamentos sejam dependentes e, se o lançamento $i$ tiver sua própria probabilidade $p_i$, a média simplesmente se torna $\sum_i p_i$. A fórmula da variância, porém, depende criticamente da independência. Se os nossos 13 “lançamentos” fossem na verdade um único lançamento justo copiado 13 vezes, $X$ assumiria apenas os valores $0$ ou $13$, e sua variância seria $13^2\cdot\tfrac14=42.25$, treze vezes maior do que $np(1-p)$.

<!--en:69f88e04-->
**A razão sucessiva.** Avaliar a :eqref:`eq_mdl-binomial_pmf` diretamente envolve fatoriais, que sofrem overflow rapidamente quando $n$ é grande. Felizmente, podemos calcular toda a pmf sem um único fatorial examinando a razão entre probabilidades consecutivas, na qual todos os fatoriais se cancelam:

<!--en:c71fa8df-->
Essa razão tem um significado combinatório direto. Partindo de um conjunto com $k$ caras, podemos escolher qualquer uma das $n-k$ coroas restantes e invertê-la para cara; cada conjunto resultante com $k+1$ caras é alcançado de $k+1$ maneiras, e o fator $p/(1-p)$ troca a probabilidade de uma coroa pela de uma cara. Começar em $P(X=0)=(1-p)^n$ e multiplicar repetidamente por essa razão gera toda a pmf. Além disso, a razão excede $1$ enquanto $k+1<(n+1)p$ e cai abaixo de $1$ a partir daí, provando que a pmf binomial sobe suavemente até um único pico perto de sua média e depois decresce.

<!--en:f6012660-->
A recursão ocupa apenas três linhas de Python. Empacotamo-la como uma função reutilizável, já que compararemos tanto o limite de Poisson quanto o sino gaussiano contra ela mais adiante.

<!--en:96648dab-->
Como esperado, a recursão pelas razões reproduz $715/8192\approx0.0873$ e a probabilidade de cauda $0.1334$.

<!--en:151ade6a-->
### Poisson

<!--en:86ed125c-->
Muitas contagens do mundo real não possuem um limite superior natural $n$. Suponha que um servidor web receba requisições a uma taxa média de $\lambda=4$ por minuto, sem teto fixo sobre quantas podem chegar. Quão provável é um minuto completamente silencioso, ou uma rajada repentina de 10 ou mais requisições?

<!--en:aea28694-->
Para conectar isso ao nosso maquinário de lançamentos de moeda, imagine dividir o minuto em $n$ subintervalos minúsculos. Nosso modelo adota duas hipóteses simplificadoras: cada subintervalo é curto o bastante para que duas requisições nunca cheguem na mesma fatia, e as fatias atuam como tentativas independentes com igual probabilidade de chegada $4/n$. Sob essas hipóteses, a contagem total em um minuto segue $\mathrm{Binomial}(n,4/n)$. Sua média vale $n\cdot\tfrac4n=4$ para todo $n$, e sua variância $4(1-\tfrac4n)$ aproxima-se gradualmente de $4$. A probabilidade de um minuto silencioso é $(1-\tfrac4n)^n$, que vale $0.0115$ em $n=20$, $0.0169$ em $n=100$ e $0.0182$ em $n=1000$, convergindo para $e^{-4}\approx0.0183$. As probabilidades estabilizam-se à medida que as fatias ficam mais finas, apontando para uma distribuição limite limpa.

<!--en:74adbe0e-->
**Dedução do limite.** Considere $\mathrm{Binomial}(n,\lambda/n)$ para uma contagem fixa $k$ quando $n\to\infty$. Reescrever a pmf binomial explicita quatro fatores, três dos quais têm limites elementares:

<!--en:2231b7a7-->
O primeiro fator é um produto de $k$ frações que tendem cada qual a $1$; o terceiro é o limite clássico $(1-\lambda/n)^n\to e^{-\lambda}$ que define a função exponencial; e o último tende a $1$ porque $k$ é mantido fixo. O mesmo argumento vale para qualquer sequência de probabilidades de sucesso $p_n$ com $np_n\to\lambda$, já que $(1-p_n)^n\to e^{-\lambda}$ continua válido. Esse resultado é conhecido como a *lei dos eventos raros*, e os fatores remanescentes fornecem a pmf de *Poisson* com taxa $\lambda>0$:

<!--en:c042841d-->
Escrevemos $X\sim\mathrm{Poisson}(\lambda)$. Sempre que uma contagem surge de muitas oportunidades independentes, cada uma individualmente improvável, com total esperado fixo $\lambda$, aparece a distribuição de Poisson. Suas probabilidades somam um imediatamente pela série de Taylor $\sum_{k\ge0}\lambda^k/k!=e^{\lambda}$.

<!--en:6e361b0a-->
**Média e variância.** Podemos ler ambos os momentos diretamente da pmf. Na soma para $\mathbb{E}[X]$, o termo $k=0$ se anula, o fator $k$ cancela-se com $k!$, e deslocar o índice para $j=k-1$ deixa a probabilidade total de uma variável de Poisson:

<!--en:41a10812-->
Aplicar exatamente o mesmo truque a $k(k-1)$ fornece $\mathbb{E}[X(X-1)]=\lambda^2$, de onde decorre a variância:

<!--en:fb21a712-->
Uma marca definidora da distribuição de Poisson é a igualdade entre sua média e sua variância. Para o nosso servidor web, $P(X=0)=e^{-4}\approx0.018$, $P(X=4)=\tfrac{4^4}{4!}e^{-4}\approx0.195$ e $P(X\ge10)\approx0.008$: um minuto silencioso ocorre aproximadamente uma vez por hora, e uma rajada de dez ou mais requisições cerca de uma vez a cada duas horas. Essa igualdade entre média e variância também constitui um diagnóstico preciso. Se contagens observadas de requisições ao longo de muitos minutos exibem variância várias vezes maior do que a média, então ao menos uma de nossas hipóteses de modelagem falhou (talvez o tráfego oscile ao longo da hora, ou requisições disparem requisições subsequentes em cascata), e barras de erro obtidas de um modelo de Poisson serão perigosamente estreitas. O remédio padrão, permitir que a própria taxa de Poisson seja aleatória, é explorado no Exercício :exref:`ex_mdl-distributions-gamma-poisson-mixture`.

<!--en:4798a581-->
**O processo de Poisson.** Estender nossa imagem de fatiamento por toda a linha do tempo com taxa $\lambda$ por unidade de tempo fornece um modelo de eventos chegando em tempo contínuo. Qualquer janela de comprimento $t$ contém $nt$ fatias, de modo que sua contagem de eventos é $\mathrm{Binomial}(nt,\lambda/n)$, que converge para $\mathrm{Poisson}(\lambda t)$. Janelas disjuntas provêm de fatias disjuntas, tornando independentes suas contagens. Esse fluxo de eventos em tempo contínuo é o *processo de Poisson* com taxa $\lambda$. Na próxima parte, veremos que os tempos de espera entre seus eventos seguem a distribuição exponencial.

<!--en:c30b6d84-->
Assim como a binomial, a pmf de Poisson obedece a uma razão sucessiva simples, $P(X=k+1)/P(X=k)=\lambda/(k+1)$. Usemo-la para calcular as probabilidades de nosso servidor e conferir os momentos contra $100{,}000$ minutos simulados.

<!--en:17082123-->
As contagens simuladas apresentam média e variância bem próximas de $4$.

<!--en:a2115e8a-->
**O limite da binomial para Poisson.** Quão rapidamente $\mathrm{Binomial}(n,4/n)$ converge para $\mathrm{Poisson}(4)$? Sobreponhamos suas pmfs e meçamos a discrepância usando a *distância de variação total*, $\tfrac12\sum_k|P_{\mathrm{Bin}}(k)-P_{\mathrm{Poi}}(k)|$, que equivale à maior diferença entre as probabilidades atribuídas pelas duas distribuições a qualquer evento.

<!--en:05ec967c-->
Em $n=5$, a binomial não pode ultrapassar cinco requisições e seu pico fica visivelmente alto demais. Já em $n=100$, as duas pmfs são visualmente indistinguíveis. A distância de variação total cai de $0.056$ em $n=20$ para $0.010$ em $n=100$ e $0.001$ em $n=1000$, encolhendo aproximadamente na proporção de $1/n$.

<!--en:eac65fb9-->
### Categórica e Multinomial

<!--en:9d7d123a-->
Um classificador com $K$ classes, ou um modelo de linguagem prevendo o próximo token de um vocabulário, escolhe entre mais de dois resultados. A distribuição categórica é simplesmente uma moeda de $K$ faces.

<!--en:b7e518eb-->
Uma variável aleatória *categórica* assume valores em $\{1,\dots,K\}$ com probabilidades especificadas por um vetor $\mathbf p=(p_1,\dots,p_K)$, em que $p_k\ge0$ e $\sum_k p_k=1$:

<!--en:d36501a7-->
Quando $K=2$, isso se reduz à distribuição de Bernoulli. Em redes neurais, raramente prevemos probabilidades diretamente; em vez disso, a rede produz escores reais irrestritos $z_1,\dots,z_K$ chamados *logits* e os converte em uma distribuição categórica por meio da função *softmax*:

<!--en:4eca3589-->
Exponenciar garante que todo elemento seja positivo, e dividir pela soma assegura que somem um. Por exemplo, os logits $\mathbf z=(2,1,0.1,-1)$ produzem $\mathbf p\approx(0.638,0.235,0.095,0.032)$. Escrevendo a classe verdadeira como um vetor one-hot $\mathbf y$, a log-probabilidade negativa atribuída ao rótulo observado é $-\log p_y=-\sum_k y_k\log p_k$, que é a perda de *entropia cruzada softmax* da :numref:`subsec_softmax-regression-loss-func`. Assim como a entropia cruzada binária ajusta uma distribuição de Bernoulli, a entropia cruzada softmax ajusta uma distribuição categórica a cada rótulo.

<!--en:ce7e4082-->
**A uniforme discreta.** A distribuição categórica mais simples atribui a mesma probabilidade a cada resultado. Em $\{1,\dots,n\}$ com $p_k=1/n$, trata-se da distribuição *uniforme discreta* $\mathrm{Unif}\{1,\dots,n\}$: um dado justo, ou um índice sorteado uniformemente ao acaso. Sua média e sua variância decorrem das somas padrão $\sum_{i=1}^n i=\tfrac{n(n+1)}2$ e $\sum_{i=1}^n i^2=\tfrac{n(n+1)(2n+1)}6$:

<!--en:bbd3a0a9-->
A média fica exatamente no ponto médio, enquanto a variância cresce como $n^2$ porque os resultados abrangem uma amplitude de comprimento $n-1$. Para um dado justo de seis faces, a média é $3.5$ e a variância é $35/12\approx2.92$.

<!--en:cbd92dc5-->
**A multinomial.** Assim como repetir um ensaio de Bernoulli $n$ vezes produz a binomial, sortear $n$ amostras independentes de uma distribuição categórica e contabilizar quantas vezes cada classe aparece produz a distribuição *multinomial*. O vetor de contagens $\mathbf x=(x_1,\dots,x_K)$, sujeito a $\sum_k x_k=n$, tem pmf

<!--en:c66d664d-->
Tal como na binomial, o coeficiente multinomial inicial conta o número de ordenações de $n$ sorteios que produzem as contagens $\mathbf x$, e o produto fornece a probabilidade de cada ordenação específica. Para $K=2$, o coeficiente reduz-se a $\binom{n}{x_1}$ e recuperamos a binomial ($13!/(9!\,4!)=715$). Observando qualquer classe individual $k$ isoladamente, cada sorteio ou cai na classe $k$ ou não cai, de modo que $x_k\sim\mathrm{Binomial}(n,p_k)$ com $\mathbb{E}[x_k]=np_k$ e $\textrm{Var}(x_k)=np_k(1-p_k)$. Considerando todas as classes conjuntamente, o vetor de contagens tem média $n\mathbf p$ e matriz de covariância $n\bigl(\operatorname{diag}(\mathbf p)-\mathbf p\mathbf p^\top\bigr)$, deduzida no Exercício :exref:`ex_mdl-distributions-multinomial-covariance`. Repare que todo elemento fora da diagonal é negativo: como o número total de sorteios $n$ é fixo, contagens extras em uma classe precisam vir à custa das demais. Quando $n=1$, o vetor de contagens é simplesmente a codificação one-hot de um único sorteio categórico.

<!--en:f155a755-->
Calculemos as probabilidades softmax para nossos logits de exemplo e sorteemos $10{,}000$ amostras da distribuição categórica resultante para conferir as frequências empíricas.

<!--en:e54bf8b7-->
As frequências empíricas coincidem com $\mathbf p$ dentro de cerca de um ponto percentual.

<!--en:3369f693-->
## Distribuições Contínuas

<!--en:6b46beb6-->
Uma variável aleatória contínua é descrita por uma função densidade de probabilidade $p(x)\ge0$ satisfazendo $\int p(x)\,dx=1$. Probabilidades correspondem a áreas sob a curva de densidade, e esperanças e variâncias são integrais, como na :numref:`sec_mdl-random_variables`. Começamos pela distribuição exponencial, porque o processo de Poisson já a colocou em nossas mãos.

<!--en:339bd65f-->
### Exponencial

<!--en:bddaf459-->
Voltemos ao nosso servidor web. A distribuição de Poisson informa quantas requisições chegam em um minuto. Um engenheiro configurando um tempo limite faz uma pergunta intimamente relacionada sobre o mesmo fluxo de tráfego: quanto tempo esperaremos até que chegue a próxima requisição?

<!--en:141a480d-->
De modo notável, as duas perguntas compartilham a mesma resposta. Esperar mais de um minuto pela próxima requisição é exatamente o mesmo evento que observar zero requisições durante esse minuto, logo $P(\text{wait}>1)=P(N=0)=e^{-4}\approx0.018$, a probabilidade de Poisson que já calculamos. A :numref:`fig_mdl-prob-poisson-timeline` ilustra como ambas as distribuições descrevem um único fluxo de eventos.

<!--en:d04011d2-->
![Um fluxo de requisições chegando a uma taxa média de quatro por minuto, visto de duas maneiras. (a) Instantes dos eventos ao longo de três minutos: as janelas unitárias contêm $N = 4$, $2$ e $5$ requisições, enquanto $T_1$, $T_2$ e $T_3$ são os três primeiros tempos de espera. (b) O número de requisições em um minuto segue Poisson$(4)$, de modo que um minuto silencioso tem probabilidade $e^{-4}\approx0.018$. (c) A probabilidade de uma espera exceder $t$ minutos é $e^{-4t}$, uma reta em um eixo logarítmico; esperar mais de um minuto e observar um minuto silencioso são o mesmo evento.](../img/mdl-prob-poisson-timeline.svg)

<!--en:7944805a-->
Exatamente o mesmo raciocínio vale para qualquer duração $t\ge0$. Em um processo de Poisson com taxa $\lambda$, o tempo de espera $T$ a partir do instante $0$ até o primeiro evento excede $t$ se e somente se o intervalo $[0,t]$ contém zero eventos. Como a contagem em $[0,t]$ segue $\mathrm{Poisson}(\lambda t)$, obtemos

<!--en:8d6f9c1f-->
A função de distribuição acumulada é, portanto, $F(t)=1-e^{-\lambda t}$, e diferenciá-la fornece a densidade da distribuição *exponencial* com taxa $\lambda>0$:

<!--en:38bd3834-->
Em outras palavras, a densidade mede a taxa à qual decai a probabilidade de uma janela vazia. Como as fatias futuras de um processo de Poisson após qualquer chegada constituem novas tentativas independentes, o tempo de espera após cada evento tem a mesma distribuição: os intervalos entre chegadas consecutivas são variáveis aleatórias independentes $\mathrm{Exp}(\lambda)$.

<!--en:7aca24db-->
**Média e variância.** Duas rápidas integrações por partes fornecem os momentos. Usando $\int_0^\infty u\,e^{-u}\,du=[-ue^{-u}]_0^\infty+\int_0^\infty e^{-u}\,du=1$ e $\int_0^\infty u^2e^{-u}\,du=[-u^2e^{-u}]_0^\infty+2\int_0^\infty u\,e^{-u}\,du=2$, a substituição $u=\lambda t$ resulta em

<!--en:633c9d9a-->
Conforme pede a intuição, uma taxa de chegada maior significa esperas mais curtas. A quatro requisições por minuto, a espera média é de $\tfrac14$ de minuto, ou 15 segundos. A mediana $m$ resolve $F(m)=\tfrac12$, fornecendo $m=\log2/\lambda\approx10.4$ segundos: metade de todas as esperas dura menos de cerca de 10 segundos, embora a média seja 15. Como a densidade atinge o pico em $t=0$ e se estende em uma longa cauda à direita, a média é puxada bem acima da mediana.

<!--en:d12c6d2a-->
**Ausência de memória.** Suponha que você já tenha esperado $s$ minutos sem ver nenhuma requisição. Qual é a probabilidade de ter de esperar pelo menos mais $t$ minutos?

<!--en:aa7da7dc-->
O tempo já gasto esperando não revela absolutamente nada sobre a espera restante. Dentre todas as distribuições contínuas em $(0,\infty)$, a exponencial é a única com essa propriedade de *ausência de memória*, conforme demonstra o Exercício :exref:`ex_mdl-distributions-memoryless-converse`. A ausência de memória também demarca a fronteira onde o modelo deixa de valer. Uma lâmpada cujo filamento se desgasta com o uso tem maior probabilidade de queimar na próxima hora quanto mais velha fica, de modo que seu tempo de vida não é exponencial.

<!--en:fe468cfb-->
**A distribuição Gama.** E se perguntarmos pelo instante $T_k$ até que chegue a requisição de ordem $k$? Como $T_k$ é a soma de $k$ esperas exponenciais independentes, a linearidade da esperança e a independência fornecem de imediato sua média $k/\lambda$ e sua variância $k/\lambda^2$. Sua densidade também sai diretamente do processo de Poisson: a chegada de ordem $k$ ocorre após o instante $t$ se e somente se ocorrem no máximo $k-1$ eventos em $[0,t]$, logo

<!--en:f9766818-->
Quando diferenciamos o termo de índice $j$ em relação a $t$, a regra do produto produz $-\lambda e^{-\lambda t}\frac{(\lambda t)^j}{j!}+\lambda e^{-\lambda t}\frac{(\lambda t)^{j-1}}{(j-1)!}$. Repare como a segunda parcela cancela a primeira parcela do termo anterior. A soma inteira é telescópica, restando apenas a primeira parcela do último termo ($j=k-1$):

<!--en:0826f835-->
Para $k=1$, recuperamos a densidade exponencial. Para estender essa família além de $k$ inteiro, substituímos $(k-1)!$ pela *função Gama* $\Gamma(z)=\int_0^\infty u^{z-1}e^{-u}\,du$ para $z>0$. A integração por partes mostra que $\Gamma(z+1)=z\,\Gamma(z)$ e, como $\Gamma(1)=1$, temos $\Gamma(n+1)=n!$ para todo inteiro não negativo $n$. Isso define a *distribuição Gama* com forma $\alpha>0$ e taxa $\beta>0$:

<!--en:e67e4696-->
Substituir $u=\beta t$ reduz a integral de $p(t)$ a $\Gamma(\alpha)/\Gamma(\alpha)=1$, e a mesma substituição fornece $\mathbb{E}[T]=\Gamma(\alpha+1)/(\beta\,\Gamma(\alpha))=\alpha/\beta$ e $\textrm{Var}(T)=\alpha/\beta^2$. Quando $\alpha=k$ e $\beta=\lambda$, esses valores coincidem com os momentos do tempo de espera de ordem $k$. Para o nosso servidor web, a 4.ª requisição chega após uma média de $1$ minuto com desvio padrão de $0.5$ minuto, e $P(T_4>1)=P(N(1)\le3)\approx0.43$: em 43% dos minutos chegam menos de quatro requisições, embora quatro seja a média.

<!--en:03edf881-->
**Amostragem.** Lembre-se da :numref:`sec_mdl-random_variables` de que o método da transformada inversa converte um sorteio uniforme $U$ em uma amostra de qualquer distribuição contínua com função de distribuição acumulada invertível $F$ calculando $X=F^{-1}(U)$. Para a distribuição exponencial, $F^{-1}(q)=-\log(1-q)/\lambda$, logo $T=-\log(1-U)/\lambda$. Embora $1-U$ e $U$ tenham a mesma distribuição, escrever $1-U$ importa na prática: geradores de números aleatórios retornam valores em $[0,1)$, intervalo em que $U=0$ pode ocorrer e faria $-\log U$ estourar para infinito.

<!--en:e6984394-->
Se a nossa conexão entre o processo de Poisson e a distribuição exponencial for sólida, devemos conseguir executar a construção ao contrário: gerar intervalos exponenciais independentes, acumulá-los em instantes de chegada e recuperar contagens de Poisson por minuto. Testemos isso com $60{,}000$ intervalos à taxa $4$ e inspecionemos os primeiros $10{,}000$ minutos.

<!--en:996cf679-->
As contagens simuladas têm de fato média e variância próximas de $4$. Tanto a fração de minutos silenciosos quanto a fração de esperas superiores a um minuto ficam bem próximas de $e^{-4}$, e a fração de minutos com no máximo três requisições confere com a previsão Gama $P(T_4>1)\approx0.43$. Gerar intervalos exponenciais reproduz contagens de Poisson.

<!--en:e561bed1-->
### Uniforme

<!--en:6293004f-->
Todo amostrador desta seção parte da mesma matéria-prima: um número sorteado uniformemente ao acaso em $[0,1)$. Essa distribuição, generalizada para qualquer intervalo finito, é a distribuição uniforme contínua.

<!--en:33e14e21-->
A distribuição *uniforme* $U(a,b)$ em um intervalo $[a,b]$ com $a<b$ tem densidade constante, fixada pela exigência de integrar um:

<!--en:caa618a5-->
Todo subintervalo de mesmo comprimento recebe a mesma probabilidade, a saber, seu comprimento dividido por $b-a$. Ambos os momentos decorrem de integração direta. Para a variância, é mais limpo centrar o intervalo em seu ponto médio de modo que ele vá de $-c$ a $c$, com $c=\tfrac{b-a}2$:

<!--en:c84e2989-->
Em particular, $U(0,1)$ tem média $\tfrac12$ e variância $\tfrac1{12}$, enquanto $U(-\sqrt3,\sqrt3)$ tem variância $(2\sqrt3)^2/12=1$. Repare como essa fórmula é o limite contínuo da uniforme discreta: $n$ pontos igualmente prováveis espaçados de $h$ têm variância $h^2(n^2-1)/12$, que converge para $(b-a)^2/12$ conforme os pontos preenchem $[a,b]$ com $nh=b-a$. Por meio da transformada inversa, $U(0,1)$ pode ser remodelada em qualquer distribuição contínua, exatamente como acabamos de fazer para a exponencial. Visualmente, a uniforme tem densidade plana, bordas abruptas e nenhuma cauda, não lembrando em nada uma gaussiana. Isso faz dela o caso de teste ideal quando observarmos abaixo o teorema central do limite transformar somas de uniformes em uma curva em sino.

<!--en:a7504b76-->
### Gaussiana

<!--en:3cc7b822-->
Nossa razão sucessiva calcula qualquer probabilidade binomial com alta precisão, mas não nos mostra a aparência global da distribuição. Existe uma expressão fechada simples para sua forma perto do pico? De modo notável, existe, e nela comparecem apenas a média e a variância da moeda. Isso nos conduz à distribuição mais importante da probabilidade e do aprendizado de máquina.

<!--en:9cbe033c-->
**A log-razão perto da média.** Seja $q=1-p$ e meçamos a contagem por seu deslocamento $x$ em relação à média, isto é, $k=np+x$. Substituir isso na razão sucessiva da binomial fornece

<!--en:ccc7fa91-->
Quando $x$ é da ordem do desvio padrão $\sqrt{npq}$ e $n$ é grande, tanto $x/(nq)$ quanto $(x+1)/(np)$ são pequenos. Tomar o logaritmo e aplicar a aproximação linear $\log(1+\epsilon)\approx\epsilon$ resulta em

<!--en:573db108-->
em que combinamos as frações usando $\frac1{nq}+\frac1{np}=\frac{p+q}{npq}=\frac{1}{npq}$. Em ordem dominante, cada passo de $\log P(X=k)$ para $\log P(X=k+1)$ varia linearmente com a distância $x$ até a média, com inclinação $-1/(npq)$. Que tipo de função possui incremento que varia linearmente? Uma parábola. De fato, a parábola $-x^2/(2npq)$ varia de

<!--en:1dcb8fb5-->
quando $x$ aumenta de $1$. Isso coincide com o incremento de $\log P$ a menos de uma constante minúscula $(p-q)/(2npq)$, que se anula por completo para uma moeda justa e, em geral, acumula apenas $O(1/\sqrt n)$ ao longo dos $\sqrt{npq}$ passos em torno do pico. Concluímos que

<!--en:5c45b19f-->
para alguma constante $C$, em toda contagem $k=np+x$ situada a poucos desvios padrão da média, quer $np$ seja inteiro ou não (para os nossos 13 lançamentos, $np=6.5$). Exponenciando ambos os lados, vemos que perto do pico a binomial assume a forma de uma curva em sino, $e^{C}e^{-x^2/(2npq)}$, centrada na média e com largura fixada por seu desvio padrão $\sqrt{npq}$. Como descartamos restos de ordem superior de maneira informal, trata-se de um esboço de dedução e não de uma demonstração rigorosa; a versão rigorosa é o *teorema de De Moivre–Laplace*, a forma mais antiga do teorema central do limite.

<!--en:9ec62950-->
**A constante normalizadora.** Para determinar a constante $C$, usamos o fato de que as probabilidades precisam somar um. Como contagens inteiras estão espaçadas de $1$, a soma do sino sobre todo $k$ é bem aproximada pela integral $e^C\int_{-\infty}^\infty e^{-x^2/(2npq)}\,dx$. Tudo se reduz, portanto, a calcular $I=\int_{-\infty}^\infty e^{-x^2/2}\,dx$. À primeira vista essa integral parece sem saída, pois $e^{-x^2/2}$ não admite primitiva elementar. O truque clássico consiste em calcular $I^2$: escrita como integral dupla no plano, a passagem para coordenadas polares $x=r\cos\theta$, $y=r\sin\theta$ com elemento de área $dx\,dy=r\,dr\,d\theta$ torna elementar o integrando:

<!--en:2e3a9f10-->
Logo, $I=\sqrt{2\pi}$. O fator extra $r$ proveniente do jacobiano polar confere a $r\,e^{-r^2/2}$ a primitiva elementar $-e^{-r^2/2}$, que falta a $e^{-x^2/2}$ isoladamente. A mudança de variável $x=\sqrt{npq}\,u$ fornece então $\int_{-\infty}^\infty e^{-x^2/(2npq)}\,dx=\sqrt{2\pi npq}$, fixando $e^C=1/\sqrt{2\pi npq}$ e resultando em

<!--en:54780370-->
Testemos isso em nossos 13 lançamentos justos, nos quais $npq=3.25$ e $k=9$ corresponde a $x=2.5$: o sino fornece $e^{-2.5^2/6.5}/\sqrt{2\pi\cdot3.25}\approx0.0846$, surpreendentemente próximo do valor exato $0.0873$ mesmo para um $n$ tão pequeno. A seguir, medimos quão rapidamente a aproximação pelo sino se refina conforme $n$ cresce.

<!--en:115dce97-->
Em $n=13$ e $k=9$, o sino fica apenas cerca de 3% abaixo, e seu erro relativo no pico cai de $1.7\%$ em $n=13$ para $0.25\%$ em $n=100$ e $0.03\%$ em $n=1000$, encolhendo aproximadamente como $1/n$.

<!--en:495b5557-->
**A gaussiana padrão.** O expoente parabólico sugere um reescalonamento natural. A contagem padronizada $Y^{(n)}=(X-np)/\sqrt{npq}$ tem média $0$ e variância $1$ para todo $n$, e seus valores possíveis ficam espaçados de $1/\sqrt{npq}$. Nessas unidades, nossa aproximação pelo sino lê-se $P(X=k)\approx\phi(y)/\sqrt{npq}$ em $y=(k-np)/\sqrt{npq}$: uma densidade suave $\phi(y)$ multiplicada pelo espaçamento da malha, em que

<!--en:bc197bfd-->
Essa é a densidade da *gaussiana padrão* $\mathcal N(0,1)$, a distribuição limite da binomial padronizada. Sua integral vale um porque $I=\sqrt{2\pi}$, e sua média vale $0$ por simetria em torno da origem. Para a variância, integrar por partes com $u=x$ e $dv=x\,e^{-x^2/2}\,dx$ fornece

<!--en:c94327ba-->
Assim, a gaussiana padrão tem variância $1$. Deslocar $Y$ por $\mu$ e escaloná-la por $\sigma>0$ produz $X=\mu+\sigma Y$. Pela fórmula de mudança de variáveis da :numref:`sec_mdl-joint-distributions`, sua densidade é $\phi((x-\mu)/\sigma)/\sigma$, o que define a distribuição *gaussiana* (ou normal) geral:

<!--en:0b1941d5-->
Como $X=\mu+\sigma Y$, sua média é $\mu$ e sua variância é $\sigma^2$: os dois parâmetros são diretamente os dois primeiros momentos, com $\sigma$ controlando a largura do sino.

<!--en:d5dab0ec-->
**O teorema central do limite.** Relembrando nossa dedução, surpreendentemente pouco sobre lançamentos de moeda entrou na forma final além de sua média e variância. De fato, o teorema geral não exige nada além disso. Sejam $X_1,X_2,\dots$ variáveis aleatórias independentes e identicamente distribuídas com média $\mu$ e variância finita $0<\sigma^2<\infty$, e seja $S_n=\sum_{i=1}^n X_i$. Então, para todo número real $y$,

<!--en:38d99fba-->
Em palavras, a soma padronizada de muitas cópias independentes de *qualquer* distribuição com variância finita converge para a gaussiana padrão. Para parcelas de Bernoulli, esse é o teorema de De Moivre–Laplace; para a demonstração geral, veja :cite:`Wasserman.2013`. Apenas a média e a variância das parcelas individuais sobrevivem no limite, razão pela qual grandezas formadas por muitos pequenos efeitos independentes, como ruído de sensores ou de medição, apresentam aparência gaussiana com tanta regularidade.

<!--en:f342f020-->
**Somas de uniformes.** O teorema central do limite é ainda mais marcante quando observado em ação. Partamos de $U(0,1)$, que é completamente plana, com bordas vivas e caudas nulas, somemos $n$ sorteios independentes, padronizemos pela média $n/2$ e pelo desvio padrão $\sqrt{n/12}$, e comparemos os histogramas resultantes com $\phi$.

<!--en:c7f9cecc-->
Em $n=1$, vemos o platô plano da uniforme e, em $n=2$, um triângulo agudo. Já em $n=8$, o histograma acompanha de perto o sino gaussiano e, em $n=32$, as duas curvas são indistinguíveis na resolução do gráfico.

<!--en:90e00c2f-->
A hipótese de variância finita, contudo, não pode ser dispensada. Como vimos na :numref:`sec_mdl-random_variables`, médias de sorteios de Cauchy jamais se estabilizam por mais amostras que tiremos a média, ao passo que a média de $n$ gaussianas padrão segue $\mathcal N(0,1/n)$ e concentra-se fortemente em torno de zero.

<!--en:1d98deb6-->
**Ruído gaussiano e erro quadrático.** Quando uma rede de regressão prevê $\hat y$ e modela o rótulo observado como $y\sim\mathcal N(\hat y,\sigma^2)$, a log-probabilidade negativa que ela atribui a $y$ é $-\log p(y)=(y-\hat y)^2/(2\sigma^2)+\tfrac12\log(2\pi\sigma^2)$. A menos de um fator de escala positivo e de uma constante aditiva, trata-se da perda de erro quadrático (:numref:`subsec_normal_distribution_and_squared_loss`).

<!--en:6c4a1f43-->
### Laplace

<!--en:84a4d796-->
Como o erro quadrático cresce quadraticamente, um resíduo de $10$ é penalizado cem vezes mais fortemente do que um resíduo de $1$, permitindo que um punhado de pontos discrepantes desvie bastante um ajuste. Uma perda que cresce apenas linearmente, o erro absoluto, corresponde a uma distribuição de ruído com caudas mais pesadas (:numref:`subsec_linreg-loss-menu`).

<!--en:ec329098-->
Para construí-la, tome um sinal aleatório justo $S$ com $P(S=1)=P(S=-1)=\tfrac12$, juntamente com uma variável exponencial independente $E$ de média $b>0$ (taxa $1/b$), e defina $X=\mu+SE$. Sempre que $S=1$, $X$ fica acima de $\mu$ com $X-\mu=E$, de modo que para $x>\mu$ a densidade vale $\tfrac12\cdot\tfrac1b e^{-(x-\mu)/b}$. Por simetria, a mesma expressão vale abaixo de $\mu$ trocando $x-\mu$ por $|x-\mu|$. Isso fornece a distribuição de *Laplace*:

<!--en:740a4a1a-->
Cada metade da distribuição carrega metade da massa de uma exponencial. A densidade é simétrica em torno de $\mu$, forma um bico agudo nesse ponto e decai exponencialmente para ambos os lados.

<!--en:ccc86d24-->
**Média e variância.** Ambos os momentos decorrem de imediato de $X=\mu+SE$. Por independência, $\mathbb{E}[SE]=\mathbb{E}[S]\,\mathbb{E}[E]=0$, logo $\mathbb{E}[X]=\mu$. E, como $S^2=1$ sempre, a variância é simplesmente o segundo momento da exponencial, $2/\lambda^2$ com $\lambda=1/b$:

<!--en:80fc47d2-->
**Ruído de Laplace e erro absoluto.** Se uma rede de regressão modela o rótulo como $y\sim\mathrm{Laplace}(\hat y,b)$, sua log-probabilidade negativa é $-\log p(y)=|y-\hat y|/b+\log 2b$, que corresponde ao erro absoluto a menos de escala e de uma constante. Usada como distribuição a priori sobre os pesos do modelo, a densidade de Laplace produz a penalidade $\ell_1$ dada por $\|\mathbf w\|_1$ do LASSO :cite:`Tibshirani.1996`. Além disso, ao ajustar um parâmetro de locação $\mu$ a dados $x_1,\dots,x_m$, maximizar a probabilidade de Laplace equivale a minimizar $\sum_i|x_i-\mu|$, mínimo atingido na mediana amostral. Enquanto um único ponto corrompido pode arrastar a média amostral arbitrariamente para longe, ele desloca a mediana em no máximo uma posição de ordem.

<!--en:7a17b1b5-->
**Caudas.** A :numref:`fig_mdl-prob-continuous-pdfs` compara as densidades uniforme, gaussiana e de Laplace escalonadas para ter a mesma variância. Com variância igualada $\sigma^2=2b^2$, a probabilidade de uma variável de Laplace cair a mais de três desvios padrão de seu centro é $P(|X-\mu|>3\sigma)=e^{-3\sigma/b}=e^{-3\sqrt2}\approx0.014$, contra $0.0027$ para a gaussiana: cerca de cinco vezes mais massa nas caudas.

<!--en:129b7ccf-->
![Três densidades com variância unitária: a uniforme em $[-\sqrt{3},\sqrt{3}]$, a gaussiana padrão e a de Laplace com $b=1/\sqrt{2}$. (a) Densidades em escala linear. (b) As mesmas densidades em escala logarítmica, na qual a gaussiana é uma parábola, a de Laplace forma duas semirretas e a uniforme é um platô plano terminando em $\pm\sqrt{3}$. Além de três desvios padrão, a de Laplace carrega cerca de cinco vezes a probabilidade de cauda da gaussiana.](../img/mdl-prob-continuous-pdfs.svg)

<!--en:708bcbc5-->
Verifiquemos diretamente essa comparação de caudas amostrando a distribuição de Laplace a partir de sua construção (um sinal aleatório multiplicado por uma exponencial) e contando com que frequência os sorteios excedem três desvios padrão.

<!--en:09370717-->
Ambas as variâncias amostrais ficam bem próximas de $2$, enquanto as frações na cauda além de três desvios padrão resultam próximas de $0.014$ e $0.003$.

<!--en:bfa39425-->
## A Gaussiana Multivariada

<!--en:33e12480-->
Em aprendizado profundo, quantidades aleatórias raramente são escalares: ruído em imagens, representações latentes em um modelo generativo e previsões ao longo de um lote de entradas são todos vetores cujas coordenadas interagem. A gaussiana multivariada é a única distribuição sobre vetores correlacionados que permanece analiticamente tratável sob quase todas as operações que nos interessam. Como exemplo recorrente, considere um par de coordenadas com variância $2$ cada e covariância $1$:

<!--en:b03c987a-->
### Curvas de Nível e Autovetores

<!--en:8bfba234-->
A *gaussiana multivariada* $\mathcal N(\boldsymbol\mu,\boldsymbol\Sigma)$ em $\mathbb R^d$ é parametrizada por um vetor de médias $\boldsymbol\mu$ e por uma matriz de covariância simétrica definida positiva $\boldsymbol\Sigma$. Sua densidade é

<!--en:407dc20e-->
em que $|\boldsymbol\Sigma|$ denota o determinante de $\boldsymbol\Sigma$. Quando $d=1$, isso se reduz à :eqref:`eq_mdl-gaussian_pdf`. Como $\mathbf x$ comparece na densidade unicamente por meio da forma quadrática no expoente, a densidade é constante sobre os conjuntos de nível nos quais essa forma quadrática é constante. Que geometria têm essas curvas de nível?

<!--en:38b5c1ec-->
**O exemplo recorrente à mão.** Tome $\boldsymbol\mu=\mathbf 0$ e gire os eixos coordenados em $45^\circ$ para as coordenadas de soma e diferença $u=(x_1+x_2)/\sqrt2$ e $w=(x_1-x_2)/\sqrt2$. Suas variâncias e covariância decorrem diretamente dos elementos de $\boldsymbol\Sigma$:

<!--en:0f5e8c9f-->
Nessas coordenadas giradas, a matriz de covariância é diagonal. Os novos eixos são simplesmente os autovetores $\mathbf v_1=(1,1)/\sqrt2$ e $\mathbf v_2=(1,-1)/\sqrt2$ de $\boldsymbol\Sigma$, com autovalores $\gamma_1=3$ e $\gamma_2=1$ (de fato, $\boldsymbol\Sigma\mathbf v_1=(3,3)/\sqrt2=3\mathbf v_1$).

<!--en:be61d7e7-->
**O caso geral.** Pelo teorema espectral, toda matriz simétrica admite uma base ortonormal de autovetores, $\boldsymbol\Sigma=\mathbf V\operatorname{diag}(\gamma_1,\dots,\gamma_d)\mathbf V^\top$ com $\mathbf V^\top\mathbf V=\mathbf I$, e a definição positiva assegura que todo autovalor satisfaça $\gamma_i>0$. Passar para as autocoordenadas $\mathbf u=\mathbf V^\top(\mathbf x-\boldsymbol\mu)$ transforma a forma quadrática em uma simples soma ponderada de quadrados:

<!--en:1b62ed1d-->
O conjunto de nível em que essa soma vale $r^2$ é um elipsoide alinhado aos autovetores $\mathbf v_i$, com comprimentos de semieixo $r\sqrt{\gamma_i}$. Assim, os conjuntos de nível de qualquer gaussiana multivariada são elipsoides cujos eixos principais são os autovetores de $\boldsymbol\Sigma$, esticados na proporção dos desvios padrão $\sqrt{\gamma_i}$. Em nosso exemplo recorrente, são elipses inclinadas a $45^\circ$ com razão entre eixos $\sqrt3:1$ (:numref:`fig_mdl-prob-mvn-contours`, à esquerda). Como $|\boldsymbol\Sigma|=\prod_i\gamma_i$, a densidade também se separa em $\mathbf u$ em um produto de $d$ gaussianas unidimensionais: ao longo das direções dos autovetores, as coordenadas são independentes com variâncias $\gamma_i$. No caso especial $\boldsymbol\Sigma=\sigma^2\mathbf I$, os conjuntos de nível são esferas e as coordenadas originais já são independentes.

<!--en:a32775dc-->
![A gaussiana bivariada recorrente com covariância $\boldsymbol{\Sigma}$ de linhas $(2, 1)$ e $(1, 2)$. (a) 400 amostras e três curvas de nível de densidade sobre as quais a forma quadrática no expoente vale $1$, $4$ e $9$. Os eixos das elipses alinham-se aos autovetores de $\boldsymbol{\Sigma}$ com semicomprimentos proporcionais a $\sqrt{\gamma_1} = \sqrt{3}$ e $\sqrt{\gamma_2} = 1$; as setas $\mathbf{v}_1$ e $\mathbf{v}_2$ alcançam a curva intermediária. (b) Observar $x_2 = 2$ fatia a densidade ao longo da reta tracejada, produzindo a densidade condicional $\mathcal{N}(1, \frac{3}{2})$ para $x_1$. Ao longo de todas as fatias, as médias condicionais situam-se sobre $x_1 = x_2/2$, e a variância condicional permanece fixa em $3/2$.](../img/mdl-prob-mvn-contours.svg)

<!--en:42d5e5ab-->
Vale registrar desde já uma ressalva. Em altas dimensões, nossa intuição de baixa dimensão de um sino concentrado perto da média pode enganar: um vetor gaussiano padrão em $\mathbb R^d$ quase sempre tem norma próxima de $\sqrt d$, e dois sorteios independentes são quase ortogonais. Demonstramos ambos os fatos na :numref:`sec_mdl-concentration-generalization`.

<!--en:1913697b-->
### Aplicações Lineares e Amostragem

<!--en:8502b00e-->
Na prática, construímos rotineiramente novos vetores gaussianos a partir de vetores existentes misturando coordenadas ou projetando sobre um subespaço. Ambas as operações são aplicações lineares, e uma razão central pela qual gaussianas são tão convenientes é que aplicações lineares preservam a gaussianidade. Demonstramos isso primeiro para matrizes quadradas invertíveis, que é tudo de que precisamos para amostragem; projeções retangulares seguirão na próxima subseção assim que mostrarmos que qualquer subvetor de uma gaussiana também é gaussiano.

<!--en:6e87cd8e-->
**Proposição (aplicações lineares invertíveis).** Seja $\mathbf x\sim\mathcal N(\boldsymbol\mu,\boldsymbol\Sigma)$ em $\mathbb R^d$, seja $\mathbf A$ uma matriz $d\times d$ invertível e seja $\mathbf b\in\mathbb R^d$. Então

<!--en:b647e172-->
**Demonstração.** Pela linearidade da esperança, a média e a covariância enunciadas valem para qualquer distribuição com segundos momentos finitos: $\mathbb{E}[(\mathbf A\mathbf x-\mathbf A\boldsymbol\mu)(\mathbf A\mathbf x-\mathbf A\boldsymbol\mu)^\top]$ é igual a $\mathbf A\,\mathbb{E}[(\mathbf x-\boldsymbol\mu)(\mathbf x-\boldsymbol\mu)^\top]\,\mathbf A^\top
=\mathbf A\boldsymbol\Sigma\mathbf A^\top$. Resta apenas verificar que a densidade transformada é gaussiana. Pela fórmula de mudança de variáveis da :numref:`sec_mdl-joint-distributions`, a densidade de $\mathbf y=\mathbf A\mathbf x+\mathbf b$ é $p_{\mathbf y}(\mathbf y)=p_{\mathbf x}(\mathbf A^{-1}(\mathbf y-\mathbf b))/|\det\mathbf A|$. Definindo $\mathbf c=\mathbf y-\mathbf A\boldsymbol\mu-\mathbf b$, o expoente reescreve-se como $-\tfrac12\mathbf c^\top\mathbf A^{-\top}\boldsymbol\Sigma^{-1}\mathbf A^{-1}\mathbf c
=-\tfrac12\mathbf c^\top(\mathbf A\boldsymbol\Sigma\mathbf A^\top)^{-1}\mathbf c$, enquanto o fator normalizador satisfaz $|\det\mathbf A|\,|\boldsymbol\Sigma|^{1/2}=|\mathbf A\boldsymbol\Sigma\mathbf A^\top|^{1/2}$. Assim, $p_{\mathbf y}$ é a densidade gaussiana com a média e a covariância anunciadas. $\blacksquare$

<!--en:15c0f788-->
A invertibilidade é necessária aqui. Se $\mathbf A=\left(\begin{smallmatrix}1&1\\1&1\end{smallmatrix}\right)$, as duas coordenadas de saída são sempre idênticas e $\mathbf A\boldsymbol\Sigma\mathbf A^\top=\left(\begin{smallmatrix}6&6\\6&6\end{smallmatrix}\right)$ é singular. O vetor aleatório resultante vive inteiramente sobre a reta $y_1=y_2$ e não possui densidade bidimensional no plano.

<!--en:886ec9f6-->
**Amostragem por um fator matricial.** Como sortear de $\mathcal N(\boldsymbol\mu,\boldsymbol\Sigma)$ quando nosso gerador de números aleatórios só produz normais padrão independentes? Empilhe $d$ sorteios independentes em $\mathbf z\sim\mathcal N(\mathbf 0,\mathbf I_d)$, cuja densidade conjunta é o produto de $d$ cópias de $\phi$. Para qualquer matriz quadrada $\mathbf L$ satisfazendo $\mathbf L\mathbf L^\top=\boldsymbol\Sigma$, $\mathbf L$ é necessariamente invertível (já que $\boldsymbol\Sigma$ é definida positiva), e nossa proposição garante que $\mathbf x=\boldsymbol\mu+\mathbf L\mathbf z$ é gaussiano com média $\boldsymbol\mu$ e covariância $\mathbf L\,\mathbf I\,\mathbf L^\top=\boldsymbol\Sigma$.

<!--en:5a35df12-->
Em suma, multiplicar por um fator matricial transforma ruído independente em ruído correlacionado. Como $\mathbf x$ é uma função suave e diferenciável de $\boldsymbol\mu$ e $\mathbf L$ para um sorteio fixo $\mathbf z$, essa mesma construção constitui o *truque de reparametrização* que permite a autoencoders variacionais retropropagar através de camadas estocásticas (:numref:`subsec_mdl-stochastic-gradient-estimators`). O fator mais rápido de calcular é o *fator de Cholesky*: toda matriz simétrica definida positiva admite uma decomposição única $\boldsymbol\Sigma=\mathbf L\mathbf L^\top$ na qual $\mathbf L$ é triangular inferior com elementos diagonais positivos. Em nosso exemplo recorrente, igualar elemento a elemento $\mathbf L\mathbf L^\top$ e $\boldsymbol\Sigma$ fornece $L_{11}=\sqrt2$, depois $L_{21}=\Sigma_{21}/L_{11}=1/\sqrt2$ e finalmente $L_{22}=\sqrt{\Sigma_{22}-L_{21}^2}=\sqrt{3/2}$; de fato, $L_{21}^2+L_{22}^2=\tfrac12+\tfrac32=2$.

<!--en:dd2f97a5-->
Qualquer outro fator raiz funciona igualmente bem, como o autofator $\mathbf V\operatorname{diag}(\sqrt{\gamma_1},\dots,\sqrt{\gamma_d})$. Conforme mostra o Exercício :exref:`ex_mdl-distributions-two-factors`, dois fatores quaisquer da mesma $\boldsymbol\Sigma$ diferem apenas por uma matriz ortogonal. Na prática, amostradores de bibliotecas variam: muitos usam o fator de Cholesky, ao passo que `multivariate_normal` do NumPy adota por padrão um fator obtido via decomposição em valores singulares.

<!--en:a358c28c-->
Em vez de chamar um amostrador pronto de biblioteca, implementemos diretamente a receita de Cholesky para ver o mecanismo em ação e verificar tanto a covariância amostral quanto seus autovalores.

<!--en:d232ac58-->
O fator de Cholesky coincide com nosso cálculo manual, a covariância empírica concorda com $\boldsymbol\Sigma$ dentro de cerca de $0.01$, e seus autovalores ficam próximos de $1$ e $3$.

<!--en:7ebbadcc-->
### Condicionamento

<!--en:b71a714d-->
Com frequência observamos algumas coordenadas de um vetor gaussiano e queremos inferir o restante. Em nosso exemplo recorrente, se observarmos $x_2=2$, onde devemos esperar que $x_1$ se situe? Particione o vetor em dois blocos $\mathbf x=(\mathbf x_1,\mathbf x_2)$ e particione de modo compatível sua média e sua covariância:

<!--en:3cb47ec4-->
O truque por trás do condicionamento gaussiano é geométrico e limpo: subtrair de $\mathbf x_1$ a previsão linear de $\mathbf x_1$ baseada em $\mathbf x_2$. O que sobra é um resíduo que carrega zero informação sobre $\mathbf x_2$.

<!--en:3d445012-->
**Proposição (resíduo e marginal).** Seja $\mathbf B=\boldsymbol\Sigma_{12}\boldsymbol\Sigma_{22}^{-1}$. Então o resíduo $\mathbf r=\mathbf x_1-\mathbf B\mathbf x_2$ é independente de $\mathbf x_2$, e a distribuição marginal do segundo bloco é $\mathbf x_2\sim\mathcal N(\boldsymbol\mu_2,\boldsymbol\Sigma_{22})$.

<!--en:ff0701ca-->
**Demonstração.** Como $\boldsymbol\Sigma_{22}$ é um bloco diagonal principal de uma matriz definida positiva, ele é definido positivo e, portanto, invertível. Por construção, o resíduo é não correlacionado com $\mathbf x_2$: $\textrm{Cov}(\mathbf r,\mathbf x_2)=\boldsymbol\Sigma_{12}-\mathbf B\boldsymbol\Sigma_{22}=\mathbf 0$. A aplicação linear $\mathbf x\mapsto(\mathbf r,\mathbf x_2)$ corresponde à matriz quadrada em blocos $\left(\begin{smallmatrix}\mathbf I&-\mathbf B\\\mathbf 0&\mathbf I\end{smallmatrix}\right)$, cujo determinante vale $1$, de modo que $(\mathbf r,\mathbf x_2)$ é conjuntamente gaussiano por nossa proposição sobre aplicações lineares invertíveis. Como seus blocos de covariância fora da diagonal se anulam ($\textrm{Cov}(\mathbf r,\mathbf x_2)=\mathbf 0$), sua matriz de covariância é diagonal em blocos. Consequentemente, a covariância inversa também é diagonal em blocos, a forma quadrática no expoente separa-se de maneira limpa em uma função de $\mathbf r$ somada a uma função de $\mathbf x_2$, e o determinante fatora-se no produto dos determinantes dos dois blocos. A densidade conjunta fatora-se, portanto, em uma densidade gaussiana em $\mathbf r$ multiplicada por uma densidade gaussiana em $\mathbf x_2$: os dois blocos são independentes, e $\mathbf x_2$ tem média $\boldsymbol\mu_2$ e covariância $\boldsymbol\Sigma_{22}$. $\blacksquare$

<!--en:076fa17e-->
Toda a demonstração gira em torno de escolher $\mathbf B$ de modo a tornar o resíduo não correlacionado com $\mathbf x_2$. De quebra, a segunda afirmação demonstra que qualquer subvetor marginal de um vetor gaussiano também é gaussiano (para o primeiro bloco, basta trocar a ordem dos blocos, o que é uma aplicação linear invertível). Isso resolve de imediato as aplicações lineares retangulares que havíamos adiado.

<!--en:03dcaa03-->
**Corolário (matrizes largas).** Se $\mathbf A$ é uma matriz $m\times d$ de posto linha completo $m\le d$ e $\mathbf b\in\mathbb R^m$, então $\mathbf A\mathbf x+\mathbf b\sim\mathcal N(\mathbf A\boldsymbol\mu+\mathbf b,\mathbf A\boldsymbol\Sigma\mathbf A^\top)$. De fato, podemos completar $\mathbf A$ com $d-m$ linhas adicionais para formar uma matriz $d\times d$ invertível; sua imagem de $\mathbf x$ é gaussiana, e $\mathbf A\mathbf x+\mathbf b$ é simplesmente o primeiro bloco dessa imagem.

<!--en:3707674d-->
Condicionar em $\mathbf x_2$ fica agora imediato. Como $\mathbf x_1=\mathbf r+\mathbf B\mathbf x_2$ e $\mathbf r$ é independente de $\mathbf x_2$, fixar $\mathbf x_2$ apenas desloca a variável gaussiana $\mathbf r$ pelo vetor conhecido $\mathbf B\mathbf x_2$. O resíduo tem média $\boldsymbol\mu_1-\mathbf B\boldsymbol\mu_2$ e covariância $\boldsymbol\Sigma_{11}-\mathbf B\boldsymbol\Sigma_{21}-\boldsymbol\Sigma_{12}\mathbf B^\top+\mathbf B\boldsymbol\Sigma_{22}\mathbf B^\top$, que vale $\boldsymbol\Sigma_{11}-\boldsymbol\Sigma_{12}\boldsymbol\Sigma_{22}^{-1}\boldsymbol\Sigma_{21}$, de modo que $\mathbf x_1\mid\mathbf x_2$ é gaussiano com parâmetros

<!--en:d0445f9f-->
Duas características da :eqref:`eq_mdl-mvn_conditional` destacam-se: a média condicional é uma função afim do bloco observado $\mathbf x_2$, e a covariância condicional não depende em nada do valor observado. Em nosso exemplo recorrente, $\mathbf B=\tfrac12$, de modo que observar $x_2=2$ fornece média condicional $\tfrac12\cdot2=1$ e variância condicional $2-1\cdot\tfrac12\cdot1=\tfrac32$. Assim, $x_1\mid x_2=2\sim\mathcal N(1,\tfrac32)$, coincidindo com a fatia horizontal em $x_2=2$ mostrada na :numref:`fig_mdl-prob-mvn-contours` (à direita).

<!--en:9e0349ad-->
Repare como $\mathbf B$ é a matriz de regressão linear que prevê $\mathbf x_1$ a partir de $\mathbf x_2$: o múltiplo de $\mathbf x_2$ cuja subtração deixa correlação zero. Em uma gaussiana multivariada, a esperança condicional *é* regressão linear lida diretamente na matriz de covariância. Enquanto isso, a covariância condicional, conhecida em álgebra linear como o *complemento de Schur* de $\boldsymbol\Sigma_{22}$ (:numref:`subsec_mdl-block-matrices`), nunca excede $\boldsymbol\Sigma_{11}$, porque o termo subtraído $\boldsymbol\Sigma_{12}\boldsymbol\Sigma_{22}^{-1}\boldsymbol\Sigma_{21}$ é semidefinido positivo. Observar $x_2$ reduz nossa incerteza sobre $x_1$ da variância $2$ para $\tfrac32$. Quando $\mathbf x_2$ representa valores observados de uma função desconhecida e $\mathbf x_1$ seus valores em novas entradas de teste, essa fórmula torna-se a regressão por processos gaussianos (:numref:`chap_gp`).

<!--en:84a0008c-->
Um leitor atento pode objetar que covariância zero não implica independência em geral. Isso é verdade, e nossa demonstração apoiou-se em algo mais forte: o fato de $(\mathbf r,\mathbf x_2)$ ser *conjuntamente* gaussiano. Sem gaussianidade conjunta, a conclusão deixa de valer. Por exemplo, sejam $Z\sim\mathcal N(0,1)$ e $S$ um sinal aleatório justo independente. Então $SZ$ também é marginalmente $\mathcal N(0,1)$ e satisfaz $\textrm{Cov}(SZ,Z)=\mathbb{E}[S]\,\mathbb{E}[Z^2]=0$, mas $|SZ|=|Z|$, de modo que as duas variáveis são fortemente dependentes.

<!--en:11eb9907-->
Podemos também verificar diretamente o condicionamento gaussiano em nossas amostras de Cholesky, sem usar fórmula matricial alguma: basta manter as amostras cujo $x_2$ cai a até $0.05$ de $2$, inspecionar a distribuição de seus valores de $x_1$ e verificar o resíduo $r=x_1-\tfrac12x_2$.

<!--en:a57c03c8-->
Conforme previsto, o resíduo tem covariância próxima de $0$ com $x_2$ e variância próxima de $\tfrac32$. Cerca de quatro mil amostras caem dentro da fatia, e seus valores de $x_1$ têm média próxima de $1$ e variância próxima de $\tfrac32$, de acordo com $\mathcal N(1,\tfrac32)$.

<!--en:e7515d36-->
Duas perguntas naturais permanecem em aberto. Primeiro, quase todas as distribuições que encontramos compartilham um único molde algébrico, que a :numref:`sec_mdl-exponential-family` explora para unificar suas perdas, seus gradientes e suas atualizações conjugadas. Segundo, nosso cálculo inicial de $715/8192$ supôs que a moeda era justa; inferir um viés desconhecido a partir de 13 lançamentos e quantificar nossa incerteza sobre ele é o tema da :numref:`sec_mdl-statistics`.

<!--en:30ac03ff-->
## Resumo

<!--en:ddb20b16-->
A tabela abaixo reúne as distribuições introduzidas nesta seção, na ordem em que apareceram. Nas linhas categórica e multinomial, cada sorteio é representado como um vetor one-hot, acompanhando a forma como a perda de entropia cruzada codifica rótulos de classe.

<!--en:e75a183b-->
| Distribuição | pmf ou pdf | Média | Variância | Hipótese do modelo |

<!--en:6fb87587-->
| $\mathrm{Bernoulli}(p)$ | $p^x(1-p)^{1-x}$ | $p$ | $p(1-p)$ | um resultado sim/não |

<!--en:7a7423dc-->
| $\mathrm{Binomial}(n,p)$ | $\binom nk p^k(1-p)^{n-k}$ | $np$ | $np(1-p)$ | $n$ tentativas fixas e independentes, um único $p$ |

<!--en:c7062a16-->
| $\mathrm{Poisson}(\lambda)$ | $\lambda^k e^{-\lambda}/k!$ | $\lambda$ | $\lambda$ | muitas chances raras independentes; média igual à variância |

<!--en:1ab0176b-->
| $\mathrm{Categorical}(\mathbf p)$ | $p_k$ | $\mathbf p$ | $\operatorname{diag}(\mathbf p)-\mathbf p\mathbf p^\top$ | um dentre $K$ resultados |

<!--en:908eb515-->
| $\mathrm{Multinomial}(n,\mathbf p)$ | :eqref:`eq_mdl-multinomial_pmf` | $n\mathbf p$ | $n\bigl(\operatorname{diag}(\mathbf p)-\mathbf p\mathbf p^\top\bigr)$ | $n$ sorteios fixos e independentes |

<!--en:32999ceb-->
| $\mathrm{Unif}\{1,\dots,n\}$ | $1/n$ | $(n+1)/2$ | $(n^2-1)/12$ | valores igualmente prováveis |

<!--en:75b73820-->
| $\mathrm{Exp}(\lambda)$ | $\lambda e^{-\lambda t}$, $t\ge0$ | $1/\lambda$ | $1/\lambda^2$ | taxa constante de eventos (sem envelhecimento) |

<!--en:31131b41-->
| $\mathrm{Gamma}(\alpha,\beta)$ | $\beta^\alpha t^{\alpha-1}e^{-\beta t}/\Gamma(\alpha)$ | $\alpha/\beta$ | $\alpha/\beta^2$ | instante do evento de ordem $\alpha$ ($\alpha$ inteiro) |

<!--en:0f1b0873-->
| $U(a,b)$ | $1/(b-a)$ em $[a,b]$ | $(a+b)/2$ | $(b-a)^2/12$ | intervalos de mesmo comprimento igualmente prováveis |

<!--en:46d836a1-->
| $\mathcal N(\mu,\sigma^2)$ | $\frac{1}{\sqrt{2\pi\sigma^2}}e^{-(x-\mu)^2/(2\sigma^2)}$ | $\mu$ | $\sigma^2$ | soma de muitos pequenos efeitos independentes, variância finita |

<!--en:bb63a554-->
| $\mathrm{Laplace}(\mu,b)$ | $\frac{1}{2b}e^{-\lvert x-\mu\rvert/b}$ | $\mu$ | $2b^2$ | caudas exponenciais simétricas |

<!--en:b3814baf-->
| $\mathcal N(\boldsymbol\mu,\boldsymbol\Sigma)$ | :eqref:`eq_mdl-mvn_pdf` | $\boldsymbol\mu$ | $\boldsymbol\Sigma$ | coordenadas conjuntamente gaussianas |

<!--en:02c88fab-->
Várias outras distribuições importantes aparecem em outras partes deste capítulo: a de Cauchy na :numref:`sec_mdl-random_variables`, a log-normal na :numref:`sec_mdl-joint-distributions`, as distribuições Beta e de Dirichlet na :numref:`sec_mdl-exponential-family`, além das distribuições binomial negativa, geométrica e $t$ de Student nos Exercícios :exref:`ex_mdl-distributions-gamma-poisson-mixture`, :exref:`ex_mdl-distributions-memoryless-converse` e :exref:`ex_mdl-distributions-student-t`.

<!--en:a38d50f7-->
Uma família compacta de distribuições modela os rótulos e o ruído da maioria dos sistemas de aprendizado de máquina, e a log-probabilidade negativa de cada distribuição fornece uma função de perda padrão de treinamento. Todas elas nascem de um único lançamento de moeda por meio de somas, limites, tempos de espera, sinais aleatórios ou vetores correlacionados. Essas construções fornecem a média, a variância e o algoritmo de amostragem de cada distribuição em poucas linhas. O teorema central do limite explica por que a gaussiana surge sempre que muitos efeitos pequenos e independentes com variância finita se somam. Por fim, gaussianas multivariadas permanecem fechadas sob transformações lineares e condicionamento, caso em que condicionar um bloco em outro reduz-se diretamente à regressão linear.

<!--en:2294243a-->
## Exercícios

<!--en:8c32e9de-->
1. **Mistura Gama–Poisson.** Seja a própria taxa de Poisson aleatória,
   $\lambda\sim\mathrm{Gamma}(\alpha,\beta)$ com a densidade
   :eqref:`eq_mdl-gamma_pdf`, e seja $X\mid\lambda\sim\mathrm{Poisson}(\lambda)$.
    1. Use a lei da esperança total
       $\mathbb{E}[X]=\mathbb{E}\bigl[\mathbb{E}[X\mid\lambda]\bigr]$ e a lei
       da variância total

       $$
       \textrm{Var}(X)=\mathbb{E}\bigl[\textrm{Var}(X\mid\lambda)\bigr]+\textrm{Var}\bigl(\mathbb{E}[X\mid\lambda]\bigr)
       $$

       para calcular $\mathbb{E}[X]$ e $\textrm{Var}(X)$. Escreva a variância em
       função da média $m=\alpha/\beta$ e da forma $\alpha$. Em qual
       limite de $\alpha$ e $\beta$ reaparece a distribuição de Poisson?
    1. Mostre que $X$ tem a pmf *binomial negativa*

       $$P(X=k)=\frac{\Gamma(k+\alpha)}{k!\,\Gamma(\alpha)}\Bigl(\frac{\beta}{1+\beta}\Bigr)^{\alpha}\Bigl(\frac{1}{1+\beta}\Bigr)^{k},\qquad k=0,1,2,\dots,$$

       integrando em $\lambda$ com o auxílio do normalizador da Gama.
    1. Um conjunto de dados de contagens tem média amostral $2$ e variância amostral $6$. Escolha
       $\alpha$ e $\beta$ para que o modelo reproduza ambas. Qual distribuição com nome próprio
       resulta disso?
   :exlabel:`ex_mdl-distributions-gamma-poisson-mixture`

<!--en:d754c2e4-->
1. **Recíproca da ausência de memória.** ● A distribuição exponencial não tem
   memória. Este exercício demonstra a recíproca.
    1. Seja $X>0$ uma variável aleatória contínua cuja função de sobrevivência
       $G(t)=P(X>t)$ satisfaz $G(s+t)=G(s)\,G(t)$ para todos $s,t\ge0$. Mostre
       que $G(t)=e^{-\lambda t}$ para algum $\lambda>0$. Comece por $G(1)$,
       estenda a fórmula para $t$ racional e use em seguida o fato de $G$ ser
       não crescente. Por que $G(1)$ não pode valer nem $0$ nem $1$?
    1. Seja $X$ assumindo valores em $\{1,2,\dots\}$ e satisfazendo
       $P(X>s+t\mid X>s)=P(X>t)$ para todos os inteiros $s,t\ge0$. Mostre que $X$ é
       geométrica, $P(X>t)=(1-p)^t$ para algum $p\in(0,1]$.
   :exlabel:`ex_mdl-distributions-memoryless-converse`

<!--en:df3f37e2-->
1. [extended] **Rajadas em contagens de palavras.** ●● :citet:`Church.Gale.1995`
   constataram que contagens de palavras em textos variam entre documentos mais do que um modelo
   de Poisson permite, e que misturas de Poisson como a binomial negativa se ajustam
   melhor a elas. Reproduza esse achado em pequena escala em
   *The Time Machine* (:numref:`sec_text-sequence`). Baixe o texto com
   `d2l.download(d2l.DATA_URL + 'timemachine.txt')`, mantenha apenas letras como faz
   `d2l.TimeMachine._preprocess`, divida-o em palavras e corte a sequência de palavras
   em blocos consecutivos de $L=500$ palavras, que fazem o papel de
   documentos.
    1. Para cada uma das palavras “the”, “and”, “of”, “time”, “traveller”,
       “weena” e “morlocks”, conte suas ocorrências em cada bloco e
       calcule a razão entre a variância amostral e a média amostral das
       contagens. Qual razão um modelo de Poisson prevê? Quais palavras mais se desviam
       dela?
    1. Ajuste um modelo de Poisson e um modelo binomial negativo
       (item (b) do Exercício :exref:`ex_mdl-distributions-gamma-poisson-mixture`) às
       contagens de cada palavra por máxima verossimilhança, e compare as
       log-verossimilhanças maximizadas. Parametrize a binomial negativa por sua média $m$
       e por sua forma $\alpha$. O valor de máxima verossimilhança de $m$ é a média amostral,
       de modo que apenas $\alpha$ exige uma busca unidimensional, por exemplo em uma
       grade logarítmica.
    1. Para cada palavra, compare a fração empírica de blocos que não
       contêm a palavra e a *adaptação* empírica
       $P(X\ge2\mid X\ge1)$ com as previsões de ambos os modelos ajustados. O que
       mede a adaptação, e por que um modelo de Poisson
       a subestima para um nome como “traveller”?
    1. Repita o item (a) para comprimentos de bloco $L\in\{100,250,500,2000\}$. Suponha que
       a taxa de uma palavra em um bloco seja $L$ vezes uma taxa por palavra sorteada de uma
       distribuição Gama com forma fixa. Use o item (a) do Exercício
       :exref:`ex_mdl-distributions-gamma-poisson-mixture` para prever como a
       razão variância-média cresce com $L$, e compare a previsão com
       suas medições.
   :exlabel:`ex_mdl-distributions-word-burstiness`

<!--en:b7d74877-->
1. **A $t$ de Student como mistura de escala Gama.** ● Uma gaussiana cuja precisão
   (inverso da variância) é ela própria aleatória possui caudas mais pesadas do que qualquer gaussiana.
   O resultado é a distribuição $t$ de Student, que a
   :numref:`sec_mdl-statistics` utiliza para a média de uma amostra pequena. Seja $\tau\sim\mathrm{Gamma}(\nu/2,\nu/2)$ com a densidade
   :eqref:`eq_mdl-gamma_pdf` (forma e taxa ambas iguais a $\nu/2$, para algum $\nu>0$),
   e seja $X\mid\tau\sim\mathcal N(\mu,1/\tau)$.
    1. Integre em $\tau$ para mostrar que $X$ tem a densidade

       $$p(x)=\frac{\Gamma\bigl(\frac{\nu+1}{2}\bigr)}{\sqrt{\pi\nu}\,\Gamma\bigl(\frac{\nu}{2}\bigr)}\Bigl(1+\frac{(x-\mu)^2}{\nu}\Bigr)^{-(\nu+1)/2},$$

       a *distribuição $t$ de Student* com $\nu$ graus de liberdade. *Dica:*
       $\int_0^\infty\tau^{a-1}e^{-c\tau}\,d\tau=\Gamma(a)/c^a$ para $a,c>0$.
    1. Mostre que $p(x)$ decai como $|x|^{-(\nu+1)}$, de modo que
       $\mathbb{E}|X-\mu|^k$ é finito apenas para $k<\nu$. Qual distribuição
       da :numref:`sec_mdl-random_variables` corresponde ao caso $\nu=1$?
    1. Mostre que $\textrm{Var}(X)=\nu/(\nu-2)$ para $\nu>2$ pela lei da variância
       total,

       $$
       \textrm{Var}(X)=\mathbb{E}\bigl[\textrm{Var}(X\mid\tau)\bigr]+\textrm{Var}\bigl(\mathbb{E}[X\mid\tau]\bigr).
       $$

    1. [code] Sorteie $10^5$ amostras para $\nu=3$ e $\mu=0$ pela receita de mistura
       (primeiro $\tau$, depois $X$) e compare a fração com
       $|X|>3$ ao valor gaussiano $0.0027$. Em seguida, sorteie $10^4$ médias amostrais de
       20 sorteios cada e compare seu desvio padrão com
       $\sqrt{3/20}$.
   :exlabel:`ex_mdl-distributions-student-t`

<!--en:7be2d800-->
1. **Dois fatores de uma mesma covariância.** ● Seja
   $\boldsymbol\Sigma=\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$.
    1. Calcule à mão o fator de Cholesky $\mathbf L$, bem como o autofator
       $\mathbf M=\mathbf V\operatorname{diag}(\sqrt{\gamma_1},\sqrt{\gamma_2})$
       a partir dos autovetores e autovalores obtidos no texto.
       Verifique que $\mathbf L\mathbf L^\top=\mathbf M\mathbf M^\top=\boldsymbol\Sigma$.
    1. Mostre que dois fatores invertíveis quaisquer com
       $\mathbf M_1\mathbf M_1^\top=\mathbf M_2\mathbf M_2^\top$ satisfazem
       $\mathbf M_2=\mathbf M_1\mathbf Q$ com $\mathbf Q$ ortogonal (*dica:*
       defina $\mathbf Q=\mathbf M_1^{-1}\mathbf M_2$). Qual é a distribuição
       de $\mathbf Q\mathbf z$ para $\mathbf z\sim\mathcal N(\mathbf 0,\mathbf I)$?
       Conclua que $\boldsymbol\mu+\mathbf M_1\mathbf z$ e
       $\boldsymbol\mu+\mathbf M_2\mathbf z$ têm a mesma distribuição.
    1. *Branqueamento.* Mostre que $\mathbf z=\mathbf L^{-1}(\mathbf x-\boldsymbol\mu)$
       tem covariância $\mathbf I$ quando
       $\mathbf x\sim\mathcal N(\boldsymbol\mu,\boldsymbol\Sigma)$. Explique por que
       calcular $\mathbf z$ para um $\mathbf x$ leva cerca de $d^2$ operações
       uma vez conhecido $\mathbf L$, contra cerca de $d^3/3$ para calcular
       $\mathbf L$.
    1. [code] Amostre $10{,}000$ pontos por cada fator, imprima ambas as covariâncias
       empíricas, branqueie as amostras de Cholesky com uma resolução triangular e
       imprima a covariância do resultado.
   :exlabel:`ex_mdl-distributions-two-factors`

<!--en:a7502904-->
1. **Superposição, rarefação e ordem das chegadas.** ● Requisições chegam a um
   servidor a partir de duas fontes independentes, que são processos de Poisson com
   taxas $\lambda_1$ e $\lambda_2$.
    1. Mostre que o fluxo combinado é um processo de Poisson com taxa
       $\lambda_1+\lambda_2$. Use a imagem de fatiamento, ou mostre pelo teorema binomial
       que a soma de contagens independentes $\mathrm{Poisson}(\lambda_1)$ e
       $\mathrm{Poisson}(\lambda_2)$ segue
       $\mathrm{Poisson}(\lambda_1+\lambda_2)$.
    1. Cada requisição de um processo de taxa $\lambda$ é registrada independentemente com
       probabilidade $q$. Mostre que as requisições registradas formam um processo de Poisson
       com taxa $q\lambda$: condicione no número de requisições e some uma
       binomial sobre uma distribuição de Poisson. Com $\lambda=4$ por minuto e $q=\tfrac14$,
       qual é a probabilidade de um minuto não registrar nada?
    1. Dado que exatamente $n$ eventos caíram em $[0,t]$, mostre que seus instantes
       têm a distribuição de $n$ sorteios independentes $U(0,t)$ ordenados. Use
       a imagem de fatiamento: toda fatia tem igual probabilidade de conter um evento.
    1. [code] Simule um processo de taxa $4$ por $1{,}000$ minutos via intervalos
       exponenciais, aplique rarefação com $q=\tfrac14$ e verifique que as contagens rarefeitas por
       minuto têm média e variância próximas de $1$. Reúna as posições
       dentro do minuto dos eventos nos minutos com exatamente três eventos
       e verifique que seu histograma é plano.
   :exlabel:`ex_mdl-distributions-poisson-process`

<!--en:d9980e62-->
1. **Covariância da multinomial.** ● Escreva o vetor de contagens multinomial como
   $\mathbf x=\sum_{i=1}^n\mathbf e_{Y_i}$, uma soma de $n$ vetores one-hot independentes
   com $P(Y_i=k)=p_k$.
    1. Mostre que $\mathbb{E}[\mathbf e_Y]=\mathbf p$ e
       $\textrm{Cov}(\mathbf e_Y)=\operatorname{diag}(\mathbf p)-\mathbf p\mathbf p^\top$,
       e portanto que $\mathbb{E}[\mathbf x]=n\mathbf p$ e
       $\textrm{Cov}(\mathbf x)=n\bigl(\operatorname{diag}(\mathbf p)-\mathbf p\mathbf p^\top\bigr)$.
       Leia daí $\textrm{Var}(x_k)=np_k(1-p_k)$ e
       $\textrm{Cov}(x_j,x_k)=-np_jp_k$ para $j\ne k$. Por que toda covariância fora da diagonal
       é negativa?
    1. Mostre que $\textrm{Cov}(\mathbf x)\mathbf 1=\mathbf 0$ e explique isso
       pela restrição $\sum_kx_k=n$.
    1. Para 12 lançamentos de um dado justo, calcule $\textrm{Var}(x_k)$,
       $\textrm{Cov}(x_j,x_k)$ e a correlação entre duas contagens.
    1. Mostre que $x_k$ isoladamente segue $\mathrm{Binomial}(n,p_k)$ agrupando as
       outras $K-1$ classes em uma só.
   :exlabel:`ex_mdl-distributions-multinomial-covariance`

<!--en:8086baee-->
[Discussões](https://d2l.discourse.group/t/417)

<!--en:b338af67-->
[Discussões](https://d2l.discourse.group/t/1098)

<!--en:be82cb5b-->
[Discussões](https://d2l.discourse.group/t/1099)

<!--en:be82cb5b-2-->
[Discussões](https://d2l.discourse.group/t/1099)

<!--en:2f695721-->
Distribuições de Probabilidade Comuns: De um Único Lançamento de Moeda à Gaussiana Multivariada<br>**Bernoulli e binomial · Poisson e exponencial · categórica e softmax · gaussiana e CLT · Laplace · gaussiana multivariada e condicionamento**

<!--en:9b8b90e5-->
::: {.slide title="Toda Perda de Treinamento É uma Distribuição de Probabilidade"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:be0e89da-->
- **Perda = log-verossimilhança negativa:** toda rede preditiva escolhe implicitamente uma distribuição $p(y \mid \hat{y})$ para seus alvos e minimiza $-\log p(y \mid \hat{y})$.

<!--en:a8f5d9d7-->
- **Quatro correspondências canônicas:** Bernoulli $\to$ entropia cruzada binária; categórica $\to$ entropia cruzada multiclasse; gaussiana $\to$ erro quadrático ($L_2$); Laplace $\to$ erro absoluto ($L_1$).

<!--en:a83a377c-->
- **Além de previsões pontuais:** especificar mal a variância (p. ex., Poisson em contagens com rajadas) torna intervalos de confiança perigosamente confiantes demais.

<!--en:9ffb2dc0-->
::: {.slide title="Um Lançamento de Moeda Gera Toda a Árvore Genealógica"}

<!--en:fd45406e-->
[A Linhagem Generativa]{.kicker}

<!--en:a7d556f8-->
- Toda distribuição desta seção é construída a partir de um único lançamento de moeda $\mathrm{Bernoulli}(p)$:
  - **Soma finita de $n$ lançamentos:** $\mathrm{Binomial}(n, p)$.
  - **Limite de eventos raros ($n \to \infty, np \to \lambda$):** $\mathrm{Poisson}(\lambda)$.
  - **Tempo de espera em um fluxo de Poisson:** $\mathrm{Exp}(\lambda)$ (chegada de ordem $1$) e $\mathrm{Gamma}(k, \lambda)$ (chegada de ordem $k$).
  - **Sinal aleatório $\times$ exponencial:** $\mathrm{Laplace}(\mu, b)$.
  - **Soma padronizada ($n \to \infty$):** $\mathcal{N}(\mu, \sigma^2)$ (CLT) e vetor correlacionado $\mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$.

<!--en:cba8f502-->
::: {.slide title="Quatro Distribuições Discretas em Nossos Exemplos Recorrentes"}

<!--en:b03fd427-->
[Funções Massa de Probabilidade Discretas]{.kicker}

<!--en:1a809f7e-->
- Uma PMF discreta atribui massa $P(X = k) \ge 0$ a resultados enumeráveis com $\sum_k P(X = k) = 1$:
  1. **$\mathrm{Bernoulli}(9/13)$:** um lançamento compatível com a frequência empírica da moeda ($0.692$ vs. $0.308$).
  2. **$\mathrm{Binomial}(13, 1/2)$:** número de caras em $13$ lançamentos justos, com pico em $6$ e $7$ ($\mu = 6.5$).
  3. **$\mathrm{Poisson}(4)$:** requisições por minuto a um servidor web à taxa $\lambda = 4$, ilimitada em $\{0, 1, 2, \dots\}$.
  4. **$\mathrm{Categorical}(\mathbf{p})$:** distribuição softmax de quatro classes a partir dos logits $\mathbf{z} = (2, 1, 0.1, -1)$.

<!--en:cae9762b-->
::: {.slide title="A Distribuição de Bernoulli: Um Ensaio Binário"}

<!--en:de672da8-->
[Resultado Único 0/1]{.kicker}

<!--en:8c815701-->
- **Momentos via $X^2 = X$:** $\mathbb{E}[X] = p$ e $\mathrm{Var}(X) = \mathbb{E}[X^2] - p^2 = p(1 - p)$.

<!--en:a3f3d9ce-->
- **Parábola da variância:** $\mathrm{Var}(X) = p(1-p)$ anula-se em $p \in \{0, 1\}$ e atinge o pico em **$1/4 = 0.25$** para uma moeda justa ($p = 1/2$), contra $0.213$ em $p = 9/13$.

<!--en:2abed7fc-->
::: {.slide title="A Distribuição Binomial: Contando Caras em n Lançamentos"}

<!--en:bfc2813e-->
[Soma de Ensaios Independentes de Bernoulli]{.kicker}

<!--en:6c7af69d-->
- **Estrutura combinatória:** $\binom{n}{k}$ ordenações distintas de $k$ caras e $n-k$ coroas, cada uma com probabilidade $p^k(1-p)^{n-k}$.

<!--en:10f63352-->
- **Momentos a partir de $X = \sum_{i=1}^n X_i$:** $\mathbb{E}[X] = np$ e, por independência, $\mathrm{Var}(X) = np(1 - p)$ (se todos os $13$ lançamentos copiassem um único lançamento justo, a variância saltaria $13\times$, de $3.25$ para $42.25$).

<!--en:ea1cb172-->
::: {.slide title="Avaliação Binomial Sem Fatoriais via Razões"}

<!--en:bca767b1-->
[Estabilidade Numérica e Unimodalidade]{.kicker}

<!--en:ff27ced0-->
Avaliar $n!$ causa overflow em ponto flutuante de 64 bits para $n > 170$. Tomar a razão entre probabilidades consecutivas cancela todos os fatoriais:

<!--en:f88bc5b9-->
- **Significado combinatório e pico:** a partir de $k$ caras, qualquer uma das $n - k$ coroas pode virar cara de $k + 1$ maneiras equivalentes; a razão excede $1$ se e somente se $k + 1 < (n + 1)p$, provando que a binomial sobe até um único pico perto de $np$.

<!--en:5b7de97d-->
::: {.slide title="Avaliação Binomial Sem Fatoriais via Razões (cont.)"}

<!--en:bca767b1-2-->
[Estabilidade Numérica e Unimodalidade]{.kicker}

<!--en:11435805-->
::: {.slide title="A Lei dos Eventos Raros: Da Binomial para Poisson"}

<!--en:3d389bf4-->
[Contagens Ilimitadas em Tempo Contínuo]{.kicker}

<!--en:695c476e-->
- **Fatiando o tempo contínuo:** divida um minuto em $n$ pequenos intervalos com probabilidade de chegada $p_n = \lambda/n$; quando $n \to \infty$, $(1 - \lambda/n)^n \to e^{-\lambda}$ e $\binom{n}{k}n^{-k} \to 1/k!$.

<!--en:8b94319b-->
- **Média igual à variância:** para $X \sim \mathrm{Poisson}(\lambda)$, vale $\mathbb{E}[X] = \mathrm{Var}(X) = \lambda$.

<!--en:cb872ee5-->
::: {.slide title="Convergência para o Limite de Poisson e Sobredispersão"}

<!--en:557274fa-->
[Taxa de Aproximação e Diagnósticos de Modelagem]{.kicker}

<!--en:c4d45977-->
- **Taxa de convergência:** a distância de variação total $\frac{1}{2}\sum_k |P_{\mathrm{Bin}}(k) - P_{\mathrm{Poi}}(k)|$ encolhe como $O(1/n)$ ($0.056$ em $n=20$ $\to$ $0.010$ em $n=100$ $\to$ $0.001$ em $n=1000$).

<!--en:781a7b13-->
- **Tráfego no servidor a $\lambda = 4\text{ req/min}$:**
  - Minuto silencioso: $P(X = 0) = e^{-4} \approx 0.0183$.
  - Contagem modal: $P(X = 4) = \frac{4^4}{4!}e^{-4} \approx 0.195$.
  - Rajada ($\ge 10$): $P(X \ge 10) \approx 0.008$.

<!--en:45b7e73b-->
- **Diagnóstico de sobredispersão:** se a variância empírica das contagens excede a média ($\mathrm{Var} \gg \mathbb{E}$), as taxas de chegada flutuam ou se agrupam (use em vez disso uma mistura Gama–Poisson / binomial negativa).

<!--en:3e8061e0-->
::: {.slide title="Distribuições Categórica, Softmax e Multinomial"}

<!--en:3b9f66dc-->
[Rótulos Multiclasse e Contagens de Tokens]{.kicker}

<!--en:475605e7-->
Um classificador de $K$ classes ou modelo de linguagem generaliza a moeda de Bernoulli para $K$ resultados:

<!--en:a13991bc-->
- **Categórica e softmax ($n = 1$ sorteio):** mapeia logits irrestritos $\mathbf{z} \in \mathbb{R}^K$ em probabilidades $P(X = k) = p_k$:
  $$p_k = \frac{e^{z_k}}{\sum_{j=1}^K e^{z_j}}, \qquad -\log P(\mathbf{y}) = -\sum_{k=1}^K y_k \log p_k$$

<!--en:7b1f2f5f-->
- **Uniforme discreta ($\mathrm{Unif}\{1, \dots, n\}$):** $p_k = 1/n$ tem média $\frac{n+1}{2}$ e variância $\frac{n^2 - 1}{12}$ ($3.5$ e $\frac{35}{12}$ para um dado).

<!--en:9ac16832-->
- **Multinomial ($n$ sorteios independentes):** o vetor de contagens $\mathbf{x} = (x_1, \dots, x_K)$ com $\sum_k x_k = n$ tem PMF $\frac{n!}{x_1!\cdots x_K!}\prod_{k=1}^K p_k^{x_k}$, média $n\mathbf{p}$ e covariância $n(\mathrm{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top)$ (elementos fora da diagonal $-np_j p_k < 0$).

<!--en:b6cea9aa-->
Avaliando o softmax nos logits $\mathbf{z} = (2, 1, 0.1, -1)$ e verificando as frequências em $10{,}000$ sorteios:

<!--en:fa812af6-->
::: {.slide title="O Processo de Poisson e Tempos de Espera Exponenciais"}

<!--en:750d1371-->
[Contagens em Janelas vs. Intervalos entre Chegadas]{.kicker}

<!--en:a9f0bcf8-->
- Em um **processo de Poisson** em tempo contínuo com taxa $\lambda$, a contagem em qualquer janela de comprimento $t$ é $N(t) \sim \mathrm{Poisson}(\lambda t)$.

<!--en:5d6b5cb8-->
- **A dualidade fundamental:** o tempo de espera $T$ até a primeira requisição excede $t$ *se e somente se* zero requisições chegam em $[0, t]$:
  $$P(T > t) = P\bigl(N(t) = 0\bigr) = e^{-\lambda t}, \quad t \ge 0$$

<!--en:bfa4e218-->
- Diferenciar $F(t) = 1 - e^{-\lambda t}$ produz a **distribuição exponencial** $T \sim \mathrm{Exp}(\lambda)$:
  $$p(t) = \lambda e^{-\lambda t} \quad (t \ge 0), \qquad \mathbb{E}[T] = \frac{1}{\lambda}, \qquad \mathrm{Var}(T) = \frac{1}{\lambda^2}$$

<!--en:d5e3c356-->
- Em $\lambda = 4\text{/min}$: a espera média é de $15\text{ s}$, enquanto a espera mediana $F^{-1}(0.5) = \frac{\log 2}{\lambda}$ é de $10.4\text{ s}$.

<!--en:1ac8de18-->
::: {.slide title="Ausência de Memória, Esperas Gama e Amostragem"}

<!--en:cf2d394f-->
[Verificação do Fluxo em Tempo Contínuo]{.kicker}

<!--en:456df775-->
- **Propriedade de ausência de memória:** o tempo já esperado $s$ não transmite nenhuma informação sobre a espera restante $t$:
  $$P(T > s + t \mid T > s) = \frac{P(T > s + t)}{P(T > s)} = \frac{e^{-\lambda(s+t)}}{e^{-\lambda s}} = e^{-\lambda t} = P(T > t)$$

<!--en:16ff41d5-->
- **Instante da chegada de ordem $k$ ($T_k \sim \mathrm{Gamma}(k, \lambda)$):** como $T_k > t \iff N(t) \le k - 1$, diferenciar $\sum_{j=0}^{k-1} e^{-\lambda t}\frac{(\lambda t)^j}{j!}$ produz por soma telescópica a **densidade Gama** $p(t) = \frac{\beta^\alpha t^{\alpha-1}e^{-\beta t}}{\Gamma(\alpha)}$, com média $\frac{\alpha}{\beta}$ e variância $\frac{\alpha}{\beta^2}$.

<!--en:b7421a70-->
- **Amostragem por transformada inversa ($T = -\log(1 - U)/\lambda$):** escrever $1 - U$ em vez de $U \in [0, 1)$ evita $-\log(0) = \infty$:

<!--en:19f004aa-->
::: {.slide title="A Distribuição Uniforme Contínua"}

<!--en:27d66424-->
[Densidade Constante e Momentos]{.kicker}

<!--en:25a1fdc5-->
- **Variância por centralização:** deslocar $[a, b]$ para $[-c, c]$ com $c = (b-a)/2$ fornece $\mathrm{Var}(X) = \int_{-c}^c \frac{y^2}{2c}\,dy = \frac{c^2}{3} = \frac{(b-a)^2}{12}$.

<!--en:45814418-->
- **Referências principais:** $U(0, 1)$ tem variância $1/12$; $U(-\sqrt{3}, \sqrt{3})$ tem média $0$ e variância unitária $1$.

<!--en:29240674-->
::: {.slide title="Da Razão Binomial à Parábola Gaussiana"}

<!--en:6de538bf-->
[Dedução de De Moivre–Laplace]{.kicker}

<!--en:74154de4-->
Que forma $\mathrm{Binomial}(n, p)$ assume perto de sua média $np$? Defina $q = 1 - p$, meça a contagem $k = np + x$ por seu deslocamento $x$ até a média e tome o logaritmo da razão sucessiva usando $\log(1 + \epsilon) \approx \epsilon$:

<!--en:35623e71-->
- **Inclinação linear $\implies$ log-probabilidade parabólica:** como cada passo unitário em $x$ altera $\log P$ de $-\frac{x}{npq}$, somar os passos integra para a parábola $\log P(X = np + x) \approx C - \frac{x^2}{2npq}$, ou seja, $P(X = np + x) \approx \frac{1}{\sqrt{2\pi npq}}e^{-x^2/(2npq)}$:

<!--en:a23c295f-->
::: {.slide title="Normalizador Gaussiano, Momentos e Perda Quadrática"}

<!--en:3f337f25-->
[O Truque da Integral em Coordenadas Polares]{.kicker}

<!--en:8e47c401-->
Para normalizar a densidade gaussiana padrão $\phi(y) = \frac{1}{\sqrt{2\pi}}e^{-y^2/2}$, calculamos $I = \int_{-\infty}^\infty e^{-x^2/2}\,dx$ elevando-a ao quadrado em uma integral 2D e passando para coordenadas polares $(x, y) = (r\cos\theta, r\sin\theta)$ com $dx\,dy = r\,dr\,d\theta$:

<!--en:44758ccc-->
- **Variância unitária por partes ($u = x, dv = xe^{-x^2/2}dx$):**
  $$\int_{-\infty}^{\infty} x^2 \phi(x)\,dx = \frac{1}{\sqrt{2\pi}}\left(\bigl[-xe^{-x^2/2}\bigr]_{-\infty}^{\infty} + \int_{-\infty}^{\infty} e^{-x^2/2}\,dx\right) = 0 + 1 = 1$$

<!--en:35df7c38-->
- **Gaussiana geral $X = \mu + \sigma Y \sim \mathcal{N}(\mu, \sigma^2)$:** a mudança de variáveis fornece $p(x) = \frac{1}{\sqrt{2\pi\sigma^2}}\exp\!\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)$, cuja log-verossimilhança negativa $-\log p(y \mid \hat{y}) = \frac{(y - \hat{y})^2}{2\sigma^2} + \frac{1}{2}\log(2\pi\sigma^2)$ é a **perda de erro quadrático**.

<!--en:2b65336f-->
::: {.slide title="O Teorema Central do Limite em Ação"}

<!--en:bc50bf4c-->
[Convergência Universal de Somas Padronizadas]{.kicker}

<!--en:fe29a608-->
- **Teorema central do limite (CLT):** para *qualquer* sequência i.i.d. $X_1, X_2, \dots$ com média $\mu$ e variância finita $0 < \sigma^2 < \infty$, a soma padronizada $S_n = \sum_{i=1}^n X_i$ converge em distribuição para $\mathcal{N}(0, 1)$:
  $$\lim_{n \to \infty} P\!\left(\frac{S_n - n\mu}{\sigma\sqrt{n}} \le y\right) = \Phi(y) = \int_{-\infty}^y \phi(u)\,du$$

<!--en:cd32a8f3-->
- **Observando uniformes tornarem-se gaussianas:** uma única $U(0, 1)$ ($n=1$) é uma caixa plana; $n=2$ é um triângulo; já em $n=8$ e $n=32$, a soma padronizada é visualmente indistinguível de $\phi(y)$.

<!--en:5fb95017-->
- **Por que variância finita é obrigatória:** sorteios de Cauchy ($\sigma^2 = \infty$) nunca convergem ao se tomar a média.

<!--en:8d930244-->
::: {.slide title="A Distribuição de Laplace, Perda L1 e Caudas Pesadas"}

<!--en:c946b0c7-->
[Um Sinal Aleatório Multiplicado por uma Exponencial]{.kicker}

<!--en:4cce817e-->
- **Construção:** multiplique um sinal justo independente $S \in \{\pm 1\}$ por uma exponencial $E \sim \mathrm{Exp}(1/b)$ e desloque por $\mu$ para obter $X = \mu + SE \sim \mathrm{Laplace}(\mu, b)$:
  $$p(x) = \frac{1}{2b}\exp\!\left(-\frac{|x - \mu|}{b}\right)$$

<!--en:ec09f75f-->
- **Momentos a partir de $X = \mu + SE$:** como $S^2 = 1$ e $\mathbb{E}[S] = 0$, seguem $\mathbb{E}[X] = \mu$ e $\mathrm{Var}(X) = \mathbb{E}[E^2] = 2b^2$.

<!--en:f5c419c5-->
- **Papel em aprendizado profundo:**
  - A log-densidade negativa é a **perda $L_1$ / MAE** $|y - \hat{y}|/b$ (minimizada pela mediana amostral robusta a discrepantes).
  - Como distribuição a priori sobre pesos, produz a **regularização $\ell_1$ do LASSO** $\|\mathbf{w}\|_1$.

<!--en:9c7f896b-->
::: {.slide title="Simulando a Massa de Cauda de Laplace vs. Gaussiana"}

<!--en:a7c77eb4-->
[Cinco Vezes Mais Probabilidade Além de 3σ]{.kicker}

<!--en:bfbc0379-->
Com variância igualada $\sigma^2 = 2b^2$, a cauda de Laplace decai como $e^{-|x|/\sigma \cdot \sqrt{2}}$ em vez de $e^{-x^2/(2\sigma^2)}$, concentrando $P(|X - \mu| > 3\sigma) = e^{-3\sqrt{2}} \approx 1.43\%$ além de $3\sigma$, contra $0.27\%$ para uma gaussiana ($5.3\times$ mais pesada):

<!--en:9164cba8-->
**Por que a perda quadrática é sensível a pontos discrepantes:** em um ponto discrepante a $10\sigma$, a NLL gaussiana incorre em penalidade $\frac{1}{2}(10)^2 = 50$, enquanto a NLL de Laplace incorre em $10\sqrt{2} \approx 14.1$, com gradiente constante limitado $\pm 1/b$.

<!--en:44c3b3bf-->
::: {.slide title="A Gaussiana Multivariada e Autoelipsoides"}

<!--en:ecbd6f93-->
[Geometria de Vetores Aleatórios Correlacionados]{.kicker}

<!--en:be38eb99-->
- Um vetor $\mathbf{x} \sim \mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$ em $\mathbb{R}^d$ com covariância simétrica definida positiva $\boldsymbol{\Sigma} \succ \mathbf{0}$ tem densidade:
  $$p(\mathbf{x}) = \frac{1}{(2\pi)^{d/2}|\boldsymbol{\Sigma}|^{1/2}}\exp\!\left(-\frac{1}{2}(\mathbf{x}-\boldsymbol{\mu})^\top\boldsymbol{\Sigma}^{-1}(\mathbf{x}-\boldsymbol{\mu})\right)$$

<!--en:b106d2f5-->
- **Diagonalização espectral:** escrever $\boldsymbol{\Sigma} = \mathbf{V}\mathrm{diag}(\gamma_1, \dots, \gamma_d)\mathbf{V}^\top$ e girar para $\mathbf{u} = \mathbf{V}^\top(\mathbf{x} - \boldsymbol{\mu})$ desacopla o expoente em gaussianas 1D independentes:
  $$(\mathbf{x}-\boldsymbol{\mu})^\top\boldsymbol{\Sigma}^{-1}(\mathbf{x}-\boldsymbol{\mu}) = \sum_{i=1}^d \frac{u_i^2}{\gamma_i}$$

<!--en:32141a56-->
- **Exemplo recorrente $\boldsymbol{\Sigma} = \begin{pmatrix}2&1\\1&2\end{pmatrix}$:** os autovetores $\mathbf{v}_{1,2} = \frac{1}{\sqrt{2}}(1, \pm 1)^\top$ têm autovalores $\gamma_1 = 3, \gamma_2 = 1$ (elipse a $45^\circ$ com semieixos $\propto \sqrt{3} : 1$).

<!--en:a6967033-->
::: {.slide title="Aplicações Lineares e a Reparametrização de Cholesky"}

<!--en:35e909a0-->
[Fechamento Afim e Amostragem de Vetores Correlacionados]{.kicker}

<!--en:8194fac0-->
**Proposição (fechamento afim):** se $\mathbf{x} \sim \mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$ em $\mathbb{R}^d$ e $\mathbf{A} \in \mathbb{R}^{m \times d}$ tem posto linha completo $m \le d$, então

<!--en:b9c84239-->
- **Amostragem via fatoração de Cholesky ($\boldsymbol{\Sigma} = \mathbf{L}\mathbf{L}^\top$):** sorteie ruído normal padrão $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_d)$ e defina $\mathbf{x} = \boldsymbol{\mu} + \mathbf{L}\mathbf{z}$, em que $\mathbf{L}$ é triangular inferior ($\mathbf{L}\mathbf{I}\mathbf{L}^\top = \boldsymbol{\Sigma}$). Para $\boldsymbol{\Sigma} = \begin{pmatrix}2&1\\1&2\end{pmatrix}$, vale $\mathbf{L} = \begin{pmatrix}\sqrt{2} & 0 \\ 1/\sqrt{2} & \sqrt{3/2}\end{pmatrix}$.

<!--en:b91e9ff2-->
- **O truque de reparametrização de VAEs:** como $\mathbf{x} = \boldsymbol{\mu} + \mathbf{L}\mathbf{z}$ é diferenciável em relação a $\boldsymbol{\mu}$ e $\mathbf{L}$ para $\mathbf{z}$ fixo, os gradientes retropropagam de forma limpa através de camadas gaussianas estocásticas.

<!--en:5ee5b552-->
::: {.slide title="Condicionar uma Gaussiana É Regressão Linear"}

<!--en:119817a3-->
[O Truque do Resíduo Ortogonal e o Complemento de Schur]{.kicker}

<!--en:c90005d8-->
Particione $\mathbf{x} = (\mathbf{x}_1, \mathbf{x}_2)$ com média $(\boldsymbol{\mu}_1, \boldsymbol{\mu}_2)$ e covariância em blocos $\boldsymbol{\Sigma} = \begin{pmatrix}\boldsymbol{\Sigma}_{11} & \boldsymbol{\Sigma}_{12} \\ \boldsymbol{\Sigma}_{21} & \boldsymbol{\Sigma}_{22}\end{pmatrix}$. Escolha a matriz de regressão $\mathbf{B} = \boldsymbol{\Sigma}_{12}\boldsymbol{\Sigma}_{22}^{-1}$ para que o resíduo $\mathbf{r} = \mathbf{x}_1 - \mathbf{B}\mathbf{x}_2$ seja não correlacionado com $\mathbf{x}_2$:

<!--en:c7847108-->
- Como $\mathbf{x}_1 = \mathbf{r} + \mathbf{B}\mathbf{x}_2$ e $\mathbf{r} \perp \mathbf{x}_2$, condicionar em $\mathbf{x}_2$ simplesmente desloca $\mathbf{r}$ por $\mathbf{B}\mathbf{x}_2$, fornecendo $\mathbf{x}_1 \mid \mathbf{x}_2 \sim \mathcal{N}(\boldsymbol{\mu}_{1\mid 2}, \boldsymbol{\Sigma}_{1\mid 2})$:
  $$\boldsymbol{\mu}_{1\mid 2} = \boldsymbol{\mu}_1 + \boldsymbol{\Sigma}_{12}\boldsymbol{\Sigma}_{22}^{-1}(\mathbf{x}_2 - \boldsymbol{\mu}_2), \qquad \boldsymbol{\Sigma}_{1\mid 2} = \boldsymbol{\Sigma}_{11} - \boldsymbol{\Sigma}_{12}\boldsymbol{\Sigma}_{22}^{-1}\boldsymbol{\Sigma}_{21}$$

<!--en:672eaee2-->
- **Exemplo recorrente ($x_2 = 2$, $B = 1/2$):** $x_1 \mid x_2 = 2 \sim \mathcal{N}\!\left(0 + \frac{1}{2}(2),\ 2 - \frac{1^2}{2}\right) = \mathcal{N}\!\left(1,\ \frac{3}{2}\right)$:

<!--en:2af70ca3-->
::: {.slide title="Teste de Conceitos: Esperas de Poisson, CLT e Condicionamento"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:10d327ba-->
Teste sua intuição em três cálculos do catálogo de distribuições:

<!--en:7d8a7109-->
1. **Contagens de Poisson vs. esperas exponenciais:** requisições chegam a uma taxa de Poisson de $\lambda = 4$ por minuto. Qual é a probabilidade de um minuto silencioso ($0$ requisições) e qual é a probabilidade de esperar mais de $30$ segundos ($t = 0.5\text{ min}$) pela próxima requisição?

<!--en:77c42351-->
2. **Condicionamento gaussiano bivariado:** seja $(X_1, X_2)$ conjuntamente gaussiano com média $\mathbf{0}$, variâncias unitárias $\Sigma_{11} = \Sigma_{22} = 1$ e correlação $\rho \in (-1, 1)$. Qual é a distribuição condicional $X_1 \mid X_2 = x_2$?

<!--en:cb72c487-->
3. **Por que a gaussianidade conjunta importa:** se $Z \sim \mathcal{N}(0, 1)$ e $S \in \{\pm 1\}$ é um sinal aleatório justo, tanto $Z$ quanto $Y = SZ$ são marginalmente $\mathcal{N}(0, 1)$ com $\mathrm{Cov}(Y, Z) = 0$. Por que $Y \mid Z = 2$ não tem distribuição $\mathcal{N}(0, 1)$?

<!--en:557b98b6-->
**Respostas:**

<!--en:276a51a7-->
1. $P(N(1) = 0) = \mathbf{e^{-4} \approx 0.0183}$. Esperar mais de $t = 0.5\text{ min}$ é o evento $N(0.5) = 0$, que tem probabilidade $e^{-4(0.5)} = \mathbf{e^{-2} \approx 0.1353}$.

<!--en:396a46e8-->
2. Aqui $B = \Sigma_{12}\Sigma_{22}^{-1} = \rho$, logo **$X_1 \mid X_2 = x_2 \sim \mathcal{N}(\rho x_2,\ 1 - \rho^2)$**. Observe que a variância condicional $1 - \rho^2$ nunca depende do valor observado $x_2$.

<!--en:2ab5d2ab-->
3. $(Y, Z)$ **não é conjuntamente gaussiano** (toda a massa concentra-se sobre as duas retas $y = \pm z$). Dado $Z = 2$, $Y$ só pode assumir os valores $+2$ ou $-2$, com probabilidade $1/2$ cada.

<!--en:67b33aaf-->
::: {.slide title="Resumo: Distribuições Discretas de Probabilidade"}

<!--en:ef6e3502-->
[Principais Conclusões (Parte I)]{.kicker}

<!--en:943ea4fc-->
| Distribuição | PMF $P(X = k)$ | Média $\mathbb{E}[X]$ | Variância $\mathrm{Var}(X)$ | Papel em modelagem e aprendizado profundo |

<!--en:b9c61cb7-->
| **$\mathrm{Bernoulli}(p)$** | $p^x(1-p)^{1-x}$, $x \in \{0,1\}$ | $p$ | $p(1-p)$ | Classificação binária e entropia cruzada binária |

<!--en:48830141-->
| **$\mathrm{Binomial}(n, p)$** | $\binom{n}{k}p^k(1-p)^{n-k}$ | $np$ | $np(1-p)$ | Previsões corretas em conjunto de teste com $n$ exemplos |

<!--en:336d67b6-->
| **$\mathrm{Poisson}(\lambda)$** | $\lambda^k e^{-\lambda}/k!$, $k \ge 0$ | $\lambda$ | $\lambda$ | Contagens de chegadas de eventos raros e regressão de contagens |

<!--en:fd11187a-->
| **$\mathrm{Categorical}(\mathbf{p})$** | $p_k = e^{z_k}/\sum_j e^{z_j}$ | $\mathbf{p}$ (one-hot) | $\mathrm{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$ | Softmax multiclasse e previsão de tokens em LLMs |

<!--en:6ef7d960-->
| **$\mathrm{Multinomial}(n, \mathbf{p})$** | $\frac{n!}{x_1!\cdots x_K!}\prod_{k=1}^K p_k^{x_k}$ | $n\mathbf{p}$ | $n(\mathrm{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top)$ | Histogramas saco de palavras e contagens por classe |

<!--en:6786601f-->
| **$\mathrm{Unif}\{1, \dots, n\}$** | $1/n$ | $\frac{n+1}{2}$ | $\frac{n^2 - 1}{12}$ | Indexação aleatória de minilotes e embaralhamento |

<!--en:57f100db-->
::: {.slide title="Resumo: Distribuições Contínuas de Probabilidade"}

<!--en:5327d7c2-->
[Principais Conclusões (Parte II)]{.kicker}

<!--en:3025ad6c-->
| Distribuição | Densidade $p(x)$ | Média $\mathbb{E}[X]$ | Variância $\mathrm{Var}(X)$ | Papel em modelagem e aprendizado profundo |

<!--en:2e59a659-->
| **$\mathrm{Exp}(\lambda)$** | $\lambda e^{-\lambda t}$ ($t \ge 0$) | $1/\lambda$ | $1/\lambda^2$ | Tempos de espera entre chegadas sem memória |

<!--en:812c730e-->
| **$\mathrm{Gamma}(\alpha, \beta)$** | $\frac{\beta^\alpha t^{\alpha-1}e^{-\beta t}}{\Gamma(\alpha)}$ ($t > 0$) | $\alpha/\beta$ | $\alpha/\beta^2$ | Soma de $\alpha$ esperas; distribuição a priori conjugada para taxas |

<!--en:3a1d254b-->
| **$\mathrm{Unif}(a, b)$** | $\frac{1}{b-a}$ em $[a, b]$ | $\frac{a+b}{2}$ | $\frac{(b-a)^2}{12}$ | Semente base de RNG para amostragem por transformada inversa |

<!--en:64f79db8-->
| **$\mathcal{N}(\mu, \sigma^2)$** | $\frac{1}{\sqrt{2\pi\sigma^2}}e^{-(x-\mu)^2/(2\sigma^2)}$ | $\mu$ | $\sigma^2$ | Limite do CLT, perda quadrática e inicialização de pesos |

<!--en:b5df4e2b-->
| **$\mathrm{Laplace}(\mu, b)$** | $\frac{1}{2b}e^{-\|x-\mu\|/b}$ | $\mu$ | $2b^2$ | Perda robusta $L_1$ / MAE e esparsidade $\ell_1$ do LASSO |

<!--en:b93e8bfa-->
| **$\mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$** | $(2\pi)^{-d/2}\|\boldsymbol{\Sigma}\|^{-1/2}e^{-\frac{1}{2}\|\mathbf{x}-\boldsymbol{\mu}\|_{\boldsymbol{\Sigma}^{-1}}^2}$ | $\boldsymbol{\mu}$ | $\boldsymbol{\Sigma}$ | Reparametrização de Cholesky em VAEs e condicionamento em GPs |
