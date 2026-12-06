<!--en:124938d3-->
# Métodos de Gradiente Estocástico

<!--en:68dc6425-->
Treinar uma rede neural quase nunca usa o gradiente exato de sua perda.
Em vez de percorrer todo o conjunto de dados a cada atualização, cada passo
calcula o gradiente em um minilote aleatório de algumas centenas de exemplos. Todas as
seções até aqui supuseram gradientes exatos, nos quais a curvatura determina o número
de passos e a convexidade transforma qualquer ponto estacionário em um minimizador global. Um
gradiente de minilote aponta na direção certa em média, mas é ruidoso,
e esse ruído muda a questão central da otimização: deixa de ser quantos passos
uma execução exige e passa a ser quão perto do minimizador ela consegue chegar. Esta seção investiga qual é o custo
do ruído no gradiente e como podemos superá-lo.

<!--en:106f3fd0-->
Até a perda mais simples possível revela esse custo. Considere
$f(x) = \tfrac12 x^2$, cujo minimizador é $0$, e suponha que somemos ruído
independente de variância unitária a cada gradiente enquanto damos passos constantes de tamanho
$\eta = 0.1$. Com gradientes exatos, cada passo reduziria $x$ em um décimo,
levando o iterado tão perto de $0$ quanto quiséssemos. Com gradientes ruidosos, o
iterado nunca estaciona: seu valor quadrático médio converge para $0.1/1.9 \approx 0.053$, de modo que
ele vagueia a uma distância de aproximadamente $0.23$ do minimizador, não importa quantos passos demos.
Três grandezas determinam quão baixa a perda pode ficar: a intensidade do
ruído, o tamanho de passo e o número de passos que podemos pagar.

<!--en:aad476a7-->
Começamos quantificando o ruído de um gradiente de minilote. Em uma função objetivo
quadrática, calculamos em seguida em que patamar um tamanho de passo fixo estagna e quantos passos são
necessários para chegar até lá. Depois, mostramos como tamanhos de passo decrescentes eliminam essa estagnação
e qual constante um cronograma $1/k$ exige, antes de limitar o erro que um
passo constante ajustado para um orçamento fixo alcança tanto em perdas convexas quanto não convexas.
Por fim, mostramos como cancelar o ruído em um conjunto de treinamento finito usando
um gradiente de referência armazenado. Vale manter três conclusões em mente
ao longo de toda a seção: o piso de ruído é proporcional ao tamanho de passo, um cronograma $1/k$
precisa de uma constante suficientemente grande para atingir sua taxa e um orçamento fixo de $K$
passos pede um tamanho de passo proporcional a $1/\sqrt{K}$. A subseção final
sobre redução de variância pode ser pulada em uma primeira leitura.

<!--en:b8c3634a-->
## Gradientes de Minilote

<!--en:3bf0eee5-->
### O Custo de um Gradiente Completo

<!--en:3712bc78-->
Uma função objetivo típica de treinamento tira a média das perdas de $n$ exemplos,

<!--en:ee182e18-->
em que $f_i$ é a perda no exemplo $i$ e $\mathbf{x} \in \mathbb{R}^d$ armazena
os parâmetros do modelo. Como seu gradiente
$\nabla f = \tfrac1n \sum_i \nabla f_i$ também é uma média, avaliá-lo
consulta todos os $n$ exemplos. Quando $n = 10^9$, um único passo da descida de gradiente
exige uma passagem completa pelo conjunto de dados, e a descida de gradiente tipicamente precisa de
milhares de passos. Mesmo no exemplo recorrente deste capítulo,
$\tfrac12(x_1^2 + 1000\,x_2^2)$, cujas curvaturas diferem por um fator de
$1000$, o passo fixo ótimo requer cerca de $7{,}000$ iterações para reduzir
o erro um milhão de vezes (veja a :numref:`sec_mdl-gradient-based-optimization`).
A **descida de gradiente estocástica** (SGD) evita esse custo substituindo a média
completa pela média sobre um **minilote** aleatório $\mathcal{B}$ de $b$
índices,

<!--en:74d18f65-->
Cada passo passa a inspecionar apenas $b$ exemplos em vez de $n$: um minilote de
$b = 256$ dentre $10^9$ exemplos é cerca de quatro milhões de vezes mais barato do que uma
passagem completa. Ao longo desta seção, $k$ indexa os passos do otimizador, e o tamanho
de passo $\eta_k$ pode variar com $k$. Para nossa análise, sorteamos a cada passo um novo
minilote cujos $b$ índices são independentes e uniformes em $\{1, \ldots, n\}$
(amostragem com reposição). Laços reais de treinamento costumam embaralhar o conjunto de dados
e amostrar sem reposição, o que multiplica a variância do gradiente deduzida
abaixo por $(n-b)/(n-1)$ — um fator próximo de um sempre que $b \ll n$
(veja a :numref:`sec_sgd`).

<!--en:9a7d8915-->
### Ausência de Viés e a Lei $1/b$

<!--en:479aa5c1-->
Quão acurado é um gradiente de minilote? Duas grandezas capturam sua qualidade: sua
média, que informa se ele aponta na direção certa em média, e
sua distância quadrática média até o gradiente verdadeiro, que chamamos de *potência de
ruído*. Essa potência de ruído depende do quanto os gradientes dos exemplos individuais
se dispersam em torno de sua média, conforme medido por sua matriz de covariância.

<!--en:7cd31abb-->
**Proposição (gradientes de minilote são não viesados com potência de ruído
$\operatorname{tr}\boldsymbol{\Sigma}/b$).** *Fixe $\mathbf{x}$ e seja*

<!--en:d2f03285-->
*a covariância do gradiente de um único exemplo sorteado uniformemente. Se os $b$
índices de $\mathcal{B}$ são independentes e uniformes em $\{1, \ldots, n\}$, então*

<!--en:646b3c13-->
**Demonstração.** Para um único índice uniforme $i$,
$\mathbb{E}[\nabla f_i(\mathbf{x})] = \tfrac1n \sum_i \nabla f_i(\mathbf{x}) = \nabla f(\mathbf{x})$.
Cada termo do minilote tem, portanto, média $\nabla f(\mathbf{x})$, assim como
sua média amostral. Como os $b$ índices são independentes e cada termo tem
covariância $\boldsymbol{\Sigma}$, a covariância de sua soma é
$b\boldsymbol{\Sigma}$, e dividir por $b$ reescalona a covariância por $1/b^2$,
resultando em $\boldsymbol{\Sigma}/b$. Por fim, a norma quadrática esperada de qualquer
vetor aleatório de média zero é igual ao traço de sua matriz de covariância.
$\blacksquare$

<!--en:b8659d9e-->
Durante a otimização, $\mathbf{x}$ é o iterado atual $\mathbf{x}_k$ e o
minilote é sorteado independentemente dos passos passados, de modo que ambas as identidades valem
condicionalmente a $\mathbf{x}_k$. Observe que a ausência de viés depende da amostragem
uniforme: se um amostrador sorteia o exemplo $i$ com probabilidade $p_i$, cada gradiente
deve ser reponderado por $1/(np_i)$ para manter o estimador não viesado.

<!--en:c887a8a8-->
Como a potência de ruído decai como $1/b$, sua amplitude quadrática média
decai apenas como $1/\sqrt{b}$: reduzir o ruído do gradiente dez vezes exige
cem vezes mais exemplos por passo. Enquanto isso, o sinal do gradiente verdadeiro
tem norma quadrática $\|\nabla f\|^2$ independentemente do tamanho do lote. Sinal e ruído
têm a mesma potência no tamanho de lote
$b_{\textrm{noise}} = \operatorname{tr}\boldsymbol{\Sigma}/\|\nabla f\|^2$,
que o texto principal chama de *escala de ruído do gradiente* (veja a :numref:`sec_batch_size`);
o Exercício :exref:`ex_mdl-gradient-based-optimization-use-eqref-eq-mdl` deduz
sua contrapartida ponderada pela curvatura.

<!--en:2f5eeac2-->
Para ver o tamanho desse ruído em dados concretos, montamos um pequeno
problema de regressão logística que reutilizaremos no experimento de tamanho de passo
abaixo. Ele tem $n = 200$ exemplos $\mathbf{a}_i \in \mathbb{R}^5$ com atributos normais
padrão, rótulos $y_i \in \{-1, +1\}$ gerados por um modelo logístico
com pesos verdadeiros $(1, -2, 1.5, 0, 2)$ e a perda regularizada

<!--en:dc84b34d-->
A penalidade quadrática torna $f$ fortemente convexa com $\mu \ge 0.1$. O gradiente
do exemplo $i$ é
$\nabla f_i(\mathbf{x}) = -y_i s_i \mathbf{a}_i + 0.1\,\mathbf{x}$, em que
$s_i = 1/(1 + e^{y_i \mathbf{a}_i^\top \mathbf{x}})$ é a probabilidade que
o modelo atribui ao rótulo incorreto. A célula abaixo gera o conjunto de dados e
define a perda juntamente com uma função auxiliar vetorizada que retorna todos os $n$
gradientes por exemplo como as linhas de uma matriz de dimensão $n \times d$.

<!--en:d50682b6-->
Como a proposição é exata, a simulação serve principalmente como verificação básica e
para mostrar a escala real de $\operatorname{tr}\boldsymbol{\Sigma}$ nesse
problema. Abaixo, avaliamos $10{,}000$ minilotes aleatórios de cada tamanho em
$\mathbf{x} = \mathbf{0}$ e comparamos o erro empírico com
$\operatorname{tr}\boldsymbol{\Sigma}/b$.

<!--en:a4f13276-->
A potência de ruído de um único exemplo $\operatorname{tr}\boldsymbol{\Sigma}$ é cerca de
$1.1$ e, nos quatro tamanhos de lote, o erro medido coincide com
$\operatorname{tr}\boldsymbol{\Sigma}/b$ a menos de alguns pontos percentuais de flutuação
amostral. Conhecendo o ruído de um único passo, podemos agora perguntar o que esse ruído
provoca ao longo de toda uma execução de otimização.

<!--en:349f11f8-->
### O Piso de Ruído

<!--en:f875d0eb-->
O ruído do gradiente se cancela em média ao longo de muitos passos, ou ele se acumula?
A :numref:`sec_sgd` mediu a nuvem na qual o SGD se acomoda dentro de um vale e
deduziu seu raio. Aqui resolvemos toda a trajetória em forma fechada, o que
também informa quantos passos são necessários para alcançar essa nuvem. O caso mais simples
já contém todo o mecanismo: uma única coordenada de uma quadrática,
$f(x) = \tfrac12 \lambda x^2$ com curvatura $\lambda > 0$ e minimizador $0$.
Modele o gradiente estocástico como o gradiente verdadeiro $\lambda x_k$ mais um ruído
aleatório $\xi_k$ com média zero dado $x_k$ e variância $\sigma^2$. Aqui,
$\sigma^2$ faz o papel de um elemento diagonal de $\boldsymbol{\Sigma}/b$, de modo que
toda grandeza proporcional a $\sigma^2$ escala como $1/b$. Um passo do SGD escreve-se como

<!--en:2d999506-->
Em cada passo, a parte determinística puxa o iterado em direção ao minimizador pelo
fator $\rho$, exatamente como faz a descida de gradiente exata, enquanto a parte estocástica
aplica um impulso aleatório $-\eta\xi_k$. Para acompanhar o tamanho do iterado,
seguimos seu segundo momento $e_k = \mathbb{E}[x_k^2]$. Elevando a atualização ao quadrado e
tomando a esperança, o termo cruzado $-2\rho\eta\,\mathbb{E}[x_k \xi_k]$
se anula porque $\xi_k$ tem média zero condicionado a $x_k$, restando

<!--en:4ee61622-->
Cada passo contrai o segundo momento por $\rho^2$ e injeta uma nova potência de
ruído $\eta^2\sigma^2$. Quase todos os resultados desta seção podem ser lidos diretamente
dessa única recursão. Uma recorrência linear com termo forçante constante é resolvida
encontrando seu ponto fixo $V$, em que $V = \rho^2 V + \eta^2\sigma^2$.
Subtrair essa equação de ponto fixo da recursão mostra que o
resíduo $e_k - V$ encolhe por $\rho^2$ a cada passo, fornecendo

<!--en:aea47cfe-->
com o **piso de ruído**

<!--en:d78d590b-->
O piso cresce linearmente com o tamanho de passo e com a variância do ruído, e diminui
inversamente com a curvatura. Ambas as fórmulas exigem $0 < \eta < 2/\lambda$, o
mesmo teto de estabilidade da descida de gradiente exata em uma quadrática; acima dele, o
segundo momento diverge mesmo sem ruído.

<!--en:96613c93-->
A trajetória se divide nitidamente em duas fases. O transiente
$\rho^{2k}(e_0 - V)$ decai geometricamente, tal como na descida de gradiente
determinística, ao passo que o piso $V$ é puramente efeito do ruído. Longe do
minimizador, o transiente domina e o SGD se comporta de modo muito parecido com a descida de gradiente.
Perto do minimizador, a atração para dentro $\eta\lambda x$ enfraquece enquanto os
impulsos aleatórios mantêm a mesma variância $\eta^2\sigma^2$, até que ambos se equilibram em
$e = V$. A partir daí, o iterado nunca converge; em vez disso, sua distribuição
se acomoda em uma **bola de ruído** estacionária ao redor do minimizador cujo
raio quadrático médio, aproximadamente $\sqrt{\eta\sigma^2/(2\lambda)}$, escala como
$\sqrt{\eta}$. A :numref:`fig_mdl-opt-sgd-noise-ball` ilustra ambas as fases em
uma bacia quadrática bidimensional.

<!--en:b7a105de-->
![Descida de gradiente e SGD com passo fixo em $\tfrac12\|\mathbf{x}\|^2$ com $\eta=0.15$ e ruído de gradiente com desvio padrão $0.6$. A trajetória de lote completo converge para o minimizador, enquanto o SGD desce como a descida de gradiente e depois flutua dentro de uma bola de ruído. Os círculos tracejados marcam a bola de ruído nesse tamanho de passo e na metade dele; seus raios, desenhados em três vezes a distância quadrática média por coordenada $\sqrt{\eta\sigma^2/(2\lambda)}$ para envolver a dispersão, diferem por um fator de $\sqrt{2}$.](../img/mdl-opt-sgd-noise-ball.svg)

<!--en:8766c256-->
Na prática, estamos interessados na perda esperada, e não na distância quadrática.
Como $\mathbb{E} f(x_k) = \tfrac12 \lambda e_k$, o piso da perda é

<!--en:cbc1ce30-->
Surpreendentemente, para passos pequenos a curvatura $\lambda$ se cancela por completo: uma
direção mais plana deixa o iterado vagar mais longe, exatamente pelo fator que
sua baixa curvatura desconta da perda.

<!--en:016b8601-->
Em uma quadrática $d$-dimensional, as coordenadas ao longo dos autovetores da
hessiana se desacoplam em $d$ cópias independentes dessa recursão escalar, cada uma
com seu próprio autovalor $\lambda_i$ e variância de ruído $\sigma_i^2$. O piso total
da perda esperada é, portanto, a soma
$\sum_i \eta\sigma_i^2/(2(2 - \eta\lambda_i))$. Como os $\sigma_i^2$ são
os elementos diagonais de $\boldsymbol{\Sigma}/b$ na autobase, sua soma vale
$\operatorname{tr}\boldsymbol{\Sigma}/b$. Sempre que todo $\eta\lambda_i \ll 1$,
o piso total da perda simplifica-se para aproximadamente
$\eta\operatorname{tr}\boldsymbol{\Sigma}/(4b)$, que depende do tamanho de passo
e do tamanho do lote apenas por meio de sua razão $\eta/b$. Reduzir o tamanho de passo pela metade e
dobrar o tamanho do lote reduzem o piso exatamente pelo mesmo fator — o
acoplamento por trás das regras de taxa de aprendizado para grandes lotes na
:numref:`sec_batch_size`.

<!--en:86ad2857-->
Com que rapidez uma execução atinge seu piso? Tome $\lambda = \sigma = 1$, como no
exemplo de abertura, em que $\eta = 0.1$ produziu $V = 0.053$. Elevar o passo para
$\eta = 0.3$ eleva o piso para $V = 0.176$ (um pouco mais que o triplo,
com piso de perda igual a $0.088$). Partindo de $x_0 = 3$ ($e_0 = 9$), o
transiente $e_k - V$ cai abaixo de um décimo de $V$ após $36$ passos em $\eta = 0.1$
($\rho^2 = 0.81$), em comparação com apenas $9$ passos em $\eta = 0.3$
($\rho^2 = 0.49$). Reduzir o tamanho de passo a um terço reduz o piso aproximadamente a um
terço, mas exige quatro vezes mais passos para alcançá-lo. Cada método no
restante desta seção é uma maneira diferente de lidar com essa contrapartida entre
velocidade e acurácia.

<!--en:639cb270-->
Voltemos agora ao nosso exemplo recorrente $\tfrac12(x_1^2 + 1000\,x_2^2)$, modelando o
ruído diretamente ao somar ruído independente de média zero e variância $\sigma^2 = 1$
a cada coordenada do gradiente $(x_1, 1000\,x_2)$ em todos os passos. As duas
coordenadas obedecem à recursão escalar com $\lambda_1 = 1$ e
$\lambda_2 = 1000$. Defina $\eta = 1/L = 10^{-3}$, metade do teto de estabilidade
$2/1000$. A coordenada rígida tem $\rho_2 = 0$: um único passo apaga seu
transiente por completo, deixando-a em seu piso $V_2 = 10^{-3}/1000 = 10^{-6}$.
A coordenada lenta tem $\rho_1 = 0.999$ e piso
$V_1 = 10^{-3}/1.999 = 5.0 \times 10^{-4}$, e seu transiente leva
$\log 1000/(-2\log 0.999) \approx 3{,}450$ passos para cair mil vezes. O
piso total da perda é $7.5 \times 10^{-4}$, dividido entre $2.5 \times 10^{-4}$
da coordenada lenta e $5 \times 10^{-4}$ da coordenada rígida. Note a
ironia: a coordenada rígida que a descida de gradiente elimina em um único passo
responde por dois terços do piso da perda, porque em $\eta\lambda_2 = 1$ seu
piso de perda é $\eta\sigma^2/2$, o dobro do valor de passo pequeno $\eta\sigma^2/4$.
O mau condicionamento desacelera a direção plana, enquanto o ruído eleva a perda
ao longo de ambas.

<!--en:253c1ab5-->
Nosso piso em forma fechada é exato apenas para uma quadrática com ruído aditivo. A seguir,
testamos se a lei de escala “piso proporcional a $\eta$” continua valendo na
perda logística não quadrática e vemos como tamanhos de passo decrescentes rompem esse
piso.

<!--en:86123d71-->
## Decaimento do Tamanho de Passo

<!--en:27d5de3d-->
### As Condições de Robbins–Monro

<!--en:f15c05a1-->
Como o piso de ruído escala linearmente com $\eta$, alcançar de fato o
minimizador exige diminuir o tamanho de passo em direção a zero. Se o diminuirmos rápido demais,
porém, o iterado estagna antes de chegar à meta: com gradientes de tamanho unitário,
a distância total percorrida não pode ultrapassar $\sum_k \eta_k$. As condições
clássicas de :citet:`Robbins.Monro.1951` capturam ambos os requisitos de uma só vez,

<!--en:4e2d00f5-->
A primeira condição garante que o iterado possa se afastar arbitrariamente de
seu ponto inicial, enquanto a segunda mantém finita a variância acumulada injetada pelo
ruído, $\sigma^2 \sum_k \eta_k^2$. O cronograma $\eta_k = c/k$
satisfaz ambas as condições, ao passo que $\eta_k = c/\sqrt{k}$ e um passo constante
satisfazem apenas a primeira. Juntamente com gradientes não viesados cuja variância cresce
no máximo quadraticamente com a distância até o minimizador, essas duas condições
garantem que o SGD convirja para o minimizador de qualquer perda fortemente convexa
:cite:`Robbins.Monro.1951,Bottou.Curtis.Nocedal.2018`.

<!--en:204d3a0c-->
Em nossa quadrática escalar, a convergência em média quadrática exige na verdade menos.
Desenrolar a recursão mostra que $e_k \to 0$ sempre que $\eta_k \to 0$ e
$\sum_k \eta_k = \infty$ (com $\eta_k < 2/\lambda$); em particular,
$\eta_k = c/\sqrt{k}$ produz $e_k \approx c\sigma^2/(2\lambda\sqrt{k})$, que
simplesmente acompanha o piso instantâneo do passo corrente.
A condição mais forte de somabilidade quadrática é o que o teorema geral exige
para garantir convergência ao longo de quase toda trajetória amostral individual.

<!--en:6d72e248-->
Restam duas perguntas para uma função objetivo não quadrática: o piso de ruído continua
escalando linearmente com $\eta$, e um cronograma decrescente consegue descer abaixo dele? Para
verificar isso em nosso problema de regressão logística, calculamos primeiro o ótimo de
referência $f^\star$ com $4{,}000$ passos de gradiente completo e, em seguida, definimos um laço de
SGD em minilotes que registra a lacuna de subotimalidade $f(\mathbf{x}_k) - f^\star$ a
cada passo.

<!--en:4bd8e5d1-->
Se o modelo quadrático for um guia confiável, reduzir pela metade um tamanho de passo fixo deve
reduzir pela metade a lacuna na qual o SGD estagna. Executamos $4{,}000$ passos com $b = 8$ usando
passos constantes $\eta = 0.8$ e $\eta = 0.4$, ao lado do cronograma decrescente
$\eta_k = 80/(k + 100) = 0.8/(1 + k/100)$, que começa em $0.8$. A célula
imprime a lacuna média nos $1{,}000$ passos finais de cada execução, informa as
razões entre elas e traça médias móveis de $100$ passos em eixos log–log.

<!--en:b78def87-->
Ambas as execuções de passo fixo estagnam. Em $\eta = 0.8$, a lacuna média nos últimos
$1{,}000$ passos se acomoda em torno de $1$ a $2 \times 10^{-2}$, e reduzir o tamanho de passo
pela metade a reduz aproximadamente pela metade: em execuções repetidas, a razão oscila
entre cerca de $1.7$ e $2.8$, centrada no fator de $2$ previsto pelo
modelo quadrático, muito embora a perda logística não seja quadrática. Enquanto isso, o
cronograma decrescente termina cerca de $20$ a $90$ vezes abaixo do piso de $\eta = 0.8$,
e sua curva no gráfico log–log continua apontando para baixo apesar das oscilações do
minilote. Seus passos iniciais grandes cobrem rapidamente a distância até o minimizador,
enquanto seus passos finais pequenos encolhem a bola de ruído.

<!--en:ae41e77f-->
### A Constante em um Cronograma $1/k$

<!--en:2063355a-->
O cronograma $\eta_k = c/(k + k_0)$ satisfaz ambas as condições de Robbins–Monro
para qualquer $c > 0$, com o deslocamento $k_0$ mantendo os passos iniciais com segurança abaixo
do teto de estabilidade. Será que toda escolha de $c$ atinge uma taxa $O(1/k)$? A
quadrática escalar com curvatura $\lambda = \mu$ dá uma resposta exata. Escrevendo
$t = k + k_0$, a recursão do segundo momento torna-se

<!--en:13054f88-->
Aqui a contração enfraquece como $1/t$, enquanto a potência de ruído injetada cai
como $1/t^2$. Qual efeito domina depende criticamente de $c$: se $c$ for pequeno
demais, o tamanho de passo encolhe mais rápido do que o iterado consegue contrair em direção ao
minimizador, de modo que o próprio cronograma vira o gargalo em vez do ruído.

<!--en:3f79e238-->
**Proposição (a constante de um cronograma $1/k$).** *No modelo escalar com
curvatura $\mu$ e tamanhos de passo $\eta_k = c/(k + k_0)$, se $2c\mu > 1$, então
$k\, e_k \to A$, em que*

<!--en:657a49ca-->
*Se $2c\mu < 1$, então $e_k$ decai como $k^{-2c\mu}$, estritamente mais devagar que
$1/k$, e na fronteira $2c\mu = 1$ ele decai como $\log k / k$. Para todo
$c > 0$, tem-se $e_k \to 0$.*

<!--en:3bf90d9d-->
Omitimos a demonstração completa aqui, deduzindo a constante $A$ pela comparação dos termos
dominantes e esboçando os outros dois regimes de modo informal; o Exercício
:exref:`ex_mdl-gradient-based-optimization-one-over-k-constant` fornece uma
demonstração completa por indução acima do limiar e pelo desenrolamento da recursão
abaixo dele.

<!--en:9ad4b89a-->
**Dedução da constante.** Tente a forma assintótica $e_k \approx A/t$. O
lado esquerdo da recursão é $A/(t+1) \approx A/t - A/t^2$. No
lado direito, expandir $(1 - c\mu/t)^2 \approx 1 - 2c\mu/t$ produz
$A/t - 2c\mu A/t^2 + c^2\sigma^2/t^2$ a menos de termos de ordem $t^{-3}$. Os termos em $1/t$
coincidem automaticamente, e igualar os coeficientes de $1/t^2$ fornece
$-A = -2c\mu A + c^2\sigma^2$, ou $A(2c\mu - 1) = c^2\sigma^2$. Observe o
termo sutil à esquerda: avançar de $t$ para $t+1$ contribui com $-A/t^2$,
que tem a mesma ordem do termo de contração e cria o limiar
$2c\mu > 1$. Ignorar esse deslocamento preveria falsamente $A = c\sigma^2/(2\mu)$
para todo $c > 0$.

<!--en:b3e3f3b7-->
**Abaixo do limiar (informalmente).** Quando $2c\mu < 1$, a contração
acumulada define a taxa de decaimento tanto para o erro inicial quanto para o ruído inicial.
Como $\log(1 - u) \approx -u$ e $\sum_{j \le t} 1/j \approx \log t$, o
produto das contrações se comporta como
$\prod_{j}(1 - c\mu/(j + k_0))^2 \approx (k_0/t)^{2c\mu}$, que decai mais
lentamente do que $1/t$. Na fronteira $2c\mu = 1$, o ruído injetado no passo $j$
sobrevive até o passo $t$ com peso aproximado $c^2\sigma^2/(jt)$, e somar sobre
$j$ produz o fator extra $\log k$.

<!--en:945084b5-->
Para ver essa sensibilidade em números, tome $\mu = \sigma = 1$. Definir $c = 1$
dá $A = 1$, e iterar a recursão a partir de $e_0 = 1$ com $k_0 = 10$
produz $k\, e_k = 1.0001$ em $k = 10^6$. Dobrar para $c = 2$ eleva a
constante apenas modestamente, para $A = 4/3$. Cair abaixo do limiar é muito mais
danoso: $c = 0.25$ produz uma inclinação log–log de $-0.50$ entre $k = 10^5$ e
$10^6$, e $c = 0.1$ produz uma inclinação de apenas $-0.20$. Minimizar $A$ em relação a $c$
fornece a constante ótima $c = 1/\mu$, para a qual $A = \sigma^2/\mu^2$ e
$e_k \approx \sigma^2/(\mu^2 k)$. Notavelmente, tirar a média dos iterados de uma
execução com passo constante atinge exatamente a mesma constante ótima sem precisar decair o
tamanho de passo (Exercício
:exref:`ex_mdl-stochastic-gradient-methods-iterate-averaging`). O limiar abrupto
em $c = 1/(2\mu)$ torna cronogramas $1/k$ frágeis na prática: a
menor curvatura $\mu$ raramente é conhecida, e subestimar $c$ sacrifica a
própria taxa de convergência. Essa fragilidade é uma das principais razões pelas quais cronogramas
práticos de taxa de aprendizado decaem mais devagar que $1/k$.

<!--en:8887ac2d-->
No exemplo recorrente $\tfrac12(x_1^2 + 1000\,x_2^2)$, o deslocamento $k_0$
cria uma segunda dificuldade. A estabilidade logo no primeiro passo exige
$c/k_0 < 2/L$, ou $k_0 > cL/2$. Escolher a constante ótima $c = 1/\mu = 1$
para a coordenada lenta força, portanto, $k_0 > 500$. Com $k_0 = 1000$ e
$\mathbf{x}_0 = (1, 1)$, o transiente da coordenada lenta ainda retém uma
fração $(k_0/(k + k_0))^2 \approx 0.008$ de seu erro inicial após
$k = 10^4$ passos, deixando a perda esperada em $4.2 \times 10^{-3}$ — mais de
cinco vezes pior que o piso de passo constante de $7.5 \times 10^{-4}$. Os
passos iniciais pequenos exigidos pela coordenada rígida travam o avanço da coordenada
lenta, e o número de condicionamento reaparece dentro de $k_0$.

<!--en:e50c62a9-->
### Formatos de Cronograma sob a Recursão Exata

<!--en:03db2ab2-->
O treinamento moderno raramente usa decaimento $1/k$; em vez disso, prefere-se o
decaimento cosseno e o esquema aquecimento–estável–decaimento, que a :numref:`sec_scheduler` compara em
redes neurais. Embora nenhum teorema geral ordene esses cronogramas em redes
profundas, nosso modelo quadrático permite calcular a perda esperada de *qualquer*
cronograma de forma exata, sem amostragem e sem ruído aleatório. Como nossa dedução
anterior da recursão do segundo momento vale passo a passo mesmo quando $\eta_k$
varia, temos simplesmente

<!--en:83ba5d3f-->
Iterar essa atualização calcula a curva exata da perda esperada ao longo de um orçamento de
$K$ passos em $K$ multiplicações. Comparamos quatro formatos sobre o mesmo orçamento
$K$, ilustrados na :numref:`fig_mdl-opt-schedule-zoo`: um passo constante
$\eta_0$; o cronograma $1/k$ dado por $c/(k + k_0)$ com $c = \eta_0 k_0$ para que ele
também comece em $\eta_0$; o **decaimento cosseno** :cite:`Loshchilov.Hutter.2016`; e o esquema
**aquecimento–estável–decaimento** (WSD) :cite:`Hu.Tu.Han.ea.2024`, que mantém $\eta_0$
constante durante os primeiros $80\%$ do orçamento e depois decai linearmente até zero:

<!--en:f4b96de3-->
Tanto o cosseno quanto o WSD começam em $\eta_0$ e terminam em zero, mas o cosseno decai
continuamente durante toda a execução, enquanto o WSD adia todo o decaimento para o quinto
final. Omitimos a breve rampa inicial de aquecimento (discutida na
:numref:`subsec_mdl-schedules-warmup`) porque o modelo quadrático já é
estável em $\eta_0$ desde o passo zero. O WSD é popular no pré-treinamento em larga escala
por um motivo operacional: qualquer ponto de salvamento de seu platô constante pode sofrer
decaimento até qualquer horizonte escolhido, de modo que o orçamento total não precisa ser fixado de
antemão. Nosso modelo quadrático avalia a perda esperada final, e não essa
flexibilidade.

<!--en:f6b32a42-->
![Formatos de cronograma ao longo de um orçamento $K$: constante, decaimento $1/k$ (rotulado $c/k$), cosseno e aquecimento–estável–decaimento (WSD), cada um precedido por um curto aquecimento linear omitido no cálculo abaixo. A figura traça as sequências de tamanho de passo; a perda esperada que cada uma produz no modelo quadrático é calculada abaixo.](../img/mdl-opt-schedule-zoo.svg)

<!--en:0f81b771-->
Qual desses quatro cronogramas atinge a menor perda final? Vale a pena
arriscar um palpite antes de rodar os números. A célula abaixo itera a recursão exata
com $\lambda = \sigma = 1$, $K = 2000$, $\eta_0 = 0.3$, $x_0 = 3$
e $k_0 = 50$ para o cronograma $1/k$, imprimindo a perda esperada em $80\%$ do
orçamento e ao final antes de traçar $\mathbb{E} f(x_k)$.

<!--en:bdf5ba8a-->
Como a recursão é determinística, os números são idênticos em todas as execuções.
O passo constante chega a menos de um décimo de seu piso de perda $0.0882$ já no passo $9$
e permanece lá. O WSD *é* a própria execução constante até o início de sua fase de decaimento, portanto em
$80\%$ do orçamento ele está exatamente no mesmo piso; seus $400$ passos finais
reduzem então a perda por um fator de $14.4$, descendo a $6.1 \times 10^{-3}$,
o que responde por todo o seu ganho. O decaimento cosseno e o decaimento $1/k$ terminam próximos
um do outro, em $1.7 \times 10^{-3}$ e $1.9 \times 10^{-3}$, cerca de três a
quatro vezes abaixo do WSD.

<!--en:774ed9a5-->
O valor final de $1/k$ acompanha de perto nossa proposição: aqui
$c = 0.3 \cdot 50 = 15$, resultando em $A = 225/29 \approx 7.8$ e
$\mathbb{E} f(x_K) \approx \tfrac12 A/(K + k_0) = 1.9 \times 10^{-3}$. Tenha em
mente que essa ordenação é exata para esses parâmetros quadráticos e não precisa se
transferir diretamente para redes neurais. Na própria quadrática, manter um
platô constante não melhora a perda final: alongar a fase de decaimento do WSD
reduz a perda final monotonicamente, chegando a $2.7 \times 10^{-3}$ para um
decaimento linear ao longo de toda a execução.

<!--en:70947fb4-->
## Taxas para um Orçamento Fixo

<!--en:0b9296e6-->
Um cronograma decrescente é projetado para uma execução por tempo indefinido. Na prática, contudo,
geralmente conhecemos nosso orçamento computacional $K$ de antemão, o que reformula a pergunta:
qual tamanho de passo constante devemos escolher para $K$ passos, e qual acurácia ele
garante? Sem convexidade forte, não há fator de contração geométrica
nem piso de ruído exato, por isso demonstramos cotas superiores em vez de trajetórias
exatas. Ambas as cotas abaixo compartilham a mesma estrutura de dois termos: um termo
transiente que decresce como $1/(\eta K)$ somado a um termo de ruído que cresce como $\eta$.
Equilibrar os dois seleciona $\eta \propto 1/\sqrt{K}$, como mostrado na
:numref:`fig_mdl-opt-budget-tradeoff`.

<!--en:c3535668-->
![A cota de dois termos $D^2/(2\eta K)+\eta G^2/2$ da :eqref:`eq_mdl-opt-convex-averaged` traçada em função do tamanho de passo $\eta$ para $D=G=1$ e dois orçamentos. O transiente cai com $\eta$ enquanto o piso sobe com ele; sua soma atinge o mínimo $DG/\sqrt{K}$ em $\eta^\star=D/(G\sqrt{K})$, de modo que um orçamento $100\times$ maior reduz tanto o passo ótimo quanto a cota em $10\times$.](../img/mdl-opt-budget-tradeoff.svg)

<!--en:fb89b6ef-->
### Média dos Iterados em Perdas Convexas

<!--en:2242c28f-->
Nossa primeira cota não exige nada além de convexidade, aplicada por meio da
desigualdade do subgradiente da :numref:`sec_mdl-convexity`:
$f(\mathbf{y}) \ge f(\mathbf{x}) + \mathbf{s}^\top(\mathbf{y} - \mathbf{x})$
para todo $\mathbf{y}$ e todo subgradiente
$\mathbf{s} \in \partial f(\mathbf{x})$ (que se reduz a $\nabla f(\mathbf{x})$
onde quer que $f$ seja diferenciável).

<!--en:f2105440-->
**Proposição (SGD em uma perda convexa, iterado médio).** *Seja $f$ convexa
com um minimizador $\mathbf{x}^\star$ e valor ótimo
$f^\star = f(\mathbf{x}^\star)$. Execute
$\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\, \mathbf{g}_k$ a partir de um ponto inicial
que satisfaça $\|\mathbf{x}_0 - \mathbf{x}^\star\| \le D$, em que cada gradiente
estocástico satisfaz
$\mathbb{E}[\mathbf{g}_k \mid \mathbf{x}_k] \in \partial f(\mathbf{x}_k)$ e
$\mathbb{E}[\|\mathbf{g}_k\|^2 \mid \mathbf{x}_k] \le G^2$. Então o iterado
médio $\bar{\mathbf{x}}_K = \frac1K \sum_{k=0}^{K-1} \mathbf{x}_k$ satisfaz*

<!--en:eb25d4cd-->
*e escolher $\eta = D/(G\sqrt{K})$ fornece
$\mathbb{E}[f(\bar{\mathbf{x}}_K)] - f^\star \le DG/\sqrt{K}$.*

<!--en:d5458c98-->
**Demonstração.** Acompanhamos a distância quadrática até o minimizador. Expandir uma atualização
fornece

<!--en:9145b8b2-->
Agora tome a esperança condicional dado $\mathbf{x}_k$. Escrevendo
$\mathbf{s}_k = \mathbb{E}[\mathbf{g}_k \mid \mathbf{x}_k]$, o termo cruzado
torna-se $-2\eta\, \mathbf{s}_k^\top(\mathbf{x}_k - \mathbf{x}^\star)$. Pela
desigualdade do subgradiente em $\mathbf{y} = \mathbf{x}^\star$,
$\mathbf{s}_k^\top(\mathbf{x}_k - \mathbf{x}^\star) \ge f(\mathbf{x}_k) - f^\star$.
Todo o argumento se apoia nesse passo: sempre que a lacuna da perda é grande, o
gradiente se alinha com o deslocamento em relação a $\mathbf{x}^\star$ e puxa o
iterado para mais perto. Limitando o último termo por $\eta^2 G^2$, tomando esperanças
totais e definindo
$r_k = \mathbb{E}\|\mathbf{x}_k - \mathbf{x}^\star\|^2$, obtemos

<!--en:8ce85456-->
Somar sobre $k = 0, \ldots, K-1$ faz uma soma telescópica das distâncias e, como
$r_0 - r_K \le r_0 \le D^2$, temos
$2\eta \sum_{k<K} \mathbb{E}[f(\mathbf{x}_k) - f^\star] \le D^2 + K\eta^2 G^2$.
Dividir por $2\eta K$ e aplicar a desigualdade de Jensen à função convexa
$f$, $f(\bar{\mathbf{x}}_K) \le \frac1K \sum_{k<K} f(\mathbf{x}_k)$, resulta na
:eqref:`eq_mdl-opt-convex-averaged`. Os dois termos se igualam em
$\eta = D/(G\sqrt{K})$, em que cada um vale $DG/(2\sqrt{K})$. $\blacksquare$

<!--en:fb34963d-->
O significado dos dois termos é transparente: $D^2/(2\eta K)$ é o custo
transiente de percorrer a distância $D$ em $K$ passos de tamanho $\eta$, enquanto
$\eta G^2/2$ é o piso de ruído injetado por passo. Notavelmente, a demonstração não exige
nenhuma suavidade, de modo que a cota vale até mesmo para perdas não suaves com
quinas, como a perda hinge. Multiplicar o orçamento por $100$ reduz tanto
o tamanho de passo ótimo quanto o erro garantido por um fator de $10$. Essa
taxa de $O(1/\sqrt{K})$ não pode ser melhorada no pior caso: sobre a classe de
problemas da proposição, nenhum algoritmo que observe apenas gradientes estocásticos
não viesados com $\mathbb{E}\|\mathbf{g}\|^2 \le G^2$ pode garantir algo melhor que
um múltiplo constante de $DG/\sqrt{K}$ :cite:`Nemirovski.Yudin.1983`.

<!--en:3cdda828-->
Adicionar convexidade forte muda drasticamente a lei de escala. Em nossa quadrática
escalar, o passo constante ótimo para um orçamento $K$ atinge
$e_K = \Theta(\log K / K)$, porque a convexidade
forte contrai o transiente geometricamente como $\rho^{2K}$, em vez de
algebricamente como $1/(\eta K)$.

<!--en:77f44c7c-->
Duas ressalvas merecem destaque. Primeiro, a proposição limita o iterado *médio*
$\bar{\mathbf{x}}_K$; o último iterado obedece a uma cota mais fraca e, para o
último iterado em um orçamento conhecido, o cronograma ótimo de pior caso decai
linearmente até zero :cite:`Defazio.Cutkosky.Mehta.ea.2023`. Segundo, a hipótese
$\mathbb{E}\|\mathbf{g}_k\|^2 \le G^2$ exclui perdas de gradiente ilimitado, como
uma quadrática em todo o $\mathbb{R}^d$, embora valha para perdas de Lipschitz
com atributos limitados (como a regressão logística não regularizada) ou sempre que
os iterados permanecem dentro de um conjunto limitado. Por ser uma cota de pior caso, ela
também pode ser conservadora em problemas benignos: em nossa tarefa de regressão logística
restrita a uma bola, ela superestima a lacuna verdadeira em aproximadamente uma ordem de
grandeza.

<!--en:08ae0cc9-->
### Iterados Aleatórios em Perdas Não Convexas

<!--en:3e6e76c0-->
Redes neurais nos confrontam com perdas não convexas *e* gradientes ruidosos ao
mesmo tempo, enquanto nossos resultados até aqui trataram uma dificuldade de cada vez.
Para uma função $f$ cujo gradiente é $L$-Lipschitz (uma função $L$-suave),
a superfície de perda fica em toda parte abaixo de uma parábola tangente de curvatura $L$:

<!--en:509f5529-->
Com gradientes exatos e $\eta = 1/L$, essa cota superior quadrática fornece
$\min_{k<K}\|\nabla f(\mathbf{x}_k)\|^2 \le 2L\Delta/K$ sem nenhuma hipótese de
convexidade, em que $f^\star$ é uma cota inferior de $f$ e
$\Delta = f(\mathbf{x}_0) - f^\star$
(veja a :numref:`sec_mdl-gradient-based-optimization`). Com gradientes ruidosos em uma
quadrática, um passo constante estagna em um piso de ruído. O teorema de
:citet:`Ghadimi.Lan.2013` combina ambos os ingredientes. Modele cada passo do SGD como
$\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\, \mathbf{g}_k$, em que o gradiente estocástico
satisfaz

<!--en:21b82625-->
Em palavras, o gradiente estocástico é não viesado e sua potência de ruído é uniformemente
limitada por $\sigma^2$. Pela :eqref:`eq_mdl-opt-variance`, um gradiente de minilote
satisfaz ambas as hipóteses com
$\sigma^2 = \sup_{\mathbf{x}} \operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x})/b$,
desde que esse supremo seja finito. Ele é finito para o modelo limitado com $\tanh$
abaixo, embora seja infinito para mínimos quadrados em todo o $\mathbb{R}^d$, no qual
o ruído do gradiente cresce com a distância até o minimizador.

<!--en:05131c66-->
**Proposição (o SGD encontra pontos estacionários aproximados).** *Seja $f$
$L$-suave e limitada inferiormente por $f^\star$, defina
$\Delta = f(\mathbf{x}_0) - f^\star$ e execute o SGD com gradientes estocásticos
que satisfaçam a :eqref:`eq_mdl-opt-sgd-oracle` e tamanho de passo constante
$\eta \le 1/L$. Então*

<!--en:987691d9-->
*e escolher
$\eta = \min\bigl(1/L,\ \sqrt{2\Delta/(L\sigma^2 K)}\bigr)$ garante que, para
um índice $R$ sorteado uniformemente de $\{0, \ldots, K-1\}$ de forma independente da
execução,*

<!--en:1c68af5a-->
**Demonstração.** Aplique a cota superior de $L$-suavidade ao passo efetivo
$\mathbf{y} - \mathbf{x} = -\eta\, \mathbf{g}_k$:

<!--en:1835e6e4-->
Tomar a esperança condicional dado $\mathbf{x}_k$ realiza duas coisas
de uma só vez: a ausência de viés transforma o termo central em
$-\eta\,\|\nabla f(\mathbf{x}_k)\|^2$, e a decomposição da variância separa
o termo quadrático em sinal mais ruído,
$\mathbb{E}[\|\mathbf{g}_k\|^2 \mid \mathbf{x}_k] = \|\nabla f(\mathbf{x}_k)\|^2 + \mathbb{E}[\|\mathbf{g}_k - \nabla f(\mathbf{x}_k)\|^2 \mid \mathbf{x}_k] \le \|\nabla f(\mathbf{x}_k)\|^2 + \sigma^2$.
Agrupando os termos, obtemos

<!--en:e9dbe493-->
Esse é o lema padrão de descida acrescido de uma penalidade de variância
$\tfrac12 L\eta^2\sigma^2$ por passo. Sempre que $\eta \le 1/L$, temos
$1 - \tfrac{L\eta}{2} \ge \tfrac12$. Tomando esperanças totais e somando sobre
$k = 0, \ldots, K-1$, as perdas formam uma soma telescópica limitada por
$\mathbb{E}[f(\mathbf{x}_K)] - f(\mathbf{x}_0) \ge -\Delta$; dividir ambos os
lados por $\eta K/2$ produz a :eqref:`eq_mdl-opt-ghadimi-lan`. O lado esquerdo
é exatamente $\mathbb{E}[\|\nabla f(\mathbf{x}_R)\|^2]$ para um índice uniformemente
aleatório $R$. Por fim, para o tamanho de passo equilibrado há dois casos. Se
$\sqrt{2\Delta/(L\sigma^2 K)} \le 1/L$, os dois termos da
:eqref:`eq_mdl-opt-ghadimi-lan` são iguais, cada um valendo
$\sigma\sqrt{2L\Delta/K}$. Caso contrário, $\eta = 1/L$ e
$\sigma^2 < 2L\Delta/K$, de modo que a cota é
$2L\Delta/K + \sigma^2 \le 2L\Delta/K + \sigma\sqrt{2L\Delta/K}$. Ambos os casos
são limitados pela :eqref:`eq_mdl-opt-ghadimi-lan-balanced`. $\blacksquare$

<!--en:29cba9ab-->
Quando $\sigma = 0$, o segundo termo desaparece e recuperamos a taxa
determinística $2L\Delta/K$. Quando há ruído presente e o orçamento é grande o bastante para que
$K > 2L\Delta/\sigma^2$ (logo $\eta < 1/L$), o termo de ruído domina e decai
apenas como $K^{-1/2}$. Com $L = \Delta = \sigma = 1$ e $K = 10^4$, por
exemplo, o passo equilibrado é $\eta \approx 0.014$ e a cota resulta em
$2 \times 10^{-4} + 0.028$ — o termo de ruído é $140$ vezes maior que o
termo determinístico. Observe também que essa cota controla a norma *quadrática* do
gradiente: multiplicar o orçamento por $100$ reduz $\mathbb{E}\|\nabla f\|^2$ por um
fator de $10$, o que significa que reduzir a própria norma do gradiente por um fator de
$10$ exige $10^4$ vezes mais passos. Se o estimador de gradiente for viesado,
um produto interno adicional sobrevive na demonstração e acrescenta um piso constante que nunca
desaparece com $K$ (Exercício
:exref:`ex_mdl-stochastic-gradient-methods-biased-estimators`).

<!--en:a36a82af-->
Por que o teorema retorna um iterado *aleatório* $\mathbf{x}_R$ em vez do
melhor? Com gradientes exatos, observamos $\|\nabla f(\mathbf{x}_k)\|$ a
cada passo e podemos simplesmente escolher o iterado de menor gradiente. Com
gradientes estocásticos, a norma do gradiente verdadeiro fica oculta do algoritmo;
sortear um índice $R$ uniformemente ao acaso é uma regra implementável, e a
média temporal na :eqref:`eq_mdl-opt-ghadimi-lan` é exatamente o valor esperado de sua
norma quadrática do gradiente.

<!--en:0bbf68e5-->
Em comparação com o caso convexo, duas coisas mudaram: limitamos a norma quadrática
do gradiente em vez da lacuna da perda, e avaliamos em um iterado aleatório
em vez da média. Sem convexidade, um gradiente pequeno é tudo o que um método de primeira
ordem consegue certificar, já que um ponto estacionário não precisa ser um minimizador global.
Assim como a cota convexa, essa taxa $K^{-1/2}$ é ótima no pior caso para qualquer
método que tenha acesso apenas a gradientes estocásticos satisfazendo a
:eqref:`eq_mdl-opt-sgd-oracle` :cite:`Arjevani.Carmon.Duchi.ea.2023`.

<!--en:54e7bbe8-->
### A Taxa em um Único Neurônio $\tanh$

<!--en:26448d82-->
Como a proposição é uma cota superior, um experimento não pode provar que a
taxa é justa; ele pode apenas verificar como execuções reais se comportam em relação ao
teto de $K^{-1/2}$. Abaixo, medimos tanto a métrica do iterado aleatório quanto o melhor
iterado em um pequeno problema não convexo — ajustar um único neurônio $\tanh$ por mínimos
quadrados a $n = 64$ exemplos ruidosos em cinco dimensões:

<!--en:24085b56-->
Cada componente é suave e limitada, mas nenhuma é convexa porque $\tanh$
satura em platôs planos para argumentos grandes. A célula abaixo cria os
dados e define uma função auxiliar vetorizada que calcula o gradiente completo exato para um
lote de vetores de parâmetros, um por linha de `X`.

<!--en:83c756c9-->
Executamos o SGD de um único exemplo para orçamentos $K \in \{125, 500, 2000, 8000\}$ usando
a lei de escala do teorema $\eta = 0.5/\sqrt{K}$, rodando $20$ execuções independentes em
paralelo como as linhas de `X`. Para cada orçamento, a célula registra tanto a média
de $\|\nabla f(\mathbf{x}_k)\|^2$ ao longo da execução (a métrica do iterado aleatório)
quanto o seu mínimo (o melhor iterado), imprime suas inclinações log–log em função de $K$
e traça a curva do iterado aleatório ao lado de uma inclinação de referência de $-1/2$.

<!--en:c2182db9-->
Em um aumento de $64$ vezes no orçamento, a métrica do iterado aleatório cai por um
fator de cerca de $12$ (tipicamente entre $9$ e $16$ entre execuções), correspondendo
a uma inclinação log–log próxima de $-0.6$. Isso é ligeiramente mais íngreme que a cota
superior de $-1/2$ do teorema, como esperado. O melhor iterado cai muito mais rápido — com uma
inclinação em torno de $-1$ ou mais íngreme — mas, como observado acima, um algoritmo que enxerga apenas
gradientes ruidosos não tem como identificá-lo.

<!--en:57adbd24-->
## Redução de Variância

<!--en:50a04b06-->
### Variáveis de Controle

<!--en:44a8c81e-->
Decair o tamanho de passo elimina o piso de ruído encolhendo $\eta$, mas apenas
ao custo de desacelerar o progresso para uma taxa algébrica. Quando a função objetivo é uma soma *finita*
sobre $n$ exemplos, existe uma segunda opção: eliminar o próprio ruído do
gradiente. No minimizador $\mathbf{x}^\star$, o gradiente completo se anula, mas
os gradientes dos exemplos individuais $\nabla f_i(\mathbf{x}^\star)$ geralmente não —
e esses gradientes componentes não nulos constituem o ruído que um tamanho de passo
constante continua injetando.

<!--en:4502628c-->
Um regime importante não precisa de correção alguma. Se um modelo interpola o
conjunto de treinamento (ajustando cada exemplo individual com perda zero), então todo
$\nabla f_i(\mathbf{x}^\star)$ se anula no minimizador, e o SGD com passo
constante em uma função objetivo fortemente convexa converge linearmente sem piso de ruído
(Exercício :exref:`ex_mdl-stochastic-gradient-methods-interpolation`). Grandes
redes neurais frequentemente interpolam seus conjuntos de treinamento, o que ajuda a explicar por que
o SGD com passo constante tem desempenho muito melhor nelas do que prevê o piso de ruído
aditivo.

<!--en:ed1bdd42-->
Quando os gradientes componentes não se anulam em $\mathbf{x}^\star$, precisamos
cancelar sua variância diretamente. Um truque clássico de Monte Carlo faz isso: do
estimador ruidoso $\nabla f_i(\mathbf{x})$, subtraímos uma variável aleatória
correlacionada cuja média exata conhecemos e somamos essa média de volta. Essa correção
chama-se **variável de controle** (control variate); voltaremos a encontrá-la no baseline dos gradientes de
política (veja a :numref:`sec_baselines`). Em uma soma finita, uma variável de controle
natural é o gradiente $\nabla f_i(\tilde{\mathbf{x}})$ do mesmo exemplo
avaliado em um ponto de referência salvo $\tilde{\mathbf{x}}$, cuja média sobre todos os $i$
é o gradiente completo $\nabla f(\tilde{\mathbf{x}})$, calculado uma vez por passagem
pelo conjunto de dados. Isso produz o estimador **SVRG** (*stochastic variance-reduced
gradient*) :cite:`Johnson.Zhang.2013`,

<!--en:006d52a0-->
Em palavras, o SVRG parte do gradiente completo exato no ponto de referência e o ajusta
pela variação do gradiente de um único exemplo entre
$\tilde{\mathbf{x}}$ e $\mathbf{x}$. Para um índice $i$ sorteado uniformemente, o
estimador permanece não viesado,

<!--en:f2883d79-->
enquanto sua variância encolhe até zero à medida que o iterado e o ponto de referência convergem.

<!--en:5381b9e7-->
**Proposição (a variância do SVRG é limitada pela distância até o ponto de referência).**
*Se cada componente $f_i$ tem um gradiente $L_i$-Lipschitz e
$L_{\max} = \max_i L_i$, então, para um índice $i$ sorteado uniformemente,*

<!--en:5a05afbe-->
**Demonstração.** O lado esquerdo é a variância do vetor aleatório
$\nabla f_i(\mathbf{x}) - \nabla f_i(\tilde{\mathbf{x}})$, cuja média é
$\nabla f(\mathbf{x}) - \nabla f(\tilde{\mathbf{x}})$. Como a variância de
qualquer vetor aleatório é no máximo igual ao seu segundo momento, a primeira desigualdade segue
imediatamente. Aplicar a cota $L_i$-Lipschitz a cada termo do segundo
momento fornece a segunda desigualdade. $\blacksquare$

<!--en:7fa77dc6-->
Como a potência de ruído é limitada por um múltiplo de
$\|\mathbf{x} - \tilde{\mathbf{x}}\|^2$, ela se anula automaticamente à medida que tanto
$\mathbf{x}$ quanto $\tilde{\mathbf{x}}$ se aproximam de $\mathbf{x}^\star$, removendo
o piso de ruído mesmo para um tamanho de passo constante. Intuitivamente, avaliar o mesmo
exemplo em dois pontos próximos produz gradientes que compartilham ruído quase idêntico;
tomar sua diferença cancela esse ruído compartilhado enquanto preserva a
pequena variação genuína no gradiente.

<!--en:3214065c-->
### SVRG e SAGA

<!--en:3c760daa-->
Para manter a cota da :eqref:`eq_mdl-opt-svrg-variance` diminuindo, o ponto de referência
precisa alcançar o iterado periodicamente; contudo, recalcular um gradiente completo a
cada passo anularia a vantagem da otimização estocástica. O SVRG resolve
isso operando em épocas. No início de cada época, ele salva o iterado
atual como o ponto de referência $\tilde{\mathbf{x}}$ e calcula seu gradiente completo
$\nabla f(\tilde{\mathbf{x}})$. Em seguida, realiza $m$ atualizações internas
$\mathbf{x} \leftarrow \mathbf{x} - \eta\, \tilde{\mathbf{g}}_i(\mathbf{x})$
com novos índices aleatórios e define o último iterado interno como o próximo
ponto de referência. Uma época custa, portanto, $n + 2m$ avaliações de gradientes de exemplos.
:citet:`Johnson.Zhang.2013` (Teorema 1) demonstram que, se toda $f_i$ for convexa
com gradiente $L_{\max}$-Lipschitz, $f$ for $\mu$-fortemente convexa,
$\eta < 1/(4L_{\max})$ e $m$ for grande o suficiente para que o fator de contração por época
fique abaixo de um, então a subotimalidade esperada
$\mathbb{E}[f(\tilde{\mathbf{x}})] - f^\star$ decai geometricamente com o
número de épocas. (O teorema seleciona um iterado interno aleatório como o próximo
ponto de referência; nossa implementação usa o último iterado, que se comporta de forma semelhante na
prática.)

<!--en:6153c599-->
Testamos o SVRG na regressão ridge, uma soma finita fortemente convexa com
$f_i(\mathbf{x}) = \tfrac12(\mathbf{a}_i^\top\mathbf{x} - y_i)^2 + \tfrac{0.1}{2}\|\mathbf{x}\|^2$,
$n = 300$ exemplos e $d = 12$ parâmetros. Seu minimizador exato resolve as
equações normais, e cada gradiente componente é $L_i$-Lipschitz com
$L_i = \|\mathbf{a}_i\|^2 + 0.1$. A célula abaixo gera os dados, define
os gradientes componentes e o gradiente completo, e imprime $L_{\max}$ junto com o
teto teórico do tamanho de passo $1/(4L_{\max})$.

<!--en:99ec77a2-->
Em diferentes sorteios aleatórios dos dados, $L_{\max}$ fica tipicamente entre $25$ e $40$,
colocando o teto de tamanho de passo do teorema $1/(4L_{\max})$ aproximadamente entre $0.006$
e $0.01$.

<!--en:d800ba14-->
A seguir, comparamos o SVRG ($m = n$) com o SGD de um único exemplo no mesmo tamanho de
passo constante $\eta = 0.02$ (mais do que o dobro da cota do teorema) por $12$ épocas,
custando $3n$ avaliações de gradientes de exemplos cada uma. Também testamos nossa fórmula anterior
de piso quadrático no SGD: sua lacuna de perda estacionária deve igualar a soma
de $\eta\sigma_i^2/(2(2 - \eta\lambda_i))$ sobre os autovetores da
hessiana, em que $\sigma_i^2$ é a variância dos gradientes dos exemplos em
$\mathbf{x}^\star$ ao longo do autovetor $i$.

<!--en:8c40b589-->
O SGD cai rapidamente no início e depois estaciona em alguns múltiplos de $10^{-2}$, exatamente
no patamar que nossa fórmula de piso prevê. Em repetidas execuções, o platô medido fica
entre cerca de $10\%$ abaixo e $40\%$ acima da previsão — ligeiramente acima
com mais frequência do que abaixo, porque a fórmula avalia a variância do gradiente apenas em
$\mathbf{x}^\star$, ao passo que os gradientes dos exemplos se dispersam um pouco mais longe
do minimizador. O SVRG começa atrás e termina muito à frente. Após sua primeira
época (que dá apenas $n$ passos internos ancorados no ponto inicial), sua lacuna
ainda supera a do SGD. Da época $2$ em diante, porém, ela encolhe por um fator aproximado de
oito por época (entre cinco e treze entre execuções), alcançando
de $10^{-13}$ a $10^{-8}$ na época $12$. Notavelmente, ele atinge essa convergência
linear com um tamanho de passo superior ao dobro do limite do teorema, mostrando que
a condição teórica sobre o passo é suficiente, mas não necessária. Tenha em
mente as três hipóteses por trás desse ganho: uma soma finita, múltiplas passagens sobre
ela e convexidade forte para a taxa linear. Em dados contínuos, nos quais cada
exemplo é visto apenas uma vez, não há soma finita para servir de referência.

<!--en:25b7e2e5-->
O **SAGA** :cite:`Defazio.Bach.Lacoste-Julien.2014` evita por completo as passagens completas
periódicas ao substituir o ponto de referência por uma tabela
$\mathbf{t}_1, \ldots, \mathbf{t}_n$ que armazena o gradiente mais recente avaliado
para cada exemplo. A cada passo, ele forma o estimador
$\nabla f_i(\mathbf{x}) - \mathbf{t}_i + \tfrac1n\sum_j \mathbf{t}_j$ e em seguida
sobrescreve $\mathbf{t}_i$ com $\nabla f_i(\mathbf{x})$. O SAGA calcula apenas um
novo gradiente de exemplo por passo, ao preço de armazenar $n \times d$ números (ou
apenas um escalar por exemplo em modelos lineares generalizados; veja o Exercício
:exref:`ex_mdl-adaptive-stochastic-methods-svrg-inner-loop`).

<!--en:41a6b8c6-->
Em redes neurais profundas, infelizmente, nem o SVRG nem o SAGA trouxeram
ganhos consistentes: a variável de controle fica defasada rapidamente quando a paisagem
de perda muda depressa ou quando o aumento de dados perturba cada exemplo a
cada passagem. Enquanto isso, uma segunda limitação nos acompanha desde o
vale mal condicionado: todos os métodos desta seção aplicam um único tamanho de passo
global a todas as coordenadas, forçando a direção mais rígida de nosso exemplo
recorrente a limitar $\eta$ em $2/1000$. Na próxima seção, removemos esse
gargalo permitindo que cada coordenada adapte seu próprio tamanho de passo a partir dos
gradientes que observou.

<!--en:30ac03ff-->
## Resumo

<!--en:c8f63e5d-->
Um gradiente de minilote de tamanho $b$ é um estimador não viesado de $\nabla f$ cuja
potência de ruído é $\operatorname{tr}\boldsymbol{\Sigma}/b$. Em uma quadrática, um
tamanho de passo fixo $\eta$ conduz o segundo momento de cada coordenada
geometricamente à taxa $(1 - \eta\lambda)^2$ até o piso de ruído
$\eta\sigma^2/(\lambda(2 - \eta\lambda))$, e os pisos de perda por coordenada
$\eta\sigma^2/(2(2 - \eta\lambda))$ se somam entre as dimensões. Como o piso
cresce linearmente com $\eta$ enquanto o transiente encolhe mais rápido para $\eta$ maior,
nenhum passo constante alcança o minimizador, e todas as técnicas desta seção
administram essa contrapartida. Um cronograma de Robbins–Monro remove o piso, com
$\eta_k = c/k$ atingindo $O(1/k)$ somente quando $c > 1/(2\mu)$. Em um orçamento fixo
de $K$ passos, um passo constante $\eta \propto 1/\sqrt{K}$ garante
$DG/\sqrt{K}$ para o iterado médio em perdas convexas e
$O(\sigma\sqrt{L\Delta/K})$ para o gradiente quadrático esperado em um iterado
aleatório em perdas suaves não convexas. Por fim, em uma soma finita, a variável de
controle do SVRG permanece não viesada com variância de no máximo
$L_{\max}^2\|\mathbf{x} - \tilde{\mathbf{x}}\|^2$, permitindo que um tamanho de passo fixo
convirja linearmente em problemas fortemente convexos.

<!--en:2294243a-->
## Exercícios

<!--en:00e82327-->
1. [code] **Escala de ruído e tamanho crítico de lote.** ● Quanto um único
   passo de minilote reduz a perda, e como esse ganho depende de $b$? Escreva
   $\mathbf{g} = \nabla f(\mathbf{x})$ e $\mathbf{H} = \nabla^2 f(\mathbf{x})$,
   e aproxime a perda após o passo
   $\mathbf{x} - \eta\,\hat{\mathbf{g}}_b$ da :eqref:`eq_mdl-opt-minibatch`
   por sua expansão de Taylor de segunda ordem em $\mathbf{x}$. A análise segue
   :citet:`McCandlish.Kaplan.Amodei.ea.2018`.
    1. Use a covariância $\boldsymbol{\Sigma}/b$ de $\hat{\mathbf{g}}_b$,
       estabelecida na demonstração da :eqref:`eq_mdl-opt-variance`, para mostrar que
       a perda esperada após o passo é minimizada por
       $\eta_{\textrm{opt}}(b) = \eta_{\max} / (1 + B_{\textrm{noise}}/b)$,
       com melhora esperada $\Delta_{\max} / (1 + B_{\textrm{noise}}/b)$,
       em que

       $$
       \eta_{\max} = \frac{\|\mathbf{g}\|^2}{\mathbf{g}^\top \mathbf{H} \mathbf{g}},
       \qquad
       \Delta_{\max} = \frac{\|\mathbf{g}\|^4}{2\,\mathbf{g}^\top \mathbf{H} \mathbf{g}},
       \qquad
       B_{\textrm{noise}} = \frac{\operatorname{tr}(\mathbf{H} \boldsymbol{\Sigma})}{\mathbf{g}^\top \mathbf{H} \mathbf{g}}.
       $$

    1. A regra de escalonamento linear de :citet:`Goyal.Dollar.Girshick.ea.2017`
       multiplica $\eta$ pelo mesmo fator que $b$. Para quais
       tamanhos de lote essa regra decorre de $\eta_{\textrm{opt}}(b)$? O que
       um lote maior ganha por passo quando $b \gg B_{\textrm{noise}}$?
    1. Para $\mathbf{H}$ proporcional à identidade, $B_{\textrm{noise}}$
       reduz-se a $B_{\textrm{simple}} = \operatorname{tr}\boldsymbol{\Sigma} / \|\mathbf{g}\|^2$,
       a escala de ruído do gradiente $b_{\textrm{noise}}$ do texto. Calcule
       $B_{\textrm{simple}}$ e $B_{\textrm{noise}}$ para o problema de regressão
       logística desta seção em $\mathbf{x} = \mathbf{0}$ e após $5$, $10$
       e $20$ passos de gradiente completo com $\eta = 0.5$, usando `example_grads`
       e a hessiana
       $\mathbf{H}(\mathbf{x}) = \frac1n \sum_i s_i(1 - s_i)\,\mathbf{a}_i \mathbf{a}_i^\top + 0.1\,\mathbf{I}$
       com $s_i = 1/(1 + e^{y_i \mathbf{a}_i^\top \mathbf{x}})$. Como a
       escala de ruído muda à medida que os iterados se aproximam do ótimo? Trate
       $B_{\textrm{noise}}$ como o tamanho crítico de lote que separa os dois
       regimes de (b). Como o tamanho do lote deveria mudar ao longo de uma execução de treinamento?
   :exlabel:`ex_mdl-gradient-based-optimization-use-eqref-eq-mdl`

<!--en:a4e9acd2-->
1. [code] **A constante em um cronograma $1/k$.** ●● O texto encontrou a
   constante $A$ da :eqref:`eq_mdl-opt-one-over-k-constant` em ordem dominante.
   Este exercício torna esse resultado rigoroso e o aplica ao exemplo recorrente.
    1. Seja $t = k + k_0$ e suponha que
       $u_{k+1} \le (1 - a/t)\, u_k + q/t^2$ para todo $k \ge 0$, com $a > 1$,
       $q > 0$, $u_k \ge 0$ e $k_0 \ge a$. Demonstre por indução que
       $u_k \le \nu/(k + k_0)$ com $\nu = \max\{q/(a - 1),\ k_0 u_0\}$.
       (Dica: $1 - a/t \ge 0$ e $1/t - 1/t^2 \le 1/(t + 1)$.)
    1. Aplique o lema à recursão
       $e_{k+1} = (1 - c\mu/t)^2 e_k + c^2\sigma^2/t^2$. Mostre que
       $(1 - c\mu/t)^2 \le 1 - (2c\mu - (c\mu)^2/k_0)/t$ para $t \ge k_0$, de modo
       que qualquer $2c\mu > 1$ fornece $e_k = O(1/k)$ assim que $k_0$ é suficientemente grande.
       Identifique $a$ e $q$, e mostre que $q/(a - 1) \to A$ quando $k_0 \to \infty$.
    1. Para $2c\mu < 1$, mostre que $e_k = \Theta(k^{-2c\mu})$ a partir do produto
       $\prod_{j<k}(1 - c\mu/(j + k_0))^2$ e da soma desenrolada do ruído.
    1. Itere a recursão com $\mu = \sigma = 1$, $k_0 = 10$ e $e_0 = 1$
       até $k = 10^6$ para $c \in \{0.1, 0.25, 0.5, 1, 2\}$. Informe a
       inclinação log–log entre $k = 10^5$ e $10^6$ e o valor de $k\, e_k$
       em $10^6$. O que custa mais: uma constante igual ao dobro do minimizador de $A$ ou
       à metade dele?
    1. No exemplo recorrente $\tfrac12(x_1^2 + 1000\,x_2^2)$ com ruído
       unitário por coordenada, a estabilidade no primeiro passo impõe
       $c/k_0 < 2/1000$. Tome $c = 1/\mu = 1$, $k_0 = 1000$,
       $\mathbf{x}_0 = (1, 1)$ e $K = 10^4$. Calcule a perda esperada pela
       recursão nas duas coordenadas (ela vale cerca de $4.2 \times 10^{-3}$) e compare-a
       com o passo constante $\eta = 10^{-3}$ ($7.5 \times 10^{-4}$) e com o
       decaimento cosseno a partir do mesmo $\eta_0$ ($1.0 \times 10^{-4}$). Qual
       coordenada o decaimento $1/k$ prejudica, e por que o número de condicionamento
       reaparece em $k_0$?
   :exlabel:`ex_mdl-gradient-based-optimization-one-over-k-constant`

<!--en:113e341b-->
1. [code] **Laço interno do SVRG e SAGA.** Use os dados de regressão ridge e as funções
   `component_grad`, `full_grad_sum` e `objective` desta seção com um
   orçamento de $36n = 10{,}800$ avaliações de gradientes de exemplos, o orçamento por trás
   das $12$ épocas relatadas na célula do SVRG. Avalie cada execução pelo número
   de avaliações necessárias para levar a lacuna abaixo de $10^{-10}$, verificando uma vez por
   época.
    1. Deixe o laço interno rodar por $m$ passos, de modo que uma época custe $n + 2m$
       avaliações, e varie $m \in \{10, 30, 75, 300, 1200\}$ em
       $\eta \in \{0.01, 0.02\}$. Qual $m$ é melhor em cada tamanho de passo?
       Explique a contrapartida entre amortizar o gradiente do ponto de referência e
       deixar a variável de controle ficar defasada, e por que o melhor $m$ varia
       com $\eta$.
    1. Implemente o SAGA: mantenha uma tabela com o gradiente mais recente de cada
       exemplo, preenchida em $\mathbf{x}_0$ ao custo de $n$ avaliações, e use
       $\nabla f_i(\mathbf{x}) - \mathbf{t}_i + \tfrac1n \sum_j \mathbf{t}_j$
       como estimador, em que $\mathbf{t}_i$ é o elemento da tabela correspondente ao exemplo
       $i$. Compare o SAGA com a melhor execução do SVRG em ambos os tamanhos de passo. Quantos
       números a tabela armazena para este problema, e quantos bastariam
       se você guardasse apenas o escalar $\mathbf{a}_i^\top\mathbf{x} - y_i$
       por exemplo?
   :exlabel:`ex_mdl-adaptive-stochastic-methods-svrg-inner-loop`

<!--en:2fa32718-->
1. **Estimadores de gradiente viesados.** ● Mantenha a cota de variância da
   :eqref:`eq_mdl-opt-sgd-oracle`, agora medida em torno da média condicional,
   mas substitua a ausência de viés por
   $\mathbb{E}[\mathbf{g}_k \mid \mathbf{x}_k] = \nabla f(\mathbf{x}_k) + \boldsymbol{\delta}_k$
   com $\|\boldsymbol{\delta}_k\| \le \delta$.
    1. Refaça a demonstração da :eqref:`eq_mdl-opt-ghadimi-lan` para
       $\eta \le 1/L$ e mostre que

       $$\frac{1}{K} \sum_{k=0}^{K-1} \mathbb{E}\left[\|\nabla f(\mathbf{x}_k)\|^2\right] \;\le\; \frac{2\Delta}{\eta K} + L\eta\sigma^2 + \delta^2.$$

       Use $L\eta \le 1$ no termo
       $\tfrac{L\eta^2}{2}\|\nabla f(\mathbf{x}_k) + \boldsymbol{\delta}_k\|^2$
       antes de expandi-lo.
    1. Mostre que o termo $\delta^2$ não pode ser removido: exiba uma função
       unidimensional $f$ e um viés constante para os quais o SGD com $\sigma = 0$
       convirja para um ponto em que $|f'|^2 = \delta^2$.
    1. Um único minilote sorteado uniformemente sem reposição ainda é um
       estimador não viesado do gradiente completo. Quais dos seguintes
       estimadores são viesados nesse sentido: o gradiente de um exemplo
       em um passo do reembaralhamento aleatório (veja a :numref:`sec_sgd`), que visita
       cada exemplo uma vez por época em uma nova ordem aleatória; um gradiente
       estocástico truncado em uma norma máxima fixa; o gradiente avaliado no
       iterado de $\tau$ passos antes, como no treinamento assíncrono?
   :exlabel:`ex_mdl-stochastic-gradient-methods-biased-estimators`

<!--en:e19e5fb3-->
1. [code] **Média dos iterados.** ● :citet:`Polyak.Juditsky.1992` mostraram que
   tirar a média dos iterados de uma execução com decaimento lento ou passo constante atinge
   a melhor constante possível. Considere o modelo escalar com passo constante
   $\eta \in (0, 2/\lambda)$, iniciado em sua distribuição estacionária.
    1. Mostre que $\textrm{Cov}(x_j, x_k) = V\rho^{|j - k|}$.
    1. Mostre que a média $\bar{x}_K = \frac1K \sum_{k<K} x_k$ satisfaz
       $\mathbb{E}[\bar{x}_K^2] = \frac{V}{K}\cdot\frac{1 + \rho}{1 - \rho} - O(K^{-2})$,
       e que $V(1 + \rho)/(1 - \rho) = \sigma^2/\lambda^2$ para todo $\eta$
       nessa faixa: em ordem dominante, o iterado médio não depende do
       tamanho de passo.
    1. Verifique por simulação com $K = 2000$ e $4{,}000$ execuções em $\eta = 0.3$ e
       $\eta = 0.1$, com $\lambda = \sigma = 1$. Você deverá encontrar
       $\mathbb{E}[\bar{x}_K^2] \approx 5 \times 10^{-4}$ em ambos os casos, contra
       pisos do último iterado de $0.18$ e $0.053$.
    1. Iniciada em $x_0 = 3$, por outro lado, a média recorda o transiente. Mostre
       que sua contribuição para $\mathbb{E}[\bar{x}_K^2]$ é aproximadamente
       $(x_0/(\eta\lambda K))^2$, e decida quando tirar a média apenas da segunda metade
       da execução é melhor.
    1. Compare com o melhor cronograma $1/k$, cuja constante é
       $A = \sigma^2/\mu^2$. O que cada um dos dois caminhos até a taxa
       $\sigma^2/(\mu^2 K)$ exige?
   :exlabel:`ex_mdl-stochastic-gradient-methods-iterate-averaging`

<!--en:7e4cfcab-->
1. [code] **Interpolação e convergência linear.** ●● Suponha que cada $f_i$ seja
   convexa com gradiente $L_i$-Lipschitz, que $f$ seja $\mu$-fortemente convexa e que
   toda $f_i$ seja minimizada no mesmo ponto $\mathbf{x}^\star$, como ocorre quando um
   modelo ajusta todos os exemplos de treinamento de forma exata. A análise segue
   :citet:`Vaswani.Bach.Schmidt.2019`.
    1. Mostre que $\mathbb{E}_i\|\nabla f_i(\mathbf{x})\|^2 \le 2L_{\max}(f(\mathbf{x}) - f^\star)$.
       (Dica: uma função $h$ convexa e $L$-suave minimizada em $\mathbf{x}^\star$ satisfaz
       $\|\nabla h(\mathbf{x})\|^2 \le 2L(h(\mathbf{x}) - h(\mathbf{x}^\star))$.)
    1. Deduza que o SGD de um único exemplo com $\eta \le 1/L_{\max}$ constante
       satisfaz
       $\mathbb{E}\|\mathbf{x}_{k+1} - \mathbf{x}^\star\|^2 \le (1 - \eta\mu)\,\mathbb{E}\|\mathbf{x}_k - \mathbf{x}^\star\|^2$:
       convergência linear sem piso. Quanto vale
       $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)$ nesse caso?
    1. Verifique esse resultado em mínimos quadrados com $n = 50$ exemplos e $d = 100$
       parâmetros, $\eta = 1/L_{\max}$ e $\mathbf{x}_0 = \mathbf{0}$. Os
       iterados permanecem no espaço linha de $\mathbf{A}$, no qual $f$ é fortemente
       convexa, de modo que (b) se aplica ali. Mostre que a lacuna cai linearmente com
       rótulos consistentes e também com rótulos corrompidos por ruído de desvio
       padrão $0.5$, e explique por que o ruído não importa nesse regime.
    1. Repita com $n = 200$ e $d = 100$. Agora os rótulos ruidosos trazem o
       piso de volta. Por quê?
   :exlabel:`ex_mdl-stochastic-gradient-methods-interpolation`

<!--en:f363d5b5-->
[Discussões](https://d2l.discourse.group/t/36859)

<!--en:a462aad3-->
Métodos de Gradiente Estocástico<br>**variância de minilote · piso estacionário de ruído · decaimento de Robbins–Monro · taxas com orçamento fixo · redução de variância**

<!--en:d371db32-->
::: {.slide title="Por Que o Ruído do Minilote Muda a Pergunta da Otimização"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:ce6c5c4d-->
Treinar um modelo fundacional em $n = 10^9$ exemplos nunca avalia o gradiente exato $\nabla f(\mathbf{x}) = \frac{1}{n}\sum_{i=1}^n \nabla f_i(\mathbf{x})$:

<!--en:0284c14c-->
- **O custo de gradientes exatos:** atingir seis dígitos de acurácia em $\tfrac12(x_1^2 + 1000\,x_2^2)$ leva $\approx 7{,}000$ passos de lote completo — exigindo $7 \times 10^{12}$ avaliações de exemplos.

<!--en:e6d49404-->
- **O atalho do minilote:** tirar a média sobre um minilote aleatório $\mathcal{B}$ de tamanho $b = 256$ é cerca de $4 \times 10^6$ vezes mais barato por passo e aponta na direção certa em média.

<!--en:e5ddccb6-->
- **O preço do ruído no gradiente:** em $f(x) = \tfrac12 x^2$ com ruído de gradiente de variância unitária e passo constante $\eta = 0.1$, o iterado nunca converge para $x^\star = 0$.

<!--en:2312c6a9-->
- Em vez disso, seu valor quadrático médio estaciona em $\mathbb{E}[x_k^2] \to \frac{0.1}{1.9} \approx 0.053$, vagando para sempre a uma distância $\approx 0.23$ do mínimo.

<!--en:09729137-->
O ruído no gradiente desloca a pergunta central de *quantos passos* um otimizador exige para *quão perto do mínimo* um dado tamanho de passo e orçamento conseguem chegar.

<!--en:c40a7d86-->
::: {.slide title="Gradientes de Minilote e a Lei de Variância 1/b"}

<!--en:6c734e16-->
[Estatísticas do Minilote]{.kicker}

<!--en:32a924db-->
Para $b$ gradientes de exemplos independentes com covariância por exemplo $\boldsymbol{\Sigma}$, a média do minilote $\hat{\mathbf{g}}_b(\mathbf{x}) = \frac{1}{b}\sum_{i \in \mathcal{B}}\nabla f_i(\mathbf{x})$ é não viesada com variância:

<!--en:73030be0-->
- **Lei da raiz quadrada para a amplitude:** a amplitude RMS do ruído cai como $1/\sqrt{b}$, de modo que reduzir o ruído em $10\times$ exige lotes $100\times$ maiores.

<!--en:b8f12646-->
- **Escala de ruído do gradiente:** sinal e ruído têm igual potência em $b_{\mathrm{noise}} = \operatorname{tr}\boldsymbol{\Sigma}/\|\nabla f(\mathbf{x})\|^2$.

<!--en:742f5caa-->
::: {.slide title="Verificação Empírica da Lei de Ruído 1/b"}

<!--en:6c734e16-2-->
[Estatísticas do Minilote]{.kicker}

<!--en:5d112051-->
Na regressão logística com regularização $\ell_2$ ($n = 200$ exemplos, $d = 5$ atributos) avaliada em $\mathbf{x} = \mathbf{0}$, a potência de ruído de um exemplo é $\operatorname{tr}\boldsymbol{\Sigma} \approx 1.1$, e $10{,}000$ minilotes aleatórios por tamanho seguem $\operatorname{tr}\boldsymbol{\Sigma}/b$ em todas as escalas:

<!--en:59e01eb8-->
A amostragem sem reposição (embaralhamento padrão por época) multiplica essa variância pelo fator de população finita $(n - b)/(n - 1)$, que é quase $1$ sempre que $b \ll n$.

<!--en:7c59f2d0-->
::: {.slide title="Recursão Exata do Segundo Momento sob Ruído no Gradiente"}

<!--en:ee17cedc-->
[O Piso de Ruído]{.kicker}

<!--en:93bb3ed2-->
Em um modo escalar $f(x) = \tfrac12\lambda x^2$ com gradiente ruidoso $g_k = \lambda x_k + \xi_k$ ($\mathbb{E}[\xi_k \mid x_k] = 0, \mathbb{E}[\xi_k^2 \mid x_k] = \sigma^2$), o segundo momento $e_k = \mathbb{E}[x_k^2]$ obedece a ($\rho = 1 - \eta\lambda$):

<!--en:e775cb25-->
- **Injeção ortogonal de ruído:** o termo cruzado $\mathbb{E}[x_k\xi_k] = 0$ se anula por esperanças iteradas.

<!--en:58698df9-->
- **Equilíbrio físico:** cada passo contrai a variância existente por $\rho^2$ enquanto injeta nova potência de ruído $\eta^2\sigma^2$.

<!--en:895d9304-->
::: {.slide title="Trajetória em Forma Fechada e a Bola de Ruído Estacionária"}

<!--en:ee17cedc-2-->
[O Piso de Ruído]{.kicker}

<!--en:2a555e82-->
Quando $0 < \eta < 2/\lambda$ ($|\rho| < 1$), a recorrência linear $e_{k+1} = \rho^2 e_k + \eta^2\sigma^2$ possui um único ponto fixo estacionário $V = \rho^2 V + \eta^2\sigma^2$:

<!--en:fc29bf0b-->
- **O piso estacionário de ruído:**
  $$V = \frac{\eta^2\sigma^2}{1 - \rho^2} = \frac{\eta\,\sigma^2}{\lambda(2 - \eta\lambda)} \approx \frac{\eta\,\sigma^2}{2\lambda}$$

<!--en:d55cb483-->
- **Dinâmica em duas fases:** um transiente determinístico $\rho^{2k}(e_0 - V)$ decai geometricamente até uma **bola de ruído** estacionária de raio RMS $\sqrt{V} \propto \sqrt{\eta}$.

<!--en:413c96fb-->
::: {.slide title="Pisos de Perda Aditivos e Escalonamento Linear pelo Tamanho do Lote"}

<!--en:ee17cedc-3-->
[O Piso de Ruído]{.kicker}

<!--en:dc11521d-->
No aprendizado profundo importa a lacuna esperada de subotimalidade $\mathbb{E}[f(\mathbf{x}_k)] - f^\star$, e não a distância nos parâmetros:

<!--en:eab309cc-->
- **Cancelamento da curvatura no piso da perda:** para um modo escalar $f(x) = \tfrac12\lambda x^2$, multiplicar $V$ por $\tfrac12\lambda$ cancela $\lambda$ no regime de passos pequenos ($\eta\lambda \ll 1$):
  $$\mathbb{E}[f(x_\infty)] = \tfrac12\lambda V = \frac{\eta\,\sigma^2}{2(2 - \eta\lambda)} \approx \frac{\eta\,\sigma^2}{4}$$
  Direções mais planas deixam o iterado vagar mais longe ($\propto 1/\lambda$), pelo mesmo fator exato que a baixa curvatura desconta da perda ($\propto \lambda$).

<!--en:e409ef6b-->
- **Somando ao longo de $d$ automodos:** em $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ com covariância de minilote $\boldsymbol{\Sigma}/b$, as variâncias modais somam $\sum_{i=1}^d \sigma_i^2 = \operatorname{tr}\boldsymbol{\Sigma}/b$, fornecendo o piso total esperado da perda:
  $$\mathbb{E}[f(\mathbf{x}_\infty)] = \sum_{i=1}^d \frac{\eta\,\sigma_i^2}{2(2 - \eta\lambda_i)} \approx \frac{\eta\,\operatorname{tr}\boldsymbol{\Sigma}}{4b}$$

<!--en:8d130fd2-->
- **Regra de escalonamento linear:** como o piso depende de $(\eta, b)$ apenas por meio de $\eta/b$, dobrar o tamanho do lote $b$ e reduzir a taxa de aprendizado $\eta$ pela metade diminuem o piso de ruído exatamente pelo mesmo fator.

<!--en:e1e2f17c-->
::: {.slide title="Velocidade vs. Acurácia no Vale com κ = 1000"}

<!--en:44c0ed7b-->
[Exemplo de Referência]{.kicker}

<!--en:e5afd9ac-->
Em $f(\mathbf{x}) = \tfrac12(x_1^2 + 1000\,x_2^2)$ com $\eta = 1/L = 10^{-3}$ e ruído unitário ($\sigma_1^2 = \sigma_2^2 = 1$):

<!--en:13ffae0c-->
- **Modo plano ($\lambda_1 = 1$):** contrai com $\rho_1 = 0.999$, levando $\approx 3{,}450$ passos para decair seu transiente até o piso $\tfrac12\lambda_1 V_1 = 2.5 \times 10^{-4}$ ($33\%$).

<!--en:0a75a11d-->
- **Modo íngreme ($\lambda_2 = 1000$):** contrai em $1$ passo ($\rho_2 = 0$), mas como $2 - \eta\lambda_2 = 1$, contribui com $\tfrac12\lambda_2 V_2 = 5.0 \times 10^{-4}$ ($67\%$ do piso total de perda $7.5 \times 10^{-4}$).

<!--en:97154522-->
::: {.slide title="Rompendo o Piso: As Condições de Robbins–Monro"}

<!--en:b4e3c4d2-->
[Decaimento do Tamanho de Passo]{.kicker}

<!--en:63b1de23-->
Para romper o piso de ruído do passo constante, um cronograma decrescente $\eta_k \to 0$ deve equilibrar duas séries:

<!--en:6dfdf5d9-->
- **Alcance infinito ($\sum \eta_k = \infty$):** garante que o iterado possa percorrer uma distância arbitrariamente grande a partir de $\mathbf{x}_0$ até alcançar $\mathbf{x}^\star$.

<!--en:1fafee8b-->
- **Ruído acumulado finito ($\sum \eta_k^2 < \infty$):** garante que a variância total injetada $\sigma^2\sum \eta_k^2$ permaneça finita (satisfeito por $\eta_k = c/(k + k_0)$).

<!--en:8825d460-->
::: {.slide title="Passos Fixos vs. Decaimento 1/k na Regressão Logística"}

<!--en:b4e3c4d2-2-->
[Decaimento do Tamanho de Passo]{.kicker}

<!--en:4fcddd80-->
Em nosso problema de referência de regressão logística com regularização $\ell_2$ ($n = 200, d = 5, b = 8$), compare passos constantes $\eta = 0.8$ e $\eta = 0.4$ com o cronograma decrescente $\eta_k = 0.8 / (1 + k/100)$:

<!--en:580c606e-->
- Reduzir o passo constante pela metade, de $0.8$ para $0.4$, corta o platô assintótico da perda pela metade (confirmando $V \propto \eta$ em uma função objetivo não quadrática), enquanto o cronograma $1/k$ desce $20\times$–$90\times$ mais fundo e continua caindo.

<!--en:b3c76e56-->
::: {.slide title="Por Que a Constante c em um Cronograma c/k É Crítica"}

<!--en:b4e3c4d2-3-->
[Decaimento do Tamanho de Passo]{.kicker}

<!--en:a5256da1-->
Substituir $\eta_k = c/t$ ($t = k + k_0$) na recursão do segundo momento fornece:

<!--en:042f1b7d-->
- **Limiar crítico ($2c\mu > 1$):** igualar $e_k \approx A/t$ produz $A = \frac{c^2\sigma^2}{2c\mu - 1}$, minimizada em $c^\star = 1/\mu$ ($e_k \approx \frac{\sigma^2}{\mu^2 k}$).

<!--en:7270ed55-->
- **Desaceleração catastrófica ($2c\mu < 1$):** os passos encolhem mais rápido do que o iterado contrai, degradando a taxa para $\Theta(k^{-2c\mu})$.

<!--en:2f44c245-->
::: {.slide title="Sensibilidade de Cronogramas 1/k e Número de Condicionamento"}

<!--en:b4e3c4d2-4-->
[Decaimento do Tamanho de Passo]{.kicker}

<!--en:2632880f-->
O limiar $2c\mu > 1$ explica por que o decaimento $1/k$ puro é frágil em aprendizado profundo e por que pipelines modernos preferem cronogramas de decaimento mais lento ou média dos iterados:

<!--en:c29bfdf7-->
- **Constante ótima $c^\star = 1/\mu$:** minimizar $A(c) = \frac{c^2\sigma^2}{2c\mu - 1}$ sobre $c > \frac{1}{2\mu}$ seleciona $c^\star = \frac{1}{\mu}$, atingindo a taxa minimax $e_k \approx \frac{\sigma^2}{\mu^2 k}$.

<!--en:565d2ec2-->
- **Sensibilidade assimétrica:** escolher $c$ duas vezes maior ($c = 2/\mu$) eleva $A$ em apenas $33\%$ ($A = \frac{4}{3}\frac{\sigma^2}{\mu^2}$), enquanto escolher $c$ quatro vezes menor ($c = 1/(4\mu)$) degrada o expoente de $O(k^{-1})$ para $O(k^{-1/2})$.

<!--en:bb1d19ed-->
- **O mau condicionamento retorna via $k_0$:** em $\tfrac12(x_1^2 + 1000\,x_2^2)$, fixar $c = 1/\mu = 1$ para o modo plano mantendo $\eta_0 = c/k_0 < 2/L = 2/1000$ para o modo rígido impõe $k_0 > 500$, privando o modo plano de progresso inicial.

<!--en:1b54064e-->
::: {.slide title="Formatos Modernos de Cronograma: Cosseno e WSD"}

<!--en:11d04aca-->
[Cronogramas Práticos]{.kicker}

<!--en:1020a938-->
Em um horizonte fixo de treinamento de $K$ passos a partir da taxa de aprendizado base $\eta_0$, o pré-treinamento moderno prioriza cronogramas que permanecem altos no início e decaem suavemente até zero em $k = K$:

<!--en:126fc50f-->
- **Decaimento cosseno:**
  $$\eta_k^{\mathrm{cos}} = \tfrac12\eta_0\left(1 + \cos\frac{\pi k}{K}\right)$$

<!--en:175ff53d-->
- **Aquecimento–estável–decaimento (WSD):** mantém $\eta_0$ constante por $80\%$ do orçamento e depois decai linearmente nos $20\%$ finais, permitindo ramificar pontos de salvamento do platô para qualquer horizonte $K$.

<!--en:2cfdde8d-->
::: {.slide title="Comparando Formatos de Cronograma pela Recursão Exata"}

<!--en:11d04aca-2-->
[Cronogramas Práticos]{.kicker}

<!--en:8e43cead-->
Como $e_{k+1} = (1 - \eta_k\lambda)^2 e_k + \eta_k^2\sigma^2$ vale passo a passo para qualquer sequência variável no tempo $\eta_k$, calcula-se a curva exata da perda esperada $\mathbb{E}[f(x_k)] = \tfrac12\lambda e_k$ ao longo de $K = 2000$ passos com zero ruído amostral:

<!--en:99c47225-->
- O WSD permanece no piso do passo constante ($0.0882$) durante os primeiros $1{,}600$ passos e depois cai $14.4\times$ durante seu resfriamento linear de $400$ passos; o cosseno e $c/(k+k_0)$ decaem continuamente até atingir $\approx 1.8 \times 10^{-3}$.

<!--en:8216e6dd-->
::: {.slide title="Orçamentos Computacionais Fixos: Equilíbrio entre Transiente e Ruído"}

<!--en:c0824b57-->
[Taxas com Orçamento Fixo]{.kicker}

<!--en:e25f4053-->
Quando o orçamento computacional $K$ é fixado de antemão e $\mu = 0$ (sem convexidade forte), qual taxa de aprendizado constante $\eta$ minimiza o erro final?

<!--en:b3b02a38-->
- **Estrutura universal de cota em dois termos:**
  $$\text{Error}(K, \eta) \le \underbrace{\frac{\text{Initial Gap}}{\eta K}}_{\text{transient progress}} + \underbrace{\eta \cdot (\text{Noise Scale})}_{\text{stationary noise floor}}$$

<!--en:f510a72e-->
- **Escalonamento ótimo com o orçamento:** igualar os dois termos concorrentes seleciona sempre $\eta^\star \propto 1/\sqrt{K}$, resultando em uma taxa global de convergência de $O(1/\sqrt{K})$.

<!--en:966e63b1-->
::: {.slide title="Demonstrando a Taxa O(1/√K) para o SGD Convexo"}

<!--en:071badcc-->
[Demonstração Convexa com Orçamento Fixo]{.kicker}

<!--en:0cf0e045-->
Para $f$ convexa com $\|\mathbf{x}_0 - \mathbf{x}^\star\| \le D$ e $\mathbb{E}[\|\mathbf{g}_k\|^2 \mid \mathbf{x}_k] \le G^2$, fazer a soma telescópica da expansão da distância e aplicar Jensen a $\bar{\mathbf{x}}_K = \frac{1}{K}\sum_{k=0}^{K-1}\mathbf{x}_k$ fornece:

<!--en:57187788-->
- **Passo minimax para o orçamento:** escolher $\eta^\star = \frac{D}{G\sqrt{K}}$ iguala os dois termos e atinge $\mathbb{E}[f(\bar{\mathbf{x}}_K)] - f^\star \le \frac{DG}{\sqrt{K}}$ sem exigir suavidade.

<!--en:16621c28-->
::: {.slide title="SGD Não Convexo: A Cota de Estacionariedade de Ghadimi–Lan"}

<!--en:6c18aace-->
[Demonstração Não Convexa com Orçamento Fixo]{.kicker}

<!--en:1b191a1e-->
Para redes neurais não convexas, suponha que $f$ seja $L$-suave com $\Delta = f(\mathbf{x}_0) - f^\star$, e que os gradientes estocásticos satisfaçam $\mathbb{E}[\mathbf{g}_k \mid \mathbf{x}_k] = \nabla f(\mathbf{x}_k)$ e $\mathbb{E}[\|\mathbf{g}_k - \nabla f(\mathbf{x}_k)\|^2 \mid \mathbf{x}_k] \le \sigma^2$:

<!--en:ce00f77f-->
- **Passo 1: lema de descida estocástica:** substitua $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\mathbf{g}_k$ no teto quadrático da $L$-suavidade e use $\mathbb{E}[\|\mathbf{g}_k\|^2 \mid \mathbf{x}_k] \le \|\nabla f(\mathbf{x}_k)\|^2 + \sigma^2$:
  $$\mathbb{E}\big[f(\mathbf{x}_{k+1}) \mid \mathbf{x}_k\big] \le f(\mathbf{x}_k) - \eta\left(1 - \frac{L\eta}{2}\right)\|\nabla f(\mathbf{x}_k)\|^2 + \frac{L\eta^2\sigma^2}{2}$$

<!--en:3c3d4e79-->
- **Passo 2: soma telescópica para $\eta \le 1/L$ (logo $1 - L\eta/2 \ge \tfrac12$):** somar sobre $k = 0, \ldots, K-1$ e dividir por $\eta K / 2$ limita a norma quadrática média do gradiente:
  $$\frac{1}{K}\sum_{k=0}^{K-1}\mathbb{E}\big[\|\nabla f(\mathbf{x}_k)\|^2\big] \le \frac{2\Delta}{\eta K} + L\eta\sigma^2$$

<!--en:58446edf-->
::: {.slide title="Passo Ótimo Não Convexo e Complexidade Amostral"}

<!--en:6c18aace-2-->
[Demonstração Não Convexa com Orçamento Fixo]{.kicker}

<!--en:1a805b41-->
Retornar um iterado sorteado uniformemente $\mathbf{x}_R$ ($R \sim \mathrm{Uniform}\{0, \ldots, K-1\}$) com $\eta^\star = \min\!\big(\frac{1}{L}, \sqrt{\frac{2\Delta}{L\sigma^2 K}}\big)$ certifica:

<!--en:f8f93e0b-->
- **Por que parada aleatória?** O SGD não observa $\|\nabla f(\mathbf{x}_k)\|$ exato para escolher o melhor iterado, de modo que sortear $R$ transforma a média temporal em uma esperança.

<!--en:7f8afc9f-->
- **Complexidade amostral de $O(1/\epsilon^4)$:** reduzir $\mathbb{E}\|\nabla f\|^2$ em $100\times$ (para que o gradiente RMS caia $10\times$) exige $10^4\times$ mais passos.

<!--en:fd43fb6a-->
::: {.slide title="Medindo a Taxa Não Convexa em um Neurônio tanh"}

<!--en:63718f6d-->
[Verificação Empírica]{.kicker}

<!--en:332a7917-->
Treinar um modelo de regressão não convexo de um único neurônio $f(\mathbf{x}) = \frac{1}{n}\sum_{i=1}^n \big(\tanh(\mathbf{a}_i^\top\mathbf{x}) - y_i\big)^2$ ($n = 64, d = 5$) com $\eta = 0.5/\sqrt{K}$ para orçamentos $K \in \{125, 500, 2000, 8000\}$ acompanha a lei teórica $K^{-1/2}$:

<!--en:40a5f0df-->
- A métrica do iterado aleatório $\mathbb{E}\|\nabla f(\mathbf{x}_R)\|^2$ decai com inclinação log–log $\approx -0.60$, acompanhando de perto a garantia de pior caso de $-0.50$.

<!--en:0094a7b9-->
::: {.slide title="Objetivos de Soma Finita e Interpolação vs. Ruído"}

<!--en:b789c329-->
[Redução de Variância]{.kicker}

<!--en:4a2b9b1a-->
Por que o SGD com passo constante estagna em um piso de ruído? No minimizador global $\mathbf{x}^\star$, o gradiente médio se anula ($\nabla f(\mathbf{x}^\star) = \frac{1}{n}\sum_{i=1}^n \nabla f_i(\mathbf{x}^\star) = \mathbf{0}$), mas os gradientes dos exemplos individuais $\nabla f_i(\mathbf{x}^\star)$ em geral não se anulam:

<!--en:4fc00667-->
- **O regime de interpolação ($\nabla f_i(\mathbf{x}^\star) = \mathbf{0}$ para todo $i$):** quando uma rede sobreparametrizada ajusta todos os exemplos de treinamento com perda zero, todo gradiente componente se anula em $\mathbf{x}^\star$. A variância do ruído $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star) = 0$ desaparece automaticamente no ótimo, e o SGD com passo constante converge linearmente sem piso de ruído.

<!--en:5b2143c3-->
- **Somas finitas sem interpolação ($\nabla f_i(\mathbf{x}^\star) \neq \mathbf{0}$):** quando os exemplos individuais discordam em $\mathbf{x}^\star$, pode-se cancelar sua variância persistente usando uma **variável de controle** de Monte Carlo — subtraindo um gradiente correlacionado cuja média exata sobre os $n$ exemplos é conhecida.

<!--en:5fa884bb-->
::: {.slide title="SVRG: Variáveis de Controle por Ponto de Referência Reduzem a Variância"}

<!--en:b789c329-2-->
[Redução de Variância]{.kicker}

<!--en:7552b150-->
O **SVRG** salva periodicamente um ponto de referência $\tilde{\mathbf{x}}$ com gradiente completo exato $\nabla f(\tilde{\mathbf{x}})$ e forma o estimador não viesado com variável de controle:

<!--en:0a22239d-->
- **Variância evanescente:** pela $L_{\max}$-suavidade de cada $f_i$, $\mathbb{E}_i\|\tilde{\mathbf{g}}_i(\mathbf{x}) - \nabla f(\mathbf{x})\|^2 \le L_{\max}^2\|\mathbf{x} - \tilde{\mathbf{x}}\|^2$.

<!--en:f30c382d-->
- **Convergência linear com $\eta$ fixo:** à medida que $\mathbf{x}, \tilde{\mathbf{x}} \to \mathbf{x}^\star$, o ruído do gradiente desaparece sem diminuir $\eta$.

<!--en:e0d0bbd9-->
::: {.slide title="SVRG vs. SGD na Regressão Ridge"}

<!--en:b789c329-3-->
[Redução de Variância]{.kicker}

<!--en:0de87909-->
Comparando o SGD de um exemplo e o SVRG com o mesmo passo constante $\eta = 0.02$ e o mesmo orçamento de $3n$ gradientes de exemplos por época na regressão ridge ($n = 300, d = 12$):

<!--en:c3ea56e4-->
- **O SGD** estagna permanentemente no piso de ruído teórico exato $\sum_i \frac{\eta\sigma_i^2}{2(2-\eta\lambda_i)} \approx 2 \times 10^{-2}$, enquanto **o SVRG** contrai geometricamente por $\sim 8\times$ por época até a precisão de máquina ($10^{-11}$).

<!--en:3f1f0a04-->
::: {.slide title="Teste de Conceitos: Pisos de Ruído, Cronogramas e Orçamentos"}

<!--en:26a317d8-->
[Teste de Conceitos]{.kicker}

<!--en:68138b72-->
Teste sua compreensão da dinâmica de gradientes estocásticos:

<!--en:9be41fd0-->
1. Em uma quadrática escalar com $\lambda = \sigma = 1$, qual é o piso esperado da perda em $\eta = 0.3$, e por qual fator o piso cai ao reduzir simultaneamente $\eta$ pela metade para $0.15$ e dobrar o tamanho do lote $b$?

<!--en:1235f100-->
2. Suponha que uma função objetivo fortemente convexa tenha curvatura mínima $\mu = 0.25$. Que condição $c$ deve satisfazer para que o cronograma $\eta_k = c/(k + k_0)$ atinja taxa $O(1/k)$, e qual escolha de $c$ minimiza a constante assintótica?

<!--en:9ea21079-->
3. Para uma perda suave não convexa com $L = \Delta = \sigma = 1$ e orçamento $K = 10^6$, qual tamanho de passo $\eta$ e qual cota de estacionariedade o teorema de Ghadimi–Lan prescreve?

<!--en:fe1b9715-->
**Respostas:** **(1)** Em $\eta = 0.3$, o piso da perda é $\frac{\eta\sigma^2}{2(2 - \eta\lambda)} = \frac{0.3}{3.4} \approx 0.0882$. Reduzir $\eta$ pela metade e dobrar $b$ reduz $\eta/b$ por um fator de **$4\times$** (e um pouco mais, $\approx 4.3\times$, porque $2 - \eta\lambda$ sobe de $1.7$ para $1.85$). **(2)** Exigir $2c\mu > 1$ com $\mu = 0.25$ impõe **$c > 2$**; abaixo de $c = 2$, a convergência desacelera para $O(k^{-c/2})$. A constante ótima é $c^\star = 1/\mu = \mathbf{4}$. **(3)** $\eta = \sqrt{2\Delta/(L\sigma^2 K)} = \sqrt{2} \times 10^{-3} \approx \mathbf{0.00141}$, garantindo $\mathbb{E}\|\nabla f(\mathbf{x}_R)\|^2 \le 2 \times 10^{-6} + 2\sqrt{2} \times 10^{-3} \approx \mathbf{0.00283}$.

<!--en:af620c2d-->
::: {.slide title="Resumo: Métodos de Gradiente Estocástico e Taxas"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:a5f23339-->
| Regime / algoritmo | Tamanho de passo / estimador | Taxa de convergência / piso | Mecanismo-chave e lição prática |

<!--en:8cc0715e-->
| **SGD com passo constante** | $\eta \in (0, 2/L)$ fixo, minilote $b$ | Transiente $\rho^{2k} \to$ piso de perda $\approx \frac{\eta \operatorname{tr}\boldsymbol{\Sigma}}{4b}$ | Descida inicial rápida, estagna em bola de ruído $\propto \eta/b$ |

<!--en:41e774e8-->
| **Decaimento de Robbins–Monro** | $\eta_k = \frac{c}{k + k_0}$ com $2c\mu > 1$ | $\mathbb{E}\|\mathbf{x}_k - \mathbf{x}^\star\|^2 \approx \frac{c^2\sigma^2}{(2c\mu - 1)k}$ | Rompe o piso de ruído; degrada para $O(k^{-2c\mu})$ se $c < \frac{1}{2\mu}$ |

<!--en:3fe24b99-->
| **Orçamento fixo convexo** | $\eta = \frac{D}{G\sqrt{K}}$ fixo, média $\bar{\mathbf{x}}_K$ | $\mathbb{E}[f(\bar{\mathbf{x}}_K)] - f^\star \le \frac{DG}{\sqrt{K}}$ | Ótimo minimax $O(K^{-1/2})$ sem exigir suavidade |

<!--en:360c82e9-->
| **Orçamento fixo não convexo** | $\eta = \sqrt{\frac{2\Delta}{L\sigma^2 K}}$ fixo, $\mathbf{x}_R$ aleatório | $\mathbb{E}\|\nabla f(\mathbf{x}_R)\|^2 \le \frac{2L\Delta}{K} + 2\sigma\sqrt{\frac{2L\Delta}{K}}$ | Certifica estacionariedade aproximada em $O(1/\epsilon^4)$ passos |

<!--en:baf08874-->
| **SVRG / SAGA** | $\nabla f_i(\mathbf{x}) - \nabla f_i(\tilde{\mathbf{x}}) + \nabla f(\tilde{\mathbf{x}})$ | Variância $\le L_{\max}^2\|\mathbf{x} - \tilde{\mathbf{x}}\|^2 \to 0$; taxa linear | Elimina o piso de ruído de soma finita com $\eta$ constante |
