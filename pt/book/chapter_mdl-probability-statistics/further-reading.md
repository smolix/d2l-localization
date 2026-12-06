<!--en:7902ddfd-->
# Leitura Complementar

<!--en:0f8c5028-->
A lista ao final desta seção reúne livros e cursos que acompanham
o conteúdo ensinado neste capítulo. Antes disso, abordamos o que o capítulo deixa de fora.
Seguindo a ordem do capítulo, cada breve tópico parte de uma limitação
de um método que estudamos e explica como a literatura avança além dela. Duas dessas ideias, a previsão conforme e as sequências
de confiança, têm utilidade imediata na prática, corrigindo os intervalos e
testes da :numref:`sec_mdl-statistics` sob as condições imperfeitas de experimentos
reais. Outras, como a dimensão VC, têm interesse sobretudo teórico,
e algumas, como a questão de o ruído do gradiente ter ou não caudas realmente pesadas, permanecem em
debate aberto. Nada mais adiante no livro depende desta seção, portanto trate-a
como um mapa para explorar mais a fundo.

<!--en:4e312377-->
## Modelos de Probabilidade

<!--en:f70877d7-->
Começamos com três extensões do nosso tratamento de distribuições: uma classe sutil
de distribuições situada entre o discreto e o contínuo, as leis limite
para médias cuja variância é infinita e uma peculiaridade clássica do softmax
quando há opções muito parecidas.

<!--en:3f2eee7e-->
### Distribuições Sem Átomos nem Densidades

<!--en:e9632933-->
Na :numref:`sec_mdl-random_variables`, observamos que uma variável aleatória com
densidade não possui massas pontuais (átomos), e tratamos toda distribuição como
discreta, contínua com densidade ou uma mistura das duas. Surpreendentemente,
a recíproca não vale: não ter átomos não basta para garantir a existência de uma
densidade. Para ver por quê, construa um número aleatório em $[0, 1]$ na base $3$ usando apenas
os dígitos $0$ e $2$, escolhendo cada dígito independentemente com uma moeda justa.
Sua função de distribuição acumulada é contínua em toda parte, de modo que nenhum ponto
individual carrega probabilidade positiva; ainda assim, toda a sua massa concentra-se no conjunto
de Cantor, cujo comprimento total é zero. Nenhuma função densidade pode integrar $1$ sobre
um conjunto de comprimento zero.

<!--en:b67974c8-->
A *decomposição de Lebesgue* completa essa classificação: toda distribuição de
probabilidade na reta real é uma mistura de uma parte discreta, uma parte com
densidade e uma parte *singular contínua*, como a distribuição de Cantor. Possuir
uma densidade corresponde exatamente a ser *absolutamente contínua* em relação
ao comprimento, caso em que o teorema de Radon–Nikodym fornece a densidade.
:citet:`Billingsley.1995` desenvolve a probabilidade sobre essa base de teoria da
medida, na qual a esperança torna-se uma única integral em relação à distribuição
e as somas e integrais do nosso capítulo aparecem simplesmente como dois casos particulares.

<!--en:b9156b2b-->
### Caudas Pesadas e Leis Estáveis

<!--en:995d4630-->
Como observa a :numref:`sec_mdl-random_variables`, a média de sorteios independentes
de Cauchy tem exatamente a mesma distribuição de Cauchy, e o Exercício
:exref:`ex_mdl-random-variables-heavy-tail-averages` mostra que médias de
variáveis com caudas em lei de potência estabilizam-se muito mais devagar que a conhecida
taxa $1/\sqrt{n}$. Se elas não se aproximam de uma gaussiana, para o que
convergem? Quando a cauda $P(|X| > x)$ decai como $x^{-\alpha}$ com
$0 < \alpha < 2$, a variância é infinita, e somas devidamente centralizadas e escalonadas
por $n^{1/\alpha}$ em vez de $\sqrt{n}$ convergem para uma lei *$\alpha$-estável*.
A distribuição de Cauchy é a lei estável simétrica com $\alpha = 1$, enquanto
a gaussiana situa-se na fronteira $\alpha = 2$. :citet:`Gnedenko.Kolmogorov.1954`
desenvolvem a teoria clássica dessas leis limite.

<!--en:4875a291-->
No aprendizado profundo, caudas pesadas têm atraído atenção tanto no ruído do
gradiente em minilotes, que :citet:`Simsekli.Sagun.Gurbuzbalaban.2019` modelam como
$\alpha$-estável, quanto nos espectros de autovalores de matrizes de pesos treinadas
:cite:`Martin.Mahoney.2021`. Convém, porém, manter certa cautela: toda afirmação
empírica desse tipo depende da estimação do índice de cauda $\alpha$, e essas
estimativas podem mudar drasticamente conforme o quão longe na cauda se
observa.

<!--en:e9f6ae4a-->
### Modelos de Escolha e Alternativas Irrelevantes

<!--en:2709f438-->
Na :numref:`subsec_mdl-softmax-origins`, deduzimos o softmax somando
ruído de Gumbel independente à pontuação de cada opção. Uma consequência dessa
independência é que a razão de chances entre quaisquer duas escolhas,
$p_i / p_j = e^{z_i - z_j}$, ignora todas as demais opções disponíveis. Essa
propriedade falha assim que duas opções são quase idênticas. Imagine um
passageiro que se divide igualmente entre ir de carro e pegar um ônibus vermelho. Se a
cidade acrescenta um ônibus azul idêntico, o passageiro deveria continuar indo de carro metade das vezes
e dividir a metade restante entre os dois ônibus. Sob um softmax, contudo,
as três opções passam a receber probabilidade $\tfrac{1}{3}$.

<!--en:c3d6b8c6-->
Permitir que o ruído de opções semelhantes seja correlacionado (como em um modelo logit
aninhado ou em um modelo probit com ruído gaussiano correlacionado) mantém a probabilidade do
carro próxima de $\tfrac{1}{2}$, ao custo de perder probabilidades de escolha em forma
fechada. :citet:`McFadden.1974` deduziu o modelo logit a partir do ruído de Gumbel e
destacou essa restrição, conhecida como *independência das alternativas
irrelevantes* de Luce, como sua principal limitação de modelagem.

<!--en:89afc9a1-->
## Estimação e Testes

<!--en:e1cc6019-->
Os intervalos de confiança e os testes de hipóteses da :numref:`sec_mdl-statistics`
apoiaram-se em três conveniências: uma aproximação gaussiana, um modelo conhecido para os
erros ou um tamanho amostral fixado antes de ver os dados. Os três tópicos abaixo
mostram o que acontece quando abrimos mão de cada uma dessas simplificações.

<!--en:5d8f1379-->
### Intervalos de Bootstrap Melhores

<!--en:0649f53c-->
O bootstrap percentílico simples da :numref:`sec_mdl-statistics` herda qualquer
viés ou assimetria presente nas estimativas reamostradas; por isso, em amostras pequenas ou estatísticas
assimétricas, sua cobertura efetiva pode ficar notavelmente abaixo do nível nominal.
Dois refinamentos corrigem boa parte dessa diferença. O bootstrap *estudentizado* reamostra o
pivô autonormalizado $(\hat\theta^* - \hat\theta)/\widehat{\textrm{se}}^*$
em vez do próprio $\hat\theta^*$, enquanto o intervalo *BCa* (corrigido para viés e
acelerado) desloca os pontos de corte percentílicos para levar em conta tanto o viés
quanto a maneira como o erro padrão varia com $\theta$. Para intervalos unilaterais,
ambos os refinamentos reduzem o erro de cobertura da ordem de $1/\sqrt{n}$ para a
ordem de $1/n$ :cite:`Hall.1992`. Raramente você precisa deles ao relatar uma acurácia
em milhares de exemplos de teste, mas eles compensam de imediato em conjuntos pequenos
de avaliação ou em razões de taxas de erro. :citet:`DiCiccio.Efron.1996` apresentam uma
revisão clara desses métodos.

<!--en:21c854e6-->
### Previsão Conforme

<!--en:3d46456b-->
Uma rede neural treinada nos entrega uma previsão pontual, mas não fornece nenhum
intervalo de previsão com cobertura garantida, a menos que estejamos dispostos a supor um
modelo paramétrico para o erro. A *previsão conforme dividida* (split conformal prediction) contorna por completo hipóteses de
modelagem. Usando $n$ pontos reservados de calibração, medimos o quão
mal o modelo erra cada um deles, por exemplo pelo resíduo
$|y - f(\mathbf{x})|$. Para uma nova entrada, retornamos então todo rótulo cuja pontuação de erro
seja no máximo a $\lceil(n+1)(1-\alpha)\rceil$-ésima menor pontuação de calibração.

<!--en:ad73e69b-->
Desde que os pontos de calibração e de teste sejam permutáveis, o conjunto de
previsão resultante contém o rótulo verdadeiro com probabilidade de pelo menos $1 - \alpha$,
para *qualquer* modelo e *qualquer* distribuição de dados. A demonstração usa a mesma simetria
por trás do teste de permutação: sob permutabilidade, o posto da pontuação de teste
entre todas as $n + 1$ pontuações é uniforme. Uma ressalva importa na prática: a
garantia vale em média sobre as entradas, e não condicionalmente para cada entrada
individual. :citet:`Vovk.Gammerman.Shafer.2022` desenvolvem a teoria completa, e
:citet:`Angelopoulos.Bates.2023` oferecem um tutorial acessível com código tanto para
classificação quanto para regressão.

<!--en:69bbbe7a-->
### Sequências de Confiança

<!--en:4a8e3d01-->
O teste $z$ da :numref:`sec_mdl-statistics` supõe que você escolheu o tamanho
amostral $n$ antes de observar qualquer resultado. Se, em vez disso, você espiar um experimento em
andamento após cada lote e parar no instante em que $p < 0.05$, um alarme falso
torna-se praticamente certo se você observar por tempo suficiente. O Exercício
:exref:`ex_mdl-statistics-peeking` constrói um teste de martingal por mistura gaussiana
que permanece válido não importa quantas vezes você consulte os dados. As *sequências de confiança* levam
essa ideia a intervalos completos que valem simultaneamente para todos os tamanhos amostrais $n$,
para quaisquer dados limitados ou subgaussianos em vez de um único modelo paramétrico.
Paga-se por essa liberdade com intervalos mais largos, embora, nas fronteiras mais ajustadas,
a largura adicional cresça de forma notavelmente lenta, apenas como $\sqrt{\log\log n}$.
:citet:`Howard.Ramdas.McAuliffe.ea.2021` constroem essas sequências a partir de
supermartingais não negativos, e :citet:`Johari.Koomen.Pekelis.ea.2017`
descrevem como valores-$p$ sempre válidos foram implantados em uma plataforma comercial de testes
A/B.

<!--en:1ba803d4-->
## Computação com Distribuições a Posteriori

<!--en:c000dade-->
Na :numref:`sec_mdl-bayesian-computation`, trabalhamos com uma única cadeia de
Markov, o algoritmo de Metropolis por passeio aleatório, em uma distribuição a posteriori de dois parâmetros. Modelos
bayesianos reais têm milhares ou milhões de parâmetros, o que exige
amostradores mais eficientes e aproximações escaláveis.

<!--en:33fc1c76-->
### Amostragem de Gibbs e Monte Carlo Hamiltoniano

<!--en:4fe7ca5e-->
O algoritmo de Metropolis por passeio aleatório (veja a :numref:`sec_mdl-bayes-mcmc`) exige ajustar uma
escala de proposta em cada direção e avança lentamente por pequenos passos difusivos.
Quando a distribuição a posteriori tem alta dimensão ou forte correlação, a cadeia desperdiça
a maior parte do tempo indo e voltando. A *amostragem de Gibbs* evita o ajuste de
propostas atualizando uma coordenada por vez a partir de sua distribuição condicional
exata, de modo que todo movimento é aceito; o porém é que essas condicionais
precisam ser fáceis de amostrar, e correlações fortes entre coordenadas continuam
desacelerando a cadeia :cite:`Geman.Geman.1984`.

<!--en:ee0fee8d-->
O *Monte Carlo hamiltoniano* adota uma abordagem mais física: trata
$-\log\tilde{p}$ como uma energia potencial, injeta um momento linear aleatório e usa
gradientes para simular a trajetória resultante por vários passos. Como a
dinâmica quase conserva energia, uma única proposta consegue deslizar por longas distâncias através da
distribuição a posteriori e ainda ser aceita com alta probabilidade. :citet:`Neal.2011`
apresenta uma introdução lúcida ao método e à sua calibração, e
:citet:`Hoffman.Gelman.2014` automatizam o comprimento da trajetória com o No-U-Turn
Sampler, que se tornou o motor padrão do Stan.

<!--en:87c7a178-->
### Distribuições a Posteriori de Redes Neurais

<!--en:9d5b75e9-->
Todos os algoritmos na :numref:`sec_mdl-bayesian-computation` avaliam a log-densidade conjunta
completa sobre todo o conjunto de dados a cada passo, e a aproximação de Laplace
exige armazenar e inverter uma hessiana de dimensão $d \times d$. Nenhuma das duas coisas
é viável para uma rede neural com milhões de parâmetros e milhões de
exemplos de treinamento. A *dinâmica de Langevin por gradiente estocástico* adapta a
atualização de Langevin não ajustada do Exercício
:exref:`ex_mdl-bayesian-computation-mala` inserindo gradientes de minilote
e um tamanho de passo decrescente, abrindo mão do teste de aceitação de Metropolis em troca de um
custo por passo idêntico ao do SGD comum :cite:`Welling.Teh.2011`. As aproximações de
Laplace escalam de outra maneira, retendo apenas a fatia mais
informativa da curvatura: um bloco fatorado por Kronecker por camada, ou
apenas a hessiana da última camada. :citet:`Daxberger.Kristiadi.Immer.ea.2021`
mostram que essas aproximações leves frequentemente igualam métodos bayesianos muito mais
custosos a uma fração minúscula do custo computacional.

<!--en:2323a87b-->
## Concentração e Teoria do Aprendizado

<!--en:ea66818a-->
Os dois primeiros tópicos abaixo generalizam as ferramentas da
:numref:`sec_mdl-concentration-generalization` e da
:numref:`sec_mdl-generalization-bounds` para além de médias simples e da complexidade de
Rademacher. Os dois últimos retomam o enigma com que encerramos nossas seções
teóricas: como demonstrar garantias para a solução específica que um algoritmo
realmente encontra, em vez de para a pior função escondida em sua classe de
hipóteses.

<!--en:e0b68a2d-->
### Diferenças Limitadas e Funções de Lipschitz

<!--en:f1d9fa26-->
O método de Chernoff na :numref:`sec_mdl-concentration-generalization` apoia-se
em ter uma soma de termos independentes. Muitas grandezas de interesse, como
a maior diferença entre o risco verdadeiro e o risco empírico em toda uma classe de
modelos, dependem de entradas independentes sem serem simples somas. A *desigualdade de
McDiarmid* generaliza a cota de Hoeffding para tais funções: basta substituir “cada
termo pertence a um intervalo de comprimento $c_i$” por “alterar apenas a entrada $i$ desloca
a função em no máximo $c_i$”, e exatamente a mesma cota de cauda
$e^{-2t^2/\sum_i c_i^2}$ continua valendo, demonstrada trocando o produto de
funções geradoras de momentos por um martingal.

<!--en:616e9323-->
Vetores gaussianos gozam de uma propriedade ainda mais limpa: para um vetor gaussiano
padrão em qualquer dimensão $d$, toda função $L$-Lipschitz $f$ obedece a
$P(|f - \mathbb{E}f| \ge t) \le 2e^{-t^2/(2L^2)}$. Como a norma euclidiana
é $1$-Lipschitz, suas flutuações em torno da casca fina permanecem de ordem $1$ não
importa quão grande $d$ se torne. :citet:`Boucheron.Lugosi.Massart.2013` oferecem um
tratamento abrangente de ambos os resultados e do arcabouço por trás deles.

<!--en:9780de59-->
### Dimensão VC e Números de Cobertura

<!--en:30ae3ef8-->
Na :numref:`sec_mdl-generalization-bounds`, controlamos classes infinitas de hipóteses
por meio de sua complexidade de Rademacher. A alternativa clássica conta
quantas rotulações distintas uma classe consegue produzir em um conjunto finito de pontos.
Suponha que uma família de classificadores binários não consiga realizar todas as $2^{d+1}$ rotulações de
quaisquer $d+1$ pontos (por exemplo, semiespaços lineares em $\mathbb{R}^m$ têm
$d = m + 1$). O lema de Sauer garante então que a classe produz no máximo
$(en/d)^d$ rotulações em quaisquer $n \ge d$ pontos, e uma cota da união sobre essas
rotulações fornece uma lacuna de generalização de ordem $\sqrt{d \log n / n}$, o
célebre argumento de :citet:`Vapnik.Chervonenkis.1971`. Para classes de funções a valores
reais, cobre-se a classe em cada resolução $\epsilon$
por um número finito de representantes; uma técnica chamada *encadeamento* (chaining) soma através das
escalas e elimina o fator extra $\log n$ :cite:`Vershynin.2018`.

<!--en:5a925ffc-->
### Cotas PAC-Bayes

<!--en:f21e276c-->
Todas as cotas na :numref:`sec_mdl-generalization-bounds` protegem contra a
pior função em uma classe de hipóteses fixada antes de ver os dados. Uma
cota *PAC-Bayes* muda a perspectiva: ela avalia uma distribuição a posteriori
$Q$ sobre funções escolhida *após* observar os dados, medida em relação a uma distribuição a priori
$P$ fixada de antemão. O termo de complexidade da classe é então substituído por
$D_{\textrm{KL}}(Q\|P)/n$ dentro de uma raiz quadrada :cite:`McAllester.1999`. Mesmo
que a classe completa de hipóteses seja imensa, uma distribuição a posteriori que permaneça próxima da
distribuição a priori paga apenas uma pequena penalidade de complexidade. Partindo dessa ideia,
:citet:`Dziugaite.Roy.2017` otimizaram uma distribuição a posteriori gaussiana em torno dos pesos
encontrados pelo SGD e obtiveram cotas de generalização não triviais em uma tarefa binária do MNIST
para redes estocásticas com muito mais parâmetros do que exemplos de treinamento.

<!--en:ac75992d-->
### Estabilidade Algorítmica

<!--en:418d2157-->
O experimento com rótulos aleatórios (veja a :numref:`subsec_random_labels`) deixa claro que
a classe de funções que uma rede neural *pode* representar é muito maior do que
o subconjunto que o SGD realmente visita em dados reais. A *estabilidade algorítmica* limita
o algoritmo de aprendizado em vez da classe de hipóteses. Se substituir qualquer
único exemplo de treinamento desloca a perda do modelo aprendido em qualquer ponto de teste
em no máximo $\beta$, então a lacuna esperada de generalização também é de ordem
$\beta$, e a desigualdade de McDiarmid eleva essa esperança a uma
cota de alta probabilidade :cite:`Bousquet.Elisseeff.2002`. Para perdas convexas suaves e
de Lipschitz, o SGD é estável com $\beta$ proporcional à soma de seus tamanhos de
passo dividida por $n$, fornecendo garantias mais apertadas quando o treinamento dá menos passos ou passos
menores :cite:`Hardt.Recht.Singer.2016`.

<!--en:c6669a52-->
## Classificadores Baseados em Contagens

<!--en:73a72916-->
Encerramos com duas continuações da :numref:`sec_mdl-naive_bayes`: corrigir
probabilidades mal calibradas quando uma única temperatura não basta, e usar
um classificador generativo para aprender a partir de dados não rotulados, algo que um ajuste puramente
discriminativo não consegue fazer diretamente.

<!--en:2a6d198f-->
### Calibração Além de Uma Única Temperatura

<!--en:32a74feb-->
O escalonamento por temperatura (Exercício
:exref:`ex_mdl-naive-bayes-temperature-scaling`) funciona quando as pontuações de um
classificador são acuradas a menos de um único fator multiplicativo. Quando a distorção
é mais complexa, mapeamentos mais ricos ajudam. O *escalonamento de Platt* ajusta tanto uma inclinação quanto um
deslocamento dentro de uma curva logística que mapeia pontuações binárias em probabilidades
:cite:`Platt.1999`, enquanto a regressão isotônica ajusta qualquer função não decrescente;
:citet:`Zadrozny.Elkan.2002` aplicaram regressão isotônica para calibrar o classificador naive
Bayes e outros classificadores. A contrapartida é conhecida: um calibrador mais
flexível exige mais dados reservados para evitar sobreajuste e, para redes
profundas modernas, uma única temperatura muitas vezes funciona tão bem quanto
:cite:`Guo.Pleiss.Sun.Weinberger.2017`.

<!--en:894a7b15-->
### Naive Bayes Semissupervisionado

<!--en:a0547d40-->
Em muitos problemas reais, exemplos rotulados são caros enquanto entradas não rotuladas
são abundantes. Como o naive Bayes modela a forma como cada classe gera suas
características, um exemplo não rotulado encaixa-se naturalmente na verossimilhança tratando
sua classe ausente como uma variável latente. O algoritmo EM da
:numref:`sec_mdl-latent-em-elbo` alterna então entre calcular probabilidades a
posteriori das classes para os exemplos não rotulados e atualizar as contagens de palavras ou pixels
usando essas probabilidades a posteriori como rótulos fracionários.
:citet:`Nigam.McCallum.Thrun.ea.2000` demonstraram ganhos substanciais de acurácia
em classificação de textos quando apenas alguns poucos documentos estavam rotulados, alertando
também que dados não rotulados podem prejudicar o desempenho quando o modelo generativo se ajusta
mal aos dados.

<!--en:35e6f3e0-->
## Recursos Gerais de Probabilidade e Estatística

<!--en:f3e47eb0-->
**Livros**

<!--en:ea6b0504-->
- [Introduction to Probability — Blitzstein & Hwang](https://probabilitybook.net/): uma introdução acessível a variáveis aleatórias, esperança, condicionamento e às distribuições clássicas da :numref:`sec_mdl-random_variables` e da :numref:`sec_mdl-distributions`; um PDF gratuito acompanha o curso Stat 110 de Harvard.

<!--en:9d567148-->
- [Mathematics for Machine Learning — Deisenroth, Faisal & Ong](https://mml-book.github.io/): o Capítulo 6 oferece uma revisão autocontida de probabilidade e distribuições, incluindo a família exponencial da :numref:`sec_mdl-exponential-family`.

<!--en:17001375-->
- [All of Statistics — Wasserman](https://www.stat.cmu.edu/~larry/all-of-statistics/): um tratamento conciso e voltado para cientistas da computação sobre estimação, testes, intervalos de confiança e bootstrap, cobrindo a :numref:`sec_mdl-statistics` e a :numref:`sec_mdl-maximum_likelihood`; a página complementar inclui errata, código e conjuntos de dados.

<!--en:44e50319-->
- [Computer Age Statistical Inference — Efron & Hastie](https://hastie.su.domains/CASI/): explora o bootstrap, testes em larga escala e a relação entre inferência frequentista e bayesiana, complementando a :numref:`sec_mdl-statistics`.

<!--en:88cd4628-->
- [Pattern Recognition and Machine Learning — Bishop](https://www.microsoft.com/en-us/research/publication/pattern-recognition-machine-learning/): cobre a família exponencial, modelos de mistura e EM (veja a :numref:`sec_mdl-latent-em-elbo`), bem como as aproximações de Laplace e variacionais da :numref:`sec_mdl-bayesian-computation`; a Microsoft Research disponibiliza um PDF gratuito.

<!--en:6e73de1a-->
- [Probabilistic Machine Learning: An Introduction — Murphy](https://probml.github.io/pml-book/book1.html): desenvolve o aprendizado de máquina por meio da probabilidade e da teoria da decisão, incluindo estimação MAP (veja a :numref:`sec_mdl-maximum_likelihood`) e classificadores generativos (veja a :numref:`sec_mdl-naive_bayes`), com rascunho gratuito e notebooks executáveis.

<!--en:e2cdd7ce-->
- [Information Theory, Inference, and Learning Algorithms — MacKay](https://www.inference.org.uk/itila/book.html): entrelaça inferência e teoria da informação; seus capítulos sobre o método de Laplace, métodos de Monte Carlo e inferência variacional acompanham a :numref:`sec_mdl-bayesian-computation`.

<!--en:f053e7e6-->
- [Bayesian Data Analysis — Gelman et al.](https://sites.stat.columbia.edu/gelman/book/): aborda distribuições a priori e a posteriori, Monte Carlo via cadeias de Markov com seus diagnósticos e o fluxo prático de modelagem bayesiana para a :numref:`sec_mdl-bayesian-computation`; a terceira edição está disponível gratuitamente em PDF.

<!--en:69719ecd-->
- [High-Dimensional Probability — Vershynin](https://www.math.uci.edu/~rvershyn/papers/HDP-book/HDP-book.html): desenvolve desigualdades de concentração, variáveis subgaussianas e geometria em alta dimensão, estendendo a :numref:`sec_mdl-concentration-generalization`.

<!--en:62bd0c45-->
- [Understanding Machine Learning: From Theory to Algorithms — Shalev-Shwartz & Ben-David](https://www.cs.huji.ac.il/~shais/UnderstandingMachineLearning/): deduz convergência uniforme, complexidade de Rademacher e cotas de margem como na :numref:`sec_mdl-generalization-bounds`; os autores disponibilizam um PDF gratuito.

<!--en:51311a3d-->
**Cursos e videoaulas**

<!--en:92bc4104-->
- [Statistics 110: Probability — Harvard (Blitzstein)](https://stat110.hsites.harvard.edu/): oferece videoaulas, listas de exercícios e mais de 250 problemas práticos com soluções para a :numref:`sec_mdl-random_variables` e a :numref:`sec_mdl-distributions`.

<!--en:7a737a10-->
- [Stat 110 lecture videos — YouTube](https://stat110.hsites.harvard.edu/youtube): contém a série completa de aulas sobre probabilidade, distribuições e condicionamento.

<!--en:613e8301-->
**Tutoriais e notas de aula**

<!--en:ea2da4c6-->
- [Probability Theory Review — Stanford CS229 (Maleki & Do)](https://cs229.stanford.edu/section/cs229-prob.pdf): revisa variáveis aleatórias, esperança, variância, distribuições gaussianas e probabilidade multivariada para aprendizado de máquina, servindo como um guia conciso para a :numref:`sec_mdl-random_variables`.

<!--en:30918443-->
[Discussões](https://d2l.discourse.group/t/36864)
