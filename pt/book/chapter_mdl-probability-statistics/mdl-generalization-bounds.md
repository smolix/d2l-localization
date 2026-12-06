<!--en:aa79663f-->
# Convergência Uniforme e Generalização

<!--en:5367ada9-->
A seção anterior mostrou como colocar uma barra de erro em uma média calculada a partir de dados. Um classificador avaliado em 10 000 imagens retidas apresenta erro verdadeiro dentro de cerca de 1.4 ponto percentual de seu erro de teste, com 95% de confiança. Essa garantia repousa sobre uma condição fácil de ignorar: o classificador precisa estar fixado *antes* de as imagens de teste serem sorteadas. Na prática, raramente procedemos assim. Treinamos muitas configurações, inspecionamos seus desempenhos de validação e mantemos a melhor. O escore que reportamos pertence à vencedora de um torneio, e a vencedora é em parte a configuração que teve mais sorte na amostra.

<!--en:e3a4c85d-->
A :numref:`chap_classification_generalization` apresentou esse problema juntamente com o remédio de Vapnik e Chervonenkis :cite:`Vapnik.Chervonenkis.1971`: exigir uma garantia que valha simultaneamente para todas as funções candidatas, cobrindo assim automaticamente aquela que o algoritmo de aprendizado selecionar. Quando a lista de candidatas é finita, a cota se alarga apenas com o logaritmo do número de candidatas. Relembramos brevemente aqui esse resultado para classes finitas e o combinamos a um experimento concreto que mostra quanta sorte há disponível para ser colhida: lance cada uma de 1000 moedas justas 100 vezes e guarde a moeda com mais caras. Quantas caras ela apresenta?

<!--en:54d68adb-->
O cerne desta seção, porém, são as classes infinitas de funções que efetivamente treinamos. Para elas, uma ideia posterior mede a riqueza de uma classe pela capacidade de ajustar rótulos gerados por puros lançamentos de moeda: sua *complexidade de Rademacher*. Essa medida explica por que a capacidade de um modelo linear depende da norma de seus pesos em vez da contagem de parâmetros, e também revela onde a convergência uniforme encontra seu limite: em modelos flexíveis o suficiente para ajustar rótulos aleatórios, como as redes profundas do texto principal. Na parte final, revisitamos o experimento de dupla descida da :numref:`subsec_double_descent` em um modelo simples o bastante para que cada peça do mecanismo possa ser calculada em forma fechada.

<!--en:0024ab22-->
## Convergência Uniforme

<!--en:0d42aa0c-->
Avaliar um modelo fixo em um conjunto de teste e treinar um algoritmo de aprendizado diferem apenas na ordem de dois eventos: escolher a função e sortear a amostra. Aqui medimos o quanto inverter essa ordem distorce o escore e de quantos dados adicionais precisamos assim que a escolha passa a depender da amostra.

<!--en:e2cfd7e7-->
### A Melhor dentre Muitas Moedas

<!--en:60c5decf-->
Enunciemos primeiro a garantia para uma única função na notação que usaremos ao longo de toda esta seção. Uma amostra $S=\{(\mathbf x_1,y_1),\ldots,(\mathbf x_n,y_n)\}$ consiste em $n$ sorteios independentes de uma distribuição desconhecida, e uma perda $\ell$ assumindo valores em $[0,1]$ pontua cada previsão, por exemplo a perda 0-1, igual a $1$ em caso de erro e $0$ caso contrário.

<!--en:43122124-->
O *risco empírico* de uma função $f$ é sua perda média na amostra, $\hat R(f)=\frac1n\sum_{i=1}^n\ell(f(\mathbf x_i),y_i)$, enquanto seu *risco* é sua perda esperada em um novo sorteio, $R(f)=\mathbb{E}[\ell(f(\mathbf x),y)]$. (Para a perda 0-1, tratam-se do erro empírico $\epsilon_\mathcal{S}(f)$ e do erro populacional $\epsilon(f)$ do texto principal.) Quando $f$ é fixada antes de $S$ ser sorteada, $\hat R(f)$ é a média de $n$ termos independentes em $[0,1]$ com esperança $R(f)$. A desigualdade de Hoeffding (:numref:`sec_mdl-concentration-generalization`) limita, portanto, $P(|\hat R(f)-R(f)|\ge t)$ por $2e^{-2nt^2}$. Igualar essa probabilidade de falha a $\delta=0.05$ e explicitar $t$ fornece a semilargura $\sqrt{\log(2/\delta)/(2n)}$, chamada no texto principal de raio de Hoeffding. Para $n=10{,}000$, isso resulta em $0.0136$, os 1.4 ponto percentual citados acima.

<!--en:650361e3-->
Um algoritmo de aprendizado inverte a ordem dos eventos. Ele percorre uma classe $\mathcal F$ de funções e devolve o preditor $\hat f$ de menor risco empírico $\hat R$ na amostra observada. Cada $\hat R(f)$ flutua em torno de seu risco verdadeiro $R(f)$, e o algoritmo naturalmente escolhe uma função cuja flutuação aleatória tenha sido favorável. Como $\hat R(\hat f)$ é o mínimo de muitas quantidades flutuantes, uma desigualdade válida para cada $f$ fixa isoladamente deixa de cobri-lo.

<!--en:431042e8-->
Nosso experimento com lançamentos de moedas mostra quão grande pode ser esse efeito de seleção. Suponha que lancemos cada uma de $k=1{,}000$ moedas justas $m=100$ vezes. Para uma única moeda designada de antemão, a desigualdade de Hoeffding em $\delta=0.05$ admite um desvio de $\sqrt{\log 40/200}=0.136$ na fração de caras, de modo que essa moeda cai entre 37 e 63 caras com probabilidade de pelo menos 95% (a probabilidade exata é 99.3%). A melhor entre as 1000 moedas não goza de garantia semelhante. Repitamos o experimento 2000 vezes e meçamos quão longe a moeda vencedora se afasta e com que frequência ela escapa da faixa de uma única moeda.

<!--en:b11c94e4-->
Em um experimento típico, a melhor moeda apresenta 66 caras e, em nove experimentos de cada dez, cai entre 64 e 69. Ela escapa da faixa de moeda única em 96% a 97% das execuções, de modo que uma garantia válida para toda moeda designada de antemão falha quase todas as vezes para a moeda escolhida a posteriori. Nenhuma das moedas é viciada. A vencedora desvia-se 16 pontos percentuais simplesmente porque inspecionamos 1000 flutuações aleatórias e ficamos com a maior.

<!--en:da2dd7ac-->
A :numref:`fig_mdl-gen-best-of-many` torna visível o motivo. Qualquer moeda individual cruza a borda superior da faixa com probabilidade $0.0033$, um evento raro isoladamente; entre 1000 moedas, contudo, espera-se que cerca de $3.3$ o façam. Uma cauda que uma única moeda quase nunca alcança fica bem povoada assim que mil moedas são lançadas.

<!--en:f40b6f2c-->
![Histograma esperado da fração de caras para 1000 moedas justas lançadas 100 vezes cada, exibido em escala logarítmica. Embora a faixa de Hoeffding de 95% para moeda única cubra 99% das moedas, cerca de 3.3 moedas são esperadas acima de sua borda superior, e a melhor moeda cai tipicamente perto de 0.66. A faixa mais larga dada pela cota da união para todas as 1000 moedas cobre a melhor moeda.](../img/mdl-prob-gen-best-of-many.svg)

<!--en:d5b4d039-->
A seleção de modelos em um conjunto de validação é exatamente o mesmo experimento com outros nomes: cada configuração é uma moeda, e cada exemplo de validação é um lançamento. Configurações de validação compartilham os mesmos exemplos e possuem erros verdadeiros distintos, ao contrário de nossas moedas justas independentes, mas a cota que deduzimos a seguir não exige nem independência entre candidatas nem médias iguais.

<!--en:1b67ed81-->
Como podemos obter, então, uma garantia que ainda cubra a função escolhida? Suponha que o maior desvio em toda a classe,

<!--en:a8287891-->
seja no máximo $t$. Nesse caso, o risco empírico de toda função dista no máximo $t$ de seu risco verdadeiro e, em particular, isso também vale para a função escolhida pelo algoritmo de aprendizado. Cotas sobre esse supremo são chamadas de cotas de *convergência uniforme* :cite:`Vapnik.Chervonenkis.1971`. Escolher após ver os dados torna-se seguro assim que a garantia vale para todas as candidatas antes da chegada dos dados, pois qualquer candidata escolhida já estará coberta (:numref:`fig_mdl-gen-uniform-sup`).

<!--en:19bf688f-->
![Convergência uniforme. O risco empírico $\hat R(f)$ (laranja) permanece a até $t$ do risco verdadeiro $R(f)$ (azul) para todas as funções da classe simultaneamente. O algoritmo de aprendizado escolhe o minimizador $\hat f$ do risco empírico, situado em uma depressão abaixo do risco verdadeiro. A faixa cobre também essa função, logo $R(\hat f)\le\hat R(\hat f)+t$.](../img/mdl-prob-gen-uniform-sup.svg)

<!--en:3af55a6f-->
### Classes Finitas e a Cota da União

<!--en:7ff93c45-->
O cenário mais simples é uma lista finita de candidatas fixada de antemão, como uma grade pré-especificada de configurações de hiperparâmetros. Para esse caso, o texto principal já enunciou o resultado na :numref:`chap_classification_generalization`, e sua demonstração ocupa apenas duas linhas. A desigualdade de Hoeffding limita por $2e^{-2nt^2}$ a probabilidade de uma única $f$ fixa desviar-se por $t$ ou mais. Aplicar a cota da união (:numref:`sec_mdl-concentration-generalization`) sobre todas as $|\mathcal F|$ candidatas limita por $2|\mathcal F|e^{-2nt^2}$ a probabilidade de *alguma* delas desviar-se por $t$ ou mais. Igualar essa probabilidade total de falha a $\delta$ e explicitar $t$ fornece nosso primeiro teorema de convergência uniforme: para uma perda em $[0,1]$ e uma amostra i.i.d. de tamanho $n$, com probabilidade de pelo menos $1-\delta$,

<!--en:77248975-->
Em comparação com avaliar uma única função fixa, escolher entre $|\mathcal F|$ candidatas acrescenta $\log|\mathcal F|$ dentro da raiz quadrada e nada além disso.

<!--en:c8457aa8-->
Em nosso experimento das moedas, tomar $|\mathcal F|=1{,}000$ e $n=100$ produz uma semilargura de $\sqrt{\log(2{,}000/0.05)/200}=0.230$; logo, com probabilidade de pelo menos 95%, todas as moedas — incluída a vencedora — caem entre 27 e 73 caras. A cota é reconhecidamente conservadora: a probabilidade verdadeira de alguma moeda cair fora do intervalo de 27 a 73 caras é de cerca de 0.17%, bem abaixo do orçamento de 5%. Quase toda essa folga de um fator de 30 provém da desigualdade de Hoeffding aplicada a uma única moeda, que sai dessa faixa com probabilidade $1.7\times10^{-6}$, ao passo que Hoeffding permite $5\times10^{-5}$; a própria cota da união é quase exata para eventos raros independentes. Conservadora ou não, a faixa é válida, enquanto a faixa de moeda única não o era.

<!--en:f5523c2f-->
Para um conjunto de validação de 10 000 exemplos, o texto principal registra as semilarguras: $0.014$ para uma única função e $0.030$ para um milhão. Resolver a :eqref:`eq_mdl-finite-class` para o tamanho amostral $n$ torna mais transparente o custo da busca:

<!--en:387316c5-->
Cada unidade adicional de $\log|\mathcal F|$ requer mais $1/(2t^2)$ exemplos. Em uma tolerância de $t=0.01$, dobrar o número de modelos candidatos custa $\log 2/(2\cdot 10^{-4})\approx3{,}500$ exemplos extras de validação.

<!--en:c5452f15-->
Essa dependência logarítmica é uma dádiva direta da cauda exponencial de Hoeffding. Se usássemos em seu lugar a desigualdade de Chebyshev (observando que uma perda em $[0,1]$ tem variância no máximo $\tfrac14$), a mesma cota da união forneceria $t=\sqrt{|\mathcal F|/(4n\delta)}$. Para 2000 configurações em 10 000 exemplos com $\delta=0.05$, Chebyshev resulta em $t=1$, cobrindo toda a amplitude da perda sem informar nada, ao passo que Hoeffding resulta em $t=0.024$.

<!--en:a950a4c0-->
A demonstração apoia-se em uma hipótese crucial logo em seu primeiro passo: a classe candidata $\mathcal F$ precisa estar fixada antes do sorteio da amostra. Um placar público de benchmark viola essa hipótese sempre que cada nova submissão é escolhida após inspecionar os escores de teste das anteriores :cite:`Dwork.Feldman.Hardt.ea.2015`. Assim que as candidatas passam a se adaptar ao conjunto retido, a garantia de erro degrada-se da ordem $\sqrt{\log k/n}$ para $k$ candidatas fixas até a ordem $\sqrt{k/n}$ para um voto majoritário adaptativo construído a partir de $k$ palpiteiros aleatórios (Exercício :exref:`ex_mdl-concentration-generalization-leaderboard-attack`).

<!--en:8376d04b-->
## Complexidade de Rademacher

<!--en:975406ed-->
As classes de funções que efetivamente treinamos são infinitas. Cada vetor de pesos $\mathbf w\in\mathbb{R}^d$ define um classificador linear distinto, e uma cota da união sobre infinitos eventos é vazia. A teoria clássica do aprendizado contorna isso seja aproximando a classe por um número finito de representantes (números de cobertura), seja contando quantas rotulações distintas ela consegue realizar em $n$ pontos (a dimensão VC, esboçada na :numref:`chap_classification_generalization`). Aqui seguimos uma abordagem mais direta :cite:`Bartlett.Mendelson.2002` que formula uma pergunta operacional que qualquer profissional pode testar: quão bem a classe consegue ajustar ruído puro?

<!--en:893148e5-->
Os dois resultados centrais desta seção estão nesta parte: o teorema de convergência uniforme :eqref:`eq_mdl-rademacher-bound` e a cota de complexidade $Br/\sqrt n$ para modelos lineares com norma limitada, dada pela :eqref:`eq_mdl-linear-rademacher`. O único passo sutil é o argumento de simetrização na demonstração do primeiro.

<!--en:eebb0e93-->
### Correlação com Sinais Aleatórios

<!--en:6db7a048-->
Se uma classe de funções consegue ajustar rótulos que não carregam sinal algum, consegue com igual facilidade ajustar o ruído presente em rótulos reais, e seu risco empírico pouco informa sobre seu risco verdadeiro. Para testar a capacidade de uma classe para memorizar ruído, fornecemos a ela rótulos aleatórios fictícios. Sejam $\varepsilon_1,\ldots,\varepsilon_n$ sinais aleatórios justos independentes, cada um assumindo o valor $+1$ ou $-1$ com probabilidade $\tfrac12$; são as chamadas *variáveis de Rademacher*. Para um dado vetor de sinais $\boldsymbol\varepsilon$, a média $\frac1n\sum_i\varepsilon_if(\mathbf x_i)$ mede quão bem $f$ se correlaciona com esses sinais na amostra, e o supremo sobre $f\in\mathcal F$ mede a melhor correlação que a classe consegue atingir.

<!--en:3d9f4acc-->
**Definição.** A *complexidade empírica de Rademacher* de uma classe $\mathcal F$ de funções a valores reais sobre os pontos amostrais $S=(\mathbf x_1,\ldots,\mathbf x_n)$ é a melhor correlação esperada que a classe atinge com sinais aleatórios,

<!--en:7e4707d5-->
e sua *complexidade de Rademacher* $\mathfrak R_n(\mathcal F)=\mathbb{E}_S[\widehat{\mathfrak R}_S(\mathcal F)]$ é a média dessa quantidade sobre amostras aleatórias de tamanho $n$.

<!--en:4ae16202-->
Uma classe capaz de reproduzir qualquer padrão de sinais pontua alto, enquanto uma classe com pouca liberdade pontua perto de zero. O teto exato depende do contradomínio das funções. Se toda $f\in\mathcal F$ assume valores em $[-1,1]$, então toda correlação vale no máximo $1$, e a classe de *todas* as funções em $[-1,1]$ atinge $1$ sobre pontos distintos definindo $f(\mathbf x_i)=\varepsilon_i$ para cada padrão de sinais. Para uma classe assumindo valores em $[0,1]$, a complexidade máxima possível é $\tfrac12$: a melhor escolha define $f(\mathbf x_i)=1$ quando $\varepsilon_i=+1$ e $0$ nos demais pontos, obtendo a fração de sinais positivos, cuja média é $\tfrac12$. Já uma classe ilimitada, como as funções lineares que estudaremos em instantes, não possui tal teto: se ela puder interpolar todo padrão de sinais na amostra, sua complexidade será pelo menos $1$, podendo ser ainda maior.

<!--en:65c2aae9-->
Para ganhar sensibilidade numérica, considere a classe não trivial mais simples: as duas funções constantes $\{+1,-1\}$. Sua melhor correlação com um vetor de sinais é $\max(\bar\varepsilon,-\bar\varepsilon)=|\bar\varepsilon|$, em que $\bar\varepsilon$ é a média amostral dos sinais. Para $n=2$, os quatro padrões igualmente prováveis $(+,+),(+,-),(-,+),(-,-)$ produzem $|\bar\varepsilon|=1,0,0,1$, logo $\widehat{\mathfrak R}_S=\tfrac12$. Para $n=4$, a soma dos sinais vale $\pm4$ com probabilidade $\tfrac2{16}$, $\pm2$ com probabilidade $\tfrac8{16}$ e $0$ caso contrário, resultando em $\widehat{\mathfrak R}_S=\tfrac38$. Para $n$ grande, $\bar\varepsilon$ é aproximadamente normal com média $0$ e variância $1/n$, de modo que $\widehat{\mathfrak R}_S\approx\sqrt{2/(\pi n)}$; em $n=100$, o valor exato é $0.0796$, contra $0.0798$ da aproximação normal. Mesmo uma classe com apenas duas funções correlaciona-se com ruído à taxa $1/\sqrt n$, simplesmente porque a média de $n$ sinais aleatórios flutua nessa escala. Em contrapartida, uma classe unitária $\{f\}$ tem complexidade $0$: sem nenhuma escolha disponível, $\mathbb{E}[\frac1n\sum_i\varepsilon_if(\mathbf x_i)]=0$.

<!--en:f47f10d7-->
Para uma classe linear, a melhor correlação admite uma interpretação geométrica limpa, antecipada na :numref:`fig_mdl-gen-rademacher`: trata-se do comprimento de uma soma com sinais dos vetores de entrada, dividido por $n$. Demonstraremos isso em breve na :numref:`subsec_mdl-linear-class`.

<!--en:e954f19e-->
![Complexidade de Rademacher de uma classe linear para oito vetores unitários no plano e a classe de funções lineares de norma unitária. (a) Para um único padrão de sinais, pontos cheios denotam $+1$ e pontos vazados denotam $-1$. A melhor correlação é atingida pelo vetor unitário de pesos $\mathbf w^*$ alinhado à soma com sinais $\mathbf s=\sum_i\varepsilon_i\mathbf x_i$, valendo $\|\mathbf s\|/n=0.27$. (b) A distribuição exata da melhor correlação ao longo de todos os 256 padrões de sinais. Sua média, a complexidade empírica de Rademacher, é 0.316, em comparação com a cota $Br/\sqrt n=0.354$ demonstrada no texto.](../img/mdl-prob-gen-rademacher.svg)

<!--en:f2e9129f-->
Uma classe finita com valores em $[-1,1]$ satisfaz o *lema de Massart*, $\widehat{\mathfrak R}_S(\mathcal F)\le\sqrt{2\log|\mathcal F|/n}$ (Exercício :exref:`ex_mdl-concentration-generalization-massart-l1`), de modo que sua complexidade cresce apenas logaritmicamente com o número de funções. Mais geralmente, a complexidade de Rademacher captura quão livremente uma classe pode variar sobre os pontos amostrais efetivamente observados, independentemente de quantos parâmetros ou elementos ela possua.

<!--en:a2d98617-->
### O Teorema da Convergência Uniforme

<!--en:c0368e92-->
Estamos prontos para mostrar que a complexidade de Rademacher controla a maior diferença entre risco empírico e risco verdadeiro em toda a classe. Uma pequena distinção organizacional vem antes, pois previsões e perdas pertencem a classes distintas de funções. A *classe de preditores* $\mathcal F$ reúne os modelos que ajustamos, ao passo que as grandezas cujas médias comparamos são as perdas. Definimos, por isso, a *classe de perdas*

<!--en:d38e7f64-->
cujas funções assumem valores em $[0,1]$. Escrevendo $z=(\mathbf x,y)$ para um exemplo rotulado, definimos $R(g)=\mathbb{E}[g(z)]$ e $\hat R_S(g)=\frac1n\sum_ig(z_i)$ para $g\in\mathcal G$. O risco de um preditor é simplesmente o risco de sua função de perda correspondente.

<!--en:6262cf92-->
**Proposição (convergência uniforme via complexidade de Rademacher)** :cite:`Bartlett.Mendelson.2002`. *Seja $S=(z_1,\ldots,z_n)$ uma amostra i.i.d. e seja $\mathcal G$ uma classe de funções com valores em $[0,1]$. Então, com probabilidade de pelo menos $1-\delta$,*

<!--en:e1bcacc5-->
Repare que essa cota exibe exatamente a mesma anatomia em três partes da cota para classes finitas: o risco empírico na amostra de treinamento, um termo de complexidade medindo a riqueza da classe e um termo de confiança que apareceria mesmo para uma única função fixa. Aqui, o termo de riqueza é duas vezes a capacidade da classe de ajustar sinais aleatórios.

<!--en:dc1ff9dc-->
**Demonstração.** Limitamos primeiro a diferença esperada de pior caso, $\mathbb{E}_S\bigl[\sup_g(R(g)-\hat R_S(g))\bigr]\le2\mathfrak R_n(\mathcal G)$, em três passos; a afirmação em alta probabilidade segue por concentração.

<!--en:50bc79b0-->
I. *Amostra fantasma.* Introduza uma cópia independente $S'=(z'_1,\ldots,z'_n)$ da amostra $S$, que serve unicamente como artifício analítico dentro da demonstração. Como $R(g)=\mathbb{E}_{S'}[\hat R_{S'}(g)]$ e o supremo de uma esperança nunca excede a esperança do supremo, obtemos

<!--en:e9708118-->
O risco populacional desconhecido foi substituído pelo risco empírico em uma nova amostra.

<!--en:6e399da0-->
II. *Troca de sinais.* Trocar $z_i$ por $z'_i$ deixa a distribuição conjunta de $(S,S')$ completamente inalterada, já que ambos os pontos são sorteios independentes da mesma distribuição. Contudo, essa troca inverte o sinal da diferença de índice $i$, $g(z'_i)-g(z_i)$, simultaneamente para toda $g\in\mathcal G$. Consequentemente, para qualquer escolha fixa de sinais $\varepsilon_1,\ldots,\varepsilon_n\in\{-1,+1\}$, multiplicar a diferença de índice $i$ por $\varepsilon_i$ não altera o lado direito da :eqref:`eq_mdl-symmetrization`. Tomar a média sobre sinais aleatórios tampouco o altera:

<!--en:41b59aef-->
III. *Separação.* Como o supremo de uma soma é no máximo a soma dos supremos, o lado direito é limitado superiormente por

<!--en:b18ef4ec-->
pois $-\boldsymbol\varepsilon$ tem a mesma distribuição de $\boldsymbol\varepsilon$, tornando ambas as esperanças iguais a $\mathfrak R_n(\mathcal G)$. É dessa separação que provém o fator $2$.

<!--en:c06c8e6e-->
Para passar da esperança a uma cota em alta probabilidade, defina $\Phi(S)=\sup_g(R(g)-\hat R_S(g))$. Substituir um único ponto amostral $z_i$ altera cada risco empírico $\hat R_S(g)$ em no máximo $1/n$ (já que $g$ assume valores em $[0,1]$) e, portanto, altera o supremo $\Phi(S)$ em no máximo $1/n$. A *desigualdade de McDiarmid* :cite:`McDiarmid.1989`, que generaliza a desigualdade de Hoeffding de somas para qualquer função que nenhuma entrada isolada consiga deslocar muito, fornece então $P(\Phi-\mathbb{E}\Phi\ge t)\le e^{-2nt^2}$ (Exercício :exref:`ex_mdl-concentration-generalization-mcdiarmid-s-inequality`). Igualar o lado direito a $\delta$ e combinar com $\mathbb{E}\Phi\le2\mathfrak R_n(\mathcal G)$ fornece a :eqref:`eq_mdl-rademacher-bound`. $\blacksquare$

<!--en:b40be63d-->
A intuição por trás desse argumento de *simetrização* é notavelmente limpa. A amostra fantasma faz o papel da população. Como pontos reais e fantasmas são permutáveis, trocar qualquer par nada muda em distribuição e, uma vez aleatorizadas essas trocas, restam apenas lançamentos de moeda: a diferença de pior caso entre risco de treinamento e risco populacional é governada por quão bem a classe consegue perseguir sinais aleatórios.

<!--en:48dc4a70-->
Resta um detalhe prático. O teorema enuncia a cota em termos da complexidade esperada $\mathfrak R_n(\mathcal G)$, ao passo que em um conjunto de dados real só podemos avaliar a complexidade empírica $\widehat{\mathfrak R}_S(\mathcal G)$ na amostra disponível. Como alterar um ponto amostral também desloca $\widehat{\mathfrak R}_S(\mathcal G)$ em no máximo $1/n$, uma segunda aplicação da desigualdade de McDiarmid permite substituir $\mathfrak R_n(\mathcal G)$ por $\widehat{\mathfrak R}_S(\mathcal G)$ na :eqref:`eq_mdl-rademacher-bound`, ao custo de alargar o termo de confiança para $3\sqrt{\log(2/\delta)/(2n)}$. Nossas verificações numéricas abaixo utilizam essa forma empírica.

<!--en:0615e51f-->
Vale sempre conferir um teorema em seus extremos. Para uma classe unitária, $\mathfrak R_n=0$ e a :eqref:`eq_mdl-rademacher-bound` reduz-se diretamente à cota unilateral de Hoeffding. Para uma classe finita, o lema de Massart recupera o formato da :eqref:`eq_mdl-finite-class`, embora com constantes mais frouxas: para 2000 configurações em 10 000 exemplos, apenas o termo de complexidade vale $2\sqrt{2\log 2000/n}=0.078$, contra toda a semilargura de $0.024$ da cota da união. A complexidade de Rademacher paga uma penalidade por fator constante em classes finitas, em troca de lidar sem esforço com classes infinitas. Para classificadores binários, contar as rotulações realizáveis em $n$ pontos limita $\mathfrak R_n$ por uma constante vezes $\sqrt{d_{\mathrm{VC}}\log n/n}$ :cite:`boucheron2005theory`, em que $d_{\mathrm{VC}}$ é a dimensão VC do texto principal, o maior número de pontos nos quais a classe consegue realizar todas as rotulações possíveis.

<!--en:c8ad57b7-->
No extremo oposto, toda classe de perdas com valores em $[0,1]$ satisfaz $\mathfrak R_n(\mathcal G)\le\tfrac12$. Quando vale a igualdade, o termo de complexidade $2\mathfrak R_n(\mathcal G)$ é igual a $1$ e a cota torna-se vazia, permitindo qualquer risco até 100%. Para classificadores binários com valores em $\{-1,+1\}$ sob a perda 0-1 $g(\mathbf x,y)=(1-yf(\mathbf x))/2$, a complexidade da perda e a complexidade do preditor guardam uma razão exata de dois. Expandir a correlação fornece $\sum_i\varepsilon_ig(z_i)=\tfrac12\sum_i\varepsilon_i+\tfrac12\sum_i(-\varepsilon_iy_i)f(\mathbf x_i)$. A primeira soma tem média zero e independe de $f$, enquanto, para rótulos fixos $y_i\in\{-1,+1\}$, os produtos $-\varepsilon_iy_i$ voltam a ser sinais aleatórios justos independentes. Tomar o supremo e a esperança resulta em

<!--en:67c564ee-->
Portanto, se uma classe de preditores binários puder ajustar todo padrão de sinais na amostra, teremos $\widehat{\mathfrak R}_S(\mathcal F)=1$, o dobro da complexidade da perda valerá $1$, e o teorema da convergência uniforme não prometerá nada melhor do que uma taxa de erro abaixo de 100%.

<!--en:5946db08-->
### A Classe Linear

<!--en:9430ba2d-->
Um teorema de generalização só é tão útil quanto nossa capacidade de avaliar seu termo de complexidade nas classes que de fato nos interessam. Para preditores lineares com norma de pesos limitada, o cálculo ocupa apenas quatro linhas, e sua resposta independe surpreendentemente da dimensão de entrada.

<!--en:6afe7784-->
**Proposição (complexidade de Rademacher de uma classe linear com norma limitada).** *Seja $\mathcal F=\{\mathbf x\mapsto\langle\mathbf w,\mathbf x\rangle :
\|\mathbf w\|_2\le B\}$ e suponha que toda entrada amostral satisfaça $\|\mathbf x_i\|_2\le r$. Então*

<!--en:80a2f5f6-->
**Demonstração.** O supremo interno tem forma fechada. Pela linearidade do produto interno e pela desigualdade de Cauchy–Schwarz, o máximo é atingido pelo vetor de pesos $\mathbf w$ de comprimento $B$ apontando na direção da soma com sinais:

<!--en:179161aa-->
Tomar a esperança sobre $\boldsymbol\varepsilon$ fornece a igualdade da proposição. Para obter a cota superior, invoque a concavidade da raiz quadrada ($\mathbb{E}\|\cdot\|\le\sqrt{\mathbb{E}\|\cdot\|^2}$) e expanda a norma ao quadrado:

<!--en:034cc58d-->
Todos os termos cruzados se anulam porque sinais justos independentes satisfazem $\mathbb{E}[\varepsilon_i\varepsilon_j]=0$ para $i\ne j$. Multiplicar por $B/n$ produz $Br/\sqrt n$. $\blacksquare$

<!--en:213392f6-->
O painel (a) da :numref:`fig_mdl-gen-rademacher` ilustra o primeiro passo dessa demonstração: para qualquer padrão de sinais, o vetor ótimo de pesos simplesmente se alinha à soma com sinais das entradas.

<!--en:5c54286f-->
De modo notável, apenas um passo nessa demonstração introduz alguma folga. Como a identidade $\mathbb{E}\|\sum_i\varepsilon_i\mathbf x_i\|^2=\sum_i\|\mathbf x_i\|^2$ é exata, toda a diferença decorre de substituir o comprimento médio da soma com sinais por sua raiz quadrática média. Essa desigualdade é apertada sempre que o comprimento varia pouco entre padrões de sinais. Para os oito pontos da figura, a folga é de 11% ($0.316$ contra $0.354$). Em duas dimensões, uma soma com sinais de muitos vetores unitários bem distribuídos comporta-se como um vetor gaussiano bidimensional, cujo comprimento médio vale $\sqrt\pi/2\approx0.89$ vez sua raiz quadrática média, mantendo a folga perto de 11% independentemente de $n$. Em vinte dimensões, contudo, o comprimento da soma com sinais concentra-se fortemente em torno de sua raiz quadrática média pelo fenômeno da casca fina da :numref:`subsec_mdl-thin-shell`, e a folga cai para cerca de 1%.

<!--en:97a7a577-->
Repare no que está ausente da :eqref:`eq_mdl-linear-rademacher`: a dimensão de entrada $d$ não aparece de modo algum. Ela entra apenas indiretamente por meio de $B$ e de $r$. Nessa cota, a capacidade de um modelo linear é governada pelo produto entre a norma de seus pesos e o raio de suas entradas, opere ele sobre dez características ou sobre um milhão. Isso oferece uma motivação teórica limpa para o decaimento de pesos (:numref:`sec_weight_decay`): manter $\|\mathbf w\|$ pequena encolhe a classe de funções que contém o modelo treinado. Tampouco esse comportamento livre de dimensão restringe-se a modelos lineares: uma rede ReLU de duas camadas cujos pesos de saída têm norma $\ell_1$ no máximo $B_1$ e cujos vetores de pesos ocultos têm norma $\ell_2$ no máximo $B_2$ possui complexidade de Rademacher no máximo $2B_1B_2r/\sqrt n$, qualquer que seja sua largura (Exercício :exref:`ex_mdl-generalization-bounds-two-layer-norm-bound`).

<!--en:ec80e8a3-->
Um leitor atento pode levantar uma objeção natural: a proposição exige fixar o raio $B$ *antes* de observar os dados, enquanto a norma de um vetor de pesos treinado só é conhecida *após* o treinamento. A objeção procede, e uma cota da união sobre uma escada de raios a resolve. Aplique o teorema a cada raio $B_j=2^j$ com probabilidade de falha $\delta_j=\delta/(j(j+1))$ (que somam $\delta$) e avalie a cota no menor $B_j$ que contém o vetor de pesos ajustado. Para $\|\mathbf w\|>1$, isso custa no máximo um fator de $2$ no termo de complexidade e acrescenta uma penalidade branda da ordem de $\sqrt{\log\log\|\mathbf w\|/n}$ (Exercício :exref:`ex_mdl-concentration-generalization-margin-bound`).

<!--en:6ea4c509-->
Falta um elo antes de podermos transformar a :eqref:`eq_mdl-linear-rademacher` em uma cota de generalização para classificadores lineares. O teorema da convergência uniforme requer a complexidade da classe de *perdas* $\mathcal G$, enquanto nossa proposição limitou a classe de *preditores* $\mathcal F$. Uma perda de Lipschitz faz a ponte entre ambas.

<!--en:35cd9970-->
**Lema (contração)** :cite:`Boucheron.Lugosi.Massart.2013`. *Sejam $\phi_1,\ldots,\phi_n:\mathbb{R}\to\mathbb{R}$ funções $L$-Lipschitz. Então, para qualquer classe de funções $\mathcal F$ e pontos $\mathbf x_1,\ldots,\mathbf x_n$,*

<!--en:41a6b654-->
Em termos diretos, compor uma classe de funções com transformações que esticam distâncias por no máximo $L$ pode multiplicar sua complexidade de Rademacher por no máximo $L$. Permitir que cada $\phi_i$ seja diferente é exatamente o que exige uma perda supervisionada: no exemplo $i$, $\phi_i$ é o mapeamento $u\mapsto\ell(u,y_i)$ com o rótulo $y_i$ mantido fixo. Nenhuma condição de centralização é necessária, pois somar uma constante $c$ a $\phi_i$ desloca a soma por $c\,\varepsilon_i$, que tem esperança zero. Enunciamos o lema da contração sem demonstração.

<!--en:802b4f9f-->
O teorema da convergência uniforme exige ainda perdas limitadas em $[0,1]$. Perdas usuais de treinamento, como a perda hinge e a perda logística, são ilimitadas: em nossa classe linear com norma limitada, podem atingir cerca de $1+Br$, de modo que aplicar o teorema diretamente exigiria dividir por esse máximo e limitar uma perda reescalonada. Uma escolha mais limpa para a análise é uma perda já limitada desde o início: a *perda rampa* aplicada à margem de classificação $u=yf(\mathbf x)$,

<!--en:699da616-->
A perda rampa vale $1$ em um erro ($u\le0$), cai para $0$ assim que uma previsão está correta por pelo menos a margem $\gamma$ ($u\ge\gamma$) e interpola linearmente no intervalo intermediário. Ela majora em toda parte a perda 0-1 e é $(1/\gamma)$-Lipschitz, como mostra a :numref:`fig_mdl-gen-ramp-margin`.

<!--en:3a4471fa-->
![A perda rampa $\phi_\gamma$ (azul) em função da margem $u=yf(\mathbf{x})$, juntamente com a perda 0-1 $\mathbf{1}\{u\le0\}$ (tracejada). As duas coincidem exceto em $0<u<\gamma$ (sombreado), região em que uma previsão está correta por menos do que a margem e a rampa desce com inclinação $-1/\gamma$.](../img/mdl-prob-gen-ramp-margin.svg)

<!--en:b17f9931-->
Escreva $\hat R_\gamma(\mathbf w)=\frac1n\sum_i\phi_\gamma(y_i\langle\mathbf w,\mathbf x_i\rangle)$ para a perda rampa empírica na amostra. Quando toda entrada satisfaz $\|\mathbf x\|\le r$, combinar o lema da contração com nossa proposição para classes lineares limita a complexidade da classe de perdas por $Br/(\gamma\sqrt n)$. Substituir isso na :eqref:`eq_mdl-rademacher-bound` produz uma *cota de margem*: com probabilidade de pelo menos $1-\delta$, simultaneamente para todo $\mathbf w$ com $\|\mathbf w\|\le B$,

<!--en:a1badb83-->
O lado esquerdo é a taxa verdadeira de erro de classificação, enquanto o lado direito é a perda rampa de treinamento somada a dois termos calculáveis. Para perceber a escala desses números, tome um cenário ilustrativo com $Br/\gamma=10$, $n=50{,}000$ e $\delta=0.05$ (escolhendo a razão em vez de medi-la em um conjunto de dados específico). O termo de complexidade vale $0.089$ e o termo de confiança vale $0.005$, totalizando $0.095$. Assim, com $B=10\gamma/r$ fixado de antemão, qualquer classificador linear da classe que separe seu conjunto de treinamento com margem $\gamma$ tem garantia, com 95% de confiança, de apresentar taxa verdadeira de erro inferior a $9.5\%$. Em contrapartida, forçar um modelo linear a ajustar rótulos aleatórios com margem $\gamma$ empurra $Br/\gamma$ para cima: acima de $Br/\gamma\approx10.6$, os dois termos de penalidade superam $0.1$ e, perto de $Br/\gamma\approx110$, apenas o termo de complexidade já atinge $1$, tornando vazia a cota.

<!--en:6129f6ce-->
### A Complexidade de Rademacher em Números

<!--en:4b2cb5ac-->
Como a :eqref:`eq_mdl-linear-rademacher` expressa a complexidade empírica de Rademacher de uma classe linear como uma norma euclidiana esperada, podemos estimá-la diretamente calculando a média sobre vetores aleatórios de sinais. Fazemos isso abaixo para 50 pontos de norma unitária em dimensões $d=2$, $20$ e $1{,}000$. Nossa análise de folga prevê uma estimativa cerca de 11% abaixo da cota $Br/\sqrt n=1/\sqrt{50}$ em duas dimensões, e a até cerca de 1% da cota assim que chegamos a vinte dimensões.

<!--en:90c584b1-->
A estimativa de Monte Carlo fica em torno de $0.125$ no plano e entre $0.139$ e $0.141$ em 20 e 1000 dimensões, colada à cota de $0.141$, exatamente como previsto. Aumentar a dimensão cinquenta vezes, de 20 para 1000, mantém inalterada a complexidade.

<!--en:6e331220-->
No extremo oposto do espectro encontra-se uma classe rica o bastante para *interpolar*, isto é, reproduzir exatamente qualquer atribuição de rótulos na amostra de treinamento. Considere mínimos quadrados sobre $p=2n$ características gaussianas padrão, em que a matriz de características $\boldsymbol\Phi\in\mathbb{R}^{n\times p}$ armazena como linhas os vetores de características dos $n$ pontos. Usando a pseudoinversa da :numref:`subsec_mdl-pseudoinverse`, a solução $\mathbf w=\boldsymbol\Phi^+\boldsymbol\varepsilon$ devolve o interpolante de norma mínima para cada vetor de sinais $\boldsymbol\varepsilon$, atingindo correlação igual a $1$ em todo padrão por construção. Nossa proposição informa quão grande precisa ser uma bola de pesos para conter todos esses ajustes: qualquer classe que interpole todo padrão de sinais precisa satisfazer $\widehat{\mathfrak R}_S\ge1$, enquanto a :eqref:`eq_mdl-linear-rademacher` a limita por $Br/\sqrt n$, de modo que toda bola contendo todos os interpolantes deve satisfazer $Br/\sqrt n\ge1$. Quão perto desse piso teórico chegam os ajustes reais? A seguir, ajustamos 2000 vetores aleatórios de sinais, comparamos as normas de seus pesos com a previsão teórica $\sqrt{n/(p-n-1)}$ (deduzida no Exercício :exref:`ex_mdl-concentration-generalization-fitting-random-signs`) e avaliamos $Br/\sqrt n$ para a menor bola que os engloba.

<!--en:3bee8755-->
Cada ajuste apresenta norma de pesos próxima de $1$, e as linhas de $\boldsymbol\Phi$ têm comprimento médio próximo de $\sqrt p=10$, colocando um ajuste típico em $\|\mathbf w\|r/\sqrt n\approx1.4$. Ao longo de 2000 padrões de sinais, a maior norma de pesos cai entre $1.3$ e $1.8$ e a linha mais longa entre $11$ e $12.5$, de modo que a bola que engloba todos os 2000 ajustes tem $Br/\sqrt n$ entre $2$ e $3$. Interpolar ruído puro exige, portanto, uma norma apenas 1.5 a 3 vezes acima do piso teórico: a cota linear $Br/\sqrt n$ permanece quase justa mesmo no regime em que deixa de ser informativa.

<!--en:7b58756d-->
A mesma aritmética aplica-se diretamente a redes neurais. Considere a classe de todos os classificadores que uma dada arquitetura pode representar. Sempre que o treinamento sobre sinais aleatórios $\boldsymbol\varepsilon$ encontra uma função que os reproduz em quase todos os pontos, o supremo na :eqref:`eq_mdl-rademacher` fica próximo de $1$ para esse $\boldsymbol\varepsilon$; se isso ocorrer para vetores típicos de sinais, a própria complexidade de Rademacher ficará próxima de $1$. Na :numref:`subsec_random_labels`, um MLP ajustou rótulos aleatórios em suas imagens de treinamento com erro zero, espelhando os experimentos de classificação de imagens de :citet:`zhang2021understanding`. (Esses experimentos testaram poucas rotulações com dez classes, constituindo evidência empírica e não uma demonstração formal.) O dobro da complexidade da classe de perdas fica então próximo de $1$, e a :eqref:`eq_mdl-rademacher-bound` permite qualquer erro de teste. Ainda assim, exatamente a mesma rede generaliza bem quando treinada em rótulos reais. O que quer que governe seu erro de teste é, portanto, invisível a qualquer cota de pior caso sobre toda a classe de funções: depende dos dados, do otimizador e da solução específica alcançada pelo treinamento. Para ver como isso funciona, passamos a um modelo em que a solução aprendida pode ser analisada em forma fechada.

<!--en:205cc8f0-->
## Interpolação e Dupla Descida

<!--en:9b28a140-->
Na :numref:`subsec_double_descent`, varremos a largura $h$ de uma rede cuja camada oculta permanecia congelada em sua inicialização aleatória. O erro de teste disparou em $h=n$, exatamente o limiar em que a interpolação tornou-se possível pela primeira vez e o menor valor singular da representação oculta colapsou, voltando a cair à medida que $h$ cresceu ainda mais. Aqui recriamos essa construção em dados sintéticos nos quais cada peça do mecanismo pode ser calculada explicitamente, acrescentando dois ingredientes ao relato do texto principal: uma fórmula fechada para os pesos ajustados em função dos valores singulares e uma decomposição do erro de teste entre a parcela causada pelo alvo verdadeiro e a parcela causada pelo ruído nos rótulos. As características são $\boldsymbol\phi(\mathbf x)=\mathrm{ReLU}(\mathbf V\mathbf x)$ com uma matriz aleatória congelada $\mathbf V$, arquitetura conhecida como modelo de *características aleatórias* :cite:`Rahimi.Recht.2007`, e ajustamos apenas a cabeça linear de saída $\mathbf w$. Leitores em uma primeira passagem podem pular esta parte sem perder o fio condutor do capítulo.

<!--en:40c58eab-->
### O Interpolante de Norma Mínima

<!--en:311f313e-->
Para entender por que o limiar de interpolação $p=n$ apresenta comportamento tão drástico, escrevamos a solução em forma fechada. Com $p$ características e $n$ pontos de treinamento, empilhe os vetores de características de treinamento como as linhas de $\boldsymbol\Phi\in\mathbb{R}^{n\times p}$ e ajuste $\mathbf w=\boldsymbol\Phi^+\mathbf y$. Abaixo de $p=n$, trata-se de mínimos quadrados ordinários; acima de $p=n$, é o interpolante de menor norma euclidiana.

<!--en:47cc6269-->
O interpolante de norma mínima não é uma escolha arbitrária dentre os muitos interpolantes: é justamente aquele que o treinamento encontra. O gradiente da perda quadrática, $\boldsymbol\Phi^\top(\boldsymbol\Phi\mathbf w-\mathbf y)$, é uma combinação dos vetores de características de treinamento, de modo que a descida de gradiente iniciada em $\mathbf w=\mathbf 0$ nunca sai do espaço linha de $\boldsymbol\Phi$. O único interpolante nesse espaço linha é $\boldsymbol\Phi^+\mathbf y$, e a descida de gradiente converge para ele sem nenhuma penalidade explícita sobre a norma. Essa preferência de um otimizador por uma solução específica dentre muitas que ajustam os dados igualmente bem é chamada de seu *viés implícito*.

<!--en:349521ab-->
A decomposição em valores singulares ilumina os três regimes: abaixo, exatamente em e acima do limiar. Suponha que $\boldsymbol\Phi$ tenha posto completo $q=\min(n,p)$ e decomposição em valores singulares $\boldsymbol\Phi=\sum_{i=1}^q\sigma_i\mathbf u_i\mathbf v_i^\top$, com $\sigma_1\ge\cdots\ge\sigma_q>0$. Então a solução via pseudoinversa é

<!--en:61f45455-->
Cada componente de $\mathbf y$ ao longo de um vetor singular esquerdo $\mathbf u_i$ é dividida por seu valor singular $\sigma_i$, de modo que o menor valor singular $\sigma_{\min}=\sigma_q$ atua como o amplificador mais intenso. Qualquer componente de $\mathbf y$ que caia ao longo de $\mathbf u_q$ entra em $\mathbf w$ amplificada por $1/\sigma_{\min}$, e essa amplificação atinge tanto o ruído nos rótulos quanto a parte do alvo verdadeiro mal aproximada pelas características.

<!--en:31217cda-->
Quando $p<n$, as previsões ajustadas $\boldsymbol\Phi\mathbf w$ simplesmente projetam $\mathbf y$ sobre o subespaço $p$-dimensional gerado pelos $\mathbf u_i$, deixando o restante como resíduo de treinamento. Em $p=n$, porém, essas $n$ direções geram todo o $\mathbb{R}^n$: o ajuste torna-se exato e não sobra resíduo para absorver a componente mal representada. Uma matriz aleatória quadrada de características ReLU é quase certamente invertível, mas raramente *bem* condicionada: seu menor valor singular costuma ser minúsculo e, pela análise do número de condicionamento da :numref:`subsec_mdl-condition-number`, a solução dispara ao longo de $\mathbf v_q$. Adicionar características além de $p=n$ confere à matriz folga adicional para gerar $\mathbb{R}^n$, fazendo $\sigma_{\min}$ voltar a subir.

<!--en:3f81429f-->
Acima do limiar, a norma da solução só pode diminuir conforme adicionamos características, desde que os conjuntos de características sejam encaixados (o modelo com $(p+1)$ características mantém todas as $p$ características anteriores e acrescenta mais uma). Isso decorre do argumento de preenchimento com zeros da :numref:`subsec_double_descent`: atribuir peso zero à nova característica transforma o interpolante de norma mínima com $p$ características em um interpolante válido com $(p+1)$ características de norma idêntica, de modo que a nova norma mínima não pode ser maior. Repare que essa monotonicidade apoia-se na interpolação exata. Abaixo de $p=n$, o ajuste de mínimos quadrados não interpola, e sua norma na verdade *cresce* com $p$: na varredura abaixo, ela sobe de cerca de $0.5$ em $p=2$ para quase $2$ em $p=15$.

<!--en:c33a0f68-->
Nossa cota para classes lineares sugere uma quantidade natural para acompanhar ao longo da varredura: o *produto de capacidade* $\|\mathbf w\|\cdot\max_i\|\boldsymbol\phi(\mathbf x_i)\|/\sqrt n$, que corresponde a $Br/\sqrt n$ para a menor bola contendo os pesos ajustados. Tomamo-lo emprestado puramente como diagnóstico, e não como cota formal, pois esta varredura utiliza perda quadrática em alvos ilimitados de regressão em vez de uma perda limitada de classificação. Acima do limiar, o raio das características cresce como $\sqrt p$ enquanto $\|\mathbf w\|$ encolhe, de modo que o comportamento líquido do produto não é óbvio de antemão.

<!--en:2e47432d-->
### Uma Varredura de Dupla Descida

<!--en:e42d6931-->
Observemos essas quantidades evoluírem juntas em um problema concreto. Sorteamos $n=40$ pontos de treinamento de um modelo professor linear $y=\langle\boldsymbol\beta,\mathbf x\rangle$ em $d=15$ dimensões, com $\|\boldsymbol\beta\|=1$ e ruído gaussiano nos rótulos de desvio padrão $0.1$. Construímos características aleatórias ReLU encaixadas e ajustamos a cabeça linear via `pinv`, obtendo mínimos quadrados abaixo de $p=40$ e o interpolante de norma mínima acima dele. Varremos $p$ de $2$ a $400$, incluindo $p=39$, $40$ e $41$ para resolver com nitidez o pico no limiar. Em cada $p$, registramos o MSE de teste, o MSE de treinamento, $\|\mathbf w\|$, $\sigma_{\min}$ e o produto de capacidade, junto com as duas componentes do erro de teste analisadas na :numref:`subsec_mdl-benign-overfitting`: a *parte limpa* (o erro de teste ao ajustar rótulos sem ruído) e a *parte de ruído* (o erro de teste adicional injetado pelo ruído nos rótulos). Tomar medianas ao longo de 20 execuções independentes mantém legíveis as curvas.

<!--en:0fc6fdc4-->
A figura abaixo traça os gráficos das medianas do MSE de teste, da norma da solução e do produto de capacidade em eixos logarítmicos.

<!--en:8540aa71-->
A tabela abaixo imprime o detalhamento completo em sete contagens representativas de características. Suas duas últimas colunas pertencem à :numref:`subsec_mdl-benign-overfitting`, e a última linha reporta o baseline clássico que ajusta mínimos quadrados diretamente sobre as entradas brutas.

<!--en:72a78b8b-->
A tabela lê-se melhor em três regimes: abaixo do limiar, no limiar e além dele.

<!--en:94b8a861-->
*Abaixo do limiar*, o modelo comporta-se de maneira clássica, com menos parâmetros do que pontos de treinamento. Seu erro de teste cai inicialmente de cerca de $1$ em $p=2$ para cerca de $0.65$–$0.85$ perto de $p=15$, voltando depois a subir conforme $p$ se aproxima de $40$, descrevendo a familiar curva clássica em U. Duas ressalvas são essenciais antes de compararmos qualquer coisa com esse regime. Primeiro, mesmo em seu melhor ponto, esse ajuste clássico é fraco: os alvos têm variância $1$ (o erro de prever sempre zero), de modo que o mínimo da curva em U elimina no máximo cerca de um terço da variância. Segundo, existe um modelo clássico muito superior. Como o modelo professor verdadeiro é linear nas 15 entradas brutas, mínimos quadrados ordinários diretamente sobre essas entradas brutas têm erro de teste esperado $0.01\cdot15/(40-15-1)\approx0.006$ (a variância do ruído multiplicada por $d/(n-d-1)$ para $d=15$), confirmado pela última linha da saída. O modelo de características aleatórias parte em desvantagem por construção: precisa reconstruir uma função linear a partir de cristas ReLU, e quarenta pontos são insuficientes demais para isso.

<!--en:2a9de28e-->
*No limiar*, três colunas movem-se em compasso. O erro de treinamento despenca de alguns múltiplos de $10^{-3}$ em $p=38$ para cerca de $10^{-28}$, interpolação exata até a precisão de ponto flutuante. Simultaneamente, o menor valor singular cai para cerca de $0.01$–$0.04$, várias vezes menor do que em $p=38$ ou $p=42$. Como a :eqref:`eq_mdl-svd-interpolant` divide por $\sigma_{\min}$, a solução explode: $\|\mathbf w\|$ salta para a faixa entre $10$ e $30$, e o MSE de teste dispara para entre $10$ e $70$, uma a duas ordens de grandeza acima do mínimo da curva em U. Esses intervalos são amplos porque o pico tem cauda pesada, tal como ocorre em uma matriz gaussiana quadrada para a qual $\mathbb{E}[1/\sigma_{\min}^2]=\infty$; mesmo uma mediana sobre 20 execuções oscila visivelmente de uma rodada para outra.

<!--en:4046b56c-->
*Além do limiar*, tudo o que havia disparado volta a cair. O menor valor singular recupera-se para cerca de $2.8$ em $p=400$. Como garante o argumento de preenchimento com zeros, $\|\mathbf w\|$ declina monotonicamente em cada execução (não apenas nas medianas), chegando a cerca de $0.4$. O MSE de teste acompanha essa queda, descendo para cerca de $0.2$ em $p=80$ e $0.04$–$0.07$ em $p=400$. Enquanto isso, uma coluna silencia por completo: o erro de treinamento permanece em zero (até a precisão de ponto flutuante) em todo ponto além de $p=40$, de modo que nenhum critério baseado na perda de treinamento consegue distinguir $p=42$ de $p=400$, embora seus erros de teste difiram por mais de uma ordem de grandeza. Já a norma da solução, $\sigma_{\min}$ e o produto de capacidade distinguem ambos com clareza.

<!--en:e1f9c350-->
O que essa varredura efetivamente demonstra, afinal? Menos do que a curva dramática pode sugerir à primeira vista. Dentro da família encaixada de características aleatórias, o modelo mais largo supera todos os mais estreitos — inclusive o melhor modelo subparametrizado — por cerca de um fator de dez, mesmo muito além do ponto em que memoriza todo o ruído nos rótulos. Trata-se de um fenômeno genuíno e surpreendente. Ainda assim, ele continua perdendo para mínimos quadrados ordinários sobre as entradas brutas por outro fator de dez. Saber se um modelo interpolante pode superar um modelo pequeno bem especificado é outra pergunta, e aqui a resposta é não.

<!--en:8fd4a639-->
O produto de capacidade atinge o pico entre cerca de 10 e 35 em $p=40$ e recua para cerca de $1.2$–$1.3$ em $p=400$. Ele espelha o formato da curva de teste, mas não devemos confundi-lo com um certificado de generalização: nenhum teorema desta seção cobre perda quadrática ilimitada, o produto não é invariante a reescalonamentos dos alvos, e $B$ foi lido da solução ajustada em vez de fixado antes de observar os dados.

<!--en:206b889c-->
Por fim, repare que o ruído nos rótulos *não* é o que causa o pico. Reexecutar a varredura com `noise = 0` produz um pico quase da mesma altura, e a tabela mostra o motivo: em $p=40$, a parte limpa do erro de teste já supera a parte de ruído, tipicamente várias vezes. Como um modelo professor linear não pode ser escrito como combinação finita de características ReLU, o erro de aproximação ao longo de $\mathbf u_q$ é justamente o que $\sigma_{\min}$ divide. Se substituirmos o modelo professor por uma combinação linear exata dos dez primeiras características e removermos o ruído, o pico desaparece por completo (Exercício :exref:`ex_mdl-generalization-bounds-square-case`).

<!--en:fdd6b019-->
### Sobreajuste Benigno

<!--en:f1bc5ab2-->
Resta um enigma. Em $p=400$, o modelo interpola cada rótulo ruidoso de treinamento com resíduo zero e, ainda assim, alcança o menor erro de teste da varredura. Por que ajustar o ruído causa tão pouco dano ali?

<!--en:9e2591f8-->
Podemos responder a isso decompondo o erro de teste em duas partes calculáveis. Escreva os rótulos ruidosos de treinamento como $\mathbf y=\mathbf y_0+\boldsymbol\xi$, em que $\mathbf y_0$ são os rótulos sem ruído e $\boldsymbol\xi$ é ruído independente com variância $\sigma_\xi^2=0.01$ por exemplo. Pela linearidade da pseudoinversa, $\mathbf w=\boldsymbol\Phi^+\mathbf y_0+\boldsymbol\Phi^+\boldsymbol\xi$, de modo que as previsões de teste separam-se em $\boldsymbol\Phi_{\mathrm{te}}\boldsymbol\Phi^+\mathbf y_0+\boldsymbol\Phi_{\mathrm{te}}\boldsymbol\Phi^+\boldsymbol\xi$. Como $\boldsymbol\xi$ tem média zero, o termo cruzado anula-se em esperança, deixando uma decomposição exata do MSE esperado de teste sobre $n_{\mathrm{te}}$ pontos de teste:

<!--en:759513ff-->
As colunas `clean` e `noise` de nossa tabela imprimem esses dois termos. Em $p=40$, a parte de ruído fica aproximadamente entre $1$ e $4$ (cem vezes ou mais a variância $0.01$ do ruído nos rótulos), e a parte limpa é maior ainda. Já em $p=42$, a parte de ruído cai para alguns décimos, em $p=80$ para cerca de $0.02$ e em $p=400$ para pouco abaixo de $0.01$. No mesmo trecho, a parte limpa recua de cerca de 8–60 no pico para cerca de $0.05$ em $p=400$, de modo que a maior parte do ganho além do limiar vem de aproximar melhor o alvo.

<!--en:24508430-->
Por que dividir por valores singulares pequenos — exatamente o mecanismo que criou o pico em $p=40$ — torna-se quase inofensivo em $p=400$? Pela :eqref:`eq_mdl-svd-interpolant`, uma componente de ruído ao longo de $\mathbf u_i$ entra nos pesos escalonada por $1/\sigma_i$ ao longo de $\mathbf v_i$ e desloca uma previsão de teste na proporção da componente da característica de teste ao longo de $\mathbf v_i$. Usando $\|\boldsymbol\Phi_{\mathrm{te}}\boldsymbol\Phi^+\|_F^2=\sum_i\|\boldsymbol\Phi_{\mathrm{te}}\mathbf v_i\|^2/\sigma_i^2$ junto com $\sigma_i^2=\|\boldsymbol\Phi\mathbf v_i\|^2$, a parte de ruído para $p\ge n$ assume a forma esclarecedora

<!--en:d7d7a973-->
isto é, a variância do ruído multiplicada pela razão média entre a energia quadrática média das características de teste e a energia quadrática média das características de treinamento ao longo de cada direção singular direita $\mathbf v_i$. Um valor singular minúsculo $\sigma_i$ só causa problemas quando entradas de teste carregam energia substancial nessa mesma direção. Em $p=n$, um $\sigma_{\min}$ minúsculo é um acidente particular dos quarenta pontos de treinamento: ao longo de $\mathbf v_q$, as características de teste costumam ser milhares de vezes maiores em média quadrática do que as características de treinamento. Em $p=400$, em contrapartida, um $\sigma_i$ pequeno assinala uma direção na qual as características são pequenas tanto para pontos de treinamento quanto para pontos de teste. As duas últimas colunas da tabela confirmam isso: `ratio_q` (ao longo de $\mathbf v_q$) vale apenas cerca de $2$, e `ratio` (média sobre todas as direções) fica ligeiramente abaixo de $1$, de modo que o denominador pequeno é cancelado por um numerador pequeno. É nesse sentido que o sobreajuste é chamado *benigno*. Repare que benigno significa *limitado*, e não nulo: em $p=400$, as previsões ainda carregam aproximadamente a variância de um único rótulo ruidoso de treinamento.

<!--en:2c3e834c-->
:citet:`Bartlett.Long.Lugosi.Tsigler.2020` tornam esse fenômeno preciso para regressão linear por meio de dois postos efetivos da matriz de covariância das entradas, que o Exercício :exref:`ex_mdl-concentration-generalization-benign-spectra` calcula diretamente. Em redes neurais profundas, as próprias características são aprendidas e seu espectro evolui ao longo do treinamento, de modo que uma teoria de primeiros princípios capaz de prever o erro de teste de uma rede treinada permanece fora de alcance. Toda cota formal vista nesta seção cobre a pior função de uma classe escolhida antes de observar os dados, ao passo que o preditor que colocamos em uso é a solução específica encontrada por um otimizador. Preencher essa lacuna, com garantias que dependam do algoritmo e dos dados em vez de apenas da classe de funções, é a grande questão em aberto deixada por esta seção.

<!--en:30ac03ff-->
## Resumo

<!--en:ef788a32-->
Uma cota de concentração para uma única função fixada antes dos dados não cobre um modelo escolhido por ter obtido o melhor escore na amostra. A convergência uniforme fecha essa lacuna limitando simultaneamente o erro de estimação de todas as funções da classe. Para uma classe finita $\mathcal F$, a desigualdade de Hoeffding e a cota da união alcançam isso ao custo de $\log|\mathcal F|/(2t^2)$ exemplos adicionais na tolerância $t$. Para classes infinitas, a simetrização com uma amostra fantasma reduz o desvio de pior caso à correlação com sinais aleatórios, somando ao risco empírico o dobro da complexidade de Rademacher da classe de perdas. Para modelos lineares com norma limitada ($\|\mathbf w\|_2\le B$, $\|\mathbf x_i\|_2\le r$), essa complexidade vale no máximo $Br/\sqrt n$, independentemente da dimensão. A convergência uniforme atinge sua fronteira em classes flexíveis o suficiente para interpolar padrões arbitrários de sinais, como redes profundas que ajustam rótulos aleatórios, caso em que a cota torna-se vazia. Nossa varredura com características aleatórias ilustra por que a generalização ainda pode prosperar nesse regime: o erro de teste dispara onde $\sigma_{\min}$ colapsa e recua à medida que o interpolante de norma mínima encolhe — propriedades da solução aprendida, e não de toda a classe de funções.

<!--en:2294243a-->
## Exercícios

<!--en:a03642eb-->
1. **Desigualdade de McDiarmid.** ● A desigualdade de :citet:`McDiarmid.1989`
   estende a de Hoeffding de somas para funções com *diferenças limitadas*.
   Suponha que alterar apenas o argumento de índice $i$ de $g(x_1,\ldots,x_n)$
   desloque seu valor em no máximo $c_i$, e que $X_1,\ldots,X_n$ sejam
   independentes. Então

   $$P\bigl(g(X_1,\ldots,X_n)-\mathbb{E}[g(X_1,\ldots,X_n)]\ge t\bigr)\le\exp\left(-\frac{2t^2}{\sum_{i=1}^n c_i^2}\right),$$

   valendo a mesma cota para a cauda inferior. Aceite esse enunciado sem demonstração;
   sua prova utiliza martingais.
    1. Recupere a partir dele a desigualdade de Hoeffding para a média de termos independentes
       $X_i\in[a_i,b_i]$.
    1. Seja $\Phi(S)=\sup_{g\in\mathcal G}\bigl(R(g)-\hat R_S(g)\bigr)$ para uma
       classe de perdas $\mathcal G$ com valores em $[0,1]$. Mostre que $\Phi$ tem
       diferenças limitadas $c_i=1/n$. Combine a desigualdade de McDiarmid com a
       cota de simetrização $\mathbb{E}_S[\Phi(S)]\le 2\mathfrak R_n(\mathcal G)$
       do texto e deduza a :eqref:`eq_mdl-rademacher-bound`.
    1. Para dados em $[0,1]$, a média amostral tem diferenças limitadas $1/n$.
       Construa uma amostra de tamanho ímpar $n$ em $[0,1]$ na qual alterar um único
       ponto desloque a mediana amostral em $1$. O que isso implica sobre usar a
       desigualdade de McDiarmid para colocar uma barra de erro na estimativa bootstrap
       da mediana na :numref:`sec_mdl-statistics`?
   :exlabel:`ex_mdl-concentration-generalization-mcdiarmid-s-inequality`

<!--en:89033090-->
1. **Lema de Massart e bolas $\ell_1$.** ● O lema de Massart para classes finitas
   e a complexidade de Rademacher de classes lineares limitadas em $\ell_1$
   repousam sobre uma mesma cota para o máximo esperado de variáveis subgaussianas.
    1. Sejam $Z_1,\ldots,Z_N$ variáveis centradas e subgaussianas com proxy de variância
       $\sigma^2$, isto é,
       $\mathbb{E}[e^{\lambda Z_j}]\le e^{\lambda^2\sigma^2/2}$ para todo
       $\lambda$, mas não necessariamente independentes. Mostre que
       $\mathbb{E}[\max_j Z_j]\le\sigma\sqrt{2\log N}$ limitando
       $e^{\lambda \mathbb{E}[\max_j Z_j]}$ por $\sum_j \mathbb{E}[e^{\lambda Z_j}]$ e
       otimizando sobre $\lambda>0$. Deduza o lema de Massart,
       $\widehat{\mathfrak R}_S(\mathcal F)\le\sqrt{2\log|\mathcal F|/n}$,
       para uma classe finita com valores em $[-1,1]$.
    1. Sejam $\mathcal F=\{\mathbf x\mapsto\langle\mathbf w,\mathbf x\rangle:
       \|\mathbf w\|_1\le B\}$ e $\|\mathbf x_i\|_\infty\le r$ para todo $i$.
       Siga a demonstração da :eqref:`eq_mdl-linear-rademacher`, usando a
       dualidade $\sup_{\|\mathbf w\|_1\le B}\langle\mathbf w,\mathbf
       v\rangle=B\|\mathbf v\|_\infty$ no lugar de Cauchy–Schwarz, e mostre
       que $\widehat{\mathfrak R}_S(\mathcal F)\le Br\sqrt{2\log(2d)/n}$.
       Por que a dimensão $d$ passa agora a comparecer, e por que apenas logaritmicamente?
    1. Suponha que as entradas pertençam a $\{-1,+1\}^d$ e que o vetor alvo de pesos
       tenha $k$ elementos não nulos, cada um igual a $\pm1$. Compare a cota
       do item (b) com a :eqref:`eq_mdl-linear-rademacher`, usando em cada uma o menor
       raio $B$ que contém o alvo. Para quais valores de $k$ a cota $\ell_1$
       é menor quando $d=10^4$?
   :exlabel:`ex_mdl-concentration-generalization-massart-l1`

<!--en:0eb0b0ad-->
1. **Cota de margem.** ● Seja $\mathcal F=\{\mathbf x\mapsto\langle\mathbf
   w,\mathbf x\rangle:\|\mathbf w\|_2\le B\}$ com $\|\mathbf x\|_2\le r$,
   sejam os rótulos $y\in\{-1,+1\}$ e seja a perda rampa
   $\phi_\gamma(u)=\min\{1,\max\{0,1-u/\gamma\}\}$ com $\gamma>0$ fixo
   atuando sobre a margem $u=yf(\mathbf x)$.
    1. Mostre que $\phi_\gamma(yf(\mathbf x))$ é pelo menos igual à perda 0-1
       $\mathbf 1\{yf(\mathbf x)\le 0\}$ e que $\phi_\gamma$ é
       $(1/\gamma)$-Lipschitz. Mostre que multiplicar cada previsão
       $f(\mathbf x_i)$ por um rótulo fixo $y_i$ mantém inalterada
       $\widehat{\mathfrak R}_S(\mathcal F)$.
    1. Combine o item (a), o lema da contração :eqref:`eq_mdl-contraction`,
       a :eqref:`eq_mdl-rademacher-bound` e
       a :eqref:`eq_mdl-linear-rademacher` para obter a :eqref:`eq_mdl-margin-bound`.
       Para $n=50{,}000$ e $\delta=0.05$, encontre a maior razão $Br/\gamma$
       para a qual os termos de complexidade e de confiança somados permanecem abaixo de
       $0.1$.
    1. A cota vale para um raio $B$ fixado antes do sorteio dos dados,
       ao passo que a norma de um vetor de pesos treinado só é conhecida depois.
       Aplique a cota com raio $B_j=2^j$ e nível de falha
       $\delta_j=\delta/(j(j+1))$ para todo $j\ge1$, tomando uma cota da união
       sobre $j$. Enuncie a cota resultante para um vetor de pesos com
       $\|\mathbf w\|>1$ escolhido após observar os dados. Mostre que a liberdade
       de escolher o raio custa no máximo um fator $2$ no termo de complexidade
       e um termo adicional da ordem de $\sqrt{\log\log\|\mathbf w\|/n}$.
   :exlabel:`ex_mdl-concentration-generalization-margin-bound`

<!--en:4f5adf8b-->
1. [code] **Ajustando sinais aleatórios.** ● A segunda célula da
   :numref:`subsec_mdl-coin-flips-code` ajusta $2{,}000$ vetores de sinais
   $\boldsymbol\varepsilon\in\{-1,+1\}^n$ via
   $\mathbf w=\boldsymbol\Phi^+\boldsymbol\varepsilon$ sobre $p=2n$ características
   gaussianas padrão e mede as normas dos ajustes.
    1. Sejam $p<n$ e $\boldsymbol\Phi$ de posto coluna completo. Mostre que
       a correlação $\frac1n\sum_i\varepsilon_i(\boldsymbol\Phi\mathbf w)_i$
       tem esperança $p/n$ sobre os sinais. A matriz
       $\boldsymbol\Phi\boldsymbol\Phi^+$ é uma projeção.
    1. Sejam $p>n$, $r$ a maior norma de linha de $\boldsymbol\Phi$ e
       $B$ grande o suficiente para que a classe $\{\|\mathbf w\|\le B\}$
       contenha um interpolante de todo vetor de sinais. Explique por que
       $Br/\sqrt n$ não pode então ser menor que $1$. Para uma matriz gaussiana padrão
       $\boldsymbol\Phi$ com $p>n+1$, vale
       $\mathbb{E}[(\boldsymbol\Phi\boldsymbol\Phi^\top)^{-1}]=\mathbf I_n/(p-n-1)$.
       Use essa identidade para prever o valor típico de $\|\mathbf w\|$, bem como o
       valor típico de $\|\mathbf w\|$ multiplicado por uma norma típica de linha de
       $\boldsymbol\Phi$ dividida por $\sqrt n$, em função de $p$ e
       $n$.
    1. Reexecute a célula com $n=50$ para $p\in\{10,25,45,55,100,400,1000\}$
       (para $p<n$, imprima a correlação em vez da norma) e compare
       com os itens (a) e (b). O que acontece com o valor de capacidade do item (b) quando
       $p\to\infty$, e por que a versão com a maior norma de linha permanece
       acima de $1$?
   :exlabel:`ex_mdl-concentration-generalization-fitting-random-signs`

<!--en:dbecd714-->
1. [code] **Ataque ao placar.** ●● Um placar público reporta a perda 0-1 de
   cada vetor submetido de rótulos em um conjunto retido de $n=4{,}000$ exemplos com
   rótulos $\mathbf y\in\{0,1\}^n$. O *ataque por boosting* de
   :citet:`Blum.Hardt.2015` não usa conhecimento algum da tarefa: submeta $k$
   vetores de rótulos uniformemente aleatórios, mantenha aqueles com perda reportada de no máximo
   $\tfrac12$ e submeta seu voto majoritário coordenada a coordenada. Em dados novos,
   o voto majoritário tem perda $\tfrac12$.
    1. Implemente o ataque para $\mathbf y$ uniformemente aleatório e
       $k\in\{10,30,100,300,1000,3000\}$, registrando a perda reportada do
       voto majoritário. Compare sua distância até $\tfrac12$ com o
       desvio permitido pela :eqref:`eq_mdl-finite-class` para um
       conjunto pré-registrado de $k+1$ modelos em $\delta=0.05$. A partir de qual $k$
       o ataque excede esse desvio, e qual hipótese da
       proposição ele viola?
    1. :citet:`Blum.Hardt.2015` demonstram que a perda reportada é
       $\tfrac12-\Omega(\sqrt{k/n})$, mas não explicitam a constante. Deduza-a
       heuristicamente por aproximações gaussianas: estime o excesso esperado
       de concordância com $\mathbf y$ de um vetor mantido e, em seguida, a
       probabilidade de a maioria de cerca de $k/2$ tais vetores acertar
       uma dada coordenada. Compare a constante com as medições
       do item (a).
    1. O mecanismo *Ladder* de :citet:`Blum.Hardt.2015` só divulga um novo
       escore quando uma submissão supera o melhor escore já divulgado por mais
       do que um passo $\eta$, arredondando-o para um múltiplo de $\eta$, e caso contrário
       repete o escore anterior. Contra o Ladder, o atacante só consegue
       manter os vetores que reduziram o escore divulgado. Implemente ambos para
       $\eta\in\{0.005,0.01\}$ e $k\in\{100,1000,3000\}$. Quão abaixo de
       $\tfrac12$ chega agora o voto majoritário, e como isso se compara
       ao desvio do item (a)?
   :exlabel:`ex_mdl-concentration-generalization-leaderboard-attack`

<!--en:dcb17416-->
1. [code] **O caso quadrado.** ● Utilize a varredura do experimento de dupla descida
   na :numref:`subsec_mdl-double-descent-example`.
    1. Mostre, a partir das normas armazenadas, que a monotonicidade por encaixamento falha abaixo
       do limiar, e explique por que o argumento de preenchimento com zeros não se aplica
       nesse regime.
    1. Em $p=n$, decomponha $\mathbf w$ segundo a :eqref:`eq_mdl-svd-interpolant`.
       Reporte, como mediana ao longo das execuções, o coeficiente
       $|\langle\mathbf u_n,\mathbf y\rangle|/\sigma_{\min}$ da menor
       direção singular ao lado de $\|\mathbf w\|$. Que fração da norma
       essa única direção concentra?
    1. Reexecute a varredura com `noise = 0`. Em seguida, substitua o modelo professor por um alvo
       $y=\langle\mathbf c,\boldsymbol\phi_{1:10}(\mathbf x)\rangle$ que seja uma
       combinação exata das dez primeiras características, com $\|\mathbf c\|=1$
       e sem ruído. Descreva as duas curvas. Em cada caso, o que
       $\sigma_{\min}$ divide? Por que o interpolante de norma mínima torna-se
       *pior* conforme características são adicionadas quando o alvo utiliza apenas dez deles?
    1. Adicione ruído nos rótulos com desvio padrão $0.1$ ao alvo do item (c).
       Onde o erro de teste é agora mais alto, como o pico se compara à
       variância do ruído e onde o erro é mais baixo?
   :exlabel:`ex_mdl-generalization-bounds-square-case`

<!--en:149b7556-->
1. [extended] **Espectros benignos.** ●●
   :citet:`Bartlett.Long.Lugosi.Tsigler.2020` caracterizam quando o interpolante de norma mínima em regressão linear apresenta
   pequeno excesso de risco, o mecanismo que a
   :numref:`subsec_mdl-benign-overfitting` descreve em palavras. Sejam
   $\mathbf x\sim\mathcal N(\mathbf 0,\boldsymbol\Sigma)$ com
   $\boldsymbol\Sigma=\operatorname{diag}(\lambda_1,\ldots,\lambda_p)$ e
   $\lambda_1\ge\lambda_2\ge\cdots$,
   $y=\langle\boldsymbol\theta^*,\mathbf x\rangle+\xi$ com
   $\xi\sim\mathcal N(0,\sigma^2)$, empilhe $n<p$ entradas de treinamento em
   $\mathbf X\in\mathbb R^{n\times p}$ e defina
   $\hat{\boldsymbol\theta}=\mathbf X^+\mathbf y$. O excesso de risco é
   $(\hat{\boldsymbol\theta}-\boldsymbol\theta^*)^\top\boldsymbol\Sigma
   (\hat{\boldsymbol\theta}-\boldsymbol\theta^*)$.
    1. Mostre que sua esperança sobre o ruído é a soma de um termo de viés
       $\boldsymbol\theta^{*\top}(\mathbf I-\mathbf P)\boldsymbol\Sigma
       (\mathbf I-\mathbf P)\boldsymbol\theta^*$, em que
       $\mathbf P=\mathbf X^+\mathbf X$, e um termo de variância
       $\sigma^2\operatorname{tr}\bigl((\mathbf X^+)^\top\boldsymbol\Sigma
       \mathbf X^+\bigr)$. Implemente ambos os termos; não é necessário conjunto de teste.
    1. Os postos efetivos do artigo são
       $\rho_k=\sum_{i>k}\lambda_i/\lambda_{k+1}$ e
       $\varrho_k=\bigl(\sum_{i>k}\lambda_i\bigr)^2/\sum_{i>k}\lambda_i^2$. Sendo
       $k^*$ o menor $k$ tal que $\rho_k\ge bn$, o termo de variância tem
       ordem $\sigma^2(k^*/n+n/\varrho_{k^*})$ a menos de constantes; tome $b=1$. Use
       $n=100$, $\sigma=1$, cinco direções fortes com $\lambda_i=1$ que
       contenham um $\boldsymbol\theta^*$ de norma unitária, e $q$ direções fracas
       com $\lambda_i=1/q$ cada, para $q\in\{100,300,10^3,3\cdot10^3,10^4\}$.
       Compare a variância medida com $\sigma^2(k^*/n+n/\varrho_{k^*})$. O que
       acontece em $q=100$, e por quê?
    1. Repita com espectros em lei de potência $\lambda_i=i^{-\alpha}$ truncados em
       $p=40n$, para $\alpha\in\{0.5,1,2\}$, $\boldsymbol\theta^*=\mathbf e_1$
       e $n\in\{50,100,200,400\}$. Para quais espectros o excesso de risco
       diminui com $n$? Nos demais, falha o viés ou a variância,
       e como $\rho_0/n$, $k^*/n$ e $n/\varrho_{k^*}$ evidenciam isso?
   :exlabel:`ex_mdl-concentration-generalization-benign-spectra`

<!--en:ff65f71d-->
1. **Normas, não larguras: uma rede de duas camadas.** ●● Sejam
   $\mathcal F_1=\{\mathbf x\mapsto\mathrm{ReLU}(\langle\mathbf v,\mathbf x\rangle):\|\mathbf v\|_2\le B_2\}$
   e
   $\mathcal F_2=\{\mathbf x\mapsto\sum_{j=1}^hw_j\,\mathrm{ReLU}(\langle\mathbf v_j,\mathbf x\rangle):\|\mathbf w\|_1\le B_1,\ \|\mathbf v_j\|_2\le B_2\}$,
   sobre pontos com $\|\mathbf x_i\|\le r$.
    1. Mostre que $\widehat{\mathfrak R}_S(\mathcal F_1)\le B_2r/\sqrt n$.
    1. Mostre que $\mathcal F_2$ está contida em $B_1$ vezes a envoltória convexa de
       $\mathcal F_1\cup(-\mathcal F_1)$, e que tomar a envoltória convexa de uma
       classe não altera sua complexidade empírica de Rademacher. Dica:
       $\sum_jw_jf_j=\|\mathbf w\|_1\sum_j\frac{|w_j|}{\|\mathbf w\|_1}(\pm f_j)$.
    1. Usando $0\in\mathcal F_1$, mostre que
       $\mathbb{E}_{\boldsymbol\varepsilon}\sup_{f\in\mathcal F_1}|\sum_i\varepsilon_if(\mathbf x_i)|\le2n\,\widehat{\mathfrak R}_S(\mathcal F_1)$,
       e conclua que $\widehat{\mathfrak R}_S(\mathcal F_2)\le2B_1B_2r/\sqrt n$.
    1. A largura $h$ não aparece na cota. O que a cota diz
       sobre decaimento de pesos em ambas as camadas? Por que ela não explica o
       experimento com rótulos aleatórios da :numref:`subsec_random_labels`?
   :exlabel:`ex_mdl-generalization-bounds-two-layer-norm-bound`

<!--en:05c394e3-->
[Discussões](https://d2l.discourse.group/t/36863)

<!--en:30f784c5-->
Cotas de Generalização, Simetrização e Complexidade de Rademacher<br>**convergência uniforme · cota da união · simetrização por amostra fantasma · complexidade de Rademacher · cotas de margem · dupla descida e sobreajuste benigno**

<!--en:dcb2c367-->
::: {.slide title="A Melhor entre 1000 Moedas Justas Apresenta 66 Caras"}

<!--en:81f68873-->
[Motivação e Viés de Seleção]{.kicker}

<!--en:dc098f08-->
- **Uma moeda designada de antemão ($m = 100$ lançamentos):** pela desigualdade de Hoeffding, uma única moeda justa cai em $50 \pm 13.6$ caras ($[37, 63]$) com pelo menos $95\%$ de probabilidade ($99.3\%$ exatos).

<!--en:67fec8a6-->
- **Selecionando a vencedora entre $k = 1{,}000$ moedas justas:** embora cada moeda individual exceda $63$ caras com probabilidade de apenas $0.0033$, entre $1{,}000$ moedas espera-se que cerca de $3.3$ cruzem esse limiar.

<!--en:464dbc26-->
- **Pura flutuação parece sinal:** a moeda vencedora apresenta tipicamente **$66$ caras** ($[64, 69]$ em $90\%$ das repetições), mesmo sendo todas as moedas completamente justas.

<!--en:d3f8992d-->
::: {.slide title="Simulando a Maldição do Vencedor na Seleção de Modelos"}

<!--en:63718f6d-->
[Verificação Empírica]{.kicker}

<!--en:3a274c7d-->
Repetir $2{,}000$ vezes o experimento das $1{,}000$ moedas mostra que a faixa de confiança de $95\%$ para moeda única falha quase sempre ($96\%\text{--}97\%$) quando aplicada à vencedora escolhida a posteriori:

<!--en:a07ccea9-->
- **Conjuntos de validação são torneios de moedas:** cada configuração de hiperparâmetros ou checkpoint de treinamento é uma moeda, e cada exemplo de validação é um lançamento.

<!--en:5a42a8cb-->
- **Invertendo a ordem entre escolha e amostragem:** quando escolhemos $\hat{f} = \operatorname{argmin}_{f \in \mathcal{F}} \hat{R}_S(f)$ *após* ver a amostra $S$, colhemos sistematicamente a flutuação descendente mais favorável.

<!--en:e6cfd0f2-->
::: {.slide title="Da Concentração Pontual à Convergência Uniforme"}

<!--en:0c02929b-->
[O Supremo sobre uma Classe de Funções]{.kicker}

<!--en:a10bcbcd-->
- **Por que cotas pontuais falham:** como $\hat{f} = \operatorname{argmin}_{f \in \mathcal{F}} \hat{R}_S(f)$ depende de $S$, ela seleciona sistematicamente a maior depressão no risco empírico.

<!--en:7408f311-->
- **Remédio da convergência uniforme:** limitar o supremo sobre todas as $f \in \mathcal{F}$ simultaneamente certifica todas as candidatas, inclusive $\hat{f}(S)$.

<!--en:8f014ddb-->
::: {.slide title="Classes Finitas de Funções e a Cota da União"}

<!--en:31179a44-->
[Custo Logarítmico da Busca]{.kicker}

<!--en:ccfb2568-->
- **Penalidade logarítmica pela busca:** sob a cauda exponencial de Hoeffding, buscar entre $\lvert\mathcal{F}\rvert$ modelos fixos em $n = 10{,}000$ exemplos alarga suavemente a faixa de $95\%$ de $\pm 1.36\%$ ($1$ modelo) para $\pm 2.38\%$ ($2{,}000$ modelos) e $\pm 2.96\%$ ($10^6$ modelos).

<!--en:fe5849fc-->
- **Caudas polinomiais colapsam:** sob a cauda $1/n$ de Chebyshev, uma cota da união sobre $2{,}000$ modelos produz uma cota vazia de $\pm 100\%$.

<!--en:a9fd9b2e-->
::: {.slide title="Armadilha: Placares Adaptativos Quebram a Cota da União"}

<!--en:e7a166e0-->
[Consultas Não Adaptativas vs. Adaptativas]{.kicker}

<!--en:f46833e8-->
- **Conjunto não adaptativo ($\sqrt{\log k / n}$):** fixar todas as $k$ candidatas *antes* de observar os escores retidos preserva a cota logarítmica da união mesmo para $k = 10^6$.

<!--en:dab51e40-->
- **Ataque adaptativo de Blum–Hardt ($\sqrt{k / n}$):** inspecionar o placar após cada consulta permite a um atacante submeter $k$ vetores aleatórios de cara ou coroa, manter aqueles com erro $\le 1/2$ e tomar seu voto majoritário — levando o erro retido a $\frac{1}{2} - \Omega(\sqrt{k/n})$ enquanto o erro verdadeiro permanece em $50\%$.

<!--en:b9e878a6-->
::: {.slide title="Complexidade de Rademacher: Correlação com Ruído de Moeda"}

<!--en:5d7ff5c0-->
[Medindo Classes Infinitas de Funções]{.kicker}

<!--en:2a1ad40f-->
- **Medida operacional de riqueza:** mede quão bem $\mathcal{F}$ consegue alinhar-se a sinais aleatórios de moeda $\varepsilon_i \in \{\pm 1\}$ nas entradas observadas $S$.

<!--en:1bd004a0-->
- **Três patamares de capacidade:** classe unitária $\{f\}$ tem $\widehat{\mathfrak{R}}_S = 0$; duas constantes $\{\pm 1\}$ têm $\mathbb{E}|\bar{\varepsilon}| \approx \sqrt{2/(\pi n)}$; uma classe que fragmenta totalmente em $[-1, 1]$ tem $\widehat{\mathfrak{R}}_S = 1.0$.

<!--en:e75129ea-->
::: {.slide title="O Espectro da Complexidade de Rademacher entre Classes"}

<!--en:10de9d42-->
[De Classes Unitárias a Classes que Fragmentam]{.kicker}

<!--en:38ba7ba4-->
A complexidade de Rademacher escala suavemente de zero para uma função fixa até $1$ para uma classe capaz de memorizar padrões arbitrários de sinais em $S = (\mathbf{x}_1, \dots, \mathbf{x}_n)$:

<!--en:b3baa3b6-->
| Classe de funções $\mathcal{F}$ | Complexidade empírica de Rademacher $\widehat{\mathfrak{R}}_S(\mathcal{F})$ | Escalonamento com o tamanho amostral $n$ |

<!--en:a10b91ed-->
| **Classe unitária** $\{f\}$ | $\mathbb{E}_{\boldsymbol{\varepsilon}}\bigl[\frac{1}{n}\sum_i \varepsilon_i f(\mathbf{x}_i)\bigr] = 0$ | Identicamente $0$ (sem seleção) |

<!--en:c18b5387-->
| **Duas constantes** $\{+1, -1\}$ | $\mathbb{E}_{\boldsymbol{\varepsilon}}\bigl[\lvert\bar{\varepsilon}\rvert\bigr] \approx \sqrt{\frac{2}{\pi n}}$ | Encolhe à taxa $O(n^{-1/2})$ |

<!--en:7e9d822a-->
| **Classe finita** em $[-1, 1]$ | $\le \sqrt{\frac{2\log\lvert\mathcal{F}\rvert}{n}}$ (**lema de Massart**) | Logarítmico em $\lvert\mathcal{F}\rvert$, $O(\sqrt{\log\lvert\mathcal{F}\rvert / n})$ |

<!--en:0b0a9e1e-->
| **Classe binária VC** em $\{-1, +1\}$ | $\le C\sqrt{\frac{d_{\mathrm{VC}}\log n}{n}}$ | Controlado pela dimensão VC $d_{\mathrm{VC}}$ |

<!--en:263b612a-->
| **Todas as funções** em $[0, 1]$ | $\mathbb{E}_{\boldsymbol{\varepsilon}}\bigl[\frac{1}{n}\sum_i \mathbf{1}\{\varepsilon_i = +1\}\bigr] = \frac{1}{2}$ | Constante $\frac{1}{2}$ (sem generalização) |

<!--en:98fb6b89-->
| **Todas as funções** em $[-1, 1]$ | $\mathbb{E}_{\boldsymbol{\varepsilon}}\bigl[\frac{1}{n}\sum_i \varepsilon_i^2\bigr] = 1$ (em $\mathbf{x}_i$ distintos) | Constante $1$ (memorização completa) |

<!--en:e51ea401-->
::: {.slide title="Teorema: Convergência Uniforme via Complexidade de Rademacher"}

<!--en:c29774f2-->
[Cota de Generalização para Classes Infinitas]{.kicker}

<!--en:84db3e25-->
Para limitar o risco de generalização, aplicamos a complexidade de Rademacher à **classe de perdas com valores em $[0, 1]$** dada por $\mathcal{G} = \{z = (\mathbf{x}, y) \mapsto \ell(f(\mathbf{x}), y) : f \in \mathcal{F}\}$. Com probabilidade de pelo menos $1 - \delta$ sobre uma amostra i.i.d. $S$ de tamanho $n$, simultaneamente para toda $g \in \mathcal{G}$:

<!--en:7940ea2f-->
- **Forma empírica dependente dos dados:** aplicar uma segunda vez a desigualdade de McDiarmid substitui a média populacional $\mathfrak{R}_n(\mathcal{G})$ pela quantidade amostral calculável $\widehat{\mathfrak{R}}_S(\mathcal{G})$, ao custo de alargar o termo de confiança para $3\sqrt{\frac{\log(2/\delta)}{2n}}$.

<!--en:aa8ec4b0-->
- **Relação exata para classificação binária $0\text{--}1$:** para preditores $f(\mathbf{x}) \in \{-1, +1\}$ e rótulos $y \in \{-1, +1\}$, a perda $0\text{--}1$ é $g(\mathbf{x}, y) = \frac{1 - yf(\mathbf{x})}{2}$. Como $-\varepsilon_i y_i$ tem exatamente a mesma distribuição de $\varepsilon_i$, segue $\widehat{\mathfrak{R}}_S(\mathcal{G}) = \frac{1}{2}\widehat{\mathfrak{R}}_S(\mathcal{F})$ e $2\widehat{\mathfrak{R}}_S(\mathcal{G}) = \widehat{\mathfrak{R}}_S(\mathcal{F})$.

<!--en:0ac40014-->
::: {.slide title="Demonstração por Simetrização: Amostra Fantasma e Trocas de Sinal"}

<!--en:6e807739-->
[O Argumento de Simetrização em Três Passos]{.kicker}

<!--en:ad28734e-->
- **1. Amostra fantasma $S'$:** retire a esperança $R(g) = \mathbb{E}_{S'}[\hat{R}_{S'}(g)]$ para fora do supremo pela desigualdade de Jensen.

<!--en:4535b4c8-->
- **2. Trocas permutáveis de sinal ($z_i \leftrightarrow z'_i$):** multiplique cada diferença $g(z'_i) - g(z_i)$ por um sinal independente de Rademacher $\varepsilon_i \in \{\pm 1\}$ e separe o supremo em $2\,\mathfrak{R}_n(\mathcal{G})$.

<!--en:0909e3a4-->
::: {.slide title="Geometria da Complexidade de Rademacher para Modelos Lineares"}

<!--en:f9f2b37f-->
[Preditores Lineares com Norma Limitada]{.kicker}

<!--en:2977f42f-->
- **Classe linear com norma limitada:** considere $\mathcal{F} = \bigl\{\mathbf{x} \mapsto \langle\mathbf{w}, \mathbf{x}\rangle : \|\mathbf{w}\|_2 \le B\bigr\}$ sobre entradas amostrais satisfazendo $\|\mathbf{x}_i\|_2 \le r$.

<!--en:e25908f2-->
- **Supremo interno exato via Cauchy–Schwarz:** pela linearidade do produto interno, $\frac{1}{n}\sum_{i=1}^n \varepsilon_i \langle\mathbf{w}, \mathbf{x}_i\rangle = \bigl\langle\mathbf{w},\, \frac{1}{n}\sum_{i=1}^n \varepsilon_i \mathbf{x}_i\bigr\rangle$, maximizado quando $\mathbf{w}^*$ aponta ao longo da soma vetorial com sinais $\mathbf{s} = \sum_{i=1}^n \varepsilon_i \mathbf{x}_i$:
  $$\widehat{\mathfrak{R}}_S(\mathcal{F}) = \frac{B}{n}\,\mathbb{E}_{\boldsymbol{\varepsilon}}\Biggl[\Biggl\|\sum_{i=1}^n \varepsilon_i \mathbf{x}_i\Biggr\|_2\Biggr]$$

<!--en:ddb902b2-->
::: {.slide title="Complexidade de Rademacher Linear Livre de Dimensão"}

<!--en:6ec931cf-->
[Demonstrando R_S(F) <= B r / sqrt(n)]{.kicker}

<!--en:8866d33b-->
Limitar a norma euclidiana esperada de $\mathbf{s} = \sum_{i=1}^n \varepsilon_i \mathbf{x}_i$ por sua raiz quadrática média via desigualdade de Jensen ($\mathbb{E}\|\mathbf{s}\|_2 \le \sqrt{\mathbb{E}\|\mathbf{s}\|_2^2}$) produz uma cota superior em forma fechada:

<!--en:73042baa-->
- **Ortogonalidade de sinais independentes:** todo termo cruzado $i \neq j$ anula-se porque $\mathbb{E}[\varepsilon_i \varepsilon_j] = \mathbb{E}[\varepsilon_i]\mathbb{E}[\varepsilon_j] = 0$, enquanto $\varepsilon_i^2 = 1$.

<!--en:e1efa9d1-->
- **A dimensão ambiente $d$ está totalmente ausente:** quer $\mathbf{x}_i$ viva em $\mathbb{R}^{10}$ ou em $\mathbb{R}^{10^6}$, a complexidade é governada unicamente pelo produto de normas $Br$, justificando o **decaimento de pesos $L_2$**.

<!--en:0434993d-->
- **Extensão para redes ReLU de duas camadas:** para $f(\mathbf{x}) = \sum_{j=1}^h w_j \mathrm{ReLU}(\langle\mathbf{v}_j, \mathbf{x}\rangle)$ com $\|\mathbf{w}\|_1 \le B_1$ e $\|\mathbf{v}_j\|_2 \le B_2$, vale $\widehat{\mathfrak{R}}_S \le \frac{2B_1 B_2 r}{\sqrt{n}}$ independentemente da largura oculta $h$.

<!--en:91f775f7-->
::: {.slide title="Lema da Contração de Talagrand e Cotas de Margem"}

<!--en:fcd56210-->
[De Escores Reais ao Risco de Classificação]{.kicker}

<!--en:6b666fb0-->
- **Perda rampa $\phi_\gamma(u)$:** majora em toda parte a perda em degrau $0\text{--}1$ e é $(1/\gamma)$-Lipschitz em $[0, \gamma]$.

<!--en:d4aa5625-->
- **Contração de Talagrand:** multiplica a complexidade de Rademacher linear $Br/\sqrt{n}$ por $1/\gamma$, demonstrando que uma margem relativa grande $\gamma / B$ certifica erro de teste baixo em qualquer dimensão $d$.

<!--en:a7b4efd2-->
::: {.slide title="Verificação de Monte Carlo da Complexidade Livre de Dimensão"}

<!--en:fae9edc0-->
[Complexidade Empírica de Rademacher em Código]{.kicker}

<!--en:53cf799e-->
Calcular a média do supremo exato $\frac{B}{n}\bigl\|\sum_{i=1}^n \varepsilon_i \mathbf{x}_i\bigr\|_2$ sobre $2{,}000$ vetores aleatórios de sinais para $n = 50$ vetores unitários ($B = r = 1$) nas dimensões $d \in \{2, 20, 1000\}$ confirma nossa teoria:

<!--en:6720488c-->
- **Por que a cota fica mais precisa em altas dimensões:** a única desigualdade em nossa demonstração foi a de Jensen, $\mathbb{E}\|\mathbf{s}\|_2 \le \sqrt{\mathbb{E}\|\mathbf{s}\|_2^2}$. Em $d = 2$, o comprimento médio de uma gaussiana 2D vale $\frac{\sqrt{\pi}}{2} \approx 0.89$ de seu comprimento RMS ($0.125$ vs. $0.141$); em $d \ge 20$, a concentração da norma na casca fina (§{sec_mdl-concentration-generalization}) torna $\|\mathbf{s}\|_2$ quase constante entre padrões de sinais, reduzindo a folga a $< 1\%$.

<!--en:bfa308da-->
::: {.slide title="Onde a Convergência Uniforme Para: Ajustando Rótulos Aleatórios"}

<!--en:f80ab8e6-->
[A Fronteira de Interpolação]{.kicker}

<!--en:2b3b1b3f-->
O que acontece quando uma família de modelos é sobreparametrizada ($p = 2n = 100$ características gaussianas padrão em $n = 50$ pontos) e consegue interpolar todo vetor aleatório de sinais $\boldsymbol{\varepsilon} \in \{\pm 1\}^n$ via $\mathbf{w} = \boldsymbol{\Phi}^+\boldsymbol{\varepsilon}$?

<!--en:af31ef88-->
- **Interpolar ruído força $Br/\sqrt{n} \ge 1$:** como $\boldsymbol{\Phi}\mathbf{w} = \boldsymbol{\varepsilon}$ atinge correlação $1$ em todo padrão de sinais, qualquer bola de pesos $\|\mathbf{w}\|_2 \le B$ contendo esses interpolantes satisfaz $\widehat{\mathfrak{R}}_S(\mathcal{F}) \ge 1$ e $Br/\sqrt{n} \approx 2.4 > 1$.

<!--en:ed69113e-->
- **O enigma dos rótulos aleatórios de Zhang et al. (2017):** como redes neurais profundas conseguem ajustar rótulos aleatórios com erro de treinamento zero, vale $2\mathfrak{R}_n(\mathcal{G}) \approx 1$ para a classe irrestrita da arquitetura, tornando vazias as cotas de convergência uniforme sobre toda a classe: a generalização depende da solução específica selecionada pelo otimizador.

<!--en:1ed47356-->
::: {.slide title="Interpolação de Norma Mínima e o Espectro SVD"}

<!--en:6ad125e8-->
[Mecanismo Analítico da Dupla Descida]{.kicker}

<!--en:98e51cd5-->
- **Por que $p = n$ explode:** no limiar de interpolação $p = n$, o resíduo se anula e uma matriz aleatória quadrada apresenta um valor singular minúsculo $\sigma_n \ll 1$, fazendo explodir $1/\sigma_n$ e $\|\mathbf{w}\|_2$.

<!--en:c4e6987a-->
- **Por que $p \gg n$ se recupera:** adicionar características eleva $\sigma_n$ e encolhe monotonicamente o interpolante de norma mínima ($\|\mathbf{w}_{p+1}\|_2 \le \|\mathbf{w}_p\|_2$).

<!--en:68684069-->
::: {.slide title="Simulando a Dupla Descida em Características ReLU Aleatórias"}

<!--en:7c26f661-->
[Os Três Regimes em Código]{.kicker}

<!--en:3010b370-->
- **Configuração ($n = 40, d_{\mathrm{in}} = 15, \sigma_\xi = 0.1$):** varrer $p \in [2, 400]$ características ReLU aleatórias encaixadas ao longo de $20$ execuções descreve a curva completa de dupla descida.

<!--en:20253ebb-->
- **Subparametrizado ($p < 40$):** curva clássica em U com mínimo perto de $p = 15$ ($\mathrm{MSE} \approx 0.7$) antes de subir rumo ao limiar enquanto $\|\mathbf{w}\|_2$ cresce.

<!--en:5e3740f1-->
- **Pico de interpolação ($p = n = 40$) e segunda descida ($p > 40$):** o MSE de teste dispara para cerca de $10\text{--}70$ em $p = 40$, uma a duas ordens de grandeza acima do mínimo da curva em U, caindo depois monotonicamente para $\approx 0.06$ em $p = 400$ conforme $\|\mathbf{w}\|_2$ encolhe até $0.4$.

<!--en:cca2c9a5-->
::: {.slide title="Dissecando a Tabela da Varredura de Dupla Descida"}

<!--en:0be10957-->
[Valores Singulares, Normas e Baselines]{.kicker}

<!--en:f047046f-->
Inspecionar os nove diagnósticos ao longo de $p \in \{15, 38, 40, 42, 50, 80, 400\}$ revela três nuances essenciais:

<!--en:554ca998-->
- **O erro de treinamento fica cego além de $p = 40$:** para todo $p \ge 40$, o MSE de treinamento é zero em ponto flutuante ($\sim 10^{-28}$), mas o MSE de teste cai mais de $100\times$ de $p = 40$ a $400$, acompanhado por $\sigma_{\min}$ ($0.02 \to 2.8$) e $\|\mathbf{w}\|_2$ ($10$–$30 \to 0.4$).

<!--en:d946dd92-->
- **A má especificação do alvo por si só já provoca o pico:** mesmo em $p = 40$, o erro sem ruído `clean` supera o erro `noise` porque um modelo professor linear é mal aproximado por $40$ cristas ReLU ao longo de $\mathbf{u}_n$.

<!--en:8d50675e-->
- **Modelos pequenos bem especificados continuam vencendo:** embora $p = 400$ supere todo modelo ReLU menor, mínimos quadrados ordinários diretamente sobre as $15$ entradas brutas atingem $\mathrm{MSE} \approx 0.006$, outras $10\times$ menor.

<!--en:a2b8ee5f-->
::: {.slide title="Decomposição Viés–Variância de Ajustes Interpolantes"}

<!--en:ea128bdb-->
[Erro Limpo vs. Erro de Ruído]{.kicker}

<!--en:3fce2bad-->
- **Linearidade de $\boldsymbol{\Phi}^+$:** escrever $\mathbf{w} = \boldsymbol{\Phi}^+\mathbf{y}_0 + \boldsymbol{\Phi}^+\boldsymbol{\xi}$ separa o erro de aproximação do alvo sem ruído da amplificação do ruído nos rótulos.

<!--en:190e17de-->
- **Razão média de energia:** para $p \ge n$, o erro de ruído vale $\sigma_\xi^2$ multiplicado pela razão média de energia teste/treinamento das características ao longo das $n$ direções singulares.

<!--en:eafb138c-->
::: {.slide title="Por Que o Sobreajuste Torna-se Benigno em Grande Largura (p >> n)"}

<!--en:607e82dc-->
[Razões de Energia Teste/Treinamento das Características]{.kicker}

<!--en:49638831-->
- **Limiar $p = n = 40$ (catastrófico):** $\mathbf{v}_n$ é um estrangulamento acidental nos $40$ pontos de treinamento ($\sigma_{\min}^2/n \approx 10^{-5}$), enquanto entradas de teste carregam energia $O(1)$, gerando uma razão de energia $\sim 10^4\times$.

<!--en:5532095f-->
- **Limite largo $p = 400$ (sobreajuste benigno):** o ruído nos rótulos é absorvido em direções de baixa variância nas quais entradas de teste *também* têm projeções pequenas, mantendo a razão média de energia em $\approx 0.9\times$.

<!--en:0b4839fe-->
::: {.slide title="Diagnóstico vs. Certificado: Limites das Cotas Uniformes"}

<!--en:a201c34f-->
[O Que a Teoria Certifica e o Que Permanece em Aberto]{.kicker}

<!--en:184dea20-->
Como conciliar nossa cota de margem de Rademacher $\frac{Br}{\gamma\sqrt{n}}$ com a varredura empírica de dupla descida?

<!--en:ac3e4c9f-->
- **Por que $B$ não pode simplesmente ser substituído a posteriori:** a cota linear de Rademacher exige fixar o raio de norma $B$ *antes* de observar $S$. Para cobrir uma norma dependente dos dados $\|\hat{\mathbf{w}}\|_2$, a **minimização de risco estrutural** aplica uma cota da união sobre uma escada geométrica de raios $B_j = 2^j$ com orçamentos de falha $\delta_j = \frac{\delta}{j(j+1)}$ ($\sum_{j=1}^\infty \delta_j = \delta$), pagando no máximo um fator de $2$ sobre $\|\hat{\mathbf{w}}\|_2$ mais um termo de confiança $O\bigl(\sqrt{\frac{\log\log\|\hat{\mathbf{w}}\|_2}{n}}\bigr)$.

<!--en:de987bf8-->
- **Quando o produto de capacidade é diagnóstico e não cota:** em nossa varredura de regressão, $\|\hat{\mathbf{w}}\|_2 r/\sqrt{n}$ acompanha o pico e a descida do MSE de teste ($15 \to 1.2$), explicando em *qual* subclasse o interpolante de norma mínima aterrissa, embora a perda quadrática ilimitada fique fora do teorema para perdas em $[0, 1]$.

<!--en:1f7befbc-->
- **A fronteira aberta da teoria do aprendizado profundo:** a convergência uniforme limita a *pior* função em uma classe pré-especificada $\mathcal{F}$, ao passo que o treinamento moderno sobreparametrizado apoia-se no **viés implícito do otimizador** (p. ex., norma mínima ou margem máxima) para selecionar uma solução benigna dentro de uma classe grande o suficiente para ajustar ruído.

<!--en:a6fa62f5-->
::: {.slide title="Comparando Arcabouços de Generalização"}

<!--en:c9af3aca-->
[Modelo Único, Conjunto Finito, Margem Linear, Regime Interpolante]{.kicker}

<!--en:13735e1a-->
| Cenário | Medida de complexidade | Cota / escalonamento da diferença de generalização | Requisito ou limitação central |

<!--en:a8f3986d-->
| **Modelo fixo único** $\{f\}$ | $\mathfrak{R}_n = 0$ | $\sqrt{\frac{\log(2/\delta)}{2n}}$ | $f$ precisa ser fixada *antes* de sortear o conjunto de teste $S$ |

<!--en:3da97a0d-->
| **Conjunto finito de candidatos** $\mathcal{F}$ | $\log\lvert\mathcal{F}\rvert$ | $\sqrt{\frac{\log(2\lvert\mathcal{F}\rvert/\delta)}{2n}}$ | Conjunto $\mathcal{F}$ precisa ser não adaptativo (sem retorno do placar) |

<!--en:48726893-->
| **Classe infinita geral** $\mathcal{G}$ | $2\,\mathfrak{R}_n(\mathcal{G})$ | $2\,\mathfrak{R}_n(\mathcal{G}) + \sqrt{\frac{\log(1/\delta)}{2n}}$ | Exige perdas limitadas em $[0, 1]$ e dados i.i.d. |

<!--en:8f2cadbb-->
| **Classificador linear de margem** | $\frac{Br}{\gamma\sqrt{n}}$ | $\hat{R}_\gamma(\mathbf{w}) + \frac{2Br}{\gamma\sqrt{n}} + \sqrt{\frac{\log(1/\delta)}{2n}}$ | Livre de dimensão; vazia assim que $Br/\gamma \gtrsim \sqrt{n}$ |

<!--en:6bbb9297-->
| **Rede ReLU de duas camadas** | $\frac{2B_1 B_2 r}{\sqrt{n}}$ | Controlada por normas de caminho $\ell_1 \times \ell_2$ | Independente da largura, mas normas treinadas costumam exceder $\sqrt{n}$ |

<!--en:da427d51-->
| **Interpolante de norma mínima** | $\sigma_{\min}(\boldsymbol{\Phi})$ e postos efetivos | Erro de ruído $\frac{\sigma_\xi^2}{n}\sum_i \frac{\|\boldsymbol{\Phi}_{\mathrm{te}}\mathbf{v}_i\|^2/n_{\mathrm{te}}}{\|\boldsymbol{\Phi}\mathbf{v}_i\|^2/n}$ | Dependente do algoritmo; dispara em $p = n$, benigno para $p \gg n$ |

<!--en:81c25b55-->
::: {.slide title="Teste de Conceitos: Convergência Uniforme e Dupla Descida"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:6b1fc529-->
1. **Custo amostral de dobrar uma grade de hiperparâmetros:** usando a cota da união para classes finitas $n = \frac{\log(2/\delta) + \log\lvert\mathcal{F}\rvert}{2t^2}$, quantos exemplos extras de validação são necessários para manter uma tolerância de $t = 0.01$ sempre que você dobra o número de modelos candidatos $\lvert\mathcal{F}\rvert$?

<!--en:68165fb2-->
2. **Complexidade de Rademacher de um classificador interpolante:** suponha que uma família de classificadores binários $\mathcal{F} \subseteq \{\pm 1\}^{\mathcal{X}}$ consiga fragmentar (ajustar todo padrão de sinais $\boldsymbol{\varepsilon} \in \{\pm 1\}^n$ em) o conjunto de treinamento $S$. Quais são $\widehat{\mathfrak{R}}_S(\mathcal{F})$ e a cota resultante de risco $0\text{--}1$ via Rademacher?

<!--en:3db094a8-->
3. **Distinguindo dois ajustes com erro de treinamento zero:** em nossa varredura de características aleatórias, tanto $p = 42$ quanto $p = 400$ atingem MSE de treinamento $\approx 10^{-28}$. Cite três quantidades da análise SVD que separam seu comportamento de generalização.

<!--en:557b98b6-->
**Respostas:**

<!--en:58e81bc1-->
1. Dobrar $\lvert\mathcal{F}\rvert$ soma $\log 2 \approx 0.693$ a $\log\lvert\mathcal{F}\rvert$, exigindo $\frac{\log 2}{2(0.01)^2} \approx 3{,}466$ exemplos adicionais de validação independentemente do tamanho atual do conjunto candidato.

<!--en:89419820-->
2. Como $\mathcal{F}$ reproduz exatamente todo $\boldsymbol{\varepsilon}$, vale $\widehat{\mathfrak{R}}_S(\mathcal{F}) = 1$. Para a classe de perdas $0\text{--}1$ $\mathcal{G}$, tem-se $\widehat{\mathfrak{R}}_S(\mathcal{G}) = \frac{1}{2}\widehat{\mathfrak{R}}_S(\mathcal{F}) = \frac{1}{2}$, de modo que a penalidade de complexidade $2\widehat{\mathfrak{R}}_S(\mathcal{G}) = 1.0$ ($100\%$) torna vazia a cota.

<!--en:15266594-->
3. De $p = 42$ para $p = 400$: (1) a norma da solução $\|\mathbf{w}\|_2$ cai de $\sim 5$ para $0.4$; (2) o menor valor singular $\sigma_{\min}$ sobe de $\sim 0.08$ para $2.8$; e (3) a razão de energia teste/treinamento das características ao longo de $\mathbf{v}_{\min}$ despenca de $\sim 500$–$800$ para $\sim 2$.

<!--en:058097ff-->
::: {.slide title="Resumo: Generalização e Dupla Descida"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:f932efc8-->
| Conceito | Forma matemática | Papel estatístico e em aprendizado profundo |

<!--en:141689ba-->
| **Convergência uniforme** | $\sup_{f \in \mathcal{F}} \lvert\hat{R}_S(f) - R(f)\rvert \le t$ | Protege seleção de modelos dependente dos dados $\hat{f} = \operatorname{argmin}_f \hat{R}_S(f)$ |

<!--en:a9e7841d-->
| **Cota da união para classes finitas** | $\lvert\hat{R}_S(f) - R(f)\rvert \le \sqrt{\frac{\log(2\lvert\mathcal{F}\rvert/\delta)}{2n}}$ | Buscar entre $\lvert\mathcal{F}\rvert$ modelos fixos custa apenas $\log\lvert\mathcal{F}\rvert$ graças às caudas exponenciais |

<!--en:e422bab1-->
| **Complexidade de Rademacher** | $\widehat{\mathfrak{R}}_S(\mathcal{F}) = \mathbb{E}_{\boldsymbol{\varepsilon}}\bigl[\sup_{f \in \mathcal{F}} \frac{1}{n}\sum_i \varepsilon_i f(\mathbf{x}_i)\bigr]$ | Simetrização por amostra fantasma reduz diferença de generalização ao ajuste de sinais aleatórios |

<!--en:574ed392-->
| **Cotas lineares e de margem** | $\widehat{\mathfrak{R}}_S(\mathcal{F}) \le \frac{Br}{\sqrt{n}}$; $R_{0\text{--}1} \le \hat{R}_\gamma + \frac{2Br}{\gamma\sqrt{n}} + \sqrt{\frac{\log(1/\delta)}{2n}}$ | Capacidade depende do produto de normas $Br/\gamma$, e não da dimensão $d$ |

<!--en:53b2afa5-->
| **Pico SVD de interpolação** | $\mathbf{w} = \boldsymbol{\Phi}^+\mathbf{y} = \sum_{i=1}^q \frac{\langle\mathbf{u}_i, \mathbf{y}\rangle}{\sigma_i}\mathbf{v}_i$ | Colapso de $\sigma_{\min}$ em $p = n$ faz explodir $\|\mathbf{w}\|_2$ e o erro de teste |

<!--en:829a33b5-->
| **Sobreajuste benigno** | $\text{Noise MSE} = \frac{\sigma_\xi^2}{n}\sum_{i=1}^n \frac{\|\boldsymbol{\Phi}_{\mathrm{te}}\mathbf{v}_i\|^2/n_{\mathrm{te}}}{\|\boldsymbol{\Phi}\mathbf{v}_i\|^2/n}$ | Para $p \gg n$, o ruído é absorvido em direções de baixa energia nas quais as características de teste também são pequenas |
