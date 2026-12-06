<!--en:abc623fb-->
# Naive Bayes

<!--en:2528f4d3-->
Na :numref:`sec_softmax_concise`, treinamos a regressão softmax no Fashion-MNIST executando descida de gradiente diretamente sobre a probabilidade do rótulo dada a imagem. Esse ajuste produziu 7850 parâmetros (um peso para cada pixel e classe, mais dez deslocamentos), alcançou cerca de 83% de acurácia e passou na verificação de calibração da :numref:`sec_classification`. Contudo, a descida de gradiente não é a única maneira de construir um classificador. Podemos, em vez disso, descrever como cada classe gera suas imagens, capturando a aparência típica de um casaco ou de uma sandália, e deixar a regra de Bayes inverter essa descrição em uma previsão. Quão bem funciona essa alternativa, e do que abrimos mão ao escolhê-la?

<!--en:1430b057-->
O obstáculo imediato é a escala. Descrever a aparência de casacos significa atribuir uma probabilidade a cada imagem possível. Mesmo simplificando cada pixel a um único bit (marcado ou em branco), há muito mais imagens $28\times28$ possíveis do que átomos no universo observável, enquanto dispomos de apenas 60 000 imagens de treinamento. O classificador *naive Bayes* contorna esse obstáculo com uma única suposição ousada: uma vez conhecida a classe, as características não nos dizem nada umas sobre as outras.

<!--en:50359633-->
Essa ideia remonta ao trabalho pioneiro de Maron sobre classificação de documentos pelas palavras que contêm :cite:`Maron.1961`, e impulsionou os filtros de spam da década de 1990 :cite:`Sahami.Dumais.Heckerman.ea.1998`. Sob a suposição de independência, um filtro de spam precisa saber apenas com que frequência cada palavra aparece em spam em comparação com e-mails comuns, e um classificador de peças de vestuário precisa apenas da frequência com que cada pixel está marcado em cada classe. O treinamento reduz-se a contar, e a previsão reduz-se a multiplicar.

<!--en:5dfbbf4b-->
O naive Bayes é o classificador *generativo* mais simples, construído a partir de um modelo de como cada classe produz suas entradas. Ele é ajustado em uma única passagem pelos dados sem necessidade de otimizador, e lida com características faltantes de forma limpa simplesmente descartando seus fatores. Sua suposição de independência é obviamente falsa para imagens, assim como para a maioria dos dados do mundo real, e nenhum outro modelo ilustra com tanta clareza o que uma suposição falsa de independência provoca nas decisões e nas probabilidades de um classificador.

<!--en:052c1db3-->
Esta seção serve como estudo de caso do capítulo. Após as cotas de generalização da :numref:`sec_mdl-generalization-bounds`, a matemática aqui é leve; o valor está em reunir as ferramentas do capítulo em um único modelo concreto. A máxima verossimilhança ajusta seus parâmetros, uma distribuição a posteriori Beta os suaviza, o bootstrap coloca uma barra de erro em sua acurácia e uma verificação de confiabilidade testa suas probabilidades.

<!--en:f2b9cc2a-->
A implementação abaixo usa apenas NumPy puro; o framework de aprendizado profundo fornece somente o carregador de dados.

<!--en:f509a7a0-->
## A Regra de Bayes para Classificação

<!--en:baf7914a-->
Há dois caminhos até a probabilidade de um rótulo dada uma entrada. Mais cedo no livro, aprendemos essa probabilidade diretamente. Aqui seguimos o caminho indireto por meio de um modelo das entradas, vemos por que ele é intratável em plena generalidade e o tornamos viável com a suposição que dá nome ao classificador.

<!--en:23886dc9-->
### A Rota Generativa

<!--en:55333ae3-->
Um classificador atribui um rótulo $y\in\{1,\ldots,K\}$ a uma entrada $\mathbf x$. Se conhecêssemos a distribuição a posteriori verdadeira $p(y\mid\mathbf x)$ (a probabilidade de cada rótulo dada a entrada), a regra de decisão que acerta com maior frequência simplesmente escolheria o rótulo mais provável,

<!--en:2adc04ad-->
Para o Fashion-MNIST, $K=10$. Se cada um dos 784 pixels for registrado como marcado ou em branco, então $\mathbf x$ será um entre $2^{784}$ padrões binários. Como $784\log_{10}2=236.0$, isso equivale a cerca de $10^{236}$ imagens distintas. Uma tabela de consulta para $p(y\mid\mathbf x)$ precisaria de uma linha para cada padrão, e 60 000 imagens de treinamento deixam praticamente todas vazias.

<!--en:78c00ee4-->
A regra de Bayes (:numref:`sec_mdl-joint-distributions`) reescreve a distribuição a posteriori como $p(y\mid\mathbf x)=p(\mathbf x\mid y)\,p(y)/p(\mathbf x)$. Como o denominador $p(\mathbf x)$ não depende de $y$, ele não altera qual classe atinge o máximo:

<!--en:804afcdf-->
Para cada classe, o classificador multiplica quão provável é a imagem sob aquela classe por quão comum a classe é no geral. Chamamos esse produto $p(\mathbf x\mid y)\,p(y)$ de *numerador de Bayes*. Dividir os $K$ numeradores por sua soma restaura $p(\mathbf x)$ e recupera a distribuição a posteriori completa.

<!--en:5e9fcc3d-->
Isso divide a classificação em duas grandes famílias. Um *classificador generativo* modela como surgem as entradas de cada classe, combinando a distribuição condicional à classe $p(\mathbf x\mid y)$ com a distribuição a priori $p(y)$, e em seguida aplica a regra de Bayes. Um *classificador discriminativo* modela $p(y\mid\mathbf x)$ diretamente e nunca descreve como as próprias entradas são geradas; a regressão softmax (:numref:`sec_softmax`) é o exemplo prototípico.

<!--en:d1524dfe-->
Você poderia objetar, com razão, que a regra de Bayes não resolveu o problema de escala: $p(\mathbf x\mid y)$ continua sendo uma distribuição sobre $2^{784}$ padrões. Essa objeção está correta, e a regra da cadeia da probabilidade localiza exatamente onde mora a explosão combinatória. Expandindo uma característica por vez,

<!--en:cd96d3d4-->
Cada fator condiciona sobre todo o histórico das características anteriores, de modo que apenas o último fator já exige uma tabela sobre $2^{d-1}$ históricos. A próxima subseção descarta completamente esses históricos.

<!--en:01f7eb83-->
### A Suposição Ingênua

<!--en:2922b056-->
Para estimar $p(\mathbf x\mid y)$ a partir de um conjunto de dados realista, precisamos de muito menos parâmetros. A suposição ingênua afirma, em termos simples, que uma vez conhecida a classe da peça de vestuário, saber que um pixel está marcado nada mais informa sobre qualquer outro pixel. Em símbolos, as características são *condicionalmente independentes dado o rótulo*, de modo que cada fator na regra da cadeia esquece seu histórico:

<!--en:346e9efb-->
Para pixels binários, cada fator é determinado por um único número: a probabilidade de o pixel $i$ estar marcado na classe $y$. Uma distribuição irrestrita $p(\mathbf x\mid y)$ exige $2^{784}-1$ probabilidades livres por classe, ao passo que o modelo fatorado exige apenas $784$. Cada um desses 784 números é uma frequência comum, que 6000 imagens de treinamento por classe estimam com erro padrão de no máximo $0.5/\sqrt{6000}\approx0.0065$ (:numref:`sec_mdl-statistics`). Ambos os modelos também precisam de $K-1=9$ números para a distribuição a priori das classes.

<!--en:56282045-->
Observe que essa suposição é uma condição conjunta sobre todas as $d$ características simultaneamente; verificar pares de características não basta para comprová-la. Dentro de uma única classe, suponha que $x_1$ e $x_2$ sejam bits justos independentes e que $x_3=x_1\oplus x_2$ valha $1$ quando exatamente um deles for $1$. Cada par de características é independente, mas a terceira característica é completamente determinada pelas outras duas. Como resultado, o padrão $(1,1,1)$ tem probabilidade verdadeira $0$, enquanto o produto das três marginais lhe atribui $\tfrac18$ (Exercício :exref:`ex_mdl-naive-bayes-xor`).

<!--en:32dd066f-->
Desenhada como um grafo direcionado com uma seta de cada variável para aquelas que ela influencia diretamente, a fatoração forma uma estrela: o rótulo $y$ é pai de cada característica, e nenhuma aresta conecta as características entre si (:numref:`fig_mdl-naive-independence`, à esquerda). Um modelo mais rico que preserve dependências condicionais entre características acrescenta arestas entre elas (à direita).

<!--en:a7cfdb0c-->
![Estruturas de independência condicional. À esquerda: no naive Bayes, o rótulo $y$ é pai de cada característica e nenhuma aresta conecta as características, representando $p(\mathbf x\mid y)=\prod_i p(x_i\mid y)$. À direita: um modelo que mantém dependência condicional entre características acrescenta arestas entre elas.](../img/mdl-prob-naive-independence.svg)

<!--en:20a644af-->
Substituir a fatoração :eqref:`eq_mdl-naive_assumption` na regra de Bayes produz a *regra de naive Bayes* :cite:`Maron.1961`:

<!--en:9a362235-->
Para imagens, essa suposição é claramente falsa. Pixels vizinhos de uma peça de vestuário aparecem marcados juntos ou em branco juntos porque pertencem à mesma manga ou à mesma barra. Mais adiante mediremos quão fortemente essa suposição falha no Fashion-MNIST e o que essa falha provoca no classificador.

<!--en:635cadee-->
### Um Filtro de Spam de Duas Palavras

<!--en:808a1cf3-->
Antes de escalar para 784 pixels, vamos resolver à mão o menor exemplo possível. Considere um filtro de e-mail que inspeciona apenas duas características binárias: se uma mensagem contém a palavra “free” e se contém “meeting”. Suponha que nosso conjunto de treinamento tenha dez mensagens (4 de spam e 6 comuns) com as seguintes contagens:

<!--en:d758ca69-->
| | spam (4 e-mails) | comum (6 e-mails) |

<!--en:98230d4c-->
| contém “free” | 3 | 1 |

<!--en:6dc72ec6-->
| contém “meeting” | 0 | 4 |

<!--en:d34c566d-->
Uma simples contagem fornece todos os números de que o modelo precisa. A distribuição a priori é $\hat p(\text{spam})=4/10=0.4$. A palavra “free” aparece em $3/4$ dos spams e em $1/6$ dos e-mails comuns, enquanto “meeting” aparece em $0/4$ dos spams e em $4/6$ dos e-mails comuns. Suponha agora que uma nova mensagem contenha “free” e não contenha “meeting”. Seus dois numeradores de Bayes são

<!--en:df1d6b32-->
o que fornece uma probabilidade a posteriori de spam igual a $0.30/(0.30+0.033)=0.90$. O mesmo cálculo fica ainda mais transparente em termos de chances. Cada característica observada multiplica as chances a priori por sua razão de verossimilhanças — a probabilidade do que vimos sob spam dividida por sua probabilidade sob e-mail comum:

<!--en:92aa849d-->
Chances de $9$ para $1$ correspondem a uma probabilidade de $9/10$. O classificador de 784 pixels que construiremos abaixo realiza exatamente esse mesmo cálculo, apenas com 784 razões de verossimilhanças em vez de duas. Voltaremos a esse pequeno filtro mais três vezes: quando uma contagem atinge zero, quando passamos para logaritmos e quando uma característica é contada duas vezes.

<!--en:dcc5b874-->
## Aprendendo por Contagem

<!--en:b7a14c19-->
A regra de naive Bayes requer a distribuição a priori das classes e uma probabilidade por classe e por característica. De onde vêm essas estimativas, e como um computador pode avaliar um produto de 785 probabilidades sem perdê-las por underflow numérico?

<!--en:4b6feeb1-->
### Máxima Verossimilhança e Suavização

<!--en:c50f2d7c-->
Em nosso filtro de spam, simplesmente substituímos as frequências observadas. A máxima verossimilhança justifica essa escolha e também revela onde ela falha. Escreva $\theta_{iy}=p(x_i=1\mid y)$ para a probabilidade de a característica $i$ estar ativa na classe $y$. Suponha que a classe $y$ apareça $n_y$ vezes entre $n$ exemplos de treinamento, e que a característica $i$ esteja ativa em $n_{iy}$ desses exemplos. Sob a fatoração do naive Bayes, a log-verossimilhança de todo o conjunto de treinamento decompõe-se em um termo para a distribuição a priori das classes e um termo independente para cada classe e característica:

<!--en:ab49bbbb-->
Cada termo entre colchetes é simplesmente a log-verossimilhança de observar $n_{iy}$ caras em $n_y$ lançamentos de uma moeda com viés $\theta_{iy}$, de modo que cada parâmetro pode ser ajustado separadamente. Como a estimativa de máxima verossimilhança do viés de uma moeda é sua frequência observada (:numref:`sec_mdl-maximum_likelihood`), obtemos $\hat\theta_{iy}=n_{iy}/n_y$ e $\hat p(y)=n_y/n$.

<!--en:e88fffc2-->
Frequências brutas, porém, trazem um sério risco. Se a característica $i$ nunca aparece nos exemplos de treinamento da classe $y$, então $\hat\theta_{iy}=0$, e qualquer exemplo futuro com a característica $i$ ativa recebe numerador de Bayes igual a $0$ para a classe $y$, independentemente do que digam todas as outras características. Uma única característica veta a classe. Nosso filtro de spam de duas palavras já exibe um zero desse tipo: “meeting” nunca ocorreu nos quatro e-mails de spam de treinamento, de modo que uma mensagem contendo tanto “free” quanto “meeting” obtém numerador de spam $0.4\cdot\frac34\cdot0=0$ e é declarada comum com absoluta certeza. Verificaremos abaixo com que frequência um pixel do Fashion-MNIST nunca é marcado em uma dada classe.

<!--en:8a6cb7da-->
O remédio padrão é a *suavização de Laplace* :cite:`Laplace.1814`: acrescente um exemplo imaginário com a característica ativa e outro com ela inativa, obtendo

<!--en:042dae21-->
Isso empurra levemente cada estimativa na direção de $\tfrac12$ e garante que nenhuma probabilidade estimada seja igual a $0$ ou $1$.

<!--en:eb1e1212-->
A suavização de Laplace também possui uma interpretação bayesiana limpa. Sob uma distribuição a priori uniforme sobre $\theta$, observar $n_{iy}$ sucessos em $n_y$ tentativas produz a distribuição a posteriori $\mathrm{Beta}(n_{iy}+1,\,n_y-n_{iy}+1)$, cuja média é precisamente $(n_{iy}+1)/(n_y+2)$ (:numref:`sec_mdl-exponential-family`); Laplace chamou esse resultado de regra de sucessão.

<!--en:178e0bd3-->
Voltando ao filtro de spam de duas palavras, a suavização altera as probabilidades estimadas de “free” e “meeting” para $4/6$ e $1/6$ em spam, e para $2/8$ e $5/8$ em e-mails comuns, mantendo a distribuição a priori em $0.4$. A mensagem contendo ambas as palavras passa a ter numeradores de Bayes $0.4\cdot\frac46\cdot\frac16=0.044$ e $0.6\cdot\frac28\cdot\frac58=0.094$, resultando em uma probabilidade de spam de $0.32$ em vez de $0$. Enquanto isso, a primeira mensagem (“free” sem “meeting”) cai de $0.90$ para $0.80$, refletindo o fato de que quatro e-mails de spam constituem evidência modesta de que spam nunca menciona uma reunião.

<!--en:f8975eb4-->
### Escores no Espaço Logarítmico

<!--en:6b883235-->
Mesmo com suavização, avaliar diretamente a regra de naive Bayes multiplica $d+1$ números entre $0$ e $1$, e para uma imagem esse produto é incrivelmente pequeno. Se cada fator valesse $\tfrac12$, o produto de 784 deles seria $2^{-784}\approx10^{-236}$. O menor número positivo em ponto flutuante de precisão simples é cerca de $1.4\cdot10^{-45}$ e o menor número positivo em precisão dupla é cerca de $4.9\cdot10^{-324}$, de modo que o produto sofre underflow imediato para $0$ em precisão simples. A precisão dupla sobrevive a $2^{-784}$, mas não aos escores reais de imagens que calcularemos abaixo, alguns dos quais caem perto de $10^{-1000}$.

<!--en:58741644-->
Tomar logaritmos transforma o produto em uma soma. Como $\log$ é estritamente crescente, a classe vencedora permanece inalterada (a :numref:`sec_mdl-numerical-stability-conditioning` discute essa técnica em geral). Definindo o *escore da classe* $s_y(\mathbf x)$ como o logaritmo do numerador de Bayes, a regra de decisão torna-se

<!--en:71226b70-->
Uma soma de 785 logaritmos substitui um produto de 785 probabilidades, e cada termo permanece finito desde que nenhuma probabilidade seja $0$, o que a suavização garante. Para o filtro de spam sem suavização, os escores logarítmicos da primeira mensagem são $\log0.30=-1.20$ e $\log\frac1{30}=-3.40$; sua diferença, $2.20=\log 9$, é simplesmente o logaritmo das chances a posteriori que calculamos à mão.

<!--en:2f2c76ae-->
### Fronteiras de Decisão Lineares

<!--en:73adb544-->
Para características binárias, o escore da classe simplifica-se em uma forma notavelmente familiar, e essa forma revela quais classificadores o naive Bayes consegue representar. Uma característica binária contribui com $\log\theta_{iy}$ quando está ativa e com $\log(1-\theta_{iy})$ quando está inativa, logo $\log p(x_i\mid y)=x_i\log\theta_{iy}+(1-x_i)\log(1-\theta_{iy})$. Agrupar os termos que multiplicam $x_i$ e os termos que não multiplicam fornece

<!--en:2a520fa6-->
Cada pixel marcado soma $w_{iy}$, as log-chances de o pixel $i$ estar marcado na classe $y$, e o deslocamento $b_y$ é o escore de uma imagem completamente em branco. Como todo escore de classe é afim em $\mathbf x$, a fronteira de decisão entre quaisquer duas classes, onde seus escores empatam, é um hiperplano :cite:`Bishop.2006`. Esse é o primeiro de dois resultados desta seção que vale guardar: o naive Bayes de Bernoulli é um classificador linear pertencente exatamente à mesma família da regressão softmax, com arrays de parâmetros exatamente das mesmas formas ($784\times10$ pesos e $10$ deslocamentos). Os dois métodos diferem apenas em como escolhem esses números, contando frequências ou executando descida de gradiente sobre $p(y\mid\mathbf x)$. Para duas classes, a distribuição a posteriori reduz-se a uma sigmoide da diferença entre escores, $p(y=1\mid\mathbf x)=\operatorname{sigmoid}\bigl((\mathbf w_1-\mathbf w_0)^\top\mathbf x+b_1-b_0\bigr)$, idêntica em forma à regressão logística (Exercício :exref:`ex_mdl-naive-bayes-discussion-after-eqref-eq`).

<!--en:0ead35cf-->
Se a fronteira permanece linear depende da distribuição das características. O naive Bayes gaussiano modela cada característica contínua $x_i$ na classe $y$ como uma gaussiana de média $\mu_{iy}$ e variância $\sigma_{iy}^2$, contribuindo com $-(x_i-\mu_{iy})^2/(2\sigma_{iy}^2)$ para o escore da classe. Se cada característica compartilha a mesma variância em todas as classes, os termos $x_i^2$ são idênticos em todos os escores, cancelam-se em toda comparação par a par e deixam uma fronteira linear. Com variâncias específicas por classe, os termos $x_i^2$ sobrevivem e a fronteira torna-se quadrática em cada $x_i$, embora ainda sem termos cruzados $x_ix_j$ (Exercício :exref:`ex_mdl-naive-bayes-gaussian-boundaries`).

<!--en:1a697642-->
O caso gaussiano permite visualizar o quanto importa o método de ajuste. Na :numref:`fig_mdl-naive-genvdisc`, as duas características são fortemente correlacionadas dentro de cada classe, inclinando diagonalmente ambas as nuvens de pontos. O naive Bayes ajusta cada classe com uma gaussiana alinhada aos eixos (variâncias iguais em ambas as classes, de modo que sua fronteira é uma reta). Como elipses alinhadas aos eixos ignoram a inclinação, a fronteira resultante corta ambas as nuvens e classifica incorretamente 19% dos pontos. O painel à direita mostra a fronteira linear obtida ajustando diretamente $p(y\mid\mathbf x)$ com dados suficientes. Ela se alinha à inclinação e alcança uma taxa de erro de 7%, ótima para esse problema: nenhum classificador de qualquer tipo pode fazer melhor.

<!--en:fb6999d3-->
![Duas rotas até um classificador linear nos mesmos dados, em que as duas características são correlacionadas dentro de cada classe. À esquerda: o ajuste generativo ingênuo modela cada classe como uma gaussiana com características independentes (elipses em um e dois desvios padrão) e deduz a fronteira pela regra de Bayes. À direita: a fronteira linear ajustada diretamente a $p(y\mid\mathbf x)$. As taxas de erro são valores populacionais para distribuições a priori iguais.](../img/mdl-prob-naive-genvdisc.svg)

<!--en:06059a11-->
Historicamente, texto em vez de pixels tem sido a principal aplicação do naive Bayes: um filtro de spam real nada mais é que nosso exemplo de duas palavras escalado para dezenas de milhares de palavras :cite:`Manning.Raghavan.Schutze.2008`. Um documento pode ser representado pelas palavras que aparecem ou por quantas vezes cada palavra ocorre, e o escore da classe é linear em ambos os casos. Aqui permanecemos com pixels; o Exercício :exref:`ex_mdl-naive-bayes-two-event-models` desenvolve ambos os modelos de eventos para texto e mostra como eles podem discordar sobre o mesmo documento.

<!--en:6108c417-->
## Fashion-MNIST por Contagem

<!--en:8af2e41b-->
Um filtro de spam de duas palavras é fácil de verificar à mão. Saber se a mesma contagem simples ainda funciona em 784 pixels visivelmente correlacionados só pode ser decidido na prática, e o Fashion-MNIST permite comparar diretamente o resultado com a regressão softmax exatamente nas mesmas imagens.

<!--en:392ba6f4-->
### Pixels Binários

<!--en:7a702270-->
O Fashion-MNIST :cite:`Xiao.Rasul.Vollgraf.2017` consiste em 60 000 imagens de treinamento e 10 000 de teste distribuídas em dez classes de peças de vestuário, cada uma em uma grade de tons de cinza $28\times28$ (:numref:`sec_fashion_mnist`). Como os pixels de fundo valem estritamente $0$, podemos transformar cada imagem em um vetor binário definindo $x_i=1$ onde quer que o pixel $i$ seja positivo (parte da peça) e $x_i=0$ no fundo. O carregador fornece as imagens brutas de ambas as divisões, que achatamos em vetores de 784 características binárias.

<!--en:c352e32b-->
Cerca de metade de todos os pixels estão marcados. Cada classe tem 6000 imagens de treinamento e 1000 imagens de teste, de modo que a distribuição a priori estimada é uniforme igual a $0.1$ e soma a mesma constante a cada escore de classe; mantemos o termo a priori no código para que a implementação permaneça geral.

<!--en:83adc49d-->
### Modelos Médios e Amostras

<!--en:6947299e-->
O treinamento exige apenas duas contagens: o número de imagens em cada classe, $n_y$, e o número dessas imagens nas quais cada pixel está marcado, $n_{iy}$. A célula abaixo armazena as estimativas suavizadas de Laplace $\hat\theta_{iy}$ em `P_xy`, uma linha por classe. Ao mesmo tempo, ela responde à pergunta prática que levantamos sobre suavização: quantos pixels nunca são marcados nas imagens de treinamento de uma classe, e quantas imagens de teste acabam marcando um deles?

<!--en:5a5dd9f8-->
Contagens zero são relativamente raras aqui: quatro das dez classes não têm nenhuma, calças têm 13 e tênis têm 57 (já que tênis são baixos e deixam o topo do quadro em branco). Em todo o conjunto de teste, apenas 5 imagens marcam um pixel que sua classe verdadeira nunca marcou durante o treinamento. Sem suavização, cada uma dessas cinco imagens receberia escore $-\infty$ para sua classe verdadeira e seria classificada incorretamente, não importa quão fortemente os outros 783 pixels a apoiassem.

<!--en:2ca4132a-->
Como cada linha de `P_xy` registra a fração de imagens de treinamento em que cada pixel está marcado, podemos remodelar as dez linhas de volta em imagens $28\times28$ para ver o que o modelo aprendeu para cada classe de vestuário.

<!--en:03c0b14b-->
Os modelos médios resultantes parecem contornos suaves e borrados das dez peças. Como cada modelo médio é simplesmente a média por pixel de sua classe, esse borramento reflete variação genuína na forma e na posição das peças. Qualquer modelo que reproduza as frequências por pixel dos dados, quer suponha independência ou não, produz exatamente os mesmos modelos médios; o borramento pertence aos dados, não à suposição. O que a suposição ingênua acrescenta é a afirmação de que essas médias, juntamente com a distribuição a priori, são tudo o que há para saber. Para ver o que essa afirmação implica, podemos sortear imagens sintéticas do modelo lançando uma moeda independente com probabilidade $\hat\theta_{iy}$ para cada pixel.

<!--en:af45edc5-->
Cada amostra captura a silhueta geral correta, mas suas bordas são serrilhadas e salpicadas porque cada pixel de fronteira é decidido por seu próprio lançamento independente de moeda. Podemos quantificar diretamente essa diferença visual. Ao percorrer uma linha de uma imagem real, tinta e fundo se alternam apenas algumas vezes; em uma amostra do modelo, devem alternar muito mais vezes. Abaixo comparamos tanto a fração global de pixels marcados quanto o número médio de transições entre tinta e fundo por linha no conjunto de treinamento e em 1000 amostras geradas por classe.

<!--en:cfb189a6-->
As amostras carregam a mesma quantidade global de tinta que os dados reais, como deve ser, já que cada pixel tem a probabilidade marginal correta. Ainda assim, elas saltam entre tinta e fundo com muito mais frequência: cerca de 5 transições por linha em vez de 3 para suéteres, e cerca de 8 em vez de 3 para sandálias e bolsas. Peças reais têm contornos suaves porque pixels vizinhos tendem a concordar, e essa concordância local é precisamente o que a suposição de independência descarta.

<!--en:0ab99c4f-->
### Verificando a Suposição

<!--en:6bcb9b92-->
As amostras geradas mostram a suposição de independência falhando na imagem como um todo; um único par de pixels quantifica essa falha com números concretos. Considere dois pixels vizinhos ao longo da barra inferior de suéteres, na linha 26 e colunas 14 e 15. Se esses dois pixels fossem condicionalmente independentes dada a classe, a fração de suéteres com ambos marcados seria igual ao produto de suas frações individuais de marcação. Vamos comparar esse produto com a frequência conjunta real tanto nos suéteres de treinamento quanto nos 1000 suéteres amostrados.

<!--en:f62c59a8-->
Cada pixel está marcado em cerca de 55% dos suéteres. Sob independência, ambos deveriam estar marcados simultaneamente em $0.55\times0.55\approx30\%$ deles. Nos dados reais, ambos estão marcados em 54% dos suéteres — quase com a mesma frequência que cada pixel isoladamente. A barra de um suéter ou alcança a linha 26 ou termina antes dela, de modo que esses dois pixels vizinhos agem quase como uma única característica registrada duas vezes. As amostras do modelo, por construção, acompanham o produto.

<!--en:58e1c0c4-->
### Acurácia de Teste

<!--en:7f16ad43-->
Para classificar o conjunto de teste, usamos a forma afim :eqref:`eq_mdl-naive_bayes_affine`. Calculamos os pesos $w_{iy}$ e deslocamentos $b_y$ a partir de `P_xy` e `P_y`, pontuamos cada imagem de teste nas dez classes em uma única multiplicação de matrizes e salvamos as previsões para a análise a seguir. A regressão softmax atingiu cerca de 83% de acurácia com escores exatamente dessa mesma forma; quanto perdemos ao contar em vez de otimizar?

<!--en:e53b6e8d-->
O naive Bayes classifica corretamente cerca de 71% das imagens de teste, muito acima do baseline de 10% de um palpite aleatório. Como contar não envolve aleatoriedade, esse número é completamente determinístico de uma execução para outra; colocaremos em breve uma barra de erro sobre sua incerteza amostral.

<!--en:17c62bb0-->
A acurácia de treinamento é igualmente informativa. Nas 60 000 imagens usadas para ajustá-lo, o modelo acerta 72% das vezes — apenas um ponto percentual acima das imagens de teste não vistas. Um modelo que tivesse sofrido sobreajuste ao conjunto de treinamento exibiria uma grande diferença entre os dois números; aqui quase não há diferença. Os erros, portanto, não são causados por falta de dados de treinamento. O modelo comete os mesmos erros em seu próprio conjunto de treinamento e em novas imagens porque suas suposições são restritivas demais: na linguagem da :numref:`sec_mdl-statistics`, o erro é dominado por viés em vez de variância. Coletar mais imagens mal faria diferença. O que precisamos é de um conjunto melhor de parâmetros, e nossa comparação com a regressão softmax abaixo confirmará que existe um classificador linear muito melhor dentro exatamente da mesma família de modelos.

<!--en:245ffa89-->
Esses escores logarítmicos também nos permitem verificar o que teria acontecido se tivéssemos avaliado diretamente o produto bruto :eqref:`eq_mdl-naive_bayes`. Como cada escore é o logaritmo natural de um numerador de Bayes, dividir por $\log 10$ fornece seu expoente na base 10. Vamos comparar os numeradores com o menor número positivo em precisão simples e o menor número *normal* em precisão dupla, abaixo do qual a precisão dupla começa a perder exatidão.

<!--en:e62c2add-->
Os numeradores de Bayes vão de cerca de $10^{-32}$ até $10^{-1000}$, com a classe vencedora de uma imagem típica perto de $10^{-81}$. Para 96% das imagens de teste, até mesmo o maior dos dez numeradores fica abaixo do menor ponto flutuante positivo em precisão simples, de modo que produtos brutos em precisão simples veriam dez zeros e não conseguiriam classificá-las. Em precisão dupla, 44% de todos os numeradores caem abaixo do menor float64 normal, embora quase todos pertençam a classes perdedoras. O maior numerador permanece representável para todas as imagens exceto três em dez mil, de modo que o produto bruto em float64 coincide com a acurácia no espaço logarítmico a menos de uma imagem em dez mil. Ainda assim, a precisão dupla sobrevive a 784 pixels apenas com folga modesta: em $10^{-81}$ para um escore vencedor típico, uma entrada quatro vezes mais longa também sofreria underflow em float64. Trabalhar no espaço logarítmico mantém todos os escores confortavelmente dentro da faixa usual de ponto flutuante.

<!--en:98467770-->
## Avaliando o Classificador

<!--en:38e2726e-->
Uma acurácia principal de 71% levanta imediatamente três perguntas. Quão precisa é essa estimativa? Quais confusões explicam os 29% restantes? E podemos confiar nas probabilidades informadas pelo classificador?

<!--en:205f914b-->
### Barras de Erro

<!--en:f2fc7cf4-->
Nossa acurácia de teste é uma média sobre 10 000 imagens de teste aleatórias, de modo que uma amostra de teste diferente produziria um número ligeiramente distinto. Cada imagem de teste gera um único resultado de Bernoulli, acerto ou erro. Trata-se do mesmo lançamento de moeda que abriu o capítulo, realizado uma vez por imagem de teste, de modo que a acurácia observada $\hat p$ é a média amostral de $n$ lançamentos e tem erro padrão $\sqrt{\hat p(1-\hat p)/n}$ (:numref:`sec_mdl-statistics`). Para $\hat p=0.706$ e $n=10{,}000$,

<!--en:7824612d-->
resultando em um intervalo de confiança de 95% que se estende cerca de $0.9$ ponto percentual para cada lado. O bootstrap (:numref:`sec_mdl-statistics`) oferece uma segunda verificação livre de fórmulas: reamostramos as imagens de teste com reposição, recalculamos a acurácia em cada reamostra e tomamos os 95% centrais da distribuição resultante.

<!--en:d0c9c079-->
O intervalo via bootstrap vai de cerca de 0.70 a 0.715, coincidindo com a semilargura binomial de $0.009$. Devemos, portanto, reportar a acurácia como $71\%\pm0.9$ pontos; os dígitos após o ponto decimal em “70.59%” são ruído amostral. Observe que, ao comparar dois classificadores exatamente no mesmo conjunto de teste, seus erros são correlacionados, de modo que uma análise pareada das diferenças por imagem é muito mais precisa do que comparar dois intervalos de confiança separados (Exercício :exref:`ex_mdl-naive-bayes-paired-comparison`).

<!--en:1bf52104-->
### Confusões e Pesos

<!--en:b93f8ffb-->
A acurácia global informa com que frequência o classificador erra; a matriz de confusão da :numref:`sec_classification` informa *como* ele erra. Seguindo a convenção da :numref:`sec_softmax_scratch`, as linhas correspondem às classes previstas e as colunas às classes verdadeiras, de modo que cada coluna mostra onde vão parar as 1000 imagens de teste de uma dada peça.

<!--en:92025f49-->
Uma tabela $10\times10$ de contagens fica muito mais fácil de ler quando destacamos seus maiores erros. Abaixo imprimimos os seis maiores elementos fora da diagonal, formatados da classe verdadeira para a classe prevista, juntamente com a acurácia individual de cada classe (seu elemento diagonal dividido pela soma de sua coluna).

<!--en:dc9bf60b-->
Os erros são fortemente concentrados. Casacos são classificados incorretamente como suéteres 372 vezes e suéteres como casacos 242 vezes; camisas são confundidas com suéteres, casacos e camisetas mais de 200 vezes em cada caso; e sandálias são confundidas com tênis 232 vezes. Calças (91%) e tênis (89%) são fáceis, ao passo que casacos (48%) e camisas (17%) são muito mais difíceis. São exatamente os mesmos dois grupos de confusão com os quais a regressão softmax teve dificuldade na :numref:`sec_softmax_scratch` (as quatro peças da parte superior do corpo e os três tipos de calçado), mas o modelo baseado em contagem sai-se muito pior no grupo superior: a regressão softmax reconheceu camisas entre 40% e 60% das vezes, enquanto o naive Bayes acerta apenas cerca de uma em seis.

<!--en:1c9cad54-->
Seria 71% simplesmente o teto para um classificador linear em pixels binários? A regressão softmax define hiperplanos exatamente da mesma forma, mas escolhe seus pesos minimizando a entropia cruzada de $p(y\mid\mathbf x)$. Vamos treinar a regressão softmax nesses mesmos pixels binários com descida de gradiente estocástica em minilotes para que apenas o procedimento de ajuste seja diferente. A atualização usa o resultado da :numref:`sec_softmax` de que o gradiente da entropia cruzada em relação aos logits é simplesmente o vetor de probabilidades previstas menos o rótulo one-hot.

<!--en:e36a88c8-->
A regressão softmax atinge cerca de 83% de acurácia, doze pontos percentuais à frente do naive Bayes, e reduz aproximadamente pela metade os erros entre suéteres e casacos. A família de modelos lineares em si, portanto, não é o gargalo; a diferença vem inteiramente de como a contagem define os pesos. Identificaremos por que a contagem distorce esses pesos ao inspecionar a calibração a seguir.

<!--en:3165f0cf-->
Primeiro, olhar diretamente para os pesos do naive Bayes mostra em quais características o classificador se apoia para separar duas classes. A diferença de escores entre suéter e casaco é uma função afim com vetor de pesos $\mathbf w_{\text{pullover}}-\mathbf w_{\text{coat}}$: sempre que o pixel $i$ está marcado em vez de em branco, ele desloca o escore em direção a suéter pelo elemento $i$ desse vetor. Vamos traçar esse vetor de diferenças como uma imagem $28\times28$, com vermelho favorecendo suéter e azul favorecendo casaco, e imprimir seu maior elemento ao lado das contagens subjacentes.

<!--en:5adc5400-->
Pixels vermelhos percorrem ambos os lados da imagem e as linhas superiores, onde suéteres são marcados com maior frequência do que casacos. Pixels azuis preenchem o tronco com pesos próximos de $-1$, embora seja um erro interpretar esses pixels azuis como forte evidência a favor de casaco quando marcados. Lembre-se de que cada peso mede o escore de um pixel marcado *em relação* a um pixel em branco. Um pixel do tronco está marcado em cerca de 99% dos suéteres e em mais de 99.5% dos casacos, de modo que vê-lo marcado quase não muda nada — cerca de $-0.01$ nat. O peso de $-1$ é, na verdade, o que o modelo soma em favor de suéter nas raras ocasiões em que um pixel do tronco fica em branco. Na prática, a decisão ocorre ao longo das laterais. Enquanto isso, o maior peso individual, cerca de 3 nats, fica em um canto marcado em cerca de vinte suéteres e zero casacos, o que significa que sua magnitude é controlada sobretudo pela pseudocontagem de Laplace, e não por dados abundantes.

<!--en:df319108-->
Antes de criticarmos ainda mais o ajuste generativo, observe uma vantagem genuína que ele detém sobre um modelo discriminativo. Se alguns pixels estiverem ausentes no momento do teste, digamos ocultos atrás de uma oclusão, o naive Bayes simplesmente descarta seus fatores do produto. Sob o modelo generativo, isso é matematicamente exato, pois marginalizar $p(x_i\mid y)$ sobre ambos os valores de um $x_i$ não observado soma $1$. A regressão softmax não possui regra correspondente de marginalização e precisa imputar valores para os pixels faltantes (Exercício :exref:`ex_mdl-naive-bayes-missing-pixels`).

<!--en:0f5e0631-->
### Calibração

<!--en:30c7f4fc-->
Os escores de classe fazem mais do que ordenar as dez classes. Exponenciá-los recupera os numeradores de Bayes, e normalizá-los recupera o denominador $p(\mathbf x)$ que descartamos antes, de modo que as probabilidades a posteriori do modelo são simplesmente o softmax de seus escores:

<!--en:0f451339-->
Toda previsão vem, portanto, acompanhada de uma confiança declarada, a saber, a maior dessas probabilidades a posteriori. Como na :numref:`sec_classification`, um classificador é *calibrado* quando suas confianças declaradas coincidem com as frequências empíricas: entre todas as previsões feitas com confiança $c$, uma fração $c$ deve estar realmente correta. Para testar a calibração, agrupamos as imagens de teste em faixas de confiança e comparamos a confiança média declarada com a acurácia efetiva em cada faixa.

<!--en:e374e2c6-->
O *erro esperado de calibração* (ECE) condensa essa tabela em um único número: a média ponderada da diferença entre confiança declarada e acurácia obtida ao longo das faixas, ponderada pela fração de imagens de teste em cada faixa. Abaixo calculamos o softmax em sua forma numericamente estável subtraindo primeiro o maior escore (:numref:`subsec_mdl-stable-softmax`), e também imprimimos a diferença mediana entre o maior e o segundo maior escore de classe.

<!--en:30976603-->
O resultado é impressionante: em média, o modelo declara 99% de confiança enquanto acerta apenas 71% de suas previsões. Cerca de 92% de todas as imagens de teste caem na faixa superior, onde o modelo afirma certeza até três casas decimais, mas acerta apenas cerca de 73% das vezes. Nas três faixas inferiores, ele declara entre 73% e 99.6% de confiança enquanto alcança apenas de 35% a 42% de acurácia. Como todas as faixas têm excesso de confiança, o erro esperado de calibração coincide com a diferença entre confiança média e acurácia, cerca de 0.29 — comparado a menos de 0.03 para a regressão softmax na :numref:`sec_classification`. A ordenação das confianças ainda carrega sinal útil, pois a acurácia sobe de faixa em faixa, mas as probabilidades declaradas não podem ser tomadas pelo valor de face.

<!--en:ce03c085-->
O culpado é o mesmo fenômeno que vimos na barra do suéter: pixels correlacionados são contados como evidências independentes. A versão mais simples dessa falha é uma única característica duplicada várias vezes, e a aritmética leva três linhas. Considere duas classes com distribuições a priori $\pi_0$ e $\pi_1$ e uma característica $x$ com razão de verossimilhanças $r(x)=p(x\mid y=1)/p(x\mid y=0)$. Suponha que nosso conjunto de dados contenha $k$ cópias idênticas de $x$. Como todas as $k$ cópias sempre concordam, elas não carregam mais informação do que uma única cópia, de modo que as verdadeiras log-chances a posteriori são $\log(\pi_1/\pi_0)+\log r(x)$. O naive Bayes, porém, trata as cópias como condicionalmente independentes, multiplica $k$ fatores idênticos $p(x\mid y)$ e informa

<!--en:0b78aafa-->
Evidência duplicada multiplica as log-chances por $k$. Quando as distribuições a priori são iguais, multiplicar as log-chances por uma constante positiva nunca inverte seu sinal, de modo que o naive Bayes prevê exatamente a mesma classe para todo $k$, mas afirma chances a posteriori de $\bar r^k$ quando o valor correto seria $\bar r$, com $\bar r=\max(r,1/r)$. Esse é o segundo resultado desta seção que vale lembrar: a ordenação sobrevive, enquanto a confiança entra em colapso.

<!--en:31f35936-->
Um número concreto torna essa inflação nítida. Tome uma pista que acerta 80% das vezes, com $p(x=1\mid y=1)=0.8$ e $p(x=1\mid y=0)=0.2$, de modo que $r=4$ quando a pista está ativa. Uma única cópia fornece a confiança correta de $0.80$. Armazenar duas, três, quatro e cinco cópias eleva a confiança declarada pelo naive Bayes para $0.94$, $0.985$, $0.996$ e $0.999$, embora suas previsões continuem acertando apenas 80% das vezes. Duplicar a palavra “free” em nosso filtro de spam de duas palavras produz o mesmo efeito: as chances da primeira mensagem saltam de $9$ para $\frac23\cdot4.5^2\cdot3=40.5$, elevando sua probabilidade declarada de spam para $0.976$.

<!--en:2a135536-->
Tenha cuidado para não exagerar quão segura está a ordenação: o argumento acima apoia-se em distribuições a priori iguais, e essa ressalva importa. Com chances a priori $\pi_1/\pi_0=1/5$ e $r=4$, uma única cópia fornece chances a posteriori de $4/5$ e prevê corretamente a classe $0$; duas cópias fornecem $16/5$ e invertem a previsão para a classe $1$. Evidência repetida pode sobrepujar uma distribuição a priori que uma única observação não deveria superar. A ordenação permanece intacta apenas quando a evidência já concorda com a distribuição a priori ou quando uma única cópia basta para superá-la.

<!--en:efcbca16-->
No Fashion-MNIST, os 784 pixels não são cópias literais uns dos outros, mas grandes patches deles são fortemente correlacionados. Nossos dois pixels da barra comportaram-se quase como uma única característica contada duas vezes, e dezenas de regiões correlacionadas como essa acumulam-se para criar uma diferença mediana de cerca de 60 nats entre o maior e o segundo maior escore de classe. Como $e^{-60}\approx10^{-26}$, o softmax converte uma diferença de 60 nats em uma confiança declarada de $1.000$. O fato de o naive Bayes ainda ordenar as classes de maneira útil apesar do extremo excesso de confiança é uma propriedade clássica do modelo :cite:`Domingos.Pazzani.1997`. Ainda assim, a ordenação não sai completamente ilesa: patches correlacionados variam de tamanho, de modo que uma região ampla de pixels redundantes pode facilmente superar no voto uma região menor que carrega informação independente. Esse desequilíbrio é uma explicação plausível para os doze pontos percentuais perdidos em relação à regressão softmax, que consegue reduzir o peso de pixels que apenas ecoam seus vizinhos, embora nosso experimento isoladamente não isole esse mecanismo.

<!--en:50b9c716-->
O excesso de confiança admite um reparo pós-ajuste notavelmente simples, que apenas mencionamos aqui. O escalonamento de temperatura (:numref:`sec_classification`) divide cada escore de classe por um único escalar $T$ ajustado em dados retidos de validação, deixando completamente inalterada a ordenação das classes; para $k$ cópias idênticas e distribuições a priori iguais, escolher $T=k$ recupera a distribuição a posteriori exata. O Exercício :exref:`ex_mdl-naive-bayes-temperature-scaling` ajusta $T$ para nosso modelo baseado em contagem. O excesso de confiança tampouco é exclusivo do naive Bayes: redes neurais profundas podem sofrer do mesmo viés, embora tipicamente em menor grau e conforme sua arquitetura e receita de treinamento :cite:`Guo.Pleiss.Sun.Weinberger.2017`, de modo que uma verificação de confiabilidade é boa prática para qualquer classificador cujas probabilidades orientem decisões.

<!--en:9d34a5aa-->
Uma pergunta natural permanece em aberto. Com 6000 imagens por classe, o ajuste discriminativo venceu com folga. Com pouquíssimos exemplos de treinamento, porém, a vantagem frequentemente se inverte: :citet:`Ng.Jordan.2002` provaram que os parâmetros do naive Bayes convergem após um número de exemplos logarítmico na dimensão $d$, ao passo que a regressão logística pode exigir um número linear em $d$. O Exercício :exref:`ex_mdl-naive-bayes-generative-vs-discriminative` explora esse cruzamento em suéteres e casacos.

<!--en:30ac03ff-->
## Resumo

<!--en:3dcb4f74-->
A regra de Bayes transforma um modelo generativo de como cada classe produz suas entradas em um classificador, mas estimar uma tabela irrestrita de $p(\mathbf x\mid y)$ sobre $10^{236}$ imagens binárias é impossível. Supor independência condicional entre as características dada a classe reduz o modelo a uma única frequência por classe e por característica, suavizada por uma pseudocontagem de Laplace, de modo que o treinamento reduz-se a contar. Como o logaritmo do numerador do naive Bayes é afim nas características binárias, o naive Bayes de Bernoulli é um classificador linear exatamente na mesma família de modelos da regressão softmax.

<!--en:697b29bb-->
No Fashion-MNIST, esse classificador baseado em contagem alcança cerca de $71\%\pm0.9$ pontos percentuais, doze pontos abaixo da regressão softmax ajustada diretamente nos mesmos pixels binários. Ele declara uma confiança média de 99%, pois pixels correlacionados são tratados como evidências independentes e evidências duplicadas multiplicam as log-chances. Esse extremo excesso de confiança mostra por que a calibração deve ser verificada sempre que as probabilidades de um classificador forem usadas na prática.

<!--en:2294243a-->
## Exercícios

<!--en:7da238f9-->
1. **XOR e a suposição ingênua.** Os quatro pontos $(0,0)$, $(0,1)$, $(1,0)$ e $(1,1)$ recebem os rótulos $y=x_1\oplus x_2$, isto é, $0$, $1$, $1$ e $0$. Cada ponto ocorre uma vez no conjunto de treinamento.
    1. Calcule as estimativas de máxima verossimilhança de $p(y)$ e de $\theta_{iy}=p(x_i=1\mid y)$, bem como os escores de classe dos quatro pontos. Quais previsões faz a regra de naive Bayes :eqref:`eq_mdl-naive_bayes`?
    1. Mostre que nenhuma escolha de parâmetros do naive Bayes de Bernoulli classifica corretamente todos os quatro pontos, usando a forma afim :eqref:`eq_mdl-naive_bayes_affine` dos escores. Por que parâmetros degenerados $\theta_{iy}\in\{0,1\}$ não ajudam? (Cada classe precisa atribuir probabilidade positiva aos seus dois pontos.)
    1. Substitua os dois fatores $p(x_1\mid y)\,p(x_2\mid y)$ por uma tabela conjunta $p(x_1,x_2\mid y)$. Na linguagem das redes bayesianas :cite:`Koller.Friedman.2009`, isso acrescenta a aresta entre $x_1$ e $x_2$ mostrada no painel direito da :numref:`fig_mdl-naive-independence`. Estime esse modelo a partir dos quatro pontos e mostre que ele os classifica corretamente. Por que seu escore de classe deixa de ser afim em $\mathbf x$?
    1. Dentro de uma classe, sejam $x_1$ e $x_2$ bits justos independentes e seja $x_3=x_1\oplus x_2$. Mostre que cada par entre as três características é independente. Compare a probabilidade de cada um dos oito padrões com o produto das três marginais. Por que verificar todas as correlações par a par dentro de uma classe não basta para confirmar a suposição :eqref:`eq_mdl-naive_assumption`?
   :exlabel:`ex_mdl-naive-bayes-xor`

<!--en:e80a7c37-->
1. **Naive Bayes como regressão logística.** Considere duas classes $y\in\{0,1\}$ com distribuição a priori $\pi_1=p(y=1)$ e parâmetros de Bernoulli $\theta_{iy}=p(x_i=1\mid y)$.
    1. Mostre que a distribuição a posteriori do naive Bayes é $p(y=1\mid\mathbf x)=\operatorname{sigmoid}(\mathbf w^\top\mathbf x+b)$, com $\operatorname{sigmoid}(z)=1/(1+e^{-z})$ e $w_i=\log\frac{\theta_{i1}(1-\theta_{i0})}{\theta_{i0}(1-\theta_{i1})}$. Expresse $b$ em função dos $\theta_{iy}$ e de $\pi_1$. Qual é o sinal de $w_i$ para um pixel marcado com maior frequência na classe $1$ do que na classe $0$?
    1. Mostre que, reciprocamente, todo par $(\mathbf w,b)$ provém de alguma escolha de $\theta_{iy}\in(0,1)$ e $\pi_1\in(0,1)$. Assim, o naive Bayes e a regressão logística definem o mesmo conjunto de distribuições a posteriori e diferem apenas em como o ajustam.
    1. Suponha que as duas classes do conjunto de treinamento sejam linearmente separáveis. Como muda a verossimilhança condicional da regressão logística quando um par separador $(\mathbf w,b)$ é multiplicado por um fator $t\to\infty$? O que isso implica para a estimativa de máxima verossimilhança de $(\mathbf w,b)$? Qual par $(\mathbf w,b)$ o naive Bayes com suavização de Laplace retorna nos mesmos dados?
   :exlabel:`ex_mdl-naive-bayes-discussion-after-eqref-eq`

<!--en:3f340057-->
1. **Distribuições condicionais gaussianas por classe.** Uma única característica satisfaz $x\mid y=0\sim\mathcal N(0,1)$ e $x\mid y=1\sim\mathcal N(0,4)$, e ambas as classes têm probabilidade a priori $1/2$.
    1. Encontre o conjunto dos $x$ que o classificador de Bayes atribui à classe $1$. Por que nenhum limiar sobre $x$ produz esse conjunto? Qual característica transformada converte a fronteira em um limiar?
    1. Em $d$ dimensões, o naive Bayes gaussiano com variâncias específicas por classe tem escore de classe
       $$\log p(y)-\sum_{i=1}^d\left[\frac{(x_i-\mu_{iy})^2}{2\sigma_{iy}^2}+\frac12\log\left(2\pi\sigma_{iy}^2\right)\right].$$
       Mostre que a fronteira entre duas classes é uma superfície quadrática sem termos cruzados $x_ix_j$.
    1. Duas classes em duas dimensões têm distribuições a priori iguais e distribuições condicionais $\mathcal N(\mathbf 0,\boldsymbol\Sigma_+)$ e $\mathcal N(\mathbf 0,\boldsymbol\Sigma_-)$ com $\boldsymbol\Sigma_\pm=\left(\begin{smallmatrix}1&\pm\rho\\\pm\rho&1\end{smallmatrix}\right)$ para algum $0<\rho<1$. Mostre que a diferença entre os dois escores de classe é $2\rho x_1x_2/(1-\rho^2)$, de modo que o classificador de Bayes atribui a classe $+$ exatamente quando $x_1x_2>0$, e que cada escore individual também depende de $x_1^2+x_2^2$. As duas classes têm as mesmas marginais, logo o naive Bayes gaussiano não supera o acaso mesmo com dados ilimitados. Sob $\mathcal N(\mathbf 0,\boldsymbol\Sigma_+)$, vale $P(x_1x_2>0)=\frac12+\frac1\pi\arcsin\rho$ (fórmula de Sheppard). Encontre o erro de Bayes em função de $\rho$ e avalie-o para $\rho=0.1$ e $\rho=0.9$.
   :exlabel:`ex_mdl-naive-bayes-gaussian-boundaries`

<!--en:ae5df3bc-->
1. **Dois modelos de eventos para texto.** Um vocabulário $V$ tem as quatro palavras *goal*, *match*, *vote* e *poll*. O conjunto de treinamento contém três documentos de esportes, “goal goal match”, “goal match match” e “match vote”, e três documentos de política, “vote poll poll”, “vote vote match” e “poll vote”. O modelo multinomial trata um documento como uma sequência de sorteios independentes de palavras a partir de uma distribuição sobre $V$ específica da classe. O modelo de Bernoulli registra para cada palavra de $V$ apenas se ela ocorre ou não no documento.
    1. Estime ambos os modelos com suavização de Laplace. Para o modelo multinomial, some $1$ à contagem de cada palavra em uma classe e $|V|$ à contagem total da classe. Para o modelo de Bernoulli, estime a probabilidade de ocorrência de uma palavra por $(n_{iy}+1)/(n_y+2)$, em que $n_{iy}$ conta os documentos da classe $y$ que contêm a palavra $i$.
    1. Classifique o documento “goal match poll poll” com ambos os modelos. Quais palavras conduzem cada decisão?
    1. Concatene um documento consigo mesmo $k$ vezes. Como mudam as log-chances a posteriori dos dois modelos? Em textos reais, uma palavra que ocorreu uma vez em um documento tende a ocorrer novamente :cite:`Church.Gale.1995`, um achado reproduzido pelo Exercício :exref:`ex_mdl-distributions-word-burstiness` da :numref:`sec_mdl-distributions`. Qual suposição do modelo multinomial isso viola?
   :exlabel:`ex_mdl-naive-bayes-two-event-models`

<!--en:9dfa4f0e-->
1. [code] **Comparação pareada.** O texto comparou o naive Bayes com a regressão softmax por suas acurácias, `pred` contra `pred_sr`.
    1. Aplique bootstrap à diferença de acerto por imagem, usando os mesmos índices reamostrados para ambos os modelos, e reporte um intervalo de 95% para a diferença entre as acurácias.
    1. Compare a largura desse intervalo com a dos dois intervalos marginais e com o erro padrão não pareado $\sqrt{p_1(1-p_1)/n+p_2(1-p_2)/n}$. Calcule a correlação entre os dois vetores de acerto e use-a para explicar por que o pareamento ajuda.
    1. Conte as imagens de teste que ambos os modelos erram, as que apenas o naive Bayes acerta e as que apenas a regressão softmax acerta. Quais dessas contagens determinam a diferença entre as acurácias? Como ficaria a tabela para um modelo que diferisse do naive Bayes apenas por corrigir alguns de seus erros?
   :exlabel:`ex_mdl-naive-bayes-paired-comparison`

<!--en:a0d57b26-->
1. **Evidência duplicada e correlacionada.** Duas classes têm distribuições a priori iguais, e uma característica binária satisfaz $p(x=1\mid y=1)=0.8$ e $p(x=1\mid y=0)=0.2$.
    1. Um pipeline armazena a característica $k$ vezes. Encontre o menor $k$ para o qual o naive Bayes afirma pelo menos 99.9% de confiança em previsões que acertam 80% das vezes.
    1. Armazene agora duas cópias que concordam apenas parcialmente: dado $y$, a segunda cópia é igual à primeira com probabilidade $q$ e, caso contrário, é um novo sorteio da mesma distribuição condicional à classe. Mostre que ambas as cópias têm a mesma marginal que $x$, de modo que o naive Bayes ainda afirma $16/17\approx0.94$ quando ambas valem $1$. Mostre que a distribuição a posteriori correta é $r/(1+r)$ com $r=4(0.8+0.2q)/(0.2+0.8q)$, e avalie-a para $q\in\{1,0.75,0.5,0.25,0\}$. Como a sobrecontagem depende da correlação entre as cópias?
    1. Mostre que dividir cada escore de classe por $T=k$ antes do softmax restaura a distribuição a posteriori correta no item (a). Por que são necessárias distribuições a priori iguais para isso? (O termo a priori também é dividido por $k$.)
   :exlabel:`ex_mdl-naive-bayes-duplicated-features`

<!--en:40c7328a-->
1. [code] **Mudança de rótulos.** Sob mudança de rótulos (:numref:`sec_environment-and-distribution-shift`), a distribuição a priori alvo $p_T(y)$ difere da distribuição a priori de origem $p_S(y)$, enquanto $p(\mathbf x\mid y)$ permanece a mesma.
    1. Mostre que a distribuição a posteriori sob a distribuição a priori alvo satisfaz $p_T(y\mid\mathbf x)\propto p_S(y\mid\mathbf x)\,p_T(y)/p_S(y)$. Por que o naive Bayes não precisa de retreinamento para usá-la?
    1. Construa um conjunto de teste no qual suéteres correspondam a 90% das imagens: todos os 1000 suéteres de teste e 111 imagens sorteadas aleatoriamente das demais classes. Compare a acurácia de `pred` nesse conjunto com a da regra corrigida do item (a), usando $p_T(\text{pullover})=0.9$ e $p_T(y)=1/90$ para cada outra classe.
    1. A correção soma $\log 9\approx2.2$ nats ao escore de suéter e subtrai $2.2$ dos demais. Compare esse valor com as diferenças de escores da célula `#mdl-naive-bayes-calibration-3` e explique a magnitude da mudança medida no item (b).
   :exlabel:`ex_mdl-naive-bayes-label-shift`

<!--en:7b102511-->
1. [code] **Escalonamento de temperatura.** ● O Exercício :exref:`ex_mdl-naive-bayes-duplicated-features` mostra que dividir os escores de classe por $T=k$ desfaz uma duplicação de $k$ vezes das características. Para o Fashion-MNIST, a duplicação efetiva é desconhecida, e o escalonamento de temperatura :cite:`Guo.Pleiss.Sun.Weinberger.2017` ajusta $T$ em dados retidos: a distribuição a posteriori torna-se o softmax de $s_y(\mathbf x)/T$.
    1. Reajuste o modelo nas primeiras $50{,}000$ imagens de treinamento e escolha $T$ minimizando a log-verossimilhança negativa média da distribuição a posteriori nas $10{,}000$ restantes. Por que $T$ não altera a acurácia de teste?
    1. Aplique o $T$ ajustado aos escores do mesmo modelo de $50{,}000$ imagens no conjunto de teste e repita a tabela de confiabilidade da célula `#mdl-naive-bayes-calibration-3` com os limites de faixa $0$, $0.5$, $0.7$, $0.9$, $0.99$ e $1$. Compare a confiança média declarada com a acurácia.
    1. No cenário do Exercício :exref:`ex_mdl-naive-bayes-duplicated-features`, mostre que o desvio padrão da diferença de escores em dados reais é $\sqrt k$ vezes o desvio padrão previsto pelo modelo. Calcule o quadrado dessa razão para os pares suéter/casaco, camiseta/camisa e suéter/camisa, e compare-o com o $T$ ajustado.
    1. Aplique a correção da distribuição a priori do Exercício :exref:`ex_mdl-naive-bayes-label-shift` à distribuição a posteriori escalonada por temperatura, no conjunto de teste construído naquele exercício. Por que a distribuição a priori corrigida altera muito mais previsões após o escalonamento de temperatura?
   :exlabel:`ex_mdl-naive-bayes-temperature-scaling`

<!--en:4cb400c9-->
1. [code] **Pixels faltantes.** Oculte uma metade aleatória dos pixels de cada imagem de teste usando uma máscara booleana `M` com a forma de `X_test`, igual a `True` nos pixels visíveis.
    1. Mostre que, sob o modelo, marginalizar um pixel oculto fora de $p(\mathbf x\mid y)$ remove seu fator, de modo que o escore dos pixels visíveis é $\log p(y)+\sum_{i\text{ visible}}\log p(x_i\mid y)$. Implemente isso com dois produtos matriciais, `(X_test * M) @ np.log(P_xy).T + ((1 - X_test) * M) @ np.log(1 - P_xy).T`, somados ao logaritmo da distribuição a priori, e compare a acurácia com os 71% das imagens completas.
    1. Em vez disso, preencha os pixels ocultos com $0$, com $1$ ou com a média das imagens de treinamento, e pontue com a forma afim. Explique cada acurácia a partir da :eqref:`eq_mdl-naive_bayes_affine`; o que preencher com $0$ soma ao escore de cada classe?
    1. Avalie a regressão softmax do texto nas imagens com pixels ocultos definidos como $0$. Qual operação falta a um modelo discriminativo que o modelo generativo usou no item (a)?
   :exlabel:`ex_mdl-naive-bayes-missing-pixels`

<!--en:905d616c-->
1. [extended] **Aprendizado generativo versus discriminativo.** ●● :citet:`Ng.Jordan.2002` comparam o naive Bayes com a regressão logística, que pelo Exercício :exref:`ex_mdl-naive-bayes-discussion-after-eqref-eq` ajusta a mesma família de distribuições a posteriori maximizando a verossimilhança condicional. Eles demonstram que os parâmetros do naive Bayes aproximam-se de seus valores populacionais após um número de exemplos logarítmico em $d$. Para a regressão logística, o número de exemplos necessário para aproximar-se de seu erro assintótico é no máximo linear em $d$ e, no pior caso, também pelo menos linear em $d$. Em muitos de seus $15$ conjuntos de dados, o naive Bayes apresenta menor erro de teste em conjuntos pequenos de treinamento e a regressão logística em conjuntos grandes.
    1. Suponha que cada classe tenha pelo menos $m$ exemplos de treinamento. Use a desigualdade de Hoeffding (:numref:`sec_mdl-concentration-generalization`) e a cota da união para mostrar que todas as $2d$ estimativas não suavizadas $\hat\theta_{iy}$ de um modelo de duas classes ficam a uma distância de no máximo $\varepsilon$ de seus valores populacionais com probabilidade de pelo menos $1-\delta$ quando
       $$m\ge\frac{\log(4d/\delta)}{2\varepsilon^2}.$$
       Avalie a cota para $d=784$, $\varepsilon=0.05$ e $\delta=0.05$.
    1. Uma cota uniforme sobre $|\hat\theta_{iy}-\theta_{iy}|$ não limita por si só a variação dos escores de classe. Por que não, para pixels com $\theta_{iy}$ próximo de $0$ ou de $1$, como o pixel de canto que carrega o maior peso suéter-casaco no texto? O que deve ser suposto sobre os $\theta_{iy}$ para que os escores convirjam na mesma taxa dos parâmetros?
    1. Restrinja os dados a suéteres e casacos. Para os tamanhos totais do conjunto de treinamento $n\in\{10,20,50,100,200,500,1000,2000,5000\}$ e para todas as $12{,}000$ imagens, sorteie subconjuntos aleatórios de treinamento contendo ambas as classes, $20$ para cada tamanho até $n=200$ e $5$ para cada tamanho maior. Ajuste o naive Bayes com suavização de Laplace e a regressão logística sem decaimento de pesos. Para $n$ pequeno, os dados de treinamento são linearmente separáveis e, pelo Exercício :exref:`ex_mdl-naive-bayes-discussion-after-eqref-eq`c, a perda logística não tem minimizador; portanto, execute um número fixo de passos de gradiente em lote completo a partir da inicialização em zero. Trace os erros médios de teste de ambos os classificadores contra $n$ em um eixo logarítmico usando `d2l.plot`. Em qual faixa de $n$, se houver alguma, o naive Bayes apresenta menor erro?
    1. Repita o item (c) com dados sintéticos nos quais vale a suposição ingênua: sorteie rótulos balanceados e amostre cada pixel independentemente de $\mathrm{Bernoulli}(\theta_{iy})$, com os $\theta_{iy}$ estimados a partir de todas as imagens de treinamento das duas classes. Como mudam as duas curvas de aprendizado e seus erros assintóticos?
    1. O Teorema 4 de :citet:`Ng.Jordan.2002` limita o excesso de erro do naive Bayes pela probabilidade de a diferença de escores do modelo populacional ficar próxima de zero. Compare essa probabilidade nos pixels reais e nos dados sintéticos do item (d), e explique como essa comparação, juntamente com os erros assintóticos dos itens (c) e (d), dá conta dos dois pares de curvas de aprendizado.
   :exlabel:`ex_mdl-naive-bayes-generative-vs-discriminative`

<!--en:2fcf4a1f-->
[Discussões](https://d2l.discourse.group/t/418)

<!--en:f8d644e1-->
[Discussões](https://d2l.discourse.group/t/1100)

<!--en:847c7565-->
[Discussões](https://d2l.discourse.group/t/1101)

<!--en:847c7565-2-->
[Discussões](https://d2l.discourse.group/t/1101)

<!--en:ad1a4b34-->
Naive Bayes e Classificadores Generativos vs. Discriminativos<br>**generativo vs. discriminativo · independência condicional · suavização de Laplace · linearidade das log-chances · calibração e excesso de confiança**

<!--en:cdbb7a1f-->
::: {.slide title="10^236 Imagens Binárias, Apenas 60 000 Exemplos de Treinamento"}

<!--en:ccb1ec6c-->
[Motivação e Explosão Combinatória]{.kicker}

<!--en:06bfbcc7-->
Em capítulos anteriores, treinamos a regressão softmax no Fashion-MNIST executando descida de gradiente diretamente sobre a probabilidade condicional do rótulo $p(y \mid \mathbf{x})$ ($7{,}850$ parâmetros, acurácia $\approx 83\%$). E se, em vez disso, modelarmos como cada classe de peça de vestuário gera suas imagens $p(\mathbf{x} \mid y)$ e a invertermos pela regra de Bayes?

<!--en:8bcfc1e2-->
- **A barreira combinatória:** mesmo que cada um dos $d = 28 \times 28 = 784$ pixels seja simplificado a um único bit binário $x_i \in \{0, 1\}$ (marcado ou em branco), existem $2^{784} \approx 10^{236}$ imagens binárias distintas.

<!--en:a36d653c-->
- **Tabelas de consulta irrestritas são impossíveis:** especificar uma distribuição arbitrária $p(\mathbf{x} \mid y)$ exige $2^{784} - 1$ probabilidades livres por classe, ao passo que todo o nosso conjunto de treinamento tem apenas $60{,}000$ imagens ($6{,}000$ por classe).

<!--en:a80fe847-->
- **O atalho do naive Bayes:** supor que, uma vez conhecida a classe $y$, as $d$ características são condicionalmente independentes — reduzindo o treinamento à contagem de frequências de pixels individuais e a previsão à soma de log-chances.

<!--en:c2e62719-->
::: {.slide title="Regra de Bayes: Rotas Generativa vs. Discriminativa"}

<!--en:140639c5-->
[Duas Famílias de Classificadores]{.kicker}

<!--en:3c842c97-->
- **Rota generativa (naive Bayes):** ajuste $p(\mathbf{x} \mid y)$ e $p(y)$ separadamente para cada classe e depois inverta pelo numerador de Bayes $p(y)\prod_i p(x_i \mid y)$.

<!--en:1e793eea-->
- **Rota discriminativa (regressão softmax):** pule a modelagem de $p(\mathbf{x} \mid y)$ e otimize diretamente a fronteira de decisão $p(y \mid \mathbf{x})$ pela NLL condicional.

<!--en:28e6bee8-->
::: {.slide title="A Suposição Ingênua de Independência Condicional"}

<!--en:d1d2a0bb-->
[Fatorando a Densidade Condicional à Classe]{.kicker}

<!--en:fe882cdf-->
- **Esquecendo o histórico de características:** o naive Bayes supõe que, dada a classe $y$, conhecer uma característica $x_i$ nada mais informa sobre qualquer outra característica $x_j$:
  $$p(\mathbf{x} \mid y) = \prod_{i=1}^d p(x_i \mid y)$$

<!--en:313fa164-->
- **Redução exponencial de parâmetros:** para $d = 784$ características binárias e $K = 10$ classes, $2^{784} - 1$ parâmetros por classe colapsam em $784$ frequências de Bernoulli $\theta_{iy} = p(x_i = 1 \mid y)$ (cada uma estimada com erro padrão $\le \frac{0.5}{\sqrt{6000}} \approx 0.0065$).

<!--en:5f5bdd82-->
- **Independência conjunta vs. par a par:** características não correlacionadas par a par não implicam independência condicional conjunta (p. ex., se $x_1, x_2$ são bits justos e $x_3 = x_1 \oplus x_2$, cada par é independente, mas $p(1,1,1) = 0 \neq \frac{1}{8}$).

<!--en:1c9ce51b-->
::: {.slide title="Exemplo Resolvido: Um Filtro de Spam de Duas Palavras à Mão"}

<!--en:b08ecb18-->
[Razões de Verossimilhanças Multiplicativas]{.kicker}

<!--en:e41684d8-->
- **Multiplicando evidências:** chances a priori ($2/3$), presença de `"free"` ($\times 4.5$) e ausência de `"meeting"` ($\times 3.0$) multiplicam-se em chances a posteriori $9:1$ ($P = 0.90$).

<!--en:70533c54-->
- **Log-chances aditivas:** no espaço logarítmico, multiplicar razões de verossimilhanças torna-se somar log-chances ($-0.41 + 1.50 + 1.10 = +2.20$ nats).

<!--en:773dd669-->
::: {.slide title="Contagem de Máxima Verossimilhança e Vetos de Contagem Zero"}

<!--en:39c3e00f-->
[Suavização Soma-Um de Laplace]{.kicker}

<!--en:353bfa84-->
Sob independência condicional, a log-verossimilhança do conjunto de treinamento desacopla-se em uma log-verossimilhança independente de lançamentos de moeda para cada classe $y$ e característica $i$ (em que $n_y$ é a contagem da classe e $n_{iy}$ é a contagem da característica ativa na classe $y$):

<!--en:89ffa8ef-->
- **Patologia de contagem zero do MLE bruto ($\hat{\theta}_{iy} = n_{iy}/n_y$):** sempre que $n_{iy} = 0$ (como `"meeting"` em nossos $4$ e-mails de spam de treinamento), $\hat{\theta}_{iy} = 0$ e qualquer exemplo de teste futuro com $x_i = 1$ recebe numerador de Bayes igual a $0$ para a classe $y$, de modo que uma única característica veta a classe inteira.

<!--en:1e8ed807-->
- **Suavização de Laplace (média a posteriori Beta):** acrescentar um exemplo positivo imaginário e um exemplo negativo imaginário produz a média a posteriori sob uma distribuição a priori uniforme $\mathrm{Beta}(1,1)$:
  $$\hat{\theta}_{iy} = \frac{n_{iy} + 1}{n_y + 2} \in (0, 1)$$
  Com suavização, um e-mail contendo tanto `"free"` quanto `"meeting"` recebe probabilidade de spam $0.32$ em vez de $0$.

<!--en:134262d9-->
::: {.slide title="Evitando Underflow de Ponto Flutuante no Espaço Logarítmico"}

<!--en:1d7f3c62-->
[Escores Aditivos de Classe]{.kicker}

<!--en:1d1ce785-->
Multiplicar $d = 784$ probabilidades de pixels $\prod_{i=1}^{784} p(x_i \mid y)$ diretamente em aritmética de ponto flutuante falha de modo catastrófico: se cada fator vale $1/2$, o produto é $2^{-784} \approx 10^{-236}$, muito abaixo do menor subnormal positivo em `float32` ($1.4 \times 10^{-45}$). Tomar o logaritmo converte o produto no **escore de classe** aditivo:

<!--en:077c822d-->
Inspecionar os expoentes decimais $\log_{10} = s_y(\mathbf{x}) / \log 10$ nas $10{,}000$ imagens de teste do Fashion-MNIST confirma por que o espaço logarítmico é indispensável:

<!--en:ddd90c3c-->
::: {.slide title="Teorema: O Naive Bayes de Bernoulli É um Classificador Linear"}

<!--en:2568fb5b-->
[Matriz de Pesos de Log-Chances e Deslocamento]{.kicker}

<!--en:9b4be85c-->
Para características binárias $x_i \in \{0, 1\}$, podemos escrever $\log p(x_i \mid y) = x_i \log\theta_{iy} + (1 - x_i)\log(1 - \theta_{iy})$. Agrupar os termos que multiplicam $x_i$ e os termos independentes de $x_i$ revela que todo escore de classe é uma **função afim de $\mathbf{x}$**:

<!--en:ad8ebdc8-->
- **Arquitetura idêntica à da regressão softmax:** o naive Bayes de Bernoulli armazena uma matriz de pesos $10 \times 784$ $\mathbf{W}$ (em que $w_{iy}$ são as log-chances de o pixel $i$ estar marcado na classe $y$) e um vetor de vieses de $10$ elementos $\mathbf{b}$ (em que $b_y$ é o log-escore de uma imagem toda em branco).

<!--en:00d4aa93-->
- **Equivalência binária com a regressão logística:** para $K = 2$ classes, $p(y = 1 \mid \mathbf{x}) = \operatorname{sigmoid}\bigl((\mathbf{w}_1 - \mathbf{w}_0)^\top \mathbf{x} + b_1 - b_0\bigr)$.

<!--en:23497d37-->
- **Fronteiras do naive Bayes gaussiano:** para $x_i \mid y \sim \mathcal{N}(\mu_{iy}, \sigma_{iy}^2)$ contínuo, variâncias compartilhadas ($\sigma_{iy}^2 = \sigma_i^2$) cancelam os termos quadráticos $x_i^2$ produzindo uma fronteira **linear**, enquanto variâncias específicas por classe produzem uma fronteira **quadrática diagonal** sem termos cruzados $x_i x_j$.

<!--en:9784bba2-->
::: {.slide title="Geometria de Hiperplanos Generativos vs. Discriminativos"}

<!--en:d8f3bd2f-->
[Por Que Características Correlacionadas Inclinam a Fronteira]{.kicker}

<!--en:947782ef-->
- **Mesma classe de hipóteses lineares, ajustes diferentes:** por que dois classificadores lineares exatamente na mesma família de modelos atingem taxas de erro diferentes?

<!--en:2a4bc89b-->
- **Ajuste generativo ingênuo (à esquerda, $19\%$ de erro):** quando as características $x_1, x_2$ são correlacionadas dentro de cada classe, as nuvens verdadeiras inclinam-se diagonalmente. O naive Bayes gaussiano ajusta elipses alinhadas aos eixos ($\operatorname{Cov} = \operatorname{diag}$), e inverter essas elipses mal especificadas pela regra de Bayes posiciona o hiperplano no ângulo errado.

<!--en:5acd1b58-->
- **Ajuste discriminativo direto (à direita, $7\%$ de erro):** ajustar diretamente $p(y \mid \mathbf{x})$ alinha o hiperplano à inclinação da correlação, atingindo a taxa ótima de erro de Bayes.

<!--en:47516cf7-->
::: {.slide title="Treinando o Naive Bayes no Fashion-MNIST em Quatro Linhas"}

<!--en:5b479bd3-->
[Contagem em Passagem Única em Código]{.kicker}

<!--en:fab6ee17-->
Após binarizar o Fashion-MNIST ($x_i = 1$ onde quer que a intensidade em tons de cinza seja $> 0$, resultando em uma fração global de pixels marcados de $0.50$), ajustar todos os $7{,}850$ parâmetros requer uma única passagem de contagem com zero passos de gradiente:

<!--en:e79b6bb7-->
- **Por que a suavização de Laplace é inegociável:** tênis nunca marcam $57$ pixels próximos ao topo do quadro durante o treinamento, e $5$ imagens de teste marcam um pixel que sua classe verdadeira nunca marcou em $6{,}000$ exemplos de treinamento — sem as pseudocontagens $+1 / +2$, todas as $5$ receberiam escore $-\infty$ para sua classe verdadeira.

<!--en:b093df2d-->
::: {.slide title="Modelos Médios Aprendidos vs. Amostras de Pixels Geradas"}

<!--en:47027d6d-->
[O Que o Modelo Generativo Lembra e o Que Esquece]{.kicker}

<!--en:4f04e8b6-->
**Modelos Médios por Pixel de Cada Classe ($\hat{\theta}_{iy}$)**

<!--en:a931097e-->
**Amostras de Moedas Independentes por Pixel**

<!--en:18b14184-->
- **Os modelos médios refletem as marginais dos dados:** cada modelo médio à esquerda é exatamente a média por pixel de $6{,}000$ imagens de treinamento; qualquer modelo que reproduza as marginais dos dados possui exatamente os mesmos modelos médios.

<!--en:d4b16fde-->
- **As amostras expõem a falácia da independência:** lançar $784$ moedas independentes com probabilidades $\hat{\theta}_{iy}$ (à direita) produz bordas salpicadas e serrilhadas porque pixels vizinhos de contorno não se coordenam.

<!--en:bee84fa3-->
::: {.slide title="Quantificando a Falha de Independência em Peças Reais"}

<!--en:2d6f9bcd-->
[Transições por Linha e Correlações na Barra]{.kicker}

<!--en:a471f981-->
Podemos medir a falha da independência condicional tanto globalmente (contando transições entre tinta e fundo ao longo de cada linha horizontal) quanto localmente (em dois pixels adjacentes na linha $26$, colunas $14$ e $15$, ao longo da barra inferior de suéteres):

<!--en:19620fc2-->
- **Quase uma única característica registrada duas vezes:** cada pixel da barra está marcado em $55\%$ dos suéteres. A independência prevê ambos marcados juntos em $0.55^2 = 30\%$ dos suéteres, enquanto nos dados reais ambos estão marcados juntos em **$54\%$** dos suéteres.

<!--en:0672c48b-->
::: {.slide title="Inferência Vetorizada e Barras de Erro via Bootstrap"}

<!--en:456a1645-->
[Acurácia de Teste de 70.6% +/- 0.9%]{.kicker}

<!--en:199ab188-->
Usando a forma afim $s_y(\mathbf{x}) = \mathbf{w}_y^\top \mathbf{x} + b_y$, uma única multiplicação de matrizes `X_test @ W.T + b` classifica todas as $10{,}000$ imagens de teste, e $1{,}000$ reamostragens bootstrap verificam o erro padrão binomial:

<!--en:86d95e34-->
- **Alto viés, sobreajuste quase nulo:** a acurácia de treinamento ($71.7\%$) fica apenas cerca de $1$ ponto percentual acima da acurácia de teste ($70.6\% \pm 0.9\%$). Coletar mais dados de treinamento não corrige os $29\%$ de erro restantes — o gargalo é o **viés** da suposição de independência.

<!--en:84f5e5a4-->
::: {.slide title="Confronto Direto: Naive Bayes vs. Regressão Softmax"}

<!--en:1474b258-->
[Mesma Família Linear, Objetivo Diferente]{.kicker}

<!--en:a12090b4-->
Seria $71\%$ o melhor que qualquer classificador linear por hiperplanos consegue fazer em pixels $28 \times 28$ binarizados? Treinar a regressão softmax exatamente nos mesmos vetores binários $\mathbf{X}$ minimizando a entropia cruzada $-\sum_i \log p(y_i \mid \mathbf{x}_i)$ resolve a questão:

<!--en:3984e686-->
- **Um salto de $12$ pontos percentuais dentro da mesma família de modelos:** a regressão softmax atinge **cerca de $83\%$** de acurácia e reduz aproximadamente pela metade as confusões suéter$\leftrightarrow$casaco (cerca de $300$ contra $614$) porque a descida de gradiente discriminativa ajusta os pesos conjuntamente para evitar contar duas vezes patches de pixels correlacionados.

<!--en:9ec9e2c6-->
::: {.slide title="Analisando a Matriz de Confusão entre Grupos de Peças"}

<!--en:d09f07b7-->
[Onde a Contagem Tem Mais Dificuldade]{.kicker}

<!--en:e0eb0c4b-->
Extrair os seis maiores elementos fora da diagonal da matriz de confusão $10 \times 10$ $N_{ij}$ (em que a coluna $j$ é a classe verdadeira e a linha $i$ é a classe prevista) mostra exatamente onde o naive Bayes perde esses $12$ pontos:

<!--en:b8f9c7af-->
- **Dois grandes grupos de confusão:** as quatro peças de manga comprida/parte superior do corpo (casaco, suéter, camisa, camiseta) e as três classes de calçado (sandália, tênis, bota) concentram a grande maioria dos erros, com camisas reconhecidas apenas **$17\%$** das vezes.

<!--en:b922892b-->
- **Silhuetas distintas continuam fáceis:** classes com ocupação espacial única, como calças ($91\%$) e tênis ($89\%$), são separadas de forma limpa mesmo por contagens independentes de pixels.

<!--en:6b88886d-->
::: {.slide title="Visualizando os Pesos Discriminantes de Log-Chances"}

<!--en:47f35a52-->
[Interpretando w_pullover - w_coat]{.kicker}

<!--en:fa42270c-->
- **Diferença linear de log-chances ($\mathbf{w}_{\text{pullover}} - \mathbf{w}_{\text{coat}}$):** quando o pixel $i$ está marcado ($x_i = 1$) em vez de em branco ($x_i = 0$), ele desloca as log-chances entre suéter e casaco em $w_{i,\text{pullover}} - w_{i,\text{coat}}$ nats.

<!--en:6ea25d8b-->
- **Por que o tronco azul ($-1$ nat) não vota em casaco quando marcado:** pixels do tronco estão marcados em $\approx 99.0\%$ dos suéteres e em $\approx 99.6\%$ dos casacos, de modo que ver um pixel marcado no tronco desloca a log-razão em $\log\frac{0.990}{0.996} \approx -0.006$ nat. O peso de $-1$ nat vem de $-\log\frac{1-0.990}{1-0.996}$: é a penalidade quando um pixel do tronco fica *em branco*.

<!--en:e71d0431-->
- **As decisões ocorrem ao longo das laterais vermelhas:** pixels externos das mangas e dos ombros conduzem a separação efetiva em peças marcadas.

<!--en:11ee39e9-->
::: {.slide title="Auditoria de Calibração: 99.2% de Confiança vs. 70.6% de Acurácia"}

<!--en:149cbf91-->
[Erro Esperado de Calibração (ECE)]{.kicker}

<!--en:95c46a29-->
Exponenciar e normalizar os escores de classe recupera as probabilidades a posteriori do modelo $p(y \mid \mathbf{x}) = \frac{\exp s_y(\mathbf{x})}{\sum_{y'} \exp s_{y'}(\mathbf{x})}$. Agrupar as $10{,}000$ previsões de teste em faixas de confiança expõe um severo **excesso de confiança**:

<!--en:83580eca-->
**92% das imagens de teste afirmam confiança $\ge 99.9\%$ (`1.000`):** em todo o conjunto de teste, a diferença mediana entre os dois maiores escores de classe é de **$60$ nats** ($e^{-60} \approx 10^{-26}$), produzindo um Erro Esperado de Calibração de $\mathrm{ECE} = 0.29$ (comparado a $< 0.03$ para a regressão softmax).

<!--en:052d1692-->
::: {.slide title="Por Que Características Correlacionadas Causam Extremo Excesso de Confiança"}

<!--en:b4b10ceb-->
[O Teorema da Evidência Duplicada]{.kicker}

<!--en:b25afe35-->
- **A duplicação multiplica as log-chances por $k$:** quando uma pista com razão de verossimilhanças $r = 4$ ($80\%$ de acurácia verdadeira) é copiada $k = 5$ vezes, o naive Bayes informa chances $4^5 = 1024$ ($99.9\%$ de confiança).

<!--en:d7df09cb-->
- **Reparo:** o escalonamento de temperatura $s_y(\mathbf{x})/T$ com $T = k$ restaura log-chances calibradas sem alterar a ordenação das classes sob distribuições a priori iguais.

<!--en:95e73be7-->
::: {.slide title="Reparo Pós-Ajuste: Escalonamento de Temperatura e Mudança de Rótulos"}

<!--en:bed13cdf-->
[Corrigindo Probabilidades Sem Retreinamento]{.kicker}

<!--en:12482acf-->
Dois ajustes operacionais corrigem as probabilidades do naive Bayes no momento do teste sem tocar nas $7{,}840$ frequências aprendidas de pixels $\hat{\theta}_{iy}$:

<!--en:5ccd06b8-->
- **1. Escalonamento de temperatura ($p_T(y \mid \mathbf{x}) = \operatorname{softmax}\bigl(s_y(\mathbf{x})/T\bigr)$):** dividir cada escore de classe por uma única temperatura escalar $T > 1$ (ajustada minimizando a NLL em uma divisão retida de validação) reduz as diferenças de escores de $60$ nats de volta a log-chances calibradas sem alterar $\operatorname{argmax}_y s_y(\mathbf{x})$. Para $k$ características duplicadas sob distribuições a priori iguais, escolher $T = k$ recupera a distribuição a posteriori exata.

<!--en:78adc8b5-->
- **2. Adaptação à mudança de rótulos sem retreinamento:** se a distribuição a priori das classes em implantação $p_T(y)$ diferir da distribuição a priori de treinamento $p_S(y)$ enquanto $p(\mathbf{x} \mid y)$ permanecer fixa (*mudança de rótulos*), um classificador generativo atualiza seu deslocamento em uma linha:
  $$s_y^{\mathrm{target}}(\mathbf{x}) = s_y^{\mathrm{source}}(\mathbf{x}) + \log\frac{p_T(y)}{p_S(y)}$$
  (Observe que o escalonamento de temperatura deve ser aplicado *antes* de somar o deslocamento da distribuição a priori, para que a soma de características de $60$ nats não sufoque um deslocamento a priori de $2.2$ nats.)

<!--en:aa24b3d7-->
::: {.slide title="Onde Classificadores Generativos Vencem: Características Faltantes"}

<!--en:327674dd-->
[Marginalização Analítica Exata]{.kicker}

<!--en:f32707ad-->
- **Marginalização exata:** somar sobre pixels ocluídos $j \in \mathcal{U}$ simplesmente descarta seus fatores do escore $s_y(\mathbf{x}_{\mathcal{V}}) = \log p(y) + \sum_{i \in \mathcal{V}} \log p(x_i \mid y)$.

<!--en:38fb3677-->
- **Armadilha da imputação por zero:** definir $x_j = 0$ em $\mathbf{w}_y^\top\mathbf{x} + b_y$ trata pixels ocluídos como fundo em branco observado por meio de $b_y = \log p(y) + \sum_j \log(1-\theta_{jy})$.

<!--en:9ffe30cf-->
::: {.slide title="O Cruzamento de Complexidade Amostral de Ng e Jordan (2002)"}

<!--en:6ac9ebaf-->
[Curvas de Aprendizado O(log d) vs. O(d)]{.kicker}

<!--en:331b6f07-->
- **$n$ pequeno (o naive Bayes pode vencer):** como as frequências de pixels $1\text{D}$ são desacopladas, uma cota da união sobre $2d$ parâmetros requer apenas $n = O(\log d)$ amostras para atingir seu piso assintótico (baixa variância, maior viés).

<!--en:df3f03f7-->
- **$n$ grande (o discriminativo vence):** a regressão logística/softmax ajusta $d$ pesos acoplados e pode exigir $n = O(d)$ amostras, mas alcança erro assintótico menor. No conjunto completo de treinamento do Fashion-MNIST: cerca de $83\%$ contra $71\%$ de acurácia.

<!--en:bb42bee3-->
- **As curvas são um esquema do teorema.** Verificar se e onde elas se cruzam no Fashion-MNIST fica como exercício.

<!--en:8df44132-->
::: {.slide title="Comparação entre Classificadores Generativos e Discriminativos"}

<!--en:9f41cf81-->
[Síntese Comparativa]{.kicker}

<!--en:1e4a6c96-->
| Dimensão | Naive Bayes de Bernoulli (generativo) | Regressão logística / softmax (discriminativa) |

<!--en:adcf4423-->
| **Objetivo probabilístico** | Verossimilhança conjunta $\prod_i p(\mathbf{x}_i \mid y_i)\,p(y_i)$ | Verossimilhança condicional $\prod_i p(y_i \mid \mathbf{x}_i)$ |

<!--en:b5cd81d3-->
| **Escore de decisão $s_y(\mathbf{x})$** | Afim $\mathbf{w}_y^\top \mathbf{x} + b_y$ ($w_{iy} = \log\frac{\theta_{iy}}{1-\theta_{iy}}$) | Afim $\mathbf{w}_y^\top \mathbf{x} + b_y$ (ajustado diretamente por SGD) |

<!--en:54ab405b-->
| **Algoritmo de treinamento** | Contagem em forma fechada em passagem única ($O(nd)$) | Otimização iterativa por gradiente ao longo de épocas |

<!--en:dc2bcbbd-->
| **Complexidade amostral** | **$O(\log d)$** exemplos até o piso assintótico | **$O(d)$** exemplos até o piso assintótico |

<!--en:c657efae-->
| **Acurácia assintótica ($n \gg d$)** | Menor ($70.6\%$ no Fashion-MNIST; alto viés) | Maior ($\approx 83\%$ no Fashion-MNIST; baixo viés) |

<!--en:0e5a3a14-->
| **Calibração de probabilidades** | Severo excesso de confiança ($\mathrm{ECE} = 0.29$; dupla contagem) | Bem calibrada ($\mathrm{ECE} < 0.03$) |

<!--en:ae32d906-->
| **Características faltantes no teste** | Marginalização exata em forma fechada (descarta fatores) | Sem regra de marginalização; requer imputação |

<!--en:db472332-->
::: {.slide title="Teste de Conceitos: Naive Bayes e Calibração"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:24a5f3cd-->
1. **O naive Bayes de Bernoulli consegue aprender XOR?** Suponha $y = x_1 \oplus x_2$ nos quatro pontos binários $(0,0), (0,1), (1,0), (1,1)$. Por que nenhuma escolha de parâmetros $\theta_{iy} \in (0, 1)$ do naive Bayes de Bernoulli consegue classificar corretamente os quatro pontos?

<!--en:c3fcefad-->
2. **Pista duplicada contra uma distribuição a priori forte:** duas classes têm chances a priori $\frac{\pi_1}{\pi_0} = \frac{1}{5}$. Uma característica binária $x=1$ tem razão de verossimilhanças $r = \frac{p(x=1\mid y=1)}{p(x=1\mid y=0)} = 4$, e o pipeline duplica $x$ três vezes ($k = 3$). Qual classe a distribuição a posteriori verdadeira prevê, e qual classe o naive Bayes prevê?

<!--en:527ecfca-->
3. **Por que preencher com zeros não é marginalizar:** no escore afim $s_y(\mathbf{x}) = \mathbf{w}_y^\top \mathbf{x} + b_y$, por que definir um pixel ocluído $x_i = 0$ deixa de marginalizar $x_i$ fora de $p(\mathbf{x} \mid y)$?

<!--en:55575ea1-->
::: {.slide title="Teste de Conceitos: Naive Bayes e Calibração (cont.)"}

<!--en:929b7671-2-->
[Verifique Seu Entendimento]{.kicker}

<!--en:557b98b6-->
**Respostas:**

<!--en:549fd1ab-->
1. O naive Bayes de Bernoulli produz um escore afim de log-chances $(\mathbf{w}_1 - \mathbf{w}_0)^\top \mathbf{x} + (b_1 - b_0)$, cuja fronteira de decisão é um único hiperplano reto, enquanto o XOR não é linearmente separável (e, de fato, cada frequência marginal vale $\hat{\theta}_{iy} = 1/2$, tornando todos os pesos $w_{iy} = \log 1 = 0$).

<!--en:df2c568e-->
2. As chances a posteriori verdadeiras são $\frac{1}{5} \times 4 = \frac{4}{5} < 1$, prevendo a **classe $0$** ($p(y=1\mid x=1) = 4/9 \approx 44\%$). O naive Bayes calcula chances $\frac{1}{5} \times 4^3 = \frac{64}{5} = 12.8 > 1$, invertendo a previsão para a **classe $1$** com $92.8\%$ de confiança declarada.

<!--en:75647432-->
3. Como $b_y = \log p(y) + \sum_{j=1}^d \log(1 - \theta_{jy})$ já inclui $\log(1 - \theta_{iy})$ para cada pixel, definir $x_i = 0$ pontua o pixel $i$ como **fundo em branco observado** ($p(x_i=0\mid y) = 1-\theta_{iy}$) em vez de descartar o fator do pixel $i$ ($1$).

<!--en:c8912351-->
::: {.slide title="Resumo: Naive Bayes e Classificação Generativa"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:f932efc8-->
| Conceito | Forma matemática | Papel estatístico e no aprendizado profundo |

<!--en:29f45595-->
| **Regra de Bayes generativa** | $\hat{y} = \operatorname{argmax}_y p(\mathbf{x} \mid y)\,p(y)$ | Inverte um modelo de dados condicional à classe em um classificador |

<!--en:cbfaa886-->
| **Fatoração ingênua** | $p(\mathbf{x} \mid y) = \prod_{i=1}^d p(x_i \mid y)$ | Reduz $2^d - 1$ elementos de tabela por classe a $d$ marginais independentes |

<!--en:039f7267-->
| **Suavização de Laplace** | $\hat{\theta}_{iy} = \frac{n_{iy} + 1}{n_y + 2}$ (média $\mathrm{Beta}(1,1)$) | Evita que combinações característica-classe não vistas ($n_{iy} = 0$) vetem a classe $y$ |

<!--en:6b9c92a7-->
| **Escore afim de log-chances** | $s_y(\mathbf{x}) = \mathbf{w}_y^\top \mathbf{x} + b_y$, $w_{iy} = \log\frac{\theta_{iy}}{1-\theta_{iy}}$ | Demonstra que o naive Bayes de Bernoulli é um classificador linear na família softmax |

<!--en:7bba0e4b-->
| **Viés de evidência duplicada** | $\log\text{odds}_{\mathrm{NB}} = \log\frac{\pi_1}{\pi_0} + k\log r(x)$ | Características correlacionadas multiplicam log-chances, inflando a confiança ($\mathrm{ECE} = 0.29$) |

<!--en:39894a9b-->
| **Contrapartida de Ng–Jordan** | Naive Bayes: $O(\log d)$ amostras; Logística: $O(d)$ | A contagem generativa converge mais rápido em $n$ pequeno; o SGD discriminativo vence em $n$ grande |
