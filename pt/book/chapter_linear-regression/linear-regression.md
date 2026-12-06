<!--en:a44c40a3-->
# Regressão Linear

<!--en:1fb08372-->
Suponha que você queira estimar o preço de venda de uma casa a partir de sua área útil e de sua idade. Ao contrário da classificação, que atribui uma entrada a uma categoria discreta, a *regressão* prevê uma grandeza numérica contínua. Encontrar uma regra que mapeie entradas quantitativas em uma saída numérica tem uma ilustre linhagem de dois séculos. Em 1805, Adrien-Marie Legendre publicou o *método dos mínimos quadrados* para determinar órbitas de cometas a partir de observações astronômicas ruidosas :cite:`Legendre.1805`; quatro anos depois, Carl Friedrich Gauss fundamentou os mínimos quadrados na teoria das probabilidades ao perguntar qual distribuição dos erros de medição torna o ajuste de mínimos quadrados o mais provável, chegando à distribuição gaussiana :cite:`Gauss.1809` (tendo já usado o método em 1801 para relocalizar o recém-descoberto planeta anão Ceres após seu desaparecimento atrás do brilho solar).

<!--en:efe96852-->
Hoje, a regressão impulsiona desde escores de risco clínico e previsão de demanda até os cabeçotes de caixas delimitadoras em detectores de objetos. Melhor ainda, a *regressão linear*, em que a previsão é uma combinação afim das entradas, apresenta quase todos os conceitos centrais do aprendizado profundo em um cenário simples o bastante para ser analisado inteiramente à mão. Vista como um grafo computacional, a regressão linear é um único neurônio artificial: uma *camada totalmente conectada* com uma unidade de saída. Nesta seção, formulamos o modelo e a perda quadrática, resolvemos o problema tanto analiticamente via equações normais quanto iterativamente via *descida de gradiente estocástica em minilotes* (o otimizador fundamental do aprendizado profundo), comparamos operações vetorizadas sobre arrays com laços em Python e conectamos a função de perda à estimação por máxima verossimilhança sob diferentes distribuições de ruído.

<!--en:12b218dc-->
## O Modelo e a Perda

<!--en:2d4aff8a-->
### Características e Rótulos

<!--en:aa614115-->
Para estimar o preço de venda de uma casa a partir de sua área (em metros quadrados) e de sua idade (em anos), coletamos um *conjunto de treinamento* com vendas históricas. Cada casa nesse registro é um *exemplo* (ou *ponto de dados*, *amostra* ou *instância*). A grandeza que desejamos prever, aqui o preço, é o *rótulo* (ou *alvo*), enquanto os atributos mensuráveis nos quais baseamos a previsão (área e idade) são as *características* (ou *covariáveis*).

<!--en:09a4dd4d-->
Suponha que nosso conjunto de dados contenha $n$ exemplos. Nós os indexamos por $i \in \{1, \ldots, n\}$, escrevendo $\mathbf{x}^{(i)} = (x_1^{(i)}, x_2^{(i)})^\top \in \mathbb{R}^2$ para o vetor de características da casa $i^{\textrm{th}}$ e $y^{(i)} \in \mathbb{R}$ para seu preço de venda observado. De modo mais geral, quando cada exemplo é descrito por $d$ características, temos $\mathbf{x}^{(i)} \in \mathbb{R}^d$, e o conjunto de dados completo é a coleção de pares $\{(\mathbf{x}^{(1)}, y^{(1)}), \ldots, (\mathbf{x}^{(n)}, y^{(n)})\}$.

<!--en:80932ea8-->
### O Modelo Linear

<!--en:c7eea090-->
Todo método de aprendizado supervisionado começa com uma *classe de modelos*: uma família parametrizada de funções que mapeiam características em previsões. A hipótese linear postula que o alvo pode ser aproximado por uma soma ponderada das características acrescida de um deslocamento:

<!--en:868111f1-->
Aqui, $w_{\textrm{area}}$ e $w_{\textrm{age}}$ são os *pesos*, e $b$ é o *viés* (também chamado de *deslocamento* ou *intercepto*). Cada peso define a influência marginal de sua característica — quanto o preço previsto muda a cada metro quadrado extra de área, mantendo fixa a idade —, enquanto o viés $b$ ancora a previsão quando todas as características valem zero. Mesmo que nenhuma casa real tenha área zero, manter $b$ é essencial: sem ele, o plano ajustado é forçado a passar pela origem, restringindo severamente as funções que nosso modelo consegue expressar. A rigor, a :eqref:`eq_price-area` é uma função *afim* das características (uma aplicação linear somada a uma translação constante), embora o aprendizado de máquina se refira universalmente a ela como um modelo linear.

<!--en:a2a0b3c9-->
Com $d$ características, a previsão $\hat{y}$ do modelo (em que o circunflexo distingue uma estimativa do rótulo observado $y$) assume a forma

<!--en:0c9479d2-->
em que $\mathbf{w} = (w_1, \ldots, w_d)^\top \in \mathbb{R}^d$ reúne os pesos em um único vetor coluna. Sempre que avaliamos o modelo em todos os $n$ exemplos de uma só vez, empilhamos os vetores de características $\mathbf{x}^{(i)}$ como as linhas da *matriz de projeto* $\mathbf{X} \in \mathbb{R}^{n \times d}$ e as previsões $\hat{y}^{(i)}$ no vetor coluna $\hat{\mathbf{y}} \in \mathbb{R}^n$:

<!--en:4a372166-->
em que o viés escalar $b$ é somado a cada componente de $\mathbf{X}\mathbf{w}$ via broadcasting (:numref:`subsec_broadcasting`). A :numref:`fig_linreg_design_matrix` ilustra as formas envolvidas. Buscar o melhor preditor linear resume-se agora a encontrar os parâmetros $(\mathbf{w}, b) \in \mathbb{R}^d \times \mathbb{R}$ que façam $\hat{\mathbf{y}}$ aproximar os rótulos observados $\mathbf{y} = (y^{(1)}, \ldots, y^{(n)})^\top$ tão bem quanto possível. Mesmo quando a relação verdadeira entre características e rótulos é apenas aproximadamente linear e está contaminada por fatores não medidos e ruído de medição, um modelo linear oferece com frequência um baseline rápido, interpretável e surpreendentemente competitivo.

<!--en:e6dfb56a-->
![As formas em $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b$, ilustradas para $n = 6$ exemplos e $d = 3$ características. Cada linha de $\mathbf{X}$ é um exemplo e produz um elemento de $\hat{\mathbf{y}}$ (sombreado); $\mathbf{w}$ guarda um peso por coluna, e o escalar $b$ sofre broadcasting para todos os $n$ elementos.](../img/mdl-linreg-design-matrix.svg)

<!--en:99405d98-->
### A Perda Quadrática

<!--en:6bbf30e3-->
Antes de podermos buscar os melhores parâmetros, precisamos de uma medida quantitativa de quão mal um candidato $(\mathbf{w}, b)$ erra os rótulos observados. Uma *função de perda* atribui uma penalidade não negativa à discrepância entre a previsão $\hat{y}$ e o valor verdadeiro $y$, anulando-se quando ambos coincidem. Em regressão, a escolha padrão é o *erro quadrático*:

<!--en:84734df4-->
O fator $\frac{1}{2}$ é pura conveniência algébrica: cancela o fator $2$ que desce quando diferenciamos o quadrado, mantendo inalterada a localização do mínimo. Como a diferença $\hat{y}^{(i)} - y^{(i)}$ é elevada ao quadrado, superestimações e subestimações de mesma magnitude são penalizadas simetricamente, ao passo que erros grandes são penalizados muito mais severamente que erros pequenos: uma previsão que erra por $3$ incorre em nove vezes a perda de uma que erra por $1$. Geometricamente (:numref:`fig_fit_linreg`), cada resíduo $\hat{y}^{(i)} - y^{(i)}$ é a distância vertical entre o ponto de dados e a reta de regressão, e $2\,l^{(i)}$ é a área do quadrado construído sobre esse segmento vertical.

<!--en:be0f99a5-->
![Ajustando uma reta aos dados pela minimização da soma dos quadrados dos resíduos verticais.](../img/fit-linreg.svg)

<!--en:1f3914e9-->
Para avaliar $(\mathbf{w}, b)$ em todo o conjunto de treinamento de $n$ exemplos, tiramos a média das perdas por exemplo, formando a *perda* empírica (ou *custo* / *função objetivo*):

<!--en:972a26e2-->
Dividir por $n$ coloca a função objetivo em escala por exemplo, de modo que dobrar o tamanho do conjunto de dados não dobra a magnitude numérica da perda nem de seus gradientes. Treinar o modelo significa resolver o problema de otimização

<!--en:08c6aeae-->
Como os erros são elevados ao quadrado, uma previsão que erra por $10$ incorre em cem vezes a penalidade de uma previsão que erra por $1$; por isso, um único rótulo corrompido pode dominar todo o ajuste. Para ver quão severamente isso ocorre, coloquemos vinte pontos sobre a reta $y = 2x$, corrompamos um único rótulo para $y^{(6)} = 10{,}000$ (como faria um erro de digitação) e ajustemos uma reta pela origem $\hat{y} = wx$ de duas maneiras: primeiro pelo minimizador em forma fechada da perda quadrática $w = \sum_i x^{(i)} y^{(i)} / \sum_i (x^{(i)})^2$, e segundo minimizando o *erro absoluto médio* $\frac{1}{n}\sum_i |w x^{(i)} - y^{(i)}|$ sobre uma grade fina de inclinações candidatas:

<!--en:5520ff09-->
Um único ponto corrompido em vinte arrasta a inclinação de perda quadrática de $2.00$ até $22.88$, enquanto a inclinação pelo erro absoluto não sai de $2.00$. Sob perda quadrática, um erro de quase $10{,}000$ supera a atração combinada dos dezenove pontos limpos; sob erro absoluto, sua influência cresce apenas linearmente, de modo que os dezenove pontos limpos vencem facilmente na votação. Qual comportamento é desejável depende do tipo de ruído que esperamos encontrar em nossos rótulos — pergunta que respondemos a partir dos primeiros princípios na :numref:`subsec_normal_distribution_and_squared_loss`.

<!--en:c632279b-->
## Minimizando a Perda

<!--en:d165ae79-->
Como encontramos $(\mathbf{w}^*, b^*)$ quando há $d$ características e $n$ exemplos? A regressão linear é um dos raríssimos modelos em aprendizado de máquina que admitem tanto uma fórmula exata em forma fechada quanto um otimizador iterativo escalável. Comparar os dois revela por que o aprendizado profundo favorece amplamente métodos iterativos baseados em gradiente.

<!--en:e0f552db-->
### As Equações Normais

<!--en:336a4300-->
Primeiro, podemos absorver o viés escalar $b$ no vetor de pesos anexando uma coluna constante de $1$s à matriz de projeto: cada entrada passa a ser $(\mathbf{x}^{(i)}, 1)^\top \in \mathbb{R}^{d+1}$ e o vetor de parâmetros passa a ser $(\mathbf{w}, b)^\top \in \mathbb{R}^{d+1}$ (ou, de modo equivalente, podemos centralizar tanto $\mathbf{X}$ quanto $\mathbf{y}$ por suas médias amostrais; veja o Exercício :exref:`ex_linear-regression-centering`). Escrevendo $\mathbf{X}$ e $\mathbf{w}$ nessa notação aumentada, a perda resume-se a

<!--en:767b83e5-->
Podemos encontrar seu mínimo global por álgebra pura, completando o quadrado sem calcular derivadas, sempre que $\mathbf{X}^\top\mathbf{X}$ for invertível (o que vale se e somente se as colunas de $\mathbf{X}$ forem linearmente independentes, exigindo $n \geq d$). Defina $\hat{\mathbf{w}} = (\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top\mathbf{y}$, de modo que $\mathbf{X}^\top\mathbf{X}\hat{\mathbf{w}} = \mathbf{X}^\top\mathbf{y}$. Somar e subtrair $\mathbf{X}\hat{\mathbf{w}}$ dentro da norma e expandir o quadrado fornece

<!--en:3ea1556e-->
Observe o termo cruzado ao final:

<!--en:9d1e0b82-->
Ele se anula identicamente para *todo* $\mathbf{w}$. O que resta é uma soma de duas normas quadráticas não negativas. O primeiro termo, $\|\mathbf{y} - \mathbf{X}\hat{\mathbf{w}}\|_2^2$, não depende de $\mathbf{w}$; o segundo termo, $\|\mathbf{X}(\hat{\mathbf{w}} - \mathbf{w})\|_2^2$, vale zero se e somente se $\mathbf{w} = \hat{\mathbf{w}}$ (pois $\mathbf{X}$ tem posto coluna completo). Assim, $\hat{\mathbf{w}}$ é o único minimizador global. Poderíamos chegar à mesma equação via cálculo igualando a zero o gradiente $\nabla_{\mathbf{w}} L(\mathbf{w}) = -\frac{1}{n}\mathbf{X}^\top(\mathbf{y} - \mathbf{X}\mathbf{w})$, o que produz as clássicas *equações normais*:

<!--en:c69aa201-->
Quando as colunas de $\mathbf{X}$ são linearmente dependentes (por exemplo, quando duas características são redundantes ou quando $d > n$), $\mathbf{X}^\top\mathbf{X}$ é singular: ainda existe um minimizador de mínimos quadrados, mas infinitos vetores de pesos atingem a mesma perda mínima (Exercício :exref:`ex_linear-regression-singular-design-matrix`).

<!--en:9b7f0e80-->
Em código, você quase nunca deve formar $(\mathbf{X}^\top\mathbf{X})^{-1}$ explicitamente; solucionadores dedicados de mínimos quadrados (`lstsq`) usam fatorações QR ou SVD muito mais estáveis numericamente a um custo semelhante. Verifiquemos as equações normais no modelo de reta com três pontos da :numref:`sec_calculus`, com entradas $0, 1, 2$, rótulos $1, 1, 0$ e linhas aumentadas $(1, \textrm{input})$, de modo que $\hat{\mathbf{w}} = (w_1, w_2)^\top = (7/6, -1/2)^\top$ guarda primeiro o intercepto e depois a inclinação. Verificamos também que o vetor de resíduos $\mathbf{r} = \mathbf{X}\hat{\mathbf{w}} - \mathbf{y} = (1/6, -1/3, 1/6)^\top$ satisfaz $\mathbf{X}^\top\mathbf{r} = \mathbf{0}$ até a precisão de `float32`:

<!--en:0e7c244a-->
### Mínimos Quadrados como Projeção

<!--en:73ad7360-->
Por que essas equações são chamadas de *normais*? A :eqref:`eq_linreg-pythagoras`, com o termo cruzado nulo, é literalmente o teorema de Pitágoras em $\mathbb{R}^n$ (:numref:`fig_linreg_projection`). Conforme $\mathbf{w}$ percorre $\mathbb{R}^d$, os possíveis vetores de previsão $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w}$ varrem um subespaço $d$-dimensional de $\mathbb{R}^n$: o espaço coluna (ou subespaço gerado pelas colunas) de $\mathbf{X}$. Em geral, o vetor observado de rótulos $\mathbf{y} \in \mathbb{R}^n$ não pertence a esse subespaço, pois nenhuma combinação linear das $d$ colunas de características reproduz todas as $n$ observações ruidosas.

<!--en:86d49cf6-->
![Mínimos quadrados como projeção ortogonal em $\mathbb{R}^n$. O espaço coluna de $\mathbf{X}$ contém todo vetor de previsão $\mathbf{X}\mathbf{w}$; o ponto mais próximo de $\mathbf{y}$ é a projeção ortogonal $\hat{\mathbf{y}} = \mathbf{X}\hat{\mathbf{w}}$, cujo resíduo $\mathbf{y} - \hat{\mathbf{y}}$ é perpendicular (normal) a cada coluna de $\mathbf{X}$.](../img/mdl-linreg-projection.svg)

<!--en:d6457e04-->
Minimizar $\|\mathbf{y} - \mathbf{X}\mathbf{w}\|_2^2$ significa encontrar o ponto $\hat{\mathbf{y}} = \mathbf{X}\hat{\mathbf{w}}$ no espaço coluna de $\mathbf{X}$ mais próximo de $\mathbf{y}$ na distância euclidiana. Pela geometria elementar, o ponto mais próximo em um subespaço plano é a *projeção ortogonal* de $\mathbf{y}$ sobre esse subespaço: o único ponto cujo vetor diferença $\mathbf{y} - \mathbf{X}\hat{\mathbf{w}}$ é perpendicular (*normal*) a cada coluna de $\mathbf{X}$. Exigir que $\mathbf{y} - \mathbf{X}\hat{\mathbf{w}}$ seja ortogonal a todas as colunas de $\mathbf{X}$ escreve-se $\mathbf{X}^\top(\mathbf{y} - \mathbf{X}\hat{\mathbf{w}}) = \mathbf{0}$, que nada mais é do que as equações normais.

<!--en:f52725f6-->
### Descida de Gradiente Estocástica em Minilotes

<!--en:0732eeac-->
Se a regressão linear possui uma solução analítica de uma linha, por que não parar aqui? Dois obstáculos inviabilizam soluções em forma fechada em todo o aprendizado profundo moderno:

<!--en:dc824a33-->
1. **Escalonamento computacional:** formar $\mathbf{X}^\top\mathbf{X} \in \mathbb{R}^{d \times d}$ custa $O(nd^2)$ operações e resolver o sistema de $d \times d$ custa $O(d^3)$. Quando um conjunto de dados tem milhões de exemplos e um modelo tem milhões ou bilhões de parâmetros, armazenar ou inverter uma matriz de $d \times d$ está completamente fora de cogitação.

<!--en:8908cc97-->
2. **Não linearidade:** assim que substituímos a perda quadrática por outra função objetivo (como a entropia cruzada no :numref:`chap_classification`) ou empilhamos camadas ocultas não lineares (:numref:`chap_perceptrons`), simplesmente deixa de existir solução em forma fechada.

<!--en:e7daf21a-->
Em vez disso, treinamos quase todo modelo de aprendizado profundo iterativamente usando a *descida de gradiente* e suas variantes estocásticas. Lembre-se da :numref:`sec_calculus` de que o gradiente $\nabla L(\mathbf{w}, b)$ aponta na direção de maior crescimento da perda. Dar um passo na direção *oposta* reduz a perda; contudo, avaliar o gradiente completo $\nabla L(\mathbf{w}, b) = \frac{1}{n}\sum_{i=1}^n \nabla l^{(i)}(\mathbf{w}, b)$ exige percorrer todos os $n$ exemplos de treinamento apenas para dar um único passo nos parâmetros. Quando $n = 10^7$, a descida de gradiente em lote completo é extremamente lenta e estatisticamente desperdiçadora, pois o gradiente médio sobre 100 exemplos escolhidos ao acaso já é uma estimativa útil da média sobre 10 milhões. A precisão dessa estimativa depende do tamanho da amostra, e não do tamanho do conjunto de dados de onde ela foi sorteada.

<!--en:78262fff-->
A *descida de gradiente estocástica em minilotes* (SGD em minilotes) explora essa redundância estatística. Em cada passo $t$, sorteamos um pequeno *minilote* aleatório $\mathcal{B}_t \subset \{1, \ldots, n\}$ de $|\mathcal{B}|$ exemplos, tiramos a média dos gradientes da perda apenas sobre $\mathcal{B}_t$ e atualizamos os parâmetros com uma *taxa de aprendizado* (tamanho de passo) positiva $\eta > 0$:

<!--en:b6a9571e-->
Como $\mathcal{B}_t$ é amostrado uniformemente do conjunto de treinamento, o gradiente no minilote é um *estimador não viesado* do verdadeiro gradiente em lote completo, com erro padrão decaindo à taxa $1/\sqrt{|\mathcal{B}|}$. Para a regressão linear sob a perda quadrática :eqref:`eq_mse`, diferenciar $l^{(i)} = \frac{1}{2}(\mathbf{w}^\top\mathbf{x}^{(i)} + b - y^{(i)})^2$ explicitamente fornece a regra de atualização

<!--en:c4521f1e-->
Veja o que cada termo faz: o escalar $\mathbf{w}^\top\mathbf{x}^{(i)} + b - y^{(i)}$ é o erro de previsão com sinal no exemplo $i$. Se o modelo superestima ($\hat{y}^{(i)} > y^{(i)}$), a atualização subtrai um múltiplo de $\mathbf{x}^{(i)}$ de $\mathbf{w}$ e desloca $b$ para baixo, aproximando a próxima previsão de $y^{(i)}$. Note também a distinção conceitual: $\mathbf{w}$ e $b$ são *parâmetros do modelo* aprendidos pela otimização, ao passo que o tamanho do minilote $|\mathcal{B}|$ e a taxa de aprendizado $\eta$ são *hiperparâmetros* escolhidos antes do início do treinamento (e ajustados em dados retidos de validação, como discutimos na :numref:`sec_generalization_basics`).

<!--en:8d67b747-->
### Ruído do Gradiente e a Taxa de Aprendizado

<!--en:949f19e0-->
Como a trajetória do SGD em minilotes se compara à da descida de gradiente em lote completo? Considere as curvas de nível da perda empírica $L(\mathbf{w})$ em torno da solução de mínimos quadrados $\hat{\mathbf{w}}$ (:numref:`fig_linreg_gd_sgd`). A descida de gradiente em lote completo calcula o gradiente de $L$ sobre todos os $n$ exemplos a cada passo, avançando suavemente através das curvas de nível elípticas até o mínimo $\hat{\mathbf{w}}$ (desde que $\eta$ não seja tão grande a ponto de ultrapassar o mínimo e divergir).

<!--en:3dcf5ae0-->
O SGD em minilotes segue um caminho diferente. Mesmo no mínimo global $\hat{\mathbf{w}}$, no qual o gradiente médio sobre todos os $n$ exemplos é zero, exemplos individuais ruidosos continuam tendo resíduos não nulos $\hat{y}^{(i)} - y^{(i)} \neq 0$. Um minilote aleatório $\mathcal{B}_t$ quase nunca tem seus gradientes por exemplo se cancelando exatamente em zero. Consequentemente, com taxa de aprendizado constante $\eta$, o SGD em minilotes desce rapidamente até uma pequena vizinhança de $\hat{\mathbf{w}}$ e passa a flutuar indefinidamente dentro de uma *bola de ruído* em torno de $\hat{\mathbf{w}}$ cujo raio ao quadrado escala como $\eta / |\mathcal{B}|$.

<!--en:2656cc7a-->
![A descida de gradiente em lote completo (preto) avança suavemente ao longo do gradiente de $L$ até o mínimo $\hat{\mathbf{w}}$, percorrendo todos os $n$ exemplos a cada passo. O SGD em minilotes (colorido) dá $n/|\mathcal{B}|$ passos baratos por época usando estimativas ruidosas do gradiente, descendo rapidamente até uma pequena bola de ruído em torno de $\hat{\mathbf{w}}$; dividir a taxa de aprendizado por quatro (à direita) encolhe a bola.](../img/mdl-linreg-gd-sgd.svg)

<!--en:d36fbf7d-->
Reduzir $\eta$ pela metade ou dobrar $|\mathcal{B}|$ encolhe essa bola terminal de ruído, e fazer $\eta \to 0$ decair ao longo do treinamento permite que os iterados se estabilizem em $\hat{\mathbf{w}}$ (:numref:`chap_optimization`). Na prática, porém, alcançar o fundo da perda de treinamento com dez casas decimais raramente é desejável: nosso objetivo final é obter baixo erro em dados *inéditos* e, como o próprio $\hat{\mathbf{w}}$ já difere dos parâmetros populacionais verdadeiros por um erro estatístico de estimação da ordem de $1/\sqrt{n}$, uma pequena oscilação da otimização dentro dessa incerteza estatística nada custa em termos de generalização.

<!--en:8723eb32-->
### Vetorização para Ganho de Velocidade

<!--en:98621d3d-->
Ao implementar as atualizações em minilotes da :eqref:`eq_linreg_batch_update`, você nunca deve percorrer os exemplos $i \in \mathcal{B}_t$ um a um em um laço Python. Em vez disso, *vetorizamos* o cálculo, expressando toda a passagem direta e o passo de gradiente do minilote como operações com arrays e matrizes despachadas para bibliotecas C++/CUDA que rodam em paralelo em unidades vetoriais SIMD ou núcleos de GPU.

<!--en:f02b9c5e-->
Para ver a diferença na prática, meçamos o tempo para prever os rótulos de $n = 1{,}000$ exemplos com pesos $\mathbf{w} = (2, -3.4)^\top$ e viés $b = 4.2$: primeiro um exemplo por vez em um laço `for` do Python e depois todos os $1{,}000$ exemplos simultaneamente com um único produto matricial `X @ w + b`:

<!--en:8ba88358-->
Nossa função auxiliar de medição `seconds` executa primeiro uma chamada de aquecimento (para absorver custos únicos de inicialização e compilação JIT) e chama `wait` antes de parar o cronômetro, já que frameworks para GPU e aceleradores despacham operações de forma assíncrona e podem retornar ao Python enquanto o hardware ainda está calculando.

<!--en:30075075-->
Embora ambos os caminhos realizem a mesma aritmética, calcular todas as $1{,}000$ previsões em uma única chamada vetorizada é centenas de vezes mais rápido. O laço paga a sobrecarga do interpretador Python e a latência de disparo de kernels em cada exemplo individual, ao passo que a multiplicação de matrizes paga essa sobrecarga uma única vez e entrega o lote inteiro a uma única rotina compilada de álgebra linear. Ao longo de todo este livro, vetorizar sobre minilotes — transformando $n$ produtos internos $\mathbf{w}^\top\mathbf{x}^{(i)}$ em um único produto matriz-vetor $\mathbf{X}\mathbf{w}$ — é o hábito isolado mais importante para escrever código rápido de aprendizado profundo.

<!--en:928a6b07-->
## Perda Quadrática e Ruído Gaussiano

<!--en:5060e633-->
Até aqui, motivamos a perda de erro quadrático $\frac{1}{2}(\hat{y} - y)^2$ pela conveniência geométrica e pela simplicidade de suas derivadas. Façamos agora a pergunta mais profunda de Gauss: *qual hipótese probabilística sobre os dados torna a minimização do erro quadrático a escolha estatisticamente ótima?*

<!--en:72bae4b6-->
### A Distribuição Normal

<!--en:e56cf8da-->
Lembre-se da distribuição normal (ou gaussiana) com média $\mu$ e variância $\sigma^2$ (desvio padrão $\sigma$), cuja densidade de probabilidade é

<!--en:2630cf8a-->
Essa densidade forma uma curva simétrica em forma de sino centrada em $\mu$, cuja largura é definida pelo desvio padrão $\sigma$ (cerca de 68% da probabilidade concentra-se a menos de $\sigma$ da média e cerca de 95% a menos de $2\sigma$). Como o desvio *ao quadrado* $(x - \mu)^2$ aparece dentro da exponencial negativa, desvios extremos são extraordinariamente improváveis: um valor situado a $5\sigma$ da média tem densidade $e^{-12.5} \approx 4 \times 10^{-6}$ vezes a do pico. Escrevemos $\epsilon \sim \mathcal{N}(\mu, \sigma^2)$ para denotar uma variável aleatória normalmente distribuída. Como somas de muitas pequenas perturbações independentes convergem para uma distribuição normal (:numref:`subsec_mdl-gaussian-clt`), a gaussiana é o modelo padrão natural para ruídos de medição bem-comportados.

<!--en:0bcbd8c4-->
Formalmente, a regressão linear com ruído gaussiano aditivo supõe que cada rótulo observado seja o sinal linear somado a um termo independente de ruído normal:

<!--en:2fefe4bb-->
Sob esse modelo, a média condicional $\mathbb{E}[y \mid \mathbf{x}]$ é de fato $\mathbf{w}^\top \mathbf{x} + b$ (coincidindo com a :numref:`subsec_linear_model`), e os rótulos se dispersam simetricamente em torno da reta com a mesma escala de ruído $\sigma$ em toda entrada $\mathbf{x}$ (:numref:`fig_linreg_gaussian_noise`).

<!--en:2201da38-->
![O modelo de ruído gaussiano. Para cada entrada $x$, o rótulo $y$ é sorteado de uma densidade normal $p(y \mid x)$ centrada na reta $wx + b$, com a mesma largura em toda parte.](../img/mdl-linreg-gaussian-noise.svg)

<!--en:73a5f16e-->
### Máxima Verossimilhança

<!--en:bde000ad-->
Sob esse modelo de ruído gaussiano aditivo, dadas as características $\mathbf{x}$, a distribuição condicional do rótulo observado $y$ é normal com média $\mathbf{w}^\top\mathbf{x} + b$ e variância $\sigma^2$:

<!--en:9e960224-->
Segundo o princípio da *máxima verossimilhança*, devemos escolher $(\mathbf{w}, b)$ de modo a maximizar a densidade de probabilidade condicional de observar todo o conjunto de dados $\{y^{(1)}, \ldots, y^{(n)}\}$ dados $\{\mathbf{x}^{(1)}, \ldots, \mathbf{x}^{(n)}\}$. Supondo que os exemplos sejam sorteados de forma independente, a verossimilhança do conjunto de dados fatora-se no produto $\prod_{i=1}^n P(y^{(i)} \mid \mathbf{x}^{(i)})$. Maximizar um produto positivo equivale a minimizar seu logaritmo negativo, a *log-verossimilhança negativa*:

<!--en:075e341c-->
Observe atentamente os dois termos à direita. O primeiro termo, $\frac{n}{2}\log(2\pi\sigma^2)$, não depende de $\mathbf{w}$ nem de $b$. O segundo termo é simplesmente $\frac{n}{\sigma^2} L(\mathbf{w}, b)$, nossa perda de erro quadrático médio multiplicada pela constante positiva $n/\sigma^2$. Portanto, minimizar a perda de erro quadrático produz o *estimador de máxima verossimilhança* de $(\mathbf{w}, b)$ sob ruído gaussiano independente e homocedástico, qualquer que seja o valor de $\sigma^2$.

<!--en:994708f3-->
### Escolhendo uma Perda a Partir de um Modelo de Ruído

<!--en:d0a5fce2-->
O que faz a perda quadrática quando o ruído *não* é gaussiano? A resposta nem sequer depende de verossimilhança. Fixe uma entrada $\mathbf{x}$ e pergunte qual único número $c$ minimiza o erro quadrático esperado $\mathbb{E}[(y - c)^2 \mid \mathbf{x}]$. Igualar a derivada $2(c - \mathbb{E}[y \mid \mathbf{x}])$ a zero fornece a média condicional $c = \mathbb{E}[y \mid \mathbf{x}]$, para qualquer distribuição de ruído com variância finita. O erro absoluto esperado $\mathbb{E}[|y - c| \mid \mathbf{x}]$, por sua vez, é minimizado pela *mediana* condicional. Se o inclinarmos de modo que cada unidade de subestimação custe $q$ e cada unidade de superestimação custe $1 - q$, o minimizador passa a ser o quantil de ordem $q$; quem trabalha com previsão de demanda, que precisa com mais frequência de um nível de atendimento de 90% do que de uma média, chama essa função de *perda pinball*. O rótulo corrompido na :numref:`subsec_linear-regression-loss-function` ilustrou essa diferença: a média acompanha um único valor extremo, enquanto a mediana o ignora. Escolher uma perda significa, portanto, escolher qual estatística de $y$ o modelo prevê, qualquer que seja o ruído real.

<!--en:5c0b6ed5-->
A conexão com máxima verossimilhança acrescenta uma receita criteriosa para projetar funções de perda sempre que o ruído gaussiano *não* for o modelo adequado da realidade (:numref:`fig_linreg-loss-menu`):

<!--en:0f1fd16e-->
| Tipo de saída | Modelo de ruído | Perda (log-verossimilhança negativa) | Estatística prevista |

<!--en:63c4f684-->
| valor real, ruído bem-comportado | gaussiano | erro quadrático (esta seção) | média de $y$ |

<!--en:bb73e177-->
| valor real, outliers ou caudas pesadas | Laplace | erro absoluto (Exercício :exref:`ex_linear-regression-laplace-noise`) | mediana de $y$ |

<!--en:58dcb058-->
| positiva, flutuações multiplicativas (preços) | gaussiano em $\log y$ | erro quadrático em $\log y$ (Exercício :exref:`ex_linear-regression-beyond-gaussian-noise`) | média de $\log y$ |

<!--en:8dde0231-->
| contagens (vendas, chegadas) | Poisson | $\nu(\mathbf{x}) - y \log \nu(\mathbf{x})$ (Exercício :exref:`ex_linear-regression-counting-apples`) | média de $y$ |

<!--en:0c768553-->
- **Outliers de cauda pesada (ruído de Laplace $\rightarrow$ perda $\ell_1$):** se medições ocasionalmente corrompidas produzem outliers extremos, o crescimento quadrático de $(\hat{y} - y)^2$ permite que um único ponto ruim arraste a reta ajustada em sua direção. Modelar o ruído com caudas exponenciais mais pesadas por meio da distribuição de Laplace $p(\epsilon) = \frac{1}{2\tau}\exp(-|\epsilon|/\tau)$ transforma a log-verossimilhança negativa na perda de *erro absoluto* ($\ell_1$) $|\hat{y} - y|$ (Exercício :exref:`ex_linear-regression-laplace-noise`), cujo gradiente tem magnitude constante $\pm 1$, por mais distante que esteja o outlier.

<!--en:e2e5578b-->
- **Combinando ótimo suave com robustez a outliers (perda de Huber):** como $|\hat{y} - y|$ possui uma quina em zero na qual sua derivada salta entre $-1$ e $+1$, costuma-se usar na prática a *perda de Huber*, que emenda um vale quadrático para resíduos pequenos ($|\hat{y} - y| \leq \delta$) com inclinações lineares para resíduos grandes ($|\hat{y} - y| > \delta$).

<!--en:dc8379fd-->
- **Dados de contagem (ruído de Poisson):** quando o alvo $y \in \{0, 1, 2, \ldots\}$ é uma contagem discreta (como chegadas diárias de clientes), uma verossimilhança de Poisson conduz à sua própria log-verossimilhança negativa convexa (Exercício :exref:`ex_linear-regression-counting-apples`).

<!--en:76fe0f6d-->
![Três funções de perda para regressão (à direita) e as densidades de ruído $p(\epsilon) \propto \exp(-l(\epsilon))$ às quais as duas primeiras correspondem sob máxima verossimilhança (à esquerda): erro quadrático (gaussiano) e erro absoluto (Laplace), com a perda de Huber entre elas. O destaque em escala logarítmica evidencia as caudas mais pesadas de Laplace.](../img/mdl-linreg-loss-menu.svg)

<!--en:f32be0ae-->
## A Regressão Linear como uma Rede Neural

<!--en:795cd6b5-->
Para conectar a regressão linear às arquiteturas profundas dos capítulos seguintes, podemos representá-la como uma rede neural de uma única camada (:numref:`fig_single_neuron`). O diagrama mostra as características de entrada $x_1, \ldots, x_d$ como nós na *camada de entrada*, cada um conectado por seu próprio peso sináptico $w_1, \ldots, w_d$ a uma única unidade computacional $o_1$ na *camada de saída*, que soma as entradas ponderadas, adiciona o viés $b$ e emite $\hat{y} = o_1$.

<!--en:886e9ec2-->
![A regressão linear é uma rede neural de uma única camada (um único neurônio artificial).](../img/singleneuron.svg)

<!--en:a61d2166-->
Por convenção, contamos apenas as camadas que possuem parâmetros ajustáveis; logo, a regressão linear é uma rede de *uma camada*. Como toda característica de entrada se conecta ao nó de saída, essa camada é chamada de *camada totalmente conectada* (ou *camada densa*). Neurônios individuais no córtex também integram sinais ponderados vindos de milhares de sinapses em seus dendritos — uma analogia que inspirou pioneiros como McCulloch e Pitts :cite:`McCulloch.Pitts.1943`, embora nosso foco ao longo deste livro recaia sobre a matemática e a engenharia de compor tais camadas em redes profundas.

<!--en:30ac03ff-->
## Resumo

<!--en:e0306239-->
A regressão linear prevê um alvo contínuo por meio de uma combinação afim das características, $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b$, e avalia o desajuste pelo erro quadrático médio $L(\mathbf{w}, b) = \frac{1}{2n}\|\mathbf{X}\mathbf{w} + b - \mathbf{y}\|_2^2$. Geometricamente, as equações normais em forma fechada $\mathbf{X}^\top\mathbf{X}\mathbf{w}^* = \mathbf{X}^\top\mathbf{y}$ projetam $\mathbf{y}$ ortogonalmente sobre o espaço coluna de $\mathbf{X}$, mas montar e resolver esse sistema de $d \times d$ custa $O(nd^2 + d^3)$ operações e não generaliza para redes não lineares. A descida de gradiente estocástica em minilotes, em contrapartida, atualiza os parâmetros com operações matriciais vetorizadas em pequenos lotes aleatórios $\mathcal{B}_t$, descendo rapidamente com custo $O(|\mathcal{B}|d)$ por passo até uma pequena bola de ruído em torno do ótimo. Do ponto de vista estatístico, minimizar o erro quadrático equivale à estimação por máxima verossimilhança sob ruído gaussiano aditivo; substituir o modelo gaussiano por distribuições de caudas mais pesadas ou discretas produz perdas alternativas, como o erro absoluto e a log-verossimilhança negativa de Poisson.

<!--en:2294243a-->
## Exercícios

<!--en:f495c64b-->
1. **Intercepto e centralização.** Anexar uma característica constante $1$ a cada entrada transforma o modelo afim $\mathbf{w}^\top \mathbf{x} + b$ em um modelo linear em $(\mathbf{x}, 1)$. Centralizar os dados elimina o viés de outra maneira. Sejam $\bar{\mathbf{x}}$ e $\bar{y}$ as médias das características e dos rótulos sobre o conjunto de treinamento.
    1. Mostre que todo minimizador $(\hat{\mathbf{w}}, \hat{b})$ da perda quadrática satisfaz $\hat{b} = \bar{y} - \hat{\mathbf{w}}^\top \bar{\mathbf{x}}$, e conclua que os erros $\hat{y}^{(i)} - y^{(i)}$ de um ajuste de mínimos quadrados com viés somam zero.
    1. Mostre que $\hat{\mathbf{w}}$ é um ajuste de mínimos quadrados sem viés aos dados centralizados $(\mathbf{x}^{(i)} - \bar{\mathbf{x}},\, y^{(i)} - \bar{y})$.
   :exlabel:`ex_linear-regression-centering`

<!--en:9959b933-->
1. **Ruído de Laplace.** Suponha que o ruído aditivo $\epsilon$ siga a distribuição de Laplace com escala $1$ (veja a :numref:`sec_mdl-distributions`), isto é, $p(\epsilon) = \frac{1}{2} \exp(-|\epsilon|)$.
    1. Escreva explicitamente a log-verossimilhança negativa dos dados sob o modelo $-\log p(\mathbf y \mid \mathbf X)$.
    1. Determine se existe solução em forma fechada.
    1. Escreva a atualização da descida de gradiente estocástica em minilotes para $(\mathbf{w}, b)$ sob essa perda na forma da :eqref:`eq_linreg_batch_update`, usando $0$ onde $|\cdot|$ não possui derivada, em zero, e sua inclinação $\operatorname{sign}(\cdot) = \pm 1$ nos demais pontos. Um substituto desse tipo é chamado de *subgradiente*. Compare como a magnitude da contribuição de cada exemplo depende de seu erro sob essa perda e sob a perda quadrática.
    1. [code] Aplique essa atualização aos dados com rótulo corrompido da :numref:`subsec_linear-regression-loss-function`, para uma reta passando pela origem, usando o conjunto de dados completo em cada passo, taxa de aprendizado 0.002 e 2000 passos a partir de $w = 0$. O minimizador do erro absoluto é exatamente $w = 2$. Onde terminam os iterados? Explique por que eles não estacionam no minimizador e proponha uma correção.
   :exlabel:`ex_linear-regression-laplace-noise`

<!--en:d43e1c94-->
1. **Além do ruído gaussiano.** Suponha que você use regressão para estimar o preço de imóveis ou de ações.
    1. Modele o preço diretamente como $y = \mathbf{w}^\top \mathbf{x} + b + \epsilon$ com $\epsilon \sim \mathcal{N}(0, \sigma^2)$, tomando $\sigma = 100{,}000$ dólares. Calcule a probabilidade que o modelo atribui a um preço negativo para uma casa cujo preço previsto é de $50{,}000$ dólares. Explique por que nenhum valor único de $\sigma$ serve simultaneamente para essa casa e para uma casa cujo preço previsto é de $5{,}000{,}000$ dólares.
    1. Faça agora a regressão sobre o logaritmo do preço, $\log \textrm{price} = \mathbf{w}^\top \mathbf{x} + b + \epsilon$, em que $\epsilon \sim \mathcal{N}(0, \sigma^2)$ atua na escala logarítmica. Calcule a média condicional e o desvio padrão condicional do preço e mostre que a razão entre eles não depende de $\mathbf{x}$. Determine se $\exp(\mathbf{w}^\top \mathbf{x} + b)$ é uma previsão não viesada do preço. Essa mesma escolha de modelagem está na base do modelo de Black–Scholes para precificação de opções :cite:`Black.Scholes.1973`.
   :exlabel:`ex_linear-regression-beyond-gaussian-noise`

<!--en:dcaedd89-->
1. **Contando maçãs.** Suponha que queiramos usar regressão para estimar o *número* de maçãs vendidas em um mercado.
    1. Identifique os problemas de usar um modelo de ruído gaussiano aditivo para um alvo desse tipo.
    1. A [distribuição de Poisson](https://en.wikipedia.org/wiki/Poisson_distribution) modela contagens. Ela é dada por $p(k \mid \nu) = \nu^k e^{-\nu}/k!$, em que $\nu > 0$ é a taxa e $k \in \{0, 1, 2, \ldots\}$ é a contagem observada. Demonstre que $\mathbb{E}[k] = \nu$.
    1. Deduza a log-verossimilhança negativa de uma contagem $k$ sob uma taxa $\nu(\mathbf{x})$ que depende das características, descartando termos que não dependem dos parâmetros, e confira o resultado contra a tabela na :numref:`subsec_linreg-loss-menu`.
    1. Compare as parametrizações $\nu(\mathbf{x}) = \mathbf{w}^\top \mathbf{x} + b$ e $\log \nu(\mathbf{x}) = \mathbf{w}^\top \mathbf{x} + b$. Determine, para cada uma, se $\nu(\mathbf{x}) > 0$ vale para todas as entradas e todos os parâmetros, e indique a consequência disso para a perda do item (c). Escreva essa perda em função de $(\mathbf{w}, b)$ para a segunda parametrização.
   :exlabel:`ex_linear-regression-counting-apples`

<!--en:6eb7459c-->
1. [code] **O tamanho da bola de ruído.** Gere $n = 1{,}000$ exemplos com duas características sorteadas de $\mathcal{N}(0, 1)$ e rótulos $y = \mathbf{x}^\top \mathbf{w}^* + \epsilon$, em que $\mathbf{w}^* = (2, -3.4)$ e $\epsilon \sim \mathcal{N}(0, 1)$, e calcule a solução de mínimos quadrados $\hat{\mathbf{w}}$ com `lstsq`.
    1. Execute o SGD em minilotes sem viés, partindo de $\hat{\mathbf{w}}$, com minilotes de 10 e $\eta = 0.1$ por 20 000 passos. Estime a distância quadrática média $\mathbb{E}\|\mathbf{w} - \hat{\mathbf{w}}\|^2$ dos iterados até $\hat{\mathbf{w}}$.
    1. Repita para $\eta \in \{0.05, 0.025\}$ e para tamanhos de minilote 20 e 40. Verifique que a distância quadrática média é aproximadamente proporcional a $\eta / |\mathcal{B}|$.
    1. Por que essa distância não depende de quão longe $\hat{\mathbf{w}}$ está de $\mathbf{w}^*$? O que mudaria se os rótulos não tivessem ruído algum?

<!--en:fbf14b38-->
1. **Matriz de projeto singular.** ● Ter posto coluna completo torna único o minimizador de mínimos quadrados. Suponha, em vez disso, que $\mathbf{X}^\top \mathbf{X}$ seja singular.
    1. Mostre que ainda existe um minimizador de $\|\mathbf{y} - \mathbf{X}\mathbf{w}\|^2$ e caracterize o conjunto de todos os minimizadores.
    1. Escreva a decomposição em valores singulares como $\mathbf{X} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$, com $\mathbf{U}$ e $\mathbf{V}$ ortogonais e uma matriz diagonal retangular $\boldsymbol{\Sigma}$ de valores singulares não negativos. A pseudoinversa de Moore–Penrose é

       $$\mathbf{X}^{\dagger} = \mathbf{V}\boldsymbol{\Sigma}^{\dagger}\mathbf{U}^\top,$$

       em que $\boldsymbol{\Sigma}^{\dagger}$ transpõe $\boldsymbol{\Sigma}$ e inverte seus elementos não nulos. Mostre que $\mathbf{X}^{\dagger}\mathbf{y}$ é o minimizador de menor norma dentro do conjunto do item (a).
    1. Partindo de $\mathbf{w} = \mathbf{0}$, para qual minimizador converge a descida de gradiente? Indique se a resposta muda para a descida de gradiente estocástica em minilotes.
   :exlabel:`ex_linear-regression-singular-design-matrix`

<!--en:d3b799d2-->
[Discussões](https://d2l.discourse.group/t/40)

<!--en:d23194e9-->
[Discussões](https://d2l.discourse.group/t/258)

<!--en:6b5d1ed8-->
[Discussões](https://d2l.discourse.group/t/259)

<!--en:6a82bf78-->
[Discussões](https://d2l.discourse.group/t/17973)

<!--en:c362f1f2-->
Regressão Linear: Teoria, Geometria e Otimização Estocástica<br>
**modelo afim · perda quadrática · equações normais · projeção ortogonal · SGD em minilotes · MLE gaussiano**

<!--en:a4930c50-->
::: {.slide title="Prevendo Grandezas Contínuas a Partir de Características"}

<!--en:c6ba802c-->
[Motivação e Formulação do Problema]{.kicker}

<!--en:6a260407-->
A regressão prevê um alvo numérico contínuo a partir de covariáveis observadas:

<!--en:9c582b5e-->
- **Tarefa concreta:** estimar o preço de venda $y \in \mathbb{R}$ de uma casa ($150\text{ m}^2$, construída há $20\text{ years}$) a partir de um registro de treinamento com $n$ vendas históricas $\{(\mathbf{x}^{(i)}, y^{(i)})\}_{i=1}^n$.

<!--en:1c298496-->
- **Características e rótulos:** cada exemplo $i$ é descrito por um vetor de características $\mathbf{x}^{(i)} = (x_1^{(i)}, \ldots, x_d^{(i)})^\top \in \mathbb{R}^d$ e um alvo escalar observado $y^{(i)} \in \mathbb{R}$.

<!--en:74986b90-->
- **Hipótese central:** em média, o alvo varia como uma combinação afim das características somada a ruído de medição não modelado.

<!--en:b375a749-->
Ajustar um plano às vendas históricas fornece uma regra de precificação em forma fechada que generaliza imediatamente para qualquer imóvel inédito $\mathbf{x}$.

<!--en:1eb82e9e-->
::: {.slide title="O Modelo Afim: Pesos e Viés"}

<!--en:9a30ca2b-->
[A Classe de Modelos]{.kicker}

<!--en:20d43693-->
- **Inclinações marginais ($\mathbf{w} \in \mathbb{R}^d$):** com $w_{\textrm{area}} = 3{,}000\text{ \$/m}^2$ e $w_{\textrm{age}} = -1{,}000\text{ \$/yr}$, cada metro quadrado extra soma $\$3{,}000$ enquanto cada ano de idade subtrai $\$1{,}000$.

<!--en:b367a0e9-->
- **Intercepto / viés ($b \in \mathbb{R}$):** com $b = \$50{,}000$, nossa casa de $150\text{ m}^2$ e $20$ anos é avaliada em $\$480{,}000$; manter $b$ liberta o hiperplano ajustado da origem $\mathbf{x} = \mathbf{0}$.

<!--en:3ad7d4ac-->
::: {.slide title="Vetorizando ao Longo do Conjunto de Dados com a Matriz de Projeto"}

<!--en:a276c29b-->
[Formulação Matricial]{.kicker}

<!--en:f6d5945c-->
- **Alinhamento de formas:** multiplicar a matriz de projeto $\mathbf{X} \in \mathbb{R}^{n \times d}$ pelo vetor coluna $\mathbf{w} \in \mathbb{R}^{d \times 1}$ produz $\mathbf{X}\mathbf{w}$ de forma $(n, 1)$, e o broadcasting soma $b$ em todas as $n$ linhas.

<!--en:835ae5b7-->
- **Absorvendo o viés:** anexar uma coluna de uns $\tilde{\mathbf{X}} = [\mathbf{X}, \mathbf{1}] \in \mathbb{R}^{n \times (d+1)}$ reduz a aplicação afim a um único produto matricial $\tilde{\mathbf{X}}\tilde{\mathbf{w}}$.

<!--en:1f79084f-->
::: {.slide title="A Função de Perda de Erro Quadrático"}

<!--en:39883335-->
[Medindo o Desajuste]{.kicker}

<!--en:6fec90e6-->
Quantificamos quão bem as previsões $\hat{y}^{(i)}$ aproximam os alvos observados $y^{(i)}$ tirando a média da metade dos quadrados dos resíduos verticais no conjunto de treinamento:

<!--en:9373ca6a-->
- **Resíduo ($r^{(i)} = \hat{y}^{(i)} - y^{(i)}$):** a diferença vertical com sinal entre o ponto previsto na reta e o ponto de dados observado.

<!--en:33aba9b8-->
- **Por que o fator $1/2$:** pura conveniência algébrica — cancela o fator $2$ que surge na diferenciação, mantendo inalterado $\operatorname{argmin}_{\mathbf{w}, b} L(\mathbf{w}, b)$.

<!--en:9c1433cd-->
- **Por que dividir por $n$:** normalizar pelo tamanho da amostra mantém invariantes a magnitude numérica da perda e de seus gradientes quando o tamanho do conjunto de dados muda.

<!--en:07265484-->
::: {.slide title="Armadilha: Sensibilidade da Perda Quadrática a Outliers"}

<!--en:d1e48a27-->
[Modo Estatístico de Falha]{.kicker}

<!--en:5d02493e-->
- **Atração quadrática vs. voto unitário:** corromper um único rótulo para $10{,}000$ arrasta a inclinação de mínimos quadrados de $2.00$ para $22.88$, ao passo que o erro absoluto médio ($\frac{1}{n}\sum_i |\hat{y}^{(i)} - y^{(i)}|$) limita o subgradiente de cada outlier a $\pm 1$ e preserva $w = 2.00$.

<!--en:426b58f6-->
::: {.slide title="Solução em Forma Fechada: As Equações Normais"}

<!--en:22c3b826-->
[Otimização Analítica]{.kicker}

<!--en:dd62b50a-->
Na notação aumentada $\tilde{\mathbf{X}} = [\mathbf{X}, \mathbf{1}] \in \mathbb{R}^{n \times (d+1)}$, a perda empírica é um vale quadrático convexo $L(\tilde{\mathbf{w}}) = \frac{1}{2n}\|\tilde{\mathbf{X}}\tilde{\mathbf{w}} - \mathbf{y}\|_2^2$:

<!--en:73692f61-->
- **Decomposição pitagórica:** para qualquer candidato $\tilde{\mathbf{w}}$, expandir $\|\mathbf{y} - \tilde{\mathbf{X}}\tilde{\mathbf{w}}\|_2^2$ em torno de uma solução $\hat{\tilde{\mathbf{w}}}$ fornece $\|\mathbf{y} - \tilde{\mathbf{X}}\hat{\tilde{\mathbf{w}}}\|_2^2 + \|\tilde{\mathbf{X}}(\hat{\tilde{\mathbf{w}}} - \tilde{\mathbf{w}})\|_2^2$, pois o termo cruzado $(\mathbf{y} - \tilde{\mathbf{X}}\hat{\tilde{\mathbf{w}}})^\top\tilde{\mathbf{X}}$ anula-se identicamente.

<!--en:97280049-->
- **Condição de unicidade:** quando as $d + 1$ colunas de $\tilde{\mathbf{X}}$ são linearmente independentes (exigindo $n \geq d + 1$), a matriz de Gram $\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}}$ é estritamente definida positiva e $\hat{\tilde{\mathbf{w}}} = (\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}})^{-1}\tilde{\mathbf{X}}^\top\mathbf{y}$ é única.

<!--en:e1970266-->
- **Colinearidade ($d > n$ ou características duplicadas):** quando $\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}}$ é singular, infinitos vetores de pesos atingem exatamente a mesma perda mínima; `lstsq` retorna a solução de norma mínima $\tilde{\mathbf{X}}^\dagger \mathbf{y}$ via QR ou SVD.

<!--en:dd979125-->
::: {.slide title="Exemplo Resolvido e Armadilha Numérica da Inversão de Matrizes"}

<!--en:caa0b322-->
[Equações Normais em Código]{.kicker}

<!--en:1e14db6d-->
- **Por que nunca formar `inv(X.T @ X)`:** multiplicar $\mathbf{X}^\top\mathbf{X}$ eleva ao quadrado o número de condicionamento $\kappa(\mathbf{X}^\top\mathbf{X}) = \kappa(\mathbf{X})^2$; solucionadores dedicados (`lstsq`) fatoram $\mathbf{X}$ diretamente via QR ou SVD em $O(nd^2)$ flops.

<!--en:b703ae1b-->
::: {.slide title="Visão Geométrica: Mínimos Quadrados como Projeção Ortogonal"}

<!--en:8117e0d0-->
[Por Que São Chamadas de Equações “Normais”]{.kicker}

<!--en:edbc804a-->
No espaço de observações $\mathbb{R}^n$, variar $\tilde{\mathbf{w}} \in \mathbb{R}^{d+1}$ varre um subespaço plano $(d+1)$-dimensional — o espaço coluna $\operatorname{col}(\tilde{\mathbf{X}})$:

<!--en:2e76abe9-->
- **Ponto mais próximo em um subespaço:** o vetor ruidoso $\mathbf{y} \in \mathbb{R}^n$ quase nunca pertence a $\operatorname{col}(\tilde{\mathbf{X}})$; minimizar $\|\mathbf{y} - \tilde{\mathbf{X}}\tilde{\mathbf{w}}\|_2^2$ encontra o ponto mais próximo $\hat{\mathbf{y}} = \tilde{\mathbf{X}}\hat{\tilde{\mathbf{w}}}$.

<!--en:29dceb9a-->
- **Ortogonalidade do resíduo:** o segmento mais curto de $\mathbf{y}$ até o subespaço é perpendicular (*normal*) a ele, de modo que $\mathbf{r} = \hat{\mathbf{y}} - \mathbf{y}$ satisfaz:
  $$\tilde{\mathbf{X}}^\top \mathbf{r} = \mathbf{0}$$

<!--en:fa193c3d-->
- **Resíduos de soma zero:** como a coluna de viés $\mathbf{1}$ pertence a $\operatorname{col}(\tilde{\mathbf{X}})$, $\mathbf{1}^\top\mathbf{r} = \sum_{i=1}^n r^{(i)} = 0$ vale em todo ajuste de mínimos quadrados com intercepto.

<!--en:1037f102-->
::: {.slide title="Por Que o Aprendizado Profundo Usa o SGD em Minilotes"}

<!--en:433872aa-->
[Da Forma Fechada à Otimização Iterativa]{.kicker}

<!--en:92d06aa5-->
- **Escalonamento cúbico nos parâmetros ($O(nd^2 + d^3)$):** com $d = 10^8$ parâmetros, armazenar uma matriz de Gram de $d \times d$ exigiria $40\text{ petabytes}$ de RAM.

<!--en:74092151-->
- **Redundância do conjunto de dados ($n \gg |\mathcal{B}|$):** a descida de gradiente em lote completo lê todos os $n = 10^7$ exemplos antes de dar um único passo, enquanto $|\mathcal{B}| = 64$ exemplos aleatórios já apontam quase na mesma direção de descida.

<!--en:75bff399-->
- **Modelos profundos sem solução analítica:** a entropia cruzada e as camadas ocultas não lineares não admitem equações normais em forma fechada.

<!--en:ec5f0e38-->
::: {.slide title="Mecânica da Descida de Gradiente Estocástica em Minilotes"}

<!--en:f067ead7-->
[A Regra Fundamental de Atualização]{.kicker}

<!--en:e9cb879b-->
- **Correção guiada pelo erro:** cada exemplo $i \in \mathcal{B}_t$ puxa $\mathbf{w}$ ao longo de $-\mathbf{x}^{(i)}$ na proporção de seu resíduo $r^{(i)} = \hat{y}^{(i)} - y^{(i)}$.

<!--en:92995534-->
- **Estimador não viesado:** a amostragem uniforme garante $\mathbb{E}[\nabla L_{\mathcal{B}_t}] = \nabla L$ com erro padrão $\propto 1/\sqrt{|\mathcal{B}|}$; $(\mathbf{w}, b)$ são *parâmetros* aprendidos enquanto $(\eta, |\mathcal{B}|)$ são *hiperparâmetros*.

<!--en:aca87dd4-->
::: {.slide title="Bola de Ruído do Gradiente e Escalonamento da Taxa de Aprendizado"}

<!--en:ae9d4454-->
[Dinâmica Estocástica]{.kicker}

<!--en:a0b4445f-->
Mesmo no minimizador empírico exato $\hat{\mathbf{w}}$, no qual o gradiente em lote completo satisfaz $\nabla L(\hat{\mathbf{w}}) = \mathbf{0}$, exemplos individuais ruidosos têm resíduos não nulos $r^{(i)} \neq 0$:

<!--en:36fdc64a-->
- **Descida em lote completo (preto):** calcula o gradiente exato sobre todos os $n$ exemplos a cada passo, avançando suavemente pelas curvas de nível elípticas até $\hat{\mathbf{w}}$.

<!--en:bb83bc42-->
- **SGD em minilotes (colorido):** desce rapidamente em $n / |\mathcal{B}|$ passos baratos por época e depois flutua continuamente dentro de uma **bola de ruído** terminal em torno de $\hat{\mathbf{w}}$:
  $$\mathbb{E}\bigl[\|\mathbf{w}_t - \hat{\mathbf{w}}\|_2^2\bigr] \propto \frac{\eta\,\sigma^2}{|\mathcal{B}|}$$

<!--en:2f1571a1-->
- **Controlando o raio:** dividir $\eta$ por quatro (painel direito) ou quadruplicar $|\mathcal{B}|$ reduz pela metade o raio da bola de ruído; fazer $\eta_t \to 0$ decair garante convergência até $\hat{\mathbf{w}}$.

<!--en:93fa4585-->
::: {.slide title="Vetorização: Laços em Python vs. Kernels Matriciais"}

<!--en:4a0103de-->
[Desempenho de Sistemas]{.kicker}

<!--en:8e9180bf-->
- **Eliminando a sobrecarga de despacho:** iterar em Python paga a latência do interpretador e do lançamento de kernels 1000 vezes, ao passo que `X @ w + b` dispara um único kernel BLAS/GPU compilado (lembre-se de sincronizar fluxos assíncronos da GPU ao medir tempos).

<!--en:66f50582-->
::: {.slide title="Fundamento Probabilístico: O Modelo de Ruído Gaussiano"}

<!--en:e113601a-->
[Por Que Erro Quadrático?]{.kicker}

<!--en:51d21ae0-->
Em 1809, Gauss perguntou qual distribuição de probabilidade dos erros de medição $\epsilon$ torna os mínimos quadrados a estimativa mais provável dos parâmetros:

<!--en:4d9e2c78-->
- **Ruído gaussiano aditivo ($y = \mathbf{w}^\top \mathbf{x} + b + \epsilon$ com $\epsilon \sim \mathcal{N}(0, \sigma^2)$):**
  $$p(y \mid \mathbf{x}; \mathbf{w}, b) = \frac{1}{\sqrt{2\pi\sigma^2}} \exp\Bigl(-\frac{(y - \mathbf{w}^\top \mathbf{x} - b)^2}{2\sigma^2}\Bigr)$$

<!--en:4425bea4-->
- **Dispersão normal homocedástica:** cada densidade condicional $p(y \mid \mathbf{x})$ é uma curva gaussiana em forma de sino centrada na reta de regressão $\mathbf{w}^\top\mathbf{x} + b$ com desvio padrão constante $\sigma$.

<!--en:4f363537-->
- **Caudas quadráticas leves:** como $(y - \hat{y})^2$ está dentro de $\exp(-\cdot / 2\sigma^2)$, um resíduo de $5\sigma$ tem densidade $e^{-12.5} \approx 4 \times 10^{-6}$ do valor no pico.

<!--en:0c9d61a6-->
::: {.slide title="A Máxima Verossimilhança Gaussiana Produz Mínimos Quadrados"}

<!--en:7467c2a2-->
[Dedução Estatística]{.kicker}

<!--en:73e52668-->
Para $n$ observações independentes $\{(\mathbf{x}^{(i)}, y^{(i)})\}_{i=1}^n$, a verossimilhança condicional do conjunto de dados fatora-se em $\prod_{i=1}^n p(y^{(i)} \mid \mathbf{x}^{(i)}; \mathbf{w}, b)$. Maximizar a verossimilhança equivale a minimizar a log-verossimilhança negativa (NLL):

<!--en:707bbd16-->
- **Invariância a $\sigma^2$:** o primeiro termo $\frac{n}{2}\log(2\pi\sigma^2)$ é uma constante independente de $(\mathbf{w}, b)$.

<!--en:7b598a7e-->
- **Equivalência exata:** o segundo termo é $\frac{n}{\sigma^2} L(\mathbf{w}, b)$, nossa perda empírica de erro quadrático multiplicada pela constante positiva $n / \sigma^2$.

<!--en:6c234556-->
**A receita da perda via MLE:** minimizar a perda de erro quadrático produz exatamente o estimador de máxima verossimilhança $(\hat{\mathbf{w}}_{\textrm{MLE}}, \hat{b}_{\textrm{MLE}})$ sob ruído gaussiano aditivo homocedástico, qualquer que seja a variância do ruído $\sigma^2$.

<!--en:c5f5b271-->
::: {.slide title="Projetando Perdas a Partir de Distribuições Alternativas de Ruído"}

<!--en:dc6329d9-->
[Além do Ruído Gaussiano]{.kicker}

<!--en:efe7a1c2-->
Substituir a densidade de ruído gaussiano $p(\epsilon) \propto \exp(-l(\epsilon))$ deduz sistematicamente perdas de regressão robustas e específicas de domínio via $-\log p(y \mid \mathbf{x})$:

<!--en:c7196f25-->
- **Ruído de Laplace $\to$ erro absoluto $\ell_1$:** caudas exponenciais pesadas $p(\epsilon) = \frac{1}{2\tau}e^{-|\epsilon|/\tau}$ produzem $l(\hat{y}, y) = |\hat{y} - y|$, cujo subgradiente $\operatorname{sign}(\hat{y} - y) \in \{\pm 1\}$ limita a influência de qualquer outlier.

<!--en:33325d51-->
- **Perda de Huber (suave + robusta):** emenda um vale quadrático $\frac{1}{2}r^2$ para resíduos pequenos ($|r| \leq \delta$) com retas de inclinação $\delta(|r| - \delta/2)$ para resíduos grandes ($|r| > \delta$).

<!--en:094347f1-->
- **Contagens de Poisson ($y \in \{0, 1, \ldots\}$):** modelar a taxa $\log \nu(\mathbf{x}) = \mathbf{w}^\top\mathbf{x} + b$ produz a NLL convexa $l = \nu(\mathbf{x}) - y\log\nu(\mathbf{x})$.

<!--en:b0e2814e-->
::: {.slide title="A Regressão Linear como uma Rede Neural de uma Única Camada"}

<!--en:5491dcb0-->
[Ponte para o Aprendizado Profundo]{.kicker}

<!--en:993159c2-->
Na linguagem das redes neurais, a regressão linear é um único neurônio artificial — uma **camada totalmente conectada (densa)** com $d$ entradas e $1$ unidade linear de saída:

<!--en:503cf8b6-->
- **Camada de entrada ($x_1, \ldots, x_d$):** armazena as $d$ coordenadas brutas das características (não contada na profundidade da rede por não possuir parâmetros ajustáveis).

<!--en:4931dcb8-->
- **Pesos sinápticos e saída ($o_1$):** cada nó de entrada $x_j$ conecta-se ao nó de saída $o_1$ com peso $w_j$, calculando $o_1 = \sum_{j=1}^d w_j x_j + b$.

<!--en:b263a641-->
- **Por que empilhar camadas depois:** compor múltiplas camadas afins sem não linearidades colapsa em uma única aplicação afim; inserir ativações elemento a elemento no capítulo de MLPs desbloqueia a aproximação universal.

<!--en:bae3fa0a-->
::: {.slide title="Teste de Conceitos: Ortogonalidade, Bolas de Ruído e Verossimilhança"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:bc0b0d8f-->
Resolva estas três questões a partir dos primeiros princípios antes de conferir as soluções:

<!--en:28805c1b-->
1. **Resíduos de soma zero:** por que os resíduos $r^{(i)} = \hat{y}^{(i)} - y^{(i)}$ de *todo* ajuste de mínimos quadrados com viés $b$ satisfazem $\sum_{i=1}^n r^{(i)} = 0$?

<!--en:bc66f459-->
2. **Tamanho do lote vs. bola de ruído:** se você aumentar o tamanho do minilote de $|\mathcal{B}| = 32$ para $|\mathcal{B}| = 128$ mantendo fixa a taxa de aprendizado $\eta$, como muda a distância quadrática estacionária $\mathbb{E}[\|\mathbf{w}_t - \hat{\mathbf{w}}\|_2^2]$, e qual taxa de aprendizado restaura a bola de ruído original?

<!--en:179659b0-->
3. **Razão de verossimilhanças para um outlier:** sob ruído de escala unitária, quão menos provável é um resíduo $\epsilon = 10$ do que $\epsilon = 1$ sob $\mathcal{N}(0, 1)$ em comparação com Laplace $p(\epsilon) = \frac{1}{2}e^{-|\epsilon|}$?

<!--en:557b98b6-->
**Respostas:**

<!--en:e4ed34ca-->
1. A matriz de projeto aumentada $\tilde{\mathbf{X}} = [\mathbf{X}, \mathbf{1}]$ contém a coluna de uns $\mathbf{1}$, logo as equações normais $\tilde{\mathbf{X}}^\top\mathbf{r} = \mathbf{0}$ impõem $\mathbf{1}^\top\mathbf{r} = \sum_{i=1}^n r^{(i)} = 0$.

<!--en:dbbab666-->
2. Como $\mathbb{E}[\|\mathbf{w}_t - \hat{\mathbf{w}}\|_2^2] \propto \eta / |\mathcal{B}|$, quadruplicar $|\mathcal{B}|$ reduz a distância quadrática em $4\times$ (diminuindo o raio da bola pela metade); escalar linearmente a taxa de aprendizado para $4\eta$ restaura a razão original $\eta / |\mathcal{B}|$.

<!--en:a007591a-->
3. Razão gaussiana: $e^{-(10^2 - 1^2)/2} = e^{-49.5} \approx 3 \times 10^{-22}$ (praticamente impossível, forçando a reta a se inclinar). Razão de Laplace: $e^{-(10 - 1)} = e^{-9} \approx 1.2 \times 10^{-4}$ (rara, porém plausível, de modo que a inclinação ignora o outlier).

<!--en:ba43a2dd-->
::: {.slide title="Resumo e Principais Conclusões"}

<!--en:d018528e-->
[Resumo]{.kicker}

<!--en:d8eae15c-->
| Conceito | Forma matemática | Custo computacional / escala | Papel e conclusão prática |

<!--en:be3ea6ce-->
| **Modelo afim** | $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b = \tilde{\mathbf{X}}\tilde{\mathbf{w}}$ | $O(nd)$ flops por passagem completa nos dados | Única camada totalmente conectada; o viés $b$ liberta o hiperplano da origem |

<!--en:efb15270-->
| **Perda de erro quadrático** | $L(\mathbf{w}, b) = \frac{1}{2n}\|\mathbf{X}\mathbf{w} + b - \mathbf{y}\|_2^2$ | Redução $O(n)$ sobre os resíduos | MLE exato sob ruído $\mathcal{N}(0, \sigma^2)$; sensível a outliers de cauda pesada |

<!--en:1d045464-->
| **Equações normais** | $\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}}\hat{\tilde{\mathbf{w}}} = \tilde{\mathbf{X}}^\top\mathbf{y}$ | $O(nd^2 + d^3)$ via QR/SVD (`lstsq`) | Projeção ortogonal de $\mathbf{y}$ sobre $\operatorname{col}(\tilde{\mathbf{X}})$; inviável para $d$ grande |

<!--en:f3d0a309-->
| **SGD em minilotes** | $\tilde{\mathbf{w}} \leftarrow \tilde{\mathbf{w}} - \frac{\eta}{|\mathcal{B}|}\tilde{\mathbf{X}}_{\mathcal{B}}^\top(\tilde{\mathbf{X}}_{\mathcal{B}}\tilde{\mathbf{w}} - \mathbf{y}_{\mathcal{B}})$ | $O(|\mathcal{B}|d)$ flops por passo, independente de $n$ | Gradiente não viesado com variância $\propto 1/|\mathcal{B}|$; estaciona em bola de ruído $\propto \eta/|\mathcal{B}|$ |

<!--en:8d329c26-->
| **Alternativas robustas** | $\ell_1$: $\|\hat{\mathbf{y}} - \mathbf{y}\|_1 / n$; Huber $l_\delta$ | $O(|\mathcal{B}|d)$ por passo de subgradiente | Deduzidas via MLE de Laplace; limitam a contribuição de cada outlier no gradiente a $\pm 1$ |
