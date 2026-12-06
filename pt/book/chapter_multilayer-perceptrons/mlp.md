<!--en:daab1405-->
# Perceptrons Multicamadas

<!--en:b74a442d-->
No :numref:`chap_classification`, a regressão softmax pontuou cada categoria de vestuário tomando uma soma ponderada afim dos pixels de entrada, $o_j = \sum_{i=1}^d x_i w_{ij} + b_j$. Essa forma linear embute duas restrições severas:

<!--en:f0655a23-->
1. **Monotonicidade:** aumentar a característica $x_i$ sempre empurra $o_j$ na mesma direção (para cima se $w_{ij} > 0$, para baixo se $w_{ij} < 0$). Contudo, muitas relações reais não são monotônicas: o risco à saúde humana aumenta sempre que a temperatura corporal se afasta de $37^\circ\textrm{C}$ em *qualquer* direção.

<!--en:e544564f-->
2. **Ausência de interações entre características:** aumentar $x_i$ em uma unidade altera $o_j$ por $w_{ij}$ independentemente dos valores de todas as demais coordenadas. Em uma imagem, porém, um pixel brilhante em $(13, 17)$ significa coisas completamente diferentes dependendo de os pixels vizinhos formarem uma gola, uma manga ou a alça de uma bolsa.

<!--en:165d6340-->
A :numref:`fig_mdl-mlp-temperature-risk` traça o exemplo da temperatura. A melhor pontuação linear cresce com a temperatura em toda a extensão, classificando assim um paciente com hipotermia como o mais seguro de todos.

<!--en:8b60c68f-->
![Risco à saúde em função da temperatura corporal. O risco é mínimo perto de $37^\circ\textrm{C}$ e sobe em ambos os lados, ao passo que uma pontuação linear só pode subir ou descer. A linha tracejada é o ajuste linear de mínimos quadrados sobre o intervalo traçado.](../img/mdl-mlp-temperature-risk.svg)

<!--en:15108105-->
Um *perceptron multicamadas* (MLP) supera ambas as limitações inserindo uma ou mais *camadas ocultas* que transformam entradas brutas em representações intermediárias aprendidas, aplicando uma transformação afim seguida por uma *função de ativação* não linear antes que uma camada linear de saída produza a predição final. Nesta seção, provamos que nenhum modelo linear resolve o problema XOR de quatro pontos, resolvemos o XOR explicitamente com duas unidades ocultas ReLU, examinamos quais funções redes rasas e profundas conseguem representar e comparamos as funções de ativação empregadas no aprendizado profundo moderno.

<!--en:4ea3043f-->
## Limites dos Modelos Lineares: O Problema XOR

<!--en:bc5dfcbc-->
A demonstração mais contundente possível de interação entre características usa apenas quatro pontos de dados: os vértices do quadrado unitário $\{0, 1\}^2$ rotulados pelo seu *OU-exclusivo* (XOR), em que $y = 1$ se e somente se *exatamente uma* coordenada é igual a $1$:

<!--en:72e5ed0e-->
Observe a interação: alterar $x_1$ de $0$ para $1$ aumenta $y$ quando $x_2 = 0$, mas diminui $y$ quando $x_2 = 1$.

<!--en:d2974410-->
**Proposição.** Para quaisquer $w_1, w_2, b \in \mathbb{R}$, a regra de decisão linear “prever a classe 1 se $w_1 x_1 + w_2 x_2 + b > 0$” classifica incorretamente pelo menos um dos quatro pontos do XOR.

<!--en:da2de205-->
**Demonstração.** Suponha, por absurdo, que existam $w_1, w_2, b$ que classifiquem corretamente os quatro vértices. Os dois pontos da classe 1, $(0, 1)$ e $(1, 0)$, exigem $w_2 + b > 0$ e $w_1 + b > 0$, cuja soma fornece $w_1 + w_2 + 2b > 0$. Por outro lado, os dois pontos da classe 0, $(0, 0)$ e $(1, 1)$, exigem $b \leq 0$ e $w_1 + w_2 + b \leq 0$, cuja soma fornece $w_1 + w_2 + 2b \leq 0$, uma contradição imediata. $\blacksquare$

<!--en:a68fed3e-->
Geometricamente, ambas as diagonais do quadrado unitário compartilham o ponto médio $(1/2, 1/2)$ (:numref:`fig_mdl-mlp-xor-diagonals`), onde qualquer função afim é igual à média de seus valores nas extremidades de qualquer uma das diagonais, de modo que nenhuma reta jamais consegue separar as duas diagonais.

<!--en:615b49f2-->
![Os quatro pontos do XOR, rotulados por classe. Cada diagonal une os dois pontos de uma classe, e as duas diagonais se cruzam em $(1/2, 1/2)$, de modo que nenhuma reta separa as classes.](../img/mdl-mlp-xor-diagonals.svg)

<!--en:042165d3-->
## Camadas Ocultas

<!--en:61903b5f-->
### O Modelo

<!--en:11de8134-->
Para escapar da linearidade, um MLP insere uma ou mais *camadas ocultas* entre as características de entrada e a camada de saída (:numref:`fig_mlp`). Para uma matriz de desenho em minilote $\mathbf{X} \in \mathbb{R}^{n \times d}$ ($n$ exemplos, $d$ características de entrada), uma única camada oculta de largura $h$ contém pesos $\mathbf{W}^{(1)} \in \mathbb{R}^{d \times h}$ e vieses $\mathbf{b}^{(1)} \in \mathbb{R}^h$, enquanto a camada de saída contém pesos $\mathbf{W}^{(2)} \in \mathbb{R}^{h \times q}$ e vieses $\mathbf{b}^{(2)} \in \mathbb{R}^q$. O MLP de duas camadas (uma camada oculta) calcula

<!--en:10a4ad8a-->
em que os vieses sofrem *broadcasting* ao longo das linhas e a *função de ativação* não linear $\phi$ atua elemento a elemento sobre as *pré-ativações* $\mathbf{Z} = \mathbf{X}\mathbf{W}^{(1)} + \mathbf{b}^{(1)}$ para produzir as *ativações* ocultas $\mathbf{H} \in \mathbb{R}^{n \times h}$. Observe a contagem de parâmetros: $(d + 1)h + (h + 1)q$. No Fashion-MNIST ($d = 784, q = 10$), uma camada oculta de $h = 256$ unidades possui $785 \times 256 + 257 \times 10 = 203{,}530$ parâmetros, 26 vezes os $7{,}850$ da regressão softmax.

<!--en:016af59b-->
![Um MLP com 4 entradas, 1 camada oculta de 5 unidades ocultas e 3 saídas. Ambas as camadas parametrizadas são totalmente conectadas.](../img/mlp.svg)

<!--en:b9cb8e41-->
### O Papel da Não Linearidade

<!--en:92f084c4-->
Por que a ativação não linear $\phi$ é indispensável? Suponha que omitíssemos $\phi$ (definindo $\phi(z) = z$), de modo que $\mathbf{H} = \mathbf{X}\mathbf{W}^{(1)} + \mathbf{b}^{(1)}$. Substituir $\mathbf{H}$ na equação de saída colapsa as duas camadas de volta em uma única transformação afim:

<!--en:3dba74a7-->
Sem uma não linearidade, empilhar qualquer número de camadas totalmente conectadas nunca amplia a família de funções além de uma única camada linear (e, se uma camada oculta for mais estreita do que $\min(d, q)$, isso na verdade restringe $\mathbf{W}$ a posto baixo; veja o Exercício :exref:`ex_mlp-linear-networks`). Inserir uma não linearidade elemento a elemento como a *unidade linear retificada* (ReLU),

<!--en:627baa15-->
impede esse colapso algébrico.

<!--en:a8ea99a7-->
### Resolvendo o XOR com Duas Unidades ReLU

<!--en:4329186c-->
Com ativações ReLU, uma camada oculta de apenas $h = 2$ unidades resolve o XOR de forma limpa :cite:`Goodfellow.Bengio.Courville.2016`. Defina

<!--en:4ed0c703-->
Ambas as unidades ocultas dependem da soma das coordenadas $s = x_1 + x_2$: a unidade 1 calcula $h_1 = \mathrm{ReLU}(s) = s$, enquanto a unidade 2 calcula $h_2 = \mathrm{ReLU}(s - 1)$, ativando *apenas* quando $s = 2$ (em $(1, 1)$), de modo que $o = h_1 - 2h_2$ subtrai $2$ e dobra a saída de volta para $0$:

<!--en:89b7f5f3-->
Observe a geometria na :numref:`fig_mdl-mlp-xor`: a camada oculta leva *ambos* os vértices da classe 1, $(0, 1)$ e $(1, 0)$, exatamente ao mesmo ponto oculto $(1, 0)$, permitindo que a reta $h_1 - 2h_2 = 1/2$ no espaço oculto (direita) recorte a faixa diagonal $1/2 < x_1 + x_2 < 3/2$, que não é um semiespaço, no espaço de entrada (esquerda).

<!--en:6615ddbc-->
![Resolvendo o XOR com duas unidades ocultas ReLU. Esquerda: no espaço de entrada $(x_1, x_2)$, a rede prevê a classe 1 dentro da faixa diagonal $1/2 < x_1 + x_2 < 3/2$. Direita: no espaço oculto $(h_1, h_2)$, os dois pontos da classe 1 colapsam em $(1, 0)$, onde uma única reta $h_1 - 2h_2 = 1/2$ separa as classes.](../img/mdl-mlp-xor.svg)

<!--en:1495041a-->
### Redes Mais Profundas

<!--en:f87c329f-->
De modo mais geral, um MLP de $K$ camadas empilha $K - 1$ camadas ocultas acima de $\mathbf{H}^{(0)} = \mathbf{X}$,

<!--en:940dfe47-->
construindo uma hierarquia composicional de representações desde as entradas brutas até os logits de classe.

<!--en:44232d7e-->
## Poder Expressivo

<!--en:11613b98-->
### Aproximação Universal

<!--en:5bdd0f99-->
Quão rica é a classe de funções computáveis por uma única camada oculta ($K = 2$)? Na reta real ($d = 1$), cada unidade oculta ReLU $a_j\,\mathrm{ReLU}(x - t_j)$ contribui com uma *dobradiça* que é plana à esquerda de seu nó $t_j$ e muda a inclinação em $a_j$ à direita (:numref:`fig_mdl-mlp-uat-hinges`). Somar $h$ dobradiças mais uma constante produz qualquer polilinha contínua linear por partes com $h$ nós interiores; como qualquer função contínua em um intervalo fechado e limitado $[a, b]$ pode ser aproximada uniformemente dentro de qualquer $\epsilon > 0$ por uma polilinha suficientemente fina, uma única camada oculta ReLU suficientemente larga aproxima qualquer função contínua 1D com precisão arbitrária.

<!--en:ec348c07-->
![Aproximando uma curva suave em um intervalo por uma soma de dobradiças ReLU $a_j\,\mathrm{ReLU}(x - t_j)$, uma unidade oculta para cada mudança de inclinação.](../img/mdl-mlp-uat-hinges.svg)

<!--en:95678bcc-->
O *teorema da aproximação universal* generaliza esse fato para dimensão de entrada arbitrária $d$: um MLP com uma única camada oculta pode aproximar *qualquer* função contínua em qualquer subconjunto compacto de $\mathbb{R}^d$ com acurácia uniforme arbitrária usando *qualquer* função de ativação contínua não polinomial $\phi$ :cite:`Cybenko.1989,Leshno.Lin.Pinkus.ea.1993` (veja o Exercício :exref:`ex_mlp-one-hidden-layer` para uma demonstração 2D via funções de cumeeira e o teorema de Stone–Weierstrass).

<!--en:ea3212a1-->
### Profundidade e Dobramento do Espaço

<!--en:85c8124e-->
Se uma camada oculta já consegue aproximar qualquer coisa, por que construir redes *profundas*? Porque a aproximação universal não diz nada sobre *quantas unidades* uma única camada precisa ter (o que pode crescer exponencialmente em $d$), nem se a descida de gradiente consegue aprender ou generalizar a partir de dados finitos.

<!--en:8e740a37-->
A profundidade alcança eficiência exponencial em parâmetros *compondo* aplicações que dobram o espaço :cite:`Telgarsky.2016`. Considere a função tenda 1D em $[0, 1]$ calculada por duas unidades ReLU:

<!--en:851128a6-->
que sobe de $0$ até $1$ em $[0, 1/2]$ e cai de volta para $0$ em $[1/2, 1]$ (:numref:`fig_mdl-mlp-depth-folding`). Compor $g$ consigo mesma dobra $[0, 1]$ ao meio a cada camada: $g \circ g$ tem $4$ partes lineares, $g \circ g \circ g$ tem $8$, e a composição de ordem $m$, $g^{\circ m}$, calculada por $m$ camadas ocultas de $2$ unidades ReLU ($2m$ unidades no total), produz uma onda dente de serra com $2^m$ partes lineares. Representar essa mesma onda dente de serra de $2^m$ partes com uma *única* camada oculta exige pelo menos $2^m - 1$ unidades ocultas ($1{,}023$ unidades em uma camada vs. $20$ unidades distribuídas em $10$ camadas quando $m = 10$).

<!--en:76aa9b96-->
![Compor $m$ vezes consigo mesma a função tenda $g$ de duas ReLUs duplica o número de segmentos lineares a cada camada, produzindo $2^m$ segmentos com apenas $2m$ unidades ocultas.](../img/mdl-mlp-depth-folding.svg)

<!--en:675c3560-->
## Funções de Ativação

<!--en:9cf309ab-->
Embora quase qualquer $\phi$ não polinomial baste para a aproximação universal, a otimização por descida de gradiente depende de forma decisiva da derivada $\phi'(z)$. Para a unidade oculta $j$ com pré-ativação $z_j = \sum_i x_i w^{(1)}_{ij} + b^{(1)}_j$ e ativação $h_j = \phi(z_j)$, a regra da cadeia multiplica cada gradiente dos pesos de entrada pela inclinação local $\phi'(z_j)$:

<!--en:c0464431-->
Sempre que $\phi'(z_j) \approx 0$, o fluxo de gradiente estagna. A :numref:`fig_mdl-mlp-activations` compara as quatro ativações principais e suas derivadas.

<!--en:9eff52d6-->
![Quatro funções de ativação $\phi(z)$ (esquerda) e suas derivadas $\phi'(z)$ (direita): ReLU e GELU (acima), sigmoide e $\tanh$ (abaixo).](../img/mdl-mlp-activations.svg)

<!--en:9ac318dd-->
- **ReLU e Leaky ReLU:** $\mathrm{ReLU}(z) = \max(z, 0)$ tem derivada $1$ para $z > 0$ e $0$ para $z < 0$ (convencionalmente $0$ em $z = 0$). Como sua inclinação é identicamente igual a $1$ em toda a semirreta positiva, unidades ReLU ativas nunca atenuam gradientes conforme $z$ cresce :cite:`Nair.Hinton.2010,Glorot.Bordes.Bengio.2011`. Se os pesos de uma unidade se deslocarem de modo que $z < 0$ em todas as entradas de treinamento, porém, seu gradiente desaparece permanentemente (uma *ReLU morta*); a *Leaky ReLU*, $\max(z, \alpha z)$ com $\alpha \approx 0.01$, mantém uma pequena inclinação positiva para $z < 0$ para que unidades mortas possam se recuperar.

<!--en:1a5fba5c-->
- **GELU e SiLU (Swish):** a *unidade linear de erro gaussiano* $\mathrm{GELU}(z) = z\,\Phi(z)$ (em que $\Phi$ é a CDF normal padrão) e sua parente $\mathrm{SiLU}(z) = z\,\sigma(z)$ suavizam o vértice da ReLU na origem (passando por $z = 0$ com inclinação $1/2$ e uma suave depressão negativa perto de $z \approx -0.75$) e servem como ativações padrão nos Transformers modernos :cite:`Hendrycks.Gimpel.2016`.

<!--en:841d5af1-->
- **Sigmoide e Tanh:** a sigmoide logística $\sigma(z) = 1/(1 + e^{-z}) \in (0, 1)$ tem derivada $\sigma'(z) = \sigma(z)(1 - \sigma(z)) \leq 1/4$, enquanto a tangente hiperbólica centrada em zero $\tanh(z) = (1 - e^{-2z})/(1 + e^{-2z}) = 2\sigma(2z) - 1 \in (-1, 1)$ (Exercício :exref:`ex_mlp-sigmoid-tanh`) tem derivada $1 - \tanh^2(z) \leq 1$. Ambas saturam em assíntotas horizontais planas ($\phi'(z) \to 0$) quando $|z|$ ultrapassa $\sim 3$, e multiplicar $\sigma'(z) \leq 1/4$ ao longo de $K$ camadas reduz os gradientes por pelo menos $4^{-K}$ (*desaparecimento de gradientes*, analisado na :numref:`sec_numerical_stability`). Hoje, a sigmoide e a $\tanh$ são usadas principalmente como *portões* limitados e compressores de estado em arquiteturas recorrentes (:numref:`chap_modern_rnn`).

<!--en:30ac03ff-->
## Resumo

<!--en:901c964b-->
Modelos lineares são monotônicos em cada coordenada e não conseguem capturar interações entre características como o XOR. Perceptrons multicamadas superam ambas as limitações inserindo camadas ocultas $\mathbf{H}^{(k)} = \phi(\mathbf{H}^{(k-1)}\mathbf{W}^{(k)} + \mathbf{b}^{(k)})$ antes da camada linear de saída; sem uma ativação não linear $\phi$, transformações afins empilhadas colapsam em uma única aplicação linear. Uma única camada oculta suficientemente larga com qualquer ativação contínua não polinomial pode aproximar qualquer função contínua em um conjunto compacto, ao passo que compor $m$ camadas ocultas dobra o espaço repetidamente para criar $2^m$ regiões lineares com $O(m)$ unidades. Entre as funções de ativação, retificadores como ReLU ($\max(z, 0)$) e GELU ($z\Phi(z)$) mantêm inclinação unitária ou quase unitária em entradas positivas, evitando a saturação nas caudas que atenua gradientes através de pilhas profundas de unidades sigmoides ou $\tanh$.

<!--en:2294243a-->
## Exercícios

<!--en:6d21cc54-->
1. **Redes lineares.** Sem funções de ativação, empilhar camadas compõe transformações afins em outra transformação afim. Considere uma rede desse tipo com dimensão de entrada $d$, dimensão de saída $q$ e larguras ocultas $h_1, \ldots, h_{K-1}$. Mostre que ela representa exatamente as transformações afins $\mathbf{X}\mathbf{W} + \mathbf{b}$ cuja matriz de pesos $\mathbf{W}$ tem posto no máximo $\min(h_1, \ldots, h_{K-1})$. Use esse resultado para dar um exemplo em que adicionar uma camada oculta a um modelo linear encolhe estritamente sua classe de funções.
   :exlabel:`ex_mlp-linear-networks`

<!--en:4e88943e-->
1. **XOR à mão.** A :numref:`fig_mdl-mlp-xor` mostra uma rede ReLU de duas unidades que calcula o XOR mapeando as duas entradas da classe 1 para o mesmo ponto oculto.
    1. Encontre pesos para uma rede ReLU de duas unidades que também calcule o XOR, mas mapeie as duas entradas da classe 1 para pontos ocultos *distintos*, e verifique-a nas quatro entradas.
    1. Mostre que nenhuma rede com uma única unidade oculta ReLU e saída linear classifica corretamente o XOR, para qualquer limiar aplicado à sua saída.

<!--en:593b0620-->
1. **Sigmoide e tanh.** As duas funções compressoras são intimamente relacionadas.
    1. Mostre que $\tanh(z) = 2\sigma(2z) - 1$.
    1. Mostre que, para todo MLP com ativações ocultas tanh, existe um MLP de mesma arquitetura com ativações ocultas sigmoides que calcula a mesma função, e reciprocamente. Indique como mudam os pesos e os vieses.
   :exlabel:`ex_mlp-sigmoid-tanh`

<!--en:14d854db-->
1. **Profundidade e partes lineares.** ● Uma rede ReLU com uma camada oculta de $h$ unidades ocultas na reta real possui no máximo $h + 1$ partes lineares, enquanto cada composição com a tenda de duas unidades da :numref:`fig_mdl-mlp-depth-folding` duplica o número de partes. Este problema torna exato o ganho da profundidade para uma rede com três unidades por camada.
    1. Tome três unidades ocultas $\mathrm{ReLU}(w_j x + b_j)$ com pesos de entrada $w_1 = w_2 = 1$ e $w_3 = -1$ e com articulações $-b_j/w_j$ em $1/6$, $2/6$ e $4/6$. Escolha pesos de saída e um viés de saída de modo que a saída $f$ da rede assuma os valores $0, 1, 0, 1, 0$ em $x = 0, 1/6, 2/6, 4/6, 1$.
    1. Conte as partes lineares de $f \circ f$ em $[0, 1]$ e da composição de ordem $m$, $f \circ \cdots \circ f$. Explique, em termos de como compor com $f$ dobra o gráfico, por que cada composição multiplica a contagem em vez de somar a ela.
    1. A composição de ordem $m$ é calculada por uma rede com $m$ camadas ocultas de três unidades cada. De quantas unidades ocultas precisaria uma rede com uma única camada oculta para representar a mesma função? Compare as contagens de parâmetros das duas redes.

    *Adaptado de Simon Prince,
    [Understanding Deep Learning](https://udlbook.github.io/udlbook/),
    Problema 4.8.*

<!--en:796303ed-->
1. **Uma camada oculta basta.** ● Na reta real, uma única camada oculta aproxima uma função contínua por uma polilinha, uma dobradiça por articulação. No plano não há articulações onde posicionar dobradiças, e a demonstração requer outra ideia: funções que variam ao longo de apenas uma direção.
    1. Sejam $\psi$ contínua em $\mathbb{R}$ e $\mathbf{w} \in \mathbb{R}^2$. Mostre que uma única camada oculta aproxima a *função de cumeeira* $\psi(\mathbf{w}^\top \mathbf{x})$, que é constante ao longo de toda reta ortogonal a $\mathbf{w}$, uniformemente em qualquer subconjunto compacto do plano.
    1. O teorema de Stone–Weierstrass afirma o seguinte. Seja um conjunto de funções contínuas em um conjunto compacto fechado sob somas, produtos e múltiplos escalares, que contenha as constantes e que contenha, para quaisquer dois pontos distintos, uma função que assuma valores diferentes neles. Então toda função contínua no conjunto compacto é limite uniforme de funções desse conjunto. Mostre que as combinações lineares finitas de $\cos(\boldsymbol{\omega}^\top \mathbf{x})$ e $\sin(\boldsymbol{\omega}^\top \mathbf{x})$, com $\boldsymbol{\omega} \in \mathbb{R}^2$, formam um conjunto desse tipo.
    1. Conclua que uma única camada oculta aproxima qualquer função contínua em um subconjunto compacto do plano.
   :exlabel:`ex_mlp-one-hidden-layer`

    *Adaptado de Michael Nielsen,
    [Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/chap4.html),
    Capítulo 4.*

<!--en:5eb13fea-->
[Discussões](https://d2l.discourse.group/t/90)

<!--en:28d2bc2f-->
[Discussões](https://d2l.discourse.group/t/91)

<!--en:efa9eb92-->
[Discussões](https://d2l.discourse.group/t/226)

<!--en:69a8331d-->
[Discussões](https://d2l.discourse.group/t/17984)

<!--en:f744bb21-->
Perceptrons Multicamadas: Camadas Ocultas e Não Linearidade<br>**XOR e interações entre características · representações ocultas · aproximação universal · dobramento por profundidade · derivadas de ativação**

<!--en:a72d7daf-->
::: {.slide title="Dois Limites Estruturais dos Modelos Lineares"}

<!--en:777ade46-->
[Por Que a Linearidade Falha]{.kicker}

<!--en:5cf723dc-->
- **Monotonicidade em cada coordenada:** aumentar a característica $x_i$ sempre empurra $o_j = \sum_i x_i w_{ij} + b_j$ na mesma direção, mas grandezas reais como o risco à saúde vs. temperatura corporal sobem em *ambos* os lados de $37^\circ\textrm{C}$.

<!--en:1530da0d-->
- **Zero interações entre características:** aumentar $x_i$ em $1$ desloca $o_j$ por $w_{ij}$ independentemente do valor de todas as outras características, enquanto o significado de um pixel brilhante depende de seus vizinhos formarem uma gola ou uma manga.

<!--en:40147df7-->
- **Características intermediárias aprendidas:** enumerar à mão interações entre múltiplos pixels ao longo de $d = 784$ pixels é intratável — camadas ocultas aprendem-nas diretamente dos dados.

<!--en:6df5945f-->
::: {.slide title="O Problema XOR: Quatro Pontos Que Nenhuma Reta Separa"}

<!--en:76b62535-->
[Interações entre Características]{.kicker}

<!--en:1a53cc02-->
- **Inversão de direção em $\{0, 1\}^2$:** alterar $x_1$ de $0$ para $1$ *aumenta* $y = x_1 \oplus x_2$ quando $x_2 = 0$, mas *diminui* $y$ quando $x_2 = 1$.

<!--en:55d8e2ec-->
- **Prova algébrica de impossibilidade:** a classe $1$ em $(0, 1), (1, 0)$ exige $w_1 + w_2 + 2b > 0$, enquanto a classe $0$ em $(0, 0), (1, 1)$ exige $w_1 + w_2 + 2b \le 0$ — uma contradição. $\blacksquare$

<!--en:17e81d52-->
- **Ponto médio diagonal compartilhado:** ambas as diagonais se cruzam em $(1/2, 1/2)$, de modo que todo classificador linear erra pelo menos um vértice.

<!--en:45b028ee-->
::: {.slide title="Camadas Ocultas: Transformações Afins Seguidas de Não Linearidade"}

<!--en:ee7c2c3b-->
[A Arquitetura MLP]{.kicker}

<!--en:b55afcd2-->
Um MLP supera a linearidade inserindo uma ou mais *camadas ocultas* que transformam um minilote $\mathbf{X} \in \mathbb{R}^{n \times d}$ em representações aprendidas $\mathbf{H} \in \mathbb{R}^{n \times h}$ antes da camada de saída:

<!--en:f3394ccd-->
- **Parâmetros da primeira camada:** $\mathbf{W}^{(1)} \in \mathbb{R}^{d \times h}$ e o viés de linha $\mathbf{b}^{(1)} \in \mathbb{R}^h$ (com *broadcasting*) calculam as pré-ativações $\mathbf{Z} \in \mathbb{R}^{n \times h}$.

<!--en:2975f9f5-->
- **Ativação elemento a elemento $\phi$:** aplica uma não linearidade escalar (como $\mathrm{ReLU}(z) = \max(z, 0)$) elemento por elemento.

<!--en:892ac331-->
- **Camada de saída:** $\mathbf{W}^{(2)} \in \mathbb{R}^{h \times q}$ e $\mathbf{b}^{(2)} \in \mathbb{R}^q$ mapeiam as características ocultas $\mathbf{H}$ nos logits de classe $\mathbf{O} \in \mathbb{R}^{n \times q}$.

<!--en:d4744a44-->
::: {.slide title="Por Que Empilhar Camadas Lineares sem φ Colapsa"}

<!--en:592b0463-->
[O Papel da Não Linearidade]{.kicker}

<!--en:519ca1dc-->
- **Ganho zero em poder expressivo:** sem $\phi$, qualquer pilha de camadas lineares reduz-se por multiplicação a uma única transformação afim $d \times q$ que ainda falha no XOR.

<!--en:0c358352-->
- **Gargalo de posto baixo:** se $h_k < \min(d, q)$, então $\mathrm{rank}(\mathbf{W}) \le h_k$, *encolhendo* estritamente a classe de modelos lineares.

<!--en:2c1b984d-->
- **A não linearidade bloqueia a associatividade:** a função elemento a elemento $\mathrm{ReLU}(z) = \max(z, 0)$ impede que $\mathrm{ReLU}(\mathbf{X}\mathbf{W}^{(1)})\mathbf{W}^{(2)}$ seja fatorada como $\mathbf{X}(\mathbf{W}^{(1)}\mathbf{W}^{(2)})$.

<!--en:37bf730c-->
::: {.slide title="Resolvendo o XOR Explicitamente com Duas Unidades Ocultas ReLU"}

<!--en:d9f29e36-->
[Exemplo Construtivo]{.kicker}

<!--en:3ca8bbe7-->
Com $h = 2$ unidades ocultas ReLU, podemos resolver o XOR em forma fechada fazendo ambas as unidades lerem a soma das coordenadas $s = x_1 + x_2$ com limiares em $0$ e $1$:

<!--en:00930b57-->
- **Unidade 1 ($h_1 = \mathrm{ReLU}(x_1 + x_2)$):** acompanha a soma $s \in \{0, 1, 2\}$ nos quatro vértices.

<!--en:0c635cba-->
- **Unidade 2 ($h_2 = \mathrm{ReLU}(x_1 + x_2 - 1)$):** permanece $0$ em $(0, 0), (0, 1), (1, 0)$ e ativa ($h_2 = 1$) *apenas* em $(1, 1)$, de modo que $o = h_1 - 2h_2$ subtrai $2$ e dobra $(1, 1)$ de volta para $0$.

<!--en:bb3c51a6-->
::: {.slide title="Pesos Alternativos para o XOR e Limites de uma Única Unidade"}

<!--en:eab2b661-->
[Exemplo Construtivo · Unicidade]{.kicker}

<!--en:32fd6f9a-->
- **Pontos ocultos distintos:** definir $h_1 = \mathrm{ReLU}(x_1 - x_2)$ e $h_2 = \mathrm{ReLU}(x_2 - x_1)$ leva $(1, 0) \mapsto (1, 0)$ e $(0, 1) \mapsto (0, 1)$, enquanto colapsa ambos os vértices da classe 0, $(0, 0)$ e $(1, 1)$, em $(0, 0)$, de modo que $o = h_1 + h_2$ resolve o XOR de forma limpa.

<!--en:a0d650b2-->
- **Por que 1 unidade oculta ReLU não resolve o XOR:** uma única unidade $h_1 = \mathrm{ReLU}(w_1 x_1 + w_2 x_2 + b)$ é monotônica ao longo de $(w_1, w_2)$ e só consegue recortar um único semiespaço — logo, $h \ge 2$ é mínimo.

<!--en:c1a071b6-->
::: {.slide title="Geometria do XOR: Dobrando o Espaço Até Torná-lo Separável"}

<!--en:5630e7d3-->
[Aprendizado de Representações]{.kicker}

<!--en:3caa76ff-->
Visualizar o espaço de entrada $(x_1, x_2)$ ao lado do espaço oculto aprendido $(h_1, h_2)$ revela como camadas ocultas classificam conjuntos não separáveis:

<!--en:7691ec0c-->
- **Espaço de entrada (esquerda):** a rede recorta a faixa diagonal $1/2 < x_1 + x_2 < 3/2$ pela interseção de dois semiespaços.

<!--en:b5591653-->
- **Espaço oculto (direita):** o mapeamento $(x_1, x_2) \mapsto (h_1, h_2)$ dobra o quadrado unitário ao longo de $x_1 + x_2 = 1$, colapsando *ambos* os vértices da classe 1, $(0, 1)$ e $(1, 0)$, no único ponto oculto $(1, 0)$.

<!--en:3ece3ca8-->
- **Leitura linear:** no espaço oculto, a única reta $h_1 - 2h_2 = 1/2$ separa de forma limpa a classe $1$ da classe $0$.

<!--en:5838a916-->
::: {.slide title="Escalonamento de Parâmetros e Hierarquias Composicionais Profundas"}

<!--en:fafe39f2-->
[De 2 Camadas a K Camadas]{.kicker}

<!--en:1558fef5-->
- **Contagem geral de parâmetros com 1 camada oculta:** $(d + 1)h + (h + 1)q = dh + h + hq + q$ parâmetros e $dh + hq$ multiplicações-adições por exemplo.

<!--en:c306c86e-->
- **Predomínio da primeira camada no Fashion-MNIST ($d = 784, h = 256, q = 10$):** $\mathbf{W}^{(1)}, \mathbf{b}^{(1)}$ concentram $785 \times 256 = 200{,}960$ dos $203{,}530$ parâmetros, quase $99\%$ do modelo.

<!--en:bfd7bde0-->
- **Adicionando uma segunda camada oculta ($256 \to 256$):** acrescenta $257 \times 256 = 65{,}792$ parâmetros ($269{,}322$ no total).

<!--en:75d00da2-->
::: {.slide title="Aproximação Universal 1D: Uma Soma de Dobradiças ReLU"}

<!--en:6f77220b-->
[Poder Expressivo · Largura]{.kicker}

<!--en:6ba146f7-->
Quais funções uma única camada oculta ($K = 2$) consegue representar? Na reta real ($d = 1$), cada unidade ReLU $a_j\,\mathrm{ReLU}(x - t_j)$ atua como uma *dobradiça* no nó $t_j$:

<!--en:7a38b314-->
- **Polilinhas lineares por partes:** a unidade $j$ vale $0$ para $x \le t_j$ e altera a inclinação total em $a_j$ para $x > t_j$. Somar $h$ dobradiças mais um viés de saída constrói *qualquer* polilinha contínua com $h$ nós interiores ($h + 1$ segmentos lineares).

<!--en:a63f14d0-->
- **Aproximação uniforme em $[a, b]$:** como toda função contínua em um intervalo fechado e limitado pode ser aproximada dentro de qualquer $\epsilon > 0$ por uma polilinha suficientemente fina, uma única camada ReLU suficientemente larga aproxima qualquer função contínua 1D.

<!--en:1d80d496-->
::: {.slide title="O Teorema da Aproximação Universal e Seus Limites"}

<!--en:f067cafb-->
[Poder Expressivo · Garantias vs. Realidade]{.kicker}

<!--en:5d6319af-->
- **Aproximação universal (Cybenko, 1989; Leshno et al., 1993):** para qualquer $\phi$ contínua não polinomial e qualquer $f$ contínua em um compacto $K \subset \mathbb{R}^d$, um MLP com 1 camada oculta $g(\mathbf{x}) = \sum_{j=1}^h v_j\phi(\mathbf{w}_j^\top\mathbf{x} + b_j) + b^{(2)}$ satisfaz $\sup_{\mathbf{x} \in K}|f(\mathbf{x}) - g(\mathbf{x})| < \epsilon$.

<!--en:14428f82-->
- **Maldição exponencial da largura:** aproximar funções oscilantes em $\mathbb{R}^d$ com uma única camada oculta pode exigir $h = \Omega(\epsilon^{-d})$ unidades.

<!--en:ef37f232-->
- **Sem garantia de aprendibilidade:** prova que bons pesos *existem*, não que o SGD os encontre nem que generalize a partir de amostras finitas.

<!--en:99e8375d-->
::: {.slide title="Por Que a Profundidade Importa: Compor Dobras Multiplica Regiões"}

<!--en:4cf6aebb-->
[Poder Expressivo · Eficiência em Profundidade]{.kicker}

<!--en:4dbd856f-->
Enquanto adicionar unidades a uma *única* camada oculta acrescenta dobradiças uma a uma ($h + 1$ partes lineares), empilhar camadas *compõe* aplicações que dobram o espaço e **multiplica** o número de partes lineares (Telgarsky, 2016):

<!--en:9e3085d6-->
- **A aplicação tenda de 2 ReLUs:** em $[0, 1]$, duas unidades ReLU calculam a função tenda simétrica:
  $$g(z) = 2\,\mathrm{ReLU}(z) - 4\,\mathrm{ReLU}(z - 1/2)$$

<!--en:34bd0548-->
- **Dobramento exponencial ao longo da profundidade:** cada composição com $g$ dobra $[0, 1]$ ao meio, duplicando os segmentos lineares: $g^{\circ m}$ tem $2^m$ partes lineares usando apenas $m$ camadas ocultas de $2$ unidades ($2m$ unidades no total).

<!--en:811c3435-->
- **10 camadas vs. 1 camada:** em $m = 10$, uma rede profunda de $20$ unidades ReLU produz $2^{10} = 1{,}024$ partes; reproduzi-la com uma única camada oculta exige $2^{10} - 1 = 1{,}023$ unidades.

<!--en:46b23265-->
::: {.slide title="Funções de Ativação e Fluxo de Gradiente"}

<!--en:59a66cec-->
[Funções de Ativação · Visão Geral]{.kicker}

<!--en:8c5f46ca-->
Embora qualquer $\phi$ não polinomial baste para a aproximação universal, o treinamento por descida de gradiente depende da derivada $\phi'(z)$, que modula cada gradiente dos pesos de entrada pela regra da cadeia:

<!--en:83ad9e2c-->
- **Ativações retificadoras (acima):** a ReLU mantém inclinação $1$ para pré-ativações positivas e a GELU mantém inclinação próxima de $1$ quando $z \gtrsim 1$, permitindo que os gradientes atravessem pilhas profundas sem atenuação.

<!--en:0eb4ee53-->
- **Ativações compressoras (abaixo):** a sigmoide e a $\tanh$ comprimem $\mathbb{R}$ em intervalos limitados, de modo que suas derivadas $\phi'(z) \to 0$ saturam em ambas as caudas ($|z| \gtrsim 3$).

<!--en:c948752f-->
::: {.slide title="Ativações Retificadoras: ReLU, Leaky ReLU e GELU"}

<!--en:51bfab6e-->
[Funções de Ativação · Não Saturantes]{.kicker}

<!--en:0eb29c6f-->
Redes profundas modernas adotam por padrão não linearidades retificadoras nas camadas ocultas porque elas nunca saturam em entradas positivas:

<!--en:4c46b30a-->
- **ReLU ($\mathrm{ReLU}(z) = \max(z, 0)$):** a derivada é $1$ para $z > 0$ e $0$ para $z < 0$ ($0$ em $z = 0$ por convenção). É avaliada em uma única comparação e transmite gradientes sem atenuação nas unidades ativas.

<!--en:a3affb0c-->
- **Armadilha da ReLU morta e Leaky ReLU:** se um passo grande de gradiente empurrar os pesos de uma unidade de modo que $z_j < 0$ em *todos* os exemplos de treinamento, $\phi'(z_j) = 0$ zera permanentemente os gradientes de seus pesos. A *Leaky ReLU*, $\max(z, \alpha z)$ com $\alpha \approx 0.01$, preserva uma pequena inclinação no semieixo negativo para que unidades inativas possam se recuperar.

<!--en:f2e3aa81-->
- **GELU ($z\,\Phi(z)$) e SiLU ($z\,\sigma(z)$):** ponderam $z$ pela CDF normal padrão $\Phi(z)$ (ou pela sigmoide logística $\sigma(z)$), suavizando o vértice da ReLU em $z = 0$ (em que $\mathrm{GELU}'(0) = 1/2$) com uma leve depressão negativa perto de $z \approx -0.75$. São o padrão nos Transformers modernos.

<!--en:78491279-->
::: {.slide title="Ativações Compressoras: Sigmoide, Tanh e Saturação"}

<!--en:2555b79b-->
[Funções de Ativação · Portões Limitados]{.kicker}

<!--en:00deba3d-->
Redes neurais clássicas usavam curvas suaves em S que comprimem $\mathbb{R}$ em $(0, 1)$ ou $(-1, 1)$, mas sofrem severa atenuação de gradiente ao longo da profundidade:

<!--en:b3822f9b-->
- **Sigmoide logística:** $\sigma(z) = \frac{1}{1 + e^{-z}} \in (0, 1)$ tem derivada $\sigma'(z) = \sigma(z)(1 - \sigma(z)) \le 1/4$ (com máximo em $z = 0$). Mesmo perto de $z = 0$, empilhar $K = 10$ camadas sigmoides reduz os gradientes por pelo menos $4^{-10} \approx 10^{-6}$.

<!--en:88fc9e3c-->
- **Tangente hiperbólica:** $\tanh(z) = \frac{1 - e^{-2z}}{1 + e^{-2z}} = 2\sigma(2z) - 1 \in (-1, 1)$ é centrada em zero com derivada $1 - \tanh^2(z) \le 1$ em $z = 0$, evitando a penalidade de $1/4$ perto da origem.

<!--en:c1458931-->
- **Saturação nas caudas em $|z| = 4$:** em $z = \pm 4$, $\sigma'(\pm 4) \approx 0.018$ e $\tanh'(\pm 4) \approx 0.0013$ — ambas esmagam os gradientes em $>98\%$. Hoje, $\sigma$ e $\tanh$ servem como saídas de probabilidade ou *portões* multiplicativos em LSTMs/GRUs, e não como ativações ocultas profundas.

<!--en:5f9e5edd-->
::: {.slide title="Comparação Quantitativa das Derivadas de Ativação"}

<!--en:3962e33b-->
[Funções de Ativação · Lado a Lado]{.kicker}

<!--en:c1c560ad-->
- **Cauda positiva ($z = +4$):** ReLU, Leaky ReLU e GELU mantêm inclinação unitária ($\phi'(+4) = 1.000$), enquanto a sigmoide ($0.018$) e a $\tanh$ ($0.0013$) atenuam os gradientes em $>98\%$.

<!--en:0a999595-->
- **Origem ($z = 0$):** a sigmoide atinge seu pico em $\sigma'(0) = 0.25$ (encolhimento de $4\times$ por camada mesmo sem saturação); $\tanh'(0) = 1.00$ e $\mathrm{GELU}'(0) = 0.50$.

<!--en:675eeaad-->
- **Cauda negativa ($z = -4$):** a ReLU vale $0$ (morta se $z < 0$ em todas as entradas); a Leaky ReLU preserva inclinação $0.01$ para recuperação.

<!--en:a448b9bb-->
::: {.slide title="Teste de Conceitos: Parâmetros, Regiões e Sobrevivência do Gradiente"}

<!--en:ffcb46a8-->
[Teste de Conceitos]{.kicker}

<!--en:cb0b984a-->
Teste seu domínio da mecânica de MLPs em três cálculos rápidos:

<!--en:e9dbe500-->
1. **Contagem de parâmetros com duas camadas ocultas:** no Fashion-MNIST ($d = 784, q = 10$), quantos parâmetros totais tem um MLP com duas camadas ocultas de largura $256$ ($784 \to 256 \to 256 \to 10$, com vieses)? E se todas as $\phi$ forem removidas?

<!--en:ea5b00c8-->
2. **Partes por profundidade vs. largura:** para entrada e saída 1D, quantas partes lineares $12$ unidades ReLU conseguem criar em $1$ camada oculta de $12$ unidades vs. $6$ camadas ocultas de $2$ unidades?

<!--en:1a9521bd-->
3. **Produto de inclinações em 5 camadas:** ao longo de uma cadeia de $5$ unidades ocultas com pesos unitários ($w = 1$), que fração do gradiente a montante sobrevive se cada unidade estiver em $z = 0$ sob sigmoide vs. $z = 4$ sob ReLU?

<!--en:557b98b6-->
**Respostas:**

<!--en:a352614e-->
1. **Parâmetros:** $785 \times 256 + 257 \times 256 + 257 \times 10 = 200{,}960 + 65{,}792 + 2{,}570 = 269{,}322$. Sem $\phi$, toda a rede colapsa em uma única transformação afim de $784 \times 10$ ($7{,}850$ parâmetros efetivos).

<!--en:b14b19c9-->
2. **Partes:** uma camada de $12$ unidades produz no máximo $12 + 1 = 13$ partes; $6$ camadas de $2$ unidades ($g^{\circ 6}$) produzem $2^6 = 64$ partes.

<!--en:3625fc60-->
3. **Sobrevivência do gradiente:** a sigmoide em $z = 0$ retém $(1/4)^5 = 1/1024 \approx 0.1\%$; a ReLU em $z = 4$ retém $1^5 = 100\%$.

<!--en:c8be603c-->
::: {.slide title="Resumo: Perceptrons Multicamadas e Funções de Ativação"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:e933cf29-->
| Conceito / operação | Forma matemática | Propriedade-chave / complexidade | Papel no aprendizado profundo |

<!--en:04c2e87e-->
| **MLP de 1 camada oculta** | $\mathbf{H} = \phi(\mathbf{X}\mathbf{W}^{(1)} + \mathbf{b}^{(1)})$, $\mathbf{O} = \mathbf{H}\mathbf{W}^{(2)} + \mathbf{b}^{(2)}$ | $(d + 1)h + (h + 1)q$ parâmetros | Aprende interações não lineares entre características (por exemplo, XOR, partes de imagem) |

<!--en:34ab9199-->
| **Colapso linear ($\phi = \mathrm{id}$)** | $\mathbf{O} = \mathbf{X}(\mathbf{W}^{(1)}\mathbf{W}^{(2)}) + \mathbf{b}$ | Posto $\le \min(d, h, q)$ | Prova que a não linearidade $\phi$ é obrigatória em toda camada oculta |

<!--en:a6318691-->
| **Aproximação universal** | $\sum_{j=1}^h v_j\,\phi(\mathbf{w}_j^\top\mathbf{x} + b_j) + b^{(2)}$ | Aproxima qualquer $f$ contínua em compacto $K \subset \mathbb{R}^d$ | Garante a existência para $K = 2$, mas a largura $h$ pode crescer como $\Omega(\epsilon^{-d})$ |

<!--en:bc7e9144-->
| **Dobramento espacial por profundidade** | $g^{\circ m}(z)$ com tenda $g$ de 2 ReLUs | $2^m$ partes com $2m$ unidades ($O(m)$ vs. $O(2^m)$) | Explica por que composições profundas alcançam eficiência exponencial em parâmetros |

<!--en:6e74a524-->
| **ReLU / GELU** | $\max(z, 0)$ / $z\,\Phi(z)$ | $\phi'(z) = 1$ para $z \gg 0$; $\phi'(z) = 0$ para $z \ll 0$ | Ativações padrão em camadas ocultas; evitam saturação do gradiente na cauda |

<!--en:45b6af7f-->
| **Sigmoide / Tanh** | $\frac{1}{1+e^{-z}}$ / $2\sigma(2z) - 1$ | $\sigma'(0) = 1/4$, $\tanh'(0) = 1$; $\phi'(\pm 4) < 0.02$ | Portões limitados, probabilidades binárias e compressores de estado recorrente |
