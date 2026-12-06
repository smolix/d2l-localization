<!--en:33d3b96b-->
# Convoluções para Imagens

<!--en:852f5868-->
Na :numref:`sec_why-conv`, deduzimos a camada convolucional no papel a partir de dois princípios geométricos: equivariância à translação e localidade. Agora veremos o que essa fórmula de fato calcula sobre uma imagem e se a descida de gradiente consegue descobrir kernels úteis automaticamente a partir dos dados.

<!--en:55f0a41b-->
Considere localizar bordas verticais onde uma região clara encontra uma escura. Subtrair o vizinho à direita de cada pixel ($[\mathbf{X}]_{i,j} - [\mathbf{X}]_{i,j+1}$) resulta em zero dentro de regiões uniformes, $+1$ onde o branco passa para o preto e $-1$ onde o preto retorna ao branco. Varrer o detector de dois pesos $(1, -1)$ por todas as posições válidas da imagem produz um *mapa de bordas*. Nesta seção, implementamos a correlação cruzada bidimensional, testamos nosso detector de bordas projetado manualmente, deixamos a descida de gradiente *aprender* $(1, -1)$ diretamente a partir dos dados, mostramos como uma convolução se torna uma única multiplicação de matrizes (*im2col*) e deduzimos como empilhar camadas amplia o campo receptivo de uma unidade.

<!--en:47958ed8-->
## Correlação Cruzada

<!--en:5e4296fe-->
### A Operação

<!--en:ae7e906d-->
Deixando os canais de lado por ora, sejam a entrada $\mathbf{X}$ uma matriz de $n_\textrm{h} \times n_\textrm{w}$ e o kernel $\mathbf{K}$ uma matriz de $k_\textrm{h} \times k_\textrm{w}$. O kernel define uma *janela* deslizante de forma $k_\textrm{h} \times k_\textrm{w}$. Posicionando o canto superior esquerdo da janela em $(i, j)$, multiplicamos elemento a elemento o patch de entrada coberto por $\mathbf{K}$ e somamos os produtos para obter o elemento de saída em $(i, j)$:

<!--en:3688b38b-->
Essa é a *correlação cruzada bidimensional* de $\mathbf{X}$ com $\mathbf{K}$, escrita $\mathbf{Y} = \mathbf{X} \star \mathbf{K}$ com índices baseados em zero que correspondem ao código. Enquanto a :numref:`sec_why-conv` centralizou deslocamentos simetricamente de $-\Delta$ a $\Delta$, ancorar no canto superior esquerdo difere apenas por um deslocamento fixo de $\Delta$, além de lidar naturalmente com kernels de tamanho par (como um kernel de $2 \times 2$ ou nosso detector de bordas de $1 \times 2$) que não possuem pixel central.

<!--en:fa1b7da9-->
![Correlação cruzada bidimensional. As partes sombreadas são o primeiro elemento de saída e os elementos de entrada e do kernel usados para calculá-lo: $0\times0+1\times1+3\times2+4\times3=19$.](../img/correlation.svg)

<!--en:2f8e5deb-->
Na :numref:`fig_correlation`, deslizamos um kernel de $2 \times 2$ sobre uma entrada de $3 \times 3$ um pixel por vez, da esquerda para a direita e de cima para baixo. A janela cabe perfeitamente em quatro posições, produzindo a saída de $2 \times 2$:

<!--en:4741e012-->
Observe que a saída encolhe ligeiramente ao longo de cada eixo porque o kernel precisa permanecer inteiramente dentro da entrada. Ajustar uma janela de largura $k$ em um comprimento $n$ deixa $n - k + 1$ posições válidas, de modo que a forma de saída é

<!--en:12d81c14-->
Assim, uma entrada de $3 \times 3$ com um kernel de $2 \times 2$ produz $2 \times 2$, uma imagem de $6 \times 8$ com um kernel de $1 \times 2$ produz $6 \times 7$ e uma imagem de $28 \times 28$ do Fashion-MNIST com um kernel de $5 \times 5$ produz $24 \times 24$. Sempre que queremos preservar as dimensões espaciais, contornamos a entrada com uma borda de zeros (*preenchimento*), técnica que examinamos junto com strides e dilatação na :numref:`sec_padding`.

<!--en:869d223f-->
### Implementação

<!--en:6a869f7c-->
Implementamos a :eqref:`eq_corr2d` diretamente em `corr2d` usando um par de laços sobre todas as coordenadas de saída.

<!--en:81e1f383-->
Para verificar `corr2d` contra nosso cálculo manual na :numref:`fig_correlation`, construímos o tensor de entrada `X` de $3 \times 3$ e o kernel `K` de $2 \times 2$ e avaliamos `corr2d(X, K)`.

<!--en:f567e1b2-->
A saída reproduz a :numref:`fig_correlation` elemento por elemento (e, como mostrado na :numref:`sec_why-conv`, a convolução matemática estrita com um kernel espelhado $\mathbf{K}'$ aprende exatamente a mesma família de camadas, razão pela qual seguimos a terminologia padrão de aprendizado profundo e chamamos a correlação cruzada de “convolução”).

<!--en:bfe11c62-->
## Camadas Convolucionais

<!--en:2cdc020d-->
### A Camada

<!--en:c6371ece-->
Uma camada convolucional bidimensional aplica correlação cruzada à sua entrada com um kernel aprendido e soma um viés escalar. Assim como fizemos com os pesos de MLP no :numref:`chap_perceptrons`, inicializamos o kernel a partir de $\mathcal{N}(0, 0.01^2)$ e o viés com zero. Abaixo, `Conv2D` registra ambos os parâmetros e chama `corr2d` em sua passagem direta; uma camada com um kernel de altura $h$ e largura $w$ é chamada de camada convolucional de $h \times w$.

<!--en:29cd9061-->
Ao contrário de uma camada densa, uma camada convolucional não fica presa a uma resolução fixa de entrada porque seus parâmetros dependem apenas do tamanho do kernel. Exatamente a mesma camada de $2 \times 2$ (5 parâmetros no total) processa tanto nosso tensor `X` de $3 \times 3$ quanto uma imagem de $6 \times 8$, retornando saídas de formas $2 \times 2$ e $5 \times 7$:

<!--en:c9e5aa07-->
### Detecção de Bordas

<!--en:3d9a357b-->
Testamos agora o detector de bordas verticais da introdução em uma imagem sintética de $6 \times 8$ cujas quatro colunas centrais são pretas (`0`) e as colunas externas são brancas (`1`).

<!--en:68513ff0-->
Definimos o kernel de $1 \times 2$

<!--en:eb45803b-->
Em cada posição $(i, j)$, isso calcula a *diferença finita* horizontal $[\mathbf{X}]_{i,j} - [\mathbf{X}]_{i,j+1}$, uma aproximação discreta (a menos do sinal) da derivada horizontal do brilho, que se anula em regiões planas e apresenta picos onde quer que a intensidade salte.

<!--en:e810b3a9-->
Aplicar correlação cruzada à imagem listrada `X` de $6 \times 8$ com o kernel de diferença horizontal `K` de $1 \times 2$ via `corr2d(X, K)` produz o mapa de bordas `Y` de $6 \times 7$:

<!--en:568358e4-->
Como esperado, `Y` dispara `+1` ao longo da fronteira do branco para o preto, `-1` ao longo da fronteira do preto para o branco e `0` em todos os demais pontos. Aplicar exatamente o mesmo kernel à imagem transposta (transformando a faixa vertical em horizontal) resulta inteiramente em zeros:

<!--en:71c591a4-->
Claramente, `[1, -1]` responde estritamente a bordas verticais. Detectar bordas horizontais, diagonais, cantos ou texturas exige kernels completamente diferentes.

<!--en:f0af4887-->
### Aprendendo um Kernel

<!--en:61cacfaf-->
Projetar `[1, -1]` manualmente é fácil quando sabemos exatamente qual característica queremos, mas nenhum engenheiro consegue especificar à mão milhares de filtros intermediários ao longo de uma rede profunda. Pode a descida de gradiente recuperar o kernel `[1, -1]` apenas a partir do par entrada–saída `(X, Y)`? Testamos isso usando a camada convolucional 2D nativa de cada framework (sem viés e com pesos inicializados a partir de $\mathcal{N}(0, 0.01^2)$), minimizando o erro quadrático somado sobre todos os 42 elementos de saída ao longo de 10 passos de gradiente com taxa de aprendizado $0.03$. Como camadas nativas esperam tensores 4D contendo os eixos de lote e de canais (:numref:`sec_channels`), remodelamos `X` e `Y` adequadamente.

<!--en:c29c5d61-->
Inicialmente, a perda fica perto de 12 (o kernel aleatório próximo de zero erra todos os 12 pixels de borda $\pm 1$ por cerca de 1) e, em apenas nove passos, cai para abaixo de 0.01. Inspecionar o kernel aprendido confirma o que ele encontrou:

<!--en:67d25b0b-->
Ambos os elementos ficam a cerca de 0.02 de `[1, -1]`. Nada nesse laço sabia qualquer coisa sobre bordas: dado um sinal de perda, a descida de gradiente descobriu o filtro por conta própria. Aqui supervisionamos uma única camada diretamente com `Y`; em uma CNN profunda, a retropropagação aprende os kernels de todas as camadas de ponta a ponta apenas a partir da perda final da tarefa.

<!--en:0b85caf9-->
## Convolução como Multiplicação de Matrizes

<!--en:5bdffcd7-->
Embora os laços aninhados em `corr2d` tornem a matemática transparente, visitar um pixel de saída por vez em Python é lento demais para cargas reais de trabalho. Uma solução clássica, e ainda um dos algoritmos entre os quais as bibliotecas escolhem, é reformular a correlação cruzada como uma única grande multiplicação de matrizes, exatamente a operação que as GPUs executam em velocidade máxima. Observe que cada elemento de saída na :numref:`fig_correlation` é simplesmente o produto escalar do kernel achatado de $k_\textrm{h} k_\textrm{w}$ elementos pela janela de entrada achatada correspondente. Extrair todas as $(n_\textrm{h}-k_\textrm{h}+1)(n_\textrm{w}-k_\textrm{w}+1)$ janelas e empilhá-las como linhas produz uma matriz de patches; multiplicá-la pelo kernel achatado calcula toda a correlação cruzada de uma só vez. Essa transformação padrão de disposição é chamada de *im2col* (“imagem para colunas”, ou linhas neste caso). A :numref:`fig_conv_im2col` realiza essa transformação no exemplo da :numref:`fig_correlation`.

<!--en:107554a5-->
![A correlação cruzada da :numref:`fig_correlation` como um único produto matricial. Cada uma das quatro janelas de $2 \times 2$ da entrada torna-se uma linha da matriz de patches, e a multiplicação pelo kernel achatado produz a saída achatada. As células sombreadas acompanham a primeira janela até sua linha e até a saída 19. O pixel central 4 pertence a todas as quatro janelas e, portanto, aparece em todas as linhas.](../img/conv-im2col.svg)

<!--en:76713479-->
A contrapartida é memória extra de trabalho, já que cada pixel interno é duplicado em até $k_\textrm{h} k_\textrm{w}$ patches. Abaixo verificamos na :numref:`fig_correlation` que essa única multiplicação de matrizes coincide exatamente com `corr2d`:

<!--en:3bcd7d8a-->
A discrepância é identicamente zero: um único produto matricial reproduz `corr2d` perfeitamente.

<!--en:c30f2dea-->
De modo equivalente, podemos desenrolar o *kernel* em vez da entrada em uma matriz em banda esparsa $\mathbf{W}$ que multiplica a imagem achatada — o análogo 2D exato do painel (c) na :numref:`fig_why_conv_weight_sharing`, em que cada linha repete o mesmo pequeno conjunto de pesos do kernel. Enxergar uma convolução como uma camada densa estruturada fecha o ciclo com a dedução da :numref:`sec_why-conv` (e os exercícios constroem $\mathbf{W}$ explicitamente).

<!--en:ad4fc956-->
## Mapas de Características e Campos Receptivos

<!--en:e7983df8-->
Uma única camada convolucional enxerga apenas um patch do tamanho do seu kernel, ao passo que reconhecer objetos inteiros exige integrar contexto sobre áreas muito mais amplas. Lembre-se da :numref:`subsec_why-conv-channels` de que a saída de uma camada convolucional é chamada de *mapa de características* (como nosso mapa de bordas verticais `Y`). Para qualquer elemento $x$ em um mapa de características, seu *campo receptivo* é a região da imagem de entrada (ou de uma camada anterior) cujos valores podem influenciar $x$ durante a propagação direta, tomando emprestado o termo da neurofisiologia da :numref:`field_visual`.

<!--en:b36f221e-->
### Camadas Empilhadas

<!--en:24a25ec4-->
Na :numref:`fig_correlation`, a saída sombreada `19` possui um campo receptivo de $2 \times 2$ cobrindo os quatro pixels superiores esquerdos de $\mathbf{X}$. Empilhe agora uma *segunda* camada convolucional de $2 \times 2$ sobre a saída $\mathbf{Y}$ de $2 \times 2$ para produzir um único escalar $z$: $z$ depende de todos os quatro elementos de $\mathbf{Y}$, que juntos dependem de todos os nove elementos de $\mathbf{X}$. Empilhar camadas expande suavemente o campo receptivo com a profundidade.

<!--en:f95c9394-->
Com que rapidez ele cresce? Cada camada convolucional de $k \times k$ alcança $k - 1$ pixels além de um único elemento de sua entrada; portanto, empilhar $L$ camadas com tamanhos de kernel $k_1, \ldots, k_L$ produz um campo receptivo de comprimento lateral

<!--en:b302e3ef-->
Para uma pilha de $L$ camadas consecutivas de $3 \times 3$, cada camada acrescenta 2 pixels, cobrindo $(2L + 1) \times (2L + 1)$ entradas: $5 \times 5$ após duas camadas e $7 \times 7$ após três (:numref:`fig_conv_receptive_field`). Esse crescimento linear é na verdade uma vantagem, e não um motivo para recorrer a kernels enormes: três camadas empilhadas de $3 \times 3$ alcançam o mesmo campo receptivo de $7 \times 7$ de uma única camada de $7 \times 7$ usando muito menos parâmetros ($3 \times 9 = 27$ pesos contra 49 por par de canais) enquanto intercalam três não linearidades em vez de uma.

<!--en:39917513-->
![Campo receptivo de uma unidade após três camadas unidimensionais com tamanho de kernel 3. As células sombreadas são as unidades das quais a unidade do topo depende, e as linhas conectam cada uma delas às suas entradas. Cada camada alarga o campo receptivo em 2, chegando a 7 entradas.](../img/conv-receptive-field.svg)

<!--en:48e4c9cc-->
### Campos Receptivos Efetivos

<!--en:77d044db-->
Tenha em mente que $r$ mede o campo receptivo *teórico* (todo pixel de entrada que possua *algum* caminho até uma unidade de saída) sem dizer com que intensidade cada pixel realmente contribui. Medindo diretamente os gradientes em relação à entrada, :citet:`Luo.Li.Urtasun.ea.2016` mostraram que o campo receptivo *efetivo* decai acentuadamente à medida que se afasta do centro segundo uma curva aproximadamente gaussiana em forma de sino, tanto em redes não treinadas quanto em redes treinadas. Unidades profundas podem teoricamente enxergar longe pela imagem, mas sua sensibilidade concentra-se fortemente perto do centro.

<!--en:eed4e2a0-->
Contar caminhos explica a forma de sino. Uma entrada na extremidade do campo receptivo alcança a unidade de saída por uma única cadeia de conexões, ao passo que a entrada central dispõe de muitas rotas através das camadas intermediárias. A :numref:`fig_conv_rf_paths` conta esses caminhos para a torre da :numref:`fig_conv_receptive_field`: a entrada central possui sete caminhos até a unidade do topo e cada entrada da extremidade possui apenas um. Se todos os pesos tiverem magnitude semelhante, a influência de uma entrada cresce com seu número de caminhos.

<!--en:b92775ee-->
![Número de caminhos de cada unidade até a unidade do topo da :numref:`fig_conv_receptive_field` (três camadas unidimensionais com tamanho de kernel 3). Cada contagem é a soma das contagens das unidades que a célula alimenta. Células mais escuras têm mais caminhos do que as demais células de sua camada, e as barras repetem as contagens da linha de entrada: 1, 3, 6, 7, 6, 3, 1.](../img/conv-rf-paths.svg)

<!--en:405695e8-->
Duas lacunas práticas permanecem em nossa camada básica: toda convolução sem preenchimento encolhe as dimensões espaciais enquanto subamostra os pixels da borda, e um único kernel detecta apenas um padrão. Tratamos do dimensionamento espacial e das bordas a seguir na :numref:`sec_padding`, e dos mapas de características multicanal na :numref:`sec_channels`.

<!--en:30ac03ff-->
## Resumo

<!--en:92688a0c-->
Uma camada convolucional aplica correlação cruzada bidimensional com um kernel aprendido mais um viés escalar, deslizando o kernel por todas as janelas válidas da entrada. Um simples kernel de diferença finita de $1 \times 2$, `[1, -1]`, detecta bordas verticais em qualquer parte de uma imagem, e a descida de gradiente recupera exatamente esses pesos apenas a partir de dados de entrada–saída, assim como CNNs profundas aprendem hierarquias inteiras de filtros de ponta a ponta. A convolução matemática espelha o kernel, o que não faz diferença uma vez que os kernels são aprendidos. Uma convolução pode ser avaliada como uma única multiplicação de matrizes (*im2col*), e empilhar $L$ camadas convolucionais alarga o campo receptivo de cada unidade linearmente em $k_i - 1$ por camada.

<!--en:2294243a-->
## Exercícios

<!--en:6f4ddec6-->
1. [code] **Kernels projetados manualmente.** Projete alguns kernels manualmente.
    1. Dado um vetor direcional $\mathbf{v} = (v_1, v_2)$, deduza um kernel de detecção de bordas que detecte bordas ortogonais a $\mathbf{v}$, isto é, bordas na direção $(v_2, -v_1)$.
    1. Deduza um operador de diferenças finitas para a derivada de segunda ordem. Quais estruturas em imagens respondem mais fortemente a ele?
    1. Qual é o tamanho mínimo de um kernel para obter uma derivada de ordem $d$?
    1. Como você projetaria um kernel de desfoque? Por que você poderia querer usar um kernel desse tipo?
    1. Carregue uma fotografia, converta-a para um único canal e reduza sua resolução para cerca de $100 \times 100$ pixels (`corr2d` executa laços em Python). Aplique o detector de bordas, o kernel de desfoque e o kernel de nitidez “duas vezes a identidade menos o desfoque”, e exiba cada resultado ao lado da imagem original. O que o mapa de bordas de uma fotografia mostra que o mapa de bordas da faixa preta não podia mostrar?

    *Adaptado de Stanford CS231n, [Assignment 2](https://cs231n.github.io/assignments2024/assignment2/), notebook ConvolutionalNetworks.*

<!--en:ec8621f8-->
2. [code] **Convolução como matriz em banda.** A matriz de patches da :numref:`subsec_conv_matmul` desdobra a entrada. A construção oposta desenrola o kernel. Sejam $\mathbf{X}$ uma entrada de $4 \times 4$, $\mathbf{K}$ um kernel de $3 \times 3$ e $\textrm{vec}(\cdot)$ o achatamento linha por linha.
    1. Construa a matriz $\mathbf{W}$ de $4 \times 16$ tal que $\mathbf{W}\,\textrm{vec}(\mathbf{X}) = \textrm{vec}(\mathbf{Y})$, em que $\mathbf{Y}$ é a correlação cruzada de $\mathbf{X}$ com $\mathbf{K}$. Quantos elementos não nulos cada linha possui, e quantos valores distintos aparecem em $\mathbf{W}$?
    1. Construa $\mathbf{W}$ em código a partir de `K` e confirme que o produto reproduz `corr2d(X, K)`.
    1. Para uma entrada de $n \times n$ e um kernel de $k \times k$, conte os elementos de $\mathbf{W}$ armazenada como um array denso, os elementos não nulos de $\mathbf{W}$ e os elementos da matriz de patches. Como cada contagem cresce com $n$?
    1. Mantenha o padrão de esparsidade de $\mathbf{W}$, mas dê a cada linha seus próprios $k^2$ valores. O resultado é uma camada localmente conectada: o tensor de quarta ordem $\mathsf{V}$ da :numref:`sec_why-conv` em $[\mathbf{H}]_{i,j} = [\mathbf{U}]_{i,j} + \sum_{a,b} [\mathsf{V}]_{i,j,a,b}[\mathbf{X}]_{i+a,j+b}$, restrito a uma janela de $k \times k$ de deslocamentos $(a, b)$ antes de a equivariância à translação acoplar os pesos. Para uma entrada de $n \times n$, conte os parâmetros dessa camada, os de uma camada totalmente conectada com as mesmas formas de entrada e saída e os da convolução.

    *Adaptado de CMU 11-785, [Homework 2 Part 1](https://deeplearning.cs.cmu.edu/S21/index.html).*

<!--en:54bcee26-->
3. [code] **Campo receptivo efetivo.** ● O campo receptivo teórico $r$ desta seção delimita quais entradas *podem* influenciar uma saída; o campo receptivo efetivo mede o quanto elas realmente o fazem :cite:`Luo.Li.Urtasun.ea.2016`. Construa uma pilha de $L$ camadas convolucionais de canal único de $3 \times 3$ sem preenchimento, sem viés e sem não linearidade sobre uma entrada de $32 \times 32$, usando a camada nativa da :numref:`subsec_learning_kernel`. Sorteie cada elemento do kernel independentemente de uma distribuição normal padrão.
    1. Para $L = 3$ e um único sorteio dos kernels, retropropague um gradiente unitário a partir de uma unidade de saída próxima ao centro da última camada até a entrada e trace a magnitude do gradiente na entrada. Compare seu suporte com o campo receptivo teórico de $7 \times 7$ e diga onde a magnitude é maior.
    1. Calcule a média do gradiente quadrático na entrada ao longo de 500 sorteios dos kernels, para $L = 3$ e para $L = 10$. Some cada mapa médio ao longo de suas linhas e normalize o perfil resultante de colunas para que some um. Como a razão entre o desvio padrão do perfil e o comprimento lateral teórico $2L + 1$ muda com a profundidade?
    1. A :numref:`fig_conv_rf_paths` conta os caminhos para $L = 3$ em uma dimensão. Mostre que, para $L$ geral, o gradiente quadrático esperado na entrada, somado ao longo das linhas, é proporcional à convolução de $L$ cópias do vetor $(1, 1, 1)$. Deduza como o desvio padrão do perfil normalizado cresce com $L$.

<!--en:6ab5b67c-->
4. [code] **Passagem reversa de uma convolução.** ● Seja $\mathbf{Y}$ a correlação cruzada de canal único de uma entrada $\mathbf{X}$ com um kernel $\mathbf{K}$, conforme calculada por `corr2d`, e seja $\ell$ uma perda escalar que depende de $\mathbf{X}$ e $\mathbf{K}$ apenas por meio de $\mathbf{Y}$.
    1. Deduza $\partial \ell/\partial \mathbf{K}$ e $\partial \ell/\partial \mathbf{X}$ em termos de $\partial \ell/\partial \mathbf{Y}$, no estilo das equações de retropropagação da :numref:`sec_backprop`.
    1. Implemente sua expressão para $\partial \ell/\partial \mathbf{K}$ sem diferenciação automática para a perda $\ell = \sum_{i,j} G_{ij} Y_{ij}$, em que $\mathbf{G}$ é uma matriz aleatória fixa com a mesma forma de $\mathbf{Y}$. Compare-a com um gradiente por diferenças finitas centradas com passo $10^{-2}$ em tensores aleatórios pequenos `X` e `K`, e informe o maior erro relativo.
    1. Verifique sua expressão para $\partial \ell/\partial \mathbf{K}$ contra o gradiente do kernel calculado pela diferenciação automática no experimento da :numref:`subsec_learning_kernel`.

    *Adaptado de Michael Nielsen, [Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/chap6.html), Capítulo 6, e Stanford CS231n, [Assignment 2](https://cs231n.github.io/assignments2024/assignment2/), notebook ConvolutionalNetworks.*

<!--en:657a396a-->
[Discussões](https://d2l.discourse.group/t/65)

<!--en:63c44b48-->
[Discussões](https://d2l.discourse.group/t/66)

<!--en:00b73d0b-->
[Discussões](https://d2l.discourse.group/t/271)

<!--en:b79af65b-->
[Discussões](https://d2l.discourse.group/t/17996)

<!--en:91b0010d-->
Convoluções para Imagens<br>**correlação cruzada 2D · detecção de bordas · kernels aprendidos · im2col · campos receptivos**

<!--en:1d94295a-->
::: {.slide title="Detectando Bordas Locais em uma Imagem"}

<!--en:687ed302-->
[Motivação e Modelo Mental Central]{.kicker}

<!--en:05fceed0-->
- **Imagem de teste sintética de $6 \times 8$:** colunas externas brancas (`1`) cercando uma faixa vertical preta de 4 colunas (`0`).

<!--en:71e700b3-->
- **Diferença finita horizontal:** varrer $\mathbf{K} = [1, -1]$ calcula $[\mathbf{X}]_{i,j} - [\mathbf{X}]_{i,j+1}$, disparando `+1` nas bordas branco-preto e `-1` nas bordas preto-branco.

<!--en:957dc033-->
- **Aprendizado vs. projeto manual:** CNNs profundas descobrem milhares desses kernels automaticamente por descida de gradiente.

<!--en:cb1045e1-->
::: {.slide title="A Operação de Correlação Cruzada 2D"}

<!--en:17bcece5-->
[Produtos Internos em Janela Deslizante]{.kicker}

<!--en:8d45aae8-->
Dadas uma matriz de entrada $\mathbf{X}$ de $n_\textrm{h} \times n_\textrm{w}$ e um kernel $\mathbf{K}$ de $k_\textrm{h} \times k_\textrm{w}$, a correlação cruzada 2D $\mathbf{Y} = \mathbf{X} \star \mathbf{K}$ posiciona o canto superior esquerdo da janela em $(i, j)$ e soma os produtos elemento a elemento:

<!--en:e484380c-->
- **Âncora superior esquerda:** índices baseados em zero $a, b \ge 0$ coincidem com a indexação de arrays em código e tratam de forma limpa kernels de tamanho par (como $2 \times 2$ ou $1 \times 2$).

<!--en:137c0980-->
- **Saída sombreada superior esquerda $(0,0)$:**
  $0\cdot 0 + 1\cdot 1 + 3\cdot 2 + 4\cdot 3 = 19$.

<!--en:575c4aea-->
::: {.slide title="Posições Válidas da Janela e Forma Espacial de Saída"}

<!--en:7eda4531-->
[Por Que Convoluções sem Preenchimento Encolhem a Grade]{.kicker}

<!--en:891243ae-->
- **Posicionamentos válidos da janela:** uma janela de $k_\textrm{h} \times k_\textrm{w}$ cabe dentro de uma grade de $n_\textrm{h} \times n_\textrm{w}$ em $n - k + 1$ posições por eixo.

<!--en:55cc8c32-->
- **Exemplos de forma:** $3 \times 3 \star 2 \times 2 \to 2 \times 2$ ($19, 25, 37, 43$); $28 \times 28 \star 5 \times 5 \to 24 \times 24$.

<!--en:1e3463da-->
::: {.slide title="Implementando a Correlação Cruzada 2D em Código"}

<!--en:07566992-->
[Implementação Direta com Laços Aninhados]{.kicker}

<!--en:202aa5d3-->
A função `corr2d` aloca o tensor de saída de $(n_\textrm{h} - k_\textrm{h} + 1) \times (n_\textrm{w} - k_\textrm{w} + 1)$ e calcula cada elemento como a soma de `X[i:i+h, j:j+w] * K`:

<!--en:bef130ba-->
Cada iteração fatia uma subjanela de $k_\textrm{h} \times k_\textrm{w}$ de `X`, multiplica elemento a elemento por `K` e reduz via `sum`.

<!--en:4ee9f6b1-->
::: {.slide title="Verificando corr2d e a Equivalência do Kernel Espelhado"}

<!--en:2b0be423-->
[Correlação Cruzada vs. Convolução Matemática]{.kicker}

<!--en:74b9b745-->
- **Kernel $\mathbf{K}'$ rotacionado em 180°:** aplicar correlação cruzada com $\mathbf{K}$ equivale a convoluir com $[\mathbf{K}']_{a,b} = [\mathbf{K}]_{-a,-b}$.

<!--en:5c8af7cd-->
- **Classe aprendida idêntica:** os frameworks calculam correlação cruzada e a chamam de convolução.

<!--en:a69e29b5-->
::: {.slide title="Construindo um Módulo de Camada Convolucional 2D"}

<!--en:55763603-->
[Pesos Aprendíveis do Kernel Mais Viés Escalar]{.kicker}

<!--en:5b8bad24-->
Uma camada convolucional encapsula `corr2d` com um parâmetro aprendível de pesos de $k_\textrm{h} \times k_\textrm{w}$ (inicializado a partir de $\mathcal{N}(0, 0.01^2)$) e um viés escalar (inicializado com $0$):

<!--en:c16d97d6-->
::: {.slide title="Independência de Resolução das Camadas Convolucionais"}

<!--en:a7d1e48f-->
[Parâmetros Fixos para Tamanhos Arbitrários de Entrada]{.kicker}

<!--en:53a2bce7-->
- **Desacoplada de $H \times W$:** exatamente os mesmos 5 parâmetros (kernel de $2 \times 2$ + 1 viés) processam entradas de $3 \times 3$, $6 \times 8$ ou de megapixels sem remodelar os pesos.

<!--en:017fec24-->
::: {.slide title="Construindo uma Imagem Sintética de Bordas Verticais"}

<!--en:896e641c-->
[Um Padrão Binário de Teste 6×8]{.kicker}

<!--en:0a4b456b-->
Construímos a imagem de teste `X` de $6 \times 8$ com uns nas bordas esquerda e direita e zeros nas quatro colunas centrais (`X[:, 2:6] = 0`):

<!--en:dfc7e3e3-->
- **Colunas constantes por trechos:** a intensidade é constante (`1` ou `0`) dentro das colunas $0\text{--}1$, $2\text{--}5$ e $6\text{--}7$, saltando apenas entre as colunas $1 \to 2$ e $5 \to 6$.

<!--en:3ce31cbe-->
::: {.slide title="Aplicando o Kernel de Diferença Finita Horizontal"}

<!--en:b37a1029-->
[Detectando Bordas Verticais com K = [1, -1]]{.kicker}

<!--en:9be85019-->
Aplicar correlação cruzada a `X` com o kernel $\mathbf{K} = \begin{bmatrix} 1 & -1 \end{bmatrix}$ de $1 \times 2$ calcula $[\mathbf{Y}]_{i,j} = [\mathbf{X}]_{i,j} - [\mathbf{X}]_{i,j+1}$ em cada par horizontal:

<!--en:f649cfae-->
- **Mapa de bordas com sinal:** a coluna 1 dispara `+1` (transição branco-preto), a coluna 5 dispara `-1` (transição preto-branco) e todas as colunas internas constantes resultam em `0`.

<!--en:e6d155be-->
::: {.slide title="Seletividade de Orientação dos Kernels de Borda"}

<!--en:b525cde4-->
[Por Que um Único Kernel Não Detecta Todas as Orientações]{.kicker}

<!--en:38159de6-->
- **Cego a bordas horizontais:** transpor `X` (`X.T`) torna idênticos os vizinhos horizontais, de modo que $[1, -1]$ produz apenas zeros.

<!--en:f0f30f76-->
- **Bancos de filtros (§{sec_channels}):** camadas de visão aprendem canais paralelos para orientações horizontais, verticais e diagonais.

<!--en:b755e31b-->
::: {.slide title="Aprendendo um Detector de Bordas via Descida de Gradiente"}

<!--en:86bbeea7-->
[Supervisionando uma Camada Convolucional Nativa em (X, Y)]{.kicker}

<!--en:a569780c-->
- **Tensores 4D do framework:** remodele `X` e `Y` em tensores 4D (um exemplo, um canal) e minimize $\mathcal{L} = \|\hat{\mathbf{Y}} - \mathbf{Y}\|_2^2$ com $\eta = 0.03$.

<!--en:2489ce6e-->
::: {.slide title="Inspecionando os Pesos Aprendidos do Kernel"}

<!--en:e49eaf11-->
[Por Que a Perda Inicial É 12 e o Kernel Converge para [1, -1]]{.kicker}

<!--en:9cd1c645-->
- **Por que a perda começa em $12.0$:** pesos próximos de zero preveem $\hat{Y} \approx 0$, errando os doze pixels de borda $\pm 1$ em `Y` ($12 \times 1^2 = 12$).

<!--en:04d69b68-->
- **Convergência em 10 passos:** a descida de gradiente recupera $[0.99, -0.99]$ automaticamente a partir dos dados.

<!--en:3ba929d2-->
::: {.slide title="Execução Rápida: Convolução via Multiplicação de Matrizes"}

<!--en:1711f812-->
[A Transformação im2col (Imagem para Colunas)]{.kicker}

<!--en:a040f3d7-->
- **GEMM densa única:** achate cada janela de $k_\textrm{h} \times k_\textrm{w}$ em uma linha de `patches` $\in \mathbb{R}^{(h_\textrm{o} w_\textrm{o}) \times (k_\textrm{h} k_\textrm{w})}$ e multiplique por $\textrm{vec}(\mathbf{K})$.

<!--en:1fb18ec4-->
- **Contrapartida:** velocidade máxima nos Tensor Cores da GPU ao custo de duplicação de $k_\textrm{h} k_\textrm{w}\times$ na memória temporária de patches.

<!--en:0d757cf6-->
::: {.slide title="Visão Dual: Desenrolando o Kernel em uma Matriz em Banda"}

<!--en:7f0defaa-->
[Multiplicação por Matriz de Pesos de Toeplitz]{.kicker}

<!--en:5898ba57-->
Em vez de desdobrar a imagem de entrada em patches duplicados, podemos desenrolar o *kernel* em uma matriz em banda esparsa $\mathbf{W}$ que multiplica o vetor de entrada achatado $\textrm{vec}(\mathbf{X})$:

<!--en:dae51741-->
- **Forma matriz–vetor:** $\textrm{vec}(\mathbf{Y}) = \mathbf{W}\,\textrm{vec}(\mathbf{X})$, em que $\mathbf{W}$ tem $(n_\textrm{h}-k_\textrm{h}+1)(n_\textrm{w}-k_\textrm{w}+1)$ linhas e $n_\textrm{h} n_\textrm{w}$ colunas.

<!--en:f0e86ee3-->
- **Conexão com a §{sec_why-conv} e a retropropagação:** cada linha de $\mathbf{W}$ contém os mesmos $k_\textrm{h} k_\textrm{w}$ elementos do kernel deslocados ao longo das colunas (painel c), tornando a passagem reversa em relação a $\mathbf{X}$ simplesmente a multiplicação por $\mathbf{W}^\top$ (uma convolução transposta).

<!--en:af8cf19a-->
::: {.slide title="Mapas de Características e Campos Receptivos ao Longo da Profundidade"}

<!--en:4eb965f3-->
[Crescimento Linear do Campo Receptivo em Camadas Empilhadas]{.kicker}

<!--en:5599a6e9-->
O **campo receptivo** de uma unidade é a região da imagem de entrada original cujos pixels podem influenciar a ativação dessa unidade durante a propagação direta:

<!--en:eba74f75-->
- **Camada única ($L=1$):** um kernel de $k_1 \times k_1$ vê um patch de entrada de $k_1 \times k_1$.

<!--en:01c175bf-->
- **Empilhando $L$ camadas com stride 1:** a camada $i$ com tamanho de kernel $k_i$ alcança $k_i - 1$ pixels além em cada eixo do que um único elemento da camada $i-1$:
  $$r = 1 + \sum_{i=1}^{L} (k_i - 1)$$

<!--en:2bde5822-->
- **$L$ camadas empilhadas de $3 \times 3$:** cada camada adiciona $3 - 1 = 2$ pixels, resultando em comprimento lateral $r = 2L + 1$ ($3 \to 5 \to 7$).

<!--en:cbb9e97a-->
::: {.slide title="Por Que Pilhas Profundas de Kernels 3×3 Superam um Kernel Grande"}

<!--en:95e46e70-->
[Eficiência de Parâmetros e Expressividade Não Linear]{.kicker}

<!--en:bd1d7cc0-->
- **Campo receptivo equivalente de $7 \times 7$:** três camadas empilhadas de $3 \times 3$ ($r = 1 + 2 + 2 + 2 = 7$) enxergam exatamente o mesmo patch de $7 \times 7$ que uma única camada de $7 \times 7$.

<!--en:755ac11a-->
- **45% menos parâmetros:** $3 \times 9 c^2 = 27 c^2$ pesos em vez de $49 c^2$ ao longo de $c$ canais.

<!--en:e3aa1086-->
- **Expressividade mais rica:** compõe **3 ativações não lineares** em vez de 1 (a regra central de projeto da VGG na §{sec_blocks}).

<!--en:9ec83bf6-->
::: {.slide title="Campos Receptivos Teóricos vs. Efetivos"}

<!--en:72a52c3b-->
[Decaimento Gaussiano da Sensibilidade a Partir do Centro]{.kicker}

<!--en:33bb377d-->
- **Campo receptivo teórico ($r = 2L+1$):** caixa delimitadora de todos os pixels com *pelo menos um* caminho até a unidade de saída.

<!--en:293436eb-->
- **Teorema central do limite:** pixels centrais conectam-se por um número exponencial de caminhos, enquanto pixels de canto conectam-se por apenas **1 caminho**.

<!--en:f47d181e-->
- **Campo receptivo efetivo (Luo et al., 2016):** a magnitude do gradiente de entrada $\partial y / \partial \mathbf{X}$ decai segundo uma curva gaussiana em sino com desvio padrão $\sigma \propto \sqrt{L}$.

<!--en:fac792d0-->
::: {.slide title="Teste de Conceitos: Correlação Cruzada e Campos Receptivos"}

<!--en:26a317d8-->
[Teste de Conceitos]{.kicker}

<!--en:8fe554e5-->
Teste sua compreensão sobre formas de saída, `im2col` e aritmética de campos receptivos:

<!--en:281c7c78-->
1. **Dimensões da matriz im2col:** você aplica um kernel de canal único de $3 \times 3$ sem preenchimento a uma imagem de $10 \times 10$ via `im2col`. Qual é a forma espacial de saída e quais são as dimensões exatas da matriz `patches` e do vetor achatado do kernel?

<!--en:16976d18-->
2. **Profundidade para cobrir o Fashion-MNIST:** com stride 1, quantas camadas empilhadas de $3 \times 3$ são necessárias para que o campo receptivo teórico de uma única unidade cubra toda uma imagem de $28 \times 28$? E quantas com camadas de $5 \times 5$?

<!--en:ab2e0d6a-->
3. **Mudança na borda da perda:** em nosso experimento de aprendizado de bordas verticais de $6 \times 8$, por que a perda começou em $\approx 12$, e qual seria a perda inicial se a faixa preta se estendesse até a borda direita (`X[:, 2:8] = 0`)?

<!--en:250d6877-->
**Respostas:**
(1) A forma de saída é $(10-3+1) \times (10-3+1) = 8 \times 8$ ($64$ saídas). A matriz `patches` tem forma $(64, 9)$ e multiplica o vetor de kernel de $(9, 1)$.
(2) Para $3 \times 3$: $2L + 1 \ge 28 \implies L = 14$ camadas. Para $5 \times 5$: $4L + 1 \ge 28 \implies L = 7$ camadas.
(3) Cada uma das 6 linhas tinha duas bordas $\pm 1$ ($6 \times 2 \times 1^2 = 12$). Estender a faixa preta até a borda direita elimina a borda preto-branco à direita, deixando uma borda por linha e reduzindo a perda inicial pela metade, para $\approx 6$.

<!--en:ba43a2dd-->
::: {.slide title="Resumo e Principais Conclusões"}

<!--en:ce12e85f-->
[Síntese da Seção]{.kicker}

<!--en:ebc1b04f-->
- **Correlação cruzada 2D e aprendizado de bordas:** desliza $\mathbf{K}$ pelas janelas válidas ($(n_\textrm{h}-k_\textrm{h}+1)\times(n_\textrm{w}-k_\textrm{w}+1)$); a descida de gradiente aprende $[1, -1]$ em 10 passos.

<!--en:09efe4f0-->
- **Multiplicação matricial im2col:** troca duplicação de patches de $k_\textrm{h} k_\textrm{w}\times$ por vazão máxima de GEMM na GPU.

<!--en:3af8acd0-->
- **Campos receptivos empilhados:** $r = 1 + \sum (k_i - 1) = 2L+1$ para pilhas de $3 \times 3$, com sensibilidade gaussiana concentrada no centro.
