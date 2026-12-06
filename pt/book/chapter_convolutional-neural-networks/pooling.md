<!--en:b363e5df-->
# Pooling

<!--en:310052b4-->
Camadas convolucionais respondem a perguntas locais (se há uma borda no pixel $(i, j)$), ao passo que um classificador precisa responder a uma pergunta global sobre toda a imagem. Passar de mapas locais de características para uma predição global exige tanto amplo alcance espacial (:numref:`subsec_stride_rf`) quanto robustez a pequenos deslocamentos espaciais, para que uma vibração de um pixel na câmera não altere a predição.

<!--en:35e7fd65-->
Uma *camada de pooling* atende a ambos os objetivos sem adicionar parâmetros aprendíveis: ela desliza uma janela sobre cada canal de forma independente e resume cada patch por seu *máximo* ou por sua *média*. Como o máximo sobre um pequeno bloco permanece inalterado enquanto o pico de resposta continuar dentro daquele bloco, o pooling local oferece *tolerância* a pequenos deslocamentos, enquanto o *pooling global* sobre todo o mapa de características condensa as coordenadas espaciais em um único vetor por canal.

<!--en:70a2ce9e-->
## Pooling Máximo e Pooling Médio

<!--en:96f50ea3-->
Assim como uma camada convolucional, um operador de pooling desliza uma janela de forma fixa (a *janela de pooling*) sobre sua entrada e calcula uma única saída escalar em cada posição. Ao contrário de uma convolução, porém, uma camada de pooling não possui pesos aprendíveis no kernel: ela aplica uma redução determinística fixa aos elementos dentro da janela. O *pooling máximo* (*max-pooling*, abreviadamente) retorna o maior elemento na janela, enquanto o *pooling médio* retorna sua média aritmética.

<!--en:aacb14ad-->
![Pooling máximo com forma de janela de pooling de $2\times 2$. As partes sombreadas representam o primeiro elemento de saída, bem como os elementos do tensor de entrada usados no cálculo: $\max(0, 1, 3, 4)=4$.](../img/pooling.svg)

<!--en:e1debe05-->
Na :numref:`fig_pooling`, uma janela de $2\times2$ desliza sobre uma entrada de $3\times3$ com stride 1, movendo-se da esquerda para a direita e de cima para baixo. Como a janela cabe em duas posições ao longo de cada eixo, a saída tem forma $2\times2$, com elementos dados pelo máximo de cada janela:

<!--en:0b6c9c44-->
Observe que cinco dos nove elementos de entrada (0, 1, 2, 3 e 6) nunca são o máximo de janela alguma. Perturbá-los levemente mantém a saída completamente inalterada, pois o pooling máximo depende apenas do elemento vencedor em cada janela. A mesma construção por janela deslizante generaliza-se imediatamente para qualquer janela de pooling de $k_\textrm{h} \times k_\textrm{w}$.

<!--en:a0a332c0-->
Abaixo implementamos a propagação direta para o pooling bidimensional em `pool2d`. Seu laço aninhado espelha `corr2d` da :numref:`sec_conv_layer`, substituindo o produto interno ponderado por `max` ou `mean`. Incluímos também um argumento `stride` para examinarmos a redução de resolução a seguir.

<!--en:1969ade8-->
Testar `pool2d` no tensor de $3\times3$ da :numref:`fig_pooling` confirma que o pooling máximo produz 4, 5, 7 e 8.

<!--en:37f39316-->
Alternar para o pooling médio sobre a mesma entrada retorna as quatro médias das janelas: 2, 3, 5 e 6.

<!--en:058c2abb-->
## Tolerância a Pequenos Deslocamentos

<!--en:f35d56eb-->
Quanto deslocamento espacial o pooling realmente consegue absorver? Testemos o cenário mais simples possível. Uma camada de pooling de $2\times2$ com stride 2 particiona sua entrada em blocos sem sobreposição de $2\times2$ e resume cada bloco por um único valor. Imagine um mapa de características de $4\times4$ contendo uma única resposta não nula igual a 1 (como um detector de bordas disparando em uma borda isolada), e deslize essa resposta um pixel por vez ao longo da linha 1. Abaixo comparamos as saídas de pooling máximo e de pooling médio ao longo de três posições consecutivas de coluna.

<!--en:09dd1ba4-->
Deslocar a resposta da coluna 0 para a coluna 1 mantém ambas as saídas de pooling completamente inalteradas porque as duas posições caem dentro do mesmo bloco de $2\times2$. Deslocá-la mais um pixel até a coluna 2 cruza a fronteira do bloco, fazendo a resposta do pooling saltar para a célula adjacente de saída. Assim, um deslocamento horizontal de um pixel é absorvido sempre que a resposta permanece dentro de seu bloco (metade de todas as colunas iniciais) e desloca a saída em uma posição caso contrário. O pooling local torna, portanto, uma representação *tolerante* a certos pequenos deslocamentos, e não estritamente invariante a eles. A :numref:`fig_pooling_shift` ilustra as saídas de pooling máximo ao longo de todas as quatro posições de coluna.

<!--en:2d8be369-->
![Uma única resposta movida pelas quatro colunas de um mapa de características de $4\times4$ (topo), seu mapa com pooling máximo de $2\times2$ e stride 2 (meio) e seu máximo global (base). Linhas grossas demarcam os blocos de pooling. A resposta agregada permanece no lugar enquanto o sinal continua dentro de seu bloco e salta quando cruza para o bloco seguinte; o máximo global nunca se move.](../img/pooling-shift.svg)

<!--en:40e6884e-->
Observe também como o pooling máximo e o pooling médio resumem o bloco de formas diferentes. O pooling máximo preserva toda a intensidade da ativação (1) em qualquer ponto dentro do bloco, perguntando efetivamente se a característica aparece em algum lugar daquela vizinhança. O pooling médio produz 0.25 porque a característica ocupa apenas uma das quatro células, medindo a cobertura espacial da característica e diluindo uma resposta isolada forte com seus vizinhos nulos.

<!--en:7df4381e-->
A subamostragem com stride 2 também introduz um risco sutil de processamento de sinais sempre que uma característica cruza uma fronteira de amostragem. No caso extremo, tomar uma amostra a cada duas de um sinal alternado de alta frequência $1, 0, 1, 0, \ldots$ produz apenas uns ou apenas zeros dependendo de um deslocamento de um único pixel. Essa distorção, que ocorre sempre que um sinal varia mais rápido do que a taxa de amostragem consegue resolver, é chamada de *aliasing*, e afeta todo redutor de resolução com stride 2, seja por pooling ou convolucional. Aplicar um pequeno filtro de suavização antes da subamostragem atenua o aliasing :cite:`zhang2019making`, técnica explorada nos exercícios abaixo.

<!--en:42aa14cd-->
Historicamente, a tolerância a deslocamentos foi a principal motivação por trás do pooling. O Neocognitron de Fukushima :cite:`Fukushima.1980` pareava cada camada de células detectoras de características com células do tipo pooling que disparavam sempre que uma característica aparecia em qualquer ponto de uma vizinhança local. Uma versão inicial do pooling máximo surgiu no reconhecimento de fala :cite:`Yamaguchi.Sakamoto.Akabane.ea.1990`, e o pooling máximo foi posteriormente proposto na neurociência computacional como modelo de agregação hierárquica de evidências no córtex visual :cite:`Riesenhuber.Poggio.1999`.

<!--en:0c7ed5da-->
## Pooling Global

<!--en:81a09bc1-->
E quanto à invariância completa à translação que desejávamos na :numref:`sec_why-conv` ao perguntar se Waldo aparece *em algum lugar* de uma imagem? Como acabamos de ver, uma pequena janela fixa não consegue garanti-la. Expandir a janela de pooling para cobrir *toda* a extensão espacial de cada mapa de características consegue: o máximo ou a média sobre todas as posições espaciais produz exatamente o mesmo escalar independentemente de onde esteja a resposta (linha inferior da :numref:`fig_pooling_shift`). Essa operação é chamada de *pooling global* e reduz cada canal a um único número.

<!--en:b33d7dbc-->
Dentro de uma CNN completa, porém, o pooling global fica sobre camadas convolucionais preenchidas com zeros, que só são estritamente equivariantes a deslocamentos longe das bordas da imagem (:numref:`sec_why-conv`). Como vimos na :numref:`subsec_padding_values`, um pixel interno participa de todas as nove janelas de um kernel de $3 \times 3$, enquanto um pixel de borda participa de apenas seis (e um pixel de canto, de quatro); assim, embora o máximo global sobre uma resposta isolada permaneça constante entre colunas, a média global cai quando uma característica se move para a borda preenchida. Pilhas convolucionais com stride 1 que terminam em pooling global são, portanto, estritamente invariantes a deslocamentos que mantêm o conteúdo relevante longe das fronteiras, e aproximadamente invariantes nos demais casos. Camadas com stride enfraquecem essa garantia: devido ao aliasing visto acima, a invariância passa então a ser exata apenas para deslocamentos múltiplos do produto dos strides.

<!--en:89e11729-->
Nas arquiteturas modernas do :numref:`chap_modern_cnn`, os dois papéis do pooling são frequentemente separados. A redução espacial intermediária de resolução costuma ficar a cargo de convoluções com stride 2, que aprendem como ponderar cada janela em vez de se comprometerem com um máximo ou uma média fixos, enquanto a rede termina em *pooling médio global* :cite:`Lin.Chen.Yan.2013` antes do classificador linear final. A LeNet, arquitetura clássica que construímos na próxima seção, antecede ambas as convenções.

<!--en:c93fd141-->
## Preenchimento e Stride

<!--en:033a3b60-->
Como o pooling desliza uma janela sobre grades espaciais exatamente da mesma maneira que a convolução, os frameworks de aprendizado profundo parametrizam camadas de pooling com os mesmos argumentos de forma de janela, preenchimento e stride, e a forma de saída obedece à mesmíssima fórmula da :numref:`sec_padding`: preencher $p$ pixels em cada lado de um eixo de comprimento $n$ com tamanho de janela $k$ e stride $s$ produz $\lfloor(n+2p-k)/s\rfloor+1$ saídas ao longo daquele eixo. A única diferença sutil está em qual *valor* preenche a borda adicionada. Para demonstrar esses comportamentos com camadas nativas de pooling, construímos primeiro um tensor quadridimensional contendo um único mapa de características de $4\times4$ com elementos de 0 a 15.

<!--en:7f76be93-->
Como o pooling costuma ser usado para resumir regiões sem sobreposição, a maioria dos frameworks define por padrão o stride igual ao tamanho da janela de pooling, de modo que as janelas ladrilham a entrada sem sobreposição. Em nossa entrada de $4\times4$, uma janela de $3\times3$ com stride 3 cabe apenas uma vez, retornando o máximo do bloco superior esquerdo de $3\times3$ (10). Como o pooling não possui pesos aprendíveis, a camada não requer inicialização de parâmetros.

<!--en:0a4a16a1-->
A função `nnx.max_pool`, contudo, usa stride 1 por padrão; por isso passamos `strides` explicitamente.

<!--en:adf5335d-->
Podemos sobrescrever esses padrões sempre que quisermos janelas sobrepostas ou preenchimento explícito. Definir preenchimento igual a 1 e stride igual a 2 produz uma saída de tamanho $\lfloor(4+2-3)/2\rfloor+1 = 2$ tanto na altura quanto na largura.

<!--en:0bb2fdd0-->
Que valor deve ocupar a borda preenchida de uma camada de pooling? Em uma convolução, zero é o elemento neutro natural porque multiplicar por zero não contribui em nada para uma soma ponderada. Para o pooling máximo, porém, o elemento neutro é $-\infty$: células preenchidas jamais podem superar uma ativação real, garantindo que cada saída seja igual ao máximo sobre os elementos reais de entrada dentro de sua janela. Em nosso exemplo acima, as janelas cobrem as linhas e colunas reais $\{0, 1\}$ e $\{1, 2, 3\}$, produzindo 5, 7, 13 e 15. Preencher com $-\infty$ também preserva a equivariância a deslocamentos em *valor*: somar uma constante a todos os elementos de entrada desloca todas as saídas do pooling exatamente pela mesma constante. Podemos verificar isso em `X - 16`, cujos elementos são todos estritamente negativos.

<!--en:728b7c1d-->
Cada saída diminui exatamente em 16, como esperado. Se a camada tivesse preenchido com zeros, as três janelas que tocam a borda teriam retornado 0, corrompendo o resultado simplesmente porque 0 é maior do que todas as entradas negativas.

<!--en:c490c62c-->
O pooling médio não possui constante neutra análoga. Incluir zeros de preenchimento no denominador enviesa as médias de borda em direção a 0; a alternativa mais limpa é dividir apenas pela contagem de elementos reais de entrada que caem dentro de cada janela.

<!--en:4a3217eb-->
Aqui o pooling médio contabiliza os zeros de preenchimento por padrão (`count_include_pad=True`); `count_include_pad=False` calcula a média apenas sobre os elementos reais.

<!--en:70d6b165-->
`tf.keras.layers.AvgPool2D` com `padding='same'` calcula a média apenas sobre os elementos reais sob cada janela.

<!--en:ec7f4e81-->
## Múltiplos Canais

<!--en:f45817df-->
Enquanto uma camada convolucional mistura informações ao longo de todos os canais de entrada somando sobre eles (:numref:`sec_channels`), uma camada de pooling opera de forma independente em cada canal. Consequentemente, a saída tem sempre exatamente o mesmo número de canais que a entrada. Para verificar esse comportamento, concatenamos `X` e `X + 1` ao longo do eixo de canais para criar um tensor de dois canais.

<!--en:179c9726-->
Aplicar nossa operação anterior de pooling (preenchimento 1, stride 2) produz dois canais de saída: o primeiro reproduz 5, 7, 13 e 15, enquanto o segundo retorna os mesmos valores acrescidos de 1.

<!--en:1fddc623-->
O resultado está na disposição com canais por último, de modo que os dois canais aparecem lado a lado no último eixo.

<!--en:ef68dcb8-->
Como o pooling não possui pesos aprendíveis, ele não descobre padrões por conta própria; pode apenas resumir as características detectadas pelas camadas convolucionais precedentes. Com convoluções, preenchimento, stride, dilatação, mapas de características multicanal e pooling em mãos, dispomos agora de todos os blocos construtivos necessários para montar e treinar uma rede neural convolucional completa e compará-la diretamente aos nossos MLPs anteriores.

<!--en:30ac03ff-->
## Resumo

<!--en:dd1d2041-->
Camadas de pooling resumem cada janela espacial de um mapa de características de entrada por seu máximo ou sua média. Elas introduzem zero parâmetros aprendíveis, processam cada canal de forma independente e seguem exatamente as mesmas regras de forma de saída para preenchimento e stride que as convoluções; o pooling máximo preenche as bordas com $-\infty$ para que posições preenchidas nunca afetem o máximo. Uma camada de pooling de $2\times2$ com stride 2 reduz pela metade a resolução espacial ao longo de cada eixo e absorve pequenos deslocamentos que permanecem dentro de um bloco, mas ainda salta quando uma resposta cruza a fronteira de um bloco. O pooling máximo preserva o pico de ativação em uma vizinhança, ao passo que o pooling médio dilui picos isolados ao longo da janela. Por fim, o pooling global reduz cada mapa de características inteiro a um único escalar. Sobre camadas com stride 1, isso confere invariância total à translação para padrões internos (e invariância aproximada perto de bordas preenchidas); com camadas com stride, a invariância é exata apenas para deslocamentos múltiplos do produto dos strides.

<!--en:2294243a-->
## Exercícios

<!--en:2a8148cd-->
1. **Alternativas de pooling.**
    1. Precisamos de uma camada separada de pooling mínimo, ou ele pode ser expresso por meio de uma operação já vista nesta seção?
    1. O *pooling softmax* com temperatura $\tau > 0$ substitui os elementos da janela $x_1, \ldots, x_m$ por sua média ponderada via softmax
       $$\sum_{i=1}^m x_i \frac{\exp(x_i / \tau)}{\sum_{j=1}^m \exp(x_j / \tau)}.$$
       Encontre seus limites quando $\tau \to 0$ e quando $\tau \to \infty$. Cite um custo que o pooling softmax acrescenta em relação ao pooling máximo.

<!--en:726decd1-->
2. **Aliasing e blur-pool.** A redução ingênua de resolução com stride 2 mantém um elemento a cada dois de sua entrada. Meça a frequência em ciclos por amostra de entrada, de modo que os sinais unidimensionais $(1, 0, 1, 0, 1, 0)$ e $(0, 1, 0, 1, 0, 1)$ tenham ambos frequência $\tfrac{1}{2}$.
    1. Aplique a redução ingênua de resolução com stride 2 a ambos os sinais, que diferem por um deslocamento de uma posição, e compare as duas saídas. Por que esse comportamento é chamado de *aliasing*?
    1. Quais frequências de entrada um subamostrador com stride 2 consegue representar fielmente?
    1. O blur-pool :cite:`zhang2019making` combate o aliasing aplicando um pequeno filtro de média antes da subamostragem. Calcule o que o blur-pool com um filtro em caixa de dois pesos $(\tfrac{1}{2}, \tfrac{1}{2})$ produz sobre os dois sinais acima. Com qual operação de pooling desta seção ele coincide?

<!--en:786ccf6e-->
3. [code] **Passagem reversa do pooling máximo.** Deduza o gradiente do pooling máximo bidimensional em relação à sua entrada, para uma janela de $k_\textrm{h} \times k_\textrm{w}$ e stride igual ao tamanho da janela, e implemente-o sem diferenciação automática. Verifique-o contra o gradiente calculado pela diferenciação automática através da operação nativa de pooling máximo desta seção em um pequeno tensor aleatório, com erro relativo inferior a $10^{-4}$.

    *Adaptado de Stanford CS231n, [Assignment 2](https://cs231n.github.io/assignments2024/assignment2/), ConvolutionalNetworks, passagem reversa ingênua de max-pooling.*

<!--en:aa5dc1e5-->
4. **Pooling máximo via ReLU.** ● Uma convolução é linear, portanto não consegue calcular um máximo por si só.
    1. Expresse $\max(a, b)$ usando apenas operações afins e $\textrm{ReLU}(x) = \max(0, x)$.
    1. Use isso para implementar o pooling máximo como uma pilha de convoluções e camadas ReLU.
    1. Conte os canais por camada e as camadas ReLU que sua construção utiliza para uma janela de $2 \times 2$ e para uma janela de $3 \times 3$. Como o número de camadas ReLU cresce com o número de elementos na janela?

<!--en:ca3b0d45-->
[Discussões](https://d2l.discourse.group/t/71)

<!--en:a34e1b18-->
[Discussões](https://d2l.discourse.group/t/72)

<!--en:886c76c6-->
[Discussões](https://d2l.discourse.group/t/274)

<!--en:427755e2-->
[Discussões](https://d2l.discourse.group/t/17999)

<!--en:a8baa677-->
Camadas de Pooling<br>**pooling máximo e médio · tolerância local a deslocamentos · aliasing · pooling global · preenchimento com −∞**

<!--en:a65bc89b-->
::: {.slide title="Por Que Mapas de Características Equivariantes Precisam de Agregação Espacial"}

<!--en:3c60aaa5-->
[Motivação e o Problema da Sensibilidade a Deslocamentos]{.kicker}

<!--en:e1508917-->
- **A equivariância é sensível ao pixel:** deslocar uma imagem de entrada em 1 pixel desloca cada ativação de borda em cada mapa de características em 1 pixel.

<!--en:b71ac0b2-->
- **Tolerância e redução de resolução:** classificadores precisam de estabilidade local a deslocamentos e de redução espacial progressiva.

<!--en:222e735f-->
- **Pooling sem parâmetros:** resume cada patch de $k \times k$ por canal pelo seu **máximo** ou pela sua **média** ($0$ pesos aprendíveis).

<!--en:471a5a3b-->
::: {.slide title="Pooling Máximo e Pooling Médio"}

<!--en:9a9125e4-->
[Reduções Determinísticas em Janela Deslizante]{.kicker}

<!--en:9387a0db-->
Uma janela de pooling de $k_\textrm{h} \times k_\textrm{w}$ desliza pela grade de entrada exatamente como `corr2d`, mas aplica uma redução fixa (`max` ou `mean`) em vez de um produto interno ponderado:

<!--en:97bd32d4-->
- **Pooling máximo de $2 \times 2$ ($s=1$) em entrada de $3 \times 3$:**
  $\max(0,1,3,4) = 4$, $\max(1,2,4,5) = 5$, $\max(3,4,6,7) = 7$, $\max(4,5,7,8) = 8$.

<!--en:cc6074fe-->
- **Roteamento de gradientes na retropropagação:** o pooling máximo encaminha 100% do gradiente recebido ao único elemento vencedor em cada janela; o pooling médio o divide igualmente ($1 / (k_\textrm{h} k_\textrm{w})$).

<!--en:2869a7aa-->
::: {.slide title="Implementando o Pooling 2D do Zero"}

<!--en:819c2547-->
[Substituindo o Produto Interno do Kernel por Máximo ou Média]{.kicker}

<!--en:cffee92f-->
A função `pool2d` espelha `corr2d`, avançando o canto superior esquerdo por `stride` e reduzindo cada janela de $k_\textrm{h} \times k_\textrm{w}$ com `.max()` ou `.mean()`:

<!--en:ef77fef7-->
::: {.slide title="Comparando as Saídas de Pooling Máximo vs. Pooling Médio"}

<!--en:44bb56d5-->
[Preservação do Pico de Ativação vs. Média Espacial]{.kicker}

<!--en:6861c156-->
::: {.slide title="Testando a Tolerância a Deslocamentos em um Impulso Móvel"}

<!--en:97844879-->
[Como um Pooling 2×2 com Stride 2 Responde a Deslocamentos de 1 Pixel]{.kicker}

<!--en:dc8e9cf4-->
- **Absorção dentro do bloco ($j=0 \to 1$):** a saída permanece $100\%$ inalterada.

<!--en:91f16320-->
- **Salto entre fronteiras ($j=1 \to 2$):** o pico entra no bloco de $2 \times 2$ à direita.

<!--en:3f1cb0f0-->
::: {.slide title="Tolerância Local a Deslocamentos vs. Invariância Global"}

<!--en:8531bc94-->
[Por Que o Pooling Local Absorve Metade dos Deslocamentos de 1 Pixel]{.kicker}

<!--en:f5e5c8dc-->
Acompanhar o impulso pelas quatro colunas da grade de $4 \times 4$ contrasta o pooling local de $2 \times 2$ com stride 2 (meio) com o pooling global sobre toda a grade (base):

<!--en:bb265c92-->
- **Pooling local ($k \times k$, stride $k$):** absorve um deslocamento horizontal de 1 pixel sempre que o pico não está na coluna mais à direita de seu bloco — uma fração $(k - 1)/k$ das colunas iniciais ($50\%$ para $k = 2$, $67\%$ para $k = 3$).

<!--en:2aaeb04a-->
- **Intensidade do sinal no máximo vs. na média:** o pooling máximo preserva toda a amplitude do impulso ($1.0$) em qualquer ponto do bloco (*“A característica ocorreu?”*), enquanto o pooling médio dilui uma resposta isolada por $1/k^2 = 0.25$ (*“Que fração do bloco ela cobriu?”*).

<!--en:e0e8ce9f-->
::: {.slide title="Armadilha de Processamento de Sinais: Subamostragem e Aliasing"}

<!--en:59b20ed5-->
[Por Que a Redução de Resolução com Stride 2 Pode Inverter Sinais de Alta Frequência]{.kicker}

<!--en:39119cd4-->
- **Aliasing de Nyquist:** em $\mathbf{x} = (1,0,1,0,1,0)$, a subamostragem ingênua com stride 2 produz $(1,1,1)$, enquanto um deslocamento de 1 pixel $T_1 \mathbf{x} = (0,1,0,1,0,1)$ inverte a saída para $(0,0,0)$.

<!--en:083ee9ea-->
- **Correção BlurPool (Zhang, 2019):** filtragem passa-baixas em caixa $[\tfrac{1}{2}, \tfrac{1}{2}]$ antes da subamostragem com stride 2 (isto é, AvgPool de $2 \times 2$) mapeia ambos em $(0.5, 0.5, 0.5)$.

<!--en:dbe2f66d-->
::: {.slide title="Pooling Global e Ressalvas nas Bordas"}

<!--en:818eee33-->
[Reduzindo Cada Mapa de Características a um Único Escalar]{.kicker}

<!--en:97f0696b-->
- **Pooling global ($H \times W \to 1 \times 1$):** condensa cada canal em um único escalar (vetor de dimensão $c_\textrm{o}$), eliminando pesos espaciais na cabeça densa.

<!--en:6ec45b91-->
- **Invariância exata no interior:** o máximo global é $1$ independentemente da coordenada do impulso.

<!--en:94f337bf-->
- **Ressalva da borda preenchida com zeros:** convoluções precedentes com preenchimento amostram pixels internos em 9 janelas vs. 6 nas bordas (média $9/16$ vs. $6/16$).

<!--en:27c279ca-->
::: {.slide title="Camadas Nativas de Pooling: Stride Padrão sem Sobreposição"}

<!--en:beb0ee8b-->
[Padrões dos Frameworks e Tensores de Entrada 4D]{.kicker}

<!--en:f5e29b7a-->
::: {.slide title="Preenchimento e Stride Personalizados em Camadas de Pooling"}

<!--en:643e4e39-->
[Usando Exatamente a Mesma Fórmula de Forma de Saída das Convoluções]{.kicker}

<!--en:fd1bd384-->
Sobrescrever os padrões com `padding=1` e `stride=2` em uma janela de $3 \times 3$ produz uma saída de tamanho $\lfloor (n + 2p - k)/s \rfloor + 1 = \lfloor (4 + 2 - 3)/2 \rfloor + 1 = 2 \times 2$:

<!--en:c1c9ad15-->
::: {.slide title="Armadilha de Sistemas: Por Que o Pooling Máximo Preenche Bordas com −∞"}

<!--en:07d6c6b2-->
[Elementos Neutros e Equivariância a Deslocamentos no Valor da Ativação]{.kicker}

<!--en:5d00534b-->
- **Elemento neutro $-\infty$:** garante que células preenchidas na borda nunca superem ativações reais negativas ($\max(\mathbf{X}-16) = \max(\mathbf{X})-16$).

<!--en:0daf6482-->
- **Opção no AvgPool:** use `count_include_pad=False` para dividir apenas pela contagem de pixels reais.

<!--en:9dcbe32a-->
::: {.slide title="Independência entre Canais nas Camadas de Pooling"}

<!--en:bd620028-->
[Uma Redução Espacial por Canal, Zero Mistura entre Canais]{.kicker}

<!--en:61d8fd10-->
::: {.slide title="Evolução Moderna: Convoluções com Stride e Pooling Médio Global"}

<!--en:603d9a1a-->
[Como Arquiteturas Contemporâneas Separam Redução de Resolução e Invariância]{.kicker}

<!--en:29ac716d-->
- **Redução intermediária de resolução:** CNNs modernas (ResNet, ConvNeXt) substituem o pooling local fixo entre estágios por **convoluções com stride 2** que aprendem pesos de redução.

<!--en:e4d95220-->
- **Agregação na cabeça:** o **pooling médio global** ($c \times h \times w \to c$) seguido de uma única camada linear substitui cabeças densas achatadas de múltiplas camadas, cortando $>75\%$ dos parâmetros.

<!--en:0e2f10cd-->
::: {.slide title="Teste de Conceitos: Mecânica do Pooling e Invariância"}

<!--en:26a317d8-->
[Teste de Conceitos]{.kicker}

<!--en:ec87df8e-->
Teste sua compreensão sobre formas de pooling, custo computacional e tolerância a deslocamentos:

<!--en:a593fc8c-->
1. **Primeira camada de pooling da LeNet:** recebe um mapa de características de forma $6 \times 28 \times 28$ e aplica pooling de $2 \times 2$ com stride $2$ e preenchimento $0$. Quais são a forma de saída, a contagem de parâmetros e o número total de comparações par a par (para o pooling máximo)?

<!--en:e74475df-->
2. **Probabilidade de absorção de deslocamento:** um pico isolado de ativação está em um pixel uniformemente aleatório $(i, j)$ em um grande mapa de características e desloca-se em $+1$ linha e $+1$ coluna (na diagonal). Que fração das posições iniciais deixa inalterada a saída de uma camada de pooling máximo de $3 \times 3$ com stride 3?

<!--en:62ca5ac3-->
3. **Expressando pooling mínimo e pooling softmax:** como é possível calcular o pooling mínimo $\min_{x \in W} x$ usando apenas pooling máximo, e o que recuperam os limites de temperatura $\tau \to 0^+$ e $\tau \to \infty$ do pooling softmax $\sum_i x_i e^{x_i/\tau} / \sum_j e^{x_j/\tau}$?

<!--en:942b6cee-->
**Respostas:**
(1) Forma de saída: $6 \times 14 \times 14$ ($1{,}176$ valores). Parâmetros: **$0$**. Comparações: cada janela de $2 \times 2$ com 4 números realiza $3$ comparações, totalizando $1{,}176 \times 3 = 3{,}528$ comparações (vs. $117{,}600$ MACs na camada convolucional anterior).
(2) O pico permanece dentro de seu bloco de $3 \times 3$ se e somente se sua linha estiver em $\{0, 1\} \pmod 3$ e sua coluna estiver em $\{0, 1\} \pmod 3$, o que ocorre em $(2/3) \times (2/3) = 4/9 \approx 44.4\%$ das posições.
(3) $\min(\mathbf{X}) = -\max(-\mathbf{X})$. Quando $\tau \to 0^+$, os pesos do softmax concentram-se no maior elemento (**pooling máximo**); quando $\tau \to \infty$, todos os pesos tendem a $1/m$ (**pooling médio**).

<!--en:ba43a2dd-->
::: {.slide title="Resumo e Principais Conclusões"}

<!--en:ce12e85f-->
[Síntese da Seção]{.kicker}

<!--en:1df0d637-->
| Variante de pooling | Redução na janela | Regra de preenchimento | Parâmetros e regra de canais | Papel arquitetural |

<!--en:284410c6-->
| **Pooling máximo ($k \times k$)** | $\max_{(a,b) \in W} X_{i\cdot s+a, j\cdot s+b}$ | Preenche com $-\infty$ | $0$ parâmetros; $c_\textrm{o} = c_\textrm{i}$ (por canal) | Preserva o pico de ativação; encaminha o gradiente ao vencedor |

<!--en:8aaeb1a1-->
| **Pooling médio ($k \times k$)** | $\frac{1}{|W|}\sum_{(a,b) \in W} X_{i\cdot s+a, j\cdot s+b}$ | Divide pela contagem real (`count_include_pad=False`) | $0$ parâmetros; $c_\textrm{o} = c_\textrm{i}$ (por canal) | Suaviza aliasing de alta frequência; mede cobertura de área |

<!--en:9cfcc27f-->
| **Pooling local com stride $k$** | Blocos sem sobreposição de $k \times k$ | Tamanho de saída $\lfloor (n+2p-k)/k \rfloor + 1$ | Reduz posições espaciais por $k^2$ | Absorve $(k-1)/k$ dos deslocamentos de 1 pixel por eixo (tolerância local) |

<!--en:090b3f84-->
| **Pooling global ($H \times W$)** | $\max$ ou $\textrm{mean}$ sobre todos os $(i,j)$ | Sem necessidade de preenchimento | Forma de saída $(c_\textrm{i}, 1, 1) \to \mathbb{R}^{c_\textrm{i}}$ | Substitui cabeça densa achatada; invariante a deslocamentos internos |

<!--en:fd8eb11c-->
**A seguir (§{sec_lenet}):** reunimos convoluções, preenchimento, mapas de características multicanal e pooling em uma CNN completa de ponta a ponta, a **LeNet**, e a colocamos contra nosso MLP em imagens ordenadas e com pixels embaralhados do Fashion-MNIST.
