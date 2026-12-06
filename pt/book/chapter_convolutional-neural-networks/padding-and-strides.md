<!--en:e207b0fd-->
# Preenchimento, Stride e Dilatação

<!--en:2a517bb8-->
Uma convolução de $k \times k$ sem preenchimento encolhe sua entrada em $k - 1$ pixels ao longo de cada eixo (:numref:`sec_conv_layer`). Ao longo de dez camadas de $5 \times 5$, uma imagem de $240 \times 240$ encolhe para $200 \times 200$, descartando 30% de sua área ao longo das bordas. Porém, manter todas as camadas em resolução total com stride 1 traz o problema oposto: cada camada de $3 \times 3$ alarga o campo receptivo de uma unidade em apenas dois pixels, exigindo mais de cem camadas para abranger uma imagem de $224 \times 224$. E, em tarefas de predição densa como segmentação semântica, queremos *tanto* um amplo campo de visão *quanto* resolução espacial completa sem o custo quadrático de kernels enormes.

<!--en:d0e92128-->
Três controles geométricos equilibram essas contrapartidas: o *preenchimento* contorna a entrada com uma moldura para que os kernels possam centralizar-se nos pixels da borda e preservar as dimensões espaciais; o *stride* avança a janela em mais de um pixel para reduzir a resolução dos mapas de características e acelerar o crescimento do campo receptivo; e a *dilatação* espaça os pesos do kernel para que um kernel pequeno cubra uma área maior em resolução total.

<!--en:d305fe05-->
## Preenchimento

<!--en:4924faaf-->
### Pixels de Borda

<!--en:b78ebdc5-->
Mesmo antes de camadas sucessivas apararem o perímetro de uma imagem, os pixels próximos à borda já são fortemente subutilizados. A :numref:`img_conv_reuse` conta quantas janelas deslizantes cobrem cada pixel em uma convolução sem preenchimento. Com um kernel de $k\times k$, qualquer pixel interno a pelo menos $k-1$ passos de todas as bordas participa de $k^2$ janelas, ao passo que um pixel de borda aparece em no máximo $k$ janelas e um pixel de canto em apenas uma. Para um kernel de $5\times 5$, um pixel interno contribui para 25 posições de saída enquanto um pixel de canto contribui para apenas uma, o que significa que um objeto perto do canto mal é registrado na camada seguinte. Sem intervenção, cada camada extrai informação desproporcionalmente do centro de sua entrada.

<!--en:ab749495-->
![Número de janelas que contêm cada pixel quando um kernel de $1\times 1$, $2\times 2$ ou $3\times 3$ desliza sobre uma entrada grande sem preenchimento. Pixels internos são cobertos $k^2$ vezes; pixels de canto, uma única vez. Cada célula alongada representa todos os pixels àquela distância da borda, independentemente de quantos sejam.](../img/conv-reuse.svg)

<!--en:1bcae6d2-->
### Preenchimento com Zeros

<!--en:c54c2692-->
A solução mais simples é contornar a entrada com uma moldura de pixels extras de preenchimento (tipicamente zeros) antes de deslizar o kernel sobre ela, técnica conhecida como *preenchimento*. Na :numref:`img_conv_pad`, adicionar uma linha de zeros no topo e na base e uma coluna à esquerda e à direita expande uma entrada de $3\times 3$ em uma grade de $5\times 5$, permitindo que um kernel de $2\times 2$ produza uma saída de $4\times 4$ em vez de $2\times 2$. O elemento sombreado superior esquerdo da saída combina três zeros de preenchimento com o canto da entrada original: $0\times0+0\times1+0\times2+0\times3=0$.

<!--en:b2d4bab4-->
![Correlação cruzada bidimensional com um pixel de preenchimento com zeros em cada lado.](../img/conv-pad.svg)

<!--en:9bddf95d-->
Seguindo a convenção adotada nos frameworks de aprendizado profundo, contamos o preenchimento por lado: $p_\textrm{h}$ linhas adicionadas acima e $p_\textrm{h}$ abaixo da entrada, e $p_\textrm{w}$ colunas adicionadas à esquerda e à direita. A entrada preenchida passa então a ter forma $(n_\textrm{h}+2p_\textrm{h})\times(n_\textrm{w}+2p_\textrm{w})$, produzindo uma saída de forma

<!--en:22b35f8b-->
Cada linha de preenchimento em qualquer lado adiciona uma linha à saída, e cada coluna adiciona uma coluna. Como o kernel remove $k_\textrm{h}-1$ linhas e $k_\textrm{w}-1$ colunas, definir $p_\textrm{h}=(k_\textrm{h}-1)/2$ e $p_\textrm{w}=(k_\textrm{w}-1)/2$ preserva exatamente a altura e a largura da entrada. Essa é de longe a escolha mais comum na prática: uma pilha de camadas que preservam a forma mantém a mesma resolução espacial em todas as profundidades, tornando as arquiteturas de rede muito mais fáceis de projetar e analisar.

<!--en:ca96b71a-->
Observe que dividir $k-1$ por dois explica por que as CNNs quase sempre utilizam tamanhos ímpares de kernel, como 1, 3, 5 ou 7, pareados com preenchimentos de 0, 1, 2 ou 3. Um kernel ímpar possui um pixel central bem definido, de modo que o preenchimento simétrico posiciona a janela que calcula a saída `Y[i, j]` diretamente centrada sobre o pixel de entrada `X[i, j]`, mantendo alinhadas as grades de entrada e saída. Para um kernel par, $k_\textrm{h}-1$ é ímpar, logo preservar as dimensões espaciais exige preenchimento assimétrico (uma linha extra de um lado em comparação ao outro) e desloca a grade de saída em meio pixel em relação à entrada.

<!--en:e1dd1834-->
Para verificar essas fórmulas de forma de saída em código, definimos primeiro uma pequena função auxiliar. Como camadas convolucionais nativas esperam entradas quadridimensionais com eixos de lote e de canais, `comp_conv2d` insere duas dimensões unitárias em torno de uma entrada 2D, aplica a camada e remove essas dimensões extras do resultado.

<!--en:d7eff6ba-->
Para um kernel de $3\times 3$, o preenchimento que preserva a forma requer $p = (3-1)/2 = 1$ (`padding=1` em código). Aplicar essa camada a uma entrada de $8\times 8$ deve manter a forma espacial inalterada em $8\times 8$.

<!--en:12bf77dd-->
A camada `Conv2D` do Keras aceita `padding='valid'` (sem preenchimento) ou `padding='same'` (tamanho de saída $\lceil n/s \rceil$, que equivale ao preenchimento simétrico $(k-1)/2$ com stride 1 para $k$ ímpar); larguras personalizadas de preenchimento usam `ZeroPadding2D` antes de `padding='valid'`. As entradas têm canais por último: `(batch, height, width, channel)`.

<!--en:8b11f2c1-->
`nnx.Conv` tem como padrão `padding='SAME'` e também aceita `'VALID'`, um inteiro (ou tupla por eixo), `'REFLECT'` ou `'CIRCULAR'`. As entradas têm canais por último: `(batch, height, width, channel)`.

<!--en:093e8cb5-->
### Valores de Preenchimento

<!--en:8a2b4aa3-->
O preenchimento com zeros supõe implicitamente que a imagem esteja cercada por pixels pretos fora de sua moldura. Mais formalmente, o preenchimento especifica uma *condição de contorno*: uma regra para fornecer valores além da borda da imagem onde não existe medição. Para ver como o preenchimento com zeros afeta a saída, preenchamos uma imagem uniforme de $5\times 5$ formada inteiramente por uns com um pixel de zeros em cada lado e apliquemos correlação cruzada com um kernel de $3\times 3$ formado inteiramente por uns usando `corr2d` da :numref:`sec_conv_layer`. Cada elemento de saída conta então quantos pixels reais da imagem caem dentro de sua janela.

<!--en:ea31b813-->
As saídas internas valem 9, as saídas de borda caem para 6 e as saídas de canto caem para 4: embora a imagem original seja completamente uniforme, a camada enxerga uma moldura escura ao seu redor. Essa moldura artificial propaga-se para o interior ao longo das camadas seguintes, que podem aprender a usá-la como pista posicional implícita; ao mesmo tempo, artefatos de fronteira podem criar pontos cegos perto das bordas onde a rede responde fracamente :cite:`Alsallakh.Kokhlikyan.Miglani.ea.2020`. Duas alternativas comuns evitam introduzir zeros: o *preenchimento por reflexão* espelha os pixels em relação à borda, enquanto o *preenchimento por replicação* repete os valores da borda para fora. Ambos mapeiam uma imagem constante em uma saída constante, tornando-se populares em redes de geração e restauração de imagens, nas quais o escurecimento de bordas apareceria diretamente nos pixels gerados. Em redes de classificação, contudo, o preenchimento com zeros permanece a escolha padrão por ser simples e poder ser aplicado implicitamente por kernels rápidos sem alocar um tensor maior preenchido.

<!--en:d3ceace8-->
## Stride

<!--en:03c515ae-->
### Convolução com Stride

<!--en:27f9c895-->
Manter uma imagem de $224\times 224$ em resolução total ao longo de toda uma rede é tanto custoso quanto lento para agregar contexto global: cada canal contém 50 176 posições espaciais por camada e, como cada convolução de $3\times 3$ expande a visão de uma unidade em apenas dois pixels, seriam necessárias mais de 100 camadas antes que uma única unidade pudesse enxergar a imagem inteira. Avançar a janela de convolução sobre a entrada em incrementos maiores resolve ambos os problemas de uma só vez, reduzindo a resolução espacial e diminuindo a profundidade necessária para alcançar contexto global.

<!--en:e072585d-->
Até agora, nossa janela deslizante avançou um pixel por vez ao longo de cada linha e de cada coluna. Chamamos o tamanho do passo ao longo da altura e da largura de *stride*. Com stride vertical $s_\textrm{h}$ e stride horizontal $s_\textrm{w}$, a camada avalia o kernel apenas a cada $s_\textrm{h}$-ésima linha e a cada $s_\textrm{w}$-ésima coluna, reduzindo o número de elementos de saída aproximadamente por um fator de $s_\textrm{h} s_\textrm{w}$. A :numref:`img_conv_stride` ilustra um stride vertical de 3 e um stride horizontal de 2 sobre a entrada preenchida da :numref:`img_conv_pad` (uma escolha assimétrica que facilita distinguir os dois eixos). Cada saída sombreada tem a cor da janela que a produziu: o elemento azul vale $0\times0+0\times1+1\times2+2\times3=8$, proveniente de uma janela deslocada duas colunas à direita da primeira, e o elemento laranja vale $0\times0+6\times1+0\times2+0\times3=6$, proveniente de uma janela deslocada três linhas para baixo. Avançar mais duas colunas à direita empurraria a janela para além da borda direita da entrada preenchida, deixando duas saídas por linha.

<!--en:cc8e31e5-->
![Correlação cruzada com strides de 3 e 2 para altura e largura, respectivamente. Cada saída sombreada tem a cor da janela que a produz.](../img/conv-stride.svg)

<!--en:fa2e28db-->
Para determinar a altura de saída no caso geral, observe que a janela começa na linha 0 da entrada preenchida e precisa caber inteiramente dentro das $n_\textrm{h}+2p_\textrm{h}$ linhas preenchidas. Suas linhas iniciais válidas são $0, s_\textrm{h}, 2s_\textrm{h}, \ldots$ até $n_\textrm{h}+2p_\textrm{h}-k_\textrm{h}$. Aplicar o mesmo raciocínio à largura fornece a forma de saída

<!--en:e7574d4d-->
Aqui o termo piso conta quantos passos completos a janela pode dar após sua posição inicial, e o $+1$ contabiliza essa posição de partida. Conferir a :numref:`img_conv_stride` produz $\lfloor 3/3\rfloor+1=2$ linhas e $\lfloor 3/2\rfloor+1=2$ colunas, e definir $s_\textrm{h}=s_\textrm{w}=1$ recupera nossa fórmula anterior com preenchimento. Quando combinamos stride com preenchimento preservador de forma ($2p_\textrm{h}=k_\textrm{h}-1$), a altura de saída simplifica-se para $\lfloor (n_\textrm{h}-1)/s_\textrm{h}\rfloor+1=\lceil n_\textrm{h}/s_\textrm{h}\rceil$: um stride $s$ divide a resolução espacial por $s$, arredondando para cima.

<!--en:c84b7c96-->
Uma camada de redução de resolução muito comum, usada em toda a família ResNet (:numref:`sec_resnet`), é uma convolução de $3\times 3$ com preenchimento 1 e stride 2. Aplicada à nossa entrada de $8\times 8$, ela reduz pela metade ambas as dimensões espaciais, produzindo $4\times 4$.

<!--en:b8c52bcd-->
Com stride 2 em uma entrada de tamanho par, `padding='same'` preenche uma linha e uma coluna na base e à direita, mas nenhuma no topo e à esquerda, de modo que a saída $i$ fica centrada no pixel de entrada $2i+1$ em vez de $2i$. Usar `ZeroPadding2D(1)` seguido de `padding='valid'` preenche ambos os lados com 1.

<!--en:1fa12c06-->
Altura e largura não precisam compartilhar o mesmo tamanho de kernel, preenchimento ou stride; a fórmula da forma de saída aplica-se independentemente a cada eixo.

<!--en:1efa53f7-->
Um caso especial importante ocorre quando o stride é igual ao tamanho do kernel e o preenchimento é zero: as janelas particionam então a entrada em blocos sem sobreposição. Por exemplo, uma convolução de $16\times 16$ com stride 16 divide uma imagem de $224\times 224$ em uma grade de $14\times 14$ patches e projeta cada patch em um vetor de saídas de canais. Esse tronco do tipo *patchify* é a forma como Vision Transformers convertem imagens em sequências de tokens, e várias CNNs modernas começam exatamente com a mesma operação.

<!--en:3615417b-->
Quando altura e largura compartilham as mesmas configurações, omitimos os subscritos e escrevemos simplesmente $p$ e $s$. Salvo indicação em contrário, uma camada convolucional adota por padrão stride 1 e preenchimento nulo ($p=0$).

<!--en:0dd739bf-->
Em `nnx.Conv`, porém, o padrão é `padding='SAME'`.

<!--en:1754b416-->
### Stride e o Campo Receptivo

<!--en:f1d9d49c-->
Na :numref:`sec_conv_layer`, vimos que com stride 1 cada camada de $k\times k$ expande o campo receptivo em $k-1$ pixels por eixo, produzindo apenas crescimento linear com a profundidade. O stride acelera drasticamente esse crescimento. Após uma camada com stride 2, elementos adjacentes em sua saída correspondem a posições separadas por dois pixels na imagem original; consequentemente, um kernel subsequente de $3\times 3$ alarga o campo receptivo em $(3-1)\cdot 2=4$ pixels de entrada em vez de

<!--en:ed79abf2-->
2. De modo mais geral, um único passo na entrada da camada $i$ abrange $\prod_{j<i} s_j$ pixels da imagem original, de modo que uma unidade no topo de uma pilha de $L$ camadas com tamanhos de kernel $k_i$ e strides $s_i$ tem um campo receptivo de largura

<!--en:0575ddb9-->
em que o produto vazio para $i = 1$ é definido como 1. Cada camada contribui com a extensão de seu kernel medida em pixels da imagem original; definir todos os strides como 1 reduz cada termo a $k_i-1$, recuperando a contagem linear da :numref:`sec_conv_layer`. Observe que o preenchimento não entra na fórmula: o preenchimento determina quais posições de saída existem, e não a largura do patch observado por cada unidade. Comparando duas pilhas de três camadas de convoluções de $3\times 3$, strides $(1, 1, 1)$ resultam em $r = 1+2+2+2 = 7$, ao passo que strides $(2, 2, 1)$ mais do que dobram o alcance para $r = 1+2+4+8 = 15$.

<!--en:a1f9471a-->
Como cada stride multiplica o alcance efetivo de todas as camadas acima dele, o campo receptivo cresce geometricamente sempre que a redução de resolução continua. Após cinco estágios com stride 2 (típicos em classificadores de imagens que operam sobre entradas de $224\times 224$), um único passo no mapa de características abrange 32 pixels de entrada, permitindo que unidades do topo enxerguem a imagem inteira em apenas um punhado de camadas.

<!--en:551ff1e1-->
## Dilatação

<!--en:6059ce21-->
### Convolução Dilatada

<!--en:8bcefe89-->
Convoluções com stride conquistam um amplo campo receptivo ao custo da resolução espacial. Para algumas tarefas, entretanto, queremos tanto um contexto amplo quanto uma saída em cada pixel de entrada. Simplesmente aumentar o kernel daria uma visão mais ampla, mas sua contagem de parâmetros e seu custo computacional crescem quadraticamente com o tamanho do kernel. Enquanto o preenchimento e o stride controlam *onde* o kernel é posicionado, a dilatação modifica o *espaçamento do próprio kernel*: uma *convolução dilatada* :cite:`yu2016dilated` insere lacunas entre pesos adjacentes para que sejam avaliados a $d$ pixels de distância, sendo $d$ a taxa de *dilatação*. Um kernel de $k\times k$ com dilatação $d$ ainda contém apenas $k^2$ pesos aprendíveis, mas abrange um *tamanho efetivo de kernel* de

<!--en:74641642-->
pixels ao longo de cada eixo, pulando $d-1$ pixels entre posições amostradas consecutivas. Definir $d=1$ recupera a convolução densa comum. A :numref:`fig_conv_dilation` contrasta um kernel de $3\times 3$ em $d=1$ e $d=2$: com dilatação 2, os mesmos nove pesos cobrem uma área de $5\times 5$ amostrando pixels alternados, exigindo ainda apenas nove multiplicações por posição de saída.

<!--en:23b2b719-->
![Um kernel de $3\times 3$ com dilatação 1 e dilatação 2. Com dilatação 2, seus nove pesos cobrem uma área de $5\times 5$.](../img/arch-conv-dilation.svg)

<!--en:51ef77b5-->
No que diz respeito às dimensões de saída, um kernel dilatado comporta-se de maneira idêntica a um kernel denso de tamanho $k'$. Substituir $k$ por $k' = d(k-1)+1$ em nossa fórmula com stride fornece uma única expressão unificada para o tamanho de saída ao longo de um eixo com preenchimento, stride e dilatação arbitrários:

<!--en:86ea3af7-->
que se aplica independentemente à altura e à largura com seus respectivos parâmetros $n$, $k$, $p$, $s$ e $d$. Definir $d=1$ reproduz a fórmula com stride, e definir $s=1$ e $p=0$ retorna diretamente a $n-k+1$. Em nossa entrada de $8\times 8$, um kernel de $3\times 3$ com dilatação 2 deve, portanto, produzir exatamente a mesma forma de saída $4\times 4$ que um kernel denso de $5\times 5$.

<!--en:91f42d5c-->
### Dilatação e o Campo Receptivo

<!--en:b3e58ac7-->
Com stride 1, uma camada dilatada alarga o campo receptivo em $k'-1 = d(k-1)$ pixels, de modo que a :eqref:`eq_receptive_field` continua válida assim que cada $k_i$ é substituído por seu tamanho efetivo $k'_i$. Se dobrarmos a taxa de dilatação a cada camada, $d_i = 1, 2, 4, \ldots, 2^{L-1}$, uma pilha de $L$ camadas com kernels de $3\times 3$ atinge um campo receptivo de largura $1 + 2(1 + 2 + \cdots + 2^{L-1}) = 2^{L+1}-1$. Exatamente como uma pilha com stride, seu campo receptivo cresce exponencialmente com a profundidade, mas todas as camadas preservam a resolução espacial completa da entrada.

<!--en:f861b4b8-->
A :numref:`fig_conv_rf_towers` ilustra essas duas estratégias lado a lado. O painel (a) mostra nossa pilha com strides $(2, 2, 1)$: as três camadas somam $2$, $4$ e $8$ pixels à visão da unidade superior, alcançando 15 pixels de entrada no total. O painel (b) atinge exatamente o mesmo campo receptivo de 15 pixels usando stride 1 e dilatações $(1, 2, 4)$, conectando a unidade superior à entrada pelo mesmo padrão de ligações. A única diferença é a densidade espacial: a pilha com stride retém apenas uma a cada quatro posições espaciais, enquanto a pilha dilatada avalia todas elas. De fato, sem preenchimento e com pesos compartilhados, a saída da pilha com stride é simplesmente um a cada quatro elementos da saída da pilha dilatada, mesmo quando não linearidades elemento a elemento são aplicadas após cada camada. Isso torna as convoluções dilatadas especialmente valiosas para tarefas de *predição densa* como segmentação semântica, nas quais precisamos atribuir um rótulo de classe a cada pixel enquanto ainda recorremos a um amplo contexto ao redor :cite:`yu2016dilated`. A contrapartida é computação e memória, pois cada camada precisa processar mapas de características em resolução total; uma alternativa é reduzir a resolução com strides e recuperar mais tarde a resolução espacial usando camadas aprendidas de aumento de resolução, como a convolução transposta da :numref:`sec_transposed_conv`.

<!--en:5f14ab5c-->
![Campo receptivo da unidade superior de três camadas empilhadas com tamanho de kernel 3, em uma dimensão. As células representam as posições calculadas por cada camada, as células sombreadas são aquelas das quais a unidade superior depende e as linhas indicam as conexões do kernel. (a) Strides 2, 2, 1: a camada 1 mantém uma a cada duas posições; as camadas 2 e 3, uma a cada quatro. (b) Stride 1 com dilatações 1, 2, 4: todas as camadas mantêm todas as posições. Ambas as unidades superiores enxergam os mesmos 15 pixels de entrada.](../img/conv-rf-towers.svg)

<!--en:282a444e-->
Até aqui, todos os exemplos desta seção operaram sobre uma entrada de canal único com um único kernel. Imagens do mundo real contêm múltiplos canais de cor, e camadas ocultas úteis detectam dezenas ou centenas de padrões distintos simultaneamente. Removemos ambas as restrições na :numref:`sec_channels`.

<!--en:30ac03ff-->
## Resumo

<!--en:68ea0e27-->
Sem preenchimento, uma convolução encolhe sua entrada em $k-1$ pixels ao longo de cada eixo e amostra pixels de borda em muito menos janelas do que pixels internos. Adicionar $(k-1)/2$ pixels de preenchimento em cada lado de um kernel ímpar preserva a forma de entrada e mantém cada saída centrada em seu pixel correspondente de entrada, embora o preenchimento com zeros introduza uma condição de contorno que camadas profundas conseguem detectar. Usar um stride $s > 1$ avalia apenas cada $s$-ésima posição da janela, reduzindo a resolução espacial e a computação aproximadamente por um fator $s$ por eixo enquanto faz o campo receptivo das camadas superiores crescer geometricamente. Por fim, a dilatação $d$ espaça os pesos de um kernel sobre uma área efetiva de $d(k-1)+1$, expandindo o campo receptivo exponencialmente em resolução total sem adicionar parâmetros. Todos os três mecanismos são descritos por uma única fórmula de forma de saída, a :eqref:`eq_conv_output_shape`.

<!--en:2294243a-->
## Exercícios

<!--en:a4611816-->
1. [code] **Preenchimento espelhado.** O preenchimento espelhado, também chamado de preenchimento por reflexão, estende um tensor refletindo seus elementos em torno da borda sem repetir o elemento da borda: preencher o vetor $(1, 2, 3)$ com um elemento em cada lado resulta em $(2, 1, 2, 3, 2)$.
    1. Implemente o preenchimento espelhado por um elemento em todos os lados de um tensor bidimensional e confira o resultado manualmente em um tensor de $3 \times 3$ com elementos distintos.
    1. Repita o cálculo da :numref:`subsec_padding_values` com preenchimento espelhado em vez de preenchimento com zeros e explique o resultado.
    1. Tome a rampa de $5\times 5$ dada por $x_{ij} = j$ e o kernel de $3\times 3$ cujos elementos são todos iguais a $\frac{1}{9}$. Mostre que no interior a saída é igual à entrada. Calcule as saídas na primeira e na última colunas sob preenchimento com zeros e sob preenchimento espelhado, e encontre uma forma de preencher que reproduza a rampa exatamente.

<!--en:5b3a3c91-->
2. **Dilatação e gradeamento.** Uma rede empilha quatro convoluções de $3 \times 3$ com stride 1. O escalonamento duplicado de dilatações $(1, 2, 4, 8)$ confere a um elemento de saída um campo receptivo de lado $31$. Compare-o com o escalonamento constante $(4, 4, 4, 4)$.
    1. Use a :eqref:`eq_receptive_field`, substituindo cada kernel por seu tamanho efetivo, para calcular o campo receptivo do escalonamento constante.
    1. Para cada escalonamento, determine de quais pixels dentro do campo receptivo a saída realmente depende e conte-os. Diz-se que um escalonamento cuja saída depende apenas de uma grade esparsa dentro de seu campo receptivo apresenta *gradeamento*.
    1. Dê um motivo pelo qual o gradeamento é prejudicial em tarefas de predição densa, como segmentação.
    1. ● Enuncie uma condição sobre as dilatações $d_1, \ldots, d_L$ de uma pilha de convoluções de $3 \times 3$ com stride 1 que garanta que a saída dependa de todos os pixels de seu campo receptivo, e mostre que essa condição é suficiente.

<!--en:47f1579b-->
3. **Strides versus dilatações.** Considere as duas pilhas unidimensionais da :numref:`fig_conv_rf_towers`, sem preenchimento, com kernels $\mathbf{w}_1, \mathbf{w}_2, \mathbf{w}_3$ de tamanho 3 compartilhados por ambas as pilhas e uma não linearidade elemento a elemento após cada camada.
    1. Escreva a saída de cada pilha na posição $i$ em função da entrada e mostre que a saída da pilha com stride na posição $i$ é igual à saída da pilha dilatada na posição $4i$.
    1. Para uma entrada de comprimento $n$, conte as multiplicações que cada pilha executa, ignorando a borda.
    1. Generalize a primeira parte: quais dilatações reproduzem uma pilha com strides $s_1, \ldots, s_L$?

<!--en:f87c6e0f-->
4. **Formas através de um tronco.** Uma imagem de $224\times 224$ passa por quatro camadas: uma convolução de $7\times 7$ com preenchimento 3 e stride 2, uma convolução de $3\times 3$ com preenchimento 1 e stride 2 e duas convoluções de $3\times 3$ com preenchimento 1 e stride 1.
    1. Dê a altura da saída de cada camada.
    1. Use a :eqref:`eq_receptive_field` para calcular o campo receptivo de uma unidade da última camada. Que fração da largura da imagem ela enxerga?
    1. Substitua as duas primeiras camadas por uma única convolução de $4\times 4$ com stride 4 e sem preenchimento, a camada do tipo patchify desta seção. Dê novamente a altura de saída e o campo receptivo. Janelas vizinhas da primeira camada ainda se sobrepõem?

<!--en:9c565944-->
[Discussões](https://d2l.discourse.group/t/67)

<!--en:da98f5a3-->
[Discussões](https://d2l.discourse.group/t/68)

<!--en:5f479630-->
[Discussões](https://d2l.discourse.group/t/272)

<!--en:3dee25a1-->
[Discussões](https://d2l.discourse.group/t/17997)

<!--en:6d38b3e3-->
Preenchimento, Stride e Dilatação<br>**controle de bordas · redução espacial de resolução · alcance dilatado · crescimento do campo receptivo**

<!--en:3dea6ae0-->
::: {.slide title="Três Dilemas Geométricos das Convoluções Básicas"}

<!--en:bf18c1e6-->
[Motivação e Contrapartidas Espaciais]{.kicker}

<!--en:3bb2a0d7-->
- **Erosão de bordas $\to$ Preenchimento ($p$):** dez camadas de $5 \times 5$ sem preenchimento reduzem uma imagem de $240 \times 240$ para $200 \times 200$ (perdendo 30% de sua área); o preenchimento $p = (k-1)/2$ preserva a resolução.

<!--en:70fb56da-->
- **Crescimento linear lento do campo receptivo $\to$ Stride ($s$):** camadas de $3 \times 3$ com stride 1 precisam de $>110$ camadas para cobrir $224 \times 224$; um stride $s > 1$ amplia o alcance geometricamente.

<!--en:bc39ba1f-->
- **Contexto em resolução total $\to$ Dilatação ($d$):** espaça as posições amostradas do kernel em $d$ pixels sem adicionar parâmetros.

<!--en:f589c777-->
::: {.slide title="Por Que Convoluções sem Preenchimento Subamostram Pixels de Borda"}

<!--en:9339a7d9-->
[Utilização dos Pixels de Borda]{.kicker}

<!--en:06442400-->
Mesmo em uma única camada de $k \times k$ sem preenchimento, pixels próximos à borda do quadro participam de muito menos janelas deslizantes do que pixels internos:

<!--en:4eb9a971-->
- **Disparidade entre interior e cantos:** qualquer pixel interno a distância $\ge k-1$ da borda participa de $k^2$ janelas ($25$ janelas para um kernel de $5 \times 5$), um pixel de borda aparece em no máximo $k$ janelas e um pixel de canto aparece em **apenas 1 janela**.

<!--en:6d4d3d27-->
- **Viés cumulativo para o centro:** ao longo de camadas empilhadas, convoluções sem preenchimento reduzem exponencialmente o peso das informações próximas ao perímetro da imagem.

<!--en:f3365d64-->
::: {.slide title="O Preenchimento com Zeros Restaura Bordas e Dimensões de Saída"}

<!--en:0d99853e-->
[Preenchimento Simétrico por Lado]{.kicker}

<!--en:117a0d0a-->
Cercar a entrada com $p_\textrm{h}$ linhas de zeros no topo e na base e $p_\textrm{w}$ colunas à esquerda e à direita expande a grade efetiva de entrada para $(n_\textrm{h} + 2p_\textrm{h}) \times (n_\textrm{w} + 2p_\textrm{w})$:

<!--en:977dd02e-->
- **Preenchimento preservador de forma (“same”):** definir $p_\textrm{h} = (k_\textrm{h}-1)/2$ e $p_\textrm{w} = (k_\textrm{w}-1)/2$ cancela a redução de $k - 1$, de modo que a saída coincide com $n_\textrm{h} \times n_\textrm{w}$.

<!--en:5646658d-->
- **Exemplo (entrada de $3 \times 3$, $p=1$, kernel de $2 \times 2$):** o preenchimento expande $3 \times 3 \to 5 \times 5$, produzindo uma saída de $4 \times 4$ em vez de $2 \times 2$.

<!--en:93818bda-->
::: {.slide title="Por Que Kernels Convolucionais São Quase Sempre Ímpares"}

<!--en:bb86dc3f-->
[Alinhamento de Grade sob Preenchimento Simétrico]{.kicker}

<!--en:7b285dec-->
- **$k \in \{1, 3, 5, 7\}$ ímpar:** $k - 1$ é par, logo $p = (k-1)/2$ preenche ambos os lados igualmente e centraliza cada janela no pixel de entrada $(i, j)$.

<!--en:6e568516-->
- **Por que $k$ par é inconveniente:** $k - 1$ é ímpar, forçando preenchimento assimétrico ($p_{\textrm{left}} \ne p_{\textrm{right}}$) e um deslocamento de coordenadas de meio pixel entre camadas.

<!--en:557484f9-->
::: {.slide title="Verificando em Código o Preenchimento que Preserva a Forma"}

<!--en:5c731266-->
[Função Auxiliar para Eixos de Lote e Canal]{.kicker}

<!--en:62ed7b52-->
Camadas convolucionais 2D nativas esperam tensores 4D com eixos de lote e de canais. Nossa função auxiliar `comp_conv2d` envolve uma matriz 2D $(H, W)$ com dimensões unitárias de lote/canal e retorna a saída espacial 2D:

<!--en:ced56228-->
::: {.slide title="Armadilhas de Contorno: Preenchimento com Zeros como Moldura Escura"}

<!--en:7fd77227-->
[Vazamento Posicional Implícito vs. Preenchimento por Reflexão/Replicação]{.kicker}

<!--en:aac66a79-->
- **Escurecimento de borda ($9 \to 6 \to 4$):** o preenchimento com zeros cria uma moldura escura artificial que vaza posição espacial absoluta para camadas profundas.

<!--en:35f2275d-->
- **Correção em modelos generativos:** o preenchimento por reflexão ou replicação preserva intensidade constante até a borda.

<!--en:df9ca757-->
::: {.slide title="Convoluções com Stride: Reduzindo a Resolução da Grade"}

<!--en:29df5332-->
[Avançando a Janela Deslizante em s > 1 Pixels]{.kicker}

<!--en:b707d505-->
Em vez de avaliar o kernel em todos os pixels ($s = 1$), um stride vertical $s_\textrm{h}$ e um stride horizontal $s_\textrm{w}$ deslocam a janela em $s_\textrm{h}$ linhas e $s_\textrm{w}$ colunas por passo:

<!--en:1a429866-->
- **Exemplo ($s_\textrm{h} = 3$, $s_\textrm{w} = 2$ sobre entrada preenchida de $3 \times 3$):**
  - Janela superior esquerda (cinza): $0\cdot 0 + 0\cdot 1 + 0\cdot 2 + 0\cdot 3 = 0$.
  - Deslocamento de 2 colunas à direita (azul): $0\cdot 0 + 0\cdot 1 + 1\cdot 2 + 2\cdot 3 = 8$.
  - Deslocamento de 3 linhas para baixo (laranja): $0\cdot 0 + 6\cdot 1 + 0\cdot 2 + 0\cdot 3 = 6$.

<!--en:e66b8254-->
- **Economia computacional:** avaliar apenas cada $s$-ésima linha e coluna reduz as ativações de saída e as multiplicações-adições por um fator de $s_\textrm{h} s_\textrm{w}$.

<!--en:9dd2c78f-->
::: {.slide title="Deduzindo a Fórmula da Forma de Saída com Stride"}

<!--en:03440481-->
[Contando Passos Válidos Mais a Posição Inicial]{.kicker}

<!--en:aaa04f58-->
- **Contagem de passos:** após posicionar a primeira janela de tamanho $k$ no índice $0$, os $n + 2p - k$ pixels restantes comportam $\lfloor (n+2p-k)/s \rfloor$ passos de tamanho $s$.

<!--en:1319c338-->
- **Com preenchimento “same” ($2p = k - 1$):** simplifica-se para $h_\textrm{o} = \lceil n / s \rceil$, dividindo de forma limpa a resolução por $s$.

<!--en:b3420b9f-->
::: {.slide title="Redução de Resolução com Stride em Código e Padrões de Projeto"}

<!--en:1987095f-->
[Três Regimes Canônicos de Preenchimento e Stride]{.kicker}

<!--en:c6bd4b18-->
- **Três regimes padrão:** preservar a resolução ($k=3, p=1, s=1$), reduzir a resolução pela metade nas fronteiras entre estágios ($k=3, p=1, s=2$) ou particionar em tokens sem sobreposição ($p=0, s=k$).

<!--en:02004b37-->
::: {.slide title="Crescimento Geométrico do Campo Receptivo sob Stride"}

<!--en:648e90dc-->
[Como Strides Iniciais Multiplicam Todos os Kernels Subsequentes]{.kicker}

<!--en:67c223c5-->
- **Multiplicador cumulativo $\prod_{j < i} s_j$:** cada stride inicial multiplica o alcance espacial de todas as camadas acima dele (e é independente do preenchimento $p$).

<!--en:438b240d-->
- **Alcance linear vs. geométrico:** três camadas de $3 \times 3$ cobrem $r = 7$ com $s=(1,1,1)$ vs. $r = 15$ com $s=(2,2,1)$.

<!--en:305a4fe8-->
::: {.slide title="Convoluções Dilatadas: Expandindo a Área Coberta com Stride 1"}

<!--en:bb3c4876-->
[Espaçando as Posições do Kernel pela Taxa de Dilatação d]{.kicker}

<!--en:1b40ed45-->
Quando uma tarefa exige um amplo campo receptivo *sem* perder resolução espacial (por exemplo, segmentação semântica por pixel), a **dilatação** insere espaços de $d - 1$ pixels entre posições adjacentes do kernel:

<!--en:512b62ba-->
- **Tamanho efetivo do kernel $k'$:** um kernel de $k \times k$ com taxa de dilatação $d$ abrange:
  $$k' = k + (k - 1)(d - 1) = d(k - 1) + 1$$

<!--en:f173637d-->
- **Zero parâmetros ou FLOPs extras:** em $d = 2$, um kernel de $3 \times 3$ cobre uma área de $5 \times 5$ ($k' = 2(2)+1 = 5$) usando apenas **$9$ pesos e $9$ multiplicações-adições** por pixel em vez de $25$.

<!--en:85bc43f9-->
::: {.slide title="Fórmula Unificada de Forma: Preenchimento, Stride e Dilatação"}

<!--en:4618cf50-->
[Substituindo pelo Tamanho Efetivo do Kernel k' = d(k - 1) + 1]{.kicker}

<!--en:e0579832-->
Substituir $k$ por $k' = d(k - 1) + 1$ na fórmula da forma de saída com stride produz uma única equação geral que rege qualquer camada convolucional ao longo de um eixo:

<!--en:fc33cfa0-->
- **Verificação rápida:** em uma entrada de $8 \times 8$ sem preenchimento ($p=0, s=1$), um kernel de $3 \times 3$ com dilatação $d=2$ tem tamanho efetivo $k' = 5$ e produz exatamente a mesma forma de saída $4 \times 4$ que um kernel denso de $5 \times 5$.

<!--en:4d83de10-->
::: {.slide title="Torres com Stride vs. Dilatadas: Alcance vs. Densidade"}

<!--en:beaa7f85-->
[Comparando Strides (2, 2, 1) com Dilatações (1, 2, 4)]{.kicker}

<!--en:d81317fb-->
Substituir $k_i - 1$ por $k'_i - 1 = d_i(k_i - 1)$ em nossa fórmula do campo receptivo mostra que dobrar as taxas de dilatação $d_i = 2^{i-1}$ com stride 1 faz o campo receptivo crescer **exponencialmente** ($r = 2^{L+1} - 1$ para kernels de $3 \times 3$):

<!--en:3e852a96-->
- **(a) Torre com stride ($s = 2, 2, 1$, $d = 1, 1, 1$):** alcança $r = 1 + 2 + 4 + 8 = 15$ pixels de entrada, subamostrando a cada 4 posições espaciais ($16\times$ mais econômica em 2D).

<!--en:36154d31-->
- **(b) Torre dilatada ($s = 1, 1, 1$, $d = 1, 2, 4$):** alcança exatamente os mesmos $r = 1 + 2(1) + 2(2) + 2(4) = 15$ pixels de entrada com conexões idênticas do kernel, avaliando porém **todas as posições espaciais** em resolução total.

<!--en:652eda86-->
::: {.slide title="Armadilha de Sistemas: Artefatos de Grade na Dilatação"}

<!--en:9567807f-->
[Por Que Escalonamentos Constantes de Dilatação Criam Grades Cegas]{.kicker}

<!--en:c8829717-->
- **O risco de gradeamento:** dilatação constante $d = (4, 4, 4, 4)$ amostra apenas deslocamentos $(i+4a, j+4b)$, lendo somente $81$ de $1{,}089$ pixels ($7.4\%$) dentro de sua caixa de $33 \times 33$.

<!--en:1f0f86cf-->
- **Cega a estruturas finas:** pequenos objetos que caem entre as linhas da grade de $4$ pixels nunca tocam um peso.

<!--en:b7405c20-->
- **Correção exponencial:** o escalonamento duplicado $d = (1, 2, 4, 8)$ preenche todas as lacunas para cobertura densa de $100\%$ ($r = 31$).

<!--en:8c9c2da1-->
::: {.slide title="Teste de Conceitos: Formas e Campos Receptivos"}

<!--en:26a317d8-->
[Teste de Conceitos]{.kicker}

<!--en:a52334f7-->
Teste seu domínio das equações unificadas de forma e de campo receptivo:

<!--en:93bcee8a-->
1. **Pilha sem preenchimento vs. com preenchimento:** qual forma de saída resulta quando uma imagem de $28 \times 28$ passa por três camadas de $5 \times 5$ sem preenchimento com stride 1? Qual preenchimento $p$ por lado preserva $28 \times 28$ ao longo das três?

<!--en:7a44956c-->
2. **Tronco no estilo ResNet:** uma imagem de $224 \times 224$ passa por uma convolução de $7 \times 7$ ($p=3, s=2$) seguida de uma convolução de $3 \times 3$ ($p=1, s=2$). Qual é a forma espacial de saída após cada camada, e qual é o campo receptivo $r$ de uma unidade após a segunda camada?

<!--en:06207387-->
3. **Preenchimento preservador de forma com dilatação:** para um kernel de $3 \times 3$ com dilatação $d = 4$ e stride $s = 1$, qual preenchimento $p$ por lado preserva a altura e a largura da entrada?

<!--en:d7036035-->
**Respostas:**
(1) Cada camada de $5 \times 5$ sem preenchimento subtrai $4$ pixels: $28 \to 24 \to 20 \to 16$ ($16 \times 16$). Um preenchimento $p = (5-1)/2 = 2$ em cada lado mantém $28 \times 28$.
(2) Saída da Camada 1: $\lfloor(224+6-7)/2\rfloor + 1 = 112 \times 112$. Saída da Camada 2: $\lfloor(112+2-3)/2\rfloor + 1 = 56 \times 56$. Campo receptivo após a Camada 2: $r = 1 + (7-1)(1) + (3-1)(2) = 1 + 6 + 4 = 11$ pixels.
(3) O tamanho efetivo do kernel é $k' = 4(3-1)+1 = 9$, logo o preenchimento que preserva a forma exige $p = (k'-1)/2 = 4$ pixels por lado.

<!--en:ba43a2dd-->
::: {.slide title="Resumo e Principais Conclusões"}

<!--en:ce12e85f-->
[Síntese da Seção]{.kicker}

<!--en:5c38ee2c-->
| Hiperparâmetro | Efeito no tamanho de saída $n_\textrm{out}$ | Efeito no campo receptivo $r$ | Papel arquitetural e de sistemas |

<!--en:b8c6b292-->
| **Preenchimento ($p$ por lado)** | Soma $2p$ ao comprimento efetivo da entrada | Nenhum ($r$ independe de $p$) | Evita encolhimento nas bordas; $p = (k-1)/2$ preserva $H \times W$ em $s=1$ |

<!--en:b8219f6e-->
| **Stride ($s$)** | Divide o comprimento de saída por $s$ ($\approx \lceil n/s \rceil$) | Multiplica por $s$ o alcance de todas as camadas seguintes | Reduz ativações e MACs por $s^2$; amplia o campo receptivo geometricamente |

<!--en:53776224-->
| **Dilatação ($d$)** | Expande o kernel $k \to k' = d(k-1)+1$ | Soma $d(k-1) \prod_{j<i} s_j$ a $r$ | Crescimento exponencial do campo receptivo em resolução total ($0$ parâmetros extras) |

<!--en:5c6bc7dd-->
| **Fórmula geral** | $\lfloor (n + 2p - d(k-1) - 1)/s \rfloor + 1$ | $1 + \sum_{i=1}^L d_i(k_i - 1)\prod_{j<i} s_j$ | Rege todas as camadas convolucionais e de pooling em 1D, 2D e 3D |

<!--en:5ec9d0bc-->
**A seguir (§{sec_channels}):** estendendo convoluções de grades 2D de canal único para pilhas 3D de canais de entrada e saída, contabilizando o custo de computação e memória $c_\textrm{i} c_\textrm{o}$ e construindo camadas de gargalo de $1 \times 1$.
