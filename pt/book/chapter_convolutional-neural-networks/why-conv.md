<!--en:de6402d5-->
# De Camadas Totalmente Conectadas a Convoluções

<!--en:eef99ec7-->
Os perceptrons multicamadas do :numref:`chap_perceptrons` achatam cada imagem em um vetor não ordenado de números: algo adequado para dados tabulares, mas antieconômico para imagens, pois o achatamento descarta quais pixels são vizinhos entre si. Em uma fotografia em escala de cinza de um megapixel ($1000 \times 1000$), mesmo uma modesta camada oculta de 1000 unidades exige $10^6 \times 10^3 = 10^9$ pesos (4 GB em fp32), e um mapa oculto em resolução total de $1000 \times 1000$ exige $10^{12}$ pesos. Imagens naturais, porém, não se parecem em nada com vetores arbitrários de um milhão de dimensões: pixels vizinhos são fortemente correlacionados (*localidade*), e uma característica visual como um bigode carrega o mesmo significado onde quer que apareça no quadro (*equivariância à translação*).

<!--en:9ac408b5-->
O que acontece se impusermos esses dois princípios geométricos diretamente a uma camada densa que mapeia uma grade 2D de pixels em uma grade oculta 2D? Apenas a equivariância à translação reduz $10^{12}$ pesos para cerca de $4 \times 10^6$, e restringir cada unidade oculta a uma pequena vizinhança local reduz esse total ainda mais, para algumas centenas. O que sobrevive a ambas as restrições é uma *camada convolucional*.

<!--en:11b632d3-->
## Equivariância e Invariância

<!--en:12014b14-->
O jogo infantil “Onde Está Waldo” (:numref:`img_waldo`) captura exatamente o desafio da percepção visual. Cada cena movimentada está repleta de distrações, com Waldo escondido em algum lugar inesperado; ainda assim, *a aparência de Waldo* não depende de *onde ele está*. Podemos, portanto, varrer um único detector de Waldo por toda a imagem, pontuando cada patch pelo quanto ele corresponde a Waldo usando exatamente a mesma regra em todas as posições. Pipelines modernos de detecção de objetos :cite:`Girshick.Donahue.Darrell.ea.2014` e de segmentação semântica :cite:`Long.Shelhamer.Darrell.2015` baseiam-se diretamente nessa ideia.

<!--en:9adfb91b-->
![Você consegue encontrar Waldo (imagem cedida por William Murphy (Infomatique))?](../img/waldo-football.jpg)

<!--en:78a61406-->
Essa intuição aponta para dois princípios orientadores para as primeiras camadas de uma rede de visão:

<!--en:0d9b406b-->
1. Elas devem responder de forma idêntica ao mesmo patch local independentemente de onde ele apareça, de modo que deslocar a entrada desloque a saída na mesma medida.

<!--en:57981b65-->
1. Elas devem concentrar-se apenas em pequenas vizinhanças locais sem se preocupar com regiões distantes da imagem — o princípio da *localidade*.

<!--en:cff4ba40-->
Camadas subsequentes podem então compor essas respostas locais em padrões progressivamente maiores e mais abstratos, culminando em uma predição para a imagem inteira.

<!--en:32911ddc-->
Para formalizar o primeiro princípio, seja $T_v$ o operador de deslocamento que translada uma imagem por um vetor $v = (v_1, v_2)$, movendo o pixel $(i, j)$ para $(i + v_1, j + v_2)$ de modo que $[T_v \mathbf{X}]_{i,j} = [\mathbf{X}]_{i-v_1, j-v_2}$. Um mapeamento imagem-para-imagem $f$ é *equivariante à translação* se deslocar sua entrada desloca sua saída exatamente pelo mesmo vetor, enquanto um mapeamento imagem-para-rótulo é *invariante à translação* se deslocar sua entrada mantém sua saída completamente inalterada:

<!--en:a03a79ee-->
A :numref:`fig_why_conv_equivariance` ilustra a equivariância à translação como um diagrama comutativo. Aqui $f$ compara um pequeno modelo com cada janela da imagem — exatamente a operação que estamos prestes a deduzir. Deslocar primeiro e comparar depois produz o mesmíssimo mapa que comparar primeiro e deslocar depois.

<!--en:4bcbf106-->
![Equivariância à translação. A entrada contém um patch de $2\times 2$ formado por uns, e $f$ compara cada janela de $2\times 2$ com esse patch, de modo que a resposta vale 4 onde uma janela cobre todo o patch. Deslocar a entrada por $v = (3, 2)$ e depois aplicar $f$ (linha inferior) produz o mesmo mapa que aplicar $f$ e depois deslocar a resposta (coluna direita).](../img/why-conv-equivariance.svg)

<!--en:62983fa5-->
Observe a clara divisão de tarefas: a *equivariância* preserva *onde* um padrão aparece, enquanto a *invariância* descarta a localização. Um detector de Waldo deve ser equivariante para que seu mapa de pontuações acompanhe Waldo pela cena; responder à pergunta de sim ou não “Waldo está nesta imagem?” deve ser invariante, o que se obtém ao final agregando o mapa equivariante no espaço (por exemplo, tomando seu máximo).

<!--en:173ce326-->
## Restrições sobre a Camada Totalmente Conectada

<!--en:687768a8-->
Ambas as restrições tornam-se cristalinas em uma dimensão, na qual podemos desenhar toda a matriz de pesos. Considere um sinal de oito amostras $x_0, \ldots, x_7$ mapeado por uma camada totalmente conectada em oito unidades ocultas, $h_i = u_i + \sum_k W_{i,k} x_k$. Sua matriz de pesos de $8 \times 8$ possui 64 elementos independentes, exibidos no painel (a) da :numref:`fig_why_conv_weight_sharing`.

<!--en:7c15e517-->
![Pesos de uma camada linear que mapeia um sinal unidimensional de 8 amostras (colunas) em 8 unidades ocultas (linhas). Cores iguais representam pesos iguais; branco indica zero. (a) Totalmente conectada: todos os pesos são livres. (b) Equivariante à translação: um peso depende apenas do deslocamento entre entrada e saída, de modo que a matriz é constante ao longo de cada diagonal. (c) Equivariante e local: apenas os deslocamentos $-1$, $0$ e $1$ possuem pesos não nulos.](../img/why-conv-weight-sharing.svg)

<!--en:50da4510-->
O que a equivariância à translação impõe sobre $\mathbf{W}$? Ignorando os vieses por um instante (nossa demonstração abaixo mostra que todos os vieses devem coincidir), forneça um impulso unitário com um único 1 na amostra $k$: a camada produz a coluna $k$ de $\mathbf{W}$. Desloque esse impulso para $k + 1$, e a camada produzirá a coluna $k + 1$. A equivariância exige que a coluna $k + 1$ seja igual à coluna $k$ deslocada uma linha para baixo, isto é, $W_{i+1, k+1} = W_{i, k}$. Consequentemente, $\mathbf{W}$ deve ser constante ao longo de cada diagonal (uma matriz de *Toeplitz*), como no painel (b). Cada diagonal corresponde a um único deslocamento relativo $a = k - i$, reduzindo 64 pesos livres a apenas 15 (deslocamentos de $-7$ a $7$).

<!--en:d1306670-->
A localidade elimina quase todos esses 15 pesos restantes. Restringir cada unidade oculta a observar apenas vizinhos dentro da distância 1 zera todos os deslocamentos fora de $\{-1, 0, 1\}$, deixando apenas 3 pesos compartilhados repetidos ao longo de todas as linhas no painel (c). A camada agora varre um pequeno modelo de 3 pesos por todo o sinal. Essa é toda a dedução em miniatura; passar para imagens 2D apenas adiciona um segundo índice espacial.

<!--en:c40f013b-->
Para imagens, tanto a entrada $\mathbf{X}$ quanto a representação oculta $\mathbf{H}$ são grades bidimensionais, com o pixel de entrada $[\mathbf{X}]_{k,l}$ em $(k, l)$ e a unidade oculta $[\mathbf{H}]_{i,j}$ em $(i, j)$. Conectar cada unidade oculta a cada pixel transforma os pesos em um tensor de quarta ordem $\mathsf{W}$ acompanhado de uma matriz de vieses $\mathbf{U}$:

<!--en:509475b9-->
Como ambas as restrições dependem de onde um pixel está *em relação* à unidade oculta $(i, j)$, reindexamos pelos deslocamentos $a = k - i$ e $b = l - j$, definindo $[\mathsf{V}]_{i, j, a, b} = [\mathsf{W}]_{i, j, i+a, j+b}$:

<!--en:82c1d42a-->
Aqui $a$ e $b$ percorrem deslocamentos positivos e negativos. Essa reindexação é puramente cosmética: estamos apenas lendo $\mathsf{W}$ ao longo de suas diagonais sem reduzir parâmetros ainda. Em uma imagem de $1000 \times 1000$ mapeada para uma grade oculta de $1000 \times 1000$, essa única camada ainda exige $10^6 \times 10^6 = 10^{12}$ pesos.

<!--en:c60a638e-->
### Equivariância à Translação

<!--en:4b50c132-->
Assim como em uma dimensão, uma camada da forma da :eqref:`eq_mlp_fourth_order` é equivariante à translação se e somente se seus pesos e seu viés independem da posição $(i, j)$. Verificar que pesos compartilhados implicam equivariância leva uma única linha; a recíproca é o que torna a convolução inevitável, pois a equivariância não deixa nenhuma outra opção linear.

<!--en:4758f4ad-->
Para tratar as fronteiras de forma limpa (onde um deslocamento empurra pixels para fora da borda de um quadro finito), mergulhamos a imagem em uma grade infinita preenchida com zeros fora de seu suporte, de modo que nenhuma informação jamais saia da grade. Em imagens finitas, a equivariância vale estritamente longe das bordas, detalhe que abordamos na :numref:`sec_padding`.

<!--en:227468d0-->
**Proposição.** Sejam a entrada (com uma quantidade finita de pixels não nulos) e a representação oculta definidas na grade infinita. A camada da :eqref:`eq_mlp_fourth_order` é equivariante à translação para todo deslocamento $v$ se e somente se existem um escalar $u$ e uma matriz $\mathbf{K}$ tais que $[\mathbf{U}]_{i,j} = u$ e $[\mathsf{V}]_{i,j,a,b} = [\mathbf{K}]_{a,b}$ para todos $i, j, a, b$.

<!--en:80c83d83-->
**Demonstração.** Se nem os pesos nem o viés dependem de $(i, j)$, então deslocar a entrada por $v$ desloca diretamente a saída por $v$:

<!--en:df55eda6-->
Reciprocamente, suponha que a camada seja equivariante. A imagem inteiramente nula é invariante sob qualquer deslocamento e é mapeada em $\mathbf{U}$, forçando $\mathbf{U} = T_v \mathbf{U}$ para todo $v$; logo, o viés deve ser uma constante $u$. Subtrair $u$ de ambos os lados mostra que a parte linear isolada também é equivariante. Forneça uma imagem com um único 1 em $(k, l)$ e zeros nas demais posições: sua resposta em $(i, j)$ é $[\mathsf{W}]_{i,j,k,l}$. Deslocar esse impulso por $v$ move-o para $(k + v_1, l + v_2)$, e a equivariância exige $[\mathsf{W}]_{i, j, k+v_1, l+v_2} = [\mathsf{W}]_{i-v_1, j-v_2, k, l}$. Tomar $(k, l) = (a, b)$ e $v = (i, j)$ resulta em $[\mathsf{V}]_{i,j,a,b} = [\mathsf{W}]_{i,j,i+a,j+b} = [\mathsf{W}]_{0,0,a,b}$, que independe de $(i, j)$. $\blacksquare$

<!--en:159b4f9b-->
Em suma, sondar a camada com um único pixel brilhante força todas as posições a compartilharem exatamente os mesmos pesos, reduzindo a camada a

<!--en:f4f8e981-->
Cada unidade oculta passa agora a aplicar o mesmo padrão $\mathbf{K}$ centrado em suas próprias coordenadas. Em uma imagem de $1000 \times 1000$ preenchida com zeros, apenas os deslocamentos $a, b \in [-999, 999]$ chegam a tocar um pixel não nulo, reduzindo $10^{12}$ pesos para $1999^2 \approx 4 \times 10^6$.

<!--en:5d2de8a7-->
### Localidade

<!--en:c55c08b0-->
Quatro milhões de pesos para um único filtro ainda são pesos demais, e a maioria deles conecta uma unidade oculta a pixels do outro lado da imagem. Impor *localidade* (exigindo que $[\mathbf{H}]_{i,j}$ dependa apenas de pixels a distância máxima $\Delta$ ao longo de cada eixo) define $[\mathbf{K}]_{a, b} = 0$ sempre que $|a| > \Delta$ ou $|b| > \Delta$, resultando em

<!--en:76bc2a3e-->
Cada unidade oculta calcula agora uma soma ponderada sobre uma janela local de $(2\Delta+1) \times (2\Delta+1)$ centrada em $(i, j)$, usando apenas $(2\Delta+1)^2$ pesos compartilhados e um viés: 9 pesos para $\Delta = 1$ (uma janela de $3 \times 3$), ou 121 para $\Delta = 5$. Como $\Delta$ costuma ser bem menor que 10, poucas dezenas ou centenas de pesos substituem $4 \times 10^6$ mantendo a resolução espacial completa do mapa oculto.

<!--en:cc0521a8-->
A :eqref:`eq_conv-layer` define uma *camada convolucional*, o bloco construtivo das *redes neurais convolucionais* (CNNs). A matriz compartilhada $\mathbf{K}$ é chamada de *kernel de convolução* ou *filtro*. Entre os primeiros pioneiros do compartilhamento espacial e temporal de pesos estiveram as redes neurais com atraso no tempo para reconhecimento de fala :cite:`Waibel.Hanazawa.Hinton.ea.1989` e as redes invariantes a deslocamentos de :citet:`Zhang.ea.1988`.

<!--en:1eac75f5-->
De forma crucial, a contagem de parâmetros caiu de $10^{12}$ para $(2\Delta + 1)^2$ ao restringir a classe de hipóteses a mapeamentos locais e equivariantes à translação. Esse *viés indutivo* incorporado (:numref:`sec_generalization_deep`) melhora drasticamente a eficiência amostral sempre que as características são locais e independentes de posição (como bordas e texturas), embora uma única camada não consiga distinguir patches idênticos apenas pela posição absoluta (por exemplo, um olho perto do topo de uma foto de passaporte versus uma narina mais abaixo). Empilhar múltiplas camadas com não linearidades permite que unidades mais profundas integrem contexto sobre regiões progressivamente mais amplas.

<!--en:e5caaa8c-->
## Convolução e Correlação Cruzada

<!--en:2685cbd7-->
A rigor, o nome “convolução” em aprendizado profundo é uma leve impropriedade terminológica. Na matemática, a *convolução* discreta de duas funções 1D é $(f * g)(i) = \sum_a f(a) g(i-a)$ (com uma integral em $\mathbb{R}^d$), medindo a sobreposição entre $f$ e uma cópia *invertida* e deslocada de $g$. Em duas dimensões,

<!--en:6d41e24f-->
Compare isso com a :eqref:`eq_conv-layer`, que indexa $\mathbf{X}$ em $(i + a, j + b)$ em vez de $(i - a, j - b)$. Substituindo $a$ por $-a$ e $b$ por $-b$, vemos que a :eqref:`eq_conv-layer` é a convolução matemática de $\mathbf{X}$ com o kernel invertido $[\mathbf{K}']_{a,b} = [\mathbf{K}]_{-a,-b}$:

<!--en:dc12f185-->
A inversão espelha o kernel ao longo de ambos os eixos, de modo que seu peso superior esquerdo passa a ser o inferior direito (:numref:`fig_conv_flipped_kernel`).

<!--en:80c9ec72-->
![Um kernel $\mathbf{K}$ de $3 \times 3$ e sua cópia invertida $\mathbf{K}'$, com linhas e colunas indexadas pelos deslocamentos $a$ e $b$. A inversão espelha ambos os eixos: os dois pesos sombreados passam dos deslocamentos $(-1, -1)$ e $(-1, 0)$ para $(1, 1)$ e $(1, 0)$. A correlação cruzada com $\mathbf{K}$ é a convolução com $\mathbf{K}'$.](../img/conv-flipped-kernel.svg)

<!--en:5ee1bcc7-->
A operação sem inversão chama-se propriamente *correlação cruzada*. Como os kernels de uma CNN são aprendidos a partir dos dados, a distinção não tem nenhum efeito sobre o poder expressivo: uma camada que calcula a correlação cruzada com $\mathbf{K}$ aprende exatamente a mesma família de funções que uma camada que convolui com $\mathbf{K}'$. Os frameworks de aprendizado profundo calculam a correlação cruzada e a chamam de convolução, e seguimos essa convenção padrão ao longo de todo este livro.

<!--en:a2c36647-->
## Canais

<!--en:2da7a27a-->
Até aqui tratamos tanto as entradas quanto os mapas ocultos como grades únicas em tons de cinza. Fotografias coloridas reais têm três valores de intensidade por pixel (vermelho, verde e azul), de modo que uma imagem é um tensor de terceira ordem $\mathsf{X}$ de forma $3 \times \textrm{height} \times \textrm{width}$ com elementos $[\mathsf{X}]_{c,i,j}$. O eixo inicial de *canais* associa um vetor de características a cada pixel espacial, e um kernel soma tanto sobre a janela espacial local quanto sobre todos os canais de entrada.

<!--en:054e1f79-->
De modo igualmente importante, um único kernel produz apenas um único mapa de resposta (como o mapa de pontuação do Waldo na :numref:`fig_waldo_mask`), capturando apenas um padrão visual. Representações visuais ricas exigem detectar muitos padrões em paralelo (bordas orientadas, cantos, contrastes de cor, texturas), de modo que a representação oculta $\mathsf{H}$ também se torna um tensor de terceira ordem empilhado ao longo de um eixo de *canais de saída*. Cada canal de saída $o$ tem sua própria fatia de kernel aprendida e seu viés $u_o$, transformando $\mathsf{K}$ em um tensor de quarta ordem:

<!--en:65beb6c1-->
Aqui $c$ indexa os canais de entrada e $o$ indexa os canais de saída; mantemos essa convenção de canal de saída antes do de entrada ao longo de todo o capítulo. Como cada canal de saída mapeia onde uma determinada característica aprendida ocorre na grade, os canais ocultos também são chamados de *mapas de características*, e toda a pilha alimenta a camada seguinte. Com $c_\textrm{i}$ canais de entrada e $c_\textrm{o}$ canais de saída, a camada requer $(2\Delta+1)^2 c_\textrm{i} c_\textrm{o}$ pesos e $c_\textrm{o}$ vieses. Uma camada $3 \times 3$ que mapeia uma imagem RGB em 64 mapas de características tem, portanto, apenas $9 \cdot 3 \cdot 64 + 64 = 1{,}792$ parâmetros, de forma completamente independente da resolução da imagem.

<!--en:be185e73-->
![Um detector do Waldo: a resposta de um kernel que corresponde ao Waldo apresenta picos em sua localização (imagem cedida por William Murphy (Infomatique)).](../img/waldo-mask.jpg)

<!--en:daa61dce-->
Nada nessa dedução está restrito a duas dimensões: exatamente a mesma lógica produz convoluções 1D que deslizam sobre amostras de áudio ou tokens de texto, e convoluções 3D que deslizam sobre quadros de vídeo ou exames médicos volumétricos.

<!--en:904f7cf3-->
A :eqref:`eq_conv-layer-channels` é a base para o restante deste capítulo. Como a deduzimos em uma grade infinita idealizada, restam três questões práticas: lidar com bordas finitas da imagem, expandir a região da imagem que unidades mais profundas conseguem enxergar e agregar mapas de características espaciais em uma única decisão em nível de imagem (como saber se o Waldo aparece *em algum lugar* da cena). Antes disso, porém, damos vida à :eqref:`eq_conv-layer` em código.

<!--en:30ac03ff-->
## Resumo

<!--en:e36b09e5-->
Achatar uma imagem em um vetor não estruturado torna as camadas densas intratavelmente grandes ($10^{12}$ pesos para mapear uma imagem de um megapixel em uma grade oculta de mesmo tamanho). Duas hipóteses naturais sobre imagens reduzem essa contagem a poucas centenas: a *equivariância à translação* força cada posição espacial a compartilhar um único kernel (como demonstrado na grade infinita), e a *localidade* restringe esse kernel a uma pequena janela. A camada resultante calcula a correlação cruzada (universalmente chamada de convolução em aprendizado profundo), e empilhar múltiplos canais de entrada e de saída permite que uma única camada detecte muitos padrões visuais simultaneamente enquanto mantém a contagem de parâmetros independente do tamanho da imagem. Esses ganhos decorrem diretamente do viés indutivo: uma camada convolucional abre mão de mapeamentos arbitrários dependentes de posição em troca de forte generalização em dados espacialmente estruturados.

<!--en:2294243a-->
## Exercícios

<!--en:994fc53e-->
1. **Compartilhamento de pesos em um anel.** Repita o argumento da
   :numref:`fig_why_conv_weight_sharing` para um sinal de quatro amostras em uma
   grade periódica, na qual a amostra após a última volta a ser a primeira,
   de modo que um deslocamento não perde nada.
    1. Forneça à camada um único 1 em cada amostra por vez e escreva a
       matriz de pesos $4 \times 4$ de uma camada equivariante à translação. Quantos
       pesos livres ela possui? Compare com os
       $2 \cdot 4 - 1 = 7$ deslocamentos de quatro amostras cercadas por zeros.
    1. Imponha localidade com deslocamentos $-1$, $0$ e $1$. Quais elementos da
       matriz são não nulos, e quais deles não têm correspondente no
       painel (c) da figura?

<!--en:21deb4f8-->
2. **Comutatividade da convolução.**
    1. Prove que a convolução da :eqref:`eq_2d-conv-discrete` é
       comutativa, isto é, $f * g = g * f$.
    1. Defina a correlação cruzada
       $(f \star g)(i, j) = \sum_a \sum_b f(i+a, j+b)\, g(a, b)$, a
       operação da :eqref:`eq_conv-layer` com entrada $f$ e kernel $g$. Expresse $(g \star f)(i, j)$
       em termos dos valores de $f \star g$ e decida, a partir dessa expressão,
       se a correlação cruzada é comutativa.

<!--en:7773c061-->
3. **Convoluções para áudio.** Dados de áudio costumam ser representados como uma
   sequência unidimensional de amostras.
    1. Deduza o análogo unidimensional da :eqref:`eq_conv-layer`.
    1. Cite uma tarefa de áudio para a qual uma camada local e
       equivariante à translação no tempo é adequada, e outra para a qual
       não é. Justifique cada escolha.
    1. Um espectrograma representa uma gravação como um array bidimensional
       cujos eixos são tempo e frequência, com a frequência em escala
       linear em hertz. Para cada eixo, indique se a equivariância à translação
       é uma suposição razoável e justifique sua resposta com base no efeito que
       um deslocamento ao longo desse eixo produz no som. Em seguida, responda
       à mesma pergunta para um eixo de frequência em escala logarítmica.

<!--en:68319090-->
4. **Equivariância versus invariância.** Um classificador convolucional calcula
   mapas de características $h(\mathsf{X})$ com camadas empilhadas da
   :eqref:`eq_conv-layer-channels` intercaladas com não linearidades e, em seguida,
   uma predição $g(h(\mathsf{X}))$ com uma cabeça $g$.
    1. Suponha uma grade periódica, que se fecha nas bordas de modo que a coluna após
       a última volta a ser a primeira; nela, $h$ é equivariante à translação
       pelo argumento da proposição. Seja $g$ a operação que calcula a média de cada canal de $h(\mathsf{X})$ sobre todas as posições.
       Usando a :eqref:`eq_equivariance_invariance`, mostre que a predição
       é invariante à translação.
    1. Uma imagem mostra um único dígito em uma das nove células de uma
       grade $3 \times 3$, e a tarefa é identificar a célula. Explique por que
       o classificador da primeira parte não consegue resolver essa tarefa. Descreva
       uma cabeça $g$ que a resolva a partir dos mesmos mapas de características
       $h(\mathsf{X})$.

<!--en:a755c6d5-->
5. **Equivariância à rotação.** ● A proposição desta seção deduziu o
   compartilhamento de pesos a partir da equivariância a deslocamentos. Faça a mesma pergunta para rotações.
   Na grade infinita da proposição, seja $R$ a rotação de uma imagem por
   $90^\circ$ em torno da origem,
   $[R\mathbf{X}]_{i,j} = [\mathbf{X}]_{-j,i}$.
    1. Mostre que a camada convolucional da :eqref:`eq_conv-layer` satisfaz
       $f(R\mathbf{X}) = R f(\mathbf{X})$ para toda imagem $\mathbf{X}$ se,
       e somente se, $[\mathbf{K}]_{a,b} = [\mathbf{K}]_{-b,a}$ para todos os
       deslocamentos $(a, b)$.
    1. Para $\Delta = 1$, quantos pesos livres um kernel desse tipo possui?
       Mostre que sua resposta a uma imagem não muda quando a imagem
       é rotacionada por $90^\circ$ em torno do pixel avaliado, de modo que ele
       não consegue distinguir uma borda vertical de uma horizontal.
    1. Em vez de restringir um único kernel, use quatro canais de saída cujos
       kernels são cópias de um kernel irrestrito $\mathbf{K}$, rotacionadas
       por $0^\circ$, $90^\circ$, $180^\circ$ e $270^\circ$. Mostre que
       rotacionar a entrada rotaciona cada mapa de saída e permuta ciclicamente
       os quatro canais. O que essa camada preserva que o kernel restrito
       da primeira parte perde?

<!--en:ad409fba-->
[Discussões](https://d2l.discourse.group/t/64)

<!--en:23eb38f8-->
De Camadas Totalmente Conectadas a Convoluções<br>**equivariância à translação · localidade · compartilhamento de pesos · correlação cruzada · canais**

<!--en:3b89280e-->
::: {.slide title="Por Que Camadas Densas Falham em Imagens de Alta Resolução"}

<!--en:c1155a99-->
[O Gargalo de Escalonamento]{.kicker}

<!--en:3a97f384-->
- **Explosão quadrática todos-para-todos:** mapear uma imagem de $1000 \times 1000$ em uma grade oculta do mesmo tamanho exige $10^{12}$ pesos (**4 TB** em escala de cinza, **36 TB** em RGB).

<!--en:87917efb-->
- **Mesmo projeções estreitas falham:** projetar um quadro RGB de 1 MP em apenas 300 unidades ocultas exige $9 \times 10^8$ pesos (**3.6 GB**).

<!--en:a642b4ad-->
- **Causa raiz:** camadas densas atribuem pesos distintos a cada par de coordenadas entrada–saída e ignoram a proximidade espacial 2D.

<!--en:aae17c5f-->
::: {.slide title="A Percepção Visual Apoia-se em Duas Simetrias Espaciais"}

<!--en:50ccdc3d-->
[A Intuição de “Onde Está Waldo”]{.kicker}

<!--en:5183f8a0-->
Encontrar um padrão alvo em uma cena visual carregada ilustra os dois princípios geométricos que regem as primeiras camadas de visão:

<!--en:51cf2a23-->
- **Aparência independente da posição:** a aparência de Waldo não depende de onde ele está, de modo que um único modelo local pode varrer todos os patches da cena.

<!--en:fa9adf73-->
- **Equivariância à translação:** deslocar a imagem de entrada desloca o mapa de respostas do detector exatamente pelo mesmo vetor.

<!--en:33378b1f-->
- **Localidade:** detectores iniciais de características precisam inspecionar apenas uma pequena vizinhança em torno de cada pixel, deixando que camadas mais profundas agreguem contexto global.

<!--en:cc3cedc3-->
::: {.slide title="Equivariância à Translação vs. Invariância à Translação"}

<!--en:00a942ee-->
[Formalizando Simetrias Espaciais]{.kicker}

<!--en:6794dc13-->
- **Operador de deslocamento $T_v$:** translada uma imagem por $v = (v_1, v_2)$, de modo que $[T_v \mathbf{X}]_{i,j} = [\mathbf{X}]_{i-v_1, j-v_2}$.

<!--en:05db6145-->
- **Equivariância ($f(T_v \mathbf{X}) = T_v f(\mathbf{X})$):** os mapas de características deslocam-se com a entrada, preservando *onde* os padrões ocorrem para localização.

<!--en:20bc109d-->
- **Invariância ($f(T_v \mathbf{X}) = f(\mathbf{X})$):** classificadores de imagem inteira agregam mapas equivariantes no espaço para que o rótulo final independa de deslocamentos.

<!--en:0a7c2355-->
::: {.slide title="Equivariância como um Diagrama Comutativo"}

<!--en:8b462a97-->
[Deslocar e Depois Filtrar Equivale a Filtrar e Depois Deslocar]{.kicker}

<!--en:b2560476-->
Quando $f$ pontua cada janela de $2 \times 2$ contra um patch de $2 \times 2$ formado por uns, ambos os caminhos pelo diagrama produzem exatamente a mesma grade de saída:

<!--en:a41b1c52-->
**Invariante de comutação:** deslocar a entrada por $v = (3, 2)$ e depois aplicar o filtro $f$ (caminho inferior) produz exatamente o mesmo mapa de respostas que aplicar $f$ primeiro e deslocar a saída por $v$ (caminho direito).

<!--en:bcda1502-->
::: {.slide title="Intuição em 1D: De 64 Pesos para 15, Depois para 3"}

<!--en:5df8652b-->
[Estrutura de Toeplitz e Localidade em 1D]{.kicker}

<!--en:8371d424-->
Em um sinal 1D de 8 amostras mapeado em 8 unidades ocultas ($h_i = u_i + \sum_k W_{i,k} x_k$), cada restrição geométrica enxuga a matriz de pesos $\mathbf{W}$ de $8 \times 8$:

<!--en:9fc3fee7-->
- **(a) Totalmente conectada (64 pesos):** cada elemento $W_{i,k}$ é independente.

<!--en:f27032e2-->
- **(b) Equivariante / Toeplitz (15 pesos):** deslocar um impulso unitário de $k$ para $k+1$ desloca a saída uma linha para baixo ($W_{i+1,k+1} = W_{i,k}$), tornando $\mathbf{W}$ constante ao longo de cada diagonal $a = k - i \in \{-7,\dots,7\}$.

<!--en:19279bc2-->
- **(c) Equivariante + local (3 pesos):** restringir cada unidade a vizinhos dentro da distância $\Delta = 1$ zera todas as diagonais com $|a| > 1$, deixando um único kernel de 3 pesos varrido ao longo de todas as linhas.

<!--en:80c82f1a-->
::: {.slide title="Reindexando uma Camada Densa 2D por Deslocamentos Relativos"}

<!--en:b43a1599-->
[De Tensores de Pesos 4D a Deslocamentos Espaciais]{.kicker}

<!--en:a1a9adfb-->
- **Mudança de variáveis:** substitua pelo deslocamento relativo $(a, b) = (k - i, l - j)$ e defina $[\mathsf{V}]_{i, j, a, b} = [\mathsf{W}]_{i, j, i+a, j+b}$.

<!--en:7f68aafc-->
- **Ainda sem redução:** a reindexação apenas lê $\mathsf{W}$ ao longo das diagonais espaciais ($10^{12}$ pesos livres até descartar a dependência em $(i,j)$).

<!--en:20da5483-->
::: {.slide title="Proposição: Pesos Compartilhados Implicam Equivariância"}

<!--en:6ad2acb3-->
[Demonstração de Suficiência na Grade Infinita]{.kicker}

<!--en:786a2fa5-->
- **Grade infinita preenchida com zeros:** garante que deslocamentos nunca cortem pixels não nulos em uma fronteira finita.

<!--en:d019a06a-->
- **Suficiência:** fixar $[\mathbf{U}]_{i,j} = u$ e $[\mathsf{V}]_{i,j,a,b} = [\mathbf{K}]_{a,b}$ faz $f$ comutar com todo deslocamento $T_v$.

<!--en:30b86525-->
::: {.slide title="Demonstração da Recíproca: Equivariância Força Compartilhamento de Pesos"}

<!--en:a1745b09-->
[Demonstração de Necessidade por Sondagem com Impulso Unitário]{.kicker}

<!--en:f574c4a1-->
- **1. Viés constante:** $T_v \mathbf{0} = \mathbf{0} \implies \mathbf{U} = T_v \mathbf{U}$, logo $[\mathbf{U}]_{i,j} = u$.

<!--en:46b9cb0b-->
- **2. Sondagem com impulso:** fornecer um único $1$ em $(k,l)$ e deslocar por $v = (i,j)$ força $[\mathsf{V}]_{i,j,a,b} = [\mathsf{W}]_{0,0,a,b} \equiv [\mathbf{K}]_{a,b}$.

<!--en:15bdabe2-->
- **Teorema da equivariância:** uma camada linear comuta com deslocamentos $\iff$ compartilha um único kernel $\mathbf{K}$ e um viés escalar $u$ ($10^{12} \to 4 \times 10^6$ pesos).

<!--en:f2e54e5e-->
::: {.slide title="Impondo Localidade para Obter a Camada Convolucional"}

<!--en:531bb03c-->
[Podando Deslocamentos Distantes para uma Janela $(2\Delta+1) \times (2\Delta+1)$]{.kicker}

<!--en:962baced-->
- **Janela local $|a|, |b| \le \Delta$:** zera deslocamentos distantes para que cada unidade inspecione apenas uma vizinhança $(2\Delta+1) \times (2\Delta+1)$.

<!--en:c8865c5f-->
- **Colapso de 11 ordens de grandeza:** para $\Delta = 1$ (kernel $3 \times 3$), $10^{12}$ pesos (**4 TB**) encolhem para apenas **9 pesos compartilhados** (**36 B**).

<!--en:10e6b66f-->
::: {.slide title="Viés Indutivo: Eficiência Amostral vs. Expressividade"}

<!--en:096cde0b-->
[O Que Ganhamos e do Que Abrimos Mão]{.kicker}

<!--en:5902303e-->
- **Eficiência amostral:** agregar evidências em todas as posições $H \times W$ evita sobreajuste em estruturas visuais locais e equivariantes a deslocamentos.

<!--en:35076420-->
- **Ponto cego de camada única:** pesos compartilhados não conseguem distinguir patches locais idênticos pela posição absoluta (por exemplo, um olho vs. uma narina).

<!--en:3060526f-->
- **Recuperação em profundidade:** empilhar camadas com não linearidades expande o campo receptivo para capturar a disposição global do objeto.

<!--en:17ef3020-->
::: {.slide title="Convolução Matemática vs. Correlação Cruzada"}

<!--en:e31fd85a-->
[Por Que as Bibliotecas de Aprendizado Profundo Omitem a Inversão do Kernel]{.kicker}

<!--en:d171eefe-->
- **Convenção de sinais:** a convolução matemática usa $(i-a, j-b)$; a correlação cruzada usa $(i+a, j+b)$.

<!--en:1e766698-->
- **Classe de hipóteses idêntica:** como $[\mathbf{K}']_{a,b} = [\mathbf{K}]_{-a,-b}$ é uma rotação de 180° de pesos aprendidos, os frameworks implementam a correlação cruzada e a chamam de camada convolucional.

<!--en:21c579c9-->
::: {.slide title="De Grades em Tons de Cinza a Tensores de Canais 3D"}

<!--en:b139de3c-->
[Entradas Multicanal e Mapas de Características]{.kicker}

<!--en:8e9fdf8c-->
Imagens reais carregam múltiplos valores por pixel (por exemplo, vermelho, verde e azul), e as camadas ocultas precisam detectar dezenas de padrões visuais distintos em paralelo:

<!--en:a13814a6-->
- **Tensor de entrada $\mathsf{X} \in \mathbb{R}^{c_\textrm{i} \times H \times W}$:** associa um vetor de dimensão $c_\textrm{i}$ a cada pixel espacial $(i, j)$ ($c_\textrm{i} = 3$ para RGB).

<!--en:d78a6236-->
- **Limitação de canal único:** um kernel produz apenas um mapa de pontuação (como o único mapa de ativação do Waldo à direita).

<!--en:a19d9807-->
- **Tensor de saída $\mathsf{H} \in \mathbb{R}^{c_\textrm{o} \times H \times W}$:** empilha $c_\textrm{o}$ **mapas de características** paralelos, cada um detectando um padrão aprendido diferente (bordas orientadas, contrastes de cor, texturas).

<!--en:be6bd6b3-->
::: {.slide title="O Kernel Convolucional 4D e a Contagem de Parâmetros"}

<!--en:0a4cbd46-->
[Conexões Todos-para-Todos entre Canais com Compartilhamento Espacial de Pesos]{.kicker}

<!--en:e8a33ab5-->
- **Kernel 4D $\mathsf{K} \in \mathbb{R}^{c_\textrm{o} \times c_\textrm{i} \times k_\textrm{h} \times k_\textrm{w}}$:** total de parâmetros $= c_\textrm{o} c_\textrm{i} k_\textrm{h} k_\textrm{w} + c_\textrm{o}$.

<!--en:b7d8816e-->
- **Independência de resolução:** uma camada $3 \times 3$ de RGB para 64 canais usa $1{,}792$ parâmetros tanto em imagens $28 \times 28$ quanto em imagens $4000 \times 4000$.

<!--en:4ea517b7-->
::: {.slide title="Convoluções Além de Imagens 2D: 1D, 2D e 3D"}

<!--en:6e5465b7-->
[O Mesmo Princípio de Simetria em Diferentes Modalidades]{.kicker}

<!--en:978fc8f2-->
- **Grades 1D, 2D e 3D:** equivariância + localidade produzem convoluções 1D no tempo $(c_\textrm{i}, T)$, 2D em imagens $(c_\textrm{i}, H, W)$ e 3D em vídeo/volumes $(c_\textrm{i}, D, H, W)$.

<!--en:773ee4fb-->
- **Quando a equivariância falha:** em um espectrograma com escala linear em Hz, deslocar a frequência altera as razões harmônicas — exigindo um eixo de frequência logarítmica (mel) antes de aplicar convoluções 2D.

<!--en:a4a422e7-->
::: {.slide title="Teste de Conceitos: Deduzindo e Contando Convoluções"}

<!--en:26a317d8-->
[Teste de Conceitos]{.kicker}

<!--en:e09e9983-->
Resolva estas três questões a partir dos primeiros princípios:

<!--en:ee05fe7a-->
1. **Colapso de pesos em 28×28:** em uma imagem de canal único $28 \times 28$ mapeada em uma grade $28 \times 28$, quantos pesos tem uma camada densa, quantos sobrevivem à equivariância à translação (com preenchimento de zeros fora do quadro) e quantos restam com uma janela local $5 \times 5$ ($\Delta = 2$)?

<!--en:80e529a3-->
2. **Resolução vs. parâmetros:** uma camada $3 \times 3$ mapeia $c_\textrm{i}=3$ em $c_\textrm{o}=64$ canais. Quantos parâmetros ela tem em uma imagem $224 \times 224$ em comparação com uma imagem $1024 \times 1024$? Compare com os $200{,}704$ pesos da primeira camada do nosso MLP para o Fashion-MNIST ($784 \to 256$).

<!--en:dcfaf507-->
3. **Anel com contorno periódico:** em um anel periódico 1D de 4 amostras (em que o índice 4 volta para 0), quantos pesos livres tem uma matriz equivariante $4 \times 4$ antes de impor localidade?

<!--en:382d96cc-->
**Respostas:**
(1) Densa: $784^2 = 614{,}656$; equivariante (deslocamentos $-27 \dots 27$): $55^2 = 3{,}025$; janela local $5 \times 5$: $25$ pesos ($+1$ viés).
(2) Ambas as resoluções usam $64 \times 3 \times 9 + 64 = 1{,}792$ parâmetros ($< 0.9\%$ da primeira camada do MLP).
(3) Exatamente $4$ pesos livres (uma matriz circulante na qual cada linha se desloca ciclicamente em 1, contra $2(4)-1 = 7$ em uma linha com preenchimento de zeros).

<!--en:ba43a2dd-->
::: {.slide title="Resumo e Principais Conclusões"}

<!--en:ce12e85f-->
[Síntese da Seção]{.kicker}

<!--en:39e6da9f-->
| Princípio / mecanismo | Forma matemática | Contagem de parâmetros ($c_\textrm{i} \to c_\textrm{o}$, grade $H \times W$) | Papel no aprendizado profundo |

<!--en:f859eddc-->
| **Camada densa em grade 2D** | $[\mathbf{H}]_{i,j} = [\mathbf{U}]_{i,j} + \sum_{a,b} [\mathsf{V}]_{i,j,a,b}[\mathbf{X}]_{i+a,j+b}$ | $c_\textrm{o} c_\textrm{i} H^2 W^2 + c_\textrm{o} HW$ | Conexões espaciais arbitrárias; intratável em alta resolução |

<!--en:271fa928-->
| **Equivariância à translação** | $f(T_v \mathbf{X}) = T_v f(\mathbf{X}) \iff [\mathsf{V}]_{i,j,a,b} = [\mathbf{K}]_{a,b}$ | $c_\textrm{o} c_\textrm{i} (2H-1)(2W-1) + c_\textrm{o}$ | Compartilha pesos no espaço para que os mapas de características se movam com a entrada |

<!--en:33d2f4b2-->
| **Localidade ($\|a\|, \|b\| \le \Delta$)** | $[\mathbf{K}]_{a,b} = 0$ fora de $(2\Delta+1) \times (2\Delta+1)$ | $c_\textrm{o} c_\textrm{i} (2\Delta+1)^2 + c_\textrm{o}$ | Restringe cada unidade a vizinhanças locais; independente de $H, W$ |

<!--en:81a41628-->
| **Correlação cruzada vs. conv.** | $(\mathbf{X} \star \mathbf{K})_{i,j} = (\mathbf{K}' * \mathbf{X})_{i,j}$ | Idêntica | Indexação sem inversão $(i+a, j+b)$ implementada por todos os frameworks |

<!--en:1d647a79-->
**A seguir (§{sec_conv_layer}):** implementamos a correlação cruzada 2D em código, projetamos à mão e *aprendemos* um kernel detector de bordas via descida de gradiente, reformulamos a convolução como multiplicação de matrizes (*im2col*) e analisamos campos receptivos em múltiplas camadas.
