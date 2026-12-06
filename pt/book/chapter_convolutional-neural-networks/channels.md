<!--en:d4c58907-->
# Múltiplos Canais de Entrada e Múltiplos Canais de Saída

<!--en:7ff92f27-->
Até aqui, nossas convoluções mapearam uma única grade 2D para uma única grade 2D. Imagens reais e representações ocultas possuem múltiplos *canais* em ambos os lados: uma fotografia RGB é um tensor de $3 \times h \times w$ (exigindo comparações entre canais para detectar uma fronteira vermelho sobre verde de mesma luminância), e uma camada oculta extrai dezenas ou centenas de mapas de características distintos em paralelo.

<!--en:117785bc-->
Como deduzido na :numref:`sec_why-conv`, uma camada com $c_\textrm{i}$ canais de entrada e $c_\textrm{o}$ canais de saída mantém um kernel de $c_\textrm{i} \times k_\textrm{h} \times k_\textrm{w}$ por canal de saída, realizando correlação cruzada ao longo de todos os canais de entrada e somando os resultados. Nesta seção, implementamos convoluções multicanal, contabilizamos seus custos de parâmetros, FLOPs e memória de ativação (governados pelo produto $c_\textrm{i} c_\textrm{o}$) e introduzimos convoluções de gargalo de $1 \times 1$.

<!--en:c36b8301-->
## Múltiplos Canais de Entrada

<!--en:df7b8e0b-->
Comecemos pelo lado da entrada. Quando a entrada contém $c_\textrm{i}$ canais, o kernel precisa fornecer um filtro de $k_\textrm{h}\times k_\textrm{w}$ para cada canal de entrada, produzindo um tensor de kernel de terceira ordem com forma $c_\textrm{i}\times k_\textrm{h}\times k_\textrm{w}$. Aplicamos correlação cruzada a cada canal de entrada $\mathbf{X}_c$ com sua fatia correspondente do kernel $\mathbf{K}_c$ usando correlação cruzada bidimensional (:numref:`sec_conv_layer`, calculada por `corr2d`) e somamos as $c_\textrm{i}$ grades intermediárias:

<!--en:acfd3e45-->
Cada elemento da saída bidimensional resultante é, portanto, uma soma ponderada sobre a mesma janela espacial ao longo de todos os canais de entrada, combinando $c_\textrm{i} k_\textrm{h} k_\textrm{w}$ produtos escalares. A :numref:`fig_conv_multi_in` ilustra esse cálculo para dois canais de entrada, nos quais o elemento sombreado superior esquerdo da saída é igual a $(1\times1+2\times2+4\times3+5\times4)+(0\times0+1\times1+3\times2+4\times3)=56$.

<!--en:9bf57c84-->
![Correlação cruzada com dois canais de entrada: uma correlação cruzada por canal e depois uma soma.](../img/conv-multi-in.svg)

<!--en:2cb504fd-->
Somar entre canais é exatamente o que permite a um kernel comparar informações transportadas por canais diferentes, como a cor. Considere um kernel de $1\times 1$ com peso $+1$ no canal vermelho e $-1$ no canal verde: em cada pixel ele calcula vermelho menos verde, produzindo valores positivos em regiões vermelhas, valores negativos em regiões verdes e zero em regiões cinza neutras independentemente do brilho. Onde quer que seu sinal mude entre pixels adjacentes, uma região vermelha encontra uma verde, mesmo que ambas tenham luminância idêntica — caso em que um filtro de brilho em escala de cinza não veria borda alguma.

<!--en:28706580-->
Implementar a correlação cruzada com múltiplas entradas traduz a fórmula diretamente para Python: chamamos `corr2d` uma vez por canal e somamos os resultados.

<!--en:c6e41198-->
Verifiquemos a implementação nos tensores de entrada e de kernel da :numref:`fig_conv_multi_in`; o elemento superior esquerdo da saída deve ser 56.

<!--en:cbcc9b57-->
## Múltiplos Canais de Saída

<!--en:f137bf78-->
Não importa quantos canais de entrada leia, um único kernel de múltiplas entradas produz apenas um *mapa de características* bidimensional (:numref:`subsec_why-conv-channels`). Para extrair $c_\textrm{o}$ mapas de características distintos simultaneamente, uma camada convolucional mantém $c_\textrm{o}$ kernels desse tipo, cada um de forma $c_\textrm{i}\times k_\textrm{h}\times k_\textrm{w}$. Empilhá-los ao longo de um novo eixo produz um tensor de kernel de quarta ordem com forma $c_\textrm{o}\times c_\textrm{i}\times k_\textrm{h}\times k_\textrm{w}$, em que o canal de saída $o$ é dado por

<!--en:2c0b4ddd-->
Observe que cada canal de saída se conecta a *todos* os canais de entrada por meio de sua própria fatia $\mathbf{K}_{o,c}$ de $k_\textrm{h}\times k_\textrm{w}$; esse acoplamento denso todos-para-todos entre canais é o principal responsável pelo custo computacional da camada. Somar um viés escalar $u_o$ por canal de saída recupera a camada convolucional multicanal deduzida na :numref:`sec_why-conv`. Em arquiteturas típicas de CNN, o número de canais cresce conforme a resolução espacial diminui via strides ou pooling, trocando a disposição espacial fina por descrições de características mais ricas e aprendidas em conjunto em cada posição.

<!--en:7cadb75c-->
O Gluon armazena kernels com canais primeiro na forma $(c_\textrm{o}, c_\textrm{i}, k_\textrm{h}, k_\textrm{w})$.

<!--en:c92f279b-->
O PyTorch armazena kernels com canais primeiro na forma $(c_\textrm{o}, c_\textrm{i}, k_\textrm{h}, k_\textrm{w})$.

<!--en:eda768f2-->
O Keras armazena kernels com canais por último na forma $(k_\textrm{h}, k_\textrm{w}, c_\textrm{i}, c_\textrm{o})$.

<!--en:034fcca0-->
O Flax armazena kernels com canais por último na forma $(k_\textrm{h}, k_\textrm{w}, c_\textrm{i}, c_\textrm{o})$.

<!--en:95ef245a-->
Para implementar a correlação cruzada com múltiplos canais de saída, iteramos sobre os kernels de saída, aplicamos `corr2d_multi_in` a cada um e empilhamos os mapas de características resultantes ao longo do eixo 0.

<!--en:09d93357-->
Testemos essa função empilhando `K`, `K + 1` e `K + 2` em um tensor de kernel com três canais de saída.

<!--en:560c5457-->
Aplicar `corr2d_multi_in_out` à nossa entrada `X` de dois canais e ao kernel empilhado `K` de $3 \times 2 \times 2 \times 2$ produz um tensor de saída de três canais com forma $(3, 2, 2)$.

<!--en:51ee9067-->
O primeiro canal de saída coincide com nosso resultado anterior porque seu kernel é o `K` original. Podemos verificar o segundo canal por cálculo mental: somar 1 a cada peso do kernel aumenta cada elemento da saída pela soma de todos os elementos em sua janela receptiva ao longo de ambos os canais de entrada. Para a janela superior esquerda essa soma é 20, logo o segundo canal começa em $56 + 20 = 76$.

<!--en:b34f2951-->
### Parâmetros e Custo

<!--en:0c564b8d-->
Adicionar canais confere poder expressivo a uma rede, mas também amplia rapidamente o uso de memória e o processamento. Incluindo um viés escalar por canal de saída, uma camada convolucional contém

<!--en:8d9a71a1-->
parâmetros aprendíveis. Perto da entrada de uma rede, esse número é modesto: a camada de $3\times 3$ que mapeia 3 canais RGB para 64 canais na :numref:`sec_why-conv` possui apenas 1792 parâmetros. Mais ao fundo na rede, porém, a contagem de canais fica grande: uma camada de $3\times 3$ que mapeia 256 canais para 256 canais exige 589 824 pesos mais 256 vieses.

<!--en:2827b201-->
Quanto ao custo computacional, cada elemento de saída requer uma multiplicação-adição para cada peso em seu canal de saída ($c_\textrm{i} k_\textrm{h} k_\textrm{w}$ ao todo). Ao longo de um mapa de características de saída com tamanho espacial $h_\textrm{o}\times w_\textrm{o}$ e $c_\textrm{o}$ canais de saída, a camada realiza

<!--en:4acec263-->
multiplicações-adições. Aplicada a um mapa de características de $56\times 56$, nossa camada de 256 para 256 canais executa $56^2\cdot 589{,}824 \approx 1.8\times 10^9$ multiplicações-adições para uma única imagem. Tanto a contagem de parâmetros quanto o custo aritmético escalonam com o produto $c_\textrm{i} c_\textrm{o}$, o que significa que dobrar a largura de todas as camadas quadruplica ambos. Como os mesmos pesos são reutilizados em todas as posições espaciais, o custo aritmético também escalona diretamente com a área de saída $h_\textrm{o} w_\textrm{o}$.

<!--en:25258d98-->
Um terceiro custo de recursos é igualmente importante durante o treinamento, mas facilmente negligenciado: a *memória de ativação*. Para calcular gradientes na passagem reversa, o framework precisa reter as ativações de saída de cada camada, armazenando $h_\textrm{o} w_\textrm{o} c_\textrm{o}$ números por exemplo de treinamento (:numref:`subsec_memory_during_training`). Diferentemente da memória de parâmetros, a memória de ativação é maior nas *primeiras* camadas, nas quais a resolução espacial é máxima mesmo que a contagem de parâmetros seja minúscula. Por exemplo, uma camada de 3 para 64 canais que produz uma saída de $224\times 224$ precisa manter em cache $224^2\cdot 64 \approx 3.2\times 10^6$ ativações por exemplo, quase duas mil vezes mais números do que seus 1792 parâmetros.

<!--en:b8045b4b-->
## A Convolução $1\times 1$

<!--en:f9996044-->
À primeira vista, uma convolução de $1\times 1$ ($k_\textrm{h} = k_\textrm{w} = 1$) pode parecer inútil: como sua janela espacial cobre apenas um único pixel, ela não consegue detectar bordas, cantos ou qualquer outro padrão que abranja posições vizinhas. Quando múltiplos canais estão presentes, contudo, ela realiza uma operação muito útil, tal como nosso filtro de cor vermelho menos verde fez anteriormente. Em cada coordenada espacial $(i, j)$, uma convolução de $1\times 1$ multiplica o vetor de canais de dimensão $c_\textrm{i}$ por uma matriz de pesos compartilhada de $c_\textrm{o}\times c_\textrm{i}$ para produzir um vetor de saída de dimensão $c_\textrm{o}$. Em outras palavras, ela atua como uma camada totalmente conectada aplicada de forma independente em cada pixel com pesos compartilhados entre todas as posições espaciais. A :numref:`fig_conv_1x1` ilustra uma convolução de $1\times 1$ que mapeia 3 canais de entrada para 2 canais de saída mantendo altura e largura intactas.

<!--en:331016e1-->
![Uma convolução de $1\times 1$ com três canais de entrada e dois canais de saída. Cada elemento de saída é uma combinação linear dos elementos de entrada na mesma posição.](../img/conv-1x1.svg)

<!--en:18b53dd9-->
Como exatamente o mesmo mapeamento linear é aplicado em cada pixel, podemos calcular toda a convolução de $1\times 1$ com uma única multiplicação de matrizes: remodelamos a entrada em uma matriz de $c_\textrm{i}\times hw$, multiplicamos à esquerda pela matriz de kernel de $c_\textrm{o}\times c_\textrm{i}$ e remodelamos a saída de volta para $(c_\textrm{o}, h, w)$.

<!--en:acf19fca-->
Verifiquemos em entradas aleatórias que essa formulação por multiplicação de matrizes concorda com `corr2d_multi_in_out`.

<!--en:cb5fbe75-->
Como esperado, os dois resultados coincidem a menos do erro de arredondamento em ponto flutuante.

<!--en:3bc0704b-->
Por que convoluções de $1\times 1$ são tão onipresentes em arquiteturas modernas? Sua principal força está em ajustar de forma econômica a dimensionalidade dos canais para que convoluções espaciais custosas possam operar sobre representações mais estreitas. Voltemos à nossa camada de $3\times 3$ de 256 para 256 canais. Em vez de aplicar kernels de $3\times 3$ diretamente a todos os 256 canais, podemos usar uma convolução de $1\times 1$ para projetar 256 canais para 64, aplicar a convolução de $3\times 3$ ao longo desses 64 canais e usar uma segunda convolução de $1\times 1$ para expandir de volta para 256. Juntas, as três camadas utilizam apenas $16{,}384 + 36{,}864 + 16{,}384 = 69{,}632$ pesos em vez de $589{,}824$, uma redução de aproximadamente $8.5\times$ tanto em parâmetros quanto em multiplicações-adições. Um *gargalo* desse tipo restringe a mistura espacial intermediária a um subespaço de 64 canais, uma contrapartida que arquiteturas como a ResNet (:numref:`sec_resnet`) aceitam de bom grado em troca de muito mais profundidade. Colocar uma função de ativação após uma convolução de $1\times 1$ a transforma em um pequeno MLP não linear avaliado em cada pixel :cite:`Lin.Chen.Yan.2013`; sem não linearidade, convoluções lineares consecutivas simplesmente colapsariam em um único mapeamento linear.

<!--en:83ff5562-->
Dois outros mecanismos arquiteturais reduzem o fator $c_\textrm{i} c_\textrm{o}$ restringindo quais canais de entrada alimentam cada canal de saída: *convoluções agrupadas*, popularizadas pela ResNeXt (:numref:`subsec_resnext`), e *convoluções separáveis em profundidade*, que sustentam modelos móveis leves (:numref:`sec_depthwise_separable`). Introduziremos cada uma no próximo capítulo à medida que construirmos as arquiteturas baseadas nelas.

<!--en:83bd0b3f-->
Observe que os canais por si sós deixam inalterada uma propriedade básica: saídas convolucionais continuam se deslocando pixel a pixel sempre que a entrada se desloca. Na :numref:`sec_pooling`, introduzimos camadas de pooling para resumir vizinhanças locais e construir tolerância a pequenos deslocamentos espaciais.

<!--en:30ac03ff-->
## Resumo

<!--en:ecfa5438-->
Para lidar com entradas multicanal, uma camada convolucional aplica correlação cruzada a cada canal de entrada com seu próprio kernel espacial e soma os resultados, permitindo que um único filtro integre pistas entre canais, como a cor. Para produzir $c_\textrm{o}$ mapas de características de saída, a camada empilha $c_\textrm{o}$ kernels de múltiplas entradas desse tipo em um tensor de forma $c_\textrm{o}\times c_\textrm{i}\times k_\textrm{h}\times k_\textrm{w}$, incorrendo em $c_\textrm{o} c_\textrm{i} k_\textrm{h} k_\textrm{w} + c_\textrm{o}$ parâmetros e $h_\textrm{o} w_\textrm{o} c_\textrm{o} c_\textrm{i} k_\textrm{h} k_\textrm{w}$ multiplicações-adições (ambos proporcionais a $c_\textrm{i} c_\textrm{o}$), enquanto o treinamento também precisa armazenar $h_\textrm{o} w_\textrm{o} c_\textrm{o}$ ativações por exemplo. Uma convolução de $1\times 1$ atua como uma camada totalmente conectada compartilhada em cada pixel, permitindo que arquiteturas misturem canais e construam gargalos eficientes em parâmetros e computação.

<!--en:2294243a-->
## Exercícios

<!--en:4c55fece-->
1. **Composição de convoluções.** Duas camadas convolucionais com stride 1, sem preenchimento e sem não linearidade entre elas possuem kernels de forma $c_\textrm{m} \times c_\textrm{i} \times k_1 \times k_1$ e $c_\textrm{o} \times c_\textrm{m} \times k_2 \times k_2$.
    1. Prove que sua composição é uma única convolução e dê a forma de seu kernel.
    1. Compare o número de pesos do par com o da convolução única. Para qual largura intermediária $c_\textrm{m}$ o par é mais econômico?
    1. Como a :numref:`sec_conv_layer` mostrou, três kernels empilhados de canal único de $3 \times 3$ têm um campo receptivo de $7 \times 7$. Decida se todo kernel de canal único de $7 \times 7$ é a composição de três kernels de $3 \times 3$ e justifique a resposta.

<!--en:47dc79e1-->
1. **Três custos, três camadas.** Uma rede para imagens RGB de $224\times 224$ começa com quatro convoluções de $3\times 3$ com preenchimento 1: de 3 para 64 canais com stride 1, de 64 para 128 com stride 2, de 128 para 128 com stride 1 e de 128 para 256 com stride 2.
    1. Para cada camada, dê a forma de saída, o número de pesos, o número de multiplicações-adições por imagem e o número de valores de saída que o treinamento precisa manter para a passagem reversa.
    1. Qual camada tem mais pesos, qual realiza mais multiplicações-adições e qual mantém mais valores de saída? Explique por que essas são três camadas diferentes.
    1. As imagens são substituídas por imagens de $448\times 448$. Quais dos três custos mudam, e por qual fator?

<!--en:4917601d-->
1. [code] **im2col multicanal.** Estenda a matriz de patches da :numref:`subsec_conv_matmul` para vários canais de entrada e de saída. Reconstrua o `X` de dois canais da :numref:`fig_conv_multi_in` e o `K` de três canais de saída da :numref:`subsec_multi-output-channels`, já que células posteriores desta seção sobrescrevem ambos. Construa a matriz de patches, cujas linhas são patches de entrada de forma $c_\textrm{i} \times k_\textrm{h} \times k_\textrm{w}$ achatados nessa ordem, e organize `K` em uma matriz de kernel de $c_\textrm{i} k_\textrm{h} k_\textrm{w} \times c_\textrm{o}$ cujas linhas seguem a mesma ordem. Confirme que o produto delas, reorganizado na forma da saída, reproduz `corr2d_multi_in_out(X, K)`.

    *Adaptado de Simon Prince, [Understanding Deep Learning](https://udlbook.github.io/udlbook/), Problemas 10.6 e 10.7.*

<!--en:23645f35-->
[Discussões](https://d2l.discourse.group/t/69)

<!--en:b7d28c4f-->
[Discussões](https://d2l.discourse.group/t/70)

<!--en:3df6a369-->
[Discussões](https://d2l.discourse.group/t/273)

<!--en:d46791c7-->
[Discussões](https://d2l.discourse.group/t/17998)

<!--en:adcd2a94-->
Múltiplos Canais de Entrada e Múltiplos Canais de Saída<br>**kernels multicanal · mapas de características · escalonamento de computação e memória · gargalos 1×1**

<!--en:eb89328a-->
::: {.slide title="Por Que Redes de Visão Precisam de Tensores Multicanal"}

<!--en:0f618e37-->
[Motivação e a Barreira Quadrática de Escalonamento de Canais]{.kicker}

<!--en:483bd06e-->
- **Entradas multicanal ($c_\textrm{i}$):** imagens RGB trazem 3 canais por pixel; estágios ocultos carregam $64\text{--}512$ mapas de características paralelos ($c_\textrm{o}$).

<!--en:a3b9493c-->
- **A barreira de escalonamento $c_\textrm{i} c_\textrm{o}$:** como todo canal de saída se conecta a todo canal de entrada, uma única camada de $3 \times 3$ de $256 \to 256$ exige **$590{,}080$ parâmetros** e **$1.85 \times 10^9$ MACs** em $56 \times 56$.

<!--en:6263b39a-->
- **Prévia da solução:** projeções de gargalo de $1 \times 1$ reduzem ambos em $8.5\times$.

<!--en:c449b1cb-->
::: {.slide title="Correlação Cruzada com Múltiplos Canais de Entrada"}

<!--en:ffdeab82-->
[Uma Fatia de Filtro Espacial por Canal de Entrada e Depois Soma]{.kicker}

<!--en:cafb904b-->
Quando a entrada $\mathsf{X}$ possui $c_\textrm{i}$ canais de forma $(c_\textrm{i}, n_\textrm{h}, n_\textrm{w})$, o kernel $\mathsf{K}$ de um único canal de saída deve ter forma $(c_\textrm{i}, k_\textrm{h}, k_\textrm{w})$. Aplicamos correlação cruzada a cada canal $\mathbf{X}_c$ com sua fatia de filtro $\mathbf{K}_c$ e somamos ao longo de todos os $c_\textrm{i}$ canais:

<!--en:d23a6827-->
- **Produtos escalares por pixel de saída:** cada elemento $[\mathbf{Y}]_{i,j}$ agrega $c_\textrm{i} k_\textrm{h} k_\textrm{w}$ produtos ao longo do espaço e dos canais.

<!--en:c4a50dc7-->
- **Saída sombreada superior esquerda $(0,0)$ ($c_\textrm{i}=2$):**
  - Canal 0: $0{\cdot}0 + 1{\cdot}1 + 3{\cdot}2 + 4{\cdot}3 = 19$.
  - Canal 1: $1{\cdot}1 + 2{\cdot}2 + 4{\cdot}3 + 5{\cdot}4 = 37$.
  - Soma: $19 + 37 = 56$.

<!--en:3fe01a6f-->
::: {.slide title="Como a Soma entre Canais Detecta Oponência de Cores"}

<!--en:aba6d6f4-->
[Por Que a Filtragem Espacial Isolada Não Enxerga Bordas de Mesma Luminância]{.kicker}

<!--en:0e97af97-->
- **Ponderação de cores oponentes:** parear $+1$ no vermelho com $-1$ no verde produz $+1$ no vermelho, $-1$ no verde e $0$ no cinza neutro de qualquer brilho.

<!--en:f30c84ce-->
- **Bordas isoluminantes:** detecta fronteiras vermelho sobre verde nas quais a luminância em escala de cinza é totalmente uniforme.

<!--en:c84b01ea-->
::: {.slide title="Implementando Correlação Cruzada com Múltiplas Entradas em Código"}

<!--en:486329f7-->
[Somando Correlações Cruzadas 2D sobre o Eixo de Canais]{.kicker}

<!--en:723cfe5e-->
Em Python, `corr2d_multi_in` pareia as fatias de canais de `X` e `K`, chama `d2l.corr2d(x, k)` em cada par e soma as grades 2D resultantes:

<!--en:599bb492-->
::: {.slide title="Múltiplos Canais de Saída: O Tensor de Kernel 4D"}

<!--en:ff61ad3f-->
[Extraindo c_o Mapas de Características Paralelos]{.kicker}

<!--en:b4e99e35-->
- **Banco de filtros 4D $\mathsf{K} \in \mathbb{R}^{c_\textrm{o} \times c_\textrm{i} \times k_\textrm{h} \times k_\textrm{w}}$:** empilha $c_\textrm{o}$ kernels 3D independentes para produzir $c_\textrm{o}$ mapas de características de saída.

<!--en:cd7c35c1-->
- **Disposições em memória:** dependendo do framework, o eixo de canais vem primeiro, $(B, C, H, W)$, ou por último, $(B, H, W, C)$; a aritmética é idêntica.

<!--en:f35c6f53-->
::: {.slide title="Implementando Convolução com Múltiplas Entradas e Múltiplas Saídas"}

<!--en:fe4131c7-->
[Empilhando Mapas de Características de Saída ao Longo do Eixo 0]{.kicker}

<!--en:f63ff0cd-->
Iterar `corr2d_multi_in(X, k)` sobre cada kernel 3D `k` no tensor 4D `K` e empilhar ao longo do eixo 0 produz o tensor de saída 3D $(c_\textrm{o}, h_\textrm{o}, w_\textrm{o})$:

<!--en:392772ee-->
::: {.slide title="Verificação por Cálculo Mental de Saídas Multicanal"}

<!--en:46657185-->
[Por Que Somar +1 a Todos os Pesos do Kernel Soma 20 na Posição (0,0)]{.kicker}

<!--en:01da81d9-->
- **Linearidade no kernel:** deslocar cada peso em $\mathsf{K}$ por $+c$ soma $c$ vezes a soma de todos os elementos de entrada dentro da janela.

<!--en:f1b73f6a-->
- **Soma da janela superior esquerda de $2 \times 2$:** $(0+1+3+4) + (1+2+4+5) = 20$.

<!--en:b84b2e43-->
- **Saídas exatas em $(0,0)$:** o Canal 0 dá $56$, o Canal 1 ($\mathsf{K}+1$) dá $56 + 20 = 76$ e o Canal 2 ($\mathsf{K}+2$) dá $56 + 40 = 96$.

<!--en:a17c1d9b-->
::: {.slide title="Três Custos Distintos de Recursos de uma Camada Convolucional"}

<!--en:d11dd2d7-->
[Parâmetros, Multiplicações-Adições (MACs) e Memória de Ativação]{.kicker}

<!--en:f000c0f0-->
- **1. Parâmetros:** $c_\textrm{o} c_\textrm{i} k_\textrm{h} k_\textrm{w} + c_\textrm{o}$ (independentes de $H \times W$).

<!--en:884729d6-->
- **2. Multiplicações-adições (MACs):** $h_\textrm{o} w_\textrm{o} \cdot c_\textrm{o} c_\textrm{i} k_\textrm{h} k_\textrm{w}$ (escalonam com área de saída $\times$ pesos).

<!--en:505e0f46-->
- **3. RAM de ativação:** $B \cdot h_\textrm{o} w_\textrm{o} c_\textrm{o}$ armazenada em cache durante a passagem direta para a retropropagação.

<!--en:c9d0b865-->
::: {.slide title="Armadilha de Sistemas: Onde Memória e Computação Realmente Estão"}

<!--en:a1fec68d-->
[Camadas Iniciais do Tronco vs. Camadas Profundas com Muitos Canais]{.kicker}

<!--en:eca5f817-->
- **Tronco inicial ($3 \to 64$ em $224^2$):** pesos minúsculos ($1{,}792$ parâmetros = $7\textrm{ KB}$), ativações em cache enormes ($3.21\textrm{M}$ = **$12.8\textrm{ MB/image}**).

<!--en:93b55dbe-->
- **Estágio profundo ($256 \to 256$ em $56^2$):** pesos enormes ($590\textrm{K}$ parâmetros = **$2.36\textrm{ MB}**), ativações $4\times$ menores ($3.2\textrm{ MB/image}$).

<!--en:0e5dca4e-->
- **Regra de falta de memória no treinamento:** a VRAM da GPU é dominada por **tamanho de lote $\times$ mapas iniciais de alta resolução**.

<!--en:e1143667-->
::: {.slide title="A Convolução 1×1: Um MLP de Canais por Pixel"}

<!--en:e3fcb98d-->
[Misturando Canais sem Agregação Espacial]{.kicker}

<!--en:cfb5d8de-->
Em $k_\textrm{h} = k_\textrm{w} = 1$, a janela espacial cobre apenas um único pixel $(i, j)$ — então o que uma convolução de $1 \times 1$ realmente calcula?

<!--en:cdce3af1-->
- **Camada densa compartilhada no espaço:** em cada pixel $(i, j)$, ela multiplica o vetor de dimensão $c_\textrm{i}$ dos canais de entrada pela mesma matriz de pesos $\mathbf{K}$ de $c_\textrm{o} \times c_\textrm{i}$.

<!--en:d96a2a05-->
- **Papéis:** mistura de características entre canais, projeção da contagem de canais para cima ou para baixo ($c_\textrm{i} \to c_\textrm{o}$) e adição de não linearidade por pixel (quando seguida por ReLU).

<!--en:519a917e-->
::: {.slide title="Implementando a Convolução 1×1 como um Único Produto Matricial"}

<!--en:dd506663-->
[Remodelando (c_i, H, W) para (c_i, H*W) sem Duplicação im2col]{.kicker}

<!--en:7073f7c0-->
::: {.slide title="Gargalos 1×1: 8.5× Menos Parâmetros e MACs"}

<!--en:8243e380-->
[Quebrando o Custo c_i * c_o de Convoluções 3×3 Largas]{.kicker}

<!--en:458f4642-->
- **$3 \times 3$ direta ($256 \to 256$):** custa $589{,}824$ pesos e $1.85 \times 10^9$ MACs em $56 \times 56$.

<!--en:fa0351f2-->
- **Gargalo ($256 \xrightarrow{1\times 1} 64 \xrightarrow{3\times 3} 64 \xrightarrow{1\times 1} 256$):** usa apenas $16{,}384 + 36{,}864 + 16{,}384 = 69{,}632$ pesos (**redução de $8.5\times$**).

<!--en:f6ba3d9c-->
- **Não linearidades obrigatórias:** intercalar ReLU evita que as 3 camadas lineares colapsem em uma única matriz de posto 64.

<!--en:ec1d20c1-->
::: {.slide title="Além dos Gargalos 1×1: Convoluções Agrupadas e em Profundidade"}

<!--en:7f00cbed-->
[Fatorando o Acoplamento Todos-para-Todos de Canais em CNNs Modernas]{.kicker}

<!--en:73317876-->
- **Convolução agrupada ($g$ grupos):** divide os canais em $g$ grupos independentes, cortando pesos e MACs em $g\times$ (ResNeXt, RegNet).

<!--en:7ff32900-->
- **Separável em profundidade ($g = c_\textrm{i}$ + $1 \times 1$):** desacopla a filtragem espacial ($c_\textrm{i} k^2$) da mistura de canais ($c_\textrm{o} c_\textrm{i}$), economizando $\approx 8\text{--}9\times$ em camadas de $3 \times 3$ (MobileNet, ConvNeXt).

<!--en:fa526291-->
::: {.slide title="Teste de Conceitos: Aritmética e Escalonamento Multicanal"}

<!--en:26a317d8-->
[Teste de Conceitos]{.kicker}

<!--en:fe04b7e4-->
Resolva estes três cálculos:

<!--en:911e1641-->
1. **Correlação cruzada manual:** para a entrada de $3 \times 3$ com dois canais e o kernel de $2 \times 2$ do nosso exemplo resolvido anteriormente, encontramos $[\mathbf{Y}]_{0,0} = 19 + 37 = 56$. Calcule o elemento da primeira linha e segunda coluna $[\mathbf{Y}]_{0,1}$.

<!--en:b55b74ef-->
2. **Segunda camada convolucional da LeNet:** mapeia $c_\textrm{i} = 6$ para $c_\textrm{o} = 16$ canais com kernels de $5 \times 5$ sem preenchimento sobre uma entrada de $14 \times 14$. Quais são a forma de saída, a contagem de parâmetros e as multiplicações-adições?

<!--en:020b07fd-->
3. **Teste de duplicação da resolução:** se você dobrar a resolução da imagem de entrada de $224 \times 224$ para $448 \times 448$, por qual fator exato mudam (a) os parâmetros, (b) as multiplicações-adições e (c) a memória de ativação de uma camada convolucional?

<!--en:2bc32333-->
**Respostas:**
(1) Janela superior direita do Canal 0: $1{\cdot}0 + 2{\cdot}1 + 4{\cdot}2 + 5{\cdot}3 = 25$. Janela superior direita do Canal 1: $2{\cdot}1 + 3{\cdot}2 + 5{\cdot}3 + 6{\cdot}4 = 47$. Soma: $25 + 47 = 72$.
(2) Forma de saída: $16 \times 10 \times 10$. Parâmetros: $16 \times 6 \times 25 + 16 = 2{,}416$. MACs: $10^2 \times 2{,}400 = 240{,}000$.
(3) (a) Parâmetros: **$1\times$** (inalterados); (b) Multiplicações-adições: **$4\times$** ($h_\textrm{o} w_\textrm{o}$ quadruplica); (c) Memória de ativação: **$4\times$**.

<!--en:ba43a2dd-->
::: {.slide title="Resumo e Principais Conclusões"}

<!--en:ce12e85f-->
[Síntese da Seção]{.kicker}

<!--en:ec7742dc-->
| Conceito / mecanismo | Forma matemática / tensorial | Custo de escalonamento | Papel arquitetural |

<!--en:e0bc0b35-->
| **Convolução com múltiplas entradas** | $\mathbf{Y} = \sum_{c=1}^{c_\textrm{i}} \mathbf{X}_c \star \mathbf{K}_c$ | $\mathsf{K} \in \mathbb{R}^{c_\textrm{i} \times k_\textrm{h} \times k_\textrm{w}}$ | Funde pistas de cor ou múltiplas características entre canais |

<!--en:54409a32-->
| **Convolução com múltiplas saídas** | $\mathbf{Y}_o = u_o + \sum_{c=1}^{c_\textrm{i}} \mathbf{X}_c \star \mathbf{K}_{o,c}$ | $c_\textrm{o} c_\textrm{i} k_\textrm{h} k_\textrm{w} + c_\textrm{o}$ parâmetros | Extrai $c_\textrm{o}$ mapas de características paralelos; cresce conforme $H, W$ encolhem |

<!--en:e86127d9-->
| **Computação e memória** | $\textrm{MACs} = h_\textrm{o} w_\textrm{o} c_\textrm{o} c_\textrm{i} k_\textrm{h} k_\textrm{w}$ | $\textrm{Activations} = h_\textrm{o} w_\textrm{o} c_\textrm{o}$ | Camadas iniciais dominam a RAM; camadas profundas largas dominam os parâmetros |

<!--en:fab47780-->
| **Convolução $1 \times 1$** | $\mathbf{Y} = \textrm{reshape}(\mathbf{K}\,\textrm{reshape}(\mathsf{X}))$ | $c_\textrm{o} c_\textrm{i} + c_\textrm{o}$ parâmetros | MLP de canais por pixel; projeções de gargalo cortam o custo em $8.5\times$ |

<!--en:59564370-->
**A seguir (§{sec_pooling}):** como resumir vizinhanças locais, absorver pequenas variações espaciais e condensar mapas de características espaciais em vetores invariantes à translação por meio de **camadas de pooling**.
