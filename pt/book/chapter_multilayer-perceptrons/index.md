<!--en:daab1405-->
# Perceptrons Multicamadas

<!--en:e2e253a5-->
Neste capítulo, apresentamos suas primeiras redes neurais *profundas*. No :numref:`chap_classification`, a regressão softmax atribuiu um peso fixo a cada um dos 784 pixels de uma imagem de vestuário do Fashion-MNIST e somou as evidências, de modo que cada pixel lançou o mesmo voto para uma classe independentemente do que o cercava. Contudo, um pixel brilhante pode pertencer a uma manga, à alça de uma bolsa ou a uma gola, e apenas seus vizinhos podem indicar qual deles. Mesmo em quatro pontos binários, nenhuma única camada linear consegue calcular o OU-exclusivo (XOR) de dois bits, a limitação que Marvin Minsky e Seymour Papert destacaram em 1969 para o *perceptron* de camada única de Frank Rosenblatt.

<!--en:92bec8c6-->
Os *perceptrons multicamadas* (MLPs) superam essa barreira linear empilhando uma ou mais *camadas ocultas* totalmente conectadas — cada uma combinando uma transformação afim com uma função de ativação não linear — antes da camada de saída, e treinando todas as camadas conjuntamente via *retropropagação* :cite:`Rumelhart.Hinton.Williams.ea.1988`. Começamos mostrando por que modelos lineares falham em interações entre características como o XOR, como camadas ocultas dobram o espaço de entrada em exponencialmente muitas regiões lineares com a profundidade e como as funções de ativação comuns (ReLU, GELU, sigmoide e $\tanh$) se comportam sob diferenciação (:numref:`sec_mlp`). Implementar um MLP ReLU de 256 unidades do zero e de forma concisa no Fashion-MNIST (:numref:`sec_mlp-implementation`) elimina cerca de um quinto dos erros de classificação da regressão softmax ($\sim 87\%$ vs. $\sim 84\%$ de acurácia) com quase o mesmo tempo por época em GPU, substituindo gabaritos borrados da peça inteira por detectores localizados de contraste.

<!--en:774825a8-->
Adicionar camadas ocultas também levanta três questões fundamentais do aprendizado profundo que ocupam o restante do capítulo. Primeiro, a :numref:`sec_backprop` deduz as três regras de cálculo matricial da diferenciação em modo reverso através de um MLP, confere-as contra a diferenciação automática até a precisão de máquina e contabiliza os orçamentos de memória de ativações e de FLOPs do treinamento. Segundo, a :numref:`sec_numerical_stability` acompanha a variância dos sinais e dos gradientes ao longo de $K$ camadas, deduz as inicializações de *Xavier* e de *He* para evitar o desaparecimento e a explosão de gradientes em um MLP de 10 camadas e mostra por que pesos aleatórios são necessários para quebrar a simetria entre unidades ocultas. Terceiro, a :numref:`sec_generalization_deep` e a :numref:`sec_dropout` examinam por que redes fortemente sobreparametrizadas generalizam — abordando memorização de rótulos aleatórios, descida dupla, o viés implícito da descida de gradiente, parada antecipada e regularização por ruído multiplicativo via *dropout* — antes que a :numref:`sec_kaggle_house` coloque todo esse ferramental em ação no benchmark de regressão Ames Housing do Kaggle.

<!--en:c34a1e9b-->
Perceptrons Multicamadas: Quebrando a Barreira Linear<br>
**camadas ocultas · retropropagação · inicialização com preservação de variância · generalização · dropout · Kaggle**

<!--en:74015760-->
::: {.slide title="Por Que Classificadores Lineares Esbarram em um Teto em Tarefas Reais"}

<!--en:acc8203e-->
[O Problema Central]{.kicker}

<!--en:ef9c3705-->
- **Sem interações entre características (XOR):** inverter o bit de entrada $x_1$ no OU-exclusivo inverte a saída dependendo de $x_2$; nenhum hiperplano único consegue separar os quatro vértices de $\{0, 1\}^2$.

<!--en:32fb9b82-->
- **Pesos de pixels cegos ao contexto:** no Fashion-MNIST, um pixel brilhante contribui exatamente com o mesmo voto para uma classe quer seus vizinhos formem uma gola, uma manga ou a alça de uma bolsa, limitando a acurácia linear a $\sim 84\%$.

<!--en:ef3358bf-->
- **A solução do aprendizado profundo:** inserir camadas ocultas $\mathbf{H} = \phi(\mathbf{X}\mathbf{W}^{(1)} + \mathbf{b}^{(1)})$ que aprendem combinações não lineares de características conjuntamente com o classificador de saída ($\sim 87\%$ de acurácia).

<!--en:c494cd83-->
::: {.slide title="Três Desafios Fundamentais das Redes Profundas"}

<!--en:d70cdc74-->
[O Que a Profundidade Introduz]{.kicker}

<!--en:7a9116a5-->
1. **Cálculo eficiente de gradientes:** diferenças finitas exigiriam $203{,}530$ passagens diretas por passo; a *retropropagação* calcula todos os gradientes em uma única varredura reversa armazenando em cache na RAM da GPU as ativações da passagem direta.

<!--en:12095650-->
2. **Estabilidade numérica ao longo da profundidade:** através de $K$ camadas, sinais e gradientes passam por um produto de $K$ matrizes de pesos e de inclinações, exigindo as inicializações de *Xavier* e de *He* que preservam a variância.

<!--en:e95fbf07-->
3. **Generalização além da interpolação:** MLPs sobreparametrizados podem memorizar ruído aleatório e ainda assim generalizar em dados reais graças ao viés implícito do SGD, à parada antecipada e ao *dropout*.

<!--en:4b951351-->
::: {.slide title="Benchmark Contínuo: Fashion-MNIST ao Longo do Capítulo"}

<!--en:1e178678-->
[Exemplo Contínuo]{.kicker}

<!--en:22a276e5-->
- **Baseline softmax ($784 \to 10$):** $7{,}850$ parâmetros ($0.8\textrm{ MB}$ de ativações em $n = 256$) estabilizam em $\sim 84\%$ de acurácia de validação.

<!--en:2167195f-->
- **MLPs ReLU com 1 e 2 camadas ocultas:** expandem para $203{,}530$–$269{,}322$ parâmetros e atingem $\sim 87\%$ de acurácia com praticamente o mesmo tempo real por época em GPU.

<!--en:9c6db4fd-->
- **Teste de profundidade de 10 camadas ($795{,}658$ parâmetros):** permanece travado nos $10\%$ do acaso sob inicialização $\mathcal{N}(0, 0.01^2)$, mas treina de forma estável até $85\text{--}87\%$ sob inicialização de He ($\tau = \sqrt{2/n_{\textrm{in}}}$).

<!--en:4c503820-->
::: {.slide title="Roteiro Arquitetural e Matemático do Capítulo"}

<!--en:99e0030a-->
[Roteiro do Capítulo]{.kicker}

<!--en:390bf35c-->
- **Representação e características:** ativações não lineares impedem o colapso linear, dobram o espaço em $2^m$ partes com a profundidade e aprendem padrões de contraste no lugar de gabaritos da peça inteira.

<!--en:f5cb7a9d-->
- **Otimização e estabilidade:** três regras locais de VJP ($\mathbf{X}^\top\mathbf{G}$, $\mathbf{G}\mathbf{W}^\top$, $\odot\,\phi'$) executam em $\sim 2\times$ os FLOPs da passagem direta; impor $h\tau^2\mathbb{E}[\phi'(z)^2] = 1$ evita produtos que desaparecem ou explodem.

<!--en:f146a231-->
- **Generalização e aprendizado tabular:** descida dupla, viés implícito de norma mínima, dropout invertido $h' = \xi h / (1 - p)$ e validação cruzada em 5 partições sem vazamento no Kaggle.

<!--en:380a87fc-->
::: {.slide title="Teste de Conceitos e Guia de Estudo do Capítulo"}

<!--en:6a3f295c-->
[Verificação e Síntese]{.kicker}

<!--en:c04d3292-->
Antes de mergulhar na primeira seção, teste sua intuição em duas perguntas fundamentais que conectam as seções a seguir:

<!--en:0d9160f3-->
1. **Colapso linear:** se empilharmos 10 camadas totalmente conectadas de largura $256$ sem funções de ativação ($\phi(z) = z$), a rede terá maior poder expressivo do que uma única camada linear de $784 \times 10$?

<!--en:c3236889-->
2. **Memória vs. parâmetros:** ao treinar uma rede profunda em minilotes de tamanho $n = 256$, por que a memória de ativações pode facilmente exceder a memória de parâmetros mesmo quando todas as camadas ocultas são mais estreitas do que a entrada?

<!--en:557b98b6-->
**Respostas:**

<!--en:c9289f5b-->
1. **Não:** $(\mathbf{X}\mathbf{W}^{(1)})\mathbf{W}^{(2)}\cdots\mathbf{W}^{(10)}$ reduz-se a uma única matriz $\mathbf{X}\mathbf{W}$ de posto no máximo $256$ (e no máximo $10$ na saída). Ativações não lineares são essenciais para evitar o colapso algébrico.

<!--en:58804622-->
2. **Escalonamento com o lote:** uma matriz de pesos $\mathbf{W}^{(k)} \in \mathbb{R}^{h \times h}$ armazena $h^2$ pontos flutuantes independentemente do tamanho do lote, enquanto sua ativação direta em cache $\mathbf{H}^{(k)} \in \mathbb{R}^{n \times h}$ armazena $nh$ pontos flutuantes por camada, crescendo linearmente tanto com o tamanho do lote $n$ quanto com a profundidade $K$.
