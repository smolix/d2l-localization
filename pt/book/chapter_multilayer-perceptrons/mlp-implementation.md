<!--en:afc72d25-->
# Implementação

<!--en:ac1d7b3f-->
Na :numref:`sec_mlp`, escolhemos à mão os pesos de uma rede ReLU de duas unidades para resolver o XOR. Agora deixemos o SGD em minilotes aprender características ocultas diretamente das imagens do Fashion-MNIST. Inserir uma única camada oculta de $h = 256$ unidades ReLU entre os $d = 784$ pixels de entrada e os $q = 10$ logits de classe multiplica em 26 vezes nossa contagem de parâmetros e os FLOPs por imagem ($203{,}530$ parâmetros vs. $7{,}850$ da regressão softmax).

<!--en:880fe95e-->
Nesta seção, implementamos esse MLP de duas camadas tanto do zero (`MLPScratch`) quanto de forma concisa (`MLP`) usando contêineres `Sequential` do framework, verificamos nossa rede não treinada com três rápidas verificações de sanidade pré-treinamento, comparamos diretamente sua curva de aprendizado e seu tempo por época em GPU contra a regressão softmax e observamos os padrões de pesos que as unidades ocultas aprendem em $\mathbf{W}^{(1)}$.

<!--en:6275dcac-->
## Implementação do Zero

<!--en:c720f4d1-->
### Os Parâmetros e a Passagem Direta

<!--en:71f690af-->
Achatando cada imagem de $28 \times 28$ em $d = 784$ características, um MLP com uma camada oculta de $h = 256$ unidades ocultas e $q = 10$ saídas (:numref:`fig_mdl-mlp-arch`) aloca quatro tensores de parâmetros:

<!--en:316e64bc-->
![Arquitetura do nosso MLP no Fashion-MNIST: um minilote de $n$ imagens é achatado para $n \times 784$, mapeado por uma camada afim e ReLU para uma representação oculta $\mathbf{H}$ de $n \times 256$ e projetado em logits de classe $\mathbf{O}$ de $n \times 10$.](../img/mdl-mlp-arch.svg)

<!--en:6ddb187d-->
Para manter controlada nossa comparação direta com a regressão softmax, inicializamos ambas as matrizes de pesos a partir de $\mathcal{N}(0, 0.01^2)$ e ambos os vieses com $0$ (na :numref:`sec_numerical_stability`, veremos por que a inicialização aleatória é obrigatória para quebrar a simetria entre unidades ocultas e como a inicialização de He melhora em relação a `std=0.01`):

<!--en:bb2849d0-->
Em seguida, implementamos do zero a ativação elemento a elemento `relu(X)` multiplicando `X` pela máscara booleana `X > 0`, de modo que elementos positivos passem inalterados e elementos negativos se tornem zero:

<!--en:4514ddef-->
O TensorFlow não multiplica um tensor de ponto flutuante por um booleano; por isso, convertemos antes a máscara para `X.dtype`.

<!--en:bf8bd2d7-->
Fatoramos então a camada oculta em `hidden(self, X)`, que achata cada minilote de imagens para `(-1, self.num_inputs)` e calcula $\mathbf{H} = \mathrm{relu}(\mathbf{X}\mathbf{W}^{(1)} + \mathbf{b}^{(1)})$, de modo que `forward(self, X)` simplesmente retorna os logits brutos de classe $\mathbf{O} = \mathbf{H}\mathbf{W}^{(2)} + \mathbf{b}^{(2)}$ (consumidos diretamente por `Classifier.loss`):

<!--en:c74c4a87-->
### Verificações Antes do Treinamento

<!--en:46264d0b-->
Antes de iniciar uma execução longa de treinamento, passar uma pequena fatia de 8 imagens pela rede *não treinada* verifica três invariantes em milissegundos:

<!--en:2bb1d429-->
1. **Formas:** `H` tem forma `(8, 256)` e `O` tem forma `(8, 10)`.

<!--en:f11edd71-->
2. **Perda inicial:** pesos próximos de zero produzem logits próximos de zero ($\hat{y}_j \approx 1/10$), de modo que a perda inicial de entropia cruzada fica bem próxima de $\log 10 \approx 2.303$.

<!--en:90efbaf9-->
3. **Fração de ReLUs ativas:** com vieses nulos e pesos simétricos, cerca de $50\%$ das pré-ativações ocultas são positivas.

<!--en:70d292d9-->
### Treinamento

<!--en:b7ccf386-->
Treinamos agora `MLPScratch` por $30$ épocas no Fashion-MNIST com tamanho de minilote $256$ e taxa de aprendizado $\eta = 0.1$ (passando `num_gpus=1` para que `Trainer` utilize uma GPU quando disponível):

<!--en:d52bb9d8-->
## Implementação Concisa

<!--en:d76a6124-->
Usando o contêiner `Sequential` de cada framework e as camadas lineares e ReLU nativas, podemos expressar exatamente a mesma arquitetura em poucas linhas sem arrays manuais de parâmetros (inicializando os pesos a partir de $\mathcal{N}(0, 0.01^2)$ e os vieses com $0$ para coincidir com `MLPScratch`):

<!--en:ee350d94-->
## Comparação com a Regressão Softmax

<!--en:04762695-->
### Acurácia

<!--en:607f56cb-->
Vamos treinar tanto o `MLP` conciso quanto `d2l.SoftmaxRegression` por $30$ épocas sob configurações idênticas, registrando o tempo real médio por época de cada modelo em `seconds` e sua trajetória de acurácia de validação em `curves`:

<!--en:b53d9f1c-->
Traçar os três históricos de acurácia de validação em `curves` ao longo das épocas 1 a 30 compara diretamente nossos MLPs do zero e conciso contra o baseline linear softmax:

<!--en:1fe7fd7f-->
Para suavizar flutuações de validação de uma única época, exibimos a acurácia média de validação de cada modelo nas cinco épocas finais (`acc[-5:]`) ao lado da acurácia no conjunto de treinamento de `MLPScratch`:

<!--en:60933eae-->
Observe dois padrões instrutivos nas curvas de aprendizado:

<!--en:396b95c1-->
1. **Aquecimento lento a partir de `std=0.01`:** na época 1, ambos os MLPs ficam na verdade atrás da regressão softmax. Como tanto $\mathbf{W}^{(1)}$ quanto $\mathbf{W}^{(2)}$ começam com elementos em torno de $0.01$, as ativações ocultas $\mathbf{H}$ e os gradientes retropropagados até $\mathbf{W}^{(1)}$ são suprimidos por um fator de $0.01$ até que $\mathbf{W}^{(2)}$ cresça, um gargalo que eliminamos com a inicialização de He na :numref:`sec_numerical_stability`.

<!--en:7f86d6f6-->
2. **Eliminando um quinto dos erros de classificação:** nas épocas 26–30, a regressão softmax estabiliza em torno de $84\%$ de acurácia de validação (taxa de erro de $16\%$), enquanto ambos os MLPs atingem $\sim 87\%$ de acurácia de validação (taxa de erro de $\sim 13\%$, e $87$–$90\%$ de acurácia de treinamento), eliminando aproximadamente $20\%$ dos erros da regressão softmax.

<!--en:4ba51b55-->
Quais erros restam? Na :numref:`sec_fashion_mnist` vimos que as quatro peças superiores do vestuário (camiseta, pulôver, casaco e camisa) se parecem muito, sendo portanto as suspeitas naturais. Para cada um dos dois modelos que acabamos de treinar, contamos os erros de validação e quantos deles confundem uma peça superior com outra:

<!--en:0be159e8-->
Em ambos os modelos, mais da metade de todos os erros confunde duas peças superiores. O MLP comete menos erros desse tipo do que a regressão softmax, mas as peças superiores continuam sendo a parte difícil do Fashion-MNIST.

<!--en:3b95e448-->
### As Características Aprendidas

<!--en:a55c1deb-->
Na :numref:`sec_softmax_scratch`, as 10 colunas da matriz de pesos $\mathbf{W}$ da regressão softmax precisavam atuar como gabaritos da peça inteira. Para inspecionar o que as 256 unidades ocultas do nosso MLP aprenderam em vez disso, extraímos suas matrizes de pesos treinadas $\mathbf{W}^{(1)}$ e $\mathbf{W}^{(2)}$ como arrays NumPy:

<!--en:8c834513-->
Exibimos as 10 unidades ocultas com as maiores normas euclidianas de pesos como imagens de $28 \times 28$, rotulando cada unidade pela classe de vestuário à qual ela atribui seu maior peso positivo de saída:

<!--en:d5a5f120-->
Essas imagens não se parecem com gabaritos da peça inteira. Cada unidade oculta de norma elevada atribui pesos positivos a certas regiões da imagem (vermelho) e pesos negativos às regiões vizinhas (azul), respondendo assim a um **contraste**: pixels claros em uma região acompanhados de pixels escuros ao lado, por exemplo ao longo dos ombros ou pelas laterais do tronco. A maioria dos padrões ainda se estende por boa parte da peça, de modo que não devemos interpretá-los como pequenos detectores de bordas. A camada de saída forma suas dez pontuações combinando $256$ contrastes desse tipo.

<!--en:e9f803dc-->
### Parâmetros, Computação e Tempo

<!--en:a6e3d9a8-->
| Modelo | Parâmetros | Multiplicações-adições / imagem | Acurácia de validação (épocas 26–30) |

<!--en:389a140e-->
| Regressão softmax | $7{,}850$ | $7{,}840$ | $\sim 84\%$ |

<!--en:299ffad7-->
| MLP ($h = 256$ unidades ReLU) | $203{,}530$ | $203{,}264$ | $\sim 87\%$ |

<!--en:8ce67db2-->
Mesmo realizando 26 vezes mais multiplicações-adições por imagem do que a regressão softmax, vamos comparar os tempos reais por época de ambos os modelos:

<!--en:143eead1-->
Em hardware moderno (especialmente em GPU), ambos os modelos levam quase o mesmo tempo real por época. Na largura $h = 256$, o carregamento de dados e o sobrecusto do Python ou do lançamento de kernels dominam o tempo de execução, de modo que o aumento de 26 vezes na aritmética matricial densa quase não acrescenta custo em tempo real (o Exercício :exref:`ex_mlp-implementation-width` explora a largura a partir da qual a aritmética matricial finalmente supera o sobrecusto de carregamento de dados).

<!--en:30ac03ff-->
## Resumo

<!--en:29b0ad35-->
Antes de iniciar o treinamento, uma única passagem direta em um pequeno lote verifica as formas dos tensores intermediários e de saída, confirma que a perda inicial de entropia cruzada fica próxima de $\log q \approx 2.30$ e confere que cerca de metade das unidades ocultas ReLU dispara. No Fashion-MNIST, inserir uma camada oculta ReLU de 256 unidades eleva a acurácia de validação de $\sim 84\%$ para $\sim 87\%$, reduzindo a taxa de erro em quase um quinto com tempo real por época em GPU praticamente idêntico. Em vez de formar gabaritos borrados da peça inteira, as unidades ocultas aprendem padrões de contraste que atribuem sinais opostos a regiões vizinhas e se combinam na camada de saída.

<!--en:2294243a-->
## Exercícios

<!--en:9fee2929-->
1. [code] **Uma camada oculta sem ativação.** Substitua `relu` pela identidade em `MLPScratch` e treine o modelo resultante como nesta seção.
    1. Compare sua acurácia de validação após 30 épocas com a do MLP e a da regressão softmax.
    1. Após o treinamento, calcule $\mathbf{W} = \mathbf{W}^{(1)}\mathbf{W}^{(2)}$ e $\mathbf{b} = \mathbf{W}^{(2)\top}\mathbf{b}^{(1)} + \mathbf{b}^{(2)}$, e verifique em um minilote que $\mathbf{X}\mathbf{W} + \mathbf{b}$ reproduz os logits do modelo.
    1. O Exercício :exref:`ex_mlp-linear-networks` mostrou que tal rede calcula exatamente as transformações afins cuja matriz de pesos tem posto no máximo igual à largura oculta. Explique por que essa restrição não tem custo aqui e indique abaixo de qual largura oculta ela reduziria o que o modelo pode representar no Fashion-MNIST.

<!--en:e720c305-->
1. [code] **Unidade oculta única.** Defina `num_hiddens=1` em `MLPScratch`, de modo que sua camada oculta tenha uma única unidade ReLU com pesos $\mathbf{w}^{(1)} \in \mathbb{R}^{784 \times 1}$ e viés $b^{(1)} \in \mathbb{R}$. Cada entrada $\mathbf{x} \in \mathbb{R}^{1 \times 784}$ é então reduzida ao escalar $t = \operatorname{ReLU}(\mathbf{x}\mathbf{w}^{(1)} + b^{(1)}) \geq 0$, e os logits são $\mathbf{o} = t\, \mathbf{w}^{(2)} + \mathbf{b}^{(2)}$ com $\mathbf{w}^{(2)} \in \mathbb{R}^{1 \times 10}$ e $\mathbf{b}^{(2)} \in \mathbb{R}^{10}$.
    1. Mostre que cada classe é prevista em no máximo um intervalo de $t$ e que a ordem desses intervalos ao longo do eixo $t$ é fixada pelos elementos de $\mathbf{w}^{(2)}$. Descreva as regiões do espaço de entrada que o modelo atribui às classes e indique o que elas implicam para a separação das dez classes do Fashion-MNIST.
    1. Suponha que após alguma atualização tenhamos $\mathbf{x}\mathbf{w}^{(1)} + b^{(1)} < 0$ para todo exemplo de treinamento. Quais parâmetros recebem gradientes não nulos dali em diante e o que a rede prevê? Por que esse mesmo evento causa pouco dano quando atinge uma das 256 unidades ocultas desta seção?
    1. Treine o modelo cinco vezes e informe, para cada execução, a acurácia de validação e a fração dos exemplos de validação nos quais $t > 0$, fornecida por `model.hidden`. Compare qualquer execução na qual essa fração seja zero com sua resposta ao item (b).

<!--en:1d66cb42-->
1. [code] **Largura.** Treine `MLP` como nesta seção, por 30 épocas com taxa de aprendizado 0.1, usando larguras ocultas $h \in \{16, 64, 256, 1024, 4096\}$, e registre a acurácia final de validação e o tempo por época.
    1. Trace ambos em função de $h$ em um eixo logarítmico. Acima de qual largura a acurácia deixa de melhorar por mais do que sua variação de época para época?
    1. As multiplicações-adições crescem proporcionalmente a $h$. Cronometre uma passagem pelos dados de treinamento que apenas leia os minilotes, sem nenhum modelo, e use-a para explicar a parte da curva de tempo que não cresce com $h$. A partir de qual largura a aritmética passa a dominar em seu hardware?
    1. Repita o treinamento nas larguras 64 e 1024 com taxas de aprendizado $\{0.03, 0.1, 0.3\}$. A melhor taxa de aprendizado depende da largura?
   :exlabel:`ex_mlp-implementation-width`

<!--en:0df17ad9-->
[Discussões](https://d2l.discourse.group/t/92)

<!--en:3f951718-->
[Discussões](https://d2l.discourse.group/t/93)

<!--en:40276b30-->
[Discussões](https://d2l.discourse.group/t/227)

<!--en:54f2c178-->
[Discussões](https://d2l.discourse.group/t/17985)

<!--en:2f0e5344-->
Implementando Perceptrons Multicamadas no Fashion-MNIST<br>**registro de parâmetros · verificações pré-treinamento · Sequential do framework · acurácia e características aprendidas**

<!--en:7a7ea72c-->
::: {.slide title="Do XOR Construído à Mão às Características de Imagem Aprendidas"}

<!--en:4c8c7a7a-->
[A Questão Empírica]{.kicker}

<!--en:0304f462-->
- **O baseline linear:** a regressão softmax usa $784 \times 10 + 10 = 7{,}850$ parâmetros e estabiliza em torno de $84\%$ de acurácia de validação, confundindo peças superiores de silhueta semelhante.

<!--en:1bbec3be-->
- **O MLP ReLU de 256 unidades:** inserir uma camada oculta de largura $h = 256$ amplia a capacidade para $203{,}530$ parâmetros ($26\times$ maior) e reduz os erros de classificação em $\sim 20\%$ ($\sim 87\%$ de acurácia).

<!--en:636ba8cb-->
- **Quatro metas de engenharia:** implementar do zero e via `Sequential`, verificar invariantes pré-treinamento, medir a velocidade em GPU e visualizar os filtros aprendidos em $\mathbf{W}^{(1)}$.

<!--en:f012420d-->
::: {.slide title="Arquitetura e Orçamento de Parâmetros do Nosso MLP"}

<!--en:6ff7077b-->
[Arquitetura]{.kicker}

<!--en:9900729a-->
Achatando cada imagem de $28 \times 28$ em um minilote de tamanho $n$ em uma linha de $\mathbf{X} \in \mathbb{R}^{n \times 784}$, nosso MLP de duas camadas aloca quatro tensores de parâmetros:

<!--en:8dc905f6-->
- **Camada oculta ($d = 784 \to h = 256$):** $\mathbf{W}^{(1)} \in \mathbb{R}^{784 \times 256}$ ($200{,}704$ pesos) e $\mathbf{b}^{(1)} \in \mathbb{R}^{256}$, concentrando $98.7\%$ de todos os parâmetros.

<!--en:1f70d77a-->
- **Camada de saída ($h = 256 \to q = 10$):** $\mathbf{W}^{(2)} \in \mathbb{R}^{256 \times 10}$ ($2{,}560$ pesos) e $\mathbf{b}^{(2)} \in \mathbb{R}^{10}$.

<!--en:853981db-->
- **Contagem total:** $785 \times 256 + 257 \times 10 = 203{,}530$ pontos flutuantes treináveis ($\approx 0.81\textrm{ MB}$ em `float32`).

<!--en:90b8de83-->
::: {.slide title="Por Que os Pesos Devem Começar Pequenos e Aleatórios"}

<!--en:0d1326f7-->
[Invariantes de Inicialização]{.kicker}

<!--en:f94f0700-->
- **Quebrar a simetria exige aleatoriedade:** se todas as colunas de $\mathbf{W}^{(1)}$ começassem iguais, cada unidade oculta calcularia exatamente a mesma ativação e receberia exatamente o mesmo gradiente para sempre — colapsando $256$ unidades em $1$.

<!--en:7d7c4c4d-->
- **Escala inicial pequena ($\sigma = 0.01$):** mantém os logits iniciais próximos de $0$ para que o softmax comece perto de probabilidades uniformes ($\hat{y}_j \approx 1/10$, perda $\approx \log 10 \approx 2.303$).

<!--en:48d04bd7-->
- **Sorteios aleatórios independentes:** os pesos de cada camada precisam de seu próprio sorteio, para que as camadas não repitam os mesmos valores aleatórios.

<!--en:c8136373-->
::: {.slide title="Alocando e Registrando Parâmetros do Zero"}

<!--en:c8bf2621-->
[Implementação do Zero]{.kicker}

<!--en:161ca92f-->
Encapsular cada array na classe de parâmetros do framework o registra para que o otimizador SGD de `Trainer` descubra e atualize todos os quatro tensores automaticamente:

<!--en:7ac04429-->
::: {.slide title="ReLU Elemento a Elemento e a Passagem Direta em Duas Linhas"}

<!--en:beb6cc59-->
[Propagação Direta]{.kicker}

<!--en:7deedf5f-->
- Implementamos `relu(X)` via mascaramento booleano `X * (X > 0)` e retornamos os logits brutos de classe $\mathbf{O} = \mathbf{H}\mathbf{W}^{(2)} + \mathbf{b}^{(2)}$.

<!--en:b8c439bb-->
::: {.slide title="Três Verificações de Sanidade Pré-Treinamento em Oito Imagens"}

<!--en:b4dc3bb5-->
[Verificação Antes do Treinamento]{.kicker}

<!--en:d848e9ca-->
Antes de iniciar uma tarefa de treinamento de vários minutos, passar uma fatia de $8$ imagens pela rede *não treinada* verifica três invariantes em milissegundos:

<!--en:94f91575-->
1. **Formas dos tensores:** `H` tem forma `(8, 256)` e `O` tem forma `(8, 10)` — detectando imediatamente matrizes de pesos transpostas ou chamadas ausentes a `Flatten`.

<!--en:5b7ca693-->
2. **Perda inicial próxima de $\log 10 \approx 2.303$:** confirma que os logits começam perto de $0$ e que a perda de entropia cruzada recebe logits não normalizados em vez de probabilidades.

<!--en:b680454d-->
3. **Fração de ReLUs ativas próxima de $0.50$:** com vieses nulos e pesos gaussianos simétricos, cerca de metade de todas as pré-ativações ocultas $z_{ij}$ são positivas no passo $0$.

<!--en:4112bdfc-->
::: {.slide title="Treinando MLPScratch por 30 Épocas no Fashion-MNIST"}

<!--en:15f39798-->
[Curva de Treinamento]{.kicker}

<!--en:f7604670-->
Treinamos `MLPScratch` por $30$ épocas com tamanho de minilote $n = 256$ e taxa de aprendizado $\eta = 0.1$:

<!--en:a081ee93-->
- **Convergência suave:** a perda de treinamento cai de forma constante de $2.30$ para menos de $0.35$, enquanto a acurácia de treinamento sobe para $87\text{--}90\%$.

<!--en:8509005b-->
- **Platô de validação:** a acurácia em dados retidos atinge $\sim 87\%$ (acima dos $\sim 84\%$ da regressão softmax), embora uma única época possa oscilar alguns pontos para baixo.

<!--en:dfe96a73-->
::: {.slide title="Implementação Concisa com Camadas Sequential do Framework"}

<!--en:05952cca-->
[API de Alto Nível]{.kicker}

<!--en:a648cfa2-->
Usar o contêiner `Sequential` de cada framework e as camadas lineares e ReLU nativas expressa exatamente a mesma arquitetura em poucas linhas sem arrays manuais de parâmetros:

<!--en:e880be00-->
::: {.slide title="Sobrescrevendo a Inicialização Padrão de Pesos"}

<!--en:bab693bc-->
[Padrões do Framework vs. Inicialização Explícita]{.kicker}

<!--en:e393d77f-->
- **Padrões nativos:** a camada densa do framework sorteia por padrão pesos uniformes ou normais escalonados pelo número de entradas, com $\sigma \approx 0.02$–$0.04$ aqui.

<!--en:753ad2cb-->
- **Comparação controlada:** definir explicitamente $\mathcal{N}(0, 0.01^2)$ e vieses nulos garante que `MLP` acompanhe `MLPScratch` trajetória por trajetória.

<!--en:f23912b5-->
- **Prévia da estabilidade numérica:** para pilhas profundas de ReLU, substituiremos $\sigma = 0.01$ pela inicialização de He que preserva a variância ($\sigma = \sqrt{2/n_{\textrm{in}}}$).

<!--en:a446d072-->
::: {.slide title="Acurácia Lado a Lado: MLP vs. Regressão Softmax"}

<!--en:343fa0a9-->
[Comparação Empírica]{.kicker}

<!--en:d4082825-->
Treinando ambos os MLPs e a regressão softmax por $30$ épocas com configurações idênticas:

<!--en:1bd743af-->
- **Atraso na época 1 devido a $\sigma = 0.01$:** na época 1, ambos os MLPs ficam atrás da regressão softmax (perda de treinamento $\sim 1.04$ vs. $\sim 0.79$) porque os gradientes retropropagados até $\mathbf{W}^{(1)}$ são multiplicados por $\mathbf{W}^{(2)} \sim 0.01$ até que $\mathbf{W}^{(2)}$ cresça.

<!--en:5898dc8a-->
- **Reduzindo $20\%$ dos erros até a época 30:** ambos os MLPs convergem para $\sim 87\%$ de acurácia de validação vs. $\sim 84\%$ da regressão softmax, eliminando quase um quinto de todos os erros de classificação.

<!--en:755fdb8f-->
::: {.slide title="Acurácia Média de Validação nas Cinco Épocas Finais"}

<!--en:f2cb0bac-->
[Resumo Quantitativo]{.kicker}

<!--en:8609efb3-->
Calcular a média da acurácia de validação nas épocas 26–30 suaviza as flutuações de época única do SGD e confirma que nossas implementações do zero e concisa coincidem:

<!--en:d58a836d-->
Com $87\text{--}90\%$ de acurácia de treinamento e $\sim 87\%$ de acurácia de validação em $60{,}000$ imagens, nosso MLP de $203{,}530$ parâmetros exibe apenas uma diferença de generalização modesta de poucos pontos após $30$ épocas.

<!--en:ee96356b-->
::: {.slide title="26× Mais FLOPs com Quase Zero Tempo Extra por Época em GPU"}

<!--en:4a0103de-->
[Desempenho de Sistema]{.kicker}

<!--en:d2f9f247-->
Comparar contagens de parâmetros, multiplicações-adições por imagem e segundos reais medidos por época revela uma lição crucial de hardware:

<!--en:243d187d-->
| Modelo | Parâmetros | Multiplicações-adições / imagem | Acurácia de val. (épocas 26–30) |

<!--en:681f2ffb-->
| Regressão softmax ($784 \to 10$) | $7{,}850$ | $7{,}840$ | $\sim 84\%$ |

<!--en:eabb8e0e-->
| MLP ($784 \to 256 \to 10$) | $203{,}530$ | $203{,}264$ | $\sim 87\%$ |

<!--en:9487d631-->
Por que $26\times$ mais aritmética matricial custa quase zero tempo real extra em uma GPU? Na largura $h = 256$, o carregamento de dados em minilotes, a iteração em Python e a latência de lançamento de kernels CUDA dominam a execução — os núcleos tensoriais da GPU concluem a multiplicação matricial $(256 \times 784) \times (784 \times 256)$ em microssegundos.

<!--en:34a3772b-->
::: {.slide title="Características Aprendidas: Padrões de Contraste"}

<!--en:58de2e79-->
[Visualizando os Pesos da Primeira Camada]{.kicker}

<!--en:3c680729-->
Na regressão softmax, as $10$ colunas de pesos tinham de atuar como gabaritos borrados da peça inteira. Remodelar as $10$ colunas de maior norma de $\mathbf{W}^{(1)} \in \mathbb{R}^{784 \times 256}$ em imagens de $28 \times 28$ revela como as unidades ocultas colaboram:

<!--en:a12268b7-->
- **Padrões de contraste:** regiões adjacentes vermelhas (positivas/excitatórias) e azuis (negativas/inibitórias) fazem uma unidade responder ao brilho em um local acompanhado de escuridão ao lado, por exemplo ao longo dos ombros ou das laterais do tronco.

<!--en:4e16e066-->
- **Combinação na camada de saída:** muitas unidades ocultas de grande norma alimentam as quatro peças superiores semelhantes (camisa, camiseta, pulôver, casaco); a camada de saída combina $256$ contrastes desse tipo em suas dez pontuações.

<!--en:6ffe8aba-->
::: {.slide title="Teste de Conceitos: Diagnósticos Pré-Treinamento e Escalonamento"}

<!--en:ffcb46a8-->
[Teste de Conceitos]{.kicker}

<!--en:d13d104a-->
Teste sua compreensão da implementação e dos diagnósticos de MLPs:

<!--en:51a93b64-->
1. **Diagnóstico de inicialização incorreta:** suponha que sua verificação pré-treinamento em $8$ imagens aponte uma perda inicial de entropia cruzada de $14.8$ em vez de $2.30$, e uma fração de ReLUs ativas de $0.50$. De qual bug você deve suspeitar primeiro?

<!--en:e2b4ac5e-->
2. **Diagnóstico de camada morta:** e se a perda inicial for $2.30$, mas a fração de ReLUs ativas for $0.00$ em todo o lote?

<!--en:551ab74c-->
3. **Escalonando para $h = 1{,}024$:** se você alargar a camada oculta de $256$ para $1{,}024$ unidades no Fashion-MNIST, quantos parâmetros e multiplicações-adições por imagem terá o MLP?

<!--en:557b98b6-->
**Respostas:**

<!--en:289757b2-->
1. **A escala inicial dos pesos $\sigma$ é grande demais** (ou pixels `uint8` não escalonados em $[0, 255]$ foram passados em vez de pontos flutuantes em $[0, 1]$), produzindo logits iniciais enormes que atribuem probabilidade quase zero à classe verdadeira.

<!--en:643e8e0f-->
2. **Vieses iniciais negativos** (por exemplo, $\mathbf{b}^{(1)}$ inicializado em $-5$ em vez de $0$), empurrando toda pré-ativação para $z_{ij} < 0$ de modo que todas as unidades ReLU nasçam mortas desde o passo $0$.

<!--en:db4085ec-->
3. **Escalonamento de 4×:** $785 \times 1024 + 1025 \times 10 = 814{,}090$ parâmetros e $784 \times 1024 + 1024 \times 10 = 813{,}056$ multiplicações-adições ($4\times$ o MLP de 256 unidades, $\sim 104\times$ a regressão softmax).

<!--en:ab75e325-->
::: {.slide title="Resumo: Implementando Perceptrons Multicamadas"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:e69a50c4-->
- **Do zero e API concisa:** registrar $\mathbf{W}^{(k)} \sim \mathcal{N}(0, 0.01^2)$ e $\mathbf{b}^{(k)} = \mathbf{0}$ quebra a simetria entre unidades ocultas e equivale a `Sequential(Flatten, Linear(256), ReLU, Linear(10))`.

<!--en:dbf6d464-->
- **Verificação pré-treinamento:** conferir as formas `(8, 256)` e `(8, 10)`, $\text{loss} \approx \log 10 \approx 2.303$ e $50\%$ de ReLUs ativas em $8$ imagens detecta bugs em $<1\textrm{ ms}$.

<!--en:3d3977d0-->
- **Desempenho e características:** $26\times$ mais FLOPs custam $\sim 1\times$ o tempo por época em GPU, enquanto os padrões de contraste aprendidos em $\mathbf{W}^{(1)}$ elevam a acurácia de $84\%$ para $87\%$.
