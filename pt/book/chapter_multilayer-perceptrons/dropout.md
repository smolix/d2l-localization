<!--en:61d6eacc-->
# Dropout

<!--en:a0b2a3fa-->
Quando uma rede sobreparametrizada é treinada por muitas épocas em dados escassos ou ruidosos, ela por fim memoriza idiossincrasias do conjunto de treinamento e rótulos corrompidos (:numref:`sec_generalization_deep`). Enquanto o decaimento de pesos (:numref:`sec_weight_decay`) penaliza pesos grandes e a parada antecipada (:numref:`subsec_early_stopping`) interrompe o treinamento antes da memorização em estágio avançado, o *dropout* :cite:`Hinton.Srivastava.Krizhevsky.ea.2012,Srivastava.Hinton.Krizhevsky.ea.2014` regulariza uma rede injetando ruído multiplicativo diretamente em suas camadas ocultas durante o treinamento: a cada passagem direta, cada unidade oculta é zerada independentemente com probabilidade $p$, forçando cada unidade a aprender características que funcionem de modo confiável sem depender de unidades parceiras específicas (*coadaptação*). No momento de teste, o dropout é desativado e a rede completa é executada de forma determinística.

<!--en:5efc8186-->
Nesta seção, formulamos o mascaramento e o reescalonamento do dropout invertido, implementamo-lo do zero e de forma concisa em um MLP com duas camadas ocultas no Fashion-MNIST e demonstramos, em um experimento com forte ruído de rótulos corrompidos, como o dropout desacelera a memorização e quanta acurácia de validação isso preserva.

<!--en:4d7e7e87-->
## Ruído nas Camadas Ocultas

<!--en:0f0f89be-->
### Mascaramento e Reescalonamento (Dropout Invertido)

<!--en:45a6bf3d-->
Injetar ruído aleatório nas entradas durante o treinamento favorece funções suaves e resilientes a perturbações :cite:`Bishop.1995`; de fato, para um modelo linear $\mathbf{w}^\top\mathbf{x} + b$ sob erro quadrático, somar às entradas ruído independente de média zero e variância $s^2$ acrescenta $s^2\|\mathbf{w}\|_2^2$ à perda esperada, o que equivale ao decaimento de pesos $\ell_2$. O dropout estende a injeção de ruído às camadas ocultas por meio de mascaramento binário aleatório.

<!--en:975cc0ee-->
Para uma ativação oculta $h_j$ e uma *probabilidade de dropout* $p \in [0, 1)$, em cada passo de treinamento sorteamos uma máscara de Bernoulli independente $\xi_j \in \{0, 1\}$ com $P(\xi_j = 0) = p$ e $P(\xi_j = 1) = 1 - p$, e substituímos $h_j$ por

<!--en:c01ee068-->
Dividir as ativações sobreviventes por $1 - p$ durante o treinamento (*dropout invertido*) mantém a esperança não viesada:

<!--en:0d43bfcb-->
Como $\mathbb{E}[h_j'] = h_j$ é preservada durante o treinamento, **no momento da inferência simplesmente desligamos o dropout ($h_j' = h_j$) sem nenhum reescalonamento de pesos**. (Observe que, para um modelo de regressão linear com dropout na entrada, a fórmula da variância $\mathrm{Var}[x_j'] = \frac{p}{1-p}x_j^2$ adiciona uma penalidade *ridge* adaptativa $\mathbb{E}[(\mathbf{w}^\top\mathbf{x}' + b - y)^2] = (\mathbf{w}^\top\mathbf{x} + b - y)^2 + \frac{p}{1-p}\sum_j x_j^2 w_j^2$ à perda quadrática; em uma rede profunda não linear, como $\mathbb{E}[\mathrm{ReLU}(z)] \neq \mathrm{ReLU}(\mathbb{E}[z])$, a rede determinística usada no teste constitui uma aproximação eficaz do comitê de $2^h$ sub-redes rarefeitas — veja os Exercícios :exref:`ex_dropout-monte-carlo-dropout` e :exref:`ex_dropout-geometric-mean`.)

<!--en:50c31334-->
## Implementação

<!--en:3a469f20-->
### A Camada de Dropout

<!--en:86fe8cc3-->
Nossa função do zero `dropout_layer(X, dropout)` sorteia um tensor uniforme em $[0, 1)$, mantém os elementos $\geq$ `dropout` e divide por `1.0 - dropout` (retornando zeros quando `dropout == 1`):

<!--en:fef4737c-->
Vamos testar `dropout_layer` em um tensor de $2 \times 8$ com probabilidades de dropout $0$, $0.5$ e $1$. Também aplicamos $p = 0.2$ a um vetor de um milhão de uns e verificamos que sua média e sua variância empíricas coincidem com os valores teóricos $1$ e $p/(1 - p) = 0.25$.

<!--en:d4963cb5-->
### Definindo e Treinando o Modelo do Zero

<!--en:2d29f689-->
Aplicamos dropout às saídas de cada camada oculta logo após sua ativação ReLU (:numref:`fig_dropout2`) — ativo *apenas* durante o treinamento. Abaixo definimos nosso classificador com duas camadas ocultas inicializado por He, `DropoutMLPScratch` ($784 \to 256 \to 256 \to 10$), com probabilidades de dropout separadas `dropout_1` e `dropout_2`:

<!--en:b5317627-->
![O dropout silencia um subconjunto aleatório de unidades ocultas ($h_2$ e $h_5$ mostradas) e suas conexões incidentes em cada passo de treinamento.](../img/dropout2.svg)

<!--en:0cb00fbd-->
As camadas testam `autograd.is_training()`, que é verdadeiro apenas dentro de `autograd.record()`.

<!--en:ae0b4b2d-->
As camadas testam `self.training`, que `model.eval()` do treinador define como `False`.

<!--en:04c950dd-->
As camadas testam `self.training`, que nosso `Module.call` define a partir do argumento `training` passado pelo Keras.

<!--en:ff8410a7-->
As camadas testam `self.deterministic`, que a visão de avaliação do treinador define como `True`.

<!--en:a63aea76-->
Agora instanciamos `DropoutMLPScratch` com `dropout_1 = 0.2` após a primeira camada oculta, `dropout_2 = 0.5` após a segunda e taxa de aprendizado `lr = 0.1` (empacotando os hiperparâmetros em `hparams` para reutilização mais adiante), e treinamos o modelo por $20$ épocas no Fashion-MNIST:

<!--en:c0d81a71-->
Note que, durante as épocas iniciais, a perda de treinamento fica *acima* da perda de validação porque a perda de treinamento é avaliada com as máscaras ruidosas de dropout ativas, enquanto a perda de validação executa a rede completa determinística.

<!--en:41f09a2d-->
### Implementação Concisa

<!--en:8ff0824f-->
Usando camadas `Dropout` do framework dentro de `Sequential`, podemos expressar exatamente a mesma arquitetura com duas camadas ocultas em poucas linhas:

<!--en:47353cd0-->
## Efeitos do Dropout sob Ruído de Rótulos

<!--en:f05f1e41-->
No conjunto de dados completo de $60{,}000$ imagens do Fashion-MNIST ao longo de 20 épocas, um MLP sem regularização mal apresenta sobreajuste, deixando pouco espaço para o dropout se destacar. Para observar o dropout combatendo uma memorização severa, retornamos ao benchmark de $1{,}000$ imagens com rótulos ruidosos da :numref:`subsec_early_stopping`, corrompendo aleatoriamente $40\%$ dos rótulos de treinamento via `d2l.corrupt` ($\sim 36\%$ de rótulos incorretos, indexados pela máscara booleana `wrong = labels != y`):

<!--en:f0109cff-->
Treinamos agora `DropoutMLP` por $200$ épocas em `(X, labels)` com probabilidade de dropout `p = 0` (sem dropout) versus `p = 0.5` em ambas as camadas ocultas, usando `d2l.Tracker` para registrar a acurácia no subconjunto de treinamento corrompido `X[wrong]` juntamente com a acurácia de validação retida em `X_val`:

<!--en:ede111f2-->
Observe as duas trajetórias:

<!--en:97b673e3-->
- **Sem dropout ($p = 0$):** até a época 100, o MLP memoriza $100\%$ dos rótulos de treinamento corrompidos, e a acurácia de validação cai $\sim 10$ pontos percentuais em relação ao seu pico inicial.

<!--en:47caeb0e-->
- **Com dropout ($p = 0.5$):** a memorização de rótulos incorretos desacelera. Na época 200, o MLP reproduz aproximadamente $70$–$85\%$ deles em vez de todos, e a acurácia de validação nas 10 épocas finais é **3 a 6 pontos percentuais maior** do que a da rede não regularizada. A curva de rótulos incorretos continua subindo, porém: o dropout retarda o dano em vez de eliminá-lo, razão pela qual é combinado com a parada antecipada.

<!--en:51962aae-->
Na prática, o dropout é mais valioso precisamente quando o número de parâmetros supera em muito o tamanho do conjunto de dados e o treinamento se estende por muitas épocas (como nos classificadores de visão do início da década de 2010, tais como a AlexNet na :numref:`sec_alexnet`); no pré-treinamento de passagem única de modelos fundacionais ou diretamente antes de camadas de normalização em lote (:numref:`sec_batch_norm`, em que a inflação de variância de $1/(1-p)$ do dropout durante o treinamento cria um deslocamento de variância entre treinamento e teste :cite:`Li.Chen.Hu.ea.2019`), o dropout costuma ser reduzido ou omitido.

<!--en:30ac03ff-->
## Resumo

<!--en:a75b41b0-->
O dropout invertido zera cada ativação oculta independentemente com probabilidade $p$ e reescalona as ativações sobreviventes por $1/(1 - p)$ durante o treinamento. Como esse reescalonamento preserva $\mathbb{E}[h_j'] = h_j$ enquanto injeta variância $\frac{p}{1 - p}h_j^2$, a rede completa sem máscara é executada de forma determinística no momento de teste sem nenhum reescalonamento de pesos. Em conjuntos de dados pequenos ou ruidosos nos quais a contagem de parâmetros excede em muito o tamanho amostral, o dropout desencoraja a coadaptação frágil entre unidades ocultas, desacelera a memorização de rótulos corrompidos e eleva a acurácia em dados retidos em vários pontos percentuais. Como retarda a memorização final em vez de impedi-la, o dropout funciona melhor em conjunto com a parada antecipada e o decaimento de pesos.

<!--en:2294243a-->
## Exercícios

<!--en:75cbaf74-->
1. [code] **Probabilidades de dropout.** O modelo desta seção descarta unidades com probabilidade 0.2 após a primeira camada oculta e 0.5 após a segunda.
    1. Treine-o com as duas probabilidades trocadas, com ambas iguais a 0.5 e com ambas iguais a 0.8. Para cada execução, informe a melhor acurácia de validação. Qual camada tolera a probabilidade mais alta?
    1. O `Trainer` calcula a perda de treinamento que ele traça com as máscaras ligadas. Após o treinamento, avalie a perda nas imagens de treinamento com as máscaras desligadas e compare a diferença entre a perda de treinamento e a de validação para as redes treinadas com e sem dropout.

<!--en:d9ad732f-->
1. **Dropout e inicialização de He.** A inicialização de He da :numref:`subsec_he_init` escolhe a variância dos pesos de modo que o quadrado médio das pré-ativações permaneça o mesmo de camada em camada.
    1. Durante o treinamento, por qual fator o dropout com probabilidade $p$ altera o quadrado médio das pré-ativações da camada seguinte? Dê o fator para cada uma das duas camadas de dropout do modelo desta seção.
    1. Em uma rede com $K - 1$ camadas ocultas, cada uma seguida por dropout com probabilidade $p$, como esse fator cresce com $K$? A inicialização deveria corrigi-lo, dado que a rede é executada sem dropout no momento de teste? Relacione sua resposta ao descompasso entre treinamento e teste que o dropout provoca antes de uma camada de normalização em lote.

<!--en:6f5aa4d6-->
1. [code] **Dropout de Monte Carlo.** Em vez de desligar o dropout no momento de teste, mantenha-o ligado no `DropoutMLPScratch` já treinado e execute $T = 20$ passagens diretas por imagem de validação, calculando em seguida a média das saídas softmax :cite:`Gal.Ghahramani.2016`. Compare a acurácia e a calibração (a média da maior probabilidade softmax em relação à acurácia) com as da passagem única da rede completa. Como a acurácia muda à medida que $T$ cresce de 1 a 20?
   :exlabel:`ex_dropout-monte-carlo-dropout`

<!--en:db8d98d7-->
1. [code] **Dropout e decaimento de pesos.** O decaimento de pesos e o dropout regularizam o modelo desta seção por mecanismos distintos. Meça cada execução pela melhor acurácia de validação e pela diferença entre a perda de treinamento e a de validação, avaliando ambas as perdas com as máscaras desligadas.
    1. Com ambas as probabilidades de dropout iguais a zero, adicione decaimento de pesos como na :numref:`sec_weight_decay` nas intensidades $\lambda \in \{10^{-4}, 10^{-3}, 10^{-2}\}$. Compare essas execuções com as execuções com e sem dropout desta seção.
    1. Mantenha as probabilidades de dropout em 0.2 e 0.5 e adicione decaimento de pesos nas mesmas intensidades. Os efeitos dos dois regularizadores são aditivos, apresentam retornos decrescentes ou se anulam mutuamente?

<!--en:3505f5e8-->
1. **Dropout no momento de teste.** ● Defina `dropout_1` como zero, de modo que apenas a segunda camada oculta seja mascarada, e faça $\boldsymbol{\xi}$ percorrer suas máscaras. Sejam $\mathbf{o}(\boldsymbol{\xi})$ e $\hat{\mathbf{y}}(\boldsymbol{\xi})$ os logits e a saída softmax sob a máscara $\boldsymbol{\xi}$, que ocorre com probabilidade $P(\boldsymbol{\xi})$. Mostre que os logits da rede completa são iguais a $\sum_{\boldsymbol{\xi}} P(\boldsymbol{\xi})\, \mathbf{o}(\boldsymbol{\xi})$. Mostre ainda que sua saída softmax é igual à média geométrica ponderada normalizada

    $$\tilde{y}_j = \frac{\prod_{\boldsymbol{\xi}} \hat{y}_j(\boldsymbol{\xi})^{P(\boldsymbol{\xi})}}{\sum_k \prod_{\boldsymbol{\xi}} \hat{y}_k(\boldsymbol{\xi})^{P(\boldsymbol{\xi})}}.$$

    Explique por que nenhuma das duas igualdades vale em geral quando `dropout_1` é não nulo.
   :exlabel:`ex_dropout-geometric-mean`

<!--en:f1aa5423-->
[Discussões](https://d2l.discourse.group/t/100)

<!--en:0f39d062-->
[Discussões](https://d2l.discourse.group/t/101)

<!--en:02567678-->
[Discussões](https://d2l.discourse.group/t/261)

<!--en:a723aec0-->
[Discussões](https://d2l.discourse.group/t/17987)

<!--en:abfa3783-->
Dropout: Regularização via Ruído Multiplicativo nas Camadas Ocultas<br>**coadaptação · dropout invertido $1/(1-p)$ · semântica de treinamento vs. teste · desacelerando a memorização de rótulos ruidosos**

<!--en:c85aadba-->
::: {.slide title="Por Que Injetar Ruído Aleatório em Unidades Ocultas?"}

<!--en:fe8bdd90-->
[Motivação e Coadaptação]{.kicker}

<!--en:17115cf4-->
- **Três regularizadores complementares:** o decaimento de pesos penaliza normas de pesos grandes $\|\mathbf{W}\|_{\textrm{F}}^2$; a parada antecipada interrompe antes da memorização tardia de ruído; o **dropout** (Srivastava et al., 2014) zera aleatoriamente cada unidade oculta com probabilidade $p$ a cada passo de treinamento.

<!--en:d367b0d1-->
- **Prevenindo a coadaptação entre unidades ocultas:** quando as unidades estão sempre presentes juntas, grupos de neurônios podem conspirar para corrigir erros isolados de treinamento. O mascaramento aleatório força cada unidade a extrair características úteis ao lado de subconjuntos aleatórios de parceiras.

<!--en:a48c14f4-->
::: {.slide title="Aquecimento: Ruído de Entrada Equivale ao Decaimento de Pesos L2"}

<!--en:677b1197-->
[Ruído como Regularização]{.kicker}

<!--en:a4dc89de-->
- **Equivalência de Bishop (1995):** perturbar as entradas com ruído de média zero $\boldsymbol{\epsilon}$ e variância $s^2$ tem termo cruzado nulo ($\mathbb{E}[\boldsymbol{\epsilon}] = \mathbf{0}$) e adiciona uma penalidade *ridge* $\ell_2$ exata $s^2\|\mathbf{w}\|_2^2$.

<!--en:9b65913a-->
- **Do ruído aditivo ao multiplicativo:** o dropout estende a injeção de ruído ao mascaramento multiplicativo binário em todas as camadas ocultas.

<!--en:1d5a6fda-->
::: {.slide title="Dropout Invertido: Mascaramento e Reescalonamento por 1/(1 − p)"}

<!--en:6f14e397-->
[Formulação Matemática]{.kicker}

<!--en:feb83ec5-->
- **Esperança de treinamento não viesada ($\mathbb{E}[h_j'] = h_j$):** dividir as unidades sobreviventes por $1 - p$ durante o treinamento garante $\mathbb{E}[h_j'] = p \cdot 0 + (1 - p)\frac{h_j}{1 - p} = h_j$.

<!--en:c8f9ea6a-->
- **Sobrecusto zero no teste:** na inferência, simplesmente desativamos o dropout ($h_j' = h_j$), sem necessidade de reescalonar os pesos.

<!--en:d6d78254-->
::: {.slide title="Inflação de Variância sob o Dropout Invertido"}

<!--en:e608a2ca-->
[Escalonamento do Segundo Momento]{.kicker}

<!--en:79b09a6e-->
- **Escala do ruído multiplicativo:** em $p = 0.5$, as sobreviventes dobram ($2\times$) e o desvio padrão injetado equivale a $100\%$ de $|h_j|$; em $p = 0.8$, as sobreviventes são multiplicadas por $5\times$ ($\textrm{std} = 2|h_j|$).

<!--en:3a4d2ed7-->
- **Deslocamento do segundo momento:** como o treinamento infla $\mathbb{E}[(h_j')^2]$ por $\frac{1}{1-p}$, colocar o dropout diretamente antes do BatchNorm desloca sua variância móvel entre o treinamento e a inferência.

<!--en:2ab8cadc-->
::: {.slide title="Penalidade Ridge Adaptativa vs. Descompasso Não Linear no Teste"}

<!--en:9e4ccb43-->
[Exatidão Linear vs. Aproximação ReLU]{.kicker}

<!--en:ec10d4d7-->
Como a rede determinística de teste ($h_j' = h_j$) se relaciona às $2^h$ sub-redes aleatórias amostradas durante o treinamento?

<!--en:2c5c5429-->
**1. Penalidade *ridge* adaptativa exata em uma camada linear:**

<!--en:e6075348-->
- Penaliza cada peso $w_j^2$ proporcionalmente à energia de sua característica $x_j^2$ (características frequentes sofrem regularização mais intensa).

<!--en:e19a6e3b-->
**2. Descompasso de esperança não linear ($\mathbb{E}[\mathrm{ReLU}(z)] \neq \mathrm{ReLU}(\mathbb{E}[z])$):**

<!--en:487e66ce-->
| $(h_1', h_2')$ em $p = 0.5$ | $(0, 0)$ | $(2, 0)$ | $(0, 2)$ | $(2, 2)$ |

<!--en:f2de7e52-->
| Pré-ativação $z = h_1' - h_2'$ | $0$ | $+2$ | $-2$ | $0$ |

<!--en:75365b9c-->
- A média das ReLUs rarefeitas é $\mathbb{E}[\mathrm{ReLU}(z)] = 0.5$, enquanto a rede determinística de teste fornece $\mathrm{ReLU}(\mathbb{E}[z]) = \mathrm{ReLU}(0) = 0$.

<!--en:552dc9c0-->
::: {.slide title="Implementando o Dropout Invertido em Três Linhas de Código"}

<!--en:e0151bb4-->
[Camada do Zero]{.kicker}

<!--en:9cfc761a-->
Nossa `dropout_layer(X, dropout)` sorteia números aleatórios uniformes em $[0, 1)$, mantém os elementos $\ge p$ e reescalona por $1 / (1 - p)$:

<!--en:fedcb087-->
::: {.slide title="Onde o Dropout Fica em um MLP Multicamadas"}

<!--en:beee0837-->
[Arquitetura e Alternância de Modo]{.kicker}

<!--en:75453b18-->
Inserimos o dropout imediatamente após a ativação ReLU de cada camada oculta — ativo **apenas durante o treinamento** e ignorado na validação/inferência:

<!--en:f920b335-->
- **MLP com duas camadas ocultas no Fashion-MNIST:** $784 \to 256 \to 256 \to 10$ ($269{,}322$ parâmetros, inicializados por He).

<!--en:4ee54bf3-->
- **Esquema de dropout por camada:** menor dropout perto da entrada (`dropout_1 = 0.2`) para preservar o sinal das características brutas; maior dropout nas camadas mais profundas (`dropout_2 = 0.5`), onde o risco de coadaptação é mais elevado.

<!--en:3d66c908-->
- **Passagem reversa mascarada automaticamente:** como $h_j' = \frac{\xi_j}{1 - p}h_j$, a diferenciação automática multiplica os gradientes das unidades descartadas por $0$ e os das unidades sobreviventes por $\frac{1}{1 - p}$.

<!--en:dc3fb122-->
::: {.slide title="Definindo e Treinando DropoutMLPScratch"}

<!--en:f6f46dbb-->
[Modelo do Zero]{.kicker}

<!--en:9676c0e6-->
Em `DropoutMLPScratch`, protegemos cada chamada a `dropout_layer` com o indicador de modo de treinamento do framework:

<!--en:b32bb124-->
::: {.slide title="Curva de Treinamento de 20 Épocas no Fashion-MNIST Completo"}

<!--en:0b6411a5-->
[Benchmark no Conjunto Completo]{.kicker}

<!--en:af67f020-->
Treinar `DropoutMLPScratch` por $20$ épocas em todas as $60{,}000$ imagens atinge $\sim 87\%$ de acurácia de validação:

<!--en:0523388a-->
- **Por que a perda de treinamento fica *acima* da perda de validação no início:** `train_loss` é avaliada em redes ruidosas e rarefeitas ($p_1 = 0.2, p_2 = 0.5$), ao passo que `val_loss` utiliza a aproximação limpa de comitê sem máscara.

<!--en:a6022661-->
- **Pouco sobreajuste em $60{,}000$ imagens limpas:** ao longo de $20$ épocas, até mesmo um MLP sem regularização mal sobreajusta o conjunto completo — para ver o verdadeiro poder do dropout, testamos a seguir sob ruído de rótulos.

<!--en:5262f50c-->
::: {.slide title="Implementação Concisa com Camadas Dropout do Framework"}

<!--en:05952cca-->
[API de Alto Nível]{.kicker}

<!--en:2d4e70db-->
Contêineres `Sequential` do framework intercalam módulos `Dropout(p)` após cada `ReLU`, alternando automaticamente as máscaras entre os modos `train` e `eval` dentro de `Trainer`:

<!--en:0933aeea-->
::: {.slide title="Combatendo a Memorização sob 40% de Corrupção de Rótulos"}

<!--en:9c425cb9-->
[Teste de Estresse com Ruído de Rótulos]{.kicker}

<!--en:b5b23e5d-->
No benchmark de $1{,}000$ imagens com $40\%$ dos rótulos sorteados novamente ($\sim 36\%$ incorretos), treinamos `DropoutMLP` por $200$ épocas com $p = 0$ vs. $p = 0.5$:

<!--en:ec5ac706-->
- **Sem dropout ($p = 0$, azul):** memoriza $100\%$ dos rótulos incorretos até a época 100 (`C0--`), derrubando a acurácia de validação (`C0-`) em $\sim 10$ pontos em relação ao seu pico inicial.

<!--en:fdefe227-->
- **Com dropout ($p = 0.5$, laranja):** desacelera a memorização de rótulos incorretos (`C1--`, $70$–$85\%$ reproduzidos na época 200 e ainda subindo) e termina **3 a 6 pontos percentuais acima** em acurácia de validação (`C1-`).

<!--en:0821d58e-->
::: {.slide title="Três Interpretações Complementares do Dropout"}

<!--en:2d703e6e-->
[Perspectivas Teóricas]{.kicker}

<!--en:1ef0f1c3-->
- **Regularização adaptativa por ruído:** injeta variância multiplicativa $\mathrm{Var}[h_j'] = \frac{p}{1-p}h_j^2$, penalizando pesos de características de alta energia $\propto \frac{p}{1-p}x_j^2 w_j^2$.

<!--en:6901205e-->
- **Anticoadaptação (Hinton et al.):** qualquer par de unidades coocorre com probabilidade $(1 - p)^2$ ($25\%$ em $p = 0.5$), desfazendo conspirações frágeis entre múltiplas unidades sobre rótulos ruidosos.

<!--en:0bb787ad-->
- **Comitê implícito de sub-redes:** compartilha pesos entre $2^h$ sub-redes rarefeitas ($2^{512} \approx 10^{154}$ máscaras em nosso MLP de 2 camadas).

<!--en:1ed0b0a3-->
::: {.slide title="Quando Usar o Dropout — e Quando Evitá-lo"}

<!--en:57bd6a5d-->
[Diretrizes Modernas de Engenharia]{.kicker}

<!--en:69ef322e-->
- **Camadas densas em dados pequenos/ruidosos ($p \in [0.2, 0.5]$):** uma razão $p/n$ alta ao longo de muitas épocas cria forte risco de coadaptação.

<!--en:e85e86fe-->
- **Transformers de múltiplas épocas ($p \approx 0.1$) vs. LLMs de época única ($p = 0.0$):** o pré-treinamento de passagem única sobre trilhões de tokens vê dados inéditos a cada passo, de modo que a memorização entre épocas não se acumula.

<!--en:f5039e95-->
- **Evite diretamente antes de BatchNorm ($p = 0.0$):** a inflação do segundo momento $\frac{1}{1-p}$ durante o treinamento provoca um deslocamento de variância entre treinamento e teste nas estatísticas móveis do BatchNorm (Li et al., 2019).

<!--en:b7ce1573-->
::: {.slide title="Teste de Conceitos: Dropout Invertido, Parceiras e Variância"}

<!--en:ffcb46a8-->
[Teste de Conceitos]{.kicker}

<!--en:79ad73f0-->
Teste seu domínio da matemática e do comportamento de sistema do dropout:

<!--en:847acf37-->
1. **Dropout extremo ($p = 0.8$):** se uma unidade oculta tem ativação $h_j = 1.0$ e aplicamos dropout invertido com $p = 0.8$, que valor assume uma unidade sobrevivente e quais são $\mathbb{E}[h_j']$ e $\mathrm{Var}[h_j']$?

<!--en:31170022-->
2. **Probabilidade de coadaptação entre parceiras:** em uma camada oculta de 256 unidades com $p = 0.5$, quantas unidades sobrevivem em média por exemplo e em que fração dos passos de treinamento três unidades parceiras específicas $(j_1, j_2, j_3)$ estão *todas* ativas simultaneamente?

<!--en:f60f0533-->
3. **Esquecer de desligar o dropout no teste:** que sintomas surgem se você deixar acidentalmente o modelo em modo de treinamento durante a validação?

<!--en:557b98b6-->
**Respostas:**

<!--en:fac36778-->
1. **Em $p = 0.8$:** as sobreviventes são escalonadas para $1 / (1 - 0.8) = 5.0$ (ocorrendo $20\%$ das vezes). A média é $\mathbb{E}[h_j'] = 0.2 \times 5.0 = 1.0$, e a variância é $\mathrm{Var}[h_j'] = \frac{0.8}{0.2}(1.0)^2 = 4.0$ (desvio padrão $2.0 = 2|h_j|$).

<!--en:a2538629-->
2. **Sobrevivência de parceiras:** em média $256 \times 0.5 = 128$ unidades sobrevivem, e qualquer trinca $(j_1, j_2, j_3)$ coocorre em apenas $(1 - 0.5)^3 = 1/8 = 12.5\%$ dos passos.

<!--en:de046b62-->
3. **Bug no momento de teste:** as predições de validação tornam-se não determinísticas entre chamadas e sofrem menor acurácia em passagem única (a menos que tenham a média calculada ao longo de $T \ge 20$ passagens de Monte Carlo).

<!--en:fdbcfd4c-->
::: {.slide title="Resumo: Regularização por Dropout"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:f2929934-->
- **Máscara invertida não viesada:** $h_j' = \frac{\xi_j h_j}{1 - p}$ mantém $\mathbb{E}[h_j'] = h_j$ durante o treinamento para que a rede de teste seja executada totalmente sem reescalonamento ($h_j' = h_j$).

<!--en:dcaa35e8-->
- **Regularização adaptativa:** injeta variância multiplicativa $\mathrm{Var}[h_j'] = \frac{p}{1-p}h_j^2$, atuando como uma penalidade $\ell_2$ ponderada por energia em camadas lineares.

<!--en:13511773-->
- **Impacto empírico:** no Fashion-MNIST com $40\%$ de corrupção ($n = 1{,}000$), $p = 0.5$ desacelera a memorização de rótulos incorretos e eleva a acurácia de validação em $3$–$6$ pontos percentuais.
