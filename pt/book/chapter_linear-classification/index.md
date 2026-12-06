<!--en:768360f4-->
# Classificação Linear

<!--en:0bb62bb9-->
No :numref:`chap_regression`, nosso objetivo era prever uma grandeza contínua, como o preço de venda de um imóvel. Muitas tarefas pedem, em vez disso, uma categoria discreta: a foto de um catálogo online retrata uma camisa, um casaco ou uma sandália, jamais “5.5” de qualquer coisa. Simplesmente numerar as categorias de 1 a 10 e aplicar regressão linear falha gravemente, porque impõe uma ordenação arbitrária como se um pulôver ficasse a meio caminho entre uma calça e um vestido, além de deixar o modelo incapaz de expressar incerteza calibrada (“provavelmente uma camisa, possivelmente um pulôver”).

<!--en:586df2de-->
Felizmente, quase toda a nossa maquinaria de treinamento para regressão — carregadores de dados em minilotes, passagens diretas vetorizadas, diferenciação automática e SGD em minilotes — transfere-se diretamente para a *classificação*. Apenas três ingredientes mudam: representamos categorias não ordenadas por *vetores one-hot*, calculamos uma pontuação linear (*logit*) por categoria e as normalizamos pela função *softmax* em uma distribuição de probabilidade, e substituímos o erro quadrático pela *perda de entropia cruzada* (deduzida a partir da máxima verossimilhança sob um modelo categórico de rótulos, assim como o erro quadrático surgiu do ruído gaussiano). Quase todo classificador neural deste livro, até os grandes modelos de linguagem, termina nessa camada softmax e treina sob essa perda.

<!--en:c5bbaa25-->
Primeiro formulamos a regressão softmax e a perda de entropia cruzada, deduzimos seu gradiente residual $\hat{\mathbf{y}} - \mathbf{y}$ e a conectamos à teoria da informação de Shannon (:numref:`sec_softmax`). Em seguida, construímos um fluxo reutilizável de imagens `FashionMNIST` (:numref:`sec_fashion_mnist`) e implementamos a regressão softmax tanto do zero quanto de forma concisa (:numref:`sec_softmax_scratch`), diagnosticando erros com matrizes de confusão e gabaritos aprendidos de $28 \times 28$ enquanto eliminamos o overflow e o underflow em ponto flutuante com uma perda log-sum-exp fundida.

<!--en:3a0e3086-->
Onde a classificação se afasta nitidamente da regressão é na *avaliação* e na *implantação*, que ocupam a segunda metade do capítulo. A acurácia bruta engana sempre que exemplos positivos são raros ou os erros carregam custos desiguais, motivando precisão, revocação, limiares sensíveis ao custo e diagnósticos de calibração (:numref:`sec_classification`). Mesmo em classes balanceadas, um conjunto de teste finito traz barras de erro estatísticas que se desgastam sob reúso repetido, conduzindo-nos às cotas de Hoeffding, ao sobreajuste adaptativo e à teoria de Vapnik–Chervonenkis (VC) (:numref:`chap_classification_generalization`). Por fim, a :numref:`sec_environment-and-distribution-shift` pergunta o que acontece quando os dados de implantação se afastam da distribuição de treinamento, desenvolvendo a correção de mudança de covariáveis ponderada por importância, a estimação de mudança de rótulos via matriz de confusão e defesas contra laços descontrolados de retroalimentação.

<!--en:53a3d02e-->
Redes Neurais Lineares para Classificação: De Logits a Decisões Confiáveis<br>**rótulos one-hot · softmax · entropia cruzada · Fashion-MNIST · calibração · generalização · mudança de distribuição**

<!--en:f8833c6b-->
::: {.slide title="Por Que a Classificação Precisa de Perda e Diagnósticos Próprios"}

<!--en:1f3b154f-->
[O Desafio Central]{.kicker}

<!--en:6846f0a9-->
Prever uma categoria discreta não ordenada ($y \in \{1, \ldots, q\}$) difere da regressão contínua de três maneiras fundamentais:

<!--en:a88f331f-->
- **Códigos inteiros arbitrários distorcem a geometria:** numerar dez peças de $1$ a $10$ sob perda quadrática penaliza camiseta ($1$) $\to$ bota ($10$) $81\times$ mais do que camiseta ($1$) $\to$ calça ($2$).

<!--en:8b78f045-->
- **A acurácia bruta esconde falhas assimétricas:** com $1\%$ de prevalência da doença, prever sempre *saudável* marca $99\%$ de acurácia detectando $0\%$ dos pacientes doentes.

<!--en:3f28b9a2-->
- **Conjuntos de teste atestam apenas sua própria distribuição:** um modelo linear com $85\%$ de acurácia na origem pode colapsar para $\sim 50\%$ sob mudança na implantação.

<!--en:5ab41206-->
::: {.slide title="Da Regressão à Classificação: O Que Muda"}

<!--en:a1c79e72-->
[A Receita de Modelagem]{.kicker}

<!--en:416c0c4a-->
Nosso fluxo de treinamento em regressão — carregadores de minilotes, GEMM vetorizada, diferenciação automática e SGD — mantém-se com três atualizações pontuais:

<!--en:b8e2a924-->
- **Alvo one-hot e cabeça com múltiplos logits:** substitua escalares $y \in \mathbb{R}$ e $\hat{y}$ por vetores one-hot $\mathbf{y} \in \{0, 1\}^q$ e $q$ logits afins $\mathbf{o} = \mathbf{W}^\top\mathbf{x} + \mathbf{b}$ normalizados via $\hat{\mathbf{y}} = \mathrm{softmax}(\mathbf{o})$.

<!--en:e3dd7b1d-->
- **Perda de verossimilhança por entropia cruzada:** substitua o erro quadrático gaussiano pela log-verossimilhança negativa categórica $l(\mathbf{y}, \hat{\mathbf{y}}) = -\sum_{j=1}^q y_j \log \hat{y}_j = -\log \hat{y}_y$.

<!--en:92befe33-->
- **Mesma forma residual do gradiente:** o gradiente em relação aos logits simplifica-se para $\nabla_{\mathbf{o}}\, l = \hat{\mathbf{y}} - \mathbf{y}$ (previsão menos alvo).

<!--en:5ae0c3fe-->
::: {.slide title="Arquitetura e Roteiro do Capítulo §{num:chap_classification}"}

<!--en:99e0030a-->
[Roteiro do Capítulo]{.kicker}

<!--en:7e143e5a-->
As seis seções avançam da formulação matemática e dos dados de referência à implementação, às métricas de decisão, às garantias estatísticas e à robustez na implantação:

<!--en:c8693da4-->
- **Modelo e fluxo de dados (§{sec_softmax}–§{sec_softmax_scratch}):** probabilidades softmax, perda de entropia cruzada, `DataModule` do Fashion-MNIST ($60\text{k} + 10\text{k}$ peças), classe base `Classifier`, matrizes de confusão $10\times 10$ e perda LogSumExp fundida.

<!--en:7f5ddf9f-->
- **Decisões, cotas e mudança (§{sec_classification}–§{sec_environment-and-distribution-shift}):** precisão/revocação, limiares de custo de Bayes, calibração via ECE, barras de erro de teste ($\le 0.5/\sqrt{n}$), sobreajuste adaptativo, dimensão VC e correção de mudança de covariáveis e de rótulos.

<!--en:268ead54-->
::: {.slide title="Referências Empíricas Concretas ao Longo de Cada Seção"}

<!--en:4ed205ed-->
[Âncoras Empíricas]{.kicker}

<!--en:f91443c1-->
Cada conceito deste capítulo está ancorado em números concretos e experimentos reprodutíveis:

<!--en:58cb1508-->
- **Modelo central (§{sec_softmax}–§{sec_softmax_scratch}):** logits didáticos $2\times 2$ $(1.0, 2.2, 0.3) \to (0.21, 0.69, 0.10)$ ($0.37\text{ nats}$); classificador de $7{,}850$ parâmetros no Fashion-MNIST atingindo $\sim 83\%$ de acurácia de validação em $10$ épocas.

<!--en:a0955624-->
- **Auditoria e mudança (§{sec_classification}–§{sec_environment-and-distribution-shift}):** triagem com $1\%$ de prevalência ($90\%$ de revocação $\to 15.4\%$ de precisão, $\tau^* \approx 1\%$ com custo $100:1$); raio normal de $\pm 0.7\%$ vs. Hoeffding de $\pm 1.4\%$ em $n=10\text{k}$; ponderação por importância ($\sim 55\% \to 95\%$) e recuperação de mudança de rótulos via $\mathbf{C}^{-1}\boldsymbol{\mu}$.

<!--en:55017918-->
::: {.slide title="Teste de Conceitos e Guia de Estudo do Capítulo"}

<!--en:7a972241-->
[Autoavaliação]{.kicker}

<!--en:73302fd2-->
Antes de mergulhar na §{sec_softmax}, teste sua intuição em três perguntas fundamentais que motivam o capítulo:

<!--en:0b028eac-->
1. **Número de saídas:** por que um classificador linear de 10 classes em imagens $28 \times 28$ exige $7{,}850$ parâmetros em vez dos $785$ parâmetros usados na regressão linear?

<!--en:9c4d1a39-->
2. **Faixa numérica:** em ponto flutuante de precisão simples (`float32`), por que avaliar $\exp(1000) / (\exp(1000) + \exp(0) + \exp(0))$ retorna `NaN` mesmo que a razão matemática seja $1$?

<!--en:4deeeb78-->
3. **Precisão da avaliação:** se dois modelos diferem por $0.3$ ponto percentual em um conjunto de teste de $10{,}000$ imagens em torno de $83\%$ de acurácia, essa diferença é estatisticamente distinguível do ruído amostral?

<!--en:c5f3f3eb-->
**Respostas:** **(1)** Cada uma das $q = 10$ classes precisa de seu próprio vetor de pesos $\mathbf{w}_j$ de $784$ pixels e viés $b_j$ para pontuar a classe $j$ frente às demais ($784 \times 10 + 10 = 7{,}850$). **(2)** `float32` sofre overflow para `inf` em torno de $\exp(88.7) \approx 3.4 \times 10^{38}$, transformando a razão em $\infty / \infty = \texttt{NaN}$; subtrair primeiro $\max_k o_k = 1000$ mantém todos os expoentes $\le 0$. **(3)** Não: em $\epsilon = 0.17$ e $n = 10{,}000$, o erro padrão de um único modelo é $\sqrt{0.17 \times 0.83 / 10{,}000} \approx 0.38$ ponto percentual (raio de $95\%$ igual a $\pm 0.74$ ponto).
