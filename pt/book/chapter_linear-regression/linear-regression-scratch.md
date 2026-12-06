<!--en:bf55a7a0-->
# Implementação da Regressão Linear do Zero

<!--en:6c096796-->
Agora que já dispomos da teoria da regressão linear (:numref:`sec_linear_regression`) e de um conjunto de dados sintético com parâmetros verdadeiros conhecidos (:numref:`sec_synthetic-regression-data`), estamos prontos para levar ambos ao código. Nesta seção, construímos do zero cada componente do pipeline de treinamento — inicialização de parâmetros, passagem direta linear, perda quadrática, diferenciação automática, iterador de minilotes e laço de atualização do SGD — apoiando-nos apenas em aritmética básica de tensores e diferenciação automática. Escrever cada etapa à mão remove mecanismos ocultos para que possamos enxergar como os gradientes fluem e como hiperparâmetros como a taxa de aprendizado moldam a convergência. Uma vez clara cada peça em movimento, a :numref:`sec_oo-design` organiza esses componentes em classes reutilizáveis (`Module`, `DataModule` e `Trainer`), e a :numref:`sec_linear_concise` reescreve o mesmo modelo em poucas linhas usando camadas, funções de perda nativas e otimizadores dos frameworks.

<!--en:1396cf9a-->
## Modelo, Perda e Gradiente

<!--en:ddf0cb95-->
Comecemos gerando $2{,}000$ exemplos sintéticos ($1{,}000$ para treinamento e $1{,}000$ para validação) com parâmetros verdadeiros $\mathbf{w}^* = (2, -3.4)^\top$, $b^* = 4.2$ e ruído $\sigma = 0.01$:

<!--en:4eeafb8a-->
### Os Parâmetros

<!--en:0c91ca15-->
Nosso modelo possui um vetor de pesos $\mathbf{w} \in \mathbb{R}^2$ e um viés escalar $b \in \mathbb{R}$. Inicializamos os pesos com pequenos sorteios aleatórios de $\mathcal{N}(0, 0.01^2)$ e definimos o viés como $0$ (na regressão linear, começar tudo em zero funciona igualmente bem — veja o Exercício :exref:`ex_linear-regression-scratch-initialization` —, embora quebrar simetrias com pesos aleatórios se torne essencial quando empilharmos camadas ocultas no :numref:`chap_perceptrons`).

<!--en:18f3ed98-->
Definimos `requires_grad=True` em ambos os tensores para que o mecanismo de autograd do PyTorch registre todas as operações que os envolvem.

<!--en:b9d0e3cc-->
Chamamos `attach_grad()` em ambos os parâmetros para alocar buffers de gradiente e instruir o MXNet a rastrear operações dentro de `autograd.record()`.

<!--en:e4c67612-->
Encapsulamos ambos os tensores em `tf.Variable`, que `GradientTape` do TensorFlow monitora automaticamente.

<!--en:4e829160-->
Os arrays do JAX são valores imutáveis; `jax.grad` diferencia funções puras diretamente em relação aos seus argumentos sem alterar sinalizadores nos arrays.

<!--en:9a7f0043-->
### A Passagem Direta

<!--en:ac1c3252-->
Dada uma matriz de projeto do minilote $\mathbf{X} \in \mathbb{R}^{|\mathcal{B}| \times d}$, parâmetros $\mathbf{w} \in \mathbb{R}^{d \times 1}$ e viés escalar $b$, a previsão linear $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b$ é um único produto matriz-vetor somado a uma adição com broadcasting:

<!--en:762f27d1-->
### A Perda

<!--en:348530b5-->
Em seguida, implementamos o erro quadrático médio $L(\mathbf{w}, b) = \frac{1}{2|\mathcal{B}|}\sum_{i \in \mathcal{B}} (\hat{y}^{(i)} - y^{(i)})^2$. Remodelamos `y` em um vetor coluna `(-1, 1)` para coincidir com `y_hat`: se um tensor tivesse forma `(n, 1)` e o outro `(n,)`, subtraí-los faria broadcasting silenciosamente para uma matriz `(n, n)` contendo todas as diferenças entre pares. O que torna esse bug traiçoeiro é que o treinamento não falha. A média sobre todas as $n^2$ diferenças quadráticas é mínima quando toda previsão iguala a média dos rótulos; assim, o SGD leva $\mathbf{w}$ a $\mathbf{0}$ e $b$ a $\bar{y}$, e a perda cai suavemente até metade da variância dos rótulos, $\frac{1}{2}(2^2 + 3.4^2) \approx 7.8$ em nossos dados. Uma curva de perda decrescente é, portanto, evidência fraca de que o código esteja correto. Mais adiante nesta seção, conferimos a perda contra o valor que ela deve atingir e os parâmetros contra os valores verdadeiros.

<!--en:699278a4-->
### O Gradiente

<!--en:7ced92d2-->
Antes de deixar a diferenciação automática assumir o trabalho, verifiquemos em um único minilote de 32 exemplos que ela produz os mesmos gradientes que nossas fórmulas deduzidas à mão na :numref:`subsec_linear-regression-minibatch-sgd`:

<!--en:a0c1cb57-->
Vamos fatiar os primeiros 32 exemplos de treinamento `(Xb, yb)` e comparar os gradientes analíticos com a diferenciação automática:

<!--en:be03f928-->
A maior discrepância elemento a elemento é zero (ou no máximo $\sim 10^{-7}$, na precisão de arredondamento de `float32`), confirmando que o autograd calcula o gradiente esperado no minilote. Daqui em diante, deixamos o framework diferenciar nossa passagem direta e nossa perda automaticamente.

<!--en:d5d9a066-->
## Treinando do Zero

<!--en:0a21023b-->
### A Atualização

<!--en:03d148cf-->
Em cada passo, atualizamos os parâmetros no sentido oposto ao de seus gradientes, $(\mathbf{w}, b) \leftarrow (\mathbf{w}, b) - \eta\,(\nabla_{\mathbf{w}} L, \nabla_b L)$, tomando o cuidado de não registrar a própria atualização dos parâmetros dentro do grafo computacional.

<!--en:5573628b-->
### Minilotes

<!--en:6b6d15f0-->
Para percorrer o conjunto de dados em minilotes aleatórios de tamanho $|\mathcal{B}|$, nosso gerador `minibatches` sorteia uma nova permutação aleatória dos índices $0, \ldots, n - 1$ no início de cada época e produz fatias sucessivas de tamanho `batch_size` (Exercício :exref:`ex_linear-regression-scratch-why-reshuffle`):

<!--en:d3378927-->
Com $1{,}000$ exemplos de treinamento e `batch_size=32`, uma época produz $\lceil 1000 / 32 \rceil = 32$ minilotes: $31$ lotes completos de $32$ exemplos mais um lote restante com $8$. Inspecionemos uma passagem pelo gerador e vejamos o que acontece se iterarmos por engano sobre o *mesmo* gerador uma segunda vez.

<!--en:99101c97-->
Cada par produzido `(Xb, yb)` tem formas `(32, 2)` e `(32, 1)`. A primeira passagem (uma *época*) entrega todos os $32$ minilotes conforme esperado, ao passo que a segunda entrega zero. Um gerador em Python é de uso único e se esgota silenciosamente após ser consumido; é por isso que nosso laço de treinamento chama `minibatches(...)` novamente no início de cada época.

<!--en:b53114de-->
### O Laço de Treinamento

<!--en:002ca26c-->
Montamos agora o laço completo de treinamento em `train(lr, num_epochs, batch_size)`. Em cada época, iteramos sobre `minibatches(X, y, batch_size)`, calculamos a perda no minilote, diferenciamo-la em relação a `w` e `b` e aplicamos o passo do SGD:

<!--en:ce25bb1f-->
O laço termina zerando cada gradiente, porque o PyTorch soma o novo gradiente ao valor armazenado em vez de substituí-lo (:numref:`sec_autograd`).

<!--en:23eb57f1-->
Observe que o núcleo do laço de treinamento tem apenas uma dúzia de linhas de código, e exatamente essas quatro etapas (passagem direta $\rightarrow$ perda $\rightarrow$ passagem reversa $\rightarrow$ atualização dos parâmetros, ilustradas na :numref:`fig_linreg_sgd_cycle`) treinam todas as redes profundas do restante deste livro.

<!--en:eea94d0a-->
![Um passo do SGD em minilotes. A passagem direta calcula as previsões para um minilote, a perda as reduz a um único escalar, a passagem reversa diferencia esse escalar em relação aos parâmetros e a atualização move os parâmetros no sentido oposto ao gradiente. O ciclo se repete em seguida com o próximo minilote.](../img/mdl-linreg-sgd-cycle.svg)

<!--en:c9217201-->
## Verificando a Implementação

<!--en:c974d439-->
### A Perda Esperada

<!--en:8504ecd2-->
Quão pequena deve ficar a perda quando o treinamento é bem-sucedido? Mesmo nos parâmetros verdadeiros $(\mathbf{w}^*, b^*)$, os resíduos coincidem com o ruído gaussiano $\hat{y}^{(i)} - y^{(i)} = -\epsilon^{(i)} \sim \mathcal{N}(0, \sigma^2)$, de modo que a perda esperada é o *piso irredutível de ruído*:

<!--en:bac96f95-->
Na inicialização ($\mathbf{w} \approx \mathbf{0}, b = 0$), em contrapartida, o resíduo vale $-y = -(\mathbf{x}^\top\mathbf{w}^* + b^* + \epsilon)$, que tem média $-b^* = -4.2$ e variância $\|\mathbf{w}^*\|_2^2 + \sigma^2 = 2^2 + (-3.4)^2 + 0.01^2 = 15.5601$. Assim, a perda inicial esperada é

<!--en:151e1dda-->
Ao longo do treinamento, esperamos portanto que a perda despenque cinco ordens de grandeza, de aproximadamente $16.6$ até o piso de ruído $0.00005$.

<!--en:6b0922c6-->
Esse mesmo cálculo também prevê quão *rápido* a perda deve cair. Em parâmetros arbitrários, o resíduo é $r = \mathbf{x}^\top(\mathbf{w} - \mathbf{w}^*) + (b - b^*) - \epsilon$. Como as duas características são variáveis normais padrão independentes e o ruído é independente de ambas, todo termo cruzado tem esperança nula, e

<!--en:7de38882-->
O gradiente dessa perda esperada em relação a $(\mathbf{w}, b)$ é simplesmente o *erro nos parâmetros* $(\mathbf{w} - \mathbf{w}^*, b - b^*)$; assim, um passo de gradiente de tamanho $\eta$ contrai o erro nos parâmetros pelo fator $1 - \eta$ e o *excesso de perda* acima do piso por $(1 - \eta)^2$. Os gradientes em minilotes coincidem com o gradiente esperado apenas em média, portanto isso fornece uma trajetória aproximada em vez de uma identidade exata. Em $\eta = 0.03$, uma época com $32$ atualizações em minilotes deve reduzir o excesso de perda por um fator de aproximadamente $1 / (1 - 0.03)^{64} \approx 7$.

<!--en:cd477beb-->
### A Execução do Treinamento

<!--en:b042a525-->
Executemos `train` por 10 épocas com taxa de aprendizado $\eta = 0.03$ e tamanho de minilote $|\mathcal{B}| = 32$, traçando a perda de validação após cada época em escala logarítmica:

<!--en:4c17ff8c-->
De fato, a perda de validação despenca ao longo de uma linha reta, caindo cerca de $7\times$ por época antes de se estabilizar perto do piso previsto de $5 \times 10^{-5}$ por volta da época 7 ou 8. Vamos comparar época a época o excesso de perda medido com nossa previsão em forma fechada ao longo das sete primeiras épocas.

<!--en:079d514b-->
Os excessos de perda medidos e previstos acompanham-se de perto nas primeiras épocas e se afastam gradualmente, diferindo no máximo por um fator modesto de 3 ou 4 na época 7. De onde vem esse leve desvio? Nossa previsão idealizada supôs que a matriz de covariância amostral $\mathbf{H} = \frac{1}{n}\sum_i \tilde{\mathbf{x}}^{(i)}(\tilde{\mathbf{x}}^{(i)})^\top$ (veja o Exercício :exref:`ex_linear-regression-scratch-stability`) fosse exatamente igual à matriz identidade. Em uma amostra finita de $1{,}000$ exemplos, seus autovalores ficam dentro de cerca de $10\%$ de $1$; ao longo de várias épocas, esses pequenos desvios se acumulam, fazendo a execução empírica avançar ligeiramente mais rápido ou mais devagar que a previsão idealizada. Tanto a taxa de decaimento quanto o piso de ruído confirmam a teoria.

<!--en:4312a4f3-->
### Parâmetros Recuperados

<!--en:f9d55cac-->
Como nosso conjunto de dados é sintético, podemos também comparar os parâmetros aprendidos $(\mathbf{w}, b)$ diretamente com os verdadeiros $\mathbf{w}^* = (2, -3.4)^\top$ e $b^* = 4.2$:

<!--en:6ec9bfe6-->
Tanto os pesos quanto o viés são recuperados com precisão na casa do milésimo, atingindo o piso estatístico de estimação $\sigma / \sqrt{n} \approx 3 \times 10^{-4}$ que encontramos com o solucionador de mínimos quadrados na :numref:`sec_synthetic-regression-data`.

<!--en:f319e23f-->
### A Taxa de Aprendizado

<!--en:0236cbb5-->
O que acontece se escolhermos mal a taxa de aprendizado? Executemos exatamente o mesmo laço de 10 épocas com quatro taxas de aprendizado abrangendo três ordens de grandeza, $\eta \in \{0.003, 0.03, 0.3, 3\}$, e imprimamos a perda final de validação de cada execução (Exercício :exref:`ex_linear-regression-scratch-stability`):

<!--en:1ad5d5bb-->
Os resultados confirmam nossa teoria de ponta a ponta. Em $\eta = 0.003$, o erro contrai apenas por $0.997$ a cada passo, deixando a perda em torno de $2$ a $3$ após dez épocas (bem perto de $16.6 \times 0.997^{640} \approx 2.4$). Em $\eta = 0.3$, o modelo despenca até o piso de ruído já na primeira época. E em $\eta = 3$, cada atualização aproximadamente dobra o erro alternando o sinal, sofrendo rapidamente overflow para `nan`. Tenha em mente que o teto de estabilidade igual a $2$ é uma propriedade da *escala dos nossos dados*, e não uma constante universal do SGD: ele decorre do fato de nossas características terem variância unitária. Multiplicar uma característica por $s > 1$ aumenta a curvatura da perda ao longo daquele peso por $s^2$ e reduz a maior taxa de aprendizado estável para cerca de $2 / s^2$ — uma razão prática importante pela qual padronizamos características de entrada antes do treinamento (:numref:`sec_pandas`).

<!--en:d1b55dc8-->
A seguir, a :numref:`sec_oo-design` empacota a estrutura de treinamento que acabamos de construir em classes reutilizáveis orientadas a objetos (`Module`, `DataModule` e `Trainer`), e a :numref:`sec_linear_concise` mostra como substituir nossos tensores, perda e atualizador escritos à mão por componentes prontos dos frameworks.

<!--en:30ac03ff-->
## Resumo

<!--en:b48c5d36-->
Um laço completo de treinamento exige apenas quatro primitivas: uma passagem direta parametrizada $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b$, uma perda escalar $\frac{1}{2|\mathcal{B}|}\|\hat{\mathbf{y}} - \mathbf{y}\|_2^2$, diferenciação automática em modo reverso e uma atualização de SGD em minilotes executada fora da gravação de gradientes. Como uma curva de perda decrescente por si só não prova que o código esteja livre de bugs (uma incompatibilidade silenciosa de formas ainda pode reduzir a perda rumo a metade da variância dos rótulos), verificamos nossa implementação quantitativamente em dados sintéticos: a perda de validação decai exponencialmente à taxa prevista $(1 - \eta)^{64}$ por época até o piso de ruído $\frac{1}{2}\sigma^2 = 5 \times 10^{-5}$, e os parâmetros aprendidos coincidem com $(\mathbf{w}^*, b^*)$ dentro de $O(\sigma/\sqrt{n})$. Ao variar a taxa de aprendizado, passos pequenos avançam lentamente, passos moderados alcançam o piso de ruído rapidamente e passos acima de $2/\mu_{\max}$ ultrapassam o vale quadrático e divergem.

<!--en:2294243a-->
## Exercícios

<!--en:b8f90efc-->
1. [code] **Inicialização nos extremos.** `init_params` sorteia os pesos com desvio padrão `sigma=0.01`. Preveja se o treinamento atinge o piso de ruído quando os pesos são inicializados exatamente em zero e quando `sigma=1000`. Use a :eqref:`eq_linreg-scratch-expected-loss` para estimar de quantas épocas a mais o segundo caso precisa com taxa de aprendizado 0.03 e, em seguida, verifique sua estimativa.
   :exlabel:`ex_linear-regression-scratch-initialization`

<!--en:96f68e6e-->
2. [code] **Segundas derivadas.** Calcule à mão a hessiana de $3 \times 3$ da perda no minilote em relação a $\boldsymbol{\theta} = (\mathbf{w}, b)$ e indique de quais grandezas ela depende. Em seguida, calcule-a por diferenciação automática via `torch.func.hessian` (:numref:`sec_autograd`) para um minilote fixo dos dados sintéticos, uma vez na inicialização e outra após o treinamento. Compare ambos os resultados com sua fórmula e com a curvatura da :eqref:`eq_linreg-scratch-expected-loss`.

<!--en:dc815248-->
2. [code] **Segundas derivadas.** Calcule à mão a hessiana de $3 \times 3$ da perda no minilote em relação a $\boldsymbol{\theta} = (\mathbf{w}, b)$ e indique de quais grandezas ela depende. Em seguida, calcule-a por diferenciação automática via `jax.hessian` (ou `jax.jacrev(jax.grad(...))`, :numref:`sec_autograd`) para um minilote fixo dos dados sintéticos, uma vez na inicialização e outra após o treinamento. Compare ambos os resultados com sua fórmula e com a curvatura da :eqref:`eq_linreg-scratch-expected-loss`.

<!--en:aeb9463d-->
2. [code] **Segundas derivadas.** Calcule à mão a hessiana de $3 \times 3$ da perda no minilote em relação a $\boldsymbol{\theta} = (\mathbf{w}, b)$ e indique de quais grandezas ela depende. Em seguida, calcule-a por diferenciação automática registrando o gradiente dentro de um `tf.GradientTape` externo e chamando `jacobian` (:numref:`sec_autograd`) para um minilote fixo dos dados sintéticos, uma vez na inicialização e outra após o treinamento. Compare ambos os resultados com sua fórmula e com a curvatura da :eqref:`eq_linreg-scratch-expected-loss`.

<!--en:fefd91d7-->
2. [code] **Segundas derivadas.** Calcule à mão a hessiana de $3 \times 3$ da perda no minilote em relação a $\boldsymbol{\theta} = (\mathbf{w}, b)$ e indique de quais grandezas ela depende. Como o `autograd` do MXNet dá suporte à diferenciação em modo reverso de primeira ordem (:numref:`sec_autograd`), monte as três colunas da hessiana por diferenças centrais do gradiente do autograd $(\nabla L(\boldsymbol{\theta} + h\mathbf{e}_j) - \nabla L(\boldsymbol{\theta} - h\mathbf{e}_j)) / (2h)$ para um minilote fixo dos dados sintéticos, uma vez na inicialização e outra após o treinamento. Compare ambos os resultados com sua fórmula e com a curvatura da :eqref:`eq_linreg-scratch-expected-loss`.

<!--en:14ab5122-->
1. [code] **Estabilidade e tamanho do minilote.** ● A perda esperada prevê que passos ao longo de seu gradiente divergem para $\eta > 2$. Seja $\tilde{\mathbf{x}} = (\mathbf{x}, 1)$ uma entrada acrescida de $1$ para o viés.
    1. Na descida de gradiente em lote completo, mostre que cada passo multiplica a diferença entre os parâmetros e a solução de mínimos quadrados pela matriz $\mathbf{I} - \eta \mathbf{H}$, em que $\mathbf{H}$ é a média de $\tilde{\mathbf{x}}\tilde{\mathbf{x}}^\top$ sobre o conjunto de treinamento. Calcule os autovalores de $\mathbf{H}$ e preveja a maior taxa de aprendizado estável.
    1. Treine com minilotes de 1000, 32 e 1 exemplo, dando a cada execução o mesmo número de atualizações, digamos 320. Para cada tamanho de minilote, encontre a maior taxa de aprendizado em uma grade à sua escolha para a qual a perda final de treinamento fique abaixo de $10^{-3}$.
    1. Mostre que um passo em um único exemplo multiplica a componente do erro nos parâmetros ao longo de $\tilde{\mathbf{x}}$ por $1 - \eta \|\tilde{\mathbf{x}}\|^2$, e use $\mathbb{E}\|\tilde{\mathbf{x}}\|^2 = 3$ para explicar o limite encontrado para minilotes de um exemplo.
   :exlabel:`ex_linear-regression-scratch-stability`

<!--en:74705400-->
1. **Por que reembaralhar.** `minibatches` sorteia uma nova ordem aleatória a cada época. Explique qual propriedade do gradiente em minilote isso preserva. Em seguida, construa uma ordenação fixa do conjunto de treinamento, como ordenar pelo rótulo, sob a qual o SGD em minilotes sem reembaralhamento se comporte de forma diferente, e descreva a trajetória de $(\mathbf{w}, b)$ dentro de uma época e ao longo das épocas.
   :exlabel:`ex_linear-regression-scratch-why-reshuffle`

<!--en:7ff3e9e9-->
1. [code] **Perdas robustas.** ● Substitua `squared_loss` pelo erro absoluto médio `d2l.reduce_mean(d2l.abs(y_hat - d2l.reshape(y, (-1, 1))))`.
    1. Treine nos dados sintéticos e compare os parâmetros recuperados e a curva de perda com os da perda quadrática.
    1. Defina um rótulo de treinamento como $y^{(5)} = 10{,}000$, a corrupção usada na :numref:`subsec_linear-regression-loss-function`, e treine com ambas as perdas. Registre $b$ após cada atualização em minilote, trace-o em função da iteração nas duas execuções e explique o padrão da curva sob perda quadrática, incluindo o que determina seu valor final.
    1. Nos dados corrompidos, substitua a perda pela média no minilote da perda de Huber

        $$l_\delta(y, y') = \begin{cases}\frac{1}{2}(y-y')^2 & \textrm{ if } |y-y'| \leq \delta \\ \delta \left(|y-y'| - \frac{\delta}{2}\right) & \textrm{ otherwise,}\end{cases}$$

        cuja parte quadrática coincide com a perda quadrática desta seção. Treine para $\delta \in \{1, 10, 10^2, 10^3, 10^4\}$ e trace a distância $|\hat{b} - b^*|$ do viés aprendido até o viés gerador $b^* = 4.2$ em função de $\delta$ em eixos logarítmicos. Explique o formato da curva a partir da derivada de $l_\delta$ em relação a $y'$ e relacione o resultado às curvas de penalidade da :numref:`fig_linreg-loss-menu`.
   :exlabel:`ex_linear-regression-scratch-robust-losses`

<!--en:b47a84f9-->
[Discussões](https://d2l.discourse.group/t/42)

<!--en:a5e79d23-->
[Discussões](https://d2l.discourse.group/t/43)

<!--en:e66727b4-->
[Discussões](https://d2l.discourse.group/t/201)

<!--en:fa843179-->
[Discussões](https://d2l.discourse.group/t/17976)

<!--en:87b5f1cc-->
Implementação da Regressão Linear do Zero<br>
**parâmetros em tensores · proteções contra broadcasting · verificação do autograd · laço de SGD em minilotes · piso de convergência**

<!--en:147014b3-->
::: {.slide title="Por Que uma Curva de Perda Decrescente Nunca Prova Corretude"}

<!--en:49269ae8-->
[O Risco na Depuração de Sistemas]{.kicker}

<!--en:a3e84709-->
- **Bug silencioso de broadcasting:** subtrair um tensor 1D de rótulos `y` de forma `(32,)` de `y_hat` de forma `(32, 1)` faz broadcasting para uma matriz `(32, 32)` com todas as $1{,}024$ diferenças entre pares.

<!--en:f92390c6-->
- **Curva de perda enganosa:** minimizar a média de $32 \times 32$ puxa as previsões para $\bar{y}$, fazendo a perda cair suavemente enquanto $\mathbf{w} \to \mathbf{0}$ em vez de $\mathbf{w}^* = (2, -3.4)^\top$.

<!--en:53c48109-->
- **Verificação dupla:** confira sempre tanto o piso da perda de validação ($\frac{1}{2}\sigma^2 = 5 \times 10^{-5}$) quanto a recuperação dos parâmetros ($\|\hat{\mathbf{w}} - \mathbf{w}^*\|_\infty \lesssim 10^{-3}$).

<!--en:8eb89377-->
::: {.slide title="Inicializando Parâmetros com Rastreamento de Gradientes"}

<!--en:019b723c-->
[Configuração do Zero]{.kicker}

<!--en:5ace2010-->
- **Rastreamento de gradientes:** os parâmetros são criados para que o framework possa diferenciar a perda em relação a eles.

<!--en:d824ed01-->
::: {.slide title="Passagem Direta e Remodelagem Defensiva na Perda Quadrática"}

<!--en:ec3910ed-->
[Primitivas de Modelo e Perda]{.kicker}

<!--en:9af2bf17-->
- **Alinhamento defensivo de formas:** `squared_loss` chama `d2l.reshape(y, (-1, 1))` antes de subtrair, garantindo um vetor de resíduos `(32, 1)` elemento a elemento.

<!--en:05ff6b5e-->
::: {.slide title="Verificando o Autograd contra o Gradiente Analítico"}

<!--en:f07244df-->
[Verificação de Gradiente]{.kicker}

<!--en:7754519d-->
- **Concordância exata:** comparar `autograd` em modo reverso com $\nabla_{\mathbf{w}} L_{\mathcal{B}} = \frac{1}{|\mathcal{B}|}\mathbf{X}^\top\mathbf{r}$ e $\partial_b L_{\mathcal{B}} = \frac{1}{|\mathcal{B}|}\mathbf{1}^\top\mathbf{r}$ confirma igualdade até o épsilon de máquina de `float32` ($\sim 10^{-7}$).

<!--en:4ab5cc17-->
::: {.slide title="Por Que Reembaralhar a Cada Época É Essencial para o SGD"}

<!--en:695c58aa-->
[Invariante da Amostragem Estocástica]{.kicker}

<!--en:35b439d3-->
- **Não viesamento exige amostragem aleatória:** um minilote amostrado uniformemente satisfaz $\mathbb{E}[\nabla L_{\mathcal{B}}] = \nabla L$, com média do lote $\bar{y}_{\mathcal{B}} \approx 4.2 \pm 0.7$ movendo $b$ de forma consistente até $b^* = 4.2$.

<!--en:4a84ee4c-->
- **Patologia de dados ordenados:** se os exemplos estiverem ordenados pelo rótulo, o lote 1 conterá os 32 rótulos mais negativos ($\bar{y}_{\mathcal{B}} \approx -4.6$), empurrando $b$ para baixo *para longe* de $4.2$ e fazendo os parâmetros oscilarem ciclicamente a cada época.

<!--en:a158ab12-->
::: {.slide title="O Gerador de Minilotes e a Exaustão após uma Passagem"}

<!--en:85923e2b-->
[Armadilha na Iteração de Dados]{.kicker}

<!--en:5f2da984-->
- **Exaustão de gerador de uso único:** um objeto gerador em Python se esgota após uma única passagem e produz $0$ lotes em um segundo laço `for`; chame `minibatches(...)` novamente dentro de cada época.

<!--en:ef71ecd5-->
::: {.slide title="A Atualização em Quatro Etapas e o Laço de Uma Dúzia de Linhas"}

<!--en:d811697c-->
[Laço Completo do Zero]{.kicker}

<!--en:e2ea1656-->
- **Proteção do autograd:** a atualização dos parâmetros roda fora da gravação de gradientes, e cada passo usa apenas o gradiente do minilote corrente.

<!--en:55e6850d-->
::: {.slide title="Prevendo a Taxa de Convergência Antes de Executar o Código"}

<!--en:2139f508-->
[Teoria Quantitativa da Curva de Perda]{.kicker}

<!--en:6764b800-->
- **Excesso inicial de perda:** partindo perto de $(\mathbf{0}, 0)$, a perda inicial vale $\frac{1}{2}(2^2 + (-3.4)^2 + 4.2^2) \approx 16.6$, mais de $5$ ordens de grandeza acima do piso $\frac{1}{2}\sigma^2 = 5 \times 10^{-5}$.

<!--en:ea4970a5-->
- **Contração por época ($32$ passos em $\eta = 0.03$):** cada passo multiplica o erro nos parâmetros por $(1 - \eta) = 0.97$ e o excesso de perda por $0.97^2$, de modo que uma época reduz o excesso de perda por $0.97^{64} \approx 1/7$ (**$7\times$ por época**).

<!--en:a7de162c-->
::: {.slide title="Execução do Treinamento: Decaimento Exponencial até o Piso de Ruído"}

<!--en:63718f6d-->
[Verificação Empírica]{.kicker}

<!--en:b6bfb9ed-->
Executar `train(lr=0.03)` por 10 épocas confirma tanto a inclinação exponencial de $7\times$ por época quanto o patamar no piso teórico de ruído:

<!--en:8e013550-->
Em um gráfico em escala logarítmica, a convergência exponencial $(1 - \eta)^{64k}$ aparece como uma reta decrescente durante as 7 primeiras épocas, até o excesso de perda cair abaixo do piso irredutível de ruído $\sigma^2/2 = 5 \times 10^{-5}$.

<!--en:2846cf2d-->
::: {.slide title="Verificando a Recuperação dos Parâmetros rumo a (2, −3.4) e 4.2"}

<!--en:086ee197-->
[Verificação da Precisão dos Parâmetros]{.kicker}

<!--en:84b2d4bf-->
- **Erro estatístico vs. numérico:** os pesos aprendidos coincidem com $(\mathbf{w}^*, b^*)$ dentro de $\sim \sigma / \sqrt{n} \approx 3.2 \times 10^{-4}$.

<!--en:b6701c45-->
- **Por que a perda isolada não enxerga desvios de $10^{-3}$:** um desvio de $5 \times 10^{-4}$ nos parâmetros eleva a perda de validação em apenas $\sim 4 \times 10^{-7}$ ($<1\%$ do piso de ruído de $5 \times 10^{-5}$).

<!--en:828fab7c-->
::: {.slide title="Estabilidade da Taxa de Aprendizado: Lentidão vs. Divergência"}

<!--en:3881afee-->
[Limites do Tamanho de Passo]{.kicker}

<!--en:b2122e15-->
- **Fronteira de estabilidade ($0 < \eta < 2/\mu_{\max}$):** $\eta = 0.003$ avança lentamente (perda $\approx 2$–$3$); $\eta \in \{0.03, 0.3\}$ atinge o piso de $5 \times 10^{-5}$; $\eta = 3 > 2$ multiplica o erro por $1 - 3 = -2$ a cada passo e sofre overflow para `nan`.

<!--en:bcbe2478-->
::: {.slide title="Teste de Conceitos: Gradientes, Escala da Perda e Estabilidade" only="pytorch"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:29e819e3-->
Teste sua compreensão da mecânica do laço de treinamento nestes três cenários:

<!--en:5e4cecdf-->
1. **`zero_grad()` esquecido:** se você omitir `param.grad.zero_()` dentro do laço de treinamento, qual vetor o passo $t$ subtrai de `param`, e como os iterados se comportam em um vale quadrático?

<!--en:eed58c33-->
2. **Perda somada vs. perda média:** suponha que uma função de perda calcule a *soma* $\sum_{i \in \mathcal{B}} (\hat{y}^{(i)} - y^{(i)})^2$ sobre um minilote de $|\mathcal{B}| = 32$ sem dividir por $2|\mathcal{B}|$. Qual taxa de aprendizado $\eta$ reproduz nosso passo do zero em $\eta_{\textrm{scratch}} = 0.03$?

<!--en:ce98df1a-->
3. **Estabilidade com característica reescalonada:** se você multiplicar a característica $x_1$ por $10$ (fazendo sua variância passar a $100$ em vez de $1$), o que acontece com a maior taxa de aprendizado estável $\eta_{\max}$?

<!--en:557b98b6-->
**Respostas:**

<!--en:9f78f5fc-->
1. Sem zerar, o passo $t$ subtrai $\eta \sum_{s=1}^t \mathbf{g}_s$ (a soma acumulada de todos os gradientes passados), agindo como um momentum sem desconto que ultrapassa o mínimo e oscila sem convergir.

<!--en:7e0d5430-->
2. A perda somada é $2|\mathcal{B}| = 64$ vezes maior que nossa perda do zero, logo seu gradiente vale $64\mathbf{g}$; devemos dividir a taxa de aprendizado por $64$, obtendo $\eta = 0.03 / 64 \approx 4.69 \times 10^{-4}$.

<!--en:0e672b88-->
3. Multiplicar $x_1$ por $10$ aumenta o maior autovalor da hessiana $\mathbf{H} = \frac{1}{n}\mathbf{X}^\top\mathbf{X}$ por $10^2 = 100$, encolhendo o teto de estabilidade $\eta_{\max} = 2 / \mu_{\max}$ em $100\times$ (de $\approx 2$ para $\approx 0.02$).

<!--en:c669f7b8-->
::: {.slide title="Teste de Conceitos: Gradientes, Escala da Perda e Estabilidade" except="pytorch"}

<!--en:929b7671-2-->
[Verifique Seu Entendimento]{.kicker}

<!--en:96ed735b-->
Teste sua compreensão da mecânica do laço de treinamento nestes dois cenários:

<!--en:7dea0389-->
1. **Perda somada vs. perda média:** suponha que uma função de perda calcule a *soma* $\sum_{i \in \mathcal{B}} (\hat{y}^{(i)} - y^{(i)})^2$ sobre um minilote de $|\mathcal{B}| = 32$ sem dividir por $2|\mathcal{B}|$. Qual taxa de aprendizado $\eta$ reproduz nosso passo do zero em $\eta_{\textrm{scratch}} = 0.03$?

<!--en:db60e24c-->
2. **Estabilidade com característica reescalonada:** se você multiplicar a característica $x_1$ por $10$ (fazendo sua variância passar a $100$ em vez de $1$), o que acontece com a maior taxa de aprendizado estável $\eta_{\max}$?

<!--en:557b98b6-2-->
**Respostas:**

<!--en:d54fb870-->
1. A perda somada é $2|\mathcal{B}| = 64$ vezes maior que nossa perda do zero, logo seu gradiente vale $64\mathbf{g}$; devemos dividir a taxa de aprendizado por $64$, obtendo $\eta = 0.03 / 64 \approx 4.69 \times 10^{-4}$.

<!--en:0154e750-->
2. Multiplicar $x_1$ por $10$ aumenta o maior autovalor da hessiana $\mathbf{H} = \frac{1}{n}\mathbf{X}^\top\mathbf{X}$ por $10^2 = 100$, encolhendo o teto de estabilidade $\eta_{\max} = 2 / \mu_{\max}$ em $100\times$ (de $\approx 2$ para $\approx 0.02$).

<!--en:ba43a2dd-->
::: {.slide title="Resumo e Principais Conclusões"}

<!--en:d018528e-->
[Resumo]{.kicker}

<!--en:737a3372-->
| Etapa do treinamento | Operação matemática | Proteção de sistema / implementação | Verificação quantitativa ($\sigma = 0.01, n = 1000$) |

<!--en:215f3976-->
| **1. Passagem direta e perda** | $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b$, $L_{\mathcal{B}} = \frac{1}{2|\mathcal{B}|}\|\hat{\mathbf{y}} - \mathbf{y}\|_2^2$ | Remodelar `y` para `(-1, 1)` para evitar broadcasting `(B,) - (B, 1) -> (B, B)` | Perda inicial $\mathbb{E}[L(\mathbf{0}, 0)] \approx 16.6$ |

<!--en:eda190b3-->
| **2. Passagem reversa** | $\nabla_{\mathbf{w}} L_{\mathcal{B}} = \frac{1}{|\mathcal{B}|}\mathbf{X}^\top(\hat{\mathbf{y}} - \mathbf{y})$ | Verificar `autograd` contra fórmula manual em 1 lote | Discrepância máx. $\lesssim 10^{-7}$ (eps de `float32`) |

<!--en:617925ae-->
| **3. Atualização do SGD** | $(\mathbf{w}, b) \leftarrow (\mathbf{w}, b) - \eta \nabla L_{\mathcal{B}}$ | Executar atualização fora da fita do autograd; usar só o gradiente atual | Estável para $0 < \eta < 2/\mu_{\max}$; $\eta=0.03$ reduz perda $7\times$/época |

<!--en:72b424e3-->
| **4. Reembaralhamento por época** | Permutação uniforme de $\{0, \ldots, n-1\}$ | Recriar o gerador a cada época para não se esgotar após a época 1 | Perda estabiliza em $\sigma^2/2 = 5 \times 10^{-5}$; $\|\hat{\mathbf{w}} - \mathbf{w}^*\|_\infty \lesssim 10^{-3}$ |

<!--en:c7efc539-->
**A seguir (projeto orientado a objetos e implementação concisa):** primeiro empacotamos esse laço puro nas classes reutilizáveis `Module`, `DataModule` e `Trainer` (`LinearRegressionScratch`), e depois substituímos por camadas de alto nível, perdas MSE e otimizadores dos frameworks (`LinearRegression`).
