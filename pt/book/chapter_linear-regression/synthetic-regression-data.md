<!--en:dbe3d8d5-->
# Dados Sintéticos

<!--en:c9dd53f3-->
Conjuntos de dados do mundo real são confusos e, pior ainda, nunca vêm com um gabarito: quando você treina um novo algoritmo em registros imobiliários reais e obtém um vetor de pesos $\hat{\mathbf{w}}$, não há como conhecer os verdadeiros parâmetros geradores dos dados $\mathbf{w}^*$ nem o piso de ruído irredutível. Antes de aplicar uma implementação a dados reais, um pesquisador experiente primeiro a testa em *dados sintéticos* gerados a partir de um modelo verdadeiro de referência conhecido.

<!--en:007751a8-->
Em um conjunto de dados sintético, controlamos a distribuição de características, os pesos verdadeiros $\mathbf{w}^*$ e o viés $b^*$, o tamanho da amostra $n$ e o nível de ruído $\sigma$. Isso nos dá duas verificações diretas sobre nosso código: podemos testar se os parâmetros aprendidos $(\hat{\mathbf{w}}, \hat{b})$ se aproximam de $(\mathbf{w}^*, b^*)$ e podemos comparar a perda final com o piso teórico de ruído $\frac{1}{2}\sigma^2$. Nesta seção, construímos o conjunto de dados sintético que usaremos ao longo das próximas três seções, inspecionamos seus gráficos de dispersão e calculamos o ajuste de mínimos quadrados como benchmark de referência.

<!--en:ad7b0083-->
## Gerando os Dados

<!--en:ef4135b1-->
Para manter a visualização simples enquanto exercitamos a álgebra matricial com múltiplas características, geramos $n = 1{,}000$ exemplos de treinamento com $d = 2$ características. Sorteamos a matriz de projeto $\mathbf{X} \in \mathbb{R}^{1000 \times 2}$ com elementos normais padrão independentes $X_{ij} \sim \mathcal{N}(0, 1)$ e geramos os rótulos a partir do modelo linear

<!--en:ceffe8eb-->
usando parâmetros verdadeiros de referência

<!--en:ddd6fb7a-->
e ruído gaussiano aditivo $\epsilon^{(i)} \sim \mathcal{N}(0, \sigma^2)$ com desvio padrão $\sigma = 0.01$. Observe que o sinal $(\mathbf{X}\mathbf{w}^* + b^*)$ varia em uma escala de várias unidades, ao passo que o ruído $\sigma = 0.01$ é centenas de vezes menor — portanto, qualquer otimizador saudável deve recuperar $\mathbf{w}^*$ e $b^*$ com precisão da ordem de poucos milésimos.

<!--en:11e04bc9-->
Como o JAX usa chaves pseudoaleatórias funcionais explícitas (:numref:`sec_ndarray`), nosso gerador de dados recebe um argumento extra, uma `key`, que obtemos do auxiliar de chaves com estado `d2l.get_key`.

<!--en:0f375d73-->
Vamos sortear $2{,}000$ exemplos usando $\mathbf{w}^* = (2, -3.4)$, $b^* = 4.2$ e $\sigma = 0.01$: reservaremos os primeiros $1{,}000$ para treinamento e os $1{,}000$ restantes para validação. Como os exemplos de validação vêm exatamente da mesma distribuição, mas nunca são tocados durante o ajuste, avaliar nossa perda sobre eles revela com que precisão o modelo prevê dados não vistos — uma distinção que examinamos de perto na :numref:`sec_generalization_basics`.

<!--en:5245bfbb-->
Cada linha de `X` armazena um vetor de características bidimensional e cada linha de `y` armazena seu rótulo escalar correspondente. Inspecionar o primeiro exemplo e isolar seu ruído $\epsilon^{(1)} = y^{(1)} - (\mathbf{w}^{*\top}\mathbf{x}^{(1)} + b^*)$ nos oferece uma verificação imediata de coerência.

<!--en:3ad23f9c-->
Para nosso primeiro exemplo, verifique a conta à mão: $2 x_1^{(1)} - 3.4 x_2^{(1)} + 4.2$ coincide com $y^{(1)}$ a menos da minúscula perturbação $\mathcal{N}(0, 0.01^2)$.

<!--en:27181f46-->
## Inspecionando os Dados

<!--en:f9f75fac-->
Antes de ajustar qualquer modelo, vamos traçar o rótulo $y$ em função de cada característica $x_1$ e $x_2$ individualmente:

<!--en:91fc7890-->
Cada gráfico de dispersão revela uma clara tendência linear com o sinal esperado: $y$ sobe com $x_1$ (inclinação $+2$) e cai de forma mais acentuada com $x_2$ (inclinação $-3.4$). Por que cada gráfico de dispersão 2D parece uma faixa espessa em vez de uma linha finíssima quando $\sigma = 0.01$ é tão pequeno? Porque traçar $y$ apenas contra $x_2$ ignora a variação de cada ponto em $x_1$: o termo não traçado $2 x_1$ tem desvio padrão $2$, o que espalha a posição vertical dos pontos ao longo de uma faixa de várias unidades de largura. Visualizar projeções marginais 2D de uma relação multivariada sempre incorpora as coordenadas não traçadas à dispersão vertical aparente.

<!--en:afe3cea8-->
## Recuperando os Parâmetros

<!--en:956882f2-->
Como deduzimos as equações normais em forma fechada na :numref:`subsec_linear-regression-analytic-solution`, vamos calcular agora mesmo a solução exata de mínimos quadrados $(\hat{\mathbf{w}}, \hat{b})$ em nossos 1000 exemplos usando `lstsq` sobre a matriz de projeto aumentada $[\mathbf{X}, \mathbf{1}]$. Isso nos dá o ajuste de amostra finita de padrão-ouro que o SGD em minilotes na :numref:`sec_linear_scratch` buscará igualar:

<!--en:7c381e18-->
Agora imprimimos os erros reais de estimação ao lado do nosso erro padrão previsto $\sigma / \sqrt{n}$.

<!--en:fd42669e-->
Mesmo com `lstsq` resolvendo a perda empírica até a precisão de máquina, $(\hat{\mathbf{w}}, \hat{b})$ difere dos valores verdadeiros $(2, -3.4, 4.2)$ na quarta casa decimal. Essa pequena discrepância é *erro de estimação estatística*, e não erro numérico: os 1000 sorteios de ruído $\boldsymbol{\epsilon}$ acabam se correlacionando ligeiramente com as colunas de $\mathbf{X}$, inclinando o plano de mínimos quadrados por uma quantidade da ordem de $\sigma / \sqrt{n} = 0.01 / \sqrt{1000} \approx 3 \times 10^{-4}$ (Exercício :exref:`ex_synthetic-regression-data-recovery-under-noise`). Esse é um limite dos dados, não do solucionador: nenhum estimador não viesado calculado a partir desses 1000 pontos ruidosos tem erro quadrático esperado menor (o *limite de Cramér–Rao*), embora uma única execução possa ficar mais próxima por sorte. E, como explora o Exercício :exref:`ex_synthetic-regression-data-misspecified`, quando a verdadeira função geradora dos dados é não linear, o método de mínimos quadrados encontra a melhor aproximação linear para ela sobre a distribuição das características.

<!--en:30ac03ff-->
## Resumo

<!--en:80072e72-->
Gerar dados sintéticos a partir de um modelo linear conhecido $\mathbf{y} = \mathbf{X}\mathbf{w}^* + b^* + \boldsymbol{\epsilon}$ com $\mathbf{w}^* = (2, -3.4)^\top$, $b^* = 4.2$ e $\sigma = 0.01$ nos oferece duas verificações quantitativas ausentes em dados reais: um piso irredutível de perda igual a $\frac{1}{2}\sigma^2 = 5 \times 10^{-5}$ e parâmetros verdadeiros conhecidos. Traçar $y$ contra uma única coordenada $x_j$ incorpora a variação das características não traçadas à dispersão vertical, transformando um plano quase sem ruído em uma faixa 2D larga. Mesmo um solucionador exato de mínimos quadrados se afasta de $(\mathbf{w}^*, b^*)$ devido a um erro de estimação estatística da ordem de $\sigma/\sqrt{n}$ ($\approx 3 \times 10^{-4}$ para $n = 1{,}000$), definindo a meta de precisão para a otimização iterativa na próxima seção.

<!--en:2294243a-->
## Exercícios

<!--en:26bd0fb8-->
1. [code] **Recuperação sob ruído.** ● Repita o ajuste de mínimos quadrados da :numref:`subsec_synthetic-regression-data-recovery` em 1000 conjuntos de dados independentes para cada configuração abaixo e meça o desvio padrão do erro de estimação $\hat{w}_1 - w_1^*$ do primeiro peso.
    1. Varie `noise` em $\{0.001, 0.01, 0.1, 1\}$ com 1000 exemplos de treinamento, e o número $n$ de exemplos de treinamento em $\{10, 100, 1{,}000, 10{,}000\}$ com `noise=0.01`. Trace ambas as medições contra a previsão $\sigma/\sqrt{n}$ em eixos logarítmicos.
    1. Encontre o menor $n$ no qual a medição concorda com $\sigma/\sqrt{n}$ dentro de 10% e diga qual aproximação por trás dessa previsão falha para menos exemplos.
    1. Escreva $\tilde{\mathbf{X}} = [\mathbf{X}, \mathbf{1}]$, $\tilde{\mathbf{w}}^* = (\mathbf{w}^*, b^*)$ e $\hat{\tilde{\mathbf{w}}} = (\hat{\mathbf{w}}, \hat{b})$. Mostre a partir das equações normais que $\hat{\tilde{\mathbf{w}}} - \tilde{\mathbf{w}}^* = (\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}})^{-1}\tilde{\mathbf{X}}^\top\boldsymbol{\epsilon}$ e deduza $\textrm{Cov}(\hat{\tilde{\mathbf{w}}}) = \sigma^2(\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}})^{-1}$ a partir disso. Em seguida, gere características correlacionadas $x_2 = \rho x_1 + \sqrt{1 - \rho^2}\, z$, com $x_1$ e $z$ independentes e normais padrão, para $\rho \in \{0, 0.9, 0.99\}$. Preveja o erro padrão de $\hat{w}_1$ a partir dessa fórmula, verifique-o numericamente e explique por que as previsões $\hat{\tilde{\mathbf{w}}}^\top \tilde{\mathbf{x}}$, com $\tilde{\mathbf{x}} = (\mathbf{x}, 1)$, em novos exemplos sorteados da mesma distribuição permanecem precisas quando os pesos não permanecem.
   :exlabel:`ex_synthetic-regression-data-recovery-under-noise`

<!--en:7fb8973a-->
1. [code] **Um modelo que não se ajusta.** ● Adicione o termo $c\,x_1^2$ com $c = 0.5$ a cada rótulo, de modo que os rótulos não sigam mais uma função linear das características, e ajuste o modelo linear por mínimos quadrados como nesta seção.
    1. Usando $\mathbb{E}[x_1^2] = 1$ e $\mathbb{E}[x_1^3] = 0$, preveja quais dentre $\hat{w}_1$, $\hat{w}_2$ e $\hat{b}$ terminam distantes dos valores verdadeiros, e por aproximadamente quanto.
    1. Verifique a previsão para $n \in \{100, 1{,}000, 10{,}000\}$ exemplos de treinamento. Quais erros de estimação diminuem à medida que $n$ cresce, quais não diminuem, e como os que diminuem se comparam com $\sigma/\sqrt{n}$?
    1. Um teste que sinalize qualquer erro de parâmetro acima de $10^{-3}$, cerca de três erros padrão, aprovaria uma implementação correta nos dados desta seção. Ele declararia defeituosa uma implementação correta nestes novos dados? Explique o que passar ou falhar em tal teste pode informar quando o modelo não se ajusta aos dados.
   :exlabel:`ex_synthetic-regression-data-misspecified`

<!--en:b667324b-->
1. **O piso da perda e sua flutuação.** A próxima seção avalia uma execução de treinamento por sua perda de validação, a média de $\frac{1}{2}(\hat{y} - y)^2$ sobre os 1000 exemplos de validação.
    1. Mostre que um modelo com os parâmetros verdadeiros tem perda esperada $\sigma^2/2$ em um novo exemplo, e que nenhum outro conjunto de parâmetros tem perda menor. Esse é o piso no qual uma execução de treinamento correta se estabiliza.
    1. Para $\epsilon \sim \mathcal{N}(0, \sigma^2)$, tem-se $\mathbb{E}[\epsilon^4] = 3\sigma^4$. Calcule o desvio padrão da perda $\frac{1}{2}\epsilon^2$ de um exemplo e, a partir dele, o erro padrão da perda de validação dos parâmetros verdadeiros sobre $n' = 1{,}000$ exemplos, como uma fração do piso.
    1. [code] Verifique ambos os números avaliando os parâmetros verdadeiros em muitos conjuntos de validação independentes. Em seguida, use o resultado do item (a) para encontrar o menor erro de parâmetro que eleva a perda esperada em um erro padrão da perda de validação e compare-o com o limiar de erro de parâmetro de $10^{-3}$ do exercício anterior.
   :exlabel:`ex_synthetic-regression-data-loss-floor`

<!--en:e071e12b-->
[Discussões](https://d2l.discourse.group/t/6662)

<!--en:be388e90-->
[Discussões](https://d2l.discourse.group/t/6663)

<!--en:6f0f1fa4-->
[Discussões](https://d2l.discourse.group/t/6664)

<!--en:b998e753-->
[Discussões](https://d2l.discourse.group/t/17975)

<!--en:2ed41750-->
Dados Sintéticos de Regressão: Verificação com Referência Verdadeira<br>
**parâmetros conhecidos · gerador gaussiano · piso de ruído · erro de estimação estatística**

<!--en:ff3e9dca-->
::: {.slide title="Por Que Depurar Código de Aprendizado de Máquina em Dados Sintéticos?"}

<!--en:66f66102-->
[O Dilema da Depuração]{.kicker}

<!--en:f6e6f2c3-->
- **Ambiguidade no mundo real:** quando a perda estagna em dados reais, o modelo está mal especificado, os rótulos estão corrompidos ou o código contém um bug silencioso?

<!--en:54e67ecc-->
- **Referência verdadeira controlada:** gerar $\mathbf{y} = \mathbf{X}\mathbf{w}^* + b^* + \boldsymbol{\epsilon}$ com $\mathbf{w}^* = (2, -3.4)^\top$, $b^* = 4.2$ e $\sigma = 0.01$ torna o modelo linear e a perda quadrática estatisticamente ótimos por construção.

<!--en:4d99c362-->
- **Oráculo quantitativo de aprovação/reprovação:** qualquer falha em atingir o piso de perda $\frac{1}{2}\sigma^2 = 5 \times 10^{-5}$ ou em recuperar $(\mathbf{w}^*, b^*)$ dentro de $\sim 3\sigma/\sqrt{n} \approx 10^{-3}$ condena o código.

<!--en:d7691e62-->
::: {.slide title="O Processo Verdadeiro Gerador dos Dados"}

<!--en:697851d4-->
[Especificação Matemática]{.kicker}

<!--en:4dc08b7b-->
- **Parâmetros verdadeiros e alta SNR:** pesos $\mathbf{w}^* = (2, -3.4)^\top$, viés $b^* = 4.2$ e desvio padrão do sinal $\sqrt{2^2 + (-3.4)^2} \approx 3.94$ ($400\times$ maior que o ruído $\sigma = 0.01$).

<!--en:e01df669-->
- **Divisão treinamento/validação:** sortear $2{,}000$ exemplos i.i.d. fornece $1{,}000$ exemplos de treinamento para o ajuste e $1{,}000$ exemplos de validação para avaliação fora da amostra.

<!--en:820c5e2f-->
::: {.slide title="Implementando o Gerador Sintético"}

<!--en:88a2d6d8-->
[Geração Vetorizada de Dados]{.kicker}

<!--en:b4b76810-->
- **Forma explícita de coluna `(-1, 1)`:** remodelar `w` para `(d, 1)` garante que `matmul(X, w)` produza uma coluna `(n, 1)` compatível com `eps` de forma `(n, 1)`, evitando uma catástrofe de broadcasting de soma externa `(n, n)`.

<!--en:20fb2ed6-->
::: {.slide title="Divisão Explícita de Chaves PRNG no JAX" only="jax"}

<!--en:901bc94e-->
[Aleatoriedade sem Estado · JAX]{.kicker}

<!--en:0e314633-->
- **Por que dividir chaves:** passar a *mesma* `key` tanto para `X` quanto para `eps` sortearia variáveis normais idênticas; `jax.random.split` bifurca deterministicamente as subchaves independentes `key1` e `key2`.

<!--en:c17ceb2e-->
::: {.slide title="Inspecionando Tensores Gerados e o Ruído Realizado"}

<!--en:0c466f91-->
[Verificando a Coerência dos Dados]{.kicker}

<!--en:f25e1fa3-->
Sorteamos $2{,}000$ exemplos e inspecionamos o primeiro par de treinamento $(\mathbf{x}^{(1)}, y^{(1)})$ junto com seu ruído realizado $\epsilon^{(1)} = y^{(1)} - (\mathbf{w}^{*\top}\mathbf{x}^{(1)} + b^*)$:

<!--en:4c44d0b0-->
Verifique a aritmética diretamente: $2 x_1^{(1)} - 3.4 x_2^{(1)} + 4.2$ coincide com o rótulo observado $y^{(1)}$ a menos da minúscula perturbação gaussiana $\epsilon^{(1)}$ de ordem $\sigma = 0.01$.

<!--en:2fbb2298-->
::: {.slide title="Por Que Gráficos de Dispersão Marginais 2D Parecem Faixas Espessas"}

<!--en:9914b045-->
[Intuição Geométrica]{.kicker}

<!--en:458d70d1-->
Se $\sigma = 0.01$ é minúsculo, por que traçar $y$ contra $x_1$ e $x_2$ mostra nuvens verticais espessas com várias unidades de largura em vez de linhas finíssimas?

<!--en:149b790b-->
- **Projeção com variável omitida:** no espaço 3D $(x_1, x_2, y)$, quase todos os $1{,}000$ pontos ficam dentro de $\pm 0.03$ ($3\sigma$) do plano inclinado $y = 2x_1 - 3.4x_2 + 4.2$.

<!--en:7c7cd578-->
- **Variância da característica não traçada:** projetar em $(x_2, y)$ incorpora a coordenada não traçada de cada ponto $2x_1 \sim \mathcal{N}(0, 4)$ à dispersão vertical ($\textrm{std} = 2.0$), enquanto projetar em $(x_1, y)$ incorpora $-3.4x_2$ ($\textrm{std} = 3.4$).

<!--en:93b1bc7d-->
Gráficos de dispersão marginais 2D de uma função multivariada sempre incorporam a variação das características não traçadas à dispersão vertical.

<!--en:7360c17c-->
::: {.slide title="O Piso Irredutível de Perda dos Parâmetros Verdadeiros"}

<!--en:42df1fda-->
[Benchmark Teórico]{.kicker}

<!--en:5ca1df46-->
- **Piso irredutível de ruído:** como futuros sorteios de ruído $\epsilon \sim \mathcal{N}(0, \sigma^2)$ são independentes de $\mathbf{x}$, *nenhum* preditor pode atingir perda esperada de validação abaixo de $\frac{1}{2}\sigma^2 = 5 \times 10^{-5}$.

<!--en:15095610-->
- **Flutuação em amostra finita:** sobre $n' = 1{,}000$ exemplos de validação, a média amostral de $\frac{1}{2}\epsilon^2$ flutua em torno de $5 \times 10^{-5}$ com erro padrão $\sigma^2/\sqrt{2n'} \approx 2.2 \times 10^{-6}$.

<!--en:06a33aae-->
::: {.slide title="Recuperação I: O Erro de Estimação É Linear no Ruído"}

<!--en:58261667-->
[Análise Estatística de Recuperação]{.kicker}

<!--en:2eff2f8a-->
- **Cancelamento do sinal:** substituir $\mathbf{y} = \tilde{\mathbf{X}}\tilde{\mathbf{w}}^* + \boldsymbol{\epsilon}$ nas equações normais cancela o vetor de parâmetros verdadeiros $\tilde{\mathbf{w}}^*$.

<!--en:1075f988-->
- **Ausência de viés e limite sem ruído:** como $\mathbb{E}[\boldsymbol{\epsilon}] = \mathbf{0}$, $\hat{\tilde{\mathbf{w}}}$ é não viesado ($\mathbb{E}[\hat{\tilde{\mathbf{w}}}] = \tilde{\mathbf{w}}^*$) e recupera $\tilde{\mathbf{w}}^*$ até a precisão de máquina quando $\sigma = 0$.

<!--en:95fa89b9-->
::: {.slide title="Recuperação II: Características Isotrópicas Tornam X̃ᵀX̃ ≈ nI"}

<!--en:e1feba22-->
[Lei dos Grandes Números na Matriz de Gram]{.kicker}

<!--en:3168b44a-->
- **Concentração na diagonal:** as variâncias amostrais $\frac{1}{n}\sum_{i=1}^n (x_j^{(i)})^2$ concentram-se fortemente em torno de $\mathbb{E}[x_j^2] = 1$.

<!--en:9d5dac77-->
- **Desacoplamento fora da diagonal:** os produtos cruzados amostrais $\frac{1}{n}\sum_{i=1}^n x_j^{(i)} x_k^{(i)}$ concentram-se em torno de $\mathbb{E}[x_j x_k] = 0$, desacoplando os três erros de parâmetros.

<!--en:7bea5ef7-->
::: {.slide title="Recuperação III: O Piso de Erro Padrão σ/√n"}

<!--en:51037c3f-->
[O Limite Estatístico]{.kicker}

<!--en:0933f563-->
- **Escala com a raiz quadrada da amostra:** reduzir o erro de estimação em $10\times$ exige $100\times$ mais exemplos de treinamento ($n = 100{,}000$), ao passo que reduzir $\sigma$ em $10\times$ encolhe o erro em $10\times$ imediatamente.

<!--en:ba157fba-->
- **Covariância exata:** $\operatorname{Cov}(\hat{\tilde{\mathbf{w}}} \mid \tilde{\mathbf{X}}) = \sigma^2 (\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}})^{-1}$ infla quando as características são colineares.

<!--en:3cc55571-->
::: {.slide title="Verificando o Ajuste de Referência por Mínimos Quadrados em Código"}

<!--en:bad5a28e-->
[Benchmark de Padrão-Ouro]{.kicker}

<!--en:a6d08a77-->
Resolvemos as equações normais em nossos $n = 1{,}000$ exemplos de treinamento com `lstsq` e comparamos os erros reais dos parâmetros com $\sigma / \sqrt{n} \approx 3 \times 10^{-4}$:

<!--en:a571df4e-->
- **Tolerância de aprovação/reprovação:** qualquer otimizador iterativo convergido neste capítulo deve terminar dentro de $\sim 10^{-3}$ ($\approx 3\text{ SE}$) de $(\mathbf{w}^*, b^*)$.

<!--en:c26d20c4-->
::: {.slide title="Teste de Conceitos: Pisos de Perda, Tamanho Amostral e Colinearidade"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:a53f3b8a-->
Preveja o efeito quantitativo de cada modificação no nosso benchmark sintético:

<!--en:bf23bb97-->
1. **Tamanho da amostra vs. ruído:** qual é o erro padrão de $\hat{w}_1$ quando (a) $n = 100, \sigma = 0.01$ e (b) $n = 1{,}000, \sigma = 0.1$?

<!--en:8c48b484-->
2. **Termo quadrático mal especificado:** suponha que os rótulos verdadeiros sejam gerados por $y = 2x_1 - 3.4x_2 + 4.2 + 0.5x_1^2 + \epsilon$ com $x_1, x_2 \sim \mathcal{N}(0, 1)$, e ajustemos o modelo linear $\hat{y} = w_1 x_1 + w_2 x_2 + b$. Qual parâmetro absorve o termo não modelado $0.5x_1^2$ quando $n \to \infty$?

<!--en:628ea3a3-->
3. **Características correlacionadas:** se $x_2 = 0.99 x_1 + \sqrt{1 - 0.99^2}\,z$, por que os erros individuais dos pesos $|\hat{w}_j - w_j^*|$ explodem em $\sim 7\times$ enquanto as previsões $\hat{\mathbf{w}}^\top\mathbf{x}$ em novos pontos de teste da mesma distribuição permanecem precisas?

<!--en:557b98b6-->
**Respostas:**

<!--en:ca2b99de-->
1. (a) $\sigma / \sqrt{n} = 0.01 / \sqrt{100} = 10^{-3}$; (b) $0.1 / \sqrt{1000} \approx 3.16 \times 10^{-3}$.

<!--en:b068f1be-->
2. Como $\mathbb{E}[x_1^2] = 1$ e $\mathbb{E}[x_1 \cdot x_1^2] = \mathbb{E}[x_1^3] = 0$, o termo quadrático $0.5x_1^2$ é ortogonal a $x_1$ e $x_2$, mas desloca o rótulo médio em $+0.5$, de modo que $\hat{b} \to 4.2 + 0.5 = 4.7$ enquanto $\hat{\mathbf{w}} \to (2, -3.4)^\top$.

<!--en:b38b5dce-->
3. Quando $x_1 \approx x_2$, a direção da diferença $x_1 - x_2$ tem variância minúscula ($1 - \rho = 0.01$), inflando $\operatorname{Var}(\hat{w}_1 - \hat{w}_2)$, mas novos pontos de teste da mesma distribuição também satisfazem $x_1 \approx x_2$ e apenas sondam a soma bem determinada $\hat{w}_1 + \hat{w}_2$.

<!--en:ba43a2dd-->
::: {.slide title="Resumo e Principais Conclusões"}

<!--en:d018528e-->
[Resumo]{.kicker}

<!--en:4f24074f-->
| Grandeza de referência | Fórmula / definição | Valor no exemplo corrente | Papel diagnóstico nas seções seguintes |

<!--en:c31a22e8-->
| **Gerador de dados** | $\mathbf{y} = \mathbf{X}\mathbf{w}^* + b^* + \boldsymbol{\epsilon}$ | $\mathbf{w}^* = (2, -3.4)^\top$, $b^* = 4.2$, $\sigma = 0.01$ | Banco de testes linear com referência verdadeira ($n = 1{,}000$ treino, $1{,}000$ val) |

<!--en:e3ccc6b9-->
| **Piso irredutível de perda** | $\mathbb{E}[L(\mathbf{w}^*, b^*)] = \frac{1}{2}\sigma^2$ | $5 \times 10^{-5}$ (ou $\sigma^2 = 10^{-4}$ sem $\frac{1}{2}$) | Patamar-alvo para as curvas de perda de treinamento e validação |

<!--en:6b9d7afe-->
| **Erro de estimação** | $\hat{\tilde{\mathbf{w}}} - \tilde{\mathbf{w}}^* = (\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}})^{-1}\tilde{\mathbf{X}}^\top\boldsymbol{\epsilon}$ | Zero exato quando $\sigma = 0$ | Separa o piso de ruído estatístico do erro de otimização |

<!--en:3e6f3f25-->
| **Erro padrão dos parâmetros** | $\operatorname{SE}(\hat{w}_j) \approx \sigma / \sqrt{n}$ | $0.01 / \sqrt{1000} \approx 3.2 \times 10^{-4}$ | Define a tolerância de $3\text{ SE} \approx 10^{-3}$ de aprovação/reprovação para os pesos recuperados |
