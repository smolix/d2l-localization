<!--en:03f9ff0c-->
# Decaimento de Pesos

<!--en:d2c240c4-->
Na :numref:`sec_generalization_basics`, controlamos a complexidade do modelo da maneira mais rudimentar possível: alterando o número discreto de características polinomiais $k + 1$. No entanto, a seleção discreta de características rapidamente esbarra em um limite. Em problemas de alta dimensão com centenas ou milhares de características, existem $2^d$ subconjuntos possíveis de características e, pior ainda, vimos que quando um polinômio sofre sobreajuste, seus pesos $w_j$ explodem para a casa dos milhões ou mais para cancelar características quase colineares umas contra as outras.

<!--en:5617c51f-->
Para ver a patologia central em sua forma mais simples com duas características, imagine prever a temperatura ambiente a partir de dois termômetros ruidosos colocados lado a lado, $x_1$ e $x_2$, cada um lendo a temperatura verdadeira somada a uma minúscula oscilação independente de ruído. Considere dois modelos lineares cujos pesos somam $2$:

<!--en:302b7fd5-->
- **Modelo A** define $\mathbf{w} = (1, 1)^\top$, tirando a média dos dois sensores e reduzindo à metade a variância do ruído dos sensores.

<!--en:64d1378c-->
- **Modelo B** define $\mathbf{w} = (501, -499)^\top$. Sempre que os dois termômetros concordam, $501 x_1 - 499 x_2 = 2 x_1$ produz a mesma média, mas qualquer discrepância minúscula $x_1 - x_2$ entre os dois sensores é amplificada por $500$.

<!--en:248ab259-->
Em uma pequena amostra de treinamento na qual $x_1 - x_2$ por acaso se correlacionou ligeiramente com o ruído do rótulo, o método de mínimos quadrados não regularizado escolherá $(501, -499)^\top$ para reduzir uma fração mínima do erro de treinamento, apenas para falhar gravemente em novas leituras. Como podemos manter todas as $d$ características no modelo e, ao mesmo tempo, impedir que os pesos explodam ao longo de direções mal determinadas?

<!--en:62a4fbf6-->
O remédio clássico, conhecido como *regressão ridge* ou *regularização de Tikhonov* em estatística :cite:`Hoerl.Kennard.1970,tikhonov1977solutions` e *decaimento de pesos* em aprendizado profundo, adiciona diretamente à função de perda uma penalidade suave sobre o quadrado da norma euclidiana $\|\mathbf{w}\|_2^2$. Nesta seção, deduzimos o decaimento de pesos sob quatro perspectivas complementares (otimização penalizada, decaimento multiplicativo por passo no SGD, distribuições a priori gaussianas bayesianas e encolhimento espectral ao longo dos autovetores de $\mathbf{X}^\top\mathbf{X}$) e o implementamos tanto do zero quanto de forma concisa nos quatro frameworks.

<!--en:25b1b282-->
## Penalidades de Norma

<!--en:a655a4ce-->
### A Perda Penalizada

<!--en:aabc9f3c-->
Em vez de restringir o número de características, controlamos a capacidade efetiva de um modelo linear penalizando o quadrado da norma $\ell_2$ de seu vetor de pesos $\|\mathbf{w}\|_2^2 = \sum_{j=1}^d w_j^2$. Somar essa penalidade à perda de erro quadrático médio $L(\mathbf{w}, b)$ com uma *constante de regularização* não negativa $\lambda \geq 0$ resulta na função objetivo regularizada:

<!--en:1876425b-->
Mais uma vez, o fator $\frac{1}{2}$ cancela o $2$ quando diferenciamos $\|\mathbf{w}\|_2^2$. Observe três propriedades básicas da :eqref:`eq_wd-objective`:

<!--en:4eb7520a-->
1. **Contrapartida via $\lambda$:** definir $\lambda = 0$ recupera os mínimos quadrados não regularizados; aumentar $\lambda$ impõe um custo mais severo sobre pesos grandes, puxando $\mathbf{w}$ em direção a $\mathbf{0}$ (e levando $\mathbf{w} \to \mathbf{0}$ à medida que $\lambda \to \infty$).

<!--en:ea57fc3f-->
2. **Por que deixamos o viés $b$ sem penalidade:** o viés $b$ simplesmente desloca o nível médio de saída para igualar a média do alvo $y$; encolher $b$ em direção a zero enviesaria todas as previsões para zero caso $y$ fosse medido, digamos, em Kelvin em vez de Celsius, sem reduzir em nada a sensibilidade do modelo a perturbações na entrada.

<!--en:73450303-->
3. **A escala das características importa:** como $\sum_j w_j^2$ soma os coeficientes brutos ao quadrado entre as coordenadas, reexpressar uma característica em milímetros em vez de metros divide seu peso $w_j$ por $1{,}000$ e reduz sua contribuição na penalidade por um fator de $10^6$. Na prática, padronizam-se as características para escalas comparáveis (média zero, variância unitária) antes de aplicar uma penalidade isotrópica $\|\mathbf{w}\|_2^2$.

<!--en:a4462d77-->
Por que penalizar o quadrado da norma $\ell_2$? Em nosso exemplo dos dois termômetros, $(1, 1)^\top$ tem $\|\mathbf{w}\|_2^2 = 2$, ao passo que $(501, -499)^\top$ tem $\|\mathbf{w}\|_2^2 = 500{,}002$, de modo que até mesmo um $\lambda > 0$ minúsculo prefere fortemente tirar a média dos dois sensores em vez de subtraí-los.

<!--en:b540d608-->
### Decaimento de Pesos no Passo de Gradiente

<!--en:6d47223b-->
Como a penalidade $\frac{\lambda}{2}\|\mathbf{w}\|_2^2$ altera nossa regra de atualização do SGD em minilotes? Como $\nabla_{\mathbf{w}}\left(\frac{\lambda}{2}\|\mathbf{w}\|_2^2\right) = \lambda \mathbf{w}$, o passo de gradiente penalizado é

<!--en:64f716a8-->
Observe o primeiro termo à direita: **antes de dar o passo usual de gradiente guiado pelos dados $-\eta\,\partial L / \partial \mathbf{w}$, multiplicamos o vetor de pesos por $(1 - \eta\lambda) < 1$, encolhendo-o (“decaindo-o”) ligeiramente em direção a zero a cada atualização.** Esse fator multiplicativo de encolhimento $(1 - \eta\lambda)$ é a razão pela qual os profissionais de aprendizado profundo chamam a regularização $\ell_2$ de *decaimento de pesos*. (Para o SGD simples, adicionar $\frac{\lambda}{2}\|\mathbf{w}\|_2^2$ à perda e decair os pesos por $(1 - \eta\lambda)$ são algebricamente idênticos; para otimizadores adaptativos como o Adam no :numref:`chap_optimization`, desacoplar o decaimento multiplicativo de pesos no *AdamW* faz uma diferença importante.)

<!--en:1d00da26-->
### A Penalidade $\ell_1$ e a Esparsidade

<!--en:3cd5388f-->
E se substituíssemos o quadrado da norma $\ell_2$ $\|\mathbf{w}\|_2^2 = \sum_j w_j^2$ pela norma $\ell_1$ $\|\mathbf{w}\|_1 = \sum_j |w_j|$, um método conhecido em estatística como *Lasso* :cite:`Tibshirani.1996`? Comparar a geometria de seus conjuntos de restrição (:numref:`fig_ridge_geometry`) revela uma diferença marcante. Minimizar a perda nos dados $L(\mathbf{w})$ sujeita a $\|\mathbf{w}\|_2^2 \leq r^2$ faz uma busca dentro de um disco redondo suave (ou esfera em $\mathbb{R}^d$), em que as curvas de nível elípticas da perda quase sempre tocam a fronteira em um ponto no qual *toda* coordenada $w_j$ é pequena, mas não nula. Minimizar $L(\mathbf{w})$ sujeita a $\|\mathbf{w}\|_1 \leq r$, em contrapartida, faz uma busca dentro de um losango de cantos vivos (politopo cruzado) cujos vértices ficam diretamente sobre os eixos coordenados. As curvas de nível elípticas da perda frequentemente colidem primeiro com um desses cantos vivos, fixando muitas coordenadas $w_j$ em *zero exato* e realizando seleção automática de características (*esparsidade*).

<!--en:62e1b98b-->
![Geometria de restrição da regressão ridge $\ell_2$ (esquerda) vs. regressão Lasso $\ell_1$ (direita). As curvas de nível elípticas da perda nos dados $L(\mathbf{w})$ que se expandem a partir do mínimo não regularizado $\hat{\mathbf{w}}$ tipicamente encontram o círculo suave $\ell_2$ longe dos eixos (mantendo ambos os pesos não nulos), ao passo que frequentemente atingem um canto vivo do losango $\ell_1$ exatamente sobre um eixo (definindo $w_2 = 0$).](../img/mdl-linreg-ridge-geometry.svg)

<!--en:90e0766f-->
### Uma Distribuição a Priori Gaussiana sobre os Pesos

<!--en:ff0dd985-->
Assim como a máxima verossimilhança sob ruído de observação gaussiano nos deu a perda quadrática nos dados na :numref:`subsec_normal_distribution_and_squared_loss`, a estatística bayesiana confere ao decaimento de pesos uma interpretação probabilística igualmente limpa. Suponha que, antes de observar quaisquer dados, coloquemos uma *distribuição a priori* gaussiana isotrópica de média zero sobre os pesos, $w_j \sim \mathcal{N}(0, \tau^2)$ independentemente, de modo que $p(\mathbf{w}) \propto \exp(-\|\mathbf{w}\|_2^2 / (2\tau^2))$, enquanto os rótulos seguem $y \mid \mathbf{x}, \mathbf{w}, b \sim \mathcal{N}(\mathbf{w}^\top\mathbf{x} + b, \sigma^2)$.

<!--en:8a07b62f-->
Pelo teorema de Bayes, a *densidade a posteriori* $p(\mathbf{w} \mid \mathbf{X}, \mathbf{y}) \propto p(\mathbf{y} \mid \mathbf{X}, \mathbf{w}, b)\,p(\mathbf{w})$ é maximizada ao minimizar seu logaritmo negativo (estimação *máximo a posteriori* ou MAP):

<!--en:d0e19a01-->
Dividir tudo por $n / \sigma^2$ recupera nossa função objetivo de decaimento de pesos :eqref:`eq_wd-objective` com $\lambda = \sigma^2 / (n\tau^2)$. Observe quão sensata é essa razão: uma crença a priori mais forte de que os pesos são pequenos (menor $\tau^2$) ou observações mais ruidosas (maior $\sigma^2$) exigem uma regularização $\lambda$ mais forte, ao passo que, quando o tamanho da amostra $n \to \infty$, a penalidade $\lambda = \sigma^2 / (n\tau^2) \to 0$, pois dados abundantes com o tempo falam por si mesmos.

<!--en:d961af34-->
## Decaimento de Pesos do Zero

<!--en:43535bbc-->
Para ver o decaimento de pesos resgatar um modelo com quase tantos pesos quanto exemplos de treinamento, vamos construir um problema sintético de regressão em alta dimensão no qual a dimensão $d = 200$ se aproxima do tamanho da amostra de treinamento $n_{\textrm{train}} = 300$. Especificamente, sorteamos entradas $\mathbf{x} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{200})$ e geramos rótulos a partir de

<!--en:57c56608-->
com $300$ exemplos de treinamento (em minilotes de 20) e $1{,}000$ exemplos de validação, usando `SyntheticRegressionData` da :numref:`sec_oo-design`. Os pesos verdadeiros $\mathbf{w}^* = (0.1, \ldots, 0.1)^\top$ têm escala de coordenada $\tau = 0.1$, e o ruído é substancial: seu desvio padrão $\sigma = 1$ é comparável ao do sinal livre de ruído, $\|\mathbf{w}^*\| = \sqrt{2} \approx 1.4$. Embora 300 exemplos sejam tecnicamente suficientes para identificar todos os 200 pesos, veremos em breve que muitas combinações lineares deles são determinadas apenas fracamente.

<!--en:72b723fe-->
Antes de treinar qualquer coisa, vamos definir dois referenciais para a perda de validação. Para entradas normais padrão independentes $\mathbf{x} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_d)$ e ruído $\epsilon \sim \mathcal{N}(0, \sigma^2)$, a perda esperada em $(\mathbf{w}, b^*)$ é igual a $\frac{1}{2}\|\mathbf{w} - \mathbf{w}^*\|_2^2 + \frac{1}{2}\sigma^2$ (:numref:`sec_linear_scratch`). Um modelo constante trivial que ignora todas as 200 entradas e prevê $b^*$ em toda parte incorre, portanto, em uma perda esperada de $\frac{1}{2}(\|\mathbf{w}^*\|^2 + \sigma^2) = \frac{1}{2}(2 + 1) = 1.5$, enquanto os parâmetros de oráculo $(\mathbf{w}^*, b^*)$ atingem $\sigma^2/2 = 0.5$. Qualquer modelo aprendido deve ficar confortavelmente abaixo de 1.5 para justificar seus 200 pesos.

<!--en:c647d9d5-->
### O Modelo Penalizado

<!--en:e4a9ef3a-->
Definimos `l2_penalty(w)` para retornar $\frac{1}{2}\|\mathbf{w}\|_2^2$:

<!--en:7c914706-->
Criamos uma subclasse de `LinearRegressionScratch` da :numref:`sec_oo-design` (nossa versão orientada a objetos do modelo do zero na :numref:`sec_linear_scratch`). Apenas `training_step` precisa mudar para retornar a função objetivo penalizada :eqref:`eq_wd-objective` para diferenciação e otimização. De modo crucial, `validation_step` continua reportando a perda quadrática não penalizada, garantindo que as perdas de validação para diferentes valores de $\lambda$ permaneçam medidas diretamente comparáveis de precisão preditiva.

<!--en:22cdfdb8-->
### Treinando com e sem a Penalidade

<!--en:568dc56d-->
Vamos escrever `train_scratch(lambd, data)` para treinar `WeightDecayScratch` por 50 épocas com taxa de aprendizado $\eta = 0.05$ (750 passos do SGD) enquanto traçamos as curvas de treinamento e validação, e para retornar o modelo ajustado, as perdas de validação por época e a norma dos pesos aprendidos $\|\mathbf{w}\|_2$ (para comparação, o vetor de pesos verdadeiro $\mathbf{w}^* = (0.1, \ldots, 0.1)^\top \in \mathbb{R}^{200}$ tem $\|\mathbf{w}^*\|_2 = \sqrt{200 \times 0.1^2} \approx 1.4$):

<!--en:94afbb21-->
Começamos com `lambd = 0`, desativando completamente a regularização.

<!--en:15941bf7-->
A perda de treinamento despenca para cerca de 0.2–0.3, bem abaixo do piso irredutível de ruído de 0.5 atingido pelos parâmetros verdadeiros, confirmando que o modelo está memorizando ruído em seus 300 rótulos de treinamento. Enquanto isso, a perda de validação atinge um mínimo de 0.8–1.0 após apenas 2 ou 3 épocas e depois sobe continuamente, terminando tipicamente entre 1.1 e 1.9. Após 50 épocas, esse modelo de 200 pesos devolveu grande parte do seu ganho inicial e frequentemente não se sai melhor (e às vezes se sai pior) do que a constante trivial $b^*$ em 1.5: uma demonstração clássica de sobreajuste. Por que a perda de validação atinge o fundo tão cedo, após apenas 30 a 45 passos de gradiente? Descobriremos o motivo assim que examinarmos quais direções no espaço de pesos a descida de gradiente aprende primeiro.

<!--en:2098c14c-->
Em seguida, ativamos o decaimento de pesos. Em vez de chutar $\lambda$ às cegas, consultamos a fórmula da priori gaussiana: para $\sigma = 1$, $n = 300$ e escala verdadeira dos pesos $\tau = 0.1$, a estimação MAP prescreve $\lambda = \sigma^2/(n\tau^2) = \frac{1}{3}$.

<!--en:3e068915-->
Agora a curva de treinamento acompanha a função objetivo penalizada, que permanece com segurança acima de 0.5: a penalidade impede o modelo de perseguir ruído nos rótulos de treinamento. A perda de validação estabiliza em torno de 0.75–1.05 e permanece plana, bem abaixo do baseline de 1.5 do preditor constante, enquanto a norma dos pesos encolhe de cerca de 2 para cerca de 1.2, na verdade *menor* do que a norma verdadeira $\|\mathbf{w}^*\| \approx 1.4$. Mesmo que os pesos regularizados sejam encolhidos abaixo do comprimento verdadeiro, eles generalizam muito melhor do que os pesos não regularizados.

<!--en:346aa533-->
Sejamos francos sobre o que ganhamos aqui. Em comparação com o modelo não penalizado treinado por todas as 50 épocas, o decaimento de pesos reduz a perda de validação em um quarto até metade. Em comparação com esse mesmo modelo não penalizado interrompido em sua melhor época, contudo, o ganho é pequeno: ambos atingem cerca de 0.8–1.0. A diferença prática está na estabilidade. Como o decaimento de pesos altera a própria função objetivo, sua solução permanece boa não importa por quanto tempo treinemos, ao passo que a execução não penalizada precisa ser interrompida em um ponto ideal do qual a perda de treinamento sozinha não dá nenhum indício. Para entender *por que* tanto a regularização quanto a parada antecipada se comportam dessa maneira, vamos olhar para dentro do vetor de pesos e perguntar quais componentes a penalidade de fato removeu.

<!--en:7008eeb7-->
## Encolhimento ao Longo dos Autovetores

<!--en:ba87bc4b-->
Por que adicionar $\frac{\lambda}{2}\|\mathbf{w}\|_2^2$ melhora tão drasticamente o erro de validação em vez de apenas reduzir todos os pesos cegamente na mesma proporção? Podemos responder a essa pergunta em forma fechada observando o minimizador exato da função objetivo ridge na autobase da matriz de covariância das características.

<!--en:89d8783c-->
### O Estimador Ridge

<!--en:b2d9375f-->
Suponha que as características e os rótulos estejam centralizados de modo que $b = 0$, e escreva a função objetivo ridge :eqref:`eq_wd-objective` em forma matricial:

<!--en:bdbbe0c5-->
Igualar o gradiente $\nabla_{\mathbf{w}} L_{\lambda}(\mathbf{w}) = \frac{1}{n}\mathbf{X}^\top(\mathbf{X}\mathbf{w} - \mathbf{y}) + \lambda \mathbf{w} = \mathbf{0}$ fornece as equações normais regularizadas:

<!--en:a04b02fa-->
Observe a consequência algébrica imediata: mesmo quando $\mathbf{X}^\top\mathbf{X}$ é singular (como ocorre sempre que há menos exemplos do que características: com $n = 20$ e $d = 200$, $\mathbf{X}^\top\mathbf{X}$ possui 180 autovalores nulos, Exercício :exref:`ex_weight-decay-more-weights`), somar $n\lambda\mathbf{I}$ para qualquer $\lambda > 0$ desloca cada autovalor para cima em $n\lambda > 0$, tornando $\mathbf{X}^\top\mathbf{X} + n\lambda\mathbf{I}$ estritamente positiva definida e invertível.

<!--en:405eb427-->
### Fatores de Encolhimento

<!--en:34461345-->
Para ver como a :eqref:`eq_wd-ridge-normal` atua ao longo de cada direção no espaço de características, seja $\mathbf{S} = \frac{1}{n}\mathbf{X}^\top\mathbf{X}$ a matriz $d \times d$ de segundo momento amostral (covariância) das características. Como $\mathbf{S}$ é simétrica e positiva semidefinida (:numref:`sec_linear-algebra`), ela admite uma autodecomposição ortonormal $\mathbf{S} = \sum_{j=1}^d \mu_j \mathbf{v}_j \mathbf{v}_j^\top$ com autovalores $\mu_1 \geq \mu_2 \geq \cdots \geq \mu_d \geq 0$ e autovetores ortonormais $\mathbf{v}_1, \ldots, \mathbf{v}_d$. Aqui $\mu_j = \frac{1}{n}\|\mathbf{X}\mathbf{v}_j\|_2^2$ mede a variância empírica (dispersão) das entradas de treinamento ao longo da direção $\mathbf{v}_j$.

<!--en:35373209-->
Nessa autobase, $\mathbf{S}$ atua sobre $\mathbf{v}_j$ multiplicando-o por $\mu_j$, enquanto $(\mathbf{S} + \lambda\mathbf{I})^{-1}$ atua sobre $\mathbf{v}_j$ dividindo-o por $\mu_j + \lambda$. Sempre que $\mu_j > 0$, comparar a componente ridge $\mathbf{v}_j^\top \hat{\mathbf{w}}_{\lambda}$ com a componente de mínimos quadrados não regularizada $\mathbf{v}_j^\top \hat{\mathbf{w}}_0$ resulta em

<!--en:1d54113c-->
Cada autodireção $\mathbf{v}_j$ é multiplicada por seu próprio *fator de encolhimento* (:numref:`fig_ridge_shrinkage`):

<!--en:393d6b6f-->
![O fator de encolhimento ridge $\mu / (\mu + \lambda)$ ao longo de um autovetor com autovalor $\mu$, em função da constante de regularização $\lambda$ (escala logarítmica). Uma direção bem determinada pelos dados é mantida quase intacta enquanto $\lambda \ll \mu$ e fortemente encolhida em direção a zero quando $\lambda \gg \mu$; o fator é $\frac{1}{2}$ em $\lambda = \mu$ (pontos). Direções com $\mu = 0$ são zeradas para todo $\lambda > 0$ (tracejado).](../img/mdl-linreg-ridge-shrinkage.svg)

<!--en:e71d251e-->
Aqui reside o segredo da regressão ridge: **o decaimento de pesos não é um encolhimento uniforme; é uma filtragem direcional adaptativa à variância.**

<!--en:a1f86f4a-->
- Ao longo de **direções bem determinadas**, nas quais os dados variam amplamente ($\mu_j \gg \lambda$), a inclinação é firmemente fixada pelas observações, e o fator de encolhimento $\mu_j / (\mu_j + \lambda) \approx 1$ deixa a estimativa de mínimos quadrados praticamente intacta.

<!--en:ce283d24-->
- Ao longo de **direções mal determinadas**, nas quais os dados quase não variam ($\mu_j \ll \lambda$), como a diferença $x_1 - x_2$ entre nossos dois termômetros quase idênticos, os mínimos quadrados não regularizados dividem o ruído por um $\mu_j$ minúsculo e explodem (com variância de coeficiente $\sigma^2 / (n \mu_j)$), ao passo que a regressão ridge multiplica por $\mu_j / (\mu_j + \lambda) \approx \mu_j / \lambda \ll 1$ e amortece a componente ruidosa.

<!--en:fe31a261-->
- Ao longo de **direções não observadas do espaço nulo** ($\mu_j = 0$), a regressão ridge define a componente de peso identicamente igual a $0$.

<!--en:b5c33d76-->
### As Direções que Nossos Dados Determinam

<!--en:867f67b7-->
Vamos verificar esse retrato espectral em nosso conjunto de dados `data` com $d = 200$. Primeiro, calculamos os autovalores $\mu_j$ de $\mathbf{S} = \frac{1}{n}\mathbf{X}^\top\mathbf{X}$ para as 300 entradas de treinamento (não centralizadas, o que mal altera o espectro) junto com os fatores de encolhimento em $\lambda = \frac{1}{3}$. Como na :numref:`sec_linear-algebra`, `eigh` retorna os autovalores em ordem crescente com os autovetores como colunas de sua segunda saída. Também contamos quantos autovalores ficam abaixo de $\lambda$, marcando as direções mal determinadas nas quais o método ridge remove mais da metade da coordenada de mínimos quadrados:

<!--en:c00fdb38-->
Nenhum dos autovalores é zero: 300 exemplos são suficientes para gerar todas as 200 dimensões do espaço de pesos. Contudo, os dados restringem algumas direções com muito mais firmeza do que outras. Os autovalores abrangem quase duas ordens de grandeza, de poucos centésimos até cerca de 3.2, com aproximadamente um quarto deles (50 a 60 direções) abaixo de $\lambda = \frac{1}{3}$. Os fatores de encolhimento correspondentes variam de cerca de 0.1 a 0.9. Sua soma define o *número efetivo de parâmetros* $\textrm{df}(\lambda) = \sum_j \mu_j/(\mu_j + \lambda)$, e aqui $\textrm{df}(\frac{1}{3}) \approx 127$: dos 200 pesos brutos, o modelo regularizado se comporta como se tivesse cerca de 127 parâmetros efetivos.

<!--en:ab762a42-->
Qual é o tamanho do estrago que um autovalor minúsculo causa nos mínimos quadrados? Ao longo do autovetor $\mathbf{v}_j$, o ruído nos rótulos injeta $\frac{1}{n}(\mathbf{X}\mathbf{v}_j)^\top\boldsymbol{\epsilon}$ em $\frac{1}{n}\mathbf{v}_j^\top\mathbf{X}^\top\mathbf{y}$, uma perturbação aleatória com desvio padrão $\sigma\sqrt{\mu_j/n}$ (pois $\|\mathbf{X}\mathbf{v}_j\|^2 = n\mu_j$). Os mínimos quadrados dividem por $\mu_j$, o que desloca sua coordenada $\mathbf{v}_j^\top\hat{\mathbf{w}}_0$ em aproximadamente $\sigma/\sqrt{n\mu_j}$: cerca de 0.06 quando $\mu_j = 1$, mas impressionantes 0.3 quando $\mu_j = 0.04$. Como as coordenadas verdadeiras têm magnitude de apenas cerca de $\|\mathbf{w}^*\|/\sqrt{200} = 0.1$, a estimativa de mínimos quadrados ao longo das direções de menor autovalor fica completamente dominada pelo ruído. Enquanto isso, as entradas de validação seguem a normal padrão isotrópica, de modo que a invariância ortogonal de $\|\mathbf{w} - \mathbf{w}^*\|_2^2 = \sum_j c_j^2$ significa que um erro $c_j$ ao longo de $\mathbf{v}_j$ infla a perda esperada de validação em $c_j^2/2$, independentemente de $\mu_j$. Vamos verificar isso diretamente projetando o erro nos parâmetros $\mathbf{w} - \mathbf{w}^*$ de ambos os modelos treinados sobre os autovetores (`V.T @ (w - w_star)`) e comparando o erro quadrático total acumulado nas $k$ direções mal determinadas contra as direções restantes:

<!--en:97e1e654-->
A decomposição conta toda a história. Sem regularização, cerca de um quarto dos autovetores responde por mais da metade do erro quadrático total nos parâmetros: tipicamente entre 0.8 e 2.2, contra apenas cerca de 0.5 em todas as direções restantes somadas. Ativar o decaimento de pesos reduz drasticamente esse erro mal determinado por um fator de 2 a 6 enquanto apara o restante modestamente, deixando cerca de 0.3 a 0.5 em cada grupo. Mesmo ao longo das direções mais bem determinadas, o ruído nos rótulos não é desprezível em relação às coordenadas verdadeiras, de modo que encolhê-las por 0.5–0.9 ainda descarta mais ruído do que sinal. Como rápida verificação de coerência, metade do erro quadrático total nos parâmetros somada a $\sigma^2/2 = 0.5$ coincide aproximadamente com a perda de validação observada em ambas as execuções. Com efeito, o decaimento de pesos realizou simultaneamente ao longo de cerca de 50 direções mal condicionadas o mesmo amortecimento seletivo que realiza na direção da diferença $x_1 - x_2$ de nossos dois termômetros.

<!--en:b41b9fdf-->
Essa lente espectral também resolve o mistério que deixamos em aberto anteriormente: por que a execução não penalizada atingiu sua menor perda de validação após apenas 2 ou 3 épocas? Na perda não penalizada, cada passo de gradiente contrai a distância entre a coordenada atual ao longo de $\mathbf{v}_j$ e sua solução de mínimos quadrados por um fator de $1 - \eta\mu_j$. Após uma única época de 15 passos com $\eta = 0.05$, uma direção de grande autovalor ($\mu_j = 3.2$) já fechou $1 - 0.84^{15} \approx 93\%$ de sua lacuna, ao passo que uma direção de pequeno autovalor ($\mu_j = 0.04$) fechou meros $1 - 0.998^{15} \approx 3\%$. Após 2 épocas, a descida de gradiente essencialmente convergiu ao longo das direções bem determinadas enquanto mal se moveu ao longo das ruidosas — imitando de perto o estimador ridge. A semelhança pode ser tornada quantitativa. Partindo de pesos próximos de zero, $t$ passos acumulam a fração $1 - (1 - \eta\mu_j)^t$ da coordenada de mínimos quadrados ao longo de $\mathbf{v}_j$, o que é próximo do fator ridge $\mu_j/(\mu_j + \lambda)$ com $\lambda \approx 1/(\eta t)$: ambos são próximos de $1$ quando $\mu_j \gg 1/(\eta t)$ e próximos de $\eta t \mu_j$ quando $\mu_j \ll 1/(\eta t)$. Nosso melhor ponto de parada, de 30 a 45 passos com $\eta = 0.05$, resulta em $1/(\eta t)$ entre $0.45$ e $0.67$, na mesma ordem de grandeza do $\lambda = \frac{1}{3}$ prescrito pela priori. Se continuarmos treinando, porém, essas direções mal determinadas absorvem continuamente o ruído dos rótulos, fazendo a perda de validação voltar a subir. A *parada antecipada* é, portanto, uma forma genuína de regularização por mérito próprio e, neste experimento, iguala a precisão do decaimento de pesos. Ela é mais delicada de empregar na prática, contudo, porque o ponto ótimo de parada muda com a taxa de aprendizado e com o ruído do minilote, devendo ser monitorado em dados de validação ao longo de cada execução (Exercício :exref:`ex_weight-decay-early-stopping`).

<!--en:d52bb9d8-->
## Implementação Concisa

<!--en:ca6763fe-->
Como o decaimento de pesos é onipresente no treinamento de redes neurais, todos os principais frameworks de aprendizado profundo permitem que o otimizador aplique a atualização :eqref:`eq_wd-update`, de modo que você não precisa modificar a função de perda. Além da conveniência, essa integração é computacionalmente limpa: o otimizador já percorre cada parâmetro uma vez por passo, de modo que aplicar o fator de decaimento praticamente não adiciona sobrecarga. Os frameworks também oferecem suporte a regras de atualização por parâmetro, permitindo decair os pesos enquanto deixamos os vieses intocados.

<!--en:46a15796-->
Simplesmente criamos uma subclasse de `d2l.LinearRegression` chamada `WeightDecay` e passamos o hiperparâmetro de decaimento de pesos `wd` para o otimizador SGD do framework em `configure_optimizers` (excluindo o parâmetro de viés do decaimento para que apenas os pesos $\mathbf{w}$ sejam penalizados, coincidindo com a :eqref:`eq_wd-objective`).

<!--en:90d19965-->
No Gluon, passamos o hiperparâmetro de decaimento de pesos diretamente como `wd` ao instanciar `Trainer`. Como o Gluon multiplica o decaimento de cada parâmetro por seu próprio atributo `wd_mult`, definir `wd_mult = 0` no viés o isenta do decaimento.

<!--en:2d516e0f-->
Os otimizadores do PyTorch aceitam um argumento `weight_decay`. Ao dividir os parâmetros em dois grupos de parâmetros, aplicamos `weight_decay` apenas a `net.weight`, deixando `net.bias` sem regularização. Assim como na :numref:`sec_linear_concise`, inicializamos os pesos a partir de $\mathcal{N}(0, 0.01^2)$ e o viés com zero, aplicando `weight_init` após a primeira passagem direta materializar os parâmetros da camada preguiçosa.

<!--en:024a5fac-->
Os otimizadores do Keras aceitam um argumento `weight_decay` e multiplicam cada variável por $1 - \eta \cdot$ `weight_decay` antes de cada atualização. Chamar `exclude_from_weight_decay` isenta o viés do encolhimento.

<!--en:a2ebde8c-->
Embora `optax.sgd` não inclua decaimento de pesos diretamente, o Optax compõe otimizadores encadeando transformações de gradiente. Aqui `add_decayed_weights` soma `wd` vezes cada parâmetro ao seu gradiente, e `masked` restringe essa transformação aos parâmetros que satisfazem um predicado — a saber, arrays com mais de uma dimensão (a matriz de pesos, excluindo o vetor de viés).

<!--en:e2aa15a0-->
Para reproduzir exatamente `train_scratch(lambd, data)`, precisamos reescalonar ambos os hiperparâmetros. Como a perda nativa de erro quadrático omite nosso fator de $\frac{1}{2}$, reduzimos a taxa de aprendizado pela metade, para 0.025, exatamente como na :numref:`sec_linear_concise`. No entanto, o termo de decaimento $\lambda\mathbf{w}$ é injetado dentro do otimizador em vez de ser multiplicado pelo gradiente da perda. Com a taxa de aprendizado cortada pela metade, o decaimento de pesos do otimizador deve, portanto, ser dobrado para $2\lambda = \frac{2}{3}$ a fim de que cada passo mantenha exatamente o mesmo fator de contração $1 - 0.025 \cdot \frac{2}{3} = 1 - \frac{1}{60}$.

<!--en:f3701270-->
A norma resultante dos pesos (em torno de 1.2) reproduz nossa execução do zero com $\lambda = \frac{1}{3}$, e a perda de validação (cerca de 2 vezes o valor do zero) também concorda assim que levamos em conta o fator de 2 no erro quadrático médio do framework. Observe que a curva de treinamento traçada agora acompanha o erro quadrático médio simples em vez da perda penalizada, pois o decaimento vive dentro do otimizador e não na função de perda.

<!--en:7ef42fab-->
Na prática cotidiana, ativar o decaimento de pesos é tão simples quanto passar esse único hiperparâmetro ao otimizador. Fora de benchmarks sintéticos, raramente conhecemos de antemão o nível de ruído $\sigma$ ou a escala a priori $\tau$, de modo que $\lambda$ é tipicamente ajustado em dados de validação ao longo de execuções candidatas. Tenha em mente que nossa análise baseada em normas aplica-se diretamente a modelos lineares, cujos pesos são as próprias inclinações da função. Para funções não lineares, medir a complexidade com rigor é mais sutil: arcabouços como espaços de Hilbert com kernel reprodutor (RKHS) estendem penalidades de norma para funções não lineares, embora métodos clássicos de kernel escalem mal para conjuntos de dados massivos. Ainda assim, aplicar decaimento de pesos aos pesos das camadas de redes neurais continua sendo um dos regularizadores mais confiáveis do aprendizado profundo moderno.

<!--en:30ac03ff-->
## Resumo

<!--en:142c3a5e-->
Adicionar uma penalidade quadrática $\ell_2$ $\frac{\lambda}{2}\|\mathbf{w}\|_2^2$ à função objetivo de treinamento (mantendo o viés $b$ sem penalidade) impede que modelos de alta dimensão amplifiquem ruído ao longo de combinações de características quase colineares. No SGD em minilotes, essa penalidade multiplica $\mathbf{w}$ por $(1 - \eta\lambda)$ antes de cada passo de gradiente — daí o nome *decaimento de pesos* — e corresponde à estimação máximo a posteriori sob uma priori gaussiana isotrópica $w_j \sim \mathcal{N}(0, \tau^2)$ com $\lambda = \sigma^2/(n\tau^2)$. Enquanto os cantos vivos de uma penalidade $\ell_1$ levam pesos ao zero exato, a penalidade suave $\ell_2$ atua como um filtro direcional na autobase de $\frac{1}{n}\mathbf{X}^\top\mathbf{X}$: multiplicar cada componente de mínimos quadrados por $\mu_j/(\mu_j + \lambda)$ preserva direções bem determinadas pelos dados ($\mu_j \gg \lambda$), amortece fortemente direções ruidosas ($\mu_j \ll \lambda$) e zera direções não observadas do espaço nulo ($\mu_j = 0$).

<!--en:2294243a-->
## Exercícios

<!--en:f004ea9f-->
1. **A atualização $\ell_1$.** Substitua a penalidade $\frac{\lambda}{2}\|\mathbf{w}\|^2$ por $\lambda \sum_j |w_j|$.
    1. Deduza a atualização do SGD em minilotes para $\mathbf{w}$, usando o subgradiente $\operatorname{sign}(w_j)$ do Exercício :exref:`ex_linear-regression-laplace-noise` no lugar da derivada de $|w_j|$.
    1. Compare a alteração que apenas a penalidade provoca em $w_j$ em um passo dessa atualização com a alteração que ela provoca na atualização :eqref:`eq_wd-update`, tanto para valores grandes quanto pequenos de $|w_j|$.
    1. A atualização do item (a) quase nunca define $w_j$ exatamente igual a zero. Divida-a em um passo de gradiente sobre $L$ seguido pelo passo de penalidade e modifique o passo de penalidade para que defina $w_j$ igual a zero sempre que fosse inverter o sinal de $w_j$. Relacione o resultado com a seleção de características realizada pelo lasso. O passo modificado é a *limiarização suave*, o passo proximal da norma $\ell_1$ (:numref:`subsec_mdl-proximal-operators`).

<!--en:45bb8ce5-->
1. **Encolhimento versus penalidade.** O decaimento de pesos pode ser aplicado encolhendo os pesos antes do passo de gradiente ou somando $\frac{\lambda}{2}\|\mathbf{w}\|^2$ à perda $L$.
    1. Mostre que a atualização $\mathbf{w} \leftarrow (1-\eta\lambda)\mathbf{w} - \eta\nabla L$ é idêntica a um passo de gradiente sobre a perda penalizada $L + \frac{\lambda}{2}\|\mathbf{w}\|^2$.
    1. Suponha que o gradiente seja reescalonado coordenada a coordenada por constantes fixas $a_j > 0$ antes do passo. Encolher e depois avançar fornece a primeira atualização abaixo, e avançar sobre o gradiente penalizado fornece a segunda:

       $$w_j \leftarrow (1-\eta\lambda)\, w_j - \eta a_j \,\partial_{w_j} L
       \qquad \textrm{and} \qquad
       w_j \leftarrow w_j - \eta a_j \left(\partial_{w_j} L + \lambda w_j\right).$$

       Determine para quais $a_j$ as duas coincidem, bem como o fator pelo qual a segunda atualização encolhe $w_j$ em um passo com $\partial_{w_j} L = 0$. Muitos otimizadores usados em aprendizado profundo reescalonam o gradiente dessa maneira. Qual das duas atualizações mantém $\lambda$ como uma taxa de decaimento igual para todos os pesos?

    *Adaptado de Simon Prince,
    [Understanding Deep Learning](https://udlbook.github.io/udlbook/),
    Problema 9.5.*
   :exlabel:`ex_weight-decay-shrinkage-vs-penalty`

<!--en:790c804a-->
1. [code] **Ridge como mínimos quadrados aumentados.** Centralize as 300 entradas e rótulos de treinamento para que o viés desapareça e calcule o estimador ridge para $\lambda = \frac{1}{3}$ de duas maneiras.
    1. Resolva o sistema linear :eqref:`eq_wd-ridge-normal` diretamente, por exemplo com `np.linalg.solve`.
    1. Execute mínimos quadrados ordinários com `lstsq` sobre $\mathbf{X}$ empilhada acima de $\sqrt{n\lambda}\,\mathbf{I}$, com os rótulos $\mathbf{y}$ seguidos por $d$ zeros.

    Confirme que os dois resultados concordam até erros de arredondamento e explique o porquê. Em seguida, compare a norma do resultado com a norma retornada por `train_scratch(lambd, data)` e aponte as diferenças entre os dois procedimentos que poderiam explicar eventual discrepância.

    *Adaptado de Hastie, Tibshirani e Friedman,
    [The Elements of Statistical Learning](https://hastie.su.domains/ElemStatLearn/),
    Exercício 3.12.*
   :exlabel:`ex_weight-decay-augmented-least-squares`

<!--en:293e151d-->
1. [code] **Varredura sobre $\lambda$.** Treine `WeightDecayScratch` em `data` para $\lambda \in \{0.01, 0.1, 0.3, 1, 3, 10, 30\}$.
    1. Trace a perda final de validação e a norma de $\mathbf{w}$ em função de $\lambda$ em eixo logarítmico, com os valores de `train_scratch(0, data)` como linhas horizontais, e informe o $\lambda$ com a menor perda de validação.
    1. Calcule $\textrm{df}(\lambda)$ para os mesmos valores a partir dos autovalores da :numref:`subsec_wd-shrinkage` e trace a perda de validação contra $\textrm{df}(\lambda)$. Compare o formato da curva com o da :numref:`fig_capacity_vs_error`.
    1. O valor $\lambda = \frac{1}{3}$ sugerido pela priori fica próximo do melhor valor da varredura? Gere dados com ruído $\sigma = 0.5$ e com $\sigma = 2$, recalcule o $\lambda$ da priori para cada caso e verifique se ele acompanha o melhor valor de uma varredura.

<!--en:3fb0d4b3-->
1. [code] **Parada antecipada versus decaimento.** A execução não penalizada desta seção atinge sua menor perda de validação após 2 ou 3 épocas, quase tão baixa quanto o patamar final da execução com $\lambda = \frac{1}{3}$.
    1. Partindo de pesos próximos de zero, a descida de gradiente sobre a perda não penalizada multiplica a diferença entre a coordenada ao longo de $\mathbf{v}_j$ e seu valor de mínimos quadrados por $1 - \eta\mu_j$ por passo, de modo que após $t$ passos ela acumulou a fração $1 - (1 - \eta\mu_j)^t$ dessa coordenada. Trace esse fator contra $\mu_j$ para os autovalores da :numref:`subsec_wd-shrinkage`, com $t$ igual a 1, 2 e 50 épocas de 15 passos em $\eta = 0.05$, ao lado do fator ridge $\mu_j/(\mu_j + \lambda)$ em $\lambda = \frac{1}{3}$. Qual valor de $t$ mais se aproxima do estimador ridge?
    1. Treine `WeightDecayScratch` com $\lambda = 0$ por 2 épocas e separe seu erro ao longo dos autovetores como faz a :numref:`subsec_wd-shrinkage`. Compare o erro quadrático nas $k$ direções mal determinadas e nas demais com os valores impressos ali para 50 épocas com $\lambda = 0$ e com $\lambda = \frac{1}{3}$.
    1. Repita a execução não penalizada com $\eta = 0.01$ e com $\eta = 0.1$ e leia a melhor época em `trainer.history`. Explique como ela se desloca e indique o que a parada antecipada exige na prática que a penalidade não exige.
   :exlabel:`ex_weight-decay-early-stopping`

<!--en:0f14076e-->
1. [code] **Mais pesos do que exemplos.** ● Gere dados com 200 características e apenas 20 exemplos de treinamento, pesos verdadeiros $0.01$, viés $0.05$ e ruído $\sigma = 0.01$, em minilotes de 5.
    1. Calcule os autovalores de $\frac{1}{n}\mathbf{X}^\top\mathbf{X}$ para as 20 entradas de treinamento. Quantos são zero, e por que a descida de gradiente nunca altera os pesos ao longo de seus autovetores?
    1. Treine com $\lambda = 0$ e com $\lambda = 3$ por 30 épocas com taxa de aprendizado 0.01, uma vez a partir da inicialização aleatória de `WeightDecayScratch` e outra a partir de $\mathbf{w} = \mathbf{0}$ (passe `sigma=0`). Antes de executar, preveja as quatro perdas de validação a partir da norma dos pesos iniciais nas direções indeterminadas; em seguida, compare.
    1. Compare todas as quatro perdas com a de um modelo que prevê $b^*$ em toda parte. O que o decaimento de pesos alcançou aqui, e o que nenhum valor de $\lambda$ poderia alcançar?
   :exlabel:`ex_weight-decay-more-weights`

<!--en:844ede37-->
[Discussões](https://d2l.discourse.group/t/98)

<!--en:caa16659-->
[Discussões](https://d2l.discourse.group/t/99)

<!--en:564dca37-->
[Discussões](https://d2l.discourse.group/t/236)

<!--en:6b4232f4-->
[Discussões](https://d2l.discourse.group/t/17979)

<!--en:c0d49fbb-->
Decaimento de Pesos e Regularização Espectral<br>
**penalidade ridge ℓ₂ · decaimento multiplicativo · esparsidade lasso ℓ₁ · priori MAP gaussiana · encolhimento do autoespectro**

<!--en:4119b181-->
::: {.slide title="Por Que a Seleção de Características Falha em Características Colineares"}

<!--en:9cc4c16d-->
[Motivação: A Patologia dos Dois Termômetros]{.kicker}

<!--en:35b2b139-->
- **Modelo A ($\mathbf{w} = (1, 1)^\top$):** tira a média de dois sensores $x_1 \approx x_2$ com $\|\mathbf{w}\|_2^2 = 2$, cortando pela metade a variância do ruído dos sensores.

<!--en:3f744e10-->
- **Modelo B ($\mathbf{w} = (501, -499)^\top$):** tem $\|\mathbf{w}\|_2^2 = 500{,}002$; ajusta-se a ruídos minúsculos em $x_1 - x_2$ e amplifica uma deriva de sensor de $2^\circ$ em $+1{,}000$.

<!--en:a66da479-->
- **Controle contínuo de capacidade:** penalizar $\|\mathbf{w}\|_2^2$ mantém todas as $d$ características enquanto amortece continuamente direções mal determinadas.

<!--en:2cf057f6-->
::: {.slide title="A Função Objetivo Penalizada por ℓ₂ (Regressão Ridge)"}

<!--en:f724b79a-->
[Risco Empírico Penalizado]{.kicker}

<!--en:a2293c59-->
- **Limite de sensibilidade de Lipschitz:** limitar $\|\mathbf{w}\|_2$ limita $|\mathbf{w}^\top(\mathbf{x} - \mathbf{x}')| \leq \|\mathbf{w}\|_2\|\mathbf{x} - \mathbf{x}'\|_2$.

<!--en:95ba93f3-->
- **Viés não penalizado e características padronizadas:** o intercepto $b$ apenas desloca as unidades de referência da saída e permanece sem penalidade; as características devem ser padronizadas para variância unitária.

<!--en:a5866a01-->
::: {.slide title="Por Que a Regularização ℓ₂ É Chamada de “Decaimento de Pesos”"}

<!--en:e991f98c-->
[Encolhimento Multiplicativo por Passo]{.kicker}

<!--en:6503debe-->
- **Contração multiplicativa:** antes de aplicar o passo de gradiente dos dados $-\eta\nabla_{\mathbf{w}} L_{\mathcal{B}}$, cada atualização encolhe $\mathbf{w}$ em direção a $\mathbf{0}$ por $(1 - \eta\lambda) < 1$.

<!--en:8ea25100-->
- **Decaimento geométrico de direções não reforçadas:** quando $\nabla_{\mathbf{w}} L_{\mathcal{B}} = \mathbf{0}$, os pesos decaem exponencialmente como $(1 - \eta\lambda)^t$.

<!--en:49101ecf-->
::: {.slide title="Geometria de Restrição: Ridge ℓ₂ vs. Esparsidade Lasso ℓ₁"}

<!--en:d00aec2a-->
[Por Que o Lasso Zera Coordenadas Enquanto o Ridge Mantém Todas Não Nulas]{.kicker}

<!--en:fd70f1b9-->
Pela dualidade lagrangiana, minimizar $L(\mathbf{w}) + \frac{\lambda}{2}\|\mathbf{w}\|_p^p$ equivale a minimizar $L(\mathbf{w})$ dentro de uma bola de norma $\|\mathbf{w}\|_p \leq r$:

<!--en:e83f8235-->
- **Ridge $\ell_2$ (disco suave $\|\mathbf{w}\|_2 \leq r$):** curvas de nível elípticas em expansão de $L(\mathbf{w})$ centradas em $\hat{\mathbf{w}}$ tocam o círculo suave tangencialmente longe dos eixos, mantendo todas as coordenadas não nulas e preferindo $(1, 1)^\top$ a $(2, 0)^\top$.

<!--en:2a112d62-->
- **Lasso $\ell_1$ (losango pontiagudo $\|\mathbf{w}\|_1 \leq r$):** a bola $\ell_1$ $\sum_j |w_j| \leq r$ possui cantos vivos situados diretamente sobre os eixos coordenados; as curvas de nível da perda frequentemente atingem um canto primeiro, definindo $w_2 = 0$ (**esparsidade** / seleção de características).

<!--en:01998736-->
::: {.slide title="Visão Bayesiana: Estimação MAP com Priori Gaussiana"}

<!--en:93ba63e2-->
[Dedução Probabilística de λ]{.kicker}

<!--en:47ad64fc-->
- **Priori gaussiana de média zero $w_j \sim \mathcal{N}(0, \tau^2)$:** maximizar a densidade a posteriori produz a regressão ridge com $\lambda = \sigma^2 / (n\tau^2)$ ($1/3$ para $\sigma = 1, n = 300, \tau = 0.1$).

<!--en:e504a23b-->
::: {.slide title="Banco de Testes de Alta Dimensão: 200 Características, 300 Exemplos"}

<!--en:e315e401-->
[Configuração Experimental do Zero]{.kicker}

<!--en:c46e546c-->
- **Referenciais comparativos:** o oráculo $(\mathbf{w}^*, b^*)$ atinge $\frac{1}{2}\sigma^2 = 0.50$, enquanto o preditor constante $\mathbf{w} = \mathbf{0}$ incorre em $\frac{1}{2}(\|\mathbf{w}^*\|_2^2 + \sigma^2) = 1.50$.

<!--en:d7956d5f-->
::: {.slide title="Sem Regularização (λ = 0) vs. Decaimento pela Priori (λ = 1/3)"}

<!--en:89652da5-->
[Sobreajuste Curado pelo Decaimento de Pesos]{.kicker}

<!--en:74f6b6bb-->
Para $\sigma = 1.0, n = 300, \tau = 0.1$, a fórmula da priori gaussiana prescreve $\lambda = \sigma^2 / (n\tau^2) = 1 / (300 \times 0.01) = \frac{1}{3}$:

<!--en:75036030-->
- **Sem penalidade ($\lambda = 0$):** a perda de treinamento cai para $\sim 0.25$ (bem abaixo do piso de ruído $0.50$), enquanto a perda de validação sobe para $1.1$–$1.9$, não superando o preditor constante trivial em $1.50$.

<!--en:0c756b35-->
- **Com penalidade ($\lambda = 1/3$):** a perda de validação estabiliza em torno de $0.75$–$1.05$ e $\|\hat{\mathbf{w}}\|_2 \approx 1.2$ permanece compacta.

<!--en:993f4194-->
::: {.slide title="Visão Espectral: Encolhimento na Autobase de XᵀX/n"}

<!--en:680c30fc-->
[Por Que o Decaimento de Pesos É Filtragem Direcional, Não Escala Cega]{.kicker}

<!--en:ec37b8fe-->
- **Filtragem adaptativa à variância:** preserva direções bem determinadas ($\mu_j \gg \lambda$), amortece fortemente direções colineares ruidosas ($\mu_j \ll \lambda$) e zera direções do espaço nulo ($\mu_j = 0$).

<!--en:665447b2-->
::: {.slide title="Visualizando o Fator de Encolhimento Direcional μ/(μ + λ)"}

<!--en:343e4f78-->
[Filtragem Adaptativa à Variância]{.kicker}

<!--en:3c7644a3-->
- **Limiar de meia potência ($\mu_j = \lambda$):** uma autodireção cuja variância empírica de características é igual a $\lambda$ tem seu coeficiente de mínimos quadrados reduzido à metade ($\frac{\mu_j}{\mu_j + \lambda} = \frac{1}{2}$).

<!--en:e3497bb9-->
- **Aniquilação do espaço nulo ($\mu_j = 0$):** qualquer direção não observada ($d > n$ ou características duplicadas exatas) é definida identicamente igual a $0$.

<!--en:4ac8d736-->
- **Resolução dos dois termômetros:** para $x_1 \approx x_2$, a direção da soma $\mathbf{v}_+ = (1, 1)^\top/\sqrt{2}$ tem $\mu_+ \approx 2 \gg \lambda$ (preservada), enquanto a direção da diferença $\mathbf{v}_- = (1, -1)^\top/\sqrt{2}$ tem $\mu_- \approx 10^{-6} \ll \lambda$ (zerada, forçando $\hat{w}_1 \approx \hat{w}_2 \approx 1$).

<!--en:510ac963-->
::: {.slide title="Espectro e Decomposição do Erro em Nossas 200 Características"}

<!--en:f29b11c5-->
[Onde Mora o Erro]{.kicker}

<!--en:6a2c0ce3-->
- **Remoção seletiva de ruído:** cerca de $k \approx 55$ autovalores ficam abaixo de $\lambda = 1/3$ ($\operatorname{df} \approx 127$); ativar $\lambda = 1/3$ corta o erro quadrático nessas direções ruidosas em $2\times$–$6\times$.

<!--en:3f1b23b9-->
::: {.slide title="Por Que o SGD Não Regularizado Atingiu o Pico Cedo: Parada Antecipada"}

<!--en:136eff50-->
[Dinâmica Espectral da Descida de Gradiente]{.kicker}

<!--en:726e8dea-->
- **Velocidade dependente do autovalor:** ao longo de $\mathbf{v}_j$, cada passo contrai a distância até $\hat{w}_{0,j}$ por $(1 - \eta\mu_j)$ — após 1 época ($15$ passos com $\eta = 0.05$), $\mu_j = 3.2$ já convergiu $93\%$, enquanto $\mu_j = 0.04$ convergiu apenas $3\%$.

<!--en:96c00333-->
- **Parada antecipada como filtro espectral:** parar após $T$ passos aplica o filtro $1 - (1 - \eta\mu_j)^T \approx \mu_j / (\mu_j + 1/(\eta T))$, imitando o método ridge sem penalidade explícita.

<!--en:d03d2765-->
::: {.slide title="Implementação Concisa: Decaimento de Pesos no Nível do Otimizador"}

<!--en:e9edcc83-->
[Grupos de Parâmetros e Máscaras nos Frameworks]{.kicker}

<!--en:2b37fcbb-->
- **Isentando o viés:** o otimizador aplica decaimento aos pesos enquanto mantém o viés sem penalidade.

<!--en:ca7208b3-->
::: {.slide title="Ajustando Hiperparâmetros Quando o MSE do Framework Omite 1/2"}

<!--en:40f83385-->
[Verificação do Treinamento Conciso]{.kicker}

<!--en:a7b7a9a6-->
Como o MSE do framework omite o fator $\frac{1}{2}$ na perda dos dados, seu gradiente dos dados é dobrado ($2\nabla L$), ao passo que o decaimento de pesos no otimizador soma `wd` $\cdot\,\mathbf{w}$ diretamente ao gradiente sem passar pela perda:

<!--en:357f75db-->
- **Reduzir `lr` à metade, dobrar `wd`:** para preservar tanto o passo nos dados $-\eta \nabla L$ quanto o fator multiplicativo de decaimento por passo $(1 - \eta\lambda) = 1 - 0.05 \times \frac{1}{3} = 1 - \frac{1}{60}$, definimos `lr = 0.025` ($\eta/2$) e `wd = 2 * lambd` ($2/3$).

<!--en:cc7c8950-->
- **Mesma solução:** a execução concisa recupera a mesma norma de pesos $\|\hat{\mathbf{w}}\|_2 \approx 1.2$; seu MSE de validação é o dobro da perda do zero, exatamente o fator $\frac{1}{2}$ ausente.

<!--en:7dbe50c1-->
::: {.slide title="Teste de Conceitos: Prioris, Encolhimento e Decaimento Adaptativo"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:807bdf5d-->
Resolva estas três questões:

<!--en:d05c6f63-->
1. **Custo de encolher o valor verdadeiro:** em nosso benchmark de 200 características ($\|\mathbf{w}^*\|_2^2 = 2.0$, perda esperada de validação $\frac{1}{2}\|\mathbf{w} - \mathbf{w}^*\|_2^2 + 0.5$), em qual perda de validação $\mathbf{w} = 0.8\,\mathbf{w}^*$ incorre?

<!--en:6849d372-->
2. **Parâmetros efetivos em $\lambda = \mu_j$:** uma matriz de projeto de $10$ características possui autovalores $\mu = 2.0$ ($5\times$), $0.5$ ($3\times$) e $0$ ($2\times$). Qual é o valor de $\operatorname{df}(\lambda)$ em $\lambda = 0.5$?

<!--en:545920f3-->
3. **Decaimento de pesos desacoplado (AdamW vs. penalidade $\ell_2$):** se um otimizador adaptativo pré-condiciona o gradiente de cada coordenada por $a_j > 0$, compare a atualização desacoplada $w_j \leftarrow (1 - \eta\lambda)w_j - \eta a_j \partial_{w_j} L$ com a atualização acoplada $w_j \leftarrow w_j - \eta a_j (\partial_{w_j} L + \lambda w_j)$. Qual delas decai todos os pesos à mesma taxa independentemente de $a_j$?

<!--en:557b98b6-->
**Respostas:**

<!--en:297edb21-->
1. Encolher $\mathbf{w}^*$ em $20\%$ produz $\frac{1}{2}\|(0.8 - 1)\mathbf{w}^*\|_2^2 + 0.5 = \frac{1}{2}(0.04)(2.0) + 0.5 = 0.54$: apenas $0.04$ acima do piso do oráculo $0.50$, enquanto o ajuste não regularizado ao ruído custou $> 0.70$.

<!--en:9e6a6bf3-->
2. $\operatorname{df}(0.5) = 5 \cdot \frac{2.0}{2.0 + 0.5} + 3 \cdot \frac{0.5}{0.5 + 0.5} + 2 \cdot \frac{0}{0 + 0.5} = 5(0.8) + 3(0.5) + 0 = 5.5$ parâmetros efetivos de um total de $10$.

<!--en:300dc7f0-->
3. A **atualização desacoplada** (`AdamW`) encolhe cada peso pelo fator uniforme $(1 - \eta\lambda)$; a atualização acoplada encolhe a coordenada $j$ por $(1 - \eta a_j \lambda)$, subdecaindo coordenadas com gradientes históricos grandes ($a_j \ll 1$).

<!--en:ba43a2dd-->
::: {.slide title="Resumo e Principais Conclusões"}

<!--en:d018528e-->
[Resumo]{.kicker}

<!--en:5a8c4df5-->
| Perspectiva sobre o decaimento de pesos | Formulação matemática | Ideia central / mecanismo |

<!--en:9a18c861-->
| **Otimização penalizada** | $\min_{\mathbf{w}, b} L(\mathbf{w}, b) + \frac{\lambda}{2}\|\mathbf{w}\|_2^2$ | Limita a inclinação de Lipschitz $\|\mathbf{w}\|_2$; o viés $b$ nunca é penalizado; as características devem ser padronizadas |

<!--en:d74fc69a-->
| **Passo multiplicativo no SGD** | $\mathbf{w} \leftarrow (1 - \eta\lambda)\mathbf{w} - \eta \nabla_{\mathbf{w}} L_{\mathcal{B}}$ | Encolhe $\mathbf{w}$ em direção a $\mathbf{0}$ pelo fator $1 - \eta\lambda$ a cada passo antes de aplicar o gradiente dos dados |

<!--en:00b36fae-->
| **Geometria de restrição ($\ell_2$ vs. $\ell_1$)** | Esfera suave $\|\mathbf{w}\|_2 \leq r$ vs. losango $\|\mathbf{w}\|_1 \leq r$ | O ridge $\ell_2$ compartilha peso entre características correlacionadas $(1,1)$; o lasso $\ell_1$ atinge cantos nos eixos (esparsidade) |

<!--en:68a148ea-->
| **Priori MAP bayesiana** | $w_j \sim \mathcal{N}(0, \tau^2),\, \epsilon \sim \mathcal{N}(0, \sigma^2) \Rightarrow \lambda = \frac{\sigma^2}{n\tau^2}$ | A penalidade ótima escala com a razão ruído-sinal $\sigma^2/\tau^2$ e decai como $1/n$ |

<!--en:158b27bf-->
| **Encolhimento espectral** | $\mathbf{v}_j^\top\hat{\mathbf{w}}_\lambda = \frac{\mu_j}{\mu_j + \lambda}(\mathbf{v}_j^\top\hat{\mathbf{w}}_0)$, $\operatorname{df}(\lambda) = \sum_j \frac{\mu_j}{\mu_j+\lambda}$ | Preserva direções bem determinadas ($\mu_j \gg \lambda$) e suprime o ruído mal condicionado ($\mu_j \ll \lambda$) |
