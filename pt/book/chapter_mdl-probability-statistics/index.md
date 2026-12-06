<!--en:42325983-->
# Probabilidade e Aprendizado Estatístico

<!--en:cb182177-->
Ao longo do texto principal, treinamos modelos de regressão com erro quadrático e
classificadores com entropia cruzada (veja a :numref:`sec_linear_regression` e a
:numref:`sec_softmax`), relatamos acurácias em conjuntos finitos de teste e escolhemos modelos
comparando pontuações de validação (veja a :numref:`sec_generalization_basics`). Cada
uma dessas etapas extrai uma inferência a partir de uma amostra finita. Considere uma moeda
que dá cara $9$ vezes em $13$ lançamentos: seu viés empírico é
$9/13 \approx 0.69$, mas uma moeda justa produz pelo menos nove caras mais de
uma vez em oito. Uma acurácia de teste é essa mesma moeda lançada uma vez por exemplo de
teste, e este capítulo desenvolve a matemática que explica quando amostras
finitas sustentam conclusões confiáveis e quando elas nos enganam.

<!--en:529dfcd4-->
Organizar a incerteza amostral apoia-se em quatro ideias distintas: uma *distribuição*
que descreve como os resultados variam; um *estimador* que mapeia uma amostra em um número,
cuja dispersão entre amostras hipotéticas difere de uma *distribuição a posteriori*
condicionada à única amostra diante de nós; e uma *cota de generalização*
que certifica quando um erro baixo em uma amostra finita garante erro baixo em novos
dados.

<!--en:1003eeff-->
Percorremos essas quatro ideias em ordem. Primeiro, estabelecemos densidades contínuas
(veja a :numref:`sec_mdl-random_variables`), distribuições conjuntas e transformações
jacobianas (veja a :numref:`sec_mdl-joint-distributions`), as distribuições clássicas
(veja a :numref:`sec_mdl-distributions`) e sua unificação na
família exponencial (veja a :numref:`sec_mdl-exponential-family`), o que explica por que
as regressões linear, logística e softmax compartilham todas o gradiente “previsão
menos observação”. Em seguida, a :numref:`sec_mdl-statistics` desenvolve barras de erro,
testes de hipóteses, intervalos de confiança e o bootstrap, enquanto a
:numref:`sec_mdl-maximum_likelihood` deduz nossas perdas de treinamento a partir da máxima
verossimilhança e conecta a variância dos parâmetros à curvatura de Fisher. Variáveis ocultas
motivam o limite inferior da evidência e o algoritmo de esperança–maximização
(veja a :numref:`sec_mdl-latent-em-elbo`), seguidos pelas aproximações de Laplace, Monte Carlo,
Monte Carlo via cadeias de Markov e variacionais quando as distribuições a posteriori não têm forma
fechada (veja a :numref:`sec_mdl-bayesian-computation`). Por fim, a
:numref:`sec_mdl-concentration-generalization` demonstra cotas de cauda em amostras
finitas e concentração na casca em alta dimensão, a
:numref:`sec_mdl-generalization-bounds` estende essas cotas para convergência uniforme
pós-seleção (veja a :numref:`chap_classification_generalization`), e a
:numref:`sec_mdl-naive_bayes` coloca distribuições, suavização e calibração em
ação na classificação de imagens.

<!--en:97b2c763-->
Leitores já familiarizados com a :numref:`sec_prob` podem passar rapidamente pela álgebra inicial de
momentos, e a :numref:`sec_mdl-bayesian-computation` e a :numref:`sec_mdl-naive_bayes`
podem ser puladas em uma primeira leitura sem quebrar dependências posteriores. A teoria
completa de entropia e divergências continua no
:numref:`chap_mdl-information-theory`, enquanto teoria da medida, séries temporais e
extensões não paramétricas são apresentadas na
:numref:`sec_mdl-probability-statistics-further-reading`.

<!--en:cc62f985-->
Probabilidade e Aprendizado Estatístico: Fundamentos da Inferência sob Incerteza<br>**densidades e jacobianos · famílias exponenciais · estimação e testes · MLE e ELBO · computação bayesiana · concentração e generalização**

<!--en:08c18ba1-->
::: {.slide title="Por Que o Aprendizado Profundo Precisa de Fundamentos Estatísticos"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:8d7c7f89-->
- **A moeda recorrente ($9$ caras em $13$ lançamentos):** $\hat{\theta} = 9/13 \approx 0.692$, mas uma moeda justa ($\theta = 0.5$) produz $\ge 9$ caras em $13.3\%$ das vezes — exatamente como a acurácia de teste em um conjunto finito de avaliação.

<!--en:94bc2259-->
- **Raciocínio direto vs. reverso:** a *probabilidade* (§{sec_mdl-random_variables}–§{num:sec_mdl-exponential-family}) leva um modelo conhecido às frequências dos resultados; a *estatística* (§{sec_mdl-statistics}–§{num:sec_mdl-bayesian-computation}) leva dados finitos de volta a estimativas, barras de erro e distribuições a posteriori.

<!--en:f4b9d48f-->
- **Garantias pós-seleção (§{sec_mdl-concentration-generalization}–§{num:sec_mdl-generalization-bounds}):** escolher o melhor modelo entre execuções de validação é um teste múltiplo disfarçado e exige cotas de convergência uniforme.

<!--en:2246f51c-->
::: {.slide title="Quatro Pilares do Aprendizado Probabilístico"}

<!--en:00be04d1-->
[Arquitetura do Capítulo]{.kicker}

<!--en:499c9244-->
- **1. Distribuições e forma unificada (§{sec_mdl-random_variables}–§{num:sec_mdl-exponential-family}):** densidades, jacobianos, distribuições clássicas e a família exponencial $h(\mathbf{x})e^{\boldsymbol{\eta}^\top T(\mathbf{x}) - A(\boldsymbol{\eta})}$.

<!--en:ab9f460e-->
- **2. Estimação, testes e verossimilhança (§{sec_mdl-statistics}–§{num:sec_mdl-maximum_likelihood}):** compromisso entre viés e variância, valores-$p$, intervalos de confiança, MLE como projeção KL e informação de Fisher.

<!--en:f71e27f4-->
- **3. Modelos latentes e distribuições a posteriori (§{sec_mdl-latent-em-elbo}–§{num:sec_mdl-bayesian-computation}):** verossimilhança marginal $\log p(\mathbf{x})$, desigualdade de Jensen, ELBO, EM, aproximação de Laplace, VI e MCMC.

<!--en:374da574-->
- **4. Concentração e generalização (§{sec_mdl-concentration-generalization}–§{num:sec_mdl-naive_bayes}):** cotas de Chernoff/Hoeffding, geometria da casca em alta dimensão $d$, complexidade de Rademacher e naive Bayes.

<!--en:4311b0a9-->
::: {.slide title="Roteiro: De Distribuições à Inferência a Posteriori (§{sec_mdl-random_variables}–§{num:sec_mdl-bayesian-computation})"}

<!--en:d623abd2-->
[Guia das Seções (Parte I)]{.kicker}

<!--en:e65eaf49-->
- **§{sec_mdl-random_variables}–§{num:sec_mdl-joint-distributions} (cálculo contínuo):** $F'(x) = p(x)$, amostragem por transformação inversa $X = F^{-1}(U)$, lei de Eva e variação volumétrica pelo jacobiano $|\det J_g|^{-1}$.

<!--en:3b5ddc86-->
- **§{sec_mdl-distributions}–§{num:sec_mdl-exponential-family} (catálogo e família exponencial):** limites de binomial para Poisson e CLT, condicionamento gaussiano por Schur, derivadas da função cumulante $\nabla A = \mathbb{E}[T]$ e atualizações conjugadas.

<!--en:baaec0ef-->
- **§{sec_mdl-statistics}–§{num:sec_mdl-bayesian-computation} (inferência e variáveis latentes):** $\mathrm{MSE} = \mathrm{Bias}^2 + \mathrm{Var}$, testes pareados, bootstrap, curvatura de Fisher $nI(\theta)$, EM via ELBO e distribuições a posteriori por MCMC/VI.

<!--en:a3fcca6b-->
::: {.slide title="Roteiro: Garantias e Síntese (§{sec_mdl-concentration-generalization}–§{num:sec_mdl-naive_bayes})"}

<!--en:1bfcc6b1-->
[Guia das Seções (Parte II)]{.kicker}

<!--en:f75f0a61-->
- **§{sec_mdl-concentration-generalization} Desigualdades de concentração:** aprimora a cota $1/(n\varepsilon^2)$ de Chebyshev para decaimento exponencial $\exp(-2n\varepsilon^2)$ via Chernoff/Hoeffding e demonstra por que gaussianas em alta dimensão $d$ concentram-se em uma casca fina de raio $\sqrt{d}$.

<!--en:0a4c09c1-->
- **§{sec_mdl-generalization-bounds} Cotas de generalização:** limita o erro de generalização de pior caso $\sup_{h \in \mathcal{H}} |R(h) - \hat{R}_n(h)|$ na busca de modelos via cotas da união, complexidade de Rademacher e sobreajuste benigno.

<!--en:72e02ec4-->
- **§{sec_mdl-naive_bayes} Classificador naive Bayes:** combina verossimilhanças categóricas/Bernoulli e suavização soma-um de Laplace em um classificador generativo completo de imagens.

<!--en:c8eafc5f-->
::: {.slide title="Como Navegar pelo Capítulo §{num:chap_mdl-probability-statistics}"}

<!--en:123f19cf-->
[Guia de Estudo]{.kicker}

<!--en:988773de-->
- **Espinha dorsal teórica:** leia **§{sec_mdl-random_variables}–§{num:sec_mdl-maximum_likelihood}** em sequência para ver como densidades contínuas e a família exponencial unificam todas as funções de perda supervisionadas e barras de erro estatísticas do texto principal.

<!--en:6ec8a3b2-->
- **Rota rápida:** caso já haja familiaridade com a §{sec_prob} (probabilidade discreta preliminar), passe rapidamente pela álgebra básica de momentos na §{sec_mdl-random_variables}–§{num:sec_mdl-joint-distributions} e concentre-se em amostragem por transformação inversa, lei de Eva, determinantes jacobianos e condicionamento gaussiano.

<!--en:9024af89-->
- **Tópicos avançados modulares:** **§{sec_mdl-bayesian-computation} (Computação Bayesiana)** e **§{sec_mdl-naive_bayes} (Naive Bayes)** são autocontidas e podem ser puladas em uma primeira leitura sem quebrar dependências posteriores.

<!--en:d64cd66b-->
- **Conexões com outros capítulos de matemática:** espectros da álgebra linear e definição positiva vêm do **Capítulo §{num:chap_mdl-linear-algebra}**, jacobianos multivariáveis e convexidade dos **Capítulos §{num:chap_mdl-calculus}–§{num:chap_mdl-optimization}**, e a teoria completa de entropia/KL continua no **Capítulo §{num:chap_mdl-information-theory}**.

<!--en:c9e005f9-->
**A seguir (§{sec_mdl-random_variables} Variáveis Aleatórias):** por que resultados contínuos têm probabilidade pontual nula, como densidades e CDFs se relacionam via $F'(x) = p(x)$ e por que caudas pesadas comprometem médias amostrais.
