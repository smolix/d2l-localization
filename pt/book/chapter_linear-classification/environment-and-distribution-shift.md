<!--en:83fb8e63-->
# Ambiente e Mudança de Distribuição

<!--en:54e53241-->
Toda garantia apresentada na :numref:`chap_classification_generalization` apoiava-se em uma suposição silenciosa: a de que os dados de implantação são sorteados exatamente da mesma distribuição dos nossos conjuntos de treinamento e de teste. No mundo real, essa suposição falha constantemente. Tomógrafos e câmeras são atualizados, ondas sazonais de gripe alteram a prevalência de doenças da noite para o dia, gírias regionais evoluem e, pior ainda, a própria implantação de um modelo pode fazer a população mudar de comportamento. Suponha que um banco descubra em registros históricos que solicitantes de empréstimo calçando sapatos Oxford pagam em dia com mais frequência do que solicitantes de tênis, e implante um classificador que aprova sapatos Oxford e rejeita tênis; em poucas semanas, todos os solicitantes aparecem de Oxford enquanto a taxa subjacente de inadimplência não se move um milímetro — um exemplo clássico da *lei de Goodhart* (quando uma correlação estatística se torna alvo de decisão, deixa de ser uma correlação válida).

<!--en:ef31390f-->
Nesta seção, estudamos como detectar e corrigir mudanças de distribuição entre uma *distribuição de origem* $p_S(\mathbf{x}, y)$ (na qual dispomos de dados rotulados de treinamento) e uma *distribuição-alvo* $p_T(\mathbf{x}, y)$ (na qual observamos apenas entradas não rotuladas de implantação $\mathbf{x}$). Organizamos os três tipos canônicos de mudança passiva conforme o fator da distribuição conjunta que permanece invariante, deduzimos e implementamos a *correção de mudança de covariáveis ponderada por importância* e a *correção de mudança de rótulos via matriz de confusão*, e encerramos com mudança de conceito e laços de retroalimentação.

<!--en:97a1eb6d-->
## Tipos de Mudança de Distribuição

<!--en:5723e1f6-->
Sem *alguma* suposição estrutural conectando $p_S(\mathbf{x}, y)$ e $p_T(\mathbf{x}, y)$, adaptar-se a um domínio-alvo não rotulado é matematicamente impossível: se $p_T(\mathbf{x}) = p_S(\mathbf{x})$ permanecer idêntica enquanto os rótulos de gatos e cachorros trocam de lugar secretamente durante a noite ($p_T(y = \textrm{cat} \mid \mathbf{x}) = p_S(y = \textrm{dog} \mid \mathbf{x})$), nenhum algoritmo que examine apenas imagens-alvo não rotuladas conseguirá detectar a troca.

<!--en:0a5eae36-->
Toda distribuição conjunta se fatora de duas maneiras:

<!--en:de79d1b2-->
Manter um fator condicional invariante enquanto a distribuição marginal deriva define os três regimes clássicos de mudança de distribuição (:numref:`fig_mdl-clf-shift-types`):

<!--en:47945c8c-->
| Regime de mudança | O que muda | O que permanece fixo | Cenário causal natural |

<!--en:969d4dfb-->
| **Mudança de covariáveis** | $p(\mathbf{x})$ | $p(y \mid \mathbf{x})$ | os atributos $\mathbf{x}$ causam o rótulo $y$ |

<!--en:a0c7d4b4-->
| **Mudança de rótulos** | $p(y)$ | $p(\mathbf{x} \mid y)$ | o rótulo $y$ causa os atributos $\mathbf{x}$ |

<!--en:beed80f0-->
| **Mudança de conceito** | $p(y \mid \mathbf{x})$ | com frequência $p(\mathbf{x})$ | a definição do rótulo deriva no tempo ou no espaço |

<!--en:a10b7c61-->
![Três regimes de mudança de distribuição para uma entrada 1D $x$ e duas classes (acima: origem $p_S$; abaixo: alvo $p_T$; linha pontilhada: fronteira de decisão ótima). A mudança de covariáveis desloca $p(x)$ mantendo fixas $p(y \mid x)$ e a fronteira verdadeira; a mudança de rótulos altera as probabilidades a priori $p(y)$ mantendo fixa $p(x \mid y)$ (deslocando a fronteira de Bayes em direção à classe mais rara); a mudança de conceito altera $p(y \mid x)$ diretamente.](../img/mdl-clf-shift-types.svg)

<!--en:02b268f9-->
### Mudança de Covariáveis, Mudança de Rótulos e Mudança de Conceito

<!--en:14b9ab62-->
1. **Mudança de covariáveis ($p(y \mid \mathbf{x})$ invariante):** natural sempre que $\mathbf{x}$ causa $y$. Suponha que treinemos um classificador de gato versus cachorro em fotografias reais (:numref:`fig_cat-dog-train`) e o implantemos em desenhos animados (:numref:`fig_cat-dog-test`). O desenho de um gato continua sendo um gato ($p(y \mid \mathbf{x})$ não muda), mas a distribuição marginal de entrada $p(\mathbf{x})$ deslocou-se para uma nova região do espaço de pixels. Mesmo que a verdadeira fronteira de Bayes não tenha se movido, um modelo mal especificado ou de capacidade limitada ajustado às fotos de origem concentrará sua acurácia onde $p_S(\mathbf{x})$ é densa e poderá falhar gravemente onde $p_T(\mathbf{x})$ reside.

<!--en:883103e9-->
2. **Mudança de rótulos ($p(\mathbf{x} \mid y)$ invariante):** natural sempre que $y$ causa $\mathbf{x}$: por exemplo, doenças causam sintomas, de modo que durante uma epidemia de gripe a prevalência $p(y)$ da gripe dispara enquanto a distribuição de sintomas $p(\mathbf{x} \mid y)$ de um paciente gripado permanece inalterada. Pelo teorema de Bayes, $p(y \mid \mathbf{x}) \propto p(\mathbf{x} \mid y)\,p(y)$, de modo que uma mudança nas probabilidades a priori das classes desloca a fronteira de decisão ótima. Corrigir a mudança de rótulos exige estimar apenas $q$ razões de probabilidades a priori entre classes, em vez de uma razão de densidades de alta dimensão sobre $\mathbf{x}$.

<!--en:d27cd01c-->
3. **Mudança de conceito ($p(y \mid \mathbf{x})$ muda):** o próprio significado do rótulo muda conforme a região geográfica ou o tempo, seja nos nomes regionais dados a refrigerantes nos condados dos EUA (:numref:`fig_popvssoda`), na evolução de critérios diagnósticos ou na intenção sazonal de compra.

<!--en:9dd3d137-->
![Imagens de treinamento de origem para classificação entre gatos e cachorros: fotografias (ilustrações: Lafeez Hossain / 500px / Getty Images; ilkermetinkursova / iStock / Getty Images Plus; GlobalP / iStock / Getty Images Plus; Musthafa Aboobakuru / 500px / Getty Images).](../img/cat-dog-train.png)

<!--en:8426f49e-->
![Imagens-alvo de implantação para classificação entre gatos e cachorros: desenhos animados (ilustrações: SIBAS_minich / iStock / Getty Images Plus; Ghrzuzudu / iStock / Getty Images Plus; id-work / DigitalVision Vectors / Getty Images; Yime / iStock / Getty Images Plus).](../img/cat-dog-test.png)

<!--en:77daf79b-->
![Mudança geográfica de conceito: a palavra mais comum para uma bebida gaseificada adoçada (“pop”, “soda” ou “coke”) nos condados dos EUA (CC-BY: Alan McConchie, PopVsSoda.com).](../img/popvssoda.png)

<!--en:8bbdf031-->
## Correção de Mudança de Covariáveis

<!--en:2dbf84a4-->
### Pesos de Importância

<!--en:7dbd49dc-->
Na implantação, queremos minimizar o *risco no alvo* $R_T[f] = \mathbb{E}_{(\mathbf{x}, y) \sim p_T}[l(f(\mathbf{x}), y)]$. Sob mudança de covariáveis ($p_T(y \mid \mathbf{x}) = p_S(y \mid \mathbf{x}) = p(y \mid \mathbf{x})$), sempre que o suporte da origem cobrir o alvo ($p_S(\mathbf{x}) > 0$ onde quer que $p_T(\mathbf{x}) > 0$), multiplicar e dividir por $p_S(\mathbf{x})$ reescreve o risco no alvo como uma esperança sobre a distribuição de *origem* :cite:`Shimodaira.2000`:

<!--en:7e4604f3-->
em que $\beta(\mathbf{x}) = p_T(\mathbf{x}) / p_S(\mathbf{x})$ é o *peso de importância* da entrada $\mathbf{x}$. Aproximar a :eqref:`eq_covariate-shift-identity` em nossos $n$ exemplos rotulados de origem fornece a *minimização do risco empírico ponderado*:

<!--en:6c77d41e-->
Repare por que a *sobreposição de suportes* ($p_S(\mathbf{x}) > 0$ onde quer que $p_T(\mathbf{x}) > 0$) é inegociável: se uma startup médica coletar amostras de sangue com a doença apenas de pacientes idosos e amostras saudáveis de controle exclusivamente de estudantes universitários de 20 anos, nenhuma reponderação jamais conseguirá fabricar controles idosos saudáveis onde $p_S(\mathbf{x}) = 0$. Mesmo quando os suportes se sobrepõem, razões extremas na cauda direita (:numref:`fig_mdl-clf-density-ratio`) podem fazer um punhado de pontos dominar a soma, colapsando o *tamanho efetivo da amostra* $n_{\textrm{eff}} = (\sum_i \beta_i)^2 / \sum_i \beta_i^2$; truncar os pesos em um teto $\min(\beta_i, c)$ troca uma fração mínima de viés por um $n_{\textrm{eff}}$ muito maior.

<!--en:9794efd0-->
![Densidade de origem $p_S = \mathcal{N}(0, 1)$, densidade-alvo deslocada $p_T = \mathcal{N}(2, 1)$ (acima) e o peso de importância resultante $\beta(x_1) = p_T(x_1)/p_S(x_1) = e^{2x_1 - 2}$ em escala logarítmica com limiar de truncamento $c = 5$ (abaixo).](../img/mdl-clf-density-ratio.svg)

<!--en:6d35b765-->
### Estimando Pesos com um Classificador de Domínio

<!--en:35625807-->
Como estimar $\beta(\mathbf{x}) = p_T(\mathbf{x}) / p_S(\mathbf{x})$ sem estimar separadamente densidades de alta dimensão $p_S$ e $p_T$? Reúna as $n$ entradas de origem (com rótulo de domínio $z = 0$) e as $m$ entradas-alvo não rotuladas (com rótulo de domínio $z = 1$) e treine um *classificador de domínio* binário por regressão logística $P(z = 1 \mid \mathbf{x}) = \sigma(h(\mathbf{x}))$ com logit $h(\mathbf{x})$. Pelo teorema de Bayes,

<!--en:c38897ee-->
Descartando o fator constante $n/m$ (que reescala o objetivo sem mover seu minimizador), basta ponderar cada exemplo de origem por $\beta_i = \exp(h(\mathbf{x}^{(i)}))$ (ou $\min(\exp(h(\mathbf{x}^{(i)})), c)$).

<!--en:d96af1fd-->
O classificador de domínio tem uma segunda utilidade: ele nos informa se existe de fato alguma mudança a corrigir. Se $p_T(\mathbf{x}) = p_S(\mathbf{x})$, nada separa as entradas de origem das entradas-alvo e, em entradas reunidas nas quais não foi treinado, o classificador de domínio permanece no nível do acaso ($1/2$ quando $n = m$). Uma acurácia claramente acima do acaso é, portanto, evidência de que as entradas sofreram mudança. Essa verificação é conhecida como *teste de duas amostras baseado em classificador* :cite:`Lopez-Paz.Oquab.2017`. A mudança de rótulos dispõe de uma verificação ainda mais barata: execute o classificador implantado sobre as entradas-alvo não rotuladas e compare a frequência com que ele prevê cada classe com as mesmas frequências nos dados de validação da origem. Um sistema implantado deve monitorar ambos os indicadores, já que uma mudança precisa ser percebida antes de poder ser corrigida.

<!--en:d6423074-->
### Um Exemplo Bidimensional

<!--en:75ff9b02-->
Vamos observar a reponderação por classificador de domínio salvar um classificador linear em um problema 2D no qual $p_S = \mathcal{N}(\mathbf{0}, \mathbf{I}_2)$, $p_T = \mathcal{N}((2, 0)^\top, \mathbf{I}_2)$ e o rótulo verdadeiro é $y = \mathbf{1}(x_2 > \frac{1}{2}x_1^2 - 1)$. Como a fronteira parabólica verdadeira curva-se para cima, a melhor fronteira linear perto de $(0, 0)$ é quase horizontal e falha drasticamente perto de $(2, 0)$. Geramos $n = 1{,}000$ pontos de origem e $1{,}000$ pontos-alvo, ajustamos o classificador logístico de domínio $h(\mathbf{x})$ para estimar $\beta_i = \exp(h(\mathbf{x}^{(i)}))$ e comparamos a regressão logística não ponderada, a ponderada por importância e a truncada ($c = 5$):

<!--en:acd3485d-->
Nossa única primitiva de aprendizado é a regressão logística ponderada treinada por descida de gradiente. Pela :numref:`subsec_softmax_and_derivatives`, o gradiente da entropia cruzada em relação ao logit é o resíduo $\sigma(\mathbf{w}^\top \mathbf{x} + b) - y$, de modo que ponderar o exemplo $i$ por $\beta_i$ simplesmente multiplica seu resíduo por $\beta_i$.

<!--en:0bc3bb7a-->
Primeiro, reunimos `X_src` (rótulo de domínio $z = 0$) e `X_tgt` ($z = 1$) para treinar nosso classificador de domínio `(w_h, b_h)` via `fit_logreg`, comparamos o logit aprendido $h(\mathbf{x})$ com a razão logarítmica gaussiana analítica $2x_1 - 2$ e inspecionamos os pesos de importância resultantes `beta` na origem e seu tamanho efetivo de amostra `ess`. As últimas linhas sorteiam novas entradas de origem e de alvo e medem com que frequência o classificador de domínio as distingue:

<!--en:48c2ce96-->
Em entradas novas, o classificador de domínio separa a origem do alvo com acurácia de cerca de $0.84$, contra $0.50$ ao acaso, de modo que essa mudança é fácil de detectar. Nenhum classificador pode ir melhor aqui: as duas gaussianas diferem apenas na média de $x_1$, a melhor regra é $x_1 > 1$, e ela acerta com probabilidade $\Phi(1) \approx 0.84$, em que $\Phi$ é a função de distribuição acumulada da normal padrão.

<!--en:5a179b8b-->
Em seguida, treinamos `fit_logreg` nos dados rotulados de origem `(X_src, y_src)` sob três esquemas de ponderação (`'unweighted'`, pesos brutos de importância `'weighted'` e pesos truncados `'clipped'` em $5$) e avaliamos a acurácia de cada classificador em `X_tgt` e `X_src`:

<!--en:4fdaaa71-->
Para visualizar por que a reponderação ajuda de forma tão expressiva, traçamos as nuvens de pontos do alvo e da origem (escalonando a área de cada marcador da origem por `beta`) juntamente com a curva parabólica verdadeira $x_2 = \frac{1}{2}x_1^2 - 1$ e as fronteiras lineares de decisão `'unweighted'` e `'weighted'`:

<!--en:4f073357-->
Veja o resultado: na nuvem-alvo deslocada, o treinamento não ponderado alcança apenas $\sim 50\%$–$60\%$ (pior do que chutar sempre a classe majoritária em $\sim 70\%$), ao passo que a reponderação por importância inclina a fronteira linear de decisão ao longo do ramo direito da parábola e eleva a acurácia no alvo para $\sim 95\%$ usando *zero* rótulos do alvo.

<!--en:e87f632d-->
Seria um erro concluir que devemos sempre reponderar sob mudança de covariáveis. A reponderação ajudou aqui porque uma reta não consegue acompanhar uma parábola: o modelo está mal especificado e precisa escolher onde ser acurado. Um modelo flexível o bastante para ajustar $p(y \mid \mathbf{x})$ onde quer que a origem tenha dados não ganha nada, pois o objetivo ponderado e o não ponderado compartilham então o mesmo minimizador :cite:`Shimodaira.2000`. Redes profundas estão próximas desse regime. Uma vez treinadas até uma perda de treinamento baixa, o efeito dos pesos de importância desaparece :cite:`Byrd.Lipton.2019`, e na coleção WILDS de mudanças do mundo real os métodos projetados para mudança de distribuição raramente superam a simples minimização do risco empírico :cite:`Koh.Sagawa.Marklund.ea.2021`. Na prática, lida-se com a mudança de covariáveis sobretudo treinando em dados mais diversos e fazendo ajuste fino em alguns poucos exemplos rotulados do alvo.

<!--en:7021f174-->
## Correção de Mudança de Rótulos

<!--en:019d54c4-->
Sob mudança de rótulos ($p_T(\mathbf{x} \mid y) = p_S(\mathbf{x} \mid y)$ enquanto as proporções das classes $p_T(y) \neq p_S(y)$ mudam), exatamente a mesma identidade de ponderação por importância pondera cada exemplo de origem da classe $y$ pela razão entre probabilidades a priori $\beta(y) = p_T(y) / p_S(y)$. Como $p_S(y)$ é conhecida a partir dos rótulos de treinamento, o único desafio é estimar as proporções de classes no alvo $\mathbf{p}_T \in \mathbb{R}^q$ a partir de dados-alvo *não rotulados*.

<!--en:b0619740-->
### Estimando Proporções no Alvo pela Matriz de Confusão

<!--en:4b05189b-->
Seja $\mathbf{C} \in \mathbb{R}^{q \times q}$ a matriz de confusão normalizada por coluna do nosso classificador de origem na :numref:`sec_softmax_scratch`, com elementos $C_{ij} = P_S(\hat{c} = i \mid y = j)$ estimados nos dados rotulados de validação da origem. Como $\hat{c}$ é função apenas de $\mathbf{x}$ e $p(\mathbf{x} \mid y)$ é invariante sob mudança de rótulos, vale também $P_T(\hat{c} = i \mid y = j) = C_{ij}$ no domínio-alvo. Pela lei da probabilidade total, o vetor $\boldsymbol{\mu} \in \mathbb{R}^q$ das frequências previstas de cada classe nas entradas-alvo não rotuladas satisfaz :cite:`Saerens.Latinne.Decaestecker.2002,Lipton.Wang.Smola.2018`

<!--en:46921c63-->
Sempre que $\mathbf{C}$ é invertível (o que é garantido se o classificador acertar mais da metade de cada classe, $C_{jj} > 1/2$; veja o Exercício :exref:`ex_environment-and-distribution-shift-label-shift-system`), resolver o sistema linear $q \times q$ dado por $\hat{\mathbf{p}}_T = \mathbf{C}^{-1}\boldsymbol{\mu}$ recupera as proporções desconhecidas das classes no alvo sem um único rótulo do alvo. Além disso, se as probabilidades do classificador de origem aproximarem a distribuição a posteriori na origem $p_S(y \mid \mathbf{x})$ (uma exigência mais forte do que a calibração da classe mais provável vista na :numref:`sec_classification`), a regra de Bayes adapta suas previsões ao domínio-alvo imediatamente, sem retreinamento, somando o deslocamento logarítmico das probabilidades a priori $\log(\hat{p}_T(y) / p_S(y))$ ao logit de cada classe.

<!--en:26d47f84-->
Vamos testar a inversão da matriz de confusão e o ajuste bayesiano de logits no Fashion-MNIST. Primeiro treinamos `d2l.SoftmaxRegression` na divisão balanceada de treinamento e coletamos seus logits de validação `O`, seus rótulos `y` e as classes previstas `pred = O.argmax(axis=1)`:

<!--en:6604117c-->
Em seguida, particionamos aleatoriamente os $10{,}000$ exemplos de validação em um conjunto de validação de origem `src` com $5{,}000$ imagens (usado para estimar a matriz de confusão $10 \times 10$ normalizada por coluna `C`) e uma reserva-alvo `pool` da qual sorteamos um conjunto-alvo enviesado `tgt` no qual $50\%$ de todas as peças são camisas ($400$ camisas e $45$ de cada outra classe), resolvendo então `p_hat = np.linalg.solve(C, mu)` a partir das frequências de previsão `mu` nas entradas-alvo não rotuladas:

<!--en:3840b3cf-->
Por fim, adaptamos as previsões do classificador à distribuição-alvo estimada somando o deslocamento logarítmico a priori `log_w = np.log(np.maximum(p_hat, 1e-6) / 0.1)` aos logits do alvo `O[tgt]` e comparando a acurácia no alvo antes e depois do ajuste:

<!--en:189e12b9-->
Mesmo que o classificador bruto preveja “camisa” em apenas $\sim 20\%$–$40\%$ das imagens-alvo (espalhando o restante entre peças superiores parecidas), $\mathbf{C}^{-1}\boldsymbol{\mu}$ desfaz essa confusão para recuperar uma proporção de camisas próxima do valor real $0.50$ (tipicamente dentro de poucos centésimos, ocasionalmente errando por quase um décimo), e somar $\log(\hat{\mathbf{p}}_T / 0.1)$ aos logits eleva a acurácia no alvo em cerca de 5 a 15 pontos percentuais com zero rótulos no alvo e zero passos de gradiente.

<!--en:2bef31d8-->
## Mudança de Conceito e Retroalimentação

<!--en:d7ef2ea8-->
Quando a *mudança de conceito* altera a própria $p(y \mid \mathbf{x})$, os rótulos históricos tornam-se obsoletos e nenhuma reponderação por importância sobre dados antigos consegue ensinar a nova regra de rotulagem; o monitoramento contínuo sobre um fluxo constante de exemplos recém-rotulados e o ajuste fino ou retreinamento periódicos são essenciais.

<!--en:a75b302b-->
Um cuidado ainda maior é necessário quando as previsões de um modelo desencadeiam *ações que remodelam os futuros dados de treinamento* (*previsão performativa* e *laços de retroalimentação*). No policiamento preditivo (:numref:`fig_mdl-clf-feedback-loop`), enviar patrulhas extras a bairros com alta criminalidade prevista faz com que mais ocorrências sejam registradas ali; realimentar a próxima rodada de treinamento com esses registros enviesados de detenções reforça a previsão em um laço descontrolado. Quebrar ou auditar esses laços exige exploração aleatorizada ou coleta independente de dados, cruzando a fronteira do aprendizado supervisionado passivo para o *aprendizado por reforço* (:numref:`chap_reinforcement_learning`).

<!--en:d7b0ea77-->
![Um laço de retroalimentação descontrolado no policiamento preditivo: as previsões do modelo orientam a alocação de patrulhas, a presença policial determina onde os incidentes são observados e os incidentes registrados tornam-se o próximo conjunto de dados de treinamento.](../img/mdl-clf-feedback-loop.svg)

<!--en:30ac03ff-->
## Resumo

<!--en:40d9f9d1-->
Adaptar-se a um ambiente de implantação não rotulado é impossível sem uma invariância estrutural que conecte a origem $p_S(\mathbf{x}, y)$ e o alvo $p_T(\mathbf{x}, y)$, fatorada seja como mudança de covariáveis ($p(y \mid \mathbf{x})$ fixa enquanto $p(\mathbf{x})$ deriva), mudança de rótulos ($p(\mathbf{x} \mid y)$ fixa enquanto $p(y)$ deriva) ou mudança de conceito ($p(y \mid \mathbf{x})$ deriva). Sob mudança de covariáveis com sobreposição de suportes, ponderar as perdas na origem por $\beta(\mathbf{x}) = p_T(\mathbf{x})/p_S(\mathbf{x}) \propto \exp(h(\mathbf{x}))$ — estimado por um classificador logístico de domínio que separa entradas de origem de entradas-alvo não rotuladas — alinha modelos mal especificados ao risco no alvo. Sob mudança de rótulos, inverter a matriz de confusão da origem via $\hat{\mathbf{p}}_T = \mathbf{C}^{-1}\boldsymbol{\mu}$ recupera as proporções das classes no alvo a partir de previsões não rotuladas e adapta diretamente logits calibrados somando $\log(\hat{\mathbf{p}}_T/\mathbf{p}_S)$. Quando a mudança de conceito ou laços de retroalimentação guiados por decisões alteram o próprio ambiente, a reponderação passiva não basta: sistemas implantados precisam de novos rótulos no alvo e de exploração independente.

<!--en:2294243a-->
## Exercícios

<!--en:efe39533-->
1. **Falta de suporte.** Suponha que $p_S(\mathbf{x}) = 0$ em uma região $\mathcal{A}$ de entradas que tem probabilidade $\pi > 0$ sob o alvo, e que $p_S(\mathbf{x}) > 0$ em todo o complementar. Defina $\beta(\mathbf{x}) = p_T(\mathbf{x})/p_S(\mathbf{x})$ fora de $\mathcal{A}$.
    1. Mostre que o risco ponderado na origem $\mathbb{E}_{(\mathbf{x}, y) \sim p_S}[\beta(\mathbf{x})\, l(f(\mathbf{x}), y)]$ é igual ao risco no alvo sem a contribuição de $\mathcal{A}$. Escreva o termo ausente como $\pi$ vezes uma esperança condicional.
    1. Explique por que nenhuma escolha de pesos nos exemplos de origem consegue recuperar o termo ausente. Construa dois modelos que coincidem fora de $\mathcal{A}$ e têm o mesmo risco ponderado na origem, mas riscos distintos no alvo.

<!--en:56d1269d-->
1. [code] **Quando a reponderação falha.** O código da :numref:`subsec_covariate-shift-correction` (`fit_logreg`, `X_src`, `X_tgt`, `label`) posiciona a média do alvo em $(2, 0)$. Varra a média do alvo sobre $(s, 0)$ para $s \in \{0, 0.5, 1, 2, 3, 4, 6\}$, mantendo fixos $n = 1000$ e a regra de rotulagem.
    1. Para cada $s$, informe a acurácia do classificador de domínio $h$ em dados reunidos retidos e interprete seu crescimento com $s$ em termos de quão detectável é a mudança.
    1. Para cada $s$, registre a acurácia no alvo dos modelos não ponderado, ponderado e truncado ($c = 5$), bem como a da regra que prevê sempre a classe mais comum no alvo. Explique por que a acurácia no alvo isoladamente não permite saber se a reponderação funcionou para valores grandes de $s$.
   :exlabel:`ex_environment-and-distribution-shift-when-reweighting-fails`

<!--en:0c928452-->
1. **O sistema de mudança de rótulos.** Seja $\mathbf{C}$ a matriz de confusão normalizada por coluna da :eqref:`eq_label-shift-system`.
    1. Mostre que $\mathbf{C}$ é invertível sempre que $C_{jj} > \frac{1}{2}$ para toda classe $j$. Dica: suponha que $\mathbf{v}^\top \mathbf{C} = \mathbf{0}$ para algum $\mathbf{v} \neq \mathbf{0}$, examine a coluna $j$ na qual $|v_j|$ é máximo e use o fato de que a coluna soma 1.
    1. Dê um exemplo de classificador para o qual $\mathbf{C}$ é singular e descreva o que $\boldsymbol{\mu}$ ainda pode revelar sobre $\mathbf{p}_T$ nesse caso.
    1. Para duas classes, mostre que um erro $\delta$ na fração $\mu_1$ de previsões positivas altera a fração estimada de positivos em $\delta/(C_{11} - C_{10})$. Usando o erro padrão $\sqrt{\mu_1 (1 - \mu_1)/m}$ de uma fração estimada a partir de $m$ entradas-alvo, encontre de quantas entradas-alvo o exemplo de triagem precisa para obter um erro padrão de 0.01 na fração estimada de pacientes doentes. Repita para um teste mais fraco com $C_{11} = 0.6$ e $C_{10} = 0.4$ na mesma população.
   :exlabel:`ex_environment-and-distribution-shift-label-shift-system`

<!--en:1b4b48e6-->
1. [code] **Pesos aprendidos versus pesos verdadeiros.** ● Reutilize a varredura do Exercício :exref:`ex_environment-and-distribution-shift-when-reweighting-fails` sobre as médias do alvo $(s, 0)$.
    1. Deduza a razão logarítmica verdadeira $\log(p_T(\mathbf{x})/p_S(\mathbf{x}))$ em função de $s$ e compare-a com o $h$ aprendido em cada $s$. Explique como o classificador de domínio consegue atingir alta acurácia para $s$ grande mesmo com $h$ distante da razão logarítmica verdadeira.
    1. Mostre que sob a distribuição de origem os pesos verdadeiros satisfazem $\mathbb{E}[\beta(\mathbf{x})] = 1$ e $\mathbb{E}[\beta(\mathbf{x})^2] = e^{s^2}$, de modo que para $n$ grande seu tamanho efetivo de amostra é cerca de $n e^{-s^2}$. Calcule esse valor para $n = 1000$ e $s = 1, 2, 3$.
    1. Para cada $s$, calcule o tamanho efetivo da amostra dos pesos verdadeiros e dos pesos aprendidos na amostra efetivamente sorteada da origem. Explique por que em $s = 2$ o valor amostral costuma ser muito maior do que $1000\, e^{-4} \approx 18$, e o que isso significa ao julgar a confiabilidade de um ajuste reponderado apenas a partir da amostra. Truncar em $c = 5$ corrige essa escassez?
   :exlabel:`ex_environment-and-distribution-shift-learned-true-weights`

<!--en:1ddf9dad-->
1. **Suposições de mudança a partir de dados não rotulados.** ● Em um domínio binário de origem, $p_S(y = 1) = p_S(y = 0) = \frac{1}{2}$, e a entrada escalar satisfaz $x \mid y = 1 \sim \mathcal{N}(1, 1)$ e $x \mid y = 0 \sim \mathcal{N}(-1, 1)$. Assim, $p_S(y = 1 \mid x) = 1/(1 + \exp(-2x))$. As entradas-alvo não rotuladas seguem a mistura

   $$p_T(x) = 0.8\, \mathcal{N}(x; 1, 1) + 0.2\, \mathcal{N}(x; -1, 1).$$

    1. Suponha mudança de rótulos. Forneça $p_T(y = 1)$ e o limiar sobre $x$ do classificador ótimo de Bayes no alvo.
    1. Suponha em vez disso mudança de covariáveis com a mesma $p_T(x)$. Calcule $p_T(y = 1)$ numericamente e forneça o limiar ótimo de Bayes.
    1. Use seus resultados para explicar por que nenhuma estatística da amostra não rotulada do alvo pode decidir qual das duas correções desta seção se aplica.

<!--en:df536fb8-->
[Discussões](https://d2l.discourse.group/t/105)

<!--en:2b5f0b30-->
Ambiente e Mudança de Distribuição: Covariáveis, Rótulos e Conceito<br>**fatorações conjuntas · mudança de covariáveis · ponderação por razão de densidades · classificador de domínio · inversão de mudança de rótulos · laços de retroalimentação**

<!--en:2dfa0987-->
::: {.slide title="Quando uma Alta Acurácia de Teste Colapsa na Implantação"}

<!--en:94f4a38d-->
[A Lacuna de Implantação]{.kicker}

<!--en:a0f00715-->
Toda garantia estatística na §{chap_classification_generalization} supôs que os dados de implantação provêm exatamente da mesma distribuição $p_S(\mathbf{x}, y)$ das divisões de treinamento e de teste. Na prática, as distribuições de implantação $p_T(\mathbf{x}, y)$ derivam constantemente:

<!--en:a0c9122d-->
- **Mudanças passivas e ativas:** câmeras e tomógrafos hospitalares são atualizados (fotos $\to$ desenhos), epidemias sazonais alteram a prevalência de doenças da noite para o dia, e regras de decisão implantadas induzem adaptação estratégica humana (*lei de Goodhart*: aprovar empréstimos para quem usa sapatos Oxford faz os solicitantes trocarem de calçado sem reduzir o risco de inadimplência).

<!--en:cb8fed40-->
::: {.slide title="Por Que a Adaptação Não Rotulada Precisa de Invariâncias"}

<!--en:09e25449-->
[Impossibilidade de Transferência sem Suposições]{.kicker}

<!--en:d69db0cf-->
Na implantação, observamos exemplos rotulados de **origem** $\{(\mathbf{x}^{(i)}, y^{(i)})\}_{i=1}^n \sim p_S(\mathbf{x}, y)$ e entradas **não rotuladas do alvo** $\{\tilde{\mathbf{x}}^{(j)}\}_{j=1}^m \sim p_T(\mathbf{x})$:

<!--en:7899ced6-->
- **Contraexemplo adversário de inversão de rótulos:** suponha que $p_T(\mathbf{x}) = p_S(\mathbf{x})$, enquanto os rótulos condicionais trocam de lugar secretamente durante a noite ($p_T(y = \text{cat} \mid \mathbf{x}) = p_S(y = \text{dog} \mid \mathbf{x})$).

<!--en:3d84c082-->
- **Não identificabilidade a partir de entradas não rotuladas:** como $p_T(\mathbf{x}) = p_S(\mathbf{x})$, nenhum teste sobre entradas-alvo não rotuladas jamais detectará a troca ($100\%$ de acurácia na origem $\to 0\%$ de acurácia no alvo).

<!--en:e43a2351-->
::: {.slide title="Duas Fatorações Definem Três Regimes de Mudança"}

<!--en:7405723d-->
[Taxonomia da Mudança de Distribuição]{.kicker}

<!--en:6a97d696-->
Toda distribuição conjunta $p(\mathbf{x}, y)$ se fatora em duas direções causais:

<!--en:a3d5fbba-->
- **Mudança de covariáveis ($\mathbf{x} \to y$):** $p(\mathbf{x})$ deriva enquanto $p(y \mid \mathbf{x})$ permanece invariante (p. ex., fotos $\to$ desenhos).

<!--en:9bb1fb78-->
- **Mudança de rótulos ($y \to \mathbf{x}$):** $p(y)$ deriva enquanto $p(\mathbf{x} \mid y)$ permanece invariante (p. ex., surto de gripe no inverno).

<!--en:9cd2161c-->
- **Mudança de conceito:** a própria regra condicional $p(y \mid \mathbf{x})$ deriva na geografia ou no tempo (“soda” vs. “pop”).

<!--en:bc394a6a-->
::: {.slide title="Comparando Geometricamente os Três Regimes de Mudança"}

<!--en:08a4baa3-->
[Densidades de Entrada 1D e Fronteiras Ótimas de Bayes]{.kicker}

<!--en:909db329-->
Densidades conjuntas $p(x, y)$ na origem (acima) vs. no alvo (abaixo); a linha pontilhada é a fronteira ótima de Bayes:

<!--en:96f65616-->
- **Mudança de covariáveis (esquerda):** $p(x)$ desloca-se para a direita enquanto $p(y \mid x)$ e a fronteira de Bayes permanecem fixas — mas um modelo mal especificado ajustado onde $p_S(x)$ é densa pode falhar onde $p_T(x)$ vive.

<!--en:c3af0068-->
- **Mudança de rótulos (centro) e mudança de conceito (direita):** alterar $p(y)$ move a fronteira rumo à classe mais rara via $p(y \mid x) \propto p(x \mid y)p(y)$; a mudança de conceito altera $p(y \mid x)$ diretamente.

<!--en:b12f28a4-->
::: {.slide title="Mudança de Covariáveis vs. Mudança de Rótulos em Detalhe"}

<!--en:4f8a2437-->
[Por Que Modelos Mal Especificados Precisam de Reponderação]{.kicker}

<!--en:28d2d95a-->
- **Mudança de covariáveis ($p(y \mid \mathbf{x})$ fixa):** se $\mathcal{F}$ contivesse a verdadeira $p(y \mid \mathbf{x})$, ajustar em infinitos dados de origem seria ótimo em toda parte. Um modelo limitado (uma reta para uma fronteira curva), em vez disso, sacrifica acurácia onde $p_S(\mathbf{x})$ é pequena.

<!--en:62049350-->
- **Mudança de rótulos ($p(\mathbf{x} \mid y)$ fixa):** a adaptação precisa apenas de **$q$ proporções de classes** $p_T(y)$, e não de uma razão de densidades em $\mathbb{R}^d$.

<!--en:ff172ae8-->
::: {.slide title="Mudança de Conceito: Quando a Regra de Rotulagem Muda"}

<!--en:cb46dc40-->
[Deriva Geográfica e Temporal]{.kicker}

<!--en:2a51ddf3-->
- **Semântica variável dos rótulos:** na mudança de conceito, a própria distribuição condicional $p(y \mid \mathbf{x})$ muda — os mesmos atributos de produto ou descrições de bebida mapeiam para `"pop"` no Meio-Oeste, `"soda"` no Nordeste e `"coke"` no Sul dos EUA.

<!--en:6453997c-->
- **Por que entradas não rotuladas não corrigem mudança de conceito:** quando $p(y \mid \mathbf{x})$ deriva sem alterar $p(\mathbf{x})$, os rótulos históricos ficam defasados; adaptar-se exige coletar um fluxo contínuo de novos rótulos no alvo e fazer ajuste fino ou retreinamento regularmente.

<!--en:8a275c23-->
::: {.slide title="Ponderação por Importância na Mudança de Covariáveis"}

<!--en:a81010f9-->
[Alinhando o Treinamento na Origem com o Risco no Alvo]{.kicker}

<!--en:ef9f61c4-->
Sob mudança de covariáveis ($p_T(y \mid \mathbf{x}) = p_S(y \mid \mathbf{x}) = p(y \mid \mathbf{x})$) com sobreposição de suportes ($p_S(\mathbf{x}) > 0$ onde quer que $p_T(\mathbf{x}) > 0$), o risco no alvo se reescreve como uma esperança ponderada sobre $p_S$ (Shimodaira, 2000):

<!--en:c25c175a-->
- **ERM ponderada:** em $n$ exemplos rotulados de origem, minimize $\frac{1}{n}\sum_{i=1}^n \beta_i\,l(f(\mathbf{x}^{(i)}), y^{(i)})$.

<!--en:792928be-->
::: {.slide title="Sobreposição de Suportes, Explosão da Cauda e Truncamento"}

<!--en:f868944a-->
[Variância e Tamanho Efetivo da Amostra]{.kicker}

<!--en:8cbc7d28-->
A ponderação por importância enfrenta dois riscos estatísticos fundamentais:

<!--en:6fff7f6c-->
- **Falta de suporte ($p_S(\mathbf{x}) = 0$ nos pontos em que $p_T(\mathbf{x}) > 0$):** se os controles de origem incluem apenas pessoas de 20 anos enquanto os pacientes-alvo têm 70 anos, $\beta(\mathbf{x})$ é indefinido e nenhuma reponderação de jovens de 20 anos fabrica dados de 70 anos.

<!--en:3471f16d-->
- **Explosão de pesos e tamanho efetivo da amostra ($n_{\text{eff}}$):** para $p_S = \mathcal{N}(0,1)$ e $p_T = \mathcal{N}(2,1)$, $\beta(x_1) = e^{2x_1 - 2}$ atinge $55$ em $x_1 = 3$, colapsando:
  $$n_{\mathrm{eff}} = \frac{\big(\sum_{i=1}^n \beta_i\big)^2}{\sum_{i=1}^n \beta_i^2} \ll n$$

<!--en:e438db2a-->
- **Truncamento de pesos:** limitar $\tilde{\beta}_i = \min(\beta_i, c)$ (p. ex., $c = 5$) troca um pequeno viés por uma grande redução de variância.

<!--en:136979a0-->
::: {.slide title="Estimando Razões de Densidades com Classificador de Domínio"}

<!--en:93c25ad8-->
[Evitando Estimação de Densidades em Alta Dimensão]{.kicker}

<!--en:b5d2e64d-->
Em vez de estimar $p_S(\mathbf{x})$ e $p_T(\mathbf{x})$ separadamente em $\mathbb{R}^d$, reúna $n$ entradas de origem ($z = 0$) com $m$ entradas-alvo não rotuladas ($z = 1$) e treine um **classificador logístico de domínio** $P(z = 1 \mid \mathbf{x}) = \sigma(h(\mathbf{x}))$:

<!--en:28df1aa0-->
- **Fórmula direta da razão de densidades:** $\beta(\mathbf{x}) = \frac{n}{m}\exp(h(\mathbf{x})) \propto \exp(h(\mathbf{x}))$, exigindo **zero rótulos no alvo**.

<!--en:e65227a4-->
::: {.slide title="Referência 2D de Mudança de Covariáveis: Configuração"}

<!--en:a50ab8b3-->
[Fronteira Parabólica Verdadeira com Gaussiana Deslocada]{.kicker}

<!--en:b65ccb42-->
Sejam $p_S = \mathcal{N}(\mathbf{0}, \mathbf{I}_2)$, $p_T = \mathcal{N}((2, 0)^\top, \mathbf{I}_2)$ e a regra verdadeira invariante $y = \mathbf{1}(x_2 > \frac{1}{2}x_1^2 - 1)$:

<!--en:573e3f4a-->
::: {.slide title="Treinando o Classificador de Domínio e Pesos de Importância"}

<!--en:a50ab8b3-2-->
[Fronteira Parabólica Verdadeira com Gaussiana Deslocada]{.kicker}

<!--en:748d079d-->
Reunir `X_src` ($z = 0$) e `X_tgt` ($z = 1$) estima o logaritmo da razão de densidades $h(\mathbf{x})$, os pesos na origem $\beta_i = \exp(h(\mathbf{x}^{(i)}))$ e seu tamanho efetivo de amostra:

<!--en:729b2237-->
::: {.slide title="O Classificador de Domínio Recupera a Razão Logarítmica"}

<!--en:a50ab8b3-3-->
[Fronteira Parabólica Verdadeira com Gaussiana Deslocada]{.kicker}

<!--en:3bca8e64-->
- **Razão logarítmica e truncamento:** o $h(\mathbf{x}) \approx 2x_1 - 2$ aprendido coincide com $\log(p_T/p_S)$, enquanto truncar $\beta_i \le 5$ eleva $n_{\mathrm{eff}}$ para $\sim 200$.

<!--en:a8f9c840-->
- **Mudança detectada:** a acurácia de domínio retida $\approx 0.84$ atinge o teto de Bayes $\Phi(1) \approx 0.84$ (vs. $0.50$ ao acaso).

<!--en:fd881cc7-->
::: {.slide title="Regressão Logística Ponderada por Importância"}

<!--en:871ff5c1-->
[ERM Não Ponderada vs. Ponderada por Importância vs. Truncada]{.kicker}

<!--en:71c34a45-->
Ponderando o resíduo do gradiente de cada exemplo de origem por $\beta_i = \exp(h(\mathbf{x}^{(i)}))$ dentro de `fit_logreg`:

<!--en:8501e968-->
::: {.slide title="A Regressão Logística Ponderada Eleva a Acurácia no Alvo"}

<!--en:871ff5c1-2-->
[ERM Não Ponderada vs. Ponderada por Importância vs. Truncada]{.kicker}

<!--en:7de4b298-->
A reponderação eleva a acurácia no alvo de $\sim 50\%$–$60\%$ para $\sim 95\%$ sem um único rótulo no alvo:

<!--en:5beb1ee8-->
::: {.slide title="Como os Pesos de Importância Inclinam a Fronteira Linear"}

<!--en:cf7f8ecb-->
[Efeito Geométrico da Correção de Mudança de Covariáveis]{.kicker}

<!--en:5a38eb1c-->
Traçar a nuvem de origem (área dos círculos $\propto \beta_i$), a nuvem-alvo deslocada (laranja) e as fronteiras lineares ajustadas explica o salto de $35$ a $45$ pontos na acurácia:

<!--en:884d1431-->
- **Fronteira linear não ponderada (verde):** ajusta o fundo da parábola perto de $(0, 0)$ com uma reta quase horizontal ($x_2 \approx -0.6$), errando quase metade da nuvem-alvo em torno de $(2, 0)$.

<!--en:7b67bb2b-->
- **Fronteira ponderada por importância (vermelho):** reduz o peso dos pontos perto de $x_1 \le 0$ e enfatiza pontos da origem na cauda direita ($x_1 > 1$), inclinando a reta para acompanhar o ramo direito da parábola onde residem os dados-alvo.

<!--en:4968e2d5-->
::: {.slide title="Correção de Mudança de Rótulos pela Matriz de Confusão"}

<!--en:3ff023dc-->
[Estimação de Mudança em Caixa-Preta (BBSE / Saerens et al.)]{.kicker}

<!--en:1a9a84b4-->
Sob **mudança de rótulos** ($p_T(\mathbf{x} \mid y) = p_S(\mathbf{x} \mid y)$, $p_T(y) \neq p_S(y)$), como estimamos as probabilidades a priori desconhecidas $\mathbf{p}_T \in \mathbb{R}^q$ no alvo a partir de entradas **não rotuladas**?

<!--en:dc78cf53-->
- **Invariância da matriz de confusão normalizada por coluna $\mathbf{C}$:** como $p(\mathbf{x} \mid y)$ é invariante, $C_{ij} = P(\hat{c}(\mathbf{x}) = i \mid y = j)$ é idêntica na origem e no alvo.

<!--en:c8fb6fcf-->
- **Lei da probabilidade total nas previsões do alvo $\boldsymbol{\mu}$:**
  $$\mu_i = P_T(\hat{c}(\mathbf{x}) = i) = \sum_{j=1}^q C_{ij}\,p_T(y = j) \iff \mathbf{C}\,\mathbf{p}_T = \boldsymbol{\mu}$$

<!--en:3576789e-->
::: {.slide title="Invertendo C para Recuperar as Proporções de Classes no Alvo"}

<!--en:15753c27-->
[Exemplo Clínico Resolvido e Condição de Invertibilidade]{.kicker}

<!--en:45e63f26-->
Sempre que $\mathbf{C}$ é invertível (garantido se a revocação por classe for $C_{jj} > 1/2$), resolver $\hat{\mathbf{p}}_T = \mathbf{C}^{-1}\boldsymbol{\mu}$ recupera as probabilidades a priori no alvo com zero rótulos do alvo:

<!--en:d0321a42-->
- **Exemplo clínico resolvido ($90\%$ de sensibilidade, $5\%$ de FPR):** quando uma clínica no inverno observa $\mu_2 = 13.5\%$ de resultados positivos:
  $$0.05(1 - p) + 0.90p = 0.135 \implies 0.85p = 0.085 \implies p = 0.10$$
  separando a verdadeira prevalência de gripe de $10\%$ dos $4.5\%$ de alarmes falsos e $1\%$ de casos perdidos.

<!--en:3eae04ad-->
::: {.slide title="Desfazendo a Mudança de Rótulos no Fashion-MNIST"}

<!--en:e1e70e85-->
[Salto de 50% em Camisas e Ajuste Instantâneo de Logits de Bayes]{.kicker}

<!--en:02f1364c-->
Estimando $\mathbf{C}$ em $5{,}000$ imagens balanceadas de validação e testando em um conjunto-alvo não rotulado no qual **as camisas saltam de $10\%$ para $50\%$**:

<!--en:e65a3660-->
::: {.slide title="Ajuste Instantâneo de Logits de Bayes"}

<!--en:e1e70e85-2-->
[Salto de 50% em Camisas e Ajuste Instantâneo de Logits de Bayes]{.kicker}

<!--en:33175287-->
- **Ajuste instantâneo de logits de Bayes:** somar $\log\frac{\hat{p}_T(y)}{p_S(y)}$ ao logit de cada classe eleva a acurácia no alvo em $\sim 5\text{--}15$ pontos com zero passos de gradiente.

<!--en:b7e348e3-->
- **Sem retreinamento:** os pesos da origem permanecem fixos; apenas as probabilidades a priori das classes mudam.

<!--en:a11dc798-->
::: {.slide title="Mudança de Conceito e Laços de Retroalimentação Performativos"}

<!--en:a3c2dd61-->
[Quando o Modelo Remodela Seu Próprio Ambiente]{.kicker}

<!--en:fc31d780-->
Em sistemas sociotécnicos implantados, as previsões não apenas observam o mundo — elas desencadeiam **ações** que alteram as distribuições futuras de dados (*previsão performativa*):

<!--en:a471d16c-->
- **Laço descontrolado no policiamento preditivo:** alta criminalidade prevista no bairro $A$ envia patrulhas extras a $A$; maior presença policial registra mais infrações leves em $A$ enquanto deixa o bairro $B$ sem patrulhamento; retreinar nas detenções registradas reforça o viés inicial.

<!--en:66418113-->
- **Quebrando laços de retroalimentação:** a reponderação passiva por importância não corrige dados censurados pelas próprias decisões do modelo; a auditoria exige exploração aleatorizada (bandidos / RL) ou medição independente de desfechos.

<!--en:231ae278-->
::: {.slide title="Teste de Conceitos: Diagnosticando e Corrigindo Mudanças"}

<!--en:26a317d8-->
[Teste de Conceitos]{.kicker}

<!--en:bd9216d9-->
Teste sua compreensão diagnóstica e matemática sobre mudança de distribuição:

<!--en:f09d1907-->
1. **Classificando mudanças:** identifique se cada cenário corresponde a *mudança de covariáveis*, *mudança de rótulos* ou *mudança de conceito*: *(a)* atualizar a câmera de um pedágio rodoviário para maior contraste; *(b)* uma onda de calor no verão triplicando a fração de pedidos de sandálias em uma loja virtual; *(c)* um manual de psiquiatria revisando os critérios diagnósticos de uma condição.

<!--en:1189f46d-->
2. **Razão entre pesos de importância:** em nosso exemplo gaussiano 2D no qual $\beta(\mathbf{x}) = \exp(2x_1 - 2)$, quantas vezes mais peso carrega um ponto de origem em $(3, 0)$ em comparação a um ponto em $(1, 0)$, e qual é o tamanho efetivo teórico da amostra para $n$ grande, $n_{\text{eff}} / n = 1 / \mathbb{E}_S[\beta^2]$, para distância de deslocamento $s = 2$ ($\mathbb{E}_S[\beta^2] = e^{s^2}$)?

<!--en:5e562342-->
3. **Não identificabilidade sem conhecimento causal (Exercício 5):** se as entradas-alvo não rotuladas $x$ se deslocarem para valores positivos, algum teste estatístico sobre as entradas-alvo não rotuladas pode dizer se ocorreu *mudança de covariáveis* ou *mudança de rótulos*?

<!--en:667fad3d-->
**Respostas:** **(1)** *(a)* Mudança de covariáveis ($p(\mathbf{x})$ muda, a identidade do veículo $p(y\mid\mathbf{x})$ permanece fixa); *(b)* Mudança de rótulos ($p(y)$ muda, a foto do produto $p(\mathbf{x}\mid y)$ permanece fixa); *(c)* Mudança de conceito ($p(y\mid\mathbf{x})$ muda). **(2)** $\beta(3,0) = e^4 \approx 54.6$ vs. $\beta(1,0) = e^0 = 1$ ($54.6\times$ mais peso); teoricamente, $n_{\mathrm{eff}} \approx n e^{-s^2} = 1000 e^{-4} \approx 18.3$ exemplos efetivos. **(3)** Não: exatamente a mesma marginal no alvo $p_T(x)$ pode surgir tanto de $p_T(x)$ deslocando-se com $p(y\mid x)$ fixa (caso em que o limiar ótimo permanece fixo) quanto de $p_T(y=1)$ subindo com $p(x\mid y)$ fixa (caso em que o limiar ótimo se move). Escolher a correção certa requer conhecimento causal do domínio.

<!--en:4da51157-->
::: {.slide title="Resumo: Regimes de Mudança de Distribuição e Correções"}

<!--en:27de615d-->
[Resumo da Seção]{.kicker}

<!--en:1787017a-->
| Regime de mudança | Fator invariante | Algoritmo de correção | Requisito essencial e armadilha |

<!--en:13851209-->
| **Mudança de covariáveis** | $p(y \mid \mathbf{x})$ fixa ($p(\mathbf{x})$ muda) | ERM ponderada com $\beta(\mathbf{x}) = \frac{p_T(\mathbf{x})}{p_S(\mathbf{x})} \propto \exp(h(\mathbf{x}))$ via classificador logístico de domínio | Exige sobreposição de suportes ($p_S > 0$ sempre que $p_T > 0$); truncar $\min(\beta_i, c)$ para preservar $n_{\mathrm{eff}}$ |

<!--en:699ea068-->
| **Mudança de rótulos** | $p(\mathbf{x} \mid y)$ fixa ($p(y)$ muda) | Resolver $\mathbf{C}\,\hat{\mathbf{p}}_T = \boldsymbol{\mu}$ para obter as probabilidades a priori no alvo; reponderar por $\hat{p}_T(y)/p_S(y)$ ou somar $+\log\frac{\hat{p}_T(y)}{p_S(y)}$ aos logits | Exige matriz de confusão $\mathbf{C}$ invertível na origem (garantida se a revocação por classe for $C_{jj} > 1/2$) |

<!--en:f2083461-->
| **Mudança de conceito** | Nenhum ($p(y \mid \mathbf{x})$ deriva) | Monitoramento contínuo em dados recém-rotulados no alvo + ajuste fino / retreinamento periódicos | Entradas-alvo não rotuladas não detectam mudança de conceito quando $p(\mathbf{x})$ não muda |

<!--en:e8a7654e-->
| **Laços de retroalimentação** | Performativo: ações do modelo alteram $p_T(\mathbf{x}, y)$ | Coletar dados retidos independentes não filtrados pelas decisões do modelo; usar exploração aleatorizada | Retreinar em registros censurados pelo modelo cria laços autoinflados descontrolados |
