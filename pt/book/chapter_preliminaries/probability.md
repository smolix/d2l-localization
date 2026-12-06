<!--en:5e7faec5-->
# Probabilidade e Estatística

<!--en:45ce2983-->
O aprendizado de máquina gira inteiramente em torno de raciocinar sob incerteza: prever quão provável é que um paciente sofra um infarto, julgar se a leitura de um sensor é anômala ou decidir se uma diferença de acurácia de $0.90$ ($230/256$ imagens de teste) para $0.87$ no minilote seguinte reflete uma mudança real ou mera flutuação aleatória de amostragem.

<!--en:67be9aaf-->
O experimento mental mais transparente da teoria das probabilidades continua sendo o lançamento de uma moeda: se uma moeda cai em cara $56$ vezes em $100$ lançamentos, devemos suspeitar que ela seja enviesada? Mesmo uma moeda honesta raramente cai em cara exatamente $50$ vezes, de modo que precisamos perguntar se um desvio de $6$ caras é maior do que o acaso produz rotineiramente. A *probabilidade* raciocina para a frente, de um modelo conhecido (uma moeda honesta) até a plausibilidade dos resultados, ao passo que a *estatística* raciocina de trás para a frente, a partir dos dados observados ($56$ caras em $100$ lançamentos), para inferir propriedades do processo subjacente.

<!--en:64f8ff51-->
Nesta seção, simulamos lançamentos de moeda para observar flutuações amostrais em ação, introduzimos espaços amostrais, eventos, variáveis aleatórias, distribuições conjuntas e independência e deduzimos o *erro padrão* $\sigma/\sqrt{n}$ por meio de esperança e variância para responder à questão da moeda. Em seguida, desenvolvemos probabilidade condicional e o teorema de Bayes em um exame diagnóstico médico de duas etapas.

<!--en:21d45b56-->
## Amostragem

<!--en:116bea33-->
### Lançamentos Simulados de Moeda

<!--en:2b66d2b6-->
Para uma moeda *honesta*, a simetria entre cara e coroa implica $P(\textrm{heads}) = 0.5$. Extrair realizações de um processo aleatório chama-se *amostragem*: abaixo, simulamos $100$ lançamentos primeiro testando se sorteios uniformes em $[0, 1)$ excedem $0.5$, e depois usando o amostrador *multinomial* de nosso framework com $n = 100$ e probabilidades $(0.5, 0.5)$:

<!--en:633c48bd-->
No JAX, dividimos uma chave explícita de PRNG inicializada a partir de `random` para que cada execução produza novas contagens.

<!--en:8885d18f-->
### Frequências e Probabilidades

<!--en:ecd75a0b-->
Dividir as contagens observadas por $n$ fornece a *frequência* empírica $\hat{p}$, um *estimador* da probabilidade verdadeira $p = P(\textrm{heads}) = 0.5$. Repetir simultaneamente cinco vezes o experimento de 100 lançamentos produz uma matriz $5 \times 2$ de frequências empíricas que flutuam visivelmente em torno de $0.5$:

<!--en:433a88e9-->
Aumentar cem vezes o tamanho amostral para $n = 10{,}000$ lançamentos reduz o erro amostral típico por $\sqrt{100} = 10$, aproximando muito mais as frequências empíricas de cara e coroa de $(0.5, 0.5)$:

<!--en:6d42a65e-->
Acompanhar a frequência acumulada após cada lançamento de $1$ a $10{,}000$ via `cumsum` ilustra a *lei dos grandes números* (:numref:`sec_mdl-statistics`), a qual garante que $\hat{p} \to p$ quando $n \to \infty$:

<!--en:bcf814a9-->
Para saber *quão rápido* $\hat{p}$ estabiliza — e se $56/100$ é suspeito — formalizamos agora variáveis aleatórias e sua dispersão.

<!--en:60a76152-->
## Eventos e Variáveis Aleatórias

<!--en:22e6763c-->
### Espaços Amostrais e Eventos

<!--en:9ebdac3a-->
O conjunto de todos os resultados possíveis de um experimento aleatório é seu *espaço amostral* $\mathcal{S}$ (para um lançamento de dado, $\mathcal{S} = \{1, 2, 3, 4, 5, 6\}$). Um *evento* é qualquer subconjunto $\mathcal{A} \subseteq \mathcal{S}$ (como “obter um número par”, $\mathcal{A} = \{2, 4, 6\}$, ou “pelo menos $5$”, $\mathcal{B} = \{5, 6\}$). Uma função de *probabilidade* $P$ atribui um número real a cada evento $\mathcal{A} \subseteq \mathcal{S}$ obedecendo aos três axiomas de Kolmogorov :cite:`Kolmogorov.1933`:

<!--en:e0616503-->
* **Não negatividade:** $P(\mathcal{A}) \geq 0$;

<!--en:f7cdeb8b-->
* **Normalização:** $P(\mathcal{S}) = 1$;

<!--en:44515ed4-->
* **Aditividade enumerável:** para eventos mutuamente exclusivos $\mathcal{A}_1, \mathcal{A}_2, \ldots$ ($\mathcal{A}_i \cap \mathcal{A}_j = \emptyset$ para $i \neq j$), $P(\bigcup_i \mathcal{A}_i) = \sum_i P(\mathcal{A}_i)$.

<!--en:49a04015-->
Desses axiomas decorrem a regra do complementar $P(\mathcal{A}') = 1 - P(\mathcal{A})$, $P(\emptyset) = 0$ e a fórmula de inclusão–exclusão (:numref:`fig_prob_venn`):

<!--en:11562f8e-->
![Dois eventos $\mathcal{A}$ e $\mathcal{B}$ em um espaço amostral $\mathcal{S}$. A soma $P(\mathcal{A}) + P(\mathcal{B})$ conta duas vezes a interseção $\mathcal{A} \cap \mathcal{B}$.](../img/probability-venn.svg)

<!--en:4198d9ae-->
### Variáveis Aleatórias e Distribuições

<!--en:2aa73bd4-->
Uma *variável aleatória* $X$ mapeia resultados de $\mathcal{S}$ em valores numéricos (por exemplo, o número de caras em $100$ lançamentos de moeda mapeia $2^{100}$ sequências em $\{0, \ldots, 100\}$). Uma variável aleatória *discreta* atribui massa de probabilidade $P(X = v)$ a cada valor $v$ (sua *distribuição* $P(X)$). Uma variável aleatória *contínua* (como a altura exata de uma pessoa) é descrita, em vez disso, por uma *densidade de probabilidade* $p(x)$ (:numref:`fig_prob_density`), na qual a probabilidade de cair em $[a, b]$ é a área sob a curva de densidade, $P(a \leq X \leq b) = \int_a^b p(x)\,dx$ (:numref:`sec_mdl-random_variables`).

<!--en:8b29ebbd-->
![Uma variável aleatória discreta concentra probabilidade em valores individuais (esquerda). Uma variável aleatória contínua possui uma densidade, e a probabilidade de um intervalo é a área sob a densidade (direita).](../img/probability-density.svg)

<!--en:44ed8621-->
### Distribuições Conjuntas, Marginais e Independentes

<!--en:e30c626d-->
A *distribuição conjunta* $P(X = x, Y = y)$ de duas variáveis aleatórias fornece a probabilidade de que $X = x$ e $Y = y$ ocorram simultaneamente. Por exemplo, para chuva ($X$) e levar guarda-chuva ($Y$) em um dia aleatório:

<!--en:460ae05a-->
| $P(X, Y)$ | com guarda-chuva | sem guarda-chuva |

<!--en:17ff837f-->
| chuva | 0.25 | 0.05 |

<!--en:a07cf1d6-->
| sem chuva | 0.10 | 0.60 |

<!--en:60710b96-->
Somar sobre uma variável recupera a *distribuição marginal* da outra (*marginalização*, :numref:`fig_prob_joint`):

<!--en:7dc9e814-->
portanto $P(\textrm{rain}) = 0.25 + 0.05 = 0.30$ e $P(\textrm{umbrella}) = 0.25 + 0.10 = 0.35$.

<!--en:fcbddb37-->
![Uma distribuição conjunta $P(X, Y)$ em forma de tabela. Somar uma linha ou uma coluna fornece uma distribuição marginal. Dividir uma linha pela soma de seus elementos fornece uma distribuição condicional, aqui $P(Y \mid X = x_2)$.](../img/probability-joint-grid.svg)

<!--en:66134e2b-->
Duas variáveis aleatórias $X$ e $Y$ são *independentes* ($X \perp Y$) se sua distribuição conjunta se fatora no produto de suas marginais:

<!--en:cd9362d1-->
Lançamentos sucessivos de moeda são independentes, ao passo que chuva e guarda-chuvas não são ($0.25 \neq 0.30 \cdot 0.35 = 0.105$).

<!--en:20d1800c-->
## Esperança e Variância

<!--en:42b5db2a-->
### Esperança

<!--en:9be8230c-->
A *esperança* (ou *média*) de uma variável aleatória discreta $X$ é sua média ponderada pelas probabilidades:

<!--en:8087d91f-->
e, para qualquer função $f$, $\mathbb{E}[f(X)] = \sum_x f(x)\,P(X = x)$. Para um investimento que retorna $0\times$ com probabilidade $0.5$, $2\times$ com probabilidade $0.4$ e $10\times$ com probabilidade $0.1$, $\mathbb{E}[X] = 0.5(0) + 0.4(2) + 0.1(10) = 1.8$. Para o indicador de um lançamento de moeda $X = \mathbf{1}(\textrm{heads}) \in \{0, 1\}$, $\mathbb{E}[X] = 1\cdot p + 0\cdot(1-p) = p$.

<!--en:e4c01879-->
A esperança é sempre *linear*: $\mathbb{E}[aX + bY] = a\,\mathbb{E}[X] + b\,\mathbb{E}[Y]$ vale quer $X$ e $Y$ sejam independentes ou não. Consequentemente, a frequência amostral $\hat{p} = \frac{1}{n}\sum_{i=1}^n X_i$ satisfaz $\mathbb{E}[\hat{p}] = \frac{1}{n}\sum_{i=1}^n \mathbb{E}[X_i] = p$, tornando $\hat{p}$ um estimador *não viesado* de $p$.

<!--en:95c6df73-->
### Variância e Somas de Variáveis Independentes

<!--en:3045b6ff-->
Para medir a dispersão em torno de $\mu = \mathbb{E}[X]$, a *variância* calcula a média dos desvios quadráticos, e o *desvio padrão* $\sigma = \sqrt{\textrm{Var}(X)}$ restaura as unidades originais:

<!--en:4e3a9569-->
Para nosso investimento, $\mathbb{E}[X^2] = 0.5(0) + 0.4(4) + 0.1(100) = 11.6$, logo $\textrm{Var}(X) = 11.6 - 1.8^2 = 8.36$ ($\sigma \approx 2.9$). Para um único indicador de lançamento de moeda $X \in \{0, 1\}$, $X^2 = X$, logo $\textrm{Var}(X) = p - p^2 = p(1 - p)$, que atinge seu máximo $1/4$ em $p = 0.5$. Ao estimar a variância a partir de $n$ observações em torno de sua média amostral, como na :numref:`sec_pandas`, dividir por $n - 1$ (*correção de Bessel*) compensa o leve viés para baixo de dividir por $n$.

<!--en:d769985f-->
Para uma soma de duas variáveis aleatórias, expandir $\mathbb{E}[(X - \mu_X + Y - \mu_Y)^2]$ fornece

<!--en:dcb17034-->
em que a *covariância* $\textrm{Cov}(X, Y)$ e a *correlação* adimensional $\rho = \textrm{Cov}(X, Y)/(\sigma_X\sigma_Y) \in [-1, 1]$ medem a covariação linear (:numref:`fig_prob_covariance`). Mais geralmente, para um vetor aleatório $\mathbf{x} \in \mathbb{R}^d$ com média $\boldsymbol{\mu} = \mathbb{E}[\mathbf{x}]$, reunir todas as covariâncias par a par $\Sigma_{ij} = \textrm{Cov}(x_i, x_j)$ forma a *matriz de covariância* simétrica $d \times d$ $\boldsymbol{\Sigma} = \mathbb{E}[(\mathbf{x}-\boldsymbol{\mu})(\mathbf{x}-\boldsymbol{\mu})^\top]$, e qualquer combinação linear $\mathbf{v}^\top\mathbf{x}$ tem variância $\textrm{Var}(\mathbf{v}^\top\mathbf{x}) = \mathbf{v}^\top\boldsymbol{\Sigma}\mathbf{v}$.

<!--en:e9f8d942-->
![Amostras de três pares de variáveis aleatórias, com covariância positiva, próxima de zero e negativa.](../img/probability-covariance.svg)

<!--en:2d95b396-->
Quando $X$ e $Y$ são *independentes*, sua esperança se fatora de modo que $\textrm{Cov}(X, Y) = \mathbb{E}[X - \mu_X]\mathbb{E}[Y - \mu_Y] = 0$, e **as variâncias de variáveis independentes se somam**:

<!--en:0ef2ea53-->
Covariância nula, contudo, não implica independência: se $X$ assume $-1, 0, +1$ com igual probabilidade e $Y = X^2$, então $Y$ é completamente determinado por $X$, mas por simetria $\mathbb{E}[X] = 0$ e $\mathbb{E}[XY] = \mathbb{E}[X^3] = 0$, resultando em $\textrm{Cov}(X, Y) = 0$.

<!--en:7ea660aa-->
## Erro de Estimação

<!--en:c38a5ba5-->
### O Erro Padrão de uma Frequência

<!--en:b9f8257e-->
Como cada um dos $n$ lançamentos independentes de moeda possui variância $p(1 - p)$, sua soma possui variância $np(1 - p)$, e dividir por $n$ reescala a variância por $1/n^2$:

<!--en:1c8b4ca0-->
Extrair a raiz quadrada fornece o *erro padrão* de $\hat{p}$: $\sqrt{p(1-p)/n}$, que para uma moeda honesta ($p = 0.5$) vale $0.5/\sqrt{n}$ ($0.05$ em $n = 100$; $0.005$ em $n = 10{,}000$). Por causa da taxa $1/\sqrt{n}$, reduzir o erro pela metade exige $4\times$ mais dados. Mais geralmente, a média de quaisquer $n$ sorteios independentes com variância $\sigma^2$ possui erro padrão $\sigma/\sqrt{n}$. Simular $1000$ repetições para cada $n \in \{10, 100, 1000, 10000\}$ confirma a reta $0.5/\sqrt{n}$ de inclinação $-1/2$:

<!--en:566725a3-->
### Testando Viés e Incerteza

<!--en:59563b5e-->
Podemos agora responder à nossa questão sobre a moeda. Em $100$ lançamentos, $\hat{p} = 0.56$ está a $0.06 / 0.05 = 1.2$ erros padrão de $0.5$; em $10{,}000$ lançamentos, a mesma frequência $\hat{p} = 0.56$ ($5{,}600$ caras) está a $0.06 / 0.005 = 12$ erros padrão de distância. Simular $1000$ experimentos com moeda honesta mostra com que frequência uma moeda honesta se afasta pelo menos tanto assim (estimando o *valor-p*):

<!--en:b72daa07-->
Cerca de um quarto das execuções honestas de 100 lançamentos desvia-se em $6$ ou mais caras, de modo que $56/100$ não constitui evidência de viés, ao passo que zero em $1000$ execuções honestas de 10 000 lançamentos chega sequer perto de $5{,}600$. Dois teoremas gerais quantificam essas probabilidades de cauda: a *desigualdade de Chebyshev* (:numref:`sec_mdl-random_variables`) garante $P(|X - \mu| \geq k\sigma) \leq 1/k^2$ para qualquer distribuição com variância finita, enquanto o *teorema central do limite* (:numref:`sec_mdl-distributions`) mostra que médias de sorteios independentes se aproximam de uma curva gaussiana em forma de sino, caindo dentro de $2$ erros padrão em cerca de $95\%$ das vezes. A mesma aritmética governa a avaliação de modelos: um classificador com acurácia verdadeira $0.9$ tem erro padrão $\sqrt{0.9 \cdot 0.1 / 256} \approx 0.019$ em um único minilote de $256$ imagens (portanto oscilações de $\pm 2\%$ são ruído comum), contra $0.003$ em um conjunto de teste de $10{,}000$ imagens.

<!--en:c1f39df0-->
Observe por fim que coletar mais dados encolhe a *incerteza epistêmica* (a incerteza sobre o parâmetro $p$ do modelo, que decai como $1/\sqrt{n}$), mas jamais reduz a *incerteza aleatória* (a aleatoriedade intrínseca 50/50 do próximo lançamento em si, ou uma imagem inerentemente ambígua) :cite:`Der-Kiureghian.Ditlevsen.2009`.

<!--en:86264e99-->
## Probabilidade Condicional

<!--en:ae4c0a7d-->
### Condicionamento, Teorema de Bayes e Independência Condicional

<!--en:c52bf91f-->
Restringir a atenção aos resultados nos quais $X = x$ ($P(X = x) > 0$) e renormalizar define a *probabilidade condicional* de $Y = y$ dado $X = x$:

<!--en:cc8bde37-->
Em nossa tabela meteorológica, condicionar à ocorrência de chuva reescala a linha da chuva $(0.25, 0.05)$ por $0.30$, fornecendo $P(\textrm{umbrella} \mid \textrm{rain}) = 0.25/0.30 \approx 0.83$ (contra $0.35$ incondicionalmente). Escrever a probabilidade conjunta nas duas ordens, $P(X, Y) = P(Y \mid X)P(X) = P(X \mid Y)P(Y)$, e dividir por $P(Y) = \sum_x P(Y \mid X = x)P(X = x)$ produz o *teorema de Bayes* :cite:`Bayes.1763`:

<!--en:4234dfe3-->
Para uma hipótese $H$ e dados observados $D$, o teorema de Bayes atualiza a probabilidade a priori $P(H)$ por meio da *verossimilhança* $P(D \mid H)$ e da evidência $P(D)$ para produzir a probabilidade a posteriori $P(H \mid D) \propto P(D \mid H)P(H)$.

<!--en:1382fa82-->
Duas variáveis $X$ e $Y$ são *condicionalmente independentes* dado $Z$ ($X \perp Y \mid Z$) se $P(X, Y \mid Z) = P(X \mid Z)P(Y \mid Z)$. Condicionar pode tanto remover quanto introduzir dependência (:numref:`fig_prob_explaining_away`): observar uma *causa comum* $Z$ (como a idade de uma criança) remove a correlação entre o número do calçado e o nível de leitura, e observar o estado presente $Y$ em uma *cadeia de Markov* $X \to Y \to Z$ torna independentes o passado $X$ e o futuro $Z$; inversamente, condicionar a um *efeito comum* $Z$ (*explicação alternativa*) acopla duas causas independentes, como quando saber que um paciente hospitalizado tem uma fratura óssea reduz a probabilidade de que ele tenha sido internado por câncer de pulmão.

<!--en:f6a16d94-->
![O condicionamento altera a dependência. Uma causa comum $Z$ torna $X$ e $Y$ dependentes, e observar $Z$ remove essa dependência. Em uma cadeia, $X$ e $Z$ são independentes dado $Y$. Um efeito comum $Z$ torna dependentes suas causas independentes assim que $Z$ é observado.](../img/probability-explaining-away.svg)

<!--en:02da8c89-->
### Exemplo: Testes Diagnósticos

<!--en:b1037728-->
Suponha que um paciente realize um teste de triagem para HIV $D_1 \in \{0, 1\}$ com estado verdadeiro de HIV $H \in \{0, 1\}$. O teste possui sensibilidade de $100\%$ e taxa de falso positivo de $1\%$:

<!--en:f9874071-->
| $P(D_1 \mid H)$ | $H=1$ (HIV) | $H=0$ (saudável) |

<!--en:97ba14ac-->
| teste positivo, $D_1 = 1$ | 1.00 | 0.01 |

<!--en:a2f58449-->
| teste negativo, $D_1 = 0$ | 0.00 | 0.99 |

<!--en:44608e23-->
Se a prevalência na população é $P(H = 1) = 0.0015$ ($P(H = 0) = 0.9985$) e o paciente testa positivo ($D_1 = 1$), marginalizar fornece $P(D_1 = 1) = 0.01(0.9985) + 1(0.0015) = 0.011485$, e o teorema de Bayes resulta em

<!--en:d4bea9ed-->
Em $10{,}000$ pessoas (:numref:`fig_prob_natural_freq`), todas as $15$ pessoas infectadas testam positivo, mas o mesmo ocorre com $1\%$ das $9{,}985$ pessoas saudáveis ($\approx 100$ alarmes falsos), deixando apenas $15 / 115 \approx 13\%$ dos testes positivos verdadeiramente infectados.

<!--en:bb6b676b-->
![O teste de HIV aplicado a 10 000 pessoas. As 15 pessoas infectadas testam positivo, assim como cerca de 100 das 9985 pessoas saudáveis, de modo que apenas 15 de cerca de 115 resultados positivos estão corretos.](../img/probability-natural-frequencies.svg)

<!--en:d4a11661-->
Suponha agora que um segundo exame de confirmação $D_2$ (com $P(D_2 = 1 \mid H = 1) = 0.98$ e taxa de falso positivo $P(D_2 = 1 \mid H = 0) = 0.03$) também dê positivo. Supondo que $D_1$ e $D_2$ sejam condicionalmente independentes dado $H$, a taxa conjunta de falso positivo cai para $0.01 \cdot 0.03 = 0.0003$ enquanto a sensibilidade vale $1 \cdot 0.98 = 0.98$. A marginalização fornece $P(D_1 = 1, D_2 = 1) = 0.0003(0.9985) + 0.98(0.0015) = 0.00176955$, e o teorema de Bayes eleva a probabilidade a posteriori de infecção (:numref:`fig_prob_update`) para

<!--en:c1784fa1-->
Simular dois milhões de pacientes virtuais produz uma fração empírica em torno de $0.82\text{--}0.83$, dentro de dois erros padrão de $\pm 0.006$ ($\sqrt{0.83 \cdot 0.17 / 3500}$) em relação ao valor exato $0.8307$ nos $\approx 3{,}500$ pacientes duplo-positivos:

<!--en:d7015574-->
![A probabilidade de que o paciente tenha HIV: a priori, após um teste positivo e após dois testes positivos condicionalmente independentes.](../img/probability-bayes-update.svg)

<!--en:30ac03ff-->
## Resumo

<!--en:50d0cf2b-->
A probabilidade raciocina para a frente, de um modelo até a plausibilidade dos resultados, ao passo que a estatística raciocina de trás para a frente, dos dados observados até as propriedades do processo subjacente. Construídas sobre os três axiomas de Kolmogorov, as distribuições conjuntas $P(X, Y)$ marginalizam-se somando sobre variáveis e fatoram-se como $P(X)P(Y)$ quando as variáveis são independentes. A esperança $\mathbb{E}[X]$ é sempre linear, enquanto a variância $\textrm{Var}(X) = \mathbb{E}[(X-\mu)^2]$ soma-se entre variáveis independentes, dando à média de $n$ sorteios independentes o erro padrão $\sigma/\sqrt{n}$: medir desvios em erros padrão mostra por que $56/100$ caras ($1.2$ erros padrão) é mero acaso rotineiro ao passo que $5{,}600/10{,}000$ ($12$ erros padrão) é decisivo, e por que coletar mais dados reduz a incerteza *epistêmica* como $1/\sqrt{n}$ deixando inalterada a incerteza *aleatória*. Por fim, o teorema de Bayes $P(H \mid D) = P(D \mid H)P(H)/P(D)$ atualiza crenças a priori à luz das evidências, explicando por que um único teste positivo para uma condição rara (prevalência de $0.15\%$, falso positivo de $1\%$) produz probabilidade a posteriori de apenas $13.1\%$ até que um segundo teste condicionalmente independente a eleve para $83.1\%$.

<!--en:2294243a-->
## Exercícios

<!--en:1d2fb6a6-->
1. **Retorno e risco de uma carteira.** Suponha que você administre uma carteira de $n$ ações cujos retornos $\mathbf{s} \in \mathbb{R}^n$ sejam aleatórios com média $\boldsymbol{\mu} = \mathbb{E}[\mathbf{s}]$ e matriz de covariância $\boldsymbol{\Sigma}$. Você investe uma fração $\alpha_i \geq 0$ de seu capital na ação $i$, com $\sum_i \alpha_i = 1$.
    1. Calcule o retorno esperado e a variância do retorno da carteira $\boldsymbol{\alpha}$.
    1. Suponha que cada ação tenha variância $\sigma^2$ e que todo par de ações distintas tenha correlação $\rho \geq 0$. Calcule a variância da carteira igualmente ponderada $\alpha_i = 1/n$ e seu limite quando $n \to \infty$. Compare o caso $\rho = 0$ com a :eqref:`eq_prob_var_phat`.
    1. (Opcional.) Formule um problema de otimização que maximize o retorno esperado restringindo a variância a um limite superior. Esse é o problema da [Markowitz portfolio](https://en.wikipedia.org/wiki/Markowitz_model) :cite:`Markowitz.1952`. Métodos para problemas com restrições desse tipo são desenvolvidos na :numref:`sec_mdl-constrained-optimization-duality`.

<!--en:e424b986-->
1. [code] **Chebyshev para o estimador de lançamentos de moeda.** A :eqref:`eq_prob_var_phat` fornece a variância da frequência $\hat{p}$ de caras após $n$ lançamentos.
    1. Para uma moeda honesta e $n = 100$, use a desigualdade de Chebyshev para limitar superiormente $P(|\hat{p} - p| \geq 0.1)$.
    1. Estime a mesma probabilidade simulando 10 000 repetições de 100 lançamentos, compare o valor obtido com a cota e explique a diferença.
    1. Determine quantos lançamentos a desigualdade de Chebyshev exige para garantir $P(|\hat{p} - p| \geq 0.01) \leq 0.05$ em uma moeda honesta, e compare com o valor de $n$ no qual o próprio erro padrão $\sqrt{p(1-p)/n}$ é igual a $0.01$.

<!--en:822f8189-->
1. **Comparando dois classificadores.** ● Dois classificadores são avaliados no mesmo conjunto de teste de $n = 10{,}000$ imagens. O classificador A rotula corretamente 9050 imagens e o classificador B rotula corretamente 9000. Trate as imagens de teste como sorteios independentes.
    1. Calcule o erro padrão de cada acurácia.
    1. Suponha que as duas acurácias sejam independentes e calcule o erro padrão de sua diferença. A diferença de $0.005$ é grande em comparação com o ruído?
    1. As duas acurácias são medidas sobre as mesmas imagens, portanto não são independentes. Suponha que os classificadores discordem em 300 imagens, estando A correto em 175 delas e B em 125. Para a imagem $i$, defina $Z_i = 1$ se apenas A acertar, $Z_i = -1$ se apenas B acertar e $Z_i = 0$ caso contrário, de modo que a diferença de acurácia seja a média dos $Z_i$. Calcule o erro padrão dessa média e compare-o com sua resposta ao item anterior.
    1. Use $\textrm{Var}(X - Y) = \textrm{Var}(X) + \textrm{Var}(Y) - 2\,\textrm{Cov}(X, Y)$ para explicar a diferença. Qual é o sinal da covariância entre o acerto dos dois classificadores em uma mesma imagem, e por quê?

<!--en:8c8c6158-->
1. **Fatorando uma cadeia.** Sejam $X$, $Y$ e $Z$ variáveis aleatórias tais que $Z$ seja condicionalmente independente de $X$ dado $Y$, como na cadeia da :numref:`fig_prob_explaining_away`.
    1. Escreva a probabilidade conjunta $P(X, Y, Z)$ como um produto de fatores envolvendo no máximo duas das variáveis cada um.
    1. Generalize para uma sequência $X_1, \ldots, X_T$ na qual cada $X_t$ depende das variáveis anteriores apenas por meio de $X_{t-1}$. Quantos números especificam a distribuição conjunta se cada $X_t$ assume $k$ valores, em comparação com uma distribuição conjunta arbitrária de $T$ tais variáveis?

<!--en:3d5abd85-->
1. **Condicionando a um efeito comum.** Lance duas moedas honestas independentes e sejam $X, Y \in \{0, 1\}$ os indicadores de cara em cada uma. Seja $Z = \max(X, Y)$ o indicador de que pelo menos uma moeda deu cara. Calcule $P(X = 1)$, $P(X = 1 \mid Z = 1)$ e $P(X = 1 \mid Z = 1, Y = 1)$. Use esses valores para decidir se $X$ e $Y$ são condicionalmente independentes dado $Z = 1$, e relacione a mudança do segundo valor para o terceiro à :numref:`fig_prob_explaining_away`.

<!--en:1f0dc65d-->
1. **Um segundo teste correlacionado.** ● Revisite a :numref:`subsec_probability_hiv_app` com dois novos testes cujos resultados são condicionalmente independentes para pacientes com HIV, mas não para pacientes saudáveis. Cada teste isoladamente possui taxa de falso positivo de 10% e taxa de falso negativo de 1%:

   $$P(D_i = 1 \mid H = 0) = 0.1, \quad P(D_i = 0 \mid H = 1) = 0.01 \quad \textrm{for } i = 1, 2.$$

   Para $H = 1$, a distribuição conjunta se fatora como $P(D_1, D_2 \mid H = 1) = P(D_1 \mid H = 1)\, P(D_2 \mid H = 1)$. Para $H = 0$, os resultados são acoplados por $P(D_1 = D_2 = 1 \mid H = 0) = 0.02$. A probabilidade base continua sendo $P(H = 1) = 0.0015$, como antes.
    1. Monte a tabela de probabilidade conjunta de $D_1$ e $D_2$ dado $H = 0$.
    1. Deduza a probabilidade de que o paciente tenha HIV após o primeiro teste dar positivo, antes de o segundo teste ser realizado.
    1. Deduza a probabilidade de que o paciente tenha HIV após ambos os testes darem positivo.
    1. Repita o cálculo anterior para testes que também sejam condicionalmente independentes dado $H = 0$, e explique por que as duas probabilidades a posteriori diferem.

<!--en:153ec9f7-->
1. **As estatísticas de um advogado de defesa.** Um suspeito tinha histórico documentado de agredir sua esposa, agora assassinada. Seu advogado argumenta que, estatisticamente, apenas um em mil agressores de esposas chega a assassinar a esposa, de modo que o histórico de agressão constitui evidência fraca e o júri deveria absolvê-lo. Escreva $M$ para “o suspeito assassinou sua esposa”, $K$ para “sua esposa foi morta” e $B$ para “ele tinha histórico de agredi-la”.
    1. Expresse a estatística de um em mil citada pelo advogado e a probabilidade a posteriori de culpa nesses termos, e identifique qual probabilidade o advogado confundiu com qual.
    1. Suponha que, no intervalo de tempo ao qual a estatística do advogado se refere, uma esposa agredida seja assassinada por outra pessoa que não o marido com probabilidade $10^{-5}$. Calcule a probabilidade a posteriori de culpa e compare-a com o número apresentado pelo advogado.

    *Adaptado de MIT 18.05, [problem set 7](https://ocw.mit.edu/courses/18-05-introduction-to-probability-and-statistics-spring-2022/mit18_05_s22_pset07_sol.pdf), Problema 4.*

<!--en:28f298cb-->
[Discussões](https://d2l.discourse.group/t/36)

<!--en:f725f385-->
[Discussões](https://d2l.discourse.group/t/37)

<!--en:52633beb-->
[Discussões](https://d2l.discourse.group/t/198)

<!--en:11272efa-->
[Discussões](https://d2l.discourse.group/t/17971)

<!--en:f5de5028-->
Probabilidade e Estatística: Raciocinando sob Incerteza no Aprendizado de Máquina<br>**incerteza aleatória vs. epistêmica · distribuições e condicionamento · teorema de Bayes · esperança e covariância · barras de erro $\sigma/\sqrt{n}$**

<!--en:27d2cbe9-->
::: {.slide title="Por Que Probabilidade e Estatística São a Linguagem do Aprendizado de Máquina"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:92c3aaaf-->
- **Previsões calibradas e perdas:** saídas softmax $P(Y \mid \mathbf{x})$ quantificam risco preditivo; a entropia cruzada e o MSE emergem diretamente da máxima verossimilhança $P(\mathcal{D} \mid \mathbf{w})$.

<!--en:25686f2a-->
- **Treinamento e avaliação de Monte Carlo:** o SGD em minilote estima $\nabla \mathbb{E}[\ell]$ a partir de $B = 256$ exemplos, enquanto erros padrão $\sigma/\sqrt{n}$ separam ganhos reais do ruído no conjunto de teste.

<!--en:6eefb9d8-->
- **Dualidade direta vs. inversa:** a probabilidade prevê dados a partir de $\boldsymbol{\theta}$ conhecido; a estatística infere $\hat{\boldsymbol{\theta}}$ e barras de erro a partir dos dados $\mathcal{D}$.

<!--en:9e26fdc0-->
::: {.slide title="Duas Fontes de Incerteza: Aleatória vs. Epistêmica"}

<!--en:c5327de9-->
[Taxonomia da Incerteza]{.kicker}

<!--en:724ae8fe-->
- **Incerteza dos dados (aleatória) — *irredutível*:** aleatoriedade ou ambiguidade intrínseca à própria observação.
  - Mesmo sabendo que uma moeda é honesta ($p = 0.5$), o próximo lançamento continua sendo 50/50.
  - Uma imagem borrada $28 \times 28$ do Fashion-MNIST na qual humanos se dividem em 60/40 entre *pulôver* e *casaco* permanece ambígua por mais imagens de treinamento que coletemos.

<!--en:f43613bf-->
- **Incerteza do modelo (epistêmica) — *redutível*:** desconhecimento sobre os parâmetros verdadeiros ($p$ ou os pesos $\mathbf{w}$) devido ao tamanho finito da amostra $n$.
  - Encolhe à taxa **$1/\sqrt{n}$** conforme coletamos mais dados.

<!--en:262cf78b-->
::: {.slide title="Amostragem e Frequências Empíricas"}

<!--en:80dfa118-->
[Dos Modelos aos Dados]{.kicker}

<!--en:c1c41b79-->
Extrair realizações de uma distribuição $P$ chama-se **amostragem**. Para $n$ lançamentos independentes de uma moeda honesta com $P = (0.5, 0.5)$, o vetor de contagens segue uma **distribuição multinomial**:

<!--en:5c4c0934-->
- Dividir as contagens observadas por $n$ fornece a **frequência** empírica $\hat{P}_n = \textrm{counts}/n$, um estimador da probabilidade verdadeira $P = (0.5, 0.5)$.

<!--en:ebc6bbfe-->
- Em um único ensaio de $100$ lançamentos, as contagens desviam-se rotineiramente de $(50, 50)$ por várias caras:

<!--en:b95b7f4e-->
- Ao longo de cinco experimentos independentes de $100$ lançamentos, $\hat{p}_n$ flutua visivelmente em torno de $0.50$ (ao passo que em $n = 10{,}000$ as flutuações estreitam-se dez vezes para $\approx \pm 0.005$):

<!--en:2419d8f6-->
::: {.slide title="A Lei dos Grandes Números: Convergência das Frequências Acumuladas"}

<!--en:6acdd8cf-->
[Consistência Assintótica]{.kicker}

<!--en:4853ed3d-->
- Acompanhar a frequência acumulada $\hat{p}_n = \frac{1}{n}\sum_{i=1}^n X_i$ após cada lançamento $n = 1, 2, \ldots, 10{,}000$ via `cumsum` ilustra a **lei dos grandes números**:
  $$\hat{p}_n = \frac{1}{n}\sum_{i=1}^n X_i \xrightarrow{n \to \infty} p = 0.5$$

<!--en:879ae180-->
- As oscilações iniciais em $n < 100$ são amplas, mas conforme $n \to 10{,}000$, a curva empírica estabiliza sobre $P(\textrm{heads}) = 0.5$.

<!--en:b6b320fb-->
**A peça que falta:** a lei dos grandes números garante convergência *no limite* quando $n \to \infty$, mas não informa **quão rápido** o erro de estimação encolhe para $n$ finito.

<!--en:7cbca09a-->
::: {.slide title="Quão Rápido Convergem as Estimativas Empíricas? O Envelope 1/√n"}

<!--en:f733ea99-->
[Taxa de Convergência]{.kicker}

<!--en:d3f26f29-->
- Simular $1{,}000$ experimentos em cada tamanho amostral $n \in \{10, 100, 1{,}000, 10{,}000\}$ revela uma reta de **inclinação $-1/2$** em escala log–log:
  $$\textrm{std}(\hat{p}_n) = \frac{0.5}{\sqrt{n}}$$

<!--en:b8a497c7-->
- **O custo quadrático da precisão:**
  - Reduzir o erro em **$2\times$** exige **$4\times$** mais exemplos de avaliação.
  - Reduzir o erro em **$10\times$** exige **$100\times$** mais exemplos ($n = 100 \to \pm 5\%$; $n = 10{,}000 \to \pm 0.5\%$).

<!--en:50db443f-->
- Para deduzir essa lei $1/\sqrt{n}$ a partir dos primeiros princípios, formalizamos eventos, variáveis aleatórias, esperança e variância.

<!--en:d5ba0483-->
::: {.slide title="Espaços Amostrais, Eventos e os Axiomas de Kolmogorov"}

<!--en:9fb9ca65-->
[Fundamentos da Probabilidade]{.kicker}

<!--en:3751a251-->
- Um experimento aleatório possui um **espaço amostral** $\mathcal{S}$ de todos os resultados possíveis; um **evento** é qualquer subconjunto $\mathcal{A} \subseteq \mathcal{S}$.

<!--en:4b83eaae-->
- **Os três axiomas de Kolmogorov** (1933):
  1. **Não negatividade:** $P(\mathcal{A}) \ge 0$ para todo $\mathcal{A} \subseteq \mathcal{S}$.
  2. **Normalização:** $P(\mathcal{S}) = 1$ (e $P(\emptyset) = 0$).
  3. **Aditividade:** para eventos mutuamente exclusivos ($\mathcal{A}_i \cap \mathcal{A}_j = \emptyset$), $P(\bigcup_i \mathcal{A}_i) = \sum_i P(\mathcal{A}_i)$.

<!--en:fc2c3744-->
- **Complementar ($P(\mathcal{A}^\complement) = 1 - P(\mathcal{A})$) e inclusão–exclusão:**
  $$P(\mathcal{A} \cup \mathcal{B}) = P(\mathcal{A}) + P(\mathcal{B}) - P(\mathcal{A} \cap \mathcal{B})$$

<!--en:a7d6022d-->
*Lançamento de dado ($\mathcal{S} = \{1,\ldots,6\}$):* para $\mathcal{A} = \{2, 4, 6\}$ (par) e $\mathcal{B} = \{5, 6\}$ ($\ge 5$), $\mathcal{A} \cap \mathcal{B} = \{6\}$, logo $P(\mathcal{A} \cup \mathcal{B}) = \frac{3}{6} + \frac{2}{6} - \frac{1}{6} = \frac{2}{3}$.

<!--en:06c4d216-->
::: {.slide title="Variáveis Aleatórias Discretas vs. Contínuas"}

<!--en:300af185-->
[Variáveis Aleatórias e Distribuições]{.kicker}

<!--en:f4780548-->
- Uma **variável aleatória** $X: \mathcal{S} \to \mathbb{R}$ associa resultados a números (por exemplo, levando $2^{100}$ sequências de lançamentos em $\{0, \ldots, 100\}$ caras).

<!--en:9d9819b7-->
- **Discreta (função massa de probabilidade):** atribui massa $P(X = v) \ge 0$ a valores individuais com $\sum_v P(X = v) = 1$ (por exemplo, softmax sobre classes ou tokens do vocabulário).

<!--en:8f3cbe73-->
- **Contínua (função densidade de probabilidade):** descrita por uma densidade $p(x) \ge 0$ na qual a probabilidade é a **área sob a curva**:
  $$P(a \le X \le b) = \int_a^b p(x)\,dx, \quad \int_{-\infty}^{\infty} p(x)\,dx = 1$$
  Nota: $p(x)$ pode exceder $1$, enquanto $P(X = x) = 0$ em qualquer ponto isolado.

<!--en:8ffd3b4f-->
::: {.slide title="Probabilidade Conjunta, Marginal e Condicional"}

<!--en:ab69b515-->
[Regra da Soma e Regra do Produto]{.kicker}

<!--en:8b275ef2-->
- **Distribuição conjunta $P(X = x, Y = y)$:** probabilidade de que $X = x$ e $Y = y$ ocorram juntos (uma tabela 2D cujos elementos somam $1$).

<!--en:50f56265-->
- **Regra da soma (marginalização):** soma variáveis incômodas ou latentes ao longo de um eixo (`sum(axis=1)`):
  $$P(X = x) = \sum_y P(X = x, Y = y)$$

<!--en:f8e831c3-->
- **Condicionamento e regra do produto (da cadeia):** restringe à linha $X = x$ e renormaliza por $P(X = x)$:
  $$P(Y \mid X) = \frac{P(X, Y)}{P(X)} \iff P(X, Y) = P(Y \mid X)\,P(X)$$
  Iterar a regra do produto fatora modelos de linguagem autorregressivos: $P(x_1, \ldots, x_T) = \prod_{t=1}^T P(x_t \mid x_{<t})$.

<!--en:1c01486f-->
::: {.slide title="Teorema de Bayes: Invertendo o Condicionamento"}

<!--en:8877c5c6-->
[Probabilidade Inversa]{.kicker}

<!--en:0434ccb2-->
- Escrever a distribuição conjunta nas duas ordens, $P(H, D) = P(D \mid H)P(H) = P(H \mid D)P(D)$, e dividir por $P(D)$ resulta no **teorema de Bayes**:
  $$P(H \mid D) = \frac{P(D \mid H)\,P(H)}{P(D)} = \frac{\textrm{likelihood} \times \textrm{prior}}{\textrm{evidence}}$$
  em que $P(D) = \sum_h P(D \mid H = h)\,P(H = h)$ normaliza a distribuição a posteriori sobre todas as hipóteses.

<!--en:08f5a2e4-->
- **Modelo direto $\to$ inferência inversa:** modelos generativos especificam como causas ocultas ou rótulos $H$ produzem características observadas ou resultados de exames $D$ ($P(D \mid H)$); o teorema de Bayes inverte essa relação para inferir $P(H \mid D)$.

<!--en:8ec28ab9-->
::: {.slide title="Dependência, Independência e ‘Explicação Alternativa’"}

<!--en:0f393ff5-->
[Estrutura Gráfica e Condicionamento]{.kicker}

<!--en:ad9bbd54-->
- **Independência marginal ($X \perp Y$):** $P(X, Y) = P(X)P(Y)$.

<!--en:1df2d13d-->
- **Independência condicional ($X \perp Y \mid Z$):** $P(X, Y \mid Z) = P(X \mid Z)P(Y \mid Z)$. Condicionar pode *destruir* ou *criar* dependência:
  1. **Causa comum ($X \leftarrow Z \to Y$):** dependentes marginalmente, mas independentes assim que a causa comum $Z$ é observada.
  2. **Cadeia de Markov ($X \to Y \to Z$):** passado $X \perp$ futuro $Z$ dado o presente $Y$.
  3. **Efeito comum ($X \to Z \leftarrow Y$, *explicação alternativa*):** causas independentes (chuva $\perp$ irrigador) tornam-se **negativamente dependentes** assim que o efeito comum $Z = 1$ (grama molhada) é observado.

<!--en:9f73dcd8-->
::: {.slide title="Esperança: Centro de Massa e Estimadores Não Viesados"}

<!--en:45e66ad7-->
[Primeiro Momento]{.kicker}

<!--en:02e2ca85-->
- A **esperança** (média $\mu = \mathbb{E}[X]$) é o centro de massa ponderado pelas probabilidades:
  $$\mathbb{E}[X] = \sum_x x\,P(X = x), \qquad \mathbb{E}[f(X)] = \sum_x f(x)\,P(X = x)$$

<!--en:c42211d9-->
- *Exemplos:* retorno do investimento $0.5(0) + 0.4(2) + 0.1(10) = 1.8$; indicador de Bernoulli $X \in \{0, 1\}$ tem $\mathbb{E}[X] = p$.

<!--en:b5510b37-->
- **Linearidade da esperança (vale sempre, mesmo que $X, Y$ sejam dependentes):**
  $$\mathbb{E}[aX + bY] = a\,\mathbb{E}[X] + b\,\mathbb{E}[Y]$$
  Logo $\mathbb{E}[\hat{p}_n] = \frac{1}{n}\sum_{i=1}^n \mathbb{E}[X_i] = p$: frequências amostrais e gradientes do SGD em minilote são estimadores **não viesados**.

<!--en:c3c77644-->
::: {.slide title="Variância e Desvio Padrão: Medindo Dispersão"}

<!--en:8269df49-->
[Segundo Momento Central]{.kicker}

<!--en:65d4ecb1-->
- A **variância** mede o desvio quadrático esperado em torno de $\mu = \mathbb{E}[X]$; o **desvio padrão** $\sigma = \sqrt{\mathrm{Var}(X)}$ restaura as unidades originais de $X$:
  $$\mathrm{Var}(X) = \mathbb{E}\!\left[(X - \mu)^2\right] = \mathbb{E}[X^2] - (\mathbb{E}[X])^2$$

<!--en:f5e046ac-->
- **Invariância por translação e escalonamento quadrático:** $\mathrm{Var}(aX + b) = a^2\,\mathrm{Var}(X)$.

<!--en:cda4da9c-->
- *Retorno do investimento:* $\mathbb{E}[X^2] = 0.5(0) + 0.4(4) + 0.1(100) = 11.6$, logo $\mathrm{Var}(X) = 11.6 - 1.8^2 = 8.36$ ($\sigma \approx 2.9$).

<!--en:aec83d02-->
- *Indicador de Bernoulli $X \in \{0, 1\}$:* como $X^2 = X$, $\mathrm{Var}(X) = p - p^2 = p(1 - p) \le \frac{1}{4}$ (maximizada em $p = 0.5$).

<!--en:7e8bdda9-->
::: {.slide title="Covariância, Correlação e a Variância de uma Média"}

<!--en:15c0aab1-->
[Covariação e Escalonamento 1/√n]{.kicker}

<!--en:0341ff07-->
- **Covariância e correlação** ($\rho = \frac{\mathrm{Cov}(X, Y)}{\sigma_X \sigma_Y} \in [-1, 1]$) quantificam a covariação linear:
  $$\mathrm{Cov}(X, Y) = \mathbb{E}\!\left[(X - \mu_X)(Y - \mu_Y)\right]$$

<!--en:ecb28b4e-->
- **Variância de uma soma:** expandir $\mathbb{E}[(X - \mu_X + Y - \mu_Y)^2]$ fornece
  $$\mathrm{Var}(X + Y) = \mathrm{Var}(X) + \mathrm{Var}(Y) + 2\,\mathrm{Cov}(X, Y)$$

<!--en:533580da-->
- **Por que tirar a média divide a variância por $n$:** para $n$ sorteios independentes ($\mathrm{Cov} = 0$), as variâncias se somam ($\mathrm{Var}(\sum_{i=1}^n X_i) = n\sigma^2$), e dividir por $n$ reescala a variância por $1/n^2$:
  $$\mathrm{Var}(\bar{X}_n) = \frac{\sigma^2}{n} \implies \mathrm{SE}(\bar{X}_n) = \frac{\sigma}{\sqrt{n}}$$

<!--en:1865614f-->
::: {.slide title="Desigualdade de Chebyshev, Teorema Central do Limite e Teste de Viés"}

<!--en:0812d2b4-->
[Significância Estatística]{.kicker}

<!--en:08c4e4c4-->
- Para uma moeda honesta ($p = 0.5$), $\mathrm{SE}(\hat{p}_n) = \sqrt{p(1-p)/n} = 0.5/\sqrt{n}$. Comparando $\hat{p} = 0.56$ em dois tamanhos de amostra:
  - **$56/100$ lançamentos ($\mathrm{SE} = 0.05$):** o desvio $0.06$ vale **$1.2\,\mathrm{SE}$** ($p\text{-value} \approx 0.27$, flutuação rotineira do acaso).
  - **$5{,}600/10{,}000$ lançamentos ($\mathrm{SE} = 0.005$):** o desvio $0.06$ vale **$12\,\mathrm{SE}$** ($p\text{-value} \approx 0$, evidência decisiva de viés).

<!--en:7b048ff4-->
- **Desigualdade de Chebyshev (qualquer distribuição):** $P(|X - \mu| \ge k\sigma) \le 1/k^2$ (em $k=2$, cauda $\le 25\%$).

<!--en:a8c62a3f-->
- **Teorema Central do Limite (caudas gaussianas para médias):** $\bar{X}_n$ cai em $\pm 1\sigma / \pm 2\sigma / \pm 3\sigma$ com probabilidade **$68\% / 95\% / 99.7\%$** (IC de $95\%$: $\hat{p} \pm 1.96\,\mathrm{SE}$).

<!--en:cb8f37b3-->
::: {.slide title="Avaliando Classificadores: Ruído de Minilote vs. Comparações Pareadas"}

<!--en:31e88643-->
[Avaliação em ML e Barras de Erro]{.kicker}

<!--en:958e0905-->
Cada previsão de teste é de Bernoulli com $\mathrm{SE}(\hat{p}_n) = \sqrt{p(1-p)/n}$:

<!--en:bd98f10b-->
- **Minilote ($n = 256$) vs. conjunto de teste ($n = 10{,}000$) em $p = 0.90$:** no minilote $\mathrm{SE} \approx \mathbf{1.9\%}$ (uma queda de $3\%$ é ruído normal), ao passo que no conjunto de teste $\mathrm{SE} = \mathbf{0.30\%}$.

<!--en:365f0b25-->
- **Por que a avaliação pareada no *mesmo* conjunto de teste vence:** em $10{,}000$ imagens compartilhadas, $9{,}700$ concordâncias se cancelam ($\mathrm{Cov} > 0$), reduzindo $\mathrm{SE}(\hat{p}_A - \hat{p}_B)$ de $0.42\%$ para **$\mathbf{0.17\%}$** (ganho de $+0.5\%$ $= 2.9\,\mathrm{SE}$).

<!--en:247dd6d0-->
::: {.slide title="Exemplo Resolvido: Negligência da Taxa Base em Triagem Médica e de Anomalias"}

<!--en:c1a9134c-->
[Teorema de Bayes na Prática]{.kicker}

<!--en:c56e8af6-->
- Um teste diagnóstico $D_1 \in \{0, 1\}$ para o estado de HIV $H \in \{0, 1\}$ possui **$100\%$ de sensibilidade** ($P(D_1{=}1 \mid H{=}1) = 1.00$) e **$99\%$ de especificidade** ($P(D_1{=}1 \mid H{=}0) = 0.01$), com prevalência $P(H{=}1) = 0.0015$.

<!--en:63dd198d-->
- Pela regra da soma, $P(D_1{=}1) = 1.00(0.0015) + 0.01(0.9985)$ $= 0.011485$. O teorema de Bayes fornece:
  $$P(H{=}1 \mid D_1{=}1) = \frac{0.0015}{0.011485} = \mathbf{0.1306} \;(13.1\%)$$

<!--en:d89a9fc6-->
- **Por que tão baixa?** Em $10{,}000$ pessoas, todos os $15$ casos infectados testam positivo, mas $1\%$ das $9{,}985$ pessoas saudáveis gera **$\approx 100$ alarmes falsos** ($15 / 115 \approx 13.1\%$).

<!--en:9abbc32a-->
::: {.slide title="Atualização Bayesiana Sequencial e Evidências Correlacionadas"}

<!--en:0da9f409-->
[Triagem em Duas Etapas e Monte Carlo]{.kicker}

<!--en:8f39ef7a-->
- **Exame complementar $D_2$** (sensibilidade $0.98$, taxa de falso positivo $0.03$): sob independência condicional $D_1 \perp D_2 \mid H$, os falsos positivos conjuntos caem para $0.01 \times 0.03 = 0.0003$:
  $$P(H{=}1 \mid D_1{=}1, D_2{=}1) = \frac{0.00147}{0.00147 + 0.00030} = \mathbf{0.8307}$$

<!--en:1d50146a-->
- **Erros correlacionados:** se fatores bioquímicos compartilhados acoplarem os falsos positivos ($P(D_1{=}1, D_2{=}1 \mid H{=}0) > 0.0003$), os alarmes falsos se multiplicam e a probabilidade a posteriori despenca (por exemplo, para $32.9\%$ se a taxa conjunta de falso positivo subir dez vezes para $0.003$).

<!--en:84c48cec-->
::: {.slide title="Teste de Conceitos: Erros Padrão e Atualização Bayesiana"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:9268f8b6-->
Teste sua intuição em três problemas práticos de projeto em aprendizado de máquina:

<!--en:0c168fc2-->
1. **Dimensionando um conjunto de teste:** seu classificador tem acurácia $p \approx 0.90$. Quantos exemplos de teste $n$ são necessários para atingir um erro padrão $\mathrm{SE}(\hat{p}_n) = 0.005$ ($0.5\%$)? E quantos para $\mathrm{SE} = 0.0025$?

<!--en:015aa304-->
2. **Explicação alternativa:** duas moedas honestas independentes $X, Y \in \{0, 1\}$ são lançadas, e observamos $Z = \max(X, Y) = 1$ (pelo menos uma cara). Quanto vale $P(X = 1 \mid Z = 1)$, e como ela muda se observarmos em seguida $Y = 1$?

<!--en:b2c31618-->
3. **Deslocando a distribuição a priori:** se o primeiro teste de HIV ($100\%$ de sensibilidade, $1\%$ de falso positivo) for aplicado em uma clínica de alto risco na qual a prevalência é $P(H = 1) = 0.01$ ($1\%$) em vez de $0.15\%$, quanto vale $P(H = 1 \mid D_1 = 1)$?

<!--en:557b98b6-->
**Respostas:**

<!--en:dc4b901c-->
1. $\sqrt{0.9 \times 0.1 / n} = 0.005 \implies n = 0.09 / 0.000025 = \mathbf{3{,}600}$ imagens. Reduzir $\mathrm{SE}$ pela metade para $0.0025$ exige $4\times$ mais dados: **$\mathbf{14{,}400}$** imagens.

<!--en:555b5988-->
2. $P(X = 1 \mid Z = 1) = \mathbf{2/3}$ (entre $\{(1,0), (0,1), (1,1)\}$). Observar $Y = 1$ *explica alternativamente* $Z = 1$, reduzindo $P(X = 1 \mid Z = 1, Y = 1)$ de volta para **$\mathbf{1/2}$**.

<!--en:0b39d077-->
3. $P(H = 1 \mid D_1 = 1) = \frac{1.00 \times 0.01}{1.00(0.01) + 0.01(0.99)} = \frac{0.01}{0.0199} \approx \mathbf{50.3\%}$ (verdadeiros positivos e falsos positivos ficam agora em proporção $1{:}1$).

<!--en:97369ca1-->
::: {.slide title="Resumo: Ferramentas Probabilísticas e Seus Papéis no Aprendizado Profundo"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:0df08f04-->
| Conceito / regra | Forma matemática | Escalonamento / comportamento | Papel principal em aprendizado profundo |

<!--en:cbf6a3dc-->
| **Marginalização (regra da soma)** | $P(X) = \sum_y P(X, Y)$ | Colapsa um eixo (`sum(axis=...)`) | Média sobre variáveis latentes e comitês |

<!--en:2df3342e-->
| **Regra da cadeia (regra do produto)** | $P(X, Y) = P(Y \mid X)\,P(X)$ | Fatoração exata de qualquer conjunta $P(\mathbf{x})$ | LLMs autorregressivos $\prod_t P(x_t \mid x_{<t})$ |

<!--en:e5e74da6-->
| **Teorema de Bayes** | $P(H \mid D) = \frac{P(D \mid H)P(H)}{P(D)}$ | Posteriori $\propto$ verossimilhança $\times$ priori | Estimação MAP, triagem médica e de anomalias |

<!--en:d42c3d5d-->
| **Linearidade da esperança** | $\mathbb{E}[aX + bY] = a\mathbb{E}[X] + b\mathbb{E}[Y]$ | Vale mesmo quando $X, Y$ são dependentes | Estimativas não viesadas de gradiente no SGD em minilote |

<!--en:ccdf4e8f-->
| **Erro padrão de uma média** | $\mathrm{SE}(\bar{X}_n) = \sigma / \sqrt{n}$ | $4\times$ dados $\to \frac{1}{2}$ do erro; $100\times$ dados $\to \frac{1}{10}$ do erro | Dimensionamento de conjuntos de teste e comparações pareadas |

<!--en:47b5876e-->
| **Aleatória vs. epistêmica** | Ruído nos dados vs. ignorância sobre parâmetros | Aleatória: irredutível; epistêmica: $\propto 1/\sqrt{n}$ | Calibração de softmax vs. coleta ativa de dados |
