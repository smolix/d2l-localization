<!--en:65379d98-->
# Objetivos Relativísticos

<!--en:5ea410fa-->
Um crítico classificador padrão pontua cada amostra contra um limiar fixo em zero ($D(x') > 0$). Em muitos cenários, contudo, comparações aos pares são mais naturais do que pontuações absolutas — de modo semelhante aos modelos de preferência de Bradley–Terry (:numref:`sec_regularized`), que transformam a diferença de pontuação entre dois candidatos em uma probabilidade de vitória. :citet:`Jolicoeur-Martineau.2019` introduziu críticos de GAN *relativísticos* que recebem uma amostra real $x \sim p$ e uma amostra gerada $x' \sim q$ e preveem qual delas é real a partir da diferença de suas pontuações $D(x) - D(x')$.

<!--en:5045403a-->
Como a receita da R3GAN que construímos na :numref:`sec_gan_convergence` e usamos no restante do capítulo baseia-se nesse objetivo entre pares, analisamos aqui três questões:

<!--en:78595a6f-->
1. O crítico ótimo de ranqueamento aos pares ainda recupera a razão logarítmica de densidades $\lambda(x) = \log(p(x)/q(x))$?

<!--en:01ace11a-->
2. Qual divergência o objetivo entre pares mede no seu ótimo, e como ela se compara a $\mathrm{JS}(p, q)$?

<!--en:7537a329-->
3. Sob quais condições o ranqueamento aos pares elimina mínimos locais com perda de modas?

<!--en:f37648b9-->
## Pontuando Pares

<!--en:1d856b33-->
### O Crítico de Pareamento de Bradley–Terry

<!--en:40a9ff30-->
Dado um par independente $(x, x')$ com $x \sim p$ e $x' \sim q$, o objetivo de *pareamento relativístico* (RpGAN, :citet:`Jolicoeur-Martineau.2019,Jolicoeur-Martineau.2020`) modela a probabilidade de $x$ ser mais realista do que $x'$ via a verossimilhança de Bradley–Terry $\sigma(D(x) - D(x'))$ :cite:`Bradley.Terry.1952`:

<!--en:e2056be1-->
O crítico maximiza $\Phi(D)$ (minimiza $-\Phi(D)$). Em um minilote, `rpgan_loss_D` calcula a média de $-\log \sigma(D(x_i) - D(x'_i)) = \operatorname{softplus}(D(x'_i) - D(x_i))$ sobre pares alinhados $(x_i, x'_i)$, enquanto `rpgan_loss_G` implementa a perda não saturante do gerador trocando os argumentos:

<!--en:a71a9a67-->
### Invariância a Deslocamento e o Crítico Ótimo

<!--en:25861b39-->
Diferentemente de um classificador de amostra única cujo limiar zero é fixado pela perda logarítmica, um objetivo de ranqueamento aos pares depende apenas das diferenças $D(x) - D(x')$ (:numref:`fig_gan_pairing`). Somar qualquer constante $b$ a $D$ mantém $\Phi(D + b) = \Phi(D)$ inalterado. Consequentemente, o sinal de uma pontuação individual $D(x')$ é arbitrário; a métrica natural de acurácia passa a ser a acurácia de ranqueamento aos pares $P(D(x) > D(x'))$.

<!--en:e53f715e-->
![Limiarização por amostra única (esquerda) versus pontuação por diferença entre pares (direita). Deslocar todas as pontuações do crítico por uma constante $b$ altera a classificação de amostra única contra zero, mas deixa invariantes as diferenças entre pares $D(x) - D(x')$.](../img/mdl-gan-pairing.svg)

<!--en:2231494b-->
No objetivo de amostra única com perda logarítmica, a maximização de $V(D)$ desacoplava-se ponto a ponto em $x$. Na :eqref:`eq_gan_rp`, todos os pontos estão acoplados por meio das diferenças $D(x) - D(x')$, mas a concavidade ainda fornece um ótimo em forma fechada.

<!--en:2014a401-->
**Proposição.** *$\Phi(D)$ é côncavo em $D$ e, quando $p$ e $q$ compartilham o mesmo suporte, é maximizado por $D^\star(x) = \lambda(x) = \log(p(x)/q(x))$, de forma única a menos de uma constante aditiva.*

<!--en:e7405a75-->
**Demonstração.** Como $D \mapsto D(x) - D(x')$ é linear e $\log \sigma$ é estritamente côncava, $\Phi(D)$ é côncavo em $D$ e estritamente côncavo nas diferenças de pontuação. Tomando a derivada funcional de $\Phi(D)$ em relação a $D(t)$ (em que $t$ aparece tanto como a amostra real $x$ quanto como a amostra gerada $x'$) e usando $\tfrac{d}{du} \log \sigma(u) = \sigma(-u)$, obtemos:

<!--en:4714b0f3-->
Avaliando em $D = \lambda = \log \rho$ (em que $\rho = p/q$), temos $\sigma(\lambda(x') - \lambda(t)) = \rho(x')/(\rho(x') + \rho(t))$. Usando $q\rho = p$, ambos os termos na :eqref:`eq_gan_rp_stationarity` são iguais a $p(t) \int \frac{p(x)}{\rho(x) + \rho(t)}\,dx$, de modo que $\frac{\delta \Phi}{\delta D(t)} = 0$ em toda parte. Pela concavidade estrita de $\log \sigma$ nas diferenças de pontuação, $D^\star = \lambda + c$ é o único maximizador a menos de um deslocamento constante $c$. $\blacksquare$

<!--en:2239329d-->
## A Divergência de Pareamento

<!--en:4c5af20e-->
### Um Exemplo de Dois Estados

<!--en:0f51970b-->
Para ver como o valor ótimo de $\Phi(D)$ se relaciona com a divergência de Jensen–Shannon, considere um espaço de dois estados $\{0, 1\}$ com $p = (0.8, 0.2)$ e $q = (0.2, 0.8)$. Um par ordenado $(a_1, a_2)$ sorteado com a amostra real primeiro segue a distribuição produto $P(a_1, a_2) = p(a_1)q(a_2)$, ao passo que um par com a amostra real em segundo segue $Q(a_1, a_2) = q(a_1)p(a_2)$:

<!--en:6a711827-->
| par $(a_1, a_2)$ | $(0, 0)$ | $(1, 1)$ | $(0, 1)$ | $(1, 0)$ |

<!--en:88b04e94-->
| $P = p \otimes q$ (real primeiro) | 0.16 | 0.16 | 0.64 | 0.04 |

<!--en:5a42dbbb-->
| $Q = q \otimes p$ (real em segundo) | 0.16 | 0.16 | 0.04 | 0.64 |

<!--en:bbbc711f-->
Pares empatados $(0, 0)$ e $(1, 1)$ não carregam informação sobre qual elemento é real, enquanto pares mistos $(0, 1)$ e $(1, 0)$ identificam o elemento real com probabilidade a posteriori $0.64/(0.64 + 0.04) = 16/17 \approx 0.94$ (em comparação com $0.80$ ao observar uma única amostra). Na diferença ótima de pontuação $d = D^\star(0) - D^\star(1) = \lambda(0) - \lambda(1) = \log 16$, o ganho em relação ao palpite aleatório ($\Phi(0) = -\log 2$) é $\sup_D \Phi(D) + \log 2 = 0.68\big(\log 2 - H_b(\tfrac{1}{17})\big) \approx 0.319$ nats — valor $1.66\times$ maior que $\mathrm{JS}(p, q) = \log 2 - H_b(0.8) \approx 0.193$ nats, e exatamente igual a $\mathrm{JS}(P, Q)$ entre as duas distribuições de pares $P$ e $Q$:

<!--en:88eff532-->
### Levantando para Medidas Produto

<!--en:aeadd9cd-->
Podemos demonstrar essa equivalência em geral enxergando o par ordenado $(a_1, a_2) \in \mathcal{X} \times \mathcal{X}$ como uma única observação amostrada de $P = p \otimes q$ (real primeiro) ou de $Q = q \otimes p$ (real em segundo), e considerando o objetivo padrão de perda logarítmica da :numref:`sec_basic_gan` em $\mathcal{X} \times \mathcal{X}$ com um crítico de pares $\mathcal{D}(a_1, a_2)$:

<!--en:76b6ed17-->
**Lema (Levantamento para o Espaço Produto).** *Sejam $P = p \otimes q$ e $Q = q \otimes p$. Então:*

<!--en:a0795b87-->
1. *A razão logarítmica de densidades no espaço produto separa-se aditivamente: $\log \frac{dP}{dQ}(a_1, a_2) = \lambda(a_1) - \lambda(a_2)$.*

<!--en:e04eeeb6-->
2. *Todo crítico antissimétrico de diferenças $\mathcal{D}(a_1, a_2) = D(a_1) - D(a_2)$ satisfaz $V_{P,Q}(\mathcal{D}) = 2\,\Phi(D)$.*

<!--en:35739379-->
3. *Restringir $\mathcal{D}$ a críticos de diferenças $D(a_1) - D(a_2)$ não reduz o supremo: $\sup_{\mathcal{D}} V_{P,Q}(\mathcal{D}) = \sup_{D} V_{P,Q}\big(D(a_1) - D(a_2)\big)$.*

<!--en:5f8c4f23-->
**Demonstração.** (1) decorre imediatamente de $\frac{dP}{dQ}(a_1, a_2) = \frac{p(a_1)q(a_2)}{q(a_1)p(a_2)} = \frac{\rho(a_1)}{\rho(a_2)}$. Para (2), sob $Q$ temos $(a_1, a_2) \sim q \otimes p$ e $-\mathcal{D}(a_1, a_2) = D(a_2) - D(a_1)$, logo ambas as esperanças em $V_{P,Q}(\mathcal{D})$ são iguais a $\Phi(D)$. Para (3), o maximizador irrestrito de $V_{P,Q}(\mathcal{D})$ é $\mathcal{D}^\star(a_1, a_2) = \log \frac{dP}{dQ}(a_1, a_2)$, que por (1) já tem a forma de diferença $\lambda(a_1) - \lambda(a_2)$. $\blacksquare$

<!--en:97417d08-->
(Observe que a Propriedade 3 depende especificamente da ligação logarítmica da recompensa logística; para outras recompensas, como mínimos quadrados, o crítico ótimo de pares é uma função não linear de $\lambda(a_1) - \lambda(a_2)$ que não é aditivamente separável; veja o Exercício :exref:`ex_relativistic-separability-choice-loss-replace`.)

<!--en:37effc34-->
**Teorema.** *A divergência calibrada de pareamento $d_{\mathrm{Rp}}(p, q) := \sup_D \Phi(D) + \log 2$ satisfaz*

<!--en:e32df4d0-->
**Demonstração.** Combinar as Partes 2 e 3 do Lema de Levantamento com a identidade minimax de Jensen–Shannon $\sup_{\mathcal{D}} V_{P,Q}(\mathcal{D}) = 2\,\mathrm{JS}(P, Q) - 2\log 2$ (:numref:`sec_basic_gan`) fornece $2\sup_D \Phi(D) = \sup_{\mathcal{D}} V_{P,Q}(\mathcal{D}) = 2\,\mathrm{JS}(P, Q) - 2\log 2$, demonstrando a primeira igualdade. Aplicar a identidade de lacuna de entropia $\mathrm{JS}(P, Q) = H(\tfrac{1}{2}(P + Q)) - \tfrac{1}{2}(H(P) + H(Q))$ (:numref:`sec_basic_gan`) e usar $H(p \otimes q) = H(q \otimes p) = H(p) + H(q)$ produz a segunda igualdade. $\blacksquare$

<!--en:c0e3aa8c-->
Substituir $D^\star = \lambda$ diretamente na :eqref:`eq_gan_rp` também fornece a forma explícita de esperança:

<!--en:2d7c6be6-->
e a identidade de informação mútua $\mathrm{JS}(P, Q) = I((a_1, a_2); y)$ (:numref:`sec_basic_gan`) no espaço de pares mostra que, para um par ordenado aleatoriamente $(a_1, a_2)$ com rótulo de ordenação $y \in \{0, 1\}$,

<!--en:efe739f7-->
### Limites de Informação

<!--en:85a970cb-->
Usando a :eqref:`eq_gan_rp_mi`, podemos relacionar $d_{\mathrm{Rp}}(p, q)$ diretamente a $\mathrm{JS}(p, q)$. Cada elemento marginal $a_k$ do par ordenado aleatoriamente tem distribuição $m = (p+q)/2$ e carrega $I(a_k; y) = \mathrm{JS}(p, q)$ nats sobre o rótulo de ordenação $y$, enquanto $a_1$ e $a_2$ são condicionalmente independentes dado $y$ ($H(a_2 \mid a_1, y) = H(a_2 \mid y)$). Pela regra da cadeia da informação mútua:

<!--en:df9aaac2-->
Como $I(a_2; y \mid a_1) \geq 0$, $I(a_1; a_2) \geq 0$ e $d_{\mathrm{Rp}}(p, q) \leq \log 2$, obtemos os limites sanduíche justos:

<!--en:10136a66-->
Perto do equilíbrio ($q \to p$), $I(a_1; a_2)$ é de quarta ordem em $p - q$ enquanto $\mathrm{JS}(p, q)$ é de segunda ordem, logo $d_{\mathrm{Rp}}(p, q) \approx 2\,\mathrm{JS}(p, q)$ (Exercício :exref:`ex_relativistic-gap-twice-js`). Quando $p$ e $q$ têm suportes disjuntos, tanto $\mathrm{JS}(p, q)$ quanto $d_{\mathrm{Rp}}(p, q)$ saturam em $\log 2$.

<!--en:320e9bf1-->
## Ranqueamento e Cobertura de Modas

<!--en:2426c181-->
### O Peso de Ranqueamento Relativístico

<!--en:6917859b-->
Diferenciar $\Phi(D)$ em relação aos parâmetros $\theta$ do gerador através de $x' = G(z)$ produz:

<!--en:bbf42228-->
Na formulação saturante de soma zero (minimizando $\Phi$), cada amostra gerada é empurrada ao longo de $\nabla_\theta D(G(z))$ com peso $w_{\textrm{Rp}}(x')$ — a probabilidade suavizada de $x'$ superar uma amostra real sorteada aleatoriamente $x \sim p$. Na formulação não saturante (`rpgan_loss_G`, minimizando $-\mathbb{E}[\log \sigma(D(x') - D(x))]$), o peso torna-se $1 - w_{\textrm{Rp}}(x') = \mathbb{E}_{x \sim p}[\sigma(D(x) - D(x'))]$. Diferentemente dos pesos de amostra única $\sigma(\pm D(x'))$, que comparam $D(x')$ apenas contra zero, o peso relativístico compara $D(x')$ contra a distribuição das pontuações reais $D(x)$ e é invariante a deslocamentos constantes de $D$.

<!--en:64e667b5-->
### Paisagens de Pareamento Fixo versus Todos os Pares

<!--en:af38e704-->
O ranqueamento aos pares elimina mínimos locais com perda de modas? :citet:`Sun.Fang.Schwing.2020` analisaram o cenário discreto de $n$ pontos reais distintos $x_1, \ldots, x_n$ e $n$ pontos gerados livremente móveis $x'_1, \ldots, x'_n$ avaliados no crítico de melhor resposta exata $D$:

<!--en:c88714c2-->
Aqui, $\mathcal{E}_{\mathrm{GAN}}$ é o objetivo clássico de amostra única, $\mathcal{E}_{\mathrm{diag}}$ é o objetivo de *pareamento fixo* (em que o ponto real $x_i$ é permanentemente pareado com o ponto gerado $x'_i$), e $\mathcal{E}_{\mathrm{all}}$ calcula a média sobre todos os $n^2$ pares real–gerado. Uma configuração na qual todos os $x'_i$ caem sobre pontos reais, mas pelo menos dois coincidem (deixando algum ponto real descoberto), é chamada de *colisão*. :citet:`Sun.Fang.Schwing.2020` demonstraram que toda colisão ($n^n - n!$ delas) é um mínimo local estrito de $\mathcal{E}_{\mathrm{GAN}}$, ao passo que $\mathcal{E}_{\mathrm{diag}}$ possui um caminho de escape não crescente de qualquer colisão até o mínimo global $-\log 2$.

<!--en:cf90bd07-->
Podemos verificar isso diretamente para $n = 2$ e $n = 3$. Com distribuições empíricas $\hat p$ e $\hat q$, temos $\mathcal{E}_{\mathrm{GAN}} = \mathrm{JS}(\hat p, \hat q) - \log 2$ e $\mathcal{E}_{\mathrm{all}} = \mathrm{JS}(\hat p \otimes \hat q, \hat q \otimes \hat p) - \log 2$, enquanto $\mathcal{E}_{\mathrm{diag}}$ é igual a $-\log 2$ vezes a fração de arestas direcionadas $i \to \text{gen}[i]$ que pertencem a um ciclo (Exercício :exref:`ex_relativistic-random-repairing`).

<!--en:a052f601-->
Mover $x'_2$ de $0$ para $0.1$ eleva as perdas clássica e de todos os pares (confirmando que a colisão `[0, 0]` é um mínimo local estrito para ambas), enquanto mantém a perda de pareamento fixo inalterada em $-\frac{1}{2}\log 2$. Para verificar sistematicamente todas as $n^n$ configurações, `count_bad_minima(n)` testa cada atribuição contra perturbações locais geradas por `small_moves(gen)`:

<!--en:351b1bc5-->
Executar `count_bad_minima` para $n \in \{2, 3\}$ compara o número de mínimos locais estritos subótimos sob cada objetivo com a contagem teórica de colisões $n^n - n!$:

<!--en:108672dd-->
De forma crucial, a enumeração mostra que, embora a perda de acoplamento fixo $\mathcal{E}_{\mathrm{diag}}$ tenha zero mínimos de colisão, a perda de todos os pares $\mathcal{E}_{\mathrm{all}}$ possui todos os $n^n - n!$ mínimos de colisão — exatamente como $\mathcal{E}_{\mathrm{GAN}}$. Como o treinamento padrão em minilotes reamostra minilotes reais e gerados independentes a cada passo, seu objetivo esperado sobre pareamentos aleatórios é $\mathcal{E}_{\mathrm{all}}$, e não $\mathcal{E}_{\mathrm{diag}}$ (Exercício :exref:`ex_relativistic-random-repairing`). Assim, o teorema de paisagem de :citet:`Sun.Fang.Schwing.2020` aplica-se apenas a um acoplamento fixo um para um, e qualquer benefício de cobertura de modas da RpGAN em minilotes deve ser testado empiricamente (:numref:`sec_gan_convergence`).

<!--en:b7bf1cc2-->
### Pareamento Saturante versus Não Saturante no Treinamento

<!--en:24b2d63c-->
Tanto a perda saturante do gerador ($\Phi$) quanto a perda não saturante do gerador (`rpgan_loss_G`) compartilham o mínimo global $q = p$. Quando $p$ e $q$ já se sobrepõem, como no benchmark da mistura gaussiana de 3 modas da :numref:`subsec_gan_objectives_testbed`, ambas as variantes convergem para dentro de poucos milésimos de nat:

<!--en:2288bd7b-->
Ambas as variantes ajustam-se aos dados, chegando a poucos milésimos de nat ou menos. As execuções não saturantes cruzam 0.01 nats entre os passos 2200 e 2600, tal como fez a perda logística da :numref:`sec_gan_objectives`, de modo que o pareamento não perde nada em qualidade de ajuste, e as saturantes, cujo peso não é pequeno perto dos dados, cruzam primeiro, no passo 1800 em todas as execuções.

<!--en:2b05de8b-->
Contudo, quando o gerador começa longe dos dados ($\theta_0 = 6$ em `d2l.train_shift` da :numref:`subsec_gan_objectives_separated_start`), toda amostra gerada é ranqueada muito abaixo de toda amostra real ($D(x') \ll D(x)$), levando o peso de ranqueamento saturante $w_{\textrm{Rp}}(x')$ a zero:

<!--en:b9dc8c9e-->
Partindo de $\theta_0 = 6$, o gerador de pareamento saturante tem gradiente mediano abaixo de $5 \times 10^{-4}$ e permanece preso em $\theta \approx 6.00$ após 1500 passos, ao passo que o gerador de pareamento não saturante (`rpgan_loss_G`) recebe gradientes de $\sim 3$ e alcança $|\theta| < 0.5$ por volta do passo 330 em todas as sementes. Por isso, usamos a perda de pareamento não saturante em todo o restante do capítulo.

<!--en:30ac03ff-->
## Resumo

<!--en:637dea50-->
O objetivo de pareamento relativístico (RpGAN) maximiza a log-verossimilhança de Bradley–Terry $\Phi(D) = \mathbb{E}_{x \sim p, x' \sim q}[\log \sigma(D(x) - D(x'))]$ de ranquear uma amostra real acima de uma amostra gerada, recuperando a razão logarítmica de densidades $D^\star(x) = \lambda(x) = \log(p(x)/q(x))$ a menos de uma constante aditiva. Levantar $(a_1, a_2)$ para o espaço produto $\mathcal{X} \times \mathcal{X}$ mostra que o valor ótimo calibrado $d_{\mathrm{Rp}}(p, q) = \sup_D \Phi(D) + \log 2$ é igual a $\mathrm{JS}(p \otimes q, q \otimes p) = 2\,\mathrm{JS}(p, q) - I(a_1; a_2)$, que satisfaz $\mathrm{JS}(p, q) \leq d_{\mathrm{Rp}}(p, q) \leq \min(2\,\mathrm{JS}(p, q), \log 2)$. Embora um acoplamento permanente um para um $\mathcal{E}_{\mathrm{diag}}$ elimine mínimos discretos de colisão com perda de modas sob o crítico de melhor resposta, a reamostragem independente em minilotes retorna em média ao objetivo de todos os pares $\mathcal{E}_{\mathrm{all}}$ e retém esses mínimos. Por fim, quando amostras geradas ficam longe dos dados, o peso de ranqueamento saturante $w_{\textrm{Rp}}(x') = \mathbb{E}_{x \sim p}[\sigma(D(x') - D(x))]$ anula-se, enquanto o peso não saturante $1 - w_{\textrm{Rp}}(x')$ permanece próximo de $1$ e preserva o gradiente do gerador.

<!--en:2294243a-->
## Exercícios

<!--en:d378be3e-->
1. [code] **Pesos de ranqueamento saturante e não saturante.** Considere um espaço discreto de 5 estados com distribuição de dados $p = (0.35, 0.25, 0.20, 0.12, 0.08)$ e distribuição do gerador $q = (0.02, 0.05, 0.13, 0.30, 0.50)$.
    1. Usando `js` da célula de dois estados, calcule $\mathrm{JS}(p, q)$ e $d_{\mathrm{Rp}}(p, q)$, verificando que $\mathrm{JS}(P, Q)$ nos 25 estados de pares coincide com $\sup_D \Phi(D) + \log 2$ em $D = \lambda$ ($\approx 0.234$ e $0.377$).
    1. Avalie o peso saturante $w_{\mathrm{Rp}}$ (:eqref:`eq_gan_rp_weights`) e o peso não saturante $1 - w_{\mathrm{Rp}}$ em cada estado sob $D = \lambda$, e compare suas esperanças sob $q$.
    1. Em $D = \lambda$, mostre que $\mathbb{E}_{x' \sim q}[w_{\mathrm{Rp}}(x')] = \iint \frac{P Q}{P + Q}\, da_1\, da_2 \leq \tfrac12$, com igualdade se e somente se $q = p$, e que essa esperança se anula à medida que os suportes de $p$ e $q$ se separam.
    1. Execute `d2l.train_shift` com o crítico de pareamento e ambas as perdas do gerador a partir de deslocamentos iniciais `theta0` $\in \{1, 2, 3, 4\}$ (três sementes cada) para encontrar a separação na qual o gerador saturante estagna.
   :exlabel:`ex_relativistic-zero-sum-weights`

<!--en:d3b008b1-->
1. **Lacuna entre $d_{\mathrm{Rp}}$ e $2\,\mathrm{JS}(p, q)$.** ● Considere o par ordenado aleatoriamente $(a_1, a_2)$ e seu rótulo de ordenação $y$ da :eqref:`eq_gan_rp_mi`.
    1. Mostre que $a_1$ e $a_2$ são condicionalmente independentes dado $y$ e que $I(a_k; y) = \mathrm{JS}(p, q)$ para $k \in \{1, 2\}$.
    1. Quando $p$ e $q$ têm suportes disjuntos, calcule $I(a_1; a_2)$ diretamente a partir da mistura de pares $\tfrac12(P + Q)$ e verifique que $I(a_1; a_2) = \mathrm{JS}(p, q) = \log 2$.
    1. Para uma perturbação local $q = p\,(1 + \epsilon v)$ com $\mathbb{E}_p[v] = 0$, mostre que $\mathrm{JS}(p, q) = \Theta(\epsilon^2)$ enquanto $I(a_1; a_2) = \Theta(\epsilon^4)$, de modo que $d_{\mathrm{Rp}}(p, q) / \mathrm{JS}(p, q) \to 2$ quando $\epsilon \to 0$.
    1. Verifique $d_{\mathrm{Rp}}(p, q) = 2\,\mathrm{JS}(p, q) - I(a_1; a_2)$ numericamente na distribuição de 5 estados do Exercício :exref:`ex_relativistic-zero-sum-weights`.
   :exlabel:`ex_relativistic-gap-twice-js`

<!--en:90c57ade-->
1. **Duas gaussianas.** Sejam $p = \mathcal{N}(0, I_d)$ e $q = \mathcal{N}(\mu, I_d)$ em $\mathbb{R}^d$.
    1. Mostre que $\lambda(x)$ é afim em $x$ e que $u = \lambda(x') - \lambda(x)$ na :eqref:`eq_gan_rp_explicit` é gaussiana; encontre sua média e variância.
    1. Expresse $\mathrm{JS}(p, q)$ na mesma forma e encontre a constante de escala $c$ para a qual $\mathrm{JS}\big(p, \mathcal{N}(c\mu, I_d)\big) = d_{\mathrm{Rp}}(p, q)$ para todo $\mu$.
    1. Avalie $d_{\mathrm{Rp}}(p, q)$ e $\mathrm{JS}(p, q)$ por quadratura 1D para $\|\mu\| \in \{0.1, 1, 2, 4\}$ e compare sua razão com os limites local e de grande separação.
   :exlabel:`ex_relativistic-two-gaussians`

<!--en:56c1a17f-->
1. **Separabilidade do crítico de pares.** ● Substitua $\log \sigma$ na :eqref:`eq_gan_rp` por uma recompensa côncava geral $\ell$, obtendo $\Phi_\ell(D) = \mathbb{E}_{x \sim p, x' \sim q}[\ell(D(x) - D(x'))]$.
    1. Para a recompensa de mínimos quadrados $\ell(t) = -(1 - t)^2$, mostre que o crítico ótimo irrestrito de pares em $\mathcal{X} \times \mathcal{X}$ é $2\eta - 1 = \tanh\big(\tfrac{\lambda(a_1) - \lambda(a_2)}{2}\big)$ com $\eta = P/(P + Q)$, que não é aditivamente separável na forma $D(a_1) - D(a_2)$.
    1. No exemplo de 5 estados do Exercício :exref:`ex_relativistic-zero-sum-weights`, calcule a lacuna entre o ótimo irrestrito de pares e $\sup_{D \in \mathbb{R}^5} 2\,\Phi_\ell(D)$.
    1. Sob a recompensa logística com probabilidade a priori de ordenação desbalanceada $\alpha \neq \tfrac12$, deduza o crítico de pares ótimo de Bayes e mostre como a classe de diferenças $D(a_1) - D(a_2)$ deve ser aumentada para atingi-lo.
   :exlabel:`ex_relativistic-separability-choice-loss-replace`

<!--en:bc16e062-->
1. [code] **Acoplamento fixo versus repareamento aleatório.** ●●
    1. Demonstre a regra de ciclos usada em `losses` para $\mathcal{E}_{\mathrm{diag}}$: em qualquer aresta direcionada acíclica, o crítico pode fazer $D(x_i) - D(x'_i) \to +\infty$ de modo que sua perda se anule, enquanto ao longo de um $k$-ciclo as diferenças somam zero e a concavidade de $\log \sigma$ fornece um máximo de $-k\log 2$ em pontuações iguais.
    1. Estenda `count_bad_minima` para $n = 4$ (256 configurações) e verifique as contagens para $\mathcal{E}_{\mathrm{GAN}}$, $\mathcal{E}_{\mathrm{all}}$ e $\mathcal{E}_{\mathrm{diag}}$.
    1. Defina o objetivo de melhor resposta com média sobre permutações $\frac{1}{n!} \sum_\pi \sup_D \frac{1}{n} \sum_i \log \sigma(D(x_i) - D(x'_{\pi(i)}))$ e conte seus mínimos locais estritos subótimos para $n = 3$. Compare esse regime com um crítico que se adapta lentamente ao longo de muitos minilotes com pareamento aleatório (o qual enfrenta $\mathcal{E}_{\mathrm{all}}$).
   :exlabel:`ex_relativistic-random-repairing`

<!--en:adb62eb1-->
[Discussões](https://d2l.discourse.group/t/36810)

<!--en:6b6051e4-->
Objetivos Relativísticos e Ranqueamento aos Pares<br>**crítico de pareamento de Bradley–Terry · invariância a deslocamento · divergência JS em medida produto · limites de informação · paisagens de pareamento fixo vs. aleatório**

<!--en:fa64a2ec-->
::: {.slide title="De Limiares Absolutos ao Ranqueamento aos Pares"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:1e28327e-->
Um discriminador de amostra única pontua cada observação $x$ contra um limiar fixo em zero ($D(x) \gtrless 0$), enquanto modelos de preferência aos pares, como modelos de recompensa de Bradley–Terry em RLHF, preveem qual entre dois candidatos é melhor a partir da diferença de suas pontuações:

<!--en:5088f224-->
- **Fragilidade do limiar sob deslocamentos de pontuação:** somar uma constante $b$ a todas as pontuações do crítico inverte os vereditos de limiar de amostra única contra $0$, embora a ordenação relativa entre amostras reais e geradas não tenha mudado.

<!--en:a1121de6-->
- **Pareamento relativístico (RpGAN; Jolicoeur-Martineau, 2019):** pareia uma amostra real $x \sim p$ com uma amostra gerada $x' \sim q$ e prevê qual membro é real a partir da diferença $D(x) - D(x')$.

<!--en:0bfa90d6-->
- **Três questões centrais:** (1) O ranqueador ótimo ainda estima $\lambda(x) = \log(p(x)/q(x))$? (2) Qual divergência ele mede? (3) Quando o ranqueamento aos pares evita o colapso de modas?

<!--en:5720a4f4-->
::: {.slide title="O Objetivo de Pareamento de Bradley–Terry (RpGAN)"}

<!--en:4704b0ac-->
[Formulação e Implementação]{.kicker}

<!--en:c1ec06c7-->
Dado um par independente $(x, x')$ com $x \sim p$ e $x' \sim q$, o objetivo de pareamento relativístico modela a probabilidade de $x$ superar $x'$ via a **verossimilhança de Bradley–Terry** $\sigma(D(x) - D(x'))$:

<!--en:e37eeb14-->
- O crítico maximiza $\Phi(D)$ (minimiza $-\Phi(D) = \mathbb{E}[\operatorname{softplus}(D(x') - D(x))]$ sobre pares alinhados $(x_i, x'_i)$ do minilote), enquanto a perda prática não saturante do gerador `rpgan_loss_G` troca os argumentos:

<!--en:fd363a8e-->
::: {.slide title="Invariância a Deslocamento e o Crítico Ótimo de Pareamento"}

<!--en:8fc0c5eb-->
[Teorema de Otimalidade]{.kicker}

<!--en:e8eaf26e-->
- **Invariância a deslocamento:** para qualquer constante $b \in \mathbb{R}$, $\Phi(D + b) = \Phi(D)$. O sinal de uma pontuação individual $D(x')$ é arbitrário; monitore a **acurácia de ranqueamento aos pares** $P(D(x) > D(x'))$.

<!--en:c123e5dc-->
- **Ranqueador ótimo único:** como $\log \sigma$ é estritamente côncava, igualar a derivada funcional $\delta \Phi / \delta D(t)$ a zero identifica $D^\star(x) = \lambda(x) + c$ de forma única a menos de um deslocamento aditivo $c$.

<!--en:384990e3-->
::: {.slide title="Exemplo Resolvido: Ranqueamento aos Pares em Dois Estados"}

<!--en:b1fd6283-->
[Cálculo Concreto]{.kicker}

<!--en:b6177ede-->
Considere um espaço de dois estados $\{0, 1\}$ com $p = (0.8, 0.2)$ e $q = (0.2, 0.8)$. Compare a distribuição produto $P = p \otimes q$ (amostra real primeiro) com $Q = q \otimes p$ (amostra real em segundo):

<!--en:5a7ad8de-->
| Par ordenado $(a_1, a_2)$ | $(0, 0)$ (empatado) | $(1, 1)$ (empatado) | $(0, 1)$ (misto) | $(1, 0)$ (misto) |

<!--en:8ddcabeb-->
| **$P = p \otimes q$ (real primeiro)** | $0.16$ | $0.16$ | **$0.64$** | $0.04$ |

<!--en:84b72ec3-->
| **$Q = q \otimes p$ (real em segundo)** | $0.16$ | $0.16$ | $0.04$ | **$0.64$** |

<!--en:eb156980-->
- Pares empatados $(0, 0)$ e $(1, 1)$ carregam zero informação de ordenação, enquanto o par misto $(0, 1)$ identifica o elemento real com probabilidade a posteriori $\frac{0.64}{0.64 + 0.04} = \frac{16}{17} \approx 94.1\%$ (vs. $80\%$ a partir de uma única amostra).

<!--en:2a3ddb1d-->
- Em $D^\star(0) - D^\star(1) = \lambda(0) - \lambda(1) = \log 16$, o ganho $\sup_D \Phi(D) + \log 2 \approx 0.319$ nats é igual a $\mathrm{JS}(P, Q)$ ($1.66\times$ maior que $\mathrm{JS}(p, q) \approx 0.193$ nats):

<!--en:22143f9d-->
::: {.slide title="Levantando para o Espaço Produto: Por Que Diferenças Bastam"}

<!--en:38fb7b94-->
[O Lema de Levantamento]{.kicker}

<!--en:07bca067-->
- **Jogo de perda logarítmica no espaço produto:** veja um par ordenado $(a_1, a_2)$ como um único sorteio de $P = p \otimes q$ (real primeiro) vs. $Q = q \otimes p$ (real em segundo).

<!--en:dfad0bd0-->
- **Lacuna de restrição zero:** como o maximizador irrestrito de pares $\mathcal{D}^\star(a_1, a_2) = \lambda(a_1) - \lambda(a_2)$ já tem forma de diferença, restringir os críticos a $\mathcal{D}(a_1, a_2) = D(a_1) - D(a_2)$ atinge o supremo exato $V_{P,Q} = 2\,\Phi(D)$.

<!--en:b6f033e4-->
::: {.slide title="Teorema: A Divergência Calibrada de Pareamento"}

<!--en:fab0cf90-->
[Jensen–Shannon no Espaço Produto]{.kicker}

<!--en:1096a682-->
- **Formas de entropia e de esperança explícita:** é igual a $H(\frac{1}{2}(p \otimes q + q \otimes p)) - H(p) - H(q) = \log 2 - \mathbb{E}_{p,q}[\log(1 + \frac{q(x)p(x')}{p(x)q(x')})]$.

<!--en:d60f9f9b-->
- **Interpretação via informação mútua:** para um par ordenado aleatoriamente $(a_1, a_2)$ com rótulo de ordenação $y \in \{0, 1\}$, $d_{\mathrm{Rp}}(p, q) = I((a_1, a_2); y)$ é a informação que o par carrega sobre qual membro é real.

<!--en:ac634560-->
::: {.slide title="Limites de Informação: Comparando d_Rp e JS"}

<!--en:63971820-->
[Regra da Cadeia da Informação Mútua]{.kicker}

<!--en:b25b22fe-->
- **Perto do equilíbrio ($q \to p$):** a redundância $I(a_1; a_2) = \Theta(\|p - q\|^4)$ anula-se mais rápido que $\mathrm{JS}(p, q) = \Theta(\|p - q\|^2)$, logo $d_{\mathrm{Rp}}(p, q) \approx 2\,\mathrm{JS}(p, q)$.

<!--en:80302fd1-->
- **Limite sanduíche geral:** $\mathrm{JS}(p, q) \le d_{\mathrm{Rp}}(p, q) \le \min(2\,\mathrm{JS}(p, q), \log 2)$, ainda saturando em $\log 2$ em suportes disjuntos.

<!--en:7f9bbdc9-->
::: {.slide title="O Peso de Ranqueamento Relativístico nas Atualizações do Gerador"}

<!--en:53d1dafc-->
[Ponderação de Gradiente por Amostra]{.kicker}

<!--en:b00f11f1-->
- **Peso de ranqueamento saturante vs. não saturante:** $w_{\textrm{Rp}}(x')$ é a probabilidade esperada de vitória de $x'$ contra dados reais $x \sim p$; `rpgan_loss_G` usa $1 - w_{\textrm{Rp}}(x') = \mathbb{E}_p[\sigma(D(x) - D(x'))] \approx 1$ quando $D(x') \ll D(x)$.

<!--en:39568240-->
- **Comparação invariante a deslocamento:** compara $D(x')$ contra a distribuição ativa das pontuações reais $D(x)$, em vez de um limiar fixo em zero.

<!--en:facbc8de-->
::: {.slide title="Paisagens Discretas de Cobertura de Modas: Três Objetivos"}

<!--en:987570b1-->
[Análise de Sun, Fang e Schwing]{.kicker}

<!--en:ef6f19f6-->
- **Três regimes de acoplamento:** $\mathcal{E}_{\mathrm{GAN}} = \mathrm{JS}(\hat{p}, \hat{q}) - \log 2$ (amostra única), $\mathcal{E}_{\mathrm{diag}}$ (acoplamento permanente 1 para 1 $x_i \leftrightarrow x'_i$) e $\mathcal{E}_{\mathrm{all}} = d_{\mathrm{Rp}}(\hat{p}, \hat{q}) - \log 2$ (todos os $n^2$ pares).

<!--en:17c54863-->
- **Colisões ($n^n - n!$ configurações):** cada $x'_i$ situa-se sobre um ponto real $\{x_1, \ldots, x_n\}$, mas pelo menos dois coincidem, deixando uma moda real descoberta.

<!--en:a8a71a1b-->
::: {.slide title="Saindo de uma Colisão: Pareamento Fixo vs. Todos os Pares"}

<!--en:19d5f5e9-->
[Regra de Ciclos em Grafos Direcionados]{.kicker}

<!--en:08e935b0-->
Sob o pareamento fixo $\mathcal{E}_{\mathrm{diag}}$, trace uma seta direcionada de cada índice real $i$ até a posição do seu ponto gerado pareado $x'_i$. Ao longo de qualquer ciclo direcionado, as diferenças de pontuação $\sum (D(x_i) - D(x'_i)) = 0$ se cancelam, de modo que a concavidade de $\log\sigma$ força pontuações empatadas ($-\log 2$ por aresta do ciclo); em setas acíclicas, $D(x_i) - D(x'_i) \to +\infty$ atinge $0$:

<!--en:7f3ea63d-->
- Quando ambos os pontos gerados colidem em $x_1$ (`[0, 0]`) e $x'_2$ se afasta em direção a $x_2$ (`[0, 0.1]`), tanto $\mathcal{E}_{\mathrm{GAN}}$ quanto $\mathcal{E}_{\mathrm{all}}$ **aumentam** estritamente (de $-0.477$ e $-0.347$ para $-0.347$ e $-0.173$), prendendo $x'_2$ na colisão.

<!--en:d7661e01-->
- Sob o pareamento fixo $\mathcal{E}_{\mathrm{diag}}$, o autolaço $1 \to 1$ permanece empatado em $-\log 2$ enquanto a aresta acíclica $2 \to x'_2$ permanece em $0$, de modo que a perda fica **completamente plana** em $-0.5\log 2 \approx -0.347$ por todo o caminho até $x_2$.

<!--en:c7e13e66-->
::: {.slide title="Enumerando Mínimos Subótimos de Colisão"}

<!--en:ea5dd031-->
[Acoplamento Fixo vs. Repareamento por Minilote]{.kicker}

<!--en:a97188e2-->
Contando, sobre todas as atribuições em $\{0, \ldots, n-1\}^n$ ($n = 2, 3$), as colisões que são mínimos locais estritos:

<!--en:d13cacf2-->
::: {.slide title="Por Que o Treinamento por Minilotes Enfrenta Colisões de Todos os Pares"}

<!--en:e623fc07-->
[Armadilha Prática]{.kicker}

<!--en:8a452706-->
- **O que Sun et al. (2020) demonstraram:** o objetivo de acoplamento fixo um para um $\mathcal{E}_{\mathrm{diag}}$ tem **$0$** mínimos locais subótimos de colisão ($0$ vs. $n^n - n!$), pois qualquer ponto em colisão $x'_i$ fora de um ciclo direcionado pode mover-se em direção a $x_i$ ao longo de um platô plano.

<!--en:1dc1d638-->
- **O que ocorre sob repareamento por minilote:** sortear novos minilotes independentes de $p$ e $q$ a cada passo tira a média sobre pareamentos aleatórios, avaliando a **esperança de todos os pares** $\mathcal{E}_{\mathrm{all}} = d_{\mathrm{Rp}}(\hat{p}, \hat{q}) - \log 2$ (que retém todos os $n^n - n!$ mínimos de colisão).

<!--en:3bb4f5ae-->
- **Conclusão:** na §{sec_gan_convergence}, o experimento $2 \times 2$ em 25 gaussianas confirma que as penalidades de gradiente $R_1 + R_2$, e não o pareamento isoladamente, impulsionam a cobertura de modas.

<!--en:bb42fd8a-->
::: {.slide title="Pareamento Saturante vs. Não Saturante Perto dos Dados"}

<!--en:b06a0c81-->
[Benchmark de Mistura Sobreposta]{.kicker}

<!--en:6a6444c0-->
Quando $p$ e $q$ já se sobrepõem, como no benchmark da mistura gaussiana 2D de 3 componentes ($\mathrm{JS}(p, q_0) = 0.529$ nats), tanto a perda saturante do gerador de pareamento ($\min_G \Phi(D)$, peso $w_{\textrm{Rp}}$) quanto a perda não saturante de pareamento (`rpgan_loss_G`, peso $1 - w_{\textrm{Rp}}$) convergem para dentro de poucos milésimos de nat:

<!--en:63532489-->
- Perto da distribuição de dados, amostras geradas frequentemente superam amostras reais ($w_{\textrm{Rp}}(x') \approx \frac{1}{2}$), logo nenhum dos pesos satura, e a variante saturante de fato cruza $\mathrm{JS} < 0.01$ nats um pouco antes (passo $1{,}800$ vs. $2{,}200\text{--}2{,}600$).

<!--en:8b6caa9a-->
::: {.slide title="A Seis Unidades de Distância: O Pareamento Saturante Estagna"}

<!--en:a50ee01c-->
[Benchmark de Início Separado]{.kicker}

<!--en:5e65481b-->
Quando inicializado longe dos dados em $\theta_0 = 6.0$ no problema de deslocamento gaussiano 1D ($p = \mathcal{N}(0, 1)$, $q_\theta = \mathcal{N}(\theta, 1)$), toda amostra gerada fica ranqueada muito abaixo de toda amostra real ($D(x') \ll D(x)$), levando $w_{\textrm{Rp}}(x') = \mathbb{E}_p[\sigma(D(x') - D(x))] \to 0$:

<!--en:3e06eb82-->
**Por que usar sempre `rpgan_loss_G`:** em $\theta_0 = 6.0$, o gerador de pareamento saturante recebe um gradiente mediano abaixo de $5 \times 10^{-4}$ e permanece preso em $\theta = 6.00$ após $1{,}500$ passos, enquanto o gerador de pareamento não saturante ($1 - w_{\textrm{Rp}} \approx 1$) recebe gradiente $\approx 3.1$ e alcança $|\theta| < 0.5$ por volta do passo $330$.

<!--en:c26da8a5-->
::: {.slide title="Teste de Conceitos: Críticos Relativísticos e Pareamentos"}

<!--en:929b7671-->
[Teste de Conceitos]{.kicker}

<!--en:b4df2e32-->
Teste seu entendimento sobre objetivos relativísticos entre pares:

<!--en:fcb90de7-->
1. **Comportamento da razão de divergências $d_{\mathrm{Rp}}(p, q) / \mathrm{JS}(p, q)$:** no exemplo de dois estados, $d_{\mathrm{Rp}}(p, q) / \mathrm{JS}(p, q) = 0.319 / 0.193 \approx 1.66$. De qual valor essa razão se aproxima quando $q \to p$, e de qual valor ela se aproxima quando $p$ e $q$ têm suportes disjuntos?

<!--en:64c370cc-->
2. **Caminho de escape sob pareamento fixo:** para $n = 2$ com pareamento fixo $x_1 \leftrightarrow x'_1$ e $x_2 \leftrightarrow x'_2$, suponha que ambos os pontos gerados colidam em $x_1$ ($x'_1 = x'_2 = x_1$). Qual é a perda pareada de melhor resposta $\mathcal{E}_{\mathrm{diag}}$, e como ela se comporta conforme $x'_2$ se move continuamente de $x_1$ até $x_2$?

<!--en:557b98b6-->
**Respostas:**

<!--en:b401ae0b-->
1. Por $d_{\mathrm{Rp}}(p, q) = 2\,\mathrm{JS}(p, q) - I(a_1; a_2)$: quando $q \to p$, $I(a_1; a_2) = \Theta(\|p - q\|^4)$ $\ll$ $\mathrm{JS}(p, q) = \Theta(\|p - q\|^2)$, logo a razão aproxima-se de **$2$**. Em suportes disjuntos, tanto $d_{\mathrm{Rp}}$ quanto $\mathrm{JS}$ saturam em $\log 2$, logo a razão aproxima-se de **$1$**.

<!--en:7e2c3354-->
2. Em $x'_1 = x'_2 = x_1$, a aresta $1 \to 1$ forma um 1-ciclo (contribuindo com $-\frac{1}{2}\log 2$) enquanto a aresta $2 \to 1$ é acíclica (contribuindo com $0$), resultando em $\mathcal{E}_{\mathrm{diag}} = -\frac{1}{2}\log 2 \approx -0.347$. Conforme $x'_2$ se move pelo espaço vazio em direção a $x_2$, $\mathcal{E}_{\mathrm{diag}}$ permanece **completamente plana** em $-\frac{1}{2}\log 2$ e então cai para $-\log 2$ assim que $x'_2$ atinge $x_2$ (fechando o segundo 1-ciclo $2 \to 2$).

<!--en:461ab958-->
::: {.slide title="Teste de Conceitos: Críticos Relativísticos e Pareamentos (cont.)"}

<!--en:929b7671-2-->
[Teste de Conceitos]{.kicker}

<!--en:aa55925c-->
3. **Interpretando pontuações individuais do crítico:** após treinar um crítico de RpGAN, você avalia $D(x') = +3.5$ em uma imagem gerada. Ter $D(x') > 0$ significa que o crítico classifica $x'$ como mais provavelmente real do que gerada?

<!--en:23db34b8-->
**Resposta:**

<!--en:f14baebd-->
3. **Não.** Como $\Phi(D + b) = \Phi(D)$ é invariante a deslocamento, o nível zero de $D$ é arbitrário. Apenas diferenças entre pares $D(x) - D(x')$ (ou a acurácia de ranqueamento $P(D(x) > D(x'))$) têm significado.

<!--en:d3cb3134-->
::: {.slide title="Resumo: Objetivos de Pareamento Relativístico"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:68e3f327-->
| Conceito / propriedade | Expressão matemática | Relação com a GAN clássica de perda logarítmica | Implicação prática |

<!--en:17f9a47a-->
| **Crítico de Bradley–Terry ($\Phi$)** | $\Phi(D) = \mathbb{E}_{x \sim p,\, x' \sim q}[\log\sigma(D(x) - D(x'))]$ | Substitui o limiar $D(x) \gtrless 0$ por ranqueamento de pares | Invariante a deslocamentos constantes $D \mapsto D + b$ |

<!--en:de2935c3-->
| **Crítico ótimo de ranqueamento** | $D^\star(x) = \lambda(x) + c = \log \frac{p(x)}{q(x)} + c$ | Mesma razão logarítmica de densidades a menos de $c$ | Monitore a acurácia entre pares $P(D(x) > D(x'))$, não os sinais |

<!--en:1c4fdadb-->
| **Divergência calibrada de pareamento** | $d_{\mathrm{Rp}}(p, q) = \sup_D \Phi(D) + \log 2$ $= \mathrm{JS}(p \otimes q, q \otimes p)$ | $d_{\mathrm{Rp}}(p, q) = 2\,\mathrm{JS}(p, q) - I(a_1; a_2)$ | $\mathrm{JS} \le d_{\mathrm{Rp}} \le \min(2\,\mathrm{JS}, \log 2)$; satura em $\log 2$ |

<!--en:1f62d369-->
| **Peso de ranqueamento relativístico** | $w_{\textrm{Rp}}(x') = \mathbb{E}_{x \sim p}[\sigma(D(x') - D(x))]$ | Compara $D(x')$ contra a distribuição real $D(x)$ | Use o peso não saturante $1 - w_{\textrm{Rp}}(x')$ (`rpgan_loss_G`) |

<!--en:d5857cf3-->
| **Paisagem fixa vs. todos os pares** | $\mathcal{E}_{\mathrm{diag}}$ ($x_i \leftrightarrow x'_i$ fixo) vs. $\mathcal{E}_{\mathrm{all}}$ ($n^2$ pares) | $\mathcal{E}_{\mathrm{diag}}$ tem $0$ mínimos de colisão; $\mathcal{E}_{\mathrm{all}}$ tem $n^n - n!$ | Reamostragem aleatória em minilotes resulta em média em $\mathcal{E}_{\mathrm{all}}$ |
