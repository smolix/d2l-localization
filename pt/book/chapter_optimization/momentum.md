<!--en:69ea020b-->
# Momento

<!--en:8604647f-->
Na :numref:`sec_gd`, vimos por que a descida de gradiente simples tem dificuldade em um vale mal condicionado: a curvatura mais íngreme $\lambda_{\max}$ impõe o teto de estabilidade $\eta < 2/\lambda_{\max}$, forçando a direção mais plana $\lambda_{\min}$ a contrair no máximo $O(1/\kappa)$ por passo, em que $\kappa = \lambda_{\max}/\lambda_{\min}$ é o número de condicionamento. A descida de gradiente simples é lenta porque cada passo apoia-se unicamente no gradiente instantâneo $\mathbf{g}_t$. No entanto, o histórico dos gradientes recentes carrega uma informação geométrica clara: ao longo do fundo do vale, gradientes sucessivos apontam consistentemente na mesma direção, ao passo que através das paredes íngremes eles alternam de sinal conforme a iterada ultrapassa o fundo de um lado para o outro.

<!--en:06950f0c-->
:citet:`Polyak.1964` propôs avançar segundo uma soma exponencialmente ponderada de gradientes passados, chamada **velocidade**, de modo que componentes persistentes ao longo de direções planas acumulem-se enquanto componentes oscilatórias através de direções íngremes se cancelem. De modo análogo a uma bola pesada rolando por uma calha contra o atrito, o **momento da bola pesada** reduz a contagem de iterações de pior caso em uma bacia quadrática de $O(\kappa)$ para $O(\sqrt{\kappa})$, ao custo de armazenar um único buffer de velocidade por parâmetro.

<!--en:36e5beac-->
Nesta seção, analisamos a recursão da velocidade, seu tamanho de passo efetivo e sua escala de tempo de memória, bem como a lei de aceleração por $\sqrt{\kappa}$ via amortecimento crítico. Em seguida, testamos o momento na regressão softmax em lote completo e no treinamento em minilotes de `FashionCNN`, introduzimos o momento com avanço de Nesterov e estabelecemos regras práticas para ajustar $\beta$ e $\eta$.

<!--en:dfc60fe6-->
## O Método do Momento

<!--en:46752dd1-->
### Velocidade e Tamanho de Passo Efetivo

<!--en:5b5be529-->
Dado o gradiente $\mathbf{g}_t$ no passo $t$ (exato ou de minilote), o momento da bola pesada mantém um vetor de velocidade $\mathbf{v}_t$ inicializado em $\mathbf{v}_0 = \mathbf{0}$ e executa a atualização:

<!--en:e4811ab0-->
em que $\beta \in [0, 1)$ é o coeficiente de momento ($\beta = 0$ recupera a descida de gradiente). Desenrolar a recursão expressa a velocidade como uma soma exponencialmente ponderada de todos os gradientes passados:

<!--en:7f63dedf-->
Observe o que essa soma ponderada faz às duas coordenadas do vale $f(\mathbf{x}) = 0.1 x_1^2 + 2 x_2^2$ ($\lambda_1 = 0.2, \lambda_2 = 4$) em $\eta = 0.6$ — acima do limite de estabilidade $2/\lambda_2 = 0.5$ da descida de gradiente simples, em que esta diverge ao longo de $x_2$ pelo fator $1 - 4(0.6) = -1.4$ a cada passo. Adicionar momento $\beta = 0.5$ estabiliza a trajetória e traz ambas as coordenadas para menos de $0.01$ da origem em $20$ passos:

<!--en:ae08f7d7-->
Dois casos limites explicam por que o momento simultaneamente acelera a coordenada plana e estabiliza a íngreme:

<!--en:6c72fa63-->
* **Gradientes persistentes (fundo plano):** quando gradientes sucessivos permanecem quase constantes ($\mathbf{g}_{t-k} \approx \mathbf{g}$), a velocidade acumula-se até $\mathbf{v}_t \approx (1 + \beta + \beta^2 + \cdots)\mathbf{g} = \frac{1}{1-\beta}\mathbf{g}$, produzindo o **tamanho de passo efetivo**
  $$\eta_\textrm{eff} = \frac{\eta}{1-\beta}.$$

<!--en:cb56143c-->
* **Gradientes alternados (paredes íngremes):** quando gradientes sucessivos alternam de sinal ($\mathbf{g}_{t-k} \approx (-1)^k \mathbf{g}$), a série geométrica soma $1 - \beta + \beta^2 - \cdots = \frac{1}{1+\beta}$, sendo amortecida para um tamanho de passo efetivo de $\frac{\eta}{1+\beta}$.

<!--en:3436c174-->
A :numref:`fig_opt_momentum_gain` ilustra ambos os casos para gradientes de tamanho unitário.

<!--en:4da29d1d-->
![A velocidade $v_t = \beta v_{t-1} + g_t$ (azul) para gradientes unitários $g_t$ (barras cinza) em $\beta = 0.5$. Esquerda: gradientes de mesmo sinal somam-se e $v_t$ aproxima-se de $1/(1-\beta) = 2$. Direita: gradientes de sinais alternados em grande parte se cancelam e $v_t$ acomoda-se em uma oscilação de amplitude $1/(1+\beta) = 2/3$.](../img/mdl-opt-momentum-gain.svg)

<!--en:e013621c-->
Em $\eta = 0.6$ e $\beta = 0.5$, o momento amplifica o avanço ao longo do fundo do vale para $\eta_{\text{eff}} = 0.6 / 0.5 = 1.2$, enquanto amortece as oscilações através da parede íngreme para $0.6 / 1.5 = 0.4 < 0.5$. Consequentemente, o teto de estabilidade para a curvatura $\lambda$ sobe de $\eta\lambda < 2$ para $\eta\lambda < 2(1 + \beta)$ (Exercício :exref:`ex_momentum-stability`).

<!--en:4f710858-->
### A Escala de Tempo de $\beta$ e o Ruído de Minilote

<!--en:97ad41ef-->
Como os pesos $1, \beta, \beta^2, \ldots$ somam $1/(1-\beta)$, a velocidade possui uma janela efetiva de memória de $\tau = 1/(1-\beta)$ passos e uma meia-vida de $\log(1/2)/\log\beta$ passos:

<!--en:cec865dd-->
Aumentar $\beta$ de $0.9$ para $0.99$ amplia dez vezes tanto o horizonte de memória quanto o tamanho de passo efetivo $\eta_{\text{eff}} = \eta/(1-\beta)$ (de $10$ passos para $100$ passos).

<!--en:756f357f-->
Sob gradientes estocásticos $\mathbf{g}_t = \nabla f(\mathbf{x}_t) + \boldsymbol{\xi}_t$, tirar a média ao longo de $1/(1-\beta)$ passos reduz a bola estacionária de ruído da :numref:`sec_sgd`? Não: cada perturbação de ruído $\boldsymbol{\xi}_t$ entra em $\mathbf{v}_t$ com peso $1$ e decai como $\beta^k$ nos passos subsequentes, contribuindo com um deslocamento acumulado de $\eta(1 + \beta + \beta^2 + \cdots)\boldsymbol{\xi}_t = \eta_{\text{eff}}\boldsymbol{\xi}_t$. Assim, sob o mesmo tamanho de passo efetivo $\eta_{\text{eff}} = \eta/(1-\beta)$, o SGD com e sem momento acomoda-se em bolas estacionárias de ruído com variâncias quase idênticas (Exercício :exref:`ex_momentum-momentum-under-minibatch-noise`). Ao elevar $\beta$ em uma execução limitada por ruído, $\eta$ deve portanto ser escalonada proporcionalmente a $1 - \beta$ a fim de manter $\eta_{\text{eff}}$ constante.

<!--en:3834eb8f-->
## Aceleração e Amortecimento Crítico

<!--en:7ccb4310-->
Qual escolha de $(\eta, \beta)$ é ótima em uma forma quadrática com autovalores $\lambda_{\min} \le \cdots \le \lambda_{\max}$ e número de condicionamento $\kappa = \lambda_{\max}/\lambda_{\min}$? :citet:`Polyak.1964` demonstrou que definir

<!--en:e5dcb3f6-->
atinge o fator de contração por passo no pior caso

<!--en:fa1b1dbe-->
reduzindo os passos necessários para atingir acurácia relativa $\epsilon$ de $\frac{\kappa}{2}\log(1/\epsilon)$ para $\frac{\sqrt{\kappa}}{2}\log(1/\epsilon)$ (:numref:`subsec_mdl-momentum-acceleration`).

<!--en:997bd433-->
Para ver por que o fator de contração é igual a $\sqrt{\beta^\star}$, substitua $\eta v_t = x_t - x_{t+1}$ na atualização 1D da velocidade ao longo de um autovetor de curvatura $\lambda$, obtendo a recorrência linear de segunda ordem

<!--en:c97db829-->
cujo polinômio característico é $z^2 - (1 + \beta - \eta\lambda)z + \beta = 0$. Pelas relações de Girard (fórmulas de Viète), o produto das duas raízes é $z_1 z_2 = \beta$. Sempre que o discriminante $\Delta = (1 + \beta - \eta\lambda)^2 - 4\beta$ é não positivo (o que ocorre para todo $\beta \ge \beta_{\text{c}}(\lambda) = (1 - \sqrt{\eta\lambda})^2$), as raízes formam um par complexo conjugado de mesmo módulo $|z_1| = |z_2| = \sqrt{\beta}$, independentemente da curvatura $\lambda$ (:numref:`fig_opt_critical_damping`).

<!--en:4b4a7fe1-->
![Fator de contração por passo do momento da bola pesada ao longo da curvatura $\lambda$ em função de $\beta$. A convergência é mais rápida no limiar de amortecimento crítico $\beta_\textrm{c} = (1 - \sqrt{\eta\lambda})^2$; abaixo de $\beta_\textrm{c}$ o modo é superamortecido, enquanto acima de $\beta_\textrm{c}$ ele oscila com módulo $\sqrt{\beta}$.](../img/mdl-opt-critical-damping.svg)

<!--en:952b3f5a-->
Os parâmetros ótimos da :eqref:`eq_momentum-optimal` igualam os limiares de amortecimento crítico dos autovalores mais plano e mais íngreme, $(1 - \sqrt{\eta^\star\lambda_{\min}})^2 = (\sqrt{\eta^\star\lambda_{\max}} - 1)^2 = \beta^\star$, amortecendo criticamente ambos os modos extremos e garantindo que todo autovalor intermediário $\lambda \in [\lambda_{\min}, \lambda_{\max}]$ situe-se no regime subamortecido de raízes complexas e contraia à taxa $\sqrt{\beta^\star}$.

<!--en:204174d9-->
Em nosso vale ($\kappa = 20$), a :eqref:`eq_momentum-optimal` fornece $\eta^\star \approx 0.668, \beta^\star \approx 0.403$, reduzindo o fator assintótico de contração de $0.905$ para $\sqrt{\beta^\star} \approx 0.635$ e cortando os passos necessários para atingir erro relativo de $10^{-6}$ de $139$ para $40$:

<!--en:9245e22c-->
Observe a quarta linha ($\eta = 0.3, \beta = 0.8$): escolher $\beta$ bem acima do limiar crítico $\beta_{\text{c}}$ deixa ambas as coordenadas subamortecidas com módulo $\sqrt{0.8} \approx 0.894$, fazendo a trajetória ultrapassar e oscilar em torno da origem:

<!--en:0981e9c1-->
## Momento em Dados Reais

<!--en:2c4af4d7-->
Nossa análise prevê dois regimes distintos ao treinar em dados:

<!--en:72ed1371-->
1. **Regime limitado por curvatura (gradientes precisos, $\kappa$ grande):** o momento permite um passo efetivo $\eta_{\text{eff}}$ maior e reduz o número necessário de iterações por um grande fator.

<!--en:06afa5d5-->
2. **Regime limitado por ruído (minilotes pequenos):** o piso estacionário de ruído é governado por $\eta_{\text{eff}} = \eta/(1-\beta)$, de modo que adicionar $\beta = 0.9$ desloca a taxa de aprendizado ótima para baixo por um fator de $1 - \beta = 0.1$, alcançando velocidade de convergência comparável.

<!--en:d73ceef7-->
Verificamos ambos os regimes no Fashion-MNIST comparando $\beta = 0$ e $\beta = 0.9$ em (1) regressão softmax em lote completo ($b = 60{,}000$, gradientes exatos, mal condicionado devido às intensidades não negativas dos pixels) e (2) `FashionCNN` (:numref:`subsec_fashioncnn`) com pequenos minilotes ($b = 32$). Primeiro pré-carregamos os tensores normalizados do Fashion-MNIST no acelerador dentro de um carregador em memória `Batches`:

<!--en:62d3802f-->
Em seguida, definimos o modelo linear `softmax_regression` inicializado com zeros e o construtor de SGD parametrizado por momento `make_sgd(beta)`:

<!--en:e63032a0-->
Varremos agora `d2l.lr_sweep` sobre `grids` para ambos os modelos em $\beta \in \{0.0, 0.9\}$, registrando para cada configuração a melhor taxa de aprendizado, o número de passos até atingir a perda-alvo e a perda final:

<!--en:6f291a4e-->
Ambas as previsões confirmam-se quantitativamente:

<!--en:a42eefb1-->
* Na **regressão softmax** em lote completo, adicionar momento $\beta = 0.9$ eleva a taxa de aprendizado ótima de $\eta = 0.125$ para $\eta = 0.4$ ($\eta_{\text{eff}} = 4.0$, um passo efetivo $32\times$ maior), reduzindo em mais de $6\times$ os passos necessários para atingir a perda $0.5$ ($625 \to 100$ passos) e baixando a perda final de $0.472$ para $0.365$.

<!--en:25d3708d-->
* Em **`FashionCNN`** com lote pequeno ($b = 32$), a execução é limitada por ruído: a taxa de aprendizado ótima cai de $\eta \approx 0.1$–$0.2$ em $\beta = 0$ para $\eta \approx 0.02$–$0.04$ em $\beta = 0.9$ (um fator de $5$–$10$ que mantém o passo efetivo $\eta_{\text{eff}}$ dentro de um passo na grade em fatores de dois do seu valor em $\beta = 0$), e ambas as configurações atingem perda $0.3$ e perdas finais de $0.26$–$0.30$ dentro da variação de semente única da :numref:`sec_test_models`.

<!--en:b493bcd5-->
## Momento de Nesterov

<!--en:768cf354-->
Na execução subamortecida ($\eta = 0.3, \beta = 0.8$), o momento da bola pesada ultrapassou o mínimo porque avaliou o gradiente na posição atual $\mathbf{x}_t$, e não no ponto para o qual a velocidade estava prestes a levá-lo. :citet:`Nesterov.1983` propôs avaliar o gradiente no **ponto de avanço** $\mathbf{x}_t - \eta\beta\mathbf{v}_{t-1}$ (:numref:`fig_opt_nesterov_lookahead`):

<!--en:65de7c87-->
![Um passo do momento da bola pesada versus o momento de Nesterov partindo da mesma iterada e velocidade. A bola pesada avalia o gradiente em $\mathbf{x}_t$ e ultrapassa o mínimo; Nesterov avalia o gradiente no ponto de avanço $\mathbf{x}_t - \eta\beta\mathbf{v}_{t-1}$, aplicando uma correção restauradora imediata.](../img/mdl-opt-nesterov-lookahead.svg)

<!--en:814d3202-->
Avaliar o gradiente no ponto de avanço introduz um amortecimento antecipatório que suprime oscilações nas direções íngremes. As garantias também são mais amplas do que as do momento da bola pesada. Com a constante $\beta = (\sqrt{\kappa} - 1)/(\sqrt{\kappa} + 1)$, o momento de Nesterov atinge a taxa $\sqrt{\kappa}$ em toda função suave e fortemente convexa, não apenas em formas quadráticas. Com o cronograma crescente $\beta_t = (t-1)/(t+2)$, ele alcança a taxa ótima de convergência $O(1/t^2)$ em funções objetivo convexas suaves gerais :cite:`Nesterov.2018` (:numref:`subsec_mdl-momentum-acceleration`). Usamos aqui um $\beta$ constante:

<!--en:db0ef59f-->
Na prática, $\beta = 0.9$ é um valor padrão robusto na maioria das arquiteturas, ajustando-se a taxa de aprendizado por meio do passo efetivo $\eta_{\text{eff}} = \eta/(1-\beta)$. Contudo, o momento ainda aplica um único tamanho de passo escalar a todas as coordenadas. Quando as escalas de gradiente diferem por ordens de grandeza entre camadas, como nos Transformers, precisamos de escalonamento adaptativo por coordenada (:numref:`sec_adam`).

<!--en:30ac03ff-->
## Resumo

<!--en:c05f895f-->
O momento da bola pesada atualiza os parâmetros segundo uma velocidade com decaimento exponencial $\mathbf{v}_t = \beta\mathbf{v}_{t-1} + \mathbf{g}_t$ de horizonte de memória $1/(1-\beta)$, amplificando direções persistentes do gradiente até um passo efetivo $\eta_{\text{eff}} = \eta/(1-\beta)$ enquanto amortece direções com alternância de sinal para $\eta/(1+\beta)$ e eleva o teto de estabilidade para $\eta\lambda < 2(1+\beta)$. Em uma bacia quadrática com número de condicionamento $\kappa$, amortecer criticamente os autovalores extremos em $(\eta^\star, \beta^\star)$ reduz a complexidade em iterações de $O(\kappa)$ para $O(\sqrt{\kappa})$. O momento de Nesterov avalia o gradiente no ponto de avanço $\mathbf{x}_t - \eta\beta\mathbf{v}_{t-1}$, proporcionando amortecimento antecipatório que suprime oscilações subamortecidas e estende a aceleração a funções convexas suaves gerais. Sob ruído de minilote, o momento preserva a bola estacionária de ruído para igual passo efetivo $\eta_{\text{eff}} = \eta/(1-\beta)$, rendendo grandes acelerações em regimes limitados por curvatura enquanto requer $\eta \propto 1 - \beta$ em regimes limitados por ruído.

<!--en:2294243a-->
## Exercícios

<!--en:7c83754d-->
1. [code] **Grade de momento e taxa de aprendizado.** Execute `momentum_2d` em `f_valley` sobre $\beta \in \{0, 0.25, 0.5, 0.8\}$ e $\eta \in \{0.1, 0.3, 0.6, 1.0\}$ por até $1{,}000$ passos. Tabule os passos necessários para atingir $\|\mathbf{x}_t\| \le 10^{-3}$ (ou divergência) e compare o ótimo empírico em cada $\eta$ contra $\beta^\star$ da :eqref:`eq_momentum-optimal` e $\beta_{\text{c}}(\lambda) = (1 - \sqrt{\eta\lambda})^2$.
   :exlabel:`ex_momentum-momentum-learning-rate-together`

<!--en:41e3027e-->
1. **Razão ruído-sinal da velocidade.** Para $\mathbf{g}_t = \mathbf{g} + \boldsymbol{\xi}_t$ com ruído i.i.d. de média zero e variância $\sigma^2$ por coordenada, mostre que $\mathbf{v}_t$ na :eqref:`eq_momentum` possui média estacionária $\mathbf{g}/(1-\beta)$ e variância estacionária $\sigma^2/(1-\beta^2)$, reduzindo a razão ruído-sinal da velocidade por $\sqrt{(1-\beta)/(1+\beta)}$.
   :exlabel:`ex_momentum-velocity-noise`

<!--en:1e1a713e-->
1. **Formas equivalentes do momento de Nesterov e estabilidade.**
    1. Mostre por indução que a forma de biblioteca $\mathbf{v}_t = \beta\mathbf{v}_{t-1} + \nabla f(\mathbf{y}_t)$, $\mathbf{y}_{t+1} = \mathbf{y}_t - \eta(\nabla f(\mathbf{y}_t) + \beta\mathbf{v}_t)$ produz exatamente as mesmas velocidades da :eqref:`eq_nesterov` com $\mathbf{y}_t = \mathbf{x}_t - \eta\beta\mathbf{v}_{t-1}$.
       :exlabel:`ex_momentum-two-forms-nesterov-momentum`
    1. Demonstre a partir da :eqref:`eq_momentum-recurrence` que ambas as raízes de $z^2 - (1 + \beta - \eta\lambda)z + \beta = 0$ situam-se estritamente dentro do círculo unitário para $0 \le \beta < 1$ se e somente se $0 < \eta\lambda < 2(1+\beta)$.
       :exlabel:`ex_momentum-stability`

<!--en:9dc3878e-->
1. **A forma de média móvel exponencial do momento.** Compare a :eqref:`eq_momentum` com a forma normalizada de EMA $\mathbf{m}_t = \beta\mathbf{m}_{t-1} + (1-\beta)\mathbf{g}_t$, $\mathbf{x}_{t+1} = \mathbf{x}_t - \alpha\mathbf{m}_t$ usada no Adam (:numref:`sec_adam`). Mostre que $\mathbf{m}_t = (1-\beta)\mathbf{v}_t$, de modo que ambas as trajetórias coincidem quando $\alpha = \eta/(1-\beta) = \eta_{\text{eff}}$.
   :exlabel:`ex_momentum-averaged-form`

<!--en:7487ec2a-->
1. [code] **Momento sob ruído de minilote em diferentes tamanhos de lote.** ●
    1. Em $f(x) = \frac{\lambda}{2}x^2$ com gradiente ruidoso $g_t = \lambda x_t + \xi_t$, compare a variância estacionária da iterada do SGD simples com tamanho de passo $\alpha$ contra o momento ($\beta = 0.9$) em $\eta = (1-\beta)\alpha$ para $\alpha\lambda \in \{0.05, 0.2\}$.
    1. Treine `d2l.FashionCNN` por $1{,}000$ passos nos tamanhos de lote $b \in \{32, 500, 6000\}$ com $\beta \in \{0, 0.9\}$ em igual passo efetivo $\eta/(1-\beta) = 0.2$; em seguida, varra $\eta$ em $b = 6000$ para verificar que o momento acelera o treinamento assim que o tamanho de lote é grande o suficiente para entrar no regime limitado por curvatura.
   :exlabel:`ex_momentum-momentum-under-minibatch-noise`

<!--en:e6b11b68-->
[Discussões](https://d2l.discourse.group/t/1070)

<!--en:3183d2d1-->
[Discussões](https://d2l.discourse.group/t/1071)

<!--en:93649e9b-->
Momento e Gradiente Acelerado de Nesterov<br>**recursão da velocidade · tamanho de passo efetivo · escala de tempo de memória · amortecimento crítico e aceleração √κ · avanço de Nesterov**

<!--en:67a6068e-->
::: {.slide title="Por Que a Descida de Gradiente sem Memória Sofre em Vales"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:f8aa5735-->
- **Gargalo $O(\kappa)$ sem memória:** em $f(\mathbf{x}) = 0.1x_1^2 + 2x_2^2$ ($\kappa = 20$), a descida de gradiente simples leva $47$ passos até $1\%$ de erro ($139$ passos até $10^{-6}$) porque ignora o alinhamento temporal dos gradientes:
  - **Ao longo do fundo plano ($x_1$):** os gradientes apontam **persistentemente na mesma direção**.
  - **Através das paredes íngremes ($x_2$):** os gradientes **alternam de sinal** a cada passo.

<!--en:f6ba3323-->
- **Ideia da bola pesada de Polyak (1964):** acumular uma soma de velocidades com decaimento exponencial para que os gradientes do fundo se reforcem e as oscilações das paredes se cancelem.

<!--en:cbe9da60-->
::: {.slide title="Momento da Bola Pesada: a Recursão da Velocidade"}

<!--en:90578f94-->
[Equações de Atualização]{.kicker}

<!--en:6eb13c6c-->
- **Atualização da velocidade ($\beta \in [0, 1)$, $\mathbf{v}_0 = \mathbf{0}$):**
  $$\mathbf{v}_t = \beta\,\mathbf{v}_{t-1} + \mathbf{g}_t, \qquad \mathbf{x}_{t+1} = \mathbf{x}_t - \eta\,\mathbf{v}_t$$

<!--en:e57229d9-->
- **Histórico geométrico desenrolado:**
  $$\mathbf{v}_t = \sum_{k=0}^{t-1} \beta^k \mathbf{g}_{t-k}$$

<!--en:6b6f9187-->
- **Analogia física:** uma bola pesada rolando ladeira abaixo em $f(\mathbf{x})$ com inércia $\beta$ e atrito viscoso $1 - \beta$ sobre uma janela de memória $\tau = \frac{1}{1-\beta}$.

<!--en:c0c59793-->
::: {.slide title="O Momento Estabiliza uma Taxa de Aprendizado Divergente (η = 0.6)"}

<!--en:06892055-->
[Trajetória no Vale]{.kicker}

<!--en:2751cbb9-->
- Em $\eta = 0.6 > 2/\lambda_2 = 0.5$, a descida de gradiente simples diverge violentamente através da parede íngreme porque $x_2$ é multiplicada por $1 - 4(0.6) = -1.4$ a cada passo ($1.4^{20} \approx 837$).

<!--en:c4df96af-->
- Adicionar momento da bola pesada com **$\beta = 0.5$** *exatamente* na mesma $\eta = 0.6$ amortece a oscilação transversal na parede e leva ambas as coordenadas para dentro de $1\%$ da origem em **$20$ passos**.

<!--en:28f1efb2-->
- **Paradoxo aparente:** somar gradientes passados aumenta o comprimento total do passo ao longo do fundo do vale — como isso *estabiliza* a parede íngreme ao mesmo tempo?

<!--en:7f9bd9ad-->
::: {.slide title="Amplificação Persistente vs. Cancelamento Alternado"}

<!--en:40756f41-->
[O Tamanho de Passo Efetivo]{.kicker}

<!--en:3e80f0a4-->
- **Modo persistente no fundo ($\mathbf{g}_{t-k} \approx \mathbf{g}$):** a soma geométrica $\sum_{k \ge 0}\beta^k = \frac{1}{1-\beta}$ gera passo efetivo **$\eta_{\text{eff}} = \frac{\eta}{1-\beta}$** ($1.2$ em $\eta=0.6, \beta=0.5$).

<!--en:69850254-->
- **Modo alternado na parede ($\mathbf{g}_{t-k} \approx (-1)^k\mathbf{g}$):** a soma alternada $\sum_{k \ge 0}(-\beta)^k = \frac{1}{1+\beta}$ amortece o passo para **$\eta_{\text{alt}} = \frac{\eta}{1+\beta}$** ($0.4 < 0.5$, estável).

<!--en:fe9c9156-->
- **Teto de estabilidade ampliado:** $\eta\lambda_{\max} < 2(1+\beta)$, destravando passos no fundo $\frac{1+\beta}{1-\beta}$ vezes maiores do que na descida de gradiente simples.

<!--en:5edae217-->
::: {.slide title="Como o Momento Amplia o Teto de Estabilidade"}

<!--en:d67b5088-->
[Estabilidade e Aceleração Máxima]{.kicker}

<!--en:b5beaac6-->
Como um modo com inversão de sinal $x_t \propto (-1)^t$ experimenta o tamanho de passo amortecido $\frac{\eta}{1+\beta}$, o limiar de estabilidade $\frac{\eta}{1+\beta}\lambda < 2$ sobe por um fator de $1 + \beta$:

<!--en:e9fabbcd-->
| Otimizador | Passo em modos alternados | Teto de estabilidade para curvatura $\lambda$ | Teto no vale ($\lambda_{\max} = 4$) | Maior passo estável no fundo $\eta_{\text{eff}}$ |

<!--en:5e33461b-->
| **Descida de gradiente simples ($\beta = 0$)** | $\eta$ | $\eta\lambda < 2$ | $\eta < 0.50$ | $0.50$ |

<!--en:a3595806-->
| **Momento da bola pesada ($\beta$)** | $\frac{\eta}{1 + \beta}$ | **$\eta\lambda < 2(1 + \beta)$** | $\eta < 0.75$ (em $\beta = 0.5$) | **$\frac{2(1+\beta)}{(1-\beta)\lambda_{\max}} = 1.50$** (em $\beta = 0.5$) |

<!--en:38ec5240-->
- Em $\beta = 0.5$, o momento pode dar um passo efetivo ao longo do fundo do vale até $\frac{1+\beta}{1-\beta} = 3\times$ maior do que o maior passo estável da descida de gradiente simples.

<!--en:eb90c4db-->
::: {.slide title="A Escala de Tempo de Memória e a Meia-Vida de β"}

<!--en:69562191-->
[Horizonte Exponencial]{.kicker}

<!--en:63e6d8af-->
- Como os pesos geométricos $1, \beta, \beta^2, \ldots$ somam $\frac{1}{1-\beta}$, a velocidade tira a média dos gradientes sobre uma **janela de memória** característica:
  $$\tau = \frac{1}{1 - \beta} \text{ steps}$$

<!--en:a0ba2b60-->
- **Meia-vida:** o peso $\beta^k$ de um gradiente cai para $0.5$ após $k_{1/2} = \frac{\ln 0.5}{\ln\beta} \approx 0.693\,\tau$ passos, e os primeiros $\tau$ passos concentram sempre $1 - \beta^{1/(1-\beta)} \approx 1 - e^{-1} \approx 63\text{--}75\%$ do peso total.

<!--en:1aa8dffe-->
- Elevar $\beta$ de $0.9 \to 0.99$ amplia tanto $\tau$ quanto $\eta_{\text{eff}}$ **dez vezes** ($10 \to 100$ passos).

<!--en:02b8cece-->
::: {.slide title="Momento sob Ruído de Minilote: Mesmo Piso de Ruído"}

<!--en:9ba355d1-->
[Interação com o Ruído Estocástico]{.kicker}

<!--en:600f704d-->
- **Impulso integrado de um único chute de ruído $\boldsymbol{\xi}_t$:** persiste em $\mathbf{v}_{t+k}$ com peso $\beta^k$, contribuindo com um deslocamento total acumulado de:
  $$-\eta\,(1 + \beta + \beta^2 + \cdots)\,\boldsymbol{\xi}_t = -\frac{\eta}{1 - \beta}\,\boldsymbol{\xi}_t = -\eta_{\text{eff}}\,\boldsymbol{\xi}_t$$

<!--en:bd79a7bc-->
- **Sem redução gratuita da bola de ruído em igual $\eta_{\text{eff}}$:** o momento espalha cada chute de ruído por $\tau = \frac{1}{1-\beta}$ passos, acomodando-se na mesma variância estacionária do SGD simples com tamanho de passo $\eta_{\text{eff}}$.

<!--en:4b82e2b8-->
- **Regra de ajuste:** ao ativar $\beta = 0.9$ em uma execução limitada por ruído, reduza $\eta$ por $1 - \beta = 0.1$.

<!--en:f346caa3-->
::: {.slide title="Aceleração Quadrática Ótima: de O(κ) para O(√κ)"}

<!--en:b8b673ae-->
[Lei de Aceleração de Polyak]{.kicker}

<!--en:e23f921f-->
- **Ajuste ótimo de Polyak (1964):**
  $$\eta^\star = \frac{4}{\left(\sqrt{\lambda_{\max}} + \sqrt{\lambda_{\min}}\right)^2}, \qquad \beta^\star = \left(\frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1}\right)^2$$

<!--en:f4d030ad-->
- **De $O(\kappa)$ para $O(\sqrt{\kappa})$ passos:** a contração melhora de $\frac{\kappa-1}{\kappa+1} \approx 1 - \frac{2}{\kappa}$ (descida simples) para **$\sqrt{\beta^\star} = \frac{\sqrt{\kappa}-1}{\sqrt{\kappa}+1} \approx 1 - \frac{2}{\sqrt{\kappa}}$** ($37\times$ menos passos em $\kappa = 1{,}400$).

<!--en:6a7365e2-->
- **Por que $\sqrt{\beta}$?** Para $\beta \ge \beta_{\text{c}}(\lambda) = (1-\sqrt{\eta\lambda})^2$, as raízes características $z_1, z_2$ são complexas conjugadas com $z_1 z_2 = \beta \implies |z| = \sqrt{\beta}$.

<!--en:235f7ca8-->
::: {.slide title="Recorrência de Segunda Ordem e a Lei √β das Raízes Complexas"}

<!--en:8a09bacf-->
[Por Que a Contração Equivale a √β]{.kicker}

<!--en:b5780800-->
Por que *todos* os automodos intermediários contraem exatamente à mesma taxa $\sqrt{\beta^\star}$ independentemente de sua curvatura $\lambda$?

<!--en:72a44218-->
- Ao longo de um autovetor de curvatura $\lambda$ ($g_t = \lambda x_t$), substituir $\eta v_{t-1} = x_{t-1} - x_t$ em $x_{t+1} = x_t - \eta(\beta v_{t-1} + \lambda x_t)$ gera uma recorrência linear de segunda ordem:
  $$x_{t+1} - (1 + \beta - \eta\lambda)\,x_t + \beta\,x_{t-1} = 0$$

<!--en:ca33077d-->
- **Polinômio característico:** testar $x_t = z^t$ fornece $z^2 - (1 + \beta - \eta\lambda)z + \beta = 0$, cujas duas raízes satisfazem a fórmula do produto de Girard **$z_1 z_2 = \beta$**.

<!--en:28a82da9-->
- **O regime complexo conjugado:** sempre que o discriminante $\Delta = (1 + \beta - \eta\lambda)^2 - 4\beta \le 0$ (o que vale para todo $\beta \ge \beta_{\text{c}}(\lambda) = (1 - \sqrt{\eta\lambda})^2$), as raízes $z_1, z_2 = z_1^*$ são complexas conjugadas de mesmo módulo:
  $$|z_1| = |z_2| = \sqrt{z_1 z_2} = \sqrt{\beta}$$

<!--en:e212d813-->
::: {.slide title="Modos Superamortecidos, Criticamente Amortecidos e Subamortecidos"}

<!--en:688a5219-->
[Geometria do Amortecimento Crítico]{.kicker}

<!--en:17ef1ef4-->
- **Três regimes de amortecimento para um modo de curvatura $\lambda$:**
  - **Superamortecido ($\beta < \beta_{\text{c}}$):** duas raízes reais distintas; a maior raiz rasteja lentamente rumo a zero sem oscilar.
  - **Criticamente amortecido ($\beta = \beta_{\text{c}} = (1 - \sqrt{\eta\lambda})^2$):** as raízes colidem em $z_1 = z_2 = \sqrt{\beta_{\text{c}}}$, proporcionando a contração mais rápida possível para esse modo.
  - **Subamortecido ($\beta > \beta_{\text{c}}$):** raízes complexas oscilam e decaem com envoltória $\sqrt{\beta}$.

<!--en:b6822252-->
- **O ajuste ótimo de Polyak $(\eta^\star, \beta^\star)$** iguala os limiares críticos de $\lambda_{\min}$ e $\lambda_{\max}$: $(1 - \sqrt{\eta^\star\lambda_{\min}})^2 = (\sqrt{\eta^\star\lambda_{\max}} - 1)^2 = \beta^\star$.

<!--en:6cf99f82-->
::: {.slide title="Verificação Quantitativa no Vale com κ = 20"}

<!--en:adf60e20-->
[40 Passos vs. 139 Passos]{.kicker}

<!--en:64d83061-->
- Em nosso vale ($\lambda_1 = 0.2, \lambda_2 = 4.0, \kappa = 20$):
  - O ajuste ótimo fornece $\eta^\star \approx 0.668$ e $\beta^\star \approx 0.403$.
  - O fator de contração por passo cai de $0.905$ (descida simples) para $\sqrt{\beta^\star} \approx 0.635$.
  - Os passos para atingir erro relativo de $10^{-6}$ caem **$3.5\times$**, de **$139$ passos para $40$ passos**.

<!--en:72f9cc3a-->
::: {.slide title="Oscilação Subamortecida Quando β Excede o Amortecimento Crítico"}

<!--en:6c368af7-->
[Risco de Ultrapassagem]{.kicker}

<!--en:287e88b7-->
- O que acontece se definirmos $\beta = 0.8$ em $\eta = 0.3$ — bem acima dos limiares de amortecimento crítico de ambas as coordenadas ($\beta_{\text{c}}(\lambda_1) = 0.57, \beta_{\text{c}}(\lambda_2) = 0.01$)?

<!--en:aec81681-->
- Ambas as coordenadas situam-se fundo no regime subamortecido de raízes complexas com módulo $\sqrt{0.8} \approx 0.894$ (apenas ligeiramente mais rápido que o $0.905$ da descida simples).

<!--en:09ac7d43-->
- Como a velocidade lembra $\tau = \frac{1}{1-0.8} = 5$ passos de empuxo ladeira abaixo, a iterada ultrapassa a origem e oscila de um lado para o outro em ambos os eixos.

<!--en:8ff6b868-->
::: {.slide title="Dois Regimes em Dados Reais: Curvatura vs. Ruído"}

<!--en:eb9c79b3-->
[Teste Empírico no Fashion-MNIST]{.kicker}

<!--en:5c602bb3-->
Nossa teoria prevê dois resultados contrastantes ao comparar $\beta = 0$ e $\beta = 0.9$ no Fashion-MNIST:

<!--en:7e278928-->
- **1. Limitado por curvatura (regressão softmax em lote completo, $b = 60{,}000$):** gradientes exatos, covariância de pixels mal condicionada. Adicionar $\beta = 0.9$ eleva o passo efetivo ótimo em $32\times$ ($\eta_{\text{eff}}: 0.125 \to 4.0$) e corta os passos até a perda $0.5$ em **$6.25\times$** ($625 \to 100$ passos).

<!--en:19986031-->
- **2. Limitado por ruído (`FashionCNN`, lote pequeno $b = 32$):** a $\eta$ ótima cai $\sim 10\times$ ($0.2 \to 0.02$) para preservar $\eta_{\text{eff}} = \frac{\eta}{1-\beta}$, terminando com contagens de passos e perdas comparáveis.

<!--en:ead647db-->
::: {.slide title="Gradiente Acelerado de Nesterov: Correção por Avanço"}

<!--en:f3f0260d-->
[Amortecimento Antecipatório]{.kicker}

<!--en:8081036d-->
- Por que o momento da bola pesada subamortecido ultrapassou o mínimo? Porque avaliou $\nabla f(\mathbf{x}_t)$ na posição atual em vez de onde o passo de momento $-\eta\beta\mathbf{v}_{t-1}$ estava prestes a levá-lo.

<!--en:8ada0986-->
- O **momento de Nesterov (1983)** avalia o gradiente no **ponto de avanço** $\tilde{\mathbf{x}}_t = \mathbf{x}_t - \eta\beta\,\mathbf{v}_{t-1}$:
  $$\mathbf{v}_t = \beta\,\mathbf{v}_{t-1} + \nabla f(\mathbf{x}_t - \eta\beta\,\mathbf{v}_{t-1})$$

<!--en:3036a06c-->
- Avaliar a curvatura no ponto de avanço freia a velocidade *antes* que a ultrapassagem ocorra e, com o cronograma $\beta_t = (t-1)/(t+2)$, atinge a taxa ótima $O(1/t^2)$ em funções convexas suaves gerais.

<!--en:3af6bc90-->
::: {.slide title="O Avanço de Nesterov Suprime a Oscilação Subamortecida"}

<!--en:3f8bb317-->
[Bola Pesada vs. Nesterov]{.kicker}

<!--en:d454abae-->
- Executar o momento de Nesterov exatamente nos mesmos hiperparâmetros subamortecidos ($\eta = 0.3, \beta = 0.8$) no vale demonstra amortecimento antecipatório imediato:
  - A oscilação na parede íngreme ao longo de $x_2$ decai para $|x_2| < 10^{-4}$ em $20$ passos (contra $-0.25$ na bola pesada).
  - A ultrapassagem longitudinal ao longo de $x_1$ cai quase pela metade.

<!--en:48251e3d-->
- Na prática, $\beta = 0.9$ (com bola pesada ou avanço de Nesterov) é um padrão consolidado, ajustado via $\eta_{\text{eff}} = \frac{\eta}{1-\beta}$.

<!--en:60ba1718-->
::: {.slide title="Teste de Conceitos: Passo Efetivo, Escalas de Tempo e √κ"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:5cce3512-->
Calcule a resposta quantitativa para cada cenário de momento:

<!--en:44281f24-->
1. **Ajustando $\eta$ ao alterar $\beta$:** uma execução de SGD em minilotes treina bem em $\eta = 0.02$ com $\beta = 0.9$. Se você elevar o momento para $\beta = 0.98$, qual taxa de aprendizado $\eta$ preserva o tamanho de passo efetivo $\eta_{\text{eff}}$ e a bola estacionária de ruído, e como muda a janela de memória $\tau$?

<!--en:0e4a1be0-->
2. **Aceleração por $\sqrt{\kappa}$:** para uma forma quadrática com número de condicionamento $\kappa = 10{,}000$, qual é o momento ótimo $\beta^\star$ e por qual fator o momento ótimo reduz os passos necessários para encolher o erro em $10^{-2}$ em comparação à descida de gradiente simples ótima?

<!--en:9b831269-->
3. **Transição com o tamanho de lote:** por que adicionar $\beta = 0.9$ reduziu a contagem de passos em $6\times$ na regressão softmax em lote completo ($b = 60{,}000$), mas não em `FashionCNN` com $b = 32$?

<!--en:a5a47016-->
::: {.slide title="Teste de Conceitos: Passo Efetivo, Escalas de Tempo e √κ (Respostas)"}

<!--en:929b7671-2-->
[Verifique Seu Entendimento]{.kicker}

<!--en:557b98b6-->
**Respostas:**

<!--en:50b29342-->
1. Em $\beta = 0.9$, temos $\eta_{\text{eff}} = \frac{0.02}{1 - 0.9} = 0.2$ e $\tau = 10$ passos. Em $\beta = 0.98$ ($1 - \beta = 0.02$), manter $\eta_{\text{eff}} = 0.2$ exige **$\eta = 0.2 \times 0.02 = 0.004$** ($5\times$ menor), enquanto a janela de memória amplia-se **$5\times$, de $10 \to 50$ passos**.

<!--en:b4b6c3b9-->
2. Como $\sqrt{\kappa} = 100$, temos **$\beta^\star = (99/101)^2 \approx 0.9608$**, reduzindo a contagem necessária de passos por **$\frac{\kappa}{\sqrt{\kappa}} = \sqrt{\kappa} = 100\times$** ($\approx 230$ passos vs. $23{,}000$ passos).

<!--en:0dedd414-->
3. Em $b = 32$, o treinamento é **limitado por ruído** ($b \ll b_{\text{crit}}$), de modo que $\eta_{\text{eff}}$ é limitado pela bola de ruído; em lote completo ($b = 60{,}000$), o ruído de gradiente é nulo e o treinamento é **limitado por curvatura**, destravando o $\eta_{\text{eff}}$ $32\times$ maior do momento.

<!--en:5126529b-->
::: {.slide title="Resumo: Momento da Bola Pesada e de Nesterov"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:0382e49d-->
| Conceito / regra | Expressão matemática | Propriedade-chave | Diretriz prática |

<!--en:90440225-->
| **Velocidade da bola pesada** | $\mathbf{v}_t = \beta\mathbf{v}_{t-1} + \mathbf{g}_t,\; \mathbf{x}_{t+1} = \mathbf{x}_t - \eta\mathbf{v}_t$ | Desenrola-se em $\sum_{k=0}^{t-1} \beta^k \mathbf{g}_{t-k}$ | Padrão $\beta = 0.9$; adiciona 1 buffer de estado por parâmetro |

<!--en:71cf2ec9-->
| **Passo efetivo e janela** | $\eta_{\text{eff}} = \frac{\eta}{1-\beta},\quad \tau = \frac{1}{1-\beta}$ | Amortece passos alternados para $\frac{\eta}{1+\beta}$; teto $\eta\lambda < 2(1+\beta)$ | Escalone $\eta \propto (1-\beta)$ ao mudar $\beta$ sob ruído |

<!--en:ce449060-->
| **Amortecimento crítico e $\sqrt{\kappa}$** | $\beta_{\text{c}}(\lambda) = (1 - \sqrt{\eta\lambda})^2,\; \rho^\star = \frac{\sqrt{\kappa}-1}{\sqrt{\kappa}+1}$ | Raízes complexas para $\beta \ge \beta_{\text{c}}$ têm módulo $|z| = \sqrt{\beta}$ | Reduz a complexidade sob curvatura de $O(\kappa)$ para $O(\sqrt{\kappa})$ |

<!--en:fc134325-->
| **Avanço de Nesterov** | $\mathbf{v}_t = \beta\mathbf{v}_{t-1} + \nabla f(\mathbf{x}_t - \eta\beta\mathbf{v}_{t-1})$ | Avalia a curvatura na posição prevista $\tilde{\mathbf{x}}_t$ | Suprime oscilações subamortecidas; forma a base do Muon (§{sec_muon}) |
