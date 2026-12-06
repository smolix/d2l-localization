<!--en:5710f2e9-->
# Cronogramas

<!--en:4abce262-->
Ao longo das seções anteriores, mantivemos a taxa de aprendizado $\eta$ constante durante o treinamento — e observamos por duas vezes por que um tamanho de passo fixo é subótimo. Sob o SGD em minilotes (:numref:`sec_sgd`), uma taxa de aprendizado constante aprisiona a iterada em uma bola de ruído estacionária de variância $O(\eta\sigma^2 / \lambda)$: cortar $\eta$ pela metade reduz pela metade o piso de ruído, mas dobra os passos transitórios necessários para alcançá-lo. Sob otimizadores normalizados como o AdamW (:numref:`sec_adam`) e o Muon (:numref:`sec_muon`), a magnitude da atualização permanece $O(\eta)$ mesmo quando o gradiente aproxima-se de zero, impedindo que a iterada se acomode em um mínimo até que $\eta$ seja reduzida.

<!--en:d8330be0-->
Receitas modernas de treinamento resolvem essa contrapartida com um **cronograma de taxa de aprendizado** $\eta_t$ que varia ao longo dos passos $t = 0, \ldots, T-1$. Quase todo cronograma contemporâneo combina duas fases: uma rampa inicial de **aquecimento** partindo do zero até uma taxa de aprendizado de pico $\eta_0$, seguida por uma fase de **decaimento** rumo a zero. Nesta seção, analisamos primeiro o decaimento da taxa de aprendizado no vale quadrático ruidoso em função de duas grandezas — o **orçamento acumulado de taxa de aprendizado** $B_T = \sum_{t=0}^{T-1}\eta_t$ e a **taxa de aprendizado terminal** $\eta_T$. Em seguida, comparamos os cronogramas constante, por cosseno e aquecimento–estável–decaimento (WSD) em `TinyLM`, demonstramos por que o aquecimento linear evita instabilidades nos primeiros passos em taxas de pico elevadas e mostramos como ramificar fases curtas de decaimento a partir de um platô de taxa constante produz pontos de verificação competitivos em múltiplos horizontes de treinamento.

<!--en:3164e2fa-->
## Decaimento da Taxa de Aprendizado no Vale Ruidoso

<!--en:a753909b-->
Considere uma única coordenada do vale quadrático com curvatura $\lambda > 0$ e ruído de gradiente de média zero $\xi_t$ e variância $\sigma^2$ sob tamanhos de passo variáveis no tempo $\eta_t$:

<!--en:189ec525-->
Ao longo de $t$ passos, a média determinística contrai por $\prod_{s < t}(1 - \eta_s\lambda) \approx e^{-\lambda B_t}$, em que

<!--en:479420d8-->
é o **orçamento acumulado de taxa de aprendizado** (a área sob a curva da taxa de aprendizado até o passo $t$). Desde que $\eta_t$ varie lentamente ao longo da janela local de relaxação $1/(\eta_t\lambda)$, a variância acompanha a bola de ruído instantânea $\eta_t\sigma^2 / (2\lambda)$, fornecendo a decomposição do erro quadrático médio

<!--en:43f5eb09-->
A :eqref:`eq_scheduler-bias-noise` destaca os dois requisitos sobre qualquer cronograma de horizonte finito ao longo de $T$ passos:

<!--en:486172f7-->
1. **Orçamento acumulado suficiente $B_T$:** o orçamento total $B_T = \sum_{t=0}^{T-1}\eta_t$ deve ser grande o bastante para que o viés inicial $e^{-2\lambda_{\min} B_T} x_0^2$ desapareça ao longo da direção mais plana.

<!--en:37db9dbb-->
2. **Taxa de aprendizado terminal pequena $\eta_T$ com orçamento restante suficiente:** a taxa terminal $\eta_T$ deve decair rumo a zero de forma suficientemente lenta para que o ruído injetado em passos intermediários $s$ seja contraído pelo orçamento restante $R_s = \sum_{u=s}^{T-1}\eta_u \gtrsim 1/\lambda_{\min}$.

<!--en:239590c3-->
Três famílias clássicas de cronogramas paramétricos são o decaimento constante por partes (em degraus), o decaimento exponencial e o decaimento polinomial:

<!--en:e01b7652-->
com fator de decaimento $\gamma \in (0, 1)$, escala de tempo $\tau > 0$ e expoente $\alpha > 0$. Simular $1{,}000$ execuções independentes do SGD no vale $f(\mathbf{x}) = 0.1 x_1^2 + 2 x_2^2$ ao longo de $T = 3{,}000$ passos ilustra como o orçamento acumulado $B_T$ e a taxa terminal $\eta_T$ governam a convergência — e por que um decaimento exponencial rápido demais congela o ruído:

<!--en:4f317f74-->
A taxa constante ($\eta = 0.1$) estabiliza em sua bola de ruído estacionária ($0.25 + 0.016 \approx 0.27$). Os decaimentos polinomiais com $\alpha = 1/2$ ($\eta_T \approx 0.036$) e $\alpha = 1$ ($\eta_T \approx 0.0033$) acompanham a :eqref:`eq_scheduler-bias-noise` até $0.09\text{--}0.10$ e $0.011\text{--}0.012$, respectivamente. Em contraste, o decaimento exponencial ($\gamma = 0.98$) atinge uma taxa terminal de $10^{-27}$ e, ainda assim, congela em um erro quadrático médio de $0.12\text{--}0.13$: como seu orçamento restante após o passo $s$ é apenas $R_s \approx \eta_s / (1-\gamma) = 50\eta_s$, o ruído injetado a partir de $\eta_s \lesssim 0.1$ ($R_s \lambda_1 \lesssim 1$) nunca chega a ser contraído, deixando uma variância congelada de $(1-\gamma)\sigma^2 / (4\lambda_1^2) = 0.125$ (Exercício :exref:`ex_scheduler-frozen-noise`).

<!--en:e3170ea4-->
## Perfis de Decaimento em um Modelo de Linguagem

<!--en:6259c3db-->
Em um orçamento fixo de passos $T$, dois perfis de decaimento dominam o aprendizado profundo moderno:

<!--en:45f3cabb-->
* **Decaimento por cosseno** :cite:`Loshchilov.Hutter.2016`, que segue meia onda de cosseno desde a taxa de pico $\eta_0$ em $t = 0$ até a taxa terminal $\eta_T$ em $t = T$:
  $$
  \eta_t = \eta_T + \frac{\eta_0 - \eta_T}{2}\left(1 + \cos\frac{\pi t}{T}\right).
  $$
  :eqlabel:`eq_scheduler-cosine`
  Quando $\eta_T = 0$, o decaimento por cosseno possui orçamento acumulado $B_T = \frac{1}{2}\eta_0 T$ (metade do orçamento de uma taxa constante $\eta_0$).

<!--en:0c893ccf-->
* **Estável–então–decaimento (decaimento linear tardio)**, que mantém a taxa de pico $\eta_0$ constante até o passo $t_{\text{decay}}$ (aqui $0.8\,T = 1{,}600$) e depois decai linearmente até $0$ nos $20\%$ finais do treinamento, preservando $90\%$ do orçamento da taxa constante ($B_T = 0.9\,\eta_0 T$) sem deixar de terminar em $\eta_T = 0$.

<!--en:5d67e08d-->
Para comparar os cronogramas constante, por cosseno e estável–então–decaimento ($\eta_0 = 3 \times 10^{-3}, T = 2{,}000$) com o AdamW ($\lambda = 0$) em `TinyLM`, carregamos primeiro `WikiText103` e definimos o construtor de modelo `tiny_lm(seed)` e o encapsulador de otimizador agendado `adamw(model, schedule)`:

<!--en:a5249acd-->
Em seguida, definimos as funções de cronograma `constant`, `cosine` e `stable_decay` (que mantém $\eta_0$ até `decay_start=1600` antes de decair linearmente até zero em $T = 2{,}000$), juntamente com o encapsulador de rampa linear `warmup`:

<!--en:ad966520-->
Treinamos agora `TinyLM` sob cada um dos três perfis de decaimento em duas sementes, registrando o orçamento acumulado $B_T$ e a perda de validação no passo $1{,}500$ (antes do início do decaimento tardio) e no passo $2{,}000$:

<!--en:1cc804ed-->
No passo $1{,}500$, o decaimento por cosseno lidera porque sua taxa de aprendizado já caiu para $15\%$ do pico, amortecendo oscilações de alta frequência. Contudo, entre os passos $1{,}600$ e $2{,}000$, quando `stable_decay` reduz linearmente $\eta_t \to 0$, sua perda despenca em $\sim 0.10$ nats — terminando $0.05\text{--}0.06$ nats abaixo do cronograma constante e $\sim 0.05$ nats à frente do decaimento por cosseno, que contou com apenas metade do orçamento acumulado de deslocamento ($B_T = 3.0$ vs. $5.4$). Observe que comparar pontos de verificação antes da conclusão do decaimento da taxa de aprendizado pode inverter a classificação real ao final do treinamento :cite:`Wen.Hall.Ma.ea.2025`.

<!--en:efe37dc7-->
## Aquecimento da Taxa de Aprendizado

<!--en:856a410f-->
Enquanto o decaimento acomoda a iterada ao final do treinamento, o **aquecimento da taxa de aprendizado** estabiliza os passos iniciais elevando $\eta_t$ linearmente de $0$ até $\eta_0$ ao longo de $W$ passos (tipicamente $1\%\text{--}5\%$ de $T$).

<!--en:97a923be-->
Por que o aquecimento é necessário? Primeiro, sob o Adam (:numref:`sec_adam`), o passo $1$ move cada coordenada de $\pm\eta_0$ com base em um único minilote, antes que a média de momento $\mathbf{m}_t$ e a média de segundo momento $\mathbf{v}_t$ tenham acumulado estatísticas de múltiplos lotes. Em `TinyLM`, no qual as matrizes lineares iniciais de pesos têm $\text{RMS}(\mathbf{W}_0) \approx 0.045$, uma partida a frio em $\eta_0 = 0.03$ altera cada peso em $\sim 67\%$ de sua magnitude inicial logo no passo $1$, corrompendo a inicialização e fazendo a execução estagnar perto de $2.8$ nats. Segundo, como mostrado na :numref:`subsec_gd-edge-of-stability`, elevar gradualmente $\eta_t$ abaixa progressivamente o teto de nitidez ($2/\eta_t$ na descida de gradiente, cerca de $38/\eta_t$ sobre a nitidez pré-condicionada no Adam), guiando a rede para uma região plana capaz de tolerar a taxa de aprendizado de pico :cite:`Goyal.Dollar.Girshick.ea.2017,Kalra.Barkeshli.2024`.

<!--en:5d7ef394-->
Adicionar uma rampa linear de $20$ passos (`warmup(peak, 20)`, apenas $1\%$ da execução de $2{,}000$ passos) limita a variação relativa inicial dos pesos a cerca de $10\%$ e resgata o treinamento em $\eta_0 = 0.03$, reduzindo a perda final de validação em cerca de um nat inteiro. Para medir passo a passo a mudança nos pesos, `linear_weights` extrai as matrizes de pesos 2D fora dos embeddings de `TinyLM`:

<!--en:e5bf3f66-->
Usando `relative_change` para calcular $\|\Delta\mathbf{W}\|_{\text{RMS}} / \|\mathbf{W}\|_{\text{RMS}}$ nos passos $1, 5, 20,$ e $100$, comparamos uma partida a frio em $\eta_0 = 0.03$ contra um aquecimento linear de $20$ passos ao longo de $2{,}000$ passos:

<!--en:8b0d4a42-->
## Aquecimento–Estável–Decaimento (WSD) e Ramificação de Pontos de Verificação

<!--en:d22546de-->
O decaimento por cosseno da :eqref:`eq_scheduler-cosine` exige fixar o horizonte total de passos $T$ antes do passo $1$: pontos de verificação intermediários ainda estão sob taxas de aprendizado elevadas, e estender o treinamento além de $T$ requer reiniciar ou emendar cronogramas. Combinar um aquecimento curto com um platô constante na taxa de pico e um decaimento final curto produz o cronograma **aquecimento–estável–decaimento (WSD)** :cite:`Hu.Tu.Han.ea.2024,Hagele.Bakouch.Kosson.ea.2024`.

<!--en:44746d67-->
Geometricamente, :citet:`Wen.Li.Wang.ea.2024` modelam a trajetória do WSD por uma paisagem de **vale fluvial** (:numref:`fig_opt_river_valley`): durante o platô de taxa alta, a iterada oscila entre as paredes transversais íngremes enquanto avança rapidamente ao longo do leito longitudinal plano do rio; o decaimento final curto amortece as oscilações transversais (que possuem grande curvatura $\lambda_{\text{steep}}$ e, portanto, requerem apenas um pequeno orçamento restante $R \gtrsim 1/\lambda_{\text{steep}}$) e deposita a iterada diretamente no fundo do vale.

<!--en:a21ee9d1-->
![A geometria de vale fluvial do cronograma aquecimento–estável–decaimento (WSD): o platô alto e constante avança rapidamente rio abaixo enquanto oscila entre paredes transversais íngremes, e uma ramificação curta de decaimento acomoda-se depressa no fundo do vale.](../img/mdl-opt-river-valley.svg)

<!--en:95837b38-->
### Ramificando a Partir do Platô

<!--en:925a34f3-->
Como a fase de platô independe do horizonte-alvo $T$, podemos manter uma única execução contínua em platô e **ramificar** um resfriamento linear curto ($250$ passos) a partir de qualquer ponto de verificação. Primeiro, `branch(model, optimizer, schedule)` clona tanto os pesos do modelo quanto os buffers de momentos do AdamW $(\mathbf{m}_t, \mathbf{v}_t)$ para prosseguir sob um `schedule` de resfriamento:

<!--en:f004487e-->
Executamos agora um platô de taxa constante de $2{,}000$ passos em `TinyLM`, abrimos ramificações de decaimento linear de $250$ passos nos passos $500, 1{,}000,$ e $1{,}500$, e comparamos a ramificação dos passos $1{,}000 \to 1{,}250$ contra uma execução dedicada de $1{,}250$ passos planejada do zero:

<!--en:ae937b7c-->
Toda ramificação de resfriamento reduz acentuadamente a perda de validação abaixo do platô em curso ($0.05\text{--}0.06$ nats nos passos $1{,}250$ e $1{,}750$), e a ramificação nos passos $1{,}000 \to 1{,}250$ iguala uma execução dedicada de $1{,}250$ passos planejada do zero — entregando modelos finalizados em três horizontes de treinamento com $2{,}250$ passos totais em vez de $3{,}750$.

<!--en:30ac03ff-->
## Resumo

<!--en:96185357-->
Um cronograma de taxa de aprendizado $\eta_t$ é governado pelo seu **orçamento acumulado de taxa de aprendizado** $B_T = \sum_{t=0}^{T-1}\eta_t$, que define o quanto a iterada avança ao longo das direções planas, e pela sua **taxa de aprendizado terminal** $\eta_T$, que determina o piso final de ruído desde que o orçamento restante $R_s \gtrsim 1/\lambda$ decaia devagar o suficiente para amortecer o ruído anterior. Em `TinyLM`, reduzir a taxa de aprendizado a zero ao final do treinamento elimina a oscilação de passo $O(\eta)$ do AdamW com taxa constante e reduz a perda de validação em $0.05\text{--}0.06$ nats. O **aquecimento linear** ao longo dos primeiros $1\%\text{--}5\%$ dos passos evita saltos iniciais exagerados do Adam antes que $(\mathbf{m}_t, \mathbf{v}_t)$ se estabilizem e mantém a trajetória abaixo do teto de nitidez. Por fim, o cronograma **aquecimento–estável–decaimento (WSD)** sustenta $\eta_0$ constante após o aquecimento e decai apenas nos $10\%\text{--}20\%$ finais dos passos, preservando cerca de $90\%$ do orçamento de deslocamento e permitindo abrir ramificações curtas de resfriamento a partir de qualquer ponto de verificação intermediário.

<!--en:2294243a-->
## Exercícios

<!--en:e4d528b8-->
1. [code] **Ruído congelado sob decaimento exponencial.** Sob $\eta_s = \eta_0\gamma^s$ com orçamento restante $R_s \approx \eta_s/(1-\gamma)$, integre $\sum_{s} \eta_s^2 \sigma^2 e^{-2\lambda R_s}$ para mostrar que a variância assintótica congelada ao longo da curvatura $\lambda$ vale $(1-\gamma)\sigma^2 / (4\lambda^2)$ quando $2\lambda\eta_0 \gg 1-\gamma$. Verifique essa previsão com `sgd_valley` para $\gamma \in \{0.98, 0.99, 0.995\}$.
   :exlabel:`ex_scheduler-frozen-noise`

<!--en:b48ecab0-->
1. [code] **Decaimento constante por partes em degraus.** Use a :eqref:`eq_scheduler-bias-noise` para projetar um cronograma constante por partes de $3$ estágios ao longo de $3{,}000$ passos em `sgd_valley` e compare sua distância quadrática média final contra o decaimento polinomial com $\alpha = 1$ (cerca de $0.01$).
   :exlabel:`ex_scheduler-step-decay`

<!--en:e52cc944-->
1. [code] **Cronogramas com o mesmo orçamento acumulado $B_T$ e mesma taxa terminal $\eta_T$.** ● Compare o decaimento linear em todo o horizonte $\eta_t = \eta_0(1 - t/T)$ e o decaimento por cosseno da :eqref:`eq_scheduler-cosine` com $\eta_T = 0$ (ambos com $B_T = \eta_0 T / 2$ e $\eta_T = 0$) em `sgd_valley` ($\eta_0 = 0.4, T = 3{,}000$), e explique por que o decaimento por cosseno termina em uma distância terminal menor comparando seus orçamentos restantes $R_t$ perto de $t \approx T$.
   :exlabel:`ex_scheduler-same-two-numbers`

<!--en:f989084b-->
1. [code] **Duração do aquecimento e máxima taxa de pico tolerável.** ● Em `TinyLM`, varie o comprimento do aquecimento linear sobre $W \in \{2, 5, 10, 20, 50\}$ passos com $\eta_0 = 0.03$, compare o mínimo aquecimento estável contra a janela de primeiro momento do Adam $1/(1-\beta_1) = 10$, e determine o quanto um aquecimento de $20$ passos eleva a máxima taxa de aprendizado de pico treinável $\eta_0$.
   :exlabel:`ex_scheduler-warmup-length`

<!--en:f1e21689-->
[Discussões](https://d2l.discourse.group/t/1080)

<!--en:88321651-->
[Discussões](https://d2l.discourse.group/t/1081)

<!--en:f7595d76-->
Cronogramas de Taxa de Aprendizado: Aquecimento, Decaimento por Cosseno e WSD<br>**orçamento acumulado B_T e taxa terminal η_T · ruído congelado · aquecimento linear · decaimento por cosseno · aquecimento–estável–decaimento e ramificação**

<!--en:af70dffc-->
::: {.slide title="Por Que a Taxa de Aprendizado Deve Subir no Início e Cair no Final"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:5b00265b-->
- **Risco inicial ($t = 1..W$):** sob o AdamW em partida a frio, o passo 1 move cada coordenada de $\pm\eta_0$ a partir de um único minilote ruidoso antes que $(\mathbf{m}_t, \mathbf{v}_t)$ sejam preenchidos e antes de entrar em uma bacia plana ($\lambda_{\max} \le 2/\eta_0$).

<!--en:2ee9820c-->
- **Risco final ($t \to T$):** $\eta_0$ constante aprisiona o SGD em uma bola de ruído $\frac{\eta\sigma^2}{2\lambda b}$ e força o AdamW/Muon a continuar dando passos $O(\eta_0)$.

<!--en:3738bb95-->
- **Solução via cronograma:** suba linearmente $0 \to \eta_0$, sustente um alto platô de deslocamento $B_T$ e reduza $\eta_T \to 0$.

<!--en:315c4ec0-->
::: {.slide title="Decomposição Viés–Variância sob um Cronograma η_t"}

<!--en:61faab46-->
[Modelo Analítico no Vale Ruidoso]{.kicker}

<!--en:2c7a5d93-->
- **Recursão quadrática ruidosa variável no tempo:**
  $$\mathbb{E}\big[x_t^2\big] \approx \underbrace{e^{-2\lambda B_t}\,x_0^2}_{\text{Travel term}} + \underbrace{\frac{\eta_t\,\sigma^2}{2\lambda}}_{\text{Noise ball}}, \quad B_t = \sum_{s=0}^{t-1} \eta_s$$

<!--en:929499f2-->
- **Orçamento acumulado $B_T = \sum_{t<T} \eta_t$:** a área sob a curva da taxa de aprendizado apaga o viés inicial exponencialmente como $e^{-2\lambda B_T}$.

<!--en:a39bd6bc-->
- **Taxa terminal $\eta_T$:** define o piso final de ruído $\frac{\eta_T\sigma^2}{2\lambda}$, desde que $\eta_t$ decaia suficientemente devagar ($R_s \gtrsim 1/\lambda_{\min}$).

<!--en:254fb9ec-->
::: {.slide title="Famílias Clássicas de Decaimento Paramétrico e Seus Orçamentos"}

<!--en:55a6f810-->
[Quatro Cronogramas no Vale]{.kicker}

<!--en:569ed923-->
- Comparando quatro cronogramas ao longo de $T = 3{,}000$ passos no vale ruidoso ($\lambda_1 = 0.2, \lambda_2 = 4.0, \sigma^2 = 1$):
  - **Constante ($\eta_t = 0.1$):** orçamento imenso ($B = 300$), estagna na bola estacionária de ruído ($\approx 0.27\text{--}0.29$).
  - **Polinomiais $\alpha = 1/2$ e $\alpha = 1$:** orçamentos $200.2$ e $48.2$; acompanham de forma limpa a bola instantânea de ruído até $\approx 0.09\text{--}0.10$ e $\approx 0.011\text{--}0.012$.
  - **Exponencial ($0.4 \times 0.98^t$):** orçamento finito $B_\infty = 20$ apaga $x_0$, mas **congela na variância $0.125$** apesar de $\eta_T \approx 10^{-27}$.

<!--en:473862e5-->
::: {.slide title="1000 Execuções no Vale: Por Que o Decaimento Exponencial Congela"}

<!--en:63718f6d-->
[Verificação Empírica]{.kicker}

<!--en:3cf3bcee-->
- Calculando a média de $1{,}000$ trajetórias independentes no vale ruidoso ao longo de $T = 3{,}000$ passos:
  - **Constante ($\eta = 0.1$):** estabiliza na bola estacionária de ruído ($\approx 0.27\text{--}0.29$).
  - **Polinomiais $\alpha = 1/2$ e $\alpha = 1$:** acompanham de forma limpa a bola instantânea de ruído até $0.09\text{--}0.10$ e $0.011\text{--}0.012$, respectivamente.
  - **Exponencial ($\gamma = 0.98$):** apesar de atingir $\eta_T \approx 10^{-27}$, a iterada **congela em uma distância quadrática média de $0.12\text{--}0.13$** do passo $250$ em diante.

<!--en:1a7e2b85-->
::: {.slide title="O Ruído Só É Removido pelo Orçamento Ainda por Vir (R_s)"}

<!--en:6ddd2ffc-->
[O Mecanismo do Ruído Congelado]{.kicker}

<!--en:6ac2ad2e-->
- **Orçamento restante após o passo $s$ ($R_s = \sum_{u > s} \eta_u$):**
  $$\mathbb{E}\big[x_T^2\big] \approx e^{-2\lambda B_T}x_0^2 + \sigma^2 \sum_{s=0}^{T-1} \eta_s^2\,e^{-2\lambda R_s}$$

<!--en:4438107c-->
- **Esgotamento geométrico da cauda:** sob $\eta_s = \eta_0\gamma^s$, temos $R_s \approx \frac{\eta_s}{1-\gamma}$. Assim que $\eta_s < \frac{1-\gamma}{2\lambda_1} = 0.05$, vale $2\lambda_1 R_s < 1$ e toda contração subsequente cessa.

<!--en:bf3910cf-->
- **Variância congelada exata:** $\mathbb{E}[x_\infty^2]_{\text{exp}} \approx \frac{(1-\gamma)\sigma^2}{4\lambda^2} = 0.125$.

<!--en:9fd7eee3-->
::: {.slide title="Perfis Modernos de Cronogramas de Horizonte Finito"}

<!--en:7461345e-->
[Constante, Cosseno e Decaimento Tardio]{.kicker}

<!--en:8fa51742-->
Em um orçamento fixo de $T = 2{,}000$ passos com taxa de aprendizado de pico $\eta_0 = 3 \times 10^{-3}$, comparamos três perfis de horizonte finito:

<!--en:08ea7d1d-->
- **1. Constante ($\eta_t = \eta_0$):** área retangular $B_T = \eta_0 T = 6.0$, taxa terminal $\eta_T = 3 \times 10^{-3}$.

<!--en:2892d3d6-->
- **2. Decaimento por cosseno (Loshchilov e Hutter, 2016):**
  $$\eta_t = \frac{\eta_0}{2}\left(1 + \cos\frac{\pi t}{T}\right)$$
  Meia onda simétrica com **metade do orçamento** ($B_T = 0.5\,\eta_0 T = 3.0$) e $\eta_T = 0$.

<!--en:64c730b8-->
- **3. Estável–então–decaimento (decaimento linear tardio):** sustenta $\eta_0$ até $t_{\text{decay}} = 0.8\,T = 1{,}600$ e então decai linearmente até $0$ (**$90\%$ do orçamento $B_T = 5.4$**, $\eta_T = 0$).

<!--en:80ba28d4-->
::: {.slide title="Avaliando Perfis de Decaimento em TinyLM"}

<!--en:d23f395d-->
[Passo 1500 vs. Passo 2000]{.kicker}

<!--en:ae322feb-->
- Treinando `TinyLM` com o AdamW ($\lambda = 0$) em duas sementes e avaliando a perda de validação no passo $1{,}500$ e no passo $2{,}000$:
  - **No passo $1{,}500$ (antes do início do decaimento tardio):** o decaimento por cosseno lidera ($1.58\text{--}1.59$ vs. $1.61$) porque $\eta_{1500}$ já caiu para $15\%$ de $\eta_0$, amortecendo o ruído de passo.
  - **No passo $2{,}000$ (após a conclusão do decaimento tardio):** entre os passos $1{,}600$ e $2{,}000$, `stable_decay` despenca em **$\sim 0.10$ nats** para **$1.51$ nats**, superando a execução constante em $0.05\text{--}0.06$ nats e o decaimento por cosseno em $\sim 0.05$ nats.

<!--en:a16c1b99-->
::: {.slide title="Por Que o Decaimento Tardio Vence e Comparações Intermediárias Enganam"}

<!--en:d6f81460-->
[Orçamento vs. Piso de Ruído]{.kicker}

<!--en:d56e7c9d-->
- **Por que o decaimento tardio supera o cosseno em execuções limitadas por computação:** sustentar $\eta_0$ por $80\%$ dos passos preserva **$90\%$ do orçamento de deslocamento** ($B_T = 5.4$ vs. $3.0$ do cosseno) sem deixar de terminar em $\eta_T = 0$ ($1.51$ vs. $1.56$ nats).

<!--en:774d3b15-->
- **Nunca classifique cronogramas antes do resfriamento:** no passo $1{,}500$, pesos de platô ainda não resfriados carregam oscilação de passo $O(\eta_0)$ que desaparece assim que o resfriamento linear de $400$ passos reduz $\eta_t \to 0$ (Wen et al., 2025).

<!--en:e9c3974e-->
::: {.slide title="Por Que Taxas de Pico Altas Falham a Frio: o Primeiro Passo do Adam"}

<!--en:926a4d22-->
[A Mecânica do Aquecimento da Taxa de Aprendizado]{.kicker}

<!--en:8887e1df-->
- **Salto de sinal sem média no passo 1:** em $t = 1$, o Adam move cada peso de $\pm\eta_0$ a partir de um único lote. Em `TinyLM` ($\text{RMS}(\mathbf{W}_0) \approx 0.045$), $\eta_0 = 0.03$ a frio salta **$67\%$ da magnitude inicial dos pesos** no passo 1.

<!--en:3952423e-->
- **Rampa linear de 20 passos ($\eta_t = \eta_0\min(1, \frac{t+1}{W})$):** começa em $\eta_0/20 = 0.0015$ (passo de $3.3\%$), deixando $\mathbf{m}_t, \mathbf{v}_t$ acumularem estatísticas ao longo de $\tau_1 = 10$ passos enquanto mantém a rede abaixo de $2/\eta_t$.

<!--en:179a0eb8-->
::: {.slide title="Um Aquecimento de 20 Passos Resgata o Treinamento em η₀ = 0.03"}

<!--en:12b6631c-->
[Partida a Frio vs. Rampa Linear]{.kicker}

<!--en:9690755e-->
- Comparando uma partida a frio contra um aquecimento linear de $20$ passos ($1\%$ de $2{,}000$ passos) em $\eta_0 = 0.03$ a partir de pesos iniciais idênticos:
  - **Partida a frio:** a mudança relativa nos pesos $\|\Delta\mathbf{W}\|_{\text{RMS}}/\|\mathbf{W}\|_{\text{RMS}}$ é **$0.67$ ($67\%$)** no passo 1; a rede estagna perto de $2.8\text{--}2.9$ nats.
  - **Rampa linear de 20 passos:** limita a mudança relativa nos pesos a **$0.03$** no passo 1 e $\le 0.10$ nos passos 5–20, reduzindo a perda final de validação em **mais de um nat inteiro** ($\approx 1.77$ nats).

<!--en:fa30c425-->
::: {.slide title="Regras Práticas para Duração do Aquecimento e Ajuste da Taxa de Pico"}

<!--en:0a2dcd86-->
[Configurando a Rampa Inicial]{.kicker}

<!--en:a5089bb1-->
O aquecimento resgata uma taxa de aprendizado de pico agressiva $\eta_0 = 0.03$ da falha na partida a frio, mas observe que $\eta_0 = 0.03$ com aquecimento ($\approx 1.77$ nats) ainda termina acima de $\eta_0 = 0.003$ ($1.56$ nats):

<!--en:b9362f4f-->
| Parâmetro de projeto | Regra prática de engenharia | Justificativa quantitativa |

<!--en:1cd838aa-->
| **Duração do aquecimento $W$** | **$1\%\text{--}5\%$ do total de passos $T$** (e sempre $W \ge \frac{2}{1-\beta_1} = 20$ passos) | Dá ao buffer de primeiro momento $\mathbf{m}_t$ ($\tau_1 = 10$) e à escala inicial de segundo momento $\mathbf{v}_t$ do Adam tempo para acumular estatísticas em múltiplos lotes |

<!--en:d5740d9c-->
| **Orçamento cedido pelo aquecimento** | $\Delta B = \frac{W}{2}\,\eta_0$ (**$<0.5\%\text{--}2.5\%$ de $B_T$**) | Para $W = 20, T = 2{,}000, \eta_0 = 0.03$, o déficit triangular é $9.5\eta_0 = 0.285$ de $B_T = 60$ ($0.48\%$) |

<!--en:25736e5f-->
| **Taxa de aprendizado de pico $\eta_0$** | Varra $\eta_0$ em fatores de $2\text{--}3\times$ **com aquecimento ativo** | Espere que o ótimo $\eta_0^\star$ situe-se $3\text{--}10\times$ abaixo da maior taxa que o aquecimento consegue estabilizar |

<!--en:543e5d39-->
::: {.slide title="Decaimento por Cosseno vs. Aquecimento–Estável–Decaimento (WSD)"}

<!--en:703321c6-->
[Horizonte Fixo vs. Parada a Qualquer Momento]{.kicker}

<!--en:9ea1a362-->
- **O decaimento por cosseno exige fixar $T$ no passo 0:** consome $50\%$ do orçamento de pico de deslocamento ($B_T = 0.5\eta_0 T$) e não pode ser estendido sem reaquecer a taxa de aprendizado.

<!--en:2b870512-->
- **Aquecimento–Estável–Decaimento (WSD, Hu et al., 2024):**
  - Mantém um platô constante $\eta_0$ (**livre de horizonte**, $85\text{--}90\%$ do orçamento de deslocamento).
  - Ramifica um resfriamento curto de $10\text{--}20\%$ a partir de **qualquer** ponto de verificação do platô para gerar modelos finalizados em múltiplos orçamentos de tokens a partir de uma única execução.

<!--en:4a12d68c-->
::: {.slide title="A Geometria de Vale Fluvial do Aquecimento–Estável–Decaimento"}

<!--en:6c8fe828-->
[Interpretação na Paisagem de Perda]{.kicker}

<!--en:81b7439a-->
- Wen et al. (2024) explicam a eficiência do WSD por meio de uma **superfície de perda em vale fluvial**:
  - **Platô de taxa alta ($\eta_t = \eta_0$):** a iterada oscila rapidamente entre as paredes transversais íngremes do vale ($\lambda_{\text{steep}}$) enquanto avança depressa rio abaixo ao longo do leito longitudinal plano ($\lambda_{\text{flat}} \ll \lambda_{\text{steep}}$).
  - **Ramificação curta de resfriamento ($\eta_t \to 0$):** como as oscilações transversais situam-se em direções de alta curvatura ($\lambda_{\text{steep}} \gg 1$), elas precisam apenas de um pequeno orçamento restante $R \gtrsim 1/\lambda_{\text{steep}}$ ($10\text{--}20\%$ de $T$) para amortecer e descer ao fundo do vale.

<!--en:d707a0b9-->
::: {.slide title="Implementando Ramificação de Checkpoints: Clonando o Estado do Adam"}

<!--en:d1bca0b8-->
[Preservando os Momentos do Otimizador]{.kicker}

<!--en:3a6abe98-->
Ao ramificar um resfriamento curto a partir de um ponto de verificação do platô no passo $s$, devemos clonar **tanto os parâmetros do modelo quanto o estado do otimizador $(\mathbf{m}_s, \mathbf{v}_s, s)$**:

<!--en:855e2efc-->
**Bug comum de checkpoint:** iniciar uma ramificação de resfriamento com um `AdamW` recém-inicializado ($\mathbf{m}_0 = \mathbf{v}_0 = \mathbf{0}$) dispara saltos de sinal sem média $\pm\eta_s$ no passo 1 que corrompem os pesos do platô.

<!--en:a48e070c-->
::: {.slide title="Modelos em Múltiplos Horizontes a Partir de um Único Platô"}

<!--en:1291916d-->
[Verificação de Resfriamento a Qualquer Momento]{.kicker}

<!--en:848cff4a-->
- Executamos um único platô de taxa constante de $2{,}000$ passos ($\eta_0 = 3 \times 10^{-3}$) em `TinyLM` e ramificamos resfriamentos lineares de $250$ passos nos passos $500, 1{,}000,$ e $1{,}500$:
  - Todo resfriamento de $250$ passos reduz acentuadamente a perda de validação abaixo do platô em curso ($0.05\text{--}0.06$ nats nos passos $1{,}250$ e $1{,}750$).
  - A ramificação em $1{,}000 \to 1{,}250$ ($1.58\text{--}1.60$ nats) iguala uma execução dedicada de $1{,}250$ passos planejada desde o passo 0 a menos de $<0.01$ nats, entregando $3$ modelos finalizados em $2{,}250$ passos em vez de $3{,}750$.

<!--en:49a2aadc-->
::: {.slide title="Teste de Conceitos: Ruído Congelado, Aquecimento e Ramificação WSD"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:e11b553d-->
Resolva quantitativamente cada questão de projeto de cronograma:

<!--en:7dabf4dd-->
1. **Ruído congelado sob decaimento exponencial:** em uma quadrática 1D de curvatura $\lambda = 0.2$ e variância de ruído $\sigma^2 = 1$, o decaimento exponencial $\eta_t = 0.4 \times \gamma^t$ com $\gamma = 0.98$ congelou na variância $\frac{(1-\gamma)\sigma^2}{4\lambda^2} = 0.125$. O que acontece com a variância congelada se desacelerarmos o decaimento para $\gamma = 0.995$?

<!--en:cc099a97-->
2. **Cosseno vs. decaimento tardio em uma quadrática rápida:** em `TinyLM` ($2{,}000$ passos), o decaimento linear tardio superou o decaimento por cosseno porque `TinyLM` precisava do orçamento extra de deslocamento ($B_T = 5.4$ vs. $3.0$). Qual cronograma termina mais baixo em uma quadrática ruidosa 1D que já atinge sua bola de ruído em $20$ passos?

<!--en:94c739e9-->
3. **Economia de computação da ramificação WSD:** você deseja pontos de verificação resfriados e avaliados nos horizontes $T_1 = 1{,}000$, $T_2 = 2{,}000$ e $T_3 = 3{,}000$ passos, cada um terminando com um resfriamento linear de $300$ passos. Quantos passos totais de treinamento três execuções separadas com cosseno exigem em comparação a um platô WSD com três ramificações?

<!--en:a6be1d16-->
::: {.slide title="Teste de Conceitos: Ruído Congelado, Aquecimento e Ramificação WSD (Respostas)"}

<!--en:929b7671-2-->
[Verifique Seu Entendimento]{.kicker}

<!--en:557b98b6-->
**Respostas:**

<!--en:e10b28bf-->
1. Em $\gamma = 0.995$, temos $1 - \gamma = 0.005$ ($4\times$ menor do que $0.02$), de modo que a variância assintótica congelada cai **$4\times$ para $\frac{0.005}{4 \times 0.04} = 0.03125$**.

<!--en:ffb88dd0-->
2. **Decaimento por cosseno.** Uma vez que o viés inicial $e^{-2\lambda B_t}x_0^2$ tenha desaparecido (após $20$ passos), apenas o amortecimento tardio do ruído importa, e o decaimento por cosseno passa muito mais passos em taxas de aprendizado pequenas perto do final da execução.

<!--en:c4cfe229-->
3. Três execuções separadas com cosseno custam $1{,}000 + 2{,}000 + 3{,}000 =$ **$6{,}000$ passos**; um platô WSD até o passo $2{,}700$ mais três ramificações de resfriamento de $300$ passos nos passos $700, 1{,}700, 2{,}700$ custam $2{,}700 + 3 \times 300 =$ **$3{,}600$ passos ($40\%$ de economia de computação)**.

<!--en:e8a96859-->
::: {.slide title="Resumo: Cronogramas de Taxa de Aprendizado, Aquecimento e WSD"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:074a75b9-->
| Conceito de cronograma | Forma matemática / invariante | Orçamento e comportamento terminal | Diretriz prática |

<!--en:7201e3a0-->
| **Decomposição viés–ruído** | $\mathbb{E}[x_t^2] \approx e^{-2\lambda B_t}x_0^2 + \frac{\eta_t\sigma^2}{2\lambda}$ | Orçamento $B_t = \sum_{s<t}\eta_s$ apaga o início; $\eta_T$ fixa o piso | Exige tanto $B_T$ grande quanto decaimento lento ($R_s \gtrsim 1/\lambda$) |

<!--en:6d793563-->
| **Risco do decaimento exponencial** | $\eta_t = \eta_0\gamma^t,\quad R_s \approx \frac{\eta_s}{1-\gamma}$ | Congela o ruído em $\frac{(1-\gamma)\sigma^2}{4\lambda^2}$ quando $\eta_s \lesssim \frac{1-\gamma}{2\lambda}$ | Evite decaimento geométrico rápido sem piso ou cauda polinomial |

<!--en:6c3f84c5-->
| **Aquecimento linear** | $\eta_t = \eta_0\min\!\left(1, \frac{t+1}{W}\right)$ | Impede o salto de $67\%$ nos pesos no passo 1 sob o AdamW | Suba ao longo de $W \sim 1\%\text{--}5\%$ dos passos (sempre $\ge \frac{2}{1-\beta_1} = 20$) |

<!--en:03f95063-->
| **Decaimento por cosseno** | $\eta_t = \eta_T + \frac{\eta_0-\eta_T}{2}\left(1 + \cos\frac{\pi t}{T}\right)$ | Orçamento $B_T = 0.5\,\eta_0 T$ (para $\eta_T = 0$) | Padrão para execuções de horizonte fixo em que $T$ é conhecido de antemão |

<!--en:5d43ef22-->
| **Aquecimento–estável–decaimento (WSD)** | Platô constante $\eta_0$, depois resfriamento linear/cosseno | Orçamento $B_T \approx 0.9\,\eta_0 T$; permite ramificar a qualquer momento | Ramifique resfriamentos de $10\text{--}20\%$ (copiando pesos + $\mathbf{m}, \mathbf{v}$) |
