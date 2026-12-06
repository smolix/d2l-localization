<!--en:cadd2e6d-->
# Tamanho de Lote

<!--en:2bacf06e-->
Na prática, o tamanho de minilote $b$ costuma ser escolhido para preencher a memória do acelerador e depois mantido inalterado. No entanto, assim que escalonamos o treinamento em múltiplas GPUs ou trocamos tempo real de treinamento por FLOPs totais de computação, deparamo-nos com uma pergunta fundamental: se dobrarmos o tamanho do minilote $b$ (dobrando a computação paralela por passo), a execução atingirá nossa perda-alvo na metade dos passos?

<!--en:169b74b1-->
Na :numref:`sec_sgd`, vimos que um minilote de $b$ exemplos reduz a variância amostral do gradiente para $\operatorname{tr}(\boldsymbol{\Sigma})/b$. Isso implica dois regimes distintos:

<!--en:62d29a2a-->
1. **Regime de lote pequeno (dominado por ruído):** quando o ruído de amostragem é maior do que o gradiente verdadeiro, dobrar $b$ corta pela metade a variância do ruído, permitindo uma taxa de aprendizado maior que reduz pela metade o número necessário de passos $S(b)$ enquanto mantém constante o total de exemplos processados $E(b) = b\,S(b)$ (*escalonamento linear perfeito*).

<!--en:1c4d282c-->
2. **Regime de lote grande (dominado por curvatura):** uma vez que $b$ seja grande o suficiente para que o gradiente do minilote aproxime de perto o gradiente exato de lote completo, aumentar ainda mais $b$ produz reduções decrescentes em $S(b)$ enquanto multiplica linearmente o custo de dados e de computação $E(b)$.

<!--en:754e990d-->
:citet:`McCandlish.Kaplan.Amodei.ea.2018` mostraram que a transição entre esses dois regimes ocorre no **tamanho crítico de lote** $b_{\text{crit}}$, previsto pela **escala de ruído do gradiente** $b_{\text{noise}} = \operatorname{tr}(\boldsymbol{\Sigma}) / \|\nabla f\|^2$. Nesta seção, construímos um estimador de dois lotes para $b_{\text{noise}}$, deduzimos a fronteira de contrapartida entre passos e dados e as regras de escalonamento da taxa de aprendizado para o SGD ($\eta \propto b$) e para o Adam ($\eta \propto \sqrt{b}$), e testamos ambas as previsões em `TinyLM` e `FashionCNN`.

<!--en:0bfe3da5-->
## A Escala de Ruído do Gradiente

<!--en:dd283bf6-->
### Sinal, Ruído e um Estimador de Dois Lotes

<!--en:a7bb4e29-->
Sejam $\nabla f(\mathbf{x})$ o gradiente exato no conjunto de dados completo e $\hat{\mathbf{g}}_b$ o gradiente de minilote com média calculada sobre $b$ exemplos independentes, com covariância de gradiente por exemplo $\boldsymbol{\Sigma}$. Como $\mathbb{E}[\hat{\mathbf{g}}_b] = \nabla f$ e $\mathbb{E}[\|\hat{\mathbf{g}}_b - \nabla f\|^2] = \operatorname{tr}(\boldsymbol{\Sigma})/b$, a norma quadrática esperada do gradiente de minilote decompõe-se em potência do sinal $\|\nabla f\|^2$ mais potência do ruído $\operatorname{tr}(\boldsymbol{\Sigma})/b$:

<!--en:d8fc180b-->
A potência do sinal e a potência do ruído igualam-se na **escala simples de ruído do gradiente** :cite:`McCandlish.Kaplan.Amodei.ea.2018`:

<!--en:c165652c-->
Podemos estimar tanto $\operatorname{tr}\boldsymbol{\Sigma}$ quanto $\|\nabla f\|^2$ sem uma passagem completa pelo conjunto de dados medindo a média da norma quadrática do gradiente $N_b = \mathbb{E}[\|\hat{\mathbf{g}}_b\|^2]$ em dois tamanhos de lote $b_{\text{s}} < b_{\text{l}}$ e resolvendo o sistema linear dois por dois da :eqref:`eq_sqnorm-bias`:

<!--en:829be3bc-->
Carregamos primeiro o WikiText-103 e o Fashion-MNIST no acelerador e definimos os amostradores aleatórios de minilotes `sample_fashion(b)` e `sample_lm(b)`:

<!--en:395800a5-->
Usando esses amostradores, salvamos em `d2l` o utilitário de entropia cruzada `ce_loss`, a norma quadrática do gradiente sobre todos os parâmetros `grad_sq_norm` e o estimador de dois lotes `noise_scale`:

<!--en:4249b65b-->
Avaliamos agora `noise_scale` em `TinyLM` ($b_{\text{s}} = 8, b_{\text{l}} = 256$) na inicialização e novamente após $500$ passos do Adam ($\eta = 3 \times 10^{-3}$):

<!--en:1fd356fa-->
Será que a escala de ruído de uma rede convolucional em imagens cresce da mesma maneira? Repetimos a medição em `FashionCNN`, com os valores padrão $b_{\text{s}} = 16$ e $b_{\text{l}} = 2{,}048$ imagens, na inicialização e após $200$ passos do Adam ($\eta = 0.004$, a taxa usada na varredura abaixo em $b = 256$):

<!--en:9c4ab989-->
Em `TinyLM` na inicialização, toda janela exige o mesmo ajuste grosseiro de frequências unigramas; por isso, o sinal $\|\nabla f\|^2$ é grande e $b_{\text{noise}} \approx 2$ sequências. Assim que as estatísticas comuns de bytes são aprendidas (no passo $500$), $\|\nabla f\|^2$ cai enquanto a variância entre sequências $\operatorname{tr}\boldsymbol{\Sigma}$ persiste, fazendo $b_{\text{noise}}$ crescer mais de dez vezes para $\sim 50\text{--}150$ sequências.

<!--en:47ce57dd-->
`FashionCNN` comporta-se de modo diferente. Suas dez classes são balanceadas, de sorte que uma rede não treinada não encontra nenhum ajuste com o qual todas as imagens concordem, e a escala de ruído já é da ordem de $100$ imagens desde o primeiro passo. Ao longo dos $200$ passos, a estimativa move-se por menos de um fator de dois, em qualquer direção conforme a execução, permanecendo da ordem de $100$ imagens.

<!--en:5183c8d4-->
## Tamanho de Lote, Eficiência de Passos e Escalonamento da Taxa de Aprendizado

<!--en:33ca62ec-->
### Tamanho de Passo Ótimo e a Fronteira de Eficiência

<!--en:c4201e54-->
Tomando a esperança da cota de descida $L$-suave $f(\mathbf{x} - \eta\hat{\mathbf{g}}_b) - f(\mathbf{x}) \le -\eta\nabla f^\top \hat{\mathbf{g}}_b + \frac{L}{2}\eta^2\|\hat{\mathbf{g}}_b\|^2$ e substituindo a :eqref:`eq_sqnorm-bias`, obtemos

<!--en:9dfd9547-->
Minimizar o membro direito em relação a $\eta$ fornece o tamanho de passo ótimo $\eta_{\text{opt}}(b)$ e a redução garantida em um único passo:

<!--en:2485581c-->
*(Substituir a cota escalar de suavidade $L\mathbf{I}$ pela hessiana local $\mathbf{H}$ produz exatamente as mesmas expressões com a escala de ruído ponderada por curvatura $\operatorname{tr}(\mathbf{H}\boldsymbol{\Sigma}) / (\nabla f^\top\mathbf{H}\nabla f)$ :cite:`McCandlish.Kaplan.Amodei.ea.2018`, para a qual $b_{\text{noise}}$ na :eqref:`eq_noise-scale` serve como aproximação livre da hessiana.)*

<!--en:b16a653f-->
Como cada passo com tamanho de lote $b$ realiza uma fração $(1 + b_{\text{noise}}/b)^{-1}$ do progresso de um passo exato em lote completo, atingir uma perda-alvo que requer $S_{\min}$ passos de lote completo consome $S(b)$ passos e $E(b) = b\,S(b)$ exemplos totais de treinamento:

<!--en:9f953a45-->
em que $E_{\min} = b_{\text{noise}} S_{\min}$ é o orçamento mínimo de dados alcançado no limite de pequenos lotes $b \ll b_{\text{noise}}$. No **tamanho crítico de lote** $b_{\text{crit}} = b_{\text{noise}}$, tanto a contagem de passos quanto a contagem de exemplos igualam o dobro do mínimo teórico ($S = 2S_{\min}, E = 2E_{\min}$), marcando o cotovelo da fronteira de Pareto $((E/E_{\min} - 1)(S/S_{\min} - 1) = 1$).

<!--en:f2fe8d67-->
### Escalonamento Linear vs. por Raiz Quadrada da Taxa de Aprendizado

<!--en:dcf4be1b-->
Ao aumentar o tamanho de lote de $b_0$ para $b$ no regime dominado por ruído ($b_0, b \ll b_{\text{noise}}$), como deve escalar a taxa de aprendizado $\eta$?

<!--en:2d22cced-->
* **SGD e momento (escalonamento linear):** da :eqref:`eq_best-step`, quando $b \ll b_{\text{noise}}$, temos $\eta_{\text{opt}}(b) \approx \frac{b}{L b_{\text{noise}}} \propto b$. De forma equivalente, $k$ passos de tamanho $\eta_0$ no tamanho de lote $b_0$ equivalem a um passo de tamanho $k\eta_0$ no tamanho de lote $k b_0$, preservando o patamar estacionário de ruído $\propto \eta / b$ :cite:`Goyal.Dollar.Girshick.ea.2017,Smith.Kindermans.Ying.ea.2018`.

<!--en:720c7ef6-->
* **Adam e AdamW (escalonamento por raiz quadrada):** no regime dominado por ruído em que o gradiente de uma coordenada tem média $\bar{g}$ e desvio padrão $\sigma / \sqrt{b}$, o Adam normaliza o gradiente por sua escala RMS $\sqrt{\hat{v}_t} \approx \sigma / \sqrt{b}$, produzindo deriva em um passo $-\eta(\sqrt{b}/\sigma)\bar{g}$ e ruído de passo $-\eta z$ ($z \sim \mathcal{N}(0, 1)$). Como o denominador $\sigma/\sqrt{b}$ já fornece um fator de $\sqrt{b/b_0}$, igualar a deriva e a variância acumulada de $k = b/b_0$ passos pequenos em um único passo grande exige escalonar $\eta$ por $\sqrt{b/b_0}$ :cite:`Malladi.Lyu.Panigrahi.ea.2022`:

<!--en:8470d842-->
Uma vez que $b$ ultrapasse $b_{\text{crit}}$, o ruído do gradiente deixa de dominar o denominador e a taxa de aprendizado ótima satura no limite determinístico imposto pela curvatura, em vez de continuar crescendo com $b$ :cite:`Shallue.Lee.Antognini.ea.2019`.

<!--en:62c64e47-->
## Verificação Empírica: Passos até o Alvo e Regras de Escalonamento

<!--en:9e42aae0-->
Para medir os passos $S(b)$ necessários para alcançar uma perda-alvo fixa em dados retidos, definimos primeiro `eval_loss` para avaliar `ce_loss` sobre tensores de validação em blocos de $4{,}096$ exemplos:

<!--en:85cfdc94-->
O mecanismo de parada `train_to_target` verifica `eval_loss` a cada `eval_every` passos dentro de `d2l.train_steps` e retorna a contagem de passos na qual `target` é atingido (ou `inf` caso `max_steps` se esgote):

<!--en:e0019e25-->
Executamos primeiro `train_to_target` em `TinyLM` (perda-alvo de validação $1.9$ nats/byte) sobre $b \in \{4, 16, 64, 256\}$ sequências a partir de uma inicialização compartilhada, escalonando a taxa de aprendizado do Adam como $\eta = 0.003\sqrt{b / 64}$:

<!--en:6937fccb-->
Repetimos a varredura de passos até o alvo em `FashionCNN` (perda-alvo $0.35$) sobre $b \in \{8, 32, 128, 512, 2048\}$ imagens, escalonando $\eta = 0.004\sqrt{\min(b, 512)/256}$ até $b = 512$:

<!--en:ab6caecc-->
Como $S(b) = S_{\min}(1 + b_{\text{crit}}/b)$ é linear em $1/b$, `fit_steps` extrai o piso assintótico de passos $S_{\min}$ e o tamanho crítico de lote empírico $b_{\text{crit}}$ para ambos os modelos via mínimos quadrados ponderados:

<!--en:e9818edb-->
Normalizar a contagem de exemplos $E(b) = b\,S(b)$ de cada execução por $E_{\min} = b_{\text{crit}} S_{\min}$ e a contagem de passos por $S_{\min}$ traça ambos os modelos contra a fronteira de Pareto universal da :eqref:`eq_steps-examples`:

<!--en:f7017527-->
Ambas as arquiteturas alinham-se perto da curva universal $(E/E_{\min} - 1)(S/S_{\min} - 1) = 1$ (um ponto próximo de $E = E_{\min}$ situa-se na parede íngreme da curva, onde um pequeno erro na contagem medida de passos o desloca bastante para cima ou para baixo), com tamanhos críticos de lote ajustados $b_{\text{crit}} \sim 100$ sequências para `TinyLM` e $b_{\text{crit}} \sim 200\text{--}400$ imagens para `FashionCNN`. Para `TinyLM`, o ajuste concorda com a estimativa de dois lotes de $b_{\text{noise}}$ medida acima, um pouco abaixo de $100$ sequências. Para `FashionCNN`, ele é de duas a quatro vezes a estimativa de cerca de $100$ imagens. A escala simples de ruído ignora a curvatura; por isso, fornece a ordem de grandeza de $b_{\text{crit}}$, e não seu valor exato.

<!--en:dbd79c7e-->
Por fim, verificamos diretamente as regras de escalonamento linear ($\eta \propto b$) versus por raiz quadrada ($\eta \propto \sqrt{b}$) da taxa de aprendizado na :eqref:`eq_lr-rules` em `FashionCNN` sob um orçamento fixo de dados de $12{,}800$ imagens ($1/5$ de época). O utilitário `final_loss_at` executa `d2l.lr_sweep` por `num_examples // b` passos no tamanho de lote `b` e retorna as perdas terminais médias no quarto final de cada execução:

<!--en:898e4ff2-->
Sob o SGD com momento ($\beta = 0.9$), aumentar o tamanho do lote em $8\times$, de $b = 8$ para $b = 64$, ao longo de `sgd_lrs` desloca a taxa de aprendizado ótima para a direita em $4\text{--}8\times$ (em $b = 64$, a perda final é quase plana entre $\eta = 0.05$ e $0.1$):

<!--en:cf749ca5-->
Em contraste, aumentar o tamanho do lote em $64\times$, de $b = 2$ para $b = 128$, sob o Adam ao longo de `adam_lrs` desloca a taxa de aprendizado ótima em apenas $4\text{--}8\times$ ($2$ a $3$ passos de grade de $2\times$), coincidindo com $\sqrt{64} = 8\times$ em vez de $64\times$:

<!--en:439f8d23-->
### Procedimento Prático para Escolher o Tamanho de Lote

<!--en:de13f5a4-->
1. **Sature primeiro a aritmética do hardware:** aumente $b$ pelo menos até que o tempo de execução por passo comece a escalar linearmente com $b$ (:numref:`sec_sgd`).

<!--en:23ea1577-->
2. **Estime $b_{\text{noise}}$ após o aquecimento:** meça `noise_scale` após a queda inicial da perda (por exemplo, algumas centenas de passos após o início do treinamento), pois $b_{\text{noise}}$ pode começar muito pequeno na inicialização e crescer em $1\text{--}2$ ordens de grandeza durante o treinamento, como ocorreu em `TinyLM` (motivando rampas de aquecimento do tamanho de lote em grandes execuções de pré-treinamento como o GPT-3 :cite:`brown2020language`).

<!--en:e9f0228a-->
3. **Posicione $b$ em relação a $b_{\text{crit}} \approx b_{\text{noise}}$:** quando computação ou dados forem o gargalo, escolha $b \lesssim 0.3\,b_{\text{crit}}$; quando o tempo real em aceleradores paralelos for o gargalo, escolha $b \approx b_{\text{crit}}$ (onde $S = 2S_{\min}$ e $E = 2E_{\min}$), evitando $b \gg b_{\text{crit}}$.

<!--en:01eccfbd-->
4. **Escalone $\eta$ pela :eqref:`eq_lr-rules`:** escalone $\eta \propto b$ para SGD/momento e $\eta \propto \sqrt{b}$ para o AdamW até $b_{\text{crit}}$, em conjunto com aquecimento linear (:numref:`subsec_scheduler-warmup`).

<!--en:30ac03ff-->
## Resumo

<!--en:3bc7148b-->
A **escala de ruído do gradiente** $b_{\text{noise}} = \operatorname{tr}(\boldsymbol{\Sigma}) / \|\nabla f\|^2$ marca o tamanho de lote no qual a potência do ruído amostral iguala a potência do sinal e pode ser estimada online, sem passagens completas pelo conjunto de dados, a partir das normas quadráticas do gradiente em dois tamanhos de lote $b_{\text{s}} < b_{\text{l}}$ (:eqref:`eq_sqnorm-bias`). Sob taxas de aprendizado ajustadas, os passos $S(b)$ e os exemplos $E(b) = b\,S(b)$ necessários para atingir uma perda-alvo obedecem à contrapartida hiperbólica $S(b)/S_{\min} = 1 + b_{\text{crit}}/b$ e $E(b)/E_{\min} = 1 + b/b_{\text{crit}}$ em torno do cotovelo $b_{\text{crit}} \approx b_{\text{noise}}$, separando um regime de lote pequeno eficiente em dados ($b \ll b_{\text{crit}}$) de um regime de lote grande saturado em passos ($b \gg b_{\text{crit}}$). Abaixo de $b_{\text{crit}}$, a taxa de aprendizado ótima escala linearmente ($\eta \propto b$) para o SGD e o momento e como a raiz quadrada ($\eta \propto \sqrt{b}$) para o Adam e o AdamW, estabilizando-se assim que $b$ ultrapassa $b_{\text{crit}}$.

<!--en:2294243a-->
## Exercícios

<!--en:788c2e66-->
1. **Tamanho de lote maior mantendo a taxa de aprendizado inalterada.** Usando a :eqref:`eq_noisy-step` e a :eqref:`eq_best-step`, mostre que, se $\eta$ for mantida fixa em $\eta_0 = \eta_{\text{opt}}(b_0)$ enquanto o tamanho do lote é aumentado para $b > b_0$, a queda garantida em um único passo melhora pelo fator $2 - (1 + b_{\text{noise}}/b)/(1 + b_{\text{noise}}/b_0) < 2$, nunca chegando a mais do que dobrar mesmo quando $b \to \infty$.
   :exlabel:`ex_batch-size-fixed-rate`

<!--en:6bb1aa02-->
1. **Tamanho de lote ótimo em tempo vs. ótimo em computação.** Se um passo no tamanho de lote $b$ leva tempo real $t(b) = t_0(1 + b/b_{\text{sat}})$, use a :eqref:`eq_steps-examples` para deduzir o tamanho de lote $b^\star$ que minimiza o tempo real total $T(b) = t(b)S(b)$ e calcule seu sobrecusto de dados $E(b^\star)/E_{\min}$.
   :exlabel:`ex_batch-size-time-optimal-compute-optimal`

<!--en:6b6b083c-->
1. [code] **Evolução do sinal e do ruído ao longo do treinamento.** Modifique `noise_scale` para retornar separadamente $\operatorname{tr}\boldsymbol{\Sigma}$, $\|\nabla f\|^2$ e sua razão $b_{\text{noise}}$, acompanhe as três grandezas em `TinyLM` nos passos $0, 25, 50, 100, 200, 500, 1000, 2000, 3000$ e verifique que o crescimento de $100\times$ em $b_{\text{noise}}$ deve-se principalmente à queda no sinal $\|\nabla f\|^2$, e não a um aumento em $\operatorname{tr}\boldsymbol{\Sigma}$.
   :exlabel:`ex_batch-size-noise-scale-over-training`

<!--en:718b1d9a-->
1. [code] **Escalonando além do tamanho crítico de lote.** Estenda a varredura de passos até o alvo em `TinyLM` da :numref:`subsec_batch-size-steps` até $b = 1{,}024$ sob a regra da raiz quadrada $\eta \propto \sqrt{b}$ versus travar $\eta$ em seu valor de $b = 256$, e explique por que continuar escalonando $\eta$ acima de $b_{\text{crit}}$ degrada a convergência.
   :exlabel:`ex_batch-size-past-elbow`

<!--en:27eaf5d4-->
[Discussões](https://d2l.discourse.group/t/36765)

<!--en:d8dc56bb-->
Tamanho de Lote, Escala de Ruído do Gradiente e Tamanho Crítico de Lote<br>**potência do sinal vs. ruído · estimador de dois lotes · fronteira de Pareto entre passos e exemplos · tamanho crítico de lote · regras linear e √b para a taxa de aprendizado**

<!--en:b719757b-->
::: {.slide title="Quando Dobrar o Tamanho do Lote Corta os Passos pela Metade?"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:ad38c601-->
- **Lote pequeno ($b: 4 \to 16$, $4\times$):** dominado por ruído; tirar a média reduz a variância amostral $\operatorname{tr}(\boldsymbol{\Sigma})/b$, entregando **$\approx 3\times$ menos passos** com custo de dados quase constante ($\approx 1.1\text{--}1.3\times E(4)$).

<!--en:43fbae7a-->
- **Lote grande ($b: 64 \to 256$, $4\times$):** dominado por curvatura; os gradientes do minilote já acompanham $\nabla f$, rendendo apenas **$\approx 2\times$ menos passos** enquanto dobram o custo de dados e de FLOPs.

<!--en:96eb71f5-->
- **O cotovelo ($b_{\text{crit}} \approx b_{\text{noise}}$):** governado pela escala de ruído do gradiente $b_{\text{noise}} = \operatorname{tr}(\boldsymbol{\Sigma}) / \|\nabla f\|^2$ (McCandlish et al., 2018).

<!--en:263794ad-->
::: {.slide title="Potência do Sinal, Potência do Ruído e Escala de Ruído do Gradiente"}

<!--en:797916de-->
[A Razão Sinal-Ruído de um Minilote]{.kicker}

<!--en:4195f4ab-->
- **Decomposição da norma quadrática esperada:**
  $$\mathbb{E}\big[\|\hat{\mathbf{g}}_b\|^2\big] = \underbrace{\|\nabla f\|^2}_{\text{Signal power}} + \underbrace{\frac{\operatorname{tr}\boldsymbol{\Sigma}}{b}}_{\text{Noise power}}$$

<!--en:fe05393a-->
- **Escala simples de ruído do gradiente:** o tamanho de lote no qual a potência do ruído iguala a potência do sinal:
  $$b_{\text{noise}} = \frac{\operatorname{tr}\boldsymbol{\Sigma}}{\|\nabla f\|^2}$$

<!--en:743d8572-->
- Para $b \ll b_{\text{noise}}$, $\hat{\mathbf{g}}_b$ é majoritariamente ruído amostral; para $b \gg b_{\text{noise}}$, $\hat{\mathbf{g}}_b \approx \nabla f$.

<!--en:07aa677e-->
::: {.slide title="Um Estimador de Dois Lotes para b_noise sem Passagens Completas"}

<!--en:027e1295-->
[Estimação Online da Escala de Ruído]{.kicker}

<!--en:19b86129-->
- Calcular $\|\nabla f\|^2$ diretamente exigiria uma passagem completa pelo conjunto de dados.

<!--en:754f274c-->
- Em vez disso, meça a média da norma quadrática do gradiente $N_b = \mathbb{E}[\|\hat{\mathbf{g}}_b\|^2]$ em dois tamanhos de minilote $b_{\text{s}} < b_{\text{l}}$ e resolva o sistema linear $2 \times 2$ dado por $N_b = \|\nabla f\|^2 + \frac{\operatorname{tr}\boldsymbol{\Sigma}}{b}$:
  $$\operatorname{tr}\boldsymbol{\Sigma} \approx \frac{N_{b_{\text{s}}} - N_{b_{\text{l}}}}{1/b_{\text{s}} - 1/b_{\text{l}}}$$

<!--en:add7615f-->
- A norma do sinal é então $\|\nabla f\|^2 \approx \frac{b_{\text{l}} N_{b_{\text{l}}} - b_{\text{s}} N_{b_{\text{s}}}}{b_{\text{l}} - b_{\text{s}}}$. Por exemplo, se $N_{16} = 0.50$ e $N_{2048} = 0.103$, então $\operatorname{tr}\boldsymbol{\Sigma} \approx 6.4$, $\|\nabla f\|^2 \approx 0.10$ e $b_{\text{noise}} \approx 64$.

<!--en:713ef73f-->
::: {.slide title="Como b_noise Cresce ao Longo do Treinamento em TinyLM"}

<!--en:1494161b-->
[Evolução Dinâmica da Escala de Ruído]{.kicker}

<!--en:cb84686c-->
- Medindo `noise_scale` em `TinyLM` ($b_{\text{s}} = 8, b_{\text{l}} = 256$ sequências) antes e depois de $500$ passos do Adam ($\eta = 3 \times 10^{-3}$):
  - **Na inicialização (passo 0):** $b_{\text{noise}} \approx 2$ sequências. Como toda janela não treinada exige o mesmo ajuste global de frequência de bytes, o sinal coerente $\|\nabla f\|^2$ é enorme.
  - **Após 500 passos:** $b_{\text{noise}}$ cresce **$>30\times$ para $\sim 50\text{--}150$ sequências** conforme $\|\nabla f\|^2$ cai enquanto a discordância entre sequências $\operatorname{tr}\boldsymbol{\Sigma}$ persiste.

<!--en:aa9de17e-->
::: {.slide title="Tamanho de Passo Ótimo e Progresso por Passo sob Ruído"}

<!--en:8d7a0212-->
[A Cota de Descida Ruidosa]{.kicker}

<!--en:0088a06a-->
- **Cota de descida $L$-suave ruidosa:**
  $$\mathbb{E}[f(\mathbf{x} - \eta\hat{\mathbf{g}}_b)] - f(\mathbf{x}) \le -\eta\|\nabla f\|^2 + \frac{L}{2}\eta^2\|\nabla f\|^2\Big(1 + \frac{b_{\text{noise}}}{b}\Big)$$

<!--en:622e330d-->
- **Tamanho de passo ótimo e queda em um passo:**
  $$\eta_{\text{opt}}(b) = \frac{1}{L\,(1 + b_{\text{noise}}/b)}, \quad \Delta f_{\text{opt}}(b) = \frac{\|\nabla f\|^2}{2L\,(1 + b_{\text{noise}}/b)}$$

<!--en:f02ba678-->
- Em $b = b_{\text{noise}}$, tanto $\eta_{\text{opt}}$ quanto $\Delta f_{\text{opt}}$ valem **exatamente metade** de seus valores em lote completo ($b \to \infty$).

<!--en:f3a41488-->
::: {.slide title="A Fronteira de Pareto Passo–Dados e o Tamanho Crítico de Lote"}

<!--en:7bcf4b44-->
[Lei Universal de Contrapartida]{.kicker}

<!--en:b548adb0-->
- **Passos $S(b)$ vs. exemplos $E(b) = b\,S(b)$ ($E_{\min} = b_{\text{crit}}S_{\min}$):**
  $$\frac{S(b)}{S_{\min}} = 1 + \frac{b_{\text{crit}}}{b}, \qquad \frac{E(b)}{E_{\min}} = 1 + \frac{b}{b_{\text{crit}}}$$

<!--en:b8c8314d-->
- **Lote pequeno ($b = 0.1\,b_{\text{crit}}$):** $11\,S_{\min}$ passos, apenas $1.10\,E_{\min}$ de dados.

<!--en:4d16c020-->
- **Cotovelo crítico ($b = b_{\text{crit}}$):** equilíbrio em **$2\,S_{\min}$ passos e $2\,E_{\min}$ de dados**.

<!--en:13532b42-->
- **Superdimensionado ($b = 10\,b_{\text{crit}}$):** economiza $<50\%$ dos passos frente a $b_{\text{crit}}$ pagando $5.5\times$ a conta de dados ($11\,E_{\min}$).

<!--en:cfd6e915-->
::: {.slide title="Por Que o SGD Usa Escalonamento Linear (η ∝ b) Abaixo de b_crit"}

<!--en:7a9e2359-->
[Regra de Escalonamento Linear para Otimizadores Não Normalizados]{.kicker}

<!--en:59405d5a-->
- **Limite de lote pequeno ($b \ll b_{\text{noise}}$):**
  $$\eta_{\text{opt}}(b) = \frac{1}{L\,(1 + b_{\text{noise}}/b)} \approx \frac{b}{L\,b_{\text{noise}}} \implies \eta(b) = \frac{b}{b_0}\eta_0$$

<!--en:31a689fa-->
- **Equivalência de trajetória e de piso de ruído (Goyal et al., 2017):** $k = b/b_0$ passos pequenos em $(\eta_0, b_0)$ equivalem a um passo em $(k\eta_0, kb_0)$ mantendo constantes $\eta/b$ (e o excesso de perda $\frac{\eta\operatorname{tr}\boldsymbol{\Sigma}}{4b}$).

<!--en:f36d7d5d-->
- **Saturação além de $b_{\text{crit}}$:** para $b \gg b_{\text{crit}}$, $\eta_{\text{opt}} \to 1/L$; escalonar linearmente além de $b_{\text{crit}}$ viola $\eta < 2/L$.

<!--en:75643f1f-->
::: {.slide title="Por Que o Adam Usa Escalonamento √b (η ∝ √b) Abaixo de b_crit"}

<!--en:03b6e839-->
[Regra da Raiz Quadrada para Otimizadores Adaptativos]{.kicker}

<!--en:d2a0edf1-->
Por que o **Adam / AdamW** requer **escalonamento por raiz quadrada** $\eta(b) = \sqrt{b/b_0}\,\eta_0$ em vez de escalonamento linear no regime dominado por ruído (Malladi et al., 2022)?

<!--en:253ba539-->
- Considere uma coordenada cujo gradiente de minilote tem média verdadeira $\bar{g}$ e ruído amostral $z\,\frac{\sigma}{\sqrt{b}}$ ($z \sim \mathcal{N}(0, 1)$) com $\frac{\sigma}{\sqrt{b}} \gg |\bar{g}|$.

<!--en:d16b6c14-->
- **O denominador do Adam já escala com $\sqrt{b}$:** como $\sqrt{\hat{v}_t} \approx \sqrt{\bar{g}^2 + \sigma^2/b} \approx \frac{\sigma}{\sqrt{b}}$, dividir por $\sqrt{\hat{v}_t}$ amplifica automaticamente a deriva do sinal por $\sqrt{b}$:
  $$\Delta x_t \approx -\eta\,\frac{\bar{g} + z\,\sigma/\sqrt{b}}{\sigma/\sqrt{b}} = \underbrace{-\eta\,\frac{\sqrt{b}}{\sigma}\,\bar{g}}_{\text{Deterministic drift}} \;-\; \underbrace{\eta\,z}_{\text{Unit-variance step noise}}$$

<!--en:d180120e-->
- **Igualando $k = b/b_0$ passos pequenos em $1$ passo grande:** ao longo de $k$ passos pequenos em $(\eta_0, b_0)$, a deriva acumulada é $k \cdot \eta_0\frac{\sqrt{b_0}}{\sigma}\bar{g}$ e a variância acumulada do ruído é $k\,\eta_0^2$. Um único passo no tamanho de lote $b = k b_0$ iguala **ambas**, a deriva acumulada e a variância acumulada, quando:
  $$\eta(b) = \sqrt{k}\,\eta_0 = \sqrt{\frac{b}{b_0}}\;\eta_0$$

<!--en:5ffde008-->
::: {.slide title="Escalonamento Empírico de Passos até o Alvo em TinyLM"}

<!--en:ea2b44d4-->
[Varredura no Modelo de Linguagem]{.kicker}

<!--en:5814ab3c-->
- Treinando `TinyLM` com o Adam ($\eta = 0.003\sqrt{b/64}$) até uma perda de validação retida de $1.9$ nats sobre $b \in \{4, 16, 64, 256\}$ sequências:
  - **$b = 4 \to 16$ ($4\times$):** os passos caem cerca de **$3\times$** ($\approx 4{,}000 \to 1{,}200$), acompanhando de perto a reta tracejada de escalonamento perfeito ($S \propto 1/b$).
  - **$b = 64 \to 256$ ($4\times$):** os passos caem apenas cerca de **$2\times$** ($\approx 430 \to 215$), dobrando o total de sequências processadas ($\approx 27{,}000 \to 55{,}000$) à medida que $b$ cruza $b_{\text{crit}} \sim 100$.

<!--en:0946aceb-->
::: {.slide title="Escalonamento Empírico de Passos até o Alvo em FashionCNN"}

<!--en:e864ea36-->
[Varredura no Classificador de Imagens]{.kicker}

<!--en:2a3e27f0-->
- Treinando `FashionCNN` com o Adam até a perda $0.35$ sobre $b \in \{8, 32, 128, 512, 2048\}$ imagens:
  - **$b = 8 \to 32 \to 128$:** reduções quase lineares no número de passos (de $2{,}300\text{--}3{,}000$ passos para cerca de $700$ e depois cerca de $240$) com custo total de exemplos subindo lentamente ($\sim 19{,}000\text{--}32{,}000$ imagens).
  - **$b = 512 \to 2{,}048$ ($4\times$):** economiza apenas cerca de um terço dos passos ($\approx 120 \to 80$) enquanto quase triplica a conta de dados para $163{,}840$ imagens.

<!--en:252d2a8d-->
::: {.slide title="Ajustando S_min e b_crit por Mínimos Quadrados em 1/b"}

<!--en:cafa72dc-->
[Extraindo o Tamanho Crítico de Lote]{.kicker}

<!--en:353e1abf-->
- Como $S(b) = S_{\min}\!\left(1 + \frac{b_{\text{crit}}}{b}\right) = S_{\min} + (S_{\min}b_{\text{crit}})\frac{1}{b}$ é linear em $1/b$, a regressão linear ponderada extrai ambas as assíntotas diretamente das contagens de passos:
  - **Intercepto:** piso mínimo de passos em lote completo $S_{\min}$.
  - **Inclinação / intercepto:** tamanho crítico de lote empírico $b_{\text{crit}}$.

<!--en:af54f005-->
- Os valores ajustados ($b_{\text{crit}} \sim 80\text{--}110$ sequências em `TinyLM` e $b_{\text{crit}} \sim 200\text{--}350$ imagens em `FashionCNN`) concordam em ordem de grandeza com o nosso estimador de ruído de dois lotes $b_{\text{noise}}$.

<!--en:8f8f847c-->
::: {.slide title="Colapso sobre a Curva Universal Normalizada de Pareto"}

<!--en:0bdf4442-->
[Fronteira entre Passos e Exemplos]{.kicker}

<!--en:6714c7de-->
- Eliminar $b / b_{\text{crit}}$ entre $\frac{S(b)}{S_{\min}} = 1 + \frac{b_{\text{crit}}}{b}$ e $\frac{E(b)}{E_{\min}} = 1 + \frac{b}{b_{\text{crit}}}$ (em que $E_{\min} = b_{\text{crit}}S_{\min}$) produz uma hipérbole independente da arquitetura:
  $$\left(\frac{E}{E_{\min}} - 1\right)\left(\frac{S}{S_{\min}} - 1\right) = 1$$

<!--en:242f807a-->
- Reescalonar `TinyLM` e `FashionCNN` pelos respectivos pares ajustados $(S_{\min}, E_{\min})$ colapsa ambos os modelos sobre essa única curva:
  - **Ramo superior esquerdo ($b \ll b_{\text{crit}}$):** eficiente em dados ($E \approx E_{\min}$), muitos passos seriais.
  - **Cotovelo ($b = b_{\text{crit}}$):** $(2E_{\min}, 2S_{\min})$.
  - **Ramo inferior direito ($b \gg b_{\text{crit}}$):** a contagem de passos satura ($S \approx S_{\min}$) enquanto o custo de dados explode.

<!--en:2f9104b8-->
::: {.slide title="Verificando a Regra de Escalonamento Linear (η ∝ b) para o SGD"}

<!--en:e4d53194-->
[SGD com Momento em FashionCNN]{.kicker}

<!--en:dd7a785c-->
- Com orçamento fixo de dados de $E = 12{,}800$ imagens ($1/5$ de época), varremos o SGD com momento ($\beta = 0.9$) sobre uma grade de taxas de aprendizado em fatores de $2$ para $b = 8$ ($1{,}600$ passos) e $b = 64$ ($200$ passos):
  - Aumentar o tamanho de lote em **$8\times$ ($8 \to 64$)** desloca a curva de perda em U e sua taxa de aprendizado ótima para a direita em **$4\text{--}8\times$** ($0.0125 \to 0.05\text{--}0.10$).
  - Manter $\eta$ sem escalonamento em $0.0125$ ao passar para $b = 64$ subdimensiona severamente o orçamento da execução de $200$ passos.

<!--en:4739626c-->
::: {.slide title="Verificando a Regra da Raiz Quadrada (η ∝ √b) para o Adam"}

<!--en:83198386-->
[Adam em FashionCNN sob Aumento de 64× no Lote]{.kicker}

<!--en:362b9bed-->
- Com o mesmo orçamento de $12{,}800$ imagens, aumentamos o tamanho do lote em **$64\times$ ($b = 2 \to 128$)** sob o Adam em uma grade de $13$ pontos em fatores de $2$:
  - **Sem escalonamento ($1\times$):** $\eta$ fica $4\text{--}8\times$ pequena demais em $b = 128$, perdendo cerca de $0.1$ nats.
  - **Regra da raiz quadrada ($\sqrt{64} = 8\times = 2^3$, $+3$ passos na grade):** atinge o ótimo empírico ($\eta = 0.0064$) ou fica a um ponto de grade dele.
  - **Regra linear ($64\times = 2^6$, $+6$ passos na grade):** ultrapassa o ótimo rumo à parede direita instável: a perda é a pior das três e, nessa taxa ou um ponto de grade acima, permanece em $\log 10 \approx 2.3$, de modo que a rede não aprende nada.

<!--en:c8d6d134-->
::: {.slide title="Rampas Dinâmicas de Lote e Receita Prática de Seleção"}

<!--en:f3151170-->
[Guia Prático de Engenharia]{.kicker}

<!--en:edf89931-->
- **Por que aumentar $b$ em rampa ao longo do treinamento?** Como $b_{\text{noise}}$ pode crescer $10\text{--}100\times$ do passo 0 até o meio do treinamento, execuções de ponta aumentam $b$ dinamicamente em rampa (por exemplo, Llama 3: $4\text{M} \to 16\text{M}$ tokens).

<!--en:0ab6a809-->
- **Protocolo de seleção em quatro etapas:**
  1. Defina $b \ge b_{\text{sat}}$ para saturar os núcleos tensoriais da GPU.
  2. Meça $b_{\text{noise}}$ pós-aquecimento nos passos $300\text{--}500$.
  3. Escolha $b \lesssim 0.3\,b_{\text{crit}}$ (limitado por computação) ou $b \approx b_{\text{crit}}$ (limitado por tempo real).
  4. Escalone $\eta \propto b$ (SGD) ou $\eta \propto \sqrt{b}$ (AdamW) com aquecimento linear.

<!--en:7427cffb-->
::: {.slide title="Teste de Conceitos: Estimador de Dois Lotes e Regras de Escalonamento"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:c6382487-->
Calcule a previsão quantitativa para cada cenário de tamanho de lote:

<!--en:644e8189-->
1. **Estimador de dois lotes:** no passo $500$, medir a média da norma quadrática do gradiente em $b_{\text{s}} = 10$ e $b_{\text{l}} = 100$ resulta em $N_{10} = 1.0$ e $N_{100} = 0.19$. Quais são $\operatorname{tr}\boldsymbol{\Sigma}$, $\|\nabla f\|^2$ e $b_{\text{noise}}$?

<!--en:ce4492b4-->
2. **Adicionando GPUs perto de $b_{\text{crit}}$:** `TinyLM` é treinado com o AdamW em $b = 64$ e $\eta = 3 \times 10^{-3}$, em que $b_{\text{crit}} = 100$. Se você dobrar o tamanho do lote para $b = 128$ em duas GPUs, que taxa de aprendizado a regra da raiz quadrada recomenda, por qual fator cai a contagem de passos $S(b)$ e por qual fator aumenta o total de dados $E(b)$?

<!--en:3e4d835d-->
3. **Por que o aquecimento é obrigatório em $b$ grande:** se $b_{\text{crit}} = 256$ no meio do treinamento, por que não podemos aplicar a taxa escalonada de $\sqrt{256/16} = 4\times$ logo no passo $t = 1$ sem aquecimento?

<!--en:557b98b6-->
**Respostas:**

<!--en:1fcd5d43-->
1. $\operatorname{tr}\boldsymbol{\Sigma} = \frac{1.0 - 0.19}{1/10 - 1/100} = \frac{0.81}{0.09} =$ **$9.0$**; $\|\nabla f\|^2 = 0.19 - \frac{9.0}{100} =$ **$0.10$**; e **$b_{\text{noise}} = \frac{9.0}{0.10} = 90$**.

<!--en:1f81038b-->
2. O escalonamento pela raiz quadrada fornece **$\eta = \sqrt{2} \times 3 \times 10^{-3} \approx 4.24 \times 10^{-3}$**. A contagem de passos cai por $\frac{1 + 100/64}{1 + 100/128} = \frac{2.5625}{1.78125} \approx$ **$1.44\times$** (levando $69\%$ do tempo real em 2 GPUs), enquanto o total de dados processados sobe por $\frac{1 + 128/100}{1 + 64/100} = \frac{2.28}{1.64} \approx$ **$1.39\times$ ($+39\%$ de dados)**.

<!--en:b41602a6-->
3. No passo $t = 0$, $b_{\text{noise}}(0) \approx 2 \ll 256$, de modo que $b = 256$ encontra-se inicialmente bem fundo no regime dominado por curvatura ($b \gg b_{\text{noise}}(0)$), em que uma taxa de aprendizado escalonada em $4\times$ excede o teto inicial de estabilidade.

<!--en:c660a564-->
::: {.slide title="Resumo: Escala de Ruído do Gradiente e Tamanho Crítico de Lote"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:70ad3065-->
| Grandeza / lei | Fórmula matemática | Regime / comportamento de escala | Implicação prática |

<!--en:0802a335-->
| **Norma quadrática do minilote** | $\mathbb{E}\|\hat{\mathbf{g}}_b\|^2 = \|\nabla f\|^2 + \frac{\operatorname{tr}\boldsymbol{\Sigma}}{b}$ | Potência do sinal $+\; 1/b$ potência do ruído | Permite estimar $\operatorname{tr}\boldsymbol{\Sigma}$ e $\|\nabla f\|^2$ a partir de dois lotes $b_{\text{s}} < b_{\text{l}}$ |

<!--en:69e5acbb-->
| **Escala de ruído do gradiente** | $b_{\text{noise}} = \frac{\operatorname{tr}\boldsymbol{\Sigma}}{\|\nabla f\|^2}$ | Pode crescer $10\text{--}100\times$ no treinamento conforme $\|\nabla f\|^2$ cai | Preditor livre da hessiana para o tamanho crítico de lote $b_{\text{crit}}$ |

<!--en:0110c915-->
| **Curva de Pareto passo–dados** | $\frac{S(b)}{S_{\min}} = 1 + \frac{b_{\text{crit}}}{b},\; \frac{E(b)}{E_{\min}} = 1 + \frac{b}{b_{\text{crit}}}$ | Hipérbole universal $(E/E_{\min}-1)(S/S_{\min}-1) = 1$ | Em $b = b_{\text{crit}}$, $S = 2S_{\min}$ e $E = 2E_{\min}$; retornos decrescentes acima de $b_{\text{crit}}$ |

<!--en:ed60f0a8-->
| **Escalonamento no SGD** | $\eta(b) = \frac{b}{b_0}\,\eta_0$ ($b \ll b_{\text{crit}}$) | Crescimento linear até $b_{\text{crit}}$, depois satura em $1/L$ | Iguala $k$ passos pequenos a $1$ passo grande mantendo o piso de ruído $\eta/b$ |

<!--en:9dab49bd-->
| **Escalonamento no AdamW** | $\eta(b) = \sqrt{\frac{b}{b_0}}\,\eta_0$ ($b \ll b_{\text{crit}}$) | Crescimento por raiz quadrada pois $\sqrt{\hat{v}_t} \approx \sigma/\sqrt{b}$ já traz $\sqrt{b}$ | Combine com aquecimento linear (ou rampa de tamanho de lote) para lidar com $b_{\text{noise}}(0)$ pequeno |
