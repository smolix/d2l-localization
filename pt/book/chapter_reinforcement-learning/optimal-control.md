<!--en:e68f4615-->
# Controle Ótimo, LQR e Controle Preditivo Baseado em Modelo

<!--en:25f0563b-->
A programação dinâmica (:numref:`sec_valueiter`) resolveu o lago escorregadio varrendo uma tabela de dezesseis valores de estado até que a equação de otimalidade de Bellman valesse em todas as células, e todos os métodos vistos desde então — do Q-learning à clonagem de comportamento — mantiveram uma linha de tabela por estado. O que acontece quando o estado é um vetor contínuo $\mathbf{x}_t \in \mathbb{R}^d$ de posições, ângulos e velocidades, como no veículo da :numref:`sec_mdp`, e a ação é um controle contínuo $\mathbf{u}_t \in \mathbb{R}^m$ que atua por meio de uma dinâmica conhecida $\mathbf{x}_{t+1} = f(\mathbf{x}_t, \mathbf{u}_t)$? Grades não escalam: particionar cada uma das $d$ coordenadas em $100$ faixas produz $100^d$ células, a *maldição da dimensionalidade* de Bellman :cite:`BellmanDPBook`.

<!--en:2d9364b2-->
A teoria de controle resolveu esse problema em espaços contínuos de estado e de ação muito antes do aprendizado por reforço profundo, partindo de uma observação algébrica devida a :citet:`Kalman.1960`. Quando a dinâmica de transição é linear no estado e no controle, e o custo de um passo é quadrático em ambos, a programação dinâmica reversa de Bellman preserva a forma quadrática da função valor em todos os passos. Em vez de uma tabela com $100^d$ elementos, a função valor exata $V_t(\mathbf{x}) = \mathbf{x}^\top \mathbf{P}_t \mathbf{x}$ é parametrizada por uma matriz simétrica $d \times d$, $\mathbf{P}_t$, com apenas $d(d+1)/2$ números independentes. O backup de Bellman reduz-se à *recursão de Riccati*, e a política ótima é uma lei linear de realimentação de estado $\mathbf{u}_t^* = -\mathbf{K}_t \mathbf{x}_t$: o *Regulador Linear-Quadrático* (LQR) :cite:`Kalman.1960,Anderson.Moore.2007`.

<!--en:347d1d6a-->
A maioria dos sistemas físicos é não linear, e atuadores saturam. Duas ideias estendem o LQR ao controle contínuo não linear e formam a espinha dorsal da moderna otimização de trajetórias e da robótica :cite:`Tedrake.2023,Bertsekas.2025`. Primeiro, o *LQR iterativo* (iLQR) :cite:`Li.Todorov.2004` lineariza repetidamente a dinâmica não linear e aproxima quadraticamente o custo ao redor de uma trajetória candidata, resolvendo um problema LQR variante no tempo na passagem reversa para aprimorar a trajetória na passagem direta. Segundo, o *Controle Preditivo Baseado em Modelo* (MPC) :cite:`Rawlings.Mayne.Diehl.2017` converte a otimização de trajetórias de horizonte finito em uma política em malha fechada: em cada passo $t$, resolve novamente o problema de controle em um horizonte móvel de antevisão a partir do estado medido atual $\mathbf{x}_t$, aplica apenas o primeiro controle $\mathbf{u}_{t|t}^*$ e replaneja no passo $t+1$. Esta seção desenvolve o LQR, o iLQR e o MPC de horizonte móvel, mostrando onde a realimentação linear local basta, onde é indispensável bombear energia de forma não linear e como o MPC prepara o terreno para o planejamento com dinâmicas neurais aprendidas na :numref:`sec_model_based`.

<!--en:ad8ea4d7-->
## Regulação Linear-Quadrática

<!--en:f01a288f-->
### Dinâmica em Espaço de Estados e Custos Quadráticos

<!--en:fc623c45-->
Na notação de controle, escreve-se um estado contínuo como $\mathbf{x}_t \in \mathbb{R}^d$ e uma ação (ou entrada de controle) como $\mathbf{u}_t \in \mathbb{R}^m$. Enquanto o aprendizado por reforço maximiza uma recompensa $r(\mathbf{x}_t, \mathbf{u}_t)$, o controle ótimo minimiza um custo de estágio $c(\mathbf{x}_t, \mathbf{u}_t) = -r(\mathbf{x}_t, \mathbf{u}_t)$. Um sistema linear em tempo discreto evolui segundo

<!--en:7c80c399-->
em que $\mathbf{A} \in \mathbb{R}^{d \times d}$ é a matriz de transição de estado e $\mathbf{B} \in \mathbb{R}^{d \times m}$ é a matriz de entrada de controle (a contraparte em tempo discreto das EDOs lineares na :numref:`sec_mdl-odes-solvers`). O estado-alvo é a origem $\mathbf{x} = \mathbf{0}$. Ao longo de um horizonte finito de $H$ passos, minimizamos o custo quadrático total

<!--en:8e23e83b-->
em que $\mathbf{Q} \succeq \mathbf{0}$ e $\mathbf{Q}_H \succeq \mathbf{0}$ são matrizes simétricas semidefinidas positivas $d \times d$ de custo de estado, e $\mathbf{R} \succ \mathbf{0}$ é uma matriz simétrica definida positiva $m \times m$ de custo de controle. Exigir $\mathbf{R} \succ \mathbf{0}$ garante que grandes esforços de controle sempre recebam penalidade estritamente positiva, de modo que a minimização de um passo sobre $\mathbf{u}_t$ admita solução finita única.

<!--en:6f1c41ad-->
### Programação Dinâmica Contínua Exata e a Recursão de Riccati

<!--en:be89e91c-->
Seja $V_t(\mathbf{x})$ o custo restante ótimo a partir do estado $\mathbf{x}$ no passo $t \in \{0, \ldots, H\}$. No passo terminal $t = H$, não resta nenhum controle e $V_H(\mathbf{x}) = \mathbf{x}^\top \mathbf{P}_H \mathbf{x}$ com $\mathbf{P}_H = \mathbf{Q}_H$. Retrocedendo de $t+1$ para $t$, a forma de horizonte finito da equação de otimalidade de Bellman (:numref:`sec_valueiter`) estabelece que

<!--en:1458829c-->
Suponha por indução reversa que $V_{t+1}(\mathbf{x}') = {\mathbf{x}'}^\top \mathbf{P}_{t+1} \mathbf{x}'$ para uma matriz simétrica semidefinida positiva $\mathbf{P}_{t+1} \succeq \mathbf{0}$. Substituir $\mathbf{x}' = \mathbf{A}\mathbf{x} + \mathbf{B}\mathbf{u}$ expande a função valor de ação entre colchetes $Q_t(\mathbf{x}, \mathbf{u})$ em uma forma quadrática estritamente convexa em $\mathbf{u}$:

<!--en:b406a119-->
Igualando a zero o gradiente em relação a $\mathbf{u}$,

<!--en:36c6c7ef-->
obtemos o único controle ótimo em forma fechada:

<!--en:92801560-->
Substituir $\mathbf{u} = -\mathbf{K}_t \mathbf{x}$ de volta em $Q_t(\mathbf{x}, \mathbf{u})$ confirma que $V_t(\mathbf{x}) = \mathbf{x}^\top \mathbf{P}_t \mathbf{x}$ permanece puramente quadrática, em que $\mathbf{P}_t$ obedece à *recursão reversa de Riccati em tempo discreto*:

<!--en:bad37c53-->
A recursão executa uma única varredura reversa a partir de $\mathbf{P}_H = \mathbf{Q}_H$, sem depender de nenhum estado específico. Operar o sistema torna-se então muito leve: em cada passo, o controlador mede $\mathbf{x}_t$ e o multiplica pelo ganho armazenado, como mostra a :numref:`fig_rl_lqr_loop`.

<!--en:5e9dfeb3-->
![O LQR em malha fechada. O controlador multiplica o estado medido $\mathbf{x}_t$ pelo ganho $-\mathbf{K}_t$, o sistema (a *planta*, na terminologia de controle) responde com o próximo estado, que por sua vez é medido no passo seguinte. Todos os ganhos são calculados pela recursão reversa de Riccati antes do início do laço.](../img/mdl-rl-lqr-loop.svg)

<!--en:f92e6997-->
Três propriedades da :eqref:`eq_lqr_gain` e da :eqref:`eq_riccati_recursion` merecem destaque:

<!--en:b3867507-->
1. **Ausência de maldição da dimensionalidade:** cada backup de Bellman substitui uma minimização sobre um espaço contínuo de ações $\mathbb{R}^m$ e sobre todos os estados em $\mathbb{R}^d$ por operações matriciais de custo $O(d^3 + m^3)$ sobre $\mathbf{P}_{t+1}$.

<!--en:984fbcb8-->
2. **Ganho linear de realimentação:** a política ótima $\pi_t^*(\mathbf{x}) = -\mathbf{K}_t \mathbf{x}$ é linear no estado, e a matriz de ganho $\mathbf{K}_t \in \mathbb{R}^{m \times d}$ depende apenas de $(\mathbf{A}, \mathbf{B}, \mathbf{Q}, \mathbf{R})$, não do estado inicial $\mathbf{x}_0$.

<!--en:f5827be8-->
3. **Equivalência à certeza:** mesmo que um ruído independente de média zero $\mathbf{w}_t$ com covariância $\boldsymbol{\Sigma}$ seja somado à transição ($\mathbf{x}_{t+1} = \mathbf{A}\mathbf{x}_t + \mathbf{B}\mathbf{u}_t + \mathbf{w}_t$), o termo cruzado $\mathbb{E}[\mathbf{w}_t^\top \mathbf{P}_{t+1}(\mathbf{A}\mathbf{x}_t + \mathbf{B}\mathbf{u}_t)]$ se anula, acrescentando apenas a constante $\textrm{tr}(\mathbf{P}_{t+1}\boldsymbol{\Sigma})$ à função valor e deixando inalterada a matriz ótima de realimentação $\mathbf{K}_t$ (exercício :exref:`ex_optimal-control-certainty-equivalence`).

<!--en:02354bfa-->
Quando o horizonte $H \to \infty$ (sob condições padrão de controlabilidade e observabilidade), $\mathbf{P}_t$ converge para uma solução estacionária $\mathbf{P}_\infty$ da *Equação Algébrica de Riccati em Tempo Discreto* (DARE), e o controlador invariante no tempo $\mathbf{u}_t = -\mathbf{K}_\infty \mathbf{x}_t$ estabiliza a dinâmica em malha fechada $\mathbf{x}_{t+1} = (\mathbf{A} - \mathbf{B}\mathbf{K}_\infty)\mathbf{x}_t$ de modo que todos os autovalores de $\mathbf{A} - \mathbf{B}\mathbf{K}_\infty$ fiquem estritamente dentro do círculo unitário, $\rho(\mathbf{A} - \mathbf{B}\mathbf{K}_\infty) < 1$.

<!--en:b52bbe6e-->
### O Duplo Integrador

<!--en:48209fb7-->
Testamos `riccati_lqr` no veículo do exemplo de aumento de estado da :numref:`sec_mdp`: uma massa unitária movendo-se sobre uma reta com estado $\mathbf{x}_t = (p_t, v_t)^\top$ (posição e velocidade), controle $u_t$ (aceleração) e passo temporal $\Delta t = 0.1$. Pelas leis de Newton, $p_{t+1} = p_t + v_t \Delta t + \frac{1}{2} u_t \Delta t^2$ e $v_{t+1} = v_t + u_t \Delta t$. Penalizamos desvios de posição e velocidade com $\mathbf{Q} = \textrm{diag}(1.0, 0.1)$ e varremos o peso do esforço de controle $r_u \in \{0.01, 0.10, 1.00\}$ em $\mathbf{R} = [r_u]$:

<!--en:593574f7-->
Podemos também traçar as trajetórias de posição em malha fechada $p_t$ partindo de $\mathbf{x}_0 = (1, 0)^\top$ sob as três penalidades de esforço de controle:

<!--en:deb10f65-->
Observe as duas componentes da lei estacionária de realimentação $u_t^* = -k_p p_t - k_v v_t$: a programação dinâmica deduziu automaticamente um controlador *proporcional-derivativo* (PD), reagindo ao erro de posição $p_t$ com ganho $k_p$ e amortecendo a velocidade $v_t$ com ganho $k_v$. Quando o esforço de controle é barato ($R = 0.01$), o LQR escolhe ganhos agressivos $\mathbf{K}_\infty = [7.613, 4.585]$ que contraem a norma do estado à taxa $\rho(\mathbf{A} - \mathbf{B}\mathbf{K}_\infty) = 0.761$ por passo; quando o esforço de controle é caro ($R = 1.00$), usa acelerações suaves $\mathbf{K}_\infty = [0.930, 1.395]$ com taxa de contração $\rho = 0.930$ e custo cumulativo maior $V_0(\mathbf{x}_0) = \mathbf{x}_0^\top \mathbf{P}_\infty \mathbf{x}_0$ ($P_{00} = 15.00$ vs. $6.02$).

<!--en:38ae19ce-->
## Linearizando um Sistema Não Linear ao Redor de um Equilíbrio

<!--en:d141faa3-->
### Linearização Analítica do `Pendulum-v1`

<!--en:5ba48bcf-->
Considere agora um benchmark físico que nos acompanhará pelo restante deste capítulo e pelo :numref:`chap_deep_rl`: o pêndulo invertido (`Pendulum-v1`). Uma haste rígida de massa $m = 1$ e comprimento $l = 1$ gira em torno de um pivô em uma extremidade sob gravidade $g = 10$, acionada por um torque motor limitado $u_t \in [-2, 2]$. Seu estado contínuo é $\mathbf{x}_t = (\vartheta_t, \dot\vartheta_t)^\top$, em que $\vartheta_t$ é o ângulo medido a partir da vertical superior ($\vartheta = 0$ na vertical para cima, $\vartheta = \pi$ pendente para baixo) e $\dot\vartheta_t \in [-8, 8]$ é a velocidade angular. Como o torque gravitacional máximo na horizontal ($\vartheta = \pi/2$) vale $mgl/2 = 5 > 2$, o motor é *subatuado*: não consegue erguer a haste diretamente da posição inferior até o topo em um único empurrão. Ao longo de um passo de simulação de $\Delta t = 0.05\text{ s}$, a transição de Euler semi-implícita $\mathbf{x}_{t+1} = f(\mathbf{x}_t, u_t)$ é

<!--en:4ad09bd2-->
com a velocidade angular limitada a $[-8, 8]$. Cada passo incorre no custo quadrático de estágio $c(\vartheta_t, \dot\vartheta_t, u_t) = \vartheta_t^2 + 0.1\,\dot\vartheta_t^2 + 0.001\,u_t^2$ (com $\vartheta_t$ reduzido a $[-\pi, \pi]$, correspondendo a $\mathbf{Q} = \textrm{diag}(1.0, 0.1)$ e $\mathbf{R} = [[0.001]]$), ou equivalentemente emite a recompensa $r_t = -c(\vartheta_t, \dot\vartheta_t, u_t)$. Episódios padrão do benchmark duram $200$ passos ($10\text{ s}$): um pêndulo sem controle obtém retorno entre cerca de $-1{,}200$ e $-1{,}500$, ao passo que um controlador capaz de erguer a haste e equilibrá-la no topo alcança média em torno de $-200$ ou melhor sobre os estados iniciais aleatórios do benchmark. Aqui planejamos diretamente usando as equações de movimento conhecidas da :eqref:`eq_pendulum_discrete`; a :numref:`sec_deeprl`, a :numref:`sec_sac` e a :numref:`sec_model_based` retornarão exatamente a esse benchmark quando o agente precisar agir ou aprender um modelo de dinâmica sem conhecer a física.

<!--en:8552cd51-->
A postura vertical superior $\mathbf{x}^* = (0, 0)^\top$ com torque nulo $u^* = 0$ é um ponto fixo, $f(\mathbf{x}^*, u^*) = \mathbf{x}^*$. Perto de qualquer par de referência $(\bar{\mathbf{x}}, \bar{u})$, uma expansão de Taylor de primeira ordem aproxima a transição não linear por um modelo linear local nos desvios $\delta\mathbf{x}_t = \mathbf{x}_t - \bar{\mathbf{x}}$ e $\delta u_t = u_t - \bar{u}$:

<!--en:87d91525-->
Diferenciar a :eqref:`eq_pendulum_discrete` em relação a $(\vartheta_t, \dot\vartheta_t)$ e $u_t$ fornece $\partial\dot\vartheta_{t+1}/\partial\vartheta_t = \frac{3g}{2l}\cos(\vartheta_t)\Delta t$ e $\partial\dot\vartheta_{t+1}/\partial u_t = \frac{3}{ml^2}\Delta t$:

<!--en:6ff9e26c-->
No ponto fixo vertical superior, a jacobiana em malha aberta $\mathbf{A}$ possui um autovalor instável $\lambda_1 = 1.2133 > 1$: qualquer pequena inclinação cresce exponencialmente a mais de $21\%$ por passo, tal como visto no retrato de fase da :numref:`sec_mdl-odes-solvers`. Resolver a recursão de Riccati com as matrizes de custo do `Pendulum-v1`, $\mathbf{Q} = \textrm{diag}(1, 0.1)$ e $\mathbf{R} = [[0.001]]$, produz o ganho de realimentação $\mathbf{K}_\infty = [19.693, 5.263]$, trazendo ambos os autovalores em malha fechada para dentro do círculo unitário ($\lambda_1 = 0.8537, \lambda_2 = 0.2467$).

<!--en:929b3736-->
### Saturação de Torque e a Bacia de Atração

<!--en:bf42e44a-->
Até que distância do topo esse controlador linear consegue segurar o pêndulo quando o torque do motor é limitado a $[-2, 2]$? O torque gravitacional que puxa o pêndulo para baixo vale $\frac{1}{2}mgl\sin\vartheta = 5\sin\vartheta$, enquanto o motor fornece no máximo $|u| = 2$. Assim que $|\vartheta| > \arcsin(2/5) \approx 0.412\text{ rad}$ ($23.6^\circ$), a gravidade supera o torque estático máximo do motor. Testamos a política LQR com recorte $u_t = \textrm{clip}(-\mathbf{K}_\infty \mathbf{x}_t, -2, 2)$ no pêndulo não linear completo a partir de cinco ângulos iniciais $\vartheta_0$ em repouso:

<!--en:e0b29754-->
Dentro do limiar estático de sustentação ($\vartheta_0 = 0.20$ e $0.40\text{ rad}$), o LQR linear conduz o pêndulo diretamente à posição vertical ($\vartheta_{200} = 0.000$) com custo quase nulo (retornos de $-0.32$ e $-2.97$). Logo fora desse limiar ($\vartheta_0 = 0.50\text{ rad}$), mesmo o torque negativo máximo $u = -2$ não consegue deter a queda, e a haste continua oscilando pela parte inferior após 200 passos (retorno de $-770.94$). Além do limiar, o desfecho deixa de ser monótono em $\vartheta_0$. Partindo de $0.60\text{ rad}$, a haste também cai, mas após algumas oscilações acaba subindo devagar o bastante para o controlador recortado capturá-la (retorno de $-546.37$). Trata-se de sorte, não de controle deliberado. Partindo do ponto mais baixo ($\vartheta_0 = \pi$), o controlador linear obtém $-1471.86$ e jamais alcança o topo. Como o motor é subatuado ($u_{\max} = 2 < 5$), erguer a haste a partir de $\vartheta_0 = \pi$ exige *bombeamento de energia*: empurrar em uma direção, inverter o torque quando o pêndulo cruza o fundo de volta para acumular energia cinética e potencial e só comutar para estabilização no topo quando a haste penetra na bacia superior de captura.

<!--en:6782f321-->
## Otimização Não Linear de Trajetórias via LQR Iterativo

<!--en:eaf66320-->
### Linearizando ao Longo de uma Trajetória

<!--en:7af0af04-->
Uma única linearização em $(\mathbf{0}, 0)$ desconhece por completo a curvatura não linear de sin$(\vartheta)$ ao longo de uma subida desde $\vartheta_0 = \pi$. A *Regulação Linear-Quadrática Iterativa* (iLQR) :cite:`Li.Todorov.2004` — uma variante de Gauss–Newton da Programação Dinâmica Diferencial :cite:`Mayne.1966` — lineariza, em vez disso, ao longo de toda uma trajetória nominal.

<!--en:38d13582-->
Para impor suavemente o limite de torque $u_t \in [-2, 2]$ sem quinas não diferenciáveis de recorte, parametrizamos $u_t = 2\tanh(v_t)$ por meio de uma variável de controle irrestrita $v_t \in \mathbb{R}$. Dada qualquer sequência nominal de controles $\bar{v}_{0:H-1}$ e seu rollout direto $\bar{\mathbf{x}}_{0:H}$ sob a dinâmica não linear verdadeira $\mathbf{x}_{t+1} = f(\mathbf{x}_t, v_t)$ (sem o recorte de velocidade, que a subida abaixo nunca atinge), cada iteração do iLQR realiza duas passagens:

<!--en:afcc99c6-->
1. **Passagem reversa de Riccati ao longo de $(\bar{\mathbf{x}}_{0:H}, \bar{v}_{0:H-1})$:** em cada passo $t = H-1, \ldots, 0$, calcule as jacobianas locais $\mathbf{A}_t = \frac{\partial f}{\partial \mathbf{x}}(\bar{\mathbf{x}}_t, \bar{v}_t)$ e $\mathbf{B}_t = \frac{\partial f}{\partial v}(\bar{\mathbf{x}}_t, \bar{v}_t)$, e monte uma aproximação de Taylor de segunda ordem da perturbação do valor de ação $\delta Q_t(\delta\mathbf{x}_t, \delta v_t)$ a partir dos gradientes do custo de estágio $(\boldsymbol{\ell}_{\mathbf{x},t}, \ell_{v,t})$, de suas hessianas $(\mathbf{L}_{\mathbf{x}\mathbf{x},t}, \ell_{vv,t})$ e do gradiente $\mathbf{v}_{\mathbf{x},t+1}$ e da hessiana $\mathbf{V}_{\mathbf{x}\mathbf{x},t+1}$ do valor no próximo passo:

   $$
   \begin{aligned}
   \mathbf{q}_{\mathbf{x},t} &= \boldsymbol{\ell}_{\mathbf{x},t} + \mathbf{A}_t^\top \mathbf{v}_{\mathbf{x},t+1}, \qquad q_{v,t} = \ell_{v,t} + \mathbf{B}_t^\top \mathbf{v}_{\mathbf{x},t+1}, \\
   \mathbf{Q}_{\mathbf{x}\mathbf{x},t} &= \mathbf{L}_{\mathbf{x}\mathbf{x},t} + \mathbf{A}_t^\top \mathbf{V}_{\mathbf{x}\mathbf{x},t+1}\mathbf{A}_t, \qquad \mathbf{q}_{v\mathbf{x},t} = \mathbf{B}_t^\top \mathbf{V}_{\mathbf{x}\mathbf{x},t+1}\mathbf{A}_t, \\
   q_{vv,t} &= \ell_{vv,t} + \mu + \mathbf{B}_t^\top \mathbf{V}_{\mathbf{x}\mathbf{x},t+1}\mathbf{B}_t,
   \end{aligned}
   $$

   em que $\mu > 0$ é um termo de amortecimento de Levenberg–Marquardt. Minimizar em relação a $\delta v_t$ fornece um incremento em malha aberta $k_t = -q_{v,t}/q_{vv,t}$ e um ganho linear local de realimentação $\mathbf{K}_t = -\mathbf{q}_{v\mathbf{x},t}/q_{vv,t}$.

<!--en:361fe6f1-->
2. **Rollout direto com busca linear por retrocesso:** como o modelo linear só é preciso perto de $(\bar{\mathbf{x}}_t, \bar{v}_t)$, simulamos a *dinâmica não linear verdadeira* com tamanho de passo $\alpha \in \{1, 1/2, 1/4, \ldots\}$,

   $$
   \begin{aligned}
   v_t^{\textrm{new}} &= \bar{v}_t + \alpha\, k_t + \mathbf{K}_t(\mathbf{x}_t^{\textrm{new}} - \bar{\mathbf{x}}_t), \\
   \mathbf{x}_{t+1}^{\textrm{new}} &= f(\mathbf{x}_t^{\textrm{new}}, v_t^{\textrm{new}}),
   \end{aligned}
   $$
   :eqlabel:`eq_ilqr_forward`

   e aceitamos o primeiro $\alpha$ que reduz o custo não linear verdadeiro da trajetória.

<!--en:d6d8b592-->
Um detalhe de projeto do custo da trajetória é instrutivo. Para bombear energia a partir de $\vartheta_0 = \pi$, o pêndulo precisa primeiro balançar até $\vartheta > \pi$ do lado oposto antes de chicotear de volta rumo a $\vartheta = 0$. Se impusermos uma penalidade quadrática pesada $\vartheta_t^2$ em todos os passos iniciais $t$, um método local de gradiente se recusará a se afastar de $0$ porque $\vartheta_t^2$ aumenta durante o balanço para trás. Atribuir peso leve ao custo de estado durante a fase de balanço ($q_{\textrm{run}} = 0.02$ para $t < H - 20$) e peso alto na janela final de captura ($q_T = 100$ para $t \geq H - 20$) permite que o iLQR use os primeiros passos para bombear energia e os últimos para travar a haste em $(\vartheta, \dot\vartheta) = (0, 0)$:

<!--en:6c2fa944-->
Observe a trajetória que o iLQR descobre em 35 iterações partindo do fundo $(\pi, 0)$:

<!--en:eae7aee9-->
- **Passos 0 a 10 (balanço inicial para trás):** empurra para a esquerda ($u_0 = -1.782$) até $\vartheta_{10} = 2.652\text{ rad}$.

<!--en:cfc48410-->
- **Passos 10 a 30 (bombeamento de energia):** inverte o torque ($u_{10} = +0.965 \to u_{20} = +1.681$), conduzindo o pêndulo pelo fundo até $\vartheta_{30} = 4.038\text{ rad}$ do outro lado para armazenar energia potencial gravitacional.

<!--en:dc509d95-->
- **Passos 30 a 60 (chicotada e captura):** inverte novamente o torque ($u_{30} = -1.807 \to u_{40} = -1.832$), cruzando o fundo a até $5.7\text{ rad/s}$ e ainda mantendo $\dot\vartheta_{40} = -4.440\text{ rad/s}$ ao passar da horizontal ($\vartheta_{40} = 1.567\text{ rad}$) rumo à bacia superior de captura ($\vartheta_{50} = 0.375\text{ rad}$), freando suavemente até o repouso no topo ($\vartheta_{60} = 0.0009\text{ rad}$, $\vartheta_{80} = 0.0001\text{ rad}$, $u_{80} = 0.000$).

<!--en:7e6e2474-->
Esse plano é um ótimo local, e não devemos confundi-lo com a melhor subida possível. Cada iteração do iLQR aprimora a trajetória recebida, de modo que o resultado depende da sequência inicial de controles. `ilqr_swingup` parte de um pequeno impulso nos primeiros 15 passos ($\bar{v}_t = 0.2$) seguido de zeros, com amortecimento $\mu$ fixo. Esse impulso inicial faz diferença: partindo de $\bar{v} = 0$, as mesmas 35 iterações não levam a haste ao repouso no topo. A dependência em relação ao chute inicial reaparece logo abaixo, onde decide se um controlador consegue se recuperar de um impacto.

<!--en:64648dcc-->
## Controle Preditivo Baseado em Modelo de Horizonte Móvel

<!--en:0701b5a3-->
### Planos em Malha Aberta, Tubos Locais de Realimentação e Replanejamento Online

<!--en:a4d41115-->
Uma trajetória ótima $(\bar{\mathbf{x}}_{0:H}, \bar{u}_{0:H-1})$ ainda não constitui um controlador robusto. Podemos executar o plano de três maneiras:

<!--en:474eb915-->
1. **Execução em malha aberta:** aplicar a sequência pré-calculada $\bar{u}_t$ ignorando o estado real $\mathbf{x}_t$. Como a postura vertical é um ponto de sela instável, mesmo uma pequena perturbação ou deriva numérica tira a trajetória de curso.

<!--en:2f4c7d72-->
2. **Rastreamento por LQR variante no tempo (TV-LQR):** usar as matrizes locais de realimentação $\mathbf{K}_t$ calculadas na última passagem reversa do iLQR, aplicando $v_t = \bar{v}_t + \mathbf{K}_t(\mathbf{x}_t - \bar{\mathbf{x}}_t)$. Isso envolve a trajetória nominal em um tubo linear local de realimentação com custo zero de planejamento online, mas falha se um impacto forte arremessar $\mathbf{x}_t$ para fora do tubo rumo a uma região que exija um novo ciclo de bombeamento de energia.

<!--en:2f5b9dfe-->
3. **Controle Preditivo Baseado em Modelo (MPC) de horizonte móvel:** em cada passo de tempo $t$, observar o estado real $\mathbf{x}_t$, resolver novamente o problema de controle de horizonte finito em uma janela de antevisão partindo de $\mathbf{x}_t$ (inicializada com aquecimento pelo plano do passo anterior deslocado em um passo), aplicar *apenas o primeiro controle* $u_{t|t}^*$ e repetir o processo em $t+1$ :cite:`Rawlings.Mayne.Diehl.2017`.

<!--en:1b060e36-->
Nossa função `mpc_action` define dois detalhes práticos do terceiro esquema. O primeiro é o comprimento da janela: como o plano deslocado tem um passo a menos que o anterior, a janela começa nos 80 passos do plano nominal e encolhe junto com ele; assim que restam `H_min` $= 25$ passos, o plano é preenchido com zeros ao final e a janela passa a deslizar mantendo esse comprimento. O segundo detalhe é o que fazer quando a inicialização aquecida falha. Como o iLQR é um método local, um plano inicializado pelo anterior permanece próximo da trajetória antiga mesmo quando ela não alcança mais o topo. Se o plano reotimizado terminar a mais de $0.2\text{ rad}$ da vertical, `mpc_action` o descarta e planeja uma nova subida do zero ao longo de `H_mpc` $= 60$ passos ($3\text{ s}$), partindo do mesmo impulso inicial usado por padrão em `ilqr_swingup`.

<!--en:64104767-->
Comparamos os três controladores ao longo de $T = 120$ passos partindo de $\mathbf{x}_0 = (\pi, 0)$ quando um impulso externo de velocidade angular $\Delta\dot\vartheta \in \{0.0, +0.5, +2.2\}\text{ rad/s}$ atinge o pêndulo no passo $t = 45$, exatamente quando ele acaba de cruzar a horizontal rumo à bacia superior de captura:

<!--en:a744764b-->
A :numref:`fig_rl_optimal_control` coloca lado a lado as três etapas desta seção: as curvas de nível de valor do LQR local e a fronteira de saturação de torque ao redor do equilíbrio vertical, a trajetória de bombeamento de energia do iLQR no plano de fase $(\vartheta, \dot\vartheta)$ e as trajetórias de rejeição de perturbação sob o impulso forte $\Delta\dot\vartheta = +2.2\text{ rad/s}$ em $t = 45$.

<!--en:f1f9ce22-->
![Controle ótimo do LQR local ao MPC de horizonte móvel. (a) Curvas de nível do custo restante $V_\infty(\mathbf{x}) = \mathbf{x}^\top\mathbf{P}_\infty\mathbf{x}$ do LQR vertical e fronteira estática de sustentação $|\vartheta| \leq \arcsin(2/5) \approx 0.412\text{ rad}$ (pontilhada): partir de $\vartheta_0 = 0.40\text{ rad}$ converge para a origem (azul), ao passo que $\vartheta_0 = 0.50\text{ rad}$ satura o torque do motor $|u| \leq 2$ e despenca (laranja tracejado). (b) A trajetória de subida de 80 passos do iLQR no plano de fase $(\vartheta, \dot\vartheta)$, bombeando de $(\pi, 0)$ até $\vartheta_{30} = 4.04\text{ rad}$ antes de chicotear pelo fundo até o equilíbrio vertical $(0, 0)$. (c) Ângulo reduzido $\vartheta_t$ quando um impulso $\Delta\dot\vartheta = +2.2\text{ rad/s}$ incide em $t = 45$ ($2.25\text{ s}$, linha vertical pontilhada): malha aberta e TV-LQR falham, enquanto o MPC de horizonte móvel planeja uma nova subida e retorna a $\vartheta = 0$.](../img/mdl-rl-optimal-control.svg)

<!--en:c494df1b-->
Os três níveis de perturbação em nosso benchmark do pêndulo separam claramente os três controladores:

<!--en:827bdd9c-->
- **Sem perturbação ($\Delta\dot\vartheta = 0.0$):** todos os três erguem o pêndulo, obtendo retornos entre $-332$ e $-334$ ao longo dos 120 passos. Esses valores ficam abaixo dos $-200$ citados para o benchmark por duas razões: partimos do fundo, o pior estado possível, enquanto o benchmark tira a média sobre inícios aleatórios; além disso, o iLQR minimiza seu próprio custo de trajetória — com peso leve no estado durante o balanço — e não a recompensa do pêndulo usada para pontuar o retorno. Nos 40 passos finais após $t=80$, a malha aberta começa a derivar até $\vartheta_{120} = +0.075\text{ rad}$ no ponto de sela instável, enquanto o TV-LQR e o MPC mantêm $\vartheta_{120} = 0.000\text{ rad}$.

<!--en:bf667b07-->
- **Perturbação moderada ($\Delta\dot\vartheta = +0.5\text{ rad/s}$):** a execução em malha aberta é tirada de seu cronograma pré-calculado, cai de volta e termina em $\vartheta_{120} = -2.939\text{ rad}$ (retorno $-502.3$). Tanto o TV-LQR ($\vartheta_{120} = -0.001\text{ rad}$, retorno $-333.9$) quanto o MPC ($\vartheta_{120} = +0.000\text{ rad}$, retorno $-331.7$) absorvem o empurrão e travam a haste na vertical.

<!--en:9ba62eeb-->
- **Perturbação forte ($\Delta\dot\vartheta = +2.2\text{ rad/s}$):** o impacto interrompe a subida e faz o pêndulo despencar de volta ao fundo. A realimentação linear do TV-LQR ao redor da antiga trajetória nominal satura o torque e falha ($\vartheta_{120} = +1.959\text{ rad}$, retorno $-797.9$), pois recuperar-se exige um novo ciclo de bombeamento inexistente em uma vizinhança linear da trajetória antiga. O MPC restaura o pêndulo ao equilíbrio vertical ($\vartheta_{120} = 0.000\text{ rad}$, retorno $-558.2$), devendo isso à regra de reinicialização: no passo do impacto, o plano aquecido perde o topo, de modo que `mpc_action` planeja do zero uma nova subida a partir do estado pós-perturbação e a acompanha dali em diante. Replanejar apenas a partir da inicialização aquecida não recuperaria a haste, pois o plano aquecido permanece preso perto da trajetória antiga.

<!--en:d06401f6-->
### Do Controle Clássico ao Aprendizado por Reforço

<!--en:ef0d2db7-->
A :numref:`tab_control_vs_rl` resume o dicionário entre o controle ótimo clássico e o aprendizado por reforço, mostrando como as próximas seções deste capítulo e do :numref:`chap_deep_rl` relaxam cada suposição do LQR e do iLQR:

<!--en:de521a8c-->
:A ponte entre o controle ótimo clássico e o aprendizado por reforço.

<!--en:b095358b-->
| Conceito | Controle ótimo clássico | Aprendizado por reforço |

<!--en:feae8bf9-->
| Variáveis | estado $\mathbf{x}_t \in \mathbb{R}^d$, controle $\mathbf{u}_t \in \mathbb{R}^m$ | estado $s_t \in \mathcal{S}$, ação $a_t \in \mathcal{A}$ |

<!--en:a470ed08-->
| Objetivo | minimizar o custo cumulativo $\sum_t c(\mathbf{x}_t, \mathbf{u}_t)$ | maximizar o retorno descontado esperado $\mathbb{E}[\sum_t \gamma^t r(s_t, a_t)]$ |

<!--en:97fdce49-->
| Função valor | custo restante $V_t(\mathbf{x}) = \mathbf{x}^\top \mathbf{P}_t \mathbf{x}$ (LQR) | valor de estado $V^\pi(s)$ ou valor de ação $Q^\pi(s, a)$ |

<!--en:23e91ca9-->
| Backup de Bellman | recursão de Riccati da :eqref:`eq_riccati_recursion` | operador de esperança / otimalidade de Bellman (:numref:`sec_valueiter`) |

<!--en:34993305-->
| Física não linear conhecida $f$ | otimização de trajetórias por gradiente (iLQR / DDP) + MPC | busca em árvore ou MPC baseado em amostragem (:numref:`sec_model_based`) |

<!--en:555994e6-->
| Dinâmica desconhecida, $\hat{f}_\phi$ aprendida | identificação de sistemas + MPC por equivalência à certeza | RL baseado em modelo com amostragem aleatória / CEM (:numref:`sec_model_based`) |

<!--en:a912dbc4-->
| Dinâmica desconhecida, sem modelo | controle adaptativo livre de modelo | gradiente de política (:numref:`sec_policygradient`, :numref:`sec_deeprl`), PPO (:numref:`sec_ppo`), DQN (:numref:`sec_dqn`), SAC (:numref:`sec_sac`) |

<!--en:a9ae8950-->
Quando a dinâmica $f$ é desconhecida e precisamos agir sem ajustar um modelo de transição, não é possível calcular as jacobianas $\mathbf{A}_t = \partial f/\partial \mathbf{x}$ e $\mathbf{B}_t = \partial f/\partial \mathbf{u}$ exigidas pela passagem reversa de Riccati. A :numref:`sec_policygradient` mostra como uma política estocástica $\pi_\theta(a \mid s)$ contorna essas derivadas desconhecidas diferenciando, em vez disso, a log-probabilidade de suas próprias ações amostradas.

<!--en:30ac03ff-->
## Resumo

<!--en:74c7b621-->
Para dinâmica linear $\mathbf{x}_{t+1} = \mathbf{A}\mathbf{x}_t + \mathbf{B}\mathbf{u}_t$ e custos quadráticos $\mathbf{x}^\top\mathbf{Q}\mathbf{x} + \mathbf{u}^\top\mathbf{R}\mathbf{u}$, a programação dinâmica reversa de Bellman possui solução exata em forma fechada no espaço contínuo: o custo restante é quadrático, $V_t(\mathbf{x}) = \mathbf{x}^\top\mathbf{P}_t\mathbf{x}$, em que $\mathbf{P}_t$ obedece à recursão reversa de Riccati, e a política ótima é o controlador linear por realimentação $\mathbf{u}_t^* = -\mathbf{K}_t\mathbf{x}_t$ (LQR). Linearizar um sistema não linear ao redor de um ponto fixo instável por meio de suas jacobianas analíticas estabiliza estados dentro da bacia de captura limitada pelo atuador, mas falha fora dela quando é necessário bombear energia sob subatuação. O LQR iterativo (iLQR) lineariza repetidamente a dinâmica e aproxima quadraticamente o custo ao redor de uma trajetória nominal, descobrindo trajetórias de bombeamento de energia em múltiplas fases por meio de passagens reversas de Riccati e rollouts diretos não lineares. Executar um plano em malha aberta falha sob perturbações, e a realimentação por LQR variante no tempo em torno de uma trajetória fixa lida apenas com pequenas perturbações; o Controle Preditivo Baseado em Modelo (MPC) de horizonte móvel resolve novamente o problema de horizonte finito a partir do estado atual em cada passo, recuperando-se mesmo quando grandes perturbações exigem uma trajetória inteiramente nova.

<!--en:2294243a-->
## Exercícios

<!--en:dc95d141-->
1. **Completamento de quadrados no backup de Riccati.** Escreva $\mathbf{S}_{t+1} = \mathbf{R} + \mathbf{B}^\top\mathbf{P}_{t+1}\mathbf{B}$ e $\mathbf{K}_t = \mathbf{S}_{t+1}^{-1}\mathbf{B}^\top\mathbf{P}_{t+1}\mathbf{A}$.
    1. Mostre, expandindo o produto, que para todo $\mathbf{x} \in \mathbb{R}^d$ e todo $\mathbf{u} \in \mathbb{R}^m$,

       $$Q_t(\mathbf{x}, \mathbf{u}) = \mathbf{x}^\top\mathbf{P}_t\mathbf{x} + (\mathbf{u} + \mathbf{K}_t\mathbf{x})^\top \mathbf{S}_{t+1}(\mathbf{u} + \mathbf{K}_t\mathbf{x}),$$

       em que $\mathbf{P}_t$ é dada pela :eqref:`eq_riccati_recursion`.
    1. Use $\mathbf{R} \succ \mathbf{0}$ e $\mathbf{P}_{t+1} \succeq \mathbf{0}$ para concluir que $\mathbf{S}_{t+1} \succ \mathbf{0}$, que $\mathbf{u}_t^* = -\mathbf{K}_t\mathbf{x}$ é o único minimizador global de $Q_t(\mathbf{x}, \mathbf{u})$ e que $\mathbf{P}_t \succeq \mathbf{0}$.
    1. Verifique a forma estabilizada de Joseph

       $$\mathbf{P}_t = \mathbf{Q} + \mathbf{K}_t^\top\mathbf{R}\mathbf{K}_t + (\mathbf{A} - \mathbf{B}\mathbf{K}_t)^\top\mathbf{P}_{t+1}(\mathbf{A} - \mathbf{B}\mathbf{K}_t),$$

       e explique por que cada termo do lado direito é manifestamente semidefinido positivo mesmo quando $\mathbf{K}_t$ é substituída por uma matriz arbitrária de realimentação $\mathbf{K}$.

<!--en:feed7733-->
1. **Equivalência à certeza sob ruído gaussiano aditivo.** Suponha que a dinâmica linear da :eqref:`eq_lqr_dynamics` seja perturbada por vetores de ruído independentes de média zero $\mathbf{w}_0, \ldots, \mathbf{w}_{H-1}$ com covariância $\mathbb{E}[\mathbf{w}_t\mathbf{w}_t^\top] = \boldsymbol{\Sigma}$, de modo que $\mathbf{x}_{t+1} = \mathbf{A}\mathbf{x}_t + \mathbf{B}\mathbf{u}_t + \mathbf{w}_t$.
    1. Demonstre por indução reversa que o custo restante ótimo é $V_t(\mathbf{x}) = \mathbf{x}^\top\mathbf{P}_t\mathbf{x} + c_t$, em que $\mathbf{P}_t$ obedece exatamente à mesma recursão determinística de Riccati da :eqref:`eq_riccati_recursion` e $c_t = \sum_{k=t+1}^{H} \textrm{tr}(\mathbf{P}_k \boldsymbol{\Sigma})$.
    1. Conclua que a política ótima de realimentação $\mathbf{u}_t^* = -\mathbf{K}_t\mathbf{x}_t$ não depende da covariância do ruído $\boldsymbol{\Sigma}$. Onde falha essa propriedade de equivalência à certeza se o ruído for multiplicativo, $\mathbf{x}_{t+1} = (\mathbf{A} + \tilde{\mathbf{A}}_t)\mathbf{x}_t + (\mathbf{B} + \tilde{\mathbf{B}}_t)\mathbf{u}_t$?
   :exlabel:`ex_optimal-control-certainty-equivalence`

<!--en:36b5f72e-->
1. [code] **Controlabilidade e o limite de horizonte infinito.** Um sistema linear $(\mathbf{A}, \mathbf{B})$ com $d$ estados é *controlável* se a matriz de controlabilidade $\mathcal{C} = [\mathbf{B}, \mathbf{A}\mathbf{B}, \ldots, \mathbf{A}^{d-1}\mathbf{B}]$ tiver posto de linhas completo igual a $d$.
    1. Mostre que, partindo de $\mathbf{x}_0 = \mathbf{0}$, o estado alcançado após $d$ passos é $\mathbf{x}_d = \mathcal{C}\,[\mathbf{u}_{d-1}^\top, \mathbf{u}_{d-2}^\top, \ldots, \mathbf{u}_0^\top]^\top$, de modo que ter posto de linhas completo em $\mathcal{C}$ é condição necessária e suficiente para alcançar qualquer estado-alvo em $\mathbb{R}^d$ em $d$ passos.
    1. Calcule $\textrm{rank}(\mathcal{C})$ e $\det(\mathcal{C})$ para o duplo integrador $(\mathbf{A}_{\textrm{di}}, \mathbf{B}_{\textrm{di}})$ e para o pêndulo vertical linearizado $(\mathbf{A}_p, \mathbf{B}_p)$.
    1. Defina $\mathbf{B}_{\textrm{un}} = [0, 0]^\top$ na primeira coordenada de um sistema instável desacoplado $\mathbf{A} = \textrm{diag}(1.2, 0.8), \mathbf{B} = [0, 1]^\top$ e execute `riccati_lqr` para $H \in \{10, 50, 100\}$. Qual elemento de $\mathbf{P}_0$ diverge quando $H \to \infty$, e por quê?

<!--en:62e380fc-->
1. [code] **Moldagem de energia vs. otimização de trajetórias.** No controle não linear clássico, costuma-se erguer um pêndulo controlando sua energia mecânica total $E(\vartheta, \dot\vartheta) = \frac{1}{6}ml^2\dot\vartheta^2 + \frac{1}{2}mgl\cos\vartheta$, que vale $E^* = \frac{1}{2}mgl = 5$ no equilíbrio vertical em repouso $(\vartheta=0, \dot\vartheta=0)$ e $-5$ no fundo $(\vartheta=\pi, \dot\vartheta=0)$ :cite:`Tedrake.2023`.
    1. Mostre que, ao longo de trajetórias sem atrito em tempo contínuo ($\ddot\vartheta = \frac{3g}{2l}\sin\vartheta + \frac{3}{ml^2}u$), a taxa de variação temporal da energia é $\dot E = u\dot\vartheta$, de modo que aplicar o torque $u = -k_E (E - E^*)\dot\vartheta$ com $k_E > 0$ faz $(E - E^*)^2$ decrescer monotonicamente sempre que $\dot\vartheta \neq 0$.
    1. Implemente em `pendulum_step` um controlador híbrido que aplique bombeamento de energia com recorte $u = \textrm{clip}(-k_E (E - E^*)\dot\vartheta, -2, 2)$ (com um pequeno impulso inicial $u_0 = 2$) quando $|\textrm{wrap}(\vartheta)| > 0.35$, comutando para o controlador LQR vertical $u = \textrm{clip}(-\mathbf{K}_\infty \mathbf{x}, -2, 2)$ assim que $|\textrm{wrap}(\vartheta)| \leq 0.35$. Compare seu retorno em 200 passos a partir de $(\pi, 0)$ com o retorno obtido pelo iLQR.

<!--en:3ae20b74-->
1. [code] **Comprimento do horizonte e custo terminal no MPC.** `mpc_action` reotimiza o plano deslocado ao longo de pelo menos `H_min` $= 25$ passos e, quando esse plano perde o topo, planeja do zero uma nova subida ao longo de `H_mpc` $= 60$ passos ($3\text{ s}$).
    1. Repita o experimento com $\Delta\dot\vartheta = +2.2$ desta seção usando `H_mpc` $\in \{15, 25, 40, 60\}$. Para quais horizontes o MPC traz o pêndulo de volta ao topo? Compare-os com o número de passos de que a subida nominal precisa para chegar ao topo e explique por que um horizonte curto prende o planejador perto do fundo.
    1. Substitua a matriz de custo terminal $q_T \mathbf{Q}_{\textrm{base}}$ em `ilqr_swingup` pela matriz DARE de horizonte infinito $\mathbf{P}_\infty$ calculada por `riccati_lqr` no equilíbrio vertical. Mostre que, para estados iniciais já situados na bacia vertical ($|\vartheta_0| \leq 0.35$), um controlador LQR de horizonte móvel com custo terminal $\mathbf{x}_H^\top \mathbf{P}_\infty \mathbf{x}_H$ produz o controle ótimo de horizonte infinito *exato* $\mathbf{u}_t^* = -\mathbf{K}_\infty \mathbf{x}_t$ mesmo quando a antevisão tem um único passo, $H = 1$.

<!--en:b2493278-->
1. **Coestados de Pontryagin e gradientes de valor.** Seja $\mathbf{x}_{t+1} = f(\mathbf{x}_t, \mathbf{u}_t)$ um sistema determinístico suave e $J = \sum_{t=0}^{H-1} c(\mathbf{x}_t, \mathbf{u}_t) + c_H(\mathbf{x}_H)$. Introduza multiplicadores de Lagrange (chamados de *coestados* ou *adjuntos*) $\boldsymbol{\lambda}_1, \ldots, \boldsymbol{\lambda}_H \in \mathbb{R}^d$ para as restrições $\mathbf{x}_{t+1} - f(\mathbf{x}_t, \mathbf{u}_t) = \mathbf{0}$.
    1. Diferencie o lagrangiano $\mathcal{L} = J + \sum_{t=0}^{H-1} \boldsymbol{\lambda}_{t+1}^\top (f(\mathbf{x}_t, \mathbf{u}_t) - \mathbf{x}_{t+1})$ em relação a $\mathbf{x}_t$ e $\mathbf{u}_t$ para deduzir a equação adjunta reversa

       $$\boldsymbol{\lambda}_H = \nabla_{\mathbf{x}} c_H(\mathbf{x}_H), \qquad \boldsymbol{\lambda}_t = \nabla_{\mathbf{x}} c(\mathbf{x}_t, \mathbf{u}_t) + \mathbf{A}_t^\top \boldsymbol{\lambda}_{t+1},$$

       e o gradiente $\nabla_{\mathbf{u}_t} J = \nabla_{\mathbf{u}} c(\mathbf{x}_t, \mathbf{u}_t) + \mathbf{B}_t^\top \boldsymbol{\lambda}_{t+1}$ :cite:`Pontryagin.Boltyanskii.Gamkrelidze.ea.1962`.
    1. Compare a recursão adjunta reversa com os vetores de primeira ordem $\mathbf{v}_{\mathbf{x},t}$ e $q_{v,t}$ na passagem reversa de `ilqr_swingup` (e com a retropropagação através do tempo na :numref:`sec_bptt`). O que a recursão hessiana de segunda ordem $\mathbf{V}_{\mathbf{x}\mathbf{x},t}$ do iLQR acrescenta além da retropropagação através do tempo de primeira ordem?

<!--en:5c578ac8-->
[Discussões](https://d2l.discourse.group/t/36887)

<!--en:964cfee6-->
Controle Ótimo, LQR e Controle Preditivo Baseado em Modelo<br>**regulação linear-quadrática · recursão reversa de Riccati · linearização local · LQR iterativo · MPC de horizonte móvel**

<!--en:0fe41d6b-->
::: {.slide title="Espaços de Estados Contínuos e a Maldição de Bellman"}

<!--en:b0445376-->
[Motivação e Modelo Mental]{.kicker}

<!--en:519a32a5-->
- **A maldição da dimensionalidade:** discretizar cada uma das $d$ coordenadas de estado em $100$ faixas exige $100^d$ células na grade ($10^{28}$ para um braço robótico de 7 juntas com $d = 14$).

<!--en:5f7aa81b-->
- **A percepção algébrica de Kalman (1960):** dinâmica linear e custos quadráticos por estágio preservam uma função valor quadrática exata $V_t(\mathbf{x}) = \mathbf{x}^\top\mathbf{P}_t\mathbf{x}$ com apenas $d(d+1)/2$ elementos independentes na matriz.

<!--en:becc2d74-->
::: {.slide title="O Problema do Regulador Linear-Quadrático (LQR)"}

<!--en:e82de56e-->
[Dinâmica Linear e Custos Quadráticos]{.kicker}

<!--en:b1606d16-->
- **Dinâmica e penalidades:** $\mathbf{A}, \mathbf{B}$ governam a evolução do estado; $\mathbf{Q} \succeq \mathbf{0}$ penaliza o erro de estado e $\mathbf{R} \succ \mathbf{0}$ penaliza estritamente o esforço de controle.

<!--en:7be432e0-->
::: {.slide title="Programação Dinâmica Contínua Exata"}

<!--en:3b1a2852-->
[Expandindo o Backup de Bellman]{.kicker}

<!--en:f853f082-->
Supondo por indução reversa a partir de $t = H$ ($\mathbf{P}_H = \mathbf{Q}_H$) que o custo restante no passo $t+1$ seja quadrático, $V_{t+1}(\mathbf{x}') = {\mathbf{x}'}^\top\mathbf{P}_{t+1}\mathbf{x}'$, a equação de otimalidade de Bellman assume a forma:

<!--en:100e9be2-->
- **Forma quadrática estritamente convexa em $\mathbf{u}$:** expandir os colchetes do valor de ação $Q_t(\mathbf{x}, \mathbf{u})$ agrupa termos quadráticos em $\mathbf{x}$, termos cruzados $2\mathbf{u}^\top\mathbf{B}^\top\mathbf{P}_{t+1}\mathbf{A}\mathbf{x}$ e um termo quadrático de controle $\mathbf{u}^\top(\mathbf{R} + \mathbf{B}^\top\mathbf{P}_{t+1}\mathbf{B})\mathbf{u}$.

<!--en:7d5edaaf-->
- **Otimalidade de primeira ordem:** impor $\nabla_{\mathbf{u}} Q_t(\mathbf{x}, \mathbf{u}) = 2(\mathbf{R} + \mathbf{B}^\top\mathbf{P}_{t+1}\mathbf{B})\mathbf{u} + 2\mathbf{B}^\top\mathbf{P}_{t+1}\mathbf{A}\mathbf{x} = \mathbf{0}$ resolve o backup analiticamente em forma fechada.

<!--en:4f00e5de-->
::: {.slide title="A Recursão Reversa de Riccati e a Matriz de Ganho"}

<!--en:bcdef964-->
[Realimentação Linear de Estado em Forma Fechada]{.kicker}

<!--en:757c5394-->
- **Três propriedades estruturais:** (1) custo $O(d^3 + m^3)$ por passo; (2) $\mathbf{K}_t$ independe do estado inicial $\mathbf{x}_0$; (3) ruído gaussiano aditivo $\mathbf{w}_t \sim \mathcal{N}(\mathbf{0}, \boldsymbol{\Sigma})$ mantém $\mathbf{K}_t$ inalterado (*equivalência à certeza*).

<!--en:0e33df82-->
::: {.slide title="O Duplo Integrador: O LQR Deduz um Controlador PD" layout="tight"}

<!--en:5bb47a6b-->
[Realimentação Estacionária de Horizonte Infinito]{.kicker}

<!--en:01b93a7d-->
::: {.slide title="O Duplo Integrador: O LQR Deduz um Controlador PD (cont.)" layout="tight"}

<!--en:5bb47a6b-2-->
[Realimentação Estacionária de Horizonte Infinito]{.kicker}

<!--en:1453b7fd-->
Aplicar `riccati_lqr` a um veículo 1D $\mathbf{x}_t = (p_t, v_t)^\top$ acionado pela aceleração $u_t$ deduz automaticamente um controlador proporcional-derivativo (PD) $u_t^* = -k_p p_t - k_v v_t$:

<!--en:20e15f8f-->
- **Estabilidade assintótica:** quando $H \to \infty$, $\mathbf{P}_t \to \mathbf{P}_\infty$ (a Equação Algébrica de Riccati em Tempo Discreto), posicionando todos os autovalores de $\mathbf{A} - \mathbf{B}\mathbf{K}_\infty$ estritamente dentro do círculo unitário ($\rho < 1$).

<!--en:c047ff2f-->
::: {.slide title="Penalidade de Esforço de Controle vs. Velocidade de Amortecimento"}

<!--en:4db807b3-->
[Trajetórias em Malha Fechada do Duplo Integrador]{.kicker}

<!--en:338b2db6-->
Varrer a penalidade de controle $R \in \{0.01, 0.10, 1.00\}$ a partir da posição inicial $\mathbf{x}_0 = (1, 0)^\top$ mostra como $\mathbf{R}$ equilibra esforço do atuador e rapidez de convergência:

<!--en:b0cb2959-->
- **Controle barato ($R = 0.01$):** ganhos altos $\mathbf{K}_\infty = [7.613, 4.585]$ contraem rapidamente o erro de estado ($\rho = 0.761$, valor $P_{00} = 6.02$).

<!--en:071055c2-->
- **Controle caro ($R = 1.00$):** ganhos suaves $\mathbf{K}_\infty = [0.930, 1.395]$ freiam gradualmente ($\rho = 0.930$, valor $P_{00} = 15.00$).

<!--en:33c15fab-->
::: {.slide title="O Benchmark de Controle Contínuo Pendulum-v1"}

<!--en:0a6dd942-->
[Benchmark de Controle Não Linear]{.kicker}

<!--en:5981ea43-->
- **Subatuação severa:** o torque do motor é limitado a $u_t \in [-2, 2]$, enquanto o torque gravitacional máximo na horizontal ($\vartheta = \pi/2$) vale $\frac{1}{2}mgl = 5 > 2$.

<!--en:347d6790-->
- **Custo de estágio e referência de equilíbrio:** $c_t = \vartheta_t^2 + 0.1\,\dot{\vartheta}_t^2 + 0.001\,u_t^2$; ações aleatórias pontuam $\approx -1{,}200$, ao passo que erguer e equilibrar rende em média **cerca de $-200$ ou melhor** em inícios aleatórios.

<!--en:58f3bf72-->
::: {.slide title="Linearizando Física Não Linear em um Ponto de Equilíbrio"}

<!--en:97b94b3f-->
[Aproximação de Taylor de Primeira Ordem]{.kicker}

<!--en:87cbcc76-->
Para um sistema não linear suave $\mathbf{x}_{t+1} = f(\mathbf{x}_t, u_t)$ próximo de um ponto fixo $f(\mathbf{x}^*, u^*) = \mathbf{x}^*$, uma expansão de Taylor de primeira ordem fornece um modelo linear local nos desvios $(\delta\mathbf{x}_t, \delta u_t)$:

<!--en:550f9f3d-->
- **Equilíbrio vertical de `Pendulum-v1`:** em $(\vartheta^*, \dot{\vartheta}^*) = (0, 0)$ com $u^* = 0$, a aproximação $\sin\vartheta_t \approx \vartheta_t$ produz um modelo linear local exato $(\mathbf{A}_p, \mathbf{B}_p)$ ao redor do ponto de sela instável no topo.

<!--en:f8ac0d72-->
::: {.slide title="Estabilizando o Pêndulo Vertical via LQR Local"}

<!--en:d8688f4d-->
[Deslocando Autovalores Instáveis para Dentro do Círculo Unitário]{.kicker}

<!--en:c7255ef2-->
Calcular as jacobianas exatas $(\mathbf{A}_p, \mathbf{B}_p)$ do `Pendulum-v1` no equilíbrio vertical $\vartheta = 0$ e executar a recursão de Riccati estabiliza o ponto de sela:

<!--en:8e266f8d-->
- **Instabilidade em malha aberta vs. estabilidade em malha fechada:** a jacobiana em malha aberta tem um autovalor instável $\lambda_1 = 1.2133 > 1$ (desvios crescem $21\%$ por passo); o ganho do LQR $\mathbf{K}_\infty = [19.693, 5.263]$ traz ambos os autovalores para dentro do círculo unitário ($0.8537$ e $0.2467$).

<!--en:36d0f5ab-->
::: {.slide title="Onde o LQR Local Falha: Saturação de Torque"}

<!--en:8da34ba4-->
[Subatuação e a Bacia de Captura]{.kicker}

<!--en:94fe11da-->
A gravidade puxa o pêndulo para baixo com torque $\frac{1}{2}mgl\sin\vartheta = 5\sin\vartheta$, ao passo que o motor está limitado a $|u_t| \leq 2$, fixando uma fronteira estática de sustentação em $|\vartheta| = \arcsin(2/5) \approx 0.412\text{ rad}$ ($23.6^\circ$):

<!--en:0c650c16-->
- **Limiar nítido da bacia:** partindo de $\vartheta_0 = 0.20$ ou $0.40\text{ rad}$, o LQR linear com recorte captura e equilibra a haste em $\vartheta_{200} = 0.000\text{ rad}$.

<!--en:ce823331-->
- **Falha fora da bacia:** em $\vartheta_0 = 0.50\text{ rad}$ ($5\sin 0.50 = 2.40 > 2$) ou partindo do fundo ($\vartheta_0 = \pi$), o torque máximo $u = -2$ não consegue conter a gravidade; subir exige **bombeamento de energia** em múltiplos balanços. De $0.60\text{ rad}$ a haste também cai, sendo capturada apenas por sorte após várias oscilações.

<!--en:b2e8a7f7-->
::: {.slide title="LQR Iterativo (iLQR): Linearização de Trajetórias"}

<!--en:99799131-->
[Otimização de Trajetórias por Gauss-Newton]{.kicker}

<!--en:fce7b53d-->
- **Compressão suave de torque:** $u_t = 2\tanh(v_t)$ impõe $u_t \in (-2, 2)$ de forma diferenciável.

<!--en:ef69c0d5-->
- **Riccati reverso + busca linear direta:** calcule jacobianas variantes no tempo $(\mathbf{A}_t, \mathbf{B}_t)$, resolva de trás para frente $(k_t, \mathbf{K}_t)$ e simule a física não linear verdadeira com retrocesso em $\alpha$.

<!--en:fe085d34-->
::: {.slide title="O iLQR Descobre Bombeamento de Energia em Múltiplas Fases" layout="tight"}

<!--en:87b66eb8-->
[Subida Não Linear a Partir do Fundo]{.kicker}

<!--en:ae54042f-->
Em 35 iterações a partir do equilíbrio pendente $(\pi, 0)$, o iLQR descobre uma trajetória em três fases de subida e captura ao longo de $H = 80$ passos ($4.0\text{ s}$):

<!--en:f71d0087-->
- **Passos 0–10 (balanço inicial):** empurra para a esquerda ($u_0 = -1.78$) até $\vartheta_{10} = 2.65\text{ rad}$.

<!--en:70870944-->
- **Passos 10–30 (bombeamento de energia):** inverte o torque ($u_{20} = +1.68$) para cruzar o fundo até $\vartheta_{30} = 4.04\text{ rad}$.

<!--en:40ab622b-->
- **Passos 30–80 (chicotada e captura):** inverte novamente ($u_{40} = -1.83$), subindo ainda a $\dot{\vartheta}_{40} = -4.44\text{ rad/s}$ e freando até o repouso em $\vartheta_{80} = 0.0001\text{ rad}$.

<!--en:db3d3971-->
::: {.slide title="O iLQR Descobre Bombeamento de Energia em Múltiplas Fases (cont.)"}

<!--en:87b66eb8-2-->
[Subida Não Linear a Partir do Fundo]{.kicker}

<!--en:53bae74d-->
A trajetória de subida a cada 10 passos, da partida pendente até a captura estável na vertical:

<!--en:f5f1f813-->
::: {.slide title="Malha Aberta vs. TV-LQR vs. MPC de Horizonte Móvel"}

<!--en:845a98a8-->
[De Planos de Trajetória ao Controle em Malha Fechada]{.kicker}

<!--en:f72870f8-->
1. **Malha aberta ($u_t = \bar{u}_t$):** aplica torques pré-calculados cegos ao estado real $\mathbf{x}_t$; qualquer impacto derruba a haste do ponto de sela instável no topo.

<!--en:90d2aeaa-->
2. **TV-LQR ($v_t = \bar{v}_t + \mathbf{K}_t(\mathbf{x}_t - \bar{\mathbf{x}}_t)$):** envolve o caminho em um tubo local de realimentação sem custo online, mas falha se empurrado para fora do tubo.

<!--en:11787734-->
3. **MPC de horizonte móvel:** resolve novamente o iLQR a partir do estado medido $\mathbf{x}_t$ em cada passo, aquecido pelo plano deslocado, aplica $u_{t|t}^*$ e replaneja em $t+1$. Se o plano aquecido perde o topo, planeja do zero uma nova subida de 60 passos.

<!--en:14f9d41a-->
::: {.slide title="Rejeição de Perturbações sob um Impulso em t = 45" layout="tight"}

<!--en:16d9137a-->
[Testando Malha Aberta, TV-LQR e MPC]{.kicker}

<!--en:44b82a94-->
Aplicar um impulso externo de velocidade angular $\Delta\dot{\vartheta} \in \{0.0, +0.5, +2.2\}\text{ rad/s}$ no passo $t = 45$ (bem quando o pêndulo sobe rumo à bacia de captura) separa os três controladores:

<!--en:6990b962-->
::: {.slide title="Rejeição de Perturbações sob um Impulso em t = 45 (cont.)" layout="tall-output"}

<!--en:16d9137a-2-->
[Testando Malha Aberta, TV-LQR e MPC]{.kicker}

<!--en:8097d6eb-->
Ângulo final e retorno de cada controlador sob cada impulso:

<!--en:38c7aac4-->
::: {.slide title="Retratos de Fase e Recuperação Após Impactos Fortes"}

<!--en:caa4028d-->
[Por Que Replanejar Online É Essencial]{.kicker}

<!--en:1c64d539-->
Comparar os três painéis abaixo mostra como o LQR local, a otimização de trajetórias e o replanejamento em horizonte móvel se articulam:

<!--en:b7118125-->
- **Impacto moderado ($\Delta\dot{\vartheta} = +0.5$):** a malha aberta despenca ($\vartheta_{120} = -2.94$), enquanto o TV-LQR e o MPC absorvem a perturbação dentro do tubo linear ($\vartheta_{120} = 0.000$).

<!--en:4cb7cdc2-->
- **Impacto forte ($\Delta\dot{\vartheta} = +2.2$):** interrompe a subida; o TV-LQR satura sua realimentação linear em torno do plano antigo e falha ($\vartheta_{120} = +1.96$), ao passo que **o MPC detecta que o plano aquecido perdeu o topo, reinicializa uma nova subida e restaura $\vartheta_{120} = 0.000$**.

<!--en:6f19a7bd-->
::: {.slide title="Controle Ótimo Clássico vs. Aprendizado por Reforço"}

<!--en:92be91c3-->
[Dicionário Unificador entre Comunidades]{.kicker}

<!--en:933f09ed-->
- **Variáveis e objetivo:** o controle ótimo minimiza o custo de estágio $\sum_t c(\mathbf{x}_t, \mathbf{u}_t)$ em $(\mathbf{x}_t, \mathbf{u}_t) \in \mathbb{R}^d \times \mathbb{R}^m$; o RL maximiza o retorno descontado $\mathbb{E}[\sum_t \gamma^t r(s_t, a_t)]$.

<!--en:726d12c5-->
- **Backups:** a recursão de Riccati sobre $\mathbf{x}^\top\mathbf{P}_t\mathbf{x}$ espelha o operador de Bellman $\mathcal{T}$ sobre $V(s), Q(s, a)$.

<!--en:49549736-->
- **Física desconhecida:** identificação de sistemas + MPC conecta-se diretamente ao RL baseado em modelo (§{sec_model_based}) e aos gradientes de política livres de modelo (§{sec_policygradient}).

<!--en:46bca58d-->
::: {.slide title="Teste de Conceitos: LQR, iLQR e MPC"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:b28f9f39-->
Teste sua intuição sobre backups de Riccati, saturação de torque e controle de horizonte móvel:

<!--en:799e1572-->
1. **Dimensionalidade de Riccati:** para um robô humanoide com $d = 36$ dimensões de estado, quantos elementos exigiria uma grade grosseira de $10$ faixas por eixo em comparação com a matriz simétrica de Riccati $\mathbf{P}_t$?

<!--en:8b11b9a3-->
2. **Equivalência à certeza:** se rajadas gaussianas de vento de média zero $\mathbf{w}_t \sim \mathcal{N}(\mathbf{0}, \boldsymbol{\Sigma})$ perturbarem o duplo integrador linear $\mathbf{x}_{t+1} = \mathbf{A}\mathbf{x}_t + \mathbf{B}\mathbf{u}_t + \mathbf{w}_t$, como muda o ganho ótimo de realimentação $\mathbf{K}_t$?

<!--en:7699d875-->
3. **TV-LQR vs. MPC:** por que o TV-LQR recuperou-se do impulso de $+0.5\text{ rad/s}$ em $t = 45$, mas falhou por completo sob o impulso de $+2.2\text{ rad/s}$?

<!--en:557b98b6-->
**Respostas:**

<!--en:be245716-->
1. Uma grade de 10 faixas exige $10^{36}$ células, ao passo que $\mathbf{P}_t \in \mathbb{R}^{36 \times 36}$ possui apenas $d(d+1)/2 = 36 \times 37 / 2 = 666$ números independentes.

<!--en:3b675c10-->
2. $\mathbf{K}_t$ não muda absolutamente nada. Em $\mathbb{E}[(\mathbf{A}\mathbf{x} + \mathbf{B}\mathbf{u} + \mathbf{w})^\top\mathbf{P}_{t+1}(\mathbf{A}\mathbf{x} + \mathbf{B}\mathbf{u} + \mathbf{w})]$, o termo cruzado linear em $\mathbf{w}$ se anula e $\mathbb{E}[\mathbf{w}^\top\mathbf{P}_{t+1}\mathbf{w}] = \textrm{tr}(\mathbf{P}_{t+1}\boldsymbol{\Sigma})$ soma apenas uma constante independente de $\mathbf{u}$.

<!--en:3e196cab-->
3. O empurrão de $+0.5\text{ rad/s}$ manteve a haste dentro do tubo linear local ao redor da trajetória nominal, enquanto $+2.2\text{ rad/s}$ derrubou-a de volta para baixo, onde o torque satura e um novo bombeamento de energia em múltiplos balanços (replanejado pelo MPC) torna-se indispensável.

<!--en:bf971734-->
::: {.slide title="Resumo: Métodos Clássicos de Controle Ótimo"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:a026a255-->
| Método | Modelo de dinâmica e custo | Forma da política e capacidades |

<!--en:44776645-->
| **LQR finito/infinito** | Linear $\mathbf{A}\mathbf{x} + \mathbf{B}\mathbf{u}$, quadrático $\mathbf{x}^\top\mathbf{Q}\mathbf{x} + \mathbf{u}^\top\mathbf{R}\mathbf{u}$ | Realimentação linear exata $\mathbf{u}_t^* = -\mathbf{K}_t\mathbf{x}_t$ via recursão reversa de Riccati |

<!--en:2f6b126b-->
| **LQR local no equilíbrio** | Linearização jacobiana $(\mathbf{A}, \mathbf{B})$ no ponto fixo $(\mathbf{x}^*, u^*)$ | Estabiliza equilíbrios instáveis localmente dentro dos limites de saturação do atuador |

<!--en:7c20eacc-->
| **LQR iterativo (iLQR)** | Jacobianas variantes no tempo $(\mathbf{A}_t, \mathbf{B}_t)$ no rollout nominal | Descobre trajetórias não lineares com múltiplos balanços via Riccati reverso + busca linear |

<!--en:405cc2b2-->
| **Rastreamento TV-LQR** | Tubo linear de perturbação ao redor de $(\bar{\mathbf{x}}_t, \bar{v}_t)$ nominal | Realimentação em malha fechada $v_t = \bar{v}_t + \mathbf{K}_t(\mathbf{x}_t - \bar{\mathbf{x}}_t)$ para pequenas perturbações |

<!--en:43d673c8-->
| **MPC de horizonte móvel** | Resolve novamente online a otimização de horizonte finito a partir de $\mathbf{x}_t$ | Recuperação global em malha fechada; planeja novas subidas após impactos fortes |
