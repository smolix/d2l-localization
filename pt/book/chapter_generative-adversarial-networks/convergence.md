<!--en:ab23166c-->
# Penalidades de Gradiente e Convergência

<!--en:a0dadcc0-->
No experimento com o Fashion-MNIST da :numref:`sec_basic_gan`, nem a perda do discriminador nem a perda do gerador se acomodaram em seu valor teórico de equilíbrio. A descida de gradiente alternada converge lentamente ou pode orbitar um equilíbrio indefinidamente sem jamais alcançá-lo? As análises de divergência populacional da :numref:`sec_basic_gan` à :numref:`sec_gan_relativistic` caracterizam o objetivo minimax quando o crítico está exatamente em seu ótimo $D^\star$, mas na prática ambas as redes dão pequenos passos de gradiente simultâneos ou alternados, com cada atualização deslocando o objetivo da outra rede.

<!--en:f7e90f73-->
Para analisar diretamente a dinâmica do treinamento por gradiente, :citet:`Mescheder.Geiger.Nowozin.2018` introduziram a *Dirac-GAN* — um problema mínimo de dois parâmetros composto por uma distribuição de dados de massa pontual, um gerador de massa pontual e um crítico linear. Mesmo nesse sistema de dois parâmetros, a descida de gradiente sem regularização deixa de convergir, ao passo que penalizar a norma quadrática do gradiente de entrada do crítico ($R_1$ e $R_2$) torna o equilíbrio localmente assintoticamente estável. Combinar essas penalidades de gradiente centradas em zero com o objetivo de pareamento relativístico da :numref:`sec_gan_relativistic` produz a receita R3GAN :cite:`Huang.Gokaslan.Kuleshov.ea.2024` empregada no restante deste capítulo.

<!--en:e7fdb15b-->
## A Dirac-GAN

<!--en:2ab44fb6-->
### Um Sistema Minimax de Dois Parâmetros

<!--en:81aac297-->
Seja a distribuição de dados uma massa pontual na origem, $p = \delta_0$, seja o gerador uma massa pontual em $\theta \in \mathbb{R}$, $q_\theta = \delta_\theta$ (de modo que $q_\theta = p$ se e somente se $\theta = 0$), e seja o crítico linear sem viés, $D_\psi(x) = \psi x$. Sob o objetivo simétrico de margem $V_\ell(D) = \mathbb{E}_{x \sim p}[\ell(D(x))] + \mathbb{E}_{x' \sim q}[\ell(-D(x'))]$ (:numref:`sec_gan_objectives`), ambas as esperanças se reduzem a avaliações pontuais:

<!--en:46617fa8-->
Adotamos o retorno logístico $\ell(t) = \log \sigma(t)$, que satisfaz $\ell'(t) = \sigma(-t) > 0$ e $\ell''(t) = -\sigma(t)\sigma(-t) < 0$, com $\ell'(0) = \tfrac12$ e $\ell''(0) = -\tfrac14$.

<!--en:377554df-->
Para qualquer $\theta \neq 0$, os suportes de $p$ e $q_\theta$ são disjuntos: maximizar $V(\theta, \psi)$ em relação a $\psi$ leva $\psi\theta \to -\infty$, produzindo a constante $\sup_\psi V(\theta, \psi) = \ell(0)$ para todo $\theta \neq 0$, o que fornece gradiente nulo em relação a $\theta$.

<!--en:c37801fd-->
### Oscilações Não Amortecidas em Tempo Contínuo

<!--en:38583078-->
Em vez de resolver $\sup_\psi V(\theta, \psi)$, o treinamento por gradiente atualiza $\theta$ e $\psi$ incrementalmente a partir de seus valores correntes. O único ponto estacionário da :eqref:`eq_gan_dirac_value` é o equilíbrio $(\theta, \psi) = (0, 0)$. Sob o fluxo de gradiente simultâneo em tempo contínuo ($\dot\theta = -\partial_\theta V$, $\dot\psi = +\partial_\psi V$),

<!--en:7e7cf81a-->
Como o vetor velocidade $\mathbf{u}(\theta, \psi) = \ell'(-\psi\theta)\,(\psi, -\theta)$ é ortogonal em toda parte ao vetor de estado $(\theta, \psi)$, a distância quadrática até a origem é conservada:

<!--en:c1c55a43-->
Toda trajetória é um círculo fechado de raio constante em torno de $(0, 0)$ para qualquer função de retorno $\ell$ estritamente crescente: o parâmetro $\theta$ do gerador oscila para lá e para cá em torno de $0$ sem jamais convergir.

<!--en:81fa7ba7-->
Linearizar a :eqref:`eq_gan_dirac_flow` em torno de $(\theta, \psi) = (0, 0)$ (:numref:`subsec_mdl-ode-linearization`) produz a matriz jacobiana e seus autovalores:

<!--en:92dc98f3-->
Autovalores puramente imaginários correspondem a um *centro* linear (o problema de ponto de sela bilinear $\min_\theta \max_\psi \theta\psi$, :citet:`Daskalakis.Ilyas.Syrgkanis.ea.2018`). Observe que o fator escalar $\ell'(-\psi\theta) = \sigma(D_\psi(\theta)) = w_{\textrm{sat}}$ multiplica ambas as componentes simultaneamente e, portanto, apenas reescalona a velocidade angular ao longo do círculo.

<!--en:35fff7fe-->
### Espirais Divergentes e Ciclos-Limite em Tempo Discreto

<!--en:7ca86f7c-->
Em tempo discreto, a descida de gradiente simultânea com tamanho de passo $h > 0$ atualiza $(\theta, \psi) \mapsto (\theta, \psi) + h\,\mathbf{u}(\theta, \psi)$. Como $\mathbf{u}(\theta, \psi) \perp (\theta, \psi)$, o teorema de Pitágoras fornece:

<!--en:fa5b8075-->
Assim, todo passo discreto simultâneo *aumenta* estritamente a distância até o equilíbrio para qualquer $h > 0$, fazendo as iterações espiralarem para fora (Exercício :exref:`ex_convergence-discrete-simultaneous-update-dirac`).

<!--en:a8f0af25-->
Atualizações alternadas de gradiente (atualizando $\psi$ primeiro e depois $\theta$ com o $\psi$ já atualizado) saem-se ligeiramente melhor: perto de $(0, 0)$, cada meio-passo é um cisalhamento linear que preserva área, de modo que a jacobiana composta tem determinante $1$. Para $h\,\ell'(0) \leq 2$, ambos os autovalores situam-se sobre o círculo unitário :cite:`Mescheder.Geiger.Nowozin.2018`, de modo que as iterações alternadas orbitam dentro de uma faixa limitada em torno da origem sem convergir (Exercício :exref:`ex_convergence-alternating-updates`). Nem a perda não saturante do gerador (que compartilha a mesma linearização $J$ na origem) nem a perda de pareamento relativístico ($\ell(D_\psi(0) - D_\psi(\theta)) = \ell(-\psi\theta)$, que possui exatamente o mesmo campo de gradientes) alteram esses autovalores locais.

<!--en:b69554aa-->
## Penalidades de Gradiente Centradas em Zero

<!--en:72d3a980-->
Para tornar o equilíbrio $(\theta, \psi) = (0, 0)$ localmente assintoticamente estável, precisamos deslocar os autovalores da jacobiana do eixo imaginário para o semiplano esquerdo aberto $\operatorname{Re}(\nu) < 0$. Como o crítico em equilíbrio deve ser plano ($\nabla_x D^\star(x) = 0$ quando $q = p$), penalizar a norma quadrática do gradiente de entrada do crítico adiciona amortecimento ao crítico sem deslocar o equilíbrio $q = p$.

<!--en:35f868a2-->
:citet:`Mescheder.Geiger.Nowozin.2018` definem as duas *penalidades de gradiente centradas em zero* $R_1$ (avaliada nos dados reais $x \sim p$) e $R_2$ (avaliada nas amostras geradas $x' \sim q$):

<!--en:2892305e-->
com peso de penalidade $\gamma > 0$. O crítico maximiza $V_\ell(D) - R_1 - R_2$, enquanto o objetivo do gerador permanece inalterado. Escrevendo $m = (p + q)/2$, a soma delas é a norma quadrática esperada do gradiente sob a distribuição mistura:

<!--en:6ad8898e-->
### Amortecendo a Dirac-GAN

<!--en:2d68e6af-->
Para o crítico linear $D_\psi(x) = \psi x$, temos $\nabla_x D_\psi(x) = \psi$ em toda parte, logo $R_1 = R_2 = \tfrac{\gamma}{2}\psi^2$. Subtrair $\tfrac{\gamma}{2}\psi^2$ do objetivo do crítico adiciona um termo linear de amortecimento $-\gamma\psi$ a $\dot\psi$ (ou $-2\gamma\psi$ se tanto $R_1$ quanto $R_2$ forem incluídas):

<!--en:c488a4cc-->
A jacobiana em $(0, 0)$ e seus autovalores tornam-se:

<!--en:0dffd9df-->
Para todo $\gamma > 0$, ambos os autovalores têm parte real estritamente negativa ($\operatorname{Re}(\nu_{1,2}) < 0$), de modo que o equilíbrio $(0, 0)$ é localmente exponencialmente estável. O polinômio característico $\nu^2 + \gamma\nu + \ell'(0)^2 = 0$ é idêntico ao de um oscilador harmônico amortecido (:numref:`subsec_mdl-ode-linearization`) com três regimes:

<!--en:af678754-->
1. *Subamortecido* ($\gamma < 2\ell'(0)$): autovalores complexos conjugados com parte real $-\gamma/2$; as trajetórias espiralam para dentro (convergindo sob passos simultâneos de Euler quando $h < \gamma / \ell'(0)^2$, Exercício :exref:`ex_convergence-discrete-simultaneous-update-dirac`).

<!--en:68937d32-->
2. *Criticamente amortecido* ($\gamma = 2\ell'(0)$, isto é, $\gamma = 1$ para a perda logística): autovalor real repetido $\nu = -\ell'(0)$, produzindo o decaimento não oscilatório mais rápido.

<!--en:2cc32bd2-->
3. *Superamortecido* ($\gamma > 2\ell'(0)$): dois autovalores reais negativos, em que o modo lento $\nu \approx -\ell'(0)^2/\gamma$ decai mais devagar à medida que $\gamma$ aumenta.

<!--en:8169131c-->
### Retratos de Fase

<!--en:91ef77a5-->
Verificamos esses quatro regimes integrando a :eqref:`eq_gan_dirac_flow` a partir de $(\theta_0, \psi_0) = (1, 1)$ (raio inicial $\sqrt{2} \approx 1.41$) com Runge–Kutta de quarta ordem (`rk4_step`), Euler explícito simultâneo (`euler_step`) e atualizações alternadas de gradiente (`alt_step`).

<!--en:95e99743-->
Todas as trajetórias partem do ponto vermelho, $(\theta, \psi) = (1, 1)$, à distância $\sqrt 2 \approx 1.41$ do equilíbrio marcado pela cruz preta. O painel esquerdo mostra o fluxo contínuo. O painel central mostra 300 passos simultâneos e 2000 passos alternados de tamanho $h = 0.2$. O painel direito mostra 300 passos simultâneos do mesmo tamanho com a penalidade, em $\gamma = 0.3$ no regime subamortecido e no valor crítico $\gamma = 1$.

<!--en:f405f265-->
Os retratos de fase confirmam as quatro previsões: o fluxo contínuo (`RK4`) orbita sobre o círculo de raio $1.41$, os passos simultâneos de Euler espiralam para fora até o raio $2.87$ após 300 passos, os passos alternados orbitam dentro de $[1.34, 1.42]$ e adicionar a penalidade centrada em zero conduz os passos simultâneos de Euler diretamente para a origem ($6.5 \times 10^{-4}$ no regime subamortecido $\gamma = 0.3$, e $7 \times 10^{-12}$ no regime criticamente amortecido $\gamma = 1$).

<!--en:76f9a98c-->
### Convergência Local para Redes Gerais e Comparação de Penalidades

<!--en:ed725751-->
:citet:`Mescheder.Geiger.Nowozin.2018` estenderam essa análise de estabilidade local da Dirac-GAN de dois parâmetros para redes neurais gerais: perto de um equilíbrio em que o gerador representa a distribuição de dados $p$ e o crítico é plano sobre $\operatorname{supp}(p)$, atualizações de gradiente simultâneas e alternadas com $R_1$ ou $R_2$ (e uma perda estritamente côncava que satisfaça $\ell'(0) \neq 0, \ell''(0) < 0$) convergem exponencialmente para a variedade de equilíbrio, desde que o crítico tenha capacidade local suficiente para detectar perturbações de primeira ordem do gerador (:citet:`Huang.Gokaslan.Kuleshov.ea.2024` estabelecem um teorema local análogo para o objetivo de pareamento relativístico).

<!--en:822c60b1-->
Essa análise também explica duas escolhas práticas de projeto:

<!--en:48cc943c-->
- **Penalidades centradas em zero ($R_1, R_2$) vs. centradas em um (WGAN-GP):** a WGAN-GP penaliza $(\|\nabla_x D\| - 1)^2$, forçando o crítico a manter inclinação unitária mesmo quando $q = p$. Na Dirac-GAN com retorno linear $\ell(t) = t$, a penalidade centrada em um impede a convergência para $\theta = 0$. Para $\gamma \geq 2$, ela estaciona o gerador em $|\theta| = \gamma$, onde o gradiente de Wasserstein equilibra a penalidade; para $\gamma$ menor, o gerador ultrapassa esse ponto e continua ciclando (Exercício :exref:`ex_convergence-one-centered-dynamics`).

<!--en:83810c83-->
- **Usar ambas $R_1$ e $R_2$ vs. apenas $R_1$:** perto de $q = p$, $R_1$ e $R_2$ são equivalentes. Longe do equilíbrio, porém, $R_1$ penaliza a inclinação do crítico apenas nos pontos de dados reais $x \sim p$, deixando sua inclinação nos pontos gerados $x' \sim q$ irrestrita (por exemplo, $D_c(x) = -cx^2$ tem inclinação nula em $p = \delta_0$, logo $R_1 = 0$, permitindo $c \to \infty$ e gradientes explosivos no gerador em $x' = 1$; Exercício :exref:`ex_convergence-one-sided-penalty`). Adicionar $R_2$ delimita o gradiente do crítico também nas amostras geradas.

<!--en:515a8d1f-->
## Efeito das Penalidades de Gradiente na Função Valor

<!--en:c04e957e-->
Como as penalidades centradas em zero $R_1 + R_2 = \gamma\,\mathbb{E}_m[\|\nabla_x D\|^2]$ modificam a divergência que o gerador minimiza perto do equilíbrio?

<!--en:a0a8be0a-->
### Aproximação Quadrática Local e Deslocamento Gaussiano

<!--en:fcd9d021-->
Perto de $q = p$, o crítico ótimo $D$ é pequeno. Expandir $\ell(t) \approx \ell(0) + \ell'(0)t - \tfrac12|\ell''(0)|t^2$ até segunda ordem em $D$ dentro de $V_\ell(D)$ fornece:

<!--en:9622b18f-->
em que $\langle p - q, D \rangle = \mathbb{E}_p[D] - \mathbb{E}_q[D]$. Considere duas gaussianas de variância unitária $p = \mathcal{N}(0, 1)$ e $q = \mathcal{N}(\mu, 1)$ separadas por um pequeno deslocamento $\mu$, e um crítico linear $D(x) = cx$. Na ordem dominante em $\mu$, temos $\langle p - q, D \rangle = -c\mu$, $\int m\,D^2 \approx c^2$ e a penalidade $\gamma\int m\,\|\nabla_x D\|^2 = \gamma c^2$. Maximizar a forma quadrática côncava $-\ell'(0)\mu c - (|\ell''(0)| + \gamma)c^2$ sobre $c$ resulta na inclinação ótima $c^\star = -\frac{\ell'(0)\mu}{2(|\ell''(0)| + \gamma)}$ e no valor:

<!--en:5b4ac788-->
Assim, a penalidade reduz tanto a inclinação do crítico quanto o valor local pelo fator $1 + 4\gamma$. Em $\gamma = 0$, recuperamos $\mu^2/4 \approx 2\,\mathrm{JS}(p, q)$; para $\gamma$ grande, o valor escala como $\mu^2/(16\gamma) = \tfrac{\ell'(0)^2}{4\gamma} W_2(p, q)^2$. A seguir, verificamos essa aproximação em forma fechada contra o ótimo penalizado exato calculado pelo método de Newton em uma grade 1D.

<!--en:704835f9-->
Para deslocamentos pequenos ($\mu = 0.2$), a fórmula quadrática $\mu^2/(4 + 16\gamma)$ coincide com a solução numérica exata dentro de 1% ao longo de todos os valores de $\gamma$.

<!--en:f850962c-->
### Norma Dual de Sobolev e Filtragem Passa-Baixas

<!--en:5490029c-->
Para distribuições gerais $p$ e $q$ próximas do equilíbrio, integrar por partes permite escrever a penalidade de gradiente como $\int m\,\|\nabla_x D\|^2 = \langle D, \mathcal{L}_m D \rangle$, em que $\mathcal{L}_m D = -\nabla \cdot (m \nabla D)$ é o laplaciano ponderado por $m$. Maximizar a aproximação quadrática local sobre todas as funções $D$ produz (Exercício :exref:`ex_convergence-prove-eqref-eq-gan`):

<!--en:ae769464-->
Quando $\gamma \to 0$, isso se reduz a $\tfrac{\ell'(0)^2}{4|\ell''(0)|} \int (p - q)^2/m \approx 2\,\mathrm{JS}(p, q)$. Quando $\gamma \to \infty$, aproxima-se de um múltiplo do quadrado da *norma dual de Sobolev* $\dot H^{-1}(m)$:

<!--en:43a22a09-->
Em regiões nas quais $m$ é aproximadamente uniforme, $\mathcal{L}_m$ multiplica um modo de Fourier de número de onda $\omega$ por $m\omega^2$, ponderando esse modo por $(|\ell''(0)| + \gamma\omega^2)^{-1}$ em vez de $|\ell''(0)|^{-1}$. Assim, $R_1 + R_2$ atua como um *filtro passa-baixas* espacial sobre $p - q$ com escala de comprimento de corte $\sqrt{\gamma / |\ell''(0)|}$ ($2\sqrt{\gamma}$ para a perda logística). Como $\nabla_x D$ tem unidades de inverso de comprimento, $\gamma$ tem unidades de comprimento ao quadrado e escala com a resolução e a norma dos dados. Observe também que $R_1 + R_2$ penaliza $\nabla_x D$ apenas no suporte de $m = (p+q)/2$; através do espaço vazio entre suportes disjuntos, o gradiente ainda depende da suavidade da rede neural crítica (Exercício :exref:`ex_convergence-penalized-best-response`).

<!--en:4eb8ea01-->
## A Receita R3GAN

<!--en:67f75286-->
A R3GAN :cite:`Huang.Gokaslan.Kuleshov.ea.2024` combina a perda de pareamento relativístico (`d2l.rpgan_loss_D` e `d2l.rpgan_loss_G` da :numref:`sec_gan_relativistic`) com ambas as penalidades de gradiente centradas em zero $R_1$ e $R_2$.

<!--en:1e671c9a-->
### Implementação das Perdas e Penalidades

<!--en:ce74f528-->
Para comparação, salvamos também `gan_loss_D` e `gan_loss_G`, que implementam a perda logística clássica do discriminador e a perda não saturante do gerador da :numref:`sec_basic_gan` com a mesma assinatura `(critic, real, fake)`.

<!--en:afaabf95-->
A função de penalidade retorna os quadrados das normas dos gradientes de entrada por amostra em ambos os lotes, antes do fator $\gamma/2$. Ela diferencia a *soma* das pontuações do crítico em relação ao lote de entrada: cada pontuação depende apenas de sua própria linha, de modo que uma única passagem reversa fornece o gradiente de entrada de cada amostra (a normalização em lote, que mistura linhas, quebraria essa propriedade). O gradiente de entrada permanece no grafo de diferenciação automática para que o otimizador possa diferenciar a penalidade em relação aos parâmetros do crítico. As amostras são mantidas constantes. A segunda diferenciação faz com que um passo penalizado do crítico custe aproximadamente duas passagens reversas.

<!--en:8699414f-->
`create_graph=True` mantém o grafo do gradiente de entrada para a segunda diferenciação, e `detach` torna as amostras constantes.

<!--en:a6741bf1-->
`jax.grad` sobre a soma das pontuações fornece os gradientes de entrada; diferenciar a penalidade em relação ao crítico aninha um segundo gradiente em torno dele, e `jax.lax.stop_gradient` torna as amostras constantes.

<!--en:d053ca34-->
### Os Passos de Treinamento

<!--en:589072f4-->
Um laço de treinamento alterna um passo de cada jogador. `critic_step` dá um passo do otimizador na perda do crítico somada a $\gamma/2$ vezes ambas as penalidades, mantendo o lote gerado fixo, e retorna a perda e as médias no lote dos gradientes de entrada ao quadrado nas amostras reais e geradas ($R_1$ e $R_2$ antes do fator $\gamma/2$), para que o laço possa registrar a inclinação do crítico. Em seguida, `generator_step` dá um passo na perda do gerador contra o crítico atualizado. Os rótulos opcionais `y` atendem ao crítico condicional da :numref:`sec_gan_conditional`.

<!--en:240cf81a-->
As funções de perda são argumentos estáticos dos passos compilados, de modo que cada par de perdas é compilado uma única vez, enquanto $\gamma$ é rastreado e pode mudar sem recompilação.

<!--en:871700d8-->
### Cobertura de Modas em uma Grade de 25 Gaussianas

<!--en:bf6d0766-->
Para testar como $R_1 + R_2$ e o ranqueamento pareado afetam a cobertura de modas em redes neurais, treinamos um gerador MLP de 3 camadas (latente 64D, duas camadas ocultas de 256 unidades ReLU) e um crítico MLP leaky-ReLU de 3 camadas em uma grade $5 \times 5$ de gaussianas 2D (espaçamento $2.0$, desvio padrão $\sigma = 0.05$). Avaliamos 10 000 amostras geradas por quatro métricas:

<!--en:71d36f1a-->
1. *Modas cobertas*: número de modas que recebem pelo menos $1/5$ de uma fatia igualitária ($1/25$) das amostras sobre as modas.

<!--en:d8335a76-->
2. *Fração sobre as modas*: fração de amostras a menos de $3\sigma = 0.15$ do centro da moda mais próxima ($98.9\%$ na distribuição verdadeira).

<!--en:a3a2a7d4-->
3. *Distância média* até o centro mais próximo ($\approx 0.06$ na distribuição verdadeira).

<!--en:3fa0bf75-->
4. *Inclinação do crítico* $\mathbb{E}_q[\|\nabla_x D(x')\|^2]$ nas amostras geradas.

<!--en:5a3e0c32-->
Para avaliar nuvens de pontos geradas em relação aos centros da grade `centers`, `mode_stats` atribui cada amostra ao centro de moda mais próximo e retorna a contagem de modas cobertas, a fração de amostras dentro de $3\sigma$ e a distância média até o centro mais próximo:

<!--en:e66879ba-->
`train_grid` alterna `critic_step` e `generator_step` por 10 000 passos (tamanho de lote 1024) usando o Adam com $\beta_1 = 0$ (seguindo a R3GAN, já que momento positivo de primeira ordem em um campo vetorial rotacional pode reduzir a região de estabilidade) e decaimento em cosseno da taxa de aprendizado de $2 \times 10^{-3}$ até $2 \times 10^{-4}$.

<!--en:50f73ea8-->
Executamos um experimento fatorial $2 \times 2$ cruzando os dois objetivos (não saturante clássico `NS` vs. `pairing`) com $\gamma = 0$ (sem penalidade) e $\gamma = 1$ ($R_1 + R_2$), em três sementes cada, além de uma execução superamortecida em $\gamma = 10$.

<!--en:a4879047-->
Tabulamos agora `mode_stats` nas 10 000 amostras geradas de cada execução ao lado da norma quadrática final do gradiente do crítico $\mathbb{E}_q[\|\nabla_x D(x')\|^2]$:

<!--en:0056605a-->
Traçar 3000 amostras geradas da primeira execução de cada um dos quatro braços principais sobre os 25 centros de modas (`grid`) evidencia diretamente a diferença na cobertura de modas:

<!--en:5ab7920e-->
Os resultados isolam os papéis das penalidades de gradiente e da perda de pareamento:

<!--en:cd9d7eeb-->
- **Penalidades de gradiente impulsionam a cobertura de modas:** sem penalidades ($\gamma = 0$), os gradientes do crítico permanecem íngremes ($\mathbb{E}_q\|\nabla_x D\|^2 \in [0.7, 17]$) e a cobertura de modas é instável (caindo para 12–25 modas conforme a semente). Com $R_1 + R_2$ em $\gamma = 1$, os gradientes do crítico são amortecidos em três ordens de grandeza ($\sim 10^{-3}$) e toda execução cobre todas as 25 modas tanto em `NS` quanto em `pairing`.

<!--en:93c0b679-->
- **Superamortecimento em $\gamma$ grande:** elevar $\gamma$ para $10$ achata excessivamente o crítico ($\sim 10^{-4}$), retardando a convergência de modo que apenas 20–30% das amostras caem dentro de $3\sigma$ de uma moda após 10 000 passos.

<!--en:7b9081cb-->
Por fim, inspecionar as curvas ao longo dos pontos de salvamento mostra por que uma curva tranquila da perda do crítico deve ser interpretada com cautela:

<!--en:d6fa9238-->
Nas execuções penalizadas, a perda do crítico permanece perto de seu valor de equilíbrio ($2\log 2 \approx 1.39$ para `NS`, $\log 2 \approx 0.69$ para `pairing`) desde o primeiro ponto de salvamento, mesmo quando apenas 1–3% das amostras geradas estão sobre uma moda, pois a penalidade de gradiente mantém $D(x)$ pequeno em toda parte. Uma perda do crítico em equilíbrio indica um crítico plano, e não necessariamente um gerador convergido.

<!--en:30ac03ff-->
## Resumo

<!--en:f3db6f33-->
Na Dirac-GAN de dois parâmetros ($p = \delta_0, q_\theta = \delta_\theta, D_\psi(x) = \psi x$), o fluxo de gradiente em tempo contínuo orbita em círculos de raio constante, passos discretos simultâneos espiralam para fora e passos discretos alternados permanecem presos em uma faixa limitada. Subtrair as penalidades de gradiente centradas em zero $R_1 = \frac{\gamma}{2}\mathbb{E}_p[\|\nabla_x D(x)\|^2]$ e $R_2 = \frac{\gamma}{2}\mathbb{E}_q[\|\nabla_{x'} D(x')\|^2]$ desloca os autovalores da jacobiana para o semiplano esquerdo aberto ($\operatorname{Re}(\nu_{1,2}) < 0$) para todo $\gamma > 0$, tornando o equilíbrio localmente exponencialmente estável. Perto do equilíbrio, $R_1 + R_2$ atua como um filtro espacial passa-baixas sobre $p - q$ com escala de comprimento de corte $2\sqrt{\gamma}$ sob a perda logística, interpolando entre $2\,\mathrm{JS}(p, q)$ em grandes escalas e o quadrado da norma dual de Sobolev $\|p - q\|_{\dot H^{-1}(m)}^2$ em escalas finas. Empiricamente, na grade de 25 gaussianas, $R_1 + R_2$ em $\gamma = 1$ amortece a inclinação do crítico em três ordens de grandeza e produz cobertura completa de modas tanto sob o objetivo logístico clássico quanto sob o de pareamento relativístico.

<!--en:2294243a-->
## Exercícios

<!--en:6e8d31fd-->
1. [code] **Estabilidade em tempo discreto da Dirac-GAN.** A descida de gradiente simultânea com tamanho de passo $h$ mapeia $(\theta, \psi) \mapsto (\theta, \psi) + h\,\mathbf{u}(\theta, \psi)$.
    1. Mostre que em $\gamma = 0$ a jacobiana da atualização discreta em $(0, 0)$ tem autovalores $1 \pm i\,h\,\ell'(0)$, cujo módulo é $\sqrt{1 + h^2\ell'(0)^2} > 1$ para todo $h > 0$.
    1. Para $\gamma > 0$, os autovalores são $1 + h\nu_{1,2}$ com $\nu_{1,2}$ dados pela :eqref:`eq_gan_dirac_pen`. Mostre que no regime subamortecido $\gamma < 2\ell'(0)$ a atualização discreta é localmente estável ($|1 + h\nu_{1,2}| < 1$) se e somente se $h < \gamma / \ell'(0)^2$.
    1. Verifique esse limiar em $\gamma = 0.3$ ($\ell'(0) = \tfrac12$, limiar $h = 1.2$) executando `trajectory(euler_step, (0.1, 0.1), h, 3000, gamma=0.3)` em $h = 1.1$ e $h = 1.3$.
   :exlabel:`ex_convergence-discrete-simultaneous-update-dirac`

<!--en:1e4201a7-->
1. **Melhor resposta penalizada na Dirac-GAN.** Considere $V_\gamma(\theta) = \sup_\psi \{V(\theta, \psi) - \gamma\psi^2\}$ na Dirac-GAN com $\ell = \log \sigma$.
    1. Mostre que, para $\theta$ pequeno, a inclinação maximizadora é $\psi^\star \approx -\ell'(0)\theta / (2\gamma)$ e $V_\gamma(\theta) = 2\ell(0) + \frac{\ell'(0)^2}{4\gamma}\theta^2 + O(\theta^4)$, coincidindo com a :eqref:`eq_gan_sobolev` com $W_2(\delta_0, \delta_\theta) = |\theta|$.
    1. Agora deixe $D$ variar sobre todas as funções diferenciáveis penalizadas por $\gamma\int m\,\|\nabla_x D\|^2$. Mostre que, para massas pontuais $p = \delta_0$ e $q_\theta = \delta_\theta$ ($\theta \neq 0$), $\sup_D \{V_\ell(D) - R_1 - R_2\} = 2\sup_t \ell(t)$ independe de $\theta$. Por que uma rede neural crítica finita ainda fornece gradiente não nulo através da lacuna?
   :exlabel:`ex_convergence-penalized-best-response`

<!--en:38d187f2-->
1. **Penalizando apenas $R_1$ versus $R_1 + R_2$.** Sejam $p = \delta_0$, $q = \delta_1$, $\ell = \log \sigma$, e considere os críticos quadráticos $D_c(x) = -cx^2$ ($c \geq 0$).
    1. Calcule $R_1$ e $R_2$ para $D_c$, e mostre que $V_\ell(D_c) - R_1$ é estritamente crescente em $c$, não possuindo portanto maximizador finito.
    1. Mostre que, sob a perda não saturante do gerador $-\log \sigma(D_c(x'))$, a magnitude do gradiente do gerador em $x' = 1$ cresce ilimitadamente com $c$, ao passo que subtrair $R_1 + R_2$ produz um maximizador finito $c^\star < 1/(8\gamma)$.
   :exlabel:`ex_convergence-one-sided-penalty`

<!--en:761818a1-->
1. [code] **Atualizações alternadas na Dirac-GAN.** ● Atualizações alternadas aplicam $\psi_{k+1} = \psi_k + h\,u_\psi(\theta_k, \psi_k)$ seguido de $\theta_{k+1} = \theta_k + h\,u_\theta(\theta_k, \psi_{k+1})$.
    1. Linearize a atualização combinada em $(0, 0)$ para $\gamma = 0$ e mostre que sua jacobiana tem determinante $1$, com autovalores no círculo unitário se e somente se $h\,\ell'(0) \leq 2$.
    1. Execute `trajectory(alt_step, (0.1, 0.1), h, 10**5)` em $\gamma = 0$ para $h \in \{0.2, 1, 3, 5\}$, registre o raio mínimo e o máximo ao longo dos últimos $10^4$ passos e compare com $\gamma = 0.3$ em $h = 0.2$.
   :exlabel:`ex_convergence-alternating-updates`

<!--en:75285a96-->
1. [code] **Valor quadrático local e filtragem passa-baixas.** ● Escreva $\mathcal{A} = |\ell''(0)|\,m + \gamma\mathcal{L}_m$ com $\mathcal{L}_m D = -\nabla \cdot (m \nabla D)$.
    1. Usando integração por partes, mostre que

       $$|\ell''(0)|\int m\,D^2 + \gamma\int m\,\|\nabla_x D\|^2 = \langle D, \mathcal{A}D \rangle$$

       e deduza a :eqref:`eq_gan_local_value` maximizando ao longo de semirretas $t D_0$ e aplicando Cauchy–Schwarz.
    1. Sejam $p = \mathcal{N}(0, 1)$ e $q(x) = p(x)(1 + 0.1\sin(\omega x))$. Usando `penalized_value`, calcule a razão entre o valor penalizado em $\gamma \in \{0.01, 0.1, 1\}$ e o valor não penalizado em $\gamma = 0$ para $\omega \in \{0.5, 2, 8\}$, e compare com o fator de atenuação de Fourier para $m$ uniforme $(1 + 4\gamma\omega^2)^{-1}$.
   :exlabel:`ex_convergence-prove-eqref-eq-gan`

<!--en:92f68bc6-->
1. [code] **Dinâmica da penalidade centrada em um na Dirac-GAN.** ● Considere o retorno linear da WGAN $\ell(t) = t$ ($\ell'(0) = 1$) com a penalidade centrada em um $\frac{\gamma}{2}(|\psi| - 1)^2$ subtraída do objetivo do crítico.
    1. Mostre que o campo de gradiente simultâneo nunca se anula para $\psi \neq 0$, e encontre as posições $\theta$ do gerador nas quais seus limites laterais quando $\psi \to 0^\pm$ se anulam.
    1. Modifique `dirac_field` para usar a penalidade centrada em um e execute `trajectory` a partir de $(1, 1)$ com $h = 0.01$ por 40 000 passos em $\gamma = 1$ e $\gamma = 3$, verificando que em $\gamma = 3$ o gerador estaciona em $\theta = 3$.
   :exlabel:`ex_convergence-one-centered-dynamics`

<!--en:7602ff77-->
[Discussões](https://d2l.discourse.group/t/36811)

<!--en:dab7527a-->
Dinâmica de Jogos Minimax e Penalidades de Gradiente<br>**a Dirac-GAN · campos vetoriais rotacionais · espirais divergentes e ciclos-limite · penalidades $R_1$ e $R_2$ centradas em zero · filtragem dual de Sobolev · R3GAN**

<!--en:8f508d5d-->
::: {.slide title="Existência de Equilíbrio vs. Convergência por Gradiente"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:4785a917-->
- **Ótimo estático vs. dinâmica acoplada:** as Seções §{num:sec_basic_gan}–§{num:sec_gan_relativistic} supuseram que $D$ permanece em $D^\star$, mas na prática ambos os jogadores dão passos incrementais de gradiente que deslocam o objetivo um do outro.

<!--en:9ae46741-->
- **Contraexemplo mínimo (Mescheder et al., 2018):** mesmo em um jogo minimax de dois parâmetros com único equilíbrio em $(0, 0)$, dar $300$ passos simultâneos de gradiente ($h = 0.2$) a partir de $(1, 1)$ **dobra** a distância até $(0, 0)$, de $1.41$ para $2.87$.

<!--en:60893f85-->
- **Questão central:** como as penalidades centradas em zero ($R_1, R_2$) tornam o equilíbrio localmente exponencialmente estável?

<!--en:995a545c-->
::: {.slide title="A Dirac-GAN: Um Sistema Minimax de Dois Parâmetros"}

<!--en:501c00ab-->
[Modelo Analítico Mínimo]{.kicker}

<!--en:f42a6077-->
- **Dois parâmetros escalares (Mescheder et al., 2018):** dados reais $p = \delta_0$, gerador $q_\theta = \delta_\theta$ ($q_\theta = p \iff \theta = 0$) e crítico linear $D_\psi(x) = \psi x$.

<!--en:f22b439f-->
- **Melhor resposta descontínua:** para qualquer $\theta \neq 0$, maximizar sobre $\psi$ leva $\psi\theta \to -\infty$, resultando em um valor constante $\sup_\psi V(\theta, \psi) = \ell(0)$ com inclinação nula.

<!--en:e5cb70a9-->
::: {.slide title="O Fluxo de Gradiente em Tempo Contínuo Orbita em Círculos"}

<!--en:0feff368-->
[Campo Vetorial Rotacional]{.kicker}

<!--en:8ca68fe9-->
- **Conservação exata do raio:** como a velocidade $\mathbf{u}(\theta, \psi) = \ell'(-\psi\theta)(\psi, -\theta)$ é ortogonal a $(\theta, \psi)$, vale $\frac{d}{dt}(\theta^2 + \psi^2) = 0$.

<!--en:045b52f0-->
- **Autovalores imaginários da jacobiana:** linearizar em $(0, 0)$ produz $J = \left(\begin{smallmatrix} 0 & \ell'(0) \\ -\ell'(0) & 0 \end{smallmatrix}\right)$ com autovalores $\nu_{1,2} = \pm i\,\ell'(0)$ — um **centro** linear cujas trajetórias orbitam em círculos para sempre.

<!--en:4484cc5c-->
::: {.slide title="Tempo Discreto: Espirais Divergentes vs. Faixas-Limite"}

<!--en:4b0f8e8a-->
[Riscos da Discretização]{.kicker}

<!--en:943ae092-->
- **Passos simultâneos de Euler espiralam para fora para todo $h > 0$:** como $\mathbf{u} \perp (\theta, \psi)$, cada passo aumenta o raio (os autovalores $1 \pm i\,h\,\ell'(0)$ têm módulo $> 1$).

<!--en:8bbb9d5f-->
- **Passos alternados preservam área:** compor os meios-passos em $\psi$ e $\theta$ produz uma matriz $2 \times 2$ com $\det = 1$, prendendo as iterações em uma coroa circular limitada sem convergir.

<!--en:50792677-->
::: {.slide title="Retratos de Fase do Fluxo Sem Penalidade e com Penalidade"}

<!--en:7c839ab5-->
[Integração Numérica]{.kicker}

<!--en:99917632-->
Integrar a Dirac-GAN a partir de $(\theta_0, \psi_0) = (1, 1)$ (raio inicial $\sqrt{2} \approx 1.41$) confirma os quatro regimes dinâmicos:

<!--en:86493375-->
- **Esquerda (`flow`):** a integração contínua por RK4 orbita sobre o círculo de raio $1.41$.

<!--en:92f2c76a-->
- **Centro (`steps`, $h = 0.2$):** $300$ passos simultâneos espiralam para fora até o raio $2.87$, enquanto $2{,}000$ passos alternados orbitam em $[1.34, 1.42]$.

<!--en:c624dff0-->
- **Direita (`penalized`, $h = 0.2$):** adicionar uma penalidade centrada em zero no crítico leva os passos simultâneos de Euler diretamente para $(0, 0)$ (atingindo raio $6.5 \times 10^{-4}$ em $\gamma = 0.3$ e $7 \times 10^{-12}$ em $\gamma = 1.0$).

<!--en:fee07822-->
::: {.slide title="Penalidades de Gradiente Centradas em Zero (R₁ e R₂)"}

<!--en:409a615b-->
[Amortecendo o Crítico]{.kicker}

<!--en:354c6a88-->
- **Por que penalizar gradientes de entrada?** Em $q = p$, o crítico ótimo da razão logarítmica $D^\star(x) = \log(p/q) = 0$ é **completamente plano** ($\nabla_x D^\star = \mathbf{0}$), de modo que penalizar $\|\nabla_x D\|^2$ não desloca o equilíbrio $q = p$.

<!--en:954617e6-->
- **Penalidade combinada na mistura:** maximizar $V_\ell(D) - R_1 - R_2$ subtrai $R_1 + R_2 = \gamma\,\mathbb{E}_{x \sim m}[\|\nabla_x D(x)\|^2]$.

<!--en:70845e5f-->
::: {.slide title="Autovalores e Três Regimes de Amortecimento do Oscilador"}

<!--en:7f8dad08-->
[Oscilador Harmônico Amortecido]{.kicker}

<!--en:4d678fa7-->
- **Estabilidade local exponencial para todo $\gamma > 0$:** $\operatorname{Re}(\nu_{1,2}) < 0$ nos três regimes de oscilador (subamortecido $0 < \gamma < 2\ell'(0)$, criticamente amortecido $\gamma = 2\ell'(0)$ e superamortecido $\gamma > 2\ell'(0)$).

<!--en:8ced3575-->
- **Armadilha do superamortecimento ($\gamma \gg 1$):** o autovalor lento $\nu_{\textrm{slow}} \approx -\ell'(0)^2/\gamma \to 0$ retarda a convergência do gerador quando $\gamma$ é excessivamente grande.

<!--en:8d1e4504-->
::: {.slide title="Convergência Local em Redes e Projeto da Penalidade"}

<!--en:8ef87564-->
[Generalização e Regras de Projeto]{.kicker}

<!--en:1d878eae-->
- **Convergência exponencial local (Mescheder et al., 2018):** perto de $q_{\theta^\star} = p$, onde $D_{\psi^\star}$ é plano sobre $\operatorname{supp}(p)$, atualizações simultâneas e alternadas com $R_1$/$R_2$ convergem exponencialmente.

<!--en:cccd6a7a-->
- **Centradas em zero ($R_1, R_2$) vs. centradas em um (WGAN-GP):** a WGAN-GP impõe inclinação unitária $\|\nabla_x D\| = 1$ mesmo em $q = p$. Com isso, a Dirac-GAN nunca alcança a origem: estaciona em $|\theta| = \gamma$ para $\gamma \geq 2$ e cicla para $\gamma$ menor.

<!--en:8103b8de-->
- **Por que $R_1 + R_2$ supera $R_1$ isolada:** longe do equilíbrio ($p = \delta_0, q = \delta_1$), um crítico quadrático $D_c(x) = -cx^2$ tem $R_1 = 0$ em $x = 0$ e permite $c \to \infty$; adicionar $R_2$ limita $c^\star < 1/(8\gamma)$.

<!--en:d901e143-->
::: {.slide title="Efeito das Penalidades na Função Valor Local"}

<!--en:fc6c1469-->
[Expansão Quadrática e Deslocamento Gaussiano]{.kicker}

<!--en:11c219c6-->
Como subtrair $R_1 + R_2 = \gamma\int m\,\|\nabla_x D\|^2$ modifica a divergência perto do equilíbrio? Expandir $\ell(t) \approx \ell(0) + \ell'(0)t - \frac{1}{2}|\ell''(0)|t^2$ até segunda ordem em $D$ resulta em:

<!--en:29ea9840-->
- **Deslocamento gaussiano 1D ($p = \mathcal{N}(0, 1)$, $q = \mathcal{N}(\mu, 1)$, crítico linear $D(x) = cx$):** para $\mu$ pequeno, maximizar $-\ell'(0)\mu c - (|\ell''(0)| + \gamma)c^2$ sob a perda logística ($\ell'(0) = \frac{1}{2}, |\ell''(0)| = \frac{1}{4}$) reduz tanto a inclinação ótima quanto o valor local pelo fator $1 + 4\gamma$:
  $$c^\star = -\frac{\mu}{1 + 4\gamma}, \qquad V_\gamma(D^\star) - 2\ell(0) \approx \frac{\mu^2}{4 + 16\gamma}$$

<!--en:3ca8effe-->
::: {.slide title="Efeito das Penalidades na Função Valor Local (Verificação)" layout="tall-output"}

<!--en:fc6c1469-2-->
[Expansão Quadrática e Deslocamento Gaussiano]{.kicker}

<!--en:b26d963c-->
Resolvendo o jogo penalizado de forma exata em uma grade (subida de Newton em $D$) e comparando com o valor local $\mu^2/(4 + 16\gamma)$ e com o valor para $\gamma$ grande $\mu^2/(16\gamma)$:

<!--en:51723cc2-->
::: {.slide title="Norma Dual de Sobolev e Filtragem Espacial Passa-Baixas"}

<!--en:593d3556-->
[Interpretação Multiescala]{.kicker}

<!--en:97b8be21-->
- **Interpolando JS e norma dual de Sobolev:** com $\mathcal{L}_m D = -\nabla \cdot (m\nabla D)$, o valor local transita de $2\,\mathrm{JS}(p, q)$ quando $\gamma \to 0$ para $\frac{\ell'(0)^2}{4\gamma}\|p - q\|_{\dot{H}^{-1}(m)}^2$ quando $\gamma \to \infty$.

<!--en:882511bf-->
- **Filtro espacial passa-baixas:** atenua o número de onda de Fourier $\omega$ por $(|\ell''(0)| + \gamma\omega^2)^{-1}$ abaixo da escala de comprimento de corte $2\sqrt{\gamma}$ ($\gamma$ tem unidades de **comprimento ao quadrado**).

<!--en:d7a3e679-->
::: {.slide title="Implementando Penalidades R₁ + R₂ Diferenciáveis"}

<!--en:ee7e92be-->
[Autodiff de Ordem Superior]{.kicker}

<!--en:068e79da-->
Como a pontuação do crítico $D(x_i)$ de cada amostra depende apenas da linha $x_i$ (desde que a normalização em lote seja omitida), diferenciar a soma $\sum_i D(x_i)$ em relação ao lote de entrada $x$ calcula o gradiente de entrada $\nabla_{x_i} D(x_i)$ de todas as amostras em uma única passagem reversa:

<!--en:725e9360-->
**Custo computacional:** manter o gradiente de entrada no grafo de diferenciação automática para que o otimizador possa diferenciar $\|\nabla_x D(x)\|^2$ em relação aos parâmetros do crítico faz cada atualização penalizada do crítico custar aproximadamente **duas passagens reversas**.

<!--en:d2f17ffe-->
::: {.slide title="As Funções de Passo do Crítico e do Gerador na R3GAN" layout="tight"}

<!--en:d05abed0-->
[Receita de Treinamento em Código]{.kicker}

<!--en:192f1bc6-->
A R3GAN (Huang et al., 2024) combina a perda de pareamento relativístico (`rpgan_loss_D`, `rpgan_loss_G`) com $R_1 + R_2$. `critic_step` atualiza `net_D` sobre `loss_D + gamma / 2 * (r1 + r2).mean()` e retorna as médias no lote sem escala de $R_1$ e $R_2$ para registro:

<!--en:1faf0046-->
::: {.slide title="As Funções de Passo do Crítico e do Gerador na R3GAN (cont.)" layout="tight"}

<!--en:d05abed0-2-->
[Receita de Treinamento em Código]{.kicker}

<!--en:1db90cfe-->
`generator_step` dá um passo na perda do gerador contra o crítico corrente:

<!--en:043c6037-->
::: {.slide title="Benchmark de Cobertura de Modas: 25 Gaussianas em uma Grade 5×5"}

<!--en:5e7332f1-->
[Configuração Experimental]{.kicker}

<!--en:72c9740d-->
- **Grade gaussiana $5 \times 5$ (espaçamento $2.0, \sigma = 0.05$):** gerador MLP ReLU de 3 camadas ($64 \to 256 \to 256 \to 2$) e crítico leaky-ReLU treinados por $10{,}000$ passos com o Adam **$\beta_1 = 0, \beta_2 = 0.99$**.

<!--en:e5d93ca4-->
- **Delineamento fatorial $2 \times 2$ (3 sementes por braço):** cruza objetivo (`NS` vs. `pairing`) com penalidade ($\gamma = 0$ vs. $\gamma = 1$), mais um controle superamortecido $\gamma = 10$.

<!--en:5302c065-->
- **Quatro métricas quantitativas:** modas cobertas (de $25$), fração sobre as modas (dentro de $3\sigma = 0.15$), distância média ao centro mais próximo e inclinação do crítico $\mathbb{E}_q[\|\nabla_x D(x')\|^2]$.

<!--en:14467407-->
::: {.slide title="Resultados nas 25 Gaussianas: Penalidades Impulsionam a Cobertura" layout="code"}

<!--en:c0b0d553-->
[Comparação Quantitativa]{.kicker}

<!--en:b3c4d662-->
Avaliar $10{,}000$ amostras no passo $10{,}000$ isola o papel de cada ingrediente:

<!--en:e89e817b-->
- **Penalidades de gradiente ($R_1 + R_2$ em $\gamma = 1$) impulsionam a cobertura de modas:** sem penalidades ($\gamma = 0$), os gradientes do crítico permanecem íngremes ($\mathbb{E}_q\|\nabla_x D\|^2 \in [0.7, 17]$) e a cobertura de modas é instável ($12\text{--}25$ modas). Com $\gamma = 1$, a inclinação do crítico cai em três ordens de grandeza ($\sim 10^{-3}$) e **toda execução cobre todas as $25$ modas** tanto em `NS` quanto em `pairing`.

<!--en:9c10ac9f-->
::: {.slide title="Visualizando Cobertura de Modas e Superamortecimento"}

<!--en:b71a2f41-->
[Distribuições Espaciais]{.kicker}

<!--en:68eac498-->
- **Penalizado vs. sem penalidade:** ambos os braços com $\gamma = 1$ (`NS + R1 + R2` e `pairing + R1 + R2`) povoam todos os $25$ centros da grade, ao passo que execuções sem penalidade perdem modas ou deixam agrupamentos desiguais.

<!--en:1293cab6-->
- **Por que filamentos conectam modas vizinhas:** um gerador ReLU contínuo mapeia o espaço latente gaussiano conexo $\mathcal{N}(0, I_{64})$ sobre uma superfície conexa, deixando pontes finas entre as modas.

<!--en:e165e485-->
- **Superamortecimento ($\gamma = 10$):** achatar demais o crítico ($\mathbb{E}_q\|\nabla_x D\|^2 \sim 10^{-4}$) retarda a convergência, deixando apenas $20\text{--}30\%$ das amostras dentro de $3\sigma$ de uma moda após $10{,}000$ passos.

<!--en:7797546c-->
::: {.slide title="Armadilha Diagnóstica: Perdas Calmas Não Certificam Nada" layout="tall-output"}

<!--en:531426db-->
[Risco de Monitoramento]{.kicker}

<!--en:e6a19a5a-->
Comparar a fração de amostras sobre as modas com a perda do crítico ao longo de todos os $8$ pontos de salvamento (a cada $1{,}250$ passos) revela um risco crítico de monitoramento:

<!--en:e67e6383-->
**Por que uma perda do crítico em equilíbrio não certifica convergência:** em toda execução penalizada, a perda do crítico fica exatamente em seu valor de equilíbrio ($2\log 2 \approx 1.39$ para `NS`; $\log 2 \approx 0.69$ para `pairing`) já no primeiro ponto de salvamento no passo $1{,}250$ — quando apenas **$1\text{--}3\%$** das amostras geradas estão sobre uma moda. Como $R_1 + R_2$ força $D(x)$ a permanecer quase plano em toda parte, uma perda do crítico em equilíbrio confirma apenas que o crítico está amortecido, nunca que $q$ coincide com $p$.

<!--en:2df0d67b-->
::: {.slide title="Teste de Conceitos: Dinâmica Minimax e Penalidades"}

<!--en:929b7671-->
[Teste de Conceitos]{.kicker}

<!--en:5cfed2a1-->
Teste seu entendimento sobre dinâmica rotacional minimax e penalidades de gradiente centradas em zero:

<!--en:c1fb0c56-->
1. **Limiar de estabilidade de Euler discreto:** na Dirac-GAN penalizada com perda logística ($\ell'(0) = \frac{1}{2}$), os autovalores contínuos da jacobiana são $\nu_{1,2} = -\frac{\gamma}{2} \pm i\sqrt{\ell'(0)^2 - \gamma^2/4}$ no regime subamortecido $\gamma < 1$. Qual é o tamanho máximo de passo $h$ para o qual passos discretos simultâneos de Euler convergem ($|1 + h\nu_{1,2}| < 1$), e qual é seu valor numérico em $\gamma = 0.3$?

<!--en:28d5853c-->
2. **Deslocamento gaussiano penalizado:** para $p = \mathcal{N}(0, 1)$ e $q = \mathcal{N}(\mu, 1)$ com pequeno deslocamento $\mu = 0.2$ sob a perda logística, por qual fator $\gamma = 1$ reduz a inclinação ótima $c^\star$ do crítico linear em comparação com $\gamma = 0$?

<!--en:557b98b6-->
**Respostas:**

<!--en:dc114740-->
1. Como $\nu_1 \nu_2 = |\nu|^2 = \ell'(0)^2$ e $2\operatorname{Re}(\nu) = -\gamma$, tem-se $|1 + h\nu|^2 = 1 - h\gamma + h^2\ell'(0)^2 < 1$ $\iff$ $h < \frac{\gamma}{\ell'(0)^2} = \mathbf{4\gamma}$. Em $\gamma = 0.3$, passos simultâneos de Euler convergem para **$h < 1.2$**.

<!--en:17ba2658-->
2. Como $c^\star = -\frac{\mu}{1 + 4\gamma}$, escolher $\gamma = 1$ reduz tanto a inclinação do crítico quanto o valor quadrático local $\frac{\mu^2}{4 + 16\gamma}$ por um fator de $1 + 4(1) = \mathbf{5\times}$.

<!--en:3923d6bc-->
::: {.slide title="Teste de Conceitos: Dinâmica Minimax e Penalidades (cont.)"}

<!--en:929b7671-2-->
[Teste de Conceitos]{.kicker}

<!--en:56978812-->
3. **Pareamento na Dirac-GAN:** substituir a perda logística de amostra única pela perda de pareamento relativístico $\ell(D_\psi(0) - D_\psi(\theta))$ altera o campo vetorial da Dirac-GAN sem penalidade?

<!--en:23db34b8-->
**Resposta:**

<!--en:4a9026d1-->
3. **Não.** Como $D_\psi(0) = 0$, o objetivo de pareamento $\ell(D_\psi(0) - D_\psi(\theta)) = \ell(-\psi\theta)$ difere do objetivo de amostra única $\ell(0) + \ell(-\psi\theta)$ apenas pela constante $\ell(0)$, produzindo exatamente o mesmo campo vetorial rotacional.

<!--en:4b595563-->
::: {.slide title="Resumo: Dinâmica, Penalidades de Gradiente e R3GAN"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:25042699-->
| Regime dinâmico / mecanismo | Forma matemática | Autovalores da jacobiana / valor | Comportamento no treinamento e papel prático |

<!--en:fb30d42d-->
| **Fluxo da Dirac-GAN sem penalidade** | $\dot{\theta} = \psi\ell'(-\psi\theta)$, $\dot{\psi} = -\theta\ell'(-\psi\theta)$ | $\nu_{1,2} = \pm i\,\ell'(0)$ (centro linear) | $\frac{d}{dt}(\theta^2 + \psi^2) = 0$; orbita em círculos de raio constante |

<!--en:d94ca99e-->
| **Passos simultâneos discretos** | $(\theta, \psi) \mapsto (\theta, \psi) + h\,\mathbf{u}(\theta, \psi)$ | $1 \pm i\,h\,\ell'(0)$ ($|\lambda| = \sqrt{1 + h^2\ell'(0)^2} > 1$) | Espirala para fora para todo tamanho de passo $h > 0$ |

<!--en:96136fd7-->
| **Passos alternados discretos** | Meio-passo do crítico $\to$ meio-passo do gerador | $\det = 1$; no círculo unitário para $h\ell'(0) \le 2$ | Cisalhamentos que preservam área; orbita em faixa limitada |

<!--en:3a4d613b-->
| **Penalidades centradas em zero ($R_1, R_2$)** | $R_1 + R_2 = \gamma\,\mathbb{E}_m[\|\nabla_x D(x)\|^2]$ | $\nu_{1,2} = -\frac{\gamma}{2} \pm \sqrt{\frac{\gamma^2}{4} - \ell'(0)^2}$ ($\operatorname{Re} < 0$) | Convergência local exponencial para todo $\gamma > 0$ |

<!--en:ca520296-->
| **Valor penalizado local** | $\frac{\ell'(0)^2}{4}\langle p - q, (|\ell''(0)|m + \gamma\mathcal{L}_m)^{-1}(p - q)\rangle$ | Reduz deslocamento gaussiano por $1 + 4\gamma$ | Filtra $p - q$ em passa-baixas abaixo da escala de corte $2\sqrt{\gamma}$ ($\dot{H}^{-1}(m)$) |

<!--en:d5b411bc-->
| **Receita R3GAN** | $\operatorname{softplus}(D(x') - D(x)) + \frac{\gamma}{2}(R_1 + R_2)$ | Combinada com o Adam $\beta_1 = 0$ e sem BatchNorm | Amortece a inclinação do crítico em $1000\times$; cobre todas as $25$ modas |
