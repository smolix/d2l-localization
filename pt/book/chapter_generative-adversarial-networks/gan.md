<!--en:4c69064d-->
# Redes Adversárias Generativas

<!--en:46798c9f-->
:citet:`Goodfellow.Pouget-Abadie.Mirza.ea.2014` introduziram as *redes adversárias generativas* (GANs) combinando uma rede geradora com um classificador binário, chamado *discriminador* ou *crítico*, que aprende a distinguir dados reais de amostras geradas, de modo semelhante ao classificador de domínio usado para correção de mudança de covariáveis na :numref:`subsec_covariate-shift-correction`.

<!--en:7c902b45-->
Duas questões fundamentais surgem imediatamente:

<!--en:fcc1f072-->
1. Se um gerador engana o discriminador, ele de fato aprendeu a igualar a distribuição dos dados $p$?

<!--en:7f3a4c87-->
2. Quando o discriminador separa facilmente as amostras geradas dos dados reais, seu gradiente ainda guia o gerador em direção a $p$?

<!--en:e455afc8-->
Como o discriminador ótimo para um gerador fixo pode ser deduzido em forma fechada, podemos responder a ambas as perguntas analiticamente. Em seguida, verificamos nossa análise em um problema gaussiano 2D no qual densidades exatas e divergências KL estão disponíveis em forma fechada e, por fim, treinamos um gerador perceptron multicamadas em imagens do Fashion-MNIST.

<!--en:6d75088a-->
## Da Verossimilhança à Comparação de Duas Amostras

<!--en:de1afe1e-->
### Geradores Implícitos

<!--en:b2409eaa-->
A estimação por máxima verossimilhança exige avaliar a log-densidade do modelo $\log p_\theta(x)$ em cada observação. Em contraste, os geradores deste capítulo são *implícitos*: amostram um vetor latente $z \sim \mathcal{N}(0, I_{d_z})$ e o passam por uma rede determinística $x' = G(z)$. Quando a dimensão latente $d_z$ é menor do que a dimensão dos dados $d_x$, as amostras geradas situam-se sobre uma variedade de baixa dimensão e não admitem densidade em relação à medida de Lebesgue em $\mathbb{R}^{d_x}$. Mesmo quando $d_z = d_x$, calcular a densidade induzida pela fórmula de mudança de variáveis exige que $G$ seja invertível com determinante jacobiano tratável.

<!--en:0b2e14b3-->
Além disso, alta log-verossimilhança de teste não garante amostras realistas :cite:`Theis.Oord.Bethge.2016`. Considere uma mistura da distribuição verdadeira dos dados com ruído uniforme ou gaussiano:

<!--en:f4b7aae5-->
Como $\tilde p(x) \geq 0.01\, p_{\textrm{data}}(x)$ em toda parte, sua log-verossimilhança esperada fica abaixo da distribuição verdadeira dos dados em no máximo $\log 100 \approx 4.6$ nats — uma diferença desprezível para imagens, cujas log-verossimilhanças abrangem milhares de nats. Ainda assim, 99% das amostras sorteadas de $\tilde p$ são puro ruído. Avaliar um gerador de amostras exige, portanto, inspecionar suas amostras diretamente.

<!--en:26916f90-->
### Discriminando Amostras Reais de Amostras Geradas

<!--en:3fda64e0-->
Um *teste de duas amostras* verifica se dois conjuntos de amostras provêm da mesma distribuição, e uma maneira natural de implementá-lo é treinar um classificador binário para separá-los. Uma GAN usa esse classificador para fornecer gradientes ao gerador. Seja $y \sim \textrm{Bernoulli}(\tfrac12)$ um rótulo de origem balanceado: se $y = 1$, sorteamos $x \sim p$ da distribuição dos dados; se $y = 0$, sorteamos $x \sim q$ da distribuição do gerador. A distribuição marginal de $x$ é a mistura balanceada $m = (p + q)/2$.

<!--en:42b4cb5e-->
O *crítico* (ou *discriminador*) é uma função $D: \mathcal{X} \to \mathbb{R}$ que produz um *logit de realismo*, de modo que $\sigma(D(x)) = 1/(1 + e^{-D(x)})$ estima a probabilidade a posteriori $P(y = 1 \mid x)$. Seguindo :citet:`Goodfellow.Pouget-Abadie.Mirza.ea.2014`, nosso código usa `net_D` e `update_D` para a rede discriminadora, enquanto o texto emprega também o termo *crítico* para abranger redes de pontuação não probabilísticas mais adiante no capítulo. (Observe que o crítico de uma GAN difere do crítico de função valor no aprendizado por reforço ator-crítico, na :numref:`sec_actorcritic`.)

<!--en:ccf16978-->
Como mostrado na :numref:`fig_gan`, o treinamento alterna entre as duas redes: o discriminador é atualizado para separar minilotes reais de minilotes gerados, e o gerador é atualizado por gradientes retropropagados através do discriminador para tornar suas amostras mais difíceis de classificar como falsas.

<!--en:42fe6a92-->
![Treinamento adversário. O gerador $G$ mapeia sorteios latentes $z$ em amostras geradas, e o crítico $D$ pontua tanto as amostras geradas quanto as reais. O crítico maximiza sua pontuação nos dados reais e a minimiza nas amostras geradas, enquanto o gerador usa os gradientes através de $D$ para tornar as duas distribuições indistinguíveis.](../img/mdl-gan-architecture.svg)

<!--en:625509f0-->
## O Objetivo de Perda Logarítmica

<!--en:67148fec-->
Treinar o discriminador por entropia cruzada binária (perda logarítmica) em amostras reais e geradas balanceadas produz a função valor minimax de :citet:`Goodfellow.Pouget-Abadie.Mirza.ea.2014`:

<!--en:2afd792c-->
O discriminador maximiza $V(D)$, enquanto o gerador afeta apenas o segundo termo e busca minimizar $V(D)$, resultando no problema minimax $\min_G \max_D V(D)$.

<!--en:dbfd9dad-->
### O Crítico Ótimo

<!--en:313ef184-->
Para uma distribuição fixa $q$ do gerador, maximizar a :eqref:`eq_gan_V` desacopla-se ponto a ponto em $x$. Em cada ponto $x$, o integrando é $p(x) \log \sigma(D(x)) + q(x) \log \sigma(-D(x))$. Escrevendo $u = \sigma(D(x)) \in (0, 1)$, maximizar a função estritamente côncava $p \log u + q \log(1-u)$ pela condição de primeira ordem $p/u = q/(1-u)$ fornece o único ótimo:

<!--en:528a3953-->
Assim, o discriminador ótimo produz a probabilidade a posteriori de Bayes $P(y = 1 \mid x)$, e seu logit $D^\star(x)$ é igual ao *logaritmo da razão de densidades* $\lambda(x) = \log \rho(x)$, em que $\rho(x) = p(x)/q(x)$. Mesmo sem que $q(x)$ possua densidade em forma fechada, a classificação binária estima $\log(p/q)$ diretamente a partir de amostras. Além disso, o objetivo de perda logarítmica fixa de maneira única a constante aditiva de $D^\star$: deslocar $D^\star$ por qualquer constante não nula $b$ reduz estritamente $V$ (Exercício :exref:`ex_gan-log-loss-game-identifies`), de modo que $D^\star(x) > 0$ exatamente onde $p(x) > q(x)$.

<!--en:92e3c159-->
Por exemplo, para duas gaussianas de variância unitária $p = \mathcal{N}(0, 1)$ e $q = \mathcal{N}(\mu, 1)$, o logit ótimo é afim em $x$:

<!--en:607579a0-->
que muda de sinal no ponto médio $\mu/2$. Quando $p$ e $q$ têm matrizes de covariância diferentes, $\lambda(x)$ é quadrático em $x$ e exige um discriminador não linear.

<!--en:96d3c188-->
### Conexão com a Divergência de Jensen–Shannon

<!--en:26a94c3f-->
Substituir o discriminador ótimo $\sigma(D^\star) = p/(2m)$ e $\sigma(-D^\star) = q/(2m)$ de volta na :eqref:`eq_gan_V` revela o que o gerador minimiza contra um discriminador ótimo:

<!--en:0513edb9-->
Usando a definição da divergência de Jensen–Shannon, $\mathrm{JS}(p, q) = \tfrac12 D_{\textrm{KL}}(p \,\|\, m) + \tfrac12 D_{\textrm{KL}}(q \,\|\, m)$, obtemos:

<!--en:071e6583-->
Como $\mathrm{JS}(p, q) \geq 0$ com igualdade se e somente se $q = p$, minimizar $\max_D V(D)$ recupera de maneira única a distribuição dos dados $q = p$ no mínimo global $-2\log 2$ (onde $D^\star(x) = 0$ em toda parte e o discriminador se reduz ao palpite aleatório).

<!--en:48d04427-->
Expandir $D_{\textrm{KL}}(p \,\|\, m)$ e $D_{\textrm{KL}}(q \,\|\, m)$ em termos de entropias diferenciais fornece uma interpretação em teoria da informação:

<!--en:6ddd18a6-->
Isto é, $\mathrm{JS}(p, q)$ é igual à informação mútua $I(x; y)$ entre uma amostra $x \sim m$ e seu rótulo binário de origem $y$. Como um rótulo binário carrega no máximo $\log 2$ nats de informação, vale $0 \leq \mathrm{JS}(p, q) \leq \log 2$, atingindo $\log 2$ sempre que $p$ e $q$ têm suportes disjuntos.

<!--en:fde6e151-->
### Suportes Disjuntos e Desvanecimento de Gradientes

<!--en:ba7ee6ef-->
Como $\mathrm{JS}(p, q)$ satura em $\log 2$, o objetivo minimax torna-se constante sempre que os suportes de $p$ e $q$ não se sobrepõem. Por exemplo, se $p = \delta_0$ e $q_\theta = \delta_\theta$ são massas pontuais em $\mathbb{R}$, então $\mathrm{JS}(p, q_\theta) = \log 2$ para todo $\theta \neq 0$, fornecendo gradiente nulo em relação a $\theta$, por mais próximo que $\theta$ esteja de $0$. Mesmo quando os suportes se sobrepõem nas caudas, como em $p = \mathcal{N}(0, 1)$ e $q = \mathcal{N}(\mu, 1)$, $\mathrm{JS}(p, q)$ vale $0.11$, $0.34$ e $0.63$ nats em $\mu = 1, 2, 4$, e em $\mu = 8$ dista menos de $10^{-4}$ de $\log 2 \approx 0.6931$. A :numref:`fig_gan_js_saturation` mostra toda a curva: ela já está plana muito antes de as duas gaussianas deixarem de se sobrepor em qualquer sentido formal.

<!--en:c7f727a2-->
![A divergência de Jensen–Shannon entre $p = \mathcal{N}(0, 1)$ e $q = \mathcal{N}(\mu, 1)$ em função do deslocamento $\mu$. A divergência atinge seu teto $\log 2$ dentro de poucos desvios padrão. Além disso, a curva é plana, e uma curva plana não fornece gradiente ao gerador.](../img/mdl-gan-js-saturation.svg)

<!--en:5a39a98c-->
Em altas dimensões, suportes disjuntos são a regra, e não a exceção: tanto imagens naturais quanto as saídas de um gerador $G: \mathbb{R}^{d_z} \to \mathbb{R}^{d_x}$ com $d_z \ll d_x$ concentram-se em variedades de baixa dimensão cuja interseção tipicamente tem medida nula :cite:`Arjovsky.Bottou.2017`. Quando o discriminador as separa perfeitamente, o valor minimax satura.

<!--en:b9cd5f81-->
O remédio mais direto consiste em fazer os suportes se sobreporem. Suponha que adicionemos ruído gaussiano independente de escala $s$ a toda amostra real e a toda amostra gerada antes que o discriminador as veja. O discriminador passa então a comparar duas densidades suavizadas, positivas em toda parte. Para as massas pontuais acima, elas são $\mathcal{N}(0, s^2)$ e $\mathcal{N}(\theta, s^2)$, e sua divergência é a curva da :numref:`fig_gan_js_saturation` lida em $\mu = \theta/s$: o gerador recebe gradiente enquanto $\theta$ estiver dentro de alguns múltiplos de $s$. Esse é o *ruído de instância* :cite:`Sonderby.Caballero.Theis.ea.2017,Arjovsky.Bottou.2017`. Infelizmente, o gerador passa a igualar os dados borrados em vez dos dados limpos, de modo que $s$ precisa ser reduzido gradualmente até zero durante o treinamento. Essa ideia retorna na :numref:`sec_gan_beyond`, em que as amostras recebem ruído de um modelo de difusão.

<!--en:5bc537ed-->
## O Gradiente do Gerador

<!--en:67d51059-->
Na prática, o gerador dá passos de gradiente contra um discriminador fixo $D$ em vez de minimizar $\max_D V(D)$ diretamente. Examinemos o gradiente do objetivo do gerador.

<!--en:c9766b3d-->
### Pesos Saturantes versus Não Saturantes

<!--en:685cac51-->
Na formulação minimax literal, o gerador minimiza $\mathbb{E}_z[\log \sigma(-D(G(z)))]$ em relação a seus parâmetros $\theta$. Usando $\tfrac{d}{du} \log \sigma(-u) = -\sigma(u)$ e $x' = G(z)$, o gradiente é:

<!--en:ba9fe15b-->
Cada amostra gerada $x'$ é empurrada ladeira acima ao longo de $\nabla_\theta D(G(z))$, ponderada por $\sigma(D(x'))$ — a probabilidade estimada pelo discriminador de que $x'$ seja real. Quando o discriminador rejeita uma amostra com alta confiança ($D(x') \ll 0$), esse peso $\sigma(D(x')) \approx e^{D(x')}$ torna-se exponencialmente pequeno, fazendo o gradiente do gerador *saturar* justamente quando o gerador mais precisa melhorar.

<!--en:49cba533-->
Para evitar essa saturação, :citet:`Goodfellow.Pouget-Abadie.Mirza.ea.2014` treinaram o gerador para maximizar a log-probabilidade de suas amostras serem classificadas como reais, minimizando $-\mathbb{E}_z[\log \sigma(D(G(z)))]$. Como $\tfrac{d}{du} \log \sigma(u) = \sigma(-u)$, seu gradiente é:

<!--en:de8bd813-->
Ambos os objetivos empurram cada amostra na mesma direção $\nabla_\theta D(G(z))$, diferindo apenas no peso escalar por amostra:

<!--en:4baa81b8-->
Como mostrado na :numref:`fig_gan_weights`, o peso *não saturante* $w_{\textrm{ns}}(x')$ aproxima-se de $1$ para amostras rejeitadas com alta confiança ($D(x') \ll 0$), ao passo que $w_{\textrm{sat}}(x')$ decai como $e^{D(x')}$ (uma razão $w_{\textrm{ns}}/w_{\textrm{sat}} = e^{-D(x')}$, ou $20\times$ em $D = -3$ e $148\times$ em $D = -5$).

<!--en:15f976fd-->
![Pesos do gradiente do gerador por amostra em função do logit do discriminador $D(x')$ em escala logarítmica. Para amostras rejeitadas com confiança ($D(x') \ll 0$), o peso saturante $\sigma(D)$ decai exponencialmente, enquanto o peso não saturante $\sigma(-D)$ permanece próximo de 1.](../img/mdl-gan-weights.svg)

<!--en:ef626eac-->
### Divergência Efetiva da Perda Não Saturante

<!--en:4ab44761-->
Qual divergência a perda não saturante do gerador desce quando o discriminador é mantido em sua resposta ótima $D = \lambda = \log(p/q)$? Usando $\log \sigma(-D) - \log \sigma(D) = -D$, podemos decompor o objetivo não saturante como:

<!--en:559927d0-->
Com $D$ fixado em $\lambda$, o primeiro termo à direita tem o mesmo gradiente em relação a $q$ que a divergência KL reversa $D_{\textrm{KL}}(q \,\|\, p) = \mathbb{E}_q[\log(q/p)]$, enquanto o segundo termo é o oposto da perda minimax, cujo gradiente pelo teorema do envelope coincide com o de $2\,\mathrm{JS}(p, q) = D_{\textrm{KL}}(p \,\|\, m) + D_{\textrm{KL}}(q \,\|\, m)$ :cite:`Arjovsky.Bottou.2017` (Exercício :exref:`ex_gan-generator-weight-divergences`). Combinar as integrais usando $\log(q/p) - \log(q/m) = \log(m/p)$ e $p + q = 2m$ fornece:

<!--en:ea30af27-->
Assim, contra um crítico ótimo, o gerador não saturante desce $2\,D_{\textrm{KL}}(m \,\|\, p)$, a *divergência KL reversa suavizada* :cite:`Shannon.Poole.Mariooryad.ea.2020`, que compartilha o único mínimo global $q = p$.

<!--en:a3b6bde0-->
Inspecionar $2\,D_{\textrm{KL}}(m \,\|\, p)$ revela uma assimetria na forma como os erros são penalizados:

<!--en:97db6d1f-->
- Onde $q(x) > 0$, mas $p(x) = 0$ (amostras espúrias fora do suporte dos dados), temos $m(x) > 0 = p(x)$ e $D_{\textrm{KL}}(m \,\|\, p) = \infty$, penalizando severamente amostras pouco realistas.

<!--en:e6359f52-->
- Onde $p(x) > 0$, mas $q(x) = 0$ (modas descartadas dos dados), temos $m(x) = p(x)/2$ e o integrando contribui apenas com $p(x) \log \tfrac12$, uma pequena penalidade finita.

<!--en:949b2087-->
### Perda de Modas

<!--en:4f425e59-->
Quando um gerador cobre apenas um subconjunto das modas de uma distribuição multimodal $p$, dizemos que ele apresenta *perda de modas* (ou *colapso de modas*). Suponha que $p$ seja uma mistura igualitária de duas modas disjuntas e que $q$ reproduza uma moda perfeitamente, omitindo a outra. Na moda coberta, vale $p = q/2$, logo $D_{\textrm{KL}}(q \,\|\, p) = \log 2 \approx 0.69$ nats, $\mathrm{JS}(p, q) \approx 0.22$ nats e $2\,D_{\textrm{KL}}(m \,\|\, p) \approx 0.26$ nats. Descartar metade da distribuição dos dados custa apenas cerca de um quarto de nat. Em contraste, a máxima verossimilhança minimiza a divergência KL direta $D_{\textrm{KL}}(p \,\|\, q)$, que é infinita sempre que qualquer parte de $p$ recebe densidade nula.

<!--en:4e5f79e7-->
Pior ainda: na resposta ótima do discriminador $D^\star(x) = \log(p(x)/q(x)) = -\log 2$ sobre a moda coberta, $D^\star$ é constante em todo o suporte de $q$, de modo que $\nabla_\theta D^\star(G(z)) = 0$: o gradiente local na moda coberta se anula e não fornece nenhum sinal apontando para a moda ausente. Mesmo com um discriminador imperfeito que atribua, digamos, $D = 3$ às amostras geradas na moda coberta e $D = 5$ às amostras reais na moda descoberta, cada amostra gerada é ponderada apenas contra o limiar fixo zero por meio de $\sigma(-3) \approx 0.05$, e as pontuações mais altas na moda real descoberta nunca entram na atualização do gerador. A :numref:`sec_gan_relativistic` examina se comparar diretamente as pontuações geradas com as pontuações reais ajuda a tratar esse problema.

<!--en:4fcf3ab3-->
## Verificando a Teoria em uma Gaussiana 2D

<!--en:708f0735-->
Para testar quantitativamente as previsões teóricas, treinamos primeiro um gerador linear em dados gaussianos 2D, nos quais $p$, $q$, $\lambda(x) = \log(p(x)/q(x))$ e $D_{\textrm{KL}}(q \,\|\, p)$ podem todos ser calculados em forma fechada.

<!--en:757ab12d-->
### Regras de Atualização Alternada

<!--en:0778f2d6-->
Definimos `update_D`, `update_G` e o laço de treinamento alternado `train_gan` uma única vez e os salvamos em `d2l` para reutilização ao longo do capítulo. Primeiro, `update_D` executa um passo do discriminador maximizando a :eqref:`eq_gan_V` (minimizando a entropia cruzada binária com rótulo $1$ para amostras reais e $0$ para amostras geradas desconectadas do grafo). Dividir a soma da perda pelo tamanho do lote estima $-V(D)$, que vale $2\log 2 \approx 1.386$ quando $D = 0$.

<!--en:b347e687-->
Em seguida, `update_G` executa um passo do gerador minimizando a perda não saturante $-\mathbb{E}[\log \sigma(D(G(z)))]$, implementada como entropia cruzada binária sobre as pontuações recalculadas do discriminador `net_D(net_G(Z))` com rótulo-alvo $1$, que vale $\log 2 \approx 0.693$ por amostra quando $D = 0$:

<!--en:5ae9e468-->
`train_gan` alterna `update_D` e `step_G` ao longo dos minilotes usando o Adam com $\beta_1 = 0.5$ :cite:`Radford.Metz.Chintala.2015` para que o momento se adapte rapidamente ao objetivo em mudança. Ele também aceita um callback opcional por época `on_epoch` e uma média móvel exponencial `ema`.

<!--en:78d37663-->
### Um Gerador Linear com Densidades Conhecidas

<!--en:a6b25145-->
Geramos 1000 pontos de treinamento a partir de $x = z A + b$ com $z \sim \mathcal{N}(0, I_2)$, de modo que a distribuição verdadeira dos dados seja a gaussiana elíptica inclinada $p = \mathcal{N}(b, A^\top A)$.

<!--en:14dd4b78-->
O gerador é uma única camada linear $G(z) = z A_q + \mu_q$, que induz a distribuição gaussiana $q = \mathcal{N}(\mu_q, A_q^\top A_q)$. Como o logaritmo da razão de densidades entre duas gaussianas com covariâncias distintas é quadrático, o discriminador usa um MLP de 3 camadas com duas camadas ocultas de 16 unidades leaky ReLU (inclinação negativa $0.2$; o Exercício :exref:`ex_gan-dead-critic` examina o que acontece quando ativações saturantes $\tanh$ são usadas no lugar).

<!--en:fa01cc25-->
Treinamos por 20 épocas com tamanho de lote 8, definindo `lr_D=0.05` e `lr_G=0.005` para que o discriminador acompanhe sua resposta ótima conforme o gerador se move.

<!--en:de4dea45-->
Traçamos agora as perdas por época do crítico e do gerador em `history` em comparação com seus valores teóricos de equilíbrio ($2\log 2$ e $\log 2$), ao lado de um gráfico de dispersão das amostras reais (`data`) e geradas (`fake`):

<!--en:28609d7f-->
Em até 10 épocas, a perda do discriminador sobe até o valor de equilíbrio $2\log 2$, a perda do gerador estabiliza-se em $\log 2$ e a nuvem de pontos gerada reproduz a elipse-alvo.

<!--en:928e95f5-->
### Quantificando o Ajuste em Nats

<!--en:246ab2e4-->
Como $G(z) = z A_q + \mu_q$ define uma gaussiana $q = \mathcal{N}(\mu_q, \Sigma_q)$ com $\Sigma_q = A_q^\top A_q$, podemos avaliar a divergência KL exata $D_{\textrm{KL}}(q \,\|\, p)$ em $d_x$ dimensões :cite:`Kullback.1959`:

<!--en:8252d890-->
Sem jamais avaliar a densidade de $q$, o treinamento adversário reduz $D_{\textrm{KL}}(q \,\|\, p)$ de $\sim 8$ nats na inicialização (dominados pela baixa entropia dos pesos iniciais $\mathcal{N}(0, 0.02^2)$) para poucos centésimos de nat.

<!--en:0cc2fdf4-->
### Verificando o Logaritmo Aprendido da Razão de Densidades

<!--en:21d3aa49-->
Para testar se um discriminador treinado recupera com precisão $\lambda(x) = \log(p(x)/q(x))$ (:eqref:`eq_gan_dstar`), fixamos um gerador $q$ com $A_q = [[1, 2], [-0.5, 0.5]]$ e $\mu_q = (1.5, 1.5)$ ($D_{\textrm{KL}}(q \,\|\, p) \approx 3.4$ nats) e treinamos um novo discriminador contra esse $q$ congelado por 2000 passos.

<!--en:245493a6-->
Avaliamos tanto o logit do discriminador $D(x)$ quanto o logaritmo exato da razão de densidades $\lambda(x)$ em 200 pontos reais e 200 pontos gerados, relatando sua correlação e a variância explicada $R^2$.

<!--en:7e9cb07c-->
Traçar os logits do crítico `D_out` em função do logaritmo exato da razão de densidades `lam` nos 200 pontos reais e 200 gerados permite visualizar quão de perto $D(x)$ acompanha a reta identidade $D = \lambda$:

<!--en:d973174d-->
Os logits aprendidos acompanham de perto o verdadeiro logaritmo da razão de densidades ($\text{correlation} \approx 0.98$, $R^2 > 0.90$). Desvios aparecem apenas em valores negativos extremos de $\lambda$ (amostras geradas nas quais $p(x) \approx 0$): a rede leaky-ReLU linear por partes extrapola de forma linear, e não quadrática, nas caudas; além disso, como $\tfrac{d}{dD}[-\log \sigma(-D)] = \sigma(D) \ll 1$ quando $D \ll 0$, a perda logarítmica exerce quase nenhum gradiente para inclinar ainda mais o discriminador depois que ele já está confiante.

<!--en:80930c98-->
### Perda Saturante versus Não Saturante do Gerador

<!--en:e0e9eefc-->
Para comparar os pesos saturante e não saturante (:eqref:`eq_gan_weights`) quando o gerador parte longe dos dados, deslocamos o viés inicial do gerador em $(-6, 6)$ ($\sim 8$ unidades da média dos dados, $D_{\textrm{KL}}(q \,\|\, p) \approx 345$ nats) e comparamos `update_G` com `update_G_saturating`, que minimiza $\mathbb{E}_z[\log \sigma(-D(G(z)))]$ diretamente.

<!--en:af2089e1-->
Executamos três sementes para cada objetivo do gerador a partir de inicializações e minilotes idênticos (`lr_G=0.01`, `lr_D=0.05`).

<!--en:1a31487c-->
Para entender por que as divergências KL finais diferem de modo tão marcante, traçamos as nuvens de pontos geradas `snaps` nas épocas 5 e 20 para cada objetivo ao lado das trajetórias da perda do crítico:

<!--en:f7516e01-->
Nas duas primeiras épocas, ambos os discriminadores separam com facilidade os pontos gerados distantes dos dados reais, levando a perda do discriminador para perto de zero e $D(x') \ll 0$. Como $w_{\textrm{sat}}(x') = \sigma(D(x')) \approx 0$, o gerador saturante estagna por completo (ainda a $335\text{--}340$ nats dos dados após 20 épocas). Em contraste, o peso não saturante $w_{\textrm{ns}}(x') = \sigma(-D(x')) \approx 1$ preserva o gradiente espacial do discriminador $\nabla_\theta D(G(z))$, puxando o gerador para a distribuição dos dados em 20 épocas ($D_{\textrm{KL}}(q \,\|\, p)$ de poucos centésimos de nat). Observe que $w_{\textrm{ns}}$ apenas reescalona $\nabla_\theta D$; ele depende de o discriminador leaky-ReLU manter inclinação espacial não nula em $x'$.

<!--en:712bdfff-->
## Treinando uma GAN MLP no Fashion-MNIST

<!--en:7979783e-->
Em imagens, nem $p(x)$ nem $q(x)$ são conhecidas em forma fechada, de modo que precisamos monitorar a qualidade das amostras e as perdas de treinamento. Como primeiro experimento com imagens, treinamos dois MLPs leaky-ReLU nas 60 000 imagens em tons de cinza de $28 \times 28$ do Fashion-MNIST (:numref:`sec_fashion_mnist`), reescalonadas para $[-1, 1]$. O gerador mapeia um vetor latente de 100 dimensões através de camadas ocultas de 256 e 512 unidades em 784 pixels com ativação de saída $\tanh$; o discriminador mapeia 784 pixels através de 512 e 256 unidades em um único logit. Salvamos a função auxiliar `make_mlp` para construir MLPs simples nas seções posteriores.

<!--en:e2039d20-->
Usando `make_mlp`, reescalonamos as 60 000 imagens de treinamento do Fashion-MNIST em vetores de $784$ dimensões em $[-1, 1]$, construímos o carregador de minilotes `image_iter` e instanciamos o gerador `net_G_img` (terminando com `tanh`) e o discriminador `net_D_img`:

<!--en:e8df3c9c-->
Treinamos ambas as redes com taxa de aprendizado $2 \times 10^{-4}$ e tamanho de lote 64 por 20 épocas ($\sim 18{,}750$ passos).

<!--en:72ab68e3-->
Após o treinamento, sorteamos 30 vetores latentes de $\mathcal{N}(0, I_{100})$, passamo-los por `net_G_img` e remodelamos as saídas em imagens $28 \times 28$ para inspecionar as peças de vestuário geradas:

<!--en:d45ca2da-->
Traçamos também as perdas por época do crítico e do gerador em `history_img` em comparação com os níveis de referência $2\log 2$ e $\log 2$:

<!--en:0132f524-->
As imagens geradas capturam silhuetas reconhecíveis de peças de vestuário (camisas, calças, calçados, bolsas), embora com ruído granulado de pixels, pois um MLP carece do viés indutivo espacial das convoluções. Observe que, mesmo após 20 épocas, a perda do discriminador ($\sim 1.05$) permanece abaixo de seu valor de equilíbrio $2\log 2 \approx 1.39$ e a perda do gerador ($\sim 1.4$) permanece acima de $\log 2 \approx 0.69$. Ao contrário do caso gaussiano 2D, curvas de perda isoladas em imagens não permitem distinguir geração imperfeita de sobreajuste do discriminador (Exercício :exref:`ex_gan-finite-sample-critic`) nem revelar se todas as categorias de vestuário são cobertas igualmente (Exercício :exref:`ex_gan-class-coverage`).

<!--en:30ac03ff-->
## Resumo

<!--en:89a0adac-->
Uma rede adversária generativa treina um gerador implícito $x' = G(z)$ sem verossimilhança explícita combinando-o com um discriminador (ou crítico) $D$ que separa dados reais $x \sim p$ de amostras geradas $x' \sim q$. Sob perda logarítmica binária, o logit do discriminador ótimo recupera o logaritmo da razão de densidades $D^\star(x) = \lambda(x) = \log(p(x)/q(x))$, e a função valor ótima se reduz a $\max_D V(D) = 2\,\mathrm{JS}(p, q) - 2\log 2$, em que $\mathrm{JS}(p, q) = I(x; y) \in [0, \log 2]$ é a informação mútua entre uma amostra de $m = (p + q)/2$ e seu rótulo de origem. Quando amostras geradas são rejeitadas com confiança ($D(x') \ll 0$), o peso literal minimax do gerador $w_{\textrm{sat}}(x') = \sigma(D(x'))$ anula-se exponencialmente, ao passo que a perda não saturante do gerador $-\mathbb{E}[\log \sigma(D(G(z)))]$ mantém peso próximo da unidade $w_{\textrm{ns}}(x') = \sigma(-D(x')) \approx 1$. Contra um discriminador ótimo, a perda não saturante desce $2\,D_{\textrm{KL}}(m \,\|\, p)$, que penaliza severamente amostras fora do suporte enquanto atribui apenas uma penalidade limitada às modas descartadas.

<!--en:2294243a-->
## Exercícios

<!--en:a8f99211-->
1. **Excesso de perda e a constante aditiva.** Seja $\eta = p / (p + q)$ e seja $D_{\textrm{b}}(a \,\|\, u)$ a divergência KL entre distribuições de Bernoulli de parâmetros $a$ e $u$.
    1. Mostre que todo crítico satisfaz $V(D^\star) - V(D) = 2\, \mathbb{E}_{m}\big[D_{\textrm{b}}(\eta \,\|\, \sigma(D))\big]$, de modo que $D^\star$ é o único maximizador da :eqref:`eq_gan_V` a menos de conjuntos de medida nula sob $m$.
    1. Conclua que $V(D^\star + b) < V(D^\star)$ para toda constante $b \neq 0$.
    1. Expanda até segunda ordem em $b$ para mostrar que

       $$V(D^\star + b) - V(D^\star) = -\frac{b^2}{2} \int \frac{p q}{p + q}\, dx + O(b^3),$$

       com coeficiente em $[0, \tfrac12]$. Quando $p$ e $q$ são quase disjuntas, com que precisão amostras finitas determinam a constante aditiva de $D$?
   :exlabel:`ex_gan-log-loss-game-identifies`

<!--en:df5e90a9-->
1. **Suportes de medida nula.**
    1. Um gerador $G(z) = z v + \mu_q$ com latente 1D $z \in \mathbb{R}$ posiciona suas amostras sobre uma reta em $\mathbb{R}^2$. Mostre que $\mathrm{JS}(p, q) = \log 2$ contra a distribuição gaussiana 2D dos dados $p = \mathcal{N}(\mu_p, A^\top A)$ para quaisquer $v$ e $\mu_q$.
    1. Mostre que $\mathrm{JS}(\hat p, q) = \log 2$ para a distribuição empírica $\hat p$ dos 1000 pontos de treinamento e para toda densidade contínua $q$ (incluindo $q = p$).
    1. Para um crítico $\kappa$-Lipschitz $D$, use a dualidade de Kantorovich–Rubinstein (:numref:`sec_mdl-optimal-transport`) para mostrar que substituir $p$ por $\hat p$ na :eqref:`eq_gan_V` altera $V(D)$ em no máximo $\kappa\, W_1(\hat p, p)$. Por que restringir a constante de Lipschitz torna informativo o treinamento sobre amostras empíricas?
   :exlabel:`ex_gan-measure-zero-supports`

<!--en:39a88df8-->
1. [code] **Ativações saturantes no crítico.** ● Substitua as ativações leaky-ReLU em `make_nets` por unidades $\tanh$ e larguras ocultas de 5 e 3.
    1. Reexecute o braço não saturante da :numref:`subsec_gan_saturation` em cinco sementes e registre a $D_{\textrm{KL}}(q \,\|\, p)$ final e a perda do crítico.
    1. Em uma execução estagnada, inspecione as ativações ocultas e $\|\nabla_x D(x)\|$ nas amostras reais e geradas. Por que a saturação das unidades ocultas do crítico impede a recuperação pela perda não saturante do gerador?
    1. Tanto um gerador convergido ($q = p$) quanto um crítico constante ($D(x) = 0$) produzem perda do crítico igual a $2\log 2$. Qual diagnóstico desta seção distingue os dois casos?
   :exlabel:`ex_gan-dead-critic`

<!--en:3a3e1670-->
1. [code] **Cobertura de classes do gerador no Fashion-MNIST.** ●
    1. Treine a LeNet (:numref:`sec_lenet`) no Fashion-MNIST, classifique 1000 amostras de `net_G_img` e compare o histograma de classes previstas com a distribuição uniforme dos dados.
    1. Repita para geradores treinados por 5 e por 40 épocas. Treinar por mais tempo torna a distribuição de classes mais uniforme?
    1. Como a classificação forçada em 10 classes enviesa o histograma quando algumas imagens geradas são borradas ou ambíguas? Relacione suas conclusões à perda de modas (:numref:`subsec_gan_mode_dropping`).
   :exlabel:`ex_gan-class-coverage`

<!--en:ebbd189e-->
1. **Pesos do gerador e suas divergências.** ●● Uma perda do gerador $\mathbb{E}_z[g(D(G(z)))]$ com crítico fixo $D$ tem gradiente $-\mathbb{E}_z[w(D)\, \nabla_\theta D(G(z))]$, em que $w = -g'$. Suponha que $D$ seja mantido no logaritmo ótimo da razão de densidades $\lambda = \log(p / q_{\theta_0})$ para o gerador atual $q_{\theta_0}$, e escreva $\rho = e^D = p / q_{\theta_0}$.
    1. Usando $\int \nabla_\theta q_\theta = 0$, mostre que a perda não ponderada $\mathbb{E}_z[-D(G(z))]$ ($w = 1$) tem gradiente $\nabla_\theta D_{\textrm{KL}}(q_\theta \,\|\, p)$ em $\theta = \theta_0$.
    1. Para a $f$-divergência $D_f(p \,\|\, q_\theta) = \mathbb{E}_{q_\theta}[f(p/q_\theta)]$ (:numref:`sec_mdl-f-divergences`), mostre que $\nabla_\theta D_f\big|_{\theta_0} = -\mathbb{E}_z\big[\rho^2 f''(\rho)\, \nabla_\theta D(G(z))\big]$, de modo que uma função peso $w$ corresponde à $f$-divergência que satisfaz $\rho^2 f''(\rho) = w(\log \rho)$.
    1. Identifique as divergências correspondentes a $w_{\textrm{sat}}$, $w = 1$, $w(t) = e^t$ :cite:`Goodfellow.2016` e $w_{\textrm{ns}}$ (Teorema 2.5 de :citet:`Arjovsky.Bottou.2017`).
    1. Use a :eqref:`eq_gan_ns_divergence` para calcular $2\,D_{\textrm{KL}}(m \,\|\, p)$ quando $p$ possui $K$ modas disjuntas iguais e $q$ cobre apenas uma delas, comparando seu crescimento em $K$ com $D_{\textrm{KL}}(q \,\|\, p) = \log K$.

   *Adaptado do curso [CS236: Deep Generative Models](https://cs236.stanford.edu), de Stefano Ermon e Aditya Grover.*
   :exlabel:`ex_gan-generator-weight-divergences`

<!--en:cf73283c-->
1. [extended] **Amostras finitas e capacidade do crítico.** ●● Quando o tamanho amostral excede o número de parâmetros do crítico por um fator de $\tilde O(1/\epsilon^2)$, o valor empírico do crítico concentra-se a menos de $\epsilon$ de seu valor populacional :cite:`Arora.Ge.Liang.ea.2017`. Fixe o gerador na verdadeira distribuição dos dados ($G(z) = z A + \mu_p$, de modo que $q = p$).
    1. Treine críticos de 2 camadas ocultas com larguras 4, 16, 128 e 1024 sobre $n \in \{100, 1000, 10000\}$ pontos fixos de treinamento sorteados de $p$ (Adam a $10^{-3}$, 4000 passos com tamanho de lote 256). Trace a lacuna de generalização entre a perda de treinamento e a perda populacional em novos sorteios em função da contagem de parâmetros.
    1. O crítico do Fashion-MNIST na :numref:`subsec_gan_fashion_mnist` tem $\sim 530{,}000$ parâmetros e é treinado em 60 000 imagens. Projete e execute um teste usando o conjunto de teste do Fashion-MNIST para verificar se sua perda abaixo de $2\log 2$ reflete memorização do conjunto de treinamento ou discrepância genuína entre $p$ e $q$.
   :exlabel:`ex_gan-finite-sample-critic`

<!--en:e52af3d9-->
[Discussões](https://d2l.discourse.group/t/36808)

<!--en:a05054a7-->
Redes Adversárias Generativas: Jogo Minimax de Dois Jogadores<br>**geradores implícitos · crítico de perda logarítmica binária · logaritmo ótimo da razão de densidades · saturação de Jensen–Shannon · perda não saturante e perda de modas**

<!--en:56791630-->
::: {.slide title="Geradores Implícitos e Por Que a Verossimilhança Engana"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:f664bbb6-->
A estimação por máxima verossimilhança exige avaliar $\log q_\theta(x)$ em cada observação de treinamento, ao passo que um **gerador implícito** define uma distribuição diretamente por meio de um programa de amostragem $x' = G_\theta(z)$ com $z \sim \mathcal{N}(0, I_{d_z})$:

<!--en:84b5fc0e-->
- **Suporte singular ($d_z \ll d_x$):** mapear $d_z = 100$ variáveis gaussianas em $d_x = 784$ pixels do Fashion-MNIST concentra $q_\theta$ em uma variedade de $100$ dimensões sem densidade em $\mathbb{R}^{784}$ (e sem determinante jacobiano tratável).

<!--en:6a399338-->
- **Alta verossimilhança $\neq$ amostras realistas (Theis et al., 2016):** a mistura $\tilde{p}(x) = 0.01\,p_{\textrm{data}}(x) + 0.99\,p_{\textrm{noise}}(x)$ satisfaz $\log \tilde{p}(x) \ge \log p_{\textrm{data}}(x) - \log 100$, ficando a no máximo **$4.6$ nats** da distribuição verdadeira enquanto emite **$99\%$ de ruído**.

<!--en:33c6ce76-->
::: {.slide title="Comparação de Duas Amostras via um Classificador Binário"}

<!--en:e6b8ea39-->
[A Arquitetura Minimax]{.kicker}

<!--en:6b3b477e-->
Assim como um classificador de domínio detecta mudança de covariáveis entre entradas de treinamento e de teste, uma GAN treina um **discriminador (crítico)** binário $D: \mathcal{X} \to \mathbb{R}$ para separar dados reais de amostras geradas:

<!--en:f8be1a3c-->
- **Protocolo de mistura balanceada:** sorteie um rótulo de origem $y \sim \textrm{Bernoulli}(\frac{1}{2})$. Se $y = 1$, amostre $x \sim p$ (dados reais); se $y = 0$, amostre $x' = G(z) \sim q$ (gerador). As amostras combinadas seguem $m(x) = \frac{1}{2}(p(x) + q(x))$.

<!--en:ea56a1c0-->
- **Logit de realismo $D(x)$:** aplicar a sigmoide logística $\sigma(t) = 1/(1 + e^{-t})$ mapeia a pontuação irrestrita do crítico $D(x)$ em uma estimativa da probabilidade a posteriori $P(y = 1 \mid x)$.

<!--en:ab0ade6a-->
- **Atualizações alternadas:** $D$ atualiza seus pesos para classificar minilotes reais vs. falsos; $G$ atualiza seus pesos usando gradientes retropropagados através de $D$.

<!--en:63b372d5-->
::: {.slide title="O Objetivo Minimax de Perda Logarítmica Binária"}

<!--en:9f50dd3b-->
[Formulação]{.kicker}

<!--en:38aec3d9-->
- **Discriminador ($\max_D V(D)$):** empurra $D(x) > 0$ nos dados reais $x \sim p$ e $D(x') < 0$ nas amostras geradas $x' \sim q$.

<!--en:0a9d0b37-->
- **Gerador ($\min_G \max_D V(D)$):** move $x' = G(z)$ ladeira acima ao longo de $D$ para tornar os sorteios gerados indistinguíveis dos dados reais.

<!--en:d291b823-->
- **Baseline de palpite aleatório ($D = 0$):** prevê $\sigma(0) = \frac{1}{2}$ em toda parte, resultando em $V(0) = -2\log 2 \approx -1.386$.

<!--en:1b547b6c-->
::: {.slide title="Deduzindo o Crítico Ótimo: Logaritmo da Razão de Densidades"}

<!--en:aa142bcf-->
[Otimalidade Pontual]{.kicker}

<!--en:79a7bbe8-->
- **Desacoplamento pontual:** definindo $u = \sigma(D(x)) \in (0, 1)$, maximizar $p(x)\log u + q(x)\log(1 - u)$ produz $\frac{p(x)}{u} = \frac{q(x)}{1 - u}$.

<!--en:4108d7a4-->
- **Logaritmo exato da razão de densidades:** inverter a sigmoide logística recupera $D^\star(x) = \log(p(x)/q(x)) = \lambda(x)$.

<!--en:3b68fbc6-->
- **Limiar zero fixado:** $D^\star(x) > 0 \iff p(x) > q(x)$, e $D^\star(x) = 0$ em toda parte se e somente se $q = p$.

<!--en:f4d569e0-->
::: {.slide title="Exemplo Resolvido: Crítico Ótimo para Duas Gaussianas"}

<!--en:310792c1-->
[Intuição Analítica]{.kicker}

<!--en:5ed205f8-->
- **Deslocamento com variâncias iguais ($p = \mathcal{N}(0, 1)$, $q = \mathcal{N}(\mu, 1)$):** os termos quadráticos $x^2/2$ se cancelam, deixando um crítico **afim** que troca de sinal no ponto médio $x = \mu/2$.

<!--en:21d18887-->
- **Covariâncias distintas ($\Sigma_p \neq \Sigma_q$):** o logaritmo da razão de densidades retém o termo quadrático $-\frac{1}{2}x^\top(\Sigma_p^{-1} - \Sigma_q^{-1})x$, exigindo uma rede neural **não linear** (p. ex., MLP leaky-ReLU).

<!--en:002f7b06-->
::: {.slide title="Valor Minimax e a Divergência de Jensen–Shannon"}

<!--en:dc61838f-->
[Objetivo Populacional]{.kicker}

<!--en:42b3708c-->
- **Substituindo $\sigma(D^\star) = \frac{p}{2m}$:** com a mistura $m = \frac{1}{2}(p + q)$, a função valor ótima reduz-se à **divergência de Jensen–Shannon** $\mathrm{JS}(p, q)$.

<!--en:d9e766ad-->
- **Único equilíbrio global ($q = p$):** como $\mathrm{JS}(p, q) \ge 0$ com igualdade se e somente se $q = p$, minimizar $\max_D V(D)$ recupera de forma única $q = p$ no valor $-2\log 2$.

<!--en:4a441158-->
::: {.slide title="Visão da Teoria da Informação e Saturação da JS"}

<!--en:203f9717-->
[Risco de Suportes Disjuntos]{.kicker}

<!--en:6151a0e5-->
- **Identidade de informação mútua:** $\mathrm{JS}(p, q)$ é igual à informação mútua $I(x; y)$ entre um sorteio $x \sim m$ e seu rótulo binário de origem $y \in \{0, 1\}$.

<!--en:dde14054-->
- **Por que $\mathrm{JS}$ satura em altas dimensões:** quando $p$ e $q$ se concentram em variedades disjuntas de baixa dimensão, toda amostra revela seu rótulo $y$ com certeza, congelando $\mathrm{JS}(p, q) = \log 2 \approx 0.6931$ nats com inclinação nula.

<!--en:9d7abb0f-->
::: {.slide title="Gradientes Saturantes vs. Não Saturantes do Gerador"}

<!--en:e20a71f9-->
[Reescalonamento do Gradiente]{.kicker}

<!--en:2a48655e-->
Na prática, o gerador dá um passo de gradiente contra um crítico fixo $D$. Ambas as perdas do gerador empurram cada amostra $x' = G_\theta(z)$ na mesma direção espacial $\nabla_\theta D(G_\theta(z))$, diferindo apenas no peso escalar:

<!--en:35cfc4ae-->
- **Perda minimax saturante** ($\min_\theta \mathbb{E}_z[\log \sigma(-D(x'))]$):
  $$\nabla_\theta \mathcal{L}_{\textrm{sat}} = -\mathbb{E}_z\Big[\underbrace{\sigma(D(x'))}_{w_{\textrm{sat}}(x')}\,\nabla_\theta D(G_\theta(z))\Big]$$
  Quando $D$ rejeita $x'$ ($D(x') \ll 0$), $w_{\textrm{sat}}(x') \approx e^{D(x')} \to 0$.

<!--en:b99296f0-->
- **Perda não saturante** ($\min_\theta -\mathbb{E}_z[\log \sigma(D(x'))]$):
  $$\nabla_\theta \mathcal{L}_{\textrm{ns}} = -\mathbb{E}_z\Big[\underbrace{\sigma(-D(x'))}_{w_{\textrm{ns}}(x')}\,\nabla_\theta D(G_\theta(z))\Big]$$
  Para amostras rejeitadas, $w_{\textrm{ns}}(x') \to 1$ ($w_{\textrm{ns}}/w_{\textrm{sat}} = e^{-D(x')}$, dando $20\times$ mais peso em $D = -3$ e $148\times$ em $D = -5$).

<!--en:daae955c-->
::: {.slide title="Divergência Efetiva da Perda Não Saturante"}

<!--en:e6be057a-->
[KL Reversa Suavizada]{.kicker}

<!--en:76ab0b59-->
- **Identidade pelo teorema do envelope:** usando $-\log\sigma(D) = -D - \log\sigma(-D)$ em $D = \lambda = \log(p/q)$, a perda não saturante do gerador desce a **KL reversa suavizada** $2\,D_{\textrm{KL}}(m \,\|\, p)$.

<!--en:552f0a4f-->
- **Penalidade assimétrica:** amostras espúrias ($q > 0$ onde $p = 0$) incorrem em custo **infinito** ($m\log(m/0) = \infty$), ao passo que modas descartadas dos dados ($q = 0$ onde $p > 0$) contribuem apenas com um integrando finito $\tfrac{p}{2}\log\tfrac{1}{2}$, de modo que descartar uma de duas modas custa apenas $\approx 0.26$ nats.

<!--en:8af4142d-->
::: {.slide title="Perda de Modas: Por Que Perder Metade dos Dados Custa Pouco"}

<!--en:596f0a96-->
[Análise de Modo de Falha]{.kicker}

<!--en:9fb666c0-->
- **Descartar 1 de 2 modas iguais ($q = 2p$ na moda 1, $q = 0$ na moda 2):**
  - A máxima verossimilhança $D_{\textrm{KL}}(p \,\|\, q) = \infty$ proíbe estritamente descartar uma moda.
  - A GAN não saturante cobra apenas $2\,D_{\textrm{KL}}(m \,\|\, p) \approx 0.262$ nats (e $\mathrm{JS} \approx 0.216$ nats) para descartar metade do conjunto de dados.

<!--en:597c5f0a-->
- **Gradiente restaurador local nulo:** na moda coberta, $D^\star(x) = \log(p/2p) = -\log 2$ é constante em todo $\operatorname{supp}(q)$, logo $\nabla_x D^\star(G(z)) = \mathbf{0}$ não exerce nenhuma atração em direção à moda ausente.

<!--en:7144e1dc-->
::: {.slide title="Implementando os Passos Alternados do Crítico e do Gerador" layout="tight"}

<!--en:873e9ee9-->
[Implementação no Framework]{.kicker}

<!--en:fc334844-->
`update_D` desconecta as amostras geradas para que nenhum gradiente flua para `net_G`, enquanto `update_G` recalcula as pontuações do crítico após o meio-passo de `net_D` e minimiza a entropia cruzada não saturante com rótulo-alvo $1$:

<!--en:5b36c026-->
::: {.slide title="Implementando os Passos Alternados do Crítico e do Gerador (cont.)" layout="tight"}

<!--en:873e9ee9-2-->
[Implementação no Framework]{.kicker}

<!--en:2b503990-->
::: {.slide title="O Laço de Treinamento Alternado da GAN" only="pytorch"}

<!--en:d7e2024d-->
[Infraestrutura de Treinamento]{.kicker}

<!--en:f84e15b8-->
`train_gan` alterna `update_D` e `step_G` ao longo dos minilotes usando o Adam com momentum reduzido $\beta_1 = 0.5$ (Radford et al., 2015) para que as estimativas de primeiro momento se adaptem rapidamente ao oponente em mudança:

<!--en:3d9ecd5c-->
::: {.slide title="O Laço de Treinamento Alternado da GAN (cont.)" only="pytorch"}

<!--en:d7e2024d-2-->
[Infraestrutura de Treinamento]{.kicker}

<!--en:c0087243-->
Cada minilote sorteia novos vetores latentes, dá um passo do crítico e um passo do gerador, e acumula as perdas no dispositivo:

<!--en:6908984b-->
::: {.slide title="O Laço de Treinamento Alternado da GAN" only="jax"}

<!--en:d7e2024d-3-->
[Infraestrutura de Treinamento]{.kicker}

<!--en:f84e15b8-2-->
`train_gan` alterna `update_D` e `step_G` ao longo dos minilotes usando o Adam com momentum reduzido $\beta_1 = 0.5$ (Radford et al., 2015) para que as estimativas de primeiro momento se adaptem rapidamente ao oponente em mudança:

<!--en:9a58562a-->
::: {.slide title="O Laço de Treinamento Alternado da GAN (cont.)" only="jax"}

<!--en:d7e2024d-4-->
[Infraestrutura de Treinamento]{.kicker}

<!--en:c0087243-2-->
Cada minilote sorteia novos vetores latentes, dá um passo do crítico e um passo do gerador, e acumula as perdas no dispositivo:

<!--en:39216bea-->
::: {.slide title="Benchmark 1: Gerador Linear em uma Gaussiana 2D Inclinada"}

<!--en:e3a422f9-->
[Verificação em Forma Fechada]{.kicker}

<!--en:1baf7ead-->
Para testar quantitativamente as previsões teóricas, geram-se $1{,}000$ pontos a partir de $x = zA + b$ ($z \sim \mathcal{N}(0, I_2)$), de modo que $p = \mathcal{N}(b, A^\top A)$, e treina-se uma única camada linear $G(z) = zA_q + \mu_q$:

<!--en:4ab4f9f3-->
- **Gaussiana $q$ exata em forma fechada:** como $G$ é linear, $q = \mathcal{N}(\mu_q, A_q^\top A_q)$ possui média e covariância exatas em todo passo de treinamento — embora o treinamento nunca avalie $q(x)$.

<!--en:7761c022-->
- **Necessidade de crítico não linear:** como $\Sigma_p \neq \Sigma_q$, o verdadeiro logaritmo da razão de densidades $\lambda(x) = \log(p(x)/q(x))$ é quadrático em $x$, exigindo um crítico MLP leaky-ReLU de 3 camadas ($2 \to 16 \to 16 \to 1$, inclinação $0.2$).

<!--en:0627d10f-->
::: {.slide title="Convergência ao Equilíbrio na Gaussiana 2D"}

<!--en:63718f6d-->
[Verificação Empírica]{.kicker}

<!--en:0246a421-->
Treinar por $20$ épocas com tamanho de lote $8$ (`lr_D = 0.05`, `lr_G = 0.005` para que o crítico acompanhe sua melhor resposta) leva ambas as perdas aos seus valores teóricos de equilíbrio em até $10$ épocas:

<!--en:515b310e-->
- **Níveis de perda em equilíbrio:** a perda do crítico $-V(D)$ sobe até $2\log 2 \approx 1.386$ (palpite aleatório), e a perda do gerador estabiliza-se em $\log 2 \approx 0.693$.

<!--en:555f43b4-->
- **Ajuste exato em nats:** avaliar a divergência KL gaussiana multivariada em forma fechada confirma que $D_{\textrm{KL}}(q \,\|\, p)$ cai de $7.5\text{--}7.9$ nats na inicialização para $0.02\text{--}0.06$ nats:

<!--en:e982d74e-->
::: {.slide title="O Crítico Treinado Recupera log(p/q)?"}

<!--en:94749d80-->
[Verificando a Razão de Densidades]{.kicker}

<!--en:e9aef6fa-->
Congelar um gerador perturbado $q$ ($D_{\textrm{KL}}(q \,\|\, p) \approx 3.4$ nats) e treinar um novo crítico leaky-ReLU contra ele por $2{,}000$ passos testa se $D(x)$ recupera o logaritmo analítico da razão de densidades $\lambda(x) = \log(p(x)/q(x))$:

<!--en:cb51a299-->
- **Alta acurácia onde as amostras se sobrepõem:** em $200$ pontos reais e $200$ pontos gerados, $D(x)$ acompanha $\lambda(x)$ com correlação $\approx 0.98$ e variância explicada $R^2 > 0.90$:

<!--en:a05c970d-->
- **Por que as caudas negativas extremas se achatam ($\lambda \ll 0$):** a rede leaky-ReLU linear por partes extrapola linearmente, e não quadraticamente, nas caudas; além disso, quando $D(x') \ll 0$, o gradiente da perda logarítmica do crítico $\sigma(D(x')) \approx e^{D(x')}$ se anula.

<!--en:4a7f9131-->
::: {.slide title="Perda Saturante vs. Não Saturante a Partir de um Início Distante"}

<!--en:337d8cee-->
[Ablação Controlada]{.kicker}

<!--en:4cf9c11d-->
Deslocar o viés inicial do gerador em $(-6, 6)$ posiciona $q$ a cerca de $8$ unidades dos dados ($D_{\textrm{KL}}(q \,\|\, p) \approx 345$ nats). Executar três sementes de cada objetivo sob minilotes idênticos isola o efeito do peso do gerador:

<!--en:f3f1e1fe-->
- Já na época $2$, ambos os críticos separam facilmente as nuvens distantes ($D(x') \ll 0$, perda do crítico $\approx 0$).

<!--en:0bffb05a-->
- **Gerador saturante ($w_{\textrm{sat}} = \sigma(D(x')) \approx 0$):** estagna completamente perto do ponto de partida (ainda em $335\text{--}340$ nats após 20 épocas).

<!--en:4649e9b3-->
- **Gerador não saturante ($w_{\textrm{ns}} = \sigma(-D(x')) \approx 1$):** preserva a inclinação espacial $\nabla_x D(x')$ do crítico leaky-ReLU e converge para poucos centésimos de nat.

<!--en:7891f162-->
::: {.slide title="Escalando: GAN MLP em Imagens do Fashion-MNIST"}

<!--en:70f46527-->
[Síntese em Alta Dimensão]{.kicker}

<!--en:1ba5b30c-->
Em $60{,}000$ imagens do Fashion-MNIST ($28 \times 28 = 784$ pixels reescalonados para $[-1, 1]$), treinam-se MLPs leaky-ReLU ($G$: $100 \to 256 \to 512 \to 784$ com $\tanh$; $D$: $784 \to 512 \to 256 \to 1$) por $20$ épocas (Adam $\text{lr} = 2 \times 10^{-4}, \beta_1 = 0.5$, tamanho de lote $64$):

<!--en:8f3d8f35-->
- **Qualidade visual:** o gerador MLP captura silhuetas reconhecíveis de vestuário (calças, camisas, calçados, bolsas), embora com texturas granuladas porque camadas densas ignoram a localidade espacial 2D.

<!--en:9c52226f-->
- **Lacuna persistente em relação ao equilíbrio:** após $20$ épocas, a perda do crítico ($\sim 1.05$) permanece abaixo de $2\log 2 \approx 1.39$ e a perda do gerador ($\sim 1.4$) permanece acima de $\log 2 \approx 0.69$.

<!--en:44c64906-->
- **Ambiguidade diagnóstica:** sem densidades em forma fechada, curvas de perda isoladas não permitem distinguir geração imperfeita de memorização pelo crítico ou descarte de classes de vestuário.

<!--en:443611b0-->
::: {.slide title="Teste de Conceitos: Críticos Ótimos e Pesos de Gradiente"}

<!--en:929b7671-->
[Teste de Conceitos]{.kicker}

<!--en:c0662d79-->
Teste seu entendimento da análise clássica minimax das GANs:

<!--en:5b39da61-->
1. **Razão entre pesos de gradiente:** uma amostra gerada recebe logit do discriminador $D(x') = -5$. Por qual fator seu peso de gradiente por amostra é maior sob a perda não saturante do que sob a perda minimax saturante?

<!--en:503d8f60-->
2. **Interpretando uma perda do crítico em equilíbrio:** ao final de uma execução de treinamento, a perda do discriminador marca $2\log 2 \approx 1.386$. Isso certifica que a distribuição do gerador $q$ iguala a distribuição dos dados $p$?

<!--en:bb3f1034-->
3. **Unidades ocultas saturantes no crítico:** se você substituir as ativações leaky-ReLU do crítico por unidades $\tanh$ no problema gaussiano com início distante, por que até mesmo o gerador não saturante estagna?

<!--en:557b98b6-->
**Respostas:**

<!--en:e9aab23e-->
1. A razão entre os pesos é $\frac{w_{\textrm{ns}}(x')}{w_{\textrm{sat}}(x')} = \frac{\sigma(-D(x'))}{\sigma(D(x'))}$ $= e^{-D(x')} = e^5 \approx \mathbf{148.4\times}$ (e $e^3 \approx 20.1\times$ em $D(x') = -3$).

<!--en:aa6408b7-->
2. **Não.** Qualquer crítico identicamente nulo $D(x) = 0$ (p. ex., um crítico subtreinado, morto ou fortemente penalizado) atinge perda $2\log 2$ independentemente de quão distante $q$ esteja de $p$. É preciso avaliar as amostras ou distâncias de características diretamente.

<!--en:8b4e2c35-->
3. O peso não saturante $w_{\textrm{ns}}(x') = \sigma(-D(x')) \approx 1$ apenas reescalona o gradiente espacial $\nabla_\theta D(G_\theta(z))$. Se as unidades ocultas internas $\tanh$ do crítico saturarem em $\pm 1$, então $\nabla_x D(x') \approx \mathbf{0}$ e $1 \times \mathbf{0} = \mathbf{0}$.

<!--en:bd595cb9-->
::: {.slide title="Resumo: O Framework Clássico Minimax de GANs"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:b2deb230-->
| Conceito / componente | Expressão matemática | Equilíbrio / intervalo | Papel prático e armadilhas |

<!--en:a5240a60-->
| **Função valor minimax** | $V(D) = \mathbb{E}_p[\log\sigma(D(x))] + \mathbb{E}_q[\log\sigma(-D(x'))]$ | $V(D^\star) = -2\log 2 \approx -1.386$ | Entropia cruzada binária em sorteios reais/falsos balanceados |

<!--en:c4d5fb5c-->
| **Logit do crítico ótimo** | $D^\star(x) = \log \frac{p(x)}{q(x)} = \lambda(x)$ | $D^\star(x) = 0 \iff q(x) = p(x)$ | Estima o logaritmo da razão de densidades apenas com amostras |

<!--en:254f73a9-->
| **Divergência populacional** | $\max_D V(D) = 2\,\mathrm{JS}(p, q) - 2\log 2$ | $\mathrm{JS}(p, q) = I(x; y) \in [0, \log 2]$ | Satura em $\log 2$ sempre que os suportes são disjuntos |

<!--en:90e38f4d-->
| **Peso saturante de $G$** | $w_{\textrm{sat}}(x') = \sigma(D(x'))$ | $w_{\textrm{sat}} = \frac{1}{2}$ em $D = 0$ | Decai como $e^{D(x')} \to 0$ quando $D(x') \ll 0$; estagna longe dos dados |

<!--en:28de8998-->
| **Perda não saturante de $G$** | $-\mathbb{E}_z[\log\sigma(D(G(z)))]$, $\;w_{\textrm{ns}}(x') = \sigma(-D(x'))$ | Desce $2\,D_{\textrm{KL}}(m \,\|\, p)$ em $D^\star$ | Preserva peso unitário quando $D(x') \ll 0$; padrão na prática |

<!--en:96f1a3b9-->
| **Perda de modas** | $q$ cobre um subconjunto das modas de $p$ | Custa apenas $\approx 0.26$ nats por metade de $p$ | $\nabla_x D^\star = \mathbf{0}$ nas modas cobertas não atrai para modas ausentes |
