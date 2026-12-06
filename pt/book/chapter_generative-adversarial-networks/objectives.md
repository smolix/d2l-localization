<!--en:b0bebc98-->
# Objetivos Adversários e Divergências

<!--en:f7a226f3-->
A maioria das implementações de GANs oferece vários objetivos de treinamento intercambiáveis: perda logística não saturante, mínimos quadrados (LSGAN), perda hinge e perda de Wasserstein. A :numref:`sec_basic_gan` analisou o objetivo logístico, mostrando que seu discriminador ótimo recupera o logaritmo da razão de densidades $\lambda(x) = \log(p(x)/q(x))$ e que seu valor minimax é a divergência de Jensen–Shannon — uma grandeza que satura assim que os suportes de $p$ e $q$ deixam de se sobrepor. Quais divergências os outros objetivos medem? E, quando as amostras geradas estão longe dos dados, o desvanecimento do gradiente decorre da função de perda, da arquitetura do crítico ou da divergência subjacente?

<!--en:1f477316-->
Todo objetivo dessa família modifica ou as funções de pontuação aplicadas às saídas do crítico, ou a classe de funções $\mathcal{T}$ sobre a qual o crítico otimiza. Críticos irrestritos combinados com perdas de classificação avaliam $f$-divergências, que dependem apenas da razão pontual de densidades $p(x)/q(x)$. Restringir o crítico a uma classe suave de funções com retornos lineares, por sua vez, produz *métricas integrais de probabilidade* (IPMs), como a discrepância média máxima (MMD) e a distância de Wasserstein-1 ($W_1$), que permanecem sensíveis a distâncias espaciais mesmo quando os suportes são disjuntos. A seguir, deduzimos ambas as famílias e comparamos seu comportamento em gaussianas 1D separadas e em uma mistura gaussiana 2D.

<!--en:7e9338cb-->
## Um Modelo Geral

<!--en:e7777891-->
Na :numref:`sec_basic_gan`, o crítico recebia $\log \sigma(D(x))$ nas amostras reais $x \sim p$ e $\log \sigma(-D(x'))$ nas amostras geradas $x' \sim q$. Substituir esses termos de log-verossimilhança por funções gerais de retorno $\ell_p$ e $\ell_q$ sobre uma classe de críticos $\mathcal{T}$ produz a discrepância adversário geral:

<!--en:3f48aaea-->
Escolher $\ell_p(t) = \log \sigma(t)$ e $\ell_q(t) = \log \sigma(-t)$ com $\mathcal{T}$ irrestrita recupera $2\,\mathrm{JS}(p, q) - 2\log 2$. Ao longo desta seção, o crítico maximiza a soma dos retornos esperados (ou, equivalentemente, minimiza o oposto dos retornos, a que nos referimos como perda do crítico).

<!--en:25de18c5-->
A :numref:`tab_gan_objective_families` organiza os objetivos do capítulo segundo dois eixos: se o crítico pontua amostras individuais ou pares real–gerado, e se a classe de críticos $\mathcal{T}$ é irrestrita ou regularizada.

<!--en:8659ed60-->
:Taxonomia dos objetivos adversários por entrada do crítico e restrição na classe de funções.

<!--en:75ec0b3e-->
| | crítico irrestrito | crítico restrito ou penalizado |

<!--en:e56c1697-->
| **crítico de amostra única** | perdas de classificação (logística, mínimos quadrados, hinge) $\to$ $f$-divergências de $p/q$ | retornos lineares em uma bola de RKHS (MMD) ou bola de Lipschitz ($W_1$); perda hinge com normalização espectral |

<!--en:5c5dbbe8-->
| **crítico pareado** | perda de pareamento relativístico (RpGAN, :numref:`sec_gan_relativistic`) | perda de pareamento com penalidades de gradiente centradas em zero $R_1 + R_2$ (R3GAN, :numref:`sec_gan_convergence`, :numref:`sec_dcgan`) |

<!--en:eced794a-->
Observe que, para qualquer crítico fixo $T$, a esperança dentro da :eqref:`eq_gan_template` é linear na distribuição $q$. Como o supremo de uma família de funcionais lineares é convexo, $d(p, q)$ é sempre convexa na medida de probabilidade $q$ para $p$ fixo. Contudo, como o conjunto de distribuições $\{q_\theta\}$ parametrizadas por uma rede neural $G_\theta$ não é convexo, a convexidade no espaço das distribuições não implica convexidade nos parâmetros $\theta$ do gerador (Exercício :exref:`ex_objectives-convexity-parameterization`).

<!--en:88d4aba8-->
## Perdas de Classificação e $f$-Divergências

<!--en:9947de54-->
### Um Exemplo com Dois Resultados

<!--en:5eed8745-->
Considere um espaço binário de resultados (cara e coroa) com distribuição de dados $p = (\tfrac34, \tfrac14)$ e distribuição do gerador $q = (\tfrac14, \tfrac34)$, amostradas com igual probabilidade a priori $\tfrac12$. Dado um resultado, a probabilidade a posteriori de Bayes de que ele tenha vindo de $p$ é $\eta = p/(p + q)$, igual a $\tfrac34$ para cara e $\tfrac14$ para coroa. Uma previsão cega ($D = 0$) prevê $\tfrac12$ independentemente do resultado. A redução na perda esperada ao observar o resultado depende da perda de classificação:

<!--en:0ff1989c-->
- *Perda logarítmica*: a previsão ótima $\eta$ atinge entropia binária $H_b(\tfrac34) = 0.562$ nats contra $\log 2 = 0.693$ nats de um palpite cego, economizando $0.131\text{ nats} = \mathrm{JS}(p, q)$.

<!--en:edfdd385-->
- *Erro quadrático* sobre probabilidades: prever $\eta$ atinge perda esperada $\tfrac34 \cdot \tfrac14 = \tfrac{3}{16}$ contra $\tfrac14$ ao prever $\tfrac12$, economizando $\tfrac{1}{16}$.

<!--en:998eb833-->
- *Perda hinge* sobre uma pontuação $t$: as pontuações ótimas $t = +1$ (cara) e $t = -1$ (coroa) atingem perda esperada $2 \cdot \tfrac14 = \tfrac12$ contra $1$ em $t = 0$, economizando $\tfrac12 = \mathrm{TV}(p, q) = \tfrac12 \sum |p - q|$.

<!--en:c3cf71c3-->
Cada perda atribui uma divergência não negativa diferente ao mesmo par $(p, q)$ com base na mesma probabilidade a posteriori $\eta$. Mostramos agora que toda perda de classificação baseada em margem define uma $f$-divergência.

<!--en:470f8b73-->
### A Lacuna do Risco de Bayes

<!--en:20c50e8f-->
Perdas simétricas de classificação aplicam uma única função de retorno de margem $\ell$ a $D(x)$ nas amostras reais e a $-D(x')$ nas amostras geradas ($\ell_p(t) = \ell(t)$, $\ell_q(t) = \ell(-t)$):

<!--en:28a91d63-->
Aqui, a pontuação com sinal $t$ ($+D(x)$ nos dados reais, $-D(x')$ nos dados gerados) é a *margem* de classificação. Em cada ponto $x$, vale $p(x)\ell(t) + q(x)\ell(-t) = 2m(x)\big[\eta(x)\ell(t) + (1 - \eta(x))\ell(-t)\big]$, em que $m = (p+q)/2$ e $\eta(x) = p(x)/(p(x)+q(x))$. A menor perda pontual esperada na probabilidade a posteriori $\eta$ é o *risco de Bayes condicional*:

<!--en:d1b97b41-->
Por ser um ínfimo de funções afins de $\eta$, $L(\eta)$ é côncava em $[0, 1]$. Um crítico constante ($t = 0$) atinge risco $L(\tfrac12)$. A redução de risco ao observar $x$ é a *lacuna do risco de Bayes*:

<!--en:ebfced29-->
que determina o valor ótimo $\sup_D V_\ell(D) = 2\Delta_\ell(p, q) - 2L(\tfrac12)$. Pela desigualdade de Jensen e por $\mathbb{E}_m[\eta] = \tfrac12$, temos $\Delta_\ell(p, q) \geq 0$.

<!--en:0e2a300a-->
### Lacunas do Risco de Bayes como $f$-Divergências

<!--en:6fef01ab-->
Como vimos na :numref:`sec_mdl-f-divergences`, uma $f$-divergência calcula a esperança sob $q$ de uma função convexa $f$ (com $f(1) = 0$) aplicada à razão de densidades $\rho(x) = p(x)/q(x)$: $D_f(p \,\|\, q) = \mathbb{E}_{x \sim q}[f(\rho(x))]$.

<!--en:8f70fb36-->
**Proposição.** *Se o risco de Bayes condicional $L$ é finito em $[0, 1]$, então*

<!--en:23e6a157-->
*em que $f$ é convexa em $[0, \infty)$ com $f(1) = 0$.*

<!--en:d3aa66ae-->
**Demonstração.** Substituindo $u = \rho = p/q$, obtemos $m = q\,(u+1)/2$ e $\eta = u/(u+1)$, logo

<!--en:c8ed785d-->
e levar $L(\tfrac12) = \int q\, L(\tfrac12)$ para dentro da integral resulta em $\Delta_\ell(p, q) = \mathbb{E}_q[f(\rho)]$. Escrever a função côncava $L(v) = \inf_j \{\alpha_j v + \beta_j\}$ como a envoltória inferior de suas retas tangentes mostra que $(u+1)L(u/(u+1)) = \inf_j \{\alpha_j u + \beta_j(u+1)\}$ é côncava em $u$; portanto, $f(u)$ é convexa e $f(1) = L(\tfrac12) - L(\tfrac12) = 0$. $\blacksquare$

<!--en:891a5aec-->
Assim, toda perda simétrica de classificação com crítico irrestrito avalia uma $f$-divergência, e seu crítico ótimo $D^\star(x)$ é uma *função de ligação* monótona do logaritmo da razão de densidades $\lambda(x) = \log(p(x)/q(x))$.

<!--en:1c965359-->
### Divergências de Perdas Comuns de Classificação

<!--en:0fa5b553-->
A :numref:`tab_gan_loss_divergences` resume quatro perdas padrão de classificação, seus riscos de Bayes condicionais $L(\eta)$, suas lacunas do risco de Bayes $\Delta_\ell(p, q)$, suas funções de ligação do crítico ótimo $D^\star(\lambda)$ e as perdas práticas do gerador usadas com cada uma.

<!--en:aa607e3f-->
:Perdas de classificação com crítico irrestrito: perda de margem $-\ell(t)$, risco de Bayes $L(\eta)$, lacuna do risco de Bayes $\Delta_\ell(p, q)$, ligação do crítico ótimo $D^\star(\lambda)$ e perda prática do gerador em $D = D(x')$.

<!--en:e7af48ed-->
| perda | perda de margem $-\ell(t)$ | risco de Bayes $L(\eta)$ | lacuna $\Delta_\ell(p,q)$ | ligação do crítico ótimo | perda do gerador |

<!--en:62955b4c-->
| logística | $\log(1 + e^{-t})$ | $H_b(\eta)$ | $\mathrm{JS}(p,q)$ | $\lambda$ | $-\log \sigma(D)$ |

<!--en:6ddefe3f-->
| mínimos quadrados (LSGAN) | $\tfrac14 (1 - t)^2$, $t = 2D - 1$ | $\eta(1-\eta)$ | $\tfrac{1}{8}\int \frac{(p-q)^2}{p+q}$ | $\sigma(\lambda)$ | $\tfrac12 (D - 1)^2$ |

<!--en:b68a0e1d-->
| hinge quadrática | $\max(0, 1 - t)^2$ | $4\eta(1-\eta)$ | $\tfrac{1}{2}\int \frac{(p-q)^2}{p+q}$ | $\tanh(\lambda/2)$ | $-D$ |

<!--en:18a93d8b-->
| hinge | $\max(0, 1 - t)$ | $2\min(\eta, 1-\eta)$ | $\mathrm{TV}(p,q)$ | $\operatorname{sign} \lambda$ | $-D$ |

<!--en:6388f2dc-->
Na LSGAN :cite:`Mao.Li.Xie.ea.2017`, o crítico faz regressão para os alvos $1$ (real) e $0$ (falso), o que sob $t = 2D - 1$ corresponde à perda quadrática de margem $\tfrac14(1 - t)^2$ e avalia um quarto da divergência de Vincze–Le Cam $\chi^2(p \,\|\, m) = \tfrac12 \int (p-q)^2/(p+q)$. A perda hinge :cite:`Lim.Ye.2017` avalia a variação total $\mathrm{TV}(p, q) = \tfrac12 \int |p - q|$, e seu crítico ótimo produz $\operatorname{sign} \lambda$ (sendo qualquer valor em $[-1, 1]$ ótimo em $\eta = \tfrac12$). A perda hinge quadrática compartilha a margem hinge e o objetivo $-D(x')$ do gerador, mas sua ligação suave $\tanh(\lambda/2)$ preserva a magnitude de $\lambda$. Na prática, cada perda emprega um objetivo não saturante para o gerador (última coluna) que compartilha o equilíbrio $q = p$.

<!--en:cc8ec623-->
### O Limite Variacional de Fenchel–Young ($f$-GAN)

<!--en:e84895f9-->
Como a :eqref:`eq_gan_margin` aplica o mesmo retorno a $D$ e a $-D$, seu risco de Bayes satisfaz $L(\eta) = L(1 - \eta)$, de modo que toda lacuna de classificação $\Delta_\ell(p, q)$ é simétrica em $p$ e $q$ e limitada superiormente por $L(\tfrac12)$ (Exercício :exref:`ex_objectives-divergences-a-loss-can-reach`). Alcançar $f$-divergências assimétricas ou ilimitadas, como a divergência KL direta $D_{\textrm{KL}}(p \,\|\, q)$, exige retornos assimétricos $\ell_p \neq \ell_q$.

<!--en:4a6bb0e7-->
Seja $f^*(t) = \sup_u \{ut - f(u)\}$ a *conjugada convexa* de uma função convexa geradora de divergência $f$. Pela desigualdade de Fenchel–Young, vale $f(u) \geq ut - f^*(t)$ para todos $u, t$, com igualdade quando $t = f'(u)$. Definir $u = \rho(x) = p(x)/q(x)$ e $t = T(x)$ e tomar a esperança sob $q$ (usando $\mathbb{E}_q[\rho\, T] = \mathbb{E}_p[T]$) fornece o limite inferior variacional da $f$-GAN :cite:`Nowozin.Cseke.Tomioka.2016` (:numref:`sec_mdl-f-gan-dual`):

<!--en:9e3d719f-->
Isso corresponde ao nosso modelo da :eqref:`eq_gan_template` com $\ell_p(t) = t$ e $\ell_q(t) = -f^*(t)$, sendo exato no crítico ótimo $T^\star(x) = f'(\rho(x))$ (Exercício :exref:`ex_objectives-variational-bound-eqref-eq`). Para a divergência KL direta, $f(u) = u \log u$ tem conjugada $f^*(t) = e^{t-1}$ e crítico ótimo $T^\star(x) = 1 + \log \rho(x) = 1 + \lambda(x)$.

<!--en:868e7e2f-->
### Verificando Empiricamente as Funções de Ligação do Crítico

<!--en:55a85e78-->
Verificamos agora que críticos treinados sob os objetivos logístico, de mínimos quadrados, hinge e de KL direta aprendem suas respectivas funções teóricas de ligação de $\lambda(x)$: $\lambda$, $\sigma(\lambda)$, $\operatorname{sign} \lambda$ e $1 + \lambda$. Definimos $p$ como uma mistura uniforme de três gaussianas 2D e construímos uma mistura perturbada de 3 componentes $q$ para que $\lambda(x)$ seja conhecido analiticamente em toda parte.

<!--en:78b24c83-->
Em uma grade fixa, a quadratura numérica fornece $\mathrm{JS}(p, q)$ para qualquer mistura $q$ dessa forma. Mais adiante na seção, a mesma função avalia um gerador treinado após cada passo.

<!--en:81188469-->
A distribuição $q$ ajustada manualmente dista apenas poucos centésimos de nat dos dados, um desalinhamento da ordem do que um gerador encontra no final do treinamento. O crítico é uma pequena rede leaky-ReLU com duas camadas ocultas de 64 unidades.

<!--en:48ec9dd4-->
Cada perda é armazenada como um par — a perda do crítico e a perda do gerador da :numref:`tab_gan_loss_divergences` —, ambas escritas sobre as pontuações do crítico `r` em um lote real e `f` em um lote gerado.

<!--en:b921cfd1-->
Como uma função de ligação descreve a melhor resposta a um $q$ fixo, treinamos um novo crítico contra a distribuição $q$ fixada manualmente sob três das perdas, e um quarto crítico para maximizar o limite de KL direta $\mathbb{E}_p[T] - \mathbb{E}_q[e^{T-1}]$.

<!--en:08179a25-->
Avaliamos cada crítico treinado em 300 pontos de $p$ e 300 de $q$, traçando sua saída em função do verdadeiro logaritmo da razão de densidades $\lambda(x)$ ao lado da função teórica de ligação (curva tracejada).

<!--en:3b107ff7-->
As quatro redes acompanham as ligações teóricas previstas de $\lambda(x)$: a identidade $\lambda$, a sigmoide $\sigma(\lambda)$, a função degrau $\operatorname{sign} \lambda$ e a identidade deslocada $1 + \lambda$. Observe a dispersão maior do crítico hinge perto de $\lambda = 0$, onde qualquer saída em $[-1, 1]$ atinge o risco condicional mínimo.

<!--en:6cad5a0b-->
## Métricas Integrais de Probabilidade

<!--en:ebe34999-->
Enquanto as $f$-divergências combinam um crítico irrestrito com recompensas não lineares, as *métricas integrais de probabilidade* (IPMs) usam recompensas lineares $\ell_p(t) = t$ e $\ell_q(t) = -t$ enquanto restringem o crítico a uma classe simétrica de funções $\mathcal{F}$ (:numref:`sec_mdl-ipm-mmd`):

<!--en:985bbdcf-->
Sem uma restrição sobre $\mathcal{F}$, reescalonar $T$ por uma constante positiva arbitrária enviaria a diferença de esperanças para $+\infty$ sempre que $p \neq q$. Quando $\mathcal{F}$ consiste em funções suaves, $d_{\mathcal{F}}(p, q)$ depende da geometria espacial de $\mathcal{X}$, em vez de depender apenas da razão pontual $p(x)/q(x)$.

<!--en:237826fe-->
### Discrepância Média Máxima (MMD)

<!--en:9ee89f9c-->
Dado um kernel definido positivo $k(x, x')$, como o kernel RBF gaussiano $k(x, x') = \exp(-\|x - x'\|^2/(2s^2))$ com largura de banda $s$, escolher $\mathcal{F}$ como a bola unitária do espaço de Hilbert com kernel reprodutor (RKHS) associado a $k$ produz a *Discrepância Média Máxima* :cite:`Gretton.Borgwardt.Rasch.ea.2012` (:numref:`sec_mdl-ipm-mmd`), cujo valor quadrático possui forma fechada em termos de esperanças de kernel entre pares:

<!--en:77f3fd92-->
A função de teste ótima (a menos de escala) é a *função testemunha* $w(x) = \mathbb{E}_{\tilde x \sim p}[k(x, \tilde x)] - \mathbb{E}_{\tilde x' \sim q}[k(x, \tilde x')]$, que mede a diferença entre a similaridade média de um ponto em relação a $p$ e sua similaridade média em relação a $q$. Como a :eqref:`eq_gan_mmd2` não requer rede crítica, um gerador pode minimizar diretamente o estimador não viesado de amostra finita `mmd2_unbiased` (também usado na :numref:`sec_dcgan` para calcular a KID).

<!--en:3822fbdf-->
### Distância de Wasserstein-1 ($W_1$)

<!--en:730a3889-->
Escolher $\mathcal{F}$ como a classe das funções *1-Lipschitz* ($|T(x) - T(y)| \leq \|x - y\|$ para todos $x, y$) produz a distância de *Wasserstein-1* (ou distância do *transportador de terra*) via dualidade de Kantorovich–Rubinstein (:numref:`sec_mdl-optimal-transport`):

<!--en:58e2ba42-->
em que $\Pi(p, q)$ é o conjunto de planos de transporte conjuntos com marginais $p$ e $q$. Um crítico 1-Lipschitz ótimo (um *potencial de Kantorovich*) tem norma de gradiente unitária ao longo dos raios de transporte ótimo de $q$ para $p$. Em 1D, $W_1(p, q) = \int_{-\infty}^\infty |F_p(t) - F_q(t)|\,dt$, de modo que deslocar uma distribuição por $\mu$ resulta em $W_1(p, q) = |\mu|$ com inclinação unitária constante em qualquer separação.

<!--en:db599f66-->
Em dimensões mais altas, as GANs de Wasserstein (WGANs) aproximam a restrição 1-Lipschitz em um crítico de rede neural $T$ por meio de três mecanismos principais:

<!--en:1a69e02c-->
1. *Recorte de pesos* :cite:`Arjovsky.Chintala.Bottou.2017` limita os pesos a $[-c, c]$, impondo a condição $\kappa$-Lipschitz para uma constante $\kappa$ dependente da arquitetura ao custo de restringir a capacidade.

<!--en:2fc08a11-->
2. *Penalidade de gradiente* (WGAN-GP) :cite:`Gulrajani.Ahmed.Arjovsky.ea.2017` adiciona $\gamma\,\mathbb{E}[(\|\nabla_x T(\tilde x)\| - 1)^2]$ em interpolantes aleatórios $\tilde x = u x + (1-u)x'$ entre amostras reais e geradas.

<!--en:7f48a98e-->
3. *Normalização espectral* :cite:`Miyato.Kataoka.Koyama.ea.2018` normaliza cada matriz de pesos pelo seu maior valor singular $\sigma_{\max}(W)$, limitando por $1$ a constante de Lipschitz de cada camada linear.

<!--en:0191e76e-->
Observe que a perda hinge conecta as duas famílias: quando $|D(x)| \leq 1$, suas recompensas são lineares, de modo que um crítico hinge irrestrito corresponde à IPM sobre funções limitadas por $|D(x)| \leq 1$ (avaliando $2\,\mathrm{TV}(p, q) - 2$). Combinar a perda hinge com normalização espectral (tornando $D$ simultaneamente limitado e $\kappa$-Lipschitz, como na SAGAN e na BigGAN) produz um crítico cujo valor cresce linearmente como $\kappa\,W_1$ até a separação $2/\kappa$ antes de saturar.

<!--en:2ffc5766-->
### Complexidade Amostral em Altas Dimensões

<!--en:63570ae4-->
A MMD de kernel fixo e a distância $W_1$ empírica diferem acentuadamente em complexidade amostral: o estimador não viesado de $\mathrm{MMD}^2$ converge à taxa independente da dimensão $O(n^{-1/2})$ :cite:`Gretton.Borgwardt.Rasch.ea.2012` (embora a própria grandeza estimada, a $\mathrm{MMD}^2$ de um dado deslocamento sob um kernel fixo, possa diminuir à medida que a dimensão cresce :cite:`Ramdas.Reddi.Poczos.ea.2015`), ao passo que a distância $W_1$ empírica plug-in em dimensão $d_x > 2$ sofre da maldição da dimensionalidade à taxa $O(n^{-1/d_x})$ :cite:`Weed.Bach.2019`. Enquanto isso, estimadores variacionais de $f$-divergências podem sofrer com alta variância quando $\rho = p/q$ é grande: por exemplo, no limite dual da KL direta, a variância de $e^{T^\star(x') - 1} = \rho(x')$ sob $q$ é igual a $\chi^2(p \,\|\, q)$, que pode divergir mesmo quando $D_{\textrm{KL}}(p \,\|\, q) < \infty$ (Exercício :exref:`ex_objectives-estimation-and-dimension`).

<!--en:fee94940-->
## Gradientes Longe e Perto dos Dados

<!--en:f83e453c-->
### Inclinação da Divergência versus Separação

<!--en:8cdbd260-->
Para ver como as divergências populacionais se comportam à medida que duas distribuições se separam, considere $p = \mathcal{N}(0, 1)$ e $q = \mathcal{N}(\mu, 1)$ em função da separação $\mu > 0$. Aqui, $W_1(p, q) = \mu$ tem derivada constante igual a $1$, $\mathrm{JS}(p, q)$ pode ser integrada numericamente, e $\mathrm{MMD}^2(p, q)$ sob o kernel RBF gaussiano de largura de banda $s$ tem a integral gaussiana exata:

<!--en:26b9c8c2-->
cuja derivada em relação a $\mu$ atinge o pico em $\mu = \sqrt{s^2 + 2}$ ($\approx 4.2$ para $s = 4$) antes de decair como $e^{-\mu^2/(2(s^2+2))}$.

<!--en:3a678a95-->
Como mostrado no gráfico e na :numref:`fig_gan_critics_separated`, a derivada de $\mathrm{JS}(p, q)$ cai mais de duas ordens de grandeza em $\mu = 7$ ($0.0013$ vs. $0.20$ em $\mu = 1$) e atinge $1.5 \times 10^{-22}$ em $\mu = 20$. Em contraste, $W_1$ mantém inclinação unitária em todas as distâncias, e $\mathrm{MMD}^2$ mantém um gradiente forte até separações da ordem da largura de banda $s$ do kernel.

<!--en:edb4e05b-->
![Críticos ótimos quando $p$ (azul) e $q$ (laranja) têm suportes disjuntos. Esquerda: o crítico ótimo de JS $\log(p/q)$ assume valores $+\infty$ em $\operatorname{supp}(p)$ e $-\infty$ em $\operatorname{supp}(q)$, com inclinação zero em ambos. Centro: o potencial de Kantorovich de $W_1$ é uma rampa linear de inclinação unitária. Direita: a testemunha da MMD $\mathbb{E}_p[k(x, \cdot)] - \mathbb{E}_q[k(x, \cdot)]$ é uma diferença suave de saliências de kernel cuja cauda se inclina em direção a $p$.](../img/mdl-gan-critics-separated.svg)

<!--en:98df1a64-->
### Críticos Treinados a Partir de um Início Separado

<!--en:77f76371-->
As curvas teóricas de divergência supõem um crítico ótimo sobre todas as funções mensuráveis. Na prática, o crítico é uma rede neural finita treinada por alguns passos a cada atualização do gerador. Para testar como críticos treinados se comportam a partir de uma inicialização distante, ajustamos um gerador de posição 1D $q_\theta = \mathcal{N}(\theta, 1)$ ($x' = \theta + z$) partindo de $\theta_0 = 6$ até $p = \mathcal{N}(0, 1)$, atualizando $\theta$ com o SGD simples (para que os tamanhos de passo reflitam diretamente as magnitudes do gradiente) contra um crítico ReLU de 2 camadas ocultas atualizado 5 vezes por passo do gerador.

<!--en:fcc72060-->
A função `train_shift` aplica cinco passos do Adam no crítico para cada passo do gerador, mantendo-o próximo de sua melhor resposta. O gerador dá passos simples de gradiente com taxa de aprendizado $0.01$: o Adam reescalonaria cada passo para próximo de sua taxa de aprendizado e ocultaria a magnitude do gradiente, que é o que queremos observar. A função registra $\theta$ e o gradiente do gerador a cada passo. Um `gp` positivo adiciona a penalidade de gradiente à perda do crítico, e `one_sided=True` penaliza apenas inclinações maiores que 1, $\max(0, |T'| - 1)^2$; com `critic_loss` definido como `None`, o gerador minimiza `gen_loss` dos dois lotes.

<!--en:7dc1085e-->
Comparamos seis configurações em três sementes cada: logística saturante, logística não saturante, hinge, WGAN-GP ($\gamma = 10$, penalidade bilateral $(|T'| - 1)^2$), WGAN-GP com penalidade unilateral $\max(0, |T'| - 1)^2$ e MMD com largura de banda pela mediana. Para cada execução, reportamos a magnitude mediana do gradiente do gerador ao longo dos primeiros 100 passos, a trajetória de $\theta$, o passo de *chegada* (primeiro passo em que $|\theta| < 0.5$) e o *maior afastamento* $\max |\theta|$ após a chegada.

<!--en:17eacacf-->
Os resultados esclarecem como críticos neurais práticos diferem dos ótimos teóricos irrestritos:

<!--en:6ddf4f87-->
- **Logística saturante vs. não saturante:** como na :numref:`sec_basic_gan`, o gradiente do gerador saturante é minúsculo ($\sim 0.01$) e $\theta$ mal se move de $6.0$ para $5.76$, ao passo que o gerador não saturante recebe um gradiente forte ($\sim 3$) e alcança o alvo antes do passo 400.

<!--en:a555fb01-->
- **Crítico hinge:** embora o crítico hinge ótimo teórico $\operatorname{sign} \lambda$ tenha inclinação zero dentro de ambas as nuvens, um MLP ReLU finito interpola suavemente através da lacuna com inclinação $1.1\text{--}1.7$, conduzindo o gerador até o alvo entre os passos $700\text{--}950$.

<!--en:78404f8c-->
- **MMD com largura de banda pela mediana:** além da variante saturante, esta é a única que ainda não chegou no passo 1500, em que $\theta \approx 1.3$. O gerador é lento aqui, mas não estagnou. Como a heurística da mediana mantém a largura de banda comparável à separação, o gradiente nunca desaparece. Em $\sim 0.2$, ele é cerca de seis vezes menor que a inclinação dos críticos de $W_1$ do próximo item, e passos simples de gradiente de tamanho $0.01$ precisam de um tempo correspondentemente maior.

<!--en:75587f3d-->
- **WGAN-GP bilateral vs. unilateral:** ambas as variantes de $W_1$ puxam o gerador para dentro com inclinação $\approx 1.26$ (minimizar $-ad + 10(a-1)^2$ fornece $a = 1 + d/20$) e chegam perto do passo 500. Após a chegada, contudo, toda execução bilateral `W1 + GP` ultrapassa fortemente o alvo (`farthest` $> 1$, chegando a $> 7$), enquanto nenhuma execução unilateral jamais se afasta além de seu ponto de chegada (`farthest` $\le 0.5$), e no passo 1000 todas estão a menos de $0.06$ da origem. Por quê? Assim que $\theta$ cruza $0$, o crítico precisa inverter sua inclinação de negativa para positiva. Como a penalidade bilateral $(|T'| - 1)^2$ penaliza um crítico plano ($T' = 0$) por $\gamma$, ela cria uma barreira de potencial na inclinação zero que prende o crítico no sinal antigo da inclinação ($1 - d/20$) ou faz todas as unidades ReLU morrerem, como confirmado ao inspecionar as inclinações do crítico e a contagem de ReLUs ativas no passo 1500 abaixo:

<!--en:3b6d49b8-->
A penalidade unilateral $\max(0, |T'| - 1)^2$ não impõe penalidade alguma quando $|T'| \leq 1$, permitindo que o crítico atravesse livremente a inclinação zero conforme $\theta$ alcança os dados. A :numref:`sec_gan_convergence` analisa penalidades centradas em zero ($R_1$ e $R_2$) que puxam ativamente a inclinação do crítico para zero no equilíbrio.

<!--en:c51cc6f3-->
### Comparando Cinco Objetivos em uma Mistura Gaussiana 2D

<!--en:07949ab4-->
Em seguida, comparamos cinco objetivos quando os suportes do gerador e dos dados se sobrepõem: logística não saturante, mínimos quadrados, hinge, hinge quadrática e MMD com múltiplas larguras de banda ($s \in \{0.5, 1.0, 2.0\}$). O gerador `MixtureGenerator` parametriza uma mistura gaussiana de 3 componentes inicializada com médias deslocadas `mu_0` e escalas mais estreitas `A_0 = 0.4 * I` ($\mathrm{JS}(p, q_0) \approx 0.53$ nats).

<!--en:02efdecb-->
O ponto inicial está a cerca de meio nat dos dados. A variante MMD minimiza o estimador não viesado em minilote de $\mathrm{MMD}^2$ sob a soma de três kernels RBF com larguras de banda $0.5$, $1$ e $2$, um kernel sensível em várias escalas.

<!--en:2c7d4ef8-->
A função `train_toy` recebe as duas perdas como argumentos e alterna um passo do crítico com um passo do gerador. A variante MMD, armazenada com perda do crítico `None`, executa apenas o passo do gerador, sobre `mmd2_loss(X, fake)` em vez das pontuações do crítico. A cada 200 passos, ela registra o valor exato de $\mathrm{JS}(p, q_t)$.

<!--en:1ac9d9d8-->
Para cada uma das três sementes por objetivo, reportamos a mediana de $\mathrm{JS}(p, q_t)$ nos 2000 passos finais e o primeiro passo em que $\mathrm{JS}(p, q_t) < 0.1$ e $< 0.01$ nats.

<!--en:e0236c73-->
Todos os cinco objetivos reduzem $\mathrm{JS}(p, q_t)$ de $0.53$ nats para poucos milésimos de nat ou menos. A minimização direta da MMD (que não acompanha um crítico móvel) atinge o ajuste final mais preciso ($0.0001$ nats), enquanto a perda hinge estabiliza ligeiramente acima ($0.003\text{--}0.007$ nats) dos objetivos de função de ligação suave (logística, mínimos quadrados e hinge quadrática, todos $\leq 0.0024$ nats; Exercício :exref:`ex_objectives-plateaus-lag`). A seguir, a :numref:`sec_gan_relativistic` examina críticos que comparam amostras reais e geradas aos pares, em vez de pontuar cada amostra isoladamente.

<!--en:30ac03ff-->
## Resumo

<!--en:c3d48236-->
Todo objetivo adversário de amostra única toma um supremo de recompensas esperadas sobre uma classe de críticos $\mathcal{T}$ (:eqref:`eq_gan_template`), tornando-o convexo na distribuição $q$ embora permaneça não convexo nos parâmetros $\theta$ do gerador. Com um crítico irrestrito, perdas simétricas de classificação por margem avaliam a $f$-divergência determinada por sua lacuna de risco de Bayes $\Delta_\ell(p, q)$ (:numref:`tab_gan_loss_divergences`), com críticos ótimos produzindo funções de ligação monótonas de $\lambda = \log(p/q)$, enquanto o limite variacional de Fenchel–Young (:eqref:`eq_gan_fgan_bound`) estende essa dualidade para $f$-divergências assimétricas. Substituir recompensas não lineares por esperanças lineares sobre uma classe restrita de funções $\mathcal{F}$ define, em vez disso, métricas integrais de probabilidade, notadamente a Discrepância Média Máxima sobre a bola unitária de um RKHS e a distância de Wasserstein-1 sobre funções 1-Lipschitz. Quando os suportes se separam, as $f$-divergências saturam, ao passo que $W_1$ mantém inclinação unitária e $\mathrm{MMD}^2$ fornece gradientes informativos até a largura de banda do kernel; na prática, críticos neurais finitos interpolam suavemente através das lacunas sempre que combinados com uma perda não saturante para o gerador.

<!--en:2294243a-->
## Exercícios

<!--en:f64d284f-->
1. [code] **Convexidade no espaço de distribuições versus no espaço de parâmetros.** Todo objetivo da forma da :eqref:`eq_gan_template` é convexo em $q$, mas um gerador paramétrico varia $\theta$ em vez de $q$ diretamente. Use `normal_pdf`, `js_1d` e `xs`.
    1. Sejam $p = \mathcal{N}(0, 1)$ e $q_0 = \mathcal{N}(8, 1)$. Verifique por segundas diferenças que $\mathrm{JS}(p, q_t)$ é convexa em $t \in [0, 1]$ ao longo do caminho de mistura linear $q_t = (1 - t)\, q_0 + t\, p$.
    1. Agora sejam $p = 0.7\, \mathcal{N}(-4, 1) + 0.3\, \mathcal{N}(4, 1)$ e $q_\theta = \mathcal{N}(\theta, 1)$. Trace $\mathrm{JS}(p, q_\theta)$ para $\theta \in [-6, 6]$ e identifique seus mínimos e máximos locais.
    1. Por que essas características não convexas em $\theta$ não contradizem a convexidade em $q$?
   :exlabel:`ex_objectives-convexity-parameterization`

<!--en:fe1858c5-->
1. **Conjugada convexa de Jensen–Shannon.** O dobro da divergência de Jensen–Shannon corresponde à função de divergência $f(u) = u \log u - (u + 1) \log \frac{u + 1}{2}$.
    1. Deduza sua conjugada convexa $f^*(t) = -\log(2 - e^t)$ com domínio $t < \log 2$.
    1. Mostre que, sob a reparametrização $T(x) = \log(2 \sigma(D(x)))$, o crítico ótimo $T^\star = f'(\rho)$ corresponde a $D^\star = \lambda$, e o limite variacional da :eqref:`eq_gan_fgan_bound` torna-se $2 \log 2 + V(D)$, em que $V(D)$ é o objetivo clássico de GAN com perda logarítmica da :numref:`sec_basic_gan`.
   :exlabel:`ex_objectives-variational-bound-eqref-eq`

<!--en:d0822db7-->
1. [code] **Pesos do gerador e atraso do crítico na mistura gaussiana.** ● Use `train_toy` e os cinco objetivos da :numref:`subsec_gan_objectives_testbed`.
    1. Combine a perda logística do crítico com a perda linear do gerador $-D(x')$ (peso $w = 1$) e compare-a com a perda não saturante $-\log \sigma(D(x'))$ ao longo de três sementes pelo primeiro passo em que $\mathrm{JS}(p, q_t) < 0.1$ nats. Explique a diferença usando seus pesos por amostra.
    1. Teste se o valor final de $\mathrm{JS}$ ligeiramente mais alto da perda hinge se deve ao atraso do crítico ou ao ruído de minilote executando dois controles ao longo de três sementes: (i) 5 atualizações do crítico por atualização do gerador e (ii) tamanho de lote do crítico $4\times$ maior.
   :exlabel:`ex_objectives-plateaus-lag`

<!--en:84b3b57e-->
1. [code] **Complexidade amostral e dimensão.** ● Sejam $p = \mathcal{N}(\mathbf{0}, \mathbf{I}_{d_x})$ e $q = \mathcal{N}(\boldsymbol{\mu}, \mathbf{I}_{d_x})$ com $\|\boldsymbol{\mu}\| = 1$, de modo que $W_1(p, q) = 1$ em toda dimensão $d_x$.
    1. Estime $W_1$ a partir de duas amostras de tamanho $n$ via atribuição linear ótima (`scipy.optimize.linear_sum_assignment`) para $d_x \in \{1, 2, 10, 50\}$ e $n \in \{100, 400, 1600\}$, e trace o erro relativo em função de $n$ em eixos log–log. Compare com o estimador não viesado de $\mathrm{MMD}^2$ usando um kernel RBF de largura de banda $s = \sqrt{d_x}$.
    1. Meça a distância $W_1$ empírica entre duas amostras independentes de tamanho $n = 256$ amostradas da *mesma* distribuição $p$ na dimensão $d_x = 50$.
    1. Avalie o limite variacional da KL direta na :eqref:`eq_gan_fgan_bound` para `critics['forward KL']` por quadratura em `grid_2d` e compare-a com o valor verdadeiro $D_{\textrm{KL}}(p \,\|\, q) \approx 0.16$ nats e com estimativas em minilote de tamanho 512. Por que um minilote finito de $q$ pode superestimar o limite quando $T(x')$ ultrapassa $1 + \lambda(x')$ em regiões onde $q(x')$ é pequeno?
   :exlabel:`ex_objectives-estimation-and-dimension`

<!--en:c1e425da-->
1. **$f$-divergências simétricas a partir de perdas de classificação.** ●● Toda perda de classificação por margem da :eqref:`eq_gan_margin` tem um risco de Bayes simétrico $L(\eta) = L(1 - \eta)$ e, portanto, avalia uma $f$-divergência simétrica. Reciprocamente (:citet:`Nguyen.Wainwright.Jordan.2009`, Corolário 3), seja $f$ convexa em $(0, \infty)$ com $f(1) = 0$, $f(u) = u f(1/u)$ e $f(0) = \lim_{u \to 0} f(u) < \infty$, e defina

   $$
   L(\eta) = 2 f(0) - 2 (1 - \eta)\, f\!\left( \frac{\eta}{1 - \eta} \right), \qquad 0 < \eta < 1.
   $$

    1. Mostre que $L(\eta)$ é côncava, simétrica em torno de $\tfrac12$, anula-se quando $\eta \to 0$ ou $1$, e tem lacuna de risco de Bayes $\Delta_\ell(p, q) = D_f(p \,\|\, q)$.
    1. Para $L$ diferenciável e $\hat\eta = \sigma(t)$, defina a perda de amostra real $-\ell(t) = L(\hat\eta) + (1 - \hat\eta) L'(\hat\eta)$. Mostre que $-\ell(-t) = L(\hat\eta) - \hat\eta L'(\hat\eta)$, que o risco condicional é minimizado em $\hat\eta = \eta$ com valor $L(\eta)$, e que $-\ell(t) \geq 0$.
    1. Verifique que aplicar essa construção à divergência de Jensen–Shannon recupera a perda logística.
   :exlabel:`ex_objectives-divergences-a-loss-can-reach`

<!--en:48fc4d1f-->
[Discussões](https://d2l.discourse.group/t/36809)

<!--en:c21b2e3b-->
Objetivos Adversários e Divergências<br>**retornos de classificação e $f$-divergências · ligações do crítico ótimo · dual de Fenchel–Young da $f$-GAN · IPMs de MMD e Wasserstein-1 · gradientes em suportes separados**

<!--en:f42e47c8-->
::: {.slide title="Por Que Bases de Código de GANs Oferecem Vários Objetivos"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:6023ceba-->
- **1. Saturação da divergência populacional:** quando os suportes se separam (p. ex., $\mathcal{N}(0, 1)$ vs. $\mathcal{N}(7, 1)$), $\mathrm{JS}(p, q)$ fica a menos de $0.1\%$ de $\log 2$, com derivada $0.0013$.

<!--en:550fbd6c-->
- **2. Geometria da classe de funções do crítico ($\mathcal{T}$):** o crítico $D \in \mathcal{T}$ salta descontinuamente entre os suportes ou mantém um gradiente espacial não nulo $\nabla_x D(x')$ através da lacuna vazia?

<!--en:6e0d21c7-->
- **3. Ponderação na perda do gerador:** a perda do gerador transmite $\nabla_x D(x')$ (`w_ns ≈ 1`) ou multiplica-o por um peso que desaparece exponencialmente (`w_sat ≈ e^D → 0`)?

<!--en:16b48a87-->
::: {.slide title="Um Modelo Geral para Discrepâncias Adversários"}

<!--en:4b1803a3-->
[Formulação Unificadora]{.kicker}

<!--en:2906fe06-->
- **Retornos de classificação ($\mathcal{T}$ irrestrita):** perdas de margem não lineares $(\ell_p, \ell_q)$ estimam ligações monótonas de $\lambda(x) = \log(p/q)$ e avaliam **$f$-divergências** (ou JS no espaço produto sob pareamento).

<!--en:cf5a4753-->
- **Métricas integrais de probabilidade ($\mathcal{T}$ restrita):** retornos lineares $\ell_p(t) = t, \ell_q(t) = -t$ em uma bola de RKHS (**MMD**) ou bola 1-Lipschitz (**$W_1$**).

<!--en:7fd92f85-->
- **Convexidade no espaço de medidas:** por ser um supremo de esperanças lineares em $q$, $d(p, q)$ é sempre convexa em $q$ (embora não convexa nos pesos $\theta$ do gerador).

<!--en:e5372b4f-->
::: {.slide title="Da Probabilidade a Posteriori às Lacunas do Risco de Bayes"}

<!--en:ae898812-->
[Intuição com Dois Resultados]{.kicker}

<!--en:6b488470-->
- **Exemplo de dois estados ($p = (\frac{3}{4}, \frac{1}{4}), q = (\frac{1}{4}, \frac{3}{4})$):** toda perda de classificação pontua exatamente a mesma probabilidade a posteriori de Bayes $\eta(x) = \frac{p(x)}{p(x) + q(x)}$ ($\frac{3}{4}$ em cara, $\frac{1}{4}$ em coroa) contra o baseline de palpite cego $\eta = \frac{1}{2}$.

<!--en:3d73a8f6-->
- **Divergências induzidas pela lacuna do risco de Bayes $\Delta_\ell = L(\frac{1}{2}) - \mathbb{E}_m[L(\eta)]$:**
  - **Logística:** $\log 2 - H_b(\frac{3}{4}) \approx 0.131\text{ nats} = \mathrm{JS}(p, q)$.
  - **Quadrática (LSGAN):** $\frac{1}{4} - \frac{3}{16} = \frac{1}{16} = \frac{1}{4}\chi^2(p \,\|\, m)$.
  - **Hinge:** $1 - \frac{1}{2} = \frac{1}{2} = \mathrm{TV}(p, q)$.

<!--en:2ac2aa22-->
::: {.slide title="Teorema: Toda Perda de Classificação É uma f-Divergência"}

<!--en:bd11cf1b-->
[A Lacuna do Risco de Bayes]{.kicker}

<!--en:6329130e-->
- **Risco de Bayes condicional côncavo:** $L(\eta) = \inf_t \{-\eta\,\ell(t) - (1 - \eta)\,\ell(-t)\}$ é côncavo em $[0, 1]$ por ser um ínfimo de funções afins de $\eta$.

<!--en:01a22bf8-->
- **Geradora convexa de $f$-divergência:** passar para a razão de densidades $u = p(x)/q(x)$ (em que $\eta = u/(u+1)$) torna $f(u)$ convexa em $[0, \infty)$ com $f(1) = 0$.

<!--en:79ffb371-->
- **Ligação monótona do crítico $D^\star(\lambda)$:** o crítico ótimo pontual é uma função monótona do logaritmo da razão de densidades $\lambda = \log(p/q)$.

<!--en:503e87d4-->
::: {.slide title="Perdas Padrão de Classificação e Ligações do Crítico"}

<!--en:077f2737-->
[Taxonomia de Perdas de Margem]{.kicker}

<!--en:5c767302-->
Cada perda de margem fornece uma lacuna de divergência $\Delta_\ell$ e um crítico ótimo $D^\star$, uma **ligação** monótona de $\lambda = \log(p/q)$:

<!--en:bb2663a3-->
| Objetivo | Perda de margem $-\ell(t)$ | Risco de Bayes $L(\eta)$ | Lacuna $\Delta_\ell(p, q)$ | Ligação ótima $D^\star(\lambda)$ | Perda prática de $G$ |

<!--en:e9743e23-->
| **Logística** | $\log(1 + e^{-t})$ | $H_b(\eta)$ | $\mathrm{JS}(p, q)$ | $\lambda$ | $-\log \sigma(D)$ |

<!--en:453b95cb-->
| **Mínimos quadrados** | $\tfrac{1}{4}(1 - t)^2$ ($t = 2D - 1$) | $\eta(1 - \eta)$ | $\tfrac{1}{8}\int \frac{(p-q)^2}{p+q}$ | $\sigma(\lambda)$ | $\tfrac{1}{2}(D - 1)^2$ |

<!--en:13da453b-->
| **Hinge quadrática** | $\max(0, 1 - t)^2$ | $4\eta(1 - \eta)$ | $\tfrac{1}{2}\int \frac{(p-q)^2}{p+q}$ | $\tanh(\lambda / 2)$ | $-D$ |

<!--en:3feeb406-->
| **Hinge** | $\max(0, 1 - t)$ | $2\min(\eta, 1 - \eta)$ | $\mathrm{TV}(p, q)$ | $\operatorname{sign}(\lambda)$ | $-D$ |

<!--en:ea3091a9-->
::: {.slide title="O Limite Variacional de Fenchel–Young (f-GAN)"}

<!--en:12f3df2b-->
[Divergências Assimétricas e Ilimitadas]{.kicker}

<!--en:0989a0db-->
- **Por que retornos assimétricos $\ell_p \neq \ell_q$ são necessários:** toda perda de margem simétrica tem lacuna limitada $\Delta_\ell \le L(\frac{1}{2})$ e não consegue representar divergências assimétricas ilimitadas como a KL direta $D_{\textrm{KL}}(p \,\|\, q)$.

<!--en:f0b922d8-->
- **Conjugada de Fenchel $f^*(t) = \sup_u \{ut - f(u)\}$:** exata em $T^\star(x) = f'(p(x)/q(x))$; para a KL direta ($f(u) = u\log u$), vale $f^*(t) = e^{t-1}$ e $T^\star(x) = 1 + \lambda(x)$.

<!--en:c6fe870e-->
::: {.slide title="Verificação Empírica das Funções de Ligação do Crítico"}

<!--en:dd69a946-->
[Benchmark de Mistura Gaussiana 2D]{.kicker}

<!--en:2367903b-->
Treinam-se novos críticos MLP leaky-ReLU de 3 camadas ($2 \to 64 \to 64 \to 1$) por $3{,}000$ passos contra uma mistura gaussiana 2D fixa de 3 componentes $q$ ($\mathrm{JS}(p, q) = 0.033$ nats) em que $\lambda(x) = \log(p(x)/q(x))$ é conhecido em forma fechada:

<!--en:74aa0cea-->
- **Recuperação exata das ligações:** avaliadas em $300$ sorteios reais e $300$ gerados, as quatro redes treinadas acompanham suas funções teóricas de ligação de $\lambda$:
  - **Logística:** identidade $D^\star(\lambda) = \lambda$
  - **Mínimos quadrados:** sigmoide $D^\star(\lambda) = \sigma(\lambda)$
  - **Hinge:** função degrau $D^\star(\lambda) = \operatorname{sign}(\lambda)$ (com maior dispersão perto de $\lambda = 0$, onde qualquer $D \in [-1, 1]$ atinge o risco ótimo)
  - **KL direta:** reta deslocada $T^\star(\lambda) = 1 + \lambda$

<!--en:29061718-->
::: {.slide title="Métricas Integrais de Probabilidade (IPMs) e MMD"}

<!--en:a857ad5d-->
[Restringindo a Classe do Crítico]{.kicker}

<!--en:8ca876e0-->
Enquanto as $f$-divergências combinam um crítico irrestrito com recompensas não lineares, as **métricas integrais de probabilidade (IPMs)** usam recompensas lineares $\ell_p(t) = t$ e $\ell_q(t) = -t$ sobre uma classe simétrica restrita de funções $\mathcal{F}$:

<!--en:4b68dbdf-->
- **Definição de IPM:**
  $$d_{\mathcal{F}}(p, q) = \sup_{T \in \mathcal{F}} \Big\{ \mathbb{E}_{x \sim p}\big[T(x)\big] - \mathbb{E}_{x' \sim q}\big[T(x')\big] \Big\}$$

<!--en:bb9ab86c-->
- **Discrepância Média Máxima (MMD; Gretton et al., 2012):** escolher $\mathcal{F}$ como a bola unitária de um RKHS com kernel definido positivo $k(x, x')$ (p. ex., RBF gaussiano $e^{-\|x - x'\|^2 / (2s^2)}$) produz uma distância quadrática em forma fechada sem exigir rede crítica:
  $$\mathrm{MMD}^2(p, q) = \mathbb{E}_{p,p}[k(x, \tilde{x})] + \mathbb{E}_{q,q}[k(x', \tilde{x}')] - 2\mathbb{E}_{p,q}[k(x, x')]$$

<!--en:02e91377-->
::: {.slide title="Distância de Wasserstein-1 e Críticos de Lipschitz"}

<!--en:d8b43afd-->
[Dualidade de Transporte Ótimo]{.kicker}

<!--en:539fbcd8-->
- **Dualidade de Kantorovich–Rubinstein:** restringir a classe testemunha $\mathcal{F}$ da IPM a **funções 1-Lipschitz** ($|T(x) - T(y)| \le \|x - y\|$) recupera a distância do transportador de terra $W_1(p, q)$.

<!--en:ba61fc73-->
- **Três mecanismos neurais de imposição:** recorte de pesos (restringe a capacidade), penalidade de gradiente nos raios da WGAN-GP (alvo bilateral de inclinação unitária cria barreira em $q = p$) e normalização espectral ($W \leftarrow W/\sigma_{\max}(W)$).

<!--en:d27f6b58-->
::: {.slide title="Complexidade Amostral em Altas Dimensões: MMD vs. W₁"}

<!--en:e192f361-->
[Armadilhas de Escala Estatística]{.kicker}

<!--en:fe432632-->
- **MMD de kernel fixo ($O(n^{-1/2})$ em qualquer dimensão):** o estimador U-estatístico não viesado `mmd2_unbiased` converge à taxa paramétrica $O(n^{-1/2})$ independentemente de $d_x$.

<!--en:1005b8a9-->
- **$W_1$ empírica ($O(n^{-1/d_x})$ para $d_x > 2$):** o transporte ótimo empírico exato sofre da maldição da dimensionalidade (Weed e Bach, 2019); a WGAN funciona na prática porque sua arquitetura neural suave atua como testemunha paramétrica.

<!--en:2e0aa962-->
- **Explosão de variância em $f$-GAN variacional:** no dual da KL direta, $e^{T^\star(x')-1} = p(x')/q(x')$ tem variância $\chi^2(p \,\|\, q)$, que pode divergir mesmo quando $D_{\textrm{KL}}(p \,\|\, q) < \infty$.

<!--en:2bdc7d7b-->
::: {.slide title="Inclinação da Divergência Populacional vs. Separação" layout="tight"}

<!--en:05498b2f-->
[Gradientes Longe dos Dados]{.kicker}

<!--en:a9f4b9f0-->
Comparar gaussianas 1D de variância unitária $p = \mathcal{N}(0, 1)$ e $q = \mathcal{N}(\mu, 1)$ ao longo da separação $\mu > 0$ mostra como cada divergência populacional responde quando as distribuições se separam:

<!--en:79ac491b-->
- **Wasserstein-1 ($W_1(p, q) = \mu$):** mantém derivada unitária constante $\frac{d}{d\mu}W_1 = 1$ em qualquer separação $\mu$.

<!--en:aba3f514-->
- **$\mathrm{MMD}^2$ com kernel gaussiano (largura de banda $s = 4$):**
  $$\mathrm{MMD}^2(\mu) = \frac{2s}{\sqrt{s^2 + 2}}\!\left(1 - \exp\!\left(-\frac{\mu^2}{2(s^2 + 2)}\right)\right)$$
  Sua inclinação atinge o pico em $\mu = \sqrt{s^2 + 2} \approx 4.2$ antes de decair na cauda gaussiana.

<!--en:d4bd543e-->
- **Jensen–Shannon $\mathrm{JS}(p, q)$:** sua inclinação cai de $0.20$ em $\mu = 1$ para $0.0013$ em $\mu = 7$ e $1.5 \times 10^{-22}$ em $\mu = 20$.

<!--en:3833196c-->
::: {.slide title="Geometria dos Críticos Ótimos em Suportes Disjuntos"}

<!--en:d618fbea-->
[Por Que Críticos Suaves Fornecem Gradientes]{.kicker}

<!--en:5dc8586a-->
- **Esquerda (crítico JS irrestrito $\log(p/q)$):** assume $+\infty$ em $\operatorname{supp}(p)$ e $-\infty$ em $\operatorname{supp}(q)$, com inclinação espacial nula em ambas as nuvens.

<!--en:cc11939a-->
- **Centro (potencial de Kantorovich de $W_1$):** uma rampa linear de inclinação unitária conectando $q$ a $p$, fornecendo um gradiente restaurador constante através da lacuna.

<!--en:46e988a7-->
- **Direita (testemunha da MMD $w(x) = \mathbb{E}_p[k(x, \cdot)] - \mathbb{E}_q[k(x, \cdot)]$):** uma diferença suave de saliências de kernel cuja cauda se inclina em direção a $p$ ao longo de distâncias comparáveis à largura de banda $s$.

<!--en:424bddb9-->
::: {.slide title="Implementando MMD e Penalidades de Gradiente da WGAN-GP" layout="tight"}

<!--en:8f069e89-->
[Primitivas de Código]{.kicker}

<!--en:a64ac00c-->
`mmd2_loss` soma kernels RBF sobre várias larguras de banda; `mmd2_median` define uma largura de banda como a distância mediana entre pares do minilote combinado:

<!--en:2fc319ff-->
::: {.slide title="Implementando MMD e Penalidades de Gradiente da WGAN-GP (cont.)" layout="tight"}

<!--en:8f069e89-2-->
[Primitivas de Código]{.kicker}

<!--en:11f31c51-->
`gradient_penalty` avalia a penalidade bilateral da WGAN-GP $(|D'(x)| - 1)^2$ ou a penalidade unilateral de Lipschitz $\max(0, |D'(x)| - 1)^2$ em interpolantes aleatórios $\tilde{x} = uX + (1 - u)X'$:

<!--en:7fa13243-->
::: {.slide title="Críticos Neurais Treinados a Partir de um Início Separado" layout="code"}

<!--en:eac50973-->
[Teoria vs. Prática Neural]{.kicker}

<!--en:2ba39704-->
Ajusta-se um gerador de posição 1D $q_\theta = \mathcal{N}(\theta, 1)$ ($x' = \theta + z$) partindo de $\theta_0 = 6.0$ até $p = \mathcal{N}(0, 1)$ usando o SGD simples em $\theta$ (para que os tamanhos de passo reflitam diretamente as magnitudes do gradiente) contra um crítico MLP ReLU de 2 camadas atualizado $5$ vezes por passo do gerador:

<!--en:c705792e-->
**Por que críticos neurais finitos se movem mesmo sob perdas logística e hinge:** embora o crítico hinge ótimo *irrestrito* $\operatorname{sign}(\lambda)$ seja plano em ambas as nuvens, um MLP ReLU finito interpola linearmente através da lacuna com inclinação $1.1\text{--}1.7$. Um gerador distante se move sempre que seu crítico treinado tem inclinação não nula em $x'$ **e** a perda do gerador não satura (`logistic, NS` chega antes do passo $400$; `logistic, sat.` estagna em $5.76$).

<!--en:d37035a3-->
::: {.slide title="Por Que a WGAN-GP Bilateral Ultrapassa o Alvo no Equilíbrio"}

<!--en:326ec756-->
[A Armadilha da Barreira de Inclinação Unitária]{.kicker}

<!--en:09522ae7-->
Ambas as variantes de $W_1$ puxam o gerador para $|\theta| < 0.5$ perto do passo $500$, mas toda execução bilateral `W1 + GP` ultrapassa o alvo em seguida ($|\theta| > 1.1$, chegando a $> 7$), enquanto toda execução unilateral `W1 + 1-sided GP` estabiliza a menos de $0.06$ da origem:

<!--en:0cef4424-->
- **A barreira na inclinação zero:** assim que $\theta$ cruza $0$, o crítico precisa inverter sua inclinação $D'$ de negativa para positiva. Como a penalidade bilateral $\gamma(|D'| - 1)^2$ cobra $\gamma$ em $D' = 0$, o crítico ou permanece preso no sinal antigo da inclinação (empurrando $\theta$ para fora) ou mata todas as unidades ReLU ocultas (`active = 0`).

<!--en:663fe114-->
- **Solução unilateral:** penalizar $\gamma\max(0, |D'| - 1)^2$ não cobra nada quando $|D'| \le 1$, permitindo que a inclinação do crítico atravesse livremente o zero conforme $q$ alcança $p$.

<!--en:2974f004-->
::: {.slide title="Comparando Cinco Objetivos em uma Mistura Gaussiana 2D" layout="tight"}

<!--en:0dddbda8-->
[Benchmark com Suportes Sobrepostos]{.kicker}

<!--en:f2c956ec-->
Quando o gerador inicial já se sobrepõe aos dados ($\mathrm{JS}(p, q_0) = 0.529$ nats na mistura gaussiana 2D de 3 componentes), comparam-se cinco objetivos ao longo de $6{,}000$ passos alternados em três sementes cada:

<!--en:b58391a0-->
- **Todos os cinco objetivos não saturantes convergem:** cada variante reduz $\mathrm{JS}(p, q_t)$ de $0.529$ nats para poucos milésimos de nat ou menos.

<!--en:77666b70-->
- **MMD direta com múltiplas larguras de banda ($s \in \{0.5, 1, 2\}$):** não precisa de rede crítica e atinge o ajuste final mais preciso ($0.0001$ nats).

<!--en:0ae626cc-->
- **Funções de ligação suaves vs. ligação em degrau da hinge:** logística, mínimos quadrados e hinge quadrática atingem todas $\le 0.0024$ nats, enquanto a ligação descontínua da hinge ($\operatorname{sign}\lambda$) estabiliza ligeiramente acima ($0.003\text{--}0.007$ nats).

<!--en:d14c936c-->
::: {.slide title="Comparando Cinco Objetivos em uma Mistura Gaussiana 2D (cont.)"}

<!--en:0dddbda8-2-->
[Benchmark com Suportes Sobrepostos]{.kicker}

<!--en:a5830157-->
Para cada objetivo e semente, a JS mediana nos últimos 2000 passos e os primeiros passos nos quais a JS cai abaixo de $0.1$ e $0.01$:

<!--en:4e166d4c-->
::: {.slide title="Teste de Conceitos: Divergências, Ligações e Críticos"}

<!--en:929b7671-->
[Teste de Conceitos]{.kicker}

<!--en:8c29a79f-->
Teste seu entendimento sobre objetivos adversários e métricas integrais de probabilidade:

<!--en:491bcea7-->
1. **Perda zero–um vs. KL direta:** a perda de classificação $0\text{--}1$ tem risco condicional de Bayes $L(\eta) = \min(\eta, 1 - \eta)$. Qual é sua lacuna de risco de Bayes $\Delta_\ell(p, q)$, e por que nenhuma perda de classificação simétrica não negativa pode avaliar a divergência KL direta $D_{\textrm{KL}}(p \,\|\, q)$?

<!--en:92b810a9-->
2. **Distância de pico do gradiente da MMD:** para gaussianas unitárias 1D $p = \mathcal{N}(0, 1)$ e $q = \mathcal{N}(\mu, 1)$ sob um kernel RBF gaussiano de largura de banda $s = 4$, em qual separação $\mu$ o gradiente $\frac{d}{d\mu}\mathrm{MMD}^2(p, q)$ é máximo?

<!--en:557b98b6-->
**Respostas:**

<!--en:88c853ef-->
1. $L(\frac{1}{2}) - \mathbb{E}_m[\min(\eta, 1 - \eta)]$ $= \frac{1}{2}\int |p - q|\,\frac{dx}{2}$ $= \mathbf{\frac{1}{2}\mathrm{TV}(p, q)}$ (metade da lacuna da hinge). Qualquer perda não negativa tem $L(\eta) \ge 0$, de modo que sua lacuna é limitada superiormente por $\Delta_\ell(p, q) \le L(\frac{1}{2}) < \infty$, enquanto $D_{\textrm{KL}}(p \,\|\, q)$ é ilimitada e assimétrica.

<!--en:4ea948b9-->
2. Diferenciar $1 - \exp(-\mu^2 / (2(s^2 + 2)))$ em relação a $\mu$ produz $\propto \mu\exp(-\mu^2 / (2(s^2 + 2)))$, que atinge o pico em $\mu = \sqrt{s^2 + 2} = \sqrt{18} \approx \mathbf{4.24}$.

<!--en:1dd86c36-->
::: {.slide title="Teste de Conceitos: Divergências, Ligações e Críticos (cont.)"}

<!--en:929b7671-2-->
[Teste de Conceitos]{.kicker}

<!--en:8c09a833-->
3. **Por que críticos hinge ainda movem um gerador separado:** no ótimo teórico $D^\star(x) = \operatorname{sign}(\lambda(x))$, o crítico hinge tem derivada $0$ em toda parte exceto na fronteira de decisão. Por que o crítico hinge treinado ainda conduziu $\theta_0 = 6 \to 0$?

<!--en:23db34b8-->
**Resposta:**

<!--en:0484d819-->
3. Uma rede ReLU linear por partes finita treinada com um número finito de passos não salta descontinuamente de $+1$ para $-1$; ela interpola linearmente através da lacuna entre as duas nuvens com inclinação $\approx 1.1\text{--}1.7$, e a perda linear do gerador $-D(x')$ transmite essa inclinação diretamente para $\theta$.

<!--en:015ad4df-->
::: {.slide title="Resumo: Objetivos Adversários e Divergências"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:4872bde4-->
| Família de objetivos | Perda / restrição do crítico | Discrepância populacional | Crítico ótimo $D^\star$ | Comportamento em suportes separados |

<!--en:67097a0a-->
| **Logística (não sat.)** | $\operatorname{softplus}(-D(x)) + \operatorname{softplus}(D(x'))$ | $\mathrm{JS}(p, q)$ ($G$ desce $2\,D_{\textrm{KL}}(m \,\|\, p)$) | $\lambda(x) = \log \frac{p(x)}{q(x)}$ | $\mathrm{JS}$ populacional satura; crítico neural + $w_{\textrm{ns}}$ move $G$ |

<!--en:b0b5722e-->
| **Mínimos quadrados (LSGAN)** | $\frac{1}{2}(D(x) - 1)^2 + \frac{1}{2}D(x')^2$ | $\frac{1}{8}\int \frac{(p - q)^2}{p + q}$ ($\frac{1}{4}\chi^2(p \,\|\, m)$) | $\sigma(\lambda(x)) = \frac{p(x)}{p(x) + q(x)}$ | Ligação limitada $\sigma(\lambda) \in (0, 1)$ achata longe nas caudas |

<!--en:879ac9d3-->
| **Hinge / hinge quadrática** | $\max(0, 1 - D(x)) + \max(0, 1 + D(x'))$ | $\mathrm{TV}(p, q)$ (ou $\chi^2(p \,\|\, m)$ para hinge quad.) | $\operatorname{sign}(\lambda(x))$ (ou $\tanh \frac{\lambda}{2}$) | Inclinação linear até $2/\kappa$ quando combinada com crítico $\kappa$-Lipschitz |

<!--en:8a648569-->
::: {.slide title="Resumo: Objetivos Adversários e Divergências (cont.)"}

<!--en:c5a222f8-2-->
[Principais Conclusões]{.kicker}

<!--en:4872bde4-2-->
| Família de objetivos | Perda / restrição do crítico | Discrepância populacional | Crítico ótimo $D^\star$ | Comportamento em suportes separados |

<!--en:5adb6d1a-->
| **Limite dual $f$-GAN** | $-\mathbb{E}_p[T(x)] + \mathbb{E}_q[f^*(T(x'))]$ | Qualquer $f$-divergência $D_f(p \,\|\, q)$ | $f'(p(x)/q(x))$ | Pode mirar a KL direta ($1 + \lambda$), mas com alta variância do estimador |

<!--en:f13db22c-->
| **MMD com kernel** | U-estatística em forma fechada (sem rede crítica) | $\mathrm{MMD}^2(p, q)$ na bola do RKHS | Testemunha $\mathbb{E}_p[k(x, \cdot)] - \mathbb{E}_q[k(x, \cdot)]$ | $O(n^{-1/2})$ em qualquer dimensão; inclinação forte até a largura de banda $s$ |

<!--en:a339ef3e-->
| **Wasserstein-1 ($W_1$)** | $\mathbb{E}_q[T(x')] - \mathbb{E}_p[T(x)]$ + reg. de Lipschitz | $W_1(p, q)$ (distância do transportador de terra) | Potencial de Kantorovich ($\|\nabla T^\star\| = 1$) | Inclinação unitária em todas as distâncias; GP bilateral ultrapassa em $q = p$ |
