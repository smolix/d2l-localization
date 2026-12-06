<!--en:168ab129-->
# Notação

<!--en:dbaf2a9a-->
Uma notação clara e consistente torna muito mais fácil conectar ideias matemáticas ao código ao longo de um livro que abrange álgebra linear, cálculo, probabilidade, otimização e arquiteturas neurais modernas. Em todo este livro, seguimos uma hierarquia tipográfica uniforme: letras minúsculas em itálico ($x$) denotam escalares, letras minúsculas em negrito ($\mathbf{x}$) denotam vetores, letras maiúsculas em negrito ($\mathbf{X}$) denotam matrizes, letras maiúsculas sem serifa ($\mathsf{X}$) denotam tensores de ordem superior, letras caligráficas ($\mathcal{X}$) denotam conjuntos e letras maiúsculas em itálico ($X$) denotam variáveis aleatórias.

<!--en:3a7674bd-->
Nas listas de referência abaixo, o artigo indefinido *“um”* (ou *“uma”*) indica uma convenção tipográfica geral (por exemplo, “$x$: um escalar” significa que letras minúsculas em itálico representam escalares em geral), enquanto o artigo definido *“o”* (ou *“a”*) indica um símbolo com um significado fixo específico, como “$\mathbb{R}$: o conjunto dos números reais”.

<!--en:38fc2576-->
Como o alfabeto é finito, algumas letras usuais carregam mais de um significado entre diferentes subáreas. Em todos os casos, a forma sintática e o contexto do símbolo eliminam a ambiguidade: por exemplo, a função sigmoide $\sigma(\cdot)$ recebe um argumento entre parênteses, um desvio padrão $\sigma_X$ traz uma variável aleatória em subscrito, um valor singular $\sigma_i(\mathbf{X})$ é indexado e aplicado a uma matriz, e o cronograma de ruído $\sigma_t$ de um modelo de difusão é indexado pelo tempo $t$. Assinalamos explicitamente abaixo eventuais ambiguidades. Capítulos que introduzem um vocabulário específico mais extenso também se abrem com uma tabela de notação dedicada, incluindo otimização (:numref:`tab_mdl-opt-notation`), teoria da informação (:numref:`tab_mdl-it-notation`), dinâmica (:numref:`tab_mdl-dyn-notation`), aprendizado por reforço (:numref:`tab_rl_notation`), redes adversariais generativas (:numref:`tab_gan_notation`) e modelos de difusão (:numref:`tab_diffusion-notation`). As seções finais deste capítulo resumem a notação central de diversos tópicos avançados.

<!--en:b543a219-->
## Objetos Numéricos

<!--en:1553b069-->
* $x$: um escalar

<!--en:6f7adca9-->
* $\mathbf{x}$: um vetor (por padrão, um vetor-coluna)

<!--en:9039f3bc-->
* $(x_1, \ldots, x_n)$: o vetor-coluna com elementos $x_1, \ldots, x_n$ escrito em linha; uma linha de matriz é escrita da mesma forma no texto corrido, como em “as linhas $(0, 1, 2)$ e $(3, 4, 5)$”

<!--en:c4155746-->
* $\mathbf{X}$: uma matriz

<!--en:5382b6c0-->
* $\mathsf{X}$: um tensor com mais de dois eixos

<!--en:a6b889b3-->
* $\mathbf{I}$: a matriz identidade de dimensão determinada pelo contexto (uma matriz quadrada com $1$ na diagonal principal e $0$ nas demais posições)

<!--en:8a2976ff-->
* $\mathbf{0}$, $\mathbf{1}$: os vetores compostos inteiramente por zeros e inteiramente por uns, de dimensão determinada pelo contexto

<!--en:e6f5ea3a-->
* $x_i$: o $i^\textrm{th}$ elemento do vetor $\mathbf{x}$

<!--en:fba12516-->
* $x_{ij}$, $[\mathbf{X}]_{i,j}$: o elemento da matriz $\mathbf{X}$ na linha $i$ e coluna $j$

<!--en:fcd1b3c7-->
## Teoria dos Conjuntos

<!--en:66d52d87-->
* $\mathcal{X}$: um conjunto

<!--en:53f0b6d2-->
* $\mathbb{R}$: o conjunto dos números reais

<!--en:0bb19b3c-->
* $\mathbb{R}^n$: o conjunto dos vetores reais $n$-dimensionais

<!--en:a77cb2f0-->
* $\mathbb{R}^{a\times b}$: o conjunto das matrizes reais com $a$ linhas e $b$ colunas

<!--en:2af64644-->
* $|\mathcal{X}|$: a cardinalidade (número de elementos) do conjunto $\mathcal{X}$

<!--en:add2aa69-->
* $\mathcal{A}\cup\mathcal{B}$: a união dos conjuntos $\mathcal{A}$ e $\mathcal{B}$

<!--en:288bba92-->
* $\mathcal{A}\cap\mathcal{B}$: a interseção dos conjuntos $\mathcal{A}$ e $\mathcal{B}$

<!--en:b3f689c6-->
* $\mathcal{A}\setminus\mathcal{B}$: a diferença de conjuntos (os elementos de $\mathcal{A}$ que não pertencem a $\mathcal{B}$)

<!--en:c7827ae0-->
## Funções e Operadores

<!--en:fb5d3c14-->
* $f(\cdot)$: uma função

<!--en:e82af5d0-->
* $\log(\cdot)$: o logaritmo natural (base $e$)

<!--en:d1fa7655-->
* $\log_2(\cdot)$: o logaritmo de base $2$

<!--en:102e2f62-->
* $\exp(\cdot)$: a função exponencial

<!--en:75fcc17d-->
* $\sigma(\cdot)$: a função sigmoide logística, $\sigma(x) = 1/(1 + e^{-x})$

<!--en:3108b61c-->
* $\mathrm{softmax}(\mathbf{o})$: o vetor softmax com elementos $\exp(o_i) / \sum_j \exp(o_j)$

<!--en:5be09752-->
* $\mathbf{1}(\cdot)$: a função indicadora, igual a $1$ quando seu argumento booleano é verdadeiro e $0$ caso contrário (distinguida do vetor de uns $\mathbf{1}$ por receber um argumento)

<!--en:734d3617-->
* $\operatorname{argmax}_x f(x)$, $\operatorname{argmin}_x f(x)$: um valor de $x$ que maximiza ou minimiza $f(x)$

<!--en:83e60b16-->
* $\sum$: somatório sobre uma coleção de elementos

<!--en:06207a7e-->
* $\prod$: produtório sobre uma coleção de elementos

<!--en:dcdf5e98-->
* $O(\cdot)$: uma cota superior assintótica a menos de um fator constante, como em um custo de $O(n^2)$ operações

<!--en:6fe9b800-->
* $\propto$: proporcional a (os dois membros diferem por um fator constante independente da variável de interesse)

<!--en:1a4dc64e-->
* $\stackrel{\textrm{def}}{=}$: igualdade por definição do símbolo no membro esquerdo

<!--en:24e95e8f-->
## Álgebra Linear

<!--en:2b69e940-->
* $(\cdot)^\top$: a transposta de um vetor ou matriz

<!--en:8e257c98-->
* $\mathbf{X}^{-1}$: a inversa da matriz quadrada $\mathbf{X}$

<!--en:f758a663-->
* $\mathbf{X}^{+}$: a pseudoinversa de Moore–Penrose da matriz $\mathbf{X}$

<!--en:8069dc7a-->
* $\langle \mathbf{x}, \mathbf{y} \rangle$: o produto interno (escalar) dos vetores $\mathbf{x}$ e $\mathbf{y}$, também escrito $\mathbf{x}^\top \mathbf{y}$

<!--en:cc0f7397-->
* $\odot$: o produto de Hadamard (elemento a elemento)

<!--en:2e0e7e5c-->
* $[\cdot, \cdot]$: concatenação de vetores ou matrizes

<!--en:f5af0971-->
* $\|\cdot\|_p$: a norma vetorial $\ell_p$

<!--en:b1629f49-->
* $\|\cdot\|$: a norma euclidiana ($\ell_2$)

<!--en:b6102a93-->
* $\|\mathbf{X}\|_2$: a norma espectral (de operador) da matriz $\mathbf{X}$, igual ao seu maior valor singular

<!--en:59374292-->
* $\|\mathbf{X}\|_F$: a norma de Frobenius da matriz $\mathbf{X}$, igual à norma $\ell_2$ de seus elementos

<!--en:c08cca10-->
* $\|\mathbf{X}\|_*$: a norma nuclear (de traço) da matriz $\mathbf{X}$, igual à soma de seus valores singulares

<!--en:83a161a4-->
* $\operatorname{diag}(\mathbf{x})$: a matriz diagonal com os elementos do vetor $\mathbf{x}$ em sua diagonal principal

<!--en:67f2c341-->
* $\operatorname{rank}\mathbf{X}$, $\operatorname{tr}\mathbf{X}$, $\det\mathbf{X}$: o posto, o traço e o determinante da matriz $\mathbf{X}$

<!--en:02170e28-->
* $\lambda_i$, $\lambda_{\max}(\mathbf{X})$: um autovalor de uma matriz quadrada e o maior autovalor de uma matriz simétrica $\mathbf{X}$

<!--en:e198b385-->
* $\sigma_i(\mathbf{X})$: o $i^\textrm{th}$ maior valor singular da matriz $\mathbf{X}$ (não confundir com a função sigmoide $\sigma(\cdot)$)

<!--en:26003fb6-->
* $\kappa(\mathbf{X})$: o número de condicionamento da matriz $\mathbf{X}$, igual à razão entre seu maior e seu menor valor singular não nulo

<!--en:6381befc-->
* $\rho(\mathbf{X})$: o raio espectral de uma matriz quadrada $\mathbf{X}$, igual ao maior valor absoluto (módulo) entre seus autovalores (não confundir com o coeficiente de correlação $\rho(X, Y)$ abaixo)

<!--en:c322f183-->
* $\mathbf{X}\succeq 0$, $\mathbf{X}\succ 0$: a matriz simétrica $\mathbf{X}$ é semidefinida positiva ($\mathbf{X}\succeq 0$) ou definida positiva ($\mathbf{X}\succ 0$)

<!--en:60cfb36d-->
## Cálculo

<!--en:bdb91049-->
* $\frac{dy}{dx}$, $f'(x)$: a derivada de $y$ em relação a $x$ e a derivada de $f$ avaliada em $x$

<!--en:f952525c-->
* $\frac{\partial y}{\partial x}$: a derivada parcial de $y$ em relação a $x$

<!--en:dcee0dfb-->
* $\nabla_{\mathbf{x}} y$: o gradiente do escalar $y$ em relação ao vetor $\mathbf{x}$

<!--en:33e03308-->
* $\mathbf{J}$, $\frac{\partial \mathbf{f}}{\partial \mathbf{x}}$: a matriz jacobiana da função vetorial $\mathbf{f}$ em relação a $\mathbf{x}$

<!--en:fb49d508-->
* $\nabla^2 f$: a matriz hessiana de $f$, contendo suas derivadas parciais de segunda ordem

<!--en:36e0899e-->
* $\nabla \cdot \mathbf{f}$, $\Delta f$: o divergente do campo vetorial $\mathbf{f}$ e o laplaciano da função escalar $f$

<!--en:8785498d-->
* $\int_a^b f(x) \,dx$: a integral definida de $f$ de $a$ até $b$ em relação a $x$

<!--en:7704e7ef-->
* $\int f(x) \,dx$: a integral indefinida (antiderivada) de $f$ em relação a $x$

<!--en:41832806-->
## Probabilidade e Teoria da Informação

<!--en:f4e1706c-->
* $X$: uma variável aleatória

<!--en:ff5c8c1d-->
* $P$: uma distribuição de probabilidade

<!--en:7c064ec6-->
* $X \sim P$: a variável aleatória $X$ segue a distribuição $P$

<!--en:23431f0e-->
* $P(X=x)$: a probabilidade atribuída ao evento em que a variável aleatória $X$ assume o valor $x$

<!--en:3e1deb21-->
* $P(X \mid Y)$: a distribuição de probabilidade condicional de $X$ dado $Y$

<!--en:e56da4d5-->
* $p(\cdot)$: uma função densidade de probabilidade (FDP) ou função massa de probabilidade (FMP) associada à distribuição $P$

<!--en:c24c492c-->
* $\mathbb{E}[X]$: a esperança da variável aleatória $X$

<!--en:ea850fe5-->
* $\mathbb{E}_{x \sim P}[f(x)]$: a esperança de $f(x)$ quando $x$ é amostrado da distribuição $P$

<!--en:cf0c9ffa-->
* $X \perp Y$: as variáveis aleatórias $X$ e $Y$ são estatisticamente independentes

<!--en:a55dcb48-->
* $X \perp Y \mid Z$: as variáveis aleatórias $X$ e $Y$ são condicionalmente independentes dado $Z$

<!--en:3fcde23b-->
* $\sigma$, $\sigma_X$: um desvio padrão em geral e o desvio padrão da variável aleatória $X$ em particular

<!--en:ffbcd637-->
* $\textrm{Var}(X)$: a variância da variável aleatória $X$, igual a $\sigma^2_X$

<!--en:b0dc3197-->
* $\textrm{Cov}(X, Y)$: a covariância das variáveis aleatórias $X$ e $Y$

<!--en:c0c96095-->
* $\boldsymbol{\Sigma}$: uma matriz de covariância

<!--en:5956b357-->
* $\rho(X, Y)$: o coeficiente de correlação de Pearson entre $X$ e $Y$, igual a $\frac{\textrm{Cov}(X, Y)}{\sigma_X \sigma_Y}$

<!--en:c7936b1c-->
* $\mathcal{N}(\mu, \sigma^2)$: a distribuição gaussiana (normal) univariada com média $\mu$ e variância $\sigma^2$; $\mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$ denota sua forma multivariada

<!--en:72798c23-->
* $H(X)$, $h(X)$: a entropia de Shannon de uma variável aleatória discreta $X$ e a entropia diferencial de uma variável aleatória contínua $X$

<!--en:b99715fd-->
* $I(X; Y)$: a informação mútua entre as variáveis aleatórias $X$ e $Y$

<!--en:0509fe36-->
* $D_{\textrm{KL}}(P\|Q)$: a divergência de Kullback–Leibler (KL) (entropia relativa) da distribuição $P$ para a distribuição $Q$

<!--en:1927e1b8-->
## Dados, Modelos e Treinamento

<!--en:a07a11bd-->
* $n$: o número de exemplos em um conjunto de dados

<!--en:03fa9b0e-->
* $d$: o número de características de entrada (dimensionalidade de um exemplo)

<!--en:16ce3abd-->
* $\mathbf{x}^{(i)}$, $y^{(i)}$: o vetor de características e o rótulo-alvo do $i^\textrm{th}$ exemplo

<!--en:0107d01d-->
* $\mathcal{D}$: um conjunto de dados, como $\{(\mathbf{x}^{(i)}, y^{(i)})\}_{i=1}^n$

<!--en:75138db0-->
* $\mathbf{X} \in \mathbb{R}^{n \times d}$: uma matriz de projeto ou matriz de minilote, organizada com um exemplo por linha

<!--en:7a656ac6-->
* $\mathcal{B}$: um minilote de exemplos, de tamanho $|\mathcal{B}|$

<!--en:c096f8d5-->
* $\hat{y}$: a previsão de um modelo para o alvo $y$

<!--en:63bf8d44-->
* $\mathbf{w}$, $b$: o vetor de pesos e o viés escalar de um modelo linear

<!--en:288190d2-->
* $\mathbf{W}^{(\ell)}$, $\mathbf{b}^{(\ell)}$: a matriz de pesos e o vetor de vieses da camada $\ell$, como em $\mathbf{W}^{(1)}$

<!--en:18bbe889-->
* $\theta$, $\boldsymbol{\theta}$: os parâmetros de um modelo (escritos em negrito $\boldsymbol{\theta}$ quando reunidos em um único vetor)

<!--en:e3d2f287-->
* $l$, $\ell$: uma função de perda por exemplo

<!--en:c50e10e7-->
* $L$: a perda empírica promediada sobre um conjunto de dados ou minilote

<!--en:bcd6dd8e-->
* $\eta$: a taxa de aprendizado (tamanho de passo) de um otimizador baseado em gradiente

<!--en:08a8c7c8-->
* $\lambda$: a intensidade de regularização de uma penalidade de decaimento de pesos $\ell_2$, $\frac{\lambda}{2}\|\mathbf{w}\|^2$

<!--en:77407414-->
* $t$, $T$: um passo de tempo discreto ou contínuo $t$ e o comprimento total $T$ de uma sequência

<!--en:6bdec9b0-->
* $\mathbf{x}_t$, $\mathbf{h}_t$: a entrada e o estado oculto no passo de tempo $t$

<!--en:8eac3302-->
## Atenção e Transformers

<!--en:f1492a82-->
Estes símbolos são introduzidos no :numref:`chap_attention` e utilizados ao longo do :numref:`chap_transformers` e dos capítulos que se apoiam nele.

<!--en:e1817408-->
* $\mathbf{q}$, $\mathbf{k}_i$, $\mathbf{v}_i$: um vetor de consulta e os vetores de chave e de valor do item $i$ (:numref:`sec_queries-keys-values`)

<!--en:0dc2f7fe-->
* $a(\mathbf{q}, \mathbf{k})$: uma função de pontuação de atenção, como $\mathbf{q}^\top \mathbf{k} / \sqrt{d}$ na atenção por produto escalar escalonado

<!--en:80c27aca-->
* $\alpha(\mathbf{q}, \mathbf{k}_i)$: o peso de atenção atribuído à chave $i$, obtido aplicando a função softmax às pontuações de todas as chaves

<!--en:53bf7480-->
* $\mathbf{Q}$, $\mathbf{K}$, $\mathbf{V}$: as matrizes empilhadas de $n$ consultas, $m$ chaves e $m$ valores (um por linha), que a atenção por produto escalar escalonado leva em $\mathrm{softmax}(\mathbf{Q}\mathbf{K}^\top / \sqrt{d})\,\mathbf{V}$ (:numref:`sec_attention-scoring-functions`)

<!--en:f54ed6a4-->
* $d$, $d_v$: a dimensão (largura) das consultas e chaves ($d$) e dos valores ($d_v$)

<!--en:3c50e9f1-->
* $H$, $d_h$: o número de cabeças de atenção e a dimensão por cabeça, $d_h = d/H$ (:numref:`sec_multihead-attention`)

<!--en:c58b3d4a-->
## Modelos de Espaço de Estados

<!--en:a2a7e4cc-->
Estes símbolos são introduzidos no :numref:`chap_modern_rnn`.

<!--en:5c0964d0-->
* $\mathbf{A}$, $\mathbf{B}$, $\mathbf{C}$, $D$: a matriz de transição de estado, a projeção de entrada, a leitura de saída e o termo de passagem direta (atalho) de um modelo de espaço de estados (:numref:`subsec_state-space`)

<!--en:b0759425-->
* $N$: a dimensão do estado latente por canal

<!--en:403dc13d-->
* $\lambda_n$: o $n^\textrm{th}$ elemento diagonal (taxa) de uma matriz de estado diagonal, cuja componente de estado correspondente decai por $e^{\Delta \lambda_n}$ a cada passo

<!--en:e3625723-->
* $\Delta$, $\Delta_t$: o passo de discretização (:numref:`subsec_zoh`) e sua contrapartida dependente da entrada (seletiva) no Mamba (:numref:`sec_mamba`)

<!--en:c55e8f68-->
* $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$: um estado recorrente matricial atualizado por produtos externos $\mathbf{v}_t \mathbf{k}_t^\top$ e lido com uma consulta $\mathbf{q}_t$ (:numref:`sec_matrix-state`); aqui a dimensão das chaves é escrita $d_k$ ao lado da dimensão dos valores $d_v$

<!--en:34b5c20e-->
* $\beta_t$: a intensidade de escrita (taxa de aprendizado) da regra de atualização delta (:numref:`sec_deltanet`)

<!--en:cbe6efec-->
## Aprendizado por Reforço

<!--en:c96e7fff-->
Estes símbolos são utilizados ao longo do :numref:`chap_reinforcement_learning` e do :numref:`chap_deep_rl`; a :numref:`tab_rl_notation` apresenta uma listagem completa junto com a seção onde cada símbolo é definido.

<!--en:599d1165-->
* $\mathcal{S}$, $\mathcal{A}$: o espaço de estados e o espaço de ações

<!--en:001349d1-->
* $s_t$, $a_t$, $r_t$: o estado, a ação e a recompensa escalar no passo de tempo $t$

<!--en:44054002-->
* $P(s' \mid s, a)$: o núcleo de transição de Markov que fornece a probabilidade de transitar para o estado $s'$ a partir do estado $s$ sob a ação $a$

<!--en:06cd841a-->
* $r(s, a)$: a recompensa imediata esperada ao tomar a ação $a$ no estado $s$

<!--en:279ca80d-->
* $\gamma$: o fator de desconto, $\gamma \in [0, 1)$

<!--en:21544d8c-->
* $\tau$, $R(\tau)$: uma trajetória $(s_0, a_0, r_0, s_1, \ldots)$ e seu retorno descontado $R(\tau) = \sum_t \gamma^t r_t$

<!--en:ac408b2c-->
* $\pi(a \mid s)$: uma política estocástica que fornece a probabilidade de selecionar a ação $a$ no estado $s$; para uma política determinística, $\pi(s)$ denota a ação escolhida

<!--en:5f6b338a-->
* $\pi_\theta$, $J(\theta)$: uma política parametrizada com parâmetros $\theta$ e seu retorno descontado esperado

<!--en:2e31653a-->
* $V^\pi(s)$, $Q^\pi(s, a)$: as funções valor de estado e valor de ação sob a política $\pi$ (o retorno esperado partindo do estado $s$ e partindo do estado $s$ após tomar a ação $a$)

<!--en:a7e33bab-->
* $V^*$, $Q^*$: as funções valor de estado e valor de ação ótimas

<!--en:32e96a75-->
* $A^\pi(s, a)$: a função vantagem, $A^\pi(s, a) = Q^\pi(s, a) - V^\pi(s)$

<!--en:dc80fa03-->
* $\delta_t$: o erro de diferença temporal (TD) no passo $t$

<!--en:c3a2bb6c-->
* $\epsilon$: a probabilidade de exploração na seleção de ações $\epsilon$-gulosa

<!--en:f351aaeb-->
## Redes Adversariais Generativas

<!--en:f1166b6a-->
Estes símbolos pertencem ao :numref:`chap_gans`; a :numref:`tab_gan_notation` lista cada símbolo junto com a seção que o define e alternativas comuns na literatura.

<!--en:4bbfd87f-->
* $p$, $q$, $m$: a densidade verdadeira dos dados, a densidade do modelo gerador e sua mistura igualitária $m = \tfrac12(p + q)$

<!--en:823ac510-->
* $x \sim p$, $x' \sim q$: uma amostra real sorteada da distribuição dos dados e uma amostra sintética sorteada do gerador

<!--en:4d71ce16-->
* $y$: o rótulo binário de origem de uma amostra ($y = 1$ para dados reais e $y = 0$ para amostras geradas)

<!--en:e87417c0-->
* $z$, $G$: a variável de ruído latente e a rede geradora, produzindo $x' = G(z)$

<!--en:36103bee-->
* $D$: o logit de autenticidade do crítico (ou discriminador), de modo que $\sigma(D(x))$ representa a probabilidade estimada de que a amostra $x$ seja real

<!--en:08d42f7f-->
* $V$: a função valor do jogo minimax de perda logarítmica

<!--en:e8ec8891-->
* $\rho = p/q$, $\lambda = \log \rho$: a razão de verossimilhanças (razão de densidades) e o logaritmo da razão de densidades

<!--en:20f2df45-->
* $\eta = p/(p + q)$: a probabilidade posterior de classe ótima de Bayes de que uma amostra seja real (observe que, no :numref:`chap_gans`, o tamanho de passo do otimizador é escrito $h$ em vez de $\eta$)

<!--en:180c1813-->
* $f$, $D_f$: uma função geradora de divergência e sua $f$-divergência

<!--en:2d61659e-->
* $\Phi$, $d_{\mathrm{Rp}}$: a função objetivo de pareamento (relativística) e seu valor no crítico ótimo

<!--en:f0ad3ecb-->
* $\gamma$, $R_1$, $R_2$: o peso da penalidade de gradiente e as penalidades de gradiente centradas em zero avaliadas nos dados reais ($R_1$) e nas amostras geradas ($R_2$)

<!--en:29b79ea9-->
* $c$: uma variável de condicionamento, como um rótulo de classe ou um prompt textual

<!--en:f23c6307-->
## Modelos de Difusão

<!--en:03ec2647-->
Estes símbolos pertencem ao :numref:`chap_diffusion` e seguem as convenções do :numref:`chap_mdl-dynamics` (:numref:`tab_mdl-dyn-notation`). Em todo este livro, adotamos uma única direção de tempo unificada: dados limpos residem em $t = 0$, ruído puro reside em $t = 1$, e amostradores generativos integram para trás de $t = 1$ até $t = 0$. (Observe que alguns artigos sobre correspondência de fluxo invertem essa convenção; veja a :numref:`sec_diffusion-gaussian-paths`.) O capítulo reúne seus símbolos, juntamente com as notações empregadas nos artigos, na :numref:`tab_diffusion-notation`.

<!--en:4467f835-->
* $\mathbf{x}_0$, $\boldsymbol{\epsilon}$: um ponto de dados limpo e um vetor independente de ruído gaussiano padrão, $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$

<!--en:e2a8f576-->
* $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol{\epsilon}$: o estado ruidoso no instante $t \in [0, 1]$ ao longo de um caminho gaussiano de probabilidade

<!--en:cafaa6cb-->
* $\alpha_t$, $\sigma_t$: os coeficientes do cronograma de sinal e de ruído ao longo do caminho (distintos de uma taxa de aprendizado ou do desvio padrão dos dados)

<!--en:65ffe1b2-->
* $\bar\alpha_t = \alpha_t^2$, $\beta(t)$: o coeficiente quadrático do sinal no caminho com preservação de variância e sua taxa (:numref:`sec_diffusion-gaussian-paths`)

<!--en:fe3627af-->
* $k$, $T$, $\beta_k$: um passo da cadeia DDPM, o número de passos e a variância adicionada no passo $k$ (:numref:`sec_diffusion-gaussian-paths`)

<!--en:1806198a-->
* $\lambda_t = \log(\alpha_t^2 / \sigma_t^2)$: o logaritmo da razão sinal-ruído (log-SNR), que decresce monotonicamente de $+\infty$ nos dados limpos ($t=0$) até $-\infty$ no ruído puro ($t=1$)

<!--en:83b101f7-->
* $p_t$, $\nabla \log p_t$: a densidade marginal de $\mathbf{x}_t$ no instante $t$ e sua função escore

<!--en:871a4b2a-->
* $\hat{\mathbf{x}}_0$, $\hat{\boldsymbol{\epsilon}}$: as esperanças posteriores $\mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$ e $\mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_t]$ previstas por uma rede de remoção de ruído

<!--en:3d2c85b6-->
* $\mathbf{u}_t$, $\mathbf{u}_{\boldsymbol{\theta}}$, $\hat{\mathbf{u}}$: o campo de velocidades do fluxo de probabilidade que transporta amostras ao longo do caminho, uma rede neural parametrizada por $\boldsymbol{\theta}$ treinada para aproximá-lo e a velocidade prevista por essa rede

<!--en:1a3753de-->
* $\bar{\mathbf{x}} = \mathbf{x}_t / \alpha_t$, $\bar\sigma = \sigma_t / \alpha_t$: as coordenadas nas quais todo caminho gaussiano escreve-se $\bar{\mathbf{x}} = \mathbf{x}_0 + \bar\sigma \boldsymbol{\epsilon}$ e nas quais os amostradores executam seus passos (:numref:`sec_diffusion-integration`); aqui a barra significa divisão por $\alpha_t$, e não o quadrado que ela denota em $\bar\alpha_t = \alpha_t^2$

<!--en:90803d42-->
* $\mathbf{v} = \alpha_t \boldsymbol{\epsilon} - \sigma_t \mathbf{x}_0$: o vetor-alvo na predição de $\mathbf{v}$ (:numref:`sec_diffusion-gaussian-paths`)

<!--en:ee4944bd-->
* $\tilde{\mathbf{u}}$: o campo de velocidades com orientação livre de classificador (:numref:`subsec_diffusion-images-guided`)

<!--en:853446e5-->
* $\bar{\mathbf{u}}(\mathbf{x}_t, s, t)$, $\mathbf{u}_{\textrm{ref}}$: a velocidade média entre os instantes $t$ e $s$ e a velocidade de referência (seja a previsão $\hat{\mathbf{u}}$ de um modelo professor, seja a velocidade condicional $\boldsymbol{\epsilon} - \mathbf{x}_0$) usada em perdas de destilação em poucos passos (:numref:`sec_diffusion-few-step`)

<!--en:0c6982e3-->
* $c$, $\gamma$: um sinal de condicionamento e a escala de orientação (:numref:`subsec_diffusion-images-guided`)

<!--en:75498650-->
[Discussões](https://d2l.discourse.group/t/25)
