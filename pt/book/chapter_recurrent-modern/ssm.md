<!--en:e79c11de-->
# Modelos de Espaço de Estados

<!--en:2ee9485f-->
Quanto tempo uma memória deve durar? O sujeito de uma frase importa por algumas palavras, o tópico de um parágrafo por algumas centenas e a identidade de um personagem de romance ao longo do livro inteiro. Em princípio, a minGRU da :numref:`sec_linear-recurrence` pode aprender qualquer uma dessas escalas de tempo, mas suas portas começam perto de $\sigma(0) = 1/2$ (meia-vida de um passo). Reter um símbolo por 1000 passos exige um decaimento próximo de $0.999$ (meia-vida de 693 passos), e um gradiente retropropagado por 1000 passos através de decaimentos iniciais de $1/2$ encolhe por $2^{-1000}$, sofrendo underflow para zero em precisão simples. Tampouco uma inicialização uniforme das portas oferece desde o início a cada canal um banco diversificado de escalas de tempo.

<!--en:74f4035f-->
Sistemas dinâmicos em tempo contínuo fornecem uma parametrização natural para decaimentos em múltiplas escalas de tempo. Um *modelo de espaço de estados* (SSM) trata a memória de cada canal como um banco de equações diferenciais lineares em tempo contínuo com taxas distintas de decaimento, amostrado com tamanho de passo discreto $\Delta$. Discretizar o sistema produz uma recorrência linear cujo decaimento por passo é determinado pelo produto entre uma taxa de estado e um tamanho de passo do canal — permitindo inicializar um amplo espectro de meias-vidas antes do início do treinamento, dotar cada canal de $N$ escalas de tempo simultaneamente e avaliar dinâmicas invariantes no tempo em paralelo como uma convolução causal via a FFT. A seguir, deduzimos a discretização exata por retenção de ordem zero, implementamos a camada diagonal S4D de :citet:`Gu.Gupta.Goel.Re.2022` e testamos na recuperação com atraso de 1000 passos se a inicialização em múltiplas escalas de tempo é o ingrediente decisivo para a memória de longo alcance.

<!--en:3e48283b-->
## Do Tempo Contínuo a uma Recorrência

<!--en:527c09ea-->
### Dinâmica em Tempo Contínuo

<!--en:e642048b-->
Comece com um estado escalar $h(t)$ que decai à taxa $\lambda$ enquanto é excitado por um sinal de entrada $x(t)$:

<!--en:6c79490d-->
Com $x(t) = 0$, a solução é $h(t) = e^{\lambda t} h(0)$. A estabilidade exige $\lambda < 0$, de modo que $h(t)$ decaia exponencialmente (em $\lambda = -1$, resta uma fração $e^{-1} \approx 0.37$ após uma unidade de tempo contínuo), ao passo que $\lambda > 0$ cresce ilimitadamente. De modo crucial, $\lambda$ é uma taxa de decaimento *por unidade de tempo*, e não por passo de token.

<!--en:99e10c8a-->
Um *modelo de espaço de estados* (SSM) generaliza a :eqref:`eq_ssm_scalar` para um vetor de estado $N$-dimensional $\mathbf{h}(t) \in \mathbb{R}^N$ excitado por uma entrada escalar $x(t)$ e projetado em uma saída escalar $y(t)$:

<!--en:f3fe1487-->
em que $\mathbf{B} \in \mathbb{R}^N$ projeta a entrada no estado, a *matriz de estado* $\mathbf{A} \in \mathbb{R}^{N \times N}$ evolui o estado, $\mathbf{C} \in \mathbb{R}^{1 \times N}$ realiza a leitura e $D \in \mathbb{R}$ é uma conexão direta de atalho.

<!--en:2ff4dddd-->
Restringimos $\mathbf{A} = \textrm{diag}(\lambda_1, \ldots, \lambda_N)$ a ser diagonal, reduzindo a :eqref:`eq_ssm_cont` a $N$ cópias independentes da :eqref:`eq_ssm_scalar` evoluindo às taxas $\lambda_1, \ldots, \lambda_N$ e combinadas linearmente por $\mathbf{C}$. Enquanto uma $\mathbf{A}$ densa custa $O(N^2)$ por passo e $O(N^3)$ por combinação de varredura associativa, uma $\mathbf{A}$ diagonal custa $O(N)$ operações escalares. Sobre os números complexos, quase toda matriz é diagonalizável e $\mathbf{B}, \mathbf{C}$ absorvem a mudança de base de autovetores, de modo que a estrutura diagonal quase não sacrifica poder expressivo :cite:`Gu.Gupta.Goel.Re.2022`. Usar taxas *reais* $\lambda_n < 0$ abre mão de modos oscilatórios ($\lambda = -\alpha + i\omega$, explorados nos exercícios) em troca de aritmética puramente real.

<!--en:53018e88-->
Uma camada SSM processa uma sequência de entrada $d$-dimensional executando um desses sistemas de $N$ estados de forma independente por coordenada (*canal*), resultando em um estado total de camada com $d \times N$ números — $N$ vezes maior que uma minGRU de largura $d$.

<!--en:4dd71554-->
### Discretização

<!--en:964492d5-->
Para aplicar a :eqref:`eq_ssm_cont` a uma sequência discreta de tokens, amostramos o sistema em intervalos de tamanho de passo $\Delta$, de modo que o passo $t$ corresponda ao instante contínuo $t\Delta$. Manter a entrada constante igual a $x_t$ ao longo do intervalo $((t-1)\Delta, t\Delta]$ (a hipótese de *retenção de ordem zero*, ou ZOH) permite integrar a :eqref:`eq_ssm_scalar` exatamente. Como $\frac{\textrm{d}}{\textrm{d}t}(h + x_t/\lambda) = \lambda(h + x_t/\lambda)$, o estado deslocado $h + x_t/\lambda$ decai por $e^{\Delta\lambda}$ ao longo de um passo: $h_t + x_t/\lambda = e^{\Delta\lambda}(h_{t-1} + x_t/\lambda)$. Rearranjando os termos, obtemos a recorrência linear discreta exata:

<!--en:7e0658bd-->
Quando $\lambda = -1$, temos $\bar{b} = 1 - \bar{a}$, de modo que a :eqref:`eq_zoh` torna-se a combinação convexa $h_t = \bar{a}\, h_{t-1} + (1 - \bar{a})\, x_t$, idêntica à atualização da GRU mínima (:numref:`subsec_mingru`) com $\bar{a} = e^{-\Delta}$ atuando como porta de atualização. O tamanho de passo $\Delta$ controla diretamente o alcance da memória: em $\lambda = -1$, $\Delta = 0.01$ resulta em $\bar{a} = 0.990$ (meia-vida de 69 passos), $\Delta = 0.1$ resulta em $\bar{a} = 0.905$ (meia-vida de 7 passos) e $\Delta = 1$ resulta em $\bar{a} = 0.37$.

<!--en:3b561892-->
Parametrizar $\lambda = -e^\theta < 0$ e $\Delta > 0$ garante $\bar{a} = e^{\Delta\lambda} \in (0, 1)$, tal como uma porta sigmoide. A novidade reside na estrutura fatorada da meia-vida $\ln 2 / (\Delta|\lambda|)$ (:numref:`fig_ssm_discretization`): as $N$ taxas $\lambda_1, \ldots, \lambda_N$ distribuem os estados de um canal por escalas de tempo relativas distintas, enquanto o único tamanho de passo do canal $\Delta$ dilata ou comprime todas as $N$ escalas de tempo em conjunto.

<!--en:ef08f5bb-->
![A retenção de ordem zero transforma uma taxa real $\lambda < 0$ em um decaimento por passo $\bar{a} = e^{-\Delta|\lambda|}$, que depende apenas do produto $\Delta|\lambda|$. Os rótulos indicam a meia-vida em passos, $\ln 2 / (\Delta|\lambda|)$. A faixa sombreada corresponde ao intervalo coberto pela inicialização do S4D, com $\Delta$ entre 0.001 e 0.1 e $|\lambda|$ entre 1 e 16.](../img/mdl-modernrnn-discretization.svg)

<!--en:a8e4daf6-->
Para uma $\mathbf{A}$ diagonal, a ZOH aplica-se elemento a elemento: $\bar{a}_n = e^{\Delta \lambda_n}$ e $\bar{b}_n = (e^{\Delta \lambda_n} - 1) b_n / \lambda_n$ (calculado via `expm1` para evitar cancelamento catastrófico quando $\Delta\lambda_n$ é pequeno; para a exponencial matricial densa $\bar{\mathbf{A}} = e^{\Delta\mathbf{A}}$, veja a :numref:`subsec_mdl-ode-driven-linear`).

<!--en:775ff312-->
O S4D de valores reais inicializa $\lambda_n = -n$ para $n = 1, \ldots, N$ (a diagonal da matriz de projeção de Legendre do HiPPO :cite:`Gu.Dao.Ermon.ea.2020`) e sorteia o tamanho de passo $\Delta$ de cada canal de forma log-uniforme em $[0.001, 0.1]$. Com $N = 16$, as meias-vidas iniciais cobrem desde menos de meio passo ($\Delta = 0.1, \lambda = -16$) até 693 passos ($\Delta = 0.001, \lambda = -1$), preenchendo a faixa sombreada da :numref:`fig_ssm_discretization` antes mesmo do primeiro passo de gradiente.

<!--en:cce5006f-->
### A Forma Convolucional

<!--en:b85c3a7c-->
Quando $\bar{a}_n$, $\bar{b}_n$ e $\mathbf{C}$ não variam com a posição do token $t$, o sistema é *linear invariante no tempo* (LTI). Desenrolar a :eqref:`eq_zoh` a partir de $\mathbf{h}_0 = \mathbf{0}$ mostra que o estado $n$ acumula $\sum_{k \ge 0} \bar{a}_n^k \bar{b}_n x_{t-k}$, e a leitura $\mathbf{C}$ soma os $N$ estados em uma única *convolução causal*:

<!--en:119e6caa-->
A resposta ao impulso de cada canal $\mathbf{K} = (K_0, K_1, \ldots)$ é uma combinação linear de $N$ exponenciais decrescentes. Um SSM invariante no tempo admite, portanto, três visões equivalentes (:numref:`fig_ssm_views`):

<!--en:bed05dd0-->
1. **EDO em tempo contínuo**, em que os parâmetros especificam taxas e tamanhos de passo;

<!--en:1fc07a07-->
2. **Recorrência discreta**, usada durante a geração autorregressiva com tempo e estado $O(1)$ por token;

<!--en:51f52739-->
3. **Convolução causal**, avaliada ao longo de todas as $T$ posições de treinamento com trabalho $O(T \log T)$ via a Transformada Rápida de Fourier (FFT). O S4 :cite:`Gu.Goel.Re.2022` usou essa visão convolucional para resolver o benchmark Path-X de 16 384 passos. Note que a visão convolucional exige dinâmica invariante no tempo, ao passo que a varredura paralela da :numref:`sec_linear-recurrence` funciona mesmo quando os decaimentos variam por token.

<!--en:615bdadf-->
![Três formas de um mesmo modelo de espaço de estados. Esquerda: o estado em tempo contínuo responde a um pulso de entrada. Centro: o sistema discretizado é uma recorrência linear, um passo por token. Direita: desenrolado, o mesmo sistema é uma convolução causal cujo kernel é a resposta a um único pulso.](../img/mdl-modernrnn-ssm-views.svg)

<!--en:fce48777-->
### Escalas de Tempo e Kernels Aprendidos

<!--en:f87a2adf-->
O que um SSM diagonal de múltiplos estados acrescenta além de ajustar os vieses iniciais das portas de uma minGRU para reproduzir os decaimentos do S4D? Primeiro, o único tamanho de passo $\Delta$ por canal reescalona todas as $N$ escalas de tempo em conjunto, o que a :numref:`sec_mamba` tornará dependente da entrada. Segundo, combinar $N$ estados por meio da leitura $\mathbf{C}$ permite a cada canal moldar um kernel convolucional $K_k = \sum_{n=1}^N c_n \bar{a}_n^k \bar{b}_n$ que é uma soma de $N$ exponenciais em vez de um único decaimento monótono.

<!--en:cb864c26-->
Quão bem $N$ exponenciais reais conseguem aproximar um kernel de atraso não monótono? Suponha que um canal precise ler a entrada de 20 passos atrás: seja um pico agudo ($K_{20} = 1$, zero nas demais posições), seja um relevo gaussiano suave em torno da defasagem 20. Um único estado ($N = 1$) atinge sempre o máximo na defasagem $0$. A seguir, ajustamos por mínimos quadrados os pesos de leitura $\mathbf{c}$ de $N \in \{1, 4, 16\}$ estados (nas taxas do S4D $\lambda_n = -n$ e com $\Delta = 0.05$ fixo) e inspecionamos tanto o erro residual relativo $\|\mathbf{K} - \textrm{target}\| / \|\textrm{target}\|$ quanto a magnitude dos pesos de leitura necessários $|\mathbf{c}|_\infty$.

<!--en:6c5e8e17-->
Com $N = 1$, o kernel tem pico na defasagem 0 e erra ambos os alvos. Com $N = 16$, o pico desloca-se para a defasagem 20 e ajusta o relevo suave com erro relativo de 0.03, enquanto o pico agudo permanece mal aproximado (erro de 0.89). Observe `|c|`, contudo: alcançar esse ajuste com exponenciais reais requer pesos de leitura da ordem de $10^{11}$ com sinais alternados que quase se cancelam, porque exponenciais reais $e^{-n\Delta k}$ são severamente mal condicionadas como base. A descida de gradiente partindo de pesos de ordem um não consegue atingir semelhante cancelamento, de modo que kernels de SSMs reais permanecem como médias amplas sobre janelas temporais (ao passo que taxas complexas oscilatórias $\lambda = -\alpha + i\omega$ fornecem uma base ortogonal do tipo de Fourier; veja o Exercício 3).

<!--en:8b3a515e-->
## Uma Camada Diagonal de Espaço de Estados

<!--en:8533ca20-->
### A Camada S4D

<!--en:68f9d1f9-->
A camada `S4D` mantém $N$ estados reais para cada um de seus $d$ canais. Ela parametriza as taxas como $\lambda_n = -e^{\theta_n} < 0$ (`log_neg_rate`) e os tamanhos de passo via `log_dt`, fixa $\mathbf{B} = \mathbf{1}$ (já que apenas o produto $b_n c_n$ entra na :eqref:`eq_ssm_kernel` e $\mathbf{C}$ é aprendido) e calcula $(\bar{\mathbf{a}}, \bar{\mathbf{b}})$ em `discretize` via a :eqref:`eq_zoh`.

<!--en:25cd3c62-->
Durante o treinamento, a passagem direta constrói o kernel de comprimento $T$ da :eqref:`eq_ssm_kernel` para cada canal e executa a convolução causal por meio de uma FFT de comprimento $2T$ preenchida com zeros (evitando dobramento circular).

<!--en:e7479483-->
Durante a geração autorregressiva, `step` avança o estado recorrente $d \times N$ em um token em tempo $O(dN)$ e memória constante.

<!--en:457429a8-->
Verifiquemos que a convolução via FFT, a varredura paralela `linear_scan` e a avaliação sequencial `step` coincidem dentro da tolerância de ponto flutuante em precisão simples.

<!--en:452fa502-->
As três visões coincidem até $\sim 10^{-7}$. Observe que, para camadas LTI, a convolução via FFT evita materializar o tensor intermediário tetradimensional $(B, T, d, N)$ dos estados ao longo do lote, exigindo apenas as potências $(d, N, T)$ do kernel.

<!--en:9ba405fa-->
### Recuperação de Longo Alcance

<!--en:f96efe62-->
Para testar se as escalas de tempo iniciais governam a memória de longo alcance, retornamos ao benchmark de recuperação com atraso da :numref:`sec_lstm` nos atrasos de $T = 100$ e $T = 1{,}000$ passos, usando preenchimentos idênticos em branco (`blank_fillers=True`) para que a tarefa avalie puramente a duração da retenção e não a filtragem baseada em conteúdo (:numref:`sec_mamba`).

<!--en:574f60f4-->
Comparamos quatro configurações, cruzando a camada com suas escalas de tempo iniciais (:numref:`fig_ssm-recall-design`):

<!--en:d46724b2-->
1. **`minGRU` padrão**, cujas portas começam perto de $1/2$;

<!--en:f95d7602-->
2. **`S4D` padrão** ($d = 64, N = 16$, $\Delta \in [0.001, 0.1]$, meias-vidas de até 693 passos);

<!--en:7a3b1b74-->
3. **`S4D, short timescales`**, inicializado com $\Delta \in [0.1, 1.0]$ para que nenhuma meia-vida inicial ultrapasse 7 passos;

<!--en:eecfeee3-->
4. **`minGRU, S4D timescales`**, cujos vieses da porta de atualização são inicializados via `init_timescales` de modo que $\sigma(b) = e^{-\Delta}$ com $\Delta \in [0.001, 0.1]$ ($b = -\log(e^\Delta - 1)$), igualando o estado mais lento de cada canal do S4D.

<!--en:5fe7d3d1-->
![As quatro configurações do experimento de recuperação de longo alcance: duas camadas (minGRU e S4D), cada uma com escalas de tempo iniciais curtas e longas. Cada célula informa a meia-vida mais lenta na inicialização e a fração de um valor armazenado que esse estado mais lento ainda retém após o atraso de 1000 passos. Se as escalas de tempo decidirem o resultado, as colunas diferirão; se a camada decidir, as linhas diferirão.](../img/mdl-modernrnn-recall-grid.svg)

<!--en:0ccbeca0-->
Treinamos duas sementes de cada modelo via `d2l.train_delayed_recall` (1500 passos do Adam com taxa de aprendizado $3 \times 10^{-3}$) e imprimimos também a meia-vida mais lenta $\ln 2 / \min_{d,n}(\Delta|\lambda_n|)$ após o treinamento para as duas variantes do S4D.

<!--en:c35c7df7-->
O desfecho acompanha as escalas de tempo iniciais e não a classe de camada: em $T = 1{,}000$, tanto `S4D` quanto `minGRU, S4D timescales` alcançam 100% de acurácia em todas as execuções, ao passo que `minGRU` padrão e `S4D, short timescales` ficam presos no nível de acaso ($0.12$). Observe por que `S4D, short timescales` ainda tem êxito em $T = 100$: embora sua meia-vida inicial mais lenta seja de 7 passos, a atenuação ao longo de 99 passos é $e^{-0.1 \times 99} \approx 5 \times 10^{-5}$, valor que permanece acima da precisão do float32 e fornece sinal de gradiente suficiente para o Adam alongar a meia-vida mais lenta para 100–200 passos. Ao longo de 999 passos, contudo, $e^{-100} \approx 10^{-44}$ desaparece abaixo da precisão de máquina, mantendo a meia-vida mais lenta congelada perto de 7 passos.

<!--en:d5817aad-->
Ainda assim, dinâmicas invariantes no tempo possuem um ponto cego fundamental: todo token na defasagem $k$ recebe exatamente o mesmo peso $K_k$, independentemente de ter sido um símbolo crucial ou um preenchimento sem informação. Na :numref:`sec_mamba`, combinamos o banco de estados em múltiplas escalas de tempo do S4D com seleção dependente da entrada ao deixar cada token escolher seu próprio tamanho de passo $\Delta_t$.

<!--en:30ac03ff-->
## Resumo

<!--en:d59e130a-->
Discretizar um modelo diagonal de espaço de estados em tempo contínuo $\mathbf{h}'(t) = \mathbf{A}\mathbf{h}(t) + \mathbf{B}x(t)$ com taxas $\lambda_n < 0$ sob retenção de ordem zero com tamanho de passo $\Delta$ produz uma recorrência linear com decaimentos $\bar{a}_n = e^{\Delta\lambda_n}$ e meias-vidas $\ln 2 / (\Delta|\lambda_n|)$. Inicializar $\lambda_n = -n$ e sortear $\Delta$ log-uniformemente em $[0.001, 0.1]$ dota cada canal de `S4D` de $N$ estados de decaimento exponencial cobrindo meias-vidas desde menos de 1 passo até quase 700 passos. Como seus parâmetros são invariantes no tempo, `S4D` pode ser avaliado de maneira equivalente como uma recorrência de estado $O(1)$ na inferência ou como uma convolução causal via a FFT no treinamento. Na recuperação com atraso de 1000 passos, partir de decaimentos de escala de tempo longa (seja em `S4D`, seja transferidos para os vieses das portas de `minGRU`) é o fator decisivo que viabiliza o aprendizado, embora uma dinâmica fixa ainda não consiga ignorar seletivamente entradas irrelevantes.

<!--en:2294243a-->
## Exercícios

<!--en:92b9e130-->
1. [code] **Regras de discretização.** A retenção de ordem zero é uma entre várias
   maneiras de transformar a :eqref:`eq_ssm_scalar` em uma recorrência. A regra de Euler
   explícita usa $\bar{a} = 1 + \Delta\lambda$, a regra de Euler implícita usa
   $\bar{a} = 1/(1 - \Delta\lambda)$ e a regra bilinear usa $\bar{a} = (1 +
   \Delta\lambda/2)/(1 - \Delta\lambda/2)$
   (a :numref:`sec_mdl-stiffness-implicit` estuda as duas regras de Euler como
   solucionadores de uma equação diferencial).
    1. Para cada regra, encontre os tamanhos de passo $\Delta$ para os quais todo
       $\lambda < 0$ resulta em $|\bar{a}| < 1$. Qual regra pode tornar instável um
       sistema contínuo estável?
    1. Mostre que Euler implícito com $\lambda = -1$ produz a atualização $h_t =
       z h_{t-1} + (1 - z) x_t$ com $z = \sigma(-\log\Delta)$, a combinação de
       uma GRU cuja porta de atualização tem o oposto do logaritmo do tamanho de passo como
       sua pré-ativação.
    1. Simule a resposta de cada regra a uma entrada em degrau unitário para
       $\lambda = -1$ e $\Delta \in \{0.1, 1, 3\}$, e compare com a
       solução exata $1 - e^{-t}$.

<!--en:215647ef-->
1. [code] **Atrasos e kernels.** Use `fit_kernel` para estudar quais memórias
   $N$ exponenciais reais conseguem representar.
    1. Ajuste um pico unitário nos atrasos 5, 20 e 50 com $N = 16$ estados e
       $\Delta = 0.05$. Como o erro varia com o atraso? Relacione
       sua resposta às meias-vidas do estado mais lento e do estado mais rápido.
    1. Ajuste o pico no atraso 20 para tamanhos de passo $\Delta$ entre 0.01 e
       0.2. Qual $\Delta$ ajusta melhor? O que isso sugere sobre como um
       S4D treinado deve definir o tamanho de passo de um canal que precisa de uma
       memória de determinado comprimento?
    1. Ajuste $\mathbf{c}$ por descida de gradiente a partir de zero (Adam, alguns milhares de
       passos) em vez de mínimos quadrados. Quão perto você chega do
       erro de mínimos quadrados para o relevo suave e para o pico? O que os
       pesos dos ajustes de mínimos quadrados preveem?

<!--en:f62ddc7b-->
1. [code] **Taxas complexas.** Um estado com a taxa complexa $\lambda =
   -\alpha + i\omega$, $\alpha > 0$, decai enquanto gira.
    1. Mostre que a retenção de ordem zero produz $\bar{a} = e^{-\alpha\Delta}
       e^{i\omega\Delta}$, e que dois estados com taxas, pesos de entrada
       e pesos de leitura conjugados contribuem com um kernel real $K_k = r\,
       e^{-\alpha\Delta k} \cos(\omega\Delta k + \varphi)$ para algum $r \ge 0$
       e $\varphi$. Quantos parâmetros reais um par desses possui, e
       quantos possui um par de estados reais?
    1. Quais kernels pares desse tipo conseguem representar que taxas reais não conseguem? Pense
       em uma entrada que se repete com período fixo.
    1. Altere `fit_kernel` para usar as taxas complexas $\lambda_m = -1/2 + i\pi
       m$ para $m = 0, \ldots, N-1$ (a inicialização S4D-Lin de
       :citet:`Gu.Gupta.Goel.Re.2022`) e ajustar a parte real do
       kernel. Para o pico no atraso 20, compare o erro e a magnitude dos
       pesos com o ajuste obtido com taxas reais, e explique a diferença.

<!--en:f23f14ba-->
1. [code] **Convolução pela FFT.** A passagem direta de `S4D` preenche com zeros a
   sequência e o kernel até o comprimento $2T$ antes da FFT.
    1. Remova o preenchimento, de modo que a FFT tenha comprimento $T$, e compare as
       saídas com as de `step`. Quais saídas ficam incorretas, e o que foi
       somado a elas?
    1. Qual é o menor comprimento preenchido que fornece a convolução causal
       exata? Por que implementações costumam arredondá-lo para cima até uma potência de
       dois?

<!--en:bb1cffb5-->
[Discussões](https://d2l.discourse.group/t/36781)

<!--en:7e974109-->
Modelos Estruturados de Espaço de Estados (S4D)<br>**dinâmica em tempo contínuo · discretização por retenção de ordem zero · trindade EDO–recorrência–convolução · inicialização em múltiplas escalas de tempo**

<!--en:7707b282-->
::: {.slide title="Por Que Memória em Múltiplas Escalas Exige Decaimentos Estruturados"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:c5811638-->
- **Três ordens de magnitude:** a linguagem abrange sintaxe de 10 tokens, tópicos de parágrafos de 200 tokens e persistência de entidades por 1000+ tokens.

<!--en:a8b45d49-->
- **Underflow com viés zero:** portas em $\sigma(0) = 0.5$ atenuam um sinal de 1000 passos por $2^{-1000} = 0$ em `float32`.

<!--en:2b72389f-->
- **Banco estruturado de estados:** SSMs em tempo contínuo dão a cada canal $N$ taxas de decaimento $\lambda_n = -n$, escalonadas por um tamanho de passo log-uniforme $\Delta$.

<!--en:18322994-->
::: {.slide title="Modelos Lineares de Espaço de Estados em Tempo Contínuo (Visão de EDO)"}

<!--en:921fe6a0-->
[Dinâmica em Tempo Contínuo]{.kicker}

<!--en:99303edb-->
- **Estabilidade exponencial:** partes reais negativas $\textrm{Re}(\lambda_n) < 0$ garantem que soluções homogêneas $e^{\lambda_n t}$ decaiam suavemente sem explodir.

<!--en:a4bb8231-->
- **Quatro operadores:** vetor de escrita $\mathbf{B}$, matriz de evolução de estado $\mathbf{A} \in \mathbb{C}^{N \times N}$, leitura $\mathbf{C}$ e atalho $D$.

<!--en:6b9a2f12-->
::: {.slide title="Matrizes de Estado Diagonais: N Integradores com Vazamento/Canal"}

<!--en:c7674127-->
[Estrutura Diagonal]{.kicker}

<!--en:2bdd717c-->
- **Banco desacoplado em $O(N)$:** $\mathbf{A} = \textrm{diag}(\lambda_1, \ldots, \lambda_N)$ diagonal transforma uma EDO matricial de $O(N^2)$ em $N$ integradores escalares paralelos com vazamento por canal (estado total $d \times N$).

<!--en:3eecd81a-->
- **Diagonal real vs. complexa:** taxas reais $\lambda_n = -e^{\theta_n}$ produzem janelas suaves de decaimento; taxas complexas adicionam oscilação.

<!--en:6d2b3497-->
::: {.slide title="Discretização Exata via Retenção de Ordem Zero (ZOH)"}

<!--en:9fe1a3e7-->
[Do Contínuo ao Discreto]{.kicker}

<!--en:18a871ee-->
- **Retenção de ordem zero:** manter $x(\tau) \equiv x_t$ constante em $((t-1)\Delta, t\Delta]$ integra a EDO linear em forma fechada.

<!--en:dfa42e42-->
- **Estabilidade numérica:** avalie $\bar{b}$ via `expm1(dt * rate) / rate` para evitar cancelamento quando $\Delta|\lambda| \ll 1$.

<!--en:d66403c7-->
::: {.slide title="O Tamanho de Passo Δ Atua como Porta de Dilatação de Escala"}

<!--en:ab5225f7-->
[Tamanho de Passo vs. Porta de Atualização]{.kicker}

<!--en:6daaceda-->
- **Combinação convexa exata ($\lambda = -1$):** a ZOH discretizada coincide com a atualização da GRU/`minGRU` com porta de retenção $\bar{a} = e^{-\Delta}$.

<!--en:5fbf05a1-->
- **Lei inversa de escala de tempo:** reduzir $\Delta$ de $1.0$ para $0.001$ dilata a meia-vida discreta da memória de $0.7$ para $693$ passos.

<!--en:ec27d088-->
::: {.slide title="Meias-Vidas Fatoradas e a Faixa de Inicialização do S4D"}

<!--en:0fbf111a-->
[Inicialização em Múltiplas Escalas de Tempo]{.kicker}

<!--en:974aec87-->
- **Meia-vida fatorada:** com $\lambda_n < 0$ e tamanho de passo do canal $\Delta_c > 0$, o estado $(c, n)$ tem meia-vida:
  $$\tau_{1/2}(c, n) = \frac{\ln 2}{\Delta_c\, |\lambda_n|}$$

<!--en:881bea9d-->
- **Inicialização do S4D real:** define $\lambda_n = -n$ para $n = 1, \ldots, 16$ (a diagonal da matriz de Legendre do HiPPO, Gu et al., 2020) e sorteia $\Delta_c$ log-uniformemente em $[0.001, 0.1]$.

<!--en:46988ad1-->
- **Espectro no passo 0:** as meias-vidas iniciais vão de $\ln 2 / (0.1 \times 16) = \mathbf{0.43\text{ steps}}$ até $\ln 2 / (0.001 \times 1) = \mathbf{693\text{ steps}}$.

<!--en:ad169f10-->
::: {.slide title="A Visão Convolucional de SSMs Invariantes no Tempo"}

<!--en:78aa2b6e-->
[Dualidade LTI]{.kicker}

<!--en:affc721a-->
- **Filtro de impulso:** quando $(\bar{a}_n, \bar{b}_n, c_n)$ são invariantes no tempo, desenrolar a recorrência produz um filtro causal de comprimento $T$, $\mathbf{K}$.

<!--en:c821ec5e-->
- **Treinamento via FFT em $O(T \log T)$:** preencher com zeros $\mathbf{X}$ e $\mathbf{K}$ até o comprimento $2T$ avalia todas as $T$ saídas em paralelo via `rfft` / `irfft`.

<!--en:a616463a-->
::: {.slide title="Um Sistema, Três Visões: EDO, Recorrência, Convolução"}

<!--en:44822927-->
[A Trindade dos SSMs]{.kicker}

<!--en:3511b1ee-->
| Representação | Forma matemática | Papel principal no aprendizado profundo |

<!--en:411a20aa-->
| **1. EDO em tempo contínuo** | $\mathbf{h}'(t) = \mathbf{A}\mathbf{h}(t) + \mathbf{B}x(t)$ | Inicialização fundamentada em múltiplas escalas ($\lambda_n, \Delta$) e invariância de resolução |

<!--en:07755cb0-->
| **2. Recorrência discreta** | $\mathbf{h}_t = \bar{\mathbf{a}} \odot \mathbf{h}_{t-1} + \bar{\mathbf{b}} x_t$ | Geração autorregressiva rápida com estado $O(1)$ e trabalho $O(dN)$ (`step`) |

<!--en:b43be6a6-->
| **3. Convolução causal** | $y = \mathbf{K} * x + D x$ | Treinamento paralelo LTI rápido em $O(Td\log T)$ via FFT de comprimento $2T$ com preenchimento de zeros |

<!--en:15d1b09d-->
::: {.slide title="O Que N Exponenciais Reais Conseguem e Não Conseguem Aproximar"}

<!--en:3f6a346f-->
[Expressividade e Condicionamento do Kernel]{.kicker}

<!--en:baa5f505-->
Uma soma de $N$ exponenciais reais monótonas $K_k = \sum_{n=1}^N c_n \bar{a}_n^k \bar{b}_n$ ($\lambda_n = -n, \Delta = 0.05$) consegue ter pico na defasagem $k = 20$ para ler um token passado? Ajustamos $\mathbf{c} \in \mathbb{R}^N$ por mínimos quadrados a um **pico** agudo na defasagem 20 e a um **relevo gaussiano** suave na defasagem 20:

<!--en:45106644-->
**Observe `bump |c|` ($\mathbf{8 \times 10^{10}}$):** embora $N = 16$ exponenciais reais ajustem o relevo na defasagem 20 em mínimos quadrados (erro de $0.03$), isso requer pesos de leitura de magnitude $\sim 10^{11}$ com sinais alternados que se cancelam até $10$ casas decimais.

<!--en:43f24a52-->
::: {.slide title="Armadilha: Mau Condicionamento de Bases de Exponenciais Reais"}

<!--en:482d49ef-->
[Por Que SSMs Reais Calculam Médias em Janelas]{.kicker}

<!--en:7a421645-->
- **Mau condicionamento de Vandermonde:** modos reais $e^{-n\Delta k}$ decaem monotonicamente; formar um relevo atrasado em $k^*=20$ exige subtrair curvas quase colineares com $\|\mathbf{c}\|_\infty \sim 10^{11}$.

<!--en:24d6c5c2-->
- **Taxas complexas conjugadas (`S4D-Lin`):** adicionar partes imaginárias $\lambda_m = -1/2 \pm i\pi m$ cria cossenos amortecidos ortogonais $e^{-\Delta k/2}\cos(\omega_m \Delta k)$ que ajustam picos atrasados com pesos de ordem $O(1)$.

<!--en:e3432875-->
::: {.slide title="Implementando o S4D: Discretização, FFT e Passo Recorrente"}

<!--en:4b336367-->
[A Arquitetura de Código do S4D]{.kicker}

<!--en:1745f88b-->
`S4D` parametriza `log_neg_rate` ($\lambda_n = -e^{\theta_n} < 0$) e `log_dt` ($\Delta = e^\phi > 0$), fixa $\mathbf{B} = \mathbf{1}$ (já que apenas $b_n c_n$ entra em $K_k$) e suporta tanto treinamento via FFT quanto geração com estado $O(1)$:

<!--en:24c722e9-->
- **Vantagem de memória durante o treinamento LTI:** o caminho via FFT constrói apenas o tensor de potências $(d, N, T)$ uma vez por lote, em vez de materializar o estado 4D $(B, T, d, N)$ ao longo das sequências.

<!--en:1e976f6f-->
::: {.slide title="Equivalência Numérica entre Convolução, Varredura e Passo"}

<!--en:76eb996f-->
[A Camada S4D Verificada]{.kicker}

<!--en:15c10c38-->
Nosso módulo `S4D` armazena `log_neg_rate` ($\lambda_n = -e^{\theta_n} < 0$), `log_dt` ($\Delta = e^{\phi} > 0$), a leitura `C` e o atalho `D` (fixando $\mathbf{B} = \mathbf{1}$ já que apenas $b_n c_n$ entra em $K_k$). Comparando `forward` via FFT, `linear_scan` e `step` token a token em $T = 50$:

<!--en:7342022b-->
Os três algoritmos de avaliação calculam exatamente a mesma função matemática até o arredondamento em `float32` ($\sim 10^{-7}$).

<!--en:15881a62-->
::: {.slide title="Separando Escalas de Tempo e Arquitetura na Recuperação"}

<!--en:5fc3bff8-->
[Projeto de Ablação Controlada]{.kicker}

<!--en:04ba46d0-->
- **Matriz experimental 2×2:** cruza arquitetura (`minGRU` com $N=1$ vs. `S4D` com $N=16$) contra o espectro inicial de meias-vidas ($\le 7$ passos vs. $693$ passos) na recuperação com atraso ($T \in \{100, 1{,}000\}$).

<!--en:bda7ebd7-->
- **Transferindo escalas de tempo do S4D para portas:** definir $b_c = -\log(e^{\Delta_c} - 1)$ alinha a porta inicial $\sigma(b_c) = e^{-\Delta_c}$ de `minGRU` com o horizonte log-uniforme do S4D.

<!--en:27b81d22-->
::: {.slide title="Recuperação com Atraso de 1000 Passos: As Escalas Iniciais Decidem"}

<!--en:935fbeb2-->
[Resultados da Recuperação de Longo Alcance]{.kicker}

<!--en:1b486384-->
Acurácia de teste (acaso $= 0.125$) e meia-vida mais lenta pós-treinamento ($\ln 2 / \min(\Delta|\lambda_n|)$) em duas sementes para $T = 100$ e $T = 1{,}000$:

<!--en:7ec9d66c-->
**Os controles trocam de lugar:** em $T = 1{,}000$, `minGRU` inicializada com as escalas de tempo do S4D atinge **$1.00$ de acurácia**, ao passo que `S4D` inicializado com escalas curtas ($\le 7$ passos) colapsa para **$0.12$ (acaso)**.

<!--en:a5233211-->
::: {.slide title="Por Que Meias-Vidas Iniciais de 7 Passos Funcionam em 100, mas Não em 1000"}

<!--en:48906f30-->
[Horizonte de Gradiente em Ponto Flutuante]{.kicker}

<!--en:56026645-->
Observe atentamente as últimas linhas da tabela de saída (`slowest half-life after training`):

<!--en:f90ef5bc-->
- **Em $T = 100$ (`S4D, short timescales` tem êxito):** com taxa inicial mais lenta $\Delta|\lambda_1| = 0.1$, a atenuação inicial do sinal ao longo de $99$ passos de preenchimento é $e^{-0.1 \times 99} = e^{-9.9} \approx \mathbf{5 \times 10^{-5}}$. Como $5 \times 10^{-5}$ está bem acima da precisão de `float32` ($\sim 10^{-7}$), o Adam recebe gradiente não nulo e estende a meia-vida mais lenta de **$7$ passos para cerca de $100$–$200$ passos**.

<!--en:20ffc36d-->
- **Em $T = 1{,}000$ (`S4D, short timescales` congela):** ao longo de $999$ passos, a atenuação inicial é $e^{-0.1 \times 999} \approx \mathbf{4 \times 10^{-44}}$ — sofrendo underflow completo na acumulação de gradiente em `float32`, de modo que a meia-vida mais lenta permanece congelada em **$7$ passos**.

<!--en:f270d9d8-->
::: {.slide title="O Ponto Cego dos Modelos LTI: Cegueira ao Conteúdo"}

<!--en:3ad8870e-->
[De LTI à Seletividade]{.kicker}

<!--en:2a010b17-->
Por que usamos *preenchimentos idênticos em branco* (`blank_fillers=True`) no teste de recuperação de $1{,}000$ passos do S4D?

<!--en:1d3ffda7-->
- **Pesos fixos por defasagem:** em uma convolução invariante no tempo $y_t = \sum_{k=0}^{t-1} K_k x_{t-k} + D x_t$, o peso $K_k$ depende **apenas da distância $k$**, nunca do próprio token $x_{t-k}$.

<!--en:1fa20c86-->
- **Incapaz de ignorar preenchimentos ruidosos ou defasagens variáveis:** se tokens relevantes aparecerem em posições imprevisíveis em meio a tokens variados de preenchimento, qualquer filtro fixo $K_k$ mistura tokens-alvo e ruído de preenchimento com pesos fixos.

<!--en:45663d15-->
**A seguir (§{sec_mamba} Modelos Seletivos de Espaço de Estados):** tornar o tamanho de passo $\boldsymbol{\Delta}_t$, o vetor de escrita $\mathbf{B}_t$ e o vetor de leitura $\mathbf{C}_t$ funções do token de entrada $\mathbf{x}_t$ — combinando o banco de estados em múltiplas escalas de tempo do S4D com o controle por portas baseado em conteúdo da `minGRU`.

<!--en:c0622270-->
::: {.slide title="Teste de Conceitos: Discretização ZOH e Preenchimento na FFT"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:a3845fe0-->
Teste seu domínio dos modelos de espaço de estados em tempo contínuo com estas três perguntas:

<!--en:a5c7c573-->
1. Para um estado em tempo contínuo com taxa $\lambda = -2$, qual tamanho de passo $\Delta$ produz uma meia-vida discreta de $500$ passos de token sob retenção de ordem zero?

<!--en:7a7bd16f-->
2. Por que `S4D.forward` preenche tanto a sequência de entrada $\mathbf{X}$ quanto o kernel $\mathbf{K}$ do comprimento $T$ para o comprimento $2T$ antes de chamar `rfft` e `irfft`?

<!--en:f044c02b-->
3. Como transferir o espectro inicial de decaimentos do S4D $\bar{a} = e^{-\Delta}$ ($\Delta \in [0.001, 0.1]$) para o viés $b$ da porta de atualização de uma porta sigmoide padrão $\sigma(b)$?

<!--en:557b98b6-->
**Respostas:**

<!--en:975df078-->
2. A multiplicação no domínio de frequências da DFT calcula **convolução circular** de período $N_{\text{FFT}}$; sem preenchimento com zeros até pelo menos $2T - 1$ (arredondado para $2T$), tokens finais perto de $t \approx T$ dobram circularmente e corrompem as primeiras saídas perto de $t \approx 0$ (violando a causalidade).

<!--en:a66f8a13-->
3. Resolva $\sigma(b) = 1/(1 + e^{-b}) = e^{-\Delta} \implies e^{-b} = e^\Delta - 1 \implies \mathbf{b = -\log(e^\Delta - 1)}$ (calculado via `-log(expm1(dt))`).

<!--en:835f3573-->
::: {.slide title="Resumo: Modelos Estruturados de Espaço de Estados (S4D)"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:3d797bd1-->
| Conceito / componente | Forma matemática | Papel prático e de sistemas |

<!--en:52257ad4-->
| **Banco diagonal de EDOs** | $h_n'(t) = \lambda_n h_n(t) + x(t)$, $\lambda_n = -e^{\theta_n} < 0$ | $N$ taxas independentes por canal; estado e trabalho por passo $O(dN)$ |

<!--en:bf8440a8-->
| **Retenção de ordem zero (ZOH)** | $\bar{a}_n = e^{\Delta \lambda_n}$, $\bar{b}_n = (e^{\Delta \lambda_n} - 1)/\lambda_n$ | Recorrência discreta exata para entradas constantes por partes no passo $\Delta$ |

<!--en:e71670cb-->
| **Meia-vida fatorada** | $\tau_{1/2} = \ln 2 / (\Delta|\lambda_n|)$ | Taxas $\lambda_n = -n$ separam estados; $\Delta \in [10^{-3}, 10^{-1}]$ escala meias-vidas até $693$ passos |

<!--en:3370971e-->
| **Dualidade convolucional** | $K_k = \sum_{n=1}^N c_n \bar{a}_n^k \bar{b}_n$, $y = \mathbf{K} * x + D x$ | FFT de comprimento $2T$ com zeros avalia o treinamento LTI em $O(Td\log T)$ |

<!--en:2cfab0d0-->
| **Taxas reais vs. complexas** | $\lambda_n \in \mathbb{R}_-$ vs. $\lambda_n = -\alpha + i\omega$ | Taxas reais formam médias suaves em janelas; taxas complexas ajustam picos agudos de atraso |

<!--en:6c4ee562-->
| **Limitação LTI** | Pesos fixos por defasagem $K_k$ independentes de $x_{t-k}$ | Resolve recuperação de defasagem fixa de $1{,}000$ passos, mas falha quando posições variam (§{sec_mamba}) |
