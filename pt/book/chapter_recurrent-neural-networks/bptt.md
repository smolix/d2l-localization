<!--en:7c88427c-->
# Retropropagação Através do Tempo

<!--en:b330af27-->
Nossos experimentos com o modelo de linguagem RNN na :numref:`sec_rnn-scratch` deixaram
duas constatações empíricas marcantes: sem corte de gradiente, a maioria das
execuções de treinamento se desestabilizava; com corte, o treinamento convergia de forma confiável, mas
a rede aprendida aproveitava apenas os últimos poucos tokens de sua janela de contexto
de 32 tokens. Ambos os fenômenos compartilham exatamente a mesma raiz matemática. Como uma
rede recorrente aplica a mesma matriz de pesos em cada passo de tempo, qualquer
gradiente que se propague de trás para frente por uma sequência é multiplicado por um
jacobiano de estado a cada passo. Ao longo de muitos passos esses fatores se acumulam, tal como
juros compostos, fazendo o gradiente crescer ou encolher geometricamente.

<!--en:fd67a699-->
Até mesmo uma recorrência escalar $h_t = w_\textrm{h} h_{t-1} + x_t$ mostra o motivo:
desenrolar a equação produz $h_t = \sum_{s \leq t} w_\textrm{h}^{t-s} x_s$, de modo que
$\partial h_t / \partial h_{t-k} = w_\textrm{h}^k$. Ao longo de quarenta passos,
$w_\textrm{h} = 0.9$ encolhe um gradiente para $0.9^{40} \approx 0.015$, enquanto
$w_\textrm{h} = 1.1$ o infla para $1.1^{40} \approx 45$. Gradientes explosivos
desestabilizam a otimização imediatamente, obrigando-nos a cortar as atualizações; gradientes
desvanecentes são mais silenciosos, porém mais insidiosos, atenuando sinais de erro vindos de
tokens distantes até que o modelo já não consiga aprender dependências de longo alcance.

<!--en:0e1ad48c-->
Calcular gradientes em uma RNN não exige nenhum novo algoritmo de diferenciação:
desenrolamos a recorrência ao longo do tempo em uma rede feedforward profunda com pesos
compartilhados e aplicamos a retropropagação padrão (:numref:`sec_backprop`), um
procedimento conhecido como *retropropagação através do tempo* (BPTT) :cite:`Werbos.1990`.
A seguir, deduzimos a recursão reversa diretamente em forma matricial, medimos até que
distância os gradientes realmente viajam dentro de nossa RNN treinada da
:numref:`sec_rnn-scratch` e examinamos a retropropagação truncada através do tempo.

<!--en:599549e0-->
## Desvanecimento e Explosão de Gradientes

<!--en:aad65e67-->
Considere uma RNN desenrolada ao longo de $T$ passos com parâmetros recorrentes compartilhados e
perda média na sequência $L = \frac{1}{T}\sum_{t=1}^T l(\mathbf{y}_t,
\mathbf{o}_t)$. A retropropagação trata o compartilhamento de pesos somando as contribuições locais
de gradiente de cada passo de tempo em que uma matriz de pesos aparece. Para
enxergar com transparência a estrutura da passagem reversa, tome a RNN da
:numref:`sec_rnn` e omita temporariamente os vieses e a não linearidade $\tanh$ (restauramos
a $\tanh$ logo em seguida). Para um minilote de $b$ sequências com
entradas de passo $\mathbf{X}_t \in \mathbb{R}^{b\times d}$, a RNN linear calcula

<!--en:c8d44cc2-->
com $\mathbf{W}_\textrm{xh}\in\mathbb{R}^{d\times h}$,
$\mathbf{W}_\textrm{hh}\in\mathbb{R}^{h\times h}$ e
$\mathbf{W}_\textrm{hq}\in\mathbb{R}^{h\times q}$. A :numref:`fig_rnn_bptt`
ilustra três passos de tempo desenrolados dessa rede, mostrando a passagem direta em
cinza e a passagem reversa em vermelho.

<!--en:cc9edc8c-->
![Passagem direta (cinza) e passagem reversa (vermelho) de uma RNN linear desenrolada ao longo de três passos de tempo. O gradiente que chega a cada estado oculto, exceto o último, é a soma de duas setas vermelhas: uma vinda de sua própria saída, através de $\mathbf{W}_\textrm{hq}^\top$, e outra vinda do estado seguinte, através de $\mathbf{W}_\textrm{hh}^\top$.](../img/mdl-rnn-bptt.svg)

<!--en:483c38e1-->
Seja $\mathbf{G}_t = \partial L/\partial \mathbf{H}_t$ o gradiente da
perda total em relação a $\mathbf{H}_t$. Como $\mathbf{H}_t$ alimenta
tanto sua saída imediata $\mathbf{O}_t$ quanto o próximo estado oculto
$\mathbf{H}_{t+1}$, e retropropagar através de uma multiplicação à direita
equivale a multiplicar pela matriz de pesos transposta (:numref:`sec_backprop`),
$\mathbf{G}_t$ obedece à recursão reversa

<!--en:73cf4fb4-->
correspondendo às duas setas vermelhas incidentes em cada estado oculto na
:numref:`fig_rnn_bptt`. Desenrolar a :eqref:`eq_bptt_partial_L_ht_recur` de trás para frente,
de $\mathbf{G}_T$ até $\mathbf{G}_t$, resulta em

<!--en:8dd8a3d1-->
Assim, a perda no passo futuro $j$ comunica-se de volta ao estado situado $k = j - t$
passos antes por meio da potência de ordem $k^\textrm{th}$ de
$\mathbf{W}_\textrm{hh}^\top$ (para uma transição não linear geral
$\mathbf{H}_t = g(\mathbf{H}_{t-1}, \mathbf{X}_t, \mathbf{W}_\textrm{hh})$,
essa potência matricial é substituída pelo produto dos $j - t$ jacobianos intermediários
de estado $\prod_{i=t+1}^j \partial \mathbf{H}_i / \partial \mathbf{H}_{i-1}$).
Uma vez calculados $\mathbf{G}_1, \ldots, \mathbf{G}_T$ em uma única varredura
reversa, os gradientes dos parâmetros simplesmente somam um produto externo por passo:

<!--en:d041f7cf-->
Como vimos na :numref:`subsec_lin-alg-eigenvalues` e na
:numref:`sec_numerical_stability`, elevar uma matriz à potência $k^\textrm{th}$
escalona cada autovetor por $\lambda^k$. Denotando por $\rho$ o
*raio espectral* (o maior $|\lambda|$) de $\mathbf{W}_\textrm{hh}$, a norma
de $(\mathbf{W}_\textrm{hh}^\top)^k$ escala assintoticamente como $\rho^k$: quando
$\rho < 1$, contribuições de passos distantes desvanecem exponencialmente; quando
$\rho > 1$, elas explodem exponencialmente. Reintroduzir a ativação $\tanh$
multiplica elemento a elemento o gradiente reverso de cada passo por sua derivada local
$1 - \mathbf{H}_t^2 \in (0, 1]$ antes da multiplicação por
$\mathbf{W}_\textrm{hh}^\top$. Como $1 - h^2 \leq 1$, a $\tanh$ nunca
amplifica um gradiente e puxa fortemente rumo ao desvanecimento sempre que unidades ocultas
saturam perto de $\pm 1$, embora ainda permita explosão se
$\mathbf{W}_\textrm{hh}$ for grande e as ativações permanecerem próximas de zero.

<!--en:7c396b80-->
Meçamos o que realmente ocorre dentro de nosso modelo de linguagem treinado da
:numref:`sec_rnn-scratch`. Carregamos primeiro o conjunto de dados `TimeMachine` com
janelas de 32 tokens.

<!--en:5361699a-->
Em seguida, instanciamos o modelo de linguagem recorrente implementado do zero `RNNLMScratch`
com dimensão de embedding $d = 512$, tamanho oculto $h = 128$ e dropout.

<!--en:d30b4af5-->
Treinamos `model` por 10 épocas com taxa de aprendizado `lr=4` e corte global de gradiente
em `gradient_clip_val=1`.

<!--en:a1dd3f4d-->
Para sondar o fluxo de gradiente em um horizonte mais longo, amostramos 256 segmentos aleatórios de validação
`seqs` de comprimento $L = 64$ (o dobro da janela de treinamento), juntamente com seus
tokens seguintes `targets`.

<!--en:5ad30106-->
Executamos agora a passagem direta de `model.rnn` sobre `seqs` para coletar todos os 64 estados ocultos por passo
em `H`, os `logits` do passo final e as matrizes de pesos `W_hh` e
`W_hq`.

<!--en:a90e6313-->
Partindo do gradiente da perda no passo final $\partial L_L / \partial
\mathbf{O}_L = \textrm{softmax}(\mathbf{O}_L) - \mathbf{Y}_L$, recuamos passo a passo
no tempo via $\mathbf{G}_{t-1} = (\mathbf{G}_t \odot (1 -
\mathbf{H}_t^2))\mathbf{W}_\textrm{hh}^\top$ e traçamos a média geométrica da
norma relativa do gradiente $\|\mathbf{G}_{L-k}\| / \|\mathbf{G}_L\|$ em
função da defasagem $k$.

<!--en:ba77ea2b-->
Mesmo que a $\mathbf{W}_\textrm{hh}$ treinada tenha raio espectral próximo de
$1.8$, o que explodiria em uma recorrência puramente linear, o gradiente real
desvanece rapidamente: cai abaixo de 1% de sua norma inicial em cerca de oito
passos e encolhe a poucos bilionésimos ao longo de 32 tokens. Cada passo reverso
retém pouco mais da metade da norma do gradiente (o valor impresso na defasagem 8
fornece $0.008^{1/8} \approx 0.55$), próximo da estimativa aproximada
$1.8 \times 0.27 \approx 0.5$ obtida multiplicando o raio espectral pela
derivada média da $\tanh$. Esse decaimento é consistente com o que observamos na
:numref:`sec_rnn-scratch`, onde a perda de validação por posição estabiliza após
dois ou três tokens de contexto, mas não prova que o desvanecimento de gradientes
seja a causa. Nas defasagens 2 e 4 o gradiente ainda preserva cerca de um terço e um
décimo de sua magnitude, uma atenuação através da qual o SGD aprende rotineiramente, e as
contagens de Kneser–Ney da :numref:`sec_rnn-scratch` saturam no mesmo comprimento de
contexto sem usar gradientes. O que esse decaimento de fato descarta é o
aprendizado a partir de tokens situados muito mais atrás, quaisquer que sejam os padrões presentes nos dados.

<!--en:60d339e6-->
### Soluções para Explosão e Desvanecimento de Gradientes

<!--en:0742aa08-->
Gradientes explosivos e desvanecentes exigem soluções fundamentalmente distintas.
Como um gradiente explosivo ameaça corromper os parâmetros em uma única
atualização exagerada, o corte global de gradiente (:numref:`sec_rnn`) oferece
uma salvaguarda simples — porém multiplicar toda a soma de gradientes
da :eqref:`eq_bptt_partial_L_ht` por um escalar jamais altera o peso *relativo*
entre defasagens distantes e recentes. Superar o desvanecimento de gradientes exige, portanto,
alterar a própria recorrência para que os jacobianos de estado permaneçam próximos da unidade
ao longo de direções de memória: seja por meio de células recorrentes *com portas* (como LSTMs e
GRUs) que criam um caminho aditivo de memória controlado por portas aprendidas, seja por meio de
*recorrências lineares estruturadas* e modelos de espaço de estados que removem a não linearidade
do estado e restringem os autovalores para perto do círculo unitário. Ambas as famílias são
desenvolvidas no :numref:`chap_modern_rnn`.

<!--en:412f1bb0-->
## Retropropagação Truncada Através do Tempo

<!--en:7d0508f3-->
Avaliar a :eqref:`eq_bptt_partial_L_ht_recur` ao longo de todo um corpus de $T$
tokens exige reter todos os $T$ estados ocultos diretos na memória e
percorrer todos os $T$ passos para uma única atualização de parâmetros. A *retropropagação
truncada através do tempo* limita tanto a memória quanto a computação por atualização ao
fatiar fluxos longos em segmentos de comprimento fixo $T_0$ e interromper a
retropropagação em cada fronteira de segmento (:numref:`fig_truncated_bptt`).

<!--en:172987d3-->
![Retropropagação completa e truncada através do tempo sobre uma sequência de tokens. Ambas executam a mesma passagem direta (cinza). A retropropagação completa envia o gradiente (vermelho) de volta ao longo de toda a sequência. O truncamento corta a sequência em segmentos de quatro tokens e desanexa o estado em cada fronteira: seu valor atravessa para o segmento seguinte, mas nenhum gradiente flui de volta por ela.](../img/mdl-rnn-truncated-bptt.svg)

<!--en:e641541f-->
Quer cada janela reinicie $\mathbf{H}_0 = \mathbf{0}$ (como na
:numref:`sec_rnn-scratch`), quer transporte o estado final do segmento anterior
adiante enquanto o *desanexa* do grafo computacional (como na
:numref:`fig_truncated_bptt`), nenhum gradiente jamais cruza uma fronteira de segmento,
impondo um horizonte rígido de aprendizado de no máximo $T_0$ passos :cite:`Jaeger.2002`. Em
uma RNN padrão, contudo, o desvanecimento de gradientes já estrangula o sinal
reverso após cerca de oito passos, bem dentro de nossa janela de 32 tokens, de modo que alongar
a janela por si só não consegue ampliar a memória efetiva do modelo.

<!--en:30ac03ff-->
## Resumo

<!--en:2a0b99a0-->
A retropropagação através do tempo aplica a retropropagação comum a uma
RNN desenrolada, propagando de trás para frente as sensibilidades da perda via a
:eqref:`eq_bptt_partial_L_ht_recur` e somando os gradientes dos parâmetros ao longo dos passos
de tempo (:eqref:`eq_bptt_param_grads`). Como um gradiente que recua $k$
passos multiplica $k$ jacobianos de estado, o que se reduz em uma RNN linear a
$(\mathbf{W}_\textrm{hh}^\top)^k \sim \rho^k$, os gradientes explodem quando $\rho > 1$
e desvanecem quando $\rho < 1$. Incluir a $\tanh$ multiplica cada passo por
$1 - \mathbf{H}_t^2 \in (0, 1]$, fazendo os gradientes em nossa RNN treinada caírem
abaixo de 1% em cerca de oito passos apesar de $\rho \approx 1.8$. O corte de
gradiente contém picos explosivos, a BPTT truncada limita a memória e a computação
por atualização, e inovações arquiteturais (:numref:`chap_modern_rnn`) são
necessárias para preservar gradientes em horizontes longos.

<!--en:2294243a-->
## Exercícios

<!--en:2e4e3622-->
1. **Passagem reversa à mão.** Um passo de
   `RNNScratch` (:numref:`sec_rnn-scratch`) calcula
   $$\mathbf{H}_t = \tanh(\mathbf{X}_t \mathbf{W}_{\textrm{xh}} + \mathbf{H}_{t-1} \mathbf{W}_{\textrm{hh}} + \mathbf{b}_\textrm{h}).$$
   Seja $\mathbf{G}_t = \partial L / \partial \mathbf{H}_t$ o gradiente
   proveniente dos passos posteriores e da saída no passo $t$.
    1. Deduza as contribuições deste passo para
       $\partial L / \partial \mathbf{W}_{\textrm{xh}}$,
       $\partial L / \partial \mathbf{W}_{\textrm{hh}}$,
       $\partial L / \partial \mathbf{b}_\textrm{h}$ e
       $\partial L / \partial \mathbf{H}_{t-1}$ em função de
       $\mathbf{G}_t$, $\mathbf{X}_t$, $\mathbf{H}_t$, $\mathbf{H}_{t-1}$
       e $\mathbf{W}_{\textrm{hh}}$.
    1. Somar a contribuição da saída no passo $t-1$ à contribuição
       para $\partial L / \partial \mathbf{H}_{t-1}$ fornece uma recursão para
       $\mathbf{G}_{t-1}$. Mostre que ela se reduz à
       :eqref:`eq_bptt_partial_L_ht_recur` quando a $\tanh$ e o viés
       são omitidos, e identifique o fator que a $\tanh$ acrescenta em cada passo.
       Explique também como os gradientes dos parâmetros se acumulam ao longo dos $T$
       passos de uma janela, e compare com a :eqref:`eq_bptt_param_grads`.

    *Adaptado de CMU 11-785,
    [Homework 3 Part 1](https://deeplearning.cs.cmu.edu/F22/document/homework/HW3/HW3P1_F22.pdf).*
   :exlabel:`ex_bptt-backward-pass-hand`

<!--en:d6b83c5d-->
1. **Iteração de potência e alinhamento.** Seja
   $\mathbf{M} \in \mathbb{R}^{h \times h}$ simétrica com autovalores
   $\lambda_i$ e autovetores $\mathbf{v}_i$ para $i = 1, \ldots, h$,
   ordenados de modo que $|\lambda_i| \geq |\lambda_{i+1}|$.
    1. Mostre que $\mathbf{M}^k$ possui autovalores $\lambda_i^k$ com os
       mesmos autovetores.
    1. Mostre que, para um vetor aleatório $\mathbf{x} \in \mathbb{R}^h$ com
       elementos normais padrão independentes, $\mathbf{M}^k \mathbf{x}$
       alinha-se com $\mathbf{v}_1$ conforme $k$ cresce. Enuncie a
       condição sobre os autovalores exigida para isso e em que sentido
       o alinhamento vale.
    1. O que isso implica para o gradiente da :eqref:`eq_bptt_partial_L_ht`
       de uma RNN, além da mudança em sua norma?

<!--en:1eb79e18-->
1. [code] **Passagem reversa em código.** ● Treine `d2l.RNNLMScratch` em
   `d2l.TimeMachine` como na :numref:`sec_rnn-scratch`. Usando os
   gradientes de passo único e a recursão do Exercício :exref:`ex_bptt-backward-pass-hand`,
   implemente a passagem reversa de sua célula `RNNScratch` sobre uma janela
   completa apenas com operações de tensores, partindo do gradiente da
   perda em relação aos
   logits (:numref:`subsec_softmax_and_derivatives`). Execute-a em um minilote de
   treinamento e compare seus gradientes de `W_xh`, `W_hh` e `b_h`
   com aqueles calculados por diferenciação automática.

    *Adaptado de CMU 11-785,
    [Homework 3 Part 1](https://deeplearning.cs.cmu.edu/F22/document/homework/HW3/HW3P1_F22.pdf).*

<!--en:657be6de-->
1. [code] **Jacobianos não lineares.** ● Sorteie uma matriz simétrica aleatória
   $100 \times 100$, reescalone-a para o raio espectral
   $\rho \in \{0.9, 1.0, 1.1\}$ e trace a norma de sua potência de ordem $k^\textrm{th}$
   $\|\mathbf{J}^k\|$ em função de $k$ em escala logarítmica: três
   retas, como preveem os autovalores. Em seguida, deixe o caso linear
   simétrico.
    1. Substitua a matriz simétrica por uma matriz geral não simétrica
       $\mathbf{W}_\textrm{hh}$ reescalonada para cada raio, e trace
       $\|\mathbf{J}^k\|$ em função de $k$. Informe o maior valor de
       $\|\mathbf{J}^k\|$ em $\rho = 0.9$ e a defasagem em que ele ocorre.
       Explique por que a razão $\|\mathbf{J}^k\| / \rho^k$ pode exceder um
       e por que permanece limitada conforme $k$ cresce (uma matriz aleatória é
       diagonalizável com probabilidade um).
    1. Retorne à $\mathbf{W}_\textrm{hh}$ simétrica e execute a
       RNN $\tanh$
       $$\mathbf{H}_t = \tanh(\mathbf{H}_{t-1}\mathbf{W}_\textrm{hh} + \mathbf{X}_t), \qquad \mathbf{H}_0 = \mathbf{0},$$
       para uma única sequência ($\mathbf{H}_t \in \mathbb{R}^{1 \times h}$)
       com entradas $\mathbf{X}_t$ cujos elementos são sorteados independentemente
       de $\mathcal{N}(0, s^2)$.
       Trace a norma do produto dos jacobianos
       $\partial \mathbf{H}_j / \partial \mathbf{H}_{j-1}$ ao longo da
       trajetória para $s = 0.1$ e $s = 1$. Como a não linearidade e
       a escala da entrada alteram o crescimento da norma, e por quê?
    1. Explique por que ter o maior valor singular de $\mathbf{W}_\textrm{hh}$
       abaixo de um é suficiente para o produto encolher, ao passo que ter o
       maior valor singular acima de um é necessário, mas não suficiente,
       para ele crescer :cite:`bengio1994learning,Pascanu.Mikolov.Bengio.2013`.
       Relacione o argumento às suas curvas com $\tanh$ em $\rho = 0.9$ e
       $\rho = 1.1$.

<!--en:28c06f49-->
1. [code] **Comprimento da janela e horizonte de memória.** ● No modelo da
   :numref:`subsec_bptt_analysis`, o gradiente da última perda
   cai abaixo de 1% de sua magnitude em cerca de oito passos, bem dentro da
   janela de treinamento de 32 tokens.
    1. Antes de executar qualquer código: se o modelo for retreinado com
       `num_steps=128`, você espera que esse horizonte se desloque? Argumente a partir do
       produto de jacobianos de estado na :eqref:`eq_bptt_partial_L_ht`.
    1. Retreine com `num_steps` definido como 128, meça o gradiente em função
       da defasagem em trechos de 256 tokens de validação e compare o
       resultado com sua previsão.
    1. Repita a medição de perda por posição da
       :numref:`sec_rnn-scratch` para o modelo retreinado. A perda
       passa agora a continuar melhorando além do terceiro token de contexto?

<!--en:a44b5276-->
[Discussões](https://d2l.discourse.group/t/334)

<!--en:e035fd62-->
Retropropagação Através do Tempo<br>**grafos computacionais desenrolados · produtos de jacobianos · potências matriciais e raio espectral · desvanecimento vs. explosão de gradientes · BPTT truncada**

<!--en:15559302-->
::: {.slide title="Dois Mistérios Empíricos com Uma Única Raiz Matemática"}

<!--en:cb967ea7-->
[Motivação e Intuição Escalar]{.kicker}

<!--en:4523d2e4-->
- **Multiplicação composta através do tempo:** em uma recorrência linear 1D $h_t = w_{\textrm{h}} h_{t-1} + x_t$, a sensibilidade na defasagem $k$ escala geometricamente como $w_{\textrm{h}}^k$.

<!--en:9e2d85dd-->
- **O fio da navalha em 40 passos:** em $w_{\textrm{h}} = 0.9$, um gradiente voltando 40 passos encolhe para $0.9^{40} \approx 0.015$ (**desvanecimento**); em $w_{\textrm{h}} = 1.1$, infla para $1.1^{40} \approx 45.3$ (**explosão**).

<!--en:3e74c16d-->
- **Retropropagação através do tempo (BPTT):** desenrolar a recorrência por $T$ passos e aplicar diferenciação automática em modo reverso explica ambos os fenômenos em forma matricial.

<!--en:4ea3f0f1-->
::: {.slide title="Desenrolando uma Recorrência em um Grafo com Pesos Compartilhados"}

<!--en:51621992-->
[Estrutura do Grafo Computacional]{.kicker}

<!--en:8c779f72-->
- **Compartilhamento de pesos ao longo da profundidade:** desenrolar por $T$ passos gera uma rede de profundidade $T$ em que $w_{\textrm{h}}$ é compartilhado em todo passo $t \in \{1, \ldots, T\}$.

<!--en:2ef4b4e3-->
- **Derivada total sob compartilhamento de pesos:** pela regra da cadeia multivariável, $w_{\textrm{h}}$ acumula a **soma** de seus caminhos locais de gradiente ao longo de todos os $T$ passos.

<!--en:cf96696c-->
- **Sensibilidade recursiva:** alterar $w_{\textrm{h}}$ modifica $h_t = g(h_{t-1}, x_t, w_{\textrm{h}})$ tanto diretamente no passo $t$ quanto indiretamente através de $h_{t-1}$.

<!--en:a2ad175a-->
::: {.slide title="Regra da Cadeia no Tempo: Recursão Direta de Sensibilidade"}

<!--en:fb14519d-->
[Expansão em Produtos de Jacobianos]{.kicker}

<!--en:786394d0-->
- **Recursão de sensibilidade de primeira ordem:** aplicar a regra da cadeia fornece $\frac{\partial h_t}{\partial w_{\textrm{h}}} = u_t + c_t \frac{\partial h_{t-1}}{\partial w_{\textrm{h}}}$ com efeito imediato $u_t = \partial g_t / \partial w_{\textrm{h}}$ e jacobiano de passo $c_t = \partial g_t / \partial h_{t-1}$.

<!--en:a795fbbb-->
- **Por que a BPTT em modo reverso vence:** avaliar $\prod_{j=i+1}^t c_j$ separadamente para cada par $(i, t)$ custaria $O(T^2)$ produtos de jacobianos; a diferenciação automática em modo reverso fatora a soma de trás para frente em uma única varredura $O(T)$.

<!--en:feea68f2-->
::: {.slide title="Fluxos Direto e Reverso em uma RNN Linear Desenrolada"}

<!--en:59e69589-->
[Formulação Matricial da BPTT]{.kicker}

<!--en:1732734a-->
Para ver a estrutura matricial exata da varredura reversa, considere uma RNN linear em minilote ($\phi = \textrm{id}$, vieses nulos) com entradas $\mathbf{X}_t \in \mathbb{R}^{b \times d}$, estados $\mathbf{H}_t \in \mathbb{R}^{b \times h}$ e saídas $\mathbf{O}_t \in \mathbb{R}^{b \times q}$:

<!--en:cad8d85e-->
- **Equações diretas (setas cinza):**
  $$\mathbf{H}_t = \mathbf{X}_t\mathbf{W}_{\textrm{xh}} + \mathbf{H}_{t-1}\mathbf{W}_{\textrm{hh}}$$
  $$\mathbf{O}_t = \mathbf{H}_t\mathbf{W}_{\textrm{hq}}$$

<!--en:c94ed2a5-->
- **Dois filhos de saída por estado oculto:** no grafo desenrolado, cada estado $\mathbf{H}_t$ (para $t < T$) alimenta dois nós seguintes: sua saída imediata $\mathbf{O}_t$ (via $\mathbf{W}_{\textrm{hq}}$) e o próximo estado $\mathbf{H}_{t+1}$ (via $\mathbf{W}_{\textrm{hh}}$).

<!--en:27d22530-->
- **Fluxo reverso (setas vermelhas):** pela diferenciação em modo reverso, o adjunto $\mathbf{G}_t = \partial L / \partial \mathbf{H}_t$ é a soma das duas setas vermelhas que chegam ao nó $\mathbf{H}_t$.

<!--en:1765444d-->
::: {.slide title="A Recursão Reversa para os Gradientes do Estado Oculto"}

<!--en:a925d76d-->
[Programação Dinâmica em Modo Reverso]{.kicker}

<!--en:d60d608c-->
- **Dois caminhos de entrada em $\mathbf{H}_t$:** como $\mathbf{H}_t$ alimenta tanto $\mathbf{O}_t$ quanto $\mathbf{H}_{t+1}$, seu adjunto $\mathbf{G}_t = \partial L / \partial \mathbf{H}_t \in \mathbb{R}^{b \times h}$ soma a sensibilidade local da saída e o adjunto futuro retropropagado (com $\mathbf{G}_{T+1} = \mathbf{0}$).

<!--en:bb10d0ce-->
- **Varredura reversa única em $O(T)$:** cada passo de $t = T$ até $1$ requer apenas uma GEMM $(b \times h) \times (h \times h)$ por $\mathbf{W}_{\textrm{hh}}^\top$.

<!--en:3cc52e3f-->
::: {.slide title="Desenrolando G_t: Potências Matriciais ao Longo das Defasagens"}

<!--en:1c69ce36-->
[Expansão Explícita em Potências Matriciais]{.kicker}

<!--en:ba8f388f-->
- **O operador de defasagem $k$:** um sinal de perda no passo $j$ atravessa a potência matricial de ordem $k^\textrm{th}$, $(\mathbf{W}_{\textrm{hh}}^\top)^k$ ($k = j - t$), para chegar a $\mathbf{H}_t$.

<!--en:e8de1fc6-->
- **Acumulação por produtos externos:** uma vez calculados $\mathbf{G}_{1:T}$, os gradientes dos pesos somam um produto externo por passo.

<!--en:1ca26e94-->
::: {.slide title="O Raio Espectral Governa o Crescimento das Potências Matriciais"}

<!--en:6de34a91-->
[Análise de Autovalores e Valores Singulares]{.kicker}

<!--en:4c93226c-->
- **Escalonamento exponencial assintótico ($\|(\mathbf{W}_{\textrm{hh}}^\top)^k\| \sim \rho^k$):** denotando por $\rho = \max_i |\lambda_i(\mathbf{W}_{\textrm{hh}})|$ o **raio espectral**, elevar $\mathbf{W}_{\textrm{hh}}^\top$ à potência $k^\textrm{th}$ escalona cada autovetor por $\lambda_i^k$:
  - **Desvanecimento ($\rho < 1$):** $\|(\mathbf{W}_{\textrm{hh}}^\top)^k\| \to 0$ exponencialmente.
  - **Explosão ($\rho > 1$):** o autoespaço dominante cresce como $\rho^k \to \infty$.
  - **Fronteira crítica ($\rho = 1$):** apenas $|\lambda_i| = 1$ preserva a norma em horizontes longos.

<!--en:d26f64dd-->
- **Crescimento transitório não normal:** se $\mathbf{W}_{\textrm{hh}}$ for assimétrica com $\sigma_{\max}(\mathbf{W}_{\textrm{hh}}) > 1 > \rho$, as normas podem subir temporariamente em defasagens pequenas antes de $\rho^k$ decair.

<!--en:446273d8-->
::: {.slide title="Como a Não Linearidade tanh Contrasta com a BPTT Linear"}

<!--en:ebd463cf-->
[Jacobianos de Estado Não Lineares]{.kicker}

<!--en:249fccea-->
- **Contração local estrita:** como $H_{t,i} \in (-1, 1)$, cada elemento de $\tanh'(z) = 1 - \mathbf{H}_t^2$ pertence a $(0, 1]$ e nunca amplifica um gradiente.

<!--en:e6891d48-->
- **A saturação acelera o desvanecimento:** sempre que uma unidade oculta satura perto de $\pm 1$, $1 - H_{t,i}^2 \approx 0$ estrangula o fluxo reverso de gradiente.

<!--en:ec353276-->
- **Multiplicador efetivo por passo:** mesmo quando $\rho(\mathbf{W}_{\textrm{hh}}) > 1$, o fator líquido por passo $\overline{(1 - H^2)} \cdot \rho(\mathbf{W}_{\textrm{hh}})$ pode ficar bem abaixo de $1$.

<!--en:200ac4fa-->
::: {.slide title="Configurando o Experimento de Horizonte de Gradiente (L = 64)"}

<!--en:ff4f0b47-->
[Sonda Empírica em Nossa RNN Treinada]{.kicker}

<!--en:250e4d3a-->
Para medir até que distância os gradientes realmente viajam dentro de nosso modelo de linguagem treinado da §{sec_rnn} ($d = 512, h = 128$, dropout $0.5$, cortado em $\theta = 1$), executamos a passagem direta da rede treinada sobre 256 segmentos de validação de comprimento $L = 64$ tokens:

<!--en:627e7c1f-->
- **Isolando a sensibilidade na defasagem $k$:** tomamos a perda de entropia cruzada na posição final $t = L$ e propagamos $\mathbf{G}_t$ de trás para frente por 64 passos via $\mathbf{G}_{t-1} = (\mathbf{G}_t \odot (1 - \mathbf{H}_t^2))\mathbf{W}_{\textrm{hh}}^\top$ sem somar perdas de saídas intermediárias.

<!--en:7ca5c6b8-->
::: {.slide title="Decaimento Medido do Gradiente Dentro da RNN Treinada"}

<!--en:84c7aa8a-->
[Resultados da Sonda Empírica]{.kicker}

<!--en:2f5122d5-->
Traçar a média geométrica da norma relativa do gradiente $\|\mathbf{G}_{L-k}\| / \|\mathbf{G}_L\|$ em função da defasagem $k \in \{0, \ldots, 63\}$ explica o horizonte curto observado na §{sec_rnn}:

<!--en:ae347504-->
- **Pesos grandes, desvanecimento rápido:** embora $\rho(\mathbf{W}_{\textrm{hh}}) \approx 1.80$, a saturação da $\tanh$ reduz a derivada média para $\overline{1 - H^2} \approx 0.27$.

<!--en:9551ad91-->
- **$\approx 0.55\times$ por passo:** os gradientes encolhem quase pela metade a cada passo ($1.80 \times 0.27 \approx 0.49$), caindo **abaixo de $1\%$ já na defasagem $k = 8$** e para $\sim 10^{-9}$ na defasagem 32.

<!--en:8d6f10ae-->
- **Memória efetiva curta:** as defasagens 2–4 retêm $10\text{--}35\%$ do sinal (onde Kneser–Ney também satura); além da defasagem 8, quase nenhum gradiente chega a $\mathbf{W}_{\textrm{hh}}$.

<!--en:7e351ec2-->
::: {.slide title="Por Que o Corte de Gradiente Corrige Explosão, mas Não Desvanecimento"}

<!--en:0b812df0-->
[Assimetria das Duas Patologias de Gradiente]{.kicker}

<!--en:e9eb2e91-->
- **O que o corte corrige (picos explosivos):** quando uma trajetória não saturada faz $\|\mathbf{g}\| \gg \theta$, reescalonar por $\theta/\|\mathbf{g}\|$ limita o tamanho do passo a $\eta\theta$ para que os parâmetros não divirjam.

<!--en:3b61fa10-->
- **O que o corte não consegue corrigir (razões desvanecentes):** multiplicar toda a soma de gradientes $\mathbf{g}$ por um único escalar reescalona igualmente os termos de defasagem $0$ e de defasagem $20$ — mantendo inalterada a razão $1 : 10^{-6}$ entre sinais de curto e de longo alcance.

<!--en:3bf611a7-->
::: {.slide title="Soluções Arquiteturais: Portas e Recorrências Lineares"}

<!--en:2e595180-->
[Prévia do Capítulo de Modelos de Espaço de Estados]{.kicker}

<!--en:5bd64a85-->
Superar o desvanecimento de gradientes exige reprojetar a transição recorrente de estado $g$ para que o jacobiano entre passos $\mathbf{J}_t = \partial \mathbf{H}_t / \partial \mathbf{H}_{t-1}$ tenha autovalores próximos de $1$ ao longo de direções de memória:

<!--en:d4306b64-->
| Família arquitetural | Mecanismo central de transição de estado | Por que os jacobianos permanecem próximos da unidade ($\mathbf{J}_t \approx \mathbf{I}$) |

<!--en:4308db6a-->
| **RNN $\tanh$ padrão (§{sec_rnn})** | $\mathbf{H}_t = \tanh(\mathbf{X}_t\mathbf{W}_{\textrm{xh}} + \mathbf{H}_{t-1}\mathbf{W}_{\textrm{hh}} + \mathbf{b}_{\textrm{h}})$ | $\mathbf{J}_t = \textrm{diag}(1 - \mathbf{H}_t^2)\mathbf{W}_{\textrm{hh}}^\top$ contrai em $\sim 0.5\times$ por passo sempre que unidades saturam |

<!--en:2e2b0097-->
| **RNNs com portas (LSTM, GRU — seção Redes Recorrentes com Portas)** | Estado aditivo de célula $\mathbf{C}_t = \mathbf{F}_t \odot \mathbf{C}_{t-1} + \mathbf{I}_t \odot \tilde{\mathbf{C}}_t$ com portas sigmoides aprendidas $\mathbf{F}_t \in (0, 1)^h$ | Quando a porta de esquecimento satisfaz $\mathbf{F}_t \approx \mathbf{1}$, $\partial \mathbf{C}_t / \partial \mathbf{C}_{t-1} = \textrm{diag}(\mathbf{F}_t) \approx \mathbf{I}$, criando uma via expressa de gradiente sem atenuação |

<!--en:566c7afb-->
| **Modelos estruturados de espaço de estados (SSMs / RNNs lineares — seções Recorrências Lineares e Modelos de Espaço de Estados)** | Recorrência linear de estado $\mathbf{h}_t = \mathbf{A}\mathbf{h}_{t-1} + \mathbf{B}\mathbf{x}_t$ com camadas não lineares na leitura | Remove por completo a saturação recorrente da $\tanh$ e restringe os autovalores de $\mathbf{A}$ para perto do disco unitário ($|\lambda_i| \le 1$) |

<!--en:6830b809-->
::: {.slide title="O Custo de Memória e Computação da BPTT na Sequência Completa"}

<!--en:1076c29f-->
[Gargalo de Sistemas em Fluxos Longos]{.kicker}

<!--en:e83275d1-->
- **A memória de ativações cresce linearmente com $T$ ($O(Tbh)$):** avaliar a passagem reversa no passo $t$ requer tanto $\mathbf{H}_t$ (para $1 - \mathbf{H}_t^2$) quanto $\mathbf{H}_{t-1}$ (para $\mathbf{H}_{t-1}^\top \mathbf{G}_t$). A diferenciação automática em modo reverso precisa reter todos os $T$ estados na VRAM até concluir a varredura reversa.

<!--en:29396e09-->
- **A latência por atualização escala como $O(T)$:** a BPTT completa ao longo de *The Time Machine* ($T = 65{,}741$ tokens) executaria $65{,}741$ passos diretos e $65{,}741$ passos reversos para **uma única atualização de pesos**.

<!--en:4801353c-->
::: {.slide title="BPTT Truncada: Desanexando o Estado entre Segmentos"}

<!--en:60f8f826-->
[Limitando Memória e Computação por Atualização]{.kicker}

<!--en:957d7954-->
A **retropropagação truncada através do tempo (TBPTT)** fatia uma sequência longa em segmentos fixos de comprimento $T_0$ (por exemplo, $T_0 = 32$ tokens) e interrompe a passagem reversa em cada fronteira de segmento:

<!--en:d7729d4b-->
- **O estado direto prossegue, o gradiente reverso para:** ao avançar por segmentos contíguos, o estado final $\mathbf{H}_{T_0}$ é passado como estado inicial do próximo segmento após **desanexá-lo** do grafo do autograd (interrompendo seu gradiente).

<!--en:81dfcba7-->
- **Memória $O(T_0 bh)$ e atualizações frequentes:** o autograd libera o grafo computacional de cada segmento imediatamente após sua atualização, limitando a memória a $T_0$ estados.

<!--en:dda28e5c-->
::: {.slide title="Contrapartidas Estatísticas dos Horizontes de Truncamento"}

<!--en:2f19acaa-->
[O Que o Truncamento Sacrifica]{.kicker}

<!--en:3e5ef95a-->
Truncar a retropropagação em janelas de comprimento $T_0$ troca atribuição de crédito por gradiente de longo alcance por memória limitada e embaralhamento paralelo de minilotes:

<!--en:c7e246ec-->
- **Horizonte rígido de atribuição de crédito de $T_0$ passos:** dentro de um segmento de comprimento $T_0 = 32$, a perda na posição $j \in \{1, \ldots, 32\}$ retropropaga por $j - 1$ passos dentro desse segmento (no máximo $31$ passos, $15.5$ passos em média) e **nunca envia gradiente através da fronteira desanexada** para o segmento precedente.

<!--en:8fb22010-->
- **Janelas de estado zero vs. fluxo contínuo desanexado:** na §{sec_rnn}, `d2l.TimeMachine` amostrou janelas embaralhadas de 32 tokens partindo de $\mathbf{H}_0 = \mathbf{0}$ para que os minilotes fossem i.i.d. para o SGD; o fluxo com estado carrega $\mathbf{H}_{T_0}$ entre segmentos para contexto de inferência, mas ainda bloqueia gradientes em $T_0$.

<!--en:9a9cb213-->
- **Qual horizonte limita primeiro?** Em nossa RNN $\tanh$ padrão, os gradientes já caem abaixo de $1\%$ na defasagem $k = 8 \ll T_0 = 32$ — de modo que o decaimento do jacobiano da célula, e não a janela de 32 tokens, é o gargalo ativo.

<!--en:ed072157-->
::: {.slide title="Teste de Conceitos: Jacobianos da BPTT, Corte e Desanexação"}

<!--en:929b7671-->
[Teste de Conceitos]{.kicker}

<!--en:de28a550-->
Teste seu entendimento sobre potências matriciais, desanexação do grafo e horizontes de gradiente:

<!--en:83dedc98-->
1. **Sensibilidade em uma janela de 32 tokens:** em uma RNN linear sobre uma janela de $T_0 = 32$ tokens, quantos jacobianos de passo separam a perda final em $t = 32$ do estado inicial $\mathbf{H}_1$, e por qual fator essa sensibilidade escala se $\rho(\mathbf{W}_{\textrm{hh}}) = 0.9$ em comparação com $\rho(\mathbf{W}_{\textrm{hh}}) = 1.1$?

<!--en:6e08b242-->
2. **O erro de esquecer a desanexação:** suponha que você treine uma RNN ao longo de 1000 segmentos consecutivos de 32 tokens em uma GPU, transportando `state` do segmento $s$ para o segmento $s+1$, mas esqueça de desanexar `state` (interromper seu gradiente) ao final de cada segmento. O que acontece com a memória da GPU e o tempo da passagem reversa nos segmentos $s = 1, 2, 3, \ldots$?

<!--en:41775312-->
3. **Ampliando a janela em uma RNN padrão:** se você retreinar nossa RNN $\tanh$ padrão da §{sec_rnn} com `num_steps = 128` em vez de `num_steps = 32`, sua curva de perda de validação por posição continuará melhorando além do token 3? Por que sim ou por que não?

<!--en:c48c9bf0-->
::: {.slide title="Teste de Conceitos: Jacobianos da BPTT, Corte e Desanexação (Respostas)"}

<!--en:929b7671-2-->
[Teste de Conceitos]{.kicker}

<!--en:557b98b6-->
**Respostas:**

<!--en:85faa7e0-->
1. **$31$ jacobianos:** em $\rho = 0.9$, $0.9^{31} \approx 0.038$ ($96\%$ perdidos); em $\rho = 1.1$, $1.1^{31} \approx 19.2$. Deslocar $\rho$ em $\pm 10\%$ em torno de $1.0$ altera a norma do gradiente em 32 passos por **$500\times$**.

<!--en:c0b51654-->
2. **Crescimento ilimitado do grafo (OOM):** sem a desanexação, o segmento $s$ permanece conectado aos grafos computacionais de todos os segmentos anteriores $1, \ldots, s-1$. O tempo da passagem reversa e a memória de GPU crescem linearmente como $O(s \cdot T_0)$ a cada passo até faltar memória.

<!--en:8593d284-->
3. **Não:** como o decaimento medido de $\approx 0.55$ por passo atenua os gradientes para menos de $1\%$ dentro de 8 passos independentemente do comprimento da janela, estender $T_0$ de $32 \to 128$ não acrescenta nenhum sinal útil de gradiente de longo alcance.

<!--en:e91860ab-->
::: {.slide title="Resumo: Retropropagação Através do Tempo (BPTT)"}

<!--en:408fcbdb-->
[Principais Conclusões da Seção]{.kicker}

<!--en:45722085-->
| Conceito / mecanismo | Expressão matemática | Escalonamento / assintótica | Consequência prática |

<!--en:7a492e95-->
| **Recursão reversa linear** | $\mathbf{G}_t = \nabla_{\mathbf{O}_t} L\,\mathbf{W}_{\textrm{hq}}^\top + \mathbf{G}_{t+1}\mathbf{W}_{\textrm{hh}}^\top$ | Varredura reversa $O(T)$ ($1$ GEMM/passo) | Diferenciação automática exata em modo reverso no grafo desenrolado |

<!--en:411a1b53-->
| **Expansão desenrolada na defasagem $k$** | $\mathbf{G}_t = \sum_{j=t}^T \nabla_{\mathbf{O}_j} L\,\mathbf{W}_{\textrm{hq}}^\top (\mathbf{W}_{\textrm{hh}}^\top)^{j-t}$ | $\|(\mathbf{W}_{\textrm{hh}}^\top)^k\| \sim \rho(\mathbf{W}_{\textrm{hh}})^k$ | $\rho < 1 \implies$ desvanecimento; $\rho > 1 \implies$ explosão |

<!--en:629e20c2-->
| **BPTT não linear com $\tanh$** | $\mathbf{G}_{t-1} = \nabla_{\mathbf{O}_{t-1}} L\,\mathbf{W}_{\textrm{hq}}^\top + (\mathbf{G}_t \odot (1 - \mathbf{H}_t^2))\mathbf{W}_{\textrm{hh}}^\top$ | Decaimento medido $\approx 0.55$ por passo (estimativa $\overline{(1 - H^2)}\,\rho \approx 0.49$) | Norma do gradiente cai abaixo de $1\%$ em $\sim 8$ passos apesar de $\rho \approx 1.8$ |

<!--en:d8f2b09c-->
| **Gradientes de parâmetros compartilhados** | $\nabla_{\mathbf{W}_{\textrm{hh}}} L = \sum_{t=1}^T \mathbf{H}_{t-1}^\top \mathbf{G}_t$, $\nabla_{\mathbf{W}_{\textrm{xh}}} L = \sum_{t=1}^T \mathbf{X}_t^\top \mathbf{G}_t$ | Soma de $T$ produtos externos; requer guardar $\mathbf{H}_{1:T}$ | Dominados por termos de pequena defasagem ($j - t \le 3$) quando gradientes desvanecem |

<!--en:a5323c02-->
| **Corte global de gradiente** | $\mathbf{g} \leftarrow \min(1, \theta / \|\mathbf{g}\|)\mathbf{g}$ | Fator escalar uniforme sobre toda a soma $\mathbf{g}$ | Elimina picos explosivos de atualização; não altera a razão curto vs. longo alcance |

<!--en:4adf1b16-->
| **BPTT truncada (`detach`)** | Interrompe gradiente nas fronteiras de segmentos de comprimento $T_0$ | Limita memória a $O(T_0 bh)$ por atualização | Horizonte máximo de atribuição de crédito $k < T_0$; obrigatória em fluxos longos |
