<!--en:f28333bc-->
# Métodos Adaptativos

<!--en:b4d32036-->
Os transformers neste livro, assim como a maioria das grandes redes neurais, são treinados com o Adam ou sua variante AdamW (na :numref:`sec_adamw`) em vez da simples descida de gradiente estocástica. Uma razão primordial é o tamanho de passo. Os métodos da :numref:`sec_mdl-stochastic-gradient-methods` aplicam um único tamanho de passo a todas as coordenadas, ajustando-o apenas ao longo do tempo. Contudo, uma rede moderna tem de $10^7$ a $10^{11}$ parâmetros cujas curvaturas diferem por ordens de grandeza e são desconhecidas de antemão. Quando todas as coordenadas compartilham um único tamanho de passo, a direção mais íngreme limita o passo e as direções planas mal se movem. Esta seção pergunta como um otimizador pode escolher um tamanho de passo separado para cada coordenada apenas a partir dos gradientes — e onde essa estratégia deixa de funcionar.

<!--en:6cd120e1-->
Nosso exemplo recorrente ilustra o quanto está em jogo. Considere o vale estreito $f(\mathbf{x}) = \tfrac12\bigl(x_1^2 + 1000\, x_2^2\bigr)$ partindo de $(1, 1)$. A descida de gradiente com o único tamanho de passo ótimo, $\eta = 2/1001$, precisa de 6160 passos para levar $f$ abaixo de $10^{-8}$, porque um passo pequeno o suficiente para manter $x_2$ estável é mil vezes pequeno demais para $x_1$. O método da bola pesada da :numref:`sec_mdl-gradient-based-optimization`, que soma uma fração do passo anterior a cada novo passo, reduz isso para 296 passos. (Ambas as contagens ficam um pouco abaixo dos $6{,}908$ e $315$ passos citados lá, porque aquela seção parava na distância ao minimizador e esta para no valor de $f$.) Um otimizador que dá a cada coordenada seu próprio tamanho de passo, estimado puramente a partir dos gradientes observados, precisa de apenas algumas dezenas. Ainda mais impressionante é aquilo de que essa contagem não depende: torne o vale cem vezes mais estreito, e a contagem de iterações cresce em apenas seis passos.

<!--en:3879fea3-->
Contagens chamativas como essas são fáceis de produzir e fáceis de interpretar mal, de modo que grande parte desta seção dedica-se a tornar a comparação justa. Executaremos o método da bola pesada em suas configurações teoricamente ótimas, daremos ao Adam uma varredura simples de tamanhos de passo e também rotacionaremos o vale em $45^\circ$. Sob esse teste mais justo, a vantagem do Adam parece bem diferente do que a primeira contagem sugere.

<!--en:bf050975-->
O mecanismo subjacente é simples: dividir o passo de cada coordenada pela raiz do valor quadrático médio (RMS) de seus gradientes passados, como fazem o AdaGrad, o RMSProp e o Adam. Primeiro demonstramos que essa normalização torna o Adam cego à escala de cada coordenada e, em seguida, acompanhamos essa simetria até as fronteiras em que ela se rompe: uma rotação do vale, uma sequência periódica de perdas convexas, o decaimento de pesos, os passos iniciais do treinamento e a estrutura matricial de uma camada. Dois resultados têm maior peso: a proposição de invariância de escala e a análise de pontos fixos do AdamW. As cotas de arrependimento do AdaGrad e os precondicionadores estruturados ao final podem ser pulados em uma primeira leitura. Em toda a seção, $t$ indexa os passos do otimizador, $h_i$ denota a curvatura da coordenada $i$ e $\lambda$ é o coeficiente de decaimento de pesos.

<!--en:b8cb0084-->
## Tamanhos de Passo por Coordenada

<!--en:048b9652-->
### Uma Quadrática Diagonal

<!--en:9f17ce41-->
A descida de gradiente em uma quadrática exige um número de passos proporcional ao número de condicionamento $\kappa = h_{\max}/h_{\min}$, pois seu único tamanho de passo deve permanecer abaixo de $2/h_{\max}$ (na :numref:`sec_mdl-gradient-based-optimization`). O cenário mais simples em que uma solução se torna visível é a quadrática diagonal de duas variáveis,

<!--en:40c33980-->
Como cada derivada parcial depende apenas de sua própria coordenada, nada obriga as duas coordenadas a compartilhar um tamanho de passo. Com um passo separado $\eta_i$ para cada coordenada, $x_i$ é atualizado para $x_i - \eta_i h_i x_i = (1 - \eta_i h_i)\, x_i$, e escolher $\eta_i = 1/h_i$ leva cada coordenada a zero em um único passo. Para $h = (1, 1000)$, os passos ideais são $1$ e $10^{-3}$. Esse é o método de Newton para uma hessiana diagonal, e o número de condicionamento desaparece da contagem de iterações.

<!--en:9c090f49-->
Dois obstáculos separam esse ideal de um otimizador prático: as curvaturas $h_i$ são desconhecidas e mudam ao longo do treinamento, e os gradientes que observamos são estimativas ruidosas de minilotes. Precisamos, portanto, inferir o tamanho de passo de cada coordenada apenas a partir dos gradientes, usando a magnitude do gradiente como substituto. Na quadrática diagonal, o elemento de gradiente $g_i = h_i x_i$ tem magnitude $h_i |x_i|$. Sempre que as coordenadas têm tamanhos comparáveis, uma coordenada com gradientes grandes também tem alta curvatura, de modo que dividir pela magnitude de seu gradiente equivale efetivamente a dividir por sua curvatura. Quando as coordenadas diferem acentuadamente em escala, contudo, $g_i/|g_i|$ continua tendo magnitude unitária: a normalização fixa a distância percorrida por passo em $\eta$, em vez de dar o verdadeiro passo de Newton $x_i$.

<!--en:6bfb8f01-->
### AdaGrad

<!--en:e90d9fc2-->
Curvaturas variadas são uma razão para dar a cada coordenada seu próprio tamanho de passo. Uma segunda razão, independente, é que as coordenadas são atualizadas com frequências muito diferentes. Um tamanho de passo global decrescente como $\eta/\sqrt{t}$ (a escolha clássica em otimização convexa online e não suave) trata todas as coordenadas de modo idêntico. Suponha que a coordenada 1 receba um gradiente de $\pm 1$ em cada passo enquanto a coordenada 2 receba um apenas uma vez a cada $10^4$ passos, como ocorre com o peso de uma palavra rara em um modelo de saco de palavras. Em $t = 10^4$, um cronograma global reduz ambos os tamanhos de passo a $\eta/100$, de modo que a única evidência sobre a coordenada rara a desloca em apenas um centésimo de $\eta$. Se, em vez disso, cada coordenada acumular seus próprios gradientes ao quadrado, as somas acumuladas serão $10^4$ e $1$, e dividir $\eta$ por suas raízes quadradas dará $\eta/100$ à coordenada ativa enquanto mantém a coordenada rara em $\eta$.

<!--en:521c1141-->
Esse é o **AdaGrad** :cite:`Duchi.Hazan.Singer.2011`. Escreva $\mathbf{g}_t \odot \mathbf{g}_t$ para o vetor dos elementos do gradiente elevados ao quadrado (abreviado como $\mathbf{g}_t^2$ daqui em diante), com raízes quadradas e divisões de vetores aplicadas da mesma forma elemento a elemento. O AdaGrad mantém a soma acumulada $\mathbf{s}_t$ dos gradientes ao quadrado e divide o passo por sua raiz quadrada:

<!--en:04ee4944-->
partindo de $\mathbf{s}_0 = \mathbf{0}$, em que uma pequena constante $\epsilon$ evita a divisão por zero (a :numref:`sec_adam` no texto principal coloca $\epsilon$ dentro da raiz quadrada, o que não faz diferença qualitativa aqui). O tamanho de passo de cada coordenada passa a decair de acordo com seu próprio histórico de gradientes, e não com a contagem global de passos.

<!--en:a5e0521d-->
*A visão métrica.* A descida mais íngreme depende de como medimos o comprimento do passo. Sob a norma ponderada $\|\mathbf{d}\|_{\mathbf{P}} = \sqrt{\mathbf{d}^\top \mathbf{P}\, \mathbf{d}}$ para uma matriz positiva definida $\mathbf{P}$, a direção de descida mais íngreme é $-\mathbf{P}^{-1}\nabla f$ (Exercício :exref:`ex_mdl-gradient-based-optimization-show-that-is-de` da :numref:`sec_mdl-gradient-based-optimization`). O AdaGrad é a descida mais íngreme na métrica diagonal $\mathbf{P}_t = \mathrm{diag}(\sqrt{\mathbf{s}_t})$: mover-se ao longo da coordenada $i$ é penalizado na proporção da evidência acumulada $\sqrt{\sum_{\tau \le t} g_{\tau,i}^2}$ de que seu gradiente tem sido grande. Uma matriz como $\mathbf{P}_t$ que reescalona o gradiente antes de dar o passo é chamada de **precondicionador**. Enquanto o método de Newton usa a curvatura verdadeira $\mathrm{diag}(h_i)$, o AdaGrad a substitui pelo histórico de gradientes (Exercício :exref:`ex_mdl-adaptive-stochastic-methods-adagrad-metric-view`).

<!--en:4309c785-->
*A visão do arrependimento.* O AdaGrad foi originalmente projetado para **otimização convexa online**, na qual perdas convexas $f_1, f_2, \ldots$ chegam uma por vez e o aprendiz deve escolher $\mathbf{x}_t$ antes de ver $f_t$. O desempenho ao longo de $T$ rodadas é medido pelo **arrependimento** (regret), $\sum_{t=1}^T f_t(\mathbf{x}_t) - \min_{\mathbf{x}} \sum_{t=1}^T f_t(\mathbf{x})$: o excesso acumulado de perda em relação ao melhor ponto fixo escolhido em retrospecto. Um algoritmo aprende nesse arcabouço quando seu arrependimento médio (arrependimento dividido por $T$) tende a zero.

<!--en:69eba129-->
Em um conjunto convexo de diâmetro euclidiano $D_2$ com gradientes limitados $\|\mathbf{g}_t\| \le G$, a descida de gradiente online com tamanho de passo global ajustado atinge arrependimento de ordem $D_2 G \sqrt{T}$ (demonstrado no Exercício :exref:`ex_mdl-adaptive-stochastic-methods-regret-ogd`). O AdaGrad, em contrapartida, atinge arrependimento de ordem :cite:`Duchi.Hazan.Singer.2011`

<!--en:500e447f-->
em que $D_\infty$ é o diâmetro do conjunto na norma $\ell_\infty$. Cada uma das $d$ coordenadas paga apenas por seu próprio histórico de gradientes, e não pela norma de gradiente de pior caso entre todas as coordenadas.

<!--en:d259a5e5-->
Na caixa $[-1, 1]^d$, temos $D_2 = \sqrt{d}\, D_\infty$. Quando a massa do gradiente se concentra em um pequeno subconjunto de coordenadas, a cota do AdaGrad chega a ser até $\sqrt{d}$ vezes menor; quando a massa se espalha uniformemente pelas coordenadas, as duas cotas coincidem. Para gradientes one-hot que atingem a coordenada $i$ com probabilidade $p_i$, a razão esperada entre as duas cotas é no máximo $\sum_i \sqrt{p_i}/\sqrt{d}$ (Exercício :exref:`ex_mdl-adaptive-stochastic-methods-concentrated-gradients`). Para $p_i$ uniforme, essa razão é $1.00$ mesmo que cada gradiente individual seja esparso, ao passo que para frequências de palavras seguindo a lei de Zipf com expoente $1$ em $d = 10^4$ ela cai para $0.63$. A vantagem do AdaGrad vem, portanto, da *concentração* da massa do gradiente em certas coordenadas, e não da esparsidade por si só.

<!--en:150aae49-->
A raiz quadrada na :eqref:`eq_mdl-opt-adagrad` não é arbitrária: ela é o expoente exato que equilibra os dois termos concorrentes na demonstração do arrependimento (Exercício :exref:`ex_mdl-adaptive-stochastic-methods-regret-ogd`c).

<!--en:3820097b-->
Fora da otimização convexa online, contudo, a acumulação ilimitada torna-se a principal fraqueza do AdaGrad. Sob ruído persistente de gradiente com variância $\sigma^2$, a soma cresce como $s_{t,i} \approx \sigma^2 t$, de modo que o tamanho de passo efetivo encolhe como $\eta/(\sigma\sqrt{t})$. O AdaGrad traz, assim, um cronograma embutido de decaimento atrelado à contagem de passos em vez do progresso da otimização. Essa taxa $1/\sqrt{t}$ é ótima para o arrependimento convexo, mas em execuções longas de treinamento não convexo ela faz o tamanho de passo decair implacavelmente quer a perda ainda esteja melhorando ou não, deixando quase nenhum tamanho de passo quando o otimizador chega a um platô tardio.

<!--en:edc5ebc3-->
### RMSProp

<!--en:5ed10ad8-->
O **RMSProp** :cite:`Tieleman.Hinton.2012` corrige esse decaimento substituindo a soma histórica completa por uma média móvel exponencial, mantendo a estimativa de escala sensível aos gradientes recentes:

<!--en:b940d53b-->
Desenrolar a recursão mostra que $\mathbf{v}_t$ atribui ao gradiente ao quadrado de $k$ passos atrás o peso $(1 - \beta_2)\beta_2^k$, de modo que gradientes antigos perdem metade do peso aproximadamente a cada $\log 2/(1 - \beta_2)$ passos — a cada 7 passos no habitual $\beta_2 = 0.9$ do RMSProp, e a cada 693 passos em $\beta_2 = 0.999$. Os tamanhos de passo deixam de se anular por construção. A contrapartida é que qualquer gradiente grande isolado é esquecido nessa mesma escala de tempo, uma vulnerabilidade que exploraremos em um contraexemplo mais adiante.

<!--en:2f22123d-->
### Adam e Sua Correção de Viés

<!--en:7c73fcf4-->
O **Adam** :cite:`Kingma.Ba.2014` combina a estimativa de segundo momento do RMSProp com uma média móvel exponencial do próprio gradiente e corrige ambas as médias por sua inicialização em zero. Na notação da :numref:`sec_adam`, a atualização escreve-se

<!--en:533062a7-->
com $\mathbf{m}_0 = \mathbf{v}_0 = \mathbf{0}$ e os padrões habituais $\beta_1 = 0.9$, $\beta_2 = 0.999$ e $\epsilon = 10^{-8}$. O primeiro momento $\mathbf{m}_t$ é a velocidade da bola pesada da :numref:`subsec_mdl-momentum-acceleration` reescalonada por $1 - \beta_1$, o que transforma uma soma acumulada em uma média ponderada e suaviza o ruído de minilote ao longo do qual o RMSProp puro caminha diretamente.

<!--en:37466fe4-->
Dividir por $1 - \beta_2^t$ compensa a partida em $\mathbf{v}_0 = \mathbf{0}$. Desenrolar a recursão fornece $\mathbf{v}_t = (1 - \beta_2) \sum_{\tau \le t} \beta_2^{\,t-\tau}\, \mathbf{g}_\tau^2$. Se a escala do gradiente ao quadrado for estacionária, com $\mathbb{E}[\mathbf{g}_\tau^2] = \overline{\mathbf{g}^2}$ para todo $\tau$, somar a série geométrica produz

<!--en:7dfcc360-->
Assim, $\hat{\mathbf{v}}_t$ é uma estimativa não viesada de $\overline{\mathbf{g}^2}$ em todo passo $t$ sob estacionariedade, e o mesmo cálculo com $\beta_1$ mostra que $\hat{\mathbf{m}}_t$ é não viesado para o gradiente médio.

<!--en:7e2584b3-->
Sem essa correção, o déficit de inicialização é grande e duradouro: no padrão $\beta_2 = 0.999$, $\mathbf{v}_{10}$ captura apenas cerca de $1\%$ de seu alvo estacionário e, mesmo em $t = 1000$, atingiu apenas $63\%$ (na :numref:`sec_adam`). Mais impressionante é como o erro evolui ao longo do tempo. Omitir ambas as correções de viés distorce a escala da atualização $\mathbf{m}_t/\sqrt{\mathbf{v}_t}$ pelo fator $(1 - \beta_1^t)/\sqrt{1 - \beta_2^t}$, que começa em $3.16$ em $t = 1$ e, talvez surpreendentemente, sobe até um pico de $6.6$ em $t = 12$. A média de primeiro momento preenche-se em cerca de dez passos, enquanto a média de segundo momento precisa de cerca de mil. A :numref:`fig_mdl-opt-bias-correction` traça tanto o déficit quanto a consequente inflação do passo.

<!--en:fcba4800-->
![Correção de viés no Adam. Esquerda: partindo de zero, a média móvel $\mathbf{v}_t$ captura apenas a fração $1-\beta_2^t$ da escala do gradiente ao quadrado ($63\%$ em $t=1000$ para $\beta_2=0.999$); dividir por $1-\beta_2^t$ restaura a escala completa em cada passo. Direita: sem correção de viés, a atualização $\mathbf{m}_t/\sqrt{\mathbf{v}_t}$ é inflada por $(1-\beta_1^t)/\sqrt{1-\beta_2^t}$, começando em $3.16$ em $t=1$, atingindo o pico de $6.6$ em $t=12$ à medida que o numerador se preenche em dez passos enquanto o denominador leva mil, e retornando a $1$ apenas na escala de tempo $1/(1-\beta_2)$. O Adam sem correção dá, assim, seus maiores passos justamente quando seu precondicionador se apoia no menor número de gradientes.](../img/mdl-opt-bias-correction.svg)

<!--en:c1db5e82-->
Mesmo um $\hat{\mathbf{v}}_t$ não viesado não torna o próprio tamanho de passo não viesado. Como o Adam divide por $\sqrt{\hat{\mathbf{v}}_t}$ em vez de $\hat{\mathbf{v}}_t$, a concavidade da raiz quadrada enviesa o denominador para baixo: pela desigualdade de Jensen, $\mathbb{E}\sqrt{\hat{v}_t} < \sqrt{\mathbb{E}[\hat{v}_t]}$, a menos que $\hat{v}_t$ seja constante. O primeiro passo é o caso extremo. Em $t = 1$, $\hat{m}_1 = g_1$ e $\sqrt{\hat{v}_1} = |g_1|$, de modo que a razão é $\mathrm{sign}(g_1)$ e o passo tem magnitude $\eta$ em cada coordenada, qualquer que seja o gradiente, em vez de $\eta\,|g_1|/\sigma$ para um gradiente de escala $\sigma$. Examinamos o quanto isso importa na :numref:`subsec_mdl-schedules-warmup`.

<!--en:b651f2b7-->
### Invariância de Escala

<!--en:a4db9f9c-->
Em nosso exemplo inicial, $h_2 = 1000\, h_1$, mas o Adam atravessa o vale como se essa razão de mil vezes não existisse. O motivo é uma simetria exata da atualização, e ela constitui o resultado central desta seção.

<!--en:cc559ffa-->
**Proposição (o Adam ignora a escala de cada coordenada).** *Sejam $\epsilon = 0$ e $\mathbf{C} = \mathrm{diag}(c_1, \ldots, c_d)$ com todo $c_i > 0$. Suponha que dois problemas tenham gradientes relacionados por $\nabla \tilde{f}(\mathbf{x}) = \mathbf{C}\, \nabla f(\mathbf{x})$ em todo $\mathbf{x}$. Então o Adam com os mesmos $\beta_1$, $\beta_2$, cronograma de passos e ponto inicial produz iterados idênticos em ambos os problemas, desde que as atualizações permaneçam definidas.*

<!--en:2fc71354-->
Em outras palavras, o segundo problema é o primeiro com o gradiente da coordenada $i$ reescalonado por uma constante positiva $c_i$. Denotamos suas quantidades com um til.

<!--en:e02a93e7-->
**Demonstração.** Procedemos por indução em $t$. Suponha que os iterados coincidam até $\mathbf{x}_t$. Então $\tilde{\mathbf{g}}_\tau = \mathbf{C}\mathbf{g}_\tau$ para todo $\tau \le t$. Como as recursões para $\mathbf{m}$ e $\mathbf{v}$ são lineares em $\mathbf{g}_\tau$ e $\mathbf{g}_\tau^2$, obtemos $\tilde{m}_{t,i} = c_i m_{t,i}$ e $\tilde{v}_{t,i} = c_i^2 v_{t,i}$. Os denominadores da correção de viés são os mesmos escalares nos dois problemas, de modo que a razão corrigida $\hat{m}_{t,i}/\sqrt{\hat{v}_{t,i}}$ do segundo problema é $c_i \hat{m}_{t,i}/(c_i \sqrt{\hat{v}_{t,i}}) = \hat{m}_{t,i}/\sqrt{\hat{v}_{t,i}}$. As atualizações, portanto, coincidem, resultando em $\tilde{\mathbf{x}}_{t+1} = \mathbf{x}_{t+1}$. $\blacksquare$

<!--en:8b8b3462-->
Na quadrática diagonal, $\nabla f(\mathbf{x}) = \mathrm{diag}(h)\,\mathbf{x}$ é simplesmente o gradiente da tigela redonda $\tfrac12\|\mathbf{x}\|^2$ multiplicado por $\mathbf{C} = \mathrm{diag}(h)$. Consequentemente, o Adam no vale $1000{:}1$ traça, passo a passo, exatamente a mesma trajetória que o Adam na tigela redonda — e, na tigela, duas coordenadas iniciadas com valores iguais permanecem iguais para sempre. Cada coordenada segue a mesma iteração unidimensional em $\tfrac12 x^2$,

<!--en:b56dc9eb-->
em que $\hat{v}_t$ calcula a média dos quadrados passados $x_\tau^2$ para $\tau \le t$. Como os iterados anteriores eram maiores, $\sqrt{\hat{v}_t}$ supera $|x_t|$ a partir do segundo passo, de modo que cada atualização se desloca menos que $\eta$ e contrai geometricamente pelo fator $1 - \eta/\sqrt{\hat{v}_t}$. Em $\eta = 0.1$, esse fator se aperta de $0.9$ em $t = 1$ para $0.67$ em $t = 48$ à medida que $\hat{v}_t$ alcança os iterados decrescentes. Os iterados em si são completamente independentes de $h_2/h_1$. Apenas o teste de parada depende da razão de curvaturas, porque $f(\mathbf{x}_t) = \tfrac12(h_1 + h_2)\, x_t^2$ pondera o iterado comum pelas curvaturas. Tornar o vale muito mais estreito deve, portanto, acrescentar apenas um punhado de passos de contração geométrica, nunca um fator de $\kappa$.

<!--en:1e4bfbe8-->
Aquilo de que a contagem de passos *de fato* depende é a distância inicial medida em unidades de $\eta$, já que os passos iniciais têm comprimento aproximado $\eta$ por coordenada independentemente da curvatura. Um experimento na próxima subseção verifica diretamente ambas as previsões.

<!--en:b77b3ded-->
Em resumo, o Adam mede cada coordenada em unidades do tamanho de seu próprio gradiente, tornando invisível para ele o reescalonamento por coordenada. Três ressalvas delimitam essa invariância. Primeiro, $\epsilon > 0$ quebra a simetria assim que os gradientes de uma coordenada diminuem até a ordem de $\epsilon$. Segundo, a proposição nada diz sobre uma mudança de base que misture coordenadas, o que testaremos a seguir no vale rotacionado. Terceiro, o Adam não é em geral uma descida pelo sinal: sua atualização reduz-se ao **passo de sinal** $\eta\,\mathrm{sign}(\mathbf{g}_t)$ em apenas três casos especiais: em $t = 1$; quando $\beta_1 = \beta_2 = 0$ (Exercício :exref:`ex_mdl-adaptive-stochastic-methods-rotation-sensitivity`d); e, para $\beta_1 = 0$, sempre que a magnitude do gradiente de cada coordenada permanece constante ao longo da memória de $\hat{\mathbf{v}}$.

<!--en:599b401d-->
## Reescalonamento de Coordenadas e Seus Limites

<!--en:19e92af2-->
### Vales Alinhados e Rotacionados

<!--en:5b375ea8-->
Quanto dos 6160 passos da descida de gradiente o simples reescalonamento de coordenadas elimina, e esse ganho sobrevive quando o vale é rotacionado? Para separar o reescalonamento por coordenada do momento, comparamos quatro métodos: descida de gradiente em seu único tamanho de passo ótimo; bola pesada em seu tamanho de passo e momento ótimos; Adam com $\beta_1 = 0$, que apenas reescalona; e Adam com seu momento padrão $\beta_1 = 0.9$. Para rotacionar o problema por um ângulo $\theta$, substituímos $\mathrm{diag}(h)$ por $\mathbf{A}_\theta = \mathbf{R}_\theta\, \mathrm{diag}(h)\, \mathbf{R}_\theta^\top$, em que $\mathbf{R}_\theta$ é a matriz de rotação de $2 \times 2$, e rotacionamos junto o ponto inicial, $\mathbf{x}_0 = \mathbf{R}_\theta (1, 1)^\top$, de modo que o ponto inicial preserve as mesmas componentes ao longo de ambos os eixos de curvatura. Em $\theta = \pi/4$, isso fornece $\mathbf{A} = \left(\begin{smallmatrix}500.5 & -499.5\\ -499.5 & 500.5\end{smallmatrix}\right)$. O código abaixo define o vale, um laço que conta os passos até atingir a tolerância-alvo e as três atualizações de otimizador.

<!--en:4908b919-->
Antes de ler as contagens de passos, repare em qual informação é fornecida a cada método. A descida de gradiente e o método da bola pesada rodam em suas configurações teoricamente ótimas, calculadas em forma fechada a partir das curvaturas verdadeiras $1$ e $1000$. Essa é uma vantagem generosa, já que na prática ninguém conhece as curvaturas extremas de uma rede neural. O Adam não tem fórmula fechada; por isso damos a ele o que um profissional usaria: uma varredura em escala logarítmica de sete tamanhos de passo de $0.002$ a $2$ (espaçados por fatores de cerca de três), lendo cada linha em seu melhor elemento. A grade pula deliberadamente $\eta = 1$: como o primeiro passo do Adam tem comprimento $\eta$ em cada coordenada (na :numref:`subsec_mdl-schedules-warmup`), partir de $(1, 1)$ com $\eta = 1$ cairia diretamente na origem em um passo. Isso seria uma coincidência do ponto inicial, não uma medida justa da velocidade do otimizador.

<!--en:3e6314ec-->
Considere primeiro o vale alinhado. Apenas o reescalonamento por coordenada ($\beta_1 = 0$) precisa de só 22 passos em seu melhor tamanho de passo, contra 6160 da descida de gradiente e 296 da bola pesada — treze vezes menos passos do que um método de bola pesada informado de ambas as curvaturas verdadeiras, vindos de um otimizador que desconhece as duas. Essa linha também esclarece o que o ajuste do Adam realmente calibra. A contagem de iterações escala aproximadamente como $1/\eta$, porque os passos iniciais têm comprimento próximo de $\eta$ e a contagem total reflete sobretudo a distância ao minimizador medida em comprimentos de passo. Nos dois maiores tamanhos de passo, porém, apenas o reescalonamento nunca converge: o iterado ultrapassa o mínimo e acomoda-se em um ciclo que faz cada coordenada saltar entre $+\eta/2$ e $-\eta/2$. O Adam trocou, assim, uma incógnita (a curvatura) por outra: a distância ao minimizador em unidades de $\eta$.

<!--en:65d8a2e1-->
Acrescentar o momento padrão do Adam ($\beta_1 = 0.9$) leva a contagem para entre 165 e 205 passos ao longo de toda a faixa de tamanhos de passo de $0.02$ a $2$. Dois aspectos se destacam. O primeiro é a robustez: uma variação de cem vezes em $\eta$ desloca a contagem de iterações em apenas um quarto, e os dois maiores tamanhos de passo que ciclavam indefinidamente sem momento agora convergem de forma limpa porque a média do momento amortece a alternância de sinais. A bola pesada não desfruta dessa margem: seu tamanho de passo ótimo fica a menos de $0.1\%$ de seu limite de estabilidade $(2 + 2\beta)/\lambda_{\max}$ (Exercício :exref:`ex_mdl-gradient-based-optimization-edge-of-stability-momentum`a da :numref:`sec_mdl-gradient-based-optimization`), de modo que seu resultado de 296 passos pressupõe conhecimento quase exato da maior curvatura. O segundo aspecto é o preço dessa robustez: o momento torna o Adam cerca de sete vezes mais lento do que apenas o reescalonamento. A causa é o limite de contração $\sqrt\beta$ da :numref:`subsec_mdl-momentum-acceleration`: uma iteração com momento $\beta$ contrai qualquer modo com raízes complexas à taxa $\sqrt\beta$ por passo, e não mais rápido. Após o reescalonamento por coordenada, ambas as coordenadas evoluem efetivamente em uma tigela redonda com número de condicionamento um, na qual o momento ótimo é zero. Com $\beta_1 = 0.9$, o fator de contração é $\sqrt{0.9} \approx 0.95$ por passo, o que prevê cerca de 230 passos para atingir a tolerância, em estreita concordância com as contagens observadas. O momento que acelera o avanço em um vale mal condicionado age como freio em uma tigela redonda, mas o padrão do Adam o aplica incondicionalmente.

<!--en:7bd57a4e-->
Passemos agora ao vale rotacionado. A descida de gradiente e a bola pesada exigem exatamente o mesmo número de passos de antes, pois suas atualizações são invariantes por rotação e simplesmente giram junto com o problema. As atualizações do Adam não são. Apenas o reescalonamento deixa de atingir a tolerância em todos os tamanhos de passo da grade. O Adam com momento converge, mas apenas perto da extremidade superior da grade: sua melhor contagem é 559 em $\eta = 2$, quase o dobro dos 296 da bola pesada, e no menor tamanho de passo ele precisa de 12 862 passos — o dobro da descida de gradiente simples. Sua robustez ao tamanho de passo também desaparece, com contagens que agora abrangem uma faixa de mais de vinte vezes ao longo da grade.

<!--en:6ef861f0-->
O veredito justo tem, portanto, duas metades. Quando os eixos coordenados alinham-se às direções principais de curvatura, o reescalonamento por coordenada supera uma bola pesada perfeitamente ajustada por uma ordem de grandeza exigindo muito menos conhecimento prévio. Quando o vale é rotacionado, o benefício do reescalonamento diagonal desaparece por completo; toda convergência restante provém do momento, e uma bola pesada bem ajustada cumpre essa tarefa duas vezes mais rápido. Examinemos ambas as metades mais de perto.

<!--en:acd76d3c-->
No vale alinhado, nossa proposição de invariância de escala prevê que ambas as coordenadas seguem iterados idênticos enquanto a coordenada rígida recebe um passo efetivo mil vezes menor. Abaixo, imprimimos os iterados e os tamanhos de passo efetivos $\eta/\sqrt{\hat{\mathbf{v}}_t}$ do Adam apenas com reescalonamento ($\epsilon = 0$, $\eta = 0.1$). As duas últimas linhas testam o que realmente controla a contagem de iterações variando a razão de curvaturas por cinco ordens de grandeza e afastando o ponto inicial cem vezes mais da origem.

<!--en:99fcdd29-->
Desde o primeiro passo, os tamanhos de passo efetivos mantêm a razão exata $1000{:}1$ — a verdadeira razão de curvaturas recuperada apenas a partir das magnitudes dos gradientes, sem nunca formar uma hessiana. As duas coordenadas concordam até a precisão de ponto flutuante do início ao fim, e o passo efetivo na coordenada plana cresce de $0.1$ para $0.33$ à medida que $\hat{v}_t$ se adapta aos gradientes decrescentes. Elevar a razão de curvaturas de $1$ para $10^3$ e para $10^5$ aumenta a contagem de passos apenas de 40 para 48 e para 54: uma piora de cem mil vezes no condicionamento custa apenas quatorze passos extras. Afastar o ponto inicial cem vezes mais, contudo, eleva a contagem para 4145. A contagem de iterações mede a distância inicial em unidades de $\eta$ e mal sente a curvatura.

<!--en:41e7682b-->
Por que uma rotação de $45^\circ$ é fatal para tudo isso? A matriz rotacionada tem elementos diagonais próximos de $500$, e sua direção íngreme $(-1, 1)/\sqrt{2}$ projeta-se igualmente sobre ambos os eixos coordenados. O gradiente de cada coordenada é, portanto, dominado pelo modo íngreme, de forma que ambas as coordenadas acumulam estimativas de escala quase idênticas (nas execuções, seus valores de $\hat{v}$ concordam dentro de um por cento). Como um precondicionador por coordenada atribui apenas um escalar a cada coordenada, ele não consegue reduzir a componente íngreme do gradiente de uma coordenada sem reduzir na mesma proporção sua componente plana. Com escalas iguais em ambas as coordenadas, o precondicionador se reduz a um múltiplo escalar da identidade. O Adam apenas com reescalonamento ($\beta_1 = 0$) regride, assim, para uma descida de gradiente cujo tamanho de passo é ditado pelo modo íngreme, deixando o modo plano se arrastar. O Adam com $\beta_1 = 0.9$ regride para a bola pesada: seu momento está próximo do valor ótimo $0.88$, mas seu passo efetivo $\eta/\sqrt{\hat{v}_t}$ é governado pelo histórico de gradientes em vez da curvatura, deixando até o melhor ponto da grade duas vezes mais lento do que a bola pesada ajustada.

<!--en:311747ef-->
Sem momento, a execução rotacionada termina em oscilação. À medida que a componente íngreme encolhe inicialmente, $\hat{\mathbf{v}}$ diminui e o tamanho de passo efetivo cresce até cruzar o limite de estabilidade $2/h_{\max}$ do modo íngreme. Em $\eta = 0.2$ (o tamanho de passo ótimo para o vale alinhado), a perda cai até cerca de $10^{-3}$ por volta de $t = 1{,}700$, momento em que o modo íngreme começa a oscilar. Essa oscilação estacionária trava a magnitude do gradiente, levando $\hat{\mathbf{v}}_t \to \mathbf{g}_t^2$ de forma que a atualização colapsa no passo de sinal $\eta\,\mathrm{sign}(\mathbf{g}_t)$ de comprimento $\eta\sqrt{2}$ através do vale. O iterado fica preso para sempre em um ciclo de período dois com amplitude $\eta/\sqrt{2}$ e perda $f = 250\,\eta^2 = 10$ (o Exercício :exref:`ex_mdl-adaptive-stochastic-methods-rotation-sensitivity` verifica essa fórmula em toda a grade de tamanhos de passo). O momento cancela na média esses passos alternados, razão pela qual as execuções com $\beta_1 = 0.9$ por fim atingem a tolerância-alvo. A :numref:`fig_mdl-opt-per-coordinate` ilustra os três comportamentos em um vale raso o bastante para ser traçado com clareza.

<!--en:2ce1db85-->
![Comparação em um vale bidimensional ($\kappa=20$; as execuções do texto usam $\kappa=10^3$, cujas curvas de nível são finas demais para desenhar) a partir do mesmo ponto inicial. (a) A descida de gradiente com tamanho de passo único próximo do limite de estabilidade oscila na direção íngreme enquanto se arrasta ao longo da direção plana. (b) A normalização por coordenada (Adam com $\beta_1=0$) move ambas as coordenadas na mesma velocidade e curva-se suavemente até o mínimo. (c) Rotacionar o vale e o ponto inicial em $45^\circ$ desalinha os eixos coordenados das direções de curvatura, deixando o iterado avançar lentamente pelo fundo do vale ($f=0.19$ após 40 passos, contra $4\times10^{-7}$ em (b)).](../img/mdl-opt-per-coordinate.svg)

<!--en:310c0576-->
**O reescalonamento por coordenada elimina o mau condicionamento se e somente se os eixos coordenados estiverem alinhados com os autovetores da curvatura.** O reescalonamento altera a métrica por uma matriz diagonal, e nenhuma matriz diagonal consegue capturar curvatura ao longo de direções que misturam coordenadas. Uma matriz cheia construída a partir de produtos externos $\mathbf{g}_\tau\mathbf{g}_\tau^\top$ gira junto com o problema e evita essa falha, mas armazená-la e invertê-la é caro demais para grandes redes neurais. Os precondicionadores estruturados ao final desta seção abordam essa limitação para matrizes de pesos usando fatores compactos que misturam coordenadas.

<!--en:2a362872-->
### Um Contraexemplo Convexo para o Adam

<!--en:26a8ad8c-->
O RMSProp e o Adam esquecem gradientes passados, ao passo que o AdaGrad os lembra indefinidamente. Esse esquecimento pode tornar insolúvel até um problema convexo simples? :citet:`Reddi.Kale.Kumar.2019` mostraram que sim, usando uma sequência periódica unidimensional de perdas convexas.

<!--en:7ab5b8c6-->
**Proposição (o Adam não precisa convergir).** *Seja $C > 2$ e considere a otimização online sobre $x \in [-1, 1]$ com as perdas periódicas*

<!--en:218e7b84-->
*Execute o Adam sem correção de viés, com $\beta_1 = 0$, $\beta_2 = 1/(1 + C^2)$, tamanhos de passo $\eta_t = \eta/\sqrt{t}$ satisfazendo $\eta < \sqrt{1 - \beta_2}$ e projeção de cada iterado de volta sobre $[-1, 1]$, partindo de $x_1 = 1$. Então $x_t > 0$ para todo $t$ e $x_{3k+1} = 1$ para todo $k \ge 0$. Cada período de três passos acrescenta pelo menos $2C - 4 > 0$ ao arrependimento, de modo que o arrependimento médio nunca tende a zero.* :cite:`Reddi.Kale.Kumar.2019`

<!--en:0e799958-->
Aqui, projetar sobre $[-1, 1]$ é simplesmente truncar o intervalo (clipping; a :numref:`sec_mdl-constrained-optimization-duality` trata projeções em geral). Como os gradientes em cada período de três passos somam $C - 2 > 0$, o melhor ponto fixo em retrospecto é $x^\star = -1$. Ainda assim, o Adam retorna a $x = +1$, o pior ponto do intervalo, no início de cada período. Cada período custa ao Adam pelo menos $C - 2$ (ele incorre em $C$ no primeiro passo em $x = 1$ e em pelo menos $-1$ em cada um dos outros dois), enquanto $x^\star = -1$ incorre em $-(C - 2)$, gerando um acréscimo de arrependimento de pelo menos $2C - 4$ por período. A demonstração prossegue por indução sobre os períodos; o Exercício :exref:`ex_mdl-adaptive-stochastic-methods-reddi-by-hand` detalha o passo-chave, no qual $\eta < \sqrt{1 - \beta_2}$ garante que o passo descendente permaneça dentro de $(0, 1]$. Tampouco essa falha é um artefato de escolher $\beta_1 = 0$: o mesmo artigo constrói, para todo par fixo com $\beta_1 < \sqrt{\beta_2}$, tanto uma sequência convexa online quanto um problema convexo estocástico nos quais o Adam deixa de convergir.

<!--en:cfeb61e0-->
Podemos ver o mecanismo diretamente em um único período com $C = 4$ e $\beta_2 = 1/17$, uma vez que $v$ se estabeleceu em seu ciclo periódico estacionário. Seguindo os gradientes $+4, -1, -1$, a estimativa de segundo momento $v$ assume os valores $15.12$, $1.83$ e $1.05$, de modo que $\sqrt{v}$ vale $3.89$, $1.35$ e $1.02$. Os três deslocamentos resultantes $-\eta g_t/\sqrt{v_t}$ são

<!--en:e2f22645-->
produzindo uma deriva líquida de $+0.69\,\eta$ por período em direção a $+1$. A normalização limita o gradiente grande e raro $+C$ a um deslocamento de aproximadamente $\eta$ — mal superior ao deslocamento de um gradiente de tamanho $1$ — e $v$ esquece o pico $C^2$ em dois passos. Juntos, os dois gradientes $-1$ empurram, portanto, $x$ mais para cima do que o único gradiente $+C$ o puxa para baixo. Em contrapartida, o SGD simples com passo $\eta g_t/C$ desloca-se por $-\eta$, $+0.25\,\eta$ e $+0.25\,\eta$, resultando em $-0.5\,\eta$ líquidos rumo ao ótimo. Diferentemente do piso de ruído do SGD com passo constante (na :numref:`sec_mdl-stochastic-gradient-methods`), a deriva na direção errada do Adam não desaparece quando o tamanho de passo diminui: ela aponta para $+1$ em qualquer tamanho de passo.

<!--en:c89fcc42-->
Para corrigir essa falha, :citet:`Reddi.Kale.Kumar.2019` propuseram o **AMSGrad**, que substitui $\mathbf{v}_t$ no denominador por seu máximo acumulado $\tilde{\mathbf{v}}_t = \max(\tilde{\mathbf{v}}_{t-1}, \mathbf{v}_t)$ da média não corrigida. O passo efetivo $\eta_t/\sqrt{\tilde{v}_t}$ passa então a ser não crescente, de modo que um gradiente grande nunca é esquecido. Em nosso exemplo periódico, $\tilde{v}$ permanece fixado em $15.12$ o tempo todo, alterando os três deslocamentos para $-1.03\,\eta$, $+0.26\,\eta$ e $+0.26\,\eta$ — um saldo líquido de $-0.51\,\eta$ em direção ao ótimo. O Adam deve, portanto, convergir para $+1$, enquanto o AMSGrad e o SGD convergem para $-1$. A célula abaixo testa os três com o mesmo decaimento $1/\sqrt{t}$ partindo de $x = 0$, o ponto médio do intervalo, de forma que o Adam nem sequer é inicializado no extremo ruim.

<!--en:9b327bb1-->
Aqui `alpha` faz o papel de $\eta$ na proposição, e $\eta = 0.5 < \sqrt{16/17}$, de modo que a hipótese sobre o tamanho de passo é satisfeita. Mesmo partindo do ponto médio do intervalo, o Adam ainda marcha direto para $+1$: de $t \approx 300$ em diante, ele retorna a $+1$ a cada período e nunca cai abaixo de $0.97$. Enquanto isso, o AMSGrad e o SGD aproximam-se firmemente do ótimo $-1$ e concordam até duas casas decimais. Esse contraexemplo demonstra que o Adam carece de uma garantia geral de convergência convexa, embora deva ser lido como um resultado de existência, e não como uma previsão de falha em problemas típicos de aprendizado profundo.

<!--en:23148934-->
## Decaimento de Pesos Desacoplado

<!--en:b3edf4e9-->
### Decaimento Acoplado e Desacoplado

<!--en:724c667f-->
Quase toda receita moderna de treinamento inclui decaimento de pesos, o que obriga um otimizador adaptativo a fazer uma escolha de projeto: o termo de decaimento deve passar pelo precondicionador? No SGD, a distinção não existe. Somar uma penalidade $\ell_2$ igual a $\tfrac{\lambda}{2}\|\mathbf{w}\|^2$ à perda acrescenta $\lambda \mathbf{w}$ ao gradiente, e a atualização resultante $\mathbf{w}_t - \eta\,(\mathbf{g}_t + \lambda \mathbf{w}_t) = (1 - \eta\lambda)\, \mathbf{w}_t - \eta\, \mathbf{g}_t$ é simultaneamente um passo de gradiente na perda e um encolhimento uniforme dos pesos (na :numref:`sec_adamw`, que escreve $\mathbf{x}$ para os pesos). Dentro do Adam, contudo, esses dois mecanismos divergem. Ao inserir o gradiente penalizado na :eqref:`eq_mdl-opt-adam` e isolar o termo de decaimento (definindo $\beta_1 = 0$ por clareza, de modo que a atualização é $-\eta\,(\mathbf{g}_t + \lambda\mathbf{w}_t)/(\sqrt{\hat{\mathbf{v}}_t} + \epsilon)$), o encolhimento por passo da coordenada $i$ torna-se

<!--en:de0b11f2-->
No Adam acoplado, o precondicionador divide tanto o gradiente da perda quanto o gradiente da penalidade, de modo que a taxa de encolhimento de uma coordenada é inversamente proporcional à escala de seu gradiente: pesos com gradientes grandes quase não sofrem decaimento, enquanto pesos silenciosos decaem fortemente. O **AdamW** :cite:`Loshchilov.Hutter.2019` desacopla as duas operações para que apenas o gradiente da perda passe pelo precondicionador enquanto o decaimento de pesos atua diretamente sobre os parâmetros:

<!--en:302a6c6f-->
Cada coordenada passa então a encolher pelo mesmo fator $1 - \eta\lambda$ por passo, exatamente como no SGD, e as médias de momentos acompanham apenas o gradiente da perda.

<!--en:56064a30-->
`torch.optim.Adam(weight_decay=...)` soma $\lambda\mathbf{w}$ ao gradiente: ele implementa a regra acoplada. `torch.optim.AdamW` implementa a regra desacoplada da :eqref:`eq_mdl-opt-adamw-decoupled`.

<!--en:12fe1b77-->
`mx.optimizer.Adam(wd=...)` soma $\lambda\mathbf{w}$ ao gradiente: ele implementa a regra acoplada. `mx.optimizer.AdamW` aplica o decaimento de pesos fora do precondicionador.

<!--en:dcfaee23-->
No Keras, `weight_decay` é um argumento de todo otimizador e é aplicado aos pesos fora do precondicionador, de modo que tanto `keras.optimizers.Adam(weight_decay=...)` quanto `keras.optimizers.AdamW` implementam a regra desacoplada. A regra acoplada exige somar uma penalidade $\ell_2$ explícita à perda.

<!--en:b8ef462e-->
`optax.adam` não possui argumento de decaimento de pesos; `optax.adamw` implementa a regra desacoplada. A regra acoplada exige uma penalidade explícita na perda, ou `optax.chain(optax.add_decayed_weights(lam), optax.adam(eta))`, que soma $\lambda\mathbf{w}$ ao gradiente antes de o Adam vê-lo.

<!--en:20363763-->
O teste mais incisivo da :eqref:`eq_mdl-opt-adamw` é um peso cujo gradiente da perda é puro ruído de média zero, deixando o decaimento de pesos como a única deriva sistemática. Se o ruído tem desvio padrão $\sigma$, então $\sqrt{\hat{v}} \approx \sigma$, de modo que esperamos que o Adam acoplado encolha o peso para aproximadamente $e^{-\eta\lambda T/\sigma}$ após $T$ passos, enquanto o AdamW deve encolher cada peso para $(1 - \eta\lambda)^T$ independentemente de $\sigma$. Abaixo, inicializamos $10^4$ pesos com escala de ruído $\sigma = 10$ e $10^4$ com $\sigma = 0.1$, todos em $w = 1$, executamos 4000 passos de cada método com $\eta = 10^{-3}$ e $\lambda = 0.1$, e comparamos as médias dos grupos com essas previsões.

<!--en:d367a808-->
Um único valor de $\lambda$ confere aos dois grupos taxas acopladas de decaimento de $10^{-5}$ e $10^{-3}$ por passo — uma diferença de cem vezes. Os pesos ruidosos retêm $0.96$ de sua magnitude inicial conforme previsto, enquanto os pesos silenciosos caem para cerca de $0.03$, ligeiramente acima da estimativa de $0.018$. Essa pequena diferença tem uma causa direta: perto de $w = 1$, o gradiente da penalidade $\lambda w = 0.1$ em um peso silencioso é comparável a seu ruído e infla seu próprio $\hat{v}$, desacelerando seu decaimento inicial. No AdamW, em contrapartida, ambos os grupos terminam exatamente em $0.67 = (1 - \eta\lambda)^{4000}$. Para o AdamW, essa previsão é exata em valor esperado, porque os passos de ruído normalizados têm média zero e o decaimento multiplicativo é idêntico em todos os passos.

<!--en:fffcc2e8-->
### Pontos Fixos

<!--en:31a51a35-->
O experimento de puro ruído não possui ponto estacionário porque seus gradientes nunca estabilizam. Com gradientes exatos, porém, um otimizador pode atingir o repouso e, em um ponto fixo, $\lambda$ assume um significado surpreendentemente distinto.

<!--en:a83d47ae-->
**Proposição (pontos fixos do decaimento acoplado e desacoplado).** *Seja o gradiente $\mathbf{g}(\mathbf{w}) = \nabla\ell(\mathbf{w})$ de uma perda $\ell$ exato (sem ruído), seja $\epsilon > 0$ e chame $\mathbf{w}$ de ponto fixo de uma atualização se a atualização se anular ali uma vez estabilizadas as estimativas de momentos. (a) O Adam em $\ell + \tfrac{\lambda}{2}\|\mathbf{w}\|^2$ tem um ponto fixo em $\mathbf{w}$ se e somente se $\nabla\ell(\mathbf{w}) + \lambda\mathbf{w} = \mathbf{0}$, o mesmo ponto estacionário do SGD na perda penalizada. (b) O AdamW tem um ponto fixo em $\mathbf{w}$ se e somente se, para toda coordenada $i$,*

<!--en:b4d018d0-->
*Todo ponto fixo do AdamW situa-se, portanto, estritamente dentro da caixa $|w_i| < 1/\lambda$ e, quando $\epsilon \to 0$, a condição reduz-se a uma dicotomia: ou $g_i = 0$, ou $|w_i| = 1/\lambda$ com $w_i$ de sinal oposto a $g_i$.*

<!--en:0dbecf85-->
**Demonstração.** Em um ponto fixo, o vetor $\mathbf{u}$ fornecido às médias de momentos é constante, de modo que $\hat{\mathbf{m}}_t \to \mathbf{u}$ e $\hat{\mathbf{v}}_t \to \mathbf{u}^2$. (a) Para o Adam acoplado, $\mathbf{u} = \mathbf{g} + \lambda\mathbf{w}$, e a atualização da coordenada $i$ aproxima-se de $-\eta\, u_i/(|u_i| + \epsilon)$, que se anula se e somente se $u_i = 0$. (b) Para o AdamW, $\mathbf{u} = \mathbf{g}$, de modo que a atualização da coordenada $i$ aproxima-se de $-\eta\lambda w_i - \eta\, g_i/(|g_i| + \epsilon)$; igualar isso a zero e multiplicar ambos os lados por $(|g_i| + \epsilon)/\eta$ fornece a :eqref:`eq_mdl-opt-adamw-fixed-point`. Tomar valores absolutos resulta em $|w_i| = |g_i|/\bigl(\lambda(|g_i| + \epsilon)\bigr) < 1/\lambda$. Fazer $\epsilon \to 0$ transforma a condição em $\lambda w_i |g_i| = -g_i$, que vale exatamente quando $g_i = 0$ ou $\lambda w_i = -\mathrm{sign}(g_i)$. $\blacksquare$

<!--en:05dcd101-->
Esta proposição caracteriza os pontos fixos; ela não afirma que um exista nem que os iterados convirjam para ele. Tampouco a dicotomia é apenas uma curiosidade no limite: como $1 - \lambda|w_i| = \epsilon/(|g_i| + \epsilon)$, em $\epsilon = 10^{-8}$ toda coordenada ou fica a uma fração $\epsilon/|g_i|$ da fronteira da caixa, ou tem gradiente de ordem $\epsilon$.

<!--en:f4d7c4be-->
Um exemplo unidimensional torna o contraste concreto. Considere $\ell(w) = \tfrac12 (w - 3)^2$, cujo minimizador irrestrito é $w = 3$. Com $\lambda = \tfrac14$, o Adam acoplado estabiliza no minimizador penalizado $3/(1 + \lambda) = 2.4$, enquanto o AdamW estabiliza em $3.0$: a caixa $|w| \le 4$ não está ativa, de modo que o decaimento desacoplado deixa o minimizador intocado. Com $\lambda = 1$, o Adam acoplado estabiliza em $1.5$, enquanto o AdamW fica preso em $1.0$, bem na fronteira da caixa.

<!--en:097017df-->
As duas interpretações de $\lambda$ são, portanto, completamente distintas. No regime de treinamento dominado por ruído, o AdamW aplica um encolhimento uniforme por passo em todas as coordenadas, enquanto o Adam acoplado o distorce pela escala do gradiente. Em pontos fixos sob gradientes exatos, os papéis se invertem: o Adam acoplado preserva a solução de máximo a posteriori (MAP) de uma distribuição a priori gaussiana sobre os pesos (na :numref:`sec_mdl-maximum_likelihood`), ao passo que o AdamW transforma $\lambda$ no raio $1/\lambda$ de uma caixa de restrição $\ell_\infty$ :cite:`Xie.Li.2024`. O Exercício :exref:`ex_mdl-adaptive-stochastic-methods-adamw-linf` conecta essa caixa diretamente à otimização restrita.

<!--en:8ba51c39-->
## Aquecimento

<!--en:662df56c-->
No passo $t = 1$, os momentos corrigidos por viés do Adam são $\hat{\mathbf{m}}_1 = \mathbf{g}_1$ e $\hat{\mathbf{v}}_1 = \mathbf{g}_1^2$, de modo que a atualização é simplesmente $\eta\,\mathrm{sign}(\mathbf{g}_1)$ — um passo de tamanho completo $\eta$ em cada coordenada. Uma coordenada cujo gradiente é $10^{-6}$ desloca-se tanto quanto uma cujo gradiente é $10^3$, com base na evidência de um único minilote. O **aquecimento** (warmup) eleva gradualmente o tamanho de passo a partir de quase zero nos passos iniciais do treinamento :cite:`Goyal.Dollar.Girshick.ea.2017`, mantendo pequenas essas primeiras atualizações. É tentador culpar por essa instabilidade inicial o precondicionador $\hat{\mathbf{v}}_t$, que em $t = 1$ se apoia em uma única amostra. Um experimento simples mostra que outro mecanismo está em ação.

<!--en:91368d6f-->
Um passo de tamanho $\eta$ é realmente grande demais? Não para uma coordenada com gradiente consistente, cujo passo estacionário também é $\eta$. Para uma coordenada cujo gradiente é puro ruído, contudo, trata-se de movimento desperdiçado. Para medir o tamanho desse desperdício, sorteamos $2 \times 10^4$ coordenadas independentes de gradiente a partir de $\mathcal{N}(0, 1)$ em cada passo, executamos o Adam padrão e acompanhamos a raiz do valor quadrático médio da atualização em unidades de $\eta$. Comparamos quatro curvas: o Adam padrão; o Adam com $\hat{\mathbf{v}}_t$ substituído pela variância exata $\sigma^2 = 1$ (eliminando inteiramente o erro de estimação do precondicionador); o Adam sem ambas as correções de viés; e o Adam multiplicado por um aquecimento linear ao longo dos primeiros $20$ passos.

<!--en:8f93d401-->
O Adam padrão começa com uma atualização RMS de $1.00\,\eta$, cai para $0.33\,\eta$ em $t = 10$ e estabiliza-se em cerca de cinquenta passos em $\sqrt{(1 - \beta_1)/(1 + \beta_1)}\,\eta = 0.23\,\eta$ — o tamanho estacionário de uma média móvel exponencial de ruído unitário independente. Em uma coordenada de puro ruído, os passos iniciais do Adam são, portanto, cerca de quatro vezes maiores do que seu tamanho estacionário, e esse transitório dura aproximadamente dez passos.

<!--en:1f64076c-->
O precondicionador ruidoso é o culpado? A segunda curva diz que não. Substituir $\hat{\mathbf{v}}_t$ pela variância exata mantém a atualização RMS inalterada dentro de $0.01$ em todos os passos (o ruído amostral de $2 \times 10^4$ coordenadas). A inflação de quatro vezes provém da média de *momento*, que precisa de aproximadamente $1/(1 - \beta_1) = 10$ passos para cancelar o ruído independente. O que o precondicionador de fato faz em $t = 1$ é equalizar coordenadas de escalas diferentes, um efeito oculto quando todas as coordenadas compartilham $\sigma = 1$.

<!--en:0a3d43a1-->
A correção de viés importa muito mais. Sem ela, a atualização inicial salta para $3.16\,\eta$ (coincidindo com o fator $(1 - \beta_1)/\sqrt{1 - \beta_2}$ na :numref:`fig_mdl-opt-bias-correction`), e o transitório estende-se de dez para centenas de passos: a atualização ainda está em torno de $0.75\,\eta$ em $t = 100$ e de $0.29\,\eta$ em $t = 1000$, pois o $\mathbf{v}_t$ não corrigido preenche-se na escala lenta de $1/(1 - \beta_2) = 1000$. Um otimizador não corrigido precisaria de um aquecimento de mil passos apenas para desfazer sua própria inicialização em zero. Com a correção de viés ativa, uma rampa linear ao longo de apenas $20$ passos doma o que resta, mantendo a curva de aquecimento abaixo de $0.26\,\eta$ do início ao fim.

<!--en:03533d22-->
Isso explica aquecimentos de dezenas de passos, não os milhares de passos frequentemente usados no treinamento em larga escala. Aquecimentos mais longos respondem a um segundo mecanismo ausente deste modelo de ruído: a curvatura. Um tamanho de passo só é estável abaixo do teto $2/\lambda_{\max}$ imposto pela direção de curvatura mais íngreme (na :numref:`subsec_mdl-quadratic-model`). Logo após a inicialização aleatória, essa curvatura pode ser incomumente alta e mudar rapidamente, de modo que um tamanho de passo seguro mais adiante no treinamento pode ser instável no início. A :numref:`subsec_scheduler-warmup` revisita ambos os mecanismos em uma rede neural real e mede diretamente os tamanhos dos passos iniciais.

<!--en:88072fff-->
## Precondicionadores Estruturados

<!--en:60b912af-->
### Fatores de Kronecker

<!--en:ddb91a09-->
Nosso vale rotacionado derrotou todos os precondicionadores diagonais. Todos os métodos desta seção compartilham a forma precondicionada $\mathbf{x}_{t+1} = \mathbf{x}_t - \eta\, \mathbf{P}_t^{-1} \mathbf{g}_t$ para uma matriz positiva definida $\mathbf{P}_t$: a descida de gradiente usa $\mathbf{P} = \mathbf{I}$, o método de Newton usa a hessiana $\nabla^2 f$ e o Adam usa uma matriz diagonal estimada a partir de gradientes passados. Uma matriz completa de curvatura captura a inclinação em qualquer direção — alinhada ou não aos eixos — mas é grande demais para armazenar. Uma única matriz de pesos de $4096 \times 4096$ já tem $1.7 \times 10^7$ parâmetros; sua matriz completa de curvatura conteria $2.8 \times 10^{14}$ elementos, exigindo cerca de dois petabytes em precisão dupla.

<!--en:5459c0b2-->
O que torna possível um meio-termo é o fato de os parâmetros de redes neurais estarem organizados em matrizes. Considere uma camada linear $\mathbf{y} = \mathbf{W}\mathbf{a}$ com matriz de pesos $\mathbf{W} \in \mathbb{R}^{m \times n}$, entrada $\mathbf{a} \in \mathbb{R}^n$ e gradiente na saída $\boldsymbol{\delta} = \partial\ell/\partial\mathbf{y} \in \mathbb{R}^m$. O gradiente em relação a $\mathbf{W}$ é o produto externo de posto um $\boldsymbol{\delta}\mathbf{a}^\top$. Escrevendo $\mathrm{vec}(\mathbf{V})$ para o vetor obtido ao empilhar as colunas de uma matriz $\mathbf{V}$, temos $\mathrm{vec}(\boldsymbol{\delta}\mathbf{a}^\top) = \mathbf{a} \otimes \boldsymbol{\delta}$, em que o **produto de Kronecker** $\mathbf{B} \otimes \mathbf{D}$ é a matriz em blocos cujo bloco $(i, j)$ é $b_{ij}\mathbf{D}$.

<!--en:142468bc-->
A curvatura de produto externo dessa camada — o bloco da matriz de informação de Fisher $\mathbb{E}[\nabla\log p\,\nabla\log p^\top]$ (que estudaremos na :numref:`sec_mdl-maximum_likelihood`) correspondente a $\mathbf{W}$ — é, portanto, $\mathbb{E}\bigl[(\mathbf{a}\mathbf{a}^\top) \otimes (\boldsymbol{\delta}\boldsymbol{\delta}^\top)\bigr]$. O **K-FAC** :cite:`Martens.Grosse.2015` aproxima esse valor esperado pelo produto de Kronecker $\mathbf{S}_{\mathrm{in}} \otimes \mathbf{S}_{\mathrm{out}}$, em que $\mathbf{S}_{\mathrm{in}} = \mathbb{E}[\mathbf{a}\mathbf{a}^\top]$ é de $n \times n$ e $\mathbf{S}_{\mathrm{out}} = \mathbb{E}[\boldsymbol{\delta}\boldsymbol{\delta}^\top]$ é de $m \times m$. Essa fatoração seria exata se as entradas e os gradientes de saída fossem estatisticamente independentes; ninguém espera que isso valha em uma rede treinada, mas a aproximação é adotada por poder ser invertida a baixo custo.

<!--en:886d89a0-->
Especificamente, a inversa de um produto de Kronecker atua diretamente sobre a matriz de gradiente desempilhada. Para fatores simétricos invertíveis,

<!--en:bdd447e3-->
Para verificar essa identidade, escreva a coluna $j$ do produto $\mathbf{D}\mathbf{V}\mathbf{B}$ como $\sum_k b_{kj}\, \mathbf{D}\mathbf{v}_k$, em que $\mathbf{v}_k$ é a coluna $k$ de $\mathbf{V}$. Empilhar essas colunas produz o produto em blocos $(\mathbf{B}^\top \otimes \mathbf{D})\,\mathrm{vec}(\mathbf{V})$, de modo que $\mathrm{vec}(\mathbf{D}\mathbf{V}\mathbf{B}) = (\mathbf{B}^\top \otimes \mathbf{D})\,\mathrm{vec}(\mathbf{V})$. Usando $(\mathbf{B} \otimes \mathbf{D})^{-1} = \mathbf{B}^{-1} \otimes \mathbf{D}^{-1}$ junto com a simetria dos fatores, definir $\mathbf{B} = \mathbf{S}_{\mathrm{in}}^{-1}$ e $\mathbf{D} = \mathbf{S}_{\mathrm{out}}^{-1}$ fornece a :eqref:`eq_mdl-opt-kronecker`. Dessa maneira, uma matriz de curvatura com $(mn)^2$ elementos é invertida e aplicada por meio de duas inversas modestas de tamanhos $n$ e $m$. A célula abaixo compara o armazenamento e a contagem de operações para nossa camada de $4096 \times 4096$.

<!--en:65faa8c8-->
A fatoração reduz o armazenamento de $2.8 \times 10^{14}$ elementos para $3.4 \times 10^7$ e corta o custo de inversão de $4.7 \times 10^{21}$ operações para cerca de $1.4 \times 10^{11}$.

<!--en:fa8c223c-->
### K-FAC, Shampoo e Muon

<!--en:39747b8b-->
A identidade de Kronecker deixa duas escolhas em aberto: quais matrizes fatorar e qual expoente aplicar a elas. Otimizadores estruturados modernos compartilham a forma de precondicionamento bilateral $\mathbf{G} \mapsto \mathbf{P}_{\mathrm{l}}^{-a}\mathbf{G}\,\mathbf{P}_{\mathrm{r}}^{-a}$ aplicada à matriz de gradiente $\mathbf{G}$ de uma camada (em negrito, distinguindo-a da cota escalar de gradiente $G$ da análise de arrependimento). Juntos, eles formam uma progressão natural desde o reescalonamento diagonal do Adam até a normalização em nível matricial.

<!--en:0d6c4c71-->
O K-FAC constrói seus fatores a partir dos segundos momentos das entradas e dos gradientes de saída da camada com expoente $a = 1$. Ele aproxima o precondicionamento pela matriz de informação de Fisher — o **gradiente natural** :cite:`Amari.1998`, que corresponde à visão métrica do AdaGrad usando a matriz de Fisher como métrica. Para a entropia cruzada com softmax e a perda quadrática, a matriz de Fisher (com rótulos amostrados do modelo) coincide com a matriz de Gauss–Newton, uma aproximação positiva semidefinida da hessiana que descarta o termo envolvendo segundas derivadas da rede. Para essas perdas, o K-FAC aproxima, portanto, a curvatura genuína.

<!--en:0cf51a1e-->
O **Shampoo** :cite:`Gupta.Koren.Singer.2018` constrói, em vez disso, seus fatores esquerdo e direito diretamente a partir das matrizes de gradiente acumuladas no espírito do AdaGrad, definindo $\mathbf{P}_{\mathrm{l}} = \sum_t \mathbf{G}_t\mathbf{G}_t^\top$ e $\mathbf{P}_{\mathrm{r}} = \sum_t \mathbf{G}_t^\top\mathbf{G}_t$ com $a = \tfrac14$. O **Muon** :cite:`Jordan.Jin.Boza.ea.2024` pode ser visto como um Shampoo sem memória: usando apenas a matriz corrente $\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ (suposta quadrada e invertível),

<!--en:5f530062-->
que é o fator polar de $\mathbf{G}$. Ele preserva os vetores singulares de $\mathbf{G}$ enquanto iguala todo valor singular a um. Enquanto o Adam equaliza as coordenadas da atualização, o Muon equaliza suas direções singulares — e, diferentemente da normalização por coordenada, essa aplicação comuta com rotações ortogonais das linhas e colunas (Exercício :exref:`ex_mdl-adaptive-stochastic-methods-rotation-sensitivity`d). O Muon como otimizador prático, que aplica essa ortogonalização à matriz de momento, é tratado no texto principal (na :numref:`sec_muon`), enquanto a iteração de Newton–Schulz que calcula o fator polar usando apenas multiplicações de matrizes é analisada na :numref:`subsec_mdl-orthogonalized-updates`.

<!--en:3bb1f9b7-->
Nenhum desses três métodos reproduz o método de Newton completo. O Muon não armazena matrizes de segundo momento e exige apenas um punhado de produtos de matrizes por passo, ao passo que o K-FAC e o Shampoo invertem ou extraem raízes matriciais de seus dois fatores, tipicamente amortizando esse custo ao longo de vários passos. Além disso, todo resultado positivo nesta seção supõe que a curvatura se alinha ou com os eixos coordenados, ou com a estrutura de Kronecker de camadas individuais. Como a curvatura real de uma rede neural profunda não é diagonal nem fixa, explicar por que esses métodos adaptativos funcionam tão bem na prática permanece uma questão aberta e ativa.

<!--en:30ac03ff-->
## Resumo

<!--en:ab35c525-->
Dividir a atualização de cada coordenada pela raiz do valor quadrático médio de seus gradientes passados, o fio condutor que une AdaGrad, RMSProp e Adam, remove o número de condicionamento sempre que a curvatura se alinha aos eixos coordenados. Com $\epsilon = 0$, os iterados do Adam são estritamente invariantes ao reescalonamento por coordenada, permitindo que apenas o reescalonamento supere por uma ordem de grandeza um método de bola pesada ajustado de forma ótima em um vale alinhado. Rotacione o vale em $45^\circ$, porém, e essa vantagem desaparece: apenas o reescalonamento nunca converge, e o Adam com momento leva cerca do dobro de passos da bola pesada.

<!--en:ca71d1bd-->
Esquecer gradientes passados introduz sutilezas adicionais. Em uma sequência periódica de perdas convexas, a memória curta de segundo momento do Adam pode levá-lo ao pior ponto do domínio, uma falha corrigida pelo máximo acumulado do AMSGrad. Com decaimento de pesos, passar uma penalidade $\ell_2$ pelo Adam reescalona o encolhimento de cada coordenada inversamente ao tamanho de seu gradiente enquanto preserva o ponto fixo MAP; o AdamW desacopla o decaimento de modo que cada coordenada encolhe uniformemente por passo, transformando $\lambda$ no raio $1/\lambda$ de uma caixa $\ell_\infty$ em pontos fixos sob gradientes exatos.

<!--en:9896e968-->
Por fim, as atualizações iniciais do Adam em coordenadas de puro ruído são cerca de quatro vezes maiores do que seu tamanho estacionário por causa da média de momento, e não do precondicionador, e omitir a correção de viés as infla muito mais durante centenas de passos; aquecimentos práticos mais longos tratam, em vez disso, a curvatura inicial. Além do reescalonamento diagonal, precondicionadores fatorados por Kronecker como K-FAC, Shampoo e Muon capturam estrutura entre coordenadas dentro de matrizes de pesos usando dois fatores compactos, com o Muon equalizando as direções singulares da atualização de uma camada.

<!--en:2294243a-->
## Exercícios

<!--en:915d4364-->
1. **O AdaGrad a partir da visão métrica.** O Exercício :exref:`ex_mdl-gradient-based-optimization-show-that-is-de`b da :numref:`sec_mdl-gradient-based-optimization` mostrou que a direção de descida mais íngreme sob a norma $\|\mathbf{d}\|_{\mathbf{P}} = \sqrt{\mathbf{d}^\top \mathbf{P} \mathbf{d}}$ é proporcional a $-\mathbf{P}^{-1}\nabla f$.
    1. Defina $\mathbf{P}_t = \mathrm{diag}\bigl(\sqrt{\mathbf{s}_t}\bigr) + \epsilon \mathbf{I}$ com $\mathbf{s}_t = \sum_{\tau \le t} \mathbf{g}_\tau^2$ e recupere a :eqref:`eq_mdl-opt-adagrad`.
    1. Substitua a função objetivo $f$ por $cf$ para uma constante $c > 0$ e defina $\epsilon = 0$. Como muda a atualização do AdaGrad? Como ela mudaria se $\mathbf{P}_t$ fosse construída a partir de $\mathbf{s}_t$ em vez de $\sqrt{\mathbf{s}_t}$? Compare ambas com a descida de gradiente e com o método de Newton.
    1. Sejam os gradientes de uma coordenada i.i.d. com $\mathbb{E}[g_{t,i}^2] = \sigma^2$. Com que rapidez o passo efetivo dessa coordenada decai em $t$ sob cada uma das duas escolhas, e como ele depende de $\sigma$?
   :exlabel:`ex_mdl-adaptive-stochastic-methods-adagrad-metric-view`

<!--en:ddefe05e-->
1. **Gradientes concentrados e a cota do AdaGrad.** A menos de fatores constantes, a descida de gradiente online projetada com passo global ajustado tem arrependimento $D_2 G \sqrt{T}$ em um conjunto convexo de diâmetro euclidiano $D_2$ quando $\|\mathbf{g}_t\| \le G$ (Exercício :exref:`ex_mdl-adaptive-stochastic-methods-regret-ogd`). O AdaGrad diagonal tem arrependimento $D_\infty \sum_{i=1}^{d} \sqrt{\sum_{t=1}^{T} g_{t,i}^2}$, em que $D_\infty$ é o diâmetro do conjunto na norma $\ell_\infty$ :cite:`Duchi.Hazan.Singer.2011`. Tome a caixa $[-1, 1]^d$ e gradientes one-hot: em cada passo uma coordenada $i$, sorteada independentemente com probabilidade $p_i$, recebe o gradiente $+1$ ou $-1$, e todas as demais coordenadas recebem $0$.
    1. Calcule ambas as cotas. Para o AdaGrad, limite o valor esperado de cada raiz quadrada com a desigualdade de Jensen e mostre que a razão entre a cota do AdaGrad e a cota da descida de gradiente é no máximo $\sum_i \sqrt{p_i}/\sqrt{d}$.
    1. Avalie a razão para $p_i$ uniforme e para frequências de Zipf $p_i \propto i^{-\alpha}$ com $d = 10^4$ e $\alpha \in \{1, 2, 3\}$.
    1. As frequências de palavras em textos naturais seguem a lei de Zipf com $\alpha \approx 1$, caso em que sua razão é cerca de $0.63$. Quanto do fator $\sqrt{d}$ da :numref:`subsec_mdl-per-coordinate` um modelo de saco de palavras obtém? Qual distribuição de massa de gradiente obteria o fator inteiro?
   :exlabel:`ex_mdl-adaptive-stochastic-methods-concentrated-gradients`

<!--en:d7f40a1b-->
1. **O exemplo de Reddi à mão.** Tome $C = 4$, $\beta_1 = 0$, o valor $\beta_2 = 1/(1 + C^2) = 1/17$ da proposição e nenhuma correção de viés, como em `online`.
    1. Suponha um passo fixo $\eta$, um iterado no interior de $[-1, 1]$ e $v_t$ estabilizado em seu padrão periódico. Escreva $v_a$ para o valor de $v$ após o passo $+C$, resolva a recursão de três passos para $v_a$ em forma fechada e deduza os valores periódicos $15.12$, $1.83$, $1.05$ e os três deslocamentos do texto. Calcule os três passos $\eta g_t/C$ do SGD. Quais passos o Adam amplia em relação ao SGD, e por quê?
    1. O AMSGrad substitui $v_t$ por $\tilde{v}_t = \max(\tilde{v}_{t-1}, v_t)$. Mostre que seu passo efetivo $\eta_t/\sqrt{\tilde{v}_t}$ é não crescente em $t$ sempre que $\eta_t$ o for. Calcule seus três deslocamentos no regime periódico e mostre que o deslocamento líquido é $-0.51\,\eta$.
    1. A proposição precisa de $\eta < \sqrt{1 - \beta_2}$ para os passos $\eta_t = \eta/\sqrt{t}$. Mostre onde isso é usado: iniciando um período em $x = 1$, use $v \ge (1-\beta_2)C^2$ após o gradiente $+C$ para mostrar que o primeiro passo do período cai em $(0, 1)$, de modo que a projeção não atua sobre ele.
   :exlabel:`ex_mdl-adaptive-stochastic-methods-reddi-by-hand`

<!--en:2e9f42d0-->
1. **Arrependimento da descida de gradiente online.** ● A descida de gradiente online projetada joga $\mathbf{x}_{t+1} = \Pi_{\mathcal{C}}(\mathbf{x}_t - \eta_t \mathbf{g}_t)$ com $\mathbf{g}_t = \nabla f_t(\mathbf{x}_t)$, em que $\Pi_{\mathcal{C}}$ é a projeção euclidiana sobre um conjunto convexo fechado $\mathcal{C}$ de diâmetro $D$, $\|\mathbf{g}_t\| \le G$ e os passos $\eta_t$ são não crescentes :cite:`Zinkevich.2003`.
    1. Demonstre que o arrependimento satisfaz

       $$\sum_{t=1}^{T} f_t(\mathbf{x}_t) - \min_{\mathbf{x} \in \mathcal{C}} \sum_{t=1}^{T} f_t(\mathbf{x}) \;\le\; \frac{D^2}{2\eta_T} + \frac{G^2}{2} \sum_{t=1}^{T} \eta_t.$$

       Parta de $f_t(\mathbf{x}_t) - f_t(\mathbf{x}) \le \mathbf{g}_t^\top(\mathbf{x}_t - \mathbf{x})$ e use o fato de que a projeção não aumenta distâncias a pontos de $\mathcal{C}$.
    1. Mostre que $\eta_t = D/(G\sqrt{t})$ fornece arrependimento de no máximo $\tfrac32 DG\sqrt{T}$ e que, para $\eta_t = c/t$, a cota cresce linearmente em $T$ para todo $c > 0$.
    1. Combine essas duas cotas com as taxas de decaimento do Exercício :exref:`ex_mdl-adaptive-stochastic-methods-adagrad-metric-view`c para explicar por que o AdaGrad divide por $\sqrt{\mathbf{s}_t}$ em vez de por $\mathbf{s}_t$.
   :exlabel:`ex_mdl-adaptive-stochastic-methods-regret-ogd`

<!--en:235dcc95-->
1. [code] **Sensibilidade à rotação.** ● Use `rotated`, `run` e as funções geradoras de atualização da célula `#adaptive-stochastic-methods-adam-vs-gd`.
    1. Mostre que os iterados da descida de gradiente e da bola pesada em $\mathbf{A}_\theta$ a partir de $\mathbf{R}_\theta(1, 1)^\top$ são $\mathbf{R}_\theta$ vezes seus iterados no vale alinhado, de modo que suas contagens de passos não dependem de $\theta$.
    1. Para $\beta_1 = 0$ em $\theta = \pi/4$, imprima $f$ após $40{,}000$ passos em cada $\eta$ da grade da tabela e compare com o valor $250\,\eta^2$ do texto. Qual componente do Adam fornece o que sobrevive de sua vantagem sobre a descida de gradiente?
    1. Imprima os passos efetivos por coordenada do Adam em $\theta = \pi/16$. Por que até essa pequena rotação remove a maior parte da razão de tamanhos de passo que o Adam constrói no vale alinhado?
    1. O Exercício :exref:`ex_mdl-gradient-based-optimization-steepest-other-norms` da :numref:`sec_mdl-gradient-based-optimization` identifica $-\mathrm{sign}(\mathbf{g})$ como a direção mais íngreme sob a norma $\ell_\infty$ e $-\mathbf{U}\mathbf{V}^\top$ como a direção mais íngreme sob a norma espectral, em que $\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$. Mostre que o Adam com $\beta_1 = \beta_2 = 0$ e $\epsilon = 0$ avança na direção $-\mathrm{sign}(\mathbf{g}_t)$. Em seguida, sejam $\mathbf{Q}_1$ e $\mathbf{Q}_2$ ortogonais; mostre que a aplicação $\mathbf{G} \mapsto \mathbf{U}\mathbf{V}^\top$ comuta com $\mathbf{G} \mapsto \mathbf{Q}_1 \mathbf{G} \mathbf{Q}_2$, e dê um exemplo de $2 \times 2$ no qual a aplicação de sinal não comuta. O que isso sugere sobre a sensibilidade à rotação do Muon em comparação com o Adam?
   :exlabel:`ex_mdl-adaptive-stochastic-methods-rotation-sensitivity`

<!--en:990611fd-->
1. [extended] **A restrição implícita $\ell_\infty$ do AdamW.** ●● A proposição da :numref:`subsec_mdl-decoupled-weight-decay` mostrou que os pontos fixos do AdamW ficam na caixa $|w_i| < 1/\lambda$ e, quando $\epsilon \to 0$, em sua fronteira onde quer que o gradiente não se anule. :citet:`Xie.Li.2024` demonstram que, se o AdamW em lote completo com $\beta_1 \le \beta_2$ e um cronograma de passos não crescente de soma divergente convergir, seu limite será um ponto KKT de $\min_{\mathbf{w}} \ell(\mathbf{w})$ sujeito a $\|\mathbf{w}\|_\infty \le 1/\lambda$.
    1. Um $\mathbf{w}$ viável é um ponto KKT desse problema (a :numref:`sec_mdl-constrained-optimization-duality` deduz as condições em geral) quando cada coordenada satisfaz $\partial_i \ell(\mathbf{w}) = 0$ se $|w_i| < 1/\lambda$ e $w_i\, \partial_i \ell(\mathbf{w}) \le 0$ se $|w_i| = 1/\lambda$. Mostre que, em tal ponto, nenhuma direção viável reduz $\ell$ em primeira ordem.
    1. Defina $\epsilon = 0$, o cenário do teorema, na condição do AdamW da :eqref:`eq_mdl-opt-adamw-fixed-point`. Mostre que uma coordenada com $\partial_i \ell \ne 0$ satisfaz as condições KKT. Por que essa condição sozinha não mostra $|w_i| \le 1/\lambda$ para uma coordenada cujo gradiente se anula?
    1. Gere dados linearmente separáveis de regressão logística com $n = 100$, $d = 5$, atributos normais padrão e rótulos $y_i = \mathrm{sign}(\mathbf{x}_i^\top \mathbf{w}_{\mathrm{true}})$, de modo que a perda sem regularização não tenha minimizador finito. Execute o AdamW em lote completo com $\epsilon = 10^{-16}$ por $5 \times 10^4$ passos, com $\eta$ decaindo de $10^{-2}$ até $0$ por um cronograma em cosseno, para $\lambda \in \{0.05, 0.1, 0.2\}$. Compare o resultado com a solução do problema restrito à caixa calculada pela descida de gradiente projetada, que aqui trunca cada coordenada a $[-1/\lambda, 1/\lambda]$ após cada passo de gradiente, e com o Adam em $\ell + \tfrac{\lambda}{2}\|\mathbf{w}\|^2$.
    1. Repita as execuções do AdamW com gradientes de minilote de tamanho $10$ e $50$. Onde o iterado termina em relação à caixa, e por quê?
    1. O que $\lambda$ controla no AdamW de acordo com esses resultados, e como isso difere da leitura de $\lambda$ como distribuição a priori gaussiana na :numref:`sec_mdl-maximum_likelihood`?
   :exlabel:`ex_mdl-adaptive-stochastic-methods-adamw-linf`

<!--en:a60e1f77-->
1. **A identidade de Kronecker e seu custo.** Use empilhamento por colunas para $\mathrm{vec}$.
    1. Demonstre $\mathrm{vec}(\mathbf{D}\mathbf{V}\mathbf{B}) = (\mathbf{B}^\top \otimes \mathbf{D})\,\mathrm{vec}(\mathbf{V})$ escrevendo a coluna $j$ do produto, e demonstre $(\mathbf{B} \otimes \mathbf{D})(\mathbf{B}' \otimes \mathbf{D}') = (\mathbf{B}\mathbf{B}') \otimes (\mathbf{D}\mathbf{D}')$.
    1. Deduza a :eqref:`eq_mdl-opt-kronecker` para fatores simétricos invertíveis. Qual fórmula a substitui para fatores que não são simétricos, e qual para empilhamento por linhas?
    1. Para uma camada de $m \times n$, conte as operações necessárias para inverter a matriz cheia de $mn \times mn$ e aplicá-la, em comparação com inverter os dois fatores e aplicá-los pela :eqref:`eq_mdl-opt-kronecker` ($O(m^3 + n^3 + mn(m + n))$). Avalie ambas as contagens em $m = n = 4096$ e em $m = 4096$, $n = 16384$.
    1. Para um único gradiente $\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$, defina $\mathbf{P}_{\mathrm{l}} = \mathbf{G}\mathbf{G}^\top$ e $\mathbf{P}_{\mathrm{r}} = \mathbf{G}^\top\mathbf{G}$. Mostre que o passo do Shampoo $\mathbf{P}_{\mathrm{l}}^{-1/4}\mathbf{G}\,\mathbf{P}_{\mathrm{r}}^{-1/4}$ é igual a $\mathbf{U}\mathbf{V}^\top$. O que a raiz quarta inversa deve significar quando $\mathbf{G}$ não é quadrada, e quais vetores singulares o resultado preserva?

<!--en:f53f2a34-->
[Discussões](https://d2l.discourse.group/t/36829)

<!--en:b694fbe2-->
Métodos Adaptativos<br>**AdaGrad · RMSProp · Adam e correção de viés · invariância de escala · sensibilidade à rotação · AdamW · aquecimento · K-FAC e Muon**

<!--en:9654e43b-->
::: {.slide title="Por Que Uma Taxa de Aprendizado Global Estrangula Redes"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:25d8c212-->
Redes neurais modernas têm de $10^7$ a $10^{11}$ parâmetros cujas curvaturas diferem por ordens de grandeza entre camadas e coordenadas. Em $f(\mathbf{x}) = \tfrac12(x_1^2 + 1000\,x_2^2)$ de $(1, 1)$ até $f(\mathbf{x}) < 10^{-8}$:

<!--en:250c7aad-->
- **GD ótima com passo único ($\eta = 2/1001$):** $6{,}160$ passos.

<!--en:c790cd3d-->
- **Momento de bola pesada ajustado:** $296$ passos.

<!--en:2382bcd5-->
- **Reescalonamento RMS por coordenada (alinhado):** **$22$ passos**, e aumentar $\kappa$ de $10^3$ para $10^5$ acrescenta apenas $6$ passos.

<!--en:dfb2be84-->
- **Rotacionado em $45^\circ$:** apenas o reescalonamento **nunca** atinge $10^{-8}$.

<!--en:1b295193-->
::: {.slide title="Precondicionamento Diagonal Ideal vs. Substitutos pelo Gradiente"}

<!--en:a292733c-->
[Reescalonamento por Coordenada]{.kicker}

<!--en:c764f46d-->
Em uma tigela diagonal $f(\mathbf{x}) = \tfrac12\sum_i h_i x_i^2$, cada coordenada atualiza-se via $x_{t+1,i} = (1 - \eta_i h_i)x_{t,i}$:

<!--en:65f5dfc6-->
- **Ideal de Newton diagonal:** escolher $\eta_i = 1/h_i$ chega a zero em 1 passo e elimina $\kappa = h_{\max}/h_{\min}$.

<!--en:19092a99-->
- **Curvaturas desconhecidas e ruidosas:** no aprendizado profundo, $h_i$ é desconhecida e mascarada pelo ruído do minilote.

<!--en:090e1d6e-->
- **Substituto pelo RMS do gradiente:** como $|g_i| = h_i|x_i|$, dividir cada passo por um RMS móvel dos gradientes passados $\sqrt{v_{t,i}}$ atribui automaticamente passos menores aos eixos mais íngremes.

<!--en:b1927b21-->
::: {.slide title="AdaGrad: Normalização Acumulada por Coordenada"}

<!--en:260a9800-->
[AdaGrad]{.kicker}

<!--en:25a4f19e-->
O **AdaGrad** acumula a soma dos gradientes ao quadrado $\mathbf{s}_t$ elemento a elemento e divide cada passo por $\sqrt{s_{t,i}}$:

<!--en:a57928d1-->
- **Atributos raros vs. frequentes:** após $10^4$ passos, um atributo frequente ($g_{t,1} = \pm 1$) recebe passo $\eta/100$, enquanto um embedding de token raro que ativa uma vez recebe o passo completo $\eta$.

<!--en:46b4d4ab-->
- **Métrica diagonal:** descida mais íngreme sob $\mathbf{P}_t = \mathrm{diag}(\sqrt{\mathbf{s}_t})$.

<!--en:fa9992cb-->
::: {.slide title="Arrependimento Convexo Online e o Decaimento Embutido do AdaGrad"}

<!--en:260a9800-2-->
[AdaGrad]{.kicker}

<!--en:20310b10-->
O AdaGrad foi projetado para **otimização convexa online**, minimizando o arrependimento acumulado $\sum_{t=1}^T f_t(\mathbf{x}_t) - \min_{\mathbf{x}} \sum_{t=1}^T f_t(\mathbf{x})$:

<!--en:b5ac5605-->
- **Cota de arrependimento adaptativa às coordenadas:** em uma caixa de diâmetro $\ell_\infty$ igual a $D_\infty$ ($D_2 = \sqrt{d}\,D_\infty$), a descida de gradiente online atinge arrependimento $O(D_2 G\sqrt{T})$, enquanto o AdaGrad atinge:
  $$\text{Regret}_T(\text{AdaGrad}) = O\!\left(D_\infty \sum_{i=1}^d \sqrt{\sum_{t=1}^T g_{t,i}^2}\right)$$
  Quando a massa do gradiente se concentra em um pequeno subconjunto de coordenadas (por exemplo, frequências de palavras de Zipf), a cota do AdaGrad chega a ser até $\sqrt{d}$ vezes menor.

<!--en:97e879f1-->
- **Por que o AdaGrad estagna em redes profundas:** sob ruído persistente de minilote com variância $\sigma^2$, a soma acumulada cresce linearmente ($s_{t,i} \approx \sigma^2 t$), forçando o tamanho de passo efetivo $\eta/(\sigma\sqrt{t})$ a decair implacavelmente até zero mesmo quando o otimizador está longe de um mínimo.

<!--en:92b46ebf-->
::: {.slide title="RMSProp: Média Móvel Exponencial de Quadrados"}

<!--en:574f0b23-->
[RMSProp]{.kicker}

<!--en:347d2c90-->
O **RMSProp** substitui a soma histórica completa do AdaGrad por uma média móvel exponencial (EMA) dos gradientes ao quadrado:

<!--en:226fb179-->
- **Janela finita de memória:** gradientes passados ao quadrado perdem metade do peso a cada $k_{1/2} = \frac{\log 2}{1 - \beta_2}$ passos ($\approx 7$ passos em $\beta_2 = 0.9$, $\approx 693$ passos em $\beta_2 = 0.999$).

<!--en:e128daba-->
- **Passos que não somem:** tamanhos de passo efetivos permanecem limitados longe de zero sob ruído estacionário e acompanham mudanças de curvatura.

<!--en:b7ef2396-->
::: {.slide title="Adam: Combinando Momento com Normalização RMS"}

<!--en:4fdf6ec1-->
[Adam]{.kicker}

<!--en:fc28ac09-->
O **Adam** combina a EMA de segundo momento $\mathbf{v}_t$ do RMSProp com uma EMA de momento de primeira ordem $\mathbf{m}_t$, corrigindo ambas pela inicialização em zero:

<!--en:e75da66f-->
- **Padrões habituais:** $\beta_1 = 0.9$ (meia-vida $\approx 7$ passos), $\beta_2 = 0.999$ (meia-vida $\approx 693$ passos), $\epsilon = 10^{-8}$.

<!--en:31d19444-->
- **Ação dupla:** $\hat{\mathbf{m}}_t$ amortece oscilações de alta frequência antes do reescalonamento por $\sqrt{\hat{\mathbf{v}}_t}$.

<!--en:e318e5f1-->
::: {.slide title="Por Que a Inicialização em Zero Exige Correção de Viés"}

<!--en:4fdf6ec1-2-->
[Adam]{.kicker}

<!--en:d0e9eca6-->
Se a escala do gradiente ao quadrado for estacionária ($\mathbb{E}[\mathbf{g}_\tau^2] = \overline{\mathbf{g}^2}$), somar a série geométrica fornece:

<!--en:b13cf763-->
- Em $\beta_2 = 0.999$, $\mathbf{v}_{10}$ retém apenas $1\%$ de $\overline{\mathbf{g}^2}$, e $\mathbf{v}_{1000}$ retém apenas $63\%$.

<!--en:8fdff086-->
- **Inflação do passo sem correção:** omitir ambas as correções multiplica a atualização por $\frac{1 - \beta_1^t}{\sqrt{1 - \beta_2^t}}$, começando em $3.16\times$ ($t=1$) e atingindo o pico de **$6.6\times$** ($t=12$) porque $\mathbf{m}_t$ preenche-se $100\times$ mais rápido do que $\mathbf{v}_t$.

<!--en:4cada730-->
::: {.slide title="Invariância Exata de Escala por Coordenada no Adam"}

<!--en:3142969a-->
[Invariância de Escala]{.kicker}

<!--en:02aab5fa-->
Quando $\epsilon = 0$ e $\nabla\tilde{f}(\mathbf{x}) = \mathrm{diag}(c_1, \ldots, c_d)\nabla f(\mathbf{x})$ ($c_i > 0$), a linearidade das EMAs fornece $\tilde{m}_{t,i} = c_i m_{t,i}$ e $\tilde{v}_{t,i} = c_i^2 v_{t,i}$:

<!--en:1a77bd6b-->
- **Trajetórias idênticas:** o Adam em $\tfrac12(x_1^2 + 1000\,x_2^2)$ a partir de $(1, 1)$ segue exatamente o mesmo caminho $x_{t,1} = x_{t,2}$ que na esfera redonda $\tfrac12(x_1^2 + x_2^2)$.

<!--en:54c5cecd-->
::: {.slide title="Consequências e Limites da Invariância de Escala"}

<!--en:3142969a-2-->
[Invariância de Escala]{.kicker}

<!--en:7a7a8004-->
Aplicar o teorema da invariância de escala a $f(\mathbf{x}) = \tfrac12\sum_{i=1}^d h_i x_i^2$ explica tanto a força do Adam em vales alinhados quanto suas fronteiras estruturais:

<!--en:cb22dd60-->
- **Todo vale alinhado é uma tigela redonda:** como $\nabla f(\mathbf{x}) = \mathrm{diag}(h)\,\mathbf{x}$ é o gradiente da esfera isotrópica $\tfrac12\|\mathbf{x}\|^2$ reescalonado por $c_i = h_i$, o Adam em $\tfrac12(x_1^2 + 1000\,x_2^2)$ a partir de $(1, 1)$ segue *exatamente a mesma trajetória* $x_{t,1} = x_{t,2}$ que o Adam em $\tfrac12(x_1^2 + x_2^2)$.

<!--en:c0ace18b-->
- **A distância substitui a curvatura:** como os passos iniciais deslocam cada coordenada por aproximadamente $\pm\eta$ independentemente de $h_i$, a contagem de iterações escala com a distância inicial $\|\mathbf{x}_0\|_\infty / \eta$ em vez de $\kappa = h_{\max}/h_{\min}$.

<!--en:a5b0c075-->
- **Três fronteiras da invariância:**
  1. $\epsilon > 0$ quebra a invariância assim que $|g_{t,i}| \lesssim \epsilon$.
  2. O Adam *não* é descida pelo sinal em geral: ele se reduz a $-\eta\,\mathrm{sign}(\mathbf{g}_t)$ apenas em $t=1$, quando $\beta_1 = \beta_2 = 0$ ou quando $|g_{t,i}|$ é constante ao longo da memória de $\hat{v}_t$.
  3. A invariância vale apenas para reescalonamentos *diagonais* de coordenadas, falhando sob rotações ortogonais.

<!--en:d49581f7-->
::: {.slide title="Benchmark Justo: Vale Alinhado vs. Rotacionado em 45°"}

<!--en:61096002-->
[Sensibilidade à Rotação]{.kicker}

<!--en:069f4ab7-->
Comparamos a GD e a bola pesada ajustadas de forma ótima (dados os autovalores exatos $\mu = 1, L = 1000$) com uma varredura de 7 taxas de aprendizado para o Adam ($\beta_1 = 0$ apenas com reescalonamento vs. $\beta_1 = 0.9$) no vale alinhado e no vale rotacionado por $\theta = 45^\circ$:

<!--en:3e8670ce-->
::: {.slide title="Dissecando o Benchmark: Robustez vs. Rotação"}

<!--en:61096002-2-->
[Sensibilidade à Rotação]{.kicker}

<!--en:d4c5362d-->
- **Alinhado ($\theta = 0^\circ$):** o Adam apenas com reescalonamento ($\beta_1 = 0$) termina em **$22$ passos**, e o Adam padrão ($\beta_1 = 0.9$) termina em $165$–$205$ passos ao longo de uma faixa de $100\times$ em $\eta$.

<!--en:e5f02348-->
- **Rotacionado ($\theta = 45^\circ$):** a GD ($6{,}160$ passos) e a bola pesada ($296$ passos) são invariantes por rotação, ao passo que o Adam apenas com reescalonamento trava em um ciclo de período 2 e o Adam padrão desacelera para $559$–$12{,}862$ passos.

<!--en:2264e929-->
- **Por que $45^\circ$ quebra o reescalonamento diagonal:** o modo íngreme $(-1, 1)/\sqrt{2}$ projeta-se igualmente sobre ambos os eixos, tornando $\hat{v}_{t,1} \approx \hat{v}_{t,2}$ de modo que o precondicionador diagonal colapsa em um escalar.

<!--en:0440115c-->
::: {.slide title="Tamanhos de Passo Efetivos entre Razões de Curvatura"}

<!--en:61096002-3-->
[Sensibilidade à Rotação]{.kicker}

<!--en:0107200e-->
No vale alinhado ($\beta_1 = 0, \eta = 0.1, \epsilon = 0$), o Adam descobre a razão de curvaturas $1000{:}1$ já no passo 1 apenas pelas magnitudes dos gradientes:

<!--en:eac28b69-->
- Aumentar $\kappa$ em $10^5\times$ ($1$ $\to$ $10^3$ $\to$ $10^5$) acrescenta apenas $14$ passos ($40$ $\to$ $48$ $\to$ $54$), enquanto afastar $\mathbf{x}_0$ em $100\times$ ($1$ $\to$ $100$) multiplica a contagem de passos por $\approx 86\times$ ($48$ $\to$ $4{,}145$).

<!--en:31d4da85-->
::: {.slide title="O Contraexemplo Convexo de Reddi: Quando o Adam Diverge"}

<!--en:b72f7060-->
[Limites de Convergência]{.kicker}

<!--en:5e7d86f7-->
Em $x \in [-1, 1]$, considere as perdas convexas 3-periódicas $(+4x, -x, -x)$, cujas inclinações somam $+2$ em cada período, com único ótimo $x^\star = -1$:

<!--en:a75ecaf2-->
- **Memória curta da EMA ($\beta_2 = 1/17, \beta_1 = 0$):** ao longo de $(+4, -1, -1)$, $\sqrt{v_t}$ estabiliza-se em $(3.89, 1.35, 1.02)$, produzindo passos normalizados $-1.03\eta, +0.74\eta, +0.98\eta$ (deriva líquida **$+0.69\eta > 0$** rumo ao pior ponto $x = +1$).

<!--en:57a5cb31-->
- **Correção do AMSGrad:** usar o máximo acumulado $\tilde{v}_t = \max(\tilde{v}_{t-1}, v_t)$ fixa $\sqrt{\tilde{v}_t} = 3.89$, restaurando a deriva líquida $-0.51\eta$ rumo a $x^\star = -1$.

<!--en:43db8fef-->
::: {.slide title="O AMSGrad Restaura a Convergência via Máximos Acumulados"}

<!--en:b72f7060-2-->
[Limites de Convergência]{.kicker}

<!--en:de40e535-->
O **AMSGrad** corrige o contraexemplo de Reddi substituindo $\mathbf{v}_t$ no denominador por seu máximo acumulado $\tilde{\mathbf{v}}_t = \max(\tilde{\mathbf{v}}_{t-1}, \mathbf{v}_t)$, garantindo passos efetivos não crescentes $\eta_t / \sqrt{\tilde{\mathbf{v}}_t}$:

<!--en:0fa73d66-->
- Com $\tilde{v}_t$ fixado em $15.12$, os três passos tornam-se $-1.03\eta, +0.26\eta, +0.26\eta$ (deriva líquida $-0.51\eta$ rumo a $x^\star = -1$), igualando o SGD enquanto o Adam padrão trava em $x = +1$.

<!--en:1cb52370-->
::: {.slide title="Decaimento de Pesos em Métodos Adaptativos: Acoplado vs. AdamW"}

<!--en:1fdef517-->
[Decaimento de Pesos Desacoplado]{.kicker}

<!--en:de06a05d-->
No SGD simples, somar uma penalidade $\ell_2$ igual a $\tfrac{\lambda}{2}\|\mathbf{w}\|^2$ à perda ($\mathbf{g}_t \leftarrow \mathbf{g}_t + \lambda\mathbf{w}_t$) é idêntico a multiplicar os pesos por $(1 - \eta\lambda)$ em cada passo. No Adam, passar $\lambda\mathbf{w}_t$ pelo precondicionador $\sqrt{\hat{\mathbf{v}}_t}$ acopla o decaimento à escala do gradiente:

<!--en:8073ff85-->
- **A falha do decaimento $\ell_2$ acoplado:** coordenadas com gradientes históricos grandes ($\sqrt{\hat{v}_{t,i}} \gg 1$) recebem decaimento de pesos quase nulo, enquanto coordenadas silenciosas ($\sqrt{\hat{v}_{t,i}} \ll 1$) são encolhidas agressivamente.

<!--en:c0526a26-->
- **A atualização do AdamW (Loshchilov e Hutter, 2019):**
  $$\mathbf{w}_{t+1} = (1 - \eta\lambda)\,\mathbf{w}_t - \eta\,\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon}$$
  Apenas o gradiente da perda nos dados entra em $\mathbf{m}_t$ e $\mathbf{v}_t$, enquanto o encolhimento multiplicativo $(1 - \eta\lambda)$ atua uniformemente sobre todos os parâmetros.

<!--en:339f1e6f-->
::: {.slide title="Como o Decaimento Acoplado Distorce o Encolhimento sob Ruído"}

<!--en:1fdef517-2-->
[Decaimento de Pesos Desacoplado]{.kicker}

<!--en:096e57bb-->
Simule dois grupos de $10^4$ pesos inicializados em $w_0 = 1$ recebendo puro ruído gaussiano de gradiente de média zero nas escalas $\sigma_1 = 10$ e $\sigma_2 = 0.1$ ao longo de $T = 4{,}000$ passos ($\eta = 10^{-3}, \lambda = 0.1$):

<!--en:c86a3eec-->
- O Adam acoplado decai os pesos silenciosos $100\times$ mais rápido ($10^{-3}$ vs. $10^{-5}$ por passo, terminando em cerca de $0.03$ vs. $0.96$), enquanto o AdamW encolhe ambos os grupos uniformemente para $(1 - \eta\lambda)^T \approx \exp(-0.4) \approx 0.670$.

<!--en:b5ab4f4f-->
::: {.slide title="Pontos Fixos sob Gradiente Exato: MAP vs. Caixa ℓ∞"}

<!--en:1fdef517-3-->
[Decaimento de Pesos Desacoplado]{.kicker}

<!--en:fed116f0-->
Quando os gradientes exatos estabilizam ($\hat{\mathbf{m}}_t \to \mathbf{u}, \hat{\mathbf{v}}_t \to \mathbf{u}^2$), o Adam acoplado e o AdamW convergem para pontos estacionários distintos:

<!--en:2b28feef-->
- **Adam acoplado:** anula-se se e somente se $\nabla\ell(\mathbf{w}) + \lambda\mathbf{w} = \mathbf{0}$ (MAP gaussiano).

<!--en:01558ae1-->
- **AdamW desacoplado ($\epsilon \to 0$):** impõe as condições KKT de uma restrição implícita de caixa $\ell_\infty$, $\min_{\|\mathbf{w}\|_\infty \le 1/\lambda} \ell(\mathbf{w})$.

<!--en:050a06db-->
::: {.slide title="Anatomia dos Passos Iniciais e Aquecimento da Taxa de Aprendizado"}

<!--en:88464b8d-->
[Dinâmica de Aquecimento]{.kicker}

<!--en:fae3482b-->
No passo $t = 1$, a correção de viés fornece $\hat{\mathbf{m}}_1 = \mathbf{g}_1$ e $\hat{\mathbf{v}}_1 = \mathbf{g}_1^2$, de modo que a primeiríssima atualização do Adam é um passo completo de sinal em todas as coordenadas:

<!--en:ba615cc3-->
- **Por que coordenadas de puro ruído saltam $4\times$ mais longe em $t = 1$:** em uma coordenada cujo gradiente é ruído independente de média zero $g_t \sim \mathcal{N}(0, \sigma^2)$, o passo em $t = 1$ tem magnitude RMS igual a $1.00\,\eta$.

<!--en:b389e874-->
- **Variância em regime estacionário da EMA de momento:** uma vez que $\mathbf{m}_t = (1 - \beta_1)\sum_{\tau \le t}\beta_1^{t-\tau}g_\tau$ tirou a média de $\sim \frac{1}{1-\beta_1} = 10$ amostras independentes, sua variância cai para $\frac{1 - \beta_1}{1 + \beta_1}\sigma^2$, de modo que a atualização RMS estacionária é apenas:
  $$\text{RMS}\!\left(\frac{\hat{m}_t}{\sqrt{\hat{v}_t}}\right) \to \sqrt{\frac{1 - \beta_1}{1 + \beta_1}} = \sqrt{\frac{0.1}{1.9}} \approx 0.23$$

<!--en:0f7f8b3e-->
::: {.slide title="Decompondo a Instabilidade Inicial: Momento vs. Viés"}

<!--en:88464b8d-2-->
[Dinâmica de Aquecimento]{.kicker}

<!--en:aca4ddae-->
Acompanhar a atualização RMS (em unidades de $\eta$) em $20{,}000$ coordenadas independentes de ruído separa o papel da janela de momento, da correção de viés e do aquecimento linear:

<!--en:e787d57a-->
::: {.slide title="Decompondo a Instabilidade Inicial: Momento vs. Viés (cont.)"}

<!--en:88464b8d-3-->
[Dinâmica de Aquecimento]{.kicker}

<!--en:dbfd61e5-->
- Substituir $\hat{\mathbf{v}}_t$ pela variância exata $\sigma^2 = 1$ deixa inalterada a curva $1.00 \to 0.23$: a inflação inicial do passo em coordenadas ruidosas provém da janela de momento de $10$ passos (domada por um aquecimento de $20$ passos), ao passo que aquecimentos mais longos em redes profundas protegem contra a alta nitidez inicial $\lambda_{\max}$ da hessiana.

<!--en:e154f377-->
::: {.slide title="Além do Reescalonamento Diagonal: Métricas Fatoradas por Kronecker"}

<!--en:03593d93-->
[Precondicionadores Estruturados]{.kicker}

<!--en:603ac64b-->
Para lidar com vales rotacionados nos quais a curvatura mistura coordenadas sem pagar $O(d^2)$ de armazenamento por um precondicionador completo de $d \times d$, métodos estruturados exploram a **forma matricial** das camadas de redes neurais:

<!--en:78c115b8-->
- **Gradientes de camada de posto um:** para uma camada linear $\mathbf{y} = \mathbf{W}\mathbf{a}$ com $\mathbf{W} \in \mathbb{R}^{m \times n}$, entrada $\mathbf{a} \in \mathbb{R}^n$ e gradiente na saída $\boldsymbol{\delta} = \partial\ell/\partial\mathbf{y} \in \mathbb{R}^m$, o gradiente dos pesos é $\mathbf{G} = \boldsymbol{\delta}\mathbf{a}^\top$, ou na forma vetorial empilhada $\mathrm{vec}(\mathbf{G}) = \mathbf{a} \otimes \boldsymbol{\delta}$.

<!--en:27c59ab3-->
- **Fatoração de Kronecker:** aproximar a curvatura de produto externo de $(mn) \times (mn)$, $\mathbb{E}[(\mathbf{a}\mathbf{a}^\top) \otimes (\boldsymbol{\delta}\boldsymbol{\delta}^\top)]$, por $\mathbf{S}_{\mathrm{in}} \otimes \mathbf{S}_{\mathrm{out}}$ (em que $\mathbf{S}_{\mathrm{in}} = \mathbb{E}[\mathbf{a}\mathbf{a}^\top] \in \mathbb{R}^{n \times n}$ e $\mathbf{S}_{\mathrm{out}} = \mathbb{E}[\boldsymbol{\delta}\boldsymbol{\delta}^\top] \in \mathbb{R}^{m \times m}$) permite inverter e aplicar o precondicionador via dois pequenos produtos de matrizes:
  $$\big(\mathbf{S}_{\mathrm{in}} \otimes \mathbf{S}_{\mathrm{out}}\big)^{-1}\mathrm{vec}(\mathbf{V}) = \mathrm{vec}\big(\mathbf{S}_{\mathrm{out}}^{-1}\,\mathbf{V}\,\mathbf{S}_{\mathrm{in}}^{-1}\big)$$

<!--en:d1ed3954-->
::: {.slide title="Economia de Memória e FLOPs da Fatoração de Kronecker"}

<!--en:03593d93-2-->
[Precondicionadores Estruturados]{.kicker}

<!--en:9822a076-->
Para uma única matriz de pesos de Transformer de $4096 \times 4096$ ($d = mn \approx 1.68 \times 10^7$ parâmetros), compare uma matriz completa de curvatura de $(mn) \times (mn)$ com dois fatores de Kronecker de $4096 \times 4096$:

<!--en:6514b2d5-->
- A fatoração de Kronecker reduz o armazenamento em **$8.4 \times 10^6\times$** (de $2.8 \times 10^{14}$ elementos para $3.4 \times 10^7$) e o custo de inversão em **$3.4 \times 10^{10}\times$** (de $4.7 \times 10^{21}$ FLOPs para $1.4 \times 10^{11}$ FLOPs).

<!--en:9548be14-->
::: {.slide title="A Escada de Precondicionamento: K-FAC, Shampoo, Muon"}

<!--en:03593d93-3-->
[Precondicionadores Estruturados]{.kicker}

<!--en:c4bc3293-->
Otimizadores matriciais modernos aplicam precondicionamento bilateral $\mathbf{G} \mapsto \mathbf{P}_{\mathrm{l}}^{-a}\mathbf{G}\mathbf{P}_{\mathrm{r}}^{-a}$ a uma matriz de gradiente/momento de $m \times n$, $\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$:

<!--en:79e6fe78-->
- **K-FAC ($a = 1$) e Shampoo ($a = 1/4$):** aproximam os fatores de Fisher / AdaGrad matricial por meio de covariâncias de linhas e colunas.

<!--en:14ca6977-->
- **Muon (fator polar $\mathbf{U}\mathbf{V}^\top$):** equaliza todos os valores singulares a $1$ via rápidas iterações de Newton–Schulz e comuta com rotações ortogonais arbitrárias.

<!--en:c798e3a3-->
::: {.slide title="Teste de Conceitos: Invariância de Escala, AdamW e Muon"}

<!--en:26a317d8-->
[Teste de Conceitos]{.kicker}

<!--en:d5f3fdb4-->
Teste sua compreensão dos otimizadores adaptativos e com precondicionamento matricial:

<!--en:7e3f3b1c-->
1. No passo $t = 1$, quanto o Adam corrigido por viés ($\epsilon = 10^{-8}$) desloca uma coordenada com gradiente $g_{1,i} = 10^{-6}$, e após quantos passos $\beta_2 = 0.999$ reduz pela metade o peso de um gradiente antigo ao quadrado?

<!--en:3b6989ab-->
2. Na perda 1D $\ell(w) = \tfrac12(w - 3)^2$ com gradientes exatos e $\lambda = 1$, qual é o ponto fixo estacionário do Adam acoplado (penalidade $\ell_2$) versus o AdamW desacoplado ($\epsilon \to 0$)?

<!--en:6fce0983-->
3. Por que rotacionar o vale $1000{:}1$ em $45^\circ$ derrota o reescalonamento diagonal do Adam enquanto mantém equivariante o fator polar $\mathbf{U}\mathbf{V}^\top$ do Muon?

<!--en:399b9ffa-->
**Respostas:** **(1)** Em $t = 1$, $\hat{m}_{1,i}/\sqrt{\hat{v}_{1,i}} = \mathrm{sign}(g_{1,i})$, logo o tamanho do passo é $\eta \frac{10^{-6}}{10^{-6} + 10^{-8}} \approx \mathbf{0.99\,\eta}$. A meia-vida para $\beta_2 = 0.999$ é $\frac{\log 2}{1 - 0.999} \approx \mathbf{693\text{ steps}}$. **(2) Adam acoplado** resolve $(w - 3) + \lambda w = 0 \implies w^\star = \frac{3}{1+1} = \mathbf{1.5}$. **AdamW** trunca o minimizador irrestrito $w = 3$ à caixa $\ell_\infty$ dada por $|w| \le 1/\lambda = 1$, estabilizando em $w^\star = \mathbf{1.0}$. **(3)** Uma rotação de $45^\circ$ mistura as coordenadas de modo que ambos os eixos enxergam o modo íngreme ($\hat{v}_1 \approx \hat{v}_2$), reduzindo o precondicionador diagonal do Adam a uma identidade escalar. Em contrapartida, sob rotações ortogonais $\mathbf{Q}_1\mathbf{G}\mathbf{Q}_2^\top = (\mathbf{Q}_1\mathbf{U})\boldsymbol{\Sigma}(\mathbf{Q}_2\mathbf{V})^\top$, o fator polar passa a $\mathbf{Q}_1(\mathbf{U}\mathbf{V}^\top)\mathbf{Q}_2^\top$, girando de forma limpa com a base.

<!--en:912429bf-->
::: {.slide title="Resumo: Precondicionadores Adaptativos e Estruturados"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:b5b0979a-->
| Otimizador | Precondicionador / forma de atualização | Propriedade de invariância | Custo de memória | Ponto forte principal e limitação |

<!--en:96274ca8-->
| **AdaGrad** | $\mathbf{s}_t = \sum_{\tau \le t}\mathbf{g}_\tau^2$, passo $\propto \mathbf{s}_t^{-1/2}\mathbf{g}_t$ | Escala diagonal de coordenadas | $1$ vetor ($d$) | Arrependimento convexo esparso ótimo; decaimento $1/\sqrt{t}$ estagna em redes profundas |

<!--en:b5b66ecb-->
| **RMSProp** | $\mathbf{v}_t = \beta_2\mathbf{v}_{t-1} + (1-\beta_2)\mathbf{g}_t^2$ | Escala diagonal de coordenadas | $1$ vetor ($d$) | Passos que não se anulam; ruidoso sem suavização por momento |

<!--en:d7397442-->
| **Adam / AMSGrad** | Corrigido por viés $\hat{\mathbf{m}}_t / (\sqrt{\hat{\mathbf{v}}_t} + \epsilon)$ | Escala diagonal exata ($\epsilon=0$) | $2$ vetores ($2d$) | Rápido e robusto em vales alinhados aos eixos; falha sob rotação de $45^\circ$ |

<!--en:a17d0641-->
| **AdamW** | Desacoplado $(1-\eta\lambda)\mathbf{w}_t - \eta\hat{\mathbf{m}}_t/\sqrt{\hat{\mathbf{v}}_t}$ | Decaimento uniforme entre escalas | $2$ vetores ($2d$) | Padrão para Transformers; pontos fixos ficam na caixa $\ell_\infty$ dada por $\|\mathbf{w}\|_\infty \le 1/\lambda$ |

<!--en:1a64a295-->
| **K-FAC / Shampoo** | Bilateral $\mathbf{P}_{\mathrm{l}}^{-a}\mathbf{G}\mathbf{P}_{\mathrm{r}}^{-a}$ (camada $m \times n$) | Transformações de linhas/colunas da camada | $m^2 + n^2$ por camada | Captura correlações entre coordenadas; raízes/inversas matriciais periódicas |

<!--en:6fe15f13-->
| **Muon** | Fator polar ortogonal $\mathbf{U}\mathbf{V}^\top$ de $\mathbf{M}_t$ | Rotações ortogonais de linhas/colunas | $1$ matriz ($mn$) | Equaliza valores singulares via produtos matriciais rápidos de Newton–Schulz |
