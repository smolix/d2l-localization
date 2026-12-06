<!--en:ebe0b943-->
# Paisagens e Descida de Gradiente

<!--en:c74a46d7-->
Por trás de suas diferenças em momento, pré-condicionamento adaptativo ou cronogramas de taxa de aprendizado, todos os otimizadores padrão do aprendizado profundo iteram a mesma operação fundamental: avaliar o gradiente da perda e dar um passo na direção oposta. Por que esse passo avança rapidamente em algumas funções objetivo e rasteja em outras, e por que elevar a taxa de aprendizado além de um limiar provoca divergência repentina?

<!--en:8d6f7d34-->
Uma rede com $d$ parâmetros define um risco empírico $f: \mathbb{R}^d \to \mathbb{R}$ sobre um vetor de parâmetros $d$-dimensional $\mathbf{x}$. Embora a generalização dependa em última análise do risco esperado em dados não vistos (:numref:`subsec_empirical-risk-and-risk`), a tarefa primária de um algoritmo de otimização é reduzir o objetivo empírico $f(\mathbf{x})$ da forma mais rápida e confiável possível. Exposições tradicionais de otimização não convexa costumam enfatizar o perigo de ficar preso em mínimos locais ruins. Em redes neurais de alta dimensão, contudo, dois outros aspectos geométricos dominam a dinâmica de treinamento: o **mau condicionamento** (grandes disparidades de curvatura entre diferentes direções) e os **pontos de sela**.

<!--en:134ffc29-->
Nesta seção, analisamos primeiro a descida de gradiente em um vale quadrático bidimensional mal condicionado para estabelecer a relação exata entre curvatura, máxima taxa de aprendizado estável e número de iterações. Em seguida, examinamos pontos críticos, pontos de sela e platôs em paisagens de perda de alta dimensão, demonstramos a garantia geral de descida para funções suaves, mostramos como a taxa de aprendizado seleciona mínimos locais pela sua nitidez (conduzindo ao *limiar de estabilidade* no treinamento de redes neurais) e introduzimos o *pré-condicionamento* como remédio para o mau condicionamento.

<!--en:c523e94a-->
## Paisagens de Otimização e o Número de Condicionamento

<!--en:85c9be8f-->
Para isolar o efeito da curvatura desigual, considere a função objetivo quadrática bidimensional

<!--en:83fb3963-->
cujo único mínimo situa-se na origem. A segunda derivada (curvatura) vale $\lambda_1 = 0.2$ ao longo do eixo plano $x_1$ e $\lambda_2 = 4$ ao longo do eixo íngreme $x_2$, produzindo curvas de nível elípticas alongadas que formam um vale estreito.

<!--en:2efd081f-->
A descida de gradiente com taxa de aprendizado $\eta > 0$ atualiza a iterada via $\mathbf{x} \leftarrow \mathbf{x} - \eta \nabla f(\mathbf{x})$. Como $\nabla f(\mathbf{x}) = (0.2 x_1, 4 x_2)$, as duas coordenadas desacoplam-se e evoluem multiplicativamente a cada passo:

<!--en:4f80d4cf-->
Cada coordenada impõe uma restrição concorrente sobre $\eta$:

<!--en:d505b673-->
* **Teto de estabilidade (direção íngreme):** a coordenada íngreme $x_2$ contrai se e somente se $|1 - 4\eta| < 1$, o que impõe o teto rígido de estabilidade $\eta < 0.5$.

<!--en:140eeafb-->
* **Ritmo de convergência (direção plana):** para qualquer tamanho de passo estável $\eta < 0.5$, o fator de contração plano satisfaz $1 - 0.2\eta > 0.9$, o que significa que cada passo remove menos de $10\%$ do erro restante ao longo de $x_1$.

<!--en:949b3a7e-->
Salvamos em `d2l` a função objetivo do vale `f_valley`, seu gradiente `valley_grad`, um executor de trajetórias bidimensionais `train_2d` partindo de $(-5, -2)$ e o passo de descida de gradiente simples `gd_2d`, de modo que as seções seguintes possam avaliar todos os otimizadores exatamente sobre a mesma superfície.

<!--en:d2765e7d-->
Em $\eta = 0.45$, logo abaixo do teto de estabilidade, o multiplicador íngreme vale $1 - 4(0.45) = -0.8$, de modo que $x_2$ ultrapassa o fundo do vale e inverte o sinal a cada passo enquanto encolhe $20\%$ em magnitude. Enquanto isso, o multiplicador plano vale $1 - 0.2(0.45) = 0.91$, de sorte que após $30$ passos a partir de $(-5, -2)$ a coordenada plana ainda permanece próxima de $-5 \times 0.91^{30} \approx -0.3$.

<!--en:dd2480cb-->
Varrer $\eta$ sobre $(0, 0.5]$ mostra como o tempo global de convergência (medido pelo número de passos necessários para trazer ambas as coordenadas para dentro de $1\%$ de sua distância inicial até a origem) depende do equilíbrio entre esses dois fatores:

<!--en:03ac74cf-->
O tamanho de passo ótimo iguala as magnitudes dos multiplicadores plano e íngreme, $1 - 0.2\eta = -(1 - 4\eta)$, resultando em $\eta^\star = 2 / 4.2 \approx 0.476$, em que ambos os fatores têm magnitude $0.905$ e a convergência até $1\%$ leva $47$ passos. Observe a forte assimetria perto do limiar de estabilidade: reduzir ligeiramente abaixo de $\eta^\star$ para $\eta = 0.45$ custa apenas dois passos extras ($49$), ao passo que avançar ligeiramente acima para $\eta = 0.49$ mais do que dobra a contagem de passos ($113$).

<!--en:33000aa0-->
Essa análise estende-se imediatamente a qualquer forma quadrática definida positiva $d$-dimensional $f(\mathbf{x}) = \frac{1}{2} \mathbf{x}^\top \mathbf{H} \mathbf{x}$ com hessiana simétrica $\mathbf{H} \succ \mathbf{0}$. Expandir $\mathbf{x} = \sum_{i=1}^d c_i \mathbf{v}_i$ na autobase ortonormal de $\mathbf{H}$ (em que $\mathbf{H}\mathbf{v}_i = \lambda_i \mathbf{v}_i$ e $0 < \lambda_{\min} = \lambda_1 \le \cdots \le \lambda_d = \lambda_{\max}$) desacopla o passo da descida de gradiente ao longo de cada autovetor:

<!--en:0f957214-->
A estabilidade exige $|1 - \eta\lambda_i| < 1$ para todo $i$, condição governada pelo maior autovalor:

<!--en:15c7183b-->
Sujeito a esse teto, o avanço ao longo do autovetor mais plano $\mathbf{v}_1$ depende apenas do **número de condicionamento**

<!--en:521a64a5-->
Reescalonar a função objetivo $f$ por uma constante $c > 0$ multiplica todos os autovalores por $c$ e divide a taxa de aprendizado estável por $c$, deixando a trajetória invariante; a razão adimensional $\kappa$ captura a dificuldade geométrica intrínseca da superfície. Igualar os fatores extremos de contração $1 - \eta\lambda_{\min} = -(1 - \eta\lambda_{\max})$ fornece a taxa de aprendizado constante ótima $\eta^\star = 2 / (\lambda_{\min} + \lambda_{\max})$ e o fator de contração por passo no pior caso $(\kappa - 1)/(\kappa + 1) \approx 1 - 2/\kappa$ (:numref:`subsec_mdl-quadratic-model`). Reduzir o erro por um fator $\epsilon$ requer, portanto,

<!--en:ee1ae004-->
passos. Em nosso vale ($\kappa = 4 / 0.2 = 20$, $\epsilon = 0.01$), essa fórmula prevê $10 \log 100 \approx 46$ passos, em excelente acordo com os $47$ passos observados acima. Como $t$ escala linearmente com $\kappa$, nenhuma taxa de aprendizado escalar supera o mau condicionamento; acelerar a convergência exige mudar a própria direção de atualização.

<!--en:7515d192-->
## Pontos Críticos, Pontos de Sela e Platôs

<!--en:47e4b056-->
Diferentemente de uma bacia quadrática convexa, a superfície de perda de uma rede neural é não convexa e possui muitos **pontos críticos** nos quais $\nabla f(\mathbf{x}) = \mathbf{0}$, além de **platôs** nos quais $\|\nabla f(\mathbf{x})\|$ é extremamente pequeno. Em qualquer ponto crítico de uma função duas vezes diferenciável $f: \mathbb{R}^d \to \mathbb{R}$, os autovalores da hessiana $\mathbf{H} = \nabla^2 f(\mathbf{x})$ classificam a geometria local:

<!--en:5c047447-->
* **Mínimo local:** todos os $d$ autovalores são estritamente positivos ($\mathbf{H} \succ \mathbf{0}$).

<!--en:10bfbbf9-->
* **Máximo local:** todos os $d$ autovalores são estritamente negativos ($\mathbf{H} \prec \mathbf{0}$).

<!--en:c852b5d9-->
* **Ponto de sela:** $\mathbf{H}$ possui autovalores tanto positivos quanto negativos, curvando-se para cima ao longo de alguns autovetores e para baixo ao longo de outros, como ilustrado por $f(x, y) = x^2 - y^2$ na origem (:numref:`fig_mdl-opt-saddle`).

<!--en:4f246c5d-->
* **Ponto crítico degenerado:** $\mathbf{H}$ possui autovalores nulos e nenhum par de autovalores de sinais opostos, de modo que derivadas de ordem superior determinam se o ponto é um extremo (como $x^4$) ou um ponto de inflexão (como $x^3$).

<!--en:7b36a4b4-->
![A superfície de sela $z=x^2-y^2$ tem um mínimo ao longo de $x$ e um máximo ao longo de $y$ (esquerda), como mostram as duas seções transversais passando pela origem (direita).](../img/mdl-opt-saddle.svg)

<!--en:a7df9d17-->
Em altas dimensões, pontos de sela superam em muito os mínimos locais. Para que um ponto crítico seja um mínimo local, cada um dos $d$ autovalores da hessiana deve ser positivo; sob uma heurística simples de sinais aleatórios, todos os $d$ autovalores são positivos com probabilidade $2^{-d}$ (e a teoria de matrizes aleatórias confirma que matrizes aleatórias simétricas têm autovalores divididos igualmente em torno de zero até que a perda de referência seja muito baixa; veja o Exercício :exref:`ex_optimization-intro-eigenvalues-symmetric-random-matrices`). Medições empíricas da hessiana em redes neurais confirmam que pontos críticos em perdas elevadas são esmagadoramente pontos de sela com muitos autovalores negativos, enquanto a fração de autovalores negativos cai para perto de zero apenas em valores baixos de perda :cite:`Dauphin.Pascanu.Gulcehre.ea.2014`.

<!--en:7a9b13c5-->
De forma crucial, **pontos de sela estritos** (pontos críticos com pelo menos um autovalor negativo $\lambda < 0$) não aprisionam a descida de gradiente. Ao longo de um autovetor com curvatura para baixo $-\mu < 0$, cada passo de gradiente amplifica o deslocamento por $(1 + \eta\mu) > 1$. A variedade estável das inicializações que convergem para uma sela estrita tem medida nula, de modo que a descida de gradiente a partir de uma inicialização aleatória escapa com probabilidade um :cite:`Lee.Simchowitz.Jordan.ea.2016`. Partindo a uma distância $\delta$ da crista, alcançar a distância $1$ ao longo da direção instável leva $\log(1/\delta)/\log(1 + \eta\mu) \approx \log(1/\delta)/(\eta\mu)$ passos — logarítmico em $\delta$, embora inversamente proporcional à curvatura negativa $\mu$. Além disso, o ruído do gradiente em minilotes expulsa ativamente as iteradas da crista mesmo quando $\delta = 0$ (Exercício :exref:`ex_optimization-intro-saddle-escape-time`).

<!--en:663c7e0f-->
![Minimizar $f(x)=\tanh x$ a partir de $x=4$ estagna em um platô de ativação em que $f'(4) \approx 0.0013$, apesar da ausência de qualquer ponto crítico.](../img/mdl-opt-tanh-flat.svg)

<!--en:88102d7b-->
Em contraste, **platôs** surgem sem nenhum ponto crítico quando derivadas de ativação saturam, como em $f(x) = \tanh(x)$ em $x = 4$ (:numref:`fig_mdl-opt-tanh-flat`), em que $f'(4) = 1 - \tanh^2(4) \approx 0.0013$ faz a descida de gradiente com $\eta = 1$ gastar $370$ passos rastejando de $x = 4$ até $x = 2$. Em redes profundas, tal desaparecimento de gradientes (:numref:`sec_numerical_stability`) é eliminado principalmente pelo projeto arquitetural: ativações não saturantes (:numref:`subsec_activation-functions`), camadas de normalização (:numref:`sec_batch_norm`) e conexões residuais (:numref:`sec_resnet`), restando o mau condicionamento como o desafio central para o otimizador.

<!--en:756fffb4-->
Embora a perda de uma rede neural seja globalmente não convexa (por exemplo, permutar as $d$ unidades ocultas de uma camada produz $d!$ vetores de parâmetros distintos de mesma perda cuja média colapsa em uma rede de uma única unidade com perda maior; Exercício :exref:`ex_optimization-intro-permutation-symmetric-minima`), sua geometria local em torno de qualquer iterada é governada pelo espectro da hessiana. Espectros empíricos de redes profundas exibem uma massa concentrada enorme de autovalores próximos de zero ao lado de alguns poucos autovalores positivos discrepantes grandes :cite:`Ghorbani.Krishnan.Xiao.2019`. O maior autovalor, chamado **nitidez** $\lambda_{\max}$, limita a taxa de aprendizado estável, enquanto a massa plana avança à taxa $\eta\lambda_i \ll 1$, reproduzindo em altas dimensões o gargalo do vale estreito.

<!--en:9c9f1231-->
## A Garantia de Descida e a Estabilidade dos Mínimos

<!--en:0e58b42f-->
Em uma função objetivo não quadrática, a curvatura varia de ponto para ponto. Por que a regra $2/\lambda_{\max}$ ainda governa a estabilidade do tamanho de passo?

<!--en:70f552e9-->
Por uma expansão de Taylor de primeira ordem $f(\mathbf{x} + \boldsymbol{\epsilon}) \approx f(\mathbf{x}) + \boldsymbol{\epsilon}^\top \nabla f(\mathbf{x})$ e pela desigualdade de Cauchy–Schwarz, o gradiente negativo $-\nabla f(\mathbf{x})$ é a direção local de descida mais íngreme. Para garantir que um passo finito $\mathbf{x} - \eta \nabla f(\mathbf{x})$ realmente reduza $f$, suponha que $f$ seja **$L$-suave**, isto é, que seu gradiente seja $L$-Lipschitz contínuo (em uma variável, $|f'(y) - f'(x)| \le L|y - x|$, ou $|f''(x)| \le L$). Integrar a diferença de inclinações ao longo de um passo $\epsilon$ limita $f$ superiormente por uma parábola tangente de curvatura $L$:

<!--en:c89c9e7f-->
Substituir o passo de gradiente $\epsilon = -\eta f'(x)$ (ou $\boldsymbol{\epsilon} = -\eta \nabla f(\mathbf{x})$ em $d$ dimensões, em que $\|\nabla^2 f(\mathbf{x})\|_2 \le L$; :numref:`subsec_mdl-gd-smoothness`) produz o **lema da descida**:

<!--en:19f11827-->
Sempre que $0 < \eta < 2/L$, todo passo de gradiente reduz estritamente $f$ em qualquer ponto não crítico, ocorrendo a maior queda garantida em um único passo $\|\nabla f(\mathbf{x})\|^2 / (2L)$ em $\eta = 1/L$.

<!--en:7e01987e-->
Inverta agora essa perspectiva: fixe a taxa de aprendizado $\eta$ sobre uma superfície de perda com múltiplos mínimos locais de diferentes curvaturas. Perto de qualquer mínimo local $x^\star$ com curvatura $\lambda = f''(x^\star) > 0$, um passo de gradiente multiplica um pequeno deslocamento $x - x^\star$ por $1 - \eta\lambda$. Consequentemente:

<!--en:71382c94-->
* Se $\lambda < 2/\eta$, então $|1 - \eta\lambda| < 1$ e o mínimo é **linearmente estável** (atraindo iteradas próximas).

<!--en:1720bba9-->
* Se $\lambda > 2/\eta$, então $1 - \eta\lambda < -1$ e o mínimo é **instável** (repelindo qualquer iterada que não caia exatamente sobre $x^\star$).

<!--en:c2b5109c-->
Assim, a taxa de aprendizado $\eta$ filtra mínimos locais pela sua **nitidez**, e não pela sua profundidade: a descida de gradiente só pode convergir para mínimos cuja nitidez satisfaça $\lambda_{\max} \le 2/\eta$. Podemos observar diretamente essa seleção em $f(x) = x\cos(0.15\pi x)$, que possui um mínimo mais profundo e nítido perto de $x = 7.27$ ($f'' \approx 1.81$) e um mínimo mais raso e plano perto de $x = -1.83$ ($f'' \approx 0.98$), conforme resumido na :numref:`tab_gd-minima-factors`.

<!--en:83c657aa-->
:Curvatura local $f''$ e multiplicador de deslocamento por passo $1 - \eta f''$ nos dois mínimos de $f(x) = x \cos(0.15\pi x)$.

<!--en:ead7e82f-->
| Mínimo | Curvatura $f''$ | Multiplicador em $\eta = 0.5$ | Multiplicador em $\eta = 2$ |

<!--en:3b521c87-->
| Profundo ($x = 7.27$) | $1.81$ | $0.09$ (estável) | $-2.62$ (instável) |

<!--en:2bedc04a-->
| Raso ($x = -1.83$) | $0.98$ | $0.51$ (estável) | $-0.96$ (estável) |

<!--en:e8267423-->
Definimos primeiro o executor 1D da descida de gradiente `gd` e a função para traçar trajetórias `show_trace`:

<!--en:23790a13-->
Em seguida, definimos $f(x) = x\cos(0.15\pi x)$ juntamente com sua primeira derivada `f_cos_grad` e sua segunda derivada `f_cos_hess`:

<!--en:daa4da53-->
Avaliar `f_cos_hess` nos dois mínimos locais e executar `gd` a partir de $x = 10$ em $\eta \in \{0.5, 2\}$ demonstra como o teto de estabilidade $2/\eta$ seleciona entre o mínimo profundo nítido e o mínimo raso plano:

<!--en:65595e50-->
Partindo de $x = 10$, a execução com $\eta = 0.5$ ($2/\eta = 4 > 1.81$) converge rapidamente para o mínimo profundo em $x = 7.269$. Em $\eta = 2$ ($2/\eta = 1 < 1.81$), o mínimo profundo é instável ($1 - \eta f'' = -2.62$), e a iterada acomoda-se, em vez disso, no mínimo mais plano perto de $x = -1.83$, em que $f'' = 0.98 < 2/\eta$.

<!--en:bcc1ee4c-->
## O Limiar de Estabilidade

<!--en:6f3a90a7-->
No treinamento de redes neurais, a relação entre a nitidez $\lambda_{\max}$ e o limite de estabilidade $2/\eta$ torna-se dinâmica. :citet:`Cohen.Kaur.Li.ea.2021` demonstraram que, sob descida de gradiente em lote completo, a nitidez da hessiana $\lambda_{\max}(\nabla^2 f(\mathbf{x}_t))$ cresce continuamente conforme a perda cai (**aguçamento progressivo**) até atingir o limiar de estabilidade $2/\eta$. Em vez de divergir, a nitidez passa então a oscilar perto de $2/\eta$ pelo restante do treinamento enquanto a perda continua a diminuir de forma não monotônica. Esse regime operacional é conhecido como **limiar de estabilidade**.

<!--en:98db8fe3-->
Podemos medir esse fenômeno diretamente em uma rede $\tanh$ de camada oculta única com 25 parâmetros ajustando $16$ pontos de $y = \sin(3x)$ em $[-2, 2]$. Como $d = 25$, podemos calcular a hessiana exata $25 \times 25$ e seu maior autovalor $\lambda_{\max}$ a cada $500$ passos ao longo de $10$ inicializações aleatórias para $\eta = 0.4$ ($2/\eta = 5$) e $\eta = 0.25$ ($2/\eta = 8$).

<!--en:0dbea375-->
Executar `gd_sharpness` a partir das dez inicializações compartilhadas `P0` em $\eta = 0.4$ ($2/\eta = 5$) e $\eta = 0.25$ ($2/\eta = 8$) tabula a nitidez inicial e a final, a perda final e a fração dos passos finais nos quais a perda subiu:

<!--en:476ad81c-->
Traçar a nitidez normalizada pelo limiar de estabilidade, $\lambda_{\max} / (2/\eta)$, ao longo de todos os $20{,}000$ passos mostra a nitidez subindo até o limiar de estabilidade em $1$ para ambas as taxas de aprendizado:

<!--en:3e5078ba-->
Partindo exatamente das mesmas inicializações, a nitidez normalizada $\lambda_{\max} / (2/\eta)$ sobe até $1$ e estabiliza ali: execuções com $\eta = 0.4$ param em nitidez $\lambda_{\max} \approx 5.0$, enquanto a maioria das execuções com $\eta = 0.25$ sobe até $\lambda_{\max} \approx 8.0$. Nem toda execução chega lá: em $\eta = 0.25$, algumas inicializações ajustam os dados antes de a nitidez atingir $8$, permanecem logo abaixo do limiar e descem praticamente sem passos de subida. Para as execuções situadas no limiar $2/\eta$, a perda tipicamente sobe em cerca de $50\%$ dos passos à medida que a iterada oscila ao longo do autovetor mais nítido ($1 - \eta\lambda_{\max} \approx -1$) enquanto continua a descer nas $24$ direções mais planas restantes. Sempre que $\lambda_{\max}$ ultrapassa momentaneamente $2/\eta$, a oscilação crescente ao longo do autovetor mais nítido acopla-se às derivadas de terceira ordem da perda para induzir uma deriva restauradora rumo a regiões mais planas, estabilizando $\lambda_{\max}$ em $2/\eta$ :cite:`Damian.Nichani.Lee.2023`. Essa autoestabilização também explica por que elevar gradualmente $\eta$ no início do treinamento (*aquecimento da taxa de aprendizado*, :numref:`sec_scheduler`) conduz a rede para uma região plana o suficiente para tolerar a taxa de aprendizado de pico :cite:`Kalra.Barkeshli.2024`.

<!--en:d08779fa-->
Esse experimento utilizou descida de gradiente em lote completo, ao passo que o restante do capítulo treina com momento, Adam e minilotes. O limiar de estabilidade persiste nos três casos, com um valor limite distinto em cada um. O momento da bola pesada com coeficiente $\beta$ (:numref:`sec_momentum`) eleva o limite de estabilidade de $\eta\lambda_{\max} < 2$ para $\eta\lambda_{\max} < 2(1 + \beta)$, e a nitidez acomoda-se correspondentemente em $2(1 + \beta)/\eta$ :cite:`Cohen.Kaur.Li.ea.2021`. O Adam (:numref:`sec_adam`) divide cada coordenada do passo por sua própria escala de gradiente, de modo que a grandeza que se acomoda é a nitidez da hessiana após esse mesmo reescalonamento, a *nitidez pré-condicionada*. Com o coeficiente usual de momento do Adam $\beta_1 = 0.9$, seu limiar fica em cerca de $38/\eta$ :cite:`Cohen.Ghorbani.Krishnan.ea.2022`. Com gradientes de minilote, a nitidez para de subir abaixo de $2/\eta$ e, quanto menor o lote, mais cedo ela para. Em todos os casos, uma taxa de aprendizado maior significa um teto menor sobre a nitidez, de sorte que o argumento do aquecimento transfere-se para os otimizadores que usaremos daqui em diante.

<!--en:e8d4eee5-->
## Método de Newton e Pré-condicionamento

<!--en:ec1d3e77-->
### Passos de Segunda Ordem e Método de Newton

<!--en:f517e9d9-->
Por que a descida de gradiente tem dificuldade no vale da :eqref:`eq_opt-intro-valley`? Em $(-5, -2)$, o gradiente negativo $(1, 8)$ aponta quase diretamente através da parede íngreme em vez de apontar para a origem $(0, 0)$. A coordenada íngreme $x_2$ exige $\eta = 1/4 = 0.25$ para alcançar o fundo do vale em um único passo, ao passo que a coordenada plana $x_1$ exige $\eta = 1/0.2 = 5$.

<!--en:1e595d30-->
O **método de Newton** fornece a cada direção o inverso de sua própria curvatura local minimizando a aproximação de Taylor de segunda ordem em torno de $\mathbf{x}$:

<!--en:d6c8fd3b-->
Igualar a zero o gradiente em relação a $\boldsymbol{\epsilon}$ resulta na atualização de Newton:

<!--en:cd95b0ad-->
Em qualquer forma quadrática definida positiva, a expansão de segunda ordem é exata e um único passo de Newton atinge o mínimo independentemente do número de condicionamento $\kappa$. Perto de um mínimo local regular de uma função suave geral, o método de Newton alcança *convergência quadrática*, dobrando o número de dígitos exatos a cada passo (:numref:`sec_mdl-curvature-methods`).

<!--en:3d9d55e9-->
Apesar dessa rápida convergência local, passos exatos de Newton são impraticáveis para redes neurais profundas por três motivos:

<!--en:938d161e-->
1. **Custo computacional:** mesmo empregando produtos hessiana–vetor (:numref:`subsec_mdl-hvp`) para evitar armazenar a hessiana $d \times d$ ($10^{18}$ elementos para $d = 10^9$), resolver iterativamente $\mathbf{H}\boldsymbol{\epsilon} = -\nabla f(\mathbf{x})$ requer dezenas de passagens de retropropagação por atualização de parâmetros.

<!--en:cde0ae3e-->
2. **Curvatura negativa:** como $\mathbf{H}$ atua simetricamente em todos os pontos críticos, autovalores negativos invertem a direção do passo e empurram as iteradas ladeira acima rumo a pontos de sela ou máximos locais, a menos que sejam modificados por amortecimento ou projeções no espectro absoluto (:numref:`subsec_mdl-why-not-newton`).

<!--en:328b7123-->
3. **Sensibilidade ao ruído de minilote:** inverter estimativas ruidosas de curvatura próximas de zero amplifica catastroficamente o ruído de amostragem.

<!--en:f2476681-->
### Pré-condicionamento Diagonal

<!--en:7ade00dd-->
Em vez de inverter a hessiana completa, otimizadores práticos do aprendizado profundo preservam o núcleo acessível dos métodos de segunda ordem: reescalonar cada coordenada (ou matriz de camada) por uma estimativa barata de sua curvatura. Em geral, qualquer atualização da forma $\mathbf{x} \leftarrow \mathbf{x} - \eta \mathbf{P}^{-1} \nabla f(\mathbf{x})$ chama-se **descida de gradiente pré-condicionada**, na qual o **pré-condicionador** $\mathbf{P}$ reduz o número de condicionamento efetivo de $\mathbf{P}^{-1/2}\mathbf{H}\mathbf{P}^{-1/2}$.

<!--en:024afb21-->
A escolha mais simples é o **pré-condicionador diagonal** $\mathbf{P} = \operatorname{diag}(\mathbf{H})$, que divide cada coordenada do gradiente por sua própria segunda derivada:

<!--en:cecab97c-->
No vale alinhado aos eixos em que $\operatorname{diag}(\mathbf{H}) = (0.2, 4)$, a :eqref:`eq_gd-diag-precond` contrai ambas as coordenadas pelo mesmo fator $1 - \eta$ a cada passo, reduzindo o número de condicionamento efetivo de $\kappa = 20$ para $1$. Em $\eta = 0.5$, ambas as coordenadas caem abaixo de $1\%$ de seus valores iniciais em apenas $7$ passos ($0.5^7 \approx 0.0078$) em vez de $47$:

<!--en:1cc82bdf-->
Em redes profundas, não recebemos $\operatorname{diag}(\mathbf{H})$ diretamente, nem as direções principais de curvatura estão alinhadas aos eixos coordenados (girar o vale em $45^\circ$ torna iguais os elementos diagonais de $\mathbf{H}$ e inutiliza o pré-condicionamento diagonal; Exercício :exref:`ex_gd-diagonal-preconditioning`). As seções seguintes tratam de ambas as limitações: o Adam (:numref:`sec_adam`) estima online as escalas por coordenada a partir dos gradientes ao quadrado, enquanto o momento (:numref:`sec_momentum`) e o Muon (:numref:`sec_muon`) aceleram o progresso ao longo de direções não alinhadas aos eixos. Antes, porém, examinamos o que acontece quando gradientes exatos são substituídos por estimativas ruidosas em minilotes (:numref:`sec_sgd`).

<!--en:30ac03ff-->
## Resumo

<!--en:ec32a070-->
Em uma forma quadrática definida positiva com autovalores da hessiana $\lambda_{\min} \le \cdots \le \lambda_{\max}$, a descida de gradiente é estável se e somente se $\eta < 2/\lambda_{\max}$, e atingir acurácia relativa $\epsilon$ no passo constante ótimo $\eta^\star = 2/(\lambda_{\min} + \lambda_{\max})$ exige $t \approx (\kappa/2)\log(1/\epsilon)$ passos, em que $\kappa = \lambda_{\max}/\lambda_{\min}$ é o número de condicionamento. Em paisagens não convexas de alta dimensão, pontos críticos em perdas elevadas são predominantemente pontos de sela estritos dos quais a descida de gradiente escapa ao longo de autovetores de curvatura negativa, enquanto platôs de ativação são amplamente evitados por ativações modernas, camadas de normalização e conexões residuais. Para qualquer função objetivo $L$-suave, o lema da descida garante redução monotônica sempre que $0 < \eta < 2/L$; inversamente, uma taxa de aprendizado fixa $\eta$ desestabiliza qualquer mínimo mais nítido que $2/\eta$, e o treinamento de redes neurais em lote completo aguça progressivamente a superfície até que $\lambda_{\max}$ oscile perto desse *limiar de estabilidade* $2/\eta$. Reescalonar o gradiente por um pré-condicionador de curvatura reduz o número de condicionamento efetivo, e o pré-condicionamento diagonal elimina o mau condicionamento alinhado aos eixos em memória $O(d)$, motivando os métodos adaptativos por coordenada da :numref:`sec_adam`.

<!--en:2294243a-->
## Exercícios

<!--en:66808e51-->
1. [code] **Tempo de escape de uma sela.** Considere a superfície de sela $f(x, y) = x^2 - \mu y^2$ com $\mu > 0$ (curvatura descendente $2\mu$) e inicie a descida de gradiente com taxa de aprendizado $\eta$ em $(1, \delta)$.
    1. Mostre que o número de passos até $|y| \geq 1$ é aproximadamente $\log(1/\delta)/(2\eta\mu)$ para $\eta\mu$ pequeno. Verifique numericamente essa estimativa para $\mu \in \{1, 0.01\}$ em $\delta = 10^{-2}$ e $\eta = 0.1$, e compare-a com os passos necessários para encolher uma coordenada de curvatura positiva $2\mu$ pelo fator $\delta$.
    1. Defina $\mu = 1$ e $\delta = 0$, adicione ruído gaussiano de média zero e desvio padrão $\sigma \in \{10^{-3}, 10^{-1}\}$ a cada avaliação do gradiente e meça o tempo de escape. Concilie seus resultados com o resultado da variedade estável de medida nula da :numref:`subsec_opt-intro-saddles`.
   :exlabel:`ex_optimization-intro-saddle-escape-time`

<!--en:c64c26be-->
1. [code] **Taxa de aprendizado e nitidez.** Uma rede linear escalar de duas camadas prevê $ab$ na entrada $1$ com perda quadrática $\ell(a, b) = \frac{1}{2}(ab - 1)^2$, de modo que todo ponto sobre a hipérbole $ab = 1$ é um minimizador global.
    1. Mostre que a hessiana em um minimizador $(a, b)$ sobre $ab = 1$ tem maior autovalor $\lambda_{\max} = a^2 + b^2$. Quais minimizadores são os mais planos?
    1. Execute $200$ passos de descida de gradiente a partir de $(a, b) = (4, 0.1)$ em $\eta \in \{0.05, 0.1, 0.15, 0.2\}$ e compare a nitidez final $\lambda_{\max}$ contra o limiar de estabilidade $2/\eta$.
   :exlabel:`ex_optimization-intro-learning-rate-sharpness`

<!--en:c83dc797-->
1. **Mínimos simétricos por permutação e não convexidade.** ● Seja $\boldsymbol{\theta}^\star$ um mínimo local de um MLP com uma única camada oculta de $d \ge 2$ unidades ocultas no qual nenhum par de unidades ocultas compartilha pesos de entrada idênticos.
    1. Mostre que permutar as unidades ocultas produz $d!$ vetores de parâmetros distintos de mesma perda e demonstre que, se a perda fosse convexa, sua média também seria um minimizador global equivalente a uma rede com uma única unidade oculta.
    1. Para uma ativação $\tanh$, identifique a simetria de inversão de sinal de cada unidade oculta e indique o número resultante de mínimos equivalentes.
   :exlabel:`ex_optimization-intro-permutation-symmetric-minima`

<!--en:6a1d80b4-->
1. **Autovalores de matrizes aleatórias simétricas.** ● Seja $\mathbf{M}$ uma matriz aleatória simétrica $k \times k$ com elementos independentes $M_{ij} = M_{ji}$ ($i \le j$) sorteados de distribuições simétricas $p_{ij}(x) = p_{ij}(-x)$ :cite:`Wigner.1958`.
    1. Demonstre que um autovalor $\lambda$ de $\mathbf{M}$ escolhido uniformemente satisfaz $P(\lambda > 0) = P(\lambda < 0)$ e use a lei do semicírculo de Wigner em $[-2\sigma, 2\sigma]$ para indicar a fração limite de autovalores negativos em uma única realização grande de $\mathbf{M}/\sqrt{k}$.
    1. Para $k = 2$ com $M_{ii} \sim \mathcal{N}(0, 1)$ e $M_{12} \sim \mathcal{N}(0, 1/2)$, calcule a probabilidade exata de ambos os autovalores serem positivos e compare-a com a estimativa de cara ou coroa independente $2^{-2}$.
   :exlabel:`ex_optimization-intro-eigenvalues-symmetric-random-matrices`

<!--en:aa3677ed-->
1. **A garantia de descida ao longo de muitos passos.** Seja $f$ uma função $L$-suave limitada inferiormente por $f^\star$, e execute a descida de gradiente com $\eta = 1/L$ a partir de $\mathbf{x}_0$.
    1. Some a :eqref:`gd-guarantee` ao longo de $T$ passos para mostrar que $\min_{0 \le t < T} \|\nabla f(\mathbf{x}_t)\|^2 \le 2L\,(f(\mathbf{x}_0) - f^\star)/T$. Essa cota exige convexidade?
    1. No vale a partir de $(-5, -2)$ para $T = 100$, compare essa cota superior com a norma quadrática do gradiente efetivamente alcançada pela iterada.
   :exlabel:`ex_gd-guarantee-long-run`

<!--en:12e58a20-->
1. [code] **Mínimos ao alcance e operação abaixo do limiar.**
    1. Localize os quatro mínimos locais de $f(x) = x\cos(0.15\pi x)$ em $(-20, 30)$, calcule $f''$ e o limiar de estabilidade $2/f''$ em cada um e teste a descida de gradiente inicializada a $0.01$ de distância de cada mínimo em $0.9\times$ e $1.1\times$ o respectivo limiar.
       :exlabel:`ex_gd-minima-within-reach`
    1. Na rede de 25 parâmetros da :numref:`subsec_gd-edge-of-stability`, preveja a nitidez final de `gd_sharpness(0.5, P0)` antes de executá-la; em seguida, teste $\eta = 0.1$ por $50{,}000$ passos ($2/\eta = 20$) e explique por que execuções que ajustam os dados antes de atingir $2/\eta$ permanecem monotônicas (`rising = 0%`).
       :exlabel:`ex_gd-below-the-edge`

<!--en:aca2846c-->
1. [code] **Pré-condicionamento diagonal sob rotação e ordem de convergência de Newton.** ●
    1. Gire o vale pelo ângulo $\theta$ via $\mathbf{H}_\theta = \mathbf{R}_\theta \operatorname{diag}(0.2, 4)\mathbf{R}_\theta^\top$. Calcule o número de condicionamento da hessiana pré-condicionada diagonalmente $\mathbf{D}^{-1/2}\mathbf{H}_\theta\mathbf{D}^{-1/2}$ (em que $\mathbf{D} = \operatorname{diag}(\mathbf{H}_\theta)$) em função de $\theta$, e verifique numericamente em $\theta = 45^\circ$ que o pré-condicionamento diagonal reduz-se a uma mudança escalar na taxa de aprendizado com $\kappa = 20$.
       :exlabel:`ex_gd-diagonal-preconditioning`
    1. Execute o método de Newton 1D $x_{t+1} = x_t - f'(x_t)/f''(x_t)$ em $f(x) = \cosh(0.5x)$ a partir de $x_0 = 10$, estime a ordem local de convergência $p$ em $|x_{t+1}| \approx C|x_t|^p$ perto de $0$ e deduza $p = 3$ a partir da expansão de Taylor de $x - 2\tanh(0.5x)$.
       :exlabel:`ex_gd-newton-order`

<!--en:29170301-->
[Discussões](https://d2l.discourse.group/t/351)

<!--en:4001df12-->
Paisagens e Descida de Gradiente<br>**vales mal condicionados · número de condicionamento κ · selas e platôs · lema da descida · limiar de estabilidade · pré-condicionamento**

<!--en:95a80165-->
::: {.slide title="Por Que a Descida de Gradiente Rasteja ou Diverge Subitamente"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:b528e02e-->
- **Minimização do risco empírico:** atualizar $\mathbf{x} \leftarrow \mathbf{x} - \eta \nabla f(\mathbf{x})$ em altas dimensões ($d \gg 10^6$) é governado não por mínimos locais ruins, mas por três propriedades geométricas:

<!--en:173f3909-->
- **1. Mau condicionamento ($\kappa = \lambda_{\max}/\lambda_{\min} \gg 1$):** grandes razões de curvatura limitam o passo estável a $\eta < 2/\lambda_{\max}$ e subalimentam as direções planas.

<!--en:47e0f47f-->
- **2. Selas de alta dimensão e aguçamento progressivo:** pontos críticos em perdas elevadas são esmagadoramente selas, e a nitidez $\lambda_{\max}(\nabla^2 f(\mathbf{x}_t))$ sobe dinamicamente até estabilizar em $2/\eta$.

<!--en:79117233-->
::: {.slide title="O Vale Quadrático: Curvaturas 0.2 e 4.0"}

<!--en:805524a0-->
[O Modelo Quadrático]{.kicker}

<!--en:0c66987e-->
Considere o vale alinhado aos eixos $f(\mathbf{x}) = 0.1x_1^2 + 2x_2^2$ com gradiente $\nabla f(\mathbf{x}) = (0.2x_1, 4x_2)$ e curvaturas $\lambda_1 = 0.2, \lambda_2 = 4.0$:

<!--en:91bab1ba-->
- **Atualizações multiplicativas desacopladas:**
  $$x_i \leftarrow (1 - \lambda_i \eta)\, x_i$$

<!--en:35a21bd3-->
- **Teto de estabilidade ($x_2$, $\lambda_2 = 4$):** contrair $|1 - 4\eta| < 1$ exige **$\eta < 0.5$**.

<!--en:ce115c2a-->
- **Ritmo de convergência ($x_1$, $\lambda_1 = 0.2$):** para qualquer $\eta < 0.5$ estável, o multiplicador plano satisfaz $1 - 0.2\eta > 0.9$, removendo $<10\%$ do erro em $x_1$ por passo.

<!--en:bec8f0c0-->
::: {.slide title="Dinâmica em η = 0.45: Oscilação Íngreme vs. Avanço Lento"}

<!--en:06892055-->
[Trajetória no Vale]{.kicker}

<!--en:3558836f-->
- Em $\eta = 0.45$ (logo abaixo do teto de estabilidade $2/\lambda_2 = 0.5$), as duas coordenadas evoluem em ritmos radicalmente diferentes a partir de $(-5, -2)$:
  - **Parede íngreme ($x_2$):** o multiplicador $1 - 4(0.45) = -0.80$ inverte o sinal a cada passo, ultrapassando o fundo do vale enquanto encolhe $20\%$ por passo.
  - **Fundo plano ($x_1$):** o multiplicador $1 - 0.2(0.45) = 0.91$ avança monotonicamente sem inversão de sinal; após $30$ passos, $x_1 \approx -5 \times 0.91^{30} \approx -0.30$.

<!--en:231a1261-->
- O gradiente negativo $(1, 8)$ em $(-5, -2)$ aponta quase diretamente através da parede íngreme, e não para a origem.

<!--en:cddce95a-->
::: {.slide title="Equilibrando Ambos os Eixos: Tamanho de Passo Ótimo η* = 0.476"}

<!--en:9a07be39-->
[Varredura do Tamanho de Passo]{.kicker}

<!--en:e9e5fc20-->
- A convergência requer que *ambas* as coordenadas encolham para menos de $1\%$ de sua distância inicial:
  $$1 - \lambda_1 \eta^\star = -(1 - \lambda_2 \eta^\star)$$

<!--en:9dcbfe02-->
- Resolver a equação fornece $\eta^\star = \frac{2}{\lambda_1 + \lambda_2} = \frac{2}{4.2} \approx 0.476$, em que ambos os multiplicadores têm magnitude $0.905$ e atingem $1\%$ em **$47$ passos**.

<!--en:520e0613-->
- **Precipício abrupto acima de $\eta^\star$:** cair ligeiramente para $\eta = 0.45$ custa apenas $2$ passos extras ($49$), ao passo que subir ligeiramente para $\eta = 0.49$ mais do que dobra a contagem de passos ($113$ passos).

<!--en:9c5f5f8e-->
::: {.slide title="Formas Quadráticas Gerais e o Número de Condicionamento κ"}

<!--en:369fb24d-->
[Análise na Autobase]{.kicker}

<!--en:018a23dd-->
- **Automodos desacoplados:** para $f(\mathbf{x}) = \frac{1}{2}\mathbf{x}^\top \mathbf{H}\mathbf{x}$ com autovalores $0 < \lambda_{\min} \le \cdots \le \lambda_{\max}$, cada autovetor $\mathbf{v}_i$ contrai independentemente por $(1 - \eta\lambda_i)^t$.

<!--en:64bd6682-->
- **Teto global de estabilidade:** contrair todos os modos exige $|1 - \eta\lambda_i| < 1$, limitado pelo modo mais nítido: **$\eta < 2/\lambda_{\max}$**.

<!--en:b546660e-->
- **Número de condicionamento $\kappa = \lambda_{\max}/\lambda_{\min}$:** em $\eta^\star = \frac{2}{\lambda_{\min} + \lambda_{\max}}$, a contração de pior caso vale $\frac{\kappa - 1}{\kappa + 1} \approx 1 - \frac{2}{\kappa}$, exigindo **$t \approx \frac{\kappa}{2}\ln\frac{1}{\epsilon}$** passos.

<!--en:3ba3d9ca-->
::: {.slide title="Pontos Críticos: Por Que Pontos de Sela Dominam em Alta Dimensão d"}

<!--en:a864f85b-->
[Geometria Não Convexa]{.kicker}

<!--en:de5f0258-->
Em qualquer ponto crítico ($\nabla f(\mathbf{x}) = \mathbf{0}$), os autovalores da hessiana $\mathbf{H} = \nabla^2 f(\mathbf{x})$ classificam a geometria local:

<!--en:7cd7cdfc-->
- **Mínimo local ($\mathbf{H} \succ \mathbf{0}$):** todos os $d$ autovalores estritamente positivos.

<!--en:bbb81a1a-->
- **Máximo local ($\mathbf{H} \prec \mathbf{0}$):** todos os $d$ autovalores estritamente negativos.

<!--en:99b4182e-->
- **Ponto de sela:** autovalores tanto positivos quanto negativos (por exemplo, $z = x^2 - y^2$).

<!--en:694c6396-->
- **Raridade combinatória de mínimos de alta perda:** se os sinais dos autovalores em perda elevada comportam-se de forma aproximadamente simétrica em torno de zero, todos os $d$ autovalores são positivos com probabilidade $\sim 2^{-d}$; logo, pontos críticos de alta perda são esmagadoramente **pontos de sela**.

<!--en:7d69cbdc-->
::: {.slide title="Por Que Pontos de Sela Estritos Não Aprisionam a Descida de Gradiente"}

<!--en:2254ea91-->
[Escapando de Selas]{.kicker}

<!--en:51809a55-->
- **Repulsão exponencial nos modos instáveis:** em uma sela estrita com autovalor negativo $\lambda = -\mu < 0$, cada passo de gradiente amplifica qualquer deslocamento $c_t$:
  $$c_{t+1} = (1 + \eta\mu)\, c_t$$

<!--en:f614500b-->
- **Variedade estável de medida nula:** inicializações aleatórias têm projeção instável não nula com probabilidade $1$ (Lee et al., 2016).

<!--en:70cc3e66-->
- **Tempo logarítmico de escape:** escapar de um desvio inicial $\delta > 0$ até a distância $1$ leva apenas $t \approx \frac{\ln(1/\delta)}{\eta\mu}$ passos — e o ruído de minilote expulsa as iteradas da crista mesmo se $\delta = 0$.

<!--en:600960cb-->
::: {.slide title="Platôs de Ativação vs. Espectros da Hessiana com Massa e Discrepantes"}

<!--en:74fc93cd-->
[Platôs e Espectros Neurais]{.kicker}

<!--en:53449900-->
- **Platôs de ativação:** sem nenhum ponto crítico, não linearidades saturantes criam vastas regiões planas — em $f(x) = \tanh(x)$ para $x = 4$, temos $f'(4) = 1 - \tanh^2(4) \approx 0.0013$, de modo que a descida de gradiente em $\eta = 1$ leva $370$ passos só para avançar de $x = 4$ até $x = 2$.

<!--en:a5a6c253-->
- **Mitigação arquitetural:** redes modernas eliminam platôs de saturação via ativações ReLU/GELU, LayerNorm/BatchNorm e conexões residuais.

<!--en:b5f2df5e-->
- **Espectro empírico da hessiana:** o que resta é severo **mau condicionamento**: uma grande massa de autovalores próximos de zero ao lado de alguns autovalores discrepantes positivos elevados cujo máximo (**nitidez** $\lambda_{\max}$) impõe $\eta < 2/\lambda_{\max}$.

<!--en:2567003f-->
::: {.slide title="L-Suavidade e o Lema da Descida"}

<!--en:93d69e5c-->
[Garantias Não Quadráticas]{.kicker}

<!--en:b83f2c8f-->
- **Cota superior quadrática ($L$-suavidade):** se $\|\nabla^2 f(\mathbf{x})\|_2 \le L$ em todo o domínio, então $f(\mathbf{x}+\boldsymbol{\epsilon}) \le f(\mathbf{x}) + \boldsymbol{\epsilon}^\top\nabla f(\mathbf{x}) + \frac{L}{2}\|\boldsymbol{\epsilon}\|^2$.

<!--en:47ef1e19-->
- **O lema da descida ($\boldsymbol{\epsilon} = -\eta\nabla f(\mathbf{x})$):**
  $$f(\mathbf{x} - \eta\nabla f(\mathbf{x})) \le f(\mathbf{x}) - \eta\Big(1 - \frac{\eta L}{2}\Big)\|\nabla f(\mathbf{x})\|^2$$

<!--en:f6b484df-->
- **Redução garantida:** todo $0 < \eta < 2/L$ reduz estritamente $f$, com a maior queda garantida em um único passo $\frac{\|\nabla f\|^2}{2L}$ ocorrendo em $\eta = 1/L$.

<!--en:086e89cd-->
::: {.slide title="Como a Taxa de Aprendizado Seleciona Mínimos pela Nitidez"}

<!--en:787edb90-->
[Estabilidade Linear de Mínimos]{.kicker}

<!--en:7cc06f81-->
- **Filtro de curvatura:** perto de um mínimo $x^\star$ de curvatura $\lambda = f''(x^\star) > 0$, um passo multiplica o deslocamento $x - x^\star$ por $1 - \eta\lambda$:
  - **Estável ($\lambda < 2/\eta$):** $|1 - \eta\lambda| < 1$ atrai as iteradas para $x^\star$.
  - **Instável ($\lambda > 2/\eta$):** $1 - \eta\lambda < -1$ ejeta as iteradas para fora da bacia.

<!--en:b20f8be8-->
- **Em $f(x) = x\cos(0.15\pi x)$:** com $\eta = 0.5$ ($2/\eta = 4$), tanto o mínimo profundo nítido ($f'' = 1.81$) quanto o mínimo raso plano ($f'' = 0.98$) são estáveis; elevar $\eta = 2.0$ ($2/\eta = 1$) desestabiliza o mínimo profundo ($-2.62$) e força a convergência para o plano.

<!--en:5230d79b-->
::: {.slide title="Seleção por Nitidez em Ação: η = 0.5 vs. η = 2.0"}

<!--en:acde40e1-->
[Demonstração Empírica]{.kicker}

<!--en:d7a6b308-->
- Partindo de $x_0 = 10$ em $f(x) = x\cos(0.15\pi x)$:
  - **$\eta = 0.5$ ($2/\eta = 4 > 1.81$):** converge rapidamente para o mínimo profundo e mais nítido em $x = 7.269$.
  - **$\eta = 2.0$ ($2/\eta = 1 < 1.81$):** o mínimo profundo é instável ($1 - \eta f'' = -2.62$), de modo que a iterada é catapultada para fora da bacia profunda e acomoda-se no mínimo mais raso e plano perto de $x = -1.83$ ($f'' = 0.98 < 1$).

<!--en:998dde88-->
- **Princípio-chave:** a taxa de aprendizado $\eta$ filtra soluções pela sua **curvatura ($\lambda_{\max} \le 2/\eta$)**, e não pela profundidade da perda.

<!--en:a8e66899-->
::: {.slide title="Aguçamento Progressivo e o Limiar de Estabilidade"}

<!--en:da8a976d-->
[Dinâmica em Redes Neurais]{.kicker}

<!--en:f98549cb-->
- Em redes neurais treinadas com descida de gradiente em lote completo, a nitidez da hessiana $\lambda_{\max}(\nabla^2 f(\mathbf{x}_t))$ não é estática — ela **cresce continuamente** conforme a perda cai (**aguçamento progressivo**, Cohen et al., 2021).

<!--en:e5230551-->
- Em um MLP $\tanh$ de 25 parâmetros ajustando $y = \sin(3x)$, calculamos a hessiana exata $25 \times 25$ a cada $500$ passos ao longo de $10$ inicializações aleatórias:
  - A nitidez normalizada $\frac{\lambda_{\max}}{2/\eta}$ sobe até atingir **$1.0$** ($\lambda_{\max} \approx 2/\eta$) e estabiliza nesse patamar pelo restante do treinamento.

<!--en:2c875903-->
::: {.slide title="No Limiar de Estabilidade: Descida Não Monotônica" layout="tall-output"}

<!--en:b892d649-->
[Autoestabilização em 2/η]{.kicker}

<!--en:621b785e-->
- **Todas as $10$ inicializações aleatórias:** execuções com $\eta = 0.4$ param em nitidez $\lambda_{\max} \approx 5.0 = 2/0.4$; a maioria das execuções com $\eta = 0.25$ sobe mais alto, até $\lambda_{\max} \approx 8.0 = 2/0.25$ (algumas ajustam os dados antes e permanecem logo abaixo, subindo em $\approx 0\%$ dos passos).

<!--en:61634499-->
- **Por que a execução não diverge?** Assim que $\lambda_{\max}$ excede momentaneamente $2/\eta$, a oscilação crescente ao longo do autovetor mais nítido ($1 - \eta\lambda_{\max} \approx -1$, fazendo a perda subir em $\sim 50\%$ dos passos) acopla-se às derivadas terceiras da perda para empurrar a iterada rumo a regiões mais planas (Damian et al., 2023).

<!--en:f1709aa0-->
::: {.slide title="Método de Newton e Por Que a Inversão Exata da Hessiana Falha"}

<!--en:f20fdef3-->
[Otimização de Segunda Ordem]{.kicker}

<!--en:2102cae4-->
- **Passo de Newton ($\mathbf{x} \leftarrow \mathbf{x} - \mathbf{H}^{-1}\nabla f(\mathbf{x})$):** reescalona cada autodireção por $1/\lambda_i$, colapsando $\kappa \to 1$ e resolvendo qualquer forma quadrática definida positiva em $1$ passo.

<!--en:e2201d53-->
- **Por que passos exatos de Newton falham no aprendizado profundo:**
  1. **Armazenamento $O(d^2)$ e inversão $O(d^3)$:** $\mathbf{H}$ tem $10^{18}$ elementos para $d = 10^9$.
  2. **Atração por selas:** autovalores negativos $\lambda_i < 0$ invertem o sinal do passo e conduzem as iteradas *ladeira acima* rumo a selas ou máximos.
  3. **Amplificação de ruído:** inverter estimativas ruidosas de curvatura próximas de zero faz explodir a variância de minilote.

<!--en:6c1d068c-->
::: {.slide title="Pré-condicionamento Diagonal: Reescalonando Cada Coordenada"}

<!--en:5e0396e7-->
[Escalonamento Acessível de Curvatura]{.kicker}

<!--en:bf70c3dc-->
- A **descida de gradiente pré-condicionada** $\mathbf{x} \leftarrow \mathbf{x} - \eta\mathbf{P}^{-1}\nabla f(\mathbf{x})$ substitui $\mathbf{H}$ por uma aproximação barata $O(d)$ dada por $\mathbf{P}$ que reduz o número de condicionamento efetivo de $\mathbf{P}^{-1/2}\mathbf{H}\mathbf{P}^{-1/2}$.

<!--en:1312c5d0-->
- **Pré-condicionamento diagonal ($\mathbf{P} = \operatorname{diag}(\mathbf{H})$):**
  $$x_i \leftarrow x_i - \eta\,\frac{\partial_i f(\mathbf{x})}{H_{ii}}$$

<!--en:8248b32e-->
- Em nosso vale alinhado aos eixos ($\operatorname{diag}(\mathbf{H}) = (0.2, 4)$), ambas as coordenadas contraem por $1 - \eta$, colapsando $\kappa = 20 \to 1$ e atingindo $1\%$ de erro em **$7$ passos** com $\eta = 0.5$ ($0.5^7 \approx 0.0078$) em vez de $47$.

<!--en:e97a3476-->
::: {.slide title="Teste de Conceitos: Condicionamento, Estabilidade e Nitidez"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:14696181-->
Calcule a resposta numérica exata para cada cenário:

<!--en:e48c33c7-->
1. **Número de condicionamento e contagem de passos:** uma função objetivo quadrática tem autovalores variando de $\lambda_{\min} = 0.05$ a $\lambda_{\max} = 10$. Qual é a máxima taxa de aprendizado estável $\eta_{\max}$, o número de condicionamento $\kappa$ e o número aproximado de passos $t \approx \frac{\kappa}{2}\ln(1/\epsilon)$ para atingir erro $\epsilon = e^{-4} \approx 1.8\%$ em $\eta^\star$?

<!--en:f64231bc-->
2. **Previsão do limiar de estabilidade:** na rede $\tanh$ de 25 parâmetros, se executarmos a descida de gradiente em lote completo com $\eta = 0.5$, em qual nitidez da hessiana $\lambda_{\max}$ o aguçamento progressivo se estabilizará?

<!--en:351a2bed-->
3. **Armadilha do vale rotacionado:** se girarmos $f(\mathbf{x}) = 0.1x_1^2 + 2x_2^2$ em $45^\circ$, quais serão os elementos diagonais $H_{11}, H_{22}$ da hessiana rotacionada, e qual será o número de condicionamento após o pré-condicionamento diagonal?

<!--en:557b98b6-->
**Respostas:**

<!--en:babefb6b-->
1. **$\eta_{\max} = 2/\lambda_{\max} = 0.2$**; **$\kappa = 10 / 0.05 = 200$**; e **$t \approx \frac{200}{2} \times 4 = 400$ passos**.

<!--en:03562ec1-->
2. A nitidez estabiliza no teto de estabilidade **$\lambda_{\max} \approx 2/\eta = 2/0.5 = 4.0$**.

<!--en:a57d0640-->
3. Em $45^\circ$, $H_{11} = H_{22} = \frac{0.2 + 4.0}{2} = 2.1$ são idênticos. Dividir por $\operatorname{diag}(\mathbf{H})$ apenas reescalona $\eta$ por $1/2.1$, deixando **$\kappa = 20$ inalterado**, o que motiva o momento (§{sec_momentum}) e o pré-condicionamento matricial completo (§{sec_muon}).

<!--en:780920cf-->
::: {.slide title="Resumo: Paisagens, Condicionamento e Descida de Gradiente"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:75261ab7-->
| Conceito / fenômeno | Fórmula matemática | Comportamento de escala e estabilidade | Implicação prática |

<!--en:ace98ed6-->
| **Teto de estabilidade quadrático** | $\eta < \frac{2}{\lambda_{\max}}$ | O autovetor mais íngreme inverte o sinal e diverge se $\eta\lambda_{\max} \ge 2$ | O maior autovalor discrepante da hessiana limita a taxa global |

<!--en:74069387-->
| **Número de condicionamento $\kappa$** | $\kappa = \frac{\lambda_{\max}}{\lambda_{\min}} \ge 1$ | Passos até a acurácia $\epsilon$ escalam como $t \approx \frac{\kappa}{2}\log\frac{1}{\epsilon}$ em $\eta^\star = \frac{2}{\lambda_{\min}+\lambda_{\max}}$ | Nenhuma taxa $\eta$ escalar acelera vales mal condicionados ($\kappa \gg 1$) |

<!--en:e241f550-->
| **Escape de sela estrita** | $c_{t+1} = (1 + \eta\mu)c_t$ ($\lambda = -\mu < 0$) | Escapa em $O(\frac{1}{\eta\mu}\log\frac{1}{\delta})$ passos a partir de início aleatório | Selas de alta dimensão não aprisionam a descida de gradiente |

<!--en:7fa69be4-->
| **Lema da descida $L$-suave** | $\Delta f \le -\eta(1 - \frac{\eta L}{2})\|\nabla f\|^2$ | Queda estrita para $0 < \eta < 2/L$; passo ótimo garantido $\eta = 1/L$ | Limita o avanço em um passo quando $\|\nabla^2 f(\mathbf{x})\|_2 \le L$ |

<!--en:8fdf881b-->
| **Limiar de estabilidade** | $\lambda_{\max}(\nabla^2 f(\mathbf{x}_t)) \to \frac{2}{\eta}$ | O aguçamento progressivo para em $2/\eta$ com passos não monotônicos | Maior $\eta$ seleciona bacias mais planas; aquecimento guia a regiões planas |

<!--en:4e0e3516-->
| **Pré-condicionamento diagonal** | $\mathbf{x} \leftarrow \mathbf{x} - \eta\,\operatorname{diag}(\mathbf{H})^{-1}\nabla f(\mathbf{x})$ | Colapsa $\kappa \to 1$ alinhado aos eixos em memória $O(d)$ ($47 \to 7$ passos) | Motiva o escalonamento online por coordenada em AdaGrad, RMSProp e Adam |
