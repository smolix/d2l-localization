<!--en:5b1cad36-->
# Geração em Poucos Passos

<!--en:1c229abd-->
Um modelo de difusão sorteia uma amostra chamando sua rede repetidas vezes. Os amostradores da :numref:`sec_diffusion-samplers` reduziram as mil chamadas da cadeia ancestral para cerca de cinquenta, e os modelos latentes da :numref:`sec_diffusion-latent` tornaram cada chamada mais barata, mas cinquenta continuam sendo cinquenta, enquanto o gerador de uma GAN (:numref:`chap_gans`) precisava de apenas uma. Por que não dar um único passo longo? Isso falha, e não por falta de uma boa rede: mesmo com o campo de velocidade exato, um passo de Euler da EDO de fluxo de probabilidade envia todo ponto inicial para a média dos dados (:numref:`sec_diffusion-integration`). Para uma mistura de três manchas, esse ponto cai entre as manchas, onde não há dados.

<!--en:850f78ed-->
Uma velocidade informa ao amostrador para que lado se mover; um passo único precisa saber onde vai terminar. Por isso, deixamos a rede aprender a solução da EDO em vez de seu lado direito — um mapeamento de um ponto em um instante até a posição de sua trajetória em um instante anterior. :citet:`Song.Dhariwal.Chen.ea.2023` aprenderam o salto até os dados destilando um modelo de difusão treinado, o *professor*, em uma nova rede, o *estudante*, e chamaram o estudante de *modelo de consistência*. :citet:`Geng.Deng.Bai.ea.2025` aprenderam saltos sobre qualquer intervalo apenas a partir dos dados e chamaram o método de *MeanFlow*. O treinamento continua sendo uma regressão com uma única rede, e o mesmo ruído produz sempre a mesma amostra, de modo que um estudante pode ser comparado com seu professor imagem por imagem. A :numref:`sec_gan_beyond` treinou geradores de um passo contra um crítico; retornaremos a essa via ao final. Primeiro veremos o que um e poucos passos de Euler erram; depois deduzimos uma única perda para ambos os métodos e treinamos estudantes no exemplo recorrente e no Fashion-MNIST.

<!--en:521b2d3b-->
## Passos Longos de Euler

<!--en:a9700a6f-->
Em um campo exato, um passo longo de Euler comete um único erro: ele segue a tangente enquanto a trajetória faz curva. Em $t = 1$, esse erro é o maior possível: de qualquer ponto inicial, a velocidade aponta para a média dos dados, e um passo de comprimento um aterrissa ali (:numref:`sec_diffusion-integration`). Passos posteriores partem de pontos que já começaram a se comprometer com uma moda e miram melhor, mas cada um ainda corta caminho através da curva.

<!--en:4d26998e-->
### Passos de Euler no Campo Exato

<!--en:54548251-->
A :numref:`sec_diffusion-integration` mostrou um, dez e cem passos; o que dois e quatro passos deixam escapar? `mix.velocity` avalia o campo exato da mistura, `d2l.make_pred` o transforma no preditor que `d2l.ode_sample` integra, e executamos o método de Euler com 1, 2, 4 e 10 passos a partir dos mesmos 20 000 pontos iniciais gaussianos. As linhas de dois e quatro passos formam o baseline que os estudantes desta seção precisam superar.

<!--en:1fe83372-->
Um passo coloca todas as amostras sobre a média $(-0.5, -0.7)$, que `summary` contabiliza como desgarrada e atribui à moda mais próxima, a mais pesada: daí os pesos 1/0/0. Dois passos alcançam as modas, mas deixam cerca de um quarto das amostras entre elas, com pesos de aproximadamente 0.64/0.22/0.14 em vez de 0.5/0.3/0.2. O primeiro meio-passo ainda mira na média, que fica mais próxima da moda mais pesada, e essa moda ganha massa. Quatro passos ainda deixam cerca de 6.5% das amostras desgarradas, e dez deixam cerca de 2%, contra cerca de 1% nos próprios dados. Com um campo exato, esse excesso é o erro do passo.

<!--en:e53c3e6a-->
### Reflow

<!--en:f9300b8c-->
Por que as trajetórias se curvam, afinal? Cada exemplo de treinamento liga um ponto de dados a um vetor de ruído sorteado independentemente por meio de um segmento reto, mas os segmentos de exemplos diferentes se cruzam. Onde eles se cruzam, o campo tira a média de suas direções, e as trajetórias — que não podem se cruzar — curvam-se umas ao redor das outras (:numref:`sec_mdl-rectified-flow`). A curvatura vem do pareamento entre ruído e dados, e não da perda.

<!--en:2dce239f-->
O *Reflow* :cite:`Liu.Gong.Liu.2022` altera esse pareamento. Ele pareia cada vetor de ruído com a amostra que um modelo treinado alcança a partir dele e treina a rede novamente nesses pares. Cada novo segmento é a corda de uma trajetória do modelo antigo e, como essas trajetórias nunca se cruzam, suas cordas raramente se cruzam. A :numref:`subsec_mdl-reflow` demonstra que o Reflow com o campo exato preserva a distribuição dos dados e nunca aumenta o custo de transporte, e nos dados das duas luas um único passo de Euler do modelo após Reflow pontua tão bem quanto muitos passos do modelo original.

<!--en:b6af0b58-->
Um campo treinado enfraquece essa garantia. Os novos pares terminam nas amostras do modelo, não nos dados, de modo que o modelo após Reflow herda os erros do original: nas duas luas, ele reproduz as amostras do original com todas as suas falhas (:numref:`subsec_mdl-reflow`), e um modelo de imagens transmite cada defeito de suas amostras da mesma maneira. Cada rodada também custa um treinamento completo, e os melhores resultados de um passo de :citet:`Liu.Gong.Liu.2022` ainda vieram da destilação do modelo após Reflow. O restante desta seção muda o que a rede produz, em vez de mudar como os dados são pareados.

<!--en:a37a065d-->
## Mapas de Fluxo

<!--en:40ace210-->
Um modelo de velocidade diz para que lado uma trajetória aponta; um mapa de fluxo diz aonde ela chega.

<!--en:269eef68-->
### A Integral da Velocidade

<!--en:1c48246f-->
Execute a EDO de fluxo de probabilidade $d\mathbf{x}_\tau / d\tau =
\mathbf{u}_\tau(\mathbf{x}_\tau)$ de um ponto $\mathbf{x}$ no instante $t$ voltando até um instante anterior $s \leq t$. O ponto aonde ela chega é o *mapa de fluxo* $\Phi_{t \to s}(\mathbf{x})$. Para um campo que seja de Lipschitz em $\mathbf{x}$, o mapa de fluxo exato é uma bijeção (:numref:`sec_mdl-vector-fields-trajectories`), e o amostrador que desejamos é $\Phi_{1 \to 0}$.

<!--en:55ce71ad-->
Integrar a EDO ao longo da trajetória $\mathbf{x}_\tau$ que passa por $\mathbf{x}_t$ escreve o mapa de fluxo como um deslocamento,

<!--en:3c363139-->
em que $\bar{\mathbf{u}}(\mathbf{x}_t, s, t)$ é a *velocidade média* ao longo da trajetória entre os dois instantes. O método de Euler a substitui pela velocidade no início, $\mathbf{u}_t(\mathbf{x}_t)$, com um erro que cresce com o passo (:numref:`sec_mdl-euler-runge-kutta`). Em um intervalo de comprimento zero as duas coincidem, $\bar{\mathbf{u}}(\mathbf{x}, t, t) =
\mathbf{u}_t(\mathbf{x})$, de modo que uma rede para $\bar{\mathbf{u}}$ é um modelo de velocidade com uma entrada adicional: o instante final.

<!--en:332f2d8a-->
O menor caso mostra o que a velocidade média sabe que a velocidade instantânea desconhece. Suponha que os dados sejam unidimensionais e gaussianos com média $m$ e desvio padrão $\varsigma$. Então $x_t$ é gaussiana com média $(1 - t)\,
m$ e desvio padrão $k_t = \sqrt{(1 - t)^2 \varsigma^2 + t^2}$. Em uma dimensão, trajetórias não podem ultrapassar umas às outras, logo o fluxo preserva o quantil de cada ponto e, para uma gaussiana, o quantil é determinado pela posição padronizada $(x - (1 - t) m) / k_t$. O mapa de fluxo é, portanto, afim:

<!--en:230810bd-->
Com $m = 2$ e $\varsigma = 0.5$, o salto completo $\Phi_{1 \to 0}(x) = 2 +
0.5\, x$ envia ruído gaussiano padrão para os dados $\mathcal{N}(2, 0.5^2)$, com velocidade média $\bar{u}(x, 0, 1) = 0.5\, x - 2$. A velocidade no início é $u_1(x) = x - 2$, e seu passo de Euler retorna 2 para todo $x$. A velocidade média remove apenas metade do ruído, pois metade da dispersão do ruído precisa sobreviver como a dispersão dos dados.

<!--en:2feb08c7-->
Como uma rede pode aprender $\Phi$ quando ninguém lhe pode informar diretamente seus valores? Por meio de uma identidade que somente o verdadeiro mapa de fluxo satisfaz, transformada em perda. Existe uma identidade para cada maneira de mover os dois instantes ao longo de uma trajetória (:numref:`fig_diffusion-flow-map`). Seja $\mathbf{x}_\tau$ a trajetória que passa por $\mathbf{x}$ no instante $t$, com $s \leq r \leq t$.

<!--en:30435d4c-->
A identidade *composicional* diz que dois saltos formam um só, $\Phi_{r \to s}(\Phi_{t \to r}(\mathbf{x})) = \Phi_{t \to s}(\mathbf{x})$. Uma perda construída sobre ela não precisa de nenhuma derivada, apenas do modelo em um instante intermediário, e seu alvo é tão exato quanto os saltos mais curtos que o compõem. A destilação progressiva :cite:`Salimans.Ho.2022` e os modelos de atalho (shortcut models) :cite:`Frans.Hafner.Levine.ea.2025` a utilizam.

<!--en:c9cf5b9f-->
A identidade *lagrangiana* fixa o início e move o final. O ponto mapeado move-se então com o campo, como uma partícula: $\partial_s \Phi_{t \to s}(\mathbf{x}) = \mathbf{u}_s(\Phi_{t \to s}(\mathbf{x}))$. Uma perda construída sobre ela precisa da velocidade no ponto onde o salto aterrissa. Um exemplo de treinamento fornece sua velocidade condicional apenas em seu próprio $\mathbf{x}_t$, de modo que um professor precisa fornecer a velocidade lá, ou o próprio mapa de fluxo faz esse papel (Exercício :exref:`ex_few-step-lagrangian`).

<!--en:843e9b63-->
A identidade *euleriana* fixa o final e desliza o início ao longo da trajetória: todos os pontos de uma mesma trajetória são mapeados para o mesmo lugar,

<!--en:f41aab77-->
Uma perda construída sobre ela exige apenas um produto jacobiana-vetor e a velocidade no início — onde o exemplo de treinamento já dispõe de uma —, e seu alvo envolve um único par de instantes, sem instante intermediário nem tamanho de passo.

<!--en:e4d43372-->
No exemplo gaussiano, todas as três podem ser verificadas à mão: as razões $k_s / k_t$ se compõem; o ponto $\Phi_{t \to s}(x)$, acompanhado conforme $s$ varia, conserva sua posição padronizada e assim se move como um ponto do fluxo; e a posição padronizada permanece constante ao longo de uma trajetória.

<!--en:e2ccd38d-->
![O mapa de fluxo. Esquerda: trajetórias da EDO de fluxo de probabilidade para uma mistura unidimensional de duas gaussianas, do ruído em $t = 1$ (topo) até os dados em $t = 0$ (base); a corda de $(\mathbf{x}_t, t)$ até $(\mathbf{x}_s, s)$ é um salto do mapa de fluxo. Direita, sobre uma trajetória: dois saltos passando por $r$ formam um só (composicional); início fixo em $t$ e final móvel (lagrangiana); final fixo em $s$ e início móvel (euleriana).](../img/mdl-diffusion-flow-map.svg)

<!--en:2324de23-->
Junto com a condição em $s = t$, em que o mapa é a identidade e sua inclinação em $s$ é a velocidade, cada identidade determina o mapa de fluxo. Elas diferem apenas no que uma perda precisa calcular. A composição é a mais simples; a identidade euleriana é a única que não precisa nem de um instante intermediário nem de uma velocidade onde o salto aterrissa, exigindo em troca um produto jacobiana-vetor. Tanto os modelos de consistência quanto o MeanFlow utilizam a identidade euleriana; :citet:`Boffi.Albergo.VandenEijnden.2025` classificam os métodos de poucos passos segundo a identidade que impõem.

<!--en:b6303e1c-->
### Modelos de Consistência

<!--en:0dd99107-->
O primeiro método de mapa de fluxo reteve apenas o salto até os dados. Um *modelo de consistência* :cite:`Song.Dhariwal.Chen.ea.2023` é uma rede $f(\mathbf{x}, t)$ treinada para produzir $\Phi_{t \to 0}(\mathbf{x})$ em todo instante. Sua condição de treinamento é que a saída não se altere conforme a entrada se move ao longo de uma trajetória, $\frac{d}{dt} f(\mathbf{x}_t, t) = \mathbf{0}$ com $f(\mathbf{x}, 0) = \mathbf{x}$, que é a identidade euleriana :eqref:`eq_diffusion-eulerian` em $s = 0$.

<!--en:3eae2600-->
Na *destilação de consistência*, Song et al. fazem o professor dar um passo de EDO entre instantes vizinhos de uma grade e exigem que as saídas do estudante nos dois pontos coincidam. A saída no instante mais próximo dos dados serve como alvo; ela é mantida fixa e calculada com uma média móvel dos pesos do estudante. À medida que a grade é refinada, a diferença dividida pelo passo torna-se a derivada acima, usada diretamente por :citet:`Lu.Song.2025`. O *treinamento de consistência* dispensa professor: ele substitui a velocidade do professor pela velocidade $\boldsymbol\epsilon - \mathbf{x}_0$ do segmento reto de cada exemplo de treinamento, a velocidade condicional do flow matching.

<!--en:72593339-->
Uma avaliação de um modelo de consistência produz uma amostra. Uma segunda avaliação não pode saltar de $t = 1$ para $t = 0.5$, porque o modelo sabe apenas onde as trajetórias terminam. Em vez disso, ele *readiciona ruído*: a amostra é levada de volta a $t = 0.5$ com ruído novo, $\mathbf{x}_{0.5} = 0.5\, \mathbf{x}_0 + 0.5\,
\boldsymbol\epsilon'$, e mapeada novamente para os dados, a partir de um ponto em que as trajetórias se curvam menos. Um mapa de fluxo com ambos os instantes dispensa readição de ruído: duas avaliações correspondem a dois saltos ao longo de uma mesma trajetória, e a amostra continua dependendo exclusivamente do ruído inicial.

<!--en:5ed1008e-->
### Velocidade Média e a Identidade MeanFlow

<!--en:234bb6b8-->
Escrever o mapa de fluxo por meio da velocidade média :eqref:`eq_diffusion-flow-map` transforma a identidade euleriana em um alvo de regressão. Multiplique a velocidade média pelo comprimento de seu intervalo — o que resulta na integral da velocidade — e diferencie em relação a $t$ ao longo da trajetória mantendo $s$ fixo:

<!--en:e534d2e7-->
A regra do produto no lado esquerdo fornece a *identidade MeanFlow* de :citet:`Geng.Deng.Bai.ea.2025`,

<!--en:6b4c4de3-->
A velocidade média é a velocidade no início, corrigida pela rapidez com que a média varia à medida que o início desliza ao longo da trajetória. Substituir a :eqref:`eq_diffusion-flow-map` na :eqref:`eq_diffusion-eulerian` mostra que as duas identidades são a mesma. A derivada total é $\partial_t \bar{\mathbf{u}} + (\nabla_{\mathbf{x}} \bar{\mathbf{u}})\,
\mathbf{u}_t$, o produto jacobiana-vetor da rede $(\mathbf{x}, t)
\mapsto \bar{\mathbf{u}}(\mathbf{x}, s, t)$ com a tangente $(\mathbf{u}_t, 1)$, que a diferenciação em modo direto calcula junto com a saída aproximadamente pelo custo de uma passagem reversa. Um passo de treinamento custa, assim, cerca de uma passagem reversa a mais que um passo de um modelo de velocidade, somado a uma avaliação do professor quando há professor.

<!--en:1d0eabaf-->
A identidade transforma-se em perda ao regredir a rede sobre seu lado direito, calculado a partir da própria rede e mantido fixo. A velocidade marginal $\mathbf{u}_t$ não está disponível, mas dois substitutos estão. Um professor fornece sua estimativa $\hat{\mathbf{u}}$ de $\mathbf{u}_t(\mathbf{x}_t)$. Sem professor, a velocidade condicional $\boldsymbol\epsilon - \mathbf{x}_0$ do exemplo de treinamento cumpre esse papel, pela mesma razão que fez o flow matching funcionar. O alvo é afim na velocidade, tanto diretamente quanto por meio da tangente do produto jacobiana-vetor. Tomando a média sobre os exemplos que poderiam ter gerado $\mathbf{x}_t$, obtém-se portanto o alvo com $\mathbf{u}_t(\mathbf{x}_t)$ no lugar da velocidade condicional, e o erro quadrático é minimizado por essa média. Escrevendo $\mathbf{u}_{\textrm{ref}}$ para a velocidade utilizada, a *velocidade de referência*, a perda em um ponto de treinamento é

<!--en:7879cfa7-->
em que $\mathrm{sg}$, o *bloqueio de gradiente* (stop-gradient), indica uma grandeza tratada como constante quando a perda é diferenciada. Ele é exigido pelo argumento de média que acabamos de fazer, o qual só vale se a rede entrar na perda unicamente por meio da previsão. Se diferenciássemos através do alvo, a rede poderia diminuir a perda remodelando a jacobiana dentro do alvo — o que altera o quanto o alvo varia entre exemplos — em vez de satisfazer a identidade (Exercício :exref:`ex_few-step-stop-gradient`). De todos os passos da dedução, este é o que uma reimplementação erra com mais facilidade, pois o código com e sem ele difere por uma única chamada de bloqueio de gradiente.

<!--en:80bf9430-->
A chamada é `.detach()`.

<!--en:d31efb89-->
A chamada é `jax.lax.stop_gradient`.

<!--en:15b4f873-->
A perda deixa duas escolhas em aberto: de onde provém $\mathbf{u}_{\textrm{ref}}$ e se o instante final $s$ é livre ou fixo em zero. Os principais métodos distribuem-se nas quatro combinações, embora alguns imponham a identidade por outros meios além dessa perda, e cada um acrescenta detalhes próprios descritos na :numref:`sec_diffusion-further-reading`.

<!--en:ea0749c3-->
| velocidade $\mathbf{u}_{\textrm{ref}}$ | um instante, $s = 0$ | dois instantes, $s \leq t$ |

<!--en:f75485aa-->
| $\hat{\mathbf{u}}$ de um professor | destilação de consistência | destilação de mapa de fluxo :cite:`Kim.Lai.Liao.ea.2024` |

<!--en:5773ffa6-->
| $\boldsymbol\epsilon - \mathbf{x}_0$ do exemplo | treinamento de consistência | MeanFlow |

<!--en:438ccfea-->
Em $s = 0$, a :eqref:`eq_diffusion-flow-map` lê-se $f(\mathbf{x}, t) =
\mathbf{x} - t\, \bar{\mathbf{u}}(\mathbf{x}, 0, t)$, de modo que a célula superior esquerda corresponde à destilação de consistência na forma em tempo contínuo de :citet:`Lu.Song.2025`. `flow_map_error` implementa a :eqref:`eq_diffusion-flow-map-loss` por exemplo no caminho linear para os quatro casos: a rede `u` calcula $\bar{\mathbf{u}}$, `teacher=None` seleciona a velocidade condicional, e quem chama a função escolhe os instantes e tira a média.

<!--en:e9216092-->
A derivada em $t$ atravessa as características temporais da rede, razão pela qual os mapas de fluxo usam frequências mais lentas que o restante do capítulo. Uma característica $\sin(\omega t)$ tem derivada $\omega \cos(\omega t)$, de modo que cada característica entra no alvo multiplicado por sua frequência. As outras redes enxergam $t$ em frequências de até 64 (:numref:`sec_diffusion-denoising`); os mapas de fluxo passam `time_freqs=slow`, frequências de $10^{-4}$ até um, que o código abaixo define como `slow`. Frequências altas inserem fatores grandes na derivada (um código que faz o embedding de $1000\, t$ a multiplica por até mil), uma fonte de instabilidade relatada por :citet:`Lu.Song.2025` para modelos de consistência.

<!--en:e394de6f-->
Um mapa de fluxo leva $\mathbf{x}_t$ até $\mathbf{x}_s$ em um único salto, $\mathbf{x}_s = \mathbf{x}_t - (t - s)\, \bar{\mathbf{u}}(\mathbf{x}_t, s,
t)$, de modo que um amostrador de poucos passos divide $[0, 1]$ em intervalos iguais e salta através de cada um.

<!--en:4436e780-->
Com a velocidade $\mathbf{u}_t$ no lugar de $\bar{\mathbf{u}}$, a mesma função reduz-se ao método de Euler, de modo que um único amostrador atende tanto ao professor quanto ao estudante. Os saltos seguem apenas um sentido: todas as perdas desta seção sorteiam $s \leq t$, logo inverter uma amostra — como a :numref:`sec_diffusion-samplers` inverteu a EDO — exigiria treinar o mapa também no sentido oposto.

<!--en:3bac0a19-->
Para o experimento em imagens ao final da próxima seção, o estudante começa como uma cópia da U-Net do professor. O intervalo $t - s$ entra por meio de seu próprio embedding de tempo e de um mapeamento linear inicializado em zero, somado ao embedding da U-Net, de modo que no início $\bar{\mathbf{u}}(\mathbf{x}, s, t)
= \hat{\mathbf{u}}(\mathbf{x}, t)$, a velocidade do professor.

<!--en:21765bae-->
## Treinando Mapas de Fluxo

<!--en:6dd0082b-->
### A Mistura de Três Modas

<!--en:a5a2604c-->
A perda funciona, e importa de onde vem a velocidade de referência? A mistura consegue responder às duas perguntas, pois seu campo exato nos informa o que um amostrador perfeito exibiria. O professor é um modelo de velocidade treinado como na :numref:`sec_diffusion-gaussian-paths`: um `TimeMLP`, que passa o ponto e as características senoidais de $t$ por camadas de largura 256, treinado aqui por 20 000 passos.

<!--en:f26a1270-->
Três estudantes preenchem três células da :numref:`tab_diffusion-flow-map-methods`. Todos são modelos `TimeMLP` que recebem o início $t$ e o intervalo $t - s$, treinados como o professor, seis vezes cada (sementes de 2 a 7), para distinguirmos uma propriedade do método de um acaso de uma única execução. O estudante de consistência sorteia $t$ uniformemente, fixa $s = 0$ e utiliza a velocidade do professor. O estudante de destilação de mapa de fluxo sorteia dois instantes uniformes, toma o menor como $s$ e também utiliza a velocidade do professor; o estudante MeanFlow sorteia seus instantes da mesma maneira e não utiliza professor. A quarta célula, treinamento de consistência, não precisa de um estudante próprio: suas duas escolhas — um único instante e a velocidade do exemplo — já são testadas individualmente por outros estudantes.

<!--en:b55f9ce4-->
Que perdas devemos esperar? O alvo de um estudante destilado é uma função determinística do ponto e dos instantes, de modo que sua perda pode tender a zero. O alvo do MeanFlow contém a própria velocidade de cada exemplo duas vezes — uma como $\mathbf{u}_{\textrm{ref}}$ e outra como direção da tangente —, e sua perda não pode cair abaixo da variação desse alvo entre exemplos no mesmo ponto e nos mesmos instantes.

<!--en:02d839cd-->
Os estudantes destilados terminam perto de zero: cerca de 0.03 para o estudante de dois instantes e de 0.06 a 0.08 para o estudante de consistência. O MeanFlow termina entre 76 e 85 ao longo de suas seis execuções, cerca de mil vezes a perda do estudante de consistência. A maior parte disso pode ser o piso — a discordância entre exemplos que nenhuma rede consegue remover; a célula não mede o piso, de modo que o número em si diz pouco sobre o estudante. Execuções do MeanFlow são julgadas por suas amostras, e não por suas perdas.

<!--en:7e0e784e-->
Todos os modelos partem agora dos 20 000 pontos do experimento de Euler: o professor com cinquenta passos de Euler, o estudante de consistência com um salto ou dois com readição de ruído em $t = 0.5$, e os estudantes de dois instantes com um, dois ou quatro saltos. Um sorteio novo da mistura mostra o que um amostrador perfeito exibiria. Cada linha da tabela traz o maior erro nos três pesos para cada execução — seis valores para cada estudante na ordem de suas sementes e um para os dados e o professor. Em seguida, informa como intervalo entre as execuções os desgarrados — amostras a mais de três desvios padrão de todos os centros de moda — e a dispersão, a distância quadrática média das amostras não desgarradas até o centro de sua moda (:numref:`sec_diffusion-denoising`).

<!--en:14aa570c-->
Após uma avaliação, todas as execuções de todos os estudantes distribuem suas amostras nas três modas com pesos a menos de 0.007 de 0.5/0.3/0.2. Um sorteio novo de 20 000 pontos erra por 0.004 a 0.005, de modo que um único salto acerta os pesos praticamente dentro do ruído de amostragem, e o estudante destilado de dois instantes os mantém tão próximos quanto em dois e quatro saltos. O sorteio novo apresenta cerca de 1% de desgarrados — a cauda de cada gaussiana além de três desvios padrão —, e o professor com cinquenta passos, cerca de 1.5%. Ambos os estudantes destilados deixam cerca de 2% de desgarrados após uma avaliação e preservam a dispersão dos dados, de 0.45 a 0.46 contra 0.47. Uma segunda avaliação reduz seus desgarrados ao nível do professor ou abaixo dele, quer readicione ruído (1.2% a 1.5%), quer salte novamente (1.0% a 1.1%). Na mistura, readicionar ruído não tem custo visível nesses números; o que o segundo salto preserva é o pareamento de cada amostra com seu ruído inicial. O MeanFlow deixa cerca de 4% de desgarrados após um salto, e seu painel revela um segundo defeito: as modas ficam estreitas demais, com dispersão de 0.31 a 0.34 após um salto e de 0.35 a 0.40 após dois e quatro saltos. É também por isso que seus quatro saltos não geram mais pontos desgarrados do que os próprios dados.

<!--en:74d1d19f-->
As seis execuções também mostram onde uma única execução enganaria. Os pesos do estudante destilado permanecem dentro de 0.006 em dois e quatro saltos em todas as execuções. Os do MeanFlow não: após quatro saltos, uma ou duas execuções em seis terminam desviadas em 0.013 a 0.023 — de duas a seis vezes o desvio de um sorteio novo —, enquanto as demais permanecem dentro de 0.010. Os pesos do MeanFlow após vários saltos dependem, portanto, da execução de treinamento, e uma única execução não serve de guia; os do estudante destilado não dependem.

<!--en:46f9bd89-->
Nesta aba, a execução com desvio é a da semente 6, quinta coluna da tabela: 0.023 de erro após quatro saltos.

<!--en:3d45b42b-->
Nesta aba, as execuções com desvio são as das sementes 3 e 6, segunda e quinta colunas da tabela: 0.020 e 0.013 de erro após quatro saltos. A execução da semente 3 já apresenta 0.012 de erro após dois saltos.

<!--en:5873a2dc-->
A comparação localiza a origem do defeito. Os dois estudantes de dois instantes compartilham a rede, os pares de tempo e as atualizações, diferindo apenas na velocidade dentro do alvo. Suas dispersões nunca se sobrepõem: toda execução destilada fica mais de 0.1 acima de toda execução do MeanFlow após um salto e pelo menos 0.06 acima após dois e quatro saltos, ao passo que as seis execuções de um mesmo estudante variam no máximo 0.013 (destilado) e cerca de 0.04 (MeanFlow). Neste experimento, portanto, a contração decorre de treinar sobre as velocidades individuais dos exemplos. Por que um alvo ruidoso resulta em um mapa estreito demais, em vez de um mapa ruidoso, as execuções não dizem. Um estudante que tenha aprendido apenas parte do termo de correção da :eqref:`eq_diffusion-meanflow` comporta-se parcialmente como um passo de Euler, e passos largos de Euler contraem as modas exatamente dessa maneira (:numref:`sec_diffusion-samplers`), mas essa é uma leitura plausível, não um teorema demonstrado. Na mistura, vale a pena ter um professor: treinar apenas a partir dos dados economiza o treinamento do professor, porém deixa ao estudante um alvo muito mais ruidoso para tirar a média.

<!--en:e44c6205-->
### Fashion-MNIST

<!--en:5a8b5886-->
O professor para imagens é uma U-Net de velocidade incondicional, `UNet(ch=64)` com cerca de 1.2 milhão de parâmetros, treinada por 10 000 atualizações com as características temporais lentas, já que o estudante começa como uma cópia dela. `train_regression` retorna uma média móvel dos pesos junto com a rede treinada, e essa rede com média móvel é o professor.

<!--en:fd0aba3f-->
Avaliamos 1000 amostras pela distância de Fréchet (FD) da :numref:`sec_diffusion-images` contra 1000 imagens de teste: a distância entre gaussianas ajustadas às características que um classificador do Fashion-MNIST extrai dos dois conjuntos. Ela é lida em relação ao piso obtido entre dois subconjuntos disjuntos de 1000 imagens de teste.

<!--en:caed21cb-->
O estudante é `UNetFlowMap`, definida acima sobre uma cópia do professor, treinada com a velocidade do professor e ambos os instantes livres. Metade dos pares tem $s = t$, onde o alvo é a própria velocidade do professor: o estudante parte do professor, e esses pares servem para impedi-lo de esquecer a velocidade enquanto aprende a saltar. A outra metade sorteia $s < t$, como na mistura. Partindo de pesos já treinados, o estudante aprende à taxa de $2 \cdot 10^{-4}$ por 5000 atualizações de 128 imagens, metade das 10 000 do professor. Treinamos dois estudantes a partir do mesmo professor, com sementes 2 e 3, para verificar quanto do resultado depende da execução.

<!--en:07c8f955-->
A partir das mesmas 1000 imagens de ruído, o professor executa de 1 a 50 passos de Euler e cada estudante executa 1, 2 ou 4 saltos, e traçamos a FD em função do número de avaliações da rede. O passo único do professor deve aterrissar na imagem média — a versão em pixels da falha vista na mistura —, de modo que sua FD ali deve eclipsar todos os demais pontos.

<!--en:f9f09d61-->
A FD do professor cai de cerca de 145 a 170 em um passo de Euler e cerca de 80 em dois, para cerca de 7 em dez e cerca de 2.6 em cinquenta, frente a um piso de aproximadamente 0.8. Os estudantes ficam muito abaixo dessa curva em orçamentos pequenos: um salto pontua de 11 a 12, entre quatro e cinco vezes a FD de cinquenta passos do professor; dois saltos ficam perto do dobro dela; e quatro ficam entre 1.4 e 1.5 vez, próximo ao que o professor alcança em vinte passos. Lidos horizontalmente no gráfico, dois saltos de um estudante situam-se entre dez e vinte passos de Euler do professor, e um salto situa-se entre quatro e dez. Os dois estudantes concordam dentro de um décimo de sua FD em todos os orçamentos, logo essas conclusões valem para qualquer um deles.

<!--en:265c9156-->
Um estudante destilado pode, na melhor das hipóteses, reproduzir a EDO de seu professor, de modo que seu alvo é a FD da EDO exata do professor — da qual cinquenta passos de Euler se aproximam por cima — e não o piso. Quanto da diferença restante é questão de tempo de treinamento, nossas execuções não informam. Cada estudante viu 640 000 imagens; estudantes publicados na literatura são treinados em muito mais dados e chegam bem mais perto de seus professores em um único passo :cite:`Song.Dhariwal.Chen.ea.2023,Lu.Song.2025`.

<!--en:448f60f6-->
As linhas abaixo são geradas a partir das mesmas oito imagens de ruído: o professor com cinquenta e com dois passos de Euler, e o estudante da semente 2 com um e com dois saltos.

<!--en:cef5a803-->
As linhas correspondem coluna por coluna. Dois passos de Euler do professor desenham médias cinzentas de peças de vestuário — a falha da mistura em pixels — e, em algumas colunas, nem sequer o tipo de peça que cinquenta passos produzem. O estudante, partindo do mesmo ruído, desenha a peça do professor em quase todas as colunas após uma única avaliação. O que um salto perde são detalhes: estampas e listras borram, um contorno fica serrilhado aqui e ali e surgem algumas manchas. Um segundo salto aproxima a maioria das colunas dos cinquenta passos do professor.

<!--en:b01123f9-->
## Correspondência de Distribuições

<!--en:b53f5081-->
Um mapa de fluxo é limitado pelas trajetórias com as quais aprende: um estudante destilado pela EDO de seu professor, e um estudante treinado apenas a partir dos dados por quão bem aprende o campo exato — o que, na mistura, ficou devendo na dispersão.

<!--en:744ba2b7-->
A outra via treina um gerador de um passo $g_{\boldsymbol\theta}(\mathbf{z})$ para igualar uma distribuição em vez de uma trajetória. Ajustado por erro quadrático às amostras de um professor, tal gerador desenha médias: uma rede incapaz de reproduzir a longa computação do professor em uma única passagem enxerga vários vetores de ruído como semelhantes, e o erro quadrático recompensa a média de suas imagens (:numref:`sec_gan_beyond`). Aquela seção também apresentou dois remédios: um crítico contra imagens reais :cite:`Sauer.Lorenz.Blattmann.ea.2023` e a destilação por correspondência de distribuições (distribution matching distillation) :cite:`Yin.Gharbi.Zhang.ea.2024`, que dispensa crítico. Esta última adiciona ruído às amostras do gerador, $\mathbf{x}_t = (1 - t)\,
g_{\boldsymbol\theta}(\mathbf{z}) + t\, \boldsymbol\epsilon$, e reduz a divergência de Kullback–Leibler de sua distribuição $q_{\boldsymbol\theta, t}$ em relação aos dados ruidosos $p_t$. Seu gradiente é

<!--en:75b29f79-->
O gradiente é o escore do estudante menos o do professor, de modo que um passo de descida move cada amostra ruidosa na direção em que os dados têm mais massa do que o estudante coloca ali. O professor fornece $\nabla \log p_t$, já que no caminho linear o escore é uma função afim da velocidade (:numref:`sec_diffusion-gaussian-paths`), e um segundo modelo de difusão, treinado em paralelo nas próprias amostras do estudante, fornece $\nabla \log q_{\boldsymbol\theta, t}$ (:numref:`fig_diffusion-dmd`). Um estudante desse tipo fica limitado pela distribuição de seu professor, e não por suas trajetórias; somente uma perda que contenha imagens reais — um crítico como na destilação adversária ou adicionado à correspondência de distribuições :cite:`Yin.Gharbi.Park.ea.2024` — permite que um estudante supere seu professor (:numref:`sec_gan-further-reading`). Nenhuma das duas variantes é treinada ao longo das trajetórias da EDO, de modo que a amostra do gerador para um dado vetor de ruído não precisa coincidir com a do professor, e inversão e edição via EDO deixam de se aplicar.

<!--en:7248aa96-->
![Destilação por correspondência de distribuições. O estudante mapeia o ruído $\mathbf{z}$ em uma amostra em um único passo, e a amostra recebe ruído até um instante $t$. O professor congelado fornece o escore $\nabla \log p_t$ dos dados ruidosos em $\mathbf{x}_t$. Um segundo modelo de difusão, treinado em paralelo nas amostras do estudante (laranja), fornece o escore $\nabla \log q_{\boldsymbol\theta, t}$ das amostras ruidosas. A diferença entre os dois escores é o gradiente que chega ao estudante (vermelho).](../img/mdl-diffusion-dmd.svg)

<!--en:8995d7f6-->
O que escolher decorre do orçamento. Com cinquenta avaliações, um professor acompanhado de um bom solucionador não precisa de uma segunda rodada de treinamento. Quando a latência importa, destile um mapa de fluxo de dois instantes a partir do professor: no Fashion-MNIST, dois de seus saltos situaram-se entre dez e vinte passos de Euler do professor. Sem professor, o MeanFlow treina um mapa de fluxo apenas a partir dos dados, mas na mistura, com o erro quadrático simples que utilizamos, produziu modas estreitas demais; a receita publicada repondera a perda (Exercício :exref:`ex_few-step-stop-gradient`). A correspondência de distribuições, com ou sem crítico, também alcança geração em um passo, mas abre mão do mapeamento determinístico de ruído para amostra exigido pela inversão e pela edição.

<!--en:467d7b29-->
Ambas as vias partem do mesmo objeto: um caminho contínuo ao longo do qual uma velocidade ou um escore está definido. Nenhum dos dois existe quando $\mathbf{x}$ é uma sequência de tokens, tema da :numref:`sec_diffusion-discrete`.

<!--en:30ac03ff-->
## Resumo

<!--en:da278d8b-->
Um único passo de Euler da EDO de fluxo de probabilidade de $t = 1$ até $t = 0$ colapsa todos os pontos iniciais sobre a média dos dados $\mathbb{E}[\mathbf{x}_0]$ por seguir a tangente inicial de uma trajetória curva. Um mapa de fluxo $\Phi_{t \to s}(\mathbf{x}_t) = \mathbf{x}_t - (t - s)\, \bar{\mathbf{u}}(\mathbf{x}_t, s, t)$, em vez disso, prevê o deslocamento integrado ao longo da trajetória da EDO por meio da velocidade média $\bar{\mathbf{u}}$, e diferenciar em relação a $t$ produz a identidade euleriana ou MeanFlow $\bar{\mathbf{u}} = \mathbf{u}_t - (t - s)\, \frac{d}{dt}\bar{\mathbf{u}}$, que pode ser treinada com um único produto jacobiana-vetor em modo direto e um alvo com bloqueio de gradiente. Combinar a escolha da velocidade de referência $\mathbf{u}_{\textrm{ref}}$ (um professor pré-treinado $\hat{\mathbf{u}}$ contra a velocidade condicional $\boldsymbol\epsilon - \mathbf{x}_0$) com o domínio temporal ($s = 0$ contra $s \le t$) unifica destilação de consistência, treinamento de consistência, destilação de mapa de fluxo e MeanFlow. Na mistura de três modas e no Fashion-MNIST, a destilação de mapa de fluxo a partir de um professor preserva a dispersão intramoda e iguala 10–20 passos de Euler do professor em 2–4 saltos do estudante, ao passo que o MeanFlow sem professor treinado com erro quadrático simples sobre velocidades ruidosas por exemplo contrai as modas da mistura.

<!--en:2294243a-->
## Exercícios

<!--en:3e4abab7-->
1. **Um e dois passos de Euler.**
    1. Um único passo do amostrador determinístico do ruído puro até $t = 0$ retorna $\mathbb{E}[\mathbf{x}_0]$ a partir de qualquer ponto inicial, qualquer que seja o caminho (:numref:`sec_diffusion-integration`). O mesmo vale para um passo de Euler em $t$, $\mathbf{x} - \mathbf{u}_1(\mathbf{x})$, no caminho cosseno $\alpha_t = \cos\frac{\pi t}{2}$, $\sigma_t = \sin\frac{\pi t}{2}$? O que esse passo retorna, e por que um passo de Euler em $t$ depende do caminho enquanto um passo em $\bar\sigma$ não depende?
    1. Suponha que os dados sejam os dois pontos $\pm a$ em uma dimensão, com igual probabilidade, no caminho linear. Mostre que $\mathbb{E}[x_0 \mid x_t = x] = a \tanh\big(a (1 - t) x / t^2\big)$ e que dois passos de Euler de comprimento $\tfrac12$ mapeiam um ponto inicial $x$ em $a \tanh(a x)$. A :numref:`subsec_mdl-fm-two-point` traz o fluxo exato desse exemplo.
    1. Para $a = 2$, que fração das amostras de dois passos cai a menos de $0.1$ de um ponto de dados? Para onde o mapa de fluxo exato $\Phi_{1 \to 0}$ envia $x$?
   :exlabel:`ex_few-step-one-step-mean`

<!--en:e8965bb6-->
1. [code] **Reflow na mistura.** ● O Reflow :cite:`Liu.Gong.Liu.2022` retreina um modelo de velocidade em pares formados por um vetor de ruído e pela amostra que o modelo atual produz a partir dele.
    1. Sorteie 20 000 vetores de ruído, integre o professor desta seção com cinquenta passos de Euler e treine um novo `TimeMLP` nos pares obtidos usando a perda de velocidade e as configurações do professor.
    1. Reporte os pesos e os pontos desgarrados do novo modelo em 1, 2, 4 e 10 passos de Euler, bem como a distância média de suas trajetórias de cinquenta passos até suas respectivas cordas, ao lado das mesmas grandezas para o professor.
    1. Quais erros do professor o Reflow elimina, quais ele herda e quais ele acrescenta? O que uma segunda rodada faria com cada um deles?
   :exlabel:`ex_few-step-reflow`

<!--en:c31bae40-->
1. **A perda lagrangiana.** ● :citet:`Boffi.Albergo.VandenEijnden.2025` treinam mapas de fluxo com a identidade lagrangiana.
    1. Substitua a :eqref:`eq_diffusion-flow-map` em $\partial_s
       \Phi_{t \to s}(\mathbf{x}) = \mathbf{u}_s(\Phi_{t \to s}(\mathbf{x}))$ e deduza uma identidade para $\bar{\mathbf{u}}$ que envolva a velocidade na saída do salto.
    1. Por que a velocidade condicional $\boldsymbol\epsilon - \mathbf{x}_0$ não pode ser usada nessa identidade, tornando necessário um modelo de velocidade? Mostre que a própria velocidade do mapa de fluxo $\bar{\mathbf{u}}(\cdot, s, s)$ pode cumprir esse papel, de modo que uma única rede treina a si mesma.
    1. [code] Treine um estudante desse tipo na mistura e compare-o com o estudante MeanFlow quanto aos pontos dispersos e ao custo de treinamento por passo.
   :exlabel:`ex_few-step-lagrangian`

<!--en:48baa9c3-->
1. [code] **O bloqueio de gradiente e a ponderação.** Dois detalhes da :eqref:`eq_diffusion-flow-map-loss` decidem qual é seu minimizador.
    1. Copie `flow_map_error` para uma célula e remova o bloqueio de gradiente no alvo. Treine o estudante MeanFlow na mistura com essa perda e reporte seus pesos, desgarrados e dispersão em um passo. Escreva o gradiente da perda diferenciando também através do alvo e identifique o termo removido pelo bloqueio de gradiente. O que a rede pode alterar para reduzir essa perda sem satisfazer a :eqref:`eq_diffusion-meanflow`?
    1. Song et al., em vez disso, calculam o alvo com uma média móvel dos pesos do estudante. Implemente essa variante com `d2l.EMA` e compare os resultados.
    1. A receita do MeanFlow no ImageNet :cite:`Geng.Deng.Bai.ea.2025` divide o erro quadrático $e$ de cada exemplo por $e + c$, mantido fixo, com um $c$ pequeno, de modo que o gradiente coincide com o de $\log(e + c)$. O erro quadrático é minimizado pela média condicional do alvo; próximo de qual valor a perda ponderada posiciona seu minimizador? Sem professor, os alvos em um ponto ruidoso da mistura se espalham pelas três modas: preveja os pesos das modas nas amostras de um salto e, em seguida, treine o estudante MeanFlow com esse peso e $c = 10^{-3}$ para verificar.
    1. Em uma imagem $28 \times 28$, $e$ soma 784 erros quadráticos. Argumente que ela varia então muito menos entre exemplos com o mesmo par $(s, t)$ do que em duas dimensões, de modo que o peso atua majoritariamente como uma ponderação entre instantes de tempo. O que o experimento na mistura revela sobre a receita em imagens, e o que ele não revela?
   :exlabel:`ex_few-step-stop-gradient`

<!--en:57410adb-->
1. [code] **Um estudante orientado.** ● A orientação livre de classificador, como na :numref:`subsec_diffusion-images-guided`, avalia a rede duas vezes por passo. :citet:`Meng.Rombach.Gao.ea.2023` destilam a velocidade orientada em uma única rede, reduzindo pela metade o custo de cada passo antes mesmo de diminuir o número de passos. Treine a U-Net condicional à classe da :numref:`sec_diffusion-images` com `time_freqs=slow`, tal como o professor de imagens desta seção foi treinado, e destile-a em um estudante de dois instantes cuja velocidade de referência $\mathbf{u}_{\textrm{ref}}$ seja a velocidade orientada $\tilde{\mathbf{u}}$, `d2l.cfg(teacher, c, 2.0)`, para rótulos aleatórios $c$, passando o rótulo como entrada do estudante.
    1. Compare a FD e a concordância entre a classe prevista e a solicitada para o professor com cinquenta passos de Euler orientados e para o estudante com um, dois e quatro saltos.
    1. Quantas avaliações da rede custa cada amostra em cada caso?
    1. Meng et al. também fornecem ao estudante a intensidade de orientação como entrada. Como você sortearia essas intensidades durante o treinamento, e o que o estudante passa a oferecer que um estudante destilado em $\gamma = 2$ fixo não oferece?
   :exlabel:`ex_few-step-guided-student`

<!--en:8b826e5b-->
1. **Igualando distribuições ruidosas.** ● A destilação por correspondência de distribuições :cite:`Yin.Gharbi.Zhang.ea.2024` treina um gerador de um passo $\mathbf{x} = g_{\boldsymbol\theta}(\mathbf{z})$ seguindo o gradiente :eqref:`eq_diffusion-dmd-gradient`, em que $q_{\boldsymbol\theta, t}$ é a distribuição das amostras ruidosas $\mathbf{x}_t$.
    1. Deduza a :eqref:`eq_diffusion-dmd-gradient`. Por que o termo oriundo da dependência da própria $q_{\boldsymbol\theta, t}$ em relação a $\boldsymbol\theta$ se anula?
    1. Em uma dimensão, suponha que o gerador seja $m + b z$ com $b > 0$ e que os dados sejam $\mathcal{N}(\mu, v)$. Escreva $D_{\textrm{KL}}(q_t \,\|\, p_t)$ no caminho linear em forma fechada e mostre que $m = \mu$, $b^2 = v$ é seu único minimizador para todo $t < 1$.
    1. Suponha que os dados sejam $\tfrac12 \mathcal{N}(-2, 0.25) + \tfrac12 \mathcal{N}(2, 0.25)$. Avalie $D_{\textrm{KL}}(q_t \,\|\, p_t)$ por quadratura em uma grade de $(m, b)$ para $t \in \{0.1, 0.3, 0.5, 0.9\}$ e localize o minimizador em cada $t$. Por que o mínimo fica próximo de $\log 2$ para $t$ pequeno? Relacione esse resultado à queda de modas em GANs (:numref:`subsec_gan_mode_dropping`) e à fusão de modas sob ruído (Exercício :exref:`ex_mdl-fokker-planck-probability-flow-mode-merging` da :numref:`sec_mdl-fokker-planck-probability-flow`). O que uma ponderação dos níveis voltada para $t$ grande proporciona a um gerador gaussiano, e o que nenhuma ponderação pode lhe proporcionar?
   :exlabel:`ex_few-step-matching-noised`

<!--en:5903b8ca-->
[Discussões](https://d2l.discourse.group/t/36893)

<!--en:27c0d252-->
Geração em Poucos Passos: Mapas de Fluxo, Consistência e Destilação<br>**trajetórias curvas da EDO · Rectified Flow e Reflow · mapas de fluxo e velocidade média · identidade MeanFlow · modelos de consistência · DMD**

<!--en:e9910006-->
::: {.slide title="Por Que um Modelo de Difusão Padrão Não Pode Dar um Único Passo?"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:2feb9d48-->
- **Velocidade $\neq$ deslocamento:** uma rede de velocidade $\mathbf{u}_{\boldsymbol\theta}(\mathbf{x}_t, t)$ prevê a tangente instantânea $d\mathbf{x}_t/dt$ no instante $t$, não a corda até $t = 0$.

<!--en:37249119-->
- **Trajetórias curvas causam desvio pela tangente:** mesmo com o campo exato $\mathbf{u}_t$, um salto de Euler de 1 passo a partir de $t = 1$ segue $\mathbf{u}_1(\mathbf{x}_1) = \mathbf{x}_1 - \mathbb{E}[\mathbf{x}_0]$ e colapsa todas as amostras sobre a média global $\mathbb{E}[\mathbf{x}_0]$.

<!--en:831c010a-->
- **Duas rotas para 1–4 passos:** retificar ou integrar trajetórias via **Reflow / Mapas de Fluxo**, ou igualar densidades diretamente via **DMD / ADD**.

<!--en:974c824b-->
::: {.slide title="Quantificando a Falha de Euler em Poucos Passos no Campo Exato"}

<!--en:9da8fb83-->
[1, 2, 4 e 10 Passos de Euler na Mistura 2D]{.kicker}

<!--en:89bd23a5-->
Executar o método de Euler na velocidade exata da mistura `mix.velocity` a partir de $20{,}000$ partidas gaussianas estabelece o baseline que geradores de poucos passos precisam superar:

<!--en:bf5a1771-->
- **1 passo de Euler:** colapsa $100\%$ das partidas em $(-0.5, -0.7)$, no vale vazio entre as modas (`weights` $[1, 0, 0]$, $100\%$ de desgarrados).

<!--en:ebe49c62-->
- **2 passos de Euler:** separa em três grupos, mas deixa **$\approx 25\%$ de desgarrados** e distorce severamente os pesos das modas para **$[0.64, 0.22, 0.14]$** (vs. $[0.50, 0.30, 0.20]$), pois o primeiro meio-passo puxa todos os pontos em direção a $(-0.5, -0.7)$, mais próximo da moda 1.

<!--en:d60f8ae8-->
- **4 vs. 10 passos de Euler:** os pontos dispersos permanecem em $\approx 6.5\%$ com $4$ passos antes de cair para $\approx 2\%$ com $10$ passos ($\approx 1\%$ nos dados reais).

<!--en:44fb27e0-->
::: {.slide title="Rectified Flow e Reflow: Retificando Trajetórias"}

<!--en:76f3c8c6-->
[Repareando Ruído e Dados ao Longo das Cordas da EDO]{.kicker}

<!--en:628e3c59-->
- **Por que cordas independentes curvam a EDO:** segmentos sorteados independentemente $(1-t)\mathbf{x}_0 + t\boldsymbol\epsilon$ se cruzam por toda parte, forçando as trajetórias marginais da EDO (que não se cruzam) a contornar as interseções.

<!--en:0efdcd20-->
- **Reflow (Liu, Gong e Liu, 2022):** pareia o ruído $\mathbf{z}$ com os pontos finais da EDO do professor $\hat{\mathbf{x}}_0 = \Phi_{1 \to 0}(\mathbf{z})$ para obter cordas que quase não se cruzam, embora exija gerar um conjunto completo de dados sintéticos e herde os erros do professor.

<!--en:085dfa47-->
::: {.slide title="Mapas de Fluxo e o Campo de Velocidade Média"}

<!--en:46254f66-->
[Aprendendo a Solução da EDO em Vez de Sua Derivada]{.kicker}

<!--en:dbfea6e7-->
Em vez de retificar trajetórias repareando dados, pode-se treinar uma rede para produzir o **mapa de fluxo** $\Phi_{t \to s}(\mathbf{x}_t)$ — o ponto exato aonde a trajetória da EDO que passa por $(\mathbf{x}_t, t)$ chega no instante $s \le t$:

<!--en:ac2a95af-->
- **Velocidade média $\bar{\mathbf{u}}(\mathbf{x}_t, s, t)$:** a velocidade tomada em média no tempo ao longo da trajetória curva em $[s, t]$.

<!--en:9f8c486b-->
- **Condição de contorno em passo nulo ($s \to t$):** quando $s \to t$, a velocidade média reduz-se à velocidade instantânea:
  $$\bar{\mathbf{u}}(\mathbf{x}_t, t, t) = \mathbf{u}_t(\mathbf{x}_t)$$

<!--en:c4cd88ab-->
- **Amostragem em um e em múltiplos passos:** uma única avaliação $\mathbf{x}_1 - \bar{\mathbf{u}}(\mathbf{x}_1, 0, 1)$ salta diretamente do ruído para os dados.

<!--en:887b2032-->
::: {.slide title="Exemplo Resolvido: Mapa de Fluxo Exato em Dados Gaussianos 1D"}

<!--en:1a2b1e35-->
[Por Que a Velocidade Média Preserva a Dispersão Enquanto Euler Colapsa]{.kicker}

<!--en:dd4c9df7-->
- **Preservação exata de quantis:** para $x_0 \sim \mathcal{N}(2, 0.5^2)$ com $k_t = \sqrt{0.25(1-t)^2 + t^2}$, a EDO 1D preserva o escore padronizado de $t=1$ ($k_1 = 1$) até $s=0$ ($k_0 = 0.5$).

<!--en:0d139b3f-->
- **Salto de Euler de 1 passo ($u_1(x) = x - 2$):** aterrissa em $x - (x - 2) = \mathbf{2}$, colapsando a variância a zero.

<!--en:2ed7c331-->
- **Salto de mapa de fluxo de 1 passo ($\bar{u}(x, 0, 1) = 0.5x - 2$):** aterrissa em $x - (0.5x - 2) = \mathbf{2 + 0.5x} \sim \mathcal{N}(2, 0.5^2)$.

<!--en:68a9a2e7-->
::: {.slide title="Três Identidades Diferenciais que Caracterizam Mapas de Fluxo"}

<!--en:66b729a6-->
[Formulações Composicional, Lagrangiana e Euleriana]{.kicker}

<!--en:84e2afd4-->
- **1. Composicional (semigrupo):** $\Phi_{r \to s}(\Phi_{t \to r}(\mathbf{x}_t)) = \Phi_{t \to s}(\mathbf{x}_t)$, usando duas passagens do estudante em $r$ e nenhuma derivada (Progressive Distillation, Shortcut Models).

<!--en:89007d56-->
- **2. Lagrangiana (ponto final móvel $s$):** $\partial_s \Phi_{t \to s}(\mathbf{x}_t) = \mathbf{u}_s(\Phi_{t \to s}(\mathbf{x}_t))$, avaliando a velocidade $\mathbf{u}_s$ no ponto de chegada $\Phi_{t \to s}(\mathbf{x}_t)$.

<!--en:81563c96-->
- **3. Euleriana (início móvel $t$):** $\partial_t \Phi_{t \to s} + (\nabla_{\mathbf{x}}\Phi_{t \to s})\mathbf{u}_t = \mathbf{0}$, avaliando a velocidade $\mathbf{u}_t$ no ponto inicial $\mathbf{x}_t$ via 1 JVP em modo direto (Consistency Models, MeanFlow).

<!--en:766b5296-->
::: {.slide title="Modelos de Consistência: Aprendendo o Salto até t = 0"}

<!--en:91947990-->
[Impondo Invariância ao Longo das Trajetórias]{.kicker}

<!--en:65d67025-->
- **Ponto final fixo $s = 0$ (Song et al., 2023):** impõe $f_{\boldsymbol\theta}(\mathbf{x}_t, t) = \Phi_{t \to 0}(\mathbf{x}_t)$ ao longo de toda trajetória com condição de contorno $f_{\boldsymbol\theta}(\mathbf{x}_0, 0) = \mathbf{x}_0$.

<!--en:ea2fc585-->
- **Por que a amostragem em múltiplos passos exige readição estocástica de ruído:** como $f_{\boldsymbol\theta}$ só salta para $s = 0$, um segundo passo precisa recorromper $\hat{\mathbf{x}}_0$ até $t = 0.5$ com ruído novo $\boldsymbol\epsilon'$, perdendo a bijeção determinística da EDO.

<!--en:58d1ab89-->
::: {.slide title="Deduzindo a Identidade MeanFlow de Dois Instantes"}

<!--en:90b806c5-->
[Alvo Exato de Regressão para a Velocidade Média]{.kicker}

<!--en:e176a08d-->
- **Dedução pela regra do produto (Geng et al., 2025):** diferenciar $(t - s)\,\bar{\mathbf{u}}(\mathbf{x}_t, s, t) = \int_s^t \mathbf{u}_\tau(\mathbf{x}_\tau)\,d\tau$ em relação a $t$ com $s$ fixo fornece um alvo explícito de ponto fixo para $\bar{\mathbf{u}}$.

<!--en:51f93131-->
- **Único JVP em modo direto:** ao longo de $d\mathbf{x}_t/dt = \mathbf{u}_t$, a derivada total $\frac{d}{dt}\bar{\mathbf{u}} = \partial_t\bar{\mathbf{u}} + (\nabla_{\mathbf{x}}\bar{\mathbf{u}})\mathbf{u}_t$ é um JVP na direção tangente $(\mathbf{u}_t, 1)$.

<!--en:117e3ad0-->
::: {.slide title="A Perda Unificada de Mapa de Fluxo e a Regra de Bloqueio de Gradiente"}

<!--en:a43f5721-->
[Quatro Métodos de Poucos Passos em uma Única Equação]{.kicker}

<!--en:d243c163-->
- **Unificação 2×2:** escolher entre professor $\hat{\mathbf{u}}_{\boldsymbol\phi}$ vs. condicional $\boldsymbol\epsilon - \mathbf{x}_0$ e entre $s = 0$ vs. $s \le t$ recupera **Destilação de Consistência**, **Destilação de Mapa de Fluxo**, **Treinamento de Consistência** e **MeanFlow**.

<!--en:c81eeecb-->
- **Bloqueio de gradiente obrigatório $\mathrm{sg}[\cdot]$:** congelar $\boldsymbol\theta$ dentro do alvo impede que o estudante minimize a variância colapsando $\nabla_{\mathbf{x}}\bar{\mathbf{u}}_{\boldsymbol\theta}$.

<!--en:266e9593-->
::: {.slide title="Implementando o Erro de Mapa de Fluxo e Embeddings Temporais Lentos" layout="tight"}

<!--en:63942fb9-->
[Evitando Instabilidade do JVP nas Características Temporais]{.kicker}

<!--en:ff3ca392-->
Em código, `flow_map_error` avalia $\bar{\mathbf{u}}_{\boldsymbol\theta}$ e sua derivada direcional $d\bar{\mathbf{u}}_{\boldsymbol\theta}/dt$ simultaneamente em uma única chamada de `jvp`:

<!--en:94fc7b67-->
::: {.slide title="Implementando o Erro de Mapa de Fluxo e Embeddings Temporais Lentos (cont.)" layout="tight"}

<!--en:63942fb9-2-->
[Evitando Instabilidade do JVP nas Características Temporais]{.kicker}

<!--en:9a939d0b-->
- **Por que mapas de fluxo usam frequências temporais senoidais lentas (`slow = (1e-4, 1.0)`):**
  - Diferenciar $\sin(\omega t)$ em relação a $t$ multiplica a característica por sua frequência angular: $\frac{d}{dt}\sin(\omega t) = \omega\cos(\omega t)$.
  - Embeddings padrão de difusão usam $\omega$ de até $64$ ou $1{,}000$, o que amplifica os gradientes do JVP dentro do alvo em $64\times$ a $1{,}000\times$ e desestabiliza o treinamento de consistência (Lu e Song, 2025). Restringir $\omega \le 1.0$ mantém as derivadas temporais em $O(1)$.

<!--en:886854c4-->
::: {.slide title="Treinando Três Estudantes de Poucos Passos na Mistura 2D"}

<!--en:90d5136c-->
[Comparando Destilação vs. MeanFlow sem Professor]{.kicker}

<!--en:eb5ae780-->
Usando um `TimeMLP` professor de 20 000 passos, treinam-se seis sementes aleatórias (`seeds 2..7`) de três tipos de estudante — `consistency` ($s = 0$, professor), `distillation` ($s \le t$, professor) e `MeanFlow` ($s \le t$, sem professor):

<!--en:e51530de-->
- **Por que as perdas destiladas tendem a $0$ enquanto o MeanFlow estabiliza em $\approx 80$:**
  - Estudantes destilados regridem sobre uma função determinística de $(\mathbf{x}_t, s, t)$ fornecida pelo professor, atingindo $\approx 0.03$–$0.08$.
  - O MeanFlow substitui a velocidade condicional ruidosa por exemplo $\boldsymbol\epsilon - \mathbf{x}_0$ tanto em $\mathbf{u}_{\textrm{ref}}$ quanto na tangente do JVP $(\mathbf{u}_{\textrm{ref}}, 1)$, criando um elevado piso irredutível de variância condicional ($\approx 76$–$85$).

<!--en:bd038e9f-->
::: {.slide title="Avaliando Estudantes de Poucos Passos na Mistura 2D"}

<!--en:c785151a-->
[1, 2 e 4 Avaliações ao Longo de Seis Sementes de Treinamento]{.kicker}

<!--en:e042bd6e-->
Avaliam-se todas as 18 redes estudantes treinadas em $20{,}000$ partidas gaussianas contra o professor com 50 passos de Euler e contra os dados reais:

<!--en:8c984381-->
::: {.slide title="Avaliando Estudantes de Poucos Passos na Mistura 2D (Resultados)" layout="tall-output"}

<!--en:c785151a-2-->
[1, 2 e 4 Avaliações ao Longo de Seis Sementes de Treinamento]{.kicker}

<!--en:250b2c66-->
Erro nos pesos das modas para cada uma das seis sementes, fração de amostras desgarradas entre as modas e dispersão intramoda:

<!--en:08c5edb8-->
::: {.slide title="Analisando o Defeito de Contração de Modas sem Professor"}

<!--en:e3258ce8-->
[Por Que Vale a Pena Ter a Velocidade de um Professor Pré-Treinado]{.kicker}

<!--en:5dc9d79a-->
Comparar as seis sementes independentes de `distillation` de dois instantes contra o `MeanFlow` sem professor isola o efeito exato de substituir a velocidade marginal do professor $\hat{\mathbf{u}}_t(\mathbf{x}_t)$ por $\boldsymbol\epsilon - \mathbf{x}_0$:

<!--en:e65bc74c-->
| Método e orçamento de passos | Erro máx. nos pesos das modas (6 sementes) | Fração de desgarrados ($>3s$) | Dispersão intramoda | Conclusão central |

<!--en:e607fb1d-->
| **Dados reais da mistura** | $0.005$ (ruído amostral) | $1.1\%$ | **$0.474$** | *(Alvo verdadeiro)* |

<!--en:f3d8be69-->
| **Professor (50 passos de Euler)** | $0.003$ | $1.5\%$ | **$0.46$** | Acompanha de perto a distribuição dos dados |

<!--en:764444a3-->
| **Consistência ($s=0$), 1 salto** | $0.002$–$0.006$ | $1.9\%$–$2.1\%$ | **$0.453$–$0.463$** | Pesos e dispersão precisos em 1 passo |

<!--en:e482c9f9-->
| **Destilação ($s \le t$), 1 / 2 / 4 saltos** | $0.001$–$0.006$ (todas as sementes) | $2.0\% \to \mathbf{1.0\%}$ | **$0.45$–$0.47$** | Preserva dispersão e mapeamento determinístico |

<!--en:cf5191fe-->
| **MeanFlow (sem professor), 1 / 4 saltos** | $\le 0.007 \to$ até $\mathbf{0.02}$ | $\approx 4\% \to \approx 1\%$ | **$0.31$–$0.34 \to 0.35$–$0.39$** | **Contrai a dispersão das modas em $\approx 30\%$ (1 salto), $15$–$25\%$ (4 saltos)** |

<!--en:36470879-->
**Por que tangentes ruidosas no JVP contraem a dispersão:** quando $\boldsymbol\epsilon - \mathbf{x}_0$ conduz a tangente do JVP, a alta variância no termo de correção $(t - s)\,d\bar{\mathbf{u}}/dt$ faz o estudante subajustar a correção de curvatura — regredindo parcialmente a um passo largo de Euler que encolhe a variância das modas.

<!--en:182acf08-->
::: {.slide title="Destilando uma U-Net Estudante de Poucos Passos no Fashion-MNIST" layout="tight"}

<!--en:d93768c7-->
[Condicionamento de Intervalo Inicializado em Zero]{.kicker}

<!--en:97f31606-->
Para destilar a U-Net de velocidade de $1.2\text{M}$ parâmetros no Fashion-MNIST em um mapa de fluxo de dois instantes `UNetFlowMap`, inicializa-se o estudante como uma cópia exata do professor e injeta-se o intervalo de passo $t - s$ por meio de uma **camada linear inicializada em zero**:

<!--en:b94f7df2-->
::: {.slide title="Destilando uma U-Net Estudante de Poucos Passos no Fashion-MNIST (cont.)" layout="tight"}

<!--en:d93768c7-2-->
[Condicionamento de Intervalo Inicializado em Zero]{.kicker}

<!--en:52a70e40-->
- **Partida a quente na velocidade do professor:** como `self.gap` é inicializada em zero, $\bar{\mathbf{u}}_{\boldsymbol\theta}(\mathbf{x}_t, s, t) = \hat{\mathbf{u}}_{\textrm{teacher}}(\mathbf{x}_t, t)$ no passo $0$.

<!--en:69df9fb3-->
- **Âncora diagonal de 50% ($s = t$):** metade de cada minilote define $s = t$ (onde o alvo é simplesmente a velocidade instantânea do professor $\hat{\mathbf{u}}_{\textrm{teacher}}$) para que o estudante nunca esqueça o campo tangente enquanto aprende saltos longos $s < t$ ao longo de $5{,}000$ atualizações.

<!--en:9e3f80c5-->
::: {.slide title="Euler do Professor vs. Saltos do Estudante no Fashion-MNIST" layout="tight"}

<!--en:b5aa76d0-->
[Escalonamento da FD de 1 a 50 Avaliações]{.kicker}

<!--en:3962846e-->
Avaliar o professor ($1$ a $50$ passos de Euler) e dois estudantes destilados (`seed 2, 3` em $1, 2, 4$ saltos) em $1{,}000$ imagens de ruído compartilhadas revela um ganho expressivo em poucos passos:

<!--en:64785e68-->
- **1 avaliação:** Euler do professor colapsa na média cinzenta do conjunto de dados ($\mathrm{FD} \approx 160$), ao passo que 1 salto do estudante pontua **$\mathrm{FD} \approx 11.5$** ($14\times$ menor).

<!--en:e149c5d1-->
- **2 avaliações:** Euler do professor pontua $\mathrm{FD} \approx 80$, enquanto 2 saltos do estudante atingem **$\mathrm{FD} \approx 4.5$ a $5$** (superando 10 passos do professor em cerca de $7$).

<!--en:ab9f30bf-->
- **4 avaliações:** o estudante atinge **$\mathrm{FD} \approx 3.7$**, igualando 20 passos de Euler do professor ($3.5$ a $4$) e ficando a $1.4\times$ do professor de 50 passos ($2.6$).

<!--en:14e677c8-->
::: {.slide title="Preservação da Trajetória: Euler do Professor vs. Estudante"}

<!--en:3a98bc9d-->
[Comparando Professor de 50 Passos, Professor de 2 Passos e 1–2 Saltos do Estudante]{.kicker}

<!--en:c15b83d0-->
`UNetFlowMap` acompanha a EDO determinística do professor, de modo que cada coluna parte do mesmo ruído $\mathbf{z}_i$ e produz a **mesma peça**:

<!--en:7cc92fc9-->
- **Linha 1 vs. Linha 2 (professor com 50 vs. 2 passos de Euler):** dois passos de Euler produzem vultos borrados de baixo contraste que muitas vezes nem sequer definem a categoria correta de roupa.

<!--en:959aea82-->
- **Linha 3 vs. Linha 4 (estudante com 1 vs. 2 saltos):** mesmo um **único salto** (Linha 3) recupera a silhueta e o tom da peça do professor de 50 passos em quase todas as colunas; **dois saltos** (Linha 4) refinam bordas e texturas para qualidade próxima à do professor.

<!--en:a8767445-->
::: {.slide title="Destilação por Correspondência de Distribuições (DMD) e Críticos"}

<!--en:dca14e55-->
[Igualando Densidades Marginais em Vez de Trajetórias da EDO]{.kicker}

<!--en:bc57c726-->
- **Destilação por correspondência de distribuições (DMD; Yin et al., 2024):** readiciona ruído às amostras geradas em 1 passo $\mathbf{x}_t = (1-t)g_{\boldsymbol\theta}(\mathbf{z}) + t\boldsymbol\epsilon$ e segue a descida pela diferença de escores da KL reversa através dos níveis de ruído $t$.

<!--en:77e23247-->
- **Contrapartida frente aos mapas de fluxo:** adicionar um crítico adversário em imagens reais (ADD / DMD2) pode superar a FD do professor em 1 passo, mas abandona a bijeção determinística da trajetória da EDO $\mathbf{z} \leftrightarrow \mathbf{x}_0$.

<!--en:a5c4b78c-->
::: {.slide title="Teste de Conceitos: Mapas de Fluxo, MeanFlow e Bloqueio de Gradiente"}

<!--en:929b7671-->
[Teste de Conceitos]{.kicker}

<!--en:1a4350d9-->
Teste seu entendimento sobre identidades de mapas de fluxo e destilação em poucos passos:

<!--en:6177c482-->
1. **Verificando a identidade MeanFlow em gaussianas 1D:** para $x_0 \sim \mathcal{N}(2, 0.5^2)$ em $s = 0, t = 1$, obteve-se $\bar{u}(x, 0, 1) = 0.5x - 2$ e velocidade instantânea $u_1(x) = x - 2$. Pela identidade MeanFlow $\bar{u} = u_1 - (1 - 0)\frac{d}{dt}\bar{u}$, quanto deve valer a derivada total $\frac{d}{dt}\bar{u}(x_t, 0, t)$ em $t = 1$?

<!--en:d0546e71-->
2. **Por que os pesos das modas em dois passos enviesam para a moda mais pesada:** na mistura 2D com pesos $(0.5, 0.3, 0.2)$, por que 2 passos de Euler no campo de velocidade exato atribuem peso $0.64$ à moda 1 em vez de $0.50$?

<!--en:557b98b6-->
**Respostas:**

<!--en:ffb1ef36-->
1. Pela identidade MeanFlow, $\frac{d}{dt}\bar{u} = u_1(x) - \bar{u}(x, 0, 1) = (x - 2) - (0.5x - 2) = \mathbf{0.5\,x}$. (Diretamente: ao longo de uma trajetória $\bar{u}(x_t, 0, t) = (x_t - x_0)/t$, logo $\frac{d}{dt}\bar{u} = (u_t - \bar{u})/t = 0.5x$ em $t = 1$.)

<!--en:c15c69e6-->
2. Em $t = 1$, o primeiro meio-passo direciona todos os pontos para a média global dos dados $\mathbb{E}[\mathbf{x}_0] = (-0.5, -0.7)$, que fica espacialmente mais próxima da moda mais pesada $(-2.5, -1.5)$, empurrando massa extra para a bacia de atração da moda 1 em $t = 0.5$.

<!--en:951704c8-->
::: {.slide title="Teste de Conceitos: Mapas de Fluxo, MeanFlow e Bloqueio de Gradiente (cont.)"}

<!--en:929b7671-2-->
[Teste de Conceitos]{.kicker}

<!--en:96b8286c-->
3. **Preservando o pareamento ruído–imagem com 2 NFE:** entre um modelo de consistência ($s = 0$), um mapa de fluxo de dois instantes ($s \le t$) e um gerador de 1 passo destilado de forma adversária, qual modelo produz em 2 avaliações uma amostra que ainda é uma função puramente determinística do ruído inicial $\mathbf{z}$?

<!--en:23db34b8-->
**Resposta:**

<!--en:8f6ac6ae-->
3. **Apenas o mapa de fluxo de dois instantes ($\bar{\mathbf{u}}(\mathbf{x}_t, s, t)$):** ele compõe dois saltos determinísticos $\Phi_{0.5 \to 0}(\Phi_{1 \to 0.5}(\mathbf{z}))$ ao longo da mesma trajetória da EDO, enquanto modelos de consistência e geradores de 1 passo precisam injetar novo ruído aleatório $\boldsymbol\epsilon'$ em $t = 0.5$.

<!--en:2bd73df3-->
::: {.slide title="Resumo: Paradigmas de Geração em Poucos Passos"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:48593f33-->
| Método | Saída da rede e domínio | Requisito de treinamento | Mecanismo em múltiplos passos | Principal vantagem e limitação |

<!--en:e0c8e903-->
| **Solucionador EDO de Euler** | $\mathbf{u}_t(\mathbf{x}_t)$ instantânea | Regressão CFM padrão | $K$ passos tangentes | Colapsa em $\mathbb{E}[\mathbf{x}_0]$ para $K = 1$; exige $20$–$50$ NFE |

<!--en:3864e296-->
| **Reflow (Rectified Flow)** | $\mathbf{u}_t(\mathbf{x}_t)$ instantânea | Retreinar em pares do professor $(\hat{\mathbf{x}}_0, \mathbf{z})$ | Passos de Euler retificados | Retifica as cordas, mas herda os erros amostrais do professor |

<!--en:572a9391-->
| **Destilação de consistência** | Ponto final $\Phi_{t \to 0}(\mathbf{x}_t)$ ($s = 0$) | Professor pré-treinado + 1 JVP | Readição estocástica de ruído em $t'$ | Salto forte em 1 passo; o 2º passo requer ruído novo $\boldsymbol\epsilon'$ |

<!--en:25529e5c-->
| **Destilação de mapa de fluxo** | Velocidade média $\bar{\mathbf{u}}(\mathbf{x}_t, s, t)$ | Professor pré-treinado + 1 JVP | Saltos determinísticos $t \to r \to s$ | Preserva a dispersão das modas e a bijeção ruído–amostra ($2$ saltos $\approx 15$ passos de Euler) |

<!--en:bdb0ff6f-->
| **MeanFlow** | Velocidade média $\bar{\mathbf{u}}(\mathbf{x}_t, s, t)$ | Sem professor ($\boldsymbol\epsilon - \mathbf{x}_0$) + 1 JVP | Saltos determinísticos $t \to r \to s$ | Dispensa treinar professor, mas a tangente ruidosa contrai a dispersão |

<!--en:c5c2f7a5-->
| **DMD / Adversário (ADD)** | Gerador de 1 passo $g_{\boldsymbol\theta}(\mathbf{z})$ | Professor + escore falso / crítico | Readição de ruído se $>1$ passo | Pode igualar ou superar a FD do professor em 1 passo; perde a invertibilidade da EDO |
