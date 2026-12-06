<!--en:0962c676-->
# Amostragem por Integração

<!--en:86042f8f-->
Uma rede treinada ao longo de um caminho gaussiano prevê, em cada nível de ruído $t \in [0, 1]$, a velocidade marginal $\mathbf{u}_t(\mathbf{x})$ (ou, de forma equivalente, o escore $\nabla \log p_t(\mathbf{x})$). Por que integrar esse campo vetorial determinístico de trás para frente, de $\mathbf{x}_1 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ em $t = 1$ até $t = 0$, produz amostras distribuídas segundo $p_0$, com os pesos exatos das modas $0.5, 0.3, 0.2$ que cadeias de Langevin em nível fixo não conseguiam recuperar?

<!--en:a7f344f8-->
A garantia vem da *equação da continuidade* do transporte de probabilidade. Como cada nuvem gaussiana condicional $p_t(\mathbf{x} \mid \mathbf{x}_0)$ satisfaz a conservação de massa sob sua velocidade condicional, tomar a média sobre $p(\mathbf{x}_0)$ mostra que a densidade marginal $p_t$ é transportada pela velocidade média a posteriori $\mathbf{u}_t(\mathbf{x})$. :citet:`song2021score` formularam a amostragem determinística por meio dessa *EDO de fluxo de probabilidade*, enquanto :citet:`ho2020denoising` amostraram por meio de uma cadeia de Markov reversa estocástica; como mostraremos, cada passo ancestral do DDPM se decompõe em primeira ordem em um passo de Euler da EDO de fluxo de probabilidade mais um passo de Langevin no nível de ruído atual. Nesta seção deduzimos ambos os amostradores, expressamos a EDO em coordenadas $(\bar{\mathbf{x}}, \bar\sigma)$ independentes do caminho e comparamos as redes treinadas com o oráculo exato na mistura de três modas.

<!--en:ee3537de-->
Cada seção executa como um notebook independente, de modo que a célula abaixo reconstrói o que precisamos da :numref:`sec_diffusion-gaussian-paths`: a mistura de três modas e dois de seus caminhos, o caminho com preservação de variância (VP) e o caminho linear. Ela também define as médias a posteriori exatas $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$ da mistura em qualquer ponto e nível de ruído, que o código chama de `oracle`, como na seção anterior. Em seguida, treina novamente duas redes, uma para cada amostrador desta seção: um modelo de velocidade no caminho linear para o fluxo e um modelo de ruído no caminho VP para a cadeia do DDPM. A receita é a da seção anterior com metade dos passos, e vinte mil passos bastam. Para mostrar isso, a célula imprime a perda média de treinamento nos últimos mil passos, para comparação com os pisos da seção anterior, cerca de $4.9$ para a velocidade e $0.54$ para o ruído. Os dois treinamentos juntos levam cerca de um minuto em uma GPU.

<!--en:3322648f-->
Ambas as perdas estão em seus pisos: nenhuma das redes tem muito mais a aprender com a regressão. Quão perto elas chegam do oráculo onde realmente importa, nas amostras, é o assunto da última parte desta seção.

<!--en:f4c9350a-->
## Transporte de Massa de Probabilidade

<!--en:c111e835-->
Comecemos pelo efeito de um campo de velocidade sobre uma densidade. Considere uma nuvem de pontos distribuídos como $p_t$ e deixe cada ponto se mover por um curto intervalo com a velocidade $\mathbf{u}_t(\mathbf{x})$ em sua posição. Nenhum ponto é criado nem destruído, de modo que a densidade em $\mathbf{x}$ só pode variar pela massa que entra menos a massa que sai. A massa que atravessa uma pequena janela por unidade de tempo é a densidade multiplicada pela velocidade, $p_t \mathbf{u}_t$. O que esse fluxo carrega para fora de uma pequena caixa em torno de $\mathbf{x}$, em termos líquidos e por unidade de volume, é sua divergência $\nabla \cdot (p_t \mathbf{u}_t) = \sum_i \partial (p_t u_{t,i}) / \partial x_i$, e a densidade ali diminui exatamente a essa taxa. Esta é a *equação da continuidade* da mecânica dos fluidos:

<!--en:43d1a915-->
Quando uma densidade e um campo a satisfazem, pontos que seguem o campo mantêm a densidade do caminho em todos os instantes, para a frente ou para trás. Será que a velocidade marginal da :numref:`sec_diffusion-gaussian-paths` a satisfaz junto com $p_t$?

<!--en:6d8a6d00-->
Considere primeiro um único ponto limpo $\mathbf{x}_0$. Suas versões ruidosas formam a nuvem gaussiana $\mathcal{N}(\alpha_t \mathbf{x}_0, \sigma_t^2 \mathbf{I})$, e cada ponto da nuvem se move com a velocidade condicional $\dot\alpha_t \mathbf{x}_0 + \dot\sigma_t \boldsymbol\epsilon$, em que $\boldsymbol\epsilon = (\mathbf{x} - \alpha_t \mathbf{x}_0)/\sigma_t$ é o ruído que o colocou em $\mathbf{x}$. Esse campo, digamos $\mathbf{u}_t(\mathbf{x} \mid \mathbf{x}_0)$, move essa única nuvem corretamente: um ponto que conserva seu ruído $\boldsymbol\epsilon$ situa-se em $\alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon$ em todo instante, um sorteio da nuvem, de modo que a nuvem e seu campo satisfazem a equação da continuidade. A densidade marginal $p_t$ é a média das nuvens sobre os dados, e a equação é linear na densidade; logo, tomar a média das equações das nuvens fornece uma equação para $p_t$ com o fluxo médio de massa à direita. Pela regra de Bayes, $p(\mathbf{x}_0)\, p_t(\mathbf{x} \mid \mathbf{x}_0) = p_t(\mathbf{x})\, p(\mathbf{x}_0 \mid \mathbf{x}_t = \mathbf{x})$, de modo que esse fluxo vale

<!--en:bc73525b-->
A média a posteriori no termo central é exatamente como a velocidade marginal foi definida. Assim, a massa que todas as nuvens juntas transportam através de $\mathbf{x}$ é a densidade ali multiplicada pela velocidade marginal, e $p_t$ e $\mathbf{u}_t$ satisfazem a equação da continuidade. Os amostradores das seções seguintes apoiam-se nesse resultado. A :numref:`sec_mdl-flow-matching-transport` o demonstra com as hipóteses necessárias.

<!--en:3115aed0-->
Um leitor pode objetar que velocidades médias não produzem trajetórias médias, e a objeção procede. Os caminhos condicionais (retas, no caminho linear) passam por todos os pontos em todos os instantes e cruzam-se por toda parte, enquanto duas trajetórias de um mesmo campo jamais se encontram no mesmo instante, pois cada ponto tem apenas uma velocidade em um dado instante. Uma amostra que segue $\mathbf{u}_t$ não segue nenhum caminho condicional. A :numref:`fig_diffusion-crossing-paths` traça os dois tipos de curva para uma mistura de duas gaussianas em uma dimensão: o ruído destacado em laranja pertence a um ponto limpo na moda direita, mas sua trajetória termina na moda esquerda. O argumento acima nada afirma sobre trajetórias individuais; ele afirma que o campo reproduz a *densidade* em cada instante, e a densidade é tudo de que um amostrador precisa.

<!--en:90fccf45-->
![Caminhos condicionais e trajetórias no caminho linear, para uma mistura de duas gaussianas em uma dimensão. O tempo corre dos dados em $t = 0$ (base) até o ruído em $t = 1$ (topo), e o sombreamento representa a densidade $p_t$. (a) Os caminhos condicionais de nove pares formados por um ponto limpo $\mathbf{x}_0$ (cruz) e um ruído $\boldsymbol\epsilon$ (ponto) são retas que se cruzam. (b) As trajetórias do campo marginal $\mathbf{u}_t$ a partir dos mesmos nove ruídos nunca se encontram. O ruído laranja termina na moda direita ao longo de seu caminho condicional e na moda esquerda ao longo de sua trajetória.](../img/mdl-diffusion-crossing-paths.svg)

<!--en:d2dd39ce-->
Isso responde à nossa pergunta. Resolvido de forma exata, o fluxo não tem como errar os pesos das modas, porque conserva massa em cada instante: metade do ruído precisa terminar na moda de peso um meio. As cadeias de Langevin teriam mantido a distribuição de dados estacionária uma vez alcançada, mas nada as levava até lá através dos vales. A escada recozida atravessava os vales em seus níveis mais largos, onde o ruído os preenchia, mas cabia a nós adivinhar de quantos níveis e passos ela precisava. O fluxo parte de uma densidade conhecida, a gaussiana padrão, e a transporta até os dados com garantia teórica. Duas coisas ainda podem falhar: nossos passos apenas aproximam a solução, e nossa rede apenas aproxima o campo. O restante da seção mede ambas.

<!--en:86fa4127-->
O amostrador, portanto, sorteia $\mathbf{x}$ de $p_1 = \mathcal{N}(\mathbf{0}, \mathbf{I})$ e resolve a equação diferencial ordinária

<!--en:62728969-->
Em cada instante, sua solução é um sorteio de $p_t$ e, em $t = 0$, um sorteio dos dados. :citet:`song2021score` chamaram-na de *EDO de fluxo de probabilidade* (:numref:`sec_mdl-probability-flow-ode`). Nada aleatório acontece após a partida: toda a aleatoriedade de uma amostra reside em seu ponto inicial.

<!--en:8090c07d-->
## Método de Euler na EDO de Fluxo de Probabilidade

<!--en:5d08d962-->
Uma EDO é resolvida numericamente por muitos pequenos passos retos. O *método de Euler* (:numref:`sec_mdl-euler-runge-kutta`) divide o tempo de $1$ até $0$ em $K$ passos iguais e, em cada um, desloca o ponto contra a velocidade, $\mathbf{x} \leftarrow \mathbf{x} - \mathbf{u}_t(\mathbf{x})/K$ em $t = 1, 1 - 1/K, \ldots, 1/K$. De quantos passos o fluxo precisa? É difícil raciocinar diretamente sobre dados gerais, por isso partimos de dados que tornam a resposta óbvia e avançamos gradualmente, como fazem :citet:`Nakkiran.Bradley.Zhou.ea.2025`.

<!--en:95c35aa1-->
### De um Ponto à Média dos Dados

<!--en:4e3536d0-->
Suponha que os dados consistam em um único ponto $\mathbf{x}_0$. No caminho linear ($\alpha_t = 1 - t$, $\sigma_t = t$), um ponto $\mathbf{x}$ no instante $t$ carrega o ruído $\boldsymbol\epsilon = (\mathbf{x} - (1 - t)\mathbf{x}_0)/t$ e se move com velocidade $\boldsymbol\epsilon - \mathbf{x}_0 = (\mathbf{x} - \mathbf{x}_0)/t$. Toda trajetória é uma reta que converge para $\mathbf{x}_0$ com rapidez constante, e um único passo de Euler de tamanho um, $\mathbf{x} \leftarrow \mathbf{x} - \mathbf{u}_1(\mathbf{x}) = \mathbf{x}_0$, é exato. Com dois pontos de dados, o campo é a média ponderada a posteriori de dois campos retos desse tipo, e as trajetórias se curvam onde a distribuição a posteriori alterna de um ponto para o outro (:numref:`subsec_mdl-fm-two-point`).

<!--en:9efebc2a-->
Qualquer distribuição é uma mistura de massas pontuais, e suas trajetórias se curvam sempre que a distribuição a posteriori está indecisa. Em $t = 1$, ela está totalmente indecisa. Um ponto de puro ruído nada revela sobre o ponto limpo que o originou, de modo que a distribuição a posteriori coincide com a distribuição a priori e

<!--en:bfa66923-->
Um único passo de Euler de comprimento um envia, portanto, qualquer ponto inicial para a média dos dados. Para a nossa mistura, podemos prever o resultado antes de executar qualquer código: $0.5\,(-2.5, -1.5) + 0.3\,(2.5, -1.5) + 0.2\,(0, 2.5) = (-0.5, -0.7)$, um ponto entre as modas, a mais de quatro desvios padrão da moda mais próxima. Para observar o efeito de mais passos, executamos o método de Euler no campo exato da mistura sobre o caminho linear, `mix.velocity`, a partir de cinco pontos iniciais fixos — a origem e quatro pontos a distância $1.5$ dela — com um, dez e cem passos.

<!--en:29bfa2e1-->
A coluna de um passo confirma a previsão: as cinco partidas caem em $(-0.50, -0.70)$, onde não há dados. Dez passos já colocam cada partida dentro de uma moda, a cerca de $0.2$ de onde cem passos terminam, e sempre do lado interno, mais perto da média dos dados; passos largos retêm um resquício do erro de um único passo. Observe agora *qual* moda cada partida alcança. A origem, a partida abaixo dela e a partida à sua esquerda terminam todas na moda mais pesada, a partida à direita termina na moda da direita e a de cima, na moda superior. Eis a conservação de massa em ação: metade da gaussiana padrão precisa terminar na moda de peso um meio, de modo que essa moda captura a maior bacia de pontos iniciais, incluindo aqui o centro da gaussiana. Tampouco os pontos finais param nos centros das modas. A origem termina em $(-1.98, -1.30)$, a cerca de um desvio padrão do centro da moda. O fluxo é um mapa de ruído em dados, e cada ponto inicial produz sua própria amostra.

<!--en:b4103b81-->
### Coordenadas para Todo Caminho

<!--en:8f2bb8b1-->
Passos de Euler em $t$ dependem do caminho. No caminho VP, o nível de ruído ainda é $\sigma_t = 0.96$ em $t = 0.5$ e já caiu para $0.32$ em $t = 0.1$ (:numref:`sec_diffusion-gaussian-paths`): a primeira metade do tempo quase não remove ruído, e dois terços dele desaparecem nos dois quintos seguintes do tempo. Um passo em $t$ avança à taxa encontrada em seu início e, em uma curva assim, um passo longo erra feio (Exercício :exref:`ex_integration-coordinates`). O amostrador da biblioteca dá, por isso, seus passos em coordenadas nas quais todo caminho gaussiano tem a mesma forma. Divida o caminho por $\alpha_t$:

<!--en:d911a327-->
Nessas coordenadas, os dados mantêm sua escala e apenas o ruído cresce, de $\bar\sigma = 0$ nos dados até $\bar\sigma = \infty$ em ruído puro. Todo caminho se transforma no caminho com explosão de variância (VE) da :numref:`sec_diffusion-gaussian-paths`, o mesmo que a escada recozida percorreu de cima para baixo, e $\bar\sigma$ é seu nível de ruído. :citet:`Karras.Aittala.Aila.ea.2022` amostram todos os caminhos dessa maneira. Aqui a barra significa divisão por $\alpha_t$, e não o quadrado que representa em $\bar\alpha_t = \alpha_t^2$ do DDPM (:numref:`tab_diffusion-notation`). Ao longo de um caminho condicional, $\bar{\mathbf{x}}$ descreve uma reta em função de $\bar\sigma$ com inclinação $\boldsymbol\epsilon$. O campo marginal é a média a posteriori dessas inclinações, ou seja, a previsão de ruído:

<!--en:c97c14fa-->
Tomar a média a posteriori da primeira equação fornece $\bar{\mathbf{x}}_t = \hat{\mathbf{x}}_0 + \bar\sigma_t \hat{\boldsymbol\epsilon}$; assim, um passo de Euler de $\bar\sigma_t$ até $\bar\sigma_s$ escreve-se $\bar{\mathbf{x}}_s = \bar{\mathbf{x}}_t + (\bar\sigma_s - \bar\sigma_t)\hat{\boldsymbol\epsilon} = \hat{\mathbf{x}}_0 + \bar\sigma_s \hat{\boldsymbol\epsilon}$ e, multiplicado por $\alpha_s$,

<!--en:15fd5d90-->
Desse modo, um passo prevê o ponto limpo e o ruído e os posiciona no próximo nível. A :numref:`sec_diffusion-samplers` reencontrará essa atualização sob o nome DDIM. No caminho linear, ela coincide com o próprio passo de Euler em $t$, como se vê ao substituir $\mathbf{x}_t = (1 - t)\hat{\mathbf{x}}_0 + t\hat{\boldsymbol\epsilon}$ em $\mathbf{x}_t - (t - s)(\hat{\boldsymbol\epsilon} - \hat{\mathbf{x}}_0)$. Em outros caminhos trata-se de um método distinto e, para dados formados por um único ponto, ele é exato para qualquer tamanho de passo, onde o passo de Euler em $t$ sobre o cronograma VP acima passa longe (Exercício :exref:`ex_integration-coordinates`).

<!--en:df5a835b-->
`ode_sample` executa esses passos ao longo de uma lista de níveis $\bar\sigma$, calculada por `sigma_bars` a partir da grade do caminho em $t$. Em ruído puro, $\bar\sigma$ é infinito e $\bar{\mathbf{x}}$ é indefinido, mas o passo só precisa de $\hat{\mathbf{x}}_0$ e $\hat{\boldsymbol\epsilon}$, que o preditor calcula diretamente a partir do ruído, de modo que o primeiro passo parte de $\mathbf{x}$.

<!--en:e100c2ed-->
Um amostrador precisa de $\hat{\mathbf{x}}_0$ e $\hat{\boldsymbol\epsilon}$ em qualquer $(\alpha, \sigma)$, e `make_pred` converte uma rede treinada de qualquer tipo em tal preditor. Nesta seção, cada rede opera em seu próprio caminho, e `make_pred` apenas converte sua previsão no par. Seções posteriores executam uma rede na grade de outro caminho; nesse caso, `make_pred` primeiro encontra o instante no caminho da própria rede com a mesma log-SNR (por bisseção em `time_at`) e reescala o ponto para esse caminho. Um modelo de ruído tem um ponto cego. Em ruído puro, $\alpha = 0$, o ponto limpo $\hat{\mathbf{x}}_0 = (\mathbf{x} - \sigma\hat{\boldsymbol\epsilon})/\alpha$ é indefinido, de modo que um modelo de ruído não pode iniciar um amostrador no caminho linear; no caminho VP, $\alpha$ permanece positivo, cerca de $0.007$ em $t = 1$, e é ali que o utilizamos.

<!--en:fcd347d3-->
### O Campo Aprendido

<!--en:7d579c3a-->
Será que a rede de velocidade treinada se comporta como o campo exato, caindo na média dos dados após um passo e nas modas após dez? Executamo-na a partir de $2{,}000$ pontos iniciais gaussianos padrão com um, dez e cem passos de `ode_sample`. Duas linhas adicionais tornam os números fáceis de interpretar: $2{,}000$ sorteios dos próprios dados, os pontos cinzas do gráfico, e o oráculo executando os mesmos dez passos a partir das mesmas partidas. Por último, a célula compara `ode_sample` usando o oráculo contra o laço explícito de Euler com `mix.velocity`. No caminho linear, os dois dão passos idênticos e devem coincidir até erros de arredondamento.

<!--en:19ba1928-->
Um único passo colapsa todos os pontos iniciais sobre a média dos dados $\approx (-0.5, -0.7)$ (a menos de um pequeno erro de aproximação da rede de alguns centésimos em $t = 1$). Dez passos de Euler separam as três modas com pesos próximos de $0.5, 0.3, 0.2$, mas deixam $\approx 3\%$ de pontos desgarrados (contra $1.1\%$–$1.5\%$ nos dados verdadeiros) e estreitam ligeiramente a dispersão intramoda ($0.45$ contra $0.48$–$0.49$). Executar 10 passos de Euler com o `oracle` exato produz os mesmos pesos das modas (com diferença até $0.003$) e dispersão de $0.46$. O campo exato estreita as modas quase tanto quanto a rede, logo o estreitamento vem do solucionador. Os pontos desgarrados têm duas origens: o oráculo deixa $2\%$–$3\%$, mais do que os dados porém menos do que a rede, de modo que tanto o solucionador quanto a rede contribuem. Com 100 passos de Euler, a rede aprendida iguala a fração de desgarrados ($\approx 1.3\%$), a largura e os pesos das modas dos dados verdadeiros dentro do erro de Monte Carlo, enquanto `ode_sample` no oráculo exato coincide com o laço explícito de Euler até a precisão de ponto flutuante simples ($10^{-4}$).

<!--en:0dd21ccd-->
## A Cadeia Ancestral e a EDE Reversa

<!--en:134342a1-->
O DDPM amostra de maneira diferente. Ele executa a cadeia reversa da :numref:`fig_diffusion-forward-reverse`, um passo ruidoso por vez, de $t = 1$ até $t = 0$. Por que uma cadeia de passos ruidosos deveria funcionar, e como ela se relaciona com o fluxo?

<!--en:1292cc6b-->
### O Passo Ancestral

<!--en:6cde4c64-->
A reversão de um pequeno passo direto é quase gaussiana :cite:`sohl2015deep` e, dado o ponto limpo, é exatamente gaussiana. Para $s < t$, a regra de Bayes torna $q(\mathbf{x}_s \mid \mathbf{x}_t, \mathbf{x}_0)$ proporcional ao produto de duas gaussianas em $\mathbf{x}_s$, o passo direto $q(\mathbf{x}_t \mid \mathbf{x}_s)$ e a adição de ruído $q(\mathbf{x}_s \mid \mathbf{x}_0)$, resultando em uma gaussiana com média linear em $\mathbf{x}_t$ e $\mathbf{x}_0$. O passo de Ho et al. substitui $\mathbf{x}_0$ por $\hat{\mathbf{x}}_0$ nessa média e soma novo ruído com a variância $\beta = 1 - \alpha_t^2/\alpha_s^2$ adicionada pelo passo direto de $s$ para $t$. Ele é chamado *ancestral* porque cada $\mathbf{x}_s$ é sorteado dado seu ancestral $\mathbf{x}_t$, como na amostragem ancestral em modelos gráficos. No caminho VP, substituindo $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sigma_t \hat{\boldsymbol\epsilon})/\alpha_t$ e o escore $\nabla \log p_t = -\hat{\boldsymbol\epsilon}/\sigma_t$ na média e simplificando, o passo escreve-se

<!--en:24bff9d3-->
Trata-se de um novo amostrador ou do antigo acrescido de ruído? Vale expandir $1/\sqrt{1 - \beta} \approx 1 + \beta/2$ e manter os termos de primeira ordem em $\beta$, junto com o ruído $\sqrt\beta\, \mathbf{z}$. O passo então se divide em duas partes:

<!--en:5444b49e-->
O termo entre colchetes é o passo de Langevin $\mathbf{x} \leftarrow \mathbf{x} + \frac{h}{2} \nabla \log p + \sqrt{h}\, \boldsymbol\xi$ da :numref:`sec_diffusion-denoising` com tamanho de passo $h = \beta$ sobre a densidade $p_t$: ele mantém $p_t$ invariante e puxa pontos desviados de volta para ela. O segundo termo é um passo de Euler da EDO de fluxo de probabilidade de $t$ de volta para $s$. No caminho VP, a velocidade marginal é $\mathbf{u}_t = -\tfrac12 \beta(t)\, (\mathbf{x} + \nabla \log p_t)$: trata-se da identidade escore–velocidade da :numref:`sec_diffusion-gaussian-paths` com $\dot\alpha_t/\alpha_t = -\beta(t)/2$ e $\alpha_t^2 + \sigma_t^2 = 1$. Aqui $\beta(t) = 0.1 + 19.9\, t$ é a taxa do cronograma VP, e um passo curto satisfaz $\beta \approx \beta(t)\, (t - s)$. O passo de Euler de $t$ para $s$ desloca o ponto, portanto, em $-(t - s)\, \mathbf{u}_t = \tfrac12 \beta(t)\, (t - s)\, (\mathbf{x}_t + \nabla \log p_t) \approx \tfrac{\beta}{2} (\mathbf{x}_t + \nabla \log p_t)$, que é o segundo termo. Um passo ancestral é um passo de fluxo somado a uma correção de Langevin no nível de ruído atual. A cadeia faz o que a EDO faz, e sua metade de Langevin puxa os pontos de volta para $p_t$, podendo desfazer parte de um erro anterior; se isso ocorre na prática é medido na :numref:`sec_diffusion-samplers`, onde a :numref:`fig_diffusion-two-samplers` traça trajetórias determinísticas e ruidosas a partir dos mesmos pontos iniciais.

<!--en:12dbc865-->
### A EDE Reversa

<!--en:46c430fc-->
Em tempo contínuo, a reversão torna-se exata. Nenhum código nesta seção depende desse limite, mas os artigos escrevem seus amostradores nessa notação, de modo que vale apresentá-la brevemente. Uma *equação diferencial estocástica* (EDE) $d\mathbf{x} = \mathbf{f}(\mathbf{x}, t)\, dt + g(t)\, d\mathbf{W}$ é uma abreviação para o limite, quando $\Delta t \to 0$, dos passos

<!--en:65baf2b6-->
uma *deriva* determinística $\mathbf{f}$ somada a um ruído gaussiano cuja variância cresce proporcionalmente ao passo de tempo. A cadeia direta do DDPM é um passo desse tipo com $\Delta t = 1/T$, $\mathbf{f} = -\tfrac12 \beta(t)\, \mathbf{x}$ e $g^2 = \beta(t)$, pois $\sqrt{1 - \beta_k} \approx 1 - \beta_k/2$ e $\beta_k \approx \beta(t)\, \Delta t$. :citet:`Anderson.1982` mostrou que um processo assim é revertido, de $t = 1$ até $t = 0$, pelos passos $\mathbf{x} \leftarrow \mathbf{x} - [\mathbf{f} - g^2 \nabla \log p_t(\mathbf{x})]\, \Delta t + g \sqrt{\Delta t}\, \mathbf{z}$ no limite $\Delta t \to 0$: nesse limite, eles possuem as mesmas marginais $p_t$ do processo direto. Os artigos escrevem a reversão como uma EDE na qual o tempo corre para trás,

<!--en:82da04d9-->
em que $d\bar{\mathbf{W}}$ representa o novo ruído de cada passo reverso. Por que as duas equações compartilham as mesmas marginais? Seus passos reversos diferem por $\tfrac12 g^2 \nabla \log p_t\, \Delta t + g \sqrt{\Delta t}\, \mathbf{z}$, que é um passo de Langevin de tamanho $h = g^2 \Delta t$ sobre $p_t$, e um passo de Langevin mantém $p_t$ estacionária: a mesma decomposição do passo ancestral, agora em tempo contínuo. Para o caminho VP, a EDO à direita é $\mathbf{u}_t = -\tfrac12 \beta(t)\, (\mathbf{x} + \nabla \log p_t)$, a EDO de fluxo de probabilidade :eqref:`eq_diffusion-flow-ode` desse caminho. Os passos revertidos escrevem-se $\mathbf{x} + \tfrac12 \beta(t) \Delta t\, \mathbf{x} + \beta(t) \Delta t\, \nabla \log p_t + \sqrt{\beta(t) \Delta t}\, \mathbf{z}$, que coincide com o passo ancestral expandido com $\beta = \beta(t)\, \Delta t$: a cadeia ancestral é, em primeira ordem, a discretização mais simples da EDE reversa, o método de Euler–Maruyama (:numref:`sec_mdl-euler-maruyama`). Entre a EDO, que não adiciona ruído, e a EDE estende-se toda uma família de amostradores com as mesmas marginais: quanto mais ruído um amostrador injeta, mais forte é o termo de escore em sua deriva para puxar de volta o espalhamento extra (:numref:`sec_mdl-time-reversal`, :numref:`fig_mdl-dyn-lambda-family`).

<!--en:7cf3032f-->
`ancestral_sample` executa o passo exato, e não sua forma de primeira ordem, em qualquer caminho e com qualquer preditor `pred(x, alpha, sigma) -> (x0, eps)`. Ele avança para a média de $\mathbf{x}_s$ dados $\mathbf{x}_t$ e $\hat{\mathbf{x}}_0$, e soma ruído com a variância $\sigma_t^2 - (\alpha_t/\alpha_s)^2 \sigma_s^2$ do passo direto de $s$ para $t$, que vale $\beta$ no caminho VP.

<!--en:77c5d3dd-->
Executamos duzentos passos da cadeia com o modelo de ruído, a partir das mesmas $2{,}000$ partidas usadas no fluxo. Ho et al. usaram mil passos para imagens; no plano, duzentos são mais que suficientes.

<!--en:a12f50ed-->
A cadeia recupera as três modas com os pesos corretos, dentro do erro amostral de $2{,}000$ pontos, e sua fração de desgarrados permanece em torno de um por cento ou menos, como a do fluxo com cem passos.

<!--en:05668a05-->
## Amostras de Ambos os Amostradores

<!--en:33d87545-->
Até aqui, cada amostrador foi executado uma única vez sobre $2{,}000$ pontos, poucos demais para distinguir um erro da rede da sorte do sorteio. Comparamos agora a rede com o oráculo sob condições idênticas: $20{,}000$ pontos iniciais, duzentos passos ancestrais do modelo de ruído e cem passos de Euler do modelo de velocidade, cada qual repetido com `oracle` no lugar da rede a partir das mesmas partidas e, no caso da cadeia, com o mesmo ruído injetado. Qualquer diferença entre a linha da rede e a linha do oráculo deve-se exclusivamente à rede. Nesse tamanho amostral, o peso de uma moda tem erro padrão de cerca de $0.0035$. A célula também conta as partidas que a rede e o oráculo enviam para modas diferentes.

<!--en:294cc471-->
Em ambos os amostradores, a rede treinada e o oráculo exato enviam apenas $0.2\%$ a $0.5\%$ dos 20 000 pontos iniciais para modas diferentes, e cada peso de moda de uma execução com a rede fica a menos de $0.004$ de sua execução pareada com o oráculo (na ordem do erro padrão binomial $\approx 0.0035$). Ambos os amostradores também reproduzem a dispersão dos dados verdadeiros (com diferença até $0.01$) e a fração de desgarrados ($\approx 1.1\%$, a cauda gaussiana além de $3s$).

<!--en:04b63e24-->
Com 100–200 passos na mistura, a EDO determinística e a cadeia ancestral estocástica alcançam precisão distribucional praticamente idêntica. Elas diferem em suas propriedades estruturais: a EDO de fluxo de probabilidade define uma bijeção determinística e invertível entre o ruído $\mathbf{x}_1$ e os dados $\mathbf{x}_0$, viabilizando interpolação latente e avaliação exata de verossimilhança, enquanto a cadeia ancestral injeta ruído de Langevin capaz de amortecer erros de discretização ou de escore ao longo da trajetória (:numref:`sec_diffusion-samplers`). A :numref:`tab_diffusion_models` resume como os principais modelos generativos deste capítulo combinam um caminho, um alvo e um amostrador.

<!--en:7f7788bc-->
:Os modelos deste capítulo: o alvo e o caminho que treinam a rede, e o amostrador que produz dados.

<!--en:49e62904-->
| modelo | alvo e caminho | amostrador | onde |

<!--en:ba306d9b-->
| modelo de escore por remoção de ruído | o escore $-\boldsymbol\epsilon/\sigma$, em um único nível | dinâmica de Langevin | :numref:`sec_diffusion-denoising` |

<!--en:10c9ea6d-->
| rede de escore condicionada em ruído | o escore em cada nível de uma escada no caminho VE, ponderado por $\tilde\sigma^2$ | dinâmica de Langevin recozida | :numref:`sec_diffusion-gaussian-paths` |

<!--en:722fa829-->
| DDPM | $\boldsymbol\epsilon$ no caminho VP | a cadeia ancestral ou a EDO de fluxo de probabilidade | :numref:`sec_diffusion-gaussian-paths`, aqui |

<!--en:b4f11a93-->
| flow matching, fluxo retificado | $\boldsymbol\epsilon - \mathbf{x}_0$ no caminho linear | passos de Euler na EDO de fluxo de probabilidade | :numref:`sec_diffusion-gaussian-paths`, aqui |

<!--en:23f12ad9-->
| previsão de $\mathbf{v}$ | $\mathbf{v}$ no caminho cosseno | qualquer um dos dois | :numref:`sec_diffusion-gaussian-paths`, :numref:`sec_diffusion-design-space` |

<!--en:7a36f1cc-->
| EDM | o ponto limpo no caminho VE, reescalado por nível de ruído | um solucionador de segunda ordem da EDO de fluxo de probabilidade | :numref:`sec_diffusion-samplers`, :numref:`sec_diffusion-design-space` |

<!--en:c622172e-->
Na :numref:`sec_diffusion-images`, passamos de duas dimensões para imagens $28 \times 28$, em que nenhum oráculo exato está disponível e cada avaliação de função exige uma passagem direta por uma U-Net convolucional.

<!--en:30ac03ff-->
## Resumo

<!--en:5d8ea303-->
A velocidade marginal $\mathbf{u}_t(\mathbf{x}) = \mathbb{E}[\dot\alpha_t \mathbf{x}_0 + \dot\sigma_t \boldsymbol\epsilon \mid \mathbf{x}_t = \mathbf{x}]$ satisfaz a equação da continuidade $\partial_t p_t + \nabla \cdot (p_t \mathbf{u}_t) = 0$ junto com a densidade marginal $p_t$, de modo que integrar a EDO de fluxo de probabilidade $d\mathbf{x}/dt = \mathbf{u}_t(\mathbf{x})$ de $t = 1$ até $t = 0$ transporta $\mathcal{N}(\mathbf{0}, \mathbf{I})$ sobre $p_0$ preservando os pesos das modas. Embora um único passo de Euler de $t = 1$ até $t = 0$ colapse todos os pontos iniciais sobre a média dos dados $\mathbb{E}[\mathbf{x}_0]$, trabalhar nas coordenadas reescaladas $\bar{\mathbf{x}} = \mathbf{x}/\alpha_t$ e $\bar\sigma = \sigma_t/\alpha_t$ coloca todo caminho gaussiano na EDO comum $d\bar{\mathbf{x}}/d\bar\sigma = \hat{\boldsymbol\epsilon}$, cujo passo de Euler escreve-se $\mathbf{x}_s = \alpha_s \hat{\mathbf{x}}_0 + \sigma_s \hat{\boldsymbol\epsilon}$. Em primeira ordem na variância do passo $\beta$, o passo ancestral estocástico do DDPM decompõe-se nesse passo de Euler do fluxo de probabilidade mais um passo de Langevin sobre $p_t$, correspondendo a uma discretização de Euler–Maruyama da EDE em tempo reverso de Anderson.

<!--en:2294243a-->
## Exercícios

<!--en:0c014eac-->
1. **Um passo em dois sistemas de coordenadas.**
    1. No caminho linear, mostre que o passo $\mathbf{x}_s = \alpha_s \hat{\mathbf{x}}_0 + \sigma_s \hat{\boldsymbol\epsilon}$ é igual ao passo de Euler $\mathbf{x}_t - (t - s)\, \mathbf{u}_t(\mathbf{x}_t)$ em $t$.
    1. Suponha que os dados consistam no único ponto $\mathbf{x}_0 = \mathbf{0}$, em qualquer caminho gaussiano. Mostre que $\hat{\boldsymbol\epsilon} = \mathbf{x}/\sigma_t$, que a trajetória exata passando por $\mathbf{x}_t$ é $\mathbf{x}_s = (\sigma_s/\sigma_t)\, \mathbf{x}_t$ e que o passo do primeiro item a segue exatamente para todo $s < t$.
    1. No caminho VP, a velocidade marginal desses dados é $\mathbf{u}_t(\mathbf{x}) = (\dot\sigma_t/\sigma_t)\, \mathbf{x}$, com $d\sigma_t^2/dt = \beta(t)\, \alpha_t^2$ e $\beta(t) = 0.1 + 19.9\, t$. Dê um único passo de $t = 0.5$, em que $\alpha_t \approx 0.28$ e $\sigma_t \approx 0.96$, até $s = 0.1$, em que $\sigma_s \approx 0.32$. Por qual fator o passo de Euler em $t$ multiplica $\mathbf{x}$, e por qual fator deveria multiplicá-lo? O que isso sugere sobre as coordenadas nas quais um amostrador com poucos passos deve operar?
   :exlabel:`ex_integration-coordinates`

<!--en:ef6c7b02-->
1. **O passo ancestral em primeira ordem, para dados gaussianos.** ● Considere dados $\mathcal{N}(\mathbf{0}, v_0 \mathbf{I})$, de modo que no caminho VP tem-se $p_t = \mathcal{N}(\mathbf{0}, v_t \mathbf{I})$ com $v_t = \alpha_t^2 v_0 + \sigma_t^2$.
    1. Mostre que um passo ancestral :eqref:`eq_diffusion-ancestral-score` de $t$ para $s$ com o escore exato e $\beta = 1 - \alpha_t^2/\alpha_s^2$ leva $p_t$ em $\mathcal{N}\big(\mathbf{0}, (v_s + \delta)\mathbf{I}\big)$ com $\delta = \beta^2 (1/v_t - 1)/(1 - \beta)$.
    1. Para quais dados o passo é exato? A variância resultante é grande demais ou pequena demais para dados mais estreitos que a gaussiana padrão, como uma componente da mistura, $v_0 = 0.25$?
    1. Como muda o erro acumulado ao longo da cadeia quando a grade é refinada para o dobro de passos, cada um com cerca da metade do valor de $\beta$?
   :exlabel:`ex_gaussian-paths-ancestral-first-order`

<!--en:62048611-->
1. **Tamanho de passo e reversão gaussiana.** ● A cadeia ancestral usa transições gaussianas, justificadas para passos pequenos. Este exercício mede quão pequenos eles devem ser. Escreva $\sigma_{t|s}^2 = \sigma_t^2 - (\alpha_t/\alpha_s)^2 \sigma_s^2$ para a variância do passo direto de $s$ até $t > s$.
    1. Mostre que a reversão exata é a mistura $q(\mathbf{x}_s \mid \mathbf{x}_t) = \mathbb{E}_{\mathbf{x}_0 \mid \mathbf{x}_t}\big[q(\mathbf{x}_s \mid \mathbf{x}_t, \mathbf{x}_0)\big]$ e que sua covariância vale $\tau^2 \mathbf{I} + c^2\, \textrm{Cov}[\mathbf{x}_0 \mid \mathbf{x}_t]$, em que $\tau^2 = \sigma_{t|s}^2 \sigma_s^2/\sigma_t^2$ é a variância de $q(\mathbf{x}_s \mid \mathbf{x}_t, \mathbf{x}_0)$ e $c = \alpha_s \sigma_{t|s}^2/\sigma_t^2$ é o coeficiente de $\mathbf{x}_0$ em sua média.
    1. Suponha que os dados assumam $\pm 1$ com igual probabilidade em uma dimensão e seja $x_t = 0$. Mostre que a reversão é a mistura equiprovável de $\mathcal{N}(\pm c, \tau^2)$, que é bimodal exatamente quando $\zeta^2 = c^2/\tau^2$ excede um, e que $\zeta^2 = \alpha_s^2 \sigma_{t|s}^2 / (\sigma_t^2 \sigma_s^2)$. Como $\zeta$ diminui à medida que o passo $t - s$ é refinado?
    1. Avalie $\zeta$ no caminho VP de $t = 0.5$ até $s = 0.495$, $0.45$ e $0.3$, bem como para um único passo de $t = 0.3$ até $s = 0$. Quais reversões são bimodais? O que uma transição gaussiana com a média ótima produz em $x_t = 0$ no último caso, e o que ela deveria produzir?
   :exlabel:`ex_gaussian-paths-gaussian-reversal`

<!--en:b637d11e-->
1. [code] **Instante de comprometimento.** ● Em que ponto do caminho uma amostra escolhe sua moda? :citet:`Biroli.Bonnaire.deBortoli.ea.2024` medem isso por clonagem: parta de um ponto de $p_t$, execute duas cópias da cadeia reversa com ruídos independentes e registre se ambas terminam na mesma moda.
    1. Sorteie $2{,}000$ pontos limpos, adicione ruído até $\mathbf{x}_t$ no caminho VP para $t = 0.9, 0.7, 0.5, 0.4, 0.3, 0.2, 0.1$ e execute duas cópias de `ancestral_sample(pred_eps, x_t, vp, steps, t_start=t)` a partir de cada um com cerca de $200\, t$ passos. Trace a fração $\varphi(t)$ de pares cujos pontos finais têm a mesma média mais próxima. De qual valor $\varphi$ se aproxima quando $t \to 1$, e por quê?
    1. Seja $\Lambda$ o maior autovalor da covariância dos dados. Biroli et al. definem o instante de especiação por $\alpha_t^2 \Lambda = 1$, onde o sinal ao longo da direção principal dominante deixa de superar o ruído. Calcule-o para a mistura e compare-o com sua curva e com a escada de recozimento da :numref:`sec_diffusion-gaussian-paths`, cujos níveis mais largos definiam os pesos das modas. O Exercício :exref:`ex_mdl-flow-matching-transport-late-decisions` da :numref:`sec_mdl-flow-matching-transport` e o Exercício :exref:`ex_mdl-fokker-planck-probability-flow-mode-merging` da :numref:`sec_mdl-fokker-planck-probability-flow` desenvolvem a mesma questão para duas modas em uma dimensão.
   :exlabel:`ex_gaussian-paths-commitment-time`

<!--en:f35e681c-->
1. **Mesma razão, mesmo fluxo.** ● Considere dois caminhos gaussianos com coeficientes relacionados por $\alpha^B_t = c_t\, \alpha^A_t$ e $\sigma^B_t = c_t\, \sigma^A_t$ para uma função positiva suave $c_t$, de modo que ambos tenham a mesma log-SNR em todo instante.
    1. Mostre que $p^B_t(\mathbf{y}) = c_t^{-d}\, p^A_t(\mathbf{y}/c_t)$. Use a identidade escore–velocidade da :numref:`sec_diffusion-gaussian-paths`, $\mathbf{u}_t(\mathbf{x}) = (\dot\alpha_t/\alpha_t)\, \mathbf{x} - \big(\sigma_t \dot\sigma_t - \sigma_t^2 \dot\alpha_t/\alpha_t\big) \nabla \log p_t(\mathbf{x})$, para mostrar que $\mathbf{u}^B_t(\mathbf{y}) = (\dot c_t / c_t)\, \mathbf{y} + c_t\, \mathbf{u}^A_t(\mathbf{y}/c_t)$. Conclua que as trajetórias da EDO de fluxo de probabilidade relacionam-se por $\mathbf{y}_t = c_t\, \mathbf{x}_t$.
    1. Seja $\tau(t)$ crescente. Mostre que o caminho $p_{\tau(t)}$ é gerado pelo campo $\dot\tau(t)\, \mathbf{u}_{\tau(t)}$, com as mesmas trajetórias que $\mathbf{u}$.
    1. Encontre a mudança de tempo $\tau(t)$ para a qual o caminho cosseno $(\cos\frac{\pi\tau}{2}, \sin\frac{\pi\tau}{2})$ no instante $\tau(t)$ tem a mesma log-SNR do caminho linear no instante $t$, e mostre que $c_t = 1/\sqrt{(1 - t)^2 + t^2}$. Em que ponto do caminho o reescalonamento é maior?
    1. O que a EDO de fluxo de probabilidade do caminho cosseno faz com dados distribuídos como $\mathcal{N}(\mathbf{0}, \mathbf{I})$, e por quê? E o que faz a do caminho linear com os mesmos dados?
   :exlabel:`ex_gaussian-paths-same-ratio-same-flow`

<!--en:709ed053-->
[Discussões](https://d2l.discourse.group/t/36889)

<!--en:b17891ec-->
Integração em Tempo Reverso: EDOs e Cadeias Ancestrais<br>**equação da continuidade · EDO de fluxo de probabilidade · passos de Euler e média dos dados · coordenadas independentes do caminho · cadeia ancestral e EDE reversa**

<!--en:acdd0d69-->
::: {.slide title="Por Que Seguir um Campo de Velocidade Recupera os Pesos das Modas"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:28a851ed-->
- **Falha de Langevin em nível fixo:** escores locais $\nabla\log p(\mathbf{x})$ mantêm $p$ estacionária depois de atingida, mas oferecem fluxo global nulo através dos vales de $10\text{--}12$ nats que separam as modas.

<!--en:e9eb191e-->
- **Transporte contínuo a partir de uma distribuição a priori conhecida:** a integração em tempo reverso transporta continuamente uma distribuição a priori conhecida $p_1 = \mathcal{N}(\mathbf{0}, \mathbf{I})$ ao longo de $p_t$ até $p_0$.

<!--en:d51d7799-->
- **Conservação de massa de probabilidade:** como nenhuma trajetória é criada ou destruída, a fração de partidas gaussianas que aterrissa na moda $k$ é igual a $\pi_k$.

<!--en:98b92a54-->
::: {.slide title="Os Dois Preditores Treinados e o Oráculo Exato"}

<!--en:5e7332f1-->
[Configuração Experimental]{.kicker}

<!--en:29220287-->
Para separar o erro de discretização do erro de aproximação da rede neural, avaliam-se dois modelos treinados `TimeMLP(256, 3)` contra o `oracle` exato da mistura:

<!--en:78aeab7a-->
- **Rede de velocidade no caminho linear (`ema_v`):** treinada em $\boldsymbol\epsilon - \mathbf{x}_0$ ao longo de $\mathbf{x}_t = (1 - t)\mathbf{x}_0 + t\boldsymbol\epsilon$; atinge o piso teórico de velocidade ($\approx 4.91$).

<!--en:e7103092-->
- **Rede de ruído no caminho VP (`ema_eps`):** treinada em $\boldsymbol\epsilon$ ao longo do cronograma com preservação de variância; atinge o piso teórico de ruído ($\approx 0.54$).

<!--en:578bde99-->
- **Oráculo a posteriori exato (`oracle`):** avalia em forma fechada as médias a posteriori $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$ da mistura em qualquer $(\mathbf{x}, \alpha_t, \sigma_t)$.

<!--en:81bee7cd-->
::: {.slide title="Conservação de Massa e a Equação da Continuidade"}

<!--en:5ebecffe-->
[Transporte de Probabilidade]{.kicker}

<!--en:18c20a3a-->
- **Vetor de fluxo de massa $\mathbf{J}_t = p_t(\mathbf{x})\mathbf{u}_t(\mathbf{x})$:** mede a massa de probabilidade que atravessa uma superfície unitária por unidade de tempo; o negativo de sua divergência é a taxa de crescimento da densidade.

<!--en:8cd80059-->
- **Teorema de transporte marginal exato:** se $(p_t, \mathbf{u}_t)$ satisfazem a equação da continuidade, partículas que partem de $\mathbf{x}_1 \sim p_1$ e evoluem via $d\mathbf{x}/dt = \mathbf{u}_t(\mathbf{x})$ possuem densidade marginal exata $\mathbf{x}_t \sim p_t$ para todo $t \in [0, 1]$.

<!--en:5a7e8b25-->
::: {.slide title="Demonstração: A Velocidade Marginal Satisfaz a Continuidade"}

<!--en:bd547dcc-->
[Das Nuvens Condicionais à Densidade Marginal]{.kicker}

<!--en:5476d0df-->
- **Passo 1: conservação condicional:** para cada $\mathbf{x}_0$ fixo, a nuvem gaussiana $p_t(\mathbf{x} \mid \mathbf{x}_0)$ satisfaz $\partial_t p_t(\mathbf{x} \mid \mathbf{x}_0) = -\nabla \cdot \big(p_t(\mathbf{x} \mid \mathbf{x}_0)\mathbf{u}_t(\mathbf{x} \mid \mathbf{x}_0)\big)$.

<!--en:12a5ca55-->
- **Passo 2: média via regra de Bayes:** usar $p(\mathbf{x}_0)p_t(\mathbf{x} \mid \mathbf{x}_0) = p_t(\mathbf{x})p(\mathbf{x}_0 \mid \mathbf{x}_t = \mathbf{x})$ coloca $p_t(\mathbf{x})$ em evidência fora da esperança, resultando em $\partial_t p_t = -\nabla \cdot (p_t\mathbf{u}_t)$ por linearidade.

<!--en:c0ff42dd-->
::: {.slide title="Por Que Trajetórias da EDO Nunca Cruzam Retas Condicionais"}

<!--en:239731d1-->
[Geometria da EDO de Fluxo de Probabilidade]{.kicker}

<!--en:d7717dce-->
- **Retas condicionais se cruzam por toda parte:** cordas retas $\mathbf{x}_t = (1-t)\mathbf{x}_0 + t\boldsymbol\epsilon$ vindas de diferentes modas se interceptam em todo $\mathbb{R}^d \times (0, 1)$.

<!--en:9da3e09a-->
- **Trajetórias marginais da EDO nunca se interceptam:** como $\mathbf{u}_t(\mathbf{x})$ atribui um único vetor de velocidade a cada $(\mathbf{x}, t)$, a unicidade de Picard–Lindelöf curva as trajetórias em torno das interseções, formando uma bijeção suave $\mathcal{N}(\mathbf{0}, \mathbf{I}) \leftrightarrow p_0$.

<!--en:fc540905-->
::: {.slide title="Método de Euler e o Colapso na Média em um Único Passo"}

<!--en:f8432f18-->
[Discretizando a EDO de Fluxo de Probabilidade]{.kicker}

<!--en:183fe896-->
- **Discretização de Euler:** $\mathbf{x}_{t_{k-1}} = \mathbf{x}_{t_k} - \frac{1}{K}\mathbf{u}_{t_k}(\mathbf{x}_{t_k})$ ao longo de $K$ passos.

<!--en:c60ce480-->
- **Por que $K = 1$ colapsa em dados gerais:** em $t = 1$, $\mathbf{x}_1 = \boldsymbol\epsilon$ é independente de $\mathbf{x}_0$, de modo que a média a posteriori é a média global dos dados $\mathbb{E}[\mathbf{x}_0]$ e um único salto de Euler envia **todo ponto inicial** para $\mathbb{E}[\mathbf{x}_0] = (-0.50, -0.70)$.

<!--en:ab9a783f-->
::: {.slide title="Traçando Cinco Pontos Iniciais sob 1, 10 e 100 Passos de Euler"}

<!--en:c3906c83-->
[Trajetórias no Campo Exato de Velocidade]{.kicker}

<!--en:fc7bd0f5-->
Integrar o campo exato da mistura `mix.velocity` a partir de cinco pontos iniciais fixos, a origem $(0, 0)$ e $(\pm 1.5, 0), (0, \pm 1.5)$, ilustra como a curvatura em múltiplos passos particiona a distribuição a priori:

<!--en:5ffa2c6d-->
- **1 passo:** todas as cinco partidas colapsam de forma idêntica sobre $\mathbb{E}[\mathbf{x}_0] = (-0.50, -0.70)$, no vale vazio entre as modas.

<!--en:cc9c734c-->
- **10 vs. 100 passos:** com 10 passos, toda trajetória já se comprometeu com uma moda (a $\approx 0.2$ de seu ponto final de 100 passos, ligeiramente deslocada em direção à média global).

<!--en:8f664d33-->
- **Bacias de atração que conservam massa:** três das cinco partidas (incluindo a origem) fluem para a moda mais pesada ($\pi_1 = 0.5$ em $(-2.5, -1.5)$), enquanto $(1.5, 0)$ flui para a moda 2 e $(0, 1.5)$ para a moda 3.

<!--en:d7075b8c-->
::: {.slide title="Coordenadas Independentes do Caminho: Reescalando por α_t"}

<!--en:8278fb79-->
[Unificando a Integração da EDO entre Cronogramas]{.kicker}

<!--en:ba7a3e65-->
- **Coordenadas VE universais (Karras et al., 2022):** dividir $\mathbf{x}_t$ por $\alpha_t$ com razão de ruído $\bar\sigma_t = \sigma_t/\alpha_t = e^{-\lambda_t/2}$ absorve a deriva linear, de modo que todo caminho obedece a $d\bar{\mathbf{x}}/d\bar\sigma = \hat{\boldsymbol\epsilon}$.

<!--en:23682afb-->
- **Atualização de Euler independente do caminho (= DDIM em $\eta = 0$):** avançar de $\bar\sigma_t$ para $\bar\sigma_s$ e multiplicar por $\alpha_s$ produz $\mathbf{x}_s = \alpha_s\hat{\mathbf{x}}_0 + \sigma_s\hat{\boldsymbol\epsilon}$.

<!--en:beb70719-->
::: {.slide title="Implementando Amostragem da EDO Independente do Caminho"}

<!--en:9e22d402-->
[Preditor Universal e Laço de Euler]{.kicker}

<!--en:f9e034f5-->
Combinar `make_pred` (que mapeia qualquer saída de rede em $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$ com log-SNR pareada) com `ode_sample` permite que qualquer solucionador integre qualquer modelo treinado em qualquer cronograma:

<!--en:e33a1273-->
- **Tratando ruído puro ($\alpha_1 = 0, \bar\sigma_1 = \infty$):** em $t = 1$ no caminho linear, $\bar{\mathbf{x}} = \mathbf{x}/\alpha_t$ é infinito, mas a atualização $\mathbf{x}_s = \alpha_s\hat{\mathbf{x}}_0 + \sigma_s\hat{\boldsymbol\epsilon}$ só precisa de $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$ avaliados em $(\mathbf{x}_1, \alpha_1 = 0, \sigma_1 = 1)$.

<!--en:9ba36eb3-->
- **Por que modelos de ruído exigem $\alpha_1 > 0$:** como `'eps'` recupera $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sigma_t\hat{\boldsymbol\epsilon})/\alpha_t$, ele não pode partir de $\alpha_1 = 0$; no caminho VP, $\alpha_1 \approx 0.007 > 0$.

<!--en:0f6ba40c-->
- **Equivalência no caminho linear:** substituir $\alpha_s = 1 - s$ e $\sigma_s = s$ resulta em $\mathbf{x}_s = (1 - s)\hat{\mathbf{x}}_0 + s\hat{\boldsymbol\epsilon} = \mathbf{x}_t - (t - s)(\hat{\boldsymbol\epsilon} - \hat{\mathbf{x}}_0)$, idêntico ao Euler explícito em $t$.

<!--en:434a9f80-->
- **Exatidão em dados de 1 ponto:** diferentemente de Euler em $t$ no caminho VP, $\mathbf{x}_s = \alpha_s\hat{\mathbf{x}}_0 + \sigma_s\hat{\boldsymbol\epsilon}$ integra dados de um único ponto com erro zero de discretização para qualquer tamanho de passo.

<!--en:0cf4e516-->
::: {.slide title="Amostrando o Campo de Velocidade Aprendido em 1, 10 e 100 Passos"}

<!--en:4c78025d-->
[Convergência Empírica da EDO]{.kicker}

<!--en:2ca2669f-->
Executar `ode_sample` na rede treinada de velocidade linear `ema_v` a partir de $2{,}000$ partidas gaussianas mostra como o erro de discretização desaparece à medida que $K$ cresce:

<!--en:31673eb0-->
::: {.slide title="Separando o Erro de Discretização do Erro da Rede"}

<!--en:a90dec1f-->
[Analisando as Execuções de 10 Passos vs. 100 Passos]{.kicker}

<!--en:07c50e5b-->
- **10 passos de Euler (MLP treinado vs. oráculo exato):** ambos estreitam a dispersão intramoda ($0.45$ e $0.46$ vs. $0.48\text{--}0.49$ nos dados), logo o estreitamento vem da discretização do solucionador, e não de erro da rede. Os pontos desgarrados sobem para $\approx 3\%$ (rede) e $2\text{--}3\%$ (oráculo), ante $1.1\text{--}1.5\%$ nos dados.

<!--en:47e7cf2d-->
- **100 passos de Euler:** reproduz os pesos das modas dentro do erro amostral, sua dispersão ($0.48$) e sua fração de desgarrados ($\approx 1.3\%$).

<!--en:9d392751-->
::: {.slide title="Amostragem Ancestral do DDPM: Decomposição de Primeira Ordem"}

<!--en:29f6544b-->
[Cadeia de Markov Reversa Estocástica]{.kicker}

<!--en:bd265ff0-->
- **Expansão de primeira ordem ($1/\sqrt{1-\beta} \approx 1 + \beta/2$):** separar a deriva do passo reverso do DDPM revela duas atualizações simultâneas.

<!--en:32226540-->
- **Intuição estrutural:** cada passo ancestral equivale a **1 passo de Euler da EDO de fluxo de probabilidade** (transportando $p_t \to p_s$) mais **1 passo MCMC de Langevin** (amortecendo erros de deriva).

<!--en:72ff9031-->
::: {.slide title="Tempo Contínuo: EDE Reversa vs. EDO de Fluxo de Probabilidade"}

<!--en:858e602e-->
[Teorema de Reversão Temporal de Anderson (1982)]{.kicker}

<!--en:a36fd7ae-->
- **EDE em tempo reverso (estocástica):** discretizada pela cadeia ancestral do DDPM; novo ruído browniano $g(t)\,d\bar{\mathbf{W}}$ mistura continuamente as trajetórias e amortece erros no escore.

<!--en:70b7777f-->
- **EDO de fluxo de probabilidade (determinística):** elimina $g\,d\bar{\mathbf{W}}$ e reduz pela metade o termo de escore ($g^2 \to \frac{1}{2}g^2$) para definir uma bijeção invertível $\mathbf{x}_1 \leftrightarrow \mathbf{x}_0$ com exatamente as mesmas marginais $p_t(\mathbf{x})$.

<!--en:98e69a0e-->
::: {.slide title="Comparação Pareada: 20 000 Pontos Iniciais vs. Oráculo Exato"}

<!--en:f8a88645-->
[Cadeia Ancestral vs. EDO de Fluxo de Probabilidade]{.kicker}

<!--en:d2bf15aa-->
Executam-se $200$ passos ancestrais (`ema_eps` em VP) e $100$ passos de Euler da EDO (`ema_v` no linear) a partir de $20{,}000$ partidas gaussianas compartilhadas $\mathbf{x}_1$, pareadas com execuções do `oracle` exato usando pontos iniciais e ruído injetado idênticos:

<!--en:bf6d6c11-->
::: {.slide title="Comparando Amostradores de EDO e Ancestrais na Mistura"}

<!--en:5c0bad45-->
[Interpretando o Experimento de 20 000 Amostras]{.kicker}

<!--en:fbc777c4-->
Com $N = 20{,}000$ amostras, o erro padrão binomial no peso de uma moda é $\sqrt{w(1-w)/N} \approx 0.0035$, permitindo um teste rigoroso de precisão distribucional:

<!--en:61dff380-->
- **Discordância de moda abaixo de 1% em relação ao oráculo exato:** para $99.5\%$ a $99.8\%$ dos $20{,}000$ pontos iniciais, a rede neural treinada e a média a posteriori analítica exata enviam a trajetória para **exatamente a mesma moda**.

<!--en:bfbca854-->
- **Pesos das modas dentro do ruído amostral:** tanto a cadeia ancestral de 200 passos quanto a EDO de Euler de 100 passos igualam os pesos das modas do oráculo dentro de $\le 0.004$ ($\approx 1\,\mathrm{SE}$), a dispersão intramoda dentro de $0.01$ e a fração de desgarrados ($\approx 1.1\%$).

<!--en:37500ae2-->
- **Mapa determinístico vs. correção estocástica:** a EDO mapeia cada $\mathbf{x}_1$ inicial deterministicamente em um único $\mathbf{x}_0$ (viabilizando inversão e interpolação latente na §{sec_diffusion-samplers}), enquanto a cadeia ancestral injeta ruído de Langevin a cada passo.

<!--en:aef88098-->
::: {.slide title="Síntese: Os Modelos Generativos do Capítulo §{num:chap_diffusion}"}

<!--en:52fa418b-->
[Unificando Caminho, Alvo e Amostrador]{.kicker}

<!--en:0d4afdef-->
Todo modelo de difusão e de flow matching na literatura é especificado por três escolhas modulares — um caminho direto, um alvo de regressão e um integrador reverso:

<!--en:ffcd8459-->
| Família de modelos | Caminho direto | Alvo de treinamento | Amostrador reverso | Seção do capítulo |

<!--en:aad6e6bc-->
| **DSM em nível único** | Borramento fixo $\mathbf{x}_0 + \sigma\boldsymbol\epsilon$ | Escore $-\boldsymbol\epsilon/\sigma$ | MCMC de Langevin em $\sigma$ fixo | §{sec_diffusion-denoising} |

<!--en:93922094-->
| **NCSN** (Song e Ermon, 2019) | Escada geométrica VE $\tilde\sigma_i$ | Escore $-\boldsymbol\epsilon/\tilde\sigma_i$ (peso $\tilde\sigma_i^2$) | Escada de Langevin recozida | §{sec_diffusion-gaussian-paths} |

<!--en:b77bb6a7-->
| **DDPM** (Ho et al., 2020) | VP com $\beta$ linear ($\alpha_t^2 + \sigma_t^2 = 1$) | Ruído $\boldsymbol\epsilon$ | Cadeia ancestral (EDE reversa) | §{sec_diffusion-gaussian-paths}–§{num:sec_diffusion-integration} |

<!--en:8c841b56-->
| **Flow matching / fluxo retificado** | Linear $(1 - t)\mathbf{x}_0 + t\boldsymbol\epsilon$ | Velocidade $\boldsymbol\epsilon - \mathbf{x}_0$ | Euler / Heun na EDO de fluxo | §{sec_diffusion-gaussian-paths}–§{num:sec_diffusion-samplers} |

<!--en:e0f5b193-->
| **Previsão de $\mathbf{v}$** (Salimans e Ho) | VP cosseno ($\cos\frac{\pi t}{2}, \sin\frac{\pi t}{2}$) | Velocidade angular $\mathbf{v} = \alpha_t\boldsymbol\epsilon - \sigma_t\mathbf{x}_0$ | Amostrador de EDO ou ancestral | §{sec_diffusion-gaussian-paths}, §{sec_diffusion-design-space} |

<!--en:9174e2c5-->
| **EDM** (Karras et al., 2022) | Coordenadas VE $\bar{\mathbf{x}} = \mathbf{x}_0 + \bar\sigma\boldsymbol\epsilon$ | Ponto limpo pré-condicionado $\hat{\mathbf{x}}_0$ | Heun de segunda ordem em grade $\bar\sigma^{1/\rho}$ | §{sec_diffusion-samplers}–§{num:sec_diffusion-design-space} |

<!--en:c2d81b72-->
::: {.slide title="Teste de Conceitos: Transporte, Passos de Euler e Divisão da EDE"}

<!--en:929b7671-->
[Teste de Conceitos]{.kicker}

<!--en:99f18c36-->
Teste sua compreensão da integração em tempo reverso e da mecânica dos amostradores:

<!--en:763156f3-->
1. **Passo único de Euler a partir de ruído puro:** na mistura de três modas com médias $(-2.5, -1.5)$, $(2.5, -1.5)$, $(0, 2.5)$ e pesos $(0.5, 0.3, 0.2)$, para onde um único passo de Euler $\mathbf{x}_0 = \mathbf{x}_1 - \mathbf{u}_1(\mathbf{x}_1)$ envia qualquer ponto inicial $\mathbf{x}_1$?

<!--en:277552ed-->
2. **Amplificação de erro perto de ruído puro:** no caminho linear, $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - t\hat{\boldsymbol\epsilon})/(1 - t)$. Se um preditor de ruído $\hat{\boldsymbol\epsilon}$ apresenta erro $\boldsymbol\delta$ em $t = 0.95$, qual é o tamanho do erro resultante na velocidade $\mathbf{u}_t = \hat{\boldsymbol\epsilon} - \hat{\mathbf{x}}_0$?

<!--en:e37075dc-->
3. **Por que a EDE reversa e a EDO de fluxo compartilham marginais:** por qual termo diferem os passos reversos da EDE reversa e da EDO de fluxo de probabilidade, e por que esse termo mantém $p_t$ inalterada?

<!--en:557b98b6-->
**Respostas:**

<!--en:a0401291-->
1. Como $\mathbf{u}_1(\mathbf{x}_1) = \mathbf{x}_1 - \mathbb{E}[\mathbf{x}_0]$, todo ponto inicial $\mathbf{x}_1$ colapsa sobre a média global dos dados $\mathbb{E}[\mathbf{x}_0] = 0.5(-2.5, -1.5) + 0.3(2.5, -1.5) + 0.2(0, 2.5) = \mathbf{(-0.50, -0.70)}$.

<!--en:1cd57152-->
2. Como $\mathbf{u}_t = (\hat{\boldsymbol\epsilon} - \mathbf{x}_t)/(1 - t)$, um erro $\boldsymbol\delta$ em $\hat{\boldsymbol\epsilon}$ é amplificado por $1/(1 - t) = 1/0.05 = \mathbf{20\times}$ ($\mathbf{20\,\boldsymbol\delta}$) e diverge em $t = 1$ ($\alpha_1 = 0$).

<!--en:e3350239-->
3. Seus passos reversos diferem por $\frac{1}{2}g(t)^2\nabla \log p_t(\mathbf{x})\,\Delta t + g(t)\sqrt{\Delta t}\,\mathbf{z}$, que é um **passo de Langevin** infinitesimal de tamanho $h = g(t)^2\Delta t$ cuja distribuição estacionária é $p_t$.

<!--en:4ef7ab1b-->
::: {.slide title="Resumo: Mecânica da Integração em Tempo Reverso"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:90706fd0-->
| Conceito / amostrador | Equação matemática | Garantia estrutural | Comportamento prático |

<!--en:1768ccc8-->
| **Equação da continuidade** | $\partial_t p_t = -\nabla \cdot (p_t \mathbf{u}_t)$ | Conserva a massa total de probabilidade | Garante que $\mathbf{u}_t = \mathbb{E}[\dot{\mathbf{x}}_t \mid \mathbf{x}_t]$ recupere os pesos exatos das modas |

<!--en:b5b44c7a-->
| **EDO de fluxo de probabilidade** | $d\mathbf{x}/dt = \mathbf{u}_t(\mathbf{x})$ ($t: 1 \to 0$) | Bijeção determinística suave $\mathbf{x}_1 \leftrightarrow \mathbf{x}_0$ | Amostras reprodutíveis, códigos latentes, verossimilhanças exatas |

<!--en:c9604a8b-->
| **Colapso de Euler em 1 passo** | $\mathbf{x}_1 - \mathbf{u}_1(\mathbf{x}_1) = \mathbb{E}[\mathbf{x}_0]$ | A tangente em $t = 1$ aponta para a média a priori | Colapsa todas as partidas em $\mathbb{E}[\mathbf{x}_0]$; caminhos curvos exigem $\ge 10$ passos |

<!--en:2733e331-->
| **Coordenadas VE reescaladas** | $\bar{\mathbf{x}} = \mathbf{x}/\alpha_t, \;\bar\sigma = \sigma_t/\alpha_t$ | $d\bar{\mathbf{x}}/d\bar\sigma = \hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}, \bar\sigma)$ em qualquer caminho | Passo de Euler $\mathbf{x}_s = \alpha_s\hat{\mathbf{x}}_0 + \sigma_s\hat{\boldsymbol\epsilon}$ (= DDIM em $\eta = 0$) |

<!--en:e223fbf7-->
| **Passo ancestral do DDPM** | $\frac{\mathbf{x}_t + \beta\nabla \log p_t}{\sqrt{1-\beta}} + \sqrt{\beta}\mathbf{z}$ | $= \text{Flow ODE Euler step} + \text{Langevin step}$ | Discretiza a EDE reversa de Anderson; amortece erros de deriva |
