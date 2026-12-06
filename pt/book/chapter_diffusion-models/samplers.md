<!--en:158dbceb-->
# Amostradores, Inversão e Edição

<!--en:acaeef46-->
Cada passo de um amostrador de difusão avalia uma vez a rede de escore ou de velocidade, de modo que o custo computacional para gerar uma imagem cresce linearmente com o número de passos. Na :numref:`sec_diffusion-images`, 50 passos de Euler da EDO de fluxo de probabilidade aproximaram-se da distância de Fréchet (FD) da cadeia ancestral de 1000 passos por um vigésimo do custo. Como a regressão de treinamento da :numref:`sec_diffusion-gaussian-paths` depende apenas das distribuições marginais de $\mathbf{x}_t$ em instantes isolados $t$, e não de distribuições conjuntas em múltiplos passos, uma única rede treinada sustenta uma família contínua de processos reversos estocásticos e determinísticos :cite:`Song.Meng.Ermon.2020`.

<!--en:78243f30-->
Nesta seção deduzimos a família do *modelo implícito de difusão com remoção de ruído* (DDIM), mostramos que seu membro determinístico ($\eta = 0$) coincide com o método de Euler na EDO de fluxo de probabilidade em coordenadas $(\bar{\mathbf{x}}, \bar\sigma)$ e comparamos solucionadores de primeira ordem (Euler/DDIM), de segunda ordem (Heun) e multipasso (Adams–Bashforth / DPM-Solver++) em diferentes orçamentos de passos e grades de tempo. Por fim, exploramos a invertibilidade da EDO determinística para inversão de imagem em ruído, interpolação latente, edições por adição parcial de ruído e inpainting zero-shot.

<!--en:ca9307f2-->
## Amostradores Determinísticos e Estocásticos

<!--en:1b424c95-->
Os dois amostradores da :numref:`sec_diffusion-integration`, a cadeia ancestral e o método de Euler, leem a rede da mesma maneira, embora um adicione novo ruído a cada passo e o outro não adicione nenhum. Em um ponto $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon$ de um caminho gaussiano, a rede fornece uma estimativa $\hat{\mathbf{x}}_0$ do ponto limpo e uma estimativa $\hat{\boldsymbol\epsilon}$ do ruído, e cada uma determina a outra:

<!--en:c68879b7-->
Qualquer que tenha sido o alvo de treinamento da rede, `d2l.make_pred` da :numref:`sec_diffusion-integration` a converte em uma função `pred(x, alpha, sigma)` que retorna esse par em qualquer nível de ruído, e os amostradores desta seção não leem mais nada.

<!--en:215a7914-->
### A Família DDIM e o Método de Euler

<!--en:e9438683-->
Considere um instante $t$ e um instante anterior $s < t$. Um passo do amostrador de $t$ para $s$ precisa transformar um ponto distribuído como $\mathbf{x}_t$ em um distribuído como $\mathbf{x}_s$; a regressão não impõe nenhuma outra restrição. Escreva $\mathbf{x}_t
= \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon$, escolha uma escala de ruído $\tilde\sigma$ entre $0$ e $\sigma_s$ e defina

<!--en:7072320c-->
com $\boldsymbol\xi$ independente de $\boldsymbol\epsilon$. As duas variâncias de ruído somam $\sigma_s^2$; assim, dado $\mathbf{x}_0$, o ponto $\mathbf{x}_s$ tem a distribuição correta para todo $\tilde\sigma$, e como $\boldsymbol\epsilon = (\mathbf{x}_t - \alpha_t \mathbf{x}_0) /
\sigma_t$, cada $\tilde\sigma$ define um passo de $\mathbf{x}_t$ para $\mathbf{x}_s$. Um amostrador usa as estimativas da rede no lugar de $\mathbf{x}_0$ e $\boldsymbol\epsilon$:

<!--en:2b3153c0-->
O passo leva o ponto limpo previsto ao nível $s$ acompanhado do ruído previsto e substitui parte desse ruído por novo ruído. :citet:`Song.Meng.Ermon.2020` medem a parcela de ruído novo por uma intensidade $\eta \geq 0$,

<!--en:ffb608c3-->
Aqui $\kappa^2 = \mathrm{SNR}_t / \mathrm{SNR}_s < 1$, com $\mathrm{SNR} =
\alpha^2 / \sigma^2$. Em $\eta = 1$, $\tilde\sigma^2$ coincide com a variância de $\mathbf{x}_s$ dados $\mathbf{x}_t$ e $\mathbf{x}_0$ sob a cadeia direta de adição de ruído da :numref:`sec_diffusion-gaussian-paths` (Exercício :exref:`ex_samplers-forward-step`). O passo amostra então a distribuição a posteriori daquela cadeia, com as estimativas no lugar dos valores verdadeiros. Em $\eta = 0$, nenhum ruído novo entra e o passo é determinístico. Esse é o *modelo implícito de difusão com remoção de ruído* (DDIM), dito implícito porque define suas amostras por um mapa a partir do ruído, e não por uma cadeia de densidades.

<!--en:0b73c700-->
`ddim_sample` executa a família DDIM na grade de `path.grid` com qualquer preditor `pred(x, alpha, sigma) -> (x0, eps)`, parando em `t_end` (os dados, por padrão) para que um laço externo possa atuar sobre a amostra entre níveis.

<!--en:461df87b-->
Qual é o tamanho do erro cometido por um passo determinístico longo? Considere dados que já sejam gaussianos padrão, no caminho com preservação de variância. Nesse caso, $\mathbf{x}_t$ é gaussiano padrão em todos os instantes, de modo que o amostrador exato não deveria mover nenhum ponto. As estimativas exatas são $\hat{\mathbf{x}}_0 = \alpha_t
\mathbf{x}_t$ e $\hat{\boldsymbol\epsilon} = \sigma_t \mathbf{x}_t$, e um único salto determinístico de $t = 1$ até $t = 0$ retorna $\hat{\mathbf{x}}_0
= \alpha_1 \mathbf{x}_1$: com $\alpha_1 \approx 0.0066$, a nuvem inteira colapsa sobre sua média. O passo mantém fixa a estimativa de ruído ao longo de todo o salto, enquanto ao longo da trajetória exata ela varia.

<!--en:27c57093-->
Em $\eta = 0$, o passo é $\mathbf{x}_s = \alpha_s \hat{\mathbf{x}}_0 +
\sigma_s \hat{\boldsymbol\epsilon}$, exatamente o passo que `ode_sample` executa na :numref:`sec_diffusion-integration`. Nas coordenadas $\bar{\mathbf{x}} =
\mathbf{x} / \alpha_t$ e $\bar\sigma_t = \sigma_t / \alpha_t$ ali deduzidas, ele se escreve

<!--en:bc0b235f-->
um passo de Euler da EDO de fluxo de probabilidade $d\bar{\mathbf{x}} / d\bar\sigma =
\hat{\boldsymbol\epsilon}$, e a razão $\kappa$ acima é simplesmente $\bar\sigma_s / \bar\sigma_t$. Em todo caminho gaussiano, portanto, o DDIM é o método de Euler e, com $\eta = 0$, `ddim_sample` e `ode_sample` nos mesmos níveis calculam uma única função em dois sistemas de coordenadas. A :numref:`sec_mdl-ddim-guidance` demonstra a equivalência juntamente com os dois casos extremos: um único ponto de dados é integrado sem erro por saltos de qualquer comprimento, pois $\hat{\boldsymbol\epsilon}$ permanece constante ao longo de cada trajetória, enquanto dados gaussianos encolhem a cada salto (:numref:`fig_mdl-dyn-ddim-strides`).

<!--en:548b0480-->
### Ruído Novo e Passos Longos

<!--en:840ca763-->
Se uma mesma rede atende a todo $\eta$, qual intensidade devemos usar? Com $f = \tilde\sigma^2 / \sigma_s^2$, o passo :eqref:`eq_diffusion-ddim-step` escreve-se

<!--en:7cb0f626-->
Todos os membros posicionam a estimativa limpa no nível $s$ da mesma maneira; uma fração $f$ da variância de ruído que a acompanha é nova. Em uma grade fina, $f$ é pequena mesmo em $\eta = 1$; em uma grade de dez passos, o amostrador com $\eta = 1$ substitui a maior parte do ruído a cada passo.

<!--en:b0ca4de4-->
Há um bom argumento em favor do ruído novo. O passo ancestral da :numref:`sec_diffusion-integration` divide-se, em primeira ordem, em um passo de Langevin, que mantém a distribuição atual $p_t$ estacionária e puxa pontos desviados de volta para ela, mais um passo de Euler da EDO de fluxo de probabilidade; todo processo reverso que injeta ruído preservando as marginais divide-se da mesma maneira (:numref:`sec_mdl-time-reversal`). Um amostrador estocástico continua, assim, puxando seu estado em direção à distribuição do modelo, e um erro cometido em um passo pode ser parcialmente esquecido no seguinte. Já um amostrador determinístico carrega cada erro até o final.

<!--en:fa20a712-->
Há um argumento igualmente bom contra ele. O puxão de Langevin vale para passos curtos. Em um passo longo, a transição reversa exata passa longe de uma gaussiana (Exercício :exref:`ex_gaussian-paths-gaussian-reversal` da :numref:`sec_diffusion-integration`), e um passo estocástico longo introduz um erro próprio. O amostrador determinístico deve vencer em orçamentos pequenos; se o estocástico o ultrapassa quando os passos ficam curtos é algo que medimos em imagens na :numref:`subsec_diffusion-samplers-quality`. A :numref:`fig_diffusion-two-samplers` mostra os dois extremos da família na mistura.

<!--en:3536d68d-->
![Os dois extremos da família DDIM na mistura de três modas com o preditor exato, 200 passos no caminho com preservação de variância a partir de três pontos iniciais em $t = 1$ (círculos) até $t = 0$ (cruzes); dados de treinamento em cinza. (a) Em $\eta = 0$, cada partida percorre uma curva suave até uma moda. (b) Em $\eta = 1$, os caminhos são irregulares e aqui dois dos três terminam em uma moda diferente de (a); a primeira metade de cada caminho, onde o ruído domina, aparece esmaecida. Ambos produzem a mesma distribuição em $t = 0$.](../img/mdl-diffusion-two-samplers.svg)

<!--en:bff31552-->
Convém distinguir dois amostradores estocásticos. A cadeia ancestral adiciona a variância do passo direto, $\sigma_t^2 - (\alpha_t / \alpha_s)^2
\sigma_s^2$, enquanto $\eta = 1$ adiciona a variância a posteriori, menor pelo fator $\sigma_s^2 / \sigma_t^2$. Ambos avançam para a mesma média. A cadeia ancestral não pertence, portanto, à família DDIM: o ruído que ela conserva e o ruído que ela adiciona têm variâncias cuja soma supera $\sigma_s^2$. Qual variância está certa? Nenhuma das duas, em geral. A variância a posteriori é exata quando os dados consistem em um único ponto, pois então $\mathbf{x}_t$ não deixa dúvida sobre $\mathbf{x}_0$, e a variância do passo direto é exata para dados gaussianos padrão no caminho com preservação de variância. Para dados mais estreitos que o ruído, com variância por coordenada abaixo de um, a melhor variância gaussiana situa-se entre as duas; para dados mais largos, ela pode superar até mesmo a do passo direto (Exercício :exref:`ex_samplers-optimal-variance`). Em uma grade de mil passos, o fator fica próximo de um exceto nos últimos passos, nos quais ambas as variâncias são minúsculas, de modo que a escolha pouco importa; em cinquenta passos, ela faz diferença.

<!--en:4539a4a9-->
## Menos Passos

<!--en:4970bfe2-->
Um método de primeira ordem comete um erro proporcional ao tamanho de seu passo, de modo que pular passos reduz a precisão de maneira previsível. Medimos essa perda primeiro onde podemos calculá-la exatamente e, em seguida, perguntamos quanto dela métodos melhores e passos melhor posicionados conseguem recuperar. Um aviso prévio: os números que encontramos em imagens pertencem a um único modelo pequeno e não se transferem diretamente para outro. O procedimento usado para encontrá-los, sim.

<!--en:e0621817-->
### Pulando Passos no Exemplo Recorrente

<!--en:724835e1-->
Retornamos à mistura de três modas `mix` da :numref:`sec_diffusion-denoising`, cuja média a posteriori — e com ela o par exato $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$ — podemos calcular em todos os níveis; `pred_exact` encapsula esse par na interface dos amostradores. Sorteamos 20 000 pontos iniciais e outros tantos pontos de dados e imprimimos a *dispersão* dos dados, a distância quadrática média de um ponto ao centro da moda mais próxima (:numref:`sec_diffusion-denoising`). Cada moda tem variância $0.25$ por coordenada, de modo que a dispersão fica logo abaixo de $0.5$.

<!--en:5d8e08cc-->
Com o preditor exato, qualquer diferença entre uma amostra de dez passos e uma amostra de mil passos a partir da mesma partida decorre do erro dos saltos e, para um método de primeira ordem, deve cair pela metade sempre que o número de passos dobra. Executamos o DDIM na grade com preservação de variância de 5 a 1000 passos e imprimimos a distância média até as amostras de mil passos e a dispersão; ao lado da dispersão de $\eta = 0$ aparecem as de $\eta = 1$ e da cadeia ancestral a partir das mesmas partidas.

<!--en:11c8d4a0-->
A distância cai pela metade cada vez que o número de passos dobra, como previsto: cerca de 0.4 em cinco passos, 0.2 em dez e 0.04 em cinquenta, em uma escala na qual as modas distam cerca de cinco unidades entre si. O erro também tem direção definida. Com dez passos, a dispersão das amostras determinísticas fica em torno de 0.38 contra 0.47 a 0.48 nos dados, e as nuvens no painel esquerdo são visivelmente mais compactas do que os dados ao fundo. Um salto mantém a estimativa de ruído no valor inicial, o que para dados gaussianos sempre remove ruído demais (Exercício :exref:`ex_samplers-gaussian-data`), e assim que o ruído fica pequeno o bastante para separar as modas, cada moda da mistura comporta-se como dados gaussianos com variância $0.25$ por coordenada.

<!--en:01a4c406-->
Os amostradores estocásticos erram nas duas direções. Com dez passos, $\eta = 1$ contrai ainda mais as modas, para uma dispersão de cerca de 0.32, enquanto a cadeia ancestral as espalha para cerca de 0.52, além dos dados. Surpreende à primeira vista que $\eta = 1$, que adiciona ruído, termine mais concentrado do que $\eta = 0$, que não adiciona nenhum. Cada membro divide o mesmo orçamento $\sigma_s^2$ entre ruído mantido e ruído novo. Para dados gaussianos, a estimativa limpa e a estimativa de ruído são ambas múltiplos positivos de $\mathbf{x}_t$, de modo que o ruído mantido se alinha à estimativa limpa e amplia sua dispersão por meio de um termo cruzado. O ruído novo é independente de ambos e soma apenas sua própria variância, nada além disso. Transferir o orçamento do ruído mantido para o ruído novo, como faz $\eta = 1$ em uma grade grossa, estreita portanto a amostra (o Exercício :exref:`ex_samplers-gaussian-data` demonstra isso). A cadeia ancestral conserva tanto ruído quanto $\eta = 1$, mas adiciona ruído novo além do orçamento, e o excesso convém a dados tão largos quanto o ruído, não a uma moda mais estreita que ele. Em grades finas, os três amostradores atingem a dispersão dos dados. Uma estatística capaz de errar para mais ou para menos não serve para classificar amostradores pelo seu valor bruto; por isso, em imagens usamos uma métrica que penaliza erros em qualquer direção.

<!--en:0d6b50b6-->
### Segunda Ordem e a Grade de Passos

<!--en:cf3519d3-->
O método de Euler mantém a inclinação fixa ao longo de um passo, de modo que seu erro acumulado em toda a integração cai apenas proporcionalmente ao tamanho do passo. O método de Heun (:numref:`sec_mdl-euler-runge-kutta`) toma o passo de Euler como tentativa, avalia novamente a inclinação no ponto de tentativa e avança com a média das duas inclinações:

<!--en:aba03f99-->
Seu erro cai com o quadrado do tamanho do passo, ao custo de duas avaliações por passo. Para dados gaussianos padrão, a estimativa de ruído é $\hat{\boldsymbol\epsilon} = \bar\sigma \bar{\mathbf{x}} / (1 +
\bar\sigma^2)$, e o fluxo exato multiplica $\bar{\mathbf{x}}$ por $\sqrt{(1 + \bar\sigma_s^2) / (1 + \bar\sigma_t^2)}$. De $\bar\sigma_t =
1$ para $\bar\sigma_s = 0.5$, o fator exato é $0.791$, o passo de Euler produz $0.75$ e o de Heun, $0.80$: erros de $0.041$ e $0.009$, cerca de um quarto do erro pelo dobro de avaliações. Dois passos não admitem segunda inclinação. Em $\bar\sigma = 0$ não resta ruído a estimar, e um passo a partir de $\bar\sigma = \infty$ tem comprimento infinito e só pode ser escrito na forma $\hat{\mathbf{x}}_0 + \bar\sigma_s \hat{\boldsymbol\epsilon}$. O último passo, até $\bar\sigma = 0$, e um primeiro passo a partir de $\bar\sigma = \infty$ são, portanto, passos de Euler, e `heun_sample` gasta $2n - 1$ avaliações em $n$ passos, ou $2n - 2$ partindo de ruído puro no caminho linear.

<!--en:c31e1113-->
Se a segunda avaliação compensa depende de onde os passos estão posicionados. Em uma mistura unidimensional com o campo exato, o método de Heun em uma grade uniforme perde para o de Euler abaixo de cerca de quarenta avaliações, ao passo que em uma grade concentrada perto dos dados ele vence em todos os orçamentos — e essa mesma concentração mais que dobra o erro do método de Euler (:numref:`sec_mdl-sampling-learned-dynamics`). :citet:`Karras.Aittala.Aila.ea.2022` separaram duas decisões que amostradores anteriores tomavam juntas — a ordem do método e o posicionamento de seus passos — e concentram os passos espaçando uniformemente $\bar\sigma^{1/\rho}$,

<!--en:7a98d71a-->
seguidos de um último passo até $\bar\sigma = 0$, com $\bar\sigma_{\max} = 80$, $\bar\sigma_{\min} = 0.002$ e $\rho = 7$ para imagens em $[-1, 1]$. A grade é uma escolha do amostrador, independente do caminho de treinamento, já que `make_pred` traduz qualquer nível para o tempo próprio da rede. `edm_grid` retorna esses níveis e `heun_sample` executa passos de Heun ao longo de qualquer lista de níveis. Imprimimos a grade de dez passos de três opções: uniforme no tempo sobre o caminho com preservação de variância, uniforme no tempo sobre o caminho linear e a grade de Karras et al., que chamamos de grade EDM em referência ao artigo *Elucidating the Design Space of Diffusion-Based Generative Models*.

<!--en:7c7180ce-->
Grades uniformes no tempo não têm nada de parecido em $\bar\sigma$. A grade com preservação de variância gasta quatro de seus dez passos entre $152$ e $6.1$ e chega aos dados a partir de $0.34$. A grade linear cobre tudo acima de $9$ em um único passo vindo do infinito e dedica sete passos ao intervalo entre $4$ e $0.11$. A grade EDM parte de $80$, também gasta quatro passos acima de $4$ e concentra seus três últimos níveis abaixo de $0.12$. Qual distribuição melhor atende a um modelo não pode ser deduzido apenas olhando os níveis; medimo-la em imagens logo adiante.

<!--en:298b0b39-->
### Integradores Exponenciais e Solucionadores Multipasso

<!--en:536b5947-->
O método de Heun exige uma segunda avaliação por passo para alcançar segunda ordem. Um caminho mais econômico parte das próprias coordenadas que já vínhamos usando — e verifica-se que estivemos nele o tempo todo. Em $\mathbf{x}$, a EDO de fluxo de probabilidade tem uma parte linear em $\mathbf{x}$ que nada deve à rede: no caminho com preservação de variância, por exemplo, a deriva contrai $\mathbf{x}$ à taxa $\tfrac12\beta(t)$ qualquer que seja o escore, em que $\beta(t)$ é a taxa do cronograma de ruído. A solução exata dessa parte linear é um decaimento exponencial, aqui o fator $\alpha_t$, e dividir por $\alpha_t$ o remove. O que resta, $d\bar{\mathbf{x}} /
d\bar\sigma = \hat{\boldsymbol\epsilon}$, contém exclusivamente a rede. Integrar exatamente a parte linear e aproximar apenas o termo da rede é a ideia central de um *integrador exponencial* :cite:`Zhang.Chen.2023,Lu.Zhou.Bao.ea.2022`. O DDIM, que mantém $\hat{\boldsymbol\epsilon}$ constante ao longo do passo, é seu membro de primeira ordem; assim, a mudança de coordenadas que fez o DDIM parecer o método de Euler já era a ideia principal desses solucionadores. Os membros de ordem superior diferem apenas em como deixam $\hat{\boldsymbol\epsilon}$ variar ao longo do passo. O DPM-Solver :cite:`Lu.Zhou.Bao.ea.2022` avalia-o uma segunda vez, no ponto médio do passo em $\log \bar\sigma$ (Exercício :exref:`ex_samplers-dpm-solver`).

<!--en:779a3e66-->
Essa segunda avaliação pode ser evitada. O passo anterior já avaliou $\hat{\boldsymbol\epsilon}$ no nível que acabamos de deixar, e um método *multipasso* reutiliza esse valor: ele extrapola $\hat{\boldsymbol\epsilon}$ linearmente a partir das duas últimas estimativas até o meio do passo atual. Com $\Delta = \bar\sigma_s - \bar\sigma_t$ para o passo atual, $\Delta'$ para o anterior e $\hat{\boldsymbol\epsilon}_t$, $\hat{\boldsymbol\epsilon}'$ representando as estimativas no início de cada um, o passo de Adams–Bashforth de segunda ordem é

<!--en:cbc435ea-->
Quando a estimativa de ruído não muda de um passo para o seguinte, recupera-se o DDIM; caso contrário, a correção acompanha a variação ao custo de apenas uma avaliação por passo. O primeiro passo não dispõe de estimativa anterior e é um passo de Euler, assim como o passo imediatamente após uma partida em $\bar\sigma = \infty$, onde $\Delta'$ é infinito. O DPM-Solver++(2M) :cite:`Lu.Zhou.Bao.ea.2025` aplica a mesma ideia à estimativa da imagem limpa e extrapola em $\log \bar\sigma$; ele e suas variantes são a escolha usual na faixa de dez a vinte e cinco avaliações. `multistep_sample` executa o passo acima ao longo de qualquer lista de níveis.

<!--en:e2465226-->
### Qualidade versus Avaliações em Imagens

<!--en:f5619541-->
Em imagens, o campo é aprendido. Treinamos a U-Net condicional por classe da :numref:`sec_diffusion-images` (cerca de 1.2 milhão de parâmetros) na velocidade do caminho linear por dez mil atualizações, alguns minutos em uma GPU. Um décimo de seus rótulos é substituído por um rótulo nulo, e amostramos a partir da média móvel de seus pesos. Essa única rede serve a todo o restante da seção. Amostradores sem orientação ($\gamma = 1$ abaixo) pedem todas as classes com igual frequência (amostra $i$ na classe $i$ mod 10), os guiados ($\gamma > 1$) avaliam também o rótulo nulo, e a inversão e a edição atribuem a cada imagem seu próprio rótulo.

<!--en:604989db-->
Avaliamos 1000 amostras por sua distância de Fréchet (FD) até 1000 imagens de teste nas características de `d2l.FeatureCNN` (:numref:`sec_diffusion-images`). Nesse tamanho, dois conjuntos de imagens reais já marcam pouco menos de 1 um contra o outro, e a pontuação oscila de 0.15 a 0.2 de um sorteio de imagens para o seguinte (:numref:`subsec_diffusion-fd-reference`). Cada medição é, por isso, repetida em três sorteios de 1000 imagens de ruído, compartilhados por todos os amostradores para que toda comparação seja pareada, e reportada como a média mais ou menos metade da amplitude; o piso compara as imagens de teste com outros três conjuntos reais. Uma diferença dentro das semiamplitudes não constitui diferença real. `fd_runs` aceita também uma escala de orientação $\gamma$, que usamos na próxima subseção; $\gamma = 1$ corresponde ao campo condicional simples.

<!--en:2e1878d0-->
O piso fica em torno de 0.9. A primeira tabela responde à pergunta deixada em aberto acima, no caminho com preservação de variância com passos uniformes no tempo, de modo que o DDIM com $\eta = 0$ coincide com o método de Euler na primeira grade impressa anteriormente. Se o ruído corrige erros que um amostrador determinístico carrega até o fim, $\eta = 1$ e a cadeia ancestral deveriam aproximar-se de $\eta = 0$ conforme os passos encurtam e ultrapassá-lo antes de mil passos.

<!--en:fe584eee-->
Eles se aproximam, mas jamais o ultrapassam. Até duzentos passos, $\eta = 0$ pontua entre um terço e quase metade abaixo de $\eta = 1$ em todos os orçamentos, bem fora das semiamplitudes; em mil passos, os três terminam a cerca de 0.2 uns dos outros, entre aproximadamente 1.3 e 1.5. Neste modelo, ruído novo nunca ajudou: em nenhum orçamento um amostrador estocástico superou $\eta = 0$ por mais que as semiamplitudes, e em mil passos a cadeia ancestral apenas empata com ele. Até cem passos, a cadeia ancestral é a que mais perde, marcando cerca de 8 a 11 em cinquenta passos, pior que o DDIM em dez (pouco acima de 5). Sua variância do passo direto é adequada a dados tão largos quanto o ruído, mas uma peça de roupa já está quase determinada quando o ruído fica pequeno, e a variância excedente deve aparecer como granulação; as linhas de imagens ao final da próxima subseção mostram exatamente isso. O próprio DDIM muda apenas cerca de um décimo após cem passos e, em cinquenta, já está a cerca de um terço da cadeia de mil passos com um vigésimo das avaliações — o resultado central de :citet:`Song.Meng.Ermon.2020`.

<!--en:2c9aa0fb-->
O veredito sobre o ruído novo pertence a este modelo e não deve ser extrapolado para modelos de grande porte. No ImageNet em $64 \times 64$ pixels, :citet:`Karras.Aittala.Aila.ea.2022` constataram que uma pequena quantidade calibrada de ruído somada antes de cada passo de Heun superava seu amostrador determinístico; os amostradores preditor-corretor de :citet:`song2021score` inserem passos de Langevin entre passos do solucionador com o mesmo efeito, e a amostragem Restart :cite:`Xu.Deng.Cheng.ea.2023` obtém seus maiores ganhos em orçamentos elevados. O mecanismo é o puxão de Langevin descrito anteriormente. Um modelo grande sobre dados complexos comete erros que ruído posterior ainda consegue corrigir e, havendo passos suficientes, a correção compensa a variância adicionada pelo ruído.

<!--en:687bfc98-->
A segunda tabela conta avaliações da rede em vez de passos, já que é isso que uma amostra realmente custa. Ela executa o método de Euler, o método de Heun e o amostrador multipasso de cerca de 10 a 100 avaliações em três grades: a grade linear, a grade EDM de Karras et al. com $\rho = 7$ e a mesma com $\rho = 3$, que desloca níveis da extremidade dos dados para a região de alto ruído. O método de Heun dá cerca de metade dos passos e, nas grades EDM, que partem de um nível finito, gasta uma avaliação a menos que o orçamento nominal.

<!--en:91c99e59-->
Onde as duas tabelas se encontram? O gráfico coloca os amostradores da primeira tabela e os três solucionadores na grade linear sobre um mesmo eixo de avaliações da rede.

<!--en:a1410a17-->
Os métodos de segunda ordem atingem primeiro o platô assintótico de FD do modelo ($\approx 1.1$–$1.3$, cerca de $0.3$ acima do piso em amostra finita): o método de Heun na grade linear alcança $\approx 1.2$–$1.3$ com 20 avaliações de função, o solucionador multipasso de segunda ordem o alcança em 50, e o método de Euler exige de 50 a 100.

<!--en:29e9efbe-->
O posicionamento dos passos importa tanto quanto a ordem do solucionador. Com 10 avaliações, o método de Euler marca $\approx 3.2$ na grade linear, $\approx 5$ na grade VP e $\approx 6.5$ na grade EDM ($\rho = 7$), enquanto o método de Heun marca $\approx 1.6$ na grade linear contra $12$–$15$ na EDM. Reduzir $\rho$ para $3$ (o que desloca passos da extremidade dos dados para o alto ruído) degrada ainda mais o desempenho em 10 e 20 avaliações. Acima de $\bar\sigma \approx 4$ (várias vezes o desvio padrão dos pixels, $\approx 0.7$), a imagem ruidosa é quase puro ruído gaussiano e as trajetórias são quase retas; a grade linear atravessa $\bar\sigma > 4$ em dois passos ($\infty \to 9 \to 4$), ao passo que a grade EDM de 10 passos gasta quatro passos ali e deixa passos de menos para o regime intermediário em que a estrutura da peça se forma.

<!--en:c41b2359-->
### Erro de Integração, Orientação e a Escolha de um Amostrador

<!--en:55bf586a-->
Até aqui, apenas a FD julgou os amostradores, e a FD avalia um conjunto de amostras. Ela não informa quão distante cada amostra fica do ponto que uma integração exata do campo alcançaria a partir da mesma imagem de ruído. Para ver o que um solucionador perde além do que a FD percebe, integramos cada imagem de ruído com 200 avaliações do método de Heun como referência e medimos a distância quadrática média (raiz) por pixel de cada solucionador até ela.

<!--en:b4bcbdb1-->
Fazemos isso para dois campos, pois a orientação altera o campo integrado. A orientação livre de classificador (:numref:`subsec_diffusion-images-guided`) extrapola da previsão sem rótulo para a previsão com rótulo, $\tilde{\mathbf{u}} = \mathbf{u}_\varnothing +
\gamma(\mathbf{u}_c - \mathbf{u}_\varnothing)$, de modo que $\gamma = 1$ é o campo condicional e cada avaliação guiada custa duas passagens pela rede. Um campo que extrapola além de suas duas partes também deve variar mais depressa ao longo de uma trajetória, e esperamos que todo solucionador precise de mais avaliações para acompanhá-lo em $\gamma = 2$.

<!--en:6d2cdeba-->
As duas medidas discordam, e a discordância ensina algo importante sobre a FD. Com dez avaliações sem orientação, as amostras de Heun ficam mais distantes da referência do que as de Euler (uma distância de 0.12 a 0.13 contra cerca de 0.1) e, ainda assim, sua FD é metade da de Euler (cerca de 1.6 contra cerca de 3.2). A FD avalia a distribuição das amostras, não o erro individual de cada uma: um solucionador pode desenhar a peça errada para uma dada imagem de ruído e ainda assim produzir um conjunto realista.

<!--en:d80aa3e6-->
A orientação torna o campo mais difícil de acompanhar, como esperado. Em $\gamma = 2$, a própria referência marca cerca de 2.1 a 2.3, já que a orientação troca realismo por concordância com a classe. Com vinte avaliações, todos os solucionadores ainda estão de 0.4 a 1 acima dela; em cinquenta, o amostrador multipasso já atingiu a faixa da referência ou sua borda, enquanto o método de Heun fica de 0.15 a 0.2 acima e o de Euler, cerca de 0.3. As distâncias confirmam a previsão apenas em parte. Com vinte avaliações, a distância de Heun até a referência é de um terço à metade maior do que sem orientação, mas as de Euler e do amostrador multipasso variaram um sexto ou menos e, em dez e vinte avaliações, o amostrador multipasso é o mais próximo dos três. Sob orientação, portanto, apenas o amostrador multipasso alcança o platô em cinquenta avaliações (cem passagens pela rede); os métodos de Heun e de Euler precisam de mais, e a tabela não diz quantas.

<!--en:4d59de78-->
O erro de integração também pode ser visto diretamente. Abaixo estão oito imagens de cada um de quatro amostradores, geradas a partir das mesmas oito imagens de ruído e rótulos: a cadeia ancestral com 50 passos, o DDIM com 10 e com 50 passos e o método de Heun na grade linear com 20 avaliações.

<!--en:b293731e-->
As três linhas determinísticas coincidem coluna por coluna, pois os amostradores determinísticos aproximam um único mapa de ruído em imagens; dez passos apagam detalhes, como estampas e bordas, nos quais cinquenta passos e o método de Heun concordam. A linha ancestral aparece granulada, com fundos e texturas salpicados. Eis a variância excedente da primeira tabela tornada visível.

<!--en:5bfc1105-->
Como escolher, então, um amostrador para um modelo que ainda não medimos? Fixe um conjunto de imagens de ruído e uma métrica, comece com um solucionador determinístico na grade do próprio caminho de treinamento do modelo e dobre o número de avaliações até que a métrica pare de variar além da oscilação entre execuções. O que resta é o erro do modelo; o máximo que um amostrador pode fazer é deixar de somar o seu próprio. Neste modelo, o procedimento para onde as curvas do gráfico se estabilizam — cerca de vinte avaliações para o método de Heun — e ruído novo nunca ajuda. Sob orientação, ele para mais tarde, por volta de cinquenta avaliações do amostrador multipasso, que com uma avaliação por passo e o menor erro de integração é o melhor padrão ali. Uma grade retirada de um artigo deve passar pelo mesmo teste antes de substituir a grade de treinamento. Com dez avaliações, nenhum solucionador atingiu o platô, e alcançá-lo em um ou dois passos exige outro tipo de modelo (:numref:`sec_diffusion-few-step`).

<!--en:93fd633d-->
## Inversão e Edição

<!--en:c51fb937-->
Um amostrador determinístico integra uma equação diferencial, e uma equação diferencial pode ser percorrida em qualquer sentido. Executá-la de trás para frente associa a cada imagem uma imagem de ruído, seu *código*, a partir do qual o amostrador reproduz a imagem. Códigos permitem interpolar entre imagens. O mesmo amostrador, iniciado em uma imagem parcialmente ruidosa ou restrito a cada passo, edita e realiza inpainting, tudo sem novo treinamento.

<!--en:5a1fee50-->
### O Código Latente

<!--en:676102e7-->
`ddim_invert` executa o amostrador determinístico no sentido crescente, de uma imagem em $t = 0$ rumo ao ruído. Cada passo avança de um nível $t$ para o nível seguinte $t' > t$ pelo passo de Euler

<!--en:79434d1b-->
com a estimativa de ruído lida na extremidade inferior, o único ponto de que o codificador dispõe. O primeiro passo, em $\bar\sigma = 0$, onde o preditor é indefinido, lê a imagem usando o nível de ruído do próximo ponto da grade.

<!--en:0c6b723d-->
O decodificador desce de volta usando $\hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}_{t'}, \bar\sigma_{t'})$, lido na extremidade superior. As duas estimativas diferem pela variação de $\hat{\boldsymbol\epsilon}$ ao longo de um passo, de modo que o percurso de ida e volta é inexato mesmo com um campo exato, e seu erro deve diminuir com o tamanho do passo como qualquer erro de primeira ordem. O percurso de ida e volta integra um único campo nos dois sentidos, logo seu erro é o erro dos passos naquele campo, esteja o campo certo ou não. O que um campo aprendido ainda poderia fazer é variar mais depressa ao longo de suas trajetórias do que um campo exato; seu percurso de ida e volta convergiria então mais devagar do que em um campo exato. Codificamos e decodificamos 100 imagens de teste, cada uma com seu próprio rótulo, usando de 10 a 200 passos no caminho linear, e submetemos os 20 000 pontos da mistura ao mesmo percurso de ida e volta com o campo exato.

<!--en:871a1a0f-->
Ambos os percursos de ida e volta são inexatos, e ambos os erros caem de maneira consistente: de dez para cem passos, a raiz do erro quadrático médio diminui cerca de seis vezes nos dois casos — bem aquém das dez vezes de um erro assintótico de primeira ordem — e, a partir de cinquenta passos, o erro nas imagens cai pelo menos tão rápido quanto o da mistura. O campo aprendido não é, portanto, mais irregular ao longo de suas trajetórias do que um campo exato, restando apenas o erro de discretização dos passos. Em cinquenta passos, esse erro fica entre 0.05 e 0.06 por pixel em uma escala de $-1$ a $1$, e a terceira linha aproxima-se bastante dos originais; em dez passos, sobe para cerca de 0.19, e a segunda linha perde detalhes como o padrão xadrez da última camisa.

<!--en:38a37ed3-->
Os códigos em si são menos satisfatórios. Seu desvio padrão fica em torno de 0.7 com dez passos e continua abaixo de 0.9 com duzentos, de modo que um código capaz de reproduzir sua imagem é mais estreito do que o ruído para o qual o amostrador foi construído. Um código invertido não é, portanto, um sorteio típico de ruído gaussiano padrão, o que exige cuidado sempre que interpolamos entre códigos ou sorteamos novos códigos perto deles.

<!--en:65e47e36-->
Métodos que editam fotografias reais por meio de seus códigos esbarram em uma segunda dificuldade distinta. A inversão percorre a trajetória de um campo, enquanto um amostrador guiado integra outro campo diferente; assim, a amostragem guiada a partir do código abandona aquela trajetória e deixa de reconstruir a imagem. A inversão de texto nulo :cite:`Mokady.Hertz.Aberman.ea.2023` corrige isso otimizando o embedding do rótulo nulo a cada passo até que o amostrador guiado reproduza a imagem a partir de seu código.

<!--en:7c9f7278-->
Como o amostrador é uma função contínua de seu código, podemos transitar entre duas imagens interpolando entre seus códigos. Uma linha reta é um mau caminho. A meio caminho entre dois códigos de mesma norma $r$ separados por um ângulo $\omega$, a norma cai para $r \cos(\omega/2)$, menor por um fator de cerca de $\sqrt{2}$ quando os códigos são quase ortogonais — como ocorre com imagens independentes de ruído — e o decodificador nunca foi iniciado a partir de um código tão curto. A interpolação esférica percorre, em vez disso, o grande círculo entre os dois códigos,

<!--en:52a5422e-->
preservando a norma das extremidades. Decodificamos oito pontos entre os códigos de 50 passos de duas botas de cano curto do conjunto de teste; escolher uma mesma classe para toda a linha permite ao decodificador usar um único rótulo.

<!--en:875825fc-->
A forma muda gradualmente de uma bota para a outra, mas os quadros intermediários parecem mais uma sobreposição das duas botas do que uma terceira bota. A interpolação esférica mantém os códigos na norma correta; nada obriga o decodificador a mapear os códigos intermediários entre duas botas em uma terceira bota.

<!--en:e3c292ab-->
### Editando por Adição Parcial de Ruído

<!--en:9490ddbf-->
A inversão encontra o ruído que reproduz exatamente uma imagem. Para editar, queremos o oposto: um ponto de partida que esqueça os detalhes da entrada, mas preserve sua composição espacial. :citet:`Meng.He.Song.ea.2022` corrompem por isso uma entrada grosseira $\mathbf{y}$, como um rascunho ou uma colagem simples, diretamente com ruído novo até um instante intermediário $t_0$, formando $\mathbf{x}_{t_0} = \alpha_{t_0}
\mathbf{y} + \sigma_{t_0} \boldsymbol\epsilon$, e executam o amostrador de $t_0$ de volta aos dados. O ruído esconde os detalhes artificiais da entrada que imagens reais não têm, o amostrador os substitui por detalhes típicos de imagens reais, e a estrutura global sobrevive. O instante $t_0$ regula o equilíbrio entre fidelidade à entrada e realismo. Quão bom pode ser esse equilíbrio?

<!--en:86d978e1-->
Nossas entradas grosseiras são as dez imagens médias por classe — silhuetas borradas que não se parecem com nenhuma peça real — cada uma corrompida cem vezes até $t_0 \in \{0.3,
0.5, 0.7, 1\}$ e integrada de volta com 25 passos de DDIM sob seu rótulo de classe. Imprimimos a distância quadrática por pixel até a entrada (fidelidade) e a FD das 1000 saídas (realismo); a linha $t_0 = 0$ guarda as entradas.

<!--en:c3e8b8ef-->
As entradas marcam uma FD de 85 a 87; à medida que $t_0$ cresce, aumenta a distância até a entrada e cai a FD. Em $t_0 = 0.3$, as saídas ficam mais nítidas que as imagens médias, porém manchadas, e sua FD de cerca de 30 equivale à da cadeia ancestral de dez passos, longe de qualquer amostrador determinístico. Em $0.5$, parecem peças de roupa com texturas estranhas (11 a 12). Somente em $0.7$ a FD, em torno de 4, aproxima-se da dos amostradores determinísticos de dez passos, e a essa altura restam da entrada apenas o contorno e a pose. Em $t_0 = 1$, a entrada desapareceu: cada saída é uma nova amostra de sua classe, com FD abaixo de 2, e como as duas linhas partem das mesmas imagens de ruído, as linhas em $0.7$ e em $1$ muitas vezes se parecem. Para uma entrada tão rudimentar quanto uma média de classe, o realismo só chega em um $t_0$ que conserva muito pouco da entrada.

<!--en:d8ef96b5-->
### Inpainting

<!--en:6eeabbd8-->
Suponha que conheçamos parte de uma imagem — a metade superior, digamos — e queiramos que o modelo preencha o restante. Escreva $\mathbf{m}$ para a máscara igual a um nos pixels conhecidos e $\mathbf{y}$ para seus valores. Em cada nível sabemos como devem parecer os pixels conhecidos de $\mathbf{x}_s$: $\alpha_s
\mathbf{y}$ somado a ruído de escala $\sigma_s$. O inpainting por substituição :cite:`song2021score,Lugmayr.Danelljan.Romero.ea.2022` executa por isso cada passo do amostrador normalmente e, em seguida, sobrescreve os pixels conhecidos com uma nova cópia ruidosa de $\mathbf{y}$ no novo nível,

<!--en:cfa8c511-->
A substituição é uma aproximação. Cada passo move todos os pixels como se os conhecidos estivessem livres e depois sobrescreve os conhecidos com um ruído que ignora completamente para onde o passo os havia levado. Os pixels desconhecidos só tomam conhecimento dos conhecidos na próxima leitura da imagem ruidosa pela rede, de modo que o amostrador não os sorteia exatamente de sua distribuição condicional dados os pixels conhecidos. `inpaint` executa o amostrador um passo por vez para abrir espaço a essa sobrescrita.

<!--en:15bf8d07-->
Mantemos a metade superior de oito imagens de teste e pedimos três preenchimentos para cada uma, a partir de ruídos distintos, sob o rótulo de cada imagem. As linhas exibem as metades conhecidas, os três preenchimentos e os originais.

<!--en:a08b45c5-->
A maioria dos preenchimentos prolonga a metade conhecida em uma peça plausível de sua classe, e os três preenchimentos de uma mesma imagem diferem entre si. A aproximação aparece na emenda: em vários preenchimentos — de forma mais evidente nas camisas — a metade inferior adota textura ou tom diferentes da metade superior (o Exercício :exref:`ex_samplers-repaint` mede e corrige esse efeito).

<!--en:89226247-->
Todos os amostradores desta seção integraram o mesmo campo treinado e diferiram apenas em como fazê-lo. Aceitamos até aqui o próprio campo como dado: ele veio de um erro quadrático não ponderado sobre um alvo que escolhemos. A próxima seção pergunta por que essa perda é a correta e o que mudam as escolhas de alvo, caminho e ponderação.

<!--en:30ac03ff-->
## Resumo

<!--en:6469307d-->
Como o treinamento depende apenas da distribuição marginal de $\mathbf{x}_t$ em cada instante $t$, uma única rede treinada suporta toda a família de amostradores DDIM parametrizada pela intensidade de estocasticidade $\eta \ge 0$. Em $\eta = 0$, o DDIM é determinístico e coincide com o método de Euler na EDO de fluxo de probabilidade $d\bar{\mathbf{x}}/d\bar\sigma = \hat{\boldsymbol\epsilon}$ nas coordenadas reescalonadas $(\bar{\mathbf{x}}, \bar\sigma) = (\mathbf{x}/\alpha_t, \sigma_t/\alpha_t)$. Em nosso modelo no Fashion-MNIST, os solucionadores determinísticos de EDO superam consistentemente os amostradores estocásticos ($\eta = 1$ e a cadeia ancestral) em orçamentos pequenos e moderados: o método de segunda ordem de Heun na grade linear atinge o platô de FD do modelo em cerca de 20 avaliações, enquanto o solucionador multipasso de Adams–Bashforth de segunda ordem atinge o platô guiado em 50 avaliações, com uma avaliação por passo. Executar a EDO determinística no sentido reverso (`ddim_invert`) mapeia qualquer imagem para um código de ruído latente, permitindo interpolação latente esférica, edições de imagem por adição parcial de ruído e inpainting por substituição sem retreinamento.

<!--en:2294243a-->
## Exercícios

<!--en:9856a47d-->
1. **O passo direto e o membro de Markov.** ● Dado $\mathbf{x}_0$, sorteie
   $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t
       \boldsymbol\epsilon$ e
   $\mathbf{x}_s$ da :eqref:`eq_diffusion-ddim-family` com o mesmo
   $\boldsymbol\epsilon$.
    1. Calcule a média e a covariância de $\mathbf{x}_t$ dados
       $\mathbf{x}_s$ e $\mathbf{x}_0$ condicionando a gaussiana conjunta.
    1. Mostre que a média depende de $\mathbf{x}_0$ a menos que $\tilde\sigma$
       assuma seu valor em $\eta = 1$, e que a condicional é então o passo
       direto $\mathbf{x}_t = (\alpha_t / \alpha_s) \mathbf{x}_s +
       \sqrt{\sigma_t^2 - (\alpha_t / \alpha_s)^2 \sigma_s^2}\,
       \boldsymbol\nu$ da cadeia de adição de ruído da
       :numref:`sec_diffusion-gaussian-paths`, e conclua que essa cadeia é o
       único membro da família cujo processo direto é de Markov.
    1. Mostre que com $\tilde\sigma = 0$ em cada passo o processo direto é
       $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t
       \boldsymbol\epsilon$ com um único $\boldsymbol\epsilon$ compartilhado
       por todos os instantes. Por que a regressão não consegue distinguir
       esses processos diretos?
   :exlabel:`ex_samplers-forward-step`

<!--en:3dd5c07c-->
1. **Dados gaussianos.** Suponha que os dados sejam unidimensionais com
   distribuição $\mathcal{N}(0, v)$.
    1. Nas coordenadas $(\bar x, \bar\sigma)$, mostre que a estimativa exata
       do ruído é $\hat\epsilon = \bar\sigma \bar x / (v + \bar\sigma^2)$,
       que um passo determinístico de $\bar\sigma$ para $\bar\sigma'$
       multiplica $\bar x$ por $(v + \bar\sigma \bar\sigma') / (v +
       \bar\sigma^2)$, e que o fluxo exato o multiplica por $\sqrt{(v +
       \bar\sigma'^2) / (v + \bar\sigma^2)}$.
    1. Mostre que o fator do passo nunca excede o fator exato, com igualdade
       apenas para $\bar\sigma' = \bar\sigma$. O que isso implica para a
       variância de amostras determinísticas de dados gaussianos em qualquer
       grade?
    1. Agora tome qualquer membro da família da :eqref:`eq_diffusion-ddim-step`
       com $0 \leq \eta \leq 1$ e estimativas exatas. Escreva a variância de
       $x_s$ após um passo a partir de $x_t \sim \mathcal{N}(0, \alpha_t^2 v +
       \sigma_t^2)$ em função de $c = \sqrt{\sigma_s^2 -
       \tilde\sigma^2}$, e mostre com a desigualdade de Cauchy–Schwarz que ela
       permanece abaixo do valor exato $\alpha_s^2 v + \sigma_s^2$ e diminui à
       medida que $\eta$ cresce. Qual das dispersões impressas nesta seção
       isso explica?
    1. Tome $v = 0.25$, a variância de uma coordenada de uma moda de `mix`.
       Calcule o desvio padrão $s$ de amostras determinísticas a partir de $x_1
       \sim \mathcal{N}(0, 1)$ nas grades que preservam a variância com 200,
       50, 20, 10 e 5 passos. Compare $2s^2$, a dispersão de uma nuvem
       bidimensional com esse desvio padrão por coordenada, com o valor $0.5$
       dos dados e com as dispersões impressas nesta seção. Uma moda gaussiana
       prevê a contração da mistura, mais contração ou menos?
   :exlabel:`ex_samplers-gaussian-data`

<!--en:934801a8-->
1. [extended] **Um amostrador de segunda ordem em log-SNR.** ●● O DPM-Solver-2
   :cite:`Lu.Zhou.Bao.ea.2022` dá um passo de $\bar\sigma$ para
   $\bar\sigma'$ em duas avaliações, a segunda no ponto médio
   $\bar\sigma_m = \sqrt{\bar\sigma \bar\sigma'}$ em $\log \bar\sigma$:
   $\bar{\mathbf{x}}_m = \bar{\mathbf{x}} + (\bar\sigma_m - \bar\sigma)\,
   \hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}, \bar\sigma)$ e
   $\bar{\mathbf{x}}' = \bar{\mathbf{x}} + (\bar\sigma' - \bar\sigma)\,
   \hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}_m, \bar\sigma_m)$.
    1. Seja $h = \log(\bar\sigma / \bar\sigma')$. Escreva a variação exata de
       $\bar{\mathbf{x}}$ ao longo do passo como uma integral de
       $\hat{\boldsymbol\epsilon}$ sobre a trajetória, e mostre que o erro
       local da atualização é $O(\bar\sigma h^3)$ enquanto o do passo de Euler
       é $O(\bar\sigma h^2)$. Suponha que $\hat{\boldsymbol\epsilon}$ seja uma
       função suave de $\log \bar\sigma$ ao longo da trajetória e Lipschitz em
       $\mathbf{x} =
       \bar{\mathbf{x}} / \sqrt{1 + \bar\sigma^2}$, logo com uma
       constante de ordem $1/\bar\sigma$ em $\bar{\mathbf{x}}$ para
       $\bar\sigma$ grande.
    1. Implemente a atualização com a interface `pred(x, alpha, sigma)`,
       usando $\alpha = 1 / \sqrt{1 + \bar\sigma^2}$ e $\sigma = \bar\sigma
       \alpha$, e dê o último passo até $\bar\sigma = 0$ com o método de
       Euler. Compare-a com `ode_sample`, `heun_sample` e `multistep_sample`
       em cerca de 11, 21 e 51 avaliações, na mistura com `pred_exact` pela
       distância até uma referência de 1000 passos, e em imagens pela FD.
    1. Repita com níveis igualmente espaçados em $\log \bar\sigma$ entre 80 e
       0.002. Qual combinação de método e grade é melhor em cada orçamento?
   :exlabel:`ex_samplers-dpm-solver`

<!--en:512c2a12-->
1. **A variância reversa ótima.** ● Um passo estocástico de $t$ para $s$ move
   o estado para a média a posteriori $\alpha_s \hat{\mathbf{x}}_0 + \sigma_s \kappa
   \hat{\boldsymbol\epsilon}$ e adiciona ruído gaussiano de variância
   $v$ por coordenada. :citet:`ho2020denoising` testaram a variância do passo
   direto e a variância a posteriori; :citet:`Bao.Li.Zhu.ea.2022` encontraram o
   melhor $v$ para quaisquer dados. Suponha estimativas exatas e seja $\bar e_t =
   \mathbb{E}\|\boldsymbol\epsilon - \hat{\boldsymbol\epsilon}\|^2 / d$ o
   erro por coordenada da estimativa exata do ruído no instante $t$ em $d$
   dimensões.
    1. O Exercício :exref:`ex_gaussian-paths-gaussian-reversal`a da
       :numref:`sec_diffusion-integration` mostra que a transição reversa
       verdadeira $q(\mathbf{x}_s \mid \mathbf{x}_t)$ tem covariância $\tau^2
       \mathbf{I} + c^2 \textrm{Cov}(\mathbf{x}_0 \mid \mathbf{x}_t)$, em que
       $c$ é o coeficiente de $\mathbf{x}_0$ na média de
       $q(\mathbf{x}_s \mid \mathbf{x}_t, \mathbf{x}_0)$. Escreva essa média
       como $\alpha_s \mathbf{x}_0 + \sigma_s \kappa \boldsymbol\epsilon$ com
       $\boldsymbol\epsilon = (\mathbf{x}_t - \alpha_t
       \mathbf{x}_0)/\sigma_t$, e conclua que $\tau^2 = \tilde\sigma^2$, a
       variância a posteriori, e $c = k = \alpha_s - \sigma_s \kappa\,
       \alpha_t / \sigma_t$. Qual é a média da transição reversa verdadeira?
    1. Mostre que o $v$ que minimiza a divergência KL esperada de
       $q(\mathbf{x}_s \mid \mathbf{x}_t)$ para o passo gaussiano é
       $v^\star = \tilde\sigma^2 + k^2 \bar\sigma_t^2 \bar e_t$, e que
       $\bar e_t = 1 - \sigma_t^2\, \mathbb{E}\|\nabla \log
       p_t(\mathbf{x}_t)\|^2 / d$, de modo que $v^\star$ decorre apenas do
       escore.
    1. Mostre que $v^\star$ é a variância a posteriori quando os dados se
       reduzem a um ponto, e a variância do passo direto quando os dados são
       gaussianos padrão no caminho que preserva a variância.
    1. (Opcional, código.) Estime $\bar e_t$ na mistura com `pred_exact` na
       grade de 50 passos que preserva a variância, e compare a dispersão de
       20 000 amostras do passo estocástico com as três variâncias.
   :exlabel:`ex_samplers-optimal-variance`

<!--en:cbf31aa2-->
1. [code] **Inpainting com harmonização.** ● Os preenchimentos gerados por
   `inpaint` podem discordar da metade conhecida ao longo da fronteira.
    1. Meça a emenda: a diferença absoluta média entre as linhas 13 e 14 dos
       preenchimentos, em comparação com a mesma grandeza para imagens reais
       de teste.
    1. O RePaint :cite:`Lugmayr.Danelljan.Romero.ea.2022` permite que as duas
       metades troquem informação: após cada passo de $t$ para $s$, ele
       adiciona ruído de volta até $t$ com o passo direto e repete o passo,
       $r$ vezes por nível. Implemente-o com $r \in \{1, 5, 10\}$ em 50 níveis
       e meça a emenda novamente. Qual é o custo de cada repetição?
    1. Sorteie cinco preenchimentos de uma mesma imagem de teste para cada
       $r$. Quão variados eles são?
   :exlabel:`ex_samplers-repaint`

<!--en:ec7506f3-->
1. [code] **Edição em direção a outra classe.** Use o modelo condicional por
   classe desta seção e guie-o com
   `d2l.make_pred(d2l.cfg(ema, c, gamma), lin, 'velocity')`, em que `c` guarda
   um rótulo por imagem.
    1. Adicione ruído a 100 imagens de teste de calças até $t_0 \in \{0.3,
       0.5, 0.7, 0.9\}$ e integre de volta com 25 passos de DDIM em direção ao
       rótulo de vestidos, em $\gamma = 1$ e $\gamma = 2$. Relate a fração de
       saídas que `cnn` classifica como vestidos e a distância quadrática por
       pixel até a entrada, como na célula de edição.
    1. A partir de ruído puro, amostre com o rótulo de calças e $\gamma = 1$
       de $t = 1$ até $t^*$, depois com o rótulo de vestidos e as duas escalas
       do item (a) até $t = 0$ (`ddim_sample` aceita `t_start` e `t_end`), para
       $t^* \in \{0.3, 0.5, 0.7, 0.9\}$. Trace a fração classificada como
       vestidos em função de $t^*$, ao lado da curva do item (a) em função de
       $t_0$, e compare ambas com o instante de comprometimento do Exercício
       :exref:`ex_gaussian-paths-commitment-time` da
       :numref:`sec_diffusion-integration` na mistura.
    1. Mostre que, com uma rede exata, os dois experimentos no mesmo $\gamma$
       e com $t_0 = t^*$ produzem saídas com a mesma distribuição. Quais
       diferenças entre as curvas permanecem e de onde elas vêm?

    *O item (a) foi adaptado de Berkeley CS180/280A,
    [Project 5A](https://cal-cs180.github.io/fa25/hw/proj5/parta.html)
    (Fall 2025), Seção 1.7.3.*
   :exlabel:`ex_samplers-class-edit`

<!--en:98daaf49-->
[Discussões](https://d2l.discourse.group/t/36890)

<!--en:98ceeff4-->
Amostradores Rápidos de Difusão, Inversão e Edição<br>**família DDIM (η) · solucionadores de EDO de Heun e multipasso · posicionamento da grade de passos · inversão da EDO e slerp · edições por ruído parcial · inpainting**

<!--en:83d68880-->
::: {.slide title="Por Que uma Rede Treinada Sustenta Muitos Amostradores"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:ee74887b-->
- **O treinamento depende apenas de marginais em instantes isolados $p_t(\mathbf{x}_t)$:** a perda de regressão nunca depende da transição conjunta $q(\mathbf{x}_s, \mathbf{x}_t \mid \mathbf{x}_0)$ entre dois níveis de ruído $s < t$.

<!--en:4a488913-->
- **Famílias reversas não markovianas (Song, Meng e Ermon, 2020):** qualquer transição $t \to s$ que preserve a marginal $\mathcal{N}(\alpha_s\mathbf{x}_0, \sigma_s^2\mathbf{I})$ é compatível com o preditor treinado $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$.

<!--en:bd3829ad-->
- **Três alavancas para amostragem rápida:** estocasticidade $\eta$, solucionadores de EDO de ordem superior (Heun / multipasso) e posicionamento da grade de passos ($\bar\sigma_i$).

<!--en:927163f2-->
::: {.slide title="A Família DDIM: Dividindo o Orçamento de Ruído"}

<!--en:b72e0277-->
[Passos Reversos que Preservam as Marginais]{.kicker}

<!--en:b973674d-->
- **Preservação marginal para todo $\tilde\sigma \in [0, \sigma_s]$:** condicionados em $\mathbf{x}_0$, os termos ortogonais de ruído mantido e ruído novo têm variâncias $(\sigma_s^2 - \tilde\sigma^2) + \tilde\sigma^2 = \sigma_s^2$.

<!--en:d9e6501c-->
- **Parâmetro de estocasticidade $\eta \ge 0$ do DDIM:** escala $\tilde\sigma$ em relação ao desvio padrão a posteriori direto usando $\kappa = \bar\sigma_s/\bar\sigma_t < 1$.

<!--en:e231c8f4-->
::: {.slide title="Comparando DDIM (η = 0, 1) e a Cadeia Ancestral"}

<!--en:7b41db4e-->
[EDO Determinística vs. Cadeias Estocásticas]{.kicker}

<!--en:0891a3fa-->
Escolher $\eta = 0$, $\eta = 1$ ou usar a variância ancestral de Ho et al. define três processos reversos distintos a partir exatamente das mesmas previsões da rede $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$:

<!--en:23630098-->
- **$\eta = 0$ (DDIM determinístico = EDO de Euler):** $\tilde\sigma = 0$, logo $\mathbf{x}_s = \alpha_s\hat{\mathbf{x}}_0 + \sigma_s\hat{\boldsymbol\epsilon}$, ou $\bar{\mathbf{x}}_s = \bar{\mathbf{x}}_t + (\bar\sigma_s - \bar\sigma_t)\hat{\boldsymbol\epsilon}$ — um passo exato de Euler de $d\bar{\mathbf{x}}/d\bar\sigma = \hat{\boldsymbol\epsilon}$.

<!--en:90054787-->
- **$\eta = 1$ (DDIM com variância a posteriori):** $\tilde\sigma^2 = \sigma_s^2(1 - \kappa^2)$ é a variância condicional exata de $q(\mathbf{x}_s \mid \mathbf{x}_t, \mathbf{x}_0)$ (exata quando os dados consistem em um único ponto).

<!--en:e45ea57b-->
- **Cadeia ancestral:** usa a variância maior do passo direto $\sigma_t^2(1 - \kappa^2) = (\sigma_t^2/\sigma_s^2)\tilde\sigma_{\eta=1}^2$ (exata para dados $\mathcal{N}(\mathbf{0}, \mathbf{I})$ em VP).

<!--en:06b4d705-->
::: {.slide title="Erro de Salto de Primeira Ordem na Mistura 2D" layout="tight"}

<!--en:b3f03045-->
[Preditor Exato em Diferentes Orçamentos de Passos]{.kicker}

<!--en:3d5ba352-->
Executar o DDIM ($\eta = 0, 1$) e a cadeia ancestral com o preditor exato da mistura `pred_exact` a partir de $20{,}000$ partidas em $N \in \{5, 10, 20, 50, 200, 1000\}$ passos isola o erro puro de discretização:

<!--en:a7467eb7-->
- **Convergência de primeira ordem $O(1/N)$:** a distância média $L_2$ das amostras com $\eta = 0$ até a trajetória de 1000 passos cai pela metade cada vez que $N$ dobra ($0.40$ em $5$ passos $\to$ $0.21$ em $10$ $\to$ $0.04$ em $50$).

<!--en:e13a16b0-->
- **Contração sistemática das modas em passos largos:** em $N = 10$ passos, o DDIM determinístico ($\eta = 0$) contrai a dispersão intramoda para **$0.38$** (vs. $0.48$ nos dados reais), pois manter $\hat{\boldsymbol\epsilon}$ constante ao longo de um salto remove ruído em excesso.

<!--en:a93e9303-->
::: {.slide title="Erro de Salto de Primeira Ordem na Mistura 2D (cont.)" layout="tight"}

<!--en:b3f03045-2-->
[Preditor Exato em Diferentes Orçamentos de Passos]{.kicker}

<!--en:f0d504a6-->
- **Por que $\eta = 1$ contrai ainda mais ($0.32$):** substituir o ruído mantido correlacionado $\hat{\boldsymbol\epsilon}$ por ruído novo ortogonal $\boldsymbol\xi$ elimina o termo cruzado positivo com $\hat{\mathbf{x}}_0$, enquanto a cadeia ancestral infla a dispersão para **$0.52$**.

<!--en:03f24b62-->
::: {.slide title="Integração de Segunda Ordem: Preditor–Corretor de Heun"}

<!--en:b7783c2c-->
[Reduzindo o Erro de Discretização de O(h) para O(h²)]{.kicker}

<!--en:540d9aaa-->
- **Média trapezoidal de inclinações:** dá um passo de tentativa de Euler até $\bar{\mathbf{x}}'$ e calcula a média entre as inclinações inicial e final ($2$ NFEs/passo), reduzindo o erro local de $O(\Delta^2)$ para $O(\Delta^3)$.

<!--en:c81a22c5-->
- **Verificação quantitativa em $\mathcal{N}(\mathbf{0}, \mathbf{I})$ ($\bar\sigma: 1 \to 0.5$):** o fator exato é $0.7906$; Euler fornece $0.7500$ (erro $-0.0406$), enquanto Heun fornece $0.8000$ (erro $4.3\times$ menor, $+0.0094$).

<!--en:df160eb3-->
::: {.slide title="Integradores Exponenciais e Solucionadores Multipasso"}

<!--en:9d90d635-->
[Precisão de Segunda Ordem com Uma Avaliação por Passo]{.kicker}

<!--en:f3b32664-->
- **Coordenadas de integrador exponencial ($\bar{\mathbf{x}} = \mathbf{x}/\alpha_t$):** integram analiticamente a deriva linear, deixando $d\bar{\mathbf{x}}/d\bar\sigma = \hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}, \bar\sigma)$ governada puramente pela rede neural.

<!--en:fa9977c7-->
- **Adams–Bashforth de segunda ordem (`multistep_sample` / DPM-Solver++):** reutiliza a inclinação armazenada $\hat{\boldsymbol\epsilon}'$ do passo anterior $\Delta'$ para extrapolar linearmente até o ponto médio a **1 NFE por passo**.

<!--en:7d1a2af9-->
::: {.slide title="Posicionamento da Grade de Passos: Linear vs. VP vs. Grades EDM"}

<!--en:e636bdeb-->
[Onde um Solucionador Deve Gastar Suas Avaliações?]{.kicker}

<!--en:d014ea05-->
Karras et al. (2022) desacoplaram a **grade de passos de amostragem** $\{\bar\sigma_0, \ldots, \bar\sigma_N\}$ do cronograma de treinamento, propondo a **grade EDM** polinomial espaçada uniformemente em $\bar\sigma^{1/\rho}$ ($\bar\sigma_{\max} = 80, \bar\sigma_{\min} = 0.002, \rho = 7$):

<!--en:221b167d-->
- **Contraste na alocação de $\bar\sigma = \sigma/\alpha$:** em um orçamento de 10 passos, as grades VP e EDM gastam $4$ passos em ruído muito alto ($\bar\sigma > 4$, onde as imagens são quase puro ruído gaussiano e as trajetórias são retas), enquanto a grade linear salta $\infty \to 9 \to 4$ e posiciona **$7$ de seus $10$ passos na faixa crítica de formação de estrutura $\bar\sigma \in [0.11, 4.0]$**.

<!--en:479480f9-->
::: {.slide title="Amostradores Determinísticos vs. Estocásticos em Vestuário"}

<!--en:f61326be-->
[Comparação Empírica em Diferentes Números de Passos]{.kicker}

<!--en:3a9c6776-->
Na U-Net condicional por classe treinada no Fashion-MNIST, avalia-se a FD de 1000 amostras em três sorteios pareados de ruído (média $\pm$ semiamplitude; o piso real-vs.-real fica em torno de $0.9$, com semiamplitude de $0.15$–$0.2$):

<!--en:de1648c2-->
- **O DDIM determinístico ($\eta = 0$) domina em todo orçamento $\le 200$ passos:** obtém FD de um terço até quase metade menor que $\eta = 1$ entre $10$ e $200$ passos e, em $50$ passos ($\approx 1.7$–$1.8$), já se aproxima do platô de $1{,}000$ passos ($\approx 1.3$).

<!--en:9ec3b90f-->
- **Por que a cadeia ancestral falha em $\le 100$ passos:** sua variância do passo direto $\sigma_t^2(1 - \kappa^2)$ injeta ruído excessivo para imagens em grades grossas, marcando $\mathrm{FD} \approx 8$–$11$ em $50$ passos (pior que o DDIM de 10 passos, em cerca de $5.4$) e apenas empatando com $\eta = 0$ em $1{,}000$ passos.

<!--en:b62e53aa-->
::: {.slide title="Ordem do Solucionador vs. Grade de Passos com Avaliações Iguais"}

<!--en:46fccc65-->
[Comparando Solucionadores de Euler, Heun e Multipasso]{.kicker}

<!--en:6c65ad2f-->
Comparar Euler, Heun ($2$ NFEs/passo) e Adams–Bashforth multipasso de segunda ordem ($1$ NFE/passo) com o mesmo número de **avaliações de função da rede (NFE)** em três grades mostra uma forte interação entre posicionamento da grade e ordem do solucionador:

<!--en:287de2eb-->
::: {.slide title="Convergência da FD vs. Avaliações de Função da Rede"}

<!--en:fbaeacd5-->
[Alcançando o Platô Assintótico do Modelo]{.kicker}

<!--en:cd0329d5-->
Traçar a FD contra o total de avaliações da rede em eixos log–log mostra quão rapidamente cada solucionador satura o teto assintótico de qualidade do modelo ($\mathrm{FD} \approx 1.15$–$1.30$):

<!--en:0e455f05-->
- **20 avaliações bastam com Heun de segunda ordem:** na grade linear, Heun atinge $\mathrm{FD} \approx 1.2$–$1.3$ com apenas $20$ avaliações ($11$ passos) — igualando $1{,}000$ passos ancestrais com **$1/50\text{th}$ da computação**.

<!--en:0f6bc60d-->
- **50 avaliações para multipasso, 50 a 100 para Euler:** o solucionador multipasso atinge $\approx 1.2$–$1.3$ em $50$ avaliações na grade linear; Euler ainda marca $\approx 1.4$–$1.5$ nesse ponto.

<!--en:c9a3263b-->
- **Por que as grades EDM ficam atrás em $10$–$20$ NFEs aqui:** gastar $40\%$ dos passos em $\bar\sigma > 4$ deixa poucos passos para o regime intermediário onde as peças $28 \times 28$ se formam.

<!--en:b6849935-->
::: {.slide title="Erro de Trajetória vs. FD sob Orientação (γ = 1, 2)"}

<!--en:a684a361-->
[Comparando Solucionadores contra uma Referência de 200 NFEs]{.kicker}

<!--en:d5c4a253-->
Menor FD significa sempre menor erro de integração da EDO por imagem? Mede-se a distância RMS por pixel até uma referência de Heun com 200 NFEs ao lado da FD em $\gamma = 1$ (condicional sem orientação) e $\gamma = 2$ (CFG):

<!--en:f9e1a285-->
- **FD distribucional vs. precisão pontual da trajetória:** em $10$ NFEs ($\gamma = 1$), Heun apresenta erro RMS pontual *maior* que Euler ($0.12$–$0.13$ vs. cerca de $0.1$), mas **metade da FD** (cerca de $1.6$ vs. cerca de $3.2$): Euler borra as imagens em direção à média, enquanto Heun desenha peças nítidas que ultrapassam ligeiramente a trajetória exata.

<!--en:66920238-->
- **Sob orientação ($\gamma = 2$), o multipasso vence:** extrapolar $(1-\gamma)\mathbf{u}_\varnothing + \gamma\mathbf{u}_c$ enrijece a EDO; o multipasso de segunda ordem obtém tanto o menor erro RMS de trajetória quanto alcança o platô de FD em $\gamma = 2$ já com $50$ avaliações.

<!--en:fead584f-->
::: {.slide title="Visualizando Artefatos dos Amostradores com Ruído Compartilhado"}

<!--en:36b77850-->
[Convergência Determinística vs. Granulação Ancestral]{.kicker}

<!--en:6b03ffdb-->
Gerar oito peças a partir exatamente do mesmo ruído inicial $\mathbf{z}$ e dos mesmos rótulos de classe nos quatro amostradores torna a tabela quantitativa visível de imediato:

<!--en:4c0fab78-->
- **Linha 1 (Ancestral, 50 passos):** o excesso de variância do passo direto deixa granulação sal-e-pimenta visível nos fundos e nos tecidos.

<!--en:07fdb450-->
- **Linha 2 (DDIM, 10 passos):** suaviza estampas finas e bordas de gola.

<!--en:83d39a60-->
- **Linhas 3 e 4 (DDIM 50 vs. Heun 20 NFEs):** coincidem coluna por coluna em pose, sombreamento e detalhes nítidos — confirmando que ambos convergem para o mesmo mapa determinístico da EDO.

<!--en:56d0473d-->
::: {.slide title="Protocolo Prático para Selecionar um Amostrador"}

<!--en:ddfced43-->
[Como Ajustar a Amostragem para um Novo Modelo]{.kicker}

<!--en:1e410eda-->
Como o número ótimo de passos depende da resolução das imagens, do cronograma de treinamento e da escala de orientação $\gamma$, use um protocolo pareado de duplicação sempre que implantar um novo modelo:

<!--en:88b1ce0e-->
1. **Fixe sementes pareadas de ruído e uma métrica calibrada:** sorteie um tensor fixo de ruído de validação $\mathbf{Z}$ ($n \ge 1{,}000$) e meça a FD contra o piso de referência real-vs.-real no mesmo $n$.

<!--en:c9793c4d-->
2. **Comece determinístico na grade nativa de treinamento do modelo:** use Heun de segunda ordem (para $\gamma = 1$) ou multipasso de segunda ordem / DPM-Solver++(2M) (para geração guiada $\gamma > 1$) na grade do caminho de treinamento.

<!--en:d0b27102-->
3. **Dobre as NFEs até que a FD mude menos que a variação entre sementes:** quando dobrar as avaliações ($10 \to 20 \to 50 \to 100$) alterar a FD menos do que a amplitude entre sementes, o erro de discretização do solucionador é desprezível — qualquer distância restante até o piso real vem da capacidade do modelo ou de erro de treinamento.

<!--en:3b9842a6-->
::: {.slide title="Inversão Determinística da EDO: Da Imagem ao Código Latente"}

<!--en:95218bad-->
[Executando a EDO de Fluxo de Probabilidade no Sentido Direto]{.kicker}

<!--en:2b3bfc29-->
Como a EDO de fluxo de probabilidade é determinística e reversível, executar passos de Euler no sentido crescente de $t = 0$ até $1$ (`ddim_invert`) codifica qualquer imagem real $\mathbf{x}_0$ em um código latente de ruído $\mathbf{z} = \mathbf{x}_1$:

<!--en:35d96e43-->
::: {.slide title="Analisando o Erro de Ida e Volta da Inversão e a Norma do Código"}

<!--en:27f9d156-->
[Por Que Códigos Invertidos São Mais Estreitos Que N(0, I)]{.kicker}

<!--en:b6a4250b-->
- **Descompasso local de inclinação:** o Euler direto ($t \to t'$) avalia $\hat{\boldsymbol\epsilon}$ na extremidade inferior $t$, enquanto o Euler reverso ($t' \to t$) avalia $\hat{\boldsymbol\epsilon}$ na extremidade superior $t'$.

<!--en:b4cb1a1f-->
- **Erro de discretização, não irregularidade do campo:** conforme o número de passos sobe $10 \to 50 \to 200$, o MSE de ida e volta cai mais de $100\times$ ($\approx 0.035 \to \approx 0.003 \to 0.0002$) tanto na U-Net quanto no oráculo 2D exato.

<!--en:54f5ad84-->
- **Contração da norma do código (`std` $\approx 0.7$–$0.85 < 1$):** o Euler direto subamplifica a variância em caminhos curvos.

<!--en:05f31c43-->
::: {.slide title="Interpolação Esférica (Slerp) no Espaço Latente"}

<!--en:919a23ac-->
[Transitando entre Duas Imagens Reais]{.kicker}

<!--en:c3acfe97-->
Por que não se pode interpolar linearmente ($(1 - u)\mathbf{z}_0 + u\mathbf{z}_1$) entre dois códigos de ruído invertidos $\mathbf{z}_0, \mathbf{z}_1 \in \mathbb{R}^{784}$?

<!--en:50f414de-->
- **O risco de colapso de norma em alta dimensão:** dois vetores gaussianos independentes em $d = 784$ dimensões são quase ortogonais ($\omega \approx \pi/2$) com norma $r \approx \sqrt{d}$. Seu ponto médio linear $\frac{1}{2}(\mathbf{z}_0 + \mathbf{z}_1)$ tem norma $r / \sqrt{2} \approx 0.71\,r$ — caindo completamente fora da casca esférica de $\mathcal{N}(\mathbf{0}, \mathbf{I})$ onde o removedor de ruído foi treinado.

<!--en:583f37ca-->
- **Interpolação linear esférica (Slerp):** gira ao longo do grande círculo de raio constante $r$ que conecta $\mathbf{z}_0$ e $\mathbf{z}_1$ com ângulo $\cos\omega = \frac{\mathbf{z}_0^\top \mathbf{z}_1}{\|\mathbf{z}_0\|\|\mathbf{z}_1\|}$:
  $$\mathbf{z}_u = \frac{\sin\big((1 - u)\omega\big)\,\mathbf{z}_0 + \sin(u\omega)\,\mathbf{z}_1}{\sin\omega}, \qquad u \in [0, 1]$$

<!--en:a65a007d-->
::: {.slide title="Editando por Adição Parcial de Ruído (SDEdit)" layout="tight"}

<!--en:817483fd-->
[Trocando Fidelidade à Entrada por Realismo das Amostras]{.kicker}

<!--en:b5bc8d8d-->
Dado um rascunho grosseiro do usuário ou uma composição borrada $\mathbf{y}$ (aqui as 10 silhuetas borradas das médias de classe, $\mathrm{FD} \approx 87$), o **SDEdit** (Meng et al., 2022) corrompe $\mathbf{y}$ até um instante intermediário $t_0 \in (0, 1]$ e integra de trás para frente de $t_0$ até $0$:

<!--en:cc6d139e-->
- **$t_0 = 0.3$ pequeno (alta fidelidade, baixo realismo):** mantém pequeno o MSE por pixel até a entrada ($\approx 0.02$), mas o ruído é fraco demais para apagar o borramento artificial ($\mathrm{FD} \approx 30$).

<!--en:e0d7ade2-->
- **Ponto ideal $t_0 = 0.7$:** o ruído apaga o borramento de alta frequência enquanto $\alpha_{0.7} = 0.3$ preserva a pose e a silhueta globais, sintetizando texturas nítidas ($\mathrm{FD} \approx 4$).

<!--en:6a14dc9b-->
- **Ruído total $t_0 = 1.0$:** esquece $\mathbf{y}$ por completo ($\mathrm{FD}$ abaixo de $2$).

<!--en:cf2dca5a-->
::: {.slide title="Editando por Adição Parcial de Ruído (SDEdit) (cont.)"}

<!--en:817483fd-2-->
[Trocando Fidelidade à Entrada por Realismo das Amostras]{.kicker}

<!--en:7e58945b-->
À medida que $t_0$ cresce, aumenta a distância até a entrada $\mathbf{y}$ enquanto a FD diminui:

<!--en:53c32f85-->
::: {.slide title="Inpainting Zero-Shot por Substituição"}

<!--en:96b81cd3-->
[Condicionando em Observações Parciais de Pixels]{.kicker}

<!--en:0a69ec22-->
Dados pixels conhecidos $\mathbf{y}$ em uma máscara binária $\mathbf{m} \in \{0, 1\}^{28 \times 28}$ (aqui a metade superior de uma imagem), o **inpainting por substituição** (Song et al., 2021) executa passos padrão de DDIM e sobrescreve a região mascarada em cada nível $s$ com uma nova cópia ruidosa de $\mathbf{y}$:

<!--en:45c76bff-->
- **Sem necessidade de retreinar:** preenchimentos variados para a metade inferior emergem de diferentes sorteios de ruído inicial.

<!--en:42d2eda1-->
- **Limitação na emenda de fronteira:** como o passo não mascarado e a sobrescrita ocorrem separadamente, descompassos de textura podem surgir na emenda da linha 14 (corrigidos pelos passos de reamostragem em vaivém do RePaint; Lugmayr et al., 2022).

<!--en:567c26bf-->
::: {.slide title="Teste de Conceitos: Geometria de DDIM, Heun e Slerp"}

<!--en:929b7671-->
[Teste de Conceitos]{.kicker}

<!--en:6b539ce5-->
Teste sua compreensão dos solucionadores rápidos de difusão e da inversão determinística:

<!--en:8ef7ae23-->
1. **Fração de substituição de ruído em $\eta = 1$:** em uma grade VP de 10 passos, o primeiro passo desce de $\bar\sigma_t = 152$ para $\bar\sigma_s = 59$. Como $\mathrm{SNR} = 1/\bar\sigma^2$, qual fração $f = 1 - \mathrm{SNR}_t/\mathrm{SNR}_s$ da variância de ruído no nível $s$ é substituída por ruído novo $\boldsymbol\xi$ quando $\eta = 1$?

<!--en:5ccbe724-->
2. **Por que a amostragem ancestral granula em 50 passos:** por que a cadeia ancestral de 50 passos produz imagens granuladas ($\mathrm{FD} \approx 8$–$11$) enquanto o DDIM de 50 passos ($\eta = 0$) sai nítido ($\mathrm{FD} \approx 1.7$–$1.8$), embora ambos empatem em $1{,}000$ passos?

<!--en:7b1b1db8-->
3. **Quando a inversão de ida e volta do DDIM é exata?** Sob um oráculo exato de velocidade, para qual distribuição de dados `ddim_sample(ddim_invert(x0))` é exato em apenas $1$ passo, e por que falha a interpolação linear entre dois códigos $\mathbf{z}_0, \mathbf{z}_1$?

<!--en:557b98b6-->
**Respostas:**

<!--en:bf7b2738-->
1. $\kappa^2 = \mathrm{SNR}_t / \mathrm{SNR}_s = (\bar\sigma_s / \bar\sigma_t)^2 = (59 / 152)^2 \approx 0.151$, logo $f = 1 - \kappa^2 \approx \mathbf{84.9\%}$ da variância de ruído é substituída por ruído novo.

<!--en:e459bb30-->
2. A cadeia ancestral injeta a variância do passo direto $\sigma_t^2(1 - \kappa^2) = (\sigma_t^2/\sigma_s^2)\tilde\sigma_{\eta=1}^2$. Em uma grade de 50 passos sob baixo ruído, $\sigma_t^2/\sigma_s^2 \gg 1$, injetando ruído excessivo quando a peça já está quase determinada; em $1{,}000$ passos, $\sigma_t^2/\sigma_s^2 \approx 1$.

<!--en:b916dd2e-->
3. A inversão é exata em 1 passo quando $\hat{\boldsymbol\epsilon}$ é constante ao longo das trajetórias (um único ponto de dados). Para dois códigos ortogonais de norma $r$, o ponto médio linear $\frac{1}{2}(\mathbf{z}_0 + \mathbf{z}_1)$ encolhe em norma para $r/\sqrt{2} \approx 0.71r$, saindo da casca gaussiana unitária.

<!--en:077f6107-->
::: {.slide title="Resumo: Amostradores Rápidos, Inversão e Edição"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:2749fff8-->
| Método / ferramenta | Regra de atualização em $(\bar{\mathbf{x}}, \bar\sigma) = (\mathbf{x}/\alpha, \sigma/\alpha)$ | Ordem e custo por passo | Resultado empírico principal e papel |

<!--en:3b9db009-->
| **DDIM ($\eta = 0$)** | $\bar{\mathbf{x}}_s = \bar{\mathbf{x}}_t + (\bar\sigma_s - \bar\sigma_t)\hat{\boldsymbol\epsilon}_t$ | 1ª ordem ($O(h)$), 1 NFE | Euler exato na EDO de fluxo; requer $50$–$100$ NFEs para atingir o platô |

<!--en:b2f79ceb-->
| **DDIM estocástico ($\eta > 0$)** | $\mathbf{x}_s = \alpha_s\hat{\mathbf{x}}_0 + \sqrt{\sigma_s^2 - \tilde\sigma^2}\hat{\boldsymbol\epsilon} + \tilde\sigma\boldsymbol\xi$ | EDE de 1ª ordem, 1 NFE | $\eta = 1$ usa variância a posteriori; fica atrás de $\eta = 0$ em $\le 200$ passos |

<!--en:dd654f99-->
| **Método de Heun** | Média das inclinações inicial e de tentativa de Euler | 2ª ordem ($O(h^2)$), 2 NFEs | Atinge o platô assintótico de FD em **$20$ NFEs** na grade linear |

<!--en:ab614edd-->
| **Multipasso (AB2 / DPM++)** | $\bar{\mathbf{x}}_t + \Delta\big(\hat{\boldsymbol\epsilon}_t + \frac{\Delta}{2\Delta'}(\hat{\boldsymbol\epsilon}_t - \hat{\boldsymbol\epsilon}')\big)$ | 2ª ordem ($O(h^2)$), 1 NFE | Reutiliza inclinação anterior; melhor solucionador sob CFG ($\gamma = 2$) |

<!--en:8689de0c-->
| **Inversão DDIM e Slerp** | Euler direto $t: 0 \to 1$; arco de grande círculo | Erro de ida e volta $O(h)$ | Codifica imagens reais em códigos de ruído $\mathbf{z}$ preservando $\|\mathbf{z}\|$ |

<!--en:4258547b-->
| **SDEdit e Inpainting** | Parte de $t_0 \in (0, 1)$ ou sobrescreve máscara $\mathbf{m}$ | Zero-shot (sem retreinar) | $t_0$ equilibra fidelidade vs. realismo; sobrescrita de máscara preenche regiões ausentes |
