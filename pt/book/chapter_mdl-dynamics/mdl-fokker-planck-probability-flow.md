<!--en:5deb788f-->
# A Equação de Fokker–Planck e o Fluxo de Probabilidade

<!--en:723a8449-->
A seção anterior simulou o processo de Ornstein–Uhlenbeck, a equação diferencial estocástica $dX=-X\,dt+\sqrt2\,dW$ que puxa uma partícula em direção à origem enquanto a sacode com ruído. Cada execução sorteou trajetórias diferentes, e nenhuma trajetória individual pode ser prevista. Ainda assim, algo se repete de uma execução para a outra. Inicie cem mil partículas em $x=2$ e observe seu histograma no instante $t=0.5$: em toda execução surge a mesma curva em sino, centrada perto de $1.21$ com desvio padrão próximo de $0.80$. A aleatoriedade das trajetórias se cancela na média, e a densidade da nuvem evolui deterministicamente. Qual equação governa esse movimento?

<!--en:1a69af30-->
Adriaan Fokker e Max Planck escreveram essa equação para partículas sujeitas a uma força estacionária e a impulsos aleatórios :cite:`Fokker.1914,Planck.1917`, e Andrey Kolmogorov mostrou que ela rege a densidade de toda difusão :cite:`Kolmogorov.1931`. Ela possui dois termos: a deriva transporta a densidade consigo, e o ruído a suaviza. Essa suavização também pode ser escrita como transporte: um fluxo que leva probabilidade de onde a densidade é alta para onde ela é baixa. Visto no nível da densidade, o ruído atua como uma velocidade determinística.

<!--en:f2ff599e-->
Isso é decisivo para modelos generativos. Um modelo de difusão gera dados executando um processo de adição de ruído em sentido reverso. Nenhum mapa leva o ponto final de uma trajetória ruidosa de volta ao seu ponto inicial, já que muitos pontos iniciais conduzem ao mesmo ponto final. Mas sabemos como a densidade de toda a nuvem mudou, e podemos construir processos cuja densidade evolua no sentido oposto. Um deles é uma equação diferencial ordinária, obtida ao substituir o ruído pelo fluxo para fora; suas partículas exibem o mesmo histograma do processo estocástico em todos os instantes. O outro é novamente um processo estocástico, capaz de transformar ruído em dados. Em ambos, a deriva e a intensidade do ruído ficam à nossa escolha. Uma única grandeza não fica: a direção na qual a log-densidade cresce, em cada ponto e instante.

<!--en:3fe6f6c5-->
Verificamos cada etapa no processo de Ornstein–Uhlenbeck e em uma densidade de “dados” bimodal para a qual essa direção tem forma fechada. Para dados reais ela é desconhecida, e essa é a pergunta que deixamos em aberto para a próxima seção. Mesmo que as deduções se apaguem da memória, três equações devem permanecer: a equação de Fokker–Planck da :eqref:`eq_mdl-dyn-fokker-planck`, a identidade da :eqref:`eq_mdl-dyn-diffusion-as-transport` que converte seu termo de suavização em transporte, e a família de processos reversos da :eqref:`eq_mdl-dyn-reverse-family`. Quem já domina o teorema da divergência pode pular a :numref:`sec_mdl-dyn-vector-calculus`, e a fórmula de verossimilhança e o cálculo do viés ao final podem aguardar uma segunda leitura.

<!--en:3d4de2cc-->
## De Trajetórias a Densidades

<!--en:b8bb2d34-->
### Trajetórias e Marginais

<!--en:6373d13a-->
Toda EDE nesta seção tem a forma

<!--en:43f40f67-->
com uma deriva $\mathbf{f} : \mathbb{R}^d \times [0, T] \to \mathbb{R}^d$, uma amplitude escalar de ruído $g(t)$, um movimento browniano $d$-dimensional $\mathbf W$ e uma condição inicial aleatória $\mathbf{X}_0 \sim p_0$. Ao longo de um passo curto, a partícula se desloca por $\mathbf f\,dt$ somado a um impulso gaussiano independente de variância $g^2\,dt$ em cada coordenada.

<!--en:8acbd7ce-->
Uma realização do movimento browniano produz uma trajetória $\mathbf{X}_t$, diferente a cada execução. O objeto desta seção é, em vez disso, a densidade $p_t(\mathbf{x})$ da variável aleatória $\mathbf{X}_t$, chamada de **marginal temporal**. Ela toma a média sobre ambas as fontes de aleatoriedade — o sorteio de $\mathbf{X}_0$ e o ruído pelo caminho —, e essa média a torna determinística.

<!--en:3aac8262-->
Nosso processo recorrente é o processo de Ornstein–Uhlenbeck (OU) da :numref:`sec_mdl-ornstein-uhlenbeck`, $dX = -\theta X\,dt + g\,dW$. Iniciado em um ponto fixo $X_0 = x_0$, sua marginal é o kernel gaussiano, que escrevemos como

<!--en:6649c4d8-->
Adotamos $\theta = 1$ e $g = \sqrt{2}$ ao longo de toda a seção, de modo que a variância satura em $g^2/(2\theta)=1$ e a lei estacionária é $\mathcal{N}(0, 1)$. A deriva move o centro da nuvem e o ruído a alarga; a equação de Fokker–Planck converterá ambas as ações em operadores sobre $p_t$.

<!--en:24fd990a-->
### Marginais Simuladas

<!--en:a2355ded-->
A seção sobre EDEs comparou os momentos de uma nuvem desse tipo com o kernel analítico. Aqui observamos o histograma inteiro: $100{,}000$ partículas partem de $x_0 = 2$ e avançam por passos de Euler–Maruyama de tamanho $\Delta t = 0.002$ (:numref:`sec_mdl-euler-maruyama`), e em $t=0.1$, $0.5$ e $2$ a nuvem é comparada com sua densidade gaussiana exata.

<!--en:41271ca0-->
Em cada um dos três instantes, o histograma assenta sobre a curva correspondente. Pela :eqref:`eq_mdl-dyn-ou-marginal`, as curvas têm média $2e^{-t}$ e desvio padrão $\sqrt{1-e^{-2t}}$; elas vêm diretamente da fórmula, sem ajuste empírico à nuvem. Em $t = 2$, a média ainda vale $2e^{-2}\approx0.27$, a cerca de um quarto de desvio padrão da estacionária $\mathcal{N}(0, 1)$: esquecer o ponto de partida leva tempo. Trata-se de uma única execução, mas as três curvas com as quais ela coincide não contêm aleatoriedade alguma. Uma segunda execução diferiria em cada trajetória individual e reproduziria exatamente as mesmas curvas. É hora de encontrar a equação que as governa.

<!--en:44670dc0-->
## A Equação de Fokker–Planck

<!--en:04849f06-->
Uma trajetória estocástica não pode ser diferenciada no tempo, mas a média de uma função suave de $\mathbf X_t$ sobre todas as trajetórias pode. Transformar uma afirmação sobre médias em uma afirmação sobre a densidade exige transferir derivadas da função para a densidade, o que requer três fatos sobre campos em $\mathbb R^d$.

<!--en:f6675c26-->
### Divergente, Laplaciano e Integração por Partes

<!--en:da7698ce-->
Os três são construídos a partir do gradiente da :numref:`sec_mdl-multivariable_calculus`, e cada um possui um significado físico que voltaremos a usar. Sejam $\mathbf{u} : \mathbb{R}^d \to \mathbb{R}^d$ um campo vetorial suave, imaginado como a velocidade de um fluido, e $\psi : \mathbb{R}^d \to \mathbb{R}$ um campo escalar suave.

<!--en:c20c886b-->
**Divergente.** Queremos saber quanto fluido sai de uma pequena caixa por unidade de tempo. O **divergente** de $\mathbf u$ é o campo escalar

<!--en:ff5cd6fa-->
Ele representa a taxa líquida com que o fluido deixa uma caixa infinitesimal em torno de $\mathbf{x}$, dividida pelo volume da caixa: positivo em uma fonte, negativo em um sumidouro. Dois campos no plano ilustram os extremos. O campo expansivo $\mathbf u=(x_1,x_2)$ tem $\nabla\cdot\mathbf u=1+1=2$, de modo que toda caixa de área $A$ perde fluido à taxa $2A$, onde quer que esteja. Já a rotação $\mathbf u=(-x_2,x_1)$ tem $\nabla\cdot\mathbf u=0+0=0$: o fluido circula, e nenhuma caixa ganha nem perde massa. Divergente nulo não significa, portanto, campo nulo. A :numref:`fig_mdl-dyn-divergence-boxes` confere ambas as afirmações em uma caixa.

<!--en:8596b229-->
![O divergente como fluxo líquido de saída, na caixa de lado $0.5$ centrada em $(0.6,0.4)$. Cada seta verde indica a componente normal do campo no ponto médio de um lado, apontando para fora na saída e sobre o lado na entrada. (a) Para $\mathbf u=(x_1,x_2)$, o fluido entra pelos lados esquerdo e inferior e sai pelos lados direito e superior; a saída supera a entrada em $2\times$ a área. (b) Para a rotação $\mathbf u=(-x_2,x_1)$, a entrada pelos lados direito e inferior iguala a saída pelos outros dois.](../img/mdl-dyn-divergence-boxes.svg)

<!--en:9ab22b6a-->
Somar o fluxo de saída de muitas caixas pequenas cancela todas as faces internas, restando apenas o fluxo através da fronteira externa. Esse é o **teorema da divergência**: para uma região limitada $\Omega$ com normal unitária externa $\mathbf{n}$,

<!--en:dc9fdda4-->
O divergente total no interior de uma região é igual ao fluxo líquido que atravessa sua fronteira para fora. Em uma dimensão, reduz-se ao teorema fundamental do cálculo, $\int_a^b u'(x)\,dx = u(b) - u(a)$. Utilizamos o teorema sem demonstração; ele é demonstrado em qualquer livro de cálculo em várias variáveis.

<!--en:9d08c5cb-->
**Laplaciano.** Queremos medir como o valor de uma função se compara com o de sua vizinhança. O **laplaciano** é o divergente do gradiente (diante de uma função, $\Delta$ denota esse operador, e não um incremento como em $\Delta t$),

<!--en:5ef247a9-->
Ele compara $\psi$ em um ponto com sua média sobre uma pequena esfera de raio $r$ em torno desse ponto: essa média vale $\psi(\mathbf{x}) + \frac{r^2}{2d}\Delta \psi(\mathbf{x}) + O(r^4)$, como demonstra o Exercício :exref:`ex_mdl-fokker-planck-probability-flow-laplacian-averaging`. Em uma dimensão, com $\psi(x)=x^2$, a “esfera” é o par de pontos $x\pm r$, a média é $\frac12\big((x-r)^2+(x+r)^2\big)=x^2+r^2$, e $\frac{r^2}{2}\psi''=r^2$, de modo que a fórmula vale sem resto (em $x=1$ e $r=0.3$, a média é $1.09$). Assim, $\Delta \psi > 0$ significa que $\psi$ está abaixo da média de sua vizinhança. Laplaciano nulo tampouco significa função constante: $\psi=x_1^2-x_2^2$ tem $\Delta \psi=2-2=0$ e coincide com sua média sobre qualquer círculo.

<!--en:d5f8ad32-->
**Integração por partes.** Esta é a versão $d$-dimensional da regra unidimensional da :numref:`subsec_mdl-integration-by-parts`, sendo a ferramenta que transfere uma derivada de um fator para o outro. Se $\psi$ e $\mathbf{u}$ são suaves e $\psi\,\mathbf u$ decai suficientemente rápido no infinito (nesta seção, porque $\psi$ se anula fora de um conjunto limitado ou porque ambos os fatores têm caudas gaussianas), então

<!--en:46d98936-->
A derivada passa de $\mathbf u$ para $\psi$, e o sinal se inverte.

<!--en:0929cfd6-->
**Demonstração.** A regra do produto fornece $\nabla \cdot (\psi \mathbf{u}) = \nabla \psi \cdot \mathbf{u} + \psi\, \nabla \cdot \mathbf{u}$. Integre ambos os membros sobre uma bola de raio $R$ e faça $R \to \infty$. Pelo teorema da divergência, o lado esquerdo é o fluxo de $\psi\mathbf{u}$ através da esfera de raio $R$, que tende a zero sob a hipótese de decaimento. $\blacksquare$

<!--en:9df5453d-->
Aplicada duas vezes — primeiro com $\mathbf{u} = \nabla p$ e depois trocando os papéis —, ela transfere todo um laplaciano através do sinal de integração, e os dois sinais negativos se cancelam: $\int \psi\, \Delta p = -\int\nabla \psi\cdot\nabla p = \int p\, \Delta \psi$.

<!--en:a6416302-->
### Do Lema de Itô à EDP

<!--en:5d25c5a3-->
Deduzimos agora a equação para $p_t$. Em toda a análise, supomos que $\mathbf f$ seja continuamente diferenciável em $\mathbf x$ e contínua em $t$, que $g$ seja contínua, que $p_t$ seja suave e positiva, e que derivadas em $t$ possam ser tomadas sob o sinal de integração.

<!--en:00f83b33-->
A ideia é observar a nuvem por meio de médias. Se $\phi$ for uma função suave de perfil local igual a $1$ em uma pequena caixa e a $0$ fora de uma caixa ligeiramente maior, então $\mathbb{E}[\phi(\mathbf{X}_t)]$ aproxima a probabilidade da caixa. Saber como toda média desse tipo varia no tempo determina como a própria densidade varia. Tome, portanto, qualquer **função de teste** suave $\phi : \mathbb{R}^d \to \mathbb{R}$ que se anule fora de um conjunto limitado.

<!--en:f991ded3-->
O lema de Itô (:numref:`sec_mdl-ito-lemma`) é a regra da cadeia para trajetórias de EDEs. Para $d\mathbf X=\mathbf f\,dt+\mathbf G\,d\mathbf W$, ele acrescenta à regra da cadeia ordinária o termo de segunda ordem $\tfrac12\sum_{ij}(\mathbf G\mathbf G^\top)_{ij}\,\partial_i\partial_j\phi$, porque o quadrado do incremento browniano $(dW)^2$ tem ordem $dt$ em vez de ser desprezível. Com $\mathbf{G} = g(t)\, \mathbf I$, esse termo reduz-se a $\tfrac12 g^2$ vezes o laplaciano de $\phi$:

<!--en:5a8063f0-->
A função varia por uma parcela de deriva — a regra da cadeia somada à correção laplaciana — e uma parcela de ruído. Tome agora a esperança. A integral de Itô de $g\nabla\phi$ tem média zero, pois cada incremento browniano é independente do integrando avaliado no início daquele incremento (:numref:`sec_mdl-ito-integral`). A parcela de ruído desaparece:

<!--en:c8811a6f-->
A média de $\phi$ varia exatamente à média da taxa fornecida pelo lema de Itô. Ambos os membros são integrais contra a densidade marginal. Escrevendo $\mathbb{E}[\,\cdot\,] = \int (\cdot)\, p_t(\mathbf{x})\, d\mathbf{x}$ e passando $d/dt$ para dentro da integral,

<!--en:890b0a15-->
As derivadas à direita ainda atuam sobre $\phi$; transferimo-las para $p_t$ usando a integração por partes da :eqref:`eq_mdl-dyn-integration-by-parts`. Como $\phi$ se anula fora de um conjunto limitado, não surgem termos de fronteira e nenhuma hipótese de decaimento sobre $p_t$ é necessária. O termo de deriva exige uma integração por partes, com $\psi=\phi$ e $\mathbf u=\mathbf fp_t$; o termo de difusão exige duas, e seus sinais se cancelam:

<!--en:e9bb5405-->
Substituir ambos reúne tudo em uma única integral contra $\phi$:

<!--en:bcd9e346-->
Isso vale para toda função de teste $\phi$. Como a expressão entre colchetes é contínua, e uma função contínua cuja integral contra toda função de teste local vale zero tem de ser identicamente nula (uma função positiva concentrada onde ela fosse positiva daria integral positiva), o colchete se anula ponto a ponto, e $p_t$ resolve a **equação de Fokker–Planck**, também chamada de *equação direta de Kolmogorov*:

<!--en:438eb6f8-->
O primeiro termo é a contribuição da deriva; o segundo, a do ruído. Para um ruído matricial $\mathbf G\,d\mathbf W$, o segundo termo passa a ser $\tfrac12\sum_{ij}\partial_i\partial_j(a_{ij}p_t)$ com $\mathbf a=\mathbf G\mathbf G^\top$; o Exercício :exref:`ex_mdl-fokker-planck-probability-flow-state-dependent-noise` desenvolve o que muda. :citet:`Risken.1996` reúne as inúmeras variantes da equação empregadas em física.

<!--en:b359bd42-->
A dedução fornece apenas uma direção: a marginal da EDE resolve a equação. Mais adiante precisaremos da recíproca — que uma solução iniciada em $p_0$ *seja* a marginal —, e para isso a equação precisa ter solução única. Ela de fato a tem sob condições brandas, satisfeitas por todas as derivas que usamos: $g>0$ e uma deriva lipschitziana em $\mathbf x$ uniformemente em $t$, isto é, com inclinação em $\mathbf x$ limitada por uma mesma constante para todo $t$. Entre densidades de probabilidade com dada lei inicial, a solução é então única (:citet:`Bogachev.Krylov.Rockner.ea.2015` apresentam enunciados precisos). Usamos essa unicidade sem demonstração, indicando explicitamente onde ela entra.

<!--en:98c1c432-->
### A Equação do Calor e os Dois Termos

<!--en:4ee8c4fe-->
Desligue a deriva. A equação de Fokker–Planck reduz-se então à **equação do calor**,

<!--en:d1b88882-->
A densidade sobe onde está abaixo da média de sua vizinhança. Antes de qualquer afirmação geral, verifiquemos isso em um ponto. Tome $g=1$, $d=1$ e $p_t=\mathcal N(0,t)$, a lei do movimento browniano iniciado em $0$. Com $p=e^{-x^2/(2t)}/\sqrt{2\pi t}$, a diferenciação direta fornece $\partial_tp=p\,\big(\tfrac{x^2}{2t^2}-\tfrac1{2t}\big)$ e $\partial_{xx}p=p\,\big(\tfrac{x^2}{t^2}-\tfrac1t\big)$. Em $x=0$, $t=1$: $p=0.399$, $\partial_tp=-0.1995$ e $\tfrac12\partial_{xx}p=-0.1995$. O pico afunda exatamente à taxa prevista pelo laplaciano.

<!--en:b30f59aa-->
De modo mais geral, uma gaussiana $\mathcal N(\mathbf m,v_t\mathbf I)$ resolve a equação do calor quando sua variância cresce como $v_t=v_0+g^2t$ para $g$ constante, ou como $v_t=v_0+\int_0^tg(\tau)^2\,d\tau$ quando $g$ varia no tempo. Essa é a lei $\textrm{Var}(W_t)=t$ do movimento browniano. O ruído puro corresponde à família de *explosão de variância* da :numref:`sec_mdl-why-randomness`, utilizada em modelos de difusão com um $g(t)$ crescente.

<!--en:2959e017-->
Leia agora os dois termos da :eqref:`eq_mdl-dyn-fokker-planck`. O primeiro, $-\nabla \cdot (\mathbf{f} p)$, é *advecção*: reduz a densidade onde a deriva retira mais massa de uma pequena caixa do que traz para dentro. O segundo, $\tfrac12 g^2 \Delta p$, é *difusão*: eleva a densidade onde ela está abaixo da média da vizinhança e a reduz onde está acima. É a correção $(dW)^2 = dt$ de Itô vista no nível da densidade.

<!--en:8212a5d8-->
### Soluções Gaussianas da Equação de OU

<!--en:d37b718d-->
Para o processo OU, conhecemos a resposta em forma fechada, o que permite testar a equação em toda uma família de soluções. Com $f(x) = -\theta x$ em uma dimensão, a :eqref:`eq_mdl-dyn-fokker-planck` escreve-se

<!--en:9f2dd602-->
A incógnita de uma equação diferencial parcial é uma função inteira, raramente obtida à mão. Aqui temos sorte: para uma gaussiana, a equação colapsa em duas equações diferenciais ordinárias, uma para a média e outra para a variância.

<!--en:cf23432a-->
**Proposição (soluções gaussianas da equação de OU).** *Seja $p(x, t) = \mathcal{N}(x; m(t), v(t))$ uma densidade gaussiana com média diferenciável $m(t)$ e variância $v(t) > 0$. Então $p$ resolve a equação de Fokker–Planck de OU se, e somente se,*

<!--en:4ad842c0-->
**Demonstração.** Para uma gaussiana, $\partial_x p = -\frac{x - m}{v}\, p$. Diferenciar diretamente transforma cada membro da EDP em $p$ multiplicada por um polinômio quadrático em $(x - m)$:

<!--en:5e319ad4-->
enquanto, escrevendo $x = (x - m) + m$ no termo de deriva,

<!--en:4996f511-->
Como as funções $1, (x - m), (x - m)^2$ são linearmente independentes, os dois membros coincidem para todo $x$ somente quando seus coeficientes são iguais: $\dot{m} = -\theta m$ pelo termo linear e $\dot{v} = g^2 - 2\theta v$ pelo termo quadrático (o termo constante repete esta última condição). $\blacksquare$

<!--en:95cbf5a7-->
A média decai e a variância relaxa em direção a $g^2/(2\theta)$. Resolver as duas EDOs a partir de $m(0)=m_0$ e $v(0)=v_0$ fornece

<!--en:751a0016-->
Para uma partida pontual, $v_0=0$, recupera-se exatamente o kernel da :eqref:`eq_mdl-dyn-ou-marginal` em todo $t>0$, confirmando que a densidade de transição da :numref:`sec_mdl-ornstein-uhlenbeck` resolve a equação de Fokker–Planck.

<!--en:2db35c03-->
O ponto fixo $\dot m = \dot v = 0$ é $m = 0$, $v = g^2/(2\theta)$: a gaussiana estacionária é o estado estacionário $\partial_t p = 0$ da EDP (o Exercício :exref:`ex_mdl-fokker-planck-probability-flow-stationary-density` a deduz sem supor forma gaussiana). Fazer $\theta = 0$ recupera $\dot v = g^2$ da equação do calor.

<!--en:28a8b1f4-->
Essa sorte tem uma causa e um limite. Como a deriva é linear, uma gaussiana permanece gaussiana e seus dois primeiros momentos formam um sistema fechado. Já para a deriva de poço duplo $f(x)=x-x^3$ do mesmo exercício, a equação para $\mathbb{E}[X^2]$ contém $\mathbb{E}[X^4]$, a de $\mathbb{E}[X^4]$ contém $\mathbb{E}[X^6]$, e a cadeia nunca se fecha.

<!--en:2dfe2d3a-->
### Linearidade e Misturas

<!--en:c6f01e8a-->
Dados reais tampouco são gaussianos; precisamos, portanto, de uma densidade com mais estrutura que ainda possamos acompanhar em forma fechada. Com deriva linear, uma mistura de gaussianas cumpre esse papel. Nossa densidade recorrente de “dados” é

<!--en:c2cc3da6-->
duas modas bem separadas com desvio padrão $0.5$. Um sorteio de $p_0$ escolhe uma componente $\mathcal N(\mu_k,v_k)$ e, em seguida, um ponto dela. Pelo kernel da :eqref:`eq_mdl-dyn-ou-marginal`, $X_t$ é igual a $\alpha_tX_0$ somado a uma variável independente $\mathcal N(0,\sigma_t^2)$. Condicionado na componente, é portanto a soma de duas gaussianas independentes, com média $\alpha_t\mu_k$ e variância $\alpha_t^2v_k+\sigma_t^2$, e tomar a média sobre as componentes fornece a marginal: a mistura das componentes evoluídas. Com $\theta=1$ e $g=\sqrt2$, obtém-se a mistura de $\mathcal N\big(\pm2e^{-t},\,1-0.75\,e^{-2t}\big)$, em forma fechada para todo instante.

<!--en:ee4190d7-->
O mesmo fato decorre diretamente da equação de Fokker–Planck, que é linear em $p$. Uma mistura $w_1p^{(1)}_t+w_2p^{(2)}_t$ de soluções é, portanto, também uma solução e, pela unicidade enunciada após a :eqref:`eq_mdl-dyn-fokker-planck`, coincide com a marginal para a condição inicial mista. Sob OU, cada componente gaussiana segue de forma independente as EDOs de momentos da :eqref:`eq_mdl-dyn-moment-odes`.

<!--en:884adef6-->
Como todos os experimentos daqui em diante usam essa marginal, nós a definimos uma única vez, junto com sua FDA e um amostrador. Os parâmetros ficam como argumentos explícitos para que os exercícios possam alterá-los.

<!--en:37e79d75-->
Com a forma fechada em código, podemos substituí-la diretamente na EDP. Ambos os membros são avaliados em uma grade nos instantes $t=0.25$, $1$ e $3$, aproximando $\partial_t$ por diferença centrada no tempo e as derivadas em $x$ por `np.gradient`. Diferenças finitas deixam um resíduo mesmo para uma solução exata; por isso, a célula utiliza duas grades, sendo a segunda duas vezes mais fina: o erro de truncamento desses esquemas de segunda ordem deve cair por um fator de quatro.

<!--en:edc9233c-->
O resíduo fica de três a cinco ordens de grandeza abaixo de $\partial_tp$ em cada instante ($4\times10^{-6}$ contra $0.44$ em $t=0.25$; em $t=3$ a densidade quase não se move, e $10^{-6}$ compara-se a $3\times10^{-3}$), e a grade mais fina o divide por quatro nos três instantes. O que resta é puro erro de truncamento. O argumento matemático não dependia desse cálculo; a célula serve como proteção contra qualquer deslize no código em que se apoiam todos os experimentos seguintes.

<!--en:132c8017-->
## A Função Escore

<!--en:5e1bb060-->
O termo de suavização da equação de Fokker–Planck revelará ser transporte disfarçado, e a velocidade desse transporte é construída a partir de um único campo: o gradiente de $\log p_t$. A identidade $\nabla p=p\,\nabla\log p$ o insere dentro do laplaciano (:numref:`sec_mdl-continuity-equation`). Como todas as construções daqui em diante dependem desse campo, nós o examinamos primeiro, tendo a mistura como exemplo principal.

<!--en:1479a3a8-->
### Definição e Geometria

<!--en:f3caede8-->
A pergunta é qual direção, a partir de um ponto $\mathbf x$, conduz mais rapidamente a pontos mais prováveis. O **escore** de uma densidade $p_t$ responde a isso:

<!--en:3709530f-->
O escore é um campo vetorial sobre o espaço de dados que aponta ladeira acima na log-densidade. O gradiente é tomado em relação à entrada $\mathbf{x}$, e não aos parâmetros de um modelo; a :numref:`sec_mdl-fisher-divergence` introduziu esse escore dos dados e o contrastou com o escore paramétrico da máxima verossimilhança.

<!--en:ca846ffe-->
O comprimento de $\mathbf s_t$ mede a taxa com que $\log p_t$ cresce, $\|\nabla p_t\|/p_t$. Ele é grande, portanto, onde a densidade é pequena mas está mudando — nas caudas e nos vales entre modas —, e não onde a densidade é alta. O escore se anula nos pontos críticos de $p_t$: modas, mínimos e selas, que sua derivada permite distinguir.

<!--en:25857132-->
Comece por uma gaussiana. Para $p(\mathbf{x}) = \mathcal{N}(\mathbf{x}; \boldsymbol{\mu}, v\mathbf I)$, a log-densidade é $-\|\mathbf{x} - \boldsymbol{\mu}\|^2 / (2v) + \textrm{const}$, logo

<!--en:e101fcf5-->
Essa é a mola linear da :numref:`sec_mdl-fisher-divergence`: puxa em direção à média e torna-se mais rígida quanto menor for a variância. Com $\mu=0$, $v=0.25$ e $x=1$, ela vale $-4$, quatro vezes a tração obtida com variância unitária. Para uma covariância geral, a mola é $-\boldsymbol\Sigma^{-1}(\mathbf{x} - \boldsymbol{\mu})$. A :numref:`fig_mdl-dyn-score-field` mostra o campo de escore de uma densidade bimodal em duas dimensões.

<!--en:106c121a-->
![O escore $\mathbf{s}(\mathbf{x})=\nabla\log p(\mathbf{x})$ de uma mistura gaussiana de duas componentes, traçado sobre curvas de nível da densidade. As setas apontam ladeira acima e se anulam nos pontos críticos; os pontos laranja marcam as duas modas, e o ponto de simetria entre elas é outro zero, com curvatura diferente. As setas têm comprimento real $\|\nabla p\|/p$, limitado em $4$ nas caudas distantes, onde ele cresce ilimitadamente; perto das modas e da sela, são curtas.](../img/mdl-dyn-score-field.svg)

<!--en:7e1f7b00-->
### O Escore de uma Mistura Gaussiana

<!--en:1b9bcac3-->
Nossa densidade de dados é uma mistura, por isso precisamos de seu escore em uma forma que possamos avaliar e interpretar. Para $p(x) = \sum_k w_k\, N_k(x)$ com pesos $w_k$ e componentes $N_k(x)=\mathcal{N}(x; \mu_k, v_k)$, diferencie $\log p$ diretamente:

<!--en:21d566ba-->
O escore da mistura é uma média ponderada das molas das componentes. O peso $r_k(x)$ é a *responsabilidade* da componente $k$, isto é, a probabilidade a posteriori de que um ponto em $x$ tenha vindo dela, como na :numref:`sec_mdl-fisher-divergence`. Para duas componentes com pesos iguais, médias $\pm\mu$ e variância comum $v_0$, as responsabilidades reduzem-se a uma função logística de $x$, e o escore assume a forma fechada

<!--en:d031ed00-->
Perto de cada moda, $\tanh \to \pm 1$ e o escore reduz-se à mola local $-(x \mp \mu)/v_0$. Para a mistura recorrente, com $\mu=2$ e $v_0=0.25$, obtém-se $s_0(x)=8\tanh(8x)-4x$. Em $x = 0$, o escore se anula — o terceiro ponto crítico — e cresce a partir de zero com inclinação

<!--en:3abfdc56-->
Uma inclinação positiva indica que $x=0$ é um mínimo da densidade, atuando como repulsor do fluxo ascendente $\dot x=s_0(x)$. A mistura possui duas modas exatamente quando $\mu^2>v_0$; para $\mu^2\le v_0$, elas se fundem em uma só (Exercício :exref:`ex_mdl-fokker-planck-probability-flow-mode-merging`).

<!--en:636765c7-->
Em código, utilizamos a fórmula geral da :eqref:`eq_mdl-dyn-mixture-score`, com um softmax numericamente estável para as responsabilidades, já que os experimentos posteriores precisam do escore de $p_t$ em todo instante. A forma em tanh, os zeros e a inclinação $60$ servem como verificações da implementação.

<!--en:79b9e352-->
As verificações passam: as duas fórmulas coincidem até a precisão de máquina, e os zeros e a inclinação estão exatamente onde calculamos. O que o gráfico acrescenta é mostrar onde o escore é grande: no vale entre as modas — onde a densidade é quase zero, mas seu logaritmo sobe íngreme rumo a qualquer uma das modas — e nas caudas.

<!--en:c59094b0-->
## A Equação da Continuidade e a EDO de Fluxo de Probabilidade

<!--en:b301868d-->
A equação de Fokker–Planck descreve partículas que se movem ao acaso. Qual lei governa partículas que se movem deterministicamente? Veremos que as duas leis coincidem assim que o ruído é reescrito como uma velocidade.

<!--en:5434c366-->
### Conservação de Probabilidade

<!--en:d5af3bd9-->
Esqueça o ruído por um instante. Suponha que cada partícula siga um campo de velocidades, $\dot{\mathbf{x}} = \mathbf{u}(\mathbf{x}, t)$. A qual EDP sua densidade $q_t$ obedece? Como probabilidade não é criada nem destruída, a massa contida em uma região fixa $\Omega$ só pode variar atravessando sua fronteira. As partículas cruzam um pequeno elemento de superfície da fronteira à taxa dada pelo produto da densidade pela velocidade. Chamamos essa densidade de fluxo de **corrente de probabilidade**, $\mathbf j=q\,\mathbf u$: em cada ponto, ela fornece a taxa, por unidade de área, com que a probabilidade atravessa uma superfície ali posicionada. O balanço de massa da região é

<!--en:1d6af6d8-->
em que o teorema da divergência da :eqref:`eq_mdl-dyn-divergence-theorem` converteu o fluxo através da fronteira em uma integral de volume. A massa interna varia pelo negativo do fluxo líquido de saída. Como $\Omega$ é arbitrária, os integrandos coincidem ponto a ponto, resultando na **equação da continuidade**:

<!--en:13d525ca-->
A densidade em um ponto cai exatamente à taxa com que a corrente diverge ali. Em uma dimensão, o balanço escreve-se $\partial_t \int_a^b q\,dx = j(a) - j(b)$: o que entra em $a$ menos o que sai em $b$. A :numref:`fig_mdl-dyn-fokker-planck-flux` ilustra esse balanço.

<!--en:fd321551-->
![A equação da continuidade como balanço de fluxo. Aqui a velocidade é uma deriva constante $f$ e a densidade é escrita como $p$: a densidade $p(x)$ (azul) é transportada por $f$, gerando a corrente de probabilidade $j(x)=f\,p(x)$. Na janela de $a$ até $b$ no flanco direito do pulso, a massa interna (laranja) cresce à taxa $j(a)-j(b)$, o fluxo líquido de entrada: entra mais corrente em $a$ do que sai em $b$ porque a densidade é maior em $a$.](../img/mdl-dyn-fokker-planck-flux.svg)

<!--en:1c5e2f77-->
O balanço também informa o que ocorre nas bordas do domínio. Em todo $\mathbb R^d$, supomos que a corrente decaia no infinito. Para a equação de Fokker–Planck, isso significa que $\mathbf fp_t$ e $\nabla p_t$ decaem, o que caudas gaussianas garantem mesmo quando a deriva de OU cresce linearmente. Integrar a :eqref:`eq_mdl-dyn-continuity` sobre $\mathbb{R}^d$ fornece então $\frac{d}{dt}\int q_t = 0$: a probabilidade total é conservada. Em um domínio limitado, uma fronteira *refletora* impõe $\mathbf j\cdot\mathbf n=0$, conservando massa ali também, enquanto uma fronteira *absorvente* impõe $q=0$, permitindo que massa escape.

<!--en:77fd497c-->
Dois exemplos simples mostram a equação em ação em uma dimensão. Para uma translação, $u=c$, a equação é $\partial_tq+c\,\partial_xq=0$, resolvida por $q_t(x)=q_0(x-ct)$: o perfil desliza sem mudar de forma. Para uma contração, $u=-x$, cada partícula se move segundo $x(t)=x(0)e^{-t}$, a nuvem encolhe pelo fator $e^{-t}$ e, como a massa de cada intervalo é preservada, a densidade acompanhada ao longo de cada trajetória cresce por $e^{t}$.

<!--en:3112051c-->
A contração sugere uma regra geral para a densidade vista por uma partícula em movimento. Expandindo o divergente pela regra do produto,

<!--en:858624cb-->
a equação da continuidade torna-se $\partial_tq+\mathbf u\cdot\nabla q=-q\,\nabla\cdot\mathbf u$. O membro esquerdo é a taxa de variação de $q$ ao longo de uma trajetória $\mathbf x(t)$ de $\dot{\mathbf x}=\mathbf u$, pela regra da cadeia. Dividindo por $q$,

<!--en:328ec41f-->
Ao longo de uma trajetória, a log-densidade cai à taxa da expansão local. Na contração acima, $\nabla\cdot u=-1$ e a log-densidade cresce à taxa $1$, como já calculado. As trajetórias de $\dot{\mathbf x}=\mathbf u$ são chamadas de **características** da equação da continuidade. Essa regra é a mudança instantânea de variáveis da :numref:`sec_mdl-continuous-normalizing-flows`, lá demonstrada diretamente ao longo das trajetórias.

<!--en:e3734599-->
### Difusão como Transporte

<!--en:c3ae7de3-->
A equação de Fokker–Planck da :eqref:`eq_mdl-dyn-fokker-planck` ainda não está na forma de uma equação da continuidade: ao lado do termo de transporte $-\nabla \cdot (\mathbf{f} p)$, aparece um laplaciano. A regra da cadeia converte esse laplaciano em um termo de transporte. É um cálculo de uma única linha, e o mais decisivo de toda a seção. Onde quer que $p > 0$,

<!--en:24bf620d-->
que é a derivada de $\log p$ lida de trás para a frente, e portanto

<!--en:432932dd-->
O termo de difusão é o divergente de uma corrente: a densidade multiplicada por $+\tfrac12 g^2\nabla\log p$. Passado para o lado esquerdo de uma equação da continuidade, ele ganha sinal negativo, atuando como uma velocidade $-\tfrac12 g^2\nabla\log p$.

<!--en:4bc28830-->
**Proposição (Fokker–Planck é uma equação da continuidade).** *Onde quer que $p_t > 0$, a equação de Fokker–Planck da :eqref:`eq_mdl-dyn-fokker-planck` equivale a*

<!--en:f59a5933-->
**Demonstração.** Substitua a :eqref:`eq_mdl-dyn-diffusion-as-transport` na :eqref:`eq_mdl-dyn-fokker-planck` e reúna os dois divergentes:

<!--en:4e081798-->
No nível das densidades, a EDE move probabilidade exatamente como se cada partícula seguisse a velocidade $\mathbf u_t$: a deriva somada a um empurrão ladeira abaixo ao longo do gradiente da log-densidade. A corrente correspondente é

<!--en:a3744fe6-->
A equação do calor revela a geometria dessa velocidade. Tome $\mathbf f=0$ e $p_t=\mathcal N(0,v_t)$ em uma dimensão com $v_t=v_0+g^2t$. O escore vale $-x/v_t$, logo

<!--en:8dcf4565-->
A velocidade aponta para fora a partir do centro, é proporcional à distância até ele e enfraquece à medida que a densidade se alarga. A EDO $\dot x=g^2x/(2v_t)$ é separável: $\frac{d}{dt}\log x=\frac{g^2}{2v_t}=\frac12\frac{d}{dt}\log v_t$, de modo que

<!--en:d862a973-->
Toda partícula é esticada pelo mesmo fator, e uma gaussiana esticada por $\sqrt{v_t/v_0}$ passa a ter variância $v_t$, exatamente a variância produzida pelo movimento browniano. Com $v_0=g=1$ e $t=3$, cada partícula dobra sua distância até o centro. Já uma partícula browniana iniciada em $x=1$ termina em $1$ somado a um sorteio de desvio padrão $\sqrt3\approx1.73$. Os dois processos concordam no histograma em todos os instantes, mas movem partículas individuais de maneiras bem diferentes (:numref:`fig_mdl-dyn-diffusion-outward-flow`).

<!--en:b52985ed-->
![A equação do calor $\partial_tp=\frac12\partial_{xx}p$ a partir de $p_0=\mathcal N(0,1)$, resolvida como fluxo. (a) A densidade em $t=0$ e em $t=3$, com a velocidade $u_0(x)=x/2$ representada por setas sobre o eixo: apontando para fora e proporcional à distância. A partícula em $x=1$ chega a $x=2$ em $t=3$, e a densidade que ela carrega cai pela metade. (b) Trajetórias do fluxo $x(0)\sqrt{1+t}$, suaves e sem cruzamentos, comparadas a três trajetórias brownianas partindo de $x=1$ e sua envoltória de um desvio padrão $1\pm\sqrt t$.](../img/mdl-dyn-diffusion-outward-flow.svg)

<!--en:3f0d4629-->
Há um limite para essa construção. Quando $v_0\to0$, a velocidade para tempos pequenos tende a $g^2x/(2g^2t)=x/(2t)$, que explode quando $t\to0$. Um fluxo determinístico só consegue espalhar uma massa pontual em uma gaussiana por meio de um campo singular na partida, pois um fluxo lipschitziano leva um único ponto em um único ponto.

<!--en:03838ec2-->
A próxima célula executa esse exemplo. A partir de um único sorteio de $20{,}000$ pontos de $\mathcal N(0,1)$, ela constrói uma nuvem browniana em $t=3$ (somando um incremento independente $\mathcal N(0,3)$) e uma nuvem de fluxo integrando $\dot x=x/(2(1+t))$ pelo método de Heun (:numref:`sec_mdl-euler-runge-kutta`). Em seguida, imprime os dois desvios padrão e a distância máxima entre a nuvem do fluxo e o dobro da amostra inicial.

<!--en:2bae5f92-->
Ambas as nuvens apresentam desvio padrão $2.00$ a menos de um erro amostral da ordem de $0.01$, e o mapa de fluxo coincide com $x\mapsto2x$ com erro de Heun inferior a $10^{-5}$. Impulsos aleatórios e um estiramento determinístico produziram o mesmo histograma.

<!--en:d7a1b7fe-->
### A EDO de Fluxo de Probabilidade

<!--en:4cdcd580-->
A equação do calor foi apenas um exemplo. A proposição acima garante que a mesma construção funciona para toda EDE da nossa forma: seguir a velocidade $\mathbf u_t$ define uma EDO,

<!--en:ab8dde3c-->
a **EDO de fluxo de probabilidade** :cite:`song2021score`. A próxima proposição é o primeiro dos dois resultados fundamentais que os modelos generativos retiram desta seção.

<!--en:bcbf2838-->
**Proposição (a gêmea determinística).** *Seja $p_t$ a densidade marginal de $d\mathbf{X} = \mathbf{f}\,dt + g\,d\mathbf{W}$, $\mathbf{X}_0 \sim p_0$, suposta suave e positiva de modo a resolver a equação de Fokker–Planck. Suponha que $\mathbf u_t$ seja contínua em $t$, continuamente diferenciável em $\mathbf x$ e lipschitziana em $\mathbf x$ com constante independente de $t$. Seja $\mathbf{x}(t)$ a solução da :eqref:`eq_mdl-dyn-pf-ode` com $\mathbf{x}(0) \sim p_0$. Então $\mathbf{x}(t) \sim p_t$ para todo $t$: a EDO e a EDE compartilham todas as marginais temporais.*

<!--en:fa7688b1-->
**Demonstração.** Pelo teorema de existência e unicidade da :numref:`sec_mdl-ode-existence-uniqueness`, um campo lipschitziano com constante independente de $t$ admite exatamente uma trajetória passando por cada ponto, tanto para a frente quanto para trás no tempo, de modo que seu mapa no instante $t$ é uma bijeção de $\mathbb R^d$. Seja $q_t$ a densidade do estado da EDO. Não há circularidade alguma aqui: o campo $\mathbf{u}_t$ é construído a partir de $p$, e não de $q$, sendo portanto uma velocidade conhecida para a qual $q_t$ obedece à equação da continuidade $\partial_t q + \nabla \cdot (q \mathbf{u}_t)=0$. Pela proposição anterior, $p_t$ resolve essa mesma equação, e ambas partem de $q_0 = p_0$. Como a dedução da regra da log-densidade da :eqref:`eq_mdl-dyn-log-density-rule` usou apenas essa EDP, ao longo de cada característica $\log q_t$ e $\log p_t$ variam à mesma taxa $-\nabla\cdot\mathbf u_t$, partindo de valores iguais. Como as características alcançam todos os pontos, segue que $q_t = p_t$ em toda parte. $\blacksquare$

<!--en:52f109a3-->
A hipótese de Lipschitz vale para a deriva de OU e para o escore de uma gaussiana ou mistura gaussiana com variâncias positivas das componentes, cuja inclinação é limitada para $t$ em $[0,T]$.

<!--en:1dc37f5b-->
As marginais coincidem; as trajetórias, não. Uma trajetória de EDE é irregular e cruza outras trajetórias. Já uma trajetória de EDO é suave, e duas trajetórias distintas nunca se encontram no mesmo ponto e no mesmo instante, por unicidade (painel (b) da :numref:`fig_mdl-dyn-diffusion-outward-flow`).

<!--en:02bb7aee-->
A EDO também fornece uma verossimilhança. Integrar a regra da log-densidade da :eqref:`eq_mdl-dyn-log-density-rule` com $q_t=p_t$ ao longo de uma trajetória de $0$ até $T$ produz

<!--en:ad9a3717-->
A log-densidade de um ponto de dados é igual à log-densidade de sua imagem no instante $T$ — quase gaussiana e fácil de avaliar — somada à expansão acumulada pelo caminho. Com um escore aprendido no lugar do exato, obtém-se, a menos do erro do solucionador, a log-densidade do *modelo* definido por aquele campo :cite:`song2021score`. Esse é um dos dois números pelos quais se reporta a verossimilhança de um modelo de difusão; o outro é um limite variacional (:numref:`sec_diffusion-design-space`).

<!--en:5c5184eb-->
### Marginais da EDE e da EDO Comparadas

<!--en:b1e8732b-->
O fluxo do calor apenas esticava uma única gaussiana. Na mistura, a proposição trabalha mais: a densidade muda de forma, passando de duas modas para uma só, e os processos irregular e suave ainda precisam concordar nela em cada instante. A partir de uma mesma amostra de $p_0$, lançamos duas nuvens de $20{,}000$ partículas: uma segue a EDE com passos de Euler–Maruyama, e a outra segue a EDO de fluxo de probabilidade com passos de Heun e o escore exato. Como padrão de medida, calculamos a distância de Kolmogorov–Smirnov de uma amostra de cada nuvem até a FDA exata de $p_t$, isto é, a maior diferença absoluta entre a FDA empírica e a exata. Para uma amostra exata de tamanho $n$, essa distância supera $1.36/\sqrt n$ em apenas $5\%$ das vezes. Antes de olhar a saída, tente adivinhar qual das duas nuvens muda mais de distância de um instante para o seguinte.

<!--en:ea80f902-->
Na maioria das execuções, ambas as nuvens permanecem dentro da faixa de $0.0096$ nos três instantes, com distâncias entre cerca de $0.003$ e $0.01$. Um valor ligeiramente acima da faixa não é motivo de alarme: trata-se de um limiar de $5\%$, ultrapassado por uma amostra exata uma vez a cada vinte. Em $t=0.25$, a marginal ainda é bimodal e ambos os histogramas reproduzem suas duas modas; em $t=1$, já possui moda única (o instante de fusão é $0.78$, conforme o Exercício :exref:`ex_mdl-fokker-planck-probability-flow-mode-merging`).

<!--en:a737b9c2-->
Agora a resposta ao palpite: a distância da EDO permanece idêntica nos três instantes, em todos os dígitos impressos. Um mapa estritamente crescente que transporta $p_0$ até $p_t$ carrega consigo a FDA empírica da amostra, de modo que a nuvem da EDO preserva exatamente a distância de sua amostra inicial, acrescentando apenas o erro do solucionador. Já a nuvem da EDE é reamostrada pelo ruído a cada passo, fazendo sua distância flutuar.

<!--en:3a916e91-->
## Reversão Temporal

<!--en:72df63eb-->
A EDE direta transforma dados em ruído. Para gerar amostras, precisamos executar o processo de trás para a frente, do ruído até os dados. À primeira vista, isso parece impossível: a equação do calor não pode ser resolvida para trás no tempo a partir de uma densidade final arbitrária, porque a suavização destrói detalhes que nada consegue restaurar. Não a resolvemos para trás. A família direta $p_t$ já está dada, e pedimos apenas um processo que visite essas mesmas densidades em ordem inversa (:numref:`fig_mdl-dyn-forward-reverse`); sua deriva conterá $\nabla\log p_t$, onde estão guardados os detalhes perdidos. A EDO de fluxo de probabilidade, integrada em sentido reverso, já é um processo desse tipo. Para a EDE, a resposta é menos óbvia: o processo reverso é novamente uma difusão, e sua deriva carrega o dobro da correção de escore da EDO.

<!--en:5d32bcbb-->
![As marginais diretas da mistura recorrente $p_0=\frac12\mathcal N(-2,0.25)+\frac12\mathcal N(2,0.25)$ sob OU com $\theta=1$ e $g=\sqrt2$, exatas em cada instante. Os processos reversos desta seção percorrem essas mesmas marginais da direita para a esquerda. O topo achatado em $t\approx0.78$ marca o instante em que as duas modas se fundem.](../img/mdl-dyn-forward-reverse.svg)

<!--en:422b0f12-->
### Regra de Bayes em um Passo Infinitesimal

<!--en:ce5f1f52-->
Para reverter um pequeno passo, usamos a regra de Bayes perguntando de onde veio uma partícula. Em um intervalo curto $\tau$, o passo direto é a gaussiana de Euler–Maruyama (:numref:`sec_mdl-euler-maruyama`):

<!--en:d5d184dc-->
Condicione agora no ponto de chegada $\mathbf{x}_{t+\tau} = \mathbf{y}$. A regra de Bayes fornece os pontos de partida prováveis reponderando o kernel direto pela marginal no instante $t$:

<!--en:c7687878-->
Um ponto de partida é plausível se pudesse ter alcançado $\mathbf y$ e já fosse provável de início. Tome logaritmos e expanda $\log p_t(\mathbf{x})$ em torno do ponto de chegada: $\log p_t(\mathbf{x}) \approx \log p_t(\mathbf{y}) + (\mathbf{x} - \mathbf{y}) \cdot \nabla \log p_t(\mathbf{y})$. Como o passo $\mathbf x-\mathbf y$ tem ordem $\sqrt{\tau}$, o termo quadrático desprezado é de ordem $\tau$ e só afeta a distribuição a posteriori em ordem superior. Nessa mesma ordem, podemos avaliar $\mathbf f$ em $\mathbf y$ em vez de $\mathbf x$, já que $\mathbf f(\mathbf x,t)-\mathbf f(\mathbf y,t)$ tem ordem $\sqrt\tau$ e aparece multiplicada por $\tau$. Somar um termo linear ao expoente de uma gaussiana desloca sua média pelo produto entre a variância e a inclinação, mantendo a variância inalterada (basta completar o quadrado). Como o expoente é $-\|\mathbf{x} - (\mathbf{y} - \mathbf{f}(\mathbf y,t)\,\tau)\|^2 / (2 g^2 \tau)$, a variância é $g^2\tau$ e a inclinação é $\nabla \log p_t(\mathbf{y})$:

<!--en:708e3d72-->
Um passo reverso é um impulso gaussiano com a mesma variância $g^2\tau$, cuja deriva é a deriva direta corrigida pelo fator completo $g^2$ vezes o escore. A marginal $p_t$ atua como distribuição a priori, curvando o passo reverso na direção onde estava a densidade dos dados.

<!--en:b2871f17-->
### A EDE em Tempo Reverso

<!--en:87065731-->
O cálculo em um passo é heurístico: expande até primeira ordem e parte de um kernel aproximado. :citet:`Anderson.1982` demonstrou que ele fornece a resposta exata para o processo inteiro. Enunciamos seu teorema sem demonstração: a reversão temporal da difusão $d\mathbf{X} = \mathbf{f}\,dt + g\,d\mathbf{W}$ é a **EDE em tempo reverso**

<!--en:c01c2576-->
integrada de $t = T$ até $t = 0$. Aqui, $\bar{\mathbf{W}}$ é um movimento browniano correndo para trás no tempo; em uma simulação, significa apenas sortear um novo incremento gaussiano a cada passo reverso. Iniciado em $\mathbf{X}_T \sim p_T$, o processo tem marginal $p_t$ em todo instante intermediário e entrega a densidade dos dados em $t=0$. O teorema de Anderson identifica a lei conjunta de todo o processo revertido; abaixo demonstramos apenas a afirmação sobre as marginais, que é a parte de que a amostragem precisa.

<!--en:c3b9e5aa-->
Lida em termos de passos discretos, a equação acima reproduz o cálculo da subseção anterior. Passar de $t+\tau$ para $t$ corresponde a $dt=-\tau$, de modo que a partícula se desloca por $-[\mathbf f-g^2\nabla\log p_t]\,\tau$ mais um impulso de variância $g^2\tau$, exatamente a gaussiana da :eqref:`eq_mdl-dyn-reverse-step`. É mais cômodo calcular com um relógio que avance positivamente. No **relógio revertido** $\bar t=T-t$, o mesmo processo escreve-se como uma EDE usual com deriva $-\mathbf f+g^2\,\nabla\log p_t$ e ruído $g$: a deriva troca de sinal com o sentido do tempo, enquanto o ruído permanece indiferente.

<!--en:8bee5a33-->
O caso mais simples pode ser conferido à mão. Tome o processo OU em estacionariedade, $p_t=\mathcal N(0,1)$ para todo $t$, com $\theta=1$, $g=\sqrt2$ e escore $-x$. A velocidade do fluxo de probabilidade é $-x-\tfrac12\cdot2\cdot(-x)=0$: as partículas da EDO ficam paradas, mantendo a nuvem em $\mathcal N(0,1)$. Já no relógio revertido, a EDE reversa tem deriva $-f+g^2s_t=x-2x=-x$ e ruído $\sqrt2$, que é exatamente o mesmo processo OU. O OU estacionário é sua própria reversão temporal.

<!--en:7a1b6361-->
Com $\tfrac12g^2$ no lugar de $g^2$, a deriva reversa valeria $x-x=0$, e a nuvem se espalharia como movimento browniano puro em vez de permanecer estacionária. A EDE reversa exige, portanto, o fator inteiro $g^2$ — o dobro da correção da EDO. Uma família contínua de amostradores esclarece esse fator.

<!--en:23970973-->
**Proposição (uma família, mesmas marginais).** *Seja $p_t$ a densidade marginal da EDE direta, sob as hipóteses da proposição da gêmea determinística e com $\mathbf f$ lipschitziana em $\mathbf x$. Para qualquer $\lambda \ge 0$, a EDE em tempo reverso com amplitude de ruído $\lambda g$ e deriva*

<!--en:184f6410-->
*possui marginais $p_t$ quando iniciada em $p_T$. A escolha $\lambda = 1$ é a EDE reversa de Anderson da :eqref:`eq_mdl-dyn-reverse-sde`; a escolha $\lambda = 0$ é a EDO de fluxo de probabilidade da :eqref:`eq_mdl-dyn-pf-ode`.*

<!--en:c90b185e-->
Quanto mais ruído um amostrador injeta, maior deve ser sua correção pelo escore.

<!--en:67a709fd-->
**Demonstração.** Trabalhe no relógio revertido $\bar t = T - t$ e defina $q_{\bar t} = p_{T-\bar t}$, a evolução da densidade reproduzida ao contrário, de modo que $\partial_{\bar t} q = -\partial_t p = \nabla \cdot (\mathbf{f} q) - \tfrac12 g^2 \Delta q$, com $\mathbf f$ e $g$ avaliadas no tempo direto $T-\bar t$. Um processo $d\mathbf{Y} = \mathbf{b}'\,d\bar t + \lambda g\, d\mathbf{W}$ no relógio revertido possui sua própria equação de Fokker–Planck, $\partial_{\bar t} q = -\nabla \cdot (q\, \mathbf{b}') + \tfrac{\lambda^2}{2} g^2 \Delta q$. Para que ambas coincidam, precisamos de

<!--en:b2df838d-->
em que *ambos* os laplacianos foram convertidos para a forma de transporte usando a :eqref:`eq_mdl-dyn-diffusion-as-transport`. A igualdade é satisfeita por $\mathbf{b}' = -\mathbf{f} + \tfrac{1+\lambda^2}{2} g^2 \nabla \log q$. Uma deriva $\mathbf b'$ no relógio revertido corresponde a uma deriva $-\mathbf b'$ no tempo direto, resultando na :eqref:`eq_mdl-dyn-reverse-family`. Resta passar de equações de evolução iguais e condição inicial igual $q_0 = p_T$ para marginais iguais, etapa que requer unicidade. Para $\lambda = 0$, vale o argumento ao longo das características da gêmea determinística. Para $\lambda > 0$, vale a unicidade enunciada após a :eqref:`eq_mdl-dyn-fokker-planck`, que não demonstramos; ela se aplica porque $\mathbf b'$ é lipschitziana quando $\mathbf f$ e $\mathbf u_t$ o são. $\blacksquare$

<!--en:e2b67213-->
A demonstração também explica o fator dois. Um processo reverso com ruído $\lambda g$ suaviza sua própria densidade, de modo que sua deriva precisa desfazer duas suavizações: uma parcela $\tfrac12 g^2 \nabla \log p_t$ cancela a suavização direta — toda a correção da EDO de fluxo de probabilidade, que não injeta ruído —, enquanto outra parcela $\tfrac{\lambda^2}2 g^2 \nabla \log p_t$ compensa a suavização provocada pelo próprio ruído do processo reverso. O caso $\lambda = 1$ de Anderson soma ambas as metades. As marginais não determinam univocamente a deriva, contudo: qualquer outra deriva com as mesmas marginais difere de $\mathbf b'$ por um campo $\mathbf w$ tal que $\nabla\cdot(q\mathbf w)=0$, e o Exercício :exref:`ex_mdl-fokker-planck-probability-flow-divergence-free` constrói tais campos.

<!--en:83b394fb-->
Para que serve essa liberdade? O ruído permite ao amostrador esquecer. Um erro na distribuição do estado — vindo de uma partida que não coincide exatamente com $p_T$ ou de um passo anterior — é carregado pela EDO intacto até $t=0$, pois seu mapa é uma bijeção e nada perde. O ruído de uma EDE dissipa parte desse erro (o Exercício :exref:`ex_mdl-fokker-planck-probability-flow-prior-mismatch` torna exatas ambas as afirmações). Em contrapartida, o termo de escore é maior, e um passo longo e ruidoso introduz seu próprio erro. Os amostradores de modelos de difusão escolhem $\lambda$ levando isso em conta (:numref:`sec_diffusion-samplers`). Qualquer que seja a escolha, todos precisam do mesmo campo $\nabla\log p_t$, de modo que uma única estimativa do escore atende toda a família.

<!--en:18047dc2-->
A :numref:`fig_mdl-dyn-lambda-family` exibe três valores de $\lambda$ na mistura recorrente. As trajetórias determinísticas se bifurcam rumo às duas modas perto de $\bar t\approx2.2$, isto é, perto do tempo direto $0.78$, instante em que a marginal deixa de ser bimodal.

<!--en:41ac9ef8-->
![Trajetórias em tempo reverso a partir dos mesmos quatro pontos iniciais em $t=T$, usando o escore exato da mistura recorrente com deriva $\mathbf{f} - \tfrac{1+\lambda^2}{2} g^2 \nabla \log p_t$ e ruído $\lambda g$. A EDO de fluxo de probabilidade ($\lambda = 0$) é determinística; $\lambda = 0.5$ e a EDE reversa de Anderson ($\lambda = 1$) acrescentam ruído e uma correção de escore maior. Os três histogramas em $t=0$, com $20{,}000$ partículas cada (direita), coincidem com a densidade dos dados $p_0$.](../img/mdl-dyn-lambda-family.svg)

<!--en:c519badb-->
### Amostragem em Tempo Reverso

<!--en:94cdf334-->
Geremos dados agora, usando o escore exato no lugar de uma rede treinada. Para este experimento, tornamos os dados assimétricos: as modas mantêm suas posições e larguras, mas quatro quintos da massa ficam à esquerda, $p_0=0.8\,\mathcal N(-2,0.25)+0.2\,\mathcal N(2,0.25)$. Um amostrador que parte de ruído simétrico precisa acertar tanto as proporções quanto as modas — um teste no qual ele pode perfeitamente falhar.

<!--en:1574b215-->
Sorteamos $20{,}000$ pontos de $\mathcal{N}(0, 1)$, que faz o papel de $p_T$ em $T = 3$, e integramos a EDE reversa de Anderson até $t = 0$ com passos de Euler–Maruyama no relógio revertido. A célula mede primeiro a distância entre $p_T$ e $\mathcal N(0,1)$ e, em seguida, compara a amostra gerada com os dados: a massa à esquerda da origem, as médias e larguras das modas e a distância KS até $p_0$ ao lado da obtida por uma amostra exata do mesmo tamanho.

<!--en:37c994ca-->
O amostrador recupera os dados: suas modas ficam a cerca de $0.02$ de $\pm2$, suas larguras ficam próximas de $0.5$, e quatro quintos das partículas terminam à esquerda, com precisão na casa do centésimo. Esse último número merece atenção especial. Metade das partículas partiu à direita da origem, e nada no amostrador menciona os pesos exceto o escore. Onde o escore guarda essa informação? Não perto de $t=0$: ali, as responsabilidades na :eqref:`eq_mdl-dyn-mixture-score` valem $0$ ou $1$ onde quer que a densidade não seja desprezível, e o escore reduz-se a uma das duas molas $-(x\pm2)/0.25$, independentemente dos pesos — exatamente a cegueira do escore aos pesos de modas distantes apontada na :numref:`sec_mdl-fisher-divergence`. Tampouco em $t=3$: ali, as duas componentes são quase a mesma gaussiana, e a responsabilidade da componente esquerda vale cerca de $0.8$ onde quer que a partícula esteja, mas as duas molas também quase coincidem, diferindo por $2m_t/v_t$ (para médias das componentes $\mp m_t$ e variância $v_t$), que vale apenas $0.2$ em $t=3$ contra $16$ em $t=0$. Ponderar duas molas quase idênticas com pesos $0.8$ e $0.2$ produz apenas um leve empurrão uniforme para a esquerda, sem decidir a moda de nenhuma partícula.

<!--en:f53b09bb-->
Os pesos atuam no regime intermediário, enquanto as modas se separam. As duas componentes têm igual responsabilidade no ponto $x^*_t=v_t\ln(0.8/0.2)/(2m_t)$. Uma partícula à esquerda desse divisor tem maior probabilidade de ter vindo da componente esquerda e, sob o processo reverso, terá maior probabilidade de terminar lá. Em $t=3$, esse divisor está em $x^*\approx7$, muito à direita de todas as partículas. Em $t=1$, já recuou para $0.85$, de modo que uma partícula em $x=+0.5$ ainda tem maior chance de terminar à esquerda do que à direita. Em $t=0$, situa-se em $0.09$, dentro do vale — mas a essa altura o vale já está vazio. Com ruído alto, os pesos estão por toda parte e nada decidem; com ruído baixo, decidiriam, mas já não há partículas ali.

<!--en:612bbd4c-->
A partida não era exata, e isso quase não fez diferença. Com pesos desiguais, $p_T$ ainda não esqueceu completamente os dados: sua média é $-1.2\,e^{-3}\approx-0.06$, e a primeira linha acusa uma diferença máxima de $0.0145$ em relação a $\mathcal N(0,1)$, frente a um pico de $0.40$. O ruído da EDE reversa dissipa a maior parte desse descompasso: custa apenas cerca de $0.002$ da massa da moda esquerda, menos do que a flutuação binomial de $0.003$ da fração impressa. A EDO de fluxo de probabilidade, que nada esquece, perderia várias vezes mais (Exercício :exref:`ex_mdl-fokker-planck-probability-flow-prior-mismatch`).

<!--en:39077580-->
O amostrador não é exato, embora a linha da distância KS dê apenas um indício disso. Ambas as distâncias têm a ordem da faixa de $0.0096$. A do amostrador costuma ser maior, caindo acima da faixa em cerca de uma execução a cada seis, enquanto uma amostra exata o faz em uma a cada vinte; uma única execução desse tamanho não consegue distinguir tal amostrador de um exato. Além da partida aproximada, há uma segunda fonte de erro: a discretização. O método de Euler–Maruyama tem ordem fraca um (:numref:`sec_mdl-euler-maruyama`), de modo que sua saída carrega um viés proporcional ao passo. Esse viés aparece nas larguras, mas uma única execução não consegue medi-lo ali: o erro de Monte Carlo de uma largura estimada com $M$ amostras vale a largura dividida por $\sqrt{2M}$, cerca de $0.003$ para a moda esquerda com suas $16{,}000$ amostras e $0.006$ para a moda direita com $4{,}000$.

<!--en:e4f1abe9-->
Podemos isolar esse viés sem amostrar. Para dados gaussianos $\mathcal N(2,0.25)$ — apenas a moda direita isolada —, a marginal é uma gaussiana $\mathcal N(m_t,v_t)$ com escore $-(x-m_t)/v_t$; logo, todo passo reverso é afim em $x$, e a média $m$ e a variância $V$ do estado do amostrador obedecem a uma recursão exata. Escrevendo $\kappa_t=\theta-g^2/v_t$ para a inclinação da deriva reversa, temos $m\leftarrow m+\Delta t\,(\kappa_tm+g^2m_t/v_t)$ e $V\leftarrow(1+\kappa_t\Delta t)^2V+g^2\Delta t$. Iniciada na $p_T$ exata, a recursão não contém nenhum erro além da discretização. A célula a avalia em grades uniformes de $300$ a $2{,}400$ passos e, em seguida, distribui $1{,}500$ passos de duas maneiras: uniformemente e concentrando $1{,}000$ deles em $t\le0.5$.

<!--en:b707ca9a-->
Nas quatro primeiras grades, o excesso de largura acima de $0.5$ vale $0.0096$, $0.0047$, $0.0024$ e $0.0012$: cai pela metade quando o passo cai pela metade, como exige um viés de primeira ordem. Com $600$ passos — a grade usada na amostragem anterior —, o excesso é $0.005$. Esse é aproximadamente o excesso esperado nas larguras impressas, da mesma ordem de seus erros de Monte Carlo: uma única execução amostral não consegue resolvê-lo, mas a recursão determinística consegue.

<!--en:77f9f8fc-->
As duas últimas linhas perguntam onde alocar os passos. Gastar $1{,}500$ passos uniformemente remove seis décimos do viés de $600$ passos. Já tornar os passos dez vezes mais finos apenas em $t\le0.5$ — totalizando os mesmos $1{,}500$ passos — remove quase nove décimos. Como um refinamento por dez divide por dez o viés proveniente do trecho refinado, a queda de $0.0047$ para $0.0006$ revela que quase todo o viés final provém dos passos em $t\le0.5$, o último sexto do percurso reverso.

<!--en:b0e28ba9-->
Dois efeitos se somam ali. Primeiro, a deriva reversa é mais íngreme nesse trecho, com inclinação $\theta-g^2/v_0=1-8=-7$ em $t=0$ contra $-1$ perto de $t=T$, fazendo cada passo errar mais. Segundo, um erro cometido no início do percurso reverso é contraído por todos os passos seguintes pelo fator $(1+\kappa_t\Delta t)^2<1$ da recursão, ao passo que um erro cometido nos passos finais chega intacto à saída. Para dados mais estreitos, a inclinação $\theta-g^2/v_0$ cresce ilimitadamente, até que o passo esbarre no limite de estabilidade da :numref:`sec_mdl-stiffness-implicit`; aqui estamos longe dele. O Exercício :exref:`ex_mdl-fokker-planck-probability-flow-step-placement` quantifica ambos os efeitos e busca a melhor distribuição de passos.

<!--en:069819aa-->
Tudo isso se apoiou em um escore que sabíamos escrever explicitamente: os dados eram uma mistura de duas componentes, restando apenas o viés de Euler–Maruyama e a pequena diferença entre $p_T$ e $\mathcal N(0,1)$. Dados reais não oferecem fórmula semelhante, e resolver numericamente a equação de Fokker–Planck para obter $p_t$ está fora de cogitação: uma grade com $100$ células por eixo tem $100^d$ incógnitas, em que $d$ conta pixels. O escore precisa ser aprendido (:numref:`sec_mdl-score-matching-diffusion-flow`). Para imagens, dispomos de amostras de $p_0$ e de mais nada.

<!--en:30ac03ff-->
## Resumo

<!--en:a280bae1-->
A densidade de uma EDE $d\mathbf X=\mathbf f\,dt+g\,d\mathbf W$ obedece à equação de Fokker–Planck $\partial_tp=-\nabla\cdot(\mathbf fp)+\tfrac12g^2\Delta p$: a deriva transporta a densidade e o ruído a suaviza. Como $\nabla p=p\nabla\log p$, a própria suavização é um transporte com velocidade $-\tfrac12g^2\nabla\log p$, de modo que a mesma densidade é movida por uma equação diferencial ordinária, a EDO de fluxo de probabilidade $\dot{\mathbf x}=\mathbf f-\tfrac12g^2\nabla\log p_t$. Essa EDO compartilha as marginais da EDE em todos os instantes, possui trajetórias suaves que nunca se cruzam e permite calcular verossimilhanças. As mesmas densidades podem ser percorridas em ordem reversa por uma família de processos com ruído $\lambda g$ e deriva $\mathbf f-\tfrac{1+\lambda^2}2g^2\nabla\log p_t$: metade da correção de escore desfaz a suavização direta e o restante compensa o próprio ruído do amostrador, razão pela qual a EDE reversa de Anderson ($\lambda=1$) carrega o dobro da correção da EDO ($\lambda=0$). Demonstramos esse resultado para as marginais admitindo a unicidade da equação de Fokker–Planck, citando o teorema de Anderson para o processo completo. Conduzida pelo escore exato, a EDE reversa transformou ruído simétrico em uma mistura com pesos $0.8$ e $0.2$, recuperando tanto as modas quanto suas proporções, que são decididas em níveis intermediários de ruído enquanto as modas se separam. Em todos esses amostradores, a única incógnita é o escore $\nabla\log p_t$.

<!--en:2294243a-->
## Exercícios

<!--en:4f5c5338-->
1. **O laplaciano como média esférica.** Tomar a média de uma função suave $\psi$ sobre a esfera de raio $r$ centrada em $\mathbf{x}$ fornece $\psi(\mathbf{x}) + \frac{r^2}{2d}\Delta \psi(\mathbf{x}) + O(r^4)$, conforme enunciado na :numref:`sec_mdl-dyn-vector-calculus`.
    1. Seja $\mathbf{e}$ uniformemente distribuído sobre a esfera unitária de $\mathbb{R}^d$. Mostre por simetria que $\mathbb{E}[e_i] = 0$, $\mathbb{E}[e_i e_j] = \delta_{ij}/d$ e $\mathbb{E}[e_i e_j e_k] = 0$. Use esses momentos em uma expansão de Taylor de $\psi(\mathbf{x} + r\mathbf{e})$ para demonstrar a fórmula da média. Por que não aparece termo em $r^3$?
    1. Em uma dimensão, a esfera reduz-se ao par de pontos $x \pm \delta$. Mostre que um passo de Euler explícito da equação do calor $\partial_t p = D\,\partial_{xx} p$, substituindo $\partial_{xx} p$ pela diferença centrada $(p_{i+1} - 2p_i + p_{i-1})/\delta^2$, define cada novo $p_i$ como uma combinação ponderada de $p_{i-1}$, $p_i$ e $p_{i+1}$ cujos pesos somam um. Encontre o maior passo $\Delta t$ para o qual os três pesos são não negativos. Por que a iteração jamais pode criar um novo máximo sob essa condição?
   :exlabel:`ex_mdl-fokker-planck-probability-flow-laplacian-averaging`

<!--en:f1cd7307-->
1. **Momentos a partir da forma fraca.** A lei de evolução da :eqref:`eq_mdl-dyn-expectation-evolution` foi deduzida para funções de teste que se anulam fora de um conjunto limitado. Suponha que ela também valha para $\phi$ polinomial, o que as caudas gaussianas das densidades desta seção justificam.
    1. Para o processo OU unidimensional, substitua $\phi(x) = x$ e $\phi(x) = x^2$ e deduza EDOs para a média $m(t)$ e a variância $v(t)$ de $X_t$. Mostre que elas coincidem com as EDOs de momentos da :eqref:`eq_mdl-dyn-moment-odes` para qualquer lei inicial $p_0$, gaussiana ou não. Confira esse resultado com `mixture_params` calculando a média e a variância da mistura bimodal no instante $t$.
    1. Para a EDE linear $d\mathbf{X} = \mathbf A\mathbf{X}\,dt + g\,d\mathbf{W}$ em $\mathbb{R}^d$ com matriz constante $\mathbf A$, use $\phi(\mathbf{x}) = x_i$ e $\phi(\mathbf{x}) = x_i x_j$ para mostrar que a média e a covariância satisfazem $\dot{\mathbf{m}} = \mathbf A\mathbf{m}$ e $\dot{\boldsymbol\Sigma} = \mathbf A\boldsymbol\Sigma + \boldsymbol\Sigma\mathbf A^\top + g^2 \mathbf I$. Qual equação matricial uma covariância estacionária deve resolver?
   :exlabel:`ex_mdl-fokker-planck-probability-flow-moments-weak-form`

<!--en:aeb683b2-->
1. **Densidade estacionária a partir de corrente nula.**
    1. Faça $\partial_t p = 0$ na equação de Fokker–Planck de OU, $0 = \theta\,\partial_x(x p) + \tfrac12 g^2 \partial_{xx} p$. Integre uma vez em $x$ e argumente pelo decaimento no infinito que a constante de integração — igual ao negativo da corrente de probabilidade da :eqref:`eq_mdl-dyn-probability-current` — se anula. Resolva a EDO de primeira ordem resultante e mostre que $p_\infty = \mathcal{N}(0, g^2/(2\theta))$ sem supor forma gaussiana.
    1. Repita o argumento para uma deriva geral $f(x)$ com $g$ constante e expresse $p_\infty$ por meio de um potencial $U$ tal que $f = -U'$. Reciprocamente, dada uma densidade $p \propto e^{-E(x)}$, encontre a deriva que torna $p$ estacionária e escreva-a em termos do escore de $p$.
    1. Aplique o resultado à deriva de poço duplo $f(x) = x - x^3$ com $g = \sqrt{2}$ e encontre as modas de $p_\infty$. O que dá errado para a deriva instável $f(x) = \theta x$ com $\theta > 0$?
   :exlabel:`ex_mdl-fokker-planck-probability-flow-stationary-density`

<!--en:7e2ec036-->
1. **Fusão de modas.** Considere a mistura simétrica de duas componentes com o escore da :eqref:`eq_mdl-dyn-tanh-score`.
    1. Deduza a :eqref:`eq_mdl-dyn-tanh-score` a partir da fórmula por responsabilidades da :eqref:`eq_mdl-dyn-mixture-score`.
    1. Mostre que o escore possui três zeros quando $\mu^2 > v_0$ e apenas o zero $x = 0$ quando $\mu^2 \le v_0$. Classifique cada zero como máximo local ou mínimo local da densidade. (Dica: a inclinação em $0$ é $(\mu^2-v_0)/v_0^2$.)
    1. Sob o processo OU, a mistura permanece simétrica, com médias das componentes $\pm\mu e^{-\theta t}$ e variância dada por `mixture_params`. Encontre o instante $t^*$ no qual $p_t$ deixa de ser bimodal para os parâmetros da seção: $\mu = 2$, $v_0 = 0.25$, $\theta = 1$ e $g = \sqrt{2}$.
    1. O que a transição em $t^*$ significa para um amostrador em tempo reverso iniciado no ruído? (:citet:`Biroli.Bonnaire.deBortoli.ea.2024` analisam a contraparte em alta dimensão dessa quebra de simetria e a chamam de especiação.)
   :exlabel:`ex_mdl-fokker-planck-probability-flow-mode-merging`

<!--en:710a6b8a-->
1. [code] **Ruído dependente do estado.** ● Para uma EDE $d\mathbf X=\mathbf f\,dt+\mathbf G(\mathbf X,t)\,d\mathbf W$ com ruído matricial, escreva $\mathbf a=\mathbf G\mathbf G^\top$. A correção de Itô é então $\tfrac12\sum_{ij}a_{ij}\,\partial_i\partial_j\phi$, e duas integrações por partes, $\int p\,a_{ij}\,\partial_i\partial_j\phi=\int\phi\,\partial_i\partial_j(a_{ij}p)$, fornecem $\partial_tp=-\nabla\cdot\mathbf j$ com a corrente

   $$
   j_i=f_i\,p-\tfrac12\sum_k\partial_k(a_{ik}\,p)
   $$

   e, dividindo por $p$, a velocidade do fluxo de probabilidade

   $$
   \mathbf u=\mathbf f-\tfrac12\,\mathbf a\,\nabla\log p-\tfrac12\,\nabla\cdot\mathbf a,
   \qquad(\nabla\cdot\mathbf a)_i=\sum_k\partial_ka_{ik}.
   $$

   Uma matriz constante apenas substitui $g^2$ por $\mathbf a$ no termo de escore; um $\mathbf a$ dependente do estado acrescenta o último termo. Considere agora $dX = g(X)\,dW$ sem deriva e com $g$ suave e positiva, no círculo $[0, 1)$ com condições de contorno periódicas.
    1. Especialize a corrente matricial e a velocidade geral acima para essa EDE. Mostre que uma densidade estacionária possui corrente constante, que a periodicidade força essa constante a se anular e determine $p_\infty$.
    1. Substituir a constante $g^2$ da :eqref:`eq_mdl-dyn-fokker-planck` diretamente por $g(x)^2$ produz a EDP $\partial_t p = \tfrac12 g(x)^2\,\partial_{xx} p$. Qual densidade estacionária essa EDP prevê?
    1. Simule $50{,}000$ partículas iniciadas na distribuição uniforme com Euler–Maruyama, $g(x) = 1 + \tfrac12 \sin(2\pi x)$ e $\Delta t = 10^{-3}$ até $t = 2$, reduzindo as posições módulo $1$. Compare o histograma com ambas as previsões. Onde as partículas se acumulam, e por quê?
   :exlabel:`ex_mdl-fokker-planck-probability-flow-state-dependent-noise`

<!--en:1d1bfa73-->
1. [code] **Fokker–Planck em uma grade.** ● Divida $[-6, 6]$ em $N$ células de largura $\delta = 12/N$ com centros $x_i$, e seja $p_i(t)$ a aproximação da densidade na célula $i$. Uma discretização conservativa da equação de OU atribui a cada face interna $x_{i+1/2}$ a corrente

   $$j_{i+1/2} = f(x_{i+1/2})\,\frac{p_i + p_{i+1}}{2} - \frac{g^2}{2}\,\frac{p_{i+1} - p_i}{\delta},$$

   define como zero a corrente através das duas faces externas e evolui $\dot{p}_i = -(j_{i+1/2} - j_{i-1/2})/\delta$. Isso forma um sistema linear $\dot{\mathbf{p}} = \mathbf F\mathbf{p}$.
    1. Mostre que $\sum_i p_i\,\delta$ é conservada para todo $\mathbf{p}$ — a contraparte discreta do teorema da divergência da :eqref:`eq_mdl-dyn-divergence-theorem` — e diga qual condição de contorno da :numref:`sec_mdl-continuity-equation` é imposta pelas correntes externas nulas.
    1. Construa $\mathbf F$ para $\theta = 1$, $g = \sqrt{2}$ e $\delta = 0.05$. Parta da mistura bimodal `p_t(x, 0.0)` nos centros das células e integre até $t = 0.5$ com Euler explícito de passo $\Delta t = 10^{-3}$ e com Euler implícito de passo $\Delta t = 10^{-2}$ (uma chamada a `np.linalg.solve` por passo). Compare ambos os resultados com `p_t(x, 0.5)`.
    1. Aumente o passo do Euler explícito a partir de $10^{-3}$ e encontre o maior passo que permanece estável até $t = 5$, tempo suficiente para que um modo instável semeado por erro de arredondamento cresça. Relacione esse passo ao autovalor mais negativo $-\nu$ de $\mathbf F$ por meio do limite $\Delta t < 2/\nu$ da :numref:`sec_mdl-stiffness-implicit`. Como esse limite muda quando $\delta$ cai pela metade? Compare-o com a condição do Exercício :exref:`ex_mdl-fokker-planck-probability-flow-laplacian-averaging`b.
    1. Uma grade com $100$ células por eixo em $d$ dimensões possui $100^d$ incógnitas. Avalie essa contagem para $d = 2$ e para $d = 784$, o número de pixels de uma imagem $28 \times 28$. O que isso implica sobre a maneira como os modelos de difusão utilizam a equação de Fokker–Planck?

   *Adaptado de :citet:`Sarkka.Solin.2019`, Exercício 5.3.*
   :exlabel:`ex_mdl-fokker-planck-probability-flow-grid`

<!--en:f4321fd8-->
1. **Campos de velocidades livres de divergência.** ● Seja $\mathbf R$ uma matriz antissimétrica constante $d \times d$.
    1. Mostre que $\nabla \cdot (p\,\mathbf R\nabla \log p) = 0$ para toda densidade suave positiva $p$. Conclua que, para todo $\beta \in \mathbb{R}$, a EDO $\dot{\mathbf{x}} = \mathbf{u}_t(\mathbf{x}) + \beta \mathbf R \nabla \log p_t(\mathbf{x})$, com $\mathbf{u}_t$ dado pela :eqref:`eq_mdl-dyn-pf-velocity`, possui as mesmas marginais da EDO de fluxo de probabilidade.
    1. Considere o processo OU bidimensional em estacionariedade, $p_t = \mathcal{N}(\mathbf{0}, \frac{g^2}{2\theta} \mathbf I)$ para todo $t$, com $\mathbf R = \left(\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right)$. Mostre que a velocidade do fluxo de probabilidade se anula e descreva as trajetórias da EDO modificada.
    1. Insira agora a rotação na própria EDE: $d\mathbf{X} = (-\theta \mathbf I + \beta \mathbf R)\mathbf{X}\,dt + g\,d\mathbf{W}$ em $\mathbb{R}^2$. Use a equação de covariância do Exercício :exref:`ex_mdl-fokker-planck-probability-flow-moments-weak-form`b para mostrar que $\frac{g^2}{2\theta} \mathbf I$ é covariância estacionária para todo $\beta$, de modo que a EDE mantém a mesma densidade estacionária do item (b). Calcule sua corrente estacionária segundo a :eqref:`eq_mdl-dyn-probability-current`. Por que o argumento do Exercício :exref:`ex_mdl-fokker-planck-probability-flow-stationary-density`a, que força a corrente estacionária a se anular, falha em duas dimensões?
    1. Suponha que $\mathbf{f} = -\nabla U$, de modo que $\mathbf{u}_t$ seja um campo gradiente. Entre todos os campos de velocidades $\mathbf{w}$ cuja equação da continuidade na :eqref:`eq_mdl-dyn-continuity` é satisfeita por $p_t$, mostre que $\mathbf{u}_t$ possui a menor energia cinética $\mathbb{E}_{p_t}\|\mathbf{w}\|^2$. A formulação de Benamou–Brenier :cite:`Benamou.Brenier.2000` minimiza essa mesma energia também sobre o caminho $p_t$.
   :exlabel:`ex_mdl-fokker-planck-probability-flow-divergence-free`

<!--en:00cec83e-->
1. **Passo reverso gaussiano exato.** ● Seja $p_t = \mathcal{N}(m_t, v_t)$ uma marginal gaussiana de OU. Ao longo de um passo $\tau$, a transição direta exata é $X_{t+\tau} \mid X_t = x \sim \mathcal{N}(\alpha_\tau x, \sigma_\tau^2)$ com $\alpha_\tau = e^{-\theta\tau}$ e $\sigma_\tau^2 = \frac{g^2}{2\theta}(1 - e^{-2\theta\tau})$, pelo kernel da :eqref:`eq_mdl-dyn-ou-marginal`.
    1. Use condicionamento gaussiano para mostrar que

       $$X_t \mid X_{t+\tau} = y \;\sim\; \mathcal{N}\!\left(\frac{\sigma_\tau^2\, m_t + \alpha_\tau v_t\, y}{v_{t+\tau}},\; \frac{\sigma_\tau^2\, v_t}{v_{t+\tau}}\right).$$

       Aqui, $v_{t+\tau} = \alpha_\tau^2 v_t + \sigma_\tau^2$ é a variância marginal no instante $t + \tau$.
    1. Expanda a média e a variância até primeira ordem em $\tau$ e recupere o passo reverso da :eqref:`eq_mdl-dyn-reverse-step`, incluindo o fator completo $g^2$ diante do escore.
   :exlabel:`ex_mdl-fokker-planck-probability-flow-gaussian-reverse-step`

<!--en:6e3a5872-->
1. [code] **Posicionando os passos.** ● A função `em_reverse_width` retorna a largura exata de saída do Euler–Maruyama reverso nos dados $\mathcal N(2, 0.25)$ para qualquer grade temporal. O texto comparou duas grades de $1{,}500$ passos.
    1. Parta da grade uniforme de $600$ passos e torne os passos dez vezes mais finos apenas em $t \le c$, para $c \in \{0.1, 0.25, 0.5, 1, 2\}$. Registre o número total de passos e o excesso de largura. Um refinamento por dez divide por dez o viés oriundo da parte refinada; use isso para calcular a fração do viés de $600$ passos proveniente dos passos em $t \le c$. Quantos passos extras em $t \le 0.1$ realizam o mesmo trabalho dos $900$ passos uniformes extras do texto? O texto aponta duas razões para a dominância desses passos finais; meça cada uma na grade uniforme: para o único passo que parte de $t \in \{0.1, 0.5, 3\}$, calcule o erro em $V$ que ele comete ao partir da $v_t$ exata e o fator pelo qual os passos seguintes multiplicam esse erro até $t = 0$.
    1. Com orçamento de $N = 1{,}500$ passos, teste as grades $t_i = T\,(i/N)^\rho$ para $\rho \in \{1, 1.5, 2, 3, 4, 6\}$. Qual $\rho$ produz o menor excesso? Por que valores grandes de $\rho$ voltam a piorar?
    1. Na grade quadrática, $\rho = 2$, o viés continua sendo de primeira ordem em $1/N$? Verifique com $N = 750$, $1{,}500$ e $3{,}000$. O que a grade alterou: a ordem ou a constante?
    1. Repita (b) para dados mais estreitos, $v_0 = 0.01$, caso em que a inclinação da deriva reversa em $t = 0$ vale $1 - 2/0.01 = -199$, comparando cada excesso com a largura-alvo $0.1$. Como se desloca o melhor $\rho$? O que isso sugere para dados cuja variância é pequena em certas direções? (A :numref:`sec_diffusion-samplers` adensa os passos de amostradores de imagens perto de baixo ruído usando uma grade em lei de potência no nível de ruído.)
   :exlabel:`ex_mdl-fokker-planck-probability-flow-step-placement`

<!--en:fffb6fde-->
1. [extended] **Descompasso da distribuição a priori, EDO versus EDE.** ●● Os amostradores partem da referência $q_T = \mathcal{N}(0, 1)$ em vez da marginal exata $p_T$. Este projeto compara como a EDE reversa e a EDO reversa de fluxo de probabilidade transportam esse descompasso até $t = 0$. Use os pesos desiguais $w=(0.8, 0.2)$ do amostrador reverso da :numref:`sec_mdl-time-reversal`, que fazem $p_T$ diferir visivelmente de $q_T$ para $T$ pequeno: passe `**uneven` para `p_t`, `score_t`, `mixture_cdf` e `sample_p0`, e `score=lambda x, t: score_t(x, t, **uneven)` para `pf_velocity`.
    1. Execute a EDE reversa de Anderson como no texto e a EDO de fluxo de probabilidade em tempo reverso com passos de Heun, ambas partindo de $q_T$, para $T \in \{0.25, 0.5, 1, 2, 3\}$ com passo $\Delta t = 0.005$. Registre a fração de amostras com $x < 0$, cujo alvo é $0.8$. A EDE em $T = 3$ corresponde à execução do texto.
    1. O teorema de Anderson vale para o processo inteiro: iniciada em $X_T = y$, a EDE reversa produz $X_0 \sim p(x_0 \mid x_T = y)$. Use isso para prever a massa na moda esquerda da EDE como uma esperança sobre $y \sim q_T$ de uma responsabilidade de $p_T$ (:eqref:`eq_mdl-dyn-mixture-score`). Para a EDO, use o fato de que seu mapa de $x_T$ para $x_0$ é crescente e leva $p_T$ em $p_0$, prevendo a massa na moda esquerda a partir da FDA normal padrão e das FDAs de $p_T$ e $p_0$. Avalie ambas as previsões por quadratura e compare-as com as medições.
    1. Seja $q_0$ a lei da saída de um amostrador. Use a desigualdade de processamento de dados da :numref:`sec_mdl-tv-pinsker` para demonstrar que a saída da EDO satisfaz $D_{\textrm{KL}}(q_0 \| p_0) = D_{\textrm{KL}}(q_T \| p_T)$, enquanto a saída da EDE satisfaz $D_{\textrm{KL}}(q_0 \| p_0) \le D_{\textrm{KL}}(q_T \| p_T)$.
    1. Calcule $D_{\textrm{KL}}(q_T \| p_T)$ e a divergência $D_{\textrm{KL}}(q_0 \| p_0)$ da EDE por quadratura para cada $T$. A distribuição a posteriori $p(x_0 \mid x_T = y)$ é uma mistura gaussiana de duas componentes cujos parâmetros decorrem do Exercício :exref:`ex_mdl-fokker-planck-probability-flow-gaussian-reverse-step`a, de modo que $q_0$ é dada por uma integral unidimensional sobre $y$. Por qual fator a EDE reduz o descompasso em $T = 1$?
    1. Repita a medição de (a) em $T = 1$ para os amostradores da família da :eqref:`eq_mdl-dyn-reverse-family` com $\lambda \in \{0, 0.5, 1, 2\}$. Qual amostrador você usaria quando o horizonte direto $T$ precisasse ser curto? O que limita quão grande $\lambda$ pode ser para um tamanho de passo fixo?
   :exlabel:`ex_mdl-fokker-planck-probability-flow-prior-mismatch`

<!--en:2c61b585-->
[Discussões](https://d2l.discourse.group/t/36839)

<!--en:1a871a8c-->
A Equação de Fokker–Planck, EDEs Reversas e Fluxo de Probabilidade<br>**EDP da densidade marginal · função escore · difusão como transporte · EDO de fluxo de probabilidade · reversão temporal de Anderson**

<!--en:f650b20c-->
::: {.slide title="100 000 Trajetórias Aleatórias Desenham o Mesmo Histograma"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:bbe0f240-->
Sob a EDE de Ornstein–Uhlenbeck $dX = -X\,dt + \sqrt{2}\,dW$, cada trajetória individual é imprevisível. Ainda assim, lançar $100{,}000$ partículas a partir de $x_0 = 2$ produz exatamente o mesmo histograma em curva de sino $\mathcal{N}(2e^{-t}, 1 - e^{-2t})$ em toda execução:

<!--en:6d088baf-->
**De trajetórias aleatórias a densidades determinísticas:** qual equação diferencial parcial move a densidade marginal $p_t(\mathbf{x})$ de uma nuvem de EDE, e como podemos executar essa evolução de densidade em sentido reverso, do ruído até os dados?

<!--en:574bcf43-->
::: {.slide title="Cálculo Vetorial: Divergente, Laplaciano e Partes"}

<!--en:b6b1294c-->
[Preliminares Matemáticos]{.kicker}

<!--en:b9624fe0-->
Converter o lema de Itô para médias de partículas em uma EDP para $p_t(\mathbf{x})$ apoia-se em três operadores multivariáveis:

<!--en:66198edd-->
- **Divergente ($\nabla \cdot \mathbf{u} = \sum_{i=1}^d \partial_i u_i$):** fluxo líquido de saída por unidade de volume ($\nabla\cdot(x_1, x_2) = 2$; rotação pura $\nabla\cdot(-x_2, x_1) = 0$). Pelo **teorema da divergência**, $\int_\Omega \nabla\cdot\mathbf{u}\,d\mathbf{x} = \oint_{\partial\Omega} \mathbf{u}\cdot\mathbf{n}\,dS$.

<!--en:b59cbca8-->
- **Laplaciano ($\Delta \psi = \nabla \cdot \nabla \psi = \sum_{i=1}^d \partial_i^2 \psi$):** mede o quanto $\psi(\mathbf{x})$ fica abaixo da média em uma pequena esfera local ($\bar{\psi}_r(\mathbf{x}) - \psi(\mathbf{x}) \approx \frac{r^2}{2d}\Delta\psi(\mathbf{x})$).

<!--en:56eb066a-->
- **Integração por partes:** para campos que decaem no infinito, transferir $\nabla\cdot$ inverte o sinal uma vez, enquanto transferir $\Delta$ o inverte duas vezes:
  $$\int \psi\,(\nabla\cdot\mathbf{u})\,d\mathbf{x} = -\int \nabla\psi \cdot \mathbf{u}\,d\mathbf{x}, \quad \int \psi\,\Delta p\,d\mathbf{x} = \int p\,\Delta\psi\,d\mathbf{x}$$

<!--en:cf59c634-->
::: {.slide title="Deduzindo Fokker–Planck, I: Evolução da Função de Teste"}

<!--en:fbb3dd92-->
[Dedução na Forma Fraca]{.kicker}

<!--en:42d389d2-->
Uma trajetória irregular de EDE $\mathbf{X}_t$ não tem derivada temporal, mas a esperança $\mathbb{E}[\phi(\mathbf{X}_t)]$ de qualquer função de teste suave de suporte compacto (“função local”) $\phi: \mathbb{R}^d \to \mathbb{R}$ é diferenciável no tempo:

<!--en:c541b8d2-->
1. **Aplique o lema de Itô multivariável:** ao longo de $d\mathbf{X} = \mathbf{f}(\mathbf{X}, t)\,dt + g(t)\,d\mathbf{W}$, a correção $(dW)^2 = dt$ acrescenta $\frac{1}{2}g(t)^2\Delta\phi$:
   $$d\phi(\mathbf{X}_t) = \left(\nabla\phi(\mathbf{X}_t) \cdot \mathbf{f}(\mathbf{X}_t, t) + \frac{1}{2}g(t)^2\,\Delta\phi(\mathbf{X}_t)\right)dt + g(t)\,\nabla\phi(\mathbf{X}_t) \cdot d\mathbf{W}_t$$

<!--en:e5d90590-->
2. **Tome a esperança sobre todas as trajetórias:** como a integral de Itô tem média zero ($\mathbb{E}[\int g\nabla\phi \cdot d\mathbf{W}] = 0$), o termo estocástico desaparece por completo:
   $$\frac{d}{dt}\mathbb{E}\!\left[\phi(\mathbf{X}_t)\right] = \mathbb{E}\!\left[\nabla\phi(\mathbf{X}_t) \cdot \mathbf{f}(\mathbf{X}_t, t) + \frac{1}{2}g(t)^2\,\Delta\phi(\mathbf{X}_t)\right]$$

<!--en:0e60aa0e-->
::: {.slide title="Deduzindo Fokker–Planck, II: Integração por Partes"}

<!--en:4fd84fb0-->
[A EDP da Densidade]{.kicker}

<!--en:ab315503-->
Transferir as derivadas da função de teste $\phi(\mathbf{x})$ para $p_t(\mathbf{x})$ via integração por partes produz a **EDP de Fokker–Planck**:

<!--en:6e5180dc-->
- **Dois operadores concorrentes:** a **advecção** de primeira ordem $-\nabla\cdot(\mathbf{f}p_t)$ transporta massa ao longo da deriva $\mathbf{f}$, enquanto a **difusão** de segunda ordem $\tfrac12 g^2\Delta p_t$ suaviza picos em vales.

<!--en:6d56de9e-->
::: {.slide title="Advecção vs. Difusão e a Equação do Calor"}

<!--en:9a713599-->
[Interpretação Física]{.kicker}

<!--en:66024b42-->
Cada operador no lado direito de $\partial_t p_t = -\nabla\cdot(\mathbf{f}p_t) + \frac{1}{2}g(t)^2\Delta p_t$ remodela a nuvem de probabilidade de maneira complementar:

<!--en:118e9e58-->
- **Advecção ($-\nabla\cdot(\mathbf{f}p_t)$):** transporte determinístico de primeira ordem pela deriva. Aumenta a densidade onde o campo vetorial $\mathbf{f}$ traz mais massa de probabilidade para dentro de uma pequena caixa do que retira dela.

<!--en:fa237b86-->
- **Difusão ($\frac{1}{2}g(t)^2\Delta p_t$):** suavização laplaciana de segunda ordem, correspondente à correção $(dW)^2 = dt$ de Itô vista no nível da densidade. Rebaixa picos ($\Delta p_t < 0$) e preenche vales ($\Delta p_t > 0$).

<!--en:bee3c388-->
- **Equação do calor ($\mathbf{f} = \mathbf{0}$):** desligar a deriva deixa $\partial_t p_t = \frac{1}{2}g(t)^2\Delta p_t$. Qualquer gaussiana isotrópica $\mathcal{N}(\mathbf{m}, v_t\mathbf{I})$ a resolve com variância crescendo linearmente na integral do ruído, $v_t = v_0 + \int_0^t g(\tau)^2\,d\tau$ (em $x=0, t=1, g=1$, tanto $\partial_t p$ quanto $\frac{1}{2}\partial_{xx}p$ valem $-\frac{1}{2\sqrt{2\pi}} \approx -0.1995$).

<!--en:74e1d709-->
::: {.slide title="EDOs de Momentos Gaussianos para Ornstein–Uhlenbeck"}

<!--en:22211144-->
[Fechamento Exato de Momentos]{.kicker}

<!--en:e4dbf22a-->
Substituir um ansatz gaussiano $p(x, t) = \mathcal{N}(x; m(t), v(t))$ na EDP 1D de Fokker–Planck para OU, $\partial_t p = \theta\partial_x(xp) + \tfrac12 g^2\partial_{xx}p$, reduz a EDP a duas EDOs escalares:

<!--en:07c60fda-->
- **Equilíbrio estacionário ($\dot{m} = \dot{v} = 0$):** em $m_\infty = 0$ e $v_\infty = \frac{g^2}{2\theta}$, a compressão para dentro pela deriva cancela exatamente a difusão laplaciana para fora em toda parte.

<!--en:bbeed52a-->
::: {.slide title="Linearidade de Fokker–Planck e Marginais de Misturas"}

<!--en:2ce89724-->
[Benchmark Bimodal]{.kicker}

<!--en:354e9947-->
Como a EDP de Fokker–Planck é linear em $p_t$, qualquer mistura convexa de soluções gaussianas $p_0(x) = \sum_k w_k \mathcal{N}(x; \mu_k, v_{0,k})$ evolui aplicando-se as EDOs de momentos a cada componente de forma independente:

<!--en:2aae11fc-->
Dobrar a grade espacial de $4{,}001$ para $8{,}001$ pontos divide o resíduo por diferenças centradas da EDP por $4.0\times$ em todo instante $t$, confirmando convergência de segunda ordem do esquema para zero.

<!--en:7eb37a64-->
::: {.slide title="A Função Escore: Apontando Ladeira Acima na Log-Densidade"}

<!--en:80f5b137-->
[O Campo de Escore]{.kicker}

<!--en:fb066839-->
O **escore** de uma densidade de probabilidade $p_t(\mathbf{x})$ é o gradiente de sua log-densidade em relação ao estado $\mathbf{x}$:

<!--en:33ece05f-->
- **O escore gaussiano é uma mola linear:** para $p(\mathbf{x}) = \mathcal{N}(\mathbf{x}; \boldsymbol{\mu}, v\mathbf{I})$,
  $$\nabla_{\mathbf{x}}\log p(\mathbf{x}) = -\frac{\mathbf{x} - \boldsymbol{\mu}}{v}$$
  puxando as partículas em direção à média $\boldsymbol{\mu}$ com rigidez $1/v$.

<!--en:7a48d211-->
- **Pontos críticos e caudas:** $\mathbf{s}_t(\mathbf{x}) = \mathbf{0}$ nas modas, mínimos locais e pontos de sela de $p_t$, enquanto $\|\mathbf{s}_t(\mathbf{x})\|$ é máximo em vales de baixa densidade e caudas distantes, onde $\log p_t$ varia abruptamente.

<!--en:1a6a452e-->
::: {.slide title="Escore em Forma Fechada de uma Mistura Gaussiana"}

<!--en:8449628a-->
[Molas Ponderadas por Responsabilidades]{.kicker}

<!--en:93d47b2a-->
Para uma mistura $p(x) = \sum_k w_k N_k(x)$ com componentes gaussianas $N_k(x) = \mathcal{N}(x; \mu_k, v_k)$, diferenciar $\log p(x)$ expressa o escore como uma média ponderada a posteriori das molas individuais de cada componente:

<!--en:30f4e3e3-->
- **Fórmula bimodal simétrica ($w_1 = w_2 = \frac{1}{2}$, $\mu_k = \pm\mu$, $v_k = v_0$):** as responsabilidades simplificam-se em uma sigmoide logística, fornecendo o escore em tangente hiperbólica:
  $$s_0(x) = \frac{\mu\tanh(\mu x / v_0) - x}{v_0} = 8\tanh(8x) - 4x \qquad (\mu = 2, v_0 = 0.25)$$

<!--en:ab63569d-->
- **Critério de bimodalidade:** a origem $x = 0$ tem inclinação $s_0'(0) = \frac{\mu^2 - v_0}{v_0^2} = 60 > 0$ (um mínimo de densidade separando duas modas em $\approx \pm 2$ sempre que $\mu^2 > v_0$; as modas fundem-se em uma só quando $\mu_t^2 \le v_t$).

<!--en:9bb70960-->
::: {.slide title="Verificando o Escore da Mistura e a Geometria do Vale"}

<!--en:1b718c47-->
[Verificação Numérica]{.kicker}

<!--en:fa3b70a1-->
Comparar o escore geral por responsabilidades softmax `score_t(x, 0)` com a fórmula analítica em `tanh` confirma concordância na precisão de máquina e destaca a forte força restauradora através do vale central:

<!--en:5a12088d-->
::: {.slide title="Conservação de Probabilidade e Equação da Continuidade"}

<!--en:2697c2dd-->
[Transporte Determinístico]{.kicker}

<!--en:c8b69982-->
Quando partículas se movem deterministicamente ao longo de um campo de velocidades de EDO $\dot{\mathbf{x}} = \mathbf{u}(\mathbf{x}, t)$, a massa de probabilidade é conservada. O fluxo que atravessa uma superfície por unidade de área e tempo é a **corrente de probabilidade** $\mathbf{j}(\mathbf{x}, t) = q_t(\mathbf{x})\mathbf{u}(\mathbf{x}, t)$:

<!--en:a1d92721-->
- **Balanço integral de massa:** pelo teorema da divergência, a taxa de variação da probabilidade dentro de qualquer região $\Omega$ é igual ao negativo do fluxo líquido de saída pela fronteira:
  $$\frac{d}{dt}\int_\Omega q_t\,d\mathbf{x} = -\oint_{\partial\Omega} \mathbf{j}\cdot\mathbf{n}\,dS = -\int_\Omega \nabla\cdot(q_t\mathbf{u})\,d\mathbf{x}$$

<!--en:cb5f3398-->
- **Equação da continuidade:** a conservação pontual exige:
  $$\partial_t q_t + \nabla \cdot (q_t\,\mathbf{u}) = 0$$

<!--en:f70beae0-->
- **Log-densidade ao longo das características:** expandir $\nabla\cdot(q_t\mathbf{u}) = \mathbf{u}\cdot\nabla q_t + q_t\nabla\cdot\mathbf{u}$ recupera a regra do traço de Liouville $\frac{d}{dt}\log q_t(\mathbf{x}(t)) = -\nabla\cdot\mathbf{u}(\mathbf{x}(t), t)$.

<!--en:0b4439a1-->
::: {.slide title="A Identidade Central: Reescrevendo Difusão como Transporte"}

<!--en:299904ec-->
[Conectando EDEs e EDOs]{.kicker}

<!--en:d0798315-->
Usar $\nabla p_t = p_t\nabla\log p_t$ converte o laplaciano de segunda ordem $\tfrac12 g^2\Delta p_t$ em um divergente de transporte de primeira ordem:

<!--en:5fbb5b45-->
- **Velocidade do fluxo de probabilidade $\mathbf{u}_t$:** no nível da densidade marginal, impulsos brownianos aleatórios atuam de forma idêntica a uma velocidade determinística $-\tfrac12 g^2\nabla\log p_t$ empurrando probabilidade ladeira abaixo.

<!--en:90d206d8-->
::: {.slide title="Exemplo Resolvido: A Equação do Calor como Fluxo"}

<!--en:a8607d2b-->
[Fluxo de Probabilidade para Fora]{.kicker}

<!--en:07448e14-->
Considere movimento browniano puro ($\mathbf{f} = \mathbf{0}, g = 1$) iniciado em $p_0 = \mathcal{N}(0, v_0)$, de modo que $p_t = \mathcal{N}(0, v_t)$ com $v_t = v_0 + t$ e escore $\nabla\log p_t(x) = -x/v_t$:

<!--en:2665687d-->
- **Velocidade do fluxo para fora:**
  $$u_t(x) = -\frac{1}{2}g^2\nabla\log p_t(x) = \frac{x}{2v_t} = \frac{x}{2(v_0 + t)}$$

<!--en:00c4231c-->
- **Trajetórias exatas da EDO:** separar variáveis em $\dot{x} = \frac{x}{2(v_0 + t)}$ fornece raios suaves que não se cruzam:
  $$x(t) = x(0)\sqrt{\frac{v_0 + t}{v_0}}$$

<!--en:74eac005-->
- **Mesmo histograma, trajetórias diferentes:** para $v_0 = 1$ em $t = 3$, a EDO estica cada partícula deterministicamente por $\sqrt{4} = 2\times$, reproduzindo a marginal $\mathcal{N}(0, 4)$ das trajetórias brownianas irregulares.

<!--en:6bdf1eea-->
::: {.slide title="Simulando o Fluxo do Calor: Impulsos Brownianos vs. EDO de Heun"}

<!--en:1b718c47-2-->
[Verificação Numérica]{.kicker}

<!--en:4fcb6a25-->
Partindo de $20{,}000$ sorteios $z \sim \mathcal{N}(0, 1)$, tanto somar um incremento browniano $\mathcal{N}(0, 3)$ quanto integrar $\dot{x} = \frac{x}{2(1+t)}$ pelo método de Heun produzem uma nuvem $\mathcal{N}(0, 2^2)$ em $T = 3$:

<!--en:4ba932b1-->
::: {.slide title="EDO de Fluxo de Probabilidade: A Gêmea Determinística da EDE"}

<!--en:44f0b790-->
[EDO de Fluxo de Probabilidade]{.kicker}

<!--en:f9862ba6-->
Para qualquer EDE $d\mathbf{X} = \mathbf{f}(\mathbf{X}, t)\,dt + g(t)\,d\mathbf{W}$, definir uma EDO com velocidade $\mathbf{u}_t$ produz um processo determinístico que compartilha exatamente a mesma densidade marginal $p_t(\mathbf{x})$ em cada instante $t \in [0, T]$:

<!--en:0a70aa1a-->
- **Por que as marginais coincidem:** como $\mathbf{u}_t$ satisfaz $\partial_t p_t + \nabla\cdot(p_t\mathbf{u}_t) = 0$, a densidade $q_t$ da EDO e a densidade $p_t$ da EDE obedecem exatamente à mesma equação da continuidade a partir de $q_0 = p_0$, de modo que $\log q_t$ e $\log p_t$ variam à mesma taxa $-\nabla\cdot\mathbf{u}_t$ ao longo de toda trajetória característica.

<!--en:0cd4e6b1-->
- **Avaliação exata de verossimilhança:** integrar a regra do traço de Liouville de $0$ até $T$ transforma qualquer modelo de difusão baseado em escore em um fluxo normalizador contínuo:
  $$\log p_0(\mathbf{x}(0)) = \log p_T(\mathbf{x}(T)) + \int_0^T \nabla \cdot \mathbf{u}_t(\mathbf{x}(t))\,dt$$

<!--en:8bfbe9b3-->
::: {.slide title="Comparando Marginais da EDE e da EDO de Fluxo na Mistura"}

<!--en:e8c39627-->
[Evolução Bimodal]{.kicker}

<!--en:119bdd86-->
Evoluindo $20{,}000$ partículas de nossa mistura bimodal $p_0 = \frac{1}{2}\mathcal{N}(-2, 0.25) + \frac{1}{2}\mathcal{N}(2, 0.25)$ via Euler–Maruyama na EDE de OU vs. método de Heun na EDO de fluxo de probabilidade:

<!--en:acb3b65f-->
::: {.slide title="Comparando Marginais da EDE e da EDO de Fluxo na Mistura (cont.)"}

<!--en:e8c39627-2-->
[Evolução Bimodal]{.kicker}

<!--en:9bac3446-->
Por que `KS(ODE)` é idêntica em todo $t$? Em 1D, o mapa de fluxo $\Phi_t$ da EDO é estritamente crescente e leva a FDA verdadeira $F_0$ em $F_t$; assim, ele apenas transporta os quantis empíricos da amostra inicial sem introduzir ruído estocástico de reamostragem.

<!--en:9efce19b-->
::: {.slide title="Reversão Temporal: Percorrendo as Marginais de Trás para a Frente"}

<!--en:d10dc090-->
[Reversão Generativa]{.kicker}

<!--en:438bd955-->
A EDE direta suaviza os dados $p_0$ em ruído $p_T \approx \mathcal{N}(\mathbf{0}, \mathbf{I})$ (fundindo as duas modas em $t^* \approx 0.78$). Como executar o processo da direita para a esquerda ($t: T \to 0$) para gerar dados a partir de ruído?

<!--en:61e7dca1-->
- **Por que o fluxo reverso do calor é viável aqui:** resolver a equação pura do calor $\partial_t p = \frac{1}{2}g^2\Delta p$ para trás no tempo a partir de um perfil desconhecido é um problema mal posto. Aqui, porém, as marginais diretas $p_t$ **já estão fixadas**, e seu escore $\nabla\log p_t$ fornece a força restauradora exata ladeira acima que desfaz a suavização.

<!--en:611653a0-->
::: {.slide title="Regra de Bayes Infinitesimal em um Único Passo Reverso"}

<!--en:307dbea5-->
[Deduzindo a Deriva Reversa]{.kicker}

<!--en:c3c4c136-->
Pela regra de Bayes, $p(\mathbf{x}_t = \mathbf{x} \mid \mathbf{x}_{t+\tau} = \mathbf{y}) \propto p(\mathbf{y} \mid \mathbf{x})\,p_t(\mathbf{x})$. Expandir $\log p_t(\mathbf{x}) \approx \log p_t(\mathbf{y}) + (\mathbf{x} - \mathbf{y})\cdot\nabla\log p_t(\mathbf{y})$ e completar o quadrado no expoente gaussiano desloca a média reversa por $+g^2\tau\nabla\log p_t(\mathbf{y})$, resultando na **EDE em tempo reverso de Anderson** ($t : T \to 0$):

<!--en:3b6c243a-->
::: {.slide title="A EDE em Tempo Reverso de Anderson e o Fator Dois"}

<!--en:342b2927-->
[Difusão em Tempo Reverso]{.kicker}

<!--en:b7318c67-->
Tomar o limite contínuo $\tau \to 0$ produz a **EDE em tempo reverso de Anderson**, integrada de $t = T$ de volta até $t = 0$:

<!--en:375ab9e9-->
- **Relógio revertido progressivo ($\bar{t} = T - t \in [0, T]$):** avançar em $\bar{t}$ ($d\bar{t} = -dt > 0$) inverte o sinal da deriva determinística mantendo a amplitude de ruído $g$:
  $$d\mathbf{Y}_{\bar{t}} = \Big[-\mathbf{f}(\mathbf{Y}_{\bar{t}}, T - \bar{t}) + g(T - \bar{t})^2\,\nabla\log p_{T-\bar{t}}(\mathbf{Y}_{\bar{t}})\Big]\,d\bar{t} + g(T - \bar{t})\,d\mathbf{W}_{\bar{t}}$$

<!--en:4f8a437d-->
- **Verificação no OU estacionário ($p_t \equiv \mathcal{N}(0, 1)$, $f = -x$, $g = \sqrt{2}$, $s_t = -x$):**
  - **EDO de fluxo de probabilidade:** $u_t(x) = f - \frac{1}{2}g^2 s_t = -x - 1(-x) = 0$ (as partículas permanecem paradas).
  - **EDE reversa em $\bar{t}$:** a deriva vale $-f + g^2 s_t = +x + 2(-x) = -x$ com ruído $\sqrt{2}$ (o OU estacionário é sua própria reversão temporal). Com apenas $\frac{1}{2}g^2$, a deriva reversa seria $0$ e a nuvem explodiria como movimento browniano puro.

<!--en:20c708bf-->
::: {.slide title="A Família λ de Amostradores Reversos com Mesmas Marginais"}

<!--en:d97b7a5b-->
[Unificando Amostradores de EDO e de EDE]{.kicker}

<!--en:751d3f38-->
Por que a EDE reversa carrega **o dobro** da correção pelo escore ($g^2\nabla\log p_t$) da EDO de fluxo de probabilidade ($\frac{1}{2}g^2\nabla\log p_t$)? Ambas pertencem a uma família a um parâmetro de processos reversos com amplitude de ruído $\lambda g$ ($\lambda \ge 0$):

<!--en:ef5e0dcb-->
- **Deriva da família reversa ($t: T \to 0$):**
  $$\mathbf{b}_\lambda(\mathbf{x}, t) = \mathbf{f}(\mathbf{x}, t) - \frac{1 + \lambda^2}{2}g(t)^2\,\nabla\log p_t(\mathbf{x})$$

<!--en:486ec2b8-->
- **Por que são necessárias duas metades:** no relógio revertido $\bar{t} = T - t$, a primeira metade $+\frac{1}{2}g^2\nabla\log p_t$ desfaz a suavização direta de Fokker–Planck ($\lambda = 0$, a **EDO de fluxo de probabilidade**). Injetar ruído reverso $\lambda g\,d\mathbf{W}_{\bar{t}}$ acrescenta uma nova suavização laplaciana $+\frac{\lambda^2}{2}g^2\Delta p_t$, exigindo um puxão extra $+\frac{\lambda^2}{2}g^2\nabla\log p_t$ ladeira acima para compensá-la ($\lambda = 1$, a **EDE reversa de Anderson**).

<!--en:ad0689b9-->
::: {.slide title="Gerando Modas Assimétricas a Partir de Ruído Simétrico"}

<!--en:4b09b2eb-->
[Amostragem em Tempo Reverso]{.kicker}

<!--en:3d27183e-->
Iniciando $20{,}000$ partículas no ruído a priori simétrico $\mathcal{N}(0, 1)$ em $T = 3$ e integrando a EDE reversa de Anderson até $t = 0$ na mistura **assimétrica** $p_0 = 0.8\,\mathcal{N}(-2, 0.25) + 0.2\,\mathcal{N}(2, 0.25)$:

<!--en:537810b7-->
::: {.slide title="Gerando Modas Assimétricas a Partir de Ruído Simétrico (cont.)"}

<!--en:4b09b2eb-2-->
[Amostragem em Tempo Reverso]{.kicker}

<!--en:300ee2e5-->
- **Quando o escore aloca os pesos de 80% / 20% das modas?**
  - **Não em $t = 0$:** em cada moda, $r_k(x) \in \{0, 1\}$, de modo que $s_0(x) \approx -(x \pm 2)/0.25$ é cego aos pesos da mistura $(0.8, 0.2)$.
  - **Não em $t = 3$:** ambas as componentes se sobrepõem perto de $\mathcal{N}(0, 1)$, fazendo suas molas quase coincidirem.
  - **Em ruído intermediário ($t \approx 1$):** o divisor de igual responsabilidade $x_t^* = \frac{v_t}{2m_t}\ln\frac{0.8}{0.2}$ varre $+0.85$, conduzindo partículas em $x \in (0, 0.85)$ para a moda esquerda mais pesada à medida que os dois picos se separam.

<!--en:a76fd3fa-->
::: {.slide title="Viés de Discretização e Alocação de Passos Perto de t = 0"}

<!--en:183c9730-->
[Onde os Passos do Solucionador Mais Importam]{.kicker}

<!--en:e061e2ab-->
Acompanhar a recursão exata da variância do Euler–Maruyama reverso em uma única moda gaussiana $\mathcal{N}(2, 0.25)$ ($\text{true width} = 0.5$) isola o viés de discretização sem ruído de Monte Carlo:

<!--en:c6a19b9b-->
- **97% do viés vem de $t \le 0.5$:** refinar os passos em $10\times$ apenas no sexto final do percurso reverso ($t \in [0, 0.5]$) reduz o excesso de largura de $0.0047$ para $0.0006$.

<!--en:c6ac5a24-->
- **Duas causas combinadas:** (1) a inclinação da deriva reversa $\kappa_t = \theta - g^2/v_t$ é mais íngreme em $t = 0$ ($1 - 2/0.25 = -7$ vs. $-1$ perto de $t = T$), e (2) erros iniciais em $t$ grande são contraídos por cada fator subsequente $(1 + \kappa_t\Delta t)^2 < 1$, enquanto erros perto de $t = 0$ chegam à saída sem atenuação.

<!--en:18ffc04c-->
::: {.slide title="Teste de Conceitos: Fokker–Planck, Escores e Reversão Temporal"}

<!--en:26a317d8-->
[Teste de Conceitos]{.kicker}

<!--en:46ed138e-->
Teste sua compreensão sobre evolução de densidades e processos em tempo reverso:

<!--en:281303fa-->
1. **Escore de uma gaussiana estreita:** para $p(x) = \mathcal{N}(x; 3, 0.1^2)$, qual é o escore $s(x) = \nabla_x \log p(x)$ em $x = 3.2$, e para que lado ele aponta?

<!--en:15889d86-->
2. **Ruído reverso personalizado ($\lambda = \sqrt{3}$):** se um amostrador em tempo reverso para $d\mathbf{X} = \mathbf{f}\,dt + g\,d\mathbf{W}$ injeta ruído de amplitude $\sqrt{3}\,g$, qual deriva $\mathbf{b}(\mathbf{x}, t)$ ele deve usar para preservar exatamente as marginais $p_t$?

<!--en:80c65ec3-->
3. **Descompasso da distribuição a priori em $t = T$:** por que a EDE reversa de Anderson ($\lambda = 1$) recupera os pesos $0.8 / 0.2$ das modas a partir de $\mathcal{N}(0, 1)$ em $T = 3$ com maior precisão do que a EDO determinística de fluxo de probabilidade ($\lambda = 0$)?

<!--en:557b98b6-->
**Respostas:**

<!--en:75eb8786-->
1. $s(x) = -\frac{x - 3}{0.01} = -100(x - 3)$, logo $s(3.2) = -20$, apontando fortemente para a esquerda (de volta para a moda $\mu = 3$).

<!--en:d7c5fb5b-->
2. Usando $\mathbf{b}_\lambda = \mathbf{f} - \frac{1+\lambda^2}{2}g^2\nabla\log p_t$ com $\lambda^2 = 3$, obtém-se $\mathbf{b}_{\sqrt{3}} = \mathbf{f} - 2g^2\nabla\log p_t$.

<!--en:867a3d20-->
3. Para $T = 3$ finito, $p_T$ ainda tem média $-1.2e^{-3} \approx -0.06 \ne 0$. Como a EDO de fluxo de probabilidade é uma bijeção determinística, ela preserva os quantis exatos da FDA da partida desalinhada $\mathcal{N}(0, 1)$ até $t = 0$, enquanto o ruído injetado pela EDE reversa mistura as trajetórias e dissipa o descompasso inicial.

<!--en:96152d03-->
::: {.slide title="Resumo: Fokker–Planck, Fluxo de Probabilidade e Reversão"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:50c29906-->
| Equação / objeto | Forma matemática | Papel em modelagem generativa |

<!--en:95222129-->
| **EDP de Fokker–Planck** | $\partial_t p_t = -\nabla\cdot(\mathbf{f}p_t) + \frac{1}{2}g(t)^2\Delta p_t$ | Evolução determinística da densidade marginal $p_t(\mathbf{x})$ de uma EDE |

<!--en:f6c3a5c8-->
| **Função escore** | $\mathbf{s}_t(\mathbf{x}) = \nabla_{\mathbf{x}}\log p_t(\mathbf{x}) = \frac{\nabla p_t(\mathbf{x})}{p_t(\mathbf{x})}$ | Aponta ladeira acima na log-densidade; única incógnita necessária para a reversão |

<!--en:4f46bbc5-->
| **Difusão como transporte** | $\frac{1}{2}g^2\Delta p_t = \nabla\cdot\big(p_t \cdot \frac{1}{2}g^2\nabla\log p_t\big)$ | Converte suavização laplaciana em velocidade de continuidade $-\frac{1}{2}g^2\mathbf{s}_t$ |

<!--en:2ab80947-->
| **EDO de fluxo de probabilidade** | $\dot{\mathbf{x}} = \mathbf{u}_t(\mathbf{x}) = \mathbf{f}(\mathbf{x}, t) - \frac{1}{2}g(t)^2\nabla\log p_t(\mathbf{x})$ | Gêmea determinística que compartilha todas as marginais $p_t$ da EDE; fornece verossimilhanças exatas |

<!--en:4fc36745-->
| **EDE reversa de Anderson** | $d\mathbf{X} = \big[\mathbf{f}(\mathbf{X}, t) - g(t)^2\nabla\log p_t(\mathbf{X})\big]\,dt + g(t)\,d\bar{\mathbf{W}}$ | Gera dados $p_0$ a partir de ruído $p_T$; o fator inteiro $g^2$ desfaz o ruído direto e o reverso |

<!--en:79a6903a-->
| **Família $\lambda$ de amostradores** | Deriva $\mathbf{f} - \frac{1+\lambda^2}{2}g^2\nabla\log p_t$, ruído $\lambda g$ | Interpola entre a EDO determinística ($\lambda=0$) e a EDE reversa ($\lambda=1$) |
