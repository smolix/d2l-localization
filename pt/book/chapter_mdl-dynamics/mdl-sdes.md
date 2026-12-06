<!--en:ff7f2011-->
# Equações Diferenciais Estocásticas

<!--en:7c0f24b1-->
Todas as trajetórias das seções anteriores eram determinadas por seu ponto inicial, e um fluxo nunca esquece de onde veio: dois inícios levam sempre a dois finais diferentes. Os modelos de difusão do :numref:`chap_diffusion` apoiam-se em um processo que, ao contrário, esquece. Seu *processo direto* mistura ruído novo ao estado, um pouco de cada vez, até não restar vestígio algum do início, de modo que a geração, ao executá-lo para trás, tem um ponto de partida conhecido. Um processo assim também resolve uma equação diferencial, mas não uma que o cálculo ordinário consiga tratar.

<!--en:b435d507-->
Comecemos com um caso pequeno o suficiente para acompanhar à mão. Tome um número, $x_0 = 2$. A cada passo, conserve $99\%$ dele e some um sorteio gaussiano independente com desvio padrão $\sqrt{0.02} \approx 0.14$:

<!--en:e2f2b0d5-->
Após $400$ passos, a média é $2 \cdot 0.99^{400} \approx 0.036$ e a variância está próxima de $1$, ponto em que os $2\%$ removidos por passo equilibram os $0.02$ adicionados. Qualquer outro início termina no mesmo lugar: um sorteio aproximadamente $\mathcal{N}(0, 1)$. Um aspecto da recorrência chama a atenção. Se ela descreve um processo em tempo contínuo com passo de tempo $h = 0.01$, então o decaimento $0.99 = 1 - h$ altera $x$ por uma quantidade de ordem $h$, mas o ruído tem tamanho $\sqrt{h}$, e não $h$. Essa escolha é inevitável. Um ruído de tamanho $h$ desapareceria quando $h \to 0$, enquanto um ruído de tamanho $\sqrt{h}$ sobrevive, e seu quadrado tem ordem $h$, a mesma ordem da deriva. O cálculo ordinário descarta quadrados de pequenas variações, de modo que esse único fato exige um novo cálculo.

<!--en:0538cde5-->
O limite desse ruído é o movimento browniano, batizado em homenagem ao botânico Robert Brown, que em 1827 observou partículas de grãos de pólen agitando-se na água. Norbert Wiener transformou-o em um objeto matemático em 1923, e Kiyoshi Itô construiu seu cálculo na década de 1940 :cite:`Ito.1944` sobre uma única regra: os quadrados de incrementos brownianos curtos somam o tempo decorrido, fazendo a regra da cadeia ganhar um termo de segunda derivada.

<!--en:61777fbc-->
Construímos o movimento browniano a partir de lançamentos de moeda e o cálculo a partir dessa regra. Em seguida, resolvemos o processo por trás da recorrência, o processo direto da :numref:`sec_diffusion-gaussian-paths`. Dado o início, sua distribuição em cada instante é uma gaussiana, de modo que um modelo de difusão pode adicionar ruído aos dados até qualquer nível em um único sorteio. A simulação e a medição de seu erro podem ficar para uma segunda leitura. Apenas a regra dos quadrados parece difícil de acreditar, e sua demonstração ocupa seis linhas.

<!--en:30ccf6fd-->
## Movimento Browniano

<!--en:f453f989-->
### O Ruído como Processo Direto

<!--en:ee5b333a-->
Antes de construir qualquer maquinário, verifiquemos o que um processo direto precisa fazer. Partindo de dados distribuídos segundo $p_0 = p_{\textrm{data}}$, ele deve terminar em uma única distribuição conhecida, qualquer que tenha sido o formato dos dados,

<!--en:153024a1-->
para que a geração saiba sempre de onde partir. Nenhum fluxo fixo faz isso para dois conjuntos de dados ao mesmo tempo. Um fluxo é uma aplicação invertível $\Phi$ (:numref:`sec_mdl-odes-solvers`), logo, se levasse duas distribuições $p$ e $q$ à mesma distribuição, aplicar $\Phi^{-1}$ mostraria que $p = q$.

<!--en:373a4ef7-->
Testemos três processos em dois “conjuntos de dados” tão simples quanto possível: massas pontuais em $x_0 = 2$ e em $x_0 = -2$.

<!--en:173cba01-->
- **Apenas deriva**, $\dot{x} = -x$. A solução $x(t) = x_0 e^{-t}$ coloca os dois inícios em $\pm 2e^{-3} = \pm 0.0996$ em $t = 3$. Eles aproximam-se do ponto $0$, que não é uma gaussiana, e em todo instante finito continuam sendo dois pontos distintos.

<!--en:3321b299-->
- **Apenas ruído**, $dX = \sqrt{2}\, dW$, o que significa $X_t = x_0 + \sqrt{2}\, W_t$ para um ruído $W$ cuja variância cresce linearmente com o tempo (a próxima subseção o constrói). A distribuição de $X_t$ é $\mathcal{N}(x_0, 2t)$: cada nuvem mantém o centro em $\pm 2$ enquanto seu desvio padrão $\sqrt{2t}$ cresce sem limite ($2.45$ em $t = 3$). O início só é esquecido em relação a essa largura crescente, e não há distribuição limite.

<!--en:83bfd0b9-->
- **Ambos juntos**, $dX = -X\,dt + \sqrt{2}\, dW$. Partindo de qualquer um dos inícios, a distribuição em $t = 3$ é $\mathcal{N}(\pm 0.0996,\, 0.9975)$, como a :numref:`sec_mdl-ornstein-uhlenbeck` demonstra. As duas distribuições são quase indistinguíveis entre si e de $\mathcal{N}(0, 1)$.

<!--en:35ba17f3-->
![Uma falha, um processo utilizável e aquele que adotamos, partindo dos dois inícios $x_0=\pm2$. Apenas deriva envia todo início ao ponto $0$. Apenas ruído mantém cada início como o centro de uma nuvem cuja envoltória de dois desvios padrão $x_0\pm2\sqrt{2t}$ (tracejada) cresce sem limite. Ambos juntos levam todo início à mesma distribuição limite $\mathcal N(0,1)$, desenhada de lado à direita. As linhas verdes indicam as médias.](../img/mdl-dyn-sde-paths.svg)

<!--en:cf1ad5c4-->
A :numref:`fig_mdl-dyn-sde-paths` traça os três casos. Apenas o primeiro falha por completo. O segundo é utilizável, e é de fato usado: assim que sua variância $2t$ torna-se muito maior do que a dos dados, o início quase não importa mais. Processos desse tipo são chamados de *com explosão de variância*, pois, sem distribuição limite, precisam tornar enorme sua variância final. O terceiro é o exemplo recorrente desta seção, simulado pela recorrência da abertura. Sua deriva puxa cada início em direção a zero enquanto o ruído repõe a variância removida pela deriva, e os dois efeitos equilibram-se em variância $1$.

<!--en:45d6d527-->
Em geral, um processo direto desse tipo combina um campo vetorial determinístico com um termo de ruído. Para dados em $\mathbb{R}^d$, escrevemos

<!--en:0af15bdd-->
que se lê assim: durante um intervalo curto $dt$, o estado desloca-se pela velocidade $\mathbf{f}$ multiplicada por $dt$ e recebe um impulso aleatório cujo tamanho é determinado pela amplitude de ruído $g$. A deriva guia a média, e a difusão injeta variância. Por ora, o impulso $d\mathbf{W}$ é apenas um símbolo. Daremos sentido a ele em uma coordenada e só voltaremos a $\mathbb{R}^d$ ao final do cálculo de Itô.

<!--en:e0cc7d24-->
### De Passeios Aleatórios ao Processo de Wiener

<!--en:5c4b8f66-->
Colocamos um objeto concreto por trás do símbolo tomando o limite do processo aleatório mais simples possível: um passeio guiado por lançamentos de moeda. Esse limite explica a raiz quadrada em nossa recorrência.

<!--en:2ea9e82e-->
Fixe uma duração de passo $\Delta t$ e faça um caminhante dar passos independentes de tamanho $\pm\sqrt{\Delta t}$, cada sinal escolhido por uma moeda honesta. Após $k$ passos, no instante $t = k\,\Delta t$, a posição é a soma de $k$ passos independentes de média zero e variância $\Delta t$ cada um. Variâncias de parcelas independentes somam-se (:numref:`subsec_mdl-covariance`), logo

<!--en:eaac1a0f-->
qualquer que seja o tamanho de passo. Com $\Delta t = 0.01$, por exemplo, $100$ passos de $\pm 0.1$ produzem variância $100 \cdot 0.01 = 1$ no instante $1$. Passos de $\pm 0.01$ no mesmo relógio produziriam variância $0.01$, e passos de $\pm 1$ produziriam $100$. Em geral, passos de tamanho $c\,\Delta t^{a}$ dão variância $c^2\, t\, \Delta t^{2a - 1}$ no instante $t$, que tende a $0$ para $a > \tfrac12$ e a $\infty$ para $a < \tfrac12$. Apenas a raiz quadrada deixa uma variância finita e não nula no limite, razão pela qual ela reaparece no termo de ruído de todo esquema numérico a seguir.

<!--en:e45351f9-->
Quando $\Delta t \to 0$, o número de passos até o instante $t$ cresce sem limite, e o teorema central do limite (:numref:`subsec_mdl-gaussian-clt`) torna gaussiana a posição: uma soma de muitas parcelas independentes de média zero e variância total $t$ distribui-se aproximadamente como $\mathcal{N}(0, t)$.

<!--en:59b3439d-->
O processo limite é chamado de **movimento browniano** ou **processo de Wiener** :cite:`Wiener.1923`. Ele é definido por quatro propriedades:

<!--en:7ed5f095-->
2. **incrementos independentes**: para $s < t$, o incremento $W_t - W_s$ é independente de toda a trajetória até o instante $s$;

<!--en:8608fa13-->
3. **incrementos gaussianos**: $W_t - W_s \sim \mathcal{N}(0,\, t - s)$;

<!--en:3570656f-->
4. trajetórias amostrais contínuas.

<!--en:fadae081-->
A existência de um processo com essas propriedades é o teorema de Wiener, e a convergência dos passeios reescalonados para ele é o teorema de Donsker; admitimos ambos sem demonstração. O processo espalha-se indefinidamente com desvio padrão $\sqrt{t}$ (:numref:`fig_mdl-dyn-brownian-paths`), e seus incrementos têm a forma

<!--en:c5870210-->
um sorteio normal padrão multiplicado por $\sqrt{\Delta t}$.

<!--en:258ca581-->
![Um passeio por lançamentos de moeda de $1000$ passos $\pm\sqrt{0.001}$, visto nas malhas $\Delta t=0.1$, $0.01$ e $0.001$ (cinza-claro: a trajetória completa). Cada visão é ela própria um passeio aleatório com variância por passo $\Delta t$; refinar a malha preenche detalhes sem alterar a trajetória em grande escala. Em cada instante fixo, a dispersão acompanha as envoltórias $\pm\sqrt t$ e $\pm2\sqrt t$.](../img/mdl-dyn-brownian-paths.svg)

<!--en:3aab2198-->
Incrementos independentes também determinam como os valores de $W$ em dois instantes se relacionam. Para $s \le t$, escreva $W_t = W_s + (W_t - W_s)$. O incremento é independente de $W_s$ e tem média zero, de modo que $\textrm{Cov}(W_s, W_t) = \mathbb{E}[W_s^2] = s = \min(s, t)$: o passeio carrega adiante sua posição no instante $s$ e soma-lhe um ruído não correlacionado com ela. Essa fórmula vale mais do que sugere sua demonstração de uma linha. Variáveis conjuntamente gaussianas ficam determinadas por suas médias e covariâncias; logo, qualquer processo com valores conjuntamente gaussianos em todo conjunto finito de instantes, média zero, covariância $\min(s, t)$ e trajetórias contínuas é um movimento browniano.

<!--en:8a51c6d8-->
Os mesmos incrementos tornam áspera a trajetória. Trajetórias brownianas são contínuas, mas diferenciáveis em ponto algum, um teorema de Paley, Wiener e Zygmund :cite:`Paley.Wiener.Zygmund.1933`. A lei de escala dos incrementos na :eqref:`eq_mdl-sde-increment` fornece a razão heurística:

<!--en:86b22cbf-->
portanto um quociente de diferenças cresce sem limite à medida que o passo encolhe. Isso não constitui uma demonstração (descarta a derivada em cada instante fixado, enquanto “em ponto algum” refere-se a todos os instantes simultaneamente), mas evidencia a obstrução.

<!--en:f7a154dd-->
Reescalonar o tempo por um fator $c$ e o espaço por $\sqrt{c}$ devolve um movimento browniano (Exercício :exref:`ex_mdl-sdes-brownian-scaling-exit-times`), de modo que ampliar uma trajetória revela a mesma rugosidade em todas as escalas, onde uma curva diferenciável se achataria sobre sua reta tangente. Assim, $dW/dt$ não existe, e é preciso atribuir sentido a $dW$ dentro de integrais. O cálculo de Itô fornece esse sentido.

<!--en:b5bcac24-->
### Simulação de Trajetórias Brownianas

<!--en:34c5c28c-->
A forma incremental da :eqref:`eq_mdl-sde-increment` também serve como receita de simulação: tome somas cumulativas de passos $\sqrt{\Delta t}\,\xi$. Geramos $20{,}000$ trajetórias em $[0, 1]$ com $500$ passos e fazemos uma pergunta a elas. Em qualquer instante isolado, $W_t \sim \mathcal{N}(0, t)$, de modo que $95.4\%$ das trajetórias encontram-se dentro de $\pm 2\sqrt{t}$, a envoltória externa da :numref:`fig_mdl-dyn-brownian-paths`. Que fração permanece dentro da envoltória em todos os instantes? Vale arriscar um palpite antes de executar a célula.

<!--en:0b61dce5-->
No instante único $t = 1$, a fração é de cerca de $95\%$, como tem de ser. Mas apenas cerca de sete em cada dez trajetórias permanecem dentro em todos os $50$ instantes igualmente espaçados, e apenas pouco mais da metade em todos os $500$. Uma faixa que vale em cada instante isolado não vale para a trajetória inteira: cada nova consulta é mais uma oportunidade de encontrar a trajetória do lado de fora. Observada em todos os instantes, nenhuma trajetória permanece dentro, pois perto de $t = 0$ uma trajetória browniana cruza $\pm 2\sqrt{t}$ repetidas vezes (a lei do logaritmo iterado, que não demonstramos). Uma afirmação sobre a distribuição em um único instante é muito mais fraca do que uma afirmação sobre trajetórias completas, e essas duas noções reaparecerão como o erro fraco e o erro forte de uma simulação (:numref:`sec_mdl-sde-strong-weak`).

<!--en:c0dbd53c-->
## Cálculo de Itô

<!--en:46e155d7-->
### Variação Quadrática

<!--en:b75cb6df-->
O cálculo ordinário interrompe suas expansões de Taylor em primeira ordem porque o quadrado de uma pequena variação é desprezível. Para o movimento browniano isso falha, e o resultado desta subseção quantifica de quanto. É sobre ele que repousa todo o restante da seção.

<!--en:67452993-->
Tome uma partição $0 = t_0 < t_1 < \cdots < t_n = t$ com incrementos $\Delta t_i = t_{i+1} - t_i$ e malha $h_{\max} = \max_i \Delta t_i$, e some os quadrados dos incrementos de uma trajetória ao longo dela. Para uma trajetória diferenciável $x$ com $|x'| \le M$, o teorema do valor médio fornece $|\Delta x_i| \le M\, \Delta t_i$, logo

<!--en:59fc8cc0-->
à medida que a malha encolhe: o quadrado de um incremento suave tem ordem $\Delta t^2$. Já o quadrado de um incremento browniano tem ordem $\Delta t$, visto que $\mathbb{E}[(\Delta W_i)^2] = \Delta t_i$, e esses termos somam $t$ por mais fina que seja a malha (:numref:`fig_mdl-dyn-qv-convergence`). A soma é aleatória, mas suas flutuações desaparecem no limite.

<!--en:7cf34bb8-->
**Proposição (variação quadrática do movimento browniano).** *Quando a malha $h_{\max} \to 0$,*

<!--en:c0743fc3-->
**Demonstração.** Cada incremento distribui-se como $\mathcal{N}(0, \Delta t_i)$, de modo que $\mathbb{E}[(\Delta W_i)^2] = \Delta t_i$ e $\mathbb{E}[Q_n] = \sum_i \Delta t_i = t$ para toda partição. Quanto à dispersão, uma gaussiana tem quarto momento $3\,\Delta t_i^2$, logo $\textrm{Var}\!\left((\Delta W_i)^2\right) = 3\Delta t_i^2 - \Delta t_i^2
= 2\Delta t_i^2$; como os incrementos são independentes, suas variâncias se somam:

<!--en:1128b7ca-->
e segue a convergência em média quadrática. $\blacksquare$

<!--en:ba1cb219-->
O enunciado merece uma segunda leitura: cada incremento é aleatório, mas no limite a soma de seus quadrados não é. Em uma grade uniforme de $[0, 1]$ com $n$ intervalos, a demonstração atribui à soma um desvio padrão de $\sqrt{2/n}$, que vale $0.35$ para $n = 16$ e $0.003$ para $n = 2^{18}$.

<!--en:e3320174-->
![Somas acumuladas dos quadrados dos incrementos ao longo de uma trajetória browniana para malhas de $n = 16$, $256$ e $4096$ intervalos (tons mais escuros representam malhas mais finas). As somas aproximam-se de $y = t$, enquanto as somas para a trajetória suave $\sin 2\pi t$ (cinza) encolhem como $2\pi^2/n$.](../img/mdl-dyn-qv-convergence.svg)

<!--en:cf3592df-->
A proposição costuma ser escrita na forma da **tabela de multiplicação de Itô**, as regras práticas para produtos de diferenciais:

<!--en:bd648622-->
A primeira regra é a :eqref:`eq_mdl-sde-qv` em notação abreviada, e trata-se de uma afirmação sobre somas. Um único incremento ao quadrado vale $\Delta t\,\xi^2$, que raramente fica próximo de $\Delta t$: cerca de uma vez em cada quatro fica abaixo de um décimo de $\Delta t$, e cerca de uma vez em cada seis fica acima do dobro de $\Delta t$. Apenas a soma ao longo de muitos passos se estabiliza, como mostrou a demonstração. (No passeio por lançamentos de moeda, todo passo ao quadrado já vale exatamente $\Delta t$, e nada precisa estabilizar.) As outras duas regras registram que $dW\,dt$, de tamanho $\Delta t^{3/2}$, e $(dt)^2$ anulam-se mais rápido que $\Delta t$ e não contribuem nada no limite.

<!--en:30afdaba-->
Em malhas finas, as flutuações são tão pequenas que uma única trajetória exibe o limite. Amostramos uma trajetória em $2^{18}$ intervalos de $[0, 1]$, examinamo-la em subgrades mais grossas e imprimimos sua soma de quadrados ao lado do desvio padrão previsto. Para comparação, imprimimos a mesma soma para a trajetória suave $x(t) = \sin 2\pi t$ ao lado de $2\pi^2/n$, isto é, a malha $1/n$ multiplicada por $\int_0^1 x'(t)^2\,dt = 2\pi^2$.

<!--en:9c6cf51c-->
A coluna browniana espalha-se em torno de $1$ com o desvio padrão $\sqrt{2/n}$ previsto pela demonstração. Em $16$ intervalos ela tipicamente cai entre cerca de $0.5$ e $1.6$, e em $n = 2^{18}$ fica a cerca de $0.01$ de $1$. A coluna suave ainda vale $1.22$ em $n = 16$, mas encolhe como $2\pi^2/n$ e concorda com essa previsão até três dígitos a partir de $n = 256$.

<!--en:ec6da67a-->
### A Integral de Itô

<!--en:9b573eeb-->
A trajetória rugosa obriga-nos a definir diretamente integrais em relação a $dW$. Começamos pela mais simples, $\int_0^t W\,dW$, e descobrimos que a definição usual por somas de Riemann não seleciona uma única resposta.

<!--en:b5a4fad2-->
Para um integrador suave, somas de Riemann com o integrando avaliado na extremidade esquerda, na extremidade direita ou no ponto médio de cada intervalo convergem todas para o mesmo limite. Aqui isso não acontece. Com o próprio $W$ como integrando, a soma pela extremidade direita supera a soma pela extremidade esquerda em

<!--en:f95d2e80-->
pela proposição recém-demonstrada. As duas discretizações de “a mesma” integral discordam por uma quantidade finita e determinística. Examinemos uma trajetória com $1000$ passos.

<!--en:432fa0c6-->
A soma pela esquerda é um número aleatório que muda de execução para execução. A soma pela direita supera-a pela soma dos quadrados dos incrementos em cada dígito impresso, exatamente como exige a identidade acima. O que a execução mostra é o tamanho dessa diferença: ela normalmente fica a cerca de $0.1$ de $1$ (seu desvio padrão é $\sqrt{2/1000} \approx 0.045$), e uma malha mais fina não a faria desaparecer.

<!--en:6191f2fb-->
Ambas as somas possuem limites, e podemos determiná-los com o que já temos. A soma das duas é telescópica, porque $\left(W_{t_{i+1}} + W_{t_i}\right)\Delta W_i = W_{t_{i+1}}^2 - W_{t_i}^2$ totaliza $W_t^2$ em toda partição, enquanto a diferença entre elas tende a $t$. Logo, a soma pela esquerda tende a $\tfrac12\left(W_t^2 - t\right)$ e a soma pela direita a $\tfrac12\left(W_t^2 + t\right)$, em média quadrática. O cálculo ordinário responderia $\tfrac12 W_t^2$, que não é nenhum dos dois limites, mas a média deles. Precisamos escolher um ponto de avaliação, e essa escolha altera a resposta. Qual das duas somas deve definir a integral?

<!--en:8000af2e-->
A escolha de Itô é a extremidade esquerda, de modo que o integrando jamais veja o incremento futuro. Um jogo justo explica o porquê. Pense em $\Delta W_i$ como o resultado da $i$-ésima aposta justa e em $H_i$ como a quantia apostada nela. Um apostador deve escolher sua aposta com base apenas no que é conhecido no instante $t_i$, antes de o resultado sair, e o ganho total é $\sum_i H_i\,\Delta W_i$. Como o incremento $\Delta W_i$ é independente de tudo o que se sabe em $t_i$, inclusive de $H_i$, cada aposta tem ganho esperado $\mathbb{E}[H_i\,\Delta W_i] = \mathbb{E}[H_i]\,\mathbb{E}[\Delta W_i] = 0$, de modo que nenhuma estratégia de apostas tem ganho esperado positivo. Uma aposta que pudesse espiar o resultado ganharia dinheiro em média. A soma pela extremidade direita faz exatamente esse tipo de aposta, e sua média vale de fato $t$, e não zero.

<!--en:a3c0dd36-->
A definição registra formalmente essa regra. Um integrando é *previsível* se seu valor em cada intervalo é decidido antes que o incremento naquele intervalo seja sorteado. Um **processo previsível simples** $H$ é constante em cada intervalo, $H_s = H_i$ para $s \in (t_i, t_{i+1}]$, em que $H_i$ é determinado pela trajetória até o instante $t_i$ e satisfaz $\mathbb{E}[H_i^2] < \infty$. Sua **integral de Itô** é a soma dos ganhos,

<!--en:a7902a57-->
O argumento do jogo justo mostra que ela tem média zero, $\mathbb{E}\!\left[\int_0^t H\,dW\right] = 0$. Sua variância também pode ser calculada.

<!--en:f76364ea-->
**Proposição (isometria de Itô).** *Para um processo previsível simples $H$,*

<!--en:a4fff5f4-->
**Demonstração.** Expanda o quadrado da soma na :eqref:`eq_mdl-sde-ito-integral`. O passo que exige cuidado está nos termos cruzados. Um termo cruzado com $i < j$ contém o fator $\Delta W_j$, que é independente de tudo o que é conhecido no instante $t_j$, inclusive do produto $H_i\,\Delta W_i\,H_j$. Assim, a esperança se fatora: $\mathbb{E}\!\left[H_i\,\Delta W_i\, H_j\, \Delta W_j\right] =
\mathbb{E}\!\left[H_i\,\Delta W_i\, H_j\right]\mathbb{E}[\Delta W_j] = 0$. Cada termo diagonal fatora-se da mesma maneira em $\mathbb{E}\!\left[H_i^2\right]\mathbb{E}\!\left[(\Delta W_i)^2\right] =
\mathbb{E}\!\left[H_i^2\right]\Delta t_i$. Somar a diagonal fornece $\sum_i \mathbb{E}[H_i^2]\,\Delta t_i = \int_0^t \mathbb{E}[H_s^2]\,ds$. $\blacksquare$

<!--en:7d4392d9-->
A isometria também estende a definição para além de processos em escada, alcançando integrandos como o próprio $H = W$. Ela afirma que $H \mapsto \int H\,dW$ preserva a norma $\|H\|^2 = \int_0^t \mathbb{E}[H_s^2]\,ds$. Assim, se processos previsíveis simples convergem para $H$ nessa norma, suas integrais convergem em média quadrática, e toma-se esse limite como definição de $\int_0^t H\,dW$. A média zero e a isometria sobrevivem à passagem ao limite e valem para todo $H$ previsível de norma finita, e as somas pela extremidade esquerda de um integrando contínuo desse tipo convergem para sua integral. Não demonstraremos essas afirmações; veja :citet:`Oksendal.2003`, capítulo 3.

<!--en:9283919a-->
A integral pela qual começamos tem agora um valor bem-definido, o limite de suas somas pela extremidade esquerda:

<!--en:3cd55abe-->
Trata-se da resposta do cálculo ordinário menos $t/2$. O termo $-t/2$ garante a média zero exigida de um jogo justo, já que $\mathbb{E}[W_t^2] = t$. A isometria também pode ser conferida nesse exemplo: ela transforma a variância de uma integral estocástica em uma integral ordinária de um segundo momento, aqui $\int_0^1 \mathbb{E}[W_s^2]\,ds = \int_0^1 s\,ds = \tfrac12$ em $t = 1$, e a forma fechada concorda: $W_1^2$ é o quadrado de uma normal padrão, que tem variância $2$, logo $\textrm{Var}\big(\tfrac12(W_1^2 - 1)\big) = \tfrac14 \cdot 2 = \tfrac12$.

<!--en:a9432953-->
Outros pontos de avaliação definem outras integrais. A escolha do ponto médio, ou a média entre as somas pela esquerda e pela direita, define a *integral de Stratonovich* :cite:`Stratonovich.1966`. Ela obedece à regra da cadeia ordinária, como sugere a média $\tfrac12 W_t^2$ acima, mas abre mão da média zero, pois seu integrando enxerga metade do incremento que está por vir. Este livro adota a convenção de Itô por duas razões: a média zero simplifica o cálculo de esperanças, e o passo de simulação mais simples, que avalia os coeficientes no início do passo, já é uma soma de Itô (Exercício :exref:`ex_mdl-sdes-ito-versus-stratonovich`).

<!--en:b9f07385-->
### Deriva, Difusão e Soluções

<!--en:47ea1c17-->
Com a integral definida, o modelo de processo direto da :eqref:`eq_mdl-sde-template` ganha sentido preciso. Uma **equação diferencial estocástica** escreve-se

<!--en:5fbc76c3-->
e a forma diferencial é apenas uma abreviação da equação integral

<!--en:7c7c35dc-->
uma integral ordinária somada a uma integral de Itô. Ao longo de um passo curto, mantendo os coeficientes congelados em seu início, temos $\mathbb{E}[dX] = f\,dt$ e $\textrm{Var}(dX) = g^2\,dt$. Assim, a **deriva** $f$ é a velocidade média condicional, e o coeficiente de **difusão** $g$ define a taxa $g^2$ com que variância é injetada. Com $g \equiv 0$, a equação reduz-se à EDO da :numref:`sec_mdl-odes-solvers`; com $f \equiv 0$ e $g$ constante, torna-se o processo puramente ruidoso $X_t = X_0 + g\,W_t$ da :numref:`fig_mdl-dyn-sde-paths`.

<!--en:c1903223-->
O que é uma solução? Para uma EDO, é uma única curva. Aqui, é uma curva para cada trajetória browniana. Se $f$ e $g$ são lipschitzianas em $x$ e crescem no máximo linearmente, $|f(x, t)| + |g(x, t)| \le C(1 + |x|)$, e $X_0$ é independente de $W$ com $\mathbb{E}[X_0^2] < \infty$, então o estado inicial e a trajetória browniana determinam de forma única a trajetória solução (:citet:`Oksendal.2003`, Teorema 5.2.1). A demonstração é uma versão estocástica da iteração de Picard da :numref:`sec_mdl-ode-existence-uniqueness`, usando a isometria no lugar da cota da integral. Toda a aleatoriedade reside, portanto, em $W$. Executar a equação muitas vezes a partir do mesmo início com ruído novo produz uma nuvem de trajetórias como as da :numref:`fig_mdl-dyn-sde-paths`, e o que importa para um modelo generativo é a distribuição dessa nuvem em cada instante.

<!--en:2c0938be-->
Uma distinção será importante quando passarmos à simulação. O ruído é **aditivo** se sua amplitude depende apenas do tempo, $g = g(t)$, como no modelo da :eqref:`eq_mdl-sde-template` e em todas as EDEs de modelos de difusão deste capítulo, incluído o exemplo recorrente. Ele é **multiplicativo** se a amplitude depende do estado, $g = g(X, t)$, como no preço de uma ação cujas flutuações são proporcionais ao seu nível atual. A diferença parece superficial, mas decide com que precisão uma trajetória simulada acompanha a trajetória verdadeira (:numref:`sec_mdl-sde-strong-weak`).

<!--en:11c1a042-->
### O Lema de Itô

<!--en:b9dfa6b4-->
Para calcular com uma EDE precisamos da regra da cadeia: se $X$ resolve uma EDE, qual equação uma função $\phi(X_t, t)$ resolve? A regra da cadeia ordinária daria $d(W^2) = 2W\,dW$, e já sabemos que isso está errado, visto que $\int_0^t 2W\,dW = W_t^2 - t$ pela :eqref:`eq_mdl-sde-wdw`. Está faltando algo.

<!--en:ab8ee5bc-->
Um passo de um passeio aleatório mostra de onde vem o termo faltante e qual é sua forma para outras funções. Tome $\phi(x) = x^2$ e um passo $\pm\sqrt{\Delta t}$ a partir de $x$, cada sinal com probabilidade $\tfrac12$. A média de $\phi$ após o passo é

<!--en:3a685135-->
pois $\phi'' = 2$. O acréscimo provém do quadrado do passo, que em um lançamento de moeda vale $\Delta t$ todas as vezes e que a regra da cadeia ordinária descarta.

<!--en:7e430f27-->
Com $x = 0.7$ e $\Delta t = 0.25$, o passo cai em $0.2$ ou $1.2$, onde $\phi$ vale $0.04$ ou $1.44$. A média $0.74$ fica acima de $\phi(0.7) = 0.49$ exatamente por $0.25 = \Delta t$ (:numref:`fig_mdl-dyn-ito-jensen`). Uma função convexa ganha com ruído simétrico e, como o quadrado de um incremento browniano tem ordem $dt$, o ganho por unidade de tempo, $\tfrac12\phi''$, não se anula no limite.

<!--en:f140fa45-->
![A correção de Itô vista como a diferença de Jensen. Um passo de $\pm\sqrt{\Delta t}$ a partir de $x$ leva uma função convexa $\phi$ a uma média situada $\tfrac12\phi''(x)\,\Delta t$ acima de $\phi(x)$; aqui $\phi=x^2$, $x=0.7$, $\Delta t=0.25$, e a diferença vale $0.25$.](../img/mdl-dyn-ito-jensen.svg)

<!--en:0330b8ed-->
A fórmula geral decorre do mesmo cálculo. Seja $X$ solução de $dX = f\,dt + g\,dW$ e seja $\phi(x, t)$ suave. Uma pequena variação de $\phi$, expandida até segunda ordem porque a primeira já não basta, é

<!--en:02647c3f-->
Substitua $dX = f\,dt + g\,dW$ e expanda $(dX)^2$ usando a tabela da :eqref:`eq_mdl-sde-ito-table`:

<!--en:e44c5aa2-->
O termo de deriva e o termo cruzado desaparecem, e o termo de ruído sobrevive em primeira ordem. Agrupar os termos fornece a regra da cadeia do cálculo estocástico. Como o argumento acima é uma dedução heurística, enunciamos o resultado como teorema sem demonstração.

<!--en:7e9636b5-->
**Teorema (lema de Itô).** *Seja $X$ solução de $dX = f\,dt + g\,dW$ sob as condições da subseção anterior, e seja $\phi \in C^{1,2}$, uma vez continuamente diferenciável no tempo e duas vezes no estado. Então $Y_t = \phi(X_t, t)$ satisfaz*

<!--en:d515740c-->
Esta é a fórmula operacional da área: a regra da cadeia ordinária somada à metade da segunda derivada multiplicada pela taxa de chegada de variância. O novo termo $\tfrac12 g^2 \phi_{xx}\,dt$ é chamado de **correção de Itô**. A demonstração precisa controlar em média quadrática os termos de resto da expansão de Taylor (:citet:`Oksendal.2003`, capítulo 4), e exige ambas as derivadas em relação ao estado: tal como enunciado, o lema não se aplica a uma função com quina, como $\phi(x) = |x|$.

<!--en:9f2202fa-->
**Exemplo 1: $W^2$.** Tome $X = W$ (logo $f = 0$, $g = 1$) e $\phi(x) = x^2$. O lema fornece $d(W^2) = 2W\,dW + dt$, com o termo $dt$ que a regra da cadeia ordinária omitia. Na forma integrada, isso é $W_t^2 = \int_0^t 2W_s\,dW_s + t$, que é novamente a :eqref:`eq_mdl-sde-wdw`. Uma única linha do lema substituiu as somas telescópicas.

<!--en:4a7dcef9-->
Podemos observar a correção acumulando-se ao longo do tempo. Em qualquer grade, a diferença entre $W_t^2$ e a soma pela extremidade esquerda de $\int_0^t 2W\,dW$ sofre cancelamento telescópico, $W_t^2 - \sum_{t_i < t} 2W_{t_i}\Delta W_i = \sum_{t_i < t} (\Delta W_i)^2$, coincidindo com a variação quadrática acumulada, que deve acompanhar a reta $t$. Reutilizamos a trajetória das somas pela esquerda e pela direita.

<!--en:65e79715-->
A curva rotulada ingênua é a integral de Itô $\int_0^t 2W\,dW$, que a regra da cadeia ordinária tomaria por $W_t^2$. Ela fica abaixo de $W_t^2$, e somar $t$ coloca-a de volta sobre a curva exata. Ao longo de toda a trajetória, a diferença permanece normalmente a cerca de $0.1$ de $t$, já que pela demonstração da :eqref:`eq_mdl-sde-qv` seu desvio padrão no instante $t$ é $\sqrt{2t\,\Delta t} \le 0.045$ nessa grade. Em $t = 1$, a diferença coincide com a soma dos quadrados dos incrementos impressa na célula anterior.

<!--en:af10d78e-->
**Exemplo 2: movimento browniano geométrico.** A EDE $dX = \mu X\,dt + \nu X\,dW$ com $X_0 > 0$ modela uma grandeza que cresce à taxa média $\mu$ com ruído proporcional ao seu tamanho. É o modelo de Samuelson para o preço de uma ação :cite:`Samuelson.1965`, sobre o qual se apoia a fórmula de precificação de opções de Black e Scholes :cite:`Black.Scholes.1973`. Seu ruído é multiplicativo. Aplique o lema a $\phi(x) = \log x$, com $\phi' = 1/x$, $\phi'' = -1/x^2$ e $g^2 = \nu^2 x^2$. Como o logaritmo só é suave para $x > 0$, suponha por um momento que $X$ permaneça positivo:

<!--en:91a7fa37-->
A fórmula obtida é positiva, e aplicar o lema a ela como função de $W_t$ e $t$ confirma que resolve a equação, removendo a hipótese provisória. O termo $-\tfrac12\nu^2$ é a correção para $\phi'' < 0$: uma função côncava perde com ruído simétrico. O ruído reduz, portanto, a taxa típica de crescimento $\mu - \tfrac12\nu^2$ para baixo da taxa média de crescimento $\mu$, e o Exercício :exref:`ex_mdl-sdes-geometric-brownian-motion-correction` mostra quão longe a média e a mediana de $X_t$ se afastam uma da outra. Mediremos os erros de simulação contra essa solução exata.

<!--en:02564ffd-->
Em várias dimensões o padrão é o mesmo, e admitimos o resultado sem demonstração :cite:`Oksendal.2003`. Para $d\mathbf{X} = \mathbf{f}\,dt + \mathbf{G}\,d\mathbf{W}$ com $\mathbf{X} \in \mathbb{R}^d$, uma matriz $\mathbf{G}$ e um movimento browniano $\mathbf{W}$ cujas coordenadas são movimentos brownianos escalares independentes, a tabela de multiplicação lê-se $dW_i\, dW_j = \delta_{ij}\,dt$, e uma função $\phi$ duas vezes continuamente diferenciável satisfaz

<!--en:c8cc6353-->
A correção pondera cada segunda derivada pela taxa de covariância $\mathbf{G}\mathbf{G}^\top$ do ruído. As EDEs de modelos de difusão deste capítulo tratam todas as coordenadas igualmente, $\mathbf{G} = g(t)\,\mathbf{I}$, e para elas a correção reduz-se a $\tfrac12 g(t)^2 \sum_i \partial^2\phi/\partial x_i^2\; dt$, um múltiplo do laplaciano de $\phi$. A próxima seção precisará do lema exatamente nessa forma.

<!--en:11c515af-->
## O Processo de Ornstein–Uhlenbeck

<!--en:af719b6c-->
Nosso exemplo recorrente recebe agora seu nome e sua solução. O processo de Ornstein–Uhlenbeck (OU) :cite:`Uhlenbeck.Ornstein.1930` é

<!--en:780b2058-->
a EDO de decaimento $\dot{x} = -\theta x$ da :numref:`sec_mdl-linear-odes-stability` acrescida de ruído de amplitude constante $g$. Seus autores formularam-no para a velocidade de uma partícula sacudida por moléculas e freada pelo atrito. A deriva puxa excursões de volta para zero à taxa $\theta$, enquanto o ruído continua produzindo novas excursões (:numref:`fig_mdl-dyn-ou-mean-reversion`). A recorrência da abertura é esse processo com $\theta = 1$ e $g = \sqrt{2}$, avançado em uma grade de passo $h = 0.01$ congelando a deriva ao longo de cada passo: um passo multiplica por $1 - \theta h = 0.99$ e adiciona ruído de desvio padrão $g\sqrt{h} = \sqrt{0.02}$.

<!--en:d507611c-->
![Reversão à média. A deriva $-\theta x$ (setas) puxa toda trajetória em direção a $0$ à taxa $\theta=1$ enquanto ruído de amplitude $g=\sqrt2$ a mantém em movimento; trajetórias vindas de três pontos iniciais esquecem suas origens após poucos múltiplos de $1/\theta$ e passam a flutuar dentro da faixa de dois desvios padrão da distribuição limite, $\pm2\sqrt{g^2/2\theta}=\pm2$ (rotulada estacionária). À direita: sua densidade.](../img/mdl-dyn-ou-mean-reversion.svg)

<!--en:84154bbb-->
### O Kernel de Transição

<!--en:78af57e3-->
O processo OU é uma das poucas EDEs cuja distribuição é conhecida em forma fechada em todos os instantes, e é por isso que modelos de difusão são construídos sobre ele. A distribuição de $X_t$ dado o início $X_0 = x_0$, vista como função do ponto inicial, é chamada de *kernel de transição* (sem relação com os kernels de uma convolução). Para o processo OU, ele é gaussiano. De todos os resultados desta seção, este é o mais utilizado no restante do livro.

<!--en:64c36531-->
**Proposição (kernel de transição OU).** *Para o processo OU da :eqref:`eq_mdl-sde-ou`,*

<!--en:93858840-->
**Demonstração.** O fator integrante $e^{\theta t}$ resolveu a equação de decaimento com entrada na :numref:`subsec_mdl-ode-driven-linear` (pela fórmula de variação das constantes), e continua funcionando quando a entrada é ruído. Aplique o lema de Itô da :eqref:`eq_mdl-sde-ito-lemma` a $\phi(x, t) = e^{\theta t} x$, para a qual $\phi_t = \theta e^{\theta t} x$, $\phi_x = e^{\theta t}$ e $\phi_{xx} = 0$, de modo que não há correção:

<!--en:3eb10e7a-->
A deriva se cancela, e integrar de $0$ a $t$ multiplicando em seguida por $e^{-\theta t}$ fornece

<!--en:b8331baa-->
A integral restante tem integrando determinístico; logo, é limite de somas ponderadas de incrementos gaussianos independentes e é ela própria gaussiana de média zero (admitimos que limites em média quadrática de gaussianas são gaussianos). A isometria de Itô da :eqref:`eq_mdl-sde-ito-isometry` fornece sua variância:

<!--en:e089bc74-->
A solução da :eqref:`eq_mdl-sde-ou-solution` lê-se como uma memória que se apaga gradualmente. O estado inicial decai à taxa $\theta$, e um impulso de ruído ocorrido no instante $s$ sobrevive com peso $e^{-\theta(t-s)}$: ruído recente pesa, ruído antigo é esquecido. Na recorrência, um impulso ocorrido $k$ passos atrás sobrevive com peso $0.99^k \approx e^{-0.01k}$. Todas as seções seguintes, bem como a :numref:`sec_diffusion-gaussian-paths` no texto principal, escrevem o kernel com dois coeficientes, o fator da média e o desvio padrão,

<!--en:c67668ee-->
Os dados entram apenas pela média $\alpha_t x_0$, e o ruído, apenas pela variância $\sigma_t^2$. Para o exemplo recorrente ($\theta = 1$, $g = \sqrt{2}$, $\sigma_t^2 = 1 - e^{-2t}$) iniciado em $x_0 = 2$, o kernel é $\mathcal{N}(1.213,\, 0.795^2)$ em $t = 0.5$, $\mathcal{N}(0.736,\, 0.930^2)$ em $t = 1$ e $\mathcal{N}(0.037,\, 1.000^2)$ em $t = 4$. Como o kernel é gaussiano em todos os instantes e para qualquer início, tudo sobre o estado com ruído dado seu ponto inicial é conhecido em forma fechada, inclusive o gradiente de sua log-densidade, $-(x-\alpha_t x_0)/\sigma_t^2$. Veremos que a geração depende exatamente desse gradiente.

<!--en:923c6380-->
A recorrência é apenas uma discretização do processo, de modo que sua nuvem de pontos deve acompanhar de perto o kernel, mas não precisa segui-lo de forma exata. Executamo-la em um laço simples sobre $10{,}000$ cópias de $x_0 = 2$, salvamos a nuvem em cinco instantes e imprimimos sua média e seu desvio padrão ao lado de $2\alpha_t$ e $\sigma_t$, juntamente com a fração da nuvem contida em $2\alpha_t \pm 2\sigma_t$.

<!--en:dc3d66c6-->
Médias e desvios padrão concordam com o kernel dentro de dois ou três erros padrão (cerca de $0.01$ para a média e $0.007$ para o desvio padrão com $10{,}000$ amostras). Cerca de $95\%$ da nuvem permanece dentro da faixa em todos os instantes, tal como em qualquer gaussiana. A nuvem que começou concentrada no único ponto $2$ alarga-se rapidamente e depois para de alargar. Com esse tamanho amostral, o erro de discretização ainda é invisível.

<!--en:59f58997-->
### A Distribuição Estacionária

<!--en:ca240089-->
Um processo direto deve esquecer onde começou, e o kernel da :eqref:`eq_mdl-sde-ou-kernel` mostra que o processo OU cumpre isso. Quando $t \to \infty$, a média $x_0 e^{-\theta t}$ decai para zero e a variância aproxima-se de $g^2/(2\theta)$, de modo que

<!--en:e218d924-->
Esse é o destino final, idêntico para todos os dados, que a :numref:`sec_mdl-why-randomness` exigia. O limite é mais do que um ponto de chegada: um processo iniciado nele permanece nele, e uma distribuição com essa propriedade é chamada de *estacionária*. Para comprovar isso, seja $X_0 \sim \mathcal{N}(0, g^2/2\theta)$ independente de $W$. Pela :eqref:`eq_mdl-sde-ou-solution`, $X_t$ é então a soma de $X_0 e^{-\theta t}$ com uma gaussiana independente de variância $\sigma_t^2$, sendo portanto gaussiana com média zero e variância

<!--en:abf917f1-->
O decaimento do início remove exatamente tanta variância quanta o ruído acrescenta. Quanto tempo leva o esquecimento? Sua escala temporal é $1/\theta$, o *tempo de relaxação*, e após alguns múltiplos dele o fator $e^{-\theta t}$ torna-se desprezível. No exemplo recorrente, $g^2/2\theta = 1$ e $1/\theta = 1$, de modo que a distribuição estacionária é $\mathcal{N}(0, 1)$, e em $t = 4$ a média já havia caído de $2$ para $0.037$.

<!--en:05714b79-->
A recorrência possui sua própria distribuição estacionária, ligeiramente diferente. Um passo leva uma variância $v$ a $(1 - \theta h)^2 v + g^2 h$. Partindo de $v = 1$, um passo do exemplo recorrente produz $0.9801 + 0.02 = 1.0001$, um pouco acima de $1$, e o ponto fixo dessa aplicação é

<!--en:c7caefea-->
A recorrência estabiliza, portanto, meio por cento acima da variância exata $1$. Nenhuma nuvem de $10{,}000$ pontos consegue revelar meio por cento, mas o cálculo no papel consegue. Esse é o primeiro sinal de um erro de discretização, e a :numref:`sec_mdl-sde-strong-weak` mostra que ele diminui em proporção a $h$.

<!--en:5aebc59f-->
### A Normalização Preservadora de Variância

<!--en:fbcfb4d3-->
A variância estacionária $g^2/2\theta$ é um parâmetro livre, e os modelos de difusão fixam-na em $1$ escolhendo

<!--en:2b5e9e1b-->
O exemplo recorrente adota essa escolha. Com ela, $\sigma_t^2 = 1 - \alpha_t^2$, de modo que um único coeficiente descreve o kernel.

<!--en:d3cf7cdc-->
Até aqui o início era um único número $x_0$. Seja ele agora um sorteio $X_0$ dos dados. Em distribuição, a solução da :eqref:`eq_mdl-sde-ou-solution` escreve-se então $X_t = \alpha_t X_0 + \sqrt{1 - \alpha_t^2}\,\epsilon$, com uma gaussiana padrão $\epsilon$ independente de $X_0$. A distribuição desse $X_t$, que equivale ao kernel tomado em média sobre os dados, é chamada de *marginal* no instante $t$. A maioria dos artigos a escreve com outra letra, seguindo o modelo probabilístico de difusão por remoção de ruído (DDPM) de :citet:`ho2020denoising`, o modelo de difusão em tempo discreto da :numref:`sec_diffusion-gaussian-paths`, que escreve $\bar{\alpha}_t$ no lugar do nosso $\alpha_t^2 = e^{-2\theta t}$. O texto principal faz o mesmo, e nós também:

<!--en:298e5a08-->
A marginal é uma mistura ponderada de dados e ruído novo, com pesos cujos quadrados somam um. Suponha que os dados tenham média zero e variância unitária. Tomar a variância das duas parcelas independentes fornece

<!--en:5752e78a-->
É isso que significa **preservadora de variância** (VP). Para dados de variância unitária, a variância marginal vale $1$ em todos os instantes, e não apenas no limite. O processo transfere variância dos dados para o ruído — uma fração $\bar{\alpha}_t$ ainda carregada pelos dados e $1 - \bar{\alpha}_t$ já substituída por ruído — sem alterar o total. O nome é exato apenas para dados de variância unitária. Para dados de variância $s^2$, a variância marginal deriva de $s^2$ até $1$ (Exercício :exref:`ex_mdl-sdes-variance-preservation-exactly`), de modo que a escala dos dados importa. Imagens reescalonadas para $[-1, 1]$, como na :numref:`sec_diffusion-denoising`, têm variância inferior a um, enquanto modelos de difusão latente reescalonam suas representações latentes para variância aproximadamente unitária :cite:`Rombach.Blattmann.Lorenz.ea.2022`.

<!--en:ee8a9630-->
A variância é preservada; a forma da distribuição, não. Tome dados que assumem $\pm 1$ com probabilidade $\tfrac12$ cada, o resultado de um lançamento de moeda. Seu quarto momento é $1$, contra $3$ para uma gaussiana padrão, e ao longo do processo ele sobe segundo $\mathbb{E}[X_t^4] = 3 - 2\bar{\alpha}_t^2$, valendo $2.264$ em $t = 0.25$ e $2.963$ em $t = 1$ no exemplo recorrente (mesmo exercício). A moeda transforma-se em uma curva em forma de sino sem que sua variância jamais se mova.

<!--en:88cc19c8-->
Modelos de difusão normalmente permitem que a taxa varie com o tempo. A **EDE VP** da difusão baseada em escore :cite:`song2021score`,

<!--en:f9c3b012-->
é um processo OU com taxa dependente do tempo $\theta(t) = \beta(t)/2$ e amplitude de ruído $g(t)^2 = \beta(t)$; o exemplo recorrente corresponde ao cronograma constante $\beta = 2$. Ela mantém $g^2 = 2\theta$ em todos os instantes, de modo que a variância permanece em $1$ ao longo de todo o cronograma, e sua marginal é a :eqref:`eq_mdl-sde-vp-marginal` com $\bar{\alpha}_t = e^{-\int_0^t \beta(s)\,ds}$ (o Exercício :exref:`ex_mdl-sdes-exact-vp-discretization` demonstra que suas transições são gaussianas exatas). Esse é o caminho preservador de variância da :numref:`sec_diffusion-gaussian-paths`, o processo direto que um modelo de difusão aprende a reverter.

<!--en:3bce61f4-->
## Simulação

<!--en:46dcb863-->
### O Esquema de Euler–Maruyama

<!--en:6a836bb8-->
A maioria das EDEs não possui solução em forma fechada, portanto precisamos simulá-las. Nossa recorrência já indica como fazer isso. Para simular a :eqref:`eq_mdl-sde-general` em uma grade $t_n = n\,\Delta t$, congelamos os coeficientes ao longo de cada passo, tal como faz Euler explícito para EDOs (:numref:`sec_mdl-euler-runge-kutta`), e somamos um impulso gaussiano cujo tamanho é ditado pela forma incremental da :eqref:`eq_mdl-sde-increment`. A atualização de **Euler–Maruyama** :cite:`Maruyama.1955` é

<!--en:e1ff17da-->
em que $\hat{X}_n$ aproxima $X_{t_n}$ e $\hat X_0 = X_0$. O impulso escala como $\sqrt{\Delta t}$, visto que qualquer outro expoente faz o ruído anular-se ou explodir no limite (:numref:`sec_mdl-wiener-process`), e com $g = 0$ o esquema reduz-se a Euler explícito.

<!--en:241ee22c-->
Para o processo OU, o passo escreve-se

<!--en:c065d864-->
em que a segunda forma corresponde ao exemplo recorrente com $\Delta t = h = 0.01$, exatamente a recorrência que viemos executando desde o início.

<!--en:b8a9f24c-->
Para esse processo específico, poderíamos ter feito melhor. Com $g^2 = 2\theta$, o kernel da :eqref:`eq_mdl-sde-ou-kernel` em um intervalo é $\mathcal{N}(e^{-\theta\Delta t}x, 1 - e^{-2\theta\Delta t})$, e amostrar dele equivale ao passo direto do DDPM (:numref:`sec_diffusion-gaussian-paths`), $x_k = \sqrt{1 - \beta_k}\, x_{k-1} + \sqrt{\beta_k}\,\epsilon_k$ com $\beta_k = 1 - e^{-2\theta\Delta t}$. O passo do DDPM é, portanto, exato para qualquer tamanho de passo, e Euler–Maruyama é sua aproximação de primeira ordem. Em $\theta = 1$ e $\Delta t = 0.01$, o passo exato multiplica por $e^{-0.01} = 0.99005$ e adiciona ruído de variância $\beta_k = 1 - e^{-0.02} = 0.0198$, contra $0.99$ e $0.02$. Os dois betas não devem ser confundidos. O $\beta_k$ do passo é a fração da variância que um passo substitui por ruído. Ele vale aproximadamente $\beta(t)\,\Delta t$ para a taxa $\beta(t)$ da :eqref:`eq_mdl-sde-vp-sde`, aqui $0.0198$ contra $2 \cdot 0.01$. Passos exatos exigem uma equação linear (Exercício :exref:`ex_mdl-sdes-exact-vp-discretization`). Uma deriva geral não possui distribuição de transição em forma fechada, e o esquema aproximado é tudo de que dispomos.

<!--en:c19c3a1c-->
A função auxiliar abaixo implementa a :eqref:`eq_mdl-sde-em` para todo um lote de trajetórias. Ela recebe os incrementos $\Delta W$ como argumento para que duas simulações possam ser conduzidas exatamente pelo mesmo ruído. Precisaremos disso imediatamente: com o ruído ligado, a própria palavra “erro” exige definição, e há duas.

<!--en:bb80f981-->
### Convergência Forte e Fraca

<!--en:9cd8bc55-->
Uma trajetória simulada é aleatória, assim como a trajetória verdadeira. As duas definições de erro diferem no que comparam: trajetórias ou distribuições, exatamente os dois tipos de afirmação distinguidos pelo experimento da envoltória.

<!--en:64820ec8-->
Seja $N = T/\Delta t$ o número de passos, de modo que $\hat{X}_N$ aproxima $X_T$. Conduza o esquema numérico e a solução exata com os mesmos incrementos brownianos. O **erro forte** $\mathbb{E}\,|\hat{X}_N - X_T|$ mede o acompanhamento trajetória a trajetória: a trajetória simulada segue de perto a trajetória verdadeira gerada por aquele mesmo ruído? O **erro fraco** $|\mathbb{E}\,\varphi(\hat{X}_N) - \mathbb{E}\,\varphi(X_T)|$, para funções de teste suaves $\varphi$, mede apenas se a distribuição no instante $T$ sai correta. Um modelo generativo precisa de precisão fraca, pois só utiliza as amostras no instante final. Já a precisão forte importa quando trajetórias são acopladas em diferentes resoluções, como em Monte Carlo multinível, que calcula a maior parte de sua estimativa em trajetórias grossas e baratas e corrige-a com poucas trajetórias finas e custosas (Exercício :exref:`ex_mdl-sdes-multilevel-monte-carlo`). A :numref:`fig_mdl-dyn-strong-weak` coloca as duas noções lado a lado.

<!--en:5afb5655-->
![Convergência forte versus fraca de Euler–Maruyama no exemplo recorrente a partir de $X_0=2$ em $[0,1]$. Esquerda: uma trajetória grossa ($16$ passos, laranja) contra uma referência fina ($4096$ passos, azul) conduzidas pelos mesmos incrementos brownianos; a faixa abaixo amplia a discrepância entre elas nos instantes da grade grossa, justamente o que o erro forte mede. Direita: os histogramas finais de $20{,}000$ trajetórias nos dois tamanhos de passo quase coincidem entre si e com a distribuição exata (preto), embora com $16$ passos a variância fique cerca de $4\%$ acima do valor exato.](../img/mdl-dyn-strong-weak.svg)

<!--en:af6c929a-->
Um esquema tem ordem forte $p$ se seu erro forte for no máximo $C\,\Delta t^{p}$, e ordem fraca $p$ de modo análogo. As ordens de Euler–Maruyama são clássicas.

<!--en:4e84df19-->
**Teorema (ordens de Euler–Maruyama; enunciado sem demonstração).** *Sejam $f$, $g$ e $\varphi$ suaves, sob as condições de crescimento e de momentos de $X_0$ precisadas por :citet:`Kloeden.Platen.1992`.*

<!--en:29dc6d4b-->
1. *Euler–Maruyama tem ordem forte $\tfrac12$: $\mathbb{E}\,|\hat{X}_N - X_T| \le C\,\Delta t^{1/2}$.*

<!--en:96f1c7f2-->
2. *Se o ruído for aditivo, $g = g(t)$, a ordem forte é $1$: $\mathbb{E}\,|\hat{X}_N - X_T| \le C\,\Delta t$.*

<!--en:d6c24f09-->
3. *A ordem fraca é $1$, tanto para ruído aditivo quanto para ruído multiplicativo: $|\mathbb{E}\,\varphi(\hat{X}_N) - \mathbb{E}\,\varphi(X_T)| \le C\,\Delta t$.*

<!--en:ad330462-->
Uma contagem dos erros de um passo explica os expoentes. Não se trata de uma demonstração: ela soma os erros dos passos como se cada um ficasse parado onde surgiu, enquanto as demonstrações completas precisam controlar também como a dinâmica posterior propaga erros iniciais.

<!--en:a5f62fe5-->
Euler–Maruyama congela $g$ durante o passo, mas $g$ move-se junto com a trajetória. Em um instante $s$ no interior do passo, a trajetória deslocou-se em cerca de $g\,(W_s - W_{t_n})$, de modo que o coeficiente de ruído ali vale aproximadamente $g + g\,\partial_x g\,(W_s - W_{t_n})$. O maior termo deixado de fora pelo esquema é a integral da segunda parcela em relação a $dW$, que corresponde à :eqref:`eq_mdl-sde-wdw` para o movimento browniano $W_s - W_{t_n}$ reiniciado em $t_n$:

<!--en:d3e1ae72-->
O esquema de Milstein repõe esse termo :cite:`Milstein.1975`. Seu fator aleatório é a regra dos quadrados vista um passo de cada vez: $(\Delta W)^2 = \Delta t$ vale na soma acumulada, mas erra em cada passo por algo de média zero e tamanho $\Delta t$. Os $N = T/\Delta t$ passos contribuem com parcelas não correlacionadas desse tipo, que se acumulam como um passeio aleatório até $\sqrt{N}\,\Delta t = \sqrt{T\,\Delta t}$. Isso dá ordem $\tfrac12$.

<!--en:f2f660d0-->
Para ruído aditivo, $\partial_x g = 0$ elimina esse termo. Os próximos termos estocásticos omitidos têm tamanho $\Delta t^{3/2}$ por passo e somam $\sqrt{N}\,\Delta t^{3/2} = O(\Delta t)$, assim como os restos determinísticos, $N\,\Delta t^2 = O(\Delta t)$, resultando em ordem $1$. Já para o erro fraco, apenas médias importam. Todo termo estocástico omitido tem média zero, o viés de um passo tem ordem $\Delta t^2$, e $N$ passos produzem $O(\Delta t)$, qualquer que seja o ruído.

<!--en:9d6d27ac-->
Medimos ambas as ordens fortes usando o mesmo ruído. O movimento browniano geométrico ($\mu = \nu = 1$, $X_0 = 1.5$) é comparado com sua solução exata na :eqref:`eq_mdl-sde-gbm`, e o exemplo recorrente a partir de $X_0 = 2$ é comparado com uma referência em uma grade de $4096$ passos, já que a própria integral estocástica em sua solução exata na :eqref:`eq_mdl-sde-ou-solution` só pode ser avaliada em uma grade. Incrementos grossos são somas de incrementos finos consecutivos, de modo que todas as resoluções enxergam exatamente a mesma trajetória browniana.

<!--en:49423cff-->
As inclinações medidas ficam próximas de $1$ para o processo OU com ruído aditivo e próximas de $\tfrac12$ para o movimento browniano geométrico com ruído multiplicativo, exatamente as duas ordens fortes do teorema. As duas curvas têm alturas diferentes porque os processos têm escalas diferentes. O que se compara é a velocidade de queda: cada redução do passo à metade corta pela metade o erro do processo OU e divide por cerca de $\sqrt{2}$ o erro do movimento browniano geométrico.

<!--en:15edc738-->
Para a ordem fraca, nenhuma amostragem é necessária. Euler–Maruyama aplicado ao processo OU é uma recorrência gaussiana linear: se $\hat{X}_n$ é gaussiana, $\hat{X}_{n+1}$ também é. Assim, a marginal simulada é gaussiana em todos os passos, com média e variância

<!--en:1c30aaeb-->
A média é multiplicada por $1 - \theta\Delta t$ a cada passo, onde a solução exata multiplica por $e^{-\theta\Delta t}$ ($0.900$ contra $0.905$ em $\Delta t = 0.1$). A recorrência da variância soma uma série geométrica, $v_n = g^2\Delta t\,(1 - a^{2n})/(1 - a^2)$ com $a = 1 - \theta\Delta t$ e $v_0 = 0$, cujo limite é o ponto fixo $v_\infty$ encontrado anteriormente. Avaliar essas expressões fechadas em $T = 1$ a partir de $X_0 = 2$ para seis quantidades de passos fornece os erros da distribuição simulada sem nenhum erro amostral para embaçar as inclinações.

<!--en:bb422d4f-->
Com $10$ passos, a distribuição simulada tem média $0.697$ e variância $0.925$, contra os valores exatos $0.736$ e $0.865$ (o kernel $\mathcal{N}(0.736,\, 0.930^2)$ obtido antes); com $320$ passos, passa a ter $0.735$ e $0.866$. Ambas as inclinações ajustadas valem $1.01$: reduzir o passo à metade corta pela metade o erro da distribuição simulada, o que caracteriza ordem fraca $1$.

<!--en:cf934efd-->
O mesmo cálculo para o movimento browniano geométrico também resulta em ordem fraca $1$, de modo que o ruído multiplicativo custa meia ordem nas trajetórias e nada na distribuição. Um esquema aparentemente mais preciso pode até convergir para a equação errada. O método de Heun, que faz a média do coeficiente de ruído ao longo do passo, converge para a solução de Stratonovich em vez da solução de Itô (Exercício :exref:`ex_mdl-sdes-ito-versus-stratonovich`).

<!--en:78628b03-->
A simulação produz amostras do processo direto, e o kernel fornece sua distribuição a partir de um único início. A geração pede mais. Os dados não são um único ponto: a marginal $p_t$ dos dados com ruído é o kernel tomado em média sobre todos os inícios e, para dados reais, conhecidos apenas por meio de amostras, não possui forma fechada. Ainda assim, executar o processo para trás exigirá o gradiente de $\log p_t$, a quantidade que sabíamos escrever para um único início, e até agora nem sequer temos uma equação à qual $p_t$ obedeça.

<!--en:30ac03ff-->
## Resumo

<!--en:3b0da499-->
Um processo direto precisa esquecer onde começou, o que nenhum fluxo determinístico consegue fazer; por isso, ele é impulsionado por ruído. O ruído que sobrevive ao limite de passos pequenos tem tamanho $\sqrt{\Delta t}$, e os quadrados de seus incrementos somam o tempo decorrido, $(dW)^2 = dt$. Uma integral em relação a $dW$ depende, portanto, do ponto onde seu integrando é avaliado, e a escolha da extremidade esquerda de Itô confere-lhe média zero e a isometria $\mathbb{E}[(\int H\,dW)^2] = \int \mathbb{E}[H^2]\,ds$. Pela mesma razão, a regra da cadeia ganha a correção $\tfrac12 g^2 \phi_{xx}\,dt$. Com essas ferramentas resolve-se o processo de Ornstein–Uhlenbeck $dX = -\theta X\,dt + g\,dW$: dado seu início $x_0$, ele é gaussiano em todos os instantes, com média $x_0 e^{-\theta t}$ e variância $\tfrac{g^2}{2\theta}(1 - e^{-2\theta t})$, e com $g^2 = 2\theta$ constitui o processo direto preservador de variância dos modelos de difusão. Equações sem forma fechada são simuladas por Euler–Maruyama, o passo de Euler somado a um impulso de ordem $\sqrt{\Delta t}$, que acompanha trajetórias em ordem $1$ sob ruído aditivo e ordem $\tfrac12$ sob ruído multiplicativo, e reproduz distribuições em ordem $1$ em ambos os casos.

<!--en:2294243a-->
## Exercícios

<!--en:92f8c4cc-->
1. **Variação total infinita.** A variação total de uma trajetória $x$ ao longo de uma partição $0 = t_0 < t_1 < \cdots < t_n = t$ é $V_n = \sum_i |x(t_{i+1}) - x(t_i)|$. Integrais trajetória a trajetória $\int H\,dx$, definidas como limites de somas $\sum_i H(s_i)\,\Delta x_i$ com pontos de avaliação arbitrários $s_i \in [t_i, t_{i+1}]$, existem para toda função contínua $H$ quando $V_n$ permanece limitada à medida que a malha encolhe.
    1. Tome $x = W$ e use a partição uniforme com $\Delta t_i = t/n$. Calcule $\mathbb{E}[V_n]$ e $\textrm{Var}(V_n)$, usando $\mathbb{E}|\xi| = \sqrt{2/\pi}$ para $\xi \sim \mathcal{N}(0, 1)$, e conclua que $V_n \to \infty$ em probabilidade quando $n \to \infty$.
    1. Seja $x$ contínua com $V_n \le V$ para toda partição. Mostre que $\max_i |\Delta x_i| \to 0$ quando a malha encolhe, e deduza $\sum_i (\Delta x_i)^2 \le \max_i |\Delta x_i| \cdot V \to 0$: uma trajetória assim tem variação quadrática nula. Por que a :eqref:`eq_mdl-sde-qv` fornece então uma segunda demonstração de que trajetórias brownianas têm variação total ilimitada?
    1. Seja $x$ contínua com variação total limitada. Mostre que as somas pela extremidade esquerda $\sum_i x(t_i)\,\Delta x_i$ e as somas pela extremidade direita $\sum_i x(t_{i+1})\,\Delta x_i$ convergem ambas para $\tfrac12\left(x(t)^2 - x(0)^2\right)$. Compare com os dois limites para $x = W$ na :numref:`sec_mdl-ito-integral`. Qual passo do seu argumento falha para uma trajetória browniana?
   :exlabel:`ex_mdl-sdes-infinite-total-variation`

<!--en:009f2a64-->
1. [code] **Invariância de escala browniana e tempos de saída.**
    1. Para $c > 0$, defina $\tilde{W}_t = W_{ct}/\sqrt{c}$. Verifique as propriedades 1–4 da :numref:`sec_mdl-wiener-process` e conclua que $\tilde{W}$ é um movimento browniano. Qual propriedade do passeio $\pm\sqrt{\Delta t}$ isso torna exata?
    1. Seja $\tau_a$ o primeiro instante em que $|W_t|$ atinge um nível $a > 0$. Use o item (a) para mostrar que $\tau_a$ tem a mesma distribuição que $a^2 \tau_1$, de modo que $\mathbb{E}[\tau_a] = a^2\, \mathbb{E}[\tau_1]$.
    1. Admitindo $\mathbb{E}[\tau_1] = 1$ (o que decorre de $\mathbb{E}[W_{\tau}^2] = \mathbb{E}[\tau]$, consequência da :eqref:`eq_mdl-sde-wdw` e da média zero da integral de Itô até um tempo de parada), simule $4{,}000$ passeios com passos gaussianos de variância $\Delta t = 10^{-3}$ e estime $\mathbb{E}[\tau_a]$ para $a = 0.5, 1, 2$, com erros padrão de Monte Carlo. As estimativas tendem a ficar ligeiramente acima de $a^2$, de forma mais nítida para $a$ pequeno. Explique o sinal desse viés pelo modo como um passeio discreto cruza um nível e indique como ele escala com $a$ e $\Delta t$.
    1. No experimento do texto, pouco mais da metade das trajetórias permanece dentro de $\pm 2\sqrt{t}$ em todos os $500$ instantes da grade. Use o item (a) para mostrar que essa fração depende apenas do número $n$ de instantes da grade e não do comprimento do intervalo. Meça-a para $n = 50$, $500$ e $5000$. Por qual fator ela cai cada vez que $n$ cresce dez vezes, e o que isso diz sobre o limite $n \to \infty$?
   :exlabel:`ex_mdl-sdes-brownian-scaling-exit-times`

<!--en:4753adec-->
1. **Movimento browniano geométrico e a correção $-\nu^2/2$.** Considere $dX = \mu X\,dt + \nu X\,dW$ com $X_0 > 0$ e sua solução dada pela :eqref:`eq_mdl-sde-gbm`.
    1. Usando $\mathbb{E}\big[e^{\lambda Z}\big] = e^{\lambda^2 v/2}$ para $Z \sim \mathcal{N}(0, v)$, mostre que $\mathbb{E}[X_t] = X_0 e^{\mu t}$ e $\mathbb{E}[X_t^2] = X_0^2 e^{(2\mu + \nu^2) t}$. Encontre a mediana de $X_t$.
    1. Tome $\mu = 0.1$ e $\nu = 0.6$. O que acontece com a média, com a mediana e com uma trajetória típica quando $t \to \infty$? Como essas afirmações podem valer simultaneamente?
    1. Para quais valores de $\nu$, fixado $\mu > 0$, a mediana deixa de crescer? Verifique a condição para os parâmetros de (b) em $100$ trajetórias simuladas com `euler_maruyama` até $t = 20$ com $\Delta t = 10^{-2}$: que fração das trajetórias termina abaixo de $X_0$, e que fração a solução exata da :eqref:`eq_mdl-sde-gbm` prevê?

   *Adaptado de Simo Särkkä e Arno Solin, [Applied Stochastic Differential Equations](https://users.aalto.fi/~asolin/sde-book/sde-book.pdf), Exercício 4.3.*
   :exlabel:`ex_mdl-sdes-geometric-brownian-motion-correction`

<!--en:2d0da9b6-->
1. [code] **Ordem forte e correção de Milstein.** Como explica a :numref:`sec_mdl-sde-strong-weak`, Euler–Maruyama omite o termo de Milstein $\tfrac12 g\,\partial_x g\left((\Delta W)^2 - \Delta t\right)$, e sua ordem forte é $\tfrac12$ a menos que esse termo se anule.
    1. Pela :eqref:`eq_mdl-sde-gbm`, $Y = \log X$ satisfaz uma EDE com ruído aditivo. Aplique `euler_maruyama` a essa EDE com os incrementos `dW_f` e os tamanhos de passo do experimento de ordem forte, exponencie os pontos finais e meça o erro forte contra `gbm_exact`. Explique o resultado.
    1. Use o lema de Itô para mostrar que, para $dX = f(X)\,dt + g(X)\,dW$ com $g > 0$, a variável $Y = \psi(X)$ com $\psi' = 1/g$ tem ruído aditivo unitário, e encontre sua deriva.
    1. O esquema de Milstein :cite:`Milstein.1975` acrescenta aquele termo ao passo de Euler–Maruyama,

       $$\hat X_{n+1} = \hat X_n + f\,\Delta t + g\,\Delta W_n + \tfrac12\, g\,\partial_x g\left((\Delta W_n)^2 - \Delta t\right),$$

       com $f$, $g$ e $\partial_x g$ avaliados em $(\hat X_n, t_n)$. Implemente-o para o movimento browniano geométrico do experimento de ordem forte e meça a inclinação de sua ordem forte nos mesmos incrementos e tamanhos de passo. Por qual fator ele reduz o erro forte em $\Delta t = 2^{-8}$?
   :exlabel:`ex_mdl-sdes-milstein-correction`

<!--en:2450ea4a-->
1. **Preservação exata de variância.** Seja $X_t$ regido pela :eqref:`eq_mdl-sde-vp-marginal` com dados de média zero $X_0$.
    1. Suponha dados de variância unitária e mostre que $\mathbb{E}[X_t^4] = 3 + \bar{\alpha}_t^2\left(\mathbb{E}[X_0^4] - 3\right)$. Especialize para dados de Rademacher $X_0 = \pm 1$ para recuperar a previsão $3 - 2\bar{\alpha}_t^2$ do texto.
    1. O excesso de curtose $\mathbb{E}[X^4]/\textrm{Var}(X)^2 - 3$ é zero para toda gaussiana. A que taxa em $t$ ele decai para $X_t$? Compare essa taxa com a taxa à qual a média condicional $\mathbb{E}[X_t \mid X_0]$ esquece os dados.
    1. Suponha, em vez disso, que os dados tenham variância $s^2$. Encontre $\textrm{Var}(X_t)$. Para $s = 2$ e $\theta = 1$, por quanto tempo o processo deve rodar até que $\textrm{Var}(X_T)$ fique a até $1\%$ da variância da referência $\mathcal{N}(0, 1)$?
   :exlabel:`ex_mdl-sdes-variance-preservation-exactly`

<!--en:84dcc604-->
1. [code] **Itô versus Stratonovich.** ● As somas pelas extremidades esquerda e direita de $\int_0^t W\,dW$ totalizam $W_t^2$ em toda partição (:numref:`sec_mdl-ito-integral`), de modo que sua média vale $\tfrac12 W_t^2$. Somas desse tipo definem a integral de Stratonovich :cite:`Stratonovich.1966`, que obedece à regra da cadeia ordinária.
    1. O método de Heun da :numref:`sec_mdl-euler-runge-kutta` estende-se a EDEs se o termo de ruído for tratado como uma segunda inclinação. O preditor é o passo de Euler–Maruyama $\tilde{X} = \hat X_n + f(\hat X_n)\,\Delta t + g(\hat X_n)\,\Delta W_n$, e o corretor faz a média de ambos os coeficientes:

       $$\hat X_{n+1} = \hat X_n + \tfrac12\left[f(\hat X_n) + f(\tilde{X})\right]\Delta t + \tfrac12\left[g(\hat X_n) + g(\tilde{X})\right]\Delta W_n.$$

       Implemente-o para o movimento browniano geométrico do experimento de ordem forte, com seus incrementos `dW_f` e tamanhos de passo. Compare os valores finais com a solução exata de Itô da :eqref:`eq_mdl-sde-gbm` e com $X_0 \exp(\mu T + \nu W_T)$. Para qual das duas o esquema converge?
    1. Expanda o termo de ruído do corretor em primeira ordem em $\tilde{X} - \hat X_n$ e use $(\Delta W_n)^2 \approx \Delta t$ para mostrar que o esquema comporta-se como Euler–Maruyama para uma EDE de Itô com deriva modificada. Encontre essa deriva e verifique que ela explica o limite observado em (a).
    1. Por que as duas convenções fornecem a mesma solução para toda EDE da forma da :eqref:`eq_mdl-sde-template`?
   :exlabel:`ex_mdl-sdes-ito-versus-stratonovich`

<!--en:f02d88d6-->
1. **Transições exatas de EDEs lineares.** ● Considere a EDE linear $dX = -\theta(t) X\,dt + g(t)\,dW$ com funções contínuas $\theta$ e $g$, e defina $\Theta(t) = \int_0^t \theta(u)\,du$.
    1. Aplique o lema de Itô a $\phi(x, t) = e^{\Theta(t)} x$ e mostre que, dado $X_s$, o estado $X_t$ em um instante posterior $t$ é gaussiano com média $e^{-(\Theta(t) - \Theta(s))} X_s$ e variância $\int_s^t e^{-2(\Theta(t) - \Theta(u))}\, g(u)^2\, du$.
    1. Especialize (a) para a EDE VP da :eqref:`eq_mdl-sde-vp-sde` e mostre que uma transição de qualquer duração leva um estado de variância unitária a outro estado de variância unitária. Reciprocamente, suponha para a EDE linear de (a) que $\textrm{Var}(X_t) = 1$ para todo $t \ge 0$ sempre que $\textrm{Var}(X_0) = 1$, e mostre que $g(t)^2 = 2\,\theta(t)$ em todo $t$.
    1. Considere a EDE semilinear $dX = \left(-\theta X + q(X)\right)dt + g\,dW$ com constantes $\theta, g > 0$ e uma função suave $q$. O passo exponencial de Euler–Maruyama mantém $q$ fixo no valor $q(\hat X_n)$ ao longo de um passo de tamanho $\Delta t$ e resolve a EDE linear restante de forma exata, pelo método de (a). Escreva o passo. Mostre que ele concorda com o passo de Euler–Maruyama da :eqref:`eq_mdl-sde-em` em primeira ordem em $\Delta t$ e que é exato quando $q$ é constante. Para $q \equiv 0$, Euler–Maruyama amortece a média apenas para $\Delta t < 2/\theta$ (:numref:`sec_mdl-stiffness-implicit`). O que limita o tamanho de passo do esquema exponencial?
    1. Passos exatos têm erro fraco nulo para qualquer tamanho de passo. Qual propriedade da deriva e da difusão da EDE VP os torna possíveis? O amostrador generativo de um modelo de difusão simula, para trás no tempo, uma EDE cuja deriva é $-\tfrac12\beta(t)\,x - \beta(t)\,\nabla \log p_t(x)$: a deriva VP somada a um múltiplo de $\nabla \log p_t$, o *escore* da marginal direta, que é uma função não linear de $x$ para dados não gaussianos. Por que seus passos não podem ser tornados exatos? Integradores exponenciais para amostradores de difusão :cite:`Zhang.Chen.2023` aplicam a ideia de (c) à contraparte determinística desse amostrador, uma EDO cuja deriva tem as mesmas duas parcelas com metade do termo de escore (:numref:`sec_mdl-fokker-planck-probability-flow`). Qual parte dessa deriva o passo trata de forma exata, e qual parte ele aproxima?
   :exlabel:`ex_mdl-sdes-exact-vp-discretization`

<!--en:91a99091-->
1. [extended] **Monte Carlo multinível.** ●● Estimar $\mathbb{E}[\varphi(X_T)]$ tomando a média sobre trajetórias de Euler–Maruyama tem duas fontes de erro: o viés fraco do esquema e o ruído amostral. O método de Monte Carlo multinível :cite:`Giles.2008` reduz o custo acoplando trajetórias em diferentes tamanhos de passo, que é um dos usos da precisão forte mencionados na :numref:`sec_mdl-sde-strong-weak`. Em todo o exercício, o erro forte quadrático médio $\mathbb{E}\big[(\hat X_N - X_T)^2\big]^{1/2}$ possui as mesmas ordens do erro forte daquela seção.
    1. Monte Carlo padrão calcula a média de $\varphi(\hat X_N)$ sobre $M$ trajetórias independentes a um custo de $MT/\Delta t$ passos. Suponha um viés fraco $c_1\,\Delta t$ e variância $v$ para $\varphi(\hat X_N)$. Mostre que obter um erro quadrático médio abaixo de $\varepsilon^2$ custa ordem $\varepsilon^{-3}$ passos sob a melhor escolha de $M$ e $\Delta t$.
    1. Seja $P_l$ o valor de $\varphi$ no ponto final de Euler–Maruyama com passo $h_l = T\,2^{-l}$, e escreva $\mathbb{E}[P_L] = \mathbb{E}[P_0] + \sum_{l=1}^{L}\mathbb{E}[P_l - P_{l-1}]$. Cada termo é estimado a partir de $M_l$ pares independentes nos quais a trajetória grossa usa as somas de pares consecutivos de incrementos finos, tal como no experimento de ordem forte. Para $\varphi$ lipschitziana, limite $V_l = \textrm{Var}(P_l - P_{l-1})$ pelo erro forte quadrático médio. Tome $\varphi(x) = x$ e preveja como $V_l$ escala com $h_l$ para o processo OU e para o movimento browniano geométrico daquele experimento, com os mesmos parâmetros. Meça $V_l$ para $l = 1, \ldots, 8$ com `euler_maruyama` e ajuste as inclinações nos níveis mais finos.
    1. Minimize o custo total $\sum_l M_l / h_l$ sujeito a $\sum_l V_l / M_l \le \varepsilon^2 / 2$ usando um multiplicador de Lagrange. Escolha o nível mais fino $L$ de modo que o viés permaneça abaixo de $\varepsilon / \sqrt{2}$. Supondo $V_l \propto h_l^{r}$, mostre que o custo tem ordem $\varepsilon^{-2}$ para $r = 2$ e ordem $\varepsilon^{-2} (\log \varepsilon)^2$ para $r = 1$.
    1. Implemente ambos os estimadores para $\mathbb{E}[X_T] = X_0 e^{\mu T}$ do movimento browniano geométrico do experimento de ordem forte, usando $M_l$ de (c) e os valores medidos de $V_l$. Para $\varepsilon \in \{0.2, 0.1, 0.05, 0.02\}$, registre o número total de passos usado por cada estimador e verifique seu erro ao longo de algumas repetições. Trace $\varepsilon^2$ multiplicado pelo custo em função de $\varepsilon$. Repita com o esquema de Milstein do Exercício :exref:`ex_mdl-sdes-milstein-correction`c no lugar de Euler–Maruyama. Como `euler_maruyama` armazena cada trajetória completa, simule valores grandes de $M_l$ em lotes.
    1. Repita a medição de (b) para a função descontínua $\varphi(x) = \mathbf{1}(x > X_0)$. Por que $V_l$ decai mais lentamente, e que impacto esse decaimento mais lento tem sobre o custo?
   :exlabel:`ex_mdl-sdes-multilevel-monte-carlo`

<!--en:620e008f-->
[Discussões](https://d2l.discourse.group/t/36838)

<!--en:20d5f936-->
Equações Diferenciais Estocásticas, Movimento Browniano e Lema de Itô<br>**processo de Wiener · variação quadrática (dW)² = dt · integral e isometria de Itô · lema de Itô · Ornstein–Uhlenbeck**

<!--en:76824be1-->
::: {.slide title="Uma Recorrência que Transforma Qualquer Início em N(0, 1)"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:667aadf1-->
Inicie 10 000 cópias em $x_0 = 2$ e itere $x_{k+1} = 0.99\,x_k + \sqrt{0.02}\,\xi_k$ com $\xi_k \sim \mathcal{N}(0, 1)$ ($h = 0.01$, $t = kh$). Ao fim de 400 passos, todo vestígio de $x_0 = 2$ desapareceu em $\mathcal{N}(0, 1)$:

<!--en:bea83f3a-->
**Por que $\sqrt{h}$ em vez de $h$?** Ao longo do passo $h = 0.01$, o decaimento determinístico $0.99 = 1 - h$ altera $x$ em $O(h)$, mas o impulso de ruído $\sqrt{2h} = \sqrt{0.02} \approx 0.141$ tem tamanho $O(\sqrt{h})$. Seu **quadrado** é $O(h)$, quebrando a regra da cadeia ordinária.

<!--en:3372cbd5-->
::: {.slide title="Por Que Fluxos Determinísticos Não Podem Esquecer Seu Início"}

<!--en:3933e91a-->
[Processos Diretos de Adição de Ruído]{.kicker}

<!--en:c2f4136f-->
Um modelo generativo de difusão precisa de um processo direto que leve **toda** distribuição de dados $p_0 = p_{\text{data}}$ à mesma distribuição a priori tratável $p_T \approx \mathcal{N}(\mathbf{0}, \mathbf{I})$. Nenhum fluxo invertível de EDO $\Phi_T$ consegue fazer isso (se $\Phi_T$ levasse duas distribuições $p \ne q$ à mesma distribuição, aplicar $\Phi_T^{-1}$ forçaria $p = q$):

<!--en:2fe0490c-->
- **Apenas deriva ($\dot{x} = -x$):** colapsa $x_0 = \pm 2$ na massa pontual $0$ ($\pm 0.0996$ em $t=3$), e não em uma gaussiana.

<!--en:aca2d67e-->
- **Apenas ruído ($dX = \sqrt{2}\,dW$):** espalha cada início como $\mathcal{N}(x_0, 2t)$ (**com explosão de variância**); utilizável quando $\sqrt{2t} \gg |x_0|$, mas sem limite estacionário.

<!--en:75cd536e-->
- **Deriva mais ruído ($dX = -X\,dt + \sqrt{2}\,dW$):** o decaimento da média e a injeção de ruído equilibram-se na distribuição estacionária $\mathcal{N}(0, 1)$ ($\mathcal{N}(\pm 0.0996, 0.9975)$ já em $t = 3$).

<!--en:77479dd9-->
::: {.slide title="De Passeios Aleatórios à Lei de Escala √Δt"}

<!--en:3ba610f8-->
[Construindo o Movimento Browniano]{.kicker}

<!--en:0699e8e8-->
Ao longo de $k = t/\Delta t$ passos independentes de tamanho $\pm c(\Delta t)^a$, a variância total no instante $t$ escala como:

<!--en:9ade3d15-->
- **Único expoente crítico ($a = 1/2$):** se $a > 1/2$, a variância anula-se quando $\Delta t \to 0$; se $a < 1/2$, explode para $\infty$. Apenas passos $\pm\sqrt{\Delta t}$ sobrevivem no limite $W_t \sim \mathcal{N}(0, t)$.

<!--en:b95d8fc4-->
::: {.slide title="O Processo de Wiener: Axiomas, Covariância e Rugosidade"}

<!--en:6c410b17-->
[Movimento Browniano]{.kicker}

<!--en:608ec6fc-->
O limite em tempo contínuo $W_t$ (**movimento browniano** ou **processo de Wiener**) caracteriza-se por quatro axiomas: (1) $W_0 = 0$; (2) **incrementos independentes** $W_t - W_s$ para $s < t$; (3) **incrementos gaussianos** $W_t - W_s \sim \mathcal{N}(0, t - s)$; e (4) **trajetórias amostrais contínuas**.

<!--en:67d9d233-->
- **Receita exata de incremento:** em qualquer intervalo $\Delta t$,
  $$\Delta W = W_{t + \Delta t} - W_t = \sqrt{\Delta t}\,\xi, \quad \xi \sim \mathcal{N}(0, 1)$$

<!--en:df4454e4-->
- **Covariância em dois instantes:** para $s \le t$, escrever $W_t = W_s + (W_t - W_s)$ fornece $\operatorname{Cov}(W_s, W_t) = \mathbb{E}[W_s^2] = \min(s, t)$.

<!--en:9548ed42-->
- **Trajetórias diferenciáveis em ponto algum:** o quociente de diferenças explode quando $\Delta t \to 0$:
  $$\left|\frac{\Delta W}{\Delta t}\right| = \frac{|\xi|}{\sqrt{\Delta t}} \;\xrightarrow{\Delta t \to 0}\; \infty$$

<!--en:1766f82f-->
::: {.slide title="Marginais Pontuais vs. Envoltórias de Trajetória"}

<!--en:06508599-->
[Simulando Trajetórias Brownianas]{.kicker}

<!--en:547b7a4e-->
Em qualquer instante fixo $t$, $W_t \sim \mathcal{N}(0, t)$ permanece dentro da envoltória de dois desvios padrão $\pm 2\sqrt{t}$ com probabilidade $95.4\%$. Que fração de $20{,}000$ trajetórias simuladas permanece dentro de $\pm 2\sqrt{t}$ em *todos* os instantes da grade em $[0, 1]$?

<!--en:9d52a2d8-->
**Distribuições pontuais vs. de trajetória:** cada instante adicional de inspeção dá a uma trajetória serrilhada mais uma oportunidade de cruzar a fronteira ($70\%$ permanecem dentro ao longo de 50 instantes, $54\%$ ao longo de 500 instantes e $0\%$ em tempo contínuo, pois trajetórias brownianas cruzam $\pm 2\sqrt{t}$ infinitas vezes perto de $t = 0$).

<!--en:44b26d4d-->
::: {.slide title="Variação Quadrática do Movimento Browniano: (dW)² = dt"}

<!--en:8e75e3d7-->
[Fundamento do Cálculo de Itô]{.kicker}

<!--en:84603f1c-->
Particione $[0, t]$ em $0 = t_0 < t_1 < \cdots < t_n = t$ com malha $h_{\max} = \max_i \Delta t_i$. Para uma trajetória suave $|x'(t)| \le M$, a soma dos quadrados dos incrementos se anula ($\sum_i (\Delta x_i)^2 \le M^2 h_{\max} t \to 0$). Para o movimento browniano, a soma aleatória converge para o tempo determinístico $t$:

<!--en:f3c12dd2-->
- **Média igual ao tempo decorrido:** como $\Delta W_i \sim \mathcal{N}(0, \Delta t_i)$,
  $$\mathbb{E}[Q_n] = \sum_{i=0}^{n-1} \mathbb{E}\!\left[(\Delta W_i)^2\right] = \sum_{i=0}^{n-1} \Delta t_i = t$$

<!--en:b5d9b412-->
- **Variância anula-se como $O(h_{\max})$:** usando $\mathbb{E}[\xi^4] = 3$, temos $\operatorname{Var}((\Delta W_i)^2) = 2\Delta t_i^2$, logo, por independência:
  $$\mathbb{E}\!\left[(Q_n - t)^2\right] = \operatorname{Var}(Q_n) = 2\sum_{i=0}^{n-1} \Delta t_i^2 \le 2h_{\max}t \to 0$$

<!--en:2a0e94bf-->
::: {.slide title="Medindo a Variação Quadrática em uma Única Trajetória"}

<!--en:1b718c47-->
[Verificação Numérica]{.kicker}

<!--en:a71a297d-->
Examinar uma única realização browniana em $[0, 1]$ ao longo de subgrades de $n = 16$ até $2^{18}$ intervalos confirma que $\sum_{i=0}^{n-1} (\Delta W_i)^2 \to 1$ com desvio padrão $\sqrt{2/n}$, enquanto $\sum (\Delta \sin 2\pi t_i)^2 \approx 2\pi^2 / n \to 0$:

<!--en:e561605a-->
**A tabela de multiplicação de Itô:** em diferenciais estocásticos, os quadrados de incrementos brownianos sobrevivem em primeira ordem, enquanto produtos de ordem superior se anulam:
$$(dW)^2 = dt, \qquad dW\,dt = 0, \qquad (dt)^2 = 0$$

<!--en:b3073999-->
::: {.slide title="Por Que Somas de Riemann Discordam em Integrais Estocásticas"}

<!--en:c7e31ce8-->
[O Dilema do Ponto de Avaliação]{.kicker}

<!--en:e0b6d591-->
Para uma curva suave, somas de Riemann pela extremidade esquerda e pela extremidade direita convergem para a mesma integral. Para $\int_0^t W_s\,dW_s$, a diferença entre elas é a variação quadrática:

<!--en:7ce63e77-->
- **Dois limites diferentes:** como a soma das aproximações pela esquerda e pela direita é telescópica ($\sum_i (W_{t_{i+1}} + W_{t_i})\Delta W_i = \sum_i (W_{t_{i+1}}^2 - W_{t_i}^2) = W_t^2$), a soma pela extremidade esquerda converge para $\frac{1}{2}(W_t^2 - t)$, enquanto a soma pela extremidade direita converge para $\frac{1}{2}(W_t^2 + t)$.

<!--en:9e130fd3-->
::: {.slide title="A Integral de Itô e a Isometria de Itô"}

<!--en:70094b5f-->
[Integração Estocástica]{.kicker}

<!--en:7be09125-->
A **integral de Itô** avalia $H_s$ na **extremidade esquerda** $t_i$, de modo que $H_i$ é independente do impulso futuro $\Delta W_i = W_{t_{i+1}} - W_{t_i}$:

<!--en:d5d6278f-->
- **Martingale e isometria de Itô:** a avaliação na extremidade esquerda garante média zero e elimina todos os termos cruzados $i < j$ ao elevar a soma ao quadrado.

<!--en:e7f2a5bb-->
::: {.slide title="Equações Diferenciais Estocásticas de Itô: Deriva e Ruído"}

<!--en:28e7d8c8-->
[Anatomia de uma EDE]{.kicker}

<!--en:0f1f3be9-->
Uma **equação diferencial estocástica (EDE) de Itô** combina uma seta determinística de velocidade com um impulso browniano aleatório:

<!--en:e380486b-->
- **Deriva $f(X, t)$:** a velocidade média condicional em um intervalo curto, $\mathbb{E}[dX \mid X_t] = f(X_t, t)\,dt$.

<!--en:a8224196-->
- **Difusão $g(X, t)$:** a amplitude do ruído que define a taxa local de injeção de variância, $\operatorname{Var}(dX \mid X_t) = g(X_t, t)^2\,dt$.

<!--en:980103ea-->
- **Ruído aditivo vs. multiplicativo:**
  - **Ruído aditivo ($g = g(t)$):** a amplitude do ruído depende apenas do tempo (usado em todos os modelos de difusão padrão).
  - **Ruído multiplicativo ($g = g(X, t)$):** a amplitude do ruído escala com o estado (por exemplo, movimento browniano geométrico $g(X) = \nu X$).

<!--en:e6c2b101-->
::: {.slide title="Por Que a Regra da Cadeia Ordinária Falha: A Diferença de Jensen"}

<!--en:9f64ac72-->
[Intuição Geométrica para o Lema de Itô]{.kicker}

<!--en:35527ae0-->
A regra da cadeia ordinária prevê $d(W_t^2) = 2W_t\,dW_t$, que integra para $\int_0^t 2W_s\,dW_s = W_t^2 - t$, perdendo o termo $+t$. Um passo de um passeio por lançamentos de moeda mostra por que qualquer função curva $\phi(x)$ sofre uma deriva determinística sob ruído simétrico:

<!--en:e15e7ce4-->
- **Impulso simétrico sobre uma curva convexa:** partindo de $x$, um passo $\pm\sqrt{\Delta t}$ cai em $x + \sqrt{\Delta t}$ ou $x - \sqrt{\Delta t}$ com probabilidade $\frac{1}{2}$ cada.

<!--en:2a2e92a5-->
- **Diferença de Jensen de segunda ordem:** para $\phi(x) = x^2$ ($\phi''(x) = 2$), o valor médio após o passo é:
  $$\frac{1}{2}\left[(x + \sqrt{\Delta t})^2 + (x - \sqrt{\Delta t})^2\right] = x^2 + \Delta t = \phi(x) + \frac{1}{2}\phi''(x)\,\Delta t$$

<!--en:52a12212-->
- **Taxa não nula no limite:** como $(\Delta W)^2 \approx \Delta t$, o ganho de curvatura $+\frac{1}{2}\phi''(x)$ por unidade de tempo sobrevive ao limite $\Delta t \to 0$.

<!--en:9075a0b2-->
::: {.slide title="Teorema: Lema de Itô (A Regra da Cadeia Estocástica)"}

<!--en:0fcbf466-->
[Teorema Central]{.kicker}

<!--en:2bd74413-->
Expandir $\phi(X_t, t)$ até segunda ordem em $dX = f\,dt + g\,dW$ e aplicar $(dX)^2 = g^2(dW)^2 = g^2\,dt$ fornece o **lema de Itô**:

<!--en:d4e551db-->
- **Forma multivariada isotrópica ($\mathbb{R}^d$):** $d\phi = (\partial_t\phi + \nabla\phi\cdot\mathbf{f} + \tfrac12 g(t)^2\Delta\phi)\,dt + g(t)\nabla\phi\cdot d\mathbf{W}_t$, em que $\tfrac12 g^2\Delta\phi$ é a correção de curvatura de Itô.

<!--en:a3b5abee-->
::: {.slide title="Observando a Correção de Itô Acumular-se em uma Trajetória"}

<!--en:27b6be3c-->
[Verificação Numérica do Lema de Itô]{.kicker}

<!--en:c5557f79-->
Em $X_t = W_t$ ($f = 0, g = 1$) com $\phi(x) = x^2$, o lema de Itô fornece $d(W_t^2) = 2W_t\,dW_t + dt$, de modo que $W_t^2 - \int_0^t 2W_s\,dW_s = t$ deterministicamente ao longo de cada trajetória individual:

<!--en:27a5bbd1-->
A curva da regra da cadeia ingênua $\int_0^t 2W_s\,dW_s$ fica abaixo de $W_t^2$ pela variação quadrática acumulada $\sum (\Delta W_i)^2 \approx t$; somar $+t$ restaura a concordância exata trajetória a trajetória.

<!--en:084a3349-->
::: {.slide title="Aplicação Resolvida: Movimento Browniano Geométrico"}

<!--en:4c31277e-->
[Ruído Multiplicativo e Deslocamento Côncavo da Deriva]{.kicker}

<!--en:6d4cb371-->
A EDE $dX_t = \mu X_t\,dt + \nu X_t\,dW_t$ ($X_0 > 0$) modela uma grandeza positiva cuja amplitude de ruído $g(X) = \nu X$ é proporcional ao seu nível atual (**ruído multiplicativo**):

<!--en:0f295729-->
- **Transformação logarítmica via lema de Itô:** aplique o lema de Itô a $\phi(x) = \log x$, que tem $\phi'(x) = \frac{1}{x}$ e $\phi''(x) = -\frac{1}{x^2}$:
  $$d\log X_t = \frac{1}{X_t}\,dX_t + \frac{1}{2}\left(-\frac{1}{X_t^2}\right)(\nu^2 X_t^2)\,dt = \left(\mu - \frac{1}{2}\nu^2\right)dt + \nu\,dW_t$$

<!--en:e7f05325-->
- **Solução exata em forma fechada:** integrar de $0$ a $t$ e exponenciar fornece:
  $$X_t = X_0 \exp\!\left(\left(\mu - \frac{1}{2}\nu^2\right)t + \nu W_t\right)$$

<!--en:ebbb50ab-->
- **Divergência entre média e mediana:** como $\log x$ é estritamente côncava ($\phi'' < 0$), o ruído simétrico reduz a taxa de crescimento da mediana para $\mu - \frac{1}{2}\nu^2$, embora a esperança continue crescendo à taxa da deriva $\mathbb{E}[X_t] = X_0 e^{\mu t}$.

<!--en:06c17415-->
::: {.slide title="O Processo de Ornstein–Uhlenbeck e a Reversão à Média"}

<!--en:ef07149e-->
[O Processo Canônico de Difusão]{.kicker}

<!--en:2be01088-->
Adicionar ruído browniano de amplitude constante $g\,dW$ à equação de decaimento linear $\dot{x} = -\theta x$ ($\theta > 0$) produz o **processo de Ornstein–Uhlenbeck (OU)**:

<!--en:6b36e8a2-->
- **Solução exata via fator integrante:** aplique o lema de Itô a $\phi(x, t) = e^{\theta t}x$. Como $\phi$ é linear em $x$ ($\phi_{xx} = 0$), a correção de Itô é **nula**:
  $$d\!\left(e^{\theta t}X_t\right) = \theta e^{\theta t}X_t\,dt + e^{\theta t}(-\theta X_t\,dt + g\,dW_t) = g\,e^{\theta t}\,dW_t$$

<!--en:aa0aed6c-->
- **Integral de memória decrescente:** integrar de $0$ a $t$ fornece:
  $$X_t = X_0\,e^{-\theta t} + g\int_0^t e^{-\theta(t-s)}\,dW_s$$

<!--en:7e194dd6-->
::: {.slide title="Kernel Gaussiano OU em Forma Fechada e Distribuição Estacionária"}

<!--en:5d61fcfa-->
[Kernel de Transição]{.kicker}

<!--en:08ad679a-->
Como o integrando $e^{-\theta(t-s)}$ é determinístico, $\int_0^t e^{-\theta(t-s)}\,dW_s$ é uma variável aleatória gaussiana com média $0$ e variância dada diretamente pela **isometria de Itô**:

<!--en:ff48566c-->
**Proposição (kernel de transição OU):** dado $X_0 = x_0$, o estado em qualquer instante $t > 0$ é exatamente gaussiano:
$$X_t \mid X_0 = x_0 \;\sim\; \mathcal{N}\!\left(\alpha_t x_0,\; \sigma_t^2\right), \qquad \alpha_t = e^{-\theta t}, \qquad \sigma_t^2 = \frac{g^2}{2\theta}\left(1 - e^{-2\theta t}\right)$$

<!--en:fba642dd-->
- **Distribuição estacionária ($t \to \infty$):** após alguns múltiplos do tempo de relaxação $1/\theta$, a média $x_0 e^{-\theta t} \to 0$ e a variância satura em $\sigma_\infty^2 = \frac{g^2}{2\theta}$, de modo que $X_t \to \mathcal{N}\!\left(0, \frac{g^2}{2\theta}\right)$ a partir de todo estado inicial $x_0$.

<!--en:1aa97064-->
::: {.slide title="Normalização Preservadora de Variância e a EDE VP"}

<!--en:af937992-->
[Fundamento do DDPM]{.kicker}

<!--en:1243e560-->
Escolher $g^2 = 2\theta$ fixa a variância estacionária em $\frac{g^2}{2\theta} = 1$ e vincula diretamente a variância do ruído ao decaimento do sinal via $\sigma_t^2 = 1 - \alpha_t^2$. Escrevendo $\bar{\alpha}_t = \alpha_t^2 = e^{-2\theta t}$ (notação do DDPM):

<!--en:e949f841-->
- **Por que se chama preservadora de variância (VP):** se a distribuição de dados $X_0$ tem média $0$ e variância unitária $\operatorname{Var}(X_0) = 1$, então em **todo** instante $t \ge 0$:
  $$\operatorname{Var}(X_t) = \bar{\alpha}_t \operatorname{Var}(X_0) + (1 - \bar{\alpha}_t) = \bar{\alpha}_t + 1 - \bar{\alpha}_t = 1$$

<!--en:c61845c4-->
- **Remodelagem da forma:** os momentos superiores ainda evoluem rumo a uma gaussiana — para dados de Rademacher $X_0 \in \{\pm 1\}$, o quarto momento sobe suavemente de $\mathbb{E}[X_0^4] = 1$ para $\mathbb{E}[X_t^4] = 3 - 2\bar{\alpha}_t^2 \to 3$.

<!--en:34245be2-->
- **Cronograma dependente do tempo (EDE VP):** permitir que a taxa $\beta(t) = 2\theta(t) = g(t)^2$ cresça com o tempo fornece $dX = -\frac{1}{2}\beta(t)X\,dt + \sqrt{\beta(t)}\,dW$, cuja marginal tem $\bar{\alpha}_t = \exp\!\big(-\int_0^t \beta(s)\,ds\big)$.

<!--en:b3ec95de-->
::: {.slide title="Simulando EDEs: Euler–Maruyama vs. Transições Exatas"}

<!--en:4ea66207-->
[Esquemas Numéricos para EDEs]{.kicker}

<!--en:4e0b6dcb-->
**Euler–Maruyama** congela $f$ e $g$ no início de cada passo $\Delta t$ e injeta um impulso gaussiano de escala $\sqrt{\Delta t}$:

<!--en:003b6f63-->
- **OU exato vs. Euler–Maruyama ($\theta = 1, g = \sqrt{2}, \Delta t = 0.01$):** os passos exatos do DDPM usam $a = e^{-\theta\Delta t}$ e $b = 1 - e^{-2\theta\Delta t}$ ($v_\infty = 1.000$), enquanto o fator $1 - \theta\Delta t$ de Euler–Maruyama infla $v_\infty = 1.005$ (viés de $+0.5\%$).

<!--en:7b14f5c0-->
::: {.slide title="Implementando Euler–Maruyama em Lote com Ruído Compartilhado"}

<!--en:038c5778-->
[Simulador Limpo de EDEs]{.kicker}

<!--en:32f3aee1-->
Passar os incrementos brownianos `dW` como argumento explícito permite conduzir grades temporais grossas e finas com **exatamente a mesma realização de ruído** ao medir a convergência forte trajetória a trajetória:

<!--en:c476c19a-->
- **Correção de ordem superior de Milstein ($p_{\text{strong}} = 1$):** somar a integral de difusão intrapasso omitida $\frac{1}{2}g(\hat{X}_n)\,\partial_x g(\hat{X}_n)\big((\Delta W_n)^2 - \Delta t\big)$ à atualização de Euler–Maruyama restaura a ordem forte $1$ mesmo sob ruído multiplicativo.

<!--en:76ffcbdc-->
::: {.slide title="Erro Forte por Trajetória vs. Erro Fraco em Distribuição"}

<!--en:8ad08df4-->
[Duas Noções de Convergência]{.kicker}

<!--en:9a076ce0-->
Como soluções de EDEs são variáveis aleatórias, a precisão numérica pode ser avaliada tanto pela proximidade com que uma trajetória simulada acompanha uma realização específica de $W_t$ quanto pela proximidade entre o histograma no instante $T$ e a verdadeira distribuição marginal:

<!--en:2d512ff9-->
- **Erro forte ($\mathbb{E}\,|\hat{X}_N - X_T| \le C\,\Delta t^p$):** acopla execuções grossas e finas usando **exatamente a mesma trajetória browniana** $W_t$. Necessário em Monte Carlo multinível.

<!--en:29ce00b0-->
- **Erro fraco ($|\mathbb{E}\,\varphi(\hat{X}_N) - \mathbb{E}\,\varphi(X_T)| \le C\,\Delta t^p$):** compara esperanças ou histogramas no instante $T$ entre sorteios independentes de ruído. **Amostradores generativos de difusão exigem apenas convergência fraca.**

<!--en:3e9a4d21-->
::: {.slide title="Ordem Forte: Ruído Aditivo vs. Multiplicativo"}

<!--en:10d0da67-->
[Convergência por Trajetória]{.kicker}

<!--en:022123aa-->
Por que Euler–Maruyama atinge ordem forte $p = 1$ no processo OU com ruído aditivo, mas cai para ordem forte $p = 1/2$ no movimento browniano geométrico com ruído multiplicativo ($g(X) = \nu X$)?

<!--en:3ed729ed-->
- **O termo de Milstein omitido:** congelar $g(X)$ ignora sua variação dentro do passo $g(X_s) - g(X_{t_n}) \approx g\,\partial_x g\,(W_s - W_{t_n})$, cuja integral de Itô em $[t_n, t_{n+1}]$ é:
  $$g\,\partial_x g \int_{t_n}^{t_{n+1}} (W_s - W_{t_n})\,dW_s = \frac{1}{2}g\,\partial_x g\left((\Delta W_n)^2 - \Delta t\right)$$

<!--en:aadcfa03-->
- **Passeio aleatório dos erros por passo:** cada passo omite um erro de média zero e tamanho $O(\Delta t)$; somar $N = T/\Delta t$ erros independentes produz $\sqrt{N}\,\Delta t = O(\Delta t^{1/2})$, a menos que $\partial_x g = 0$ (ruído aditivo, no qual a ordem forte é $O(\Delta t)$).

<!--en:fd805158-->
::: {.slide title="Medindo a Ordem Fraca 1 via Recorrências Exatas de Momentos"}

<!--en:d1b9c9ed-->
[Convergência em Distribuição]{.kicker}

<!--en:7c641fb2-->
Como todo termo estocástico omitido tem **média zero**, o viés distributivo de um passo de Euler–Maruyama é $O(\Delta t^2)$, acumulando-se ao longo de $N = T/\Delta t$ passos em **ordem fraca $1$** ($O(\Delta t)$) tanto para ruído aditivo quanto para ruído multiplicativo:

<!--en:64908a6a-->
**Armadilha Itô vs. Stratonovich:** solucionadores ingênuos de ordem superior para EDOs não podem ser conectados diretamente a EDEs multiplicativas — aplicar o preditor-corretor de Heun a $g(X)$ faz a média das extremidades esquerda e direita, convergindo para a solução de **Stratonovich** $X_0 e^{\mu T + \nu W_T}$ em vez da solução de Itô $X_0 e^{(\mu - \nu^2/2)T + \nu W_T}$.

<!--en:1cc0de35-->
::: {.slide title="Teste de Conceitos: Cálculo de Itô e Ornstein–Uhlenbeck"}

<!--en:26a317d8-->
[Teste de Conceitos]{.kicker}

<!--en:f5ee458d-->
Resolva estes três problemas de cálculo estocástico:

<!--en:ecd2d85d-->
1. **Lema de Itô em uma cúbica:** para o movimento browniano padrão $W_t$, calcule o diferencial estocástico $d(W_t^3)$ e encontre $\mathbb{E}[W_t^3]$ e $\mathbb{E}[W_t^2]$.

<!--en:f106d5cc-->
2. **Variância estacionária:** considere o processo OU $dX_t = -3X_t\,dt + \sqrt{3}\,dW_t$ iniciado em $X_0 = 5$. Qual é sua distribuição limite quando $t \to \infty$?

<!--en:8e2ca0aa-->
3. **Ordem forte vs. fraca:** se você dividir o tamanho de passo por quatro ($\Delta t \to \Delta t / 4$) em Euler–Maruyama sobre uma EDE com ruído multiplicativo, por qual fator diminui o **erro forte**, e por qual fator diminui o **erro fraco**?

<!--en:557b98b6-->
**Respostas:**

<!--en:5b4fbf91-->
1. Com $\phi(x) = x^3$, temos $\phi' = 3x^2$ e $\phi'' = 6x$, logo $d(W_t^3) = 3W_t^2\,dW_t + \frac{1}{2}(1)^2(6W_t)\,dt = 3W_t^2\,dW_t + 3W_t\,dt$. Por simetria, $\mathbb{E}[W_t^3] = 0$, enquanto $d(W_t^2) = 2W_t\,dW_t + dt \implies \mathbb{E}[W_t^2] = t$.

<!--en:cce96e62-->
2. Com $\theta = 3$ e $g^2 = 3$, a distribuição estacionária é $\mathcal{N}\!\left(0, \frac{g^2}{2\theta}\right) = \mathcal{N}\!\left(0, \frac{1}{2}\right)$.

<!--en:22daccd1-->
3. O erro forte (ordem $1/2$) diminui por um fator de $4^{1/2} = 2\times$; o erro fraco (ordem $1$) diminui por um fator de $4^1 = 4\times$.

<!--en:f2569b54-->
::: {.slide title="Resumo: Movimento Browniano, Cálculo de Itô e EDEs"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:6b834c03-->
| Conceito | Fórmula matemática | Papel em difusão e modelagem estocástica |

<!--en:da492180-->
| **Incremento browniano** | $\Delta W = W_{t+\Delta t} - W_t = \sqrt{\Delta t}\,\xi$, $\xi \sim \mathcal{N}(0, 1)$ | Única escala com variância finita e não nula $\operatorname{Var}(W_t) = t$ |

<!--en:1fc2436a-->
| **Variação quadrática** | $\sum_i (\Delta W_i)^2 \to t$ em $L^2$ $\iff (dW)^2 = dt$ | Faz termos de Taylor de segunda ordem sobreviverem em ordem $dt$ |

<!--en:6c90996a-->
| **Integral e isometria de Itô** | $\mathbb{E}\!\left[\int_0^t H_s\,dW_s\right] = 0$, $\mathbb{E}\!\left[\left(\int_0^t H_s\,dW_s\right)^2\right] = \int_0^t \mathbb{E}[H_s^2]\,ds$ | Avaliação na extremidade esquerda preserva média zero e calcula variâncias |

<!--en:99352bae-->
| **Lema de Itô** | $d\phi = (\phi_t + f\phi_x + \frac{1}{2}g^2\phi_{xx})\,dt + g\phi_x\,dW$ | Regra da cadeia estocástica; gera o laplaciano $\frac{1}{2}g^2\Delta\phi$ em $\mathbb{R}^d$ |

<!--en:29b4953e-->
| **Kernel OU / EDE VP** | $X_t \mid X_0 \sim \mathcal{N}(\sqrt{\bar{\alpha}_t}X_0, (1-\bar{\alpha}_t)\mathbf{I})$ ($g^2 = 2\theta$) | Adição direta de ruído em forma fechada rumo a $\mathcal{N}(\mathbf{0}, \mathbf{I})$ em um único sorteio gaussiano |

<!--en:7d43962e-->
| **Euler–Maruyama** | $\hat{X}_{n+1} = \hat{X}_n + f\Delta t + g\sqrt{\Delta t}\,\xi_n$ | Ordem forte $1$ (aditivo) ou $1/2$ (multiplicativo); ordem fraca $1$ |
