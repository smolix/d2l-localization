<!--en:572c847e-->
# Dualidade

<!--en:e7119089-->
Quando um resolvedor iterativo deixa de progredir e informa convergência, resta uma pergunta natural: o ponto retornado é de fato ótimo? Para uma função convexa irrestrita, um gradiente nulo resolve a questão de imediato (:numref:`sec_mdl-convexity`). Com restrições, porém, o ótimo geralmente fica na fronteira com um gradiente não nulo (:numref:`sec_mdl-constrained-optimization-duality`), de modo que esse teste simples desaparece. Tanto resolvedores numéricos quanto demonstrações matemáticas precisam, portanto, de uma ferramenta diferente: uma cota inferior confiável sobre o valor ótimo. Nesta seção desenvolvemos uma maneira sistemática de construir tais cotas e revelamos o que os multiplicadores de Lagrange das condições KKT de fato medem.

<!--en:52215460-->
Para ver a dificuldade concretamente, voltemos ao problema de corte (clipping) da :numref:`subsec_mdl-kkt-conditions`. Lá minimizamos a distância quadrática $\tfrac12\|\mathbf{x} - \mathbf{x}_0\|^2$ até o alvo $\mathbf{x}_0 = (3, 4)$ sobre o disco unitário $\|\mathbf{x}\| \le 1$, encontrando o ótimo $\mathbf{x}^\star = (0.6, 0.8)$ com valor ótimo $8$. (Escrevemos $\mathbf{x}_0$ aqui em vez de $\mathbf{y}$, reservando $\mathbf{y}$ para rótulos e para o argumento da conjugada convexa mais adiante.) Agora imagine que um resolvedor iterativo pare em $\mathbf{x} = (0.55, 0.835)$. Esse ponto é viável, pois $\|\mathbf{x}\|^2 = 0.9997 \le 1$, e atinge um valor de função objetivo igual a $8.01$. Como saber se $8.01$ é quase ótimo, ou se algum outro ponto no disco chega a $7$? O gradiente no ótimo verdadeiro é $(-2.4, -3.2)$, nada perto de zero, e o disco contém infinitos pontos, de modo que verificá-los um a um está fora de cogitação.

<!--en:777003f0-->
A ideia central é incorporar a restrição à função objetivo. Some à função objetivo um múltiplo não negativo $\lambda \ge 0$ da função de restrição $\tfrac12(\|\mathbf{x}\|^2 - 1)$. Em todo ponto viável esse termo somado é não positivo, de modo que minimizar o objetivo modificado sobre *todo* o $\mathbb{R}^2$ deve produzir um valor não superior ao ótimo restrito. Cada escolha de $\lambda \ge 0$ produz assim uma cota inferior por meio de uma minimização irrestrita, e $\lambda = 4$ fornece uma cota de $8$ — provando imediatamente que o valor $8.01$ do resolvedor está a $0.01$ do ótimo. Buscar a mais justa dessas cotas define um problema de otimização companheiro, o *problema dual*. Notavelmente, o problema dual é sempre convexo, mesmo quando o problema original não é. Para um problema convexo com um ponto estritamente viável, seu valor ótimo coincide com o ótimo restrito, e seus multiplicadores ótimos nos dizem quão rapidamente o valor ótimo melhora quando cada restrição é relaxada.

<!--en:5ccb2b35-->
A seguir, usamos primeiro essa ideia de limitação para demonstrar a otimalidade no problema de corte e enunciamos a *dualidade fraca*, um argumento de duas linhas que vale para todo problema de otimização. Em seguida, estabelecemos a *dualidade forte* para problemas convexos, cuja demonstração contém o único passo geométrico sutil da seção, e interpretamos os multiplicadores ótimos como *preços-sombra*, conectando diretamente o decaimento de pesos a restrições de norma. Após introduzir a *conjugada convexa* como uma ferramenta conveniente para calcular duais de problemas com restrições lineares (que pode ser lida rapidamente em uma primeira leitura), trabalhamos três exemplos esclarecedores: a máquina de vetores de suporte, a alocação de potência por enchimento de água (water-filling) e um problema não convexo cuja melhor cota dual permanece estritamente abaixo de seu ótimo. Todos os cálculos são pequenos o suficiente para o NumPy, e `d2l` cuida dos gráficos.

<!--en:40c031e5-->
## O Problema Dual

<!--en:e47938fc-->
Nosso primeiro objetivo é demonstrar que nenhum ponto viável do problema de corte atinge um valor abaixo de $8$, sem verificar pontos viáveis um por um. Toda cota inferior nesta seção apoia-se em uma única observação elementar: em qualquer ponto viável, toda função de restrição de desigualdade é não positiva.

<!--en:67511456-->
### Uma Cota Inferior a Partir de um Multiplicador

<!--en:57d90043-->
Relembre o problema de corte: minimizar $f(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{x}_0\|^2$ com $\mathbf{x}_0 = (3, 4)$, sujeito a $g(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|^2 - 1) \le 0$. Incluir o fator $\tfrac12$ em $g$ simplesmente faz seu gradiente ser igual a $\mathbf{x}$. Pelas condições KKT já conhecemos a solução: $\mathbf{x}^\star = \mathbf{x}_0 / \|\mathbf{x}_0\| = (0.6, 0.8)$ com valor ótimo $p^\star = \tfrac12(5 - 1)^2 = 8$ e multiplicador ótimo $\lambda^\star = 4$, determinado pela condição de estacionariedade $\nabla f(\mathbf{x}^\star) + \lambda^\star \mathbf{x}^\star = (-2.4, -3.2) + 4\,(0.6, 0.8) = \mathbf{0}$.

<!--en:0bb19240-->
Agora escolha qualquer multiplicador $\lambda \ge 0$ e qualquer ponto viável $\mathbf{x}$. Como $g(\mathbf{x}) \le 0$ e $\lambda \ge 0$, seu produto $\lambda g(\mathbf{x})$ é não positivo, o que significa $f(\mathbf{x}) + \lambda g(\mathbf{x}) \le f(\mathbf{x})$. Minimizar o lado esquerdo sobre todo o $\mathbb{R}^2$ só pode torná-lo ainda menor, logo esse mínimo irrestrito é no máximo $f(\mathbf{x})$. Como isso vale para todo $\mathbf{x}$ viável, vale também para o melhor $\mathbf{x}$ viável:

<!--en:12379109-->
Vamos avaliar o lado esquerdo explicitamente. A função a ser minimizada é o lagrangiano $\mathcal{L}(\mathbf{x}, \lambda) = \tfrac12\|\mathbf{x} - \mathbf{x}_0\|^2 + \tfrac\lambda2(\|\mathbf{x}\|^2 - 1)$. Para qualquer $\lambda \ge 0$, trata-se de uma quadrática convexa em $\mathbf{x}$ com hessiana $(1 + \lambda)\mathbf{I}$, de modo que seu único minimizador ocorre quando o gradiente $(\mathbf{x} - \mathbf{x}_0) + \lambda \mathbf{x}$ se anula: $\mathbf{x}(\lambda) = \mathbf{x}_0 / (1 + \lambda)$. Aumentar $\lambda$ encolhe $\mathbf{x}_0$ mais fortemente em direção à origem. Substituindo $\mathbf{x}(\lambda)$ de volta no lagrangiano — usando $\mathbf{x}(\lambda) - \mathbf{x}_0 = -\lambda\mathbf{x}_0 / (1 + \lambda)$ e $\|\mathbf{x}_0\|^2 = 25$ — obtemos $\tfrac12\|\mathbf{x}(\lambda) - \mathbf{x}_0\|^2 = \tfrac{25}{2}\lambda^2/(1+\lambda)^2$ e $\tfrac\lambda2\|\mathbf{x}(\lambda)\|^2 = \tfrac{25}{2}\lambda/(1+\lambda)^2$. Somar essas duas frações cancela um fator $(1 + \lambda)$, deixando o valor mínimo como uma função simples de $\lambda$:

<!--en:8ea99047-->
Os dois termos puxam em sentidos opostos. À medida que $\lambda$ cresce, o primeiro termo sobe em direção a $12.5$, enquanto o segundo termo — proveniente da constante $-\tfrac12$ dentro de $g$ — cai linearmente sem limite. A cota inferior mais justa fica onde esses dois efeitos se equilibram.

<!--en:bf076653-->
Substituir alguns números torna esse equilíbrio concreto: $q(0) = 0$, $q(1) = 5.75$, $q(2) = 7.33$, $q(3) = 7.875$, $q(4) = 8$, $q(5) = 7.92$ e $q(8) = 7.11$. Cada um desses valores é uma cota inferior válida para $p^\star$. Diferenciando, obtemos $q'(\lambda) = \tfrac{25}{2(1 + \lambda)^2} - \tfrac12$, que se anula quando $(1 + \lambda)^2 = 25$, ou $\lambda = 4$. Como $q''(\lambda) = -25/(1 + \lambda)^3 < 0$, $\lambda = 4$ é o único máximo, atingindo $q(4) = 10 - 2 = 8 = p^\star$. A melhor cota inferior coincide com o ótimo verdadeiro, e o multiplicador que a atinge é o multiplicador KKT. Isso certifica que o valor $8.01$ do resolvedor está a $0.01$ do ótimo; até mesmo um chute não otimizado como $\lambda = 3$ já certifica que ele está a menos de $0.135$.

<!--en:f09aa88d-->
Por que $\lambda = 4$ atinge o ótimo? Observe o valor da restrição no minimizador do lagrangiano: $g(\mathbf{x}(\lambda)) = \tfrac12\bigl(25/(1 + \lambda)^2 - 1\bigr)$. Quando $\lambda < 4$, o multiplicador é fraco demais para puxar o minimizador para dentro do disco unitário (por exemplo, $\mathbf{x}(1) = (1.5, 2)$ tem norma $2.5$), logo $g(\mathbf{x}(\lambda)) > 0$ e a cota reflete um ponto inviável. Quando $\lambda > 4$, o multiplicador puxa o minimizador longe demais para dentro (por exemplo, $\mathbf{x}(8)$ tem norma $\tfrac59$), de modo que $\lambda g(\mathbf{x}(\lambda)) < 0$ puxa a cota de volta para baixo. Exatamente em $\lambda = 4$, o minimizador $\mathbf{x}(4) = (0.6, 0.8)$ pousa sobre o círculo de fronteira, o termo de penalidade $\lambda g(\mathbf{x}(\lambda))$ se anula e a cota coincide com o objetivo de um ponto viável.

<!--en:ff322069-->
Vamos traçar $q(\lambda)$ ao lado de $p^\star$ sobre uma grade de valores de $\lambda$ para ver como essas cotas se comportam.

<!--en:820973a4-->
A curva resultante é côncava e permanece em toda parte abaixo da reta horizontal $p^\star = 8$, tocando-a uma única vez em $\lambda = 4$. Surpreendentemente, a concavidade aqui não tem nada a ver com a geometria do disco: como mostraremos agora, a função dual é côncava para *todo* problema de otimização.

<!--en:0f078303-->
### A Função Dual de Lagrange

<!--en:dc07b7a5-->
Nada no argumento de limitação acima dependeu do problema de corte. Vamos aplicar a mesma construção ao problema restrito geral da :numref:`subsec_mdl-kkt-conditions`,

<!--en:8fc1451c-->
com valor ótimo $p^\star$, definido como o ínfimo de $f$ sobre todos os pontos viáveis (com $p^\star = +\infty$ se não existir ponto viável). Aqui $\mathcal{D}$ é o domínio no qual $f$ e todas as funções de restrição estão definidas; ele é simplesmente $\mathbb{R}^n$, a menos que mantenhamos um conjunto como restrição rígida, como faremos com $[0, 1]$ no exemplo com lacuna de dualidade ao final desta seção. O lagrangiano introduz um multiplicador por restrição,

<!--en:593d2a74-->
com $\lambda_i \ge 0$ para desigualdades e $\nu_j \in \mathbb{R}$ sem restrição de sinal para igualdades. Escrevemos $\boldsymbol{\lambda} \succeq 0$ para indicar $\lambda_i \ge 0$ em cada coordenada $i$.

<!--en:d1c47070-->
Minimizar o lagrangiano sobre $\mathbf{x}$ para multiplicadores fixos transforma nossa construção de cota inferior em uma função de $(\boldsymbol{\lambda}, \boldsymbol{\nu})$. A **função dual de Lagrange** é

<!--en:49672262-->
Em palavras, $q(\boldsymbol{\lambda}, \boldsymbol{\nu})$ pergunta quão baixo $f$ pode chegar uma vez que descartamos as restrições rígidas e as substituímos por penalidades lineares ponderadas por $\boldsymbol{\lambda}$ e $\boldsymbol{\nu}$. Para o problema de corte isso resultou na :eqref:`eq_mdl-opt-ball-dual`. Em geral, o ínfimo não precisa ser atingido e pode até valer $-\infty$. Por exemplo, suponha que minimizemos $x$ sujeito a $-x \le 0$: o lagrangiano $(1 - \lambda)x$ é ilimitado inferiormente a menos que $\lambda = 1$, logo $q(1) = 0$ e $q(\lambda) = -\infty$ para todos os outros $\lambda$. Uma cota de $-\infty$ é trivialmente válida, porém inútil. O conjunto de multiplicadores em que $q(\boldsymbol{\lambda}, \boldsymbol{\nu}) > -\infty$ chama-se *domínio efetivo* de $q$; quando deduzirmos o dual da máquina de vetores de suporte mais adiante, essa restrição implícita de domínio aparecerá como uma restrição explícita de igualdade.

<!--en:1eca180d-->
Duas propriedades fundamentais de $q$ valem sem absolutamente nenhuma hipótese sobre $f$, $g_i$ ou $h_j$ — nem mesmo convexidade ou diferenciabilidade.

<!--en:f61675fa-->
**Proposição (a função dual é côncava).** *Para qualquer problema primal, $q(\boldsymbol{\lambda}, \boldsymbol{\nu})$ na :eqref:`eq_mdl-opt-dual-function` é côncava.*

<!--en:a6b2ddff-->
**Demonstração.** Fixe qualquer $\mathbf{x} \in \mathcal{D}$. Como os multiplicadores entram linearmente em $\mathcal{L}$, a aplicação $(\boldsymbol{\lambda}, \boldsymbol{\nu}) \mapsto \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu})$ é afim. A função dual $q$ é o ínfimo pontual dessa família de funções afins. Seu **hipografo** — o conjunto dos pontos situados sobre ou abaixo de seu gráfico — é portanto a interseção dos semiespaços abaixo dessas funções afins. Como qualquer interseção de conjuntos convexos é convexa, $q$ é côncava. $\blacksquare$

<!--en:b449d6fc-->
A :numref:`fig_mdl-opt-dual-envelope` desenha essa construção para o problema de corte. Cada reta tracejada é o lagrangiano de um $\mathbf{x}$ fixo visto como função de $\lambda$, e $q$ é a curva que permanece abaixo de todas elas. O objetivo do problema de corte por acaso é convexo, mas o argumento jamais usou isso: uma envoltória inferior de retas é côncava quaisquer que sejam as formas de $f$ e $g$.

<!--en:8dd7c903-->
![A função dual do problema de corte como uma envoltória inferior. Cada $\mathbf{x}$ fixo contribui com uma reta $\lambda \mapsto \mathcal{L}(\mathbf{x}, \lambda)$ (tracejada), e $q(\lambda)$ é o menor valor que qualquer uma dessas retas assume em $\lambda$. As retas desenhadas pertencem aos minimizadores $\mathbf{x}(\lambda) = \mathbf{x}_0/(1+\lambda)$ para vários valores de $\lambda$, e cada uma toca $q$ em seu próprio $\lambda$ (pontos). A reta de $\mathbf{x}^\star = \mathbf{x}(4)$ é horizontal porque $g(\mathbf{x}^\star) = 0$; ela toca $q$ no máximo $d^\star = q(4) = p^\star = 8$.](../img/mdl-opt-dual-envelope.svg)

<!--en:4cc68c5a-->
**Proposição (dualidade fraca).** *Se $\mathbf{x}$ é viável e $\boldsymbol{\lambda} \succeq 0$, então $q(\boldsymbol{\lambda}, \boldsymbol{\nu}) \le f(\mathbf{x})$. Consequentemente,*

<!--en:480fe1c0-->
**Demonstração.** Para qualquer $\mathbf{x}$ viável e qualquer $\boldsymbol{\lambda} \succeq 0$, temos $\lambda_i g_i(\mathbf{x}) \le 0$ (pois $\lambda_i \ge 0$ e $g_i(\mathbf{x}) \le 0$) e $\nu_j h_j(\mathbf{x}) = 0$. Portanto,

<!--en:1bcd02d2-->
Tomar o supremo sobre $(\boldsymbol{\lambda}, \boldsymbol{\nu})$ com $\boldsymbol{\lambda} \succeq 0$ à esquerda e o ínfimo sobre $\mathbf{x}$ viável à direita produz a :eqref:`eq_mdl-opt-weak-duality`. $\blacksquare$

<!--en:21660043-->
A dualidade fraca é a desigualdade de duas linhas que transformou cada $q(\lambda)$ no problema de corte em uma cota inferior certificada. Ela também é exatamente o motor por trás da suficiência KKT na :numref:`subsec_mdl-kkt-conditions`, em que avaliar a mesma cadeia nos multiplicadores KKT torna ambas as desigualdades exatas via folga complementar.

<!--en:569722bc-->
Maximizar $q(\boldsymbol{\lambda}, \boldsymbol{\nu})$ sobre $\boldsymbol{\lambda} \succeq 0$ e $\boldsymbol{\nu}$ é chamado de **problema dual**. Como maximiza uma função côncava sobre um conjunto convexo, o problema dual é *sempre* um problema de otimização convexa, mesmo quando o problema primal é fortemente não convexo. Seu valor ótimo $d^\star$ é a cota inferior mais justa que essa construção pode fornecer, e todo par dual-viável $(\boldsymbol{\lambda}, \boldsymbol{\nu})$ fornece uma cota inferior válida. A diferença não negativa $p^\star - d^\star \ge 0$ é a **lacuna de dualidade** (duality gap). Para o problema de corte a lacuna foi nula, ao passo que nosso último exemplo resolvido exibirá uma lacuna estrita. A próxima pergunta natural é quando podemos garantir de antemão que a lacuna se anula.

<!--en:8d7df980-->
## Dualidade Forte

<!--en:3c57ca05-->
No problema de corte, a melhor cota dual coincidiu exatamente com o ótimo primal. Para um problema não convexo, contudo, a cota dual pode ficar estritamente aquém, certificando apenas parte da resposta. Felizmente, dois ingredientes brandos — convexidade e um único ponto estritamente viável — bastam para fechar a lacuna. Uma visão geométrica simples dos valores atingíveis de restrição e objetivo mostra por que ambos são necessários.

<!--en:9ad8f1db-->
### Condição de Slater

<!--en:ca1f9704-->
**Proposição (a condição de Slater implica dualidade forte).** *Suponha que o problema seja convexo ($f$ e toda $g_i$ convexas, toda $h_j$ afim) e satisfaça a condição de Slater (:numref:`subsec_mdl-constraint-qualifications`): existe um ponto viável $\bar{\mathbf{x}}$ no interior relativo de $\mathcal{D}$ tal que $g_i(\bar{\mathbf{x}}) < 0$ para toda restrição de desigualdade $g_i$ que não seja afim. Então $d^\star = p^\star$ e, sempre que $p^\star$ é finito, o ótimo dual é atingido.*

<!--en:82193ac2-->
Essa é a mesma qualificação de restrições introduzida para problemas convexos na :numref:`subsec_mdl-kkt-conditions`: pelo menos um ponto deve situar-se estritamente no interior de todas as restrições curvas de desigualdade. (Veja :citet:`Boyd.Vandenberghe.2004`, seção 5.3.2, para a demonstração completa em múltiplas dimensões.) O problema de corte satisfaz a condição de Slater sem esforço: tanto $f$ quanto $g$ são convexas, e a origem $\mathbf{0}$ satisfaz $g(\mathbf{0}) = -\tfrac12 < 0$. Assim, $q(4) = p^\star$ já estava garantido antes mesmo de calcularmos qualquer derivada.

<!--en:5b53975c-->
Para entender *por que* convexidade e viabilidade estrita fecham a lacuna, considere um problema com uma única restrição de desigualdade $g(\mathbf{x}) \le 0$. Leve cada ponto $\mathbf{x} \in \mathcal{D}$ ao par $(g(\mathbf{x}), f(\mathbf{x}))$ formado por seu valor de restrição e seu valor de objetivo, e reúna todos os pontos situados acima e à direita desses pares:

<!--en:13a2b897-->
Nesse plano $(u, t)$, pontos viáveis correspondem a $u \le 0$, de modo que o ótimo primal $p^\star$ é simplesmente a menor altura $t$ que $\mathcal{A}$ alcança sobre o eixo vertical $u = 0$. Agora fixe $\lambda \ge 0$. Sobre todos os pares $(u, t)$ gerados por um dado $\mathbf{x}$, a função linear $t + \lambda u$ é minimizada em $(g(\mathbf{x}), f(\mathbf{x}))$, logo $q(\lambda) = \inf_{(u, t) \in \mathcal{A}} (t + \lambda u)$. Geometricamente, tomamos uma reta $t + \lambda u = c$ de inclinação $-\lambda$ e a empurramos de baixo para cima até ela apenas apoiar $\mathcal{A}$; seu intercepto no eixo vertical $u = 0$ é $q(\lambda)$. Como todo o conjunto $\mathcal{A}$ permanece sobre ou acima dessa reta de suporte, o intercepto $q(\lambda)$ jamais pode superar $p^\star$. Eis a dualidade fraca tornada visível (:numref:`fig_mdl-opt-primal-dual-gap`).

<!--en:63c7230c-->
![A geometria de retas de suporte da dualidade. Cada $\mathbf{x}$ é levado a $(g(\mathbf{x}),f(\mathbf{x}))$; o conjunto sombreado $\mathcal{A}$ contém esses pares e todos os pontos acima e à direita deles. Avaliar o dual em $\lambda$ empurra uma reta de inclinação $-\lambda$ para cima até apoiar $\mathcal{A}$ por baixo, e seu intercepto em $u=0$ é $q(\lambda)$. (a) O problema de corte: $\mathcal{A}$ é convexo e $\mathbf{0}$ é estritamente viável, de modo que a reta de suporte ótima toca em $(0,p^\star)$ com inclinação $-4$, fornecendo $d^\star=p^\star=8$. (b) Minimizar $-x^2$ em $[0,1]$ sujeito a $x\le\tfrac12$: $\mathcal{A}$ é não convexo, de modo que a reta de suporte mais alta passa estritamente abaixo de $(0,p^\star)$, deixando $d^\star=-\tfrac12<-\tfrac14=p^\star$.](../img/mdl-opt-primal-dual-gap.svg)

<!--en:fd143e5f-->
Com essa geometria estabelecida, a demonstração da dualidade forte para uma única restrição de desigualdade torna-se transparente.

<!--en:84ceb212-->
**Demonstração (uma restrição de desigualdade com $g(\bar{\mathbf{x}}) < 0$, $p^\star$ finito).** Primeiro, $\mathcal{A}$ é convexo. Tome quaisquer dois pontos $(u_1, t_1)$ e $(u_2, t_2)$ em $\mathcal{A}$, provenientes de $\mathbf{x}_1$ e $\mathbf{x}_2$, e qualquer $\theta \in [0, 1]$. Pela convexidade de $g$, o ponto intermediário $\mathbf{x}_\theta = \theta\mathbf{x}_1 + (1 - \theta)\mathbf{x}_2$ satisfaz $g(\mathbf{x}_\theta) \le \theta g(\mathbf{x}_1) + (1 - \theta) g(\mathbf{x}_2) \le \theta u_1 + (1 - \theta) u_2$, e a mesma desigualdade vale para $f$. Logo, a combinação convexa de $(u_1, t_1)$ e $(u_2, t_2)$ pertence a $\mathcal{A}$.

<!--en:1b9651b0-->
Segundo, $(0, p^\star)$ pertence à fronteira de $\mathcal{A}$: é limite de pontos em $\mathcal{A}$, ao passo que $(0, p^\star - \varepsilon) \notin \mathcal{A}$ para todo $\varepsilon > 0$. Todo ponto de fronteira de um conjunto convexo admite uma reta de suporte: existe um vetor não nulo $(\lambda, \gamma) \neq (0, 0)$ tal que $\gamma t + \lambda u \ge \gamma p^\star$ para todo $(u, t) \in \mathcal{A}$ (:citet:`Boyd.Vandenberghe.2004`, seção 2.5.2; este é o mesmo fato geométrico que produz subgradientes na :numref:`sec_mdl-convexity`). Como $\mathcal{A}$ se estende indefinidamente para cima e para a direita, devemos ter $\gamma \ge 0$ e $\lambda \ge 0$.

<!--en:c053643c-->
Seria possível ter $\gamma = 0$? Nesse caso, a reta de suporte seria vertical e $\lambda > 0$, forçando $\lambda u \ge 0$ (e portanto $u \ge 0$) em todo $\mathcal{A}$. Isso contradiz o ponto estritamente viável $\bar{\mathbf{x}}$, que contribui com $u = g(\bar{\mathbf{x}}) < 0$. Portanto, $\gamma > 0$. Dividir por $\gamma$ resulta em $t + (\lambda/\gamma)\,u \ge p^\star$ para todo $(u, t) \in \mathcal{A}$, o que significa $q(\lambda/\gamma) \ge p^\star$. Combinado com a dualidade fraca, $q(\lambda/\gamma) = p^\star$: o ótimo dual é atingido e coincide com $p^\star$. $\blacksquare$

<!--en:50f6400b-->
Note quão claramente as duas hipóteses se separam na demonstração. A convexidade é usada uma vez, para tornar $\mathcal{A}$ convexo de modo que exista uma reta de suporte em $(0, p^\star)$. A condição de Slater é usada uma vez, para impedir que essa reta de suporte seja vertical, o que corresponderia a um multiplicador infinito. No painel (a) da :numref:`fig_mdl-opt-primal-dual-gap`, para o problema de corte, um ponto de norma $\|\mathbf{x}\| = r$ tem objetivo mínimo $\tfrac12(5 - r)^2$ e valor de restrição $u = \tfrac12(r^2 - 1)$, de modo que a fronteira inferior de $\mathcal{A}$ é a curva $t = \tfrac12\bigl(5 - \sqrt{1 + 2u}\bigr)^2$. Sua inclinação em $u = 0$ é $-4$, coincidindo com a reta de suporte ótima de inclinação $-\lambda^\star = -4$. O painel (b) antecipa o exemplo não convexo do final desta seção: ali $\mathcal{A}$ curva-se para o lado errado, fazendo com que toda reta abaixo de $\mathcal{A}$ passe estritamente abaixo de $(0, p^\star)$.

<!--en:fc55be48-->
### Pontos de Sela

<!--en:5d43e006-->
A dualidade forte também pode ser reformulada puramente em termos do lagrangiano, sem sequer mencionar a função dual. Observe que podemos reescrever o problema primal como um problema min–max: para qualquer $\mathbf{x} \in \mathcal{D}$,

<!--en:66d24b5c-->
Se $\mathbf{x}$ viola qualquer restrição, podemos escalar o multiplicador correspondente para levar $\mathcal{L}$ a $+\infty$; se $\mathbf{x}$ é viável, o melhor que os multiplicadores podem fazer é definir $\lambda_i = 0$ em toda restrição com folga, restando $f(\mathbf{x})$. Consequentemente, $p^\star = \inf_{\mathbf{x}} \sup_{\boldsymbol{\lambda} \succeq 0, \boldsymbol{\nu}} \mathcal{L}$, enquanto por definição $d^\star = \sup_{\boldsymbol{\lambda} \succeq 0, \boldsymbol{\nu}} \inf_{\mathbf{x}} \mathcal{L}$. A dualidade fraca é simplesmente a desigualdade universal $\sup \inf \le \inf \sup$, válida para qualquer função de duas variáveis. A dualidade forte afirma que podemos inverter a ordem de minimização e maximização sem alterar o valor. Quando ambos os ótimos são atingidos, essa permutabilidade equivale à existência de um ponto de sela do lagrangiano.

<!--en:165d5173-->
**Proposição (dualidade forte equivale a ponto de sela).** *Suponha que valha a dualidade forte e que ambos os ótimos sejam atingidos, em um ótimo primal $\mathbf{x}^\star$ e em um ótimo dual $(\boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$. Então $(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ é um* **ponto de sela** *do lagrangiano: para todo $\mathbf{x} \in \mathcal{D}$, todo $\boldsymbol{\lambda} \succeq 0$ e todo $\boldsymbol{\nu}$,*

<!--en:37ec584e-->
*Reciprocamente, qualquer ponto de sela de $\mathcal{L}$ sobre $\mathbf{x} \in \mathcal{D}$ e $(\boldsymbol{\lambda} \succeq 0, \boldsymbol{\nu})$ fecha a lacuna de dualidade, com valor de sela $p^\star = d^\star$.*

<!--en:b00567e3-->
**Demonstração.** Pela definição de $q$ e pela dualidade fraca,

<!--en:c316cfea-->
em que a última desigualdade vale porque $\lambda_i^\star \ge 0$ e $g_i(\mathbf{x}^\star) \le 0$ tornam cada termo de penalidade não positivo. A dualidade forte ($d^\star = p^\star$) força cada desigualdade nessa cadeia a ser uma igualdade. A igualdade à esquerda significa que $\mathbf{x}^\star$ minimiza $\mathcal{L}(\cdot, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$, fornecendo a desigualdade da direita na :eqref:`eq_mdl-opt-saddle-point`. A igualdade à direita força $\sum_i \lambda_i^\star g_i(\mathbf{x}^\star) = 0$, que é a folga complementar. Assim, para quaisquer $\boldsymbol{\lambda} \succeq 0$ e $\boldsymbol{\nu}$, $\mathcal{L}(\mathbf{x}^\star, \boldsymbol{\lambda}, \boldsymbol{\nu})
= f(\mathbf{x}^\star) + \sum_i \lambda_i g_i(\mathbf{x}^\star)
\le f(\mathbf{x}^\star)
= \mathcal{L}(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$, fornecendo a desigualdade da esquerda na :eqref:`eq_mdl-opt-saddle-point`.

<!--en:22beb46f-->
Reciprocamente, se $(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ é um ponto de sela, então

<!--en:8b6455d8-->
o que mostra $p^\star \le d^\star$. A dualidade fraca fornece a desigualdade inversa, logo $p^\star = d^\star$. $\blacksquare$

<!--en:6b69060b-->
Em nosso exemplo de corte, o ponto de sela é $(\mathbf{x}^\star, \lambda^\star) = ((0.6, 0.8), 4)$: perturbar $\mathbf{x}$ para longe de $\mathbf{x}^\star$ aumenta $\mathcal{L}(\cdot, 4)$, enquanto variar $\lambda$ mantém $\mathcal{L}(\mathbf{x}^\star, \lambda) = 8$ constante porque $g(\mathbf{x}^\star) = 0$.

<!--en:ec0ee7dc-->
A dualidade forte traz três benefícios práticos:

<!--en:a38b5087-->
- *O dual pode ser mais simples ou menor que o primal.* O dual da máquina de vetores de suporte tem uma variável por ponto de dados com restrições simples de sinal e no máximo uma igualdade; o dual da regressão ridge no Exercício :exref:`ex_mdl-lagrangian-duality-ridge-dual` reduz-se a um sistema linear de tamanho igual ao número de exemplos em vez da dimensão de atributos.

<!--en:ea7c6fd1-->
- *Todo ponto dual fornece um critério de parada.* Para qualquer $\mathbf{x}$ primal-viável e qualquer par dual-viável $(\boldsymbol{\lambda}, \boldsymbol{\nu})$, a diferença $f(\mathbf{x}) - q(\boldsymbol{\lambda}, \boldsymbol{\nu})$ limita superiormente quão distante $f(\mathbf{x})$ pode estar de $p^\star$.

<!--en:a84c9e43-->
- *A solução dual ajuda a recuperar a solução primal.* Pela :eqref:`eq_mdl-opt-saddle-point`, $\mathbf{x}^\star$ está *entre* os minimizadores de $\mathcal{L}(\cdot, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$. Quando esse minimizador é único (por exemplo, quando $f$ é estritamente convexa), ele fornece $\mathbf{x}^\star$ imediatamente, como no problema de corte em que $\mathbf{x}(4) = \mathbf{x}_0 / 5 = \mathbf{x}^\star$. Quando o minimizador não é único, a viabilidade e a folga complementar selecionam $\mathbf{x}^\star$ dentro do conjunto de minimizadores. Em um programa linear, $\mathcal{L}(\cdot, \boldsymbol{\lambda}^\star)$ é constante em $\mathbf{x}$; na SVM com deslocamento não penalizado mais adiante, minimizar o lagrangiano deixa o deslocamento indeterminado, e a folga complementar o fixa.

<!--en:a4c21721-->
A proposição do ponto de sela também estabelece a necessidade das condições KKT, que a :numref:`subsec_mdl-kkt-conditions` demonstrou serem suficientes para problemas convexos. Suponha que um problema convexo com $f$, $g_i$ e $h_j$ diferenciáveis em $\mathcal{D} = \mathbb{R}^n$ satisfaça a condição de Slater e atinja seu ótimo em $\mathbf{x}^\star$. Então vale a dualidade forte com um ótimo dual atingido $(\boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$. Como $\mathbf{x}^\star$ minimiza $\mathcal{L}(\cdot, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ sobre todo o $\mathbb{R}^n$, seu gradiente $\nabla_{\mathbf{x}} \mathcal{L}$ se anula ali e, como acabamos de ver, vale também a folga complementar. Combinadas com a viabilidade primal e dual, essas são precisamente as quatro condições KKT: sob a condição de Slater, elas são necessárias e suficientes.

<!--en:d4685887-->
Por fim, a estrutura min–max aparece até mesmo em problemas de aprendizado profundo sem restrições explícitas. Redes adversariais generativas (:numref:`sec_basic_gan`) e treinamento adversarial são formulados diretamente como jogos $\min_{\boldsymbol{\theta}} \max_{\boldsymbol{\phi}}$ :cite:`Goodfellow.Pouget-Abadie.Mirza.ea.2014,Madry.Makelov.Schmidt.ea.2018`. Sem um ponto de sela, uma lacuna pode separar seus valores $\min\max$ e $\max\min$. Mesmo quando existe um ponto de sela, dar passos simultâneos de descida de gradiente na variável minimizadora e de subida na variável maximizadora pode deixar de convergir: para o objetivo bilinear simples $xy$, cujo ponto de sela é a origem, a descida–subida simultânea espirala para fora para todo tamanho de passo positivo (Exercício :exref:`ex_mdl-lagrangian-duality-descent-ascent`).

<!--en:d3317854-->
## Multiplicadores como Preços

<!--en:235d3159-->
Quanto vale uma restrição? No problema de corte, se ampliarmos ligeiramente o disco unitário, quanto mais perto de $\mathbf{x}_0$ podemos chegar? O multiplicador ótimo de Lagrange responde a essa pergunta diretamente. Melhor ainda, o mesmo argumento de sensibilidade revela que, para uma perda convexa, o decaimento de pesos e uma restrição de norma sobre os pesos percorrem exatamente a mesma família de soluções.

<!--en:1ef82dda-->
### Preços-Sombra

<!--en:97163e32-->
Para medir o valor de cada restrição, perturbe seu lado direito e acompanhe como o objetivo ótimo muda. Para vetores de perturbação $\mathbf{u} \in \mathbb{R}^m$ e $\mathbf{v} \in \mathbb{R}^p$, defina o valor ótimo perturbado

<!--en:bf4ceac2-->
Em $(\mathbf{0}, \mathbf{0})$ recuperamos o ótimo original $p^\star(\mathbf{0}, \mathbf{0})$, enquanto tomar $u_i > 0$ relaxa a $i$-ésima restrição de desigualdade. Já vimos essa função geometricamente: para uma única restrição de desigualdade, $p^\star(u)$ é a menor altura $t$ que o conjunto $\mathcal{A}$ na :numref:`fig_mdl-opt-primal-dual-gap` atinge na coordenada horizontal $u$. A fronteira inferior de $\mathcal{A}$ é o gráfico de $p^\star(u)$, e a reta de suporte de inclinação $-\lambda^\star$ permanece em toda parte abaixo dele. A próxima proposição estende essa desigualdade geométrica a qualquer número de restrições.

<!--en:c38c6829-->
**Proposição (multiplicadores são preços-sombra).** *Suponha que valha a dualidade forte com ótimo dual $(\boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$. Então, para todos $\mathbf{u}$ e $\mathbf{v}$,*

<!--en:84e66b9f-->
*e, se $p^\star$ é diferenciável em $(\mathbf{0}, \mathbf{0})$, então $\nabla_{\mathbf{u}} p^\star = -\boldsymbol{\lambda}^\star$ e $\nabla_{\mathbf{v}} p^\star = -\boldsymbol{\nu}^\star$ nesse ponto.*

<!--en:278a6978-->
**Demonstração.** Seja $\mathbf{x}$ qualquer ponto viável para o problema perturbado, de modo que $g_i(\mathbf{x}) \le u_i$ e $h_j(\mathbf{x}) = v_j$. Usando a dualidade forte, a definição de $q$ como ínfimo, $\lambda_i^\star \ge 0$ e as restrições perturbadas, obtemos

<!--en:c4a5b3e5-->
Tomar o ínfimo sobre todo $\mathbf{x}$ viável para o problema perturbado fornece a :eqref:`eq_mdl-opt-shadow-price`. Se $p^\star$ é diferenciável na origem, a função não negativa $p^\star(\mathbf{u}, \mathbf{v}) - p^\star(\mathbf{0}, \mathbf{0}) + \boldsymbol{\lambda}^{\star\top}\mathbf{u} + \boldsymbol{\nu}^{\star\top}\mathbf{v}$ atinge seu mínimo global $0$ em $(\mathbf{0}, \mathbf{0})$, logo seu gradiente deve se anular ali. $\blacksquare$

<!--en:1ef9ea18-->
O multiplicador ótimo $\lambda_i^\star$ é chamado de **preço-sombra** (shadow price) da restrição $i$: ele mede a taxa à qual o valor ótimo melhora conforme a restrição é relaxada. Note que a :eqref:`eq_mdl-opt-shadow-price` é global, valendo para perturbações de *qualquer* tamanho. Relaxar a restrição $i$ por $u_i > 0$ pode reduzir o valor ótimo em no máximo $\lambda_i^\star u_i$, enquanto apertá-la pela mesma quantia eleva o valor ótimo em no mínimo $\lambda_i^\star u_i$; em primeira ordem, quando $p^\star$ é diferenciável, a variação é $-\lambda_i^\star u_i$. Uma restrição com folga tem $\lambda_i^\star = 0$ por folga complementar, em acordo com a intuição: afrouxar uma restrição que não está ativa não pode melhorar o ótimo.

<!--en:92c79868-->
Vamos verificar isso no problema de corte. Relaxar $g(\mathbf{x}) \le 0$ para $g(\mathbf{x}) \le u$ expande o disco até o raio $r = \sqrt{1 + 2u}$, fornecendo $p^\star(u) = \tfrac12\bigl(5 - \sqrt{1 + 2u}\bigr)^2$ — a fronteira inferior de $\mathcal{A}$ que calculamos anteriormente — cuja derivada em $u = 0$ é de fato $-4 = -\lambda^\star$. Se relaxarmos a restrição por $u = \tfrac12$ (um disco de raio $\sqrt2$), o novo ótimo será $p^\star(\tfrac12) = \tfrac12(5 - \sqrt2)^2 \approx 6.43$, confortavelmente acima da cota inferior global $8 - 4 \cdot \tfrac12 = 6$ garantida pela :eqref:`eq_mdl-opt-shadow-price`.

<!--en:b2f67a97-->
Vale manter uma sutileza em mente: um multiplicador depende de como a restrição é escalada. Aqui $\lambda^\star = 4$ precifica $u$, que é *metade* do quadrado do raio, e não o próprio raio $r$. Por unidade de raio, a regra da cadeia fornece $\mathrm{d}p^\star / \mathrm{d}r = -(5 - r)$, que equivale a $r$ vezes a derivada em relação a $u$ e coincide com $-\lambda^\star$ apenas porque $r = 1$. Reescalar uma restrição reescala seu multiplicador na mesma proporção: escrever $\|\mathbf{x}\|^2 - 1 \le 0$ sem o fator $\tfrac12$ reduziria o multiplicador pela metade, para $2$.

<!--en:3a522141-->
O problema do ponto mais próximo da :numref:`subsec_mdl-closest-point` ilustra o caso de igualdade. Ali, o mínimo de $\tfrac12\|\mathbf{x}\|^2$ sobre o hiperplano $\mathbf{a}^\top\mathbf{x} = b$ é $p^\star(b) = b^2 / (2\|\mathbf{a}\|^2)$, e $\partial p^\star / \partial b = -\nu^\star$ é simplesmente a :eqref:`eq_mdl-opt-shadow-price` aplicada à perturbação $h(\mathbf{x}) = \mathbf{a}^\top\mathbf{x} - b = v$, que desloca o hiperplano para $b + v$. Isso explica o aumento de $0.02 = 0.2 \cdot 0.1$ observado numericamente naquela seção.

<!--en:cb335928-->
### Decaimento de Pesos e Restrições de Norma

<!--en:7c9c65b7-->
Em aprendizado profundo, controlamos regularmente a complexidade do modelo adicionando decaimento de pesos (:numref:`sec_weight_decay`) a uma perda de treinamento $\ell(\mathbf{w})$ ou impondo uma restrição rígida de norma sobre os pesos. Usando a convenção do livro, esses dois problemas são

<!--en:4688b0a2-->
Em um ponto estacionário do problema penalizado, $\nabla\ell(\mathbf{w}) + \lambda\mathbf{w} = \mathbf{0}$. Para o problema restrito, introduzir um multiplicador $\lambda \ge 0$ para $g(\mathbf{w}) = \tfrac12\|\mathbf{w}\|^2 - \tfrac12 r^2$ produz a condição de estacionariedade KKT $\nabla\ell(\mathbf{w}) + \lambda\mathbf{w} = \mathbf{0}$: exatamente a mesma equação, com o coeficiente de decaimento de pesos desempenhando o papel do multiplicador de Lagrange.

<!--en:450b5476-->
Quando a perda $\ell$ é *convexa*, essa equivalência funciona nos dois sentidos. Indo da penalidade para a restrição, seja $\mathbf{w}_\lambda$ um minimizador do objetivo penalizado e escolha o orçamento de norma $r = \|\mathbf{w}_\lambda\|$. Então $\mathbf{w}_\lambda$ é viável, a restrição está ativa (satisfazendo a folga complementar) e a estacionariedade KKT vale automaticamente. Como as condições KKT são suficientes para problemas convexos (:numref:`subsec_mdl-kkt-conditions`), $\mathbf{w}_\lambda$ resolve o problema restrito.

<!--en:bce1c70c-->
Indo da restrição para a penalidade, tome qualquer orçamento $r > 0$. A origem $\mathbf{w} = \mathbf{0}$ é estritamente viável, logo vale a condição de Slater. Se o mínimo restrito é atingido em $\mathbf{w}^\star$, a necessidade KKT fornece um multiplicador $\lambda^\star(r) \ge 0$, e $\mathbf{w}^\star$ minimiza o objetivo penalizado convexo $\ell(\mathbf{w}) + \tfrac{\lambda^\star}{2}\|\mathbf{w}\|^2$. Sempre que $\lambda^\star > 0$, o termo quadrático torna esse objetivo estritamente convexo, de modo que $\mathbf{w}^\star$ é seu único minimizador; quando há folga no orçamento, $\lambda^\star = 0$ e o problema penalizado reduz-se à minimização sem regularização. Pela proposição do preço-sombra, $\lambda^\star(r) = -\partial p^\star / \partial(\tfrac12 r^2)$: o coeficiente de decaimento de pesos é a redução marginal na perda de treinamento por unidade de metade da norma ao quadrado.

<!--en:325d14fc-->
De fato, nenhum dos dois sentidos depende especificamente da norma $\ell_2$. Substitua $\tfrac12\|\mathbf{w}\|^2$ por qualquer penalidade convexa $\Omega(\mathbf{w})$, como a norma $\ell_1$ $\|\mathbf{w}\|_1$ usada no Lasso (:numref:`subsec_mdl-proximal-operators`). Qualquer minimizador $\mathbf{w}_\lambda$ de $\ell + \lambda\Omega$ resolve o problema restrito com orçamento $\Omega(\mathbf{w}) \le \Omega(\mathbf{w}_\lambda)$, pois todo $\mathbf{w}$ dentro desse orçamento satisfaz $\ell(\mathbf{w}) \ge \ell(\mathbf{w}_\lambda) + \lambda\,(\Omega(\mathbf{w}_\lambda) - \Omega(\mathbf{w})) \ge \ell(\mathbf{w}_\lambda)$. Reciprocamente, para $\ell$ convexa e qualquer orçamento estritamente acima de $\inf \Omega$, vale a condição de Slater, e a proposição do ponto de sela garante que qualquer minimizador restrito também minimiza $\ell + \lambda^\star\Omega$.

<!--en:b0e393c0-->
A convexidade de $\ell$, contudo, é essencial para a equivalência completa. Para uma perda não convexa, um ponto estacionário penalizado ainda é um ponto KKT do problema restrito correspondente, mas os conjuntos de soluções globais podem diferir, e certos orçamentos de norma podem ser inatingíveis por *qualquer* peso de penalidade $\lambda$ (Exercício :exref:`ex_mdl-lagrangian-duality-penalty-nonconvex`).

<!--en:96d1aa2c-->
Vale registrar uma terceira interpretação do mesmo termo quadrático. Para uma perda quadrática com variância de ruído $\sigma^2$ e uma distribuição a priori gaussiana isotrópica $\mathcal{N}(\mathbf{0}, \tau^2\mathbf{I})$ sobre os pesos, a penalidade $\tfrac\lambda2\|\mathbf{w}\|^2$ com $\lambda = \sigma^2/\tau^2$ é o negativo do logaritmo da distribuição a priori a menos de uma constante e de um fator de escala global (:numref:`sec_mdl-maximum_likelihood`). Assim, um único número $\lambda$ pode ser lido de três maneiras: como coeficiente de decaimento de pesos, como multiplicador de Lagrange para um orçamento de norma e como razão entre a variância do ruído e a variância a priori.

<!--en:16d30b1e-->
Vamos verificar essa equivalência numericamente. Para a perda convexa de mínimos quadrados $\ell(\mathbf{w}) = \tfrac12\|\mathbf{A}\mathbf{w} - \mathbf{b}\|^2$ em dados aleatórios, resolvemos o problema penalizado em forma fechada via $(\mathbf{A}^\top\mathbf{A} + \lambda\mathbf{I})\mathbf{w} = \mathbf{A}^\top\mathbf{b}$, definimos $r = \|\mathbf{w}_\lambda\|$ e em seguida resolvemos o problema restrito usando descida de gradiente projetada com tamanho de passo $1/\lambda_{\max}(\mathbf{A}^\top\mathbf{A})$, projetando na bola de raio $r$ por corte. O resolvedor restrito recupera os mesmos pesos, e o multiplicador calculado pela estacionariedade — tomando o produto interno de $\nabla\ell(\mathbf{w}) + \lambda\mathbf{w} = \mathbf{0}$ com $\mathbf{w}$ para obter $\lambda = -\mathbf{w}^\top\nabla\ell(\mathbf{w}) / r^2$ — coincide com $\lambda$?

<!--en:ba5f24c4-->
Em cada linha, a solução restrita concorda com a penalizada até a precisão de máquina, e o multiplicador recuperado pela estacionariedade coincide com $\lambda$ nas seis casas decimais impressas (os orçamentos exatos $r$ variam conforme o sorteio aleatório). Penalidade e restrição são simplesmente duas parametrizações do mesmo caminho de soluções, com o multiplicador de Lagrange fazendo a tradução entre elas.

<!--en:1a6399a9-->
## A Conjugada Convexa

<!--en:483b3ac5-->
Avaliar a função dual $q$ normalmente exige resolver uma nova minimização irrestrita para cada escolha de multiplicadores. Quando as restrições são lineares, porém, podemos pôr em evidência o trabalho compartilhado e realizar essa minimização de uma vez por todas. Para restrições $\mathbf{A}\mathbf{x} \preceq \mathbf{b}$, o lagrangiano é $f(\mathbf{x}) + \boldsymbol{\lambda}^\top(\mathbf{A}\mathbf{x} - \mathbf{b})$, de modo que

<!--en:a119b51f-->
Observe que o ínfimo depende de $f$ e do único vetor $\mathbf{A}^\top\boldsymbol{\lambda}$, e não de $\mathbf{A}$ ou $\mathbf{b}$ separadamente. Se calcularmos, uma única vez para cada função objetivo usual $f$, o valor de $\inf_{\mathbf{x}} [f(\mathbf{x}) - \mathbf{y}^\top\mathbf{x}]$ como função de $\mathbf{y}$, então o dual de *qualquer* problema com restrições lineares e objetivo $f$ pode ser lido diretamente em uma tabela de consulta. Essa tabela de consulta é a conjugada convexa.

<!--en:9e0ca218-->
### Retas de Suporte

<!--en:7ffc00d6-->
Comece em uma dimensão com $f(x) = \tfrac12 x^2$ e escolha uma inclinação $y = 2$. Quais retas $t = 2x + c$ de inclinação $2$ permanecem em toda parte sobre ou abaixo da parábola? Precisamos de $2x + c \le \tfrac12 x^2$ para todo $x$, isto é, $c \le \min_x (\tfrac12 x^2 - 2x) = -2$, atingido em $x = 2$. A mais alta dessas retas, $t = 2x - 2$, tangencia a parábola em $(2, 2)$, onde $f'(2) = 2$. Abaixar uma reta de inclinação $2$ até tocar o gráfico posiciona seu intercepto vertical em $-2$, e o número $\max_x (2x - \tfrac12 x^2) = 2$ é o oposto desse intercepto, como mostra a :numref:`fig_mdl-opt-conjugate-intercept`(a).

<!--en:f906f08d-->
![A conjugada convexa como uma reta de suporte. (a) Para $f(x)=\tfrac12x^2$ e inclinação $2$, abaixar a reta tracejada de inclinação $2$ até tocar o gráfico atinge $x=2$ com intercepto $-2$, fornecendo $f^*(2)=2$. (b) Para $f(x)=|x|$, uma reta de inclinação $\tfrac12$ apoia o gráfico na origem com intercepto $0$, enquanto uma reta de inclinação $2$ sobe mais rápido que $|x|$ para qualquer intercepto, fornecendo $f^*(\tfrac12)=0$ e $f^*(2)=+\infty$. Assim, a conjugada é finita precisamente para as inclinações que admitem uma reta de suporte abaixo do gráfico.](../img/mdl-opt-conjugate-intercept.svg)

<!--en:4d2a6fe7-->
A **conjugada convexa** (também conhecida como transformada de Fenchel–Legendre) de uma função $f : \mathbb{R}^n \to \mathbb{R} \cup \{+\infty\}$ registra esse intercepto com sinal trocado para cada vetor de inclinação $\mathbf{y}$ (usamos asterisco $*$ para conjugadas e estrela $\star$ para ótimos):

<!--en:ff5caa31-->
Em termos geométricos, $f^*(\mathbf{y})$ é o oposto do intercepto vertical da mais alta função afim de inclinação $\mathbf{y}$ que permanece em toda parte abaixo do gráfico de $f$. Em vez de descrever $f$ por seus valores pontuais, a conjugada descreve $f$ por sua família de retas de suporte. Para $f(x) = \tfrac12 x^2$ e qualquer inclinação $y$, o supremo é atingido em $x = y$, fornecendo $f^*(y) = \tfrac12 y^2$: a quadrática é igual à sua própria conjugada.

<!--en:a533e28a-->
Permitir que $f$ assuma o valor $+\infty$ é uma maneira conveniente de codificar um domínio restrito: pontos em que $f(\mathbf{x}) = +\infty$ nunca contribuem para o supremo, e a convexidade de uma função estendida desse tipo significa simplesmente a convexidade de seu epígrafo.

<!--en:2b703676-->
O próprio supremo também pode ser $+\infty$. Tome $f(x) = |x|$ e inclinação $y = 2$. Para $x > 0$, $2x - |x| = x$ cresce sem limite: nenhuma reta de inclinação $2$ pode permanecer abaixo do gráfico em forma de V, por mais baixo que seja seu intercepto. Por outro lado, sempre que $|y| \le 1$, temos $yx - |x| \le 0$ com igualdade em $x = 0$, de modo que a reta de inclinação $y$ passando pela origem apoia o gráfico. Portanto, $f^*(y) = 0$ para $|y| \le 1$ e $f^*(y) = +\infty$ caso contrário (veja a :numref:`fig_mdl-opt-conjugate-intercept`(b)). Em outras palavras, a conjugada do valor absoluto é a *função indicadora* do intervalo $[-1, 1]$ — a função igual a $0$ dentro do conjunto e $+\infty$ fora dele.

<!--en:a5ea470b-->
Duas propriedades imediatas decorrem diretamente da :eqref:`eq_mdl-opt-conjugate`. Primeiro, $f^*$ é *sempre* convexa, independentemente de $f$ ser convexa ou não. Para cada $\mathbf{x}$ fixo, a expressão $\mathbf{y}^\top\mathbf{x} - f(\mathbf{x})$ é afim em $\mathbf{y}$, e o supremo pontual de funções afins é convexo porque seu epígrafo é a interseção dos semiespaços acima delas (a imagem espelhada exata do argumento que tornou $q$ côncava).

<!--en:f61859de-->
Segundo, como $f^*(\mathbf{y})$ é o supremo sobre todo $\mathbf{x}$, temos $f^*(\mathbf{y}) \ge \mathbf{y}^\top\mathbf{x} - f(\mathbf{x})$ para todos $\mathbf{x}$ e $\mathbf{y}$. Rearranjando os termos, obtemos a **desigualdade de Fenchel–Young**,

<!--en:42eae714-->
Vale a igualdade se e somente se $\mathbf{x}$ atinge o supremo na :eqref:`eq_mdl-opt-conjugate`. Quando $f$ é convexa e diferenciável, isso ocorre precisamente quando $\mathbf{y} = \nabla f(\mathbf{x})$, já que $\mathbf{x} \mapsto \mathbf{y}^\top\mathbf{x} - f(\mathbf{x})$ é então côncava e maximizada quando seu gradiente se anula. A convexidade importa aqui: o poço duplo não convexo $\phi_0(x) = (x^2 - 1)^2$ tem $\phi_0'(0) = 0$, mas $\phi_0^*(0) = -\min \phi_0 = 0$ e $\phi_0(0) + \phi_0^*(0) = 1 > 0$, pois $x = 0$ é um máximo local em vez de um ponto onde uma reta horizontal apoia o gráfico por baixo. Para o par autoconjugado $\tfrac12\|\mathbf{x}\|^2$, Fenchel–Young reduz-se à desigualdade familiar $\mathbf{y}^\top\mathbf{x} \le \tfrac12\|\mathbf{x}\|^2 + \tfrac12\|\mathbf{y}\|^2$.

<!--en:acbc5454-->
Passar para a conjugada faz perder alguma informação? Para qualquer função convexa $f$ que seja *própria* (nunca igual a $-\infty$ nem identicamente $+\infty$) e *fechada* (seu epígrafo é um conjunto fechado), suas retas de suporte determinam o gráfico por completo, e tomar a conjugada uma segunda vez recupera $f$: $f^{**} = f$ :cite:`Rockafellar.1970`. Quando $f$ é não convexa (e limitada inferiormente por ao menos uma função afim), $f^{**}$ é a função convexa fechada mais justa situada abaixo de $f$ — sua envoltória convexa (Exercício :exref:`ex_mdl-convexity-conjugate-pairs`d).

<!--en:95b3ffb0-->
Eis os quatro pares conjugados que usamos nesta seção e em seus exercícios:

<!--en:b2bb5740-->
- $\tfrac12\|\mathbf{x}\|^2$ e $\tfrac12\|\mathbf{y}\|^2$, o par autoconjugado;

<!--en:81105514-->
- $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ e $\tfrac12\mathbf{y}^\top\mathbf{A}^{-1}\mathbf{y}$ para $\mathbf{A} \succ 0$ (atingido em $\mathbf{x} = \mathbf{A}^{-1}\mathbf{y}$);

<!--en:157c6b6b-->
- $e^x$ e $y \log y - y$ para $y > 0$, assumindo o valor $0$ em $y = 0$ e $+\infty$ para $y < 0$ (atingido em $x = \log y$, de modo que, por exemplo, $f^*(1) = -1$ e $f^*(e) = 0$);

<!--en:9df6acd0-->
- $\lambda\|\mathbf{x}\|_1$ e a indicadora da caixa $\{\mathbf{y} : \|\mathbf{y}\|_\infty \le \lambda\}$, a versão vetorial do valor absoluto acima.

<!--en:59df5aa5-->
### Duais de Problemas com Restrições Lineares

<!--en:5a8221ce-->
Voltemos agora ao problema com restrições lineares que motivou a conjugada: minimizar $f(\mathbf{x})$ sujeito a $\mathbf{A}\mathbf{x} \preceq \mathbf{b}$. Colocar um sinal negativo para fora do ínfimo o converte diretamente no supremo que define $f^*$:

<!--en:4184aaa8-->
Para restrições de igualdade $\mathbf{A}\mathbf{x} = \mathbf{b}$, exatamente as mesmas três linhas fornecem $q(\boldsymbol{\nu}) = -f^*(-\mathbf{A}^\top\boldsymbol{\nu}) - \mathbf{b}^\top\boldsymbol{\nu}$, com $\boldsymbol{\nu}$ sem restrição de sinal. Note que isso oferece uma segunda explicação para o fato de $q$ ser côncava: $f^*$ é convexa, seu argumento é linear em $\boldsymbol{\lambda}$ e o sinal negativo inverte convexidade em concavidade.

<!--en:b2742340-->
Vamos testar a :eqref:`eq_mdl-opt-dual-conjugate` no menor exemplo possível: encontrar o ponto mais próximo da origem em um semiplano, $\min_{\mathbf{x}} \tfrac12\|\mathbf{x}\|^2$ sujeito a $\mathbf{a}^\top\mathbf{x} \le b$, com $\mathbf{a} = (1, 2)$ e $b = -1$. Como a origem viola a restrição ($\mathbf{a}^\top\mathbf{0} = 0 > -1$), a restrição deve estar ativa no ótimo. Substituir $f^*(\mathbf{y}) = \tfrac12\|\mathbf{y}\|^2$ e $\|\mathbf{a}\|^2 = 5$ na :eqref:`eq_mdl-opt-dual-conjugate` fornece a função dual em um único passo:

<!--en:53adc8f5-->
Definir $q'(\lambda) = 1 - 5\lambda = 0$ produz $\lambda^\star = \tfrac15$ e $d^\star = \tfrac15 - \tfrac1{10} = \tfrac1{10}$. O minimizador do lagrangiano em $\lambda^\star$ é o ponto que atinge o supremo da conjugada, $\mathbf{x} = -\lambda^\star\mathbf{a} = (-0.2, -0.4)$. Verificando diretamente, $\mathbf{a}^\top\mathbf{x} = -1 = b$ e $f(\mathbf{x}) = \tfrac12(0.04 + 0.16) = \tfrac1{10} = d^\star$, de modo que a dualidade fraca certifica que $\mathbf{x}$ é ótimo. Isso coincide com a fórmula de projeção $(b / \|\mathbf{a}\|^2)\,\mathbf{a}$ da :numref:`subsec_mdl-closest-point`, obtida aqui para um hiperplano diferente — e, enquanto o primal tinha duas variáveis, o dual tinha uma só e saiu em uma única linha.

<!--en:28adf05c-->
### Log-Sum-Exp e Entropia

<!--en:f28e32a3-->
Por todo o aprendizado profundo, o softmax converte pontuações brutas em probabilidades exponenciando e normalizando. Por que exponenciais, em vez de alguma outra função positiva? A conjugada da função log-sum-exp, $\mathrm{lse}(\mathbf{x}) = \log \sum_i e^{x_i}$, oferece uma resposta limpa. Sejam $\Delta = \{\mathbf{p} : \mathbf{p} \succeq 0,\ \mathbf{1}^\top\mathbf{p} = 1\}$ o simplex de probabilidades e $H(\mathbf{p}) = -\sum_i p_i \log p_i$ a entropia de Shannon.

<!--en:9985e750-->
Para calcular $\mathrm{lse}^*(\mathbf{p}) = \sup_{\mathbf{x}} \bigl(\mathbf{p}^\top\mathbf{x} - \mathrm{lse}(\mathbf{x})\bigr)$, verifique primeiro quando o supremo pode ser finito. Se qualquer coordenada $p_i$ for negativa, fazer $x_i \to -\infty$ leva $\mathbf{p}^\top\mathbf{x}$ a $+\infty$ enquanto $\mathrm{lse}(\mathbf{x})$ permanece limitada, de modo que o supremo vale $+\infty$. Se $\mathbf{1}^\top\mathbf{p} \neq 1$, deslocar todas as coordenadas por uma constante $\mathbf{x} = c\mathbf{1}$ resulta em $c(\mathbf{1}^\top\mathbf{p} - 1) - \log n$ (já que $\mathrm{lse}(c\mathbf{1}) = c + \log n$), que novamente explode quando $c \to \pm\infty$. Logo, $\mathrm{lse}^*(\mathbf{p})$ é finita apenas sobre o simplex de probabilidades $\Delta$.

<!--en:4eea0f23-->
Para $\mathbf{p}$ no interior de $\Delta$ (todos os $p_i > 0$), igualar a zero o gradiente em relação a $\mathbf{x}$ fornece $\mathrm{softmax}(\mathbf{x}) = \mathbf{p}$, resolvido por $\mathbf{x} = \log\mathbf{p}$ (a menos de uma constante aditiva), produzindo o valor $\sum_i p_i \log p_i$. Se $\mathbf{p}$ está na fronteira de $\Delta$ com algum $p_i = 0$, não existe maximizador finito porque as saídas do softmax são sempre estritamente positivas; ainda assim, fazer essas coordenadas tenderem a $x_i \to -\infty$ aproxima o mesmo valor, de modo que a fórmula se estende continuamente a todo $\Delta$ sob a convenção padrão $0 \log 0 = 0$. Como $\mathrm{lse}$ é convexa e finita em toda parte, $\mathrm{lse}^{**} = \mathrm{lse}$, resultando no par conjugado

<!--en:5a8c8d02-->
Leia a segunda linha da :eqref:`eq_mdl-opt-lse-entropy` em palavras: log-sum-exp é o máximo entre uma pontuação esperada $\mathbf{p}^\top\mathbf{x}$ somada a um bônus de entropia $H(\mathbf{p})$ sobre todas as distribuições em $n$ resultados. Qual distribuição atinge esse máximo? Pela condição de igualdade de Fenchel–Young, trata-se de $\mathbf{p} = \nabla\mathrm{lse}(\mathbf{x})$, cujo $i$-ésimo elemento é $\partial\,\mathrm{lse}/\partial x_i = e^{x_i} / \sum_j e^{x_j}$ — precisamente o softmax (cuja hessiana calculamos na :numref:`sec_mdl-convexity`). Dito de outra forma, entre todas as distribuições que atingem a mesma pontuação esperada $\mathbf{p}^\top\mathbf{x}$, o softmax é aquele de maior entropia, concordando com a dedução por máxima entropia na :numref:`subsec_mdl-max-entropy-derivation` (e o Exercício :exref:`ex_mdl-lagrangian-duality-max-entropy` deduz o softmax pelo lado dessa restrição). Sem o termo de entropia, maximizar $\mathbf{p}^\top\mathbf{x}$ sobre $\Delta$ concentra toda a massa em $\arg\max_i x_i$; adicionar entropia suaviza essa seleção rígida em uma distribuição de probabilidade suave. Exatamente a mesma construção por conjugação, aplicada ao gerador convexo de uma $f$-divergência, produz as cotas variacionais usadas para treinar $f$-GANs (:numref:`sec_mdl-f-gan-dual`).

<!--en:20a08b01-->
## Exemplos Resolvidos

<!--en:320f6403-->
Trabalhamos agora três exemplos que destacam o que a dualidade revela na prática. Na máquina de vetores de suporte, a folga complementar concentra a solução em um punhado de pontos de dados, enquanto o dual expõe os dados apenas por meio de produtos internos. No enchimento de água, o multiplicador de Lagrange carrega unidades tangíveis de engenharia — taxa de comunicação por unidade de potência. Por fim, um problema unidimensional não convexo demonstra a lacuna de dualidade estrita que a convexidade impede.

<!--en:f15cda19-->
### O Dual da Máquina de Vetores de Suporte

<!--en:c216616e-->
Dados pontos de treinamento linearmente separáveis $(\mathbf{x}_i, y_i)$ com rótulos $y_i \in \{\pm 1\}$, a máquina de vetores de suporte :cite:`Boser.Guyon.Vapnik.1992` busca o hiperplano separador $\mathbf{w}^\top\mathbf{x} + b = 0$ com a maior margem possível. Seu problema primal é

<!--en:d5ee7aa7-->
Como a distância de um ponto $\mathbf{x}$ ao hiperplano é $|\mathbf{w}^\top\mathbf{x} + b| / \|\mathbf{w}\|$ (:numref:`sec_mdl-geometry-linear-algebraic-ops`), os dois hiperplanos de margem $\mathbf{w}^\top\mathbf{x} + b = \pm 1$ ficam à distância $1/\|\mathbf{w}\|$ de cada lado da fronteira de decisão, ou separados por $2/\|\mathbf{w}\|$. Minimizar $\tfrac12\|\mathbf{w}\|^2$ maximiza, portanto, a margem. Trata-se de um programa quadrático convexo com uma desigualdade afim por ponto de treinamento. Como as restrições são afins, a condição de Slater requer apenas um ponto viável — obtido reescalando qualquer par separador $(\mathbf{w}, b)$ até que todo ponto tenha margem de pelo menos $1$. A dualidade forte está, assim, garantida.

<!--en:e4ee6636-->
Introduza um multiplicador não negativo $\alpha_i \ge 0$ para cada restrição e forme o lagrangiano,

<!--en:df442b4c-->
Para calcular a função dual $q(\boldsymbol{\alpha}) = \inf_{\mathbf{w}, b} \mathcal{L}$, observe primeiro que $\mathcal{L}$ é afim no deslocamento não penalizado $b$, com coeficiente $-\sum_i \alpha_i y_i$. A menos que esse coeficiente se anule, fazer $b \to \pm\infty$ leva $\mathcal{L}$ a $-\infty$, logo $q(\boldsymbol{\alpha}) = -\infty$ sempre que $\sum_i \alpha_i y_i \neq 0$. Aqui vemos o domínio efetivo da :eqref:`eq_mdl-opt-dual-function` em ação: a condição de finitude $\sum_i \alpha_i y_i = 0$ torna-se uma restrição explícita de igualdade no dual. Nesse domínio o termo em $b$ desaparece, restando uma quadrática estritamente convexa em $\mathbf{w}$ cujo único mínimo ocorre quando $\nabla_{\mathbf{w}} \mathcal{L} = \mathbf{0}$:

<!--en:1afe8d33-->
Assim, o vetor de pesos ótimo é uma combinação linear das entradas de treinamento, ponderadas por seus multiplicadores. Substituir essa expressão de volta em $\mathcal{L}$ fornece o **dual da SVM**:

<!--en:8653be82-->
Duas consequências marcantes decorrem antes mesmo de escolhermos um resolvedor. Primeiro, a folga complementar, $\alpha_i (1 - y_i(\mathbf{w}^\top\mathbf{x}_i + b)) = 0$, nos diz que qualquer ponto com $\alpha_i > 0$ deve satisfazer $y_i(\mathbf{w}^\top\mathbf{x}_i + b) = 1$, situando-se exatamente sobre um dos hiperplanos de margem. Esses pontos são os **vetores de suporte**. Na :numref:`fig_mdl-opt-svm-margin`, eles só podem estar entre os quatro pontos circulados. Suas restrições estão ativas e suas normais equilibram $\nabla f$, como na :numref:`fig_mdl-opt-kkt-active-set`, enquanto todo ponto com $\alpha_i = 0$ desaparece completamente de $\mathbf{w}$. Segundo, as entradas de treinamento entram na :eqref:`eq_mdl-opt-svm-dual` exclusivamente por meio de produtos internos $\mathbf{x}_i^\top\mathbf{x}_j$. Substituir esses produtos internos por uma função de kernel $k(\mathbf{x}_i, \mathbf{x}_j)$ produz imediatamente um classificador não linear — uma estrutura que a formulação primal esconde.

<!--en:191df6e3-->
![Separação de margem máxima dos oito pontos usados pela célula de código abaixo. A reta contínua é a fronteira de decisão $\mathbf{w}^{\star\top}\mathbf{x} + b^\star = 0$ com $\mathbf{w}^\star = (\tfrac47, \tfrac47)$ e $b^\star = -\tfrac37$. As retas tracejadas são os hiperplanos de margem $\mathbf{w}^{\star\top}\mathbf{x} + b^\star = \pm 1$, separados por uma distância $2/\|\mathbf{w}^\star\|$. Apenas os quatro pontos circulados, que estão sobre um hiperplano de margem, podem ter $\alpha_i > 0$.](../img/mdl-opt-svm-margin.svg)

<!--en:8796a539-->
Note que a restrição de igualdade $\sum_i \alpha_i y_i = 0$ surgiu unicamente porque o deslocamento não penalizado $b$ deixou o lagrangiano afim em uma direção. Para manter o conjunto viável dual tão simples quanto o ortante não negativo (em que a projeção apenas trunca elementos negativos em zero), resolvemos em código uma variante intimamente relacionada ao incorporar o deslocamento aos pesos: aumente cada entrada com um atributo constante $\tilde{\mathbf{x}}_i = (\mathbf{x}_i, 1)$, defina $\tilde{\mathbf{w}} = (\mathbf{w}, b)$ e minimize $\tfrac12\|\tilde{\mathbf{w}}\|^2$ sujeito a $y_i \tilde{\mathbf{w}}^\top \tilde{\mathbf{x}}_i \ge 1$. Como essa variante também penaliza $b$, sua fronteira de decisão pode diferir ligeiramente da :eqref:`eq_mdl-opt-svm-primal`; em compensação, seu lagrangiano é estritamente convexo em cada variável primal, eliminando a restrição de igualdade. Definindo $\mathbf{Q}_{ij} = y_i y_j \tilde{\mathbf{x}}_i^\top \tilde{\mathbf{x}}_j$, o dual torna-se

<!--en:b25ab82b-->
uma quadrática côncava sobre o ortante não negativo. Aplicar subida de gradiente projetada — a atualização da :numref:`subsec_mdl-projected-gd` com o sinal do passo invertido — itera $\boldsymbol{\alpha} \leftarrow \max(\mathbf{0},\, \boldsymbol{\alpha} + \eta\,(\mathbf{1} - \mathbf{Q}\boldsymbol{\alpha}))$ usando o tamanho de passo seguro $\eta = 1/\lambda_{\max}(\mathbf{Q})$. Vamos executar essa subida em oito pontos no plano e verificar três previsões: o hiperplano recuperado separa os dados, todos os multiplicadores positivos ficam sobre pontos de margem $1$ e o valor dual coincide com o valor primal?

<!--en:9455b74d-->
As três previsões se confirmam. Quatro multiplicadores são positivos, e precisamente esses quatro pontos ficam na margem $1$; os outros quatro têm margens entre $1.29$ e $2.43$ com $\alpha_i = 0$. Os dígitos impressos concordam com a solução exata $\tilde{\mathbf{w}}^\star = (\tfrac47, \tfrac47, -\tfrac37)$ — isto é, $\mathbf{w}^\star = (\tfrac47, \tfrac47)$ e $b^\star = -\tfrac37$ — com $p^\star = d^\star = \tfrac{41}{98} \approx 0.418367$ e uma lacuna de dualidade próxima de $10^{-16}$. (A igualdade entre os valores primal e dual também decorre diretamente da identidade $\sum_i \alpha_i^\star = \|\tilde{\mathbf{w}}^\star\|^2$ no ótimo; veja o Exercício :exref:`ex_mdl-constrained-optimization-duality-offset-folded-svm-dual`a.)

<!--en:130d0530-->
A saída também destaca um ponto sutil sobre a interpretação de soluções duais. Como o objetivo primal $\tfrac12\|\tilde{\mathbf{w}}\|^2$ é estritamente convexo, o ótimo primal $\tilde{\mathbf{w}}^\star$ é único. O ótimo dual $\boldsymbol{\alpha}^\star$ *não* é. Aqui $\mathbf{Q} = \mathbf{G}\mathbf{G}^\top$, em que $\mathbf{G}$ é a matriz de dimensão $8 \times 3$ com linhas $y_i\tilde{\mathbf{x}}_i^\top$, de modo que $\mathbf{Q}$ tem posto no máximo $3$. Como os quatro vetores de suporte correspondem a quatro vetores em $\mathbb{R}^3$, eles são linearmente dependentes: existe um vetor não nulo $\mathbf{d}$ com suporte nesses quatro índices tal que $\mathbf{G}^\top\mathbf{d} = \mathbf{0}$. Deslocar $\boldsymbol{\alpha}^\star$ ao longo de $\mathbf{d}$ deixa o termo quadrático inalterado (pois $\mathbf{Q}\mathbf{d} = \mathbf{0}$) e mantém o termo linear inalterado também, já que todo vetor de suporte tem margem $1$: $\mathbf{1}^\top\mathbf{d} = \sum_i d_i\, y_i\tilde{\mathbf{w}}^{\star\top}\tilde{\mathbf{x}}_i = \tilde{\mathbf{w}}^{\star\top}\mathbf{G}^\top\mathbf{d} = 0$. Assim, todo um segmento de reta de vetores de multiplicadores é ótimo, todos produzindo o mesmo $\tilde{\mathbf{w}}^\star$ e o mesmo valor dual; a subida projetada a partir de $\mathbf{0}$ simplesmente retorna um ponto desse segmento. Em cada extremidade do segmento, um dos quatro pontos de margem $1$ tem, na verdade, $\alpha_i = 0$ (Exercício :exref:`ex_mdl-constrained-optimization-duality-offset-folded-svm-dual`c). Lembre-se de que a folga complementar funciona em um único sentido: $\alpha_i > 0$ garante margem $1$, mas margem $1$ não obriga $\alpha_i > 0$.

<!--en:c48a714f-->
### Enchimento de Água

<!--en:5b6754a6-->
Nosso segundo exemplo resolvido tem tanto uma solução em forma fechada quanto uma imagem física inesquecível. Suponha que um transmissor precise dividir um orçamento total de potência $P$ entre $n$ canais de comunicação independentes. O canal $i$ tem potência de ruído de fundo $N_i > 0$, e alocar potência $P_i \ge 0$ a ele rende uma taxa de transmissão de $\log(1 + P_i / N_i)$ nats por uso :cite:`Cover.Thomas.1999`. (Cover e Thomas incluem um fator $\tfrac12$ para um canal gaussiano real, o que reescala o multiplicador de Lagrange abaixo sem alterar a alocação ótima.) Para maximizar a taxa total, resolvemos

<!--en:70620c6d-->
Maximizar a função côncava $U$ equivale a minimizar a função convexa $-U$ sob restrições afins. Como existe uma alocação viável estritamente positiva, vale a condição de Slater, e as condições KKT são necessárias e suficientes. Introduzindo um multiplicador $\nu$ para a igualdade de orçamento $\sum_i P_i - P = 0$ e multiplicadores $\lambda_i \ge 0$ para as restrições de não negatividade $-P_i \le 0$, a estacionariedade do lagrangiano de $-U$ escreve-se

<!--en:4e29a72a-->
Agora leia os dois casos. Sempre que o canal $i$ recebe potência positiva ($P_i > 0$), a folga complementar força $\lambda_i = 0$, de modo que $N_i + P_i = 1/\nu$: todo canal ativo termina exatamente no mesmo nível total $1/\nu$. Sempre que o canal $i$ não recebe potência ($P_i = 0$), a viabilidade dual $\lambda_i = \nu - 1/N_i \ge 0$ exige $N_i \ge 1/\nu$. Escrevendo $\theta = 1/\nu$ para esse limiar comum, a alocação ótima assume a forma compacta

<!--en:b5214aa9-->
Essa é a clássica regra de **enchimento de água**. Imagine cada canal como um reservatório cujo fundo está na altura $N_i$, e despeje um volume $P$ de água no conjunto de reservatórios. Como ilustra a :numref:`fig_mdl-opt-water-filling`, a água se acomoda em um nível superficial uniforme $\theta$, despejando mais potência nos canais mais silenciosos e deixando completamente seco qualquer reservatório cujo fundo supere $\theta$. Como $\sum_i \max(\theta - N_i, 0)$ é contínua, linear por partes, nula para $\theta \le \min_i N_i$ e estritamente crescente para $\theta > \min_i N_i$, qualquer orçamento $P > 0$ determina um único nível de água $\theta$, que a bisseção encontra sem dificuldade. (A projeção no simplex na :numref:`subsec_mdl-projected-gd` possui a mesma estrutura de limiar invertida: subtrair um nível comum de cada coordenada e truncar em zero.)

<!--en:b05e09bd-->
![Enchimento de água para os pisos de ruído e o orçamento da célula de código abaixo: despejar $P=3$ unidades de potência em reservatórios com fundos em $N_i$ preenche os três canais mais silenciosos até o nível comum $\theta=1/\nu^\star\approx1.43$, alocando $P_i^\star=\theta-N_i$ a cada um, enquanto os dois reservatórios com fundos acima de $\theta$ não recebem nada, como exige a folga complementar.](../img/mdl-opt-water-filling.svg)

<!--en:f6a6baeb-->
A proposição do preço-sombra confere a $\nu^\star$ um significado imediato de engenharia. Como maximizar $U$ é minimizar $-U$, relaxar o orçamento de $P$ para $P + v$ altera $-U^\star$ à taxa $-\nu^\star$, logo $\mathrm{d}U^\star / \mathrm{d}P = \nu^\star = 1/\theta$: o multiplicador ótimo é a taxa extra de comunicação ganha por unidade adicional de potência. Vamos calcular a alocação por enchimento de água para cinco canais e verificar essa previsão de preço-sombra contra diferenças finitas em $P \pm 10^{-4}$.

<!--en:41b0307d-->
O orçamento de potência é atendido até a precisão de máquina, os três canais ativos ficam todos no nível comum $\theta = (3 + 0.1 + 0.4 + 0.8)/3 \approx 1.4333$ e os canais ruidosos em $1.6$ e $2.5$ permanecem secos, exatamente como exige a viabilidade dual. Além disso, o multiplicador $\nu^\star = 1/\theta = 0.697674$ coincide com a sensibilidade por diferenças finitas $\mathrm{d}U^\star / \mathrm{d}P$ em todos os seis dígitos impressos.

<!--en:9e5deb0e-->
### Uma Lacuna de Dualidade Explícita

<!--en:9c3ae3c3-->
A dualidade fraca vale para todo problema, mas a dualidade forte não. Um exemplo unidimensional não convexo torna essa lacuna concreta. Sobre o domínio $\mathcal{D} = [0, 1]$, considere

<!--en:5b958b5c-->
Como $f(x) = -x^2$ é côncava em vez de convexa, o problema é não convexo. O conjunto viável é $[0, \tfrac12]$, e o mínimo está na extremidade direita, $p^\star = f(\tfrac12) = -\tfrac14$. Dualizamos apenas a restrição $g(x) \le 0$, mantendo $\mathcal{D} = [0, 1]$ como uma restrição rígida de domínio para que o ínfimo na :eqref:`eq_mdl-opt-dual-function` percorra $[0, 1]$ (a dualidade fraca aplica-se sem alteração). Para qualquer $\lambda \ge 0$, o lagrangiano $\mathcal{L}(x, \lambda) = -x^2 + \lambda(x - \tfrac12)$ é côncavo em $x$, de modo que seu mínimo em $[0, 1]$ deve ocorrer em uma das duas extremidades: $\mathcal{L}(0, \lambda) = -\lambda/2$ ou $\mathcal{L}(1, \lambda) = \lambda/2 - 1$. Portanto,

<!--en:8f787b2a-->
que é linear por partes e côncava, como garantido. As duas retas se interceptam em $\lambda^\star = 1$, em que $d^\star = -\tfrac12 < -\tfrac14 = p^\star$: uma lacuna de dualidade estrita de $\tfrac14$. Vamos traçar $q(\lambda)$ ao lado de $p^\star$ para comparar essa curva dual não convexa com o gráfico do problema de corte do início da seção.

<!--en:4f77df99-->
Ao contrário da curva de corte, que subia suavemente até tocar $p^\star$, essa tenda atinge o pico em $-\tfrac12$, um quarto inteiro abaixo do ótimo primal. Observe que certamente existe um ponto estritamente viável — $x = \tfrac14$ está no interior de $\mathcal{D}$ com $g(\tfrac14) = -\tfrac14 < 0$ — de modo que a lacuna é causada inteiramente pela falta de convexidade, e não por falha da condição de Slater. Voltando ao painel (b) da :numref:`fig_mdl-opt-primal-dual-gap`, a curva imagem $\{(u, -(u + \tfrac12)^2) : u \in [-\tfrac12, \tfrac12]\}$ curva-se para baixo, de modo que nenhuma reta de suporte abaixo de $\mathcal{A}$ consegue alcançar $(0, p^\star)$; a mais alta delas, de inclinação $-1$, certifica apenas $-\tfrac12$.

<!--en:95b911ce-->
Dois desafios permanecem em aberto. Primeiro, para um problema não convexo, o dual pode limitar o ótimo, mas não precisa alcançá-lo. Segundo, mesmo quando existe um ponto de sela, atualizar $\mathbf{x}$ e $\boldsymbol{\lambda}$ simultaneamente pode deixar de convergir, uma dificuldade central no treinamento minimax. Embora treinar uma rede profunda inteira seja não convexo, muitos de seus blocos construtivos (projeções, atualizações com corte, ajustes da última camada e subproblemas convexos de região de confiança) são convexos, e tudo nesta seção aplica-se diretamente a eles. Até aqui, porém, toda dedução neste capítulo supôs aritmética real exata; na próxima seção passamos ao que acontece quando a precisão finita de ponto flutuante, e não o próprio algoritmo de otimização, determina a resposta.

<!--en:30ac03ff-->
## Resumo

<!--en:859aafdf-->
Para qualquer problema de otimização com restrições, a função dual de Lagrange $q(\boldsymbol{\lambda}, \boldsymbol{\nu}) = \inf_{\mathbf{x} \in \mathcal{D}} \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu})$ é côncava e satisfaz a dualidade fraca, $q(\boldsymbol{\lambda}, \boldsymbol{\nu}) \le p^\star$, de modo que toda escolha de $\boldsymbol{\lambda} \succeq 0$ certifica uma cota inferior sobre o ótimo primal. Quando o problema primal é convexo e satisfaz a condição de Slater (um ponto estritamente viável para todas as desigualdades não afins), a dualidade forte fecha a lacuna ($d^\star = p^\star$) e os ótimos primal–dual atingidos formam um ponto de sela do lagrangiano. Para restrições lineares, o dual reduz-se à conjugada convexa, $q(\boldsymbol{\lambda}) = -f^*(-\mathbf{A}^\top\boldsymbol{\lambda}) - \mathbf{b}^\top\boldsymbol{\lambda}$, que transforma pares conjugados como log-sum-exp e entropia negativa diretamente em formulações duais. Sob dualidade forte, os multiplicadores ótimos atuam como preços-sombra ($\lambda_i^\star = -\partial p^\star / \partial u_i$ e $\nu_j^\star = -\partial p^\star / \partial v_j$ onde quer que $p^\star$ seja diferenciável), explicando por que o decaimento de pesos equivale a uma restrição de norma para perdas convexas, por que os multiplicadores da SVM se anulam fora dos vetores de suporte e por que o multiplicador $1/\theta$ do enchimento de água mede a taxa de comunicação por unidade de potência. Sem convexidade, uma lacuna de dualidade estrita pode persistir, como mostra a minimização de $-x^2$ em $[0, 1]$ sujeita a $x \le \tfrac12$.

<!--en:2294243a-->
## Exercícios

<!--en:3cb5eba8-->
1. **Pares conjugados.** Calcule cada conjugada a partir da :eqref:`eq_mdl-opt-conjugate`.
    1. $f(\mathbf{x}) = \lambda\|\mathbf{x}\|_1$ com $\lambda > 0$.
    1. $f(\mathbf{x}) = \tfrac12 \mathbf{x}^\top \mathbf{A} \mathbf{x}$ com $\mathbf{A} \succ 0$. O que a desigualdade de Fenchel–Young da :eqref:`eq_mdl-opt-fenchel-young` afirma para esse par?
    1. O softplus $f(t) = \log(1 + e^t)$ em $\mathbb{R}$. A entropia cruzada binária de um logit $t$ contra um rótulo suave $p \in [0, 1]$ é $\log(1 + e^t) - pt$. Use Fenchel–Young para mostrar que ela é no mínimo a entropia binária $H(p) = -p\log p - (1-p)\log(1-p)$, com igualdade exatamente quando $p = 1/(1 + e^{-t})$, a sigmoide de $t$. Escreva a diferença como uma divergência KL.
    1. O poço duplo $\phi_0(x) = (x^2 - 1)^2$ da :numref:`subsec_mdl-recognizing-convexity` (a função $\phi$ de lá sem sua inclinação $x/2$) não é convexo. Encontre sua envoltória convexa $\phi_0^{**}$ e o conjunto em que $\phi_0^{**} < \phi_0$.

   *Adaptado de Boyd e Vandenberghe, [Convex Optimization](https://web.stanford.edu/~boyd/cvxbook/), Exemplos 3.22 e 3.26.*
   :exlabel:`ex_mdl-convexity-conjugate-pairs`

<!--en:9843fc77-->
1. **Máxima entropia e temperatura.** A entropia de um vetor de probabilidades $\mathbf{p} \in \mathbb{R}^n$ é $H(\mathbf{p}) = -\sum_i p_i \log p_i$. Este exercício deduz o softmax pelo lado das restrições.
    1. Maximize $H$ sujeita a $\sum_i p_i = 1$ com um multiplicador de Lagrange, ignorando as restrições de sinal $p_i \ge 0$. Mostre que o único ponto estacionário é a distribuição uniforme. Por que ignorar as restrições de sinal não altera a resposta?
    1. Fixe pontuações $s_1, \ldots, s_n$, nem todas iguais, e um alvo $\bar s$ estritamente entre $\min_i s_i$ e $\max_i s_i$, e adicione a restrição $\sum_i p_i s_i = \bar s$. Mostre que o maximizador é $\mathbf{p} = \mathrm{softmax}(\beta\mathbf{s})$ para um escalar $\beta$ determinado pelo multiplicador da restrição de pontuação. Mostre que a pontuação média sob $\mathrm{softmax}(\beta\mathbf{s})$ cresce estritamente com $\beta$, de modo que exatamente um $\beta$ atende ao alvo.
    1. Seja $H^\star(\bar s)$ a entropia máxima. Mostre que $\mathrm{d}H^\star / \mathrm{d}\bar s = -\beta$, de modo que o multiplicador precifica a restrição de pontuação assim como o multiplicador da :numref:`subsec_mdl-closest-point` precifica o deslocamento $b$. Para quais alvos $\bar s$ o escalar $\beta$ é negativo? O que acontece com a temperatura do softmax $1/\beta$ conforme $\bar s$ se aproxima de $\max_i s_i$?
   :exlabel:`ex_mdl-lagrangian-duality-max-entropy`

<!--en:86524813-->
1. **Um certificado dual para minimização $\ell_1$.** A busca de base,

   $$\min_{\mathbf{x}}\; \|\mathbf{x}\|_1 \quad \textrm{subject to} \quad \mathbf{A}\mathbf{x} = \mathbf{b},$$

   com $\mathbf{A} \in \mathbb{R}^{m \times n}$ e $m < n$, seleciona uma solução esparsa de um sistema linear subdeterminado. Suas restrições são afins, de modo que a condição de Slater precisa apenas de um ponto viável e fornece $d^\star = p^\star$ sempre que o sistema admite solução. A conjugada de $\|\cdot\|_1$ é a indicadora da caixa $\{\mathbf{y} : \|\mathbf{y}\|_\infty \le 1\}$.
    1. Use a forma de igualdade da :eqref:`eq_mdl-opt-dual-conjugate` para mostrar que, após substituir $\boldsymbol{\nu}$ por $-\boldsymbol{\nu}$, o problema dual é $\max_{\boldsymbol{\nu}} \mathbf{b}^\top \boldsymbol{\nu}$ sujeito a $\|\mathbf{A}^\top \boldsymbol{\nu}\|_\infty \le 1$.
    1. Resolva ambos os problemas à mão para $\mathbf{A} = (1\;\; 2)$ e $b = 2$, e verifique que $d^\star = p^\star$.
    1. Sejam $\mathbf{x}^\star$ e $\boldsymbol{\nu}^\star$ ótimos. Mostre que $x_i^\star = 0$ onde quer que $|(\mathbf{A}^\top \boldsymbol{\nu}^\star)_i| < 1$, e que $(\mathbf{A}^\top \boldsymbol{\nu}^\star)_i = \mathrm{sign}(x_i^\star)$ onde quer que $x_i^\star \neq 0$. É dado um candidato $\mathbf{x}$ com $\mathbf{A}\mathbf{x} = \mathbf{b}$. Quais condições um vetor $\boldsymbol{\nu}$ deve satisfazer para certificar que $\mathbf{x}$ é ótimo sem resolver o problema?

<!--en:0d13d622-->
1. **Vetores de suporte e o valor dual.** Para o dual da SVM com deslocamento incorporado da :eqref:`eq_mdl-opt-svm-dual-folded`, sejam $\boldsymbol{\alpha}^\star$ ótimo e $\tilde{\mathbf{w}}^\star = \sum_i \alpha_i^\star y_i \tilde{\mathbf{x}}_i$.
    1. Mostre que $\sum_i \alpha_i^\star = \|\tilde{\mathbf{w}}^\star\|^2$ escrevendo as condições KKT do dual sobre o ortante. Conclua que o valor ótimo dual é igual ao valor primal $\tfrac12 \|\tilde{\mathbf{w}}^\star\|^2$.
    1. Mostre que remover um ponto de treinamento com $\alpha_j^\star = 0$ mantém os multiplicadores restantes ótimos para o problema menor e deixa $\tilde{\mathbf{w}}^\star$ inalterado. Na validação deixe-um-de-fora, cada um dos $n$ pontos é classificado pela SVM treinada nos outros $n - 1$ pontos. Conclua que a taxa de erro deixe-um-de-fora é no máximo a fração de pontos com $\alpha_i^\star > 0$, para todo $\boldsymbol{\alpha}^\star$ ótimo. Qual $\boldsymbol{\alpha}^\star$ ótimo fornece a melhor cota?
    1. [code] A matriz $\mathbf{Q}$ da célula da SVM tem posto $3$. Sejam $S$ os quatro índices com $\alpha_i^\star > 0$ e $\mathbf{G}_S$ as linhas correspondentes de `G`. Encontre um vetor não nulo $\mathbf{d} \in \mathbb{R}^4$ com $\mathbf{G}_S^\top\mathbf{d} = \mathbf{0}$ (use `np.linalg.svd` de $\mathbf{G}_S^\top$) e desloque $\boldsymbol{\alpha}^\star_S + t\mathbf{d}$ em cada sentido até que uma coordenada atinja zero. Verifique que ambas as extremidades são dual-viáveis, têm valor dual $\tfrac{41}{98}$ e produzem o mesmo $\tilde{\mathbf{w}}^\star$. Qual ponto de margem $1$ tem $\alpha_i = 0$ em cada extremidade? O que isso diz sobre ler “vetor de suporte” diretamente a partir dos multiplicadores? (Você deve encontrar as extremidades $(0, 0.204, 0, 0, 0, 0.192, 0, 0.441)$ e $(0.204, 0, 0, 0, 0, 0.273, 0, 0.359)$.)
   :exlabel:`ex_mdl-constrained-optimization-duality-offset-folded-svm-dual`

<!--en:f06790ef-->
1. [code] **Descida–subida de gradiente.** ● Métodos primal–duais e o treinamento de GANs atualizam simultaneamente a variável minimizadora por descida de gradiente e a variável maximizadora por subida de gradiente.
    1. Para o jogo bilinear $\min_x \max_y\, xy$, cujo ponto de sela é a origem, escreva a descida–subida simultânea, $x \leftarrow x - \eta y$ e $y \leftarrow y + \eta x$, como uma aplicação linear. Mostre que todo ponto inicial não nulo espirala para longe da sela para todo $\eta > 0$. Mostre que a versão alternada, na qual a atualização de $y$ usa o novo $x$, é uma aplicação linear com determinante $1$. O que seus iterados fazem para $\eta < 2$?
    1. Execute a descida–subida simultânea no lagrangiano $\mathcal{L}(\mathbf{x}, \nu) = \tfrac12\mathbf{x}^\top \mathbf{x} + \nu(\mathbf{a}^\top \mathbf{x} - b)$ do problema do ponto mais próximo da :numref:`subsec_mdl-closest-point`, aqui com $\mathbf{a} = (1, 2)$, $b = 1$ e ponto inicial $\mathbf{x} = \mathbf{0}$, $\nu = 0$. Encontre os tamanhos de passo para os quais os iterados convergem para $(\mathbf{x}^\star, \nu^\star)$. Deduza-os a partir dos autovalores da atualização agindo sobre o par $(\mathbf{a}^\top \mathbf{x} / \|\mathbf{a}\|, \nu)$ e sobre as componentes de $\mathbf{x}$ ortogonais a $\mathbf{a}$.
    1. Some $\tfrac{\epsilon}{2} x^2$ com $0 < \epsilon \le 2$ à função objetivo do jogo bilinear. Para quais tamanhos de passo a descida–subida simultânea converge agora? Qual termo do lagrangiano do item anterior desempenha o papel de $\epsilon$?
   :exlabel:`ex_mdl-lagrangian-duality-descent-ascent`

<!--en:1194be41-->
1. [code] **Penalidade versus restrição sem convexidade.** ● Para uma perda convexa, a :numref:`subsec_mdl-weight-decay-duality` mostra que o decaimento de pesos e uma restrição de norma percorrem as mesmas soluções. Tome em vez disso a perda unidimensional não convexa $\ell(w) = (w - 1)^2 (w - 3)^2 - w$, cujos mínimos locais ficam perto de $w = 1.16$ e $w = 3.11$.
    1. Em uma grade fina de $w$, calcule os minimizadores penalizados $w_\lambda = \mathrm{argmin}_w\, \ell(w) + \tfrac\lambda2 w^2$ para $\lambda$ em uma grade logarítmica, e o ótimo restrito $p^\star(r) = \min \{\ell(w) : w^2 \le r^2\}$ para $r \in [0, 3.2]$. Trace os pontos $(w_\lambda^2, \ell(w_\lambda))$ sobre a curva $(r^2, p^\star(r))$. Quais orçamentos $r$ nunca são a norma $|w_\lambda|$ de um minimizador penalizado?
    1. Mostre que $w_\lambda$ minimiza $\ell(w) + \tfrac\lambda2 w^2$ se e somente se a reta de inclinação $-\tfrac\lambda2$ passando por $(w_\lambda^2, \ell(w_\lambda))$ permanece abaixo de todos os pontos do conjunto $\{(w^2, \ell(w)) : w \in \mathbb{R}\}$. Use esse fato e a figura de retas de suporte da :numref:`fig_mdl-opt-primal-dual-gap` para explicar os orçamentos ausentes.
    1. Escolha um orçamento $r$ na faixa ausente no qual a restrição esteja ativa. Calcule o multiplicador KKT $\lambda$ da solução restrita, com a restrição escrita na forma $\tfrac12 w^2 \le \tfrac12 r^2$ como no texto, e encontre um ponto em que o objetivo penalizado com esse $\lambda$ seja menor. Calcule a lacuna de dualidade $p^\star(r) - d^\star(r)$ do problema restrito.
   :exlabel:`ex_mdl-lagrangian-duality-penalty-nonconvex`

<!--en:c7b7aec4-->
1. [extended] **Transporte ótimo entrópico.** ●● Dados vetores de probabilidades $\mathbf{p} \in \mathbb{R}^n$ e $\mathbf{r} \in \mathbb{R}^m$ e uma matriz de custos $\mathbf{C} \in \mathbb{R}^{n \times m}$, o transporte ótimo encontra o plano mais barato $\boldsymbol{\Gamma}$ que move a massa $\mathbf{p}$ para a massa $\mathbf{r}$,

   $$\mathrm{OT} = \min_{\boldsymbol{\Gamma} \ge 0}\; \sum_{i,j} C_{ij} \Gamma_{ij} \quad \textrm{subject to} \quad \boldsymbol{\Gamma} \mathbf{1} = \mathbf{p}, \;\; \boldsymbol{\Gamma}^\top \mathbf{1} = \mathbf{r},$$

   um programa linear com $nm$ variáveis. A regularização entrópica :cite:`Cuturi.2013` soma $\varepsilon \sum_{i,j} \Gamma_{ij} (\log \Gamma_{ij} - 1)$ à função objetivo, com $\varepsilon > 0$; seja $\boldsymbol{\Gamma}_\varepsilon$ o ótimo regularizado. Sua solução por iterações de Sinkhorn é usada para comparar distribuições :cite:`Peyre.Cuturi.2019`.
    1. Forme o lagrangiano com os termos $\boldsymbol{\phi}^\top (\mathbf{p} - \boldsymbol{\Gamma} \mathbf{1}) + \boldsymbol{\psi}^\top (\mathbf{r} - \boldsymbol{\Gamma}^\top \mathbf{1})$ para as restrições marginais. Mostre que $\boldsymbol{\Gamma}_\varepsilon = \mathrm{diag}(\mathbf{u})\, \mathbf{K}\, \mathrm{diag}(\mathbf{v})$ com $K_{ij} = e^{-C_{ij} / \varepsilon}$, $u_i = e^{\phi_i / \varepsilon}$ e $v_j = e^{\psi_j / \varepsilon}$. Por que as restrições de sinal $\Gamma_{ij} \ge 0$ podem ficar de fora do lagrangiano?
    1. Mostre que a função dual é

       $$q(\boldsymbol{\phi}, \boldsymbol{\psi}) = \mathbf{p}^\top \boldsymbol{\phi} + \mathbf{r}^\top \boldsymbol{\psi} - \varepsilon \sum_{i,j} e^{(\phi_i + \psi_j - C_{ij}) / \varepsilon},$$

       e que maximizá-la exatamente em relação a $\boldsymbol{\phi}$ com $\boldsymbol{\psi}$ fixo fornece a atualização de Sinkhorn $\mathbf{u} = \mathbf{p} / (\mathbf{K} \mathbf{v})$, elemento a elemento. Conclua que o algoritmo de Sinkhorn é subida por coordenadas em blocos sobre uma função côncava e que seu valor dual nunca diminui. Por que todo valor dual é uma cota inferior sobre $\mathrm{OT}$?
    1. Seja $H(\boldsymbol{\Gamma}) = -\sum_{i,j} \Gamma_{ij} \log \Gamma_{ij}$, e admita que todo plano viável satisfaz $\max(H(\mathbf{p}), H(\mathbf{r})) \le H(\boldsymbol{\Gamma}) \le H(\mathbf{p}) + H(\mathbf{r})$. Mostre que $0 \le \sum_{i,j} C_{ij} (\boldsymbol{\Gamma}_\varepsilon)_{ij} - \mathrm{OT} \le \varepsilon \min(H(\mathbf{p}), H(\mathbf{r}))$.
    1. Suponha que os custos estejam em $[0, 1]$. Em float64, $e^{-x}$ arredonda para zero para $x$ acima de cerca de $745$. Para quais valores de $\varepsilon$ elementos de $\mathbf{K}$ podem se anular, e o que acontece então com as atualizações multiplicativas $\mathbf{u} = \mathbf{p} / (\mathbf{K}\mathbf{v})$? Explique por que atualizar $\boldsymbol{\phi}$ e $\boldsymbol{\psi}$ diretamente, com uma operação log-sum-exp no lugar dos produtos por $\mathbf{K}$, evita o problema.
   :exlabel:`ex_mdl-lagrangian-duality-entropic-ot`

<!--en:35adf513-->
1. [code] **O dual da regressão ridge.** Escreva $\min_{\mathbf{w}}\tfrac12\|\mathbf{A}\mathbf{w} - \mathbf{b}\|^2 + \tfrac\lambda2\|\mathbf{w}\|^2$, com $\mathbf{A} \in \mathbb{R}^{n \times d}$, na forma $\min_{\mathbf{w}, \mathbf{z}}\tfrac12\|\mathbf{z}\|^2 + \tfrac\lambda2\|\mathbf{w}\|^2$ sujeito a $\mathbf{A}\mathbf{w} - \mathbf{b} - \mathbf{z} = \mathbf{0}$, com multiplicador $\boldsymbol{\alpha} \in \mathbb{R}^n$.
    1. Minimize o lagrangiano em relação a $\mathbf{z}$ e $\mathbf{w}$ para obter $\mathbf{z} = \boldsymbol{\alpha}$, $\mathbf{w} = -\mathbf{A}^\top\boldsymbol{\alpha}/\lambda$ e a função dual $q(\boldsymbol{\alpha}) = -\tfrac12\|\boldsymbol{\alpha}\|^2 - \tfrac1{2\lambda}\boldsymbol{\alpha}^\top\mathbf{A}\mathbf{A}^\top\boldsymbol{\alpha} - \mathbf{b}^\top\boldsymbol{\alpha}$. Por que vale a dualidade forte?
    1. Maximize $q$ para obter $\boldsymbol{\alpha}^\star = -\lambda(\mathbf{A}\mathbf{A}^\top + \lambda\mathbf{I})^{-1}\mathbf{b}$ e $\mathbf{w}^\star = \mathbf{A}^\top(\mathbf{A}\mathbf{A}^\top + \lambda\mathbf{I})^{-1}\mathbf{b}$. Explique por que a solução é uma combinação das linhas de $\mathbf{A}$, assim como o vetor de pesos da SVM é uma combinação dos pontos de dados, e por que os dados entram apenas por meio de $\mathbf{A}\mathbf{A}^\top$.
    1. Para $n = 20$ exemplos e $d = 50$ atributos, verifique numericamente que a solução primal $(\mathbf{A}^\top\mathbf{A} + \lambda\mathbf{I})\mathbf{w} = \mathbf{A}^\top\mathbf{b}$ e a fórmula dual concordam até cerca de $10^{-14}$, e que os valores primal e dual coincidem. Qual resolução é mais barata quando $n \ll d$? O que se obtém ao substituir $\mathbf{A}\mathbf{A}^\top$ por uma matriz de kernel?
   :exlabel:`ex_mdl-lagrangian-duality-ridge-dual`

<!--en:b81ac181-->
[Discussões](https://d2l.discourse.group/t/36860)

<!--en:5c6046df-->
Dualidade<br>**função dual de Lagrange · dualidade fraca e forte · condição de Slater · preços-sombra · conjugadas de Fenchel · SVM e enchimento de água**

<!--en:540d09bf-->
::: {.slide title="Certificando Otimalidade Quando o Gradiente É Não Nulo"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:0bb3660b-->
Suponha que um resolvedor iterativo para $\min_{\|\mathbf{x}\|_2 \le 1}\tfrac12\|\mathbf{x} - \mathbf{x}_0\|_2^2$ ($\mathbf{x}_0 = (3, 4)$) pare no ponto viável $\mathbf{x} = (0.55, 0.835)$ com $f(\mathbf{x}) = 8.01 \ge p^\star$:

<!--en:f701a7a6-->
- **Por que verificações irrestritas falham:** no ótimo restrito $\mathbf{x}^\star = (0.6, 0.8)$, $\nabla f(\mathbf{x}^\star) = (-2.4, -3.2) \neq \mathbf{0}$.

<!--en:3e61db22-->
- **Certificado dual de cota inferior:** para qualquer $\lambda \ge 0$, $\lambda g(\mathbf{x}) \le 0$ no disco, de modo que minimizar $f(\mathbf{x}) + \lambda g(\mathbf{x})$ sobre todo o $\mathbb{R}^2$ certifica uma cota inferior rigorosa $q(\lambda) \le p^\star$.

<!--en:f595dfb0-->
::: {.slide title="Incorporando Restrições em Cotas Inferiores Irrestritas"}

<!--en:1ca48427-->
[O Problema Dual]{.kicker}

<!--en:09442e20-->
Para o problema de corte ($f(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{x}_0\|^2$, $g(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|^2 - 1) \le 0$, $\|\mathbf{x}_0\|^2 = 25$), fixe qualquer $\lambda \ge 0$:

<!--en:b0f4da25-->
- **Minimização irrestrita em forma fechada:** definir $\nabla_{\mathbf{x}}\mathcal{L}(\mathbf{x}, \lambda) = (\mathbf{x} - \mathbf{x}_0) + \lambda\mathbf{x} = \mathbf{0}$ fornece o único minimizador $\mathbf{x}(\lambda) = \frac{\mathbf{x}_0}{1 + \lambda}$.

<!--en:a6f7d250-->
- **Avaliando a cota inferior $q(\lambda) = \mathcal{L}(\mathbf{x}(\lambda), \lambda)$:**
  $$q(\lambda) = \frac{25}{2}\frac{\lambda^2}{(1+\lambda)^2} + \frac{\lambda}{2}\left(\frac{25}{(1+\lambda)^2} - 1\right) = \frac{25}{2}\frac{\lambda}{1 + \lambda} - \frac{\lambda}{2}$$

<!--en:396871de-->
- **Cota inferior mais justa:** definir $q'(\lambda) = \frac{25}{2(1+\lambda)^2} - \frac12 = 0$ seleciona $\lambda^\star = 4$, em que $q(4) = 10 - 2 = \mathbf{8 = p^\star}$, provando de imediato que $8.01$ está a $0.01$ do ótimo.

<!--en:d8f6f97d-->
::: {.slide title="Visualizando a Função Dual no Disco Unitário"}

<!--en:1ca48427-2-->
[O Problema Dual]{.kicker}

<!--en:ef3dec2e-->
Todo $\lambda \ge 0$ fornece uma cota inferior válida $q(\lambda) \le p^\star = 8$:

<!--en:b9addcaf-->
- Para $\lambda < 4$, $\mathbf{x}(\lambda)$ fica fora do disco ($g > 0$).

<!--en:4a46c5ed-->
- Para $\lambda > 4$, $\mathbf{x}(\lambda)$ é puxado estritamente para dentro ($g < 0$).

<!--en:37b63ff7-->
- Em $\lambda^\star = 4$, $\mathbf{x}(4) = (0.6, 0.8)$ pousa sobre o círculo de fronteira ($g = 0$).

<!--en:f521a4e5-->
::: {.slide title="A Função Dual de Lagrange É Sempre Côncava"}

<!--en:1ca48427-3-->
[O Problema Dual]{.kicker}

<!--en:0187b497-->
A **função dual de Lagrange** é o ínfimo irrestrito de $\mathcal{L}$ sobre $\mathbf{x} \in \mathcal{D}$:

<!--en:a91621ee-->
- **Concavidade universal:** para cada $\mathbf{x}$ fixo, $\mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu})$ é afim em $(\boldsymbol{\lambda}, \boldsymbol{\nu})$. Como um ínfimo pontual de funções afins é sempre côncavo, **$q$ é côncava mesmo quando o primal é não convexo**.

<!--en:488fad6a-->
::: {.slide title="Dualidade Fraca e a Lacuna de Dualidade"}

<!--en:1ca48427-4-->
[O Problema Dual]{.kicker}

<!--en:e15cea5a-->
Maximizar a função dual côncava sobre multiplicadores dual-viáveis ($\boldsymbol{\lambda} \succeq \mathbf{0}$) define o **problema dual** convexo:

<!--en:875372b1-->
- **Demonstração de duas linhas da dualidade fraca ($d^\star \le p^\star$):** para qualquer $\mathbf{x}$ primal-viável ($g_i(\mathbf{x}) \le 0, h_j(\mathbf{x}) = 0$) e qualquer par dual-viável $(\boldsymbol{\lambda} \succeq \mathbf{0}, \boldsymbol{\nu})$, cada termo de penalidade satisfaz $\lambda_i g_i(\mathbf{x}) \le 0$ e $\nu_j h_j(\mathbf{x}) = 0$:
  $$q(\boldsymbol{\lambda}, \boldsymbol{\nu}) = \inf_{\mathbf{z} \in \mathcal{D}}\mathcal{L}(\mathbf{z}, \boldsymbol{\lambda}, \boldsymbol{\nu}) \le \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu}) = f(\mathbf{x}) + \sum_{i=1}^m \lambda_i g_i(\mathbf{x}) + \sum_{j=1}^p \nu_j h_j(\mathbf{x}) \le f(\mathbf{x})$$

<!--en:78108cda-->
- **Lacuna de dualidade e certificados de parada:** a diferença não negativa $p^\star - d^\star \ge 0$ é a **lacuna de dualidade**. Qualquer par dual-viável $(\boldsymbol{\lambda}, \boldsymbol{\nu})$ limita imediatamente a subotimalidade de qualquer candidato primal-viável $\mathbf{x}$ via $f(\mathbf{x}) - p^\star \le f(\mathbf{x}) - q(\boldsymbol{\lambda}, \boldsymbol{\nu})$.

<!--en:f79c54ae-->
::: {.slide title="Condição de Slater e Dualidade Forte"}

<!--en:ba03859a-->
[Dualidade Forte]{.kicker}

<!--en:e4ac947e-->
- **Condição de Slater ($\Rightarrow d^\star = p^\star$):** se o problema primal é convexo ($f, g_i$ convexas, $h_j$ afins) e existe um ponto $\bar{\mathbf{x}} \in \mathrm{relint}(\mathcal{D})$ com $g_i(\bar{\mathbf{x}}) < 0$ (para $g_i$ não afins), $g_i(\bar{\mathbf{x}}) \le 0$ (para $g_i$ afins) e $h_j(\bar{\mathbf{x}}) = 0$, então **vale a dualidade forte ($d^\star = p^\star$)** e existem multiplicadores ótimos duais $(\boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$.

<!--en:7a1b5090-->
- **Atalho afim:** quando todas as desigualdades são lineares/afins (PLs, SVMs), a mera viabilidade já basta.

<!--en:142df958-->
::: {.slide title="Geometria de Retas de Suporte da Dualidade Forte"}

<!--en:ba03859a-2-->
[Dualidade Forte]{.kicker}

<!--en:861c196b-->
Para uma única desigualdade $g(\mathbf{x}) \le 0$, forme o conjunto epígrafo dos valores atingíveis de restrição e objetivo:

<!--en:6a1a37d9-->
- **Visualizando $p^\star$ e $q(\lambda)$:** $p^\star$ é a menor altura $t$ de $\mathcal{A}$ sobre o eixo vertical $u = 0$. Avaliar $q(\lambda) = \inf_{(u,t)\in\mathcal{A}}(t + \lambda u)$ empurra uma reta de inclinação $-\lambda$ de baixo para cima até apoiar $\mathcal{A}$; seu intercepto em $u = 0$ é $q(\lambda)$.

<!--en:40b4247a-->
- **Por que convexidade + Slater funcionam:** a convexidade torna $\mathcal{A}$ convexo, garantindo a existência de uma reta de suporte em $(0, p^\star)$; o ponto de Slater $u = g(\bar{\mathbf{x}}) < 0$ impede que essa reta seja vertical.

<!--en:0bc188e7-->
::: {.slide title="Pontos de Sela e Permutabilidade Min–Max"}

<!--en:ba03859a-3-->
[Dualidade Forte]{.kicker}

<!--en:ef6d22c8-->
Os ótimos primal e dual são as duas ordens de um jogo min–max sobre $\mathcal{L}$:

<!--en:11695b42-->
- **Equivalência de ponto de sela:** $d^\star = p^\star$ com ótimos atingidos vale se e somente se $(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ é um ponto de sela ($\mathcal{L}(\mathbf{x}^\star, \boldsymbol{\lambda}, \boldsymbol{\nu}) \le \mathcal{L}(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star) \le \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$).

<!--en:369a91ec-->
- **Necessidade KKT:** minimizar sobre $\mathbf{x}$ fornece $\nabla_{\mathbf{x}}\mathcal{L} = \mathbf{0}$, e $d^\star = p^\star$ força $\sum_i \lambda_i^\star g_i(\mathbf{x}^\star) = 0$.

<!--en:ed1deffa-->
::: {.slide title="Jogos Min–Max em Aprendizado Profundo: GANs e Robustez"}

<!--en:ba03859a-4-->
[Dualidade Forte]{.kicker}

<!--en:5ccc136e-->
- **Recuperação primal e redução de dimensão:** quando $f$ é estritamente convexa, $\mathbf{x}^\star = \mathrm{argmin}_{\mathbf{x}}\mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ recupera a solução primal a partir do dual de $n$ variáveis (p. ex., SVMs com kernel quando $n \ll d$).

<!--en:d5426d44-->
- **Instabilidade rotacional em GANs e treinamento adversarial:** em um jogo bilinear $\min_x\max_y xy$, a descida–subida de gradiente simultânea multiplica o raio por $\sqrt{1 + \eta^2} > 1$ a cada passo, espiralando para fora a menos que seja estabilizada por extragradiente ou amortecimento.

<!--en:55b6a930-->
::: {.slide title="Multiplicadores de Lagrange como Preços-Sombra"}

<!--en:cdaeec6a-->
[Sensibilidade e Preços]{.kicker}

<!--en:50ad3a7f-->
Quanto o valor ótimo melhora se relaxarmos as restrições para $g_i(\mathbf{x}) \le u_i$ e $h_j(\mathbf{x}) = v_j$? Seja $p^\star(\mathbf{u}, \mathbf{v})$ o valor ótimo perturbado:

<!--en:028e0d65-->
- **Cota inferior global de sensibilidade:** sob dualidade forte com ótimo dual $(\boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$, qualquer $\mathbf{x}$ viável para $(\mathbf{u}, \mathbf{v})$ satisfaz:
  $$p^\star(\mathbf{0}, \mathbf{0}) = q(\boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star) \le f(\mathbf{x}) + \sum_{i=1}^m \lambda_i^\star g_i(\mathbf{x}) + \sum_{j=1}^p \nu_j^\star h_j(\mathbf{x}) \le f(\mathbf{x}) + \boldsymbol{\lambda}^{\star\top}\mathbf{u} + \boldsymbol{\nu}^{\star\top}\mathbf{v}$$
  Tomar o ínfimo sobre $\mathbf{x}$ viáveis perturbados fornece:
  $$p^\star(\mathbf{u}, \mathbf{v}) \ge p^\star(\mathbf{0}, \mathbf{0}) - \boldsymbol{\lambda}^{\star\top}\mathbf{u} - \boldsymbol{\nu}^{\star\top}\mathbf{v}$$

<!--en:2ee71d49-->
- **Preço-sombra diferencial:** onde quer que $p^\star(\mathbf{u}, \mathbf{v})$ seja diferenciável em $(\mathbf{0}, \mathbf{0})$,
  $$\lambda_i^\star = -\frac{\partial p^\star}{\partial u_i}(\mathbf{0}, \mathbf{0}), \qquad \nu_j^\star = -\frac{\partial p^\star}{\partial v_j}(\mathbf{0}, \mathbf{0})$$

<!--en:da50e5fc-->
::: {.slide title="Equivalência entre Decaimento de Pesos e Orçamentos de Norma"}

<!--en:cdaeec6a-2-->
[Sensibilidade e Preços]{.kicker}

<!--en:75e10d57-->
Para $\ell(\mathbf{w})$ convexa, adicionar uma penalidade $\ell_2$ equivale, ao longo do caminho de soluções, a restringir os pesos a uma bola de norma:

<!--en:17c7c1c0-->
- **Estacionariedade KKT idêntica:** ambos compartilham $\nabla\ell(\mathbf{w}) + \lambda\mathbf{w} = \mathbf{0}$.

<!--en:99d55019-->
- **Correspondência bijetiva:** o minimizador penalizado $\mathbf{w}_\lambda$ resolve o problema da bola de raio $r = \|\mathbf{w}_\lambda\|_2$, e o multiplicador da bola satisfaz $\lambda^\star = -\partial p^\star/\partial(\tfrac12 r^2)$.

<!--en:18ad2d61-->
::: {.slide title="Verificação Numérica: Penalidade vs. Projeção na Bola"}

<!--en:cdaeec6a-3-->
[Sensibilidade e Preços]{.kicker}

<!--en:754fc022-->
Em uma perda convexa de mínimos quadrados $\ell(\mathbf{w}) = \tfrac12\|\mathbf{A}\mathbf{w} - \mathbf{b}\|_2^2$ ($30 \times 5$), resolvemos o problema ridge penalizado em forma fechada para $\lambda \in \{0.1, 1.0, 10.0\}$, definimos $r = \|\mathbf{w}_\lambda\|_2$ e executamos PGD na bola de raio $r$:

<!--en:2c96b715-->
- A PGD na bola de norma recupera a solução penalizada $\mathbf{w}_\lambda$ até a precisão de máquina ($10^{-16}$), e o multiplicador recuperado por $-\mathbf{w}^\top\nabla\ell(\mathbf{w})/r^2$ coincide com $\lambda$ nas seis casas decimais.

<!--en:96041f54-->
::: {.slide title="A Conjugada Convexa de Fenchel: Retas de Suporte"}

<!--en:d2ab5ffe-->
[Conjugadas Convexas]{.kicker}

<!--en:65a75c17-->
A **conjugada convexa** (ou conjugada de Fenchel) $f^*(\mathbf{y})$ codifica uma função $f(\mathbf{x})$ pelos interceptos de seus hiperplanos de suporte de inclinação $\mathbf{y}$:

<!--en:28214bb8-->
- **Sempre convexa e biconjugação:** $f^*$ é um supremo pontual de funções afins de $\mathbf{y}$, logo sempre convexa. Se $f$ é própria, fechada e convexa, então $f^{**} = f$.

<!--en:dd0b2ccc-->
- **Desigualdade de Fenchel–Young ($\forall\,\mathbf{x}, \mathbf{y}$):**
  $$\mathbf{y}^\top\mathbf{x} \le f(\mathbf{x}) + f^*(\mathbf{y})$$
  Para $f$ convexa e diferenciável, vale a igualdade se e somente se $\mathbf{y} = \nabla f(\mathbf{x})$.

<!--en:6e5df341-->
::: {.slide title="Quatro Pares Essenciais de Conjugadas de Fenchel"}

<!--en:d2ab5ffe-2-->
[Conjugadas Convexas]{.kicker}

<!--en:1847b3ff-->
- **Quadráticas:** $\tfrac12\|\mathbf{x}\|_2^2$ é autoconjugada ($\tfrac12\|\mathbf{y}\|_2^2$), e $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ ($\mathbf{A} \succ \mathbf{0}$) tem conjugada $\tfrac12\mathbf{y}^\top\mathbf{A}^{-1}\mathbf{y}$.

<!--en:7af9ec43-->
- **Exponencial $\leftrightarrow$ entropia:** $f(x) = e^x$ tem conjugada $f^*(y) = y\log y - y$ para $y > 0$ (atingida em $x^\star = \log y$).

<!--en:149fc90c-->
- **Penalidade $\ell_1$ $\leftrightarrow$ caixa $\ell_\infty$:** $f(\mathbf{x}) = \lambda\|\mathbf{x}\|_1$ tem conjugada $I_{\{\|\mathbf{y}\|_\infty \le \lambda\}}(\mathbf{y})$.

<!--en:775bb9c9-->
::: {.slide title="Duais em Uma Linha de Problemas com Restrições Lineares"}

<!--en:d2ab5ffe-3-->
[Conjugadas Convexas]{.kicker}

<!--en:61bf9ddb-->
Para qualquer problema com restrições lineares $\min_{\mathbf{x}} f(\mathbf{x})$ sujeito a $\mathbf{A}\mathbf{x} \preceq \mathbf{b}$ (ou $\mathbf{A}\mathbf{x} = \mathbf{b}$), a função dual $q(\boldsymbol{\lambda})$ reduz-se diretamente à conjugada de Fenchel $f^*$:

<!--en:8760bba9-->
- **Exemplo resolvido (ponto mais próximo em um semiplano):** minimizar $f(\mathbf{x}) = \tfrac12\|\mathbf{x}\|_2^2$ sujeito a $\mathbf{a}^\top\mathbf{x} \le b$ com $\mathbf{a} = (1, 2)$ ($\|\mathbf{a}\|^2 = 5$) e $b = -1$.

<!--en:8f97ead0-->
- **Dual em uma linha via $f^*(\mathbf{y}) = \tfrac12\|\mathbf{y}\|_2^2$:**
  $$q(\lambda) = -f^*(-\lambda\mathbf{a}) - b\lambda = -\tfrac12\lambda^2\|\mathbf{a}\|_2^2 - b\lambda = \lambda - \tfrac52\lambda^2 \quad (\lambda \ge 0)$$

<!--en:742ac6eb-->
- Definir $q'(\lambda) = 1 - 5\lambda = 0$ fornece $\lambda^\star = \tfrac15$, $d^\star = p^\star = \tfrac{1}{10}$ e ótimo primal $\mathbf{x}^\star = -\lambda^\star\mathbf{a} = (-0.2, -0.4)$.

<!--en:f59a4c1d-->
::: {.slide title="Log-Sum-Exp e Entropia Negativa de Shannon"}

<!--en:d2ab5ffe-4-->
[Conjugadas Convexas]{.kicker}

<!--en:c9be4cad-->
A conjugada de Fenchel de $\mathrm{lse}(\mathbf{x}) = \log\sum_{i=1}^n e^{x_i}$ é o negativo da entropia de Shannon sobre o simplex de probabilidades $\Delta$:

<!--en:fd0dbf9d-->
- **Lei variacional da biconjugada ($\mathrm{lse}^{**} = \mathrm{lse}$):** $\mathrm{lse}(\mathbf{x}) = \max_{\mathbf{p} \in \Delta}(\mathbf{p}^\top\mathbf{x} + H(\mathbf{p}))$, atingido unicamente em $\mathbf{p}^\star = \mathrm{softmax}(\mathbf{x})$.

<!--en:8ef88646-->
::: {.slide title="Deduzindo o Dual da Máquina de Vetores de Suporte (SVM)"}

<!--en:158c57bf-->
[Duais Resolvidos: SVM]{.kicker}

<!--en:f2f8fe4e-->
Para dados linearmente separáveis $\{(\mathbf{x}_i, y_i)\}_{i=1}^n$ com $y_i \in \{\pm 1\}$, a SVM de margem rígida maximiza a margem geométrica $2/\|\mathbf{w}\|_2$ resolvendo o programa quadrático convexo:

<!--en:57672f7c-->
- **Formando e minimizando o lagrangiano ($\alpha_i \ge 0$):**
  $$\mathcal{L}(\mathbf{w}, b, \boldsymbol{\alpha}) = \tfrac12\|\mathbf{w}\|_2^2 + \sum_{i=1}^n \alpha_i\big(1 - y_i(\mathbf{w}^\top\mathbf{x}_i + b)\big)$$
  1. **Minimizar em $b$:** $\partial_b\mathcal{L} = -\sum_{i=1}^n \alpha_i y_i = 0$ (caso contrário, $\inf_b \mathcal{L} = -\infty$).
  2. **Minimizar em $\mathbf{w}$:** $\nabla_{\mathbf{w}}\mathcal{L} = \mathbf{w} - \sum_{i=1}^n \alpha_i y_i \mathbf{x}_i = \mathbf{0} \implies \mathbf{w}^\star = \sum_{i=1}^n \alpha_i^\star y_i \mathbf{x}_i$.

<!--en:c1d32d3d-->
::: {.slide title="Vetores de Suporte e o Truque do Kernel"}

<!--en:158c57bf-2-->
[Duais Resolvidos: SVM]{.kicker}

<!--en:3b063b7b-->
Substituir $\mathbf{w}^\star = \sum_i \alpha_i^\star y_i \mathbf{x}_i$ e $\sum_i \alpha_i y_i = 0$ em $\mathcal{L}$ resulta no **dual da SVM**:

<!--en:3d50d0bf-->
- **Esparsidade em vetores de suporte:** por folga complementar, $\alpha_i^\star > 0$ apenas para pontos ativos sobre a margem $y_i(\mathbf{w}^{\star\top}\mathbf{x}_i + b^\star) = 1$.

<!--en:f780dc02-->
- **Truque do kernel:** treinamento e predição dependem de $\mathbf{x}_i$ exclusivamente por meio de produtos internos $\mathbf{x}_i^\top\mathbf{x}_j \mapsto k(\mathbf{x}_i, \mathbf{x}_j)$.

<!--en:3207b5fb-->
::: {.slide title="Resolvendo o Dual da SVM via Subida de Gradiente Projetada"}

<!--en:158c57bf-3-->
[Duais Resolvidos: SVM]{.kicker}

<!--en:0ed65246-->
Incorporar o deslocamento $b$ em $\tilde{\mathbf{w}} = (\mathbf{w}, b)$ com $\tilde{\mathbf{x}}_i = (\mathbf{x}_i, 1)$ transforma o dual em $\max_{\boldsymbol{\alpha} \succeq \mathbf{0}}\big(\mathbf{1}^\top\boldsymbol{\alpha} - \tfrac12\boldsymbol{\alpha}^\top\mathbf{Q}\boldsymbol{\alpha}\big)$ sobre o ortante não negativo, resolvido via subida de gradiente projetada:

<!--en:b00c4e70-->
- Todos os $4$ multiplicadores positivos ficam na margem $1.0000$, e $p^\star = d^\star = 41/98 \approx 0.418367$ com lacuna $10^{-16}$.

<!--en:c10b61ee-->
::: {.slide title="Alocação de Potência por Enchimento de Água entre Canais"}

<!--en:bc8a5ac0-->
[Duais Resolvidos: Enchimento de Água]{.kicker}

<!--en:c11bcb6d-->
Divida a potência total $P > 0$ entre $n$ canais com pisos de ruído $N_i > 0$ para maximizar a capacidade total de Shannon:

<!--en:c63d1530-->
- **Estacionariedade KKT:** com multiplicador $\nu$ em $\sum_i P_i = P$ e $\lambda_i \ge 0$ em $-P_i \le 0$ ($\lambda_i P_i = 0$), a estacionariedade exige $\frac{1}{N_i + P_i} = \nu - \lambda_i$.

<!--en:d9cce500-->
- **Nível uniforme de água $\theta = 1/\nu^\star$:** canais ativos preenchem até $\theta$ ($P_i^\star = \max(\theta - N_i,\, 0)$), em que $\theta$ resolve:
  $$\sum_{i=1}^n \max(\theta - N_i,\, 0) = P$$

<!--en:142662f4-->
::: {.slide title="Verificando o Enchimento de Água e Seu Preço-Sombra"}

<!--en:bc8a5ac0-2-->
[Duais Resolvidos: Enchimento de Água]{.kicker}

<!--en:325c41bb-->
Com pisos de ruído $\mathbf{N} = (0.1, 0.4, 0.8, 1.6, 2.5)$ e orçamento total $P = 3.0$, a bisseção encontra o nível de água $\theta$ e verifica que o multiplicador de Lagrange $\nu^\star = 1/\theta$ coincide com a capacidade marginal $\mathrm{d}U^\star / \mathrm{d}P$:

<!--en:3292990f-->
- Os três canais mais silenciosos preenchem até $N_i + P_i^\star = \theta = 1.433333$, os dois canais ruidosos ($N_i > \theta$) permanecem secos ($P_4^\star = P_5^\star = 0$) e $\nu^\star = 1/\theta = 0.697674$ coincide com $\mathrm{d}U^\star/\mathrm{d}P$ até seis dígitos.

<!--en:23951907-->
::: {.slide title="Quando a Dualidade Forte Falha: Uma Lacuna de Dualidade Explícita"}

<!--en:87f9b99b-->
[Dualidade Não Convexa]{.kicker}

<!--en:70c8d4fc-->
Para ver por que a convexidade é necessária para a dualidade forte, minimize o objetivo *côncavo* $f(x) = -x^2$ sobre $\mathcal{D} = [0, 1]$ sujeito a $g(x) = x - \tfrac12 \le 0$ ($p^\star = f(\tfrac12) = -\tfrac14$):

<!--en:e61145f4-->
- Mesmo sendo $x = 1/4$ estritamente viável ($g(1/4) = -1/4 < 0$), a não convexidade deixa uma lacuna de dualidade estrita $p^\star - d^\star = 1/4$.

<!--en:72a18dda-->
::: {.slide title="Teste de Conceitos: Cotas Duais, Preços e Níveis de Água"}

<!--en:26a317d8-->
[Teste de Conceitos]{.kicker}

<!--en:aad51b96-->
Teste sua compreensão sobre certificados duais, preços-sombra e enchimento de água:

<!--en:24bd50c0-->
1. No problema de corte no disco ($p^\star = 8$), um resolvedor para em um ponto viável com $f(\mathbf{x}) = 8.01$. Sem encontrar $\lambda^\star = 4$, que cota de subotimalidade o multiplicador não otimizado $\lambda = 3$ ($q(3) = 7.875$) certifica?

<!--en:fa0e6d78-->
2. Cortar $(3, 4)$ no disco unitário ($\tfrac12(\|\mathbf{x}\|^2 - 1) \le 0$) tem $p^\star(0) = 8$ e multiplicador ótimo $\lambda^\star = 4$. Se relaxarmos a restrição por $u = \tfrac12$ (ampliando o disco para o raio $r = \sqrt{2}$), que cota inferior sobre $p^\star(\tfrac12)$ o preço-sombra garante, e como ela se compara ao valor verdadeiro de $p^\star(\tfrac12)$?

<!--en:4a34f4e3-->
3. No enchimento de água com pisos de ruído $(0.1, 0.4, 0.8, 1.6, 2.5)$, como calculamos à mão o nível exato de água $\theta = 1.433333$ para $P = 3$?

<!--en:e41de942-->
**Respostas:** **(1)** A dualidade fraca garante $p^\star \ge q(3) = 7.875$, certificando imediatamente que $f(\mathbf{x}) - p^\star \le 8.01 - 7.875 = \mathbf{0.135}$. **(2)** A cota global de sensibilidade garante $p^\star(\tfrac12) \ge p^\star(0) - \lambda^\star u = 8 - 4(\tfrac12) = \mathbf{6.00}$. O novo ótimo exato é $\tfrac12(5 - \sqrt{2})^2 \approx \mathbf{6.43} > 6.00$. **(3)** Supondo que os $3$ canais mais silenciosos estejam ativos, $\sum_{i=1}^3(\theta - N_i) = 3\theta - (0.1 + 0.4 + 0.8) = 3 \implies 3\theta = 4.3 \implies \theta = \mathbf{4.3/3 \approx 1.4333}$, o que é consistente pois $0.8 < 1.4333 < 1.6$.

<!--en:2c677b90-->
::: {.slide title="Resumo: Dualidade Lagrangiana e Conjugadas"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:ac4e390e-->
| Conceito / teorema | Enunciado matemático | Hipóteses exigidas | Significado prático |

<!--en:3f9e48a0-->
| **Dual de Lagrange $q(\boldsymbol{\lambda}, \boldsymbol{\nu})$** | $\inf_{\mathbf{x} \in \mathcal{D}}\big(f(\mathbf{x}) + \sum_i \lambda_i g_i(\mathbf{x}) + \sum_j \nu_j h_j(\mathbf{x})\big)$ | Nenhuma | Sempre côncava em $(\boldsymbol{\lambda}, \boldsymbol{\nu})$ mesmo para primal não convexo |

<!--en:8503bd9b-->
| **Dualidade fraca** | $d^\star = \sup_{\boldsymbol{\lambda} \succeq \mathbf{0}, \boldsymbol{\nu}} q(\boldsymbol{\lambda}, \boldsymbol{\nu}) \le p^\star$ | Nenhuma | Qualquer par dual-viável $(\boldsymbol{\lambda}, \boldsymbol{\nu})$ certifica uma cota inferior sobre $p^\star$ |

<!--en:32eadba3-->
| **Dualidade forte (Slater)** | $d^\star = p^\star$ e ponto de sela de $\mathcal{L}$ | Primal convexo + interior estrito $\bar{\mathbf{x}}$ | Lacuna de dualidade nula; condições KKT são necessárias e suficientes |

<!--en:f2c8c8ba-->
| **Preços-sombra** | $p^\star(\mathbf{u}, \mathbf{v}) \ge p^\star(\mathbf{0}, \mathbf{0}) - \boldsymbol{\lambda}^{\star\top}\mathbf{u} - \boldsymbol{\nu}^{\star\top}\mathbf{v}$ | Dualidade forte ($d^\star = p^\star$) | $\lambda_i^\star = -\partial p^\star/\partial u_i$; iguala decaimento de pesos a um orçamento de norma |

<!--en:25c79312-->
| **Conjugada de Fenchel $f^*(\mathbf{y})$** | $\sup_{\mathbf{x}}(\mathbf{y}^\top\mathbf{x} - f(\mathbf{x}))$; $\mathbf{y}^\top\mathbf{x} \le f(\mathbf{x}) + f^*(\mathbf{y})$ | $f^{**} = f$ se própria, fechada e convexa | Dual com restrição linear é $-f^*(-\mathbf{A}^\top\boldsymbol{\lambda}) - \mathbf{b}^\top\boldsymbol{\lambda}$; $\mathrm{lse}^* = -H$ |
