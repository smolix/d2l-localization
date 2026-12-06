<!--en:2867bcfd-->
# Otimização com Restrições

<!--en:0e94fa30-->
Até este ponto, cada parâmetro que otimizamos estava livre para assumir qualquer valor real, de modo que encontrar um mínimo significava procurar um ponto em que o gradiente se anula. Muitas grandezas no aprendizado profundo não têm essa liberdade. Os pesos de atenção devem ser não negativos e somar um, o corte de gradiente limita a norma de uma atualização a um limiar, um orçamento de norma restringe o tamanho de um vetor de pesos e uma máquina de vetores de suporte exige que cada margem de treinamento seja pelo menos um. Quando as variáveis precisam permanecer dentro de um conjunto viável, o gradiente raramente se anula no ótimo, e o teste de gradiente nulo das seções anteriores deixa de funcionar. Como reconhecemos um ponto ótimo sob restrições e como o calculamos?

<!--en:40c9fac7-->
O corte de gradiente oferece o exemplo concreto mais simples. Suponha que queiramos limitar o vetor $\mathbf{y} = (3, 4)$ de modo que sua norma seja no máximo $1$. Reescaloná-lo para comprimento unitário retorna $(0.6, 0.8)$, que é o ponto do disco unitário mais próximo de $\mathbf{y}$. Em outras palavras, $(0.6, 0.8)$ minimiza a distância quadrática $f(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{y}\|^2$ sobre o disco $\|\mathbf{x}\| \le 1$, atingindo o valor ótimo $f = 8$. Ainda assim, o gradiente nesse ponto é $(-2.4, -3.2)$, longe de ser zero. O que torna $(0.6, 0.8)$ ótimo é que nenhuma direção *permitida* reduz $f$: todo movimento que mantém $\|\mathbf{x}\| \le 1$ ou aumenta $f$ ou a deixa inalterada em primeira ordem. Para lidar com problemas assim, precisamos tanto de um substituto para a condição de gradiente nulo quanto de um substituto para a descida de gradiente simples, que por conta própria sairia diretamente do conjunto viável.

<!--en:e2aca00f-->
O substituto para “o gradiente é zero” introduz um escalar por restrição, chamado de seu *multiplicador*, que mede com que intensidade o ótimo pressiona essa restrição. Em $(0.6, 0.8)$, a fronteira empurra de volta com intensidade $4$ ao longo da normal externa, de modo que $(-2.4, -3.2) + 4\,(0.6, 0.8) = \mathbf{0}$. Os multiplicadores fornecem as condições de otimalidade de primeira ordem: a condição de Lagrange para restrições de igualdade e as condições de Karush–Kuhn–Tucker (KKT) para desigualdades. Enquanto isso, a projeção que levou $(3, 4)$ a $(0.6, 0.8)$ sugere um algoritmo direto: dar um passo de gradiente comum e depois projetar de volta para o ponto viável mais próximo. E quando uma fronteira rígida é substituída por uma penalidade com quina, como a penalidade de valor absoluto que o lasso impõe a cada peso, a projeção generaliza-se para um *passo proximal*, que leva pesos pequenos a zeros exatos. Ao longo de toda a seção, a convexidade (veja a :numref:`sec_mdl-convexity`) é o que transforma essas condições em garantias de otimalidade global e assegura que nossos algoritmos convirjam.

<!--en:c13c2743-->
Três ideias conduzem a seção: as condições KKT e sua suficiência para problemas convexos, a desigualdade do ângulo obtuso que caracteriza uma projeção e a limiarização suave.

<!--en:44420906-->
## Restrições de Igualdade e Multiplicadores de Lagrange

<!--en:4d911d1c-->
### Tangência e a Condição de Lagrange

<!--en:22daf9e8-->
Restrições de igualdade são mais simples do que desigualdades; por isso, comecemos substituindo o disco sólido do exemplo de corte por sua fronteira: minimizar $f(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{y}\|^2$ com $\mathbf{y} = (3, 4)$ sobre o círculo unitário, escrito como $h(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|^2 - 1) = 0$. De forma mais geral, queremos minimizar uma função objetivo diferenciável $f : \mathbb{R}^n \to \mathbb{R}$ sujeita a uma única restrição de igualdade,

<!--en:e4132a97-->
Como o conjunto viável é uma superfície (uma curva em duas dimensões) em vez de uma região de dimensão plena, todo movimento viável deve permanecer sobre essa superfície.

<!--en:2cdfffbb-->
A :numref:`fig_mdl-opt-lagrange-tangency` ilustra a assinatura geométrica de um ótimo. Suponha que estejamos em um ponto viável onde uma curva de nível de $f$ *cruza* o círculo. Então $\nabla f$ tem uma componente não nula ao longo do círculo, de modo que deslizar pelo círculo no sentido oposto a essa componente reduz $f$ sem sair do conjunto viável. Tal ponto não pode ser ótimo. Um ótimo só pode ocorrer onde a curva de nível é *tangente* ao círculo, fazendo com que todo movimento ao longo do círculo deixe $f$ inalterada em primeira ordem. Como curvas tangentes compartilham vetores normais paralelos, $\nabla f$ deve ser um múltiplo escalar de $\nabla h$ no ótimo.

<!--en:c119099e-->
![Minimizando $f=\tfrac12\|\mathbf{x}-\mathbf{y}\|^2$ com $\mathbf{y}=(3,4)$ no círculo unitário $h(\mathbf{x})=0$. Onde uma curva de nível cruza o círculo, $\nabla f$ tem uma componente ao longo da restrição, fornecendo uma direção viável de descida. Em $\mathbf{x}^\star=(0.6,0.8)$, a curva de nível é tangente ao círculo e $\nabla f=-4\,\nabla h$. O antípoda $(-0.6,-0.8)$ também satisfaz a condição de tangência, com $\nu=-6$, e é o máximo.](../img/mdl-opt-lagrange-tangency.svg)

<!--en:00542f2e-->
**Proposição (condição de Lagrange).** *Seja $\mathbf{x}^\star$ um mínimo local de $f$ em $\{\mathbf{x} : h(\mathbf{x}) = 0\}$. Suponha que $f$ seja diferenciável em $\mathbf{x}^\star$, que $h$ seja continuamente diferenciável perto de $\mathbf{x}^\star$ e que $\nabla h(\mathbf{x}^\star) \neq \mathbf{0}$. Então existe um único escalar $\nu^\star$, o **multiplicador de Lagrange**, tal que*

<!--en:a8e53cd0-->
Em palavras, o gradiente da função objetivo é equilibrado por um múltiplo do vetor normal da restrição. Essa é a mesma condição de Lagrange demonstrada na :numref:`subsec_mdl-lagrange`, em que a restrição é escrita como $g(\mathbf{x}) = c$ e a condição como $\nabla f = \mu\,\nabla g$. Definir $h = g - c$ e $\nu = -\mu$ reconcilia as duas formas; usamos o sinal de mais aqui porque ele coincide com o sinal do lagrangiano introduzido a seguir.

<!--en:8c81616a-->
Verificando o ponto de tangência $(0.6, 0.8)$ na :numref:`fig_mdl-opt-lagrange-tangency`, temos $\nabla f = \mathbf{x} - \mathbf{y} = (-2.4, -3.2)$ e $\nabla h = \mathbf{x} = (0.6, 0.8)$. Os dois vetores são de fato paralelos, com $\nabla f = -4\,\nabla h$, o que fornece $\nu^\star = 4$.

<!--en:45f64196-->
A hipótese $\nabla h(\mathbf{x}^\star) \neq \mathbf{0}$ é nosso primeiro exemplo de uma **qualificação de restrições**, e ela é essencial, não um mero detalhe técnico. Considere minimizar $f(\mathbf{x}) = x_1$ sujeito a $h(\mathbf{x}) = x_1^2 + x_2^2 = 0$. O conjunto viável consiste em um único ponto $\mathbf{0}$, que é automaticamente o mínimo. Contudo, $\nabla f(\mathbf{0}) = (1, 0)$ enquanto $\nabla h(\mathbf{0}) = \mathbf{0}$, de modo que nenhum multiplicador $\nu^\star$ pode satisfazer a :eqref:`eq_mdl-opt-lagrange-condition`. Como o conjunto viável colapsou para um único ponto sem direções tangentes, o argumento de tangência não tem onde se apoiar.

<!--en:9cb507a0-->
### O Lagrangiano

<!--en:075d0b3e-->
Observe que temos duas incógnitas, $\mathbf{x}$ e $\nu$, e dois requisitos: gradientes paralelos e viabilidade. Ambos os requisitos podem ser reunidos na estacionariedade de uma única função de $(\mathbf{x}, \nu)$, chamada de **lagrangiano**, que soma à função objetivo a restrição ponderada por seu multiplicador:

<!--en:d2e34577-->
Igualar todas as derivadas parciais de $\mathcal{L}$ a zero resulta em

<!--en:0e95aa19-->
recuperando a :eqref:`eq_mdl-opt-lagrange-condition` e a restrição de igualdade conjuntamente. Desse modo, um problema de otimização com restrições em $\mathbf{x}$ torna-se um problema de estacionariedade sem restrições em $(\mathbf{x}, \nu)$.

<!--en:150fe69f-->
Vamos resolver o problema do círculo unitário usando o lagrangiano. A estacionariedade em relação a $\mathbf{x}$ fornece $\nabla_{\mathbf{x}}\mathcal{L} = (\mathbf{x} - \mathbf{y}) + \nu\mathbf{x} = \mathbf{0}$, de modo que $\mathbf{x} = \mathbf{y}/(1 + \nu)$ deve estar sobre a reta que passa pela origem e por $\mathbf{y}$. Impor a viabilidade, $\|\mathbf{x}\| = 1$, exige então $|1 + \nu| = \|\mathbf{y}\| = 5$, o que produz duas soluções:

<!--en:ee3fa255-->
* $\nu = 4$: $\mathbf{x} = (0.6, 0.8)$, à distância $4$ de $\mathbf{y}$, com $f = 8$;

<!--en:8446d07f-->
* $\nu = -6$: $\mathbf{x} = (-0.6, -0.8)$, à distância $6$ de $\mathbf{y}$, com $f = 18$.

<!--en:d9631d07-->
A segunda solução é o ponto do círculo *mais distante* de $\mathbf{y}$. Isso destaca uma ressalva importante: a condição de Lagrange é necessária, mas não suficiente, pois vale em todo ponto estacionário de $f$ ao longo da superfície, incluindo máximos e pontos de sela. Aqui o sinal do multiplicador distingue o mínimo do máximo. Quando passarmos para restrições de desigualdade na próxima subseção, as condições KKT transformarão esse sinal em uma regra geral.

<!--en:6b4aea98-->
Quando há múltiplas restrições de igualdade $h_j(\mathbf{x}) = 0$ para $j = 1, \ldots, p$, cada restrição recebe seu próprio multiplicador e o lagrangiano torna-se $\mathcal{L} = f + \sum_j \nu_j h_j$. Desde que os gradientes das restrições $\nabla h_j(\mathbf{x}^\star)$ sejam linearmente independentes, o mesmo raciocínio mostra que $\nabla f(\mathbf{x}^\star)$ pertence ao *subespaço gerado* pelas normais das restrições, isto é, o gradiente da função objetivo é equilibrado por uma combinação linear dos gradientes das restrições.

<!--en:290942e6-->
### O Ponto Mais Próximo em um Hiperplano

<!--en:a7816eb9-->
O problema com restrições mais simples envolvendo uma restrição linear pede o ponto de um hiperplano mais próximo da origem: minimizar $f(\mathbf{x}) = \tfrac12\|\mathbf{x}\|^2$ sujeito a $h(\mathbf{x}) = \mathbf{a}^\top\mathbf{x} - b = 0$. Igualar a zero o gradiente de $\mathcal{L} = \tfrac12\|\mathbf{x}\|^2 + \nu(\mathbf{a}^\top\mathbf{x} - b)$ fornece $\mathbf{x} + \nu\mathbf{a} = \mathbf{0}$, de modo que o ponto mais próximo deve estar ao longo do vetor normal $\mathbf{a}$. Substituir $\mathbf{x} = -\nu\mathbf{a}$ na restrição resulta em $-\nu\|\mathbf{a}\|^2 = b$, o que fixa $\nu^\star = -b/\|\mathbf{a}\|^2$. A solução e o valor ótimo são, portanto,

<!--en:904be79b-->
Geometricamente, o ponto mais próximo fica à distância $b/\|\mathbf{a}\|$ ao longo da normal unitária $\mathbf{a}/\|\mathbf{a}\|$, coincidindo com a fórmula de projeção da :numref:`sec_mdl-geometry-linear-algebraic-ops`.

<!--en:d86f540d-->
Para $\mathbf{a} = (3, 4)$ e $b = 5$, chegamos mais uma vez a $(0.6, 0.8)$, desta vez com $\nu^\star = -0.2$ e $p^\star = \tfrac12$: a reta $3x_1 + 4x_2 = 5$ é tangente ao círculo unitário em $(0.6, 0.8)$. Note que o multiplicador é mais do que um auxiliar algébrico. Se deslocarmos $b$ de $5$ para $5.1$, afastando ligeiramente a reta da origem, o valor ótimo sobe cerca de $0.02 = -\nu^\star \cdot 0.1$. Como a :numref:`subsec_mdl-shadow-prices` mostrará em total generalidade, é isso que um multiplicador sempre mede: a sensibilidade do valor ótimo ao deslocamento de sua restrição.

<!--en:845d66e9-->
## Restrições de Desigualdade e as Condições KKT

<!--en:6d439bac-->
### Restrições Ativas e Inativas

<!--en:a58f414a-->
A maioria das restrições em aprendizado de máquina é unilateral: uma norma deve ser no máximo $r$, uma probabilidade pelo menos $0$ ou um orçamento de recursos não pode ser excedido. Escrevemos restrições de desigualdade na forma padrão

<!--en:a2168a9b-->
de modo que cada $g_i$ seja negativa estritamente no interior de sua região e nula ao longo de sua fronteira. Em uma solução $\mathbf{x}^\star$, cada desigualdade cai em um de dois regimes. Se $g_i(\mathbf{x}^\star) < 0$, a restrição está **inativa**: a solução encontra-se estritamente dentro da região, de modo que localmente a restrição não tem efeito. Se $g_i(\mathbf{x}^\star) = 0$, a restrição está **ativa**: a solução fica exatamente sobre a fronteira, onde a desigualdade atua como uma igualdade.

<!--en:a34f5462-->
O corte de gradiente ilustra ambos os regimes com clareza. Suponha que projetemos um vetor $\mathbf{y}$ na bola euclidiana de raio $r$ minimizando $f(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{y}\|^2$ sujeito a $g(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|^2 - r^2) \le 0$. Introduzindo um multiplicador $\lambda$, a estacionariedade de $f + \lambda g$ fornece $(\mathbf{x} - \mathbf{y}) + \lambda\mathbf{x} = \mathbf{0}$, de modo que $\mathbf{x} = \mathbf{y}/(1 + \lambda)$ é sempre um reescalonamento radial de $\mathbf{y}$. Qual regime se aplica depende de $\|\mathbf{y}\|$:

<!--en:9c6e1853-->
* Se $\|\mathbf{y}\| \le r$, então $\mathbf{y}$ já é viável e minimiza $f$ diretamente. A restrição está inativa, $\lambda^\star = 0$ e $\mathbf{x}^\star = \mathbf{y}$; por exemplo, $\mathbf{y} = (0.3, 0.4)$ com $r = 1$ permanece intocado.

<!--en:4e5d4527-->
* Se $\|\mathbf{y}\| > r$, nenhum ponto interior pode ser ótimo, pois qualquer mínimo interior teria de ser um mínimo irrestrito de $f$, e o único mínimo irrestrito é o ponto inviável $\mathbf{y}$. A restrição deve, portanto, estar ativa, e $\|\mathbf{x}^\star\| = r$ força $\lambda^\star = \|\mathbf{y}\|/r - 1 > 0$. Para $\mathbf{y} = (3, 4)$ e $r = 1$, obtemos $\lambda^\star = 4$, $\mathbf{x}^\star = (0.6, 0.8)$ e $p^\star = \tfrac12 \cdot 4^2 = 8$.

<!--en:85e5d559-->
Ambos os casos se resumem a uma única fórmula,

<!--en:7b0983c6-->
que mantém intactos os vetores curtos e reescalona os longos para norma $r$. Aplicado a um vetor de gradiente, isso é o *corte de gradiente* :cite:`Pascanu.Mikolov.Bengio.2013`. Em código, a divisão em casos torna-se um único `max`, e podemos verificar diretamente que, no ponto limitado, o gradiente de $f$ é cancelado por $\lambda^\star$ vezes o gradiente da restrição $\nabla g(\mathbf{x}) = \mathbf{x}$.

<!--en:84fda57e-->
A estacionariedade se mantém mesmo que $\nabla f$ esteja longe de zero: o gradiente da função objetivo $(-2.4, -3.2)$ e o empurrão da fronteira $(2.4, 3.2)$ somam zero, com o multiplicador $\lambda^\star = 4$ dando a razão entre seus comprimentos.

<!--en:c8995615-->
Observe o significado geométrico do sinal do multiplicador. Como $g(\mathbf{x})$ cresce à medida que saímos da bola, seu gradiente $\nabla g = \mathbf{x}$ aponta para fora. A estacionariedade escrita como $-\nabla f = \lambda\nabla g$ com $\lambda > 0$ diz que a direção de descida $-\nabla f$ puxa para fora, enquanto a parede da fronteira empurra de volta. Se $-\nabla f$ apontasse para dentro, poderíamos dar um passo para o interior da bola e reduzir $f$, de modo que o ponto não poderia ser ótimo. Um multiplicador negativo fica, portanto, descartado: $\lambda = -6$ selecionaria o ponto distante $(-0.6, -0.8)$ sobre o círculo, que é um máximo em vez de um mínimo sobre o disco. Diferentemente de uma restrição de igualdade, uma parede de desigualdade empurra em apenas um sentido.

<!--en:1430fa5b-->
### As Condições de Karush–Kuhn–Tucker

<!--en:3d991241-->
Combinar restrições de desigualdade e de igualdade fornece o problema geral de otimização

<!--en:cd35ba8a-->
Seu **lagrangiano** atribui um multiplicador a cada restrição, exigindo-se que os multiplicadores de desigualdade sejam não negativos:

<!--en:06da237d-->
Em qualquer mínimo local $\mathbf{x}^\star$ em que valha uma qualificação de restrições (especificaremos quais na próxima subseção), existem multiplicadores que satisfazem as quatro **condições de Karush–Kuhn–Tucker (KKT)** :cite:`Karush.1939,Kuhn.Tucker.1951`:

<!--en:abfae1b8-->
Já vimos as três primeiras condições em nossos exemplos: um equilíbrio de gradientes, o cumprimento das próprias restrições e a restrição unilateral de sinal nos multiplicadores de desigualdade. A quarta, a **folga complementar**, estabelece que para cada $i$ pelo menos um entre $\lambda_i^\star$ e $g_i(\mathbf{x}^\star)$ deve se anular. Consequentemente, toda restrição inativa ($g_i(\mathbf{x}^\star) < 0$) recebe automaticamente $\lambda_i^\star = 0$ e desaparece da equação de estacionariedade. Tenha em mente uma assimetria sutil: um multiplicador positivo garante que a restrição está ativa, mas uma restrição ativa ainda pode ter $\lambda_i^\star = 0$ se tocar $\mathbf{x}^\star$ sem exercer força alguma. No exemplo de projeção na bola, a folga complementar codifica exatamente a divisão de casos que fizemos à mão, e em $(0.6, 0.8)$ temos $\lambda^\star g(\mathbf{x}^\star) = 4 \cdot 0 = 0$.

<!--en:bbd23a40-->
A :numref:`fig_mdl-opt-kkt-active-set` mostra conjuntamente a geometria da estacionariedade e da viabilidade dual. No ótimo, a direção de descida $-\nabla f$ deve ser uma combinação linear não negativa das normais externas das restrições ativas. De forma equivalente, $-\nabla f$ pertence ao cone gerado por essas normais externas (o *cone normal*), enquanto as restrições inativas não contribuem com nada.

<!--en:426e7ac3-->
![Geometria das condições KKT em uma região viável definida por duas restrições de desigualdade. Em (a), uma restrição está ativa em $\mathbf{x}^\star$ e a outra está inativa: $-\nabla f$ alinha-se com a normal externa ativa com $\lambda_1 > 0$, enquanto $\lambda_2 = 0$. Em (b), ambas as restrições estão ativas em um vértice, de modo que $-\nabla f$ deve pertencer ao cone normal sombreado gerado por ambas as normais externas. Os arcos laranja mostram curvas de nível de $f$ em torno de seu minimizador irrestrito (+).](../img/mdl-opt-kkt-active-set.svg)

<!--en:98f28c69-->
Assim como a condição de Lagrange, as condições KKT são condições de primeira ordem e não são suficientes por si sós. Considere minimizar $f(x) = -x^2$ em $[-1, 1]$, escrito como $x - 1 \le 0$ e $-1 - x \le 0$. Em $x = 0$, o gradiente se anula, ambas as restrições estão inativas e igualar os dois multiplicadores a zero satisfaz todas as quatro condições KKT — contudo, $x = 0$ é o *máximo*. Os verdadeiros mínimos $x = \pm 1$ também são pontos KKT, cada um com multiplicador $2$ em sua restrição de fronteira ativa.

<!--en:3ee3f851-->
### Qualificações de Restrições e Suficiência

<!--en:7a5416b2-->
Isso deixa duas perguntas complementares. Primeiro, quando um mínimo local tem a *garantia* de satisfazer as condições KKT? Segundo, quando um ponto KKT tem a *garantia* de ser um mínimo?

<!--en:166c0f5e-->
Para a primeira pergunta, a resposta é paralela ao caso de igualdade: um mínimo deve satisfazer as condições KKT sempre que valer uma qualificação de restrições. A condição geral mais comum é a *qualificação de restrições por independência linear* (LICQ). Suponha que $\mathbf{x}^\star$ seja um mínimo local da :eqref:`eq_mdl-opt-standard-problem` com $f$, $g_i$ e $h_j$ continuamente diferenciáveis. Se os gradientes de todas as restrições de desigualdade ativas juntamente com os gradientes de todas as restrições de igualdade, $\{\nabla g_i(\mathbf{x}^\star) : g_i(\mathbf{x}^\star) = 0\} \cup \{\nabla h_j(\mathbf{x}^\star) : j = 1, \ldots, p\}$, forem linearmente independentes, então a existência de multiplicadores que satisfazem a :eqref:`eq_mdl-opt-kkt` é garantida (:citet:`Nocedal.Wright.2006`, capítulo 12). A LICQ generaliza diretamente $\nabla h(\mathbf{x}^\star) \neq \mathbf{0}$, e o Exercício :exref:`ex_mdl-constrained-degenerate-constraints` ilustra o que pode dar errado quando ela falha.

<!--en:98df1be5-->
Para problemas convexos, há uma verificação muito mais simples que exige encontrar apenas um único ponto viável, em vez de inspecionar gradientes na solução desconhecida. Dizemos que o problema da :eqref:`eq_mdl-opt-standard-problem` é *convexo* quando $f$ e cada $g_i$ são convexas e cada $h_j$ é afim. Um problema convexo satisfaz a **condição de Slater** :cite:`Slater.1950` se existir um ponto $\bar{\mathbf{x}}$ tal que

<!--en:4aad0c89-->
Em termos simples, $\bar{\mathbf{x}}$ deve ser viável e estar estritamente no interior de toda restrição de desigualdade curva; se todas as restrições forem afins, a mera viabilidade já satisfaz a condição de Slater. (Quando $f$ ou alguma $g_i$ está definida apenas em um subconjunto de $\mathbb{R}^n$, o que não ocorrerá aqui, $\bar{\mathbf{x}}$ também deve pertencer ao interior relativo desse domínio.) Para a bola euclidiana, $\bar{\mathbf{x}} = \mathbf{0}$ funciona de imediato porque $g(\mathbf{0}) = -r^2/2 < 0$. Sempre que a condição de Slater vale para um problema convexo com $f$ e $g_i$ diferenciáveis, todo mínimo é um ponto KKT :cite:`Boyd.Vandenberghe.2004`. A razão mais profunda é a dualidade forte, que a :numref:`subsec_mdl-strong-duality` deduz exatamente a partir da mesma condição.

<!--en:aa6929d5-->
A convexidade também resolve a segunda pergunta, fornecendo o resultado mais útil de toda esta seção.

<!--en:e34b34f1-->
**Proposição (suficiência das condições KKT sob convexidade).** *No problema da :eqref:`eq_mdl-opt-standard-problem`, sejam $f$ e cada $g_i$ convexas e diferenciáveis e cada $h_j$ afim. Se $(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ satisfaz as condições KKT da :eqref:`eq_mdl-opt-kkt`, então $\mathbf{x}^\star$ é um mínimo global.*

<!--en:5342166d-->
**Demonstração.** Defina $\varphi(\mathbf{x}) = \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$. Como $\lambda_i^\star \ge 0$, $\varphi$ é uma combinação não negativa de funções convexas somada a termos afins, logo $\varphi$ é convexa. A estacionariedade diz que $\nabla\varphi(\mathbf{x}^\star) = \mathbf{0}$, o que significa que $\mathbf{x}^\star$ é um minimizador *global* de $\varphi$ em todo $\mathbb{R}^n$. Agora escolha qualquer $\mathbf{x}$ viável. Como $\lambda_i^\star \ge 0$, $g_i(\mathbf{x}) \le 0$ e $h_j(\mathbf{x}) = 0$, temos

<!--en:9c7ce807-->
em que a igualdade final decorre da folga complementar ($\sum_i \lambda_i^\star g_i(\mathbf{x}^\star) = 0$) e da viabilidade primal ($h_j(\mathbf{x}^\star) = 0$). $\blacksquare$

<!--en:5fe45b2c-->
Note um princípio mais amplo embutido nessa demonstração curta. Para *quaisquer* multiplicadores fixos com $\boldsymbol{\lambda} \ge 0$, a primeira desigualdade vale para todo $\mathbf{x}$ viável, de modo que minimizar o lagrangiano em relação a $\mathbf{x}$ sempre fornece uma cota inferior para o ótimo com restrições; nos multiplicadores KKT, essa cota inferior é exata. A :numref:`sec_mdl-lagrangian-duality` constrói toda a teoria da dualidade a partir dessa observação. Para problemas convexos, portanto, as condições KKT são sempre suficientes — e sob a condição de Slater também são necessárias, caracterizando completamente os mínimos globais.

<!--en:1763ee2b-->
## Projeções e Descida de Gradiente Projetada

<!--en:bf130831-->
As condições KKT nos dizem como *reconhecer* um ótimo e, para restrições simples, permitem determiná-lo à mão. Para *calcular* soluções de forma mais geral, combinamos a descida de gradiente com a operação de ponto viável mais próximo: damos um passo de gradiente padrão e, sempre que ele sair do conjunto viável, projetamos o resultado de volta para dentro.

<!--en:84098937-->
### Projeção em um Conjunto Convexo

<!--en:8c34800f-->
Para um conjunto convexo fechado não vazio $C \subseteq \mathbb{R}^n$, a **projeção** de um ponto $\mathbf{y}$ em $C$ é o único ponto de $C$ mais próximo de $\mathbf{y}$,

<!--en:a4eeda9a-->
Por que sempre existe um único minimizador? Porque podemos intersectar $C$ com uma grande bola fechada centrada em $\mathbf{y}$ sem excluir o ótimo; essa interseção é fechada e limitada (portanto compacta), de modo que a função objetivo contínua atinge seu mínimo ali. A convexidade estrita da distância quadrática elimina empates, tornando $\Pi_C$ uma aplicação bem definida.

<!--en:78c5d641-->
Já calculamos duas projeções em forma fechada: em um hiperplano (o problema do ponto mais próximo) e em uma bola (a fórmula de corte). A projeção em um semiespaço $\{\mathbf{x} : \mathbf{a}^\top\mathbf{x} \ge b\}$ decorre imediatamente da fórmula do hiperplano. Se $\mathbf{y}$ já satisfaz a desigualdade, mantemo-lo intacto; se a viola, movemo-nos diretamente ao longo de $\mathbf{a}$ até o hiperplano de fronteira:

<!--en:a472c276-->
Projeções em conjuntos convexos fechados obedecem a uma caracterização geométrica notavelmente limpa. Seja $\hat{\mathbf{x}} = \Pi_C(\mathbf{y})$ o minimizador de $\tfrac12\|\mathbf{x} - \mathbf{y}\|^2$ em $C$. Para qualquer outro ponto $\mathbf{x} \in C$, a convexidade garante que todo o segmento de reta de $\hat{\mathbf{x}}$ até $\mathbf{x}$ permanece dentro de $C$. Mover-se de $\hat{\mathbf{x}}$ em direção a $\mathbf{x}$ não pode, portanto, diminuir a função objetivo em primeira ordem, de modo que sua derivada direcional é não negativa: $(\hat{\mathbf{x}} - \mathbf{y})^\top(\mathbf{x} - \hat{\mathbf{x}}) \ge 0$. Inverter o sinal fornece a **desigualdade do ângulo obtuso** (ou desigualdade variacional):

<!--en:d655ce84-->
Geometricamente, o vetor *residual* $\mathbf{y} - \Pi_C(\mathbf{y})$ forma um ângulo de pelo menos $90^\circ$ com o vetor que vai de $\Pi_C(\mathbf{y})$ a todo ponto $\mathbf{x} \in C$ (veja a :numref:`fig_mdl-opt-projection-inequality`, painel (a)). Dito de outro modo, o hiperplano que passa por $\Pi_C(\mathbf{y})$ com normal $\mathbf{y} - \Pi_C(\mathbf{y})$ é um *hiperplano suporte* de $C$, mantendo todo o conjunto $C$ do lado oposto.

<!--en:d2333d33-->
![(a) O resíduo $\mathbf{y}-\Pi_C(\mathbf{y})$ forma um ângulo de pelo menos $90^\circ$ com toda direção para dentro de $C$, de modo que $C$ fica inteiramente no lado oposto da reta suporte que passa por $\Pi_C(\mathbf{y})$. (b) A projeção em um conjunto convexo fechado nunca aumenta distâncias: $\|\mathbf{u}-\mathbf{v}\|\le\|\mathbf{x}-\mathbf{x}'\|$.](../img/mdl-opt-projection-inequality.svg)

<!--en:b44cc86a-->
Vamos verificar essa desigualdade em nosso exemplo recorrente. Para $\mathbf{y} = (3, 4)$ projetado no disco unitário, o resíduo é $(2.4, 3.2) = 4\,(0.6, 0.8)$ — mais uma vez, o multiplicador vezes a normal externa. Para qualquer $\mathbf{x}$ com $\|\mathbf{x}\| \le 1$,

<!--en:9d0550fe-->
em que a primeira desigualdade usa Cauchy–Schwarz, $\mathbf{u}^\top\mathbf{v} \le \|\mathbf{u}\|\,\|\mathbf{v}\|$. A reta suporte aqui é $3x_1 + 4x_2 = 5$, justamente o hiperplano de nosso exemplo de ponto mais próximo.

<!--en:e201122f-->
Tão importante quanto isso, a desigualdade do ângulo obtuso também é *suficiente*. Suponha que algum ponto $\hat{\mathbf{x}} \in C$ satisfaça a :eqref:`eq_mdl-opt-proj-variational`, e escreva $\varphi(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{y}\|^2$, cujo gradiente em $\hat{\mathbf{x}}$ é $\hat{\mathbf{x}} - \mathbf{y}$. Como uma função convexa diferenciável fica sempre acima de seus planos tangentes (veja a :numref:`sec_mdl-convexity`), temos $\varphi(\mathbf{x}) \ge \varphi(\hat{\mathbf{x}}) + (\hat{\mathbf{x}} - \mathbf{y})^\top(\mathbf{x} - \hat{\mathbf{x}})$. O último termo é não negativo para todo $\mathbf{x} \in C$ por hipótese, logo $\varphi(\mathbf{x}) \ge \varphi(\hat{\mathbf{x}})$ em todo $C$, demonstrando que $\hat{\mathbf{x}} = \Pi_C(\mathbf{y})$. Assim, a :eqref:`eq_mdl-opt-proj-variational` *caracteriza completamente* a projeção. Toda propriedade de que precisamos para algoritmos projetados decorre diretamente dela, começando pelo fato de que projeções nunca dilatam distâncias.

<!--en:642a6c04-->
**Proposição (projeções são não expansivas).** *Para um conjunto convexo fechado não vazio $C$ e quaisquer $\mathbf{x}, \mathbf{y} \in \mathbb{R}^n$,*

<!--en:2d947fd4-->
**Demonstração.** Defina $\mathbf{u} = \Pi_C(\mathbf{x})$ e $\mathbf{v} = \Pi_C(\mathbf{y})$. Aplicando a :eqref:`eq_mdl-opt-proj-variational` duas vezes — primeiro em $\mathbf{x}$ com $\mathbf{v} \in C$, depois em $\mathbf{y}$ com $\mathbf{u} \in C$ — obtemos

<!--en:f0a903c8-->
Somar essas duas desigualdades fornece $(\mathbf{x} - \mathbf{y} - (\mathbf{u} - \mathbf{v}))^\top(\mathbf{v} - \mathbf{u}) \le 0$, que se rearranja em

<!--en:13a2457c-->
por Cauchy–Schwarz. Dividir por $\|\mathbf{u} - \mathbf{v}\|$ conclui a demonstração (e quando $\|\mathbf{u} - \mathbf{v}\| = 0$ a afirmação é trivial). $\blacksquare$

<!--en:002a81d0-->
O painel (b) da :numref:`fig_mdl-opt-projection-inequality` retrata isso visualmente: dois pontos fora do disco estão sempre pelo menos tão afastados entre si quanto suas projeções. A convexidade de $C$ é essencial aqui. Tome o conjunto não convexo de dois pontos $C = \{-1, 1\}$: então $y = 0.01$ projeta-se em $1$, enquanto $y = -0.01$ projeta-se em $-1$, transformando uma diferença de entrada de $0.02$ em uma diferença de saída de $2$ — e em $y = 0$ a projeção nem sequer é única. Projetar em um conjunto não convexo pode ser tanto descontínuo quanto multivalorado.

<!--en:a93e0f23-->
### Descida de Gradiente Projetada

<!--en:6b02b539-->
A **descida de gradiente projetada** (PGD) transforma a projeção em um método iterativo ao projetar após cada passo de gradiente:

<!--en:5fab0a77-->
Todo iterado permanece viável por construção. Melhor ainda, os pontos fixos da PGD são exatamente os pontos estacionários com restrições. Para qualquer $f$ diferenciável, $C$ convexo fechado e tamanho de passo $\eta > 0$, a equação de ponto fixo $\mathbf{x}^\star = \Pi_C(\mathbf{x}^\star - \eta \nabla f(\mathbf{x}^\star))$ vale se e somente se $\mathbf{x}^\star \in C$ satisfaz a desigualdade do ângulo obtuso da :eqref:`eq_mdl-opt-proj-variational` com $\mathbf{y} = \mathbf{x}^\star - \eta\nabla f(\mathbf{x}^\star)$. Cancelar $\mathbf{x}^\star$ e dividir por $\eta > 0$ transforma essa desigualdade em

<!--en:e01cc0fe-->
Em palavras simples, nenhuma direção viável é uma direção de descida. Essa é a condição geral de primeira ordem com restrições, reduzindo-se a $\nabla f(\mathbf{x}^\star) = \mathbf{0}$ quando $C = \mathbb{R}^n$. Quando $f$ é convexa, a desigualdade do plano tangente torna essa condição imediatamente suficiente para um mínimo global; quando $f$ é não convexa, ela certifica estacionariedade. E quando $C = \{\mathbf{x} : g_i(\mathbf{x}) \le 0\}$ para funções $g_i$ convexas e diferenciáveis que satisfazem a condição de Slater, ela é equivalente às condições KKT.

<!--en:8764d31a-->
O passo extra de projeção desacelera a descida de gradiente? Notavelmente, não — e a não expansividade fornece uma demonstração de três linhas.

<!--en:7a541b5f-->
**Proposição (a PGD contrai pelo menos tão rápido quanto a GD).** *Seja $C$ não vazio, fechado e convexo, seja $f$ duas vezes continuamente diferenciável com $\mu\mathbf{I} \preceq \nabla^2 f \preceq L\mathbf{I}$ para algum $0 < \mu \le L$, seja $\mathbf{x}^\star$ o minimizador de $f$ em $C$ e seja $\eta > 0$. Então os iterados da :eqref:`eq_mdl-opt-pgd` satisfazem*

<!--en:203438c2-->
**Demonstração.** (i) Como $\mathbf{x}^\star$ é um ponto fixo da PGD, podemos escrever $\mathbf{x}^\star = \Pi_C(\mathbf{b})$ com $\mathbf{b} = \mathbf{x}^\star - \eta\nabla f(\mathbf{x}^\star)$. (ii) Essa escolha de $\mathbf{b}$ é o passo-chave: aplicar a não expansividade a $\mathbf{x}_k - \eta\nabla f(\mathbf{x}_k)$ e $\mathbf{b}$ elimina por completo a projeção,

<!--en:ad13a624-->
(iii) Pelo teorema fundamental do cálculo ao longo do segmento que liga $\mathbf{x}^\star$ a $\mathbf{x}_k$, temos $\nabla f(\mathbf{x}_k) - \nabla f(\mathbf{x}^\star) = \bar{\mathbf{H}}(\mathbf{x}_k - \mathbf{x}^\star)$, em que $\bar{\mathbf{H}} = \int_0^1 \nabla^2 f(\mathbf{x}^\star + t(\mathbf{x}_k - \mathbf{x}^\star))\,dt$. Essa hessiana média é simétrica com todos os autovalores em $[\mu, L]$, de modo que cada autovalor de $\mathbf{I} - \eta\bar{\mathbf{H}}$ tem a forma $1 - \eta h$ com $h \in [\mu, L]$ e magnitude no máximo $\rho$. O lado direito é, portanto, no máximo $\rho\,\|\mathbf{x}_k - \mathbf{x}^\star\|$. $\blacksquare$

<!--en:79b0690d-->
Uma vez que o passo (ii) remove a projeção, tudo o que resta é a contração da descida de gradiente irrestrita. Para uma função quadrática $f = \tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$, temos $\bar{\mathbf{H}} = \mathbf{A}$, e o passo (iii) recupera o fator exato por modo $|1 - \eta\lambda_i(\mathbf{A})|$ da :numref:`sec_mdl-gradient-based-optimization`, que é estritamente menor que $1$ sempre que $0 < \eta < 2/L$. Para uma função $f$ convexa e $L$-suave que não seja fortemente convexa, a PGD com $\eta = 1/L$ preserva da mesma forma a taxa $O(1/k)$ nos valores da função objetivo da descida de gradiente :cite:`Nesterov.2018`.

<!--en:732dfb84-->
Vamos testar quão justa é a taxa de contração $\rho$ na prática. Considere a quadrática mal condicionada $f(\mathbf{x}) = \tfrac12(x_1^2 + 1000\,x_2^2)$ com número de condicionamento $\kappa = 10^3$, minimizada sobre o semiespaço $x_1 + x_2 \ge 1$ (escrito como $g(\mathbf{x}) = 1 - x_1 - x_2 \le 0$). Podemos resolver as condições KKT à mão: o minimizador irrestrito $\mathbf{0}$ é inviável, logo a restrição deve estar ativa. A estacionariedade, $(x_1, 1000\,x_2) - \lambda(1, 1) = \mathbf{0}$, fornece $x_1 = \lambda$ e $x_2 = \lambda/1000$, e substituir esses valores em $x_1 + x_2 = 1$ produz $\lambda^\star = 1000/1001 \approx 0.999$, $\mathbf{x}^\star = (1000/1001,\; 1/1001) \approx (0.999, 0.001)$ e $p^\star = 500/1001 \approx 0.4995$.

<!--en:91a77350-->
Agora execute a PGD com tamanho de passo $\eta = 0.0015$, com folga abaixo do limite de estabilidade $2/L = 0.002$. A proposição garante um fator por passo de $\rho = \max(1 - \eta,\ |1 - 1000\,\eta|) = 0.9985$. Partindo de $(3, 4)$, à distância $4.47$ de $\mathbf{x}^\star$, essa cota prevê até $\log(4.47 \times 10^6)/\log(1/\rho) \approx 10{,}200$ passos para atingir distância $10^{-6}$. O código abaixo executa a PGD e inspeciona a pior razão em um único passo, o número real de passos, o instante em que toda iteração passa a atingir a fronteira, a razão de contração ao longo da fronteira e o gradiente final.

<!--en:c50285cf-->
A maior razão em um único passo, $0.9977$, chega perto de $\rho = 0.9985$, de modo que a cota de pior caso por passo é quase justa. A contagem total de passos, contudo, é uma grata surpresa: $738$ passos em vez de $10{,}200$. Os diagnósticos impressos revelam o motivo: a trajetória desenrola-se em duas fases distintas. Durante a primeira fase, a restrição fica inativa após o passo inicial: a coordenada rígida $x_2$ colapsa em poucas dezenas de iterações, enquanto a coordenada plana $x_1$ avança lentamente para dentro pelo fator $1 - \eta$ por passo, tal como na descida de gradiente irrestrita. Alcançar a reta de fronteira a partir de $x_1 = 3$ leva cerca de $\log 3 / \eta \approx 730$ passos. Do passo $733$ em diante, toda atualização atinge a fronteira e é projetada na reta $x_1 + x_2 = 1$. Ao longo dessa reta, a quadrática tem curvatura $(1 + 1000)/2 = 500.5$, de modo que a distância até $\mathbf{x}^\star$ encolhe por $1 - 500.5\,\eta = 0.249$ a cada passo — a taxa exata da descida de gradiente unidimensional ao longo da reta — e apenas mais alguns passos concluem a execução. Enquanto $\rho$ precisa proteger-se contra a pior curvatura em qualquer ponto do plano, assim que a restrição se torna ativa apenas a curvatura *ao longo da fronteira* importa. Por fim, observe o gradiente ao terminar: $(0.999, 0.999) = \lambda^\star(1, 1) = -\lambda^\star\nabla g$. Longe de se anular, ele nos devolve exatamente o multiplicador $\lambda^\star = 1000/1001$ que deduzimos à mão.

<!--en:1be411be-->
A PGD é uma ferramenta de trabalho fundamental sempre que $\Pi_C$ é barata de calcular. Restrições de não negatividade projetam no ortante não negativo simplesmente zerando os elementos negativos, e restrições de norma máxima nas linhas de uma matriz de pesos reescalonam cada linha para uma bola após cada atualização. Talvez a aplicação mais famosa em aprendizado profundo seja gerar exemplos adversariais via subida de gradiente projetada sobre uma perturbação de entrada $\boldsymbol{\delta}$ com $\|\boldsymbol{\delta}\|_\infty \le \epsilon$, em que a projeção simplesmente limita cada elemento a $[-\epsilon, \epsilon]$ :cite:`Madry.Makelov.Schmidt.ea.2018`. Tenha em mente que o corte de gradiente também usa uma projeção na bola, mas projeta o *vetor de gradiente* em vez dos parâmetros, de modo que não constitui PGD para nenhuma restrição sobre os pesos (o Exercício :exref:`ex_mdl-constrained-projected-fixed-points` destaca a diferença). O que o corte de fato assegura é um passo que permanece seguro quando a curvatura cresce com o gradiente (veja a :numref:`subsec_mdl-relaxed-smoothness`).

<!--en:09ad72b6-->
### Projeção no Simplex

<!--en:80593b7c-->
Pesos de atenção e probabilidades de classes vivem no **simplex de probabilidade** $\Delta = \{\mathbf{x} : \mathbf{x} \ge 0,\; \sum_i x_i = 1\}$. Dado um vetor de pontuações reais $\mathbf{y}$, como encontramos o ponto mais próximo em $\Delta$? O problema

<!--en:e2a099d1-->
é um pequeno **programa quadrático** (QP) — uma função objetivo quadrática convexa sujeita a restrições afins — e as condições KKT o reduzem a encontrar um único escalar. Introduza um multiplicador $\tau$ para a restrição de soma e multiplicadores $\lambda_i \ge 0$ para as restrições de não negatividade $-x_i \le 0$. A estacionariedade fornece $x_i - y_i + \tau - \lambda_i = 0$, e a folga complementar divide as coordenadas em dois grupos. Sempre que $x_i > 0$, devemos ter $\lambda_i = 0$ e, portanto, $x_i = y_i - \tau$. Sempre que $x_i = 0$, a estacionariedade dá $\lambda_i = \tau - y_i$, e a viabilidade dual $\lambda_i \ge 0$ força $y_i \le \tau$. Reunir ambos os casos fornece

<!--en:a7567159-->
Em outras palavras, projetar no simplex simplesmente desloca cada pontuação para baixo pelo mesmo limiar $\tau$ e trunca os resultados negativos em zero. Notavelmente, essa fórmula de limiar satisfaz automaticamente a estacionariedade, a folga complementar, a viabilidade dual e a não negatividade para *qualquer* $\tau$; apenas o orçamento de soma unitária $\sum_i x_i = 1$ fixa $\tau$. Como o lado esquerdo $\varphi(\tau) = \sum_i \max(y_i - \tau, 0)$ é contínuo, linear por partes e estritamente decrescente onde é positivo, existe um único $\tau$ que resolve $\varphi(\tau) = 1$.

<!--en:511c9c0a-->
Um cálculo rápido à mão mostra como encontrar $\tau$. Tome o vetor já ordenado $\mathbf{y} = (0.9, 0.5, -0.2)$ e suponha que as $k$ maiores pontuações sobrevivam acima de zero. Então o orçamento $\sum_{j \le k}(y_j - \tau) = 1$ prevê o limiar candidato $\tau_k = (\sum_{j \le k} y_j - 1)/k$, que só é autoconsistente se a $k$-ésima pontuação permanecer estritamente acima de $\tau_k$:

<!--en:4174c0d5-->
* $k = 1$: $\tau_1 = -0.1$, e $y_1 = 0.9 > \tau_1$;

<!--en:458a2c11-->
* $k = 2$: $\tau_2 = 0.2$, e $y_2 = 0.5 > \tau_2$;

<!--en:ab7ce4bb-->
* $k = 3$: $\tau_3 \approx 0.067$, mas $y_3 = -0.2 < \tau_3$.

<!--en:caabe2a3-->
A maior escolha válida é $k = 2$, fornecendo $\tau = 0.2$ e $\mathbf{x}^\star = (0.7, 0.3, 0)$ (veja a :numref:`fig_mdl-opt-simplex-threshold`). Para comparação, o softmax aplicado às mesmas pontuações produz $(0.50, 0.33, 0.17)$, mantendo cada elemento estritamente positivo.

<!--en:88237bd5-->
![Projeção de $\mathbf{y}=(0.9,0.5,-0.2)$ no simplex de probabilidade em (a): cada pontuação é deslocada para baixo pelo limiar $\tau=0.2$ e truncada em zero, com $\tau$ fixado de modo único por $\sum_i x_i=1$. O softmax sobre as mesmas pontuações em (b) mantém cada coordenada estritamente positiva.](../img/mdl-opt-simplex-threshold.svg)

<!--en:4054936f-->
Duas observações simples transformam essa verificação manual em um algoritmo geral. Primeiro, o *suporte* $\{i : x_i^\star > 0\}$ consiste sempre nas maiores pontuações: se $y_i > y_j$ e $x_j^\star > 0$, então $x_i^\star \ge y_i - \tau > y_j - \tau = x_j^\star > 0$. (As restrições de sinal *ativas* são as coordenadas nulas restantes.) Segundo, uma vez que as pontuações são ordenadas como $u_1 \ge \cdots \ge u_n$, o teste $u_k > \tau_k$ vale para todo $k$ até o tamanho real do suporte e falha além dele. De fato, rearranjar $u_k > \tau_k$ dá $\sum_{j < k}(u_j - u_k) < 1$, que é simplesmente $\varphi(u_k) < 1 = \varphi(\tau)$; como $\varphi$ é estritamente decrescente, isso equivale a $u_k > \tau$. Ordenamos então $\mathbf{y}$, escolhemos o maior $k$ com $u_k > \tau_k$ e definimos $\tau = \tau_k$, levando tempo $O(n \log n)$ :cite:`Held.Wolfe.Crowder.1974,Duchi.Shalev-Shwartz.Singer.ea.2008`.

<!--en:460011a7-->
Quando aplicada a pontuações de atenção, essa projeção no simplex é conhecida como *sparsemax* :cite:`Martins.Astudillo.2016`, pois atribui peso exatamente nulo às posições de baixa pontuação. Softmax e sparsemax diferem por apenas um termo de regularização: expandir a distância quadrática mostra que o sparsemax maximiza $\mathbf{y}^\top\mathbf{x} - \tfrac12\|\mathbf{x}\|^2$ em $\Delta$, ao passo que o softmax maximiza $\mathbf{y}^\top\mathbf{x} + H(\mathbf{x})$, substituindo a penalidade quadrática pela entropia de Shannon (veja a :numref:`sec_mdl-lagrangian-duality`).

<!--en:8734eafe-->
Sempre que implementamos uma projeção, é uma boa prática verificar sua saída. Os resíduos KKT são o primeiro teste natural, embora precisemos ter cuidado com quais deles realmente discriminam a solução. A célula abaixo testa seis pontuações aleatórias tanto no $\tau$ calculado quanto em um valor perturbado $\tau + 0.3$, e em seguida verifica o certificado de otimalidade dado pela desigualdade do ângulo obtuso na :eqref:`eq_mdl-opt-proj-variational`. Como o lado esquerdo da :eqref:`eq_mdl-opt-proj-variational` é afim em $\mathbf{x}$, seu máximo em $\Delta$ ocorre em um vértice, de modo que testar os $n$ vetores da base canônica $\mathbf{e}_i$ basta para certificar todo o simplex.

<!--en:b2effafc-->
Tipicamente, de três a cinco das seis coordenadas são zeradas de forma exata; essas são as restrições de não negatividade ativas, cada uma carregando o multiplicador positivo $\tau - y_i$. Note a armadilha diagnóstica: estacionariedade, folga complementar e viabilidade dual são todas satisfeitas a menos de erro de arredondamento *tanto* para o $\tau$ correto quanto para o incorreto. Apenas a restrição de soma detecta o erro, de modo que verificar somente aqueles três resíduos não confirma a solução. O certificado nos vértices confirma: observar que $\max_i (\mathbf{y} - \mathbf{x}^\star)^\top(\mathbf{e}_i - \mathbf{x}^\star) \le 0$ a menos de erro de arredondamento demonstra que nenhum ponto do simplex está mais próximo de $\mathbf{y}$.

<!--en:1529c3d8-->
## Operadores Proximais e Descida por Coordenadas

<!--en:3f65a794-->
### Limiarização Suave e o Operador Proximal

<!--en:c18103f7-->
Uma fronteira rígida não é a única maneira de manter os pesos sob controle. O **lasso** :cite:`Tibshirani.1996` substitui uma parede rígida por uma penalidade $\ell_1$ com quina somada a uma perda de mínimos quadrados,

<!--en:3f97adc0-->
cujo minimizador tipicamente anula muitas coordenadas de forma exata. Escrevemos o peso da penalidade como $\lambda$ de propósito, pois ele atua como o multiplicador de Lagrange para uma restrição de norma $\|\mathbf{w}\|_1 \le c$: todo minimizador de $F$ também minimiza a perda de mínimos quadrados sob o orçamento $\ell_1$ igual a $c$ que ele utiliza e, reciprocamente, todo orçamento $c > 0$ corresponde a alguma penalidade $\lambda$. A :numref:`subsec_mdl-weight-decay-duality` demonstra ambas as direções, tanto para o lasso quanto para o decaimento de pesos $\ell_2$.

<!--en:97537f1d-->
Para ver o que acontece numericamente, plantemos um vetor esparso $\mathbf{w}$ em $\mathbb{R}^8$ com cinco coordenadas nulas, geremos $n = 100$ observações lineares ruidosas e fixemos $\lambda = 3$. Escolhemos o tamanho de passo $\eta = 1/L$, em que $L = \lambda_{\max}(\mathbf{A}^\top\mathbf{A})$ é o maior autovalor de $\mathbf{A}^\top\mathbf{A}$ e a constante de suavidade do termo de mínimos quadrados.

<!--en:06eb0212-->
Aqui $L$ fica tipicamente entre $130$ e $190$, enquanto as normas quadráticas das colunas $\|\mathbf{a}_j\|^2$ de $\mathbf{A}$ ficam em torno de $100$.

<!--en:d8237e1b-->
O algoritmo mais ingênuo para tentar é a descida por subgradiente. Lembre-se da :numref:`sec_mdl-convexity` que os subgradientes de $|w|$ são $\mathrm{sign}(w)$ para $w \neq 0$ e todo o intervalo $[-1, 1]$ na quina $w = 0$. Escolher $\mathrm{sign}(\mathbf{w})$ a cada passo produz a atualização $\mathbf{w} \leftarrow \mathbf{w} - \eta\left(\mathbf{A}^\top(\mathbf{A}\mathbf{w} - \mathbf{b}) + \lambda\,\mathrm{sign}(\mathbf{w})\right)$. Ela recupera os cinco zeros?

<!--en:bd403d4e-->
Ela falha completamente em produzir zeros exatos. Nenhuma das coordenadas pousa em zero, e as cinco coordenadas *nulas* (aquelas plantadas em zero) trocam de sinal em quase toda iteração, oscilando de um lado para o outro com amplitude de cerca de $\eta\lambda$. A culpada é a quina em zero. Na verdadeira solução do lasso, o gradiente suave em uma coordenada nula tem magnitude estritamente menor que $\lambda$. Perto de zero, o termo de penalidade $-\eta\lambda\,\mathrm{sign}(w_j)$ domina o passo e arremessa a coordenada para o outro lado do zero por cerca de $\eta\lambda$ todas as vezes. Como a descida por subgradiente se compromete com uma única inclinação dentro do intervalo $[-\lambda, \lambda]$ a cada passo, um tamanho de passo fixo jamais consegue estacionar na inclinação exata que cancela o gradiente suave.

<!--en:2a6d8839-->
A solução é simples: em vez de linearizar a penalidade com quina, trate-a *de forma exata*. Comece em uma dimensão minimizando $\lambda|x| + \tfrac12(x - z)^2$ em $x \in \mathbb{R}$. Como a função objetivo é convexa, $x$ é ótimo se e somente se $0$ pertence ao seu conjunto de subgradientes:

<!--en:2b775dc5-->
* Se $x \neq 0$, a função objetivo é diferenciável em $x$, logo $\lambda\,\mathrm{sign}(x) + x - z = 0$. Quando $x > 0$, isso fornece $x = z - \lambda$, o que exige $z > \lambda$; quando $x < 0$, fornece $x = z + \lambda$, o que exige $z < -\lambda$.

<!--en:1e8a04c0-->
* Se $x = 0$, os subgradientes formam o intervalo $[-\lambda, \lambda] - z$, que contém $0$ se e somente se $|z| \le \lambda$.

<!--en:88aca6e5-->
Esses dois casos particionam a reta real e combinam-se na **limiarização suave**,

<!--en:4cb4e898-->
Qualquer entrada com magnitude no máximo $\lambda$ é levada diretamente a zero exato, enquanto entradas maiores são encolhidas em direção a zero por $\lambda$. Por exemplo, com $\lambda = 0.7$, $z = 0.5$ é levado a $0$, $z = 2$ é levado a $1.3$ e $z = -2$ é levado a $-1.3$ (veja a :numref:`fig_mdl-opt-soft-threshold`). Essa zona morta $[-\lambda, \lambda]$ é precisamente a forma como a regularização $\ell_1$ cria esparsidade exata, ao passo que a regularização $\ell_2$ apenas encolhe os pesos em direção a zero sem nunca anulá-los.

<!--en:124f61ce-->
![Limiarização suave $\mathrm{prox}_{\lambda|\cdot|}(z)$ para $\lambda = 0.7$ (linha contínua). Entradas na zona morta $[-\lambda, \lambda]$ são levadas a $0$, como ocorre com $z = 0.5$, e toda outra entrada aproxima-se de $0$ em $\lambda$, como ocorre com $z = 2$. A linha tracejada é a identidade. A linha pontilhada é a aplicação correspondente para a penalidade quadrática $\tfrac12 x^2$, que reduz cada entrada pela metade e não leva nenhuma além de $z = 0$ a zero.](../img/mdl-opt-soft-threshold.svg)

<!--en:ba42acd8-->
A limiarização suave é um caso particular de uma operação muito mais geral. O **operador proximal** de uma função $\psi$ equilibra a redução de $\psi(\mathbf{x})$ com a proximidade a um ponto de referência $\mathbf{z}$:

<!--en:6ceb6e5b-->
Essa aplicação está bem definida para toda função *convexa fechada própria* $\psi$ — isto é, convexa, assumindo valores em $\mathbb{R} \cup \{+\infty\}$, finita em pelo menos um ponto e com epígrafo fechado. Sob essas condições, a função objetivo na :eqref:`eq_mdl-opt-prox` é $1$-fortemente convexa e, portanto, possui um único minimizador :cite:`Parikh.Boyd.2014`.

<!--en:93a4d220-->
Três casos especiais revelam como o operador proximal unifica ideias que já conhecemos:

<!--en:88cc9f1d-->
* Quando $\psi = 0$, o operador proximal é simplesmente a aplicação identidade.

<!--en:3c483480-->
* Quando $\psi$ é a *indicadora* de um conjunto convexo fechado $C$ (igual a $0$ em $C$ e $+\infty$ fora dele), qualquer minimizador deve pertencer a $C$, de modo que o operador proximal reduz-se à projeção euclidiana $\mathrm{prox}_\psi = \Pi_C$. Operadores proximais são projeções generalizadas de conjuntos para funções.

<!--en:d11e8a0c-->
* Quando $\psi = \lambda\|\cdot\|_1$, a função objetivo separa-se completamente entre as coordenadas, de modo que o operador proximal aplica a limiarização suave da :eqref:`eq_mdl-opt-soft-threshold` coordenada a coordenada.

<!--en:a61c63d7-->
O Exercício :exref:`ex_mdl-constrained-group-lasso-prox` calcula o operador proximal da norma euclidiana, que zera todo um bloco de pesos de uma só vez, e o Exercício :exref:`ex_mdl-convexity-moreau-decomposition` mostra que o operador proximal de uma norma e a projeção em sua bola dual somam a identidade.

<!--en:62e1f35c-->
### Descida de Gradiente Proximal

<!--en:bdb3a728-->
A função objetivo do lasso tem a forma composta $F = s + \psi$, combinando uma perda suave $s$ com uma penalidade não suave $\psi$ cujo operador proximal é barato de avaliar. Suponha que $s$ seja convexa com gradiente $L$-Lipschitz, $\psi$ seja convexa fechada própria e $0 < \eta \le 1/L$. Pelo lema de descida (veja a :numref:`sec_mdl-gradient-based-optimization`, com $1/\eta \ge L$), $s$ é limitada superiormente pelo modelo quadrático $s(\mathbf{x}_k) + \nabla s(\mathbf{x}_k)^\top(\mathbf{x} - \mathbf{x}_k) + \tfrac{1}{2\eta}\|\mathbf{x} - \mathbf{x}_k\|^2$. Em vez de linearizar também $\psi$, minimizamos essa cota superior quadrática de $s$ juntamente com a $\psi$ *exata*. Completar o quadrado mostra que o minimizador é

<!--en:35f13d69-->
que consiste em um passo de gradiente comum na parte suave seguido de um passo proximal na parte com quina. Iterar essa atualização,

<!--en:e22965fb-->
fornece a **descida de gradiente proximal**, conhecida como **ISTA** (iterative shrinkage-thresholding algorithm) quando $\psi = \lambda\|\cdot\|_1$. Ela engloba tanto a descida de gradiente projetada (tomando $\psi$ como a indicadora de $C$) quanto a descida de gradiente simples (tomando $\psi = 0$).

<!--en:ede157e7-->
Mesmo que $F$ não seja diferenciável, a descida de gradiente proximal com $\eta = 1/L$ atinge a mesma taxa $O(1/k)$ da descida de gradiente suave: $F(\mathbf{x}_k) - F^\star \le L\|\mathbf{x}_0 - \mathbf{x}^\star\|^2/(2k)$ (:citet:`Beck.Teboulle.2009`, Teorema 3.1). Além disso, se $s$ for duas vezes continuamente diferenciável e $\mu$-fortemente convexa ($\mu\mathbf{I} \preceq \nabla^2 s$), nossa demonstração de contração da PGD transfere-se literalmente, pois tudo de que ela precisa é que $\mathbf{x}^\star$ seja um ponto fixo e que $\mathrm{prox}_{\eta\psi}$ seja não expansivo tal como $\Pi_C$ (o Exercício :exref:`ex_mdl-convexity-accelerated-proximal-gradient` demonstra isso).

<!--en:d427314f-->
Para o lasso, o passo proximal é a limiarização suave com limiar $\eta\lambda$, que leva diretamente a zero toda coordenada que esteja a uma distância de até $\eta\lambda$ de zero. Esse limiar coincide com a amplitude exata em que a descida por subgradiente oscilava, de modo que o ISTA deve manter as coordenadas nulas firmemente em zero. Vamos verificar.

<!--en:fce9cfda-->
Após as mesmas cinquenta iterações — e com o mesmo custo por passo da descida por subgradiente — o ISTA recupera o suporte exato, zerando todas as cinco coordenadas nulas e mantendo não nulas as três coordenadas ativas. Esses três elementos ficam a cerca de $0.05$ dos valores plantados; eles não podem chegar muito mais perto porque a penalidade $\ell_1$ encolhe até mesmo a verdadeira solução do lasso em direção a zero em aproximadamente $\lambda/\|\mathbf{a}_j\|^2 \approx 0.03$.

<!--en:4d9571de-->
### Descida por Coordenadas

<!--en:d78978af-->
Você pode pular esta subseção em uma primeira leitura: a descida por coordenadas é o método padrão para resolver o lasso, embora não seja assim que redes neurais são treinadas.

<!--en:d357e652-->
No lasso, minimizar ao longo de uma única coordenada $w_j$ mantendo todas as demais fixas reduz-se exatamente ao problema unidimensional que acabamos de resolver. Seja $\mathbf{r}_{-j} = \mathbf{b} - \sum_{i \neq j}\mathbf{a}_i w_i$ o resíduo calculado sem a coordenada $j$. O $j$-ésimo subproblema, $\tfrac12\|\mathbf{a}_j w_j - \mathbf{r}_{-j}\|^2 + \lambda|w_j|$, é igual a $\|\mathbf{a}_j\|^2\left(\tfrac12(w_j - c_j/\|\mathbf{a}_j\|^2)^2 + (\lambda/\|\mathbf{a}_j\|^2)|w_j|\right)$ a menos de uma constante aditiva, em que $c_j = \mathbf{a}_j^\top\mathbf{r}_{-j}$. A limiarização suave com limiar $\lambda/\|\mathbf{a}_j\|^2$ resolve-o em forma fechada:

<!--en:c804bd73-->
Sempre que a correlação $c_j$ de um atributo com o resíduo corrente tiver magnitude de no máximo $\lambda$, seu peso é imediatamente zerado. Percorrer ciclicamente as coordenadas com essa atualização é o algoritmo por trás do amplamente utilizado pacote `glmnet` :cite:`Friedman.Hastie.Tibshirani.2010`. Ao atualizar o resíduo de forma incremental após cada mudança de coordenada, uma varredura completa sobre todas as $d$ coordenadas custa o mesmo que uma única avaliação de gradiente.

<!--en:e2cf5614-->
O mesmo princípio aplica-se a qualquer função objetivo diferenciável $f$ com constantes de suavidade por coordenada $L_j$,

<!--en:a3a5856d-->
em que minimizar a cota superior quadrática em relação a $t$ produz a atualização da **descida por coordenadas**

<!--en:fef6bcd5-->
Como $L_j$ mede a curvatura ao longo de um único eixo, ela pode ser substancialmente menor que a constante global de suavidade $L$, permitindo passos maiores: em nosso problema de lasso, $L_j = \|\mathbf{a}_j\|^2 \approx 100$, em comparação com $L \in [130, 190]$. Para uma quadrática definida positiva $f(\mathbf x)=\tfrac12\mathbf x^\top\mathbf{A}\mathbf x-\mathbf b^\top\mathbf x$, a cota superior é exata com $L_j = A_{jj}$, e a atualização

<!--en:af85d9c1-->
minimiza $f$ exatamente ao longo da coordenada $j$. Varrer ciclicamente todas as coordenadas recupera a clássica iteração de Gauss–Seidel para $\mathbf{A}\mathbf x = \mathbf b$.

<!--en:3ac6ec87-->
Quão mais rápida é uma varredura por coordenadas do que um passo do ISTA de mesmo custo? Contemos quantas passagens sobre os dados cada método leva para reduzir a folga na função objetivo $F(\mathbf{w}) - F^\star$ abaixo de $10^{-8}$ em nosso problema de lasso.

<!--en:a811257b-->
No gráfico em escala logarítmica, ambos os métodos traçam retas — convergência linear — mas a descida por coordenadas cai de forma muito mais acentuada, atingindo tipicamente uma folga de $10^{-8}$ em quatro a seis varreduras, contra uma dúzia a vinte e cinco passos para o ISTA. Nada do que demonstramos nesta seção prevê exatamente esse ganho de velocidade. As taxas mais finas para a descida por coordenadas são demonstradas para coordenadas escolhidas aleatoriamente :cite:`Nesterov.2012`; varreduras cíclicas como a nossa também convergem a uma taxa garantida, mas com constantes mais fracas :cite:`Beck.Tetruashvili.2013`.

<!--en:4bd45453-->
A descida por coordenadas tem, sim, uma limitação importante. Se uma quina não suave não se separa entre as coordenadas, a descida por coordenadas pode ficar presa longe do ótimo: para $f(x, y) = \max(|x|, |y|)$ em $(1, 1)$, mover-se apenas ao longo de $x$ ou apenas ao longo de $y$ não consegue diminuir $f$, embora o mínimo global $0$ esteja na origem. A descida por coordenadas funciona no lasso especificamente porque sua penalidade não suave $\lambda\sum_j |w_j|$ é separável por coordenadas :cite:`Tseng.2001`. Para modelos lineares esparsos e minimização alternada por blocos, ela continua sendo o método de escolha. Para o treinamento de redes neurais densas, contudo, não desempenha papel algum, pois os aceleradores modernos são projetados para multiplicações matriciais paralelas em vez de atualizações escalares sequenciais.

<!--en:7d63bb3a-->
Observe um padrão presente em tudo o que fizemos nesta seção: toda vez que queríamos um multiplicador, primeiro resolvíamos para $\mathbf{x}$. Na :numref:`sec_mdl-lagrangian-duality`, invertemos a pergunta e investigamos como resolver para os multiplicadores *diretamente* — e como qualquer escolha de multiplicadores fornece um certificado provando que nenhum ponto viável pode superar uma dada cota inferior. Nosso exemplo de corte, com $\lambda^\star = 4$ e $p^\star = 8$, será seu caso de abertura.

<!--en:30ac03ff-->
## Resumo

<!--en:b098ac35-->
Em um ótimo com restrições, o gradiente não precisa se anular; em vez disso, nenhuma direção viável pode diminuir a função objetivo. Para uma única restrição de igualdade com $\nabla h(\mathbf{x}^\star) \neq \mathbf{0}$, isso significa $\nabla f + \nu\nabla h = \mathbf{0}$ para um multiplicador de Lagrange $\nu$ que mede com que intensidade a solução pressiona a restrição. Adicionar restrições de desigualdade leva às quatro condições KKT, em que a viabilidade dual ($\lambda_i \ge 0$) impõe paredes unilaterais e a folga complementar ($\lambda_i g_i = 0$) zera o multiplicador de toda restrição inativa. Para problemas convexos, todo ponto KKT é um mínimo global e, sob uma qualificação de restrições (como a LICQ ou a condição de Slater), todo mínimo é um ponto KKT.

<!--en:6f2ced4d-->
Para calcular soluções com restrições de forma iterativa, a descida de gradiente projetada aplica uma projeção euclidiana $\Pi_C$ após cada passo de gradiente. Como a projeção em um conjunto convexo fechado é única, caracterizada pela desigualdade do ângulo obtuso e não expansiva, a descida de gradiente projetada preserva a taxa de convergência da descida de gradiente irrestrita. Projeções em uma bola, em um semiespaço e no simplex de probabilidade reduzem-se, cada uma, a determinar um único multiplicador escalar. Por fim, o operador proximal generaliza a projeção de conjuntos para funções não suaves: a limiarização suave é o operador proximal de $\lambda|\cdot|$, e tanto o ISTA quanto a descida por coordenadas a utilizam para resolver o lasso com zeros exatos que a descida por subgradiente não consegue atingir.

<!--en:2294243a-->
## Exercícios

<!--en:f75c9832-->
1. **Restrições degeneradas.** A condição de Lagrange da :eqref:`eq_mdl-opt-lagrange-condition` e as condições KKT da :eqref:`eq_mdl-opt-kkt` valem em um mínimo apenas sob uma qualificação de restrições. Cada um dos problemas a seguir viola uma delas.
    1. Minimize $f(\mathbf{x}) = x_1 + x_2^2$ em $\mathbb{R}^3$ sujeito a $h_1(\mathbf{x}) = x_3 = 0$ e $h_2(\mathbf{x}) = x_3 - x_1^2 = 0$. Mostre que o conjunto viável é uma reta, encontre o minimizador e mostre que ambos os gradientes das restrições são não nulos em toda parte. Mostre que não existem multiplicadores $\nu_1, \nu_2$ que satisfaçam $\nabla f + \nu_1 \nabla h_1 + \nu_2 \nabla h_2 = \mathbf{0}$ no minimizador. Descreva a mesma reta por outras duas restrições de igualdade para as quais existam multiplicadores. Uma qualificação de restrições é uma propriedade do conjunto viável ou das funções que o descrevem?
    1. Minimize $f(x) = x$ em $\mathbb{R}$ sujeito a $x^2 \le 0$. Encontre $p^\star$ e mostre que nenhum $\lambda \ge 0$ satisfaz a condição de estacionariedade de KKT no minimizador. Qual entre a LICQ e a condição de Slater falha? Explique por quê em cada caso.
    1. Minimize $f(x) = x$ em $\mathbb{R}$ sujeito à restrição $-x \le 0$ escrita duas vezes, $g_1(x) = g_2(x) = -x$. Mostre que a LICQ falha e que a condição de Slater vale. Encontre todos os pares $(\lambda_1^\star, \lambda_2^\star)$ que satisfazem as condições KKT no minimizador. Sob as restrições relaxadas $-x \le u_1$ e $-x \le u_2$, calcule o valor ótimo $p^\star(u_1, u_2)$ e verifique que todo par KKT satisfaz $p^\star(\mathbf{u}) \ge p^\star(\mathbf{0}) - \boldsymbol{\lambda}^{\star\top}\mathbf{u}$ para todo $\mathbf{u}$. A função $p^\star$ é diferenciável em $\mathbf{0}$, e o que toma o lugar da relação $\boldsymbol{\lambda}^\star = -\nabla p^\star(\mathbf{0})$?
   :exlabel:`ex_mdl-constrained-degenerate-constraints`

<!--en:ad250440-->
1. **Pontos fixos projetados.** Para um conjunto convexo fechado $C$, os pontos fixos da descida de gradiente projetada na :eqref:`eq_mdl-opt-pgd` são os pontos estacionários com restrições, qualquer que seja o tamanho de passo $\eta > 0$.
    1. Seja $C = \{\mathbf{x} : \mathbf{x} \ge 0\}$. Mostre que $\mathbf{x}^\star$ é um ponto fixo se e somente se, para cada coordenada $i$, ou $\partial f / \partial x_i (\mathbf{x}^\star) = 0$ e $x_i^\star \ge 0$, ou $\partial f / \partial x_i (\mathbf{x}^\star) > 0$ e $x_i^\star = 0$. Mostre que essas condições são as condições KKT para as restrições $-x_i \le 0$ e expresse os multiplicadores em termos de $\nabla f(\mathbf{x}^\star)$.
    1. O corte de gradiente atualiza $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\,\Pi_{B_c}(\nabla f(\mathbf{x}_k))$, em que $B_c = \{\mathbf{z} : \|\mathbf{z}\| \le c\}$. Encontre os pontos fixos dessa atualização e compare-os com os da descida de gradiente projetada na bola de parâmetros $\{\mathbf{x} : \|\mathbf{x}\| \le r\}$. Qual das duas atualizações resolve um problema com restrições?
    1. Pesos binários restringem um parâmetro ao conjunto não convexo $C = \{-1, 1\}$, e projetar em $C$ arredonda para o elemento mais próximo (para $1$ em caso de empate). Seja $f(x) = \tfrac12 (x - a)^2$ com $0 < a < 1$. Para quais tamanhos de passo $x = 1$ é um ponto fixo da :eqref:`eq_mdl-opt-pgd`, e para quais $x = -1$ o é? O que fazem os iterados quando $\eta$ excede ambos os intervalos? Qual ponto minimiza $f$ em $C$? Algum dos dois pontos satisfaz $f'(x^\star)(x - x^\star) \ge 0$ para todo $x \in C$? Qual etapa do argumento de ponto fixo falha para esse conjunto?
    1. Execute a célula de PGD no semiespaço com $\eta = 2.2/1000$ em vez de $0.0015$. A projeção é não expansiva; por que a execução ainda assim diverge? Qual fator da proposição de contração excede $1$?
   :exlabel:`ex_mdl-constrained-projected-fixed-points`

<!--en:96f784cf-->
1. [code] **Sparsemax e a bola $\ell_1$.** A função `project_simplex` calcula a projeção no simplex da :eqref:`eq_mdl-opt-simplex`, que é o sparsemax; sua primeira saída é o vetor projetado.
    1. Mostre que somar a mesma constante a cada pontuação deixa a projeção inalterada. Divida as pontuações por uma temperatura $T > 0$ e sejam $u_1 > u_2$ os dois maiores elementos de $\mathbf{y}$. Mostre que a projeção de $\mathbf{y} / T$ é *one-hot* exatamente quando $T \le u_1 - u_2$, e encontre seu limite quando $T \to \infty$. Trace o gráfico do número de elementos não nulos da projeção de $\mathbf{y} / T$ em função de $T$ para dez pontuações normais padrão.
    1. Seja $S$ o suporte de $\mathbf{x}^\star$ e suponha que nenhum $y_i$ seja igual ao limiar $\tau$. Deduza a jacobiana $\partial \mathbf{x}^\star / \partial \mathbf{y}$ a partir da :eqref:`eq_mdl-opt-simplex` :cite:`Martins.Astudillo.2016` e verifique-a contra diferenças finitas centrais. De quantas operações aritméticas a passagem reversa pelo sparsemax precisa para uma entrada de comprimento $n$?
    1. Mostre que a projeção na bola $\ell_1$, $\{\mathbf{x} : \|\mathbf{x}\|_1 \le z\}$, preserva os sinais de $\mathbf{y}$ e, quando $\|\mathbf{y}\|_1 > z$, é igual a $\mathrm{sign}(\mathbf{y}) \odot z\,\Pi_\Delta(|\mathbf{y}| / z)$ :cite:`Duchi.Shalev-Shwartz.Singer.ea.2008`. Implemente-a com `project_simplex`. Certifique o resultado com a desigualdade variacional $(\mathbf{y} - \hat{\mathbf{x}})^\top(\mathbf{x} - \hat{\mathbf{x}}) \le 0$, verificada nos $2n$ pontos $\pm z\,\mathbf{e}_i$. Por que esses pontos bastam?

<!--en:4f2ce876-->
1. **Condições de segunda ordem na esfera.** ● A condição de Lagrange é uma condição de primeira ordem e não distingue mínimos de pontos de sela. Um teste de segunda ordem precisa levar em conta a curvatura da restrição.
    1. Sejam $f$ e $h$ duas vezes continuamente diferenciáveis, e suponha que $\mathbf{x}^\star$ satisfaça a :eqref:`eq_mdl-opt-lagrange-condition` com multiplicador $\nu^\star$. Para toda curva $\mathbf{x}(t)$ em $\{h = 0\}$ com $\mathbf{x}(0) = \mathbf{x}^\star$ e $\dot{\mathbf{x}}(0) = \mathbf{v}$, mostre que

       $$\left.\frac{d^2}{dt^2} f(\mathbf{x}(t))\right|_{t=0} = \mathbf{v}^\top \nabla^2_{\mathbf{x}} \mathcal{L}(\mathbf{x}^\star, \nu^\star)\, \mathbf{v},$$

       com o lagrangiano da :eqref:`eq_mdl-opt-lagrangian-eq`. Conclua que $\mathbf{v}^\top \nabla^2_{\mathbf{x}} \mathcal{L}\, \mathbf{v} \ge 0$ para toda direção tangente $\mathbf{v}$ em um mínimo local. Por que a hessiana de $f$ isoladamente é a matriz errada para esse teste? Reciprocamente, ser definida positiva no espaço tangente implica um mínimo local estrito (:citet:`Nocedal.Wright.2006`, capítulo 12).
    1. Seja $\mathbf{A}$ simétrica com autovalores distintos $a_1 < a_2 < \cdots < a_n$ e autovetores unitários $\mathbf{q}_1, \ldots, \mathbf{q}_n$, e minimize $f(\mathbf{x}) = \mathbf{x}^\top \mathbf{A} \mathbf{x}$ sujeito a $\mathbf{x}^\top \mathbf{x} = 1$. Mostre que os pontos de Lagrange são $\pm \mathbf{q}_i$ com $\nu^\star = -a_i$, e encontre os autovalores de $\nabla^2_{\mathbf{x}} \mathcal{L}$ no espaço tangente em $\mathbf{q}_i$. Quais pontos de Lagrange são mínimos locais, quais são máximos locais e quais são pontos de sela? Quantas direções independentes de descida $\mathbf{q}_i$ possui?
    1. A descida de gradiente projetada na esfera, $\mathbf{x} \leftarrow (\mathbf{x} - \eta \nabla f(\mathbf{x})) / \|\mathbf{x} - \eta \nabla f(\mathbf{x})\|$, projeta em um conjunto não convexo. Mostre que, para essa $f$, ela equivale à iteração de potência para $\mathbf{I} - 2\eta \mathbf{A}$. Suponha $a_1 + a_n > 0$. A partir de uma inicialização aleatória, como se comportam os iterados $\mathbf{x}_k$ e os valores $f(\mathbf{x}_k)$? Como a resposta depende de $\eta > 0$?

<!--en:d77d2b57-->
1. **Limiarização suave em bloco (o group lasso).** A penalidade $\lambda\|\mathbf{w}\|_2$ sobre um vetor inteiro tem quina apenas em $\mathbf{w} = \mathbf{0}$. Seus subgradientes são $\mathbf{w}/\|\mathbf{w}\|$ para $\mathbf{w} \neq \mathbf{0}$ e todo vetor da bola unitária em $\mathbf{0}$ (multiplicado por $\lambda$).
    1. Mostre que $\mathrm{prox}_{\lambda\|\cdot\|_2}(\mathbf{z}) = \max\left(0,\; 1 - \lambda/\|\mathbf{z}\|\right)\mathbf{z}$.
    1. Compare o padrão de zeros com o da limiarização suave coordenada a coordenada da :eqref:`eq_mdl-opt-soft-threshold`. Quando o operador proximal em bloco retorna exatamente $\mathbf{0}$, e ele pode zerar uma única coordenada de um bloco?
    1. O que a penalidade $\lambda\sum_u\|\mathbf{w}_u\|_2$, somada sobre os vetores $\mathbf{w}_u$ de pesos de saída das unidades ocultas $u$ de uma rede, faz com a rede?
    1. [code] Verifique o item (a) contra uma minimização por força bruta em uma grade 2-D para $\mathbf{z} = (0.3, 0.4)$ e $\mathbf{z} = (3, 4)$ com $\lambda = 1$. As respostas são $\mathbf{0}$ e $(2.4, 3.2)$; em que ponto desta seção $(2.4, 3.2)$ já apareceu?
   :exlabel:`ex_mdl-constrained-group-lasso-prox`

<!--en:48a48c5d-->
1. **Decomposição de Moreau.** ● A *conjugada convexa* de $\psi$ é $\psi^*(\mathbf{y}) = \sup_{\mathbf{x}}\left(\mathbf{y}^\top\mathbf{x} - \psi(\mathbf{x})\right)$. Para uma função convexa fechada própria $\psi$, dois fatos conectam-na ao operador proximal da :eqref:`eq_mdl-opt-prox`: $\mathbf{x} = \mathrm{prox}_\psi(\mathbf{z})$ exatamente quando $\mathbf{z} - \mathbf{x} \in \partial \psi(\mathbf{x})$ (o conjunto de subgradientes), e $\mathbf{y} \in \partial \psi(\mathbf{x})$ exatamente quando $\mathbf{x} \in \partial \psi^*(\mathbf{y})$ :cite:`Parikh.Boyd.2014`.
    1. Deduza a decomposição de Moreau $\mathbf{z} = \mathrm{prox}_\psi(\mathbf{z}) + \mathrm{prox}_{\psi^*}(\mathbf{z})$.
    1. A conjugada de $\psi = \lambda\|\cdot\|_1$ é a indicadora da caixa $\{\mathbf{y} : \|\mathbf{y}\|_\infty \le \lambda\}$. Mostre que a decomposição escreve a limiarização suave da :eqref:`eq_mdl-opt-soft-threshold` como $\mathbf{z}$ menos uma cópia limitada de $\mathbf{z}$.
    1. A conjugada de $\psi = \lambda\|\cdot\|_2$ é a indicadora da bola $\ell_2$ de raio $\lambda$, cujo operador proximal é a projeção na bola, isto é, a aplicação de limitação por norma do corte de gradiente. Use a decomposição para recuperar a fórmula de limiarização suave em bloco do exercício sobre o group lasso a partir da fórmula de corte. Para $\mathbf{z} = (3, 4)$ e $\lambda = 1$, quais dois vetores desta seção somam $\mathbf{z}$?
   :exlabel:`ex_mdl-convexity-moreau-decomposition`

<!--en:78145982-->
1. [code] **Gradiente proximal acelerado.** ● O FISTA :cite:`Beck.Teboulle.2009` adiciona momento à atualização do ISTA na :eqref:`eq_mdl-opt-ista` para $F = s + \psi$. Com $\mathbf{v}_1 = \mathbf{x}_0$ e $t_1 = 1$, ele itera para $k \ge 1$

   $$\begin{aligned}\mathbf{x}_k &= \mathrm{prox}_{\eta \psi}\bigl(\mathbf{v}_k - \eta \nabla s(\mathbf{v}_k)\bigr), \\ t_{k+1} &= \tfrac12\Bigl(1 + \sqrt{1 + 4t_k^2}\Bigr), \\ \mathbf{v}_{k+1} &= \mathbf{x}_k + \frac{t_k - 1}{t_{k+1}}\,(\mathbf{x}_k - \mathbf{x}_{k-1}).\end{aligned}$$

   Com $\eta = 1/L$, sua folga na função objetivo satisfaz $F(\mathbf{x}_k) - F^\star \le 2L\|\mathbf{x}_0 - \mathbf{x}^\star\|^2/(k+1)^2$, contra $O(1/k)$ para o ISTA.
    1. Mostre que o operador proximal é não expansivo, $\|\mathrm{prox}_{\eta\psi}(\mathbf{u}) - \mathrm{prox}_{\eta\psi}(\mathbf{v})\| \le \|\mathbf{u} - \mathbf{v}\|$, somando as duas desigualdades de subgradiente que caracterizam $\mathrm{prox}_{\eta\psi}(\mathbf{u})$ e $\mathrm{prox}_{\eta\psi}(\mathbf{v})$, tal como na demonstração para projeções.
    1. Adicione o FISTA à célula do ISTA, no mesmo lasso, e trace $F(\mathbf{x}_k) - F^\star$ de ambos os métodos ao longo de 100 passos em escala logarítmica, tomando $F^\star$ a partir de $10^4$ passos do ISTA. Qual método está à frente após 10 passos e qual após 30? Explique a reta do ISTA com a proposição de contração da PGD e o item (a).
    1. A sequência $F(\mathbf{x}_k)$ é monótona ao longo dos iterados do FISTA?
    1. Substitua $\mathbf{A}$ por uma matriz gaussiana de $30 \times 100$, plante os mesmos três coeficientes não nulos e execute ambos os métodos por 1000 passos. Em qual faixa de $k$ o FISTA fica à frente agora? Por que o ISTA ainda termina com uma fase linear rápida, embora $\mathbf{A}^\top\mathbf{A}$ seja singular?
   :exlabel:`ex_mdl-convexity-accelerated-proximal-gradient`

<!--en:6b68d4f6-->
[Discussões](https://d2l.discourse.group/t/36831)

<!--en:27bad0b5-->
Otimização com Restrições<br>**multiplicadores de Lagrange · condições KKT · projeções euclidiana e no simplex · operadores proximais e ISTA · descida por coordenadas**

<!--en:3fc41ac8-->
::: {.slide title="Quando o Ótimo Tem Gradiente Não Nulo"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:97a948a1-->
Projetar $\mathbf{y} = (3, 4)$ no disco unitário $g(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|_2^2 - 1) \le 0$ minimiza $f(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{y}\|_2^2$:

<!--en:a15989bd-->
- **Gradiente não nulo em $\mathbf{x}^\star = (0.6, 0.8)$:** $\nabla f(\mathbf{x}^\star) = (-2.4, -3.2) \neq \mathbf{0}$.

<!--en:672eed55-->
- **Equilíbrio de forças:** nenhum movimento viável reduz $f$ porque a normal externa da fronteira $\nabla g(\mathbf{x}^\star)$ empurra de volta com multiplicador $\lambda^\star = 4$.

<!--en:e9075685-->
::: {.slide title="Restrições de Igualdade e Tangência das Curvas de Nível"}

<!--en:b87e66e5-->
[Multiplicadores de Lagrange]{.kicker}

<!--en:e1612161-->
Considere minimizar uma função objetivo diferenciável $f(\mathbf{x})$ em uma superfície de igualdade $h(\mathbf{x}) = 0$ (como o círculo unitário $h(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|^2 - 1) = 0$):

<!--en:63c21f14-->
- **Curvas de nível que cruzam a superfície não podem ser ótimas:** se uma curva de nível de $f$ cruza $\{h = 0\}$, então $\nabla f$ tem uma componente não nula tangente à superfície, fornecendo uma direção viável de descida.

<!--en:76fdca57-->
- **Condição de tangência:** em qualquer extremo local $\mathbf{x}^\star$ com $\nabla h(\mathbf{x}^\star) \neq \mathbf{0}$, a curva de nível de $f$ é tangente a $\{h = 0\}$, de modo que seus vetores normais são paralelos:
  $$\nabla f(\mathbf{x}^\star) + \nu^\star\,\nabla h(\mathbf{x}^\star) = \mathbf{0}$$

<!--en:75a136d9-->
::: {.slide title="O Lagrangiano e a Estacionariedade no Círculo"}

<!--en:b87e66e5-2-->
[Multiplicadores de Lagrange]{.kicker}

<!--en:6e363a63-->
Reunimos ambos os requisitos, normais paralelas e viabilidade $h(\mathbf{x}) = 0$, em uma única função de $(\mathbf{x}, \nu)$, o **lagrangiano**:

<!--en:942b48ff-->
- **Resolvendo o problema do círculo unitário ($\mathbf{y} = (3, 4)$):**
  1. A estacionariedade $\nabla_{\mathbf{x}}\mathcal{L} = (\mathbf{x} - \mathbf{y}) + \nu\mathbf{x} = \mathbf{0}$ posiciona $\mathbf{x} = \frac{\mathbf{y}}{1 + \nu}$ na semirreta que passa por $\mathbf{y}$.
  2. A viabilidade $\|\mathbf{x}\|_2 = 1$ exige $|1 + \nu| = \|\mathbf{y}\|_2 = 5$, gerando duas soluções:
     - **$\nu^\star = +4$:** $\mathbf{x}^\star = (0.6, 0.8)$ à distância $4$ de $\mathbf{y}$ ($f = 8$, o **mínimo global**).
     - **$\nu = -6$:** $\mathbf{x} = (-0.6, -0.8)$ à distância $6$ de $\mathbf{y}$ ($f = 18$, o **máximo global**).

<!--en:5c616901-->
- **Por que $\nabla h(\mathbf{x}^\star) \neq \mathbf{0}$ importa:** em $\min x_1$ sujeito a $h(x_1, x_2) = x_1^2 + x_2^2 = 0$, o único ponto viável $\mathbf{0}$ tem $\nabla f(\mathbf{0}) = (1, 0)$, mas $\nabla h(\mathbf{0}) = \mathbf{0}$, logo não existe multiplicador $\nu$.

<!--en:71a31778-->
::: {.slide title="Ponto Mais Próximo em um Hiperplano e Preços-Sombra"}

<!--en:b87e66e5-3-->
[Multiplicadores de Lagrange]{.kicker}

<!--en:f3911b8f-->
Minimizar $f(\mathbf{x}) = \tfrac12\|\mathbf{x}\|_2^2$ no hiperplano $h(\mathbf{x}) = \mathbf{a}^\top\mathbf{x} - b = 0$ fornece $\mathbf{x} = -\nu\mathbf{a}$ e:

<!--en:235ccc85-->
- **Preço-sombra:** diferenciar $p^\star(b)$ em relação ao limiar $b$ revela $\frac{\partial p^\star(b)}{\partial b} = -\nu^\star$.

<!--en:0b83bc9f-->
::: {.slide title="Restrições de Desigualdade: Paredes Ativas vs. Inativas"}

<!--en:337be85b-->
[Restrições de Desigualdade]{.kicker}

<!--en:1a5c79be-->
Minimizar $\tfrac12\|\mathbf{x} - \mathbf{y}\|_2^2$ sobre a bola sólida $g(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|_2^2 - r^2) \le 0$ divide-se em dois regimes:

<!--en:2b5a606c-->
- **Inativa ($g(\mathbf{x}^\star) < 0$, $\|\mathbf{y}\| < r$):** $\mathbf{x}^\star = \mathbf{y}$ está no interior da bola e $\lambda^\star = 0$.

<!--en:46fd58d2-->
- **Ativa ($g(\mathbf{x}^\star) = 0$, $\|\mathbf{y}\| \ge r$):** $\mathbf{x}^\star = r\mathbf{y}/\|\mathbf{y}\|$ fica na esfera de fronteira com $\lambda^\star \ge 0$.

<!--en:2ba6b73b-->
::: {.slide title="Verificando o Equilíbrio de Forças no Corte de Gradiente"}

<!--en:337be85b-2-->
[Restrições de Desigualdade]{.kicker}

<!--en:4f206d35-->
Para $\mathbf{y} = (3, 4)$ e raio $r = 1$, a fórmula da restrição ativa fornece $\lambda^\star = 5/1 - 1 = 4$ e $\mathbf{x}^\star = (0.6, 0.8)$:

<!--en:a3f667c5-->
**Por que os multiplicadores de desigualdade devem ser não negativos ($\lambda^\star \ge 0$):** como $\nabla g(\mathbf{x}^\star)$ aponta *para fora* do conjunto viável $\{g \le 0\}$, a estacionariedade $-\nabla f(\mathbf{x}^\star) = \lambda^\star \nabla g(\mathbf{x}^\star)$ com $\lambda^\star \ge 0$ garante que a direção de descida $-\nabla f$ puxe para fora, contra a parede. Se $\lambda^\star < 0$, $-\nabla f$ apontaria *para dentro*, de modo que um passo para o interior reduziria $f$.

<!--en:e2295582-->
::: {.slide title="As Quatro Condições de Karush–Kuhn–Tucker (KKT)"}

<!--en:03246263-->
[Condições KKT]{.kicker}

<!--en:5e79d6f2-->
Para $\min_{\mathbf{x}} f(\mathbf{x})$ sujeito a $g_i(\mathbf{x}) \le 0$ e $h_j(\mathbf{x}) = 0$, forme $\mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu}) = f(\mathbf{x}) + \sum_i \lambda_i g_i(\mathbf{x}) + \sum_j \nu_j h_j(\mathbf{x})$:

<!--en:b2d6f59f-->
- **Viabilidade:** primal ($g_i(\mathbf{x}^\star) \le 0, h_j(\mathbf{x}^\star) = 0$) e dual ($\lambda_i^\star \ge 0$).

<!--en:93edc294-->
- **Folga complementar:** $\lambda_i^\star g_i(\mathbf{x}^\star) = 0$ para todo $i$ (paredes inativas exercem força nula).

<!--en:88c8e0a1-->
::: {.slide title="Geometria do Cone Normal das Restrições Ativas"}

<!--en:03246263-2-->
[Condições KKT]{.kicker}

<!--en:6148fd1d-->
Pela folga complementar, restrições inativas ($g_i(\mathbf{x}^\star) < 0$) têm $\lambda_i^\star = 0$ e saem da soma de estacionariedade. Seja $\mathcal{A}(\mathbf{x}^\star) = \{i : g_i(\mathbf{x}^\star) = 0\}$ o conjunto ativo, com $\lambda_i^\star \ge 0$:

<!--en:de7c92a7-->
- **O cone normal:** em um ótimo, a direção de descida mais íngreme $-\nabla f(\mathbf{x}^\star)$ deve pertencer ao cone convexo gerado pelas normais externas $\nabla g_i(\mathbf{x}^\star)$ das paredes ativas.

<!--en:0f8b3ad5-->
- **Ressalva não convexa:** em $\min_{x \in [-1, 1]} -x^2$, o ponto interior $x = 0$ satisfaz todas as quatro condições KKT com $\lambda_1 = \lambda_2 = 0$, mas $x = 0$ é o *máximo* global.

<!--en:00a52566-->
::: {.slide title="Qualificações de Restrições: LICQ e Regra de Slater"}

<!--en:449fc0b5-->
[Necessidade e Suficiência de KKT]{.kicker}

<!--en:561d1d6d-->
Duas condições de regularidade garantem que todo mínimo local seja um ponto KKT (evitando cúspides degeneradas na fronteira em que os gradientes das restrições colapsam):

<!--en:5ab442db-->
- **1. Qualificação de restrições por independência linear (LICQ — problemas suaves gerais):**
  os gradientes de todas as desigualdades ativas e de todas as igualdades em $\mathbf{x}^\star$,
  $$\big\{\nabla g_i(\mathbf{x}^\star) : i \in \mathcal{A}(\mathbf{x}^\star)\big\} \cup \big\{\nabla h_j(\mathbf{x}^\star) : j = 1, \ldots, p\big\},$$
  são linearmente independentes.

<!--en:3174f87d-->
- **2. Condição de Slater (problemas convexos — $f, g_i$ convexas, $h_j$ afins):**
  existe um único ponto estritamente viável $\bar{\mathbf{x}}$ que satisfaz:
  $$g_i(\bar{\mathbf{x}}) < 0 \;\text{ (for all non-affine } g_i\text{)}, \qquad g_i(\bar{\mathbf{x}}) \le 0 \;\text{ (for affine } g_i\text{)}, \qquad h_j(\bar{\mathbf{x}}) = 0 \;\forall\,j$$
  Verificar a condição de Slater exige encontrar apenas um ponto interior (por exemplo, $\bar{\mathbf{x}} = \mathbf{0}$ para qualquer bola de norma de raio $r > 0$), sem conhecer $\mathbf{x}^\star$ de antemão.

<!--en:6d26d651-->
::: {.slide title="Demonstrando a Suficiência de KKT sob Convexidade"}

<!--en:449fc0b5-2-->
[Necessidade e Suficiência de KKT]{.kicker}

<!--en:71287f67-->
Para problemas convexos ($f$ e $g_i$ convexas e diferenciáveis, $h_j$ afins), as condições KKT são **sempre suficientes** para otimalidade global — sem exigir nenhuma qualificação de restrições:

<!--en:048fea72-->
- **Proposição:** se $(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ satisfaz as condições KKT em um problema convexo, então $f(\mathbf{x}^\star) \le f(\mathbf{x})$ para todo $\mathbf{x}$ viável.

<!--en:ea213e18-->
- **Demonstração em três linhas:**
  1. Fixe os multiplicadores KKT e considere $\varphi(\mathbf{x}) = \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star) = f(\mathbf{x}) + \sum_i \lambda_i^\star g_i(\mathbf{x}) + \sum_j \nu_j^\star h_j(\mathbf{x})$. Como $\lambda_i^\star \ge 0$, $\varphi(\mathbf{x})$ é uma soma ponderada não negativa de funções convexas mais funções afins, logo $\varphi$ é convexa em $\mathbb{R}^n$.
  2. Pela estacionariedade de KKT, $\nabla\varphi(\mathbf{x}^\star) = \mathbf{0}$, de modo que $\mathbf{x}^\star$ é um minimizador global irrestrito de $\varphi$: $\varphi(\mathbf{x}) \ge \varphi(\mathbf{x}^\star)$ para todo $\mathbf{x} \in \mathbb{R}^n$.
  3. Para qualquer $\mathbf{x}$ viável ($g_i(\mathbf{x}) \le 0, h_j(\mathbf{x}) = 0$), a folga complementar ($\lambda_i^\star g_i(\mathbf{x}^\star) = 0$) fornece:
     $$f(\mathbf{x}) \ge f(\mathbf{x}) + \sum_{i=1}^m \lambda_i^\star g_i(\mathbf{x}) + \sum_{j=1}^p \nu_j^\star h_j(\mathbf{x}) = \varphi(\mathbf{x}) \ge \varphi(\mathbf{x}^\star) = f(\mathbf{x}^\star)$$

<!--en:c81b9aec-->
::: {.slide title="Projeção Euclidiana em um Conjunto Convexo Fechado"}

<!--en:ffb1cc92-->
[Projeções]{.kicker}

<!--en:db2b6ee0-->
Para qualquer conjunto convexo fechado não vazio $C \subseteq \mathbb{R}^n$, a **projeção euclidiana** $\Pi_C(\mathbf{y})$ leva $\mathbf{y} \in \mathbb{R}^n$ ao único ponto mais próximo em $C$:

<!--en:874ec675-->
- **Existência e unicidade:** intersectar $C$ com uma bola fechada em torno de $\mathbf{y}$ cria um conjunto compacto (garantindo a existência por continuidade), e a convexidade $1$-forte de $\tfrac12\|\mathbf{x} - \mathbf{y}\|^2$ garante a unicidade.

<!--en:f497f485-->
- **Dicionário em forma fechada de projeções elementares:**
  - *Bola euclidiana $\{ \|\mathbf{x}\|_2 \le r \}$:* $\Pi_C(\mathbf{y}) = \frac{\mathbf{y}}{\max(1,\, \|\mathbf{y}\|_2 / r)}$.
  - *Caixa alinhada aos eixos $[a_i, b_i]$:* $\Pi_C(\mathbf{y})_i = \min\big(b_i, \max(a_i, y_i)\big)$ (limitação coordenada a coordenada).
  - *Semiespaço $\{ \mathbf{a}^\top\mathbf{x} \ge b \}$:* $\Pi_C(\mathbf{y}) = \mathbf{y} + \frac{\max(0,\, b - \mathbf{a}^\top\mathbf{y})}{\|\mathbf{a}\|_2^2}\,\mathbf{a}$.

<!--en:ba489448-->
::: {.slide title="A Desigualdade Variacional do Ângulo Obtuso"}

<!--en:ffb1cc92-2-->
[Projeções]{.kicker}

<!--en:9c649b53-->
Um ponto $\hat{\mathbf{x}} \in C$ é a projeção $\Pi_C(\mathbf{y})$ se e somente se o vetor residual $\mathbf{y} - \hat{\mathbf{x}}$ forma um ângulo obtuso (ou reto) $\ge 90^\circ$ com toda corda viável $\mathbf{x} - \hat{\mathbf{x}}$ para dentro de $C$ ($\forall\,\mathbf{x} \in C$):

<!--en:48925e4e-->
- **Necessidade:** mover-se ao longo de $(1-\theta)\hat{\mathbf{x}} + \theta\mathbf{x} \in C$ não pode reduzir $\varphi(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{y}\|^2$, logo $\nabla\varphi(\hat{\mathbf{x}})^\top(\mathbf{x} - \hat{\mathbf{x}}) = (\hat{\mathbf{x}} - \mathbf{y})^\top(\mathbf{x} - \hat{\mathbf{x}}) \ge 0$.

<!--en:5a320c57-->
- **Suficiência:** pela cota da tangente para $\varphi$ convexa, $\varphi(\mathbf{x}) \ge \varphi(\hat{\mathbf{x}}) + (\hat{\mathbf{x}} - \mathbf{y})^\top(\mathbf{x} - \hat{\mathbf{x}}) \ge \varphi(\hat{\mathbf{x}})$.

<!--en:19d25f80-->
::: {.slide title="Demonstrando Que Projeções São Não Expansivas"}

<!--en:ffb1cc92-3-->
[Projeções]{.kicker}

<!--en:eafd7bae-->
Projetar dois pontos em um conjunto convexo fechado $C$ nunca aumenta a distância euclidiana entre eles:

<!--en:ba347460-->
- **Demonstração em três linhas:** some as desigualdades do ângulo obtuso $(\mathbf{x} - \mathbf{u})^\top(\mathbf{v} - \mathbf{u}) \le 0$ e $(\mathbf{y} - \mathbf{v})^\top(\mathbf{u} - \mathbf{v}) \le 0$ (em que $\mathbf{u} = \Pi_C(\mathbf{x}), \mathbf{v} = \Pi_C(\mathbf{y})$) para obter $\|\mathbf{u} - \mathbf{v}\|_2^2 \le (\mathbf{x} - \mathbf{y})^\top(\mathbf{u} - \mathbf{v})$, e aplique Cauchy–Schwarz.

<!--en:f7328b02-->
::: {.slide title="Descida de Gradiente Projetada e Pontos Fixos"}

<!--en:a5da397f-->
[Descida de Gradiente Projetada]{.kicker}

<!--en:9457b46a-->
A **descida de gradiente projetada (PGD)** alterna um passo de gradiente com a projeção euclidiana em $C$:

<!--en:aadb6a96-->
- **Certificado de ponto fixo:** $\mathbf{x}^\star = \Pi_C(\mathbf{x}^\star - \eta\nabla f(\mathbf{x}^\star))$ se e somente se $\nabla f(\mathbf{x}^\star)^\top(\mathbf{x} - \mathbf{x}^\star) \ge 0$ para todo $\mathbf{x} \in C$ (nenhuma direção viável de descida; ótimo global quando $f$ é convexa).

<!--en:618d29f5-->
::: {.slide title="Por Que a PGD Contrai Tão Rápido Quanto a GD Irrestrita"}

<!--en:a5da397f-2-->
[Descida de Gradiente Projetada]{.kicker}

<!--en:407b2fae-->
Adicionar um passo de projeção após cada atualização de gradiente desacelera a convergência? Em uma função $\mu$-fortemente convexa e $L$-suave ($\mu\mathbf{I} \preceq \nabla^2 f(\mathbf{x}) \preceq L\mathbf{I}$), a não expansividade garante *exatamente o mesmo* fator de contração de pior caso $\rho = \max(|1 - \eta\mu|, |1 - \eta L|)$ da descida de gradiente irrestrita:

<!--en:8502c261-->
- **Passo 1: escrever $\mathbf{x}^\star$ como ponto fixo:** $\mathbf{x}^\star = \Pi_C\big(\mathbf{x}^\star - \eta\nabla f(\mathbf{x}^\star)\big)$.

<!--en:4e5e3f43-->
- **Passo 2: eliminar $\Pi_C$ via não expansividade:**
  $$\|\mathbf{x}_{k+1} - \mathbf{x}^\star\| = \big\|\Pi_C(\mathbf{x}_k - \eta\nabla f(\mathbf{x}_k)) - \Pi_C(\mathbf{x}^\star - \eta\nabla f(\mathbf{x}^\star))\big\| \le \big\|(\mathbf{x}_k - \mathbf{x}^\star) - \eta\big(\nabla f(\mathbf{x}_k) - \nabla f(\mathbf{x}^\star)\big)\big\|$$

<!--en:52b8d0d8-->
- **Passo 3: aplicar o teorema fundamental do cálculo:** com $\bar{\mathbf{H}} = \int_0^1 \nabla^2 f(\mathbf{x}^\star + t(\mathbf{x}_k - \mathbf{x}^\star))\,dt$ ($\mu\mathbf{I} \preceq \bar{\mathbf{H}} \preceq L\mathbf{I}$),
  $$\|\mathbf{x}_{k+1} - \mathbf{x}^\star\| \le \big\|(\mathbf{I} - \eta\bar{\mathbf{H}})(\mathbf{x}_k - \mathbf{x}^\star)\big\| \le \max\big(|1 - \eta\mu|,\, |1 - \eta L|\big)\,\|\mathbf{x}_k - \mathbf{x}^\star\|$$

<!--en:09fb2a26-->
::: {.slide title="Dinâmica em Duas Fases da PGD no Vale com κ = 1000"}

<!--en:a5da397f-3-->
[Descida de Gradiente Projetada]{.kicker}

<!--en:f3d08a2a-->
Minimize $f(\mathbf{x}) = \tfrac12(x_1^2 + 1000\,x_2^2)$ sobre o semiespaço $x_1 + x_2 \ge 1$ ($\mathbf{x}^\star = (\frac{1000}{1001}, \frac{1}{1001})$, $\lambda^\star = \frac{1000}{1001}$) usando PGD com $\eta = 1.5 \times 10^{-3}$ a partir de $(3, 4)$:

<!--en:b2b5a5ad-->
- **Por que $738$ passos em vez de $10{,}200$?** Após um primeiro passo projetado, o iterado deriva pelo interior até o passo $732$ na taxa lenta $1 - \eta = 0.9985$. Assim que atinge a reta de fronteira $x_1 + x_2 = 1$ no passo $733$, a quadrática restrita ao longo da reta passa a ter curvatura $500.5$, contraindo por $1 - 500.5\eta = 0.249$ por passo.

<!--en:8745beec-->
::: {.slide title="Projetando no Simplex de Probabilidade (Sparsemax)"}

<!--en:8ffaa442-->
[Projeção no Simplex]{.kicker}

<!--en:80f6d60d-->
Para projetar um vetor de pontuações $\mathbf{y} \in \mathbb{R}^n$ no simplex de probabilidade $\Delta = \{\mathbf{x} \succeq \mathbf{0} : \mathbf{1}^\top\mathbf{x} = 1\}$, resolva $\min_{\mathbf{x} \in \Delta}\tfrac12\|\mathbf{x} - \mathbf{y}\|^2$:

<!--en:538d112d-->
- **Estacionariedade e folga complementar de KKT:** com multiplicador $\tau$ em $\sum_i x_i = 1$ e $\lambda_i \ge 0$ em $-x_i \le 0$, a estacionariedade $x_i - y_i + \tau - \lambda_i = 0$ e $\lambda_i x_i = 0$ reduzem-se a $x_i^\star = \max(y_i - \tau,\, 0)$, em que $\tau$ é determinado de modo único pelo orçamento de soma unitária:
  $$\sum_{i=1}^n \max(y_i - \tau,\, 0) = 1$$

<!--en:b39abe67-->
- **Ordenação e limiarização exatas em $O(n\log n)$:** ordene $u_1 \ge \cdots \ge u_n$, forme $\tau_k = \frac{1}{k}\big(\sum_{j=1}^k u_j - 1\big)$ e escolha o maior $k$ com $u_k > \tau_k$.

<!--en:b3b793df-->
::: {.slide title="Certificando Projeções no Simplex via Testes nos Vértices"}

<!--en:8ffaa442-2-->
[Projeção no Simplex]{.kicker}

<!--en:9338f552-->
Como $x_i(\tau) = \max(y_i - \tau, 0)$ e $\lambda_i(\tau) = \max(0, \tau - y_i)$ satisfazem estacionariedade, viabilidade dual e folga complementar para *todo* escalar $\tau$, verificar apenas esses três resíduos KKT pode ser enganado por um $\tau$ incorreto:

<!--en:a3bd6bd8-->
- Apenas o orçamento de soma unitária $\sum_i x_i = 1$ e o certificado do ângulo obtuso testado nos $n$ vértices do simplex $\mathbf{e}_i$, $\max_{1 \le i \le n}(\mathbf{y} - \mathbf{x}^\star)^\top(\mathbf{e}_i - \mathbf{x}^\star) \le 0$, certificam que $\mathbf{x}^\star = \Pi_\Delta(\mathbf{y})$.

<!--en:a7174e79-->
::: {.slide title="Por Que a Descida por Subgradiente Não Produz Esparsidade"}

<!--en:f48e9910-->
[Operadores Proximais]{.kicker}

<!--en:b9c976c0-->
O **lasso** minimiza $F(\mathbf{w}) = \tfrac12\|\mathbf{A}\mathbf{w} - \mathbf{b}\|_2^2 + \lambda\|\mathbf{w}\|_1$ ($\mathbf{A} \in \mathbb{R}^{100 \times 8}$, $5$ pesos nulos plantados, $\lambda = 3$). O que acontece se executarmos a descida por subgradiente $\mathbf{w}_{k+1} = \mathbf{w}_k - \eta\big(\mathbf{A}^\top(\mathbf{A}\mathbf{w}_k - \mathbf{b}) + \lambda\,\mathrm{sign}(\mathbf{w}_k)\big)$ com $\eta = 1/L$?

<!--en:a33a045c-->
**Por que os passos de subgradiente oscilam em torno de zero:** em uma coordenada nula plantada, o gradiente suave tem magnitude $< \lambda$, de modo que o salto do subgradiente $\pm\eta\lambda$ o supera e inverte o sinal da coordenada em quase todo passo, deixando $0$ zeros exatos.

<!--en:f53f0da1-->
::: {.slide title="Limiarização Suave e o Operador Proximal"}

<!--en:f48e9910-2-->
[Operadores Proximais]{.kicker}

<!--en:d30e774d-->
O **operador proximal** minimiza uma penalidade convexa não suave $\psi(\mathbf{x})$ contra uma amarra quadrática em torno de $\mathbf{z}$:

<!--en:ea1bbf69-->
- **Limiarização suave 1D ($\psi(x) = \lambda|x|$):** pela regra de Fermat $0 \in \lambda\partial|x| + (x - z)$, $\mathrm{prox}_{\lambda|\cdot|}(z) = \mathrm{sign}(z)\max(|z| - \lambda, 0)$, com uma **zona morta** exatamente nula para $|z| \le \lambda$.

<!--en:e65d17ab-->
::: {.slide title="Descida de Gradiente Proximal (ISTA) Recupera Zeros Exatos"}

<!--en:f48e9910-3-->
[Operadores Proximais]{.kicker}

<!--en:e94d170e-->
Para funções objetivo compostas $F(\mathbf{w}) = s(\mathbf{w}) + \psi(\mathbf{w})$ em que $s$ é convexa e $L$-suave e $\psi$ é convexa fechada própria, a **descida de gradiente proximal** minimiza a cota superior quadrática de $L$-suavidade de $s$ somada à penalidade *exata* $\psi$:

<!--en:1e49517a-->
- Quando $\psi(\mathbf{w}) = \lambda\|\mathbf{w}\|_1$, essa atualização é o **ISTA** (*Iterative Shrinkage-Thresholding Algorithm*): sua zona morta $[-\eta\lambda, \eta\lambda]$ absorve a amplitude exata de oscilação da descida por subgradiente, recuperando de forma limpa todos os $5$ zeros plantados.

<!--en:32fc2098-->
::: {.slide title="Descida Cíclica por Coordenadas no Lasso"}

<!--en:07d2c9a4-->
[Descida por Coordenadas]{.kicker}

<!--en:81f2c977-->
Como $\|\mathbf{w}\|_1 = \sum_{j=1}^d |w_j|$ se separa entre as coordenadas, minimizar o lasso ao longo de um único peso $w_j$ (com resíduo parcial $\mathbf{r}_{-j} = \mathbf{b} - \sum_{i \neq j}\mathbf{a}_i w_i$ e correlação $c_j = \mathbf{a}_j^\top\mathbf{r}_{-j}$) tem forma fechada exata:

<!--en:a4b62c49-->
- **Por que varreduras por coordenadas superam o ISTA:** cada passo por coordenada usa a curvatura de sua própria coluna $L_j = \|\mathbf{a}_j\|_2^2 \approx 100$ em vez do teto global de autovalor $L = \lambda_{\max}(\mathbf{A}^\top\mathbf{A}) \approx 160$, atingindo $10^{-8}$ em $4$–$6$ passagens vs. $12$–$25$ para o ISTA.

<!--en:6e44ef82-->
::: {.slide title="Teste de Conceitos: KKT, Projeção no Simplex e Prox"}

<!--en:26a317d8-->
[Teste de Conceitos]{.kicker}

<!--en:e713842f-->
Resolva estes três cálculos usando as regras de KKT e do operador proximal:

<!--en:1b806048-->
1. Projetamos $\mathbf{y}_1 = (1.5, 2.0)$ e $\mathbf{y}_2 = (0.3, 0.4)$ no disco unitário $g(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|_2^2 - 1) \le 0$. Quais são o ponto ótimo $\mathbf{x}^\star$ e o multiplicador KKT $\lambda^\star$ para cada um?

<!--en:9426e669-->
2. Projete o vetor de pontuações $\mathbf{y} = (0.9, 0.5, -0.2)$ no simplex de probabilidade $\Delta$: quais coordenadas sobrevivem ($k$), qual é o limiar $\tau$ e quanto vale $\Pi_\Delta(\mathbf{y})$?

<!--en:66611403-->
3. Avalie o operador de limiarização suave $\mathrm{prox}_{\lambda|\cdot|}(z)$ com $\lambda = 0.7$ em $z = 0.5$ e em $z = -2.0$.

<!--en:59d4060d-->
**Respostas:** **(1)** $\|\mathbf{y}_1\|_2 = 2.5 > 1$ (ativa): $\lambda^\star = 2.5 - 1 = \mathbf{1.5}$ e $\mathbf{x}^\star = \mathbf{y}_1 / 2.5 = \mathbf{(0.6, 0.8)}$. $\|\mathbf{y}_2\|_2 = 0.5 < 1$ (inativa): $\lambda^\star = \mathbf{0}$ e $\mathbf{x}^\star = \mathbf{(0.3, 0.4)}$. **(2)** Limiares candidatos $\tau_k = (\sum_{j \le k} y_j - 1)/k$: $\tau_1 = -0.1 < 0.9$ (válido), $\tau_2 = (1.4 - 1)/2 = 0.2 < 0.5$ (válido), $\tau_3 = 0.2/3 \approx 0.067 \not< -0.2$ (inválido). Assim, $k = 2$, $\tau = \mathbf{0.2}$ e $\Pi_\Delta(\mathbf{y}) = \mathbf{(0.7, 0.3, 0.0)}$. **(3)** Em $z = 0.5$, $|0.5| \le 0.7$ cai na zona morta, logo $\mathrm{prox}_{0.7|\cdot|}(0.5) = \mathbf{0}$. Em $z = -2.0$, $\mathrm{prox}_{0.7|\cdot|}(-2.0) = -(2.0 - 0.7) = \mathbf{-1.3}$.

<!--en:c6788622-->
::: {.slide title="Resumo: Otimização com Restrições e Operadores"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:fc612d2e-->
| Problema / método | Condição matemática / atualização | Garantia de otimalidade / taxa | Papel em aprendizado profundo e ML |

<!--en:f2b24e1f-->
| **Lagrange com igualdade** | $\nabla f(\mathbf{x}^\star) + \sum_j \nu_j^\star \nabla h_j(\mathbf{x}^\star) = \mathbf{0}$, $h_j = 0$ | Necessária sob LICQ; $\nu_j^\star = -\partial p^\star/\partial b_j$ | Projeções em hiperplanos, restrições de normalização |

<!--en:5747d380-->
| **KKT com desigualdade** | Estacionariedade, viab. primal/dual ($\lambda_i^\star \ge 0$), $\lambda_i^\star g_i(\mathbf{x}^\star) = 0$ | Suficiente para problemas convexos; necessária sob Slater | Corte de gradiente, SVMs, regularização por orçamento de norma |

<!--en:82ba748b-->
| **Projeção euclidiana $\Pi_C$** | $(\mathbf{y} - \Pi_C(\mathbf{y}))^\top(\mathbf{x} - \Pi_C(\mathbf{y})) \le 0\;\forall\mathbf{x}\in C$ | Única e não expansiva ($\|\Pi_C(\mathbf{x}) - \Pi_C(\mathbf{y})\| \le \|\mathbf{x}-\mathbf{y}\|$) | PGD $\mathbf{x}_{k+1} = \Pi_C(\mathbf{x}_k - \eta\nabla f(\mathbf{x}_k))$ contrai pelo menos tão rápido quanto GD (mesmo $\rho$) |

<!--en:950ef665-->
| **Projeção no simplex** | $x_i^\star = \max(y_i - \tau, 0)$ com $\sum_i x_i^\star = 1$ | Ordenação e limiarização exatas em $O(n\log n)$ | Pesos de atenção `sparsemax` com elementos exatamente nulos |

<!--en:4db68f42-->
| **Gradiente proximal (ISTA)** | $\mathbf{w}_{k+1} = \mathrm{prox}_{\eta\psi}(\mathbf{w}_k - \eta\nabla s(\mathbf{w}_k))$ | $O(1/k)$ convexo, linear $(1-\mu/L)^k$ fortemente convexo | Limiarização suave $\mathrm{prox}_{\lambda\|\cdot\|_1}$ cria esparsidade exata nos pesos |
