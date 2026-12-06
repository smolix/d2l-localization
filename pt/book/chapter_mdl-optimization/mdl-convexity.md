<!--en:75c07670-->
# Convexidade

<!--en:ff8ee6bf-->
Quando uma execução de treinamento termina, geralmente sabemos apenas uma coisa sobre o ponto em que ela parou: a perda já não diminui ali. A descida de gradiente com um tamanho de passo seguro alcança de forma confiável um ponto assim, no qual o gradiente é quase zero (veja a :numref:`sec_mdl-gradient-based-optimization`), e o método de Newton chega lá mais rápido, mesmo quando o ponto estacionário acaba sendo um ponto de sela (veja a :numref:`sec_mdl-curvature-methods`). Nenhuma dessas garantias nos diz se um ponto muito melhor está escondido em outro lugar. Nesta seção, perguntamos quando um ponto estacionário é de fato o melhor ponto disponível e quão rápido a descida de gradiente converge para ele.

<!--en:3c25e1d1-->
Um simples experimento unidimensional mostra que essa não é uma pergunta ociosa. Suponha que executemos exatamente o mesmo laço de descida de gradiente a partir de $500$ pontos iniciais aleatórios, primeiro na tigela $f(x) = (x - \tfrac12)^2$ e depois no poço duplo inclinado $\phi(x) = (x^2 - 1)^2 + x/2$. Na tigela, todas as execuções chegam ao mesmo minimizador. No poço duplo, quase metade das execuções fica presa em um vale mais raso cuja perda está quase uma unidade inteira acima do mínimo global. Essas execuções retidas ainda têm gradiente nulo — que é tudo o que uma garantia de estacionariedade promete — e olhar apenas para o gradiente não dá pista alguma de que existe um vale mais profundo por perto.

<!--en:2e54a59c-->
A diferença entre as duas funções resume-se a uma única propriedade geométrica. Toda corda traçada entre dois pontos da tigela fica acima de seu gráfico, ao passo que o poço duplo possui cordas que passam abaixo da curva. Funções cujas cordas ficam sempre sobre ou acima de seu gráfico são chamadas de *convexas*, e para elas nossa pergunta inicial recebe a resposta mais limpa possível: todo mínimo local é um mínimo global. A demonstração leva apenas três linhas (veja a :numref:`subsec_mdl-local-global`). Por trás dela está um fato ainda mais útil: qualquer reta tangente a uma função convexa permanece abaixo do gráfico em todo o domínio, de modo que a informação local em um único ponto restringe a função em toda parte. Somar essa cota da tangente ao longo dos iterados da descida de gradiente fornece taxas de convergência válidas a partir de qualquer ponto inicial. Tomar sua média em relação a uma variável aleatória fornece a desigualdade de Jensen, uma ferramenta essencial dos capítulos de probabilidade e teoria da informação.

<!--en:7a9de611-->
Cobrimos bastante terreno aqui, e nem todo resultado tem o mesmo peso. Vale manter três ideias na ponta da língua: a cota inferior da tangente, o fato de que mínimos locais são globais e a taxa de convergência linear da descida de gradiente — cuja demonstração apoia-se em uma única desigualdade que sobrevive mesmo quando a convexidade falha. Começamos com conjuntos convexos e três testes equivalentes para funções convexas, deduzimos suas principais consequências e reunimos um breve cálculo de regras para reconhecer perdas convexas. Como as perdas de redes profundas não são convexas, encerramos perguntando quais partes da teoria se estendem a elas. Se você estiver com pressa, pode ler as condições da corda e da tangente na :numref:`subsec_mdl-three-lenses` e pular direto para a :numref:`subsec_mdl-why-convexity-matters`. Dois exemplos nos acompanharão ao longo de toda a seção: a quadrática recorrente do capítulo $\tfrac12(x_1^2 + 1000\,x_2^2)$, para medir taxas de convergência, e o poço duplo $\phi$, que reprova em todos os testes de convexidade que lhe aplicamos.

<!--en:3896d366-->
## Conjuntos Convexos

<!--en:b850c450-->
Como funções convexas são definidas ao longo de segmentos de reta entre pontos de seu domínio, começamos pelos conjuntos em que esses pontos vivem. O domínio de uma perda, a região viável de um problema com restrições e o conjunto de todos os minimizadores são todos conjuntos. Felizmente, precisamos apenas de um pequeno conjunto de ferramentas: uma definição, três famílias padrão de exemplos e uma regra para construir novos conjuntos convexos a partir de conjuntos existentes.

<!--en:21ba3fb9-->
### Definição e Exemplos

<!--en:89f8bc2d-->
Geometricamente, um conjunto é convexo se o segmento de reta que liga quaisquer dois de seus pontos permanece inteiramente dentro do conjunto. Formalmente, um conjunto $C \subseteq \mathbb{R}^d$ de pontos $d$-dimensionais é **convexo** se

<!--en:274230d2-->
À medida que $\theta$ varia de $1$ a $0$, a combinação $\theta\mathbf{x} + (1-\theta)\mathbf{y}$ varre o segmento de reta de $\mathbf{x}$ até $\mathbf{y}$. A :numref:`fig_mdl-opt-convex-vs-nonconvex-set` contrasta um conjunto convexo com uma meia-lua não convexa e ilustra os dois conjuntos convexos que aparecem com maior frequência no aprendizado profundo: o simplex de probabilidade e um semiespaço.

<!--en:eb0bdfd1-->
![Conjuntos convexos versus não convexos. Esquerda: um conjunto convexo, no qual o segmento entre quaisquer dois pontos permanece dentro dele. Centro: uma meia-lua não convexa, na qual uma corda entre dois de seus pontos passa por fora do conjunto. Direita: o simplex de probabilidade $\{\mathbf{p}\succeq0,\ \mathbf{1}^\top\mathbf{p}=1\}$ e um semiespaço $\{\mathbf{x}:\mathbf{a}^\top\mathbf{x}\leq b\}$, ambos convexos.](../img/mdl-opt-convex-vs-nonconvex-set.svg)

<!--en:f2f3f9c0-->
Para ver o que a definição exclui, considere a coroa circular $\{\mathbf{x} : 1 \le \|\mathbf{x}\| \le 2\}$. Ela contém tanto $(\tfrac32, 0)$ quanto $(-\tfrac32, 0)$, mas o ponto médio entre eles é a origem, que cai no buraco central. Um único ponto médio ausente basta para violar a :eqref:`eq_mdl-opt-convex-set`.

<!--en:4fa3d563-->
Três famílias de conjuntos convexos cobrem quase tudo o que encontramos neste capítulo. Primeiro, qualquer hiperplano $\{\mathbf{x} : \mathbf{a}^\top\mathbf{x} = b\}$ e qualquer semiespaço $\{\mathbf{x} : \mathbf{a}^\top\mathbf{x} \le b\}$ são convexos porque $\mathbf{a}^\top\mathbf{x}$ é linear: uma média ponderada de dois números iguais a $b$ (ou no máximo iguais a $b$) é novamente igual a $b$ (ou no máximo igual a $b$). Segundo, qualquer bola de norma $\{\mathbf{x} : \|\mathbf{x}\| \le r\}$ é convexa pela desigualdade triangular e pela homogeneidade, $\|\theta\mathbf{x} + (1-\theta)\mathbf{y}\| \le \theta\|\mathbf{x}\| + (1-\theta)\|\mathbf{y}\| \le r$. Essa única verificação cobre tanto as bolas $\ell_2$ do decaimento de pesos e do corte de gradiente quanto as bolas $\ell_1$ da regularização indutora de esparsidade. A terceira família é o simplex de probabilidade $\Delta = \{\mathbf{p} \in \mathbb{R}^d : \mathbf{p} \succeq 0,\ \mathbf{1}^\top\mathbf{p} = 1\}$, em que $\mathbf{p} \succeq 0$ significa que todo elemento é não negativo. Pesos de atenção, probabilidades de classes e pesos de mistura vivem todos no simplex $\Delta$, e sua convexidade decorre imediatamente de nossa próxima regra.

<!--en:3df53121-->
### Novos Conjuntos Convexos a Partir de Antigos

<!--en:e068cc9e-->
A interseção de qualquer coleção de conjuntos convexos, finita ou infinita, é sempre convexa. Se dois pontos pertencem à interseção, então pertencem a cada conjunto da coleção, de modo que o segmento entre eles permanece dentro de cada conjunto e, portanto, dentro da interseção. Intuitivamente, um conjunto convexo não tem reentrâncias, e recortar um conjunto sem reentrâncias com outro conjunto sem reentrâncias não pode criar uma. Uniões, por outro lado, não têm tal garantia: $[0,1] \cup [2,3]$ é a união de dois intervalos convexos, mas o segmento de $1$ a $2$ sai do conjunto.

<!--en:f6a475ab-->
Essa única regra de interseção certifica dois conjuntos centrais de uma só vez. O simplex de probabilidade é a interseção de um hiperplano ($\mathbf{1}^\top\mathbf{p} = 1$) com $d$ semiespaços ($-p_i \le 0$), logo é convexo. Da mesma forma, o conjunto das matrizes simétricas semidefinidas positivas (PSD) é convexo porque é a interseção de infinitos semiespaços: para cada vetor fixo $\mathbf{z}$, a restrição $\mathbf{z}^\top \mathbf{A} \mathbf{z} \ge 0$ é uma única desigualdade linear nos elementos de $\mathbf{A}$.

<!--en:44646dcb-->
Também podemos construir um conjunto convexo de dentro para fora. A **envoltória convexa** de um conjunto $S$ é a coleção de todas as médias ponderadas $\sum_i \theta_i \mathbf{x}_i$ de pontos $\mathbf{x}_i \in S$ com $\theta_i \ge 0$ e $\sum_i \theta_i = 1$. Ela é convexa e, de fato, é o menor conjunto convexo que contém $S$ (veja o Exercício :exref:`ex_mdl-convexity-prove-jensen-s-finite`). Visto dessa maneira, o simplex de probabilidade é simplesmente a envoltória convexa dos vetores da base canônica $\mathbf{e}_1, \ldots, \mathbf{e}_d$: toda distribuição de probabilidade é uma média ponderada de certezas.

<!--en:533dffd2-->
## Funções Convexas

<!--en:f9e4bff9-->
Assim como um conjunto convexo não tem reentrâncias, uma função convexa é aquela cujo gráfico curva-se para cima sem jamais mergulhar em um segundo vale. Desenvolvemos agora três testes equivalentes de convexidade — exigindo zero, uma e duas derivadas, respectivamente — seguidos de dois refinamentos: a convexidade forte, que governa a velocidade de convergência da descida de gradiente, e os subgradientes, que lidam com perdas dotadas de quinas. Se você guardar apenas um dos três testes, escolha o segundo: a cota inferior da tangente é o motor por trás de quase todas as demonstrações desta seção.

<!--en:8ef3421c-->
### A Condição da Corda

<!--en:e91f5187-->
O primeiro teste não exige derivada alguma, o que significa que se aplica com a mesma facilidade ao valor absoluto e à perda *hinge* quanto a funções objetivo suaves. Uma função $f : C \to \mathbb{R}$ em um domínio convexo $C$ é **convexa** se seu gráfico fica sobre ou abaixo de toda corda que une dois de seus pontos:

<!--en:9857a3e8-->
Aqui o lado esquerdo avalia $f$ em um ponto sobre o segmento entre $\mathbf{x}$ e $\mathbf{y}$, enquanto o lado direito fornece a altura da corda reta que une $(\mathbf{x}, f(\mathbf{x}))$ a $(\mathbf{y}, f(\mathbf{y}))$ diretamente acima daquele ponto. Verifiquemos um caso concreto: para $f(x) = x^2$ com $x = 0$, $y = 2$ e $\theta = \tfrac12$, o gráfico vale $f(1) = 1$, enquanto a corda vale $\tfrac12 \cdot 0 + \tfrac12 \cdot 4 = 2$, e de fato $1 \le 2$. Para $x$, $y$ e $\theta$ arbitrários, expandir os quadrados mostra que a diferença de altura entre a corda e o gráfico é

<!--en:6fdc76d6-->
Assim, $x^2$ é convexa, com uma folga que cresce quadraticamente com a separação entre os dois pontos. Reencontraremos exatamente essa expressão em breve como a variância na desigualdade de Jensen.

<!--en:ba992571-->
Vale dar nome imediatamente a duas noções próximas. Se a desigualdade na :eqref:`eq_mdl-opt-chord` for estrita sempre que $\mathbf{x} \neq \mathbf{y}$ e $\theta \in (0, 1)$, dizemos que $f$ é **estritamente convexa**; se $-f$ for convexa, dizemos que $f$ é **côncava**. Observe que uma função linear $f(x) = x$ é convexa (e côncava), mas não estritamente convexa, porque toda corda coincide exatamente com seu gráfico. Observe também por que o domínio $C$ precisa ser convexo: sem essa exigência, o ponto intermediário $\theta\mathbf{x} + (1-\theta)\mathbf{y}$ poderia nem sequer pertencer ao domínio onde $f$ está definida.

<!--en:6cff0c2c-->
Funções convexas e conjuntos convexos são duas faces da mesma moeda geométrica. O **epígrafo** de $f$ é a região situada sobre e acima de seu gráfico, $\{(\mathbf{x}, t) : t \ge f(\mathbf{x})\}$. Uma função $f$ é convexa se e somente se seu epígrafo é um conjunto convexo, pois uma corda entre dois pontos do epígrafo permanece acima do gráfico exatamente quando a :eqref:`eq_mdl-opt-chord` é satisfeita. A convexidade também passa de funções para conjuntos por meio de seus **conjuntos de subnível** $\{\mathbf{x} \in C : f(\mathbf{x}) \le c\}$: se $f(\mathbf{x}) \le c$ e $f(\mathbf{y}) \le c$, a desigualdade da corda fornece imediatamente $f(\theta\mathbf{x} + (1-\theta)\mathbf{y}) \le \theta c + (1-\theta) c = c$. É por isso que qualquer restrição de desigualdade $g(\mathbf{x}) \le 0$ com $g$ convexa recorta automaticamente uma região viável convexa. A :numref:`fig_mdl-opt-epigraph-sublevel`(a) mostra ambos os conjuntos para uma parábola.

<!--en:51ced664-->
![Epígrafos e conjuntos de subnível. (a) O epígrafo da função convexa $f(x) = \tfrac12 x^2 + \tfrac14$ (sombreado, estendendo-se para cima sem limite) é um conjunto convexo, de modo que a corda entre quaisquer dois de seus pontos permanece dentro dele. Cortar o epígrafo na altura $c$ e projetar no eixo $x$ fornece o conjunto de subnível $\{f \le c\}$. (b) Todo conjunto de subnível de $f(x) = \sqrt{|x|}$ é um intervalo, mas o epígrafo não é convexo: o ponto médio da corda fica abaixo do gráfico.](../img/mdl-opt-epigraph-sublevel.svg)

<!--en:cfa27d6b-->
Tenha cuidado, porém: a recíproca não vale. Todo conjunto de subnível de $f(x) = \sqrt{|x|}$ é um intervalo convexo $\{|x| \le c^2\}$, mas a própria $f$ não é convexa. Em $x = 0$, $y = 1$ e $\theta = \tfrac12$, o gráfico está em $\sqrt{1/2} \approx 0.71$, enquanto a corda passa abaixo dele em $0.5$ (veja a :numref:`fig_mdl-opt-epigraph-sublevel`(b)).

<!--en:2a5e20d5-->
### Mínimos Locais São Globais

<!--en:11cd2ece-->
Notavelmente, apenas a condição da corda já basta para responder à pergunta que formulamos na abertura. A :numref:`fig_mdl-opt-local-equals-global` contrasta as duas paisagens: uma única bacia em uma função objetivo convexa contra duas bacias concorrentes no poço duplo.

<!--en:4d0516ac-->
![(a) Em uma função objetivo convexa, a descida de gradiente com um passo fixo pequeno alcança o minimizador global a partir de qualquer uma das inicializações. (b) Em um poço duplo, a mesma atualização a partir de partidas diferentes alcança mínimos diferentes; as bacias encontram-se no máximo local.](../img/mdl-opt-local-equals-global.svg)

<!--en:14171149-->
**Proposição (mínimos locais são globais).** *Se $f$ é convexa em um conjunto convexo $C$, todo minimizador local de $f$ em $C$ é um minimizador global.*

<!--en:14a5c097-->
**Demonstração.** Seja $\mathbf{x}^\star$ um minimizador local e seja $\mathbf{y} \in C$ qualquer outro ponto. Para $\theta > 0$ suficientemente pequeno, o ponto $\mathbf{z}_\theta = (1-\theta)\mathbf{x}^\star + \theta\mathbf{y}$ ao longo do segmento em direção a $\mathbf{y}$ cai dentro da vizinhança em que $\mathbf{x}^\star$ é mínimo. Combinar a minimalidade local com a desigualdade da corda fornece

<!--en:b27b891b-->
Subtraia $(1-\theta)f(\mathbf{x}^\star)$ de ambos os lados e divida por $\theta > 0$ para obter $f(\mathbf{x}^\star) \le f(\mathbf{y})$. $\blacksquare$

<!--en:6c1143fe-->
O quadro geométrico é igualmente nítido: se existisse em algum ponto de $C$ um ponto $\mathbf{y}$ estritamente melhor, a corda de $\mathbf{x}^\star$ até $\mathbf{y}$ inclinaria para baixo imediatamente, forçando o gráfico a ficar abaixo de $f(\mathbf{x}^\star)$ arbitrariamente perto de $\mathbf{x}^\star$ e contradizendo a minimalidade local.

<!--en:f62d9851-->
Executemos agora o experimento da abertura para ver como a proposição se manifesta numericamente. Aplicamos o mesmo laço de descida de gradiente (tamanho de passo $0.05$, $600$ passos) tanto à tigela $(x - \tfrac12)^2$ quanto ao poço duplo $\phi$, partindo dos mesmos $500$ pontos sorteados uniformemente em $[-1.5, 1.5]$. Como o passo é pequeno, cada iterado desce a encosta sem saltar sobre a bossa central, de modo que uma execução em $\phi$ deve pousar no poço situado do mesmo lado do máximo local em que começou. Calculamos esse máximo local como raiz de $\phi'(x) = 4x^3 - 4x + \tfrac12$ e verificamos se a fração de partidas à sua direita coincide com a fração de execuções que terminam no poço direito mais raso.

<!--en:46aa4227-->
Na tigela, todas as $500$ execuções convergem para $x = 0.5$ a menos de arredondamento numérico. No poço duplo, as execuções dividem-se nitidamente em dois grupos: um em $x \approx -1.0575$ com $\phi \approx -0.515$, e outro em $x \approx 0.9304$ com $\phi \approx 0.483$ — quase uma unidade inteira pior. O máximo local que separa as duas bacias fica em $x \approx 0.127$, de modo que uma fração $(1.5 - 0.127)/3 \approx 0.458$ das partidas uniformes cai à sua direita. Ao longo de diferentes sorteios aleatórios, a proporção observada oscila a poucos pontos percentuais de $46\%$, coincidindo com a previsão dentro do ruído amostral de $500$ partidas.

<!--en:8ec25432-->
Ambos os experimentos executaram exatamente o mesmo otimizador; apenas a função objetivo mudou. A convexidade elimina a segunda bacia, embora por si só não garanta que a descida de gradiente alcance o minimizador — isso ainda exige suavidade e um tamanho de passo seguro, como na :numref:`subsec_mdl-gd-smoothness`.

<!--en:a849caf9-->
### A Condição de Primeira Ordem

<!--en:65c97375-->
A condição da corda tem a virtude de não exigir derivadas, mas as demonstrações em otimização são construídas a partir de gradientes. Quando $f$ é diferenciável, a convexidade assume uma forma equivalente de primeira ordem: o hiperplano tangente em qualquer ponto é um *subestimador global* da função,

<!--en:84f06534-->
Verifique isso em $f(x) = x^2$ no ponto $x = 1$: a reta tangente é $1 + 2(y - 1) = 2y - 1$, e a distância vertical entre o gráfico e a tangente é $y^2 - (2y - 1) = (y - 1)^2 \ge 0$ para todo $y$. Pare para apreciar a força da afirmação na :eqref:`eq_mdl-opt-first-order`: um único gradiente, calculado em um único ponto $\mathbf{x}$, limita $f$ por baixo em todos os demais pontos do domínio. Quase todas as demonstrações no restante desta seção apoiam-se nessa única desigualdade. A :numref:`fig_mdl-opt-chord-above-graph` coloca os dois primeiros testes lado a lado: as cordas ficam acima do gráfico, enquanto as tangentes ficam abaixo dele.

<!--en:992465aa-->
![Duas condições equivalentes. (a) A corda que une dois pontos do gráfico fica acima do gráfico: $f(\theta\mathbf{x}+(1-\theta)\mathbf{y})\le\theta f(\mathbf{x})+(1-\theta)f(\mathbf{y})$. (b) A tangente em qualquer ponto fica abaixo do gráfico: $f(\mathbf{y})\ge f(\mathbf{x})+\nabla f(\mathbf{x})^\top(\mathbf{y}-\mathbf{x})$.](../img/mdl-opt-chord-above-graph.svg)

<!--en:995af2b5-->
### A Condição de Segunda Ordem

<!--en:237024ae-->
Para funções objetivo suaves, a maneira mais rápida de verificar a convexidade costuma ser um teste matricial. Quando $f$ é duas vezes diferenciável em um domínio convexo **aberto** $C$, $f$ é convexa se e somente se sua hessiana é semidefinida positiva em toda parte:

<!--en:767c0037-->
Em uma dimensão, isso se reduz à regra familiar do cálculo $f''(x) \ge 0$: a curva dobra-se para cima. Em $d$ dimensões, diz que todo corte unidimensional que passa por $\mathbf{x}$ dobra-se para cima, já que $\mathbf{v}^\top \nabla^2 f(\mathbf{x})\, \mathbf{v}$ é a segunda derivada de $f$ ao longo da reta na direção $\mathbf{v}$ (veja a :numref:`sec_mdl-multivariable_calculus`).

<!--en:11f5ca83-->
Esse teste matricial resolve imediatamente três exemplos clássicos. Primeiro, uma quadrática $\tfrac12\mathbf{x}^\top \mathbf{A} \mathbf{x} + \mathbf{b}^\top\mathbf{x}$ com $\mathbf{A}$ simétrica tem hessiana constante $\mathbf{A}$, logo é convexa se e somente se $\mathbf{A} \succeq 0$. Segundo, a perda de mínimos quadrados $\tfrac12\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ para uma matriz de projeto $\mathbf{X} \in \mathbb{R}^{n \times d}$ ($n$ exemplos, $d$ pesos) tem hessiana $\mathbf{X}^\top \mathbf{X}$; como $\mathbf{v}^\top \mathbf{X}^\top\mathbf{X} \mathbf{v} = \|\mathbf{X}\mathbf{v}\|^2 \ge 0$ para todo $\mathbf{v}$, mínimos quadrados são sempre convexos (veja a :numref:`subsec_mdl-psd`). Terceiro, as funções escalares $e^x$, $-\log x$ e $x \log x$ são todas convexas em seus domínios, pois suas segundas derivadas $e^x$, $1/x^2$ e $1/x$ são positivas em toda parte.

<!--en:16be4dec-->
Por que fizemos questão de que o domínio $C$ seja aberto? Em um domínio de dimensão menor, importam apenas as direções que permanecem dentro de $C$: por exemplo, $x^2 - y^2$ é convexa quando restrita à reta $y = 0$, embora sua hessiana bidimensional completa seja indefinida.

<!--en:cd477d12-->
Verificamos agora que os três testes selecionam exatamente a mesma classe de funções. A demonstração tem quatro partes curtas, e a segunda é a que vale guardar: aplicar a cota da tangente no ponto *intermediário* de uma corda faz os termos de gradiente se cancelarem — o mesmo truque que usaremos para demonstrar a desigualdade de Jensen.

<!--en:986a4d51-->
**Proposição (as três caracterizações coincidem).** *Seja $f$ diferenciável em um domínio convexo aberto $C$. Então a condição da corda na :eqref:`eq_mdl-opt-chord` e a condição de primeira ordem na :eqref:`eq_mdl-opt-first-order` são equivalentes. Se $f$ é duas vezes diferenciável, ambas são equivalentes a $\nabla^2 f(\mathbf{x}) \succeq 0$ em $C$.*

<!--en:e4bcfe29-->
**Demonstração.** *(Corda $\Rightarrow$ primeira ordem.)* Fixe $\mathbf{x}, \mathbf{y} \in C$ e $\theta \in (0, 1]$. Aplique a desigualdade da corda no ponto intermediário $\mathbf{x} + \theta(\mathbf{y} - \mathbf{x})$, subtraia $f(\mathbf{x})$ de ambos os lados e divida por $\theta$:

<!--en:d53a5641-->
Fazendo $\theta \downarrow 0$, o lado esquerdo aproxima-se da derivada direcional $\nabla f(\mathbf{x})^\top(\mathbf{y} - \mathbf{x})$, resultando na :eqref:`eq_mdl-opt-first-order`.

<!--en:e0c7e4fb-->
*(Primeira ordem $\Rightarrow$ corda.)* Defina $\mathbf{z} = \theta\mathbf{x} + (1-\theta)\mathbf{y}$ e aplique duas vezes a cota inferior da tangente em $\mathbf{z}$, uma vez em direção a cada extremidade:

<!--en:82d30ac3-->
Multiplique a primeira desigualdade por $\theta$, a segunda por $1 - \theta$ e some. Os termos lineares combinam-se em $\nabla f(\mathbf{z})^\top(\theta\mathbf{x} + (1-\theta)\mathbf{y} - \mathbf{z}) = 0$, restando a :eqref:`eq_mdl-opt-chord`.

<!--en:477e3ca3-->
*(Segunda ordem $\Rightarrow$ primeira ordem.)* Restrinja $f$ ao segmento de reta entre $\mathbf{x}$ e $\mathbf{y}$ definindo $g(t) = f(\mathbf{x} + t(\mathbf{y} - \mathbf{x}))$. Sua segunda derivada é $g''(t) = (\mathbf{y} - \mathbf{x})^\top \nabla^2 f(\mathbf{x} + t(\mathbf{y} - \mathbf{x}))\,(\mathbf{y} - \mathbf{x}) \ge 0$. Pelo teorema de Taylor com resto de Lagrange (veja a :numref:`sec_mdl-single_variable_calculus`), $g(1) = g(0) + g'(0) + \tfrac12 g''(\tau)$ para algum $\tau \in (0, 1)$. Descartar o resto não negativo fornece a :eqref:`eq_mdl-opt-first-order`.

<!--en:9e1372f8-->
*(Primeira ordem $\Rightarrow$ segunda ordem.)* Suponha, por contradição, que $\mathbf{v}^\top \nabla^2 f(\mathbf{x})\, \mathbf{v} < 0$ para algum $\mathbf{x} \in C$ e alguma direção $\mathbf{v}$. Expandir $f$ ao longo de $\mathbf{v}$ fornece

<!--en:27160f2f-->
Para $t > 0$ suficientemente pequeno, o termo quadrático negativo domina o resto $o(t^2)$, de modo que $f(\mathbf{x} + t\mathbf{v})$ cai estritamente abaixo do valor da tangente $f(\mathbf{x}) + t \nabla f(\mathbf{x})^\top\mathbf{v}$, contradizendo a :eqref:`eq_mdl-opt-first-order`. $\blacksquare$

<!--en:ef309e68-->
### Uma Verificação Numérica dos Três Testes

<!--en:1d016cbd-->
Coloquemos os três testes em ação numericamente em duas perdas: a função objetivo de mínimos quadrados $f(\mathbf{w}) = \tfrac12\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ com $n = 20$ exemplos aleatórios e $d = 2$ pesos, e o poço duplo $\phi$ de nosso experimento inicial. Para mínimos quadrados, já conhecemos as fórmulas exatas das violações: expandir os quadrados como fizemos para $x^2$ fornece a diferença da corda (gráfico menos corda) igual a $-\tfrac12\theta(1-\theta)\|\mathbf{X}(\mathbf{u} - \mathbf{v})\|^2$ e a diferença da tangente (tangente menos gráfico) igual a $-\tfrac12\|\mathbf{X}(\mathbf{v} - \mathbf{u})\|^2$, ambas não positivas. Para cada perda, o código abaixo amostra $1{,}000$ cordas e tangentes aleatórias em $[-1.5, 1.5]^d$, informa a maior violação de cada tipo e verifica o menor autovalor da hessiana nos pontos amostrados.

<!--en:8db38376-->
Para mínimos quadrados, nenhuma corda amostrada passa abaixo do gráfico, nenhuma tangente sobe acima dele e os autovalores da hessiana permanecem positivos, tal como a álgebra previu. O poço duplo reprova nos três testes: sua pior corda passa quase uma unidade abaixo do gráfico entre pontos nos dois vales, suas tangentes atravessam a curva e sua segunda derivada cai perto de $-4$ na bossa central, em que $\phi''(0) = -4$. Observe, contudo, uma assimetria entre os testes. A amostragem aleatória pode *refutar* a convexidade — uma única corda ruim é um contraexemplo completo para $\phi$ — mas jamais pode *demonstrar* a convexidade; para mínimos quadrados, ela apenas deixou de encontrar uma violação. O que demonstra a convexidade para mínimos quadrados é o teste da hessiana, pois $\mathbf{X}^\top \mathbf{X}$ é a mesma matriz PSD em todo $\mathbf{w}$.

<!--en:f2f22fcf-->
### Convexidade Estrita e Forte

<!--en:a6b7b66f-->
A simples convexidade ainda permite trechos arbitrariamente planos, e em um trecho plano a descida de gradiente pode arrastar-se de forma arbitrariamente lenta. Para garantir convergência rápida, precisamos de uma curvatura que permaneça limitada longe de zero em toda parte. Três funções simples ilustram essa hierarquia, mostrada na :numref:`fig_mdl-opt-convexity-hierarchy`(a). A reta $f(x) = x$ é convexa, mas não estritamente convexa, pois suas cordas repousam diretamente sobre o gráfico. A quártica $x^4$ é estritamente convexa — sua segunda derivada $12x^2$ anula-se apenas em $0$, de modo que sua inclinação cresce estritamente em toda parte — mas $f''(0) = 0$ a deixa completamente plana no minimizador. A quadrática $x^2$, em contraste, possui curvatura constante $f''(x) = 2$ em todo ponto.

<!--en:ffcfe37f-->
A convexidade forte transforma essa observação em uma cota quantitativa. Para $\mu > 0$, uma função $f$ é **$\mu$-fortemente convexa** se subtrair uma quadrática de curvatura $\mu$ deixar uma função convexa — isto é, se $h(\mathbf{x}) = f(\mathbf{x}) - \tfrac{\mu}{2}\|\mathbf{x}\|^2$ for convexa. Quando $f$ é diferenciável, aplicar a condição de primeira ordem a $h$ (cujo gradiente é $\nabla f(\mathbf{x}) - \mu\mathbf{x}$) e usar a identidade $\|\mathbf{y}\|^2 - \|\mathbf{x}\|^2 - 2\mathbf{x}^\top(\mathbf{y} - \mathbf{x}) = \|\mathbf{y} - \mathbf{x}\|^2$ produz a desigualdade equivalente

<!--en:a585a5b1-->
Geometricamente, o gráfico de $f$ deve ficar não apenas acima de sua reta tangente em $\mathbf{x}$, mas acima de uma parábola de curvatura $\mu$ tangente a ela nesse ponto. Aplicar a condição de segunda ordem a $h$ fornece o teste matricial: uma função $f$ duas vezes diferenciável é $\mu$-fortemente convexa se e somente se $\nabla^2 f(\mathbf{x}) \succeq \mu\mathbf{I}$ em toda parte, em que $\mathbf{I}$ é a matriz identidade. Assim, $x^2$ é $2$-fortemente convexa, ao passo que $x^4$ deixa de ser fortemente convexa em qualquer vizinhança de $0$ porque $f''(0) = 0 < \mu$ para todo $\mu > 0$. Note também um bônus prático: somar a penalidade *ridge* $\tfrac{\lambda}{2}\|\mathbf{w}\|^2$ a qualquer perda convexa torna imediatamente a soma $\lambda$-fortemente convexa, pois subtrair $\tfrac{\lambda}{2}\|\mathbf{w}\|^2$ recupera a perda convexa original. O decaimento de pesos não apenas encolhe os parâmetros; ele garante convexidade forte.

<!--en:93c9238c-->
![(a) Convexa, estritamente convexa, fortemente convexa: $x$ tem cordas sobre o gráfico, $x^4$ é plana na origem, $x^2$ curva-se em toda parte. (b) Uma função $\mu$-fortemente convexa e $L$-suave, aqui $f(x)=\tfrac12x^2+3\log\cosh x$, fica entre duas parábolas tangentes em $x_0=1$, com curvaturas $\mu=1$ e $L=4$; a razão entre elas é $\kappa$.](../img/mdl-opt-convexity-hierarchy.svg)

<!--en:d5ffa2c7-->
A convexidade forte é a contrapartida natural da suavidade. Lembre-se da :numref:`subsec_mdl-gd-smoothness` que $f$ é **$L$-suave** quando seu gradiente é $L$-Lipschitz, $\|\nabla f(\mathbf{x}) - \nabla f(\mathbf{y})\| \le L\|\mathbf{x} - \mathbf{y}\|$; para uma função convexa duas vezes diferenciável, isso significa $\nabla^2 f \preceq L\mathbf{I}$. A suavidade coloca um teto quadrático acima do gráfico, $f(\mathbf{y}) \le f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y} - \mathbf{x}) + \tfrac{L}{2}\|\mathbf{y} - \mathbf{x}\|^2$, enquanto a convexidade forte coloca um piso quadrático dado pela :eqref:`eq_mdl-opt-strong-convexity` por baixo dele. Juntas, elas ensanduícham $f$ entre duas parábolas tangentes de curvaturas $\mu$ e $L$, como ilustrado na :numref:`fig_mdl-opt-convexity-hierarchy`(b) para $f(x) = \tfrac12 x^2 + 3\log\cosh x$, cuja segunda derivada $f''(x) = 1 + 3/\cosh^2 x$ varia entre $\mu = 1$ e $L = 4$.

<!--en:fed5d6cb-->
A razão $\kappa = L/\mu$ é o **número de condicionamento**, generalizando a razão de autovalores que encontramos para quadráticas na :numref:`subsec_mdl-quadratic-model`. Em nossa quadrática recorrente $\tfrac12(x_1^2 + 1000\,x_2^2)$, as curvaturas extremas são $\mu = 1$ e $L = 1000$, resultando em $\kappa = 10^3$.

<!--en:c8455b4b-->
### Subgradientes

<!--en:69d13674-->
Perdas importantes como a norma $\ell_1$, $\|\mathbf{x}\|_1$, e a perda *hinge*, $\max(0, 1 - z)$, possuem quinas agudas nas quais não existe gradiente e a :eqref:`eq_mdl-opt-first-order` não pode ser escrita tal como enunciada. Em vez de abrir mão da cota da tangente, preservamos a *função* que o gradiente cumpria — produzir um subestimador linear global — e transformamos essa função em definição. Um vetor $\mathbf{g}$ é um **subgradiente** de $f$ em $\mathbf{x}$ se

<!--en:46e4a657-->
O conjunto de todos os subgradientes em $\mathbf{x}$ é chamado de **subdiferencial**, denotado por $\partial f(\mathbf{x})$. Onde quer que uma função convexa $f$ seja diferenciável, o subdiferencial reduz-se a um único vetor, $\{\nabla f(\mathbf{x})\}$. Em uma quina, porém, ele se abre em um leque inteiro de inclinações de suporte (veja a :numref:`fig_mdl-opt-subgradient-fan`). Para $f(x) = |x|$ em $x = 0$, toda inclinação $g \in [-1, 1]$ satisfaz $|y| \ge g y$ para todo $y$, logo $\partial f(0) = [-1, 1]$; de modo análogo, para a perda *hinge* $\max(0, 1 - z)$ na quina $z = 1$, obtemos $\partial f(1) = [-1, 0]$.

<!--en:1c09a385-->
![Na quina de $f(x) = |x|$ o gradiente não existe, mas o subdiferencial é um conjunto: toda inclinação $g \in \left(-1, 1\right)$ define uma reta suporte abaixo do V, e as duas inclinações extremas $\pm 1$ coincidem com os próprios ramos, de modo que $\partial f(0)$ é todo o intervalo de $-1$ a $1$. O elemento de inclinação nula (laranja) é o certificado de otimalidade $0 \in \partial f(0)$: a quina é um mínimo certificado sem diferenciabilidade.](../img/mdl-opt-subgradient-fan.svg)

<!--en:656c7b8d-->
Isso fornece imediatamente um teste de otimalidade livre de derivadas: $\mathbf{x}^\star$ minimiza $f$ se e somente se $\mathbf{0} \in \partial f(\mathbf{x}^\star)$. A demonstração é uma tautologia de uma linha: substituir $\mathbf{g} = \mathbf{0}$ na :eqref:`eq_mdl-opt-subgradient` lê-se $f(\mathbf{y}) \ge f(\mathbf{x}^\star)$ para todo $\mathbf{y}$, que é literalmente a definição de minimizador global.

<!--en:e58b5bd5-->
Toda função convexa possui sempre um subgradiente? Em todo ponto interior de seu domínio, sim — um fato no qual nos apoiaremos para demonstrar a desigualdade de Jensen. Em uma dimensão, o motivo é elementar. Para quaisquer três pontos $a < b < c$ em um intervalo aberto em que $f$ é convexa, rearranjar a desigualdade da corda em $b$ fornece

<!--en:c948b032-->
o que significa que as inclinações das cordas são não decrescentes da esquerda para a direita. Consequentemente, o quociente de diferenças $q(x) = (f(x) - f(x_0))/(x - x_0)$ em qualquer ponto interior $x_0$ é não decrescente em $x$, de modo que seus limites laterais — as derivadas à esquerda e à direita $f'_-(x_0) \le f'_+(x_0)$ — existem ambos e são finitos. Toda inclinação $g \in [f'_-(x_0), f'_+(x_0)]$ é um subgradiente: para $y > x_0$, temos $q(y) \ge f'_+(x_0) \ge g$, o que se rearranja em $f(y) \ge f(x_0) + g(y - x_0)$, e o caso $y < x_0$ é simétrico.

<!--en:4db7a88a-->
A mesma garantia estende-se a $d$ dimensões: em todo ponto interior de seu domínio, uma função convexa possui pelo menos um subgradiente, de modo que sempre cabe um hiperplano suporte sob seu gráfico (:citet:`Rockafellar.1970`; :citet:`Boyd.Vandenberghe.2004`, seção 2.5). Usaremos esse resultado sem demonstração. Tenha em mente, contudo, que como direção de busca um subgradiente é muito mais fraco que um gradiente verdadeiro: dar um passo ao longo de $-\mathbf{g}$ não precisa diminuir $f$ em absoluto (no mínimo $x = 0$ de $|x|$, o subgradiente válido $g = \tfrac12$ leva a $-\eta/2$, aumentando a perda). Por essa razão, o método do subgradiente exige tamanhos de passo decrescentes e converge lentamente, com o erro caindo apenas à taxa $1/\sqrt{k}$.

<!--en:06502333-->
## Consequências da Convexidade

<!--en:e1c57cd9-->
O restante deste livro apoia-se em três grandes consequências da convexidade, e todas as três brotam da mesma fonte geométrica: uma reta ou um hiperplano suporte que limita a função por baixo em toda parte. Tomada em média sobre uma variável aleatória, essa cota produz a desigualdade de Jensen. Avaliada em um ponto estacionário, ela certifica a otimalidade global — refinando o que a :numref:`subsec_mdl-local-global` deduziu apenas a partir da condição da corda. Somada ao longo dos passos da descida de gradiente, ela transforma progresso local em taxas globais de convergência. A desigualdade de Jensen é independente do restante; portanto, se você estiver lendo puramente com foco em otimização, pode pular diretamente para a próxima subseção.

<!--en:89da2f99-->
### A Desigualdade de Jensen

<!--en:7cef0fc3-->
Perdas esperadas, log-verossimilhanças médias e divergências KL deparam-se todas com a mesma pergunta básica: como uma função de uma média se compara com a média da função? O exemplo mais simples de dois pontos mostra para que lado aponta a desigualdade. Suponha que $Z$ assuma os valores $0$ e $2$ com probabilidade $\tfrac12$ cada, e seja $f(x) = x^2$. Avaliar $f$ na média fornece $f(\mathbb{E}[Z]) = f(1) = 1$, ao passo que calcular a média de $f$ sobre os resultados fornece $\mathbb{E}[f(Z)] = \tfrac12 \cdot 0 + \tfrac12 \cdot 4 = 2$. A diferença de $1$ é simplesmente a variância de $Z$; de fato, para $f(x) = x^2$, a diferença $\mathbb{E}[Z^2] - (\mathbb{E}[Z])^2$ é sempre a variância. Volte à :numref:`fig_mdl-opt-chord-above-graph`(a): a desigualdade da corda faz exatamente essa comparação para uma distribuição de dois pontos com pesos $\theta$ e $1 - \theta$, e a folga $\theta(1-\theta)(x - y)^2$ que calculamos antes para $x^2$ é a variância dessa distribuição.

<!--en:865080bc-->
Nada nesse argumento se restringe a dois pontos. Aplicar a :eqref:`eq_mdl-opt-chord` por indução (veja o Exercício :exref:`ex_mdl-convexity-prove-jensen-s-finite`) fornece a forma finita

<!--en:1c0a0085-->
Como pesos não negativos que somam um definem uma distribuição de probabilidade discreta sobre os pontos $\mathbf{x}_i$, a generalização natural substitui a média finita por uma esperança arbitrária.

<!--en:ec16afbb-->
**Proposição (desigualdade de Jensen).** *Seja $f$ convexa em um conjunto convexo $C \subseteq \mathbb{R}^d$, e seja $\mathbf{Z}$ um vetor aleatório assumindo valores em $C$, com $\mathbb{E}\|\mathbf{Z}\| < \infty$ e média $\mathbf{m} = \mathbb{E}[\mathbf{Z}]$ no interior de $C$. Então*

<!--en:3485b54c-->
*Se $f$ é estritamente convexa, vale a igualdade se e somente se $\mathbf{Z} = \mathbf{m}$ com probabilidade um.*

<!--en:4cb30ec0-->
**Demonstração.** Como $\mathbf{m}$ pertence ao interior de $C$, $f$ possui pelo menos um subgradiente $\mathbf{g} \in \partial f(\mathbf{m})$. O hiperplano suporte em $\mathbf{m}$ limita $f$ para todos os resultados simultaneamente: pela :eqref:`eq_mdl-opt-subgradient`,

<!--en:7ff0f251-->
Agora tome a esperança em ambos os lados. Como $\mathbb{E}[\mathbf{Z} - \mathbf{m}] = \mathbf{0}$, o termo linear desaparece, restando $\mathbb{E}[f(\mathbf{Z})] \ge f(\mathbf{m})$. Quando $f$ é estritamente convexa, esse hiperplano suporte toca o gráfico *apenas* em $\mathbf{m}$: se também o tocasse em algum $\mathbf{x} \neq \mathbf{m}$, a convexidade estrita forçaria $f\bigl(\tfrac{\mathbf{x} + \mathbf{m}}{2}\bigr) < \tfrac12 f(\mathbf{x}) + \tfrac12 f(\mathbf{m})$, colocando o gráfico estritamente abaixo do hiperplano suporte no ponto médio, uma contradição. Portanto, a desigualdade pontual é estrita sempre que $\mathbf{Z} \neq \mathbf{m}$, de modo que a igualdade em esperança força $\mathbf{Z} = \mathbf{m}$ com probabilidade um. $\blacksquare$

<!--en:8ec1afc7-->
Como bônus, a mesma cota pontual mostra que $f(\mathbf{Z})$ é limitada inferiormente por uma variável aleatória integrável, de modo que $\mathbb{E}[f(\mathbf{Z})]$ está sempre bem definida (possivelmente $+\infty$, caso em que a desigualdade vale trivialmente). Em termos simples, espalhar uma variável aleatória mantendo sua média fixa só pode aumentar o valor esperado de uma função convexa. Para uma função côncava $f$, a desigualdade se inverte: $\mathbb{E}[f(\mathbf{Z})] \le f(\mathbb{E}[\mathbf{Z}])$.

<!--en:12ebdb6d-->
Em aprendizado de máquina, a aplicação mais frequente da desigualdade de Jensen é demonstrar que a divergência KL nunca é negativa; a :numref:`sec_mdl-information_theory` apresenta esse mesmo resultado como desigualdade de Gibbs.

<!--en:9f86bada-->
**Corolário (não negatividade da divergência KL).** *Para distribuições de probabilidade $p$ e $q$ em um alfabeto finito comum, com $q(x) > 0$ sempre que $p(x) > 0$,*

<!--en:3dbf6202-->
*com igualdade se e somente se $p = q$.*

<!--en:5e9dad9b-->
**Demonstração.** Amostre $Z \sim p$ e aplique a desigualdade de Jensen à função estritamente convexa $-\log$ e à variável aleatória positiva $R = q(Z)/p(Z)$:

<!--en:3c3d5ca9-->
em que o último passo usa $\sum_{x : p(x) > 0} q(x) \le 1$. Pela condição de igualdade da desigualdade de Jensen, vale a igualdade se e somente se $R$ é constante com probabilidade um e $q$ não atribui massa fora do suporte de $p$ — isto é, $q = c\,p$ com $c = 1$. $\blacksquare$

<!--en:b001c2ef-->
Aplicar a mesma ideia à função côncava $\log$ produz a clássica **desigualdade entre as médias aritmética e geométrica**: para quaisquer números positivos $x_1, \ldots, x_N$, a concavidade fornece $\log\bigl(\tfrac1N \sum_i x_i\bigr) \ge \tfrac1N \sum_i \log x_i$, e exponenciar ambos os lados resulta em

<!--en:7a07b059-->
com igualdade se e somente se todos os $x_i$ forem iguais, já que $\log$ é estritamente côncava. Da mesma forma, a cota inferior da evidência (ELBO) da :numref:`sec_mdl-latent-em-elbo`, que limita inferiormente o logaritmo de uma esperança, é outra aplicação direta da desigualdade de Jensen a $\log$.

<!--en:5f110595-->
Testemos numericamente tanto a folga de Jensen quanto o caso de igualdade da divergência KL. Primeiro, para $Z \sim \mathcal{N}(0, 1)$ e $f(x) = e^x$, podemos calcular ambos os lados em forma fechada — $\mathbb{E}[e^Z] = \sqrt{e} \approx 1.649$ contra $e^{\mathbb{E}[Z]} = 1$ — e observar quão de perto a simulação de Monte Carlo se aproxima deles. Segundo, à medida que misturamos $q$ em $p$ via $(1 - \varepsilon)p + \varepsilon q$, quão rápido a divergência KL se anula: linearmente em $\varepsilon$ ou mais rápido?

<!--en:1ca47878-->
As médias de Monte Carlo ficam bem em torno de $1.65$ contra $1.00$; sortear mais amostras reduz o ruído de estimação, mas a folga estrutural de Jensen permanece fixa. No experimento da divergência KL, a divergência anula-se muito mais rápido do que $\varepsilon$: cada redução de dez vezes em $\varepsilon$ reduz a divergência mediana em cerca de cem vezes. Expandir o logaritmo explica o porquê: $D_{\textrm{KL}}(p \,\|\, (1-\varepsilon)p + \varepsilon q) \approx \tfrac{\varepsilon^2}{2}\sum_x (q(x) - p(x))^2/p(x)$ assim que $\varepsilon\,q(x)/p(x)$ é pequeno para todo $x$. (Pares nos quais $p$ atribui probabilidade minúscula a algum símbolo entram por último nesse regime quadrático, motivo pelo qual informamos a mediana em vez do máximo.) A igualdade é aproximada quadraticamente e atingida apenas no limite $q \to p$.

<!--en:5a805be6-->
### Mínimos Locais e Globais

<!--en:ef4ab970-->
Já demonstramos que todo mínimo local de uma função convexa é global (veja a :numref:`subsec_mdl-local-global`). Três fatos complementares decorrem com a mesma facilidade, cada um em uma única linha. Primeiro, o conjunto de todos os minimizadores globais é convexo: se tanto $\mathbf{x}$ quanto $\mathbf{y}$ atingem o valor mínimo $f^\star$, a desigualdade da corda força todo ponto entre eles a ficar igual ou abaixo de $f^\star$. Segundo, para uma função convexa diferenciável $f$ em um conjunto aberto, $\nabla f(\mathbf{x}) = \mathbf{0}$ implica imediatamente $f(\mathbf{x}) = f^\star$, pois a condição de primeira ordem com gradiente nulo lê-se $f(\mathbf{y}) \ge f(\mathbf{x})$ para todo $\mathbf{y}$. Terceiro, um gradiente pequeno garante uma pequena folga de subotimalidade: aplicar a condição de primeira ordem em direção a um minimizador $\mathbf{x}^\star$ fornece $f(\mathbf{x}) - f^\star \le \nabla f(\mathbf{x})^\top(\mathbf{x} - \mathbf{x}^\star) \le \|\nabla f(\mathbf{x})\|\,\|\mathbf{x} - \mathbf{x}^\star\|$. Assim, o resultado de estacionariedade da :numref:`subsec_mdl-gd-smoothness` — segundo o qual a descida de gradiente com $\eta = 1/L$ leva a menor norma de gradiente a zero — eleva-se, para funções objetivo convexas, a uma garantia sobre o próprio *valor da perda*, desde que os iterados permaneçam a uma distância limitada de $\mathbf{x}^\star$. Na :numref:`subsec_mdl-convergence-rates`, demonstraremos que eles de fato permanecem e determinaremos a taxa exata.

<!--en:d8e6b35a-->
Esteja atento a duas coisas que a simples convexidade *não* garante: um minimizador não precisa ser único (uma função convexa pode ser plana ao longo de todo um segmento) e nem sequer precisa existir ($e^x$ aproxima-se de $0$ quando $x \to -\infty$ sem jamais atingi-lo). A convexidade estrita descarta múltiplos minimizadores, e a convexidade forte garante tanto a existência quanto a unicidade.

<!--en:f07bf119-->
**Proposição (unicidade).** *Uma função estritamente convexa $f$ possui no máximo um minimizador. Uma função contínua $\mu$-fortemente convexa $f$ em um conjunto convexo fechado não vazio $C$ com interior não vazio possui exatamente um.*

<!--en:10ba11d5-->
**Demonstração.** Suponha que $\mathbf{x} \neq \mathbf{y}$ fossem ambos minimizadores globais com valor $f^\star$. Pela desigualdade estrita da corda em $\theta = \tfrac12$, seu ponto médio satisfaria $f\bigl(\tfrac{\mathbf{x} + \mathbf{y}}{2}\bigr) < f^\star$, uma contradição. Como a convexidade forte implica convexidade estrita, resta apenas demonstrar a existência. Fazemos a demonstração para $f$ diferenciável em $C = \mathbb{R}^d$, o que cobre as perdas sem restrições neste livro; o caso geral segue os mesmos passos usando um subgradiente de $f - \tfrac{\mu}{2}\|\cdot\|^2$ em um ponto interior de $C$. Fixe qualquer ponto inicial $\mathbf{x}_0$. Na :eqref:`eq_mdl-opt-strong-convexity`, o termo linear é pelo menos $-\|\nabla f(\mathbf{x}_0)\|\,\|\mathbf{y} - \mathbf{x}_0\|$, de modo que $f(\mathbf{y}) > f(\mathbf{x}_0)$ sempre que $\|\mathbf{y} - \mathbf{x}_0\| > 2\|\nabla f(\mathbf{x}_0)\|/\mu$. Portanto, o conjunto de subnível $\{\mathbf{y} : f(\mathbf{y}) \le f(\mathbf{x}_0)\}$ é limitado, e a continuidade de $f$ garante que ele seja fechado. Toda função contínua em um conjunto fechado, limitado e não vazio atinge seu mínimo, e o mínimo sobre esse conjunto de subnível é automaticamente o mínimo global em $\mathbb{R}^d$. $\blacksquare$

<!--en:53e948e4-->
As hipóteses técnicas sobre $C$ e a continuidade excluem apenas funções patológicas que saltam para cima na fronteira de seu domínio, algo que nunca ocorre nas perdas deste livro. Em contrapartida, a ausência de minimizador de $e^x$ aparece de verdade no aprendizado de máquina: o Exercício :exref:`ex_mdl-convexity-minimizer-existence` conecta esse fenômeno diretamente à regressão logística em dados linearmente separáveis.

<!--en:268ca032-->
### Taxas de Convergência

<!--en:ff0caaf1-->
A convexidade nos diz *onde* a descida de gradiente para, mas não *quão rápido* ela chega lá — e, no quesito velocidade, a simples convexidade promete surpreendentemente pouco. Compare $f(x) = x^2$ e $f(x) = x^4$: ambas são estritamente convexas com único minimizador em $0$, mas apenas $x^2$ é fortemente convexa. Executemos exatamente o mesmo laço de descida de gradiente ($\eta = \tfrac18$, partindo de $x_0 = 1$) em ambas as funções por $10^4$ passos e observemos quão diferentemente elas se comportam.

<!--en:b0ddb527-->
O contraste é dramático. Em $x^2$, cada passo multiplica o iterado por um fator constante $1 - 2\eta = 0.75$, levando-o abaixo de $10^{-6}$ em apenas $49$ passos; a perda sai pela borda inferior do gráfico quase imediatamente. Em $x^4$, por outro lado, cada passo multiplica $x_k$ por $1 - 4\eta x_k^2$, um fator de contração que se aproxima cada vez mais de $1$ à medida que o iterado chega perto do vale plano em $0$. Os produtos impressos $x_k\sqrt{k}$ estabilizam-se perto de $1$, mostrando que $x_k$ decai apenas como $1/\sqrt{k}$ e ainda permanece em $0.01$ após $10{,}000$ passos. Em um gráfico log–log, a folga da perda $x_k^4$ traça, portanto, uma reta de inclinação $-2$. A convexidade estrita elimina múltiplos minimizadores, mas não pode garantir convergência rápida; uma taxa geométrica exige $\mu > 0$.

<!--en:ccc25186-->
As duas próximas proposições tornam esse contraste completamente geral: toda função suave fortemente convexa converge geometricamente como $x^2$, ao passo que sem $\mu > 0$ podemos garantir apenas um decaimento $O(1/k)$. Ambas as demonstrações começam pelo **lema de descida** da :numref:`subsec_mdl-gd-smoothness`: para uma função $L$-suave $f$ e o passo de gradiente $\mathbf{x}_{k+1} = \mathbf{x}_k - \tfrac1L\nabla f(\mathbf{x}_k)$,

<!--en:cd59d500-->
Cada passo reduz a função objetivo em pelo menos $\|\nabla f(\mathbf{x}_k)\|^2/(2L)$. Em uma função não convexa geral, isso prova apenas que o gradiente encolhe até zero. A convexidade fornece o elo ausente entre o gradiente e a folga de subotimalidade: sempre que $f(\mathbf{x}_k) - f^\star$ ainda é grande, o gradiente precisa ser grande o bastante para continuar progredindo, de modo que os iterados não podem estagnar longe do ótimo.

<!--en:acabd28d-->
**Proposição (descida de gradiente em funções convexas suaves).** *Seja $f$ convexa e $L$-suave com um minimizador $\mathbf{x}^\star$. A descida de gradiente com $\eta = 1/L$ satisfaz, para todo $k \ge 1$,*

<!--en:c746bd44-->
Assim, a folga da perda decai pelo menos tão rápido quanto $1/k$, escalonada pela constante de suavidade e pelo quadrado da distância inicial até o minimizador. Para dar números concretos, se $L = 1$ e $\|\mathbf{x}_0 - \mathbf{x}^\star\| = 10$, a cota é $50/k$, garantindo uma folga abaixo de $10^{-2}$ em até $5{,}000$ passos.

<!--en:ede5f310-->
**Demonstração.** Combine o lema de descida com a condição de primeira ordem da :eqref:`eq_mdl-opt-first-order` avaliada em $\mathbf{x}_k$ em direção ao ótimo, $f(\mathbf{x}_k) - f(\mathbf{x}^\star) \le \nabla f(\mathbf{x}_k)^\top(\mathbf{x}_k - \mathbf{x}^\star)$:

<!--en:1bda333e-->
Agora vem o passo engenhoso: complete o quadrado para que o lado direito se transforme em uma diferença de duas distâncias quadráticas até $\mathbf{x}^\star$,

<!--en:357c2142-->
Note que a segunda norma é simplesmente $\|\mathbf{x}_{k+1} - \mathbf{x}^\star\|^2$. Somando sobre $j = 0, \ldots, k - 1$, o lado direito forma uma soma telescópica limpa:

<!--en:7528e2f5-->
Como o lema de descida garante que $f(\mathbf{x}_j)$ nunca aumenta, o termo final $f(\mathbf{x}_k) - f(\mathbf{x}^\star)$ é o menor termo da soma, de modo que $k\left(f(\mathbf{x}_k) - f(\mathbf{x}^\star)\right)$ é limitado pela soma total. Dividir por $k$ fornece a :eqref:`eq_mdl-opt-rate-convex`. $\blacksquare$

<!--en:c6a596ad-->
Vale destacar dois aspectos dessa demonstração. Primeiro, a dimensão $d$ nunca aparece: um modelo com um bilhão de pesos e os mesmos valores de $L$ e distância inicial goza exatamente da mesma garantia de pior caso. Segundo, antes de somar, a desigualdade por passo tem lado esquerdo não negativo $f(\mathbf{x}_{k+1}) - f^\star \ge 0$, o que força $\|\mathbf{x}_{k+1} - \mathbf{x}^\star\| \le \|\mathbf{x}_k - \mathbf{x}^\star\|$: cada passo aproxima-se monotonicamente de todo minimizador.

<!--en:1cab575b-->
Adicionar convexidade forte transforma esse decaimento $1/k$ em uma taxa geométrica.

<!--en:0dbd6b5d-->
**Proposição (taxa linear sob convexidade forte).** *Seja $f$ $\mu$-fortemente convexa e $L$-suave, com minimizador $\mathbf{x}^\star$. A descida de gradiente com $\eta = 1/L$ satisfaz*

<!--en:01106eb8-->
Em palavras, cada iteração elimina pelo menos uma fração $\mu/L = 1/\kappa$ da folga restante da perda.

<!--en:3e2f2a65-->
**Demonstração.** A demonstração divide-se em dois passos curtos. Primeiro, a convexidade forte limita por baixo a norma quadrática do gradiente em função da folga de subotimalidade. Minimize ambos os lados da :eqref:`eq_mdl-opt-strong-convexity` em relação a $\mathbf{y}$: o lado esquerdo atinge seu mínimo $f(\mathbf{x}^\star)$, enquanto o lado direito é uma quadrática simples em $\mathbf{y}$ minimizada em $\mathbf{y} = \mathbf{x} - \tfrac{1}{\mu}\nabla f(\mathbf{x})$, em que vale $f(\mathbf{x}) - \tfrac{1}{2\mu}\|\nabla f(\mathbf{x})\|^2$. Rearranjar os termos fornece

<!--en:98fe0429-->
Segundo, substitua a :eqref:`eq_mdl-opt-pl` diretamente no lema de descida:

<!--en:99bbb3a5-->
Aplicar essa contração $k$ vezes conclui a demonstração. $\blacksquare$

<!--en:d5ce0f53-->
Olhe atentamente para a segunda metade dessa demonstração: ela não invocou a convexidade em momento algum, apenas a desigualdade da :eqref:`eq_mdl-opt-pl`. Voltaremos a esse fato surpreendente na :numref:`subsec_mdl-beyond-convexity`. Observe também o enorme ganho de velocidade em relação ao caso sem convexidade forte: atingir acurácia relativa $\epsilon$ leva agora cerca de $\kappa \log(1/\epsilon)$ passos em vez de $O(1/\epsilon)$. Em nossa quadrática recorrente com $\kappa = 10^3$, ganhar seis dígitos de precisão, $(1 - 10^{-3})^k \le 10^{-6}$, exige cerca de $13{,}800$ passos segundo essa cota.

<!--en:b382bfd5-->
Quão justa é a :eqref:`eq_mdl-opt-rate-strong` na prática? Vamos medi-la em um problema de mínimos quadrados cuja hessiana $\mathbf{X}^\top\mathbf{X}$ tem autovalores $1$ e $10$ por construção ($\mu = 1$, $L = 10$, $\kappa = 10$). Executamos a descida de gradiente com $\eta = 1/L$ e acompanhamos a razão real por passo entre folgas sucessivas da perda, $(f(\mathbf{w}_{k+1}) - f^\star)/(f(\mathbf{w}_k) - f^\star)$.

<!--en:5bc5eb4b-->
Nossa cota promete um fator de contração de $0.9$ por passo, mas a partir do segundo passo a razão medida é $0.81$ — que é $(1 - \mu/L)^2$. (A primeiríssima razão depende da direção inicial aleatória e varia de uma execução para outra.) Enxergar a atualização nas coordenadas dos autovetores de $\mathbf{X}^\top\mathbf{X}$ explica o que aconteceu. Com $\eta = 1/L$, o primeiro passo multiplica a componente rígida de $\mathbf{w} - \mathbf{w}^\star$ por $1 - L/L = 0$, eliminando-a por completo. Em duas dimensões, resta apenas a componente lenta; sua distância até $\mathbf{w}^\star$ encolhe por $1 - \mu/L$ a cada passo, de modo que a folga da perda — que é quadrática nessa distância — encolhe por $(1 - \mu/L)^2$. Em dimensões mais altas, a razão sobe em direção a $(1 - \mu/L)^2$ à medida que as autocomponentes mais rápidas decaem.

<!--en:98c55b1d-->
Nossa demonstração curta abriu mão de um quadrado no fator de contração. Uma análise mais fina mostra que a descida de gradiente com $\eta = 1/L$ de fato contrai $f - f^\star$ por $(1 - \mu/L)^2$ a cada passo em *toda* função $L$-suave e $\mu$-fortemente convexa :cite:`Taylor.Hendrickx.Glineur.2018`, com as quadráticas atingindo a igualdade; o Exercício :exref:`ex_mdl-convexity-distance-contraction` demonstra a cota intimamente relacionada $\kappa(1 - \mu/L)^{2k}$. Voltando à nossa quadrática recorrente com $\kappa = 10^3$, seis dígitos de precisão na folga da perda (três dígitos na distância até o minimizador) custam cerca de $13{,}800$ passos por nossa cota simples, cerca de $6{,}900$ passos na taxa real $(1 - \mu/L)^2$ e metade disso, $3{,}454$ passos, no passo fixo ótimo $\eta = 2/(\mu + L)$. Isso é metade dos $6{,}908$ passos que a :numref:`sec_mdl-gradient-based-optimization` contou com o mesmo tamanho de passo para seis dígitos na distância. Um fator dois veio da folga de nossa demonstração, e o segundo, da duplicação do tamanho de passo.

<!--en:f4bde6c4-->
## Reconhecendo a Convexidade

<!--en:83281031-->
Otimalidade global e taxas limpas de convergência só são úteis se soubermos dizer, antes de mais nada, se uma dada função de perda é convexa. Calcular hessianas à mão rapidamente se torna trabalhoso (e falha por completo em quinas); por isso, na prática raramente verificamos a convexidade do zero. Em vez disso, reconhecemos funções objetivo convexas montando-as a partir de blocos básicos convexos simples.

<!--en:3cd93f17-->
### Um Cálculo de Funções Convexas

<!--en:28eb4318-->
Quatro operações elementares preservam a convexidade, e quase toda perda convexa em aprendizado de máquina é construída a partir de átomos convexos básicos usando apenas essas quatro regras.

<!--en:332dc3eb-->
1. **Somas ponderadas não negativas.** Se $f_1, \ldots, f_m$ são convexas e $w_i \ge 0$, então $\sum_i w_i f_i$ é convexa: basta multiplicar a desigualdade da corda de cada $f_i$ por $w_i$ e somar. Em particular, tomar a média de uma perda convexa por exemplo sobre um conjunto de treinamento sempre produz uma função objetivo convexa.

<!--en:892140b2-->
2. **Pré-composição afim.** Se $f$ é convexa, então $\mathbf{x} \mapsto f(\mathbf{A}\mathbf{x} + \mathbf{b})$ também é: uma aplicação afim leva o segmento de reta entre $\mathbf{x}$ e $\mathbf{y}$ no segmento entre suas imagens com exatamente o mesmo peso $\theta$, de modo que a desigualdade da corda se transfere diretamente. Como resultado, qualquer perda que seja convexa nas *previsões* de um modelo é automaticamente convexa nos *pesos de um modelo linear* que produz essas previsões.

<!--en:d752cea1-->
3. **Máximo e supremo pontuais.** Se cada $f_i$ é convexa, então $\max_i f_i$ também é. A demonstração mais rápida usa epígrafos: o epígrafo de um máximo pontual é a interseção dos epígrafos individuais, e interseções de conjuntos convexos são convexas. Consequentemente, a envoltória superior de qualquer coleção de funções afins é convexa, por maior que seja a coleção.

<!--en:f0dfff30-->
4. **Composição monótona.** Se $g$ é convexa e $h$ é simultaneamente convexa *e não decrescente*, então a composta $h \circ g$ é convexa. Duas linhas o demonstram:

   $$
   h\bigl(g(\theta\mathbf{x} + (1-\theta)\mathbf{y})\bigr)
   \;\le\; h\bigl(\theta g(\mathbf{x}) + (1-\theta) g(\mathbf{y})\bigr)
   \;\le\; \theta\, h(g(\mathbf{x})) + (1-\theta)\, h(g(\mathbf{y})),
   $$

   em que a primeira desigualdade usa a convexidade de $g$ juntamente com a monotonicidade de $h$, e a segunda usa a convexidade de $h$. Não esqueça a exigência de monotonicidade sobre $h$: $h(t) = t^2$ é convexa mas não é não decrescente, e compô-la com a função convexa $g(x) = x^2 - 1$ produz o poço duplo não convexo $(x^2 - 1)^2$ (que se torna $\phi$ após somar $x/2$).

<!--en:90e53495-->
Essas quatro regras certificam quase todas as perdas convexas padrão de uma só vez. A perda *hinge* $\max(0, 1 - y\,\mathbf{w}^\top\mathbf{x})$ é o máximo de duas funções afins de $\mathbf{w}$ (regras 3 e 2). A norma $\ell_1$, $\|\mathbf{w}\|_1 = \sum_i \max(w_i, -w_i)$, é uma soma de máximos de funções afins (regras 1, 3 e 2). A perda logística $\log(1 + e^{-y\,\mathbf{w}^\top\mathbf{x}})$ parte da função escalar $t \mapsto \log(1 + e^t)$ — convexa porque sua segunda derivada $e^t/(1 + e^t)^2$ é estritamente positiva — pré-composta com uma aplicação afim (regra 2) e somada sobre os exemplos de treinamento (regra 1). Somar a penalidade *ridge* $\tfrac{\lambda}{2}\|\mathbf{w}\|^2$ a qualquer uma delas produz uma função objetivo fortemente convexa. Observe, porém, que a convexidade não se eleva automaticamente a convexidade forte sob a regra 3: $\max(x^2, 1 - x)$ é convexa, mas coincide com a reta afim plana $1 - x$ em todo o intervalo $(-1.618, 0.618)$ entre as duas raízes de $x^2 = 1 - x$, logo não é fortemente convexa.

<!--en:08fc6ea5-->
Repare no que está visivelmente ausente de nossa lista: a composição com uma aplicação interna que não seja nem afim nem convexa. Uma rede neural de duas camadas $\mathbf{W}_2\,\mathrm{relu}(\mathbf{W}_1\mathbf{x})$ é precisamente uma composição desse tipo em seus pesos, que é o ponto exato em que a convexidade deixa de valer (veja a :numref:`subsec_mdl-beyond-convexity`).

<!--en:1c77ea07-->
### Log-Sum-Exp e a Covariância do Softmax

<!--en:97aa70eb-->
Uma perda fundamental fica logo fora das quatro regras acima: a função log-sum-exp $\mathrm{lse}(\mathbf{x}) = \log \sum_{i=1}^d e^{x_i}$, no coração de toda perda de entropia cruzada com softmax. Geometricamente, $\mathrm{lse}(\mathbf{x})$ é uma aproximação superior suave de $\max_i x_i$ que jamais o ultrapassa em mais de $\log d$. Em vez de forçá-la nas regras de composição, podemos certificar sua convexidade diretamente por meio de sua hessiana — que revela ter uma interpretação probabilística notavelmente limpa.

<!--en:433510e8-->
**Proposição (log-sum-exp é convexa).** *A hessiana de $\mathrm{lse}$ em $\mathbf{x}$ é*

<!--en:b75a86fd-->
*que é a matriz de covariância da codificação one-hot de uma classe sorteada segundo $\mathbf{s}$. Como toda matriz de covariância é PSD, $\mathrm{lse}$ é convexa.*

<!--en:b7f541a3-->
**Demonstração.** Diferenciar uma vez fornece $\partial\, \mathrm{lse} / \partial x_i = e^{x_i} / \sum_k e^{x_k} = s_i$, de modo que o gradiente de $\mathrm{lse}$ é simplesmente o vetor softmax $\mathbf{s}$. Diferenciar $s_i = e^{x_i}/\sum_k e^{x_k}$ uma segunda vez pela regra do quociente resulta em

<!--en:ec5af53f-->
que é o elemento $(i, j)$ de $\mathrm{diag}(\mathbf{s}) - \mathbf{s}\mathbf{s}^\top$ (a mesma jacobiana do softmax deduzida na :numref:`sec_mdl-matrix-calculus`). Seja agora $Y$ um índice de classe aleatório sorteado com probabilidades $P(Y = i) = s_i$, e seja $\mathbf{e}_Y$ seu vetor *one-hot*. Então $\mathbb{E}[\mathbf{e}_Y] = \mathbf{s}$ e $\mathbb{E}[\mathbf{e}_Y \mathbf{e}_Y^\top] = \mathrm{diag}(\mathbf{s})$, de modo que a hessiana é literalmente $\textrm{Cov}(\mathbf{e}_Y) = \mathrm{diag}(\mathbf{s}) - \mathbf{s}\mathbf{s}^\top$. Toda matriz de covariância é PSD; explicitamente, para qualquer direção $\mathbf{v}$,

<!--en:ec06593b-->
Em outras palavras, a curvatura da log-sum-exp ao longo de uma direção $\mathbf{v}$ nada mais é do que a variância da coordenada $v_Y$ sob a distribuição softmax.

<!--en:5658f425-->
Três consequências práticas decorrem imediatamente dessa fórmula. Primeiro, a perda de entropia cruzada como função dos logits, $\ell(\mathbf{z}) = \mathrm{lse}(\mathbf{z}) - z_y$ para a classe verdadeira $y$, é a log-sum-exp menos um termo linear, logo é convexa. Segundo, a regressão softmax (veja a :numref:`sec_softmax`) alimenta $\ell(\mathbf{z})$ com logits afins $\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$, de modo que, pela regra 2, a perda é convexa nos pesos: treinar um classificador linear sobre atributos fixos é sempre um problema convexo. Terceiro, a fórmula da variância prevê imediatamente um autovalor *nulo* ao longo do vetor de uns $\mathbf{1}$, pois $\textrm{Var}(v_Y) = 0$ sempre que todos os elementos $v_i$ são iguais. Essa direção plana reflete a invariância por translação $\mathrm{lse}(\mathbf{x} + c\mathbf{1}) = \mathrm{lse}(\mathbf{x}) + c$ que torna possível o softmax numericamente estável. Exatamente a mesma jacobiana $\mathrm{diag}(\mathbf{s}) - \mathbf{s}\mathbf{s}^\top$ também governa a passagem reversa de toda cabeça de atenção, cujos pesos de atenção são um softmax das pontuações consulta–chave (veja a :numref:`sec_attention-scoring-functions`).

<!--en:c0f7d4e9-->
Quão grande pode ficar a curvatura da log-sum-exp? Como demonstra o Exercício :exref:`ex_mdl-convexity-smoothing-maximum`, nenhum autovalor de sua hessiana jamais excede $\tfrac12$, independentemente dos logits, de modo que $\tfrac12$ é uma constante global de suavidade. Onde esse teto é alcançado na prática, e quão curvada é a perda em logits típicos? Abaixo, sorteamos $10{,}000$ vetores aleatórios de logits de seis classes, reescalonamo-los por um multiplicador de temperatura $c$ e informamos tanto o maior autovalor da hessiana entre todos os sorteios quanto a mediana.

<!--en:bd729257-->
Conforme previsto, o maior autovalor nunca excede $\tfrac12$, confirmando que a entropia cruzada com softmax é $\tfrac12$-suave nos logits em qualquer temperatura. Quando os logits são pequenos ($c = 0.1$), o softmax é quase uniforme entre as seis classes e a curvatura paira logo acima de $\tfrac16$. Em escalas moderadas, a curvatura típica atinge o pico com mediana próxima de $0.3$. Ao aumentar $c$, contudo, surge uma bifurcação: um sorteio típico torna-se fortemente confiante (quase *one-hot*), de modo que sua curvatura mediana colapsa em direção a zero — a perda é quase completamente plana em torno de uma previsão confiante. Enquanto isso, o *máximo* ao longo dos $10{,}000$ sorteios sobe em direção a $\tfrac12$, vindo dos raros sorteios em que os dois maiores logits quase empatam e o softmax divide sua probabilidade igualmente entre duas classes.

<!--en:b5b089fc-->
## Além da Convexidade

<!--en:d7a42409-->
Redes neurais profundas não têm paisagens de perda convexas. Nesta subseção final, mostramos o porquê usando apenas dois pesos escalares, identificamos a condição mais fraca que preserva a taxa de convergência linear da descida de gradiente sem convexidade e perguntamos como um otimizador escolhe uma única solução quando existem infinitos minimizadores globais.

<!--en:c66d598f-->
### Redes Não Convexas

<!--en:6a58ade7-->
Considere $f(a, b) = (ab - 1)^2$: um modelo linear com dois pesos escalares empilhados em sequência sob perda quadrática — a rede “profunda” mais simples possível. Como mostra a :numref:`fig_mdl-opt-factored-model`, seus minimizadores globais formam a hipérbole $\{ab = 1\}$. Demonstramos na :numref:`subsec_mdl-why-convexity-matters` que o conjunto de minimizadores de qualquer função convexa deve ser convexo, mas uma hipérbole manifestamente não é convexa: o ponto médio dos dois minimizadores $(1, 1)$ e $(-1, -1)$ é a origem $(0, 0)$, onde $f(0, 0) = 1$ fica bem acima do valor mínimo $0$. A origem é um ponto estacionário, não um mínimo — sua hessiana $\nabla^2 f(0, 0)$ tem autovalores $\pm 2$, tornando-a um ponto de sela.

<!--en:e46f10de-->
![O modelo de dois pesos $(ab-1)^2$. Seus minimizadores formam a hipérbole $ab=1$, que não é convexa: o ponto médio de $(1,1)$ e $(-1,-1)$ é a origem, onde $f=1$ e a hessiana tem autovalores $\pm2$.](../img/mdl-opt-factored-model.svg)

<!--en:90b1a8e7-->
Redes neurais reais perdem a convexidade por uma razão estrutural intimamente relacionada. Permutar as unidades ocultas de qualquer camada — juntamente com seus pesos de entrada e de saída — deixa inalterada a função entrada–saída da rede, de modo que todo minimizador vem automaticamente acompanhado de um número enorme de cópias simétricas espalhadas pelo espaço de parâmetros. Genericamente, essas cópias são distintas, e tomar a média de duas delas altera a função e aumenta a perda, assim como tomar a média de $(1, 1)$ e $(-1, -1)$ levou ao ponto de sela na origem. Um conjunto de minimizadores que contém pontos distintos sem conter seus pontos médios não pode pertencer a uma função objetivo convexa.

<!--en:d0bed95d-->
Mesmo uma rede minúscula com duas unidades ReLU já exibe essa falha. O vetor de parâmetros $(w_1, v_1, w_2, v_2) = (1, 1, -1, 1)$ em $v_1\,\mathrm{relu}(w_1 x) + v_2\,\mathrm{relu}(w_2 x)$ calcula $|x|$, e trocar as duas unidades calcula $|x|$ de forma idêntica. Contudo, tomar a média dos dois vetores de parâmetros cancela os pesos de entrada, zerando-os, e colapsa a rede para a função identicamente nula.

<!--en:5593b62f-->
### A Condição de Polyak–Łojasiewicz

<!--en:7fdb4db3-->
Lembra como funcionou nossa demonstração da taxa de convergência linear sob convexidade forte? Ela usou a convexidade *apenas* no primeiro passo, para deduzir a :eqref:`eq_mdl-opt-pl`; o segundo passo nem sequer tocou na convexidade. Essa desigualdade intermediária tem nome próprio. Uma função $f$ com ínfimo $f^\star$ satisfaz a **desigualdade de Polyak–Łojasiewicz (PL)** com constante $\mu > 0$ se $\tfrac12\|\nabla f(\mathbf{x})\|^2 \ge \mu\,(f(\mathbf{x}) - f^\star)$ para todo $\mathbf{x}$, uma condição introduzida independentemente por Polyak e Łojasiewicz em 1963 :cite:`Polyak.1963,Lojasiewicz.1963`. Intuitivamente, ela diz que o gradiente só pode ser pequeno onde a perda já está próxima do ótimo.

<!--en:de626095-->
**Proposição (taxa linear sob PL).** *Seja $f$ uma função $L$-suave, limitada inferiormente com $f^\star = \inf f$, que satisfaz a desigualdade PL com constante $\mu$. Então a descida de gradiente com $\eta = 1/L$ satisfaz $f(\mathbf{x}_k) - f^\star \le (1 - \mu/L)^k\,(f(\mathbf{x}_0) - f^\star)$.*

<!--en:a470dc02-->
**Demonstração.** Repita literalmente a segunda metade da demonstração sob convexidade forte: combinar o lema de descida com a desigualdade PL resulta em $f(\mathbf{x}_{k+1}) - f^\star \le (1 - \mu/L)(f(\mathbf{x}_k) - f^\star)$ :cite:`Karimi.Nutini.Schmidt.2016`, e iterar $k$ vezes conclui a demonstração. $\blacksquare$

<!--en:48619841-->
O que torna a condição PL tão atraente é quanta não convexidade ela tolera. Uma função PL pode ter múltiplos minimizadores, variedades planas de minimizadores e regiões de curvatura negativa. Duas exigências, porém, são inegociáveis: todo ponto estacionário deve ser um minimizador global (já que $\nabla f(\mathbf{x}) = \mathbf{0}$ força $f(\mathbf{x}) = f^\star$) *e* $f - f^\star$ deve crescer pelo menos quadraticamente ao nos afastarmos do conjunto de minimizadores. A quártica $x^4$ mostra por que a segunda exigência importa: ela tem apenas um ponto estacionário, seu mínimo global, mas viola PL porque $\tfrac12 f'(x)^2 = 8x^6$ não consegue permanecer acima de $\mu x^4$ quando $x \to 0$ para nenhum $\mu > 0$. Essa falha é exatamente o motivo pelo qual a descida de gradiente rastejou em $x^4$ na :numref:`subsec_mdl-convergence-rates`. Em resumo, convexidade forte implica PL (como demonstramos anteriormente), mas a recíproca é falsa.

<!--en:6c7efbd6-->
O exemplo clássico de uma função PL não convexa é $f(x) = x^2 + 3\sin^2 x$, cuja segunda derivada $2 + 6\cos 2x$ mergulha até $-4$ e atinge pico em $L = 8$. Estimemos numericamente sua constante PL em $[-5, 5]$ e executemos a descida de gradiente a partir de $x_0 = 4.5$ usando tamanho de passo $\eta = \tfrac1{16} = 1/(2L)$. (Escolhemos $1/(2L)$ em vez de $1/L$ porque, em $\eta = 1/L$, o fator local de contração $1 - f''(0)\,\eta$ anula-se na origem, ocultando a taxa assintótica.) Com $\eta = 1/(2L)$, o teto quadrático garante uma redução por passo de $\tfrac{3}{8L} f'(x_k)^2$, que a desigualdade PL transforma no fator de contração $1 - \tfrac{3\mu}{4L}$.

<!--en:efad8e5b-->
A constante PL em $[-5, 5]$ é $\mu \approx 0.1755$, e o mínimo de $f''$ é $-4$: a função é não convexa e, ainda assim, satisfaz PL. A janela basta porque, fora dela, a razão $\tfrac12 f'(x)^2 / f(x)$ permanece bem acima desse valor e tende a $2$ quando $|x| \to \infty$; o Exercício :exref:`ex_mdl-convexity-show-that-polyak-ojasiewicz` demonstra essa cota.

<!--en:cb1e8a8a-->
Com esse valor de $\mu$, o fator garantido é de cerca de $0.98$ por passo. A maior razão medida, cerca de $0.978$, vem de $x \approx 2.2$, em que $\tfrac12 f'(x)^2/f(x)$ atinge seu mínimo $\mu$, de modo que ali a garantia é quase justa. Perto do minimizador, a razão estabiliza-se em $0.25$. Esse limite vem da quadrática local: perto de $0$, $f \approx \tfrac12 f''(0)\,x^2$ com $f''(0) = 8$, cada passo multiplica $x$ por $1 - 8/16 = \tfrac12$ e a folga, quadrática em $x$, por $\tfrac14$.

<!--en:a3c12568-->
A condição PL também pode valer apenas em parte do espaço. Para $(ab - 1)^2$, o gradiente satisfaz $\tfrac12\|\nabla f\|^2 = 2(a^2 + b^2) f$, logo PL vale com constante $2r^2$ na região $\{a^2 + b^2 \ge r^2\}$ e sem nenhuma constante perto do ponto de sela na origem. Análises de redes largas estabelecem tais desigualdades PL locais perto de soluções interpoladoras :cite:`Liu.Zhu.Belkin.2022`, o que fornece uma taxa para a perda de treinamento, mas não diz nada sobre generalização.

<!--en:f10c4872-->
### Viés Implícito

<!--en:df0273ff-->
Quando uma perda possui muitos minimizadores globais, convexa ou não, o otimizador decide qual deles alcança: ele possui um **viés implícito**. No aprendizado profundo, isso não é uma mera curiosidade. Uma rede com mais pesos do que exemplos de treinamento pode ajustar seus dados de muitas maneiras, todas com a mesma perda de treinamento e com previsões diferentes em outros pontos, de modo que a escolha entre elas decide como o modelo generaliza. O caso mais simples é o de mínimos quadrados subdeterminados, com menos exemplos do que pesos e $\mathbf{X}$ de posto de linha completo. Todo gradiente $\mathbf{X}^\top(\mathbf{X}\mathbf{w} - \mathbf{y})$ pertence ao espaço linha de $\mathbf{X}$, de modo que iterados iniciados em $\mathbf{w}_0 = \mathbf{0}$ jamais saem dele. O limite é, portanto, o único interpolador no espaço linha: o interpolador de *norma mínima* calculado pela pseudoinversa (veja o Exercício :exref:`ex_mdl-svd-low-rank-ridgeless-gradient-descent` da :numref:`sec_mdl-svd-low-rank`). Para a regressão logística em dados separáveis, a perda não tem minimizador algum; ainda assim, a direção dos iterados converge para o separador de margem máxima, a solução da máquina de vetores de suporte de margem rígida :cite:`Soudry.Hoffer.Nacson.ea.2018` (veja o Exercício :exref:`ex_mdl-convexity-max-margin-bias`). Qual minimizador é selecionado depende do modelo, da perda, da inicialização e da regra de atualização. Um precondicionador diagonal fixo $\mathbf{D}$, por exemplo, leva ao interpolador que minimiza $\mathbf{w}^\top\mathbf{D}^{-1}\mathbf{w}$ em vez de $\|\mathbf{w}\|^2$ (veja o Exercício :exref:`ex_mdl-convexity-implicit-bias-verified`), de modo que os passos por coordenada do Adam (veja a :numref:`sec_adam`) não precisam selecionar a mesma solução escolhida pela descida de gradiente.

<!--en:4557e09f-->
Todo resultado desta seção pressupõe o gradiente exato e pesos livres para variar em todo $\mathbb{R}^d$. O treinamento usa gradientes de minilote que estão corretos apenas em média (veja a :numref:`sec_mdl-stochastic-gradient-methods`), e um vetor de pesos confinado a uma bola, um simplex ou um semiespaço precisa das projeções e dos multiplicadores da :numref:`sec_mdl-constrained-optimization-duality`.

<!--en:30ac03ff-->
## Resumo

<!--en:3b1d6e3c-->
Uma função convexa fica abaixo de suas cordas. Para funções diferenciáveis, isso equivale a ficar acima de toda tangente e, para funções duas vezes diferenciáveis, a ter hessiana PSD; em uma quina, um subgradiente assume o lugar do gradiente. Como um único gradiente limita a função em toda parte, um ponto estacionário é um minimizador global, e o lema de descida converte-se em taxas globais para a descida de gradiente: $L\|\mathbf{x}_0 - \mathbf{x}^\star\|^2/(2k)$ para $f$ convexa suave e um fator $1 - \mu/L$ por passo sob convexidade forte, exigindo portanto cerca de $\kappa\log(1/\epsilon)$ passos. A desigualdade de Jensen é a desigualdade da corda para esperanças e fornece $D_{\textrm{KL}} \ge 0$. Quatro regras de fechamento certificam as perdas *hinge*, $\ell_1$ e logística; a log-sum-exp, e com ela a entropia cruzada com softmax, é convexa porque sua hessiana é uma covariância. As perdas de redes neurais são genericamente não convexas. Onde vale uma desigualdade PL, a taxa linear sobrevive sem convexidade e, entre muitos minimizadores, a dinâmica do otimizador seleciona um.

<!--en:2294243a-->
## Exercícios

<!--en:f452c86c-->
1. **Subdiferenciais de normas e máximos.** Calcule cada subdiferencial a partir da definição na :eqref:`eq_mdl-opt-subgradient`.
    1. Calcule $\partial \|\mathbf{x}\|_2$ em todo $\mathbf{x} \in \mathbb{R}^d$, incluindo $\mathbf{x} = \mathbf{0}$.
    1. Seja $f(\mathbf{x}) = \max_i x_i$ e seja $\mathcal{A}(\mathbf{x}) = \{i : x_i = f(\mathbf{x})\}$ seu conjunto de coordenadas ativas. Mostre que $\partial f(\mathbf{x})$ é a envoltória convexa de $\{\mathbf{e}_i : i \in \mathcal{A}(\mathbf{x})\}$. A retropropagação através do *max pooling* repassa o gradiente de entrada a uma única coordenada máxima, usando portanto um vértice $\mathbf{e}_i$ dessa envoltória. Suponha que duas ou mais entradas empatem. Mostre que um pequeno passo ao longo de $-\mathbf{e}_i$ não diminui $f$. Para quais $\mathbf{g} \in \partial f(\mathbf{x})$ o vetor $-\mathbf{g}$ é uma direção de descida, e qual deles torna a derivada direcional de $f$ ao longo de $-\mathbf{g}/\|\mathbf{g}\|$ mais negativa?
    1. Use o item (a) e o critério de otimalidade $\mathbf{0} \in \partial(\cdot)$ para minimizar $\lambda\|\mathbf{w}\|_2 + \tfrac12\|\mathbf{w} - \mathbf{z}\|^2$ em $\mathbf{w} \in \mathbb{R}^d$, obtendo o operador proximal de $\lambda\|\cdot\|_2$. Compare o padrão de zeros da solução com o da limiarização suave coordenada a coordenada, $w_i = \mathrm{sign}(z_i)\max(|z_i| - \lambda, 0)$. O que essa penalidade faz quando $\mathbf{w}$ reúne os pesos de saída de uma unidade oculta?
   :exlabel:`ex_mdl-convexity-compute-full-subdifferential-f`

<!--en:ea60ac33-->
1. **Combinações convexas e a desigualdade de Jensen.** Escreva $\sum_{i=1}^N \theta_i \mathbf{x}_i$ com $\theta_i \ge 0$ e $\sum_i \theta_i = 1$ para uma combinação convexa de $N$ pontos.
    1. Mostre por indução em $N$ que um conjunto convexo $C$ contém toda combinação convexa de pontos de $C$. Essa é a inclusão que completa a descrição da envoltória convexa na :numref:`subsec_mdl-convex-sets`.
    1. Aplique o item (a) ao epígrafo de uma função convexa $f$ para deduzir a forma finita na :eqref:`eq_mdl-opt-jensen-finite` da desigualdade de Jensen.
    1. Seja $f$ duas vezes diferenciável com $\alpha \le f'' \le \beta$ em um intervalo que contém os valores de uma variável aleatória $Z$ com média $m$ e variância $s^2$. Mostre que a folga de Jensen $\mathbb{E}[f(Z)] - f(m)$ fica entre $\alpha s^2/2$ e $\beta s^2/2$. Verifique as cotas no exemplo de dois pontos do texto, $Z \in \{0, 2\}$ com $f(x) = x^2$, em que $\alpha = \beta = 2$. Em seguida, aplique o resultado a $f = -\log$ para limitar $\log \mathbb{E}[Z] - \mathbb{E}[\log Z]$ para $Z$ assumindo valores em $[a, b] \subset (0, \infty)$.
   :exlabel:`ex_mdl-convexity-prove-jensen-s-finite`

<!--en:79416eb2-->
1. **Existência de minimizadores.** Seja $\ell(\mathbf{w}) = \sum_i \log\bigl(1 + e^{-y_i \mathbf{w}^\top \mathbf{x}_i}\bigr)$ a perda logística de rótulos $y_i \in \{\pm 1\}$, e seja $\mathbf{X}$ a matriz com linhas $\mathbf{x}_i^\top$. A proposição de unicidade da :numref:`subsec_mdl-why-convexity-matters` afirma que uma função estritamente convexa possui no máximo um minimizador e que uma função contínua fortemente convexa em um conjunto convexo fechado não vazio com interior não vazio possui exatamente um.
    1. Suponha que algum $\mathbf{w}$ satisfaça $y_i \mathbf{w}^\top \mathbf{x}_i > 0$ para todo $i$, isto é, os dados sejam linearmente separáveis por um hiperplano que passa pela origem. Mostre que $\inf_{\mathbf{w}} \ell(\mathbf{w}) = 0$ e que $\ell$ não possui minimizador.
    1. Mostre que $\ell$ é estritamente convexa sempre que $\mathbf{X}$ tem posto de coluna completo. Por que isso não contradiz o item (a)?
    1. Mostre que $\ell(\mathbf{w}) + \tfrac{\lambda}{2}\|\mathbf{w}\|^2$ possui exatamente um minimizador para todo $\lambda > 0$ e todo conjunto de dados. Qual hipótese da proposição de unicidade a penalidade fornece?
   :exlabel:`ex_mdl-convexity-minimizer-existence`

<!--en:bedbd322-->
1. **A condição PL além da convexidade.** A célula que estuda $f(x) = x^2 + 3\sin^2 x$ mede sua constante PL $\mu \approx 0.1755$ na janela $[-5, 5]$.
    1. Limite $|f'(x)|$ por baixo e $f(x)$ por cima para $|x| \ge 5$. Conclua que a desigualdade PL da :eqref:`eq_mdl-opt-pl` vale em todo $\mathbb{R}$ com a constante medida na janela.
    1. Seja $\mathbf{X} \in \mathbb{R}^{n \times d}$ com $n < d$ de posto de linha completo, e seja $f(\mathbf{w}) = \tfrac12\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$. Mostre que $f$ não é fortemente convexa e possui infinitos minimizadores, mas satisfaz a desigualdade PL com $\mu = \lambda_{\min}(\mathbf{X}\mathbf{X}^\top)$, o menor autovalor de $\mathbf{X}\mathbf{X}^\top$. Qual taxa linear a descida de gradiente com $\eta = 1/L$ atinge nesse caso, e como $L$ se relaciona com $\mathbf{X}\mathbf{X}^\top$?
   :exlabel:`ex_mdl-convexity-show-that-polyak-ojasiewicz`

<!--en:f2de82c9-->
1. [code] **Contração da distância.** ● A taxa da :eqref:`eq_mdl-opt-rate-strong` garante o fator por passo $1 - \mu/L$ para $f - f^\star$, mas a célula de verificação de taxa mede $(1 - \mu/L)^2$. Seja $f$ duas vezes continuamente diferenciável com $\mu \mathbf{I} \preceq \nabla^2 f \preceq L \mathbf{I}$, e seja $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta \nabla f(\mathbf{x}_k)$. Usamos dois fatos da :numref:`sec_mdl-gradient-based-optimization`: o teto quadrático $f(\mathbf{y}) \le f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y} - \mathbf{x}) + \tfrac{L}{2}\|\mathbf{y} - \mathbf{x}\|^2$ e o passo $\eta^\star = 2/(\mu + L)$, o melhor passo fixo em uma quadrática.
    1. Escreva $\nabla f(\mathbf{x}_k) = \bar{\mathbf{H}}_k (\mathbf{x}_k - \mathbf{x}^\star)$ com $\bar{\mathbf{H}}_k = \int_0^1 \nabla^2 f\bigl(\mathbf{x}^\star + s(\mathbf{x}_k - \mathbf{x}^\star)\bigr)\,ds$. Mostre que

       $$\|\mathbf{x}_{k+1} - \mathbf{x}^\star\| \le \max\bigl(|1 - \eta\mu|,\, |1 - \eta L|\bigr)\, \|\mathbf{x}_k - \mathbf{x}^\star\|.$$

    1. Fixe $\eta = 1/L$ e $\kappa = L/\mu$. Combine o item (a) com a cota inferior da :eqref:`eq_mdl-opt-strong-convexity` e o teto quadrático, ambos avaliados em $\mathbf{x}^\star$, para mostrar que $f(\mathbf{x}_k) - f^\star \le \kappa\,(1 - \mu/L)^{2k}\,(f(\mathbf{x}_0) - f^\star)$. A partir de qual $k$ essa cota é mais forte que a :eqref:`eq_mdl-opt-rate-strong`?
    1. Preveja a contração por passo de $f - f^\star$ no problema com $\kappa = 10$ da célula de verificação de taxa em $\eta^\star = 2/11$. (Dica: ambas as autocomponentes são multiplicadas por números de valor absoluto $9/11$.) Verifique a previsão alterando o passo naquela célula e explique por que, diferentemente de $\eta = 1/L$, a primeira razão deixa de ser especial.
   :exlabel:`ex_mdl-convexity-distance-contraction`

<!--en:dd06d228-->
1. **Suavização do máximo.** ● Um máximo de funções afins, forma típica de objetivos do tipo *hinge* e de pior caso, tem uma quina sempre que duas de suas partes empatam. Para uma temperatura $\tau > 0$, defina $\mathrm{lse}_\tau(\mathbf{z}) = \tau\, \mathrm{lse}(\mathbf{z}/\tau)$ para $\mathbf{z} \in \mathbb{R}^m$. Essa técnica de suavização deve-se a :citet:`Nesterov.2005`.
    1. Mostre que $\max_j z_j \le \mathrm{lse}(\mathbf{z}) \le \max_j z_j + \log m$ e conclua que $\max_j z_j \le \mathrm{lse}_\tau(\mathbf{z}) \le \max_j z_j + \tau\log m$.
    1. Use a :eqref:`eq_mdl-opt-lse-hessian` para mostrar que o maior autovalor de $\nabla^2 \mathrm{lse}_\tau(\mathbf{z})$ é no máximo $1/(2\tau)$, limitando $\textrm{Var}(v_Y)$ por $\mathbb{E}[(v_Y - c)^2]$ para uma constante $c$ bem escolhida. Essa cota é atingida?
    1. Sejam $F(\mathbf{w}) = \max_j (\mathbf{A}\mathbf{w} + \mathbf{r})_j$ e $F_\tau(\mathbf{w}) = \mathrm{lse}_\tau(\mathbf{A}\mathbf{w} + \mathbf{r})$, e suponha que $F_\tau$ tenha um minimizador a uma distância de até $R$ de $\mathbf{w}_0$. Mostre com o item (b) que $F_\tau$ é $L$-suave para $L = \|\mathbf{A}\|_2^2/(2\tau)$ e que $k$ passos de descida de gradiente em $F_\tau$ com $\eta = 1/L$ fornecem

       $$F(\mathbf{w}_k) - \min F \le \tau \log m + \frac{\|\mathbf{A}\|_2^2 R^2}{4\tau k}.$$

       Escolha $\tau$ para minimizar essa cota e forneça o número de passos que garante precisão $\epsilon$. Como muda essa contagem quando um método acelerado com erro $O(LR^2/k^2)$ substitui a descida de gradiente?
   :exlabel:`ex_mdl-convexity-smoothing-maximum`

<!--en:6f2dfe68-->
1. [code] **Viés implícito e o otimizador.** ● O Exercício :exref:`ex_mdl-svd-low-rank-ridgeless-gradient-descent` da :numref:`sec_mdl-svd-low-rank` mostra analiticamente que a descida de gradiente em $\tfrac12\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$, para $\mathbf{X} \in \mathbb{R}^{n \times d}$ com $n < d$ e posto de linha completo, iniciada em $\mathbf{w}_0 = \mathbf{0}$, permanece no espaço linha de $\mathbf{X}$ e converge para o interpolador de norma mínima $\mathbf{X}^+\mathbf{y}$. Aqui a partida permanece em $\mathbf{w}_0 = \mathbf{0}$ e o algoritmo muda. Tome um sistema aleatório de $4 \times 10$ e compare o limite de cada método e sua norma com `np.linalg.pinv(X) @ y`.
    1. Execute a descida de gradiente com $\eta = 1/\lambda_{\max}(\mathbf{X}^\top \mathbf{X})$ e acompanhe a norma da componente de $\mathbf{w}_k$ ortogonal ao espaço linha, calculada com o projetor $\mathbf{I} - \mathbf{X}^+\mathbf{X}$.
    1. O método de momento da bola pesada atualiza $\mathbf{w}_{k+1} = \mathbf{w}_k - \eta\nabla f(\mathbf{w}_k) + \beta(\mathbf{w}_k - \mathbf{w}_{k-1})$. Mostre que seus iterados permanecem no espaço linha e preveja seu limite. Verifique a previsão com o passo do item (a) e $\beta = 0.9$.
    1. Substitua a atualização pelo passo precondicionado diagonalmente $\mathbf{w}_{k+1} = \mathbf{w}_k - \eta\, \mathbf{D} \mathbf{X}^\top (\mathbf{X}\mathbf{w}_k - \mathbf{y})$, em que $\mathbf{D}$ é uma matriz diagonal fixa com elementos sorteados uniformemente em $[0.1, 10]$ e $\eta = 1/\lambda_{\max}(\mathbf{D}^{1/2} \mathbf{X}^\top \mathbf{X} \mathbf{D}^{1/2})$. Use a substituição $\mathbf{u} = \mathbf{D}^{-1/2}\mathbf{w}$ para encontrar o limite em forma fechada e verifique-o numericamente. O limite continua sendo o interpolador de norma mínima? O que isso sugere sobre o viés implícito de métodos adaptativos como o Adam (veja a :numref:`sec_adam`), cujos tamanhos de passo por coordenada atuam como $\mathbf{D}$?
    1. Execute a descida cíclica exata por coordenadas por 1000 varreduras, com $\mathbf{A} = \mathbf{X}^\top \mathbf{X}$, $\mathbf{b} = \mathbf{X}^\top \mathbf{y}$ e a atualização $w_j \leftarrow (b_j - \sum_{i \ne j} A_{ji} w_i)/A_{jj}$ para $j = 1, \ldots, d$ sucessivamente. Verifique que o limite interpola os dados. Ele é o interpolador de norma mínima, e qual etapa do argumento do espaço linha falha? Repita a execução três vezes com coordenadas sorteadas uniformemente ao acaso. O limite depende do sorteio?
   :exlabel:`ex_mdl-convexity-implicit-bias-verified`

<!--en:e208cbb4-->
1. [extended] **Viés de margem máxima da descida de gradiente.** ●● Em dados separáveis por um hiperplano que passa pela origem, a perda logística não possui minimizador (item (a) do Exercício :exref:`ex_mdl-convexity-minimizer-existence`). :citet:`Soudry.Hoffer.Nacson.ea.2018` demonstram que, ainda assim, a descida de gradiente sobre ela diverge em uma direção bem definida: os iterados satisfazem $\mathbf{w}_k = \hat{\mathbf{w}} \log k + \boldsymbol{\rho}_k$, com $\boldsymbol{\rho}_k$ limitado para quase todo conjunto de dados, em que

   $$\hat{\mathbf{w}} = \mathop{\mathrm{argmin}}_{\mathbf{w}} \|\mathbf{w}\| \quad \textrm{subject to} \quad y_i \mathbf{w}^\top \mathbf{x}_i \ge 1 \textrm{ for all } i$$

   é a solução da SVM de margem rígida, com margem $\gamma = 1/\|\hat{\mathbf{w}}\|$. O vetor $\hat{\mathbf{w}}$ é caracterizado por $\hat{\mathbf{w}} = \sum_i \alpha_i y_i \mathbf{x}_i$ com $\alpha_i \ge 0$, em que $\alpha_i = 0$ a menos que $y_i \hat{\mathbf{w}}^\top \mathbf{x}_i = 1$; os pontos com igualdade são os vetores de suporte.
    1. Deduza a direção heuristicamente. Substitua a perda logística por sua cauda $e^{-q}$ na margem $q = y_i \mathbf{w}^\top \mathbf{x}_i$, e suponha que $\mathbf{w}_k = g(k)\,\mathbf{u} + O(1)$ com $\|\mathbf{u}\| = 1$ e $g(k) \to \infty$. Mostre que o gradiente negativo é assintoticamente uma combinação não negativa dos pontos $y_i\mathbf{x}_i$ de menor margem $y_i \mathbf{u}^\top \mathbf{x}_i$. Conclua que $\mathbf{u}$ é proporcional a $\hat{\mathbf{w}}$.
    1. Deduza a taxa de crescimento. Mantenha apenas os vetores de suporte no fluxo de gradiente $\dot{\mathbf{w}} = -\nabla \ell(\mathbf{w})$, mostre que $\dot g \approx c\, e^{-\gamma g}$ para uma constante $c > 0$ e conclua que $\|\mathbf{w}(t)\| \approx \|\hat{\mathbf{w}}\| \log t$.
    1. Tome os vetores de suporte $\mathbf{x}_1 = (0.5, 1.5)$ e $\mathbf{x}_2 = (1.5, 0.5)$ com rótulo $+1$, seus opostos com rótulo $-1$ e 12 pontos aleatórios, 6 por classe, com $y_i \hat{\mathbf{w}}^\top \mathbf{x}_i > 1$ para $\hat{\mathbf{w}} = (\tfrac12, \tfrac12)$. Seja $\mathbf{X}$ a matriz de $16 \times 2$ com linhas $\mathbf{x}_i^\top$. Execute a descida de gradiente na perda logística somada a partir de $\mathbf{w}_0 = \mathbf{0}$ com $\eta = 1/\|\mathbf{X}\|_2^2$ por $10^6$ passos, o que leva segundos em NumPy vetorizado. Trace, em função de $k$ em um eixo logarítmico, a norma $\|\mathbf{w}_k\|$, a perda de treinamento, o ângulo entre $\mathbf{w}_k$ e $\hat{\mathbf{w}}$ e a folga de margem $\gamma - \min_i y_i \mathbf{w}_k^\top \mathbf{x}_i / \|\mathbf{w}_k\|$. Compare a inclinação de $\|\mathbf{w}_k\|$ em função de $\log k$ com o item (b).
    1. O erro de treinamento chega a zero já nos primeiros passos. Por qual fator a folga de margem e a perda de treinamento mudam entre $k = 10^3$ e $k = 10^6$? O que essa comparação implica sobre interromper o treinamento assim que o erro de treinamento chega a zero?
   :exlabel:`ex_mdl-convexity-max-margin-bias`

<!--en:aee20456-->
1. **Convexidade da função log-partição.** Este exercício generaliza a proposição da log-sum-exp para as funções log-partição sobre as quais a :numref:`sec_mdl-exponential-family` se apoia. Para um conjunto finito $\mathcal{X}$, pesos $h(x) > 0$, estatísticas $\mathbf{T}(x) \in \mathbb{R}^p$ e parâmetros naturais $\boldsymbol{\eta} \in \mathbb{R}^p$ (não se trata de um tamanho de passo aqui), defina $A(\boldsymbol{\eta}) = \log\sum_{x \in \mathcal{X}} h(x)\exp(\boldsymbol{\eta}^\top\mathbf{T}(x))$ e $p_{\boldsymbol{\eta}}(x) = h(x)\exp(\boldsymbol{\eta}^\top\mathbf{T}(x) - A(\boldsymbol{\eta}))$.
    1. Mostre que $\nabla A(\boldsymbol{\eta}) = \mathbb{E}_{\boldsymbol{\eta}}[\mathbf{T}]$ e $\nabla^2 A(\boldsymbol{\eta}) = \textrm{Cov}_{\boldsymbol{\eta}}[\mathbf{T}]$, com esperança e covariância sob $p_{\boldsymbol{\eta}}$.
    1. Conclua que $A$ é convexa e que ela é estritamente convexa se e somente se nenhum $\mathbf{v}$ não nulo torna $\mathbf{v}^\top\mathbf{T}(x)$ constante em $\mathcal{X}$.
    1. Recupere a :eqref:`eq_mdl-opt-lse-hessian` com $\mathcal{X} = \{1, \ldots, d\}$, $\mathbf{T}(x) = \mathbf{e}_x$ e $h \equiv 1$, e indique a direção na qual $A$ é plana.
    1. Para observações $x_1, \ldots, x_n$ com estatística média $\bar{\mathbf{T}} = \tfrac1n\sum_i \mathbf{T}(x_i)$, mostre que a log-verossimilhança negativa média $A(\boldsymbol{\eta}) - \boldsymbol{\eta}^\top\bar{\mathbf{T}} - \tfrac1n\sum_i \log h(x_i)$ é convexa em $\boldsymbol{\eta}$ e que um minimizador satisfaz $\mathbb{E}_{\boldsymbol{\eta}}[\mathbf{T}] = \bar{\mathbf{T}}$ (igualação de momentos). No caso softmax do item (c), por que não existe minimizador quando uma classe nunca é observada?
   :exlabel:`ex_mdl-convexity-log-partition`

<!--en:0773990d-->
[Discussões](https://d2l.discourse.group/t/36830)

<!--en:80446db9-->
Convexidade<br>**conjuntos convexos · cordas, tangentes e hessianas · subgradientes · desigualdade de Jensen · taxas de convergência · condição PL**

<!--en:9cd731ab-->
::: {.slide title="Quando um Ponto Estacionário É Globalmente Ótimo?"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:fff4d3fb-->
A descida de gradiente com $\eta = 1/L$ alcança de forma confiável um ponto em que $\nabla f(\mathbf{x}) \approx \mathbf{0}$, e o método de Newton chega lá ainda mais rápido. Contudo, a estacionariedade local por si só não informa se existe um vale muito mais profundo em outro lugar:

<!--en:b07e8d6b-->
- **Experimento ($500$ partidas aleatórias em $[-1.5, 1.5]$):** execute a mesma descida de gradiente ($600$ passos, $\eta = 0.05$) em duas funções 1D:
  - **Tigela quadrática** $f(x) = (x - \tfrac12)^2$: cada execução converge para o único mínimo global $x^\star = 0.5$.
  - **Poço duplo inclinado** $\phi(x) = (x^2 - 1)^2 + \tfrac12 x$: cerca de $46\%$ das execuções ficam presas em $x \approx 0.93$ ($\phi \approx 0.48$), quase uma unidade inteira pior que o mínimo global em $x \approx -1.06$ ($\phi \approx -0.52$).

<!--en:3f48f90c-->
- **A divisão geométrica:** toda corda traçada entre dois pontos na tigela fica acima de seu gráfico, ao passo que cordas que cruzam a bossa central do poço duplo cortam por baixo da curva.

<!--en:ad64379f-->
- **O que a convexidade garante:** em uma função convexa, todo hiperplano tangente subestima globalmente a função objetivo — transformando $\nabla f(\mathbf{x}^\star) = \mathbf{0}$ em um certificado irrefutável de otimalidade global.

<!--en:b195e95c-->
::: {.slide title="Conjuntos Convexos: Segmentos Permanecem no Conjunto"}

<!--en:a8826c43-->
[Conjuntos Convexos]{.kicker}

<!--en:f0dd9e3b-->
Um conjunto $C \subseteq \mathbb{R}^d$ é **convexo** se o segmento de reta que une quaisquer dois pontos $\mathbf{x}, \mathbf{y} \in C$ permanece inteiramente dentro de $C$ para todo $\theta \in [0, 1]$:

<!--en:ddf9d996-->
- **Contraexemplo não convexo:** a coroa circular $\{1 \le \|\mathbf{x}\|_2 \le 2\}$ contém $(\pm\tfrac32, 0)$, mas o ponto médio $\mathbf{0}$ cai no buraco central.

<!--en:33ed726c-->
- **Três famílias principais:**
  1. **Hiperplanos e semiespaços:** $\{\mathbf{x} : \mathbf{a}^\top\mathbf{x} = b\}$ e $\{\mathbf{x} : \mathbf{a}^\top\mathbf{x} \le b\}$ (por linearidade).
  2. **Bolas de norma:** $\{\mathbf{x} : \|\mathbf{x}\| \le r\}$ para qualquer norma (por desigualdade triangular e homogeneidade).
  3. **Simplex de probabilidade:** $\Delta = \{\mathbf{p} \succeq \mathbf{0} : \mathbf{1}^\top\mathbf{p} = 1\}$.

<!--en:916d6604-->
::: {.slide title="Interseções e Envoltórias Convexas Criam Novos Conjuntos"}

<!--en:a8826c43-2-->
[Conjuntos Convexos]{.kicker}

<!--en:b13e7b3f-->
- **Interseções arbitrárias preservam a convexidade:** se cada $C_i$ é convexo, então $\bigcap_{i \in \mathcal{I}} C_i$ é convexo (por exemplo, o simplex $\Delta$ e o cone PSD $\mathbb{S}_+^d$).

<!--en:e99a2684-->
- **Envoltória convexa (de dentro para fora):** o menor conjunto convexo que contém $S$ é o conjunto de todas as combinações convexas:
  $$\mathrm{conv}(S) = \left\{\sum_{i=1}^m \theta_i \mathbf{x}_i : \mathbf{x}_i \in S,\; \theta_i \ge 0,\; \sum_{i=1}^m \theta_i = 1\right\}$$

<!--en:e2ff44f4-->
::: {.slide title="O Teste de Ordem Zero: Cordas Ficam Acima do Gráfico"}

<!--en:4015f8bd-->
[Funções Convexas]{.kicker}

<!--en:f2ee8071-->
Uma função $f : C \to \mathbb{R}$ em um conjunto convexo $C$ é **convexa** se toda corda fica sobre ou acima de seu gráfico ($\theta \in [0, 1]$):

<!--en:d8437643-->
- **Epígrafos:** $f$ é convexa se e somente se $\mathrm{epi}(f) = \{(\mathbf{x}, t) : t \ge f(\mathbf{x})\}$ é um conjunto convexo.

<!--en:02ecbaff-->
- **Conjuntos de subnível:** todo conjunto de subnível $\{\mathbf{x} : f(\mathbf{x}) \le c\}$ de uma função convexa é convexo (embora a recíproca falhe para $\sqrt{|x|}$).

<!--en:3fa07f14-->
::: {.slide title="Todo Mínimo Local de uma Função Convexa É Global"}

<!--en:b100cd5e-->
[Otimalidade Global]{.kicker}

<!--en:4ac05efc-->
A desigualdade da corda de ordem zero descarta imediatamente mínimos locais espúrios:

<!--en:b06df74f-->
- **Teorema:** se $f$ é convexa em um conjunto convexo $C$, todo minimizador local $\mathbf{x}^\star$ de $f$ em $C$ é um minimizador global.

<!--en:d36cceac-->
- **Demonstração em três linhas:** para qualquer $\mathbf{y} \in C$ e $\theta > 0$ pequeno, o ponto $\mathbf{z}_\theta = (1 - \theta)\mathbf{x}^\star + \theta\mathbf{y}$ pertence à vizinhança local em que $\mathbf{x}^\star$ é mínimo:
  $$f(\mathbf{x}^\star) \le f(\mathbf{z}_\theta) \le (1 - \theta)f(\mathbf{x}^\star) + \theta f(\mathbf{y})$$

<!--en:84c3b383-->
- Subtrair $(1-\theta)f(\mathbf{x}^\star)$ e dividir por $\theta > 0$ resulta em $f(\mathbf{x}^\star) \le f(\mathbf{y})$ para todo $\mathbf{y} \in C$.

<!--en:20076d86-->
::: {.slide title="Bacias Concorrentes no Poço Duplo Inclinado"}

<!--en:b100cd5e-2-->
[Otimalidade Global]{.kicker}

<!--en:f32d4238-->
Executar $600$ passos de descida de gradiente ($\eta = 0.05$) a partir de $500$ inicializações aleatórias uniformes em $[-1.5, 1.5]$ contrasta a bacia única de $(x - \tfrac12)^2$ com as duas bacias de $\phi(x) = (x^2 - 1)^2 + \tfrac12 x$:

<!--en:40b9f993-->
- O máximo local que separa as duas bacias de $\phi$ é a raiz intermediária de $\phi'(x) = 4x^3 - 4x + \tfrac12 = 0$ em $x_{\max} \approx 0.127$, de modo que uma fração $(1.5 - 0.127)/3 \approx 45.8\%$ das partidas pousa no poço direito subótimo.

<!--en:4a1cec23-->
::: {.slide title="O Teste de Primeira Ordem: Tangentes Subestimam f"}

<!--en:4015f8bd-2-->
[Funções Convexas]{.kicker}

<!--en:76b2b73b-->
Quando $f$ é diferenciável em um conjunto convexo $C$, a convexidade equivale a exigir que o hiperplano tangente em qualquer ponto $\mathbf{x} \in C$ seja um **subestimador global** de $f$ para todo $\mathbf{y} \in C$:

<!--en:9744116a-->
- **Por que isso impulsiona demonstrações em otimização:** um *único* gradiente avaliado em $\mathbf{x}$ limita $f(\mathbf{y})$ por baixo em todo o domínio.

<!--en:53dacb90-->
- **Certificado imediato de otimalidade:** se $\nabla f(\mathbf{x}^\star) = \mathbf{0}$, então $f(\mathbf{y}) \ge f(\mathbf{x}^\star) + \mathbf{0}^\top(\mathbf{y} - \mathbf{x}^\star) = f(\mathbf{x}^\star)$ para todo $\mathbf{y} \in C$.

<!--en:20ee7bd0-->
::: {.slide title="O Teste de Segunda Ordem: Hessiana Semidefinida Positiva"}

<!--en:4015f8bd-3-->
[Funções Convexas]{.kicker}

<!--en:e89c6ac0-->
Quando $f$ é duas vezes diferenciável em um conjunto convexo *aberto* $C$, $f$ é convexa se e somente se sua matriz hessiana é semidefinida positiva em toda parte:

<!--en:0f766e7c-->
- **Interpretação geométrica:** todo corte 1D $g(t) = f(\mathbf{x} + t\mathbf{v})$ tem segunda derivada não negativa $g''(0) = \mathbf{v}^\top \nabla^2 f(\mathbf{x})\mathbf{v} \ge 0$, de modo que a superfície curva-se para cima em todas as direções.

<!--en:01ffc71f-->
- **Exemplos clássicos certificados em uma linha:**
  - *Quadráticas:* $f(\mathbf{x}) = \tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x} + \mathbf{b}^\top\mathbf{x}$ tem $\nabla^2 f(\mathbf{x}) = \mathbf{A}$, logo é convexa $\iff \mathbf{A} \succeq \mathbf{0}$.
  - *Mínimos quadrados lineares:* $f(\mathbf{w}) = \tfrac12\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ tem $\nabla^2 f(\mathbf{w}) = \mathbf{X}^\top\mathbf{X}$, e $\mathbf{v}^\top\mathbf{X}^\top\mathbf{X}\mathbf{v} = \|\mathbf{X}\mathbf{v}\|^2 \ge 0$ para todo $\mathbf{v}$.
  - *Átomos escalares:* $e^x$ ($f'' = e^x > 0$), $-\log x$ em $x > 0$ ($f'' = 1/x^2 > 0$) e $x\log x$ em $x > 0$ ($f'' = 1/x > 0$).

<!--en:10f50a00-->
::: {.slide title="Como as Três Caracterizações Demonstram Umas às Outras"}

<!--en:7a33f583-->
[Demonstração de Equivalência]{.kicker}

<!--en:12728b35-->
Todos os três testes definem exatamente a mesma classe de funções suaves:

<!--en:23c30b95-->
- **Ordem 0 $\Rightarrow$ ordem 1:** divida a desigualdade da corda em $\mathbf{x} + \theta(\mathbf{y} - \mathbf{x})$ por $\theta$ e faça $\theta \downarrow 0$.

<!--en:26d83a91-->
- **Ordem 1 $\Rightarrow$ ordem 0:** aplique a cota da tangente em $\mathbf{z} = \theta\mathbf{x} + (1-\theta)\mathbf{y}$ em direção a $\mathbf{x}$ e $\mathbf{y}$, e tome sua soma ponderada.

<!--en:c5b90c0c-->
- **Ordem 1 $\iff$ ordem 2:** pela expansão de Taylor 1D ao longo de $\mathbf{x} + t(\mathbf{y}-\mathbf{x})$, a folga acima da tangente é $\tfrac12(\mathbf{y}-\mathbf{x})^\top\nabla^2 f(\mathbf{z}_\tau)(\mathbf{y}-\mathbf{x}) \ge 0$.

<!--en:559519a0-->
::: {.slide title="Testando Cordas, Tangentes e Hessianas em Código"}

<!--en:63718f6d-->
[Verificação Empírica]{.kicker}

<!--en:b3fb47aa-->
Amostrar $1{,}000$ pares aleatórios de pontos em $[-1.5, 1.5]^d$ testa todas as três condições em mínimos quadrados $\tfrac12\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ contra o poço duplo $\phi(x)$:

<!--en:ea5f41fe-->
**Assimetria do teste numérico:** uma única diferença positiva de corda ou tangente é um contraexemplo completo que *refuta* a convexidade para o poço duplo ($\phi''(0) = -4 < 0$), ao passo que demonstrar a convexidade de mínimos quadrados exige a prova analítica $\mathbf{X}^\top\mathbf{X} \succeq \mathbf{0}$.

<!--en:f4e8803e-->
::: {.slide title="Convexidade Estrita vs. Forte e o Piso Quadrático"}

<!--en:4ee0f87f-->
[Convexidade Forte]{.kicker}

<!--en:87a72c3c-->
A convexidade simples e até a estrita permitem regiões arbitrariamente planas nas quais a descida de gradiente rasteja (como $f(x) = x^4$ perto de $x = 0$, em que $f''(0) = 0$). A **convexidade $\mu$-forte** ($\mu > 0$) exige que $f(\mathbf{x}) - \tfrac{\mu}{2}\|\mathbf{x}\|^2$ seja convexa:

<!--en:cd37f07f-->
- **Caracterização matricial:** para $f$ duas vezes diferenciável, a convexidade $\mu$-forte vale se e somente se $\nabla^2 f(\mathbf{x}) \succeq \mu\mathbf{I}$ em toda parte (todo autovalor da hessiana é pelo menos $\mu$).

<!--en:ec5e6b50-->
- **Existência e unicidade:** toda função contínua $\mu$-fortemente convexa em um conjunto convexo fechado possui conjuntos de subnível limitados e, portanto, admite um *único* minimizador global $\mathbf{x}^\star$.

<!--en:f78a8d75-->
- **Por que o decaimento de pesos ajuda a otimização:** somar $\tfrac{\lambda}{2}\|\mathbf{w}\|^2$ a qualquer perda convexa torna imediatamente a função objetivo $\lambda$-fortemente convexa.

<!--en:16d3105b-->
::: {.slide title="O Sanduíche de Curvatura e o Número de Condicionamento"}

<!--en:4ee0f87f-2-->
[Convexidade Forte]{.kicker}

<!--en:f1ca05d7-->
Combinar convexidade $\mu$-forte com $L$-suavidade ($\mu\mathbf{I} \preceq \nabla^2 f(\mathbf{x}) \preceq L\mathbf{I}$) ensanduícha $f(\mathbf{y})$ entre duas parábolas tangentes em cada ponto $\mathbf{x}$:

<!--en:92cbef3c-->
- **Piso quadrático ($\mu$):**
  $$f(\mathbf{y}) \ge f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y}-\mathbf{x}) + \tfrac{\mu}{2}\|\mathbf{y}-\mathbf{x}\|^2$$

<!--en:8dd0cb9b-->
- **Teto quadrático ($L$):**
  $$f(\mathbf{y}) \le f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y}-\mathbf{x}) + \tfrac{L}{2}\|\mathbf{y}-\mathbf{x}\|^2$$

<!--en:16168754-->
- **Número de condicionamento geral:** $\kappa = L/\mu \ge 1$ ($\mu = 1, L = 4 \implies \kappa = 4$ para $\tfrac12 x^2 + 3\log\cosh x$ à direita).

<!--en:0f324e80-->
::: {.slide title="Subgradientes: Hiperplanos Suporte nas Quinas"}

<!--en:50f1e4aa-->
[Convexidade Não Suave]{.kicker}

<!--en:0e1c0b7d-->
Perdas convexas não suaves como $\|\mathbf{x}\|_1$ e a perda *hinge* $\max(0, 1 - z)$ possuem quinas onde não existe gradiente. Um vetor $\mathbf{g} \in \mathbb{R}^d$ é um **subgradiente** de $f$ em $\mathbf{x}$ se define um hiperplano suporte global para todo $\mathbf{y}$:

<!--en:a940a468-->
- **Subdiferencial $\partial f(\mathbf{x})$:** o conjunto de todos os subgradientes em $\mathbf{x}$ (por exemplo, $\partial|x|(0) = [-1, 1]$).

<!--en:509d0cb4-->
- **Regra universal de otimalidade:** $\mathbf{x}^\star$ é um minimizador global de $f$ se e somente se $\mathbf{0} \in \partial f(\mathbf{x}^\star)$.

<!--en:d7b945fa-->
::: {.slide title="Desigualdade de Jensen: Esperanças de Funções Convexas"}

<!--en:fcd9e0bd-->
[Consequências da Convexidade]{.kicker}

<!--en:f0f71b66-->
Para qualquer função convexa $f : C \to \mathbb{R}$ e vetor aleatório $\mathbf{Z} \in C$ com média $\mathbf{m} = \mathbb{E}[\mathbf{Z}]$:

<!--en:0e181874-->
- **Demonstração em três linhas:** escolha um subgradiente $\mathbf{g} \in \partial f(\mathbf{m})$ de modo que $f(\mathbf{Z}) \ge f(\mathbf{m}) + \mathbf{g}^\top(\mathbf{Z} - \mathbf{m})$; tomar a esperança anula o termo linear $\mathbf{g}^\top\mathbb{E}[\mathbf{Z} - \mathbf{m}] = 0$.

<!--en:239bfef5-->
- **Certificado de igualdade estrita:** para $f$ estritamente convexa, vale a igualdade se e somente se $\mathbf{Z} = \mathbf{m}$ quase certamente.

<!--en:a7b455d2-->
::: {.slide title="A Desigualdade de Jensen Demonstra a Divergência KL ≥ 0"}

<!--en:e3be9381-->
[Teoria da Informação]{.kicker}

<!--en:51b32d5b-->
A desigualdade de Jensen é a base de desigualdades fundamentais em probabilidade, estatística e inferência variacional:

<!--en:284e65a3-->
- **Não negatividade da divergência KL (desigualdade de Gibbs):** para distribuições $p, q$ com $R = q(Z)/p(Z)$ em que $Z \sim p$, aplique a desigualdade de Jensen à função estritamente convexa $-\log$:
  $$D_{\mathrm{KL}}(p \,\|\, q) = \mathbb{E}_p\big[-\log R\big] \ge -\log\big(\mathbb{E}_p[R]\big) = -\log\sum_x p(x)\frac{q(x)}{p(x)} = -\log 1 = 0$$
  A convexidade estrita de $-\log$ garante $D_{\mathrm{KL}}(p \,\|\, q) = 0 \iff R = 1$ quase certamente $\iff p = q$.

<!--en:3bf2bb19-->
- **Desigualdade AM–GM:** aplicar Jensen à função côncava $\log$ fornece $\frac{1}{N}\sum_{i=1}^N x_i \ge \big(\prod_{i=1}^N x_i\big)^{1/N}$ para $x_i > 0$.

<!--en:582a684b-->
- **Cota inferior da evidência (ELBO):** limitar $\log \mathbb{E}_{q(z)}[p(x, z)/q(z)] \ge \mathbb{E}_{q(z)}[\log(p(x, z)/q(z))]$ sustenta os autoencoders variacionais e o algoritmo EM.

<!--en:96f818c0-->
::: {.slide title="Verificação por Monte Carlo de Jensen e Escala da KL"}

<!--en:e3be9381-2-->
[Teoria da Informação]{.kicker}

<!--en:d1fb8799-->
Sortear $10^6$ amostras normais padrão $Z \sim \mathcal{N}(0, 1)$ confirma a folga estrutural fixa de Jensen para $f(x) = e^x$, enquanto misturar $q$ em $p$ mostra a convergência quadrática $O(\varepsilon^2)$ da divergência KL:

<!--en:a21b110e-->
- Para $Z \sim \mathcal{N}(0, 1)$, $\mathbb{E}[e^Z] = e^{1/2} \approx 1.6487 > 1 = e^{\mathbb{E}[Z]}$.

<!--en:542a5403-->
- Cada redução de $10\times$ em $\varepsilon$ reduz $D_{\mathrm{KL}}(p \,\|\, (1-\varepsilon)p + \varepsilon q) \approx \frac{\varepsilon^2}{2}\sum_x \frac{(q(x)-p(x))^2}{p(x)}$ em $100\times$.

<!--en:780a0661-->
::: {.slide title="Por Que a Simples Convexidade Ainda Pode Rastejar: x² vs. x⁴"}

<!--en:9050d033-->
[Taxas de Convergência]{.kicker}

<!--en:e3c6fb43-->
Tanto $f(x) = x^2$ quanto $f(x) = x^4$ são suaves e estritamente convexas com único minimizador global $x^\star = 0$, mas apenas $x^2$ é fortemente convexa. Executar a descida de gradiente ($\eta = 1/8$, $x_0 = 1$) revela uma enorme diferença de velocidade:

<!--en:2796c0b6-->
- Em $x^2$ ($\mu = 2$), $x_k = (0.75)^k$ cai abaixo de $10^{-6}$ em $49$ passos; em $x^4$ ($f''(0) = 0$), o fator de contração $1 - 4\eta x_k^2 \to 1$ e $x_k \sim 1/\sqrt{k}$ ($f(x_k) \sim 1/k^2$).

<!--en:165fdd8a-->
::: {.slide title="Demonstrando a Taxa O(1/k) para Descida Convexa Suave"}

<!--en:92320639-->
[Demonstração de Convergência]{.kicker}

<!--en:81d7acc1-->
Para qualquer função $f$ convexa e $L$-suave com minimizador $\mathbf{x}^\star$, a descida de gradiente com $\eta = 1/L$ satisfaz:

<!--en:d162cd14-->
- **Passo 1: combinar o lema de descida e a cota inferior da tangente:** como $f(\mathbf{x}_k) - f^\star \le \nabla f(\mathbf{x}_k)^\top(\mathbf{x}_k - \mathbf{x}^\star)$,
  $$f(\mathbf{x}_{j+1}) - f^\star \le \nabla f(\mathbf{x}_j)^\top(\mathbf{x}_j - \mathbf{x}^\star) - \frac{1}{2L}\|\nabla f(\mathbf{x}_j)\|^2$$

<!--en:34ed45c4-->
- **Passo 2: completar o quadrado em uma queda de distância:**
  $$f(\mathbf{x}_{j+1}) - f^\star \le \frac{L}{2}\Big(\|\mathbf{x}_j - \mathbf{x}^\star\|^2 - \big\|\mathbf{x}_j - \tfrac{1}{L}\nabla f(\mathbf{x}_j) - \mathbf{x}^\star\big\|^2\Big) = \frac{L}{2}\Big(\|\mathbf{x}_j - \mathbf{x}^\star\|^2 - \|\mathbf{x}_{j+1} - \mathbf{x}^\star\|^2\Big)$$

<!--en:bb5f595e-->
- **Passo 3: soma telescópica sobre $j = 0, \ldots, k-1$:** como $f(\mathbf{x}_j)$ é não crescente, $k(f(\mathbf{x}_k) - f^\star) \le \sum_{j=0}^{k-1}(f(\mathbf{x}_{j+1}) - f^\star) \le \frac{L}{2}\|\mathbf{x}_0 - \mathbf{x}^\star\|^2$, independentemente da dimensão $d$.

<!--en:52dd19f1-->
::: {.slide title="Demonstrando a Taxa Linear sob Convexidade Forte"}

<!--en:92320639-2-->
[Demonstração de Convergência]{.kicker}

<!--en:73099295-->
Adicionar convexidade $\mu$-forte eleva a taxa sublinear $O(1/k)$ para convergência geométrica (linear):

<!--en:ea749ebe-->
- **Passo 1: limitar inferiormente a norma do gradiente pela folga de subotimalidade:** minimize ambos os lados do piso quadrático $f(\mathbf{y}) \ge f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y}-\mathbf{x}) + \tfrac{\mu}{2}\|\mathbf{y}-\mathbf{x}\|^2$ em relação a $\mathbf{y}$ (o lado direito é minimizado em $\mathbf{y} = \mathbf{x} - \tfrac{1}{\mu}\nabla f(\mathbf{x})$):
  $$f^\star \ge f(\mathbf{x}) - \frac{1}{2\mu}\|\nabla f(\mathbf{x})\|^2 \implies \frac12\|\nabla f(\mathbf{x})\|^2 \ge \mu\big(f(\mathbf{x}) - f^\star\big)$$

<!--en:2526f1eb-->
- **Passo 2: substituir no lema de descida com $\eta = 1/L$:**
  $$f(\mathbf{x}_{k+1}) - f^\star \le \big(f(\mathbf{x}_k) - f^\star\big) - \frac{1}{2L}\|\nabla f(\mathbf{x}_k)\|^2 \le \left(1 - \frac{\mu}{L}\right)\big(f(\mathbf{x}_k) - f^\star\big)$$

<!--en:582851f3-->
- **Contração geométrica:** desenrolar $k$ passos produz $f(\mathbf{x}_k) - f^\star \le (1 - 1/\kappa)^k(f(\mathbf{x}_0) - f^\star)$, atingindo acurácia relativa $\epsilon$ em $O(\kappa \log(1/\epsilon))$ iterações.

<!--en:4d93f125-->
::: {.slide title="Medindo o Fator Real de Contração em Quadráticas"}

<!--en:63718f6d-2-->
[Verificação Empírica]{.kicker}

<!--en:2f4003d3-->
Testar a descida de gradiente com $\eta = 1/L$ em um problema de mínimos quadrados com autovalores $\mu = 1$ e $L = 10$ ($\kappa = 10$) mostra que a folga real da perda contrai por $(1 - \mu/L)^2 = 0.81$ em vez de $1 - \mu/L = 0.90$:

<!--en:3928dd22-->
- **Por que o fator aparece ao quadrado:** em $\eta = 1/L$, o primeiro passo multiplica o erro no autovetor rígido por $1 - L/L = 0$; a distância lenta restante encolhe por $1 - \mu/L = 0.9$ a cada passo, logo a folga quadrática da perda encolhe por $(1 - \mu/L)^2 = 0.81$.

<!--en:0c6ba39e-->
::: {.slide title="Quatro Regras de Fechamento para Reconhecer Perdas Convexas"}

<!--en:1f29e515-->
[Cálculo Convexo]{.kicker}

<!--en:8afceaec-->
- **Somas não negativas e entradas afins:** $\sum_{i=1}^m w_i f_i(\mathbf{x})$ ($w_i \ge 0$) e $\mathbf{w} \mapsto f(\mathbf{X}\mathbf{w} + \mathbf{b})$ preservam a convexidade.

<!--en:18639ae6-->
- **Máximo pontual:** $\max_i f_i(\mathbf{x})$ é convexo porque $\mathrm{epi}(\max_i f_i) = \bigcap_i \mathrm{epi}(f_i)$ (certifica a perda *hinge* e $\|\mathbf{w}\|_1$).

<!--en:b03d5ac7-->
- **Composição monótona:** $h(g(\mathbf{x}))$ é convexa quando $g$ é convexa e $h$ é convexa *e não decrescente* (omitir a monotonicidade gera o poço duplo não convexo $(x^2 - 1)^2$).

<!--en:8d7280ca-->
::: {.slide title="Log-Sum-Exp e a Hessiana de Covariância do Softmax"}

<!--en:1f29e515-2-->
[Cálculo Convexo]{.kicker}

<!--en:d9ebe4a6-->
Na entropia cruzada multiclasse, $\mathrm{lse}(\mathbf{x}) = \log\sum_{i=1}^d e^{x_i}$ tem gradiente $\nabla\mathrm{lse}(\mathbf{x}) = \mathbf{s} = \mathrm{softmax}(\mathbf{x})$ e hessiana igual à covariância de um vetor de classe *one-hot* $\mathbf{e}_Y$ sorteado de $Y \sim \mathbf{s}$:

<!--en:94281aa2-->
- Como $v_Y$ é limitada, $\lambda_{\max}(\nabla^2\mathrm{lse}(\mathbf{x})) \le \tfrac12$ em toda parte ($\tfrac12$-suave), com curvatura nula ao longo de $\mathbf{1}$ (invariância por translação) e curvatura quase nula quando as previsões são confiantes.

<!--en:d6629923-->
::: {.slide title="Por Que Redes Neurais Profundas São Não Convexas"}

<!--en:c74a1608-->
[Além da Convexidade]{.kicker}

<!--en:ad1e3d46-->
Mesmo uma rede escalar de dois pesos $f(a, b) = (ab - 1)^2$ quebra a convexidade porque a composição com uma camada interna não afim viola nossas regras de fechamento:

<!--en:5befc1c4-->
- **Conjunto não convexo de minimizadores:** os minimizadores globais formam a hipérbole $\{ab = 1\}$. O ponto médio entre $(1, 1)$ e $(-1, -1)$ é a origem $(0, 0)$, que é um ponto de sela com $f(0, 0) = 1$ e autovalores da hessiana $\pm 2$.

<!--en:4dfbf226-->
- **Simetria de permutação em redes profundas:** permutar as $m$ unidades ocultas de uma camada produz $m!$ vetores distintos de parâmetros com perda idêntica, cujos pontos médios colapsam os atributos ocultos e elevam a perda.

<!--en:7339282e-->
::: {.slide title="A Condição de Polyak–Łojasiewicz e o Viés Implícito"}

<!--en:c74a1608-2-->
[Além da Convexidade]{.kicker}

<!--en:65b591a7-->
Relembre nossa demonstração sob convexidade forte: ela usou a convexidade *apenas* para estabelecer a **desigualdade de Polyak–Łojasiewicz (PL)**:

<!--en:48dedfb4-->
- **Paisagens PL não convexas:** $f(x) = x^2 + 3\sin^2 x$ tem $f''(x) \in [-4, 8]$ (não convexa), mas satisfaz PL com $\mu \approx 0.1755$ e converge linearmente. Redes largas sobreparametrizadas satisfazem condições PL locais em torno de variedades de minimizadores interpoladores, nas quais o **viés implícito** do otimizador seleciona uma solução específica (por exemplo, norma $\ell_2$ mínima ou margem máxima).

<!--en:c812d48e-->
::: {.slide title="Teste de Conceitos: Convexidade, Taxas e Subgradientes"}

<!--en:26a317d8-->
[Teste de Conceitos]{.kicker}

<!--en:a36280b3-->
Teste seu domínio dos testes de convexidade, subgradientes e taxas de convergência:

<!--en:180ee966-->
1. Considere $f(x) = x\log x$ em $x > 0$. A função $f$ é convexa em $(0, \infty)$? É $\mu$-fortemente convexa em $(0, 1]$? É $\mu$-fortemente convexa em $(0, \infty)$?

<!--en:ee1df048-->
2. Qual é o subdiferencial $\partial f(z)$ da perda *hinge* $f(z) = \max(0, 1 - z)$ na quina $z = 1$?

<!--en:5a73af4e-->
3. Em $f(\mathbf{x}) = \tfrac12(x_1^2 + 1000\,x_2^2)$ com $\eta = 1/L = 10^{-3}$, quantos passos são necessários para reduzir $f(\mathbf{x}_k) - f^\star$ por um fator de $10^{-6}$ segundo a cota geral $(1 - \mu/L)^k$ contra a taxa quadrática exata $(1 - \mu/L)^{2k}$?

<!--en:ca5ab381-->
**Respostas:** **(1)** Como $f''(x) = 1/x > 0$, $f$ é estritamente convexa em $(0, \infty)$. Em $(0, 1]$, $f''(x) \ge 1$, logo ela é $1$-fortemente convexa. Em $(0, \infty)$, $f''(x) = 1/x \to 0$ quando $x \to \infty$, de modo que nenhum $\mu > 0$ positivo limita $f''(x)$ por baixo globalmente. **(2)** A derivada à esquerda é $f'_-(1) = -1$ e a derivada à direita é $f'_+(1) = 0$, logo $\partial f(1) = [-1, 0]$. **(3)** A cota geral da classe $(1 - 10^{-3})^k \le 10^{-6}$ fornece $k \approx 13{,}815$ passos; a contração quadrática exata $(1 - 10^{-3})^{2k}$ reduz isso pela metade, para $\approx 6{,}908$ passos (e o passo ótimo $\eta^\star = 2/(\mu+L)$ reduz novamente pela metade, para $3{,}454$).

<!--en:cb6f66c4-->
::: {.slide title="Resumo: Convexidade e Garantias de Otimização"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:66c27d60-->
| Classe de funções | Condição matemática definidora | Propriedades do minimizador | Taxa da GD ($\eta = 1/L$) | Exemplos canônicos |

<!--en:ce0bffd7-->
| **Convexa ($L$-suave)** | $f(\mathbf{y}) \ge f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y}-\mathbf{x})$ ($\nabla^2 f \succeq \mathbf{0}$) | Local = global; conjunto de minimizadores é convexo | $f(\mathbf{x}_k) - f^\star \le \frac{L\|\mathbf{x}_0 - \mathbf{x}^\star\|^2}{2k}$ | Mínimos quadrados, entropia cruzada logística e softmax |

<!--en:6c5c2cde-->
| **Estritamente convexa** | Desigualdade estrita da corda/tangente para $\mathbf{x} \neq \mathbf{y}$ | No máximo um minimizador global | Sublinear se $f''(\mathbf{x}^\star) = 0$ (p. ex., $x^4 \sim 1/k^2$) | $x^4$, $e^x$, divergência KL $D_{\mathrm{KL}}(p \,\|\, q)$ |

<!--en:36cf1f76-->
| **$\mu$-fortemente convexa** | $\nabla^2 f(\mathbf{x}) \succeq \mu\mathbf{I} \succ \mathbf{0}$ ($\kappa = L/\mu$) | Único minimizador global $\mathbf{x}^\star$ sempre existe | $f(\mathbf{x}_k) - f^\star \le (1 - 1/\kappa)^k(f_0 - f^\star)$ | Qualquer perda convexa + decaimento *ridge* $\tfrac{\lambda}{2}\|\mathbf{w}\|^2$ |

<!--en:9812987c-->
| **Convexa não suave** | Hiperplano suporte com $\mathbf{g} \in \partial f(\mathbf{x})$ | $\mathbf{x}^\star$ ótimo $\iff \mathbf{0} \in \partial f(\mathbf{x}^\star)$ | $O(1/\sqrt{k})$ com passos decrescentes de subgradiente | Penalidade $\ell_1$ $\|\mathbf{w}\|_1$, perda *hinge* de SVM |

<!--en:90b66439-->
| **PL não convexa** | $\tfrac12\|\nabla f(\mathbf{x})\|^2 \ge \mu(f(\mathbf{x}) - f^\star)$ | Todo ponto estacionário é mínimo global | $f(\mathbf{x}_k) - f^\star \le (1 - \mu/L)^k(f_0 - f^\star)$ | $x^2 + 3\sin^2 x$; redes largas interpoladoras localmente |
