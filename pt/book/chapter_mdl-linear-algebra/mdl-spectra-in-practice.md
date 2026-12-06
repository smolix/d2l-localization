<!--en:e1e173bc-->
# Espectros na Prática

<!--en:3780cc39-->
Na :numref:`sec_mdl-eigendecompositions`, nossas matrizes eram pequenas o bastante para serem fatoradas à mão, e seus autovalores cumpriram cada promessa: o erro da navegadora encolhia por $1/4$ a cada clique, exatamente como previa o segundo autovalor. Fora dos exemplos de livro-texto, ambos os confortos desaparecem. A matriz de links da web tem bilhões de linhas, de modo que ninguém escreve seu polinômio característico nem calcula uma decomposição completa em autovalores. Mesmo quando os autovalores são conhecidos, eles garantem menos do que aparentam. Um bloco de Jordan cujos dois autovalores são $0.99$ ainda cresceu até norma 37 antes de decair (:numref:`subsec_mdl-jordan`), e a retropropagação ao longo de uma rede recorrente multiplica o gradiente por cinquenta matrizes *diferentes* em vez de aplicar uma mesma matriz cinquenta vezes.

<!--en:195de91f-->
Esta seção enfrenta esses dois problemas em sequência. Primeiro, o que podemos descobrir sobre os autovalores de uma matriz grande demais para ser fatorada? Surpreendentemente muito: os próprios elementos confinam todos os autovalores a alguns discos no plano complexo, e a multiplicação repetida matriz–vetor, a única operação que continua barata em grande escala, encontra o maior autovalor e seu autovetor. Foi assim que o PageRank foi originalmente calculado. Segundo, o que os autovalores deixam de dizer sobre um número finito de passos, ou sobre um produto de matrizes variáveis? Aqui a resposta pede cautela. Os autovalores governam o comportamento de longo prazo das potências de uma única matriz; para qualquer outra situação precisamos de normas matriciais e, em última instância, dos valores singulares da :numref:`sec_mdl-svd-low-rank`.

<!--en:4ef0bfe2-->
Nem todo tópico abaixo tem o mesmo peso no aprendizado profundo, e convém saber onde concentrar a atenção. Três ideias reaparecem ao longo de todo o livro. A iteração de potências (:numref:`subsec_mdl-power-iteration`) estima o maior estiramento de uma camada, sendo o motor por trás da normalização espectral (:numref:`subsec_mdl-spectrum-control`). O crescimento transitório e os produtos de jacobianas (na :numref:`subsec_mdl-transient-growth` e na :numref:`subsec_mdl-jacobian-products`) fornecem a matemática por trás da explosão e do desaparecimento de gradientes da :numref:`sec_bptt`. E as matrizes aleatórias da :numref:`subsec_mdl-random-matrices` modelam as matrizes de pesos da :numref:`sec_numerical_stability` na inicialização. O teorema de Gershgorin e o PageRank são destaques clássicos que surgem com menos frequência no aprendizado profundo, de modo que um leitor com pressa pode passar rapidamente por ambos; os pseudoespectros (:numref:`subsec_mdl-pseudospectra`) são um diagnóstico especializado que também pode ser pulado em uma primeira leitura. Todos os exemplos numéricos abaixo utilizam NumPy.

<!--en:cfbcdcaf-->
## Localizando e Calculando Autovalores

<!--en:97d3f7a4-->
### Discos de Gershgorin

<!--en:58f1ed31-->
Podemos saber aproximadamente onde ficam os autovalores de uma matriz sem jamais calculá-los? Para uma matriz diagonal, os autovalores são simplesmente os elementos diagonais. A intuição sugere que, se os elementos fora da diagonal forem pequenos, os autovalores deverão permanecer próximos desses elementos diagonais. O teorema a seguir torna essa intuição exata, e sua demonstração leva apenas três linhas.

<!--en:13b558b5-->
**Teorema (Gershgorin** :cite:`Gershgorin.1931`**).** *Seja $\mathbf{A}=(a_{ij})$ qualquer matriz $n\times n$ e, para cada linha $i$, seja $r_i=\sum_{j\neq i}|a_{ij}|$ a soma dos valores absolutos de seus elementos fora da diagonal. Seja $\mathcal{D}_i$ o disco fechado no plano complexo de centro $a_{ii}$ e raio $r_i$. Então todo autovalor de $\mathbf{A}$ pertence à união $\bigcup_i\mathcal{D}_i$.*

<!--en:f0b641ba-->
**Demonstração.** Suponha $\mathbf{A}\mathbf{v}=\lambda\mathbf{v}$ com $\mathbf{v}\neq\mathbf 0$ e escolha um índice $i$ no qual $\mathbf{v}$ tenha seu elemento de maior módulo, de modo que $|v_i|\ge|v_j|$ para todo $j$ e $v_i\neq0$. Ler a linha $i$ de $\mathbf{A}\mathbf{v}=\lambda\mathbf{v}$ fornece

<!--en:49a45144-->
Dividindo ambos os lados por $v_i$ e tomando módulos, usamos o fato de que $|v_j/v_i|\le 1$ para todo $j$:

<!--en:b20da78d-->
o que diz que $\lambda\in\mathcal{D}_i$. $\blacksquare$

<!--en:79e0d74d-->
Repare no que a demonstração realmente nos informa: cada autovalor cai no disco da linha em que seu autovetor tem maior módulo. Como não conhecemos essa linha de antemão, o teorema garante apenas que todo autovalor está em algum lugar na união dos $n$ discos. Para ver isso em ação, considere a matriz não simétrica

<!--en:871f4793-->
Seus três discos têm centros $4$, $4$ e $1$, com raios $1$, $1.5$ e $0.5$. Os dois discos centrados em $4$ se sobrepõem (de fato, um está contido no outro), ao passo que o disco centrado em $1$ é completamente disjunto deles, pois $|4-1|=3>1.5+0.5$. Os autovalores reais e complexos da matriz são $3.99\pm0.96i$ e $1.03$: o par complexo conjugado fica dentro dos dois discos centrados em $4$, e o autovalor real fica dentro do disco isolado centrado em $1$. A :numref:`fig_mdl-la-gershgorin` exibe os discos ao lado dos autovalores.

<!--en:70ab8624-->
![Discos de Gershgorin da matriz $3\times3$ do texto (centros nos elementos diagonais, raios dados pelas somas dos módulos fora da diagonal em cada linha) e seus autovalores (cruzes). Os dois discos sobrepostos centrados em 4 abrigam juntos dois autovalores, o par complexo; o disco disjunto centrado em 1 abriga o terceiro.](../img/mdl-la-gershgorin.svg)

<!--en:f5d358d4-->
Essa divisão, com dois autovalores no par sobreposto e um no disco isolado, não é coincidência. *Se uma união de $m$ discos é conexa e disjunta de todos os discos restantes, ela contém exatamente $m$ autovalores*, contados com multiplicidade. A razão é a continuidade: conforme escalonamos os elementos fora da diagonal desde zero até seus valores reais, os autovalores partem dos elementos diagonais e movem-se continuamente, de modo que jamais podem saltar através do vazio entre grupos separados de discos :cite:`Horn.Johnson.2012`. Verifiquemos numericamente os centros, os raios e os autovalores.

<!--en:6df61825-->
Aqui o par complexo situa-se à distância $0.96$ de $4$, bem perto da borda do disco interno de raio $1$, mostrando que a cota de Gershgorin pode ser quase justa.

<!--en:89731b45-->
Um corolário imediato dispensa qualquer cálculo. Se $\mathbf{A}$ é *estritamente diagonalmente dominante* com elementos diagonais positivos, isto é, $a_{ii}>r_i$ para todo $i$, então todo disco fica estritamente no semiplano direito aberto. Zero não pode ser autovalor, logo $\mathbf{A}$ é automaticamente invertível. Se $\mathbf{A}$ também for simétrica, seus autovalores são reais e estritamente positivos, o que a torna definida positiva.

<!--en:b5c7190c-->
### Iteração de Potências

<!--en:12cb0c67-->
Os discos de Gershgorin localizam autovalores apenas de forma aproximada. E se quisermos um autovalor acurado de uma matriz com um bilhão de linhas? Fatorar uma matriz dessas está fora de cogitação, mas, se ela for esparsa, ainda podemos multiplicá-la por um vetor a baixo custo. O que acontece se partirmos de um vetor $\mathbf{v}_0$ e simplesmente multiplicarmos por $\mathbf{A}$ repetidas vezes?

<!--en:0fec5fef-->
A expansão em potências $\mathbf{A}^k\mathbf{x} = \sum_i c_i\lambda_i^k\mathbf{v}_i$ da :numref:`subsec_mdl-diagonalization` dá a resposta. Suponha que $\mathbf{A}$ seja diagonalizável com autovetores $\mathbf{v}_i$, ordenados pelo módulo de seus autovalores, e suponha que o maior autovalor seja *estritamente dominante*, isto é, $|\lambda_1|>|\lambda_2|\ge\cdots\ge|\lambda_n|$. (Quando $\mathbf{A}$ é real, a dominância estrita força $\lambda_1$ a ser real também, pois um autovalor complexo compartilharia o módulo com seu conjugado complexo.) Expandir $\mathbf{v}_0=\sum_i c_i\mathbf{v}_i$ e colocar $\lambda_1^k$ em evidência fornece

<!--en:5a0cda42-->
Toda razão $|\lambda_i/\lambda_1|$ para $i\ge 2$ é estritamente menor que $1$, de modo que todos os termos restantes tendem a zero à medida que $k$ cresce. Desde que $c_1\neq 0$, a expressão entre parênteses converge para $c_1\mathbf{v}_1$. Assim, a direção de $\mathbf{A}^k\mathbf{v}_0$ aproxima-se do autovetor dominante $\mathbf{v}_1$ com erro decaindo como $|\lambda_2/\lambda_1|^k$, enquanto seu comprimento é multiplicado por um fator que tende a $|\lambda_1|$ a cada passo. Para evitar overflow ou underflow nos elementos, normalizamos o vetor de volta ao comprimento unitário após cada multiplicação; esse laço simples é a *iteração de potências* :cite:`Golub.Van-Loan.1996`. Quando $\mathbf{A}$ é simétrica, podemos fazer ainda melhor para o próprio autovalor: o quociente de Rayleigh do iterado atual converge para $\lambda_1$ à taxa quadrática $|\lambda_2/\lambda_1|^{2k}$. Como os autovetores de uma matriz simétrica são ortogonais, um desalinhamento direcional de tamanho $\delta$ desloca o quociente de Rayleigh apenas por $O(\delta^2)$ (Exercício :exref:`ex_mdl-eigendecomposition-power-iteration-rates`).

<!--en:358f4c83-->
Podemos observar ambas as taxas em um exemplo concreto $2\times 2$. Na :numref:`sec_linear-algebra`, calculamos os iterados de $\mathbf{S}=\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$ a partir de $\mathbf{e}_1$: $(2,1)$, $(5,4)$, $(14,13)$ e, em geral, $\bigl((3^k+1)/2,\,(3^k-1)/2\bigr)$. Em termos dos autovetores unitários $\mathbf{v}_1=(1,1)/\sqrt2$ e $\mathbf{v}_2=(1,-1)/\sqrt2$, temos $\mathbf{e}_1=(\mathbf{v}_1+\mathbf{v}_2)/\sqrt2$, logo

<!--en:89e04bde-->
Com $|\lambda_2/\lambda_1|=1/3$, o erro direcional cai por um fator de $3$ a cada passo: o seno do ângulo até $\mathbf{v}_1$ vale $0.316$, $0.110$ e $0.037$ para $k=1,2,3$. Enquanto isso, o erro do quociente de Rayleigh cai por um fator de $9$ por passo: $0.2$, $0.024$ e $0.0027$. A :numref:`fig_mdl-la-power-iter` traça ambas as curvas em escala logarítmica.

<!--en:d5557aff-->
![Iteração de potências em $\mathbf S=\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$ partindo de $\mathbf e_1$. O erro de direção cai por um fator de 3 por passo, enquanto a estimativa do autovalor melhora por um fator de 9 por passo, a taxa quadrática proveniente de autovetores ortogonais. As retas tracejadas mostram $3^{-k}$ e $2\cdot9^{-k}$.](../img/mdl-la-power-iter.svg)

<!--en:60bc8016-->
Quando a iteração de potências pode falhar? Duas hipóteses na :eqref:`eq_mdl-power-iter` importam. Primeiro, o vetor inicial precisa ter componente não nula ao longo de $\mathbf{v}_1$ ($c_1\neq 0$); escolher $\mathbf{v}_0$ aleatoriamente garante isso com probabilidade um. Segundo, o maior autovalor precisa ser estritamente dominante. Se o maior módulo for compartilhado por um par complexo conjugado, a componente dominante do iterado gira indefinidamente em vez de se fixar em uma única reta. A razão entre normas consecutivas oscila então para sempre, exatamente como ocorreu para a matriz recorrente da :numref:`subsec_mdl-complex-rotation`. Mesmo nesse caso, porém, a média geométrica $\|\mathbf A^k\mathbf v_0\|^{1/k}$ ainda converge para o maior módulo.

<!--en:57f7afb6-->
Matrizes com elementos estritamente positivos evitam essa dificuldade por completo: como veremos na :numref:`subsec_mdl-pagerank`, o teorema de Perron–Frobenius garante um autovalor real, simples e estritamente dominante. Testemos isso executando 200 passos de iteração de potências em uma matriz aleatória $5\times 5$ com elementos sorteados uniformemente em $[0,1]$, partindo de um vetor aleatório e comparando a razão final de normas com o verdadeiro maior módulo de autovalor.

<!--en:aa1feedf-->
Em todo sorteio, a razão de normas coincide com o maior módulo de autovalor em todos os dígitos impressos. Para ver quão típica é essa convergência rápida, calculemos a razão espectral $|\lambda_2/\lambda_1|$ ao longo de 10 000 matrizes positivas desse tipo. Para comparação, sorteamos também 10 000 matrizes com elementos gaussianos padrão, sem garantia de positividade, e medimos com que frequência seus autovalores dominantes formam um par complexo conjugado.

<!--en:28a95d0e-->
Para elementos positivos uniformes, a razão espectral fica aproximadamente entre $0.14$ e $0.37$ em nove de cada dez sorteios, de modo que 200 iterações levam o erro de direção muito abaixo da precisão de ponto flutuante. Para elementos gaussianos, em contrapartida, cerca de quatro em cada dez sorteios apresentam um par dominante complexo, e nessas matrizes a razão de normas jamais se estabiliza.

<!--en:cd04626c-->
### PageRank

<!--en:bdcc93ad-->
Para matrizes com elementos não negativos, o autovetor dominante é muitas vezes exatamente o objeto de interesse, e a iteração de potências é como o calculamos. Para enunciar quando esse autovetor é único e bem comportado, dizemos que uma matriz não negativa é *irredutível* se, no grafo direcionado que coloca uma aresta $j\to i$ sempre que $a_{ij}>0$, todo nó puder alcançar todos os demais nós. O *teorema de Perron–Frobenius* :cite:`Horn.Johnson.2012` garante que toda matriz não negativa irredutível possui um autovalor real positivo igual ao maior módulo entre todos os seus autovalores, que esse autovalor é simples e que seu autovetor pode ser escolhido com elementos estritamente positivos. Se todos os elementos da matriz forem estritamente positivos, esse autovalor é além disso estritamente dominante, o que significa que todo outro autovalor tem módulo estritamente menor.

<!--en:e70e0e8c-->
O algoritmo PageRank original do Google :cite:`Brin.Page.1998` transforma a classificação de páginas da web exatamente em um problema de autovetor desse tipo. Considere uma web em miniatura com três páginas e links $1\to2$, $2\to1$ e $2\to3$. Um navegante aleatório segue um link de saída escolhido uniformemente ao acaso. A página $3$ não tem links de saída, então corrigimos esse beco sem saída permitindo que o navegante salte da página $3$ para qualquer página com igual probabilidade. A matriz de transição corrigida $\mathbf{P}$ é estocástica por colunas, com a coluna $j$ guardando as probabilidades de clique a partir da página $j$:

<!--en:97973814-->
No longo prazo, a fração de tempo que o navegante passa em cada página é a distribuição estacionária $\boldsymbol{\pi}$ que satisfaz $\mathbf{P}\boldsymbol{\pi}=\boldsymbol{\pi}$. Podemos resolvê-la à mão: as linhas $1$ e $3$ fornecem ambas $\pi_1=\tfrac12\pi_2+\tfrac13\pi_3=\pi_3$, e substituir $\pi_1=\pi_3$ de volta na linha $1$ dá $\pi_2=\tfrac43\pi_3$. Normalizar os elementos para somarem $1$ produz $\boldsymbol{\pi}=(0.3,0.4,0.3)$. A página $2$ fica em primeiro lugar porque a página $1$ lhe envia todos os seus cliques, enquanto a página $2$ divide os seus entre as páginas $1$ e $3$. Os autovalores de $\mathbf{P}$ são $1$, $-\tfrac23$ e $0$, de modo que a iteração de potências a partir de qualquer distribuição inicial converge à taxa $2/3$ por passo.

<!--en:4dedcb62-->
De fato, *toda* matriz estocástica por colunas tem $1$ como autovalor de maior módulo. Primeiro, como cada coluna soma $1$, temos $\mathbf{1}^\top\mathbf{P}=\mathbf{1}^\top$, o que significa que $1$ é autovalor de $\mathbf{P}^\top$ e, portanto, também de $\mathbf{P}$ (uma matriz e sua transposta compartilham o mesmo polinômio característico, pois $\det\mathbf{X}^\top=\det\mathbf{X}$). Segundo, aplicar o teorema de Gershgorin a $\mathbf{P}^\top$, cujas linhas são as colunas de $\mathbf{P}$, coloca todo autovalor dentro de um disco de centro $p_{ii}\ge 0$ e raio $1-p_{ii}$; todo disco desse tipo está contido no disco unitário.

<!--en:5a014a71-->
A web real, contudo, é bem mais desarrumada do que nosso exemplo de três páginas: contém ciclos de links e bolsões isolados de páginas dos quais um navegante não consegue escapar. A matriz corrigida $\mathbf{P}$ pode então deixar de ser irredutível ou ter vários autovalores de módulo $1$. Por exemplo, um ciclo simples de quatro páginas tem autovalores $\pm 1$ e $\pm i$, de modo que a iteração de potências sem amortecimento sobre ele jamais se estabiliza (Exercício :exref:`ex_mdl-eigendecomposition-pagerank-damping`). O PageRank resolve ambos os problemas de uma só vez iterando a matriz *amortecida*

<!--en:59a39ac2-->
que descreve um navegante que segue um link aleatório com probabilidade $0.85$ e teletransporta-se para uma página escolhida uniformemente ao acaso com probabilidade $0.15$. Como todos os elementos de $\mathbf{G}$ são estritamente positivos, o teorema de Perron–Frobenius aplica-se por construção. Melhor ainda, :citet:`Haveliwala.Kamvar.2003` mostram que $|\lambda_2(\mathbf{G})|\le\alpha$, de modo que o erro da iteração de potências encolhe por pelo menos um fator de $0.85$ a cada passo, por mais emaranhado que seja o grafo de links. Essa única cota tornou viável o PageRank em escala da web: cinquenta varreduras reduzem o erro por um fator superior a $3000$ ($0.85^{50}\approx 3\times 10^{-4}$), independentemente de quantos bilhões de páginas haja no grafo.

<!--en:3df2dfa3-->
Em escala da web, $\mathbf{P}$ é armazenada de forma esparsa com um elemento por link, e a matriz densa $\mathbf{G}$ jamais é formada explicitamente. Para qualquer vetor de probabilidades $\mathbf{p}$ (em que $\mathbf{1}^\top\mathbf{p}=1$), podemos avaliar $\mathbf{G}\mathbf{p}=\alpha\mathbf{P}\mathbf{p}+(1-\alpha)\tfrac1n\mathbf{1}$ usando apenas um produto matriz–vetor esparso somado a um deslocamento constante. A correção de becos sem saída para páginas sem links de saída é um termo de posto um tratado exatamente da mesma maneira.

<!--en:e6957210-->
## Iteração e Estabilidade

<!--en:833db468-->
### O Raio Espectral

<!--en:bb43f978-->
A iteração de potências destacou um único número: o maior módulo de autovalor. Esse número é chamado de *raio espectral*, $\rho(\mathbf{A})=\max_i|\lambda_i|$, e governa a taxa de crescimento de longo prazo das potências de uma única matriz fixa. A fórmula de Gelfand torna isso exato: para toda matriz quadrada $\mathbf{A}$ e toda norma matricial,

<!--en:039e84e6-->
A metade mais simples dessa afirmação, $\rho(\mathbf{A})\le\|\mathbf{A}^k\|^{1/k}$ para todo $k\ge 1$, é o Exercício :exref:`ex_mdl-eigendecomposition-spectral-radius-norms`.

<!--en:b72bdc5c-->
O que a fórmula de Gelfand *não* nos diz é o que ocorre em um passo fixo e finito $k$, e já encontramos duas matrizes em que essa lacuna faz diferença. O cisalhamento $\mathbf{T}=\left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$ tem $\rho(\mathbf{T})=1$, mas suas potências $\mathbf{T}^k=\left(\begin{smallmatrix}1&k\\0&1\end{smallmatrix}\right)$ crescem ilimitadamente, de modo que $\rho\le 1$ nem sequer mantém os iterados limitados. O bloco de Jordan $\mathbf{J}_2(0.99)$ tem $\rho<1$ e precisa por fim decair a zero, mas suas potências sobem até norma $37$ antes de virar para baixo, de modo que $\rho<1$ não impede um grande crescimento transitório. Quando, então, os autovalores controlam *cada* passo em vez de apenas o limite distante?

<!--en:30ac121b-->
### Matrizes Normais

<!--en:709d24c4-->
Ambos os nossos contraexemplos, o cisalhamento e o bloco de Jordan, são defeituosos: carecem de autovetores suficientes para formar uma base. Vamos direto ao extremo oposto e considerar matrizes que admitem uma base *ortonormal* de autovetores. Uma matriz assim atua de forma independente ao longo de direções mutuamente perpendiculares, de modo que seus autovalores devem contar toda a história a cada passo.

<!--en:f288ab87-->
Uma matriz real é chamada de *normal* se comuta com sua transposta, $\mathbf{A}^\top\mathbf{A}=\mathbf{A}\mathbf{A}^\top$ (para uma matriz complexa, substituímos a transposta pela transposta conjugada $\mathbf{A}^*$, exigindo $\mathbf{A}^*\mathbf{A}=\mathbf{A}\mathbf{A}^*$). Matrizes simétricas, matrizes ortogonais e os blocos de rotação–escala $r\mathbf{R}_\theta$ da :numref:`subsec_mdl-complex-rotation` são todos normais. Em contrapartida, nosso exemplo recorrente $\mathbf{A}=\left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$ não é normal: $\mathbf{A}\mathbf{A}^\top=\left(\begin{smallmatrix}5&5\\5&10\end{smallmatrix}\right)$, ao passo que $\mathbf{A}^\top\mathbf{A}=\left(\begin{smallmatrix}2&-1\\-1&13\end{smallmatrix}\right)$. Essa falta de comutatividade é a razão pela qual seus iterados espiralaram ao longo de elipses em vez de círculos.

<!--en:8c40641f-->
O *teorema espectral complexo* :cite:`Horn.Johnson.2012` caracteriza completamente essa classe: uma matriz é normal se e somente se possui uma autobase ortonormal sobre $\mathbb{C}$, isto é, $\mathbf{A}=\mathbf{U}\boldsymbol{\Lambda}\mathbf{U}^*$ com $\mathbf{U}$ unitária ($\mathbf{U}^*\mathbf{U}=\mathbf{I}$). A demonstração segue o mesmo argumento indutivo do teorema espectral real na :numref:`subsec_mdl-spectral-theorem`.

<!--en:fc5aaf26-->
Para medir a amplificação de pior caso em um único passo, escrevemos $\|\mathbf{X}\|_2=\max_{\|\mathbf{x}\|=1}\|\mathbf{X}\mathbf{x}\|$ para a *norma espectral* de $\mathbf{X}$, o maior fator pelo qual $\mathbf{X}$ pode esticar um vetor. Como uma mudança unitária de base preserva comprimentos euclidianos, toda potência de uma matriz normal satisfaz

<!--en:da05fbcc-->
Para uma matriz normal, os autovalores controlam a amplificação de pior caso em absolutamente todo passo $k$, e não apenas assintoticamente.

<!--en:f7227730-->
O que acontece quando $\mathbf{A}$ é diagonalizável, $\mathbf{A}=\mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1}$, mas não é normal? Agora a matriz de autovetores $\mathbf{V}$ deixa de ser ortogonal, e a submultiplicatividade da norma espectral fornece apenas a cota superior

<!--en:01376cd7-->
O pré-fator $\kappa_2(\mathbf{V})$ é o número de condicionamento (:numref:`subsec_mdl-condition-number`) da matriz de autovetores. Ele vale $1$ quando os autovetores são ortogonais e cresce arbitrariamente quando dois autovetores apontam quase na mesma direção. O crescimento transitório que ele permite tem uma causa geométrica clara: cancelamento. Quando os autovetores são quase paralelos, um vetor unitário comum só pode ser expresso como combinação de autocomponentes enormes que quase se anulam mutuamente. Conforme aplicamos $\mathbf{A}$ repetidamente, essas componentes decaem a taxas diferentes, o delicado cancelamento se desfaz e o iterado infla em comprimento antes que o decaimento exponencial comum finalmente assuma o controle.

<!--en:dd19c715-->
### Crescimento Transitório

<!--en:ae2ff35d-->
A matriz mais simples que exibe esse crescimento transitório é a matriz triangular superior $2\times 2$

<!--en:ece013d5-->
Seus autovalores são seus elementos diagonais $0.9$ e $0.8$. Ambos ficam confortavelmente dentro do círculo unitário e, por serem distintos, $\mathbf{M}$ é diagonalizável. Calculemos seus autovetores à mão e expandamos o vetor unitário $\mathbf{e}_2=(0,1)$ neles. Para $\lambda=0.9$, a segunda linha de $\mathbf{M}-0.9\mathbf{I}$ é $-0.1v_2=0$, dando $\mathbf{v}_1=(1,0)$. Para $\lambda=0.8$, a primeira linha de $\mathbf{M}-0.8\mathbf{I}$ é $0.1v_1+4v_2=0$, dando $\mathbf{v}_2=(-40,1)$. Repare em quão próximas estão essas duas direções: o ângulo entre elas é de apenas $\arctan(1/40)\approx 1.4^\circ$. Expandir $\mathbf{e}_2$ nessa base quase paralela fornece $\mathbf{e}_2=40\mathbf{v}_1+\mathbf{v}_2$, e aplicar a expansão em potências na base de autovetores (:numref:`subsec_mdl-diagonalization`) resulta em

<!--en:8a4b4d40-->
Em $k=0$, um vetor de comprimento $1$ é obtido como a diferença de duas autocomponentes de comprimento aproximado $40$. Ambas as componentes decaem a cada passo, mas, como $0.8^k$ cai mais rápido que $0.9^k$, o cancelamento se desfaz e a soma inicialmente cresce. A primeira coordenada $40(0.9^k-0.8^k)$ atinge seu máximo onde sua derivada em relação a $k$ se anula, isto é, onde $(9/8)^k=\ln 0.8/\ln 0.9$, o que ocorre em $k\approx 6.4$ com altura de cerca de $10.8$. A :numref:`fig_mdl-la-transient-cancel` ilustra as duas componentes em $k=0$ e em $k=6$. Para comparação, a cota geral da :eqref:`eq_mdl-nonnormal-power-bound` com autovetores unitários tem $\kappa_2(\mathbf{V})=80$ e prevê $\|\mathbf{M}^6\|_2\le 80\cdot 0.9^6\approx 42.5$. A cota é válida, embora conservadora por um fator de quatro em relação ao pico verdadeiro de $10.8$.

<!--en:6a84b1a9-->
![Crescimento de $\mathbf M^k\mathbf e_2$ antes do decaimento. À esquerda: em $k=0$, o vetor unitário $\mathbf e_2$ é a diferença de duas autocomponentes de comprimento próximo de 40 que quase se cancelam. À direita: seis passos depois, as duas componentes decaíram por $0.9^6$ e $0.8^6$, desfazendo o cancelamento e produzindo um vetor mais de dez vezes mais longo. O eixo vertical está esticado cerca de 30 vezes; desenhados em escala, $\mathbf v_1$ e $\mathbf v_2$ distam apenas $1.4^\circ$.](../img/mdl-la-transient-cancel.svg)

<!--en:1e27a491-->
Verifiquemos esse cálculo numericamente e comparemos $\mathbf{M}$ com a matriz diagonal $\boldsymbol{\Lambda}=\operatorname{diag}(0.9,0.8)$, que tem exatamente os mesmos autovalores, mas é normal.

<!--en:aadf0122-->
Expresso nos autovetores unitários, $\mathbf{e}_2$ carrega dois coeficientes de módulo próximo de $40$, coincidindo com os comprimentos de $40\mathbf{v}_1$ e $\mathbf{v}_2$. A norma espectral $\|\mathbf{M}^k\|_2$ sobe até $10.8$ em $k=6$, ao passo que $\|\boldsymbol{\Lambda}^k\|_2$ jamais supera seu valor inicial igual a $1$. Embora ambas as matrizes compartilhem os mesmos autovalores, a matriz normal contrai desde o primeiro passo, enquanto a matriz não normal cresce mais de dez vezes antes de decair. O painel esquerdo da :numref:`fig_mdl-la-transient-growth` traça ambas as trajetórias em escala logarítmica; passado o pico, as duas curvas por fim descem com a mesma inclinação $\log 0.9$, exatamente como garante a fórmula de Gelfand.

<!--en:9b516838-->
![À esquerda: $\|\mathbf M^k\|_2$ e $\|\boldsymbol\Lambda^k\|_2$ para os mesmos autovalores 0.9 e 0.8; $\mathbf M$ sobe até 10.8 em $k=6$ antes de ambas as curvas decaírem com inclinação $\log 0.9$. À direita: os $\varepsilon$-pseudoespectros para $\varepsilon=0.05,0.1,0.2,0.4$; em torno da matriz normal $\boldsymbol\Lambda$ são simples discos de raio $\varepsilon$, enquanto em torno de $\mathbf M$ avançam muito além do círculo unitário.](../img/mdl-la-transient-growth.svg)

<!--en:25473ad4-->
### Pseudoespectros

<!--en:57f5db21-->
Esta subseção acrescenta um diagnóstico de não normalidade em vez de um fenômeno novo, podendo ser pulada em uma primeira leitura. Além do crescimento transitório, um segundo sintoma da não normalidade é a sensibilidade extrema dos autovalores a pequenas perturbações. Para tornar visível essa sensibilidade, o *$\varepsilon$-pseudoespectro* reúne todo número complexo que se torna autovalor de $\mathbf{A}+\mathbf{E}$ para alguma perturbação $\mathbf{E}$ de norma espectral no máximo $\varepsilon$. Convenientemente, o mesmo conjunto pode ser calculado diretamente a partir do *resolvente* $(z\mathbf{I}-\mathbf{A})^{-1}$:

<!--en:dd534921-->
em que a norma do resolvente é tomada como infinita nos próprios autovalores de $\mathbf{A}$. Demonstrar a equivalência dessas duas descrições é o Exercício :exref:`ex_mdl-eigendecomposition-pseudospectra-transient-growth`. Para uma matriz normal, a norma do resolvente em $z$ é simplesmente o inverso da distância de $z$ ao autovalor mais próximo, de modo que $\Lambda_\varepsilon(\mathbf{A})$ reduz-se à união dos discos de raio $\varepsilon$ centrados nos autovalores. Para uma matriz não normal como $\mathbf{M}$, a norma do resolvente pode ser imensamente maior, como podemos conferir em $z=1$ sobre o círculo unitário.

<!--en:d13b722a-->
Para $\boldsymbol{\Lambda}$, a norma do resolvente é $10$, o inverso da distância $0.1$ entre $1$ e o autovalor $0.9$. Para $\mathbf{M}$, ela salta para $200.3$: uma perturbação minúscula de tamanho $1/200.3\approx 0.005$ já empurra um autovalor de $\mathbf{M}$ para cima do círculo unitário, enquanto $\boldsymbol{\Lambda}$ requer uma perturbação vinte vezes maior, de tamanho $0.1$ (painel direito da :numref:`fig_mdl-la-transient-growth`). Como o arredondamento de ponto flutuante atua como uma pequena perturbação nos elementos da matriz, os autovalores calculados numericamente para uma matriz fortemente não normal podem ser surpreendentemente imprecisos. A :numref:`sec_mdl-linear-algebra-further-reading` aprofunda essa conexão por meio do teorema matricial de Kreiss.

<!--en:430b18b7-->
### Produtos de Jacobianas

<!--en:0f25ecc4-->
Até aqui multiplicamos um vetor repetidamente pela *mesma* matriz. As redes neurais recorrentes (:numref:`sec_bptt`) quebram até essa hipótese. Uma camada recorrente atualiza seu estado oculto segundo $\mathbf{h}_t=\phi(\mathbf{W}\mathbf{h}_{t-1}+\cdots)$, usando a mesma matriz de pesos $\mathbf{W}$ em cada passo, mas a retropropagação no tempo multiplica o gradiente pela sequência de jacobianas por passo $\mathbf{D}_t=\partial\mathbf{h}_t/\partial\mathbf{h}_{t-1}$:

<!--en:374b355b-->
Como a não linearidade $\phi$ é avaliada em um estado oculto diferente em cada instante de tempo, as jacobianas $\mathbf{D}_1,\ldots,\mathbf{D}_T$ são matrizes distintas, e a teoria das potências de uma única matriz deixa de valer.

<!--en:959ff8d5-->
De fato, os raios espectrais dos fatores individuais não dizem absolutamente nada sobre seu produto. Considere as duas matrizes $2\times 2$

<!--en:c04b4aa4-->
Tanto $\mathbf{D}_1$ quanto $\mathbf{D}_2$ são nilpotentes com $\rho=0$, de modo que toda potência de qualquer uma das duas anula-se já no segundo passo. Ainda assim, seu produto tem $\rho=4$: $\mathbf{D}_1$ copia a segunda coordenada na primeira dobrando-a, e $\mathbf{D}_2$ a copia de volta dobrando-a novamente.

<!--en:a8f2515a-->
Por isso, convém distinguir com clareza três grandezas diferentes ao estudar transformações lineares iteradas. O *raio espectral* fornece a taxa de crescimento assintótica das potências de uma única matriz fixa. A *norma espectral* limita qualquer produto finito de matrizes variáveis, pois a submultiplicatividade garante $\|\mathbf{D}_T\cdots\mathbf{D}_1\|_2\le\prod_t\|\mathbf{D}_t\|_2$ (em nosso exemplo, $4\le 2\cdot 2$). Por fim, o *maior expoente de Lyapunov*

<!--en:f2ae87c8-->
mede a taxa média de crescimento logarítmico por passo ao longo de um produto longo de matrizes variáveis. Quando os fatores são matrizes aleatórias independentes e identicamente distribuídas, esse limite existe com probabilidade um sob condições brandas :cite:`Furstenberg.Kesten.1960`.

<!--en:fbe5d67d-->
Quando um gradiente propaga-se de trás para frente por uma sequência de jacobianas com $\mu>0$, ele cresce exponencialmente e explode; quando $\mu<0$, encolhe exponencialmente e desaparece :cite:`bengio1994learning,Pascanu.Mikolov.Bengio.2013`. Repare que os remédios padrão no aprendizado profundo atuam sobre normas e jacobianas em vez de autovalores. A inicialização ortogonal :cite:`Saxe.McClelland.Ganguli.2014` escolhe uma matriz de pesos ortogonal de modo que uma recorrência linear preserve o comprimento euclidiano de todo vetor a cada passo, garantia muito mais forte do que $\rho=1$. O corte de gradiente (gradient clipping) limita diretamente a norma do gradiente após a retropropagação. Arquiteturas com portas como LSTMs e GRUs modificam as próprias jacobianas, criando caminhos pelos quais direções selecionadas atravessam com fatores próximos de $1$ (:numref:`subsec_bptt-gradient-pathologies`).

<!--en:3f1f985e-->
### Matrizes Aleatórias na Inicialização

<!--en:8c5e8c7e-->
Quão grandes são o raio espectral e a norma espectral das matrizes aleatórias de pesos de uma rede neural recém-inicializada? Considere uma matriz $n\times n$ $\mathbf{A}$ com elementos gaussianos padrão independentes, conhecida como *ensemble de Ginibre* real :cite:`Ginibre.1965`. Quando $n\to\infty$, os autovalores reescalonados por $1/\sqrt{n}$ espalham-se uniformemente sobre o disco unitário no plano complexo. Essa é a *lei circular*, demonstrada em geral por :citet:`Tao.Vu.2010` para elementos independentes e identicamente distribuídos de média $0$ e variância $1$. A lei circular indica onde vivem quase todos os autovalores, embora por si só não descarte alguns pontos discrepantes isolados. Um teorema separado estabelece que nenhum autovalor escapa do círculo unitário, de modo que $\rho(\mathbf{A})/\sqrt{n}\to 1$ com probabilidade um :cite:`Geman.1986`.

<!--en:7a366850-->
A norma espectral comporta-se de modo bem diferente: $\|\mathbf{A}\|_2/\sqrt{n}\to 2$ :cite:`Yin.Bai.Krishnaiah.1988`. Trata-se de um caso particular da lei de Marchenko–Pastur (:numref:`subsec_mdl-sample-covariance-mp`) na razão de aspecto $c=1$: o maior autovalor de $\tfrac1n\mathbf{A}^\top\mathbf{A}$ converge para a borda superior $(1+\sqrt{c})^2=4$, e $\|\mathbf{A}\|_2^2$ é simplesmente $n$ vezes esse autovalor. Já em $n=1000$, um único sorteio aleatório fica bem ao lado de ambos os limites assintóticos.

<!--en:aac88fc8-->
Para $n$ grande, o raio espectral cai a poucos pontos percentuais de $\sqrt{n}$, enquanto o maior estiramento fica próximo de $2\sqrt{n}$: uma matriz gaussiana aleatória estica certos vetores o dobro do que seus autovalores fariam esperar. Os esquemas padrão de inicialização dividem os pesos aleatórios por $\sqrt{\textrm{fan-in}}$ por um motivo completamente distinto. Com elementos de variância $1/n$, obtemos $\mathbb{E}\|\mathbf{A}\mathbf{x}\|^2=\|\mathbf{x}\|^2$ para todo vetor fixo $\mathbf{x}$, de modo que os comprimentos ao quadrado são preservados em média. Ter raio espectral próximo de $1$ é mero efeito colateral e, como mostrou a :numref:`subsec_mdl-jacobian-products`, não controla um produto de matrizes diferentes. Surpreendentemente, um produto longo de matrizes independentes com exatamente essa escala *encolhe* um vetor típico, produzindo $\mu<0$, embora cada fator individual preserve o comprimento ao quadrado em média. A razão está na concavidade do logaritmo: para um vetor unitário $\mathbf{x}$, a esperança de $\log\|\mathbf{A}\mathbf{x}\|^2$ fica estritamente abaixo do logaritmo da esperança de $\|\mathbf{A}\mathbf{x}\|^2$ (que vale $\log 1 = 0$), e são os logaritmos que se somam ao longo de um produto profundo (Exercício :exref:`ex_mdl-eigendecomposition-lyapunov-random-products`).

<!--en:167805fb-->
Tanto a matriz não normal $\mathbf{M}$ quanto a matriz gaussiana aleatória apontam para a mesma conclusão: os autovalores dizem pouco sobre quanto uma matriz estica vetores ao longo de um número finito de passos e, para matrizes retangulares, autovalores nem sequer existem. Para medir diretamente o estiramento, em qualquer matriz de qualquer forma, passamos a seguir aos valores singulares da :numref:`sec_mdl-svd-low-rank`.

<!--en:30ac03ff-->
## Resumo

<!--en:3e86da7d-->
Mesmo sem fatorar uma matriz, os discos de Gershgorin localizam seus autovalores diretamente a partir de seus elementos, e a iteração de potências extrai o autopar dominante à taxa geométrica $|\lambda_2/\lambda_1|$, mecanismo por trás do PageRank. O raio espectral $\rho(\mathbf{A})$ governa a taxa de longo prazo das potências de uma única matriz fixa e nada mais: uma matriz não normal pode crescer drasticamente antes de decair, e os autovalores de fatores individuais não revelam nada sobre um produto de matrizes variáveis. Para produtos de transformações variáveis, a norma espectral limita passos finitos e o maior expoente de Lyapunov fornece a taxa média de longo prazo. Uma matriz gaussiana aleatória $n\times n$ na inicialização torna concreta a diferença entre autovalores e estiramento: seu raio espectral fica próximo de $\sqrt{n}$, ao passo que sua norma espectral fica próxima de $2\sqrt{n}$.

<!--en:2294243a-->
## Exercícios

<!--en:360736b9-->
1. **Raio espectral e normas.** O raio espectral limita por baixo toda potência de uma matriz e, para matrizes normais, também a limita por cima.
    1. Mostre que $\rho(\mathbf{A})\le\|\mathbf{A}^k\|_2^{1/k}$ para toda matriz quadrada $\mathbf{A}$ e todo $k\ge1$.
    1. A cadeia da :eqref:`eq_mdl-normal-power-norm` utiliza dois fatos sem demonstração. Mostre que $\|\mathbf{U}\mathbf{X}\mathbf{U}^*\|_2=\|\mathbf{X}\|_2$ para toda matriz unitária $\mathbf{U}$ e toda matriz quadrada $\mathbf{X}$, e que a norma espectral de uma matriz diagonal é o maior módulo entre seus elementos diagonais.
    1. Mostre que a recíproca da :eqref:`eq_mdl-normal-power-norm` falha: encontre uma matriz $3\times3$ que não seja normal, mas satisfaça $\|\mathbf{A}^k\|_2=\rho(\mathbf{A})^k$ para todo $k\ge1$.
    1. Dado $t>0$, construa uma matriz diagonalizável $2\times2$ com raio espectral $1/2$ e $\|\mathbf{A}\|_2>t$.
   :exlabel:`ex_mdl-eigendecomposition-spectral-radius-norms`

<!--en:97b33b61-->
1. [code] **Taxas da iteração de potências.** Seja $\mathbf{S}$ a matriz da :numref:`fig_mdl-la-power-iter`.
    1. Pela :eqref:`eq_mdl-power-iter`, o desalinhamento entre o iterado e $\mathbf{v}_1$ decai à taxa $|\lambda_2/\lambda_1|=1/3$. Quantas iterações o reduzem por um fator de $100$?
    1. Seja $\mathbf{A}$ simétrica com autovetor unitário $\mathbf{v}_1$ associado a $\lambda_1$, e seja $\mathbf{x}=\mathbf{v}_1+\delta\mathbf{u}$ para um vetor unitário $\mathbf{u}$ ortogonal a $\mathbf{v}_1$. Mostre que o quociente de Rayleigh da :numref:`subsec_mdl-rayleigh` satisfaz $R(\mathbf{x})-\lambda_1=O(\delta^2)$, sem termo linear em $\delta$. A qual taxa o quociente de Rayleigh dos iterados de potências aproxima-se, portanto, de $\lambda_1$? Onde o argumento usa o fato de $\mathbf A$ ser simétrica?
    1. Repita o experimento da :numref:`fig_mdl-la-power-iter` para $\left(\begin{smallmatrix}1&0.1\\0.1&1\end{smallmatrix}\right)$, que tem os mesmos autovetores de $\mathbf S$ e autovalores 1.1 e 0.9, partindo de uma inicialização aleatória. Trace o seno do ângulo até $\mathbf v_1$ e o erro do quociente de Rayleigh em escala logarítmica ao longo de 30 passos. Preveja ambas as inclinações e o número de passos de que cada erro precisa para cair por um fator de 100, explicando por que essa matriz converge tão mais devagar do que $\mathbf S$.
   :exlabel:`ex_mdl-eigendecomposition-power-iteration-rates`

<!--en:0a32180b-->
1. [code] **Pseudoespectros e crescimento transitório.** ● Sejam $\mathbf{M}$ a matriz não normal da :eqref:`eq_mdl-nonnormal-example` e $\boldsymbol\Lambda=\operatorname{diag}(0.9,0.8)$ a matriz normal com os mesmos autovalores, como na :numref:`subsec_mdl-transient-growth`.
    1. Prove a igualdade dos dois conjuntos na :eqref:`eq_mdl-pseudospectrum`. Mostre primeiro que $\|(z\mathbf I-\mathbf A)^{-1}\|_2=1/\sigma_{\min}(z\mathbf I-\mathbf A)$, em que $\sigma_{\min}(\mathbf X)=\min_{\|\mathbf x\|=1}\|\mathbf X\mathbf x\|$. Para uma inclusão, tome vetores unitários $\mathbf u$, $\mathbf v$ com $(z\mathbf{I}-\mathbf{A})\mathbf{v}=\sigma\mathbf{u}$, $\sigma=\sigma_{\min}(z\mathbf I-\mathbf A)$, e mostre que $z$ é autovalor de $\mathbf{A}+\sigma\mathbf{u}\mathbf{v}^*$. Para a outra, aplique $(z\mathbf I-\mathbf A)\mathbf x=\mathbf E\mathbf x$ a um autovetor $\mathbf x$ de $\mathbf A+\mathbf E$. Usando as normas do resolvente impressas na :numref:`subsec_mdl-pseudospectra`, quão grande precisa ser uma perturbação para tornar $z=1$ um autovalor de uma versão perturbada de $\mathbf{M}$, e quão grande para $\boldsymbol\Lambda$?
    1. Suponha que $\|\mathbf{A}^k\|_2\le K_0$ para todo $k\ge0$. Mostre que, para $|z|>1$, a série $\sum_{k\ge0}\mathbf{A}^k/z^{k+1}$ converge para $(z\mathbf{I}-\mathbf{A})^{-1}$ e conclua que

       $$
       \sup_{k\ge0}\|\mathbf{A}^k\|_2\;\ge\;K(\mathbf{A})=\sup_{|z|>1}\,(|z|-1)\,\|(z\mathbf{I}-\mathbf{A})^{-1}\|_2 .
       $$

       A grandeza $K(\mathbf{A})$ é chamada de constante de Kreiss. Reformule a cota em termos de pseudoespectros: se $\Lambda_\varepsilon(\mathbf{A})$ contém um ponto à distância $\delta$ para fora do círculo unitário, quão grande precisa ser alguma potência de $\mathbf{A}$?
    1. Avalie $K(\mathbf{M})$ numericamente sobre uma grade de pontos $z$ com $|z|>1$ e compare-a com o maior valor de $\|\mathbf{M}^k\|_2$ impresso na :numref:`subsec_mdl-transient-growth`. Encontre $K(\boldsymbol\Lambda)$ à mão.
   :exlabel:`ex_mdl-eigendecomposition-pseudospectra-transient-growth`

<!--en:3196912e-->
1. [code] **Amortecimento no PageRank.** ● Sejam $\mathbf{P}$ uma matriz $n\times n$ estocástica por colunas e $\mathbf{G}=\alpha\mathbf{P}+(1-\alpha)\tfrac1n\mathbf{1}\mathbf{1}^\top$ com $0<\alpha<1$, a matriz amortecida da :numref:`subsec_mdl-pagerank`.
    1. Seja $\mathbf{P}\mathbf{x}=\lambda\mathbf{x}$. Mostre que $\mathbf{1}^\top\mathbf{x}=0$ sempre que $\lambda\neq1$, e que $\mathbf{G}\mathbf{x}=\alpha\lambda\mathbf{x}$ sempre que $\mathbf{1}^\top\mathbf{x}=0$.
    1. O autovalor $1$ de $\mathbf{P}$ pode ser repetido, como ocorre quando os links se dividem em bolsões desconexos. Você pode usar o fato de que toda matriz $\mathbf P$ estocástica por colunas possui um autovetor não negativo para o autovalor 1 (uma distribuição estacionária). Mostre que os vetores $\mathbf{x}$ desse autoespaço com $\mathbf{1}^\top\mathbf{x}=0$ formam um subespaço de dimensão uma unidade menor do que o autoespaço. Conclua que, para $\mathbf{P}$ diagonalizável, os autovalores de $\mathbf{G}$ são $1$ e $\alpha\lambda_2(\mathbf{P}),\ldots,\alpha\lambda_n(\mathbf{P})$, o que fornece a cota $|\lambda_2(\mathbf{G})|\le\alpha$ de :citet:`Haveliwala.Kamvar.2003`.
    1. Quatro páginas ligam-se em ciclo, $1\to2\to3\to4\to1$. Encontre os autovalores de sua matriz de links $\mathbf{P}$. Por que a iteração de potências sem amortecimento iniciada na página $1$ nunca converge?
    1. Com $\alpha=0.85$ e o ciclo do item (c), execute a iteração de potências em $\mathbf{G}$ a partir da página $1$ e conte as iterações até que a distância $\ell_1$ até a distribuição estacionária caia abaixo de $10^{-8}$. Compare com a previsão $0.85^k\le10^{-8}$ do item (b).
    1. Verifique numericamente no exemplo de três páginas da :numref:`subsec_mdl-pagerank` que os autovalores de $\mathbf G$ são $\alpha$ vezes os de $\mathbf P$, exceto pelo autovalor 1, e que a distribuição estacionária passa de $(0.3,0.4,0.3)$ para cerca de $(0.303,0.394,0.303)$. Por que o amortecimento a aproxima da distribuição uniforme?
   :exlabel:`ex_mdl-eigendecomposition-pagerank-damping`

<!--en:693ae722-->
1. [code] **Expoentes de Lyapunov de produtos aleatórios.** ●● Sejam $\mathbf{D}_1,\mathbf{D}_2,\ldots$ matrizes $n\times n$ independentes com elementos independentes $\mathcal{N}(0,1/n)$, um modelo linear das jacobianas de uma rede profunda sob inicialização fan-in, e seja $\mathbf{x}_0$ um vetor unitário. Pela :numref:`subsec_mdl-random-matrices`, cada fator tem raio espectral próximo de $1$ para $n$ grande. A :numref:`subsec_mdl-jacobian-products` resume o crescimento do produto por seu maior expoente de Lyapunov

   $$
   \mu=\lim_{T\to\infty}\frac1T\log\|\mathbf{D}_T\cdots\mathbf{D}_1\mathbf{x}_0\|,
   $$

   que existe com probabilidade um pelo teorema de Furstenberg e Kesten.
    1. Mostre que $\mathbb{E}\|\mathbf{D}\mathbf{x}\|^2=\|\mathbf{x}\|^2$ para todo $\mathbf{x}$ fixo, de modo que essa escala preserva normas ao quadrado em média.
    1. Sejam $\mathbf{u}_0=\mathbf{x}_0$ e $\mathbf{u}_t=\mathbf{x}_t/\|\mathbf{x}_t\|$ para os iterados $\mathbf{x}_t=\mathbf{D}_t\cdots\mathbf{D}_1\mathbf{x}_0$. Dados $\mathbf{D}_1,\ldots,\mathbf{D}_{t-1}$, qual é a distribuição de $n\|\mathbf{D}_t\mathbf{u}_{t-1}\|^2$? Use a resposta para escrever $\log\|\mathbf{D}_T\cdots\mathbf{D}_1\mathbf{x}_0\|$ como soma de parcelas independentes. Sabendo que $\mathbb{E}\log\chi^2_n=\psi(n/2)+\log2$, em que $\psi$ é a função digama, deduza a forma fechada de :citet:`Cohen.Newman.1984`

       $$
       \mu=\tfrac12\bigl(\psi(n/2)+\log2-\log n\bigr).
       $$

    1. Mostre que $\mu<0$ para todo $n$, apesar de valer o item (a). Avalie $\mu$ em forma fechada para $n=1$, usando $\psi(1/2)=-\gamma_{\textrm{E}}-2\log2$ com a constante de Euler $\gamma_{\textrm{E}}\approx0.5772$. Usando $\psi(x)=\log x-\tfrac1{2x}+O(x^{-2})$, mostre que $\mu\approx-1/(2n)$ para $n$ grande.
    1. Simule $T=10^4$ passos com renormalização para $n\in\{1,2,5,50\}$ e compare o expoente medido com o item (b) e com os logaritmos do raio espectral e do maior valor singular de fatores individuais. Por qual fator uma entrada típica encolhe em uma rede linear de largura $50$ e profundidade $100$ sob essa inicialização? O que essa comparação diz sobre as três grandezas da :numref:`subsec_mdl-jacobian-products`?
   :exlabel:`ex_mdl-eigendecomposition-lyapunov-random-products`

<!--en:fb71d175-->
[Discussões](https://d2l.discourse.group/t/36876)

<!--en:6a644630-->
Espectros na Prática<br>**discos de Gershgorin · iteração de potências e PageRank · crescimento transitório não normal · produtos de jacobianas · matrizes aleatórias**

<!--en:363792c5-->
::: {.slide title="Matrizes de Bilhões de Linhas e Autovalores Enganosos"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:02f75663-->
- **A escala proíbe fatorações $O(n^3)$:** na escala da web ou de LLMs, apenas produtos matriz–vetor $\mathbf{A}\mathbf{v}$ são viáveis.

<!--en:faea6a4b-->
- **Crescimento transitório em passos finitos:** mesmo quando todos os $|\lambda_i| < 1$, potências não normais $\|\mathbf{M}^k\|_2$ podem crescer dez vezes antes de decair.

<!--en:5518b10c-->
- **Jacobianas variáveis em BPTT:** a retropropagação recorrente multiplica $T$ matrizes diferentes $\mathbf{D}_1^\top\cdots\mathbf{D}_T^\top$, nas quais autovalores individuais não garantem nada.

<!--en:75657658-->
::: {.slide title="Discos de Gershgorin Limitam Autovalores pelos Elementos"}

<!--en:f76e120b-->
[Localizando Autovalores]{.kicker}

<!--en:debe8bad-->
- **Discos de soma por linha:** para cada linha $i$ de $\mathbf{A}$, defina o disco $\mathcal{D}_i$ com centro $a_{ii}$ e raio $r_i = \sum_{j \neq i} |a_{ij}|$.

<!--en:3b253ada-->
- **Demonstração em três linhas:** se $\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$ e $|v_i| = \max_j |v_j| > 0$, a linha $i$ fornece $(\lambda - a_{ii})v_i = \sum_{j \neq i} a_{ij}v_j$, logo:
  $$|\lambda - a_{ii}| \le \sum_{j \neq i} |a_{ij}|\,\frac{|v_j|}{|v_i|} \le r_i$$

<!--en:4068d52a-->
- **Componentes conexas e dominância diagonal:** uma união disjunta de $m$ discos confina $m$ autovalores; se $a_{ii} > r_i$ para todo $i$, $0 \notin \bigcup_i \mathcal{D}_i$, logo $\mathbf{A}$ é invertível (e definida positiva se simétrica).

<!--en:6b25c62d-->
::: {.slide title="Verificando os Discos de Gershgorin em uma Matriz 3×3"}

<!--en:f76e120b-2-->
[Localizando Autovalores]{.kicker}

<!--en:2d7278cd-->
Para $\mathbf{A} = \left(\begin{smallmatrix}4&1&0\\-1&4&0.5\\0.5&0&1\end{smallmatrix}\right)$, os dois discos sobrepostos em torno de $4$ confinam o par complexo $3.99 \pm 0.96i$, enquanto o disco isolado em torno de $1$ confina $1.03$:

<!--en:21d294f6-->
**Cota quase justa:** os autovalores complexos ficam à distância $0.96$ do centro $4$, quase tocando a circunferência de raio $1$ do primeiro disco.

<!--en:94379014-->
::: {.slide title="A Iteração de Potências Extrai o Autopar Dominante"}

<!--en:69eb0e75-->
[Calculando Autovalores em Escala]{.kicker}

<!--en:6d55e295-->
- **Multiplicação repetida e normalização:** quando $|\lambda_1| > |\lambda_2| \ge \cdots \ge |\lambda_n|$ e $\mathbf{v}_0 = \sum_i c_i\mathbf{v}_i$ tem $c_1 \neq 0$, colocar $\lambda_1^k$ em evidência fornece:
  $$\mathbf{A}^k\mathbf{v}_0 = \lambda_1^k\Bigl(c_1\mathbf{v}_1 + \sum_{i \ge 2} c_i\Bigl(\frac{\lambda_i}{\lambda_1}\Bigr)^k \mathbf{v}_i\Bigr)$$

<!--en:905f40ba-->
- **Taxa linear na direção ($|\lambda_2/\lambda_1|^k$):** normalizar $\mathbf{v}_{k+1} = \mathbf{A}\mathbf{v}_k / \|\mathbf{A}\mathbf{v}_k\|$ alinha $\mathbf{v}_k$ a $\mathbf{v}_1$ à taxa geométrica $|\lambda_2/\lambda_1|$ ($1/3$ por passo em $\mathbf{S} = \left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$).

<!--en:9d267347-->
- **Taxa quadrática de Rayleigh ($|\lambda_2/\lambda_1|^{2k}$):** para $\mathbf{A}$ simétrica, autovetores ortogonais fazem um erro angular $\delta$ deslocar $R(\mathbf{v}_k)$ por apenas $O(\delta^2)$ ($1/9$ por passo em $\mathbf{S}$).

<!--en:d9168e09-->
::: {.slide title="Iteração de Potências em Código e Quando Ela Falha"}

<!--en:9a5869a5-->
[Iteração de Potências]{.kicker}

<!--en:0617b8d9-->
Em uma matriz positiva $5 \times 5$, 200 passos de iteração de potências recuperam $|\lambda_1|$ com 10 casas decimais, ao passo que matrizes com par dominante complexo conjugado jamais estabilizam a direção:

<!--en:2c28ae53-->
**Matrizes positivas vs. gaussianas:** em $10{,}000$ sorteios aleatórios $5 \times 5$, matrizes positivas uniformes têm um autovalor real estritamente dominante em $100\%$ das vezes (razão $0.14$–$0.37$), enquanto matrizes gaussianas padrão têm um par dominante complexo em $\sim 40\%$ das vezes, fazendo a razão de normas oscilar para sempre.

<!--en:27aac536-->
::: {.slide title="PageRank e o Teorema de Perron–Frobenius"}

<!--en:4c92166b-->
[Autovetores em Escala da Web]{.kicker}

<!--en:e579a3e5-->
- **Perron–Frobenius:** toda matriz estritamente positiva possui um único autovalor real estritamente dominante $\lambda_1 = \rho(\mathbf{A})$ com autovetor positivo.

<!--en:00a3ec43-->
- **Matriz do Google amortecida ($\alpha = 0.85$):** misturar $\mathbf{P}$ estocástica por colunas com teletransporte uniforme $\mathbf{G} = \alpha\mathbf{P} + (1-\alpha)\tfrac{1}{n}\mathbf{1}\mathbf{1}^\top$ elimina becos sem saída e ciclos, limitando $|\lambda_2(\mathbf{G})| \le 0.85$.

<!--en:a0b7fd87-->
- **Varredura esparsa:** avalia $\mathbf{G}\mathbf{p} = \alpha\mathbf{P}\mathbf{p} + \tfrac{1-\alpha}{n}\mathbf{1}$ em $O(\text{edges})$.

<!--en:a9f1a7cf-->
::: {.slide title="O Raio Espectral Governa Apenas o Limite Assintótico"}

<!--en:9248b6ab-->
[Iteração e Estabilidade]{.kicker}

<!--en:4888cdff-->
- **Fórmula de Gelfand:** $\rho(\mathbf{A}) = \max_i |\lambda_i| = \lim_{k\to\infty} \|\mathbf{A}^k\|^{1/k}$ define apenas a taxa assintótica quando $k \to \infty$.

<!--en:235ccd88-->
- **Por que $\rho \le 1$ falha para $k$ finito:** o cisalhamento $\mathbf{T}$ tem $\rho = 1$, mas $\|\mathbf{T}^k\|_2 \sim k \to \infty$, e $\mathbf{J}_2(0.99)$ tem $\rho = 0.99 < 1$, mas sobe até $37$ em $k = 100$.

<!--en:614a4031-->
::: {.slide title="Matrizes Normais vs. Amplificação Não Normal"}

<!--en:77049e3b-->
[Transformações Normais vs. Não Normais]{.kicker}

<!--en:1f9bb4bd-->
- **Normal ($\mathbf{A}^\top\mathbf{A} = \mathbf{A}\mathbf{A}^\top$):** uma autobase unitária $\mathbf{A} = \mathbf{U}\boldsymbol{\Lambda}\mathbf{U}^*$ garante $\|\mathbf{A}^k\|_2 = \rho(\mathbf{A})^k$ em todo passo $k$.

<!--en:9f12ec49-->
- **Cota não normal:** quando os autovetores não são ortogonais, $\|\mathbf{A}^k\|_2 \le \kappa_2(\mathbf{V})\rho(\mathbf{A})^k$.

<!--en:35e37ed0-->
- **Desfazendo o cancelamento:** autovetores quase paralelos ($\kappa_2(\mathbf{V}) \gg 1$) fazem componentes enormes que se cancelavam em $k = 0$ se desacoplarem para $k$ finito.

<!--en:6118cb1f-->
::: {.slide title="Crescimento Transitório por Autovetores Quase Paralelos"}

<!--en:dbba610a-->
[Dinâmica Não Normal]{.kicker}

<!--en:ee57fef8-->
- **Autovalores distintos dentro do disco unitário:** $\mathbf{M} = \left(\begin{smallmatrix}0.9&4\\0&0.8\end{smallmatrix}\right)$ tem $\lambda_1 = 0.9$ e $\lambda_2 = 0.8$, com autovetores $\mathbf{v}_1 = (1, 0)$ e $\mathbf{v}_2 = (-40, 1)$ separados por apenas $1.4^\circ$.

<!--en:8e39f269-->
- **Desfazendo o cancelamento:** escrever $\mathbf{e}_2 = (0, 1) = 40\mathbf{v}_1 + \mathbf{v}_2$ fornece:
  $$\mathbf{M}^k\mathbf{e}_2 = \begin{bmatrix}40(0.9^k - 0.8^k) \\ 0.8^k\end{bmatrix}$$

<!--en:47f4a7ef-->
- **Pico dez vezes maior em $k = 6$:** como $0.8^k$ decai mais depressa que $0.9^k$, a diferença atinge pico $\|\mathbf{M}^6\|_2 \approx 10.8$ antes de decair.

<!--en:8a6d6298-->
::: {.slide title="Comparando M Não Normal com Λ Normal em Código"}

<!--en:dbba610a-2-->
[Dinâmica Não Normal]{.kicker}

<!--en:5172015d-->
Mesmo que $\mathbf{M} = \left(\begin{smallmatrix}0.9&4\\0&0.8\end{smallmatrix}\right)$ e $\boldsymbol{\Lambda} = \operatorname{diag}(0.9, 0.8)$ compartilhem exatamente os mesmos autovalores, $\boldsymbol{\Lambda}^k$ contrai monotonicamente desde o passo 1, enquanto $\mathbf{M}^k$ amplifica dez vezes:

<!--en:5b4b919d-->
::: {.slide title="Pseudoespectros e Sensibilidade dos Autovalores"}

<!--en:f3abd0d1-->
[Diagnósticos de Não Normalidade]{.kicker}

<!--en:39d21b5e-->
- **$\varepsilon$-pseudoespectro $\Lambda_\varepsilon(\mathbf{A})$:** o conjunto de todos os $z \in \mathbb{C}$ que são autovalores de $\mathbf{A} + \mathbf{E}$ para alguma perturbação $\|\mathbf{E}\|_2 \le \varepsilon$, equivalentemente onde a norma do resolvente satisfaz:
  $$\|(z\mathbf{I} - \mathbf{A})^{-1}\|_2 \ge \frac{1}{\varepsilon}$$

<!--en:cb394462-->
- **Discos normais vs. protuberância não normal:** em $z = 1$, $\|(\mathbf{I} - \boldsymbol{\Lambda})^{-1}\|_2 = 1/(1 - 0.9) = 10$, ao passo que $\|(\mathbf{I} - \mathbf{M})^{-1}\|_2 = 200.3$: uma perturbação minúscula de tamanho $\varepsilon \approx 0.005$ já empurra um autovalor de $\mathbf{M}$ até o círculo unitário.

<!--en:0c305e28-->
::: {.slide title="Produtos de Jacobianas Variáveis em Redes Recorrentes"}

<!--en:6e8ced2d-->
[Retropropagação no Tempo]{.kicker}

<!--en:c6bc1682-->
- **Jacobianas variáveis em BPTT:** a retropropagação multiplica $T$ matrizes distintas por passo $\nabla_{\mathbf{h}_0}\mathcal{L} = \mathbf{D}_1^\top\mathbf{D}_2^\top\cdots\mathbf{D}_T^\top\nabla_{\mathbf{h}_T}\mathcal{L}$.

<!--en:51a52ce8-->
- **Raio espectral zero ainda pode explodir:** as matrizes nilpotentes $\mathbf{D}_1 = \left(\begin{smallmatrix}0&2\\0&0\end{smallmatrix}\right)$ e $\mathbf{D}_2 = \left(\begin{smallmatrix}0&0\\2&0\end{smallmatrix}\right)$ têm ambas $\rho = 0$, mas $\mathbf{D}_2\mathbf{D}_1 = \operatorname{diag}(0, 4)$ tem $\rho = 4$ e explode como $4^{T/2}$.

<!--en:2a03068a-->
::: {.slide title="Três Grandezas para Transformações Lineares Iteradas"}

<!--en:b054dd38-->
[Hierarquia de Estabilidade]{.kicker}

<!--en:0dd4b945-->
- **Raio espectral $\rho(\mathbf{A})$:** taxa assintótica de crescimento quando $k \to \infty$ das potências de *uma única* matriz fixa.

<!--en:f330e47e-->
- **Norma espectral $\|\mathbf{A}\|_2 = \sigma_1$:** estiramento de pior caso em 1 passo; limita produtos finitos $\|\mathbf{D}_T\cdots\mathbf{D}_1\|_2 \le \prod_t \|\mathbf{D}_t\|_2$.

<!--en:362b268a-->
- **Maior expoente de Lyapunov $\mu$:** taxa exponencial de longo prazo $\lim_{T\to\infty}\frac{1}{T}\log\|\mathbf{D}_T\cdots\mathbf{D}_1\mathbf{x}_0\|$ para matrizes variáveis.

<!--en:5fd65042-->
::: {.slide title="Matrizes Aleatórias de Pesos na Inicialização"}

<!--en:35911c1c-->
[Teoria de Matrizes Aleatórias]{.kicker}

<!--en:40ce8d1d-->
- **Lei circular vs. estiramento $2\times$:** uma matriz gaussiana $n \times n$ tem $\rho(\mathbf{A}) \approx \sqrt{n}$, mas estiramento máximo $\|\mathbf{A}\|_2 \approx 2\sqrt{n}$.

<!--en:bcc5f510-->
- **Paradoxo do produto profundo ($\mu < 0$):** a escala por fan-in $\mathcal{N}(0, 1/n)$ preserva $\mathbb{E}\|\mathbf{D}\mathbf{x}\|^2 = \|\mathbf{x}\|^2$, mas a concavidade de $\log$ faz produtos profundos encolherem à taxa $\mu \approx -1/(2n)$.

<!--en:7f1e7b86-->
::: {.slide title="Por Que o Aprendizado Profundo Precisa de Valores Singulares"}

<!--en:fc9c4e1c-->
[Ponte para a SVD]{.kicker}

<!--en:5718d64b-->
- **Quatro lacunas que autovalores não preenchem:** camadas retangulares ($m \neq n$), cisalhamentos defeituosos, crescimento transitório não normal e a folga de estiramento $2\times$ em pesos gaussianos aleatórios.

<!--en:1a3806a6-->
- **O remédio da SVD (§{sec_mdl-svd-low-rank}):** bases ortonormais separadas de entrada ($\mathbf{V}$) e de saída ($\mathbf{U}$) decompõem *toda* matriz em estiramentos não negativos $\sigma_1 \ge \sigma_2 \ge \cdots \ge 0$.

<!--en:c1b2f971-->
::: {.slide title="Teste de Conceitos: Discos, Iteração de Potências e Estabilidade"}

<!--en:26a317d8-->
[Teste de Conceitos]{.kicker}

<!--en:548ea2c8-->
1. **Invertibilidade via Gershgorin:** use os discos de Gershgorin para explicar em um relance por que $\mathbf{A} = \left(\begin{smallmatrix}5&-1&1\\2&6&-1\\0&1&4\end{smallmatrix}\right)$ é garantidamente invertível sem calcular seu determinante.

<!--en:492f2992-->
2. **Taxa da iteração de potências:** para $\mathbf{S}$ simétrica com autovalores $\lambda_1 = 3$ e $\lambda_2 = 1$, por qual fator o erro do quociente de Rayleigh $3 - R(\mathbf{v}_k)$ diminui a cada passo da iteração de potências?

<!--en:a6dbd879-->
3. **Raio espectral vs. norma:** ter $\rho(\mathbf{A}) \le 1$ garante que $\|\mathbf{A}^k\|_2$ permaneça limitada para todo $k \ge 1$? Dê um contraexemplo $2 \times 2$.

<!--en:32f0878e-->
**Respostas:**
**1.** Os três discos por linha têm centros $5, 6, 4$ e raios $2, 3, 1$; como $a_{ii} > r_i$ em cada linha, todos os discos ficam estritamente em $\operatorname{Re}(z) \ge 3 > 0$, logo $0$ não pode ser autovalor e $\mathbf{A}$ é invertível.
**2.** O erro direcional encolhe por $|\lambda_2/\lambda_1| = 1/3$ por passo, enquanto o erro do quociente de Rayleigh encolhe à taxa quadrática $(1/3)^2 = 1/9$ por passo.
**3.** Não: o cisalhamento defeituoso $\mathbf{T} = \left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$ tem $\rho(\mathbf{T}) = 1$, mas $\mathbf{T}^k = \left(\begin{smallmatrix}1&k\\0&1\end{smallmatrix}\right)$ satisfaz $\|\mathbf{T}^k\|_2 \sim k \to \infty$.

<!--en:00ace665-->
::: {.slide title="Resumo: Espectros na Prática"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:e125323f-->
- **Localizando e extraindo autovalores:** discos de Gershgorin limitam espectros em $O(n^2)$, a iteração de potências converge como $|\lambda_2/\lambda_1|^k$ e o amortecimento do PageRank limita $|\lambda_2(\mathbf{G})| \le 0.85$.

<!--en:abed2638-->
- **Estabilidade além dos autovalores:** matrizes não normais crescem até $\kappa_2(\mathbf{V})\rho(\mathbf{A})^k$, jacobianas variáveis em BPTT exigem normas espectrais e portas, e matrizes gaussianas esticam por $2\sqrt{n}$.
