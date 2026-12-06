<!--en:57266ae0-->
# Decomposições em Autovalores

<!--en:f32cc06a-->
Na :numref:`sec_mdl-linear-maps`, perguntamos o que uma matriz faz ao espaço quando é aplicada uma única vez. Muitos cálculos em aprendizado de máquina, porém, aplicam a mesma matriz repetidas vezes. Uma rede linear profunda com camadas idênticas calcula $\mathbf A^{50}\mathbf x$ após 50 camadas, e a descida de gradiente em uma função objetivo quadrática multiplica seu erro pela mesma matriz fixa a cada passo. Em cada caso, queremos saber se o sinal cresce, desaparece ou se estabiliza, e com que rapidez isso acontece. Multiplicar as potências da matriz nos dá os números, mas não os explica.

<!--en:0639cfe4-->
Um passeio aleatório entre duas páginas da web é a menor versão dessa pergunta. Suponha que uma navegadora na página 1 permaneça na página 1 ou clique para a página 2 com probabilidade $1/2$ cada; a partir da página 2, ela permanece com probabilidade $3/4$ e retorna à página 1 com probabilidade $1/4$. Seja $\mathbf p_k$ o vetor com as probabilidades de estar em cada página após $k$ cliques. Cada clique multiplica esse vetor por uma matriz fixa,

<!--en:2c3b1c80-->
cujas colunas registram as probabilidades de clique a partir de cada página e, portanto, somam um. Começando na página 1 com $\mathbf p_0=(1,0)$, as primeiras distribuições são $(0.5,0.5)$, $(0.375,0.625)$, $(0.344,0.656)$ e $(0.336,0.664)$. As variações diminuem a cada clique, como se o passeio estivesse convergindo para uma distribuição fixa. Onde estará a navegadora após 50 cliques, e quão rápido a distribuição converge? O PageRank faz exatamente essa pergunta para toda a web.

<!--en:7d044185-->
O segredo é reescrever o vetor inicial nas coordenadas de algumas direções especiais, os autovetores, ao longo das quais a matriz atua simplesmente como multiplicação por um número. Nessas coordenadas, cada componente evolui por conta própria como uma potência escalar $\lambda^k$.

<!--en:b70522ee-->
Na :numref:`sec_linear-algebra`, já encontramos os autovetores como as direções que uma matriz apenas estica: a matriz simétrica $\mathbf S=\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$ estica $(1,1)$ por 3 e $(1,-1)$ por 1, e para qualquer matriz simétrica tínhamos $\mathbf A^k\mathbf x=\sum_i c_i\lambda_i^k\mathbf v_i$. Aqui abandonamos a exigência de simetria. Aprendemos como encontrar os autovalores de uma matriz quadrada arbitrária, vemos quando existe um conjunto completo de autovetores e o que o substitui quando não existe, e em seguida demonstramos por que a simetria garante muito mais.

<!--en:7eca0eaa-->
Três resultados têm maior peso: a expansão em autovetores :eqref:`eq_mdl-eig-power-expansion` de $\mathbf A^k\mathbf x$, o teorema espectral e a forma quadrática escrita como soma ponderada de quadrados na :eqref:`eq_mdl-quadform`. Quem estiver com pressa pode saltar da :numref:`subsec_mdl-diagonalization` diretamente para a :numref:`subsec_mdl-spectral-theorem`. Deixamos duas questões práticas para a :numref:`sec_mdl-spectra-in-practice`: como localizar e calcular autovalores quando uma matriz é grande, e as situações em que os autovalores podem nos enganar. Ao longo desta seção calculamos com o NumPy, cuja função `eig` retorna autovalores complexos sempre que uma matriz real os possui.

<!--en:9e830aa9-->
## Autovalores e Diagonalização

<!--en:bbd9d45a-->
### Autovetores e Autovalores

<!--en:3fb5db39-->
Certos vetores de entrada são apenas reescalonados por $\mathbf P$, como se a matriz fosse um único número. Aplicar $\mathbf P$ a $(1,2)$ produz $\mathbf P(1,2)=(\tfrac12+\tfrac12,\ \tfrac12+\tfrac32)=(1,2)$, deixando-o completamente inalterado, enquanto aplicar $\mathbf P$ a $(1,-1)$ produz $(\tfrac12-\tfrac14,\ \tfrac12-\tfrac34)=\tfrac14(1,-1)$. Ao longo da primeira direção, $\mathbf P$ multiplica por $1$; ao longo da segunda, multiplica por $1/4$.

<!--en:7547fdec-->
Em geral, um vetor não nulo $\mathbf v$ é chamado de *autovetor* de uma matriz quadrada $\mathbf A$, com *autovalor* correspondente $\lambda$, se

<!--en:8f490631-->
Em termos geométricos, $\mathbf A$ apenas estica um autovetor pelo fator $\lambda$, invertendo seu sentido quando $\lambda<0$. Para a matriz da navegadora $\mathbf P$, os autopares $(\lambda,\mathbf v)$ são $(1,(1,2))$ e $(\tfrac14,(1,-1))$. Excluímos o vetor nulo da definição de autovetor porque ele satisfaz trivialmente a :eqref:`eq_mdl-eigpair` para todo $\lambda$. Contudo, todas as soluções de $\mathbf A\mathbf v=\lambda\mathbf v$ para um $\lambda$ fixo, juntamente com $\mathbf 0$, formam um subespaço linear chamado de *autoespaço* de $\lambda$.

<!--en:1ad31c5d-->
O autovalor $\lambda=0$, por outro lado, é perfeitamente válido. Ele significa que $\mathbf A\mathbf v=\mathbf 0$ para algum $\mathbf v$ não nulo, de modo que uma matriz quadrada é singular se e somente se $0$ é um de seus autovalores. Note também que uma matriz real não precisa ter autovetores reais: uma rotação de $90^\circ$ gira toda direção não nula do plano. Seus autovalores revelam-se complexos, caso que estudaremos na :numref:`subsec_mdl-complex-rotation`.

<!--en:21f79e0e-->
É tentador confundir autovetores com os eixos da elipse produzida quando uma matriz $2\times2$ invertível atua sobre o círculo unitário. A :numref:`fig_mdl-la-eig-ellipse` mostra por que os dois conceitos são distintos. Para a matriz simétrica $\mathbf S$, os autovetores de fato estão sobre os eixos da elipse. Para a matriz triangular superior $\left(\begin{smallmatrix}1&1\\0&2\end{smallmatrix}\right)$, contudo, isso não acontece: seus autovetores são $(1,0)$ com $\lambda=1$ e $(1,1)$ com $\lambda=2$, enquanto os eixos da elipse apontam para $58^\circ$ e $-32^\circ$ (a :numref:`sec_mdl-svd-low-rank` mostra como calculá-los). Os eixos da elipse marcam as direções de maior e menor estiramento, ao passo que os autovetores marcam as direções que não sofrem rotação alguma. Para matrizes simétricas, esses dois conjuntos de direções sempre coincidem, como demonstra o teorema espectral da :numref:`subsec_mdl-spectral-theorem`; para matrizes gerais, não precisam coincidir.

<!--en:a18eae54-->
![O círculo unitário (tracejado) e sua imagem (azul). À esquerda: para a matriz simétrica $\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$, os autovetores unitários (verde) estão sobre os eixos da elipse, e suas imagens (vermelho) são escalonadas por 3 e 1 (para $\lambda=1$ as duas setas coincidem). À direita: para a matriz triangular superior $\left(\begin{smallmatrix}1&1\\0&2\end{smallmatrix}\right)$, os autovetores $(1,0)$ e $(1,1)$ não se alinham aos eixos da elipse (cinza).](../img/mdl-la-eig-ellipse.svg)

<!--en:be5929af-->
### O Polinômio Característico

<!--en:a3f12851-->
Identificamos os autovetores de $\mathbf P$ por inspeção, o que não nos leva longe em matrizes maiores. Para encontrar sistematicamente os autovalores de qualquer matriz quadrada, passe $\lambda\mathbf v$ para o lado esquerdo da :eqref:`eq_mdl-eigpair` e coloque $\mathbf v$ em evidência:

<!--en:187a344a-->
Existe uma solução não nula $\mathbf v$ se e somente se $\mathbf A-\lambda\mathbf I$ tem espaço nulo não trivial — isto é, se e somente se é singular, de modo que $\det(\mathbf A-\lambda\mathbf I)=0$. Expandir esse determinante produz um polinômio de grau $n$ em $\lambda$, chamado de *polinômio característico* $p(\lambda)=\det(\mathbf A-\lambda\mathbf I)$. Suas raízes são precisamente os autovalores de $\mathbf A$. Uma vez conhecida uma raiz $\lambda$, resolver o sistema linear homogêneo da :eqref:`eq_mdl-eigvalue_der` fornece seu autoespaço.

<!--en:7ae7175b-->
Apliquemos essa receita à matriz da navegadora:

<!--en:4c5c9a7c-->
As raízes são $1$ e $1/4$, coincidindo com os dois fatores de escala que notamos antes. Como $\mathbf P-\lambda\mathbf I$ é singular em cada raiz, uma única linha basta para encontrar o autovetor. Para $\lambda=1$, a primeira linha de $\mathbf P-\mathbf I$ fornece $-\tfrac12v_1+\tfrac14v_2=0$, logo $v_2=2v_1$ e podemos escolher $\mathbf v=(1,2)$. Para $\lambda=\tfrac14$, a primeira linha de $\mathbf P-\tfrac14\mathbf I$ fornece $\tfrac14v_1+\tfrac14v_2=0$, resultando em $\mathbf v=(1,-1)$. Tenha em mente que todo autovetor é determinado apenas a menos de um fator escalar não nulo: se $\mathbf v$ é um autovetor, também o é $c\mathbf v$ para qualquer $c\neq0$, já que ambos os lados da :eqref:`eq_mdl-eigpair` são multiplicados por $c$.

<!--en:73bc5548-->
Na prática, deixamos essa álgebra para uma biblioteca numérica. A função `eig` do NumPy retorna os autovalores juntamente com uma matriz cujas colunas são os autovetores correspondentes; a última linha abaixo verifica a :eqref:`eq_mdl-eigpair` para todos os pares de uma só vez.

<!--en:df74775f-->
A ordem, a escala e o sinal ficam a critério da biblioteca: aqui `eig` retorna os autovalores como $1/4$ e $1$, e as colunas são vetores de comprimento unitário paralelos a $(1,-1)$ e $(1,2)$.

<!--en:af6b5808-->
As bibliotecas numéricas não formam nem resolvem de fato o polinômio característico. Para $n\ge5$, não há fórmula fechada geral por radicais para raízes de polinômios e, mesmo para $n$ moderado, as raízes são notoriamente sensíveis a pequenos erros de arredondamento nos coeficientes do polinômio. Em vez disso, `eig` aplica uma sequência de mudanças de base ortogonais que conduzem gradualmente a matriz à forma triangular sem alterar seus autovalores. Uma matriz triangular exibe seus autovalores diretamente na diagonal: subtrair $\lambda\mathbf I$ a mantém triangular, e o determinante de uma matriz triangular é simplesmente o produto de seus elementos diagonais (:numref:`subsec_mdl-determinant-general`). Para matrizes grandes demais até mesmo para serem fatoradas, a iteração de potências (:numref:`subsec_mdl-power-iteration`) extrai os autovalores dominantes usando apenas produtos matriz–vetor.

<!--en:29539ed5-->
### Diagonalização

<!--en:194a2070-->
Agora podemos responder à nossa pergunta inicial sobre $\mathbf P^{50}\mathbf p_0$. Reúna os dois autovetores de $\mathbf P$ como colunas de uma matriz $\mathbf V$ e coloque seus autovalores na diagonal de $\boldsymbol\Lambda$:

<!--en:5af99181-->
Escritas lado a lado como colunas, as duas equações de autovetores $\mathbf P\mathbf v_i=\lambda_i\mathbf v_i$ assumem a forma compacta $\mathbf P\mathbf V=\mathbf V\boldsymbol\Lambda$. Como $\det\mathbf V=-1-2=-3\neq0$, a matriz $\mathbf V$ é invertível, com $\mathbf V^{-1}=\tfrac13\left(\begin{smallmatrix}1&1\\2&-1\end{smallmatrix}\right)$. Multiplicando à direita por $\mathbf V^{-1}$, obtemos

<!--en:c013e877-->
Leia essa fatoração da direita para a esquerda em três etapas: mude para as coordenadas dos autovetores ($\mathbf V^{-1}$), reescale cada coordenada independentemente por seu autovalor ($\boldsymbol\Lambda$) e retorne às coordenadas originais ($\mathbf V$). Uma matriz quadrada $\mathbf A$ que pode ser escrita como $\mathbf A=\mathbf V\boldsymbol\Lambda\mathbf V^{-1}$, com $\mathbf V$ invertível e $\boldsymbol\Lambda$ diagonal, é chamada de *diagonalizável*, e a própria fatoração é sua *decomposição em autovalores* (eigendecomposition). Tal fatoração existe se e somente se $\mathbf A$ possui $n$ autovetores linearmente independentes para preencher as colunas de $\mathbf V$.

<!--en:9c027785-->
Calcular potências de uma matriz diagonalizável torna-se agora imediato. Em um produto de $k$ cópias de $\mathbf V\boldsymbol\Lambda\mathbf V^{-1}$, cada par adjacente $\mathbf V^{-1}\mathbf V$ se cancela:

<!--en:f1a41cf9-->
As potências de uma matriz diagonalizável reduzem-se, portanto, a potências de escalares. Aplicando $\mathbf A^k$ a um vetor $\mathbf x$ e escrevendo $\mathbf c=\mathbf V^{-1}\mathbf x$ para as coordenadas de $\mathbf x$ na autobase (de modo que $\mathbf x=\sum_i c_i\mathbf v_i$), obtemos

<!--en:062341cf-->
Cada autocoordenada evolui independentemente segundo a progressão geométrica $c_i\lambda_i^k$. Para a navegadora que começa na página 1, $\mathbf c=\mathbf V^{-1}\mathbf p_0=\tfrac13(1,2)=(\tfrac13,\tfrac23)$, o que fornece em forma fechada a distribuição após qualquer número de cliques $k$:

<!--en:15192317-->
Isso resolve por completo a pergunta inicial. Conforme $k$ cresce, o segundo termo desaparece e a distribuição aproxima-se de $\boldsymbol\pi=(1/3,2/3)$: no longo prazo, a navegadora passa o dobro do tempo na página 2 em relação à página 1. O erro restante vale $\tfrac23\,4^{-k}$ em cada elemento e aponta sempre ao longo do autovetor $(1,-1)$. Cada clique divide esse erro por $4$, de modo que após 10 cliques ele já caiu para $6\times10^{-7}$ e, após 50 cliques, está abaixo de $10^{-30}$. Como verificação rápida, fazer $k=3$ fornece $(\tfrac13+\tfrac1{96},\ \tfrac23-\tfrac1{96})=(0.34375,0.65625)$, coincidindo com a terceira iterada calculada no início. A :numref:`fig_mdl-la-markov-iterates` ilustra a geometria: como os elementos de todo $\mathbf p_k$ somam um, as iteradas deslizam sobre a reta $x+y=1$ em direção ao ponto em que o autovetor de $\lambda=1$ a intercepta.

<!--en:2bf48901-->
![As distribuições $\mathbf p_k$ da navegadora deslizam ao longo de $x+y=1$ em direção a $\boldsymbol\pi=(1/3,2/3)$, onde o autovetor $(1,2)$ de $\lambda=1$ encontra a reta. O erro aponta ao longo do autovetor $(1,-1)$ de $\lambda=1/4$ e cai por um fator de 4 a cada clique.](../img/mdl-la-markov-iterates.svg)

<!--en:85118567-->
Verifiquemos que cinquenta multiplicações matriciais e a expansão em autovetores de dois termos produzem o mesmo $\mathbf p_{50}$, além de conferir a razão entre erros consecutivos.

<!--en:2c5b619d-->
Os dois cálculos concordam, e toda razão entre erros consecutivos vale $0.25$. O autovalor $1$ governa a parte de $\mathbf p_0$ que sobrevive, enquanto o autovalor $1/4$ governa a parte que se extingue.

<!--en:27981af0-->
A mesma receita vale para outras funções de uma matriz diagonalizável. Quando nenhum autovalor é zero, $\mathbf A^{-1}=\mathbf V\boldsymbol\Lambda^{-1}\mathbf V^{-1}$: basta inverter cada autovalor na diagonal. Analogamente, a exponencial matricial $e^{\mathbf A t}=\mathbf V e^{\boldsymbol\Lambda t}\mathbf V^{-1}$, que resolve a equação diferencial linear $\dot{\mathbf x}=\mathbf A\mathbf x$, é construída exponenciando cada autovalor; a :numref:`sec_mdl-odes-solvers` desenvolve isso em detalhe.

<!--en:c69ce60d-->
**Similaridade.** A decomposição em autovalores nos diz que $\mathbf P$ e $\boldsymbol\Lambda$ representam exatamente a mesma transformação linear escrita em duas bases diferentes. Em geral, duas matrizes relacionadas por $\mathbf A'=\mathbf B\mathbf A\mathbf B^{-1}$ para alguma matriz invertível $\mathbf B$ são chamadas de *similares* (ou *semelhantes*). A próxima proposição confirma que mudar de base não altera os autovalores de uma matriz. Ela se apoia na multiplicatividade do determinante vista na :numref:`sec_mdl-linear-maps`,

<!--en:cb744fdd-->
que em particular fornece $\det(\mathbf B^{-1})=1/\det\mathbf B$ a partir de $\mathbf B\mathbf B^{-1}=\mathbf I$.

<!--en:1b5c7c3c-->
**Proposição (matrizes similares compartilham o polinômio característico).** *Para toda matriz quadrada $\mathbf A$ e toda matriz invertível $\mathbf B$,*

<!--en:8d49e44c-->
**Demonstração.** Reescreva $\lambda\mathbf I=\mathbf B(\lambda\mathbf I)\mathbf B^{-1}$ e coloque $\mathbf B$ e $\mathbf B^{-1}$ em evidência: $\det(\mathbf B\mathbf A\mathbf B^{-1}-\lambda\mathbf I)
=\det\bigl(\mathbf B(\mathbf A-\lambda\mathbf I)\mathbf B^{-1}\bigr)
=\det\mathbf B\,\det(\mathbf A-\lambda\mathbf I)\,\det\mathbf B^{-1}
=\det(\mathbf A-\lambda\mathbf I)$. $\blacksquare$

<!--en:e4ad40da-->
Matrizes similares têm, portanto, os mesmos autovalores com as mesmas multiplicidades como raízes, e qualquer grandeza determinada pelo polinômio característico é um *invariante de similaridade*. Os dois invariantes mais úteis são o determinante e o traço. Para qualquer matriz diagonalizável,

<!--en:a2aa7212-->
Assim, o determinante é o produto dos autovalores: qualquer distorção de volume que $\mathbf V$ introduza é desfeita por $\mathbf V^{-1}$, restando apenas o reescalonamento dos eixos dado por $\boldsymbol\Lambda$. Para o traço, usamos sua propriedade cíclica (:numref:`subsec_mdl-einsum`),

<!--en:fd940d24-->
que vale para quaisquer $\mathbf X$ e $\mathbf Y$ cujos produtos sejam quadrados. Tomando $\mathbf X=\mathbf V$ e $\mathbf Y=\boldsymbol\Lambda\mathbf V^{-1}$, obtemos

<!--en:743470f9-->
Assim, o traço é a soma dos autovalores. Na matriz da navegadora podemos verificar ambas as identidades de imediato: $\operatorname{tr}\mathbf P=\tfrac12+\tfrac34=\tfrac54=1+\tfrac14$ e $\det\mathbf P=\tfrac38-\tfrac18=\tfrac14=1\cdot\tfrac14$. Para qualquer matriz $2\times2$, esses dois números determinam diretamente ambos os autovalores como as raízes de $\lambda^2-(\operatorname{tr})\lambda+\det$.

<!--en:7ffdcb0d-->
De fato, ambas as identidades valem para *toda* matriz quadrada, diagonalizável ou não, desde que contemos os autovalores sobre $\mathbb C$ com suas multiplicidades como raízes. Pelo *teorema fundamental da álgebra* (que admitimos sem demonstração), todo polinômio de grau $n$ fatora-se completamente sobre $\mathbb C$:

<!--en:d37bb527-->
Fazer $\lambda=0$ fornece imediatamente $\det\mathbf A=\prod_i\lambda_i$. Para o traço, compare os coeficientes de $\lambda^{n-1}$ em ambos os lados. No lado direito, o coeficiente é $(-1)^{n-1}\sum_i\lambda_i$. No lado esquerdo, apenas o produto dos elementos diagonais de $\mathbf A-\lambda\mathbf I$ atinge grau $n-1$, fornecendo $(-1)^{n-1}\sum_i a_{ii}$. Logo, $\operatorname{tr}\mathbf A=\sum_i\lambda_i$. Como eventuais autovalores não reais de uma matriz real ocorrem em pares complexos conjugados, tanto a soma quanto o produto permanecem reais.

<!--en:a27d3c47-->
Por fim, o posto de uma matriz diagonalizável é igual ao número de seus autovalores não nulos, contados com multiplicidade: multiplicar pelas matrizes invertíveis $\mathbf V$ e $\mathbf V^{-1}$ preserva dimensões, de modo que $\operatorname{rank}\mathbf A=\operatorname{rank}\boldsymbol\Lambda$. O Exercício :exref:`ex_mdl-eigendecomposition-rank-zero-eigenvalues` examina o que acontece quando uma matriz não é diagonalizável.

<!--en:446c9fb2-->
### Multiplicidade Algébrica e Geométrica

<!--en:6bea9831-->
A matriz da navegadora tinha dois autovalores distintos e produziu dois autovetores linearmente independentes. Isso não foi coincidência: autovalores distintos sempre produzem autovetores independentes.

<!--en:eee4e989-->
**Proposição (autovalores distintos geram autovetores independentes).** *Autovetores associados a autovalores distintos são linearmente independentes. Em particular, toda matriz $n\times n$ com $n$ autovalores distintos é diagonalizável.*

<!--en:9d7aed42-->
**Demonstração.** Suponha, por absurdo, que alguns autovetores $\mathbf{v}_1,\ldots,\mathbf{v}_m$ associados a autovalores distintos $\lambda_1,\ldots,\lambda_m$ sejam linearmente dependentes. Entre todas as relações de dependência não triviais, escolha uma com o menor número de coeficientes não nulos, $\sum_{i=1}^{m} c_i\mathbf{v}_i = \mathbf 0$, e reordene os índices se necessário para que $c_m\neq0$. Tal relação deve ter pelo menos dois coeficientes não nulos, pois $c_m\mathbf{v}_m=\mathbf 0$ isoladamente forçaria $\mathbf{v}_m=\mathbf 0$. Agora aplique $\mathbf{A}$ à relação e subtraia $\lambda_m$ vezes a relação original:

<!--en:19e8c82c-->
O termo em $\mathbf{v}_m$ desaparece, deixando uma relação mais curta. Ainda assim, ela permanece não trivial: qualquer outro coeficiente não nulo $c_i$ ($i<m$) sobrevive como $c_i(\lambda_i-\lambda_m)\neq0$, pois os autovalores são distintos. Isso contradiz a minimalidade da relação escolhida. Quando $\mathbf A$ tem $n$ autovalores distintos, seus $n$ autovetores independentes formam uma base de $\mathbb C^n$ (ou de $\mathbb R^n$ quando todos os autovalores são reais), de modo que $\mathbf{V}$ é invertível. $\blacksquare$

<!--en:678684c9-->
Quando autovalores se repetem, precisamos acompanhar duas contagens diferentes. O número de vezes que $\lambda$ aparece como raiz do polinômio característico é sua *multiplicidade algébrica* $a(\lambda)$. A dimensão de seu autoespaço — o número de autovetores linearmente independentes com que ele contribui — é sua *multiplicidade geométrica* $g(\lambda)$.

<!--en:d92953d6-->
**Proposição.** *Para todo autovalor $\lambda$ de uma matriz quadrada, $1\le g(\lambda)\le a(\lambda)$.*

<!--en:39d7ac7d-->
**Demonstração.** Como $\mathbf A-\lambda\mathbf I$ é singular, seu espaço nulo é não trivial, o que garante $g\ge1$. Para a cota superior, escolha uma base $\mathbf v_1,\ldots,\mathbf v_g$ do autoespaço, estenda-a a uma base de $\mathbb C^n$ e disponha esses vetores da base como colunas de $\mathbf B$. As primeiras $g$ colunas de $\mathbf A\mathbf B$ são simplesmente $\lambda\mathbf v_1,\ldots,\lambda\mathbf v_g$, de modo que nessa nova base a matriz assume uma forma triangular superior em blocos:

<!--en:e8b175ab-->
Pela :eqref:`eq_mdl-similar-charpoly`, essa matriz tem o mesmo polinômio característico $p$ que $\mathbf A$. Escrevamos a variável do polinômio como $t$, já que $\lambda$ agora representa nosso autovalor fixado. Subtrair $t\mathbf I$ preserva a estrutura triangular superior em blocos, com blocos diagonais $(\lambda-t)\mathbf I_g$ e $\mathbf Y-t\mathbf I$. Como o determinante de uma matriz triangular superior em blocos é o produto dos determinantes de seus blocos diagonais (:numref:`subsec_mdl-determinant-general`), obtemos $p(t)=(\lambda-t)^g\det(\mathbf Y-t\mathbf I)$. Assim, $(\lambda-t)^g$ divide o polinômio característico, o que significa $a\ge g$. $\blacksquare$

<!--en:3832abe5-->
Um autovalor nunca pode fornecer mais autovetores independentes do que sua multiplicidade como raiz, embora possa fornecer menos. Agora escolha uma base para cada autoespaço e reúna todos os vetores escolhidos. Eles são conjuntamente independentes: se uma combinação linear deles for igual a zero, agrupe os termos por autovalor; cada grupo é zero ou um autovetor, e a proposição sobre autovalores distintos obriga todos os grupos a se anularem. Uma matriz possui, portanto, no máximo $\sum_\lambda g(\lambda)$ autovetores linearmente independentes. Sobre $\mathbb C$, as multiplicidades algébricas somam $n$ e $g(\lambda)\le a(\lambda)$ para todo $\lambda$, o que fornece um critério preciso: *os autovetores de $\mathbf A$ geram $\mathbb C^n$ se e somente se $g(\lambda)=a(\lambda)$ para todo autovalor complexo $\lambda$*.

<!--en:510fa46a-->
Para que uma matriz real tenha uma base de autovetores *reais*, todos os seus autovalores também precisam ser reais. A rotação de $90^\circ$, $\mathbf R_{90}=\left(\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right)$, mostra por que essa exigência adicional é essencial: seus autovalores $\pm i$ satisfazem cada um $g=a=1$, de modo que ela possui uma autobase complexa completa, mas nenhum autovetor real.

<!--en:8eec5fab-->
Quando autovalores se repetem, a diagonalizabilidade pode falhar por completo. O contraexemplo mais simples é o *cisalhamento* da :numref:`subsec_mdl-composition`:

<!--en:414e3129-->
Seu polinômio característico é $(1-\lambda)^2$, logo $\lambda=1$ tem multiplicidade algébrica $2$. Contudo, $(\mathbf{T}-\mathbf{I})\mathbf{v}=\mathbf 0$ torna-se $\left(\begin{smallmatrix}0&1\\0&0\end{smallmatrix}\right)\mathbf v=\mathbf 0$, o que força $v_2=0$. O autoespaço é apenas a reta gerada por $(1,0)$, de modo que a multiplicidade geométrica é $1$. Não existe autobase, e o cisalhamento não é diagonalizável. Qualquer matriz com $g(\lambda)<a(\lambda)$ para algum autovalor é chamada de *defeituosa*. A :numref:`fig_mdl-la-defective-shear` torna essa falta visível: o cisalhamento desliza cada reta horizontal lateralmente em proporção à sua altura, deixando o eixo horizontal como a única reta pela origem que mantém sua direção. (Em contraste, uma matriz $2\times2$ diagonalizável com autovalor repetido $\lambda$ teria de ser $\lambda\mathbf I$, que preserva todas as direções.)

<!--en:abf8defe-->
![O cisalhamento defeituoso atuando no plano. Cada reta horizontal desliza para a direita em proporção à sua altura, inclinando a grade, enquanto o eixo $x$ (verde) é levado em si mesmo: $\mathbf{T}\mathbf{e}_1=\mathbf{e}_1$ é a única autodireção, com $\lambda=1$. O outro vetor da base ganha uma componente horizontal, $\mathbf{T}\mathbf{e}_2=(1,1)$, de modo que nenhuma segunda direção é preservada: multiplicidade geométrica 1 contra multiplicidade algébrica 2.](../img/mdl-la-defective-shear.svg)

<!--en:70272054-->
Iterar o cisalhamento mostra como a defeituosidade altera o comportamento das potências matriciais: $\mathbf T^k=\left(\begin{smallmatrix}1&k\\0&1\end{smallmatrix}\right)$, de modo que $\mathbf T^k\mathbf e_2=(k,1)$ cresce ilimitadamente muito embora o único autovalor seja $1$. Nenhuma expansão pura em autovetores pode produzir esse fator linear $k$. A próxima subseção explica de onde ele vem.

<!--en:1d90e9b8-->
### A Forma Normal de Jordan

<!--en:9a1af67d-->
Quando a multiplicidade geométrica fica aquém da algébrica, não existe autobase. Que estrutura ocupa seu lugar? Para o que segue neste livro, uma consequência importa acima de todas: um autovalor defeituoso multiplica $\lambda^k$ por um polinômio em $k$. Sobre os números complexos, toda matriz quadrada é similar a uma matriz diagonal em blocos construída a partir de *blocos de Jordan*

<!--en:3066d4b8-->
que são blocos $m\times m$ trazendo um único autovalor $\lambda$ ao longo da diagonal e valores $1$ na superdiagonal imediatamente acima dela. Essa fatoração é a *forma normal de Jordan* :cite:`Horn.Johnson.2012`, que utilizamos sem demonstração. Pela :eqref:`eq_mdl-similar-charpoly`, ela possui os mesmos autovalores da matriz original.

<!--en:a1e2deb3-->
Cada bloco de Jordan fornece exatamente um autovetor, a saber, seu primeiro vetor da base. A multiplicidade geométrica de $\lambda$ é, portanto, o número de blocos associados a $\lambda$, enquanto sua multiplicidade algébrica é a soma de seus tamanhos. Em particular, uma matriz é diagonalizável se e somente se todo bloco de Jordan tem tamanho $1\times1$. O cisalhamento $\mathbf T$ da :eqref:`eq_mdl-defective-shear` é o bloco único $\mathbf{J}_2(1)$.

<!--en:0f68a56c-->
Sob aplicações repetidas, um bloco de Jordan faz mais do que apenas reescalonar. Escreva $\mathbf{J}_m(\lambda)=\lambda\mathbf{I}+\mathbf{N}$, em que $\mathbf{N}$ tem valores $1$ logo acima da diagonal e zeros em todas as demais posições. Geometricamente, $\mathbf N$ atua como um deslocamento, enviando cada vetor da base ao anterior, de modo que $\mathbf N^m=\mathbf 0$ (qualquer matriz com uma potência nula é chamada de *nilpotente*). Como $\mathbf{I}$ e $\mathbf{N}$ comutam, podemos expandir potências pelo teorema binomial. Para $m=2$, todo termo além dos dois primeiros contém $\mathbf{N}^2=\mathbf 0$, restando

<!--en:3222bd81-->
No longo prazo, o autovalor ainda decide entre crescimento e decaimento, mas passa a ser multiplicado por um polinômio em $k$ (de grau $m-1$ para um bloco $m\times m$). Quando $|\lambda|=1$, como no cisalhamento, as iteradas derivam linearmente. Quando $|\lambda|$ está ligeiramente abaixo de $1$, acontece algo mais surpreendente: o elemento superior direito $k\lambda^{k-1}$ cresce inicialmente, atinge o pico perto de $k\approx-1/\log|\lambda|$ e só então decai rumo a zero. Para $\lambda=0.99$, isso situa o pico perto de $k\approx100$, onde o elemento alcança $100\cdot0.99^{99}\approx37$. Verifiquemos essa previsão numericamente.

<!--en:3cd4939b-->
Todo autovalor de $\mathbf{J}$ vale $0.99$, mas a norma de suas potências sobe até cerca de $37$ em $k=100$ e ainda vale $27$ em $k=200$, antes que o fator exponencial $0.99^k$ por fim domine. Os autovalores sozinhos não nos alertam sobre esse crescimento transitório, fenômeno que revisitaremos na :numref:`subsec_mdl-transient-growth`.

<!--en:fc74a323-->
Os blocos de Jordan representam uma maneira pela qual uma matriz real pode não ter uma autobase real: ela simplesmente tem autovetores de menos. A segunda maneira é de natureza bem distinta. Uma matriz real pode não ter nenhum autovetor real em um plano porque *rotaciona* esse plano.

<!--en:d56e2042-->
### Autovalores Complexos

<!--en:61406e46-->
Considere a rotação plana por um ângulo $\theta$ (:numref:`subsec_mdl-orthogonal-matrices`),

<!--en:2218bb3a-->
Sempre que $\theta$ não é múltiplo de $\pi$, $\mathbf{R}_\theta$ gira todo vetor real não nulo, não deixando nenhum autovetor real. Seu polinômio característico $\lambda^2-2\cos\theta\,\lambda+1$ tem as raízes complexas conjugadas $\lambda=\cos\theta\pm i\sin\theta=e^{\pm i\theta}$. Aqui, o módulo $|\lambda|=1$ reflete o fato de que $\mathbf{R}_\theta$ preserva comprimentos, enquanto o argumento $\pm\theta$ registra o ângulo de rotação.

<!--en:12b2c821-->
Observe agora a matriz $2\times2$ recorrente deste capítulo, que não exibe nenhuma rotação óbvia em seus elementos:

<!--en:4c1e32b4-->
Seu polinômio característico é $\lambda^2-4\lambda+5$, cujas raízes são $\lambda=2\pm i=\sqrt5\,e^{\pm i\theta}$ com $\theta=\arctan\tfrac12\approx26.6^\circ$. Para encontrar um autovetor associado a $2+i$, leia a segunda linha de $\mathbf A-(2+i)\mathbf I$, que fornece $-w_1+(1-i)w_2=0$. Fazendo $w_2=1$, obtemos

<!--en:4709f305-->
Onde se esconde a rotação? Tome qualquer matriz real $\mathbf{A}$ com um autopar complexo $\mathbf{A}\mathbf{w}=\lambda\mathbf{w}$, em que $\lambda=a+ib$ e $b\neq0$, e separe o autovetor em suas partes real e imaginária, $\mathbf{w}=\mathbf{u}+i\mathbf{v}$. Expandir $\mathbf{A}(\mathbf{u}+i\mathbf{v})=(a+ib)(\mathbf{u}+i\mathbf{v})$ e igualar as partes real e imaginária fornece

<!--en:28826672-->
Ambas as imagens permanecem dentro de $\operatorname{span}\{\mathbf{u},\mathbf{v}\}$, de modo que esse subespaço é invariante sob $\mathbf{A}$. Além disso, trata-se de um plano bidimensional genuíno. Se $\mathbf u$ e $\mathbf v$ fossem linearmente dependentes, o espaço gerado por eles seria uma única reta (não nula, pois $\mathbf w\neq\mathbf 0$) levada em si mesma, na qual $\mathbf A$ atuaria multiplicando por algum escalar real $\mu$. Isso forçaria $\mathbf A\mathbf w=\mu\mathbf w$, tornando $\lambda=\mu$ real e contradizendo $b\neq0$. Dispor $\mathbf{v}$ e $\mathbf{u}$ como colunas de $\mathbf{B}=[\mathbf{v}\;\;\mathbf{u}]$ transforma as duas identidades em $\mathbf{A}\mathbf{B}=\mathbf{B}\left(\begin{smallmatrix}a & -b\\ b & \phantom{-}a\end{smallmatrix}\right)$, ou equivalentemente,

<!--en:d6afe2c1-->
Na base $(\mathbf v,\mathbf u)$ de seu plano invariante, $\mathbf{A}$ atua como um bloco de rotação–escala $r\mathbf R_\theta$: ela reescala pelo módulo $r$ e rotaciona pelo argumento $\theta$. Como a dedução utilizou apenas $\mathbf A\mathbf w=\lambda\mathbf w$, esse bloco independe de como $\mathbf w$ é reescalonado ou girado em fase. A conexão também funciona no sentido inverso: se identificarmos $(x,y)\in\mathbb{R}^2$ com o número complexo $x+iy$, o bloco leva $(x,y)$ em $(ax-by,\,bx+ay)$, que é simplesmente a multiplicação complexa por $a+ib$.

<!--en:292387ad-->
Para nossa matriz recorrente $\mathbf A$, temos $\mathbf B=\left(\begin{smallmatrix}-1&1\\0&1\end{smallmatrix}\right)$ e $\mathbf B^{-1}\mathbf A\mathbf B=\left(\begin{smallmatrix}2&-1\\1&2\end{smallmatrix}\right)$, que reescala por $\sqrt5$ e rotaciona por $26.6^\circ$. Poderíamos esperar que cada passo alongasse um vetor pelo fator $\sqrt5\approx2.24$. Calculemos o bloco a partir do autovetor retornado por `eig` e acompanhemos os comprimentos reais das iteradas $\mathbf A^k(1,0)$.

<!--en:4d4942de-->
Independentemente de qual autovetor `eig` escolha, o bloco resultante é $\left(\begin{smallmatrix}2&-1\\1&2\end{smallmatrix}\right)$. Ainda assim, os comprimentos dos vetores *não* crescem por um fator constante de $2.24$ a cada passo. Ao longo da trajetória $(1,0)\to(1,-1)\to(-1,-4)\to(-9,-11)\to(-31,-24)$, as razões de norma por passo oscilam entre cerca de $1.4$ e $3.5$. A razão é que o reescalonamento só é uniforme nas coordenadas $(\mathbf v,\mathbf u)$, que não são ortonormais. De volta às coordenadas padrão, as iteradas espiralam para fora ao longo de elipses alongadas, completando uma volta inteira aproximadamente a cada $2\pi/\theta\approx13.6$ passos. Apenas a média geométrica de longo prazo $\|\mathbf A^k\mathbf x\|^{1/k}$ estabiliza-se em $\sqrt5$ (chegando a $2.25$ já em $k=20$). O movimento só é uma rotação rígida com escala uniforme nas coordenadas padrão quando a matriz é *normal*, propriedade que definiremos na :numref:`subsec_mdl-normal-matrices`.

<!--en:43b636e4-->
A menos de uma mudança de base real, toda matriz quadrada real é construída a partir dos três comportamentos elementares que acabamos de desvendar, isolados ou combinados: estiramento ao longo de uma reta, cisalhamento dentro de um bloco de Jordan e rotação com escala em um plano. Essa decomposição é conhecida como a *forma real de Jordan* :cite:`Horn.Johnson.2012`.

<!--en:0c27975a-->
## Matrizes Simétricas e Formas Quadráticas

<!--en:e72e701b-->
### O Teorema Espectral

<!--en:17238fe8-->
Quais matrizes garantem uma autobase ortonormal real? A simetria elimina ambos os obstáculos que acabamos de encontrar: descarta tanto autovalores complexos quanto a falta de autovetores. A matriz simétrica $\mathbf S$ da :numref:`sec_linear-algebra` mostra o que acontece. Seus autovetores unitários $(1,1)/\sqrt2$ e $(1,-1)/\sqrt2$ são perpendiculares, fornecendo

<!--en:f42cda1b-->
Como a matriz de autovetores $\mathbf V$ é ortogonal ($\mathbf V^\top\mathbf V=\mathbf I$), sua inversa é simplesmente sua transposta. O teorema espectral garante que isso vale para *toda* matriz simétrica real. Ele é o teorema central deste capítulo: a definição positiva, o quociente de Rayleigh e toda a :numref:`sec_mdl-svd-low-rank` apoiam-se nele.

<!--en:87c242cf-->
**Teorema (teorema espectral).** *Toda matriz simétrica real $\mathbf{A}$ tem autovalores reais e uma base ortonormal de autovetores reais. Equivalentemente,*

<!--en:aa852b09-->
*em que $\boldsymbol{\Lambda}=\operatorname{diag}(\lambda_1,\ldots,\lambda_n)$ é real e $\mathbf{V}$ é ortogonal.*

<!--en:29312ef2-->
Demonstramos isso em três etapas: primeiro, todo autovalor é real; segundo, autovetores associados a autovalores distintos são ortogonais; terceiro, existe sempre uma autobase ortonormal completa. Para vetores complexos, usamos o produto interno hermitiano $\langle\mathbf x,\mathbf y\rangle=\mathbf x^*\mathbf y$, em que $\mathbf x^*$ é a transposta conjugada (que se reduz ao produto escalar usual em vetores reais). O único fato externo que tomamos emprestado é que o polinômio característico possui pelo menos uma raiz complexa (o teorema fundamental da álgebra), garantindo que exista pelo menos um autopar sobre $\mathbb{C}$. As partes (i) e (ii) levam apenas duas linhas cada; o trabalho principal está na parte (iii).

<!--en:2231843f-->
**Demonstração, parte (i): os autovalores são reais.** Suponha $\mathbf{A}\mathbf{v}=\lambda\mathbf{v}$ com $\mathbf{v}\neq\mathbf 0$, admitindo por ora elementos complexos. Como $\mathbf{A}$ é real e simétrica, $\mathbf A^*=\mathbf A^\top=\mathbf A$, e portanto

<!--en:55fb82c3-->
Como $\mathbf{v}^*\mathbf{v}=\|\mathbf v\|^2>0$, podemos dividir ambos os lados por essa quantidade para obter $\lambda=\bar\lambda$: o autovalor deve ser real. Seu autovetor também pode ser escolhido real, pois resolve o sistema homogêneo real $(\mathbf A-\lambda\mathbf I)\mathbf v=\mathbf 0$. $\blacksquare$

<!--en:7a35d955-->
**Demonstração, parte (ii): autovetores de autovalores distintos são ortogonais.** Sejam $\mathbf{A}\mathbf{u}=\lambda\mathbf{u}$ e $\mathbf{A}\mathbf{v}=\mu\mathbf{v}$ com $\lambda\neq\mu$, em que ambos os autovalores e ambos os autovetores são reais pela parte (i). Usando $\mathbf{A}=\mathbf{A}^\top$ para passar $\mathbf{A}$ para o outro lado do produto interno,

<!--en:ef744ba9-->
Assim, $(\lambda-\mu)\langle\mathbf{u},\mathbf{v}\rangle=0$. Como $\lambda\neq\mu$, devemos ter $\langle\mathbf{u},\mathbf{v}\rangle=0$. $\blacksquare$

<!--en:4ca5174c-->
**Demonstração, parte (iii): uma autobase ortonormal.** Argumentamos por indução em $n$; para $n=1$ a afirmação é imediata. Para $n>1$, a parte (i) fornece um autopar real $(\lambda_1,\mathbf{v}_1)$ com $\|\mathbf{v}_1\|=1$. Considere o complemento ortogonal $(n-1)$-dimensional $U=\mathbf{v}_1^{\perp}$. A simetria garante que $\mathbf{A}$ leva $U$ de volta em si mesmo: para todo $\mathbf{x}\in U$,

<!--en:d5425b69-->
Escolha uma base ortonormal de $U$ e reúna seus vetores como colunas de $\mathbf Q\in\mathbb R^{n\times(n-1)}$. Como toda coluna de $\mathbf A\mathbf Q$ pertence a $U$, podemos escrever $\mathbf A\mathbf Q=\mathbf Q\mathbf C$, em que $\mathbf C=\mathbf Q^\top\mathbf A\mathbf Q$ representa $\mathbf A$ restrita a $U$. Note que $\mathbf C$ é simétrica, $\mathbf C^\top=\mathbf Q^\top\mathbf A^\top\mathbf Q=\mathbf C$, e tem tamanho $(n-1)\times(n-1)$. Pela hipótese de indução, $\mathbf C=\mathbf V'\boldsymbol\Lambda'\mathbf V'^\top$ para uma matriz ortogonal $\mathbf V'$. Observe agora as colunas de $\mathbf Q\mathbf V'$: elas são ortonormais porque $(\mathbf Q\mathbf V')^\top\mathbf Q\mathbf V'=\mathbf V'^\top\mathbf V'=\mathbf I$; pertencem a $U$, logo são ortogonais a $\mathbf v_1$; e são autovetores de $\mathbf A$, pois $\mathbf A\mathbf Q\mathbf V'=\mathbf Q\mathbf C\mathbf V'=\mathbf Q\mathbf V'\boldsymbol\Lambda'$. Concatená-las a $\mathbf v_1$ fornece a matriz ortogonal $\mathbf V=[\mathbf v_1\;\mathbf Q\mathbf V']$ que satisfaz $\mathbf A\mathbf V=\mathbf V\boldsymbol\Lambda$. $\blacksquare$

<!--en:6d6fb659-->
Geometricamente, a :eqref:`eq_mdl-spectral` decompõe qualquer transformação linear simétrica em três ações simples. Primeiro, $\mathbf V^\top$ alinha os autovetores ortonormais aos eixos coordenados — uma rotação pura, possivelmente combinada com uma reflexão (para $\mathbf S$ acima, $\det\mathbf V=-1$). Em seguida, $\boldsymbol\Lambda$ estica cada eixo coordenado por seu autovalor. Por fim, $\mathbf V$ gira os eixos de volta. Isso demonstra o que o painel esquerdo da :numref:`fig_mdl-la-eig-ellipse` ilustrou para $\mathbf S$, agora para toda matriz simétrica.

<!--en:ae3d4ae4-->
Toda matriz $\mathbf A$, retangular ou quadrada, produz uma matriz simétrica $\mathbf A^\top\mathbf A$. Sua forma quadrática $\mathbf x^\top\mathbf A^\top\mathbf A\mathbf x=\|\mathbf A\mathbf x\|^2$ nunca pode ser negativa — propriedade que nomearemos, testaremos e exploraremos a seguir.

<!--en:8a59a4a6-->
### Definição Positiva

<!--en:f45197f6-->
A forma quadrática $\mathbf{x}^\top\mathbf{A}\mathbf{x}$ pode assumir valores negativos? Essa única pergunta decide se um ponto crítico de uma superfície de perda é um mínimo, se uma matriz é uma covariância válida e se um problema de mínimos quadrados tem solução única. Uma matriz simétrica $\mathbf{A}$ é *semidefinida positiva* (PSD), denotada por $\mathbf{A}\succeq0$, se

<!--en:3cbccb37-->
e *definida positiva* (PD), denotada por $\mathbf{A}\succ0$, se a desigualdade for estrita para todo $\mathbf{x}$ não nulo. Por exemplo, $\mathbf x^\top\mathbf S\mathbf x=2x_1^2+2x_1x_2+2x_2^2=x_1^2+x_2^2+(x_1+x_2)^2$ é estritamente positiva sempre que $\mathbf x\neq\mathbf 0$, logo $\mathbf S\succ0$, ao passo que $\left(\begin{smallmatrix}1&0\\0&-1\end{smallmatrix}\right)$ não é PD nem PSD porque $\mathbf e_2$ fornece $-1$. Completar quadrados à mão logo se torna impraticável em dimensões mais altas, mas os autovalores resolvem a questão de modo limpo para qualquer matriz simétrica.

<!--en:159f020a-->
**Proposição (definição a partir dos autovalores).** *Para $\mathbf{A}$ simétrica,*

<!--en:0dbf8bc1-->
**Demonstração.** Aplique o teorema espectral para escrever $\mathbf{A}=\mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top$ e mude para as coordenadas dos autovetores $\mathbf{y}=\mathbf{V}^\top\mathbf{x}$, uma mudança de base ortogonal que preserva comprimentos. Então

<!--en:fa60b274-->
Nas coordenadas dos autovetores, a forma quadrática é simplesmente uma soma ponderada de quadrados cujos pesos são os autovalores. Se todo $\lambda_i\ge0$, essa soma é claramente não negativa. Reciprocamente, substituir $\mathbf{x}=\mathbf{v}_j$ fornece $\mathbf y=\mathbf e_j$ e $\mathbf{v}_j^\top\mathbf{A}\mathbf{v}_j=\lambda_j$, forçando $\lambda_j\ge0$. O caso definido positivo segue pelo mesmo argumento com desigualdades estritas, já que $\mathbf y\neq\mathbf 0$ sempre que $\mathbf x\neq\mathbf 0$. $\blacksquare$

<!--en:a8965fb8-->
Verifiquemos a :eqref:`eq_mdl-quadform` em $\mathbf S$ com $\mathbf x=\mathbf e_1$: as autocoordenadas são $\mathbf y=\mathbf V^\top\mathbf e_1=(1/\sqrt2,1/\sqrt2)$, e a soma ponderada resulta em $3\cdot\tfrac12+1\cdot\tfrac12=2$, coincidindo com $\mathbf e_1^\top\mathbf S\mathbf e_1=s_{11}$. Três consequências explicam a maioria das aparições da definição positiva em aprendizado profundo:

<!--en:bfdc9812-->
* **PD implica invertibilidade.** Se $\mathbf{A}\succ0$ e $\mathbf{A}\mathbf{x}=\mathbf 0$, então $\mathbf{x}^\top\mathbf{A}\mathbf{x}=0$, o que força $\mathbf{x}=\mathbf 0$.

<!--en:68167778-->
* **Matrizes de Gram e de covariância são PSD.** Para qualquer matriz $\mathbf{X}$, $\mathbf{x}^\top\mathbf{X}^\top\mathbf{X}\mathbf{x}=\|\mathbf{X}\mathbf{x}\|^2\ge0$, logo $\mathbf X^\top\mathbf X\succeq0$. Ela é estritamente PD se e somente se $\mathbf{X}$ tem posto coluna completo (de modo que $\mathbf{X}\mathbf{x}=\mathbf 0$ implica $\mathbf{x}=\mathbf 0$). Como a covariância amostral de dados centralizados é uma matriz de Gram dividida pelo número de amostras, ela é sempre PSD.

<!--en:0919117f-->
* **Uma hessiana PD garante um mínimo local estrito.** Suponha que $f$ seja duas vezes continuamente diferenciável com $\nabla f(\mathbf x^*)=\mathbf 0$, e que sua hessiana $\nabla^2 f(\mathbf x^*)$ (a matriz simétrica das derivadas parciais de segunda ordem) seja PD. Para qualquer passo pequeno $\boldsymbol\delta$, a expansão de Taylor de segunda ordem (:numref:`subsec_mdl-second-order-taylor`) escreve-se $f(\mathbf x^*+\boldsymbol\delta)=f(\mathbf x^*)+\tfrac12\boldsymbol\delta^\top\nabla^2 f(\mathbf x^*)\boldsymbol\delta+o(\|\boldsymbol\delta\|^2)$. Pela :eqref:`eq_mdl-quadform`, o termo quadrático vale pelo menos $\tfrac12\lambda_{\min}\|\boldsymbol\delta\|^2>0$, de modo que $\mathbf x^*$ é um mínimo local estrito. Note que essa condição é suficiente, mas não necessária: $f(x)=x^4$ tem mínimo estrito em $0$ embora sua segunda derivada nesse ponto seja $0$.

<!--en:c565d01d-->
A definição positiva também admite um teste algorítmico rápido, a *fatoração de Cholesky*: $\mathbf{A}\succ0$ se e somente se $\mathbf{A}=\mathbf{L}\mathbf{L}^\top$ para uma matriz triangular inferior $\mathbf{L}$ com elementos diagonais positivos. Um dos sentidos é imediato: tal $\mathbf{L}$ é invertível, logo $\mathbf{x}^\top\mathbf{A}\mathbf{x}=\|\mathbf{L}^\top\mathbf{x}\|^2>0$ para todo $\mathbf{x}$ não nulo. Tentar uma fatoração de Cholesky é a maneira numérica padrão de testar definição positiva, sendo consideravelmente mais barata do que calcular todos os autovalores. Como bônus, o mesmo fator $\mathbf{L}$ transforma amostras gaussianas padrão independentes $\mathbf z$ em amostras $\mathbf L\mathbf z$ com covariância $\mathbf L\mathbf L^\top=\mathbf A$.

<!--en:11c70960-->
Geometricamente, os sinais dos autovalores governam o formato da superfície $z=\mathbf{x}^\top\mathbf{A}\mathbf{x}$ (:numref:`fig_mdl-la-psd`): uma tigela quando todos os autovalores são positivos, uma calha plana ao longo de qualquer direção de autovalor nulo e uma sela quando os sinais são mistos.

<!--en:0c0093ad-->
![A superfície da forma quadrática $z=\mathbf{x}^\top\mathbf{A}\mathbf{x}$ para três matrizes diagonais assume seu formato a partir dos sinais dos autovalores: uma tigela quando todos os $\lambda_i>0$ (definida positiva), uma calha quando um $\lambda_i=0$ (semidefinida positiva) e uma sela para sinais mistos (indefinida).](../img/mdl-la-psd.svg)

<!--en:25f08722-->
Podemos enxergar a condição de posto para matrizes de Gram diretamente em seus autovalores. Abaixo, comparamos uma matriz alta $\mathbf{X}$ de colunas independentes, cuja $\mathbf X^\top\mathbf X$ deve ser PD, com outra cuja segunda coluna é o dobro da primeira, que deve produzir uma matriz PSD com um autovalor nulo.

<!--en:c1ef47ea-->
Ambos os autovalores são estritamente positivos no caso de posto completo. No caso dependente, um deles cai para zero: a forma quadrática anula-se ao longo de $(2,-1)$, exatamente a direção que $\mathbf X$ leva em zero.

<!--en:9b214841-->
### O Quociente de Rayleigh

<!--en:9880eb1d-->
A identidade da :eqref:`eq_mdl-quadform` faz mais do que testar sinais: ela transforma o maior e o menor autovalor nas soluções de problemas de otimização. Para uma matriz simétrica $\mathbf{A}$, defina o *quociente de Rayleigh*

<!--en:e0393cc2-->
Ele mede a forma quadrática por unidade de comprimento ao quadrado e, sempre que $\mathbf{x}$ é um autovetor, $R(\mathbf{x})$ coincide com seu autovalor. Em toda esta subseção ordenamos os autovalores por seus valores com sinal, $\lambda_1\ge\cdots\ge\lambda_n$, e não por módulo.

<!--en:b3fc5281-->
**Proposição (Rayleigh).** *Para $\mathbf{A}$ simétrica com autovalores $\lambda_1\ge\cdots\ge\lambda_n$,*

<!--en:5bc1af9b-->
*sendo o máximo e o mínimo atingidos nos autovetores correspondentes.*

<!--en:0b420877-->
**Demonstração.** Reescalonar $\mathbf{x}$ deixa $R(\mathbf{x})$ inalterado, de modo que podemos restringir a atenção a vetores unitários. Fazer $\mathbf{y}=\mathbf{V}^\top\mathbf{x}$ preserva a norma ($\|\mathbf y\|=\|\mathbf x\|=1$) e transforma a :eqref:`eq_mdl-quadform` em $R(\mathbf x)=\sum_i\lambda_i y_i^2$. Trata-se de uma média ponderada dos autovalores com pesos não negativos $y_i^2$ que somam $1$. Toda média situa-se entre seu menor e seu maior valor, logo $\lambda_n\le R(\mathbf x)\le\lambda_1$. Concentrar todo o peso em uma única coordenada, em $\mathbf x=\mathbf v_1$ ou $\mathbf x=\mathbf v_n$, atinge as duas cotas. $\blacksquare$

<!--en:34f6061a-->
Para nossa matriz simétrica recorrente $\mathbf S$, isso mostra que $R(\mathbf x)$ varia em $[1,3]$, atingindo o máximo ao longo do autovetor a $45^\circ$ e o mínimo ao longo do autovetor a $135^\circ$. Toda direção intermediária combina os autovalores $1$ e $3$ na proporção de suas autocoordenadas ao quadrado.

<!--en:9fcb735f-->
Maximizar sobre subespaços recupera também todos os autovalores intermediários: o *teorema de Courant–Fischer* afirma que $\lambda_j=\max_{\dim U=j}\ \min_{\mathbf 0\neq\mathbf x\in U}R(\mathbf x)$, o maior quociente de Rayleigh garantido entre todos os subespaços $j$-dimensionais $U$ (o Exercício :exref:`ex_mdl-eigendecomposition-computed-eigenvalue-accuracy`d guia você pela demonstração).

<!--en:77548198-->
Duas aplicações dos autovalores extremos reaparecem ao longo de todo este livro. Primeiro, para qualquer matriz $\mathbf A$, o maior quociente de Rayleigh de $\mathbf A^\top\mathbf A$ é $\max_{\mathbf x\neq\mathbf 0}\|\mathbf A\mathbf x\|^2/\|\mathbf x\|^2$, o quadrado do maior fator pelo qual $\mathbf A$ pode esticar um vetor. Segundo, considere a descida de gradiente em uma quadrática convexa $f(\mathbf x)=\tfrac12\mathbf x^\top\mathbf A\mathbf x$ com $\mathbf A\succ0$, cuja atualização é $\mathbf x\leftarrow(\mathbf I-\eta\mathbf A)\mathbf x$. Pela :eqref:`eq_mdl-eig-power-expansion`, cada autocoordenada é multiplicada por $1-\eta\lambda_i$ a cada passo, de modo que a iteração converge a partir de qualquer ponto inicial se e somente se $|1-\eta\lambda_i|<1$ para todo $i$ — isto é, $0<\eta<2/\lambda_{\max}$. O maior autovalor limita, portanto, o tamanho de passo (ele é a constante de suavidade $L$ da :numref:`sec_mdl-gradient-based-optimization`), e para tamanhos de passo $\eta\le1/\lambda_{\max}$ o menor autovalor dita a taxa de contração mais lenta, $1-\eta\lambda_{\min}$. Sua razão $\lambda_{\max}/\lambda_{\min}$ é o número de condicionamento de $\mathbf A$, que a :numref:`subsec_mdl-condition-number` generaliza para matrizes arbitrárias.

<!--en:5f778ebe-->
### Covariância Amostral e a Lei de Marchenko–Pastur

<!--en:1a59b3bd-->
Quando procuramos estrutura em dados de alta dimensão, inspecionamos os maiores autovalores da matriz de covariância amostral. Para julgar quais autovalores são realmente grandes, porém, precisamos primeiro de um baseline: qual é a aparência dos autovalores quando os dados não contêm estrutura alguma? Suponha que amostraremos $n$ observações de puro ruído em $d$ dimensões, com coordenadas independentes de média $0$ e variância $1$ (de modo que a covariância verdadeira seja $\mathbf I$), empilhando-as como linhas de $\mathbf X\in\mathbb R^{n\times d}$. Os autovalores da covariância amostral $\mathbf C=\tfrac1n\mathbf X^\top\mathbf X$ concentram-se perto de $1$? Para qualquer vetor unitário $\mathbf w$, o quociente de Rayleigh $\mathbf w^\top\mathbf C\mathbf w$ é a variância amostral dos dados projetados sobre $\mathbf w$. Os autovalores extremos de $\mathbf C$ são, portanto, as variâncias amostrais ao longo das direções de maior e menor variabilidade — exatamente as grandezas que a análise de componentes principais interpreta como estrutura (:numref:`subsec_mdl-pca`).

<!--en:7d4bb3e7-->
Surpreendentemente, eles *não* se concentram perto de $1$. Faça $d,n\to\infty$ mantendo fixa a *razão de aspecto* $c=d/n\le1$. Então o histograma dos autovalores de $\mathbf C$ converge para uma densidade determinística com suporte no intervalo

<!--en:76069afe-->
conhecido como o *corpo de Marchenko–Pastur* (*Marchenko–Pastur bulk*) :cite:`Marchenko.Pastur.1967` e, desde que o ruído tenha quarto momento finito, os autovalores extremos convergem exatamente para suas bordas. Quando $c>1$, a matriz $\mathbf C$ tem posto no máximo $n<d$, de modo que pelo menos $d-n$ autovalores são identicamente nulos além do corpo principal. Mesmo com quatro amostras por dimensão ($c=1/4$), autovalores de puro ruído espalham-se por todo o intervalo $[0.25,2.25]$: a variância amostral ao longo da direção aleatória mais ruidosa é mais que o dobro da variância verdadeira, enquanto ao longo da mais silenciosa é apenas um quarto. Para $n=4000$ e $d=1000$, esse limite assintótico já é impressionantemente preciso. Vamos testá-lo.

<!--en:96dd23cd-->
Em cada execução, o menor e o maior autovalor caem a poucos centésimos das bordas previstas $0.25$ e $2.25$. Qualquer autovalor dentro desse corpo principal é indistinguível de puro ruído; apenas um autovalor claramente acima da borda superior fornece evidência de estrutura genuína. O Exercício :exref:`ex_mdl-eigendecomposition-spiked-covariance` explora quão forte deve ser um sinal para que seu autovalor escape do corpo principal.

<!--en:293d28b6-->
Ao longo desta seção, tomamos duas coisas como garantidas: que conseguimos de fato calcular os autovalores de uma matriz e que esses autovalores nos dizem o que suas potências fazem após meia dúzia de passos tão bem quanto após muitos. Para matrizes grandes e para matrizes longe de serem simétricas, nenhuma das duas suposições é segura. A :numref:`sec_mdl-spectra-in-practice` aborda ambas.

<!--en:30ac03ff-->
## Resumo

<!--en:fbf997b0-->
Nas coordenadas dos autovetores, uma matriz diagonalizável atua como uma lista de escalares, $\mathbf A^k\mathbf x=\sum_i c_i\lambda_i^k\mathbf v_i$, explicando a aplicação repetida em cadeias de Markov, redes lineares profundas e descida de gradiente em funções quadráticas. Existe uma autobase completa sobre $\mathbb C$ se e somente se a multiplicidade geométrica de cada autovalor coincide com sua multiplicidade algébrica; caso contrário, blocos de Jordan introduzem fatores polinomiais em $k$ que podem provocar crescimento transitório, enquanto pares complexos conjugados correspondem a rotação e escala em um plano invariante. Matrizes simétricas reais evitam ambas as armadilhas: têm sempre autovalores reais e uma autobase ortonormal. Suas formas quadráticas tornam-se somas ponderadas de quadrados, de modo que os sinais dos autovalores determinam a definição positiva e os autovalores extremos coincidem com os extremos do quociente de Rayleigh. Por fim, os autovalores de uma covariância amostral de puro ruído espalham-se pelo intervalo de Marchenko–Pastur, o que significa que apenas autovalores acima da borda superior do corpo principal indicam estrutura real.

<!--en:2294243a-->
## Exercícios

<!--en:bd59a684-->
1. **Traço, determinante e definição.** As identidades da :eqref:`eq_mdl-det-eig` e da :eqref:`eq_mdl-tr-eig` determinam ambos os autovalores de uma matriz $2\times2$ por meio de sua soma e de seu produto.
    1. Encontre os autovalores de $\left(\begin{smallmatrix}4&1\\1&4\end{smallmatrix}\right)$ apenas a partir de seu traço e de seu determinante, sem formar o polinômio característico. Em seguida, encontre seus autovetores. Faça o mesmo para a matriz da navegadora $\mathbf P$, cujo traço vale $5/4$ e cujo determinante vale $1/4$.
    1. Mostre que uma matriz simétrica $2\times2$ é definida positiva se e somente se seu traço e seu determinante são ambos positivos. Quais condições de sinal sobre o traço e o determinante caracterizam a semidefinição positiva?
    1. Cada uma das matrizes $\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$, $\left(\begin{smallmatrix}1&2\\2&1\end{smallmatrix}\right)$ e $\left(\begin{smallmatrix}1&1\\1&1\end{smallmatrix}\right)$ é a hessiana da quadrática $f(\mathbf{x})=\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ em seu ponto crítico $\mathbf{0}$. Use o item (b) para decidir, para cada $f$, se a origem é um mínimo estrito, um mínimo não estrito ou um ponto de sela. Para o ponto de sela, indique uma direção ao longo da qual $f$ decresce.
    1. Mostre que o fator de Cholesky $\mathbf{L}$ de $\left(\begin{smallmatrix}a&b\\b&c\end{smallmatrix}\right)$ tem elementos diagonais $\sqrt a$ e $\sqrt{(ac-b^2)/a}$. Por que as condições sob as quais existe um fator com diagonal positiva coincidem com o teste do item (b)?
   :exlabel:`ex_mdl-eigendecomposition-trace-determinant`

<!--en:3db8ce94-->
1. **Posto e autovalores nulos.** A seção mostra que o posto de uma matriz diagonalizável é igual ao número de seus autovalores não nulos, contados com multiplicidade.
    1. Encontre o posto e os autovalores de $\mathbf{N}=\left(\begin{smallmatrix}0&1\\0&0\end{smallmatrix}\right)$. Qual etapa do argumento para matrizes diagonalizáveis falha para $\mathbf{N}$?
    1. Seja $g_0$ a multiplicidade geométrica do autovalor $0$ de uma matriz $n\times n$ $\mathbf{A}$, com $g_0=0$ quando $0$ não é autovalor. Mostre que $\operatorname{rank}\mathbf{A}=n-g_0$ para toda matriz quadrada. Conclua que o posto é pelo menos o número de autovalores não nulos contados com multiplicidade algébrica, ocorrendo igualdade se e somente se o autovalor $0$ não é defeituoso.
    1. Os *valores singulares* de uma matriz são $\sigma_i=\sqrt{\lambda_i(\mathbf{A}^\top\mathbf{A})}$, as raízes quadradas dos autovalores da matriz PSD $\mathbf A^\top\mathbf A$. Encontre os valores singulares de $\mathbf{N}$ e do bloco de Jordan $\mathbf{J}_m(0)$ da :numref:`subsec_mdl-jordan`. Compare o número de valores singulares não nulos com o posto e com o número de autovalores não nulos.
   :exlabel:`ex_mdl-eigendecomposition-rank-zero-eigenvalues`

<!--en:5aa1e4c1-->
1. **A matriz de centralização.** Sejam $\mathbf{1}\in\mathbb{R}^n$ o vetor de uns e $\mathbf{H}=\mathbf{I}-\tfrac1n\mathbf{1}\mathbf{1}^\top$.
    1. Mostre que $n\mathbf{I}-\mathbf{1}\mathbf{1}^\top$ é semidefinida positiva escrevendo $\mathbf{x}^\top(n\mathbf{I}-\mathbf{1}\mathbf{1}^\top)\mathbf{x}$ como uma soma de quadrados das diferenças $x_i-x_j$. Em seguida, encontre todos os autovalores de $n\mathbf{I}-\mathbf{1}\mathbf{1}^\top$ e seus autovetores.
    1. Mostre que $\mathbf{H}$ é simétrica com $\mathbf{H}^2=\mathbf{H}$ e deduza seus autovalores e seu posto a partir do item (a).
    1. Sejam as linhas de $\mathbf{X}\in\mathbb{R}^{n\times d}$ $n$ amostras. Subtrair a média amostral de cada linha produz $\mathbf{H}\mathbf{X}$, de modo que a covariância amostral é $\mathbf{C}=\tfrac1n\mathbf{X}^\top\mathbf{H}\mathbf{X}$. Mostre que $\mathbf{C}\succeq0$ e $\operatorname{rank}\mathbf{C}\le n-1$. Quantos autovalores nulos tem, no mínimo, a covariância amostral de embeddings de dimensão $512$ calculada a partir de um minilote de $256$ exemplos? Esse é o caso $c=d/n>1$ da :numref:`subsec_mdl-sample-covariance-mp`. Quais operações sobre $\mathbf{C}$ isso inviabiliza?

   *Adaptado de Gilbert Strang, [MIT 18.065 Problem Sets](https://ocw.mit.edu/courses/18-065-matrix-methods-in-data-analysis-signal-processing-and-machine-learning-spring-2018/cd4c57b7e61b8ca9fdd3511a30aca052_MIT18_065S18PSets.pdf), Problems for Lecture 13, Problem 4.*
   :exlabel:`ex_mdl-eigendecomposition-centering-matrix`

<!--en:be95b9c1-->
1. [code] **Precisão dos autovalores calculados.** ● O algoritmo por trás de `np.linalg.eigvals` é retroestável: retorna os autovalores exatos de uma matriz $\mathbf{A}+\mathbf{E}$ com $\|\mathbf{E}\|_2$ da ordem de $\epsilon_{\textrm{mach}}\|\mathbf{A}\|_2$, em que $\epsilon_{\textrm{mach}}\approx2.2\times10^{-16}$ em precisão dupla :cite:`Golub.Van-Loan.1996`. Uma pequena perturbação pode deslocar um autovalor defeituoso por uma potência fracionária de $\varepsilon$.
    1. Sejam $\mathbf{e}_1,\ldots,\mathbf{e}_m$ os vetores da base canônica. Mostre que $\mathbf{J}_m(\lambda)+\varepsilon\,\mathbf{e}_m\mathbf{e}_1^\top$, que coloca $\varepsilon$ no canto inferior esquerdo do bloco de Jordan, tem autovalores $\lambda+\varepsilon^{1/m}\omega$, em que $\omega$ percorre as raízes $m$-ésimas da unidade.
    1. Para $m=1,\ldots,4$, forme $\mathbf{Q}\mathbf{J}_m(2)\mathbf{Q}^\top$ com uma matriz ortogonal $\mathbf{Q}$ obtida da fatoração QR de uma matriz gaussiana e registre a mediana, ao longo de $20$ sorteios, de $\max_i|\hat\lambda_i-2|$ para os autovalores calculados $\hat\lambda_i$. Compare com $\epsilon_{\textrm{mach}}^{1/m}$. Repita com a matriz simétrica $\mathbf{Q}(2\mathbf{I})\mathbf{Q}^\top$.
    1. Sejam $\mathbf{A}$ e $\mathbf{E}$ simétricas. Use a proposição de Rayleigh da :numref:`subsec_mdl-rayleigh` para mostrar que $\lambda_{\max}(\mathbf{A}+\mathbf{E})\le\lambda_{\max}(\mathbf{A})+\|\mathbf{E}\|_2$ e $\lambda_{\min}(\mathbf{A}+\mathbf{E})\ge\lambda_{\min}(\mathbf{A})-\|\mathbf{E}\|_2$. Como isso explica o resultado simétrico do item (b)?
    1. Demonstre o teorema de Courant–Fischer $\lambda_j=\max_{\dim U=j}\ \min_{\mathbf 0\neq\mathbf x\in U}R(\mathbf x)$ para $\mathbf A$ simétrica com $\lambda_1\ge\cdots\ge\lambda_n$. Para a cota superior, intercepte $U$ com $\operatorname{span}(\mathbf v_j,\ldots,\mathbf v_n)$, que tem dimensão $n-j+1$, de modo que a interseção contenha pelo menos uma reta; para a cota inferior, tome $U=\operatorname{span}(\mathbf v_1,\ldots,\mathbf v_j)$. Deduza a desigualdade de Weyl $|\lambda_j(\mathbf A+\mathbf E)-\lambda_j(\mathbf A)|\le\|\mathbf E\|_2$ para todo $j$, que estende o item (c) a todos os autovalores.
   :exlabel:`ex_mdl-eigendecomposition-computed-eigenvalue-accuracy`

<!--en:cb98fd12-->
1. [code] **Picos acima do corpo principal.** ● A :numref:`subsec_mdl-sample-covariance-mp` trata o corpo de Marchenko–Pastur como a faixa dos autovalores de puro ruído. Suponha que os dados contenham uma direção real: as $n$ amostras têm coordenadas gaussianas independentes de variância $1$, exceto a primeira coordenada, cuja variância é $1+\beta$. Para $n\to\infty$ com $c=d/n$ fixo, :citet:`Baik.Silverstein.2006` mostram que o maior autovalor de $\mathbf{C}=\tfrac1n\mathbf{X}^\top\mathbf{X}$ converge para

   $$
   \lambda_{\max}\to\begin{cases}(1+\sqrt c)^2, & \beta\le\sqrt c,\\
   (1+\beta)\left(1+c/\beta\right), & \beta>\sqrt c.\end{cases}
   $$

    1. Para $n=2000$ e $d=500$, calcule o maior autovalor de $\mathbf{C}$ para $\beta\in\{0,0.3,0.5,0.7,1,2\}$, fazendo a média sobre cinco sorteios, e compare com a previsão.
    1. Fixe $d=500$ e $\beta=0.4$. Use a fórmula para encontrar o tamanho amostral $n$ acima do qual o maior autovalor deixa o corpo principal. Em seguida, aumente o número de amostras percorrendo $n\in\{500,1000,2000,4000,8000\}$ e compare o maior autovalor com a borda do corpo principal, com a previsão e com o maior autovalor para $\beta=0$ no mesmo $n$. Por que é difícil enxergar a separação em $n=4000$?
    1. Um praticante mantém os componentes principais cujos autovalores superam a borda do corpo principal. Quão grande deve ser a variância de uma direção em $c=1/4$ para que ela seja mantida? Quantas amostras por dimensão são necessárias para detectar uma direção cuja variância supera as demais em $10\%$?
   :exlabel:`ex_mdl-eigendecomposition-spiked-covariance`

<!--en:74216e99-->
[Discussões](https://d2l.discourse.group/t/411)

<!--en:91071da4-->
[Discussões](https://d2l.discourse.group/t/1086)

<!--en:d25e7816-->
[Discussões](https://d2l.discourse.group/t/1087)

<!--en:d25e7816-2-->
[Discussões](https://d2l.discourse.group/t/1087)

<!--en:0ad021f7-->
Decomposições em Autovalores<br>**autovetores · diagonalização e potências matriciais · espectros defeituosos e complexos · teorema espectral · formas quadráticas**

<!--en:07e092c7-->
::: {.slide title="Aplicação Repetida de uma Matriz: Onde P⁵⁰ Vai Parar?"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:51515f10-->
- **Transformações lineares iteradas em ML:** redes lineares profundas aplicam $\mathbf{W}^{50}\mathbf{x}$, a descida de gradiente em uma quadrática atualiza erros por $(\mathbf{I} - \eta\mathbf{H})^k$ e cadeias de Markov iteram matrizes de transição $\mathbf{p}_{k+1} = \mathbf{P}\mathbf{p}_k$.

<!--en:b931c8b8-->
- **Navegadora aleatória em duas páginas:** da página 1, clica para a página 1 ou 2 com probabilidade $1/2$ cada; da página 2, retorna para 1 com probabilidade $1/4$ ou permanece com $3/4$:
  $$\mathbf{P} = \begin{bmatrix}1/2 & 1/4 \\ 1/2 & 3/4\end{bmatrix}$$

<!--en:a5bc4ceb-->
- **Estabilização rápida:** partindo de $\mathbf{p}_0 = (1, 0)$, as iteradas avançam $(0.5, 0.5)$ $\to$ $(0.375, 0.625)$ $\to$ $(0.344, 0.656)$. Os autovetores explicam tanto o limite quanto a taxa exata de convergência.

<!--en:d1b9821f-->
::: {.slide title="Autovetores: Direções Que uma Matriz Apenas Estica"}

<!--en:55623f5d-->
[Definição Central]{.kicker}

<!--en:16d1c86a-->
- **Equação de autopar ($\mathbf{v} \neq \mathbf{0}$):** um vetor não nulo $\mathbf{v}$ é um *autovetor* de $\mathbf{A}$ com *autovalor* $\lambda$ se $\mathbf{A}$ atua sobre $\mathbf{v}$ como pura multiplicação por escalar:
  $$\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$$

<!--en:5700a82a-->
- **Autopares da matriz da navegadora:** $\mathbf{P}(1, 2) = 1\cdot(1, 2)$ (direção estacionária, $\lambda_1 = 1$) e $\mathbf{P}(1, -1) = \tfrac{1}{4}(1, -1)$ (direção de erro decrescente, $\lambda_2 = 1/4$).

<!--en:66b1f7ef-->
- **Direções sem rotação vs. eixos de maior estiramento:** os autovetores marcam direções que *não sofrem rotação*; eles se alinham aos eixos da elipse do círculo unitário transformado em matrizes simétricas, mas não em matrizes gerais.

<!--en:fc67d781-->
::: {.slide title="Encontrando Autovalores via det(A − λI) = 0"}

<!--en:a7d96a6e-->
[Polinômio Característico]{.kicker}

<!--en:9220199f-->
- **Condição de singularidade:** reescrever $\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$ como $(\mathbf{A} - \lambda\mathbf{I})\mathbf{v} = \mathbf{0}$ mostra que existe um autovetor não nulo $\mathbf{v}$ se e somente se $\mathbf{A} - \lambda\mathbf{I}$ é singular:
  $$p(\lambda) = \det(\mathbf{A} - \lambda\mathbf{I}) = 0$$

<!--en:9ed3f91b-->
- **Exemplo resolvido da matriz $2 \times 2$ da navegadora:** $\det(\mathbf{P} - \lambda\mathbf{I}) = (\tfrac{1}{2}-\lambda)(\tfrac{3}{4}-\lambda) - \tfrac{1}{8} = \lambda^2 - \tfrac{5}{4}\lambda + \tfrac{1}{4} = (\lambda - 1)(\lambda - \tfrac{1}{4})$, dando raízes $\lambda_1 = 1$ e $\lambda_2 = 1/4$.

<!--en:7a873051-->
- **Resolvendo para os autoespaços:** substituir $\lambda_1 = 1$ em $(\mathbf{P} - \mathbf{I})\mathbf{v} = \mathbf{0}$ dá $-\tfrac{1}{2}v_1 + \tfrac{1}{4}v_2 = 0 \implies \mathbf{v}_1 = (1, 2)$; substituir $\lambda_2 = 1/4$ dá $\tfrac{1}{4}v_1 + \tfrac{1}{4}v_2 = 0 \implies \mathbf{v}_2 = (1, -1)$.

<!--en:5c8470bc-->
::: {.slide title="Como as Bibliotecas Calculam Autovalores na Prática"}

<!--en:6b28b2b8-->
[Resolvedores Numéricos de Autovalores]{.kicker}

<!--en:dc9d14ac-->
- **Nunca resolva $p(\lambda) = 0$ diretamente:** para $n \ge 5$, não existe fórmula fechada por radicais, e as raízes polinomiais são catastroficamente sensíveis ao arredondamento dos coeficientes.

<!--en:827cdce7-->
- **Similaridade ortogonal iterativa (QR / Schur):** os resolvedores aplicam $\mathbf{A}_{k+1} = \mathbf{Q}_k^\top\mathbf{A}_k\mathbf{Q}_k$ para zerar elementos fora da diagonal preservando os autovalores.

<!--en:b023b24c-->
- **Leitura triangular:** uma vez triangular superior, $\det(\mathbf{U} - \lambda\mathbf{I}) = \prod_i (u_{ii} - \lambda)$ exibe todos os autovalores na diagonal.

<!--en:91f67ff8-->
::: {.slide title="A Diagonalização Transforma Potências Matriciais em Escalares"}

<!--en:68039e91-->
[Diagonalização]{.kicker}

<!--en:75bae96a-->
- **Fatoração na autobase ($\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1}$):** empilhar $n$ autovetores independentes em $\mathbf{V}$ produz $\mathbf{A}\mathbf{V} = \mathbf{V}\boldsymbol{\Lambda}$.

<!--en:b4aabba2-->
- **Potências telescópicas:** os produtos internos $\mathbf{V}^{-1}\mathbf{V} = \mathbf{I}$ cancelam-se em $\mathbf{A}^k = \mathbf{V}\boldsymbol{\Lambda}^k\mathbf{V}^{-1}$, logo $\mathbf{A}^k\mathbf{x} = \sum_{i=1}^n c_i\lambda_i^k\mathbf{v}_i$ ($\mathbf{c} = \mathbf{V}^{-1}\mathbf{x}$).

<!--en:c67927b8-->
- **Forma fechada da navegadora:** $\mathbf{p}_k = \tfrac{1}{3}(1, 2) + \tfrac{2}{3}(\tfrac{1}{4})^k(1, -1) \to (1/3, 2/3)$, com o erro dividido por $4$ a cada clique.

<!--en:dd43fd2c-->
::: {.slide title="Verificando a Expansão em Autovetores em Forma Fechada"}

<!--en:5efedb90-->
[Diagonalização em Código]{.kicker}

<!--en:4b09123a-->
Cinquenta multiplicações matriciais $\mathbf{P}^{50}\mathbf{p}_0$ e a fórmula de potências escalares $\sum_i c_i \lambda_i^{50}\mathbf{v}_i$ coincidem até a precisão de máquina, com erros consecutivos divididos por $4$ a cada passo:

<!--en:e940118e-->
**Funções matriciais gerais:** exatamente a mesma receita na autobase define inversas matriciais $\mathbf{A}^{-1} = \mathbf{V}\boldsymbol{\Lambda}^{-1}\mathbf{V}^{-1}$ (quando todos os $\lambda_i \neq 0$) e exponenciais matriciais $e^{\mathbf{A}t} = \mathbf{V}e^{\boldsymbol{\Lambda}t}\mathbf{V}^{-1}$ para equações diferenciais em tempo contínuo $\dot{\mathbf{x}} = \mathbf{A}\mathbf{x}$.

<!--en:e9430aeb-->
::: {.slide title="Invariantes de Similaridade: Traço e Determinante"}

<!--en:4aaadf4b-->
[Similaridade e Invariantes]{.kicker}

<!--en:df7b6c5b-->
- **Independência de base:** matrizes similares $\mathbf{A}' = \mathbf{B}\mathbf{A}\mathbf{B}^{-1}$ compartilham exatamente o mesmo polinômio característico $\det(\mathbf{A} - \lambda\mathbf{I}) = \prod_{i=1}^n (\lambda_i - \lambda)$.

<!--en:a9366444-->
- **Identidades do traço e do determinante:** $\operatorname{tr}\mathbf{A} = \sum_{i=1}^n \lambda_i$ e $\det\mathbf{A} = \prod_{i=1}^n \lambda_i$ valem para toda matriz quadrada.

<!--en:4ec40e25-->
- **Atalho $2 \times 2$:** $p(\lambda) = \lambda^2 - (\operatorname{tr}\mathbf{A})\lambda + \det\mathbf{A} = 0$.

<!--en:57c0eb7c-->
::: {.slide title="Autovalores Distintos Garantem Independência"}

<!--en:9852fda4-->
[Multiplicidade e Diagonalizabilidade]{.kicker}

<!--en:7aac4cfe-->
- **Autovalores distintos $\implies$ autovetores independentes:** a demonstração por dependência mínima aplicando $\mathbf{A} - \lambda_m\mathbf{I}$ mostra que $n$ autovalores distintos sempre diagonalizam $\mathbf{A}$.

<!--en:76573358-->
- **Cota de multiplicidade ($1 \le g(\lambda) \le a(\lambda)$):** a multiplicidade geométrica $g(\lambda) = \dim\ker(\mathbf{A} - \lambda\mathbf{I})$ nunca excede a multiplicidade da raiz $a(\lambda)$.

<!--en:989bd8ce-->
- **Critério de diagonalizabilidade:** $\mathbf{A}$ é diagonalizável sobre $\mathbb{C}$ se e somente se $g(\lambda) = a(\lambda)$ para todo autovalor $\lambda$.

<!--en:6da75ed7-->
::: {.slide title="Matrizes Defeituosas: o Cisalhamento Não Tem Autobase"}

<!--en:230650df-->
[Quando a Diagonalização Falha]{.kicker}

<!--en:4f08bac6-->
- **Raiz repetida ($\lambda = 1$ duas vezes):** para o cisalhamento horizontal $\mathbf{T} = \left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$, $\det(\mathbf{T} - \lambda\mathbf{I}) = (1 - \lambda)^2 = 0$, logo a multiplicidade algébrica é $a(1) = 2$.

<!--en:78bf7c71-->
- **Autodireção única ($g(1) = 1$):** resolver $(\mathbf{T} - \mathbf{I})\mathbf{v} = \left(\begin{smallmatrix}0&1\\0&0\end{smallmatrix}\right)\mathbf{v} = \mathbf{0}$ força $v_2 = 0$, restando apenas o eixo horizontal $\operatorname{span}\{(1, 0)\}$.

<!--en:d8a2e493-->
- **Deriva linear sob potências:** como $g(1) < a(1)$, $\mathbf{T}$ é *defeituosa*; suas potências $\mathbf{T}^k = \left(\begin{smallmatrix}1&k\\0&1\end{smallmatrix}\right)$ crescem linearmente em $k$, embora $\lambda = 1$.

<!--en:227feb56-->
::: {.slide title="Blocos de Jordan Multiplicam λᵏ por um Polinômio em k"}

<!--en:0f2d91f9-->
[Forma Normal de Jordan]{.kicker}

<!--en:abd93422-->
- **Bloco de Jordan ($\mathbf{J}_m(\lambda) = \lambda\mathbf{I} + \mathbf{N}$):** o deslocamento nilpotente $\mathbf{N}^m = \mathbf{0}$ produz $\mathbf{J}_2(\lambda)^k = \lambda^k\mathbf{I} + k\lambda^{k-1}\mathbf{N}$.

<!--en:cd5fe572-->
- **Amplificação transitória:** em $\lambda = 0.99$, $k(0.99)^{k-1}$ sobe até $37.0$ em $k = 100$ antes de decair.

<!--en:123cc1fe-->
::: {.slide title="Blocos de Jordan Multiplicam λᵏ por um Polinômio em k (cont.)"}

<!--en:0f2d91f9-2-->
[Forma Normal de Jordan]{.kicker}

<!--en:b8d52b9d-->
::: {.slide title="Autovalores Complexos Codificam Rotação Mais Escala"}

<!--en:7a8e3bc2-->
[Espectros Complexos em Matrizes Reais]{.kicker}

<!--en:98e9804b-->
- **Plano invariante real:** separar $\mathbf{A}(\mathbf{u} + i\mathbf{v}) = (a + ib)(\mathbf{u} + i\mathbf{v})$ em partes real e imaginária produz $\mathbf{B}^{-1}\mathbf{A}\mathbf{B} = r\mathbf{R}_\theta$ na base $\mathbf{B} = [\mathbf{v}\;\;\mathbf{u}]$.

<!--en:7ad9bf2b-->
- **Módulo e ângulo:** reescala por $r = \sqrt{a^2 + b^2}$ e rotaciona por $\theta = \arg(a + ib)$.

<!--en:c1f34002-->
- **Matriz recorrente $\mathbf{A} = \left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$:** $\lambda = 2 \pm i = \sqrt{5}\,e^{\pm i\,26.6^\circ}$.

<!--en:1da9503e-->
::: {.slide title="Espirais Elípticas da Matriz Recorrente A"}

<!--en:241031c3-->
[Espectros Complexos em Código]{.kicker}

<!--en:001bb5f3-->
Extrair as partes real e imaginária do autovetor complexo transforma $\mathbf{A}$ exatamente no bloco $\left(\begin{smallmatrix}2&-1\\1&2\end{smallmatrix}\right)$, enquanto nas coordenadas padrão as razões de norma por passo não são uniformes:

<!--en:a23ab865-->
::: {.slide title="Espirais Elípticas da Matriz Recorrente A (cont.)"}

<!--en:241031c3-2-->
[Espectros Complexos em Código]{.kicker}

<!--en:23094045-->
**Por que as razões por passo oscilam entre $1.4$ e $3.5$:** a rotação–escala só é uniforme na base não ortogonal $(\mathbf{v}, \mathbf{u})$; nas coordenadas padrão, as iteradas espiralam ao longo de elipses inclinadas cuja taxa média geométrica de crescimento converge para $\sqrt{5} \approx 2.236$.

<!--en:ae095b18-->
::: {.slide title="Três Comportamentos Elementares de Matrizes Quadradas Reais"}

<!--en:52fed4ce-->
[Síntese da Forma Real de Jordan]{.kicker}

<!--en:a5f7d86b-->
- **1. Autovalores reais distintos:** escala exponencial pura $\lambda_i^k$ ao longo de eixos reais (navegadora $\mathbf{P}$, simétrica $\mathbf{S}$).

<!--en:8d9b3577-->
- **2. Bloco de Jordan defeituoso:** deriva ou crescimento transitório polinomial vezes exponencial $k\lambda^{k-1}$ (cisalhamento $\mathbf{T}$, $\mathbf{J}_2(0.99)$).

<!--en:366a9ee5-->
- **3. Par complexo conjugado:** rotação–escala $r^k\mathbf{R}_{k\theta}$ em um plano invariante 2D (matriz recorrente $\mathbf{A}$).

<!--en:31c29a8e-->
::: {.slide title="O Teorema Espectral para Matrizes Simétricas Reais"}

<!--en:c572779f-->
[Matrizes Simétricas]{.kicker}

<!--en:934f22cc-->
- **Teorema espectral ($\mathbf{A} = \mathbf{A}^\top \implies \mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top$):** autovalores reais $\boldsymbol{\Lambda}$ e autovetores ortonormais $\mathbf{V}^\top\mathbf{V} = \mathbf{I}$.

<!--en:2831ea0a-->
- **Parte (i) — $\lambda$ real:** $\lambda\|\mathbf{v}\|^2 = \mathbf{v}^*\mathbf{A}\mathbf{v} = \bar{\lambda}\|\mathbf{v}\|^2 \implies \lambda \in \mathbb{R}$.

<!--en:c65b9c45-->
- **Parte (ii) — $\mathbf{v}_i$ ortogonais:** $(\lambda - \mu)\mathbf{u}^\top\mathbf{v} = 0 \implies \mathbf{u} \perp \mathbf{v}$ para $\lambda \neq \mu$.

<!--en:15632d1d-->
::: {.slide title="Demonstração por Indução e Geometria do Teorema Espectral"}

<!--en:c572779f-2-->
[Matrizes Simétricas]{.kicker}

<!--en:061efea5-->
- **Demonstração da parte (iii) — indução no complemento ortogonal:** dado um autovetor unitário $\mathbf{v}_1$ de $\mathbf{A}$, a simetria mantém invariante o subespaço $(n-1)$-dimensional $U = \mathbf{v}_1^\perp$, pois $\mathbf{x} \perp \mathbf{v}_1 \implies (\mathbf{A}\mathbf{x})^\top\mathbf{v}_1 = \mathbf{x}^\top(\mathbf{A}\mathbf{v}_1) = \lambda_1(\mathbf{x}^\top\mathbf{v}_1) = 0$.

<!--en:dc98e144-->
- **Restringindo a $U$:** escolher uma base ortonormal $\mathbf{Q} \in \mathbb{R}^{n \times (n-1)}$ de $U$ produz uma matriz simétrica menor $(n-1) \times (n-1)$, $\mathbf{C} = \mathbf{Q}^\top\mathbf{A}\mathbf{Q}$, cuja autobase ortonormal completa $\mathbf{V} = [\mathbf{v}_1\;\;\mathbf{Q}\mathbf{V}']$.

<!--en:3a880094-->
- **Geometria rotacionar–escalar–rotacionar:** como $\mathbf{V}^{-1} = \mathbf{V}^\top$, aplicar uma matriz simétrica $\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top$ simplesmente rotaciona os autoeixos ortonormais para os eixos padrão ($\mathbf{V}^\top$), estica cada eixo por $\lambda_i$ ($\boldsymbol{\Lambda}$) e rotaciona de volta ($\mathbf{V}$).

<!--en:de6b2b71-->
- **Matriz simétrica resolvida $\mathbf{S} = \left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$:** os autovetores unitários $(1, 1)/\sqrt{2}$ ($\lambda_1 = 3$) e $(1, -1)/\sqrt{2}$ ($\lambda_2 = 1$) são mutuamente ortogonais, alinhando-se diretamente aos semieixos da elipse de saída.

<!--en:328c3b8e-->
::: {.slide title="Formas Quadráticas e Definição Positiva"}

<!--en:12555027-->
[Formas Quadráticas]{.kicker}

<!--en:38094e0a-->
- **Soma de quadrados em autocoordenadas:** substituir $\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top$ e $\mathbf{y} = \mathbf{V}^\top\mathbf{x}$ desacopla qualquer forma quadrática simétrica:
  $$\mathbf{x}^\top\mathbf{A}\mathbf{x} = \mathbf{y}^\top\boldsymbol{\Lambda}\mathbf{y} = \sum_{i=1}^n \lambda_i\,y_i^2 = \sum_{i=1}^n \lambda_i (\mathbf{v}_i^\top\mathbf{x})^2$$

<!--en:472b6319-->
- **Definição a partir dos sinais dos autovalores:**
  - *Definida positiva* ($\mathbf{A} \succ 0$, tigela): $\mathbf{x}^\top\mathbf{A}\mathbf{x} > 0$ para todo $\mathbf{x} \neq \mathbf{0} \iff$ todos os $\lambda_i > 0$.
  - *Semidefinida positiva* ($\mathbf{A} \succeq 0$, calha): $\mathbf{x}^\top\mathbf{A}\mathbf{x} \ge 0$ para todo $\mathbf{x} \iff$ todos os $\lambda_i \ge 0$.
  - *Indefinida* (sela): autovalores $\lambda_i$ de sinais mistos.

<!--en:bb2fce15-->
::: {.slide title="Matrizes de Gram, Hessianas e Teste de Cholesky"}

<!--en:1e9896d3-->
[Definição Positiva em ML]{.kicker}

<!--en:1337be84-->
- **Onde surgem matrizes PD e PSD em aprendizado profundo:**
  - *Matrizes de Gram e de covariância:* para qualquer $\mathbf{X}$, $\mathbf{x}^\top(\mathbf{X}^\top\mathbf{X})\mathbf{x} = \|\mathbf{X}\mathbf{x}\|^2 \ge 0$, logo $\mathbf{X}^\top\mathbf{X} \succeq 0$, e $\mathbf{X}^\top\mathbf{X} \succ 0 \iff \mathbf{X}$ tem posto coluna completo.
  - *Mínimos locais estritos:* em um ponto crítico $\nabla f(\mathbf{x}^\star) = \mathbf{0}$, uma hessiana PD $\nabla^2 f(\mathbf{x}^\star) \succ 0$ limita inferiormente o termo de Taylor de segunda ordem por $\tfrac{1}{2}\lambda_{\min}\|\boldsymbol{\delta}\|^2 > 0$.
  - *Fatoração de Cholesky ($\mathbf{A} = \mathbf{L}\mathbf{L}^\top$):* testar se existe um fator de Cholesky triangular inferior $\mathbf{L}$ com diagonal positiva é a verificação numérica mais rápida para $\mathbf{A} \succ 0$ e gera gaussianas correlacionadas $\mathbf{L}\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{A})$.

<!--en:ba99387b-->
::: {.slide title="O Quociente de Rayleigh Limita o Estiramento Quadrático"}

<!--en:d2aaf5d0-->
[Caracterização Variacional]{.kicker}

<!--en:89916bcc-->
- **Média convexa dos autovalores:** para $\mathbf{x}$ unitário ($\mathbf{y} = \mathbf{V}^\top\mathbf{x}$), $R(\mathbf{x}) = \frac{\mathbf{x}^\top\mathbf{A}\mathbf{x}}{\mathbf{x}^\top\mathbf{x}} = \sum_{i=1}^n \lambda_i y_i^2 \in [\lambda_{\min}, \lambda_{\max}]$.

<!--en:16caa032-->
- **Estiramento máximo:** em $\mathbf{A}^\top\mathbf{A}$, $\max_{\|\mathbf{x}\|=1}\|\mathbf{A}\mathbf{x}\|^2 = \lambda_{\max}(\mathbf{A}^\top\mathbf{A}) = \|\mathbf{A}\|_2^2$.

<!--en:5a86c1fe-->
- **Limite da descida de gradiente:** em $\tfrac{1}{2}\mathbf{x}^\top\mathbf{A}\mathbf{x}$, $|1 - \eta\lambda_i| < 1$ exige $0 < \eta < 2/\lambda_{\max}$.

<!--en:8604b65e-->
::: {.slide title="Ruído na Covariância Amostral: Lei de Marchenko–Pastur"}

<!--en:05948379-->
[Estatística em Alta Dimensão]{.kicker}

<!--en:23b0ae88-->
- **Corpo de Marchenko–Pastur:** para $n$ amostras de puro ruído em $\mathbb{R}^d$ ($c = d/n$), os autovalores de $\mathbf{C} = \tfrac{1}{n}\mathbf{X}^\top\mathbf{X}$ espalham-se por $[(1 - \sqrt{c})^2, (1 + \sqrt{c})^2]$ ($[0.25, 2.25]$ para $c = 1/4$).

<!--en:96172acd-->
- **Detecção de sinal:** apenas autovalores que escapam acima de $(1 + \sqrt{c})^2$ refletem estrutura genuína nos dados.

<!--en:ccc614e8-->
::: {.slide title="Teste de Conceitos: Autovalores, Potências e Definição"}

<!--en:26a317d8-->
[Teste de Conceitos]{.kicker}

<!--en:097cb772-->
1. **Autovalores a partir do traço e do determinante:** uma matriz $2 \times 2$ tem $\operatorname{tr}\mathbf{A} = 8$ e $\det\mathbf{A} = 15$. Quais são seus autovalores?

<!--en:2ec0b02b-->
2. **Duas formas de testar definição positiva:** sem calcular as raízes de $p(\lambda)$, dê duas demonstrações independentes de que $\mathbf{S} = \left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$ é estritamente definida positiva.

<!--en:0e8baef2-->
3. **Deficiência de posto quando $d > n$:** se você calcular uma matriz de covariância amostral $512 \times 512$ $\mathbf{C}$ a partir de um minilote de $n = 256$ embeddings centralizados, quantos autovalores nulos $\mathbf{C}$ deve ter no mínimo?

<!--en:349c6fac-->
**Respostas:**
**1.** As raízes de $\lambda^2 - 8\lambda + 15 = (\lambda - 3)(\lambda - 5) = 0$, logo $\lambda_1 = 5$ e $\lambda_2 = 3$.
**2.** (i) $\operatorname{tr}\mathbf{S} = 4 > 0$ e $\det\mathbf{S} = 3 > 0$, logo ambos os autovalores reais são positivos; (ii) completar o quadrado fornece $\mathbf{x}^\top\mathbf{S}\mathbf{x} = x_1^2 + x_2^2 + (x_1 + x_2)^2 > 0$ para todo $\mathbf{x} \neq \mathbf{0}$.
**3.** Centralizar $256$ linhas deixa posto no máximo $n - 1 = 255$, de modo que $\mathbf{C}$ tem pelo menos $512 - 255 = 257$ autovalores nulos e não pode ser invertida sem regularização.

<!--en:b878817b-->
::: {.slide title="Resumo: Decomposições em Autovalores"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:4617f689-->
| Conceito | Forma matemática | Propriedade-chave / papel no aprendizado profundo |

<!--en:b33c887e-->
| **Autopar e polinômio** | $\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$, $\det(\mathbf{A} - \lambda\mathbf{I}) = 0$ | Direções invariantes escalonadas por $\lambda$; $\operatorname{tr}\mathbf{A} = \sum_i \lambda_i$ e $\det\mathbf{A} = \prod_i \lambda_i$ |

<!--en:bbd9fc94-->
| **Diagonalização e potências** | $\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1}$, $\mathbf{A}^k\mathbf{x} = \sum_i c_i \lambda_i^k \mathbf{v}_i$ | Existe se e só se $g(\lambda) = a(\lambda)$ para todo $\lambda$; desacopla a dinâmica de $k$ passos em potências escalares |

<!--en:69f87fcb-->
| **Casos defeituoso e complexo** | $\mathbf{J}_2(\lambda)^k = \lambda^k\mathbf{I} + k\lambda^{k-1}\mathbf{N}$, $\lambda = r e^{\pm i\theta}$ | Autovetores faltantes causam crescimento transitório $k\lambda^{k-1}$; pares complexos rotacionam e reescalonam um plano 2D |

<!--en:ce6541e9-->
| **Teorema espectral** | $\mathbf{A} = \mathbf{A}^\top \implies \mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top$ | Toda matriz simétrica real tem autovalores reais e uma autobase ortonormal ($\mathbf{V}^{-1} = \mathbf{V}^\top$) |

<!--en:4ce070cf-->
| **Forma quadrática e Rayleigh** | $\mathbf{x}^\top\mathbf{A}\mathbf{x} = \sum_i \lambda_i y_i^2$, $R(\mathbf{x}) \in [\lambda_{\min}, \lambda_{\max}]$ | $\mathbf{A} \succ 0 \iff$ todos os $\lambda_i > 0$; limita o passo da descida de gradiente a $\eta < 2/\lambda_{\max}$ |

<!--en:f8d35536-->
| **Corpo de Marchenko–Pastur** | $\lambda(\tfrac{1}{n}\mathbf{X}^\top\mathbf{X}) \in [(1-\sqrt{c})^2, (1+\sqrt{c})^2]$ | Autovalores amostrais de puro ruído espalham-se com $c = d/n$; apenas picos acima de $(1+\sqrt{c})^2$ são sinal |
