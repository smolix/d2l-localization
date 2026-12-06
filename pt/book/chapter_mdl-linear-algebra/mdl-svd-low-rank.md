<!--en:7def598f-->
# Decomposição em Valores Singulares e Aproximação de Baixo Posto

<!--en:215fd002-->
Na :numref:`sec_mdl-eigendecompositions`, vimos como a decomposição em autovalores descreve uma matriz quadrada em termos das direções que ela apenas estica, transformando potências de uma matriz em simples potências numéricas. A maioria das matrizes no aprendizado profundo, porém, não é assim. Uma matriz de pesos leva entradas de uma largura a saídas de outra, e uma matriz de dados tem uma linha por exemplo e uma coluna por característica. Nenhuma das duas é aplicada repetidamente à própria saída, e nenhuma precisa ser quadrada. Mesmo quando uma matriz *é* quadrada, os autovalores ainda podem nos deixar na mão. O cisalhamento $\mathbf{T}=\left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$ é *defeituoso*, possuindo uma única direção de autovetor onde o plano precisaria de duas, e na :numref:`sec_mdl-spectra-in-practice` encontramos uma matriz cuja sexta potência estica um vetor dez vezes embora ambos os seus autovalores sejam menores que 1. Precisamos de uma fatoração que exista para *toda* matriz, meça o estiramento diretamente e nos diga quão poucos números bastam para aproximar bem uma matriz grande.

<!--en:20b036c5-->
Uma fotografia concreta torna fácil apreciar esse último requisito. Uma foto em tons de cinza de um gato, de $400\times500$ pixels, é simplesmente uma matriz de 200 000 números. Como qualquer matriz, ela pode ser escrita como uma soma de parcelas de posto um, cada qual formada pelo produto externo de uma única coluna por uma única linha. Notavelmente, apenas vinte parcelas bem escolhidas (18 020 números, ou 9% dos dados originais) reproduzem a fotografia com erro relativo de apenas 8% (:numref:`fig_mdl-la-eckart-young`). Quais vinte parcelas alcançam isso, e será que outras vinte poderiam fazer melhor? Essa mesma pergunta ressurge por todo o aprendizado profundo: ela nos diz de quantos parâmetros precisa um adaptador de ajuste fino para um modelo grande, e quais direções em um conjunto de dados realmente vale a pena manter.

<!--en:ed208837-->
A ideia central é deixar de exigir que uma única base sirva ao mesmo tempo para as entradas e para as saídas. Se permitirmos uma base ortonormal para o espaço de entrada e outra base ortonormal separada para o espaço de saída, então *toda* matriz reduz-se a uma lista de estiramentos independentes não negativos $\sigma_1\ge\sigma_2\ge\cdots\ge0$. A partir dessa única lista podemos ler o posto de uma matriz, sua melhor aproximação de baixo posto, a análise de componentes principais, soluções de mínimos quadrados e quão sensível é um sistema linear a erros de medição. Lembre que a :numref:`sec_linear-algebra` introduziu duas maneiras de medir o tamanho de uma matriz: a norma de Frobenius $\|\mathbf{A}\|_F$ (a raiz quadrada da soma dos quadrados dos elementos) e a norma espectral $\|\mathbf{A}\|_2$ (o maior fator pelo qual $\mathbf{A}$ pode esticar um vetor unitário). Nesta seção, ambas tornam-se funções simples dos valores singulares $\sigma_i$.

<!--en:e200037c-->
Dois resultados principais ancoram o que vem a seguir: a existência da decomposição em valores singulares para qualquer matriz e o teorema de Eckart–Young, que garante que truncar a decomposição fornece a melhor aproximação em qualquer posto. A partir daí, a pseudoinversa e o número de condicionamento decorrem em poucas linhas. A subseção final conecta essas ferramentas ao aprendizado profundo moderno e pode ser pulada em uma primeira leitura. Todos os experimentos numéricos abaixo usam NumPy; ao longo do texto, $\mathbf{T}$ denota a matriz de cisalhamento e $\mathbf{A}$ denota uma matriz geral, salvo menção em contrário.

<!--en:606d4afb-->
## A Decomposição em Valores Singulares

<!--en:77b308ce-->
### A Fatoração e Sua Geometria

<!--en:cbeef8ae-->
Na :numref:`sec_linear-algebra`, vimos que a matriz simétrica $\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$ leva o círculo unitário em uma elipse cujos semieixos estão alinhados aos seus autovetores $(1,1)$ e $(-1,1)$, com semicomprimentos 3 e 1. Notavelmente, uma matriz *não simétrica* também leva o círculo unitário em uma elipse (ou o achata em um segmento de reta se a matriz for singular), como provaremos em breve. A diferença é que as direções ortogonais de entrada que caem sobre os eixos dessa elipse deixam de ser os próprios eixos de saída. Em vez disso, há dois referenciais ortonormais, um para o espaço de entrada e outro para o espaço de saída, e a decomposição em valores singulares explicita ambos.

<!--en:58ba3010-->
**Teorema (decomposição em valores singulares).** *Toda matriz real $m\times n$ $\mathbf{A}$ pode ser escrita como*

<!--en:065d86f6-->
*em que $\mathbf{U}\in\mathbb{R}^{m\times m}$ e $\mathbf{V}\in\mathbb{R}^{n\times n}$ são ortogonais ($\mathbf{U}^\top\mathbf{U}=\mathbf{I}$, $\mathbf{V}^\top\mathbf{V}=\mathbf{I}$) e $\boldsymbol{\Sigma}\in\mathbb{R}^{m\times n}$ é nula exceto pelos elementos não negativos $\sigma_1\ge\sigma_2\ge\cdots\ge\sigma_{\min(m,n)}\ge0$ em sua diagonal principal.* As colunas $\mathbf{v}_i$ de $\mathbf{V}$ são os *vetores singulares direitos*, as colunas $\mathbf{u}_i$ de $\mathbf{U}$ são os *vetores singulares esquerdos*, e os elementos diagonais $\sigma_i$ são os *valores singulares*.

<!--en:5901abc9-->
Em termos geométricos, *toda* matriz, independentemente de sua forma, é simplesmente uma transformação ortogonal, seguida de um estiramento diagonal, seguido de uma segunda transformação ortogonal. Escrever $\mathbf{A}\mathbf{V}=\mathbf{U}\boldsymbol{\Sigma}$ e ler a coluna $i$ explicita a ação uma direção por vez:

<!--en:c94a78ec-->
Cada direção de entrada $\mathbf{v}_i$ é enviada na direção de saída correspondente $\mathbf{u}_i$, esticada por $\sigma_i$; quando $n>m$, as direções extras de entrada $\mathbf{v}_{m+1},\ldots,\mathbf{v}_n$ colapsam em zero. Lendo a :eqref:`eq_mdl-svd` da direita para a esquerda, aplicar $\mathbf{A}$ a um vetor $\mathbf{x}$ desenrola-se em três etapas:

<!--en:63fa7c68-->
1. $\mathbf{V}^\top$ rotaciona a entrada de modo que cada vetor singular direito $\mathbf{v}_i$ alinhe-se ao eixo coordenado $\mathbf{e}_i$;

<!--en:5db33b8b-->
2. $\boldsymbol{\Sigma}$ estica o eixo $i$ por $\sigma_i$ e, quando $m\ne n$, acrescenta coordenadas nulas ou descarta coordenadas excedentes para igualar a dimensão de saída;

<!--en:82aeabb5-->
3. $\mathbf{U}$ rotaciona os eixos esticados de modo que o eixo $i$ aponte ao longo de $\mathbf{u}_i$.

<!--en:5d3fac5f-->
Aqui, “rotação” é uma abreviação conveniente para uma transformação ortogonal, que também pode incluir uma reflexão.

<!--en:ab918194-->
A :numref:`fig_mdl-la-svd-action` ilustra essas três etapas para o cisalhamento $\mathbf{T}$. Seus valores singulares são $\sigma_1=1.618$ e $\sigma_2=0.618$; o primeiro vetor singular direito $\mathbf{v}_1$ aponta a $58.3^\circ$ acima do eixo $x$, enquanto sua direção imagem $\mathbf{u}_1$ aponta a $31.7^\circ$. Como os referenciais de entrada e de saída diferem, $\mathbf{U}\ne\mathbf{V}$. Deduziremos esses valores exatos na :numref:`subsec_mdl-svd-via-ata`.

<!--en:a0bb0486-->
![O cisalhamento $\mathbf{T}=\left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ atuando sobre o círculo unitário, lido da esquerda para a direita: $\mathbf{V}^\top$ gira de $-58.3^\circ$, $\boldsymbol{\Sigma}$ estica por $\varphi=1.618$ ao longo de $x$ e por $1/\varphi=0.618$ ao longo de $y$, e $\mathbf{U}$ gira de $31.7^\circ$. O referencial de entrada $\{\mathbf{v}_i\}$ e o referencial de saída $\{\mathbf{u}_i\}$ são diferentes.](../img/mdl-la-svd-action.svg)

<!--en:23e082e8-->
Em $n$ dimensões, as mesmas três etapas deformam a esfera unitária em um elipsoide cujos semieixos são os vetores $\sigma_i\mathbf{u}_i$. Se apenas $r<n$ das direções de entrada têm valores singulares positivos, as $n-r$ direções restantes colapsam em zero, e a imagem é um elipsoide plano $r$-dimensional contido no espaço gerado por $\mathbf{u}_1,\ldots,\mathbf{u}_r$.

<!--en:7671f562-->
**Formas compacta e reduzida.** Seja $r$ o número de valores singulares positivos (na :numref:`subsec_mdl-svd-subspaces` verificaremos que $r$ é exatamente o posto de $\mathbf{A}$). Toda linha e toda coluna de $\boldsymbol{\Sigma}$ além das primeiras $r$ é nula, de modo que os vetores singulares associados a elas em nada contribuem para o produto. Descartar esses elementos nulos produz a *SVD compacta*, $\mathbf{A}=\mathbf{U}_r\boldsymbol{\Sigma}_r\mathbf{V}_r^\top$, em que $\mathbf{U}_r\in\mathbb{R}^{m\times r}$ e $\mathbf{V}_r\in\mathbb{R}^{n\times r}$ guardam os primeiros $r$ vetores singulares e $\boldsymbol{\Sigma}_r=\operatorname{diag}(\sigma_1,\ldots,\sigma_r)$. Entre as formas completa e compacta situa-se a *SVD reduzida* (thin SVD), a forma enxuta padrão que as bibliotecas numéricas retornam sob pedido, que mantém $\min(m,n)$ colunas em $\mathbf{U}$ e $\mathbf{V}$ e ainda registra eventuais valores singulares nulos quando $r<\min(m,n)$. Para uma matriz $3\times2$ de posto 2, os fatores completos têm formas $3\times3$, $3\times2$ e $2\times2$, ao passo que os fatores reduzidos têm formas $3\times2$, $2\times2$ e $2\times2$ (coincidindo aqui com a SVD compacta porque a matriz tem posto coluna completo). As formas completa e reduzida diferem sempre que a matriz não é quadrada, e as formas reduzida e compacta diferem sempre que ela é deficiente de posto. A :numref:`fig_mdl-la-svd-forms` ilustra uma matriz $6\times4$ de posto 3, na qual as três formas são distintas.

<!--en:3e459e71-->
![Formas dos fatores da SVD de uma matriz $m\times n$ de posto $r$, desenhadas em escala para $m=6$, $n=4$ e $r=3$: (a) completa, (b) reduzida, (c) compacta e (d) a soma diádica de $r$ termos de posto um. Os quadrados preenchidos na diagonal de $\boldsymbol{\Sigma}$ são valores singulares positivos, e o quadrado tracejado é um valor singular nulo. As partes tracejadas de $\mathbf{U}$ e $\mathbf{V}^\top$ multiplicam apenas zeros de $\boldsymbol{\Sigma}$, de modo que cada forma menor descarta parte delas sem alterar o produto.](../img/mdl-la-svd-forms.svg)

<!--en:d0680536-->
**A soma diádica.** Multiplicar a SVD compacta coluna por linha expressa $\mathbf{A}$ como uma soma ponderada de matrizes de posto um, frequentemente chamadas de *díades*:

<!--en:2ecf1d3f-->
Cada termo $\mathbf{u}_i\mathbf{v}_i^\top$ é o produto externo de uma direção de saída por uma direção de entrada, escalonado por seu valor singular, e os termos já vêm ordenados do mais pesado ao mais leve. Para o cisalhamento, $\mathbf{T}=\varphi\,\mathbf{u}_1\mathbf{v}_1^\top+\varphi^{-1}\,\mathbf{u}_2\mathbf{v}_2^\top$, decompondo a matriz em uma parcela de peso $1.618$ e uma segunda de peso $0.618$. Manter apenas as parcelas mais pesadas é a ideia por trás da aproximação de baixo posto na :numref:`subsec_mdl-eckart-young`.

<!--en:6c4b9b93-->
### Existência

<!--en:4670fa6f-->
De onde vêm os $\sigma_i$, $\mathbf{v}_i$ e $\mathbf{u}_i$, e por que as direções de saída deveriam resultar ortonormais? O teorema espectral da :numref:`subsec_mdl-spectral-theorem` garante que toda matriz simétrica possui uma base ortonormal de autovetores com autovalores reais. Podemos aplicá-lo à *matriz de Gram* $\mathbf{A}^\top\mathbf{A}$, a matriz $n\times n$ dos produtos escalares entre as colunas de $\mathbf{A}$. Essa matriz é simétrica e semidefinida positiva (:numref:`subsec_mdl-psd`) porque $\mathbf{x}^\top\mathbf{A}^\top\mathbf{A}\mathbf{x}=\|\mathbf{A}\mathbf{x}\|^2\ge0$ para todo vetor $\mathbf{x}$.

<!--en:7a0e69fe-->
**Demonstração da :eqref:`eq_mdl-svd` (existência).** Pelo teorema espectral, $\mathbf{A}^\top\mathbf{A}$ possui uma base ortonormal de autovetores $\mathbf{v}_1,\ldots,\mathbf{v}_n$ com autovalores $\lambda_1\ge\cdots\ge\lambda_n$. Todo autovalor é não negativo porque $\lambda_i=\mathbf{v}_i^\top\mathbf{A}^\top\mathbf{A}\mathbf{v}_i=\|\mathbf{A}\mathbf{v}_i\|^2$. Defina

<!--en:41a4e115-->
Assim, os valores singulares são as raízes quadradas dos autovalores da matriz de Gram, e $r$ conta os positivos. Para cada $i\le r$, defina $\mathbf{u}_i = \mathbf{A}\mathbf{v}_i/\sigma_i$. A verificação crucial é que esses vetores transportados pela transformação resultam automaticamente ortonormais, o que decorre de $\mathbf{v}_j$ ser autovetor de $\mathbf{A}^\top\mathbf{A}$ e de os $\mathbf{v}_i$ serem ortonormais:

<!--en:0ec35a98-->
A ortonormalidade do referencial de entrada transmite-se, portanto, diretamente por $\mathbf{A}^\top\mathbf{A}$ ao referencial de saída. Em seguida verificamos as dimensões. Como os $r$ vetores ortonormais $\mathbf{u}_1,\ldots,\mathbf{u}_r$ pertencem a $\mathbb{R}^m$, temos $r\le m$, e como há $n$ autovalores ao todo, $r\le n$; logo $r\le\min(m,n)$, e $\lambda_i=0$ para todo $i>r$. Complete $\mathbf{u}_1,\ldots,\mathbf{u}_r$ a uma base ortonormal $\mathbf{u}_1,\ldots,\mathbf{u}_m$ de $\mathbb{R}^m$ (por exemplo, aplicando Gram–Schmidt a qualquer extensão). Para $r<i\le n$, $\|\mathbf{A}\mathbf{v}_i\|^2=\lambda_i=0$, logo $\mathbf{A}\mathbf{v}_i=\mathbf{0}$. Comparando $\mathbf{A}\mathbf{V}$ com $\mathbf{U}\boldsymbol{\Sigma}$ coluna por coluna, a coluna $i$ de $\mathbf{U}\boldsymbol{\Sigma}$ é $\sigma_i\mathbf{u}_i$ para $i\le\min(m,n)$ (que se anula quando $i>r$) e $\mathbf{0}$ para $i>m$ (onde $\boldsymbol{\Sigma}$ não tem elemento diagonal). Em todos os casos, a coluna $i$ de $\mathbf{A}\mathbf{V}$ coincide com a coluna $i$ de $\mathbf{U}\boldsymbol{\Sigma}$. Portanto, $\mathbf{A}\mathbf{V}=\mathbf{U}\boldsymbol{\Sigma}$, e multiplicar à direita por $\mathbf{V}^\top=\mathbf{V}^{-1}$ produz $\mathbf{A}=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$. $\blacksquare$

<!--en:9d92fdeb-->
Essa demonstração também fornece uma receita: diagonalize a matriz simétrica $\mathbf{A}^\top\mathbf{A}$, extraia as raízes quadradas para obter os valores singulares e aplique $\mathbf{A}$ aos autovetores para obter os vetores singulares esquerdos.

<!--en:44f04639-->
Calculemos o cisalhamento à mão para ver cada etapa em ação. Para $\mathbf{T}=\left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$, a matriz de Gram é $\mathbf{T}^\top\mathbf{T}=\left(\begin{smallmatrix}1&1\\1&2\end{smallmatrix}\right)$. Ela tem traço 3 e determinante 1, de modo que seu polinômio característico é $\lambda^2-3\lambda+1$, fornecendo os autovalores $(3\pm\sqrt5)/2$. Introduzindo a razão áurea $\varphi=(1+\sqrt5)/2$, que satisfaz $\varphi^2=\varphi+1$, esses autovalores simplificam-se de forma elegante para $\varphi^2$ e $\varphi^{-2}$. Os valores singulares são, portanto, $\sigma_1=\varphi\approx1.618$ e $\sigma_2=1/\varphi\approx0.618$, e seu produto vale $1=|\det\mathbf{T}|$.

<!--en:d8f7618b-->
Agora encontramos os vetores singulares. Para o primeiro vetor singular direito $(x,y)$, a primeira linha de $(\mathbf{T}^\top\mathbf{T}-\varphi^2\mathbf{I})(x,y)=\mathbf{0}$ escreve-se $(1-\varphi^2)x+y=0$; usar $\varphi^2-1=\varphi$ dá $y=\varphi x$, logo $\mathbf{v}_1\propto(1,\varphi)$. Aplicar $\mathbf{T}$ produz $\mathbf{T}(1,\varphi)=(1+\varphi,\varphi)=\varphi\,(\varphi,1)$, de modo que $\mathbf{u}_1\propto(\varphi,1)$. Ambos os vetores têm comprimento $\sqrt{1+\varphi^2}=\sqrt{\varphi+2}$, fornecendo $\mathbf{v}_1\approx(0.526,0.851)$ no ângulo $\arctan\varphi=58.3^\circ$ e $\mathbf{u}_1\approx(0.851,0.526)$ a $31.7^\circ$. O segundo par segue por ortogonalidade, $\mathbf{v}_2=(-\varphi,1)/\sqrt{\varphi+2}$ e $\mathbf{u}_2=(-1,\varphi)/\sqrt{\varphi+2}$, e de fato $\mathbf{T}\mathbf{v}_2=(1-\varphi,1)/\sqrt{\varphi+2}=\varphi^{-1}\mathbf{u}_2$, já que $(1-\varphi)\varphi=-1$. Tanto $\mathbf{V}$ quanto $\mathbf{U}$ são rotações $\mathbf{R}_\theta=\left(\begin{smallmatrix}\cos\theta&-\sin\theta\\\sin\theta&\cos\theta\end{smallmatrix}\right)$, de modo que o cisalhamento fatora-se como

<!--en:47393a35-->
Geometricamente, o cisalhamento gira o plano de $-58.3^\circ$, estica-o por $1.618$ ao longo do eixo $x$ e por $0.618$ ao longo do eixo $y$, e gira-o de volta por apenas $31.7^\circ$. Os dois ângulos somam $90^\circ$ porque $\mathbf{u}_1$ é simplesmente $\mathbf{v}_1$ com suas coordenadas trocadas, refletindo a simetria $\mathbf{T}^\top=\mathbf{J}\mathbf{T}\mathbf{J}$ para a matriz de permutação $\mathbf{J}=\left(\begin{smallmatrix}0&1\\1&0\end{smallmatrix}\right)$.

<!--en:36678fdf-->
Será que `np.linalg.svd` do NumPy concorda com nosso cálculo à mão? Como os vetores singulares são determinados apenas a menos de sinal (:numref:`subsec_mdl-svd-uniqueness`), a célula abaixo armazena o cisalhamento em `A` e começa fixando os sinais de modo que $\mathbf{u}_1$ fique no primeiro quadrante e $\mathbf{U}$ seja uma rotação própria.

<!--en:1e2c6b65-->
Coincide exatamente: a biblioteca retorna $\varphi$ e $1/\varphi$ juntamente com as duas rotações da :eqref:`eq_mdl-shear-svd`.

<!--en:88c7593a-->
A mesma construção funciona sem alteração para uma matriz retangular. Considere a matriz $3\times2$ de linhas $(3,1)$, $(1,3)$ e $(0,2)$. Sua matriz de Gram é $\left(\begin{smallmatrix}10&6\\6&14\end{smallmatrix}\right)$, com autovalores $12\pm\sqrt{40}$. A próxima célula executa diretamente as três etapas da demonstração (autovetores de $\mathbf{A}^\top\mathbf{A}$, raízes quadradas e $\mathbf{u}_i=\mathbf{A}\mathbf{v}_i/\sigma_i$) e compara o resultado com `np.linalg.svd`.

<!--en:7c62d6a9-->
Ambos os caminhos produzem $\sigma_1=\sqrt{12+\sqrt{40}}\approx4.281$ e $\sigma_2=\sqrt{12-\sqrt{40}}\approx2.382$. Como prometia a demonstração, os vetores transportados $\mathbf{u}_i$ saem ortonormais, e tanto $\mathbf{U}$ quanto $\mathbf{V}$ concordam com a saída da biblioteca a menos de sinal.

<!--en:a244dc02-->
### Unicidade e o Maior Estiramento

<!--en:a52a07e5-->
A SVD de uma matriz é única? Os *valores* singulares são sempre únicos, pois são as raízes quadradas dos autovalores de $\mathbf{A}^\top\mathbf{A}$, que $\mathbf{A}$ determina por completo. Os *vetores* singulares, em contrapartida, admitem três tipos de liberdade:

<!--en:ceb306e0-->
* Para um $\sigma_i>0$ simples (não repetido), a única escolha é uma inversão conjunta de sinal $(\mathbf{u}_i,\mathbf{v}_i)\to(-\mathbf{u}_i,-\mathbf{v}_i)$. Os dois vetores precisam inverter o sinal juntos, pois inverter apenas um lado violaria $\mathbf{A}\mathbf{v}_i=\sigma_i\mathbf{u}_i$.

<!--en:9390dce3-->
* Para um valor singular repetido $\sigma>0$ com conjunto de índices $\mathcal{I}$, as colunas $\mathbf{V}_{\mathcal I}$ podem ser rotacionadas por qualquer matriz ortogonal $\mathbf{Q}$ de tamanho compatível, tornando-se $\mathbf{V}_{\mathcal I}\mathbf{Q}$, desde que $\mathbf{U}_{\mathcal I}$ seja rotacionada pela *mesma* $\mathbf{Q}$ para preservar $\mathbf{U}_{\mathcal I}=\mathbf{A}\mathbf{V}_{\mathcal I}/\sigma$.

<!--en:e4ef4b12-->
* Para $\sigma=0$, os vetores do espaço nulo $\mathbf{v}_{r+1},\ldots,\mathbf{v}_n$ e os vetores do espaço nulo esquerdo $\mathbf{u}_{r+1},\ldots,\mathbf{u}_m$ podem ser rotacionados de forma completamente independente, já que não aparecem na soma diádica da :eqref:`eq_mdl-svd-dyadic`.

<!--en:c52651fe-->
Essa liberdade explica por que duas bibliotecas numéricas, ou até a mesma biblioteca em duas máquinas diferentes, podem retornar sinais opostos para os vetores singulares, e por que nossas células de código fixam uma convenção de sinal antes de imprimir os vetores.

<!--en:96cb4a17-->
Além de fatorar $\mathbf{A}$, o maior valor singular tem um significado geométrico direto: é o maior fator pelo qual $\mathbf{A}$ consegue esticar qualquer vetor unitário,

<!--en:544416cb-->
Isso decorre imediatamente da proposição de Rayleigh da :numref:`subsec_mdl-rayleigh`, segundo a qual, sobre vetores unitários $\mathbf{x}$, a forma quadrática $\mathbf{x}^\top\mathbf{S}\mathbf{x}$ de uma matriz simétrica $\mathbf{S}$ é maximizada por seu autovetor dominante com valor igual a seu maior autovalor. Tomando $\mathbf{S}=\mathbf{A}^\top\mathbf{A}$, vemos que $\|\mathbf{A}\mathbf{x}\|^2=\mathbf{x}^\top\mathbf{A}^\top\mathbf{A}\mathbf{x}$ atinge seu máximo em $\mathbf{x}=\mathbf{v}_1$ com valor $\lambda_1=\sigma_1^2$. Assim, $\sigma_1$ é precisamente a norma espectral $\|\mathbf{A}\|_2$ da :numref:`sec_linear-algebra`: para o cisalhamento, nenhum vetor unitário é esticado por mais que $\varphi=1.618$, e $\mathbf{v}_1$ atinge esse estiramento. Os demais valores singulares resolvem o mesmo problema de maximização uma vez excluídos os vetores singulares direitos anteriores, procedimento chamado de *deflação*: $\sigma_k=\max\{\|\mathbf{A}\mathbf{x}\| : \|\mathbf{x}\|=1,\ \mathbf{x}\perp\mathbf{v}_1,\ldots,\mathbf{v}_{k-1}\}$. De fato, o Exercício :exref:`ex_mdl-svd-low-rank-norms-singular-values`a inverte essa lógica e constrói toda a SVD apenas a partir do estiramento máximo, sem invocar o teorema espectral.

<!--en:f6f86406-->
### Valores Singulares e Autovalores

<!--en:4d90fcfb-->
Como os valores singulares se relacionam com os autovalores? Substituir a :eqref:`eq_mdl-svd` nas duas matrizes de Gram e usar $\mathbf{U}^\top\mathbf{U}=\mathbf{I}$ e $\mathbf{V}^\top\mathbf{V}=\mathbf{I}$ fornece

<!--en:d41030c0-->
Ambas as expressões são decomposições simétricas em autovalores: os vetores singulares direitos são os autovetores de $\mathbf{A}^\top\mathbf{A}$, os vetores singulares esquerdos são os autovetores de $\mathbf{A}\mathbf{A}^\top$, e os quadrados $\sigma_i^2$ são os autovalores não nulos compartilhados pelas duas matrizes de Gram. Quando $\mathbf{A}$ é simétrica semidefinida positiva, sua SVD e sua decomposição em autovalores coincidem, com $\mathbf{U}=\mathbf{V}$.

<!--en:e2f37a27-->
Para qualquer outra matriz, contudo, as duas decomposições diferem, e é um erro comum supor que os valores singulares sejam iguais aos módulos dos autovalores. Considere a matriz recorrente deste capítulo, $\mathbf{A}=\left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$, cujos autovalores são $2\pm i$, ambos de módulo $\sqrt5\approx2.236$ (:numref:`sec_mdl-eigendecompositions`). Sua matriz de Gram $\mathbf{A}^\top\mathbf{A}=\left(\begin{smallmatrix}2&-1\\-1&13\end{smallmatrix}\right)$ tem traço 15 e determinante 25, produzindo $\sigma_{1,2}^2=(15\pm5\sqrt5)/2$ e, portanto, $\sigma_{1,2}=(5\pm\sqrt5)/2\approx3.618,\,1.382$, longe de $2.236$. Ainda assim, uma identidade limpa conecta as duas listas para toda matriz quadrada:

<!--en:ed9397d1-->
A primeira igualdade vale porque matrizes ortogonais têm determinante $\pm1$, e a segunda porque o determinante é o produto de todos os autovalores. Para uma matriz $2\times2$ com um par conjugado de autovalores de módulo comum $|\lambda|$, isso impõe $|\lambda|=\sqrt{\sigma_1\sigma_2}$; aqui, de fato, $\sqrt{3.618\cdot1.382}=\sqrt5$. A identidade também recupera a interpretação de volume do determinante da :numref:`sec_mdl-linear-maps`: rotações preservam área, de modo que o estiramento diagonal $\boldsymbol{\Sigma}$ responde por toda a variação de área, e nossa matriz recorrente leva o quadrado unitário em um paralelogramo de área $3.618\cdot1.382=5$.

<!--en:94ab5a4e-->
**Calculando a SVD na prática.** Embora nossa demonstração de existência construa a SVD a partir de $\mathbf{A}^\top\mathbf{A}$, as bibliotecas numéricas jamais formam esse produto. Formar $\mathbf{A}^\top\mathbf{A}$ eleva o número de condicionamento ao quadrado (:numref:`subsec_mdl-condition-number`), o que pode apagar pequenos valores singulares em aritmética de ponto flutuante. Em vez disso, as bibliotecas aplicam transformações ortogonais diretamente a $\mathbf{A}$ para reduzi-la à forma bidiagonal (bidiagonalização de Golub–Kahan) e em seguida diagonalizam essa matriz bidiagonal :cite:`Golub.Van-Loan.1996`.

<!--en:a148c0ea-->
### Os Quatro Subespaços Fundamentais

<!--en:739aeb42-->
Quais entradas $\mathbf{A}$ colapsa em zero, e quais saídas ela consegue alcançar? Na :numref:`sec_mdl-linear-maps`, demos a esses conjuntos os nomes de espaço nulo e espaço coluna, e definimos o posto como o número de colunas linearmente independentes. Como $\mathbf{U}$ e $\mathbf{V}$ são invertíveis, multiplicar por elas mantém todas as dimensões inalteradas, de modo que $\operatorname{rank}\mathbf{A}=\operatorname{rank}\boldsymbol{\Sigma}$, que é simplesmente a contagem de elementos diagonais não nulos:

<!--en:37dfcf75-->
Em outras palavras, o posto conta as direções que sobrevivem sem colapsar. Combinada com uma tolerância de arredondamento (abaixo), a contagem dos valores singulares é a maneira numericamente mais confiável de determinar o posto. Ela custa mais do que a eliminação gaussiana, mas é muito mais estável: uma perturbação $\mathbf{E}$, como o erro de arredondamento de ponto flutuante, não desloca nenhum valor singular por mais que $\|\mathbf{E}\|_2$ (desigualdade de Weyl na :numref:`subsec_mdl-eckart-young`). Um salto nítido entre valores singulares grandes e minúsculos é, portanto, digno de confiança.

<!--en:8c328207-->
Melhor ainda, separar os vetores singulares no índice $r$ fornece bases ortonormais explícitas para todos os quatro subespaços fundamentais de $\mathbf{A}$ diretamente a partir da soma diádica da :eqref:`eq_mdl-svd-dyadic`:

<!--en:b076611e-->
* O **espaço coluna** (imagem) de $\mathbf{A}$ é $\operatorname{span}\{\mathbf{u}_1,\ldots,\mathbf{u}_r\}$, pois toda saída $\mathbf{A}\mathbf{x}=\sum_{i\le r}\sigma_i(\mathbf{v}_i^\top\mathbf{x})\mathbf{u}_i$ é combinação linear desses vetores, e cada um deles é atingido via $\mathbf{u}_i=\mathbf{A}(\mathbf{v}_i/\sigma_i)$.

<!--en:0e5550ad-->
* O **espaço nulo** de $\mathbf{A}$ é $\operatorname{span}\{\mathbf{v}_{r+1},\ldots,\mathbf{v}_n\}$, pois pela mesma fórmula $\mathbf{A}\mathbf{x}=\mathbf{0}$ vale se e somente se $\mathbf{v}_i^\top\mathbf{x}=0$ para todo $i\le r$ (os $\mathbf{u}_i$ são independentes e os $\sigma_i$ são positivos), isto é, quando $\mathbf{x}$ é ortogonal a $\mathbf{v}_1,\ldots,\mathbf{v}_r$.

<!--en:fa36ab35-->
* O **espaço linha** (espaço coluna de $\mathbf{A}^\top$) é $\operatorname{span}\{\mathbf{v}_1,\ldots,\mathbf{v}_r\}$ e o **espaço nulo esquerdo** (espaço nulo de $\mathbf{A}^\top$) é $\operatorname{span}\{\mathbf{u}_{r+1},\ldots,\mathbf{u}_m\}$, aplicando os mesmos dois argumentos a $\mathbf{A}^\top=\mathbf{V}\boldsymbol{\Sigma}^\top\mathbf{U}^\top$, que simplesmente troca os papéis dos $\mathbf{u}_i$ e $\mathbf{v}_i$.

<!--en:d299833e-->
Isso oferece um retrato notavelmente limpo de qualquer transformação linear. O espaço de entrada divide-se em duas partes ortogonais: o espaço linha $r$-dimensional e o espaço nulo $(n-r)$-dimensional. Analogamente, o espaço de saída divide-se no espaço coluna $r$-dimensional e no espaço nulo esquerdo $(m-r)$-dimensional. Sobre o espaço linha, $\mathbf{A}$ leva cada $\mathbf{v}_i$ em $\sigma_i\mathbf{u}_i$, estabelecendo uma bijeção sobre o espaço coluna; tudo o que está no espaço nulo é enviado em zero.

<!--en:cfd22fc9-->
Para ver isso no caso não trivial mais simples, considere a matriz singular $\mathbf{B}=\left(\begin{smallmatrix}2&1\\4&2\end{smallmatrix}\right)$ da :numref:`sec_mdl-linear-maps`. Sua matriz de Gram $\left(\begin{smallmatrix}20&10\\10&5\end{smallmatrix}\right)$ tem autovalores 25 e 0, logo $\sigma_1=5$, $\sigma_2=0$ e $r=1$. Os quatro subespaços são as retas geradas por

<!--en:32931c56-->
Aqui o espaço coluna é a reta $y=2x$ ao longo de $\mathbf{u}_1$, e o espaço nulo esquerdo é a reta perpendicular ao longo de $\mathbf{u}_2$. No plano de entrada, o espaço nulo é a reta ao longo de $(1,-2)$, perpendicular à linha $(2,1)$ que gera o espaço linha. A :numref:`fig_mdl-la-svd-subspaces` ilustra a geometria geral; como veremos na :numref:`subsec_mdl-pseudoinverse`, a pseudoinversa simplesmente percorre no sentido inverso a bijeção entre o espaço linha e o espaço coluna.

<!--en:5f330662-->
![Os quatro subespaços fundamentais. $\mathbf{A}$ leva bijetoramente o espaço linha $\operatorname{span}\{\mathbf{v}_1,\dots,\mathbf{v}_r\}$ sobre o espaço coluna $\operatorname{span}\{\mathbf{u}_1,\dots,\mathbf{u}_r\}$ segundo $\mathbf{v}_i\mapsto\sigma_i\mathbf{u}_i$, e envia o espaço nulo em zero. A pseudoinversa $\mathbf{A}^{+}$ (tracejada) inverte a transformação, $\sigma_i\mathbf{u}_i\mapsto\mathbf{v}_i$, e envia o espaço nulo esquerdo em zero.](../img/mdl-la-svd-subspaces.svg)

<!--en:4cc5fccf-->
**Posto numérico.** Em aritmética de ponto flutuante, não se pode contar que uma matriz matematicamente deficiente de posto apresente valores singulares literalmente iguais a zero; o erro de arredondamento costuma deixar valores minúsculos da ordem de $\epsilon_{\text{mach}}\sigma_1$. Na prática, portanto, o posto é decidido com um limiar. A função `np.linalg.matrix_rank` do NumPy conta os valores singulares acima de $\sigma_1\max(m,n)\,\epsilon_{\text{mach}}$, tolerância que escala naturalmente tanto com o maior valor singular quanto com as dimensões da matriz. Vejamos como se parecem na realidade os valores singulares “nulos” de uma matriz $4\times4$ de posto 2.

<!--en:f4dd954c-->
Dois valores singulares são da ordem de um, enquanto os dois restantes são puro ruído de arredondamento: $10^{-15}$ ou menores, bem abaixo da tolerância. O arredondamento pode por acaso deixar um deles exatamente igual a zero, mas raramente faz isso com ambos. Contar zeros exatos informaria, portanto, um posto incorreto, ao passo que o limiar recupera o posto verdadeiro igual a 2.

<!--en:0074b762-->
## Aproximação de Baixo Posto

<!--en:a314113a-->
### Melhor Aproximação de Baixo Posto

<!--en:d86b51f8-->
Podemos agora voltar à fotografia do gato do início da seção: quais vinte parcelas de posto um devemos manter? A soma diádica da :eqref:`eq_mdl-svd-dyadic` já ordena as parcelas de $\mathbf{A}$ da mais pesada à mais leve, de modo que a candidata natural consiste em manter os primeiros $k$ termos. Isso define a *SVD truncada*,

<!--en:aa89522a-->
A matriz $\mathbf{A}_k$ tem posto no máximo $k$, e armazená-la requer apenas $k$ valores singulares, $k$ colunas de comprimento $m$ e $k$ colunas de comprimento $n$, em um total de $k(m+n+1)$ números em vez de $mn$. Para nossa fotografia $400\times500$ com $k=20$, são 18 020 números de um total de 200 000. Duas perguntas surgem de imediato: quão grande é o erro de aproximação, e será que alguma matriz de posto $k$ mais engenhosa conseguiria fazer ainda melhor?

<!--en:93f91be8-->
**Normas matriciais em termos dos valores singulares.** Para medir o erro de aproximação, precisamos de uma norma matricial. A norma de Frobenius da :numref:`sec_linear-algebra`, $\|\mathbf{A}\|_F^2=\sum_{ij}a_{ij}^2$, soma os quadrados dos comprimentos das colunas de $\mathbf{A}$, que são os elementos diagonais de $\mathbf{A}^\top\mathbf{A}$; assim, $\|\mathbf{A}\|_F^2=\operatorname{tr}(\mathbf{A}^\top\mathbf{A})$. Substituindo a SVD e usando a propriedade cíclica do traço (:numref:`sec_mdl-linear-maps`) para passar $\mathbf{V}$ para o outro lado, encontramos

<!--en:66067072-->
A norma de Frobenius é, portanto, a raiz quadrada da soma dos quadrados dos valores singulares, o que nos diz imediatamente que multiplicar de qualquer lado por uma matriz ortogonal nunca a altera. Para o cisalhamento, $1+1+0+1=3=\varphi^2+\varphi^{-2}$. Enquanto isso, a norma espectral é simplesmente o maior valor singular, $\|\mathbf{A}\|_2=\sigma_1$, pela :eqref:`eq_mdl-sigma1-variational`.

<!--en:c18b13f4-->
Com ambas as normas expressas em termos dos valores singulares, podemos enunciar o teorema central de aproximação da álgebra linear.

<!--en:93d32511-->
**Teorema (Eckart–Young–Mirsky).** *Seja $\sigma_i=0$ para $i>r$. Para todo $k\ge0$, o menor erro na norma espectral alcançável por uma matriz de posto no máximo $k$ é*

<!--en:2208ecb1-->
*e o menor erro quadrático de Frobenius é $\min_{\operatorname{rank}\mathbf{B}\le k}\|\mathbf{A}-\mathbf{B}\|_F^2=\sum_{i>k}\sigma_i^2$. Ambos os mínimos são atingidos pela SVD truncada $\mathbf{B}=\mathbf{A}_k$.*

<!--en:d4bf4831-->
Em resumo, nenhuma matriz de posto $k$ consegue superar a SVD truncada em nenhuma das duas normas: a melhor aproximação de posto $k$ erra pelo primeiro valor singular omitido (na norma espectral), ou pela energia combinada de todos os valores singulares omitidos (na norma de Frobenius). Eckart e Young demonstraram o caso de Frobenius :cite:`Eckart.Young.1936`, e Mirsky mais tarde o estendeu a toda norma invariante sob multiplicação ortogonal de ambos os lados :cite:`Mirsky.1960`. Demonstramos primeiro a cota na norma espectral; a cota de Frobenius decorre então de forma limpa de um único ingrediente adicional, a desigualdade de Weyl, que sai diretamente do mesmo argumento.

<!--en:fcfbd92f-->
Antes de escrever a demonstração geral, imagine $n=3$ e $k=1$. Qualquer matriz $\mathbf{B}$ de posto um colapsa todo um plano de entradas em zero, enquanto os dois primeiros vetores singulares direitos de $\mathbf{A}$ geram outro plano. Em $\mathbb{R}^3$, dois planos pela origem precisam interceptar-se em pelo menos uma reta. Ao longo dessa reta, $\mathbf{B}$ produz zero enquanto $\mathbf{A}$ estica todo vetor por pelo menos $\sigma_2$, de modo que $\mathbf{A}-\mathbf{B}$ deve esticar algum vetor unitário por pelo menos $\sigma_2$ (:numref:`fig_mdl-la-svd-dimension-count`). A demonstração a seguir apenas transporta essa contagem de dimensões para $n$ dimensões.

<!--en:c04b9e2f-->
![A contagem de dimensões por trás de Eckart–Young para $n=3$, $k=1$: o plano $\ker\mathbf{B}$ e o plano gerado pelos dois primeiros vetores singulares direitos precisam encontrar-se em uma reta. Sobre essa reta, $\mathbf{B}$ se anula enquanto $\mathbf{A}$ ainda estica por pelo menos $\sigma_2$.](../img/mdl-la-svd-dimension-count.svg)

<!--en:900e34e7-->
**Demonstração (norma espectral).** *Primeiro, o truncamento atinge $\sigma_{k+1}$.* O resíduo $\mathbf{A}-\mathbf{A}_k=\sum_{i>k}\sigma_i\mathbf{u}_i\mathbf{v}_i^\top$ já está na forma de SVD compacta com maior valor singular $\sigma_{k+1}$, logo $\|\mathbf{A}-\mathbf{A}_k\|_2=\sigma_{k+1}$ pela :eqref:`eq_mdl-sigma1-variational`. Analogamente, a :eqref:`eq_mdl-frobenius-singular` fornece $\|\mathbf{A}-\mathbf{A}_k\|_F^2=\sum_{i>k}\sigma_i^2$.

<!--en:7357527d-->
*Segundo, nenhuma matriz de posto no máximo $k$ pode fazer melhor.* Se $k\ge r$, o erro é zero e nada há a demonstrar; suponha, portanto, $k<r$ e seja $\operatorname{rank}\mathbf{B}\le k$. Pelo teorema do posto-nulidade (:numref:`sec_mdl-linear-maps`), o espaço nulo $\mathcal{K}=\ker\mathbf{B}$ tem dimensão pelo menos $n-k$. Enquanto isso, o subespaço gerado $\mathcal{V}=\operatorname{span}\{\mathbf{v}_1,\ldots,\mathbf{v}_{k+1}\}$ pelos $k+1$ primeiros vetores singulares direitos tem dimensão $k+1$. Como essas duas dimensões somam mais do que $n$, os subespaços precisam compartilhar um vetor não nulo:

<!--en:adafd794-->
em que a igualdade é a fórmula de dimensão para dois subespaços e a desigualdade usa $\dim(\mathcal{K}+\mathcal{V})\le n$. (Para verificar a fórmula de dimensão, estenda uma base de $\mathcal{K}\cap\mathcal{V}$ separadamente a uma base de $\mathcal{K}$ e a uma base de $\mathcal{V}$; os vetores combinados são linearmente independentes, geram $\mathcal{K}+\mathcal{V}$ e totalizam $\dim\mathcal{K}+\dim\mathcal{V}-\dim(\mathcal{K}\cap\mathcal{V})$.) Escolha um vetor unitário $\mathbf{x}\in\mathcal{K}\cap\mathcal{V}$ e expanda-o como $\mathbf{x}=\sum_{i\le k+1}c_i\mathbf{v}_i$ com $\sum_i c_i^2=1$. Então $\mathbf{B}\mathbf{x}=\mathbf{0}$ e, usando $\mathbf{A}\mathbf{v}_i=\sigma_i\mathbf{u}_i$ juntamente com a ortonormalidade dos $\mathbf{u}_i$,

<!--en:45c3494d-->
Portanto, $\|\mathbf{A}-\mathbf{B}\|_2\ge\|(\mathbf{A}-\mathbf{B})\mathbf{x}\|=\|\mathbf{A}\mathbf{x}\|\ge\sigma_{k+1}$. $\blacksquare$

<!--en:f49f1112-->
Vale repetir a geometria em uma única frase: qualquer concorrente $\mathbf{B}$ de posto $k$ precisa anular pelo menos uma direção dentro do subespaço gerado pelos $k+1$ primeiros vetores singulares direitos, e $\mathbf{A}$ estica toda direção desse subespaço por pelo menos $\sigma_{k+1}$. Para o cisalhamento $\mathbf{T}$ com $k=1$, o truncamento $\mathbf{T}_1=\varphi\,\mathbf{u}_1\mathbf{v}_1^\top=\tfrac{1}{\sqrt5}\left(\begin{smallmatrix}\varphi&\varphi^2\\1&\varphi\end{smallmatrix}\right)\approx\left(\begin{smallmatrix}0.724&1.171\\0.447&0.724\end{smallmatrix}\right)$ erra por $1/\varphi=0.618$ em ambas as normas (o resíduo tem posto um, de modo que suas normas espectral e de Frobenius coincidem), e nenhuma matriz de posto um consegue chegar mais perto.

<!--en:6c64e862-->
Para concluir o teorema na norma de Frobenius, colhemos antes uma desigualdade geral de perturbação a partir da cota na norma espectral que acabamos de demonstrar.

<!--en:0f64085d-->
**Lema (desigualdade de Weyl para valores singulares).** *Para quaisquer duas matrizes $\mathbf{X},\mathbf{Y}$ de mesma forma e índices $i,j\ge1$ com $i+j-1\le\min(m,n)$,*

<!--en:f2c571f5-->
**Demonstração.** Sejam $\mathbf{X}_{i-1}$ e $\mathbf{Y}_{j-1}$ as SVDs truncadas da :eqref:`eq_mdl-truncated-svd` (com $\mathbf{X}_0=\mathbf{0}$). Sua soma $\mathbf{X}_{i-1}+\mathbf{Y}_{j-1}$ tem posto no máximo $i+j-2$, de modo que aplicar a cota inferior na norma espectral a $\mathbf{X}+\mathbf{Y}$ com $k=i+j-2$ fornece $\sigma_{i+j-1}(\mathbf{X}+\mathbf{Y})\le\|\mathbf{X}+\mathbf{Y}-\mathbf{X}_{i-1}-\mathbf{Y}_{j-1}\|_2$. Pela desigualdade triangular e pela metade de atingibilidade de Eckart–Young, o lado direito é no máximo $\|\mathbf{X}-\mathbf{X}_{i-1}\|_2+\|\mathbf{Y}-\mathbf{Y}_{j-1}\|_2=\sigma_i(\mathbf{X})+\sigma_j(\mathbf{Y})$. $\blacksquare$

<!--en:b4337401-->
Em palavras, somar $\mathbf{Y}$ a $\mathbf{X}$ pode elevar o $(i+j-1)$-ésimo valor singular acima do $i$-ésimo valor singular de $\mathbf{X}$ por no máximo $\sigma_j(\mathbf{Y})$. Tomar $j=1$ e aplicar a desigualdade nos dois sentidos mostra que perturbar uma matriz por $\mathbf{Y}$ não desloca nenhum valor singular por mais que $\|\mathbf{Y}\|_2$ :cite:`Horn.Johnson.2012`; o Exercício :exref:`ex_mdl-svd-low-rank-weyl-perturbation` desenvolve os detalhes.

<!--en:d75344c7-->
**Demonstração (norma de Frobenius).** Aplique o lema de Weyl com $\mathbf{X}=\mathbf{A}-\mathbf{B}$, $\mathbf{Y}=\mathbf{B}$ e $j=k+1$. Como $\operatorname{rank}\mathbf{B}\le k$, temos $\sigma_{k+1}(\mathbf{B})=0$, o que fornece $\sigma_{k+i}(\mathbf{A})\le\sigma_i(\mathbf{A}-\mathbf{B})$ para todo $i\ge1$. Elevando ao quadrado, somando sobre $i$ e aplicando a :eqref:`eq_mdl-frobenius-singular`,

<!--en:5abcff95-->
cota que o truncamento $\mathbf{A}_k$ atinge. $\blacksquare$

<!--en:1cadbd57-->
**Unicidade do minimizador.** Uma diferença sutil separa as duas normas. Na norma espectral, a melhor aproximação de posto $k$ nunca é única quando $k\ge1$ e $\sigma_{k+1}>0$: para $\mathbf{A}=\operatorname{diag}(3,2,1)$ e $k=1$, toda matriz $\mathbf{B}=\operatorname{diag}(3+t,0,0)$ com $|t|\le1$ produz $\|\mathbf{A}-\mathbf{B}\|_2=\max(|t|,2,1)=2=\sigma_2$. Na norma de Frobenius, em contrapartida, $\mathbf{A}_k$ é o *único* minimizador sempre que $\sigma_k>\sigma_{k+1}$ ou $\sigma_{k+1}=0$ (caso em que $\mathbf{A}_k=\mathbf{A}$) :cite:`Golub.Van-Loan.1996`. Essa unicidade é uma das razões pelas quais a análise de componentes principais, que veremos a seguir, é formulada na norma de Frobenius.

<!--en:c4480424-->
Testemos agora o teorema em nossa fotografia de gato de $400\times500$. Eckart–Young fixa o erro espectral de cada truncamento em $\sigma_{k+1}$, mas não informa quão depressa decaem os valores singulares de uma imagem real, nem quão pior se sai um concorrente natural de posto $k$. A célula abaixo carrega `img/cat1.jpg`, converte-a para tons de cinza usando pesos padrão de luminância para vermelho, verde e azul, e constrói os truncamentos com `np.einsum` (que multiplica suas entradas e soma sobre todo índice omitido após a seta; como a linha $i$ de `Vt` é $\mathbf{v}_i^\top$, `'i,mi,in->mn'` calcula a soma diádica).

<!--en:ae5b5bb0-->
O erro espectral coincide com $\sigma_{k+1}$ em todos os postos, conforme garantido, e o posto 20 armazena apenas 9% dos números com erro relativo de 8%. Na :numref:`fig_mdl-la-eckart-young`, o gato aparece como um borrão claro no posto 1, uma silhueta reconhecível com quatro patas no posto 5 e inconfundivelmente um gato deitado de barriga para cima no posto 20. O painel esquerdo revela por que tão poucas parcelas bastam: ao longo dos cem primeiros índices, os valores singulares decaem aproximadamente segundo uma lei de potência, $\sigma_i\propto i^{-1.1}$.

<!--en:af0703e5-->
![Eckart–Young em uma fotografia $400\times500$. À esquerda: os valores singulares caem aproximadamente como uma lei de potência (eixos log–log; a faixa sombreada destaca os vinte valores mantidos no painel de posto 20). À direita: os truncamentos $\mathbf{A}_k$ com seu erro relativo de Frobenius e a fração $k(m+n+1)/mn$ dos números originais que eles armazenam.](../img/mdl-la-eckart-young.svg)

<!--en:b59687a6-->
**A razão de energia.** A fórmula do erro de Frobenius fornece uma regra prática para escolher $k$. A fração da “energia” quadrática total $\sum_i\sigma_i^2$ retida pelo truncamento de posto $k$ é

<!--en:89a75956-->
o que significa que o erro relativo de Frobenius é a raiz quadrada de um menos a razão de energia. Reter 95% da energia corresponde, assim, a um erro relativo de $\sqrt{0.05}\approx22\%$, enquanto reter 99% reduz o erro para 10%. Convém ler essa razão com cautela, porém. Na fotografia, só $\sigma_1^2$ responde por 89% da energia porque uma imagem constante tem posto um (todas as linhas idênticas) e o brilho médio da foto é alto, de modo que a primeira díade captura majoritariamente essa média. O posto 4 já retém 95% da energia (com 21% de erro relativo), ao passo que, depois de subtrairmos o valor médio dos pixels, alcançar 95% exige posto 8 em vez de 4 (como verificamos na :numref:`subsec_mdl-spectrum-control`). Confira sempre se $\sigma_1$ está dominado por uma média não nula, ou subtraia a média primeiro, exatamente como faz a análise de componentes principais.

<!--en:36b18338-->
Para ver quanto Eckart–Young economiza frente a um esquema ingênuo de posto 20, as últimas linhas da célula selecionam as 20 colunas reais da fotografia de maiores normas e projetam cada coluna sobre o espaço gerado por elas (ideia por trás das decomposições CUR, que aproximam uma matriz usando subconjuntos de suas próprias linhas e colunas). Seu erro relativo é 0.31, quase quatro vezes pior do que os 0.08 da SVD truncada.

<!--en:d2716bb4-->
**Truncamento como remoção de ruído.** A compressão não é o único motivo para truncar uma SVD; a remoção de ruído é outro. Suponha que uma matriz observada $m\times n$ ($m\le n$) consista em um sinal de baixo posto somado a ruído aleatório, $\mathbf{A}=\mathbf{B}+\mathbf{N}$, em que os elementos de $\mathbf{N}$ são independentes com média zero e desvio padrão $\sigma_{\text{noise}}$. Pela lei de Marchenko–Pastur da :numref:`subsec_mdl-sample-covariance-mp` aplicada a $\mathbf{N}\mathbf{N}^\top/n$, os valores singulares de uma matriz grande de ruído concentram-se no intervalo $[(\sqrt n-\sqrt m)\sigma_{\text{noise}},(\sqrt n+\sqrt m)\sigma_{\text{noise}}]$. Componentes de sinal cujos valores singulares erguem-se bem acima da borda superior destacam-se claramente do bloco de ruído, enquanto componentes mais fracas desaparecem dentro dele. Para matrizes quadradas com nível de ruído conhecido, Gavish e Donoho demonstraram que o limiar rígido assintoticamente ótimo é $\tfrac{4}{\sqrt3}\sqrt n\,\sigma_{\text{noise}}\approx2.309\sqrt n\,\sigma_{\text{noise}}$, situado ligeiramente acima da borda do ruído $2\sqrt n\,\sigma_{\text{noise}}$ :cite:`Gavish.Donoho.2014`. O Exercício :exref:`ex_mdl-svd-low-rank-optimal-hard-threshold` deduz a constante $4/\sqrt3$.

<!--en:d5af3c15-->
### Análise de Componentes Principais

<!--en:713127de-->
Suponha que nos seja dado um conjunto de dados cujos exemplos são as linhas de $\mathbf{X}\in\mathbb{R}^{n\times d}$, com $n$ pontos de dados e $d$ características. Com frequência, a maior parte da variação dos dados concentra-se ao longo de poucas direções. Duas perguntas naturais surgem: qual direção unitária captura a maior variância dos dados, e qual subespaço afim $k$-dimensional aproxima os pontos com o menor erro quadrático? Surpreendentemente, ambas as perguntas têm exatamente a mesma resposta, que é simplesmente a SVD truncada dos dados centralizados.

<!--en:b9629589-->
**Centralização.** Fixe primeiro qualquer subespaço $k$-dimensional com projetor ortogonal $\mathbf{P}$ e pergunte qual deslocamento $\mathbf{c}$ minimiza o erro quadrático total de reconstrução $\sum_i\|(\mathbf{I}-\mathbf{P})(\mathbf{x}_i-\mathbf{c})\|^2$. Essa função objetivo é uma quadrática convexa em $\mathbf{c}$, e seu gradiente $-2(\mathbf{I}-\mathbf{P})\sum_i(\mathbf{x}_i-\mathbf{c})$ anula-se na média amostral $\mathbf{c}=\bar{\mathbf{x}}$, independentemente de $\mathbf{P}$. O melhor subespaço afim passa, portanto, sempre pela média; assim, começamos *centralizando* os dados: $\tilde{\mathbf{X}}=\mathbf{X}-\mathbf{1}\bar{\mathbf{x}}^\top$. Sua covariância empírica é a matriz simétrica semidefinida positiva $\mathbf{C}=\tfrac1n\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}}$. (Usar o fator não viesado $\tfrac1{n-1}$ reescala todos os autovalores de modo idêntico e não altera nem as direções principais nem a fração de variância que elas explicam.)

<!--en:8c725c8f-->
**Proposição (PCA via Rayleigh).** *Sobre todos os vetores unitários $\mathbf{w}$, a variância projetada $\tfrac1n\|\tilde{\mathbf{X}}\mathbf{w}\|^2=\mathbf{w}^\top\mathbf{C}\mathbf{w}$ é maximizada pelo autovetor dominante de $\mathbf{C}$, que coincide com o primeiro vetor singular direito $\mathbf{v}_1$ de $\tilde{\mathbf{X}}$, com variância máxima $\sigma_1^2/n$.*

<!--en:bb618499-->
**Demonstração.** Projetar um ponto centralizado sobre $\mathbf{w}$ produz a coordenada escalar $\tilde{\mathbf{x}}^\top\mathbf{w}$, cuja variância empírica é $\tfrac1n\sum_i(\tilde{\mathbf{x}}_i^\top\mathbf{w})^2=\tfrac1n\|\tilde{\mathbf{X}}\mathbf{w}\|^2=\mathbf{w}^\top\mathbf{C}\mathbf{w}$. Pela proposição de Rayleigh da :numref:`subsec_mdl-rayleigh`, essa forma quadrática é maximizada pelo autovetor dominante de $\mathbf{C}$, com valor $\lambda_1(\mathbf{C})$. Pela :eqref:`eq_mdl-svd-gram`, $\mathbf{C}=\tfrac1n\mathbf{V}\boldsymbol{\Sigma}^\top\boldsymbol{\Sigma}\mathbf{V}^\top$, de modo que os autovetores de $\mathbf{C}$ são os vetores singulares direitos $\mathbf{v}_i$ de $\tilde{\mathbf{X}}$ e seus autovalores são $\sigma_i^2/n$. $\blacksquare$

<!--en:f94c8024-->
Entre os vetores unitários ortogonais a $\mathbf{v}_1$, a variância é maximizada por $\mathbf{v}_2$, e prosseguir indutivamente fornece as $k$ primeiras *direções principais* $\mathbf{v}_1,\ldots,\mathbf{v}_k$, com a componente $i$ explicando variância $\sigma_i^2/n$. Verifique agora o erro de reconstrução. Projetar cada ponto centralizado sobre $\operatorname{span}\{\mathbf{v}_1,\ldots,\mathbf{v}_k\}$ corresponde a multiplicar $\tilde{\mathbf{X}}$ à direita por $\mathbf{V}_k\mathbf{V}_k^\top$. Como $\mathbf{V}^\top\mathbf{V}_k$ seleciona as primeiras $k$ colunas da identidade,

<!--en:e55917e2-->
Projetar sobre as $k$ primeiras direções principais é, portanto, idêntico a tomar a SVD truncada de posto $k$ dos dados centralizados. Por Eckart–Young na norma de Frobenius, nenhuma outra projeção — e, de fato, nenhuma outra matriz de posto $k$ — consegue reconstruir os pontos centralizados com menor erro quadrático. A variância descartada $\sum_{i>k}\sigma_i^2/n$ coincide com o erro quadrático médio de reconstrução, e a razão de variância explicada é simplesmente a razão de energia da :eqref:`eq_mdl-energy-ratio` aplicada a $\tilde{\mathbf{X}}$.

<!--en:ace4706c-->
A :numref:`fig_mdl-la-pca` mostra uma nuvem de 300 pontos com desvios padrão 3 e 0.8 ao longo de eixos rotacionados por $\pi/5=36^\circ$, juntamente com seus dois eixos principais. Na população, a primeira direção detém $9/9.64\approx93.4\%$ da variância e alinha-se ao eixo maior. A célula abaixo verifica com que precisão uma amostra finita de 300 pontos recupera esses valores.

<!--en:45926ed7-->
![Uma nuvem de 300 pontos centrada em $(1,0.6)$ com desvios padrão 3 e 0.8 ao longo de eixos rotacionados de $36^\circ$, e seus eixos principais traçados a partir da média, cada um com dois desvios padrão $2\sigma_i/\sqrt{n}$ de comprimento. O primeiro eixo aponta na direção de maior variância.](../img/mdl-la-pca.svg)

<!--en:eb56a887-->
Ao longo de sorteios aleatórios, a primeira direção principal explica cerca de 91% a 95% da variância e cai a poucos graus do verdadeiro eixo maior. Se esquecermos de centralizar os dados, contudo, o primeiro vetor singular gira em direção à média da nuvem assim que o deslocamento da média supera a dispersão dos pontos; ele passa então a descrever *onde* a nuvem está situada em vez de *como* ela varia. O Exercício :exref:`ex_mdl-svd-low-rank-centering-pca` quantifica esse efeito.

<!--en:cb16e640-->
## Resolvendo Sistemas Lineares com a SVD

<!--en:a8b1ed70-->
### A Pseudoinversa e Mínimos Quadrados

<!--en:4e9c3e4a-->
Um sistema linear $\mathbf{A}\mathbf{x}=\mathbf{b}$ com mais equações que incógnitas geralmente não possui solução exata, ao passo que um sistema com menos equações que incógnitas possui infinitas soluções. Em ambas as situações, procuramos a solução de mínimos quadrados introduzida na :numref:`sec_mdl-geometry-linear-algebraic-ops` (escrevendo o alvo como $\mathbf{b}$ em vez de $\mathbf{y}$),

<!--en:95b8d1f1-->
e, sempre que múltiplos vetores $\mathbf{x}$ atingirem o mesmo resíduo mínimo, escolhemos aquele de menor norma.

<!--en:5f298f1e-->
Considere primeiro o exemplo subdeterminado mais simples: uma única equação em duas incógnitas, $x_1+x_2=2$. Suas soluções formam toda uma reta, sobre a qual o resíduo é identicamente zero. Qual ponto da reta devemos escolher? Aqui $\mathbf{A}=(1\;\;1)$, que tem um único valor singular não nulo $\sigma_1=\sqrt2$, vetor singular direito $\mathbf{v}_1=(1,1)/\sqrt2$ e $u_1=1$. A equação fixa a coordenada de $\mathbf{x}$ ao longo de $\mathbf{v}_1$ em $\sqrt2$, enquanto a coordenada ao longo da direção do espaço nulo $\mathbf{v}_2=(1,-1)/\sqrt2$ em nada afeta o resíduo. Anular essa coordenada livre produz $(1,1)$, o pé da perpendicular baixada da origem até a reta, de norma $\sqrt2$; toda outra solução $(1+t,1-t)$ tem norma ao quadrado estritamente maior, igual a $2+2t^2$ (:numref:`fig_mdl-la-min-norm`).

<!--en:b8a0c51e-->
![Mínimos quadrados com uma equação e duas incógnitas. Todo ponto da reta resolve $x_1+x_2=2$; a pseudoinversa retorna o mais próximo da origem, o pé da perpendicular.](../img/mdl-la-min-norm.svg)

<!--en:1f796974-->
A regra geral simplesmente inverte cada valor singular não nulo e transpõe os fatores ortogonais. A *pseudoinversa de Moore–Penrose* de $\mathbf{A}$ é

<!--en:63f78361-->
em que $\boldsymbol{\Sigma}^{+}$ tem forma $n\times m$, a forma transposta de $\boldsymbol{\Sigma}$. Geometricamente, $\mathbf{A}^{+}$ desfaz todo estiramento que pode ser desfeito e envia o espaço nulo esquerdo em zero. Para o cisalhamento, $\mathbf{T}^{+}=\mathbf{T}^{-1}=\left(\begin{smallmatrix}1&-1\\0&1\end{smallmatrix}\right)$; para $\mathbf{A}=(1\;\;1)$, $\mathbf{A}^{+}=\mathbf{v}_1\sigma_1^{-1}u_1=(\tfrac12,\tfrac12)^\top$, de modo que $\mathbf{A}^{+}\cdot2=(1,1)$.

<!--en:81e3b766-->
**Proposição (mínimos quadrados de norma mínima).** *Entre todos os minimizadores de $\|\mathbf{A}\mathbf{x}-\mathbf{b}\|$, o único de menor norma é $\hat{\mathbf{x}}=\mathbf{A}^{+}\mathbf{b}$.*

<!--en:e0de77af-->
**Demonstração.** Mude de variáveis para as bases singulares fazendo $\mathbf{y}=\mathbf{V}^\top\mathbf{x}$ e $\mathbf{c}=\mathbf{U}^\top\mathbf{b}$. Como $\mathbf{U}$ é ortogonal, ela preserva normas euclidianas, logo

<!--en:0e7f86a1-->
Rotacionar para as bases singulares desacopla o sistema em equações escalares independentes. A primeira soma é minimizada termo a termo tomando $y_i=c_i/\sigma_i$ para $i\le r$. A segunda soma é uma constante fixa, a componente de $\mathbf{b}$ fora do espaço coluna, que nenhuma escolha de $\mathbf{x}$ consegue reduzir. Enquanto isso, as coordenadas $y_i$ para $i>r$ nem sequer entram no resíduo e, como $\|\mathbf{x}\|=\|\mathbf{y}\|$, igualá-las a zero fornece o único minimizador de menor norma. Essa escolha é $\mathbf{y}=\boldsymbol{\Sigma}^{+}\mathbf{c}$, que nas coordenadas originais escreve-se $\hat{\mathbf{x}}=\mathbf{V}\boldsymbol{\Sigma}^{+}\mathbf{U}^\top\mathbf{b}=\mathbf{A}^{+}\mathbf{b}$. $\blacksquare$

<!--en:35587565-->
Nas bases singulares, minimizar o resíduo e minimizar a norma governam coordenadas completamente disjuntas ($i\le r$ contra $i>r$), de modo que ambos os objetivos são alcançados simultaneamente. Quando $\mathbf{A}$ é quadrada e invertível, todo $\sigma_i$ é positivo e $\mathbf{A}^{+}=\mathbf{V}\boldsymbol{\Sigma}^{-1}\mathbf{U}^\top=\mathbf{A}^{-1}$. Ainda assim, a mesma fórmula também expõe o principal perigo dos mínimos quadrados: dividir por um $\sigma_i$ minúsculo multiplica qualquer ruído presente em $\mathbf{b}$ ao longo de $\mathbf{u}_i$ por $1/\sigma_i$.

<!--en:a18ef6a0-->
Dois remédios padrão domam essas direções instáveis. A *regressão ridge* minimiza $\|\mathbf{A}\mathbf{x}-\mathbf{b}\|^2+\lambda\|\mathbf{x}\|^2$ para $\lambda>0$, fornecendo $\mathbf{x}_\lambda=(\mathbf{A}^\top\mathbf{A}+\lambda\mathbf{I})^{-1}\mathbf{A}^\top\mathbf{b}$. A *pseudoinversa truncada* $\mathbf{x}_k$, por sua vez, mantém apenas os $k$ primeiros termos singulares de $\mathbf{A}^{+}\mathbf{b}$. Substituindo a SVD e observando que $\mathbf{A}^\top\mathbf{A}+\lambda\mathbf{I}=\mathbf{V}(\boldsymbol{\Sigma}^\top\boldsymbol{\Sigma}+\lambda\mathbf{I})\mathbf{V}^\top$, ambas as soluções assumem uma forma transparente de filtro:

<!--en:3b731726-->
Ambas partem dos termos não regularizados da pseudoinversa $\mathbf{u}_i^\top\mathbf{b}/\sigma_i$. A regressão ridge multiplica a componente $i$ pelo fator de filtro suave $\sigma_i^2/(\sigma_i^2+\lambda)$, que permanece próximo de 1 quando $\sigma_i^2\gg\lambda$ e encolhe rumo a 0 quando $\sigma_i^2\ll\lambda$; o truncamento aplica uma função degrau abrupta valendo 1 ou 0. Para $\lambda=1$, os valores singulares $3$, $1$ e $0.3$ recebem fatores de filtro $0.9$, $0.5$ e $0.083$. Para um modelo linear treinado com perda quadrática, o decaimento de pesos (:numref:`sec_weight_decay`) é exatamente a regressão ridge, e esses fatores de filtro mostram com precisão quais direções ele amortece.

<!--en:52285a07-->
**As equações normais.** O caminho clássico de livro-texto para mínimos quadrados resolve as equações normais $\mathbf{A}^\top\mathbf{A}\mathbf{x}=\mathbf{A}^\top\mathbf{b}$. Para qualquer $\mathbf{A}$, suas soluções são os minimizadores de mínimos quadrados (já que $\mathbf{A}^\top(\mathbf{A}\mathbf{x}-\mathbf{b})=\mathbf{0}$ afirma que o resíduo é ortogonal ao espaço coluna), e a solução é única sempre que $\mathbf{A}$ tem posto coluna completo. Numericamente, contudo, formar $\mathbf{A}^\top\mathbf{A}$ é uma má ideia porque eleva o número de condicionamento ao quadrado (:numref:`subsec_mdl-condition-number`). Por isso, as bibliotecas modernas resolvem problemas de mínimos quadrados via SVD ou via fatoração QR.

<!--en:e3b138d3-->
Testemos a pseudoinversa em um sistema sobredeterminado e em um subdeterminado. O primeiro ajusta uma reta $b\approx x_1+x_2 t$ às quatro observações $\mathbf{b}=(6,5,7,10)$ em $t=1,2,3,4$; o segundo é nossa única equação $x_1+x_2=2$.

<!--en:b54fea9d-->
A pseudoinversa e `np.linalg.lstsq` concordam na reta ajustada $3.5+1.4t$, com resíduo $\sqrt{4.2}\approx2.049$, e para a única equação a pseudoinversa retorna o pé da perpendicular, $(1,1)$.

<!--en:57bea96c-->
### O Número de Condicionamento

<!--en:c66e5bf6-->
Na prática, os elementos de um sistema linear provêm de medições ruidosas ou de arredondamento em precisão finita. Antes de confiar em uma solução calculada, precisamos saber quanto uma alteração minúscula nos dados pode mudar a resposta. Um sistema simples $2\times2$ revela quão dramática pode ser essa amplificação. Considere $\mathbf{K}\mathbf{x}=\mathbf{b}$ com $\mathbf{K}=\left(\begin{smallmatrix}1&1\\1&1.0001\end{smallmatrix}\right)$ e $\mathbf{b}=(2,2.0001)$. Sua solução exata é $\mathbf{x}=(1,1)$. Agora perturbe $b_2$ por apenas $10^{-4}$, passando a $2.0002$: a solução salta até $(0,2)$. Uma perturbação de cerca de três partes em $10^5$ nos dados alterou por completo a resposta. Os valores singulares de $\mathbf{K}$, aproximadamente $2.00005$ e $5\times10^{-5}$, explicam o motivo.

<!--en:086baca6-->
O *número de condicionamento* de uma matriz $\mathbf{A}$ de posto $r$ é a razão entre seu maior e seu menor valor singular não nulo,

<!--en:7179f882-->
Geometricamente, $\kappa(\mathbf{A})$ mede quão desigualmente $\mathbf{A}$ estica diferentes direções: para $\mathbf{K}$ vale cerca de $4\times10^4$, ao passo que para o cisalhamento vale apenas $\varphi^2\approx2.618$. Quando $\mathbf{A}$ é simétrica definida positiva, seus valores singulares coincidem com seus autovalores, de modo que $\kappa=\lambda_{\max}/\lambda_{\min}$, recuperando o número de condicionamento de bacias quadráticas na :numref:`subsec_mdl-rayleigh`. A proposição a seguir mostra que $\kappa(\mathbf{A})$ é o fator exato de amplificação de pior caso para erros relativos na resolução de um sistema linear.

<!--en:eccb035e-->
**Proposição (amplificação de erro).** *Seja $\mathbf{A}$ quadrada e invertível, $\mathbf{A}\mathbf{x}=\mathbf{b}$ com $\mathbf{b}\ne\mathbf{0}$, e suponha que uma perturbação $\delta\mathbf{b}$ desloque a solução para $\mathbf{x}+\delta\mathbf{x}$. Então*

<!--en:1622e42d-->
*e para toda $\mathbf{A}$ existem $\mathbf{b}$ e $\delta\mathbf{b}$ que atingem a igualdade.*

<!--en:798f848f-->
**Demonstração.** De $\mathbf{A}\,\delta\mathbf{x}=\delta\mathbf{b}$ temos $\delta\mathbf{x}=\mathbf{A}^{-1}\delta\mathbf{b}$. O maior valor singular de $\mathbf{A}^{-1}=\mathbf{V}\boldsymbol{\Sigma}^{-1}\mathbf{U}^\top$ é $1/\sigma_n$, logo a :eqref:`eq_mdl-sigma1-variational` fornece $\|\delta\mathbf{x}\|\le\sigma_n^{-1}\|\delta\mathbf{b}\|$. Analogamente, $\mathbf{b}=\mathbf{A}\mathbf{x}$ fornece $\|\mathbf{b}\|\le\sigma_1\|\mathbf{x}\|$. Combinar as duas desigualdades produz

<!--en:37472fe0-->
A igualdade vale em ambas as cotas simultaneamente quando $\mathbf{b}=\mathbf{u}_1$ (tornando $\mathbf{x}=\sigma_1^{-1}\mathbf{v}_1$ tão curto quanto possível para um lado direito unitário) e $\delta\mathbf{b}=\varepsilon\mathbf{u}_n$ (tornando $\delta\mathbf{x}=\varepsilon\sigma_n^{-1}\mathbf{v}_n$ tão grande quanto possível para uma perturbação de tamanho $\varepsilon$). $\blacksquare$

<!--en:d0aa2913-->
O erro relativo nos dados é, portanto, amplificado por no máximo $\kappa$. Com $\kappa=10^4$, um erro relativo de $10^{-8}$ em $\mathbf{b}$ pode crescer para $10^{-4}$ em $\mathbf{x}$, custando quatro dígitos de acurácia. Em nosso exemplo $2\times2$, a variação relativa em $\mathbf{b}$ é $10^{-4}/\|\mathbf{b}\|\approx3.5\times10^{-5}$, de modo que a cota permite uma variação relativa de $1.41$ em $\mathbf{x}$, e a variação observada é $1.0$. A perturbação $(0,10^{-4})$ coloca $1/\sqrt2$ de seu comprimento ao longo da direção mais amplificada $\mathbf{u}_2\approx(1,-1)/\sqrt2$, enquanto $\mathbf{b}$ aponta quase diretamente ao longo de $\mathbf{u}_1$.

<!--en:e21deea8-->
No extremo ideal, uma matriz ortogonal tem todos os seus valores singulares iguais a 1, logo $\kappa=1$: rotações e reflexões jamais amplificam erros. É por isso que calcular com os fatores ortogonais $\mathbf{U}$ e $\mathbf{V}$ é numericamente seguro, e por que uma matriz de pesos inicializada ortogonalmente preserva a norma de todo vetor de entrada. No extremo oposto, formar a matriz de Gram eleva o número de condicionamento ao quadrado,

<!--en:37296b6e-->
porque a :eqref:`eq_mdl-svd-gram` é a SVD de $\mathbf{A}^\top\mathbf{A}$, com valores singulares $\sigma_i^2$ (para qualquer matriz $\mathbf{A}$ de qualquer posto). Para o cisalhamento, $\kappa$ salta de $\varphi^2\approx2.62$ para $\varphi^4\approx6.85$. A célula abaixo verifica nosso exemplo $2\times2$ e compara $\kappa(\mathbf{A})$ com $\kappa(\mathbf{A}^\top\mathbf{A})$ na matriz de ajuste de reta acima.

<!--en:7cd5297c-->
A saída confirma nosso cálculo manual: a solução salta de $(1,1)$ para $(0,2)$, com $\kappa(\mathbf{K})\approx40{,}002$. Mesmo para a modesta matriz $4\times2$ de ajuste de reta, $\kappa=7.47$, de modo que formar as equações normais já inflaria o número de condicionamento para $\kappa^2=55.8$.

<!--en:482971da-->
**Condicionamento e a forma de uma bacia.** Um número de condicionamento elevado também aparece diretamente na otimização sob a forma de curvas de nível alongadas. Para uma função objetivo de mínimos quadrados com posto coluna completo $\tfrac12\|\mathbf{A}\mathbf{x}-\mathbf{b}\|^2$, a hessiana é $\mathbf{H}=\mathbf{A}^\top\mathbf{A}$, cujos conjuntos de nível são elipsoides com semieixos proporcionais a $1/\sigma_i$ ao longo dos $\mathbf{v}_i$. As curvas de nível têm, portanto, razão entre eixos igual a $\kappa(\mathbf{A})$, enquanto a própria hessiana tem número de condicionamento $\kappa(\mathbf{A})^2$. Em um vale estreito assim, a descida de gradiente ziguezagueia entre as paredes íngremes e avança lentamente pelo fundo (:numref:`fig_mdl-la-condition`), a uma taxa de convergência governada por $\kappa(\mathbf{H})$ que deduzimos na :numref:`sec_mdl-gradient-based-optimization`.

<!--en:4ca3db05-->
![Descida de gradiente em uma bacia quadrática bem condicionada ($\kappa(\mathbf{H})=1.3$, curvas de nível quase circulares, trajetória quase retilínea) contra uma mal condicionada ($\kappa(\mathbf{H})=18$, trajetória em ziguezague através do vale estreito). Os títulos dos painéis indicam o número de condicionamento $\kappa(\mathbf{H})$ da hessiana; as curvas de nível são alongadas por sua raiz quadrada, um fator de cerca de $4.2$ no segundo painel.](../img/mdl-la-condition.svg)

<!--en:9fe4db5b-->
## A SVD no Aprendizado Profundo

<!--en:cd0c9c2a-->
Três questões recorrentes no treinamento moderno de modelos de grande porte resumem-se diretamente aos valores singulares de uma matriz de pesos: de quantos parâmetros um adaptador de ajuste fino precisa, como construir uma atualização que trate todas as direções do espaço de pesos igualmente e o quanto uma única camada pode esticar sua entrada.

<!--en:ee942c44-->
### Atualizações de Baixo Posto

<!--en:c3626c51-->
Atualizar cada parâmetro de um grande modelo pré-treinado durante o ajuste fino é custoso tanto em memória quanto em processamento. O LoRA :cite:`Hu.Shen.Wallis.ea.2021` evita isso congelando cada matriz de pesos pré-treinada $\mathbf{W}\in\mathbb{R}^{m\times n}$ e aprendendo apenas uma correção de posto $k$, $\Delta\mathbf{W}=\mathbf{B}\mathbf{A}$, em que $\mathbf{B}\in\mathbb{R}^{m\times k}$ e $\mathbf{A}\in\mathbb{R}^{k\times n}$ (aqui $\mathbf{A}$ segue a notação do artigo para a projeção redutora de $k\times n$, e não a matriz genérica das subseções anteriores). O adaptador usa $k(m+n)$ parâmetros treináveis em vez de $mn$. Para uma camada de $4096\times4096$ com $k=8$, isso reduz a contagem de parâmetros de $16{,}777{,}216$ para $8\cdot8192=65{,}536$, ou apenas 0.39%. Como ilustra a :numref:`fig_mdl-la-lora`, o peso congelado e o desvio de baixo posto atuam em paralelo sobre a mesma entrada e somam suas saídas.

<!--en:f61d605c-->
![A arquitetura LoRA para uma camada. A matriz pré-treinada $\mathbf{W}$ (todos os $mn = 16.8$ milhões de parâmetros para $m=n=4096$) permanece congelada; um desvio paralelo primeiro comprime a entrada para $k=8$ dimensões com $\mathbf{A}$ e depois expande de volta com $\mathbf{B}$, de modo que apenas $k(m+n) \approx 65.5$ mil parâmetros (cerca de $0.39\%$) são treinados. Os dois ramos se somam: $\mathbf{h} = \mathbf{W}\mathbf{x} + \mathbf{B}\mathbf{A}\mathbf{x}$. Após o treinamento, $\mathbf{B}\mathbf{A}$ pode ser fundido a $\mathbf{W}$, de forma que a implantação não tem custo adicional.](../img/mdl-la-lora.svg)

<!--en:dcbb3191-->
O que Eckart–Young nos diz aqui e o que ele *não* nos diz? Se o ajuste fino completo produzisse uma atualização com valores singulares $\sigma_1\ge\sigma_2\ge\cdots$, então Eckart–Young garante que nenhum adaptador de posto $k$ pode aproximar essa atualização específica a menos de $\sigma_{k+1}$ na norma espectral ou de $(\sum_{i>k}\sigma_i^2)^{1/2}$ na norma de Frobenius. Ele *não* dita qual adaptador a descida de gradiente de fato aprende. O LoRA é bem-sucedido sempre que *alguma* atualização de baixo posto alcança perda baixa — mesmo que ela não seja a aproximação de posto $k$ mais próxima da atualização do ajuste fino completo. A existência de tais soluções de baixo posto para muitas tarefas finais é a descoberta empírica por trás do LoRA. O Exercício :exref:`ex_mdl-svd-low-rank-weyl-perturbation` limita o quanto um adaptador de posto $k$ pode perturbar os valores singulares de $\mathbf{W}$.

<!--en:5b3d41ca-->
### Atualizações Ortogonalizadas

<!--en:035c65b5-->
O otimizador Muon :cite:`Jordan.Jin.Boza.ea.2024` atualiza uma matriz de pesos não ao longo de sua matriz bruta de momento $\mathbf{M}$, mas ao longo do *fator polar* de $\mathbf{M}$, a matriz que mantém os vetores singulares de $\mathbf{M}$ enquanto iguala cada valor singular não nulo a 1. A :numref:`sec_muon` motiva e desenvolve o otimizador completo; aqui fornecemos as duas ferramentas de álgebra linear nas quais ele se apoia: o que é o fator polar e como calculá-lo usando apenas multiplicações de matrizes.

<!--en:72c06407-->
**A decomposição polar.** Para uma matriz quadrada $\mathbf{A}$, inserir $\mathbf{V}^\top\mathbf{V}=\mathbf{I}$ na SVD a divide em um fator ortogonal vezes um estiramento simétrico:

<!--en:2fea36e8-->
Aqui $\mathbf{Q}=\mathbf{U}\mathbf{V}^\top$ é ortogonal (como produto de matrizes ortogonais) e $\mathbf{P}=\mathbf{V}\boldsymbol{\Sigma}\mathbf{V}^\top$ é simétrica semidefinida positiva com autovalores $\sigma_i$. Toda matriz quadrada decompõe-se, assim, em um estiramento simétrico seguido de uma transformação ortogonal, o análogo matricial de escrever um número complexo na forma polar como $z=e^{i\theta}|z|$. Note que $\mathbf{Q}$ não precisa ser uma rotação pura: quando $\mathbf{A}$ é invertível, $\det\mathbf{Q}=\operatorname{sign}\det\mathbf{A}$, de modo que $\mathbf{Q}$ inclui uma reflexão sempre que $\det\mathbf{A}<0$. Para o cisalhamento $\mathbf{T}$, a :eqref:`eq_mdl-shear-svd` fornece $\mathbf{Q}=\mathbf{R}_{31.7^\circ}\mathbf{R}_{58.3^\circ}^\top=\mathbf{R}_{-26.6^\circ}=\tfrac{1}{\sqrt5}\left(\begin{smallmatrix}2&1\\-1&2\end{smallmatrix}\right)$ (já que $\tan26.6^\circ=\tfrac12$) e $\mathbf{P}=\tfrac{1}{\sqrt5}\left(\begin{smallmatrix}2&1\\1&3\end{smallmatrix}\right)$. A verificação do produto confirma $\mathbf{Q}\mathbf{P}=\tfrac15\left(\begin{smallmatrix}5&5\\0&5\end{smallmatrix}\right)=\mathbf{T}$ e $\mathbf{P}^2=\left(\begin{smallmatrix}1&1\\1&2\end{smallmatrix}\right)=\mathbf{T}^\top\mathbf{T}$.

<!--en:fadf1e59-->
Para uma matriz retangular $\mathbf{M}$ com SVD reduzida $\mathbf{M}=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$, o fator polar continua sendo $\mathbf{U}\mathbf{V}^\top$: ele compartilha os vetores singulares de $\mathbf{M}$ e tem todos os valores singulares iguais a 1, de modo que suas colunas (quando $m\ge n$) ou suas linhas (quando $m\le n$) são ortonormais. Quando $\mathbf{M}$ tem posto deficiente ($r<\min(m,n)$), o fator polar não é único, e a escolha canônica natural é $\mathbf{U}_r\mathbf{V}_r^\top$ da SVD compacta. O Exercício :exref:`ex_mdl-svd-low-rank-polar-procrustes` mostra que, para uma matriz quadrada, $\mathbf{U}\mathbf{V}^\top$ também é a matriz ortogonal mais próxima de $\mathbf{A}$ na norma de Frobenius.

<!--en:5b1191e1-->
**Polinômios ímpares de uma matriz.** Calcular uma SVD completa de cada matriz de pesos em cada passo de treinamento seria proibitivamente lento. Felizmente, podemos transformar os valores singulares sem tocar nos vetores singulares usando nada além de multiplicações de matrizes.

<!--en:1356a816-->
**Proposição (polinômios ímpares atuam nos valores singulares).** *Seja $\mathbf{X}=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ uma SVD reduzida e seja $p(\sigma)=\sum_j c_j\sigma^{2j+1}$ um polinômio ímpar. Então*

<!--en:7310fd38-->
**Demonstração.** Como $\mathbf{X}^\top\mathbf{X}=\mathbf{V}\boldsymbol{\Sigma}^2\mathbf{V}^\top$, tomar potências resulta em $(\mathbf{X}^\top\mathbf{X})^j=\mathbf{V}\boldsymbol{\Sigma}^{2j}\mathbf{V}^\top$, e multiplicar à esquerda por $\mathbf{X}=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ fornece $\mathbf{X}(\mathbf{X}^\top\mathbf{X})^j=\mathbf{U}\boldsymbol{\Sigma}^{2j+1}\mathbf{V}^\top$. Somar sobre $j$ conclui a demonstração. $\blacksquare$

<!--en:9301d807-->
Qualquer polinômio matricial ímpar, portanto, deixa $\mathbf{U}$ e $\mathbf{V}$ intocados enquanto aplica a função escalar $p$ independentemente a cada valor singular. Para alcançar o fator polar $\mathbf{U}\mathbf{V}^\top$, precisamos apenas de um polinômio ímpar $p$ cuja aplicação repetida leve cada valor singular positivo a 1.

<!--en:daa8383c-->
**Newton–Schulz.** A clássica *iteração de Newton–Schulz* $\mathbf{X}\leftarrow\tfrac12(3\mathbf{X}-\mathbf{X}\mathbf{X}^\top\mathbf{X})$ aplica o polinômio cúbico $p(\sigma)=\tfrac12(3\sigma-\sigma^3)$ a cada valor singular. Seus pontos fixos são $0$ e $\pm1$. Em $(0,1]$, $p$ empurra cada valor para cima sem nunca ultrapassar 1, visto que $p(\sigma)-\sigma=\tfrac12\sigma(1-\sigma^2)\ge0$ e $p$ atinge seu máximo $p(1)=1$. De fato, $p$ leva todo o intervalo $(0,\sqrt3)$ em $(0,1]$, de modo que todo valor inicial nessa *bacia imediata* de 1 converge para 1, ao passo que valores iniciais maiores podem se comportar de maneira errática (Exercício :exref:`ex_mdl-svd-low-rank-newton-schulz-basin`). Reescalonar a matriz inicial como $\mathbf{X}_0=\mathbf{M}/\|\mathbf{M}\|_F$ garante que cada valor singular comece dentro de $(0,1]$, pois $\|\mathbf{M}\|_F\ge\sigma_1(\mathbf{M})$. Qualquer valor singular nulo permanece nulo (já que $p(0)=0$), de modo que uma matriz $\mathbf{M}$ com posto deficiente converge de forma limpa para $\mathbf{U}_r\mathbf{V}_r^\top$.

<!--en:9fbfab92-->
Quantas iterações isso leva? Perto de 0, $p(\sigma)\approx\tfrac32\sigma$, de modo que um valor singular pequeno $s$ cresce por um fator de $3/2$ por passo e precisa de cerca de $\log_{3/2}(1/s)$ passos para atingir ordem um. Perto de 1, a expansão fornece $p(1-e)=1-\tfrac32e^2+\tfrac12e^3$: o erro é aproximadamente elevado ao quadrado a cada passo, encolhendo de ordem um até $10^{-6}$ em cerca de quatro passos adicionais. Juntar as duas fases prevê aproximadamente $\log_{3/2}(1/s_{\min})+4$ passos, governados pelo menor valor singular normalizado $s_{\min}=\sigma_{\min}(\mathbf{M})/\|\mathbf{M}\|_F$. Vamos testar essa estimativa aproximada em uma matriz aleatória de $6\times4$ fazendo o papel do momento.

<!--en:099bde0f-->
A contagem real de passos coincide com a previsão com margem de uma única iteração, e o iterado fica a menos de $10^{-5}$ do fator polar exato obtido por uma SVD completa. Como $s_{\min}$ varia entre sorteios aleatórios, a contagem de passos também varia; uma matriz $\mathbf{M}$ quase deficiente em posto leva mais tempo. Na prática, o Muon substitui o polinômio cúbico por um polinômio quíntico ajustado que troca a convergência exata para 1 por velocidade (:numref:`subsec_muon-newton-schulz`).

<!--en:e28da1fa-->
### Medindo e Controlando o Espectro

<!--en:09391158-->
Nossa terceira pergunta indaga o quanto uma camada linear pode esticar sua entrada, e o maior valor singular a responde diretamente. De modo mais amplo, o espectro singular completo nos diz se uma matriz está realmente próxima de ter baixo posto. Receitas modernas de treinamento, portanto, limitam, inspecionam e aproximam valores singulares sem nunca pagar o custo de uma SVD completa.

<!--en:87012e6f-->
**Normalização espectral.** Pela :eqref:`eq_mdl-sigma1-variational`, uma camada linear $\mathbf{x}\mapsto\mathbf{W}\mathbf{x}$ satisfaz $\|\mathbf{W}\mathbf{x}-\mathbf{W}\mathbf{x}'\|\le\sigma_1\|\mathbf{x}-\mathbf{x}'\|$, com igualdade sempre que $\mathbf{x}-\mathbf{x}'$ se alinha a $\mathbf{v}_1$. A menor constante que limita o quanto uma transformação pode amplificar diferenças na entrada é sua *constante de Lipschitz*, de modo que aqui a constante de Lipschitz é simplesmente $\sigma_1=\|\mathbf{W}\|_2$. Dividir $\mathbf{W}$ por $\sigma_1$ limita o estiramento da camada a 1, uma técnica que estabiliza o treinamento de discriminadores de GANs :cite:`Miyato.Kataoka.Koyama.ea.2018`. Em vez de calcular uma SVD completa, estima-se $\sigma_1$ via iteração de potências em $\mathbf{W}^\top\mathbf{W}$ (:numref:`subsec_mdl-power-iteration`). Na prática, alternam-se $\mathbf{u}\leftarrow\mathbf{W}\mathbf{v}$ e $\mathbf{v}\leftarrow\mathbf{W}^\top\mathbf{u}$, normalizando a cada meio passo; juntos, eles realizam uma multiplicação por $\mathbf{W}^\top\mathbf{W}$, com $\|\mathbf{W}\mathbf{v}\|$ como estimativa de $\sigma_1$. Cada rodada aproxima $\mathbf{v}$ de $\mathbf{v}_1$, reduzindo o erro por aproximadamente $(\sigma_2/\sigma_1)^2$. :citet:`Miyato.Kataoka.Koyama.ea.2018` constataram empiricamente que uma única rodada por passo de treinamento basta quando inicializada a quente com o vetor do passo anterior. (Para uma camada convolucional, remodelar o kernel em uma matriz 2D fornece uma aproximação da norma espectral da convolução, embora não seu valor exato.)

<!--en:c7346e11-->
**Medindo o espectro.** Nosso número anterior de 0.39% para o LoRA supunha que o posto 8 bastava. Se uma matriz está realmente próxima de ter baixo posto depende inteiramente da rapidez com que seus valores singulares decaem; por isso, deve-se medir antes de truncar. A célula abaixo compara duas matrizes de $400\times500$: uma matriz gaussiana aleatória sem estrutura alguma e nossa fotografia de gato com o valor médio dos pixels subtraído.

<!--en:894bccc4-->
O contraste é nítido. Os valores singulares da matriz gaussiana espalham-se pelo intervalo de Marchenko–Pastur $[\sqrt n-\sqrt m,\sqrt n+\sqrt m]\approx[2.4,42.4]$ da :numref:`subsec_mdl-eckart-young`, sem queda acentuada: capturar 95% de sua energia exige posto de cerca de 270 em 400, de modo que um adaptador de baixo posto usaria, na verdade, *mais* parâmetros do que a matriz original. A fotografia centralizada, em contrapartida, atinge 95% de sua energia no posto 8, o que corresponde a um adaptador com menos de 4% dos parâmetros. Nenhuma das duas matrizes é um peso treinado de rede neural, de modo que esse par apenas ilustra os dois extremos; para o LoRA, a matriz que importa é a atualização específica da tarefa, cujo espectro deve ser medido em vez de suposto.

<!--en:7bff6add-->
**SVD aleatorizada.** Quando uma matriz é grande demais para ser fatorada diretamente, a *SVD aleatorizada* :cite:`Halko.Martinsson.Tropp.2011` calcula uma aproximação precisa de posto $k$ usando apenas um punhado de produtos matriz–vetor com $\mathbf{A}$. Seu ingrediente central é um *localizador de imagem*: multiplique $\mathbf{A}$ por uma matriz gaussiana aleatória $\boldsymbol{\Omega}$ com um pouco mais de $k$ colunas, ortonormalize as colunas de $\mathbf{A}\boldsymbol{\Omega}$ em $\mathbf{Q}$ e calcule a SVD da matriz muito menor $\mathbf{Q}^\top\mathbf{A}$. Sempre que os valores singulares decaem, as principais direções singulares dominam toda combinação linear aleatória das colunas de $\mathbf{A}$, de modo que $\mathbf{Q}$ as captura com alta probabilidade. O Exercício :exref:`ex_mdl-svd-low-rank-randomized-range-finder` implementa esse algoritmo junto com um refinamento por iteração de potências para espectros de decaimento lento, e a :numref:`sec_mdl-linear-algebra-further-reading` o situa no contexto mais amplo de esboços aleatorizados.

<!--en:023afb51-->
Por fim, tenha em mente três limites da SVD. Primeiro, uma SVD completa custa $O(mn\min(m,n))$ operações (cerca de $4096^3\approx7\times10^{10}$ para uma única matriz de pesos de $4096\times4096$), razão pela qual algoritmos práticos como Newton–Schulz e localizadores de imagem aleatorizados apoiam-se exclusivamente em produtos de matrizes. Segundo, o baixo posto é uma propriedade dos dados, nunca uma garantia gratuita, como a matriz gaussiana acabou de demonstrar. Terceiro, a SVD captura apenas estrutura *linear*: pontos situados sobre um círculo no plano formam uma matriz de dados de posto 2 mesmo que o círculo seja inerentemente unidimensional. Compreender funções curvas e estruturas não lineares exige derivadas, tema para o qual nos voltamos no próximo capítulo.

<!--en:30ac03ff-->
## Resumo

<!--en:4eca3bac-->
Toda matriz real $\mathbf{A}$, independentemente de sua forma, admite uma base ortonormal de entrada $\{\mathbf{v}_i\}$ e uma base ortonormal de saída $\{\mathbf{u}_i\}$ entre as quais ela atua como uma simples lista de estiramentos não negativos, $\mathbf{A}\mathbf{v}_i=\sigma_i\mathbf{u}_i$ com $\sigma_1\ge\sigma_2\ge\cdots\ge0$. A fatoração decorre da aplicação do teorema espectral à matriz de Gram $\mathbf{A}^\top\mathbf{A}$, com $\sigma_i=\sqrt{\lambda_i(\mathbf{A}^\top\mathbf{A})}$.

<!--en:4d7b1626-->
Dessa única lista ordenada de valores singulares decorrem imediatamente cinco quantidades centrais: o posto (o número de $\sigma_i$ positivos), as normas espectral e de Frobenius ($\|\mathbf{A}\|_2=\sigma_1$ e $\|\mathbf{A}\|_F^2=\sum_i\sigma_i^2$), a aproximação ótima de posto $k$ dada pela SVD truncada $\mathbf{A}_k$ (Eckart–Young, que se torna a análise de componentes principais em dados centralizados), a pseudoinversa de Moore–Penrose $\mathbf{A}^{+}$ que retorna a solução de mínimos quadrados de norma mínima e o número de condicionamento $\kappa=\sigma_1/\sigma_r$ que limita a amplificação do erro relativo. No aprendizado profundo, o mesmo espectro singular dimensiona adaptadores de ajuste fino de baixo posto, define o fator polar usado pelo Muon e fornece a constante de Lipschitz controlada pela normalização espectral.

<!--en:2294243a-->
## Exercícios

<!--en:632be335-->
1. **Normas e o estiramento máximo.** O texto obteve a :eqref:`eq_mdl-sigma1-variational` a partir do teorema espectral. O estiramento máximo também pode construir a SVD por conta própria.
    1. Seja $\sigma_1=\max_{\|\mathbf{x}\|=1}\|\mathbf{A}\mathbf{x}\|$, suponha $\sigma_1>0$ e construa uma SVD sem o teorema espectral. (i) Mostre que o máximo é atingido em algum vetor unitário $\mathbf{v}_1$ e defina $\mathbf{u}_1=\mathbf{A}\mathbf{v}_1/\sigma_1$. (ii) Para um vetor unitário $\mathbf{w}\perp\mathbf{v}_1$, a função $t\mapsto\|\mathbf{A}(\mathbf{v}_1+t\mathbf{w})\|^2/(1+t^2)$ tem máximo em $t=0$, de modo que sua derivada ali se anula. Deduza $\mathbf{u}_1^\top\mathbf{A}\mathbf{w}=0$: $\mathbf{A}$ leva $\mathbf{v}_1^\perp$ em $\mathbf{u}_1^\perp$. (iii) Aplique recursão à restrição de $\mathbf{A}$ a $\mathbf{v}_1^\perp$. Em que ponto entrou a compacidade da esfera unitária?
    1. Mostre que $\|\mathbf{A}\|_2 \le \|\mathbf{A}\|_F \le \sqrt{r}\,\|\mathbf{A}\|_2$ com $r = \operatorname{rank}\mathbf{A}$. Quais matrizes atingem a igualdade em cada lado?
    1. A razão $\|\mathbf{A}\|_F^2/\|\mathbf{A}\|_2^2$ é chamada de *posto estável* de $\mathbf{A}$; por (b), ela está entre 1 e $\operatorname{rank}\mathbf{A}$. Calcule-a em forma fechada para o espectro decrescente $\sigma_i=e^{-i/12}$, $i=0,\ldots,255$ (uma série geométrica), e mostre que o posto 18 é necessário para reter 95% da energia desse espectro. Em seguida, estime o posto estável da matriz gaussiana de $400\times500$ da :numref:`subsec_mdl-spectrum-control` a partir de $\|\mathbf{G}\|_F^2\approx mn$ e $\sigma_1\approx\sqrt m+\sqrt n$, e compare-o com o posto de cerca de 270 que retém 95% de sua energia. Por que o posto estável pode ficar muito abaixo do posto?
   :exlabel:`ex_mdl-svd-low-rank-norms-singular-values`

<!--en:acf48602-->
1. **Cota de perturbação de Weyl.** Uma atualização $\boldsymbol{\Delta}$, por exemplo uma atualização LoRA de posto $k$, $\mathbf{B}\mathbf{A}$ (nas letras do artigo), altera os valores singulares de uma matriz de pesos $\mathbf{W}$. A desigualdade de Weyl :eqref:`eq_mdl-weyl-singular`, demonstrada na :numref:`subsec_mdl-eckart-young`, limita o quanto eles se deslocam.
    1. Defina $j = 1$ na :eqref:`eq_mdl-weyl-singular` e aplique a desigualdade nas duas direções para deduzir $|\sigma_i(\mathbf{W}+\boldsymbol{\Delta})-\sigma_i(\mathbf{W})|\le\sigma_1(\boldsymbol{\Delta})$ para todo $i$.
    1. Tome $\mathbf{W} = \operatorname{diag}(1, 2)$ e $\boldsymbol{\Delta} = 0.1\,\mathbf{1}\mathbf{1}^\top$. Calcule os valores singulares de $\mathbf{W}+\boldsymbol{\Delta}$ e compare cada variação com $\sigma_1(\boldsymbol{\Delta})$.
    1. Agora seja $\operatorname{rank}\boldsymbol{\Delta}\le k$. A demonstração de Frobenius na :numref:`subsec_mdl-eckart-young` aplica a :eqref:`eq_mdl-weyl-singular` com $j = k+1$ a uma matriz de posto no máximo $k$. Aplique o mesmo passo a $\boldsymbol{\Delta}$ para obter as desigualdades de entrelaçamento $\sigma_{i+k}(\mathbf{W})\le\sigma_i(\mathbf{W}+\boldsymbol{\Delta})$ e $\sigma_{i+k}(\mathbf{W}+\boldsymbol{\Delta})\le\sigma_i(\mathbf{W})$. Use-as para mostrar que os postos de $\mathbf{W}+\boldsymbol{\Delta}$ e $\mathbf{W}$ diferem por no máximo $k$, e que no máximo $k$ valores singulares de $\mathbf{W}+\boldsymbol{\Delta}$ excedem $\sigma_1(\mathbf{W})$, por maior que seja $\sigma_1(\boldsymbol{\Delta})$. Por que a cota de (a) não fornece essas conclusões?
   :exlabel:`ex_mdl-svd-low-rank-weyl-perturbation`

<!--en:e054d0e4-->
1. [code] **Centralização na PCA e o Fashion-MNIST.** Sejam as linhas de $\mathbf{X}\in\mathbb{R}^{n\times d}$ pontos de dados com linha média $\bar{\mathbf{x}}$ e covariância $\mathbf{C}$, como na análise de componentes principais da :numref:`subsec_mdl-pca`.
    1. Mostre que $\tfrac1n\mathbf{X}^\top\mathbf{X} = \mathbf{C}+\bar{\mathbf{x}}\bar{\mathbf{x}}^\top$.
    1. Gere uma nuvem como a da :numref:`subsec_mdl-pca` (300 pontos com desvios padrão 3 e 0.8 ao longo de eixos rotacionados por $\pi/5$) e desloque cada ponto por $c\,(1,-1)/\sqrt2$ para $c\in\{0, 1, 3, 10, 30\}$. Para cada $c$, calcule o principal vetor singular direito dos dados *não centralizados*, seu ângulo em relação ao eixo principal $(\cos\frac\pi5, \sin\frac\pi5)$ e a razão $\sigma_1^2/\sum_i\sigma_i^2$.
    1. Use (a) para prever, a partir dos autovalores de $\mathbf{C}$, o deslocamento no qual o principal vetor singular vira do eixo principal em direção à média.
    1. Use (a) novamente para aproximar a razão $\sigma_1^2/\sum_i\sigma_i^2$ para $c$ grande e encontre seu limite quando $c\to\infty$. Em $c = 10$, a razão fica próxima da razão de variância explicada centralizada. Essa concordância reflete os dados ou o deslocamento escolhido?
    1. Carregue as imagens de teste de camisetas e calças do Fashion-MNIST por meio de `d2l.FashionMNIST`, como na :numref:`sec_mdl-geometry-linear-algebraic-ops`, achate-as em vetores de comprimento 784, centralize-as e calcule os dois primeiros vetores singulares direitos. Trace as duas classes no plano das duas primeiras componentes principais. Que fração da variância essas duas direções retêm? Calcule o ângulo entre $\mathbf{v}_1$ e a diferença das médias das classes $\bar{\mathbf{x}}_{\text{trouser}}-\bar{\mathbf{x}}_{\text{t-shirt}}$, e explique por que as duas direções são próximas, mas não iguais. Por fim, reconstrua uma camiseta a partir de suas primeiras 5, 20 e 50 componentes e informe o erro relativo de cada uma.
   :exlabel:`ex_mdl-svd-low-rank-centering-pca`

<!--en:81a78a47-->
1. [code] **Limite sem regularização ridge e descida de gradiente.** Um modelo linear sobreparametrizado tem mais parâmetros do que equações, de modo que mínimos quadrados têm infinitos minimizadores. O item (a) vale para qualquer forma e posto; (b) e (c) usam $\mathbf{A}\in\mathbb{R}^{m\times n}$ com $m < n$.
    1. Use a forma de filtro da :eqref:`eq_mdl-ridge-filter` para mostrar que $(\mathbf{A}^\top\mathbf{A}+\lambda\mathbf{I})^{-1}\mathbf{A}^\top\to\mathbf{A}^{+}$ quando $\lambda\to0^{+}$, para uma matriz $\mathbf{A}$ de qualquer forma e posto. Por que $(\mathbf{A}^\top\mathbf{A})^{-1}\mathbf{A}^\top$ não existe quando $m<n$?
    1. A descida de gradiente em $\tfrac12\|\mathbf{A}\mathbf{x}-\mathbf{b}\|^2$ com tamanho de passo $0 < \eta < 2/\sigma_1^2$ atualiza $\mathbf{x}_{t+1} = \mathbf{x}_t-\eta\,\mathbf{A}^\top(\mathbf{A}\mathbf{x}_t-\mathbf{b})$. Mostre que $\mathbf{x}_t-\mathbf{x}_0$ permanece no espaço linha de $\mathbf{A}$ e que $\mathbf{x}_t$ converge para $\mathbf{A}^{+}\mathbf{b}+(\mathbf{I}-\mathbf{A}^{+}\mathbf{A})\mathbf{x}_0$. Qual solução a inicialização $\mathbf{x}_0 = \mathbf{0}$ seleciona?
    1. Verifique (a) e (b) para uma matriz gaussiana $\mathbf{A}$ de $20\times50$ e um vetor gaussiano $\mathbf{b}$: execute a descida de gradiente a partir de $\mathbf{x}_0 = \mathbf{0}$ e de um $\mathbf{x}_0$ aleatório, e compare ambos os limites e suas normas com $\mathbf{A}^{+}\mathbf{b}$.
   :exlabel:`ex_mdl-svd-low-rank-ridgeless-gradient-descent`

<!--en:e3255a09-->
1. [code] **Bacia de Newton–Schulz.** A iteração de Newton–Schulz $\mathbf{X}\leftarrow\tfrac12(3\mathbf{X}-\mathbf{X}\mathbf{X}^\top\mathbf{X})$ da :numref:`subsec_mdl-orthogonalized-updates` parte de $\mathbf{X} = \mathbf{M}/\|\mathbf{M}\|_F$.
    1. Seja $\mathbf{X} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ uma SVD reduzida. Mostre diretamente, sem a :eqref:`eq_mdl-odd-polynomial`, que um passo produz $\mathbf{U}\,p(\boldsymbol{\Sigma})\,\mathbf{V}^\top$ com $p(\sigma) = \tfrac12(3\sigma-\sigma^3)$ aplicado a cada elemento da diagonal.
    1. Mostre que $(0,\sqrt3)$ é a bacia imediata de 1: $p$ o leva em $(0, 1]$, e os iterados $p(p(\cdots p(\sigma_0)))$ convergem para 1 para todo $\sigma_0\in(0,\sqrt3)$. Mostre que alguns valores iniciais além de $\sqrt3$ também alcançam 1 (teste $2.15$) e outros não (teste 2). Expanda $p(1-e)$ em potências de $e$. Com que rapidez a distância até 1 encolhe quando já é pequena?
    1. Para uma matriz gaussiana $\mathbf{M}$ de $6\times4$, conte os passos até $\|\mathbf{X}-\mathbf{U}\mathbf{V}^\top\|_F < 10^{-6}$ quando a iteração começa em $\mathbf{M}/c$ com $c = \|\mathbf{M}\|_F$ e com $c = \sigma_1(\mathbf{M})$. Compare ambas as contagens com $\log_{3/2}(1/s_{\min})+4$, em que $s_{\min}$ é o menor valor singular após o reescalonamento. Por que o Muon divide por $\|\mathbf{M}\|_F$ embora $\sigma_1(\mathbf{M})$ economize um passo?
    1. Inicie a iteração em $\mathbf{M}/c$ com $c = \sigma_1(\mathbf{M})/2$ e com $c = \sigma_1(\mathbf{M})/2.5$. Para onde ela converge em cada caso? Explique ambos os resultados com o polinômio $p$ de (b).
   :exlabel:`ex_mdl-svd-low-rank-newton-schulz-basin`

<!--en:62944835-->
1. [code] **Fator polar e Procrustes.** ● A decomposição polar da :eqref:`eq_mdl-polar` escreve uma matriz quadrada como $\mathbf{A} = \mathbf{Q}\mathbf{P}$ com $\mathbf{Q}$ ortogonal e $\mathbf{P}$ simétrica semidefinida positiva.
    1. Mostre que $\mathbf{P} = (\mathbf{A}^\top\mathbf{A})^{1/2}$ é determinada por $\mathbf{A}$ e que $\mathbf{Q}$ é determinada por $\mathbf{A}$ quando $\mathbf{A}$ é invertível. Dê duas decomposições polares diferentes de $\operatorname{diag}(1, 0)$.
    1. Mostre que $\mathbf{Q} = \mathbf{U}\mathbf{V}^\top$ é uma matriz ortogonal mais próxima de $\mathbf{A}$ na norma de Frobenius. Reduza o problema a maximizar $\operatorname{tr}(\mathbf{R}^\top\mathbf{A})$ sobre $\mathbf{R}$ ortogonal.
    1. Dois espaços de embedding que diferem por uma rotação podem ser alinhados a partir de pontos pareados $\mathbf{X},\mathbf{Y}\in\mathbb{R}^{d\times N}$ minimizando $\|\mathbf{R}\mathbf{X}-\mathbf{Y}\|_F$ sobre $\mathbf{R}$ ortogonal. Use (b) para mostrar que o minimizador é o fator polar de $\mathbf{Y}\mathbf{X}^\top$. Teste isso com $d = 50$, $N = 1000$, uma matriz ortogonal aleatória $\mathbf{R}$ (o fator $\mathbf{Q}$ de uma decomposição QR de uma matriz gaussiana), $\mathbf{X}$ gaussiana e $\mathbf{Y} = \mathbf{R}\mathbf{X}+\mathbf{E}$, em que $\mathbf{E}$ tem elementos i.i.d. $\mathcal{N}(0, s^2)$ para $s\in\{0, 0.1, 1, 3\}$. Compare $\|\hat{\mathbf{R}}-\mathbf{R}\|_F/\sqrt d$ para essa estimativa e para a estimativa irrestrita de mínimos quadrados $\mathbf{Y}\mathbf{X}^{+}$.
   :exlabel:`ex_mdl-svd-low-rank-polar-procrustes`

<!--en:e4bbc2a2-->
1. [code] **Localizador de imagem aleatorizado.** ● A SVD aleatorizada da :numref:`subsec_mdl-spectrum-control` multiplica $\mathbf{A}$ por uma matriz gaussiana $\boldsymbol\Omega\in\mathbb{R}^{n\times(k+p)}$, ortonormaliza $\mathbf{Y} = \mathbf{A}\boldsymbol\Omega$ em $\mathbf{Q}$ e trunca a SVD de $\mathbf{Q}^\top\mathbf{A}$ no posto $k$.
    1. Implemente-a. Construa $\mathbf{A}\in\mathbb{R}^{1000\times500}$ como $\mathbf{U}\operatorname{diag}(\sigma_1,\ldots,\sigma_{500})\mathbf{V}^\top$ com $\mathbf{U}$ e $\mathbf{V}$ ortonormais aleatórias, uma vez com o decaimento rápido $\sigma_i = e^{-i/5}$ e outra com o decaimento lento $\sigma_i = 1/i$. Para $k = 20$ e $p\in\{0, 5, 10\}$, divida o erro na norma espectral do resultado de posto $k$ por $\sigma_{k+1}$, o mínimo da :eqref:`eq_mdl-eckart-young`, e tire a média sobre 10 sorteios de $\boldsymbol\Omega$. Por que apenas a sobreamostragem basta para um espectro, mas não para o outro?
    1. Substitua $\mathbf{Y}$ por $(\mathbf{A}\mathbf{A}^\top)^q\mathbf{A}\boldsymbol\Omega$ para $q\in\{1, 2\}$. Como mudam as razões em cada espectro? Explique o efeito de $q$ com os valores singulares de $(\mathbf{A}\mathbf{A}^\top)^q\mathbf{A}$. Quantos produtos com $\mathbf{A}$ ou $\mathbf{A}^\top$ custa cada variante?
   :exlabel:`ex_mdl-svd-low-rank-randomized-range-finder`

<!--en:0cd07d81-->
1. [code] **Limiar rígido ótimo.** ●● O limiar $\tfrac{4}{\sqrt3}\sqrt n\,\sigma_{\text{noise}}$ de :citet:`Gavish.Donoho.2014` decorre do comportamento de uma única componente de sinal. Seja $\mathbf{A} = \theta\,\mathbf{u}\mathbf{v}^\top+\mathbf{N}$ uma matriz de $n\times n$, com vetores unitários $\mathbf{u},\mathbf{v}$, $\theta > 0$ e $\mathbf{N}$ com elementos gaussianos i.i.d. $\mathcal{N}(0, \sigma_{\text{noise}}^2)$. Escreva $x = \theta/(\sqrt n\,\sigma_{\text{noise}})$ e seja $(\sigma_1, \hat{\mathbf{u}}, \hat{\mathbf{v}})$ a principal tripla singular de $\mathbf{A}$, com o sinal do par escolhido de modo que $\mathbf{u}^\top\hat{\mathbf{u}}\ge0$. Quando $n\to\infty$, :citet:`Benaych-Georges.Nadakuditi.2012` mostram que $\sigma_1$ tende à borda do espectro de ruído $2\sqrt n\,\sigma_{\text{noise}}$ e que os vetores singulares tornam-se ortogonais a $\mathbf{u}$ e $\mathbf{v}$ quando $x\le1$, e que, para $x > 1$,

   $$\frac{\sigma_1}{\sqrt n\,\sigma_{\text{noise}}}\to x+\frac1x,\qquad
   (\mathbf{u}^\top\hat{\mathbf{u}})^2\to1-\frac1{x^2},\qquad
   (\mathbf{v}^\top\hat{\mathbf{v}})^2\to1-\frac1{x^2}.$$

   A transição em $x = 1$ é a contrapartida em valores singulares da transição de autovalores em $\beta = \sqrt c$ no Exercício :exref:`ex_mdl-eigendecomposition-spiked-covariance` da :numref:`sec_mdl-eigendecompositions`.

    1. Duas estimativas do sinal $\theta\,\mathbf{u}\mathbf{v}^\top$ são o truncamento de posto um $\sigma_1\hat{\mathbf{u}}\hat{\mathbf{v}}^\top$ e a matriz nula. Expresse o erro quadrático de Frobenius de cada uma em termos de $\theta$, $\sigma_1$, $\mathbf{u}^\top\hat{\mathbf{u}}$ e $\mathbf{v}^\top\hat{\mathbf{v}}$.
    1. Use os limites para mostrar que o truncamento tem o menor erro assintótico exatamente quando $x > \sqrt3$, e que o valor singular em $x = \sqrt3$ é $\tfrac{4}{\sqrt3}\sqrt n\,\sigma_{\text{noise}}$. Quais intensidades de sinal produzem um valor singular acima da borda do ruído que, ainda assim, deve ser descartado?
    1. Verifique (a) e (b) para $n = 500$ e $\sigma_{\text{noise}} = 1/\sqrt n$, com $x\in\{0.5, 1.2, 1.5, \sqrt3, 2, 3\}$ e 10 sorteios para cada valor: compare $\sigma_1$, os cossenos ao quadrado e ambos os erros com seus limites.
   :exlabel:`ex_mdl-svd-low-rank-optimal-hard-threshold`

<!--en:a4371b20-->
[Discussões](https://d2l.discourse.group/t/36826)

<!--en:534fc39e-->
Decomposição em Valores Singulares e Aproximação de Baixo Posto<br>**duas bases ortonormais · quatro subespaços · Eckart–Young e PCA · pseudoinversa e condicionamento · LoRA e Muon**

<!--en:6349d81d-->
::: {.slide title="Por Que uma Única Base Não Basta no Aprendizado Profundo"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:c1455a7b-->
- **Camadas retangulares e tabelas de dados:** matrizes de pesos $\mathbf{W} \in \mathbb{R}^{m \times n}$ e tabelas de dados $\mathbf{X} \in \mathbb{R}^{n \times d}$ não são quadradas, de modo que autovalores não existem.

<!--en:6cda47d3-->
- **Duas bases ortonormais ($\mathbf{V}$ e $\mathbf{U}$):** combinar uma base de entrada $\mathbf{V}$ com uma base de saída $\mathbf{U}$ reduz *toda* matriz a estiramentos não negativos $\mathbf{A}\mathbf{v}_i = \sigma_i\mathbf{u}_i$.

<!--en:e9c0303f-->
- **Compressão de baixo posto:** manter $k = 20$ parcelas de posto 1 de uma foto de gato $400 \times 500$ usa $9\%$ do armazenamento com $8\%$ de erro relativo.

<!--en:5b7ae00f-->
::: {.slide title="A SVD: Rotacionar, Esticar nos Eixos, Rotacionar"}

<!--en:c638361f-->
[A Fatoração]{.kicker}

<!--en:5c02b670-->
- **Teorema ($\mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$):** toda matriz real $m \times n$ fatora-se em $\mathbf{U} \in \mathbb{R}^{m \times m}$ ortogonal (vetores singulares esquerdos $\mathbf{u}_i$), $\boldsymbol{\Sigma} \in \mathbb{R}^{m \times n}$ diagonal com $\sigma_1 \ge \sigma_2 \ge \cdots \ge 0$, e $\mathbf{V} \in \mathbb{R}^{n \times n}$ ortogonal (vetores singulares direitos $\mathbf{v}_i$).

<!--en:ef55f139-->
- **Ação direcional ($\mathbf{A}\mathbf{v}_i = \sigma_i\mathbf{u}_i$):** ler $\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top\mathbf{x}$ da direita para a esquerda rotaciona o referencial de entrada $\{\mathbf{v}_i\}$ sobre os eixos coordenados ($\mathbf{V}^\top$), estica o eixo $i$ por $\sigma_i$ ($\boldsymbol{\Sigma}$) e rotaciona até o referencial de saída $\{\mathbf{u}_i\}$ ($\mathbf{U}$).

<!--en:2721299c-->
::: {.slide title="Formas Completa, Reduzida, Compacta e Diádica da SVD"}

<!--en:c5c8a7c2-->
[Representações da SVD]{.kicker}

<!--en:0279e1f4-->
- **SVD completa vs. reduzida:** a SVD completa mantém matrizes ortogonais quadradas $\mathbf{U}_{m\times m}, \mathbf{V}_{n\times n}$; a SVD reduzida mantém $p = \min(m, n)$ colunas (`full_matrices=False`).

<!--en:a8c3cac7-->
- **SVD compacta ($r = \operatorname{rank}\mathbf{A}$):** mantém apenas os estiramentos positivos $\sigma_1 \ge \cdots \ge \sigma_r > 0$.

<!--en:fb35f186-->
- **Soma diádica:** $\mathbf{A} = \sum_{i=1}^r \sigma_i\mathbf{u}_i\mathbf{v}_i^\top$ ordena produtos externos de posto 1 do mais pesado ao mais leve.

<!--en:33106fe2-->
::: {.slide title="Demonstração de Existência: Teorema Espectral em AᵀA"}

<!--en:04d85825-->
[Por Que a SVD Sempre Existe]{.kicker}

<!--en:1fbc43da-->
- **1. Diagonalizar a matriz de Gram semidefinida positiva $\mathbf{A}^\top\mathbf{A}$:** autovetores ortonormais $\mathbf{v}_1, \ldots, \mathbf{v}_n$ têm autovalores $\lambda_1 \ge \cdots \ge \lambda_n \ge 0$.

<!--en:0a5b5b14-->
- **2. Transportar pela transformação ($\sigma_i = \sqrt{\lambda_i}$):** para $i \le r$, defina $\mathbf{u}_i = \mathbf{A}\mathbf{v}_i/\sigma_i$; para $i > r$, $\|\mathbf{A}\mathbf{v}_i\|^2 = 0 \implies \mathbf{A}\mathbf{v}_i = \mathbf{0}$.

<!--en:3ebde1a3-->
- **3. Ortonormalidade automática:** $\mathbf{u}_i^\top\mathbf{u}_j = \frac{\mathbf{v}_i^\top\mathbf{A}^\top\mathbf{A}\mathbf{v}_j}{\sigma_i\sigma_j} = \delta_{ij}$.

<!--en:ac5ce1c0-->
::: {.slide title="Exemplo Resolvido: SVD do Cisalhamento Defeituoso T"}

<!--en:3edeee5b-->
[SVD à Mão e Numérica]{.kicker}

<!--en:1d57f2ef-->
- **Estiramentos na razão áurea:** para $\mathbf{T} = \left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$, $\mathbf{T}^\top\mathbf{T} = \left(\begin{smallmatrix}1&1\\1&2\end{smallmatrix}\right)$ tem $\operatorname{tr} = 3, \det = 1$ e autovalores $\lambda = (3 \pm \sqrt{5})/2 = \varphi^2, \varphi^{-2}$, em que $\varphi = (1+\sqrt{5})/2 \approx 1.618$, fornecendo $\sigma_1 = \varphi \approx 1.618$ e $\sigma_2 = 1/\varphi \approx 0.618$.

<!--en:ae7a0261-->
- **Ângulos de entrada e de saída:** resolver $(\mathbf{T}^\top\mathbf{T} - \varphi^2\mathbf{I})\mathbf{v}_1 = \mathbf{0}$ produz $\mathbf{v}_1 \propto (1, \varphi)$ a $58.3^\circ$ e $\mathbf{u}_1 = \mathbf{T}\mathbf{v}_1/\varphi \propto (\varphi, 1)$ a $31.7^\circ$, logo $\mathbf{T} = \mathbf{R}_{31.7^\circ}\operatorname{diag}(\varphi, 1/\varphi)\mathbf{R}_{58.3^\circ}^\top$:

<!--en:23abfc76-->
::: {.slide title="Exemplo Resolvido: SVD do Cisalhamento Defeituoso T (cont.)"}

<!--en:3edeee5b-2-->
[SVD à Mão e Numérica]{.kicker}

<!--en:5f55c37e-->
::: {.slide title="Construindo uma SVD Retangular a Partir de AᵀA em Código"}

<!--en:3edeee5b-3-->
[SVD à Mão e Numérica]{.kicker}

<!--en:d138db82-->
Executar a receita da demonstração em uma matriz $3 \times 2$ ($\mathbf{A}^\top\mathbf{A} = \left(\begin{smallmatrix}10&6\\6&14\end{smallmatrix}\right)$, $\lambda = 12 \pm \sqrt{40}$) reproduz `np.linalg.svd` a menos de inversões conjuntas de sinal $(\mathbf{u}_i, \mathbf{v}_i) \mapsto (-\mathbf{u}_i, -\mathbf{v}_i)$:

<!--en:43def4c0-->
**Por que as bibliotecas usam bidiagonalização de Golub–Kahan:** embora $\mathbf{A}^\top\mathbf{A}$ demonstre a existência, formar $\mathbf{A}^\top\mathbf{A}$ em ponto flutuante eleva o número de condicionamento ao quadrado $\kappa(\mathbf{A})^2$ e apaga pequenos valores singulares. Os resolvedores de SVD em produção aplicam transformações ortogonais diretamente a $\mathbf{A}$.

<!--en:6786d638-->
::: {.slide title="Estiramento Máximo, Normas e Relações com Autovalores"}

<!--en:1d0451bf-->
[Valores Singulares vs. Autovalores]{.kicker}

<!--en:895624a0-->
- **Normas a partir dos valores singulares:** $\|\mathbf{A}\|_2 = \max_{\|\mathbf{x}\|=1}\|\mathbf{A}\mathbf{x}\| = \sigma_1$ (atingido em $\mathbf{v}_1$) e $\|\mathbf{A}\|_F^2 = \sum_{i=1}^r \sigma_i^2$.

<!--en:87b68b3b-->
- **Valores singulares $\neq$ módulos dos autovalores:** a matriz recorrente $\mathbf{A} = \left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$ tem $|\lambda_{1,2}| = \sqrt{5} \approx 2.236$, ao passo que $\sigma_1 \approx 3.618, \sigma_2 \approx 1.382$.

<!--en:8800d6ef-->
- **Identidade de volume:** $|\det\mathbf{A}| = \prod_i \sigma_i = \prod_i |\lambda_i| = 5$.

<!--en:e5633e34-->
::: {.slide title="Os Quatro Subespaços Fundamentais a Partir da SVD"}

<!--en:8d124865-->
[Geometria de Subespaços]{.kicker}

<!--en:e24b019b-->
- **Posto exato ($r = \#\{\sigma_i > 0\}$):** matrizes ortogonais preservam dimensão, logo $\operatorname{rank}\mathbf{A} = \operatorname{rank}\boldsymbol{\Sigma} = r$.

<!--en:65b49f33-->
- **Bases ortonormais para os quatro subespaços:**
  - *Espaço linha* $\operatorname{col}(\mathbf{A}^\top) = \operatorname{span}\{\mathbf{v}_1, \ldots, \mathbf{v}_r\} \subseteq \mathbb{R}^n$
  - *Espaço nulo* $\ker(\mathbf{A}) = \operatorname{span}\{\mathbf{v}_{r+1}, \ldots, \mathbf{v}_n\} \subseteq \mathbb{R}^n$
  - *Espaço coluna* $\operatorname{col}(\mathbf{A}) = \operatorname{span}\{\mathbf{u}_1, \ldots, \mathbf{u}_r\} \subseteq \mathbb{R}^m$
  - *Espaço nulo esquerdo* $\ker(\mathbf{A}^\top) = \operatorname{span}\{\mathbf{u}_{r+1}, \ldots, \mathbf{u}_m\} \subseteq \mathbb{R}^m$

<!--en:bcdaf05a-->
- **Bijeção sobre o espaço linha:** $\mathbf{A}$ leva $\mathbf{v}_i \mapsto \sigma_i\mathbf{u}_i$ ($i \le r$) de forma injetora e esmaga $\ker\mathbf{A}$ em zero.

<!--en:ab12972a-->
::: {.slide title="Posto Numérico e Limiarização em Ponto Flutuante"}

<!--en:af221f3a-->
[Geometria de Subespaços na Prática]{.kicker}

<!--en:32f43893-->
- **Zeros exatos não são confiáveis:** o erro de arredondamento perturba os valores singulares por até $\|\mathbf{E}\|_2 \sim \epsilon_{\text{mach}}\sigma_1$ (desigualdade de Weyl), de modo que um zero matemático costuma sair como um número minúsculo em torno de $10^{-15}\sigma_1$ e só ocasionalmente como $0$ exato.

<!--en:bafa107f-->
- **Tolerância padrão de posto:** `np.linalg.matrix_rank` conta os valores singulares que superam $\text{tol} = \sigma_1 \max(m, n)\,\epsilon_{\text{mach}}$:

<!--en:0de1e335-->
::: {.slide title="SVD Truncada e o Teorema de Eckart–Young"}

<!--en:b543f5a2-->
[Melhor Aproximação de Baixo Posto]{.kicker}

<!--en:ffd7cb7c-->
- **SVD truncada de posto $k$:** $\mathbf{A}_k = \sum_{i=1}^k \sigma_i\mathbf{u}_i\mathbf{v}_i^\top$ armazena $k(m + n + 1)$ números em vez de $mn$.

<!--en:2abd922f-->
- **Teorema de Eckart–Young–Mirsky:** $\mathbf{A}_k$ minimiza $\|\mathbf{A} - \mathbf{B}\|$ sobre todas as matrizes com $\operatorname{rank}\mathbf{B} \le k$, tanto na norma espectral ($\sigma_{k+1}$) quanto na de Frobenius ($\sqrt{\sum_{i>k}\sigma_i^2}$).

<!--en:ff4cebcb-->
- **Unicidade:** única na norma de Frobenius sempre que $\sigma_k > \sigma_{k+1}$.

<!--en:08e958b3-->
::: {.slide title="Demonstrando Eckart–Young por Interseção de Subespaços"}

<!--en:446a2f57-->
[Demonstração de Eckart–Young]{.kicker}

<!--en:1c08f8b4-->
- **Contagem de dimensões ($\dim\mathcal{K} + \dim\mathcal{V} > n$):** qualquer concorrente $\mathbf{B}$ com $\operatorname{rank}\mathbf{B} \le k$ tem espaço nulo $\mathcal{K} = \ker\mathbf{B}$ de dimensão pelo menos $n - k$, enquanto $\mathcal{V} = \operatorname{span}\{\mathbf{v}_1, \ldots, \mathbf{v}_{k+1}\}$ tem dimensão $k + 1$.

<!--en:8aa8500f-->
- **Interseção não trivial:** como $(n - k) + (k + 1) = n + 1 > n$, $\mathcal{K} \cap \mathcal{V}$ contém um vetor unitário $\mathbf{x} = \sum_{i=1}^{k+1} c_i\mathbf{v}_i$ ($\sum c_i^2 = 1$) no qual $\mathbf{B}\mathbf{x} = \mathbf{0}$.

<!--en:af7cdcdc-->
- **Cota inferior:** sobre esse $\mathbf{x}$, $\mathbf{A}$ ainda estica por pelo menos $\sigma_{k+1}$:
  $$\|\mathbf{A} - \mathbf{B}\|_2^2 \ge \|\mathbf{A}\mathbf{x}\|^2 = \sum_{i=1}^{k+1} c_i^2\sigma_i^2 \ge \sigma_{k+1}^2$$

<!--en:d2fe36ab-->
::: {.slide title="Desigualdade de Weyl e a Demonstração na Norma de Frobenius"}

<!--en:bbe6e269-->
[Perturbação e Cota de Frobenius]{.kicker}

<!--en:c675117a-->
- **Lema de Weyl:** $\sigma_{i+j-1}(\mathbf{X} + \mathbf{Y}) \le \sigma_i(\mathbf{X}) + \sigma_j(\mathbf{Y})$, comparando $\mathbf{X} + \mathbf{Y}$ com o truncamento de posto $(i+j-2)$ dado por $\mathbf{X}_{i-1} + \mathbf{Y}_{j-1}$.

<!--en:301f86d1-->
- **Estabilidade 1-Lipschitz ($j = 1$):** $|\sigma_i(\mathbf{A} + \mathbf{E}) - \sigma_i(\mathbf{A})| \le \|\mathbf{E}\|_2$.

<!--en:b02dc226-->
- **Demonstração de Frobenius ($j = k + 1$):** $\sigma_i(\mathbf{A} - \mathbf{B}) \ge \sigma_{k+i}(\mathbf{A}) \implies \|\mathbf{A} - \mathbf{B}\|_F^2 \ge \sum_{i>k}\sigma_i^2$.

<!--en:8325b921-->
::: {.slide title="Eckart–Young em uma Fotografia 400×500"}

<!--en:f4d7a406-->
[Compressão de Baixo Posto]{.kicker}

<!--en:0401e6b4-->
- **Decaimento em lei de potência ($\sigma_i \propto i^{-1.1}$):** como imagens naturais têm valores singulares que decaem rapidamente, $k = 20$ díades capturam $99.4\%$ da energia de Frobenius ($8\%$ de erro relativo) usando apenas $9\%$ dos parâmetros, superando em quase $4\times$ a projeção sobre as 20 maiores colunas da imagem ($31\%$ de erro).

<!--en:ee83e44a-->
::: {.slide title="Razão de Energia, Centralização e Remoção de Ruído via SVD"}

<!--en:ac2363f5-->
[Escolhendo o Posto k]{.kicker}

<!--en:fc7bc863-->
- **Razão de energia de Frobenius:** a fração da energia quadrática total retida no posto $k$ determina diretamente o erro relativo de Frobenius:
  $$\text{Energy}(k) = \frac{\sum_{i \le k} \sigma_i^2}{\sum_{i=1}^r \sigma_i^2} = 1 - \frac{\|\mathbf{A} - \mathbf{A}_k\|_F^2}{\|\mathbf{A}\|_F^2}$$

<!--en:6bc9b36e-->
- **Dominância da média e limiar de Gavish–Donoho:** na foto sem centralizar, $\sigma_1^2$ concentra $89\%$ da energia apenas pelo brilho médio; sob ruído aditivo $\mathbf{A} = \mathbf{B} + \mathbf{N}$ ($\sigma_{\text{noise}}$), a limiarização rígida ótima descarta valores singulares abaixo de $\tfrac{4}{\sqrt{3}}\sqrt{n}\,\sigma_{\text{noise}} \approx 2.309\sqrt{n}\,\sigma_{\text{noise}}$.

<!--en:e8285937-->
::: {.slide title="Razão de Energia, Centralização e Remoção de Ruído via SVD (cont.)"}

<!--en:ac2363f5-2-->
[Escolhendo o Posto k]{.kicker}

<!--en:12883fff-->
::: {.slide title="Análise de Componentes Principais via SVD Centralizada"}

<!--en:01a7963e-->
[Redução de Dimensionalidade]{.kicker}

<!--en:71672a77-->
- **Centralize primeiro ($\tilde{\mathbf{X}} = \mathbf{X} - \mathbf{1}\bar{\mathbf{x}}^\top$):** o subespaço afim ótimo $k$-dimensional passa sempre pela média amostral $\bar{\mathbf{x}}$, com covariância $\mathbf{C} = \tfrac{1}{n}\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}} = \tfrac{1}{n}\mathbf{V}\boldsymbol{\Sigma}^\top\boldsymbol{\Sigma}\mathbf{V}^\top$.

<!--en:870e8729-->
- **Variância máxima = erro mínimo:** por Rayleigh e Eckart–Young, os primeiros vetores singulares direitos $\mathbf{v}_1, \ldots, \mathbf{v}_k$ de $\tilde{\mathbf{X}}$ maximizam simultaneamente a variância projetada ($\sigma_i^2/n$) e minimizam o erro de reconstrução:
  $$\tilde{\mathbf{X}}\mathbf{V}_k\mathbf{V}_k^\top = \mathbf{U}_k\boldsymbol{\Sigma}_k\mathbf{V}_k^\top = \tilde{\mathbf{X}}_k$$

<!--en:1ea42704-->
::: {.slide title="Variância da PCA e Erro de Reconstrução em Código"}

<!--en:653250e1-->
[PCA na Prática]{.kicker}

<!--en:e8327347-->
Em uma nuvem de 300 pontos rotacionada de $36^\circ$ com desvios padrão populacionais $3.0$ e $0.8$, a SVD dos dados centralizados recupera o eixo principal e iguala o erro quadrático médio de posto 1 a $\sigma_2^2/n$:

<!--en:e463bb22-->
**O que acontece se você esquecer de centralizar?** Sem subtrair `X.mean(0)`, $\mathbf{v}_1$ aponta da origem para o centro de massa da nuvem $\bar{\mathbf{x}}$ em vez de apontar ao longo de seu eixo de maior dispersão.

<!--en:aa02b9ce-->
::: {.slide title="A Pseudoinversa de Moore–Penrose A⁺"}

<!--en:c3ab6d89-->
[Resolvendo Sistemas Lineares]{.kicker}

<!--en:6941a537-->
- **Invertendo estiramentos não nulos:** para qualquer $\mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top \in \mathbb{R}^{m \times n}$, a *pseudoinversa de Moore–Penrose* $\mathbf{A}^+ \in \mathbb{R}^{n \times m}$ é:
  $$\mathbf{A}^+ = \mathbf{V}\boldsymbol{\Sigma}^+\mathbf{U}^\top$$
  em que $\boldsymbol{\Sigma}^+_{ii} = 1/\sigma_i$ para $\sigma_i > 0$ e $0$ caso contrário.

<!--en:584dadfc-->
- **Mínimos quadrados de norma mínima ($\hat{\mathbf{x}} = \mathbf{A}^+\mathbf{b}$):** nas coordenadas singulares $\mathbf{y} = \mathbf{V}^\top\mathbf{x}$ e $\mathbf{c} = \mathbf{U}^\top\mathbf{b}$, $\|\mathbf{A}\mathbf{x} - \mathbf{b}\|^2 = \sum_{i \le r}(\sigma_i y_i - c_i)^2 + \sum_{i > r} c_i^2$.

<!--en:5a3a695e-->
- **Papéis disjuntos:** tomar $y_i = c_i/\sigma_i$ ($i \le r$) minimiza o resíduo, enquanto anular as coordenadas do espaço nulo $y_i = 0$ ($i > r$) minimiza $\|\mathbf{x}\| = \|\mathbf{y}\|$.

<!--en:b89786e5-->
::: {.slide title="Regressão Ridge como Filtro Espectral"}

<!--en:e5951b8f-->
[Mínimos Quadrados Regularizados]{.kicker}

<!--en:88887837-->
- **Por que pequenos valores singulares são perigosos:** em $\mathbf{A}^+\mathbf{b} = \sum_{i \le r} \frac{\mathbf{u}_i^\top\mathbf{b}}{\sigma_i}\mathbf{v}_i$, dividir por um $\sigma_i$ minúsculo amplifica o ruído de medição ao longo de $\mathbf{u}_i$ por $1/\sigma_i$.

<!--en:dce07e2d-->
- **Fatores de filtro de ridge vs. SVD truncada:** a regressão ridge $\min_{\mathbf{x}} \|\mathbf{A}\mathbf{x} - \mathbf{b}\|^2 + \lambda\|\mathbf{x}\|^2$ (decaimento de pesos) amortece suavemente direções com $\sigma_i^2 \ll \lambda$ em vez de cortá-las abruptamente:
  $$\mathbf{x}_\lambda = (\mathbf{A}^\top\mathbf{A} + \lambda\mathbf{I})^{-1}\mathbf{A}^\top\mathbf{b} = \sum_{i=1}^r \underbrace{\frac{\sigma_i^2}{\sigma_i^2 + \lambda}}_{\text{ridge filter}} \frac{\mathbf{u}_i^\top\mathbf{b}}{\sigma_i}\,\mathbf{v}_i$$

<!--en:476fa6b8-->
::: {.slide title="Regressão Ridge como Filtro Espectral (cont.)"}

<!--en:e5951b8f-2-->
[Mínimos Quadrados Regularizados]{.kicker}

<!--en:dd6280ee-->
::: {.slide title="O Número de Condicionamento κ(A) = σ₁ / σᵣ"}

<!--en:7fee687a-->
[Sensibilidade e Condicionamento]{.kicker}

<!--en:951dbff6-->
- **Razão entre estiramentos extremos:** $\kappa(\mathbf{A}) = \sigma_1/\sigma_r \ge 1$ ($\kappa = 1$ para $\mathbf{Q}$ ortogonal; $\kappa = \infty$ para matrizes singulares).

<!--en:8952f9ff-->
- **Amplificação do erro relativo:** perturbar $\mathbf{A}\mathbf{x} = \mathbf{b}$ por $\delta\mathbf{b}$ amplifica o erro relativo na solução por no máximo $\kappa(\mathbf{A})$: $\frac{\|\delta\mathbf{x}\|}{\|\mathbf{x}\|} \le \kappa(\mathbf{A})\frac{\|\delta\mathbf{b}\|}{\|\mathbf{b}\|}$.

<!--en:334a9eb7-->
- **Quadratura na matriz de Gram:** $\kappa(\mathbf{A}^\top\mathbf{A}) = (\sigma_1/\sigma_r)^2 = \kappa(\mathbf{A})^2$.

<!--en:532e26c1-->
::: {.slide title="Amplificação pelo Condicionamento e Vales Estreitos"}

<!--en:8ac50f08-->
[Condicionamento em Código e Otimização]{.kicker}

<!--en:1a3f826c-->
- **Ziguezague na descida de gradiente:** em $\tfrac{1}{2}\|\mathbf{A}\mathbf{x} - \mathbf{b}\|^2$, as curvas de nível têm razão de eixos $\kappa(\mathbf{A})$ enquanto a hessiana $\mathbf{H} = \mathbf{A}^\top\mathbf{A}$ tem número de condicionamento $\kappa(\mathbf{A})^2$, fazendo a descida de gradiente rebater entre as paredes íngremes do vale.

<!--en:1a4f4500-->
::: {.slide title="LoRA: Adaptação de Baixo Posto de Pesos Pré-Treinados"}

<!--en:c282af95-->
[SVD no Aprendizado Profundo Moderno]{.kicker}

<!--en:66c5e62b-->
- **Atalho paralelo de posto $k$:** o LoRA congela uma matriz de pesos pré-treinada $\mathbf{W} \in \mathbb{R}^{m \times n}$ e aprende uma atualização de posto $k$ dada por $\Delta\mathbf{W} = \mathbf{B}\mathbf{A}$ ($\mathbf{B} \in \mathbb{R}^{m \times k}$, $\mathbf{A} \in \mathbb{R}^{k \times n}$):
  $$\mathbf{h} = \mathbf{W}\mathbf{x} + \mathbf{B}\mathbf{A}\mathbf{x}$$

<!--en:d88c4699-->
- **Compressão de $256\times$ nos parâmetros:** para uma camada de Transformer $4096 \times 4096$ ($16.8\text{M}$ pesos), o posto $k = 8$ treina apenas $k(m+n) = 65{,}536$ parâmetros ($0.39\%$) e funde-se em $\mathbf{W}$ com custo extra zero na inferência.

<!--en:e7632779-->
- **O que diz Eckart–Young:** qualquer atualização completa $\Delta\mathbf{W}_{\text{full}}$ pode ser aproximada dentro de $\sigma_{k+1}(\Delta\mathbf{W}_{\text{full}})$ por um adaptador de posto $k$; o LoRA funciona quando *alguma* atualização de baixo posto alcança perda baixa, achado empírico e não mera consequência de Eckart–Young.

<!--en:bb7116ae-->
::: {.slide title="Decomposição Polar e o Laço de Newton–Schulz do Muon"}

<!--en:3404bb3f-->
[Atualizações Matriciais Ortogonalizadas]{.kicker}

<!--en:848c8ee2-->
- **Fator polar ($\mathbf{Q} = \mathbf{U}\mathbf{V}^\top$):** matriz ortogonal mais próxima ($\sigma_i \to 1$), usada pelo Muon para atualizar todas as direções ativas em escala unitária.

<!--en:16ebe4d9-->
- **Laço de Newton–Schulz por produtos matriciais:** iterar $\mathbf{X}_{t+1} = \tfrac{1}{2}(3\mathbf{X}_t - \mathbf{X}_t\mathbf{X}_t^\top\mathbf{X}_t)$ a partir de $\mathbf{M}/\|\mathbf{M}\|_F$ aplica $p(\sigma) = \tfrac{1}{2}(3\sigma - \sigma^3) \to 1$.

<!--en:01874494-->
::: {.slide title="Decomposição Polar e o Laço de Newton–Schulz do Muon (cont.)"}

<!--en:3404bb3f-2-->
[Atualizações Matriciais Ortogonalizadas]{.kicker}

<!--en:caa05cc5-->
::: {.slide title="Normalização Espectral e Medindo o Decaimento"}

<!--en:12a018c4-->
[Controlando e Auditando Espectros]{.kicker}

<!--en:4324e5b6-->
- **Controle de Lipschitz via $\sigma_1 = \|\mathbf{W}\|_2$:** como $\|\mathbf{W}\mathbf{x} - \mathbf{W}\mathbf{x}'\| \le \sigma_1\|\mathbf{x} - \mathbf{x}'\|$, a normalização espectral divide $\mathbf{W}$ por uma estimativa de $\sigma_1$ acompanhada por 1 passo de iteração de potências alternada ($\mathbf{u} \leftarrow \mathbf{W}\mathbf{v}$, $\mathbf{v} \leftarrow \mathbf{W}^\top\mathbf{u}$) por atualização.

<!--en:0cf125e8-->
- **O baixo posto deve ser medido, não suposto:** comparar uma matriz de ruído gaussiano de $400 \times 500$ com nossa fotografia de gato centralizada mostra por que a compressão de baixo posto exige decaimento espectral:

<!--en:77589ef0-->
::: {.slide title="Teste de Conceitos: SVD, Eckart–Young e Condicionamento"}

<!--en:26a317d8-->
[Teste de Conceitos]{.kicker}

<!--en:f2fddd7e-->
1. **Valores singulares vs. autovalores:** para $\mathbf{A} = \left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$ com autovalores $2 \pm i$ ($|\lambda| = \sqrt{5}$), seus valores singulares são iguais a $\sqrt{5}$? Como $\sigma_1, \sigma_2$ se relacionam com $\det\mathbf{A} = 5$?

<!--en:e4ee50ac-->
2. **Número de condicionamento do cisalhamento:** o cisalhamento $\mathbf{T} = \left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$ tem valores singulares $\sigma_1 = \varphi$ e $\sigma_2 = 1/\varphi$ ($\varphi \approx 1.618$). Quais são $\kappa(\mathbf{T})$ e $\kappa(\mathbf{T}^\top\mathbf{T})$?

<!--en:56eaab30-->
3. **Pseudoinversa subdeterminada:** qual solução $\hat{\mathbf{x}} = \mathbf{A}^+\mathbf{b}$ a pseudoinversa retorna para a única equação $x_1 + x_2 = 2$, e por quê?

<!--en:51647851-->
**Respostas:**
**1.** Não: $\mathbf{A}^\top\mathbf{A} = \left(\begin{smallmatrix}2&-1\\-1&13\end{smallmatrix}\right)$ tem autovalores $\sigma_{1,2}^2 = (15 \pm 5\sqrt{5})/2$, fornecendo $\sigma_1 \approx 3.618$ e $\sigma_2 \approx 1.382$; seu produto é $\sigma_1\sigma_2 = 5 = |\det\mathbf{A}| = |\lambda_1\lambda_2|$.
**2.** $\kappa(\mathbf{T}) = \sigma_1/\sigma_2 = \varphi / (1/\varphi) = \varphi^2 \approx 2.618$, e formar a matriz de Gram eleva esse valor ao quadrado para $\kappa(\mathbf{T}^\top\mathbf{T}) = \varphi^4 \approx 6.854$.
**3.** $\hat{\mathbf{x}} = (1, 1)$, o único ponto sobre a reta $x_1 + x_2 = 2$ mais próximo da origem (componente nula ao longo do vetor do espaço nulo $(1, -1)$).

<!--en:bdfd89ce-->
::: {.slide title="Resumo: Decomposição em Valores Singulares"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:90899ac6-->
| Conceito / ferramenta | Expressão matemática | Propriedade central e papel no aprendizado profundo |

<!--en:7e10e6bb-->
| **SVD e soma diádica** | $\mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top = \sum_{i=1}^r \sigma_i\mathbf{u}_i\mathbf{v}_i^\top$ | Existe para qualquer matriz de $m \times n$; $\mathbf{A}\mathbf{v}_i = \sigma_i\mathbf{u}_i$ com $\sigma_i = \sqrt{\lambda_i(\mathbf{A}^\top\mathbf{A})}$ |

<!--en:a31b6905-->
| **Quatro subespaços e normas** | $r = \#\{\sigma_i > 0\}$, $\|\mathbf{A}\|_2 = \sigma_1$, $\|\mathbf{A}\|_F^2 = \sum \sigma_i^2$ | $\mathbf{v}_{1..r}$ geram o espaço linha, $\mathbf{v}_{r+1..n}$ o espaço nulo, $\mathbf{u}_{1..r}$ o espaço coluna, $\mathbf{u}_{r+1..m}$ o espaço nulo à esquerda |

<!--en:6dcfc3e0-->
| **Eckart–Young e PCA** | $\|\mathbf{A} - \mathbf{A}_k\|_2 = \sigma_{k+1}$, $\|\mathbf{A} - \mathbf{A}_k\|_F^2 = \sum_{i>k} \sigma_i^2$ | A SVD truncada $\mathbf{A}_k$ é a aproximação ótima de posto $k$; em dados centralizados $\tilde{\mathbf{X}}_k$ fornece a PCA |

<!--en:46013541-->
| **Pseudoinversa e ridge** | $\mathbf{A}^+ = \mathbf{V}\boldsymbol{\Sigma}^+\mathbf{U}^\top$, filtro $\frac{\sigma_i^2}{\sigma_i^2 + \lambda}$ | $\hat{\mathbf{x}} = \mathbf{A}^+\mathbf{b}$ é o ajuste de mínimos quadrados de norma mínima; ridge amortece ruído de pequenos $\sigma_i$ |

<!--en:507f86d3-->
| **Número de condicionamento $\kappa(\mathbf{A})$** | $\kappa(\mathbf{A}) = \sigma_1/\sigma_r$, $\frac{\|\delta\mathbf{x}\|}{\|\mathbf{x}\|} \le \kappa\frac{\|\delta\mathbf{b}\|}{\|\mathbf{b}\|}$ | Limita a amplificação de erro e o alongamento do vale; $\kappa(\mathbf{A}^\top\mathbf{A}) = \kappa(\mathbf{A})^2$ |

<!--en:a15e9770-->
| **LoRA, Muon e Lipschitz** | $\Delta\mathbf{W} = \mathbf{B}\mathbf{A}$, $\mathbf{Q} = \mathbf{U}\mathbf{V}^\top$, $\mathbf{W}/\sigma_1$ | O LoRA comprime adaptadores; Newton–Schulz calcula $\mathbf{U}\mathbf{V}^\top$ para o Muon; $\sigma_1$ limita o estiramento da camada |
