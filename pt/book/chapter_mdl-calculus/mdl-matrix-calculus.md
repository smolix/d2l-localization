<!--en:f4c72ea5-->
# Cálculo Matricial

<!--en:73790c9f-->
Nas duas últimas seções, tratamos uma perda como função de variáveis escalares. Na :numref:`sec_mdl-multivariable_calculus`, montamos seu gradiente como uma coluna de derivadas parciais e, na :numref:`sec_mdl-chain-rule-graphs`, calculamos essa coluna por meio de uma passagem reversa através de um grafo com um único número por nó. Uma rede neural, contudo, não é escrita em escalares: cada camada leva um vetor em um vetor, e seus pesos formam uma matriz. Qual é a derivada de uma perda em relação a um vetor ou a uma matriz, e como a calculamos para uma camada inteira de uma só vez?

<!--en:a9950bb3-->
Uma rede pequena o bastante para ser calculada à mão mostra do que precisamos. Considere uma rede com duas entradas, duas unidades ocultas ReLU e uma saída,

<!--en:3d87584d-->
em que $\boldsymbol\varphi$ aplica $\max(0,\cdot)$ a cada elemento. Em $\mathbf x=(1,1)$, as pré-ativações valem $\mathbf W_1\mathbf x+\mathbf b=(3,-2)$, de modo que a segunda unidade oculta está desligada, o vetor oculto é $(3,0)$ e a saída vale $g=6$. Um passo de treinamento levanta três perguntas sobre essa saída. Primeiro, se a entrada se desloca por um pequeno $\boldsymbol\delta$, a saída muda em $2\delta_1+4\delta_2$, uma linha de dois números que é a transposta do gradiente coluna. Segundo, se a matriz de pesos se desloca por $\Delta\mathbf W_1$, a saída muda em $2\,\Delta W_{11}+2\,\Delta W_{12}$ e não muda nada através da segunda linha, de modo que a derivada em relação a uma matriz é ela própria uma matriz, $\left(\begin{smallmatrix}2&2\\0&0\end{smallmatrix}\right)$. Terceiro, a camada oculta $\mathbf x\mapsto\boldsymbol\varphi(\mathbf W_1\mathbf x+\mathbf b)$ leva um vetor em um vetor. Nem uma inclinação escalar nem um vetor gradiente descrevem sua derivada; ainda assim, a saída depende de $\mathbf W_1$ apenas por meio dessa camada.

<!--en:9896c009-->
Derivadas como essas são surpreendentemente fáceis de errar à mão. Se você esquecer uma transposta em uma matriz quadrada de pesos, as dimensões continuam compatíveis, nenhum erro é acusado e o treinamento simplesmente desanda. Tabelas de referência de derivadas matriciais chegam a centenas de fórmulas, mas consultar tabelas pouco protege contra esse tipo de deslize.

<!--en:1fb10f31-->
Esta seção responde às três perguntas com um único objeto e um único princípio. A derivada de uma aplicação com valores vetoriais é uma matriz, a *jacobiana*, definida como a melhor aproximação linear da aplicação. Compor aplicações multiplica suas jacobianas, de modo que a derivada de uma rede torna-se um produto de matrizes, uma por camada. Todo gradiente de que uma camada precisa (formas lineares e quadráticas, mínimos quadrados, produtos matriciais e softmax) decorre então de um único método: escrever a variação de primeira ordem da função e ler o gradiente como seu coeficiente. Esse mesmo método produz a passagem reversa de cada camada usada na :numref:`sec_backprop`, bem como $\mathbf p-\mathbf y$, o gradiente do classificador na :numref:`subsec_softmax_and_derivatives`.

<!--en:da468fe6-->
Vale guardar três resultados: o produto de jacobianas :eqref:`eq_mdl-jacobian-product`, a regra de que um gradiente sempre tem a mesma forma de sua variável e a regra reversa :eqref:`eq_mdl-matmul-vjp` para um produto matricial. Você pode pular a demonstração da regra da cadeia em uma primeira leitura, mas não o método diferencial (:numref:`subsec_mdl-differential-method`), pois tudo o que vem depois apoia-se nele.

<!--en:857f9054-->
Utilizamos as seguintes importações ao longo desta seção.

<!--en:85828374-->
## A Jacobiana

<!--en:034d0cbc-->
### A Melhor Aproximação Linear

<!--en:e8b70472-->
Perto de $\mathbf x=(1,1)$, a camada oculta da nossa rede é afim, de modo que sua aproximação linear é exata ali e não deixa erro algum para estudar. Comecemos, portanto, com uma aplicação curva que reutilizaremos como exemplo corrente aqui e na próxima seção, voltando à rede assim que a definição estiver estabelecida:

<!--en:57c9a288-->
Em $\mathbf x_0$, a aplicação assume o valor $\mathbf f(\mathbf x_0)=(0.9794,\ 0.6250)$. Cada uma das duas saídas possui duas derivadas parciais: $\partial f_1/\partial x=1$, $\partial f_1/\partial y=\cos y=0.8776$, $\partial f_2/\partial x=x=0.5$ e $\partial f_2/\partial y=1$. Organizamos esses quatro números em uma matriz com uma linha por saída e uma coluna por entrada,

<!--en:fec0a449-->
A coluna $j$ registra como ambas as saídas respondem quando a entrada $j$ se move. Essa matriz é a derivada de $\mathbf f$ em $\mathbf x_0$, no sentido de que $\mathbf f(\mathbf x_0+\boldsymbol\delta)\approx\mathbf f(\mathbf x_0)+\mathbf J\boldsymbol\delta$ para $\boldsymbol\delta$ pequeno, e nenhuma outra matriz aproxima $\mathbf f$ tão bem.

<!--en:5b6eb18a-->
Em uma variável, a derivada é a inclinação do melhor ajuste por reta, $f(x+\delta)\approx f(x)+f'(x)\,\delta$. A generalização para valores vetoriais apoia-se na mesma aproximação local. Dizemos que $\mathbf f:\mathbb R^n\to\mathbb R^m$ é *diferenciável* em $\mathbf x$ se existe uma matriz $\mathbf J\in\mathbb R^{m\times n}$ tal que

<!--en:d2d1660b-->
significando que o erro do modelo linear $\mathbf f(\mathbf x)+\mathbf J\boldsymbol\delta$ dividido por $\|\boldsymbol\delta\|$ tende a zero quando $\boldsymbol\delta\to\mathbf 0$. Sempre que tal matriz existe, ela é única. Nós a chamamos de *jacobiana* $\mathbf J_{\mathbf f}(\mathbf x)$, e seus elementos são simplesmente as derivadas parciais:

<!--en:03a5d172-->
Para ver o porquê, substitua a perturbação $\boldsymbol\delta=t\,\mathbf e_j$ (um pequeno passo ao longo do eixo coordenado $j$) na :eqref:`eq_mdl-jacobian-linearization` e examine a componente $i$. Dividir por $t$ e fazer $t\to0$ deixa $\partial f_i/\partial x_j$ na posição $(i,j)$, independentemente de qual matriz $\mathbf J$ tenhamos tomado de partida. As derivadas parciais fornecem, portanto, os elementos de $\mathbf J$, enquanto a aproximação linear é o que a define.

<!--en:5c101401-->
A existência isolada das derivadas parciais não garante diferenciabilidade. Considere a função $f(x,y)=2xy/(x^2+y^2)$ com $f(0,0)=0$ da :numref:`subsec_mdl-gradient`: ambas as parciais valem $0$ na origem, mas $f$ é igual a $1$ em toda a diagonal $x=y$. A única candidata a jacobiana é o vetor linha nulo, cujo erro de aproximação ao longo da diagonal permanece igual a $1$ por menor que seja $\boldsymbol\delta$, de modo que $f$ não possui jacobiana na origem. A continuidade das derivadas parciais basta para excluir tal comportamento: se toda parcial $\partial f_i/\partial x_j$ existe em uma vizinhança de $\mathbf x$ e é contínua em $\mathbf x$, então $\mathbf f$ é diferenciável em $\mathbf x$ :cite:`Rudin.1976`.

<!--en:d6346454-->
A :numref:`fig_mdl-cal-jacobian-ellipse` ilustra geometricamente a definição: perto de $\mathbf x_0$, a aplicação comporta-se como sua jacobiana. Um círculo de raio $r$ em torno de $\mathbf x_0$ é levado quase sobre a elipse $\mathbf f(\mathbf x_0)+\mathbf J\boldsymbol\delta$ ($\|\boldsymbol\delta\|=r$), cujos semieixos são $r$ vezes os valores singulares de $\mathbf J$ (como mostrado na :numref:`sec_mdl-svd-low-rank`, qualquer matriz leva o círculo unitário em uma elipse com esses semieixos). Aqui os valores singulares são $1.706$ e $0.329$, de modo que o círculo de raio $0.35$ transforma-se em uma elipse com semieixos $0.60$ e $0.12$. A maior distância entre a imagem verdadeira e a elipse é $0.061$ em $r=0.35$ e $0.015$ em $r=0.175$: reduzir o raio pela metade corta a diferença por quatro.

<!--en:6e36b754-->
![Uma aplicação diferenciável é localmente sua jacobiana. Dois círculos de raios $0.35$ e $0.175$ em torno de $\mathbf x_0=(0.5,0.5)$ (esquerda) e suas imagens por $\mathbf f(x,y)=(x+\sin y,\ y+x^2/2)$ (direita, azul) comparadas às elipses $\mathbf f(\mathbf x_0)+\mathbf J(\mathbf x_0)\boldsymbol\delta$ (laranja, tracejado). Os semieixos de cada elipse são o raio multiplicado pelos valores singulares $1.71$ e $0.33$ de $\mathbf J$. Reduzir o raio pela metade corta o maior desvio entre imagem e elipse de $0.061$ para $0.015$, o resto $o(\|\boldsymbol\delta\|)$.](../img/mdl-cal-jacobian-ellipse.svg)

<!--en:52fa1559-->
A definição garante que o erro do modelo linear dividido por $\|\boldsymbol\delta\|$ tende a zero, mas não informa com que rapidez. Vamos reduzir uma perturbação dez vezes por etapa e inspecionar essa razão.

<!--en:c916787b-->
A razão cai de $0.09$ para $0.009$, $0.0009$ e $0.00009$. Ela tende a zero, confirmando o resto $o(\|\boldsymbol\delta\|)$ da definição. Observe que ela também cai dez vezes a cada redução de dez vezes em $\|\boldsymbol\delta\|$, o que significa que o próprio erro cai cem vezes e é $O(\|\boldsymbol\delta\|^2)$. A definição promete apenas a primeira propriedade; o decaimento quadrático mais rápido vale porque $\mathbf f$ possui segundas derivadas contínuas.

<!--en:aaee95f0-->
### Gradientes, Hessianas e a Forma de uma Derivada

<!--en:99eab6cd-->
Tanto o gradiente quanto a hessiana da :numref:`sec_mdl-multivariable_calculus` são casos particulares da jacobiana. Enxergá-los assim resolve uma dúvida de forma que aparece em toda dedução manual: se uma derivada é linha ou coluna, e como deve ser organizada uma derivada em relação a uma matriz.

<!--en:3c0fda6b-->
Para uma função escalar $f:\mathbb R^n\to\mathbb R$ ($m=1$), a jacobiana é uma única linha, $\partial f/\partial\mathbf x=[\partial f/\partial x_1,\ldots,\partial f/\partial x_n]$, e a :eqref:`eq_mdl-jacobian-linearization` torna-se a expansão de primeira ordem $f(\mathbf x+\boldsymbol\delta)\approx f(\mathbf x)+(\partial f/\partial\mathbf x)\,\boldsymbol\delta$. Na :numref:`sec_mdl-multivariable_calculus`, escrevemos o gradiente como vetor coluna. Os dois são simplesmente transpostos um do outro,

<!--en:a2b3c086-->
e utilizamos ambos neste livro, cada qual para sua finalidade. Jacobianas de aplicações vetoriais têm forma $m\times n$, com uma linha por saída, de modo que a regra da cadeia abaixo compõe-se de forma limpa sem transpostas. Gradientes de funções escalares são vetores coluna, $\nabla_{\mathbf x}f$, compartilhando a forma de $\mathbf x$ para que um otimizador possa subtraí-los diretamente. Na nossa rede de abertura, $\partial g/\partial\mathbf x=(2,\ 4)$ é uma jacobiana $1\times2$, enquanto $\nabla_{\mathbf x}g=(2,4)^\top$ é o gradiente coluna.

<!--en:09191df4-->
Uma função escalar de uma matriz $\mathbf W\in\mathbb R^{p\times q}$ precisa de mais uma convenção. Definimos seu gradiente $\nabla_{\mathbf W}f$ como a matriz $p\times q$ de elementos $\partial f/\partial W_{ij}$, reproduzindo a forma de $\mathbf W$. A expansão de primeira ordem escreve-se então

<!--en:6ed0c8ac-->
em que o produto interno $\langle\cdot,\cdot\rangle$ multiplica duas matrizes de mesma forma elemento a elemento e soma os produtos, exatamente como o produto escalar usual das matrizes achatadas em vetores. Em palavras, a variação de primeira ordem em $f$ é a soma sobre todos os elementos de “sensibilidade vezes deslocamento”. Em nosso exemplo de abertura, $\nabla_{\mathbf W_1}g$ é a matriz $2\times2$ dada por $\left(\begin{smallmatrix}2&2\\0&0\end{smallmatrix}\right)$, e $\langle\nabla_{\mathbf W_1}g,\Delta\mathbf W_1\rangle=2\,\Delta W_{11}+2\,\Delta W_{12}$ recupera a variação encontrada antes. Isso nos dá uma verificação única de coerência para todas as fórmulas desta seção: um gradiente sempre tem a mesma forma de sua variável. Se um gradiente deduzido não tiver, falta uma transposta.

<!--en:485f2187-->
Diferenciar mais uma vez faz surgir a hessiana. O campo gradiente $\nabla f:\mathbb R^n\to\mathbb R^n$ é ele próprio uma aplicação vetorial, e sua jacobiana é a matriz das segundas derivadas parciais, a hessiana $\mathbf H_f$, cujos elementos são $[\mathbf H_f]_{ij}=\partial^2 f/\partial x_i\partial x_j$. Rigorosamente falando, $[\mathbf J_{\nabla f}]_{ij}=\partial^2 f/\partial x_j\partial x_i$ toma as duas derivadas na ordem oposta, mas ambas coincidem — e $\mathbf H_f$ é simétrica — sempre que as parciais mistas são contínuas (o teorema de Clairaut–Schwarz da :numref:`sec_mdl-multivariable_calculus`).

<!--en:c2908534-->
## A Regra da Cadeia para Jacobianas

<!--en:97899d81-->
Uma rede neural é uma composição de camadas. Em um grafo de escalares, a regra da cadeia somava o produto das derivadas sobre todos os caminhos de uma entrada até uma saída (:numref:`subsec_mdl-chain-rule-paths`). Quando as camadas são aplicações vetoriais, essa soma sobre caminhos torna-se um produto de matrizes.

<!--en:98da1538-->
### Composição como Produto de Matrizes

<!--en:58801f19-->
**Proposição (regra da cadeia).** *Se $\mathbf f:\mathbb R^n\to\mathbb R^p$ é diferenciável em $\mathbf x$ e $\mathbf g:\mathbb R^p\to\mathbb R^m$ é diferenciável em $\mathbf f(\mathbf x)$, então $\mathbf g\circ\mathbf f$ é diferenciável em $\mathbf x$ e*

<!--en:70d285b2-->
**Demonstração.** Escreva $\mathbf y=\mathbf f(\mathbf x)$, $\mathbf A=\mathbf
J_{\mathbf f}(\mathbf x)$ e $\mathbf B=\mathbf J_{\mathbf g}(\mathbf y)$. A ideia consiste simplesmente em substituir o modelo linear de $\mathbf f$ no modelo linear de $\mathbf g$. Pela :eqref:`eq_mdl-jacobian-linearization`, $\mathbf f(\mathbf x+\boldsymbol\delta)=\mathbf y+\mathbf A\boldsymbol\delta
+o(\|\boldsymbol\delta\|)$. Chamando esse deslocamento de $\boldsymbol\eta=\mathbf A\boldsymbol\delta+o(\|\boldsymbol\delta\|)$ e passando-o a $\mathbf g$, obtemos

<!--en:f9e388d4-->
A segunda igualdade apoia-se em dois fatos. Primeiro, multiplicar um resto $o(\|\boldsymbol\delta\|)$ pela matriz fixa $\mathbf B$ mantém esse termo como $o(\|\boldsymbol\delta\|)$. Segundo, como $\|\boldsymbol\eta\|\le\|\mathbf A\|\,\|\boldsymbol\delta\|+o(\|\boldsymbol\delta\|)$ é limitado por um múltiplo constante de $\|\boldsymbol\delta\|$, o resto $o(\|\boldsymbol\eta\|)$ proveniente de $\mathbf g$ também é $o(\|\boldsymbol\delta\|)$; este é o único passo que não é puramente algébrico. O coeficiente de $\boldsymbol\delta$ é, portanto, uma matriz que satisfaz a :eqref:`eq_mdl-jacobian-linearization` e, por unicidade, é a jacobiana da composta: $\mathbf J_{\mathbf g\circ\mathbf f}=\mathbf B\mathbf A$. $\blacksquare$

<!--en:45fafdb2-->
Examinar um único elemento do produto recupera a soma escalar sobre caminhos: $[\mathbf B\mathbf A]_{ik}=\sum_j (\partial g_i/\partial y_j)(\partial f_j/\partial x_k)$ soma, sobre todas as variáveis intermediárias $y_j$, o produto das derivadas ao longo de cada caminho de $x_k$ até $g_i$.

<!--en:8b504874-->
### A Jacobiana de uma Rede

<!--en:68938a3f-->
Retornando à nossa rede de abertura, podemos enxergá-la como a composição de três aplicações: a transformação afim $\mathbf a=\mathbf W_1\mathbf x+\mathbf b$, a ativação ReLU $\mathbf h=\boldsymbol\varphi(\mathbf a)$ e a saída linear $g=\mathbf w_2^\top\mathbf h$. A primeira aplicação já é afim, de modo que sua jacobiana é $\mathbf W_1$; o viés desloca o valor sem alterar a inclinação. A ReLU atua sobre cada elemento de forma independente, com inclinação $1$ onde $a_i>0$ e $0$ onde $a_i<0$, logo sua jacobiana é a matriz diagonal $\operatorname{diag}(\mathbf m)$ formada pela *máscara* $\mathbf m$ dessas inclinações. Por fim, a aplicação de saída tem jacobiana $\mathbf w_2^\top$. Em $\mathbf x=(1,1)$, onde $\mathbf a=(3,-2)$ e $\mathbf m=(1,0)$, a regra da cadeia multiplica os três fatores:

<!--en:1ead6a0f-->
A máscara zera o segundo elemento de $\mathbf w_2^\top$, de modo que a segunda linha de $\mathbf W_1$ nunca chega à saída: os pesos de uma unidade inativa não contribuem em nada para a derivada (:numref:`fig_mdl-cal-relu-net-jacobian`). A linha resultante $(2,4)$ coincide com a variação $2\delta_1+4\delta_2$ da abertura. Em uma entrada diferente, a máscara muda e, com ela, a jacobiana. Por exemplo, em $\mathbf x=(2,-3)$ as pré-ativações são $(-4,5)$, a máscara inverte-se para $(0,1)$ e $\mathbf J_g=(0,\ -1)\,\mathbf W_1=(-3,\ 1)$. Como a ReLU é linear por partes, uma diferença finita ao longo de cada eixo reproduz exatamente esses elementos para qualquer passo pequeno o suficiente para manter a máscara fixa (exercício :exref:`ex_mdl-matrix-calculus-relu-jacobian`).

<!--en:e51639d5-->
![A jacobiana da rede ReLU 2-2-1 em $\mathbf x=(1,1)$ é o produto de três matrizes. A pré-ativação da segunda unidade é $-2$, logo seu elemento na máscara vale $0$ e a segunda linha de $\mathbf W_1$ nunca alcança a saída: $\mathbf J_g=\mathbf w_2^\top\operatorname{diag}(1,0)\,\mathbf W_1=(2,\ 4)$.](../img/mdl-cal-relu-net-jacobian.svg)

<!--en:20bd6e44-->
Todo perceptron multicamadas é construído com esses mesmos dois tipos de fatores. Uma camada densa $\mathbf x\mapsto\mathbf W\mathbf x$ tem jacobiana $\mathbf W$. Uma ativação elemento a elemento $\boldsymbol\varphi(\mathbf x)=(\varphi(x_1),\ldots,\varphi(x_n))$ não acopla coordenadas distintas, de modo que sua jacobiana é diagonal: $\mathbf J_{\boldsymbol\varphi}(\mathbf x)=\operatorname{diag}\bigl(\varphi'(x_1),\ldots,\varphi'(x_n)\bigr)$. Isso supõe que $\varphi$ seja diferenciável em cada $x_i$; a ReLU não possui derivada em $0$, ponto em que os frameworks atribuem um valor fixo por convenção (:numref:`sec_mdl-tangent-fails`). Uma rede de profundidade $K$ é uma composição $\mathbf f=\mathbf f_K\circ\cdots\circ\mathbf f_1$, e iterar a :eqref:`eq_mdl-jacobian-chain` transforma sua derivada em um único produto,

<!--en:407c25d6-->
com cada fator avaliado na entrada de sua própria camada. Para camadas densas e ativações alternadas, isso se torna $\mathbf J=\operatorname{diag}(\boldsymbol\varphi_K')\,\mathbf W_K\cdots
\operatorname{diag}(\boldsymbol\varphi_1')\,\mathbf W_1$: matrizes de pesos intercaladas com matrizes diagonais. Como multiplicar um vetor por uma matriz diagonal apenas reescalona cada elemento, cada fator de ativação custa $O(n)$ operações em vez de $O(n^2)$.

<!--en:d9a0f71e-->
Vamos agora definir a rede 2-2-1 em código, que reutilizaremos mais adiante na seção, e comparar o produto $\mathbf w_2^\top\operatorname{diag}(\mathbf m)\mathbf W_1$ com o gradiente retornado pela diferenciação automática.

<!--en:d7a68f3f-->
Ambas as linhas imprimem $(2,4)$, como esperado.

<!--en:2baa70c8-->
O produto :eqref:`eq_mdl-jacobian-product` também nos informa quão grande ou pequena uma derivada pode ficar ao atravessar uma rede profunda. Quando todos os fatores são a mesma matriz $\mathbf W$ (como em uma rede recorrente que aplica uma mesma matriz de pesos a cada passo, ignorando as ativações), o produto simplifica-se para $\mathbf W^K$. Para uma matriz diagonalizável $\mathbf W=\mathbf V\boldsymbol\Lambda\mathbf V^{-1}$, temos $\mathbf W^K=\mathbf V\boldsymbol\Lambda^K\mathbf V^{-1}$, de modo que para $K$ grande sua norma cresce ou encolhe como $|\lambda_{\max}|^K$, em que $\lambda_{\max}$ é o autovalor de maior módulo: $0.9^{50}\approx0.005$, ao passo que $1.1^{50}\approx117$. Essa escala exponencial constitui o problema do desaparecimento e da explosão de gradientes em redes profundas e recorrentes (:numref:`sec_numerical_stability`, :numref:`sec_bptt`). Tenha em mente que $|\lambda_{\max}|^K$ descreve apenas a taxa assintótica. Quando os autovetores em $\mathbf V$ estão longe de ser ortogonais, o produto pode crescer por muitos passos antes de por fim decair (:numref:`subsec_mdl-transient-growth`), e um produto de fatores distintos é governado pelos valores singulares em vez dos autovalores (:numref:`subsec_mdl-jacobian-products`).

<!--en:9b2e77ec-->
Observe, contudo, uma limitação importante da :eqref:`eq_mdl-jacobian-product` para o treinamento: ela fornece a derivada em relação à *entrada*. As matrizes de pesos $\mathbf W_k$ aparecem nela como fatores fixos e não como variáveis, de modo que ela ainda não informa como a saída muda quando um peso varia. Calcular gradientes em relação aos pesos exige mais uma regra por camada, que a :numref:`subsec_mdl-layer-vjp` deduz e aplica a esta mesma rede.

<!--en:79443745-->
### A Ordem de Multiplicação

<!--en:a3fdaf4e-->
Como a multiplicação de matrizes é associativa, podemos agrupar o produto :eqref:`eq_mdl-jacobian-product` em qualquer ordem e obter exatamente a mesma matriz. Ainda assim, parentetizações diferentes diferem enormemente em custo, por um fator que cresce com a largura da rede. No treinamento, queremos o gradiente de uma perda escalar $\ell$, de modo que a cadeia começa à esquerda com um vetor linha: a jacobiana $1\times h$ dada por $\mathbf u^\top=\partial\ell/\partial\mathbf h_K$ da perda em relação à saída $\mathbf h_K$ da última camada. Multiplicar pela esquerda mantém todo resultado intermediário como um vetor linha, fazendo de cada etapa um produto matriz–vetor. Multiplicar pela direita, em contrapartida, forma produtos matriz–matriz caros ao longo de todo o percurso até que o vetor linha finalmente entre no último passo. A ordem econômica é aquela que mantém cada etapa como um produto matriz–vetor.

<!--en:4106138b-->
Uma rápida contagem de operações torna concreta essa diferença. Considere $\mathbf u^\top\mathbf J_3\mathbf J_2\mathbf J_1$ com formas $1\times h$, $h\times h$, $h\times h$ e $h\times n$, tomando $h=n=1000$ e lembrando que multiplicar uma matriz $p\times q$ por uma matriz $q\times r$ custa $pqr$ multiplicações. Pela esquerda, realizamos três produtos matriz–vetor em um total de $h^2+h^2+hn=3\times10^6$ multiplicações. Pela direita, formar $\mathbf J_2\mathbf J_1$ e depois $\mathbf J_3(\mathbf J_2\mathbf J_1)$ custa $h^2n=10^9$ multiplicações cada, e o produto final com $\mathbf u^\top$ acrescenta $hn=10^6$, totalizando $2.001\times10^9$. Três milhões contra dois bilhões representam um fator de cerca de $670$, ou $2h/3$ (:numref:`fig_mdl-cal-jacobian-chain-order`).

<!--en:c504c6ba-->
![Duas ordens para $\mathbf u^\top\mathbf J_3\mathbf J_2\mathbf J_1$ com $h=n=1000$. Pela esquerda, todo resultado intermediário é uma linha $1\times h$ e cada passo é um produto matriz–vetor: $3\times10^6$ multiplicações. Pela direita, os dois primeiros passos são produtos matriz–matriz de $10^9$ multiplicações cada. São as formas, e não a profundidade, que decidem o custo.](../img/mdl-cal-jacobian-chain-order.svg)

<!--en:c4f1a8a7-->
Essas duas ordens correspondem a dois sentidos de percurso na rede. Multiplicar pela esquerda propaga a sensibilidade da saída de trás para frente pelas camadas, ao custo de um produto matriz–vetor por camada. Multiplicar pela direita é a ordem econômica quando um vetor coluna $\mathbf v$ está na extremidade direita da cadeia: ela propaga uma única direção de entrada adiante e produz $\mathbf J\mathbf v$. Os algoritmos que automatizam essas duas ordens chamam-se diferenciação automática em modo reverso e em modo direto (:numref:`sec_mdl-matrix-calculus-autodiff`).

<!--en:38e2c0b9-->
A contagem acima supôs camadas de mesma largura. Quando os fatores têm formas variadas, nenhuma das duas ordens de ponta a ponta precisa ser ótima. Para uma cadeia, a parentetização mais econômica pode ser encontrada por programação dinâmica (exercício :exref:`ex_mdl-matrix-calculus-chain-order`); para um grafo computacional geral, o problema é NP-completo :cite:`Naumann.2008`.

<!--en:0029658b-->
## Derivadas em Relação a Vetores e Matrizes

<!--en:3de79ba0-->
Treinar uma camada exige o gradiente de uma perda escalar tanto em relação a vetores quanto em relação a matrizes: sua entrada, seus pesos e seu viés. Nesta seção, deduzimos todos os gradientes necessários com um único método, que retorna automaticamente cada resultado na exata forma de sua variável.

<!--en:43032a0d-->
### O Método Diferencial

<!--en:0fef6d9f-->
Escreva $d\mathbf x$ para uma pequena perturbação da variável e $df$ para a parte da variação resultante em $f$ que é linear em $d\mathbf x$ — simplesmente o termo $\mathbf J\boldsymbol\delta$ da :eqref:`eq_mdl-jacobian-linearization` com $\boldsymbol\delta$ renomeado para $d\mathbf x$. Pela :eqref:`eq_mdl-jacobian-linearization` e pela :eqref:`eq_mdl-matrix-gradient`, essa parte linear é um produto interno com o gradiente,

<!--en:039cd052-->
tanto para variáveis vetoriais ($\langle\mathbf a,\mathbf b\rangle=\mathbf a^\top\mathbf b$) quanto para variáveis matriciais. Podemos ler a :eqref:`eq_mdl-differential-rule` de duas maneiras. Dado o gradiente, ela informa como $f$ responde a um deslocamento. Dada $f$, ela fornece uma receita direta para o gradiente: calcule $df$ usando as regras usuais de diferenciação, reorganize a expressão na forma $\langle\mathbf M,\,d\mathbf x\rangle$ e leia $\nabla f=\mathbf M$. Essa leitura é inequívoca porque uma função linear de $d\mathbf x$ só pode ser escrita como $\langle\mathbf M,d\mathbf x\rangle$ para uma única matriz $\mathbf M$: escolher $d\mathbf x$ como a matriz com um único $1$ na posição $(i,j)$ e zeros nas demais isola $M_{ij}$.

<!--en:d7cf8408-->
Quatro regras familiares bastam para calcular $df$. Primeiro, a diferencial é linear. Segundo, obedece à regra do produto $d(\mathbf A\mathbf B)=d\mathbf A\,\mathbf B+\mathbf A\,d\mathbf B$, pois expandir $(\mathbf A+d\mathbf A)(\mathbf B+d\mathbf B)$ difere de $\mathbf A\mathbf B+d\mathbf A\,\mathbf B+\mathbf A\,d\mathbf B$ apenas pelo termo de segunda ordem $d\mathbf A\,d\mathbf B$. Terceiro, comuta com a transposição, $d(\mathbf A^\top)=(d\mathbf A)^\top$. Quarto, uma função escalar aplicada elemento a elemento obedece à regra da cadeia escalar em cada posição, $d\varphi(\mathbf X)=\varphi'(\mathbf X)\odot d\mathbf X$, em que $\odot$ denota multiplicação elemento a elemento.

<!--en:4c3fabeb-->
Para reorganizar $df$ na forma $\langle\mathbf M,d\mathbf x\rangle$, precisamos de apenas mais uma ferramenta. A *regra de movimentação* transfere um fator posicionado ao lado de $d\mathbf x$ para o outro lado do produto interno:

<!--en:61e38222-->
que decorre diretamente da propriedade cíclica do traço, $\operatorname{tr}(\mathbf X\mathbf Y)=\operatorname{tr}(\mathbf Y\mathbf X)$: $\operatorname{tr}(\mathbf A^\top\mathbf B\mathbf C)=\operatorname{tr}\bigl((\mathbf B^\top\mathbf A)^\top\mathbf C\bigr)
=\operatorname{tr}(\mathbf C\mathbf A^\top\mathbf B)=\operatorname{tr}\bigl((\mathbf A\mathbf C^\top)^\top\mathbf B\bigr)$. Em palavras, um fator à esquerda da variável passa para o outro lado como sua transposta à esquerda, enquanto um fator à direita passa para o outro lado como sua transposta à direita. Um fator elemento a elemento passa inalterado, $\langle\mathbf A,\mathbf B\odot\mathbf C\rangle=\langle\mathbf A\odot\mathbf B,\mathbf C\rangle$, já que ambos os lados valem $\sum_{ij}A_{ij}B_{ij}C_{ij}$.

<!--en:e93aad74-->
Os dois casos mais simples ocupam uma linha cada. Para uma forma linear, $d(\mathbf a^\top\mathbf x)=\mathbf a^\top d\mathbf x=\langle\mathbf a,d\mathbf x\rangle$, logo $\nabla_{\mathbf x}\,\mathbf a^\top\mathbf x=\mathbf a$. Para uma forma quadrática, a regra do produto incide sobre ambas as cópias de $\mathbf x$:

<!--en:5ebf0cf9-->
Na segunda igualdade, transpusemos uma matriz $1\times1$: $d\mathbf x^\top\mathbf A\mathbf x$ é um escalar, logo coincide com sua própria transposta $\mathbf x^\top\mathbf A^\top d\mathbf x$. Ler o coeficiente resulta em $\nabla_{\mathbf x}\,\mathbf x^\top\mathbf A\mathbf x=(\mathbf A+\mathbf A^\top)\mathbf x$, que se simplifica para $2\mathbf A\mathbf x$ sempre que $\mathbf A$ for simétrica.

<!--en:259581d6-->
Explicitar índices oferece um segundo caminho. Elemento a elemento, a mesma derivada escreve-se $\partial\bigl(\sum_{ij}x_iA_{ij}x_j\bigr)/\partial x_k=\sum_jA_{kj}x_j+\sum_ix_iA_{ik}$, recuperando o $k$-ésimo elemento de $(\mathbf A+\mathbf A^\top)\mathbf x$. Deduções por índices são mais longas, mas não deixam dúvida quanto às transpostas; a :numref:`sec_backprop` as utiliza para deduzir a regra do produto matricial.

<!--en:a9834374-->
Uma verificação rápida de coerência para qualquer identidade matricial consiste em reduzir todas as matrizes ao tamanho $1\times1$, caso em que a fórmula deve recair na regra escalar familiar. Nosso gradiente da forma quadrática passa no teste, pois $\frac{d}{dx}(ax^2)=2ax=(a+a)x$. Esse *teste $1\times1$* captura com segurança coeficientes errados ou termos ausentes, mas é cego a transpostas e à ordem dos fatores, porque matrizes $1\times1$ comutam e coincidem com suas próprias transpostas. A regra da forma captura a maioria dos erros de transposição, embora infelizmente falhe quando o fator é quadrado — exatamente a armadilha sobre a qual alertamos no início da seção. Para fatores quadrados, apenas um teste numérico flagrará o erro. Tome $\mathbf A=\left(\begin{smallmatrix}0&1\\0&0\end{smallmatrix}\right)$ e $\mathbf x=(1,2)$. Então $\mathbf x^\top\mathbf A\mathbf x=x_1x_2$, cujo gradiente verdadeiro $(x_2,x_1)=(2,1)$ é igual a $(\mathbf A+\mathbf A^\top)\mathbf x$. O palpite ingênuo $2\mathbf A\mathbf x=(4,0)$, sugerido pela regra escalar $2ax$, passa no teste $1\times1$, tem a forma certa e ainda assim está errado.

<!--en:67c6a4bd-->
O método diferencial trata variáveis matriciais sem nenhum esforço adicional. Para a perda de mínimos quadrados $\ell=\|\mathbf W\mathbf x-\mathbf y\|^2$ com resíduo $\mathbf r=\mathbf W\mathbf x-\mathbf y$, variar $\mathbf W$ fornece $d\mathbf r=d\mathbf W\,\mathbf x$, e a regra de movimentação transfere $\mathbf x$ para o outro lado: $d\ell=2\mathbf r^\top d\mathbf r=\langle 2\mathbf r,\ d\mathbf W\,\mathbf x\rangle
=\langle2\mathbf r\mathbf x^\top,\ d\mathbf W\rangle$. Portanto,

<!--en:714d5ea5-->
um produto externo de posto um entre o resíduo e a entrada, automaticamente na forma de $\mathbf W$. Quando é $\mathbf x$ quem varia, $d\mathbf r=\mathbf W\,d\mathbf x$ e $\nabla_{\mathbf x}\ell=2\mathbf W^\top\mathbf r$. Em ambos os casos, o gradiente vale duas vezes o resíduo multiplicado pela transposta do fator que multiplica a variável.

<!--en:8706aec4-->
### Regras Reversas de uma Camada

<!--en:fa1d68a4-->
Dentro de uma rede, uma camada $\mathbf Y=\mathbf F(\mathbf X)$ é um único passo de uma longa computação que termina em uma perda escalar $\ell$. Formar sua jacobiana completa está fora de cogitação: uma matriz de pesos $1000\times1000$ aplicada a um minilote de $1000$ exemplos produz $10^6$ saídas a partir de $10^6$ pesos, de modo que a jacobiana das saídas em relação aos pesos teria $10^{12}$ elementos. Felizmente, a retropropagação precisa de muito menos. Tudo o que uma camada precisa fazer é converter o gradiente da perda em relação à sua saída nos gradientes em relação às suas entradas e pesos. Seguindo a :numref:`subsec_mdl-backpropagation`, escrevemos $\bar{\mathbf Y}=\nabla_{\mathbf Y}\ell$ para o adjunto de $\mathbf Y$ — agora uma matriz de mesma forma que $\mathbf Y$ contendo a derivada total da perda em relação a cada elemento de $\mathbf Y$.

<!--en:04dfef0b-->
**Proposição (regra reversa de uma camada).** *Seja $\mathbf Y=\mathbf F(\mathbf X)$ diferenciável em $\mathbf X$ e seja $\ell$ uma função escalar diferenciável de $\mathbf Y$. Então o adjunto $\bar{\mathbf X}$ da composta $\ell(\mathbf F(\mathbf X))$ é a única matriz que satisfaz*

<!--en:601c1b10-->
*em que $d\mathbf Y$ é a variação de primeira ordem de $\mathbf F$ provocada por $d\mathbf X$.*

<!--en:4c2f99ea-->
**Demonstração.** Pela regra da cadeia :eqref:`eq_mdl-jacobian-chain` (vendo matrizes como vetores achatados), a parte linear da composta é a parte linear de $\ell$ aplicada à parte linear de $\mathbf F$: $d\ell=\langle\bar{\mathbf Y},d\mathbf Y\rangle$. Como $d\mathbf Y$ é linear em $d\mathbf X$, $d\ell$ também é, o que significa que pode ser escrita como $\langle\mathbf M,d\mathbf X\rangle$ para uma única matriz $\mathbf M$. Pela :eqref:`eq_mdl-differential-rule`, $\mathbf M=\bar{\mathbf X}$. $\blacksquare$

<!--en:cafb61c0-->
Na prática, aplicar essa proposição resume-se a aplicar a regra de movimentação. Para uma camada vetorial com $d\mathbf y=\mathbf J\,d\mathbf x$, ela fornece $\langle\bar{\mathbf y},\mathbf J\,d\mathbf x\rangle=\langle\mathbf J^\top\bar{\mathbf y},d\mathbf x\rangle$, logo $\bar{\mathbf x}=\mathbf J^\top\bar{\mathbf y}$: a regra reversa de uma camada é simplesmente a transposta de sua linearização. A transposta de uma transformação linear também é chamada de adjunta, dando origem ao nome. Escrita como $\bar{\mathbf x}^\top=\bar{\mathbf y}^\top\mathbf J$, essa operação é exatamente um passo da ordem da esquerda para a direita na :eqref:`eq_mdl-jacobian-product`. Um vetor linha multiplicado por uma jacobiana chama-se *produto vetor–jacobiana*. A proposição permite calculá-lo para variáveis matriciais sem jamais construir a jacobiana.

<!--en:0eaf380a-->
A derivada mais frequente em todo o aprendizado profundo é a de um produto matricial. Dependendo de processarmos um minilote ou um único vetor, os pesos ficam à direita ou à esquerda dos dados, portanto deduziremos ambos os leiautes juntos. Um minilote $\mathbf X\in\mathbb R^{n\times d}$ com um exemplo por linha (a convenção adotada em todo o texto principal) multiplica a matriz de pesos $\mathbf W\in\mathbb R^{d\times q}$ para produzir $\mathbf Y=\mathbf X\mathbf W$. A regra do produto fornece $d\mathbf Y=d\mathbf X\,\mathbf W+\mathbf X\,d\mathbf W$, e a regra de movimentação separa o produto interno em um termo por variável: $\langle\bar{\mathbf Y},d\mathbf X\,\mathbf W\rangle+\langle\bar{\mathbf Y},\mathbf X\,d\mathbf W\rangle
=\langle\bar{\mathbf Y}\mathbf W^\top,d\mathbf X\rangle+\langle\mathbf X^\top\bar{\mathbf Y},d\mathbf W\rangle$. Ler ambos os coeficientes fornece

<!--en:7b52796b-->
Para um único exemplo escrito como vetor coluna, $\mathbf y=\mathbf W\mathbf x$, exatamente o mesmo cálculo produz

<!--en:77b78cc0-->
reproduzindo o padrão da :eqref:`eq_mdl-lstsq-grad`: o gradiente dos pesos é o produto externo do adjunto de saída com a entrada. Os dois leiautes são simplesmente transpostos um do outro. Se $\mathbf x_i^\top$ e $\bar{\mathbf y}_i^\top$ forem as linhas de $\mathbf X$ e $\bar{\mathbf Y}$, a fórmula em minilote $\mathbf X^\top\bar{\mathbf Y}=\sum_i\mathbf x_i\bar{\mathbf y}_i^\top$ soma um produto externo desse tipo por exemplo.

<!--en:7309c379-->
A passagem reversa de uma camada linear consiste, portanto, em dois produtos matriciais, cada um do mesmo porte que o produto direto: a passagem direta custa $ndq$ multiplicações e a passagem reversa custa $2ndq$. A conferência das formas confirma ambas as transpostas: $\bar{\mathbf Y}\mathbf W^\top$ tem forma $n\times d$ como $\mathbf X$, e $\mathbf X^\top\bar{\mathbf Y}$ tem forma $d\times q$ como $\mathbf W$. Regras reversas para operações matriciais mais elaboradas (inversas, determinantes e decomposições) decorrem exatamente do mesmo método :cite:`Giles.2008b`.

<!--en:b65c8f43-->
Mais duas camadas completam um perceptron multicamadas. Uma ativação elemento a elemento $\mathbf Y=\boldsymbol\varphi(\mathbf X)$ tem $d\mathbf Y=\varphi'(\mathbf X)\odot d\mathbf X$, de modo que mover $\varphi'(\mathbf X)$ para o outro lado do produto interno produz $\bar{\mathbf X}=\varphi'(\mathbf X)\odot\bar{\mathbf Y}$ — a jacobiana diagonal vista antes, aplicada diretamente como máscara. Uma soma de viés $\mathbf y=\mathbf z+\mathbf b$ tem $d\mathbf y=d\mathbf b$, logo $\bar{\mathbf b}=\bar{\mathbf y}$. Em um minilote, o viés sofre broadcasting pelas linhas via $\mathbf Z=\mathbf X\mathbf W+\mathbf 1\mathbf b^\top$, que é apenas mais um produto matricial e fornece $\bar{\mathbf b}=\bar{\mathbf Z}^\top\mathbf 1$, somando o adjunto sobre todos os exemplos. Essas três regras locais são os blocos construtivos a partir dos quais a :numref:`sec_backprop` monta toda a passagem reversa de um perceptron multicamadas.

<!--en:416a7444-->
Elas também nos permitem deduzir a matriz de gradiente dos pesos apresentada na abertura. Percorrendo de trás para frente a rede da :numref:`fig_mdl-cal-relu-net-jacobian` a partir de $\bar g=1$, uma camada por vez, em $\mathbf x=(1,1)$:

<!--en:039dbbd0-->
1. A saída $g=\mathbf w_2^\top\mathbf h$ fornece $\bar{\mathbf h}=\mathbf w_2=(2,-1)$ e $\bar{\mathbf w}_2=\mathbf h=(3,0)$.

<!--en:f0ee916a-->
2. A ReLU fornece $\bar{\mathbf a}=\mathbf m\odot\bar{\mathbf h}=(2,0)$, e o viés fornece $\bar{\mathbf b}=\bar{\mathbf a}=(2,0)$.

<!--en:032d0326-->
3. A aplicação afim $\mathbf a=\mathbf W_1\mathbf x+\mathbf b$ fornece $\bar{\mathbf W}_1=\bar{\mathbf a}\,\mathbf x^\top=\left(\begin{smallmatrix}2&2\\0&0\end{smallmatrix}\right)$ e $\bar{\mathbf x}=\mathbf W_1^\top\bar{\mathbf a}=(2,4)$.

<!--en:f6f4346c-->
Observe que $\bar{\mathbf x}$ é a transposta da linha jacobiana $(2,4)$ encontrada antes, e $\bar{\mathbf W}_1$ é a matriz que obtivemos na abertura ao deslocar os pesos. Diferenciar `g` em relação a $\mathbf W_1$, $\mathbf b$ e $\mathbf w_2$ em código confirma todos os três arrays.

<!--en:c07086a7-->
Vale reparar onde caem os zeros. A unidade oculta inativa deixa três zeros pelo caminho: uma linha nula em $\bar{\mathbf W}_1$, um zero em $\bar{\mathbf b}$ e um zero em $\bar{\mathbf w}_2$ (pois sua saída $h_2=0$ é o fator que multiplica $w_{2,2}$). Um passo de treinamento sobre essa entrada deixa intocados todos os quatro parâmetros daquela unidade.

<!--en:ab481cff-->
Ainda devemos o teste numérico capaz de flagrar uma transposta trocada em um fator quadrado. Um teste que não pode falhar não prova nada, portanto projetamos este para expor o erro: cada fator abaixo é uma matriz quadrada aleatória (e portanto não simétrica), e imprimimos cada regra correta ao lado de um palpite errado plausível de mesma forma. Testamos tanto a forma quadrática quanto o produto matricial. Para o produto, diferenciamos o escalar $\langle\bar{\mathbf Y},\mathbf X\mathbf W\rangle$ para um $\bar{\mathbf Y}$ aleatório; pela nossa proposição da regra reversa, seus gradientes em relação a $\mathbf X$ e $\mathbf W$ são precisamente $\bar{\mathbf X}$ e $\bar{\mathbf W}$.

<!--en:74ac018c-->
As regras deduzidas imprimem `True` e os palpites errados imprimem `False`. Aqui o desenho do teste importa ainda mais do que seu resultado. Com fatores retangulares, digamos $\mathbf X$ de forma $3\times4$ e $\mathbf W$ de forma $4\times2$, os dois palpites errados para o produto nem sequer executariam: uma transposta fora do lugar dispararia um erro de forma antes de comparar qualquer número, que é a regra da forma cumprindo seu papel. Da mesma maneira, com uma matriz $\mathbf A$ simétrica, o palpite errado $2\mathbf A\mathbf x$ coincidiria com o gradiente verdadeiro e passaria despercebido pelo teste. O caso traiçoeiro é um fator quadrado e não simétrico, logo é exatamente esse que uma verificação numérica precisa sortear.

<!--en:d0ceddc4-->
A regra do produto matricial trata com a mesma facilidade perdas nas quais ambos os fatores de um produto são incógnitas, como a perda de fatoração de matrizes $\|\mathbf X-\mathbf U\mathbf V\|_F^2$ no exercício :exref:`ex_mdl-matrix-calculus-matmul-rules`. Em todos os casos, a regra reversa multiplica o adjunto que chega pelas transpostas dos fatores que multiplicaram a variável na passagem direta. Observe também de quais valores diretos cada regra precisa: $\mathbf X$ e $\mathbf W$ para o produto matricial, $\varphi'(\mathbf X)$ para a ativação e absolutamente nada para o viés. Uma passagem reversa precisa reter esses valores intermediários da passagem direta, um custo de memória que a :numref:`sec_mdl-matrix-calculus-autodiff` mede diretamente.

<!--en:5acc5c1a-->
### Softmax e Entropia Cruzada

<!--en:d092ce06-->
A derivada que um classificador avalia com maior frequência é a do softmax composto com a perda de entropia cruzada. O softmax converte um vetor de pontuações $\mathbf z$, os *logits*, em um vetor de probabilidades: definindo $S=\sum_k e^{z_k}$, temos $p_i=e^{z_i}/S$. A mesma regra do quociente que forneceu a hessiana de log-soma-exp na :numref:`sec_mdl-multivariable_calculus` para dois logits produz a jacobiana do softmax para qualquer número de classes. Escrevendo $\delta_{ij}=1$ se $i=j$ e $0$ caso contrário,

<!--en:3d2707f7-->
Em palavras, aumentar o logit $i$ eleva $p_i$ à taxa $p_i(1-p_i)$ e reduz cada outra probabilidade $p_j$ à taxa $p_ip_j$. Como rápida verificação, $\mathbf J\mathbf 1=\mathbf p-\mathbf p(\mathbf p^\top\mathbf 1)=\mathbf 0$, pois as probabilidades somam um. Isso precisa valer, já que somar a mesma constante a todos os logits mantém $\mathbf p$ inalterado; consequentemente, a jacobiana do softmax é sempre singular.

<!--en:9bcc8f9a-->
Observe que $\mathbf J_{\operatorname{softmax}}$ também é simétrica, propriedade que uma jacobiana arbitrária não precisa ter. O motivo é que ela é na verdade uma hessiana: o softmax é o gradiente da função log-soma-exp $\operatorname{LSE}(\mathbf z)=\log\sum_k e^{z_k}$, exemplo corrente do nosso capítulo, pois $\partial\operatorname{LSE}/\partial z_i=e^{z_i}/S=p_i$, e a jacobiana de um gradiente é sua hessiana. O que a :eqref:`eq_mdl-softmax-jacobian` acrescenta àquela fórmula de dois logits é uma leitura estatística limpa da matriz. Trata-se da matriz de covariância de um vetor one-hot sorteado com probabilidades $\mathbf p$, de modo que para todo $\mathbf z$ e todo vetor $\mathbf v$ a forma quadrática $\mathbf v^\top\mathbf J\mathbf v=\sum_ip_iv_i^2-\bigl(\sum_ip_iv_i\bigr)^2$ é a variância dos elementos de $\mathbf v$ sob a distribuição $\mathbf p$. Como uma variância nunca é negativa, essa hessiana é semidefinida positiva em toda parte, provando que log-soma-exp é convexa. Um vetor constante $\mathbf v$ tem variância nula, recuperando mais uma vez o vetor nulo $\mathbf 1$.

<!--en:a37d3975-->
Componha agora o softmax com a perda de entropia cruzada $\ell=-\sum_i y_i\log p_i$ contra uma distribuição-alvo $\mathbf y$. A regra da cadeia multiplica a linha $\partial\ell/\partial\mathbf p=(-y_i/p_i)_i$ pela :eqref:`eq_mdl-softmax-jacobian`, e a álgebra simplifica-se drasticamente:

<!--en:d8179c49-->
O gradiente em relação aos logits é simplesmente a probabilidade prevista menos o alvo, a fórmula escrita como $\hat{\mathbf y}-\mathbf y$ na :numref:`subsec_softmax_and_derivatives`. Como o passo final utilizou apenas $\sum_iy_i=1$, o resultado vale para qualquer vetor de probabilidades $\mathbf y$, e não apenas para rótulos one-hot — de modo que suavização de rótulos (label smoothing) e alvos de destilação obedecem exatamente à mesma fórmula. Para um alvo que não soma um, o gradiente passa a ser $(\sum_iy_i)\,\mathbf p-\mathbf y$. Em $\mathbf z=(1,-0.5,2)$, por exemplo, temos $\mathbf p=(0.254,\ 0.057,\ 0.690)$; tomando a segunda classe como alvo, o gradiente é $(0.254,\ -0.943,\ 0.690)$.

<!--en:14f97036-->
Na prática, as bibliotecas fundem o softmax e a entropia cruzada em uma única operação elementar por estabilidade numérica (:numref:`subsec_softmax-implementation-revisited`, :numref:`subsec_mdl-stable-softmax`). Abaixo, calculamos a jacobiana do softmax em $\mathbf z$ por diferenciação automática e imprimimos seus autovalores, que nosso argumento de variância prevê serem não negativos com um zero. Em seguida, diferenciamos a perda fundida tanto para o alvo one-hot acima quanto para o alvo two-hot $\mathbf y=(1,1,0)$, cujos elementos não somam um.

<!--en:45ba0539-->
Os autovalores são $0$, $0.079$ e $0.378$: um zero, correspondente à direção $\mathbf 1$, e dois valores positivos. Para o alvo one-hot, o gradiente da perda fundida é $\mathbf p-\mathbf y=(0.2537,-0.9434,0.6897)$, coincidindo com nosso cálculo manual. Para o alvo two-hot, porém, ela retorna $(-0.4926,-0.8868,1.3793)$, que corresponde a $2\mathbf p-\mathbf y$ em vez do vetor $\mathbf p-\mathbf y$ impresso ao lado. “Previsão menos alvo” é uma propriedade de alvos que somam um, e não apenas da função de perda isolada.

<!--en:2673f521-->
Aqui multiplicamos $\mathbf J_K\cdots\mathbf J_1$ à mão para uma cadeia simples de três camadas. Na prática, um programa precisa lidar com grafos computacionais arbitrários que se ramificam e se fundem, reter os valores diretos exigidos por cada regra reversa e calcular todos os gradientes com um custo que permaneça um pequeno múltiplo constante de avaliar a rede, não importa quantos parâmetros ela tenha. Esse programa é a diferenciação automática, tema da :numref:`sec_mdl-matrix-calculus-autodiff`.

<!--en:30ac03ff-->
## Resumo

<!--en:e9db935f-->
A jacobiana de uma aplicação $\mathbf f:\mathbb R^n\to\mathbb R^m$ é a matriz $m\times n$ de sua melhor aproximação linear, com elementos $[\mathbf J_{\mathbf f}]_{ij}=\partial f_i/\partial x_j$; tanto o gradiente (uma única linha, escrita como coluna) quanto a hessiana (a jacobiana do gradiente) são casos particulares dela. A derivada de uma rede em relação à sua entrada é o produto das jacobianas de suas camadas, $\mathbf J_K\cdots\mathbf J_1$, e a ordem de multiplicação governa o custo: três milhões contra dois bilhões de multiplicações para três camadas de largura $1000$. A regra diferencial $df=\langle\nabla f,d\mathbf x\rangle$ deduz automaticamente todos os gradientes de que uma camada precisa na forma exata de sua variável, incluindo as regras reversas do produto matricial $\bar{\mathbf X}=\bar{\mathbf Y}\mathbf W^\top$ e $\bar{\mathbf W}=\mathbf X^\top\bar{\mathbf Y}$, bem como a simplificação do softmax com entropia cruzada para $\mathbf p-\mathbf y$. Embora a regra da forma e o teste $1\times1$ capturem a maioria dos deslizes em uma dedução manual, uma transposta fora do lugar em um fator quadrado escapa de ambos e exige um teste numérico em uma matriz não simétrica.

<!--en:2294243a-->
## Exercícios

<!--en:ccf39f10-->
1. **Jacobiana de uma rede ReLU.** Seja $\mathbf g(\mathbf x)=\mathbf W_2\,\boldsymbol\varphi(\mathbf W_1\mathbf x+\mathbf b)$ com $\mathbf W_1\in\mathbb R^{h\times n}$, $\mathbf b\in\mathbb R^h$, $\mathbf W_2\in\mathbb R^{m\times h}$ e a ReLU elemento a elemento $\boldsymbol\varphi$. Suponha que nenhum elemento da pré-ativação $\mathbf W_1\mathbf x+\mathbf b$ seja zero. Pela :eqref:`eq_mdl-jacobian-chain`, $\mathbf J_{\mathbf g}(\mathbf x)=\mathbf W_2\mathbf M(\mathbf x)\mathbf W_1$, em que a matriz diagonal $\mathbf M(\mathbf x)$ tem elemento $1$ para cada unidade oculta ativa e $0$ para cada unidade inativa.
    1. Mostre que $\mathbf g(\mathbf x+\boldsymbol\delta)=\mathbf g(\mathbf x)+\mathbf J_{\mathbf g}(\mathbf x)\,\boldsymbol\delta$ vale exatamente para todo $\boldsymbol\delta$ suficientemente pequeno, de modo que o resto na :eqref:`eq_mdl-jacobian-linearization` anula-se identicamente. Para a rede 2-2-1 desta seção em $\mathbf x=(1,1)$, encontre o maior $r$ tal que isso valha para todo $\boldsymbol\delta$ com $\|\boldsymbol\delta\|_\infty<r$. Para $n=m=2$, como a imagem de um pequeno círculo por $\mathbf g$ difere daquela na :numref:`fig_mdl-cal-jacobian-ellipse`?
    1. Sejam $k$ unidades ocultas ativas em $\mathbf x$. Mostre que $\operatorname{rank}\mathbf J_{\mathbf g}(\mathbf x)\le k$. Para $n=m=2$ e $k=1$, qual é a imagem de um pequeno círculo em torno de $\mathbf x$?
    1. Descreva o conjunto de entradas nas quais alguma pré-ativação vale zero. O que acontece com $\mathbf J_{\mathbf g}$ quando $\mathbf x$ atravessa esse conjunto?
   :exlabel:`ex_mdl-matrix-calculus-relu-jacobian`

<!--en:2d87440b-->
1. [code] **Ordem mais econômica na cadeia.** ● Pela :eqref:`eq_mdl-jacobian-product`, a jacobiana de uma cadeia de $K$ aplicações é $\mathbf J_K\cdots\mathbf J_1$ com $\mathbf J_k\in\mathbb R^{d_k\times d_{k-1}}$. Multiplicar uma matriz $p\times q$ por uma matriz $q\times r$ custa $pqr$ multiplicações.
    1. Dê os custos da ordem direta, que multiplica pela direita, e da ordem reversa, que multiplica pela esquerda, em função de $d_0,\ldots,d_K$. Avalie ambos para $(d_0,\ldots,d_4)=(1000,10,1000,10,1000)$, uma aplicação cujas camadas alternam entre largas e estreitas, e compare com a contagem da seção para $(1\times h)(h\times h)(h\times h)(h\times n)$.
    1. Escreva um algoritmo de programação dinâmica sobre as subcadeias $\mathbf J_j\cdots\mathbf J_i$ que encontre a parentetização mais barata e execute-o nas dimensões do item (a). Qual ordem ele escolhe, e quão mais barata ela é do que a melhor das duas ordens do item (a)?
    1. Para uma saída escalar, $d_K=1$, compare o ótimo com a ordem reversa em alguns milhares de vetores aleatórios de dimensões, com $K$ entre $2$ e $6$ e cada $d_0,\ldots,d_{K-1}$ sorteado uniformemente de $\{1,\ldots,10\}$. Caracterize os vetores para os quais alguma outra ordem é mais econômica.
   :exlabel:`ex_mdl-matrix-calculus-chain-order`

<!--en:9ab95190-->
3. [code] **Regras reversas de um produto matricial.**
    1. Para $\mathbf Y=\mathbf X\mathbf W$, deduza a :eqref:`eq_mdl-matmul-vjp` pelo método diferencial e depois deduza-a novamente por índices para confirmar as transpostas.
    1. Verifique ambas as regras com o produto vetor–jacobiana `backward(head_grad)` em $\mathbf X\in\mathbb R^{3\times4}$, $\mathbf W\in\mathbb R^{4\times2}$ e um adjunto aleatório $\bar{\mathbf Y}$. Conte as multiplicações do produto direto e dos dois produtos reversos.
    1. Para a perda de fatoração $\|\mathbf X-\mathbf U\mathbf V\|_F^2$ com $\mathbf R=\mathbf X-\mathbf U\mathbf V$, verifique numericamente $\nabla_{\mathbf U}=-2\mathbf R\mathbf V^\top$ e $\nabla_{\mathbf V}=-2\mathbf U^\top\mathbf R$. Em seguida, escreva o passo de mínimos quadrados alternados que iguala um gradiente a zero mantendo o outro fator fixo e mostre que cada passo corresponde a uma resolução linear.
   :exlabel:`ex_mdl-matrix-calculus-matmul-rules`

<!--en:099dd688-->
3. [code] **Regras reversas de um produto matricial.**
    1. Para $\mathbf Y=\mathbf X\mathbf W$, deduza a :eqref:`eq_mdl-matmul-vjp` pelo método diferencial e depois deduza-a novamente por índices para confirmar as transpostas.
    1. Verifique ambas as regras com o produto vetor–jacobiana `torch.func.vjp` em $\mathbf X\in\mathbb R^{3\times4}$, $\mathbf W\in\mathbb R^{4\times2}$ e um adjunto aleatório $\bar{\mathbf Y}$. Conte as multiplicações do produto direto e dos dois produtos reversos.
    1. Para a perda de fatoração $\|\mathbf X-\mathbf U\mathbf V\|_F^2$ com $\mathbf R=\mathbf X-\mathbf U\mathbf V$, verifique numericamente $\nabla_{\mathbf U}=-2\mathbf R\mathbf V^\top$ e $\nabla_{\mathbf V}=-2\mathbf U^\top\mathbf R$. Em seguida, escreva o passo de mínimos quadrados alternados que iguala um gradiente a zero mantendo o outro fator fixo e mostre que cada passo corresponde a uma resolução linear.
   :exlabel:`ex_mdl-matrix-calculus-matmul-rules`

<!--en:c364a51f-->
3. [code] **Regras reversas de um produto matricial.**
    1. Para $\mathbf Y=\mathbf X\mathbf W$, deduza a :eqref:`eq_mdl-matmul-vjp` pelo método diferencial e depois deduza-a novamente por índices para confirmar as transpostas.
    1. Verifique ambas as regras com o produto vetor–jacobiana `tape.gradient(..., output_gradients=...)` em $\mathbf X\in\mathbb R^{3\times4}$, $\mathbf W\in\mathbb R^{4\times2}$ e um adjunto aleatório $\bar{\mathbf Y}$. Conte as multiplicações do produto direto e dos dois produtos reversos.
    1. Para a perda de fatoração $\|\mathbf X-\mathbf U\mathbf V\|_F^2$ com $\mathbf R=\mathbf X-\mathbf U\mathbf V$, verifique numericamente $\nabla_{\mathbf U}=-2\mathbf R\mathbf V^\top$ e $\nabla_{\mathbf V}=-2\mathbf U^\top\mathbf R$. Em seguida, escreva o passo de mínimos quadrados alternados que iguala um gradiente a zero mantendo o outro fator fixo e mostre que cada passo corresponde a uma resolução linear.
   :exlabel:`ex_mdl-matrix-calculus-matmul-rules`

<!--en:c0ec462d-->
3. [code] **Regras reversas de um produto matricial.**
    1. Para $\mathbf Y=\mathbf X\mathbf W$, deduza a :eqref:`eq_mdl-matmul-vjp` pelo método diferencial e depois deduza-a novamente por índices para confirmar as transpostas.
    1. Verifique ambas as regras com o produto vetor–jacobiana `jax.vjp` em $\mathbf X\in\mathbb R^{3\times4}$, $\mathbf W\in\mathbb R^{4\times2}$ e um adjunto aleatório $\bar{\mathbf Y}$. Conte as multiplicações do produto direto e dos dois produtos reversos.
    1. Para a perda de fatoração $\|\mathbf X-\mathbf U\mathbf V\|_F^2$ com $\mathbf R=\mathbf X-\mathbf U\mathbf V$, verifique numericamente $\nabla_{\mathbf U}=-2\mathbf R\mathbf V^\top$ e $\nabla_{\mathbf V}=-2\mathbf U^\top\mathbf R$. Em seguida, escreva o passo de mínimos quadrados alternados que iguala um gradiente a zero mantendo o outro fator fixo e mostre que cada passo corresponde a uma resolução linear.
   :exlabel:`ex_mdl-matrix-calculus-matmul-rules`

<!--en:871cc9b3-->
4. **Produto vetor–jacobiana do softmax.** Uma passagem reversa nunca constrói a jacobiana do softmax :eqref:`eq_mdl-softmax-jacobian`. Ela leva diretamente o adjunto $\mathbf u=\bar{\mathbf p}$ das probabilidades no adjunto $\bar{\mathbf z}=\mathbf J_{\operatorname{softmax}}^\top\mathbf u$ dos logits.
    1. Mostre que $\mathbf J_{\operatorname{softmax}}^\top\mathbf u=\mathbf p\odot\bigl(\mathbf u-(\mathbf p^\top\mathbf u)\,\mathbf 1\bigr)$, em que $\odot$ é o produto elemento a elemento. Para $n$ classes, conte as operações dessa fórmula e as de construir $\mathbf J_{\operatorname{softmax}}$ e multiplicá-la por $\mathbf u$.
    1. A autoatenção aplica o softmax a cada linha de uma matriz de pontuações $\mathbf S$ de forma $n\times n$ e produz os pesos $\mathbf P$. Quantos elementos possui a jacobiana de $\mathbf P$ em relação a $\mathbf S$, e quantos deles podem ser não nulos? Para $n=4096$ tokens em float32, compare a memória da jacobiana completa, de seus elementos não nulos e do adjunto de $\mathbf S$ retornado pela fórmula do item (a) aplicada linha por linha.

<!--en:cefb1804-->
1. [code] **A jacobiana da LayerNorm.** A normalização de camada :cite:`Ba.Kiros.Hinton.2016` leva $\mathbf x\in\mathbb R^n$ em $\hat{\mathbf x}=(\mathbf x-\mu\mathbf 1)/\sigma$ com $\mu=\frac1n\sum_ix_i$ e $\sigma^2=\frac1n\sum_i(x_i-\mu)^2>0$ (sem escala aprendida e sem $\epsilon$).
    1. Mostre pelo método diferencial que $\mathbf J=\frac1\sigma\bigl(\mathbf I-\frac1n\mathbf 1\mathbf 1^\top-\frac1n\hat{\mathbf x}\hat{\mathbf x}^\top\bigr)$. *Dica:* $d\mu=\frac1n\mathbf 1^\top d\mathbf x$ e $d\sigma=\frac1n\hat{\mathbf x}^\top d\mathbf x$.
    1. Mostre que $\mathbf 1$ e $\hat{\mathbf x}$ são ortogonais e que $\|\hat{\mathbf x}\|^2=n$. Conclua que $\sigma\mathbf J$ é a projeção ortogonal sobre o complemento de $\operatorname{span}\{\mathbf 1,\hat{\mathbf x}\}$ e que $\operatorname{rank}\mathbf J=n-2$ para $n\ge2$. Quais duas alterações na entrada a LayerNorm não enxerga, e por quê?
    1. Confira o item (a) e os dois vetores nulos contra a jacobiana calculada por diferenciação automática para um $\mathbf x\in\mathbb R^5$ aleatório, e imprima os autovalores de $\mathbf J$.

<!--en:d89dd310-->
1. **Gradiente do log-determinante.** ● Um fluxo normalizador :cite:`rezende2015variational` passa um vetor aleatório $\mathbf X$ por camadas invertíveis. Para uma camada $\mathbf Y=\mathbf g(\mathbf X)$, a log-densidade de $\mathbf Y$ em $\mathbf g(\mathbf x)$ é $\log p_{\mathbf X}(\mathbf x)-\log|\det\mathbf J_{\mathbf g}(\mathbf x)|$, pela fórmula de mudança de variáveis para densidades. Para uma camada linear $\mathbf x\mapsto\mathbf A\mathbf x$, a correção é $-\log|\det\mathbf A|$, de modo que o treinamento por máxima verossimilhança diferencia $\log|\det\mathbf A|$ em relação a $\mathbf A$.
    1. Expanda $\det(\mathbf I+t\mathbf M)$ até primeira ordem em $t$ e use $\det(\mathbf A+d\mathbf A)=\det\mathbf A\,\det(\mathbf I+\mathbf A^{-1}d\mathbf A)$ para deduzir a fórmula de Jacobi $d\det\mathbf A=\det\mathbf A\,\operatorname{tr}(\mathbf A^{-1}d\mathbf A)$ para $\mathbf A$ invertível. Conclua com a :eqref:`eq_mdl-differential-rule` que $\nabla_{\mathbf A}\log|\det\mathbf A|=\mathbf A^{-\top}$. Por que o sinal de $\det\mathbf A$ não importa?
    1. Verifique a identidade em uma matriz invertível aleatória $3\times3$ por diferenças centrais de `np.linalg.slogdet`.
    1. Como a norma do gradiente se comporta à medida que $\mathbf A$ se aproxima de uma matriz singular? O que isso implica para uma camada de fluxo cuja matriz de pesos seja quase singular?

<!--en:7e8e86cf-->
1. **Gradiente da norma espectral.** ● A normalização espectral :cite:`Miyato.Kataoka.Koyama.ea.2018` divide cada matriz de pesos $\mathbf W$ de uma rede pelo seu maior valor singular $\sigma_1(\mathbf W)$, de modo que o treinamento diferencia $\sigma_1$.
    1. Seja $\mathbf S$ uma matriz real simétrica com um autovalor simples $\lambda$ e autovetor unitário $\mathbf q$, e perturbe-a para $\mathbf S+t\mathbf E$ com $\mathbf E$ simétrica. Tome como dado que $\lambda(t)$ e $\mathbf q(t)$, definidos por $(\mathbf S+t\mathbf E)\mathbf q=\lambda\mathbf q$ e $\mathbf q^\top\mathbf q=1$, são diferenciáveis perto de $t=0$ (o teorema da função implícita garante isso porque $\lambda$ é simples). Diferencie ambas as equações em $t=0$ para demonstrar o teorema de Hellmann–Feynman $\lambda'(0)=\mathbf q^\top\mathbf E\,\mathbf q$, e explicite $\nabla_{\mathbf S}\lambda$ em relação ao produto interno $\operatorname{tr}(\mathbf A^\top\mathbf B)$.
    1. Aplique o item (a) a $\sigma_1(\mathbf W)^2=\lambda_{\max}(\mathbf W^\top\mathbf W)$ para mostrar que $\nabla_{\mathbf W}\sigma_1=\mathbf u_1\mathbf v_1^\top$ quando $\sigma_1>0$ é simples, em que $\mathbf u_1$ e $\mathbf v_1$ são os principais vetores singulares à esquerda e à direita. Por que a condição $\sigma_1>0$ é necessária? Considere $\mathbf W=\mathbf w\in\mathbb R^{n\times1}$ perto de $\mathbf w=\mathbf 0$. Verifique a fórmula por diferenças centrais em uma matriz aleatória $5\times3$ no NumPy.
    1. Calcule $\sigma_1(\mathbf I+t\operatorname{diag}(1,-1))$ para $t$ pequeno de ambos os sinais. A função $\sigma_1$ é diferenciável na identidade $2\times2$, e qual hipótese do item (a) falha nesse ponto?

    *Adaptado de Alan Edelman e Steven G. Johnson,
    [Matrix Calculus for Machine Learning and Beyond, problem set 2](https://ocw.mit.edu/courses/18-s096-matrix-calculus-for-machine-learning-and-beyond-january-iap-2023/mit18_s096iap23_pset2.pdf),
    MIT 18.S096, IAP 2023, Problem 3.*

<!--en:37006531-->
[Discussões](https://d2l.discourse.group/t/36857)

<!--en:e1f80a3e-->
Cálculo Matricial<br>**a jacobiana · regra da cadeia e ordem de multiplicação · método diferencial · regras reversas de camadas (VJPs) · softmax e entropia cruzada**

<!--en:d0f87d05-->
::: {.slide title="De Nós Escalares a Camadas Vetoriais e Matriciais"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:96efe379-->
- **Rede ReLU 2-2-1 em $\mathbf{x} = (1, 1)^\top$:** $g(\mathbf{x}) = \mathbf{w}_2^\top\boldsymbol{\varphi}(\mathbf{W}_1\mathbf{x} + \mathbf{b})$ produz $\mathbf{a} = (3, -2)^\top$, $\mathbf{h} = (3, 0)^\top$ e $g = 6$.

<!--en:64181478-->
- **Três formas distintas de derivada:** jacobiana da entrada $\partial g/\partial\mathbf{x} \in \mathbb{R}^{1 \times 2}$, gradiente dos pesos $\nabla_{\mathbf{W}_1}g \in \mathbb{R}^{2 \times 2}$ e jacobiana da camada oculta $\partial\mathbf{h}/\partial\mathbf{x} \in \mathbb{R}^{2 \times 2}$.

<!--en:48cd7aad-->
- **Risco de bug de transposição:** esquecer uma transposta em uma matriz quadrada de pesos não gera erro de forma; o método diferencial evita isso.

<!--en:13c16d9b-->
::: {.slide title="A Jacobiana: Melhor Transformação Linear para Funções Vetoriais"}

<!--en:d4577a42-->
[Definição e Elementos]{.kicker}

<!--en:ad547e4e-->
- **Linearização vetorial de primeira ordem:** $\mathbf{f}(\mathbf{x} + \boldsymbol{\delta}) = \mathbf{f}(\mathbf{x}) + \mathbf{J}_{\mathbf{f}}(\mathbf{x})\boldsymbol{\delta} + o(\|\boldsymbol{\delta}\|)$, em que $[\mathbf{J}_{\mathbf{f}}(\mathbf{x})]_{ij} = \frac{\partial f_i}{\partial x_j}(\mathbf{x}) \in \mathbb{R}^{m \times n}$.

<!--en:132eb3c0-->
- **Visão por linhas e por colunas:** a linha $i$ é $\nabla f_i(\mathbf{x})^\top$; a coluna $j$ é $\partial\mathbf{f}/\partial x_j$.

<!--en:d8265172-->
- **Aplicação curva $(x+\sin y, y+x^2/2)^\top$ em $(0.5, 0.5)^\top$:** $\mathbf{J}_{\mathbf{f}} = \left(\begin{smallmatrix}1 & \cos 0.5 \\ 0.5 & 1\end{smallmatrix}\right)$.

<!--en:4642dbb5-->
::: {.slide title="Geometria da Jacobiana: Círculos São Levados em Elipses"}

<!--en:7dff711d-->
[Distorção por Valores Singulares]{.kicker}

<!--en:1b9d1321-->
- **Distorção afim local:** perto de $\mathbf{x}_0 = (0.5, 0.5)^\top$, $\mathbf{f}(\mathbf{x}_0 + \boldsymbol{\delta})$ age como a transformação linear $\mathbf{f}(\mathbf{x}_0) + \mathbf{J}(\mathbf{x}_0)\boldsymbol{\delta}$.

<!--en:d5894f06-->
- **Os valores singulares governam os semieixos:** qualquer matriz leva um círculo de raio $r$ em uma elipse cujos semieixos são $r\sigma_1$ e $r\sigma_2$, em que $\sigma_1 \approx 1.706$ e $\sigma_2 \approx 0.329$ são os valores singulares de $\mathbf{J}(\mathbf{x}_0)$.

<!--en:fb9bbdf0-->
- **Convergência quadrática da discrepância:** no raio $r = 0.35$, a imagem verdadeira (azul) afasta-se da elipse jacobiana (laranja tracejada) por no máximo $0.061$; reduzir o raio pela metade para $r = 0.175$ corta a diferença por quatro, para $0.015$.

<!--en:03a44dab-->
::: {.slide title="Verificando o Decaimento Quadrático do Resto da Jacobiana"}

<!--en:7484a6ca-->
[Verificação Empírica]{.kicker}

<!--en:3f8fcdd9-->
Reduzir o passo $\boldsymbol{\delta}$ dez vezes por vez confirma que o erro relativo da aproximação linear $\|\mathbf{f}(\mathbf{x}_0 + \boldsymbol{\delta}) - \mathbf{f}(\mathbf{x}_0) - \mathbf{J}(\mathbf{x}_0)\boldsymbol{\delta}\| / \|\boldsymbol{\delta}\|$ decai linearmente com $\|\boldsymbol{\delta}\|$:

<!--en:5c404f30-->
**Condição suficiente para existir a jacobiana:** assim como na §{sec_mdl-multivariable_calculus}, a existência isolada das derivadas parciais não basta ($2xy/(x^2+y^2)$ em $\mathbf{0}$ não possui jacobiana); se todas as parciais $\partial f_i / \partial x_j$ forem **contínuas** perto de $\mathbf{x}$, $\mathbf{f}$ é diferenciável em $\mathbf{x}$, e aplicações suaves ($C^2$) apresentam erro $O(\|\boldsymbol{\delta}\|^2)$.

<!--en:7ef510b6-->
::: {.slide title="Leiaute de Numerador vs. Denominador e Regras de Forma"}

<!--en:f2a77ed4-->
[Convenções de Forma]{.kicker}

<!--en:3ec2624f-->
- **Jacobiana $\mathbf{J}_{\mathbf{f}} \in \mathbb{R}^{m \times n}$ (leiaute de numerador):** compõe-se diretamente via $\mathbf{J}_{\mathbf{g}}\mathbf{J}_{\mathbf{f}}$ sem transpostas.

<!--en:c94acb1a-->
- **Gradiente $\nabla_{\mathbf{X}} f$ (invariante áureo de forma):** sempre reproduz exatamente a forma de $\mathbf{X}$ (coluna $\mathbb{R}^{n \times 1}$ ou matriz $\mathbb{R}^{p \times q}$) via $df = \langle \nabla_{\mathbf{X}} f, d\mathbf{X}\rangle$.

<!--en:0f5e69ed-->
- **Hessiana $\mathbf{H}_f = \mathbf{J}_{\nabla f} \in \mathbb{R}^{n \times n}$:** jacobiana da aplicação gradiente.

<!--en:9297b85f-->
::: {.slide title="A Regra da Cadeia para Jacobianas: Multiplicação de Matrizes"}

<!--en:4bd86744-->
[Composição de Aplicações]{.kicker}

<!--en:992e4c41-->
- **Regra da cadeia matricial:** se $\mathbf{f} : \mathbb{R}^n \to \mathbb{R}^p$ e $\mathbf{g} : \mathbb{R}^p \to \mathbb{R}^m$ são diferenciáveis, então $\mathbf{J}_{\mathbf{g} \circ \mathbf{f}}(\mathbf{x}) = \mathbf{J}_{\mathbf{g}}(\mathbf{f}(\mathbf{x}))\,\mathbf{J}_{\mathbf{f}}(\mathbf{x})$.

<!--en:7f494752-->
- **Demonstração em três linhas:** $\boldsymbol{\eta} = \mathbf{A}\boldsymbol{\delta} + o(\|\boldsymbol{\delta}\|) \implies \mathbf{g}(\mathbf{y}+\boldsymbol{\eta}) = \mathbf{g}(\mathbf{y}) + \mathbf{B}\mathbf{A}\boldsymbol{\delta} + o(\|\boldsymbol{\delta}\|)$.

<!--en:b168b3d1-->
- **Conexão com a soma de caminhos:** $[\mathbf{B}\mathbf{A}]_{ik} = \sum_{j=1}^p \frac{\partial g_i}{\partial y_j}\frac{\partial f_j}{\partial x_k}$.

<!--en:12f6e8d1-->
::: {.slide title="Jacobiana de um Perceptron Multicamadas"}

<!--en:1ab75ad2-->
[Fatores por Camada]{.kicker}

<!--en:f631a960-->
- **Três camadas compostas em nossa rede $\mathrm{ReLU}$ 2-2-1:**
  1. A camada afim $\mathbf{a} = \mathbf{W}_1\mathbf{x} + \mathbf{b}$ tem jacobiana $\mathbf{J}_1 = \mathbf{W}_1$.
  2. A $\mathrm{ReLU}$ elemento a elemento $\mathbf{h} = \boldsymbol{\varphi}(\mathbf{a})$ desacopla coordenadas, logo sua jacobiana é diagonal: $\mathbf{J}_2 = \operatorname{diag}(\mathbf{m})$ com máscara indicadora $m_i = \mathbf{1}(a_i > 0)$.
  3. A camada de saída $g = \mathbf{w}_2^\top \mathbf{h}$ tem jacobiana linha $1 \times 2$ dada por $\mathbf{J}_3 = \mathbf{w}_2^\top$.

<!--en:25c61bfd-->
- **Em $\mathbf{x} = (1, 1)^\top$ ($\mathbf{a} = (3, -2)^\top$, $\mathbf{m} = (1, 0)^\top$):** o produto resulta em $(2, 4)$:
  $$\mathbf{J}_g(\mathbf{x}) = \mathbf{w}_2^\top \operatorname{diag}(\mathbf{m})\,\mathbf{W}_1$$

<!--en:0fbfc3f8-->
::: {.slide title="Verificando a Jacobiana da Rede 2-2-1 em Código"}

<!--en:0b41a912-->
[Verificação com Autograd]{.kicker}

<!--en:05c5b73e-->
Para uma rede de $K$ camadas $\mathbf{f} = \mathbf{f}_K \circ \cdots \circ \mathbf{f}_1$, iterar a regra da cadeia fornece $\mathbf{J} = \mathbf{J}_K \mathbf{J}_{K-1} \cdots \mathbf{J}_1$, intercalando matrizes de pesos $\mathbf{W}_k$ com máscaras diagonais de ativação $\operatorname{diag}(\boldsymbol{\varphi}_k')$ de custo $O(n)$:

<!--en:f64209b0-->
::: {.slide title="Produtos Profundos de Jacobianas: Normas que Somem e Explodem"}

<!--en:5695923a-->
[Escala Espectral]{.kicker}

<!--en:f992edef-->
- **Escala exponencial com a profundidade ($\mathbf{J} = \mathbf{J}_K \cdots \mathbf{J}_1$):** para uma matriz repetida $\mathbf{W} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1}$, $\mathbf{W}^K = \mathbf{V}\boldsymbol{\Lambda}^K\mathbf{V}^{-1}$ escala como $|\lambda_{\max}|^K$.

<!--en:439bb8d8-->
- **Na profundidade $K = 50$:** $|\lambda_{\max}| = 0.9 \implies 0.9^{50} \approx 0.005$ (desaparecimento); $|\lambda_{\max}| = 1.1 \implies 1.1^{50} \approx 117$ (explosão).

<!--en:89772c56-->
- **Gradientes da entrada vs. dos pesos:** $\mathbf{J}_K \cdots \mathbf{J}_1$ fornece $\partial g/\partial\mathbf{x}$; o treinamento precisa de $\nabla_{\mathbf{W}_k}\ell$.

<!--en:72f7e9ca-->
::: {.slide title="Associatividade e a Diferença de Custo de 670×"}

<!--en:a688e324-->
[Ordem de Multiplicação]{.kicker}

<!--en:db9d17e9-->
- **Mesmo produto, parentetizações diferentes:** para diferenciar uma perda escalar $\ell$, multiplicamos um vetor linha $1 \times h$ dado por $\mathbf{u}^\top = \partial\ell/\partial\mathbf{h}_3$ em $\mathbf{J}_3\mathbf{J}_2\mathbf{J}_1$ (com $h = n = 1000$).

<!--en:d649d55e-->
- **Da esquerda para a direita (modo reverso / VJP):** $(((\mathbf{u}^\top \mathbf{J}_3)\mathbf{J}_2)\mathbf{J}_1)$ mantém cada resultado intermediário como vetor linha $1 \times h$: três produtos matriz–vetor custando $h^2 + h^2 + hn = 3 \times 10^6$ multiplicações.

<!--en:a6cb1ef8-->
- **Da direita para a esquerda (armadilha matriz–matriz):** formar $\mathbf{J}_2\mathbf{J}_1$ e $\mathbf{J}_3(\mathbf{J}_2\mathbf{J}_1)$ primeiro custa $2h^2n + hn = 2.001 \times 10^9$ multiplicações — uma **lentidão de $667\times$ ($2h/3$)**.

<!--en:764cda10-->
::: {.slide title="O Método Diferencial: Uma Regra Substitui Tabelas"}

<!--en:13e64b06-->
[Diferenciais de Primeira Ordem]{.kicker}

<!--en:324d75e8-->
- **Passo 1: expandir $df$:** aplique linearidade, regra do produto matricial $d(\mathbf{A}\mathbf{B}) = (d\mathbf{A})\mathbf{B} + \mathbf{A}(d\mathbf{B})$, transposição $d(\mathbf{A}^\top) = (d\mathbf{A})^\top$ e regra elemento a elemento $d\varphi(\mathbf{X}) = \varphi'(\mathbf{X})\odot d\mathbf{X}$.

<!--en:4a59db87-->
- **Passo 2: identificar o produto interno canônico:** reorganize na forma $df = \langle \mathbf{M}, d\mathbf{X}\rangle = \operatorname{tr}(\mathbf{M}^\top d\mathbf{X})$ e leia $\nabla_{\mathbf{X}} f = \mathbf{M}$.

<!--en:47121926-->
::: {.slide title="A Regra de Movimentação no Traço para Isolar dX"}

<!--en:9b4b7f38-->
[Álgebra Adjunta]{.kicker}

<!--en:4aef26e1-->
- **Identidade cíclica do traço ($\operatorname{tr}(\mathbf{U}\mathbf{V}) = \operatorname{tr}(\mathbf{V}\mathbf{U})$):**
  - Multiplicador à esquerda: $\langle \mathbf{A}, \mathbf{B}\mathbf{C}\rangle = \langle \mathbf{B}^\top\mathbf{A}, \mathbf{C}\rangle$.
  - Multiplicador à direita: $\langle \mathbf{A}, \mathbf{B}\mathbf{C}\rangle = \langle \mathbf{A}\mathbf{C}^\top, \mathbf{B}\rangle$.
  - Máscara de Hadamard: $\langle \mathbf{A}, \mathbf{B} \odot \mathbf{C}\rangle = \langle \mathbf{A} \odot \mathbf{B}, \mathbf{C}\rangle$.

<!--en:f450828a-->
::: {.slide title="Deduzindo Gradientes Lineares, Quadráticos e de Mínimos Quadrados"}

<!--en:e0bca90d-->
[Deduções Resolvidas]{.kicker}

<!--en:8808a9f1-->
- **1. Forma linear $\mathbf{a}^\top\mathbf{x}$:** $df = \langle \mathbf{a}, d\mathbf{x}\rangle \implies \nabla_{\mathbf{x}}(\mathbf{a}^\top\mathbf{x}) = \mathbf{a}$.

<!--en:a20088bb-->
- **2. Forma quadrática $\mathbf{x}^\top\mathbf{A}\mathbf{x}$:** $df = \langle (\mathbf{A} + \mathbf{A}^\top)\mathbf{x}, d\mathbf{x}\rangle \implies \nabla_{\mathbf{x}}(\mathbf{x}^\top\mathbf{A}\mathbf{x}) = (\mathbf{A} + \mathbf{A}^\top)\mathbf{x}$ ($= 2\mathbf{A}\mathbf{x}$ somente se $\mathbf{A} = \mathbf{A}^\top$).

<!--en:7c4f3b2d-->
- **3. Mínimos quadrados $\|\mathbf{W}\mathbf{x} - \mathbf{y}\|_2^2$:** $d\ell = \langle 2\mathbf{r}\mathbf{x}^\top, d\mathbf{W}\rangle \implies \nabla_{\mathbf{W}}\ell = 2(\mathbf{W}\mathbf{x} - \mathbf{y})\mathbf{x}^\top$.

<!--en:15c5760f-->
::: {.slide title="Testes de Coerência: Forma, Escalar 1×1 e Matriz Não Simétrica"}

<!--en:2bbfdc94-->
[Depurando Gradientes Matriciais]{.kicker}

<!--en:58ec089c-->
- **1. Verificação de forma:** captura transpostas ausentes em matrizes retangulares ($p \neq q$), mas deixa escapar matrizes quadradas ($p = q$).

<!--en:4d887d7a-->
- **2. Verificação escalar $1 \times 1$:** captura fatores $2$ e sinais trocados, mas ignora todas as transpostas.

<!--en:c7c6cd46-->
- **3. Teste numérico não simétrico:** comparar com o autograd em uma matriz quadrada aleatória não simétrica captura *todos* os bugs.

<!--en:4c25d777-->
::: {.slide title="A Regra Reversa Geral (VJP) de uma Camada"}

<!--en:03a307b1-->
[Adjuntos da Camada]{.kicker}

<!--en:9e452ada-->
- **Sem jacobianas tensoriais de $10^{12}$ elementos:** uma camada $\mathbf{Y} = \mathbf{F}(\mathbf{X})$ leva o adjunto recebido $\bar{\mathbf{Y}} = \nabla_{\mathbf{Y}}\ell$ diretamente em $\bar{\mathbf{X}} = \nabla_{\mathbf{X}}\ell$.

<!--en:7e16b360-->
- **Identidade de dualidade do adjunto:** $\bar{\mathbf{X}}$ é a única matriz que satisfaz $\langle \bar{\mathbf{X}}, d\mathbf{X}\rangle = \langle \bar{\mathbf{Y}}, d\mathbf{Y}\rangle$ para todo $d\mathbf{X}$.

<!--en:a3d8b867-->
- **VJP vetorial:** quando $d\mathbf{y} = \mathbf{J}\,d\mathbf{x}$, vale $\bar{\mathbf{x}} = \mathbf{J}^\top\bar{\mathbf{y}}$.

<!--en:61c352a7-->
::: {.slide title="Regras Reversas para Multiplicação Matricial em Lote"}

<!--en:7d71c639-->
[Operações Centrais do MLP]{.kicker}

<!--en:4748213d-->
- **Produto matricial em lote ($\mathbf{Y} = \mathbf{X}\mathbf{W}$):** $\langle \bar{\mathbf{Y}}, (d\mathbf{X})\mathbf{W} + \mathbf{X}(d\mathbf{W})\rangle$ fornece de imediato $\bar{\mathbf{X}} = \bar{\mathbf{Y}}\mathbf{W}^\top$ e $\bar{\mathbf{W}} = \mathbf{X}^\top\bar{\mathbf{Y}}$.

<!--en:0cd524c4-->
- **Regras elemento a elemento e de viés:** $\mathbf{Y} = \boldsymbol{\varphi}(\mathbf{X}) \implies \bar{\mathbf{X}} = \varphi'(\mathbf{X}) \odot \bar{\mathbf{Y}}$; $\mathbf{Z} = \mathbf{Y} + \mathbf{1}\mathbf{b}^\top \implies \bar{\mathbf{b}} = \bar{\mathbf{Z}}^\top\mathbf{1}$.

<!--en:4ed495b8-->
::: {.slide title="Capturando Bugs de Transposição em Matrizes Quadradas"}

<!--en:1b718c47-->
[Verificação Numérica]{.kicker}

<!--en:53ac6452-->
Podemos testar diretamente as regras reversas do produto matricial diferenciando a sonda escalar $s = \langle \bar{\mathbf{Y}}, \mathbf{X}\mathbf{W}\rangle$ em matrizes $3 \times 3$ aleatórias **quadradas e não simétricas**, ao lado de erros plausíveis de transposição de mesma forma:

<!--en:16ad2ee2-->
Toda regra deduzida imprime `True`, enquanto todo palpite errado plausível (`2 A x`, `Ybar W` e `(X^T Ybar)^T`) imprime `False`. Sempre teste regras reversas personalizadas em matrizes não simétricas.

<!--en:9df08b40-->
::: {.slide title="Rastreando à Mão Todos os Gradientes da Rede 2-2-1"}

<!--en:94e42837-->
[Varredura Completa por Camadas]{.kicker}

<!--en:fab30781-->
Aplicar nossas três regras locais de VJP de trás para frente a partir de $\bar{g} = 1$ em $\mathbf{x} = (1, 1)^\top$ (onde $\mathbf{a} = (3, -2)^\top$, máscara $\mathbf{m} = (1, 0)^\top$, $\mathbf{h} = (3, 0)^\top$) produz todos os gradientes de parâmetros da rede 2-2-1:

<!--en:e6d335c1-->
1. **Camada de saída $g = \mathbf{w}_2^\top\mathbf{h}$:** $\bar{\mathbf{h}} = \bar{g}\mathbf{w}_2 = (2, -1)^\top$ e $\bar{\mathbf{w}}_2 = \bar{g}\mathbf{h} = (3, 0)^\top$.

<!--en:aee07695-->
2. **$\mathrm{ReLU}$ e viés $\mathbf{h} = \boldsymbol{\varphi}(\mathbf{a})$, $\mathbf{a} = \mathbf{W}_1\mathbf{x} + \mathbf{b}$:** $\bar{\mathbf{a}} = \mathbf{m} \odot \bar{\mathbf{h}} = (2, 0)^\top$ e $\bar{\mathbf{b}} = \bar{\mathbf{a}} = (2, 0)^\top$.

<!--en:4bc45c8f-->
3. **Primeira camada linear:** $\bar{\mathbf{W}}_1 = \bar{\mathbf{a}}\mathbf{x}^\top$ $= \begin{pmatrix} 2 & 2 \\ 0 & 0 \end{pmatrix}$ e $\bar{\mathbf{x}} = \mathbf{W}_1^\top\bar{\mathbf{a}} = (2, 4)^\top$.

<!--en:dfa56fb2-->
::: {.slide title="A Jacobiana do Softmax e a Convexidade de Log-Soma-Exp"}

<!--en:c389af16-->
[Derivadas do Classificador]{.kicker}

<!--en:235473c4-->
- **Jacobiana do softmax:** diferenciar $p_i = e^{z_i}/\sum_k e^{z_k}$ fornece $\mathbf{J}_{\operatorname{softmax}}(\mathbf{z}) = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$, com vetor nulo $\mathbf{1}$ decorrente da invariância por translação.

<!--en:d23277f6-->
- **Demonstração estatística da convexidade de LSE:** como $\mathbf{p} = \nabla\operatorname{LSE}(\mathbf{z})$, vale $\mathbf{v}^\top\mathbf{H}_{\operatorname{LSE}}\mathbf{v} = \operatorname{Var}_{I \sim \mathbf{p}}(v_I) \ge 0$ em toda parte.

<!--en:a74927d0-->
::: {.slide title="Softmax + Entropia Cruzada Simplifica-se para p − y"}

<!--en:09e7377e-->
[Gradiente nos Logits]{.kicker}

<!--en:4d9220bf-->
- **Cancelamento limpo de $1/p_i$:** multiplicar $\frac{\partial\ell}{\partial p_i} = -\frac{y_i}{p_i}$ por $\mathbf{J}_{\operatorname{softmax}} = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$ cancela $p_i$ no denominador.

<!--en:6eaf1fbd-->
- **Fórmula do gradiente nos logits:** $\nabla_{\mathbf{z}}\ell = \bigl(\sum_{i=1}^C y_i\bigr)\mathbf{p} - \mathbf{y}$, que se reduz a $\mathbf{p} - \mathbf{y}$ sempre que $\sum_{i=1}^C y_i = 1$.

<!--en:80eb705c-->
::: {.slide title="Verificando o Espectro do Softmax e o Caso de Alvo Two-Hot"}

<!--en:f989df99-->
[Verificação em Código]{.kicker}

<!--en:513c7091-->
Nos logits $\mathbf{z} = (1, -0.5, 2)^\top$, a jacobiana do softmax tem um autovalor nulo (ao longo de $\mathbf{1}$) e dois autovalores positivos, enquanto um alvo two-hot não normalizado $\mathbf{y} = (1, 1, 0)^\top$ ($\sum_i y_i = 2$) tem gradiente $2\mathbf{p} - \mathbf{y}$ em vez de $\mathbf{p} - \mathbf{y}$:

<!--en:43215298-->
::: {.slide title="Teste de Conceitos: Cálculo Matricial"}

<!--en:b6d9a92f-->
[Revisão e Prática]{.kicker}

<!--en:712482ed-->
Use o método diferencial, a regra de movimentação no traço e a regra da cadeia para jacobianas para responder a estas três questões:

<!--en:dbe7b769-->
1. **Gradiente na fatoração de matrizes:** para a perda $\ell(\mathbf{U}, \mathbf{V}) = \tfrac{1}{2}\|\mathbf{U}\mathbf{V} - \mathbf{X}\|_F^2$ com resíduo $\mathbf{R} = \mathbf{U}\mathbf{V} - \mathbf{X} \in \mathbb{R}^{m \times n}$, $\mathbf{U} \in \mathbb{R}^{m \times r}$ e $\mathbf{V} \in \mathbb{R}^{r \times n}$, use $d\ell = \langle \mathbf{R}, (d\mathbf{U})\mathbf{V} + \mathbf{U}(d\mathbf{V})\rangle$ para encontrar $\nabla_{\mathbf{U}}\ell$ e $\nabla_{\mathbf{V}}\ell$.

<!--en:1e08faa9-->
2. **Complexidade do VJP do softmax:** na autoatenção sobre $C$ classes/tokens, formar $\mathbf{J}_{\operatorname{softmax}} \in \mathbb{R}^{C \times C}$ e multiplicá-la por $\mathbf{u}$ leva $O(C^2)$ operações. Com que custo $\mathbf{J}_{\operatorname{softmax}}^\top\mathbf{u} = (\operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top)\mathbf{u}$ pode ser avaliado sem formar $\mathbf{J}$?

<!--en:043b5c49-->
3. **Parâmetros de uma ReLU morta:** em nossa rede $\mathrm{ReLU}$ 2-2-1 em $\mathbf{x} = (1, 1)^\top$, a unidade oculta 2 teve pré-ativação $a_2 = -2 < 0$. Quais parâmetros da unidade 2 receberam gradiente não nulo nesse exemplo?

<!--en:557b98b6-->
**Respostas:**

<!--en:bef67de6-->
1. Aplicar a regra de movimentação no traço fornece $d\ell = \langle \mathbf{R}\mathbf{V}^\top, d\mathbf{U}\rangle + \langle \mathbf{U}^\top\mathbf{R}, d\mathbf{V}\rangle$, logo $\nabla_{\mathbf{U}}\ell = \mathbf{R}\mathbf{V}^\top \in \mathbb{R}^{m \times r}$ e $\nabla_{\mathbf{V}}\ell = \mathbf{U}^\top\mathbf{R} \in \mathbb{R}^{r \times n}$ (ambos com a forma exata de suas variáveis).

<!--en:16ff99d8-->
2. Reescrever $(\operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top)\mathbf{u}$ $= \mathbf{p} \odot \bigl(\mathbf{u} - (\mathbf{p}^\top\mathbf{u})\mathbf{1}\bigr)$ exige apenas um produto escalar $\mathbf{p}^\top\mathbf{u}$, uma subtração com broadcasting e uma multiplicação elemento a elemento: **tempo e memória $O(C)$** em vez de $O(C^2)$.

<!--en:208a945b-->
3. **Nenhum deles:** a linha 2 de $\bar{\mathbf{W}}_1$ é $(0, 0)$, $\bar{b}_2 = 0$ (porque $m_2 = 0$) e $\bar{w}_{2,2} = h_2 = 0$. Se uma unidade $\mathrm{ReLU}$ permanecer negativa em todo o conjunto de treinamento, a descida de gradiente nunca atualizará seus pesos (“$\mathrm{ReLU}$ morta”).

<!--en:1f9deb9b-->
::: {.slide title="Resumo: Cálculo Matricial e Regras Reversas por Camada"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:58d4cc85-->
| Operação / conceito | Fórmula direta | Regra da jacobiana / VJP reverso |

<!--en:0ba85676-->
| **Linearização de aplicação vetorial** | $\mathbf{y} = \mathbf{f}(\mathbf{x}) : \mathbb{R}^n \to \mathbb{R}^m$ | $\mathbf{f}(\mathbf{x}+\boldsymbol{\delta}) \approx \mathbf{f}(\mathbf{x}) + \mathbf{J}_{\mathbf{f}}\boldsymbol{\delta}$, $[\mathbf{J}_{\mathbf{f}}]_{ij} = \frac{\partial f_i}{\partial x_j}$ |

<!--en:f36a3421-->
| **Regra da cadeia e ordem do VJP** | $\mathbf{f} = \mathbf{f}_K \circ \cdots \circ \mathbf{f}_1$ | $\mathbf{u}^\top\mathbf{J} = ((\mathbf{u}^\top\mathbf{J}_K)\cdots)\mathbf{J}_1$ ($O(Kh^2)$ vs. $O(Kh^3)$ da direita p/ a esquerda) |

<!--en:9008e8e7-->
| **Diferencial e movimentação** | $df = \langle \nabla_{\mathbf{X}}f, d\mathbf{X}\rangle = \operatorname{tr}((\nabla_{\mathbf{X}}f)^\top d\mathbf{X})$ | $\langle \mathbf{A}, \mathbf{B}\mathbf{C}\rangle = \langle \mathbf{B}^\top\mathbf{A}, \mathbf{C}\rangle$ $= \langle \mathbf{A}\mathbf{C}^\top, \mathbf{B}\rangle$ |

<!--en:3c8a69e8-->
| **Forma quadrática** | $f(\mathbf{x}) = \mathbf{x}^\top\mathbf{A}\mathbf{x}$ | $\nabla_{\mathbf{x}} f = (\mathbf{A} + \mathbf{A}^\top)\mathbf{x}$ ($= 2\mathbf{A}\mathbf{x}$ sse $\mathbf{A} = \mathbf{A}^\top$) |

<!--en:3b908d6a-->
| **Camada linear em lote** | $\mathbf{Y} = \mathbf{X}\mathbf{W} + \mathbf{1}\mathbf{b}^\top$ | $\bar{\mathbf{X}} = \bar{\mathbf{Y}}\mathbf{W}^\top$, $\bar{\mathbf{W}} = \mathbf{X}^\top\bar{\mathbf{Y}}$, $\bar{\mathbf{b}} = \bar{\mathbf{Y}}^\top\mathbf{1}$ |

<!--en:a29b74ac-->
| **Ativação elemento a elemento** | $\mathbf{Y} = \boldsymbol{\varphi}(\mathbf{X})$ | $\bar{\mathbf{X}} = \varphi'(\mathbf{X}) \odot \bar{\mathbf{Y}}$ (máscara diagonal em $O(n)$ operações) |

<!--en:f93de165-->
| **Softmax e entropia cruzada** | $\mathbf{p} = \operatorname{softmax}(\mathbf{z})$, $\ell = -\mathbf{y}^\top\log\mathbf{p}$ | $\mathbf{J}_{\operatorname{softmax}} = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$; $\nabla_{\mathbf{z}}\ell = \mathbf{p} - \mathbf{y}$ (quando $\sum_i y_i = 1$) |
