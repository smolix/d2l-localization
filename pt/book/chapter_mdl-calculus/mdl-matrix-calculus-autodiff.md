<!--en:321a9f76-->
# Diferenciação Automática

<!--en:0648fb11-->
Ao longo da parte *Fundamentos* deste livro, todo gradiente veio de uma única chamada ao motor de diferenciação automática do framework. A seção anterior mostrou o que essa chamada calcula matematicamente: a derivada de uma rede é um produto de jacobianas, uma por camada, e a ordem em que multiplicamos essas matrizes determina o custo. Um programa real, contudo, não é uma lista arrumada de matrizes; é uma sequência de somas, multiplicações e chamadas de funções. Como um framework extrai esses fatores a partir de código comum, e como os multiplica na ordem econômica?

<!--en:1631e647-->
A economia proporcionada pela ordem certa torna-se inconfundível em uma rede moderna. Considere um modelo com $10^8$ parâmetros que produz uma única perda escalar $\ell$. Cada passo de treinamento precisa da derivada de $\ell$ em relação a todos os $10^8$ parâmetros. A abordagem direta por diferenças finitas desloca um parâmetro por vez, reexecuta a rede e divide a variação em $\ell$ pelo deslocamento. Isso exige $10^8$ execuções por passo. A 10 ms por execução, calcular um único gradiente levaria $10^6$ s, quase doze dias, e a escolha do tamanho do passo ainda introduziria erros de truncamento e de arredondamento. A retropropagação retorna todas as $10^8$ derivadas, exatas até o arredondamento de ponto flutuante, por aproximadamente o custo de três execuções diretas, cerca de 30 ms. Esta seção explica de onde vem esse ganho de um fator de $10^8$.

<!--en:ed16a9dd-->
A ideia central é surpreendentemente simples: um produto de jacobianas pode ser avaliado a partir de qualquer uma das extremidades. Começando pela extremidade da entrada, cada passagem propaga uma direção de entrada para frente, de modo que $10^8$ entradas exigem $10^8$ passagens. Começando pela extremidade da perda, cada passagem propaga uma direção de saída para trás, e uma perda escalar tem apenas uma única saída.

<!--en:625eb165-->
Na :numref:`sec_autograd`, vimos como invocar ambos os modos em um framework de aprendizado profundo. Aqui abrimos o capô. Construiremos o modo direto e o modo reverso do zero em poucas dezenas de linhas de Python, demonstraremos que retornam derivadas verdadeiras, rastrearemos uma passagem reversa à mão e mediremos o custo de cada modo. Em seguida, comporemos os dois modos para calcular a curvatura de segunda ordem ao longo de uma direção e para diferenciar a solução de uma equação sem diferenciar através do próprio solucionador. Duas conclusões destacam-se acima das demais: avaliar um programa sobre *números duais* produz derivadas automaticamente (a única proposição da seção), e cada varredura custa apenas um pequeno múltiplo de uma avaliação do programa, cabendo ao modo direto uma varredura por direção de entrada e ao modo reverso uma por direção de saída. Em uma primeira leitura, pode-se deixar a :numref:`subsec_mdl-composing-products` para uma segunda passagem.

<!--en:1f40d413-->
Três pequenos exemplos correntes ancorarão a discussão: a função log-soma-exp do capítulo $\ell(\mathbf x)=\log\sum_j e^{x_j}$, cujo gradiente é o softmax; a aplicação plana $\mathbf f(x,y)=(x+\sin y,\ y+x^2/2)$ da seção anterior; e a expressão polinomial $y=(uv+u)^2$, pequena o suficiente para ser acompanhada inteiramente à mão.

<!--en:857f9054-->
Utilizamos as seguintes importações ao longo desta seção.

<!--en:7286bb23-->
## Modo Direto e Números Duais

<!--en:12712f02-->
### Números Duais

<!--en:c9c7c82f-->
Queremos obter tanto o valor de um programa quanto sua derivada a partir de uma única execução, sem tamanho de passo para ajustar e sem escrever de antemão uma fórmula simbólica para $f'$. O truque consiste em uma extensão notavelmente pequena dos números reais. Adjuntamos um novo símbolo $\varepsilon$ que é não nulo, mas cujo quadrado se anula:

<!--en:227df8ba-->
Com essa única regra estabelecida, calculamos com expressões da forma $a+b\varepsilon$, chamadas *números duais*, usando as regras usuais da álgebra. Toda regra de diferenciação na :numref:`sec_mdl-single_variable_calculus` funciona descartando termos de segunda ordem, e definir $\varepsilon^2=0$ embute esse descarte diretamente na aritmética.

<!--en:0b154256-->
Vejamos o que acontece quando aplicamos essa regra a $3+\varepsilon$. Elevá-lo ao quadrado e ao cubo resulta em

<!--en:fb75e3df-->
Observe os coeficientes de $\varepsilon$: $6$ e $27$ são as derivadas de $x^2$ e $x^3$ em $x=3$. Não invocamos nenhuma regra de diferenciação; as derivadas saíram diretamente da multiplicação. O mesmo vale para qualquer produto. Multiplicar dois números duais e descartar o termo em $\varepsilon^2$ fornece

<!--en:197effbc-->
Se $b$ e $d$ são as derivadas de duas grandezas cujos valores são $a$ e $c$, então $ad+bc$ é a derivada de seu produto. A multiplicação de números duais simplesmente é a regra do produto.

<!--en:37da98d4-->
Um leitor cético pode objetar que nenhum número pode ser não nulo e ainda assim ter quadrado zero. Nenhum número real pode, é claro, mas uma matriz facilmente pode. Tome $\varepsilon=\left(\begin{smallmatrix}0&1\\0&0\end{smallmatrix}\right)$. Então $\varepsilon^2=\mathbf 0$, o número dual $a+b\varepsilon$ torna-se a matriz $2\times2$ dada por $\left(\begin{smallmatrix}a&b\\0&a\end{smallmatrix}\right)$, e a multiplicação usual de matrizes $\left(\begin{smallmatrix}a&b\\0&a\end{smallmatrix}\right)\left(\begin{smallmatrix}c&d\\0&c\end{smallmatrix}\right)=\left(\begin{smallmatrix}ac&ad+bc\\0&ac\end{smallmatrix}\right)$ reproduz a :eqref:`eq_mdl-dual-mul`. Números duais são tão concretos quanto matrizes $2\times2$, assim como números complexos são tão concretos quanto rotações e mudanças de escala no plano.

<!--en:741a785b-->
Programas reais também chamam funções elementares como $\sin$, $\exp$ e $\log$. Para uma função $\varphi$ dada por sua série de Taylor em torno de $a$, substituir $a+b\varepsilon$ na série anula todos os termos de $(b\varepsilon)^2$ em diante, restando apenas a aproximação linear:

<!--en:ca831bcd-->
Assim, $e^{a+b\varepsilon}=e^a+e^a b\,\varepsilon$ e $\sin(a+b\varepsilon)=\sin a+(\cos a)\,b\,\varepsilon$ são impostas pela própria álgebra. Para uma operação elementar que seja apenas diferenciável em $a$, e não analítica, adotamos a fórmula acima como definição de sua ação sobre números duais. Em ambos os casos, a parte em $\varepsilon$ obedece à regra da cadeia: a derivada de entrada $b$ do argumento é multiplicada pela derivada local $\varphi'(a)$.

<!--en:6b5f4848-->
**Proposição (números duais calculam derivadas).** *Seja $f$ uma expressão construída a partir de constantes, da identidade, de somas, de produtos e de funções elementares $\varphi$ (como $\sin$, $\exp$, $\log$). Suponha que cada função elementar seja diferenciável no argumento que recebe quando $f$ é avaliada em $x$ (para $\log$, um argumento positivo). Então avaliar a mesma expressão sobre o número dual $x+\varepsilon$ produz*

<!--en:e49bb84e-->
**Demonstração.** Procedemos por indução estrutural sobre a expressão. Uma constante $c$ é representada como $c+0\varepsilon$ e a identidade como $x+1\varepsilon$, de modo que suas partes em $\varepsilon$ são suas derivadas, $0$ e $1$. Suponha agora que duas subexpressões satisfaçam $g(x+\varepsilon)=g(x)+g'(x)\varepsilon$ e $h(x+\varepsilon)=h(x)+h'(x)\varepsilon$. Sua soma tem parte em $\varepsilon$ igual a $g'+h'=(g+h)'$. Pela :eqref:`eq_mdl-dual-mul`, seu produto tem parte em $\varepsilon$ igual a $g'h+gh'=(gh)'$. Por fim, aplicar uma função elementar $\varphi$ a $g$ produz, pela regra acima com $a=g(x)$ e $b=g'(x)$, a parte em $\varepsilon$ dada por $\varphi'(g(x))\,g'(x)=(\varphi\circ g)'(x)$. Toda forma de combinar subexpressões preserva a propriedade, logo a expressão completa satisfaz a :eqref:`eq_mdl-dual-eval`. $\blacksquare$

<!--en:6948668f-->
Para diferenciar um programa, basta portanto executá-lo sobre $x+\varepsilon$ e ler a parte em $\varepsilon$ da saída. Programas com laços e desvios condicionais também são tratados automaticamente: para qualquer entrada fixa, o programa executa uma única sequência concreta de operações elementares, que é uma expressão exatamente dessa forma, e a execução com números duais diferencia esse caminho executado (a :numref:`subsec_autograd_control_flow` demonstra isso nos frameworks). Note, porém, que o resultado é a derivada do caminho executado, que só coincide com $f'(x)$ se todas as entradas próximas seguirem os mesmos ramos. Um programa que retorna `x` se `x != 0` e `0.0` caso contrário calcula a identidade, mas em $x=0$ executa o ramo constante, e a execução com números duais informa inclinação $0$. Essa é a anomalia que já encontramos com $\mathrm{ReLU}(x)-\mathrm{ReLU}(-x)$ na :numref:`subsec_mdl-nonsmooth-training`. A parte em $\varepsilon$ da entrada, aqui igual a $1$, é chamada de *semente*. Nenhuma expressão simbólica para $f'$ jamais é construída e nenhum tamanho de passo é escolhido; o único erro é o arredondamento de ponto flutuante.

<!--en:eacd806e-->
### Um Motor de Modo Direto

<!--en:7d348b44-->
A sobrecarga de operadores transforma essa álgebra diretamente em código. A classe `Dual` abaixo armazena um valor $a$ junto com sua parte de derivada $b$, que chamamos de *tangente* e escrevemos como $\dot v$ para uma grandeza $v$. Ela implementa a :eqref:`eq_mdl-dual-mul` para `*` e dota `sin`, `exp` e `log` da regra das operações elementares. Um contador de classe `ops` contabiliza quantas operações elementares foram executadas, o que usaremos para medir o custo na :numref:`subsec_mdl-cost-asymmetry`.

<!--en:574827a6-->
Vamos testar `Dual` em $f(x)=\sin(x^2)+e^x$ no ponto $x=1.3$ passando $1.3+\varepsilon$, e comparar sua parte em $\varepsilon$ com a derivada deduzida à mão $f'(x)=2x\cos(x^2)+e^x$:

<!--en:a240c9e2-->
Uma única execução retorna tanto o valor da função $4.6622$ quanto a derivada $3.360101$, coincidindo com a fórmula analítica em todos os dígitos impressos.

<!--en:90a10706-->
Um exemplo de uma única variável, porém, esconde a principal limitação do modo direto. Considere log-soma-exp na entrada tridimensional $\mathbf x=(1,-0.5,2)$, cujo gradiente é o softmax $\partial\ell/\partial x_j=e^{x_j}/\sum_k e^{x_k}=p_j$. De quantas passagens o modo direto precisa para obter esse gradiente completo? Semear a entrada $j$ com $1$ e todas as demais entradas com $0$ produz apenas a derivada parcial isolada $\partial\ell/\partial x_j$ na parte em $\varepsilon$ da saída, e nada além disso.

<!--en:4f9c4181-->
São necessárias três passagens. Cada passagem recalcula o mesmo valor $2.371539$ e recupera apenas um elemento do softmax: $0.253716$, $0.056612$ ou $0.689672$. Mais geralmente, um gradiente sobre $n$ entradas exige $n$ passagens. Para a rede de $10^8$ parâmetros da abertura, isso nos devolve exatamente às $10^8$ execuções do programa. O modo direto elimina o tamanho de passo das diferenças finitas, mas não o número de execuções.

<!--en:63962663-->
### Tangentes Vetoriais e Colunas da Jacobiana

<!--en:7c11e887-->
Considere agora uma aplicação vetorial $\mathbf f:\mathbb R^n\to\mathbb R^m$ com jacobiana $\mathbf J$ de forma $m\times n$. O que uma única passagem direta calcula? Suponha que semeemos as entradas com uma direção arbitrária $\mathbf v$, definindo a entrada $j$ como $x_j+v_j\varepsilon$. Aplicar nossa proposição à fatia unidimensional $t\mapsto f_i(\mathbf x+t\mathbf v)$ mostra que a saída $i$ emerge como $f_i(\mathbf x)+(\nabla f_i\cdot\mathbf v)\,\varepsilon$. Reunir as partes em $\varepsilon$ ao longo de todas as $m$ saídas produz, portanto, o vetor $\mathbf J\mathbf v$, conhecido como *produto jacobiana–vetor* (JVP). Quando $\mathbf v$ é o $j$-ésimo vetor da base canônica $\mathbf e_j$, o JVP seleciona a coluna $j$ de $\mathbf J$. Uma passagem direta transporta uma direção de entrada através de toda a aplicação.

<!--en:cc2575ea-->
Vamos verificar isso na aplicação plana $\mathbf f(x,y)=(x+\sin y,\ y+x^2/2)$ em $(0.5,0.5)$. Sua jacobiana, cuja linha $i$ contém as derivadas parciais da saída $i$, é

<!--en:7c90f53d-->
Duas passagens diretas, semeadas primeiro com $\mathbf e_1$ e depois com $\mathbf e_2$, recuperam suas duas colunas.

<!--en:df092509-->
Observe que nada em `Dual` obriga a tangente a ser um escalar. Se atribuirmos a $x$ a tangente vetorial $(1,0)$ e a $y$ a tangente vetorial $(0,1)$, cada operação propaga ambas as direções de entrada simultaneamente, e a tangente da saída $i$ torna-se a linha $i$ de $\mathbf J$. Pode então uma única passagem recuperar a matriz inteira?

<!--en:5da44a95-->
Pode, embora a economia seja ilusória. Cada operação sobre tangentes atua agora sobre arrays de comprimento $n$, de modo que essa única passagem realiza aproximadamente $n$ vezes mais aritmética do que uma passagem escalar. Contar passagens e contar operações aritméticas não são a mesma coisa, e mediremos a aritmética diretamente na :numref:`subsec_mdl-cost-asymmetry`. Para uma perda escalar com $10^8$ entradas, o modo direto exige ou $10^8$ passagens escalares ou uma única passagem carregando tangentes de comprimento $10^8$. De qualquer maneira, seu trabalho total escala com $n$ execuções do programa.

<!--en:bc687f26-->
## Modo Reverso e a Fita

<!--en:85c480ff-->
### Duas Ordens de um Mesmo Produto

<!--en:3c0d36da-->
Para eliminar o fator $n$, devemos multiplicar a cadeia de derivadas na ordem oposta. Na :numref:`sec_mdl-matrix-calculus`, vimos que a jacobiana de um programa de $K$ passos $\mathbf f=\mathbf f_K\circ\cdots\circ\mathbf f_1$ é o produto das jacobianas de cada passo,

<!--en:eaba6426-->
e que a parentetização desse produto governa seu custo: para três camadas de largura $1000$ multiplicadas por um vetor linha à esquerda, associar pela esquerda exige $3\times10^6$ multiplicações, ao passo que associar pela direita exige $2\times10^9$ (:numref:`fig_mdl-cal-jacobian-chain-order`). Um motor de diferenciação automática nunca materializa explicitamente essas matrizes jacobianas. Em vez disso, propaga um vetor semente através de um passo após o outro. O modo direto multiplica uma direção coluna $\mathbf v$ pela direita; o modo reverso multiplica um vetor linha $\mathbf u^\top$ pela esquerda:

<!--en:3e2a583c-->
Como um vetor semente está presente desde o início, cada etapa é um produto matriz–vetor e nunca um produto matriz–matriz. À esquerda, uma direção de entrada avança para produzir o JVP $\mathbf J\mathbf v$. À direita, uma direção de saída recua para produzir o *produto vetor–jacobiana* (VJP) $\mathbf u^\top\mathbf J$, uma combinação linear das linhas de $\mathbf J$ ponderada por $\mathbf u$. Definir $\mathbf u=\mathbf e_i$ extrai a linha $i$ de $\mathbf J$.

<!--en:5f2e9d3f-->
Dessa simetria decorre a regra fundamental de custo da diferenciação automática. O modo direto exige uma varredura por direção de entrada, enquanto o modo reverso exige uma varredura por direção de saída, e cada varredura custa apenas um pequeno múltiplo constante de avaliar o programa uma única vez. Para programas construídos com $+,-,\times,\div$, Baur e Strassen demonstraram que calcular todas as derivadas parciais em conjunto consome no máximo um múltiplo fixo da contagem de operações do próprio programa, entre três e cinco conforme as operações contabilizadas :cite:`Baur.Strassen.1983`. Uma perda escalar possui uma jacobiana $1\times n$, uma única linha, de modo que uma varredura reversa semeada com $1$ retorna todo o gradiente de uma só vez. A :numref:`fig_mdl-cal-jacobian-shapes` ilustra essa regra em termos das formas matriciais.

<!--en:2081d8d7-->
![A forma da jacobiana decide o modo mais econômico. Uma perda escalar tem jacobiana $1\times n$: uma linha, um VJP, uma passagem reversa. Uma aplicação com uma entrada tem jacobiana $m\times 1$: uma coluna, um JVP, uma passagem direta. Uma jacobiana completa $m\times n$ custa $\min(m,n)$ passagens com o modo mais econômico.](../img/mdl-cal-jacobian-shapes.svg)

<!--en:256bd843-->
Os dois modos avaliam exatamente o mesmo produto matricial a partir de extremidades opostas. Qual extremidade vence depende unicamente da forma de $\mathbf J$: o modo mais barato é aquele cujo número de sementes acompanha o menor lado. Uma perda de rede neural, com uma única saída escalar e milhões ou bilhões de parâmetros, tem a jacobiana mais assimétrica imaginável.

<!--en:4d903979-->
### A Fita

<!--en:f2777096-->
O modo direto e o modo reverso propagam grandezas fundamentalmente distintas. Em um programa que leva a entrada $x$ à saída $y$, a tangente $\dot v$ de uma variável intermediária $v$ mede a velocidade com que $v$ varia quando a entrada se move na direção $\dot x$. Em contrapartida, o *adjunto* $\bar v$ introduzido na :numref:`sec_mdl-chain-rule-graphs` é a derivada total da saída final $y$ em relação a $v$, somada sobre todos os caminhos de $v$ até $y$. Uma tangente depende apenas dos passos *anteriores* a $v$, enquanto um adjunto depende dos passos *posteriores* a $v$. Em $y=v^2$ com $v=3x$, por exemplo, temos $\dot v=3\dot x$ vindo de baixo e $\bar v=2v$ vindo de cima.

<!--en:96343d67-->
Essa assimetria dita como cada modo é executado (:numref:`fig_mdl-cal-fwd-vs-rev`). Como as tangentes movem-se na mesma direção que os valores, o modo direto termina em uma única passagem junto com o próprio programa; `Dual` nunca precisa lembrar valores intermediários passados. Os adjuntos, porém, viajam contra o fluxo de execução: calcular o adjunto de um nó exige os adjuntos de todos os nós que o consomem, e esses só existem depois que o programa chegou à saída. O modo reverso roda, portanto, em duas fases. Primeiro executa o programa para frente registrando cada operação elementar; depois reproduz esse registro de trás para frente. Esse registro chama-se *fita* (tape), ou lista de Wengert, em referência à lista de operações elementares que :citet:`Wengert.1964` introduziu para o modo direto; percorrer a lista ao contrário produz o modo reverso, introduzido por :citet:`Linnainmaa.1970`.

<!--en:a626b35d-->
![Modos direto e reverso em uma cadeia $x\to a\to b\to\ell$. Ambos avaliam a cadeia da esquerda para a direita (cinza). O modo direto (acima) carrega as tangentes $\dot v$ junto com os valores, uma direção de entrada por varredura. O modo reverso (abaixo) executa primeiro a cadeia e depois traz os adjuntos $\bar v$, as derivadas totais de $\ell$ em relação a $v$, de volta a partir da semente $\bar\ell=1$, uma direção de saída por varredura, o que para uma perda escalar corresponde a todo o gradiente.](../img/mdl-cal-fwd-vs-rev.svg)

<!--en:6767a7ab-->
Podemos construir um motor funcional em modo reverso em cerca de quarenta linhas de Python. Cada nó na fita armazena seu valor direto, seus nós pais e uma pequena closure reversa. Dado o próprio adjunto $g$ do nó, essa closure soma a contribuição do nó ao adjunto de cada pai: para $c=a+b$, soma $g$ a ambos os pais, enquanto para $c=ab$ soma $b\,g$ a $\bar a$ e $a\,g$ a $\bar b$. A função `backprop` ordena topologicamente o grafo de modo que cada nó apareça depois de seus pais, semeia o adjunto de saída com $1$ e invoca as closures em ordem reversa. Assim como `Dual`, a classe mantém um contador `ops` somando os passos diretos e reversos.

<!--en:02af19cd-->
Embora `Var` implemente apenas `+` e `*`, isso já basta para nosso terceiro exemplo corrente, $y=(uv+u)^2$. Antes de rodar o código, vamos rastrear toda a varredura reversa à mão em $u=2$, $v=-3$. A passagem direta grava três operações elementares: $t=uv=-6$, depois $r=t+u=-4$ e finalmente $y=r\cdot r=16$. A varredura reversa visita os nós em uma ordem topológica reversa como $y,r,t,u,v$, garantindo que cada nó só seja processado após todos os nós que dependem dele (`backprop` acaba visitando $v$ antes de $u$, o que é igualmente válido). Cada adjunto é a soma das contribuições que chegam por suas arestas de saída, onde cada contribuição multiplica o adjunto do consumidor pela derivada local:

<!--en:c7df6e3e-->
| nó | arestas de saída e suas contribuições | adjunto |

<!--en:c12abaa9-->
| $y$ | nenhuma: a semente | $\bar y=1$ |

<!--en:bc60dad5-->
| $r$ | ambos os argumentos de $y=r\cdot r$: $\bar y\,r+\bar y\,r$ | $\bar r=-8$ |

<!--en:5029bc4a-->
| $u$ | $r=t+u$ e $t=uv$: $\bar r\cdot1+\bar t\cdot v$ | $\bar u=-8+24=16$ |

<!--en:965a9a41-->
A diferenciação direta de $y=(uv+u)^2$ confirma ambas as respostas: $\partial y/\partial u=2(uv+u)(v+1)=2(-4)(-2)=16$ e $\partial y/\partial v=2(uv+u)\,u=2(-4)(2)=-16$. Observe quão crucial é a acumulação em dois pontos do grafo: $r$ alimenta ambos os argumentos do produto final, e $u$ alimenta tanto $t$ quanto $r$ (:numref:`fig_mdl-cal-tape-dag`). Sobrescrever em vez de somar deixaria $\bar r=-4$ e, mesmo com $\bar r$ corrigido, deixaria $\bar u$ igual a $-8$ ou $24$, dependendo de qual closure rodasse por último. Como um adjunto soma sobre todas as arestas de saída (a soma sobre caminhos da regra da cadeia), toda closure reversa deve acumular com `+=`.

<!--en:e64de405-->
![A fita de $y=(uv+u)^2$ em $u=2$, $v=-3$. Cada caixa mostra o valor direto de seu nó; o rótulo laranja mostra seu adjunto, a derivada de $y$ em relação àquele nó. O grafo é um losango, não uma cadeia: $u$ alimenta tanto $t=uv$ quanto $r=t+u$, e $r$ alimenta ambos os argumentos de $y=r\cdot r$, de modo que os adjuntos de $r$ e de $u$ são somas de duas contribuições.](../img/mdl-cal-tape-dag.svg)

<!--en:ab1c3beb-->
Gravar a mesma expressão com `Var` e executar uma única varredura reversa fornece:

<!--en:20528c20-->
Esses valores coincidem com $\bar u$ e $\bar v$ do nosso rastreamento manual. Um framework de produção em aprendizado profundo executa exatamente o mesmo algoritmo na escala de tensores e produz as mesmas duas derivadas:

<!--en:78224e75-->
Um framework de produção difere do nosso motor didático `Var` em três aspectos práticos, nenhum dos quais altera o algoritmo subjacente. Primeiro, seus nós guardam tensores inteiros em vez de escalares, de modo que cada closure reversa implementa o VJP de toda uma operação tensorial, como $\bar{\mathbf X}=\bar{\mathbf Y}\mathbf W^\top$ e $\bar{\mathbf W}=\mathbf X^\top\bar{\mathbf Y}$ (:numref:`subsec_mdl-layer-vjp`) para multiplicação de matrizes. Segundo, sua biblioteca de operações elementares é muito maior, cada uma acompanhada de uma regra de VJP otimizada à mão. Terceiro, os frameworks constroem o grafo computacional de duas maneiras. Uma *fita ansiosa* (eager tape) grava operações dinamicamente conforme o programa executa, exatamente como `Var`. Um *rastreador* (tracer), em contrapartida, executa o programa uma vez sobre entradas simbólicas abstratas para capturar sua sequência de operações, monta a regra linearizada de modo direto para cada passo e então transpõe e inverte a sequência. Ambos os caminhos produzem exatamente a mesma varredura reversa. Aplicada a uma rede neural, essa varredura em modo reverso é o que o aprendizado profundo chama de *retropropagação* :cite:`Rumelhart.Hinton.Williams.ea.1988`.

<!--en:7e8a283f-->
O PyTorch grava em modo ansioso: cada operação em um tensor com `requires_grad=True` acrescenta um nó ao grafo, e `backward()` percorre esses nós em ordem reversa.

<!--en:a7dafd20-->
O MXNet grava em modo ansioso dentro de `autograd.record()`, e `backward()` percorre o grafo gravado em ordem reversa.

<!--en:f1393209-->
O TensorFlow grava em modo ansioso dentro de um contexto `GradientTape`, e `tape.gradient` percorre a fita em ordem reversa.

<!--en:96ec8a30-->
O JAX utiliza rastreamento: `jax.grad` rastreia a função e retorna uma nova função Python que executa a varredura reversa transposta.

<!--en:3e2fc1b5-->
Os frameworks também herdam a hipótese da proposição dos números duais: cada operação elementar deve ser diferenciável no argumento que recebe. O mascaramento é onde essa hipótese falha com mais frequência na prática. Suponha que somemos $\log x_i$ sobre os elementos válidos de um vetor com preenchimento, e que um `where` zere as posições de preenchimento. Um `where` escolhe entre dois valores que já foram ambos calculados, de modo que $\log$ ainda é avaliado sobre o preenchimento, aqui $x_2=0$. A passagem direta sai ilesa: o $-\infty$ é descartado e a perda vale $\log 2\approx0.6931$. Na varredura reversa, contudo, `where` envia o adjunto $0$ para o ramo descartado, e o VJP de $\log$ o multiplica pela derivada local $1/0=\infty$. Na aritmética de ponto flutuante, $0\cdot\infty$ não vale $0$, mas sim NaN.

<!--en:8de4e867-->
A primeira linha informa o gradiente $(0.5, \textrm{NaN})$, embora a perda não dependa em nada do elemento preenchido e a derivada verdadeira ali seja $0$. Um único NaN não é um defeito isolado: todo parâmetro a montante de $x_2$ o recebe. A segunda linha mostra a solução padrão, o *duplo where*. Um `where` interno substitui os elementos mascarados por um valor inofensivo, aqui $1$, antes que a operação elementar os enxergue, de modo que nenhuma derivada local infinita jamais é formada e o gradiente resulta em $(0.5, 0)$. Limitar o argumento para longe da borda do domínio cumpre o mesmo papel. A mesma armadilha espreita $\sqrt{x}$ em $0$ e, com ela, uma norma calculada como $\sqrt{\sum_i x_i^2}$ em $\mathbf x=\mathbf 0$.

<!--en:ed05ecae-->
### Gradientes em Relação aos Parâmetros

<!--en:97c95277-->
Até aqui, o produto de jacobianas :eqref:`eq_mdl-ad-jacobian-product` acompanhou derivadas em relação à entrada da rede, ao passo que o treinamento precisa das derivadas em relação aos seus pesos. Felizmente, os gradientes dos pesos saem da mesmíssima varredura reversa pela regra de VJP da camada (:numref:`subsec_mdl-layer-vjp`). Para uma camada linear $\mathbf h_k=\mathbf W_k\mathbf h_{k-1}$ com matriz de pesos $\mathbf W_k$ de forma $d_k\times d_{k-1}$, essa regra escreve-se

<!--en:c4e74c98-->
o produto externo entre o adjunto que chega de cima e a ativação armazenada vinda de baixo. Intuitivamente, um peso importa na proporção tanto da intensidade com que sua saída afeta a perda quanto da magnitude de sua ativação de entrada. O que interessa para nossa análise de custo é quanta aritmética essa regra exige.

<!--en:a6a36849-->
Formar o produto externo $\bar{\mathbf h}_k\,\mathbf h_{k-1}^\top$ consome $d_kd_{k-1}$ multiplicações, a mesma contagem do produto matriz–vetor direto $\mathbf W_k\mathbf h_{k-1}$. Passar o adjunto para a camada anterior, $\bar{\mathbf h}_{k-1}^\top=\bar{\mathbf h}_k^\top\mathbf W_k$, consome outras $d_kd_{k-1}$ multiplicações. Medida em multiplicações, a varredura reversa custa portanto cerca do dobro de uma passagem direta, de modo que uma passagem direta mais uma varredura reversa custam cerca de três passagens diretas, coincidindo com os 30 ms mencionados na abertura. O modo direto, em contrapartida, teria de tratar cada peso individual como sua própria direção de entrada, exigindo $d_kd_{k-1}$ passagens apenas para uma única camada. É por isso que nenhum framework treina redes neurais em modo direto.

<!--en:5f7e7738-->
### Custo dos Dois Modos

<!--en:8998dd7d-->
Como nós mesmos construímos ambos os motores, podemos medir diretamente suas contagens de operações em vez de depender de argumentos assintóticos. Tome $f(\mathbf x)=(\sum_j x_j^2)^2$ em $n=200$ entradas $x_j=0.01\,j$ para $j=1,\ldots,200$. Escolhemos um polinômio construído exclusivamente com $+$ e $\times$ para que `Var` possa gravá-lo sem adicionar closures para `exp` e `log` (que apenas espelhariam os métodos de `Dual`). Seu gradiente é $\nabla f=4\bigl(\sum_jx_j^2\bigr)\mathbf x$, e uma avaliação simples executa $2n+1=401$ operações elementares: $n$ quadrados, $n$ adições e um quadrado final. O modo direto precisará claramente de $200$ passagens de $401$ operações cada. Antes de ler a saída abaixo, faça uma pausa e tente adivinhar quantas operações o modo reverso levará.

<!--en:7964c23b-->
O modo direto executou $80{,}200=n(2n+1)$ operações, ao passo que o modo reverso executou apenas $802=2(2n+1)$: $401$ gravadas durante a passagem direta e $401$ closures reversas durante a varredura. A razão é $100=n/2$, e os dois gradientes concordam em todos os dígitos impressos. Para esses motores, o número de passagens difere por um fator de $n$ e a contagem de operações por $n/2$; em $n=10^8$, isso recupera o fator da abertura a menos da mesma pequena constante.

<!--en:8e277217-->
À primeira vista, o fator medido igual a dois pode parecer contradizer o fator três citado anteriormente. Não há contradição: `Var.ops` conta cada closure reversa como uma única operação, embora a closure da multiplicação realize duas multiplicações próprias. Contar diretamente as multiplicações escalares fornece $402$ na varredura reversa contra $201$ na passagem direta, de modo que calcular valor e gradiente juntos custa três vezes o cálculo isolado do valor, exatamente como na camada linear. Incluir as somas que acumulam adjuntos eleva a varredura reversa para $1204$ operações e o fator total para quatro, ainda confortavelmente dentro da cota de Baur–Strassen.

<!--en:2a0a7821-->
O modo reverso troca memória por essa velocidade. A fita precisa reter todos os $401$ valores intermediários gravados até que a varredura reversa os consuma, ao passo que o modo direto, tal como o programa original, mantém apenas os valores atuais ao lado de suas tangentes.

<!--en:bddf54f6-->
### Checkpointing de Gradiente

<!--en:d69166c9-->
Uma computação com $T$ passos gravados mantém $T$ valores intermediários vivos na memória até que a varredura reversa os alcance. Em uma rede neural profunda, esses valores são as ativações de cada camada para cada exemplo do lote, e a memória de ativações, mais do que a aritmética, é frequentemente o que limita o tamanho do lote ou a profundidade.

<!--en:0ef3f644-->
O remédio mais simples divide a fita em segmentos de $s$ passos. Durante a passagem direta, salvamos apenas um valor a cada $s$ passos, os $T/s$ *checkpoints*, descartando tudo o que fica entre eles. Quando a varredura reversa chega a um segmento, ela recalcula os $s$ passos daquele segmento a partir de seu checkpoint salvo em uma fita temporária, varre essa fita curta de trás para frente e a libera imediatamente. Em qualquer instante, a memória guarda apenas os $T/s$ checkpoints mais um único segmento ativo de comprimento $s$. Escolher $s$ para equilibrar esses dois termos minimiza o pico de memória:

<!--en:00293899-->
O mínimo decorre tanto de igualar $M'(s)=1-T/s^2=0$ quanto diretamente da desigualdade MA–MG $T/s+s\ge2\sqrt T$. O pico de memória cresce agora apenas com a raiz quadrada do comprimento da computação, em vez de crescer linearmente. Como cada passo é recalculado uma única vez, o custo computacional extra resume-se a apenas uma passagem direta adicional. Para $T=400$, comprimentos de segmento $s=1,5,10,20,100,400$ resultam em picos de memória $M=401,85,50,40,104,401$, com mínimo em $s=20=\sqrt{400}$. Em $T=10^4$, segmentos de comprimento $s=100$ armazenam apenas $200$ valores em vez de $10{,}000$ :cite:`Chen.Xu.Zhang.ea.2016`. A :numref:`fig_mdl-cal-checkpointing` ilustra esse cronograma.

<!--en:52736240-->
![Checkpointing de gradiente em uma fita de $T$ passos. O modo reverso simples (acima) retém todos os $T$ valores até que a varredura reversa os utilize. O checkpointing (abaixo) guarda um valor a cada $s$ passos; quando a varredura reversa alcança um segmento, ele é recalculado a partir de seu checkpoint e então varrido. A memória é $T/s+s$, que vale $2\sqrt T$ em $s=\sqrt T$, ao custo de uma passagem direta extra.](../img/mdl-cal-checkpointing.svg)

<!--en:e8451f9d-->
De modo fundamental, o checkpointing altera o tempo e a memória sem mudar em nada o gradiente, desde que o recálculo seja determinístico: os valores intermediários recalculados são então idênticos, de modo que as derivadas resultantes coincidem bit a bit com o modo reverso simples. Os frameworks de aprendizado profundo expõem essa contrapartida no nível de blocos da rede, armazenando apenas a entrada de um bloco marcado e reexecutando o bloco durante a retropropagação. Nesse contexto, a ressalva exige atenção. Um bloco reexecutado sorteia uma nova máscara de dropout a menos que o estado do gerador de números aleatórios seja restaurado, a normalização em lote atualiza suas estatísticas móveis uma segunda vez e kernels não determinísticos na GPU não precisam reproduzir exatamente os bits da primeira execução. Aplicar a mesma ideia recursivamente dentro de cada segmento reduz a memória até $O(\log T)$ ao custo de recálculo $O(T\log T)$.

<!--en:86307fa2-->
## Compondo Produtos com a Jacobiana

<!--en:c3a4f568-->
A diferenciação automática oferece ambos os operadores lineares que nossos motores didáticos acabaram de construir: o JVP em modo direto $\mathbf J\mathbf v$ e o VJP em modo reverso $\mathbf u^\top\mathbf J$. Uma vez que ambos estão disponíveis como blocos componíveis, podemos calcular curvatura direcional, diferenciar através de solucionadores numéricos ou montar jacobianas completas quando necessário.

<!--en:2b19da33-->
O autograd do MXNet oferece apenas o VJP em modo reverso, de modo que o código MXNet abaixo contorna a ausência do JVP.

<!--en:4ecc4658-->
### Produtos Jacobiana–Vetor e Vetor–Jacobiana

<!--en:df07a826-->
Na :numref:`subsec_autograd_fwd_rev`, conhecemos as APIs dos frameworks para ambos os produtos. Vamos avaliá-los na aplicação plana em $(0.5,0.5)$ com $\mathbf v=\mathbf u=(1,2)$. Usando a jacobiana que calculamos anteriormente com `Dual`, esperamos $\mathbf J\mathbf v=(1+2\cdot0.8776,\ 0.5+2)=(2.7552,\ 2.5)$ e $\mathbf u^\top\mathbf J=(1+2\cdot0.5,\ 0.8776+2)=(2,\ 2.8776)$, e as chamadas do framework reproduzem diretamente esses valores.

<!--en:8ee9d5d7-->
O autograd do MXNet oferece suporte apenas ao modo reverso. Esta aba constrói $\mathbf J$ a partir de dois VJPs, um por linha, e em seguida a multiplica por $\mathbf v$; em uma aplicação $2\times2$, isso não custa mais do que dois JVPs.

<!--en:a3e400f4-->
Tanto um JVP quanto um VJP custam uma única varredura e propagam apenas um vetor de informação de derivadas, embora o VJP também precise manter os valores intermediários diretos em sua fita. Montar uma jacobiana densa $m\times n$ exige $\min(m,n)$ varreduras no modo mais econômico mais o armazenamento de $mn$ números. Materializar a matriz completa é a escolha certa quando $n$ é pequeno, como neste exemplo $2\times2$, ou quando um algoritmo precisa de seu determinante, como nos fluxos normalizadores que transformam densidades de probabilidade por $|\det\mathbf J|$.

<!--en:ef532a0e-->
### Produtos Hessiana–Vetor

<!--en:a7fa6dbb-->
Para um modelo com $n=10^6$ parâmetros, a hessiana possui $10^{12}$ elementos, o que ocuparia 4 TB em float32. No entanto, métodos de otimização de segunda ordem raramente precisam da matriz em si. O método de Newton utiliza a hessiana apenas para resolver $\mathbf H\mathbf d=-\nabla\ell$ em busca do passo de atualização $\mathbf d$, e o método Newton–CG (ou Newton truncado) resolve esse sistema linear por gradientes conjugados, um solucionador iterativo que acessa $\mathbf H$ unicamente por meio de produtos matriz–vetor $\mathbf H\mathbf v$ :cite:`Nocedal.Wright.2006,Martens.2010`. Conseguimos calcular $\mathbf H\mathbf v$ sem jamais formar $\mathbf H$?

<!--en:63508c37-->
Conseguimos, compondo o modo reverso e o modo direto. Como a hessiana é a jacobiana da aplicação gradiente $\nabla\ell$, o produto $\mathbf H\mathbf v$ é simplesmente um JVP do gradiente, medindo a taxa de variação do gradiente ao longo de $\mathbf v$:

<!--en:f447f6eb-->
Uma varredura reversa avalia $\nabla\ell$, e uma passagem em modo direto através desse cálculo do gradiente, semeada com a tangente $\mathbf v$, o diferencia ao longo de $\mathbf v$. Essa composição chama-se *modo direto sobre modo reverso* (forward over reverse) :cite:`Pearlmutter.1994`. Independentemente da dimensão $n$, seu custo é apenas um pequeno múltiplo constante do cálculo de um único gradiente.

<!--en:0e4d455a-->
A função log-soma-exp nos dá um teste limpo com resposta em forma fechada. Seu gradiente é o softmax $\mathbf p$, logo sua hessiana é a jacobiana do softmax (:numref:`sec_mdl-matrix-calculus`, equivalentemente a matriz de covariância de um vetor one-hot $\mathbf e_J$ com $J$ sorteado de $\mathbf p$). Portanto,

<!--en:874d19b5-->
em que $\odot$ denota multiplicação elemento a elemento. Avaliar o lado direito exige apenas $3n$ multiplicações e nunca constrói uma matriz $n\times n$. Em $\mathbf x=(1,-0.5,2)$ e $\mathbf v=(1,0.5,-1)$, temos $\mathbf p=(0.2537,0.0566,0.6897)$ e $\mathbf p^\top\mathbf v=-0.4077$, o que resulta em

<!--en:90ad5fe4-->
Observe que este é um teste genuíno, ao contrário de testar em uma quadrática $\tfrac12\mathbf x^\top\mathbf A\mathbf x$. Para uma quadrática, o gradiente em $\mathbf v$ coincide acidentalmente com $\mathbf H\mathbf v$, de modo que uma implementação defeituosa ainda poderia passar; para log-soma-exp, $\mathbf H$ varia com $\mathbf x$, e o gradiente em $\mathbf v$, dado por $\operatorname{softmax}(\mathbf v)=(0.574,0.348,0.078)$, passa longe de $\mathbf H\mathbf v$.

<!--en:b9dd75ad-->
Com ambos os modos disponíveis, o modo direto sobre reverso ocupa uma única linha de código.

<!--en:0b19e3fd-->
O MXNet não dispõe de modo direto, e seu autograd de segunda ordem não cobre `exp`. Por isso, esta aba avalia a :eqref:`eq_mdl-hvp` diretamente como uma diferença central do gradiente em modo reverso com passo $h=10^{-4}$ em float64, coincidindo com a fórmula analítica em cerca de oito dígitos.

<!--en:86cf1417-->
Os produtos calculados coincidem com a :eqref:`eq_mdl-ad-lse-hessian` em toda a precisão impressa, sem jamais formar a matriz hessiana $3\times3$. No Exercício :exref:`ex_mdl-matrix-calculus-autodiff-hessian-vector-product`, você construirá esse mesmo produto diretamente a partir de nossas classes `Dual` e `Var` e comparará o modo direto sobre reverso com o modo reverso sobre reverso.

<!--en:7c3fde0d-->
### Diferenciação Implícita

<!--en:4c2a45a6-->
Nem toda grandeza de interesse provém de uma fórmula explícita. Muitas são definidas implicitamente como solução de uma equação e calculadas por um solucionador iterativo: o ponto fixo de uma recorrência, o equilíbrio de um sistema físico ou o minimizador de um problema interno de otimização. Gravar vinte iterações de Newton em uma fita e retropropagar através de todas elas funciona, mas armazena todos os iterados intermediários e diferencia a trajetória específica que o solucionador acabou percorrendo. Podemos obter a derivada apenas a partir da equação definidora?

<!--en:0e8cd33d-->
Comece pelo caso mais simples possível: uma única equação em uma incógnita, $g(x,\theta)=x^2-\theta=0$, cuja solução é $x^\star=\sqrt\theta$. Em vez de diferenciar a forma fechada, diferencie diretamente em relação a $\theta$ a identidade $x^\star(\theta)^2-\theta\equiv0$. Isso produz $2x^\star\,dx^\star/d\theta-1=0$, e isolar a derivada resulta em

<!--en:ebcdcd34-->
que é de fato a derivada de $\sqrt\theta$ (igual a $0.25$ em $\theta=4$). De modo crucial, jamais utilizamos uma fórmula explícita para $x^\star$, apenas a equação $g(x,\theta)=0$ e o próprio valor da solução.

<!--en:efbb7563-->
O resultado geral é o *teorema da função implícita* :cite:`Rudin.1976`, que enunciamos sem demonstração. Seja $\mathbf g(\mathbf x,\boldsymbol\theta)$ uma aplicação de $\mathbb R^d\times\mathbb R^p$ em $\mathbb R^d$, suponha que $\mathbf g$ seja continuamente diferenciável perto de uma solução $(\mathbf x^\star,\boldsymbol\theta)$ de $\mathbf g=\mathbf 0$ e suponha que a jacobiana $\partial\mathbf g/\partial\mathbf x$ seja invertível nesse ponto. Então, em uma vizinhança de $\boldsymbol\theta$, a solução é uma função diferenciável $\mathbf x^\star(\boldsymbol\theta)$. Aplicar a regra da cadeia à identidade $\mathbf g(\mathbf x^\star(\boldsymbol\theta),\boldsymbol\theta)\equiv\mathbf 0$ fornece $\frac{\partial\mathbf g}{\partial\mathbf x}\frac{\partial\mathbf x^\star}{\partial\boldsymbol\theta}
+\frac{\partial\mathbf g}{\partial\boldsymbol\theta}=\mathbf 0$ e, portanto,

<!--en:87c3eecb-->
Ambas as jacobianas à direita são avaliadas unicamente na solução $(\mathbf x^\star,\boldsymbol\theta)$. Calcular a matriz completa de derivadas custa uma resolução de sistema linear com $\partial\mathbf g/\partial\mathbf x$ por parâmetro, independentemente de quantas iterações o solucionador tenha levado. Melhor ainda, na forma de VJP basta uma única resolução linear para todos os parâmetros combinados: $\mathbf u^\top\partial\mathbf x^\star/\partial\boldsymbol\theta
=-\mathbf a^\top\partial\mathbf g/\partial\boldsymbol\theta$, em que o vetor adjunto $\mathbf a$ resolve $(\partial\mathbf g/\partial\mathbf x)^\top\mathbf a=\mathbf u$.

<!--en:5d2f2aea-->
Esse mesmo princípio impulsiona diversas técnicas importantes em aprendizado de máquina: o método adjunto para diferenciar através de solucionadores de EDOs (:numref:`sec_mdl-adjoint-method`), os modelos profundos de equilíbrio :cite:`Bai.Kolter.Koltun.2019`, que definem uma camada inteira como um ponto fixo $\mathbf z^\star=\mathbf f(\mathbf z^\star,\boldsymbol\theta)$ e a treinam via :eqref:`eq_mdl-implicit-grad`, e o ajuste de hiperparâmetros baseado em gradiente através de uma minimização interna.

<!--en:7e035981-->
Vamos testar a :eqref:`eq_mdl-implicit-grad` em um sistema não linear $2\times2$, dado por $g_1=x_1^2+\theta x_2-2=0$ e $g_2=x_1x_2+\theta-1=0$, resolvido com vinte passos de Newton, e conferir o gradiente implícito contra uma diferença central da saída do solucionador.

<!--en:c1d8902e-->
Os dois vetores concordam até toda a precisão da diferença finita, e nenhuma das vinte iterações de Newton jamais apareceu na fórmula implícita. Como a derivada depende apenas de $\mathbf g$ e da solução $\mathbf x^\star$, qualquer solucionador que convirja para a mesma raiz produz o mesmo gradiente.

<!--en:1ec136f4-->
Como qualquer teorema, o teorema da função implícita possui duas fronteiras claras, ambas fáceis de observar na prática. Primeiro, $\partial\mathbf g/\partial\mathbf x$ precisa ser invertível na solução. Em nosso exemplo escalar $x^2=\theta$, para $\theta=0$ temos $\partial g/\partial x=2x^\star=0$, de modo que a fórmula divide por zero, refletindo a tangente vertical de $\sqrt\theta$ na origem. Segundo, a fórmula supõe que o solucionador tenha de fato convergido. Para ver o que dá errado quando ele ainda não convergiu, vamos executar o método de Newton em $x^2=4$ partindo de $x=1$ e parar cedo após $k=1,2,3$ passos, comparando a fórmula implícita $1/(2\tilde x_k)$ avaliada no iterado não convergido $\tilde x_k$ com a derivada do próprio solucionador desenrolado por $k$ passos (estimada por diferença central em $\theta$).

<!--en:15e7b68c-->
Após um, dois e três passos, o método de Newton atinge $2.5$, $2.05$ e $2.00061$. Contra a derivada verdadeira $0.25$, a fórmula implícita retorna $0.2000$, $0.2439$ e $0.2499$, enquanto a derivada desenrolada produz $0.5000$, $0.2900$ e $0.2509$. Ambas são imprecisas antes da convergência: a fórmula implícita herda o erro residual do solucionador, e a derivada desenrolada, que diferencia a trajetória truncada de iterações, fica ainda mais distante neste caso. A solução é direta: deixe o solucionador convergir primeiro.

<!--en:88dbf7c8-->
Resta em aberto um problema fundamental. A diferenciação automática calcula o produto $\mathbf J_K\cdots\mathbf J_1$ com precisão até o arredondamento de ponto flutuante, mas não pode alterar o valor desse produto. Ao longo de muitas camadas, um longo produto de jacobianas ainda pode encolher ou explodir geometricamente (:numref:`sec_mdl-matrix-calculus`), e um gradiente exato de $10^{-20}$ não é mais útil para o treinamento do que zero. Controlar o desaparecimento e a explosão de gradientes exige escolhas cuidadosas de inicialização e arquitetura, tema que abordamos a partir da :numref:`sec_numerical_stability`.

<!--en:30ac03ff-->
## Resumo

<!--en:9533ec94-->
A derivada de um programa é o produto das jacobianas de seus passos elementares, e a diferenciação automática avalia esse produto contra um vetor semente de modo que cada etapa seja um produto matriz–vetor em vez de um produto matriz–matriz. O modo direto executa o programa sobre números duais para calcular um produto jacobiana–vetor (uma direção de entrada) por passagem; o modo reverso grava uma fita durante a passagem direta e a percorre de trás para frente para calcular um produto vetor–jacobiana (uma direção de saída) por passagem. A forma da jacobiana determina qual modo é mais econômico. Como uma perda escalar tem uma única saída, uma varredura reversa fornece todos os gradientes dos parâmetros por aproximadamente três vezes o custo de avaliar a perda. Em $(\sum_j x_j^2)^2$ com $n=200$ entradas, o modo reverso consumiu $802$ operações contra $80{,}200$ do modo direto. A memória da fita cresce linearmente com o comprimento da computação $T$, e o checkpointing de gradiente reduz o pico de memória para $2\sqrt T$ ao custo de uma passagem direta extra. Por fim, compor o modo direto sobre o modo reverso calcula produtos hessiana–vetor por um pequeno múltiplo constante de uma avaliação de gradiente, e o teorema da função implícita diferencia a saída de um solucionador com uma única resolução linear na solução convergida.

<!--en:2294243a-->
## Exercícios

<!--en:a52fb2b6-->
1. [code] **Passos duais e complexos.** Tome $\mathbf f(x,y)=(x+\sin y,\ y+x^2/2)$ em $\mathbf x_0=(0.5,0.5)$ e a segunda coluna $\mathbf J\mathbf e_2=(\cos0.5,\ 1)$ de sua jacobiana. A diferença central $(\mathbf f(\mathbf x_0+t\mathbf e_2)-\mathbf f(\mathbf x_0-t\mathbf e_2))/(2t)$ apresenta um erro de ordem $t^2$ devido ao truncamento somado a um erro de ordem $u/t$ devido ao arredondamento, em que $u\approx10^{-16}$ é a unidade de arredondamento de float64.
    1. Preveja o melhor passo e o menor erro e, em seguida, verifique a previsão para $t=10^{-1},10^{-2},\ldots,10^{-12}$ (você deverá encontrar cerca de $2\times10^{-11}$ perto de $t=10^{-5}$). Compare com uma passagem de `Dual` semeada com $\mathbf e_2$. Por que nenhum tamanho de passo entra no cálculo dual?
    1. Repita o item (a) para a primeira coluna $\mathbf J\mathbf e_1$ e explique por que a diferença central é exata ali para todo $t$, a menos de arredondamento. (Dica: $\mathbf f$ é um polinômio de grau dois em $x$.)
    1. Substituir $\varepsilon$ pela unidade imaginária $i$ fornece a estimativa por passo complexo $\operatorname{Im}\mathbf f(\mathbf x_0+it\mathbf e_2)/t$ :cite:`Squire.Trapp.1998`, válida para uma função $\mathbf f$ que se estenda analiticamente a argumentos complexos, como ocorre aqui. Expanda $\mathbf f(\mathbf x_0+it\mathbf e_2)$ até a terceira ordem em $t$ e mostre que o erro da estimativa é $O(t^2)$. Por que essa estimativa não subtrai números quase iguais?
    1. Avalie a estimativa por passo complexo com a aritmética complexa do NumPy para $t=10^{-1},10^{-2},\ldots,10^{-20}$ e compare seus erros com os do item (a). Qual diferença entre $\varepsilon^2=0$ e $i^2=-1$ causa o erro $O(t^2)$ do passo complexo?

<!--en:170a9bf5-->
1. [code] **Gradiente em relação a hiperparâmetros.** A regressão ridge com uma penalidade $\lambda_j>0$ por característica ajusta

   $$\mathbf w^\star(\boldsymbol\lambda)=\operatorname*{argmin}_{\mathbf w}\ \|\mathbf X\mathbf w-\mathbf y\|^2+\sum_{j=1}^d\lambda_jw_j^2$$

   nos dados de treinamento $(\mathbf X,\mathbf y)$, e sua perda de validação nos dados $(\mathbf X_{\text{v}},\mathbf y_{\text{v}})$ é $V(\boldsymbol\lambda)=\|\mathbf X_{\text{v}}\mathbf w^\star(\boldsymbol\lambda)-\mathbf y_{\text{v}}\|^2$.
    1. Mostre que $\mathbf w^\star$ resolve $\mathbf g(\mathbf w,\boldsymbol\lambda)=(\mathbf X^\top\mathbf X+\operatorname{diag}(\boldsymbol\lambda))\,\mathbf w-\mathbf X^\top\mathbf y=\mathbf 0$ e use a :eqref:`eq_mdl-implicit-grad` para deduzir $\partial\mathbf w^\star/\partial\boldsymbol\lambda$.
    1. Mostre que $\nabla_{\boldsymbol\lambda}V=-\mathbf a\odot\mathbf w^\star$, em que $\mathbf a$ resolve um único sistema linear com a matriz $\mathbf X^\top\mathbf X+\operatorname{diag}(\boldsymbol\lambda)$, e explicite seu lado direito. De quantas resoluções lineares a rota direta via $\partial\mathbf w^\star/\partial\boldsymbol\lambda$ precisa para $d$ penalidades, e de quantas precisa essa rota adjunta?
    1. Implemente $V$ e o gradiente adjunto em NumPy para dados aleatórios com $50$ exemplos de treinamento, $50$ exemplos de validação e $d=10$ características. Confira o gradiente contra diferenças centrais de $V$.

    *Adaptado de Alan Edelman e Steven G. Johnson,
    [Matrix Calculus for Machine Learning and Beyond, problem set 2](https://ocw.mit.edu/courses/18-s096-matrix-calculus-for-machine-learning-and-beyond-january-iap-2023/mit18_s096iap23_pset2.pdf),
    MIT 18.S096, IAP 2023, Problem 1.*

<!--en:00f5d7af-->
1. [code] **Produto hessiana–vetor.** ● A função $f(\mathbf x)=\bigl(\sum_j x_j^2\bigr)^2$ da :numref:`subsec_mdl-cost-asymmetry`, avaliada nas entradas `xs0` com $n=200$, é construída apenas com adição e multiplicação, de modo que tanto `Dual` quanto `Var` podem avaliá-la.
    1. Deduza $\nabla f$ e a hessiana $\mathbf H$ de $f$, e escreva $\mathbf H\mathbf v$ em uma forma que nunca construa $\mathbf H$.
    1. Sorteie uma direção aleatória $\mathbf v$, encapsule cada entrada $x_j$ como `Var(Dual(x_j, v_j))` e execute `backprop`. Mostre que as partes de valor dos adjuntos resultantes formam $\nabla f$ e que suas partes em $\varepsilon$ formam $\mathbf H\mathbf v$, comparando ambos com o item (a) e com o produto hessiana–vetor da :numref:`subsec_mdl-hvp` aplicado à mesma $f$. Quais operações das closures reversas rodam em aritmética dual, e por que isso torna o cálculo direto sobre reverso no sentido da :eqref:`eq_mdl-hvp`?
    1. Em vez disso, aninhe a fita nela mesma. Encapsule cada entrada como `Var(Var(x_j))` e execute `backprop`; os adjuntos são agora objetos `Var`. Forme $\sum_j(\nabla f)_jv_j$ a partir deles e execute `backprop` sobre essa soma para obter $\mathbf H\mathbf v$ por modo reverso sobre reverso. Conte os objetos `Var` criados por cada método, por exemplo com um contador em `Var.__init__`, e compare ambas as contagens com a de um único gradiente simples. Qual método grava a passagem reversa, e quanto isso custa em memória?
   :exlabel:`ex_mdl-matrix-calculus-autodiff-hessian-vector-product`

<!--en:f3e2a5f3-->
1. [code] **Checkpointing na fita.** ● Seja $x_k=x_{k-1}-0.01\,x_{k-1}^2$ para $k=1,\ldots,T$ com $T=400$ e $x_0=1$, e diferencie $x_T$ em relação a $x_0$. `Var` não possui subtração, portanto grave cada passo como `x + (-0.01) * x * x`.
    1. Grave a cadeia na fita com `backprop` simples e conte os nós mantidos na fita quando a varredura reversa começa.
    1. `backprop` semeia o adjunto de saída com $1$. Generalize-a para aceitar qualquer semente. Mostre que gravar um segmento $x_i\mapsto x_j$ a partir de uma nova folha para $x_i$ e executar `backprop` generalizada a partir de $x_j$ com a semente $\partial x_T/\partial x_j$ retorna $\partial x_T/\partial x_i$ no adjunto da folha.
    1. Implemente o cronograma da :numref:`fig_mdl-cal-checkpointing` com segmentos de $s$ passos: uma passagem direta em ponto flutuante puro que armazena $x_0,x_s,x_{2s},\ldots$, seguida por uma passagem reversa que regrava um segmento por vez, do último ao primeiro, aplicando o item (b). Verifique que o resultado coincide com o gradiente do item (a).
    1. Para $s\in\{1,5,10,20,100,400\}$, informe o número de checkpoints armazenados, a maior fita em passos e o número de avaliações do passo $x\mapsto x-0.01x^2$, incluindo a primeira passagem direta. Confirme a memória $T/s+s$ da :eqref:`eq_mdl-ad-checkpoint-memory`, isto é, $401,85,50,40,104,401$, e seu minimizador $s=\sqrt T=20$. Repita a varredura para $T=100$ e $T=1600$ sobre os divisores $s\le800$ de $T$ (um único segmento de $1600$ passos excede o limite padrão de recursão do Python em `backprop`). Como o $s$ minimizador escala com $T$, e de quantas avaliações de passo o melhor cronograma precisa?

<!--en:6fe9c6e5-->
1. [extended] **Camada de equilíbrio.** ●● Uma camada profunda de equilíbrio :cite:`Bai.Kolter.Koltun.2019` produz como saída o ponto fixo

   $$\mathbf z^\star=\tanh(\mathbf W\mathbf z^\star+\mathbf c),$$

   em que $\mathbf c$ depende da entrada da camada. Seja a perda $\ell=\tfrac12\|\mathbf z^\star-\mathbf y\|^2$, e escreva $\mathbf D=\operatorname{diag}\bigl(1-(z^\star_1)^2,\ldots,1-(z^\star_d)^2\bigr)$ para a derivada de $\tanh$ no ponto fixo.
    1. Mostre que a aplicação $\mathbf z\mapsto\tanh(\mathbf W\mathbf z+\mathbf c)$ é uma contração quando $\|\mathbf W\|_2<1$, de modo que o ponto fixo existe e é único, e que $\mathbf I-\mathbf D\mathbf W$ é então invertível. Use a :eqref:`eq_mdl-implicit-grad` para deduzir $\nabla_{\mathbf W}\ell$, mostrando que ele é igual a $(\mathbf D\mathbf a)(\mathbf z^\star)^\top$ para o adjunto $\mathbf a$ que resolve $(\mathbf I-\mathbf D\mathbf W)^\top\mathbf a=\mathbf z^\star-\mathbf y$.
    1. Tome $d=20$, uma matriz normal padrão $\mathbf G\in\mathbb R^{d\times d}$, $\mathbf S=\mathbf G+\mathbf G^\top$ e $\mathbf W=\rho\,\mathbf S/\|\mathbf S\|_2$ para $\rho\in\{0.5,0.9,0.99\}$, e sorteie os elementos de $\mathbf c$ e $\mathbf y$ independentemente de $\mathcal N(0,0.1^2)$. Em NumPy, calcule $\mathbf z^\star$ por iteração de ponto fixo e o gradiente do item (a) com uma única resolução linear. Confira alguns de seus elementos contra diferenças centrais de $\ell$.
    1. A diferenciação desenrolada executa $K$ iterações a partir de $\mathbf z_0=\mathbf 0$ e retropropaga através de todas elas. Implemente essa varredura reversa à mão, um VJP por iteração. Trace em função de $K$ o erro do gradiente desenrolado em relação ao gradiente do item (b), junto com o erro direto $\|\mathbf z_K-\mathbf z^\star\|$. Compare a taxa de decaimento de ambos os erros com o raio espectral de $\mathbf D\mathbf W$. Como a razão entre os dois erros se comporta à medida que $K$ cresce, e por quê? Como a memória de cada gradiente escala com $K$?
    1. Substitua a resolução linear por $m$ passos da iteração $\mathbf a\leftarrow(\mathbf z^\star-\mathbf y)+(\mathbf D\mathbf W)^\top\mathbf a$ a partir de $\mathbf a=\mathbf 0$, uma série de Neumann truncada que :citet:`Geng.Zhang.Bai.ea.2021` utilizam como *gradiente fantasma*. Mostre que esse adjunto truncado fornece o mesmo gradiente que a retropropagação através de $m$ iterações iniciadas em $\mathbf z^\star$. Trace o cosseno entre o gradiente truncado e o gradiente exato em função de $m$ para cada $\rho$. O gradiente para $m=1$ dispensa resolução linear e corresponde à retropropagação livre de jacobiana de :citet:`Fung.Heaton.Li.ea.2022`. Ele ainda é uma direção de descida para $\ell$?

<!--en:0fb82e53-->
1. [code] **Segundas derivadas em uma única passagem direta.** Adjunte $\varepsilon$ com $\varepsilon^3=0$ (mas $\varepsilon^2\neq0$) e escreva $a+b\varepsilon+c\varepsilon^2$ como uma tripla $(a,b,c)$.
    1. Deduza o produto $(a,b,c)(a',b',c')=(aa',\ ab'+ba',\ ac'+bb'+ca')$ e mostre que, para uma função analítica $\varphi$, vale $\varphi(a+b\varepsilon+c\varepsilon^2)=\varphi(a)+\varphi'(a)\,b\,\varepsilon+\bigl(\varphi'(a)\,c+\tfrac12\varphi''(a)\,b^2\bigr)\varepsilon^2$.
    1. Implemente `Dual2` com `__add__`, `__mul__`, `sin` e `exp`, e avalie $f(x)=\sin(x^2)+e^x$ em $(1.3,1,0)$. Mostre que o resultado é $(f(1.3),\ f'(1.3),\ \tfrac12f''(1.3))$ e confira $f''(1.3)\approx-3.2806$ contra a fórmula manual $f''(x)=2\cos x^2-4x^2\sin x^2+e^x$.
    1. Para $\ell:\mathbb R^n\to\mathbb R$ com entradas semeadas por uma direção $\mathbf v$, o que retorna a parte em $\varepsilon^2$? (Resposta: $\tfrac12\mathbf v^\top\mathbf H\mathbf v$, um escalar.) Quantas passagens desse tipo fornecem o vetor $\mathbf H\mathbf v$ por polarização, em comparação com uma única passagem no modo direto sobre reverso?
    1. Escreva $\varepsilon$ como uma matriz $3\times3$ com $\varepsilon^3=\mathbf 0$ e verifique o produto do item (a) por multiplicação de matrizes.

<!--en:d09b7bf1-->
[Discussões](https://d2l.discourse.group/t/36827)

<!--en:7cb316d6-->
Diferenciação Automática<br>**números duais e modo direto · modo reverso e a fita · gradientes de parâmetros · checkpointing · HVPs · diferenciação implícita**

<!--en:bbc05a5a-->
::: {.slide title="12 Dias vs. 30 Milissegundos: A Lacuna de 10⁸ Parâmetros"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:651d8fa2-->
- **Diferenças finitas ($10^8$ passagens):** deslocar $10^8$ parâmetros um por um a 10 ms/passagem leva ~11.6 dias por passo.

<!--en:c0a65159-->
- **Autodiff em modo reverso (1 varredura):** retorna todas as $10^8$ derivadas parciais exatas no tempo de ~3 passagens diretas (~30 ms).

<!--en:ae40f438-->
- **Colunas vs. linhas de $\mathbf{J} = \mathbf{J}_K \cdots \mathbf{J}_1$:** o modo direto propaga 1 coluna de entrada por passagem; o modo reverso propaga 1 linha de saída.

<!--en:2610faa3-->
::: {.slide title="Números Duais: Truncando Séries de Taylor Algebricamente"}

<!--en:332313f5-->
[Álgebra do Modo Direto]{.kicker}

<!--en:4f28132f-->
- **Aritmética dual ($a + b\varepsilon$ com $\varepsilon^2 = 0$):** $(a + b\varepsilon)(c + d\varepsilon) = ac + (ad + bc)\varepsilon$ codifica a regra do produto automaticamente.

<!--en:6b04d306-->
- **Potências exatas em $x = 3$:** $(3 + \varepsilon)^2 = 9 + 6\varepsilon$ e $(3 + \varepsilon)^3 = 27 + 27\varepsilon$ com erro zero de tamanho de passo.

<!--en:f06cbc23-->
- **Isomorfismo com matrizes $2 \times 2$:** $a + b\varepsilon \leftrightarrow \left(\begin{smallmatrix}a & b \\ 0 & a\end{smallmatrix}\right)$.

<!--en:8c27ac44-->
::: {.slide title="Demonstrando que a Avaliação Dual Retorna Derivadas Exatas"}

<!--en:9dbe3b2b-->
[Indução Estrutural]{.kicker}

<!--en:095e02f6-->
- **Funções elementares sobrecarregadas:** definir $\varphi(a + b\varepsilon) = \varphi(a) + \varphi'(a)b\varepsilon$ garante $f(x + 1\varepsilon) = f(x) + f'(x)\varepsilon$ para qualquer programa composto.

<!--en:41439316-->
- **Demonstração por indução estrutural:** os casos base ($c + 0\varepsilon$, $x + 1\varepsilon$) e os passos indutivos ($+$, $\times$, $\varphi \circ g$) preservam as derivadas exatas do caminho executado, através de laços e desvios.

<!--en:ef769299-->
::: {.slide title="Implementando Números Duais via Sobrecarga de Operadores"}

<!--en:19b3043c-->
[Motor de Modo Direto]{.kicker}

<!--en:b58b88bd-->
Em Python, uma pequena classe `Dual(a, b)` sobrecarrega `+`, `*`, `sin`, `exp` e `log` para propagar lado a lado o valor `a` e a tangente `b` ($\dot{v}$). Avaliar $f(x) = \sin(x^2) + e^x$ em `Dual(1.3, 1.0)` retorna $f(1.3)$ e $f'(1.3) = 2x\cos(x^2) + e^x$ em uma única chamada:

<!--en:76955e2d-->
Tanto o valor da função $4.6622$ quanto a derivada $3.360101$ coincidem com a fórmula analítica em todos os dígitos impressos, sem nenhum tamanho de passo para ajustar.

<!--en:fb520941-->
::: {.slide title="Modo Direto em Log-Soma-Exp: Uma Passagem por Entrada"}

<!--en:c192c596-->
[O Gargalo O(n)]{.kicker}

<!--en:4786f646-->
- **Uma derivada parcial por execução:** semear a entrada $j$ com `Dual(x_j, 1.0)` extrai apenas $\partial\ell/\partial x_j = p_j$, exigindo $n$ passagens para $n$ entradas.

<!--en:0e36160e-->
::: {.slide title="Produtos Jacobiana-Vetor (JVPs) e Tangentes Vetoriais"}

<!--en:a9290b1c-->
[Colunas vs. Aritmética]{.kicker}

<!--en:40fe3780-->
- **JVP direcional:** semear as entradas com $\mathbf{x} + \mathbf{v}\varepsilon$ avalia $\mathbf{f}(\mathbf{x}) + (\mathbf{J}\mathbf{v})\varepsilon$ em uma passagem.

<!--en:549b80fc-->
- **Ilusão da tangente vetorial:** passar tangentes em arrays de comprimento $n$ dados por $\mathbf{I}_n$ executa em uma única chamada Python, mas realiza a mesma aritmética vetorial $O(n)$ em cada operação elementar.

<!--en:a7b8faee-->
::: {.slide title="Duas Ordens de Associação: JVP (Direita) vs. VJP (Esquerda)"}

<!--en:6eb31bba-->
[Regra de Complexidade]{.kicker}

<!--en:2a8139a2-->
- **Nunca materialize jacobianas intermediárias:** motores de autodiff multiplicam um vetor semente através de $\mathbf{J} = \mathbf{J}_K \mathbf{J}_{K-1} \cdots \mathbf{J}_1$ um passo por vez, seja no sentido direto ($\mathbf{J}\mathbf{v} = \mathbf{J}_K(\cdots(\mathbf{J}_1\mathbf{v}))$) ou no reverso:
  $$\mathbf{u}^\top\mathbf{J} = \bigl((\mathbf{u}^\top\mathbf{J}_K)\mathbf{J}_{K-1}\cdots\bigr)\mathbf{J}_1$$

<!--en:6452ac3f-->
- **Acompanhe a menor dimensão de $\mathbf{J} \in \mathbb{R}^{m \times n}$:**
  - **Modo direto:** $1$ varredura por direção de entrada ($n$ varreduras para $\mathbf{J}$ completa; ideal quando $n \ll m$).
  - **Modo reverso:** $1$ varredura por direção de saída ($m$ varreduras para $\mathbf{J}$ completa; para uma perda escalar $m = 1$, **uma única varredura** fornece todo o gradiente).

<!--en:1d7d183c-->
::: {.slide title="Por Que o Modo Reverso Precisa de uma Fita (Lista de Wengert)"}

<!--en:b5685e3f-->
[Assimetria de Execução]{.kicker}

<!--en:2ee9baee-->
- **Tangentes ($\dot{v}$) vs. adjuntos ($\bar{v}$):**
  - A tangente $\dot{v} = \frac{\mathrm{d}v}{\mathrm{d}x}$ depende apenas das operações **anteriores** a $v$ e flui adiante junto com os valores sem armazenar histórico.
  - O adjunto $\bar{v} = \frac{\mathrm{d}\ell}{\mathrm{d}v}$ depende de cada consumidor **posterior** a $v$ ($\bar{v} = \sum_c \bar{c}\frac{\partial c}{\partial v}$) e flui para trás contra o fluxo de execução.

<!--en:71f2c2b4-->
- **Execução em duas fases (Wengert, 1964; Linnainmaa, 1970):** o modo reverso precisa primeiro executar o programa adiante gravando cada operação e valor intermediário em uma **fita**, para depois reproduzir essa fita em ordem topológica reversa a partir de $\bar{\ell} = 1$.

<!--en:147356e1-->
::: {.slide title="Anatomia de um Motor de Fita em Modo Reverso de 40 Linhas"}

<!--en:4676a2d3-->
[Motor de Modo Reverso]{.kicker}

<!--en:cc945a28-->
- **1. Nó do DAG (`Var`):** armazena `.value`, `.grad` (inicializado com `0.0`), `._parents` e `._backward(g)`.

<!--en:56ae4a61-->
- **2. Closures locais de VJP:** a soma acumula `g` em ambos os pais; a multiplicação multiplica `g` pelo `.value` direto do *outro* pai.

<!--en:46eb9ca7-->
- **3. Ordenação topológica em pós-ordem:** percorrer `reversed(order)` a partir de `node.grad = 1.0` garante que todo adjunto filho seja acumulado antes da execução de `v._backward(v.grad)`.

<!--en:6ad7674e-->
::: {.slide title="Rastreando à Mão uma Fita em Losango: Por Que += É Obrigatório"}

<!--en:96013fee-->
[Nós com Múltiplos Consumidores]{.kicker}

<!--en:dff78b7e-->
- **Fita direta de $y = (uv + u)^2$ em $(2, -3)$:** grava $t = uv = -6$, $r = t + u = -4$ e $y = r \cdot r = 16$.

<!--en:373f8058-->
- **Varredura reversa a partir de $\bar{y} = 1$:**
  - O nó $r$ alimenta **ambos** os fatores de $y = r \cdot r$, logo $\bar{r} = \bar{y}r + \bar{y}r = -4 + (-4) = -8$, e $\bar{t} = \bar{r}(1) = -8$.
  - A entrada $u$ alimenta **tanto** $r = t+u$ quanto $t = uv$, logo $\bar{u} = \bar{r}(1) + \bar{t}(v) = -8 + (-8)(-3) = 16$, enquanto $\bar{v} = \bar{t}(u) = -16$.

<!--en:0da59514-->
- **Por que `+=` é essencial:** sobrescrever com `=` nos nós de ramificação $r$ e $u$ descarta caminhos paralelos.

<!--en:74423e35-->
::: {.slide title="Fita Didática vs. Autograd de Produção nos Frameworks"}

<!--en:f989df99-->
[Verificação em Código]{.kicker}

<!--en:5d0bb75e-->
Tanto nossa fita `Var` de 40 linhas quanto o autograd de produção dos frameworks (que escala `Var` para VJPs de tensores) retornam $\partial y/\partial u = 16$ e $\partial y/\partial v = -16$:

<!--en:1e6d563a-->
::: {.slide title="Por Que os Gradientes dos Parâmetros Custam ~3 Passagens Diretas"}

<!--en:37a84155-->
[Orçamento Aritmético]{.kicker}

<!--en:525f526d-->
- **Três produtos matriciais por camada ($\mathbf{h}_k = \mathbf{W}_k\mathbf{h}_{k-1}$):**
  1. Passagem direta: $\mathbf{h}_k = \mathbf{W}_k\mathbf{h}_{k-1}$ ($d_k d_{k-1}$ mults, salva $\mathbf{h}_{k-1}$).
  2. Gradiente dos pesos: $\nabla_{\mathbf{W}_k}\ell = \bar{\mathbf{h}}_k\mathbf{h}_{k-1}^\top$ ($d_k d_{k-1}$ mults).
  3. Propagação do adjunto: $\bar{\mathbf{h}}_{k-1} = \mathbf{W}_k^\top\bar{\mathbf{h}}_k$ ($d_k d_{k-1}$ mults).

<!--en:b99048fe-->
- **Custo total:** $3\times$ uma passagem direta (dentro da cota de $3\text{--}5\times$ de Baur–Strassen).

<!--en:6c3ac6bf-->
::: {.slide title="Medindo a Diferença na Contagem de Operações: 80 200 vs. 802"}

<!--en:a55ebaca-->
[Benchmark Empírico]{.kicker}

<!--en:80cf68d6-->
- **Benchmark $f(\mathbf{x}) = (\sum_{j=1}^{200} x_j^2)^2$ ($2n+1 = 401$ operações):** o modo direto executa $200 \times 401 = 80{,}200$ operações; o modo reverso executa $2 \times 401 = 802$ operações (aceleração de $100\times$).

<!--en:4f0b3537-->
::: {.slide title="O Gargalo de Memória e o Checkpointing de Ativações"}

<!--en:c67bfd6a-->
[Contrapartida entre Memória e Computação]{.kicker}

<!--en:8d42df11-->
- **Por que o modo reverso é limitado por memória:** uma computação de $T$ passos armazena todas as $T$ ativações intermediárias na fita até que a varredura reversa as consuma.

<!--en:dd199fef-->
- **Checkpointing a cada $s$ passos (Chen et al., 2016):** salve apenas $T/s$ checkpoints durante a passagem direta; durante a varredura reversa, recalcule cada segmento de comprimento $s$ a partir de seu checkpoint em uma fita local de tamanho $s$.

<!--en:ce0e78af-->
- **Comprimento ótimo de segmento $s^\star = \sqrt{T}$:** o pico de memória vale
  $$M(s) = \frac{T}{s} + s \ge 2\sqrt{T}$$
  Em $T = 400$ ($s^\star = 20$), o pico de memória cai $10\times$ ($401 \to 40$) ao custo de apenas **uma passagem direta extra**.

<!--en:8ef60dce-->
::: {.slide title="Operadores Componíveis: JVP e VJP nos Frameworks" only="pytorch,tensorflow,jax"}

<!--en:3c39c8b8-->
[APIs dos Frameworks]{.kicker}

<!--en:77f637f8-->
Os frameworks modernos expõem ambos os operadores lineares, `jvp` em modo direto ($\mathbf{J}\mathbf{v}$) e `vjp` em modo reverso ($\mathbf{u}^\top\mathbf{J}$), como transformações componíveis de ordem superior. Em $\mathbf{f}(x, y) = (x + \sin y,\ y + x^2/2)^\top$ no ponto $(0.5, 0.5)^\top$ com $\mathbf{v} = \mathbf{u} = (1, 2)^\top$:

<!--en:4be003e2-->
Tanto $\mathbf{J}\mathbf{v} = (2.7552, 2.5)^\top$ quanto $\mathbf{u}^\top\mathbf{J} = (2.0, 2.8776)$ exigem apenas uma única varredura e nunca alocam uma matriz $m \times n$. Materialize a jacobiana densa $\mathbf{J}$ apenas quando $\min(m, n)$ for pequeno ou quando $\det \mathbf{J}$ for necessário (por exemplo, em fluxos normalizadores).

<!--en:f154ddaf-->
::: {.slide title="Operadores Componíveis: JVP e VJP nos Frameworks" only="mxnet"}

<!--en:3c39c8b8-2-->
[APIs dos Frameworks]{.kicker}

<!--en:176a8091-->
O modo direto fornece $\mathbf{J}\mathbf{v}$ e o modo reverso fornece $\mathbf{u}^\top\mathbf{J}$. Em $\mathbf{f}(x, y) = (x + \sin y,\ y + x^2/2)^\top$ no ponto $(0.5, 0.5)^\top$ com $\mathbf{v} = \mathbf{u} = (1, 2)^\top$:

<!--en:2da4ced5-->
O autograd do MXNet oferece suporte apenas ao modo reverso. Esta aba constrói $\mathbf{J}$ a partir de dois VJPs, um por linha, e depois a multiplica por $\mathbf{v}$; em uma aplicação $2\times2$, isso não custa mais do que dois JVPs. Materialize a jacobiana densa $\mathbf{J}$ apenas quando $\min(m, n)$ for pequeno ou quando $\det \mathbf{J}$ for necessário (por exemplo, em fluxos normalizadores).

<!--en:7e9d2325-->
::: {.slide title="Produtos Hessiana-Vetor (HVPs) sem Formar H"}

<!--en:5591a93f-->
[Autodiff de Segunda Ordem]{.kicker}

<!--en:2ef33b9a-->
- **Evitando a hessiana de 4 TB ($n = 10^6$):** métodos de segunda ordem só precisam de $\mathbf{H}\mathbf{v} = \mathbf{J}_{\nabla\ell}(\mathbf{x})\mathbf{v} = \left.\frac{d}{dt}\nabla\ell(\mathbf{x} + t\mathbf{v})\right|_{t=0}$.

<!--en:2a7f9002-->
- **Truque direto sobre reverso de Pearlmutter:** executar um JVP em modo direto (semeado com a tangente $\mathbf{v}$) através do gradiente em modo reverso calcula $\mathbf{H}\mathbf{v}$ em tempo e memória $O(n)$ sem gravar uma segunda fita.

<!--en:85b08e80-->
::: {.slide title="Verificando o HVP Direto sobre Reverso em Log-Soma-Exp" only="pytorch,tensorflow,jax"}

<!--en:f5176dd2-->
[Verificação em Forma Fechada]{.kicker}

<!--en:8f7befdf-->
Para log-soma-exp $\ell(\mathbf{x}) = \log\sum_j e^{x_j}$, o gradiente é $\mathbf{p} = \operatorname{softmax}(\mathbf{x})$ e a hessiana é $\mathbf{H} = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$, logo $\mathbf{H}\mathbf{v} = \mathbf{p} \odot \mathbf{v} - \mathbf{p}(\mathbf{p}^\top\mathbf{v})$ em $3n$ multiplicações escalares:

<!--en:3a726c4f-->
Em $\mathbf{x} = (1, -0.5, 2)^\top$ e $\mathbf{v} = (1, 0.5, -1)^\top$, o modo direto sobre reverso retorna $(0.3571, 0.0514, -0.4085)^\top$, coincidindo com $\mathbf{p}\odot\mathbf{v} - \mathbf{p}(\mathbf{p}^\top\mathbf{v})$ em todos os dígitos sem montar uma matriz $3 \times 3$.

<!--en:78e43d13-->
::: {.slide title="Verificando o HVP em Log-Soma-Exp" only="mxnet"}

<!--en:f5176dd2-2-->
[Verificação em Forma Fechada]{.kicker}

<!--en:8f7befdf-2-->
Para log-soma-exp $\ell(\mathbf{x}) = \log\sum_j e^{x_j}$, o gradiente é $\mathbf{p} = \operatorname{softmax}(\mathbf{x})$ e a hessiana é $\mathbf{H} = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$, logo $\mathbf{H}\mathbf{v} = \mathbf{p} \odot \mathbf{v} - \mathbf{p}(\mathbf{p}^\top\mathbf{v})$ em $3n$ multiplicações escalares:

<!--en:b6f0d506-->
O MXNet não dispõe de modo direto, e seu autograd de segunda ordem não cobre `exp`. Esta aba avalia $\mathbf{H}\mathbf{v}$ por diferença central do gradiente em modo reverso com passo $h=10^{-4}$ em float64: em $\mathbf{x} = (1, -0.5, 2)^\top$ e $\mathbf{v} = (1, 0.5, -1)^\top$, ela retorna $(0.3571, 0.0514, -0.4085)^\top$, coincidindo com $\mathbf{p}\odot\mathbf{v} - \mathbf{p}(\mathbf{p}^\top\mathbf{v})$ sem montar uma matriz $3 \times 3$.

<!--en:8d284edf-->
::: {.slide title="Diferenciação Implícita Através de Solucionadores Iterativos"}

<!--en:e6863620-->
[Teorema da Função Implícita]{.kicker}

<!--en:fc9c9162-->
- **Camadas de equilíbrio ($\mathbf{g}(\mathbf{x}^\star, \boldsymbol{\theta}) = \mathbf{0}$):** diferenciar na raiz fornece $\frac{\partial\mathbf{x}^\star}{\partial\boldsymbol{\theta}} = -\bigl(\frac{\partial\mathbf{g}}{\partial\mathbf{x}}\bigr)^{-1}\frac{\partial\mathbf{g}}{\partial\boldsymbol{\theta}}$ com memória $O(1)$ (sem fita desenrolada do solucionador).

<!--en:9cd03012-->
- **Uma única resolução linear adjunta:** resolva $\bigl(\frac{\partial\mathbf{g}}{\partial\mathbf{x}}\bigr)^\top\mathbf{a} = \mathbf{u}$ uma única vez para $\mathbf{a} \in \mathbb{R}^d$ e forme $\mathbf{u}^\top\frac{\partial\mathbf{x}^\star}{\partial\boldsymbol{\theta}} = -\mathbf{a}^\top\frac{\partial\mathbf{g}}{\partial\boldsymbol{\theta}}$.

<!--en:0a39f007-->
::: {.slide title="Gradiente Implícito vs. Desenrolar 20 Passos de Newton"}

<!--en:c43b303c-->
[Gradientes Independentes do Solucionador]{.kicker}

<!--en:4d2a6e25-->
No sistema não linear $2 \times 2$ dado por $g_1(x, \theta) = x_1^2 + \theta x_2 - 2 = 0$, $g_2(x, \theta) = x_1 x_2 + \theta - 1 = 0$ em $\theta = 0.3$, resolver $-\bigl(\frac{\partial \mathbf{g}}{\partial \mathbf{x}}\bigr)^{-1}\frac{\partial \mathbf{g}}{\partial \theta}$ uma vez na raiz convergida $\mathbf{x}^\star$ coincide em 8 dígitos com diferenças centrais do solucionador de Newton de 20 passos:

<!--en:7063b21f-->
O custo de memória é $O(1)$ no número de passos $K$ do solucionador, e qualquer solucionador (Newton, aceleração de Anderson, iteração de ponto fixo) que alcance $\mathbf{x}^\star$ produz exatamente o mesmo gradiente implícito.

<!--en:7bc07111-->
::: {.slide title="Dois Modos de Falha da Diferenciação Implícita"}

<!--en:de8134d3-->
[Condições de Contorno]{.kicker}

<!--en:b8430f07-->
- **1. Jacobiana singular ($\partial g/\partial x = 0$):** em $\theta = 0$ para $x^2 - \theta = 0$, $1/(2x^\star)$ divide por zero.

<!--en:b573b9d4-->
- **2. Solucionador não convergido ($\tilde{x}_k \not\to x^\star$):** em $k = 1$ para $\theta = 4$, tanto a fórmula implícita ($0.20$) quanto a desenrolada ($0.50$) erram $0.25$ até que $k \ge 3$.

<!--en:7ad5fa4d-->
::: {.slide title="O Que o Autodiff Não Corrige: Produtos Mal Condicionados"}

<!--en:9b2d7c33-->
[Perspectiva Arquitetural]{.kicker}

<!--en:eedf1d6a-->
- **Avaliação exata de um número evanescente:** se 50 camadas encolhem ativações em $0.5\times$ cada, o modo reverso calcula $0.5^{50} \approx 8.9 \times 10^{-16}$ com rapidez e exatidão, mas o treinamento trava.

<!--en:d0f98d52-->
- **Soluções arquiteturais:** manter os valores singulares de $\mathbf{J}_K \cdots \mathbf{J}_1$ próximos de $1$ exige inicialização de Xavier/He, LayerNorm/BatchNorm e conexões residuais de salto.

<!--en:6ba822ce-->
::: {.slide title="Teste de Conceitos: Diferenciação Automática"}

<!--en:b6d9a92f-->
[Revisão e Prática]{.kicker}

<!--en:2fa9c400-->
Teste seu domínio dos modos direto vs. reverso, checkpointing e diferenciação implícita:

<!--en:247cb8b0-->
1. **Escolhendo o modo mais barato:** suponha que um codificador $\mathbf{f} : \mathbb{R}^{3} \to \mathbb{R}^{1000}$ leve 3 parâmetros de pose da câmera em uma coluna renderizada de 1000 pixels, e precisemos de toda a sua jacobiana $\mathbf{J}$ de forma $1000 \times 3$. De quantas varreduras o modo direto precisa em comparação com o modo reverso?

<!--en:b1d28632-->
2. **Orçamento de checkpointing de ativações:** uma rede recorrente profunda é desenrolada por $T = 10{,}000$ passos de tempo. Quantos estados intermediários o modo reverso simples precisa armazenar, e qual é o pico mínimo de memória $2\sqrt{T}$ atingido pelo checkpointing ótimo de um nível?

<!--en:d1992386-->
3. **Resolução implícita adjunta:** na regressão ridge $\mathbf{w}^\star(\boldsymbol{\lambda})$ com $d = 5000$ penalidades de regularização $\lambda_j$, calcular $\partial\mathbf{w}^\star/\partial\boldsymbol{\lambda}$ diretamente exige $5000$ resoluções lineares. De quantas resoluções lineares a rota adjunta por VJP precisa para calcular o gradiente da perda escalar de validação $V(\mathbf{w}^\star(\boldsymbol{\lambda}))$ em relação a todas as $5000$ penalidades?

<!--en:27050d7c-->
::: {.slide title="Teste de Conceitos: Diferenciação Automática (cont.)"}

<!--en:b6d9a92f-2-->
[Revisão e Prática]{.kicker}

<!--en:557b98b6-->
**Respostas:**

<!--en:98a9757b-->
1. Aqui $n = 3 \ll m = 1000$: **o modo direto precisa de apenas $3$ varreduras JVP** (uma por coluna de entrada $\mathbf{e}_1, \mathbf{e}_2, \mathbf{e}_3$ sem memória de fita), enquanto o modo reverso exigiria $1000$ varreduras VJP.

<!--en:25ded5b3-->
2. O modo reverso simples armazena todos os $10{,}000$ estados; fazer checkpointing a cada $s^\star = \sqrt{10{,}000} = 100$ passos mantém no máximo $T/s + s = 100 + 100 = 200$ estados na memória (uma **redução de $50\times$ na memória** por uma passagem direta extra).

<!--en:0bf63e8e-->
3. **Apenas $1$ resolução linear:** resolver $(\partial\mathbf{g}/\partial\mathbf{w})^\top \mathbf{a} = \nabla_{\mathbf{w}} V$ uma única vez para o vetor adjunto $\mathbf{a} \in \mathbb{R}^{5000}$ fornece todas as $5000$ derivadas de hiperparâmetros via $-\mathbf{a}^\top(\partial\mathbf{g}/\partial\boldsymbol{\lambda})$.

<!--en:f38cfc42-->
::: {.slide title="Resumo: Modos e Custos da Diferenciação Automática"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:060e1ce6-->
| Método / técnica | Mecanismo matemático | Perfil de complexidade e memória |

<!--en:93e98a4f-->
| **Modo direto (JVP)** | Números duais $f(\mathbf{x}+\mathbf{v}\varepsilon) = f(\mathbf{x}) + (\mathbf{J}\mathbf{v})\varepsilon$ ($\varepsilon^2=0$) | $1$ passagem por semente de entrada ($n$ passagens em $\mathbb{R}^n \to \mathbb{R}^m$); memória extra $O(1)$ |

<!--en:7d67e925-->
| **Modo reverso (VJP)** | Fita direta + varredura reversa $\bar{n} = \sum_c \bar{c}\frac{\partial c}{\partial n}$ | $1$ varredura por semente de saída ($1$ varredura para perda escalar, $\sim 3\times$ FLOPs diretos); memória de fita $O(T)$ |

<!--en:8ee8d5ac-->
| **Gradiente dos pesos da camada** | $\nabla_{\mathbf{W}_k}\ell = \bar{\mathbf{h}}_k \mathbf{h}_{k-1}^\top$, $\bar{\mathbf{h}}_{k-1} = \mathbf{W}_k^\top \bar{\mathbf{h}}_k$ | $2 d_k d_{k-1}$ mults na reversa vs. $1 d_k d_{k-1}$ mults na direta |

<!--en:644e5d60-->
| **Checkpointing de gradiente** | Salvar a cada $s$ passos; recalcular segmentos de tamanho $s$ | Corta a memória da fita de $T$ para $T/s + s = 2\sqrt{T}$ em $s = \sqrt{T}$ (+1 passagem direta) |

<!--en:4107acde-->
| **HVP direto sobre reverso** | $\mathbf{H}\mathbf{v} = \mathbf{J}_{\nabla\ell}\mathbf{v} = \frac{d}{dt}\nabla\ell(\mathbf{x}+t\mathbf{v})\big|_{t=0}$ | Produto hessiana–vetor exato em $O(1)$ varreduras sem armazenamento $O(n^2)$ da hessiana |

<!--en:4e8aa0fe-->
| **Diferenciação implícita** | $\mathbf{g}(\mathbf{x}^\star, \boldsymbol{\theta})=\mathbf{0}$ $\Rightarrow$ $(\frac{\partial\mathbf{g}}{\partial\mathbf{x}})^\top\mathbf{a} = \mathbf{u}$, $\nabla_{\boldsymbol{\theta}}\ell = -\mathbf{a}^\top\frac{\partial\mathbf{g}}{\partial\boldsymbol{\theta}}$ | Diferencia raízes convergidas em $1$ resolução linear e memória $O(1)$ |
