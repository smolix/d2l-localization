<!--en:5ed86b2f-->
# Cálculo

<!--en:4220625a-->
Na Grécia Antiga, Arquimedes calculou a área de um círculo inscrevendo polígonos regulares com números crescentes de lados $n \to \infty$ (:numref:`fig_circle_area`): à medida que os triângulos se tornam mais finos, sua altura se aproxima de $r$ e suas bases combinadas se aproximam da circunferência $2\pi r$, resultando na área $\frac{1}{2} r (2\pi r) = \pi r^2$. Aproximar grandezas curvas por partes lineares simples no limite de pequenos passos está na raiz tanto do cálculo integral quanto do *cálculo diferencial*.

<!--en:6972b253-->
![Polígonos regulares de 4, 5, 6 e 8 lados inscritos em um círculo. Conforme o número de lados cresce, a área do polígono aproxima-se da área do círculo.](../img/polygon-circle.svg)

<!--en:4737c3fd-->
No aprendizado profundo, o cálculo diferencial é o motor da *otimização*. Treinar um modelo significa ajustar seus parâmetros para minimizar uma função de perda escalar que mede quão mal o modelo se ajusta aos exemplos de treinamento. Com milhões ou bilhões de parâmetros, sondar cada parâmetro por tentativa e erro exigiria milhões de passagens diretas por atualização. Em vez disso, a *derivada* fornece a taxa instantânea de variação da perda em relação a cada parâmetro; reunir todas as derivadas parciais no vetor *gradiente* identifica a direção de subida mais íngreme, e a *regra da cadeia* compõe gradientes através de camadas aninhadas em uma única passagem reversa.

<!--en:5fdcc53c-->
Nesta seção, desenvolvemos derivadas, gradientes e a regra da cadeia em um exemplo recorrente de regressão linear suficientemente pequeno para que cada número possa ser verificado à mão. Na :numref:`sec_autograd`, veremos como os frameworks de aprendizado profundo automatizam esses cálculos para programas arbitrários.

<!--en:da5733be-->
## Derivadas

<!--en:410f022f-->
### A Derivada como um Limite

<!--en:c07f7586-->
Suponha que um modelo de um único parâmetro preveja o valor constante $w$ para todos os exemplos, e o avaliemos em três exemplos de treinamento com rótulos $1$, $1$ e $0$. Somar os erros quadráticos fornece

<!--en:1f3f0fd4-->
Em $w = 1$, a perda vale $L(1) = 1$:

<!--en:49143084-->
Para ver como $L(w)$ responde a uma pequena perturbação $h \neq 0$, avaliamos o quociente de diferenças $\frac{L(1+h) - L(1)}{h}$ conforme $h$ diminui de $10^{-1}$ até $10^{-5}$:

<!--en:4dbac01b-->
Expandir $L(1+h) = 1 + 2h + 3h^2$ mostra que $\frac{L(1+h) - L(1)}{h} = 2 + 3h \to 2$ quando $h \to 0$. Formalmente, para $f: \mathbb{R} \rightarrow \mathbb{R}$, a *derivada* de $f$ em $x$ é o limite

<!--en:8965ea4d-->
Geometricamente, o quociente de diferenças é a inclinação da *reta secante* que passa por $P = (x, f(x))$ e $Q = (x+h, f(x+h))$; quando $h \to 0$, a secante gira até se tornar a *reta tangente* em $P$ com inclinação $f'(x)$ (:numref:`fig_calc_secant_tangent`).

<!--en:fc6c518d-->
![O quociente de diferenças $(f(x+h)-f(x))/h$ é a inclinação da secante por $P$ e $Q$. Quando $h \to 0$, $Q$ desliza em direção a $P$ e a secante transforma-se na tangente em $P$, cuja inclinação é $f'(x)$.](../img/calculus-secant-tangent.svg)

<!--en:440f161e-->
Nem toda função é diferenciável em toda parte: $|x|$ tem um bico em $x = 0$ (inclinação $-1$ pela esquerda, $+1$ pela direita). Pior ainda, a acurácia discreta de classificação é plana ($f'(x) = 0$) em quase toda parte e salta descontinuamente onde uma previsão muda de classe, não fornecendo sinal de gradiente. É por isso que classificadores são treinados minimizando perdas substitutas suaves, como a entropia cruzada (:numref:`fig_calc_surrogate`).

<!--en:0c1ae89c-->
![O erro 0–1 ($1$ para previsão incorreta, $0$ para correta) e uma perda substituta suave, traçados contra uma pontuação $z$ que é positiva quando o classificador acerta. O erro 0–1 é plano de ambos os lados de seu salto, portanto sua inclinação nada informa. A perda substituta inclina-se para baixo em toda parte e indica aos parâmetros para que lado se mover.](../img/calculus-surrogate-loss.svg)

<!--en:f6f622c0-->
### Regras de Derivação

<!--en:7edc5a78-->
Dada $y = f(x)$, escrevemos $f'(x) = y' = \frac{dy}{dx} = \frac{df}{dx} = \frac{d}{dx} f(x) = Df(x)$. Derivadas elementares comuns são

<!--en:d202ca95-->
e combinações de funções diferenciáveis $f, g$ obedecem a

<!--en:91fc6fb9-->
A :numref:`fig_calc_product_rule` ilustra geometricamente a regra do produto por meio da área de um retângulo $f(x) \times g(x)$ (as demonstrações completas aparecem na :numref:`sec_mdl-single_variable_calculus`). Aplicar essas regras a $L(w) = 3w^2 - 4w + 2$ fornece de imediato $L'(w) = 6w - 4$, logo $L'(1) = 2$.

<!--en:05e15158-->
![A regra do produto como a área de um retângulo. Quando $x$ cresce de $h$, os lados $f(x)$ e $g(x)$ crescem aproximadamente de $f'(x) h$ e $g'(x) h$, e a área aumenta por duas faixas finas e um canto de área $f'(x) g'(x) h^2$, desprezível para $h$ pequeno.](../img/calculus-product-rule.svg)

<!--en:aa98099f-->
### Aproximação Linear de Primeira Ordem e Mínimos

<!--en:ecac162d-->
Multiplicar $\frac{f(x+h) - f(x)}{h} \approx f'(x)$ por $h$ fornece a *aproximação linear de primeira ordem*

<!--en:973eeb45-->
Como $L'(1) = 2 > 0$, diminuir $w$ reduz a perda. Dar um passo no sentido oposto ao da derivada via $w \leftarrow w - \eta L'(w)$ com tamanho de passo $\eta = 0.1$ move $w$ de $1$ para $1 - 0.1(2) = 0.8$ e reduz $L$ de $1$ para $L(0.8) = 0.72$, próximo da previsão pela tangente $1 + 2(-0.2) = 0.60$ (a diferença de $0.12$ corresponde à curvatura quadrática desprezada $3h^2$). Em qualquer mínimo local suave, a tangente deve ser horizontal ($f'(x) = 0$); impor $L'(w) = 6w - 4 = 0$ fornece o único minimizador global $w^* = 2/3$, a média amostral dos três rótulos $1, 1, 0$.

<!--en:4658ee63-->
## Derivadas Parciais e Gradientes

<!--en:7133f178-->
### Derivadas Parciais

<!--en:74b944d0-->
Agora atribua ao nosso problema de três exemplos entradas escalares $0$, $1$ e $2$ pareadas com os rótulos $1$, $1$ e $0$, e ajuste uma reta afim $w_1 + w_2 \cdot \textrm{input}$:

<!--en:7dbf47ff-->
Para uma função de múltiplas variáveis $y = f(x_1, \ldots, x_n)$, a *derivada parcial* em relação a $x_i$ perturba apenas a coordenada $i$ mantendo fixas todas as demais variáveis:

<!--en:279daf91-->
Em $(w_1, w_2) = (1, 0)$, manter $w_2 = 0$ fixo fornece $L(w_1, 0) = 3w_1^2 - 4w_1 + 2$, logo $\frac{\partial L}{\partial w_1}(1, 0) = 2$; manter $w_1 = 1$ fixo fornece $L(1, w_2) = 5w_2^2 + 4w_2 + 1$, com derivada $10w_2 + 4$, logo $\frac{\partial L}{\partial w_2}(1, 0) = 4$ (:numref:`fig_calc_partial_slices`).

<!--en:991c3fdd-->
![A perda $L(w_1, w_2)$ do modelo linear perto de $\mathbf{w} = (1, 0)$ (ponto preto). Fixar $w_2 = 0$ recorta a curva laranja, a perda do modelo constante; fixar $w_1 = 1$ recorta a curva verde. Suas tangentes no ponto (tracejadas) têm inclinações $\partial L / \partial w_1 = 2$ e $\partial L / \partial w_2 = 4$.](../img/calculus-partial-slices.svg)

<!--en:4716713d-->
Na forma matriz–vetor (:numref:`sec_linear-algebra`), escrever cada exemplo como uma linha $(1, \textrm{input}_i)$ de $\mathbf{X}$ fornece

<!--en:29578a16-->
Podemos verificar numericamente essas derivadas parciais definindo `line_loss(w)` e uma função auxiliar de diferenças finitas `numerical_gradient(f, w, h=1e-6)` que perturba uma coordenada de `w` por vez de $h = 10^{-6}$ em `float64`:

<!--en:c3351956-->
Avaliar `numerical_gradient(line_loss, w)` em $\mathbf{w} = (1, 0)$ reproduz nossas derivadas parciais analíticas $(2, 4)$ dentro do erro de truncamento $O(h) \approx 10^{-6}$:

<!--en:f69ccbce-->
Observe que `numerical_gradient` exige $n$ avaliações extras de $f$ para $n$ parâmetros, o que se torna proibitivo quando $n = 10^8$.

<!--en:72af8e7f-->
### Limites de Precisão Numérica das Diferenças Finitas

<!--en:94c23282-->
As diferenças finitas também sofrem com cancelamento em ponto flutuante quando $h$ é pequeno demais. Em precisão finita (épsilon de máquina $\epsilon \approx 2.2 \times 10^{-16}$ em `float64`, $\epsilon \approx 1.2 \times 10^{-7}$ em `float32`), subtrair números quase iguais $f(x+h) - f(x)$ cancela os dígitos mais significativos (*cancelamento catastrófico*) e divide por $h$ o resíduo de arredondamento da ordem de $\sim \epsilon$. Assim, o *erro de truncamento* ($\propto h$) e o *erro de arredondamento* ($\propto \epsilon / h$) competem entre si:

<!--en:950c97dc-->
Para comparar a aritmética de 64 bits do NumPy com o formato de ponto flutuante de 32 bits usado por padrão no aprendizado profundo, convertemos a grade de passos `h` em um tensor `h32` do framework em `float32`:

<!--en:17a8b425-->
Avaliamos agora `quotient_error(loss, 1, 2, ...)` em $w = 1$ (ponto em que a derivada exata vale $L'(1) = 2$) ao longo de todos os $61$ tamanhos de passo tanto em `float64` (`h`) quanto em `float32` (`h32`), sobrepondo a reta do erro de truncamento $3h$ e a assíntota de arredondamento $\epsilon / h$ de `float32`:

<!--en:0937cbaa-->
Equilibrar $3h \approx \epsilon / h$ posiciona o passo ótimo em $h^* \approx \sqrt{\epsilon / 3}$, perdendo metade dos dígitos do formato (melhor erro $\sim 10^{-8}$ em $h \approx 10^{-8}$ no `float64`, e $\sim 10^{-4}$ em $h \approx 10^{-4}$ no `float32`). A diferenciação analítica via regra da cadeia evita tanto o custo $O(n)$ quanto a perda de precisão $\sqrt{\epsilon}$, reservando as diferenças finitas em `float64` à verificação de gradientes em testes unitários.

<!--en:4f6e3e89-->
### O Gradiente e a Descida Mais Íngreme

<!--en:14b6cb3a-->
Concatenar todas as $n$ derivadas parciais de $f: \mathbb{R}^n \to \mathbb{R}$ forma o vetor *gradiente* $\nabla_{\mathbf{x}} f(\mathbf{x}) = (\frac{\partial f}{\partial x_1}, \ldots, \frac{\partial f}{\partial x_n})^\top$ (com a mesma forma de $\mathbf{x}$), que generaliza a :eqref:`eq_calculus-linear-1d` para perturbações simultâneas $\mathbf{h} \in \mathbb{R}^n$:

<!--en:5c5f70c8-->
Para um passo $\mathbf{h} = t\mathbf{d}$ de comprimento $t > 0$ ao longo do vetor unitário $\mathbf{d}$ ($\|\mathbf{d}\|_2 = 1$), a :eqref:`eq_dot_cos` fornece $f(\mathbf{x} + t\mathbf{d}) - f(\mathbf{x}) \approx t\,\|\nabla f(\mathbf{x})\|\cos\theta$. Portanto, $\nabla f(\mathbf{x})$ aponta na direção de *subida mais íngreme* ($\theta = 0^\circ$), $-\nabla f(\mathbf{x})$ aponta na direção de *descida mais íngreme* ($\theta = 180^\circ$) e $\nabla f(\mathbf{x})$ é perpendicular à curva de nível que passa por $\mathbf{x}$ ($\theta = 90^\circ$) (:numref:`fig_calc_gradient_field`).

<!--en:b4eb400a-->
![Curvas de nível da perda $L(w_1, w_2)$ do modelo linear. Os gradientes (vermelho) são perpendiculares à curva de nível em seus pontos de base e apontam ladeira acima. A partir de $\mathbf{w} = (1, 0)$ (ponto preto), a descida de gradiente com $\eta = 0.1$ (laranja) parte ao longo de $-\nabla L$, que não aponta para o mínimo, e avança em zigue-zague até ele.](../img/calculus-gradient-field.svg)

<!--en:5b0e695d-->
Isso motiva a *descida de gradiente*, $\mathbf{w} \leftarrow \mathbf{w} - \eta \nabla L(\mathbf{w})$: a partir de $\mathbf{w} = (1, 0)$ com taxa de aprendizado $\eta = 0.1$, um passo move para $(1, 0) - 0.1(2, 4) = (0.8, -0.4)$, reduzindo a perda de $1.0$ para $0.4$. Por que a descida mais íngreme faz zigue-zague pelo vale na :numref:`fig_calc_gradient_field` em vez de apontar diretamente para o mínimo global $\mathbf{w}^* = (7/6, -1/2)$? Porque “mais íngreme” é medido por unidade de comprimento euclidiano do passo $\|\mathbf{h}\|_2$, o qual depende das unidades de cada coordenada: esticar um eixo de característica achata suas curvas de nível e inclina $-\nabla L$ para longe do mínimo, razão pela qual padronizar características (:numref:`sec_pandas`) e pré-condicionar a curvatura (:numref:`chap_optimization`) importam tanto na prática.

<!--en:dba3e234-->
### Identidades de Cálculo Matricial

<!--en:48b96484-->
Três identidades de gradiente vetorial (:numref:`sec_mdl-matrix-calculus`) permitem diferenciar expressões vetoriais sem abrir coordenadas:

<!--en:43c872a0-->
Expandir $L(\mathbf{w}) = \|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2 = \mathbf{w}^\top(\mathbf{X}^\top\mathbf{X})\mathbf{w} - 2(\mathbf{X}^\top\mathbf{y})^\top\mathbf{w} + \mathbf{y}^\top\mathbf{y}$ e aplicar essas regras resulta em

<!--en:67a5b0f2-->
Em palavras, cada componente do gradiente é o dobro do produto escalar da coluna de característica correspondente de $\mathbf{X}$ com o vetor de resíduos $\mathbf{r} = \mathbf{X}\mathbf{w} - \mathbf{y}$; no ótimo $\nabla L(\mathbf{w}^*) = \mathbf{0}$, os erros de previsão são ortogonais a todas as características.

<!--en:ce6ecec8-->
## A Regra da Cadeia

<!--en:6f8e0b0d-->
Redes profundas compõem muitas camadas aninhadas $y = f_L(f_{L-1}(\cdots f_1(\mathbf{x})\cdots))$; diferenciar composições sem expandi-las apoia-se na *regra da cadeia*.

<!--en:ec5a11eb-->
Para funções escalares $z = f(u)$ e $u = g(x)$, as taxas de variação multiplicam-se: $\frac{dz}{dx} = \frac{dz}{du}\frac{du}{dx}$. Mais geralmente, se $z = f(u_1, \ldots, u_m)$ em que cada $u_j = g_j(x_1, \ldots, x_n)$, as taxas multiplicam-se ao longo de cada caminho $x_i \to u_j \to z$ e somam-se entre todos os caminhos paralelos:

<!--en:04b6fd58-->
em que $\mathbf{J} \in \mathbb{R}^{m \times n}$ é a *matriz jacobiana* de $\mathbf{u}$ em relação a $\mathbf{x}$, com elementos $J_{ji} = \frac{\partial u_j}{\partial x_i}$. Para um mapa afim $\mathbf{u} = \mathbf{A}\mathbf{x} - \mathbf{y}$, a jacobiana é simplesmente $\mathbf{J} = \mathbf{A}$.

<!--en:c0949c8c-->
Vale resolver um caso pequeno à mão. Seja $z = u^2 + v$ com $u = x_1 x_2$ e $v = x_2^2$, avaliado em $(x_1, x_2) = (1, 2)$. A entrada $x_2$ alcança $z$ por dois caminhos, um através de $u$ e outro através de $v$ (:numref:`fig_calc_chain_paths`). Cada caminho contribui com o produto de suas derivadas locais, e as duas contribuições somam-se: $\partial z / \partial x_2 = 4 \cdot 1 + 1 \cdot 4 = 8$.

<!--en:02554915-->
![A regra da cadeia para $z = u^2 + v$ com $u = x_1 x_2$ e $v = x_2^2$ em $(x_1, x_2) = (1, 2)$. Cada caixa mostra o valor de uma variável (preto) e a derivada de $z$ em relação a ela (vermelho), e cada seta vermelha carrega uma derivada local. As derivadas multiplicam-se ao longo de um caminho e somam-se onde dois caminhos se encontram, como ocorre em $x_2$.](../img/calculus-parallel-dag.svg)

<!--en:f63a3677-->
Decompondo nossa perda linear $L(\mathbf{w}) = \|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ em dois estágios, a saber (1) resíduos internos $\mathbf{r} = \mathbf{X}\mathbf{w} - \mathbf{y}$ com jacobiana $\mathbf{J} = \mathbf{X}$ e (2) norma quadrática externa $L = \|\mathbf{r}\|^2$ com gradiente $\nabla_{\mathbf{r}} L = 2\mathbf{r}$, a regra da cadeia multivariada recupera $\nabla_{\mathbf{w}} L = \mathbf{X}^\top(2\mathbf{r})$ em duas passagens:

<!--en:6936402f-->
A *passagem direta* calcula $\mathbf{r} = \mathbf{X}\mathbf{w} - \mathbf{y}$ e $L = \mathbf{r}^\top\mathbf{r}$; a *passagem reversa* (*retropropagação*) multiplica $2\mathbf{r}$ por $\mathbf{X}^\top$, calculando o gradiente exato em relação a todos os parâmetros aproximadamente pelo custo de uma avaliação direta. Na :numref:`sec_autograd`, entregamos essa passagem reversa mecânica ao motor de diferenciação automática do framework.

<!--en:30ac03ff-->
## Resumo

<!--en:825f904e-->
A derivada $f'(x) = \lim_{h \to 0} \frac{f(x+h) - f(x)}{h}$ fornece a inclinação da reta tangente e a aproximação linear local $f(x+h) \approx f(x) + f'(x)h$. Para $f: \mathbb{R}^n \to \mathbb{R}$, o gradiente $\nabla_{\mathbf{x}} f(\mathbf{x})$ reúne todas as derivadas parciais, satisfaz $f(\mathbf{x}+\mathbf{h}) \approx f(\mathbf{x}) + \nabla f(\mathbf{x})^\top \mathbf{h}$ e aponta na direção de subida mais íngreme (perpendicular às curvas de nível), motivando a descida de gradiente $\mathbf{w} \leftarrow \mathbf{w} - \eta \nabla L(\mathbf{w})$. Ao contrário das diferenças finitas, que custam $O(n)$ avaliações e perdem precisão por cancelamento catastrófico ($\sim \sqrt{\epsilon}$), a regra da cadeia multivariada $\nabla_{\mathbf{x}} z = \mathbf{J}^\top \nabla_{\mathbf{u}} z$ propaga gradientes exatos da perda de volta a todos os parâmetros em uma única passagem reversa (*retropropagação*).

<!--en:2294243a-->
## Exercícios

<!--en:11ffcb1a-->
1. **Diferenciando $x^x$ quando tanto a base quanto o expoente variam.** Para $x > 0$, considere a função $f(x) = x^x$, na qual $x$ aparece tanto na base quanto no expoente.
    1. Explique por que aplicar apenas a regra da potência (tratando o expoente como constante para obter $x \cdot x^{x-1} = x^x$) e aplicar apenas a regra exponencial (tratando a base como constante para obter $x^x \log x$) estão ambas incorretas.
    1. Reescreva $x^x = e^{x \log x}$ e aplique a regra da cadeia e a regra do produto para encontrar $f'(x)$. Observe que a derivada verdadeira é a *soma* das duas respostas ingênuas da Parte 1; explique por que isso acontece usando a regra da cadeia de duas variáveis aplicada a $g(u, v) = u^v$ ao longo de $u = x, v = x$.

<!--en:e70f34e9-->
1. **Por que o erro quadrático produz a média e o erro absoluto produz a mediana.** Suponha que um modelo de um único parâmetro preveja o valor constante $w \in \mathbb{R}$ para $n$ exemplos de treinamento com rótulos escalares $y_1, \ldots, y_n$.
    1. Diferencie a soma dos erros quadráticos $L_2(w) = \sum_{i=1}^n (w - y_i)^2$ em relação a $w$, iguale a derivada a zero e prove que o único minimizador é a *média* amostral $w^* = \frac{1}{n}\sum_{i=1}^n y_i$.
    1. Considere agora a soma dos erros absolutos $L_1(w) = \sum_{i=1}^n |w - y_i|$. Mostre que, em qualquer ponto $w$ distinto dos rótulos $y_i$, a derivada $L_1'(w)$ é igual ao número de rótulos estritamente menores que $w$ menos o número de rótulos estritamente maiores que $w$. Em quais valores de $w$ a derivada $L_1'(w)$ deixa de existir? Conclua que $L_1(w)$ é minimizada por qualquer *mediana* amostral de $\{y_1, \ldots, y_n\}$.
    1. Para os quatro rótulos $\{1, 1, 0, 10\}$, calcule o minimizador $L_2$ (média) e o minimizador $L_1$ (mediana). O que acontece com cada minimizador se o rótulo discrepante $10$ for corrompido para $100$?

<!--en:8d227e94-->
1. **Gradiente da norma euclidiana.** Calcule o gradiente $\nabla_{\mathbf{x}} f(\mathbf{x})$ da norma euclidiana não elevada ao quadrado $f(\mathbf{x}) = \|\mathbf{x}\|_2 = \sqrt{\sum_{i=1}^n x_i^2}$ para qualquer vetor não nulo $\mathbf{x} \neq \mathbf{0}$, e verifique que $\|\nabla_{\mathbf{x}} f(\mathbf{x})\|_2 = 1$ em todo ponto em que ele existe. O que acontece com o gradiente na origem $\mathbf{x} = \mathbf{0}$, e por quê?

<!--en:5253e0cf-->
1. **Estabilidade do tamanho de passo na descida de gradiente.** Considere minimizar a bacia quadrática isotrópica $f(\mathbf{x}) = \|\mathbf{x}\|_2^2$ via atualização de descida de gradiente $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta \nabla f(\mathbf{x}_k)$ com taxa de aprendizado $\eta > 0$.
    1. Partindo de $\mathbf{x}_0 = (1, 1)^\top$, calcule $\mathbf{x}_1$ e o novo valor da função objetivo $f(\mathbf{x}_1)$ após um único passo para três escolhas da taxa de aprendizado: $\eta = 0.1$, $\eta = 1.0$ e $\eta = 2.0$.
    1. Escreva $\mathbf{x}_{k+1}$ em forma fechada em termos de $\mathbf{x}_k$ e $\eta$. Para qual faixa de taxas de aprendizado $\eta > 0$ um passo de descida de gradiente diminui estritamente $f(\mathbf{x})$ a partir de qualquer ponto inicial não nulo $\mathbf{x}_k \neq \mathbf{0}$? Qual valor especial de $\eta$ salta diretamente para o mínimo global $\mathbf{x}^* = \mathbf{0}$ em um único passo, e o que acontece quando $\eta > 1$?
    1. Caracterize os pontos estacionários $\mathbf{x}$ nos quais um passo de descida de gradiente deixa o vetor de parâmetros inalterado ($\mathbf{x}_{k+1} = \mathbf{x}_k$), tanto para $f(\mathbf{x}) = \|\mathbf{x}\|_2^2$ quanto para uma função objetivo diferenciável geral $f$.

<!--en:2aa487b4-->
1. [code] **Diferenças centrais versus diferenças progressivas.** ● A *diferença progressiva* unilateral $\frac{f(x+h) - f(x)}{h}$ analisada nesta seção possui erro de truncamento $O(h)$. A *diferença central* simétrica

   $$\frac{f(x+h) - f(x-h)}{2h}$$

   avalia $f$ em $x+h$ e $x-h$ para que os termos quadráticos $O(h)$ se cancelem. Escreva uma versão por diferenças centrais de `quotient_error` e avalie-a ao longo de nossa grade logarítmica de valores de $h$ em `float64`:
    1. Para a perda quadrática $L(w) = 3w^2 - 4w + 2$ em $w = 1$, trace as curvas de erro das diferenças progressivas e das diferenças centrais nos mesmos eixos log–log. Por que o erro da diferença central cai direto para o épsilon de máquina ($\sim 10^{-16}$) mesmo em um $h = 10^{-1}$ grande sobre uma função quadrática?
    1. Repita agora a comparação em uma função não quadrática, $f(x) = e^x$ em $x = 0$ (ponto em que $f'(0) = 1$). Compare a inclinação do ramo de truncamento para $h$ grande da curva de diferenças centrais com o ramo de inclinação $1$ das diferenças progressivas, identifique o tamanho ótimo de passo $h^*$ e o erro mínimo alcançável para cada método e explique ambos usando a expansão de Taylor $e^{\pm h} = 1 \pm h + \frac{h^2}{2} \pm \frac{h^3}{6} + \cdots$.

<!--en:d457ddb3-->
1. [code] **Verificação de gradientes em `float64` versus `float32`.** ● Embora as diferenças finitas sejam lentas demais para o treinamento, as diferenças finitas centrais são o padrão-ouro para testar em testes unitários gradientes deduzidos à mão ou implementados em kernels personalizados.
    1. Escreva uma função `central_gradient(f, x, h=1e-5)` que estime $\nabla f(\mathbf{x})$ para $f: \mathbb{R}^n \to \mathbb{R}$ por diferenças centrais. Use-a em `float64` para testar a identidade do gradiente da forma quadrática $\nabla_{\mathbf{x}}(\mathbf{x}^\top \mathbf{A} \mathbf{x}) = (\mathbf{A} + \mathbf{A}^\top)\mathbf{x}$ em uma matriz aleatória *não simétrica* $5 \times 5$ $\mathbf{A}$ e um vetor aleatório $\mathbf{x} \in \mathbb{R}^5$, e reporte o erro relativo máximo entre as cinco coordenadas.
    1. Execute agora a mesma verificação contra a fórmula *incorreta* $2\mathbf{A}\mathbf{x}$ (um erro comum cometido ao esquecer que $\mathbf{A}$ não é simétrica). Quão grande é o erro relativo agora?
    1. Por fim, repita a verificação da fórmula correta $(\mathbf{A} + \mathbf{A}^\top)\mathbf{x}$ em `float32` de 32 bits usando tensores do framework para $h \in \{10^{-1}, 10^{-2}, \ldots, 10^{-6}\}$. Qual valor de $h$ atinge o menor erro relativo em `float32`, por que ele difere do ótimo $h^* \approx 10^{-4}$ das diferenças progressivas e qual limiar de erro relativo separa claramente uma implementação correta de gradiente de uma defeituosa em `float32`?

<!--en:f162ccbe-->
[Discussões](https://d2l.discourse.group/t/32)

<!--en:c02ea5db-->
[Discussões](https://d2l.discourse.group/t/33)

<!--en:6e9d2b15-->
[Discussões](https://d2l.discourse.group/t/197)

<!--en:1575f8ea-->
[Discussões](https://d2l.discourse.group/t/17969)

<!--en:0cc0fd39-->
Cálculo Diferencial: Derivadas, Gradientes, Jacobianas e a Regra da Cadeia<br>**aproximações lineares locais · inclinações tangentes · descida mais íngreme · DAGs computacionais · limites das diferenças finitas**

<!--en:9b0361c4-->
::: {.slide title="Por Que o Cálculo Move o Aprendizado: A Bússola da Otimização"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:b0b2ea51-->
- **Perdas substitutas suaves substituem a acurácia 0–1 plana:** o erro em função degrau tem inclinação nula em quase toda parte; perdas suaves (entropia cruzada, MSE) fornecem uma tangente local $f(x+h) \approx f(x) + f'(x)h$.

<!--en:7233b752-->
- **Um gradiente vs. $d+1$ sondagens cegas:** perturbar $d = 10^9$ pesos um a um exige $10^9$ passagens diretas, ao passo que $\nabla_{\mathbf{w}}\mathcal{L}$ aponta ladeira acima ao longo de todas as $d$ coordenadas em uma única passagem reversa.

<!--en:83777c05-->
::: {.slide title="Das Inclinações Secantes à Derivada"}

<!--en:bd012d73-->
[Cálculo de Uma Variável]{.kicker}

<!--en:fbf2101b-->
- A **derivada** $f'(x)$ é a taxa instantânea de variação — o limite da **inclinação da secante** entre $(x, f(x))$ e $(x+h, f(x+h))$ quando $h \to 0$:
  $$f'(x) = \lim_{h \to 0} \frac{f(x+h) - f(x)}{h}$$

<!--en:fd6e97a0-->
- Em $L(w) = 3w^2 - 4w + 2$ para $w = 1$, expandir $L(1+h) = 1 + 2h + 3h^2$ fornece $\frac{L(1+h)-L(1)}{h} = 2 + 3h \to 2$:

<!--en:2de1039e-->
::: {.slide title="Visualizando a Reta Tangente como uma Aproximação Linear Local"}

<!--en:2e4fe053-->
[Linearidade Local]{.kicker}

<!--en:9b1d2771-->
- **Expansão de Taylor de primeira ordem em torno de $a$:**
  $$f(x) \approx f(a) + f'(a)(x - a)$$
  Em $w = 1$ ($L(1) = 1$, $L'(1) = 2$), a reta tangente é $T(w) = 1 + 2(w - 1) = 2w - 1$.

<!--en:53adeff8-->
- **Por que a linearidade local justifica a descida de gradiente:** para um passo pequeno $\Delta w = -\eta L'(w)$ com taxa de aprendizado $\eta > 0$:
  $$L\big(w - \eta L'(w)\big) \approx L(w) - \eta \big[L'(w)\big]^2 < L(w)$$

<!--en:c87398d1-->
- Dar um passo a partir de $w = 1$ com $\eta = 0.1$ produz $w = 1 - 0.1(2) = 0.8$, reduzindo $L$ de $1.0$ para $0.72$ (previsão pela tangente: $0.60$). Impor $L'(w^*) = 6w^* - 4 = 0$ localiza o mínimo global $w^* = 2/3$.

<!--en:d422adfc-->
::: {.slide title="Regras Elementares de Derivação e a Regra do Produto"}

<!--en:8761149c-->
[Diferenciação Analítica]{.kicker}

<!--en:65cfcb23-->
| Função | Derivada $\frac{d}{dx}$ | Regra | Fórmula |

<!--en:3ae81821-->
| Constante $C$ | $0$ | **Linearidade** | $(\alpha u + \beta v)' = \alpha u' + \beta v'$ |

<!--en:48112488-->
| Potência $x^n$ | $n x^{n-1}$ | **Produto** | $(u\,v)' = u'v + u\,v'$ |

<!--en:3def97e7-->
| Exp $e^x$ | $e^x$ | **Quociente** | $(u/v)' = (u'v - u\,v')/v^2$ |

<!--en:df4c84c5-->
| Log $\ln x$ | $1/x$ | **$3w^2 - 4w + 2$** | $3(2w) - 4(1) = 6w - 4$ |

<!--en:f94a93c3-->
- **Geometria da regra do produto:** expandir um retângulo $f(x)g(x)$ de $h$ acrescenta duas faixas $g(x)f'(x)h + f(x)g'(x)h$ mais um canto $O(h^2)$ que se anula quando $h \to 0$.

<!--en:ef667715-->
::: {.slide title="Derivadas Parciais: Fatiando uma Superfície Multivariada"}

<!--en:a36b8745-->
[Cálculo Multivariado]{.kicker}

<!--en:f0c122a0-->
- Para $f: \mathbb{R}^n \to \mathbb{R}$, a **derivada parcial** $\frac{\partial f}{\partial x_i}$ mantém todas as coordenadas fixas exceto $x_i$, medindo a inclinação de uma fatia 1D:
  $$\frac{\partial f}{\partial x_i} = \lim_{h \to 0} \frac{f(x_1, \ldots, x_i + h, \ldots, x_n) - f(x_1, \ldots, x_n)}{h}$$

<!--en:9747374f-->
- Em nossa perda linear $L(w_1, w_2) = \|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ em $\mathbf{w} = (1, 0)$, fatiar fornece $L(w_1, 0) = 3w_1^2 - 4w_1 + 2$ e $L(1, w_2) = 5w_2^2 + 4w_2 + 1$, logo $\frac{\partial L}{\partial w_1} = 2$ e $\frac{\partial L}{\partial w_2} = 4$:

<!--en:4ea1b61f-->
::: {.slide title="O Vetor Gradiente: Subida Mais Íngreme, Descida e Curvas de Nível"}

<!--en:3353e0e3-->
[Geometria do Gradiente]{.kicker}

<!--en:74437d8b-->
- Empilhar todas as $n$ derivadas parciais forma o **gradiente** $\nabla_{\mathbf{x}} f(\mathbf{x}) = \big[\frac{\partial f}{\partial x_1}, \ldots, \frac{\partial f}{\partial x_n}\big]^\top \in \mathbb{R}^n$.

<!--en:0f24fd93-->
- Por Cauchy–Schwarz, a taxa direcional de variação ao longo do vetor unitário $\mathbf{u}$ em ângulo $\theta$ com $\nabla f(\mathbf{x})$ é $D_{\mathbf{u}} f(\mathbf{x}) = \nabla f(\mathbf{x})^\top \mathbf{u} = \|\nabla f(\mathbf{x})\|_2 \cos\theta$:
  - **Subida mais íngreme ($\theta = 0^\circ$):** $\nabla f(\mathbf{x})$ aponta diretamente ladeira acima.
  - **Descida mais íngreme ($\theta = 180^\circ$):** $-\nabla f(\mathbf{x})$ aponta diretamente ladeira abaixo.
  - **Ortogonal às curvas de nível ($\theta = 90^\circ$):** $D_{\mathbf{u}} f = 0$ ao longo dos contornos $f(\mathbf{x}) = c$.

<!--en:17539517-->
::: {.slide title="Aproximação Linear Multivariada e o Passo de Descida de Gradiente"}

<!--en:106df48d-->
[Otimização de Primeira Ordem]{.kicker}

<!--en:8cf03165-->
Perturbar simultaneamente todas as $n$ coordenadas por $\boldsymbol{\epsilon} \in \mathbb{R}^n$ soma as variações lineares ao longo de cada eixo:

<!--en:8a82567b-->
- **Queda local garantida:** escolher o passo de descida de gradiente $\boldsymbol{\epsilon} = -\eta \nabla_{\mathbf{x}} f(\mathbf{x})$ com uma pequena taxa de aprendizado $\eta > 0$ fornece:
  $$f\big(\mathbf{x} - \eta \nabla_{\mathbf{x}} f(\mathbf{x})\big) \approx f(\mathbf{x}) - \eta \big\|\nabla_{\mathbf{x}} f(\mathbf{x})\big\|_2^2 \le f(\mathbf{x})$$

<!--en:2421b398-->
- Desde que $\nabla_{\mathbf{x}} f(\mathbf{x}) \neq \mathbf{0}$ e $\eta$ seja suficientemente pequeno para que a aproximação linear valha, cada passo reduz estritamente $f$.

<!--en:623ff18a-->
- **Por que a descida de gradiente faz zigue-zague:** em nosso modelo linear em $\mathbf{w}_0 = [1, 0]^\top$, $\nabla L(\mathbf{w}_0) = [2, 4]^\top$. Um passo com $\eta = 0.1$ atualiza:
  $$\mathbf{w}_1 = \begin{bmatrix} 1 \\ 0 \end{bmatrix} - 0.1 \begin{bmatrix} 2 \\ 4 \end{bmatrix} = \begin{bmatrix} 0.8 \\ -0.4 \end{bmatrix}, \quad L(\mathbf{w}_1) = 0.40 < 1.0$$

<!--en:37669c17-->
- Como $-\nabla L$ é perpendicular aos contornos *elípticos* em vez de apontar para o centro $\mathbf{w}^* = [7/6, -1/2]^\top$, a trajetória desce o vale em zigue-zague.

<!--en:a3bdabb4-->
::: {.slide title="A Regra da Cadeia Multivariada e DAGs Computacionais"}

<!--en:f5f26c40-->
[Composições e DAGs]{.kicker}

<!--en:073f9d6b-->
- **Regra da cadeia em caminho único:** quando $z = f(u)$ e $u = g(x)$, as sensibilidades locais multiplicam-se ao longo da sequência de arestas $x \to u \to z$:
  $$\frac{dz}{dx} = \frac{dz}{du}\frac{du}{dx}$$

<!--en:c1ea5a0b-->
- **Regra da cadeia multivariada em um DAG:** quando $y = f(\mathbf{u})$ depende de nós intermediários $u_1, \ldots, u_m$ e cada $u_i = g_i(\mathbf{x})$ depende das entradas $x_1, \ldots, x_n$:
  $$\frac{\partial y}{\partial x_j} = \sum_{i=1}^m \frac{\partial y}{\partial u_i} \frac{\partial u_i}{\partial x_j} \quad \Longleftrightarrow \quad \nabla_{\mathbf{x}} y = \mathbf{J}^\top \nabla_{\mathbf{u}} y$$

<!--en:3f877869-->
- **Regra no grafo:** multiplique os pesos das arestas (derivadas locais) ao longo de cada caminho direcionado de $x_j$ até $y$ e depois **some sobre todos os caminhos paralelos**.

<!--en:ef967a43-->
::: {.slide title="Exemplo Resolvido: Somando Caminhos Paralelos em um DAG Computacional"}

<!--en:554e0ed7-->
[Regra da Cadeia Multivariada em Ação]{.kicker}

<!--en:f5ceab83-->
Para $z = u^2 + v$ com $u = x_1 x_2$ e $v = x_2^2$ em $(x_1, x_2) = (1, 2)$:

<!--en:701e3104-->
- **Direta (azul):** $u = 2,\; v = 4 \implies z = 2^2 + 4 = 8$.

<!--en:0f568de6-->
- **Reversa (vermelho):** os adjuntos a montante são $\frac{\partial z}{\partial u} = 2u = 4$ e $\frac{\partial z}{\partial v} = 1$:
  $$\frac{\partial z}{\partial x_1} = 4 \cdot 2 = 8, \quad \frac{\partial z}{\partial x_2} = 4(1) + 1(4) = 8$$

<!--en:6098f9b6-->
- Reutilizar $\frac{\partial z}{\partial u} = 4$ evita a expansão simbólica de $z(x_1, x_2)$.

<!--en:710b680e-->
::: {.slide title="Identidades de Cálculo Matricial e Jacobianas de Funções Vetoriais"}

<!--en:08e5232d-->
[Cálculo Vetorial e Matricial]{.kicker}

<!--en:ed87852b-->
| Expressão | Função $f(\mathbf{x})$ | Gradiente / jacobiana | Aplicação em aprendizado profundo |

<!--en:f7baacb3-->
| **Forma linear** | $\mathbf{a}^\top \mathbf{x}$ | $\nabla_{\mathbf{x}}(\mathbf{a}^\top \mathbf{x}) = \mathbf{a}$ | Neurônio linear $\mathbf{w}^\top \mathbf{x} + b$ |

<!--en:0569b947-->
| **Forma quadrática** | $\mathbf{x}^\top \mathbf{A} \mathbf{x}$ | $\nabla_{\mathbf{x}}(\mathbf{x}^\top \mathbf{A} \mathbf{x}) = (\mathbf{A} + \mathbf{A}^\top)\mathbf{x}$ | Termos da hessiana ($2\mathbf{A}\mathbf{x}$ se $\mathbf{A} = \mathbf{A}^\top$) |

<!--en:1cd38ae2-->
| **Norma $L_2$ quadrática** | $\|\mathbf{x}\|_2^2 = \mathbf{x}^\top \mathbf{x}$ | $\nabla_{\mathbf{x}}\|\mathbf{x}\|_2^2 = 2\mathbf{x}$ | Decaimento de pesos e resíduos de MSE |

<!--en:ad10c17c-->
| **Mínimos quadrados** | $\|\mathbf{X}\mathbf{w} - \mathbf{y}\|_2^2$ | $\nabla_{\mathbf{w}} L = 2\mathbf{X}^\top(\mathbf{X}\mathbf{w} - \mathbf{y})$ | Gradiente em lote da regressão linear |

<!--en:441ef7f1-->
| **Mapa vetorial** | $\mathbf{f}: \mathbb{R}^n \to \mathbb{R}^m$ | $\mathbf{J}_{\mathbf{f}}(\mathbf{x}) \in \mathbb{R}^{m \times n},\; (\mathbf{J}_{\mathbf{f}})_{ij} = \frac{\partial f_i}{\partial x_j}$ | Encadeamento de camadas: $\mathbf{J}_{\mathbf{f} \circ \mathbf{g}} = \mathbf{J}_{\mathbf{f}}\mathbf{J}_{\mathbf{g}}$ |

<!--en:4c9b0701-->
Para qualquer mapa afim $\mathbf{u} = \mathbf{A}\mathbf{x} + \mathbf{b}$, $\mathbf{J}_{\mathbf{u}}(\mathbf{x}) = \mathbf{A}$, de modo que propagar $\nabla_{\mathbf{u}} y$ em sentido reverso multiplica por $\mathbf{A}^\top$: $\nabla_{\mathbf{x}} y = \mathbf{A}^\top \nabla_{\mathbf{u}} y$.

<!--en:dc5877d2-->
::: {.slide title="Da Regra da Cadeia à Retropropagação: Produtos Vetor–Jacobiana"}

<!--en:37c3ee3d-->
[Passagens Direta e Reversa]{.kicker}

<!--en:abcf1fe8-->
- **Grafo em dois estágios ($\mathbf{w} \to \mathbf{r} \to L$):** a passagem direta calcula $\mathbf{r} = \mathbf{X}\mathbf{w} - \mathbf{y}$ e $L = \|\mathbf{r}\|_2^2$.

<!--en:2c7c60c4-->
- **VJP reverso:** propaga $\nabla_{\mathbf{r}} L = 2\mathbf{r}$ até $\nabla_{\mathbf{w}} L = \mathbf{X}^\top (2\mathbf{r})$ em $O(mn)$ FLOPs:

<!--en:67634904-->
::: {.slide title="Por Que Não Usar Simplesmente Diferenças Finitas Numéricas?"}

<!--en:01e101ba-->
[Diferenciação Numérica vs. Analítica]{.kicker}

<!--en:2a67ea66-->
Aproximar $f'(x) \approx \frac{f(x+h) - f(x)}{h}$ apresenta **duas falhas fatais** no aprendizado profundo:

<!--en:45c0f3f8-->
1. **A curva em V numérica:**
   - **$h$ grande demais:** o erro de truncamento de Taylor cresce como $O(h)$ (ou $O(h^2)$ nas diferenças centrais).
   - **$h$ pequeno demais:** subtrair números de ponto flutuante quase iguais $f(x+h) - f(x)$ apaga bits da mantissa (**cancelamento catastrófico**, erro $\sim \epsilon / h$, limitando `float32` a $\sim 4$ dígitos válidos).

<!--en:b6cf0bff-->
2. **Explosão computacional $O(d)$:** perturbar $d = 10^9$ pesos exige **$10^9 + 1$ passagens diretas** por passo, ao passo que a AD em modo reverso (§{sec_autograd}) exige **uma única passagem reversa**.

<!--en:8e717126-->
::: {.slide title="Teste de Conceitos: Gradientes, Curvas de Nível e a Regra da Cadeia"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:fc0740c9-->
1. **Geometria do gradiente:** em $\mathbf{x} = (1, 2)$, $\nabla f(\mathbf{x}) = [3, -4]^\top$. Qual é o vetor unitário $\mathbf{u}^*$ de **descida mais íngreme**, a taxa $D_{\mathbf{u}^*} f(\mathbf{x})$ e um vetor tangente à curva de nível?

<!--en:db4a526f-->
2. **Armadilha de cálculo matricial:** para $\mathbf{A} = [[1, 2], [0, 1]]$ não simétrica e $\mathbf{x} = [1, 1]^\top$, quanto vale $\nabla_{\mathbf{x}}(\mathbf{x}^\top \mathbf{A} \mathbf{x})$? Por que $2\mathbf{A}\mathbf{x}$ está errado?

<!--en:f068524e-->
3. **Escalando para redes profundas:** para $d = 10^8$ parâmetros, quantas passagens diretas as diferenças centrais exigem por passo em comparação com a retropropagação?

<!--en:557b98b6-->
**Respostas:**

<!--en:13e7aad7-->
1. $\|\nabla f\|_2 = 5 \implies \mathbf{u}^* = \mathbf{[-3/5,\, 4/5]^\top}$ com taxa $-\|\nabla f\|_2 = \mathbf{-5}$. Vetor tangente: $\mathbf{[4, 3]^\top}$ ($3(4) - 4(3) = 0$).

<!--en:c9c83500-->
2. $\nabla_{\mathbf{x}}(\mathbf{x}^\top \mathbf{A} \mathbf{x}) = (\mathbf{A} + \mathbf{A}^\top)\mathbf{x} = \mathbf{[4, 4]^\top}$ (como $\mathbf{A} \neq \mathbf{A}^\top$, $2\mathbf{A}\mathbf{x} = [6, 2]^\top$ omite o termo transposto da regra do produto).

<!--en:06c13fb1-->
3. As diferenças centrais exigem **$2d = 2 \times 10^8$ passagens diretas**; a retropropagação exige **1 passagem direta + 1 passagem reversa** ($\approx 2\text{--}3\times$ uma passagem direta).

<!--en:0ce49791-->
::: {.slide title="Resumo: Objetos do Cálculo, Formas, Geometria e Papéis na Otimização"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:4db68606-->
| Objeto do cálculo | Fórmula | Forma | Significado geométrico | Papel no aprendizado profundo |

<!--en:3d998d7e-->
| **Derivada** $f'(x)$ | $\lim_{h \to 0} \frac{f(x+h)-f(x)}{h}$ | `()` | Inclinação da tangente em $x$ | Aproximação linear 1D $f(x+h) \approx f(x) + f'(x)h$ |

<!--en:66674809-->
| **Parcial** $\frac{\partial f}{\partial x_i}$ | Derivada com $x_{j \neq i}$ fixos | `()` | Inclinação da fatia no eixo $i$ | Sensibilidade da perda a um único peso $w_i$ |

<!--en:4d8c76bd-->
| **Gradiente** $\nabla_{\mathbf{x}} f(\mathbf{x})$ | $[\partial f/\partial x_1, \ldots, \partial f/\partial x_n]^\top$ | **`(n,)`** | Aponta ladeira acima $\perp$ contornos | Passo de descida $\mathbf{w} \leftarrow \mathbf{w} - \eta \nabla_{\mathbf{w}}\mathcal{L}$ |

<!--en:2d9a0cbf-->
| **Jacobiana** $\mathbf{J}_{\mathbf{f}}(\mathbf{x})$ | $(\mathbf{J}_{\mathbf{f}})_{ij} = \partial f_i / \partial x_j$ | **`(m, n)`** | Mapa linear local $\mathbf{J}\mathbf{h}$ | Matriz de sensibilidade entre camadas |

<!--en:8b4f33b9-->
| **Regra da cadeia (VJP)** | $\nabla_{\mathbf{x}} y = \mathbf{J}_{\mathbf{u}}(\mathbf{x})^\top \nabla_{\mathbf{u}} y$ | `(n,)` | Soma sobre todos os caminhos do DAG | Retropropagação em modo reverso (§{sec_autograd}) |

<!--en:bde749dc-->
| **Diferença finita** | $\frac{f(x+h)-f(x-h)}{2h}$ | $2d$ avaliações | Inclinação da secante em $[x-h, x+h]$ | Verificação de gradientes em testes unitários com `float64` |
