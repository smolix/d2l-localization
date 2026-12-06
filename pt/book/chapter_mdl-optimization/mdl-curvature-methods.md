<!--en:15e3bac5-->
# Métodos de Curvatura: Newton, Quase-Newton e Regiões de Confiança

<!--en:01b52458-->
A descida de gradiente jamais mede a curvatura da função que minimiza; ela apenas a suporta. A direção mais íngreme limita o tamanho de passo, a direção mais plana passa então a rastejar, e o número de iterações cresce com o número de condicionamento $\kappa$, ou com $\sqrt\kappa$ quando se adiciona momento (veja a :numref:`subsec_mdl-momentum-acceleration`). Em nosso exemplo recorrente $\tfrac12(x_1^2 + 1000\,x_2^2)$, isso representou $6{,}908$ passos de descida de gradiente, ou $315$ com momento. Contudo, qualquer pessoa resolve esse problema por inspeção: divida cada coordenada do gradiente por sua curvatura ($1$ ou $1000$) e um único passo aterrissa diretamente no mínimo. O que um otimizador pode alcançar quando leva a curvatura em conta em vez de apenas sobreviver a ela?

<!--en:151ea6bb-->
A resposta clássica é o método de Newton, anterior à descida de gradiente em um século e meio. A cada iterado, ele ajusta uma aproximação quadrática à função objetivo e salta direto para o minimizador dessa quadrática. Nesta seção, examinamos quão rápido esse passo converge, quanto ele custa, quando falha e quanta informação de curvatura pode ser recuperada apenas a partir dos gradientes quando as segundas derivadas não estão disponíveis. Perto de um mínimo, o método de Newton é notavelmente rápido; para uma rede neural, porém, formar a hessiana é caro demais e, em funções não convexas, o método é atraído para pontos de sela com a mesma facilidade com que vai para mínimos. Passamos então a dois remédios: os métodos quase-Newton, que reconstroem a curvatura a partir de diferenças sucessivas de gradientes, e os métodos de região de confiança, que restringem cada passo a uma vizinhança na qual o modelo quadrático de fato concorda com a função.

<!--en:f655f1b2-->
No treinamento de redes profundas, esses métodos clássicos são muito menos usados do que otimizadores de primeira ordem, e vale ser franco sobre o motivo. Uma hessiana completa é grande demais para ser formada, e o ruído de minilote estraga estimativas de curvatura construídas a partir de diferenças de gradientes. Ainda assim, as ideias subjacentes reaparecem por todo o aprendizado profundo: o reescalonamento por coordenada do Adam atua como um substituto diagonal para a hessiana inversa de Newton (veja a :numref:`sec_mdl-adaptive-stochastic-methods`), e o amortecimento somado a matrizes de curvatura desempenha o mesmo papel estabilizador de uma região de confiança. O resultado central para guardar em mente é a convergência quadrática do método de Newton na :eqref:`eq_mdl-opt-newton-error`; a subseção sobre métodos quase-Newton pode ser pulada em uma primeira leitura. Da :numref:`sec_mdl-gradient-based-optimization`, trazemos dois ingredientes: a condição de Armijo para busca linear por retrocesso e a função de teste $\tfrac12 x^2 + \cos y$, cujo ponto de sela travou a descida de gradiente.

<!--en:5e0e312d-->
## O Método de Newton

<!--en:d80462f5-->
A descida de gradiente constrói uma aproximação linear de $f$ no ponto corrente. Como uma função linear não tem mínimo, o algoritmo não consegue escolher sozinho seu comprimento de passo e precisa depender de uma taxa de aprendizado externa. Uma aproximação quadrática, em contrapartida, possui um único mínimo sempre que se curva para cima, fornecendo um passo cujo comprimento é fixado automaticamente pela geometria local.

<!--en:7cce7f9c-->
### O Passo de Newton

<!--en:90912a05-->
O método de Newton deixa que a curvatura local determine tanto a direção quanto o comprimento do passo (veja a :numref:`subsec_gd-newton`). Escrevendo $\mathbf{g}_k = \nabla f(\mathbf{x}_k)$, aproximamos $f$ perto de $\mathbf{x}_k$ por sua expansão de Taylor de segunda ordem no deslocamento $\mathbf{p}$:

<!--en:d7c7cc92-->
Quando a hessiana $\nabla^2 f(\mathbf{x}_k)$ é definida positiva, o modelo $m_k$ é uma tigela estritamente convexa com um único minimizador, obtido ao impor $\nabla m_k(\mathbf{p}) = \mathbf{g}_k + \nabla^2 f(\mathbf{x}_k)\,\mathbf{p} = \mathbf{0}$. Resolver para $\mathbf{p}$ e deslocar-se até esse ponto fornece o **método de Newton**:

<!--en:fe5c3358-->
![Um passo de Newton em $f(x) = \tfrac14 x^4 + \tfrac12 x^2$ a partir de $x_k = 1$. O modelo $m_k$ (tracejado) compartilha o valor, a inclinação e a curvatura de $f$ em $x_k$, e o passo $p$ move-se para o minimizador do modelo, $x_{k+1} = \tfrac12$. O minimizador de $f$ é $x^\star = 0$.](../img/mdl-opt-newton-model.svg)

<!--en:6ac405c8-->
A :numref:`fig_mdl-opt-newton-model` mostra um passo desse tipo em uma dimensão. Observe que nenhum tamanho de passo aparece na :eqref:`eq_mdl-opt-newton-step`: a hessiana inversa reescalona cada direção de acordo com sua curvatura. De forma mais ampla, a direção de Newton pertence à família de passos precondicionados $\mathbf{d} = -\mathbf{P}^{-1}\nabla f$ com uma matriz definida positiva $\mathbf{P}$ (aqui $\mathbf{P} = \nabla^2 f$). Toda direção assim é uma direção de descida, já que $\nabla f^\top \mathbf{d} = -\nabla f^\top \mathbf{P}^{-1}\nabla f < 0$. De fato, a direção de Newton é simplesmente a direção de descida mais íngreme quando os comprimentos de passo são medidos na norma induzida pela hessiana em vez da norma euclidiana (veja o Exercício :exref:`ex_mdl-gradient-based-optimization-show-that-is-de`).

<!--en:d5358fc2-->
Em uma quadrática definida positiva $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$, o modelo de Taylor é exato, de modo que um único passo de Newton pousa imediatamente no minimizador: $\mathbf{x}_1 = \mathbf{x}_0 - \mathbf{A}^{-1}\mathbf{A}\mathbf{x}_0 = \mathbf{0}$, independentemente do número de condicionamento $\kappa$. A razão vai além do cancelamento matricial. O método de Newton é **invariante por transformações afins**, o que significa que sua trajetória não depende da escolha de coordenadas. Sob qualquer mudança linear invertível de variáveis $\mathbf{x} = \mathbf{T}\mathbf{y}$, executar o método de Newton em $f(\mathbf{T}\mathbf{y})$ produz exatamente as imagens dos iterados de Newton para $f$. A descida de gradiente, em contraste, muda de trajetória sob toda matriz não ortogonal $\mathbf{T}$, enquanto um múltiplo escalar de uma matriz ortogonal apenas reescalona o tamanho de passo efetivo (veja o Exercício :exref:`ex_mdl-gradient-based-optimization-newton-show-that-any`). Como alguma transformação linear converte qualquer quadrática definida positiva em uma esfera perfeita, o número de condicionamento não pode afetar o método de Newton. Um vale comprido é, para o método de Newton, uma tigela redonda desenhada em papel esticado.

<!--en:ba1c9b52-->
### Convergência Quadrática

<!--en:33bcb181-->
Para uma função objetivo não quadrática geral, o modelo de Taylor é apenas uma aproximação local, de modo que um único passo já não basta. O que sobrevive é uma velocidade notável. Assim que o iterado entra em uma vizinhança de um minimizador, o método de Newton converge muito mais rápido do que geometricamente, e a demonstração exige pouco mais do que o teorema fundamental do cálculo. Seja $\mathbf{e}_k = \mathbf{x}_k - \mathbf{x}^\star$ o erro na iteração $k$.

<!--en:6e300e8f-->
**Proposição (convergência quadrática).** *Seja $\nabla f(\mathbf{x}^\star) = \mathbf{0}$ e suponha que, em uma bola em torno de $\mathbf{x}^\star$, a hessiana satisfaça $\nabla^2 f(\mathbf{x}) \succeq \mu\mathbf{I}$ e $\|\nabla^2 f(\mathbf{x}) - \nabla^2 f(\mathbf{y})\| \le L_2\|\mathbf{x} - \mathbf{y}\|$. Se $\mathbf{x}_k$ pertence à bola, então*

<!--en:191178d2-->
**Demonstração.** Abrevie $\nabla^2 f_k = \nabla^2 f(\mathbf{x}_k)$. Como $\nabla f(\mathbf{x}^\star) = \mathbf{0}$, subtrair $\mathbf{x}^\star$ da atualização de Newton resulta em $\mathbf{e}_{k+1} = \mathbf{e}_k - (\nabla^2 f_k)^{-1}\mathbf{g}_k = (\nabla^2 f_k)^{-1}\big[\nabla^2 f_k\,\mathbf{e}_k - (\nabla f(\mathbf{x}_k) - \nabla f(\mathbf{x}^\star))\big]$. Aplicar o teorema fundamental do cálculo ao longo do segmento de reta de $\mathbf{x}^\star$ até $\mathbf{x}_k$ expressa a diferença de gradientes como $\int_0^1 \nabla^2 f(\mathbf{x}^\star + t\mathbf{e}_k)\,\mathbf{e}_k\,dt$, de modo que o termo entre colchetes se torna $\int_0^1 \big[\nabla^2 f_k - \nabla^2 f(\mathbf{x}^\star + t\mathbf{e}_k)\big]\mathbf{e}_k\,dt$. Como $\mathbf{x}_k$ e $\mathbf{x}^\star + t\mathbf{e}_k$ estão separados por $(1 - t)\mathbf{e}_k$, a condição de Lipschitz sobre a hessiana limita a norma dessa integral por $\int_0^1 L_2(1 - t)\|\mathbf{e}_k\|^2\,dt = \tfrac{L_2}{2}\|\mathbf{e}_k\|^2$. Combinar isso com $\|(\nabla^2 f_k)^{-1}\| \le 1/\mu$ conclui a demonstração. $\blacksquare$

<!--en:058a3289-->
Para ler o que a :eqref:`eq_mdl-opt-newton-error` implica, multiplique ambos os lados por $L_2/(2\mu)$: $\tfrac{L_2}{2\mu}\|\mathbf{e}_{k+1}\| \le \big(\tfrac{L_2}{2\mu}\|\mathbf{e}_k\|\big)^2$. O erro reescalonado eleva-se ao quadrado a cada passo. Se ele começa abaixo de $1$, encolhe monotonicamente e todo iterado subsequente permanece na bola. Assim que cai abaixo de $0.1$, despenca para $10^{-2}$, $10^{-4}$, $10^{-8}$, dobrando aproximadamente o número de dígitos exatos a cada iteração. Compare isso com a descida de gradiente em nosso exemplo recorrente, que precisa de cerca de $1{,}150$ passos para ganhar um único dígito. O porém está escrito diretamente nas hipóteses: essa taxa quadrática é estritamente local e não garante nada até que o iterado já esteja próximo de $\mathbf{x}^\star$.

<!--en:00daebf2-->
Longe de $\mathbf{x}^\star$, o passo puro de Newton pode passar do ponto mesmo quando a hessiana é definida positiva. A salvaguarda padrão é o **amortecimento**: atualize via $\mathbf{x}_k + \alpha_k\mathbf{p}_k$ ao longo da direção de Newton $\mathbf{p}_k = -(\nabla^2 f(\mathbf{x}_k))^{-1}\mathbf{g}_k$, escolhendo $\alpha_k \le 1$ por retrocesso até que a condição de Armijo $f(\mathbf{x}_k + \alpha\mathbf{p}_k) \le f(\mathbf{x}_k) + c\,\alpha\,\mathbf{g}_k^\top\mathbf{p}_k$ seja satisfeita (a forma para direções gerais da regra de Armijo na :numref:`sec_mdl-gradient-based-optimization`). Perto de um minimizador com hessiana definida positiva, o passo completo $\alpha = 1$ passa automaticamente nesse teste sempre que $c < \tfrac12$, de modo que o amortecimento não adiciona sobrecusto algum depois que a convergência quadrática entra em ação.

<!--en:7040e56b-->
Para testar essas previsões em código, usamos regressão logística regularizada com $\ell_2$ em $n = 200$ exemplos sintéticos em $d = 5$ dimensões,

<!--en:bfbfcef0-->
com rótulos binários $y_i = \pm 1$ amostrados de um modelo logístico (escrevemos $\nu$ para o coeficiente de decaimento de pesos a fim de reservar $\lambda$ para autovalores). A célula de configuração abaixo também calcula um ótimo de referência $\mathbf{w}^\star$ usando $4{,}000$ passos de gradiente de tamanho $\eta = 0.5$, com folga abaixo de $2/L$ porque $L = \lambda_{\max}(\mathbf{X}^\top\mathbf{X})/(4n) + \nu$ vale cerca de $0.4$ aqui (veja o Exercício :exref:`ex_mdl-gradient-based-optimization-smoothness-constants`).

<!--en:8280cebb-->
Podemos agora testar ambas as previsões diretamente. Em nossa quadrática recorrente $\mathrm{diag}(1, 1000)$, um único passo de Newton deve substituir os $\log 10^6/\log(1001/999) \approx 6{,}908$ passos exigidos pela descida de gradiente em seu tamanho de passo fixo ótimo (veja a :numref:`subsec_mdl-momentum-acceleration`). Na perda logística não quadrática, o expoente da norma do gradiente deve aproximadamente dobrar a cada iteração assim que a fase local começar.

<!--en:37274c65-->
Ambas as previsões se confirmam. Na quadrática, um único passo de Newton zera o erro, ao passo que a descida de gradiente com passo fixo ótimo contrai apenas $0.998$ por passo e exige $6{,}908$ iterações. Na perda logística, a norma do gradiente começa em alguns décimos e cai abaixo de $10^{-8}$ na quinta iteração, com seu expoente aproximadamente dobrando depois que se torna pequena. Após apenas seis iterações, o iterado de Newton concorda com o ótimo de referência até cerca de $10^{-15}$, igualando a precisão da própria referência. Seis sistemas lineares realizaram o que exigiu $4{,}000$ passos de gradiente.

<!--en:1313a13d-->
### O Custo de um Passo

<!--en:28ecbc48-->
Infelizmente, comparar apenas contagens de iterações favorece indevidamente o método de Newton. A hessiana contém $d^2$ elementos, e resolver o sistema linear na :eqref:`eq_mdl-opt-newton-step` exige em geral $O(d^3)$ operações por passo. Para $d = 5$, esse custo é desprezível, mas para uma rede neural com até mesmo modestos $10^8$ parâmetros a hessiana tem $10^{16}$ elementos, descartando o método de Newton exato antes mesmo que o primeiro passo seja dado (veja a :numref:`subsec_gd-newton`). As alternativas práticas ou aproximam a hessiana a partir dos gradientes, como nos métodos quase-Newton a seguir, ou usam precondicionadores diagonais e estruturados baratos (veja a :numref:`sec_mdl-adaptive-stochastic-methods`).

<!--en:fc55be48-->
### Pontos de Sela

<!--en:af739f3f-->
O custo computacional não é a única desvantagem do método de Newton, nem a mais instrutiva. Como o passo de Newton resolve $\nabla m_k = \mathbf{0}$, ele salta para o ponto estacionário do modelo quadrático quer esse ponto seja um mínimo, um máximo ou um ponto de sela. Volte à função $f(x, y) = \tfrac12 x^2 + \cos y$ da :numref:`sec_mdl-gradient-based-optimization`, que possui um ponto de sela na origem e um mínimo igual a $-1$ em $(0, \pi)$, e comece em $(0.5, 0.3)$. Nesse ponto, o gradiente é $(0.5, -\sin 0.3) = (0.5, -0.296)$, e a hessiana $\mathrm{diag}(1, -\cos 0.3) = \mathrm{diag}(1, -0.955)$ é indefinida: a superfície curva-se para cima ao longo de $x$ e para baixo ao longo de $y$. Para qual lado um passo de Newton move $y$ a partir desse ponto, em comparação com um passo de gradiente simples de tamanho $\eta = 1$?

<!--en:22e08fab-->
O primeiro passo de Newton leva $x$ a $0$ e $y$ a $0.3 - \tan 0.3 = -0.0093$; o segundo leva $y$ a $2.7 \times 10^{-7}$. Estamos vendo a rápida convergência local de Newton (aqui até cúbica, já que $y - \tan y \approx -y^3/3$), conduzindo o iterado diretamente para o ponto de sela $(0, 0)$ com $f = 1$. A descida de gradiente move $y$ no sentido oposto, passando por $0.60$, $1.16$, $2.07$, $2.95$, $3.140$ e $3.1416$, até alcançar o mínimo $(0, \pi)$ com $f = -1$. O modelo mais rico levou ao pior ponto. Como a curvatura ao longo de $y$ é negativa, o ponto estacionário do modelo quadrático é um ponto de sela, e o método de Newton é cego à diferença entre um ponto de sela e um mínimo. Uma região de confiança (veja a :numref:`subsec_mdl-trust-region`) corrige essa falha.

<!--en:600a83e4-->
## Métodos Quase-Newton

<!--en:ac09dcdb-->
O método de Newton exige segundas derivadas explícitas. Podemos, em vez disso, inferir a curvatura a partir dos gradientes que já estamos calculando? Quando o gradiente muda rapidamente ao longo de um passo, a função objetivo deve ter grande curvatura nessa direção. Um otimizador que registra essas mudanças pode construir gradualmente um modelo da hessiana sem jamais avaliar uma segunda derivada.

<!--en:32d76912-->
### O Método da Secante

<!--en:e901e2b9-->
Em uma dimensão, a ideia é imediata: a inclinação da corda que liga os dois últimos gradientes estima $f''$,

<!--en:cd360d48-->
Esse é o **método da secante**, que consiste simplesmente no passo de Newton com $f''(x_k)$ substituída por uma diferença finita de gradientes. Considere $f(x) = e^x - 2x$, cujo minimizador é $\log 2 \approx 0.6931$, partindo de $x_0 = 0$ e $x_1 = 1$. A primeira inclinação da secante é $h_1 = (e - 2) - (1 - 2) = e - 1 \approx 1.718$, fornecendo $x_2 = 1 - (e - 2)/1.718 \approx 0.582$. A partir daí, os erros encolhem como $1.1 \times 10^{-1}$, $1.6 \times 10^{-2}$, $9.3 \times 10^{-4}$, $7.7 \times 10^{-6}$ e $3.6 \times 10^{-9}$. Cada erro é aproximadamente metade do produto dos dois anteriores (o fator de um meio vem de $f'''/(2f'')$ no minimizador), de modo que o número de dígitos corretos cresce por um fator próximo de $1.6$ a cada passo. Isso é ligeiramente mais lento que o fator $2$ de Newton, mas cada iteração exige apenas uma única avaliação de gradiente e nenhuma segunda derivada. Em uma quadrática unidimensional $\tfrac{\lambda}{2}x^2$, a inclinação da secante é exatamente igual a $\lambda$, e o passo a partir de $x_1$ aterrissa diretamente no minimizador.

<!--en:41130dd9-->
Em $d$ dimensões, a condição análoga da secante é uma única equação vetorial, longe de ser suficiente para fixar uma matriz de $d \times d$: um passo revela a curvatura ao longo de apenas uma direção. Precisamos de uma regra fundamentada para preencher as direções restantes.

<!--en:84a54ba0-->
### BFGS

<!--en:84c00ad4-->
Um método **quase-Newton** mantém uma aproximação $\mathbf{M}_k$ para a hessiana inversa e a atualiza após cada passo usando a variação observada no gradiente. Após nos movermos de $\mathbf{x}_k$ para $\mathbf{x}_{k+1}$, registramos o par da secante

<!--en:f143abb1-->
Em uma quadrática $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$, a diferença de gradientes satisfaz $\mathbf{y}_k = \mathbf{A}\mathbf{s}_k$, de modo que a verdadeira hessiana inversa leva $\mathbf{y}_k$ de volta a $\mathbf{s}_k$. Exigimos que a aproximação atualizada $\mathbf{M}_{k+1}$ obedeça à mesma **equação da secante**:

<!--en:5d315373-->
Entre todas as matrizes simétricas que satisfazem a :eqref:`eq_mdl-opt-secant`, o **BFGS** (nomeado em homenagem a Broyden, Fletcher, Goldfarb e Shanno) escolhe aquela mais próxima da estimativa anterior $\mathbf{M}_k$ em uma norma de Frobenius adequadamente ponderada:

<!--en:93da3cbe-->
Mesmo sem deduzir a :eqref:`eq_mdl-opt-bfgs`, podemos ler diretamente como ela funciona (omitindo o índice $k$ no par para maior clareza). O fator à direita $\mathbf{I} - \gamma\mathbf{y}\mathbf{s}^\top$ leva $\mathbf{y}$ a zero, pois $\gamma\,\mathbf{s}^\top\mathbf{y} = 1$, mantendo intocado todo vetor ortogonal a $\mathbf{s}$. Assim, o primeiro termo apaga o que $\mathbf{M}_k$ previa anteriormente ao longo de $\mathbf{y}$, e o segundo termo grava a nova observação: $\mathbf{M}_{k+1}\mathbf{y} = \gamma\,\mathbf{s}\,(\mathbf{s}^\top\mathbf{y}) = \mathbf{s}$, satisfazendo a equação da secante.

<!--en:b0eff1b1-->
Tão importante quanto isso, a atualização preserva a definição positiva, assegurando que a próxima direção de busca $-\mathbf{M}_{k+1}\nabla f(\mathbf{x}_{k+1})$ continue sendo uma direção de descida. Para qualquer vetor não nulo $\mathbf{z}$, defina $\mathbf{w} = (\mathbf{I} - \gamma\mathbf{y}\mathbf{s}^\top)\mathbf{z}$, de modo que $\mathbf{z}^\top\mathbf{M}_{k+1}\mathbf{z} = \mathbf{w}^\top\mathbf{M}_k\mathbf{w} + \gamma(\mathbf{s}^\top\mathbf{z})^2$. Quando $\mathbf{M}_k \succ 0$ e $\gamma > 0$, ambos os termos são não negativos e não podem anular-se simultaneamente: $\mathbf{w} = \mathbf{0}$ força $\mathbf{z} = \gamma(\mathbf{s}^\top\mathbf{z})\,\mathbf{y}$, o que exige $\mathbf{s}^\top\mathbf{z} \neq 0$. A exigência $\gamma > 0$ é a **condição de curvatura** $\mathbf{y}_k^\top\mathbf{s}_k > 0$, significando que a inclinação direcional aumentou ao longo do passo. Ela vale automaticamente em qualquer função objetivo estritamente convexa; em funções objetivo gerais, a busca linear a impõe por meio de uma segunda verificação conhecida como condição de Wolfe :cite:`Nocedal.Wright.2006`.

<!--en:96d48c84-->
Quão rapidamente os pares da secante reconstroem a curvatura verdadeira? Executemos o BFGS a partir de $(1, 1)$ na quadrática bidimensional $\mathrm{diag}(1, 10)$, começando com $\mathbf{M}_0 = \mathbf{I}$ e usando a busca linear exata $\alpha = -\mathbf{g}^\top\mathbf{p}/(\mathbf{p}^\top\mathbf{A}\mathbf{p})$, e inspecionemos tanto $\mathbf{x}$ quanto $\mathbf{M}$ após cada passo.

<!--en:cd58327d-->
Após um único passo, $\mathbf{M}_1 \approx \mathrm{diag}(1.009, 0.100)$ já está próxima de $\mathbf{A}^{-1}$ ao longo da direção íngreme que acabou de sondar. Após o segundo passo, $\mathbf{M}_2 = \mathbf{A}^{-1}$ a menos de arredondamento de ponto flutuante e $\mathbf{x}_2 = \mathbf{0}$. Esse comportamento bidimensional generaliza-se de forma limpa: em qualquer quadrática definida positiva $d$-dimensional com buscas lineares exatas, cada equação da secante permanece satisfeita após as atualizações subsequentes, e os passos são mutuamente $\mathbf{A}$-conjugados ($\mathbf{s}_i^\top\mathbf{A}\mathbf{s}_j = 0$ para $i \neq j$). Após $d$ passos, $\mathbf{M}_d\mathbf{A} = \mathbf{I}$ e o BFGS alcança o minimizador exato (veja o Exercício :exref:`ex_mdl-gradient-based-optimization-bfgs-quadratic`).

<!--en:ffc8f0b3-->
A terminação finita, contudo, vale especificamente para quadráticas com buscas lineares exatas e não deve ser tomada como garantia geral. Em funções objetivo não quadráticas, as buscas lineares são inexatas, a hessiana verdadeira varia de um passo para outro e gradientes estocásticos corrompem $\mathbf{y}_k$: a diferença entre dois gradientes de minilote costuma ser dominada pelo ruído amostral em vez da curvatura. Além disso, o BFGS completo armazena uma matriz densa de $d \times d$. O **L-BFGS** evita esse custo de memória retendo apenas os $m$ pares da secante mais recentes e aplicando a aproximação resultante da hessiana inversa (uma identidade reescalonada somada a uma correção de posto no máximo $2m$) em tempo e memória $O(md)$ :cite:`Liu.Nocedal.1989`. Ele funciona muito bem em problemas determinísticos de escala média, embora continue delicado quando novo ruído de minilote torna pouco confiáveis as diferenças de gradientes.

<!--en:7422edf9-->
## Regiões de Confiança

<!--en:68dacd73-->
O método de Newton desviou-se em $(0.5, 0.3)$ porque confiou em seu modelo quadrático local em todo o espaço. Esse modelo foi construído a partir de derivadas em um único ponto e reflete $f$ com precisão apenas nas redondezas. Um método de região de confiança leva essa limitação ao pé da letra: ele preserva toda a informação de curvatura, inclusive direções de curvatura negativa, e em contrapartida restringe o passo a uma região na qual se pode confiar no modelo.

<!--en:241c8585-->
### O Subproblema

<!--en:1764bdfd-->
Em $(0.5, 0.3)$, o modelo quadrático de $\tfrac12 x^2 + \cos y$ tem curvatura $-0.955$ ao longo de $y$. Como ele se curva para baixo sem limite, pedir seu mínimo irrestrito não faz sentido. Um **método de região de confiança**, em vez disso, minimiza o modelo quadrático dentro de uma bola de raio $\Delta_k$, que representa até onde acreditamos que a aproximação seja válida:

<!--en:304c8522-->
Aqui $\mathbf{B}_k$ é a hessiana exata ou uma aproximação simétrica dela. Restringir $\mathbf{p}$ a uma bola fechada garante a existência de um minimizador mesmo quando $\mathbf{B}_k$ possui autovalores negativos, pois toda função contínua atinge um mínimo em um conjunto compacto. Melhor ainda, as soluções exatas desse problema com restrições têm uma caracterização limpa.

<!--en:30837a6e-->
**Proposição (solução do subproblema).** *Um passo $\mathbf{p}$ com $\|\mathbf{p}\| \le \Delta$ resolve a :eqref:`eq_mdl-opt-trust-region` se e somente se existe $\tau \ge 0$ tal que*

<!--en:ec7fd0da-->
Esse resultado é o Teorema 4.1 de :citet:`Nocedal.Wright.2006`; o Exercício :exref:`ex_mdl-gradient-based-optimization-trust-region-saddle` demonstra a suficiência dessas condições. Geometricamente, a região de confiança soma um deslocamento uniforme $\tau$ a cada autovalor de $\mathbf{B}$, exatamente o suficiente para tornar convexa a quadrática deslocada. Surgem dois casos. Quando $\mathbf{B}$ é definida positiva e o passo irrestrito de Newton já cai dentro da bola, temos $\tau = 0$ e simplesmente damos o passo de Newton. Caso contrário, a solução fica na fronteira $\|\mathbf{p}\| = \Delta$, e $\tau$ é a raiz da equação escalar $\|(\mathbf{B} + \tau\mathbf{I})^{-1}\mathbf{g}\| = \Delta$ em $\tau > -\lambda_{\min}(\mathbf{B})$, na qual o lado esquerdo decresce estritamente à medida que $\tau$ cresce.

<!--en:004edda7-->
Essa equação escalar deixa de ter raiz apenas no *caso difícil* degenerado, quando $\mathbf{g}$ é ortogonal aos autovetores associados ao menor autovalor de $\mathbf{B}$ (explorado no item d do Exercício :exref:`ex_mdl-gradient-based-optimization-trust-region-saddle`). Como veremos na :numref:`sec_mdl-constrained-optimization-duality`, o deslocamento $\tau$ é simplesmente o multiplicador de Lagrange que impõe a restrição $\tfrac12\|\mathbf{p}\|^2 \le \tfrac12\Delta^2$.

<!--en:4b290ee5-->
Entre uma iteração e outra, o raio $\Delta_k$ adapta-se conforme a precisão com que o modelo previu a queda real em $f$. Após resolver a :eqref:`eq_mdl-opt-trust-region`, formamos a razão entre a redução real e a redução prevista:

<!--en:eada3770-->
Uma razão próxima de $1$ indica que o modelo quadrático representou bem a função objetivo. Na implementação abaixo, aceitamos o passo sempre que $r_k > 0.1$. Independentemente disso, encolhemos o raio para $\Delta \leftarrow \Delta/4$ sempre que $r_k < \tfrac14$, e o dobramos quando $r_k > \tfrac34$ e o passo atinge a fronteira $\|\mathbf{p}_k\| = \Delta_k$.

<!--en:0cb55930-->
### O Passo de Região de Confiança em um Ponto de Sela

<!--en:e8888092-->
Calculemos à mão um passo de região de confiança em $(0.5, 0.3)$ com $\Delta = 0.5$. Nesse ponto, $\mathbf{g} = (0.5, -0.296)$ e $\mathbf{B} = \mathrm{diag}(1, -0.955)$. Tornar $\mathbf{B} + \tau\mathbf{I}$ semidefinida positiva exige $\tau \ge 0.955$, de modo que $\tau = 0$ é impossível e o passo deve ficar sobre a fronteira da bola. O sistema de otimalidade fornece $(1 + \tau)p_1 = -0.5$ e $(\tau - 0.955)p_2 = 0.296$ sujeito a $p_1^2 + p_2^2 = 0.25$, cuja solução é $\tau \approx 1.60$ e $\mathbf{p} \approx (-0.19, 0.46)$. Deslocar-se para $(0.31, 0.76)$ reduz $f$ de $1.080$ para $0.771$. Como o modelo previu uma redução de $0.316$ e a redução real é $0.309$, a razão vale $r = 0.98$, de modo que o passo é aceito e o raio dobra. De forma crucial, o passo de região de confiança move-se *para longe* do ponto de sela ao longo da direção de curvatura negativa em que o modelo cai, ao passo que o passo irrestrito de Newton $(-0.5, -0.31)$ caminhou diretamente em direção a ele.

<!--en:c3ed8ad5-->
Para ver aonde a solução desse subproblema leva ao longo de várias iterações, implementamos primeiro `tr_step(g, B, Delta)`, que retorna o passo irrestrito de Newton quando $\mathbf{B} \succ \mathbf{0}$ e $\|\mathbf{B}^{-1}\mathbf{g}\| \le \Delta$, e caso contrário faz bisseção em $\tau$ até que $\|(\mathbf{B} + \tau\mathbf{I})^{-1}\mathbf{g}\| = \Delta$:

<!--en:d307f7bd-->
Partindo de $\mathbf{x} = (0.5, 0.3)$ com $\Delta = 0.5$, executamos agora seis iterações de região de confiança em $f_s$, imprimindo o iterado, o valor da função objetivo, a norma do passo $\|\mathbf{p}\|$, o deslocamento $\tau$, a razão de concordância $r$ e o raio $\Delta$ a cada passo:

<!--en:11ee997e-->
A primeira linha coincide com nosso cálculo à mão. O raio dobra de $0.5$ para $1$ e depois para $2$, enquanto o terceiro passo (com razão $0.41$) é aceito sem alterar o raio. No terceiro iterado, $(0.18, 1.75)$, o algoritmo já entrou na bacia em que a hessiana é definida positiva. Do iterado seguinte em diante, o passo irrestrito de Newton cabe dentro da bola de região de confiança com $\tau = 0$, de modo que o método transforma-se suavemente no método de Newton e converge quadraticamente para o mínimo $(0, \pi)$ com $f = -1$. Seis iterações bastam; a :numref:`fig_mdl-opt-trust-region-saddle` contrasta ambas as trajetórias.

<!--en:e65c793e-->
![Método de Newton e método de região de confiança a partir de $(0.5,0.3)$ em $\tfrac12 x^2 + \cos y$, em que a hessiana é $\mathrm{diag}(1,-0.96)$. (a) O modelo quadrático local forma uma superfície de sela: o passo de Newton move-se para seu ponto estacionário, ao passo que minimizar o modelo na bola de raio $\Delta = 0.5$ segue a direção de curvatura negativa afastando-se da sela. (b) O método de Newton converge quadraticamente para o ponto de sela $(0,0)$ com $f = 1$, enquanto o método de região de confiança (mostrado com seu raio inicial) alcança o mínimo $(0,\pi)$ com $f = -1$ em seis passos à medida que seu raio se expande por $0.5, 1, 2$.](../img/mdl-opt-trust-region-saddle.svg)

<!--en:03fa4ae5-->
Resolver exatamente o subproblema de região de confiança exige fatorar $\mathbf{B}_k + \tau\mathbf{I}$ para cada valor candidato de $\tau$. Implementações em larga escala, em vez disso, resolvem-no aproximadamente usando produtos hessiana–vetor, cada um custando aproximadamente o mesmo que uma única avaliação de gradiente (veja a :numref:`sec_mdl-matrix-calculus-autodiff`). Mesmo com essa aceleração, nem o BFGS nem os métodos de região de confiança substituem a descida de gradiente estocástica em problemas grandes e ruidosos de aprendizado profundo.

<!--en:9d50f73c-->
O ponto de sela de $\tfrac12 x^2 + \cos y$ já derrubou dois otimizadores: a descida de gradiente estagnou nele ao partir da reta $y = 0$, e o método de Newton correu direto para ele a partir de uma inicialização genérica. Uma região de confiança escapa, mas apenas conferindo cada modelo local contra a verdadeira função objetivo. Existe, contudo, uma grande classe de funções na qual nenhuma dessas precauções é necessária: funções sem pontos de sela, sem bacias espúrias e nas quais todo ponto estacionário é um mínimo global. Identificar essas funções é o tema da :numref:`sec_mdl-convexity`.

<!--en:30ac03ff-->
## Resumo

<!--en:0300390b-->
O método de Newton minimiza um modelo quadrático local de $f$ a cada iterado. Ele resolve qualquer quadrática definida positiva em um único passo, independentemente do número de condicionamento, e perto de um minimizador com hessiana definida positiva e Lipschitz-contínua eleva o erro ao quadrado a cada iteração. Essa velocidade traz dois obstáculos: cada passo exige $O(d^2)$ de memória e $O(d^3)$ operações, muito além do que uma rede neural comporta, e o passo irrestrito é atraído para pontos de sela com a mesma intensidade com que vai para mínimos. O BFGS evita segundas derivadas explícitas reconstruindo a hessiana inversa a partir de diferenças passadas de passos e gradientes, recuperando-a por completo em $d$ passos em uma quadrática $d$-dimensional. Os métodos de região de confiança tornam seguro o uso de qualquer modelo quadrático ao confinar cada passo a uma bola, comparar as reduções prevista e real em $f$ e expandir ou encolher a bola conforme o resultado.

<!--en:2294243a-->
## Exercícios

<!--en:0cf47e1b-->
1. **Reparametrização e precondicionamento.** Seja $\mathbf{T}$ uma matriz invertível e defina $h(\mathbf{y}) = f(\mathbf{T}\mathbf{y})$, de modo que $\mathbf{x} = \mathbf{T}\mathbf{y}$ é uma mudança de coordenadas.
    1. Expresse $\nabla h$ e $\nabla^2 h$ em termos das derivadas de $f$. Mostre que os iterados de Newton da :eqref:`eq_mdl-opt-newton-step` para $h$, iniciados em $\mathbf{y}_0 = \mathbf{T}^{-1}\mathbf{x}_0$, satisfazem $\mathbf{y}_k = \mathbf{T}^{-1}\mathbf{x}_k$, em que $\mathbf{x}_k$ são os iterados de Newton para $f$.
    1. Execute a descida de gradiente com passo $\eta$ em $h$ e mapeie cada iterado de volta por $\mathbf{x}_k = \mathbf{T}\mathbf{y}_k$. Mostre que os iterados mapeados seguem $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\, \mathbf{P}^{-1} \nabla f(\mathbf{x}_k)$ para uma matriz definida positiva $\mathbf{P}$, e determine $\mathbf{P}$. Pelo Exercício :exref:`ex_mdl-gradient-based-optimization-show-that-is-de`b, essa direção é a de descida mais íngreme na norma $\|\cdot\|_{\mathbf{P}}$. Quanto vale $\|\mathbf{x}\|_{\mathbf{P}}$ nas coordenadas $\mathbf{y}$?
    1. Para $f(\mathbf{x}) = \tfrac12\mathbf{x}^\top \mathbf{A}\,\mathbf{x}$ com $\mathbf{A} = \mathrm{diag}(1, 1000)$, a quadrática com $\kappa = 1000$ da subseção sobre Newton, encontre uma matriz diagonal $\mathbf{T}$ para a qual a descida de gradiente em $h$ com $\eta = 1$ alcance o minimizador em um passo. O que a construção de tal $\mathbf{T}$ exige para uma matriz definida positiva geral $\mathbf{A}$?
   :exlabel:`ex_mdl-gradient-based-optimization-newton-show-that-any`

<!--en:69a8e86d-->
1. [code] **BFGS em uma quadrática.** ● Seja $f(\mathbf{x}) = \tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x} - \mathbf{b}^\top\mathbf{x}$ com $\mathbf{A}$ definida positiva, e execute o BFGS da :eqref:`eq_mdl-opt-bfgs` com buscas lineares exatas a partir de $\mathbf{M}_0 = \mathbf{I}$.
    1. Mostre que uma busca linear exata ao longo de $\mathbf{p}_k$ fornece $\nabla f(\mathbf{x}_{k+1})^\top\mathbf{p}_k = 0$ e que $\mathbf{y}_k = \mathbf{A}\mathbf{s}_k$.
    1. Demonstre a propriedade hereditária: se $\mathbf{M}_k\mathbf{y}_j = \mathbf{s}_j$ para todo $j < k$ e os passos $\mathbf{s}_0, \ldots, \mathbf{s}_{k-1}$, $\mathbf{s}_k$ são $\mathbf{A}$-conjugados, então $\mathbf{M}_{k+1}\mathbf{y}_j = \mathbf{s}_j$ para todo $j \le k$. (Dica: $\mathbf{s}_j^\top\mathbf{y}_k = \mathbf{s}_j^\top\mathbf{A}\mathbf{s}_k = 0$ para $j < k$.) Conclua que após $d$ passos linearmente independentes vale $\mathbf{M}_d\mathbf{A} = \mathbf{I}$.
    1. Execute o laço de BFGS do texto em $d = 6$ dimensões, em uma quadrática rotacionada aleatoriamente com autovalores de $1$ a $1000$. Imprima $\max_{j \le k}\|\mathbf{M}_{k+1}\mathbf{y}_j - \mathbf{s}_j\|$ após cada passo e confirme que ele permanece no nível de arredondamento e que $\mathbf{M}_6 = \mathbf{A}^{-1}$. Quão distante do minimizador está a descida de gradiente em seu melhor passo fixo após os mesmos seis gradientes?
    1. A atualização simétrica de posto um $\mathbf{M}_{k+1} = \mathbf{M}_k + \frac{(\mathbf{s} - \mathbf{M}_k\mathbf{y})(\mathbf{s} - \mathbf{M}_k\mathbf{y})^\top}{(\mathbf{s} - \mathbf{M}_k\mathbf{y})^\top\mathbf{y}}$ também satisfaz a equação da secante. Mostre por meio de um exemplo de $2 \times 2$ que ela não precisa permanecer definida positiva mesmo quando $\mathbf{y}^\top\mathbf{s} > 0$, e indique qual das duas verificações do texto falha para ela.
   :exlabel:`ex_mdl-gradient-based-optimization-bfgs-quadratic`

<!--en:d83e27a0-->
1. [code] **Região de confiança em um ponto de sela.** ● Considere o modelo $m(\mathbf{p}) = \mathbf{g}^\top\mathbf{p} + \tfrac12\mathbf{p}^\top\mathbf{B}\mathbf{p}$ com $\mathbf{B} = \mathrm{diag}(1, -1)$ e $\mathbf{g} = (\tfrac12, -\tfrac{3}{10})$.
    1. Mostre que $m$ é ilimitada inferiormente em $\mathbb{R}^2$ e que o ponto de Newton $-\mathbf{B}^{-1}\mathbf{g} = (-\tfrac12, -\tfrac{3}{10})$ é um ponto de sela de $m$, não um mínimo.
    1. Demonstre que as condições da proposição do subproblema são suficientes: se $(\mathbf{B} + \tau\mathbf{I})\mathbf{p} = -\mathbf{g}$ com $\tau \ge 0$, $\mathbf{B} + \tau\mathbf{I} \succeq \mathbf{0}$ e $\tau(\Delta - \|\mathbf{p}\|) = 0$, então todo $\|\mathbf{q}\| \le \Delta$ satisfaz $m(\mathbf{q}) \ge m(\mathbf{p}) + \tfrac{\tau}{2}(\|\mathbf{p}\|^2 - \|\mathbf{q}\|^2) \ge m(\mathbf{p})$. (Dica: expanda $m(\mathbf{q}) - m(\mathbf{p})$ em torno de $\mathbf{p}$ e use $\mathbf{g} = -(\mathbf{B} + \tau\mathbf{I})\mathbf{p}$.)
    1. Para $\Delta = \tfrac12$, determine $\tau \ge 1$ por bisseção em $\|(\mathbf{B} + \tau\mathbf{I})^{-1}\mathbf{g}\| = \Delta$ (a resposta é $\tau \approx 1.65$, $\mathbf{p} \approx (-0.19, 0.46)$) e verifique que o passo aumenta a coordenada de curvatura negativa, enquanto o passo de Newton a diminui.
    1. Substitua $\mathbf{g}$ por $(\tfrac12, 0)$. Mostre que $\|(\mathbf{B} + \tau\mathbf{I})^{-1}\mathbf{g}\| = \tfrac12/(1 + \tau) \le \tfrac14$ para todo $\tau > 1$, de modo que a equação na fronteira não tem solução com $\tau > 1$. Encontre diretamente os minimizadores na bola (eles têm $\tau = 1$ e $p_2 = \pm\sqrt{\Delta^2 - p_1^2}$) e explique em uma frase o que a bola faz com uma direção de curvatura negativa que o gradiente não enxerga.
   :exlabel:`ex_mdl-gradient-based-optimization-trust-region-saddle`

<!--en:72a34797-->
[Discussões](https://d2l.discourse.group/t/36879)

<!--en:171a968a-->
Métodos de Curvatura: Newton, Quase-Newton e Regiões de Confiança<br>**passo de Newton · invariância afim · convergência quadrática · BFGS · subproblema de região de confiança**

<!--en:3cdc8bb0-->
::: {.slide title="Respeitando a Curvatura vs. Modelando a Curvatura"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:2d402d5c-->
Em $f(\mathbf{x}) = \tfrac12(x_1^2 + 1000\,x_2^2)$ a partir de $(1, 1)$, modelar a curvatura transforma a contagem de iterações:

<!--en:46a3c113-->
- **Descida de gradiente ($6{,}908$ passos):** usa um único teto escalar $L = 1000$, de modo que o eixo íngreme limita $\eta < 2/L$ enquanto o eixo plano rasteja.

<!--en:0db2f273-->
- **Momento da bola pesada ($315$ passos):** usa $\mu = 1, L = 1000$ para equalizar o decaimento dos modos em $\sqrt{\kappa}$.

<!--en:ead6e19d-->
- **Método de Newton ($1$ passo):** usa a hessiana completa $\nabla^2 f = \mathrm{diag}(1, 1000)$ para reescalonar cada coordenada por sua curvatura exata.

<!--en:b06b5fe4-->
::: {.slide title="O Modelo de Taylor de Segunda Ordem e o Passo de Newton"}

<!--en:e5b15e13-->
[Método de Newton]{.kicker}

<!--en:073b4e08-->
O **método de Newton** minimiza a aproximação quadrática local de Taylor $m_k(\mathbf{p})$ em torno de $\mathbf{x}_k$:

<!--en:8e8c69f3-->
- **Mínimo único da tigela:** quando $\nabla^2 f(\mathbf{x}_k) \succ \mathbf{0}$, impor $\nabla m_k(\mathbf{p}) = \mathbf{0}$ produz $\mathbf{x}_{k+1} = \mathbf{x}_k - (\nabla^2 f(\mathbf{x}_k))^{-1}\nabla f(\mathbf{x}_k)$.

<!--en:166bbdf5-->
- **Passo unitário natural:** a hessiana inversa ajusta automaticamente tanto a direção quanto as unidades físicas do passo ($\eta = 1$).

<!--en:e55b00e6-->
::: {.slide title="Descida Mais Íngreme Precondicionada e Geometria"}

<!--en:e5b15e13-2-->
[Método de Newton]{.kicker}

<!--en:0e7a74c4-->
Para qualquer precondicionador simétrico definido positivo $\mathbf{P} \succ \mathbf{0}$, o passo $\mathbf{d} = -\mathbf{P}^{-1}\nabla f(\mathbf{x})$ é a descida mais íngreme na norma de Mahalanobis $\|\mathbf{d}\|_{\mathbf{P}} = \sqrt{\mathbf{d}^\top \mathbf{P}\mathbf{d}}$:

<!--en:40cefbac-->
- **Unifica famílias de otimização:** $\mathbf{P} = \mathbf{I}$ recupera a GD; $\mathbf{P}$ diagonal fornece AdaGrad/Adam; $\mathbf{P} = \nabla^2 f(\mathbf{x}_k)$ fornece o método de Newton.

<!--en:a8ecd584-->
::: {.slide title="Invariância Afim Elimina o Número de Condicionamento"}

<!--en:e5b15e13-3-->
[Método de Newton]{.kicker}

<!--en:40d8837e-->
Sob qualquer mudança invertível de coordenadas $\mathbf{x} = \mathbf{T}\mathbf{y}$ com $h(\mathbf{y}) = f(\mathbf{T}\mathbf{y})$, o gradiente e a hessiana transformam-se como $\nabla h = \mathbf{T}^\top \nabla f$ e $\nabla^2 h = \mathbf{T}^\top \nabla^2 f\,\mathbf{T}$, de modo que:

<!--en:92314ebd-->
- **Invariância completa a $\kappa$:** como $\mathbf{T} = \mathbf{A}^{-1/2}$ leva qualquer vale quadrático alongado $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ em uma esfera isotrópica ($\kappa = 1$), a trajetória de Newton é completamente insensível ao número de condicionamento.

<!--en:0fe5252c-->
::: {.slide title="Convergência Quadrática Local: Decomposição do Erro"}

<!--en:92320639-->
[Demonstração de Convergência]{.kicker}

<!--en:ff9d50c3-->
Perto de um minimizador não quadrático $\mathbf{x}^\star$ em que $\nabla f(\mathbf{x}^\star) = \mathbf{0}$, quão rapidamente o erro $\mathbf{e}_k = \mathbf{x}_k - \mathbf{x}^\star$ encolhe?

<!--en:7b2701b3-->
- **Passo 1: expressar o novo erro via a hessiana em $\mathbf{x}_k$:** subtraia $\mathbf{x}^\star$ da atualização de Newton e coloque $(\nabla^2 f_k)^{-1}$ em evidência:
  $$\mathbf{e}_{k+1} = \mathbf{e}_k - (\nabla^2 f_k)^{-1}\mathbf{g}_k = (\nabla^2 f_k)^{-1}\Big[\nabla^2 f_k\,\mathbf{e}_k - \big(\nabla f(\mathbf{x}_k) - \nabla f(\mathbf{x}^\star)\big)\Big]$$

<!--en:ea1e47b4-->
- **Passo 2: aplicar o teorema fundamental do cálculo:** escreva a diferença de gradientes como uma integral da hessiana ao longo do segmento $\mathbf{x}^\star + t\mathbf{e}_k$:
  $$\nabla f(\mathbf{x}_k) - \nabla f(\mathbf{x}^\star) = \int_0^1 \nabla^2 f(\mathbf{x}^\star + t\mathbf{e}_k)\,\mathbf{e}_k\,dt$$

<!--en:0d5d7ed3-->
- **Passo 3: combinar dentro da integral:** o resíduo entre colchetes é $\int_0^1 \big[\nabla^2 f(\mathbf{x}_k) - \nabla^2 f(\mathbf{x}^\star + t\mathbf{e}_k)\big]\mathbf{e}_k\,dt$.

<!--en:dd09816c-->
::: {.slide title="Convergência Quadrática Local: Dobrando os Dígitos"}

<!--en:92320639-2-->
[Demonstração de Convergência]{.kicker}

<!--en:8b88cef0-->
Quando $\nabla^2 f(\mathbf{x}) \succeq \mu\mathbf{I}$ e $\nabla^2 f$ é $L_2$-Lipschitz perto de $\mathbf{x}^\star$, o resíduo integral vale no máximo $\tfrac{L_2}{2}\|\mathbf{e}_k\|^2$:

<!--en:d82b1cf1-->
- **Dobrando dígitos exatos:** assim que o erro reescalonado satisfaz $\frac{L_2}{2\mu}\|\mathbf{e}_k\| < 10^{-1}$, cada passo de Newton eleva o erro ao quadrado ($10^{-1} \to 10^{-2} \to 10^{-4} \to 10^{-8} \to 10^{-16}$).

<!--en:6597604e-->
- **Newton amortecido:** longe de $\mathbf{x}^\star$, o retrocesso de Armijo ao longo de $\mathbf{p}_k$ garante descida e aceita automaticamente $\alpha_k = 1$ perto de $\mathbf{x}^\star$.

<!--en:d6437345-->
::: {.slide title="Método de Newton em Vales e na Perda Logística"}

<!--en:63718f6d-->
[Verificação Empírica]{.kicker}

<!--en:0451e1a4-->
Testamos o método de Newton na quadrática $\mathrm{diag}(1, 1000)$ com $\kappa = 1000$ e na regressão logística regularizada com $\ell_2$ ($n = 200$ exemplos, $d = 5$ pesos, $\nu = 0.1$):

<!--en:09fd8e35-->
- No vale com $\kappa = 1000$, $1$ passo de Newton substitui $6{,}908$ passos de descida de gradiente.

<!--en:df6d91a3-->
- Na perda logística não quadrática, $\|\nabla f\|$ eleva-se ao quadrado a cada passo ($10^{-1}$ $\to$ $10^{-2}$ $\to$ $10^{-3}$ $\to$ $10^{-6}$ $\to$ $10^{-11}$ $\to$ $10^{-17}$), igualando $4{,}000$ passos de descida de gradiente em $6$ sistemas lineares.

<!--en:9313d397-->
::: {.slide title="Por Que o Newton Exato Falha na Escala do Aprendizado Profundo"}

<!--en:bd602953-->
[Custo Computacional]{.kicker}

<!--en:fe17f1b1-->
- **Memória quadrática e custo cúbico:** armazenar $\nabla^2 f(\mathbf{x}_k)$ custa $O(d^2)$ de memória e resolver $(\nabla^2 f_k)\mathbf{p}_k = -\mathbf{g}_k$ custa $O(d^3)$ FLOPs por passo.

<!--en:99761b6d-->
- **Barreira de escala:** viável para uma camada linear com $d = 10^4$ ($400\text{ MB}$), mas uma ConvNet/ViT com $d = 10^8$ exige $40\text{ PB}$ e um LLM com $d = 10^{11}$ exige $10^{33}\text{ FLOPs}$.

<!--en:f41441c1-->
- **Solução:** atualizações quase-Newton de memória limitada (L-BFGS) e precondicionadores diagonais ou de Kronecker.

<!--en:4c7e7f6a-->
::: {.slide title="Atração por Pontos de Sela em Superfícies Não Convexas"}

<!--en:4585c242-->
[Armadilhas Não Convexas]{.kicker}

<!--en:c1828f25-->
Como Newton salta para $\nabla m_k(\mathbf{p}) = \mathbf{0}$, ele é atraído para pontos de sela e máximos sempre que $\nabla^2 f$ possui autovalores negativos:

<!--en:9852ee79-->
- **Passo na contramão:** em $f(x,y) = \tfrac12 x^2 + \cos y$ no ponto $(0.5, 0.3)$, dividir $-\sin y$ por $f_{yy} = -\cos y < 0$ inverte o sinal da atualização e puxa Newton encosta acima para o ponto de sela $(0, 0)$.

<!--en:89279411-->
::: {.slide title="Newton vs. Descida de Gradiente Perto de um Ponto de Sela"}

<!--en:4585c242-2-->
[Armadilhas Não Convexas]{.kicker}

<!--en:561ee039-->
Iniciar ambos os métodos em $(0.5, 0.3)$ na função $f(x, y) = \tfrac12 x^2 + \cos y$ mostra como um modelo local mais rico pode convergir para um ponto estacionário pior:

<!--en:a6534960-->
O método de Newton é puxado para o ponto de sela $(0, 0)$ com $f = 1$ em três passos, ao passo que a descida de gradiente ($\eta = 1$) segue o gradiente negativo encosta abaixo até o mínimo global $(0, \pi)$ com $f = -1$.

<!--en:96f4d0c5-->
::: {.slide title="Inferindo a Curvatura a Partir de Gradientes: Regra da Secante"}

<!--en:0666593d-->
[Métodos Quase-Newton]{.kicker}

<!--en:8d95ab26-->
Em 1D, o **método da secante** estima $f''(x_k)$ a partir dos dois últimos gradientes:

<!--en:5edd0033-->
- **Convergência superlinear:** os erros obedecem a $e_{k+1} \approx C e_k e_{k-1}$, multiplicando os dígitos exatos pela razão áurea $\approx 1.618$ por passo usando apenas primeiras derivadas.

<!--en:cc0e7763-->
::: {.slide title="A Equação da Secante Multivariada e o BFGS"}

<!--en:0666593d-2-->
[Métodos Quase-Newton]{.kicker}

<!--en:bd38ed44-->
Em $d$ dimensões, um **método quase-Newton** mantém uma aproximação simétrica definida positiva $\mathbf{M}_k \approx (\nabla^2 f(\mathbf{x}_k))^{-1}$ e a atualiza a partir do passo observado e da diferença de gradientes:

<!--en:d1377c59-->
- **A equação da secante:** em uma quadrática $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$, $\mathbf{y}_k = \mathbf{A}\mathbf{s}_k$, logo exigimos que $\mathbf{M}_{k+1}$ leve $\mathbf{y}_k$ de volta a $\mathbf{s}_k$:
  $$\mathbf{M}_{k+1}\,\mathbf{y}_k = \mathbf{s}_k$$

<!--en:b4415e0d-->
- **A atualização BFGS:** como $d$ equações não determinam de modo único uma matriz simétrica de $d \times d$, o **BFGS** seleciona a matriz simétrica mais próxima de $\mathbf{M}_k$ (em uma norma de Frobenius ponderada) que satisfaz $\mathbf{M}_{k+1}\mathbf{y}_k = \mathbf{s}_k$:
  $$\mathbf{M}_{k+1} = \big(\mathbf{I} - \gamma_k\mathbf{s}_k\mathbf{y}_k^\top\big)\,\mathbf{M}_k\,\big(\mathbf{I} - \gamma_k\mathbf{y}_k\mathbf{s}_k^\top\big) + \gamma_k\mathbf{s}_k\mathbf{s}_k^\top, \qquad \gamma_k = \frac{1}{\mathbf{y}_k^\top \mathbf{s}_k}$$

<!--en:03b83d92-->
::: {.slide title="Como o BFGS Preserva a Definição Positiva"}

<!--en:0666593d-3-->
[Métodos Quase-Newton]{.kicker}

<!--en:d7345a7e-->
Com $\mathbf{w} = (\mathbf{I} - \gamma_k\mathbf{y}_k\mathbf{s}_k^\top)\mathbf{z}$ e $\gamma_k = 1/(\mathbf{y}_k^\top\mathbf{s}_k)$, a forma quadrática do BFGS é:

<!--en:cd00b45e-->
- **Apagar e gravar:** $(\mathbf{I} - \gamma_k\mathbf{y}_k\mathbf{s}_k^\top)$ anula $\mathbf{y}_k$, e $+\gamma_k\mathbf{s}_k\mathbf{s}_k^\top$ grava $\mathbf{M}_{k+1}\mathbf{y}_k = \mathbf{s}_k$.

<!--en:b9af28c9-->
- **Condição de curvatura:** sempre que $\mathbf{M}_k \succ \mathbf{0}$ e $\mathbf{y}_k^\top\mathbf{s}_k > 0$ (garantido pela busca linear de Wolfe), tem-se a garantia de que $\mathbf{M}_{k+1} \succ \mathbf{0}$.

<!--en:fd7c2ef7-->
::: {.slide title="O BFGS Recupera a Hessiana Inversa Exata em d Passos"}

<!--en:0666593d-4-->
[Métodos Quase-Newton]{.kicker}

<!--en:cc93c9a1-->
Em $\mathbf{A} = \mathrm{diag}(1, 10)$ a partir de $(1, 1)$ com $\mathbf{M}_0 = \mathbf{I}$ e busca linear exata, o BFGS sonda a direção íngreme no passo 1 e recupera $\mathbf{A}^{-1} = \mathrm{diag}(1, 0.1)$ de forma exata no passo $d = 2$:

<!--en:85c20af9-->
- **L-BFGS para $d$ grande:** armazenar uma matriz densa $\mathbf{M}_k$ de $d \times d$ ainda custa $O(d^2)$ de memória. O **L-BFGS** guarda apenas os $m$ pares mais recentes $\{(\mathbf{s}_j, \mathbf{y}_j)\}$, aplicando $\mathbf{M}_k\mathbf{g}_k$ em tempo e memória $O(md)$ — ideal para problemas determinísticos, embora vulnerável ao ruído de minilote em $\mathbf{y}_k$.

<!--en:7ec0f921-->
::: {.slide title="Métodos de Região de Confiança: Limitando o Raio do Modelo"}

<!--en:7e615035-->
[Regiões de Confiança]{.kicker}

<!--en:780aac47-->
O método de Newton correu para o ponto de sela de $\tfrac12 x^2 + \cos y$ porque confiou em sua aproximação local de Taylor em todo $\mathbb{R}^d$. Um **método de região de confiança** preserva o modelo quadrático completo, incluindo direções de curvatura negativa, mas restringe o passo $\mathbf{p}$ a uma bola de raio $\Delta_k$:

<!--en:64d48c32-->
- **Sempre bem posto:** como a bola fechada $\{\mathbf{p} : \|\mathbf{p}\| \le \Delta_k\}$ é compacta e $m_k$ é contínua, sempre existe um minimizador global do subproblema, mesmo quando $\mathbf{B}_k = \nabla^2 f(\mathbf{x}_k)$ é indefinida ou definida negativa.

<!--en:7321c6b9-->
- **Escapando de pontos de sela:** ao longo de qualquer autovetor de $\mathbf{B}_k$ com autovalor negativo, o modelo quadrático curva-se para baixo, de modo que minimizar $m_k$ dentro da bola empurra automaticamente $\mathbf{p}$ até a fronteira $\|\mathbf{p}\| = \Delta_k$, afastando-se do ponto de sela.

<!--en:1c175282-->
::: {.slide title="Condições de Otimalidade para a Bola de Região de Confiança"}

<!--en:7e615035-2-->
[Regiões de Confiança]{.kicker}

<!--en:f761d83d-->
Um vetor $\|\mathbf{p}\| \le \Delta$ minimiza globalmente $m_k(\mathbf{p})$ dentro da bola se e somente se existe $\tau \ge 0$ satisfazendo:

<!--en:e254b72c-->
- **Interior ($\tau = 0$):** quando $\mathbf{B} \succ \mathbf{0}$ e $\|\mathbf{B}^{-1}\mathbf{g}\| \le \Delta$, dê o passo puro de Newton.

<!--en:88b4d0f1-->
- **Fronteira ($\tau > -\lambda_{\min}(\mathbf{B})$):** desloca todos os autovalores para cima até que $\mathbf{B} + \tau\mathbf{I} \succ \mathbf{0}$ e $\|(\mathbf{B} + \tau\mathbf{I})^{-1}\mathbf{g}\| = \Delta$, invertendo as direções de curvatura negativa para escapar de pontos de sela.

<!--en:2b44a7b4-->
::: {.slide title="Escapando de um Ponto de Sela com Região de Confiança"}

<!--en:7e615035-3-->
[Regiões de Confiança]{.kicker}

<!--en:8d156676-->
Resolvamos à mão o subproblema de região de confiança em $\mathbf{x}_0 = (0.5, 0.3)$ para $f(x,y) = \tfrac12 x^2 + \cos y$ com raio $\Delta = 0.5$:

<!--en:d5e5b3dc-->
- **Derivadas locais:** $\mathbf{g} = (0.5, -0.296)$ e $\mathbf{B} = \mathrm{diag}(1, -0.955)$.

<!--en:f8fa9537-->
- **Limiar de positividade:** exigir $\mathbf{B} + \tau\mathbf{I} = \mathrm{diag}(1 + \tau,\, \tau - 0.955) \succeq \mathbf{0}$ força $\tau \ge 0.955 > 0$, de modo que o passo deve ficar sobre a fronteira $\|\mathbf{p}\| = 0.5$.

<!--en:80912560-->
- **Sistema na fronteira:** resolva $(1 + \tau)p_1 = -0.5$ e $(\tau - 0.955)p_2 = 0.296$ sujeito a $p_1^2 + p_2^2 = 0.25$:
  $$\tau \approx 1.60, \qquad \mathbf{p} \approx (-0.19,\, +0.46), \qquad \mathbf{x}_1 = \mathbf{x}_0 + \mathbf{p} \approx (0.31,\, 0.76)$$

<!--en:72787237-->
- **Comparação com Newton:** o passo irrestrito de Newton foi para $(-0.5, -0.31)$ *em direção* ao ponto de sela $(0, 0)$, ao passo que a matriz deslocada $(\mathbf{B} + \tau\mathbf{I}) \succ \mathbf{0}$ inverte o sinal de $p_2$ e caminha *para longe* da sela, reduzindo $f$ de $1.080$ para $0.771$.

<!--en:d23d7de4-->
::: {.slide title="Controle Adaptativo do Raio via Razão de Concordância"}

<!--en:7e615035-4-->
[Regiões de Confiança]{.kicker}

<!--en:1124b561-->
Após calcular o passo candidato $\mathbf{p}_k$, o algoritmo compara a redução real da perda com a redução prevista pelo modelo quadrático:

<!--en:01c8610b-->
- Quando $r_k > 0.75$ na fronteira, $\Delta_k$ dobra ($0.5 \to 1 \to 2$); assim que o passo de Newton cabe dentro da bola ($k \ge 3$), $\tau = 0$ e o método torna-se Newton puro, alcançando $(0, \pi)$ em $6$ passos.

<!--en:be2f2547-->
::: {.slide title="Comparando Trajetórias: Newton vs. Região de Confiança"}

<!--en:7e615035-5-->
[Regiões de Confiança]{.kicker}

<!--en:ce0b7a3d-->
- **Painel (a): superfície local de sela:** em $(0.5, 0.3)$, o modelo quadrático $m_0(\mathbf{p})$ é uma sela hiperbólica. Newton puro salta para seu ponto estacionário na origem, enquanto minimizar $m_0$ dentro da bola $\|\mathbf{p}\| \le 0.5$ segue o eixo $y$, que se curva para baixo.

<!--en:fc66f655-->
- **Painel (b): trajetória global:** a região de confiança escapa da região indefinida em dois passos, expande $\Delta$, dá passos puros de Newton ($\tau = 0$) do quarto passo em diante e converge quadraticamente para o mínimo global $(0, \pi)$.

<!--en:a4e42d60-->
::: {.slide title="Teste de Conceitos: Curvatura, Custo e Amortecimento"}

<!--en:26a317d8-->
[Teste de Conceitos]{.kicker}

<!--en:ab3740d8-->
Teste sua compreensão dos métodos de segunda ordem e quase-Newton:

<!--en:e7825b8e-->
1. Suponha que o método de Newton tenha entrado em sua bacia de convergência quadrática com erro reescalonado $\frac{L_2}{2\mu}\|\mathbf{e}_k\| = 10^{-1}$. Quantos passos de Newton são necessários para atingir $10^{-8}$, em comparação com a descida de gradiente em $\kappa = 10^3$?

<!--en:2a2faf18-->
2. Em um subproblema de região de confiança com $\mathbf{B} = \mathrm{diag}(1, 4)$, $\mathbf{g} = (1, 4)$ e raio $\Delta = 2$, quais são o multiplicador ótimo $\tau$ e o passo $\mathbf{p}$?

<!--en:1358f6eb-->
3. Por que o BFGS exige a condição de curvatura $\mathbf{y}_k^\top \mathbf{s}_k > 0$?

<!--en:a1c61764-->
**Respostas:** **(1) 3 passos de Newton:** o erro reescalonado eleva-se ao quadrado a cada passo ($10^{-1}$ $\to$ $10^{-2}$ $\to$ $10^{-4}$ $\to$ $10^{-8}$). A descida de gradiente em $\kappa = 10^3$ precisa de $\approx 1{,}150$ passos por dígito, ou cerca de **$8{,}050$ passos** para sete dígitos. **(2) $\tau = 0$ e $\mathbf{p} = (-1, -1)$:** aqui $\mathbf{B} \succ \mathbf{0}$ e o passo irrestrito de Newton $-\mathbf{B}^{-1}\mathbf{g} = (-1, -1)$ tem norma $\sqrt{2} \approx 1.414 < \Delta = 2$, cabendo estritamente dentro da bola. **(3) Para manter $\mathbf{M}_{k+1} \succ \mathbf{0}$:** na forma quadrática $\mathbf{z}^\top\mathbf{M}_{k+1}\mathbf{z} = \mathbf{w}^\top\mathbf{M}_k\mathbf{w} + (\mathbf{s}_k^\top\mathbf{z})^2 / (\mathbf{y}_k^\top\mathbf{s}_k)$, a definição positiva é preservada se e somente se $\mathbf{y}_k^\top\mathbf{s}_k > 0$.

<!--en:9526d5ca-->
::: {.slide title="Resumo: Métodos de Segunda Ordem e de Curvatura"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:250c6568-->
| Método | Passo / subproblema | Taxa de convergência | Memória e custo por passo | Papel e limitação em aprendizado profundo |

<!--en:92089457-->
| **Newton puro** | $\mathbf{p}_k = -(\nabla^2 f_k)^{-1}\mathbf{g}_k$ | Quadrática ($\|\mathbf{e}_{k+1}\| \le \frac{L_2}{2\mu}\|\mathbf{e}_k\|^2$), invariante afim | $O(d^2)$ memória, $O(d^3)$ resolução | Proibitivo para $d$ grande; atraído para pontos de sela |

<!--en:18679a90-->
| **Newton amortecido** | $\mathbf{x}_k + \alpha_k \mathbf{p}_k$ via busca linear de Armijo | Descida global quando $\nabla^2 f_k \succ \mathbf{0}$; quadrática local ($\alpha_k = 1$) | $O(d^2)$ memória, $O(d^3)$ resolução | Evita ultrapassagens longe de $\mathbf{x}^\star$, mas exige $\nabla^2 f_k \succ \mathbf{0}$ |

<!--en:052258c2-->
| **BFGS / L-BFGS** | Atualização de posto 2 resolvendo $\mathbf{M}_{k+1}\mathbf{y}_k = \mathbf{s}_k$ | Superlinear ($d$ passos em quadrática $d$-D) | BFGS: $O(d^2)$; L-BFGS: $O(md)$ | Padrão para ajustes determinísticos de escala média; sensível a ruído de minilote |

<!--en:f6373c9a-->
| **Região de confiança** | $\min_{\|\mathbf{p}\| \le \Delta_k} m_k(\mathbf{p})$ $\iff$ $(\mathbf{B}_k + \tau\mathbf{I})\mathbf{p} = -\mathbf{g}_k$ | Escapa de selas com curvatura negativa; quadrática local | Resolução do subproblema por passo | Motivou o amortecimento espectral ($\mathbf{B} + \tau\mathbf{I}$) em precondicionadores de 2ª ordem |
