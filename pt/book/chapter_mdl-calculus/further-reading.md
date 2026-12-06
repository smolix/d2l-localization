<!--en:7902ddfd-->
# Leitura Complementar

<!--en:d2ffd1d7-->
Ao longo deste capítulo, demonstramos nossos principais resultados sob hipóteses limpas que a prática do aprendizado profundo rotineiramente flexibiliza: uma rede ReLU está repleta de quinas agudas, uma fita de modo reverso pode facilmente ultrapassar a memória da GPU e uma integral em mil dimensões não pode ser colocada em uma grade. As breves notas abaixo resumem o que acontece quando essas hipóteses deixam de valer, seguidas por uma lista selecionada de livros-texto, cursos e tutoriais que cobrem o material central do capítulo. Dois tópicos têm impacto direto no treinamento cotidiano e merecem ser lidos primeiro: campos conservativos, que explicam em que sentido a retropropagação através de quinas continua válida, e checkpointing recursivo, que mantém a memória sob controle em computações longas. Nada mais no livro depende desta seção.

<!--en:6b973d86-->
## Derivadas em Quinas

<!--en:aff6a25c-->
### Campos Conservativos

<!--en:358b97f6-->
Como ilustra a :numref:`sec_mdl-single_variable_calculus`, adotar a convenção padrão $\mathrm{ReLU}'(0)=0$ leva a uma curiosa anomalia: se escrevermos a função identidade como $\mathrm{ReLU}(x)-\mathrm{ReLU}(-x)=x$, a retropropagação retorna inclinação $0$ em $x=0$, um número que não é nem a derivada verdadeira nem sequer um subgradiente válido de $x$. Subdiferenciais clássicos não conseguem explicar esse comportamento, porque suas regras da soma e da cadeia valem apenas como inclusões de conjuntos assim que as funções constituintes deixam de ser convexas. Para fechar essa lacuna, :citet:`Bolte.Pauwels.2021` introduzem *campos conservativos*, generalizações multívocas da derivada que obedecem à regra da cadeia por construção e coincidem com o gradiente ordinário em toda parte fora de um conjunto de medida nula. A retropropagação com qualquer escolha fixa de inclinação em cada quina sempre retorna um elemento de tal campo. E por que o conjunto excepcional de quinas é inofensivamente pequeno? Pelo teorema de Rademacher :cite:`Rademacher.1919`, toda função de Lipschitz em $\mathbb R^n$ é diferenciável em quase toda parte, de modo que as quinas da perda de uma rede ReLU ocupam um conjunto de medida nula.

<!--en:303b85df-->
O mesmo trabalho resolve a questão prática de saber se a descida de gradiente estocástica guiada por esses valores de retropropagação ainda converge. Para perdas construídas a partir de camadas padrão de redes neurais, supondo iterados limitados e as condições usuais sobre tamanhos de passo e ruído de gradiente, os iterados convergem para o conjunto de pontos críticos nos quais o campo conservativo contém o zero. Essa garantia vale em aritmética exata, ao passo que, em ponto flutuante de precisão finita, os iterados de fato caem exatamente sobre quinas. A :numref:`sec_mdl-single_variable_calculus` relata com que frequência isso ocorre em três precisões numéricas, conforme medido por :citet:`Bertoin.Bolte.Gerchinovitz.ea.2021` e corrigido em sua errata de 2023, mostrando quão pouco a escolha de $\mathrm{ReLU}'(0)$ acaba afetando o treinamento.

<!--en:6e481674-->
### Métodos de Subgradiente

<!--en:862dfc2d-->
A otimização suave apoia-se no lema da descida, que garante que um pequeno passo na direção oposta ao gradiente reduz a função objetivo. Funções não suaves quebram essa garantia: no mínimo de $|x|$, o subgradiente válido $\tfrac12$ na verdade aponta ladeira acima, como mostrado na :numref:`sec_mdl-single_variable_calculus`. Notavelmente, o método do subgradiente converge mesmo assim, porque sua análise acompanha a distância euclidiana até um minimizador em vez do próprio valor da função objetivo. Com tamanhos de passo decrescentes que satisfazem $\sum_t\eta_t=\infty$ e $\sum_t\eta_t^2<\infty$, o melhor valor da função objetivo observado até então converge para o mínimo. Obter a taxa ótima de convergência exige um cronograma diferente: para uma função convexa cujos subgradientes têm norma no máximo $G$, partindo à distância $R$ de um minimizador, um tamanho de passo constante $R/(G\sqrt T)$ leva o melhor dentre $T$ iterados para dentro de $RG/\sqrt T$ do mínimo. Quando a dimensão excede $T$, nenhum método baseado exclusivamente em subgradientes pode melhorar essa taxa por mais do que um fator constante :cite:`Nesterov.2018`. Para um desenvolvimento sistemático do cálculo subdiferencial, incluindo condições exatas sob as quais a regra da soma vale com igualdade, veja :citet:`Rockafellar.1970`.

<!--en:44bd0467-->
## Derivadas de Aplicações Vetoriais e Matriciais

<!--en:f29c7da0-->
### O Teorema do Valor Médio para Aplicações com Valores Vetoriais

<!--en:4a2725c0-->
Em uma dimensão, o teorema do valor médio da :numref:`sec_mdl-single_variable_calculus` garante um ponto intermediário $\xi$ tal que $f(b)-f(a)=f'(\xi)(b-a)$. É tentador supor que a mesma igualdade valha para curvas com valores vetoriais $\boldsymbol\gamma:\mathbb R\to\mathbb R^n$, mas ela falha completamente. Tome o círculo unitário $\boldsymbol\gamma(t)=(\cos t,\sin t)$: após uma volta completa em $t=2\pi$, a curva retorna ao ponto inicial de modo que $\boldsymbol\gamma(2\pi)-\boldsymbol\gamma(0)=\mathbf 0$, mas a velocidade $\boldsymbol\gamma'(\xi)$ tem comprimento unitário e nunca é $\mathbf 0$ para nenhum $\xi$. O que sobrevive em dimensões superiores é apenas a *desigualdade do valor médio*, $\|\boldsymbol\gamma(b)-\boldsymbol\gamma(a)\|\le\sup_\xi\|\boldsymbol\gamma'(\xi)\|\,|b-a|$ (Teorema 5.19 de :citet:`Rudin.1976`). Felizmente, as cotas de Taylor na :numref:`sec_mdl-multivariable_calculus` nunca precisam de uma versão vetorial do teorema, pois restringem uma perda escalar a um segmento de reta, onde o teorema ordinário de uma variável se aplica diretamente.

<!--en:9d2f8415-->
### Jacobianas de Aplicações com Valores Matriciais

<!--en:792c9e0f-->
Na :numref:`sec_mdl-matrix-calculus`, diferenciamos perdas escalares, de modo que cada gradiente tem convenientemente a mesma forma que sua variável matricial. Quando diferenciamos uma função com valores matriciais em relação a uma entrada matricial, porém, a derivada completa torna-se um array de quatro índices. Uma maneira padrão de manter a álgebra linear e familiar consiste em achatar ambas as matrizes com o operador de empilhamento por colunas $\operatorname{vec}$, transformando o tensor de quatro índices em uma matriz jacobiana ordinária. Sob esse achatamento, uma diferencial matricial $d\mathbf F=\mathbf A\,d\mathbf X\,\mathbf B$ torna-se $d\operatorname{vec}\mathbf F=(\mathbf B^\top\otimes\mathbf A)\,d\operatorname{vec}\mathbf X$, e a regra da cadeia simplesmente multiplica produtos de Kronecker. :citet:`Giles.2008b` fornece um catálogo prático de regras de diferenciação direta e reversa para produtos matriciais, inversas, determinantes e decomposições matriciais padrão.

<!--en:0a27cc09-->
## Diferenciação Automática

<!--en:e876fc98-->
### Acumulação Ótima de Jacobianas

<!--en:e9f3b586-->
Como mostra a :numref:`sec_mdl-matrix-calculus`, simplesmente alterar a ordem em que multiplicamos uma cadeia de jacobianas pode mudar o custo computacional por aproximadamente um fator igual à largura da camada. Para uma cadeia linear de $K$ fatores, encontrar a parentetização mais barata é o problema clássico de multiplicação de cadeia de matrizes, que a programação dinâmica resolve em tempo $O(K^3)$. Um grafo computacional geral com ramificações e conexões de salto abre um espaço muito maior de ordens de eliminação: cada nó intermediário pode ser eliminado multiplicando-se as derivadas parciais em suas arestas de entrada e de saída, em qualquer sequência. Encontrar a ordem de eliminação com o menor número de multiplicações revela-se NP-completo :cite:`Naumann.2008`. Por isso, os frameworks de aprendizado profundo não tentam otimizar globalmente a ordem de eliminação; em vez disso, oferecem o modo direto, o modo reverso e suas composições, deixando a escolha do modo para o usuário. :citet:`Griewank.Walther.2008` desenvolvem a eliminação de vértices, arestas e faces em total generalidade e revisam as heurísticas usadas por compiladores de derivadas.

<!--en:a06624e4-->
### Checkpointing Recursivo

<!--en:094675ad-->
O esquema de checkpointing em um único nível na :numref:`sec_mdl-matrix-calculus-autodiff` reduz o pico de memória de ativações para $T/s+s$ estados armazenados, atingindo $2\sqrt T$ no tamanho ótimo de bloco $s$ ao custo de uma passagem direta extra :cite:`Chen.Xu.Zhang.ea.2016`. Para sequências muito longas ou solucionadores iterativos desenrolados, mesmo memória $O(\sqrt T)$ pode ser excessiva. Aplicar a mesma ideia recursivamente dentro de cada segmento recalculado reduz a memória até $O(\log T)$ exigindo recálculo $O(T\log T)$ :cite:`Griewank.1992`. Quando todos os passos têm o mesmo custo, o cronograma binomial de checkpointing de Griewank é comprovadamente ótimo para qualquer orçamento fixo de memória :cite:`Griewank.Walther.2008`. Na prática, utilitários de checkpointing implementam um nível de checkpointing por bloco marcado.

<!--en:17f669c1-->
O PyTorch fornece `torch.utils.checkpoint`.

<!--en:27148441-->
O TensorFlow fornece `tf.recompute_grad`.

<!--en:9ff8db7f-->
O JAX fornece `jax.checkpoint`; aninhar esses blocos permite construir manualmente um cronograma recursivo.

<!--en:ddd1af4b-->
### Modo de Taylor

<!--en:73310c4e-->
Calcular uma derivada direcional de ordem $k$ aninhando $k$ vezes a diferenciação automática em modo direto é um desperdício, pois cada aninhamento dobra o estado e carrega $2^k$ componentes por valor. O *modo de Taylor* evita essa explosão exponencial substituindo números duais por séries de potências truncadas $a_0+a_1\varepsilon+\cdots+a_k\varepsilon^k$ sujeitas a $\varepsilon^{k+1}=0$. Cada operação elementar propaga todos os $k+1$ coeficientes em uma única passagem: a multiplicação faz a convolução das duas sequências de coeficientes em $O(k^2)$ operações, e funções transcendentais como $\exp$, $\log$ e $\sin$ decorrem de recorrências com o mesmo custo $O(k^2)$ :cite:`Griewank.Walther.2008`. O exercício sobre o cálculo de segundas derivadas em uma única passagem direta na :numref:`sec_mdl-matrix-calculus-autodiff` corresponde ao caso $k=2$.

<!--en:1ffe76e6-->
`jax.experimental.jet` implementa o modo de Taylor para ordem arbitrária $k$.

<!--en:d48bdc26-->
### Gradientes Diretos

<!--en:40b1e987-->
A diferenciação em modo reverso exige armazenar uma fita de valores intermediários, ao passo que o modo direto evita a fita, mas exige uma passagem por parâmetro de entrada. :citet:`Baydin.Pearlmutter.Syme.ea.2022` contornam ambos os custos executando uma única passagem direta ao longo de uma tangente gaussiana aleatória $\mathbf v\sim\mathcal N(\mathbf 0,\mathbf I)$ e tomando $(\nabla\ell^\top\mathbf v)\,\mathbf v$ como estimativa estocástica do gradiente. Como $\mathbb{E}[\mathbf v\mathbf v^\top]=\mathbf I$, a estimativa é não viesada e, para $n$ parâmetros, seu erro quadrático médio é $(n+1)\|\nabla\ell\|^2$. A fita na memória desaparece completamente, mas a contrapartida é severa: o erro típico de estimação é cerca de $\sqrt n$ vezes a norma do gradiente verdadeiro, o que é administrável em modelos pequenos, mas proibitivo nas escalas das redes neurais modernas.

<!--en:3484711e-->
## Integração

<!--en:76ccb530-->
### A Integral de Lebesgue

<!--en:3afd9d00-->
A integral de Riemann particiona o domínio em intervalos, uma estratégia que colapsa em funções fortemente descontínuas: como mostrado na :numref:`sec_mdl-integral_calculus`, a função indicadora dos números racionais possui somas pontilhadas que nunca se estabilizam, e nem mesmo um limite pontual de funções integráveis à Riemann precisa permanecer integrável à Riemann. A ideia central de Lebesgue é fatiar a imagem em vez do domínio: medir o tamanho do conjunto em que $f$ supera cada nível de altura e somar essas medidas. Conjuntos de medida nula, como os números racionais ou a semirreta $\theta=0$ em coordenadas polares, não contribuem com absolutamente nada, de modo que a indicadora dos racionais integra-se de forma limpa para $0$. Tanto a :numref:`sec_mdl-integral_calculus` quanto a :numref:`sec_mdl-expectation-gradients` invocam sem demonstração três teoremas fundamentais dessa teoria: Fubini–Tonelli, a mudança de variáveis $n$-dimensional e a diferenciação sob o sinal de integral sobre um domínio infinito. Todos os três apoiam-se nos teoremas da convergência monótona e da convergência dominada, que especificam quando um limite pode ser trocado com uma integral: se $f_k\to f$ pontualmente e $|f_k|\le g$ para uma única função integrável $g$, então $\int f_k\to\int f$ :cite:`Folland.1999`.

<!--en:aa9afb07-->
### Quase-Monte Carlo

<!--en:380436fc-->
Na :numref:`subsec_mdl-monte-carlo`, comparamos uma grade de segunda ordem, cujo erro decai como $N^{-2/d}$, com a integração de Monte Carlo, cujo erro decai como $N^{-1/2}$ independentemente da dimensão. Amostras puramente aleatórias, contudo, inevitavelmente deixam aglomerados acidentais e lacunas vazias. Conjuntos de pontos de *baixa discrepância* (como sequências de Sobol, sequências de Halton e regras de reticulado) são construídos para preencher o cubo unitário de modo muito mais uniforme, alcançando erro $O(N^{-1}(\log N)^d)$ para integrandos de variação limitada (no sentido de Hardy e Krause). Tomada puramente como garantia de pior caso, essa cota inspira cautela: ignorando constantes, ela só cai abaixo de $N^{-1/2}$ após vários milhares de pontos para $d=2$ e após $10^{15}$ pontos para $d=5$. Na prática, o método de quase-Monte Carlo ainda assim supera frequentemente o Monte Carlo ordinário mesmo em altas dimensões, geralmente porque integrandos reais dependem sobretudo de um pequeno número de coordenadas efetivas por vez. Como um conjunto determinístico de pontos não oferece barra de erro intrínseca, o *quase-Monte Carlo aleatorizado* desloca ou embaralha aleatoriamente os pontos para que réplicas independentes forneçam uma estimativa não viesada da variância. :citet:`Owen.2013` aborda métodos tanto determinísticos quanto aleatorizados nos Capítulos 15–17.

<!--en:26a4906a-->
### Estimadores de Gradiente Além da Função Escore e da Trajetória

<!--en:aca1b809-->
Na :numref:`sec_mdl-expectation-gradients`, deduzimos os estimadores pela função escore e por trajetória (pathwise) e reduzimos a variância do estimador pela função escore usando um baseline constante. Variáveis de controle mais sofisticadas exploram a estrutura do próprio modelo: o REBAR :cite:`Tucker.Mnih.Maddison.ea.2017` subtrai o gradiente por trajetória de uma relaxação contínua do estimador pela função escore e soma de volta sua esperança analítica, reduzindo a variância enquanto mantém o estimador não viesado para variáveis aleatórias discretas. As próprias relaxações contínuas, como Gumbel-softmax :cite:`Jang.Gu.Poole.2017,Maddison.Mnih.Teh.2017` e estimadores diretos (straight-through) :cite:`Bengio.Leonard.Courville.2013`, oferecem baixa variância ao custo de introduzir viés em relação à função objetivo discreta original. Uma terceira abordagem, as *derivadas a valores em medidas*, expressa a derivada de uma densidade de probabilidade como uma diferença escalonada entre duas densidades e estima o gradiente amostrando de ambas. :citet:`Mohamed.Rosca.Figurnov.ea.2020` reúnem as três famílias em um único arcabouço e explicitam as condições sob as quais cada uma se aplica.

<!--en:5fd245f8-->
## Livros, Cursos e Tutoriais

<!--en:f3e47eb0-->
**Livros**

<!--en:68dc8bfa-->
- [Mathematics for Machine Learning](https://mml-book.github.io/) de Deisenroth, Faisal e Ong: o Capítulo 5 (“Vector Calculus”) cobre gradientes, jacobianas e a regra da cadeia para aprendizado de máquina (:numref:`sec_mdl-single_variable_calculus` e :numref:`sec_mdl-multivariable_calculus`).

<!--en:22f58cb0-->
- [Calculus](https://ocw.mit.edu/courses/res-18-001-calculus-fall-2023/) de Gilbert Strang (MIT OpenCourseWare): livro-texto gratuito cujos capítulos sobre integrais, o teorema fundamental e integrais múltiplas acompanham a :numref:`sec_mdl-integral_calculus`.

<!--en:04840500-->
- [The Matrix Cookbook](https://archive.org/details/imm3274) de Petersen e Pedersen: tabela de referência de identidades de derivadas matriciais útil para conferir resultados deduzidos pelo método diferencial (:numref:`sec_mdl-matrix-calculus`).

<!--en:b4291163-->
- [Evaluating Derivatives: Principles and Techniques of Algorithmic Differentiation](https://epubs.siam.org/doi/book/10.1137/1.9780898717761) de Griewank e Walther, e [The Art of Differentiating Computer Programs](https://epubs.siam.org/doi/book/10.1137/1.9781611972078) de Naumann: as monografias de referência sobre os modos direto e reverso, VJPs e JVPs, checkpointing e compiladores de derivadas (:numref:`sec_mdl-matrix-calculus-autodiff`).

<!--en:6eeb657c-->
**Cursos e Tutoriais**

<!--en:0fa7dd2a-->
- [Essence of Calculus](https://www.3blue1brown.com/topics/calculus) de 3Blue1Brown, [Single Variable Calculus (18.01SC)](https://ocw.mit.edu/courses/18-01sc-single-variable-calculus-fall-2010/) e [Multivariable Calculus (18.02SC)](https://ocw.mit.edu/courses/18-02sc-multivariable-calculus-fall-2010/) no MIT OpenCourseWare.

<!--en:fc48b701-->
- [Matrix Calculus for Machine Learning and Beyond (18.S096)](https://ocw.mit.edu/courses/18-s096-matrix-calculus-for-machine-learning-and-beyond-january-iap-2023/) de Edelman e Johnson (MIT OCW), [The Matrix Calculus You Need For Deep Learning](https://explained.ai/matrix-calculus/) de Parr e Howard, e [matrixcalculus.org](https://www.matrixcalculus.org/) de Laue, Mitterreiter e Giesen.

<!--en:8c4697b5-->
- [Calculus on Computational Graphs: Backpropagation](https://colah.github.io/posts/2015-08-Backprop/) de Christopher Olah, [Automatic Differentiation in Machine Learning: a Survey](https://www.jmlr.org/papers/volume18/17-468/17-468.pdf) de Baydin et al., [The Autodiff Cookbook](https://docs.jax.dev/en/latest/notebooks/autodiff_cookbook.html) e [Autodidax](https://docs.jax.dev/en/latest/autodidax.html) na documentação do JAX (:numref:`sec_mdl-matrix-calculus-autodiff`), e [Monte Carlo Gradient Estimation in Machine Learning](https://jmlr.org/papers/v21/19-346.html) de Mohamed et al. para o estimador pela função escore (REINFORCE), reparametrização por trajetória e redução de variância com variáveis de controle (:numref:`sec_mdl-expectation-gradients`).

<!--en:9b6632a7-->
[Discussões](https://d2l.discourse.group/t/36858)
