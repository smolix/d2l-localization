<!--en:7902ddfd-->
# Leitura Complementar

<!--en:02430e52-->
Esta seção aponta para além do capítulo, e seus tópicos não têm todos a mesma urgência. Cinco deles incidem diretamente sobre o treinamento de redes neurais, por isso os colocamos primeiro em suas respectivas seções: o limiar da estabilidade, a média de iterados, a interpolação, a matriz de Fisher e os métodos de ponto de sela. Os demais tópicos vêm da otimização clássica e da análise numérica, seguidos por livros-texto gerais, cursos e artigos de revisão; a :numref:`sec_optimization-further-reading` examina o lado prático do treinamento. Nada mais no livro depende desta seção, portanto sinta-se à vontade para consultá-la seletivamente.

<!--en:7edc1d9b-->
## Métodos de Gradiente

<!--en:192ccab0-->
### Autoestabilização no Limiar da Estabilidade

<!--en:15ea91fa-->
Quando você treina uma rede neural com descida de gradiente em lote completo, algo surpreendente acontece: a nitidez da perda (o maior autovalor de sua hessiana) sobe até o limite de estabilidade $2/\eta$ e passa a oscilar logo em torno dele em vez de divergir :cite:`Cohen.Kaur.Li.ea.2021`. O modelo quadrático na :numref:`subsec_mdl-edge-of-stability` explica a primeira metade desse comportamento, mostrando por que o principal automodo cresce assim que a nitidez cruza $2/\eta$, mas um modelo puramente quadrático prevê divergência ilimitada e não consegue explicar o que puxa a nitidez de volta para baixo. :citet:`Damian.Nichani.Lee.2023` resolvem o enigma mantendo apenas mais um termo na expansão de Taylor: o termo cúbico ao longo do principal autovetor. Assim que oscilações se acumulam nessa direção, esse acoplamento cúbico empurra o iterado contra o gradiente da própria nitidez. Isso reduz a nitidez de volta para baixo de $2/\eta$, deixando a oscilação amortecer até que o ciclo se repita. Sem o termo cúbico, a oscilação simplesmente cresceria sem controle.

<!--en:949ee687-->
### Polinômios Ótimos e Gradientes Conjugados

<!--en:17086891-->
Considere minimizar uma quadrática $f = \tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ cujos autovalores estão em $[\mu, L]$ e cujo minimizador é $\mathbf{0}$. Qualquer método de primeira ordem cujo $k$-ésimo passo permaneça no subespaço gerado pelos gradientes vistos até então produz um iterado da forma $\mathbf{x}_k = p_k(\mathbf{A})\mathbf{x}_0$, em que $p_k$ é um polinômio de grau no máximo $k$ satisfazendo $p_k(0) = 1$. Visto dessa maneira, projetar um método rápido de gradiente em quadráticas equivale a escolher um polinômio que seja o menor possível em todo o intervalo $[\mu, L]$. O polinômio que atinge o menor máximo em todo o intervalo é um polinômio de Chebyshev reescalonado, cujo valor de pico é $2\rho^k/(1 + \rho^{2k}) \approx 2\rho^k$, exatamente com o mesmo fator de contração $\rho = (\sqrt\kappa - 1)/(\sqrt\kappa + 1)$ que apareceu no método da bola pesada (na :numref:`subsec_mdl-momentum-acceleration`). Quando a dimensão $d$ é grande em comparação com $k$, os autovalores podem se espalhar por todo o intervalo, de modo que nenhum método dessa família consegue superar essa taxa de pior caso. O método dos gradientes conjugados vai ainda melhor na prática: a cada passo ele encontra automaticamente o polinômio que minimiza $f$ para a matriz *real* $\mathbf{A}$ e o ponto inicial $\mathbf{x}_0$, sem nunca precisar conhecer $\mu$ ou $L$, e em aritmética exata termina após no máximo $d$ passos. :citet:`Nocedal.Wright.2006` (cap. 5) deduzem tanto o método padrão quanto sua variante precondicionada.

<!--en:35b51398-->
### Taxas Certificadas por Programas Semidefinidos

<!--en:085b6ec1-->
Demonstrar taxas justas de convergência à mão é notoriamente delicado. Nossa demonstração manual na :numref:`subsec_mdl-convergence-rates` forneceu um fator de contração por passo de $1 - \mu/L$, ao passo que a seção citou o fator exato $(1 - \mu/L)^2$, que reduz pela metade o número necessário de passos. Essa cota mais justa vem de uma técnica chamada *estimação de desempenho*. Em vez de procurar à mão um truque algébrico engenhoso, :citet:`Drori.Teboulle.2014` formulam o desempenho de pior caso de um algoritmo sobre todas as funções convexas $L$-suaves como um problema de otimização sobre a matriz de Gram (a tabela de todos os produtos internos entre pares) de seus iterados e gradientes. Limitar esse problema leva a um pequeno programa semidefinido, cuja solução dual produz literalmente uma demonstração verificável por humanos. :citet:`Taylor.Hendrickx.Glineur.2018` obtêm o fator ao quadrado exatamente dessa maneira. Adotando uma perspectiva de teoria de controle, :citet:`Lessard.Recht.Packard.2016` tratam o gradiente como uma não linearidade desconhecida dentro de um sistema dinâmico linear restrito apenas por $\mu$ e $L$, certificando taxas de convergência com um programa semidefinido cujo tamanho permanece fixo independentemente do número de passos. Notavelmente, o mesmo maquinário também revela contraexemplos: foi assim que descobriram a função na qual o método da bola pesada deixa de convergir (na :numref:`subsec_mdl-momentum-acceleration`).

<!--en:eaaf3ff2-->
## Métodos Estocásticos e Adaptativos

<!--en:3b625f59-->
### Calculando a Média com Passo Constante

<!--en:34a54772-->
Como vimos na :numref:`subsec_mdl-stochastic-gradients`, o SGD com passo constante estabiliza-se em um piso de ruído proporcional ao tamanho de passo $\eta$. Reduzir $\eta$ ao longo do tempo elimina esse piso, mas também desacelera o progresso final e torna o cronograma sensível ao ajuste. Tirar a média dos iterados oferece uma saída mais limpa: os iterados individuais continuam saltando em torno do mínimo, enquanto sua média móvel cancela o ruído de média zero. :citet:`Polyak.Juditsky.1992` mostram que tirar a média de iterados obtidos com tamanhos de passo que decaem mais devagar do que $1/k$ atinge a covariância assintoticamente ótima. Para mínimos quadrados, :citet:`Bach.Moulines.2013` dão um passo além e mostram que um tamanho de passo *constante* já é suficiente: o iterado médio atinge erro de ordem $1/n$ após $n$ exemplos, mesmo sem convexidade forte.

<!--en:d7549745-->
### Interpolação

<!--en:1535d3a4-->
A otimização estocástica clássica supõe que exemplos individuais de treinamento puxam os parâmetros em direções conflitantes no ótimo, criando um piso inevitável de ruído. Redes neurais modernas sobreparametrizadas operam com frequência em um regime muito diferente: quando um modelo ajusta exatamente cada exemplo de treinamento, todos os gradientes por exemplo se anulam no minimizador. O piso de ruído então desaparece e, em uma perda fortemente convexa, o SGD com passo constante converge linearmente sem nenhuma redução de variância (na :numref:`sec_mdl-variance-reduction`). :citet:`Ma.Bassily.Belkin.2018` analisam esse regime de interpolação para mínimos quadrados e identificam o tamanho crítico de lote além do qual minilotes maiores deixam de acelerar o treinamento; curiosamente, esse limiar é governado pela razão entre a curvatura por exemplo e a curvatura em lote completo, e não pelo ruído do gradiente. Sob uma *condição de crescimento forte* relacionada, na qual a variância do gradiente encolhe proporcionalmente à norma quadrática do gradiente completo, o SGD pode até ser acelerado para igualar as taxas com momento :cite:`Vaswani.Bach.Schmidt.2019`.

<!--en:dda69add-->
### A Matriz de Fisher e a Matriz de Gauss–Newton

<!--en:a1e581a9-->
Aproximações de segunda ordem como o K-FAC (na :numref:`subsec_mdl-preconditioning-ladder`) buscam aproximar a matriz de informação de Fisher $\mathbf{F} = \mathbb{E}[\nabla\log p\,\nabla\log p^\top]$, em que o valor esperado amostra rótulos da própria distribuição preditiva do modelo :cite:`Amari.1998,Martens.Grosse.2015`. Para perdas padrão como a entropia cruzada com softmax e o erro quadrático, $\mathbf{F}$ coincide com a matriz de Gauss–Newton $\mathbf{J}^\top\mathbf{H}_{\mathrm{out}}\mathbf{J}$, em que $\mathbf{H}_{\mathrm{out}}$ é a hessiana da perda em relação à saída da rede. De forma mais geral, essa identidade vale sempre que a saída da rede parametriza o parâmetro natural de uma verossimilhança da família exponencial (na :numref:`sec_mdl-exponential-family`). Uma armadilha comum na prática é substituir pela Fisher *empírica*, que calcula a média do mesmo produto externo sobre os rótulos reais do conjunto de dados em vez de amostrar do modelo. Ela é mais barata de calcular e muitas vezes aparece rotulada como “Fisher” em bases de código, mas em geral não é igual nem à verdadeira matriz de Fisher nem à matriz de Gauss–Newton :cite:`Martens.2020`.

<!--en:afea960d-->
### Descida por Espelho

<!--en:e4c6580f-->
Na visão métrica do AdaGrad (na :numref:`subsec_mdl-per-coordinate`), os comprimentos dos passos são medidos em uma norma euclidiana quadrática. Essa geometria se ajusta a espaços irrestritos como $\mathbb{R}^d$, nos quais todas as direções parecem iguais, mas é inadequada no simplex de probabilidade, onde as coordenadas devem permanecer não negativas e somar um, e atualizações multiplicativas são muito mais naturais. A descida por espelho (mirror descent) adapta a geometria da descida de gradiente substituindo a distância quadrática $\tfrac12\|\mathbf{x} - \mathbf{y}\|^2$ na forma proximal do passo de gradiente por uma divergência de Bregman $D_\phi(\mathbf{x}, \mathbf{y}) = \phi(\mathbf{x}) - \phi(\mathbf{y}) - \nabla\phi(\mathbf{y})^\top(\mathbf{x} - \mathbf{y})$ :cite:`Nemirovski.Yudin.1983,Beck.Teboulle.2003`. Escolher $\phi$ como a entropia negativa transforma a atualização na regra de gradiente exponenciado $x_i \leftarrow x_i e^{-\eta g_i} / \sum_j x_j e^{-\eta g_j}$. Quando os gradientes são limitados coordenada a coordenada, essa escolha melhora o arrependimento definido na :numref:`subsec_mdl-per-coordinate` sobre o simplex $d$-dimensional da escala $\sqrt{d}$ da descida de gradiente projetada para uma escala muito mais suave de $\sqrt{\log d}$.

<!--en:6cf784ca-->
## Restrições e Dualidade

<!--en:ee84a291-->
### Métodos de Ponto de Sela

<!--en:4952e533-->
Os pontos de sela que encontramos na dualidade lagrangiana (na :numref:`subsec_mdl-strong-duality`) também surgem diretamente como os equilíbrios de jogos de dois jogadores, incluindo o treinamento de GANs (na :numref:`sec_basic_gan`). Infelizmente, a estratégia ingênua de descida de gradiente simultânea em um jogador e subida de gradiente no outro comporta-se mal: no jogo bilinear simples $xy$, ela espirala para fora a partir do ponto de sela para qualquer tamanho de passo positivo (Exercício :exref:`ex_mdl-lagrangian-duality-descent-ascent`). O método do extragradiente rompe essa espiral olhando à frente: ele dá um passo de teste, avalia o gradiente nesse ponto avançado e aplica esse gradiente a partir do iterado original. Em problemas convexo–côncavos com gradientes de Lipschitz, seus iterados médios convergem à taxa $O(1/k)$ :cite:`Nemirovski.2004`. Métodos otimistas alcançam efeito estabilizador semelhante pela metade do custo de gradiente reutilizando o gradiente do passo anterior como substituto barato para o gradiente de teste, uma ideia que :citet:`Daskalakis.Ilyas.Syrgkanis.ea.2018` aplicam com sucesso para estabilizar o treinamento de GANs.

<!--en:abb5d03e-->
### Classes de Problemas e Métodos de Pontos Interiores

<!--en:f31a59a4-->
Os problemas duais que resolvemos à mão na :numref:`subsec_mdl-worked-duals` são programas quadráticos, que se situam dentro de uma hierarquia aninhada padrão de classes de otimização convexa: programas lineares, programas quadráticos, programas de cone de segunda ordem e programas semidefinidos. Métodos modernos de pontos interiores resolvem todas essas classes com alta precisão em tempo polinomial. Em vez de lidar diretamente com as desigualdades $g_i(\mathbf{x}) \le 0$, eles somam uma barreira logarítmica suave $-\tfrac1s\sum_i \log(-g_i(\mathbf{x}))$ à função objetivo e acompanham os minimizadores irrestritos à medida que $s$ cresce, traçando o *caminho central* rumo à fronteira. Em cada ponto ao longo desse caminho, as quantidades $-1/(s\,g_i(\mathbf{x}))$ formam automaticamente multiplicadores dual-viáveis, certificando uma lacuna de dualidade de $m/s$ para $m$ restrições. Isso fornece uma versão automatizada dos certificados de otimalidade que construímos à mão na :numref:`sec_mdl-lagrangian-duality` :cite:`Boyd.Vandenberghe.2004,Nesterov.2018`.

<!--en:26a2b22f-->
### Divisão de Operadores e ADMM

<!--en:e35817f6-->
Os passos de gradiente proximal da :numref:`subsec_mdl-proximal-operators` lidam com uma perda suave somada a uma única penalidade não suave simples. Muitos problemas estruturados têm, em vez disso, a forma composta $\min_{\mathbf{x}} f(\mathbf{x}) + h(\mathbf{A}\mathbf{x})$, em que ambos os termos são convexos e possivelmente não suaves; seu dual de Fenchel é $\max_{\mathbf{y}} -f^*(-\mathbf{A}^\top\mathbf{y}) - h^*(\mathbf{y})$ :cite:`Rockafellar.1970`. Para desacoplar os dois termos de modo que cada um possa ser tratado separadamente, introduzimos uma variável auxiliar $\mathbf{z} = \mathbf{A}\mathbf{x}$ e somamos uma penalidade quadrática $\tfrac{\tau}{2}\|\mathbf{A}\mathbf{x} - \mathbf{z}\|^2$ ao lagrangiano. Minimizar alternadamente sobre $\mathbf{x}$, depois sobre $\mathbf{z}$ (o que se reduz a um passo proximal em $h$) e, por fim, dar um passo de subida dual em $\mathbf{y}$ fornece o método de multiplicadores de direções alternadas (ADMM), que converge para todo $\tau > 0$. :citet:`Boyd.Parikh.Chu.ea.2011` mostram como essa divisão distribui naturalmente grandes problemas de otimização entre máquinas, e :citet:`Parikh.Boyd.2014` apresentam um catálogo prático de operadores proximais em forma fechada para regularizadores e restrições comuns.

<!--en:a5d96aa1-->
### O Método de Frank–Wolfe

<!--en:023bffd4-->
A descida de gradiente projetada exige projetar sobre o conjunto de restrições a cada iteração. Isso é imediato para uma caixa ou uma bola $\ell_2$, mas em uma bola de norma nuclear (matrizes cujos valores singulares somam no máximo um limite dado) uma única projeção custa uma SVD completa. O método de Frank–Wolfe :cite:`Frank.Wolfe.1956` evita totalmente a projeção minimizando, em vez disso, uma aproximação linear da função objetivo sobre o conjunto de restrições: ele encontra $\mathbf{s}_k = \operatorname{argmin}_{\mathbf{s} \in C} \nabla f(\mathbf{x}_k)^\top\mathbf{s}$ e forma uma combinação convexa $\mathbf{x}_{k+1} = (1 - \gamma_k)\mathbf{x}_k + \gamma_k\mathbf{s}_k$ com tamanho de passo $\gamma_k = 2/(k + 2)$. Na bola de norma nuclear, esse subproblema linear precisa apenas do principal par de vetores singulares do gradiente, e no simplex de probabilidade ele se reduz a encontrar a única menor coordenada. O método converge à taxa $O(LD^2/k)$ em um conjunto de diâmetro $D$ e, como bônus, a quantidade $\nabla f(\mathbf{x}_k)^\top(\mathbf{x}_k - \mathbf{s}_k)$ fornece uma cota superior para $f(\mathbf{x}_k) - f^\star$ em cada passo sem cálculo adicional :cite:`Jaggi.2013`.

<!--en:a567f2b2-->
## Ponto Flutuante

<!--en:ae19a077-->
### Análise Probabilística de Erros de Arredondamento

<!--en:0c9c491c-->
As cotas de pior caso para somatórios na :numref:`subsec_mdl-catastrophic-cancellation` crescem linearmente como $nu$ quando $n$ termos são somados em sequência, mas os erros de arredondamento medidos na prática costumam ser muito menores. A razão é que a análise de pior caso supõe que cada erro individual de arredondamento empurra na mesma direção adversária. :citet:`Higham.Mary.2019` modelam, em vez disso, os erros individuais de arredondamento como variáveis aleatórias independentes de média zero e demonstram cotas de ordem $\sqrt{n}\,u$ válidas com alta probabilidade, coincidindo com o cancelamento de passeio aleatório tipicamente observado em experimentos. Tão importante quanto isso, a análise esclarece quando o comportamento otimista $\sqrt{n}\,u$ deixa de valer: sempre que os erros de arredondamento são fortemente correlacionados, como na soma de $10^7$ cópias de $0.1$ daquela subseção, em que longas sequências de adições arredondam todas na mesma direção.

<!--en:8f03209a-->
### Fatores de Crescimento e Refinamento Iterativo

<!--en:9bbef36c-->
Na :numref:`subsec_mdl-conditioning-revisited`, observamos que a fatoração LU com pivoteamento parcial é reversamente estável na prática. A rigor, seu erro reverso é limitado por um polinômio de baixo grau em $n$ vezes $\rho_n u$, em que o *fator de crescimento* $\rho_n$ mede a razão entre o maior elemento intermediário criado durante a eliminação e o maior elemento de $\mathbf{A}$. No pior caso, a famosa matriz patológica de Wilkinson leva $\rho_n$ até $2^{n-1}$. Ainda assim, para quase toda matriz encontrada em cálculos reais, $\rho_n$ permanece modesto e, se você precisar de uma garantia inabalável, a fatoração QR elimina por completo o crescimento exponencial por cerca do dobro do custo aritmético :cite:`Higham.2002,Trefethen.Bau.1997`. Para recuperar alta precisão sem pagar por precisão dupla em toda parte, o refinamento iterativo em precisão mista fatora $\mathbf{A}$ de forma barata em fp32, avalia o resíduo em fp64 e resolve para obter uma correção usando os fatores de baixa precisão; o exercício final da :numref:`sec_mdl-numerical-stability-conditioning` determina quão mal condicionada $\mathbf{A}$ pode ficar antes que esse laço básico estagne. Usar os fatores de baixa precisão como precondicionador dentro do GMRES, um resolvedor iterativo para sistemas lineares gerais, estende o refinamento em precisão mista a matrizes com condicionamento muito mais severo :cite:`Carson.Higham.2018`.

<!--en:06ac78b6-->
## Recursos Gerais de Otimização

<!--en:f3e47eb0-->
**Livros**

<!--en:416818bc-->
- [Convex Optimization — Boyd & Vandenberghe](https://web.stanford.edu/~boyd/cvxbook/): conjuntos e funções convexas, dualidade e métodos de pontos interiores, com [PDF](https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf) gratuito; a referência para a :numref:`sec_mdl-convexity`, a :numref:`sec_mdl-constrained-optimization-duality` e a :numref:`sec_mdl-lagrangian-duality`.

<!--en:3bf8eea1-->
- [Numerical Optimization — Nocedal & Wright (2nd ed., Springer)](https://doi.org/10.1007/978-0-387-40065-5): busca linear, regiões de confiança, métodos quase-Newton e de gradientes conjugados e otimização restrita, com maior profundidade do que na :numref:`sec_mdl-gradient-based-optimization`, na :numref:`sec_mdl-curvature-methods` e na :numref:`sec_mdl-constrained-optimization-duality`.

<!--en:520d06d2-->
- [Lectures on Convex Optimization — Nesterov (2nd ed., Springer)](https://doi.org/10.1007/978-3-319-91578-4): cotas de complexidade e métodos acelerados de primeira ordem, com as demonstrações gerais citadas pela :numref:`sec_mdl-gradient-based-optimization` e pela :numref:`sec_mdl-convexity`.

<!--en:27dd5000-->
- [Optimization for Data Analysis — Wright & Recht (Cambridge, 2022)](https://www.cambridge.org/core/books/optimization-for-data-analysis/C02C3708905D236AA354D1CE1739A6A2): métodos de gradiente, acelerados, estocásticos e por coordenadas para análise de dados, um complemento da :numref:`sec_mdl-gradient-based-optimization` até a :numref:`sec_mdl-adaptive-stochastic-methods`.

<!--en:59b32a2b-->
- [Accuracy and Stability of Numerical Algorithms — Higham (2nd ed., SIAM)](https://doi.org/10.1137/1.9780898718027): análise de erros de arredondamento, somatórios e o condicionamento de sistemas lineares e mínimos quadrados (na :numref:`sec_mdl-numerical-stability-conditioning`).

<!--en:83560036-->
- [Mathematics for Machine Learning — Deisenroth, Faisal & Ong](https://mml-book.github.io/): um capítulo gratuito e autocontido sobre descida de gradiente, otimização restrita e convexidade.

<!--en:b3edb95b-->
**Cursos e Videoaulas**

<!--en:f47090d9-->
- [Stanford EE364a: Convex Optimization I — Boyd](https://web.stanford.edu/class/ee364a/): slides, listas de exercícios e software para o livro de Boyd & Vandenberghe, com [videoaulas de 2023](https://www.youtube.com/playlist?list=PLoROMvodv4rMJqxxviPa4AmDClvcbHi6h) (veja a :numref:`sec_mdl-convexity` e a :numref:`sec_mdl-lagrangian-duality`).

<!--en:f78d1b4d-->
- [CMU 10-725: Convex Optimization — Tibshirani](https://www.stat.cmu.edu/~ryantibs/convexopt/): slides e notas de aula voltados para aprendizado de máquina sobre subgradientes, métodos proximais e estocásticos, dualidade e ADMM, com [videoaulas do outono de 2016](https://www.youtube.com/playlist?list=PLjbUi5mgii6AVdvImLB9-Hako68p9MpIC) (veja a :numref:`sec_mdl-stochastic-gradient-methods`, a :numref:`sec_mdl-constrained-optimization-duality` e a :numref:`sec_mdl-lagrangian-duality`).

<!--en:ec1d8b8a-->
**Tutoriais, Notas e Artigos de Revisão**

<!--en:acdfd421-->
- [Why Momentum Really Works — Goh (Distill)](https://distill.pub/2017/momentum/): figuras interativas de momento em quadráticas convexas (na :numref:`subsec_mdl-momentum-acceleration`).

<!--en:698eab79-->
- [Optimization Methods for Large-Scale Machine Learning — Bottou, Curtis & Nocedal](https://arxiv.org/abs/1606.04838): a teoria dos métodos de gradiente estocástico para aprendizado em larga escala (na :numref:`sec_mdl-stochastic-gradient-methods`).

<!--en:444c6f03-->
- [An overview of gradient descent optimization algorithms — Ruder](https://www.ruder.io/optimizing-gradient-descent/): momento, aceleração de Nesterov, AdaGrad, RMSProp e Adam lado a lado (na :numref:`sec_mdl-adaptive-stochastic-methods`).

<!--en:8f9c5162-->
- [What Every Computer Scientist Should Know About Floating-Point Arithmetic — Goldberg](https://doi.org/10.1145/103162.103163): o formato IEEE, arredondamento e cancelamento (na :numref:`sec_mdl-numerical-stability-conditioning`).

<!--en:1370a5e9-->
- [Optimization (Chapter 5), Patterns, Predictions, and Actions — Hardt & Recht](https://mlstory.org/optimization.html): uma exposição concisa de otimização em aprendizado supervisionado (veja a :numref:`sec_mdl-gradient-based-optimization` e a :numref:`sec_mdl-stochastic-gradient-methods`).

<!--en:cce82a9e-->
[Discussões](https://d2l.discourse.group/t/36861)
