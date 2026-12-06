<!--en:7902ddfd-->
# Leitura Complementar

<!--en:45df84d7-->
Esta seção conecta a álgebra linear desenvolvida neste capítulo à análise numérica, à teoria de matrizes aleatórias e às aplicações em aprendizado profundo, seguida de uma lista selecionada de livros-texto e cursos que cobrem o material central do capítulo. Se seu principal interesse for aprendizado profundo, comece por projeções aleatórias, resolvedores iterativos, matrizes aleatórias e profundidade treinável e *sketching*, e depois salte para os dois últimos tópicos sobre atenção de baixo posto e otimizadores em norma espectral. Nada no restante do livro depende desta seção.

<!--en:699aefbb-->
## Geometria e Transformações Lineares

<!--en:73d04265-->
### Outros Produtos Internos: Métodos de Kernel

<!--en:82d3bfd8-->
A regra da média mais próxima da :numref:`subsec_mdl-nearest-mean` classifica uma imagem de teste comparando-a às médias de duas classes por meio de um único produto escalar, o que força a fronteira de decisão a ser um hiperplano plano. Essa simplicidade falha sempre que uma classe é curva ou dividida em agrupamentos, como ocorre ao distinguir camisetas de camisas. Os métodos de kernel mantêm exatamente a mesma regra geométrica e mudam apenas o produto interno: substituímos $\mathbf{x}\cdot\mathbf{x}_i$ por uma função de similaridade $k(\mathbf{x},\mathbf{x}_i)$ que corresponde a um produto interno genuíno em algum outro espaço de características, possivelmente de dimensão infinita. A média da classe torna-se uma média nesse espaço oculto, cada exemplo de treinamento vota com peso $k(\mathbf{x},\mathbf{x}_i)$ e a fronteira resultante pode curvar-se livremente no espaço de entrada original. Perguntar quais pontos de treinamento realmente precisam de pesos não nulos leva diretamente à máquina de vetores de suporte. :citet:`Scholkopf.Smola.2002` abrem seu livro exatamente com esse classificador e constroem toda a teoria dos métodos de kernel a partir dele.

<!--en:d94e6320-->
### Projeções Aleatórias

<!--en:ce2bf907-->
Na :numref:`sec_mdl-geometry-linear-algebraic-ops`, vimos que direções aleatórias no espaço de alta dimensão $\mathbb{R}^d$ são quase ortogonais entre si. Surpreendentemente, essa peculiaridade geométrica permite reduzir a dimensão de um conjunto de dados sem sequer olhar para os dados. O lema de Johnson–Lindenstrauss :cite:`Johnson.Lindenstrauss.1984` garante que, para qualquer coleção de $n$ pontos, multiplicar por uma matriz gaussiana aleatória devidamente escalonada para $k$ dimensões da ordem de $\varepsilon^{-2}\log n$ preserva todas as $\binom{n}{2}$ distâncias entre pares dentro de um fator de $1\pm\varepsilon$, com alta probabilidade. Diferentemente da análise de componentes principais (:numref:`subsec_mdl-pca`), uma projeção aleatória é totalmente independente dos dados, e sua dimensão alvo $k$ nem sequer depende da dimensão ambiente $d$. O recurso compensa mais, portanto, quando $d$ é muito maior que $\varepsilon^{-2}\log n$. :citet:`Dasgupta.Gupta.2003` apresentam uma demonstração notavelmente curta com constantes explícitas, enquanto :citet:`Vershynin.2018` situa o lema dentro da teoria mais ampla de concentração para vetores aleatórios.

<!--en:ae60100d-->
### Resolvendo Sistemas Lineares em Grande Escala

<!--en:2b99d2ca-->
Na :numref:`subsec_mdl-numerical-issues`, resolvemos sistemas lineares via fatoração LU e observamos que a inversa de uma grande matriz esparsa é tipicamente densa. Por que a eliminação gaussiana com pivoteamento parcial funciona de forma tão confiável em aritmética de ponto flutuante, mesmo existindo matrizes patológicas de pior caso? :citet:`Trefethen.Bau.1997` oferecem uma explicação esclarecedora dessa lacuna entre a estabilidade de pior caso e a estabilidade prática, e :citet:`Higham.2002` apresenta a análise definitiva de erros de arredondamento.

<!--en:aaacf8de-->
Em grande escala, resolvedores esparsos nunca formam $\mathbf{A}^{-1}$ e muitas vezes evitam formar fatores LU densos por completo. Métodos diretos esparsos reordenam cuidadosamente as incógnitas para que a eliminação introduza o menor número possível de novos elementos não nulos. Métodos iterativos vão um passo além e acessam a matriz unicamente por meio de produtos matriz–vetor $\mathbf{A}\mathbf{x}$, de modo semelhante à iteração de potências (:numref:`subsec_mdl-power-iteration`). Quando $\mathbf{A}$ é simétrica definida positiva, o método dos gradientes conjugados de :citet:`Hestenes.Stiefel.1952` reduz o erro após $k$ passos por pelo menos um fator de $2\bigl((\sqrt\kappa-1)/(\sqrt\kappa+1)\bigr)^k$ na norma induzida por $\mathbf{A}$, em que $\kappa$ é o número de condicionamento da :numref:`subsec_mdl-condition-number`. :citet:`Golub.Van-Loan.1996` tratam dos gradientes conjugados e de métodos correlatos em todos os detalhes.

<!--en:e7fb8fcf-->
### Ordem de Contração e Decomposições Tensoriais

<!--en:f7838f1a-->
A notação `einsum` da :numref:`subsec_mdl-einsum` especifica o resultado matemático da contração de vários tensores, mas deixa em aberto a ordem em que as contrações entre pares são executadas. Essa escolha pode fazer uma diferença drástica: para matrizes $n\times n$, calcular $(\mathbf{A}\mathbf{B})\mathbf{x}$ exige cerca de $n^3$ multiplicações, enquanto $\mathbf{A}(\mathbf{B}\mathbf{x})$ exige apenas $2n^2$. Quando muitos fatores estão envolvidos, escolher a ordem mais barata torna-se uma busca sobre parentetizações, automatizada por `np.einsum(..., optimize=True)` e pelo pacote `opt_einsum` :cite:`Smith.Gray.2018`.

<!--en:efaab0e0-->
A ideia de aproximação de baixo posto também se estende além de matrizes para tensores de ordem superior, embora com uma ressalva importante. Um tensor de três vias pode ser escrito como uma soma de produtos externos de posto um $\mathbf{a}_i\otimes\mathbf{b}_i\otimes\mathbf{c}_i$ (a decomposição CP), como um pequeno tensor núcleo multiplicado por uma matriz fator ao longo de cada modo (a decomposição de Tucker) ou como uma cadeia de núcleos de três vias (o *tensor train* de :citet:`Oseledets.2011`). Infelizmente, nada tão limpo quanto o teorema de Eckart–Young vale em geral para tensores: determinar o posto CP é NP-difícil, e uma melhor aproximação de um dado posto CP pode nem sequer existir. O artigo de revisão de :citet:`Kolda.Bader.2009` é a referência padrão para as decomposições CP e de Tucker e seus algoritmos.

<!--en:058d0ee7-->
## Autovalores e Espectros

<!--en:e07275d5-->
### Calculando Autovalores na Prática

<!--en:192071c2-->
Não existe fórmula por radicais para as raízes de um polinômio geral de grau cinco ou superior, de modo que todo resolvedor prático de autovalores precisa iterar. Pior ainda, nenhuma biblioteca de produção forma o polinômio característico da :numref:`subsec_mdl-finding-eigenvalues`, porque as raízes de um polinômio podem ser extraordinariamente sensíveis a minúsculos erros de arredondamento em seus coeficientes. Em vez disso, `eig` aplica primeiro transformações de similaridade ortogonais para reduzir a matriz à forma de Hessenberg (zero em toda parte abaixo da primeira subdiagonal), o que leva $O(n^3)$ operações. Em seguida, executa o algoritmo QR com deslocamento: fatore $\mathbf{H}-\mu\mathbf{I}=\mathbf{Q}\mathbf{R}$, forme $\mathbf{R}\mathbf{Q}+\mu\mathbf{I}$ e repita. Cada passo é uma transformação de similaridade, de modo que os autovalores nunca mudam, enquanto os elementos subdiagonais encolhem em direção a zero e a diagonal revela o espectro (pares complexos conjugados de uma matriz real acomodam-se em blocos diagonais $2\times 2$). Para matrizes simétricas, a forma de Hessenberg é tridiagonal, e `eigh` explora essa estrutura para obter grandes ganhos de velocidade. :citet:`Trefethen.Bau.1997` deduzem o algoritmo QR de forma limpa a partir da iteração de potências em subespaços, e :citet:`Golub.Van-Loan.1996` fornecem os detalhes de engenharia de produção.

<!--en:60662639-->
### Pseudoespectros e o Teorema Matricial de Kreiss

<!--en:4f407776-->
Na :numref:`subsec_mdl-pseudospectra`, vimos que, para uma matriz não normal, autovalores dentro do disco unitário não impedem um grande crescimento transitório em $\|\mathbf{A}^k\|_2$. O teorema matricial de Kreiss transforma a intuição visual dos pseudoespectros em uma cota quantitativa. Definindo a constante de Kreiss como $K(\mathbf{A})=\sup_{|z|>1}(|z|-1)\|(z\mathbf{I}-\mathbf{A})^{-1}\|_2$, o teorema enquadra a norma de pior caso das potências para qualquer matriz $n\times n$: $K(\mathbf{A})\le\sup_k\|\mathbf{A}^k\|_2\le e\,n\,K(\mathbf{A})$. Você pode demonstrar a cota inferior em um exercício na :numref:`sec_mdl-spectra-in-practice`; a cota superior garante que uma matriz cujos pseudoespectros margeiam de perto o disco unitário não pode sofrer crescimento transitório ilimitado. :citet:`Trefethen.Embree.2005` desenvolvem essa teoria em profundidade, incluindo sua aplicação clássica a escoamentos de fluidos que transitam para a turbulência mesmo quando todos os autovalores linearizados são estritamente estáveis.

<!--en:9172f9f3-->
### Tempos de Mistura e o Hiato Espectral

<!--en:5fbf65b9-->
Na cadeia de Markov de duas páginas da :numref:`sec_mdl-eigendecompositions`, a distância até a distribuição estacionária cai por um fator de 4 a cada clique porque o segundo autovalor é $1/4$. De quantos passos uma cadeia de Markov geral precisa para se misturar? Para uma cadeia reversível, seja $\lambda_\star$ o maior módulo entre todos os autovalores diferentes de $1$. O número de passos necessários para ficar a uma distância de variação total $\varepsilon$ da distribuição estacionária é limitado superior e inferiormente por múltiplos de $1/(1-\lambda_\star)$, em que as constantes dependem de $\varepsilon$ e da menor probabilidade estacionária. Para uma cadeia preguiçosa (lazy chain) — aquela que permanece em seu estado atual com probabilidade de pelo menos $1/2$ — todos os autovalores são não negativos, de modo que $\lambda_\star$ é simplesmente o segundo autovalor $\lambda_2$. A desigualdade de Cheeger relaciona então o hiato espectral $1-\lambda_2$, por ambos os lados, à *condutância* da cadeia: o menor fluxo de probabilidade que sai de qualquer subconjunto em relação à sua massa estacionária. Em outras palavras, podemos ler a taxa de convergência diretamente dos gargalos do grafo. :citet:`Levin.Peres.2017` apresentam essa teoria com grande clareza, ao lado dos resultados de convergência que a :numref:`subsec_mdl-pagerank` cita de :citet:`Horn.Johnson.2012`.

<!--en:5b7bc8fd-->
### Matrizes Aleatórias e Profundidade Treinável

<!--en:8132756a-->
Na :numref:`subsec_mdl-jacobian-products`, observamos que os raios espectrais das matrizes jacobianas de camadas individuais não controlam o comportamento de um produto longo de jacobianas. O que determina, então, se uma rede muito profunda pode ser treinada a partir da inicialização? :citet:`Saxe.McClelland.Ganguli.2014` resolvem exatamente a dinâmica de aprendizado de redes lineares profundas e mostram que pesos iniciais ortogonais mantêm o tempo de treinamento independente da profundidade, ao passo que pesos gaussianos escalonados tornam o aprendizado mais lento conforme a profundidade cresce. Estendendo a análise a redes não lineares, :citet:`Pennington.Schoenholz.Ganguli.2017` usam probabilidade livre para calcular a distribuição completa de valores singulares da jacobiana entrada–saída. Eles mostram que a *isometria dinâmica* (dynamical isometry), o regime em que todos os valores singulares se concentram perto de $1$, é alcançável com pesos ortogonais e ativações $\tanh$, mas não com ReLU, e que redes inicializadas nesse regime treinam substancialmente mais rápido em grande profundidade.

<!--en:71964f0e-->
### Espectros de Pesos Treinados

<!--en:529080ae-->
A lei de Marchenko–Pastur da :numref:`subsec_mdl-sample-covariance-mp` descreve o espectro de valores singulares de uma matriz de puro ruído independente, que é a aparência das matrizes de pesos de uma rede recém-inicializada. :citet:`Martin.Mahoney.2021` comparam os espectros dos pesos de redes neurais treinadas com esse baseline de matrizes aleatórias e observam que o treinamento produz tanto valores discrepantes (outliers) destacados quanto uma cauda pesada em lei de potência. Eles interpretam o expoente da cauda como uma assinatura de autorregularização implícita. Embora esse afastamento em relação a Marchenko–Pastur apareça de forma consistente em muitas arquiteturas, usar o expoente da cauda para classificar a qualidade de modelos sem avaliá-los em dados de teste continua sendo uma correlação empírica, e não um teorema demonstrado.

<!--en:ca1c595c-->
## Baixo Posto Além da SVD Truncada

<!--en:74a64460-->
### Completamento de Matrizes e a Norma Nuclear

<!--en:89c3f7a7-->
Uma matriz de avaliações de filmes pode ter apenas alguns por cento de seus elementos observados, enquanto o teorema de Eckart–Young (:numref:`subsec_mdl-eckart-young`) exige conhecer a matriz inteira de antemão. O completamento de matrizes preenche essa lacuna minimizando a *norma nuclear* $\|\mathbf{Z}\|_*=\sum_i\sigma_i$, que serve como substituto convexo para o posto matricial da mesma maneira que a norma $\ell_1$ substitui a esparsidade vetorial, sujeito a coincidir em todos os elementos observados. :citet:`Candes.Recht.2009` demonstram que esse problema de otimização convexa recupera com exatidão uma matriz subjacente de baixo posto, com alta probabilidade, a partir de muito menos do que $n^2$ elementos observados aleatoriamente, desde que seus vetores singulares estejam espalhados pelas coordenadas em vez de concentrados em poucos picos. O Soft-Impute :cite:`Mazumder.Hastie.Tibshirani.2010` resolve a versão penalizada desse problema alternando um passo de preenchimento com limiarização suave (soft-thresholding) dos valores singulares.

<!--en:b8f801e1-->
### Decomposições CUR e *Sketching*

<!--en:a57c7e9f-->
Embora a SVD truncada seja ótima em erro de aproximação, seus vetores singulares misturam todas as linhas e colunas, dificultando sua interpretação, e calcular a SVD completa de uma matriz $m\times n$ custa $O(mn\min(m,n))$ operações. Uma decomposição CUR, em vez disso, constrói uma aproximação a partir de colunas reais $\mathbf{C}$ e linhas reais $\mathbf{R}$ da matriz de dados, ligadas por uma pequena matriz núcleo $\mathbf{U}$. Na :numref:`subsec_mdl-eckart-young`, vimos que a estratégia ingênua de escolher as colunas com as maiores normas perde feio para a SVD truncada. :citet:`Mahoney.Drineas.2009` mostram como corrigir isso: amostrar colunas e linhas segundo seus *escores de alavancagem* (leverage scores), os comprimentos ao quadrado de suas projeções sobre os principais vetores singulares, chega a um pequeno fator constante do erro de Eckart–Young com alta probabilidade.

<!--en:b110febd-->
De forma mais ampla, o localizador de imagem aleatorizado da :numref:`subsec_mdl-spectrum-control` :cite:`Halko.Martinsson.Tropp.2011` é um exemplo de *sketching*: multiplique uma matriz grande por uma matriz aleatória estreita e resolva o problema no esboço muito menor. :citet:`Woodruff.2014` revisa como essa mesma ideia acelera mínimos quadrados e regressão, retornando uma solução dentro de um fator $1+\varepsilon$ do ótimo a partir de um esboço com muito menos linhas do que o conjunto de dados original.

<!--en:660c6dd9-->
### Variantes de Adaptadores

<!--en:7c0a009a-->
O LoRA (:numref:`subsec_mdl-low-rank-updates`) inicializa sua atualização de baixo posto $\mathbf{B}\mathbf{A}$ com $\mathbf{B}=\mathbf{0}$ e uma matriz $\mathbf{A}$ aleatória, o que significa que os primeiros passos de gradiente enxergam a entrada apenas por meio de um subespaço aleatório de dimensão $k$ sem relação com o peso pré-treinado. Várias variantes alteram essa inicialização ou parametrização de maneiras simples. O PiSSA :cite:`Meng.Wang.Zhang.2024` inicializa $\mathbf{B}\mathbf{A}$ com a SVD truncada de posto $k$ do peso pré-treinado e congela o resíduo, de modo que o ajuste fino adapta imediatamente as direções principais da matriz original. O DoRA :cite:`Liu.Wang.Yin.ea.2024` decompõe cada coluna de pesos em uma magnitude escalar e uma direção unitária, treina as magnitudes diretamente e aplica a atualização de baixo posto apenas às direções.

<!--en:c20051e6-->
### Baixo Posto em Atenção

<!--en:b677cf9a-->
A autoatenção sobre uma sequência de $n$ tokens forma uma matriz de pontuação $n\times n$, e diversas arquiteturas eficientes nos capítulos de atenção substituem essa matriz ou seu cache chave–valor por uma fatoração de baixo posto. A atenção linear (:numref:`sec_windowed-linear-attention`) expressa as pontuações de atenção como produtos escalares de características $\phi(\mathbf{q})\cdot\phi(\mathbf{k})$, limitando o posto da matriz de pontuação pela dimensão das características. A atenção latente multicabeça (:numref:`subsec_kv-cache-low-rank`) :cite:`DeepSeek-AI.2024` comprime o cache armazenando um único vetor latente de baixa dimensão por token, em vez de chaves e valores separados para cada cabeça. O Linformer :cite:`Wang.Li.Khabsa.ea.2020` parte da observação empírica de que matrizes de atenção treinadas têm valores singulares de decaimento rápido e projeta as chaves e os valores ao longo da dimensão da sequência para um comprimento fixo.

<!--en:89b36b62-->
### Máxima Descida sob Outras Normas

<!--en:48a7c0f1-->
Na :numref:`subsec_mdl-orthogonalized-updates`, calculamos o fator polar $\mathbf{U}\mathbf{V}^\top$ de uma matriz de gradiente. Geometricamente, essa matriz é a direção de máxima descida quando os tamanhos de passo são medidos na norma espectral em vez da norma euclidiana. :citet:`Bernstein.Newhouse.2024` transformam essa observação em uma lente unificadora para otimizadores de aprendizado profundo: com suas médias móveis desligadas, o Adam reduz-se à descida por sinal (máxima descida sob a norma $\ell_\infty$), enquanto o Shampoo reduz-se à máxima descida sob a norma espectral. Desse ponto de vista, escolher a norma adequada para cada camada é a decisão central de projeto, e a regra de atualização decorre automaticamente. O otimizador em norma espectral construído sobre essa ideia é desenvolvido na :numref:`sec_muon`.

<!--en:4bf0c8ae-->
## Livros, Cursos e Notas

<!--en:f3e47eb0-->
**Livros**

<!--en:da56012a-->
- [Mathematics for Machine Learning](https://mml-book.github.io/), de Deisenroth, Faisal e Ong: livro-texto gratuito cujos Capítulos 2 (Álgebra Linear), 3 (Geometria Analítica) e 4 (Decomposições Matriciais) cobrem o material deste capítulo sob a perspectiva de aprendizado de máquina.

<!--en:b9fd7f74-->
- [Introduction to Applied Linear Algebra: Vectors, Matrices, and Least Squares](https://web.stanford.edu/~boyd/vmls/), de Boyd e Vandenberghe: livro gratuito com slides e código organizados em torno de mínimos quadrados e dados, combinando bem com a :numref:`sec_mdl-geometry-linear-algebraic-ops` e a :numref:`sec_mdl-svd-low-rank`.

<!--en:8a9663f0-->
- [Introduction to Linear Algebra, 6th ed.](https://math.mit.edu/~gs/linearalgebra/ila6/indexila6.html) e [Linear Algebra and Learning from Data](https://math.mit.edu/~gs/learningfromdata/), de Gilbert Strang: a introdução clássica construída em torno da visão por colunas e dos quatro subespaços fundamentais, e seu livro complementar centrado na SVD para análise de dados e otimização.

<!--en:1bdf237e-->
- [Linear Algebra Done Right, 4th ed.](https://linear.axler.net/), de Sheldon Axler: tratamento gratuito e sem determinantes de autovalores, operadores e do teorema espectral (:numref:`sec_mdl-eigendecompositions`).

<!--en:0fc9888a-->
- [Numerical Linear Algebra](https://people.maths.ox.ac.uk/trefethen/text.html), de Trefethen e Bau: tratamento acessível de condicionamento, estabilidade, QR e dos algoritmos de ponto flutuante por trás de `solve`, `eig` e `svd`.

<!--en:6eeb657c-->
**Cursos e Tutoriais**

<!--en:ab5ecc55-->
- [MIT 18.06 Linear Algebra](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/) e [MIT 18.065 Matrix Methods in Data Analysis, Signal Processing, and Machine Learning](https://ocw.mit.edu/courses/18-065-matrix-methods-in-data-analysis-signal-processing-and-machine-learning-spring-2018/), de Gilbert Strang: cursos completos em vídeo com notas de aula e listas de exercícios.

<!--en:72749a6f-->
- [Essence of Linear Algebra](https://www.youtube.com/playlist?list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab), de 3Blue1Brown, e [Singular Value Decomposition](https://www.youtube.com/playlist?list=PLMrJAkhIeNNSVjnsviglFoY2nXildDCcv), de Steve Brunton: aulas visuais sobre transformações lineares, determinantes, autovetores e a SVD.

<!--en:f2a84ae3-->
- [Linear Algebra Review and Reference](https://cs229.stanford.edu/section/cs229-linalg.pdf), de Kolter e Do (Stanford CS229), e [Immersive Linear Algebra](http://immersivemath.com/ila/index.html), de Ström, Åström e Akenine-Möller.

<!--en:161de105-->
[Discussões](https://d2l.discourse.group/t/36856)
