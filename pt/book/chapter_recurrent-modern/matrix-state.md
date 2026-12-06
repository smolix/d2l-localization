<!--en:17f19eff-->
# Recorrências de Estado Matricial

<!--en:1408ca56-->
Os modelos seletivos de espaço de estados da :numref:`sec_mamba` decidem, token a token, o que manter e por quanto tempo, mas ainda não perguntamos quantas associações distintas um estado de tamanho fixo consegue armazenar e recuperar. Grande parte da modelagem de linguagem exige *recuperação associativa* — associar uma chave a um valor (`rate = 0.05`, ou *“Mira is the ship's engineer”*) e recuperar o valor centenas de tokens depois quando a chave reaparece. Os Transformers resolvem a recuperação associativa guardando todas as chaves e valores passados em um cache KV crescente e comparando a consulta com todos eles. Um estado recorrente de tamanho fixo também consegue armazenar e recuperar pares chave–valor, e como sua capacidade escala com o tamanho do estado?

<!--en:7f17cf58-->
Sim — quando o estado é uma *matriz* $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$ atualizada pela adição de produtos externos $\mathbf{v}_t \mathbf{k}_t^\top$ e consultada por multiplicação matriz-vetor $\mathbf{S}_t \mathbf{q}_t$. Já encontramos duas instâncias dessa estrutura: a atenção linear não normalizada (:numref:`sec_windowed-linear-attention`) e a matriz canal por estado $H \times N$ do Mamba (:numref:`sec_mamba`). A seguir, deduzimos a lei exata de erro de recuperação e escalonamento de capacidade das memórias matriciais por produto externo, adicionamos um decaimento escalar dependente da entrada para esquecer pares obsoletos, estabelecemos a *dualidade de espaço de estados* entre recorrências matriciais com decaimento e atenção linear com máscara causal, implementamos o algoritmo de treinamento em blocos eficiente em hardware (`chunked_linear_attention`) e testamos se camadas `GatedLinearAttention` treinadas obedecem à lei teórica de capacidade na recuperação associativa de múltiplas consultas.

<!--en:0c392e24-->
## Uma Memória Associativa

<!--en:73238bd4-->
### Escrevendo e Lendo Pares

<!--en:54eae992-->
A memória associativa mais simples armazena pares somando produtos externos. Para uma ilustração simples em $\mathbb{R}^2$, associe chaves unitárias ortogonais $\mathbf{k}_1 = (1, 0)^\top$ e $\mathbf{k}_2 = (0, 1)^\top$ aos valores escalares $v_1 = 3$ e $v_2 = 5$ no vetor-linha $\mathbf{S} = v_1 \mathbf{k}_1^\top + v_2 \mathbf{k}_2^\top = (3, 5)$. Multiplicar por qualquer uma das chaves recupera seu valor sem erro: $\mathbf{S}\mathbf{k}_1 = 3$ e $\mathbf{S}\mathbf{k}_2 = 5$. Assim que adicionamos um terceiro par $\mathbf{k}_3 = (1, 1)^\top / \sqrt{2}$ com $v_3 = 7$, porém, $\mathbf{k}_3$ se sobrepõe a $\mathbf{k}_1$ e $\mathbf{k}_2$: $\mathbf{S}$ torna-se $(3 + 7/\sqrt{2}, 5 + 7/\sqrt{2}) \approx (7.95, 9.95)$, e consultar $\mathbf{k}_1$ retorna $7.95$ em vez de $3$. Duas dimensões de chave comportam no máximo duas chaves ortogonais sem interferência cruzada.

<!--en:d9f524c8-->
Em geral, com vetores de chave $\mathbf{k}_t \in \mathbb{R}^{d_k}$, vetores de valor $\mathbf{v}_t \in \mathbb{R}^{d_v}$ e vetores de consulta $\mathbf{q}_t \in \mathbb{R}^{d_k}$, o estado é uma matriz $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$ atualizada e lida a cada passo via:

<!--en:47fc06ed-->
Cada escrita soma uma matriz de posto um $\mathbf{v}_t \mathbf{k}_t^\top$ que leva a direção $\mathbf{k}_t$ em $\mathbf{v}_t$, em que $(\mathbf{q}_t, \mathbf{k}_t, \mathbf{v}_t)$ são projeções lineares aprendidas da representação do token.

<!--en:c9c1690f-->
### Atenção Linear

<!--en:22ff05d5-->
Desenrolar a :eqref:`eq_ms-recurrence` a partir de $\mathbf{S}_0 = \mathbf{0}$ revela que uma recorrência matricial aditiva calcula atenção linear causal não normalizada (:numref:`sec_windowed-linear-attention`, :citet:`Katharopoulos.Vyas.Pappas.ea.2020`):

<!--en:6090a26e-->
Avaliada pela direita, cada saída $\mathbf{y}_t$ pondera todo valor passado $\mathbf{v}_s$ pela similaridade de produto interno $\mathbf{k}_s^\top \mathbf{q}_t$; avaliada pela esquerda, a soma de produtos externos é transportada adiante no estado recorrente de tamanho fixo $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$.

<!--en:08d441d6-->
### Interferência

<!--en:bec15793-->
Quantos pares $\mathbf{S} = \sum_{i=1}^n \mathbf{v}_i \mathbf{k}_i^\top$ consegue armazenar antes que a interferência cruzada encubra o sinal? Consultar com uma chave unitária armazenada $\mathbf{k}_j$ ($\|\mathbf{k}_j\| = 1$) separa o valor-alvo da interferência dos outros $n - 1$ pares:

<!--en:59a81a77-->
Uma leitura exata sem erro exige chaves mutuamente ortogonais, das quais $\mathbb{R}^{d_k}$ admite no máximo $d_k$. Para chaves unitárias aleatórias, podemos calcular exatamente a interferência esperada.

<!--en:85b1d5a3-->
**Proposição.** Sejam $\mathbf{k}_1, \ldots, \mathbf{k}_n$ independentes e uniformemente distribuídos sobre a esfera unitária de $\mathbb{R}^{d_k}$, e sejam $\mathbf{v}_1, \ldots, \mathbf{v}_n \in \mathbb{R}^{d_v}$ vetores unitários escolhidos independentemente das chaves. Então o erro quadrático esperado de recuperação em cada chave armazenada é:

<!--en:e5f1234f-->
**Demonstração.** Expandindo a norma ao quadrado de $\sum_{i \neq j} (\mathbf{k}_i^\top \mathbf{k}_j)\mathbf{v}_i$, os termos cruzados com $i \neq l$ se anulam em esperança porque, condicionados a $\mathbf{k}_j$, $\mathbf{k}_i^\top \mathbf{k}_j$ e $\mathbf{k}_l^\top \mathbf{k}_j$ são independentes e têm média zero. Como $\|\mathbf{v}_i\|^2 = 1$, restam $n - 1$ termos diagonais $\mathbb{E}[(\mathbf{k}_i^\top \mathbf{k}_j)^2]$. Pela simetria rotacional da esfera unitária em $\mathbb{R}^{d_k}$, cada coordenada de $\mathbf{k}_i$ tem quadrado esperado $1/d_k$, logo $\mathbb{E}[(\mathbf{k}_i^\top \mathbf{k}_j)^2] = 1/d_k$. Somando sobre os $n - 1$ pares interferentes, obtém-se $(n - 1)/d_k$. $\blacksquare$

<!--en:fde9db7b-->
Observe que o erro de recuperação depende da razão de carga $(n - 1)/d_k$ e não de *quando* um par foi escrito: uma memória aditiva perde pares por superlotação, e não por envelhecimento.

<!--en:696b0e5a-->
Para testar empiricamente a :eqref:`eq_ms-capacity-law` em NumPy, `matrix_memory` escreve $n$ pares de chaves unitárias e valores de um livro de códigos em $\mathbf{S} = \sum_{i=1}^n \mathbf{v}_i \mathbf{k}_i^\top$ (com correlação opcional de direção compartilhada $\rho$) e retorna tanto o erro quadrático médio de recuperação quanto a recuperação por vizinho mais próximo sobre um livro de códigos unitário de 256 vetores:

<!--en:65fd7061-->
Avaliamos `matrix_memory` nas cargas de pares $n \in \{8, 16, \ldots, 512\}$ para chaves aleatórias independentes ($d_k \in \{32, 64, 128\}, \rho = 0$) e chaves correlacionadas ($d_k = 64, \rho = 0.5$), traçando os erros quadráticos de leitura contra a reta teórica $(n - 1)/d_k$:

<!--en:c49f4300-->
Duas propriedades saltam aos olhos no gráfico e na tabela:

<!--en:21174fba-->
1. **A recuperação escala com o total de elementos de estado $d_k d_v$:** as curvas de erro quadrático caem exatamente sobre $(n - 1)/d_k$. Ainda assim, em $n = d_k = d_v = 64$, em que o erro quadrático total é $\approx 1$ (tão grande quanto o sinal unitário $\|\mathbf{v}_j\|^2 = 1$), a recuperação por vizinho mais próximo ainda é $1.00$ ($96\%$ em $n = 128$). Por quê? Porque o vetor de interferência se espalha isotropicamente pelas $d_v$ dimensões de valor, de modo que sua projeção sobre qualquer vetor candidato individual do livro de códigos tem variância $\approx n / (d_k d_v)$. Com $d_v = d_k$, dobrar $d_k$ quadruplica os elementos de estado $d_k d_v$ e quadruplica o número de pares recuperados para uma acurácia fixa ($96\%$ em $n = 32$ para $d_k = 32$ e em $n = 128$ para $d_k = 64$; $94\%$ em $n = 512$ para $d_k = 128$; o Exercício :exref:`ex_ms-value-width` varia $d_k$ e $d_v$ de forma independente).

<!--en:af16c627-->
2. **A correlação entre chaves cria um piso de erro irredutível:** quando as chaves compartilham uma direção com peso $\rho$, a sobreposição par a par entre chaves tem média $\approx \rho^2$, resultando no erro quadrático esperado:

   $$
   \mathbb{E}\,\big\|\mathbf{S}\mathbf{k}_j - \mathbf{v}_j\big\|^2 \approx
   (n - 1)\Big(\rho^4 + \frac{(1 - \rho^2)^2}{d_k}\Big)
   $$

   para valores de média zero (mais um termo quadrático em $n$ proveniente da média amostral finita do livro de códigos; veja o Exercício :exref:`ex_ms-correlated-keys`). Como $\rho^4$ não encolhe com $d_k$, chaves correlacionadas ($\rho = 0.5$) derrubam a recuperação em $n = d_k = 64$ de $1.00$ para $0.49$.

<!--en:f74a1750-->
## Decaimento

<!--en:707cfc85-->
### Esquecendo Pares Antigos

<!--en:fa3dd979-->
Sem decaimento, todo par já escrito permanece em $\mathbf{S}_t$ com peso integral, fazendo a interferência crescer ilimitadamente com o comprimento da sequência. Multiplicar o estado por um decaimento escalar $a_t \in (0, 1)$ antes de cada escrita atenua pares mais antigos:

<!--en:8c2f15ff-->
Com um decaimento constante $a$, um par escrito $\ell$ passos atrás carrega peso $a^\ell$. Os pesos somam $1/(1 - a)$ (uma janela efetiva de $1/(1 - a)$ pares), enquanto os pesos ao quadrado que entram na variância da interferência somam $1/(1 - a^2)$, limitando a interferência esperada em regime estacionário por $1 / ((1 - a^2) d_k)$ independentemente do comprimento total da sequência (Exercício :exref:`ex_ms-sliding-window`). Calcular $a_t$ a partir do token de entrada permite que cada cabeça mantenha seu estado ao longo de um trecho e o limpe em fronteiras de tópico ou oração. (Variantes relacionadas usam decaimentos fixos por cabeça na RetNet :cite:`Sun.Dong.Huang.ea.2023`, decaimentos escalares dependentes da entrada por cabeça no Mamba-2 :cite:`Dao.Gu.2024`, ou decaimentos vetoriais por coordenada de chave $\mathbf{S}_{t-1}\textrm{diag}(\boldsymbol{\alpha}_t)$ na Atenção Linear com Portas :cite:`Yang.Wang.Shen.ea.2024`; usamos um decaimento escalar dependente da entrada por cabeça.)

<!--en:f49f0942-->
### Modelos Seletivos de Espaço de Estados como Memórias Matriciais

<!--en:524ea3a2-->
Empilhar os $H$ estados de canal $\mathbf{h}_t^{(c)} \in \mathbb{R}^N$ do SSM seletivo do Mamba (:numref:`sec_mamba`, omitindo a conexão de atalho $D_c x_{t,c}$) como linhas de uma matriz $\mathbf{S}_t \in \mathbb{R}^{H \times N}$ revela que o Mamba já é uma recorrência de estado matricial com decaimento:

<!--en:1f0370bd-->
Correspondendo os termos aos da :eqref:`eq_ms-decay`, o vetor de valor é $\mathbf{v}_t = \boldsymbol{\Delta}_t \odot \mathbf{x}_t \in \mathbb{R}^H$, o vetor de chave é $\mathbf{k}_t = \mathbf{B}_t \in \mathbb{R}^N$ e o vetor de consulta é $\mathbf{q}_t = \mathbf{C}_t \in \mathbb{R}^N$. A única diferença é que a matriz de decaimento do Mamba $\mathbf{E}_t \in \mathbb{R}^{H \times N}$ varia tanto entre canais quanto entre estados; restringir $\mathbf{E}_t$ a um único escalar $a_t$ por cabeça origina o Mamba-2 :cite:`Dao.Gu.2024` (Exercício :exref:`ex_ms-mamba`) e habilita a forma dual por multiplicação de matrizes abaixo.

<!--en:1d563f52-->
## A Forma Dual

<!--en:7bab332e-->
### Desenrolando com Decaimento

<!--en:e662ade6-->
Desenrolar a :eqref:`eq_ms-decay` a partir de $\mathbf{S}_0 = \mathbf{0}$ mostra que um par escrito no passo $s$ chega ao passo $t \ge s$ atenuado pelo produto cumulativo de decaimentos $L_{ts} = a_{s+1} a_{s+2} \cdots a_t$:

<!--en:aebf667d-->
Empilhar $\mathbf{q}_t, \mathbf{k}_t, \mathbf{v}_t, \mathbf{y}_t$ como linhas de $\mathbf{Q}, \mathbf{K}, \mathbf{V}, \mathbf{Y}$ e definir $L_{ts} = 0$ para $s > t$ produz a *forma dual*:

<!--en:5922a188-->
A :eqref:`eq_ms-semiseparable` é atenção linear causal com uma *máscara de decaimento aprendida e dependente da entrada* $\mathbf{L}$ — uma correspondência que :citet:`Dao.Gu.2024` denominam *dualidade de espaço de estados* (SSD). Avaliar a :eqref:`eq_ms-semiseparable` como uma recorrência passo a passo requer trabalho $O(T d_v d_k)$ e memória $O(d_v d_k)$; avaliá-la por meio da matriz completa $T \times T$, $\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top$, executa em multiplicações paralelas de matrizes com trabalho $O(T^2(d_k + d_v))$ e memória $O(T^2)$. Escrevamos ambas as formas explicitamente, começando pela recorrência sequencial passo a passo `linear_attention_recurrent`:

<!--en:be53f146-->
Em seguida, `decay_mask(log_a)` constrói a matriz triangular inferior de decaimento $L_{ts} = \exp(\sum_{r=s+1}^t \log a_r)$ via somas cumulativas para que `linear_attention_dual` possa avaliar $\mathbf{Y} = (\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top)\mathbf{V}$ em todas as posições simultaneamente:

<!--en:5dbd7fcc-->
### Computação em Blocos

<!--en:d5b3a7c5-->
Nenhuma das formas puras é ideal para o treinamento em GPU: a recorrência no nível de tokens executa $T$ pequenos passos sequenciais, enquanto a forma dual completa materializa uma matriz $T \times T$ por cabeça. A *divisão em blocos* reúne o melhor dos dois mundos ao particionar a sequência em $T / m$ blocos de comprimento $m$ (:numref:`fig_ms-semiseparable`). Como qualquer decaimento entre blocos $L_{ts}$ se fatora em (decaimento da chave até o final de seu bloco) $\times$ (decaimentos dos blocos intermediários) $\times$ (decaimento da consulta desde o início de seu bloco), todo bloco fora da diagonal de $\mathbf{L}$ tem posto $1$ — e todo bloco fora da diagonal de $\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top$ tem posto no máximo $d_k$, resumido integralmente pela matriz de estado $d_v \times d_k$ transportada pelas fronteiras entre blocos (Exercício :exref:`ex_ms-rank-one`).

<!--en:3d0629df-->
![A máscara $\mathbf{L}$ da :eqref:`eq_ms-semiseparable` para decaimentos aleatórios, particionada em blocos. Os blocos diagonais (contornados em azul) são pequenos produtos de atenção mascarada calculados em paralelo. Todo bloco abaixo da diagonal (contornado em laranja) tem posto um em $\mathbf{L}$ e posto no máximo $d_k$ em $\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top$, sendo representado pelo estado passado de bloco em bloco (setas); o sombreamento esmaece conforme os decaimentos se acumulam.](../img/mdl-modernrnn-semiseparable.svg)

<!--en:676da4f0-->
Indexando as posições dentro de cada bloco de $1$ a $m$, `chunked_linear_attention` avança em três etapas em lote:

<!--en:3047b8ac-->
1. **Dentro dos blocos (blocos diagonais):** avalia a forma dual da :eqref:`eq_ms-semiseparable` dentro de cada bloco de comprimento $m$ em paralelo usando sua máscara de decaimento $m \times m$.

<!--en:924f9621-->
2. **Entre blocos (estados nas fronteiras de bloco):** seja $\gamma^{(c)} = a_1 \cdots a_m$ o decaimento total do bloco $c$. O estado ao final do bloco $c$ satisfaz a recorrência linear no nível de blocos

   $$\mathbf{S}^{(c)} = \gamma^{(c)}\, \mathbf{S}^{(c-1)} + \sum_{t=1}^{m}
   L_{mt}\, \mathbf{v}_t \mathbf{k}_t^\top,$$

   que `d2l.linear_scan` avalia ao longo de todos os $T / m$ blocos em $\lceil \log_2(T/m) \rceil$ rodadas.

<!--en:1260dfe1-->
3. **Leitura do estado passado (blocos fora da diagonal):** soma $(a_1 \cdots a_t)\,\mathbf{S}^{(c-1)}\mathbf{q}_t$ a cada posição $t$ do bloco $c$.

<!--en:f7c00f01-->
Quase todos os FLOPs passam a ser multiplicações de matrizes densas, e o pico de memória de trabalho cai de $O(T^2)$ para $O(Tm + (T/m) d_v d_k)$.

<!--en:be75fd21-->
Verifiquemos que a recorrência sequencial, a forma dual completa e o algoritmo em blocos nos tamanhos de bloco $m \in \{16, 64, 256\}$ coincidem em precisão float32 em uma sequência de comprimento $T = 512$.

<!--en:969fb426-->
Todas as formas coincidem com erro relativo de $\sim 10^{-6}$ (o Exercício :exref:`ex_ms-operations` analisa o tamanho ótimo de bloco $m$).

<!--en:03ba5c53-->
## Uma Camada de Atenção Linear com Portas

<!--en:2cdc020d-->
### A Camada

<!--en:43fb5364-->
`GatedLinearAttention` encapsula a atenção linear multicabeça em blocos em um misturador de sequência. Para cada cabeça $h$, calcula um decaimento escalar dependente da entrada $a_{t,h} = \sigma(\mathbf{w}_h^\top \mathbf{x}_t + b_h)$, com vieses inicializados via `init_decays` para que as escalas de tempo iniciais $\tau_h$ ($a_{t,h} \approx e^{-1/\tau_h}$) cubram $[4, 256]$ passos de forma log-uniforme entre as cabeças.

<!--en:500c3b18-->
Isolamos a atualização da memória em um método `memory` para que a :numref:`sec_deltanet` possa criar uma subclasse de `GatedLinearAttention` e substituir pela regra delta sem duplicar o restante do bloco. `heads_to_batch` e `batch_to_heads` dobram e desdobram o eixo de cabeças no eixo de lote.

<!--en:1743c351-->
Na passagem direta (:numref:`fig_ms-gla-layer`):

<!--en:6024ab52-->
1. Uma convolução causal separável em profundidade de largura 4 e SiLU misturam tokens adjacentes em $(\mathbf{Q}, \mathbf{K}, \mathbf{V})$ para que um token de valor na posição $t$ possa associar-se diretamente ao token de chave na posição $t - 1$ dentro de uma única camada (a :numref:`sec_hybrids` faz a ablação dessa convolução).

<!--en:906fcbd5-->
2. Consultas e chaves recebem normalização $\ell_2$ para norma unitária (alinhando-se ao cenário da :eqref:`eq_ms-capacity-law`).

<!--en:69cd6401-->
3. A leitura de cada cabeça passa por normalização RMS, é modulada por $\textrm{SiLU}(\mathbf{W}_g \mathbf{x}_t)$ e projetada de volta para a largura $d$ :cite:`Yang.Wang.Shen.ea.2024`.

<!--en:a2fecba2-->
![A camada de atenção linear com portas. Uma projeção e uma convolução causal curta fornecem as consultas, chaves e valores de cada cabeça, e uma segunda projeção fornece a cada cabeça seu decaimento $a_t$. A memória matricial é calculada em blocos. Sua leitura recebe normalização RMS por cabeça, é multiplicada por uma porta calculada a partir da entrada e projetada de volta para a largura $d$.](../img/mdl-modernrnn-gla-layer.svg)

<!--en:a9dfdd80-->
### Recuperação Associativa

<!--en:3520e417-->
Uma rede neural treinada preenche seu estado matricial segundo a lei de capacidade $O(d_k d_v)$ deduzida para chaves aleatórias? Testamos isso usando o benchmark sintético de *recuperação associativa de múltiplas consultas* :cite:`Arora.Eyuboglu.Timalsina.ea.2024`. Cada sequência apresenta $n$ pares chave–valor (um token de chave distinto seguido por um token de valor sorteado dentre 4 classes), tokens opcionais de preenchimento e, ao final, todas as $n$ chaves novamente em ordem aleatória como consultas. (As opções `num_rebound` e `gap` sobrescrevem um subconjunto de chaves com um novo valor e são usadas na :numref:`sec_deltanet`.)

<!--en:2313cf0b-->
Inspecionemos uma sequência curta com 4 pares e 1 chave reassociada (os tokens `0..3` são valores, `4..515` são chaves e `516` é preenchimento):

<!--en:1110dfe7-->
Salvamos o arcabouço de treinamento `train_recall`, que treina um modelo por 2000 passos do AdamW (taxa de aprendizado máxima de $0.01$ com aquecimento e cosseno) alternando entre as cargas de pares $n \in \{4, 8, 16, 32, 64\}$ e avalia a recuperação em cada carga sobre 1024 novas sequências.

<!--en:d6b11775-->
Para variar a capacidade do estado matricial *sem* alterar a largura do modelo nem a contagem de parâmetros, fixamos um `SeqLM` de dois blocos com largura $d = 32$ em `memory_model(num_heads)` e particionamos a largura em $h \in \{8, 4, 2\}$ cabeças de dimensão $e = d / h \in \{4, 8, 16\}$:

<!--en:385f4e66-->
Como cada cabeça mantém uma matriz de estado $e \times e$, o total de elementos de estado por camada escala como $h \cdot e^2 = d \cdot e \in \{128, 256, 512\}$, enquanto o total de parâmetros permanece quase idêntico (cerca de $37{,}000$). Treinamos duas execuções de cada configuração de cabeças com `train_recall`:

<!--en:83e54df0-->
Traçar e tabular a acurácia média de recuperação em função do número de pares $n \in \{4, 8, 16, 32, 64\}$ mostra como a capacidade de recuperação escala com o total de elementos de estado:

<!--en:18be78bc-->
As três configurações resolvem 4 pares ($\ge 98\%$) e, conforme cresce a carga de pares, a recuperação escala diretamente com os elementos de estado: dobrar a capacidade de estado de 128 elementos ($8 \times 4^2$) para 256 elementos ($4 \times 8^2$) aproximadamente dobra o número de pares recuperados para uma dada acurácia (subindo de $\sim 0.50$ para $\sim 0.75$ em 64 pares), e 512 elementos ($2 \times 16^2$) supera 128 elementos em todas as cargas $\ge 16$.

<!--en:25d350da-->
Uma falha estrutural persiste em toda memória matricial aditiva: escrever $\mathbf{v}_t \mathbf{k}_t^\top$ simplesmente *soma* ao valor que já estiver armazenado sob $\mathbf{k}_t$. Se uma chave for associada uma segunda vez a um novo valor, consultar essa chave retorna uma superposição dos valores antigo e novo. Ensinar a memória a *sobrescrever* o valor de uma chave é o tema da :numref:`sec_deltanet`.

<!--en:30ac03ff-->
## Resumo

<!--en:a435fbad-->
Um estado matricial $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$ armazena pares chave–valor por meio de escritas de produto externo $\mathbf{v}_t \mathbf{k}_t^\top$ e os recupera por meio de consultas lineares $\mathbf{S}_t \mathbf{q}_t$. Desenrolada, essa recorrência corresponde à atenção linear causal — e o SSM seletivo do Mamba é um caso particular com chave $\mathbf{B}_t$ e consulta $\mathbf{C}_t$. Sob chaves unitárias aleatórias, a interferência par a par produz um erro quadrático esperado de recuperação igual a $(n - 1)/d_k$ após $n$ escritas, enquanto a capacidade de recuperação por vizinho mais próximo escala com o total de elementos de estado $d_k d_v$. Adicionar um decaimento escalar dependente da entrada $a_t \in (0, 1)$ por cabeça atenua pares antigos e origina a *dualidade de espaço de estados* com a atenção linear com máscara causal $\mathbf{Y} = (\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top)\mathbf{V}$. Avaliar essa forma dual em blocos combina multiplicações de matrizes intrabloco em paralelo com uma varredura entre blocos em memória $O(T)$. Na recuperação associativa de múltiplas consultas com contagem fixa de parâmetros, dobrar os elementos de estado de uma camada `GatedLinearAttention` aproximadamente dobra o número de pares que ela consegue recuperar, embora escritas puramente aditivas ainda não consigam sobrescrever uma chave previamente associada.

<!--en:2294243a-->
## Exercícios

<!--en:17cf6afe-->
1. **O Mamba como memória matricial.** Na forma
   $\mathbf{S}_t = \mathbf{E}_t \odot \mathbf{S}_{t-1} +
   (\boldsymbol{\Delta}_t \odot \mathbf{x}_t)\, \mathbf{B}_t^\top$ com
   $\mathbf{E}_t = \exp(\textrm{diag}(\boldsymbol{\Delta}_t)\,
   \boldsymbol{\Lambda})$, o logaritmo do decaimento é a matriz de
   taxas com a linha $c$ escalonada pelo tamanho de passo $\Delta_{t,c}$.
    1. Sob quais condições sobre $\boldsymbol{\Delta}_t$ e sobre as taxas
       $\boldsymbol{\Lambda}$ a matriz $\mathbf{E}_t$ é um múltiplo escalar da
       matriz de uns, de modo que a atualização assuma a forma da
       :eqref:`eq_ms-decay`? Quais dessas condições o Mamba-2
       impõe, e o que ele mantém dependente da entrada?
    1. Para cada forma de decaimento desta seção (RetNet, Mamba-2, atenção
       linear com portas, Mamba), conte os números dependentes da entrada por
       token que determinam o decaimento de uma cabeça de $d_v \times d_k$
       elementos.
   :exlabel:`ex_ms-mamba`

<!--en:00d905e4-->
1. **Blocos de posto um.** Sejam $p_t = a_1 a_2 \cdots a_t$ os produtos dos
   decaimentos na :eqref:`eq_ms-semiseparable`.
    1. Expresse $L_{ts}$ em termos dos $p_t$ e mostre que toda submatriz de
       $\mathbf{L}$ cujos índices de linha são todos maiores ou iguais aos seus
       índices de coluna tem posto um.
    1. Conclua que todo bloco de $\mathbf{L} \odot
       \mathbf{Q}\mathbf{K}^\top$ que acopla um bloco a um bloco anterior
       tem posto no máximo $d_k$. Identifique onde `chunked_linear_attention`
       aplica os decaimentos do lado da consulta e do lado da chave de tal bloco.
    1. Com um decaimento por coordenada de chave, $\mathbf{S}_t = \mathbf{S}_{t-1}
       \textrm{diag}(\boldsymbol{\alpha}_t) + \mathbf{v}_t
       \mathbf{k}_t^\top$, nenhuma máscara única $\mathbf{L}$ multiplica
       $\mathbf{Q}\mathbf{K}^\top$. Escreva a pontuação com decaimento da consulta $t$
       e da chave $s$, e mostre que um bloco acoplando dois blocos ainda tem
       posto no máximo $d_k$.
   :exlabel:`ex_ms-rank-one`

<!--en:1b22bd61-->
1. **Contando operações.** Conte uma multiplicação-adição como duas operações de
   ponto flutuante, defina $d_k = d_v = d$ e mantenha apenas os termos dominantes.
    1. Conte as operações da recorrência, da forma dual e da
       forma em blocos em comprimento $T$ e tamanho de bloco $m$. Separe a contagem
       em blocos nas três partes do algoritmo.
    1. Mostre que a forma em blocos custa no máximo uma pequena constante vezes a
       recorrência enquanto $m \le d$, e calcule a razão entre as operações da forma em blocos e da forma
       dual em $T = 4096$, $d = 64$ e $m = 256$.
    1. Modele o tempo de execução de um escalonamento como suas operações divididas por uma
       vazão $P$, mais um tempo fixo $\tau$ por passo sequencial: $T$
       passos para a recorrência e $T/m$ para a forma em blocos. Encontre o
       tamanho de bloco que minimiza o tempo da forma em blocos e avalie-o para
       $T = 4096$, $d = 64$, $P = 10^{13}$ operações por segundo e
       $\tau = 5\,\mu\textrm{s}$. Quão mais rápida do que a recorrência o
       modelo prevê que a forma em blocos será?
   :exlabel:`ex_ms-operations`

<!--en:5f715f8d-->
1. **Chaves correlacionadas.** ● As chaves com $\rho > 0$ em `matrix_memory` são
   versões normalizadas de $\sqrt{1-\rho^2}\, \mathbf{g}_i + \rho\,
   \mathbf{c}$, com vetores unitários aleatórios independentes $\mathbf{g}_i$ e
   um vetor unitário compartilhado $\mathbf{c}$. A fórmula no texto modela
   a sobreposição de duas chaves distintas como $\rho^2 + \epsilon_{ij}$, com
   $\epsilon_{ij}$ independentes de média zero e variância $(1-\rho^2)^2/d_k$,
   e supõe valores de média zero.
    1. Os valores de `matrix_memory` vêm de um livro de códigos de 256 vetores
       aleatórios, cuja média $\bar{\mathbf{v}}$ não é exatamente zero. Mostre
       que isso acrescenta um termo proporcional a $(n-1)(n-2)\,
       \|\bar{\mathbf{v}}\|^2$ ao erro quadrático esperado, e compare
       sua previsão completa com os erros medidos.
    1. Centralize o livro de códigos (subtraia sua média e depois normalize cada item
       novamente) e verifique que a curvatura ascendente desaparece.
    1. Meça o erro e a recuperação para $\rho \in \{0, 0.25, 0.5,
       0.75\}$ em $d_k = 64$ e $d_k = 256$. Para quais valores de $\rho$ a
       chave mais larga ainda ajuda, e onde o erro se aproxima de $(n-1)
       \rho^4$?
   :exlabel:`ex_ms-correlated-keys`

<!--en:711ec0c7-->
1. [code] **Chaves e valores de larguras diferentes.** ● Dê a `matrix_memory`
   uma largura de valor própria `d_v`, de modo que o livro de códigos contenha 256 vetores
   unitários aleatórios em $\mathbb{R}^{d_v}$.
    1. Mantenha $n/(d_k d_v) = 1/32$ e meça a recuperação para $(d_k, d_v) = (64,
       64)$, $(256, 16)$ e $(16, 256)$. A recuperação depende apenas do produto
       $d_k d_v$?
    1. Mostre que o erro quadrático esperado de leitura não depende de $d_v$,
       de modo que ele não consegue explicar o que você mediu.
    1. Cada item do livro de códigos é armazenado sob cerca de $n/256$ das chaves. Mostre
       que suas sobreposições com a chave lida somam uma componente de variância
       aproximadamente igual a $n/(256\, d_k)$ ao longo desse item, e use isso para explicar em
       quais formas a lei do produto falha.
   :exlabel:`ex_ms-value-width`

<!--en:2c2e8660-->
1. [code] **Decaimento como janela deslizante.** ● Adicione um decaimento constante $a$ a
   `matrix_memory`, de modo que o par escrito $\ell$ passos antes do fim
   entre na memória final com peso $a^\ell$.
    1. Em $d_k = 64$ e $n = 256$, meça a recuperação separadamente para o
       quarto mais antigo e o quarto mais recente dos pares, para $a \in \{1, 0.99,
       0.95, 0.9\}$. O que o decaimento proporciona aos pares mais recentes, e o que
       ele custa aos mais antigos?
    1. Seguindo a demonstração da proposição, mostre que a interferência
       quadrática esperada em qualquer chave é no máximo $1 / ((1-a^2)\, d_k)$.
       Mostre que o número de pares cujo sinal ao quadrado $a^{2\ell}$
       excede esse limite é no máximo cerca de $d_k / e$, qualquer que seja $a < 1$.
   :exlabel:`ex_ms-sliding-window`

<!--en:8afd5e9c-->
[Discussões](https://d2l.discourse.group/t/36783)

<!--en:4bc4427d-->
Recorrências de Estado Matricial e Atenção Linear com Portas<br>**memória chave–valor por produto externo · leis de capacidade e interferência · dualidade de espaço de estados · treinamento em blocos**

<!--en:6488f651-->
::: {.slide title="De Estados Vetoriais a Matrizes Associativas Chave–Valor"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:02923d0a-->
- **Recuperação associativa:** linguagem e código associam continuamente uma chave a um valor (`rate = 0.05`) e o recuperam centenas de tokens depois.

<!--en:bc56dae6-->
- **Estado matricial por produto externo:** elevar $\mathbf{h}_t \in \mathbb{R}^d$ para $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$ escreve produtos externos de posto 1 endereçados por chave e consulta via $\mathbf{S}_t \mathbf{q}_t$.

<!--en:11907a2c-->
::: {.slide title="Escritas por Produto Externo e Interferência em Dimensão 2"}

<!--en:9914b045-->
[Intuição Geométrica]{.kicker}

<!--en:fd786e2a-->
- **Exata até $d_k$ chaves ortogonais:** em $\mathbb{R}^2$, chaves ortogonais $\mathbf{k}_1 = (1, 0)^\top, \mathbf{k}_2 = (0, 1)^\top$ não sofrem interferência ($\mathbf{k}_1^\top \mathbf{k}_2 = 0$).

<!--en:2808fd64-->
- **Interferência cruzada quando $n > d_k$:** adicionar uma 3ª chave $\mathbf{k}_3 = (1, 1)^\top / \sqrt{2}$ com $v_3 = 7$ vaza $7/\sqrt{2}$ em $\mathbf{S}\mathbf{k}_1 \approx 7.95$.

<!--en:388564bc-->
::: {.slide title="A Recorrência Matricial É Atenção Linear Não Normalizada"}

<!--en:6c58586f-->
[Associatividade à Esquerda vs. à Direita]{.kicker}

<!--en:351162c9-->
- **Associação à esquerda (recorrente):** acumula $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$ com estado $O(d_v d_k)$ e trabalho $O(d_v d_k)$ por token decodificado.

<!--en:208b5b2c-->
- **Associação à direita (atenção):** calcula produtos internos $\mathbf{k}_s^\top \mathbf{q}_t$ dentro de blocos via GEMMs paralelas em Tensor Cores.

<!--en:8eec64e8-->
::: {.slide title="Lei Exata do Erro de Recuperação para Chaves Unitárias Aleatórias"}

<!--en:58524fa2-->
[Sinal vs. Interferência]{.kicker}

<!--en:10085186-->
- **Superlotação, não envelhecimento:** para chaves unitárias aleatórias sobre a esfera em $\mathbb{R}^{d_k}$, todo par armazenado sofre erro quadrático esperado $(n - 1)/d_k$.

<!--en:e0bc942f-->
- **Projeção 1D no livro de códigos:** ao longo de qualquer vetor incorreto $\mathbf{c} \in \mathbb{R}^{d_v}$ do livro de códigos, a variância cai para $(n - 1)/(d_k d_v)$.

<!--en:41026ef0-->
::: {.slide title="Erro Empírico e Recuperação no Livro de Códigos vs. Carga de Pares n"}

<!--en:fe59451a-->
[Capacidade Teórica vs. Medida]{.kicker}

<!--en:da1bc446-->
Erro quadrático medido e recuperação por vizinho mais próximo (livro de códigos de 256 vetores) vs. a reta $(n - 1)/d_k$:

<!--en:65db5244-->
::: {.slide title="Por Que a Recuperação por Vizinho Mais Próximo Escala com os Elementos dk dv"}

<!--en:7d5a514d-->
[Projeção Isotrópica do Erro]{.kicker}

<!--en:fd43d6bc-->
Observe a linha $d_k = d_v = 64$ da tabela: em $n = 64$ pares, o erro quadrático é $(64-1)/64 \approx 1.0$ (tão grande quanto o sinal unitário $\|\mathbf{v}_j\|^2 = 1$), mas ainda assim a recuperação por vizinho mais próximo é **$1.00$** ($0.96$ em $n = 128$). Por quê?

<!--en:1684dd86-->
- **Espalhamento isotrópico pelas $d_v$ dimensões de valor:** o vetor total de interferência tem norma ao quadrado $\approx n / d_k$, mas aponta em uma direção aleatória em $\mathbb{R}^{d_v}$.

<!--en:78032b1c-->
- **Projeção 1D sobre qualquer vetor incorreto $\mathbf{c} \in \mathbb{R}^{d_v}$ do livro de códigos:** apenas a componente ao longo de $\mathbf{c}$ compete com o valor verdadeiro $\mathbf{v}_j$, e essa projeção 1D tem variância:
  $$\textrm{Var}\big(\mathbf{c}^\top (\mathbf{S}\mathbf{k}_j - \mathbf{v}_j)\big) = \frac{n - 1}{d_k\, d_v}$$

<!--en:9fdd3f65-->
- **A lei de elementos $O(d_k d_v)$:** com $d_v = d_k$, dobrar $d_k$ **quadruplica** os elementos de estado $d_k^2$ e **quadruplica** o número de pares recuperados com $\sim 95\%$ de acurácia ($32 \to 128 \to 512$ pares).

<!--en:c451bfd7-->
::: {.slide title="Armadilha: Correlação entre Chaves Cria um Piso Irredutível"}

<!--en:5ea86018-->
[Interferência Anisotrópica]{.kicker}

<!--en:514aa53b-->
- **Piso de sobreposição não nulo:** quando chaves compartilham uma direção comum $\mathbf{c}$ com peso $\rho > 0$, o piso $(n - 1)\rho^4$ nunca encolhe quando $d_k \to \infty$.

<!--en:6b04a845-->
- **Colapso empírico:** em $d_k = 64, \rho = 0.5$, a recuperação de 64 pares cai de $1.00$ para $0.49$.

<!--en:1bf73291-->
::: {.slide title="Memória com Interferência Limitada via Decaimento Dependente da Entrada"}

<!--en:3fc613cb-->
[Esquecendo Pares Obsoletos]{.kicker}

<!--en:aa7c9867-->
- **Janela deslizante efetiva:** com decaimento constante $a$, um par escrito $\ell$ passos atrás carrega peso $a^\ell$, somando $\frac{1}{1 - a}$ ($10$ pares em $a = 0.9$; $100$ pares em $a = 0.99$).

<!--en:88fafa97-->
- **Interferência estacionária limitada:** os pesos ao quadrado somam $\frac{1}{1 - a^2}$, limitando a interferência quadrática esperada em qualquer comprimento $T$ por $\frac{1}{(1 - a^2)d_k}$.

<!--en:2259d6f9-->
::: {.slide title="Mamba e Mamba-2 como Recorrências de Estado Matricial com Decaimento"}

<!--en:aed72d15-->
[Unificando SSMs e Atenção Linear]{.kicker}

<!--en:b2b5f05e-->
Empilhar os $H$ estados de canal $\mathbf{h}_t^{(c)} \in \mathbb{R}^N$ do SSM seletivo do Mamba (§{sec_mamba}) como linhas de uma matriz $\mathbf{S}_t \in \mathbb{R}^{H \times N}$ expõe exatamente a mesma estrutura de memória por produto externo:

<!--en:aa44cf48-->
| Arquitetura | Valor $\mathbf{v}_t$ | Chave $\mathbf{k}_t$ e consulta $\mathbf{q}_t$ | Estrutura de decaimento sobre $\mathbf{S}_{t-1} \in \mathbb{R}^{d_v \times d_k}$ |

<!--en:f15cde86-->
| **Atenção linear** | $\mathbf{v}_t \in \mathbb{R}^{d_v}$ | $\mathbf{k}_t, \mathbf{q}_t \in \mathbb{R}^{d_k}$ | Sem decaimento ($a_t = 1$) |

<!--en:01458323-->
| **RetNet** | $\mathbf{v}_t \in \mathbb{R}^{d_v}$ | $\mathbf{k}_t, \mathbf{q}_t \in \mathbb{R}^{d_k}$ | Escalar fixo $a \in (0, 1)$ por cabeça |

<!--en:086dc0b2-->
| **Mamba-2 / GLA escalar** | $\mathbf{v}_t \in \mathbb{R}^{d_v}$ | $\mathbf{k}_t, \mathbf{q}_t \in \mathbb{R}^{d_k}$ | Escalar dependente da entrada $a_t \in (0, 1)$ por cabeça |

<!--en:9588f14f-->
| **GLA com decaimento vetorial** | $\mathbf{v}_t \in \mathbb{R}^{d_v}$ | $\mathbf{k}_t, \mathbf{q}_t \in \mathbb{R}^{d_k}$ | Por coordenada de chave $\mathbf{S}_{t-1}\textrm{diag}(\boldsymbol{\alpha}_t)$ ($\boldsymbol{\alpha}_t \in (0, 1)^{d_k}$) |

<!--en:2e9a9697-->
| **Mamba-1 (§{sec_mamba})** | $\boldsymbol{\Delta}_t \odot \mathbf{x}_t \in \mathbb{R}^H$ | $\mathbf{B}_t, \mathbf{C}_t \in \mathbb{R}^N$ | Matriz completa elemento a elemento $\mathbf{E}_t = \exp(\textrm{diag}(\boldsymbol{\Delta}_t)\boldsymbol{\Lambda})$ |

<!--en:4ebdb208-->
::: {.slide title="Dualidade de Espaço de Estados (SSD): Recorrência vs. Dual Mascarado"}

<!--en:37aa3886-->
[Formas Primal e Dual]{.kicker}

<!--en:7a0e571c-->
- **Dualidade de espaço de estados (Dao & Gu, 2024):** a recorrência primal de custo $O(T d_v d_k)$, $\mathbf{S}_t = a_t \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top$, e a forma dual de atenção linear com máscara causal de custo $O(T^2 d)$ calculam exatamente a mesma saída $\mathbf{Y}$ com $L_{ts} = \prod_{r=s+1}^t a_r$.

<!--en:5d9bdb44-->
::: {.slide title="Estrutura Semisseparável em Blocos e Treinamento em Blocos"}

<!--en:a1391d3c-->
[Divisão em Blocos Eficiente em Hardware]{.kicker}

<!--en:3e604d70-->
Particionar $T$ tokens em $T/m$ blocos de comprimento $m$ combina GEMMs em Tensor Cores com escalonamento linear:

<!--en:13cebff9-->
1. **Intrabloco (blocos diagonais azuis $m \times m$):** avalia $(\mathbf{L}_{\text{diag}} \odot \mathbf{Q}_c \mathbf{K}_c^\top)\mathbf{V}_c$ em paralelo em todos os blocos via multiplicação de matrizes em lote.

<!--en:ca65f455-->
2. **Varredura entre blocos (blocos laranja fora da diagonal):** como $L_{ts}$ se fatora nas fronteiras entre blocos, todo bloco fora da diagonal de $\mathbf{L}$ tem **posto $1$** (e posto $\le d_k$ em $\mathbf{L}\odot\mathbf{Q}\mathbf{K}^\top$). Fazer a varredura dos estados $d_v \times d_k$ ao final de cada bloco $\mathbf{S}^{(c)} = \gamma^{(c)}\mathbf{S}^{(c-1)} + \text{writes}^{(c)}$ ao longo de $T/m$ blocos leva $\lceil\log_2(T/m)\rceil$ rodadas.

<!--en:5e3e535d-->
3. **Leitura do estado passado:** soma $(a_1\cdots a_t)\mathbf{S}^{(c-1)}\mathbf{q}_t$ a cada posição do bloco.

<!--en:cc29b9e4-->
::: {.slide title="Verificando a Equivalência das Formas Recorrente, Dual e em Blocos"}

<!--en:1b718c47-->
[Verificação Numérica]{.kicker}

<!--en:6b4b4ab2-->
Comparando `linear_attention_recurrent` sequencial, `linear_attention_dual` completa $T \times T$ e `chunked_linear_attention` ($m \in \{16, 64, 256\}$) em $T = 512, d_k = d_v = 64$:

<!--en:0af3e80b-->
Os três algoritmos coincidem com erro relativo de $\sim 10^{-6}$, enquanto a divisão em blocos reduz o pico de memória de trabalho de $O(T^2)$ para $O(Tm + (T/m)d_v d_k)$.

<!--en:3f70b439-->
::: {.slide title="O Misturador de Sequência de Atenção Linear com Portas (GLA)"}

<!--en:dc7d6db5-->
[Arquitetura da Camada]{.kicker}

<!--en:5ea195b5-->
- **Convolução causal de largura 4 + SiLU:** associa tokens adjacentes de chave e valor $(t-1, t)$ antes da escrita por produto externo.

<!--en:956f11f4-->
- **$\mathbf{Q}, \mathbf{K}$ normalizados em $\ell_2$ e decaimentos log-uniformes:** impõem chaves de norma unitária e distribuem horizontes iniciais por cabeça $\tau_h \in [4, 256]$.

<!--en:354fabcf-->
- **RMSNorm por cabeça e porta SiLU:** estabilizam a escala da leitura antes da projeção de saída $\mathbf{W}_o$.

<!--en:8532f0d7-->
::: {.slide title="Configuração do Benchmark de Recuperação Associativa de Múltiplas Consultas"}

<!--en:00ffc4b0-->
[Teste Sintético de Estresse]{.kicker}

<!--en:806ac4e2-->
Uma rede neural treinada obedece à lei de capacidade $O(d_k d_v)$ deduzida para chaves unitárias aleatórias? Testamos na **recuperação associativa de múltiplas consultas** (Arora et al., 2024):

<!--en:a4f0b65c-->
- **Formato da sequência:** apresentar $n$ pares chave–valor (tokens de chave distintos dentre $128$ chaves possíveis, cada um seguido por um token de valor dentre $4$ classes), depois tokens de preenchimento e, por fim, todas as $n$ chaves novamente em permutação aleatória como consultas.

<!--en:a66ce3e5-->
::: {.slide title="Variando os Elementos de Estado com Contagem Constante de Parâmetros"}

<!--en:a69fdbcb-->
[Projeto Experimental e Resultados]{.kicker}

<!--en:7809603f-->
Fixamos um `SeqLM` de 2 blocos com largura $d = 32$ (cerca de $37{,}000$ parâmetros) e particionamos a largura em $h \in \{8, 4, 2\}$ cabeças de dimensão $d_h = 32/h \in \{4, 8, 16\}$. Cada cabeça mantém uma matriz $d_h \times d_h$, de modo que o total de elementos de estado por camada escala como $h \cdot d_h^2 \in \{128, 256, 512\}$ com **contagem de parâmetros quase idêntica**:

<!--en:da2dcc75-->
::: {.slide title="A GLA Treinada Obedece à Lei de Capacidade Matricial — Até a Reassociação"}

<!--en:691c7277-->
[Interpretando a Recuperação e Próximo Passo]{.kicker}

<!--en:5645bf42-->
As curvas de recuperação de múltiplas consultas confirmam a lei teórica de escalonamento e expõem uma falha remanescente:

<!--en:9f5fb2eb-->
- **A capacidade escala com os elementos de estado $h \cdot d_h^2$:** em $4$ pares, todas as três configurações de cabeças atingem acurácia $\ge 98\%$. Em $64$ pares, dobrar os elementos de estado de $128$ ($8 \times 4^2$) para $256$ ($4 \times 8^2$) eleva a recuperação de $\sim 0.50$ para $\sim 0.75$ — praticamente dobrando o número de pares recuperados em um nível fixo de acurácia sem acrescentar um único parâmetro treinável.

<!--en:1102ea04-->
- **A falha da sobrescrita aditiva:** como $\mathbf{S}_t = a_t \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top$ apenas *soma* produtos externos, associar uma chave existente $\mathbf{k}$ a um novo valor $\mathbf{v}^{\text{new}}$ retorna uma superposição dos valores antigo e novo. Ensinar o estado matricial a **ler antes de escrever** é o objetivo da §{sec_deltanet}.

<!--en:3245cd82-->
::: {.slide title="Teste de Conceitos: Capacidade, Memória em Blocos e Dualidade"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:aa6b5a39-->
Resolva as três questões a seguir:

<!--en:5916cec1-->
1. Em largura $d = 256$, compare os elementos de estado por camada de uma camada `GatedLinearAttention` de 8 cabeças ($d_h = 32$) com os de uma camada de 4 cabeças ($d_h = 64$). Qual comporta mais pares chave–valor, e por qual fator?

<!--en:793b0633-->
2. Para uma cabeça com $T = 4{,}096$ e $d_k = d_v = 64$ em `float32` ($4$ bytes), quanta memória ocupa a máscara dual completa $T \times T$, $\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top$, em comparação com a avaliação em blocos com tamanho de bloco $m = 64$?

<!--en:6a3e45e9-->
3. Sob um decaimento constante $a = 0.95$, qual é o número efetivo de pares passados $1/(1 - a)$ retidos, e qual é a máxima interferência quadrática esperada $1/((1 - a^2)d_k)$ em $d_k = 64$?

<!--en:557b98b6-->
**Respostas:**

<!--en:803a563c-->
1. $8$ cabeças de $32 \times 32$ comportam $8 \times 1{,}024 = \mathbf{8{,}192\text{ entries}}$; $4$ cabeças de $64 \times 64$ comportam $4 \times 4{,}096 = \mathbf{16{,}384\text{ entries}}$ — **duas vezes mais elementos de estado e $\sim 2\times$ a capacidade de pares** exatamente com o mesmo número de parâmetros em $W_{qkv}$.

<!--en:3b09942a-->
2. Matriz dual completa: $4{,}096^2 \times 4\text{ B} = \mathbf{64\text{ MB}}$; em blocos ($64$ blocos de máscaras $64 \times 64$ + $64$ estados de bloco de $64 \times 64$): $2 \times 64 \times 64^2 \times 4\text{ B} = \mathbf{2\text{ MB}}$ ($32\times$ menor, escalando linearmente com $T$).

<!--en:056b13fc-->
3. Janela efetiva: $1/(1 - 0.95) = \mathbf{20\text{ pairs}}$; limite estacionário de interferência: $1 / ((1 - 0.95^2) \times 64) \approx 1 / (0.0975 \times 64) \approx \mathbf{0.16}$.

<!--en:633073dc-->
::: {.slide title="Resumo: Recorrências de Estado Matricial e Atenção Linear"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:155c8c60-->
| Propriedade / mecanismo | Forma matemática | Papel de escalonamento e modelagem |

<!--en:64c7f360-->
| **Memória por produto externo** | $\mathbf{S}_t = \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top \in \mathbb{R}^{d_v \times d_k}$, $\mathbf{y}_t = \mathbf{S}_t \mathbf{q}_t$ | Equivalência com atenção linear causal $\sum_{s \le t} (\mathbf{k}_s^\top \mathbf{q}_t)\mathbf{v}_s$ |

<!--en:cd63b668-->
| **Interferência com chaves aleatórias** | $\mathbb{E}\|\mathbf{S}\mathbf{k}_j - \mathbf{v}_j\|^2 = (n - 1)/d_k$ | Erro isotrópico projeta-se no livro de códigos com variância $(n-1)/(d_k d_v)$ |

<!--en:583391e8-->
| **Escalonamento da capacidade de recuperação** | $n_{\max} \propto d_k d_v$ por cabeça ($d^2 / h$ por camada) | Menos cabeças mais largas armazenam proporcionalmente mais pares com mesmos parâmetros |

<!--en:e7a535fd-->
| **Dualidade de espaço de estados (SSD)** | $\mathbf{Y} = (\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top)\mathbf{V}$, $L_{ts} = \prod_{r=s+1}^t a_r$ | Unifica recorrência matricial com decaimento e atenção linear mascarada |

<!--en:de2f4c6a-->
| **Treinamento em blocos** | GEMMs diagonais de tamanho $m$ + varredura de $(T/m)$ passos | Explora blocos fora da diagonal de posto 1 para memória $O(T)$ e velocidade em Tensor Cores |
