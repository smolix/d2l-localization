<!--en:af0fe3df-->
# Consultas, Chaves e Valores

<!--en:c52a8f04-->
Uma rede neural recorrente (:numref:`sec_rnn`) comprime tudo o que leu em um vetor de estado de tamanho fixo antes de saber quais detalhes uma predição posterior exigirá. Por exemplo, um modelo recorrente com dimensão oculta 768 lendo 1024 tokens precisa resumir todas as 1024 posições em 768 números.

<!--en:c1071ac6-->
Um banco de dados evita a compressão prematura armazenando os registros literalmente e decidindo o que recuperar apenas quando chega uma consulta (query). Contudo, uma busca exata em banco de dados é descontínua: dados os pares chave–valor $\mathcal{D}=\{(2,10),(5,20)\}$, a consulta exata $q=5$ retorna $20$, ao passo que $q=4$ não corresponde a nenhuma chave. Para treinar com descida de gradiente, substituímos a busca rígida por uma busca *suave* (soft lookup), que pontua cada chave — digamos, pela distância quadrática negativa $a(q,k)=-(q-k)^2$ — e converte as pontuações em pesos convexos por meio de um softmax. Em $q=4$, as pontuações para as chaves $2$ e $5$ são $-4$ e $-1$, produzindo pesos $e^{-4}/(e^{-4}+e^{-1}) \approx 0.05$ e $0.95$, e um valor ponderado $0.05 \cdot 10 + 0.95 \cdot 20 \approx 19.5$. A saída varia suavemente com a consulta, escala para qualquer número de registros armazenados e dispensa um gargalo de tamanho fixo antes da consulta.

<!--en:00de58de-->
Essa busca diferenciável de chave–valor é o *mecanismo de atenção* :cite:`Bahdanau.Cho.Bengio.2014`. Primeiro formulamos o pooling de atenção para consultas, chaves e valores vetoriais e, em seguida, examinamos seu precursor clássico não paramétrico, a regressão por kernel de Nadaraya–Watson, na qual um único parâmetro de largura de banda controla a nitidez da busca.

<!--en:347f47f9-->
## Atenção como Busca Diferenciável

<!--en:1a70b45a-->
Seja $\mathcal{D} \stackrel{\textrm{def}}{=} \{(\mathbf{k}_1, \mathbf{v}_1),
\ldots, (\mathbf{k}_m, \mathbf{v}_m)\}$ um banco de dados de $m$ pares chave–valor, com chaves $\mathbf{k}_i \in \mathbb{R}^{d}$ e valores $\mathbf{v}_i \in
\mathbb{R}^{d_v}$. Dada uma consulta $\mathbf{q} \in \mathbb{R}^{d}$, o *pooling de atenção* retorna uma soma ponderada dos valores:

<!--en:7cf1aaaf-->
em que $\alpha(\mathbf{q},\mathbf{k}_i) \ge 0$ e $\sum_{i=1}^m
\alpha(\mathbf{q},\mathbf{k}_i) = 1$. A saída é, portanto, uma combinação convexa dos valores, interpolando entre a busca exata (um vetor de pesos *one-hot*) e o pooling médio (pesos uniformes $1/m$).

<!--en:85f808ce-->
Para mapear pontuações de compatibilidade reais arbitrárias $a(\mathbf{q},
\mathbf{k}_i)$ em pesos convexos, aplicamos a função softmax (:numref:`sec_softmax`):

<!--en:28d893ff-->
Como $\alpha_i = 1 / \big(1 + \sum_{j \neq i} e^{a_j - a_i}\big)$, os pesos dependem apenas das diferenças de pontuação $a_j - a_i$ e são invariantes à adição de uma constante em todas as chaves. Tanto o softmax quanto a combinação linear são diferenciáveis em relação a $\mathbf{q}$, $\mathbf{k}_i$ e $\mathbf{v}_i$.

<!--en:4ba4e9fd-->
Como um exemplo vetorial concreto, tome $a(\mathbf{q}, \mathbf{k}) = -\|\mathbf{q}

<!--en:884264f4-->
- \mathbf{k}\|^2$ com consulta $\mathbf{q} = (1, 1)$, chaves $\mathbf{k}_1 = (1,
1)$, $\mathbf{k}_2 = (2, 1)$, $\mathbf{k}_3 = (0, 0)$ e valores $\mathbf{v}_1 = (1, 3)$, $\mathbf{v}_2 = (0, 0)$, $\mathbf{v}_3 = (4, 1)$. As pontuações são $0$, $-1$ e $-2$, resultando nos pesos softmax $(1, e^{-1}, e^{-2}) / (1 + e^{-1} + e^{-2}) \approx (0.67, 0.24, 0.09)$ e na saída

<!--en:b5e43445-->
Observe duas propriedades ilustradas na :numref:`fig_qkv`. Primeiro, embora $\mathbf{k}_1$ corresponda exatamente a $\mathbf{q}$, ela recebe apenas dois terços do peso; reescalonar as pontuações por um fator de $10$ (para $0, -10, -20$) concentra $99.995\%$ do peso em $\mathbf{k}_1$. Assim, a magnitude das pontuações governa o quão nitidamente o softmax se compromete. Segundo, embora $\mathbf{v}_2 = (0, 0)$ adicione zero à soma, seu peso de $0.24$ ainda puxa a saída em direção à origem ao diluir os demais valores.

<!--en:94d3274c-->
![Busca suave da consulta $\mathbf{q} = (1, 1)$ em três pares chave–valor, com chaves $(1, 1)$, $(2, 1)$, $(0, 0)$ e valores $(1, 3)$, $(0, 0)$, $(4, 1)$. As pontuações $s_i = -\|\mathbf{q} - \mathbf{k}_i\|^2$ tornam-se pesos softmax $\alpha_i$ que somam um (à esquerda), e a saída $\mathbf{o} \approx (1.0, 2.1)$ é a soma ponderada dos valores, um ponto no interior do triângulo cujos vértices são os valores (à direita).](../img/mdl-attention-soft-lookup.svg)

<!--en:34483fb8-->
A regra de atenção :eqref:`eq_attention_pooling` aplica-se sem alterações a qualquer número de registros $m$, permitindo que uma única camada processe sequências de comprimento arbitrário sem comprimi-las em um estado de tamanho fixo. O custo desloca-se para a memória: enquanto uma camada recorrente de largura 768 mantém 768 números, uma camada de atenção de 12 cabeças do GPT-2 small ($d = 64$ por cabeça) sobre 1024 tokens armazena $2 \times 1{,}024 \times 64 = 131{,}072$ elementos de chave e valor por cabeça, ou cerca de $1.6 \times 10^6$ números ao longo de todas as 12 cabeças.

<!--en:f957e553-->
## Pooling de Atenção com Kernels Fixos

<!--en:265b8c11-->
Muito antes do aprendizado profundo, a *regressão por kernel de Nadaraya–Watson* :cite:`Nadaraya.1964,Watson.1964` já utilizava a :eqref:`eq_attention_pooling` para regressão não paramétrica, tratando as entradas de treinamento como chaves, os rótulos de treinamento como valores e um kernel de similaridade fixo como regra de pontuação.

<!--en:d880db0d-->
### Kernels e o Estimador de Nadaraya–Watson

<!--en:bf1acd80-->
Dado um kernel de similaridade não negativo $K(\mathbf{q}, \mathbf{k})$, tal como o kernel gaussiano com *largura de banda* (bandwidth) $\sigma > 0$,

<!--en:1797c97f-->
a normalização sobre as chaves produz o *estimador de Nadaraya–Watson*:

<!--en:515d2a21-->
Para qualquer kernel estritamente positivo, a :eqref:`eq_nadaraya-watson` equivale à atenção softmax da :eqref:`eq_softmax_attention` com pontuação $a(\mathbf{q}, \mathbf{k})
= \log K(\mathbf{q}, \mathbf{k})$. Para o kernel gaussiano, $a(\mathbf{q},
\mathbf{k}) = -\|\mathbf{q} - \mathbf{k}\|^2 / (2\sigma^2)$, o que recupera nosso exemplo de abertura quando $2\sigma^2 = 1$. Sob condições de regularidade sobre a densidade e a função alvo, à medida que $m \to \infty$ e $\sigma \to 0$ em uma taxa apropriada, $f(\mathbf{q})$ converge para a esperança condicional $\mathbb{E}[y \mid \mathbf{q}]$ :cite:`mack1982weak`.

<!--en:85398a97-->
### A Largura de Banda

<!--en:db1f1f8b-->
Para ver como a largura de banda $\sigma$ controla o estimador, sorteamos $n = 40$ observações de treinamento ruidosas de $y = 2\sin(x) + x + \epsilon$ com $\epsilon
\sim \mathcal{N}(0, 1)$ em $[0, 5)$ e avaliamos as predições em uma grade densa.

<!--en:e296f2df-->
A implementação calcula todas as distâncias consulta–chave par a par, avalia o kernel gaussiano, normaliza cada linha de consulta e multiplica por `y_train`.

<!--en:a5e6c63a-->
À medida que $\sigma \to 0$, todo o peso se concentra no ponto de treinamento mais próximo (interpolação de 1 vizinho mais próximo); à medida que $\sigma \to \infty$, todos os pesos se aproximam de $1/n$ (a média amostral global). Traçamos $\sigma \in \{0.1, 0.5,
2.0\}$ abaixo.

<!--en:7b82baf1-->
Uma largura de banda estreita ($\sigma = 0.1$) causa sobreajuste aos rótulos ruidosos individuais, enquanto uma largura de banda ampla ($\sigma = 2.0$) suaviza em excesso em direção a uma reta horizontal. O valor intermediário $\sigma = 0.5$ acompanha de perto a curva verdadeira, exceto perto das fronteiras, onde todos os vizinhos ficam de um único lado. Na prática, $\sigma$ pode ser escolhido por validação cruzada *leave-one-out*, o que exige apenas zerar a diagonal da matriz de pesos e renormalizar suas linhas (Exercício :exref:`ex_queries-keys-values-learned-metric`).

<!--en:14809aef-->
De forma mais ampla, $1/\sigma^2$ atua como uma temperatura inversa que multiplica as pontuações brutas $-\tfrac{1}{2}(q - k)^2$ antes do softmax. Aumentar a escala das pontuações estica as diferenças entre pares e leva o softmax em direção a uma busca *one-hot*; reduzir a escala das pontuações comprime essas diferenças e leva o softmax em direção à média uniforme. Veremos esse mesmo escalonamento por temperatura na atenção por produto escalar (:numref:`sec_attention-scoring-functions`).

<!--en:45db0849-->
## Pesos de Atenção como Diagnóstico

<!--en:3e3b98d5-->
Como cada linha da matriz de atenção $\mathbf{A}$ é uma distribuição de probabilidade sobre as chaves, traçar $\mathbf{A}$ como um mapa de calor mostra quais chaves cada consulta examina.

<!--en:d3a79b80-->
Em $\sigma = 0.1$, o peso concentra-se em uma faixa diagonal estreita em torno das entradas de treinamento mais próximas; em $\sigma = 2.0$, o peso espalha-se amplamente pelo conjunto de dados: nenhum peso excede cerca do dobro do valor uniforme $1/40 = 0.025$; os maiores, em torno de $0.05$, pertencem às consultas nas extremidades, cujas chaves distantes ainda recebem apenas cerca de $0.002$.

<!--en:48cfc3c4-->
Duas ressalvas aplicam-se ao inspecionar mapas de calor de atenção em redes profundas:

<!--en:12500eef-->
1. **Os pesos mostram para onde uma camada olha, não o que ela transmite:** uma chave pode receber um peso de atenção elevado mesmo que seu vetor de valor seja nulo (como em $\mathbf{v}_2 = (0, 0)$ no nosso exemplo vetorial) ou pertença ao espaço nulo de projeções posteriores. Verificar o papel causal de uma cabeça exige experimentos intervencionais (:numref:`sec_what-attention-computes`).

<!--en:b73e3f57-->
2. **Kernels fixos impõem uma métrica de similaridade estática:** na :eqref:`eq_nadaraya-watson`, toda consulta usa a mesma distância euclidiana no espaço de entrada. Na modelagem de sequências, porém, a relevância depende do contexto e da tarefa — um verbo pode precisar de seu sujeito sintático vários tokens distante. Camadas de atenção aprendidas, portanto, projetam as entradas em espaços treináveis de consultas, chaves e valores antes da pontuação.

<!--en:30ac03ff-->
## Resumo

<!--en:940d33e8-->
O pooling de atenção calcula uma combinação convexa de vetores de valor $\sum_i \alpha(\mathbf{q}, \mathbf{k}_i)\mathbf{v}_i$, cujos pesos softmax $\alpha(\mathbf{q}, \mathbf{k}_i)$ interpolam suavemente entre a busca exata em dicionário e o pooling médio uniforme. Diferentemente de um estado recorrente de tamanho fixo, a atenção acessa diretamente todos os pares chave–valor armazenados usando uma regra independente do número de pares $m$, ao passo que a memória de trabalho cresce linearmente com $m$. A regressão por kernel de Nadaraya–Watson corresponde ao pooling de atenção com um kernel fixo de similaridade euclidiana cuja largura de banda $\sigma$ atua como uma temperatura do softmax que governa o compromisso entre viés e variância. Embora mapas de calor de atenção visualizem alinhamentos consulta–chave, ir além da distância fixa no espaço de entrada requer projeções treináveis e funções de pontuação aprendidas.

<!--en:2294243a-->
## Exercícios

<!--en:269b9cdf-->
1. **Uma média de dois valores.** Sejam as chaves $\mathbf{k}_1, \ldots,
   \mathbf{k}_m$ ortonormais e seja a pontuação $a(\mathbf{q},
   \mathbf{k}) = \mathbf{q}^\top \mathbf{k}$ com os pesos da :eqref:`eq_softmax_attention`.
    1. Para a consulta $\mathbf{q} = c\,(\mathbf{k}_a + \mathbf{k}_b)$ com $c > 0$, calcule todos os $m$ pesos e mostre que a saída tende a $\tfrac{1}{2}(\mathbf{v}_a + \mathbf{v}_b)$ quando $c \to \infty$.
    1. Quão grande deve ser $c$ para que as duas chaves selecionadas recebam pelo menos 99% do peso total quando $m = 10$?
    1. Suponha agora que as chaves sejam ortogonais com $\|\mathbf{k}_b\| =
       2\,\|\mathbf{k}_a\|$. Encontre uma consulta que novamente calcule a média de $\mathbf{v}_a$ e $\mathbf{v}_b$, e indique o que $\mathbf{q} = c\,(\mathbf{k}_a + \mathbf{k}_b)$ retorna no lugar disso quando $c \to \infty$.

    *Adaptado de Stanford CS224N, [Assignment 4](https://web.stanford.edu/class/cs224n/assignments_w25/a4.pdf), Problemas 1(b) e 1(c).*
   :exlabel:`ex_queries-keys-values-average-two-values`

<!--en:60f4a429-->
1. [code] **Número efetivo de chaves.** Para os pesos $\alpha_i(q)$ de uma consulta, defina o número efetivo de chaves $n_{\textrm{eff}}(q) = 1 / \sum_i \alpha_i(q)^2$.
    1. Sejam os valores $y_i = g(x_i) + \epsilon_i$ com ruído independente de variância $s^2$, mantendo as chaves fixas. Mostre que a variância da estimativa da :eqref:`eq_nadaraya-watson` em $q$ é $s^2 / n_{\textrm{eff}}(q)$.
    1. Calcule $n_{\textrm{eff}}$ em cada consulta de `x_val` a partir dos pesos retornados por `nadaraya_watson`, para cada largura de banda em `sigmas`, e trace as três curvas. Em seguida, sorteie novamente o ruído em `y_train` 200 vezes mantendo `x_train` fixo, e compare o desvio padrão da estimativa em cada consulta com $1 / \sqrt{n_{\textrm{eff}}(q)}$.

<!--en:1878df0a-->
1. [code] **O gradiente da atenção.** ● Suponha que $a(\mathbf{q},
   \mathbf{k}_i) = \mathbf{q}^\top \mathbf{k}_i$ e que $\mathbf{k}_i =
   \mathbf{v}_i$ para $i = 1, \ldots, m$. Denote por $p(\mathbf{k}_i;
   \mathbf{q})$ a distribuição sobre as chaves definida pela normalização softmax da :eqref:`eq_softmax_attention`.
    1. Prove que
       $$\nabla_{\mathbf{q}} \mathop{\textrm{Attention}}(\mathbf{q}, \mathcal{D}) = \textrm{Cov}_{p(\mathbf{k}_i; \mathbf{q})}[\mathbf{k}_i].$$
    1. Conclua que essa matriz jacobiana é positiva semidefinida e determine para quais bancos de dados ela é a matriz nula.
    1. Seja $\mathbf{q} = c\,\mathbf{u}$ para uma direção fixa $\mathbf{u}$ na qual exatamente uma chave atinge a maior pontuação $\mathbf{u}^\top \mathbf{k}_i$. Encontre o limite da matriz jacobiana quando $c \to \infty$ e indique o que isso implica para o treinamento da consulta por descida de gradiente.
    1. Verifique a identidade e o limite com diferenciação automática em um banco de dados aleatório com $m = 8$ e $d = 4$.

<!--en:c06772d1-->
1. [code] **Busca suave como recuperação.** ● Construa um banco de dados de $m$ chaves sorteadas uniformemente da esfera unitária em $\mathbb{R}^{16}$, tendo como valor $\mathbf{v}_i$ o indicador *one-hot* do índice $i$, e pondere-as com o kernel gaussiano de largura de banda $\sigma$ normalizado como na :eqref:`eq_nadaraya-watson`, de modo que a saída seja o vetor de pesos. Consulte com uma cópia ruidosa $\mathbf{q} = \mathbf{k}_i +
   \boldsymbol{\epsilon}$ de uma chave armazenada, com $\boldsymbol{\epsilon} \sim
   \mathcal{N}(\mathbf{0}, \tau^2 \mathbf{I})$.
    1. Mostre que o maior peso vai para a chave mais próxima da consulta para todo $\sigma > 0$, de modo que a largura de banda não afeta qual índice vence, mas afeta a fração do peso que o vencedor recebe.
    1. Sem ruído, o peso na chave correta é
       $$\alpha_i = \frac{1}{1 + \sum_{j \neq i} \exp\big(-\|\mathbf{k}_i - \mathbf{k}_j\|^2 / 2\sigma^2\big)}.$$
       Aproxime $\mathbf{k}_i^\top \mathbf{k}_j \approx 0$ para vetores unitários aleatórios, de modo que $\|\mathbf{k}_i - \mathbf{k}_j\|^2 \approx 2$, e deduza a largura de banda na qual $\alpha_i$ cai para $0.9$ para $m = 20$ e para $m = 200$. Como $\sigma$ deve diminuir à medida que $m$ cresce?
    1. Uma busca cuja saída a camada seguinte possa utilizar precisa concentrar a maior parte do peso em uma única chave, e não apenas a maior fatia. Considere a consulta recuperada quando $\alpha_i \geq 0.5$. Varra $\tau$ de $0$ a $1$ para $m = 20$ e $m = 200$, usando a largura de banda do item (b) para cada $m$, e trace a acurácia de recuperação em função de $\tau$. Calcule os pesos como o softmax da :eqref:`eq_softmax_attention` aplicado às pontuações $-\|\mathbf{q} - \mathbf{k}_j\|^2 / 2\sigma^2$. Explique por que um $m$ maior reduz a acurácia para um $\tau$ fixo, embora a distância da consulta à chave correta permaneça inalterada.

<!--en:c68ac9ce-->
1. [extended] **Uma métrica aprendida.** ● A regressão por kernel com distância aprendida :cite:`Weinberger.Tesauro.2007` substitui a similaridade fixa da :eqref:`eq_nadaraya-watson` por uma similaridade aprendida. Sorteie $n = 200$ entradas $\mathbf{x}_i$ uniformemente de $[0, 5]^5$ e rótulos $y_i =
   2\sin(x_{i1}) + x_{i1} + \epsilon_i$ com ruído gaussiano padrão, de modo que apenas a primeira coordenada importe. Pontue uma consulta contra uma chave por
   $$a(\mathbf{q}, \mathbf{k}) = -\tfrac{1}{2} \|\mathbf{W}(\mathbf{q} - \mathbf{k})\|^2, \qquad \mathbf{W} = \textrm{diag}(w_1, \ldots, w_5),$$
   normalize como na :eqref:`eq_softmax_attention` e ajuste $\mathbf{W}$ ao erro *leave-one-out*, no qual a estimativa em $\mathbf{x}_i$ exclui o par $(\mathbf{x}_i, y_i)$. Meça o erro de teste em $1000$ novas entradas em relação à função sem ruído.
    1. Ajuste o kernel isotrópico $w_1 = \cdots = w_5 = 1/\sigma$ por busca em grade sobre $\sigma$.
    1. Partindo da solução isotrópica, ajuste as cinco escalas por descida de gradiente. Compare as escalas aprendidas com a relevância de cada coordenada e compare o erro de teste com o do kernel isotrópico e o de um oráculo que utiliza apenas a primeira coordenada em sua melhor largura de banda.
    1. Compare os erros *leave-one-out* das métricas aprendida e oráculo com seus erros de teste e repita a comparação para $n = 1000$. O que o resultado revela sobre aprender uma similaridade a partir de uma amostra finita?
    1. Uma matriz completa $\mathbf{W} \in \mathbb{R}^{5 \times 5}$ aplica o mesmo mapeamento linear a consultas e chaves, enquanto a atenção aprendida as mapeia por matrizes separadas $\mathbf{W}_q$ e $\mathbf{W}_k$. Indique duas propriedades da pontuação $a$ que o mapeamento compartilhado garante e que mapeamentos separados perdem.
   :exlabel:`ex_queries-keys-values-learned-metric`

<!--en:afed111e-->
[Discussões](https://d2l.discourse.group/t/36768)

<!--en:8f9a1575-->
Consultas, Chaves e Valores: Da Suavização Não Paramétrica à Atenção<br>**busca diferenciável · combinações convexas · regressão por kernel de Nadaraya–Watson · largura de banda como temperatura**

<!--en:19722da5-->
::: {.slide title="Por Que Estados Recorrentes de Tamanho Fixo Perdem o Contexto Inicial"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:ba2c0c99-->
- **Lacuna concreta de capacidade:** em um modelo na escala do GPT-2 small ($d = 768$) lendo $n = 1{,}024$ tokens, as representações dos tokens contêm $1{,}024 \times 768 = 786{,}432$ números, enquanto um estado recorrente mantém apenas $768$ números.

<!--en:e16a9f13-->
- **Resumo prematuro:** uma RNN grava $\mathbf{h}_t$ no passo $t$ sem saber se o token $t$ será necessário $900$ passos adiante.

<!--en:0c1cf627-->
- **A alternativa do banco de dados:** armazenar todos os $m$ registros literalmente em memória $O(md)$ e recuperar os valores relevantes apenas quando chega uma **consulta**.

<!--en:3cf4ad1d-->
::: {.slide title="Por Que a Busca Exata em Banco de Dados Não Pode Ser Treinada"}

<!--en:aaa3d47e-->
[Da Busca Rígida à Busca Suave]{.kicker}

<!--en:71d62326-->
- **Busca rígida descontínua:** dado $\mathcal{D} = \{(2, 10), (5, 20)\}$, a consulta exata $q = 5$ retorna $20$, enquanto $q = 4$ não encontra correspondência (ou salta abruptamente no ponto médio $q = 3.5$).

<!--en:f70c40a8-->
- **Gradiente zero em toda parte:** como uma função degrau constante por partes é plana longe dos saltos, sua derivada em relação às consultas e às chaves é zero em quase toda parte.

<!--en:6e412a61-->
- **Relaxação diferenciável:** pontuar *cada* chave contra a consulta e retornar uma média suave ponderada por softmax de todos os valores armazenados.

<!--en:2632b703-->
::: {.slide title="Exemplo Resolvido: Busca Suave em Dois Registros Escalares"}

<!--en:a94b2d66-->
[Busca Suave Escalar]{.kicker}

<!--en:d404a4e6-->
- **Pontuação com distância quadrática negativa:** na consulta $q = 4$, as chaves $k_1 = 2$ e $k_2 = 5$ recebem pontuações $a_1 = -(4-2)^2 = -4$ e $a_2 = -(4-5)^2 = -1$.

<!--en:18b31f9b-->
- **Normalização via softmax:** exponenciar e dividir por $e^{-4} + e^{-1}$ resulta nos pesos $\alpha_1 \approx 0.047$ e $\alpha_2 \approx 0.953$.

<!--en:bb71774c-->
- **Soma convexa dos valores:**
  $$\textrm{Attention}(q=4, \mathcal{D}) = 0.047(10) + 0.953(20) \approx 19.53$$

<!--en:76aca579-->
::: {.slide title="Formalizando o Pooling de Atenção sobre Registros Vetoriais"}

<!--en:6f14e397-->
[Formulação Matemática]{.kicker}

<!--en:b478bf3a-->
- **Pooling de atenção:** sobre $m$ registros $\mathcal{D} = \{(\mathbf{k}_i, \mathbf{v}_i)\}_{i=1}^m$ com $\mathbf{q}, \mathbf{k}_i \in \mathbb{R}^d$ e $\mathbf{v}_i \in \mathbb{R}^{d_v}$:
  $$\textrm{Attention}(\mathbf{q}, \mathcal{D}) \stackrel{\textrm{def}}{=} \sum_{i=1}^m \alpha(\mathbf{q}, \mathbf{k}_i)\,\mathbf{v}_i \in \mathbb{R}^{d_v}$$

<!--en:662164db-->
- **Restrição do simplex:** $\alpha(\mathbf{q}, \mathbf{k}_i) \ge 0$ e $\sum_{i=1}^m \alpha(\mathbf{q}, \mathbf{k}_i) = 1$, confinando a saída à envoltória convexa de $\{\mathbf{v}_i\}$.

<!--en:cc17b57a-->
- **Espectro de interpolação:** pesos *one-hot* $\mathbf{e}_{i^*}$ recuperam a busca exata; pesos uniformes $1/m$ recuperam o pooling médio.

<!--en:5f49820d-->
::: {.slide title="Das Pontuações de Compatibilidade aos Pesos Softmax"}

<!--en:50e125bc-->
[Normalização Softmax]{.kicker}

<!--en:e5d08fee-->
- **Mapeamento softmax:** qualquer pontuação real de compatibilidade $a(\mathbf{q}, \mathbf{k}_i) \in \mathbb{R}$ é mapeada no simplex via:
  $$\alpha(\mathbf{q}, \mathbf{k}_i) = \frac{\exp(a(\mathbf{q}, \mathbf{k}_i))}{\sum_{j=1}^m \exp(a(\mathbf{q}, \mathbf{k}_j))}$$

<!--en:075e24ce-->
- **Invariância por translação:** somar qualquer constante independente da chave $c(\mathbf{q})$ a todas as pontuações se cancela, de modo que os pesos dependem apenas das diferenças $a_j - a_i$.

<!--en:1e29dadc-->
- **Estabilidade numérica:** subtrair $M = \max_j a_j$ limita todos os expoentes por $0$, evitando *overflow* ou *underflow* do tipo $0/0$.

<!--en:4c94dd5e-->
::: {.slide title="Exemplo Resolvido: Busca Suave Vetorial no Plano"}

<!--en:3a19eee9-->
[Busca Vetorial 2D]{.kicker}

<!--en:f017ce4e-->
- **Consulta $\mathbf{q} = (1, 1)$ sobre 3 registros:** sob $s_i = -\|\mathbf{q} - \mathbf{k}_i\|^2$, as chaves $(1,1)$, $(2,1)$ e $(0,0)$ obtêm pontuações $0, -1, -2$ e recebem pesos $(0.67, 0.24, 0.09)$.

<!--en:69cf01b8-->
- **Comprometimento imperfeito:** mesmo a correspondência exata $\mathbf{k}_1 = \mathbf{q}$ captura apenas $67\%$ do peso, a menos que as pontuações sejam reescalonadas para cima.

<!--en:7133a94c-->
- **Diluição por valor nulo:** o registro 2 tem valor $\mathbf{v}_2 = (0, 0)$, que soma zero ao total, mas absorve $24\%$ do peso e puxa $\mathbf{o} \approx (1.03, 2.09)$ em direção à origem.

<!--en:f8207474-->
::: {.slide title="Visão Geométrica: Envoltória Convexa dos Valores Armazenados"}

<!--en:5931bd17-->
[Geometria da Atenção]{.kicker}

<!--en:df99adcc-->
- **Invariante da envoltória convexa:** como $\alpha_i \ge 0$ e $\sum_{i=1}^m \alpha_i = 1$, a saída $\mathbf{o}$ fica estritamente confinada à envoltória convexa de $\{\mathbf{v}_1, \ldots, \mathbf{v}_m\}$ (o triângulo de vértices $(1,3)$, $(0,0)$ e $(4,1)$).

<!--en:796dea6f-->
- **Escalonamento das pontuações aguça o comprometimento:** multiplicar todas as pontuações por $10$ (para $0, -10, -20$) concentra $99.995\%$ do peso em $\mathbf{k}_1$, puxando $\mathbf{o}$ para o vértice $\mathbf{v}_1 = (1, 3)$.

<!--en:c6e49d00-->
- **Sem extrapolação:** a atenção softmax interpola entre os valores armazenados; ela jamais pode produzir um ponto fora de sua envoltória convexa.

<!--en:17b93f41-->
![A busca suave mapeia pontuações em pesos no simplex e produz um ponto dentro do triângulo dos valores.](../img/mdl-attention-soft-lookup.svg){.nostretch width=100%}

<!--en:06a0b949-->
::: {.slide title="Independência de Comprimento vs. Escalonamento Linear de Memória"}

<!--en:d94bd695-->
[Escalonamento de Sistemas]{.kicker}

<!--en:7bb3bd85-->
- **Regra independente do comprimento:** o operador de pooling de atenção $\sum_{i=1}^m \alpha(\mathbf{q}, \mathbf{k}_i)\mathbf{v}_i$ não possui parâmetros atrelados ao comprimento de contexto $m$.

<!--en:eab48098-->
- **Memória chave–valor linear:** para $m = 1{,}024$ no GPT-2 small ($d = 768, H = 12, d_h = 64$), uma cabeça armazena $2 \times 1{,}024 \times 64 = 131{,}072$ números em ponto flutuante ($1.57\text{M}$ ao longo das $12$ cabeças, contra $768$ em uma RNN).

<!--en:37b42a74-->
- **Acesso direto em 1 salto:** o token $m$ pontua o token $1$ diretamente via $\alpha(\mathbf{q}_m, \mathbf{k}_1)$, sem compressão recorrente.

<!--en:c1dcc233-->
::: {.slide title="Precursor Clássico: Regressão de Nadaraya–Watson"}

<!--en:1e32c07a-->
[Estatística Não Paramétrica (1964)]{.kicker}

<!--en:11a552e8-->
Muito antes do aprendizado profundo, Nadaraya (1964) e Watson (1964) formularam a regressão não paramétrica como pooling de atenção sobre um conjunto de dados de treinamento $\{(x_i, y_i)\}_{i=1}^n$:

<!--en:9bcfebbb-->
- **Identificação com o banco de dados:** as entradas de treinamento $x_i$ atuam como **chaves**, os rótulos de treinamento $y_i$ atuam como **valores** e o ponto de teste $q$ atua como **consulta**.

<!--en:6654a09a-->
- **Equivalência com a atenção softmax:** para qualquer kernel estritamente positivo $K(q, k) > 0$, normalizar $K(q, x_i)$ sobre as chaves é idêntico à atenção softmax com pontuação $a(q, k) = \log K(q, k) = -\|q - k\|^2 / (2\sigma^2)$.

<!--en:74878e44-->
- **Consistência estatística:** à medida que $n \to \infty$ e a largura de banda $\sigma \to 0$ em uma taxa apropriada, $f(q)$ converge para a verdadeira esperança condicional $\mathbb{E}[y \mid x = q]$.

<!--en:ea41f332-->
::: {.slide title="Benchmark Sintético e Implementação Vetorizada"}

<!--en:a4fbb6b9-->
[Implementação em Código]{.kicker}

<!--en:4a322a49-->
Sorteamos $n = 40$ observações ruidosas de $y = 2\sin(x) + x + \epsilon$ com $\epsilon \sim \mathcal{N}(0, 1)$ em $[0, 5)$ e calculamos todas as distâncias consulta–chave via *broadcasting*:

<!--en:5bdf5176-->
- **Matriz de distâncias por broadcasting:** `x_val[:, None] - x_train[None, :]` faz o *broadcasting* de `(50, 1)` contra `(1, 40)` para formar a matriz `(50, 40)` de diferenças par a par $q - k_i$.

<!--en:5af0a447-->
- **Normalização por linha:** `k / k.sum(1, keepdims=True)` normaliza cada linha de consulta sobre todas as $40$ chaves, e `attention_w @ y_train` calcula todas as $50$ predições em um único produto matriz–vetor.

<!--en:eff5268f-->
::: {.slide title="Como a Largura de Banda Controla o Compromisso entre Viés e Variância"}

<!--en:76c7c8c5-->
[Visualizando o Estimador]{.kicker}

<!--en:9a99010a-->
- **Largura de banda estreita ($\sigma = 0.1$):** baixo viés e alta variância; o peso concentra-se no ponto de treinamento mais próximo ($\to$ interpolação 1-NN quando $\sigma \to 0$), perseguindo picos individuais de ruído.

<!--en:b23941eb-->
- **Intermediária ($\sigma = 0.5$):** acompanha de perto a curva verdadeira $2\sin(x) + x$ no interior do domínio, ficando defasada apenas perto das fronteiras, onde todos os vizinhos estão de um mesmo lado.

<!--en:95e1c9f2-->
- **Largura de banda ampla ($\sigma = 2.0$):** alto viés e baixa variância; os pesos achatam-se em direção a $1/n$, suavizando em excesso rumo à média amostral global $\bar{y}$.

<!--en:be3c1440-->
::: {.slide title="Largura de Banda como Temperatura Inversa do Softmax"}

<!--en:7b16e109-->
[O Controle de Nitidez]{.kicker}

<!--en:0de8192f-->
- **Variância inversa como temperatura ($\beta = 1/\sigma^2$):**
  $$\alpha_i(q) = \mathrm{softmax}_i\!\left(\frac{1}{\sigma^2} \cdot \left(-\frac{1}{2}\|q - k_i\|^2\right)\right)$$

<!--en:b5341294-->
- **Temperatura baixa ($\sigma \to 0$, $1/\sigma^2$ grande):** estica as diferenças de pontuação entre pares $\Delta a / \sigma^2 \to \infty$, levando o softmax a uma busca **argmax one-hot**.

<!--en:7f9e7b88-->
- **Temperatura alta ($\sigma \to \infty$, $1/\sigma^2$ pequeno):** comprime as diferenças de pontuação em direção a zero, levando os pesos a uma média **uniforme $1/n$** (passar $\sigma: 2.0 \to 0.1$ multiplica as diferenças de pontuação por $400\times$).

<!--en:69afbca0-->
::: {.slide title="Número Efetivo de Chaves e Variância do Estimador"}

<!--en:94526b3d-->
[Diagnósticos Estatísticos]{.kicker}

<!--en:e66a440c-->
Quantas chaves contribuem efetivamente para a predição de uma consulta? Se $y_i = g(x_i) + \epsilon_i$ com ruído de observação independente $\textrm{Var}(\epsilon_i) = s^2$, a variância condicional da estimativa de atenção é:

<!--en:2bcca72a-->
- **Tamanho amostral efetivo $n_{\textrm{eff}}(q) \in [1, n]$:** mede quantos valores de treinamento entram efetivamente na média para a consulta $q$.

<!--en:cb736376-->
- **Limite one-hot ($\sigma \to 0$):** $\sum_i \alpha_i^2 = 1$ $\to$ $n_{\textrm{eff}}(q) = 1$, preservando toda a variância de ruído de uma única observação $s^2$.

<!--en:bc572e8a-->
- **Limite uniforme ($\sigma \to \infty$):** $\alpha_i = 1/n$ $\to$ $\sum_i \alpha_i^2 = 1/n$ $\to$ $n_{\textrm{eff}}(q) = n$, reduzindo a variância do ruído para $s^2/n$.

<!--en:fec6abe7-->
::: {.slide title="Inspecionando Mapas de Calor dos Pesos de Atenção"}

<!--en:9b77dc58-->
[Diagnósticos Visuais]{.kicker}

<!--en:7eb06795-->
- **Matriz estocástica por linhas:** cada linha de $\mathbf{A} \in \mathbb{R}^{n_q \times n_k}$ é uma distribuição de probabilidade sobre as chaves para uma consulta.

<!--en:f2c95b23-->
- **Faixa diagonal em $\sigma = 0.1$:** consultas e chaves ordenadas formam uma crista diagonal estreita na qual cada consulta examina apenas $2$–$3$ chaves locais.

<!--en:97515ffb-->
- **Camada difusa em $\sigma = 2.0$:** a massa de probabilidade espalha-se por quase todas as $40$ chaves, no máximo cerca do dobro do baseline uniforme $1/40 = 0.025$ (pico $\approx 0.05$ nas extremidades).

<!--en:7316f363-->
::: {.slide title="Armadilha 1: Consultas Fora do Intervalo e Underflow"}

<!--en:48ee3cb6-->
[Armadilhas Numéricas e Estatísticas]{.kicker}

<!--en:67310bb4-->
- **Saturação na envoltória convexa:** quando $q \to \infty$ além de $[0, 5)$, a chave de fronteira mais próxima $x_{\max}$ domina todas as demais, de modo que $f(q) \to y_{\max}$ (uma assíntota plana incapaz de acompanhar uma tendência linear).

<!--en:703af4ae-->
- **Underflow em float32 para `NaN`:** em $q = 15, \sigma = 0.5$, o expoente $-(q - x_i)^2/(2\sigma^2) < -200$ sofre *underflow* em `float32` com $\exp(-200) \to 0.0$, fazendo `k / k.sum()` avaliar `0.0 / 0.0 = NaN`.

<!--en:dc5c02ee-->
- **Correção:** passar as log-pontuações $-(q - k_i)^2/(2\sigma^2)$ diretamente para um `softmax` com subtração do máximo.

<!--en:04547451-->
::: {.slide title="Armadilha 2: Por Que Kernels Fixos e Mapas de Calor Enganam"}

<!--en:b088e25c-->
[Limites de Interpretabilidade e Modelagem]{.kicker}

<!--en:061bb831-->
Antes de construir camadas profundas de atenção, tenha em mente duas limitações fundamentais do pooling com kernel fixo:

<!--en:79b7426d-->
- **1. Os pesos de atenção mostram *para onde* uma camada olha, não *o que* ela transmite:** em nosso exemplo vetorial 2D, a chave $\mathbf{k}_2 = (2, 1)$ capturou $24\%$ do peso de atenção embora seu valor $\mathbf{v}_2 = (0, 0)$ não transmitisse nada. Em redes profundas, um token fortemente atendido cujo valor está no espaço nulo de projeções posteriores tem efeito causal zero.

<!--en:55652c32-->
- **2. Métricas fixas no espaço de entrada não capturam relevância sintática ou da tarefa:** Nadaraya–Watson mede a distância euclidiana $\|q - k\|^2$ nas coordenadas brutas de entrada com uma única largura de banda isotrópica $\sigma$.

<!--en:5734ac5e-->
- **Por que redes profundas aprendem projeções:** em linguagem ou visão, um verbo buscando seu sujeito ou um pronome buscando seu antecedente precisa de **projeções aprendidas de consulta, chave e valor** ($\mathbf{W}_q, \mathbf{W}_k, \mathbf{W}_v$) para que a tarefa defina a similaridade.

<!--en:254c6e82-->
::: {.slide title="Teste de Conceitos: Busca Suave, Largura de Banda e Escalonamento"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:793a3cfa-->
Resolva estas três questões a partir das equações de atenção softmax:

<!--en:6c0b2326-->
1. **Redução da largura de banda pela metade:** na largura de banda $\sigma$, duas chaves recebem pesos de atenção na razão $\alpha_1 / \alpha_2 = 2 : 1$. Se reduzirmos a largura de banda pela metade, para $\sigma / 2$, qual será a nova razão de pesos $\alpha_1' / \alpha_2'$?

<!--en:1047c934-->
2. **Média de chaves ortonormais:** sejam $\mathbf{k}_1, \ldots, \mathbf{k}_m$ ortonormais com pontuação por produto escalar $a(\mathbf{q}, \mathbf{k}_i) = \mathbf{q}^\top \mathbf{k}_i$. O que acontece com a saída da atenção para a consulta $\mathbf{q} = c\,(\mathbf{k}_1 + \mathbf{k}_2)$ quando $c \to \infty$?

<!--en:9657b2e1-->
3. **Desvanecimento do gradiente da consulta:** quando $c \to \infty$ e $\boldsymbol{\alpha}$ converge para um vetor *one-hot* em uma única chave vencedora, o que acontece com o gradiente $\nabla_{\mathbf{q}} \textrm{Attention}(\mathbf{q}, \mathcal{D})$?

<!--en:557b98b6-->
**Respostas:**

<!--en:70cf0cc0-->
1. **$16 : 1$.** Reduzir $\sigma$ pela metade multiplica $1/\sigma^2$ por $4$, de modo que a diferença de pontuação $\Delta$ passa a ser $4\Delta$ e $e^{4\Delta} = (e^\Delta)^4 = 2^4 = 16$.

<!--en:81265ac4-->
2. **Converge para $\frac{1}{2}(\mathbf{v}_1 + \mathbf{v}_2)$.** As chaves $1$ e $2$ empatam com pontuação $c$, enquanto todas as demais chaves têm pontuação $0$; logo, o peso de cada uma aproxima-se de $e^c / (2e^c + m - 2) \to 1/2$.

<!--en:6324fae3-->
3. **Anula-se ($\to \mathbf{0}$).** Uma vez que uma única chave detém peso $1$, pequenas perturbações em $\mathbf{q}$ mal alteram os pesos, saturando a matriz jacobiana do softmax.

<!--en:7e5ca085-->
::: {.slide title="Resumo: Busca Diferenciável de Chave–Valor"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:33942d70-->
- **Pooling convexo suave:** $\textrm{Attention}(\mathbf{q}, \mathcal{D}) = \sum_{i=1}^m \alpha(\mathbf{q}, \mathbf{k}_i)\,\mathbf{v}_i$, em que $\boldsymbol{\alpha} \in \Delta^{m-1}$.

<!--en:3ab4e260-->
- **Temperatura e chaves efetivas:** a largura de banda $\sigma$ interpola do vizinho mais próximo ($\sigma \to 0, n_{\textrm{eff}} \to 1$) até a média uniforme ($\sigma \to \infty, n_{\textrm{eff}} \to m$).

<!--en:646fd4d6-->
- **Estabilidade por subtração do máximo:** subtrair $m(\mathbf{q}) = \max_j a(\mathbf{q}, \mathbf{k}_j)$ evita *underflow* do tipo `0/0 = NaN`.
