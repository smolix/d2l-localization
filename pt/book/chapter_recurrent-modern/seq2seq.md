<!--en:6fe17d03-->
# Aprendizado Sequência a Sequência

<!--en:58851b82-->
Os modelos de linguagem dos capítulos anteriores dão continuidade a uma única sequência: leem texto e preveem o próximo token. Muitas tarefas mapeiam uma sequência em outra de comprimento diferente, em que as posições não se alinham uma a uma: um tradutor lê uma frase em inglês e escreve outra em francês, ou um reconhecedor de fala transcreve um trecho de áudio em palavras. A tradução foi o benchmark no qual redes neurais rivalizaram pela primeira vez com sistemas estatísticos baseados em sintagmas em 2014 :cite:`Sutskever.Vinyals.Le.2014,Cho.Van-Merrienboer.Gulcehre.ea.2014`. Sua arquitetura era simples: uma rede recorrente lê a origem, uma segunda escreve o destino, e um único vetor de estado de largura fixa passa entre as duas.

<!--en:2f5fea8f-->
Você já encontrou os sucessores desse projeto, a atenção cruzada (:numref:`chap_attention`) e o codificador-decodificador Transformer (:numref:`sec_transformer`), inventados para contornar seu gargalo de vetor único. Por que revisitar aqui o projeto de 2014? Porque esse gargalo é o tema central deste capítulo: todo modelo recorrente nas seções a seguir comprime seu passado em um estado de tamanho fixo. Aqui apresentamos a abstração codificador-decodificador e as métricas lexicais padrão de tradução (`chrF` e `BLEU`) e, em seguida, medimos diretamente em um benchmark de inversão de cadeias quanta informação um único vetor de estado fixo consegue transportar conforme a entrada cresce.

<!--en:1ba44304-->
## A Abstração Codificador-Decodificador

<!--en:5eab12a7-->
Mapear uma sequência em outra de comprimento variável (*aprendizado sequência a sequência* ou *transdução de sequências*) divide-se naturalmente em dois módulos (:numref:`fig_encoder_decoder`): um *codificador* que consome a sequência de origem e a resume em um estado, e um *decodificador* que consome esse estado e gera o destino um token por vez. Tudo o que o decodificador aprende sobre a origem precisa passar por esse estado.

<!--en:1e283721-->
![A arquitetura codificador-decodificador: o codificador lê a sequência de origem em um estado, e o decodificador gera a sequência de destino a partir desse estado.](../img/mdl-modernrnn-encoder-decoder.svg)

<!--en:8a81b761-->
Dada uma sequência de origem $x_1, \ldots, x_T$ e uma de destino $y_1, \ldots, y_{T'}$ (em que $T'$ não precisa ser igual a $T$), o decodificador fatora a probabilidade condicional autorregressivamente exatamente como um modelo de linguagem (:numref:`sec_language-model`), exceto que cada fator é condicionado ao estado do codificador $\mathbf{c}$:

<!--en:ade5b45d-->
Observe que a sequência de origem desaparece do lado direito, restando apenas $\mathbf{c}$: a equação vale somente se $\mathbf{c}$ retiver tudo sobre a origem de que o decodificador precisará. Durante o treinamento, minimizamos a entropia cruzada do próximo token sob ensino forçado (:numref:`subsec_teacher-forcing`), fornecendo os tokens anteriores verdadeiros de destino; na inferência, o decodificador realimenta seus próprios tokens emitidos até produzir um token de fim de sequência.

<!--en:4f6adba9-->
Dois grupos introduziram esse projeto recorrente em 2014. :citet:`Cho.Van-Merrienboer.Gulcehre.ea.2014` usaram um codificador-decodificador GRU (:numref:`sec_gru`) para pontuar pares de sintagmas dentro de um sistema estatístico de tradução, enquanto :citet:`Sutskever.Vinyals.Le.2014` traduziram do inglês para o francês de ponta a ponta com LSTMs profundas conectadas por um único vetor. Notavelmente, Sutskever et al. alimentaram a frase de origem no codificador *de trás para frente*, para que as primeiras palavras da tradução ficassem a apenas alguns passos recorrentes das palavras correspondentes na origem — encurtando o caminho do gradiente sem alterar a quantidade total de informação que o estado precisava reter.

<!--en:428a8be0-->
Embora codificadores e decodificadores recorrentes tenham sido posteriormente superados por Transformers (como o Whisper para fala :cite:`radford2023whisper` ou geradores de legendas visão-linguagem), a abstração codificador-decodificador perdurou. O que mudou na :numref:`sec_transformer` é que o estado passado ao decodificador tornou-se uma sequência de um vetor por token de origem em vez de um único vetor para toda a origem. Aqui mantemos o estado de vetor único de 2014 porque seu limite de capacidade é exatamente a grandeza que queremos medir.

<!--en:fdb729d2-->
## Pontuando Traduções

<!--en:86beb8d3-->
Como a avaliação humana é lenta demais para rodar dentro de um laço de treinamento, modelos de tradução automática são pontuados pela sobreposição lexical de $n$-gramas frente a uma tradução de referência. Os artigos de 2014 reportavam o BLEU; benchmarks modernos de avaliação recomendam em seu lugar o chrF em nível de caracteres :cite:`Popovic.2015,Kocmi.Federmann.Grundkiewicz.ea.2021`. Implementamos ambos aqui[\ e os reutilizamos na :numref:`sec_lm_scoring`]{.content-visible when-profile="staging"}.

<!--en:555b3daa-->
O **chrF** compara $n$-gramas de caracteres (com espaços removidos) nas ordens $n = 1, \ldots, 6$, evitando sensibilidade à tokenização e concedendo crédito parcial para radicais compartilhados ou flexões quase corretas. Para cada ordem $n$, a precisão é a fração de $n$-gramas candidatos presentes na referência, e a revocação é a fração de $n$-gramas da referência presentes na candidata (usando interseção de multiconjuntos `p & r` para que $n$-gramas repetidos sejam limitados à sua contagem na referência). Calculando a média da precisão e da revocação ao longo das seis ordens para obter $P$ e $R$, o chrF calcula a pontuação $F_\beta$:

<!--en:861b7ddb-->
Com $\beta = 2$, a revocação recebe peso maior do que a precisão.

<!--en:59397f27-->
O **BLEU** :cite:`Papineni.Roukos.Ward.ea.2002` mede precisões truncadas de $n$-gramas de palavras $p_n$ ($n = 1, \ldots, k$) e multiplica sua média geométrica ponderada por uma *penalidade de brevidade*, impedindo que fragmentos curtos de alta precisão burlem a pontuação:

<!--en:881910e8-->
Por se tratar de um produto, uma única precisão nula $p_n = 0$ em qualquer ordem $n \le k$ leva o BLEU no nível de frase a $0$. (O BLEU padrão em nível de corpus pondera igualmente as ordens $n \le 4$ por $1/4$ e agrega contagens em todo um conjunto de teste, no qual contagens nulas são raras.)

<!--en:71b3c80a-->
Para ver como as duas métricas divergem em uma única frase, pontuamos uma cópia exata, um quase acerto com uma flexão incorreta na terceira de seis palavras e uma paráfrase válida. Como todo 4-grama em uma frase de seis palavras toca a terceira palavra, $p_4 = 0$ no quase acerto, levando o BLEU com $k = 4$ a zero enquanto o chrF perde apenas os $n$-gramas de caracteres que cruzam o *s* excedente.

<!--en:ee3269c5-->
O quase acerto obtém 0.91 no chrF e 0.00 no BLEU, enquanto a paráfrase que preserva o sentido obtém 0.67 no chrF e 0.00 no BLEU. Como ambas as métricas contam sobreposição superficial em vez de semântica, avaliações modernas combinam o chrF (ou o sacreBLEU em nível de corpus :cite:`Post.2018` para comparações históricas) com avaliadores neurais aprendidos, como o COMET :cite:`Rei.Stewart.Farinha.ea.2020`, ou juízes baseados em LLMs.

<!--en:ae313e6e-->
## O Gargalo do Estado Fixo

<!--en:80e94f5f-->
Quanto de uma sequência de entrada cabe através de um único vetor de estado? A linguagem natural confunde comprimento com raridade sintática; por isso, isolamos a capacidade do estado usando o benchmark sintético de inversão de cadeias da :numref:`subsec_reversal-task`: inverter uma cadeia aleatória de $T$ letras independentes sorteadas uniformemente de um alfabeto de 16 símbolos. Como as letras são independentes, letras previamente decodificadas não fornecem informação alguma sobre a próxima letra — toda letra precisa atravessar o estado final do codificador $\mathbf{c}$. A inversão também entrega naturalmente o último token do codificador primeiro ao decodificador, reproduzindo a ordenação de entrada invertida de Sutskever et al.

<!--en:614c9d24-->
Cada minilote sorteia novas cadeias aleatórias. `Reversal` empacota a cadeia de origem e o destino invertido deslocado para a direita (prefixado por um token inicial `V`) em um único tensor `X` para `d2l.train_steps`.

<!--en:8dca99f6-->
Em contagem bruta de bits, cada uma das 16 letras equiprováveis carrega $\log_2 16 = 4$ bits, de modo que uma cadeia de comprimento $T$ carrega $4T$ bits (32 bits em $T = 8$; 256 bits em $T = 64$). Em princípio, 64 floats de precisão simples ocupam 2048 bits — espaço para 512 letras. Quantas letras uma GRU treinada realmente consegue compactar e descompactar usando 64 ou 256 floats?

<!--en:1ed9d7eb-->
Seguindo a :numref:`fig_seq2seq_details` e :citet:`Cho.Van-Merrienboer.Gulcehre.ea.2014`, o estado final $\mathbf{c}$ do codificador GRU tanto inicializa o decodificador GRU ($\mathbf{s}_0 = \mathbf{c}$) quanto é concatenado ao embedding de entrada em cada passo de decodificação:

<!--en:a152926a-->
![Um codificador-decodificador GRU na tarefa de inversão, desenrolado. O codificador lê a origem; seu estado final $\mathbf{c}$ inicializa o decodificador e entra em cada passo do decodificador. O decodificador lê a cadeia invertida deslocada para a direita após um token inicial e prevê a cadeia invertida.](../img/mdl-modernrnn-seq2seq.svg)

<!--en:a4ba1544-->
Treinamos cada modelo por 1000 passos em minilotes de 128 novas cadeias usando o AdamW com decaimento em cosseno de $3 \times 10^{-3}$ até zero (`d2l.LMOptimizer` e `d2l.train_steps`), seguindo a :numref:`sec_transformer`. Avaliamos a acurácia por letra em 1000 novas cadeias sob ensino forçado: como as letras são independentes, alimentar tokens anteriores verdadeiros não vaza nada sobre a próxima letra-alvo e evita que erros iniciais de decodificação confundam a medição da capacidade do estado.

<!--en:b890c9bd-->
Executamos duas sementes para as larguras de estado 64 e 256 nos comprimentos $T \in \{8, 16, 32, 64\}$ (a acurácia de acaso é $1/16 \approx 0.06$).

<!--en:e7fbab9a-->
Na largura 64, a acurácia cai de 0.99 em $T = 8$ para cerca de 0.73 em $T = 16$ e 0.26–0.27 em $T = 64$. Quadruplicar a largura do estado para 256 sustenta a acurácia em 0.99 até $T = 16$ e recupera aproximadamente metade das letras em $T = 64$. Ainda assim, a capacidade efetiva é uma pequena fração dos bits brutos de ponto flutuante: em $T = 16$, a cadeia carrega apenas 64 bits (1 bit por float de estado na largura 64) e, mesmo assim, um quarto das letras se perde. Além disso, escalar a largura do estado proporcionalmente ao comprimento da sequência ainda perde terreno ($T = 8$ na largura 64 atinge 0.99, ao passo que $T = 32$ na largura 256 atinge ~0.80), porque a rede também precisa propagar as primeiras letras por uma cadeia mais longa de atualizações recorrentes não lineares.

<!--en:0cca73db-->
A tradução automática neural esbarrou exatamente nesse mesmo gargalo em 2014 :cite:`Cho.Van-Merrienboer.Bahdanau.ea.2014`, levando :citet:`Bahdanau.Cho.Bengio.2014` a introduzir a atenção cruzada para que o decodificador pudesse consultar todos os estados do codificador (:numref:`sec_attention-scoring-functions`, :numref:`sec_transformer`) — resolvendo perfeitamente a inversão de comprimento 12 em 300 passos ao custo de um cache que cresce linearmente com o comprimento da entrada. O restante deste capítulo explora o caminho complementar: manter um estado de tamanho fixo, torná-lo paralelizável no treinamento, expandi-lo de um vetor para uma memória matricial chave–valor e, por fim, combiná-lo com uma pequena fração de camadas de atenção.

<!--en:30ac03ff-->
## Resumo

<!--en:57460646-->
A arquitetura codificador-decodificador mapeia uma sequência de origem de comprimento variável em uma sequência de destino de comprimento variável resumindo a origem em um estado do codificador $\mathbf{c}$ e condicionando um decodificador autorregressivo a $\mathbf{c}$. A qualidade de tradução é comumente medida pela sobreposição de $n$-gramas de caracteres (chrF) ou pela precisão de $n$-gramas de palavras com penalidade de brevidade (BLEU), complementadas por métricas semânticas aprendidas. Na inversão sintética de cadeias, um único vetor de estado GRU de largura fixa degrada-se rapidamente conforme cresce o comprimento da sequência, armazenando bem menos de um bit efetivo por coordenada de estado e motivando tanto os mecanismos de atenção quanto os estados recorrentes estruturados de maior capacidade desenvolvidos no restante deste capítulo.

<!--en:2294243a-->
## Exercícios

<!--en:f2ca1f07-->
1. **BLEU contra chrF.** Pontue o quase acerto e a paráfrase com
   `bleu` para $k = 1, 2, 3, 4$, e explique cada valor a partir das contagens de $n$-gramas.
   Em seguida,
   construa uma candidata na qual chrF e BLEU discordem o máximo
   possível, em qualquer direção, e explique qual propriedade de cada
   métrica a candidata explora.

<!--en:7eaba032-->
1. **Bits através do estado.** O argumento de contagem desta seção diz
   que um estado de $N$ números de $b$ bits cada pode assumir no máximo $2^{Nb}$
   valores.
    1. Mostre que inverter toda cadeia de $T$ letras sobre um alfabeto de 16 letras
       sem erro exige $Nb \ge 4T$.
    1. Seja $p$ a acurácia por letra do decodificador, medida como nesta
       seção com as letras anteriores corretas como entrada. Use a desigualdade
       de Fano (:numref:`subsec_mdl-fano`) e a regra da cadeia da informação
       mútua para mostrar que pelo menos
       $T\,(4 - H_\textrm{b}(1 - p) - (1 - p)\log_2 15)$ bits sobre a
       cadeia passaram por $\mathbf{c}$, em que $H_\textrm{b}$ é a entropia
       binária em bits.
    1. Avalie esse limite para cada item da tabela e compare-o com
       $32N$. Quantos bits por número o codificador treinado utiliza, e
       esse valor depende de $T$?
    1. Treine o modelo de largura 64 por quatro vezes mais tempo em cada comprimento. Quais
       comprimentos ganham mais, e a queda com o comprimento desaparece? O que
       sua resposta diz sobre ser o estado ou o treinamento quem impõe
       o limite?

<!--en:37702c16-->
1. **O truque de Sutskever desfeito.** Nossa tarefa de inversão já possui a
   disposição que inverter a origem deu a Sutskever et al.: a primeira letra
   a escrever é a última lida. Desfaça isso alimentando a origem no codificador
   de trás para frente, de modo que o decodificador precise copiar a cadeia na ordem em
   que o codificador a leu.
    1. Para cada letra, conte os passos entre sua leitura e sua escrita,
       na inversão e na cópia. Qual tarefa possui dependências mais curtas
       em média, e qual possui a dependência individual mais curta?
    1. Treine ambas as tarefas com largura 64 e $T = 16$, e meça a acurácia
       geral e em cada posição de saída. Qual tarefa é mais fácil de aprender?
       A resposta concorda com o argumento de
       :citet:`Sutskever.Vinyals.Le.2014` para inverter a origem?

<!--en:220d0aa1-->
1. **Contexto em cada passo.** Passe o contexto $\mathbf{c}$ ao
   decodificador apenas como seu estado inicial, como fizeram Sutskever et al., e não como
   entrada em cada passo. Como isso altera as acurácias em cada
   comprimento, e por que repetir o contexto pode ajudar um modelo pequeno?

<!--en:b9b75206-->
[Discussões](https://d2l.discourse.group/t/1062)

<!--en:28d28eff-->
[Discussões](https://d2l.discourse.group/t/18022)

<!--en:8a96e8a4-->
Aprendizado Sequência a Sequência e o Gargalo do Estado Fixo<br>**abstração codificador-decodificador · métricas chrF e BLEU · inversão de cadeias · capacidade efetiva em bits**

<!--en:3b0ea163-->
::: {.slide title="Da Predição de Fluxo Único à Transdução de Sequências"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:1069d597-->
- **Transdução não alinhada:** tradução, reconhecimento de fala e sumarização mapeiam a origem $x_{1:T}$ no destino $y_{1:T'}$ com $T' \neq T$ e reordenação não monotônica.

<!--en:a3f0445e-->
- **O projeto com gargalo de 2014:** uma RNN codificadora comprime $x_{1:T}$ em um único vetor fixo $\mathbf{c} \in \mathbb{R}^d$, a partir do qual uma RNN decodificadora gera $y_{1:T'}$.

<!--en:45b4a084-->
- **Por que medi-lo:** quantifica a capacidade exata em bits de um único vetor recorrente.

<!--en:fe6d59cb-->
::: {.slide title="A Arquitetura Codificador-Decodificador"}

<!--en:a44094ec-->
[Abstração Arquitetural]{.kicker}

<!--en:0859368c-->
- **Módulo codificador:** consome tokens de origem $x_1, \ldots, x_T$ de comprimento arbitrário $T$ e produz um estado de resumo de dimensão fixa $\mathbf{c}$.

<!--en:e9bede1f-->
- **Módulo decodificador:** consome $\mathbf{c}$ e gera tokens de destino $y_1, \ldots, y_{T'}$ um passo por vez até emitir um token de fim de sequência.

<!--en:09099778-->
**Invariante do gargalo de informação:** tudo o que o decodificador sabe sobre a sequência de origem precisa passar pelo estado $\mathbf{c}$.

<!--en:453e60b0-->
::: {.slide title="O Decodificador como Modelo Autorregressivo Condicionado"}

<!--en:8ce8ef8f-->
[Formulação Probabilística]{.kicker}

<!--en:fa83f982-->
- **Hipótese de estatística suficiente:** vale apenas se $\mathbf{c}$ retiver todos os detalhes da origem necessários para $y_{1:T'}$.

<!--en:d5d63c30-->
- **Treinamento vs. inferência:** treinado em paralelo via **ensino forçado** sobre prefixos verdadeiros; decodificado autorregressivamente até `<eos>`.

<!--en:739a7c01-->
::: {.slide title="O Avanço da Tradução Automática Neural em 2014"}

<!--en:589b5289-->
[Contexto Histórico]{.kicker}

<!--en:6f509bf6-->
- **Cho et al. & Sutskever et al. (2014):** introduziram pontuação de sintagmas com GRU e tradução inglês$\to$francês com LSTM de 4 camadas através de um único vetor $\mathbf{c}$.

<!--en:a32e041f-->
- **Truque de inversão da origem:** alimentar $x_T, \ldots, x_1$ posicionava $x_1$ adjacente a $y_1$, encurtando a defasagem inicial de $T+1$ para $2$ passos.

<!--en:e89313f7-->
- **A barreira das 20 palavras:** a qualidade ainda desabava assim que as frases ultrapassavam $20$–$30$ palavras.

<!--en:e6ac03a7-->
::: {.slide title="Avaliação Lexical: Pontuação F de N-Gramas de Caracteres (chrF)"}

<!--en:7802915d-->
[Métricas de Tradução]{.kicker}

<!--en:5e5aaf70-->
- **$1\ldots 6$-gramas de caracteres:** remove espaços e conta subcadeias de caracteres, recompensando radicais compartilhados sem sensibilidade ao tokenizador.

<!--en:6541414b-->
- **Ponderada para revocação ($\beta = 2$):** limita contagens candidatas às contagens da referência (`p & r`) e dá peso $4\times$ maior à revocação sobre a precisão.

<!--en:2a44d986-->
::: {.slide title="Precisão de N-Gramas de Palavras e Penalidade de Brevidade (BLEU)"}

<!--en:7802915d-2-->
[Métricas de Tradução]{.kicker}

<!--en:8df5a05b-->
- **Penalidade de brevidade (BP):** penaliza exponencialmente candidatas curtas demais que tentam inflar a precisão de 1-gramas.

<!--en:b871abac-->
- **Fragilidade a contagem zero:** qualquer $p_n = 0$ isolado derruba todo o produto do BLEU em nível de frase para $0$.

<!--en:31a6cb4f-->
::: {.slide title="Armadilha: Zeros do BLEU em Nível de Frase vs. Paráfrases"}

<!--en:0096d524-->
[Modos de Falha das Métricas]{.kicker}

<!--en:3663512c-->
Comparando `chrF` e `BLEU` em nível de frase ($k = 4$) na referência de 6 palavras `'we will visit our grandparents tomorrow'`:

<!--en:8df77fa6-->
- **Quase acerto (`'visits'` na palavra 3):** em uma frase de 6 palavras, há apenas três 4-gramas de palavras (`1..4`, `2..5`, `3..6`) e *todos eles* contêm a palavra 3 — logo $p_4 = 0$ derruba o BLEU para **$0.00$**, enquanto `chrF` atribui **$0.91$**.

<!--en:c6a4c725-->
- **Paráfrase semântica (`'are going to see'`):** obtém **$0.00$** no BLEU e **$0.67$** em `chrF` — abaixo do quase acerto agramatical.

<!--en:31a4b1ae-->
Combine `chrF` em nível de caracteres (ou `sacreBLEU` em nível de corpus) com avaliadores semânticos aprendidos, como COMET ou juízes baseados em LLMs.

<!--en:95cfadfa-->
::: {.slide title="Isolando a Capacidade do Estado com Inversão de Cadeias Aleatórias"}

<!--en:da06fac8-->
[O Experimento do Gargalo]{.kicker}

<!--en:5a780f3c-->
- **Cadeias i.i.d. uniformes ($V = 16$):** inverter $T$ letras aleatórias ($4\text{ bits/letter}$) força todos os $4T$ bits a passarem por $\mathbf{c} \in \mathbb{R}^d$.

<!--en:90b7eff0-->
- **Zero atalho de modelo de linguagem:** letras já decodificadas $y_{<t'}$ fornecem informação mútua nula sobre $y_{t'}$.

<!--en:aca19258-->
- **Ordenação inicial ótima:** a última entrada $x_T$ é emitida primeiro ($y_1 = x_T$), enquanto $x_1$ precisa sobreviver a $2T$ passos.

<!--en:1fd21ff3-->
::: {.slide title="Codificador-Decodificador GRU Desenrolado na Inversão de Cadeias"}

<!--en:1201dc49-->
[Arquitetura do Modelo]{.kicker}

<!--en:a0c915d1-->
- Seguindo Cho et al. (2014), o estado final do codificador $\mathbf{c} \in \mathbb{R}^d$ tanto inicializa o decodificador GRU ($\mathbf{s}_0 = \mathbf{c}$) quanto é concatenado ao embedding do token em cada passo de decodificação $t'$, de modo que o decodificador nunca precisa gastar capacidade de estado apenas lembrando $\mathbf{c}$.

<!--en:fd2a4ffc-->
::: {.slide title="Capacidade da Teoria da Informação vs. Compactação Aprendida"}

<!--en:a8009656-->
[Análise de Contagem de Bits]{.kicker}

<!--en:cbb7359d-->
- **Bits brutos de hardware vs. entropia da cadeia:** um vetor `float32` com $d = 64$ comporta $2{,}048$ bits brutos, ao passo que $T \in \{8, 16, 64\}$ letras exigem apenas $32, 64, 256$ bits ($0.5$ a $4.0$ bits/float).

<!--en:73cd036c-->
- **Sonda com ensino forçado:** mede quantos bits a descida de gradiente efetivamente compacta em $\mathbf{c}$ sem acumular erros de geração livre.

<!--en:28518481-->
::: {.slide title="Capacidade Empírica do Estado em Diferentes Comprimentos e Larguras"}

<!--en:51ab32f2-->
[Resultados do Benchmark de Inversão]{.kicker}

<!--en:ed030305-->
Acurácia por letra sob ensino forçado em $1{,}000$ novas cadeias após $1{,}000$ passos do AdamW (tamanho de lote $128$, duas sementes por entrada; chute aleatório $= 1/16 \approx 0.06$):

<!--en:55e06ecb-->
::: {.slide title="Por Que Estados Recorrentes Treinados Compactam Menos de 1 Bit/Float"}

<!--en:bc40f265-->
[Interpretando o Gargalo]{.kicker}

<!--en:8773da3c-->
Três resultados quantitativos destacam-se na tabela de capacidade de inversão:

<!--en:ab86072d-->
- **Queda acentuada acima de 0.5 bits/float:** na largura $d = 64$, a acurácia cai de **$0.99$** em $T = 8$ ($0.5\text{ bits/float}$) para **$0.72\text{--}0.74$** em $T = 16$ ($1\text{ bit/float}$) e **$0.26\text{--}0.27$** em $T = 64$ ($4\text{ bits/float}$).

<!--en:9cb80a0d-->
- **Estado mais largo desloca a curva para a direita:** quadruplicar a largura do estado para $d = 256$ sustenta **$0.99$** de acurácia em $T = 16$ e recupera cerca de metade das letras ($0.50$–$0.51$) em $T = 64$.

<!--en:87372511-->
- **Escalar a largura proporcionalmente ainda perde terreno:** mantendo constante a razão de letras por float de estado ($T/d = 1/8$), $T = 8$ em $d = 64$ atinge $0.99$, enquanto $T = 32$ em $d = 256$ cai para $\sim 0.80$ porque os caracteres iniciais precisam sobreviver a $4\times$ mais transições não lineares da GRU.

<!--en:1742d396-->
::: {.slide title="Duas Rotas de Fuga do Gargalo de Vetor Único"}

<!--en:b55f05af-->
[Encruzilhada Arquitetural]{.kicker}

<!--en:4dd601f2-->
- **Rota 1 — atenção cruzada (Cap. §{num:chap_transformers}):** retém todos os $T$ estados do codificador $[\mathbf{h}_1, \ldots, \mathbf{h}_T]$ para consulta dinâmica exata com custo de memória $O(T)$.

<!--en:4d4d8d7b-->
- **Rota 2 — estados estruturados e matriciais (§§{sec_linear-recurrence}–§{num:sec_hybrids}):** mantém estado de inferência $O(1)$ evoluindo para varreduras lineares paralelas, matrizes chave–valor $d_v \times d_k$ por produto externo, apagamento pela regra delta e híbridos esparsos 3:1 com atenção.

<!--en:1d07be5f-->
::: {.slide title="Teste de Conceitos: Métricas de N-Gramas e Orçamentos de Bits do Estado"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:d3534d8c-->
Teste seu entendimento com estas três perguntas:

<!--en:eaae61c9-->
1. Por que o BLEU em nível de frase com $k = 4$ atribui exatamente $0.0$ ao quase acerto de seis palavras *we will visits our grandparents tomorrow*, embora cinco de suas seis palavras estejam corretas?

<!--en:0786d398-->
2. Por que avaliamos a acurácia de inversão de cadeias sob ensino forçado ao medir a capacidade do estado do codificador $\mathbf{c}$?

<!--en:465ff839-->
3. Se um codificador de largura $64$ atinge $100\%$ de acurácia de inversão em cadeias aleatórias de comprimento $T = 8$ sobre um alfabeto de $16$ letras, quantos bits efetivos por coordenada de estado ele está transmitindo?

<!--en:557b98b6-->
**Respostas:**

<!--en:a282c88f-->
1. Todo 4-grama de palavras de uma frase de seis palavras contém a palavra 3; assim, a forma incorreta *visits* não deixa nenhum 4-grama coincidente e torna $p_4 = 0$, zerando o produto.

<!--en:3a57eec0-->
2. Na decodificação em geração livre, um único token errado no passo $t'=1$ desvia a trajetória recorrente do decodificador e corrompe os passos seguintes; como as letras aleatórias são independentes, o ensino forçado vaza informação nula sobre $y_{t'}$ enquanto isola o conteúdo de $\mathbf{c}$.

<!--en:93f8978d-->
3. Cada letra carrega $\log_2 16 = 4$ bits, de modo que $8$ letras carregam $32$ bits distribuídos em $64$ floats: **$0.5\text{ effective bits per float}$** (de um total de $32$ bits brutos).

<!--en:67fc34a4-->
::: {.slide title="Resumo: Aprendizado Sequência a Sequência e Capacidade"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:48b1e2c3-->
| Componente / conceito | Forma matemática | Propriedade / limitação principal |

<!--en:b6e62c2c-->
| **Codificador** | $\mathbf{c} = f_{\text{enc}}(x_1, \ldots, x_T) \in \mathbb{R}^d$ | Comprime uma origem de comprimento variável em um vetor de tamanho fixo $\mathbf{c}$ |

<!--en:7e20f4e1-->
| **Decodificador autorregressivo** | $\prod_{t'=1}^{T'} P(y_{t'} \mid y_{<t'}, \mathbf{c})$ | Supõe que $\mathbf{c}$ retenha toda informação da origem necessária para o destino |

<!--en:9188f53d-->
| **Métrica chrF** | $F_2 = \frac{5PR}{4P + R}$ em $1\ldots 6$-gramas de caracteres | Robusta a flexões e tokenização; recompensa sobreposição parcial de radicais |

<!--en:9b9ab70b-->
| **Métrica BLEU** | $\exp(\min(0, 1 - \ell_{\text{ref}}/\ell_{\text{cand}})) \prod_{n=1}^k p_n^{w_n}$ | Produto geométrico colapsa para $0$ em nível de frase se qualquer $p_n = 0$ |

<!--en:f9a6bfdb-->
| **Gargalo de vetor fixo** | $4T$ bits de cadeia aleatória em $d$ floats | GRU treinada compacta $< 1\text{ bit/float}$ ($0.99 \to 0.26$ de $T=8 \to 64$ em $d=64$) |

<!--en:9bd260f2-->
| **Soluções arquiteturais** | Atenção cruzada (cache $O(T)$) vs. estado matricial ($O(1)$) | Atenção guarda todos os tokens; §{sec_linear-recurrence}–§{num:sec_hybrids} constroem estados rápidos de alta capacidade |
