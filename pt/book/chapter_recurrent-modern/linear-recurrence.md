<!--en:075ae896-->
# Recorrências Lineares e Varreduras Paralelas

<!--en:4ac014eb-->
As redes com portas da :numref:`sec_lstm` conseguem reter informação por centenas de passos, mas ainda processam uma sequência um token após o outro porque as portas e o candidato de cada passo dependem do estado anterior $\mathbf{h}_{t-1}$. Em uma sequência de $4{,}096$ tokens, uma GRU executa $4{,}096$ atualizações sequenciais, deixando a maior parte da GPU ociosa durante o treinamento enquanto um Transformer processa todas as posições em paralelo por meio de grandes multiplicações de matrizes. Uma rede recorrente consegue preservar a geração autorregressiva com estado $O(1)$ enquanto treina em todas as posições em paralelo?

<!--en:67051a91-->
Sim — bastando que as portas e o candidato dependam apenas da entrada atual $\mathbf{x}_t$, tornando a recorrência *linear* (ou, mais precisamente, *afim*) em $\mathbf{h}_{t-1}$. Atualizações afins podem ser compostas associativamente exatamente como somas de prefixos :cite:`Hillis.Steele.1986`, avaliando todos os $T$ estados em $\lceil \log_2 T \rceil$ rodadas paralelas. A seguir, avançamos de um decaimento escalar até a GRU mínima (`MinGRU`) de :citet:`Feng.Tung.Ahmed.ea.2024`, implementamos a varredura associativa paralela, avaliamos `MinGRU` no WikiText-103 em nível de bytes e medimos o escalonamento de tempo real frente tanto a GRUs sequenciais quanto à atenção causal até $16{,}384$ tokens.

<!--en:553186e2-->
## Recorrências Lineares

<!--en:2cb474b8-->
### Um Único Número com Decaimento

<!--en:eb03fda8-->
Comece com um estado escalar $h_t$ que retém uma fração fixa $a \in (0, 1)$ de seu valor anterior e soma a entrada $x_t$:

<!--en:2b4858d8-->
Desenrolar a :eqref:`eq_lr-scalar` expressa $h_t$ diretamente em termos das entradas passadas:

<!--en:734ee400-->
Cada $h_t$ é uma média móvel ponderada exponencialmente das entradas passadas com meia-vida de $\ln 2 / \ln(1/a)$ passos ($\approx 7$ passos em $a = 0.9$; $\approx 693$ passos em $a = 0.999$), e o gradiente $\partial h_t / \partial x_s = a^{t-s}$ decai exatamente à mesma taxa.

<!--en:c91506e0-->
### Decaimento Dependente da Entrada

<!--en:3f17df55-->
Generalizar para um estado vetorial $\mathbf{h}_t \in \mathbb{R}^d$ com decaimento elemento a elemento dependente da entrada $\mathbf{a}_t \in (0, 1)^d$ e vetor de *escrita* $\mathbf{b}_t \in \mathbb{R}^d$ resulta na recorrência afim:

<!--en:46afd3b3-->
Desenrolar a :eqref:`eq_affine_recurrence` substitui a potência $a^{t-s}$ pelo produto cumulativo dos decaimentos intermediários:

<!--en:87427059-->
Como $\mathbf{a}_t$ e $\mathbf{b}_t$ dependem apenas de $\mathbf{x}_t$, todos os $T$ vetores de decaimento e de escrita podem ser calculados em paralelo ao longo de toda a sequência antes de a recorrência ser executada. E como cada $\mathbf{a}_r \in (0, 1)^d$, escritas passadas podem ser seletivamente preservadas ($\mathbf{a}_r \approx \mathbf{1}$) ou descartadas ($\mathbf{a}_r \approx \mathbf{0}$) sem jamais explodir.

<!--en:f9fd904b-->
### A GRU Mínima

<!--en:e67efe9d-->
Observe os três pontos em que o estado anterior $\mathbf{h}_{t-1}$ entra na GRU padrão da :numref:`sec_gru`:

<!--en:4f6d73de-->
seguidos por $\mathbf{h}_t = \mathbf{z}_t \odot \mathbf{h}_{t-1} + (1 - \mathbf{z}_t) \odot \tilde{\mathbf{h}}_t$. Descartar as três dependências recorrentes destacadas (o que elimina por completo a porta de redefinição $\mathbf{r}_t$) produz a *GRU mínima* (*minGRU*) de :citet:`Feng.Tung.Ahmed.ea.2024`:

<!--en:cd1cdd19-->
Trata-se de uma recorrência afim como na :eqref:`eq_affine_recurrence`, com decaimento $\mathbf{a}_t = \mathbf{z}_t$ e escrita $\mathbf{b}_t = (1 - \mathbf{z}_t) \odot \tilde{\mathbf{h}}_t$, reduzindo a contagem de parâmetros da camada de $6d^2$ para $2d^2$. Embora uma única camada minGRU não possa condicionar sua porta ao que já está em $\mathbf{h}_{t-1}$, empilhar múltiplos blocos minGRU com MLPs por posição recupera parte dessa capacidade sem sacrificar a avaliação paralela ao longo do tempo: as portas de cada camada veem os estados da camada abaixo. Isso fornece uma rodada de controle por portas dependente do estado por camada, onde uma GRU tem uma a cada passo. A :numref:`subsec_dn-state-tracking` mede o que um número fixo de rodadas não consegue fazer.

<!--en:ab53b684-->
## Varreduras Paralelas

<!--en:faccc20b-->
### Compondo Passos Afins

<!--en:527f381a-->
Avaliar ingenuamente a soma desenrolada da :eqref:`eq_lr-unrolled-gated` para todo $t = 1, \ldots, T$ exigiria $O(T^2)$ operações. Em vez disso, exploramos a associatividade da composição de funções. Represente a transformação afim do passo $t$, $\mathbf{h} \mapsto \mathbf{a}_t \odot \mathbf{h} + \mathbf{b}_t$, pelo par $(\mathbf{a}_t, \mathbf{b}_t)$. Aplicar o passo 1 seguido pelo passo 2 produz $\mathbf{a}_2 \odot (\mathbf{a}_1 \odot \mathbf{h} + \mathbf{b}_1) + \mathbf{b}_2$, que é outra transformação afim com coeficientes:

<!--en:9b2f721a-->
Como a composição de funções é associativa e a composta de qualquer bloco de passos continua sendo um único par $(\mathbf{a}, \mathbf{b})$ do mesmo tamanho, calcular $\mathbf{h}_1, \ldots, \mathbf{h}_T$ a partir de $\mathbf{h}_0 = \mathbf{0}$ reduz-se a uma *varredura* de prefixos associativa sob $\bullet$ (com $\mathbf{h}_t$ lido a partir da segunda componente do $t$-ésimo prefixo).

<!--en:048b650e-->
### O Escalonamento por Duplicação

<!--en:9edab3e0-->
A :numref:`fig_scan_tree` ilustra o escalonamento paralelo por duplicação de :citet:`Hillis.Steele.1986` em $T = 8$ passos. Na rodada $r = 0, 1, \ldots, \lceil \log_2 T \rceil - 1$, cada posição combina-se com a posição situada a um salto $2^r$ atrás dela. Após $\lceil \log_2 T \rceil$ rodadas, toda posição contém seu prefixo completo.

<!--en:ea68843a-->
![Uma varredura paralela em oito passos. Cada caixa mostra quais passos seu valor
combina, significando $(1{:}4)$ os passos de 1 a 4. Em cada rodada, cada posição
combina-se com a posição situada um salto fixo atrás (setas azuis), e o salto
dobra de rodada para rodada; setas tracejadas copiam um valor sem alteração. Caixas
azul-petróleo contêm prefixos completos. Após $\log_2 8 = 3$ rodadas, todas as posições
os contêm.](../img/mdl-modernrnn-scan-tree.svg)

<!--en:c677c2e4-->
O escalonamento por duplicação de Hillis–Steele realiza $O(T \log_2 T)$ combinações ao longo de $\lceil \log_2 T \rceil$ rodadas paralelas, ao passo que o escalonamento em árvore *eficiente em trabalho* de subida e descida de :citet:`Blelloch.1990` realiza $\sim 2T$ combinações ao longo de $2\lceil \log_2 T \rceil$ rodadas decrescentes.

<!--en:507bf689-->
Escrevemos o escalonamento conciso por duplicação como `associative_scan`.

<!--en:e4af7dfc-->
Chamamos a função nativa eficiente em trabalho do XLA, `jax.lax.associative_scan`.

<!--en:869d223f-->
### Implementação

<!--en:f2035749-->
`linear_scan` calcula todos os estados $\mathbf{h}_1, \ldots, \mathbf{h}_T$ da :eqref:`eq_affine_recurrence` ao longo do eixo temporal (eixo 1), incorporando um estado inicial opcional $\mathbf{h}_0$ na primeira escrita $\mathbf{b}_1 \leftarrow \mathbf{a}_1 \odot \mathbf{h}_0 + \mathbf{b}_1$.

<!--en:5701493e-->
Verifiquemos `linear_scan` contra um laço sequencial passo a passo em comprimento $T = 100$ (que não é potência de dois).

<!--en:1ecba678-->
A varredura paralela e o laço sequencial coincidem dentro da tolerância de arredondamento em float32 ($< 10^{-6}$).

<!--en:f8151318-->
## Um Modelo de Linguagem Recorrente Linear

<!--en:ac4e0e12-->
### A minGRU em Texto

<!--en:f66dc32e-->
Envolver `linear_scan` em torno de duas projeções lineares ($\mathbf{W}_\textrm{z}$ e $\mathbf{W}_\textrm{h}$) implementa `MinGRU` da :eqref:`eq_mingru` como um misturador de sequência substituto direto para `d2l.SeqLM`.

<!--en:c39b4c56-->
Quanta qualidade de modelagem custa descartar $\mathbf{h}_{t-1}$ das portas no WikiText-103 em nível de bytes? Usando exatamente a configuração da :numref:`subsec_deep-rnn` (4 blocos de `d2l.SeqLM`, janelas de 128 bytes, 1000 passos), definimos primeiro `text_model` e as três variantes `arms` de comparação: `GRU` ($d = 256$, $3.81\textrm{M}$ parâmetros), `minGRU` com mesma largura ($d = 256$, $2.76\textrm{M}$ parâmetros) e `minGRU` ampliada para igualar a contagem de parâmetros (`minGRU, d=302`, $3.81\textrm{M}$ parâmetros):

<!--en:516497af-->
Carregamos o conjunto de dados `WikiText103` de 128 bytes, executamos `d2l.text_table` nas três variantes e retemos o primeiro modelo `minGRU` treinado para inspeção:

<!--en:78a5f29d-->
Em largura igual ($d = 256$), `minGRU` termina $\sim 0.05$ nats/byte atrás de `GRU` ($1.35$ vs. $1.30$), e com igual número de parâmetros (`minGRU, d=302`) fecha cerca de dois quintos dessa diferença ($\sim 1.33$), ficando lado a lado com a RNN $\tanh$ simples da :numref:`subsec_deep-rnn` enquanto supera o baseline de atenção ($1.38$) e treina por varredura paralela em vez de um laço sequencial.

<!--en:6f13ac1c-->
### Por Dentro do Modelo Treinado

<!--en:cd6d0c1b-->
Para verificar o quanto `minGRU` depende de seu estado recorrente, avaliamos o modelo treinado de $d = 256$ zerando seu estado antes de cada passo (`StateReset`, de modo que $\mathbf{h}_t = \mathbf{b}_t$ dependa apenas do byte atual).

<!--en:83eff573-->
Zerar o estado eleva a perda de validação de $1.35$ para $2.48$ nats/byte (essencialmente o baseline empírico de bigramas de bytes de $2.45$ nats/byte da :numref:`sec_gpt`), confirmando que mais de $1.1$ nats/byte provêm do contexto transportado no estado.

<!--en:5bfe6149-->
Também podemos inspecionar a distribuição dos decaimentos da porta de atualização $\mathbf{z}_t$ no primeiro bloco antes e depois do treinamento. Adicionar `first_mixer_input` a `d2l.SeqLM` permite extrair os embeddings de tokens normalizados entregues ao primeiro misturador.

<!--en:4eaa1a18-->
Passar um minilote de validação por `first_gates` tanto em uma `minGRU` não treinada quanto em nosso `model` treinado tabula a fração de portas de atualização que excedem $0.5$, $0.9$ e $0.99$:

<!--en:09683d25-->
O treinamento aumenta em mais de dez vezes a fração de portas com meia-vida $\ge 7$ bytes ($g > 0.9$), de $\sim 1\%$ para cerca de $18\%$, acompanhando as escalas de tempo no nível de palavras necessárias em janelas de 128 bytes, ao passo que quase nenhuma porta atinge $g > 0.99$ (meia-vida de 69 bytes) partindo de inicialização com viés zero.

<!--en:bb396fe5-->
## Custo Frente à Atenção

<!--en:3ea1e294-->
### Trabalho, Profundidade e Memória

<!--en:7a20e199-->
A :numref:`tab_linear-recurrence-cost` compara o trabalho assintótico de treinamento, a profundidade sequencial e o estado de geração autorregressiva de uma camada de largura $d$ ao longo de $T$ tokens.

<!--en:c098b47f-->
:Custo de uma camada de largura $d$ em $T$ tokens, a menos de fatores constantes.

<!--en:ab2e7ff7-->
| Camada | Trabalho de treinamento | Passos em sequência | Memória na geração |

<!--en:6c6b5287-->
| GRU, um passo por vez | $T d^2$ | $T$ | $d$ |

<!--en:bdf03237-->
| minGRU, varredura por duplicação | $T d^2 + T d \log_2 T$ | $\log_2 T$ | $d$ |

<!--en:9229226f-->
| minGRU, varredura eficiente em trabalho | $T d^2 + T d$ | $2 \log_2 T$ | $d$ |

<!--en:884ea703-->
| Atenção causal | $T d^2 + T^2 d$ | alguns produtos matriciais | $2 T d$ |

<!--en:65d996a9-->
Tanto `GRU` quanto `minGRU` realizam trabalho de projeção $O(Td^2)$ e mantêm um vetor de estado $O(d)$ durante a decodificação, mas `minGRU` reduz a profundidade sequencial de treinamento de $T$ passos matriz-vetor para $O(\log_2 T)$ rodadas de varredura elemento a elemento. A atenção causal possui profundidade sequencial $O(1)$ durante o treinamento, mas seu trabalho de pontuação e mistura cresce quadraticamente como $O(T^2 d)$ (cruzando seus $8Td^2$ FLOPs de projeção em torno de $T \approx 4d$) e seu cache KV na inferência cresce linearmente como $2Td$.

<!--en:709e074b-->
### Custo Medido

<!--en:388695b3-->
Para ver onde essas leis de escalonamento se cruzam em hardware real, cronometramos uma passagem direta mais reversa em float16 com largura $d = 256$, mantendo o total de tokens por lote fixo em $B \times T = 65{,}536$ à medida que o comprimento da sequência $T$ varia de $512$ a $16{,}384$. Com o total de tokens fixo, qualquer camada cujo custo seja estritamente linear em $T$ terá uma curva horizontal, enquanto uma camada dominada por $O(T)$ passos sequenciais ou trabalho par a par $O(T^2)$ dobrará seu tempo de execução a cada duplicação de $T$.

<!--en:83efca2c-->
Varrer `time_call` nos comprimentos de sequência $T \in \{512, 1024, 2048, 4096, 8192, 16384\}$ compara o tempo real de execução de `GRU`, `minGRU` e `attention` em eixos log–log:

<!--en:3024f70d-->
As curvas empíricas de escalonamento confirmam a :numref:`tab_linear-recurrence-cost`:

<!--en:d00847cc-->
- **`GRU`:** a mais lenta em todos os comprimentos, crescendo mais de $15\times$ de $T = 512$ a $16{,}384$ porque seus $T$ passos sequenciais não podem ser paralelizados ao longo do tempo.

<!--en:a2601424-->
- **`minGRU`:** quase constante ao longo de todo o aumento de 32 vezes no comprimento da sequência.

<!--en:9779167c-->
- **`attention`:** quase constante até $T \approx 2{,}048$, regime em que projeções $O(Td^2)$ e tráfego de memória dominam, curvando-se em seguida para cima rumo a $2\times$ por duplicação assim que o termo de atenção $O(T^2 d)$ assume o domínio.

<!--en:76e47856-->
A varredura por duplicação de `minGRU` cresce menos de $50\%$; `attention`, mais rápida em comprimentos curtos, cruza-a perto de $T = 4{,}096$ e fica atrás dela em cerca de $2.5\times$ em $T = 16{,}384$.

<!--en:96784ed1-->
A varredura eficiente em trabalho de `minGRU` permanece constante e é mais rápida que `attention` em todos os comprimentos, cerca de $14\times$ em $T = 16{,}384$.

<!--en:cff0613c-->
O que ainda falta à `minGRU` é uma maneira estruturada de inicializar e controlar memórias em múltiplas escalas de tempo — a questão que a :numref:`sec_ssm` aborda por meio de modelos de espaço de estados em tempo contínuo.

<!--en:30ac03ff-->
## Resumo

<!--en:2cde00c0-->
Remover o estado anterior $\mathbf{h}_{t-1}$ das portas de uma camada recorrente produz uma recorrência afim $\mathbf{h}_t = \mathbf{a}_t \odot \mathbf{h}_{t-1} + \mathbf{b}_t$ cujos passos se compõem associativamente por $(\mathbf{a}_1, \mathbf{b}_1) \bullet (\mathbf{a}_2, \mathbf{b}_2) = (\mathbf{a}_1 \odot \mathbf{a}_2, \mathbf{a}_2 \odot \mathbf{b}_1 + \mathbf{b}_2)$. Uma varredura associativa avalia todos os $T$ estados em $O(\log_2 T)$ rodadas paralelas durante o treinamento enquanto preserva atualizações sequenciais com estado $O(1)$ durante a decodificação. Aplicada à GRU, essa simplificação origina `MinGRU`, que iguala uma RNN simples pareada em parâmetros no WikiText-103 em nível de bytes (cerca de $0.03$ nats/byte atrás de uma GRU completa) enquanto treina com tempo por token quase constante até $16{,}384$ tokens — mais de uma ordem de magnitude mais rápido que uma GRU sequencial e várias vezes mais rápido que a atenção quadrática em contextos longos.

<!--en:2294243a-->
## Exercícios

<!--en:c6872e78-->
1. **Fechamento sob composição.** Uma varredura paralela requer mais do que
   associatividade: a composta de qualquer sequência de passos precisa ser descrita por tantos
   números quanto um único passo, para que cada combinação tenha o mesmo custo.
    1. Generalize a :eqref:`eq_scan_combine` para a recorrência
       $\mathbf{h}_t = \mathbf{A}_t \mathbf{h}_{t-1} + \mathbf{b}_t$ com
       matrizes densas $\mathbf{A}_t \in \mathbb{R}^{d \times d}$, mantendo
       os fatores de cada produto na ordem correta. Conte as operações de
       multiplicação e adição de uma combinação e de um passo sequencial. Compare o
       trabalho total da varredura por duplicação, cerca de $T \log_2 T$ combinações, com
       o do laço em $T = 4096$ e $d = 64$. O que a
       comparação sugere sobre matrizes de transição densas?
    1. Para o passo escalar $h \mapsto \tanh(w_t h + c_t)$, mostre que a
       composta de dois passos com $w_1, w_2 \neq 0$ não tem a forma
       $h \mapsto \tanh(w h + c)$ para nenhum $w$ e $c$. O que uma varredura
       precisaria armazenar para representar a composta de $k$ passos?

<!--en:2ffdb390-->
1. [code] **A rota direta.** Para decaimentos escalares, a soma desenrolada
   da :eqref:`eq_lr-unrolled-gated` pode ser avaliada sem uma varredura, a partir de
   produtos cumulativos $P_t = a_1 a_2 \cdots a_t$ e uma soma cumulativa.
    1. Mostre que $h_t = P_t \sum_{s=1}^{t} b_s / P_s$. Implemente essa expressão com
       `cumprod` e `cumsum` de biblioteca e compare-a com `linear_scan` em
       floats de 32 bits para decaimentos sorteados perto de 0.9. Em qual comprimento ela falha,
       e por que a varredura não falha ali?
    1. :citet:`Feng.Tung.Ahmed.ea.2024` corrigem a fórmula trabalhando com
       logaritmos dos decaimentos e das escritas, substituindo a soma por um
       log-sum-exp cumulativo. Implemente a correção. O que ela exige
       quanto aos sinais das escritas, e como os autores contornam isso?

<!--en:98fa5295-->
1. [code] **Não linearidade do candidato.** `MinGRU` mantém uma $\tanh$ no
   candidato $\tilde{\mathbf{h}}_t$, ao passo que
   :citet:`Feng.Tung.Ahmed.ea.2024` usam um candidato linear.
    1. Partindo de $\mathbf{h}_0 = \mathbf{0}$, escreva cada coordenada de
       $\mathbf{h}_t$ como uma soma ponderada dos candidatos
       $\tilde{\mathbf{h}}_1, \ldots, \tilde{\mathbf{h}}_t$. Mostre que os
       pesos são não negativos e somam no máximo um, e deduza um limite superior para
       $|\mathbf{h}_t|$ válido em qualquer comprimento, com e sem a
       $\tanh$.
    1. Remova a $\tanh$, treine duas vezes o modelo de linguagem desta seção
       com `d2l.train_text` e compare sua perda de validação com as duas
       execuções de `MinGRU`. A diferença é maior do que a dispersão entre
       execuções? Relacione o que você observa ao seu limite.

<!--en:8351519d-->
1. [code] **Passagem de estado.** `linear_scan` aceita um estado inicial, de modo que uma
   sequência longa pode ser processada em partes.
    1. Divida uma sequência de comprimento $T$ em blocos de comprimento $\tau$, execute a
       varredura em cada bloco partindo do estado final do bloco anterior
       e verifique que os estados concatenados coincidem com uma única chamada sobre
       a sequência inteira.
    1. Agora interrompa os gradientes através do estado transportado em toda fronteira de
       bloco. Os estados não mudam. Quais contribuições para o
       gradiente da perda no passo $t$ desaparecem, e quais dependências
       o modelo treinado ainda pode usar ao gerar texto? Compare com a
       retropropagação truncada através do tempo (:numref:`sec_bptt`).

<!--en:23b396e6-->
1. [code] **Varreduras eficientes em trabalho.** ● Um escalonamento recursivo realiza menos trabalho
   do que o escalonamento por duplicação: combine pares adjacentes, reduzindo a sequência pela
   metade; faça recursivamente a varredura da sequência de metade do comprimento, o que fornece um em
   cada dois prefixos; em seguida, obtenha cada prefixo restante com mais uma combinação.
    1. Para $T = 2^k$, conte as combinações e as rodadas de combinações de cada
       escalonamento e compare ambos com os $T - 1$ passos do laço em
       $T = 16384$.
    1. Implemente ambos os escalonamentos com fatiamento, verifique ambos contra
       `sequential_scan` e cronometre-os nos comprimentos da medição
       da :numref:`subsec_linear-recurrence-cost`. A razão entre os tempos
       acompanha a razão entre as combinações? Explique por que isso pode não ocorrer em comprimentos
       curtos.

<!--en:7b3a7b51-->
[Discussões](https://d2l.discourse.group/t/36885)

<!--en:7ec304cd-->
Recorrências Lineares e Varreduras Associativas Paralelas<br>**transições de estado afins · GRU mínima (minGRU) · varreduras associativas de prefixos · complexidade vs. atenção**

<!--en:1a0384ee-->
::: {.slide title="O Gargalo de Paralelismo em GPU da Recorrência Não Linear"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:b0232b52-->
- **Gargalo sequencial:** em $T = 4{,}096$ tokens, uma GRU não linear dispara $4{,}096$ passos seriais porque o passo $t$ aguarda $\mathbf{h}_{t-1}$ dentro de $\tanh(\cdot)$.

<!--en:807e44a0-->
- **O avanço da linearização:** remover $\mathbf{h}_{t-1}$ das portas torna a transição afim ($\mathbf{h}_t = \mathbf{a}_t \odot \mathbf{h}_{t-1} + \mathbf{b}_t$).

<!--en:9055e57b-->
- **Profundidade logarítmica:** transições afins compõem-se associativamente em $\log_2 4{,}096 = 12$ rodadas paralelas.

<!--en:81c26246-->
::: {.slide title="Recorrência Linear Escalar como Soma Móvel Exponencial"}

<!--en:1fc1aaf9-->
[Fundamentos de Recorrência Linear]{.kicker}

<!--en:c805daee-->
- **Resposta ao impulso:** um pulso unitário em $s=1$ decai geometricamente como $a^{t-1}$ com meia-vida $\tau_{1/2} = \ln 2 / \ln(1/a)$.

<!--en:37c7dca9-->
- **Simetria direta-reversa:** a sensibilidade reversa $\partial h_t / \partial x_s = a^{t-s}$ coincide identicamente com o peso de retenção na passagem direta.

<!--en:da9ffc0e-->
::: {.slide title="Recorrências Vetoriais Afins Dependentes da Entrada"}

<!--en:ea2761b6-->
[Decaimentos Variantes no Tempo]{.kicker}

<!--en:1c2fa51f-->
- **Pré-computação paralela:** como $\mathbf{a}_t, \mathbf{b}_t$ dependem apenas de $\mathbf{x}_t$, todas as $T$ portas e escritas são calculadas em uma única GEMM em lote.

<!--en:0ad40049-->
- **Controle seletivo de relógio:** tokens relevantes definem $a_{t,i} \approx 0$ para gravar novos fatos; tokens de preenchimento definem $a_{t,i} \approx 1$ para congelar a memória sem decaimento.

<!--en:c6648962-->
::: {.slide title="Deduzindo a GRU Mínima (minGRU) a Partir da GRU Padrão"}

<!--en:aa03a86b-->
[A Arquitetura minGRU]{.kicker}

<!--en:3e07d0a3-->
- **Descarte das entradas recorrentes nas portas:** remove $\mathbf{W}_{\textrm{hz}}\mathbf{h}_{t-1}$, $\mathbf{W}_{\textrm{hr}}\mathbf{h}_{t-1}$ e $\mathbf{W}_{\textrm{hh}}(\mathbf{r}_t \odot \mathbf{h}_{t-1})$ da GRU padrão (Feng et al., 2024).

<!--en:6d936477-->
- **Compacta e pronta para varredura:** reduz os parâmetros em $3\times$ ($6d^2 \to 2d^2$) e se encaixa diretamente em $\mathbf{h}_t = \mathbf{a}_t \odot \mathbf{h}_{t-1} + \mathbf{b}_t$.

<!--en:e46e2bbc-->
::: {.slide title="O Que uma Camada Linear Perde — e o Que a Profundidade Recupera"}

<!--en:141be7ae-->
[Contrapartida de Expressividade]{.kicker}

<!--en:049372e0-->
- **Cegueira de camada única:** como $\mathbf{z}_t = \sigma(\mathbf{W}_\textrm{z}\mathbf{x}_t + \mathbf{b}_\textrm{z})$ não pode inspecionar $\mathbf{h}_{t-1}$, uma `minGRU` de 1 camada não sabe dizer se uma posição de memória já está ocupada e a sobrescreve em dígitos posteriores.

<!--en:db3a8eda-->
- **A profundidade acrescenta uma rodada de condicionamento ao estado por camada:** em uma pilha de 2 blocos, o estado $\mathbf{h}_t^{(1)}$ da camada 1 resume o histórico para que a porta $\mathbf{z}_t^{(2)}$ da camada 2 possa travar a posição mantendo o treinamento por varredura paralela.

<!--en:090aa603-->
::: {.slide title="Composição Associativa de Transições de Estado Afins"}

<!--en:a33813a5-->
[Álgebra das Varreduras Paralelas]{.kicker}

<!--en:0cdb1536-->
- **Fechamento sob composição:** compor dois passos afins $f_2(f_1(\mathbf{h}))$ produz um único par afim $(\mathbf{A}, \mathbf{B})$ de largura $d$ com trabalho elemento a elemento $O(d)$.

<!--en:802bff53-->
- **Associativa (não comutativa):** a ordem de agrupamento não importa, viabilizando reduções paralelas em árvore ao longo do tempo.

<!--en:62fe75bb-->
::: {.slide title="O Escalonamento de Varredura Paralela por Duplicação de Hillis–Steele"}

<!--en:20cd62bf-->
[Varredura Paralela de Prefixos]{.kicker}

<!--en:bfe69a5b-->
- **Escalonamento de saltos duplicados (Hillis & Steele, 1986):** na rodada $r = 0, 1, \ldots, \lceil \log_2 T \rceil - 1$, cada posição $t > 2^r$ combina-se com a posição $t - 2^r$ em paralelo:
  $$\text{stride } s = 1 \to 2 \to 4 \to \cdots \to 2^{\lceil\log_2 T\rceil - 1}$$

<!--en:d4230553-->
- **Duplicação vs. árvores eficientes em trabalho:** o esquema de Hillis–Steele realiza $O(T \log_2 T)$ combinações em $\lceil \log_2 T \rceil$ rodadas, enquanto a árvore de subida e descida de Blelloch (Blelloch, 1990) realiza $\sim 2T$ combinações em $2\lceil \log_2 T \rceil$ rodadas.

<!--en:5f503ad5-->
::: {.slide title="Implementando associative_scan e linear_scan" only="pytorch"}

<!--en:48bd9be4-->
[Arquitetura do Código de Varredura]{.kicker}

<!--en:6c06d3df-->
`associative_scan` fatia `earlier = x[:, :-s]` e `later = x[:, s:]` em saltos duplicados $s = 1, 2, 4, \ldots$:

<!--en:4dcbf897-->
- **Tratando estados iniciais (`h0`):** `linear_scan(a, b, h0)` incorpora um estado inicial não nulo $\mathbf{h}_0$ na escrita do primeiro passo ($\mathbf{b}_1 \leftarrow \mathbf{a}_1 \odot \mathbf{h}_0 + \mathbf{b}_1$) antes de iniciar a varredura de prefixos, viabilizando a passagem de estado bloco a bloco.

<!--en:858f2de0-->
::: {.slide title="Implementando linear_scan com jax.lax.associative_scan" only="jax"}

<!--en:48bd9be4-2-->
[Arquitetura do Código de Varredura]{.kicker}

<!--en:9f7af8cc-->
`linear_scan` entrega a operação afim `combine` à primitiva eficiente em trabalho do XLA, `jax.lax.associative_scan`:

<!--en:4dcbf897-2-->
- **Tratando estados iniciais (`h0`):** `linear_scan(a, b, h0)` incorpora um estado inicial não nulo $\mathbf{h}_0$ na escrita do primeiro passo ($\mathbf{b}_1 \leftarrow \mathbf{a}_1 \odot \mathbf{h}_0 + \mathbf{b}_1$) antes de iniciar a varredura de prefixos, viabilizando a passagem de estado bloco a bloco.

<!--en:cb638701-->
::: {.slide title="Verificando a Varredura Paralela contra a Execução Sequencial"}

<!--en:eb538359-->
[Implementação da Varredura]{.kicker}

<!--en:c7a6206d-->
`linear_scan(a, b, h0)` incorpora um estado inicial opcional $\mathbf{h}_0$ na primeira escrita ($\mathbf{b}_1 \leftarrow \mathbf{a}_1 \odot \mathbf{h}_0 + \mathbf{b}_1$) e executa a varredura associativa de prefixos ao longo do eixo temporal:

<!--en:acd7ca6f-->
Mesmo em um comprimento que não é potência de dois ($T = 100$), a varredura paralela e o laço sequencial coincidem até o erro de arredondamento em `float32` ($\sim 10^{-7}$).

<!--en:4f904f63-->
::: {.slide title="Avaliando a minGRU no WikiText-103 em Nível de Bytes"}

<!--en:a94e4287-->
[Benchmark de Modelagem de Linguagem]{.kicker}

<!--en:794a17d9-->
Usando nosso benchmark `SeqLM` de 4 blocos (janelas de $128$ bytes, $1{,}000$ passos do AdamW), comparamos `GRU` ($d = 256$), `minGRU` ($d = 256$) e uma `minGRU, d=302` pareada em parâmetros ($3.81\text{M}$ parâmetros):

<!--en:0b15c636-->
Em largura igual ($2.76\text{M}$ vs. $3.81\text{M}$ parâmetros), `minGRU` fica $\sim 0.05$ nats/byte atrás de `GRU` ($1.35$ vs. $1.30$); igualar a contagem de parâmetros (`minGRU, d=302`) reduz a diferença para $\sim 0.03$ nats/byte enquanto supera o baseline de atenção ($1.38$).

<!--en:a0640efe-->
::: {.slide title="Sondando a Utilidade do Estado: A Ablação de Reinicialização de Estado"}

<!--en:96625095-->
[Por Dentro do Modelo Treinado]{.kicker}

<!--en:161af61f-->
Quanto da qualidade de predição de `minGRU` vem do contexto transportado em $\mathbf{h}_{t-1}$ em comparação com atributos do token atual no fluxo residual? Avaliamos o modelo treinado forçando $\mathbf{h}_{t-1} = \mathbf{0}$ em cada passo (`StateReset`, de modo que $\mathbf{h}_t = \mathbf{b}_t$):

<!--en:6f59a5a9-->
- **Mais de 1.1 nats/byte vindos da memória recorrente:** zerar o estado degrada a perda de validação de **$1.35$** para **$2.48$ nats/byte** — regredindo completamente até o baseline empírico de bigramas de bytes ($2.45$ nats/byte).

<!--en:5a21db35-->
::: {.slide title="Como o Treinamento Desloca a Distribuição das Meias-Vidas das Portas"}

<!--en:600183bc-->
[Análise de Escalas de Tempo das Portas]{.kicker}

<!--en:7744a306-->
Inspecionando as portas de atualização $\mathbf{z}_t \in (0, 1)^d$ do primeiro bloco `minGRU` em um lote de validação antes e depois de $1{,}000$ passos de treinamento:

<!--en:52dd5563-->
- **Surgimento de memórias na escala de palavras:** na inicialização ($\mathbf{b}_\textrm{z} = \mathbf{0}$), apenas $1\%$–$2\%$ das portas excedem $0.9$ (meia-vida $\ge 7$ bytes); o treinamento amplia essa fração em mais de dez vezes, para $\sim 18\%$.

<!--en:e22d508e-->
- **Por que quase nenhuma porta excede $0.99$ (meia-vida de $69$ bytes):** em janelas de 128 bytes, o contexto local de palavras e sintagmas domina a perda, e a inicialização com viés zero parte longe do regime $0.99$–$0.999$ — uma limitação que a §{sec_ssm} aborda diretamente.

<!--en:2eadb055-->
::: {.slide title="Complexidade Assintótica: GRU vs. Varredura vs. Atenção"}

<!--en:5c137d8c-->
[Trabalho, Profundidade e Memória]{.kicker}

<!--en:dbe2df99-->
- **`GRU` sequencial:** $\Theta(T d^2)$ FLOPs ao longo de $\Theta(T)$ passos seriais com estado de geração $\Theta(d)$.

<!--en:3a2801f0-->
- **Varredura paralela de `minGRU`:** $\Theta(T d^2)$ FLOPs de projeção em profundidade $\Theta(\log_2 T)$, mantendo estado de inferência $\Theta(d)$.

<!--en:3e5f4fff-->
- **Cruzamento da atenção causal:** as pontuações de atenção par a par ($2T^2 d$) ultrapassam as projeções ($8Td^2$) assim que $\mathbf{T > 4d}$.

<!--en:587b593e-->
::: {.slide title="Escalonamento de Tempo Real em Comprimentos de Sequência até 16 384"}

<!--en:0240f3fd-->
[Benchmark em Hardware]{.kicker}

<!--en:22e1273b-->
Tempo de execução da passagem direta + reversa (ms) em `float16` com largura $d = 256$ e total de tokens por lote mantido constante em $B \times T = 65{,}536$ conforme $T$ varia de $512$ a $16{,}384$:

<!--en:65e987c8-->
::: {.slide title="Tráfego de Memória da Varredura por Duplicação vs. Atenção Quadrática" only="pytorch"}

<!--en:430cb597-->
[Análise de Escalonamento em PyTorch]{.kicker}

<!--en:01a6b062-->
Com o total de tokens do lote fixo em $B \times T = 65{,}536$, uma camada ideal de tempo linear apresenta uma curva completamente horizontal:

<!--en:437c2a0c-->
- **`GRU` sequencial (profundidade $O(T)$):** a mais lenta em todos os comprimentos, crescendo $>15\times$ de $T = 512$ a $16{,}384$ porque dobrar $T$ dobra o número de passos dependentes de kernel enquanto reduz pela metade o paralelismo de lote $B$.

<!--en:b207bae8-->
- **`minGRU` compilada (varredura por duplicação):** executa $\lceil \log_2 T \rceil$ passagens de memória ($9$ rodadas em $T = 512$ até $14$ rodadas em $T = 16{,}384$), subindo menos de $50\%$ ao longo de um aumento de $32\times$ no comprimento da sequência.

<!--en:8820fb37-->
- **`attention` causal (trabalho $O(T^2 d)$):** permanece plana até $T = 2{,}048$ enquanto projeções e sobrecargas fixas dominam, cruza a varredura por duplicação perto de $T = 4{,}096$ e sobe rumo a $2\times$ por duplicação — ficando atrás de `minGRU` em **$2.5\times$ em $T = 16{,}384$**.

<!--en:aa6883e8-->
::: {.slide title="Varredura XLA Eficiente em Trabalho vs. Atenção Fundida cuDNN" only="jax"}

<!--en:bb24bb81-->
[Análise de Escalonamento em JAX]{.kicker}

<!--en:01a6b062-2-->
Com o total de tokens do lote fixo em $B \times T = 65{,}536$, uma camada ideal de tempo linear apresenta uma curva completamente horizontal:

<!--en:054a52bf-->
- **`GRU` sequencial (profundidade $O(T)$):** a mais lenta em todos os comprimentos, crescendo $>15\times$ de $T = 512$ a $16{,}384$ porque dobrar $T$ dobra o número de passos sequenciais de varredura enquanto reduz pela metade o tamanho do lote $B$.

<!--en:4fa8a54c-->
- **`minGRU` eficiente em trabalho (`jax.lax.associative_scan`):** realiza $\sim 2T$ combinações elemento a elemento independentemente de $T$, permanecendo **completamente plana ($\sim 1.2\text{ ms}$) ao longo de um aumento de $32\times$ no comprimento da sequência** e superando a atenção em todos os comprimentos.

<!--en:facb1f20-->
- **`FusedAttention` cuDNN (trabalho $O(T^2 d)$):** plana até $T = 2{,}048$, curvando-se em seguida para cima rumo a $2\times$ por duplicação assim que a mistura quadrática par a par domina — ficando atrás de `minGRU` em **cerca de $14\times$ em $T = 16{,}384$**.

<!--en:54e3744e-->
::: {.slide title="Teste de Conceitos: Profundidade da Varredura, Fechamento e Cruzamento"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:bac06233-->
Responda a estas três perguntas sobre recorrências lineares e varreduras paralelas:

<!--en:403d9a05-->
1. Para uma sequência de comprimento $T = 16{,}384$, quantas rodadas paralelas leva a varredura por duplicação de Hillis–Steele em comparação com um laço sequencial, e qual é o resultado da combinação binária $(0.5, 1) \bullet (0.5, 2)$?

<!--en:dfa67805-->
2. Por que uma transição matricial densa $\mathbf{h}_t = \mathbf{A}_t \mathbf{h}_{t-1} + \mathbf{b}_t$ ($\mathbf{A}_t \in \mathbb{R}^{d \times d}$) se torna proibitivamente cara de varrer em $d = 256$, mesmo sendo a composição de matrizes associativa?

<!--en:5918dffe-->
3. Em nosso benchmark com total constante de tokens ($B \times T = 65{,}536$, $d = 256$), por que o tempo de execução de `GRU` dobra a cada duplicação de $T$, embora sua contagem total de FLOPs $B T d^2$ seja constante?

<!--en:557b98b6-->
**Respostas:**

<!--en:efc0d2c6-->
1. $\log_2 16{,}384 = \mathbf{14\text{ rounds}}$ (vs. $16{,}383$ passos sequenciais); $(0.5, 1) \bullet (0.5, 2) = (0.5 \times 0.5,\; 0.5 \times 1 + 2) = \mathbf{(0.25, 2.5)}$.

<!--en:42982fcb-->
2. Compor duas transições densas exige um produto matriz-matriz $\mathbf{A}_2 \mathbf{A}_1$ com custo de $O(d^3)$ FLOPs em vez de $O(d)$ multiplicações elemento a elemento ($d^2 = 65{,}536\times$ mais trabalho por combinação).

<!--en:86ea1fb2-->
3. Cada passo de `GRU` aguarda $\mathbf{h}_{t-1}$ e paga uma latência fixa de kernel/sincronização; assim, dobrar $T$ dobra a latência do caminho crítico sequencial.

<!--en:a87e6336-->
::: {.slide title="Resumo: Recorrências Lineares e Varreduras Associativas"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:635ac7f1-->
| Mecanismo / modelo | Definição matemática | Propriedade principal de escalonamento e modelagem |

<!--en:6918e6c9-->
| **Recorrência vetorial afim** | $\mathbf{h}_t = \mathbf{a}_t \odot \mathbf{h}_{t-1} + \mathbf{b}_t$ | Desenrola-se em $\sum_{s \le t} (\prod_{r=s+1}^t \mathbf{a}_r) \odot \mathbf{b}_s$; sinal direto e gradiente decaem à mesma taxa |

<!--en:4c1e8020-->
| **GRU mínima (`MinGRU`)** | $\mathbf{z}_t = \sigma(\mathbf{W}_\textrm{z}\mathbf{x}_t + \mathbf{b}_\textrm{z})$, $\mathbf{b}_t = (1-\mathbf{z}_t)\odot\tilde{\mathbf{h}}_t$ | Descarta $\mathbf{h}_{t-1}$ das portas ($2d^2$ parâmetros); fica $0.03$ nats/byte atrás da GRU em tamanho igual |

<!--en:36fa3d1f-->
| **Combinação associativa ($\bullet$)** | $(\mathbf{a}_1, \mathbf{b}_1) \bullet (\mathbf{a}_2, \mathbf{b}_2) = (\mathbf{a}_1 \odot \mathbf{a}_2, \mathbf{a}_2 \odot \mathbf{b}_1 + \mathbf{b}_2)$ | Comprime qualquer bloco de passos em um par de largura $d$ com trabalho $O(d)$ |

<!--en:031dfb5f-->
| **Varredura por duplicação vs. em árvore** | $\lceil \log_2 T \rceil$ vs. $2\lceil \log_2 T \rceil$ rodadas paralelas | $O(T \log T)$ vs. $O(T)$ combinações; tempo real constante até $T = 16{,}384$ |

<!--en:d24f1f6b-->
| **Cruzamento com a atenção** | Projeções $8Td^2$ vs. pontuações de atenção $2T^2 d$ | O custo quadrático da atenção domina a partir de $T \gtrsim 4d$ e cresce linearmente com $T$ por token |
