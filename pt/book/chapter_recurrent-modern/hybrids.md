<!--en:1581b396-->
# Arquiteturas Híbridas

<!--en:533910c4-->
Todos os modelos deste capítulo aprimoraram *como* um estado de tamanho fixo é atualizado, desde portas e dinâmica seletiva até regras delta com correção de erro, mas nenhum deles pode armazenar mais informação do que o tamanho do estado permite. Quando um usuário cola uma tabela de 64 códigos de produtos e preços em um prompt e pede 20 deles, um Transformer consulta todo o seu cache KV e recupera os tokens exatos, ao passo que um modelo puramente recorrente dispõe apenas do que comprimiu em seu estado fixo antes de saber quais itens seriam consultados. A recuperação em contexto (em prompts de poucos exemplos, geração aumentada por recuperação e edição de código) é onde os modelos de sequência de estado fixo atingem um teto rígido.

<!--en:0346fd25-->
A solução adotada pelos modelos de linguagem recorrentes usados em produção é pragmática: intercalar uma pequena fração de camadas de atenção completa entre os blocos recorrentes. A seguir, estabelecemos dois limites fundamentais para a recuperação com estado fixo (um limite de contagem de bits da teoria da informação e o limite inferior geométrico de Welch sobre a sobreposição de chaves), comparamos `GatedDeltaNet` puro, atenção pura e um híbrido `GA` na recuperação associativa de múltiplas consultas e no WikiText-103 em nível de bytes, fazemos a ablação da convolução curta separável em profundidade que pareia tokens adjacentes de chave e valor, quantificamos a economia de cache KV na inferência em comprimentos de contexto de 256K e resumimos todas as memórias de sequência abordadas neste capítulo.

<!--en:ddc7e40e-->
## Limites de um Estado de Tamanho Fixo

<!--en:91d6275e-->
### Contando Bits

<!--en:d2b37c26-->
Pelo princípio da casa dos pombos, um estado de $M$ números armazenados com $b$ bits cada possui no máximo $2^{Mb}$ configurações distintas. Para distinguir e reproduzir todas as $V^k$ sequências possíveis de $k$ tokens sorteados de um vocabulário de tamanho $V$, o estado deve satisfazer :cite:`Jelassi.Brandfonbrener.Kakade.ea.2024`:

<!--en:b2c5104b-->
Assim, o número máximo de tokens que um estado fixo pode recuperar cresce linearmente com o tamanho do estado $M$ e é completamente independente do comprimento do contexto $T$, enquanto o cache KV de um Transformer cresce linearmente com $T$ e nunca satura.

<!--en:515f812f-->
Na prática, memórias matriciais lineares atingem um limite geométrico muito antes de saturar sua contagem bruta de bits. Em nosso benchmark de recuperação associativa abaixo, uma sequência armazena até 64 pares com chaves sorteadas dentre 128 símbolos e valores dentre 4 símbolos (no máximo $128 \times 2 = 256$ bits de informação de tabela, ou $64 \times 2 = 128$ bits para os 64 valores), enquanto duas camadas `GatedDeltaNet` com 8 cabeças de estados float32 $4 \times 4$ comportam $256 \times 32 = 8{,}192$ bits — mais de $30\times$ os bits necessários. Por que uma memória matricial perde pares bem abaixo de sua contagem bruta de bits?

<!--en:30455f5b-->
### Chaves Sobrepostas

<!--en:f3d79c22-->
Quer uma cabeça matricial $\mathbf{S} \in \mathbb{R}^{d_v \times d_k}$ seja atualizada aditivamente (:numref:`sec_matrix-state`) ou pela regra delta rumo ao ajuste de mínimos quadrados (:numref:`sec_deltanet`), a leitura linear exata $\mathbf{S}\mathbf{k}_j = \mathbf{v}_j$ para valores arbitrários exige que as chaves armazenadas sejam linearmente independentes — e $\mathbb{R}^{d_k}$ comporta no máximo $d_k$ vetores linearmente independentes. Assim que o número de chaves armazenadas $m$ excede a dimensão da cabeça $d_k$, as chaves *precisam* se sobrepor, não importa como o treinamento as escolha.

<!--en:7ccf6cc0-->
**Proposição (Limite de Welch).** Sejam $\mathbf{k}_1, \ldots, \mathbf{k}_m$ vetores unitários em $\mathbb{R}^{d_k}$ com $m > d_k$. Então a média do produto interno ao quadrado sobre todos os pares distintos $i \neq j$ é pelo menos :cite:`Welch.1974`:

<!--en:3abeca33-->
**Demonstração.** Seja $\mathbf{G} = \sum_{i=1}^m \mathbf{k}_i \mathbf{k}_i^\top \in \mathbb{R}^{d_k \times d_k}$. Seu traço é $\sum_{i=1}^m \|\mathbf{k}_i\|^2 = m$, de modo que seus $d_k$ autovalores somam $m$. Por Cauchy–Schwarz, a soma dos quadrados de seus autovalores, que é igual a $\|\mathbf{G}\|_F^2 = \sum_{i,j} (\mathbf{k}_i^\top \mathbf{k}_j)^2$, é pelo menos $m^2 / d_k$. Subtraindo os $m$ termos diagonais $(\mathbf{k}_i^\top \mathbf{k}_i)^2 = 1$, restam pelo menos $m^2 / d_k - m = m(m - d_k)/d_k$ distribuídos entre os $m(m - 1)$ pares fora da diagonal. $\blacksquare$

<!--en:832c8baa-->
Em uma cabeça de dimensão $d_k = 4$, $m = 64$ chaves unitárias precisam ter sobreposição quadrática média de pelo menos $60 / (4 \times 63) \approx 0.24$ — quase indistinguível de vetores unitários aleatórios ($1/d_k = 0.25$). Ampliar a cabeça para $d_k = 16$ reduz o piso de Welch para $48 / (16 \times 63) \approx 0.05$.

<!--en:77e4b707-->
Isso prevê duas assinaturas experimentais claras na recuperação associativa de múltiplas consultas:

<!--en:26dc9108-->
1. Uma pilha pura de `GatedDeltaNet` se degradará à medida que o número de pares armazenados $n$ ultrapassar sua capacidade de estado, enquanto quadruplicar seus elementos de estado por camada (de $8 \times 4^2 = 128$ para $2 \times 16^2 = 512$ com largura fixa $d = 32$) deslocará a degradação para cargas de pares cerca de $4\times$ maiores.

<!--en:58a79148-->
2. Substituir apenas um dos dois blocos recorrentes por atenção causal completa (`GA`) eliminará completamente a queda de capacidade, porque a camada de atenção retém todos os tokens em seu cache.

<!--en:cd1044c9-->
## Recuperação com uma Camada de Atenção

<!--en:df9a25d5-->
### Quatro Modelos

<!--en:4d445b3a-->
Testamos quatro modelos `d2l.SeqLM` de dois blocos ($d = 32$) na recuperação associativa de múltiplas consultas (`num_keys=128`, `num_values=4`, cargas $n \in \{4, 8, 16, 32, 64\}$):

<!--en:f339b3bb-->
- **`Gated DeltaNet` (`GG`):** 8 cabeças de tamanho 4 ($128$ elementos de estado/camada);

<!--en:16ef808a-->
- **`Gated DeltaNet, 4x state` (`GG, num_heads=2`):** 2 cabeças de tamanho 16 ($512$ elementos de estado/camada, mesma contagem de parâmetros);

<!--en:febf868e-->
- **`attention` (`AA`):** atenção causal de 2 cabeças (`d2l.AttentionMixer`) com a mesma convolução causal separável em profundidade de largura 4 sobre $(\mathbf{Q}, \mathbf{K}, \mathbf{V})$ e sem codificação posicional (`rope=False`);

<!--en:5c822ac4-->
- **`hybrid` (`GA`):** `GatedDeltaNet` no bloco 1 seguido de `AttentionMixer` no bloco 2.

<!--en:214b301b-->
### A Varredura de Recuperação

<!--en:dfe57736-->
Treinamos duas sementes de cada arquitetura por 2000 atualizações com `d2l.train_recall` e avaliamos a acurácia em diferentes cargas de pares.

<!--en:04afeb82-->
Calculamos agora a média das curvas de recuperação nas duas execuções de cada variante e traçamos a acurácia em função do número de pares armazenados $n \in \{4, 8, 16, 32, 64\}$:

<!--en:a5d956ab-->
Ambas as previsões se confirmam:

<!--en:aa25a4c0-->
1. **Escalonamento da capacidade de estado em `GatedDeltaNet`:** com 128 elementos de estado/camada (`GG`), a recuperação cai de cerca de $1.00$ em 4 pares para algo entre $0.6$ e $0.7$ em 32 pares e cerca de $0.5$ em 64 pares. Quadruplicar o estado para 512 elementos/camada (`Gated DeltaNet, 4x state`) mantém a recuperação próxima de $1.00$ até 32 pares. Em 64 pares, ele recupera a maioria dos pares, entre cerca de $0.8$ e $1.0$ dependendo da execução.

<!--en:30b597ae-->
2. **Uma camada de atenção restaura a recuperação exata:** tanto `attention` (`AA`) quanto o `hybrid` (`GA`) alcançam recuperação de $1.00$ em todas as cargas até 64 pares em todas as execuções — espelhando os resultados em larga escala de :citet:`Waleffe.Byeon.Riach.ea.2024`.

<!--en:564d270c-->
### A Convolução Curta

<!--en:b22823a2-->
Por que incluímos uma convolução causal separável em profundidade de largura 4 antes de nossos misturadores recorrentes e de atenção? Na recuperação associativa, cada valor chega no token $t$ imediatamente *após* sua chave no token $t - 1$. Sem mistura local de tokens (`conv_width=1`), uma única camada de estado matricial no passo $t$ vê apenas o token de valor e não consegue associá-lo ao token de chave precedente. Façamos a ablação da convolução definindo `conv_width=1` em `GG`:

<!--en:667dd67d-->
Remover a convolução causal de largura 4 degrada a recuperação em absolutamente todas as cargas (em cerca de $10$ a $35$ pontos percentuais, derrubando até mesmo a recuperação de 4 pares para algo entre $0.8$ e $0.9$).

<!--en:a2021b28-->
## Modelagem de Linguagem em Tamanho Igual

<!--en:13387905-->
Como se comparam `GatedDeltaNet` puro (`GGGG`), um híbrido 3 para 1 (`GGGA`) e `attention` causal pura (`AAAA`) em nosso benchmark WikiText-103 em nível de bytes (`d2l.SeqLM`, 4 blocos com largura $d = 256$)? Fazemos a pergunta duas vezes: primeiro nas janelas de 128 bytes usadas ao longo deste capítulo e depois em janelas de 1024 bytes, para ver se um contexto mais longo separa um estado fixo de um cache crescente. Nas duas vezes treinamos por 8000 passos e não pelos 1000 passos das seções anteriores, porque um modelo aprende a usar contexto distante tardiamente no treinamento. As perdas abaixo são, portanto, menores do que as das tabelas de texto anteriores e não podem ser comparadas com elas.

<!--en:ce088511-->
### Janelas Curtas

<!--en:48587b4d-->
Carregamos primeiro o conjunto de dados `WikiText103` de 128 bytes:

<!--en:e4be558e-->
A comparação precisa de mais uma variante para ser justa. O Mamba, a atenção linear com portas e o Gated DeltaNet misturam tokens vizinhos com uma convolução causal de largura 4 antes de sua recorrência, ao passo que o misturador de atenção de nossos benchmarks de texto não teve nenhuma. Uma vantagem de `GatedDeltaNet` sobre `attention` poderia, portanto, dever-se à convolução e não à memória. Damos à atenção a mesma convolução em uma quarta variante, como fizemos no experimento de recuperação.

<!--en:52d2eb8f-->
Para esse fim, `text_model(layout, d)` constrói um `d2l.SeqLM` de 4 blocos cujos misturadores seguem uma cadeia `layout` de quatro letras formadas por `'G'` (`GatedDeltaNet`, 4 cabeças), `'A'` (`AttentionMixer`, 8 cabeças), `'C'` (a mesma atenção precedida por uma convolução causal de largura 4) e `'R'` (uma `GRU`, para as janelas mais longas abaixo):

<!--en:d3490b2b-->
Treinamos duas execuções de cada um entre `'GGGG'`, `'GGGA'`, `'AAAA'` e `'CCCC'` com largura $d = 256$ por 8000 passos via `d2l.text_table`:

<!--en:83039a31-->
Em janelas de 128 bytes, três das quatro variantes terminam juntas: `Gated DeltaNet` em cerca de $1.16$ nats por byte, e o híbrido `GGGA` e a atenção com a convolução em cerca de $1.15$. Apenas `attention` sem a convolução fica distante, cerca de $0.03$ atrás, em $1.18$. Nesse comprimento, a perda é dominada pela sintaxe local: ela mal se altera após os primeiros 16 bytes de uma janela (:numref:`subsec_deep-rnn`), de modo que a tabela mede sobretudo quão bem um misturador combina bytes vizinhos.

<!--en:43b6a5d3-->
A convolução explica, assim, todo o déficit da atenção simples. Com ela, a atenção empata com o híbrido. Ambos ficam à frente de `Gated DeltaNet` por no máximo $0.01$, que é aproximadamente o que separa duas execuções de uma mesma variante, de modo que não extraímos nenhuma classificação disso. Em janelas curtas, nem a memória matricial nem o cache têm qualquer vantagem que a mistura local não explique, e a única camada de atenção do híbrido nada acrescenta que possamos medir. Essa camada importa onde é necessária uma consulta exata de longo alcance (Exercício :exref:`ex_hybrids-recall-in-text`). Ela passa a importar em texto real quando as janelas são suficientemente longas?

<!--en:d343be28-->
### Janelas Longas

<!--en:ebd23841-->
Janelas de 128 bytes não conseguem mostrar o que um estado fixo perde frente a um cache crescente, nem o que um estado vetorial perde frente a uma memória matricial. Treinamos, portanto, quatro misturadores em janelas de 1024 bytes: uma pilha de `GRU`s (`'RRRR'`), `Gated DeltaNet`, o híbrido `GGGA` e atenção com a convolução. O tamanho do lote cai de 64 para 8, de modo que cada passo continua vendo o mesmo número de bytes e os 8000 passos a mesma quantidade de texto.

<!--en:70047655-->
A média sobre uma janela esconde em que parte da janela cada modelo ganha. Um modelo que aproveita todo o seu contexto continua melhorando conforme a posição cresce, ao passo que um que resume apenas os bytes recentes para de melhorar cedo. Para distinguir os dois, calculamos a média da perda de validação das duas execuções sobre faixas de posições $[a, 2a)$ que dobram de comprimento, dos bytes 16–31 até os bytes 512–1023:

<!--en:1ca8c683-->
Janelas mais longas ajudam todos os modelos que treinamos em ambos os comprimentos. `Gated DeltaNet` termina entre $1.11$ e $1.12$ e o híbrido entre $1.07$ e $1.08$, contra $1.16$ e $1.15$ em janelas de 128 bytes. A atenção com a convolução termina em cerca de $1.07$ na maioria das execuções. Cerca de uma execução em cinco termina perto de $1.12$, por uma razão que explicamos a seguir. A `GRU` atinge $1.09$. Ela é de longe a variante mais lenta, levando cerca do dobro do tempo por passo da segunda mais lenta ou mais, porque só ela processa uma janela um passo após o outro.

<!--en:481c9327-->
As três variantes que empatavam em janelas curtas já não empatam, e as colunas da tabela mostram onde elas se separam. Dos primeiros 128 bytes de uma janela até os últimos 512, a perda da `GRU` cai cerca de $0.07$ e a do `Gated DeltaNet` cerca de $0.08$. O híbrido ganha cerca de $0.13$, e a atenção, na maioria das execuções, cerca de $0.16$. O gráfico localiza o ganho com maior precisão. Até o byte 127 os estados fixos se sustentam bem: a `GRU` tem a menor perda em todas as faixas, a atenção tem a maior nas primeiras faixas, e o híbrido é indistinguível do `Gated DeltaNet` puro. Além do byte 128, a `GRU` e o `Gated DeltaNet` ganham pouco mais, cerca de $0.03$ até a última faixa. O híbrido continua caindo. Ele deixa o `Gated DeltaNet` para trás no byte 128 e, do byte 256 em diante, fica abaixo também da `GRU`. Nos bytes 512–1023, ele supera o `Gated DeltaNet` em cerca de $0.05$ e a `GRU` em cerca de $0.02$. Toda essa vantagem provém da única camada de atenção em seu quarto bloco.

<!--en:7de36247-->
A atenção é a que cai mais, embora não em todas as execuções. Na maioria das execuções ela termina entre $1.03$ e $1.04$ nos bytes 512–1023, cerca de $0.02$ à frente do híbrido e o melhor dos quatro modelos. Cerca de uma execução em cinco fica para trás. Ela termina em torno de $1.12$ no geral e em cerca de $1.10$ na última faixa, não melhor que o `Gated DeltaNet`. O gráfico mostra a média das duas execuções da tabela; por isso, quando uma delas é desse tipo, a curva da atenção termina acima da curva do híbrido e não abaixo dela.

<!--en:4d86a6c5-->
Os dois tipos de execução diferem por um único evento. Durante mais ou menos os primeiros mil passos, todas as execuções seguem a mesma perda de treinamento. Na maioria das execuções, a perda cai então subitamente em cerca de $0.05$, em algum passo entre 1000 e 5000. Uma execução atrasada declina suavemente e nunca apresenta essa queda. A queda é o momento em que a atenção aprende a copiar. O texto se repete: um nome, uma data ou uma expressão costuma reaparecer dentro de um quilobyte. Um modelo que encontra a ocorrência anterior dos bytes que acabou de ler e prevê o byte que os seguiu lá ganha a cada repetição desse tipo. :citet:`Olsson.Elhage.Nanda.ea.2022` chamam esse circuito de *cabeça de indução*, e já o encontramos na :numref:`sec_what-attention-computes`. Podemos testá-lo diretamente. Em janelas que contêm duas vezes o mesmo trecho de 512 bytes, uma execução que passou pela queda prevê a segunda cópia com $0.6$ a $0.8$ da perda da primeira. Uma execução atrasada prevê ambas as cópias com quase a mesma perda ao longo de todos os 8000 passos. Nos primeiros 128 bytes de uma janela, onde há pouco de onde copiar, os dois tipos de execução são indistinguíveis.

<!--en:4ae70aed-->
Uma execução atrasada não é instável. Sua perda não diverge, e seus gradientes são tão grandes quanto os das demais execuções. Ela simplesmente se atrasa. O passo em que o circuito se forma varia com a semente, e o escalonamento em cosseno deixa pouca taxa de aprendizado após cerca do passo 6000, de modo que uma execução que não tenha formado o circuito até lá já não o forma. A convolução curta ajuda aqui assim como ajudou na tarefa de recuperação: sem ela, a maioria das execuções não apresenta queda até o passo 5000. Também testamos outras taxas de aprendizado, ausência de decaimento de pesos e um número diferente de cabeças de atenção. As falhas tornaram-se mais raras em um caso e não desapareceram em nenhum. Quedas súbitas desse tipo são típicas quando uma rede precisa montar um circuito a partir de partes que têm pouca utilidade isoladamente, e constituem um bom motivo para treinar mais de uma semente antes de classificar duas arquiteturas.

<!--en:eafdd120-->
Com um contexto longo e treinamento suficiente, portanto, o texto exibe uma forma mais branda do que a tarefa de recuperação mostrou. O cache crescente é o que mais ganha com bytes distantes, uma única camada de atenção entre três recorrentes recupera boa parte desse ganho, e um estado fixo isolado é o que menos ganha. Em janelas de 128 bytes não há bytes distantes a explorar, razão pela qual a tabela de janelas curtas não pode revelar isso.

<!--en:2f913eb3-->
## Memória na Inferência

<!--en:e1f1db72-->
Durante a geração autorregressiva, a memória por sequência determina tanto o tamanho máximo de lote no atendimento quanto a velocidade de decodificação limitada por largura de banda de memória:

<!--en:15134214-->
- **Camada de atenção de consultas agrupadas** ($n_\textrm{kv} = 8$ cabeças chave–valor de dimensão $d_\textrm{head} = 128$ em floats de 16 bits): armazena $2 \times n_\textrm{kv} \times d_\textrm{head} \times 2 = 4\textrm{ KB}$ *por token* — atingindo $512\textrm{ MB}$ por camada em $T = 128\textrm{K}$ tokens.

<!--en:430070c6-->
- **Camada recorrente / de estado matricial** (por exemplo, Mamba-2 com largura $4{,}096$, $8{,}192$ canais e dimensão de estado $128$ em floats de 16 bits): armazena um valor fixo de $8{,}192 \times 128 \times 2 = 2\textrm{ MB}$ *independentemente do comprimento do contexto* (ultrapassado pelo cache KV da camada de atenção após apenas $512$ tokens).

<!--en:b79cac3d-->
Em uma arquitetura híbrida, apenas as camadas de atenção acumulam um cache KV crescente (:numref:`fig_hy-cache`). Um modelo de 32 camadas com 4 camadas de atenção (1 em 8, como no Jamba :cite:`Lieber.Lenz.Bata.ea.2024`) reduz o cache de 256K tokens de $32\textrm{ GB}$ para $4\textrm{ GB}$, enquanto híbridos 3 para 1 baseados em Gated DeltaNet, como Qwen3-Next :cite:`Qwen.Team.2025` e Kimi Linear :cite:`Kimi.Team.2025b`, reduzem o cache KV em $4\times$.

<!--en:13c29e5e-->
![Memória mantida por sequência durante a geração, em função do comprimento do contexto, para um modelo de 32 camadas com atenção de consultas agrupadas (8 cabeças chave–valor de dimensão 128) e estados recorrentes do porte do Mamba-2, em números de 16 bits. O cache de um transformer atinge 32 GB em 256K tokens; um modelo puramente recorrente permanece em 64 MB em qualquer comprimento; um híbrido com 4 camadas de atenção mantém um oitavo do cache do transformer.](../img/mdl-modernrnn-hybrid-cache.svg)

<!--en:a459749c-->
## Comparação das Memórias do Capítulo

<!--en:26f760e5-->
A :numref:`tab_hy-memories` compara todos os misturadores de sequência construídos neste capítulo ao lado da atenção causal e do híbrido (com $d$ denotando a largura do modelo, $N$ a dimensão do estado, $H = 2d$ os canais expandidos no Mamba, $h$ o número de cabeças e $T$ o comprimento da sequência).

<!--en:2a9162ec-->
:As memórias deste capítulo. Texto: perda de validação em nats por byte no WikiText-103 em nível de bytes, janelas de 128 bytes, duas execuções por modelo; parâmetros entre parênteses. Os modelos desta seção foram treinados por 8000 passos e os demais por 1000, de modo que apenas perdas com o mesmo número de passos podem ser comparadas. Em janelas de 1024 bytes após 8000 passos, a atenção com a convolução lidera na maioria das execuções, à frente do híbrido, da GRU e do Gated DeltaNet.

<!--en:a5ea812f-->
| Memória | Estado por camada na geração | Treinamento | Tarefa sintética | Texto |

<!--en:88b2912a-->
| LSTM, GRU | $2d$, $d$ | um passo após o outro | portas iniciadas perto de um retêm um símbolo por 200 passos; iniciadas em meio, perdem-no antes de 50 | 1.29 a 1.30 (4.3 M, 3.8 M) |

<!--en:0ae789be-->
| minGRU | $d$ | varredura | no nível de acaso após 100 passos; com as escalas de tempo do S4D, recupera após 1000 | 1.34 a 1.35 (2.8 M) |

<!--en:25e70d9e-->
| S4D | $dN$ | convolução ou varredura | recupera após 1000 passos; no máximo um em cinco em cópia seletiva | não treinado |

<!--en:9a79917b-->
| Mamba | $HN$ | varredura | 0.98 ou mais em cópia seletiva | 1.30 (4.0 M) |

<!--en:c50f8233-->
| atenção linear com portas | $d^2/h$ | blocos | cerca de metade de 64 pares com 128 elementos, mais com 512 | não treinado |

<!--en:b595eddd-->
| Gated DeltaNet | $d^2/h$ | blocos com sistema triangular | 0.95 ou mais das chaves reescritas, contra cerca de 0.9 na atenção linear com portas | 1.16 após 8000 passos (3.6 M) |

<!--en:d7787a68-->
| atenção | $2dT$ | atenção fundida sobre todas as posições | todos os pares em qualquer carga | 1.38 a 1.39; após 8000 passos 1.18, e 1.15 com a convolução de largura 4 (3.3 M) |

<!--en:932de43b-->
| híbrido | estados recorrentes mais $2dT$ por camada de atenção | ambos | todos os pares, com atenção em um de dois blocos | 1.15 após 8000 passos (3.5 M) |

<!--en:4dd42c83-->
Ler as colunas em conjunto resume as contrapartidas de projeto:

<!--en:bf16ff18-->
- Para **fluxo contínuo de baixo consumo ou processamento contínuo de sensores/áudio**, em que a consulta exata de tokens passados arbitrários não é necessária, recorrências clássicas com portas ou SSMs seletivos oferecem processamento compacto com estado $O(1)$.

<!--en:b787eadd-->
- Para **modelos fundacionais de contexto longo**, intercalar recorrências matriciais paralelas em blocos baseadas na regra delta (`GatedDeltaNet`) ou SSMs seletivos (`Mamba-2`) com uma pequena proporção de camadas de atenção completa ($1{:}3$ a $1{:}7$) combina treinamento paralelo em tempo linear, caches KV de inferência $4\times$–$8\times$ menores e recuperação exata endereçável por conteúdo.

<!--en:30ac03ff-->
## Resumo

<!--en:ca8a0f99-->
Um estado de tamanho fixo de $M$ números com $b$ bits cada pode distinguir no máximo $2^{Mb}$ históricos ($Mb \ge k \log_2 V$ para recuperar $k$ tokens de um vocabulário $V$). Em camadas de estado matricial, a capacidade é restringida ainda antes pela geometria: pelo limite de Welch, $m > d_k$ chaves unitárias em $\mathbb{R}^{d_k}$ precisam ter sobreposição quadrática média de pelo menos $(m - d_k)/(d_k(m - 1))$, causando interferência entre chaves tanto em atualizações aditivas quanto nas baseadas na regra delta. Na recuperação associativa de múltiplas consultas, um modelo `GatedDeltaNet` puro se degrada assim que o número de pares supera seus elementos de estado, enquanto quadruplicar os elementos de estado escala a capacidade proporcionalmente e substituir um único bloco recorrente por atenção completa (`GA`) restaura $100\%$ de recuperação em todas as cargas. Uma convolução causal de largura 4 antes do misturador é essencial para que tokens adjacentes de chave e valor possam ser associados em uma única camada. Em texto no nível de bytes, as diferenças são menores e dependem do comprimento da janela. Em janelas de 128 bytes, `Gated DeltaNet`, o híbrido e a atenção com a convolução terminam a cerca de $0.01$ nats por byte um do outro após 8000 passos, e o déficit da atenção simples, cerca de $0.03$, desaparece assim que ela recebe a mesma convolução. Em janelas de 1024 bytes, os modelos se separam além do byte 128: a atenção é a que mais ganha com contexto distante na maioria das execuções, seguida pelo híbrido, e o `Gated DeltaNet` puro é o que menos ganha. Durante a geração, apenas as camadas de atenção de um híbrido exigem um cache KV crescente, reduzindo a memória de cache na inferência proporcionalmente à fração de camadas de atenção.

<!--en:2294243a-->
## Exercícios

<!--en:4cd5dd58-->
1. **O limite de contagem.** Um modelo lê uma cadeia de $k$ tokens de um
   vocabulário de $V$ e precisa em seguida reproduzi-la.
    1. Prove a :eqref:`eq_hy-counting` para um modelo cujo estado entre a leitura
       e a escrita tem $M$ números de $b$ bits e cuja saída é uma
       função determinística desse estado.
    1. Suponha, em vez disso, que o modelo possa produzir uma cadeia incorreta com
       probabilidade de no máximo $\epsilon$ quando a cadeia é sorteada uniformemente.
       Mostre que $Mb \ge k \log_2 V + \log_2(1 - \epsilon)$. (Dica: conte
       as cadeias que cada estado consegue decodificar corretamente.)
    1. Quantos tokens de um vocabulário de 50 000 um modelo com 48 camadas
       de estado do Mamba-2, de 2 MB cada em números de 16 bits, consegue copiar no máximo? Por que
       nenhum modelo desse porte chega perto disso na prática?

<!--en:5b29ceba-->
1. **Memória para muitos usuários.** Uma GPU com 80 GB atende um modelo de 32
   camadas, com os tamanhos de cache da :numref:`fig_hy-cache`, depois que 16 GB da
   memória da GPU são ocupados pelos pesos.
    1. Quantas sequências de 128K tokens a GPU consegue atender simultaneamente com o
       transformer, o híbrido com 4 camadas de atenção e o modelo
       recorrente?
    1. A atenção de consultas agrupadas com menos cabeças chave–valor e números de 8 bits
       para o cache reduzem, cada um, o cache pela metade. Aplique ambos ao
       transformer e ao híbrido e repita a contagem. Qual das duas
       mudanças também poderia encolher os estados recorrentes do híbrido, e que
       fração da memória do híbrido esses estados passam a ocupar após ambas as
       mudanças?

<!--en:f1e0b0a0-->
1. **Sobreposição e treinamento.**
    1. Quão melhores do que chaves aleatórias o treinamento consegue tornar as chaves de uma
       cabeça? Divida o limite da :eqref:`eq_hy-welch` por $1/d_k$, a sobreposição
       quadrática média de chaves unitárias aleatórias, e avalie a razão para 64
       chaves nas dimensões 4, 8, 16 e 32. Em quais dessas cabeças
       chaves treinadas podem ser claramente melhores do que chaves aleatórias?
    1. [code] Treine o modelo pequeno de Gated DeltaNet da varredura com 4000
       e 8000 atualizações (`num_updates` de `d2l.train_recall`). Sua
       recuperação em 32 e 64 pares se aproxima da do híbrido? O que a
       resposta indica sobre faltar treinamento ou faltar capacidade ao modelo
       pequeno?
    1. [code] Sorteie as chaves dentre 64 e dentre 512 possíveis (`num_keys`,
       ajustando o vocabulário de `recall_model` de acordo). Uma sequência
       continua armazenando no máximo 64 pares. Por que o número de chaves possíveis
       pode alterar a recuperação?

<!--en:98942848-->
1. [code] **Onde e quanta atenção?**
    1. Treine o híbrido `AG`, com atenção no primeiro bloco, e
       compare sua recuperação com a de `GA`. A posição da
       camada de atenção importa? Considere qual camada consegue reunir cada chave
       com o valor que a sucede.
    1. Treine modelos de quatro blocos `GGGG`, `GGGA` e `GAGA` de mesma
       largura. Duas camadas recorrentes adicionais deslocam a curva de recuperação tanto quanto
       quatro vezes mais estado por camada deslocou, e uma camada de atenção
       entre quatro ainda recupera todos os pares?

<!--en:4eaa1cad-->
1. [code] **Recuperação em texto.** Nas janelas de validação do
   WikiText-103 em nível de bytes, marque as posições cujo byte completa uma cadeia de pelo
   menos oito bytes que já ocorreu anteriormente na mesma janela.
   :exlabel:`ex_hybrids-recall-in-text`
    1. Compare a perda dos modelos treinados de Gated DeltaNet, híbrido e
       atenção (`trained`) nas posições marcadas e em todas as
       demais posições. A vantagem da atenção em recuperação aparece onde o
       texto se repete?
    1. Repita com janelas de 512 bytes (`num_steps=512`, com menos
       janelas por passo). Como muda a fração de posições marcadas
       e, com ela, a diferença entre os modelos?

<!--en:4e181a9c-->
1. [code] **Observando o circuito de cópia se formar.** Construa janelas de validação de
   1024 bytes cuja segunda metade repete a primeira. Treine a atenção com
   a convolução (`'CCCC'`) em janelas comuns de 1024 bytes e,
   a cada 250 passos, registre a perda de treinamento e a razão entre a perda na
   segunda metade das janelas repetidas e a perda na primeira.
    1. Em qual passo a razão cai abaixo de 1, e a perda de treinamento
       sofre a queda no mesmo passo?
    1. Repita com várias sementes. Quanto varia o passo da queda,
       e como se parece uma execução que não sofre queda em 8000 passos?

<!--en:8eef31cf-->
[Discussões](https://d2l.discourse.group/t/36785)

<!--en:f2eef1a1-->
Arquiteturas Híbridas: Combinando Recorrência com Atenção Global<br>**limites de capacidade de informação e de Welch · híbridos Gated DeltaNet + atenção · associação por convolução local · escalonamento do cache KV**

<!--en:2ecef890-->
::: {.slide title="Por Que Todo Estado de Tamanho Fixo Atinge um Teto em Contexto"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:72330d61-->
- **Limite de compressão pré-consulta:** um estado recorrente fixo $\mathbf{S}_t$ precisa comprimir todos os $64$ pares do prompt *antes* de saber quais $20$ chaves serão consultadas.

<!--en:f385eadb-->
- **Consulta de atenção pós-consulta:** a atenção completa retém a tabela KV bruta para acesso aleatório exato com custo de memória $O(T)$.

<!--en:64d6b809-->
- **O princípio híbrido:** intercalar 1 camada esparsa de atenção a cada 3–7 camadas recorrentes.

<!--en:477dfd88-->
::: {.slide title="Limite 1: O Limite de Contagem de Bits da Teoria da Informação"}

<!--en:9225a70c-->
[Limite de Capacidade da Casa dos Pombos]{.kicker}

<!--en:84e1b112-->
- **Bits brutos abundantes:** nosso modelo `GG` de 2 camadas ($8$ cabeças de $4 \times 4$) comporta **$8{,}192$ bits `float32`**, enquanto $64$ respostas de quatro valores carregam apenas **$128$ bits** ($>30\times$ menor).

<!--en:81f3e58b-->
- **Gargalo algébrico-linear:** memórias matriciais saturam o posto $d_k$ muito antes de esgotar os bits brutos de ponto flutuante.

<!--en:af9ab242-->
::: {.slide title="Limite 2: Independência Linear e o Limite de Sobreposição de Welch"}

<!--en:67ff6741-->
[Limite Geométrico de Capacidade]{.kicker}

<!--en:43fc1db2-->
- **Déficit de Gram de posto $d_k$:** $\mathbf{G} = \sum_{i=1}^m \mathbf{k}_i \mathbf{k}_i^\top \in \mathbb{R}^{d_k \times d_k}$ tem traço $m$ e posto $\le d_k$, logo Cauchy–Schwarz impõe $\|\mathbf{G}\|_F^2 \ge m^2 / d_k$.

<!--en:ed7abb7a-->
- **Piso linear universal:** aplica-se a *toda* leitura matricial linear $\mathbf{y} = \mathbf{S}\mathbf{q}$ (`GLA`, `DeltaNet`, `Longhorn`).

<!--en:50d16e95-->
::: {.slide title="O Que o Limite de Welch Prevê para Embeddings de Chaves Treinados"}

<!--en:76f3550d-->
[Da Teoria ao Experimento]{.kicker}

<!--en:4e528ce1-->
- **Em $d_k = 4, m = 64$:** o limite inferior de Welch ($0.2381$) equivale a **$95.2\%$** da sobreposição aleatória ($1/4 = 0.2500$), deixando à descida de gradiente espaço quase nulo para reduzir interferência cruzada.

<!--en:9f7dd6d6-->
- **Em $d_k = 16, m = 64$:** o limite de Welch cai $5\times$ para **$0.0476$**, prevendo um salto de capacidade de $4\times$ quando a largura da cabeça quadruplica com largura fixa do modelo $d = 32$.

<!--en:f2fe10a9-->
::: {.slide title="Quatro Arquiteturas de 2 Blocos na Recuperação Associativa"}

<!--en:9e700cb8-->
[Projeto Experimental Controlado]{.kicker}

<!--en:e9d725ef-->
- **Quatro pilhas pareadas de 2 blocos ($d = 32$):**
  1. `GG` ($8$ cabeças de $4 \times 4 = 128$ floats/camada).
  2. `GG, 4x state` ($2$ cabeças de $16 \times 16 = 512$ floats/camada, mesmos parâmetros).
  3. `AA` ($2$ camadas de atenção causal completa).
  4. Híbrido `GA` (`GatedDeltaNet` $\to$ `Attention`, $50\%$ do cache KV).

<!--en:de42743a-->
::: {.slide title="Recuperação Associativa de Múltiplas Consultas: 4 a 64 Pares Chave–Valor"}

<!--en:64d6cfe8-->
[Resultados da Varredura de Recuperação]{.kicker}

<!--en:a2c88975-->
Recuperação média em duas execuções de treinamento ($2{,}000$ atualizações do AdamW alternando entre cargas de pares $n \in \{4, 8, 16, 32, 64\}$; acaso $= 0.25$):

<!--en:6b690235-->
::: {.slide title="1 Camada de Atenção Remove o Teto; Estado 4x o Desloca"}

<!--en:c77cc3d1-->
[Interpretando a Varredura de Recuperação]{.kicker}

<!--en:82085b9d-->
- **Escalonamento de estado 4× (`GG` vs. `GG, 4x state`):** quadruplicar os elementos por cabeça de $128$ para $512$ floats/camada eleva a recuperação de 64 pares de **$\approx 0.5$ para entre $0.8$ e $1.0$** com igual contagem de parâmetros.

<!--en:402264f7-->
- **Por que a convolução curta importa:** tokens adjacentes $(k_i, v_i)$ exigem convolução causal de largura 4 para que o produto externo $\mathbf{v}_t \mathbf{k}_t^\top$ no passo $t$ associe ambos os tokens.

<!--en:7a04e18f-->
::: {.slide title="Por Que a Convolução Causal de Largura 4 É Essencial"}

<!--en:6a14c4c2-->
[Ablação da Associação Local de Tokens]{.kicker}

<!--en:72ec7701-->
O que acontece se removermos a convolução causal separável em profundidade de largura $4$ antes de `GatedDeltaNet` definindo `conv_width=1`?

<!--en:f7fcc268-->
- **Por que `conv_width=1` falha já em $4$ pares:** em nosso formato de sequência, o token de chave $k_i$ chega no passo $t - 1$ e seu token de valor $v_i$ chega no passo $t$. Sem mistura de campo receptivo local (`conv_width=1`), as projeções lineares $(\mathbf{k}_t, \mathbf{v}_t)$ do passo $t$ veem apenas o token de valor $v_i$ e não conseguem associá-lo ao token de chave precedente $k_i$ dentro de uma única camada.

<!--en:fd076d67-->
- **A convolução causal de largura 4 conecta tokens adjacentes:** misturar $4$ passos consecutivos em $(\mathbf{Q}, \mathbf{K}, \mathbf{V})$ permite ao passo $t$ extrair $\mathbf{k}_t$ da posição $t-1$ e $\mathbf{v}_t$ da posição $t$ em uma única escrita por produto externo.

<!--en:cf8d94f5-->
::: {.slide title="Bytes do WikiText-103: GGGG, Híbrido GGGA e Atenção"}

<!--en:a94e4287-->
[Benchmark de Modelagem de Linguagem]{.kicker}

<!--en:29631af3-->
Comparando `Gated DeltaNet` (`GGGG`) de 4 blocos e largura 256, um `hybrid` 3 para 1 (`GGGA`, atenção no bloco 4), `attention` causal pura (`AAAA`) e atenção precedida pela mesma convolução causal de largura 4 (`CCCC`) em janelas de 128 bytes do WikiText-103, treinados por $8{,}000$ passos:

<!--en:9802655d-->
::: {.slide title="Perda por Posição em Janelas de 1024 Bytes"}

<!--en:57295c4b-->
[Contexto Mais Longo Separa as Memórias]{.kicker}

<!--en:d236f68a-->
- **Configuração:** lotes de $8 \times 1{,}024$ bytes por janela durante $8{,}000$ passos (mesmos bytes/passo), com média de duas execuções por faixa de posição $[a, 2a)$.

<!--en:5929cb61-->
- **Estados fixos estabilizam:** a `GRU` lidera até o byte $127$, enquanto tanto a `GRU` quanto `GGGG` ganham apenas $\approx 0.03$ após o byte $128$.

<!--en:c923c49f-->
- **O híbrido continua caindo:** acompanha `GGGG` no início e depois o supera em $\approx 0.05$ e a `GRU` em $\approx 0.02$ nos bytes $512$–$1{,}023$.

<!--en:ad38d092-->
- **Atenção:** atinge $1.03$–$1.04$ na faixa final assim que uma cabeça de indução se forma (cerca de 1 em 5 execuções estagna perto de $1.10$, elevando a média).

<!--en:f1f12e79-->
::: {.slide title="Armadilha: A Perda em Janelas Curtas Mascara Déficits de Recuperação"}

<!--en:18254037-->
[Lição de Benchmarking]{.kicker}

<!--en:7f1ade24-->
- **Perda em janelas curtas (`T = 128`, $8{,}000$ passos):** `GGGG` ($\approx 1.16$ nats/byte), `GGGA` e atenção com a convolução (ambos $\approx 1.15$) terminam juntos; `AAAA` puro fica atrás em $1.18$ apenas por falta de mistura local. A perda mal se altera após o byte 16 e nada diz sobre recuperação.

<!--en:f8393b56-->
- **Recuperação de longo alcance (`m = 64` pares, 2 blocos):** `GG` ($d_k = 4$) satura em $\approx 50\%$, enquanto o híbrido `GA` alcança **$100\%$ de recuperação**. Em janelas de $1{,}024$ bytes, o `GGGA` 3:1 (**$1.07$–$1.08$ nats/byte**) supera `GGGG` ($1.11$–$1.12$) com $25\%$ do cache KV.

<!--en:0b21d20b-->
::: {.slide title="Escalonamento de Memória na Inferência: Cache GQA vs. Estado Fixo"}

<!--en:b3ae404e-->
[Consumo em Serviço e Geração]{.kicker}

<!--en:a571b209-->
Durante a decodificação autorregressiva em escala (`float16` / `bfloat16` de $16$ bits), a memória por sequência determina o tamanho máximo do lote e a latência limitada por largura de banda de memória:

<!--en:7970f877-->
| Tipo de camada (largura $d = 4{,}096$, floats de $16$ bits) | Fórmula de memória por camada | Em $T = 512$ | Em $T = 128\text{K}$ | Em $T = 256\text{K}$ |

<!--en:325f8875-->
| **Atenção de consultas agrupadas ($8$ cabeças KV $\times 128$)** | $2 \times 8 \times 128 \times 2\text{ B} \times T = 4\text{ KB} \times T$ | $2\text{ MB}$ | **$512\text{ MB}$** | **$1{,}024\text{ MB}$** |

<!--en:8a85ab9d-->
| **Mamba-2 / Gated DeltaNet (estado $8{,}192 \times 128$)** | $8{,}192 \times 128 \times 2\text{ B} = \mathbf{2\text{ MB}}$ | $2\text{ MB}$ | **$2\text{ MB}$** | **$2\text{ MB}$** |

<!--en:3011f202-->
- **Cruzamento em 512 tokens:** em $T = 128\text{K}$ tokens, o cache KV de uma única camada GQA é **$256\times$ maior** do que um estado matricial recorrente ($512\text{ MB}$ vs. $2\text{ MB}$).

<!--en:78405c97-->
::: {.slide title="Economia de Cache KV em Arquiteturas Híbridas de Ponta"}

<!--en:63291912-->
[Escalonamento de Memória em 32 Camadas]{.kicker}

<!--en:98786d71-->
- **Transformer de 32 camadas em $256\text{K}$ tokens:** $32 \times 1\text{ GB} = \mathbf{32\text{ GB}}$ de cache KV *por sequência*.

<!--en:ef94f472-->
- **Híbrido 1 em 8 (Jamba, $4$ camadas de atenção + $28$ Mamba):** $4 \times 1\text{ GB} + 28 \times 2\text{ MB} \approx \mathbf{4.06\text{ GB}}$ (**redução de $8\times$**).

<!--en:66a9717b-->
- **Híbrido 1 em 4 (Qwen3-Next e Kimi Linear, 3:1 Gated DeltaNet + atenção):** reduz o cache KV em **$4\times$** mantendo recuperação completa em contexto.

<!--en:2f3fd5d4-->
::: {.slide title="Comparação Geral dos Misturadores de Sequência do Capítulo §{num:chap_modern_rnn} (1/2)"}

<!--en:9f67ec88-->
[Síntese Arquitetural]{.kicker}

<!--en:3a4b938d-->
| Misturador de sequência | Estado de geração / camada | Método de treinamento paralelo | Resultado principal em benchmark sintético | WikiText-103 ($d=256$) |

<!--en:9e15ea00-->
| **LSTM / GRU (§{sec_lstm})** | $2d$ / $d$ | Sequencial ($T$ passos) | $1.00$ em recuperação com $T=200$ e viés $+5$ na porta de retenção | **$1.29$–$1.30$** ($4.3\text{M}$ / $3.8\text{M}$) |

<!--en:234f6699-->
| **minGRU (§{sec_linear-recurrence})** | $d$ | Varredura associativa | $1.00$ em recuperação com $T=1000$ e escalas de tempo do S4D | $1.34$–$1.35$ ($2.8\text{M}$) |

<!--en:8d6f322e-->
| **S4D (§{sec_ssm})** | $dN$ | Convolução FFT ou varredura | $1.00$ em atraso fixo com $T=1000$; $\le 0.20$ em cópia seletiva | — |

<!--en:b8959ea8-->
| **Mamba (§{sec_mamba})** | $HN$ ($H=2d$) | Varredura + varredura adjunta | **$0.98+$** em cópia seletiva de $1{,}024$ passos | **$1.30$** ($4.0\text{M}$) |

<!--en:7b2a412f-->
::: {.slide title="Comparação Geral dos Misturadores de Sequência do Capítulo §{num:chap_modern_rnn} (2/2)"}

<!--en:9f67ec88-2-->
[Síntese Arquitetural]{.kicker}

<!--en:3a4b938d-2-->
| Misturador de sequência | Estado de geração / camada | Método de treinamento paralelo | Resultado principal em benchmark sintético | WikiText-103 ($d=256$) |

<!--en:70bdef49-->
| **Atenção linear com portas (§{sec_matrix-state})** | $d^2 / h$ | GEMM em blocos + varredura | Recuperação escala $\propto d^2/h$; superpõe chaves reassociadas | — |

<!--en:c68b89c5-->
| **Gated DeltaNet (§{sec_deltanet})** | $d^2 / h$ | Sistema em blocos + varredura | **$0.96+$** em chaves reassociadas de intervalo curto; satura em $n \gg d_k$ | $1.16$ em $8{,}000$ passos ($3.6\text{M}$) |

<!--en:b23b6c83-->
| **Atenção causal** | $2dT$ | Flash / GEMMs fundidas | **$1.00$** em todas as cargas de pares; custo $O(T^2)$ e cache $O(T)$ | $1.38$–$1.39$; em $8{,}000$ passos $1.18$, $1.15$ com conv ($3.3\text{M}$) |

<!--en:bb3f09ac-->
| **Híbrido (`GA` / `GGGA`, §{sec_hybrids})** | Estados fixos + $2dT$ esparso | Em blocos + atenção | **$1.00$** em todas as cargas de pares com cache $4\times$–$8\times$ menor | $1.15$ em $8{,}000$ passos ($3.5\text{M}$) |

<!--en:3d44b09b-->
::: {.slide title="Quando Escolher Cada Arquitetura de Sequência"}

<!--en:da2e254b-->
[Diretrizes de Projeto]{.kicker}

<!--en:91c3daab-->
- **Fluxo contínuo ilimitado e borda (`Mamba` / `S4D` / `GRU`):** ideais para fluxos de áudio, robótica e sensores que exigem memória e latência por passo estritamente constantes em $O(1)$.

<!--en:827315dd-->
- **Modelos fundacionais de contexto longo (híbrido 3:1 ou 7:1):** intercalar `GatedDeltaNet` / `Mamba-2` em blocos com camadas GQA esparsas proporciona pré-preenchimento rápido, caches KV $4\times$–$8\times$ menores e $100\%$ de recuperação exata.

<!--en:448e0ba9-->
::: {.slide title="Teste de Conceitos: Limite de Welch e Memória Híbrida"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:8bf0cb0e-->
Resolva estes três cálculos integradores:

<!--en:57e6de21-->
1. Segundo o limite de Welch, qual é o menor produto interno quadrático médio possível entre $m = 33$ chaves unitárias em uma cabeça de dimensão $d_k = 8$ em comparação com chaves unitárias aleatórias?

<!--en:b94f69bc-->
2. Uma GPU de $80\text{ GB}$ armazena $16\text{ GB}$ de pesos do modelo, deixando $64\text{ GB}$ para caches de inferência. Em $T = 128\text{K}$ tokens ($512\text{ MB}$ por camada GQA, $2\text{ MB}$ por camada recorrente), quantas sequências simultâneas de $128\text{K}$ tokens um Transformer de 32 camadas consegue atender em comparação com um híbrido de 32 camadas com $4$ camadas de atenção?

<!--en:001c263c-->
3. Por que uma memória matricial de 1 camada com `conv_width=1` falha quando chaves e valores chegam em tokens consecutivos $(t-1, t)$?

<!--en:557b98b6-->
**Respostas:**

<!--en:02cabb8f-->
1. Piso de Welch: $\frac{33 - 8}{8 \times (33 - 1)} = \frac{25}{256} \approx \mathbf{0.0977}$ (em comparação com $1/8 = \mathbf{0.1250}$ para chaves unitárias aleatórias).

<!--en:28816659-->
2. **Transformer de 32 camadas:** $32 \times 0.5\text{ GB} = 16\text{ GB/seq} \implies 64 / 16 = \mathbf{4\text{ sequences}}$. **Híbrido de 32 camadas ($4$ de atenção + $28$ recorrentes):** $4 \times 512\text{ MB} + 28 \times 2\text{ MB} \approx 2.10\text{ GB/seq} \implies \lfloor 64 / 2.10 \rfloor = \mathbf{30\text{ sequences}}$ (concorrência de atendimento $7.5\times$ maior).

<!--en:519d77a9-->
3. Com `conv_width=1`, $\mathbf{k}_t$ e $\mathbf{v}_t$ no passo $t$ são funções apenas de $x_t$ (o token de valor), de modo que $\mathbf{v}_t \mathbf{k}_t^\top$ nunca vê o token de chave $x_{t-1}$; uma convolução causal de largura 4 mistura $(x_{t-1}, x_t)$ no mesmo passo.

<!--en:dee6e157-->
::: {.slide title="Resumo: Arquiteturas Híbridas e Limites de Estado Fixo"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:4b65ddb8-->
| Princípio / componente | Resultado matemático / arquitetural | Implicação prática |

<!--en:dd6ef74c-->
| **Limite de contagem de bits** | $M b \ge k \log_2 V \implies k_{\max} = O(M)$ | A capacidade de recuperação de um estado fixo independe do comprimento do contexto $T$ |

<!--en:02bb44ae-->
| **Limite de sobreposição de Welch** | $\operatorname{mean}_{i \neq j}(\mathbf{k}_i^\top \mathbf{k}_j)^2 \ge \frac{m - d_k}{d_k(m - 1)}$ para $m > d_k$ | A leitura matricial linear se degrada assim que as chaves armazenadas superam a largura da cabeça $d_k$ |

<!--en:dbca6bfa-->
| **Escalonamento da largura do estado** | $h$ cabeças de $d_h \times d_h$ comportam $d \cdot d_h$ elementos | Quadruplicar a dimensão da cabeça $d_h$ com largura fixa $d$ quadruplica a capacidade de recuperação de pares |

<!--en:1f9b5645-->
| **Convolução causal curta** | `Conv1d` causal separável em profundidade de largura 4 antes de QKV | Essencial para associar tokens adjacentes de chave e valor em uma única escrita matricial |

<!--en:ec37e5bd-->
| **Híbrido recorrente–atenção** | `GatedDeltaNet` / `Mamba-2` + GQA na razão 3:1 ou 7:1 | Restaura $100\%$ de recuperação associativa enquanto reduz caches KV de $128\text{K}$–$256\text{K}$ em $4\times$–$8\times$ |
