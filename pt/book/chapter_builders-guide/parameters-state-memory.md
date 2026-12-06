<!--en:24d92728-->
# Parâmetros, Estado e Memória

<!--en:7cb5c687-->
Na seção anterior, organizamos modelos como árvores de módulos para que os frameworks possam encontrar cada parâmetro automaticamente. Até agora, pudemos deixar o framework gerenciar esses tensores nos bastidores sem perguntar o que mais um modelo armazena ou quanta memória o treinamento exige. Em pequena escala, esses detalhes raramente causam problemas. Em grande escala, eles dominam todas as decisões de engenharia. Considere um modelo de 8 bilhões de parâmetros, como o modelo Llama 3 da :numref:`sec_model_construction`. Armazenar seus pesos em ponto flutuante de 32 bits ocupa 32 GB, mas *treiná-lo* exige quatro vezes mais (128 GB) antes mesmo de processar um único exemplo: cada parâmetro precisa de um gradiente correspondente, e o otimizador Adam (veja a :numref:`sec_adam`) mantém dois tensores adicionais do mesmo tamanho para as médias móveis dos gradientes e dos quadrados dos gradientes. Isso já excede a memória de uma GPU de 80 GB.

<!--en:dbc26eb2-->
Calcular esses orçamentos com exatidão exige conhecer todos os tensores que um modelo possui e o papel que cada um desempenha. Os fluxos de trabalho cotidianos dependem exatamente desse mesmo inventário: checkpoints devem capturar todo tensor persistente do qual a passagem direta depende, transferências para GPU devem movê-los todos juntos e o ajuste fino deve especificar de forma limpa quais tensores o otimizador pode atualizar.

<!--en:34b9b7d8-->
Os frameworks unificam todas essas operações por meio do *registro* (veja a :numref:`sec_model_construction`): cada camada registra seus tensores na árvore de módulos sob nomes estruturados, permitindo que otimizadores, rotinas de salvamento de checkpoints e transferências de dispositivo percorram essa única árvore. Esta seção examina essa árvore de estado em três partes. Primeiro, distinguimos *parâmetros* treináveis de *buffers* não treináveis. Segundo, contabilizamos a memória de treinamento em bytes por parâmetro e mostramos como contar parâmetros sem alocar seu armazenamento. Terceiro, abordamos dois padrões recorrentes de parâmetros, compartilhamento de pesos (weight tying) e congelamento de parâmetros, usados em modelagem de linguagem e aprendizado por transferência.

<!--en:330a3214-->
## A Árvore de Estado

<!--en:311b5f0f-->
### Acesso por Caminho

<!--en:02979e9b-->
Nosso exemplo recorrente é um MLP residual compacto: uma camada de entrada que projeta 20 atributos em 64 unidades ocultas, dois blocos residuais de largura 64 e uma camada de saída de 10 unidades. Redefinimos `ResidualBlock` da :numref:`sec_model_construction` aqui para que o notebook seja autocontido: cada bloco soma a saída de um *corpo* de duas camadas diretamente à sua entrada.

<!--en:3564ac78-->
Os parâmetros ficam nas folhas da árvore de módulos. O caminho separado por pontos até qualquer folha (veja a :numref:`fig_blocks`) espelha como a indexamos em Python, o que é prático para inspecionar uma única camada durante a depuração. Otimizadores e gravadores de checkpoints, porém, precisam de *todas* as folhas de uma só vez, de modo que cada framework fornece um percurso completo da árvore que retorna todos os parâmetros junto com seus caminhos.

<!--en:bf2c2cc9-->
No Gluon, trata-se de `collect_params()`, um dicionário indexado por caminho. Cada valor é uma instância de `Parameter`, um objeto que agrupa o array, `.data()`, com seu gradiente, `.grad()`, que armazena zeros até que a retropropagação escreva nele.

<!--en:97108842-->
No PyTorch, trata-se de `named_parameters()`. Cada parâmetro é uma instância de `nn.Parameter`, um tensor que se registra no sistema de módulos como treinável, e seu gradiente `.grad` permanece `None` até que a retropropagação o preencha.

<!--en:e34e1123-->
No Keras, trata-se de `net.weights`, uma lista de variáveis em que cada uma carrega seu caminho. As variáveis não armazenam seus gradientes: um `tf.GradientTape` os retorna como uma segunda lista, paralela às variáveis.

<!--en:9bc10387-->
No NNX, trata-se de `nnx.state(net, nnx.Param)`, cuja visão achatada fornece cada array com seu caminho. Os parâmetros não armazenam seus gradientes: `nnx.grad` os retorna como uma segunda árvore de estado com os mesmos caminhos.

<!--en:86982b1a-->
Este MLP residual contém 12 tensores de parâmetros no total. Abaixo, inspecionamos a contagem total junto com os quatro tensores pertencentes ao primeiro bloco residual:

<!--en:43c38c68-->
Um nome como `1.body.0.weight` percorre o caminho desde o filho `1` de `net` (o primeiro bloco residual), passando por `body` e sua primeira camada `0`, até `weight` (`net[1].body[0].weight`). No Gluon, `grad_req == 'write'` marca parâmetros treináveis; no PyTorch, as chaves de `state_dict()` coincidem com `named_parameters()` sempre que o modelo não possui buffers:

<!--en:cfd24575-->
Um caminho como `sequential_2/residual_block/sequential/dense_1/kernel` percorre os nomes das camadas até `kernel` (`net.layers[1].body.layers[0].kernel`). Como os nomes padrão das camadas incluem um contador de criação, passe argumentos explícitos `name=` quando os caminhos precisarem coincidir entre scripts. Sem buffers presentes, `net.weights` é igual a `net.trainable_weights`:

<!--en:5b687299-->
Uma tupla de caminho como `('layers', 1, 'body', 'layers', 0, 'kernel')` espelha `net.layers[1].body.layers[0].kernel`. Com apenas parâmetros treináveis presentes, `nnx.state(net)` coincide com `nnx.state(net, nnx.Param)`:

<!--en:1e3501e8-->
Todo utilitário do framework percorre essa mesma árvore de estado sob esses caminhos. A igualdade acima vale apenas porque todos os tensores no nosso MLP residual são treináveis, o que não ocorre em todas as camadas.

<!--en:3cef9221-->
### Parâmetros e Buffers

<!--en:d6a5287e-->
Suponha que um modelo padronize suas entradas usando uma média e um desvio padrão por atributo calculados uma única vez a partir do conjunto de treinamento. Essas estatísticas devem ser salvas nos checkpoints (sem elas, as previsões na inferência estariam erradas) e movidas para a GPU junto com os pesos, mas o otimizador *jamais* deve atualizá-las por descida de gradiente, pois são estatísticas dos dados e não pesos aprendidos. Armazená-las como atributos comuns do Python falha, já que os percursos de módulos ignoram atributos comuns (veja a :numref:`sec_model_construction`). A normalização em lote (na :numref:`sec_batch_norm`, :cite:`Ioffe.Szegedy.2015`) apoia-se exatamente nessa mesma categoria de estado: médias e variâncias móveis atualizadas durante as passagens diretas de treinamento e aplicadas durante a inferência.

<!--en:506c29b7-->
Esses tensores persistentes e não treináveis são comumente chamados de *buffers*, e todo framework nos permite registrá-los para que checkpoints e transferências de dispositivo os incluam enquanto otimizadores os ignoram. Isso leva a uma regra tripla simples para cada tensor dentro de uma camada: registre-o como *parâmetro* se o otimizador deve atualizá-lo, registre-o como *buffer* se checkpoints e transferências de dispositivo precisam dele sem gradientes e mantenha-o como uma variável local comum se ele existir apenas durante uma passagem direta/reversa (como ativações intermediárias armazenadas em cache pela retropropagação na :numref:`sec_backprop`). Constantes arquiteturais, como larguras de camadas, permanecem atributos comuns do Python. A :numref:`tab_bg_tensor_kinds` reúne essas regras para referência futura.

<!--en:b2e86ac2-->
:Os quatro tipos de valor em uma camada e o que o otimizador, um checkpoint e uma transferência de dispositivo fazem com cada um.

<!--en:60ea31b7-->
| Tipo | Exemplo | Atualizado pelo otimizador | Salvo em checkpoints | Movido com o modelo |

<!--en:4fbfdd09-->
| parâmetro | pesos, vieses | sim | sim | sim |

<!--en:0459e847-->
| buffer | estatísticas de entrada, médias móveis de BatchNorm | não | sim | sim |

<!--en:47a5e7b8-->
| atributo comum | larguras de camadas | não | não | não |

<!--en:cc581807-->
| variável local | ativações intermediárias | não | não | não |

<!--en:c8a72812-->
Para ilustrar, construímos um módulo `Standardizer` que normaliza suas entradas com uma média e um desvio padrão por atributo pré-calculados antes de aplicar uma camada linear.

<!--en:406e90ea-->
`gluon.Constant` registra um objeto `Parameter` com `grad_req='null'`.

<!--en:e22e9762-->
`self.register_buffer(name, tensor)` registra um buffer não treinável.

<!--en:0341451a-->
`self.add_weight(..., trainable=False)` registra uma variável não treinável.

<!--en:e716533b-->
Criar uma subclasse de `nnx.Variable` (aqui `class Buffer(nnx.Variable)`) distingue buffers de `nnx.Param`.

<!--en:a1f62349-->
Inspecionar o estado treinável contra o não treinável confirma que os checkpoints enxergam todos os quatro tensores, enquanto os otimizadores enxergam apenas o peso e o viés da camada linear:

<!--en:6a84e3c8-->
O registro governa mais do que o salvamento de checkpoints e a otimização: operações no modelo inteiro, como conversão de dtype (na :numref:`sec_numerics`) e transferências para GPU (na :numref:`sec_use_gpu`), percorrem exatamente a mesma árvore de estado, movendo parâmetros e buffers igualmente enquanto deixam atributos comuns não registrados para trás.

<!--en:bb77a0cb-->
## Memória de Treinamento

<!--en:bfae2228-->
### Bytes por Parâmetro

<!--en:d092542b-->
Quanta memória é necessária para treinar nosso MLP residual? Concentrando-nos apenas no estado do modelo e do otimizador, a memória escala com três componentes por parâmetro: o próprio parâmetro, seu gradiente e qualquer estado por parâmetro do otimizador. O SGD em minilote simples não mantém estado; por isso, em ponto flutuante de 32 bits (fp32, 4 bytes por número), ele consome 8 bytes por parâmetro. O Adam adiciona dois tensores em fp32 por parâmetro: médias móveis exponenciais do gradiente e do quadrado do gradiente. Como quase todos os treinamentos em grande escala usam o Adam ou uma variante próxima, esse valor de 16 bytes é a referência prática:

<!--en:86093fbf-->
| Estado de treinamento | Precisão | Bytes por parâmetro |

<!--en:39040850-->
| Pesos | fp32 | 4 |

<!--en:70fae526-->
| Gradientes | fp32 | 4 |

<!--en:409651a0-->
| Média dos gradientes no Adam | fp32 | 4 |

<!--en:f1717012-->
| Média de seus quadrados no Adam | fp32 | 4 |

<!--en:21a418b7-->
| Total |  | 16 |

<!--en:aaf2653c-->
Esses 16 bytes por parâmetro representam um limite inferior estrito. Eles excluem *ativações* intermediárias salvas durante a passagem direta para a retropropagação (que crescem com o tamanho do lote e o comprimento da sequência), áreas temporárias de trabalho dos kernels e fragmentação do alocador — fatores que medimos diretamente em uma GPU na :numref:`sec_use_gpu`. Para nosso MLP residual, essa referência resulta em:

<!--en:e83de5d8-->
Podemos conferir essa contagem à mão: a camada de entrada contribui com $20 \times 64 + 64 = 1344$ parâmetros, cada bloco residual contribui com $2 \times (64 \times 64 + 64) = 8320$ e a camada de saída adiciona $64 \times 10 + 10 = 650$, totalizando 18 634 parâmetros. O estado do otimizador no Adam não é apenas uma linha teórica em uma tabela: é memória real alocada tensor por tensor, adicionando duas cópias completas do modelo:

<!--en:496fc5b7-->
O `Trainer` do Gluon detém esse estado e não oferece percurso público sobre ele: na primeira atualização de cada parâmetro, seu atualizador cria dois arrays nulos com a mesma forma do peso. Ele oferece, contudo, `save_states`, que serializa esse estado; assim, descontando um pequeno cabeçalho de empacotamento, o arquivo armazena as duas médias móveis do Adam: 8 bytes por parâmetro, mais duas cópias do modelo.

<!--en:e77e1c59-->
`Adam` aloca os dois momentos de cada parâmetro em sua primeira chamada a `step()`.

<!--en:94e00082-->
`Adam` do Keras aloca os dois momentos de cada peso em sua primeira chamada a `apply_gradients`.

<!--en:9772a5b2-->
`nnx.Optimizer` aloca ambos os momentos já na sua construção, antes de qualquer atualização.

<!--en:9d83423d-->
Para nosso minúsculo MLP, essa referência é um valor desprezível de 0.28 MiB, razão pela qual a memória mal nos preocupou nos capítulos anteriores. Escale exatamente essa mesma aritmética para um modelo de 8 bilhões de parâmetros, porém, e você atinge imediatamente 128 GB independentemente do tamanho do lote. Você poderia esperar que o treinamento em *precisão mista* de 16 bits (veja a :numref:`sec_numerics`) cortasse esse piso estático pela metade. Surpreendentemente, isso não acontece: a precisão mista mantém cópias mestras em fp32 dos pesos e momentos do Adam em fp32 para que pequenas atualizações não desapareçam por arredondamento :cite:`Micikevicius.Narang.Alben.ea.2018`, e os valores em 16 bits usados pela passagem direta são convertidos a partir deles.

<!--en:fcc3daab-->
### Contando sem Alocar

<!--en:1d1d7bd4-->
Toda contagem de parâmetros acima inspecionou tensores que já haviam sido alocados. Para um modelo de 8B, isso inverte a ordem lógica: verificar se 32 GB de pesos cabem na RAM não deveria exigir alocar 32 GB primeiro. Felizmente, contar parâmetros requer apenas formas e dtypes, ambos determinados puramente pelos argumentos do construtor. Considere a projeção de saída do Llama 3 8B, que mapeia um estado oculto de dimensão 4096 em logits sobre 128 256 *tokens* do vocabulário. Sua matriz de pesos possui $4096 \times 128{,}256 = 525{,}336{,}576$ elementos (2.1 GB em fp32). Abaixo, instanciamos e contamos essa camada sem alocar seu armazenamento.

<!--en:d8fe077c-->
Uma camada `Dense` construída com `in_units` registra imediatamente as formas de seus parâmetros, mas não aloca memória até que `initialize()` seja executado:

<!--en:0a21df63-->
Construir um módulo dentro de `with torch.device('meta'):` cria tensores *meta* que carregam formas e dtypes sem alocar armazenamento:

<!--en:32b688e3-->
Uma camada `Dense` ainda não construída não aloca variáveis; a forma de seu kernel `(inputs, units)` decorre diretamente da largura de entrada e de `head.units`:

<!--en:c7b5488b-->
`nnx.eval_shape` rastreia o construtor de forma abstrata, retornando folhas `jax.ShapeDtypeStruct` com formas e dtypes, mas zero arrays alocados:

<!--en:fe93aee7-->
Para materializar um modelo em dispositivo meta sem desperdiçar tempo com inicialização aleatória antes de carregar um checkpoint, chame `to_empty(device=...)` e depois `load_state_dict`:

<!--en:ee1b0f35-->
Executar essa mesma inspeção abstrata em todas as camadas de um modelo de 8B fornece sua contagem exata de 8 bilhões de parâmetros, junto com o piso de treinamento de 128 GB, sem alocar um único byte de memória de tensores.

<!--en:a842436e-->
## Parâmetros Compartilhados e Congelados

<!--en:e7b27be3-->
### Parâmetros Compartilhados

<!--en:e080ed5f-->
Um único tensor de parâmetros pode desempenhar múltiplos papéis dentro de uma rede. O exemplo clássico vem da modelagem de linguagem (veja a :numref:`sec_language-model`), em que um modelo lê tokens de um vocabulário $V$ e prevê o próximo token. Seu *embedding* de entrada é uma tabela de consulta $|V| \times d$ cuja linha $v^\textrm{th}$ é a representação de dimensão $d$ do token $v$, enquanto sua cabeça de saída projeta um estado oculto de dimensão $d$ de volta em $|V|$ logits de tokens: outra tabela $|V| \times d$ exatamente com a mesma geometria e o mesmo significado semântico. *Vincular* (tying) ambas as camadas a uma única matriz de pesos compartilhada elimina $|V| \times d$ parâmetros e frequentemente melhora a generalização :cite:`Press.Wolf.2017,Inan.Khosravi.Socher.2017`: tokens que se comportam de modo intercambiável como entradas merecem naturalmente pontuações semelhantes como saídas, e o compartilhamento de pesos impõe uma única geometria unificada de tokens. A economia de memória pode ser expressiva: no GPT-2 small :cite:`Radford.Wu.Child.ea.2019`, a tabela compartilhada $50257 \times 768$ responde por cerca de 38.6 milhões dos 124 milhões de parâmetros do modelo, quase um terço da rede inteira.

<!--en:28cd6960-->
![Uma matriz de pesos W, dois pontos de chamada: o embedding consulta uma linha pelo identificador do token, e a cabeça de saída multiplica pela sua transposta para produzir logits. O compartilhamento significa que ambos apontam para o mesmo tensor, de modo que os gradientes de ambos os usos se somam em um só lugar.](../img/bg-weight-tying.svg)

<!--en:cb8eb939-->
A :numref:`fig_bg_weight-tying` ilustra os dois pontos de chamada. Verificamos esse mecanismo em um modelo de linguagem em miniatura, `ToyLM`, com vocabulário de 100 tokens e largura oculta $d = 16$.

<!--en:0e2a3b98-->
Como o Gluon armazena pesos de `Dense` na forma `(outputs, inputs)`, `head` e `emb` compartilham exatamente a forma $(|V|, d)$, e `share_parameters` faz ambos apontarem para um mesmo objeto `Parameter`:

<!--en:75eb7faf-->
Atribuir `self.head.weight = self.emb.weight` faz ambas as camadas apontarem para o mesmo tensor `nn.Parameter`:

<!--en:40bf8159-->
Uma camada leve `TiedHead` multiplica os estados ocultos por `tf.transpose(self.emb.embeddings)` sem criar uma segunda variável:

<!--en:b702d691-->
`nnx.Embed.attend(h)` projeta os estados ocultos usando diretamente a transposta da tabela de embeddings de `self.emb`:

<!--en:52edd459-->
A matriz compartilhada é contada uma ou duas vezes? Comparamos o modelo com pesos compartilhados à sua contrapartida sem compartilhamento.

<!--en:48908716-->
`collect_params()` lista ambos os nomes apontando para o mesmo objeto `Parameter`; assim, remover duplicatas por `id(p)` (como `Trainer` faz internamente) conta a tabela uma única vez:

<!--en:fdb45b9a-->
O modelo com pesos compartilhados contém $1600 + 272 = 1872$ parâmetros (uma tabela de embeddings mais a camada do corpo), ao passo que a versão sem compartilhamento adiciona uma segunda tabela $100 \times 16$, somando 3472 parâmetros ao todo.

<!--en:e6c3ce55-->
Tanto `collect_params()` quanto `state_dict()` mantêm ambas as chaves (`emb.weight` e `head.weight`) apontando para o armazenamento compartilhado (`named_parameters()` do PyTorch, impresso abaixo, lista o tensor compartilhado apenas uma vez):

<!--en:be63bf18-->
O que acontece durante a retropropagação quando um tensor é usado duas vezes? Pela regra da cadeia para múltiplas variáveis, cada ponto de chamada contribui com seu próprio termo de gradiente, e ambas as contribuições se somam no gradiente do tensor compartilhado. Escrevendo $\mathbf{W}_\textrm{emb}$ e $\mathbf{W}_\textrm{head}$ para as duas tabelas do modelo sem compartilhamento inicializadas com os mesmos valores da matriz compartilhada $\mathbf{W}$, os dois modelos calculam exatamente a mesma função e satisfazem

<!--en:e69cbd33-->
Verificamos essa identidade numericamente copiando os pesos compartilhados para o modelo sem compartilhamento e comparando os gradientes sobre o mesmo lote:

<!--en:47020512-->
### Parâmetros Congelados

<!--en:98d5332c-->
Ao fazer o ajuste fino de uma rede pré-treinada em uma nova tarefa (veja a :numref:`sec_fine_tuning`), uma estratégia comum é manter fixa a espinha dorsal pré-treinada e treinar apenas uma nova cabeça de saída, reduzindo drasticamente tanto a necessidade de dados quanto a memória do otimizador. Bloquear parâmetros contra atualizações de gradiente chama-se *congelamento* (freezing). Abaixo, congelamos todas as camadas exceto a cabeça de saída de um novo MLP residual, deixando apenas 650 de seus 18 634 parâmetros treináveis.

<!--en:e6889522-->
`finetune[:-1].setattr('grad_req', 'null')` desativa o cálculo de gradientes em toda a subárvore da espinha dorsal:

<!--en:9c44c289-->
Definir `p.requires_grad = False` nos parâmetros da espinha dorsal os exclui da acumulação de gradientes:

<!--en:75c4e510-->
Definir `layer.trainable = False` move as variáveis da camada de `trainable_weights` para `non_trainable_weights`:

<!--en:6c733ce8-->
No NNX, um filtro `trainable` seleciona a cabeça de saída (`layers[3]`) e é passado tanto para `nnx.grad` quanto para `nnx.Optimizer(..., wrt=trainable)`:

<!--en:bcc5d4e7-->
Dar um passo com o Adam deve agora atualizar apenas a cabeça de saída, deixando intocadas todas as camadas anteriores. Verificamos todos os parâmetros antes e depois do passo.

<!--en:155034f3-->
Apenas o peso e o viés da cabeça de saída mudaram, e o otimizador alocou momentos do Adam somente para esses 650 parâmetros treináveis. O congelamento traz duas armadilhas sutis, nenhuma das quais gera erro. Primeiro, congelar um parâmetro *não* libera o estado do otimizador que já tenha sido alocado. Se um otimizador Adam tiver sido construído sobre todos os parâmetros e já tiver executado um passo, ele continuará mantendo 8 bytes por parâmetro de momentos móveis mesmo para camadas congeladas posteriormente: algo inofensivo para 18 634 parâmetros, mas custoso na escala de 8 bilhões de parâmetros (como explorado nos exercícios).

<!--en:91a3b37f-->
A segunda armadilha é ainda mais fácil de deixar passar: o congelamento bloqueia gradientes, mas parte do estado das camadas muda *sem* gradientes. Em particular, a normalização em lote (na :numref:`sec_batch_norm`) atualiza sua média e sua variância móveis durante a *passagem direta* sempre que a camada opera em modo de treinamento, contornando completamente o otimizador. Portanto, se congelar os pesos treináveis de uma camada BatchNorm também trava suas estatísticas móveis depende do framework. Abaixo, passamos um lote deslocado por uma camada BatchNorm congelada em modo de treinamento, sem nenhum passo do otimizador, e verificamos se sua média móvel deriva.

<!--en:a5d3cf4b-->
A média móvel mudou. Congelar os gradientes dos parâmetros (`grad_req='null'`) é independente de alternar a camada para o modo de avaliação (`use_global_stats=True`). Travar uma camada BatchNorm durante o ajuste fino exige configurar ambos.

<!--en:3635bd34-->
A média móvel mudou. Congelar os gradientes dos parâmetros (`requires_grad=False`) é independente de alternar a camada para o modo de avaliação (`bn.eval()`). Travar uma camada BatchNorm durante o ajuste fino exige configurar ambos.

<!--en:e9f18f51-->
A média móvel mudou. Congelar os gradientes dos parâmetros (um filtro `nnx.Param`) é independente de alternar a camada para o modo de avaliação (`use_running_average=True`). Travar uma camada BatchNorm durante o ajuste fino exige configurar ambos.

<!--en:b8eb9763-->
O Keras trata `BatchNormalization` como um caso especial em que `bn.trainable = False` também força o modo de inferência sobre suas estatísticas móveis, embora para outras camadas com estado (como o dropout) `trainable` e `training=False` permaneçam chaves independentes.

<!--en:45cd7ff3-->
Todos os parâmetros que inspecionamos nesta seção (compartilhados, congelados ou acumulados em médias) partiram de valores iniciais fornecidos pelo framework. Na próxima seção, examinamos como esses valores iniciais são escolhidos e como controlar a inicialização em toda a árvore de módulos.

<!--en:30ac03ff-->
## Resumo

<!--en:3f7df26c-->
O estado persistente de um modelo forma uma árvore de tensores nomeados, e o registro determina quais operações do framework enxergam cada tensor: otimizadores atualizam *parâmetros*, enquanto checkpoints e transferências de dispositivo também incluem *buffers* (tensores persistentes sem gradientes, como estatísticas móveis), e atributos não registrados são ignorados silenciosamente. Treinar em fp32 com o Adam exige uma referência de 16 bytes por parâmetro antes de contabilizar ativações (pesos, gradientes e dois momentos do Adam, ou 128 GB para um modelo de 8B), e a inspeção abstrata de formas nos permite calcular esses orçamentos sem alocar memória. O compartilhamento de pesos faz um único tensor desempenhar múltiplos papéis, de modo que ele é contado uma só vez e recebe a soma dos gradientes de todos os pontos de chamada; o congelamento interrompe atualizações de gradiente, mas não libera o estado já existente do otimizador e não necessariamente impede atualizações da passagem direta nas estatísticas móveis de BatchNorm.

<!--en:2294243a-->
## Exercícios

<!--en:9935faae-->
1. [code] **Estatísticas móveis.** Este problema precisa apenas de um fato sobre a camada de normalização em lote da :numref:`sec_batch_norm`, a atualização abaixo. Em modo de treinamento, a camada normaliza usando a média $\hat{\boldsymbol{\mu}}_\mathcal{B}$ e a variância do minilote, e cada passo de treinamento atualiza a média móvel $\bar{\boldsymbol{\mu}}$ por

   $$\bar{\boldsymbol{\mu}} \leftarrow \rho\, \bar{\boldsymbol{\mu}} + (1 - \rho)\, \hat{\boldsymbol{\mu}}_\mathcal{B}.$$

    1. Uma camada recém-criada parte de $\bar{\boldsymbol{\mu}} = \mathbf{0}$. Preveja $\bar{\boldsymbol{\mu}}$ depois que a camada tiver processado $k$ lotes em modo de treinamento, cada um com média do minilote igual a 3 em cada atributo. Verifique a previsão para $k = 1, 5, 20$ em uma camada nova sobre 4 atributos, sem nenhum passo do otimizador, e identifique o valor de $\rho$ que a camada usa por padrão.
    1. Suponha que você registrasse $\bar{\boldsymbol{\mu}}$ como parâmetro treinável e removesse a atualização acima. Que gradiente a perda de treinamento envia para $\bar{\boldsymbol{\mu}}$? Como a perda de treinamento e a acurácia de avaliação se comparam então às de um modelo não modificado?
    1. Encontre uma função de perda apenas em $\bar{\boldsymbol{\mu}}$ cujo passo de gradiente com taxa de aprendizado $\eta$ em cada minilote reproduza a atualização removida e indique o valor de $\eta$ que corresponde a $\rho$.

<!--en:525b1351-->
2. [code] **Consumo de memória.** Escreva uma função auxiliar que informe, para cada bloco de nível superior de `net`, seu número de entradas de estado e seu consumo em bytes sob treinamento com Adam em fp32 com todos os parâmetros treinados.
    1. Qual bloco domina? Em qual largura de saída a camada de saída ultrapassaria um bloco residual?
    1. Insira uma camada de normalização em lote sobre os 64 atributos ocultos entre os dois blocos residuais. Estenda a função auxiliar para que ela contabilize corretamente as estatísticas móveis da camada e informe os bytes por entrada de estado de cada bloco. Para quais blocos a fração do total de bytes é maior que a fração do total de entradas de estado, e para quais é menor? Explique ambas as direções.

<!--en:31348f9f-->
3. [code] **Compartilhamento e congelamento.** Considere o modelo `ToyLM` com pesos compartilhados desta seção.
    1. Defina `lm.emb.weight.grad_req = 'null'`. O que aconteceu com a cabeça, e quantos parâmetros treináveis restam? O que isso mostra sobre a interação entre compartilhamento e congelamento?
    1. Partindo dos valores de `lm`, construa um modelo cujo embedding permaneça fixo enquanto sua cabeça se adapta e verifique ambas as propriedades após um passo do otimizador. Quantos parâmetros ele armazena e quantos ele treina, em comparação com uma instância totalmente treinável de `lm`?

<!--en:17323102-->
3. [code] **Compartilhamento e congelamento.** Considere o modelo `ToyLM` com pesos compartilhados desta seção.
    1. Congele `lm.emb.weight`, mas deixe `lm.head` intocada. Quantos parâmetros treináveis restam, e o que isso mostra sobre a interação entre compartilhamento e congelamento?
    1. Partindo dos valores de `lm`, construa um modelo cujo embedding permaneça fixo enquanto sua cabeça se adapta e verifique ambas as propriedades após um passo do otimizador. Quantos parâmetros ele armazena e quantos ele treina, em comparação com uma instância totalmente treinável de `lm`?

<!--en:8a32b50c-->
3. [code] **Compartilhamento e congelamento.** Considere o modelo `ToyLM` com pesos compartilhados desta seção.
    1. Defina `lm.emb.trainable = False`, mas deixe `lm.head` intocada. Quantos parâmetros treináveis restam, e a cabeça ainda pode se adaptar? O que isso mostra sobre a interação entre compartilhamento e congelamento?
    1. Partindo dos valores de `lm`, construa um modelo cujo embedding permaneça fixo enquanto sua cabeça se adapta e verifique ambas as propriedades após um passo do otimizador. Quantos parâmetros ele armazena e quantos ele treina, em comparação com uma instância totalmente treinável de `lm`?

<!--en:e0ec51bf-->
3. [code] **Compartilhamento e congelamento.** Considere o modelo `ToyLM` com pesos compartilhados desta seção.
    1. Deixe a tabela de embeddings fora do filtro treinável, por exemplo com `nnx.All(nnx.Param, nnx.Not(nnx.PathContains('emb')))`, e passe o filtro para `nnx.grad` e `nnx.Optimizer`. Quantos parâmetros são treinados, e a cabeça ainda pode se adaptar? O que isso mostra sobre a interação entre compartilhamento e congelamento?
    1. Partindo dos valores de `lm`, construa um modelo cujo embedding permaneça fixo enquanto sua cabeça se adapta e verifique ambas as propriedades após uma atualização. Quantos parâmetros ele armazena e quantos ele treina, em comparação com uma instância totalmente treinável de `lm`?

<!--en:10da8964-->
4. **Memória no ajuste fino.** Um modelo de linguagem tem 8 bilhões de parâmetros. Sua camada de saída é uma matriz $4096 \times 128{,}256$, não compartilhada com o embedding. Todo o estado está em fp32 e o otimizador é o Adam.
    1. Quantos bytes ocupam os pesos, os gradientes e as médias móveis do Adam quando todos os parâmetros são treinados? Quantas GPUs de 80 GB apenas esse estado preenche?
    1. Congele tudo exceto a camada de saída e construa o otimizador apenas sobre a camada de saída. Quantos bytes o estado persistente ocupa agora, e ele cabe em uma GPU de 80 GB?
    1. Suponha, em vez disso, que um otimizador construído sobre todos os parâmetros tenha dado um passo antes do congelamento e seja mantido depois. Quantos bytes permanecem alocados, e o estado ainda cabe?

<!--en:933ea121-->
[Discussões](https://d2l.discourse.group/t/36753)

<!--en:05d8b31f-->
Parâmetros, Estado e Memória<br>**a árvore de estado · parâmetros treináveis vs. buffers · piso de 16 B/parâm. do Adam · compartilhamento de pesos · congelamento**

<!--en:eed1a964-->
::: {.slide title="Por Que um Modelo de 8B Precisa de 128 GB antes do Tamanho de Lote 1"}

<!--en:bb0d7688-->
[O Orçamento de Memória de Sistemas]{.kicker}

<!--en:131071cd-->
- **Quatro cópias em precisão total ($16\text{ B/param}$):** o Adam em `fp32` armazena pesos $\mathbf{w}$ ($4\text{ B}$), gradientes $\mathbf{g}$ ($4\text{ B}$), primeiro momento $\mathbf{m}$ ($4\text{ B}$) e segundo momento $\mathbf{v}$ ($4\text{ B}$).

<!--en:9050b697-->
- **Piso estático para 8B de parâmetros:** $8 \times 10^9 \times 16\text{ B} = 128\text{ GB}$, superando uma GPU de `80 GB` antes de carregar um único lote de entrada.

<!--en:1412900b-->
- **Por que conhecer a árvore de estado importa:** orçar memória, salvar checkpoints e congelar camadas exigem rastrear cada tensor na árvore de estado.

<!--en:878e63b4-->
::: {.slide title="Exemplo Recorrente: Um MLP Residual de Dois Blocos"}

<!--en:3332c652-->
[Construindo a Árvore de Estado]{.kicker}

<!--en:fc97bf03-->
- Inspecionamos o percurso de estado em um MLP residual compacto ($20 \to 64 \to \text{ two } 64\text{-wide residual blocks } \to 10$) contendo 6 camadas lineares e 12 tensores de parâmetros:

<!--en:6b8d577e-->
::: {.slide title="Acessando Parâmetros pelo Caminho na Árvore de Estado" except="tensorflow"}

<!--en:6a04f6f8-->
[Percurso na Árvore]{.kicker}

<!--en:a0b8cca7-->
- Um iterador sobre a árvore inteira fornece cada folha junto com seu caminho na árvore:

<!--en:4b5543d5-->
::: {.slide title="Acessando Parâmetros pelo Caminho na Árvore de Estado" only="tensorflow"}

<!--en:6a04f6f8-2-->
[Percurso na Árvore]{.kicker}

<!--en:a0b8cca7-2-->
- Um iterador sobre a árvore inteira fornece cada folha junto com seu caminho na árvore:

<!--en:0fe480ac-->
::: {.slide title="A Classificação Tripla dos Tensores em uma Camada"}

<!--en:a7113e9f-->
[Parâmetros vs. Buffers]{.kicker}

<!--en:5f95cc59-->
- **Parâmetros:** atualizados pelo otimizador, salvos em checkpoints e movidos para GPUs ($\mathbf{W}, \mathbf{b}, \mathbf{g}$).

<!--en:352f0bd8-->
- **Buffers registrados:** ignorados pelo otimizador, mas salvos em checkpoints e movidos/convertidos com o modelo ($\boldsymbol{\mu}, \boldsymbol{\sigma}$ dos atributos, estatísticas móveis de BatchNorm).

<!--en:6fcd6476-->
- **Atributos comuns:** invisíveis para checkpoints e transferências de dispositivo; nunca armazene tensores persistentes como atributos comuns do Python.

<!--en:58e03158-->
::: {.slide title="Registrando Buffers Não Treináveis em um Standardizer"}

<!--en:02fa69c4-->
[Buffers em Código]{.kicker}

<!--en:b898cd1a-->
- Uma camada `Standardizer` registra as estatísticas do conjunto de treinamento $\boldsymbol{\mu}$ e $\boldsymbol{\sigma}$ como buffers não treináveis.

<!--en:01fa7488-->
::: {.slide title="Uma Camada Standardizer com Dois Buffers"}

<!--en:02fa69c4-2-->
[Buffers em Código]{.kicker}

<!--en:75c2624b-->
::: {.slide title="Checkpoints Incluem Buffers; Otimizadores os Ignoram"}

<!--en:45954bfc-->
[Filtrando a Árvore de Estado]{.kicker}

<!--en:b6a4ccbc-->
- Comparar a árvore de estado completa com os parâmetros treináveis confirma que `mean` e `std` seguem para o disco e para a GPU, enquanto o otimizador atualiza apenas `weight` e `bias`:

<!--en:accf2b96-->
::: {.slide title="Contabilizando Parâmetros e Bytes no MLP Residual"}

<!--en:692a63b4-->
[Aritmética de Memória]{.kicker}

<!--en:ee8c291c-->
Podemos verificar analiticamente a contagem de parâmetros do nosso MLP residual e convertê-la em bytes sob a regra de 16 bytes por parâmetro do Adam em `fp32`:

<!--en:07c7fb3a-->
| Grupo de camadas | Fórmula de parâmetros ($W + b$) | Contagem de parâmetros | Estado do Adam em `fp32` ($16\text{ B/param}$) |

<!--en:50543dff-->
| **Camada de entrada (`0`)** | $20 \times 64 + 64$ | $1{,}344$ | $21{,}504\text{ B}$ |

<!--en:3411905a-->
| **Blocos residuais (`1`, `2`)** | $2 \times [2 \times (64 \times 64 + 64)]$ | $16{,}640$ | $266{,}240\text{ B}$ |

<!--en:efe3eef9-->
| **Cabeça de saída (`3`)** | $64 \times 10 + 10$ | $650$ | $10{,}400\text{ B}$ |

<!--en:b3fdb72e-->
| **Rede total** | **12 tensores de parâmetros** | **$18{,}634$** | **$298{,}144\text{ B}$ ($0.28\text{ MiB}$)** |

<!--en:4415c3c7-->
::: {.slide title="Verificando Que o Adam Aloca Duas Cópias Completas do Modelo" except="jax"}

<!--en:fb200a8b-->
[Alocação de Estado do Otimizador]{.kicker}

<!--en:b95f62bf-->
- O Adam mantém o primeiro e o segundo momentos móveis ($\mathbf{m}$ e $\mathbf{v}$) para cada parâmetro, adicionando $2 \times 18{,}634 = 37{,}268$ valores em ponto flutuante ($8\text{ B/param}$):

<!--en:815a4e91-->
::: {.slide title="Verificando Que o Adam Aloca Duas Cópias Completas do Modelo" only="jax"}

<!--en:fb200a8b-2-->
[Alocação de Estado do Otimizador]{.kicker}

<!--en:b95f62bf-2-->
- O Adam mantém o primeiro e o segundo momentos móveis ($\mathbf{m}$ e $\mathbf{v}$) para cada parâmetro, adicionando $2 \times 18{,}634 = 37{,}268$ valores em ponto flutuante ($8\text{ B/param}$):

<!--en:72fd9a33-->
::: {.slide title="Contando Parâmetros de Forma Abstrata sem Alocar RAM"}

<!--en:73057fa5-->
[Dispositivos Meta e Rastreamento de Formas]{.kicker}

<!--en:b2739b17-->
- Os frameworks rastreiam construtores de forma abstrata usando apenas formas e dtypes — auditando a cabeça de saída de $525.3\text{M}$ de parâmetros (`2.1 GB`) do Llama 3 8B com **zero bytes** alocados:

<!--en:c08dfb44-->
::: {.slide title="Materializando um Modelo de Dispositivo Meta no Hardware Alvo" only="pytorch"}

<!--en:b570816f-->
[Carregamento de Checkpoint sem Desperdício]{.kicker}

<!--en:3c50e318-->
- Construir em `torch.device('meta')` e chamar `to_empty(device=...)` antes de `load_state_dict` evita o desperdício de inicialização aleatória na CPU:

<!--en:d92628dd-->
::: {.slide title="Compartilhamento de Pesos: Um Tensor de Parâmetros em Múltiplos Papéis"}

<!--en:9b492fef-->
[Parâmetros Compartilhados]{.kicker}

<!--en:46d7d2f9-->
Modelos de linguagem mapeiam identificadores de tokens de entrada em vetores de dimensão $d$ por meio de uma tabela de embeddings $|V| \times d$ e projetam os vetores finais de dimensão $d$ de volta em $|V|$ logits de tokens por meio de uma cabeça de saída $|V| \times d$:

<!--en:905abeda-->
- **Geometria semântica compartilhada:** vincular ambas as camadas **exatamente ao mesmo** tensor $|V| \times d$ impõe uma representação unificada de tokens e elimina $|V| \times d$ parâmetros.

<!--en:aa609e04-->
- **Grande economia de memória:** no GPT-2 small ($|V|=50{,}257, d=768$), a tabela compartilhada representa $38.6\text{M}$ de $124\text{M}$ de parâmetros ($31\%$ da rede inteira).

<!--en:63509aeb-->
::: {.slide title="Implementando o Compartilhamento de Pesos em um Modelo de Linguagem em Miniatura"}

<!--en:bd586db3-->
[Compartilhamento em Código]{.kicker}

<!--en:b4f21f95-->
- Em `ToyLM` ($|V| = 100, d = 16$), a projeção de saída é um apelido para a tabela de embeddings de entrada, de modo que a tabela é armazenada uma única vez:

<!--en:8c5021cd-->
::: {.slide title="Tensores Compartilhados São Desduplicados e Contados Uma Única Vez"}

<!--en:9616e62c-->
[Desduplicação de Parâmetros]{.kicker}

<!--en:7645d4f3-->
- Os percursos na árvore desduplicam o armazenamento compartilhado para que a tabela de embeddings $100 \times 16 = 1{,}600$ seja contada apenas uma vez ($1{,}872$ com compartilhamento vs. $3{,}472$ sem compartilhamento):

<!--en:888bb8e1-->
::: {.slide title="Gradientes de Todos os Pontos de Chamada Somam-se em um Tensor Compartilhado"}

<!--en:27498137-->
[Regra da Cadeia para Múltiplas Variáveis]{.kicker}

<!--en:0d6bafee-->
::: {.slide title="Congelando Parâmetros para Aprendizado por Transferência"}

<!--en:17c30c21-->
[Otimização Seletiva]{.kicker}

<!--en:b0151c57-->
Ao ajustar uma espinha dorsal pré-treinada em um conjunto de dados pequeno, congelamos os pesos da espinha dorsal e treinamos apenas a cabeça de saída ($650$ de $18{,}634$ parâmetros no nosso MLP residual):

<!--en:7176889a-->
::: {.slide title="Após o Congelamento, Apenas a Cabeça Treina" layout="tall-output"}

<!--en:17c30c21-2-->
[Otimização Seletiva]{.kicker}

<!--en:5e42eb37-->
::: {.slide title="Duas Armadilhas Silenciosas ao Congelar Parâmetros"}

<!--en:b6d8e59a-->
[Riscos de Sistemas no Congelamento]{.kicker}

<!--en:40c60b82-->
- **Armadilha 1:** os momentos do Adam ($8\text{ B/param}$) permanecem na memória, a menos que o otimizador cubra apenas os parâmetros não congelados.

<!--en:0f1e1ab1-->
- **Armadilha 2:** em modo de treinamento, camadas BatchNorm ainda podem atualizar os buffers de média e variância móveis durante a passagem direta, a menos que sejam colocadas em modo de avaliação.

<!--en:788c7409-->
::: {.slide title="Teste de Conceitos: Orçamentos de Memória e Compartilhamento de Parâmetros"}

<!--en:26a317d8-->
[Teste de Conceitos]{.kicker}

<!--en:a10993aa-->
Teste sua compreensão no modelo de linguagem de 8 bilhões de parâmetros (`fp32`, Adam, cabeça de saída $4096 \times 128{,}256 \approx 525\text{M}$ de parâmetros):

<!--en:b616b0f0-->
1. Suponha que toda a espinha dorsal de 8B seja congelada, exceto a cabeça de saída de $525\text{M}$ de parâmetros, e que o Adam seja construído apenas sobre a cabeça. Quanta memória de estado persistente é necessária em `fp32`, e ela cabe em uma única GPU de `80 GB`?

<!--en:11313ecb-->
2. E se, em vez disso, o Adam fosse construído sobre todos os 8B de parâmetros, executasse 1 passo de aquecimento e *depois* a espinha dorsal fosse congelada sem recriar o otimizador?

<!--en:60d141fa-->
3. Se duas camadas compartilham uma matriz de pesos $\mathbf{W}$ e $\mathbf{W}$ for congelada através da camada de embedding, `self.head` ainda pode se adaptar?

<!--en:557b98b6-->
**Respostas:**

<!--en:a4f3296c-->
1. **$\approx 38.3\text{ GB}$ (cabe em uma GPU de 80 GB):** todos os pesos de 8B exigem $32\text{ GB}$, enquanto os gradientes e os momentos do Adam para a cabeça de $525\text{M}$ exigem apenas $12 \times 0.525\text{B} = 6.3\text{ GB}$.

<!--en:3779bc16-->
2. **$\approx 98.1\text{ GB}$ (estouro de memória em 80 GB):** o Adam mantém os $64\text{ GB}$ de momentos alocados no passo 1 ($32\text{ GB weights} + 64\text{ GB moments} + 2.1\text{ GB head grad}$).

<!--en:51587e2b-->
3. **Não:** como `self.emb.weight` e `self.head.weight` apontam exatamente para o mesmo tensor de parâmetros, congelar um congela ambos os papéis.

<!--en:d2ab6585-->
::: {.slide title="Resumo: Parâmetros, Estado e Memória"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:a9ff9a0d-->
- **Parâmetros vs. buffers:** ambos seguem para checkpoints e GPUs, enquanto os otimizadores atualizam apenas os parâmetros treináveis.

<!--en:3d7d486a-->
- **Memória estática e contagem meta:** o Adam em `fp32` custa $16\text{ B/param}$ (`128 GB` para 8B); dispositivos meta auditam orçamentos exatos de bytes sem nenhuma alocação física.

<!--en:52a1af7b-->
- **Compartilhamento de pesos e congelamento:** tensores compartilhados são contados uma única vez e somam gradientes de todos os pontos de chamada; congelar exige filtrar o otimizador e colocar camadas BatchNorm em modo de avaliação.
