<!--en:cb1cc458-->
# Manipulação de Dados

<!--en:5632b2b2-->
Para realizar qualquer tarefa em aprendizado de máquina, precisamos de uma maneira eficiente de armazenar e manipular dados na memória. Começamos com arrays $n$-dimensionais, que no aprendizado profundo são chamados de *tensores*.

<!--en:b52a1394-->
Para entender por que contêineres especializados de arrays são indispensáveis, considere um único *minilote* de $256$ fotografias em tons de cinza com resolução de $28 \times 28$ pixels, contendo $256 \times 28 \times 28 = 200{,}704$ números. Arquivos de imagem armazenam cada pixel como um inteiro em $\{0, \ldots, 255\}$, que reescalamos para $[0, 1]$ dividindo por $255$. Em Python puro, três laços aninhados executariam $200{,}704$ divisões escalares separadas no interpretador. Em uma biblioteca de tensores, a simples expressão `images / 255` despacha para kernels compilados em C++ ou CUDA que dividem todos os $200{,}704$ números em paralelo em uma CPU ou GPU. Em todo o aprendizado profundo, operamos sobre tensores inteiros de uma só vez, em vez de iterar sobre elementos escalares individuais em laços do Python.

<!--en:39c908fa-->
Em todos os frameworks modernos de aprendizado profundo, a classe de tensores espelha de perto a classe `ndarray` do NumPy :cite:`Harris.Millman.Walt.ea.2020`, com dois acréscimos cruciais:

<!--en:123e4041-->
1. **Aceleração em hardware:** tensores de frameworks são executados em GPUs e aceleradores especializados de IA, ao passo que o NumPy roda em CPUs.

<!--en:445a944f-->
2. **Diferenciação automática:** os frameworks rastreiam cálculos sobre tensores e calculam gradientes automaticamente por retropropagação (:numref:`sec_autograd`).

<!--en:83fa9602-->
No MXNet, a classe de tensores é `ndarray`. Importamos o módulo de arrays compatível com NumPy do MXNet como `mnp` (mantendo `np` para o NumPy padrão) junto com `npx` (`numpy_extension`), e chamamos `npx.set_np()` para ativar a semântica de tensores compatível com o NumPy.

<!--en:32babc1e-->
No PyTorch, a classe de tensores é `torch.Tensor`. Importamos o PyTorch (`torch`).

<!--en:c35bf960-->
No TensorFlow, a classe de tensores é `tf.Tensor`. Importamos o TensorFlow sob seu apelido habitual `tf`.

<!--en:04efb4ec-->
No JAX, a classe de tensores é `jax.Array`. Importamos `jax` e sua interface de arrays compatível com NumPy `jax.numpy` como `jnp`.

<!--en:7c5d99a4-->
## Criação de Tensores

<!--en:f0c15e8f-->
### Forma

<!--en:0e43cefb-->
Um tensor organiza valores numéricos ao longo de um ou mais *eixos*. Um tensor com um eixo é um *vetor*, com dois eixos é uma *matriz*, e com $k > 2$ eixos é um *tensor de ordem* $k^\textrm{th}$ (seu número de eixos é sua *ordem*, exposta em código como `ndim`). Nosso minilote recorrente de imagens em tons de cinza é um tensor de ordem $4^\textrm{th}$ de forma $(256, 1, 28, 28)$: o eixo $0$ indexa a imagem no lote, o eixo $1$ o canal de cor ($1$ para tons de cinza, $3$ para RGB), o eixo $2$ a linha vertical de pixels e o eixo $3$ a coluna horizontal de pixels.

<!--en:c9c043b0-->
Chamar `arange(n)` cria um vetor 1D de valores igualmente espaçados de $0$ (incluído) até $n$ (excluído). Tensores recém-criados residem por padrão na memória principal para computação em CPU; aqui solicitamos valores de ponto flutuante de 32 bits (`float32`):

<!--en:aad7421d-->
No TensorFlow, essa função chama-se `tf.range`.

<!--en:06cf7339-->
Cada valor em um tensor é um *elemento*. Podemos consultar o número total de elementos em `x` (seu *tamanho*):

<!--en:0f848b6d-->
No PyTorch, a contagem total de elementos é retornada por `numel()`.

<!--en:81342bbc-->
Em seguida, inspecionamos a tupla de *forma* do tensor via `x.shape`, que lista seu comprimento ao longo de cada eixo (aqui uma 1-tupla `(12,)` para nosso vetor de 12 elementos):

<!--en:406bcdec-->
A :numref:`fig_ndarray_shapes` ilustra tensores de ordens $0$ a $3$. Um único número (*escalar*) é um tensor de ordem $0^\textrm{th}$ com forma vazia `()`. Para qualquer tensor, o tamanho é igual ao produto dos comprimentos em sua tupla de forma ($256 \times 1 \times 28 \times 28 = 200{,}704$ para nosso minilote de imagens).

<!--en:3c284b12-->
![Tensores com zero, um, dois e três eixos. A forma lista o comprimento de cada eixo, e o tamanho é o produto desses comprimentos: 1, 4, 12 e 24 elementos.](../img/ndarray-rank-ladder.svg)

<!--en:3abedce3-->
### Tipos de Dados

<!--en:38c45ac0-->
Todo tensor carrega um *tipo de dados* (`dtype`) que especifica a representação binária de cada elemento. Modelos de aprendizado profundo realizam a maior parte da aritmética em ponto flutuante de 32 bits (`float32`, $4$ bytes por elemento, $\approx 7$ dígitos decimais de precisão) ou em formatos de 16 bits (`float16` / `bfloat16`, $2$ bytes por elemento; veja a :numref:`sec_numerics`). Pixels brutos de imagem são tipicamente armazenados como inteiros sem sinal de 8 bits (`uint8`, $1$ byte por pixel para $\{0, \ldots, 255\}$), de modo que nosso minilote de $200{,}704$ pixels ocupa $0.2\textrm{ MB}$ como `uint8` e $0.8\textrm{ MB}$ como `float32`.

<!--en:73e23848-->
O MXNet usa `float32` por padrão; converta com `x.astype('int32')`.

<!--en:a05aa3d4-->
`torch.arange` usa `int64` por padrão em argumentos inteiros; converta com `x.to(torch.int32)`.

<!--en:d7d18414-->
`tf.range` usa `int32` por padrão em argumentos inteiros; converta com `tf.cast(x, tf.int32)`.

<!--en:80509d43-->
`jnp.arange` usa `int32` por padrão em argumentos inteiros; converta com `x.astype(jnp.int32)`.

<!--en:a1451368-->
### Valores Iniciais

<!--en:a73dab82-->
As funções `zeros` e `ones` constroem um tensor de qualquer forma preenchido com $0$s ou $1$s (usado para vieses ou buffers):

<!--en:67eb9f20-->
Os pesos de redes neurais são tipicamente inicializados amostrando elementos de forma independente a partir de uma distribuição de probabilidade (:numref:`sec_numerical_stability`). Abaixo, sorteamos uma matriz $3 \times 4$ de uma distribuição gaussiana padrão (média $0$, desvio padrão $1$):

<!--en:9943c1e2-->
Números aleatórios gerados por computador são *pseudoaleatórios*: um algoritmo determinístico os calcula a partir de uma *semente* inteira, de modo que recomeçar da mesma semente reproduz exatamente a mesma sequência (`a` e `c` abaixo coincidem, ao passo que `b` difere):

<!--en:f3a59237-->
O MXNet reinicia seu gerador global via `mnp.random.seed`.

<!--en:7c122650-->
O PyTorch reinicia seu gerador global via `torch.manual_seed`.

<!--en:019626e5-->
O TensorFlow reinicia seu gerador global via `tf.random.set_seed`.

<!--en:847f739a-->
O JAX é puramente funcional e não possui estado aleatório global: toda função aleatória recebe uma *chave* explícita de PRNG, e `jax.random.split` gera deterministicamente novas subchaves independentes. Abaixo, `c` reutiliza `key_a`, repetindo portanto `a`.

<!--en:2784729a-->
Quando conhecemos de antemão os elementos exatos de um pequeno tensor, podemos construí-lo diretamente a partir de listas aninhadas do Python (criando aqui uma matriz $3 \times 4$ em que a lista externa fornece as três linhas e cada lista interna fornece quatro colunas):

<!--en:d5df7d75-->
Por fim, construímos nosso minilote sintético recorrente `images` de forma `(256, 1, 28, 28)` e tipo `uint8`, preenchido com inteiros aleatórios em $\{0, \ldots, 255\}$:

<!--en:61162d7f-->
## Remodelação e Indexação

<!--en:78c24351-->
### Remodelação

<!--en:09daef49-->
Chamar `reshape` reconfigura os eixos de um tensor preservando sua contagem de elementos e sua ordem por linhas na memória (:numref:`fig_ndarray_reshape`). Aqui remodelamos nosso vetor `x` de 12 elementos em uma matriz $3 \times 4$ `X`:

<!--en:d9ea25c5-->
![Remodelando um vetor de 12 elementos em uma matriz $3 \times 4$. Os elementos mantêm sua ordem e preenchem a matriz uma linha por vez.](../img/ndarray-reshape.svg)

<!--en:b9d1a50b-->
Como o tamanho total é fixo, passar `-1` para uma dimensão permite que o framework infira automaticamente seu comprimento; por exemplo, podemos achatar nosso minilote de imagens $(256, 1, 28, 28)$ em uma matriz $(256, 784)$ com uma imagem por linha:

<!--en:05c1e3a7-->
No TensorFlow, `reshape` é uma função `tf.reshape(x, (-1, 4))`.

<!--en:ddcd8c3c-->
Indexar com `None` insere um novo eixo unitário de comprimento $1$ naquela posição, enquanto `squeeze` remove um eixo de comprimento $1$:

<!--en:dae7f07d-->
No PyTorch, `image.unsqueeze(0)` também insere um eixo unitário na posição `0`.

<!--en:fef7814a-->
No TensorFlow, `squeeze` é chamado como `tf.squeeze`.

<!--en:5f2e805b-->
Uma remodelação mantém os elementos em sua ordem e apenas os reagrupa, de modo que jamais pode trocar dois eixos entre si. Algumas bibliotecas esperam um minilote de imagens com o eixo de canais por último, como $(256, 28, 28, 1)$. Chegar lá a partir de nosso minilote $(256, 1, 28, 28)$ significa mover o eixo $1$ para o final. Trata-se de uma *transposição*: listamos os eixos antigos em sua nova ordem, aqui $(0, 2, 3, 1)$. Uma matriz possui apenas uma reordenação desse tipo, a troca de linhas por colunas, escrita `X.T`. Comparamo-la com uma remodelação para a mesma forma:

<!--en:7d9d078c-->
No PyTorch, o método que reordena todos os eixos chama-se `permute`; `transpose(i, j)` troca apenas os dois eixos `i` e `j`.

<!--en:d3fb23c4-->
No TensorFlow, `tf.transpose(x, perm)` recebe a nova ordem dos eixos em `perm`, e `tf.transpose(X)` faz o papel de `X.T`.

<!--en:4cdf3ff5-->
Ambas as matrizes são $4 \times 3$, mas a remodelação continua lendo $0, 1, 2, \ldots$ ao longo de suas linhas, ao passo que a transposição transformou as linhas de `X` em colunas. Como as formas coincidem, escrever uma remodelação onde se pretendia uma transposição não levanta erro algum: apenas entrega à camada seguinte os números certos nos lugares errados.

<!--en:38f55b42-->
### Indexação e Fatiamento

<!--en:48cffdf7-->
Elementos e subtensores são acessados por indexação inteira baseada em $0$ (índices negativos contam de trás para frente a partir do fim) e fatias semiabertas `start:stop` (incluindo `start` e excluindo `stop`), separadas por vírgulas entre os eixos:

<!--en:9df70605-->
Observe a diferença de forma (:numref:`fig_ndarray_index`): um índice inteiro (`X[-1]`) colapsa aquele eixo para retornar um vetor de forma `(4,)`, ao passo que uma fatia (`X[1:3]`) preserva o eixo para retornar uma matriz de forma `(2, 4)`.

<!--en:6db876ee-->
![Indexando uma matriz $3 \times 4$. O índice inteiro `X[-1]` seleciona a última linha e remove o eixo 0, deixando a forma $(4,)$. A fatia `X[1:3]` seleciona as linhas 1 e 2 e mantém o eixo 0, deixando a forma $(2, 4)$.](../img/ndarray-index-read.svg)

<!--en:2d211507-->
Em nosso minilote de imagens de forma $(256, 1, 28, 28)$, `images[0]` extrai a primeira imagem $(1, 28, 28)$, `images[:32]` fatia as primeiras $32$ imagens $(32, 1, 28, 28)$ e `images[:, 0, 14, 14]` extrai o pixel central ao longo de todas as $256$ imagens $(256,)$:

<!--en:ed556481-->
Também podemos indexar um tensor usando *tensores inteiros de índices* (*gather*): passar dois tensores inteiros 1D `rows = (0, 1, 2)` e `cols = (3, 0, 2)` seleciona os elementos `(0, 3)`, `(1, 0)` e `(2, 2)`:

<!--en:2d74d7e4-->
No TensorFlow, `tf.gather(X, cols, batch_dims=1)` coleta o elemento `cols[i]` de cada linha `i` de `X`:

<!--en:5937e24b-->
De modo semelhante, uma comparação elemento a elemento produz uma *máscara booleana* de valores `True`/`False` (combináveis com `&`, `|`, `~`). Indexar `X[mask]` extrai todos os elementos nos quais `mask` é `True` em um vetor 1D achatado:

<!--en:dcd81acb-->
Como o comprimento de saída de `X[mask]` depende dos dados, a indexação por máscara booleana funciona apenas em modo imediato; dentro de funções compiladas com `jax.jit`, use `jnp.where`.

<!--en:bafd1481-->
Quando em vez disso desejamos preservar a forma $3 \times 4$ de `X`, `where(mask, X, 0)` seleciona de `X` onde `mask` é `True` e preenche todas as posições restantes com `0`:

<!--en:f0185de3-->
A :numref:`fig_ndarray_gather_mask` coloca as três seleções lado a lado. Elas diferem na forma que retornam: tensores de índices fornecem um elemento por linha, uma máscara fornece um vetor cujo comprimento depende dos dados e `where` fornece um tensor com a mesma forma de `X`.

<!--en:e717b5a8-->
![Selecionando elementos da matriz $3 \times 4$ `X`. (a) Os tensores de índices `rows = (0, 1, 2)` e `cols = (3, 0, 2)` selecionam um elemento de cada linha. (b) A máscara `(X > 2) & (X < 8)` extrai os cinco elementos entre $2$ e $8$ como um vetor, ao passo que `where` mantém a forma de `X` e escreve $0$ nas demais posições.](../img/ndarray-gather-mask.svg)

<!--en:57724fb4-->
### Escrevendo Elementos

<!--en:b6598b00-->
A possibilidade de sobrescrever um tensor localmente depende do projeto do framework:

<!--en:50b5bbc2-->
Os tensores do MXNet são *mutáveis*: `X[i, j] = val` sobrescreve a memória localmente. Atribuímos `17` a `X[1, 2]` (índice plano $6$) e inspecionamos tanto `X` quanto `x`:

<!--en:0b9633b1-->
Os tensores do PyTorch são *mutáveis*: `X[i, j] = val` sobrescreve a memória localmente. Além disso, `reshape` retornou uma *visualização* sem cópia que compartilha o buffer original, de modo que modificar `X` também modifica `x`. Atribuímos `17` a `X[1, 2]` (índice plano $6$) e inspecionamos tanto `X` quanto `x`:

<!--en:0488a7c8-->
Os tensores do TensorFlow são *imutáveis*. Os parâmetros treináveis residem em contêineres mutáveis `tf.Variable`, atualizados via `.assign()`:

<!--en:eebb9866-->
Os arrays do JAX são *imutáveis*. O JAX oferece atualizações funcionais `X.at[1, 2].set(17)`, retornando um novo array enquanto deixa `X` inalterado:

<!--en:11d7ab24-->
No MXNet, `x[6]` permanece `6.0` porque `reshape` alocou uma cópia.

<!--en:77417afe-->
No PyTorch, `x[6]` mudou para `17.` porque `reshape` retornou uma visualização que compartilha o armazenamento com `x`.

<!--en:d835c242-->
Fatiar no lado esquerdo atribui a um bloco inteiro de uma só vez:

<!--en:b10e1541-->
## Operações

<!--en:8b8c8f75-->
### Operações Elemento a Elemento

<!--en:6bbaa75f-->
Os operadores aritméticos binários padrão (`+`, `-`, `*`, `/`, `**`) estendem a aritmética escalar para atuar de modo independente sobre cada par de elementos correspondentes de dois tensores de mesma forma `x` e `y`:

<!--en:c562e2d2-->
Funções matemáticas unárias como `exp` também se aplicam elemento a elemento, calculando $e^{x_i}$ para cada elemento de `x`:

<!--en:8ccf5103-->
Dividir nosso minilote `images` em `uint8` por `255` reescala todos os $200{,}704$ pixels de uma só vez e promove o resultado para `float32`:

<!--en:d729dbe7-->
Operadores relacionais como `x == y` também atuam elemento a elemento, retornando um tensor booleano com `True` nas posições em que `x` e `y` coincidem (aqui apenas no índice $1$, no qual ambos valem `2.0`):

<!--en:7a68e3f5-->
Somar um tensor via `sum()` colapsa todos os seus elementos em um único escalar ($1 + 2 + 4 + 8 = 15$ para `x`); como `True` conta como $1$ e `False` como $0$, somar a máscara booleana `(x == y).sum()` conta quantos elementos coincidem:

<!--en:b24309b1-->
No TensorFlow, use `tf.reduce_sum` (convertendo antes os booleanos via `tf.cast`).

<!--en:2b732c2e-->
### Broadcasting

<!--en:3fe4c267-->
Com frequência combinamos tensores de formas *diferentes*, como somar um vetor de viés `v` de 4 elementos a cada linha de uma matriz $3 \times 4$ `X`:

<!--en:d3423cf8-->
Em vez de materializar cópias físicas, as bibliotecas de tensores aplicam uma regra de *broadcasting* em duas etapas:

<!--en:caf27bbf-->
1. **Alinhar formas pela direita:** prefixe $1$s à esquerda da tupla de forma do tensor de menor ordem até que ambas as formas tenham o mesmo comprimento. Duas dimensões alinhadas são compatíveis se forem iguais ou se uma delas valer $1$.

<!--en:7e123c16-->
2. **Esticar eixos unitários:** replique virtualmente qualquer eixo de comprimento $1$ até igualar o comprimento $k > 1$ do outro tensor sem copiar memória, e em seguida aplique a operação elemento a elemento.

<!--en:8b7c4d65-->
Para observar ambos os tensores sendo esticados simultaneamente (:numref:`fig_ndarray_broadcasting`), construamos um vetor coluna $3 \times 1$ `a` e um vetor linha $1 \times 2$ `b`:

<!--en:5a2b7ca2-->
![O broadcasting estica eixos de comprimento 1. A coluna `a` de forma $(3, 1)$ e a linha `b` de forma $(1, 2)$ são ambas expandidas para a forma $(3, 2)$ (tracejado: cópias virtuais) antes da soma elemento a elemento.](../img/ndarray-broadcasting.svg)

<!--en:4a389b60-->
Somar `a + b` replica virtualmente `a` ao longo de duas colunas e `b` ao longo de três linhas para produzir a matriz $3 \times 2$ de todas as somas par a par $a_{i0} + b_{0j}$:

<!--en:695f8011-->
Se algum par de dimensões alinhadas diferir e nenhuma delas valer $1$ (como `(3, 2)` e `(2, 3)`), o broadcasting levanta um erro:

<!--en:76ab211e-->
Imprimimos a linha final de resumo da exceção do MXNet:

<!--en:72f2a96e-->
Imprimimos o nome da classe da exceção:

<!--en:feb6393f-->
Assim, subtrair uma imagem média $(28, 28)$ de `images` de forma $(256, 1, 28, 28)$ faz broadcasting sem problema como $(1, 1, 28, 28)$, ao passo que somar um vetor por imagem de forma $(256,)$ a imagens achatadas $(256, 784)$ falha a menos que ele seja remodelado em uma coluna $(256, 1)$.

<!--en:e3d748fe-->
Uma mensagem de erro é o desfecho de sorte. Subtrair rótulos de forma $(3,)$ de previsões de forma $(3, 1)$ é válido sob as mesmas regras e retorna uma matriz $3 \times 3$ com todas as diferenças par a par, quando queríamos apenas três erros (:numref:`fig_ndarray_broadcast_bug`). Uma perda promediada sobre essa matriz continua sendo um único número, de modo que nada parece errado até o modelo falhar em aprender.

<!--en:348de320-->
![Broadcasting sem mensagem de erro. (a) As previsões `y_hat` de forma $(3, 1)$ menos os rótulos `y` de forma $(3,)$ fornecem todas as nove diferenças par a par; apenas a diagonal (sólida) contém os três erros desejados. (b) Uma vez remodelado `y` para $(3, 1)$, a mesma subtração retorna exatamente esses três erros e nada mais.](../img/ndarray-broadcast-bug.svg)

<!--en:51414c62-->
### Concatenação

<!--en:64c43707-->
`concatenate` (ou `cat` / `concat`) une tensores em sequência ao longo de um eixo *existente* (todos os demais eixos devem ter comprimentos iguais): unir duas matrizes $3 \times 4$ `X` e `Y` ao longo de `axis=0` empilha suas linhas na forma `(6, 4)`, ao passo que `axis=1` une suas colunas na forma `(3, 8)`:

<!--en:a7c40ec8-->
Em contrapartida, `stack` une tensores de mesma forma ao longo de um *novo* eixo, agrupando `X` e `Y` em um tensor de ordem $3^\textrm{rd}$ de forma `(2, 3, 4)` por padrão (`axis=0`) ou `(3, 4, 2)` quando empilhados ao longo de `axis=2`:

<!--en:b21e55fe-->
## Memória e Conversão

<!--en:baec9e9b-->
### Alocação e Atualizações Locais

<!--en:e06c866f-->
Expressões padrão como `Y = Y + X` alocam um novo buffer e reassociam `Y` ao novo endereço, como se verifica com `id()` do Python:

<!--en:8904224b-->
Em modelos com gigabytes de parâmetros, alocações desnecessárias desperdiçam largura de banda de memória e podem deixar outras referências apontando para buffers defasados (embora dentro de passagens diretas você não deva sobrescrever ativações ainda necessárias para a diferenciação automática; veja a :numref:`sec_autograd`).

<!--en:bf156b68-->
No MXNet e no PyTorch, a atribuição por fatia `Z[:] = X + Y` grava o resultado em um buffer pré-alocado existente `Z`, de modo que `id(Z)` nunca muda:

<!--en:3e69c8f9-->
No TensorFlow, `Z.assign(X + Y)` atualiza localmente um buffer mutável `tf.Variable` `Z`, de modo que `id(Z)` permanece inalterado:

<!--en:50bc6933-->
No JAX, os arrays são imutáveis; a reutilização de buffers é tratada automaticamente pelo compilador XLA sob `@jax.jit`.

<!--en:b07ca996-->
Quando o valor antigo de `X` já não é necessário, a atribuição composta `X += Y` solicita que a soma seja gravada no próprio `X`; `id(X)` mostra se o framework pôde fazê-lo:

<!--en:b2f311d8-->
`id(X) == before` vale `True`: `X` foi atualizado localmente.

<!--en:e8b95dcd-->
Como `X` é um tensor imutável, `id(X) == before` vale `False`.

<!--en:8a0a218d-->
### Conversão para Outros Objetos do Python

<!--en:9a9b9877-->
Converter entre tensores do framework e arrays do NumPy é rotineiro na fronteira com bibliotecas gráficas ou de dados, mas os frameworks diferem quanto a compartilhar memória ou copiar na conversão:

<!--en:c84a8f6e-->
`X.asnumpy()` e `mnp.array(A)` alocam cada um uma cópia independente, de modo que após a escrita abaixo tanto `X[0, 0]` quanto `B[0, 0]` permanecem inalterados.

<!--en:9ea05b86-->
Na CPU, `X.numpy()` e `torch.from_numpy(A)` **compartilham exatamente o mesmo buffer subjacente de memória**, de modo que modificar um localmente modifica imediatamente o outro: após a escrita abaixo, tanto `X[0, 0]` quanto `B[0, 0]` mudam para `100.0`.

<!--en:7c39c1e3-->
`X.numpy()` e `tf.constant(A)` alocam cada um uma cópia independente, de modo que após a escrita abaixo tanto `X[0, 0]` quanto `B[0, 0]` permanecem inalterados.

<!--en:4550f68d-->
`jax.device_get(X)` retorna um array do NumPy somente de leitura (potencialmente sem cópia na CPU), e `jax.device_put(A)` o transfere de volta. Como a visualização do NumPy é somente de leitura, a escrita abaixo levanta um `ValueError`.

<!--en:7712ee82-->
Podemos verificar se `A`, `B` e `X` compartilham memória sobrescrevendo `A[0, 0] = 100` no array do NumPy e inspecionando `X[0, 0]` e `B[0, 0]`:

<!--en:bd861d87-->
Para extrair um tensor de um único elemento (de ordem $0^\textrm{th}$) para um `float` ou `int` do Python (por exemplo, ao registrar a perda escalar), chame `.item()`, `float()` ou `int()`, observando que isso força a CPU a sincronizar com quaisquer kernels pendentes na GPU:

<!--en:d3669e77-->
Para extrair um tensor de um único elemento (de ordem $0^\textrm{th}$) para um `float` ou `int` do Python (por exemplo, ao registrar a perda escalar), chame `.numpy()`, `float()` ou `int()`, observando que isso força a CPU a sincronizar com quaisquer kernels pendentes na GPU:

<!--en:dd106620-->
> **Dica: Explorando APIs de Frameworks.** Sempre que você encontrar um módulo ou uma função desconhecida, use `dir(obj)` (ou o preenchimento com Tab) para listar os atributos disponíveis, `help(fn)` ou `fn?` no Jupyter para inspecionar sua assinatura e docstring (e `fn??` para ver seu código-fonte em Python), e confirme seu entendimento com uma entrada de teste minúscula cuja saída esperada você consiga prever à mão.

<!--en:30ac03ff-->
## Resumo

<!--en:dbea8ceb-->
Os tensores armazenam entradas, parâmetros, ativações e gradientes como arrays $n$-dimensionais caracterizados por uma `shape` e um `dtype`. O código de aprendizado profundo expressa cálculos sobre tensores inteiros de uma só vez, reescalando todos os $200{,}704$ pixels de um minilote em uma única operação compilada (`images / 255`). Reconfiguramos eixos com `reshape`, extraímos ou modificamos subconjuntos com índices inteiros, fatias e máscaras booleanas (`where`), unimos tensores com `concatenate` e `stack` e combinamos tensores de formas distintas via *broadcasting* (alinhando formas pela direita e esticando eixos unitários). Por fim, onde os tensores são mutáveis, atualizações locais (`Z[:] = ...`, `X += Y`) reutilizam memória; caso contrário, contêineres mutáveis ou o compilador assumem esse papel.

<!--en:2294243a-->
## Exercícios

<!--en:04c3f832-->
1. [code] **Eixos inferidos na remodelação.** Suponha que um minilote de $n$ imagens em tons de cinza com resolução $28 \times 28$ chegue como um tensor de forma $(n, 1, 28, 28)$, e que cada imagem deva ser achatada em um vetor linha de $784$ valores de pixel. Verifique cada previsão abaixo em código:
    1. Preveja a forma de saída ao remodelar o minilote para `(-1, 784)` versus `(256, -1)`, primeiro para um minilote completo de $n = 256$ imagens e depois para o último minilote menor de uma época com $n = 100$ imagens. Qual das duas formas-alvo funciona de maneira confiável para *qualquer* tamanho de lote $n$?
    1. Suponha que as imagens tenham sido carregadas por engano em formato RGB de 3 canais com forma $(n, 3, 28, 28)$. O que acontece quando você remodela esse tensor para `(-1, 784)`? A chamada `reshape(-1, 784)` detecta o erro no número de canais, ou embaralha silenciosamente a dimensão do lote?

<!--en:f62268d4-->
2. [code] **Formas em broadcasting e bugs silenciosos.** O broadcasting alinha duas tuplas de forma pela direita.
    1. Construa dois tensores de ordem $3^\textrm{rd}$ `a` e `b` cujas formas difiram em todos os eixos e ainda assim sejam compatíveis por broadcasting. Preveja à mão a forma de `a + b` e depois execute o código para verificar sua previsão.
    1. Um modelo de regressão produz uma coluna de previsões `y_hat` de forma $(5, 1)$ para cinco exemplos cujos rótulos verdadeiros `y` estão armazenados como um vetor 1D de forma $(5,)$. Preveja a forma do resíduo `y_hat - y`. Em seguida, faça `y` conter `[0.0, 1.0, 2.0, 3.0, 4.0]` e defina `y_hat = y.reshape(5, 1)` para que cada previsão seja identicamente igual ao seu rótulo verdadeiro. Calcule a média dos elementos elevados ao quadrado de `y_hat - y`, explique por que esse “erro quadrático médio” é não nulo mesmo com previsões perfeitas e mostre como remodelar `y` (ou `y_hat`) para que cada previsão seja comparada apenas com seu próprio rótulo.

<!--en:dee00484-->
2. [code] **Formas em broadcasting e bugs silenciosos.** O broadcasting alinha duas tuplas de forma pela direita.
    1. Construa dois tensores de ordem $3^\textrm{rd}$ `a` e `b` cujas formas difiram em todos os eixos e ainda assim sejam compatíveis por broadcasting. Preveja à mão a forma de `a + b` e depois execute o código para verificar sua previsão.
    1. Um modelo de regressão produz uma coluna de previsões `y_hat` de forma $(5, 1)$ para cinco exemplos cujos rótulos verdadeiros `y` estão armazenados como um vetor 1D de forma $(5,)$. Preveja a forma do resíduo `y_hat - y`. Em seguida, faça `y` conter `[0.0, 1.0, 2.0, 3.0, 4.0]` e defina `y_hat = tf.reshape(y, (5, 1))` para que cada previsão seja identicamente igual ao seu rótulo verdadeiro. Calcule a média dos elementos elevados ao quadrado de `y_hat - y`, explique por que esse “erro quadrático médio” é não nulo mesmo com previsões perfeitas e mostre como remodelar `y` (ou `y_hat`) para que cada previsão seja comparada apenas com seu próprio rótulo.

<!--en:7d1c39d7-->
3. [code] **Limites aritméticos dos tipos de dados.** Os pixels brutos em `images` são armazenados como inteiros sem sinal de 8 bits (`uint8`), ao passo que camadas de redes neurais calculam em ponto flutuante (`float32`).
    1. Preveja o resultado numérico de somar `100` a um elemento `uint8` contendo o valor `200`, e verifique sua previsão em código. Explique por que ocorre esse retorno cíclico e mostre como clarear a primeira imagem de `images` em $100$ níveis de intensidade (com saturação ou promoção de tipo) sem transbordamento inteiro.
    1. Um número IEEE 754 `float32` reserva $24$ bits de precisão de significando (mantissa). Explique por que `float32` consegue representar exatamente todos os inteiros consecutivos até $2^{24} = 16{,}777{,}216$, e verifique em código que avaliar `float32(2**24) + float32(1)` deixa o número inalterado em $16{,}777{,}216$. Se um laço de treinamento acumular o total de exemplos ou tokens processados em um contador escalar `float32` (incrementando de $1$ a cada vez), após quantos exemplos o contador congelará por completo, e qual tipo de dados deve ser usado em seu lugar?

<!--en:b7e3d5e9-->
4. [code] **Composição local.** ● Avalie `(A + B) * (-A / 2)` para dois tensores `float32` de mesma forma `A` e `B` *sem alocar nenhum tensor intermediário*, usando apenas os métodos locais do PyTorch (`add_`, `div_`, `neg_`, `mul_`) ou argumentos nomeados `out=`. Confirme que `A.data_ptr()` e `B.data_ptr()` permanecem inalterados e que o resultado final coincide com a expressão não local `(A + B) * (-A / 2)`. Explique por que escrever `A[:] = A + B` *não* atenderia à exigência de zero alocações temporárias.

    *Adaptado de Nicolas P. Rougier, [100 numpy exercises](https://github.com/rougier/numpy-100/blob/master/100_Numpy_exercises.md), problema 35.*

<!--en:82846945-->
4. [code] **Composição local.** ● Avalie `(A + B) * (-A / 2)` para dois arrays `float32` de mesma forma `A` e `B` *sem alocar nenhum array intermediário*, usando apenas os operadores compostos locais `+=`, `*=` e `/=`. Confirme que o resultado final coincide com a expressão não local `(A + B) * (-A / 2)`, e explique por que escrever `A[:] = A + B` *não* atenderia à exigência de zero alocações temporárias.

    *Adaptado de Nicolas P. Rougier, [100 numpy exercises](https://github.com/rougier/numpy-100/blob/master/100_Numpy_exercises.md), problema 35.*

<!--en:1c47aae5-->
4. [code] **Composição local.** ● Como tensores comuns do TensorFlow são imutáveis, todo operador aritmético aloca um novo tensor. Envolva dois tensores `float32` de mesma forma `A` e `B` em contêineres `tf.Variable` e calcule `(A + B) * (-A / 2)` de modo que o resultado final fique armazenado dentro de uma das duas variáveis, usando `assign`, `assign_add` e métodos correlatos de variáveis. Liste cada passo de seu cálculo, identifique quais passos ainda alocam um `Tensor` temporário em execução imediata e explique por que a execução imediata não consegue eliminar esses temporários sem compilação de grafo com `@tf.function`.

    *Adaptado de Nicolas P. Rougier, [100 numpy exercises](https://github.com/rougier/numpy-100/blob/master/100_Numpy_exercises.md), problema 35.*

<!--en:75c3d141-->
4. [code] **Composição local e fusão pelo compilador.** ● Como os arrays do JAX são imutáveis, toda operação aritmética imediata aloca um novo array. Escreva `(A + B) * (-A / 2)` dentro de uma função em Python `f(A, B)` e conte quantos arrays intermediários a avaliação imediata cria. Em seguida, compile `f` com `jax.jit(f)` e inspecione o programa HLO gerado via `jax.jit(f).lower(A, B).compile().as_text()` para ver quantos kernels fundidos restam. Compare essa execução compilada com uma implementação mutável local em NumPy que sobrescreve `A`: quais alocações intermediárias imediatas `jax.jit` elimina automaticamente, e quando a função compilada ainda aloca um buffer de saída (a menos que `donate_argnums` seja especificado)?

    *Adaptado de Nicolas P. Rougier, [100 numpy exercises](https://github.com/rougier/numpy-100/blob/master/100_Numpy_exercises.md), problema 35.*

<!--en:3354eba6-->
5. [code] **Laços em Python versus broadcasting.** ● Dados um vetor 1D `a` de $200$ elementos e um vetor 1D `b` de $300$ elementos, queremos calcular a matriz $200 \times 300$ de diferenças absolutas par a par $D$ com elementos $d_{ij} = |a_i - b_j|$.
    1. Calcule $D$ primeiro usando dois laços `for` aninhados em Python, e depois usando uma única subtração com broadcasting após remodelar `a` para `(200, 1)` e `b` para `(1, 300)`. Verifique que ambas as matrizes coincidem numericamente, meça o tempo de relógio de cada método e reporte o fator de aceleração.
    1. Embora o broadcasting evite copiar as entradas `a` e `b`, a matriz de saída $D$ ainda precisa ser materializada na memória. Quantos megabytes $D$ ocupa em `float32` se `a` e `b` contiverem cada um $10{,}000$ elementos? Que lição isso ensina sobre o pico de consumo de memória de operações externas com broadcasting?

<!--en:04aaf7ed-->
[Discussões](https://d2l.discourse.group/t/26)

<!--en:217ad141-->
[Discussões](https://d2l.discourse.group/t/27)

<!--en:effab0b9-->
[Discussões](https://d2l.discourse.group/t/187)

<!--en:0bdbb840-->
[Discussões](https://d2l.discourse.group/t/17966)

<!--en:b99fff1d-->
Tensores como Memória Contígua, Visualizações Geométricas e Computação Paralela<br>**buffers de armazenamento · formas e dtypes · visualizações sem cópia · broadcasting · controle de memória**

<!--en:778c16ef-->
::: {.slide title="Por Que Tensores? De Ponteiros em Python a Kernels Paralelos"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:14675fec-->
- **Escala de lote:** um lote de 256 imagens do Fashion-MNIST ($28 \times 28$) contém $200{,}704$ pixels; redes modernas atualizam bilhões de parâmetros por passo.

<!--en:a173f09f-->
- **Listas do Python (`PyObject*`):** seguir ponteiros de 8 bytes até caixas de 24 bytes espalhadas no heap causa falhas de cache e sobrecusto de laço no interpretador.

<!--en:5d595ca8-->
- **Buffers contíguos de tensores:** valores desempacotados (`uint8`, `float32`, `bfloat16`) ficam lado a lado na RAM/HBM, alimentando um único kernel vetorizado de CPU/GPU + autograd.

<!--en:e0196559-->
::: {.slide title="O Modelo Mental Unificador: Buffer de Armazenamento + Cabeçalho de Metadados"}

<!--en:c5ccffef-->
[Visão de Sistemas]{.kicker}

<!--en:0b79e11b-->
Todo tensor combina um **buffer contíguo 1D de armazenamento** com um pequeno **cabeçalho de metadados** (`shape`, `strides`, `offset`, `dtype`):

<!--en:27b4502e-->
- **Visualizações com strides em $O(1)$** (fatias `X[1:3]`, transposição, broadcasting $s_r = 0$ e `reshape` contíguo onde visualizações são suportadas) criam um novo cabeçalho sobre o *mesmo* buffer.

<!--en:bba10d25-->
- **Alocações em $O(N)$** (`X + Y`, gather, máscara, `cat`) gravam um buffer inteiramente novo.

<!--en:505a1df8-->
::: {.slide title="Eixos, Ordem e Forma"}

<!--en:d710c13a-->
[Geometria]{.kicker}

<!--en:649036ed-->
- A **ordem** é o número de eixos; a **forma** lista o comprimento de cada eixo; o **tamanho** é o produto desses comprimentos:
  - **Escalar 0D `()`** (por exemplo, perda $\mathcal{L}$) $\;\to\;$ **vetor 1D `(d,)`** (viés $\mathbf{b}$) $\;\to\;$ **matriz 2D `(n, d)`** (pesos $\mathbf{W}$).
  - **Lote 4D de imagens `(N, C, H, W)`:** nosso minilote recorrente do Fashion-MNIST `(256, 1, 28, 28)` contém $256 \times 1 \times 28 \times 28 = 200{,}704$ pixels.

<!--en:0239f042-->
::: {.slide title="Criando um Tensor e Inspecionando Seus Metadados"}

<!--en:e0590469-->
[Primeiros Passos]{.kicker}

<!--en:78966a08-->
- `arange(n)` aloca um tensor 1D de $n$ valores sequenciais $[0, 1, \ldots, n-1]$ em um único buffer contíguo.

<!--en:d5a67abd-->
- Ao depurar qualquer modelo, verifique `.shape` (comprimentos dos eixos) e a contagem de elementos (`.numel()` ou `.size`, sempre igual a $\prod_r d_r$).

<!--en:4bb85d14-->
::: {.slide title="Tipos de Dados Controlam Precisão, Faixa Dinâmica e Consumo de Memória"}

<!--en:f7d5e909-->
[Tipos de Dados]{.kicker}

<!--en:839cbf66-->
- **`float32` (4 B):** padrão para pesos principais, gradientes e reduções de perda ($4\text{ GB} / 10^9$ parâmetros).

<!--en:2b63bbe6-->
- **`bfloat16` (2 B):** mantém o expoente de 8 bits de `float32` (**mesma faixa dinâmica**, evitando transbordamento) enquanto reduz pela metade o tráfego na HBM em multiplicações matriciais nos Tensor Cores.

<!--en:95e43866-->
- **`uint8` (1 B) e `int64` (8 B):** pixels brutos compactos de imagem ($0\ldots 255$) e índices exatos de classes/tokens.

<!--en:c2465420-->
::: {.slide title="Construção Determinística vs. Inicialização Aleatória de Pesos"}

<!--en:1580e77b-->
[Inicialização]{.kicker}

<!--en:991cb1e8-->
- **Constantes e literais:** `zeros` e `ones` alocam buffers fixos para vieses, máscaras de preenchimento e acumuladores; listas do Python constroem pequenas tabelas de consulta.

<!--en:a87d0f07-->
- **Por que os pesos devem ser aleatórios:** se todos os neurônios de uma camada começassem com pesos idênticos, todos calculariam exatamente a mesma ativação e receberiam exatamente o mesmo gradiente. Amostrar de $\mathcal{N}(0, 1)$ (`randn`) quebra a simetria.

<!--en:b4a8e734-->
::: {.slide title="Aleatoriedade Reprodutível: Sementes e Estado do PRNG" except="jax"}

<!--en:0101bb1c-->
[Reprodutibilidade]{.kicker}

<!--en:f9f8aa19-->
- O treinamento usa aleatoriedade em toda parte: inicialização de pesos, embaralhamento de minilotes, máscaras de dropout e aumento de dados.

<!--en:f73a242e-->
- Geradores de números pseudoaleatórios (PRNGs) são máquinas de estados determinísticas: reiniciar a **semente** reproduz a sequência exata de sorteios para experimentos repetíveis.

<!--en:3122909d-->
- **Estado global:** o framework avança um gerador com estado a cada sorteio, de modo que uma semente fixa toda a sequência subsequente.

<!--en:4a47b9ac-->
::: {.slide title="Aleatoriedade Reprodutível: Sementes e Estado do PRNG" only="jax"}

<!--en:0101bb1c-2-->
[Reprodutibilidade]{.kicker}

<!--en:f9f8aa19-2-->
- O treinamento usa aleatoriedade em toda parte: inicialização de pesos, embaralhamento de minilotes, máscaras de dropout e aumento de dados.

<!--en:f73a242e-2-->
- Geradores de números pseudoaleatórios (PRNGs) são máquinas de estados determinísticas: reiniciar a **semente** reproduz a sequência exata de sorteios para experimentos repetíveis.

<!--en:0a430843-->
- **Estado explícito:** o JAX divide uma `PRNGKey` explícita em vez de avançar um gerador global, mantendo puro o código paralelo sob JIT.

<!--en:7bd087ed-->
::: {.slide title="Remodelar Reinterpreta os Eixos em Ordem por Linhas"}

<!--en:ceb57638-->
[Remodelação]{.kicker}

<!--en:6b7323fd-->
- `x.reshape(3, 4)` substitui a forma `(12,)` por `(3, 4)` sem mover os 12 elementos (**ordem por linhas**: passo de coluna $1$, passo de linha $4$).

<!--en:3e65fa0e-->
- Em tensores mutáveis contíguos, `reshape` atualiza apenas os metadados de forma/stride em tempo $O(1)$ (alocando cópia apenas quando os strides não são contíguos ou quando o backend copia).

<!--en:bdd8106a-->
::: {.slide title="Inferência Automática de Dimensão (-1) e Eixos Unitários"}

<!--en:d6fe8036-->
[Remodelando em Pipelines]{.kicker}

<!--en:89bad67a-->
- **Achatando com `-1`:** `images.reshape(256, -1)` infere o comprimento da linha $\textrm{size}/256 = 784$; `reshape(-1, 784)` infere em vez disso o tamanho do lote, sobrevivendo portanto a um lote final menor.

<!--en:7f97f90a-->
- **Eixos unitários (`None` / `squeeze`):** `None` insere um eixo de comprimento 1 para loteamento ou broadcasting; `squeeze` descarta eixos de comprimento 1.

<!--en:f77a7fcb-->
::: {.slide title="Indexação vs. Fatiamento: Redução de Ordem vs. Preservação de Ordem"}

<!--en:ba434d5c-->
[Seleção de Subconjuntos]{.kicker}

<!--en:ed229995-->
- **Indexação inteira colapsa um eixo** (a ordem cai em 1): `X[-1]` retorna a última linha como um vetor 1D `(4,)`; `images[0]` retorna uma imagem `(1, 28, 28)`.

<!--en:e04a7045-->
- **Fatiamento (`start:stop`) preserva o eixo** (a ordem permanece inalterada): `X[1:3]` retorna as linhas 1 e 2 como uma visualização matricial `(2, 4)`; `images[:32]` seleciona um sublote de 32 imagens.

<!--en:0dfef9e5-->
::: {.slide title="Teste de Conceitos: Prevendo Formas e Visualizações sem Cópia"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:68661989-->
Dado `images` de forma `(256, 1, 28, 28)`, preveja a forma de saída e o comportamento de memória de cada expressão:

<!--en:ed758382-->
1. `images[5]` versus `images[5:6]`

<!--en:d73dba95-->
3. `images.reshape(256, -1)` versus `images.reshape(-1, 784)` em um lote final de época com 100 imagens `(100, 1, 28, 28)`

<!--en:557b98b6-->
**Respostas:**

<!--en:e6c6443f-->
1. `images[5]` tem forma **`(1, 28, 28)`** (eixo 0 removido); `images[5:6]` tem forma **`(1, 1, 28, 28)`** (eixo 0 mantido com comprimento 1). Ambas são visualizações sem cópia em $O(1)$.

<!--en:d23bfc02-->
2. **`(64, 1, 14, 14)`**: seleciona 64 imagens e uma a cada duas linhas/colunas dobrando os strides espaciais, continuando a ser uma fatia com strides.

<!--en:3e40284d-->
3. `reshape(256, -1)` **levanta um erro** ($100 \times 784$ não é divisível por 256); `reshape(-1, 784)` infere com segurança **`(100, 784)`**.

<!--en:8232a43c-->
::: {.slide title="Coleta por Índices Inteiros e Máscaras Booleanas no Aprendizado de Máquina"}

<!--en:cd8888c4-->
[Indexação Seletiva]{.kicker}

<!--en:e50cf724-->
- **Coleta inteira:** pareia índices de linha e coluna — usada na entropia cruzada para extrair a pontuação da classe verdadeira por exemplo.

<!--en:be526d20-->
- **Máscara vs. `where`:** a máscara colapsa as ocorrências em um **vetor 1D**, ao passo que `where(mask, X, 0)` preserva a forma 2D para ReLU e máscaras de atenção.

<!--en:be62489c-->
::: {.slide title="Visualizações e Mutabilidade: Escrevendo Através de um Tensor Remodelado" only="pytorch"}

<!--en:d1c95dc0-->
[Visualizações e Mutação]{.kicker}

<!--en:5a15ccae-->
- Como `X = x.reshape(3, 4)` é uma **visualização** que compartilha o buffer de armazenamento de `x`, `X[1, 2] = 17` grava localmente no deslocamento $1 \times 4 + 2 = 6$, alterando também `x[6]` para `17`.

<!--en:fb7c25e6-->
::: {.slide title="Atribuição Local em Tensores Mutáveis" only="mxnet"}

<!--en:d1c95dc0-2-->
[Visualizações e Mutação]{.kicker}

<!--en:a8143282-->
- Indexar à esquerda de `=` sobrescreve elementos dentro do buffer de armazenamento de `X` (`X[1, 2] = 17`, `X[:2, :] = 12`). No MXNet, `reshape` copia o buffer, de modo que `x` permanece inalterado.

<!--en:53369b52-->
::: {.slide title="Pureza Funcional: Arrays Imutáveis e .at[].set() no JAX" only="jax"}

<!--en:d1c95dc0-3-->
[Visualizações e Mutação]{.kicker}

<!--en:41758b1c-->
- Os arrays do JAX são **imutáveis** para que o XLA possa fundir e diferenciar funções puras com segurança. As atualizações usam `X.at[1, 2].set(17)` e `X.at[:2, :].set(12)` (compiladas em reutilização local do buffer dentro de `@jax.jit`).

<!--en:52115b36-->
::: {.slide title="Tensores Imutáveis vs. Estado Mutável em tf.Variable" only="tensorflow"}

<!--en:d1c95dc0-4-->
[Visualizações e Mutação]{.kicker}

<!--en:152e6e79-->
- No TensorFlow, os valores `tf.Tensor` são **imutáveis**, ao passo que os parâmetros treináveis residem em contêineres mutáveis **`tf.Variable`** atualizados localmente via `.assign(...)`.

<!--en:8ab2a5ef-->
::: {.slide title="Operações Vetorizadas Elemento a Elemento e Promoção de Tipo" except="tensorflow"}

<!--en:4823693b-->
[Computação Elemento a Elemento]{.kicker}

<!--en:7fbbfad7-->
- Operadores escalares (`+`, `-`, `*`, `/`, `**`, `exp`) aplicam-se elemento a elemento: $c_i = f(x_i, y_i)$. Observe que `x * y` é o **produto de Hadamard** $\mathbf{x} \odot \mathbf{y}$, e não um produto matricial.

<!--en:286a156e-->
- **Promoção de tipo:** dividir os pixels `uint8` de `images` por `255` promove a saída para `float32` em $[0, 1]$ ($0.8\text{ MB}$), pronta para o cálculo de gradientes.

<!--en:74d3ac75-->
::: {.slide title="Operações Vetorizadas Elemento a Elemento e Promoção de Tipo" only="tensorflow"}

<!--en:4823693b-2-->
[Computação Elemento a Elemento]{.kicker}

<!--en:7fbbfad7-2-->
- Operadores escalares (`+`, `-`, `*`, `/`, `**`, `exp`) aplicam-se elemento a elemento: $c_i = f(x_i, y_i)$. Observe que `x * y` é o **produto de Hadamard** $\mathbf{x} \odot \mathbf{y}$, e não um produto matricial.

<!--en:947549d3-->
::: {.slide title="Operações Vetorizadas Elemento a Elemento e Promoção de Tipo (cont.)" only="tensorflow"}

<!--en:4823693b-3-->
[Computação Elemento a Elemento]{.kicker}

<!--en:286a156e-2-->
- **Promoção de tipo:** dividir os pixels `uint8` de `images` por `255` promove a saída para `float32` em $[0, 1]$ ($0.8\text{ MB}$), pronta para o cálculo de gradientes.

<!--en:0324c883-->
::: {.slide title="Comparações Booleanas e Reduções por Eixo"}

<!--en:e2594c05-->
[Comparações e Reduções]{.kicker}

<!--en:7e7d5d4b-->
- **Comparações elemento a elemento** (`x == y`, `x < y`, `x >= y`) retornam um tensor de máscara booleana exatamente com a mesma forma.

<!--en:c3244691-->
- **Reduções** (`sum`, `mean`, `max`) agregam ao longo de um ou de todos os eixos; reduzir todos os eixos produz um **tensor escalar 0D** `()`.

<!--en:cb3e043e-->
- **Acurácia do lote em uma chamada:** como `True` conta como `1` e `False` como `0`, `(predictions == labels).sum()` conta as previsões corretas sem laços.

<!--en:0d66d82d-->
::: {.slide title="Broadcasting: Replicação Virtual sem Copiar Memória"}

<!--en:f09f2998-->
[Broadcasting]{.kicker}

<!--en:59a838df-->
Quando duas formas diferem, o **broadcasting** alinha e expande virtualmente eixos de comprimento 1 em duas etapas:

<!--en:ae8e9fd0-->
1. **Alinhar as formas pela direita** e prefixar eixos de comprimento `1` ao tensor de menor ordem: `(3, 4)` e `(4,)` alinham-se como `(3, 4)` e `(1, 4)`.

<!--en:f9ea115e-->
2. **Coincidir ou esticar:** em cada eixo, os comprimentos devem coincidir ou um deles deve valer `1`.

<!--en:d681743b-->
**Truque sem cópia:** esticar um eixo de comprimento 1 até o comprimento $n$ define seu **stride como `0`**, de modo que o kernel lê o mesmo endereço de memória $n$ vezes sem copiar dados.

<!--en:7233882f-->
::: {.slide title="Quando o Broadcasting Falha e Quando Cria Bugs Silenciosos"}

<!--en:bafd8aa9-->
[Armadilhas do Broadcasting]{.kicker}

<!--en:501f4648-->
- **Erro explícito (`(3, 2)` + `(2, 3)`):** os eixos finais $2 \neq 3$ não coincidem nem valem `1`.

<!--en:ce8e1df9-->
- **Bug silencioso (`(B, 1)` − `(B,)` $\to$ `(B, B)`):** o alinhamento pela direita trata `y: (B,)` como `(1, B)`, transformando `y_hat - y` em todas as $B^2$ diferenças par a par.

<!--en:3e6228b0-->
::: {.slide title="Unindo Tensores: Concatenação vs. Empilhamento"}

<!--en:0fc2794e-->
[Combinando Tensores]{.kicker}

<!--en:fb823954-->
- **`concatenate` / `cat` une em um eixo *existente* do tensor** (ordem inalterada):
  - `axis=0` empilha linhas: $(3, 4) + (3, 4) \to (6, 4)$ (mesclando lotes).
  - `axis=1` une colunas: $(3, 4) + (3, 4) \to (3, 8)$ (fundindo características).

<!--en:6017a4db-->
- **`stack` cria um *novo* eixo** (ordem $+1$): empilhar duas matrizes $(3, 4)$ produz $(2, 3, 4)$ em `axis=0` ou $(3, 4, 2)$ em `axis=2`.

<!--en:64e7e7df-->
::: {.slide title="Controlando a Alocação de Memória: Reatribuição vs. Atualizações Locais" except="jax,tensorflow"}

<!--en:19590d36-->
[Eficiência de Memória]{.kicker}

<!--en:76991d5c-->
- **Reatribuição (`Y = Y + X`):** avalia `Y + X` em um **novo buffer** e reassocia `Y` (`id(Y)` muda; custa $4\text{ GB}$ por temporário em $10^9$ parâmetros `float32`).

<!--en:f841321d-->
- **Atualização local (`Z[:] = X + Y` ou `X += Y`):** grava diretamente no buffer existente (`id` inalterado). Use em passos do otimizador, nunca sobre ativações necessárias para os gradientes reversos.

<!--en:071fb042-->
::: {.slide title="Controlando a Alocação de Memória: Variáveis vs. Tensores Imutáveis" only="tensorflow"}

<!--en:19590d36-2-->
[Eficiência de Memória]{.kicker}

<!--en:d8d48069-->
- **`tf.Tensor` imutável (`Y = Y + X` ou `X += Y`):** aloca um novo buffer e reassocia o nome em Python (`id` muda).

<!--en:a24d3272-->
- **`tf.Variable` mutável (`Z.assign(X + Y)`):** atualiza localmente os buffers de parâmetros treináveis sem alocar uma segunda cópia.

<!--en:c2b4ad60-->
::: {.slide title="Controlando a Alocação de Memória: Arrays Imutáveis e Reutilização de Buffers no XLA" only="jax"}

<!--en:19590d36-3-->
[Eficiência de Memória]{.kicker}

<!--en:b0429661-->
- Em Python imediato, `Y = Y + X` e `X += Y` alocam ambos um novo array do JAX e reassociam o nome (`id` muda).

<!--en:eb305b4f-->
- Dentro de **`@jax.jit`**, o compilador XLA funde operações e **doa/reutiliza buffers de entrada** automaticamente assim que os valores antigos deixam de estar ativos.

<!--en:70aaa0df-->
::: {.slide title="Interoperabilidade sem Cópia com NumPy e Escalares do Python" only="pytorch"}

<!--en:401c0022-->
[Ponte com o Ecossistema]{.kicker}

<!--en:a0f317d9-->
- **Buffer compartilhado na CPU (`X.numpy()` / `torch.from_numpy(A)`):** compartilha o mesmo buffer contíguo de RAM (**zero cópia**), de modo que alterar `A` altera `X` e `B`.

<!--en:d54609f6-->
- **Extração de escalar (`.item()`, `float()`):** converte um tensor de 1 elemento em um número do Python (aciona barreira de sincronização GPU–CPU, portanto registre periodicamente).

<!--en:16897b32-->
::: {.slide title="Cruzando a Fronteira Framework–NumPy e Extraindo Escalares" only="mxnet,tensorflow"}

<!--en:401c0022-2-->
[Ponte com o Ecossistema]{.kicker}

<!--en:064f5956-->
- **Convertendo para NumPy (`X.asnumpy()` / `X.numpy()`):** copia o buffer para um `ndarray` independente do NumPy para gráficos, pandas ou SciPy (alterar `A` deixa `X` e `B` inalterados).

<!--en:0d9ad65e-->
- **Extração de escalar (`.item()`, `float()`, `int()`):** extrai um tensor de 1 elemento para um escalar do Python (aguarda a conclusão dos kernels enfileirados na GPU).

<!--en:ab9b3cc5-->
::: {.slide title="Visualizações NumPy Somente de Leitura sem Cópia e Extração de Escalares no JAX" only="jax"}

<!--en:401c0022-3-->
[Ponte com o Ecossistema]{.kicker}

<!--en:5dedeced-->
- **`jax.device_get(X)` / `np.asarray(X)`:** converte um array do JAX em um `ndarray` do NumPy. Na CPU pode compartilhar memória, razão pela qual o JAX marca a visualização do NumPy como **somente de leitura** para preservar a imutabilidade.

<!--en:95f44065-->
- **Extração de escalar (`.item()`, `float()`, `int()`):** extrai um array de 1 elemento para um número do Python (sincronizando host e dispositivo).

<!--en:a3bc587f-->
::: {.slide title="Resumo: Visualizações de Metadados vs. Alocações de Memória"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:821bd817-->
| Operação | Exemplo | Forma de saída | Comportamento de memória | Papel principal em aprendizado profundo |

<!--en:d027a570-->
| **Remodelar / achatar** | `images.reshape(-1, 784)` | `(256, 784)` | **Visualização** ($O(1)$ se contíguo) ou cópia | Conectar tensores espaciais 4D a camadas lineares 2D |

<!--en:e68a7ecb-->
| **Fatia / stride** | `images[:32]`, `X[1:3]` | `(32, 1, 28, 28)` | **Visualização sem cópia** ($O(1)$) | Microlotes, recorte espacial, subamostragem com stride |

<!--en:52cb6a1e-->
| **Broadcasting** | `X + b` (`(3, 4) + (4,)`) | `(3, 4)` | **Stride virtual $= 0$** | Vieses por canal, normalização em lote |

<!--en:3a95cfc1-->
| **Gather / máscara** | `X[rows, cols]`, `X[mask]` | `(3,)`, `(k,)` | **Novo buffer** (cópia $O(k)$) | Log-probabilidades-alvo na entropia cruzada, filtragem |

<!--en:e4936183-->
| **Concatenar / empilhar** | `cat([X, Y], 0)`, `stack` | `(6, 4)`, `(2, 3, 4)` | **Novo buffer** (cópia $O(N)$) | Fusão de características (`axis=1`), montagem de minilotes |

<!--en:32b5a32e-->
| **Atualização local** | `X += Y`, `Z[:] = X + Y` | Inalterada | **Reutiliza o buffer** | Passos de parâmetros do otimizador ($W \leftarrow W - \eta \nabla \mathcal{L}$) |
