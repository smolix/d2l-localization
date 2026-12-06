<!--en:e2043a49-->
# Formatos Numéricos

<!--en:ccc19a83-->
Todos os tensores em nossos modelos até agora usaram ponto flutuante de 32 bits (fp32), sem questionar se redes neurais realmente precisam de tantos bits. Cortar a largura de bits pela metade traz ganhos imediatos tanto em memória quanto em vazão: o modelo de 8 bilhões de parâmetros usado ao longo deste capítulo ocupa 32 GB para seus pesos em precisão de 32 bits, mas apenas 16 GB em 16 bits, e GPUs modernas executam multiplicações de matrizes em 16 bits pelo menos duas vezes mais rápido do que em 32 bits. Podemos treinar em 16 bits e ainda obter o mesmo modelo?

<!--en:389dab82-->
Não de forma ingênua. Formatos de dezesseis bits são visivelmente mais grosseiros, abrindo espaço para dois modos de falha silenciosos que não geram erro em tempo de execução. Em fp16, $300^2$ já sofre estouro (overflow) para `inf`, inundando o treinamento com valores `inf` e NaN. Em bf16, somar $0.001$ a um peso igual a $1$ arredonda de volta exatamente para $1$, estagnando silenciosamente o aprendizado mesmo enquanto os gradientes parecem saudáveis.

<!--en:facb2fdc-->
Esta seção mostra como treinar de forma confiável em 16 bits evitando ambas as armadilhas. Todo tensor carrega um *dtype* (seu formato numérico), e cada formato equilibra *faixa dinâmica* (quão grandes ou pequenos podem ser os números representáveis) contra *precisão* (quão finamente espaçados ficam os números adjacentes). O *treinamento em precisão mista* mantém uma cópia mestra em fp32 dos pesos para que atualizações minúsculas de gradiente se acumulem fielmente, enquanto executa as multiplicações de matrizes custosas e armazena as ativações em 16 bits, combinado com *escalonamento de perda* ao usar fp16 para que pequenos gradientes não sofram subfluxo (underflow) para zero. Enquanto na :numref:`sec_parameters` contamos bytes por parâmetro, aqui controlamos bytes por número. A segunda subseção (promoção de dtype e conversão de modelos) é material prático de referência que você pode ler rapidamente. Todos os exemplos rodam em CPU ou GPU; ganhos reais de velocidade em 16 bits exigem unidades matriciais de GPU, que medimos na :numref:`sec_use_gpu`.

<!--en:a88f1a64-->
## Formatos de Ponto Flutuante

<!--en:86cc19a8-->
### Faixa Dinâmica e Precisão

<!--en:cadfff4a-->
Simplesmente elevar 300 ao quadrado em ambos os formatos de 16 bits revela as duas maneiras distintas pelas quais a baixa precisão pode causar problemas (300 dificilmente é um valor exótico dentro de uma rede neural, em que um logit não normalizado ou uma soma intermediária de variância pode facilmente atingir essa ordem):

<!--en:1b3a70ab-->
O MXNet suporta bf16 apenas parcialmente e não pode treinar pesos em bf16; por isso, aqui trabalhamos em fp16 e elevamos 300 ao quadrado apenas em fp16. Em bf16, o resultado seria 90 112.

<!--en:03799ea0-->
Em fp16 (*meia precisão*, half precision), $300^2$ estoura diretamente para `inf` porque seu maior valor finito é apenas 65 504. Em bf16 (*brain floating point*), o resultado permanece finito (90 112 em vez de 90 000), mas já incorre em erro de arredondamento no terceiro dígito significativo. Ambos os formatos cabem em 16 bits; eles apenas particionam esses bits de maneira diferente. Qualquer número normal em ponto flutuante armazena um bit de sinal $s$, um expoente $e$ e uma mantissa de $t$ bits que codifica uma fração $f \in [0, 1)$, representando

<!--en:1bde83c0-->
Os bits de expoente governam a faixa dinâmica (as maiores e menores magnitudes $|x|$ que o formato pode representar), enquanto os bits de mantissa governam a precisão relativa: números adjacentes entre $1$ e $2$ ficam separados por $2^{-t}$, e entre $2^e$ e $2^{e+1}$ ficam separados por $2^{e-t}$, mantendo espaçamento relativo uniforme em todas as escalas. Os três formatos com os quais trabalhamos alocam seus bits da seguinte maneira:

<!--en:1aa87e21-->
| formato | sinal | expoente | mantissa |

<!--en:c0692661-->
| fp32   | 1    | 8        | 23       |

<!--en:43191e09-->
| bf16   | 1    | 8        | 7        |

<!--en:3201724b-->
| fp16   | 1    | 5        | 10       |

<!--en:d29aceba-->
Observe imediatamente a contrapartida. O bf16 preserva todos os 8 bits de expoente do fp32 enquanto reduz a mantissa para 7 bits, entregando toda a faixa dinâmica do fp32 com resolução mais grosseira. O fp16 faz o oposto, retendo 10 bits de mantissa, mas apenas 5 bits de expoente: passos locais mais finos, faixa muito mais estreita. Podemos conferir ambas as saídas acima à mão: com 5 bits de expoente, $e$ abrange $[-14, 15]$, limitando o fp16 a $2^{15}(2 - 2^{-10}) = 65504$. Com 7 bits de mantissa, os valores em bf16 entre $2^{16}$ e $2^{17}$ são espaçados por $2^9 = 512$, de modo que 90 000 cai entre $175 \cdot 512 = 89600$ e $176 \cdot 512 = 90112$ e arredonda para o valor mais próximo, 90 112.

<!--en:149abb7b-->
A :numref:`fig_bg_float-formats` visualiza esses orçamentos de bits lado a lado (veja a :numref:`sec_mdl-numerical-stability-conditioning` para um tratamento mais aprofundado da aritmética de ponto flutuante IEEE).

<!--en:69f19240-->
![Disposições de bits dos formatos da tabela, alinhadas pelo bit de sinal, de modo que uma barra mais longa significa mais bits: o bf16 mantém o expoente de 8 bits do fp32, e o fp16 e o bf16 dividem os mesmos 16 bits em direções opostas.](../img/bg-float-formats.svg)

<!--en:0b37d631-->
Podemos consultar os limites numéricos exatos de cada formato via `finfo`, concentrando-nos em três campos: `max` (maior valor finito), `tiny` (menor valor positivo *normal*) e `eps` (o espaçamento $2^{-t}$ logo acima de 1). Abaixo de `tiny`, em que o expoente atinge seu piso, o formato degrada suavemente por meio de números *subnormais* uniformemente espaçados até zero: em fp16, eles são múltiplos de $2^{-24}$, de modo que um valor próximo de $3 \times 10^{-5}$ ainda preserva 9 bits significativos, enquanto um próximo de $10^{-7}$ retém apenas um único bit.

<!--en:8f3901aa-->
`mnp.finfo` chama o menor valor normal de `smallest_normal` em vez de `tiny`. Para o bf16, que a célula omite, os três números são `max` $3.39 \times 10^{38}$, `tiny` $1.18 \times 10^{-38}$ e `eps` $2^{-7} \approx 0.0078$.

<!--en:b1df3d91-->
O TensorFlow não tem um `finfo` próprio para bf16. Os números vêm de `ml_dtypes`, o pequeno pacote que define o tipo bf16 usado pelo TensorFlow.

<!--en:41b1e754-->
Como o bf16 compartilha o expoente de 8 bits do fp32, ele iguala o `tiny` do fp32 e quase iguala seu `max`, enquanto seu `eps` de $0.0078$ fornece de dois a três dígitos decimais de precisão. O fp16 resolve de três a quatro dígitos decimais, mas estoura acima de 65 504, entra nos subnormais abaixo de $6.1 \times 10^{-5}$ e não consegue representar nenhum valor positivo abaixo de $2^{-24} \approx 6.0 \times 10^{-8}$. Qual limitação prejudica mais o aprendizado profundo? Ativações e gradientes rotineiramente abrangem muitas ordens de grandeza; ficar sem faixa dinâmica transforma números catastroficamente em `inf` ou zero, ao passo que uma precisão ligeiramente mais grosseira apenas introduz um leve ruído de arredondamento. É por isso que o bf16 se tornou o formato padrão de treinamento em 16 bits em hardware moderno, deixando o fp16 principalmente para GPUs mais antigas e para inferência.

<!--en:b1be5b05-->
### Arredondamento de Pequenas Atualizações

<!--en:89914b9b-->
Em compensação, o espaçamento grosseiro do bf16 *realmente* prejudica durante as atualizações de parâmetros. Um único passo de descida de gradiente desloca um peso por $\eta g$, frequentemente $10^{-3}$ ou menos da magnitude do peso. Sob o arredondamento para o mais próximo, qualquer passo menor que metade do espaçamento local desaparece por completo. Abaixo, somamos $10^{-3}$ e $10^{-4}$ a um peso igual a $1$ em cada formato:

<!--en:a6e8a227-->
Para o bf16, que a célula omite, ambas as somas resultam em `1.0000000`.

<!--en:cfd77475-->
Em fp32, ambos os incrementos são registrados de forma limpa. Em bf16, cujo espaçamento perto de 1 é $2^{-7} \approx 0.0078$, ambos arredondam de volta para 1, deixando o peso completamente congelado. Em fp16 (espaçamento $2^{-10} \approx 0.00098$), o passo de $10^{-3}$ sobrevive (arredondado para um passo da grade), enquanto $10^{-4}$ desaparece. A :numref:`fig_bg_update-swamping` desenha ambas as grades na mesma escala: uma atualização só é registrada se levar o peso além de metade de um espaçamento da grade. Armazenar pesos diretamente em 16 bits pode, portanto, estagnar a otimização mesmo quando cada gradiente é exato, razão pela qual o treinamento mantém pesos mestres em fp32.

<!--en:4b821142-->
![A grade de bf16 (acima) e a grade de fp16 (abaixo) perto de um peso igual a 1, desenhadas na mesma escala. Um intervalo sombreado contém os valores que arredondam de volta para 1; ele se estende por metade de um espaçamento de grade para cada lado, e o espaçamento abaixo de 1 é metade do espaçamento acima dele. Em bf16, a atualização $1 + 10^{-3}$ cai dentro do intervalo e é perdida. Em fp16, ela cai fora e arredonda para o próximo ponto da grade, $1 + 2^{-10}$.](../img/bg-update-swamping.svg)

<!--en:5ed0c3f8-->
## Promoção de Dtype e Conversão de Modelos

<!--en:e2b34395-->
### Promoção

<!--en:c3d1eb2d-->
Qual dtype resulta quando uma expressão combina operandos incompatíveis? Testamos somar um tensor fp16 a um tensor fp32, a um ponto flutuante do Python e a um tensor inteiro:

<!--en:631308e1-->
Combinar dois tensores de ponto flutuante promove o resultado para o formato mais amplo (e fp16 + bf16 promove para fp32), de modo que um único tensor fp32 perdido promove silenciosamente toda uma computação subsequente de 16 bits para fp32. Literais de ponto flutuante do Python e tensores inteiros não promovem tensores de ponto flutuante.

<!--en:1653e4aa-->
O TensorFlow nunca faz promoção automática entre dtypes de tensores: combinar fp16 e fp32 gera `InvalidArgumentError`, a menos que sejam convertidos explicitamente com `tf.cast`.

<!--en:cb7a9569-->
### Convertendo um Modelo

<!--en:67db367f-->
Como parâmetros são apenas tensores, podemos converter um modelo inteiro para 16 bits. Ao longo desta seção, usamos nosso MLP para o Fashion-MNIST da :numref:`sec_mlp-implementation`: 784 entradas, uma camada oculta ReLU de 256 unidades e 10 saídas, com pesos $\mathcal{N}(0, 0.01^2)$ e vieses nulos (203 530 parâmetros ocupando 814 120 bytes em fp32).

<!--en:78dbf419-->
`net.cast('float16')` converte todos os parâmetros na árvore de blocos; as entradas devem ser convertidas de forma correspondente.

<!--en:b5cae599-->
`net.to(dtype)` (ou `net.bfloat16()`) converte todos os parâmetros e buffers; as camadas rejeitam entradas cujo dtype não coincida com o de seus pesos.

<!--en:746729d6-->
Passar `dtype='bfloat16'` na construção define tanto `variable_dtype` quanto `compute_dtype` em cada camada do Keras, convertendo automaticamente as entradas na chamada.

<!--en:0ffd0454-->
As camadas do Flax NNX separam o armazenamento (`param_dtype`, padrão fp32) da computação (`dtype`). Mapear `.astype(jnp.bfloat16)` sobre `nnx.Param` converte os pesos armazenados.

<!--en:2712a7d2-->
A conversão reduz pela metade a memória de parâmetros imediatamente, embora os frameworks difiram quanto a um modelo de 16 bits converter automaticamente uma entrada em fp32 ou rejeitar a incompatibilidade de dtype.

<!--en:1e386f60-->
Para *inferência*, converter um modelo treinado para 16 bits reduz imediatamente pela metade o espaço ocupado pelos pesos (desde que se verifique que a acurácia na tarefa se mantém). Para *treinamento*, porém, pesos puros em 16 bits caem diretamente na armadilha de arredondamento de pequenas atualizações que acabamos de ver, como confirmamos empiricamente a seguir.

<!--en:cc92e612-->
## Treinamento em Precisão Mista

<!--en:edcc5a6f-->
### Pesos Mestres e Computação em 16 Bits

<!--en:b73cffcb-->
Parecemos enfrentar um dilema: atualizações confiáveis de pesos exigem armazenamento em 32 bits, mas os ganhos de velocidade em hardware vêm da aritmética em 16 bits. O *treinamento em precisão mista* :cite:`Micikevicius.Narang.Alben.ea.2018` resolve essa tensão desacoplando o armazenamento de parâmetros da computação. Mantemos *pesos mestres* em fp32 para que cada pequena atualização se acumule de forma limpa, convertemo-los para 16 bits nas multiplicações de matrizes intensivas em computação e nas ativações das passagens direta e reversa, e mantemos reduções sensíveis, como a perda, em fp32. A :numref:`fig_bg_amp-loop` resume um único passo de treinamento.

<!--en:5dd1d066-->
![Um passo do treinamento em precisão mista: os pesos mestres em fp32 são convertidos para bf16 na passagem direta, que produz ativações em bf16; a perda é calculada em fp32; a passagem reversa produz gradientes, e o otimizador os aplica aos pesos mestres em fp32. Com fp16, a perda também é ampliada antes da passagem reversa e os gradientes são reduzidos de volta antes da atualização.](../img/bg-amp-loop.svg)

<!--en:b02a9f42-->
Convertemos a rede para fp16 (`net.cast('float16')`) e passamos `multi_precision=True` ao otimizador para que ele mantenha pesos mestres em fp32 internamente.

<!--en:d7722fe6-->
`torch.autocast` deixa os parâmetros em fp32 e converte automaticamente operações elegíveis (multiplicações de matrizes, convoluções) para 16 bits, mantendo reduções e perdas em fp32.

<!--en:26e4ff12-->
Construir um modelo sob a política global `'mixed_bfloat16'` atribui a cada camada `variable_dtype` em fp32 e `compute_dtype` em bf16.

<!--en:36fb72b5-->
Construir camadas do NNX com `dtype=jnp.bfloat16` (deixando `param_dtype` em seu padrão fp32) armazena pesos mestres em fp32 e calcula as passagens diretas em bf16.

<!--en:14102884-->
### Treinando em fp32 e em 16 Bits

<!--en:2e2724c9-->
Quanto a aritmética de 16 bits afeta a otimização e o que dá errado quando descartamos a cópia mestra em fp32? Abaixo, treinamos nosso MLP três vezes com o SGD simples em minilotes do Fashion-MNIST de 256 imagens: fp32 completo, pesos puros em bf16 (sem cópia mestra em fp32) e precisão mista. Todas as três execuções partem de pesos aleatórios idênticos e consomem exatamente os mesmos minilotes na mesma ordem.

<!--en:0f6313cc-->
Observe a taxa de aprendizado: definimos $\eta = 0.01$ (um décimo da taxa usada na :numref:`sec_mlp-implementation`) e executamos por 1000 passos (cerca de quatro épocas). Nossa análise de arredondamento explica por que $\eta$ importa de forma tão dramática: uma atualização $\eta g$ desaparece sempre que cai abaixo de metade do espaçamento local da grade de bf16, de modo que uma taxa de aprendizado menor perde mais atualizações. Uma taxa pequena não é um cenário artificial. Todo treinamento real chega a uma depois que sua taxa de aprendizado decai. Pouco antes do treinamento, mediremos quanto se perde em cada uma das duas taxas.

<!--en:15c4aa5e-->
Com os minilotes de treinamento e uma fatia de validação de 1024 imagens pré-carregados em memória, `train` executa $1{,}000$ passos de SGD com $\eta = 0.01$ e retorna as perdas por passo junto com a acurácia final de validação:

<!--en:630d971c-->
Um detalhe de implementação em `train` constitui um bom hábito de sistemas independentemente da precisão: mantemos os tensores de perda por passo no dispositivo durante o laço e os convertemos para pontos flutuantes do Python uma única vez ao final, evitando uma parada de sincronização CPU–GPU a cada passo (veja a :numref:`sec_use_gpu`).

<!--en:826ab51d-->
Como o MXNet não pode treinar pesos em bf16 diretamente, `bf16_round` arredonda os pesos em fp32 para a mantissa de 7 bits do bf16 após cada passo, enquanto a execução em precisão mista usa fp16 com `multi_precision=True`.

<!--en:3c56a48e-->
Antes de treinar, verificamos o argumento de arredondamento no primeiro minilote. Das atualizações não nulas da primeira camada $\eta g$ na inicialização, que fração o armazenamento em bf16 descartaria por arredondamento em $\eta = 0.01$ e em $\eta = 0.1$, e que parcela da magnitude total de atualização as atualizações perdidas carregam?

<!--en:e3227b36-->
Em $\eta = 0.01$, cerca de nove em cada dez atualizações são descartadas por arredondamento, e elas carregam cerca de quatro quintos da magnitude total de atualização (a “massa” impressa na saída): a maior parte do passo de gradiente nunca chega aos pesos. Em $\eta = 0.1$, cerca de metade das atualizações ainda se perde, mas são as pequenas e carregam apenas cerca de 15% da magnitude. A maior parte do passo é então aplicada, e a falha permanece oculta até que a taxa de aprendizado decaia. Agora treinamos todas as três variantes em $\eta = 0.01$.

<!--en:a0e135f0-->
As curvas de perda em fp32 e em precisão mista ficam praticamente sobrepostas, com acurácias de validação coincidindo dentro de cerca de um ponto percentual. Pesos puros em bf16, em contrapartida, ficam para trás já nos primeiros cem passos: após 1000 passos, sua perda alcançou apenas cerca de 1.15 contra 0.85, e a acurácia de validação fica atrás em cerca de 64% contra 68%. Exatamente como nosso experimento escalar previu, armazenar os pesos diretamente em bf16 descarta por arredondamento a maioria das atualizações da primeira camada, enquanto a precisão mista as aplica de forma limpa aos pesos mestres em fp32. Nenhuma das três execuções é treinada até a convergência; o que importa é a comparação em igualdade de condições sobre dados e contagens de passos idênticos.

<!--en:24829a89-->
Observe duas ressalvas importantes sobre o que a precisão mista nos proporciona e o que não proporciona. Primeiro, não vemos ganho de tempo real em um minúsculo MLP na CPU; os ganhos de velocidade em 16 bits vêm de núcleos tensores dedicados de GPU operando sobre grandes multiplicações de matrizes, que medimos na :numref:`subsec_async_dispatch`. Segundo, a precisão mista *não* reduz o piso estático de memória por parâmetro da :numref:`sec_parameters`, porque os pesos mestres e os momentos do otimizador permanecem em fp32. Aqueles 16 GB da abertura aplicam-se a um modelo de 8B convertido para *inferência*; durante o *treinamento*, a precisão mista economiza memória de ativações (reduzindo pela metade as ativações armazenadas em 16 bits) e tempo de multiplicação de matrizes.

<!--en:734dcac4-->
No MXNet, a execução em precisão mista acima calculou em fp16 em vez de bf16 e treinou sem escalonamento de perda. A próxima subseção mede o que o fp16 faz aos gradientes desta rede e explica quando o escalonamento é necessário.

<!--en:f22f8c6a-->
### Escalonamento de Perda para fp16

<!--en:d25bafc9-->
Com bf16, os pesos mestres completam a receita. Com fp16, porém, sua faixa estreita de expoente cria um segundo risco na extremidade inferior: pequenos gradientes sofrem *subfluxo*. Magnitudes abaixo de $2^{-14} \approx 6.1 \times 10^{-5}$ caem nos subnormais e perdem bits significativos, e qualquer valor abaixo de metade do menor subnormal ($\approx 3 \times 10^{-8}$) arredonda diretamente para zero. Um gradiente de $10^{-8}$ desaparece em fp16, mas multiplicá-lo por $2^{16}$ o eleva com segurança para a faixa normal:

<!--en:ca471153-->
Quão comuns são gradientes minúsculos na prática? Abaixo, calculamos os gradientes em fp32 da primeira camada do nosso MLP no primeiro minilote e medimos que fração dos elementos não nulos cai nos regimes subnormal ou nulo do fp16, tanto sem escalonamento quanto escalonados por $2^{16}$:

<!--en:216f4fab-->
Cerca de um terço dos gradientes não nulos da primeira camada cai na faixa subnormal do fp16, e cerca de dois em mil sofrem subfluxo total para zero. Neste pequeno MLP o impacto é brando porque apenas os menores elementos desaparecem; de fato, é difícil construir um modelo de brinquedo em que o fp16 falhe por completo e o escalonamento de perda o salve. O subfluxo severo atinge modelos grandes e profundos em que as perdas tiram médias sobre muitos tokens ou pixels e os gradientes se atenuam ao longo de dezenas de camadas: :citet:`Micikevicius.Narang.Alben.ea.2018` constataram que, embora vários classificadores do ImageNet treinassem bem em fp16 sem escalonamento, um detector de objetos divergiu e um grande modelo de linguagem recorrente só igualou a acurácia de fp32 depois que o escalonamento de perda foi ativado.

<!--en:b7601f70-->
Multiplicar os gradientes por $2^{16}$ elimina todos os elementos subnormais mantendo-se confortavelmente abaixo do teto de estouro de 65 504 do fp16. Essa é a essência do *escalonamento de perda*: antes da passagem reversa, multiplique a perda escalar por uma constante grande $S$. Pela linearidade da diferenciação, cada gradiente intermediário é multiplicado por $S$ durante a retropropagação. Antes de aplicar o passo do otimizador, divida os gradientes de volta por $S$ em fp32, formato em que valores minúsculos são representados fielmente, deixando a atualização matemática dos parâmetros completamente inalterada enquanto mantém os gradientes intermediários em fp16 fora da zona de subfluxo.

<!--en:03953dc7-->
Escolher $S$ estaticamente é frágil: se for pequeno demais, os gradientes sofrem subfluxo; se for grande demais, gradientes grandes estouram para `inf`. O *escalonamento dinâmico de perda* automatiza essa escolha: comece com um $S$ grande, inspecione os gradientes a cada passo e, sempre que aparecer `inf` ou NaN, pule a atualização do otimizador e divida $S$ pela metade; após uma sequência de passos limpos, dobre $S$ para permanecer perto do topo da faixa do fp16. A :numref:`fig_bg_loss-scaling` mostra um passo desse laço.

<!--en:a1d50e83-->
![Um passo do escalonamento dinâmico de perda. A perda é multiplicada por $S$, a passagem reversa roda em fp16 e os gradientes são divididos por $S$ em fp32. Se todos forem finitos, o otimizador executa seu passo, e $S$ dobra após uma sequência desses passos. Se algum for `inf` ou NaN, o passo é pulado e $S$ cai pela metade.](../img/bg-loss-scaling.svg)

<!--en:ecadaad3-->
O `Trainer` do Gluon não fornece escalonador automático de perda; ao treinar em fp16, multiplique a perda por $S$ antes da passagem reversa e divida os gradientes por $S$ antes da atualização do otimizador.

<!--en:e7b1f7ed-->
O Optax não fornece escalonador automático de perda (o JAX visa principalmente TPUs e GPUs modernas com bf16 nativo); ao treinar em fp16, multiplique a perda por $S$ antes da passagem reversa e divida os gradientes por $S$ antes da atualização do otimizador.

<!--en:06e204d0-->
`torch.amp.GradScaler` automatiza o escalonamento dinâmico de perda junto com `autocast` em fp16:

<!--en:47632e7d-->
`tf.keras.mixed_precision.LossScaleOptimizer` encapsula um otimizador para escalonar a perda e desescalonar/verificar os gradientes sob `'mixed_float16'`:

<!--en:e2449b05-->
Consequentemente, em hardware moderno com suporte nativo a bf16 (GPUs recentes, TPUs e CPUs de servidor), a precisão mista em bf16 sem escalonamento de perda é a receita padrão; o fp16 com escalonamento dinâmico de perda continua essencial em GPUs mais antigas.

<!--en:b84ad983-->
Um último recurso de hardware acelera modelos em fp32 sem alterar nenhum dtype de tensor. A partir da arquitetura Ampere da NVIDIA, multiplicações de matrizes em fp32 podem ser executadas nos núcleos tensores no modo *tf32*: as entradas são truncadas para a mantissa de 10 bits do fp16 mantendo o expoente de 8 bits do fp32, e os produtos internos acumulam em fp32 completo, entregando acelerações substanciais enquanto coincidem com o fp32 estrito até três ou quatro dígitos significativos.

<!--en:28a4867a-->
O MXNet ativa o tf32 por padrão em GPUs compatíveis (controlado via `NVIDIA_TF32_OVERRIDE=0`).

<!--en:94513602-->
O TensorFlow ativa o tf32 por padrão em GPUs compatíveis (controlado via `tf.config.experimental.enable_tensor_float_32_execution(False)`).

<!--en:19618544-->
O JAX ativa o tf32 por padrão em GPUs compatíveis (controlado via `jax.default_matmul_precision('float32')`).

<!--en:c220008e-->
O PyTorch usa por padrão multiplicações de matrizes estritas em fp32; `torch.set_float32_matmul_precision('high')` (na :numref:`sec_use_gpu`) ativa o tf32.

<!--en:c276086f-->
## Modos de Falha Numérica

<!--en:eee5ba43-->
Três riscos concretos explicam a grande maioria dos bugs numéricos em código de 16 bits: um estouro em etapas anteriores que surge adiante como NaN, uma exponencial não deslocada que explode antes que o logaritmo final possa reduzi-la e uma redução longa que para de crescer assim que os termos individuais caem abaixo do limiar de arredondamento do acumulador.

<!--en:36f7cf6d-->
### Do Estouro ao NaN

<!--en:53cc5294-->
Uma perda NaN raramente é a causa raiz: geralmente é a consequência de um estouro anterior para `inf`, pois operações aritméticas indeterminadas como `inf - inf` ou `inf / inf` produzem NaN:

<!--en:2bc98b26-->
Esse estouro inicial pode ocorrer várias camadas antes de o NaN chegar à perda e, uma vez que uma única atualização de parâmetro carregue um NaN, todos os passos subsequentes ficam contaminados. Sempre que a perda virar NaN, verifique primeiro as faixas de valores (há alguma operação rodando em fp16 perto do seu teto de 65 504?) antes de culpar a taxa de aprendizado ou a arquitetura.

<!--en:226bcd8d-->
Para interromper imediatamente na primeira operação que produza `inf` ou NaN durante a depuração, ative `tf.debugging.enable_check_numerics()`.

<!--en:df7541ec-->
Para interromper imediatamente na primeira operação que produza `inf` ou NaN durante a depuração, ative `jax.config.update('jax_debug_nans', True)`.

<!--en:d01706d3-->
### Log-Sum-Exp

<!--en:16493783-->
A entropia cruzada com softmax exige calcular $\log \sum_i \exp(x_i)$. Avaliar essa expressão literalmente estoura em fp16 mesmo quando a resposta final é pequena:

<!--en:69bb28de-->
Embora a resposta verdadeira seja um modesto 12.4, o termo intermediário $e^{12} \approx 163{,}000$ ultrapassa com folga o limite de 65 504 do fp16. A solução é o mesmo deslocamento exato que introduzimos na :numref:`subsec_softmax-implementation-revisited`: subtrair o maior elemento $m = \max_i x_i$ antes de exponenciar e somar $m$ de volta em seguida,

<!--en:4e5bdd13-->
Todo expoente à direita é não positivo, tornando impossível o estouro, e o maior termo vale exatamente $e^0 = 1$, impedindo o subfluxo para $\log 0$. Na prática, raramente é preciso codificar esse deslocamento manualmente: as rotinas embutidas de log-softmax e entropia cruzada o aplicam automaticamente.

<!--en:a770a33b-->
### Acumulação em fp32

<!--en:00adeb21-->
Somas longas acumuladas em 16 bits estagnam silenciosamente: assim que o total acumulado cresce o bastante, cada pequena parcela cai abaixo de metade do espaçamento local da grade e arredonda para zero. Abaixo, somamos $2^{-10}$ (representado *exatamente* em fp16) 4096 vezes em um acumulador fp16 contra um acumulador fp32:

<!--en:4a20d599-->
O total exato é 4, que o acumulador em fp32 atinge com exatidão. O acumulador em fp16 congela em 2 após 2048 passos: entre 2 e 4, valores adjacentes em fp16 ficam separados por $2^{-9}$, de modo que $2 + 2^{-10}$ cai exatamente no ponto médio e o arredondamento para o par mais próximo o leva de volta para 2 indefinidamente. Médias de lote, totais de perda por época e cálculos de variância em camadas de normalização compartilham esse mesmo risco, razão pela qual políticas de precisão mista mantêm reduções e normalizações em fp32, e pela qual qualquer redução personalizada sobre tensores de 16 bits deve acumular em fp32.

<!--en:d7f562b9-->
Todos os três modos de falha têm a mesma origem: uma grandeza intermediária que ultrapassa a faixa ou a precisão de um formato de 16 bits mesmo quando a resposta final cabe confortavelmente nele. Lembre-se também de que a precisão mista e o tf32 alteram os bits menos significativos da aritmética por projeto, de modo que nunca coincidirão bit a bit com o fp32 puro. Quando execuções *podem* se tornar repetíveis bit a bit, e como alcançar isso, é o foco da :numref:`sec_repro`.

<!--en:30ac03ff-->
## Resumo

<!--en:1306b986-->
Formatos de ponto flutuante equilibram faixa dinâmica (bits de expoente) contra precisão (bits de mantissa): o fp16 oferece passos locais mais finos, mas uma faixa estreita (estourando acima de 65 504 e sofrendo subfluxo em gradientes minúsculos), ao passo que o bf16 mantém todo o expoente de 8 bits do fp32 com apenas dois a três dígitos decimais de precisão. Armazenar pesos diretamente em 16 bits descarta por arredondamento pequenas atualizações de gradiente e estagna o treinamento; por isso, o treinamento em precisão mista mantém pesos mestres em fp32 enquanto executa multiplicações de matrizes e armazena ativações em 16 bits, igualando a acurácia em fp32 no nosso MLP do Fashion-MNIST onde pesos puros em bf16 ficam para trás. Com fp16, o escalonamento dinâmico de perda eleva os gradientes para fora da zona subnormal/de subfluxo durante a retropropagação; o bf16 dispensa completamente essa etapa. Por fim, proteja o código de baixa precisão contra NaNs induzidos por estouro usando operações log-sum-exp deslocadas e acumuladores em fp32 para reduções longas e normalizações.

<!--en:2294243a-->
## Exercícios

<!--en:cbbfb276-->
1. **Memória em precisão mista.** Treinar com o Adam em fp32 armazena 16 bytes por parâmetro (veja a :numref:`sec_parameters`). Suponha que `train` usasse o Adam em vez do SGD.
    1. Em qual dtype a receita de precisão mista do seu framework armazena os pesos, os gradientes e as médias móveis do Adam entre os passos? A precisão mista reduz o número de bytes por parâmetro?
    1. Conte como ativações armazenadas a entrada de cada camada linear e os logits. Para o MLP de `train`, converta a contagem por exemplo em bytes em fp32 e no formato de 16 bits usado por `train`. Em qual tamanho de lote a economia em ativações iguala o estado persistente de treinamento desse MLP?

<!--en:1619a51c-->
2. **Escalonamento de perda em caso de estouro.** Sob o escalonamento dinâmico de perda (veja a :numref:`subsec_loss_scaling`), um passo cujos gradientes desescalonados contenham `inf` ou NaN é pulado e a escala cai pela metade. Após $N$ passos limpos consecutivos, a escala é dobrada.
    1. Um passo pulado deve deixar intocadas as médias móveis do Adam. Explique o que daria errado se o passo as atualizasse com o gradiente não finito, e o que daria errado se as atualizasse substituindo os elementos não finitos por zeros.
    1. Explique por que a escala precisa voltar a crescer após uma sequência de passos limpos em vez de apenas diminuir.
    1. Suponha que todo passo sofra estouro quando a escala está acima de um limiar fixo e que nenhum passo sofra estouro abaixo dele. Depois que a escala se estabiliza, que fração dos passos é pulada em função de $N$? Sem a hipótese de um limiar fixo, qual é o custo de um $N$ maior?

<!--en:75c0bf01-->
3. [code] **Normalização em fp16.** Receitas de precisão mista executam camadas de normalização em fp32. Para entender o motivo, considere a RMSNorm com ganho igual a um (a :numref:`sec_custom_layer` implementa-a como um módulo). Ela reescalona uma linha de entrada $\mathbf{x}$ de largura $d$ pela sua raiz quadrática média,

   $$\frac{\mathbf{x}}{\sqrt{\frac{1}{d} \sum_{i=1}^{d} x_i^2 + \epsilon}},$$

   em que a pequena constante $\epsilon$ protege contra divisão por zero. Calcule-a inteiramente em fp16 para um lote de 64 linhas de largura $d = 1024$ cujos elementos tenham desvio padrão de cerca de 100.
    1. Qual grandeza intermediária é a primeira a se tornar `inf`, e o que a camada retorna para as linhas afetadas?
    1. Considere os quadrados como exatos. Em qual desvio padrão de entrada a média deles excede o máximo do fp16, e em qual desvio padrão a soma deles sobre os $d$ elementos o excede?

<!--en:d15472d0-->
4. **O formato e4m3fn.** ● O formato fp8 `float8_e4m3fn` tem um bit de sinal, 4 bits de expoente com viés 7 e 3 bits de mantissa. Deduza seus valores de `tiny` e `eps` e compare-os com os de fp16 e bf16. Explique o nome `e4m3fn`. Um formato com a mesma disposição de bits que seguisse a convenção IEEE reservaria o expoente todo em uns para `inf` e NaN. Calcule o maior valor finito desse formato e explique como `float8_e4m3fn` alcança, em vez disso, um maior valor finito igual a 448.

<!--en:1cacf75c-->
4. [code] **O formato e4m3fn.** ● Imprima `torch.finfo(torch.float8_e4m3fn)` e compare seus valores de `max`, `tiny` e `eps` com os de fp16 e bf16. Explique o nome `e4m3fn`. Um formato com expoente de 4 bits e mantissa de 3 bits que seguisse a convenção IEEE reservaria o expoente todo em uns para `inf` e NaN. Calcule o maior valor finito desse formato e explique como `e4m3fn` alcança, em vez disso, um `max` igual a 448.

<!--en:7cbee749-->
4. [code] **O formato e4m3fn.** ● Imprima `ml_dtypes.finfo(ml_dtypes.float8_e4m3fn)` e compare seus valores de `max`, `tiny` e `eps` com os de fp16 e bf16. Explique o nome `e4m3fn`. Um formato com expoente de 4 bits e mantissa de 3 bits que seguisse a convenção IEEE reservaria o expoente todo em uns para `inf` e NaN. Calcule o maior valor finito desse formato e explique como `e4m3fn` alcança, em vez disso, um `max` igual a 448.

<!--en:3e379431-->
4. [code] **O formato e4m3fn.** ● Imprima `jnp.finfo(jnp.float8_e4m3fn)` e compare seus valores de `max`, `tiny` e `eps` com os de fp16 e bf16. Explique o nome `e4m3fn`. Um formato com expoente de 4 bits e mantissa de 3 bits que seguisse a convenção IEEE reservaria o expoente todo em uns para `inf` e NaN. Calcule o maior valor finito desse formato e explique como `e4m3fn` alcança, em vez disso, um `max` igual a 448.

<!--en:09740702-->
[Discussões](https://d2l.discourse.group/t/36756)

<!--en:f531cb1a-->
Precisão Numérica e Treinamento em Precisão Mista<br>**fp32 vs. bf16 vs. fp16 · arredondamento de atualizações · pesos mestres em fp32 · escalonamento dinâmico de perda · riscos numéricos**

<!--en:0fac2724-->
::: {.slide title="Formatos de 16 Bits Cortam a Memória pela Metade, mas Trazem Dois Riscos"}

<!--en:41974952-->
[A Contrapartida da Baixa Precisão]{.kicker}

<!--en:8711c691-->
- **Estouro de faixa em `fp16`:** elevar $300.0$ ao quadrado estoura para `inf` ($\max = 65{,}504$).

<!--en:7016a4d2-->
- **Arredondamento de precisão em `bf16`:** `bf16` mantém $300^2$ finito ($90{,}112$), mas $1.0 + 10^{-3}$ arredonda de volta para $1.0$, congelando atualizações diretas de pesos em 16 bits.

<!--en:df2e5164-->
::: {.slide title="Anatomia de um Número em Ponto Flutuante: Faixa vs. Precisão"}

<!--en:ffea472c-->
[Bits de Expoente vs. de Mantissa]{.kicker}

<!--en:8542ff32-->
- **Os bits de expoente governam a faixa dinâmica:** 8 bits de expoente dão a `fp32` e `bf16` a mesma faixa de $\sim 10^{\pm 38}$, enquanto 5 bits de expoente limitam `fp16` a $65{,}504$.

<!--en:8bd06156-->
- **Os bits de mantissa ($t$) governam a precisão relativa:** dentro de qualquer oitava $[2^e, 2^{e+1})$, números adjacentes ficam separados por $2^{e-t}$ ($\text{eps} = 2^{-t}$).

<!--en:d4e43903-->
::: {.slide title="Disposições de Bits de fp32, bf16 e fp16 Comparadas"}

<!--en:8b8d45c5-->
[Partições Opostas de 16 Bits]{.kicker}

<!--en:e282682a-->
- **`bf16` trunca `fp32`:** preservar todos os 8 bits de expoente dá a `bf16` a faixa dinâmica exata de `fp32`, tornando estouros e subfluxos quase tão raros quanto no treinamento em 32 bits.

<!--en:3c2484d6-->
- **`fp16` prioriza a mantissa sobre a faixa:** seus 10 bits de mantissa resolvem passos $8\times$ mais finos que `bf16`, mas seu expoente de 5 bits estoura acima de $65{,}504$ e cai nos subnormais abaixo de $6.1 \times 10^{-5}$.

<!--en:8b809e20-->
::: {.slide title="Consultando Limites de Máquina com finfo"}

<!--en:4f57abfc-->
[Limites Exatos dos Formatos]{.kicker}

<!--en:f2f6d721-->
Podemos inspecionar `max` (maior valor finito), `tiny` (menor número normal positivo) e `eps` (espaçamento $2^{-t}$ em $1.0$) diretamente no código:

<!--en:553ffcb8-->
- **Por que a faixa dinâmica supera a precisão no aprendizado profundo:** ativações e gradientes abrangem muitas ordens de grandeza entre as camadas; ficar sem faixa transforma valores em `inf` ou $0$, enquanto uma mantissa mais grosseira apenas adiciona um leve ruído de quantização.

<!--en:da9caba3-->
::: {.slide title="Por Que Pesos em 16 Bits Estagnam o Treinamento: Arredondamento de Pequenas Atualizações"}

<!--en:1500c236-->
[A Armadilha do Desaparecimento de Atualizações de Parâmetros]{.kicker}

<!--en:8ed7d580-->
- **Regra dos pesos mestres:** perto de $w = 1.0$, o espaçamento em `bf16` é $2^{-7} \approx 0.0078$ acima de 1 (metade disso abaixo), de modo que qualquer incremento abaixo de $0.0039$ (ou decremento abaixo de $0.0020$) volta para $1.0$, a menos que seja acumulado em `fp32`.

<!--en:1f640abd-->
::: {.slide title="Regras de Promoção de Dtype para Operandos Mistos" except="tensorflow"}

<!--en:c7c4bdbe-->
[Aritmética com Operandos Mistos]{.kicker}

<!--en:afcbf4d4-->
- Combinar diferentes larguras de ponto flutuante promove o resultado para o formato mais amplo (`fp16 + fp32 -> fp32`, `fp16 + bf16 -> fp32`), de modo que um único buffer `fp32` perdido contamina uma passagem de 16 bits:

<!--en:5fcfa4be-->
::: {.slide title="Verificação Explícita de Dtype no TensorFlow" only="tensorflow"}

<!--en:c7c4bdbe-2-->
[Aritmética com Operandos Mistos]{.kicker}

<!--en:a4aab688-->
- O TensorFlow recusa a promoção implícita entre dtypes diferentes (`InvalidArgumentError`), exigindo `tf.cast` explícito:

<!--en:12bf018f-->
::: {.slide title="Converter um Modelo para 16 Bits Corta a Memória de Inferência pela Metade"}

<!--en:3189d5d0-->
[Conversão de Dtype do Modelo Inteiro]{.kicker}

<!--en:6d9a7fc1-->
- Percorrer a árvore de estado para converter os parâmetros para 16 bits reduz a memória de pesos pela metade (`814,120 B -> 407,060 B`).

<!--en:2925cdc0-->
::: {.slide title="Convertendo Todos os Parâmetros para 16 Bits"}

<!--en:3189d5d0-2-->
[Conversão de Dtype do Modelo Inteiro]{.kicker}

<!--en:a0480104-->
::: {.slide title="Precisão Mista: Pesos Mestres em fp32 + Computação em 16 Bits"}

<!--en:5effde73-->
[O Laço de Treinamento AMP]{.kicker}

<!--en:ebbff779-->
O **treinamento em precisão mista** (Micikevicius et al., 2018) desacopla a precisão de computação da precisão de armazenamento:

<!--en:3d0aa97c-->
1. **Converter para computação:** converta os pesos mestres em `fp32` para `bf16` (ou `fp16`) nas multiplicações de matrizes das passagens direta e reversa e no armazenamento de ativações.

<!--en:825ea479-->
2. **Reduzir em `fp32`:** calcule funções de perda, softmax e normalizações de camada em `fp32`.

<!--en:aa571651-->
3. **Atualizar em `fp32`:** aplique os gradientes (e os momentos $\mathbf{m}, \mathbf{v}$ em `fp32` do Adam) diretamente aos pesos mestres em `fp32`.

<!--en:4a26b7c3-->
::: {.slide title="Ativando a Precisão Mista em Quatro Linhas de Código"}

<!--en:c5230a82-->
[Autocast e Políticas dos Frameworks]{.kicker}

<!--en:7bfb304a-->
Uma política de precisão ou gerenciador de contexto mantém os pesos em `fp32` enquanto produz ativações em 16 bits:

<!--en:cc2647a3-->
::: {.slide title="Pesos Puros em bf16 Estagnam; Precisão Mista Iguala o fp32"}

<!--en:80ef6c1b-->
[Comparação de Treinamento no Fashion-MNIST]{.kicker}

<!--en:a56529a7-->
Treinar MLPs idênticos no Fashion-MNIST por $1{,}000$ passos de SGD com $\eta = 0.01$ em três modos de precisão mostra por que pesos mestres em `fp32` são indispensáveis:

<!--en:491c1167-->
- **90% das atualizações em `bf16` desaparecem:** com pesos puros em `bf16`, cerca de $90\%$ das atualizações da primeira camada caem abaixo de metade do espaçamento local de `bf16`, deixando a perda em $\sim 1.15$ após $1{,}000$ passos, enquanto a precisão mista acompanha o `fp32` ($\sim 0.85$) de forma praticamente sobreposta.

<!--en:aa5d80c8-->
::: {.slide title="Por Que a Precisão Mista Mantém o Piso Estático de 128 GB"}

<!--en:a8221560-->
[Memória de Treinamento vs. de Inferência]{.kicker}

<!--en:d5d18fe7-->
- **O piso estático de treinamento continua em `128 GB`:** a precisão mista precisa reter os pesos mestres em `fp32` (`32 GB`), os gradientes em `fp32` (`32 GB`) e os momentos $\mathbf{m}, \mathbf{v}$ do Adam em `fp32` (`64 GB`); os valores de 16 bits da passagem direta são convertidos a partir deles.

<!--en:9ee3131d-->
- **Em que a precisão mista ganha:** ela corta pela metade a **memória dinâmica de ativações diretas** e dobra a vazão de multiplicação de matrizes nos Tensor Cores.

<!--en:5123d8cd-->
::: {.slide title="Medindo o Subfluxo de Gradientes em fp16"}

<!--en:b7a98ba1-->
[Por Que o fp16 Precisa de Escalonamento de Perda]{.kicker}

<!--en:c6973b6f-->
::: {.slide title="Subfluxo de Gradientes em fp16 e Escalonamento Dinâmico de Perda"}

<!--en:b7a98ba1-2-->
[Por Que o fp16 Precisa de Escalonamento de Perda]{.kicker}

<!--en:cce47e23-->
- **Um terço dos gradientes cai nos subnormais:** sem escalonamento (`scale 1`), cerca de um terço dos gradientes não nulos da primeira camada cai abaixo de $2^{-14}$ e $\sim 0.1\text{--}0.2\%$ arredondam para zero.

<!--en:8fe130bd-->
- **Escalonamento de perda ($S = 2^{16}$):** multiplicar a perda por $S$ antes da retropropagação eleva todos eles com segurança para a faixa normal de `fp16`.

<!--en:fae3259d-->
::: {.slide title="Escalonamento Dinâmico Automático de Perda na Prática" only="pytorch,tensorflow"}

<!--en:fa9956b9-->
[GradScaler e LossScaleOptimizer]{.kicker}

<!--en:f35fd1f7-->
- O **escalonamento dinâmico de perda** começa com um fator de escala grande $S$, pula o passo do otimizador e reduz $S$ pela metade sempre que surge um gradiente `inf`/`NaN`, e dobra $S$ após uma sequência limpa:

<!--en:a10ccbab-->
::: {.slide title="Quando Usar bf16 vs. fp16 vs. TF32"}

<!--en:3a5b3b6f-->
[Guia de Seleção de Precisão por Hardware]{.kicker}

<!--en:cd9709ea-->
- **Precisão mista com `bfloat16` (padrão em Ampere/Hopper/TPU):** pesos mestres em `fp32` + computação em `bf16` **sem necessidade de escalonamento de perda**.

<!--en:6061c698-->
- **Precisão mista com `float16` + `GradScaler` (GPUs Volta/Turing):** evita o subfluxo de gradientes do expoente de 5 bits.

<!--en:297bb0cd-->
- **Modo matemático TensorFloat-32 (`TF32`):** opera sobre tensores `fp32` arredondando internamente as entradas das multiplicações de matrizes para 10 bits de mantissa.

<!--en:0492b1a7-->
::: {.slide title="Riscos Numéricos: Do Estouro ao NaN e Log-Sum-Exp"}

<!--en:e0801be8-->
[Protegendo a Faixa de 16 Bits]{.kicker}

<!--en:cbb4411b-->
- **Log-Sum-Exp deslocado:** subtrair $m = \max_i x_i$ antes de exponenciar impede que $e^{12} \approx 163{,}000 > 65{,}504$ estoure para `inf` e `NaN`.

<!--en:cf57fcb3-->
::: {.slide title="Risco Numérico: Somas Acumuladas Estagnam em 16 Bits"}

<!--en:e5c2ed8c-->
[Acumulando Reduções em fp32]{.kicker}

<!--en:60c4ba08-->
- Entre $2$ e $4$, números adjacentes em `fp16` ficam separados por $2^{-9}$, de modo que $2 + 2^{-10}$ arredonda de volta para $2.0$ indefinidamente; acumule sempre somas e normalizações em `fp32`.

<!--en:07f63548-->
::: {.slide title="Teste de Conceitos: Formatos de Ponto Flutuante e Precisão Mista"}

<!--en:26a317d8-->
[Teste de Conceitos]{.kicker}

<!--en:01f25877-->
Resolva à mão estas três questões sobre precisão numérica:

<!--en:27d0c9af-->
1. Em `bfloat16` (7 bits de mantissa), qual é o espaçamento da grade entre números representáveis adjacentes no intervalo $[512, 1024)$, e para quanto avalia `bf16(1000.0) + bf16(1.0)`?

<!--en:961ae03f-->
2. Um elemento do gradiente tem magnitude $g = 2 \times 10^{-6}$. Em `fp16` sem escalonamento (`tiny` $= 6.1 \times 10^{-5}$, subnormal mínimo $= 6.0 \times 10^{-8}$), $g$ é normal, subnormal ou zero? O que acontece quando escalonado por $S = 2^{16}$?

<!--en:7ef24957-->
3. Quando o escalonamento dinâmico de perda encontra um gradiente `inf` no passo $t$, por que ele deve pular a atualização dos momentos $\mathbf{m}$ e $\mathbf{v}$ do Adam em vez de zerar o elemento `inf`?

<!--en:557b98b6-->
**Respostas:**

<!--en:c4dd3a33-->
1. **O espaçamento é $2^{9 - 7} = 4.0$, logo $1000.0 + 1.0 = 1000.0$:** como $512 = 2^9$, valores adjacentes em `bf16` ficam separados por $4$; um incremento de $1$ é menor que metade de um passo da grade ($2.0$) e desaparece.

<!--en:fc70e501-->
2. **Subnormal sem escalonamento ($\sim 5$ bits de precisão restantes); normal quando escalonado:** $S \cdot g = 65{,}536 \times 2 \times 10^{-6} \approx 0.131$, restaurando os 10 bits completos de precisão de `fp16`.

<!--en:97f83244-->
3. **Atualizar $\mathbf{m}, \mathbf{v}$ com `inf` contamina permanentemente o Adam com `NaN`**, enquanto substituir `inf` por $0$ corrompe o histórico móvel de momentos dos parâmetros de maior gradiente.

<!--en:8ca49a5e-->
::: {.slide title="Resumo: Formatos Numéricos e Precisão Mista"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:a2e07a05-->
- **Contrapartidas dos formatos:** `fp32` ($1+8+23$) guarda pesos mestres, momentos do Adam e reduções; `bf16` ($1+8+7$) iguala a faixa de `fp32` sem escalonamento de perda; `fp16` ($1+5+10$) exige escalonamento dinâmico de perda $S \cdot L$.

<!--en:bcd05c66-->
- **Precisão mista (AMP):** converte os pesos mestres em `fp32` para 16 bits nas multiplicações de matrizes e ativações, igualando a convergência de `fp32` e cortando pela metade a memória de ativações.

<!--en:d0162d32-->
- **Reduções estáveis:** use `logsumexp` deslocado e acumuladores em `fp32` para evitar estouro e estagnação de somas acumuladas.
