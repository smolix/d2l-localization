<!--en:2e3dfeff-->
# Redes Neurais Recorrentes

<!--en:9010c297-->
Os modelos de linguagem baseados em contagens da :numref:`sec_language-model` preveem cada
token a partir de uma janela curta de predecessores imediatos. Um modelo trigrama condiciona
apenas sobre os dois tokens precedentes; tudo o que veio antes no documento exerce influência
nula sobre sua predição. Simplesmente alargar a janela logo esbarra em uma barreira: uma
tabela de contagem cobrindo 20 tokens BPE precisaria acompanhar $1024^{20} \approx
10^{60}$ contextos, e mesmo uma rede neural que leia uma janela fixa de $m$
embeddings concatenados de tokens :cite:`Bengio.Ducharme.Vincent.ea.2003` permanece
cega a qualquer token situado $m + 1$ passos atrás, enquanto cresce linearmente em número de
parâmetros com $m$.

<!--en:c144152d-->
Na :numref:`sec_sequence`, apresentamos uma abordagem fundamentalmente diferente: um
modelo autorregressivo *latente* que comprime todo o histórico em um
vetor de *estado oculto* de tamanho fixo $\mathbf{h}_{t-1}$ e prevê o próximo token
a partir desse resumo,

<!--en:41496a8b-->
Sob essa recorrência, o custo computacional por passo permanece constante, não importa
quão longo se torne o prefixo. Uma *rede neural recorrente* (RNN) parametriza
a função de transição $g$ com uma camada de rede neural cujos pesos são
compartilhados ao longo de todos os passos de tempo :cite:`elman1990finding`. (Note que um *estado
oculto* transportado através dos passos de tempo difere de uma *camada oculta* feedforward
situada entre a entrada e a saída dentro de um único passo.) Nesta seção,
formulamos o modelo de linguagem RNN, contabilizamos seus parâmetros e custo computacional, e o
implementamos tanto do zero quanto com camadas de alto nível dos frameworks em *The
Time Machine*.

<!--en:f018dd4c-->
## Redes Neurais Recorrentes com Estados Ocultos

<!--en:12c00de7-->
A maneira mais simples de entender uma RNN é partir de um MLP de uma única camada oculta
(:numref:`sec_mlp`) e acrescentar uma conexão recorrente. Dado um minilote de
$b$ exemplos com $d$ atributos cada, $\mathbf{X} \in \mathbb{R}^{b \times d}$
(usamos $b$ para o tamanho do lote em todo este capítulo porque $n$ denota a ordem do
$n$-grama), uma camada oculta comum com função de ativação $\phi$ calcula

<!--en:cf3f1e54-->
com $\mathbf{W}_{\textrm{xh}} \in \mathbb{R}^{d \times h}$ e
$\mathbf{b}_\textrm{h} \in \mathbb{R}^{1 \times h}$, seguido de uma projeção
de saída $\mathbf{O} = \mathbf{H} \mathbf{W}_{\textrm{hq}} +
\mathbf{b}_\textrm{q}$ em $q$ logits.

<!--en:84910a69-->
Suponha agora que recebamos uma sequência de entradas em minilote
$\mathbf{X}_t \in \mathbb{R}^{b \times d}$ indexadas pelo passo de tempo $t$. Para permitir que a
representação oculta lembre passos anteriores, realimentamos o estado oculto anterior
$\mathbf{H}_{t-1} \in \mathbb{R}^{b \times h}$ na camada por meio de uma
matriz de pesos recorrentes
$\mathbf{W}_{\textrm{hh}} \in \mathbb{R}^{h \times h}$:

<!--en:fffc2b34-->
Como os mesmos cinco tensores de parâmetros ($\mathbf{W}_{\textrm{xh}}$,
$\mathbf{W}_{\textrm{hh}}$, $\mathbf{b}_\textrm{h}$ na camada recorrente e
$\mathbf{W}_{\textrm{hq}}$, $\mathbf{b}_\textrm{q}$ na camada de saída) são
reutilizados em cada passo (partindo de $\mathbf{H}_0 = \mathbf{0}$), a contagem de
parâmetros é completamente independente do comprimento da sequência (:numref:`fig_rnn`). Vista
na forma desenrolada, uma RNN executada por $T$ passos é uma rede feedforward de
$T$ camadas cujas camadas compartilham todas os mesmos pesos.

<!--en:f8fdb8bc-->
![Uma RNN com estado oculto, desenrolada ao longo de três passos de tempo adjacentes. Os mesmos pesos são reutilizados em cada passo.](../img/mdl-rnn-unfolded.svg)

<!--en:fbe99ae0-->
Observe que os dois produtos matriciais na :eqref:`rnn_h_with_state` equivalem a um único
produto das entradas concatenadas horizontalmente pelos pesos empilhados
verticalmente:

<!--en:cc9a3656-->
As bibliotecas, ainda assim, mantêm os dois produtos separados porque, durante o treinamento,
todas as entradas $\mathbf{X}_1, \ldots, \mathbf{X}_T$ são conhecidas de antemão, permitindo que
$\mathbf{X}_t \mathbf{W}_{\textrm{xh}}$ ao longo de todos os $T$ passos seja calculado em lote
fora do laço temporal sequencial (Exercício :exref:`ex_rnn-input-product`).

<!--en:6077e457-->
Além disso, um estado recorrente consegue resolver tarefas impossíveis para *qualquer*
modelo de janela fixa, como informar em cada passo se a contagem acumulada
de uns em um fluxo de bits é par ou ímpar (paridade): inverter um bit mais antigo do que qualquer
janela fixa $m$ inverte a paridade verdadeira deixando inalterados os últimos $m$ bits,
enquanto um estado recorrente de duas unidades acompanha a paridade em comprimentos
arbitrários.

<!--en:b147e31d-->
### Memória Constante por Passo

<!--en:429d7ff0-->
Como calcular $\mathbf{H}_t$ requer apenas $\mathbf{H}_{t-1}$ e
$\mathbf{X}_t$, tanto a memória quanto a computação por passo permanecem constantes independentemente
do comprimento da sequência: com $h = 128$ unidades ocultas em `float32`, o estado de uma
sequência ocupa apenas 512 bytes, tenha o modelo lido dez tokens ou um
milhão. Esse consumo constante é também um gargalo intrinsecamente *com perdas* — todo
detalhe lembrado do prefixo precisa passar por esses 512 bytes, diferentemente da
*atenção* (:numref:`chap_attention`), que retém representações de todos os
tokens passados a um custo que cresce com o comprimento da sequência.

<!--en:4279b8d5-->
### Modelos de Linguagem RNN e Ensino Forçado

<!--en:3389c387-->
Um modelo de linguagem RNN consome um identificador de token por passo e prevê uma
distribuição sobre o próximo token ao longo de todos os $q = |\mathcal{V}|$ itens do
vocabulário (:numref:`fig_rnn_train`). No passo $t$, os $b$ identificadores de tokens do
minilote consultam suas respectivas linhas em uma tabela aprendida de embeddings
$\mathbf{E} \in \mathbb{R}^{|\mathcal{V}| \times d}$ para formar
$\mathbf{X}_t \in \mathbb{R}^{b \times d}$ (matematicamente idêntico a
multiplicar uma matriz one-hot $b \times |\mathcal{V}|$ por $\mathbf{E}$, sem
materializar nem multiplicar por zeros). A camada recorrente atualiza
$\mathbf{H}_t$, e $\textrm{softmax}(\mathbf{O}_t)$ define
$P(x_{t+1} \mid x_{\leq t})$ na fatoração pela regra da cadeia
$P(x_1, \ldots, x_T) = \prod_{t=1}^T P(x_t \mid x_{<t})$
(:numref:`sec_language-model`).

<!--en:b0e9b03b-->
![Um modelo de linguagem RNN treinado com ensino forçado sobre tokens BPE de *The Time Machine*. A sequência-alvo é a entrada deslocada um token para a frente, de modo que cada passo é treinado para prever o próximo token.](../img/mdl-rnn-lm-shift.svg)

<!--en:203596c9-->
Onde se concentram os parâmetros e os FLOPs? Para nosso vocabulário BPE de
$|\mathcal{V}| = 1{,}027$ identificadores (1024 tokens BPE mais três tokens especiais),
largura de embedding $d = 64$ e tamanho oculto $h = 128$:

<!--en:807410e2-->
| parte | forma | parâmetros |

<!--en:9e14a303-->
| tabela de embeddings $\mathbf{E}$ | $1{,}027 \times 64$ | 65 728 |

<!--en:d1984a18-->
| pesos de entrada $\mathbf{W}_\textrm{xh}$ | $64 \times 128$ | 8192 |

<!--en:85ba896f-->
| pesos recorrentes $\mathbf{W}_\textrm{hh}$ | $128 \times 128$ | 16 384 |

<!--en:2d30135b-->
| viés oculto $\mathbf{b}_\textrm{h}$ | $128$ | 128 |

<!--en:ce6928fb-->
| pesos de saída $\mathbf{W}_\textrm{hq}$ | $128 \times 1{,}027$ | 131 456 |

<!--en:6f1afec4-->
| viés de saída $\mathbf{b}_\textrm{q}$ | $1{,}027$ | 1027 |

<!--en:d15b68cc-->
| total | | 222 915 |

<!--en:0b77848c-->
A camada recorrente responde por apenas 24 704 parâmetros (11% do modelo) e
$24{,}576$ operações de multiplicação-adição por token, ao passo que as camadas de embedding e
de saída dimensionadas pelo vocabulário concentram 89% dos parâmetros, e apenas a projeção de saída custa
$128 \cdot 1{,}027 = 131{,}456$ multiplicações-adições.

<!--en:7d5acca7-->
Durante o treinamento, a entrada em cada passo é o token *verdadeiro* do
corpus independentemente do que o modelo previu no passo anterior — um regime
conhecido como *ensino forçado*. Como todas as entradas verdadeiras em uma janela são
conhecidas de antemão, a perda de entropia cruzada de toda a janela (o logaritmo da
perplexidade) é avaliada em uma única passagem direta. Durante a geração, contudo, cada
token amostrado ou guloso é realimentado como próxima entrada, expondo a geração
aos seus próprios erros exatamente como em nossa previsão de múltiplos passos da onda senoidal na
:numref:`sec_sequence`.

<!--en:6e98ae08-->
## Um Modelo de Linguagem RNN do Zero

<!--en:8dfc2025-->
Implementamos agora do zero os três componentes desse modelo de linguagem (a célula
recorrente, a consulta de embeddings e a camada de saída).

<!--en:a5af1e41-->
### A Célula Recorrente

<!--en:d8506adb-->
A classe `RNNScratch` armazena os parâmetros da :eqref:`rnn_h_with_state` com
$\phi = \tanh$. Sorteamos $\mathbf{W}_{\textrm{xh}}$ e
$\mathbf{W}_{\textrm{hh}}$ de $\mathcal{N}(0, \sigma^2)$ com $\sigma = 0.01$
e inicializamos $\mathbf{b}_\textrm{h}$ com zeros. Nessa escala, o raio
espectral de $\mathbf{W}_{\textrm{hh}}$ é aproximadamente $\sigma\sqrt{h} \approx 0.11$,
de modo que uma célula não treinada faz decair rapidamente seu estado passado e deixa para o treinamento fazer
crescerem os pesos recorrentes onde for necessário.

<!--en:cc37ae95-->
Cada peso recebe seu próprio objeto inicializador. Um inicializador do Keras sem semente fixa
retorna os mesmos valores toda vez que é chamado; assim, compartilhar um único inicializador
faria das primeiras linhas de $\mathbf{W}_{\textrm{hh}}$ uma cópia de
$\mathbf{W}_{\textrm{xh}}$.

<!--en:5dff0e62-->
A passagem direta percorre em laço o eixo temporal inicial de `inputs`, de forma
(`num_steps`, `batch_size`, `num_inputs`), inicializando o estado oculto com
zeros quando nenhum é fornecido e retornando a lista de todos os estados ocultos
por passo ao lado do estado final.

<!--en:243cb09c-->
A versão em MXNet lê os valores dos parâmetros com `data()`, aqui e
no modelo de linguagem abaixo.

<!--en:e8fdd30b-->
Quando o passo de treinamento é compilado, o laço em Python é desenrolado em uma
cópia da célula por passo de tempo, de modo que o tempo de compilação cresce com o
número de passos. A implementação concisa ao final desta seção
usa `nnx.RNN`, que executa a célula sob `jax.lax.scan` e a compila
uma única vez.

<!--en:90fb5dcf-->
Para verificar as dimensões da célula recorrente, executamos primeiro a passagem direta de `RNNScratch` em
um minilote fictício `X` de forma `(num_steps, batch_size, num_inputs)`.

<!--en:0690ee4a-->
Definimos agora uma função auxiliar `check_shape` (reutilizada nos capítulos seguintes) para
confirmar que empilhar `outputs` produz `(num_steps, batch_size, num_hiddens)`
e que `state` possui forma `(batch_size, num_hiddens)`.

<!--en:6cc5196a-->
### As Camadas de Embedding e de Saída

<!--en:4bf033dd-->
`RNNLMScratch` envolve uma célula recorrente `rnn` com uma tabela de embeddings `E` e uma
projeção de saída (`W_hq`, `b_q`), além de taxas opcionais de dropout sobre os
embeddings e os estados ocultos. As linhas de embedding são inicializadas a partir de
$\mathcal{N}(0, 1)$ (correspondendo a entradas one-hot em escala unitária), enquanto os pesos de saída
usam escala $\sigma = 0.01$ com viés zero, de modo que um modelo não treinado produz
logits próximos de zero e perplexidade inicial próxima de $|\mathcal{V}|$. Herdar de
`d2l.Classifier` fornece a perda média de entropia cruzada, e sobrescrever
`validation_step` registra essa perda diretamente para que sua exponencial forneça a
perplexidade de validação.

<!--en:3dc8aab1-->
Como o carregador de dados entrega minilotes de forma (`batch_size`,
`num_steps`), `embedding` transpõe os identificadores de tokens antes de indexar `E`,
retornando um tensor (`num_steps`, `batch_size`, `num_inputs`) cujo primeiro eixo
é o tempo.

<!--en:53e82fb3-->
`output_layer` empilha os estados de cada passo na forma (`batch_size`,
`num_steps`, `num_hiddens`) e aplica a projeção compartilhada de saída em um
único produto matricial em lote, enquanto `forward` encadeia consulta de embeddings,
dropout, célula recorrente e projeção de saída.

<!--en:5a7fd894-->
Passar um minilote fictício de índices de tokens de forma `(batch_size, num_steps)`
por `RNNLMScratch` confirma que o tensor retornado de logits `outputs` tem
forma `(batch_size, num_steps, vocab_size)`.

<!--en:603cdb6a-->
## Corte de Gradiente

<!--en:22d48032-->
Como uma RNN desenrolada aplica o mesmo jacobiano de transição ao longo de $T$ passos,
os gradientes podem encolher ou crescer exponencialmente com $T$ (:numref:`sec_bptt`). Um
pico súbito de gradiente desloca os parâmetros pela distância euclidiana
$\eta\|\mathbf{g}\|$, ultrapassando a região local em que vale a aproximação de Taylor
de primeira ordem e desfazendo dezenas de atualizações em um único passo.
Em vez de reduzir $\eta$ indiscriminadamente, o *corte de gradiente* limita a
norma global do gradiente (calculada conjuntamente sobre todos os parâmetros do modelo) a um
limiar $\theta$, projetando $\mathbf{g}$ na bola de raio $\theta$:

<!--en:39f3c49c-->
Um gradiente mais longo que $\theta$ é reescalonado de volta ao comprimento $\theta$ sem
alterar sua direção, e um mais curto permanece inalterado
(:numref:`fig_grad-clipping`).

<!--en:4b7d5c77-->
![Corte de gradiente como projeção sobre a bola de raio $\theta$. O gradiente longo $\mathbf{g}$ é reescalonado para o comprimento $\theta$ ao longo de sua própria direção, ao passo que o gradiente $\mathbf{g}'$ no interior da bola permanece inalterado.](../img/mdl-rnn-grad-clipping.svg)

<!--en:456e09f6-->
Sempre que `gradient_clip_val` é positivo, `d2l.Trainer` (:numref:`sec_oo-design`)
aplica a :eqref:`eq_grad_clipping` logo após a retropropagação e antes do
passo do otimizador.

<!--en:3b9ad0e3-->
O método abaixo reescalona no próprio lugar o gradiente de cada parâmetro.

<!--en:e02a2032-->
O método abaixo retorna os gradientes (possivelmente reescalonados), e o passo
compilado de treinamento os entrega ao otimizador.

<!--en:d1945d90-->
O treinador em JAX atualiza os parâmetros com uma transformação do optax dentro de
seu passo compilado de treinamento, de modo que o corte também entra ali:
`prepare_optimizer` transforma `clip_gradients` em uma transformação do optax e
a encadeia antes do otimizador do modelo.

<!--en:e1f67b84-->
## Treinamento e Avaliação

<!--en:cfd7668e-->
`d2l.TimeMachine` (:numref:`sec_language-model`) codifica os 65 741 tokens BPE
da novela e entrega minilotes de janelas sobrepostas com $T = 32$ — 50 000
para treinamento e 5000 para validação, separados por uma folga de 32 janelas para que nenhum
token de validação apareça como alvo de treinamento. Como cada janela parte de
$\mathbf{H}_0 = \mathbf{0}$, a retropropagação fica *truncada* em 32 passos
(:numref:`sec_bptt`).

<!--en:f721ac6e-->
### Um Modelo Simples e o Papel do Corte

<!--en:c57174fa-->
Instanciamos primeiro nosso modelo baseline de 222 915 parâmetros ($d = 64$, $h = 128$,
sem dropout) com taxa de aprendizado do SGD $\eta = 4$.

<!--en:ee526c68-->
Antes do início do treinamento, salvamos uma cópia em NumPy da matriz inicial aleatória
de embeddings `model.E` em `E_init` para podermos medir quanto o SGD a desloca.

<!--en:5d567f25-->
Avaliamos em seguida a perplexidade inicial de validação `ppl_init` do modelo não treinado
e depois treinamos `model` por 10 épocas com corte de gradiente em
`gradient_clip_val=1`.

<!--en:949ad032-->
Exponenciar a perda final de entropia cruzada na validação,
`trainer.history['val_loss'][-1]`, fornece a perplexidade de validação
`ppl_plain` do baseline treinado.

<!--en:24a5e874-->
A perplexidade inicial de validação fica próxima de $|\mathcal{V}| = 1{,}027$ e, após
dez épocas, o modelo com corte atinge perplexidade de validação entre cerca de 85 e
100, embora sua perda frequentemente salte bem acima do valor inicial durante a
primeira época (enquanto a perplexidade de treinamento cai a menos da metade desse valor conforme os
222 915 parâmetros começam a sobreajustar os 50 000 tokens de treinamento).

<!--en:ec1de8a8-->
Para ver por que o corte de gradiente é essencial em $\eta = 4$, definimos uma função auxiliar
`unclipped_model()` que constrói uma nova instância baseline exatamente com a
mesma arquitetura e taxa de aprendizado.

<!--en:f550ae6b-->
Treinamos agora três instâncias independentes sem semente fixa e sem corte de gradiente,
registrando época a época as perplexidades de validação de cada execução em `ppl_runs` e
reportando seus valores máximo e final.

<!--en:f22ae1c6-->
Traçar as três trajetórias sem corte em `ppl_runs` ao lado do baseline com
corte `ppl_clipped` em eixo logarítmico torna a instabilidade
inconfundível.

<!--en:0a3bc933-->
Sem corte, picos de gradiente fazem a perplexidade de validação
saltar violentamente, às vezes muito acima do baseline não treinado de 1027, e a maioria das
execuções termina com mais do que o dobro da perplexidade do modelo com corte. Converter nossa
perplexidade de validação com corte para bits por byte (:numref:`subsec_bits-per-byte`) divide
$\log_2 \textrm{ppl}$ pela média de bytes UTF-8 por token BPE ($\approx 2.8$):

<!--en:f07d3772-->
### Embeddings sob o SGD e um Modelo Mais Largo com Dropout

<!--en:a1eb4ecc-->
Inspecionar o quanto cada linha de $\mathbf{E}$ se deslocou ao longo das dez épocas do SGD
revela um segundo gargalo. Extraímos primeiro a tabela treinada de embeddings em
um array NumPy `E_final`.

<!--en:1fa5b557-->
Calcular o deslocamento euclidiano relativo `change` entre `E_final` e
`E_init` em todas as linhas do vocabulário mostra quão pouco cada vetor de token se moveu.

<!--en:4e7ea808-->
Como a linha $i$ recebe gradiente apenas das posições em que o token $i$ ocorre,
e a perda tira a média sobre todos os $1{,}024 \times 32 = 32{,}768$ tokens de um
minilote, tokens raros ou de frequência moderada recebem gradientes minúsculos sob uma
taxa de aprendizado uniforme do SGD, mantendo $\mathbf{E}$ quase congelada. Embora otimizadores
adaptativos como o Adam (:numref:`sec_adam`) reescalonem os tamanhos de passo por coordenada para
mover muito mais os embeddings (o que é explorado nos exercícios), podemos também contornar
isso diretamente dentro do SGD: ampliar o embedding de $d = 64$ para $d = 512$
fornece à matriz densamente atualizada de entrada $\mathbf{W}_{\textrm{xh}}$ uma base aleatória
de atributos muito mais rica, enquanto adicionar dropout (0.1 nos embeddings, 0.5 nos estados
ocultos) contém o sobreajuste.

<!--en:46865f07-->
Treinamos esse modelo mais largo e regularizado por 10 épocas usando a mesma taxa de
aprendizado `lr=4` e limiar de corte `gradient_clip_val=1`.

<!--en:58e26265-->
A partir da perda final de validação calculamos tanto a perplexidade de validação
`ppl_scratch` quanto a taxa correspondente de compressão em bits por byte.

<!--en:dc7aad2b-->
A perplexidade de validação cai de 85–100 para cerca de 60, reduzindo os bits
por byte de 2.3–2.4 para cerca de 2.1.

<!--en:62e01890-->
### Comparação com Kneser–Ney e Horizonte Efetivo de Contexto

<!--en:a77bfe1a-->
Como 2.1 bits por byte se comparam com a suavização interpolada de Kneser–Ney
(:numref:`subsec_kneser-ney`)? Os $1.9$ bits por byte que o trigrama de Kneser–Ney
alcançou na :numref:`sec_language-model` não podem servir de referência:
aquele valor foi medido em texto convertido para minúsculas e reduzido a letras e espaços,
enquanto esta seção modela a novela bruta com suas maiúsculas, pontuação
e quebras de linha. Ajustamos, portanto, $n$-gramas de Kneser–Ney
($n = 2, 3, 4$) exatamente sobre os mesmos 50 000 tokens BPE de treinamento e os avaliamos
em `val[32:]`, onde cada token é pontuado como o alvo final de sua janela de
validação de 32 tokens.

<!--en:dff26740-->
Para pontuar nossa RNN treinada exatamente nos mesmos tokens de avaliação `val[32:]`,
selecionamos a fatia `[start:stop]` de janelas de validação cujo alvo final cobre
`val[32:]`.

<!--en:576dfbc0-->
Executar `model` em modo de avaliação sobre `data.X[start:stop]` em lotes de
1024 janelas coleta a matriz `logp` de log-probabilidades dos alvos por
posição ao longo de todos os 32 passos da janela.

<!--en:dedd5c8c-->
A RNN e o trigrama chegam praticamente à mesma média. Eles também fazem
as mesmas predições? A última coluna de `logp` pontua os mesmos tokens
`val[32:]` que `lp_kn`, permitindo comparar os dois modelos token a token. Pontuamos
também sua mistura igualitária $0.5\, P_\textrm{RNN} + 0.5\, P_\textrm{KN}$,
a maneira usual de combinar um modelo neural de linguagem com um modelo baseado em contagens
:cite:`Mikolov.Kombrink.Burget.ea.2011`.

<!--en:5cbd35b8-->
Os dois modelos empatam na média, mas não token a token. A RNN atribui
maior probabilidade em cerca de metade dos tokens e o trigrama na outra
metade, e a mistura fica cerca de 0.06 bits por byte abaixo do trigrama, à frente
de ambos os seus componentes.

<!--en:7b751c7f-->
Uma mistura só pode ganhar onde seus componentes discordam; logo, os dois modelos aprenderam
aspectos parcialmente distintos do texto. Isso torna o empate mais
intrigante, e não menos. Por que uma rede recorrente lendo 32 tokens de histórico
termina perto dos mesmos $\approx 2.1$ bits por byte que um trigrama de Kneser–Ney que
olha apenas dois tokens para trás? Para ver
quanto contexto a RNN treinada realmente aproveita, traçamos sua média de bits por byte na
validação em cada posição da janela $1, \ldots, 32$ contra o baseline trigrama de
Kneser–Ney.

<!--en:4c72dc90-->
A curva diagnóstica explica o empate. Quase todo o ganho surge com o
segundo token de contexto, que reduz a perda em cerca de 0.15, de cerca de 2.3
para cerca de 2.14 bits por byte. O terceiro token acrescenta um ou dois centésimos e, da posição 4
até a 32, a curva permanece plana. Embora o estado oculto *possa* depender de todos os 32
tokens na passagem direta, o modelo treinado explora apenas os dois ou
três últimos.

<!--en:d949a1e6-->
Por que tão poucos? Uma explicação é a otimização: o gradiente que ensinaria a
célula a aproveitar um token distante encolhe a cada passo no caminho de volta, como
medimos na :numref:`sec_bptt`. A outra são os dados: 50 000 tokens de treinamento podem
conter pouco que se possa aprender sobre um token a partir daqueles situados mais de duas ou
três posições antes dele. Os modelos de Kneser–Ney impressos acima falam a favor da
segunda explicação. Eles são ajustados por contagem, sem nenhum gradiente que pudesse
desvanecer, e saturam no mesmo ponto: o trigrama melhora em relação ao
bigrama em 0.15 bits por byte, e o 4-grama melhora sobre o trigrama em apenas
0.01. Nosso experimento não consegue separar as duas explicações. Um teste limpo
exige um modelo cujos gradientes sobrevivam por longas defasagens, treinado nos mesmos
tokens, e o :numref:`chap_modern_rnn` constrói tais modelos.

<!--en:6aa8a5c8-->
## Geração de Texto

<!--en:b410e663-->
Uma vez treinado, nosso modelo de linguagem gera texto de forma autorregressiva via `predict`: primeiro ele aquece o estado oculto nos tokens de prefixo do usuário e, em seguida, gera `num_tokens` tokens de continuação realimentando cada token escolhido como a próxima entrada (usando argmax guloso quando `temperature=0.0`, ou amostrando do softmax escalonado por temperatura caso contrário; veja a :numref:`sec_decoding`).

<!--en:d510cc22-->
Vamos testar `model.predict` com decodificação gulosa (`temperature=0.0`) gerando uma continuação de 50 tokens a partir do prompt `'The Time Traveller'`.

<!--en:d85ce0df-->
Como a decodificação gulosa é determinística, assim que o estado oculto revisita uma frase recente ele percorre esse ciclo indefinidamente — um modo de falha que estudamos e corrigimos na :numref:`sec_decoding`.

<!--en:d52bb9d8-->
## Implementação Concisa

<!--en:682f888a-->
Camadas recorrentes fornecidas pelos frameworks fundem o passo recorrente e o laço temporal em kernels otimizados de baixo nível. O módulo `RNN` abaixo reproduz a interface e a inicialização de `RNNScratch`, e `RNNLM` herda de `RNNLMScratch` substituindo as camadas embutidas de embedding e linear.

<!--en:609d0f40-->
A camada recorrente do Gluon mantém dois vetores de viés, um para o termo de entrada e outro para o termo recorrente. Sua soma desempenha o papel de $\mathbf{b}_\textrm{h}$, e ambos começam em zero. A ativação padrão do Gluon é ReLU, por isso solicitamos tanh.

<!--en:ad602df2-->
`nn.RNN` mantém dois vetores de viés, um para o termo de entrada e outro para o termo recorrente. Sua soma desempenha o papel de $\mathbf{b}_\textrm{h}$, e ambos começam em zero.

<!--en:db30b25a-->
`SimpleRNN` recebe entradas com o lote na primeira dimensão, de modo que `forward` transpõe na entrada e na saída. Assim como em `RNNScratch`, cada peso recebe seu próprio objeto inicializador.

<!--en:33109d39-->
O Flax NNX fornece `SimpleCell` para uma célula recorrente simples. Ela consome um passo de tempo e um estado oculto explícito, e `nnx.RNN` a aplica ao longo da sequência de entrada. A projeção de entrada da célula carrega o viés, enquanto sua projeção recorrente não tem viés, de modo que a célula possui um único vetor de viés, assim como `RNNScratch`.

<!--en:2a748ce1-->
`nn.Embedding` sorteia suas linhas de $\mathcal{N}(0, 1)$ por padrão; os pesos de `nn.Linear` são definidos explicitamente.

<!--en:0cf1b81e-->
Para verificar nossa implementação de alto nível, instanciamos `RNN` e `RNNLM` com os mesmos hiperparâmetros ($d = 512$, $h = 128$ e dropout).

<!--en:814872c1-->
Agora treinamos `RNNLM` por 10 épocas com `gradient_clip_val=1`, executando o kernel recorrente fundido em uma fração do tempo de relógio da implementação do zero.

<!--en:c5c17e00-->
Por fim, reportamos a perplexidade de validação `ppl_concise` do modelo conciso ao lado de uma continuação gulosa de 30 tokens a partir de `'The Time Traveller'`.

<!--en:30ac03ff-->
## Resumo

<!--en:3a785703-->
Uma rede neural recorrente atualiza um estado oculto de tamanho fixo a partir da entrada atual e do estado anterior usando pesos compartilhados em todos os passos de tempo, alcançando memória e custo computacional constantes por passo ao custo de comprimir o histórico em um vetor de estado com perdas. Um modelo de linguagem RNN combina uma tabela de embeddings, uma célula recorrente $\tanh$ e uma projeção de saída do tamanho do vocabulário (onde residem 89% dos parâmetros do nosso baseline), treinado com ensino forçado para minimizar a entropia cruzada por token. O corte global de gradiente (:eqref:`eq_grad_clipping`) impede que picos explosivos de gradiente desestabilizem o treinamento sob altas taxas de aprendizado. Em *The Time Machine*, um embedding mais largo com dropout leva a RNN treinada com o SGD a $\approx 2.1$ bits por byte, empatando com um trigrama interpolado de Kneser–Ney: a RNN padrão treinada explora efetivamente apenas os últimos dois ou três tokens de contexto. A :numref:`sec_bptt` mede até onde seus gradientes alcançam.

<!--en:2294243a-->
## Exercícios

<!--en:fe189bae-->
1. **Separando o produto de entrada.** Sejam $\mathbf{X}_t \in \mathbb{R}^{b \times d}$ e $\mathbf{H}_{t-1} \in \mathbb{R}^{b \times h}$ a entrada e o estado na :eqref:`rnn_h_with_state`.
    1. Durante o treinamento, as entradas $\mathbf{X}_1, \ldots, \mathbf{X}_T$ de uma janela são todas conhecidas antes do cálculo do primeiro passo de tempo. Qual dos dois produtos $\mathbf{X}_t \mathbf{W}_{\textrm{xh}}$ e $\mathbf{H}_{t-1} \mathbf{W}_{\textrm{hh}}$ pode ser calculado para todos os $T$ passos em uma única multiplicação de matrizes, e quais são as formas de seus fatores? Qual produto deve permanecer dentro do laço sequencial sobre os passos de tempo, e por quê?
    1. Compare o trabalho por passo restante dentro do laço com o trabalho por passo da forma concatenada $[\mathbf{X}_t, \mathbf{H}_{t-1}]$. Durante a geração, a entrada no passo $t$ é o token gerado no passo $t-1$. A vantagem da forma separada se mantém nesse caso?
   :exlabel:`ex_rnn-input-product`

<!--en:f74cda98-->
1. **Viés de exposição.** O ensino forçado (:numref:`subsec_teacher-forcing`) condiciona cada passo de treinamento ao prefixo verdadeiro, ao passo que a geração condiciona cada passo às próprias saídas anteriores do modelo. Esse descompasso resultante é chamado de *viés de exposição* :cite:`Ranzato.Chopra.Auli.ea.2016`.
    1. Suponha que a geração amostre cada token da distribuição do próximo token do modelo e que o modelo atribua probabilidade $1 - \epsilon$ ao próximo token correto sempre que seu prefixo estiver correto. Qual é a probabilidade de que $T$ tokens gerados não contenham nenhum erro? Avalie esse valor para $\epsilon = 0.01$ e $T = 100$.
    1. A *amostragem programada* :cite:`Bengio.Vinyals.Jaitly.ea.2015` expõe o modelo às suas próprias saídas durante o treinamento: em cada passo, com certa probabilidade, a entrada é um token amostrado da previsão do modelo no passo anterior em vez do token verdadeiro. De qual propriedade do ensino forçado na qual a :numref:`subsec_teacher-forcing` se apoia essa técnica abre mão, e como isso altera o cálculo de uma janela de treinamento?

<!--en:33a7f09f-->
1. **Uma janela dentro de uma recorrência.** O $n$-grama neural lê uma janela fixa dos últimos $m$ embeddings de entrada. Tome $\phi$ como a identidade e $\mathbf{b}_\textrm{h} = \mathbf{0}$ na :eqref:`rnn_h_with_state`, e dê ao estado $h = md$ unidades.
    1. Escolha $\mathbf{W}_{\textrm{xh}}$ e $\mathbf{W}_{\textrm{hh}}$ de modo que, partindo de $\mathbf{H}_0 = \mathbf{0}$, o estado seja a concatenação $\mathbf{H}_t = [\mathbf{X}_t, \mathbf{X}_{t-1}, \ldots, \mathbf{X}_{t-m+1}]$ para todo $t \geq m$.
    1. Mostre que $\mathbf{W}_{\textrm{hh}}^m = \mathbf{0}$ e explique por que isso significa que nenhuma entrada mais antiga que $m$ passos afeta $\mathbf{H}_t$.
    1. Para $d = 256$ e $m = 20$, de quantas unidades de estado essa construção precisa? Explique o que uma RNN cujo estado tem apenas 256 unidades deve fazer em vez de armazenar a janela inteira.

<!--en:39513a7a-->
1. [code] **Consulta de embedding como produto.** Seja $\mathbf{E} \in \mathbb{R}^{|\mathcal{V}| \times d}$ uma tabela de embeddings, e suponha que $\mathbf{x}$ contenha os identificadores de tokens de um minilote de $b$ tokens.
    1. Calcule as entradas uma vez selecionando as linhas de $\mathbf{E}$ indexadas por $\mathbf{x}$ e outra vez como o produto da matriz one-hot $b \times |\mathcal{V}|$ de $\mathbf{x}$ por $\mathbf{E}$, e verifique que os dois resultados coincidem. Meça o tempo de execução de ambos para $|\mathcal{V}| \in \{10^3, 10^4, 10^5\}$ com $d = b = 256$, e indique como o tempo de execução de cada um cresce com $|\mathcal{V}|$.
    1. Diferencie a soma de todos os elementos das linhas selecionadas em relação a $\mathbf{E}$ por diferenciação automática. Quais linhas do gradiente são não nulas, e o que uma linha contém quando seu token ocorre várias vezes no minilote? Para $|\mathcal{V}| = 10^4$ e $b = 256$ identificadores sorteados uniformemente ao acaso, estime a fração de linhas que recebem um gradiente não nulo.

<!--en:4d502de9-->
1. **Paridade além de qualquer janela.** ● Seja $x_1, x_2, \ldots$ uma sequência de bits, e seja a saída desejada no passo $t$ a paridade de $x_1 + \cdots + x_t$.
    1. Mostre que nenhum modelo que leia apenas as últimas $m$ entradas pode produzir a saída correta em todos os passos de uma sequência mais longa que $m$, qualquer que seja o valor finito de $m$.
    1. Seja $\phi$ uma ativação de limiar. Construa uma RNN da forma da :eqref:`rnn_h_with_state` com duas unidades ocultas cuja saída seja igual à paridade em todos os passos, para qualquer comprimento de sequência. Forneça os pesos e mostre que uma única unidade oculta não é suficiente.
    1. Quantos bits de informação sobre $x_1, \ldots, x_t$ o estado oculto deve reter para que as saídas em todos os passos posteriores estejam corretas? Relacione isso à descrição do estado como um resumo de tamanho fixo com perdas na :numref:`subsec_rnn-constant-memory`.

<!--en:b449ffe5-->
1. [code] **Ablação do corte de gradiente.** `d2l.Trainer` aplica a projeção da :eqref:`eq_grad_clipping` sempre que `gradient_clip_val` é positivo.
    1. Registre a norma do gradiente antes do corte em cada atualização da primeira época e trace seu gráfico. Com que frequência o corte atua, e quando?
    1. A maioria das execuções sem corte desta seção apresentou saltos em `lr=4`. Reduza a taxa de aprendizado pela metade até que três execuções consecutivas sem corte treinem sem saltos na perplexidade de validação. Como a perplexidade de validação delas após dez épocas se compara à da execução com corte em `lr=4`? O que, portanto, o corte torna possível?
    1. Substitua $\tanh$ por ReLU em `RNNScratch` e treine novamente, com e sem corte. O corte ainda é necessário? Explique a diferença em relação à célula $\tanh$ em termos do intervalo de valores do estado oculto.

<!--en:cc145ae6-->
1. [code] **Histórico utilizável.** Cada janela de treinamento parte de um estado nulo, de modo que o modelo nunca é treinado para usar mais do que `num_steps` tokens de contexto, e a perda por posição mostrou que ele usa bem menos. `predict`, em contrapartida, transporta o estado ao longo de todo o prefixo e de cada token gerado. Avalie o modelo treinado em 512 tokens consecutivos de validação de duas maneiras: reiniciando o estado em zero a cada 32 tokens como no treinamento, e transportando o estado ao longo de todos os 512 tokens. Compare a entropia cruzada média das duas abordagens. O estado transportado ajuda, prejudica ou não faz diferença, e o que essa resposta revela sobre os estados que o modelo alcança além de seu horizonte de treinamento?

<!--en:afee1e6d-->
1. [code] **Adam.** Treine o modelo de embedding mais largo com o otimizador Adam da :numref:`sec_adam` em vez do SGD: crie uma subclasse de `RNNLMScratch`, sobrescreva `configure_optimizers` para retornar o Adam com taxa de aprendizado 0.003 e mantenha o corte em 1.
    1. Com `emb_dropout=0.2`, avalie os tokens `val[32:]` como na comparação acima e compare seus bits por byte com o modelo com o SGD, o trigrama e o 4-grama de Kneser–Ney, e a mistura da RNN com o trigrama em $\lambda = 0.5$.
    1. Registre a perda de validação após cada época, com `emb_dropout=0.1` e com 0.2. Em qual época ela é menor, e o que acontece depois disso?
    1. Meça novamente o quanto as linhas de embedding se deslocam durante o treinamento. Por que o Adam as desloca mais do que o SGD?

<!--en:03c85530-->
1. [code] **Tamanho do vocabulário e bits por byte.** ● Retreine o modelo com o embedding mais largo para `vocab_size` igual a 512, 1024, 2048 e 4096 em `d2l.TimeMachine`. O número de janelas depende do tamanho do vocabulário, portanto divida por fração: construa cada conjunto de dados uma vez para ler `n = len(data.X)` e depois construa-o novamente com `num_train=int(0.8 * n)` e `num_val=n - int(0.8 * n)`. (Definir `data.num_train` posteriormente pularia a etapa que mantém os tokens de validação fora dos alvos de treinamento.) Assim, cada modelo treina e valida aproximadamente no mesmo trecho de texto. Suas perplexidades por token não são comparáveis, portanto compare-os em bits por byte.
    1. Qual tamanho de vocabulário produz o menor número de bits por byte?
    1. Como as contagens de parâmetros da tabela de embeddings e da camada de saída, bem como o comprimento do corpus em tokens, mudam com o tamanho do vocabulário? Qual desses efeitos explica melhor a tendência que você mediu?

<!--en:3b35e499-->
1. [code] **Generalização entre livros.** ● Crie uma subclasse de `d2l.TimeMachine` e sobrescreva `_download` para retornar o texto de outro romance de H. G. Wells, como *The War of the Worlds* (ebook 36 do Projeto Gutenberg). Treine o tokenizador e o modelo nesse texto.
    1. Avalie o modelo em um trecho retido de seu próprio romance e em *The Time Machine*, codificando ambos com o tokenizador do novo romance. Reporte a perplexidade e os bits por byte para ambos.
    1. Escreva $s = \log_2(\textrm{ppl})$ para a surpresa por token e $b$ para os bytes por token de um texto avaliado, de modo que os bits por byte sejam $s / b$. A razão entre os bits por byte em *The Time Machine* (TM) e os bits por byte no texto retido do novo romance (own) se fatora como
       $$\frac{s_\textrm{TM}}{s_\textrm{own}} \cdot \frac{b_\textrm{own}}{b_\textrm{TM}}.$$
       O primeiro fator reflete as previsões do modelo e o segundo a compressão do tokenizador. Meça ambos os fatores. Qual deles fica mais distante de um?

<!--en:f1f28c08-->
[Discussões](https://d2l.discourse.group/t/336)

<!--en:f55f9823-->
[Discussões](https://d2l.discourse.group/t/486)

<!--en:a25c74e6-->
[Discussões](https://d2l.discourse.group/t/1052)

<!--en:63d2c5d7-->
[Discussões](https://d2l.discourse.group/t/18014)

<!--en:6096a66f-->
Redes Neurais Recorrentes<br>**recorrência com estado oculto · compartilhamento de pesos · memória constante · ensino forçado · corte de gradiente · comparação com Kneser–Ney · APIs de frameworks**

<!--en:c90cea75-->
::: {.slide title="Por Que Modelos Neurais de Janela Fixa Esbarram em um Horizonte"}

<!--en:726403da-->
[Motivação e Estado Autorregressivo Latente]{.kicker}

<!--en:9ad13ba0-->
- **Crescimento linear de parâmetros e corte rígido:** concatenar $m$ embeddings de largura $d$ acrescenta $d \times h$ pesos por defasagem ($+8{,}192$ em $d=64, h=128$) enquanto permanece cego ao token $t - m - 1$.

<!--en:a79209c3-->
- **Estado recorrente com pesos compartilhados:** uma **RNN** comprime o prefixo em um vetor de tamanho fixo $\mathbf{h}_t \in \mathbb{R}^h$ atualizado com pesos compartilhados a cada passo — mantendo constantes em $O(1)$ tanto os parâmetros quanto o custo por passo em qualquer comprimento $T$.

<!--en:1a8e05db-->
::: {.slide title="De uma Camada Oculta de MLP a um Estado Recorrente"}

<!--en:bac143a7-->
[Formulação da Camada Recorrente]{.kicker}

<!--en:6cfe2fa3-->
- **Convenções em minilote:** tamanho de lote $b$, largura de embedding $d$, tamanho do estado oculto $h$, tamanho do vocabulário $q = |\mathcal{V}|$ e não linearidade $\phi = \tanh$.

<!--en:53298d65-->
- **Cinco tensores compartilhados de parâmetros:** $(\mathbf{W}_{\textrm{xh}}, \mathbf{W}_{\textrm{hh}}, \mathbf{b}_{\textrm{h}}, \mathbf{W}_{\textrm{hq}}, \mathbf{b}_{\textrm{q}})$ são reutilizados em todos os passos de tempo a partir de $\mathbf{H}_0 = \mathbf{0}$.

<!--en:c1c8cb39-->
::: {.slide title="Desenrolando uma RNN no Tempo com Pesos Compartilhados"}

<!--en:73cb4c60-->
[Desenrolamento Temporal e Persistência do Estado]{.kicker}

<!--en:6b010e92-->
Desenrolada ao longo de $T$ passos de tempo, uma RNN é uma rede feedforward profunda de $T$ camadas em que todas as camadas compartilham pesos idênticos $(\mathbf{W}_{\textrm{xh}}, \mathbf{W}_{\textrm{hh}}, \mathbf{b}_{\textrm{h}})$:

<!--en:4cdc5a39-->
- **Rastro escalar 1D de um impulso:** considere $h_t = \tanh(x_t + 0.5\,h_{t-1})$ com $h_0 = 0$ e impulso $(x_1, x_2, x_3) = (1, 0, 0)$:
  - $t = 1$: $h_1 = \tanh(1 + 0) = 0.76$
  - $t = 2$: $h_2 = \tanh(0 + 0.5 \times 0.76) = 0.36$
  - $t = 3$: $h_3 = \tanh(0 + 0.5 \times 0.36) = 0.18$

<!--en:ab60d366-->
- **Persistência da memória recorrente:** mesmo depois que a entrada volta a $0$, o impulso inicial persiste ao longo do tempo, decaindo a uma taxa governada por $\mathbf{W}_{\textrm{hh}}$.

<!--en:49847cd2-->
::: {.slide title="Entradas Concatenadas vs. Projeções de Entrada em Lote"}

<!--en:951915fb-->
[Álgebra Linear e Otimização de Sistemas]{.kicker}

<!--en:63e0fdcd-->
- **Por que manter os dois produtos separados:** durante o treinamento com ensino forçado, todas as $T$ entradas da janela $\mathbf{X}_1, \ldots, \mathbf{X}_T$ são conhecidas de antemão.

<!--en:9f36cd84-->
- **Elevando $\mathbf{X}_{1:T}\mathbf{W}_{\textrm{xh}}$ para fora do laço:** os frameworks agrupam todas as $T$ projeções de entrada em uma única GEMM de GPU $(Tb \times d) \times (d \times h)$, deixando apenas $\mathbf{H}_{t-1}\mathbf{W}_{\textrm{hh}}$ dentro do laço sequencial em $t$.

<!--en:d3a520fb-->
::: {.slide title="Poder Expressivo e o Gargalo do Estado de 512 Bytes"}

<!--en:777f701a-->
[Poder Teórico vs. Gargalo de Sistemas]{.kicker}

<!--en:9f931c92-->
Substituir uma janela finita por um estado oculto recursivo cria uma contrapartida fundamental entre **alcance de horizonte ilimitado** e **largura de banda finita do estado**:

<!--en:3843e6a1-->
- **Tarefas impossíveis para qualquer janela finita $m$ (paridade):** suponha que um modelo precise informar em cada passo $t$ se a soma acumulada de bits $x_1 + \cdots + x_t$ é par ou ímpar. Inverter o bit $x_{t-m}$ inverte a paridade verdadeira no passo $t$ sem alterar os últimos $m$ bits $(x_{t-m+1}, \ldots, x_t)$, de modo que *todo* modelo de janela $m$ falha em sequências de comprimento $T > m$. Uma RNN de limiar com 2 unidades resolve a paridade para $T$ arbitrário.

<!--en:3e085b58-->
- **Consumo constante de memória de 512 bytes:** como $\mathbf{H}_t$ depende apenas de $(\mathbf{H}_{t-1}, \mathbf{X}_t)$, ativações mais antigas podem ser descartadas na inferência. Com $h = 128$ unidades `float32`, todo o estado de uma sequência ocupa **$128 \times 4 = 512$ bytes**, tenha o prefixo 10 tokens ou $10^6$ tokens.

<!--en:a36e095e-->
- **O gargalo de compressão com perdas:** todo detalhe lembrado de todo o passado precisa espremer-se nesses 512 bytes — registrar nova informação inevitavelmente sobrescreve dimensões mais antigas do estado (diferentemente da atenção, cujo cache KV cresce como $O(T)$).

<!--en:932be8f3-->
::: {.slide title="Arquitetura do Modelo de Linguagem RNN e Ensino Forçado"}

<!--en:0f5dca6b-->
[Pipeline de Ponta a Ponta do Modelo de Linguagem]{.kicker}

<!--en:46e1b6a8-->
Um modelo de linguagem RNN envolve a célula recorrente entre uma tabela de embeddings de entrada $\mathbf{E} \in \mathbb{R}^{|\mathcal{V}| \times d}$ e uma camada de saída do tamanho do vocabulário $(\mathbf{W}_{\textrm{hq}}, \mathbf{b}_{\textrm{q}})$:

<!--en:7b93c8b3-->
- **Pipeline direto passo a passo:**
  1. **Consulta de embedding:** os IDs de tokens $\mathbf{x}_t \in \{0, \ldots, |\mathcal{V}|-1\}^b$ selecionam as linhas $\mathbf{X}_t = \mathbf{E}[\mathbf{x}_t] \in \mathbb{R}^{b \times d}$ (equivalente à multiplicação one-hot $\textrm{one\_hot}(\mathbf{x}_t)\mathbf{E}$ em $O(1)$ sem multiplicar zeros).
  2. **Atualização do estado recorrente:** $\mathbf{H}_t = \tanh(\mathbf{X}_t\mathbf{W}_{\textrm{xh}} + \mathbf{H}_{t-1}\mathbf{W}_{\textrm{hh}} + \mathbf{b}_{\textrm{h}}) \in \mathbb{R}^{b \times h}$.
  3. **Distribuição do próximo token:** $\hat{\mathbf{P}}_{t+1} = \textrm{softmax}(\mathbf{H}_t\mathbf{W}_{\textrm{hq}} + \mathbf{b}_{\textrm{q}}) \in \mathbb{R}^{b \times |\mathcal{V}|}$.

<!--en:517d60a2-->
- **Ensino forçado:** durante o treinamento, o passo $t$ recebe sempre o **token verdadeiro** $x_t$ do corpus, permitindo avaliar em uma única passagem todas as $T$ perdas de entropia cruzada da janela.

<!--en:31bbf4e0-->
::: {.slide title="Onde Realmente Estão os Parâmetros e os FLOPs?"}

<!--en:e96758c3-->
[Contabilidade de Parâmetros e Computação]{.kicker}

<!--en:19362e71-->
- **Modelo baseline ($|\mathcal{V}| = 1{,}027, d = 64, h = 128$):** total de $222{,}915$ parâmetros e $156{,}032$ multiplicações-adições (MACs) por token.

<!--en:6698858e-->
- **A célula recorrente é minúscula ($11.1\%$ dos parâmetros):** $\mathbf{W}_{\textrm{xh}}$ ($8{,}192$) e $\mathbf{W}_{\textrm{hh}} + \mathbf{b}_{\textrm{h}}$ ($16{,}512$) somam apenas $24{,}704$ parâmetros e $15.8\%$ da computação.

<!--en:7e7dfc01-->
- **Camadas de vocabulário dominam ($88.9\%$ dos parâmetros):** o embedding $\mathbf{E}$ ($65{,}728$ parâmetros, coleta $O(1)$) e a projeção de saída $\mathbf{W}_{\textrm{hq}} + \mathbf{b}_{\textrm{q}}$ ($132{,}483$ parâmetros, $84.2\%$ dos FLOPs) dominam o orçamento.

<!--en:ffed11ca-->
::: {.slide title="Implementando a Célula Recorrente do Zero"}

<!--en:c8bf2621-->
[Implementação do Zero]{.kicker}

<!--en:9115e713-->
`RNNScratch` inicializa $\mathbf{W}_{\textrm{xh}}, \mathbf{W}_{\textrm{hh}} \sim \mathcal{N}(0, \sigma^2)$ com $\sigma = 0.01$ (de modo que o raio espectral inicial $\rho(\mathbf{W}_{\textrm{hh}}) \approx \sigma\sqrt{h} \approx 0.11$, garantindo decaimento inicial estável) e percorre em laço o eixo temporal inicial de `inputs` de forma `(num_steps, batch_size, num_inputs)`:

<!--en:70f8ce36-->
::: {.slide title="Implementando a Célula Recorrente do Zero (cont.)"}

<!--en:c8bf2621-2-->
[Implementação do Zero]{.kicker}

<!--en:e10119c5-->
::: {.slide title="Consulta de Embeddings e Projeção de Saída em Lote"}

<!--en:e1ca47f7-->
[Encapsulador do Modelo de Linguagem do Zero]{.kicker}

<!--en:d7067204-->
`RNNLMScratch` transpõe os IDs de tokens `X` de forma `(b, T)` para `(T, b)` com tempo na frente antes de indexar `self.E` ($\mathcal{N}(0, 1)$), executa `self.rnn` e projeta todos os estados ocultos empilhados `(b, T, h)` nos logits `(b, T, |V|)` em um único produto matricial em lote:

<!--en:21d77543-->
::: {.slide title="Consulta de Embeddings e Projeção de Saída em Lote (cont.)"}

<!--en:e1ca47f7-2-->
[Encapsulador do Modelo de Linguagem do Zero]{.kicker}

<!--en:c9f625f4-->
**Verificando a perplexidade inicial:** como $\mathbf{W}_{\textrm{hq}} \sim \mathcal{N}(0, 0.01^2)$ e $\mathbf{b}_{\textrm{q}} = \mathbf{0}$, um modelo não treinado produz logits próximos de zero, resultando em probabilidades uniformes $1/|\mathcal{V}|$, entropia cruzada $\approx \log(1{,}027) = 6.93$ nats e perplexidade inicial $\approx 1{,}027$.

<!--en:0b186194-->
::: {.slide title="O Corte Global da Norma do Gradiente Estabiliza Atualizações"}

<!--en:757b4dd3-->
[Salvaguarda de Otimização]{.kicker}

<!--en:2d773ca4-->
- **Projeção radial na bola:** limita a norma euclidiana global do gradiente $\|\mathbf{g}\|$ em $\theta$ sem distorcer a direção da atualização, impedindo que picos raros do jacobiano arremessem os pesos para fora da bacia de atração.

<!--en:5aa28271-->
::: {.slide title="Treinando o Baseline da RNN Simples com Corte"}

<!--en:8bdc3a27-->
[Treinamento do Baseline e Avaliação em Bits por Byte]{.kicker}

<!--en:1acf68fb-->
Treinamos o baseline de 222 915 parâmetros ($d = 64, h = 128$, sem dropout) em $50{,}000$ janelas sobrepostas de 32 tokens (`batch_size = 1024`) por 10 épocas do SGD em $\eta = 4$ com corte global de gradiente em $\theta = 1$:

<!--en:0f733eff-->
- **Estados de janela truncados:** cada janela de 32 tokens inicializa $\mathbf{H}_0 = \mathbf{0}$, limitando a retropropagação a 32 passos.

<!--en:16056a85-->
- **Convergência:** a perplexidade de validação cai de $1{,}027$ para cerca de $85$–$100$ após uma primeira época turbulenta; uma perplexidade de $95$ corresponde a $\log_2(95) / 2.78 \approx 2.36$ bits por byte (enquanto a perda de treinamento cai mais rápido conforme os 223k parâmetros sobreajustam os 50k tokens).

<!--en:dd764c09-->
::: {.slide title="Ablação: Instabilidade Catastrófica Sem Corte"}

<!--en:041e3e39-->
[Por Que o Corte de Gradiente É Essencial]{.kicker}

<!--en:fcd810ea-->
Para isolar o efeito do corte de gradiente, treinamos três novas instâncias sem corte exatamente do mesmo modelo em $\eta = 4$ e traçamos suas trajetórias de perplexidade de validação contra o baseline com corte:

<!--en:7da81cf4-->
- **Picos violentos:** sem o corte em $\theta = 1$, passos explosivos de gradiente arremessam os parâmetros para fora da bacia, em algumas execuções elevando a perplexidade de validação muito além do nível não treinado de $1{,}027$.

<!--en:da3e44c7-->
- **Convergência final instável:** a maioria das execuções sem corte em $\eta = 4$ termina acima do dobro da perplexidade do modelo com corte.

<!--en:0d4aa0ef-->
::: {.slide title="Por Que Linhas Esparsas de Embedding Mal se Movem sob o SGD"}

<!--en:d4759d1a-->
[Diagnosticando o Gargalo de Embeddings no SGD]{.kicker}

<!--en:03bb7cbf-->
Medir a distância euclidiana relativa $\|\mathbf{E}_{i,\textrm{final}} - \mathbf{E}_{i,\textrm{init}}\| / \|\mathbf{E}_{i,\textrm{init}}\|$ ao longo de todas as 1027 linhas de $\mathbf{E}$ após 10 épocas do SGD expõe um gargalo marcante de otimização:

<!--en:988550c2-->
- **Acumulação esparsa vs. densa de gradiente:** pesos densos $(\mathbf{W}_{\textrm{xh}}, \mathbf{W}_{\textrm{hh}}, \mathbf{W}_{\textrm{hq}})$ acumulam contribuições de gradiente de todas as $b \times T = 1{,}024 \times 32 = 32{,}768$ posições de tokens do minilote, enquanto a linha de embedding $\mathbf{E}_i$ recebe gradiente *apenas* das poucas posições em que o token $i$ aparece.

<!--en:2d97b70a-->
- **Por que o SGD de passo uniforme trava em $\mathbf{E}$:** dividir por $32{,}768$ deixa linhas de tokens raros e de frequência média com atualizações minúsculas (a linha média move-se cerca de $4\%$ de seu comprimento em 10 épocas), fazendo $\mathbf{E}$ atuar em grande medida como uma projeção aleatória congelada (otimizadores adaptativos como o Adam reescalonam a variância por coordenada para mover $\mathbf{E}$ rapidamente).

<!--en:f86eaf3c-->
- **Solução dentro do SGD:** alargar a base aleatória de embeddings de $d = 64 \to 512$ para que $\mathbf{W}_{\textrm{xh}}$ disponha de atributos $8\times$ mais ricos para ler, e adicionar dropout (`emb_dropout = 0.1`, `dropout = 0.5`) para conter o sobreajuste.

<!--en:fdbb9a50-->
::: {.slide title="Embeddings Mais Largos + Dropout Atingem ~2.1 Bits/Byte"}

<!--en:7263ceb7-->
[Modelo Mais Largo Regularizado]{.kicker}

<!--en:56062106-->
Treinar `RNNLMScratch` com $d = 512$, $h = 128$, `emb_dropout = 0.1` e `dropout = 0.5` ($740{,}355$ parâmetros) exatamente sob o mesmo escalonamento do SGD ($\eta = 4, \theta = 1$, 10 épocas) reduz a perplexidade de validação em um terço:

<!--en:8b74c607-->
- **Sobreajuste contido:** diferentemente do baseline não regularizado de $d = 64$, o dropout mantém próximas as curvas de treinamento e validação: após 10 épocas as perdas diferem em cerca de $0.3$ nats em vez de cerca de $1$.

<!--en:6a0ce83a-->
- **Ganho na validação:** a perplexidade de validação cai de $85\text{--}100$ para $\sim 60$, reduzindo os bits por byte de $2.3\text{--}2.4$ para $\mathbf{\approx 2.1\text{ bpb}}$.

<!--en:f5b49679-->
::: {.slide title="Comparando a RNN contra n-Gramas de Kneser–Ney"}

<!--en:eb709ea0-->
[Baselines Neurais vs. Clássicos por Contagem]{.kicker}

<!--en:7cd6c4d9-->
Como nossa RNN treinada ($\approx 2.1$ bpb) se compara com $n$-gramas interpolados de Kneser–Ney ($n = 2, 3, 4$) treinados exatamente nos mesmos 50 000 tokens BPE e avaliados em `val[32:]`?

<!--en:9bbd125c-->
- **Um empate virtual em $\approx 2.1$ bpb:** a RNN com janela de 32 tokens fica lado a lado com o trigrama ($2.09$ bpb) e o 4-grama ($2.08$ bpb) de Kneser–Ney, que olham apenas 2 ou 3 tokens para trás.

<!--en:869ade2a-->
- **Erros complementares (Mikolov et al., 2011):** mesmo com bpb global quase idêntico, a RNN (representações semânticas contínuas) e Kneser–Ney (especificidade lexical exata) superam um ao outro em $\approx 50\%$ dos tokens de validação; uma mistura $50/50$, $0.5\,P_{\textrm{RNN}} + 0.5\,P_{\textrm{KN}}$, melhora sobre o trigrama isolado em $\approx 0.06$ bpb.

<!--en:3429193f-->
::: {.slide title="Diagnosticando o Horizonte Efetivo de Contexto da RNN"}

<!--en:73a61aa9-->
[Por Que a RNN Empatou com o Trigrama]{.kicker}

<!--en:e5c35f8b-->
Para descobrir por que uma rede recorrente alimentada com 32 tokens de histórico não conseguiu abrir vantagem sobre um 3-grama, traçamos os bits por byte de validação separadamente em cada posição da janela $k \in \{1, \ldots, 32\}$ (em que a posição $k$ condiciona sobre $k$ tokens de contexto):

<!--en:583234c1-->
- **Queda acentuada de $k = 1 \to 2$, depois estabilidade:** a perda de validação cai de $\approx 2.3$ bpb com 1 token de contexto para $\approx 2.14$ bpb com 2 tokens, ganha mais $0.01$–$0.02$ em 3 e então **permanece plana em $\approx 2.12$ bpb da posição 4 até a posição 32**.

<!--en:f6962e48-->
- **Duas causas candidatas, não separadas aqui:** *otimização*: os gradientes enfraquecem a cada passo para trás (§{sec_bptt}); *dados*: as contagens de Kneser–Ney, que não usam gradientes, saturam no mesmo ponto ($2.24 \to 2.09 \to 2.08$ bpb para $n = 2, 3, 4$), de modo que 50 000 tokens talvez contenham pouco sinal de alcance maior.

<!--en:16b90f70-->
::: {.slide title="Geração Autorregressiva de Texto e Ciclos Gulosos"}

<!--en:7ef1b2c5-->
[Inferência e Comportamento em Rollout]{.kicker}

<!--en:fda9e23c-->
O método `predict` executa primeiro um **laço de aquecimento de prefixo**, fornecendo os tokens do prompt do usuário um a um para construir $\mathbf{H}_t$, e em seguida executa um **laço de geração autorregressiva**, realimentando cada token recém-escolhido como a entrada do passo seguinte:

<!--en:59633459-->
::: {.slide title="Geração Autorregressiva de Texto e Ciclos Gulosos (cont.)"}

<!--en:7ef1b2c5-2-->
[Inferência e Comportamento em Rollout]{.kicker}

<!--en:ed338989-->
**Por que a decodificação gulosa (`temperature=0.0`) entra em ciclo:** como tanto a atualização recorrente quanto $\operatorname*{argmax}_i o_i$ são funções determinísticas, assim que o estado oculto $\mathbf{H}_t$ revisita um estado próximo ao de uma frase anterior, a trajetória trava em um ciclo periódico infinito (§{sec_decoding}).

<!--en:1bfd8d04-->
::: {.slide title="Implementação Concisa com Kernels de RNN do Framework"}

<!--en:c8e3e606-->
[APIs de Alto Nível do Framework]{.kicker}

<!--en:951e58f9-->
A camada de RNN embutida do framework substitui nosso laço Python `for X in inputs:` por um kernel fundido:

<!--en:aca3e9b6-->
::: {.slide title="Implementação Concisa com Kernels de RNN do Framework (cont.)"}

<!--en:c8e3e606-2-->
[APIs de Alto Nível do Framework]{.kicker}

<!--en:6239515a-->
`RNNLM` substitui as camadas pela tabela de embeddings e pela camada densa embutidas:

<!--en:734a4434-->
::: {.slide title="Verificando o Treinamento e a Perplexidade do RNNLM Conciso"}

<!--en:748522a6-->
[Equivalência e Aceleração]{.kicker}

<!--en:c98e6cbc-->
Equiparar as inicializações de pesos ($\mathcal{N}(0, 0.01^2)$ para os pesos da célula e de saída, $\mathcal{N}(0, 1)$ para os embeddings) reproduz a perplexidade de validação ($\sim 60$) e o rollout guloso cíclico em uma fração do tempo de execução do laço em Python:

<!--en:371888f4-->
::: {.slide title="Teste de Conceitos: Formas, Escalonamento e Horizonte de Contexto"}

<!--en:929b7671-->
[Teste de Conceitos]{.kicker}

<!--en:4c864519-->
Teste seu domínio sobre o escalonamento de parâmetros em RNNs, projeções em lote e combinação de modelos:

<!--en:c7ca82ea-->
1. **Dobrando a dimensão do estado oculto ($h: 128 \to 256$):** se dobrarmos $h$ de $128$ para $256$ mantendo $d = 64$ e $|\mathcal{V}| = 1{,}027$, por qual fator exato ($1\times, 2\times, 4\times$) escalam as contagens de parâmetros de (a) $\mathbf{E}$, (b) $\mathbf{W}_{\textrm{xh}}$ e $\mathbf{W}_{\textrm{hq}}$ e (c) $\mathbf{W}_{\textrm{hh}}$?

<!--en:c37d0441-->
2. **Projeção de entrada em lote no treinamento vs. na inferência:** durante o treinamento com ensino forçado em uma janela de $T = 32$ passos, podemos calcular $\mathbf{X}_{1:T}\mathbf{W}_{\textrm{xh}}$ para todos os 32 passos em um único produto matricial antes do laço temporal. Por que essa otimização *não* se aplica durante 32 passos de geração autorregressiva de texto?

<!--en:197be394-->
3. **Por que uma mistura de probabilidades 50/50 delimita a surpresa:** suponha que no token $A$, $P_{\textrm{RNN}}(A) = 0.50$ e $P_{\textrm{KN}}(A) = 0.02$, enquanto no token $B$, $P_{\textrm{RNN}}(B) = 0.02$ e $P_{\textrm{KN}}(B) = 0.50$. Compare o total de bits de surpresa $-\log_2 P(A) - \log_2 P(B)$ de cada modelo isolado com sua mistura linear $P_{\textrm{mix}} = \frac{1}{2}P_{\textrm{RNN}} + \frac{1}{2}P_{\textrm{KN}}$.

<!--en:3e03515d-->
::: {.slide title="Teste de Conceitos: Formas, Escalonamento e Horizonte de Contexto (Respostas)"}

<!--en:929b7671-2-->
[Teste de Conceitos]{.kicker}

<!--en:557b98b6-->
**Respostas:**

<!--en:5d07996c-->
1. **(a) $1\times$** ($\mathbf{E} \in \mathbb{R}^{|\mathcal{V}| \times d}$ independe de $h$); **(b) $2\times$** ($\mathbf{W}_{\textrm{xh}} \in \mathbb{R}^{d \times h}$ e $\mathbf{W}_{\textrm{hq}} \in \mathbb{R}^{h \times |\mathcal{V}|}$ escalam linearmente com $h$); **(c) $4\times$** ($\mathbf{W}_{\textrm{hh}} \in \mathbb{R}^{h \times h}$ escala quadraticamente como $h^2$: $16{,}384 \to 65{,}536$).

<!--en:41ccc705-->
2. **Dependência causal sequencial:** durante a geração, o token de entrada $x_{t+1}$ não é conhecido até que o passo $t$ termine de calcular $\mathbf{H}_t$, projetar $\mathbf{O}_t$ e amostrar $x_{t+1}$.

<!--en:201bf774-->
3. **Isolados:** $-\log_2(0.50) - \log_2(0.02) \approx 1.00 + 5.64 = 6.64\text{ bits}$ para cada modelo. **Mistura:** $P_{\textrm{mix}}(A) = P_{\textrm{mix}}(B) = 0.26$, custando $2 \times (-\log_2 0.26) \approx 3.89\text{ bits}$ ($2.75$ bits economizados, pois $\frac{1}{2}(p+q) \ge \frac{1}{2}\max(p,q)$ nunca paga mais que $1$ bit além do melhor especialista).

<!--en:a7226355-->
::: {.slide title="Resumo: Modelos de Linguagem com RNN em um Relance"}

<!--en:408fcbdb-->
[Principais Conclusões da Seção]{.kicker}

<!--en:85e4e35f-->
| Componente / mecanismo | Forma matemática | Formas ($b, T, d, h, \lvert\mathcal{V}\rvert$) | Ideia central de sistemas e estatística |

<!--en:6420688d-->
| **Consulta de embedding** | $\mathbf{X}_t = \mathbf{E}[\mathbf{x}_t] = \textrm{one\_hot}(\mathbf{x}_t)\mathbf{E}$ | $\mathbf{E}: (\lvert\mathcal{V}\rvert, d)$, $\mathbf{X}: (T, b, d)$ | Coleta de linha em $O(1)$; gradientes esparsos sob o SGD deslocam linhas raras lentamente |

<!--en:a53d8398-->
| **Atualização recorrente de estado** | $\mathbf{H}_t = \tanh(\mathbf{X}_t\mathbf{W}_{\textrm{xh}} + \mathbf{H}_{t-1}\mathbf{W}_{\textrm{hh}} + \mathbf{b}_{\textrm{h}})$ | $\mathbf{W}_{\textrm{xh}}: (d, h)$, $\mathbf{W}_{\textrm{hh}}: (h, h)$, $\mathbf{H}_t: (b, h)$ | $11\%$ dos parâmetros do baseline; estado de $512$ bytes por sequência em qualquer comprimento $T$ |

<!--en:d2353111-->
| **Projeção de saída** | $\mathbf{O}_t = \mathbf{H}_t\mathbf{W}_{\textrm{hq}} + \mathbf{b}_{\textrm{q}}$, $\hat{\mathbf{P}}_{t+1} = \textrm{softmax}(\mathbf{O}_t)$ | $\mathbf{W}_{\textrm{hq}}: (h, \lvert\mathcal{V}\rvert)$, $\mathbf{O}: (b, T, \lvert\mathcal{V}\rvert)$ | $59\%$ dos parâmetros do baseline e $84\%$ dos MACs por token escalam com $\lvert\mathcal{V}\rvert$ |

<!--en:fc9ff7c6-->
| **Corte global de gradiente** | $\mathbf{g} \leftarrow \min(1, \theta / \|\mathbf{g}\|)\mathbf{g}$ | Norma global $\|\mathbf{g}\|$ sobre todo $\Theta$ | Impede que picos explosivos do jacobiano arruínem os pesos em $\eta = 4$ |

<!--en:89b1cd36-->
| **Horizonte efetivo de contexto** | Perda na posição $k \in \{1, \ldots, 32\}$ da janela | Estável em $\approx 2.12$ bpb para $k \ge 4$ | RNN $\tanh$ padrão empata com 3-grama de Kneser–Ney: usa apenas os últimos 2–3 tokens (gradientes atenuados, dados limitados ou ambos) |
