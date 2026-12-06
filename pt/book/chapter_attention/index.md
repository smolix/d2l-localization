<!--en:837bd13b-->
# Atenção

<!--en:86a1bc05-->
Os modelos recorrentes do :numref:`chap_rnn` leem uma sequência um token por vez e comprimem tudo o que viram em um estado oculto de tamanho fixo. Se uma predição perto do final de um documento longo depender de um detalhe do primeiro parágrafo, a rede recorrente terá precisado gravar esse detalhe em seu estado oculto muito antes de saber que ele seria necessário. Em vez de comprimir o histórico em um único vetor, pode uma rede manter uma representação em cada posição e recuperar apenas o que a predição atual exige?

<!--en:07ae40d2-->
A *atenção* faz exatamente isso. Em cada busca, um vetor de *consulta* representando o que a posição atual procura é pontuado contra um vetor de *chave* em cada posição candidata. Um softmax converte essas pontuações em pesos não negativos que somam um, e a camada retorna a média ponderada dos vetores de *valor* armazenados nessas posições. Como uma média ponderada é diferenciável, a descida de gradiente pode treinar de ponta a ponta as projeções que produzem consultas, chaves e valores. Executar várias dessas buscas em paralelo resulta na *atenção multicabeça*. Introduzida na tradução automática neural para que um decodificador pudesse consultar diretamente cada palavra de origem :cite:`Bahdanau.Cho.Bengio.2014`, a atenção tornou-se a única operação de mistura entre posições no Transformer :cite:`Vaswani.Shazeer.Parmar.ea.2017`.

<!--en:ffdd19f3-->
Substituir a recorrência pela busca entre todos os pares introduz três novos desafios:

<!--en:1cf1e970-->
1. **Cegueira à ordem:** uma soma ponderada é invariante a permutações de suas entradas, de modo que a informação posicional precisa ser injetada explicitamente.

<!--en:b0f30b52-->
2. **Escalonamento quadrático:** pontuar todos os pares de $n$ tokens exige $O(n^2)$ operações e memória, motivando tanto kernels exatos cientes de E/S quanto aproximações subquadráticas.

<!--en:4e253e03-->
3. **Interpretação mecanicista:** os pesos de atenção mostram *onde* uma cabeça lê, e não *qual* função ela calcula ao longo das camadas.

<!--en:4bce203b-->
As três primeiras seções constroem a camada: busca diferenciável chave–valor (:numref:`sec_queries-keys-values`), pontuação de produto escalar escalonado e mascaramento booleano (:numref:`sec_attention-scoring-functions`) e autoatenção multicabeça (:numref:`sec_multihead-attention`). A :numref:`sec_positional-information` trata a ordem da sequência por meio de codificações posicionais absolutas, rotacionais (RoPE) e relativas (ALiBi). As duas seções seguintes tratam a escala computacional: a :numref:`sec_attention-at-scale` deduz kernels em blocos de softmax online (FlashAttention) que evitam materializar a matriz de pontuações $n \times n$, e a :numref:`sec_windowed-linear-attention` examina variantes de janela deslizante e de atenção linear. Por fim, a :numref:`sec_what-attention-computes` analisa circuitos treinados de atenção através do fluxo residual, das decomposições QK/OV e das cabeças de indução de duas camadas, e a :numref:`sec_attention-further-reading` revisa extensões e a literatura primária.

<!--en:41cabfbb-->
Leitores que seguem diretamente ao :numref:`chap_transformers` precisam apenas das quatro primeiras seções e da formulação de fluxo residual no início da :numref:`sec_what-attention-computes`; as seções sobre custo computacional podem ser lidas em conjunto com a :numref:`sec_kv-cache` e com o :numref:`chap_modern_rnn`.

<!--en:bb504911-->
Mecanismos de Atenção: Recuperação Diferenciável Baseada em Conteúdo<br>**consultas, chaves e valores · produto escalar escalonado · multicabeça e GQA · RoPE e ALiBi · FlashAttention · atenção linear · circuitos**

<!--en:359d614e-->
::: {.slide title="Dos Gargalos de Estado Fixo à Busca Direta"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:451a4c71-->
- **O gargalo recorrente:** um modelo de largura $d = 768$ (GPT-2 small) lendo $n = 1{,}024$ tokens comprime $1{,}024 \times 768 \approx 786{,}000$ números de histórico em $768$ floats ao longo de uma cadeia de gradientes de $O(n)$ passos.

<!--en:4aaa32a2-->
- **Recuperação baseada em conteúdo:** mantenha uma representação em cada posição e recupere o contexto relevante sob demanda.

<!--en:68e80f47-->
- **Busca suave diferenciável:** substitua a correspondência descontínua de banco de dados por uma média ponderada via softmax dos valores armazenados, treinável de ponta a ponta por retropropagação.

<!--en:91807bca-->
::: {.slide title="A Primitiva Central: Consultas, Chaves e Valores"}

<!--en:053f73b8-->
[Mecanismo Central]{.kicker}

<!--en:8abcaa58-->
- **Três papéis distintos:** cada busca compara uma **consulta** $\mathbf{q} \in \mathbb{R}^d$ (o que a posição atual procura) contra $m$ **chaves** $\mathbf{k}_i \in \mathbb{R}^d$ (o que cada posição candidata oferece).

<!--en:79df554e-->
- **Mistura convexa de valores:** pontuações de compatibilidade $a(\mathbf{q}, \mathbf{k}_i)$ passam por um softmax para formar pesos não negativos $\alpha_i$ que somam $1$:
  $$\textrm{Attention}(\mathbf{q}, \mathcal{D}) = \sum_{i=1}^m \alpha(\mathbf{q}, \mathbf{k}_i)\,\mathbf{v}_i$$

<!--en:92664e51-->
- **Cabeças em paralelo:** uma busca forma uma **cabeça** de atenção; executar $H$ cabeças lado a lado permite que um token recupere múltiplos argumentos de uma só vez.

<!--en:058f7782-->
![A busca suave pontua uma consulta contra chaves e retorna uma combinação convexa de valores.](../img/mdl-attention-soft-lookup.svg){.nostretch width=100%}

<!--en:04721d10-->
::: {.slide title="Três Desafios Criados pela Busca entre Todos os Pares"}

<!--en:a83731ae-->
[Contrapartidas Arquiteturais]{.kicker}

<!--en:1763c6c1-->
- **1. Cegueira à ordem:** uma soma ponderada $\sum_i \alpha_i \mathbf{v}_i$ é invariante a permutações e ignora a ordem das palavras, exigindo tabelas absolutas, **RoPE** ou **ALiBi** (**§{sec_positional-information}**).

<!--en:d74f2d0e-->
- **2. Custo quadrático:** pontuar todos os pares de $n$ tokens custa $\Theta(n^2 d)$ FLOPs e memória ingênua $O(n^2)$ ($64\text{ GiB}$ em $n=128\text{K}$), motivando o **FlashAttention** (**§{sec_attention-at-scale}**), janelas e **atenção linear** (**§{sec_windowed-linear-attention}**).

<!--en:022fa63b-->
- **3. Opacidade mecanicista:** os pesos de atenção mostram *para onde* uma cabeça olha, e não *qual* função ela calcula no fluxo residual via **circuitos QK/OV** (**§{sec_what-attention-computes}**).

<!--en:0ff6467b-->
::: {.slide title="Arquitetura e Roteiro do Capítulo §{num:chap_attention}"}

<!--en:99e0030a-->
[Roteiro do Capítulo]{.kicker}

<!--en:c19c3523-->
- **Parte 1: construir a camada (§§{sec_queries-keys-values}–§{num:sec_multihead-attention}):** busca suave chave–valor, pooling com kernel de Nadaraya–Watson, pontuação de produto escalar escalonado por $1/\sqrt{d}$, álgebra de máscaras booleanas e atenção multicabeça e de consultas agrupadas.

<!--en:6adc4d8f-->
- **Parte 2: ordem da sequência (§{sec_positional-information}):** equivariância a permutações, rotações senoidais, **RoPE**, **ALiBi** e extensão zero-shot de contexto.

<!--en:7bce3df4-->
- **Partes 3 e 4: escala e circuitos (§§{sec_attention-at-scale}–§{num:sec_what-attention-computes}):** softmax online em blocos (**FlashAttention**), janelas deslizantes, recorrências de atenção linear e **cabeças de indução** de duas camadas.

<!--en:72b72fbb-->
::: {.slide title="Benchmarks Executáveis e Guia de Estudo"}

<!--en:05adf916-->
[Fio Pedagógico]{.kicker}

<!--en:5bb5449d-->
Cada seção testa suas afirmações em um benchmark executável e conta FLOPs e bytes exatos em uma cabeça de referência do GPT-2 small ($d = 768, H = 12, d_h = 64$):

<!--en:d79273b6-->
| Seção | Modelo / benchmark executável | Principal conclusão quantitativa |

<!--en:ba5609c8-->
| **§{sec_queries-keys-values}–§{num:sec_attention-scoring-functions}** | Regressão 1D de Nadaraya–Watson; tarefa de permutação `ToyAligner` | A largura de banda $\sigma$ e $1/\sqrt{d}$ atuam como temperaturas do softmax que evitam saturação de gradientes |

<!--en:2e74e22e-->
| **§{sec_multihead-attention}** | *“Alice gave Bob the book”*; tarefa gaussiana **copiar-ambos** | Uma cabeça incorre em EQM relativo $\ge 1/2$; duas cabeças atingem $\sim 10^{-7}$ com os mesmos $4d^2$ parâmetros |

<!--en:d443cbff-->
| **§{sec_positional-information}** | `TinyCharLM` em bytes do WikiText-103 ($n = 128$ $\to$ $512$) | O RoPE obtém a menor perplexidade na faixa ($7.3$); interpolação de pares lentos recupera contexto $4\times$ maior |

<!--en:446d11f9-->
| **§{sec_attention-at-scale}–§{num:sec_windowed-linear-attention}** | Softmax online em fatias; Flash/FlexAttention fundido até $n = 32\text{K}$ | O softmax online reduz a memória de $O(n^2)$ para $O(n)$; janela $w = 128$ rende aceleração $> 30\times$ |

<!--en:e6b7ec00-->
| **§{sec_what-attention-computes}** | `TinyCharLM` em padrões aleatórios repetidos de período variável | Dois blocos aprendem indução em contexto ($\sim 90\%$ de acurácia); um bloco estagna em $\sim 10\%$ |

<!--en:fd9600fe-->
**Caminho rápido para o Capítulo §{num:chap_transformers} (Transformers):** leia as **§{sec_queries-keys-values}–§{num:sec_positional-information}** e a abertura sobre fluxo residual da **§{sec_what-attention-computes}**; estude as **§{sec_attention-at-scale}–§{num:sec_windowed-linear-attention}** em conjunto com cache KV e RNNs modernas.
