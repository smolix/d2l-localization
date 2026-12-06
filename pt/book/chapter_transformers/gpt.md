<!--en:e6e75e3c-->
# Modelos de Linguagem Apenas com Decodificador (GPT)

<!--en:944e72b3-->
Um único `TransformerBlock` (:numref:`sec_transformer-block`) mapeia uma sequência de representações de tokens de dimensão $d$ em uma sequência de mesma forma $(B, T, d)$. Para transformar uma pilha de blocos Transformer causais em um **Generative Pre-trained Transformer (GPT)** autorregressivo :cite:`Radford.Narasimhan.Salimans.ea.2018,Radford.Wu.Child.ea.2019,brown2020language`, envolvemos $L$ blocos entre duas camadas de fronteira (:numref:`fig_gpt-stack`):

<!--en:262e4135-->
1. **Embedding de entrada:** uma tabela de embeddings de tokens $\mathbf{E} \in \mathbb{R}^{V \times d}$ mapeia IDs discretos de tokens $x_1, \dots, x_T \in \{0, \dots, V-1\}$ em vetores em $\mathbb{R}^d$ (somando opcionalmente embeddings aprendidos de posição absoluta $\mathbf{P} \in \mathbb{R}^{T_{\max} \times d}$ quando embeddings posicionais rotacionais não são usados dentro da atenção).

<!--en:d5a9b5f5-->
2. **Normalização final e cabeça de modelagem de linguagem:** após $L$ camadas causais `TransformerBlock`, uma camada final de normalização estabiliza o fluxo residual $\mathbf{H}^{(L)}$ e uma cabeça linear projeta cada posição $t$ em logits do próximo token $\mathbf{Z} = \textrm{Norm}(\mathbf{H}^{(L)})\mathbf{E}^\top \in \mathbb{R}^{B \times T \times V}$, **compartilhando** os pesos da projeção de saída com a tabela de embeddings de entrada $\mathbf{E}$ :cite:`Press.Wolf.2017,Inan.Khosravi.Socher.2017`.

<!--en:81ff1f71-->
## De Blocos a um Modelo de Linguagem

<!--en:fd61d568-->
![Um GPT de baixo para cima. Uma tabela $\mathbf{E}$ converte os IDs de tokens em embeddings no fluxo residual; $L$ camadas causais `TransformerBlock` leem e escrevem no fluxo; uma normalização final e a tabela transposta $\mathbf{E}^\top$ transformam o vetor de cada posição em logits sobre o vocabulário. A configuração moderna mostrada aqui rotaciona consultas e chaves dentro de cada camada de atenção via RoPE; o GPT-2, em vez disso, soma vetores aprendidos de posição uma única vez na base.](../img/mdl-transformers-gpt-stack.svg)

<!--en:b237ddab-->
Dentro de cada bloco, `CausalAttention` funde as projeções de consulta, chave e valor, oferece suporte à **atenção de consultas agrupadas** (`num_kv_heads` $\le$ `num_heads`, :numref:`sec_multihead-attention`), opcionalmente rotaciona consultas e chaves via **RoPE** (`rope=True`, :numref:`sec_positional-information`) e aplica a máscara causal para que a posição $t$ atenda apenas às posições $s \le t$:

<!--en:e7d6e73a-->
Nossa classe `GPT` empilha `num_blks` módulos configuráveis `TransformerBlock` (`norm='rms'`, `act='swiglu'`, `pos='rope'`, `pre_norm=True` por padrão, aceitando também a configuração do GPT-2 com `norm='layer'`, `act='gelu'`, `pos='learned'`, `bias=True`) e vincula a projeção de saída à tabela de embeddings de tokens `token_emb`:

<!--en:84d78175-->
Seguindo o GPT-2 :cite:`Radford.Wu.Child.ea.2019` e a :numref:`subsec_signal-propagation`, `init_weights` sorteia pesos lineares e de embedding de $\mathcal{N}(0, 0.02^2)$ enquanto escala as duas projeções residuais de saída de cada bloco (`attention.W_o` e `ffn.W_2`) por $1 / \sqrt{2L}$:

<!--en:fb50dd93-->
## Treinando um GPT em Nível de Bytes no WikiText-103

<!--en:9cc86c11-->
Para manter nossos experimentos do zero autocontidos e livres de peculiaridades de tokenizadores, treinamos diretamente sobre bytes UTF-8 brutos ($V = 256$) do **WikiText-103** :cite:`Merity.Xiong.Bradbury.ea.2016`, usando minilotes de $B = 64$ janelas de comprimento $T = 128$ bytes ($8{,}192$ tokens por passo):

<!--en:814b7e8f-->
Definimos também um construtor auxiliar `gpt(...)` que cria um `GPT` recém-inicializado e pronto para treinar:

<!--en:866ed5c7-->
`gpt` move o modelo para a GPU, compila-o com `torch.compile` e permite que produtos matriciais em fp32 utilizem os Tensor Cores em tf32.

<!--en:5817e1c3-->
`gpt` sorteia novos pesos aleatórios a partir de `d2l.get_key()` para cada modelo.

<!--en:733fa8be-->
### O Objetivo Autorregressivo

<!--en:95a106fa-->
Dada uma janela de entrada $\mathbf{x} = (x_1, \dots, x_T)$ e uma janela de alvos deslocada $\mathbf{y} = (x_2, \dots, x_{T+1})$, a máscara causal garante que a linha $t$ dos logits de saída $\mathbf{z}_t \in \mathbb{R}^V$ dependa apenas de $(x_1, \dots, x_t)$. O treinamento minimiza a perda média de entropia cruzada ao longo de todas as $T$ posições em paralelo:

<!--en:c6c365dc-->
Na inicialização, antes de qualquer aprendizado ocorrer, o modelo atribui probabilidade aproximadamente uniforme $1/V$ a cada byte, de modo que a perda inicial de entropia cruzada fica próxima de $\ln V = \ln 256 \approx 5.55$ nats/byte. Primeiro, inspecionamos um par de janelas entrada–alvo deslocadas `(X[0], Y[0])` ao lado de uma máscara causal triangular inferior $5 \times 5$:

<!--en:9498ccb7-->
Avaliar nosso `GPT` de 6 blocos recém-inicializado ($\approx 4.79\textrm{M}$ parâmetros) em um minilote de validação confirma que sua entropia cruzada antes do treinamento fica próxima de $\ln 256 \approx 5.55$ nats/byte:

<!--en:ce741cf0-->
### A Receita de Treinamento (`LMOptimizer`)

<!--en:e2373fd9-->
O pré-treinamento moderno de LLMs combina o **AdamW** (:numref:`sec_adam`, usando parâmetros de momento padrão $\beta_1 = 0.9, \beta_2 = 0.999$, ou $\beta_2 = 0.95$ em execuções com lotes grandes) com **decaimento seletivo de pesos** (aplicando decaimento de pesos $\lambda = 0.1$ apenas a matrizes de projeção linear 2D e isentando embeddings, vieses e escalas de normalização 1D), **aquecimento linear seguido de decaimento por cosseno da taxa de aprendizado** (:numref:`sec_scheduler`) e **recorte global da norma do gradiente** ($\|\nabla \mathcal{L}\|_2 \le 1.0$):

<!--en:eaaa29d2-->
Treinar nosso `GPT` em nível de bytes de 6 blocos ($d = 256, H = 8, L = 6$, $\approx 4.8\textrm{M}$ parâmetros) por 1000 passos ($\approx 8.2\textrm{M}$ bytes) leva a entropia cruzada de validação bem abaixo tanto da entropia empírica de unigramas ($3.17$ nats/byte) quanto da entropia empírica de bigramas ($2.45$ nats/byte) do texto da Wikipédia em inglês:

<!--en:43e6d2c9-->
Para referência, calculamos as entropias empíricas de bytes de unigramas e de bigramas diretamente a partir dos primeiros $10\textrm{M}$ bytes do corpus de treinamento para verificar o quanto o Transformer de 6 blocos avança além de estatísticas locais de caracteres:

<!--en:37066329-->
## Comparações Controladas

<!--en:4f14bb99-->
### Dispersão entre Execuções e Ativação da FFN (`SwiGLU` vs. `GELU`)

<!--en:f68c6a84-->
Para separar melhorias arquiteturais genuínas do ruído de sementes aleatórias, treinamos três sementes independentes de nosso modelo `SwiGLU` padrão e três sementes de um modelo `GELU` com o mesmo número de parâmetros (`act='gelu'`):

<!--en:34a102dc-->
A variação entre execuções com diferentes sementes aleatórias é de apenas $\sim 0.01$ nats/byte, ao passo que `SwiGLU` supera consistentemente `GELU` sob o mesmo orçamento de parâmetros e FLOPs por $\sim 0.06$ nats/byte.

<!--en:1f5e6636-->
Com `train_lm`, podemos também testar a outra escolha de projeto da :numref:`sec_transformer-block`: o posicionamento da normalização. Na inicialização, a :numref:`subsec_signal-propagation` não encontrou problema algum com a pós-normalização na escala de pesos $0.02$ usada por `init_weights`: os tokens permanecem separados e os gradientes das consultas sobrevivem. Saber se a pós-normalização também *treina* tão bem quanto a pré-normalização é outra questão. Treinamos o mesmo modelo com blocos pós-normalizados (`pre_norm=False`) três vezes: com 500 passos de aquecimento, com os 100 passos da execução principal e sem nenhum aquecimento. A taxa de aprendizado de pico é a da execução principal nos três casos:

<!--en:538ce59d-->
A resposta depende do aquecimento. Com os 100 passos de aquecimento que treinam o modelo pré-normalizado até cerca de $1.34$ nats por byte, o modelo pós-normalizado termina em $3.17$, assim como a execução sem aquecimento. Já vimos esse número antes: é a entropia de unigramas calculada acima, indicando que esses dois modelos aprenderam apenas a frequência de ocorrência de cada byte e nada sobre os bytes que o precedem. As primeiras atualizações são grandes demais. Quando a taxa de aprendizado sobe até o pico em poucos passos, as saídas das subcamadas de atenção e de FFN tornam-se muito maiores do que o fluxo residual normalizado ao qual são somadas. Após as normalizações, todos os tokens terminam com quase o mesmo vetor final e, a partir do mesmo vetor em todas as posições, só é possível prever as frequências dos bytes. Os gradientes que poderiam voltar a separar os tokens encolhem junto com a dispersão entre tokens (:numref:`subsec_signal-propagation`), de modo que o treinamento não se recupera.

<!--en:eae6523d-->
Com 500 passos de aquecimento, as saídas das subcamadas permanecem menores do que o fluxo, e o modelo pós-normalizado treina até cerca de $1.38$ nats por byte, um pouco atrás do modelo pré-normalizado. O aquecimento suficiente para a pré-normalização não basta, portanto, para a pós-normalização. Onde exatamente fica essa fronteira não há como cravar: ela não é nítida, e em durações intermediárias de aquecimento algumas execuções treinam enquanto outras colapsam. Esse é o comportamento relatado por :citet:`xiong2020layer` para o Transformer original: a pós-normalização exige um aquecimento longo, ao passo que a pré-normalização treina sem aquecimento e converge mais rápido.

<!--en:64302a93-->
### Comparando contra um Baseline Recorrente Equivalente

<!--en:b3e05a88-->
Como nosso `GPT` de 6 blocos se compara ao modelo de linguagem recorrente (`d2l.RNNLM`, :numref:`sec_rnn-scratch`) com a **mesma contagem de parâmetros** ($d_{\textrm{rnn}} = 1920$, $\approx 4.7\textrm{M}$ parâmetros) e o mesmo número de passos de treinamento? Varremos a taxa de aprendizado da RNN em $\{10^{-3}, 2\times 10^{-3}, 4\times 10^{-3}\}$ e comparamos a perda de validação em função da posição na janela $t \in \{0, \dots, 127\}$ (`loss_by_position`):

<!--en:ce65c29b-->
Treinamos agora duas sementes de `RNNLM` em cada taxa de aprendizado de pico candidata $\{10^{-3}, 2\times 10^{-3}, 4\times 10^{-3}\}$ e comparamos a melhor execução recorrente contra `GPT` nas posições da janela $t \in \{0, 1, 4, 16, 64, 127\}$:

<!--en:ff339a19-->
Na posição $t = 0$ (onde há apenas um único byte de contexto disponível), `GPT` e `RNNLM` partem de praticamente a mesma perda. À medida que mais contexto de prefixo fica disponível ($t \to 127$), a perda de validação do Transformer cai de forma mais acentuada do que a da RNN porque a autoatenção lê qualquer byte anterior em $O(1)$ saltos, em vez de comprimir o histórico através de $t$ passos recorrentes sequenciais.

<!--en:dd17b6a9-->
## Amostrando a Partir do Modelo

<!--en:0adf0f45-->
A geração autorregressiva (`GPT.generate`) acrescenta um token por vez: a cada passo, ela passa o prefixo atual pelo modelo, divide os logits $\mathbf{z}_t$ da última posição por uma **temperatura** $\tau > 0$, opcionalmente mascara todos os logits exceto os **top-$k$** maiores com $-\infty$ :cite:`Fan.Lewis.Dauphin.2018` e amostra o próximo token a partir de $\textrm{softmax}(\mathbf{z}_t / \tau)$ (a decodificação gulosa, no limite $\tau \to 0$, corresponde ao caso `top_k=1`):

<!--en:1411ac05-->
Amostrar continuações de 120 bytes para `'The history of the '` sob três configurações de `(temperature, top_k)` mostra como temperaturas menores e filtragem top-$k$ trocam diversidade por coerência local:

<!--en:55654c67-->
## Carregando o GPT-2 Pré-Treinado (`124M`)

<!--en:f0f02b4c-->
Como nossa classe `GPT` aceita `norm='layer'`, `act='gelu'`, `pos='learned'` e `bias=True`, ela pode instanciar a arquitetura **GPT-2 Small** de 124M de parâmetros da OpenAI ($V = 50{,}257, d = 768, H = 12, L = 12, T_{\max} = 1024$) e carregar diretamente os pesos oficiais `model.safetensors` e o tokenizador BPE em nível de bytes (`gpt2_tokenizer`):

<!--en:7b9fd19b-->
:Mapeamento entre as chaves do ponto de verificação `safetensors` do GPT-2 da OpenAI e os atributos do nosso módulo `GPT` (os pesos de `Conv1D` têm forma `(in, out)`).

<!--en:c5fb60ea-->
| Tensor no ponto de verificação | Atributo em `GPT` | Observação |

<!--en:1ca501b3-->
| `wte.weight` | `token_emb` | Compartilhado com a cabeça de saída (`V x d`) |

<!--en:eb6ceffb-->
| `wpe.weight` | `pos_emb` | 1024 vetores de posição aprendidos |

<!--en:313df5ab-->
| `h.i.ln_1`, `h.i.ln_2` | `blks[i].norm1`, `blks[i].norm2` | LayerNorms pré-atenção e pré-FFN |

<!--en:e3970ec6-->
| `h.i.attn.c_attn` | `blks[i].attention.W_qkv` | QKV fundida (`Conv1D`) |

<!--en:69291e63-->
| `h.i.attn.c_proj` | `blks[i].attention.W_o` | Projeção de saída (`Conv1D`) |

<!--en:003065c0-->
| `h.i.mlp.c_fc`, `h.i.mlp.c_proj` | `blks[i].ffn.W_1`, `blks[i].ffn.W_2` | MLP GELU de duas camadas (`Conv1D`) |

<!--en:98bf1e30-->
| `ln_f` | `norm` | LayerNorm final antes da cabeça de saída |

<!--en:4824c297-->
`nn.Linear` armazena `(out, in)`, por isso `load_gpt2` transpõe cada matriz de pesos de `Conv1D`.

<!--en:8859f6c7-->
Um kernel de `nnx.Linear` tem formato `(in, out)`, o mesmo layout de `Conv1D`, de modo que `load_gpt2` copia os pesos sem alteração.

<!--en:b438f4fa-->
Verificamos o ponto de verificação carregado calculando sua entropia cruzada no parágrafo de abertura de *The Time Machine* ($\approx 3.9$ nats/token, ou perplexidade $\approx 49$) e gerando continuações:

<!--en:1c822607-->
Com os pesos pré-treinados verificados, podemos consultar `gpt2.generate` usando decodificação gulosa (`top_k=1`) para obter uma continuação determinística:

<!--en:b394b9f9-->
Passar para amostragem estocástica top-$k$ (`temperature=0.8, top_k=50`) ao longo de 40 tokens de subpalavras produz uma continuação fluente e variada:

<!--en:02e337a2-->
## A Receita Moderna

<!--en:2b297386-->
Comparar a configuração de 2019 em `load_gpt2()` contra nosso `GPT` padrão evidencia os quatro avanços centrais que definem os modelos de linguagem modernos apenas com decodificador de pesos abertos (:numref:`tab_modern-recipe`):

<!--en:1a5e47de-->
1. **Normalização:** `RMSNorm` pré-normalizada sem vieses (:numref:`subsec_rmsnorm`) no lugar de `LayerNorm`, frequentemente combinada com **QK-Norm** por cabeça (:numref:`subsec_qk-norm`) ou normalização na saída da subcamada (OLMo 2, Gemma 3).

<!--en:db5a8885-->
2. **Posições:** **Embeddings Posicionais Rotacionais (RoPE)** (:numref:`sec_positional-information`) dentro de cada camada de atenção em vez de uma tabela fixa aprendida de posições `wpe`.

<!--en:14c0d153-->
3. **Rede feed-forward:** **`SwiGLU`** (ou `GeGLU`) com porta e sem viés no lugar de um MLP `GELU` de duas camadas.

<!--en:13a78e81-->
4. **Cache de inferência e escala de capacidade:** **atenção de consultas agrupadas (GQA)**, **atenção por janela deslizante** ou **compressão latente de posto baixo (MLA)** para encolher o cache KV (:numref:`sec_kv-cache`), e camadas de **Mistura de Especialistas (MoE)** (:numref:`sec_moe`) para escalar o total de parâmetros sem escalar os FLOPs por token.

<!--en:6e007488-->
:Arquiteturas de sete famílias de modelos de pesos abertos, conforme relatado em seus relatórios técnicos, de 2023 a 2025. Atenção e cache: :numref:`sec_kv-cache-reduction`. Normalização: :numref:`sec_transformer-block`. Posições: :numref:`sec_positional-information`. Mistura de especialistas: :numref:`sec_moe`.

<!--en:ccbb7ecb-->
| Modelo | Atenção e cache | Normalização | Posições | FFN | Denso ou MoE |

<!--en:bd862735-->
| Mistral 7B (2023) :cite:`Jiang.Sablayrolles.Mensch.ea.2023` | GQA $32{:}8$; janela deslizante 4096 | RMSNorm, pré | RoPE, base $10^4$ | SwiGLU | Denso |

<!--en:da1f1d7c-->
| Llama 3 (2024) | GQA $32{:}8$ (8B), $64{:}8$ (70B), $128{:}8$ (405B) | RMSNorm, pré | RoPE, base $5 \times 10^5$ | SwiGLU | Denso |

<!--en:dcc4d5fa-->
| Qwen3 (2025) :cite:`Yang.Li.Yang.ea.2025` | GQA: $64{:}8$ denso (32B), $64{:}4$ MoE (235B-A22B) | RMSNorm, pré; QK-norm | RoPE, base $10^6$; YaRN | SwiGLU | Denso e MoE: 128 especialistas, 8 ativos |

<!--en:b5734b4e-->
| OLMo 2/3 (2024/25) :cite:`OLMo.2025,OLMo3.2025` | MHA (7B), GQA (32B); OLMo 3: janela 4096 em 3 de 4 camadas | RMSNorm nas saídas das subcamadas; QK-norm | RoPE | SwiGLU | Denso |

<!--en:b51c73e1-->
| DeepSeek-V3 (2024) :cite:`Liu.Feng.Xue.ea.2024` | MLA: KV comprimido em latente de dimensão 512 | RMSNorm, pré | RoPE desacoplado (chave compartilhada de dimensão 64) | SwiGLU | MoE: 256 especialistas + 1 compartilhado, 8 ativos |

<!--en:d498fb36-->
| Gemma 3 (2025) :cite:`Gemma.Team.2025` | GQA; local:global $5{:}1$, janela 1024 | RMSNorm, pré e pós; QK-norm | RoPE, base $10^6$ global, $10^4$ local | GeGLU | Denso |

<!--en:d9ddcc60-->
| gpt-oss (2025) :cite:`OpenAI.2025` | GQA $64{:}8$; janela 128 em camadas alternadas; sumidouros aprendidos | RMSNorm, pré | RoPE; YaRN | SwiGLU, limitada | MoE: 128 ou 32 especialistas, 4 ativos |

<!--en:30ac03ff-->
## Resumo

<!--en:db030636-->
Um **GPT apenas decodificador** posiciona $L$ camadas causais `TransformerBlock` entre uma tabela de embeddings de tokens $\mathbf{E} \in \mathbb{R}^{V \times d}$ e uma normalização final seguida da projeção de saída com pesos compartilhados $\mathbf{E}^\top$, prevendo os logits do próximo token em todas as $T$ posições da sequência em uma única passagem direta paralela (:eqref:`eq_gpt-loss`). O treinamento com **AdamW** (aplicando decaimento de pesos seletivamente a matrizes 2D), aquecimento linear, decaimento por cosseno e recorte de gradiente (`LMOptimizer`) leva nosso `GPT` em nível de bytes de 4.8M de parâmetros bem abaixo da entropia de bigramas do inglês em 1000 passos. Em comparações controladas com mesma contagem de parâmetros e computação, `SwiGLU` supera `GELU` por cerca de $0.06$ nats/byte frente a uma dispersão de $0.01$ nat entre sementes, e `GPT` abre vantagem crescente sobre um `RNNLM` equivalente em posições de contexto mais profundas $t$. Os LLMs contemporâneos de pesos abertos (:numref:`tab_modern-recipe`) compartilham essa receita pré-normalizada com `RMSNorm` + `RoPE` + `SwiGLU`/`GeGLU`, diferindo sobretudo em como comprimem o cache KV (:numref:`sec_kv-cache`) e em substituir ou não a FFN densa por uma Mistura de Especialistas (:numref:`sec_moe`).

<!--en:2294243a-->
## Exercícios

<!--en:57d0fb9f-->
1. **Ablação da receita de treinamento (`LMOptimizer`).** `LMOptimizer` combina quatro ingredientes: decaimento seletivo de pesos ($\lambda = 0.1$ apenas em matrizes de pesos 2D), aquecimento linear (100 passos), decaimento por cosseno e recorte global de gradiente ($\|\nabla \mathcal{L}\|_2 \le 1.0$). Treine nosso `GPT` em nível de bytes de 6 blocos por 1000 passos desativando um ingrediente por vez: (a) aplicando decaimento de pesos a *todos* os parâmetros, incluindo embeddings e ganhos de RMSNorm, (b) sem aquecimento (`warmup=0`), (c) taxa de aprendizado constante (`lr=2e-3` do início ao fim) e (d) sem recorte de gradiente. Qual alteração individual mais prejudica a perda de validação?
   :exlabel:`ex_gpt-recipe`

<!--en:15ac0867-->
2. **Auditando o mapa de tensores do ponto de verificação do GPT-2.** O arquivo `model.safetensors` do GPT-2 contém 148 tensores de pesos/vieses (mais 12 buffers legados de máscara causal `h.i.attn.bias`). Escreva uma verificação curta confirmando que `d2l.num_params(gpt2)` coincide com o número total de elementos dos 148 tensores de parâmetros do arquivo ($124{,}439{,}808$), e explique, a partir do layout de pesos de camadas lineares do seu framework, se `c_attn.weight` precisa ou não ser transposto ao carregar.
   :exlabel:`ex_gpt-checkpoint-mismatches`

<!--en:99c816e7-->
3. **Baseline de zero camadas com embeddings compartilhados ($L = 0$).** Considere `GPT` com `num_blks=0`: o token de entrada $x_t$ recebe o embedding $\mathbf{e}_{x_t}$, passa por `RMSNorm` e faz produto escalar com $\mathbf{E}^\top$ para produzir logits $\mathbf{z}_t \propto \mathbf{e}_{x_t} \mathbf{E}^\top$.
   1. Que classe de modelo estatístico de linguagem (ordem de $n$-grama) um modelo de 0 blocos consegue representar?
   2. Por que vincular os embeddings de entrada e saída ($\mathbf{W}_{\textrm{LM}} = \mathbf{E}^\top$) força a matriz simétrica $\mathbf{E}\mathbf{E}^\top$ a atribuir seu maior elemento à diagonal $x_{t+1} = x_t$ caso todas as linhas de $\mathbf{E}$ tenham mesma norma, e como o modelo desvinculado ou de 1 bloco quebra essa simetria?
   :exlabel:`ex_gpt-tied-head`

<!--en:eafdc1b3-->
4. **Comparando bits por byte entre tokenizadores (GPT em bytes vs. GPT-2 com BPE).** Um modelo em nível de bytes informa a entropia cruzada em nats/byte, ao passo que o GPT-2 a informa em nats/token de subpalavra.
   1. Mostre que, em qualquer trecho de $N_B$ bytes UTF-8 que `enc.encode` tokeniza em $N_T$ tokens de subpalavra, o valor exato de **bits por byte (bpb)** de um modelo de subpalavras com log-verossimilhança negativa média por token $\mathcal{L}_{\textrm{tok}}$ (em nats/token) é $\textrm{bpb} = \frac{N_T \, \mathcal{L}_{\textrm{tok}}}{N_B \ln 2}$.
   2. Avalie tanto nosso `model` em nível de bytes de 4.8M de parâmetros quanto `gpt2` pré-treinado de 124M de parâmetros em bits por byte nos primeiros 10 000 bytes do conjunto de validação do WikiText-103.
   :exlabel:`ex_gpt-bits-per-byte`

<!--en:25995c8e-->
5. **Amostragem top-$p$ (por núcleo).** Estenda `GPT.generate` com um argumento opcional `top_p` ($0 < p < 1$) :cite:`Holtzman.Buys.Du.ea.2020` que ordene as probabilidades escaladas pela temperatura em ordem decrescente e mascare os tokens além do menor prefixo cuja probabilidade acumulada exceda $p$. Compare as continuações geradas por `gpt2` para o prompt `"Alan Turing theorized that computers would"` usando `top_p=0.9, temperature=0.8` contra `temperature=1.2` sem filtragem.

<!--en:637cae41-->
6. **Estabilidade da taxa de aprendizado com QK-Norm.** Treine nosso `GPT` em nível de bytes de 6 blocos nas taxas de aprendizado de pico $\eta \in \{2\times 10^{-3}, 6\times 10^{-3}, 1.5\times 10^{-2}\}$ usando `CausalAttention` padrão contra uma variante que aplica `RMSNorm(d_h)` a `q` e `k` dentro de `CausalAttention.qkv` (:numref:`subsec_qk-norm`). Como a QK-Norm desloca a maior taxa de aprendizado estável?
   :exlabel:`ex_gpt-qk-norm-sensitivity`

<!--en:02c69a8b-->
[Discussões](https://d2l.discourse.group/t/36775)

<!--en:a300e618-->
Modelos de Linguagem Apenas com Decodificador (GPT)<br>**pilha causal e embeddings compartilhados · pré-treinamento em nível de bytes · baselines SwiGLU e RNN · amostragem · carregando o GPT-2 · receita moderna**

<!--en:d95e6fda-->
::: {.slide title="Uma Janela de Comprimento T Treina T Problemas de Previsão"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:c814502d-->
- Um modelo de linguagem autorregressivo fatora a probabilidade da sequência pela regra da cadeia $P(x_{1:T+1}) = \prod_{t=1}^T P(x_{t+1} \mid x_{1:t})$.

<!--en:8899f996-->
- **Teacher forcing paralelo:** em vez de executar $T$ passagens diretas separadas para prefixos de comprimento $1, \dots, T$, um **GPT apenas decodificador** avalia todas as $T$ previsões de prefixo em **uma única passagem direta paralela** sob máscara causal.

<!--en:74e8b455-->
::: {.slide title="Arquitetura GPT: Embeddings, Pilha Causal e Cabeça Compartilhada"}

<!--en:c12b0ef7-->
[Visão Geral da Arquitetura]{.kicker}

<!--en:aa875cfc-->
- **Embedding de entrada ($\mathbf{E} \in \mathbb{R}^{V \times d}$):** mapeia IDs discretos de tokens $x_1, \dots, x_T$ nos vetores iniciais do fluxo residual em $\mathbb{R}^{B \times T \times d}$.

<!--en:2505e568-->
- **Pilha Transformer causal ($L$ blocos):** cada `TransformerBlock` aplica autoatenção causal e uma FFN por posição ao fluxo.

<!--en:29167e93-->
- **Normalização final e cabeça de saída com pesos compartilhados ($\mathbf{E}^\top$):** projeta os vetores normalizados do fluxo em logits no vocabulário $\mathbf{Z} = \mathrm{Norm}(\mathbf{H}^{(L)})\mathbf{E}^\top \in \mathbb{R}^{B \times T \times V}$, reutilizando $\mathbf{E}$ para economizar $V d$ parâmetros ($38.6\text{M}$ no GPT-2 Small).

<!--en:f6e0f154-->
::: {.slide title="Autoatenção Causal Fundida com RoPE e GQA"}

<!--en:d731f9ec-->
[Atenção Causal]{.kicker}

<!--en:50e1ad04-->
- **Projeção QKV fundida:** multiplica $\mathbf{X}$ por uma única matriz $\mathbf{W}_{qkv} \in \mathbb{R}^{d \times (d + 2 H_{\text{kv}} d_h)}$ e divide o resultado em $H$ cabeças de consulta e $H_{\text{kv}} \le H$ cabeças de chave–valor.

<!--en:87cd8898-->
- **RoPE + máscara causal (`is_causal=True`):** rotaciona consultas e chaves por ângulos posicionais e mascara $s > t$ com $-\infty$ de modo que $\partial \mathbf{z}_t / \partial \mathbf{x}_s = \mathbf{0}$.

<!--en:05975dd2-->
::: {.slide title="Informação Posicional: Tabelas Aprendidas vs. RoPE"}

<!--en:caa96def-->
[Codificações Posicionais]{.kicker}

<!--en:55e78ab5-->
- **`pos='learned'` (GPT-2, 2019):** soma uma linha consultada $\mathbf{p}_t \in \mathbb{R}^d$ de `pos_emb` ($T_{\max} \times d$) uma única vez na base da pilha; teto rígido em $T_{\max} = 1{,}024$.

<!--en:c7ff61d5-->
- **`pos='rope'` (Padrão / Llama / Qwen):** rotaciona $(\mathbf{q}_t, \mathbf{k}_s)$ dentro de *todas* as camadas de atenção usando `d2l.rope_tables(T, head_width)` pré-calculadas, produzindo pontuações relativas que escalam de $32\text{K}$ a $1\text{M}$ tokens.

<!--en:832273c2-->
::: {.slide title="A Passagem Direta Completa do GPT em Dez Linhas" only="pytorch"}

<!--en:cb6399b9-->
[Implementação da Passagem Direta]{.kicker}

<!--en:3194b30b-->
Dados IDs de tokens `X` de forma `(batch, T)`, `GPT.forward` retorna logits do próximo token de forma `(batch, T, V)` em todas as posições simultaneamente:

<!--en:d104e599-->
Vincular a projeção de saída a `self.token_emb.weight` significa que tokens raros recebem atualizações de gradiente tanto quando aparecem no prefixo de entrada quanto quando são contrastados no denominador do softmax.

<!--en:98568517-->
::: {.slide title="A Passagem Direta Completa do GPT em Dez Linhas" only="jax"}

<!--en:cb6399b9-2-->
[Implementação da Passagem Direta]{.kicker}

<!--en:4f084454-->
Dados IDs de tokens `X` de forma `(batch, T)`, `GPT.__call__` retorna logits do próximo token de forma `(batch, T, V)` em todas as posições simultaneamente:

<!--en:4b3ce629-->
Vincular a projeção de saída via `self.token_emb.attend` significa que tokens raros recebem atualizações de gradiente tanto quando aparecem no prefixo de entrada quanto quando são contrastados no denominador do softmax.

<!--en:1dd498d7-->
::: {.slide title="Inicialização de Pesos Escalada pela Profundidade (1/√(2L))"}

<!--en:1580e77b-->
[Inicialização]{.kicker}

<!--en:ddce39a5-->
- `init_weights` sorteia embeddings e projeções de $\mathcal{N}(0, 0.02^2)$ e escala as duas matrizes de escrita residual (`W_o`, `W_2`) por $1/\sqrt{2L}$.

<!--en:54bfb32a-->
- Com $2L$ subcamadas escrevendo no fluxo pré-normalizado, isso mantém a variância inicial do fluxo próxima da variância do embedding desde o bloco 1.

<!--en:63091fa0-->
::: {.slide title="O Objetivo Autorregressivo de Entropia Cruzada"}

<!--en:f6f8a32f-->
[Objetivo de Treinamento]{.kicker}

<!--en:b5d924cb-->
Dada a janela de entrada $\mathbf{x} = (x_1, \dots, x_T)$ e os alvos deslocados $\mathbf{y} = (x_2, \dots, x_{T+1})$, o treinamento minimiza a log-verossimilhança negativa média sobre todas as $B \times T$ posições:

<!--en:d40cd8f4-->
::: {.slide title="Modelagem de Linguagem em Nível de Bytes no WikiText-103"}

<!--en:327a54bd-->
[Corpus e Verificação de Inicialização]{.kicker}

<!--en:5174a181-->
Treinamos um `GPT` em nível de bytes de 6 blocos ($V = 256, d = 256, H = 8, L = 6, T = 128$, $4.79\text{M}$ parâmetros) em $270\text{M}$ bytes UTF-8 brutos do **WikiText-103**:

<!--en:279360d5-->
**Verificação inicial antes do treinamento:** no passo $0$, logits aleatórios atribuem probabilidade aproximadamente uniforme $1/256$ a cada byte, de modo que a perda inicial ($5.5\text{--}5.7\text{ nats/byte}$) fica próxima de $\ln 256 \approx 5.55\text{ nats/byte}$.

<!--en:6116d67d-->
::: {.slide title="O Otimizador Moderno de Pré-Treinamento (LMOptimizer)"}

<!--en:821003f6-->
[Receita de Otimização]{.kicker}

<!--en:63fe4672-->
- `LMOptimizer` combina AdamW ($\eta_{\max} = 2 \times 10^{-3}$), aquecimento linear + decaimento por cosseno e recorte global de gradiente ($\le 1.0$):
  $$\eta_t = \eta_{\max} \cdot \frac{1}{2}\Bigl(1 + \cos\bigl(\pi \tfrac{t - t_w}{S - t_w}\bigr)\Bigr)$$

<!--en:f55885ee-->
- **Decaimento seletivo de pesos ($\lambda = 0.1$ apenas em matrizes 2D):** isenta embeddings (`*emb*`), ganhos 1D de `RMSNorm` e vieses.

<!--en:f9117ee3-->
::: {.slide title="Curva de Treinamento e Referências Empíricas de Entropia"}

<!--en:cba18bb6-->
[Resultados de Treinamento]{.kicker}

<!--en:995f03af-->
- **Convergência rápida:** em $1{,}000$ passos ($8.2\text{M}$ bytes, $\sim 3\%$ do corpus), a entropia cruzada de validação cai de $\approx 5.6$ para **$1.34\text{ nats/byte}$** ($\approx 1.93\text{ bits/byte}$).

<!--en:40c26715-->
- **Referências baseadas em contagens nos mesmos bytes:**
  - Chute uniforme ($\ln 256$): **$5.55\text{ nats/byte}$**
  - Frequências empíricas de unigramas: **$3.17\text{ nats/byte}$**
  - Transições empíricas de bigramas: **$2.45\text{ nats/byte}$**

<!--en:fc6f082c-->
::: {.slide title="Curva de Treinamento e Referências Empíricas de Entropia (cont.)"}

<!--en:cba18bb6-2-->
[Resultados de Treinamento]{.kicker}

<!--en:c9c6f0e7-->
As referências de unigramas e bigramas são contagens diretas sobre os primeiros $10\text{M}$ bytes de treinamento:

<!--en:02569252-->
::: {.slide title="Ablação Controlada: Dispersão entre Sementes vs. Ganho da SwiGLU"}

<!--en:29a2cbee-->
[Rigor Experimental]{.kicker}

<!--en:7f34a42f-->
Para distinguir melhorias arquiteturais genuínas do ruído de inicialização aleatória, treinamos três sementes independentes de `act='swiglu'` e três sementes de `act='gelu'` com o mesmo número de parâmetros:

<!--en:3accbf68-->
- **Alta reprodutibilidade entre execuções:** ao longo de três sementes aleatórias, a perda de validação varia em **menos de $0.01\text{ nats/byte}$**.

<!--en:9c1c50a4-->
- **Vitória estatisticamente clara de `SwiGLU`:** com contagem idêntica de parâmetros ($4.79\text{M}$) e mesmo tempo por passo, `SwiGLU` supera `GELU` por **$\sim 0.06\text{ nats/byte}$** ($> 5\times$ a dispersão entre sementes).

<!--en:314fd56a-->
- **Braço pós-normalizado:** blocos `pre_norm=False` com os mesmos 100 passos de aquecimento, ou sem nenhum, terminam na entropia de unigramas, **$3.17\text{ nats/byte}$**: as saídas das subcamadas superam o fluxo normalizado, todos os tokens terminam com o mesmo vetor e o treinamento não se recupera. Com 500 passos de aquecimento, a pós-normalização treina até cerca de $1.38$, um pouco atrás da pré-normalização ($1.34$).

<!--en:cab31162-->
::: {.slide title="Comparação com um Modelo Recorrente de Mesma Contagem de Parâmetros"}

<!--en:05a118e8-->
[Transformer vs. RNNLM]{.kicker}

<!--en:d5a89296-->
Treinamos um `d2l.RNNLM` equivalente ($d_{\text{rnn}} = 1{,}920$, $4.74\text{M}$ parâmetros) em três taxas de aprendizado e inspecionamos a perda de validação por posição na janela $t \in \{0, 1, 4, 16, 64, 127\}$:

<!--en:2416d618-->
**Por que a diferença cresce com a posição de contexto $t$:** em $t = 0$ (1 byte de contexto), ambos os modelos marcam cerca de $2.5\text{ nats}$ (o limite de bigramas é $2.45$). Entre $t = 16 \dots 127$, a RNN estaciona em cerca de $1.4\text{ nats}$ porque o histórico precisa passar comprimido por $t$ passos sequenciais de $\tanh$, enquanto `GPT` atende diretamente a qualquer byte anterior em $O(1)$ saltos (cerca de $1.3\text{ nats}$).

<!--en:690e79ce-->
::: {.slide title="Decodificação Autorregressiva: Temperatura e Top-k"}

<!--en:80006646-->
[Mecânica de Amostragem]{.kicker}

<!--en:4a09287d-->
- A cada passo de decodificação, `GPT.generate` escala os logits $\mathbf{z}_t \in \mathbb{R}^V$ pela **temperatura $\tau > 0$** e trunca para os **top-$k$** candidatos:
  $$p_v = \frac{\exp(z_{t,v} / \tau)}{\sum_{u \in \mathcal{V}_k} \exp(z_{t,u} / \tau)}$$

<!--en:c56ebfd4-->
::: {.slide title="Decodificação Autorregressiva: Temperatura e Top-k (cont.)"}

<!--en:80006646-2-->
[Mecânica de Amostragem]{.kicker}

<!--en:6e268d0e-->
$\tau = 0.7, k = 8$ concentra massa de probabilidade em palavras limpas em inglês, enquanto $\tau = 2.0$ achata a distribuição até gerar texto incoerente:

<!--en:64c4534e-->
::: {.slide title="Carregando o GPT-2 Small Pré-Treinado da OpenAI (124M)"}

<!--en:532c94b7-->
[Carregamento de Ponto de Verificação]{.kicker}

<!--en:96082955-->
- Passar as configurações de 2019 do GPT-2 (`norm='layer'`, `act='gelu'`, `pos='learned'`, `bias=True`) para `d2l.GPT` instancia exatamente a arquitetura **GPT-2 Small**:

<!--en:a2d4aab0-->
::: {.slide title="Armadilha: Transpondo Pesos de Conv1D no PyTorch" only="pytorch"}

<!--en:704e16fe-->
[Armadilha de Layout de Pesos]{.kicker}

<!--en:3c51e097-->
O código original do GPT-2 em TensorFlow da OpenAI usava camadas `Conv1D` que armazenam matrizes de pesos como `(in_features, out_features)`, ao passo que `nn.Linear` do PyTorch armazena `(out_features, in_features)`:

<!--en:99cc9585-->
**Risco de erro silencioso:** como `c_proj` tem forma quadrada `(768, 768)`, esquecer `.T` passa por todas as asserções de forma sem erro — apenas uma verificação de perplexidade em texto real detecta a matriz transposta.

<!--en:4b5b80fb-->
::: {.slide title="Compatibilizando Layouts de Conv1D e nnx.Linear no JAX" only="jax"}

<!--en:704e16fe-2-->
[Armadilha de Layout de Pesos]{.kicker}

<!--en:0f5cbe6e-->
O código original do GPT-2 em TensorFlow da OpenAI usava camadas `Conv1D` que armazenam matrizes de pesos como `(in_features, out_features)` — exatamente o mesmo layout de kernel de `nnx.Linear` no Flax:

<!--en:bc0819c5-->
**Risco de erro silencioso:** esquecer se um framework armazena pesos lineares como `(in, out)` ou `(out, in)` embaralha silenciosamente projeções quadradas como `c_proj` `(768, 768)` sem disparar erro de forma — sempre verifique pontos de verificação carregados pela perplexidade em dados retidos.

<!--en:6ee29397-->
::: {.slide title="Validando o GPT-2 Small Carregado via Perplexidade e Texto"}

<!--en:23e12e5c-->
[Verificação de Ponto de Verificação]{.kicker}

<!--en:ed3b2023-->
Avaliar o modelo `gpt2` carregado de `124.4M` de parâmetros em *The Time Machine* produz entropia cruzada por token de $3.89\text{ nats}$ (perplexidade $e^{3.89} \approx 49$, contra $50{,}257$ de um chute uniforme) e continuações gulosas e amostradas coerentes:

<!--en:520559a1-->
::: {.slide title="Continuações Gulosas e Amostradas do GPT-2 Small"}

<!--en:23e12e5c-2-->
[Verificação de Ponto de Verificação]{.kicker}

<!--en:0a8c9a1a-->
::: {.slide title="A Receita Arquitetural dos LLMs Modernos de Pesos Abertos"}

<!--en:3ec0f888-->
[Comparação de Fronteira]{.kicker}

<!--en:7901b569-->
- Todas as principais famílias apenas com decodificador de pesos abertos (2023–2025) compartilham a espinha dorsal padrão do nosso `GPT` (`RMSNorm`, `RoPE`, `SwiGLU`).

<!--en:2320b78c-->
- **Dois eixos de diferenciação na fronteira:**
  1. **Compressão do cache KV (§{sec_kv-cache}):** GQA ($32{:}8$ ou $64{:}8$), janelas local/global $5{:}1$ (Gemma 3) ou MLA de posto baixo (DeepSeek-V3).
  2. **Esparsidade da FFN (§{sec_moe}):** `SwiGLU` densa vs. MoE de granularidade fina ($128$–$256$ especialistas).

<!--en:fa3aece6-->
::: {.slide title="Teste de Conceitos: Parâmetros, Perplexidade e Simetria"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:4ef5ca81-->
Teste seu entendimento com três cálculos concretos:

<!--en:63d671b9-->
1. **Dimensionando o GPT-2 Medium:** o GPT-2 Medium tem $L = 24$ blocos, largura $d = 1024$, vocabulário $V = 50{,}257$, $T_{\max} = 1024$ posições aprendidas e cabeça de saída com pesos compartilhados. Estime sua contagem total de parâmetros.

<!--en:eaf8bb5f-->
2. **Perplexidade como fator efetivo de ramificação:** nosso GPT em bytes atinge $1.35\text{ nats/byte}$, enquanto o GPT-2 Small obtém $3.89\text{ nats/token}$ em *The Time Machine*. A quantas escolhas equiprováveis corresponde cada perda?

<!--en:845adf55-->
3. **Armadilha de compartilhamento de pesos com zero camadas:** se `num_blks=0` e todas as linhas de $\mathbf{E}$ têm norma unitária, qual próximo token $x_{t+1}$ recebe sempre o maior logit em $\mathbf{z}_t = \mathbf{e}_{x_t}\mathbf{E}^\top$?

<!--en:557b98b6-->
**Respostas:**

<!--en:41a969fa-->
1. **$\approx 355\text{M}$ parâmetros:** $24 \times 12(1024)^2 \approx 302.0\text{M}$ nos blocos $+ 50{,}257 \times 1024 \approx 51.5\text{M}$ em `token_emb` $+ 1.0\text{M}$ em `pos_emb`.

<!--en:6f4822f9-->
2. **$e^{1.35} \approx 3.9$ bytes** em $256$ para nosso modelo em bytes; **$e^{3.89} \approx 49$ tokens de subpalavras** em $50{,}257$ para o GPT-2.

<!--en:c7bc7e4a-->
3. **$x_{t+1} = x_t$ (repetir o token atual):** a matriz de Gram simétrica $\mathbf{E}\mathbf{E}^\top$ maximiza $\mathbf{e}_i^\top \mathbf{e}_j$ na diagonal $j = i$. A atenção e as FFNs quebram essa simetria.

<!--en:8312f4f3-->
::: {.slide title="Resumo: Construindo e Treinando um GPT Apenas Decodificador"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:a933f8f2-->
- **Pilha causal e cabeça compartilhada:** $\mathbf{W}_{qkv}$ fundida, RoPE, máscara triangular inferior e $\mathbf{E} \in \mathbb{R}^{V \times d}$ compartilhada treinam todas as $T$ previsões de prefixo em uma única passagem.

<!--en:5bf8b1b5-->
- **Inicialização `1/√(2L)` e `LMOptimizer`:** o AdamW com decaimento de pesos apenas em 2D e aquecimento + decaimento por cosseno atinge $1.34\text{ nats/byte}$ em $1{,}000$ passos.

<!--en:9c33501a-->
- **Baselines controlados e carregamento do GPT-2:** `SwiGLU` supera `GELU` em $0.06\text{ nats}$; carrega diretamente o GPT-2 oficial de `124M`.
