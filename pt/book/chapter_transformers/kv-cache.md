<!--en:4ebbe344-->
# O Cache KV e a Redução de Cache

<!--en:a53c9ef7-->
Observe atentamente o que `GPT.generate` (:numref:`subsec_gpt-sampling`) faz no passo de decodificação $t$: para amostrar o token $t+1$, ela executa uma passagem direta completa sobre todo o prefixo $x_{1:t}$ de comprimento $t$, lê apenas o último vetor de logits $\mathbf{z}_t \in \mathbb{R}^V$, acrescenta $x_{t+1}$ e, no passo $t+1$, passa $x_{1:t+1}$ por todos os $L$ blocos tudo de novo. Como a atenção causal é triangular inferior, a representação $s \le t$ em cada camada depende apenas dos tokens $1, \dots, s$; logo, recalcular as chaves e os valores nas posições $1, \dots, t-1$ no passo $t$ reproduz exatamente os mesmos tensores já calculados no passo $t-1$. Ao longo de $T$ tokens gerados, esse recálculo redundante passa $O(T^2)$ tokens pelas matrizes de pesos onde $T$ bastariam.

<!--en:c3194b5d-->
Armazenar as chaves e os valores passados em um **cache chave–valor (KV)** (:numref:`fig_kv-cache`) elimina essa redundância: no passo $t$, cada camada projeta apenas o único novo token $x_t$ em $(\mathbf{q}_t, \mathbf{k}_t, \mathbf{v}_t)$, grava $(\mathbf{k}_t, \mathbf{v}_t)$ na posição $t$ de um buffer pré-alocado e faz $\mathbf{q}_t$ atender ao prefixo em cache $(\mathbf{K}_{1:t}, \mathbf{V}_{1:t})$.

<!--en:1062e509-->
Eliminar FLOPs redundantes, porém, expõe um gargalo de hardware: **capacidade de memória e largura de banda de memória**. Durante a decodificação de um único token por vez, cada token gerado precisa transferir tanto os pesos do modelo quanto todo o cache KV a partir da memória da GPU (HBM) para realizar apenas alguns produtos matriz–vetor. Em contextos longos ou lotes grandes, o cache KV cresce para dezenas de gigabytes e limita a vazão de decodificação. A primeira metade desta seção constrói a passagem direta com cache e analisa o **prefill**, a **decodificação** e a **formação de lotes** no modelo *roofline* de hardware. A segunda metade (:numref:`sec_kv-cache-reduction`) comprime o cache KV ao longo de suas três dimensões: número de cabeças (**GQA/MQA**), largura de canais (**projeções chave–valor de posto baixo**) e comprimento da sequência (**janelas deslizantes com sumidouros de atenção**).

<!--en:f6154d1c-->
## Do Recálculo ao Armazenamento em Cache

<!--en:27b3595e-->
![Um passo de decodificação na posição $t$. A geração ingênua recalcula cada linha de chave, valor e pontuação do prefixo para usar apenas a última linha. Com um cache KV, as chaves e os valores passados são lidos da memória, e o passo calcula uma única nova linha de chave, valor e pontuação.](../img/mdl-transformers-kv-cache.svg)

<!--en:91a2b96a-->
### A Passagem Direta com Cache

<!--en:f1eb1560-->
Por que armazenamos em cache as chaves e os valores $(\mathbf{K}_{1:t}, \mathbf{V}_{1:t})$ em cada bloco em vez das consultas $\mathbf{Q}_{1:t}$ ou dos estados residuais $\mathbf{H}_{1:t}$? Sob mascaramento causal, a consulta $\mathbf{q}_s$ ($s < t$) é usada apenas ao emitir o token $s+1$ e nunca mais é referenciada. Além disso, armazenar em cache as chaves *pós-RoPE* $\mathbf{k}_s$ e os valores $\mathbf{v}_s$ (cada qual de forma $(B, H_{\textrm{kv}}, 1, d_h)$) garante que tokens passados jamais precisem ser reprojetados por $\mathbf{W}_k, \mathbf{W}_v$ nem rotacionados novamente pelo RoPE.

<!--en:d56be464-->
`init_cache` pré-aloca buffers zerados de chaves e valores `ks, vs` de forma $(B, H_{\textrm{kv}}, T_{\max}, d_h)$ para cada um dos $L$ blocos. A :numref:`fig_mdl-transformers-kv-buffer` mostra um desses buffers no meio da geração: as posições anteriores a $t$ estão preenchidas, o passo atual grava a posição $t$, e as posições restantes continuam zeradas e ocultas pela máscara.

<!--en:a47f30bc-->
![O buffer de cache de um bloco durante o passo na posição $t$ (uma sequência, uma cabeça chave–valor). As posições $0, \dots, t-1$ guardam as chaves e os valores dos passos anteriores. O passo atual grava $\mathbf{k}_t$ e $\mathbf{v}_t$ na posição $t$. As posições após $t$ permanecem zeradas e ocultas pela máscara, de modo que a consulta $t$ atende às posições $0, \dots, t$.](../img/mdl-transformers-kv-buffer.svg)

<!--en:718cb812-->
`forward_cached(model, X, ks, vs, t)` processa uma fatia `X` de $n$ novos tokens começando no deslocamento de posição `t` (passando `offset=t` para o RoPE ou indexando `pos_emb[t:t+n]`), grava suas chaves e seus valores em `[:, :, t:t+n, :]` e atende contra `[:, :, :t+n, :]`:

<!--en:b5e297bb-->
Usando `forward_cached`, `generate_cached` divide a geração em duas etapas: (1) **prefill**, que processa todo o prompt de comprimento $T_p$ em uma única chamada paralela (`t = 0, n = T_p`), e (2) **decodificação**, que processa um único token recém-amostrado por passo (`n = 1` no deslocamento `t = T_p, T_p+1, ...`):

<!--en:3cc1ed95-->
### Verificando a Equivalência Exata

<!--en:55fda0b8-->
Antes de cronometrar `generate_cached`, verificamos que executar o *prefill* de um prompt e avançar um token por vez pelo cache produz **exatamente os mesmos logits** (a menos de arredondamento em ponto flutuante $\sim 10^{-6}$) que executar `model(X)` sobre a sequência completa de uma só vez, tanto para `pos='rope'` quanto para `pos='learned'`:

<!--en:a5cbd2bb-->
Instanciamos agora um `GPT` de 3 blocos tanto com embeddings posicionais rotacionais (`pos='rope'`) quanto com absolutos aprendidos (`pos='learned'`), fazemos o *prefill* dos primeiros $16$ tokens de uma sequência de $48$ tokens em uma chamada, avançamos pelas $32$ posições restantes um token por vez e medimos a discrepância absoluta máxima contra a passagem direta completa sem cache `model(x)`:

<!--en:5be1fa40-->
### Medindo a Aceleração de Quadrática para Linear

<!--en:ec74c8d8-->
Em um modelo de 12 camadas do porte do GPT-2 ($d = 768, H = 12, L = 12$), comparar o tempo de parede de uma passagem direta sem cache sobre $n$ tokens (`time_forward`, que a decodificação ingênua repete a *cada* passo) contra um passo de decodificação com cache em comprimento de contexto $n$ (`time_decode`) evidencia por que o cache é indispensável na geração em contextos longos:

<!--en:5833f957-->
Em seguida, definimos duas funções auxiliares de medição usando `d2l.Benchmark`: `time_forward(model, n)` mede uma passagem direta compilada de prefixo completo sobre $n$ tokens, enquanto `time_decode(model, batch_size, n)` calcula a latência média de parede de $32$ passos de decodificação com cache de um único token começando no comprimento de contexto $n$:

<!--en:e5763145-->
Varrer o comprimento de contexto $n$ em potências de dois de $256$ a $4{,}032$ tokens contrasta o crescimento linear de cada passo sem cache com a latência quase constante de um passo de decodificação com cache:

<!--en:4b5ab363-->
Traçar ambas as curvas de latência por token em eixos log–log mostra um passo ingênuo cujo custo cresce proporcionalmente ao comprimento de contexto $n$ e um passo com cache quase plano (a nova consulta ainda é comparada contra todas as $n$ chaves em cache, mas esse custo tem constante pequena):

<!--en:dfc965db-->
Acumulado ao longo de uma geração de ponta a ponta de $256$ novos tokens após um prompt de $3{,}584$ tokens, substituir `model.generate` por `model.generate_cached` proporciona mais de uma ordem de grandeza de aceleração no tempo de parede:

<!--en:cd91e1c8-->
## Capacidade de Memória e o Roofline de Hardware

<!--en:5f90fd33-->
Para um modelo com $L$ blocos, tamanho de lote $B$, comprimento de sequência $n$ e $H_{\textrm{kv}}$ cabeças chave–valor de largura $d_h$ armazenadas com $b$ bytes por número ($b = 4$ para FP32, $2$ para BF16/FP16, $1$ para FP8), cada bloco guarda dois tensores ($\mathbf{K}$ e $\mathbf{V}$) de forma $(B, H_{\textrm{kv}}, n, d_h)$. A ocupação total de memória do cache KV é, portanto,

<!--en:f6881c86-->
Avaliar `kv_cache_bytes` em nosso modelo FP32 de 124M de parâmetros com $n = 4{,}096$ tokens confirma que os buffers de cache alocados coincidem com a :eqref:`eq_kv-cache-bytes` ($288\textrm{ MiB}$) e já superam metade dos $471\textrm{ MiB}$ ocupados pelos pesos do modelo:

<!--en:a97d9621-->
### Prefill vs. Decodificação no Roofline

<!--en:a6320d44-->
Por que um *prefill* de 2048 tokens levou aproximadamente a mesma ordem de grandeza de tempo por chamada que cerca de quinze passos de decodificação de um único token? O **modelo roofline** (:numref:`fig_kv-cache-roofline`) explica a diferença por meio da **intensidade aritmética** (FLOPs executados por byte transferido entre a HBM e as unidades de cálculo):

<!--en:765b16fe-->
- **Prefill ($n = 2048$ tokens em paralelo, limitado por computação):** cada matriz de pesos $\mathbf{W}$ é lida da HBM uma única vez e multiplicada por $B n$ vetores de tokens ($2 B n N_{\textrm{params}}$ FLOPs sobre $b_w N_{\textrm{params}}$ bytes de pesos), resultando em uma intensidade aritmética de $\sim 2 B n / b_w \gg 80\textrm{ FLOPs/byte}$ — bem acima do ponto de transição da GPU, saturando os Tensor Cores.

<!--en:40694422-->
- **Decodificação de fluxo único ($B = 1, n = 1$ token por passo, limitada por largura de banda de memória):** cada passo executa apenas $2 N_{\textrm{params}}$ FLOPs de produtos matriz–vetor enquanto transfere **todos** os $b_w N_{\textrm{params}}$ bytes de pesos mais $M_{\textrm{KV}}(n, 1)$ bytes de cache a partir da HBM, resultando em intensidade aritmética $\le 2 / b_w \approx 0.5\textrm{ FLOPs/byte}$ (em FP32, ou $1.0\textrm{ FLOP/byte}$ em BF16) — mais de $100\times$ abaixo do teto de computação.

<!--en:4c39b888-->
![O roofline em fp32 de uma RTX 4090. A vazão atingível é o menor valor entre o teto de computação, cerca de 83 TFLOP/s, e a intensidade aritmética multiplicada pela largura de banda de memória, de cerca de 1 TB/s; os dois se encontram no ponto de transição de cerca de 82 FLOPs por byte. Um passo de decodificação de um modelo do porte do GPT-2 com contexto de 2048 tokens realiza 0.38 FLOPs por byte e fica bem abaixo na rampa de largura de banda; um prefill de 2048 tokens, com cerca de 780 contando apenas pesos e cache, fica sob o teto de computação.](../img/mdl-transformers-roofline.svg)

<!--en:dcb9f087-->
Comparar as vazões de tokens e intensidades aritméticas resultantes frente a um orçamento de largura de banda HBM de $1\textrm{ TB/s}$ mostra por que a decodificação de fluxo único opera perto do teto de largura de banda de memória enquanto um *prefill* de $2{,}048$ tokens alcança vazão mais de $100\times$ maior:

<!--en:c463d52e-->
### Decodificação em Lote

<!--en:684fbc1b-->
Como um passo de decodificação de fluxo único ($B = 1$) gasta seu tempo transferindo da HBM os bytes de pesos do modelo $M_{\textrm{weights}} = b_w N_{\textrm{params}}$, decodificar um lote de $B$ sequências simultaneamente reutiliza cada leitura de pesos entre todos os $B$ tokens, lendo porém $B$ caches KV distintos ($B \, M_{\textrm{KV}}(n, 1)$ bytes). Com largura de banda de memória $\mathcal{B}_{\textrm{HBM}}$ (bytes/s), a vazão de decodificação limitada por largura de banda (tokens/s) é

<!--en:d03e0ba6-->
Para lotes pequenos ($B \, M_{\textrm{KV}} \ll M_{\textrm{weights}}$), a vazão cresce quase linearmente com $B$ (“agrupamento em lote gratuito”); à medida que $B$ ou $n$ fica grande ($B \, M_{\textrm{KV}} \gg M_{\textrm{weights}}$), as leituras do cache KV dominam o tráfego na HBM e a vazão satura no **teto de largura de banda do cache KV** $\mathcal{B}_{\textrm{HBM}} / M_{\textrm{KV}}(n, 1)$:

<!--en:26ac2e35-->
## Encolhendo o Cache KV

<!--en:aee8b43c-->
Como tanto a capacidade de memória (:eqref:`eq_kv-cache-bytes`) quanto o teto de vazão de decodificação em lotes grandes (:eqref:`eq_kv-cache-batch-throughput`) são governados pelo tamanho do cache por sequência $M_{\textrm{KV}}(n, 1) = 2 b L n H_{\textrm{kv}} d_h$, as arquiteturas Transformer modernas comprimem o produto $n \cdot H_{\textrm{kv}} \cdot d_h$ ao longo de três eixos ortogonais:

<!--en:e2d3d42e-->
1. **Menos cabeças chave–valor ($H_{\textrm{kv}} < H$):** a atenção de consultas agrupadas (GQA) :cite:`Ainslie.Lee-Thorp.Jong.ea.2023` e a atenção multiconsulta (MQA) :cite:`Shazeer.2019` compartilham cada cabeça chave–valor entre $G = H / H_{\textrm{kv}}$ cabeças de consulta (:numref:`fig_gqa`).

<!--en:7db8b26d-->
2. **Representações mais estreitas por token ($2 H_{\textrm{kv}} d_h \to r$):** projeções chave–valor de posto baixo e a Atenção Latente Multicabeça (MLA) :cite:`Liu.Feng.Xue.ea.2024` comprimem as chaves e os valores de todas as cabeças em um vetor latente de baixa dimensão (:numref:`subsec_kv-cache-low-rank`).

<!--en:16b2dd8a-->
3. **Contexto em cache mais curto ($n \to w + s$):** a atenção por janela deslizante descarta tokens mais antigos do que uma janela $w$, mantendo $s \ge 1$ tokens iniciais de **sumidouro de atenção** :cite:`Xiao.Tian.Chen.ea.2024` para preservar a estabilidade do denominador do softmax (:numref:`subsec_kv-cache-sinks`).

<!--en:42bbda8c-->
![Cabeças de consulta e as cabeças chave–valor lidas por elas. A atenção multicabeça dá a cada cabeça de consulta sua própria cabeça chave–valor; a atenção de consultas agrupadas compartilha uma por grupo de cabeças de consulta; a atenção multiconsulta compartilha uma única cabeça entre todas elas. O tamanho do cache escala com o número de cabeças chave–valor.](../img/mdl-transformers-gqa.svg)

<!--en:3ba8b913-->
### Eixo 1: Atenção de Consultas Agrupadas e Uptraining de Pontos de Verificação

<!--en:098f4fcb-->
Nossa classe `CausalAttention` (:numref:`sec_gpt`) já aceita `num_kv_heads`: definir $H_{\textrm{kv}} = H / G$ encolhe $\mathbf{W}_{qkv}$ e reduz $M_{\textrm{KV}}$ por um fator de $G = H / H_{\textrm{kv}}$. Além disso, :citet:`Ainslie.Lee-Thorp.Jong.ea.2023` mostraram que um ponto de verificação multicabeça existente ($H_{\textrm{kv}} = H$) pode ser convertido em um modelo GQA ou MQA aplicando **pooling médio** a cada grupo de $G$ cabeças de projeção de chave e valor (`pool_heads`) e realizando **uptraining** por uma pequena fração ($\sim 5\text{--}10\%$) do orçamento original de treinamento.

<!--en:e5952525-->
Comparamos treinar nosso `GPT` em nível de bytes de 6 blocos ($H = 8$) do zero por 1000 passos com $H_{\textrm{kv}} \in \{8, 2\}$ (e com $H_{\textrm{kv}} = 2$ por apenas 50 passos) contra converter o ponto de verificação treinado com $H_{\textrm{kv}} = 8$ para $H_{\textrm{kv}} = 2$, tanto por pooling médio quanto mantendo a primeira cabeça de cada grupo, na avaliação direta (0 passos) e após 50 e 100 passos ($10\%$) de *uptraining*, em duas execuções:

<!--en:d61a3099-->
Treinamos agora nosso `GPT` em nível de bytes de 6 blocos em `WikiText103` com $H_{\textrm{kv}} \in \{8, 2\}$ e avaliamos `pool_heads` usando agregação de cabeças `'mean'` e `'first'` ao longo de $0$, $50$ e $100$ passos de *uptraining*:

<!--en:8a3f1ad0-->
Compartilhar chaves e valores entre 4 cabeças de consulta ($H_{\textrm{kv}} = 2$, um cache KV $4\times$ menor) não acarreta perda mensurável de qualidade quando o modelo é treinado do zero (1.34–1.35 contra 1.34 nats/byte). A agregação de cabeças começa perto de 2.8 nats/byte, e 100 passos de *uptraining* levam o modelo com pooling médio para cerca de 1.47 (recuperando cerca de 90% do caminho), enquanto 50 passos do zero chegam apenas a cerca de 2.7 e manter a primeira cabeça de cada grupo fica atrás do pooling médio após o *uptraining*.

<!--en:5303cab8-->
### Eixo 2: Projeções Chave–Valor de Posto Baixo

<!--en:34edc0b3-->
Em vez de reduzir o número de cabeças $H_{\textrm{kv}}$, podemos comprimir o vetor concatenado chave–valor $[\mathbf{k}_t; \mathbf{v}_t] \in \mathbb{R}^{2d}$ de dimensão $2 d$ de cada token na camada $i$ em um subespaço de posto $r$ ($r \ll 2d$)? Testamos essa ideia diretamente no **GPT-2 Small** pré-treinado (`124M`, no qual $d = 768$ e $2d = 1536$) sobre um trecho de $T = 1024$ tokens de *The Time Machine*:

<!--en:b25809ca-->
Para interceptar e transformar as chaves e os valores dentro de cada camada sem reescrever `GPT`, definimos `forward_blocks(model, X, attn_fn)`, que delega a atenção do bloco $i$ a uma função `attn_fn(q, k, v, i)`, e verificamos que a atenção causal padrão coincide com `gpt2(x)` dentro de $10^{-5}$, estabelecendo nosso baseline `tail_loss` nas posições $512 \dots 1023$:

<!--en:4138db14-->
Usando os 1024 tokens seguintes do livro (`calib`) para ajustar uma base empírica de PCA/SVD $\mathbf{U}_i \in \mathbb{R}^{2d \times r}$ às linhas concatenadas chave–valor de cada camada (`fit_bases`) e projetando as chaves e os valores do trecho avaliado `x` nas $r \in \{512, 256, 128\}$ direções principais (`projected`), medimos quão compressível é o cache KV do GPT-2 mesmo sem retreinamento:

<!--en:5e43661f-->
Como cada bloco calcula seus $2d$ valores e chaves a partir de uma única entrada de dimensão $d$ usando uma matriz e um viés, eles residem em um subespaço afim de apenas $d = 768$ dimensões — o “of 768” na saída. Mesmo uma projeção linear pós-hoc comprime os vetores KV do GPT-2 em $6\times$ ($r = 256$ de $2d = 1536$) sem degradação relevante (3.61 contra 3.58 nats), enquanto $r = 128$ custa mais de meio nat; quando o gargalo de posto baixo é treinado de ponta a ponta, como na **Atenção Latente Multicabeça (MLA)** do DeepSeek-V2/V3 :cite:`Liu.Feng.Xue.ea.2024`, um único vetor latente de dimensão 512 substitui as chaves e os valores de todas as cabeças com compressão $>16\times$.

<!--en:69f7ea47-->
### Eixo 3: Janelas Deslizantes e Sumidouros de Atenção

<!--en:215527fd-->
Nosso terceiro eixo limita o comprimento de sequência $n$ armazenado no cache a uma janela móvel dos $w$ tokens mais recentes (:numref:`sec_windowed-linear-attention`). Contudo, se aplicarmos uma janela deslizante pura ($w = 256$) ao GPT-2 pré-treinado em um trecho de 1024 tokens, a entropia cruzada nos tokens finais ($t \ge 512$) salta de $\sim 3.6$ nats para mais de $8$ nats.

<!--en:b58bef88-->
Para entender o motivo, `sink_mass` mede a probabilidade média de atenção que consultas nas posições $t \ge 64$ atribuem ao **token 0** (o primeiríssimo token da sequência) em cada uma das 12 camadas do GPT-2:

<!--en:9cb64c07-->
Nas camadas intermediárias e superiores do GPT-2, as consultas depositam **de 30% a quase 60% de todo o seu peso de atenção no token 0**, independentemente de qual palavra ocupe a posição 0. Como as probabilidades do softmax precisam somar $1$, as cabeças de atenção usam o(s) primeiro(s) token(s) — as únicas posições visíveis para *toda* consulta causal — como um **sumidouro de atenção** padrão :cite:`Xiao.Tian.Chen.ea.2024` quando nenhum token local é relevante. Assim que uma janela deslizante pura ultrapassa a posição 0 ($t \ge w$), remover o token 0 do denominador do softmax força esses $30\text{--}60\%$ de massa de probabilidade sobre os tokens restantes da janela e desorganiza o fluxo residual.

<!--en:b46ea181-->
Manter apenas $s \in \{1, 4\}$ tokens iniciais de sumidouro fixos no início do cache ao lado dos $w = 256$ tokens mais recentes ($w + s$ tokens em cache no total) restaura quase integralmente a perda de validação do GPT-2 ao nível do baseline de contexto completo:

<!--en:4304831a-->
## Comparação dos Métodos de Redução de Cache

<!--en:434460fc-->
:Resumo dos mecanismos de redução do cache KV ao longo dos três fatores de $M_{\textrm{KV}} = 2 b B L n H_{\textrm{kv}} d_h$.

<!--en:7fa37808-->
| Método | Fator reduzido | Números armazenados por sequência | Requer treinamento? |

<!--en:726b8869-->
| **Cabeças KV compartilhadas (GQA, MQA)** :cite:`Shazeer.2019,Ainslie.Lee-Thorp.Jong.ea.2023` | Cabeças $H_{\textrm{kv}} < H$ | $2 L n H_{\textrm{kv}} d_h$ | Sim: treinar do zero ou *uptraining* ($\sim 5\text{--}10\%$) |

<!--en:68887846-->
| **Latente de posto baixo (MLA)** :cite:`Liu.Feng.Xue.ea.2024` | Largura $2 H_{\textrm{kv}} d_h \to r$ | $\approx L n r$ (mais uma pequena chave rotacional) | Sim para MLA; base SVD pós-hoc funciona até $\sim 6\times$ |

<!--en:54c1e51d-->
| **Janela deslizante com sumidouros** :cite:`Xiao.Tian.Chen.ea.2024` | Comprimento $n \to w + s$ | $2 L (w + s) H_{\textrm{kv}} d_h$ | Funciona *zero-shot* em modelos pré-treinados quando $s \ge 1$ |

<!--en:30ac03ff-->
## Resumo

<!--en:6614a6e0-->
O **armazenamento em cache KV** guarda as chaves e os valores pós-RoPE dos tokens passados para que cada passo de decodificação projete apenas o único novo token (`n = 1`), reduzindo o trabalho de projeção ao longo de $T$ tokens gerados de $O(T^2)$ para $O(T)$ avaliações de tokens (e o cálculo das pontuações de atenção de $O(T^3)$ para $O(T^2)$) com logits idênticos. No modelo *roofline* de hardware (:numref:`fig_kv-cache-roofline`), o serviço divide-se em **prefill** limitado por computação ($n = T_p$ tokens do prompt processados em paralelo com alta intensidade aritmética) e **decodificação** limitada por largura de banda de memória ($n = 1$ token por passo com baixa intensidade aritmética). A **decodificação em lote** amortiza as leituras dos pesos entre $B$ sequências concorrentes (:eqref:`eq_kv-cache-batch-throughput`), escalando a vazão linearmente com $B$ até que o tráfego do cache KV domine e a vazão sature em $\mathcal{B}_{\textrm{HBM}} / M_{\textrm{KV}}(n, 1)$. Para elevar tanto a capacidade quanto a vazão em lotes grandes, arquiteturas modernas comprimem $M_{\textrm{KV}} = 2 b L n H_{\textrm{kv}} d_h$ (:eqref:`eq_kv-cache-bytes`) ao longo de três eixos ortogonais (:numref:`tab_kv-cache-reduction`): número de cabeças (**GQA/MQA**), largura de canais (**KV de posto baixo / MLA**) e comprimento da sequência (**janelas deslizantes com sumidouros de atenção**).

<!--en:2294243a-->
## Exercícios

<!--en:3ef60c5b-->
1. **Memória de cache e limites de lote de um modelo de 70B.** O Llama 3.1 70B possui $L = 80$ camadas, dimensão oculta $d = 8192$, $H = 64$ cabeças de consulta ($d_h = 128$) e $H_{\textrm{kv}} = 8$ cabeças chave–valor, armazenadas em BF16 ($b = 2$ bytes).
   1. Use a :eqref:`eq_kv-cache-bytes` para calcular o tamanho do cache KV $M_{\textrm{KV}}(n, 1)$ de uma única sequência no comprimento máximo de contexto $n = 131{,}072$ ($128\textrm{K}$), e compare-o com o custo que o cache teria sob MHA padrão ($H_{\textrm{kv}} = 64$).
   2. Em um nó de 8 GPUs com $8 \times 80 = 640\textrm{ GB}$ de HBM total (dos quais $140\textrm{ GB}$ guardam os pesos do modelo em BF16), qual é o tamanho máximo de lote $B$ de sequências de $128\textrm{K}$ tokens que cabe nos $500\textrm{ GB}$ restantes sob GQA ($H_{\textrm{kv}} = 8$) contra MHA ($H_{\textrm{kv}} = 64$)?
   :exlabel:`ex_kv-cache-70b`

<!--en:b7661909-->
2. **Vazão de decodificação em lote e o teto de largura de banda do cache KV.** Sirva o modelo de 70B do Exercício :exref:`ex_kv-cache-70b` em comprimento de contexto $n = 32{,}768$ em um sistema com largura de banda agregada de HBM $\mathcal{B}_{\textrm{HBM}} = 24\textrm{ TB/s}$ e $M_{\textrm{weights}} = 140\textrm{ GB}$.
   1. Avalie a cota superior de largura de banda da :eqref:`eq_kv-cache-batch-throughput` nos tamanhos de lote $B \in \{1, 8, 32, 128, 512\}$ tanto para GQA ($H_{\textrm{kv}} = 8$) quanto para MHA ($H_{\textrm{kv}} = 64$).
   2. Em qual tamanho de lote $B_{1/2}$ cada configuração atinge metade de seu teto assintótico $\lim_{B \to \infty} \textrm{Throughput}(B, n) = \mathcal{B}_{\textrm{HBM}} / M_{\textrm{KV}}(n, 1)$?
   :exlabel:`ex_kv-cache-70b-batch`

<!--en:6df49ae2-->
3. **Compartilhamento de prefixo entre $K$ continuações.** Suponha que $K = 16$ sequências em um lote compartilhem um prompt de sistema comum de $n_{\textrm{shared}} = 4096$ tokens e que cada uma tenha gerado $n_{\textrm{unique}} = 256$ tokens exclusivos. Modifique o denominador da :eqref:`eq_kv-cache-batch-throughput` quando o cache KV do prefixo compartilhado é armazenado e lido **uma única vez** por passo para todas as $K$ sequências, e calcule o ganho resultante de vazão em $K = 16$ para o modelo GQA de 70B.
   :exlabel:`ex_kv-cache-shared-reads`

<!--en:84ebd5d7-->
4. **Quantização do cache KV em INT8 / FP8.** Armazene as chaves e os valores em cache do GPT-2 em `forward_blocks` usando quantização inteira simétrica de 8 bits por token: para cada vetor de token $\mathbf{u} \in \mathbb{R}^d$, calcule a escala $s = \max_j |u_j| / 127$, quantize $\tilde{\mathbf{u}} = s \cdot \textrm{round}(\mathbf{u} / s)$ e use $\tilde{\mathbf{u}}$ na atenção. Meça a variação em `tail_loss` sobre `x` ao quantizar chaves e valores para 8 bits ($4\times$ menor que nosso cache FP32, $2\times$ menor que BF16) contra 4 bits (`max / 7`, $8\times$ / $4\times$).
   :exlabel:`ex_kv-cache-quantization`

<!--en:0bdb69b2-->
5. **Sumidouros de atenção e um logit virtual de sumidouro ($\textrm{softmax}_1$).** :citet:`Xiao.Tian.Chen.ea.2024` e o gpt-oss (:numref:`tab_modern-recipe`) observam que uma cabeça precisa de um sumidouro de atenção porque o softmax padrão obriga os pesos de atenção a somarem $1$.
   1. Substitua o softmax em `forward_blocks` por $\textrm{softmax}_1(\mathbf{s})_j = \frac{e^{s_j}}{e^{b} + \sum_{m} e^{s_m}}$ (adicionando um logit de sumidouro sem token $b = 5.0$ ao denominador, sem acrescentar nenhum vetor de valor).
   2. Avalie a janela deslizante pura ($w = 256, s = 0$ tokens de sumidouro mantidos) no GPT-2 com $b = 5.0$. Quanto do salto de perda em $s = 0$ o logit virtual no denominador elimina?
   :exlabel:`ex_kv-cache-sink-logit`

<!--en:08408049-->
6. **Absorvendo reconstruções chave–valor de posto baixo em $\mathbf{W}_q$ e $\mathbf{W}_o$.** Suponha que a camada $\ell$ comprima cada token $j$ em um único vetor latente $\mathbf{c}_j \in \mathbb{R}^r$ ($r \ll d_h H$), a partir do qual a chave e o valor da cabeça $m$ são reconstruídos via $\mathbf{k}_{j,m} = \mathbf{c}_j \mathbf{B}_{k,m}$ e $\mathbf{v}_{j,m} = \mathbf{c}_j \mathbf{B}_{v,m}$ ($\mathbf{B}_{k,m}, \mathbf{B}_{v,m} \in \mathbb{R}^{r \times d_h}$).
   1. Mostre que $\mathbf{q}_{t,m}\mathbf{k}_{j,m}^\top = (\mathbf{x}_t \mathbf{W}_{q,m} \mathbf{B}_{k,m}^\top)\mathbf{c}_j^\top$ e $\bigl(\sum_j \alpha_{t,j}^{(m)} \mathbf{v}_{j,m}\bigr)\mathbf{W}_{o,m} = \bigl(\sum_j \alpha_{t,j}^{(m)} \mathbf{c}_j\bigr)(\mathbf{B}_{v,m}\mathbf{W}_{o,m})$.
   2. Explique por que absorver $\mathbf{B}_{k,m}^\top$ em $\mathbf{W}_{q,m}$ e $\mathbf{B}_{v,m}$ em $\mathbf{W}_{o,m}$ durante a decodificação evita materializar as chaves completas $\mathbf{k}_{j,m}$ ou os valores $\mathbf{v}_{j,m}$ na HBM, e explique por que o DeepSeek-V2/V3 aplica RoPE a uma chave estreita separada e desacoplada $\mathbf{k}_j^{\textrm{RoPE}}$ em vez de rotacionar $\mathbf{c}_j \mathbf{B}_{k,m}$.
   :exlabel:`ex_kv-cache-absorbed`

<!--en:a3c66b42-->
7. **Implementando um cache contínuo em buffer circular de tamanho fixo.** Escreva uma variante `StreamingCache` de `init_cache` e `forward_cached` que pré-aloque apenas $s + w$ posições de tokens por camada (retendo as primeiras $s = 4$ posições de sumidouro nas posições $0 \dots s-1$ e sobrescrevendo as posições $s + ((t - s) \bmod w)$ em um buffer circular para $t \ge s$), e verifique que ela gera 2048 tokens usando memória de cache constante $O(s + w)$. Como `gpt2` possui apenas 1024 posições aprendidas, use um modelo com posições rotacionais (`pos='rope'`), cujo índice de posição pode crescer ilimitadamente, ou atribua a cada token de `gpt2` a posição de seu respectivo espaço no cache, como fazem :citet:`Xiao.Tian.Chen.ea.2024`.
   :exlabel:`ex_kv-cache-streaming`

<!--en:9f984824-->
[Discussões](https://d2l.discourse.group/t/36776)

<!--en:003eaccb-->
O Cache KV, o Roofline de Hardware e a Redução de Cache<br>**cache KV · prefill vs. decodificação · intensidade aritmética · vazão em lote · GQA e uptraining · MLA de posto baixo · sumidouros de atenção**

<!--en:e58995e3-->
::: {.slide title="A Geração Ingênua Realiza 250× de Trabalho Redundante"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:b40bd735-->
- **`GPT.generate` ingênuo (trabalho $O(T^2)$):** reexecuta todo o prefixo $3{,}584, 3{,}585, \dots, 3{,}839$ a cada token gerado ($950{,}144$ avaliações de tokens).

<!--en:8f8de9a3-->
- **Por que recalcular o passado é redundante:** sob máscara causal, $(\mathbf{k}_s, \mathbf{v}_s)$ na posição $s < t$ nunca muda quando chega o token $t$.

<!--en:8f1123af-->
- **Geração com cache (trabalho $O(T)$):** processa o prompt uma vez e cada novo token uma vez ($3{,}840$ avaliações — **$250\times$ menos trabalho**).

<!--en:0e978d61-->
::: {.slide title="A Causalidade Congela Chaves e Valores Passados"}

<!--en:e49b26ee-->
[O Princípio do Cache]{.kicker}

<!--en:af8f48dd-->
- **O que guardar em cache em cada bloco:** a consulta $\mathbf{q}_s$ ($s < t$) é usada apenas ao emitir o token $s+1$ e nunca mais é necessária. Apenas as chaves pós-RoPE $\mathbf{K}_{1:t}$ e os valores $\mathbf{V}_{1:t}$ são lidos por passos futuros.

<!--en:845101a4-->
- **Etapa 1 — Prefill ($n = T_p$ tokens):** processa todo o prompt em uma passagem direta paralela (`offset = 0`), preenchendo as posições $0, \dots, T_p - 1$ do cache.

<!--en:5dce16dd-->
- **Etapa 2 — Decodificação ($n = 1$ token/passo):** projeta apenas o token mais recente $x_t$ em $(\mathbf{q}_t, \mathbf{k}_t, \mathbf{v}_t)$, grava a posição $t$ e atende $\mathbf{q}_t$ sobre $(\mathbf{K}_{0:t}, \mathbf{V}_{0:t})$ em cache.

<!--en:d9855c47-->
::: {.slide title="Buffers Estáticos Pré-Alocados e Deslocamentos de Posição"}

<!--en:a67ece75-->
[Arquitetura do Buffer]{.kicker}

<!--en:5675e9a5-->
- **Alocação de buffer com forma fixa (`init_cache`):** pré-aloca tensores zerados `ks[i], vs[i]` de forma $(B, H_{\text{kv}}, T_{\max}, d_h)$ por bloco antes do início da geração.

<!--en:6a6ecab7-->
- **Deslocamento de posição `t` e máscara booleana:** rotaciona consultas/chaves no deslocamento $t$ e mascara posições não escritas $> t$ (`arange(T_max) <= pos[:, None]`), mantendo estáticas as formas dos tensores para que o compilador compile o passo de decodificação **uma única vez**.

<!--en:796ed340-->
::: {.slide title="O Passo com Cache: Gravar uma Posição e Ler o Prefixo" only="pytorch"}

<!--en:ce0f4436-->
[Implementação]{.kicker}

<!--en:d1dc40ac-->
Dentro de `forward_cached`, cada bloco pré-normalizado projeta apenas os novos tokens `X`, grava `k, v` em `pos = t + arange(T)` *in-place* e atende ao longo do buffer:

<!--en:5c86a123-->
Marcar os tensores do cache com `torch._dynamo.mark_static_address(u)` permite que `torch.compile` com `triton.cudagraphs=True` reproduza todo o passo de decodificação com sobrecarga quase nula de despacho em Python.

<!--en:cfef7cd4-->
::: {.slide title="O Passo com Cache: Gravar uma Posição e Ler o Prefixo" only="jax"}

<!--en:ce0f4436-2-->
[Implementação]{.kicker}

<!--en:7b6f6602-->
Dentro de `forward_cached`, cada bloco pré-normalizado projeta apenas os novos tokens `X`, atualiza a fatia `(0, t, 0, 0)` de `ks[i], vs[i]` e atende ao longo do buffer:

<!--en:311d0222-->
Passar `donate_argnames=('ks', 'vs')` para `@jax.jit` em torno de `jax.lax.fori_loop` permite ao XLA modificar *in-place* os buffers doados do cache KV sem alocar cópias.

<!--en:05debd3e-->
::: {.slide title="Verificando a Equivalência Exata dos Logits"}

<!--en:8cd49386-->
[Verificação de Corretude]{.kicker}

<!--en:f630b905-->
O cache KV **não é uma aproximação**: fazer o *prefill* de $16$ tokens e depois avançar por $32$ um a um produz **os mesmos logits** que uma única passagem sem cache sobre todos os $48$ (a menos de arredondamento, $\sim 10^{-6}$), tanto para posições rotacionais quanto aprendidas:

<!--en:bd7b7215-->
::: {.slide title="Aceleração Empírica: Mais de 20× Mais Rápido em 4000 Tokens"}

<!--en:974e8e9e-->
[Benchmark de Tempo de Parede]{.kicker}

<!--en:e58adc22-->
- **O tempo do passo ingênuo cresce linearmente com o contexto $n$:** recalcular todo o prefixo em um modelo de 124M de parâmetros atinge $33\text{--}53\text{ ms/token}$ em $n = 4{,}032$, fazendo uma continuação de 256 tokens levar mais de $8\text{ seconds}$.

<!--en:1fa95fb7-->
- **O tempo do passo com cache permanece plano ($\sim 1\text{ ms/token}$):** projetar um único token leva $0.8\text{--}1.3\text{ ms}$ ao longo de toda a faixa de $4{,}096$ tokens.

<!--en:ae501d39-->
::: {.slide title="A Fórmula de Consumo de Memória do Cache KV"}

<!--en:55c7ed9c-->
[Contabilidade de Memória]{.kicker}

<!--en:10482bf3-->
- Armazenar $\mathbf{K}$ e $\mathbf{V}$ ao longo de $L$ blocos, tamanho de lote $B$, comprimento $n$ e $H_{\text{kv}}$ cabeças de largura $d_h$ a $b$ bytes/elemento exige:
  $$M_{\mathrm{KV}}(n, B) = 2 \, b \, B \, L \, n \, H_{\mathrm{kv}} \, d_h \;\;\text{bytes}$$

<!--en:c93815c9-->
- No GPT-2 Small (FP32, $72\text{ KiB/token}$), $n = 4{,}096$ ocupa $288\text{ MiB}$ com $B = 1$ e **$4.5\text{ GiB}$ com $B = 16$** ($10\times$ os pesos).

<!--en:2c081b7b-->
::: {.slide title="Por Que Decodificar um Único Token É Limitado por Largura de Banda"}

<!--en:463ae47f-->
[O Piso de Largura de Banda]{.kicker}

<!--en:e7761e84-->
- **Computação vs. transferência de memória:** no GPT-2 Small ($B = 1$), $2N \approx 2.5 \times 10^8\text{ FLOPs}$ leva $0.003\text{ ms}$ a $83\text{ TFLOP/s}$, mas transferir $498\text{ MB}$ de pesos FP32 por $1\text{ TB/s}$ de HBM impõe um piso rígido de **$0.50\text{ ms/token}$**.

<!--en:6de07444-->
- **Latência medida ($0.8\text{--}1.3\text{ ms/token}$):** fica a cerca de $1.6\text{--}2.6\times$ do piso de leitura dos pesos (e ainda mais próxima ao contabilizar os bytes do cache em contextos longos).

<!--en:efcc2cae-->
::: {.slide title="Prefill vs. Decodificação no Roofline de Hardware"}

<!--en:eacee862-->
[O Modelo Roofline]{.kicker}

<!--en:ef22d533-->
- **Intensidade aritmética ($I = \text{FLOPs} / \text{Bytes}$):** a razão entre o pico de computação ($83\text{ TFLOP/s}$) e a largura de banda da HBM ($1\text{ TB/s}$) define o **ponto de transição** do hardware em $I^* \approx 82\text{ FLOPs/byte}$.

<!--en:09c131c4-->
- **Decodificação ($n = 1, B = 1$):** executa $2N$ FLOPs lendo $4N + M_{\text{KV}}$ bytes ($I \approx 0.38\text{ FLOPs/byte}$ no contexto $2{,}048$) — $200\times$ abaixo do ponto de transição (**limitada por largura de banda**).

<!--en:e0900634-->
- **Prefill ($n = 2{,}048$ em paralelo):** reutiliza cada leitura de pesos ao longo de $2{,}048$ tokens ($I \approx 780\text{ FLOPs/byte}$) — bem acima do ponto de transição (**limitado por computação**).

<!--en:e0184ea1-->
::: {.slide title="Medindo a Vazão de Prefill vs. Decodificação"}

<!--en:d66f3092-->
[Verificação do Roofline]{.kicker}

<!--en:a1ad9234-->
- Comparar um *prefill* de 2048 tokens com um passo de decodificação de um único token no contexto $2{,}048$ confirma a diferença de $100\times$ entre os dois regimes de serviço:

<!--en:0939a94e-->
- O **TTFT** é governado pelo *prefill* limitado por computação, enquanto o **ITL** é governado pela decodificação limitada por largura de banda de memória.

<!--en:674445eb-->
::: {.slide title="Decodificação em Lote e o Teto de Largura de Banda do Cache KV"}

<!--en:e5656e41-->
[Amortizando Leituras de Pesos]{.kicker}

<!--en:d490a647-->
Decodificar $B$ sequências simultaneamente lê os pesos do modelo $M_{\text{weights}}$ **uma única vez** por passo para todos os $B$ tokens, mas ainda precisa ler $B$ caches KV distintos ($B \cdot M_{\text{KV}}(n, 1)$ bytes):

<!--en:c8d0e459-->
- **Regime de lote pequeno ($B \, M_{\text{KV}} \ll M_{\text{weights}}$):** as leituras de pesos dominam o tráfego na HBM, de modo que a vazão total cresce quase linearmente com $B$ (“agrupamento em lote gratuito”).

<!--en:868a4297-->
- **Tamanho de lote de meia saturação ($B_{1/2} = M_{\text{weights}} / M_{\text{KV}}(n, 1)$):** o tamanho de lote em que o total de bytes do cache KV iguala os bytes dos pesos do modelo ($B_{1/2} \approx 53$ em $n = 128$, mas $B_{1/2} \approx 6.6$ em $n = 1{,}024$).

<!--en:e12c7117-->
::: {.slide title="Vazão Medida de Decodificação vs. Tamanho de Lote"}

<!--en:e5656e41-2-->
[Amortizando Leituras de Pesos]{.kicker}

<!--en:aa7aa3d9-->
::: {.slide title="Três Eixos Ortogonais para Encolher o Cache KV"}

<!--en:4a87d871-->
[Visão Geral da Compressão de Cache]{.kicker}

<!--en:cba7b250-->
- Como tanto a capacidade de VRAM quanto o teto de vazão para lotes grandes $\mathcal{B}_{\text{HBM}} / M_{\text{KV}}(n, 1)$ escalam inversamente com $M_{\text{KV}}(n, 1) = 2 b L n H_{\text{kv}} d_h$, os LLMs modernos comprimem os três fatores:
  1. **Número de cabeças ($H_{\text{kv}}$):** GQA e MQA ($4\text{--}8\times$).
  2. **Largura de características ($2 H_{\text{kv}} d_h$):** SVD de posto baixo / MLA ($6\text{--}16\times$).
  3. **Comprimento da sequência ($n$):** janela deslizante $w$ + $s$ sumidouros.

<!--en:e87cb65e-->
::: {.slide title="Eixo 1: Atenção de Consultas Agrupadas (GQA) e Multiconsulta"}

<!--en:7f410f60-->
[Compartilhando Cabeças Chave–Valor]{.kicker}

<!--en:7c95c119-->
- **Atenção Multicabeça (MHA, $H_{\text{kv}} = H$):** cada cabeça de consulta possui sua própria cabeça privada de chave e valor.

<!--en:c768d884-->
- **Atenção Multiconsulta (MQA, $H_{\text{kv}} = 1$, Shazeer 2019):** todas as $H$ cabeças de consulta compartilham uma única cabeça de chave e valor, reduzindo o cache em $H\times$.

<!--en:0cfd992d-->
- **Atenção de Consultas Agrupadas (GQA, $1 < H_{\text{kv}} < H$, Ainslie et al. 2023):** particiona $H$ cabeças de consulta em $H_{\text{kv}}$ grupos de tamanho $G = H / H_{\text{kv}}$, reduzindo o cache em $G\times$ enquanto mantém a qualidade da MHA (usada no Llama 3 e Qwen3).

<!--en:e1735094-->
::: {.slide title="Convertendo Pontos de Verificação MHA via Uptraining para GQA"}

<!--en:933f125e-->
[Uptraining de Ponto de Verificação]{.kicker}

<!--en:dc081b09-->
Podemos converter um ponto de verificação multicabeça já treinado ($H_{\text{kv}} = H$) em um modelo GQA ($H_{\text{kv}} = H/G$) sem retreinar do zero?

<!--en:cffe9aaf-->
- **Treinado do zero:** GQA ($H_{\text{kv}} = 2$, cache $4\times$ menor) iguala MHA ($H_{\text{kv}} = 8$) em **$1.34\text{ nats/byte}$**.

<!--en:9c3e11f6-->
- **Pooling médio + $5\text{--}10\%$ de uptraining:** a conversão *zero-shot* começa perto de $2.8\text{ nats}$, mas apenas $100$ passos ($10\%$) de *uptraining* recuperam para **$1.47\text{--}1.48\text{ nats}$** — bem à frente de manter apenas a primeira cabeça (`first`) ou treinar do zero por 50 passos ($2.7\text{ nats}$).

<!--en:a28cf49e-->
::: {.slide title="Eixo 2: Subespaços KV de Posto Baixo e Atenção Latente (MLA)"}

<!--en:24d8b5d1-->
[Compressão KV de Posto Baixo]{.kicker}

<!--en:daa261e7-->
- **Projeção SVD pós-hoc ($6\times$):** projetar $[\mathbf{k}_t; \mathbf{v}_t]$ de dimensão $1{,}536$ do GPT-2 em seus $r = 256$ principais vetores singulares preserva a perplexidade ($37$ vs. $36$).

<!--en:5f36d824-->
- **Atenção Latente Multicabeça (MLA, DeepSeek-V2/V3):** armazena em cache um latente compartilhado $\mathbf{c}_t \in \mathbb{R}^{r}$ ($r = 512$) e absorve as projeções de expansão em $\mathbf{W}_q$ e $\mathbf{W}_o$ durante a decodificação.

<!--en:d090ebf8-->
::: {.slide title="Eixo 3: Janelas Deslizantes Falham sem Sumidouros de Atenção"}

<!--en:b249eb03-->
[O Fenômeno do Sumidouro de Atenção]{.kicker}

<!--en:6a3f98f2-->
- No GPT-2 pré-treinado, uma janela deslizante pura ($w = 256, s = 0$) faz a perplexidade na cauda saltar de **$36$ para $\approx 3{,}840$**.

<!--en:7f9ea3c9-->
- **Por quê?** Como os pesos do softmax precisam somar $1$, cabeças ociosas depositam $30\%\text{--}57\%$ de seu peso no **token 0**. Descartar o token 0 quando $t \ge w$ desorganiza o fluxo residual.

<!--en:f8b4fed1-->
::: {.slide title="Restaurando a Perplexidade da Janela Deslizante com Tokens de Sumidouro"}

<!--en:c1175535-->
[StreamingLLM e Sumidouros]{.kicker}

<!--en:835ccf30-->
Reter permanentemente apenas $s \in \{1, 4\}$ tokens iniciais de **sumidouro de atenção** nas posições $0 \dots s-1$ do cache ao lado das $w = 256$ posições da janela móvel ($w + s$ tokens em cache no total, Xiao et al. 2024) corrige o colapso sem retreinamento:

<!--en:722b1ecc-->
Manter um único token de sumidouro ($s = 1$) derruba a perplexidade de $\approx 3{,}840$ de volta para $47$ ($s = 4$ atinge $43$, contra $36$ da atenção completa sobre $1{,}024$ tokens). Arquiteturas modernas (como o `gpt-oss`) avançam ainda mais ao dar a cada cabeça de atenção um viés virtual aprendível de sumidouro no denominador do softmax.

<!--en:89811416-->
::: {.slide title="Teste de Conceitos: Roofline e Dimensionamento do Cache KV"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:c216c9f9-->
Resolva estes três cálculos de serviço de inferência:

<!--en:34afe91d-->
1. **Ocupação do cache GQA em 70B:** o Llama 3.1 70B tem $L = 80$ camadas, $H = 64$ cabeças de consulta, $H_{\text{kv}} = 8$ cabeças KV de largura $d_h = 128$, além de pesos ($140\text{ GB}$) e cache em BF16 ($b = 2\text{ B}$). Quantos kilobytes por token seu cache KV consome, e em qual comprimento de contexto $n$ o cache de uma única sequência iguala os $140\text{ GB}$ dos pesos (com GQA vs. MHA)?

<!--en:5b77ce44-->
2. **Tamanho de lote de meia saturação:** para o GPT-2 Small em FP32 ($M_{\text{weights}} \approx 498\text{ MB}$, $72\text{ KiB/token}$), em qual tamanho de lote $B_{1/2}$ o tráfego do cache KV iguala o tráfego dos pesos no contexto $n = 4{,}096$, e qual é o teto assintótico de vazão de decodificação a $1\text{ TB/s}$?

<!--en:579607ca-->
3. **Memória de janela + sumidouros:** quanta memória consome um cache contínuo com janela $w = 256$ e $s = 4$ sumidouros no GPT-2 Small (FP32) ao gerar $100{,}000$ tokens?

<!--en:46176696-->
::: {.slide title="Teste de Conceitos: Roofline e Dimensionamento do Cache KV (Respostas)"}

<!--en:929b7671-2-->
[Verifique Seu Entendimento]{.kicker}

<!--en:557b98b6-->
**Respostas:**

<!--en:e81fb346-->
1. **$2 \times 2 \times 80 \times 8 \times 128 = 327{,}680\text{ B} = 320\text{ KiB/token}$** com GQA ($8\times$ menor que os $2.5\text{ MiB/token}$ da MHA). Uma única sequência iguala os $140\text{ GB}$ dos pesos em **$n \approx 427\text{K}$ tokens** com GQA, contra apenas **$53\text{K}$ tokens** com MHA.

<!--en:841e163f-->
2. Em $n = 4{,}096$, um cache ocupa $302\text{ MB}$, logo **$B_{1/2} = 498 / 302 \approx 1.6$ sequências**, e a vazão jamais pode superar $10^{12} / (3.02 \times 10^8) \approx \mathbf{3{,}310\text{ tokens/s}}$ em qualquer tamanho de lote.

<!--en:86430f96-->
3. **Constante de $(256 + 4) \times 72\text{ KiB} = 18.3\text{ MiB}$** em qualquer comprimento de sequência (contra $6.9\text{ GiB}$ de um cache sem janela de $100\text{K}$).

<!--en:8ae0b12a-->
::: {.slide title="Resumo: Regimes de Serviço e Compressão do Cache KV"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:043ae25d-->
| Conceito / método | Relação matemática / regra | Conclusão arquitetural e de sistemas |

<!--en:c5e28c2c-->
| **Decodificação com cache** | Guardar $(\mathbf{K}_{1:t}, \mathbf{V}_{1:t})$ pós-RoPE e avançar com $n = 1$ | Reduz os FLOPs nos pesos ao gerar $T$ tokens de $O(T^2)$ para $O(T)$ com logits idênticos |

<!--en:e033a9e7-->
| **Ocupação do cache KV** | $M_{\text{KV}}(n, B) = 2 b B L n H_{\text{kv}} d_h$ | Cresce linearmente com o lote $B$ e o contexto $n$ ($288\text{ MiB}$ em $n = 4096$ no GPT-2) |

<!--en:87d891f9-->
| **Prefill vs. decodificação** | $I_{\text{prefill}} \approx \frac{2Bn}{b_w} \gg I^*$; $I_{\text{decode}} \le \frac{2}{b_w} \ll I^*$ | O *prefill* é **limitado por computação** ($>10^5\text{ tok/s}$); a decodificação é **limitada por banda** ($\sim 10^3\text{ tok/s}$) |

<!--en:8574c720-->
| **Decodificação em lote** | $\text{Throughput}(B,n) \le \frac{B \mathcal{B}_{\text{HBM}}}{M_{\text{weights}} + B M_{\text{KV}}(n,1)}$ | Ganho linear para $B \ll B_{1/2}$; satura em $\mathcal{B}_{\text{HBM}} / M_{\text{KV}}(n,1)$ |

<!--en:755966f5-->
| **GQA / MQA** | Compartilhar 1 cabeça KV entre $G = H / H_{\text{kv}}$ cabeças de consulta | Encolhe o cache em $G\times$; modelos MHA convertem-se via pooling médio + $5\text{--}10\%$ de *uptraining* |

<!--en:f4776996-->
| **Posto baixo / MLA e sumidouros** | Latente de posto $r$ $\mathbf{c}_t \in \mathbb{R}^r$; janela $w + s$ sumidouros | Comprime a largura em $6\text{--}16\times$; $s \ge 1$ sumidouros evitam colapso do softmax na janela |
