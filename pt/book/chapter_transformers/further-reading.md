<!--en:7902ddfd-->
# Leitura Complementar

<!--en:66927834-->
As arquiteturas construídas neste capítulo compartilham um projeto comum: um fluxo residual pré-normalizado (:numref:`sec_transformer-block`), atenção multicabeça causal ou bidirecional (:numref:`sec_gpt`, :numref:`sec_transformer`), um cache chave–valor comprimido entre cabeças, tokens ou canais (:numref:`sec_kv-cache`) e camadas *feed-forward* escaladas de forma densa (:numref:`sec_scaling-laws`) ou por roteamento esparso de especialistas (:numref:`sec_moe`). Esta seção revisa variações arquiteturais importantes e direções de pesquisa que se apoiam nesses fundamentos.

<!--en:caa58cfa-->
## Posicionamento da Normalização e Variantes do Fluxo Residual

<!--en:85ee2203-->
A pré-normalização (`RMSNorm` antes de cada subcamada) é o padrão na maioria dos Transformers modernos porque preserva um caminho identidade sem atenuação desde a saída até a primeira camada (:numref:`sec_transformer-block`). Em modelos muito profundos ou em longos treinamentos em FP16/BF16, contudo, um fluxo residual não normalizado pode acumular normas elevadas de ativação ao longo da profundidade, enquanto as magnitudes das pontuações de atenção podem crescer até saturar o softmax. Duas famílias de refinamentos tratam esse problema (:numref:`fig_norm-taxonomy`):

<!--en:70d88e79-->
![Quatro maneiras de posicionar a normalização em torno de uma subcamada $f$: post-LN normaliza o próprio fluxo residual; pre-LN normaliza apenas a entrada da subcamada; a normalização pós-subcamada (OLMo 2) normaliza apenas a saída da subcamada antes de somá-la de volta ao fluxo; Peri-LN (Sandwich-LN, Gemma 3) normaliza tanto a entrada quanto a saída da subcamada.](../img/mdl-transformers-norm-taxonomy.svg)

<!--en:ee13b226-->
- **Normalização da saída da subcamada (Sandwich-LN / Peri-LN) e variantes pós-normalizadas.** Normalizar tanto a entrada quanto a saída de cada subcamada ($x + \operatorname{Norm}(f(\operatorname{Norm}(x)))$) limita a magnitude de cada atualização residual mantendo intacta a conexão residual identidade, um padrão adotado no CogView :cite:`Ding.Yang.Hong.ea.2021` e no Gemma 2/3 :cite:`Gemma.Team.2024,Gemma.Team.2025`. O OLMo 2 :cite:`OLMo.2025`, em vez disso, move a RMSNorm para a saída de cada subcamada ($x + \operatorname{Norm}(f(x))$) e combina-a com QK-Norm, limitando o crescimento do fluxo residual sem bloquear o caminho identidade com uma normalização após a soma.

<!--en:98fd5eb8-->
- **Normalização consulta–chave (QK-Norm).** Aplicar RMSNorm às consultas e às chaves em cada cabeça antes de calcular $QK^\top / \sqrt{d_h}$ (:numref:`subsec_qk-norm`) limita os logits pré-softmax por Cauchy–Schwarz independentemente do crescimento do fluxo residual :cite:`Henry.Dachapally.Pawar.ea.2020,Dehghani.Djolonga.Mustafa.ea.2023`. Essa técnica tornou-se padrão no ViT-22B, Gemma 3, Qwen3 e OLMo 2.

<!--en:e0c720ff-->
- **Pós-normalização escalada pela profundidade e limitação suave de logits.** O DeepNorm :cite:`Wang.Ma.Dong.ea.2024` mantém o bloco Post-LN, mas amplifica seu caminho residual por uma constante explícita dependente da profundidade, $\operatorname{Norm}(\alpha x + f(x))$ com $\alpha = (2L)^{1/4}$, ao mesmo tempo em que reduz a escala de inicialização dos pesos do ramo por $\beta = (8L)^{-1/4}$. Ambas as medidas tornam cada atualização pequena em relação ao fluxo, estabilizando Transformers Post-LN com até 1000 camadas. Alternativamente, o Gemma 2 limita os logits de atenção e finais por meio de saturação suave com tangente hiperbólica ($c \tanh(z / c)$), embora a QK-Norm substitua em grande parte essa limitação suave dos logits de atenção em modelos mais recentes.

<!--en:9ff7da3e-->
## Redes Feed-Forward e Funções de Ativação

<!--en:d954cc7d-->
O Transformer original usava uma rede *feed-forward* ReLU de duas matrizes com largura intermediária $d_{\textrm{ff}} = 4d$ :cite:`Vaswani.Shazeer.Parmar.ea.2017`. O GPT-2 e o BERT substituíram a ReLU pela GELU :cite:`Hendrycks.Gimpel.2016`. Seguindo :citet:`Shazeer.2020`, quase todos os modelos de linguagem modernos usam unidades lineares com porta :cite:`Dauphin.Fan.Auli.ea.2017`, seja **SwiGLU** (porta SiLU) ou **GeGLU** (porta GELU), com largura intermediária $d_{\textrm{ff}} \approx \frac{8}{3}d$ arredondada para um múltiplo conveniente ao hardware de 128 ou 256, de modo que as três matrizes de projeção ($W_{\textrm{gate}}, W_{\textrm{up}}, W_{\textrm{down}}$) igualem o orçamento de $8d^2$ parâmetros e FLOPs de uma FFN sem porta de largura $4d$ (:numref:`sec_transformer-block`). Em larguras extremas, **blocos Transformer paralelos** (PaLM :cite:`chowdhery2022palm`, ViT-22B :cite:`Dehghani.Djolonga.Mustafa.ea.2023`) calculam a atenção e a FFN em paralelo a partir da mesma entrada normalizada ($x + \operatorname{Attn}(\operatorname{Norm}(x)) + \operatorname{FFN}(\operatorname{Norm}(x))$), permitindo fundir as projeções de entrada da atenção e da FFN em uma única grande multiplicação de matrizes.

<!--en:0ca03e62-->
## Inferência de Contexto Longo e Compressão de Cache

<!--en:f2465935-->
Como a decodificação é limitada por largura de banda de memória (:numref:`subsec_kv-cache-prefill-decode`), reduzir o tráfego do cache chave–valor é central para servir modelos com eficiência:

<!--en:bfef77ed-->
- **Atenção de consultas agrupadas e atenção latente multicabeça.** A atenção multiconsulta (MQA) :cite:`Shazeer.2019` e a atenção de consultas agrupadas (GQA) :cite:`Ainslie.Lee-Thorp.Jong.ea.2023` compartilham cabeças de chave e valor entre grupos de cabeças de consulta (:numref:`sec_kv-cache-reduction`). A **atenção latente multicabeça (MLA)**, introduzida no DeepSeek-V2 :cite:`DeepSeek-AI.2024` e mantida no DeepSeek-V3 :cite:`Liu.Feng.Xue.ea.2024`, generaliza a compressão KV de posto baixo (:numref:`subsec_kv-cache-low-rank`) projetando conjuntamente chaves e valores em um único vetor latente de baixa dimensão $c_t^{\textrm{KV}} \in \mathbb{R}^{d_c}$ ($d_c \ll H d_h$) armazenado em cache na memória, pareado com um vetor de chave RoPE desacoplado de baixa dimensão para que codificações posicionais rotacionais permaneçam compatíveis com a absorção de pesos durante a decodificação.

<!--en:0dafd3cd-->
- **Janelas deslizantes, sumidouros de atenção e pilhas híbridas.** Reter os tokens iniciais do prompt ao lado de uma janela móvel de tokens recentes (**StreamingLLM** :cite:`Xiao.Tian.Chen.ea.2024`, :numref:`subsec_kv-cache-sinks`) preserva a qualidade de geração durante inferência contínua porque o denominador do softmax absorve o excesso de massa de probabilidade nos tokens iniciais de “sumidouro”. Diversas arquiteturas recentes intercalam camadas locais de atenção por janela deslizante com camadas globais de atenção causal completa (cinco camadas locais para cada camada global no Gemma 3, camadas alternadas no gpt-oss), ou intercalam camadas de atenção com camadas recorrentes ou de espaço de estados em tempo linear (:numref:`chap_modern_rnn`).

<!--en:776959da-->
- **Decodificação especulativa.** Como verificar $m$ tokens candidatos em paralelo tem praticamente o mesmo custo de largura de banda de memória que decodificar um único token (:numref:`subsec_kv-cache-prefill-decode`), a **decodificação especulativa** :cite:`Leviathan.Kalman.Matias.2023,Chen.Borgeaud.Irving.ea.2023` usa um modelo rascunho rápido (ou cabeças extras de previsão de múltiplos tokens acopladas ao modelo-alvo) para propor $m$ tokens e os verifica em uma única passagem direta do modelo-alvo por meio de uma regra de amostragem por rejeição que preserva exatamente a distribuição-alvo.

<!--en:777177e0-->
## Codificadores, Atenção Cruzada e Arquiteturas de Visão

<!--en:cdf6bdea-->
- **Codificadores bidirecionais e recuperação de informação.** Embora decodificadores causais dominem a geração aberta, codificadores bidirecionais (:numref:`sec_transformer`) continuam sendo a base principal para embeddings densos de texto, reranqueamento e classificação em nível de token. O RoBERTa :cite:`Liu.Ott.Goyal.ea.2019` e o DeBERTa :cite:`He.Liu.Gao.ea.2021` refinam a receita de pré-treinamento por modelagem de linguagem mascarada do BERT, enquanto o ModernBERT :cite:`Warner.Chaffin.Clavie.ea.2024` traz para os codificadores bidirecionais a pilha moderna com pré-normalização, RoPE, SwiGLU e FlashAttention sem preenchimento.

<!--en:b9998588-->
- **Vision Transformers e híbridos hierárquicos.** Treinar ViTs com eficácia em escalas moderadas de dados apoia-se em forte aumento de dados e regularização (DeiT :cite:`touvron2021training`), previsão autossupervisionada de patches mascarados (MAE :cite:`he2022masked`) ou autodestilação (DINOv2 :cite:`Oquab.Darcet.Moutakanni.ea.2024`), além de embeddings posicionais rotacionais 2D. Para tarefas de predição densa (detecção, segmentação) que exigem mapas de características em múltiplas escalas, os Swin Transformers :cite:`liu2021swin` restringem a autoatenção a janelas locais 2D deslocadas ao longo de uma pirâmide hierárquica, enquanto a ConvNeXt :cite:`liu2022convnet` transfere as escolhas de projeto dos blocos Transformer de volta para redes convolucionais puras separáveis em profundidade.

<!--en:66531f99-->
## Leis de Escala e Projeto de Mistura de Especialistas

<!--en:cfbf9027-->
- **Escala ótima em computação vs. consciente da inferência.** :citet:`kaplan2020scaling` estabeleceram originalmente leis de potência relacionando a perda de entropia cruzada de modelos de linguagem com o tamanho do modelo $N$, o tamanho do conjunto de dados $D$ e a computação $C$. :citet:`hoffmann2022training` (Chinchilla) mostraram, por meio de curvas IsoFLOP, que a perda de treinamento é minimizada sob orçamento fixo de computação de pré-treinamento quando $N$ e $D$ escalam em igual proporção ($D \approx 20 N$). Modelos modernos de pesos abertos (como o Llama 3 8B treinado em 15T de tokens, ou o Qwen3) deliberadamente sobretreinam modelos menores muito além da razão de Chinchilla (:numref:`sec_scaling-laws`) para amortizar o custo de treinamento frente ao custo total de inferência ao longo da vida útil do modelo :cite:`Sardana.Portes.Doubov.ea.2024`.

<!--en:bca33215-->
- **Mistura Esparsa de Especialistas.** Partindo do roteamento Top-$K$ ruidoso :cite:`Shazeer.Mirhoseini.Maziarz.ea.2017`, do GShard :cite:`Lepikhin.Lee.Xu.ea.2021` e do Switch Transformer :cite:`fedus2022switch`, os modelos MoE modernos diferem sobretudo na granularidade (:numref:`sec_moe`): o Mixtral 8x7B :cite:`Jiang.Sablayrolles.Roux.ea.2024` roteia cada token para 2 de 8 especialistas de largura completa, ao passo que o Qwen3 :cite:`Yang.Li.Yang.ea.2025` e o DeepSeek-V3 :cite:`Liu.Feng.Xue.ea.2024` selecionam 8 entre mais de uma centena de especialistas estreitos. O DeepSeek-V3 também adiciona um especialista compartilhado sempre ativo :cite:`Dai.Deng.Zhao.ea.2024` e equilibra sua carga principalmente por vieses dinâmicos por especialista no roteador :cite:`Wang.Gao.Zeng.ea.2024`, deixando apenas uma penalidade auxiliar muito pequena. Pontos de verificação densos também podem ser convertidos em modelos MoE via **reciclagem esparsa** :cite:`Komatsuzaki.Puigcerver.Lee-Thorp.ea.2023`, inicializando cada especialista a partir da FFN densa treinada antes de prosseguir com o pré-treinamento.

<!--en:1a8fd496-->
[Discussões](https://d2l.discourse.group/t/36853)
