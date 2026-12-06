<!--en:7902ddfd-->
# Leitura Complementar

<!--en:7ca3a29b-->
As seções anteriores desenvolveram um projeto representativo para cada componente da camada: busca via softmax (:numref:`sec_queries-keys-values`), pontuação de produto escalar escalonado e mascaramento (:numref:`sec_attention-scoring-functions`), autoatenção multicabeça e de consultas agrupadas (:numref:`sec_multihead-attention`), codificações posicionais (:numref:`sec_positional-information`), softmax online em blocos (:numref:`sec_attention-at-scale`), atenção de janela deslizante e linear (:numref:`sec_windowed-linear-attention`) e circuitos mecanicistas (:numref:`sec_what-attention-computes`). Esta seção revisa variantes estreitamente relacionadas, refinamentos arquiteturais em modelos modernos de pesos abertos e a literatura primária.

<!--en:f9243964-->
## A Busca e Sua Normalização

<!--en:eacf96f0-->
### Atenção como Memória Associativa

<!--en:7ac2ec98-->
:citet:`Ramsauer.Schafl.Lehner.ea.2021` conectam a atenção com softmax às memórias associativas clássicas mostrando que um passo de atenção com softmax corresponde a uma única atualização de uma *rede de Hopfield moderna* contínua cujos padrões armazenados são as linhas de chave/valor. A temperatura inversa ($1/\sigma^2$ na regressão com kernel, $1/\sqrt{d}$ na atenção de produto escalar) determina se os pontos fixos são padrões armazenados individuais (alta temperatura inversa) ou médias metaestáveis sobre múltiplos padrões (baixa temperatura inversa). Sob essa ótica, eles observam que as camadas iniciais de codificadores pré-treinados como o BERT operam predominantemente no regime de média ampla, enquanto as camadas mais profundas operam no regime de recuperação nítida. Larguras de banda adaptativas de kernel :cite:`Silverman86` correspondem a temperaturas do softmax dependentes da consulta ou da cabeça.

<!--en:43012c03-->
### Alinhamento Monotônico

<!--en:f1a68df5-->
Um ano antes de :citet:`Bahdanau.Cho.Bengio.2014` introduzirem o alinhamento irrestrito baseado em conteúdo para tradução automática, :citet:`Graves.2013` introduziu um mecanismo diferenciável de atenção *monotônica* baseada em localização para síntese de escrita manuscrita, parametrizando uma mistura de janelas gaussianas cujas posições médias avançam monotonicamente a cada traço da caneta — um viés indutivo adequado à fala e à escrita manuscrita (:cite:`rabiner1993fundamentals`), porém restritivo demais para inversões na ordem das palavras em tradução (:numref:`subsec_learned-alignment`).

<!--en:eeca9527-->
### Pesos Que Não Precisam Somar Um

<!--en:2a2284eb-->
Como cada linha do softmax precisa somar um, uma consulta sem chaves relevantes frequentemente despeja sua massa de probabilidade sobre o token inicial — o *sumidouro de atenção* da :numref:`subsec_cross-attention-alignment` e da :numref:`sec_what-attention-computes` (veja também a :numref:`subsec_kv-cache-sinks`). :citet:`Sun.Chen.Kolter.ea.2024` associam sumidouros de atenção a ativações discrepantes (outliers) de grande magnitude no fluxo residual que atuam como termos implícitos de viés, enquanto :citet:`Barbero.Arroyo.Gu.ea.2025` argumentam que os sumidouros evitam o colapso de representações em transformers profundos de contexto longo ao fornecerem um alvo de operação nula (no-op).

<!--en:ce9a76df-->
Vários projetos recentes relaxam a restrição de soma unitária para que as cabeças possam ficar ociosas sem depender de um token inicial como sumidouro:

<!--en:09c2859d-->
* **Atenção sigmoide** :cite:`Ramapuram.Danieli.Dhekane.ea.2025` substitui o softmax por linha por uma sigmoide logística elemento a elemento deslocada por $-\log n$, inicializando os pesos perto de $1/(n + 1)$.

<!--en:749a28e7-->
* **Atenção com porta** (gated attention) :cite:`Qiu.Wang.Zheng.ea.2025`, usada no Qwen3-Next :cite:`Qwen.Team.2025`, multiplica a saída do softmax de cada cabeça por uma porta sigmoide dependente da entrada.

<!--en:20df9920-->
* **Logits de sumidouro treináveis**, usados no `gpt-oss` :cite:`OpenAI.2025`, acrescentam uma pontuação de chave virtual treinável ao denominador do softmax sem vetor de valor associado.

<!--en:8a6f1e90-->
* **Atenção diferencial** :cite:`Ye.Dong.Xia.ea.2025` subtrai duas distribuições softmax por cabeça para cancelar o peso de fundo em modo comum sobre chaves irrelevantes.

<!--en:c599fa90-->
## Autoatenção e Cabeças

<!--en:56792267-->
### Origens e Redundância de Cabeças

<!--en:98988fa9-->
A autoatenção evoluiu a partir de recorrências com *intra-atenção* :cite:`Cheng.Dong.Lapata.2016`, atenção decomponível sem recorrência para inferência em linguagem natural :cite:`Parikh.Tackstrom.Das.ea.2016` e embeddings de sentenças de múltiplas linhas com penalidades de diversidade :cite:`Lin.Feng.Santos.ea.2017`, antes de :citet:`Vaswani.Shazeer.Parmar.ea.2017` unificarem a autoatenção multicabeça projetada no Transformer.

<!--en:c8e64bf8-->
Embora múltiplas cabeças sejam essenciais para superar o gargalo de mistura única (:numref:`subsec_one-mixture-bottleneck`), modelos treinados costumam exibir substancial redundância de cabeças em tempo de teste: :citet:`Michel.Levy.Neubig.2019` e :citet:`Voita.Talbot.Moiseev.ea.2019` mostraram que uma grande fração das cabeças em modelos BERT e de tradução neural pode ser podada post hoc com degradação mínima, restando um núcleo de cabeças posicionais, sintáticas e de palavras raras. Nas arquiteturas modernas, a eficiência de parâmetros e de cache é obtida já antes do treinamento por meio da atenção de consultas agrupadas (:numref:`subsec_kv-head-sharing`, :numref:`sec_kv-cache-reduction`).

<!--en:d5ac1b26-->
## Posições

<!--en:1d6cd3d9-->
### Posições Relativas Aprendidas

<!--en:b7c78f35-->
Antes do RoPE, deslocamentos relativos eram injetados via embeddings de chaves treináveis por deslocamento :cite:`shaw2018self`, logits relativos com indexação oblíqua no Music Transformer :cite:`huang2018music` ou vieses escalares por faixas logarítmicas de distância no T5 :cite:`raffel2020exploring`. O ALiBi substituiu faixas aprendidas por inclinações lineares fixas, e o RoPE alcançou dependência exata apenas do deslocamento nas pontuações por meio de rotações de coordenadas sem parâmetros.

<!--en:fe39c899-->
### RoPE em Modelos Treinados

<!--en:ac7d606f-->
Modelos de pesos abertos aumentaram progressivamente a frequência base $b$ do RoPE para admitir contextos mais longos: de $b = 10^4$ no Llama 2 para $5 \times 10^5$ no Llama 2 Long :cite:`Xiong.Liu.Molybog.ea.2024` e no Llama 3 :cite:`Grattafiori.Dubey.Jauhri.ea.2024`, e $10^6$ nas camadas globais do Gemma 3 :cite:`Gemma.Team.2025`. Aumentar $b$ desloca mais pares de coordenadas para o regime lento cujo comprimento de onda excede a janela de treinamento (:numref:`subsec_pos-context-extension`). :citet:`Barbero.Vitvitskyi.Perivolaropoulos.ea.2025` mostram que modelos treinados usam pares RoPE de alta frequência para cabeças posicionais (como cabeças de token anterior) e pares de baixa frequência como canais semânticos quase invariantes à posição — motivando o *p-RoPE*, que zera inteiramente as frequências mais baixas para que os canais semânticos não derivem em distâncias extremas. Para extensão de contexto em pós-treinamento além do YaRN :cite:`Peng.Quesnelle.Fan.ea.2024`, o *LongRoPE* :cite:`Ding.Zhang.Zhang.ea.2024` usa busca evolutiva sobre fatores de reescalonamento por dimensão para estender janelas de contexto até 2M tokens.

<!--en:7bbb09f7-->
### Generalização de Comprimento e Uso de Contexto Longo

<!--en:ad37b40d-->
:citet:`Chi.Fan.Rudnicky.ea.2023` analisam o campo receptivo efetivo do ALiBi, corroborando nossa constatação na :numref:`subsec_pos-experiment` de que a extrapolação plana de perplexidade reflete janelamento local em vez de recuperação de longo alcance. Para modelos causais sem codificações posicionais (NoPE, :cite:`Haviv.Ram.Press.ea.2022`), :citet:`Wang.Ji.Wu.ea.2024` mostram que a entropia da atenção cresce com o comprimento da sequência e pode ser compensada por escalonamento de temperatura por cabeça — mecanismo usado na inferência nas camadas globais NoPE do Llama 4 :cite:`Meta.2025`. Por fim, baixa perplexidade agregada em documentos longos não garante recuperação eficaz ao longo de toda a janela: :citet:`Liu.Lin.Hewitt.ea.2024` demonstram o fenômeno *“lost in the middle”* (perdido no meio), em que a acurácia cai significativamente quando fatos relevantes aparecem no meio de um contexto longo em vez de perto do início ou do fim[ (veja a :numref:`sec_lm_long_context`)]{.content-visible when-profile="staging"}.

<!--en:a4651e26-->
## Custo

<!--en:b1ef82f1-->
### Primeiras Aproximações de Complexidade Linear

<!--en:8871cfcf-->
Antes do FlashAttention, diversas arquiteturas aproximavam a matriz de atenção $n \times n$: o *Performer* :cite:`Choromanski.Likhosherstov.Dohan.ea.2021` usava características aleatórias ortogonais positivas para aproximar o kernel exponencial; o *Linformer* :cite:`Wang.Li.Khabsa.ea.2020` aplicava projeções de posto baixo na dimensão da sequência; o *Reformer* :cite:`Kitaev.Kaiser.Levskaya.2020` empregava hashing sensível à localidade; e o *Longformer* :cite:`beltagy2020longformer` e o *Sparse Transformer* :cite:`child2019generating` combinavam janelas locais com tokens espaçados (strided) ou globais (revisados por :citet:`Tay.Dehghani.Bahri.ea.2020`).

<!--en:d25e4a5d-->
### Janelas e Esparsidade Adaptativa ao Conteúdo em Modelos Publicados

<!--en:b8f5bee0-->
Enquanto o Mistral 7B :cite:`Jiang.Sablayrolles.Mensch.ea.2023` aplicava janelas deslizantes em todas as camadas (posteriormente abandonadas em :cite:`Mistral.AI.2023`), arquiteturas subsequentes intercalam janelas locais com camadas globais periódicas: 1:1 no Gemma 2 :cite:`Gemma.Team.2024`, 5:1 no Gemma 3 ($w = 1{,}024$, :cite:`Gemma.Team.2025`), 1:1 com $w = 128$ no `gpt-oss` :cite:`OpenAI.2025`, e camadas locais em blocos pareadas com camadas globais NoPE no Llama 4 :cite:`Meta.2025`.

<!--en:baf89503-->
Além de janelas posicionais fixas, surgiu a *atenção esparsa baseada em conteúdo* alinhada ao hardware para treinamento e decodificação em contextos longos[\ (:numref:`sec_lm_sparse_attention`)]{.content-visible when-profile="staging"}, incluindo *Native Sparse Attention* (NSA, :cite:`Yuan.Gao.Dai.ea.2025`), *Mixture of Block Attention* (MoBA, :cite:`Lu.Jiang.Liu.ea.2025`) e *DeepSeek Sparse Attention* :cite:`Liu.Mei.Lin.ea.2025`.

<!--en:97c18b6a-->
### FlashAttention-2, FlashAttention-3 e FlexAttention

<!--en:ab2274d2-->
Após o FlashAttention :cite:`Dao.Fu.Ermon.ea.2022`, o *FlashAttention-2* :cite:`Dao.2024` paraleliza ao longo da dimensão da sequência de consultas e adia a normalização até o fim do laço sobre as chaves. Em GPUs Hopper, o *FlashAttention-3* :cite:`Shah.Bikshandi.Zhang.ea.2024` sobrepõe multiplicações matriciais assíncronas nos Tensor Cores com exponenciação de softmax especializada por warp e oferece suporte a FP8 por meio de pré-rotações ortogonais incoerentes. O *FlexAttention* :cite:`Dong.Feng.Guessous.ea.2025` compila funções arbitrárias de modificação de pontuações e máscaras em blocos em kernels Triton fundidos, enquanto kernels paralelos de decodificação com cache KV[\ (:numref:`sec_lm_decode_kernels`)]{.content-visible when-profile="staging"} dividem o eixo das chaves e reduzem estados parciais $(m_B, s_B, \mathbf{o}_B)$ via softmax online.

<!--en:9352878e-->
### Recorrências com Porta e Modelos Híbridos

<!--en:aa39988b-->
Descendentes modernos da atenção linear tratam a capacidade de memória por meio de dois aprimoramentos estudados no :numref:`chap_modern_rnn`: (1) portas de esquecimento dependentes dos dados (*Gated Linear Attention*, :cite:`Yang.Wang.Shen.ea.2024`, :numref:`sec_matrix-state`) e (2) atualizações delta corretoras de erro (*DeltaNet*, :cite:`Schlag.Irie.Schmidhuber.2021,Yang.Wang.Zhang.ea.2024`, e *Gated DeltaNet*, :cite:`Yang.Kautz.Hatamizadeh.2024`, :numref:`sec_deltanet`). Arquiteturas em produção combinam essas camadas recorrentes com camadas periódicas de atenção softmax completa (tipicamente 1 em 4 a 1 em 8 camadas) para preservar a recuperação associativa exata :cite:`Qwen.Team.2025,Kimi.Team.2025b,MiniMax.2025` (:numref:`sec_hybrids`).

<!--en:8aefd574-->
## Circuitos em Modelos de Grande Porte

<!--en:8e9f08c5-->
### Patching de Ativações, Superposição e Explicação

<!--en:cc29e811-->
Para ir além da ablação por zero ou pela média (:numref:`subsec_head-ablation`), o *patching de ativações* substitui ativações de uma execução limpa em uma execução corrompida para isolar caminhos causais :cite:`Meng.Bau.Andonian.ea.2022,Wang.Variengien.Conmy.ea.2023`, automatizado via ACDC :cite:`Conmy.MavorParker.Lynch.ea.2023` ou *patching de atribuição* de primeira ordem :cite:`Nanda.2023,Kramar.Lieberum.Shah.ea.2024,Zhang.Nanda.2024,Heimersheim.Nanda.2024`. Quando as características superam em número as dimensões do fluxo residual (*superposição*, :cite:`Elhage.Hume.Olsson.ea.2022`), *autoencoders esparsos* e grafos de atribuição desembaraçam direções polissemânticas em características monossemânticas [(:numref:`sec_lm_interpretability`)]{.content-visible when-profile="staging"} :cite:`Bricken.Templeton.Batson.ea.2023,Cunningham.Ewart.Riggs.ea.2024,Ameisen.Lindsey.Pearce.ea.2025`. Essas ferramentas intervencionais também resolvem o debate clássico entre :citet:`Jain.Wallace.2019` e :citet:`Wiegreffe.Pinter.2019` sobre se os pesos de atenção constituem explicações fiéis.

<!--en:04fc81e2-->
### Aprendizado em Contexto como um Algoritmo

<!--en:6777c59d-->
Ao lado da cópia por cabeças de indução :cite:`Olsson.Elhage.Nanda.ea.2022`, transformers treinados em famílias de regressão em contexto conseguem implementar descida de gradiente, regressão ridge e solucionadores de mínimos quadrados diretamente em sua passagem direta :cite:`Garg.Tsipras.Liang.ea.2022,Oswald.Niklasson.Randazzo.ea.2023,Akyurek.Schuurmans.Andreas.ea.2023`, embora a medida em que o pré-treinamento geral em texto induz descida de gradiente implícita continue em debate :cite:`Shen.Mishra.Khashabi.2024`.

<!--en:60b0333c-->
## Recursos Recomendados

<!--en:e8dd6d7a-->
* **Introduções visuais:** 3Blue1Brown, [*Attention in Transformers, Step-by-Step*](https://www.3blue1brown.com/lessons/attention) (2024); Jay Alammar, [*The Illustrated Transformer*](https://jalammar.github.io/illustrated-transformer/) (2018); Peter Bloem, [*Transformers from Scratch*](https://peterbloem.nl/blog/transformers) (2019); Lilian Weng, [*The Transformer Family Version 2.0*](https://lilianweng.github.io/posts/2023-01-27-the-transformer-family-v2/) (2023).

<!--en:429e8694-->
* **Monografias fundamentais e de circuitos:** os trabalhos de Elhage et al., [*A Mathematical Framework for Transformer Circuits*](https://transformer-circuits.pub/2021/framework/index.html) (2021); Olsson et al., [*In-Context Learning and Induction Heads*](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html) (2022); Weiss, Goldberg e Yahav, [*Thinking Like Transformers*](https://arxiv.org/abs/2106.06981) (2021) e o repositório complementar de Sasha Rush, [*Transformer Puzzles*](https://github.com/srush/Transformer-Puzzles).

<!--en:8beae255-->
[Discussões](https://d2l.discourse.group/t/36852)
