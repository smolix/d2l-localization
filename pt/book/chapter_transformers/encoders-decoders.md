<!--en:d7b95771-->
# Codificadores, Decodificadores e Atenção Cruzada

<!--en:f37e8b4d-->
Toda pilha Transformer que construímos até aqui foi um **decodificador causal** (:numref:`sec_gpt`): uma máscara triangular restringe o token $i$ a atender às posições de prefixo $j \le i$, transformando uma única passagem direta em $T$ previsões paralelas do próximo token. O mascaramento causal é essencial ao gerar tokens um por um, já que tokens futuros ainda não existem no momento da inferência. Quando *toda* a sequência de entrada já está disponível (como ao gerar o embedding de um documento para busca, classificar tokens, codificar uma frase de origem para tradução ou codificar uma grade de patches de imagem, :numref:`sec_vision-transformer`), proibir a posição $i$ de ler as posições $j > i$ descarta metade do contexto ao redor.

<!--en:6c96e267-->
Dependendo de quais tokens estão disponíveis no início do cálculo e de a entrada e a saída pertencerem ou não à mesma sequência, o mesmo `TransformerBlock` (:numref:`sec_transformer-block`) admite três arranjos canônicos de conexão (:numref:`fig_three-wirings`):

<!--en:bff9b4da-->
1. **Apenas codificador (autoatenção bidirecional):** cada token atende a todos os tokens (`is_causal=False`), calculando uma representação sensível ao contexto de uma sequência de entrada completa em uma única passagem (BERT :cite:`Devlin.Chang.Lee.ea.2018`, RoBERTa :cite:`Liu.Ott.Goyal.ea.2019`, ViT :cite:`Dosovitskiy.Beyer.Kolesnikov.ea.2021`).

<!--en:cf4590ca-->
2. **Apenas decodificador (autoatenção causal):** cada token atende apenas a si mesmo e às posições anteriores (`is_causal=True`), atendendo tanto à leitura do prompt quanto à geração autorregressiva em uma única pilha homogênea (GPT, Llama 3, Qwen3).

<!--en:5eacca8b-->
3. **Codificador-decodificador (codificador bidirecional + decodificador causal com atenção cruzada):** um codificador bidirecional mapeia uma sequência de origem $\mathbf{X}_{\textrm{src}}$ em representações contextuais $\mathbf{H}_{\textrm{enc}}$, e um decodificador causal gera a sequência de destino $\mathbf{Y}_{\textrm{tgt}}$ um token por vez enquanto consulta $\mathbf{H}_{\textrm{enc}}$ por meio de **atenção cruzada** (o Transformer original de 2017 :cite:`Vaswani.Shazeer.Parmar.ea.2017`, T5 :cite:`raffel2020exploring`, Whisper :cite:`radford2023whisper`).

<!--en:222e20ca-->
## Arquiteturas de Codificador, Decodificador e Codificador-Decodificador

<!--en:62475b2c-->
![Os três arranjos de conexão e seus padrões de atenção (a posição da consulta corre para baixo e a posição da chave corre para a direita; uma célula preenchida indica que a consulta pode atender àquela chave). Apenas codificador: cada token atende a todos os tokens. Apenas decodificador: cada token atende apenas a si mesmo e ao seu passado. Codificador-decodificador: a origem atende a si mesma bidirecionalmente, enquanto cada token de destino atende a toda a origem por atenção cruzada (células claras) e ao seu próprio passado de forma causal. O terceiro painel oculta um fato estrutural: suas linhas de origem e de destino pertencem a duas pilhas separadas, e cada bloco do decodificador lê a saída do último bloco do codificador.](../img/mdl-transformers-three-wirings.svg)

<!--en:7f349cdc-->
## Contexto Bidirecional e Previsão de Tokens Mascarados

<!--en:523f954c-->
### Um Codificador Bidirecional

<!--en:07f8da1a-->
Remover a máscara causal de `d2l.TransformerBlock` converte uma pilha causal em um **codificador Transformer bidirecional** (`TransformerEncoder`), mapeando um lote de entrada de IDs de tokens (e uma máscara opcional de preenchimento) em representações contextuais de forma $(B, n, d)$:

<!--en:9ad2ca11-->
### O Objetivo de Modelagem de Linguagem Mascarada (MLM)

<!--en:949e9a85-->
Por que uma pilha bidirecional não pode ser treinada com o objetivo de previsão do próximo token da :numref:`sec_gpt`? O alvo da posição $t$ é o token $x_{t+1}$, e esse token já é a entrada na posição $t+1$. Sem máscara, um único bloco já permite que a posição $t$ atenda à posição $t+1$ e leia ali seu próprio alvo (:numref:`fig_mdl-transformers-leakage`), reduzindo a previsão do próximo token a uma cópia trivial.

<!--en:c1768a8b-->
![Previsão do próximo token em um bloco. Sem máscara, a posição 3 atende a todas as entradas, incluindo $x_4$, que é seu próprio alvo. Com a máscara causal, ela lê apenas as posições de 1 a 3.](../img/mdl-transformers-leakage.svg)

<!--en:4d28580d-->
A **Modelagem de Linguagem Mascarada (MLM)**, introduzida no **BERT** :cite:`Devlin.Chang.Lee.ea.2018`, substitui a previsão do próximo token por uma tarefa de preenchimento de lacunas: seleciona-se aleatoriamente um subconjunto de posições $M \subset \{1, \dots, n\}$ (tipicamente $p = 15\%$ dos tokens), substitui-se cada $x_i$ ($i \in M$) por um ID de token dedicado `<mask>` na entrada corrompida $\tilde{\mathbf{x}}$ e minimiza-se a entropia cruzada de reconstruir os tokens originais *apenas nas posições mascaradas* $i \in M$:

<!--en:d0503cbc-->
Treinamos um `MaskedLM` em nível de bytes de 4 blocos ($d = 128, H = 4, L = 4$) exatamente sobre o mesmo fluxo de bytes do WikiText-103 da :numref:`sec_gpt`, reservando o ID de token `MASK = len(data.vocab)` ($256$) para `<mask>`:

<!--en:d6e9ceb4-->
### Perda pelo Contexto Disponível

<!--en:df35f2b8-->
Na :numref:`subsec_gpt-rnn-baseline`, a perda de validação por posição de um modelo de linguagem causal diminuía monotonicamente da esquerda ($t = 0$, um byte de contexto) para a direita ($t = T - 1$, contexto completo do prefixo). Qual é o formato de `loss_by_position` para um `MaskedLM` bidirecional quando avaliamos a perda de reconstrução em cada posição da janela $t \in \{0, \dots, n-1\}$?

<!--en:45be31d4-->
O codificador bidirecional descreve uma **curva em banheira (em formato de U)** simétrica: toda posição interna dispõe de contexto à esquerda e à direita (cerca de 1.5–1.6 nats/byte), e a perda sobe apenas nas duas bordas da janela ($t \approx 0$ e $t \approx n-1$, cerca de 2.4 nats/byte), onde um dos lados do contexto é cortado pela fronteira da janela. Avaliar `model` em uma frase mascarada mostra como o contexto à direita desambigua bytes internos ausentes:

<!--en:6be38e71-->
## Atenção Cruzada em um Codificador-Decodificador

<!--en:dcb7753f-->
### Uma Tarefa Sequência a Sequência com Alinhamento Conhecido

<!--en:2fed3239-->
Para estudar um **codificador-decodificador** (:numref:`fig_three-wirings`, à direita) em um problema limpo de alinhamento sequência a sequência, treinamos na inversão de strings sobre um alfabeto de $V = 16$ letras (`a`–`p`) e comprimento $T = 12$: dada a string de origem $\mathbf{x} = (x_1, \dots, x_T)$, o decodificador recebe $\textrm{dec\_in} = (\texttt{<bos>}, x_T, x_{T-1}, \dots, x_2)$ e prevê a string invertida $\mathbf{y} = (x_T, x_{T-1}, \dots, x_1)$:

<!--en:f7ac59b4-->
### O Bloco do Decodificador e `EncoderDecoder`

<!--en:d933bcc4-->
Um `DecoderBlock` insere uma subcamada de **atenção cruzada** (`d2l.MultiHeadAttention`) entre a autoatenção causal e a FFN SwiGLU. Na atenção cruzada, **as consultas vêm do decodificador** ($\mathbf{Q} = \textrm{Norm}(\mathbf{Y})\mathbf{W}_q \in \mathbb{R}^{B \times T_{\textrm{dec}} \times d}$), enquanto **as chaves e os valores vêm do topo do codificador** ($\mathbf{K} = \mathbf{H}_{\textrm{enc}}\mathbf{W}_k \in \mathbb{R}^{B \times T_{\textrm{src}} \times d}$, $\mathbf{V} = \mathbf{H}_{\textrm{enc}}\mathbf{W}_v \in \mathbb{R}^{B \times T_{\textrm{src}} \times d}$). Como toda a sequência de origem codificada $\mathbf{H}_{\textrm{enc}}$ já existe antes do início da decodificação, a atenção cruzada **não usa máscara causal**:

<!--en:6f59ba51-->
`EncoderDecoder` combina um `TransformerEncoder` com uma pilha de camadas `DecoderBlock` e uma cabeça linear de saída. Observe que `decode(dec_in, enc)` recebe a saída pré-calculada `enc` do codificador; assim, durante a geração autorregressiva, o codificador executa **apenas uma vez** sobre a sequência de origem enquanto `decode` avança pelos tokens de destino:

<!--en:8c8eda23-->
### Treinamento e Decodificação Autorregressiva

<!--en:bc142ac2-->
Treinar `EncoderDecoder` por 300 passos em lotes aleatórios de 128 strings e executar a decodificação autorregressiva gulosa (`reverse`) atinge inversão exata de strings quase perfeita:

<!--en:baf87237-->
No momento da inferência, `reverse(model, src)` codifica a sequência de origem uma única vez e decodifica de forma gulosa um token de destino por passo a partir de `<bos>`, alcançando correspondência exata quase perfeita em $1{,}000$ strings aleatórias retidas para teste:

<!--en:46139c86-->
### Lendo o Alinhamento da Atenção Cruzada

<!--en:2d8e016e-->
Na inversão de strings, o passo de destino $t$ emite o token de origem $T - 1 - t$. A matriz de pesos da atenção cruzada precisa então concentrar-se na antidiagonal $(t, T - 1 - t)$? Vamos comparar nosso `EncoderDecoder` treinado, com um bloco codificador e um bloco decodificador (`with` autoatenção no codificador), contra um modelo idêntico cujo codificador não possui blocos, apenas seus embeddings (`without`, de modo que a posição $j$ do codificador só pode conter informação sobre o token de origem $j$):

<!--en:194e930b-->
Executar seis sementes independentes de ambas as versões, `with` e `without` autoatenção no codificador, e traçar de cada grupo o mapa de calor de atenção cruzada menos alinhado à antidiagonal contrasta a consulta posicional direta com o roteamento em múltiplas camadas:

<!--en:2537faaf-->
Quando o codificador não tem autoatenção (`without`), a atenção cruzada *precisa* olhar diretamente para a antidiagonal $(t, T - 1 - t)$ para recuperar o token de origem $T - 1 - t$. Quando o codificador inclui autoatenção bidirecional (`with`), as camadas do codificador já podem rotear ou reorganizar informações da origem entre posições antes que a atenção cruzada leia $\mathbf{H}_{\textrm{enc}}$ — um lembrete clássico :cite:`Jain.Wallace.2019` de que pesos brutos de atenção em uma rede multicamada refletem roteamento entre camadas, e não um mapa direto de atribuição token a token.

<!--en:3877c146-->
## Atenção Cruzada como Interface: Gargalos Latentes de Tamanho Fixo

<!--en:a503eba4-->
Como a atenção cruzada exige apenas que as consultas $\mathbf{Q} \in \mathbb{R}^{B \times M \times d}$ e os pares chave–valor $\mathbf{K}, \mathbf{V} \in \mathbb{R}^{B \times N \times d}$ compartilhem a largura de características $d$, ela permite desacoplar o comprimento interno de processamento $M$ do comprimento bruto de entrada $N$ (:numref:`fig_latent-bottleneck`).

<!--en:ba788cf6-->
![Um gargalo latente com comprimento de entrada $N$, $M$ latentes aprendidos, largura $d$ e $L$ blocos latentes. Cada latente lê todas as entradas (faixa sombreada); a leitura de um latente é desenhada por completo. Uma leitura por atenção cruzada tem custo de mistura $O(MNd)$; cada camada subsequente de autoatenção latente tem custo de mistura $O(M^2d)$, totalizando $O(LM^2d)$ ao longo da pilha. Esses termos mantêm fixos o tamanho de lote, o número de cabeças e a largura, omitindo projeções e FFNs.](../img/mdl-transformers-latent-bottleneck.svg)

<!--en:4a3c302e-->
No **Perceiver** :cite:`Jaegle.Gimeno.Brock.ea.2021` (e em reamostradores multimodais de visão–linguagem :cite:`alayrac2022flamingo`), um array aprendido de $M \ll N$ vetores de consulta latentes $\mathbf{Z}_0 \in \mathbb{R}^{M \times d}$ aplica atenção cruzada a uma entrada de $N$ tokens $\mathbf{X} \in \mathbb{R}^{B \times N \times d}$ em $O(M N d)$ operações, após o que $L$ blocos de autoatenção processam o array latente compacto de comprimento $M$ em $O(L M^2 d)$ operações em vez de $O(L N^2 d)$:

<!--en:8f2fe29d-->
## Escolhendo entre os Três Arranjos

<!--en:6c2d164e-->
* **Apenas codificador (`is_causal=False`)** fornece a cada token contexto bidirecional completo em uma única passagem, tornando-se a arquitetura padrão para embeddings densos de texto, reranqueamento, classificação de tokens e arquiteturas visuais não autorregressivas (:numref:`sec_vision-transformer`).

<!--en:0c7e1bbf-->
* **Apenas decodificador (`is_causal=True`)** treina sobre $100\%$ dos tokens da sequência via previsão do próximo token (contra $15\%$ no MLM) e processa prompts e continuações geradas em uma única pilha unificada de parâmetros e cache KV (:numref:`sec_kv-cache`), consolidando-se como a arquitetura dominante para modelos de linguagem de propósito geral.

<!--en:b699e535-->
* **Codificador-decodificador (com atenção cruzada)** destaca-se quando a entrada e a saída têm modalidades ou comprimentos distintos — como espectrogramas de fala para texto no Whisper :cite:`radford2023whisper`, ou arrays visuais e de sensores de alta resolução comprimidos por uma interface de atenção cruzada latente de tamanho fixo (:numref:`fig_latent-bottleneck`).

<!--en:30ac03ff-->
## Resumo

<!--en:aca49938-->
O mesmo `TransformerBlock` pode ser conectado como um **codificador bidirecional** (`is_causal=False`), um **decodificador causal** (`is_causal=True`) ou um **codificador-decodificador com atenção cruzada** (:numref:`fig_three-wirings`). Como a autoatenção sem máscara permite que cada posição leia seu próprio alvo sob previsão do próximo token, codificadores bidirecionais são treinados com **Modelagem de Linguagem Mascarada (MLM)** (:eqref:`eq_mlm`), produzindo uma curva simétrica em formato de U para `loss_by_position` ao longo da janela. Em um **codificador-decodificador**, cada `DecoderBlock` intercala autoatenção causal no destino com **atenção cruzada** (consultas do decodificador atendendo às chaves e aos valores do codificador) e uma FFN por posição, de modo que o codificador executa uma única vez na origem enquanto o decodificador avança de forma autorregressiva. De modo mais geral, a atenção cruzada com $M \ll N$ vetores de consulta aprendidos (`PerceiverEncoder`) comprime uma entrada de $N$ tokens em um gargalo latente de $M$ tokens em tempo $O(M N d + L M^2 d)$ (:numref:`fig_latent-bottleneck`).

<!--en:2294243a-->
## Exercícios

<!--en:2415ae1a-->
1. **A receita de mascaramento 80 / 10 / 10 do BERT.** `mask_tokens` substitui toda posição selecionada ($15\%$ dos bytes) por `<mask>`. Como `<mask>` nunca aparece no ajuste fino nem na inferência, :citet:`Devlin.Chang.Lee.ea.2018` substituem os tokens selecionados por `<mask>` em $80\%$ das vezes, por um token uniformemente aleatório do vocabulário em $10\%$ das vezes e mantêm o token original inalterado nos $10\%$ restantes. Implemente essa regra 80 / 10 / 10 em `mask_tokens` e explique por que manter $10\%$ sem máscara e $10\%$ aleatórios obriga o codificador a preservar representações precisas também nos tokens *não mascarados*, além dos tokens `<mask>`.
   :exlabel:`ex_encdec-masking-recipe`

<!--en:bf5e822e-->
2. **Máscaras de preenchimento em lotes sequência a sequência de comprimentos variáveis.** Quando um lote contém strings de origem com comprimentos variáveis $(s_1, \dots, s_B) \le S$ e strings de destino com comprimentos $(t_1, \dots, t_B) \le T_{\textrm{dec}}$, são necessárias três máscaras booleanas: (a) uma máscara de preenchimento do codificador de forma $(B, 1, S, S)$, (b) uma máscara causal + preenchimento do decodificador de forma $(B, 1, T_{\textrm{dec}}, T_{\textrm{dec}})$ e (c) uma máscara retangular de preenchimento da origem na atenção cruzada de forma $(B, 1, T_{\textrm{dec}}, S)$. Escreva uma função auxiliar `make_seq2seq_masks(src_len, tgt_len, S, T_dec)` que construa as três máscaras e verifique que acrescentar tokens de preenchimento a `src` em `EncoderDecoder` não altera os logits não preenchidos do decodificador.
   :exlabel:`ex_encdec-padding`

<!--en:546c2212-->
3. **Variando a fração de mascaramento $p$ no MLM.** Treine `MaskedLM` por 2000 passos nas frações de mascaramento $p \in \{0.05, 0.15, 0.30, 0.50\}$ e avalie os quatro modelos no mesmo conjunto de validação com $p = 0.15$, `masked.val_dataloader()`. Como $p$ equilibra a contrapartida entre o número de sinais de gradiente supervisionados por lote e a quantidade de contexto íntegro disponível ao redor de cada máscara?

<!--en:694750dc-->
4. **Seta do tempo direta vs. reversa em modelos causais e bidirecionais.** Um modelo de linguagem causal processa o texto da esquerda para a direita ($x_1 \to x_n$). Inverta todas as janelas de bytes em `WikiText103` para que um modelo causal preveja da direita para a esquerda ($x_n \to x_1$), treine por 1000 passos e compare sua perda média de validação por byte e sua curva `loss_by_position` contra o modelo causal da esquerda para a direita e o `MaskedLM` bidirecional. Por que a log-verossimilhança conjunta total $\sum_{t=1}^n \log P(x_t \mid \textrm{past})$ é teoricamente invariante à inversão temporal, e de onde o modelo bidirecional extrai sua vantagem sobre ambas as direções unilaterais?
   :exlabel:`ex_encdec-times-arrow`

<!--en:3b90a346-->
5. **Alinhamento de atenção cruzada endereçado por conteúdo vs. por posição.** Em nosso experimento de inversão de strings, qualquer letra em uma string aleatória pode se repetir, portanto a posição é necessária para distinguir letras duplicadas. Modifique `sample_batch` para que cada string de comprimento 12 seja uma permutação aleatória de 12 letras *distintas*, e treine `EncoderDecoder` removendo o termo posicional da passagem direta do codificador. Por que um codificador de 1 camada sem embeddings posicionais falha na inversão de strings mesmo quando todas as 12 letras são distintas, ao passo que uma tarefa de ordenação (emitir as letras de entrada em ordem alfabética `a..p`) funciona sem nenhum embedding posicional no codificador?
   :exlabel:`ex_encdec-depth-heads`

<!--en:a50359ab-->
6. **Perceiver IO para inversão sequência a sequência.** O Perceiver IO :cite:`Jaegle.Borgeaud.Alayrac.ea.2022` combina um `PerceiverEncoder` ($M$ consultas latentes aprendidas atendendo à entrada de $N$ tokens) com um **decodificador** por atenção cruzada no qual $N_{\textrm{out}}$ embeddings de posições de destino $\mathbf{Q}_{\textrm{out}} \in \mathbb{R}^{N_{\textrm{out}} \times d}$ atendem de forma cruzada aos $M$ vetores latentes $\mathbf{Z}^{(L)} \in \mathbb{R}^{B \times M \times d}$. Construa um `PerceiverAutoencoder` que codifique uma string de 12 letras em $M \in \{2, 4, 8, 12\}$ latentes ($d = 128$) e decodifique a string invertida em uma única passagem paralela de leitura por atenção cruzada. Como a acurácia de inversão varia com o tamanho do gargalo $M$?
   :exlabel:`ex_encdec-perceiver-reversal`

<!--en:34839f7f-->
[Discussões](https://d2l.discourse.group/t/36777)

<!--en:6048b93f-->
Codificadores Bidirecionais, Codificadores-Decodificadores e Atenção Cruzada<br>**três arranjos de blocos · modelagem de linguagem mascarada · atenção cruzada sequência a sequência · gargalos latentes do Perceiver**

<!--en:8cdd20b6-->
::: {.slide title="Por Que o Mascaramento Causal Prejudica Quando a Entrada Completa É Conhecida"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:4999b5af-->
- **Desambiguação de lacuna:** em `Homarus gammarus, known as _he European lobster`, o prefixo esquerdo `known as ` admite centenas de continuações, enquanto o contexto direito `he European` fixa univocamente o byte ausente em `t` (probabilidade de $96\text{--}97\%$).

<!--en:37481860-->
- **Ganho do contexto bilateral:** nas janelas de bytes do WikiText-103, reconstruir um byte mascarado cai de **$\sim 2.4\text{ nats}$** na borda unilateral de 1 lado para **$\approx 1.55\text{ nats}$** no interior bilateral de 2 lados.

<!--en:9dbc3829-->
::: {.slide title="Um Bloco Transformer, Três Arranjos Canônicos"}

<!--en:161e9166-->
[Taxonomia Arquitetural]{.kicker}

<!--en:e2a20ee6-->
- **1. Apenas codificador (`is_causal=False`):** cada token atende a todos os tokens ao longo de todas as $L$ camadas em uma única passagem bidirecional (BERT, RoBERTa, ViT).

<!--en:38126379-->
- **2. Apenas decodificador (`is_causal=True`):** cada token atende apenas às posições $j \le i$, tratando leitura de prompt e geração em uma única pilha homogênea (GPT, Llama 3, Qwen3).

<!--en:afac055b-->
- **3. Codificador-decodificador:** um codificador bidirecional mapeia a origem $\mathbf{X}_{\text{src}} \to \mathbf{H}_{\text{enc}}$, e um decodificador causal gera $\mathbf{Y}_{\text{tgt}}$ lendo $\mathbf{H}_{\text{enc}}$ via **atenção cruzada** (Transformer de 2017, T5, Whisper).

<!--en:e4c10e20-->
::: {.slide title="Um Codificador Bidirecional Remove a Máscara Causal" only="pytorch"}

<!--en:0cc5f3e5-->
[Implementação do Codificador]{.kicker}

<!--en:5f2336b2-->
Remover a máscara triangular de `d2l.TransformerBlock` converte uma pilha causal em `TransformerEncoder`, mapeando um lote $(B, n)$ de IDs de tokens em representações contextuais bidirecionais em $\mathbb{R}^{B \times n \times d}$:

<!--en:97508c8c-->
Cada vetor de saída $\mathbf{h}_i^{(L)} \in \mathbb{R}^d$ resume a sequência inteira sob o ponto de vista da posição $i$; agregar ao longo das posições (pooling médio ou leitura do índice 0) produz um único embedding de largura fixa por documento.

<!--en:0f63717e-->
::: {.slide title="Um Codificador Bidirecional Remove a Máscara Causal" only="jax"}

<!--en:0cc5f3e5-2-->
[Implementação do Codificador]{.kicker}

<!--en:5f2336b2-2-->
Remover a máscara triangular de `d2l.TransformerBlock` converte uma pilha causal em `TransformerEncoder`, mapeando um lote $(B, n)$ de IDs de tokens em representações contextuais bidirecionais em $\mathbb{R}^{B \times n \times d}$:

<!--en:97508c8c-2-->
Cada vetor de saída $\mathbf{h}_i^{(L)} \in \mathbb{R}^d$ resume a sequência inteira sob o ponto de vista da posição $i$; agregar ao longo das posições (pooling médio ou leitura do índice 0) produz um único embedding de largura fixa por documento.

<!--en:caa34b13-->
::: {.slide title="Armadilha: Por Que Codificadores Não Podem Treinar na Perda do Próximo Token"}

<!--en:121d0f94-->
[Risco de Vazamento de Informação]{.kicker}

<!--en:1c3bfe33-->
- **Vazamento direto na camada 1:** a consulta $t$ atende diretamente à chave $t+1$, copiando o embedding-alvo $\mathbf{e}_{x_{t+1}}$ para $\mathbf{h}_t^{(1)}$.

<!--en:d918912f-->
- **Vazamento em múltiplos saltos na camada 2:** mesmo que $(t, t+1)$ fosse mascarado, a consulta $t$ na camada 2 atende à posição $t+2$ (ou $t-1$), que já leu $x_{t+1}$ na camada 1.

<!--en:ba91b82b-->
- **Regra:** todo token-alvo $x_i$ ($i \in \mathcal{M}$) deve ser substituído por `<mask>` na entrada antes da camada 1.

<!--en:938f758a-->
::: {.slide title="Modelagem de Linguagem Mascarada (MLM)"}

<!--en:270c247e-->
[Pré-Treinamento Bidirecional]{.kicker}

<!--en:ad1ada60-->
Introduzida no **BERT** (Devlin et al., 2018), a **Modelagem de Linguagem Mascarada** amostra um subconjunto aleatório de posições $\mathcal{M} \subset \{1, \dots, n\}$ (com probabilidade $p = 0.15$), substitui cada $x_i$ ($i \in \mathcal{M}$) por um ID de token dedicado `<mask>` em $\tilde{\mathbf{x}}$ e calcula a entropia cruzada *apenas* no subconjunto mascarado $\mathcal{M}$:

<!--en:89fea7c4-->
- **Mascaramento de rótulos (`-100`):** posições não mascaradas ($i \notin \mathcal{M}$, $85\%$ dos tokens) recebem rótulo-alvo `-100`, contribuindo contexto sem adicionar termos triviais de cópia à perda.

<!--en:8d8f3462-->
- **Contrapartida de eficiência amostral:** cada janela de treinamento supervisiona apenas $15\%$ de seus tokens (cerca de $10$ bytes em $64$), contra $100\%$ dos tokens em um GPT causal.

<!--en:ac3a6af9-->
::: {.slide title="A Curva de Perda em Formato de U ao Longo das Posições da Janela"}

<!--en:68ad9631-->
[Valor do Contexto Bilateral]{.kicker}

<!--en:0eebc105-->
Avaliar nosso `MaskedLM` em nível de bytes de 4 blocos ao longo das posições da janela $t \in \{0, \dots, 63\}$ contrasta fortemente com a curva monotonicamente decrescente de um modelo causal:

<!--en:0b203097-->
- **Perfil simétrico de banheira (em formato de U):** posições internas ($t \in [16, 47]$) contam com contexto à esquerda e à direita, atingindo perda média plana de **$\approx 1.55\text{ nats/byte}$** ($\approx 53\%$ de acurácia exata por byte).

<!--en:f174e77c-->
- **Penalidade de borda em $t = 0$ e $t = 63$:** nas duas fronteiras da janela, onde um lado do contexto é truncado, a perda salta para **$2.36\text{--}2.44\text{ nats/byte}$**, quantificando a vantagem de $\sim 0.85\text{-nat}$ proporcionada pelo segundo lado de contexto.

<!--en:3426b424-->
::: {.slide title="Como o Contexto à Direita Resolve Lacunas Ambíguas"}

<!--en:4c18e4bc-->
[Sondagem Qualitativa]{.kicker}

<!--en:c0941cc5-->
- Mascarar bytes individuais em `'Homarus gammarus , known as the European lobster'` mostra como a atenção bidirecional funde restrições ortográficas à esquerda e à direita:

<!--en:44b657f1-->
- Na posição 28 (`known as _he European`), o codificador atribui $96\text{--}97\%$ de probabilidade a `'t'`; na posição 22 (`kno_n as`), atribui $47\text{--}66\%$ a `'w'`.

<!--en:2fbf75f5-->
::: {.slide title="Como o Contexto à Direita Resolve Lacunas Ambíguas (cont.)"}

<!--en:4c18e4bc-2-->
[Sondagem Qualitativa]{.kicker}

<!--en:e74d86d3-->
A sondagem mascara um byte por vez e imprime os três principais palpites do codificador para ele:

<!--en:d1b9c804-->
::: {.slide title="Alinhamento Sequência a Sequência: Inversão de Strings"}

<!--en:c119ee6c-->
[Benchmark de Codificador-Decodificador]{.kicker}

<!--en:943ce95e-->
- **Entrada do decodificador com *teacher forcing* (`dec_in`):** prefixa `<bos>` (`id = 16`) e desloca o alvo invertido uma posição à direita: `dec_in` $= (\texttt{<bos>}, x_T, \dots, x_2)$ prevê `tgt` $= (x_T, \dots, x_1)$.

<!--en:b08140a8-->
- **Alinhamento exato de referência:** para emitir a posição de destino $t$, o decodificador precisa recuperar o token de origem na posição $T - 1 - t$ (isto é, $x_{T - t}$) ao longo da **antidiagonal** $(t, T - 1 - t)$.

<!--en:a3291564-->
::: {.slide title="Alinhamento Sequência a Sequência: Inversão de Strings (cont.)"}

<!--en:c119ee6c-2-->
[Benchmark de Codificador-Decodificador]{.kicker}

<!--en:954cf6d9-->
Amostrar um lote constrói a origem, sua inversão como destino e a entrada deslocada do decodificador:

<!--en:7733238a-->
::: {.slide title="O Bloco do Decodificador: Adicionando uma Subcamada de Atenção Cruzada"}

<!--en:f48e9797-->
[Anatomia do Bloco do Decodificador]{.kicker}

<!--en:3d11f1ea-->
- Cada `DecoderBlock` contém **três** subcamadas residuais pré-normalizadas sobre o fluxo de destino $\mathbf{X} \in \mathbb{R}^{B \times T_{\text{dec}} \times d}$ dada a origem codificada $\mathbf{H}_{\text{enc}} \in \mathbb{R}^{B \times T_{\text{src}} \times d}$:
  $$\mathbf{U} = \mathbf{X} + \mathrm{SelfAttn}_{\mathrm{causal}}(\mathrm{Norm}_1(\mathbf{X}))$$
  $$\mathbf{V} = \mathbf{U} + \mathrm{CrossAttn}(\mathrm{Norm}_2(\mathbf{U}), \mathbf{H}_{\mathrm{enc}}, \mathbf{H}_{\mathrm{enc}})$$
  $$\mathbf{Y} = \mathbf{V} + \mathrm{FFN}(\mathrm{Norm}_3(\mathbf{V}))$$

<!--en:d1eac44d-->
::: {.slide title="Implementando DecoderBlock em Código" only="pytorch"}

<!--en:ce0f4436-->
[Implementação]{.kicker}

<!--en:89cbcf40-->
Observe que `self_attention` aplica uma máscara causal sobre o prefixo de destino, enquanto `cross_attention` atende sobre toda a origem codificada `enc` (usando apenas uma `cross_mask` opcional de preenchimento da origem):

<!--en:801e2e2d-->
Durante a inferência autorregressiva, `enc = self.encoder(src)` e suas projeções chave–valor da atenção cruzada dependem apenas da sequência de origem, podendo ser calculadas **uma vez por prompt** e armazenadas em cache (nosso `reverse` as recalcula a cada passo por simplicidade; apenas o codificador roda uma única vez).

<!--en:cbcbbb49-->
::: {.slide title="Implementando DecoderBlock em Código" only="jax"}

<!--en:ce0f4436-2-->
[Implementação]{.kicker}

<!--en:89cbcf40-2-->
Observe que `self_attention` aplica uma máscara causal sobre o prefixo de destino, enquanto `cross_attention` atende sobre toda a origem codificada `enc` (usando apenas uma `cross_mask` opcional de preenchimento da origem):

<!--en:801e2e2d-2-->
Durante a inferência autorregressiva, `enc = self.encoder(src)` e suas projeções chave–valor da atenção cruzada dependem apenas da sequência de origem, podendo ser calculadas **uma vez por prompt** e armazenadas em cache (nosso `reverse` as recalcula a cada passo por simplicidade; apenas o codificador roda uma única vez).

<!--en:c4cc0fbc-->
::: {.slide title="Treinamento e Decodificação Gulosa na Inversão de Strings"}

<!--en:7c2cac5e-->
[Seq2Seq de Ponta a Ponta]{.kicker}

<!--en:01bb59df-->
Treinar um `EncoderDecoder` de 1 bloco em novos lotes aleatórios de $128$ strings reduz a entropia cruzada de $\ln 16 \approx 2.77\text{ nats}$ para $0.002\text{ nats}$ em $300$ passos, alcançando $100\%$ de acerto exato em $1{,}000$ strings de teste inéditas:

<!--en:0b5b3852-->
::: {.slide title="Compondo Máscaras nas Três Camadas de Atenção"}

<!--en:1c82926c-->
[Regras de Mascaramento]{.kicker}

<!--en:ba807f98-->
- **1. Autoatenção do codificador $(S \times S)$:** máscara de preenchimento da origem ($j < s_b$).

<!--en:ca4a7f7f-->
- **2. Autoatenção do decodificador $(T_{\text{dec}} \times T_{\text{dec}})$:** triângulo inferior causal $\land$ máscara de preenchimento do destino.

<!--en:88ab4966-->
- **3. Atenção cruzada $(T_{\text{dec}} \times S)$:** **apenas** máscara de preenchimento da origem — nunca aplique máscara causal à atenção cruzada, pois o token de destino $t = 0$ precisa ler imediatamente o token de origem $S - 1$.

<!--en:47901212-->
::: {.slide title="Armadilha: Pesos de Atenção Cruzada Mostram Atribuição?"}

<!--en:9b60c60d-->
[Armadilha de Interpretabilidade]{.kicker}

<!--en:1168a659-->
- **Sem autoatenção no codificador (`without`, mapa de calor à direita):** a posição $j$ do codificador guarda apenas o token $x_j$, forçando a atenção cruzada sobre a antidiagonal exata $(t, T-1-t)$ ($100\%$ das linhas).

<!--en:8289abf2-->
- **Com autoatenção no codificador (`with`, mapa de calor à esquerda):** ambos os modelos alcançam $99.9\text{--}100\%$ de acurácia na inversão, mas a atenção cruzada alinha-se à antidiagonal em apenas $15\%\text{--}17\%$ das linhas porque a camada de autoatenção do codificador já pode permutar ou condensar tokens entre posições.

<!--en:8baa5017-->
::: {.slide title="Atenção Cruzada como Gargalo Latente de Tamanho Fixo"}

<!--en:05922e76-->
[Arquitetura Perceiver]{.kicker}

<!--en:44e68c32-->
- **Desacoplando o custo computacional do comprimento de entrada $N$:** em `CrossAttn`, o comprimento da sequência de saída é igual ao número de **consultas $M$**, e não ao número de **chaves/valores $N$**.

<!--en:15e90338-->
- **Perceiver (Jaegle et al., 2021):** usa $M \ll N$ vetores de consulta latentes aprendidos $\mathbf{Z}_0 \in \mathbb{R}^{M \times d}$ para atender de forma cruzada a uma entrada de $N$ tokens em tempo **$O(M N d)$** e, em seguida, executa $L$ blocos de autoatenção no array latente curto em tempo **$O(L M^2 d)$**, eliminando o gargalo $O(L N^2 d)$.

<!--en:ffd2b380-->
::: {.slide title="Implementando PerceiverEncoder em Dez Linhas" only="pytorch"}

<!--en:cdeef85c-->
[Código do Gargalo Latente]{.kicker}

<!--en:c99ec4e2-->
::: {.slide title="Implementando PerceiverEncoder em Dez Linhas" only="jax"}

<!--en:cdeef85c-2-->
[Código do Gargalo Latente]{.kicker}

<!--en:9290867c-->
::: {.slide title="Escolhendo entre os Três Arranjos em Sistemas Modernos"}

<!--en:79da16e4-->
[Guia de Decisão Arquitetural]{.kicker}

<!--en:1208c7fa-->
- **Apenas codificador:** contexto bilateral completo de 2 lados em uma única passagem paralela (embeddings, reranqueadores, ViT).

<!--en:57efd542-->
- **Apenas decodificador:** supervisiona $100\%$ dos tokens por passagem com uma pilha unificada e cache KV (LLMs gerais, código, chat).

<!--en:7a411dc2-->
- **Codificador-decodificador:** codifica um sinal longo de origem uma única vez e decodifica saídas compactas via atenção cruzada (fala para texto no Whisper, reamostradores Perceiver).

<!--en:089fe715-->
::: {.slide title="Teste de Conceitos: Mascaramento, Complexidade e Escolha de Arranjo"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:6d48d68f-->
Resolva estas três questões arquiteturais:

<!--en:64f43024-->
1. **Contagem de pares no Perceiver:** suponha que um array de áudio ou imagem tenha $N = 8{,}192$ tokens e que um `PerceiverEncoder` use $M = 64$ latentes aprendidos e $L = 6$ blocos de autoatenção latente. Compare o número de pares de pontuação de atenção por cabeça no Perceiver contra um codificador de autoatenção completa de 6 camadas.

<!--en:2c2052fc-->
2. **Cache na atenção cruzada:** durante a decodificação autorregressiva de $T_{\text{dec}} = 100$ tokens de destino a partir de uma origem codificada de comprimento $T_{\text{src}} = 1{,}000$, quantas vezes as projeções de chave e valor da atenção cruzada $\mathbf{H}_{\text{enc}}\mathbf{W}_k, \mathbf{H}_{\text{enc}}\mathbf{W}_v$ precisam ser calculadas?

<!--en:8ef5f784-->
3. **Seleção de arquitetura:** você precisa converter $50\text{ million}$ descrições de produtos em vetores de dimensão $768$ para busca por vizinhos mais próximos. Qual arranjo você escolhe e por quê?

<!--en:557b98b6-->
**Respostas:**

<!--en:2fc3049d-->
1. **Codificador completo:** $6 \times 8192^2 \approx \mathbf{4.03 \times 10^8}$ pares/cabeça. **Perceiver:** $64 \times 8192 + 6 \times 64^2 = 524{,}288 + 24{,}576 \approx \mathbf{5.49 \times 10^5}$ pares/cabeça (**$734\times$ menos**).

<!--en:8dadebd0-->
2. **Uma única vez**, se forem colocadas em cache logo após o término do codificador, pois $\mathbf{H}_{\text{enc}}$ nunca muda conforme os tokens de destino são gerados (um laço ingênuo como nosso `reverse` as recalcula a cada passo).

<!--en:cad42121-->
3. **Apenas codificador:** cada token beneficia-se do contexto bidirecional completo, e cada descrição recebe seu embedding em uma única passagem direta paralela, sem laço de decodificação autorregressiva.

<!--en:80e112eb-->
::: {.slide title="Resumo: Codificadores, Decodificadores e Atenção Cruzada"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:d63ef6ea-->
- **Codificador bidirecional + MLM:** a autoatenção sem máscara lê o contexto completo à esquerda e à direita; substituir $15\%$ dos tokens por `<mask>` evita vazamento do alvo.

<!--en:5ec3ebfa-->
- **Atenção cruzada:** conecta pilhas separadas de origem e destino ($\mathbf{Q}$ vindo do destino, $\mathbf{K}, \mathbf{V}$ vindos de $\mathbf{H}_{\text{enc}}$).

<!--en:7a591657-->
- **Gargalo latente do Perceiver:** $M \ll N$ consultas aprendidas reduzem o custo de atenção de $O(L N^2 d)$ para $O(M N d + L M^2 d)$.
