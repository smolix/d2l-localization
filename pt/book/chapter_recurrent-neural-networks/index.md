<!--en:37fbf7fc-->
# Modelos de Sequência

<!--en:1940ee51-->
Depois de dedicar dois capítulos a imagens, encerramos esta parte do livro voltando-nos
para dados sequenciais. Todos os modelos que construímos até aqui esperam uma entrada de
forma fixa, como um vetor tabular de atributos ou uma grade de $28 \times 28$
pixels, e tratam cada exemplo de maneira independente. Uma frase, uma gravação de áudio,
um vídeo ou um fluxo de medições de sensores comporta-se de modo bem diferente: seu
comprimento varia de um exemplo para o seguinte, e seus elementos dependem fortemente uns
dos outros e da ordem em que chegam. Considere a frase de abertura
de *The Time Machine*, de H. G. Wells, que serve como nosso conjunto de dados
recorrente ao longo deste capítulo: “The Time Traveller (for so it will be
convenient to speak of him) was expounding a recondite matter to us.” Adivinhar
a última palavra exige ler na ordem as dezenove palavras que a antecedem. Como um
único modelo pode fazer essa predição quando o texto precedente pode ser
arbitrariamente longo?

<!--en:7115d391-->
Claude Shannon formulou essa questão como um jogo de adivinhação :cite:`Shannon.1951`,
estimando a previsibilidade do inglês impresso ao pedir que leitores humanos
adivinhassem um trecho um caractere por vez. Um *modelo de linguagem* joga esse mesmo
jogo: atribui uma probabilidade ao próximo *token* (seja um caractere, uma
subpalavra ou uma palavra inteira) dados os tokens que o precederam, e pode gerar
texto novo realimentando cada token escolhido como sua próxima entrada.

<!--en:82f17362-->
Como o histórico já lido cresce a cada passo, restringir a atenção
a uma janela fixa de tokens recentes descarta tudo o que veio antes. Uma *rede
neural recorrente* (RNN), em vez disso, mantém um *estado oculto* de tamanho fixo que
resume a sequência lida até o momento, atualizando esse estado com os mesmos
parâmetros após cada token. Mesmo onde grandes modelos de linguagem modernos substituem
a recorrência por atenção (:numref:`chap_attention`) ou por modelos estruturados de espaço
de estados (:numref:`chap_modern_rnn`), o maquinário central deste
capítulo — tokenização em subpalavras, avaliação por perplexidade e bits por byte, e
decodificação autorregressiva — permanece inalterado.

<!--en:72abfdcf-->
Começamos formulando a previsão autorregressiva de sequências e observando por que
rollouts de múltiplos passos se degradam muito mais rápido do que predições de um passo
(:numref:`sec_sequence`). Em seguida, convertemos texto bruto em sequências de tokens de
subpalavras via Codificação por Pares de Bytes (BPE) em nível de bytes (:numref:`sec_text-sequence`) e
construímos modelos de linguagem de $n$-gramas baseados em contagens ao lado das métricas de perplexidade e
bits por byte (:numref:`sec_language-model`). Depois, formulamos e
implementamos modelos de linguagem com redes neurais recorrentes do zero e com
APIs de alto nível (:numref:`sec_rnn`), estabilizando o treinamento com corte de
gradiente e comparando as representações aprendidas contra $n$-gramas com suavização de
Kneser–Ney. Por fim, a :numref:`sec_bptt` deduz a retropropagação através do tempo para
explicar por que os gradientes de RNNs padrão desvanecem ou explodem, e a
:numref:`sec_decoding` estuda a busca gulosa, a busca em feixe e métodos de amostragem
truncada para geração de texto.

<!--en:a013cd3a-->
Modelos de Sequência e Redes Neurais Recorrentes<br>**autorregressão · tokenização em subpalavras BPE · modelos de linguagem · perplexidade e bits por byte · RNNs · BPTT · decodificação**

<!--en:15ff545e-->
::: {.slide title="Por Que Modelos Feedforward de Forma Fixa Falham em Sequências"}

<!--en:25d9aa8a-->
[Motivação e Problema Central]{.kicker}

<!--en:25f13b36-->
- **Contexto causal ilimitado:** completar a frase de abertura de 20 palavras de *The Time Machine*, de H. G. Wells, exige integrar dezenove palavras precedentes na ordem temporal exata.

<!--en:80079357-->
- **Explosão combinatória de contextos:** acompanhar 20 tokens sobre um vocabulário de 1024 tokens gera $1024^{20} \approx 10^{60}$ contextos; mesmo em trincas de 3 palavras ($n = 3$), $87\%$ das trincas de teste nunca aparecem no treinamento.

<!--en:c4c68f58-->
- **Compressão em estado limitado:** um modelo de sequência precisa comprimir um prefixo arbitrariamente longo $x_{<t} = (x_1, \ldots, x_{t-1})$ em uma representação de tamanho fixo com contagem constante de parâmetros e custo $O(1)$ por passo.

<!--en:281e28aa-->
::: {.slide title="Roteiro do Capítulo §{num:chap_rnn}: De Séries Temporais à Decodificação"}

<!--en:b514d0e1-->
[Progressão Arquitetural]{.kicker}

<!--en:4701a887-->
- **Dados e representação (§§{sec_sequence}–§{num:sec_text-sequence}):** formular a autorregressão pela regra da cadeia (janelas de $m$ passos vs. estado latente $\mathbf{h}_t$) e converter cadeias UTF-8 brutas em IDs de subpalavras via Codificação por Pares de Bytes (BPE) pré-tokenizada.

<!--en:829fa6e4-->
- **Pontuação probabilística e RNNs (§§{sec_language-model}–§{num:sec_rnn}):** avaliar $n$-gramas de Kneser–Ney em bits por byte invariantes ao tokenizador ($\textrm{bpb}$) e depois substituir tabelas de contagem por uma célula recorrente $\tanh$ com pesos compartilhados estabilizada por corte global de gradiente.

<!--en:ce722e62-->
- **Atribuição de crédito e decodificação (§§{sec_bptt}–§{num:sec_decoding}):** deduzir a Retropropagação Através do Tempo (BPTT) para explicar por que gradientes desvanecem ou explodem, e comparar busca em feixe contra amostradores truncados ($\text{top-}k$, $\text{top-}p$, $\text{min-}p$).

<!--en:a94c4ee8-->
::: {.slide title="Benchmarks Quantitativos de Ponta a Ponta na Novela de Wells"}

<!--en:4ed205ed-->
[Âncoras Empíricas]{.kicker}

<!--en:de6cf1d0-->
- **Deriva em múltiplos passos e compressão em subpalavras (§§{sec_sequence}–§{num:sec_text-sequence}):** o AR($4$) linear atinge MSE de $0.05$ em 1 passo sobre uma onda senoidal ruidosa, mas degrada $5\times$, para $0.25$, no rollout de 64 passos; o BPE-1024 comprime *The Time Machine* para $2.72$ bytes/token sem nenhum OOV.

<!--en:ae1ca8a4-->
- **Modelos de linguagem por contagem vs. neurais (§§{sec_language-model}–§{num:sec_rnn}):** Kneser–Ney reduz a PPL de trigramas de palavras de $2{,}481 \to 300$ ($1.90$ bpb em texto BPE-1024 em minúsculas); em texto bruto, `RNNLMScratch` com corte (estado de $512$ bytes, $89\%$ dos parâmetros nas camadas de vocabulário) atinge $2.12$ bpb, empatando com um trigrama de Kneser–Ney ($2.09$).

<!--en:fc45e067-->
- **Horizonte de gradiente e geração (§§{sec_bptt}–§{num:sec_decoding}):** apesar de $\rho(\mathbf{W}_{\textrm{hh}}) \approx 1.80$, a contração de $\tanh'$ ($\approx 0.27$) reduz os gradientes para menos de $1\%$ em $8$ passos; amostradores truncados restauram `distinct-3` $\approx 0.99$.

<!--en:d709b8c3-->
::: {.slide title="Teste de Conceitos: Projetando um Modelo de Linguagem de Ponta a Ponta"}

<!--en:929b7671-->
[Teste de Conceitos]{.kicker}

<!--en:8c949491-->
Antes de mergulhar na §{sec_sequence}, teste como interagem os componentes do pipeline de modelagem de sequências:

<!--en:1974da16-->
1. **Tokenizador vs. perplexidade:** o Modelo A usa um vocabulário de 27 caracteres e atinge perplexidade de teste $\textrm{PPL} = 6.5$. O Modelo B usa um vocabulário BPE de 1024 tokens ($2.78$ bytes/token) e atinge $\textrm{PPL} = 60.0$. Qual modelo comprime melhor o texto de teste em bits por byte?

<!--en:d54e0235-->
2. **Memória de estado vs. comprimento da sequência:** quantos bytes de memória de estado oculto uma RNN `float32` de camada única com $h = 128$ unidades exige para processar uma janela de 32 tokens em comparação com um livro de 1 000 000 de tokens?

<!--en:37fb2086-->
3. **Descompasso entre treinamento e inferência:** por que um modelo autorregressivo pode alcançar baixa perda de entropia cruzada em 1 passo durante o treinamento com ensino forçado e ainda assim degenerar em texto repetitivo ou fora de tópico durante a geração livre?

<!--en:557b98b6-->
**Respostas:**

<!--en:a024acd9-->
1. **O Modelo B vence:** o Modelo A de caracteres (1 byte/caractere) usa $\log_2(6.5) / 1.0 \approx 2.70$ bits/byte, ao passo que o Modelo B com BPE usa $\log_2(60.0) / 2.78 \approx 5.91 / 2.78 \approx 2.13$ bits/byte. A perplexidade bruta não é comparável entre diferentes granularidades de token.

<!--en:d70b9865-->
2. **Idêntico ($512$ bytes):** $128 \times 4\text{ bytes} = 512\text{ bytes}$ por sequência independentemente do comprimento $T$, pois $\mathbf{h}_t$ sobrescreve $\mathbf{h}_{t-1}$ no próprio lugar a cada passo.

<!--en:41617665-->
3. **Viés de exposição e acúmulo de erros:** o ensino forçado alimenta sempre prefixos verdadeiros $x_{<t}$, enquanto a geração realimenta tokens autoamostrados $\hat{x}_t$; um único token improvável da cauda ou ciclo determinístico empurra o estado $\mathbf{h}_t$ para fora da distribuição de treinamento.

<!--en:e6e88fe1-->
::: {.slide title="Principais Conclusões: O Pipeline de Modelagem de Sequências"}

<!--en:1038e504-->
[Síntese do Capítulo]{.kicker}

<!--en:91bc384f-->
- **Subpalavras universais e pontuação invariante (§§{sec_text-sequence}–§{num:sec_language-model}):** o BPE pré-tokenizado em nível de bytes elimina tokens `<unk>` reservando IDs especiais acima de $|\mathcal{V}_{\textrm{BPE}}|$; bits por byte ($\textrm{bpb}$) comparam qualquer tokenização em uma escala comum de compressão sem perdas.

<!--en:8f4729de-->
- **Recorrência de memória constante e BPTT (§§{sec_rnn}–§{num:sec_bptt}):** pesos compartilhados atualizam um estado de tamanho fixo $\mathbf{H}_t \in \mathbb{R}^{b \times h}$ em $O(1)$ por passo; a BPTT truncada limita a memória a $O(T_0 bh)$ e o corte global de norma evita passos explosivos de gradiente.

<!--en:c62b15e0-->
- **Decodificação autorregressiva controlada (§{sec_decoding}):** a busca em feixe normalizada por comprimento atende tarefas restritas, enquanto temperatura + truncamento da cauda com $\text{top-}p / \text{min-}p$ eliminam laços de repetição na geração aberta.
