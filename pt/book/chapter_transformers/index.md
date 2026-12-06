<!--en:325423f8-->
# Transformers

<!--en:e785897f-->
O :numref:`chap_attention` desenvolveu a camada de atenção multicabeça, as codificações posicionais e variantes de atenção que escalam para contextos longos. A atenção isolada, contudo, é apenas um operador de mistura de tokens: sem transformações não lineares por token, conexões residuais e normalização, empilhar camadas de atenção não produz uma rede profunda treinável. Este capítulo reúne a atenção em arquiteturas **Transformer** completas :cite:`Vaswani.Shazeer.Parmar.ea.2017` e estuda como elas são treinadas, servidas e escaladas.

<!--en:2bb20a08-->
Começamos construindo e treinando a pilha causal desde a base. A :numref:`sec_transformer-block` combina atenção multicabeça com uma rede *feed-forward* por posição dentro de um fluxo residual pré-normalizado (`RMSNorm` e `SwiGLU`), mostrando por que o escalonamento das projeções residuais ($1/\sqrt{2L}$) e a normalização consulta–chave mantêm limitadas as normas do sinal e os logits de atenção ao longo da profundidade. A :numref:`sec_gpt` empilha esses blocos causais entre embeddings de tokens e uma cabeça de modelagem de linguagem com pesos compartilhados, treina um GPT em nível de bytes no WikiText-103 frente a um baseline recorrente equivalente, carrega pesos pré-treinados do GPT-2 (`124M`) para examinar amostragem com temperatura e top-$k$, e sintetiza a receita arquitetural compartilhada pelos LLMs modernos de pesos abertos (:numref:`sec_modern-recipe`). Como a geração autorregressiva ingênua recalcula todo o prefixo a cada passo, a :numref:`sec_kv-cache` introduz o cache chave–valor, contrasta o *prefill* limitado por computação com a decodificação limitada por largura de banda de memória no modelo *roofline* de hardware, e comprime o cache ao longo do número de cabeças (atenção de consultas agrupadas e multiconsulta), da largura de canais (projeções chave–valor de posto baixo) e do comprimento da sequência (janelas deslizantes com sumidouros de atenção).

<!--en:77ccb35a-->
Nem toda tarefa é geração causal de texto. A :numref:`sec_transformer` contrasta decodificadores causais com codificadores bidirecionais treinados via modelagem de linguagem mascarada :cite:`Devlin.Chang.Lee.ea.2018` e codificadores-decodificadores sequência a sequência acoplados por atenção cruzada, incluindo gargalos latentes de tamanho fixo :cite:`Jaegle.Gimeno.Brock.ea.2021`. A :numref:`sec_vision-transformer` aplica então o codificador bidirecional diretamente a imagens projetando patches não sobrepostos de pixels em embeddings de tokens :cite:`Dosovitskiy.Beyer.Kolesnikov.ea.2021`, comparando a estrutura posicional 2D aprendida e a eficiência amostral contra uma ResNet de mesma contagem de parâmetros.

<!--en:fe1fa0b4-->
Por fim, voltamo-nos às leis de escala e à computação condicional. A :numref:`sec_scaling-laws` contabiliza parâmetros ($N \approx 12 L d^2$) e FLOPs de treinamento ($C \approx 6 N D$), treina uma grade de 15 modelos, utiliza os ajustes publicados em leis de potência de Chinchilla :cite:`kaplan2020scaling,hoffmann2022training` para traçar curvas IsoFLOP e a repartição ótima sob orçamento fixo de computação, e explica por que o custo total de inferência ao longo da vida útil empurra o pré-treinamento moderno para modelos menores treinados muito além da razão de tokens por parâmetro de Chinchilla. A :numref:`sec_moe` desacopla a capacidade de parâmetros armazenados dos FLOPs por token ao substituir a rede *feed-forward* densa por um banco de especialistas roteados :cite:`Shazeer.Mirhoseini.Maziarz.ea.2017,fedus2022switch`, comparando o balanceamento por perda auxiliar contra o controle de viés do roteador sem perda auxiliar :cite:`Wang.Gao.Zeng.ea.2024`, e a :numref:`sec_transformers-further-reading` revisa extensões em posicionamento de normalização, atenção latente e decodificação especulativa.

<!--en:e6c857bf-->
Transformers: De um Único Bloco às Arquiteturas de Fronteira<br>**fluxo residual · pré-normalização e SwiGLU · GPT · cache KV e roofline · codificadores e ViT · leis de escala · Mistura de Especialistas**

<!--en:296b0aa1-->
::: {.slide title="Por Que a Atenção Sozinha Não Basta"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:8fb6c38e-->
- **Falta de não linearidade por token:** sem uma FFN por posição, camadas empilhadas de atenção não conseguem sintetizar características não lineares hierárquicas dentro do vetor de cada token.

<!--en:5b46cad7-->
- **Instabilidade em profundidade e barreiras de largura de banda:** pilhas profundas exigem fluxos residuais pré-normalizados, e a geração transfere todos os $12 L d^2$ pesos dos blocos e o cache KV a partir da HBM.

<!--en:4068a1dd-->
::: {.slide title="Os Quatro Pilares Arquiteturais do Capítulo §{num:chap_transformers}"}

<!--en:c7d201c1-->
[Roteiro Arquitetural]{.kicker}

<!--en:253ff008-->
- **1. Construir e treinar (§§{sec_transformer-block}–§{num:sec_gpt}):** pré-normalização, `RMSNorm`, `QK-Norm`, escala $1/\sqrt{2L}$, `SwiGLU` e pré-treinamento de GPT apenas decodificador.

<!--en:af465b30-->
- **2. Servir e comprimir (§{sec_kv-cache}):** cache KV, análise *roofline*, GQA, MLA de posto baixo e sumidouros de atenção.

<!--en:a69656bd-->
- **3. Reconectar e escalar (§§{sec_transformer}–§{num:sec_moe}):** codificadores, atenção cruzada, patches de ViT, leis de escala de Chinchilla e Mistura Esparsa de Especialistas (MoE).

<!--en:bf119ab2-->
::: {.slide title="Benchmarks Concretos em uma Única GPU ao Longo do Capítulo §{num:chap_transformers}"}

<!--en:ff9e6bb1-->
[Exemplos Práticos]{.kicker}

<!--en:b30403f7-->
- Todo mecanismo arquitetural neste capítulo é verificado em modelos reprodutíveis que treinam ou são perfilados em uma única GPU em poucos minutos:

<!--en:f8ebc089-->
- **Validação de ponta a ponta:** desde auditorias de inicialização com 32 camadas e pré-treinamento em bytes no WikiText-103 até perfilamento *roofline* em RTX 4090, grade de escala com 15 modelos e roteamento MoE com 8 especialistas.

<!--en:9913bfa1-->
::: {.slide title="Do Transformer de 2017 à Receita Moderna"}

<!--en:688e3215-->
[A Receita Moderna]{.kicker}

<!--en:aeced3fa-->
- Todo modelo neste capítulo é uma instância de um único construtor parametrizado cujos padrões correspondem aos LLMs de fronteira de pesos abertos (`RMSNorm`, `RoPE`, `SwiGLU`, GQA/MLA, MoE).

<!--en:b3f79a21-->
- **A seguir (§{sec_transformer-block} O Bloco Transformer):** como o posicionamento pré-normalizado, `RMSNorm`, `QK-Norm` e `SwiGLU` evitam o colapso de tokens e mantêm os gradientes bem-comportados ao longo da profundidade.
