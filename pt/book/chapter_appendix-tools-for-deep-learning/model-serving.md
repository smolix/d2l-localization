<!--en:6d566a4e-->
# Servindo Modelos

<!--en:d8564eaf-->
Os modelos de linguagem deste livro geraram texto em um notebook, um prompt por vez, para a pessoa que executou a célula. Suponha agora que cem colegas enviem requisições ao mesmo modelo de linguagem quando quiserem. Se a GPU responder uma após a outra a dois segundos cada, o último colega esperará mais de três minutos. O que precisa mudar entre chamar um modelo e servi-lo?

<!--en:4b845d92-->
Servir um modelo faz um único acelerador trabalhar em muitas requisições simultaneamente. Gerar um token lê os pesos e o cache de chaves e valores da memória (veja a :numref:`sec_hardware_buyers`). Todas as requisições compartilham os pesos; por isso, um motor que avança muitas requisições no mesmo passo lê os pesos uma única vez para todas elas, desde que a memória comporte o cache de cada requisição ativa. Começamos pelas métricas de latência que os usuários percebem, examinamos motores locais e de servidor em novembro de 2026 e explicamos as técnicas que tornam esses motores rápidos.

<!--en:8e52e143-->
## Cargas de Trabalho e Métricas de Latência

<!--en:94a4c9ff-->
O usuário de um assistente de chat percebe dois atrasos: a espera até a primeira palavra aparecer e o ritmo das palavras seguintes. O primeiro é o **tempo até o primeiro token** (TTFT), contado a partir da chegada da requisição. Em um servidor ocioso, ele é dominado pelo *prefill*, que processa todos os tokens do prompt em paralelo e é limitado por computação. O segundo é o **tempo por token de saída** (TPOT), dominado pela *decodificação*, que produz um token por sequência e por passo e é limitada pela largura de banda de memória. A vazão, isto é, os tokens por segundo somados entre todos os usuários, compete com ambos.

<!--en:776644ad-->
![O prefill do prompt é paralelo e frequentemente intensivo em computação; a decodificação autorregressiva avança um token por sequência e pressiona a movimentação de memória.](../img/tools-prefill-decode.svg)

<!--en:bb6f6412-->
Quais números importam depende da carga de trabalho, e a carga de trabalho define a ferramenta:

<!--en:112f3221-->
:Cargas de trabalho de serviço de modelos e exemplos de pontos de partida (em novembro de 2026)

<!--en:8d76a1b1-->
| Carga de trabalho | Otimizar para | Começar com |

<!--en:763f96de-->
| Assistente pessoal na sua máquina | simplicidade, privacidade | Ollama / LM Studio (llama.cpp), MLX em Macs |

<!--en:4f415ada-->
| Pontuação offline em lote | vazão por dólar | modo offline do vLLM |

<!--en:10d53be5-->
| API de uma aplicação | operabilidade | vLLM atrás de um pequeno proxy autenticado |

<!--en:72e8b470-->
| Serviço multiusuário / agêntico | goodput sob um SLO | vLLM ou SGLang, depois NVIDIA Dynamo em escala |

<!--en:1776ee70-->
| Vazão máxima em frota NVIDIA fixa | vazão por GPU | TensorRT-LLM |

<!--en:179436d5-->
Um objetivo de nível de serviço (SLO) define uma meta de latência, como um TTFT abaixo de 1 s. O *goodput*, a taxa de requisições concluídas que também cumpriram sua meta, é a métrica de produção. A sobrecarga pode elevar a vazão bruta enquanto o goodput despenca, pois as requisições ficam na fila até perderem suas metas.

<!--en:f9145fc0-->
## Servindo Localmente

<!--en:8aed1fd9-->
Em um laptop ou estação de trabalho com um único usuário, as perguntas são se o modelo cabe na memória e quão rápido ele responde. Muitas ferramentas de inferência local usam o **llama.cpp** e seu formato de arquivo **GGUF**, e repositórios da comunidade costumam publicar conversões GGUF de modelos de pesos abertos. Os usuários frequentemente acessam o llama.cpp por meio de uma interface intermediária:

<!--en:aff32ff0-->
* O **Ollama** apoia-se no llama.cpp e, em Apple Silicon, também no MLX. O comando `ollama run qwen3:8b` baixa, armazena em cache e serve um modelo, expondo uma API compatível com a da OpenAI em `http://localhost:11434/v1`.

<!--en:3137bd3e-->
* O **LM Studio** oferece os mesmos motores por trás de uma interface gráfica, com controle sobre qual fração do modelo é descarregada para a GPU.

<!--en:ea40b5fd-->
* O **MLX** é o framework de arrays da Apple. Seu pacote `mlx-lm` executa e ajusta modelos em Apple Silicon, e a organização `mlx-community` no Hugging Face publica milhares de modelos convertidos.

<!--en:7bed0d9f-->
Quantizações GGUF comuns incluem `Q4_K_M` (cerca de 4.9 bits por peso), `Q5_K_M` (cerca de 5.7) e `Q8_0` (cerca de 8.5). Para os 8.2 bilhões de parâmetros do Qwen3-8B, `Q4_K_M` resulta em $8.2 \times 10^9 \times 4.9 / 8
\approx 5.0$ GB, próximo dos 5.2 GB do download `qwen3:8b` no Ollama. Os 4.9 bits foram medidos no Llama 3.1 8B, e `Q4_K_M` mantém em precisão mais alta uma parcela de tensores que depende do modelo. O cache de um contexto completo de 32 768 tokens em bf16 acrescenta quase outro tanto. Formatos com mais bits costumam preservar melhor a qualidade; meça o efeito na sua própria tarefa. A velocidade de decodificação é no máximo a largura de banda de memória dividida pelos bytes lidos por token, de modo que cada bit extra custa velocidade além de memória. Uma regra prática comum é escolher o maior modelo cujos pesos quantizados caibam na memória com folga para o cache e, em seguida, o formato com mais bits que ainda caiba.

<!--en:ba7a933e-->
## Motores de Servidor

<!--en:2dd63b8c-->
### Motores de Código Aberto e da NVIDIA

<!--en:518ac29a-->
Um servidor compartilhado precisa de um motor que escalone requisições em conjunto. Para um servidor de GPU de código aberto, o **vLLM** oferece agrupamento contínuo em lotes, gerenciamento paginado do cache KV, cache de prefixo, paralelismo de tensores, suporte a modelos quantizados e um servidor compatível com a API da OpenAI em um único comando:

<!--en:4c2eaadf-->
O **SGLang** é seu par mais próximo. Seu mecanismo *RadixAttention* :cite:`Zheng.Yin.Xie.ea.2024` mantém chaves e valores em cache em uma árvore radix compartilhada entre requisições, o que ajuda quando muitas requisições compartilham prefixos longos: chat com prompt de sistema, recuperação sobre os mesmos documentos ou árvores de chamadas de agentes. Ambos os projetos evoluem rapidamente e oferecem suporte a vários backends de aceleradores; avalie os dois nas suas distribuições de comprimento de prompt e concorrência antes de escolher um.

<!--en:469cf17d-->
As ferramentas da NVIDIA trocam portabilidade por otimização específica de hardware. O **TensorRT-LLM** executa modelos sobre PyTorch com kernels ajustados pela NVIDIA, o que pode melhorar a vazão em regime permanente ao custo de uma configuração mais trabalhosa. O **Dynamo** coordena muitas GPUs e nós, usando vLLM, SGLang ou TensorRT-LLM como backends. Ele executa o prefill e a decodificação em conjuntos separados de GPUs e roteia cada requisição conforme a carga de cada trabalhador e a fração do prefixo já mantida no cache daquele trabalhador. Essas ferramentas fazem diferença em escala de datacenter; em poucas GPUs, usar apenas vLLM ou SGLang é mais simples.

<!--en:70576e59-->
### Uma API Comum de Cliente

<!--en:31d9815b-->
Uma aplicação não deveria precisar ser reescrita ao migrar de um laptop para um servidor. Muitas dessas ferramentas implementam a API de conclusões de chat da OpenAI, de modo que o mesmo código cliente aponta para um Ollama local, para seu servidor vLLM ou para um provedor comercial bastando alterar o URL base e o nome do modelo:

<!--en:9bc909dd-->
Servidores que aceitam as mesmas requisições ainda podem respondê-las de maneiras diferentes: tokenização, padrões de amostragem, suporte a saídas estruturadas, comportamento em transmissão contínua e contabilização de tokens variam de um para outro. Mantenha um pequeno teste de conformidade e reexecute-o antes de trocar de motor.

<!--en:d7830a37-->
## Técnicas de Motores de Inferência

<!--en:fd3ff5d4-->
Quatro técnicas combináveis explicam grande parte da velocidade desses motores.

<!--en:a5e13069-->
**Agrupamento contínuo em lotes.** Um lote estático espera pelo seu membro mais lento. O agrupamento contínuo em lotes (continuous batching) admite novas requisições e retira as concluídas entre passos de decodificação, mantendo o lote quase sempre cheio:

<!--en:62053be5-->
![Duas vagas de lote atendendo requisições de 5, 2, 7 e 3 tokens de saída, como no escalonador simplificado abaixo. O agrupamento estático preenche cada lote até seu membro mais longo; o agrupamento contínuo reocupa uma vaga concluída já no passo seguinte e termina em 9 passos em vez de 12.](../img/tools-continuous-batching.svg)

<!--en:08e1a195-->
O escalonador simplificado abaixo captura a ideia em poucas linhas. O Exercício :exref:`ex_model-serving-arrivals` estende-o com instantes de chegada e um orçamento de memória:

<!--en:142f2586-->
**Cache KV paginado.** O cache de chaves e valores de cada sequência ativa cresce com seu comprimento. O PagedAttention do vLLM :cite:`Kwon.Li.Zhuang.ea.2023` aloca esse cache em blocos de tamanho fixo, como memória virtual, eliminando quase por completo a fragmentação que antes limitava o tamanho dos lotes. Disso decorre o planejamento de capacidade: a memória da GPU precisa comportar os pesos *mais* o cache de cada sequência concorrente. Um modelo que cabe para uma única requisição pode, portanto, exceder a memória sob alta concorrência.

<!--en:ce8ea209-->
**Cache de prefixo.** Quando duas requisições compartilham um prefixo tokenizado (o mesmo prompt de sistema, o mesmo documento), suas chaves e valores em cache podem ser calculados uma única vez e reutilizados:

<!--en:fd767b0c-->
![Um cache de prefixo reutiliza o estado KV apenas quando os prefixos tokenizados coincidem e, em seguida, calcula o sufixo exclusivo de cada requisição.](../img/tools-prefix-cache.svg)

<!--en:a9671e2b-->
Algumas APIs comerciais cobram menos por tokens de entrada atendidos pelo cache, sob regras que variam conforme o provedor. Posicionar o conteúdo compartilhado e estável antes da parte variável de um prompt economiza tanto dinheiro quanto tempo de prefill.

<!--en:761e9843-->
**Decodificação especulativa e quantização.** Um pequeno modelo rascunho propõe vários tokens, e o modelo-alvo verifica todos eles em uma única passagem paralela. Isso acelera a decodificação quando a maioria das propostas é aceita e preserva a distribuição-alvo. A quantização reduz os bytes lidos durante a decodificação: menos bytes por peso rendem mais tokens por segundo, até que a qualidade se degrade nas menores larguras em bits. Tensor Cores recentes da NVIDIA oferecem suporte a FP8 (a partir das gerações Hopper e Ada) e NVFP4 (a partir da Blackwell), e o vLLM e o SGLang também carregam pesos AWQ de 4 bits. Os formatos GGUF cumprem o mesmo papel localmente.

<!--en:b10e1541-->
## Operações

<!--en:f5398fb9-->
Um motor escutando em uma porta ainda carece dos controles de que um serviço compartilhado precisa. Coloque autenticação, TLS e limites de taxa em um proxy à frente do motor e não exponha a própria porta do motor. O controle de admissão deve rejeitar ou enfileirar requisições *antes* que a memória acabe, e não após um erro de falta de memória. Propague cancelamentos do cliente para que gerações abandonadas deixem de consumir computação. Meça o TTFT, o TPOT e a latência ponta a ponta em p50 e p95 sob padrões realistas de chegada, e não como médias sob um laço fechado de clientes. Evite registrar prompts brutos por padrão. Fixe em conjunto as versões do modelo, do tokenizador, da quantização e do motor: um servidor mais rápido que responde de maneira diferente é outro sistema; por isso, condicione implantações tanto à qualidade na tarefa quanto à latência.

<!--en:e0a2b9d7-->
Agora você já consegue estimar se um modelo e os caches de seus usuários cabem em uma placa e qual motor testar primeiro. Como um servidor deve admitir e ordenar requisições sob carga continua sendo um problema em aberto; os simuladores dos exercícios exploram essa questão.

<!--en:30ac03ff-->
## Resumo

<!--en:bcb43b23-->
A latência ao servir modelos divide-se entre o prefill limitado por computação, que define o tempo até o primeiro token (TTFT), e a decodificação limitada por largura de banda, que define o tempo por token de saída (TPOT); escolha motores adequados à carga de trabalho, desde Ollama, LM Studio ou MLX localmente até vLLM ou SGLang para serviços compartilhados e TensorRT-LLM com Dynamo em grandes frotas NVIDIA. A quantização em formatos GGUF localmente e em AWQ, FP8 ou NVFP4 em servidores converte bytes economizados nos pesos diretamente em geração mais rápida de tokens, até que a qualidade se degrade nas menores larguras em bits. Motores modernos combinam agrupamento contínuo em lotes, caches KV paginados, cache de prefixo e decodificação especulativa, enquanto a ordenação do prompt pelo cliente determina quanto estado de prefixo pode ser reutilizado. Embora a API de conclusões de chat compatível com a da OpenAI mantenha o código cliente portável entre servidores locais e em nuvem, diferenças sutis de comportamento ainda justificam um pequeno teste de conformidade antes de trocar de motor. Por fim, a capacidade de memória deve comportar os pesos do modelo junto com o cache KV de cada usuário concorrente, e implantações em produção exigem controle de admissão, propagação de cancelamentos do cliente, monitoramento de latência de cauda e versões fixadas em conjunto para modelo e motor.

<!--en:2294243a-->
## Exercícios

<!--en:6088e58b-->
1. **Limites do tamanho de lote.** O comando `vllm serve Qwen/Qwen3-8B` serve um modelo com $L = 36$ camadas e $H_\textrm{kv} = 8$ cabeças de chave e valor de dimensão $d_h = 128$, cujos pesos em bf16 ocupam $B_w = 16.4$ GB. Seu cache também é armazenado em bf16. Sirva-o em uma H100 SXM, cuja largura de banda de memória é $\beta = 3.35$ TB/s e cuja taxa densa em bf16 é de 989 TFLOP/s (veja a :numref:`tab_gpu_specs`). Um passo de decodificação lê os pesos uma única vez para todo o lote e lê o cache de cada sequência ativa. Para $b$ sequências que mantêm $n$ tokens em cache cada uma, o passo — e portanto o tempo por token de saída de cada sequência — leva cerca de

   $$t(b) = \frac{B_w + b\, n\, B_\textrm{kv}}{\beta},$$

   em que $B_\textrm{kv}$ é o tamanho do cache por token.
    1. Cada camada armazena um vetor de chave e um de valor por cabeça de chave e valor e por token, logo $B_\textrm{kv} = 2 \cdot L \cdot H_\textrm{kv} \cdot
       d_h \cdot (\textrm{bytes per element})$ (veja a :numref:`sec_kv-cache`). Calcule $B_\textrm{kv}$. Avalie o TPOT e a vazão $b / t(b)$ em $n = 2048$ para $b \in \{1, 8, 64, 256\}$. De qual valor a vazão se aproxima conforme $b$ cresce, e qual termo de $t(b)$ o determina? Conte 2 FLOPs por parâmetro e por token para os 8.2 bilhões de parâmetros e verifique com a taxa em bf16 que o passo em $b = 256$ ainda é limitado pelo tráfego de memória.
    1. Um serviço interativo promete um TPOT de no máximo 20 ms. Qual é o maior lote que ele pode executar? Que lote escolheria, em contrapartida, uma tarefa de pontuação offline da :numref:`tab_serving_workloads`, e por quê?
    1. Suponha que o motor use 72 GB da placa para pesos e cache, e que as sequências mantenham em média 2048 tokens. Antes dos caches paginados, servidores reservavam uma região contígua por requisição para seu comprimento máximo. Quantas sequências cabem quando cada uma reserva o `--max-model-len` de 32 768 tokens? Que fração do cache reservado efetivamente guarda estados de tokens? :citet:`Kwon.Li.Zhuang.ea.2023` mediram de 20.4% a 38.2% em sistemas desse tipo. Por que sua fração é menor? Quantas sequências cabem quando o cache é alocado em blocos de 16 tokens? Limite superiormente a memória desperdiçada por blocos parcialmente preenchidos.
    1. Qual limite determina o lote do serviço interativo sob cada um dos dois esquemas de alocação: a memória ou a meta de TPOT?
   :exlabel:`ex_model-serving-batch-limits`

<!--en:20d06a0f-->
1. [code] **Teste de conformidade.** A :numref:`subsec_model-serving-contract` recomenda um pequeno teste de conformidade antes de trocar de motor.
    1. Escreva uma função `conformance(base_url, model)` com o cliente `openai` da :numref:`subsec_model-serving-contract` que execute quatro verificações e informe quais delas passam. Toda verificação também exige um `content` não vazio. Primeiro, duas requisições idênticas em temperatura 0 retornam o mesmo texto. Segundo, uma requisição com `max_tokens=8` termina com `finish_reason` igual a `"length"` e informa no máximo 8 tokens gerados em `usage`. Terceiro, uma requisição que pede ao modelo para contar de 1 a 20 com `stop=["7"]` retorna texto sem o algarismo 7. Quarto, uma requisição transmitida em fluxo contínuo em temperatura 0 com `stream_options={"include_usage": True}` produz partes cujo conteúdo concatenado e `usage` final coincidem com os da mesma requisição sem streaming. Execute o teste contra o Ollama com um modelo pequeno como `qwen3:0.6b`, que roda em CPU, e contra um segundo servidor compatível com a API da OpenAI de sua escolha. Quais verificações falham, e por quê?
    1. Em um servidor vLLM, a primeira verificação passa enquanto o servidor está ocioso e falha ocasionalmente enquanto outros clientes lhe enviam requisições. Nenhuma amostragem ocorre em temperatura 0. Explique a falha.
    1. Ambos os servidores carregam o mesmo modelo com o mesmo tokenizador e recebem as mesmas mensagens, mas informam valores de `usage.prompt_tokens` que diferem por alguns tokens. Aponte duas causas possíveis. Por que uma diferença assim importa para um cliente além da cobrança?

<!--en:269bd065-->
1. [code] **Cache de prefixo para um agente.** Um agente de programação chama um modelo 30 vezes. O primeiro prompt contém um prompt de sistema e o contexto do repositório com 20 000 tokens. Cada prompt seguinte repete o prompt anterior e anexa 1000 tokens: a resposta anterior do modelo e o resultado de uma ferramenta.
    1. Quantos tokens de prompt o motor precisa processar no prefill ao longo das 30 chamadas sem cache de prefixo, e quantos com um cache que retenha todos os prompts anteriores? Um provedor cobra um décimo do preço de entrada pelos tokens atendidos em cache. Que fração da fatura de entrada sem cache permanece?
    1. O vLLM armazena no cache apenas blocos completos e indexa cada bloco por um hash da chave do bloco precedente e dos ids de tokens do próprio bloco. Implemente esse esquema com blocos de 16 tokens em uma função `prefill_tokens(cache, tokens)` que retorne o número de tokens a calcular e adicione os novos blocos completos ao conjunto `cache`. Simule o agente com ids de tokens aleatórios e compare o resultado com sua contagem do primeiro item. Por que a chave de um bloco inclui a chave do bloco precedente?
    1. O framework do agente grava o horário corrente, até o segundo, na primeira linha do prompt de sistema. Reexecute a simulação. Onde o carimbo de tempo deveria ficar em vez disso?
    1. Uma aplicação de recuperação coloca três de 50 documentos após um prompt de sistema compartilhado, em ordem de relevância. Duas requisições recuperam os mesmos três documentos em ordens diferentes. Quais blocos a segunda requisição reutiliza? Proponha uma ordenação que aumente o reuso e indique do que ela abre mão.

<!--en:59bb69c7-->
1. [code] **Chegadas e orçamento de memória.** ● Estenda a célula que constrói `timeline` em um simulador no qual o tempo avança em passos de decodificação. A requisição $i$ chega no passo $a_i$, tem um prompt de $P_i$ tokens e gera $T_i$ tokens, um por passo a partir do passo de sua admissão. O servidor executa no máximo 64 sequências e mantém no máximo 32 768 tokens em cache, e cada sequência guarda seu prompt mais os tokens gerados até o momento. Sorteie as chegadas de um processo de Poisson com $\lambda$ requisições por passo, sorteie $P_i$ uniformemente de 100 a 1000 e tome $T_i$ como um mais uma variável exponencial com média 200, arredondada para baixo e limitada a `max_tokens = 1024`. Meça o tempo até o primeiro token em passos, desde a chegada até o primeiro token gerado.
    1. Admita requisições por ordem de chegada quando o cache comportar o prompt mais `max_tokens`, o máximo de que uma requisição pode precisar. Rejeite uma requisição que chega quando já houver 50 requisições esperando. Para $\lambda \in \{0.05, 0.1, 0.15, 0.2\}$, informe os tokens gerados por passo, o p50 e o p95 do TTFT e a fração rejeitada.
    1. Admita agora uma requisição sempre que o cache comportar seu prompt mais um token. Quando as sequências ativas ultrapassarem o cache, interrompa por preempção a admitida mais recentemente, libere o cache dela e devolva-a ao início da fila, de modo que ela recalcule seu cache ao ser readmitida. Repita as medições. O simulador não cobra tempo pelo prefill. Que recurso o recálculo consome em um servidor real, e qual recurso seria consumido se o cache fosse transferido para a memória da CPU? Como cobrar pelo prefill mudaria sua comparação com o primeiro item?
    1. Ordene a fila pelo número de tokens restantes, do menor para o maior, e execute ambas as regras de admissão em $\lambda = 0.2$. Compare essa ordem com a ordem de chegada no p95 do TTFT de todas as requisições e no das 5% de requisições com as saídas mais longas.
    1. Um servidor conhece `max_tokens`, mas não $T_i$. Pelo que ele poderia ordenar a fila em seu lugar, e quanto do ganho do terceiro item você esperaria preservar?
   :exlabel:`ex_model-serving-arrivals`

<!--en:da8f655b-->
1. **Amostragem especulativa.** ● Na decodificação especulativa de :citet:`Leviathan.Kalman.Matias.2023`, um modelo rascunho com distribuição do próximo token $q$ propõe um token $x \sim q$, e o modelo-alvo, com distribuição do próximo token $p$, aceita-o com probabilidade $\min(1, p(x) / q(x))$. Após uma rejeição, o token é sorteado da distribuição residual

   $$p'(x) = \frac{\max(0, p(x) - q(x))}{\sum_{x'} \max(0, p(x') - q(x'))}.$$

    1. Mostre que o token emitido segue a distribuição $p$ e que a probabilidade de aceitação é $\beta = \sum_x \min(p(x), q(x))$.
    1. A cada rodada, o rascunho propõe $\gamma$ tokens um após o outro, e uma única passagem do modelo-alvo pontua todos eles. O modelo-alvo emite os tokens aceitos até a primeira rejeição e, em seguida, um token próprio, sorteado de $p'$ após uma rejeição ou de $p$ quando todos os $\gamma$ tokens forem aceitos. Seja $\alpha$ a média da probabilidade de aceitação $\beta$ do primeiro item ao longo das posições de uma sequência, e suponha que cada token de rascunho seja aceito independentemente com probabilidade $\alpha$. Mostre que uma rodada emite $(1 - \alpha^{\gamma + 1}) / (1 - \alpha)$ tokens em esperança. Um passo do rascunho leva uma fração $c$ do tempo de um passo do modelo-alvo, e a passagem de pontuação leva um passo do modelo-alvo. Deduza a aceleração esperada sobre a decodificação simples e encontre o melhor $\gamma$ para $c = 0.05$ e $\alpha \in \{0.6, 0.8, 0.9\}$.
    1. A passagem de pontuação leva apenas um passo do modelo-alvo enquanto é limitada pelo tráfego de memória. Um servidor decodifica $b$ sequências juntas, e cada sequência pontua $\gamma + 1$ posições por rodada. Ignore o cache, armazene os pesos em bf16 e conte 2 FLOPs por parâmetro e por token. Acima de qual $b$ a passagem torna-se limitada por computação na H100 do Exercício :exref:`ex_model-serving-batch-limits` para $\gamma = 4$? O que isso implica para a decodificação especulativa em um servidor ocupado em comparação com um único usuário?

<!--en:5335d342-->
1. [extended] **Goodput sob carga.** ●● Transforme seu simulador do Exercício :exref:`ex_model-serving-arrivals` em um cujo relógio avance em segundos em vez de passos de decodificação, para o Qwen3-8B na H100 do Exercício :exref:`ex_model-serving-batch-limits`, com 72 GB para os pesos e um cache paginado. Um passo processa $p$ tokens de prompt e um token para cada uma das $b$ sequências em decodificação, que juntas mantêm $K$ tokens em cache. Com $N$ parâmetros, a taxa densa $F$ em bf16 e a notação do Exercício :exref:`ex_model-serving-batch-limits`, o passo leva

   $$t_\textrm{step} = \max\left(\frac{2N(p + b)}{F}, \frac{B_w + K B_\textrm{kv}}{\beta}\right),$$

   que ignora os FLOPs das pontuações de atenção. As requisições chegam segundo um processo de Poisson a $\lambda$ requisições por segundo, com prompts uniformes entre 500 e 4000 tokens e comprimentos de saída dados por um mais uma variável exponencial com média 250, arredondada para baixo e limitada a 2048. Uma requisição conta para o goodput quando seu TTFT é de no máximo 1 s e seu TPOT, o tempo médio entre seus tokens de saída, é de no máximo 50 ms.
    1. Faça o prefill completo de cada prompt admitido em um único passo. Estime a taxa de saturação a partir de $t_\textrm{step}$ antes de simular. Em seguida, varra $\lambda$ desde carga leve até bem além da saturação e trace a vazão e o goodput em requisições por segundo. Em qual taxa o goodput atinge o pico, e como ela se compara à sua estimativa?
    1. O prefill completo de um prompt longo atrasa o próximo token de todas as sequências em decodificação. Implemente o prefill em partes :cite:`Agrawal.Kedia.Panwar.ea.2024`, que limita os tokens de um passo — incluídos os de decodificação — a um orçamento e distribui um prompt ao longo de vários passos. Repita a varredura para orçamentos de 512, 2048 e 8192 tokens. Qual orçamento maximiza o goodput? Como a resposta depende dos dois SLOs?
    1. Adicione um controle de admissão que rejeite uma requisição assim que sua meta de TTFT já não puder ser cumprida. Como isso altera o goodput além da saturação? Explique por que o goodput despenca sem esse controle enquanto a vazão permanece alta.
    1. Suponha que cada cliente abandone sua requisição após 10 s e a reenvie uma única vez. Compare o goodput quando o servidor continua gerando requisições abandonadas e quando ele as cancela.
    1. Informe a maior taxa de requisições na qual pelo menos 90% de todas as requisições que chegam cumprem ambos os SLOs, contando requisições rejeitadas como falhas, e a configuração que a alcança.

<!--en:75a07f82-->
[Discussões](https://d2l.discourse.group/t/36847)

<!--en:fbd44802-->
Servindo Modelos: Prefill vs. Decodificação, Agrupamento Contínuo, PagedAttention e SLOs<br>**TTFT e TPOT · goodput · GGUF e AWQ/FP8 · vLLM e SGLang · agrupamento contínuo · PagedAttention · cache de prefixo · decodificação especulativa**

<!--en:925423d1-->
::: {.slide title="De Notebooks de Usuário Único ao Serviço Multiusuário"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:bbb39ad7-->
- **Por que o atendimento serial colapsa:** executar 100 requisições de dois segundos uma após a outra faz o 100º usuário esperar **mais de 3 minutos** enquanto transmite os pesos 100 vezes separadas ($98\%$ da ALU ociosa).

<!--en:f16e4aae-->
- **Por que o agrupamento dinâmico transforma a decodificação:** avançar $b$ usuários concorrentes juntos lê os pesos de $16.4\text{ GB}$ do modelo **uma vez por passo** para todos os $b$ usuários, multiplicando a vazão em $30\text{--}50\times$.

<!--en:ce006152-->
::: {.slide title="Duas Fases da Geração: Prefill vs. Decodificação"}

<!--en:0a9c33e3-->
[Anatomia da Carga de Trabalho]{.kicker}

<!--en:5f8df57e-->
Cada requisição generativa executa dois regimes computacionais fisicamente distintos que correspondem diretamente às duas métricas de latência sentidas pelos usuários:

<!--en:0bd5a4e7-->
- **1. Prefill do prompt $\to$ tempo até o primeiro token (TTFT):**
  - Processa todos os $p$ tokens do prompt em paralelo para preencher o cache KV inicial.
  - Alta intensidade aritmética (**limitado por computação**); define a espera antes que a primeira palavra apareça.

<!--en:79e9d361-->
- **2. Decodificação autorregressiva $\to$ tempo por token de saída (TPOT):**
  - Gera um novo token por sequência ativa a cada passo.
  - Baixa intensidade aritmética (**limitada pela largura de banda de memória**); define o ritmo de leitura em fluxo ($\text{tok/s} = 1/\text{TPOT}$).

<!--en:4e0e602c-->
::: {.slide title="SLOs de Latência, Vazão Bruta e Goodput"}

<!--en:bb40f9ca-->
[Métricas de Produção]{.kicker}

<!--en:cc5cde65-->
- **Objetivos de nível de serviço (SLOs):** limitam tanto o tempo até o primeiro token (por exemplo, $\text{TTFT} \le 1.0\text{ s}$) quanto o tempo por token de saída ($\text{TPOT} \le 50\text{ ms}$, ou $\ge 20\text{ tok/s}$ por usuário).

<!--en:b3ee6d35-->
- **Goodput vs. vazão bruta:** sob sobrecarga, o tamanho da fila explode de modo que o **goodput (req/s dentro do SLO) despenca rumo a zero** mesmo enquanto a taxa bruta de tokens/s permanece cravada perto de $100\%$ do pico.

<!--en:f211de96-->
::: {.slide title="Adequando a Pilha de Serviço à Carga de Trabalho (Nov 2026)"}

<!--en:ec4fd786-->
[Panorama de Motores]{.kicker}

<!--en:8221a62b-->
- **Local e lote offline:** use **Ollama / LM Studio** (`llama.cpp` GGUF) ou **MLX** para privacidade local de usuário único, e o **modo offline do vLLM** para maximizar tokens/dólar ao pontuar conjuntos de dados.

<!--en:ef593be1-->
- **APIs online e frotas de datacenter:** use **vLLM** ou **SGLang** (árvore de prefixos RadixAttention) para serviços multiusuário de baixa latência, e **NVIDIA Dynamo + TensorRT-LLM** para frotas desagregadas em múltiplos nós.

<!--en:32def55e-->
::: {.slide title="Motores de Serviço Local e Quantização GGUF"}

<!--en:faa801e1-->
[Inferência para Usuário Único]{.kicker}

<!--en:472fe4f7-->
- **Tamanhos GGUF do Qwen3-8B ($8.2\text{B}$):** `Q4_K_M` ($\sim 4.9\text{ bits/w}$) ocupa $\sim 5.2\text{ GB}$, `Q5_K_M` ocupa $\sim 5.8\text{ GB}$ e `Q8_0` ocupa $\sim 8.7\text{ GB}$.

<!--en:73b8563b-->
- **Capacidade + velocidade + cache KV:** pesos de 4 bits quase dobram a velocidade de decodificação em lote 1 em relação a 8 bits e deixam espaço em uma placa de 16 GB para um cache KV BF16 de 32K ($\sim 4.8\text{ GB}$).

<!--en:1ee27c3c-->
::: {.slide title="Aritmética da Decodificação em Lote e o Teto de TPOT"}

<!--en:240528a6-->
[Roofline Multiusuário]{.kicker}

<!--en:9ba668f9-->
- **Qwen3-8B (BF16) na H100 ($\beta = 3.35\text{ TB/s}$, $n = 2{,}048$):** escalar $b$ de $1 \to 64$ eleva o TPOT em apenas $2.1\times$ ($5.0 \to 10.7\text{ ms}$) enquanto multiplica a vazão em **$30\times$** ($201 \to 6{,}000\text{ tok/s}$).

<!--en:fb596ed5-->
- **SLO e teto do KV:** um SLO de TPOT de $20\text{ ms}$ limita o lote a $b_{\max} = 167$ ($8{,}350\text{ tok/s}$), aproximando-se do teto do cache KV $\beta/(n B_{\text{kv}}) \approx 11{,}090\text{ tok/s}$.

<!--en:3e94836c-->
::: {.slide title="Motores de Servidor: vLLM, SGLang, TensorRT-LLM, Dynamo"}

<!--en:1951c28f-->
[Arquiteturas Multiusuário]{.kicker}

<!--en:b3d9f40a-->
- **vLLM e SGLang:** o vLLM padroniza PagedAttention, agrupamento contínuo em lotes e serviço compatível com OpenAI (`vllm serve`); o **RadixAttention** do SGLang armazena caches KV em uma árvore radix para agentes de múltiplos turnos.

<!--en:b040a898-->
- **TensorRT-LLM e NVIDIA Dynamo:** o TensorRT-LLM compila kernels FP8/NVFP4 ajustados ao hardware, enquanto o Dynamo desagrega **prefill e decodificação em conjuntos separados de GPUs** com roteamento ciente de prefixos.

<!--en:56561445-->
::: {.slide title="O Contrato da API OpenAI e Testes de Conformidade"}

<!--en:64d679f3-->
[Código Cliente Portável]{.kicker}

<!--en:8c938eaf-->
Como motores locais e de servidor implementam o esquema Chat Completions da OpenAI, aplicações clientes migram de um Ollama no laptop para um cluster vLLM na nuvem alterando apenas `base_url` e `model`:

<!--en:2297e73e-->
- **Por que esquemas idênticos de API ainda divergem no comportamento:**
  - Diferenças de espaços em branco em templates Jinja de chat e tokens BOS alteram `usage.prompt_tokens` e consomem orçamentos de contexto de formas distintas.
  - Blocos de uso em streaming (`stream_options`), truncamento por sequências `stop` e motores gramaticais de saída estruturada variam conforme o servidor.
  - **Não determinismo pelo tamanho do lote:** mesmo em `temperature=0`, um servidor vLLM ocupado agrupa requisições em formas de lote variáveis, alterando a ordem de redução em ponto flutuante o bastante para inverter empates próximos no argmax.

<!--en:651358c8-->
::: {.slide title="Agrupamento Contínuo em Lotes: Eliminando o Desperdício de Preenchimento Estático"}

<!--en:315be2e8-->
[Técnica de Motor 1]{.kicker}

<!--en:beca1164-->
O agrupamento estático prende $b$ requisições juntas até que a geração mais longa termine, desperdiçando vagas da GPU sempre que respostas mais curtas acabam antes:

<!--en:e2374378-->
- **Escalonamento no nível de iteração (agrupamento contínuo):**
  - Ao final de *cada passo individual de decodificação*, o motor verifica quais sequências emitiram `<eos>` ou atingiram `max_tokens`.
  - Sequências concluídas saem imediatamente, liberando seus blocos do cache KV, e requisições aguardando na fila entram no lote já no passo seguinte.

<!--en:f04035e4-->
- **Resultado em requisições de `[5, 2, 7, 3]` tokens de saída em 2 vagas:** o agrupamento contínuo conclui as quatro requisições em **9 passos de decodificação em vez de 12** ($25\%$ menos passos; a utilização das vagas sobe de $71\%$ para $94\%$).

<!--en:9c345563-->
::: {.slide title="Simulando um Escalonador de Agrupamento Contínuo em Lotes em Código"}

<!--en:86fa69b7-->
[Escalonador Executável]{.kicker}

<!--en:956d53cb-->
Dez linhas de Python capturam a máquina de estados central de um laço de agrupamento contínuo em lotes por iteração:

<!--en:24d8be3d-->
- **Reocupação de vagas passo a passo:**
  - O passo 1 inicia `(5, 2)`. Após 2 passos, a requisição de 2 tokens termina (`(3,)` restantes) e a requisição de 7 tokens assume imediatamente a vaga 2 (`(3, 7)`).
  - Quando a primeira requisição termina no passo 5, a requisição final de 3 tokens junta-se à de 7 tokens, à qual restam 4 tokens (`(4, 3)`), deixando apenas 1 passo final de ocupação simples no fim.

<!--en:0a78e147-->
::: {.slide title="PagedAttention e Planejamento de Capacidade do Cache KV"}

<!--en:993f397d-->
[Técnica de Motor 2]{.kicker}

<!--en:e64996d6-->
- **Desperdício da reserva contígua (`max_len=32,768`):** reserva $4.83\text{ GB/seq}$ dos $55.6\text{ GB}$ livres de VRAM da H100, acomodando apenas **$b = 11$ sequências** e deixando $93.7\%$ da memória KV reservada vazia em $n = 2{,}048$.

<!--en:065fdfad-->
- **PagedAttention (blocos virtuais de 16 tokens):** aloca blocos de $2.36\text{ MB}$ sob demanda ($< 0.7\%$ de desperdício interno), expandindo a capacidade concorrente em **$16.7\times$ para $b = 184$ sequências**, de modo que o SLO de TPOT de $20\text{ ms}$ ($b = 167$) passa a ser o limite ativo primeiro.

<!--en:ae76088e-->
::: {.slide title="Cache de Prefixo e Engenharia de Prompts para Acertos de Cache"}

<!--en:8cc6044e-->
[Técnica de Motor 3]{.kicker}

<!--en:724274b8-->
Quando requisições compartilham uma sequência inicial idêntica de tokens (instruções de sistema, exemplos few-shot ou contexto de repositório), o **cache de prefixo** reutiliza os blocos KV pré-computados sem reexecutar o prefill:

<!--en:d13f2600-->
- **Hash encadeado de blocos:** cada bloco de 16 tokens recebe a chave $\text{hash}(\text{parent\_block\_key}, \text{token\_ids})$, pois a autoatenção causal faz a representação de cada token depender de todos os tokens anteriores.

<!--en:adcaf5c9-->
- **Agente de programação de 30 turnos ($20\text{K}$ de contexto base + $1\text{K}$ anexado/turno):**
  - O prefill sem cache calcula $\sum_{k=0}^{29} (20 + k)\text{K} = \mathbf{1{,}035{,}000\text{ tokens}}$.
  - O cache de prefixo calcula apenas $20\text{K} + 29 \times 1\text{K} = \mathbf{49{,}000\text{ tokens}}$ (**$21\times$ menos trabalho de prefill**).

<!--en:ec27b42a-->
- **Regra de projeto de prompts:** nunca coloque um carimbo de tempo por segundo na linha 1 de um prompt de sistema — isso invalida a cadeia de hashes desde o bloco 0. Coloque metadados voláteis no *final* do prompt.

<!--en:a89d9df7-->
::: {.slide title="Decodificação Especulativa e Quantização em Servidor"}

<!--en:8f14c006-->
[Técnica de Motor 4]{.kicker}

<!--en:99ef6cb8-->
- **Rascunho e verificação paralela:** um pequeno modelo rascunho $q$ (custo $c \ll 1$) propõe $\gamma$ tokens; uma passagem do modelo-alvo $p$ verifica todos os $\gamma+1$ tokens em paralelo, preservando a distribuição-alvo exata (aceleração de $2.80\times$ em $\alpha=0.8, \gamma=4, c=0.05$).

<!--en:82cb739c-->
- **Ressalva em servidores ocupados:** a verificação paralela só sai de graça enquanto limitada por memória; na H100 ($I^* \approx 295$), qualquer lote $b > 295/(\gamma+1) = 59$ torna-se limitado por computação.

<!--en:cd977368-->
::: {.slide title="Prefill em Partes, Controle de Admissão e Operações"}

<!--en:804dd38b-->
[Confiabilidade em Produção]{.kicker}

<!--en:b1542776-->
- **Prefill em partes:** divide prompts longos de 16K em orçamentos fixos por passo (por exemplo, $2{,}048$ tokens/passo) e inclui junto os tokens ativos de decodificação para que rajadas de prefill nunca provoquem picos no TPOT.

<!--en:b4716b67-->
- **Admissão, cancelamento e fixação conjunta:** rejeite chegadas cedo quando o tamanho da fila exceder o SLO de TTFT, aborte fluxos HTTP desconectados, coloque um proxy de TLS/autenticação/limite de taxa à frente e fixe juntos `(model_sha, tokenizer, quant, engine)`.

<!--en:d16e92a8-->
::: {.slide title="Teste de Conceitos: Cache KV, Agrupamento em Lotes e Reuso de Prefixo"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:a2fc0fd0-->
Teste sua aritmética de sistemas de serviço nestes três cenários:

<!--en:9a741ecd-->
1. Em um serviço de geração aumentada por recuperação (RAG), um prompt de sistema compartilhado de 2000 tokens é seguido por 3 documentos recuperados de um corpus de 50 documentos. A Requisição 1 recupera `[Doc A, Doc B, Doc C]` e a Requisição 2 recupera `[Doc B, Doc A, Doc C]`. Com cache de prefixo por hash de blocos, quais blocos KV a Requisição 2 reutiliza e como aumentar os acertos no cache?

<!--en:040a11d1-->
2. Em nossa H100 servindo o Qwen3-8B ($n = 2{,}048$ de contexto médio, orçamento de memória de $72\text{ GB}$), o serviço impõe um SLO de $\text{TPOT} \le 20\text{ ms}$ ($b_{\max,\text{SLO}} = 167$). Sob alocação contígua `max_model_len=32768` ($b_{\max,\text{mem}} = 11$) vs. PagedAttention ($b_{\max,\text{mem}} = 184$), qual restrição limita o tamanho do lote em cada caso?

<!--en:557b98b6-->
**Respostas:**

<!--en:e857af46-->
1. A Requisição 2 reutiliza **apenas o prompt de sistema de 2000 tokens**. Como `Doc B` ocupa a posição 2001 em vez de `Doc A`, todos os hashes de blocos do token 2001 em diante mudam. Ordenar os documentos recuperados em uma **ordem canônica de IDs** (`[Doc A, Doc B, Doc C]`) permite reutilizar todo o prefixo sempre que subconjuntos compartilharem documentos iniciais, em troca do viés posicional da ordenação por relevância.

<!--en:609faaad-->
2. Sob **reserva contígua**, a **capacidade de memória limita primeiro** ($11 \ll 167$, deixando a GPU subutilizada). Sob **PagedAttention**, a memória comporta $184$ sequências, de modo que o **SLO de latência de TPOT de $20\text{ ms}$ limita primeiro** em $b = 167$.

<!--en:a2cd1cc1-->
::: {.slide title="Teste de Conceitos: Cache KV, Agrupamento em Lotes e Reuso de Prefixo (cont.)"}

<!--en:929b7671-2-->
[Verifique Seu Entendimento]{.kicker}

<!--en:4b0228ef-->
3. Na decodificação especulativa com custo de rascunho $c = 0.05$, taxa de aceitação $\alpha = 0.8$ e $\gamma = 4$ tokens de rascunho, qual é a aceleração esperada sobre a decodificação padrão em lote 1?

<!--en:23db34b8-->
**Resposta:**

<!--en:19f1302a-->
3. Tokens esperados por rodada $= (1 - 0.8^5) / (1 - 0.8)$ $= 0.67232 / 0.2 = \mathbf{3.362\text{ tokens}}$ em tempo $1 + 4(0.05) = \mathbf{1.20\text{ target steps}}$, resultando em uma **aceleração de $\mathbf{2.80\times}$**.

<!--en:40b7a0d2-->
::: {.slide title="Resumo: Sistemas de Serviço de Modelos"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:9096ab99-->
| Componente de serviço | Princípio físico / algorítmico | Regra de engenharia em produção |

<!--en:986a80e3-->
| **Prefill vs. decodificação** | O prefill é paralelo e limitado por computação (define o TTFT); a decodificação é serial e limitada por largura de banda (define o TPOT) | Otimize o prefill com Tensor Cores e cache de prefixo; otimize a decodificação com lotes e quantização |

<!--en:6c5590a7-->
| **Escala da decodificação em lote** | $t(b) = (B_w + b \, n \, B_{\text{kv}}) / \beta$ | Agrupar em lotes amortiza leituras de pesos $B_w$ até que a largura de banda do cache KV $b \, n \, B_{\text{kv}}$ ou o SLO de TPOT limite $b$ |

<!--en:09713019-->
| **Agrupamento contínuo** | Retira sequências concluídas e reocupa vagas a cada passo de decodificação | Elimina bolhas de preenchimento estático e eleva a ocupação de vagas da GPU |

<!--en:e99d33b4-->
| **PagedAttention** | Aloca o cache KV sob demanda em blocos virtuais de 16 tokens | Elimina $\sim 90\%+$ do desperdício da reserva contígua, ampliando a capacidade de lotes concorrentes em $> 10\times$ |

<!--en:0f1b10f1-->
| **Cache de prefixo** | Reutiliza blocos KV quando hashes encadeados de blocos coincidem | Posicione prompts de sistema estáticos e contexto canônico *antes* de carimbos de tempo dinâmicos ou consultas do usuário |

<!--en:f5d4a93f-->
| **Goodput e admissão** | Sobrecarga infla filas de modo que o goodput colapsa enquanto a vazão bruta segue alta | Use prefill em partes, controle precoce de admissão baseado em TTFT e propagação de cancelamentos do cliente |
