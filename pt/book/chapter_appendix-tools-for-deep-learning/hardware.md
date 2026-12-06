<!--en:b8374a83-->
# Hardware

<!--en:6865db47-->
A maioria dos leitores executa os notebooks deste livro em qualquer GPU que esteja à mão: um laptop, um notebook hospedado ou uma placa alugada. Cedo ou tarde surge a dúvida sobre comprar uma máquina, e qual escolher. Suponha que você queira fazer o ajuste fino de um modelo de linguagem de 8 bilhões de parâmetros nos seus próprios documentos. Uma ficha técnica lista dezenas de números, e a placa que parece mais rápida nem sempre é capaz sequer de executar o seu modelo.

<!--en:0521de38-->
Três grandezas decidem quase toda escolha desse tipo: capacidade de memória, largura de banda de memória e vazão computacional. A :numref:`sec_hardware` explicou como elas moldam o comportamento de uma máquina; esta seção analisa o que comprar. O método consiste em identificar a grandeza que limita sua carga de trabalho e comprar mais dela. As máquinas e os preços abaixo retratam novembro de 2026 e mudarão; o método não.

<!--en:a13c92f0-->
**A capacidade decide o que consegue executar.** O treinamento mantém na memória os pesos, seus gradientes e o estado do otimizador, totalizando várias vezes o tamanho do modelo — seja replicado entre GPUs sob Distributed Data Parallel (DDP), seja fragmentado entre GPUs sob Fully Sharded Data Parallel (FSDP) e Zero Redundancy Optimizer (ZeRO), como veremos na :numref:`sec_training_systems`. Um modelo que não cabe na memória não executa, por mais rápida que seja a placa. **A largura de banda decide quão rápido um modelo gera texto.** Cada novo token exige ler todos os pesos usados por aquele token, além do cache de chaves e valores (KV), isto é, as chaves e os valores que a atenção mantém para todos os tokens anteriores (:numref:`sec_kv-cache` e, em escala de serviço, na :numref:`sec_model_serving`). Portanto,

<!--en:c85d2288-->
Depois que o modelo de 8B passa por ajuste fino e seus pesos são quantizados para 4 bits, ele lê cerca de 4.5 GB por token em contexto curto, de modo que uma placa que transfere 900 GB/s gera no máximo cerca de 200 tokens por segundo. O processamento do prompt (*prefill*) e o treinamento operam sobre muitos tokens simultaneamente e reutilizam cada peso lido, sendo portanto limitados por computação. As máquinas diferem em uma ordem de grandeza em cada eixo, muitas vezes em direções opostas, de modo que a melhor máquina depende da carga de trabalho.

<!--en:561b64dc-->
## Requisitos da Carga de Trabalho

<!--en:74734a5c-->
Uma compra começa pela carga de trabalho, e não pela placa. No treinamento, a questão é saber se o pico de memória (:numref:`fig_tools_memory_fit`) cabe:

<!--en:d4d68ab5-->
![Pico de memória no treinamento, aproximadamente em escala para um modelo de 7B treinado em BF16 com o Adam: gradientes, estado do otimizador e ativações somam-se aos parâmetros, e o total precisa caber na memória do acelerador com margem de folga.](../img/tools-memory-fit.svg)

<!--en:efd6cea3-->
Um ajuste fino completo de um modelo de 7B exige cerca de 86 GiB, mais do que qualquer placa de consumo comporta. O QLoRA :cite:`Dettmers.Pagnoni.Holtzman.ea.2023` congela os pesos, armazena-os em 4 bits e treina pequenas matrizes adaptadoras ao lado deles. Isso reduz o estado de treinamento da mesma tarefa de 78 GiB para cerca de 4 GiB, de modo que alguns ajustes finos com adaptadores em modelos de 7B cabem em uma placa de 16 GB. Na inferência, aplicamos o limite de decodificação a cada máquina desta seção:

<!--en:4dc23cbd-->
A velocidade efetiva depende dos kernels, mas o limite costuma prever a ordenação correta. O DGX Spark e um mini-PC Strix Halo têm quase a mesma largura de banda e decodificam a taxas semelhantes (:numref:`subsec_hardware-buyers-unified`), embora o Spark custe cerca de duas vezes mais e tenha muito mais poder de computação.

<!--en:2df7f230-->
![GPUs dedicadas combinam capacidade modesta com altíssima largura de banda; máquinas de memória unificada invertem essa relação. Uma GPU alugada de datacenter (H100) lidera o eixo de largura de banda; nenhuma opção do cardápio alcança o canto superior direito, onde capacidade e largura de banda são ambas elevadas.](../img/tools-hardware-menu.svg)

<!--en:ec19b250-->
A :numref:`fig_tools_hardware_menu` posiciona máquinas representativas nesses dois eixos. Elas formam duas famílias: GPUs dedicadas, rápidas porém pequenas, e sistemas de memória unificada, amplos porém mais lentos. A placa de estação de trabalho RTX PRO 6000 faz a ponte entre as duas por um preço elevado.

<!--en:61b85b73-->
## GPUs Dedicadas para Treinamento

<!--en:54a89667-->
Para muitas cargas de treinamento e ajuste fino, uma GPU dedicada da NVIDIA oferece alta largura de banda de memória e amplo suporte de software, incluindo os frameworks deste livro, FlashAttention, kernels de quantização e a pilha CUDA comum em máquinas alugadas.

<!--en:dbe0cef6-->
### A RTX 5070 Ti e a RTX 3090 Usada

<!--en:af18ceb5-->
Para uma primeira máquina de treinamento, a capacidade de memória define o piso. A RTX 5070 Ti (16 GB de GDDR7 a 896 GB/s, 300 W) foi lançada por \$749 e era vendida por cerca de \$1100–1300 em novembro de 2026. Dezesseis gigabytes executam todos os notebooks de uma única GPU deste livro, cujo maior pico fica perto de 13 GiB, e comportam ajustes finos com QLoRA de modelos de 7–8B; uma placa de 12 GB exclui muito mais configurações. Os preços de memória moldam o restante do desktop: 64 GB de DDR5 custam cerca de \$1000–1200, quase tanto quanto a placa. A RTX 3090 usada (24 GB a 936 GB/s, cerca de \$1250–1450) tem mais memória e largura de banda semelhante, mas consome 350 W, não possui Tensor Cores FP8 e FP4, vem sem garantia e teve alta de preço no mercado de usados ao longo de 2026.

<!--en:59ecdec3-->
### A Estação de Trabalho com RTX 5090

<!--en:234f8576-->
Quando 16 ou 24 GB são insuficientes, o próximo degrau em um desktop é 32 GB. A RTX 5090 (32 GB de GDDR7 a 1.79 TB/s, 575 W) foi anunciada por \$1999, mas era vendida nova por cerca de \$6000–8000 em novembro de 2026, quando a oferta era escassa. É a placa de consumo mais rápida: cerca de metade da largura de banda de uma H100, Tensor Cores FP8 e FP4, e memória suficiente para ajustes finos completos de até cerca de 2B de parâmetros e QLoRA de até cerca de 30B. A NVIDIA especifica uma fonte de 1000 W para o sistema, o gabinete precisa dissipar 575 W de calor e o circuito elétrico precisa sustentar o conjunto inteiro. Uma montagem equilibrada (:numref:`fig_tools_workstation`) acrescenta uma CPU de 16 núcleos, 64–128 GB de RAM e armazenamento NVMe rápido, somando aproximadamente \$8500–12 500 no total.

<!--en:540e2451-->
![Uma estação de trabalho equilibrada alimenta a GPU, armazena dados e checkpoints e sustenta energia e refrigeração sob carga.](../img/tools-workstation.svg)

<!--en:eccc9f6b-->
Sistemas de consumo multi-GPU, frequentemente montados com duas a quatro 3090 usadas, somam capacidade de memória. O paralelismo de dados funciona sobre PCIe, mas placas-mãe de consumo oferecem apenas um slot com largura de banda máxima; por isso, montadores recorrem a plataformas Threadripper ou EPYC pelas linhas PCIe extras, e fontes duplas são comuns. Nenhuma placa de consumo desde a 3090 traz NVLink, de modo que o paralelismo de tensores, intensivo em comunicação, escala mal. Um breve aluguel de um nó multi-GPU (:numref:`sec_cloud_instances`) revela antes da compra se a largura de banda da interconexão limita sua carga de trabalho.

<!--en:2fa5a551-->
## Máquinas de Memória Unificada para Inferência

<!--en:fce9a3be-->
![GPUs dedicadas copiam dados entre a RAM do sistema e a VRAM; sistemas de memória unificada compartilham um único espaço de endereçamento, mas capacidade e largura de banda continuam sendo restrições distintas.](../img/tools-memory-path.svg)

<!--en:19b5f8b7-->
Uma segunda família de máquinas responde a uma pergunta diferente: não quão rápido você consegue treinar, mas quão grande é o modelo que você consegue *executar* em casa. Esses sistemas dão à GPU acesso direto a um grande pool de LPDDR5X, a memória de laptops e celulares, que oferece alta capacidade por uma fração da largura de banda da GDDR7 ou da HBM (:numref:`fig_tools_memory_path`). O limite de decodificação prevê a contrapartida: modelos grandes cabem na memória, mas decodificam lentamente. Um modelo de mistura de especialistas (MoE) aciona apenas algumas de suas redes especialistas para cada token, lendo somente os parâmetros ativos e decodificando mais rápido que um modelo denso de tamanho total semelhante.

<!--en:a22622f7-->
:Máquinas de memória unificada para inferência local (em novembro de 2026)

<!--en:ea79714a-->
| Máquina | Memória | Largura de banda | ≈ Preço | Observações |

<!--en:f6e4ab01-->
| Mini-PC AMD Strix Halo (Ryzen AI Max+ 395) | 128 GB | 256 GB/s | \$3400–4400 | Framework, GMKtec, Minisforum, Beelink e outros; ROCm ou Vulkan no Linux |

<!--en:9908d388-->
| NVIDIA DGX Spark (GB10) | 64 ou 128 GB | 273 GB/s | \$5000 (64 GB, via parceiros OEM), \$6950 (128 GB) | Blackwell nativo em CUDA; prefill forte; até quatro unidades em cluster via ConnectX-7 |

<!--en:b1f0ea9e-->
| Mac Studio M5 Max | até 128 GB | 614 GB/s | a partir de \$2500 | ecossistema MLX; modelo básico tem 36 GB a 460 GB/s |

<!--en:59009e0d-->
| Mac Studio M5 Ultra | 96–512 GB | 1.2 TB/s | a partir de \$5500 | maior memória e largura de banda desta classe |

<!--en:d759fe36-->
| MacBook Pro M5 Max | até 128 GB | 614 GB/s | a partir de \$3600 | o M5 Max em um laptop; modelo básico tem 36 GB a 460 GB/s |

<!--en:3d4ba3ed-->
As medições da comunidade acompanham de perto a ordenação por largura de banda. O modelo MoE gpt-oss-120b possui 117B de parâmetros, mas utiliza cerca de 5B deles por token. Nos benchmarks com llama.cpp, ele gera cerca de 60 tokens/s em um DGX Spark e cerca de 50 no Strix Halo, e avaliações do M5 Ultra relatam cerca de 115–120 com Ollama e MLX. Um modelo denso de 70B em 4 bits lê cerca de 40 GB por token, de modo que apenas o limite físico já o mantém abaixo de 7 tokens/s no Spark e no Strix Halo e abaixo de 30 no M5 Ultra. As máquinas diferem mais no prefill: nos mesmos benchmarks com llama.cpp, os Tensor Cores do Spark processam um prompt de 2048 tokens cerca de duas vezes e meia mais rápido que o Strix Halo. A pilha de software também importa (CUDA no Spark, ROCm ou Vulkan no Strix Halo, MLX nas máquinas da Apple); portanto, meça os modelos que interessam ao seu caso.

<!--en:bcf8a85c-->
## GPUs de Estação de Trabalho

<!--en:784737af-->
Um comprador que precisa tanto de capacidade quanto de largura de banda — por exemplo, para fazer ajuste fino de um modelo de 70B em casa — chega à classe das estações de trabalho. A RTX PRO 6000 Blackwell reúne 96 GB de GDDR7 à mesma taxa de 1.79 TB/s da 5090. Foi lançada em 2025 por \$8565, e a loja da NVIDIA a listava por \$16 000 em novembro de 2026. Uma variante Max-Q de 300 W com a mesma memória permite acomodar quatro placas em um único gabinete. Duas placas somam 192 GB, o bastante para inferência sem quantização em 70B e ajustes finos com LoRA em 70B; quatro placas somam 384 GB, suficiente para modelos MoE de várias centenas de bilhões de parâmetros em 4 bits. Placas de estação de trabalho perderam o NVLink após a geração Ampere, de modo que o tráfego entre placas percorre o PCIe 5.0 a cerca de 64 GB/s por direção, quase trinta vezes mais lento que a memória interna de cada placa. Cargas com paralelismo de dados e de pipeline toleram isso; o paralelismo de tensores perde velocidade.

<!--en:5a61beab-->
Diante de um orçamento desses, precifique a alternativa. Os \$64 000 de quatro placas alugam cerca de 32 000 H100-horas à tarifa de marketplace de \$2 por hora (:numref:`tab_cloud_prices`). A compra atinge o ponto de equilíbrio após o número de horas produtivas cujo aluguel custaria o preço de compra:

<!--en:b6d80708-->
Com oito horas produtivas por dia, 5250 horas levam cerca de 1.8 ano, e uma máquina doméstica fica ociosa mais tempo do que seu dono imagina. Energia elétrica, valor de revenda e a diferença de velocidade entre as máquinas alteram essa conta (:exref:`ex_hardware-break-even`). Do outro lado pesam a privacidade, a ausência de filas e o valor de um hardware que você mesmo pode desmontar.

<!--en:bfd3061c-->
## Fontes para Números Atualizados

<!--en:58cb0dc5-->
Os preços acima mudarão, e medições mais recentes continuam exigindo verificação cruzada. Para dicas de montagem e preços praticados, consulte [r/LocalLLaMA](https://www.reddit.com/r/LocalLLaMA/) (megatópicos de hardware) e o [fórum Level1Techs](https://forum.level1techs.com/) (relatos de montagem multi-GPU e notas sobre Strix Halo); para análises de máquinas Strix Halo, do DGX Spark e de servidores usados, veja o [ServeTheHome](https://www.servethehome.com/); para números diretamente comparáveis, consulte os tópicos de benchmark nas [discussões do llama.cpp](https://github.com/ggml-org/llama.cpp/discussions), que executam `llama-bench` nos mesmos arquivos de modelo em diversas máquinas. O [guia](https://timdettmers.com/2023/01/30/which-gpu-for-deep-learning/) de Tim Dettmers, atualizado pela última vez em 2023, oferece um método baseado na carga de trabalho em vez de recomendações atuais de peças. Muitos resultados de busca sobre GPUs são páginas geradas automaticamente que citam benchmarks estimados ou inventados. Confie em fichas técnicas oficiais, avaliadores identificados e números que passem na verificação do limite de decodificação.

<!--en:30ac03ff-->
## Resumo

<!--en:52a27664-->
A seleção de hardware parte da restrição física dominante: a capacidade de memória decide o que consegue executar, a largura de banda de memória fixa a velocidade de decodificação autorregressiva (prevendo a geração de tokens dentro de um fator de dois) e a vazão computacional determina a velocidade de treinamento e de prefill do prompt. Em novembro de 2026, uma RTX 5070 Ti de 16 GB (cerca de \$1100–1300) serve como placa dedicada de entrada para treinamento, uma RTX 5090 de 32 GB (cerca de \$6000–8000) ancora um desktop de ponta com exigências substanciais de energia e refrigeração, e placas RTX 3090 usadas trocam garantia e formatos mais novos de tensores por 24 GB de capacidade. Sistemas de memória unificada (Strix Halo, DGX Spark e Apple Silicon) invertem essa contrapartida ao oferecer grande capacidade com menor largura de banda, tornando modelos esparsos de mistura de especialistas especialmente atraentes, enquanto o prefill do prompt diferencia máquinas de largura de banda semelhante. Placas de estação de trabalho na classe da RTX PRO 6000 de 96 GB conectam ambas as famílias a preços de cinco dígitos, que devem sempre ser comparados às horas equivalentes de aluguel em nuvem. Registre a data de todo preço em que se apoiar e confira números empíricos em fichas técnicas e benchmarks comunitários primários, nunca em páginas sintéticas de busca.

<!--en:2294243a-->
## Exercícios

<!--en:efe6896b-->
1. [code] **Memória de treinamento.** `training_memory_gib` contabiliza para cada parâmetro 2 bytes de pesos, 2 bytes de gradientes e 8 bytes de estado do otimizador, somando parcelas fixas para ativações e espaço de trabalho.
    1. O treinamento em precisão mista com o Adam, conforme contabilizado por :citet:`Rajbhandari.Rasley.Ruwase.ea.2020`, mantém 16 bytes por parâmetro. Qual tensor os valores padrão de `training_memory_gib` deixam de fora, e como incluí-lo altera a estimativa para o modelo de 7B? Sob ambas as contagens, encontre o maior modelo cujo ajuste fino completo cabe em placas de 16, 24, 32 e 96 GB, tratando os GB da placa como GiB.
    1. O LoRA :cite:`Hu.Shen.Wallis.ea.2021` congela os pesos pré-treinados e treina pequenas matrizes adaptadoras ao lado deles. O QLoRA :cite:`Dettmers.Pagnoni.Holtzman.ea.2023` também armazena os pesos congelados em 4 bits, mais 0.127 bit por parâmetro para constantes de quantização. Adicione a `training_memory_gib` um argumento para a fração treinável dos parâmetros: um parâmetro congelado custa apenas seus bytes armazenados, e um treinável custa pesos, gradientes e estado do otimizador como antes. Avalie a função para um modelo de 8B com 1% de parâmetros treináveis e os termos padrão de ativações e espaço de trabalho, uma vez para LoRA com pesos congelados em bf16 e outra para QLoRA. Qual dos dois ajustes finos cabe em uma placa de 16 GB? Qual parcela é a maior naquele que cabe?
    1. O termo de ativações não é constante: cresce com o número de tokens por passo. Com checkpointing de ativações por bloco (:numref:`subsec_mp-checkpointing`), o modelo guarda apenas a entrada de cada bloco, $d$ valores em bf16 por token, mais as ativações de um bloco durante sua recomputação, que este subitem desconsidera. Atribua ao ajuste fino com QLoRA do segundo subitem a forma do Llama 3.1 8B :cite:`Grattafiori.Dubey.Jauhri.ea.2024`: 32 blocos de largura $d = 4096$ e vocabulário de 128 256 tokens. Quantos tokens por passo cabem na memória que a placa de 16 GB deixa livre para ativações?
    1. A camada de saída também guarda um logit em bf16 por item do vocabulário e por token para o cálculo da perda. Quantos tokens por passo cabem quando os logits também entram na conta? Compare os bytes de logits por token com os bytes das entradas dos blocos por token.
   :exlabel:`ex_hardware-training-memory`

<!--en:d7cc792f-->
1. **Comprimento do contexto e decodificação.** Cada passo de decodificação lê o cache KV de todos os tokens anteriores além dos pesos, motivo pelo qual o código que define `bandwidth_gbs` atribui a um modelo de 8B em 4 bits `active_gb = 4.5` GB por token. Um modelo com $L$ camadas e $H_\textrm{kv}$ cabeças de chave-valor de dimensão $d_h$ armazena $2 L H_\textrm{kv} d_h$ valores por token de contexto, uma chave e um valor por cabeça e por camada (:numref:`sec_kv-cache`). O Llama 3.1 8B :cite:`Grattafiori.Dubey.Jauhri.ea.2024` possui 32 camadas e 8 cabeças de chave-valor de dimensão 128, mantendo o cache em bf16.
    1. Calcule os bytes de cache por token. A qual comprimento de contexto correspondem os 0.5 GB de tráfego de cache em `active_gb`?
    1. Delimite a taxa de decodificação na RTX 5070 Ti e no M5 Ultra para contextos de 4K, 32K e 128K tokens, informando a fração correspondente ao cache nos bytes lidos por token. Em quais desses contextos os pesos e o cache ainda cabem na placa de 16 GB?
    1. Quantizar os pesos de bf16 para 4 bits divide seus bytes por 4. Por qual fator isso eleva o limite de decodificação em 4K tokens, e por qual fator em 128K tokens? O que isso implica para um comprador cuja carga de trabalho utiliza contextos longos?
   :exlabel:`ex_hardware-context-decode`

<!--en:e7e0de89-->
1. **Decodificação com mistura de especialistas.** Um modelo de mistura de especialistas (MoE) armazena muitas redes especialistas, mas executa apenas algumas delas para cada token, de modo que um passo de decodificação lê somente os parâmetros *ativos*. Considere um modelo 30B-A3B, com 30 bilhões de parâmetros dos quais 3 bilhões ficam ativos por token, e um modelo denso de 30B, ambos com pesos em 4 bits. Desconsidere o cache KV.
    1. Use a :eqref:`eq_hardware-buyers-decode` para delimitar a taxa de decodificação de ambos os modelos em todas as máquinas da :numref:`tab_unified_memory`. Quais máquinas decodificam cada modelo acima de 20 tokens/s, um limiar comum para uso interativo?
    1. Um modelo denso de 3B em 4 bits lê tantos bytes por token quanto o MoE. O que o MoE exige do comprador que o modelo denso de 3B não exige? Quais placas em `bandwidth_gbs` conseguem executar o MoE?
    1. O model card do gpt-oss-120b :cite:`OpenAI.2025` contabiliza 114.71B de parâmetros nos especialistas de suas 36 camadas MoE, 0.96B de parâmetros de atenção e 1.16B de parâmetros em suas matrizes desvinculadas de embedding e de saída, que têm o mesmo tamanho. Cada camada possui 128 especialistas, dos quais cada token utiliza 4. Os especialistas são armazenados em MXFP4 a 4.25 bits por parâmetro, e todos os demais pesos em bf16. Calcule os bytes lidos por um passo de decodificação, sabendo que a consulta de embedding lê uma única linha. Delimite a taxa de decodificação no DGX Spark e no Strix Halo e compare os limites com as taxas do llama.cpp relatadas na :numref:`subsec_hardware-buyers-unified`.
    1. A taxa medida no DGX Spark supera o seu limite. O arquivo de modelo do llama.cpp usado nessa medição ocupa 59.02 GiB para 116.83B de parâmetros. O que esse tamanho implica sobre o formato dos pesos fora dos especialistas? Recalcule os bytes por passo de decodificação e a fração de cada limite alcançada pelas taxas medidas. O que a comparação entre o DGX Spark e o Strix Halo indica sobre a largura de banda como preditor da velocidade de decodificação?
   :exlabel:`ex_hardware-moe-decode`

<!--en:6ec7db4d-->
1. [code] **Ponto de equilíbrio com custos operacionais.** O código que calcula o ponto de equilíbrio divide `purchase` por `rental_per_productive_hour`, o preço de aluguel equivalente ao trabalho que a máquina própria realiza em uma hora produtiva.
    1. Uma máquina própria também consome energia elétrica a cada hora produtiva e pode ser revendida depois. Escreva a condição de equilíbrio para preço de compra $C$, valor de revenda $R$, potência na tomada $p$ sob carga, tarifa elétrica $e$ por kWh e preço de aluguel $r$ por hora produtiva, e resolva para o número de horas produtivas $H$.
    1. Avalie $H$ para o desktop com RTX 5070 Ti da :numref:`subsec_hardware-buyers-training` a \$3000, com valor de revenda de \$800 após três anos e 450 W na tomada, frente a uma RTX 4090 de marketplace da :numref:`tab_cloud_prices` a \$0.35 por hora, com tarifa elétrica de \$0.20 por kWh. Suponha que a 5070 Ti realize por hora 70% do trabalho de uma 4090. Quantos anos de oito horas produtivas por dia são necessários para atingir $H$?
    1. O código compara uma máquina com 5090 ao preço de aluguel da classe H100, tratando uma hora em qualquer uma das duas máquinas como a mesma quantidade de trabalho. Use a :numref:`tab_gpu_specs` para estimar quanto trabalho a mais uma H100 realiza por hora em treinamento limitado por computação e em decodificação limitada por largura de banda. Recalcule $H$ para ambas as cargas com a montagem da 5090 da :numref:`subsec_hardware-buyers-training` no ponto médio de sua faixa de preço, sem valor de revenda e com 900 W na tomada.
   :exlabel:`ex_hardware-break-even`

<!--en:f9e8b1f3-->
1. **Prefill versus decodificação.** ● Uma requisição primeiro processa seu prompt (prefill) e depois gera a resposta token por token (decodificação). A :numref:`subsec_hardware-buyers-unified` relata que o gpt-oss-120b decodifica a cerca de 60 tokens/s no DGX Spark e a cerca de 50 tokens/s no Strix Halo. Suponha que o prefill execute a 2400 tokens de prompt/s no DGX Spark e a 1000 tokens de prompt/s no Strix Halo, e que toda resposta tenha 500 tokens.
    1. Calcule o tempo até o primeiro token e o tempo total de uma requisição de chat com prompt de 500 tokens e de uma requisição de agente de programação com prompt de 30 000 tokens nas duas máquinas. Por qual fator o DGX Spark é mais rápido em cada requisição? O Spark de 128 GB custa cerca de duas vezes mais que um Strix Halo (:numref:`tab_unified_memory`). Para qual carga de trabalho o preço mais alto é mais fácil de justificar?
    1. Contabilize 2 FLOPs por parâmetro ativo e por token para os 5.13B de parâmetros ativos do gpt-oss-120b :cite:`OpenAI.2025`, desconsiderando os FLOPs dos escores de atenção. Converta ambas as taxas de prefill em FLOP/s sustentados.
    1. Um prefill que processa o prompt em blocos de 512 tokens lê uma vez por bloco todo peso usado por algum token daquele bloco. Suponha que cada token sorteie seus 4 especialistas de uma camada uniformemente ao acaso dentre os 128, independentemente dos demais tokens. Quantos especialistas distintos de uma camada um bloco lê em média? Use a contabilidade do item :exref:`ex_hardware-moe-decode`c para calcular os bytes lidos por um bloco e delimite a taxa de prefill de cada máquina por sua largura de banda. Qual máquina conseguiria atingir a taxa de prefill suposta com blocos de 512 tokens? O que isso implica sobre o tamanho de bloco na medição do DGX Spark?
    1. Como muda o limite de largura de banda no prefill do DGX Spark com blocos de 2048 tokens? Por que um modelo MoE precisa de blocos maiores do que um modelo denso com os mesmos parâmetros ativos antes que seu prefill passe a ser limitado por computação?

<!--en:128d9e88-->
1. [extended] **Calibrando o limite de decodificação.** ●● O resumo afirma que a :eqref:`eq_hardware-buyers-decode` prevê a velocidade de geração dentro de um fator de dois. Teste essa afirmação em um hardware ao qual você tenha acesso e substitua o limite por um modelo calibrado. A CPU de um laptop basta, pois o llama.cpp executa em CPUs.
    1. Meça a largura de banda sustentada pela sua máquina em uma grande cópia sequencial e compare-a com a largura de banda da ficha técnica.
    1. Use o `llama-bench` do llama.cpp para medir a taxa de decodificação de pelo menos seis configurações variando tamanho de modelo e formato dos pesos — por exemplo, modelos densos de 1B, 3B e 8B de parâmetros em 4 e 8 bits e um modelo MoE. Calcule os bytes lidos por token em cada configuração a partir da contagem de parâmetros e do formato, e trace as taxas medidas contra o limite teórico.
    1. Ajuste o modelo $1/\textrm{rate} = t_0 + \textrm{bytes}/(\eta \beta)$, com $\beta$ sendo a largura de banda medida no primeiro subitem, para estimar a fração $\eta$ da largura de banda alcançada pela decodificação e um tempo fixo $t_0$ por token. Quais configurações mais se afastam do ajuste, e por quê?
    1. Preveja a taxa de decodificação de uma configuração não usada no ajuste e de uma configuração com contexto de 16K tokens, somando os bytes de cache do Exercício :exref:`ex_hardware-context-decode`. Meça ambas e compare os erros de previsão com o fator de dois mencionado no resumo e com um valor publicado para o seu hardware nas fontes da :numref:`subsec_hardware-buyers-current`.

<!--en:7c8acad0-->
[Discussões](https://d2l.discourse.group/t/36844)

<!--en:8b88de19-->
Hardware: Capacidade de Memória, Limites de Largura de Banda, Memória Unificada e TCO<br>**orçamento de memória no treinamento · limite de largura de banda na decodificação · GPUs GDDR7 dedicadas · LPDDR5X unificada · aritmética de MoE · equilíbrio entre alugar e comprar**

<!--en:0d20903d-->
::: {.slide title="Três Grandezas Decidem Toda Compra de Hardware"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:3ed8c491-->
- **1. Capacidade de memória (GB / GiB):** decide **o que consegue executar** — se o estado de treinamento $16N$ ou os pesos de inferência + cache KV excederem a RAM/VRAM, FLOP/s torna-se irrelevante.

<!--en:7af44f31-->
- **2. Largura de banda de memória (GB/s ou TB/s):** decide **quão rápido um modelo gera tokens** ($\text{tok/s} \lesssim \beta / B_{\text{active}}$).

<!--en:697327ff-->
- **3. Vazão computacional (TFLOP/s):** decide **a velocidade de treinamento e de prefill do prompt**, em que os pesos são reutilizados ao longo de centenas de tokens.

<!--en:73de1c3a-->
::: {.slide title="A Restrição de Capacidade de Memória no Treinamento"}

<!--en:2167a76e-->
[Orçamento de Capacidade]{.kicker}

<!--en:d8aa6b42-->
Por que o treinamento ou o ajuste fino completo exige $4\times\text{--}8\times$ mais memória do que carregar o mesmo modelo para inferência?

<!--en:7c43d2bf-->
- **Estado do Adam em precisão mista ($16\text{ B/param}$):**
  - Parâmetros em BF16 ($2\text{ B}$) + gradientes em BF16 ($2\text{ B}$).
  - Pesos mestres em FP32 ($4\text{ B}$) + dois momentos $m, v$ do Adam em FP32 ($8\text{ B}$).
  - Sem uma cópia mestre separada ($12\text{ B/param}$), apenas o estado já ocupa $6\times$ o tamanho do modelo em BF16.

<!--en:0b2a764d-->
- **Ativações e espaço de trabalho:** ativações da passagem direta salvas para a retropropagação (escalando com lote $\times$ comprimento da sequência) somadas ao espaço temporário de cuBLAS/cuDNN adicionam vários GiB extras.

<!--en:c34d77f9-->
::: {.slide title="Estimando o Pico de Memória de Treinamento por Escala do Modelo"}

<!--en:7c223d15-->
[Ajuste Fino Completo vs. QLoRA]{.kicker}

<!--en:c7d52f78-->
Nossa função de dimensionamento soma o estado dos parâmetros ($12\text{ B/param}$ sem pesos mestres, ou $16\text{ B/param}$ com eles) à sobrecarga de ativações e espaço de trabalho:

<!--en:8264dac2-->
- **Ajuste fino completo de 7B ($\approx 86\text{--}112\text{ GiB}$):** excede todas as GPUs dedicadas de desktop ($16\text{--}32\text{ GB}$).

<!--en:2c439d6f-->
- **Como o QLoRA acomoda 7B–8B em uma placa de 16 GB:**
  - Congela os pesos-base em NormalFloat de 4 bits ($\sim 0.52\text{ B/param} \approx 4\text{ GiB}$ para 8B).
  - Treina adaptadores de baixo posto em $\sim 1\%$ dos parâmetros ($\approx 0.08\text{B} \times 12\text{ B} \approx 1\text{ GiB}$), deixando $\sim 11\text{ GiB}$ para ativações e logits.

<!--en:c9d41ea0-->
::: {.slide title="O Limite de Largura de Banda na Decodificação Autorregressiva"}

<!--en:f7af5858-->
[Roofline de Inferência]{.kicker}

<!--en:4beaeab1-->
- **Exemplo resolvido (modelo denso de 8B em 4 bits):** transfere $B_w = 4.0\text{ GB}$ de pesos mais $B_{\text{kv}} \approx 0.5\text{ GB}$ de cache KV BF16 de 4K ($4.5\text{ GB/token}$ no total).

<!--en:8eac1c58-->
- **Por que a computação fica ociosa:** executar $16\text{ GFLOPs}$ sobre $4.5\text{ GB}$ resulta em $I \approx 3.5\text{ FLOP/B}$ — de $40\times\text{--}85\times$ abaixo do ponto de crista da GPU.

<!--en:11107663-->
::: {.slide title="Classificando o Hardware pelo Limite de Largura de Banda na Decodificação"}

<!--en:4364a2e8-->
[Ordenação por Largura de Banda]{.kicker}

<!--en:76672644-->
Aplicar $\beta / (4.5\text{ GB})$ a placas dedicadas de consumo, máquinas de memória unificada e uma H100 de datacenter prevê a velocidade de geração dentro de um fator de dois:

<!--en:d14e3189-->
- **A largura de banda define o teto:**
  - Uma H100 SXM ($3{,}350\text{ GB/s}$) limita a decodificação a $\le 744\text{ tok/s}$.
  - Uma RTX 5090 ou PRO 6000 ($1{,}792\text{ GB/s}$) atinge $\le 398\text{ tok/s}$.
  - Um DGX Spark ($273\text{ GB/s}$) e um Strix Halo ($256\text{ GB/s}$) ficam ambos limitados perto de $\le 57\text{--}61\text{ tok/s}$, embora o Spark custe o dobro e tenha muito mais computação.

<!--en:efe33c47-->
::: {.slide title="Como Contextos Longos Deslocam o Gargalo para o Cache KV"}

<!--en:1053cc5f-->
[Aritmética de Contexto Longo]{.kicker}

<!--en:17d55b40-->
- **Llama 3.1 8B ($128\text{ KiB/token}$):** o cache KV cresce de $0.5\text{ GB}$ em $4\text{K}$ ($11\%$ do tráfego) para $4.0\text{ GB}$ em $32\text{K}$ ($50\%$) e **$16.0\text{ GB}$ em $128\text{K}$** ($80\%$ do tráfego, transbordando uma placa de 16 GB).

<!--en:87c1bf1a-->
- **Retornos decrescentes da quantização apenas dos pesos:** pesos em 4 bits aceleram a decodificação em $3.6\times$ com contexto de $4\text{K}$, mas apenas $1.6\times$ em $128\text{K}$, a menos que o cache KV também seja quantizado.

<!--en:e850e799-->
::: {.slide title="Duas Famílias de Hardware Local"}

<!--en:acf23fe9-->
[O Panorama de Hardware]{.kicker}

<!--en:90a6d62c-->
Traçar as máquinas segundo **capacidade de memória** (horizontal) versus **largura de banda de memória** (vertical) revela uma nítida divisão arquitetural:

<!--en:e2215859-->
- **GPUs dedicadas de consumo (canto superior esquerdo):** combinam GDDR6X/GDDR7 ultrarrápida ($896\text{--}1792\text{ GB/s}$) com capacidade modesta ($16\text{--}32\text{ GB}$). Rápidas para treinamento e modelos pequenos/médios.

<!--en:5af0f79e-->
- **Sistemas de memória unificada (canto inferior direito):** combinam enorme capacidade LPDDR5X ($64\text{--}512\text{ GB}$) com menor largura de banda ($256\text{--}1200\text{ GB/s}$). Executam modelos imensos localmente a taxas menores de tokens.

<!--en:a688785d-->
- **Placas de estação de trabalho e datacenter (topo do eixo de largura de banda):** RTX PRO 6000 ($96\text{ GB}$, $1.79\text{ TB/s}$) e uma H100 alugada ($80\text{ GB}$, $3.35\text{ TB/s}$) são as mais rápidas com capacidade moderada, a preços de cinco dígitos; nada alcança o canto superior direito.

<!--en:fd446b99-->
::: {.slide title="GPUs Dedicadas de Entrada para Treinamento: 5070 Ti vs. 3090 Usada"}

<!--en:4823fc5d-->
[Placas de Desktop de 16 GB a 24 GB]{.kicker}

<!--en:a7389bae-->
- **RTX 5070 Ti nova (16 GB GDDR7, $896\text{ GB/s}$):** executa todos os notebooks D2L de uma única GPU ($< 13\text{ GiB}$), QLoRA de 7B–8B e Tensor Cores Blackwell nativos em **FP8/FP4** a $300\text{ W}$ com garantia de fábrica.

<!--en:1c8e3ef7-->
- **RTX 3090 usada (24 GB GDDR6X, $936\text{ GB/s}$):** troca o suporte recente a FP8/FP4 e a garantia por **$+8\text{ GB}$ extras de VRAM** a um preço de mercado semelhante ($\sim\$1{,}250\text{--}1{,}450$).

<!--en:8dc096e7-->
::: {.slide title="Treinamento de Ponta em Desktop: A Estação de Trabalho RTX 5090"}

<!--en:189c7d54-->
[Projeto Equilibrado de Sistema]{.kicker}

<!--en:f5392d9f-->
Subir para **32 GB de GDDR7 a $1.79\text{ TB/s}$** (RTX 5090, preço de mercado $\approx \$6{,}000\text{--}8{,}000$ em nov. 2026) viabiliza ajustes finos completos de até $\sim 2\text{B}$ de parâmetros e QLoRA de até $\sim 30\text{B}$:

<!--en:2f2789f5-->
- **Envelope térmico e elétrico:** apenas a GPU dissipa **$575\text{ W}$**; a NVIDIA especifica fonte de **$1000\text{ W}$**, gabinete de alto fluxo de ar e capacidade dedicada no circuito elétrico.

<!--en:410119ce-->
- **Alimentando a GPU ($\approx \$8{,}500\text{--}12{,}500$ na montagem completa):** combine com CPU de 16 núcleos, $64\text{--}128\text{ GB}$ de RAM DDR5 e SSDs NVMe PCIe Gen4/5 rápidos para que carregamento de dados e checkpoints não limitem a computação.

<!--en:6704ccdd-->
- **Limites multi-GPU em placas de consumo:** nenhuma placa de consumo desde a 3090 possui NVLink, e placas-mãe de desktop raramente oferecem múltiplos slots PCIe x16 completos sem plataformas Threadripper/EPYC.

<!--en:b8f5cfba-->
::: {.slide title="Arquitetura de Memória Unificada: Capacidade Acima da Largura de Banda"}

<!--en:b2910723-->
[Inferência Local de Modelos Grandes]{.kicker}

<!--en:01d75594-->
Como um mini-PC ou Mac Studio consegue executar um modelo de linguagem de 70B ou 120B que não cabe em uma RTX 5090?

<!--en:1819b934-->
- **Eliminando o gargalo de cópia PCIe:** GPUs dedicadas copiam tensores via PCIe entre a DDR5 do host e um pequeno pool de VRAM GDDR7 soldada.

<!--en:24113e35-->
- **Pool compartilhado de memória LPDDR5X:** sistemas de memória unificada conectam núcleos de CPU e de GPU diretamente a um único grande pool de LPDDR5X de barramento largo ($64\text{--}512\text{ GB}$).

<!--en:f705c159-->
- **A contrapartida física:** você ganha $4\times\text{--}16\times$ mais capacidade de memória que em uma GPU de desktop, com $15\%\text{--}65\%$ da largura de banda de memória de uma RTX 5090.

<!--en:45184d67-->
::: {.slide title="Comparando Sistemas de Memória Unificada (Nov 2026)"}

<!--en:50b6ea44-->
[Opções de Memória Unificada]{.kicker}

<!--en:59b11367-->
- **Faixa de $256\text{--}273\text{ GB/s}$ (128 GB):** o AMD Strix Halo ($\sim\$3.4\text{K--}4.4\text{K}$) oferece a máquina de 128 GB de menor custo, enquanto o NVIDIA DGX Spark ($\$5\text{K--}7\text{K}$) adiciona CUDA nativo e prefill de prompt $2.4\times$ mais rápido.

<!--en:86065120-->
- **Faixa de $614\text{--}1{,}200\text{ GB/s}$ (Apple Silicon):** o Mac Studio / MacBook Pro M5 Max ($128\text{ GB}$, $614\text{ GB/s}$) e M5 Ultra (até $512\text{ GB}$, $1.2\text{ TB/s}$) dobram ou quadruplicam a largura de banda de decodificação em memória unificada.

<!--en:b990f493-->
::: {.slide title="Por Que Mistura de Especialistas (MoE) Se Destaca em Memória Unificada"}

<!--en:5e8101e3-->
[Decodificação Densa vs. Esparsa]{.kicker}

<!--en:1318e589-->
- **Modelo denso de 70B (4 bits, $\sim 40\text{ GB}$ lidos/token):** cabe em 128 GB de memória unificada, mas ler $40\text{ GB}$ por token se arrasta a $< 7\text{ tok/s}$ no Strix Halo / Spark ($256\text{--}273\text{ GB/s}$).

<!--en:1a0f7bca-->
- **MoE `gpt-oss-120b` (117B totais, 5.1B ativos/token):** precisa de $\sim 59\text{ GiB}$ de capacidade para manter todos os especialistas, mas lê apenas **$\sim 3\text{--}3.5\text{ GB/token}$** — decodificando a **$50\text{--}60\text{ tok/s}$** no Strix/Spark e a **$115\text{--}120\text{ tok/s}$** no M5 Ultra.

<!--en:aaa00cd1-->
::: {.slide title="A Computação de Prefill Separa Máquinas de Mesma Largura de Banda"}

<!--en:7e7ae4eb-->
[Processamento de Prompt vs. Decodificação]{.kicker}

<!--en:bedef404-->
- **Chat curto (prompt de 500 tok + resposta de 500 tok):** a largura de banda na decodificação domina, portanto DGX Spark ($273\text{ GB/s}$) e Strix Halo ($256\text{ GB/s}$) terminam em tempos semelhantes ($8.5\text{ s}$ vs. $10.5\text{ s}$).

<!--en:076e1300-->
- **Prompt de 30 000 tokens de agente de programação:** o prefill é limitado por computação; os Tensor Cores Blackwell do Spark fazem prefill a $2{,}400\text{ tok/s}$ contra $1{,}000\text{ tok/s}$, reduzindo o tempo até o primeiro token de **$30.0\text{ s} \to 12.5\text{ s}$** ($2.4\times$ mais rápido).

<!--en:71468c60-->
::: {.slide title="GPUs de Estação de Trabalho e o Equilíbrio entre Alugar e Comprar"}

<!--en:ffcf5006-->
[Custo Total de Propriedade]{.kicker}

<!--en:db9875b4-->
A **RTX PRO 6000 Blackwell** reúne **96 GB de GDDR7 a $1.79\text{ TB/s}$** ($\$16{,}000$, nov. 2026); quatro placas Max-Q de 300 W colocam $384\text{ GB}$ em um único gabinete por $\$64{,}000$, interligadas por PCIe 5.0 de $64\text{ GB/s}$. Quando comprar supera alugar?

<!--en:b7e20bcd-->
- **Ponto de equilíbrio simples:** dividir uma estação de trabalho RTX 5090 de $\$10{,}500$ pela tarifa de $\$2.00/\text{hr}$ de uma H100 em marketplace resulta em **$5{,}250$ horas produtivas** ($\approx 1.8\text{ years}$ a $8\text{ hr/day}$, todos os dias).

<!--en:7c4810de-->
- **Equilíbrio completo de TCO com energia, revenda e velocidade relativa $s$:**
  $$H = \frac{C_{\text{buy}} - R_{\text{resale}}}{s \cdot r_{\text{cloud}} - p_{\text{kW}} \cdot e_{\text{kWh}}}$$
  Considerar que uma H100 realiza cerca de $1.9\times$ (decodificação limitada por largura de banda) a $4.7\times$ (treinamento limitado por computação) o trabalho por hora, além de $0.9\text{ kW} \times \$0.20/\text{kWh}$ de eletricidade, desloca o equilíbrio para **cerca de 4 anos** (decodificação) ou **cerca de 15 anos** (treinamento) a $8\text{ hr/day}$. Compre por privacidade, acesso imediato e liberdade de mexer no hardware; alugue para picos de escala.

<!--en:761c46b2-->
::: {.slide title="Verificando Benchmarks e Filtrando Ruído Sintético"}

<!--en:1b250133-->
[Rigor nas Evidências]{.kicker}

<!--en:6e8addc1-->
- **Verificação física elementar:** qualquer blog afirmando que uma placa de $900\text{ GB/s}$ decodifica um modelo denso de $35\text{ GB}$ a $45\text{ tok/s}$ ($1{,}575\text{ GB/s} > 900\text{ GB/s}$) viola o limite de largura de banda.

<!--en:af83594b-->
- **Modelo afim calibrado e fontes primárias:** ajuste a sobrecarga por token $t_0$ e a eficiência de barramento $\eta \in [0.6, 0.85]$ a partir de discussões padronizadas com `llama-bench`, análises do ServeTheHome/Level1Techs e relatos em `r/LocalLLaMA`.

<!--en:5ea85b37-->
::: {.slide title="Teste de Conceitos: Dimensionamento de Hardware e Limites Roofline"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:a1144914-->
Resolva estes três cálculos de dimensionamento de hardware:

<!--en:ad4fd1ba-->
1. Você quer fazer o ajuste fino do Llama 3.1 8B usando LoRA ($1\%$ de parâmetros treináveis, $6\text{ GiB}$ de ativações, $2\text{ GiB}$ de espaço de trabalho) em uma **RTX 5070 Ti de 16 GB**. O LoRA padrão (pesos-base congelados em BF16) cabe, ou você precisa de QLoRA (pesos-base congelados em 4 bits)?

<!--en:6b048553-->
2. Compare um modelo denso de 30B e um modelo **MoE 30B-A3B** ($30\text{B}$ de parâmetros totais, $3\text{B}$ ativos por token), ambos quantizados em 4 bits ($0.5\text{ B/param}$). Ignorando o cache KV, qual é o limite de largura de banda na decodificação em um Mac Studio M5 Max ($614\text{ GB/s}$)?

<!--en:825e5e16-->
3. Por que o modelo MoE 30B-A3B não consegue executar em uma RTX 5070 Ti de 16 GB mesmo lendo apenas $1.5\text{ GB}$ de pesos por token?

<!--en:98b6bc76-->
::: {.slide title="Teste de Conceitos: Dimensionamento de Hardware e Limites Roofline (cont.)"}

<!--en:929b7671-2-->
[Verifique Seu Entendimento]{.kicker}

<!--en:557b98b6-->
**Respostas:**

<!--en:b3c730e5-->
1. **O LoRA padrão em BF16 não cabe:** apenas os pesos congelados em BF16 ocupam $8\text{B} \times 2\text{ B} \approx 14.9\text{ GiB}$, mais $1\text{ GiB}$ de estado dos adaptadores $+ 8\text{ GiB}$ de ativações/espaço de trabalho $\approx 23.9\text{ GiB} > 16\text{ GB}$. **O QLoRA cabe com folga:** os pesos-base em 4 bits ocupam $\approx 3.9\text{ GiB} + 0.9\text{ GiB}$ de adaptadores $+ 8\text{ GiB} \approx 12.8\text{ GiB} < 16\text{ GB}$.

<!--en:abdc26da-->
2. O **denso de 30B** lê $15\text{ GB/tok}$ $\implies$ $614 / 15 \approx \mathbf{41\text{ tok/s}}$. O **MoE 30B-A3B** lê $1.5\text{ GB/tok}$ $\implies$ $614 / 1.5 \approx \mathbf{409\text{ tok/s}}$ ($10\times$ mais rápido).

<!--en:9896874a-->
3. **Capacidade vs. largura de banda:** todos os $30\text{B}$ de parâmetros ($\approx 15\text{ GB}$ mais cache KV e buffers de execução $> 16\text{ GB}$) precisam permanecer residentes na memória porque qualquer especialista pode ser acionado no próximo token.

<!--en:798707f1-->
::: {.slide title="Resumo: Seleção de Hardware Orientada pela Carga de Trabalho"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:fcfb914c-->
| Perfil da carga de trabalho | Restrição física dominante | Classe recomendada de hardware (nov. 2026) |

<!--en:84b18e79-->
| **Notebooks D2L e QLoRA de 7B–8B** | $\ge 16\text{ GB}$ de VRAM + pilha de software CUDA | **RTX 5070 Ti (16 GB)** ou **RTX 3090 usada (24 GB)** |

<!--en:debe0365-->
| **Treinamento em desktop e QLoRA de 30B** | $32\text{ GB}$ de VRAM + alta largura de banda GDDR7 ($1.79\text{ TB/s}$) | **Estação de trabalho RTX 5090** (fonte de $1000\text{ W}$, 64–128 GB de RAM) |

<!--en:13b6df5b-->
| **Inferência local MoE 70B–120B (chat)** | $64\text{--}128\text{ GB}$ de capacidade com baixo preço de compra | **AMD Strix Halo (128 GB)** ou **Mac Studio M5 Max** |

<!--en:2d99ba16-->
| **MoE 70B–120B local + agentes de prompt longo** | $128\text{ GB+}$ de capacidade + prefill rápido / maior largura de banda | **NVIDIA DGX Spark (128 GB)** ou **Mac Studio M5 Ultra (até 512 GB)** |

<!--en:e5621b75-->
| **LoRA local de 70B / 70B sem quantização** | $96\text{--}384\text{ GB}$ com largura de banda total de $1.79\text{ TB/s}$ | **1–4$\times$ RTX PRO 6000 (96 GB)** (comparar antes com horas alugadas de H100) |

<!--en:2d28f0ee-->
| **Treinamento multi-GPU com paralelismo de tensores** | Interconexão GPU a GPU de alta velocidade ($450+\text{ GB/s}$) | **Alugar nós em nuvem com NVLink** (placas de consumo/estação usam PCIe de $64\text{ GB/s}$) |
