<!--en:48166296-->
# Computação em Nuvem

<!--en:f354a725-->
A maioria dos leitores executa os notebooks deste livro em um laptop, em uma GPU de desktop ou em um serviço hospedado como o Colab (:numref:`sec_hosted_notebooks`). Cedo ou tarde, um projeto supera as três opções: o pré-processamento demora mais do que dura uma sessão hospedada, um modelo exige 80 GB de memória no acelerador ou um experimento precisa de várias GPUs ao mesmo tempo. A resposta habitual é alugar uma máquina por hora, o que levanta duas perguntas. Qual máquina devemos alugar e quanto custará um resultado concluído? E como trabalhamos em uma máquina que pode desaparecer a qualquer momento?

<!--en:e15a7879-->
Os preços mudam todo mês, de modo que os valores abaixo são exemplos datados, não um catálogo. Duas ideias perduram além deles. Escolhe-se uma máquina pelo custo por resultado concluído, e não pelo preço por hora, e trata-se uma instância alugada como descartável, copiando tudo o que importa para armazenamento durável antes que a instância seja excluída. Os próprios notebooks do livro exigem hardware modesto: são executados em placas RTX 4090 de 24 GB e a maioria usa menos de 8 GB, portanto um aluguel de 24 GB executa todos os notebooks de uma única GPU. Apenas as seções multi-GPU do :numref:`chap_performance` precisam de mais de uma placa.

<!--en:0b494136-->
## O Mercado de Aluguel

<!--en:039d70c2-->
### Três Categorias de Provedores

<!--en:30316478-->
O aluguel de GPUs é oferecido por três tipos de empresa, que diferem menos no hardware do que no que o cerca e em quem o opera (:numref:`fig_tools_cloud_spectrum`).

<!--en:f33c04bb-->
![As opções de nuvem trocam integração gerenciada e governança por dispersão de preços e responsabilidade operacional.](../img/tools-cloud-spectrum.svg)

<!--en:6c780629-->
* **Hiperscaladores** como AWS, Google Cloud e Microsoft Azure vendem GPUs dentro de uma nuvem completa: gerenciamento de identidade, redes virtuais, armazenamento gerenciado e todos os serviços adjacentes. Seus preços de GPU sob demanda são os mais altos, e as maiores instâncias costumam exigir solicitação de cota ou contato comercial. Eles atendem bem trabalhos cujos dados já residem naquela nuvem, cargas sujeitas a requisitos de conformidade e treinamentos que fazem parte de um sistema gerenciado maior. O Google também aluga TPUs, que executam o código JAX deste livro; um chip v5e custa \$1.20 por hora em novembro de 2026.

<!--en:0444c838-->
* **Especialistas em GPU** como Lambda, Nebius, Voltage Park e CoreWeave alugam aceleradores com interconexão rápida e imagens de aprendizado de máquina, e pouco mais. Em novembro de 2026, uma H100 custa cerca de \$2–6 por GPU-hora nessa categoria, e Lambda, Nebius e Voltage Park permitem que uma conta nova inicie uma instância sem falar com vendas. Essa categoria é adequada para execuções substanciais de treinamento que não precisam dos demais serviços de um hiperscalador.

<!--en:821cbf86-->
* **Marketplaces** como Vast.ai e RunPod agregam máquinas de muitos operadores independentes, incluindo GPUs de consumo que as grandes nuvens não oferecem. Eles anunciam os menores preços por hora: em novembro de 2026, uma RTX 4090 sai por \$0.30–0.50 por hora e uma H100 a partir de cerca de \$1.80. A qualidade varia conforme a oferta. Confiabilidade do host, velocidade de disco e qualidade de rede mudam de host para host, e o código é executado na máquina de um desconhecido. Isso serve para atividades de curso e dados públicos, mas é inadequado para qualquer material sensível, a menos que a tarefa seja executada em uma camada verificada de datacenter, como a Secure Cloud da RunPod.

<!--en:e7ccf5d8-->
### Um Panorama Datado de Preços

<!--en:2a678855-->
Os preços variam conforme região, disponibilidade, compromisso e host. A :numref:`tab_cloud_prices` ilustra a faixa entre as categorias; consulte as cotações vigentes antes de contratar.

<!--en:6a1855b9-->
:Panorama do aluguel de GPUs sob demanda, por GPU (novembro de 2026)

<!--en:03395bfe-->
| Provedor (categoria) | Opção econômica de GPU | ≈ \$/h | 1× H100 80 GB ≈ \$/h |

<!--en:abed5e1b-->
| Vast.ai (marketplace) | RTX 4090 24 GB | 0.30–0.50 | 1.80–2.40 |

<!--en:55559b2c-->
| RunPod (marketplace) | RTX 4090 24 GB | 0.34–0.89 | 1.99–3.99 |

<!--en:a5ceef48-->
| Lambda (especialista) | A100 40 GB | 1.99 | 3.29–4.29 |

<!--en:59e0af8d-->
| Nebius (especialista) | RTX PRO 6000 96 GB | 1.80 | 4.50 |

<!--en:cd8e0177-->
| Voltage Park (especialista) | H100 80 GB (único preço listado) | 1.99 | 1.99 |

<!--en:364ebbcb-->
| AWS (hiperscalador) | L4 24 GB (g6.xlarge) | 0.80 | 6.88 (p5) |

<!--en:14e4eafc-->
| Azure (hiperscalador) | T4 16 GB (NC4as T4 v3) | 0.53 | 6.98 (NC40ads H100 v5, 94 GB) |

<!--en:90ef12ac-->
| Google Cloud (hiperscalador) | L4 24 GB (g2-standard-4) | 0.71 | ≈ 11 (A3 de 8 GPUs) |

<!--en:4e94d595-->
As faixas da RunPod vão de hosts da comunidade até sua camada de datacenter. A instância H100 de uma única GPU do Azure traz a H100 NVL de 94 GB. O Google Cloud vende a H100 sob demanda apenas como uma máquina de 8 GPUs, cotada por GPU.

<!--en:a6cce338-->
Duas ressalvas importam. Primeiro, nós multi-GPU têm preço aproximadamente linear por GPU, mas a interconexão não: uma máquina 8×H100 com NVLink é uma ferramenta diferente de oito placas PCIe, e o treinamento intensivo em comunicação (:numref:`sec_training_systems`) evidencia essa diferença. Segundo, hardware mais novo nem sempre é mais barato por unidade de trabalho. Instâncias B200 custam cerca de \$7–14 por GPU-hora em novembro de 2026 e só compensam quando a tarefa aproveita sua memória maior e sua vazão em FP8/FP4.

<!--en:3b626a76-->
### Custo por Resultado Concluído

<!--en:af6755f3-->
O preço por hora é a parcela mais visível de uma soma maior que também inclui tempo de configuração, tempo ocioso enquanto você depura, armazenamento que continua cobrando após a execução, saída de dados (egress) e tempo de engenharia. Uma GPU mais rápida e mais cara pode, portanto, reduzir o custo de um experimento *concluído*. O modelo abaixo pergunta qual de três GPUs de marketplace conclui uma tarefa pelo menor custo quando ela leva oito horas na mais lenta. Execute-o novamente com suas próprias premissas:

<!--en:d4185e1b-->
As faturas ficam em \$5.40, \$8.60 e \$9.92, de modo que a fatura favorece a placa barata. Meia hora de tempo de engenharia leva os totais para \$35.40, \$38.60 e \$39.92, bem mais próximos, mas na mesma ordem. Se a placa lenta exigir mais uma rodada de depuração de meia hora do que a rápida, seu total passa de \$65 e a ordem se inverte; logo, o número de rodadas pertence tanto ao modelo de custo quanto o preço por hora. O tamanho da carga de trabalho importa ainda mais: um ajuste fino com LoRA de um modelo de 7B pode levar horas em uma GPU de consumo, ao passo que pré-treinar um pequeno modelo de linguagem pode exigir milhares de GPU-horas. Estime a carga de trabalho antes de comparar pequenas diferenças no preço por hora.

<!--en:89cb8cd2-->
Dois custos passam despercebidos com facilidade:

<!--en:870a1ee4-->
* **Capacidade spot e interrompível** costuma ter desconto de metade ou mais e atende bem tarefas que salvam checkpoints e retomam de forma limpa (:numref:`sec_training_systems`), mas não sessões interativas nem execuções sem checkpoints. A AWS avisa com dois minutos de antecedência, o Google Cloud concede por padrão um período de desligamento de no máximo 30 segundos, e uma instância interrompível da Vast.ai para imediatamente, encerrando seus processos assim que recebe um lance maior. Teste a recuperação antes da execução longa, não durante ela.

<!--en:4031bbf8-->
* **Taxas de saída de dados.** Em novembro de 2026, AWS e Azure cobram cerca de \$0.09 por GB enviado para a internet além dos primeiros 100 GB por mês. Baixar diariamente um checkpoint de 140 GB durante um mês custa cerca de \$370, mais do que manter uma RTX 4090 de marketplace ligada 24 horas por dia (720 horas a \$0.44, cerca de \$320). Mantenha dados e computação na mesma região e prefira provedores que não cobrem saída de dados, entre eles a RunPod, quando o fluxo de trabalho movimentar artefatos grandes.

<!--en:a45e3f3e-->
## Trabalhando em uma Máquina Alugada

<!--en:181ce5c9-->
### Configuração e Verificações da Instância

<!--en:444ebe16-->
Uma nova instância é uma máquina desconhecida, e os primeiros minutos nela decidem se uma execução longa é confiável. Parta da imagem atual de aprendizado profundo do provedor, já com drivers, CUDA e o runtime de contêineres pré-instalados; uma imagem limpa do sistema operacional exige uma configuração que também precisará ser reproduzida depois. Conecte-se com o túnel SSH da :numref:`sec_interactive_development`, que funciona da mesma forma em qualquer provedor, ou com o VS Code Remote SSH. Execute tarefas longas sob `tmux` para que uma queda do SSH não encerre o treinamento, e verifique primeiro a máquina:

<!--en:501c4493-->
Um teste rápido de fumaça — passar um lote pelo modelo, gravar um checkpoint e lê-lo de volta — detecta problemas que os indicadores de integridade do provedor deixam escapar: drivers corrompidos, discos cheios, pontos de montagem somente leitura e conjuntos de dados transmitidos devagar demais para manter a GPU ocupada.

<!--en:3be3f75a-->
### Instâncias Descartáveis, Resultados Duráveis

<!--en:58d2e1d2-->
Uma instância alugada pode sofrer preempção, travar ou ser excluída por engano, e o trabalho nela precisa sobreviver às três situações.

<!--en:3c76535a-->
![Provisione a computação, conecte-se com segurança, salve checkpoints em armazenamento durável e exclua a VM; retome a partir desse armazenamento em uma máquina substituta.](../img/tools-cloud-lifecycle.svg)

<!--en:1d06494e-->
O fluxo de trabalho na :numref:`fig_tools_cloud_lifecycle` separa o tempo de vida da máquina do tempo de vida do trabalho. O código fica armazenado no Git e é clonado na instância. Dados e checkpoints são copiados para armazenamento durável de objetos (S3, GCS ou o produto de volumes do provedor) em um cronograma controlado pela própria tarefa. Perder a instância custa então, no máximo, o trabalho desde o último checkpoint, e uma máquina substituta retoma a partir do armazenamento.

<!--en:a4f4c885-->
Quando o experimento terminar, exclua tudo o que gera cobrança: a instância, seus discos e snapshots, endereços IP reservados e buckets obsoletos. Configure um alerta de cobrança já no primeiro dia. Uma GPU ociosa cobra no mesmo ritmo que uma ocupada. Como os alertas têm atraso em relação ao consumo, a cota de GPUs da conta é o que delimita o prejuízo caso uma credencial vaze.

<!--en:ace9a186-->
Agora sabemos escolher uma máquina alugada pelo custo de um resultado concluído e manter o trabalho seguro quando a máquina falha. Uma GPU ocupada na maioria dos dias do ano acaba custando mais para alugar do que para comprar, e a :numref:`sec_hardware_buyers` analisa qual hardware comprar.

<!--en:30ac03ff-->
## Resumo

<!--en:822c7fbc-->
A maioria dos notebooks do livro exige menos de 8 GB de memória de GPU e todos os notebooks de uma única GPU cabem em uma placa de 24 GB, de modo que faturas expressivas de aluguel surgem sobretudo na escala de modelos de linguagem. O mercado de GPUs em nuvem abrange hiperscaladores, especialistas em GPU e marketplaces, oferecendo uma variação de preços de várias vezes para o mesmo silício, ao lado de níveis muito distintos de integração gerenciada, confiabilidade e confiança operacional. Compare sempre as máquinas pelo custo total por resultado concluído em vez do preço anunciado por hora, contabilizando configuração, rodadas de depuração, armazenamento persistente, saída de dados e tempo de engenharia. A capacidade spot reduz a fatura computacional em tarefas reiniciáveis com checkpoints, embora continue inadequada para trabalho interativo ou sem checkpoints, e taxas de saída entre nuvens penalizam rapidamente transferências repetidas de checkpoints grandes. Trate toda instância alugada como descartável: inicialize a partir de uma imagem pronta, conecte-se por túnel SSH sob `tmux`, envie checkpoints continuamente para armazenamento durável e exclua todos os recursos cobráveis assim que a execução terminar.

<!--en:2294243a-->
## Exercícios

<!--en:c409e02e-->
1. [code] **Pico de memória e tamanho de lote.** A maioria dos notebooks do livro permanece abaixo de 8 GB de memória de GPU, de modo que uma placa de 24 GB na :numref:`tab_cloud_prices` deixa folga para um lote maior. Execute o ajuste fino do codificador da [:numref:`sec_natural-language-inference-bert`]{.content-hidden when-profile="staging"}[:numref:`sec_lm_bert`]{.content-visible when-profile="staging"} em uma GPU, por exemplo em um notebook hospedado (:numref:`sec_hosted_notebooks`), uma vez com o tamanho de lote original e outra com metade dele. Registre o pico de cada uma das três visões de memória de GPU da :numref:`fig_bg_allocator` nas duas execuções.
    1. Qual das três visões decide se uma execução cabe em uma placa, e por quê?
    1. Ajuste o pico dessa visão como função linear do tamanho de lote e preveja o maior lote que cabe em uma placa de 24 GB e em uma de 80 GB. Que parte da memória o intercepto representa?
    1. Execute um tamanho de lote intermediário entre as suas duas execuções, ou a previsão para 24 GB se uma placa dessas estiver disponível, e compare o pico medido com a previsão linear.
   :exlabel:`ex_cloud-instances-peak-memory`

<!--en:b16ce611-->
1. **Fronteira de confiança.** Uma tarefa de ajuste fino lê seus dados de treinamento de um armazenamento de objetos usando uma chave de acesso guardada na instância e grava checkpoints no disco local da instância.
    1. Os dados são um conjunto público e a tarefa é executada em um host de marketplace. Além do conjunto de dados, o que o operador do host pode ler ou alterar enquanto a tarefa está em execução? Qual desses itens importa mesmo sendo os dados públicos? Por que criptografar o disco da instância não os protege do operador do host?
    1. Os dados são prontuários médicos de um hospital e a tarefa migra para um hiperscalador. Quais partes ainda podem ler os dados e os checkpoints enquanto a tarefa é executada? Além de controles técnicos, o que precisa estar formalizado antes que os prontuários possam ser enviados?

<!--en:95619864-->
1. [code] **Tempo de engenharia no modelo de custo.** Em `#cloud-instances-cost-model`, a coluna `complete` soma `setup_hours * engineer_per_hour` à fatura.
    1. Explique por que esse termo não pode alterar qual GPU é a mais barata, qualquer que seja o valor de `engineer_per_hour`, desde que `setup_hours` seja o mesmo para as três GPUs.
    1. Um engenheiro que aguarda os resultados ou acompanha a execução dedica a ela uma fração $f$ de `wall_hours`. Some esse tempo, avaliado a `engineer_per_hour`, à coluna `complete` e encontre o valor de $f$ no qual a H100 e a RTX 4090 custam o mesmo. A quantos minutos de atenção durante a execução de 8 horas na RTX 4090 corresponde esse valor?
    1. Desconsidere ambos os termos de engenharia. De qual `relative_speed` a H100 precisaria para empatar com a RTX 4090 apenas na fatura?
    1. Obtenha os preços sob demanda de hoje para as três GPUs em um dos marketplaces da :numref:`tab_cloud_prices`, anote a data e recalcule a fração de equilíbrio $f$. Ela muda por um fator maior que dois?
   :exlabel:`ex_cloud-instances-engineering-time`

<!--en:47408d3e-->
1. [code] **Script de teste de fumaça.** Escreva um script pelo qual toda máquina alugada deva passar antes de uma execução longa. Ele treina um modelo pequeno de sua escolha em `d2l.FashionMNIST` e encerra com uma mensagem clara na primeira verificação que falhar.
    1. Implemente quatro verificações: o acelerador indicado na linha de comando está visível; o diretório de checkpoints dispõe de um número especificado de bytes livres; um passo de treinamento é executado no acelerador; e um checkpoint gravado com `d2l.save_checkpoint` e lido de volta com `d2l.load_checkpoint` reproduz exatamente cada tensor de parâmetros e do otimizador.
    1. Adicione uma quinta verificação que compare os lotes por segundo entregues pelo iterador de dados com os passos de treinamento por segundo que o modelo sustenta em um lote que já está no dispositivo. Por que as duas taxas devem ser medidas separadamente?
    1. Provoque cada falha em sua própria máquina. Solicite mais espaço livre do que o disco possui, torne o diretório de checkpoints somente leitura e desacelere o iterador com um `time.sleep` por lote. Execute o teste de somente leitura como usuário não root, pois o root ignora permissões de diretório. Sem o script, em que momento cada falha teria aparecido em uma execução de 8 horas que grava um checkpoint a cada hora? Qual delas jamais interromperia a execução?
   :exlabel:`ex_cloud-instances-smoke-test`

<!--en:c4992092-->
1. **NVLink ou PCIe.** ● Dois provedores oferecem oito H100 pelo mesmo preço por GPU-hora. Um nó conecta as GPUs com NVLink; o outro, apenas por PCIe 5.0. Uma tarefa com paralelismo de dados treina um transformer com $N$ parâmetros e gradientes em BF16, de modo que $S = 2N$ bytes entram no tempo de comunicação (:numref:`sec_multi_gpu`). Cada GPU processa $b$ tokens por passo, ao custo de $6Nb$ FLOPs (:numref:`sec_scaling-laws`). Tome a largura de banda de barramento $1/\beta_\textrm{link}$ como a taxa nominal por direção, 450 GB/s para NVLink e 64 GB/s para PCIe, e suponha que ambos os nós sustentem 40% dos 989 TFLOPS de computação densa em BF16 da H100. Suponha que a comunicação não se sobreponha à computação.
    1. Para $N = 1.3 \times 10^9$, calcule o tempo por passo em cada nó para $b = 16{,}384$ e para $b = 4{,}096$. Em que fração o preço do nó PCIe precisa cair para igualar o custo por token do nó NVLink?
    1. A razão entre tempo de comunicação e tempo de computação não depende de $N$, pois ambos crescem proporcionalmente a ele (:numref:`sec_hardware`). Em cada nó, encontre o número de tokens por GPU e por passo no qual a comunicação leva tanto tempo quanto a computação.
    1. A acumulação de gradiente (:numref:`subsec_mp-accumulation`) realiza comunicação uma vez a cada $N_{\textrm{accumulation}}$ microlotes. Como ela altera o limiar que você encontrou, e o que ela muda no treinamento?

<!--en:5e51df06-->
1. **Reinícios em capacidade spot.** ● Uma tarefa exige $T$ horas de computação. Em capacidade spot, as interrupções chegam como um processo de Poisson com tempo médio $M$ entre elas. Após cada interrupção, uma instância substituta leva $R$ horas para iniciar, e a tarefa recomeça do zero. A capacidade spot custa uma fração $q$ do preço sob demanda, e o tempo de reinício também é cobrado. Não ocorrem interrupções enquanto a instância substituta inicia, e o tempo real esperado até a conclusão é

   $$\mathbb{E}[T_{\textrm{wall}}] = \left(e^{T/M} - 1\right)(M + R).$$

   O item :exref:`ex_hosted-notebooks-checkpoint-interval`b da :numref:`sec_hosted_notebooks` deduz a fórmula correspondente para uma restauração sujeita também a interrupções. Nesse caso, o fator $M + R$ torna-se $M e^{R/M}$.
    1. Para $T = 8$ h, $R = 0.25$ h e $q = 0.5$, calcule o custo esperado em spot como fração do custo sob demanda para $M = 24$, $8$ e $4$ h.
    1. Suponha $R \ll M$ e $q = 0.5$. Mostre que a capacidade spot é mais barata em esperança exatamente quando $T$ está abaixo de um múltiplo fixo de $M$, e calcule esse múltiplo.
    1. Agora suponha que a tarefa grave um checkpoint a cada $\tau = \sqrt{2 \delta
       M}$ horas de computação, o intervalo de :citet:`Young.1974` do item :exref:`ex_hosted-notebooks-checkpoint-interval`a, em que cada gravação leva $\delta$ horas. Uma interrupção perde apenas o trabalho desde o último checkpoint. Aplique a fórmula de $\mathbb{E}[T_{\textrm{wall}}]$ a um segmento de duração $\tau + \delta$ e encontre o maior $q$ para o qual a capacidade spot é mais barata em esperança quando $\delta = 2$ min, $R = 0.25$ h e $M = 24$, $8$, $4$, $2$ e $1$ h.
   :exlabel:`ex_cloud-instances-spot-restart`

<!--en:6f2f5d3a-->
[Discussões](https://d2l.discourse.group/t/36843)

<!--en:f2f65b97-->
Computação em Nuvem: Categorias de Aluguel de GPU, Custo por Resultado Concluído e Resiliência Spot<br>**hiperscaladores vs. especialistas vs. marketplaces · custo por resultado · NVLink vs. PCIe · retomadas em spot · taxas de saída · VMs descartáveis**

<!--en:de0a669e-->
::: {.slide title="Quando um Projeto Supera Ambientes Locais e Hospedados"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:734e2594-->
- **Três barreiras que forçam o aluguel em nuvem:** (1) o treinamento excede sessões/cotas hospedadas de 12 horas; (2) ajustes finos completos ou contextos longos exigem $80\text{--}96\text{ GB}$ de HBM; (3) o escalamento multi-GPU exige NVLink de $450\text{--}900\text{ GB/s}$.

<!--en:e804ab1e-->
- **Duas regras duradouras na nuvem:** selecione instâncias pelo **custo total por resultado concluído** (nunca apenas pelo preço anunciado por hora) e trate toda VM alugada como **descartável**.

<!--en:d723510d-->
::: {.slide title="Três Categorias de Provedores de Aceleradores em Nuvem"}

<!--en:e2ad9d75-->
[O Mercado de Aluguel]{.kicker}

<!--en:dd8c7c00-->
Os provedores de aluguel de GPU diferem menos no silício em si do que nos serviços gerenciados ao redor, na dispersão de preços e na fronteira de confiança operacional:

<!--en:e8ac7f97-->
- **Hiperscaladores (AWS, GCP, Azure):** nuvem corporativa completa (IAM, VPCs, conformidade, armazenamento gerenciado, TPUs da GCP a $\sim\$1.20/\text{hr}$ para v5e); maiores preços de GPU sob demanda e aprovações de cota.

<!--en:b59ef5fb-->
- **Especialistas em GPU (Lambda, Nebius, Voltage Park, CoreWeave):** interconexão multi-GPU rápida e imagens de ML prontas com ativação imediata ($\sim\$2\text{--}6/\text{hr}$ por H100).

<!--en:6c93e948-->
- **Marketplaces (Vast.ai, RunPod):** agregam hosts de datacenters e da comunidade, incluindo RTX 4090 de consumo ($\sim\$0.30\text{--}0.89/\text{hr}$) e H100 a partir de $\sim\$1.80/\text{hr}$.

<!--en:10c7c72f-->
::: {.slide title="Fronteiras de Confiança, Conformidade e Isolamento de Host"}

<!--en:601ce421-->
[Arquitetura de Segurança]{.kicker}

<!--en:7ecdfc55-->
- **Hosts comunitários em marketplaces:** operadores terceirizados possuem acesso físico e root ao hipervisor; criptografia de disco não oculta chaves ou pesos que precisam ficar em texto aberto na RAM/VRAM durante a execução.

<!--en:a6d9c34a-->
- **Datacenters verificados e hiperscaladores:** use camadas verificadas e tokens de escopo restrito e curta duração para pesos proprietários, e exija um **BAA** jurídico assinado (além de controles de VPC/KMS) antes de enviar dados regulados (HIPAA).

<!--en:0373268b-->
::: {.slide title="Panorama Datado de Preços de GPU sob Demanda (Nov 2026)"}

<!--en:bfe6f3da-->
[Dispersão de Mercado]{.kicker}

<!--en:fb0600b7-->
- **Dispersão de preços de $3\times\text{--}5\times$ para o mesmo silício:** uma H100 de 80 GB custa $\$1.80\text{--}3.99/\text{hr}$ em marketplaces, $\$1.99\text{--}4.50/\text{hr}$ em especialistas em GPU e $\$6.88\text{--}11.00/\text{hr}$ em hiperscaladores.

<!--en:241a3eaf-->
- **Faixa de entrada de 24 GB:** placas RTX 4090 em marketplaces ($\$0.30\text{--}0.89/\text{hr}$) e L4 em hiperscaladores ($\$0.71\text{--}0.80/\text{hr}$) cobrem ajuste fino e avaliação em uma única GPU com custo mínimo de fatura.

<!--en:e379b70b-->
::: {.slide title="Por Que Interconexões Multi-GPU Não Têm Preço Linear"}

<!--en:0090f05f-->
[Aritmética de Interconexão]{.kicker}

<!--en:62986f88-->
- **NVLink ($450\text{ GB/s}$) vs. PCIe 5.0 ($64\text{ GB/s}$) em $8\times\text{H100}$:** com $395.6\text{ TFLOP/s}$ sustentados, a comunicação iguala a computação em $b_{\text{balance}} \approx 513$ tok/GPU no NVLink contra $3{,}606$ tok/GPU no PCIe ($W = 8$).

<!--en:a0b439f4-->
- **Impacto em $b = 4{,}096$ tok/GPU:** o NVLink adiciona apenas $\sim 13\%$ de sobrecarga, enquanto o PCIe adiciona **$88\%$ de sobrecarga**, a menos que seja amortizado por acumulação de gradiente.

<!--en:5101a0ef-->
::: {.slide title="Custo Total por Resultado Concluído vs. Preço por Hora"}

<!--en:1bd8ba3a-->
[Economia de Experimentos]{.kicker}

<!--en:448750b8-->
- **Fatura direta da nuvem:** inclui tempo real de execução $T_{\text{wall}}$, horas de configuração $T_{\text{setup}}$, armazenamento persistente $C_{\text{store}}$ (cobrado mesmo com a instância parada) e saída de dados $C_{\text{egress}}$.

<!--en:99a068aa-->
- **Tempo de engenharia ($p_{\text{eng}}$):** rodadas de configuração/depuração somadas à fração de atenção durante a espera $f \cdot T_{\text{wall}}$ frequentemente superam a fatura bruta da GPU.

<!--en:58f05932-->
::: {.slide title="Modelando o Custo de Experimentos entre Categorias de GPU" layout="tight"}

<!--en:0553b36a-->
[Modelo de Custo Executável]{.kicker}

<!--en:0a3ed353-->
Compare uma RTX 4090 de marketplace ($\$0.40/\text{hr}$), uma A100 80 GB ($\$1.20/\text{hr}$) e uma H100 ($\$2.50/\text{hr}$) em uma tarefa que leva 8 horas na 4090:

<!--en:f724decc-->
- **Apenas a fatura:** a 4090 vence ($\$5.40$ vs. $\$8.60$ e $\$9.92$) porque seu preço por hora $6.25\times$ menor supera a aceleração de $3\times$ da H100.

<!--en:ff31fbf0-->
- **Com 0.5 h de configuração a $\$60/\text{hr}$:** os custos totais convergem para **$\$35.40$ vs. $\$38.60$ vs. $\$39.92$** — um custo fixo de configuração desloca as três igualmente, deixando a diferença abaixo de $\$5$.

<!--en:7b5ccff9-->
::: {.slide title="Modelando o Custo de Experimentos entre Categorias de GPU (Código)" layout="tight"}

<!--en:0553b36a-2-->
[Modelo de Custo Executável]{.kicker}

<!--en:4cb1c5cb-->
::: {.slide title="Quando uma GPU Mais Cara Sai Mais Barata no Total"}

<!--en:304bac5c-->
[Análise de Ponto de Equilíbrio]{.kicker}

<!--en:7ed72f16-->
- **1. Uma rodada extra de depuração de 30 min ($\$30+$):** eleva uma execução de 8 horas na RTX 4090 de $\$35.40$ para mais de $\$65$, tornando a H100 de 2.67 horas ($\$39.92$) muito mais barata.

<!--en:8d7bb770-->
- **2. O limiar de 7 minutos de atenção ($f \approx 1.4\%$):** como a H100 economiza $5.33\text{ hours}$ de tempo real por apenas $\$4.52$ a mais na fatura, se aguardar a execução de 8 horas consumir ao menos **$6.8\text{ minutes}$** de atenção de engenharia a $\$60/\text{hr}$, a H100 vence.

<!--en:5e0c7e77-->
::: {.slide title="Economia da Capacidade Spot e Interrompível"}

<!--en:125427aa-->
[Computação Preemptiva]{.kicker}

<!--en:62cdd198-->
- **Explosão exponencial sem checkpoints:** se uma execução de $8\text{ h}$ recomeçar do zero após interrupções de Poisson ($M = 4\text{ h}$, $R = 0.25\text{ h}$), o tempo real esperado atinge $27.2\text{ h}$ — custando **$1.70\times$ mais** que sob demanda mesmo com $50\%$ de desconto spot.

<!--en:99e13f47-->
- **Nunca execute tarefas sem checkpoints nem sessões interativas ao vivo em VMs spot.**

<!--en:e23b326e-->
::: {.slide title="Como o Checkpointing Torna a Capacidade Spot Vantajosa"}

<!--en:1616a06c-->
[Execuções Spot Resilientes]{.kicker}

<!--en:2821b1ff-->
Quando um script de treinamento salva um checkpoint durável de duração $\delta$ a cada $\tau^* = \sqrt{2\delta M}$ horas, cada interrupção perde no máximo $\tau^*$ de progresso em vez de toda a execução:

<!--en:f9c3bf53-->
- **Esperança do tempo real por segmento:** cada segmento de duração $\tau^* + \delta$ termina em tempo real esperado:
  $$\mathbb{E}[T_{\text{seg}}] = \left(e^{(\tau^* + \delta)/M} - 1\right)(M + R)$$

<!--en:b419726d-->
- Como $(\tau^* + \delta) / M \ll 1$, a explosão exponencial desaparece ($e^x - 1 \approx x + x^2/2$).

<!--en:ee9f3aaf-->
- **Impacto concreto ($T = 8\text{ h}$, $\delta = 2\text{ min}$, $R = 15\text{ min}$):**
  - Mesmo quando interrupções ocorrem em média a cada $M = 4\text{ hours}$, salvar checkpoints a cada $\tau^* \approx 31\text{ minutes}$ mantém a sobrecarga total pequena o bastante para que instâncias spot continuem mais baratas que sob demanda para qualquer razão de preço $q \lesssim 0.80$.

<!--en:3159c391-->
::: {.slide title="A Conta Oculta: Saída de Dados e Armazenamento Ocioso"}

<!--en:ec6c7757-->
[Custos de Armazenamento e Rede]{.kicker}

<!--en:e51e2639-->
- **O susto das taxas de saída ($\sim\$0.09/\text{GB}$):** baixar um checkpoint de $140\text{ GB}$ uma vez por dia durante 30 dias ($4.2\text{ TB}$) custa **$\approx\$370$ em taxas de saída** — mais do que alugar uma RTX 4090 de marketplace 24/7 pelo mês inteiro.

<!--en:6682e559-->
- **Três regras defensivas:** mantenha computação e armazenamento de objetos na mesma região de nuvem, use armazenamento sem taxa de saída (por exemplo, R2 / RunPod) para fluxos entre nuvens e exclua imediatamente volumes NVMe desanexados.

<!--en:95fc5039-->
::: {.slide title="Verificação no Primeiro Minuto e Teste de Fumaça"}

<!--en:7012bfd8-->
[Preparação da Instância]{.kicker}

<!--en:b73e2bc2-->
- **Verificação de inicialização e shell:** inicie dentro de `tmux new -s train`, execute `nvidia-smi` e `df -h` e verifique a visibilidade do CUDA no framework antes de iniciar tarefas longas.

<!--en:e6f83c1b-->
- **Teste de fumaça automatizado de 60 segundos:** verifique (1) VRAM livre na GPU, (2) ponto de montagem gravável para checkpoints (detecta discos somente leitura antes da hora 1), (3) 1 passo direto/reverso + ida e volta bit a bit do checkpoint e (4) lotes/s do carregador de dados $>$ passos/s da GPU.

<!--en:e96e2fdf-->
::: {.slide title="Computação Descartável, Artefatos Duráveis"}

<!--en:9ff61899-->
[Ciclo de Vida Operacional]{.kicker}

<!--en:d0c050b9-->
Separe o ciclo de vida da sua pesquisa do ciclo de vida de qualquer máquina virtual individual:

<!--en:bce3864c-->
- **Provisionar e clonar:** inicialize a partir de uma imagem padrão de aprendizado profundo, conecte-se via túnel SSH e execute `git clone` do seu repositório.

<!--en:2546d4b7-->
- **Sincronizar checkpoints fora da máquina:** envie periodicamente checkpoints e logs para armazenamento durável de objetos (S3, GCS, R2), de modo que perder a VM custe no máximo um intervalo de checkpoint.

<!--en:c36f99b1-->
- **Desmontagem e salvaguardas:** exclua a VM, discos temporários, snapshots e IPs reservados imediatamente após concluir. Configure um **alerta de cobrança** no primeiro dia e mantenha **cotas de GPU da conta** enxutas para que uma chave de API vazada não possa iniciar 100 GPUs durante a noite.

<!--en:06f5b97a-->
::: {.slide title="Teste de Conceitos: Economia e Confiabilidade na Nuvem"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:cd25949f-->
Teste seu raciocínio sobre sistemas em nuvem nestes três problemas:

<!--en:73127adc-->
1. No perfilamento de memória do ajuste fino do BERT em diferentes tamanhos de lote, o pico de memória ativa segue $M(B) = 1.8\text{ GiB} + 0.15\text{ GiB} \cdot B$, enquanto o pool reservado do alocador em cache é $10\%$ maior. O que representa o intercepto de $1.8\text{ GiB}$, e qual métrica de memória determina se a execução sofrerá falta de memória (OOM) em uma placa de 24 GB?

<!--en:11def560-->
2. Sem um teste de fumaça prévio, quando um diretório de checkpoints somente leitura (`/mnt/ckpt`) viria à tona durante um treinamento de 8 horas que salva a cada hora? E quanto a um disco de rede lento que entrega 2 lotes/s a uma GPU capaz de 10 passos/s?

<!--en:bb8a30fa-->
3. Excluindo o tempo de engenharia, de qual `relative_speed` a H100 ($\$2.50/\text{hr}$) precisaria em `#cloud-instances-cost-model` para empatar com a RTX 4090 ($\$0.40/\text{hr}$) considerando apenas a fatura da nuvem?

<!--en:7babdaf6-->
::: {.slide title="Teste de Conceitos: Economia e Confiabilidade na Nuvem (cont.)"}

<!--en:929b7671-2-->
[Verifique Seu Entendimento]{.kicker}

<!--en:557b98b6-->
**Respostas:**

<!--en:7b95968f-->
1. O **intercepto de $1.8\text{ GiB}$** é a memória independente do lote (parâmetros, gradientes, estados do otimizador e contexto CUDA). A **memória reservada pelo alocador / pico alocado frente à VRAM física** decide a ocorrência de OOM.

<!--en:45812d13-->
2. O diretório somente leitura falha **após 1 hora de execução**, no primeiro salvamento (desperdiçando uma hora de computação). O carregador de dados lento **nunca gera erro** — ele subutiliza silenciosamente a GPU a $20\%$ de ocupação por $5\times$ o custo.

<!--en:068a3a0f-->
3. Igualar a fatura de $\$5.40$ da 4090 ($\$3.40$ de computação na GPU após $\$2.00$ de armazenamento/saída) exige $(8.0 / s + 0.5) \times 2.50 = 3.40$ $\implies$ $8.0 / s = 0.86$ $\implies$ **`relative_speed` $\approx 9.3\times$**.

<!--en:7b4c9b7d-->
::: {.slide title="Resumo: Engenharia de Aceleradores em Nuvem"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:42251f8e-->
| Área de decisão | Abordagem ingênua | Prática de engenharia de sistemas |

<!--en:ad38497f-->
| **Seleção da categoria de provedor** | Escolher sempre a menor oferta em $\$/\text{hr}$ | Alinhar a categoria à fronteira de confiança: marketplaces para dados públicos, especialistas/hiperscaladores para dados privados/regulados |

<!--en:5bfd6b42-->
| **Seleção de nó multi-GPU** | Alugar $8\times\text{H100}$ em PCIe pelo mesmo preço de NVLink | Verificar a largura de banda da interconexão ($450\text{ GB/s}$ NVLink vs. $64\text{ GB/s}$ PCIe) frente ao lote de tokens por passo $b$ |

<!--en:15399a0b-->
| **Comparação de custos** | Comparar o preço de aluguel por hora da GPU $p_{\text{gpu}}$ | Comparar o **custo por resultado concluído**, incluindo tempo real, rodadas de configuração/depuração, armazenamento, saída de dados e tempo de engenharia |

<!--en:2db76214-->
| **VMs spot / interrompíveis** | Executar tarefas longas ou sessões interativas sem checkpoints | Usar spot apenas com checkpointing automatizado ($\tau^* = \sqrt{2\delta M}$) e scripts de restauração testados |

<!--en:73eb592a-->
| **Transferências de dados e checkpoints** | Baixar repetidamente checkpoints de 100+ GB entre nuvens | Manter computação e armazenamento na mesma região ou usar provedores sem taxa de saída |

<!--en:ca8e9552-->
| **Ciclo de vida da instância** | Guardar código e checkpoints apenas no disco local da VM | Tratar VMs como descartáveis: Git para código, `tmux` + teste de fumaça na inicialização, sincronização com armazenamento de objetos e exclusão de todos os recursos |
