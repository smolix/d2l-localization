<!--en:8fb4d2dc-->
# Ferramentas para Aprendizado Profundo

<!--en:52543bfb-->
A maioria dos leitores executa inicialmente o código deste livro em um laptop ou em uma aba do navegador: abre um notebook, executa as células, altera a taxa de aprendizado e as executa novamente. Cedo ou tarde algo deixa de caber. Um modelo exige mais memória do que o laptop possui, um treinamento levaria uma semana ou um modelo aberto de linguagem baixado para um projeto de fim de semana escreve três palavras por segundo. Cada situação parece uma dúvida sobre qual produto escolher. Por baixo delas, porém, repetem-se sempre as mesmas poucas perguntas: a tarefa cabe na memória, o que limita sua velocidade e quanto custará um resultado concluído?

<!--en:35dc7d83-->
Os produtos mudam em questão de meses, mas as respostas se apoiam em poucas regras bem mais duradouras. A memória decide o que consegue executar; por isso conferimos se a tarefa cabe antes de tentar torná-la mais rápida. Quando um modelo de linguagem gera texto, ele lê da memória uma vez, a cada novo token, todos os pesos que utiliza; logo, a largura de banda de memória define a velocidade de geração. A máquina mais barata por hora não produz o experimento mais barato se executar a tarefa mais devagar ou falhar no meio do caminho; por isso comparamos o custo por resultado concluído. E um resultado que não pode ser reexecutado a partir do que foi registrado não pode ser verificado nem estendido; assim, a reprodutibilidade pertence ao fluxo de trabalho desde a primeira célula. No :numref:`chap_performance`, um programa era limitado por sua aritmética, por sua largura de banda de memória ou pela sobrecarga de despachar operações. Estas regras aplicam aquele mesmo modelo às decisões sobre o que executar, alugar, comprar e implantar.

<!--en:f8af5c3c-->
O capítulo avança de um único notebook interativo até o treinamento em múltiplas máquinas e o serviço em produção. Começamos por onde o código é executado no dia a dia: gerenciar o estado do kernel Jupyter e ambientes locais com `uv` para que os resultados não dependam de um histórico oculto de execução (:numref:`sec_interactive_development`), executar notebooks sem nenhuma configuração local no Colab e no Kaggle (:numref:`sec_hosted_notebooks`) e precificar aceleradores alugados em nuvem pelo custo total de um resultado concluído (:numref:`sec_cloud_instances`). Em seguida, passamos ao hardware e aos artefatos externos: escolher o que comprar com base em limites de capacidade de memória, largura de banda e computação (:numref:`sec_hardware_buyers`) e descobrir, avaliar, fixar versões e verificar licenças de modelos pré-treinados e conjuntos de dados em repositórios públicos (:numref:`sec_software_ecosystem`). Por fim, escalamos entre múltiplas máquinas e colaboradores, particionando o treinamento entre vários aceleradores (:numref:`sec_training_systems`), atendendo usuários concorrentes sob metas de latência (:numref:`sec_model_serving`) e vendo como este próprio livro é construído e mantido a partir de arquivos Markdown de fonte única (:numref:`sec_developers_guide`).

<!--en:7da7f1cb-->
Preços, nomes de produtos, cotas e versões de bibliotecas mudam rapidamente. As seções que citam esses números informam a data de cada levantamento; confira os valores vigentes antes de usá-los.

<!--en:604fe18a-->
Os documentos gerados de utilitários e da API `d2l` permanecem disponíveis como páginas HTML pesquisáveis de referência. Eles não fazem parte da sequência didática nem da edição em PDF.

<!--en:5dd576ec-->
## Recursos e Leitura Complementar {.unnumbered}

<!--en:71077584-->
Os recursos abaixo acompanham as seções deste capítulo, do trabalho em uma única máquina ao treinamento e serviço em larga escala. Todos estão disponíveis gratuitamente on-line.

<!--en:1a925603-->
**Sistemas e escalamento**

<!--en:3474c6d3-->
- [How to Scale Your Model — Austin et al., Google DeepMind (2025)](https://jax-ml.github.io/scaling-book/): livro on-line sobre prever o desempenho antes de medi-lo, cobrindo rooflines, anatomia de TPUs e GPUs, paralelismo e aritmética de inferência calculada com números concretos para a :numref:`sec_hardware_buyers`, a :numref:`sec_training_systems` e a :numref:`sec_model_serving`.

<!--en:783b25e3-->
- [The Ultra-Scale Playbook — Hugging Face (2025)](https://huggingface.co/spaces/nanotron/ultrascale-playbook): guia de treinamento em clusters de GPUs baseado em mais de 4000 execuções medidas em até 512 GPUs; aprofunda a :numref:`sec_training_systems` com orçamentos detalhados de memória e contrapartidas de paralelismo.

<!--en:1cb373fe-->
- [Stanford CS336: Language Modeling from Scratch](https://cs336.stanford.edu/): aulas no YouTube e trabalhos práticos no GitHub que constroem um modelo de linguagem de ponta a ponta, da tokenização ao treinamento distribuído e à inferência; um excelente complemento prático para a :numref:`sec_training_systems` e a :numref:`sec_model_serving`.

<!--en:98115f0f-->
- [GPU MODE lectures](https://github.com/gpu-mode/lectures): vídeos, slides e notebooks que vão dos fundamentos de CUDA até FlashAttention e quantização, voltados para quem deseja escrever os kernels cujos limites a :numref:`sec_hardware_buyers` estima.

<!--en:38908ea7-->
**Raciocínio de desempenho**

<!--en:a4fc976e-->
- [Making Deep Learning Go Brrrr From First Principles — Horace He (2022)](https://horace.io/brrr_intro.html): ensaio conciso que divide o tempo de um programa em computação, largura de banda de memória e sobrecarga, a mesma divisão por trás da :numref:`sec_hardware_buyers`.

<!--en:46a39da1-->
- [Transformer Inference Arithmetic — kipply (2022)](https://kipp.ly/p/transformer-inference-arithmetic): tamanhos de cache KV e o limite de largura de banda da decodificação calculados à mão, fundamentando as estimativas da :numref:`sec_hardware_buyers` e da :numref:`sec_model_serving`.

<!--en:c18a5abb-->
- [Accelerating Generative AI with PyTorch II: GPT, Fast — PyTorch team (2023)](https://pytorch.org/blog/accelerating-generative-ai-2/): acompanhado pelo código [gpt-fast](https://github.com/meta-pytorch/gpt-fast); uma aceleração de inferência de quase 10× construída passo a passo em menos de 1000 linhas de PyTorch, usando compilação, quantização, decodificação especulativa e paralelismo de tensores.

<!--en:e6855df9-->
- [Which GPU for Deep Learning? — Tim Dettmers (2023)](https://timdettmers.com/2023/01/30/which-gpu-for-deep-learning/): atualizado pela última vez em janeiro de 2023, de modo que os exemplos de hardware estão datados, mas seu método para escolher uma GPU a partir da carga de trabalho complementa a :numref:`sec_hardware_buyers`.

<!--en:5d8b025f-->
**Artigos de revisão**

<!--en:5f8b0eff-->
- [A Survey on Efficient Inference for Large Language Models — Zhou et al. (2024)](https://arxiv.org/abs/2404.14294): taxonomia de otimizações de inferência nos níveis de dados, modelo e sistema, com experimentos comparativos em métodos representativos; leitura de apoio para a :numref:`sec_model_serving`.

<!--en:774f6e59-->
- [A Survey on Large Language Model Acceleration Based on KV Cache Management — Li et al. (2024)](https://arxiv.org/abs/2412.19442): métodos para armazenar, comprimir e descartar entradas do cache KV introduzido na :numref:`sec_model_serving`, acompanhados de uma lista selecionada de artigos.

<!--en:eeeb051a-->
**Mantendo-se atualizado**

<!--en:bd3915f4-->
- [r/LocalLLaMA](https://www.reddit.com/r/LocalLLaMA/) e as [llama.cpp discussions](https://github.com/ggml-org/llama.cpp/discussions): relatos de lançamentos, resultados de quantização, medições em hardware e tentativas de reprodução; a :numref:`sec_software_ecosystem` descreve como avaliar criticamente essas fontes.

<!--en:0b9f61a6-->
- [Pro Git — Chacon and Straub](https://git-scm.com/book/en/v2): livro gratuito cujos capítulos 1–3 e 6 cobrem o fluxo de trabalho com Git e pull requests pressuposto na :numref:`sec_developers_guide`.

<!--en:e76fff19-->
Ferramentas para Aprendizado Profundo: De Notebooks Locais a Clusters Distribuídos e Serviço em Produção<br>**kernels reprodutíveis · ambientes hospedados · economia na nuvem · rooflines de hardware · artefatos de pesos abertos · treinamento distribuído · motores de inferência**

<!--en:c169e67c-->
::: {.slide title="Quatro Perguntas de Sistemas por Trás de Toda Escolha de Ferramenta"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:6a02baab-->
- **1. Cabe na memória?** O treinamento mantém parâmetros, gradientes, momentos do otimizador ($16N$) e ativações na VRAM; falta de memória (OOM) interrompe a execução antes que FLOP/s importe.

<!--en:d07db932-->
- **2. O que limita a vazão?** Treinamento e prefill do prompt são limitados por computação, enquanto a decodificação autorregressiva com lote 1 é limitada pela largura de banda de memória.

<!--en:63b97272-->
- **3. Custo e reprodutibilidade:** otimize o custo total por resultado concluído (incluindo configuração, saída de dados e recuperação em spot) e trave ambientes e SHAs desde a primeira célula.

<!--en:517c847d-->
::: {.slide title="Três Equações Fundamentais para Dimensionamento de Sistemas"}

<!--en:b2d9898b-->
[Regras Quantitativas]{.kicker}

<!--en:7fd2b1d8-->
- **Estado e computação de treinamento (§{sec_hosted_notebooks}, §{sec_hardware_buyers}, §{sec_training_systems}):** o Adam em precisão mista usa $16\text{ B/param}$ e $C \approx 6ND\text{ FLOPs}$ ao longo de $N$ parâmetros e $D$ tokens.

<!--en:50b9507a-->
- **Decodificação e intervalos de checkpoint (§{sec_hosted_notebooks}–§{num:sec_model_serving}):** a decodificação com lote 1 transfere $B_w + B_{\text{kv}}$ à largura de banda $\beta$, e a lei de Young salva checkpoints a cada $\tau^* = \sqrt{2\delta M}$.

<!--en:d694597f-->
::: {.slide title="Roteiro do Capítulo §{num:chap_appendix_tools}: Do Laptop à Produção"}

<!--en:00be04d1-->
[Arquitetura do Capítulo]{.kicker}

<!--en:ad3d532b-->
- **§{sec_interactive_development}–§{num:sec_cloud_instances} Notebooks, VMs hospedadas e nuvem:** disciplina de estado do kernel, arquivos de trava do `uv`, persistência no Colab/Kaggle e custo em nuvem por resultado concluído.

<!--en:46b2f579-->
- **§{sec_hardware_buyers}–§{num:sec_software_ecosystem} Hardware e ecossistema:** rooflines de capacidade vs. largura de banda, memória unificada para MoE, resolução estatística do Elo na Arena e fixação de `safetensors`/SHA.

<!--en:931e7f99-->
- **§{sec_training_systems}–§{num:sec_utils} Escalamento, serviço e estrutura interna do D2L:** DDP/FSDP2, paralelismo 3D, agrupamento contínuo em lotes, PagedAttention e o build de fonte única do D2L.

<!--en:8142e7ce-->
::: {.slide title="Benchmarks Concretos Resolvidos ao Longo do Capítulo"}

<!--en:05adf916-->
[Fio Condutor Pedagógico]{.kicker}

<!--en:06cebc8a-->
- **Ambientes reprodutíveis e economia (§{sec_interactive_development}–§{num:sec_cloud_instances}):** `uv pip sync`, impressões digitais de ambiente e modelos de custo em nuvem incluindo tempo de engenharia em 4090 / A100 / H100.

<!--en:f26e36ed-->
- **Dimensionamento e verificação (§{sec_hardware_buyers}–§{num:sec_software_ecosystem}):** estado de treinamento de 7B ($78\text{ GiB}$ completo vs. $\sim 4\text{ GiB}$ com QLoRA), limites de decodificação, erro padrão de Bradley–Terry ($347/\sqrt{v}$) e manifestos congelados.

<!--en:e6bc6299-->
- **Treinamento distribuído, serviço e o build (§{sec_training_systems}–§{num:sec_developers_guide}):** FSDP2 em 8 GPUs ($22\text{ GiB}$ vs. $95\text{ GiB}$ no DDP), simuladores de agrupamento contínuo em lotes e hash de saída por prefixo.

<!--en:5ec7fbd8-->
::: {.slide title="Como Navegar por Este Capítulo e Manter-se Atualizado"}

<!--en:123f19cf-->
[Guia de Estudo]{.kicker}

<!--en:33b7fe08-->
- **Configuração imediata (§{sec_interactive_development}–§{num:sec_hosted_notebooks}):** comece por aqui para executar os notebooks do livro localmente com `uv` ou no Colab e no Kaggle sem perder trabalho em sessões efêmeras.

<!--en:50ebd20b-->
- **Decisões de infraestrutura (§{sec_cloud_instances}–§{num:sec_software_ecosystem}):** leia estas seções antes de alugar GPUs na nuvem, montar uma estação de trabalho ou adotar um checkpoint de pesos abertos do Hugging Face.

<!--en:ecb18b1a-->
- **Escalamento e contribuição (§{sec_training_systems}–§{num:sec_utils}):** estude da §{sec_training_systems} à Seção §{num:sec_model_serving} em conjunto com o Capítulo §{num:chap_performance} (*Desempenho Computacional*) para treinamento multi-GPU e serviço de LLMs, a §{sec_developers_guide} para contribuir com o D2L e a §{sec_utils} para os utilitários de `d2l`.

<!--en:c10e68dc-->
- **Referências complementares:** acompanhe este capítulo com *How to Scale Your Model* (DeepMind), *Ultra-Scale Playbook* (Hugging Face) e o curso Stanford CS336.

<!--en:05480b67-->
**A seguir (§{sec_interactive_development} Notebooks):** como funciona o modelo de execução do kernel Jupyter, por que o estado oculto quebra a reprodutibilidade e como configurar ambientes locais determinísticos com `uv`.
