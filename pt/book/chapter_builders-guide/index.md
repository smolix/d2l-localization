<!--en:f5b9081b-->
# Computação

<!--en:d5436961-->
Até aqui, confiamos nos frameworks para gerenciar nos bastidores a construção de modelos, os parâmetros, a inicialização e a execução em dispositivos. Passar de protótipos didáticos a sistemas em escala de produção exige abrir essa caixa-preta. Treinar um modelo de linguagem de 8 bilhões de parâmetros em ponto flutuante de 32 bits com Adam exige 128 GB para estado de parâmetros, gradientes e otimizador antes mesmo de armazenar uma única ativação, e roda em milhares de GPUs onde falhas de hardware interrompem o treinamento a cada poucas horas. Nessa escala, compreender como os frameworks representam, inicializam, processam e persistem modelos é essencial.

<!--en:6ddf6de1-->
Tudo neste capítulo apoia-se em uma estrutura de dados central: uma rede neural é uma *árvore de módulos* cujas folhas guardam seu *estado* (tanto parâmetros treináveis quanto buffers fixos), cada qual endereçada por seu caminho a partir da raiz. A primeira metade do capítulo desenvolve essa abstração estrutural e mostra como as operações do framework a percorrem. Começamos com hierarquias de módulos, registro em contêineres, conexões residuais de atalho, inferência preguiçosa de formas e construtores orientados por configuração (:numref:`sec_model_construction`); em seguida, abrimos a árvore de estado para separar parâmetros treináveis de buffers não treináveis, deduzir o piso de memória de 16 bytes por parâmetro do treinamento com Adam em fp32, contar parâmetros sem alocar armazenamento e compartilhar ou congelar pesos (:numref:`sec_parameters`). Depois, passamos de regras de variância por camada para a inicialização em toda a árvore e em redes residuais, mostrando por que ramos residuais sem escalonamento amplificam a variância das ativações como $(1 + g^2)^N$ e como o escalonamento por $1/\sqrt{N}$ ou projeções de saída nulas estabilizam pilhas profundas (:numref:`sec_init_param`), antes de estender o framework com camadas sem estado, camadas parametrizadas (`RMSNorm`), camadas com buffers fixos (`RandomFeatures`) e regras reversas personalizadas via estimador direto (:numref:`sec_custom_layer`).

<!--en:9959aaf9-->
A segunda metade passa da estrutura do modelo para representação numérica, persistência, execução em hardware e diagnóstico. Comparamos fp32, fp16 e bf16, explicando por que pesos de 16 bits descartam pequenas atualizações por arredondamento e como o treinamento em precisão mista combina pesos mestres em fp32 com computação de 16 bits e escalonamento de perda em fp16 (:numref:`sec_numerics`). Em seguida, contrastamos arquivos inseguros `pickle` com arquivos `safetensors` livres de código executável, construímos checkpoints atômicos de treinamento em cinco partes que retomam a execução bit a bit e auditamos chaves ausentes ou inesperadas ao carregar redes pré-treinadas (:numref:`sec_read_write`). Por fim, posicionamos tensores e modelos em GPUs, cronometramos filas de comandos assíncronas com precisão, dissecamos a memória da GPU ao lado do checkpointing de ativações em $O(\sqrt{K})$ (:numref:`sec_use_gpu`) e combinamos controle de sementes pseudoaleatórias e determinismo em GPU com hooks (ganchos de execução) não invasivos de passagem direta e reversa (:numref:`sec_repro`).

<!--en:5dd576ec-->
## Recursos e Leitura Complementar {.unnumbered}

<!--en:a64691d2-->
Os recursos abaixo acompanham as seções deste capítulo; cada item indica a seção correspondente. Todos estão disponíveis gratuitamente online, exceto onde indicado.

<!--en:f3e47eb0-->
**Livros**

<!--en:d3974bde-->
- [Deep Learning with PyTorch (Stevens, Antiga & Viehmann)](https://web.archive.org/web/20211012030609/https://pytorch.org/assets/deep-learning/Deep-Learning-with-PyTorch.pdf): PDF gratuito da equipe do PyTorch (cópia arquivada); a Parte 1 aborda tensores, armazenamento, diferenciação automática e `nn.Module` no mesmo nível da :numref:`sec_model_construction` e da :numref:`sec_parameters`.

<!--en:d790fd9e-->
- [Machine Learning Systems (Vijay Janapa Reddi)](https://mlsysbook.ai/): gratuito online; apresenta a visão de sistemas ao redor deste capítulo, cobrindo frameworks, pipelines de dados, infraestrutura de treinamento e implantação eficiente (:numref:`sec_use_gpu`, :numref:`sec_repro`).

<!--en:51311a3d-->
**Cursos e videoaulas**

<!--en:c7ced7f4-->
- [CMU 10-414/714: Deep Learning Systems (Chen & Kolter)](https://dlsyscourse.org/): aulas e listas gratuitas nas quais os estudantes constroem “needle”, um framework em miniatura com diferenciação automática, módulos, inicialização e suporte a GPU (:numref:`sec_model_construction`, :numref:`sec_init_param`, :numref:`sec_use_gpu`).

<!--en:7dee2f99-->
- [Neural Networks: Zero to Hero (Andrej Karpathy)](https://karpathy.ai/zero-to-hero.html): série gratuita de vídeos que constrói diferenciação automática, módulos e laços de treinamento do zero em Python puro (:numref:`sec_model_construction`, :numref:`sec_custom_layer`).

<!--en:b066c45d-->
- [fast.ai Part 2: Deep Learning Foundations (Howard et al.)](https://course.fast.ai/Lessons/part2.html): curso gratuito que reconstrói um framework de treinamento de baixo para cima a partir de operações sobre tensores, incluindo módulos, inicialização e precisão mista (:numref:`sec_model_construction`, :numref:`sec_init_param`, :numref:`sec_numerics`).

<!--en:b24c3731-->
**Tutoriais, notas e materiais interativos**

<!--en:84cbfaef-->
- [PyTorch internals (Edward Yang)](http://blog.ezyang.com/2019/05/pytorch-internals/): um roteiro guiado por tensores, strides, despacho e diferenciação automática dentro do PyTorch, um nível abaixo da :numref:`sec_model_construction`.

<!--en:565210e5-->
- [JAX: The Sharp Bits](https://docs.jax.dev/en/latest/notebooks/Common_Gotchas_in_JAX.html): funções puras, chaves PRNG explícitas e restrições do JIT, destilando o projeto funcional por trás do JAX em uma lista de armadilhas práticas (:numref:`sec_parameters`, :numref:`sec_repro`).

<!--en:599e8531-->
- [Train With Mixed Precision (NVIDIA)](https://docs.nvidia.com/deeplearning/performance/mixed-precision-training/index.html): o guia oficial sobre aritmética fp16/bf16 e escalonamento de perda que a :numref:`sec_numerics` sintetiza.

<!--en:57c07d87-->
- [What Every Computer Scientist Should Know About Floating-Point Arithmetic (David Goldberg)](https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html): a referência clássica por trás de cada problema de arredondamento e transbordamento na :numref:`sec_numerics`.

<!--en:3dcc9c62-->
- [Making Deep Learning Go Brrrr From First Principles (Horace He)](https://horace.io/brrr_intro.html): uma explicação a partir de primeiros princípios sobre computação, largura de banda de memória e sobrecarga de frameworks (:numref:`sec_use_gpu`).

<!--en:d8f41a16-->
- [safetensors (Hugging Face)](https://huggingface.co/docs/safetensors/index): o formato de arquivo para compartilhar pesos sem executar código no carregamento e o motivo pelo qual ele substituiu checkpoints baseados em pickle (:numref:`sec_read_write`).

<!--en:00a668af-->
- [Reproducibility (PyTorch notes)](https://pytorch.org/docs/stable/notes/randomness.html): sinalizadores de determinismo, seus custos de desempenho e seus limites, complementando a :numref:`sec_repro`.

<!--en:d63f4e40-->
**Artigos fundamentais**

<!--en:6dad5c08-->
- [Automatic Differentiation in Machine Learning: a Survey (Baydin, Pearlmutter, Radul & Siskind, 2018, *JMLR*)](https://jmlr.org/papers/v18/17-468.html): a revisão definitiva sobre diferenciação automática nos modos direto e reverso, o algoritmo por trás de todo gradiente personalizado na :numref:`sec_custom_layer`.

<!--en:f8791fdd-->
- [Mixed Precision Training (Micikevicius et al., 2018)](https://arxiv.org/abs/1710.03740): a origem da receita fp16 + pesos mestres + escalonamento de perda na :numref:`sec_numerics`.

<!--en:303a71d3-->
- [PyTorch: An Imperative Style, High-Performance Deep Learning Library (Paszke et al., 2019)](https://arxiv.org/abs/1912.01703): a fundamentação de projeto (execução imediata, autograd, alocador em cache) para o estilo imperativo da :numref:`sec_model_construction` e da :numref:`sec_use_gpu`.

<!--en:8c19e674-->
Computação em Aprendizado Profundo: De Protótipos a Sistemas de Produção<br>**árvores de módulos · estado de parâmetros · inicialização · camadas personalizadas · representação numérica · checkpoints · GPUs · reprodutibilidade**

<!--en:7ca5d243-->
::: {.slide title="Escalando de um MLP de 4 Arrays para um Modelo de Fundação de 8B"}

<!--en:961550ab-->
[O Desafio de Sistemas]{.kicker}

<!--en:f970f620-->
- **Capacidade de memória (piso de `128 GB`):** armazenar pesos de 8B exige `16 GB` em `bfloat16`, mas treinar com Adam em `float32` requer `128 GB` de parâmetros, gradientes e momentos do otimizador antes de calcular uma única ativação.

<!--en:c3e2c46f-->
- **Estabilidade e precisão numérica:** ramos residuais sem escalonamento explodem a variância das ativações em $2^{32}$ ao longo de 32 blocos, enquanto pesos de 16 bits descartam silenciosamente pequenas atualizações por arredondamento.

<!--en:075308b7-->
- **Tolerância a falhas, segurança e GPUs assíncronas:** checkpoints atômicos (`96 GB`), `safetensors` vs. execução remota de código em `pickle`, cronômetros sincronizados na GPU e hooks não invasivos em camadas.

<!--en:798ec937-->
::: {.slide title="A Abstração Unificadora: Um Modelo É uma Árvore de Módulos"}

<!--en:fc6976eb-->
[Modelo Mental Central]{.kicker}

<!--en:127806f1-->
- **Endereçamento estruturado por caminho:** cada parâmetro e buffer não treinável é endereçado de forma única pelo seu caminho a partir do módulo raiz (por exemplo, bloco 1, camada 0, peso).

<!--en:c82ab8fd-->
- **Percursos unificados na árvore:** configuração do otimizador, inicialização, serialização em `safetensors`, conversão de tipo de dados, posicionamento em GPU e hooks percorrem recursivamente os filhos registrados.

<!--en:d30ce925-->
- **O invariante silencioso de registro:** qualquer camada ou tensor armazenado em um atributo ou lista comum do Python fora do registro de módulos fica invisível para otimizadores, checkpoints e GPUs.

<!--en:347e847f-->
::: {.slide title="Roteiro do Capítulo §{num:chap_computation}: Arquitetura, Estado e Execução"}

<!--en:8b8a96b7-->
[Roteiro Arquitetural e de Sistemas]{.kicker}

<!--en:e20c1d9c-->
- **Estrutura e estado do modelo (§§{sec_model_construction}–§{num:sec_custom_layer}):** árvores de módulos e registro via `__setattr__`, o piso de $16\text{ B/param}$ do Adam em `fp32`, compartilhamento de pesos, escalonamento de variância residual $(1+g^2)^N$ ($g = 1/\sqrt{N}$), `RMSNorm`, buffers fixos e o estimador direto.

<!--en:392bb4e2-->
- **Precisão, E/S e hardware (§§{sec_numerics}–§{num:sec_repro}):** pesos mestres em `fp32` com computação em `bf16`/`fp16`, `safetensors` sem cópia extra e checkpoints atômicos de 5 partes, filas assíncronas na GPU, checkpointing de ativações em $O(\sqrt{K})$, sementes PRNG e hooks diretos/reversos.

<!--en:5b6075a6-->
::: {.slide title="Benchmarks Concretos ao Longo do Capítulo"}

<!--en:418d9f93-->
[Âncoras Quantitativas]{.kicker}

<!--en:84dc51a2-->
- **Escala de parâmetros e memória (§§{sec_model_construction}–§{num:sec_parameters}, §{sec_numerics}):** MLP residual didático de 4 blocos ($729{,}866$ parâmetros) vs. Llama 3 8B ($291$ tensores, inferência `bf16` em `16 GB`, piso de treinamento com Adam `fp32` de `128 GB`).

<!--en:18c93e45-->
- **Estabilidade de sinal e E/S (§{sec_init_param}, §{sec_read_write}):** $g = 1/\sqrt{N}$ limita o crescimento do desvio padrão em 32 blocos a $\sqrt{e} \approx 1.65\times$ (contra $65{,}536\times$ sem escalonamento); checkpoints de `96 GB` em 5 partes retomam bit a bit.

<!--en:7b14e43e-->
- **Memória de ativações (§{sec_use_gpu}):** segmentar $K = 16$ blocos por $s = \sqrt{K} = 4$ reduz o pico de RAM por passo de $1.1\text{ GiB} \to 0.45\text{ GiB}$.

<!--en:15d021a2-->
::: {.slide title="Como Navegar por Este Capítulo"}

<!--en:72fdbd10-->
[Guia de Estudo e Engenharia]{.kicker}

<!--en:5ba38583-->
Cada seção combina código executável em múltiplos frameworks com diagnósticos de sistemas que previnem falhas silenciosas de treinamento:

<!--en:93729ff5-->
- **Trilha essencial para todos os leitores:** leia **§{sec_model_construction}–§{sec_init_param}** para dominar registro de módulos, contabilidade de parâmetros e buffers e escalonamento de variância residual; depois siga para **§{sec_numerics}–§{sec_use_gpu}** para precisão mista, checkpoints seguros e gerenciamento de memória na GPU.

<!--en:39e92d3c-->
- **Padrões específicos de cada framework:** preste muita atenção a como seu framework trata contêineres de lista, formas preguiçosas, estado de PRNG e compilação de grafos.

<!--en:4b6f6be4-->
- **Hábitos de diagnóstico para adotar já:** contabilize os bytes de parâmetros e ativações antes de disparar um treinamento, verifique os desvios padrão iniciais das ativações com uma única passagem direta e audite chaves ausentes ou inesperadas sempre que carregar pesos externos.
