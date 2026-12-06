<!--en:8265ce9c-->
# Ecossistema

<!--en:e4002bc3-->
A maioria dos modelos neste livro foi treinada do zero, no Fashion-MNIST ou em *The Time Machine*, para que cada passo permanecesse visível. Na prática, um projeto real raramente começa assim. Ele parte do trabalho de outra pessoa: um checkpoint pré-treinado, um conjunto de dados público, o código publicado junto com um artigo. Suponha que você queira um modelo para classificar os chamados de suporte de uma pequena empresa. Uma busca no Hugging Face Hub por classificadores de texto retorna mais de cem mil candidatos, cada um com uma contagem de downloads e muitos com um model card e uma pontuação em benchmarks. Qual deles testar primeiro? A pontuação divulgada se manterá nos seus chamados? E o modelo que você carregar no ano que vem será o mesmo que avaliou hoje?

<!--en:8afbf452-->
Essas são perguntas sobre evidência e identidade, e não sobre treinamento. Respondê-las significa tratar artefatos externos da mesma forma que a engenharia de software trata dependências: encontre-os onde a comunidade os mantém, avalie-os por medições na sua própria tarefa e não apenas por rankings, e registre qual versão você usou e sob qual licença. Sem esse registro, um resultado não pode ser reproduzido. Um checkpoint baixado de boa-fé também pode executar código na sua máquina se o formato de arquivo não for verificado antes. Esta seção vem logo após as seções de hardware porque a escolha de um modelo e a escolha de uma máquina restringem uma à outra. Veremos primeiro onde encontrar modelos, conjuntos de dados e artigos, depois como ler benchmarks e placares, algumas fontes que mantêm um profissional atualizado e, por fim, como fixar versões, verificar a segurança e conferir licenças do que baixamos.

<!--en:ab206d43-->
## Fontes de Modelos, Dados e Artigos

<!--en:768d2c33-->
### Modelos

<!--en:fe38dc73-->
O [Hugging Face Hub](https://huggingface.co/models) listava mais de três milhões de modelos públicos em novembro de 2026. Cada modelo vive em um repositório Git, com um model card e integrações com as bibliotecas usadas neste livro. Popularidade não comprova adequação; portanto, pesquise por tarefa, verifique a data de atualização e o número de downloads, e leia o model card. Várias outras fontes complementam o Hub:

<!--en:b11284eb-->
* O [ModelScope](https://modelscope.cn/), o hub do Alibaba, hospeda grande parte do ecossistema chinês de modelos abertos, com mais de 280 000 modelos em novembro de 2026.

<!--en:50c40048-->
* O [Kaggle Models](https://www.kaggle.com/models) hospeda pesos selecionados e integrados à infraestrutura de competições e notebooks do Kaggle (veja a :numref:`sec_hosted_notebooks`).

<!--en:30e9ead0-->
* A [biblioteca do Ollama](https://ollama.com/library) reúne uma lista enxuta e selecionada de modelos empacotados para execução local (veja a :numref:`sec_model_serving`).

<!--en:d3a7b0b8-->
* A biblioteca [`timm`](https://huggingface.co/timm) oferece uma ampla coleção de backbones de visão computacional, e o [Civitai](https://civitai.com/) hospeda checkpoints comunitários de geração de imagens e adaptadores LoRA.

<!--en:0194f28a-->
### Conjuntos de Dados

<!--en:a63e5321-->
O [Hugging Face Datasets](https://huggingface.co/datasets) (mais de um milhão de conjuntos de dados públicos em novembro de 2026) e o [Kaggle](https://www.kaggle.com/datasets) cobrem a maioria das necessidades supervisionadas. Para texto em escala de pré-treinamento, a linhagem vai dos dados brutos do [Common Crawl](https://commoncrawl.org/) até derivados filtrados. O [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) continha 15 trilhões de tokens em seu lançamento em 2024 e mais de 18.5 trilhões depois que versões posteriores adicionaram coletas mais recentes, e o FineWeb2 multilíngue aplica o mesmo pipeline a mais de 1000 idiomas. Hoje o FineWeb é um baseline aberto comum para pré-treinamento, papel que o C4 desempenhou após seu lançamento com o T5 em 2019. Para pares imagem–texto, o [DataComp](https://www.datacomp.ai/) oferece uma alternativa ao LAION com ênfase na construção e na avaliação controladas de conjuntos de dados. Corpora mais antigos e muito grandes às vezes estão disponíveis apenas via [Academic Torrents](https://academictorrents.com/). Qualquer que seja a fonte, conjuntos de dados têm versões, licenças e modos de falha documentados, exatamente como os modelos. Leia a documentação de um conjunto de dados antes de adotá-lo.

<!--en:8e2f2fc8-->
### Artigos e Código

<!--en:e2a51fef-->
Trabalhos novos aparecem primeiro no [arXiv](https://arxiv.org/list/cs.LG/recent). O [Hugging Face Papers](https://huggingface.co/papers) organiza uma página inicial diária e vincula artigos ao respectivo código. Ele assumiu esse papel quando o Papers with Code, durante anos o índice entre artigos, código e benchmarks, encerrou suas atividades em julho de 2025; seu endereço hoje redireciona para lá, e seus dados históricos sobrevivem como um [arquivo](https://github.com/paperswithcode/paperswithcode-data) congelado. O episódio mostra por que não convém fazer um projeto depender de um único índice externo. O [Semantic Scholar](https://www.semanticscholar.org/) e o [alphaXiv](https://www.alphaxiv.org/) auxiliam na busca e na discussão. O código publicado normalmente vive no GitHub, onde o histórico de issues, os commits recentes e os relatos de reprodução servem como evidência além do próprio artigo.

<!--en:6e3024d2-->
## Benchmarks e Placares

<!--en:91ca44af-->
Um placar (leaderboard) classifica modelos por uma medição, enquanto um projeto precisa de um modelo que vá bem em outra: a sua própria tarefa. Um benchmark estático também envelhece: os modelos o saturam ou suas questões vazam para os dados de treinamento. Duas aposentadorias ilustram ambos os efeitos. O Open LLM Leaderboard, que executou benchmarks fixos em mais de dez mil modelos abertos, substituiu seus benchmarks em 2024 depois que os modelos os saturaram e foi aposentado em 2025. Em fevereiro de 2026, a OpenAI deixou de divulgar resultados no SWE-bench Verified, um conjunto de issues reais do GitHub para agentes de programação, apontando contaminação e testes que rejeitam correções válidas, e recomendou em seu lugar o mais difícil [SWE-bench Pro](https://labs.scale.com/leaderboard/swe_bench_pro). A seleção de modelos combina, portanto, vários tipos de evidência:

<!--en:d3bacae0-->
* A [Arena](https://arena.ai/), anteriormente LMArena e Chatbot Arena, classifica modelos por preferência humana cega em comparações par a par. Ela mede o que os usuários do site preferem em média, o que pode diferir daquilo de que a tarefa-alvo precisa.

<!--en:42dca9b9-->
* O [LiveBench](https://livebench.ai/) limita a contaminação lançando novas questões regularmente e mantendo as mais recentes retidas.

<!--en:d1744061-->
* Benchmarks de capacidades específicas, como o [SWE-bench](https://www.swebench.com/) para agentes de programação, seguem o padrão de um benchmark por capacidade; matemática, contexto longo e segurança contam com os seus próprios.

<!--en:9c20ed5c-->
* A [Artificial Analysis](https://artificialanalysis.ai/) mede qualidade, preço e latência entre modelos e provedores.

<!--en:6a48e4e7-->
* Os [rankings do OpenRouter](https://openrouter.ai/rankings) ordenam modelos pelo número de tokens que os clientes lhes enviam, uma preferência revelada que é especialmente instrutiva justamente onde discorda dos placares de qualidade.

<!--en:84a5c2af-->
Depois de montar uma lista curta de candidatos, construa um pequeno conjunto de avaliação a partir da tarefa-alvo e execute cada candidato nele. Na tarefa-alvo, modelos vizinhos em um placar frequentemente diferem muito mais do que suas pontuações públicas sugerem, e nem sempre na mesma ordem. A disciplina de avaliação usada ao longo de todo este livro (dados retidos para teste, baselines significativos, análise de erros) aplica-se tanto à *escolha* de modelos quanto ao seu treinamento.

<!--en:461bb693-->
## Fontes de Informação

<!--en:6ec61dba-->
Novos modelos, artigos e ferramentas surgem diariamente, e ninguém consegue ler todos os anúncios. Um conjunto pequeno e criterioso de fontes é mais fácil de avaliar do que um fluxo contínuo. Um conjunto prático, em novembro de 2026:

<!--en:c6cd78cc-->
* A comunidade [r/LocalLLaMA](https://www.reddit.com/r/LocalLLaMA/), que relata lançamentos de pesos abertos, quantizações, medições em hardware e tentativas de reprodução.

<!--en:66bd6769-->
* A seleção diária do Hugging Face Papers em vez das centenas de artigos que o arXiv recebe todos os dias.

<!--en:288c3869-->
* Uma newsletter, como [*The Batch*](https://www.deeplearning.ai/the-batch/), de Andrew Ng, [*Import AI*](https://importai.substack.com/), de Jack Clark, ou [*Ahead of AI*](https://magazine.sebastianraschka.com/), de Sebastian Raschka.

<!--en:8772f5e3-->
* As aulas e a comunidade do [GPU MODE](https://github.com/gpu-mode/lectures) para sistemas, e a [comunidade EleutherAI](https://www.eleuther.ai/community) para pesquisa aberta.

<!--en:2dce62e7-->
As redes sociais são onde os laboratórios anunciam resultados. Use-as para descobri-los, mas cite o artigo ou o model card. A introdução deste capítulo (no :numref:`chap_appendix_tools`) lista referências mais aprofundadas.

<!--en:c3787fe1-->
## Gerenciando Artefatos Externos

<!--en:42c34af9-->
### Revisões Fixadas

<!--en:5dde2c97-->
Um modelo é mais do que seus pesos. O tokenizador, o pré-processamento, a configuração, a licença e a revisão determinam juntos se um resultado poderá ser reproduzido (veja a :numref:`fig_tools_model_artifact`).

<!--en:a375b7c0-->
![Um artefato de modelo reutilizável combina configuração, pesos, pré-processamento, documentação e uma revisão imutável.](../img/tools-ecosystem-artifact.svg)

<!--en:45b964ab-->
Os repositórios do Hub são repositórios Git, e o ramo `main` muda quando o proprietário envia um novo commit. Para carregar exatamente os mesmos arquivos amanhã, baixe um commit específico:

<!--en:8b3d1c8c-->
Um pequeno manifesto registra explicitamente a identidade do modelo. Em produção, acrescente hashes dos arquivos, versões das bibliotecas e um registro da avaliação:

<!--en:72f399f3-->
A mesma fixação vale para artefatos *derivados*. Um adaptador LoRA sem a revisão de seu modelo base está incompleto, e uma conversão quantizada (GGUF ou AWQ; veja a :numref:`sec_model_serving`) é um novo artefato cuja fidelidade numérica em relação à origem precisa ser verificada. O campo `parent` de `Artifact` registra o artefato a partir do qual o derivado foi produzido.

<!--en:3800e5b4-->
### Segurança e Licenças

<!--en:0adddbdb-->
Um modelo baixado é uma entrada na sua cadeia de suprimentos de software, sujeita às mesmas questões de segurança e licenciamento de qualquer biblioteca de terceiros:

<!--en:cdae7bcc-->
* Prefira **safetensors**, um contêiner que armazena apenas tensores. Checkpoints legados baseados em pickle podem executar código arbitrário ao serem carregados. O Hub examina esses arquivos em busca de padrões maliciosos conhecidos, o que reduz o risco, mas não o elimina.

<!--en:99d287cc-->
* A opção `trust_remote_code=True` executa código Python do repositório na sua máquina. Leia e fixe a revisão desse código, usando essa opção apenas quando a arquitetura exigir.

<!--en:22d9c135-->
* O rótulo “aberto” abrange um amplo espectro de licenças: pesos permissivos sob Apache ou MIT, licenças de uso aceitável com tetos comerciais, lançamentos exclusivos para pesquisa e modelos de acesso controlado cujos termos você aceita por conta. Registre a licença da revisão fixada, pois um repositório pode mudar sua licença entre revisões.

<!--en:79328723-->
* Clientes do Hub guardam em cache todos os arquivos baixados, e dezenas a centenas de gigabytes em `~/.cache/huggingface` são comuns. O comando `hf cache ls` lista o cache, `hf cache rm` remove um repositório ou revisão e `hf cache prune` elimina revisões às quais nenhum ramo ou tag aponta mais, além de downloads incompletos.

<!--en:cdabafa9-->
Com esses hábitos, um modelo encontrado em um hub torna-se uma dependência que você consegue justificar, reproduzir e auditar. O que eles não resolvem é se o modelo é suficientemente bom para a sua tarefa; só uma avaliação nos seus próprios dados responde a isso, e os exercícios abaixo mostram quão grande precisa ser essa avaliação para distinguir dois modelos.

<!--en:30ac03ff-->
## Resumo

<!--en:74114123-->
Modelos pré-treinados, conjuntos de dados e artigos encontram-se sobretudo no Hugging Face Hub, em seus complementos e no arXiv. Rankings de preferência, benchmarks resistentes à contaminação, benchmarks por capacidade e dados de preço e latência medem aspectos distintos, e benchmarks são aposentados à medida que os modelos os saturam ou memorizam; por isso, nenhum placar isolado decide uma escolha. A escolha de um modelo apoia-se em uma pequena avaliação construída a partir da sua própria tarefa, com barras de erro. Todo artefato externo é uma dependência da cadeia de suprimentos: fixe sua revisão, prefira safetensors, revise código remoto e registre sua licença e seu artefato de origem.

<!--en:2294243a-->
## Exercícios

<!--en:e809b666-->
1. **Diferenças de pontuação na Arena.** A Arena (anteriormente LMArena) ajusta o modelo de Bradley–Terry da :numref:`sec_regularized` a votos par a par :cite:`Chiang.Zheng.Sheng.ea.2024` e divulga as pontuações na escala Elo. Ignorando empates, o modelo A vence o modelo B com probabilidade
   $$P(A \succ B) = \frac{1}{1 + 10^{-(R_A - R_B)/400}},$$
   em que $R_A$ e $R_B$ são as pontuações divulgadas.
    1. Calcule essa probabilidade para diferenças de pontuação $R_A - R_B$ de 10, 20, 50 e 100 pontos.
    1. Linearize $P(A \succ B)$ em torno de $R_A = R_B$ e mostre que uma diferença $R_A - R_B$ estimada a partir de $v$ votos independentes entre dois modelos de força semelhante tem erro padrão de cerca de $347/\sqrt{v}$ pontos. Quantos votos são necessários para que uma diferença de 20 pontos fique a dois erros padrão de zero?
    1. O modelo A lidera o modelo B por 20 pontos no total de votos. Nos 10% de votos dados em prompts semelhantes à sua tarefa, B vence 60% das vezes. Qual é a taxa de vitórias de A nos votos restantes? O que o resultado implica para escolher entre A e B?
   :exlabel:`ex_software-ecosystem-rating-gaps`

<!--en:9ecaecba-->
1. **O que uma revisão fixa.** Um repositório no Hugging Face pode ser referenciado pelo ramo `main`, por uma tag como `v1.0`, por uma referência de pull request como `refs/pr/3` ou por um hash de commit de 40 caracteres.
    1. Quais desses identificadores apontam sempre para os mesmos arquivos e quais podem apontar para arquivos diferentes amanhã? Quem pode mover cada um deles? Repositórios de conjuntos de dados são endereçados da mesma maneira, e `HuggingFaceFW/fineweb` mantém cada versão anterior em um ramo com o nome dela, como `v1.3.0`. Qual identificador desse conjunto de dados um manifesto de treinamento deve registrar?
    1. Um commit fixado de um repositório contém um `config.json` cuja chave `auto_map` traz `"AutoModelForCausalLM": "other-org/shared-code--modeling.MyModel"`. Com `trust_remote_code=True`, a biblioteca `transformers` importa então `modeling.py` do repositório `other-org/shared-code`. Leia `get_class_from_dynamic_module` em `transformers/dynamic_module_utils.py`. Qual revisão de `modeling.py` é executada quando você passa apenas `revision` com o seu commit, e o que o manifesto deve portanto registrar?
    1. Cite três fatores externos a todos os repositórios envolvidos que ainda alteram as saídas do modelo carregado mesmo quando cada repositório está fixado em um commit.

<!--en:da79bc8c-->
1. [code] **Código executado ao carregar.** O módulo `pickle` do Python reconstrói um objeto chamando qualquer objeto invocável retornado pelo método `__reduce__` daquele objeto, com os argumentos por ele retornados.
    1. Escreva uma classe cujo `__reduce__` retorne `(print, ("code ran during load",))`. Salve uma instância com `torch.save` dentro de um dicionário que também contenha um tensor e carregue o arquivo com `torch.load` duas vezes: com os argumentos padrão e com `weights_only=False`. O que acontece em cada caso? Qual arquivo do repositório `openai-community/gpt2`, que também contém `model.safetensors`, `tf_model.h5` e `flax_model.msgpack`, é lido pelo mesmo mecanismo de desserialização do pickle?
    1. Com `weights_only=True`, `torch.load` ainda interpreta o fluxo de opcodes do pickle, mas admite apenas uma lista permitida de classes e funções. No PyTorch 2.5.1 e em versões anteriores, essa restrição podia ser contornada de modo que carregar um arquivo especialmente construído executava código arbitrário (CVE-2025-32434). Por que um carregador de safetensors não precisa de nenhuma lista permitida desse tipo? Que riscos permanecem ao carregar um modelo safetensors de um repositório no qual você não confia?

<!--en:9800612e-->
1. [extended] **Seleção de modelos específica para uma tarefa.** ● Escolha uma tarefa que você conheça bem, como responder dúvidas de suporte na sua área ou extrair campos de documentos com os quais você lida.
    1. Selecione três modelos usando a Arena ou o LiveBench, um benchmark voltado à capacidade exigida pela sua tarefa e a Artificial Analysis. Onde os rankings discordam? Explique cada divergência a partir do que cada placar discordante mede.
    1. Construa um conjunto de avaliação a partir da sua tarefa. Escolha seu tamanho com a análise de erro padrão para comparações pareadas da :numref:`subsec_mdl-paired-comparisons`, considerando a menor diferença de acurácia que mudaria sua decisão. Adicione um baseline aleatório e um baseline heurístico simples, como a resposta mais frequente ou correspondência por palavras-chave.
    1. Execute os modelos selecionados e os baselines no conjunto. Informe cada pontuação com seu erro padrão e cada diferença entre dois modelos com seu erro padrão pareado. Quais diferenças ficam estatisticamente resolvidas e seu ranking concorda com os placares públicos?

    *Adaptado de Chip Huyen, [Machine Learning Systems Design](https://huyenchip.com/machine-learning-systems-design/design-a-machine-learning-system.html), “Model selection”.*
   :exlabel:`ex_software-ecosystem-pick-task-you-care`

<!--en:994bc08b-->
1. [code] **Um contêiner de tensores do zero.** ● Um arquivo safetensors consiste em um inteiro sem sinal little-endian de 8 bytes $N$, um cabeçalho JSON em UTF-8 de $N$ bytes e um buffer de bytes. O cabeçalho associa o nome de cada tensor ao seu `dtype` (como `"F32"` ou `"I64"`), à sua `shape` e aos seus `data_offsets`, um par `[begin, end)` de posições em bytes relativas ao início do buffer. Uma chave opcional `__metadata__` mapeia strings em strings. Os tensores são armazenados em ordem de bytes little-endian e em layout por linhas.
    1. Escreva `save_tensors(path, tensors, metadata)` e `load_tensors(path)` para dicionários de arrays NumPy, usando apenas `json`, `struct` e `numpy`. Verifique se salvar e recarregar reproduz exatamente os arrays. Se o pacote `safetensors` estiver instalado, verifique também se `safetensors.numpy.load_file` lê seus arquivos.
    1. Adicione um argumento a `load_tensors` que carregue apenas um tensor nomeado via `np.memmap` sem ler o restante do buffer.
    1. Leia apenas o cabeçalho de `model.safetensors` da revisão `607a30d783dfa663caf39e06633721c8d4cfcd7e` de `openai-community/gpt2`, usando duas requisições HTTP de intervalo, e conte os valores armazenados a partir das formas. Por que a contagem excede os 124 milhões de parâmetros do GPT-2 small?
    1. Liste as verificações que um carregador deve realizar antes de confiar em um cabeçalho de origem desconhecida. Construa um arquivo malformado que viole cada verificação e confirme que seu carregador rejeita todos eles.

<!--en:22e59a86-->
[Discussões](https://d2l.discourse.group/t/36845)

<!--en:76552394-->
Ecossistema: Modelos Pré-Treinados, Conjuntos de Dados, Placares e Segurança da Cadeia de Suprimentos<br>**hubs de modelos · FineWeb e DataComp · contaminação de benchmarks · Elo na Arena · fixação de commits · safetensors vs. pickle · licenciamento**

<!--en:5722cf67-->
::: {.slide title="Artefatos Externos São Dependências da Cadeia de Suprimentos"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:14a8fba9-->
- **1. Descoberta e seleção por domínio:** entre 3M+ checkpoints públicos, filtre uma lista curta de candidatos e verifique se as pontuações de placares se sustentam nos dados do seu domínio.

<!--en:fccf1f95-->
- **2. Identidade bit a bit e reprodutibilidade:** trave o SHA exato de 40 caracteres do commit Git de pesos, configuração e tokenizador para que as execuções permaneçam idênticas seis meses depois.

<!--en:e243832e-->
- **3. Segurança e conformidade jurídica:** use `safetensors` para evitar ataques de execução remota via pickle e verifique os termos de licença daquele commit antes da implantação.

<!--en:4a283476-->
::: {.slide title="Onde a Comunidade Hospeda Modelos e Pesos"}

<!--en:a1e47a6f-->
[Repositórios de Modelos]{.kicker}

<!--en:66042de8-->
- **Hubs globais e de modelos básicos:** o Hugging Face Hub ($3\text{M+}$ repositórios Git com `safetensors` e model cards) e o ModelScope ($280\text{K+}$ modelos).

<!--en:ba0384eb-->
- **Catálogos hospedados e de inferência local:** o Kaggle Models monta os pesos diretamente em `/kaggle/input` sem download, enquanto o Ollama empacota pesos GGUF quantizados + templates de chat.

<!--en:42d5fa29-->
- **Coleções especializadas:** `timm` padroniza backbones de visão em PyTorch e o Civitai hospeda adaptadores de difusão.

<!--en:5011ce52-->
::: {.slide title="Conjuntos de Dados Abertos e Linhagem de Pré-Treinamento em Escala Web"}

<!--en:0cfcd846-->
[Repositórios de Dados]{.kicker}

<!--en:97d1ae16-->
- **Linhagem de pré-treinamento textual em escala web:** arquivos WARC brutos do Common Crawl $\to$ **C4** filtrado (T5, 2019) $\to$ **FineWeb** ($15\text{T}\to 18.5\text{T+}$ tokens desduplicados) e **FineWeb2** ($1{,}000+$ idiomas).

<!--en:325f6874-->
- **Corpora supervisionados e multimodais:** HF/Kaggle Datasets oferecem streaming em Arrow, o **DataComp** seleciona pares auditáveis imagem–texto e o Academic Torrents distribui acervos de múltiplos TB.

<!--en:a8bd8adf-->
::: {.slide title="Acompanhando Artigos, Código e Reproduções"}

<!--en:dc34dc41-->
[Descoberta Científica]{.kicker}

<!--en:f5cd3ea0-->
- **Canais primários de descoberta:** **arXiv** (`cs.LG`, `cs.CL`, `cs.CV`), **Hugging Face Papers** (ligando preprints diretamente a pesos, conjuntos de dados e código no GitHub) e **Semantic Scholar / alphaXiv**.

<!--en:77cfe49d-->
- **Lição do Papers with Code (encerrado em julho de 2025):** índices centrais de benchmarks podem sair do ar — nunca faça seu pipeline de construção ou avaliação depender de um único site externo permanecer online.

<!--en:e37abf3d-->
::: {.slide title="Por Que Placares Estáticos Envelhecem e Saturam"}

<!--en:594ccb1e-->
[Desgaste de Benchmarks]{.kicker}

<!--en:70a153c2-->
- **Três mecanismos de desgaste (Lei de Goodhart):** contaminação do conjunto de teste em coletas da web, sobreajuste por seleção entre milhares de fusões de checkpoints e saturação de teto em testes unitários defeituosos.

<!--en:c6e0f98e-->
- **Aposentadorias marcantes:** o **Open LLM Leaderboard** estático foi aposentado em 2025 após saturação das tarefas, e o **SWE-bench Verified** foi substituído pelo **SWE-bench Pro**, resistente à contaminação (fev. 2026).

<!--en:25e20a8e-->
::: {.slide title="Cinco Tipos Complementares de Evidência sobre Modelos"}

<!--en:0db7f655-->
[Avaliando Candidatos]{.kicker}

<!--en:4a924f3b-->
- **Preferência humana e testes dinâmicos:** a **Arena** (`arena.ai`) mede preferência humana cega par a par (Elo), enquanto o **LiveBench** renova questões objetivas retidas para evitar contaminação.

<!--en:1bd88520-->
- **Capacidades, economia e volume:** combine baterias de capacidades por domínio (SWE-bench Pro), **Artificial Analysis** (qualidade vs. tok/s e $\$/\text{M}$ tokens) e volume de tokens em produção no **OpenRouter**.

<!--en:7d746d8f-->
::: {.slide title="Resolução Estatística das Pontuações Par a Par na Arena"}

<!--en:562533ca-->
[Matemática do Elo de Bradley–Terry]{.kicker}

<!--en:4e0e18dd-->
- **Requisito de tamanho amostral:** uma vantagem de $+20$ Elo ($52.9\%$ de vitórias) exige **$v \ge (347/10)^2 \approx 1{,}204$ votos diretos** apenas para atingir $2\,\text{SE}$.

<!--en:0d249d00-->
- **Inversão por mistura de domínios:** um modelo que lidera por $+20$ Elo globalmente ainda pode perder **$40\%\text{--}60\%$** nos $10\%$ de prompts correspondentes à tarefa do seu domínio.

<!--en:5c9dca94-->
::: {.slide title="Disciplina de Avaliação Específica da Tarefa"}

<!--en:0275ea91-->
[Selecionando para o Seu Domínio]{.kicker}

<!--en:142e625a-->
- **1. Selecione 3–4 candidatos:** filtre placares públicos por licença, número de parâmetros e teto de VRAM/latência.

<!--en:9ec971e6-->
- **2. Dimensione um conjunto pareado de avaliação no domínio:** amostre entradas reais do fluxo de trabalho, dimensione $n$ pelo erro padrão pareado $\text{SE} = \sqrt{(p_{10} + p_{01})/n}$ e inclua baselines triviais e heurísticas rápidas.

<!--en:5e6e3436-->
- **3. Inspecione pares discordantes:** audite exemplos em que Modelo A $\neq$ Modelo B antes de colocar em produção.

<!--en:68c1aca9-->
::: {.slide title="Anatomia de um Artefato de Modelo Reprodutível"}

<!--en:e92caa5b-->
[Identidade de Artefatos]{.kicker}

<!--en:178563f0-->
Um “modelo” nunca é apenas um arquivo de tensores de pesos — reproduzir suas predições exige travar cinco componentes acoplados em uma revisão imutável:

<!--en:490035e7-->
- **1. Configuração (`config.json`, `generation_config.json`):** hiperparâmetros da arquitetura, reescalonamento de RoPE e padrões de amostragem/tokens de parada.

<!--en:33d6d0b8-->
- **2. Pesos (`*.safetensors`):** parâmetros tensoriais em um dtype numérico ou formato de quantização exato.

<!--en:da602b6f-->
- **3. Pré-processamento e tokenizador (`tokenizer.json`, template de chat):** fusões de vocabulário, IDs de tokens especiais e formatação de papéis de sistema/usuário.

<!--en:e544f7a4-->
- **4. Documentação e licença (`README.md`, `LICENSE`):** uso pretendido, resultados de avaliação e termos jurídicos naquela revisão.

<!--en:ab1c100a-->
- **5. Revisão imutável (SHA Git de 40 caracteres):** trava todos os quatro componentes em um único instante no tempo.

<!--en:08d7f53a-->
::: {.slide title="Fixando Revisões Imutáveis e Registrando um Manifesto" layout="tight"}

<!--en:f61edcd4-->
[Travamento de Dependências]{.kicker}

<!--en:23dce963-->
Os repositórios do Hub são repositórios Git: o ramo `main`, uma tag de versão (`v1.0`) ou uma referência de pull request (`refs/pr/3`) podem todos ser movidos ou sobrescritos pelo proprietário amanhã.

<!--en:6f9f2502-->
- **Fixe o SHA de 40 caracteres do commit:**

<!--en:918d9582-->
- **Rastreie a linhagem com `parent`:** um adaptador LoRA ou uma exportação quantizada GGUF/AWQ fica incompleto sem registrar o SHA exato do commit `parent` do modelo base do qual derivou.

<!--en:9c7befea-->
::: {.slide title="Fixando Revisões Imutáveis e Registrando um Manifesto (Código)" layout="tight"}

<!--en:f61edcd4-2-->
[Travamento de Dependências]{.kicker}

<!--en:f80d8a47-->
::: {.slide title="Segurança de Checkpoints: Exploits de Pickle vs. Safetensors"}

<!--en:ad78bed4-->
[Desserialização Segura]{.kicker}

<!--en:10ed3fea-->
- **Por que checkpoints legados em `pickle` (`.bin` / `.pt`) são perigosos:** o `pickle` é uma máquina virtual de pilha cujo opcode `__reduce__` invoca objetos Python arbitrários ao carregar, de modo que abrir um arquivo desses (por exemplo, `torch.load(..., weights_only=False)`) executa código arbitrário; até mesmo a lista permitida de `weights_only=True` foi contornada (**CVE-2025-32434**).

<!--en:46655f28-->
- **Por que `safetensors` é seguro por construção:** armazena um tamanho de cabeçalho de 8 bytes, um cabeçalho JSON puro em UTF-8 (`dtype`, `shape`, deslocamentos `[begin, end)`) e bytes planos de tensores — zero opcodes executáveis e `mmap` instantâneo sem cópia.

<!--en:d67db5d6-->
::: {.slide title="Auditando Código Remoto, Licenças e Acúmulo no Cache Local"}

<!--en:16511db8-->
[Operações da Cadeia de Suprimentos]{.kicker}

<!--en:226c3219-->
- **1. `trust_remote_code=True` e `auto_map`:** executa arquivos `.py` do repositório; se `config.json` referenciar um repositório externo de código, fixe **ambos** os SHAs de commit.

<!--en:61463762-->
- **2. Licença no SHA fixado:** diferencie Apache-2.0/MIT de limites personalizados de uso aceitável (tetos de MAU) ou pesos não comerciais CC-BY-NC.

<!--en:bd5b8c10-->
- **3. Higiene de disco do cache:** inspecione e limpe arquivos antigos em `~/.cache/huggingface` com `hf cache ls`, `hf cache rm` e `hf cache prune`.

<!--en:d116609d-->
::: {.slide title="Selecionando uma Dieta de Informação de Alto Sinal"}

<!--en:36b7e254-->
[Mantendo-se Atualizado]{.kicker}

<!--en:17dcb972-->
Com centenas de preprints e uploads de modelos todos os dias, substitua a rolagem contínua em redes sociais por um conjunto enxuto e verificável de fontes primárias:

<!--en:8f84d772-->
- **Curadoria diária e semanal de pesquisa:**
  - **Hugging Face Papers:** preprints selecionados diariamente pela comunidade e conectados diretamente a código e pesos.
  - **Uma newsletter técnica:** por exemplo, *Ahead of AI* de Sebastian Raschka, *Import AI* de Jack Clark ou *The Batch* de Andrew Ng.

<!--en:6a63e0dc-->
- **Sistemas, kernels e verificação empírica:**
  - **Discussões em `r/LocalLLaMA` e `llama.cpp`:** testes reais de quantização, números de vazão e relatos de reprodução.
  - **GPU MODE e EleutherAI:** aulas aprofundadas sobre kernels, análises pós-falha de treinamento distribuído e pesquisa aberta em pré-treinamento.

<!--en:43c8a806-->
- **Regra de citação:** use anúncios para descoberta, mas sempre verifique e cite o artigo primário, a ficha técnica ou o model card.

<!--en:c041d63c-->
::: {.slide title="Teste de Conceitos: Placares, Fixação de Versões e Segurança"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:e05a9405-->
Teste seu discernimento de cadeia de suprimentos e avaliação nestas três perguntas:

<!--en:d9f19391-->
1. Dois modelos estão separados por $15$ pontos Elo no placar da Arena após $v = 400$ votos diretos. Essa diferença é estatisticamente significativa?

<!--en:b7e96963-->
2. Todos os repositórios do seu pipeline estão fixados em um SHA de commit de 40 caracteres e carregam `model.safetensors`. Cite três fatores *fora* dos repositórios do Hub capazes ainda de alterar as saídas do modelo entre máquinas.

<!--en:19f62a62-->
3. Você inspeciona o cabeçalho `safetensors` de `openai-community/gpt2` (GPT-2 small, $124\text{M}$ parâmetros) e soma as formas dos tensores no arquivo, obtendo $\sim 137\text{M}$ valores. Por que a soma no cabeçalho do arquivo excede $124\text{M}$?

<!--en:557b98b6-->
**Respostas:**

<!--en:5f20bca3-->
1. **Não.** Com $v = 400$ votos, o erro padrão é $\text{SE} \approx 347 / \sqrt{400} = 17.35$ pontos Elo. Uma diferença de $15$ pontos está a menos de $1\,\text{SE}$ de zero (bem dentro do ruído amostral).

<!--en:8e32f93a-->
2. (i) **Versões do motor de inferência / kernels e associatividade em ponto flutuante do hardware** (versão de CUDA/cuBLAS/vLLM, arquitetura da GPU, tamanho do lote alterando a ordem de redução); (ii) **prompt de sistema / envoltório do template de chat ou saídas de relógio/ferramentas em tempo de execução**; (iii) **amostragem PRNG sem semente ou dependente do hardware** (`temperature > 0`).

<!--en:18602965-->
3. O arquivo também armazena buffers que não são parâmetros treináveis: as máscaras causais de atenção `attn.bias` de forma $1 \times 1 \times 1024 \times 1024$ em cada uma das 12 camadas ($12 \times 1024^2 \approx 12.6\text{M}$ valores). Somá-las aos 124.4M parâmetros produz exatamente a soma do cabeçalho.

<!--en:72fb60e6-->
::: {.slide title="Resumo: Navegando pelo Ecossistema de Código Aberto"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:997bdde2-->
| Camada do ecossistema | Modo comum de falha | Boa prática de engenharia |

<!--en:dacb4f13-->
| **Descoberta de modelos e dados** | Escolher pelo total de downloads ou pelo entusiasmo em redes sociais | Filtrar por tarefa, licença, atualidade e adequação arquitetural; ler os cards do modelo e do conjunto de dados |

<!--en:c705f39c-->
| **Interpretação de placares** | Tratar um único placar estático como verdade absoluta | Triangular Arena, LiveBench, baterias por capacidade, Artificial Analysis e volume no OpenRouter |

<!--en:3565369e-->
| **Seleção de modelos** | Implantar o vencedor de um placar sem testes no domínio | Construir um conjunto de avaliação da própria tarefa dimensionado por erros padrão pareados e comparar com baselines simples |

<!--en:185c98b6-->
| **Reprodutibilidade de versão** | Carregar `revision="main"` ou tags de versão móveis | Fixar SHAs imutáveis de commit Git de 40 caracteres e registrar a linhagem `parent` em um manifesto congelado |

<!--en:b316cb0c-->
| **Segurança de checkpoints** | Carregar arquivos `.bin` / `.pt` em pickle não confiáveis ou código remoto sem inspeção | Exigir `safetensors`, auditar e fixar quaisquer módulos com `trust_remote_code=True` em todos os repositórios referenciados |

<!--en:aca7f132-->
| **Licenciamento e higiene de disco** | Supor que “pesos abertos” signifiquem Apache-2.0; lotar discos com arquivos em cache | Registrar a licença do commit exato fixado e limpar `~/.cache/huggingface` com `hf cache prune` |
