<!--en:a04bc782-->
# Instalação

<!--en:8f3faf64-->
Para aproveitar ao máximo este livro, você deve executar o código, modificá-lo e experimentar com ele em primeira mão. Cada capítulo está disponível como um notebook Jupyter executável. Para tornar a configuração local o mais simples possível, distribuímos um pacote `.zip` autocontido para cada framework suportado (disponível no menu **Notebooks** no topo da página). Cada pacote inclui os notebooks, já preenchidos com suas saídas e figuras salvas para que você possa consultá-los imediatamente, junto com o código-fonte correspondente da biblioteca `d2l` e arquivos de trava fixados do [uv](https://docs.astral.sh/uv/) para ambientes de CPU e de GPU.

<!--en:2e4f21f8-->
Embora você possa ler as saídas pré-computadas nos notebooks sem instalar nenhuma biblioteca de aprendizado profundo, executar e modificar o código requer Python, JupyterLab e o framework escolhido. Os arquivos de trava do `uv` incluídos instalam um ambiente completo e testado em apenas alguns comandos.

<!--en:c640e612-->
## Escolhendo um Framework

<!--en:f8172ba1-->
Se você ainda não tiver uma preferência forte, recomendamos começar pelo **PyTorch**, que é o único framework que cobre todos os capítulos do livro. As partes Fundamentos (do :numref:`chap_preliminaries` ao :numref:`chap_rnn`), Modelos de Imagem (:numref:`chap_cv`), Matemática para Aprendizado Profundo (do :numref:`chap_mdl-linear-algebra` ao :numref:`chap_mdl-dynamics`) e Ferramentas para Aprendizado Profundo (:numref:`chap_appendix_tools`) são implementadas nos quatro frameworks (PyTorch, JAX, TensorFlow e MXNet). A parte Tópicos Avançados (do :numref:`chap_optimization` ao :numref:`chap_diffusion`) é implementada em PyTorch e JAX[, e a parte Modelos de Linguagem (a partir do :numref:`chap_lm_pretrained`) é implementada em PyTorch]{.content-visible when-profile="staging"}.

<!--en:654dccbc-->
Você não precisa de hardware especializado para começar: os primeiros vários capítulos rodam confortavelmente na CPU de qualquer notebook moderno. Uma GPU passa a ser valiosa mais adiante, quando treinamos redes convolucionais maiores, transformers e modelos generativos.

<!--en:1be28c09-->
Os pacotes de notebooks disponíveis para download correspondem à edição publicada do livro neste site. Se quiser explorar os arquivos-fonte mais recentes, scripts de compilação ou ambientes de desenvolvimento, você também pode clonar o repositório diretamente do [GitHub](https://github.com/smolix/d2l-neu):

<!--en:0d8b8cd0-->
Para simplesmente ler e executar os notebooks, contudo, o pacote `.zip` específico de cada framework é muito menor e exige bem menos dependências de compilação.

<!--en:129dda44-->
## Instalando `uv`

<!--en:15759085-->
Usamos [uv](https://docs.astral.sh/uv/getting-started/installation/) para gerenciar tanto o interpretador Python quanto as dependências de pacotes dos notebooks, de modo que você não precisa do Conda nem de uma instalação prévia do Python. No macOS ou no Linux, instale `uv` usando seu instalador autônomo (ou o gerenciador de pacotes do sistema):

<!--en:966ef21a-->
No Windows PowerShell, execute:

<!--en:42b16734-->
Se o instalador atualizar seu `PATH`, abra uma nova janela de terminal e verifique se `uv` está disponível:

<!--en:37e592a4-->
Nossos ambientes de notebooks têm como alvo o Python 3.12; se o Python 3.12 ainda não estiver presente em sua máquina, `uv` baixará e gerenciará um interpretador isolado automaticamente.

<!--en:b554221e-->
## Baixando e Descompactando os Notebooks

<!--en:10e19672-->
Baixe o arquivo compactado do framework escolhido no menu **Notebooks** no topo da página e extraia seu conteúdo. Por exemplo, para descompactar o pacote do PyTorch no macOS ou no Linux, execute os seguintes comandos no seu diretório de downloads:

<!--en:94faaf8b-->
No Windows, você pode extrair o arquivo `.zip` usando o Explorador de Arquivos ou o PowerShell. Execute todos os comandos subsequentes de dentro da pasta extraída, que contém `pyproject.toml`, o código-fonte do pacote `d2l/` e os arquivos de trava do `uv`.

<!--en:a6ea99ac-->
## Configurando um Ambiente de CPU

<!--en:3f68b305-->
Recomendamos começar pelo ambiente de CPU para verificar sua configuração rapidamente. Dentro do diretório extraído dos notebooks, crie um ambiente virtual isolado com Python 3.12 e sincronize-o com o arquivo de trava fixado para CPU:

<!--en:0ebc3709-->
Se estiver executando o MXNet em um Mac com Apple Silicon, sincronize com seu arquivo de trava dedicado para macOS:

<!--en:ea000e91-->
Para o MXNet no Linux, `pylock.cpu.toml` usa o pacote wheel Linux `x86-64` distribuído com nossa [versão mantida do MXNet 2.0](https://github.com/smolix/mxnet/releases/tag/mxnet-2.0.0.zombie.1). Note que compilações do MXNet estão disponíveis apenas para Linux (`x86-64`) e macOS (Apple Silicon); no Windows, use PyTorch, JAX ou TensorFlow, ou execute os notebooks em um ambiente hospedado na nuvem. Para PyTorch, JAX e TensorFlow, `pylock.cpu.toml` seleciona automaticamente os pacotes adequados para seu sistema operacional e sua arquitetura.

<!--en:4d95a546-->
Assim que o ambiente estiver sincronizado, inicie o JupyterLab:

<!--en:28f23ec3-->
Normalmente, o JupyterLab abrirá uma aba no seu navegador padrão automaticamente; caso isso não ocorra, copie e cole a URL local `http://localhost:...` impressa no terminal. Passar `--no-sync` instrui `uv` a executar diretamente dentro do ambiente exato de CPU ou de GPU que você acabou de sincronizar com `uv pip sync`.

<!--en:0c4d418d-->
Para a parte Modelos de Linguagem (do :numref:`chap_lm_pretrained` em diante), o pacote do PyTorch (`d2l-pytorch.zip`) também inclui `pylock.lm-cpu.toml` e `pylock.lm-gpu.toml`, que adicionam `transformers` e `accelerate` da Hugging Face, o cliente da OpenAI e bibliotecas de recuperação e curadoria de dados sobre o PyTorch. Mantenha essas dependências extras em um ambiente virtual separado `.venv-lm` para que o `.venv` principal permaneça leve:

<!--en:ecf475a5-->
## Configurando um Ambiente de GPU

<!--en:48c6eb2f-->
Os arquivos de trava de GPU incluídos reproduzem os ambientes acelerados por hardware usados para executar este livro. Eles têm como alvo máquinas Linux (`x86-64`) equipadas com uma GPU NVIDIA. Antes de instalar o ambiente de GPU, confirme que seu driver NVIDIA está ativo e visível:

<!--en:8c2464eb-->
A partir do diretório extraído dos notebooks, crie o ambiente virtual (caso ainda não o tenha feito) e sincronize-o com o arquivo de trava de GPU:

<!--en:a65ba9af-->
Você não precisa de um ambiente virtual separado para alternar de CPU para GPU: executar `uv pip sync pylock.gpu.toml` em um ambiente existente substitui de forma limpa os pacotes de CPU por seus equivalentes de GPU (e, de modo análogo, `VIRTUAL_ENV=.venv-lm uv pip sync pylock.lm-gpu.toml` atualiza o ambiente de Modelos de Linguagem no pacote do PyTorch). Os arquivos de trava de GPU fixam as seguintes pilhas de aceleração:

<!--en:92d52e20-->
* **PyTorch:** wheels de CUDA 12.8.

<!--en:17405190-->
* **JAX:** a distribuição pip de CUDA 12.

<!--en:30a2aa80-->
* **TensorFlow:** a distribuição `and-cuda` com suas bibliotecas CUDA integradas.

<!--en:aab96f43-->
* **MXNet:** a compilação mantida de CUDA 13.3 de `smolix/mxnet`.

<!--en:47e45ce5-->
Como pilhas de software de GPU dependem do sistema operacional, do driver do kernel e da arquitetura da GPU, o arquivo de trava fixado pode ocasionalmente diferir do que sua máquina específica exige. Se `pylock.gpu.toml` não corresponder ao seu hardware ou sistema operacional, consulte o guia oficial de instalação do [PyTorch](https://pytorch.org/get-started/locally/), do [JAX](https://docs.jax.dev/en/latest/installation.html) ou do [TensorFlow](https://www.tensorflow.org/install/pip). Você sempre pode usar o arquivo de trava de CPU nos primeiros capítulos e migrar para um notebook hospedado (:numref:`sec_hosted_notebooks`) ou para uma instância de GPU na nuvem (:numref:`sec_cloud_instances`) quando chegar aos capítulos computacionalmente mais intensivos mais adiante no livro.

<!--en:707e075f-->
## Verificando a Instalação

<!--en:6f9cdc79-->
Você pode verificar se seu framework está instalado corretamente e conferir se ele detecta um acelerador de GPU com um comando de uma linha:

<!--en:a63a46cd-->
Em uma instalação somente de CPU, a segunda linha imprime `False`; quando uma GPU NVIDIA está disponível, ela imprime `True`.

<!--en:0099091a-->
Em uma instalação somente de CPU, `jax.devices()` lista um único dispositivo de CPU; quando uma GPU NVIDIA está disponível, lista seus dispositivos de GPU em vez disso.

<!--en:1bb1e073-->
Em uma instalação somente de CPU, `list_physical_devices('GPU')` retorna uma lista vazia `[]`; quando uma GPU NVIDIA está disponível, lista seus dispositivos de GPU.

<!--en:f897c06d-->
Em uma instalação somente de CPU, `num_gpus()` imprime `0`; quando uma GPU NVIDIA está disponível, imprime o número de GPUs detectadas.

<!--en:4f53fce8-->
## As Importações Padrão

<!--en:3befd324-->
Todo notebook deste livro começa com uma célula padrão de preâmbulo que importa o módulo interno `math` do Python para funções e constantes escalares, o NumPy sob seu apelido padrão `np` para arrays de CPU, o próprio framework de aprendizado profundo e o backend correspondente da nossa biblioteca auxiliar como `d2l`:

<!--en:e45921e3-->
Aqui `torch` é o pacote central do PyTorch. Seu módulo `nn` fornece camadas de redes neurais e funções de perda como classes com estado, enquanto `F` (`torch.nn.functional`) expõe as operações correspondentes como funções sem estado, tais como `F.relu` e `F.cross_entropy`.

<!--en:f0b6ed27-->
Aqui `jax` fornece transformações de funções (como `jax.grad` e `jax.jit`) e gerenciamento explícito de chaves de PRNG, enquanto `jnp` expõe sua interface de arrays compatível com o NumPy e executada em aceleradores. Construímos camadas e modelos de redes neurais com o módulo `nnx` do Flax e os treinamos usando otimizadores e escalonadores de `optax`.

<!--en:037884d1-->
Aqui o TensorFlow é importado sob seu apelido habitual `tf`, com suas camadas de redes neurais e abstrações de modelos de alto nível residindo em `tf.keras`.

<!--en:2055c50f-->
Como o módulo de arrays do MXNet espelha a API do NumPy, nós o importamos como `mnp` para que `np` se refira sem ambiguidade ao NumPy padrão. O módulo `npx` adiciona extensões de aprendizado profundo, `autograd` registra grafos de computação para diferenciação automática, `gluon` e `nn` fornecem camadas de redes neurais e `init` fornece inicializadores de parâmetros. Chamar `npx.set_np()` ativa a semântica de arrays compatível com o NumPy no MXNet.

<!--en:db60fd12-->
A importação final vincula o backend correspondente do pacote auxiliar do livro ao nome uniforme `d2l`. Sempre que uma seção define e explica uma função ou classe auxiliar reutilizável marcada com `#@save`, ela é exportada para `d2l` para que capítulos posteriores possam chamá-la de forma limpa sem repetir a definição.

<!--en:86174fac-->
Para manter o livro enxuto, imprimimos essa célula padrão de importação apenas uma vez, exatamente aqui. Os notebooks Jupyter disponíveis para download e hospedados a incluem no topo de cada arquivo para que cada notebook rode de forma autônoma, ao passo que as edições web e PDF iniciam cada seção diretamente com o código específico daquele tópico. Sempre que um notebook exige uma biblioteca adicional (como o Gymnasium nos capítulos de aprendizado por reforço) ou precisa configurar opções do compilador antes de inicializar o framework, exibimos explicitamente essa célula extra de configuração. Traçar gráficos não exige código preliminar especial: o Jupyter renderiza as figuras diretamente por padrão.

<!--en:068ea902-->
## Dados, Modelos e Espaço em Disco

<!--en:0663fe11-->
Embora o arquivo `.zip` de notebooks inclua todos os notebooks, as saídas de células pré-computadas e as figuras, ele não embute grandes conjuntos de dados de treinamento nem pesos de modelos pré-treinados. Em vez disso, os notebooks baixam esses recursos automaticamente no primeiro uso e os armazenam em um diretório local de cache. Como resultado, você pode ler os notebooks e inspecionar suas saídas salvas de modo totalmente offline, mas executar notebooks dependentes de dados requer uma conexão ativa com a internet e espaço adicional em disco.

<!--en:a9822b41-->
Por fim, tenha em mente que alguns capítulos avançados mais adiante no livro exigem mais memória ou capacidade computacional do que um notebook típico oferece. Comece pelo ambiente de CPU nos capítulos fundamentais e faça a transição para uma GPU local ou para uma máquina na nuvem assim que as cargas de trabalho o exigirem. Se estiver considerando adquirir hardware dedicado para aprendizado profundo, a :numref:`sec_hardware_buyers` oferece orientações práticas sobre o que procurar.
