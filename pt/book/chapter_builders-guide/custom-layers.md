<!--en:6c8090c7-->
# Camadas e Funções Personalizadas

<!--en:113b57c0-->
A biblioteca nativa de um framework de aprendizado profundo cobre as camadas padrão de que todos precisavam ontem: projeções lineares, funções de ativação, dropout. A pesquisa, porém, avança mais rápido que os ciclos de lançamento, e uma camada recém-proposta pode levar anos para chegar às bibliotecas oficiais. A *RMSNorm*, uma camada de normalização que reescalona cada vetor de ativação para magnitude quadrática média unitária, é um bom exemplo: publicada em 2019 :cite:`Zhang.Sennrich.2019`, levou anos para alcançar as bibliotecas padrão de camadas. Até lá, toda base de código que precisasse da RMSNorm tinha de implementá-la manualmente ou importar uma versão de terceiros. Para comportar-se como uma camada nativa de primeira classe, qualquer camada personalizada que escrevermos deve integrar-se perfeitamente ao framework: seus parâmetros devem chegar ao otimizador, seu estado deve ser serializado em checkpoints e migrar para GPUs, e ela deve encaixar-se em contêineres sequenciais e personalizados lado a lado com camadas nativas.

<!--en:9beb757b-->
Às vezes, o obstáculo nem está na operação da passagem direta, mas em sua derivada. Para acomodar em pouca memória um modelo de 8 bilhões de parâmetros (:numref:`sec_model_construction`), profissionais frequentemente quantizam os pesos para inteiros de 4 bits, reduzindo o armazenamento para apenas 4 GB (um quarto do ponto flutuante de 16 bits). Quantizar um modelo já pronto não exige gradientes. *Treinar* com pesos quantizados na passagem direta exige, e aí o arredondamento atrapalha: ele tem derivada zero em quase toda parte, de modo que qualquer peso quantizado na passagem direta recebe gradiente zero e para de aprender.

<!--en:108a220e-->
Nesta seção, construímos ambos os tipos de extensão. Como toda operação do framework (otimização, salvamento de checkpoints e transferência entre dispositivos) percorre o estado registrado na árvore de módulos (:numref:`sec_model_construction`), herdar do módulo base e registrar nossos tensores é tudo o que basta para uma camada personalizada participar automaticamente. Avançamos por quatro exemplos concretos: uma camada sem estado, a `RMSNorm` com um parâmetro aprendido, uma camada de atributos aleatórios contendo buffers fixos não treináveis e uma passagem reversa personalizada (o *estimador direto*, ou *straight-through estimator*) que permite que os gradientes fluam através do arredondamento.

<!--en:fce2e222-->
## Camadas sem Parâmetros

<!--en:3d5a6aa1-->
Começamos com a camada personalizada mais simples possível: uma que não mantém estado algum. `CenteredLayer` subtrai a média global de seu tensor de entrada. Para construí-la, herdamos do módulo base do framework e implementamos apenas a passagem direta.

<!--en:4ea1c8fb-->
O vetor `[1, 2, 3, 4, 5]` tem média 3; logo, `CenteredLayer` o desloca para variar de $-2$ a $2$:

<!--en:5939ba1c-->
Como `CenteredLayer` compartilha exatamente a mesma interface de módulo que as camadas nativas, podemos inseri-la diretamente em um contêiner sequencial após uma camada linear para centralizar suas saídas. A média resultante deve anular-se; em aritmética de ponto flutuante, observar um resíduo minúsculo em torno de $10^{-8}$ ou menor é mero erro de arredondamento, e não um bug.

<!--en:aa9687f2-->
A camada `Dense` ao lado da nossa possui parâmetros, de modo que o contêiner precisa de `initialize()` antes de sua primeira chamada.

<!--en:23fc7cf7-->
O NNX cria os parâmetros de `Linear` em seu construtor; por isso informamos ambas as larguras ali.

<!--en:102c9ddf-->
## Camadas com Parâmetros

<!--en:22f2a493-->
Na :numref:`sec_numerical_stability`, vimos como a escala das ativações pode derivar ao longo da profundidade conforme os pesos das camadas. Uma *camada de normalização* remove essa sensibilidade ao reescalonar cada vetor de ativação para uma magnitude controlada e fornecer à rede um parâmetro de escala aprendido para ajustá-la. Exploraremos essa família em profundidade a partir da :numref:`sec_batch_norm`; aqui, implementamos seu membro mais enxuto, a *RMSNorm*.

<!--en:bb93ce31-->
### RMSNorm

<!--en:96e0926e-->
Dado um vetor de entrada $\mathbf{x} \in \mathbb{R}^d$ com raiz quadrática média (RMS) $\sqrt{\frac{1}{d}\sum_{i=1}^d x_i^2}$, a RMSNorm divide $\mathbf{x}$ por seu valor RMS e reescalona o resultado elemento a elemento por um vetor aprendido de *ganho* $\mathbf{g} \in \mathbb{R}^d$:

<!--en:7cb19041-->
Uma pequena constante $\epsilon$ (como $10^{-6}$) protege contra divisão por zero. Com $\mathbf{g}$ inicializado em $\mathbf{1}$, a saída tem sempre raiz quadrática média próxima de 1, independentemente da escala da entrada. Por exemplo, para $\mathbf{x} = (3, 4)$, o quadrado médio é $(9 + 16)/2 = 12.5$ e o RMS é $3.536$, produzindo $(0.849, 1.131)$, e reescalonar a entrada para $(300, 400)$ gera exatamente a mesma saída. Geometricamente (:numref:`fig_bg_rmsnorm`), a RMSNorm preserva a direção de $\mathbf{x}$ ao projetá-lo sobre a esfera de raio $\sqrt{d}$, após o que $\mathbf{g}$ estica cada eixo coordenado.

<!--en:a452fff6-->
![RMSNorm em duas dimensões. À esquerda: com ganho 1, toda entrada (azul) move-se ao longo de sua semirreta a partir da origem até o círculo de raio $\sqrt{2}$ (laranja); duas entradas na mesma semirreta, com comprimentos 0.6 e 2.9, caem no mesmo ponto. À direita: o ganho $\mathbf{g} = (1.5, 0.5)$ estica o círculo em uma elipse de semieixos $1.5\sqrt{2}$ e $0.5\sqrt{2}$.](../img/bg-rmsnorm.svg)

<!--en:9133da9f-->
A RMSNorm simplifica a *normalização de camada* :cite:`Ba.Kiros.Hinton.2016`, que adicionalmente subtrai a média de cada exemplo (como uma `CenteredLayer` por linha) e soma um viés aprendido após o reescalonamento. Zhang e Sennrich mostraram que descartar a centralização pela média raramente prejudica o desempenho e ainda reduz o custo computacional — razão pela qual muitos modelos de linguagem modernos, incluindo o Llama 3 8B :cite:`Grattafiori.Dubey.Jauhri.ea.2024` (:numref:`sec_model_construction`), adotam a RMSNorm de ponta a ponta.

<!--en:b43cd0c3-->
Como $\mathbf{g}$ precisa ser treinado, a camada registra-o como um parâmetro (:numref:`sec_parameters`); o restante da implementação espelha diretamente a fórmula.

<!--en:6f6bb63d-->
No Gluon, atribuir um `gluon.Parameter` a um atributo registra-o. O parâmetro é declarado com um nome, uma forma e um inicializador; seu array é criado quando `initialize()` é executado, e a passagem direta busca a cópia no dispositivo da entrada com `data(X.device)`.

<!--en:d0bec796-->
No PyTorch, atribuir a um atributo um tensor encapsulado em `nn.Parameter` o registra.

<!--en:853b1c21-->
No Keras, `add_weight` cria e registra uma variável. Chamamo-lo no método `build`, que é executado na primeira chamada assim que a forma da entrada é conhecida, de modo que nossa camada não precisa receber sua largura de antemão.

<!--en:c9e19d33-->
No NNX, atribuir a um atributo um array encapsulado em `nnx.Param` torna-o um parâmetro do módulo.

<!--en:5245170c-->
Testamos `RMSNorm` em $(3, 4)$ e no vetor reescalonado 100 vezes $(300, 400)$; ambas as linhas devem ser mapeadas em $(0.849, 1.131)$:

<!--en:4e246375-->
### Registro

<!--en:d2329f3e-->
Por que encapsular a RMSNorm em uma subclasse de módulo em vez de chamar uma simples função com um tensor de ganho avulso? Porque o registro no módulo concede automaticamente à nossa camada personalizada todas as quatro capacidades das camadas nativas: descoberta de parâmetros pelos otimizadores, composição dentro de contêineres, serialização em checkpoints e migração entre dispositivos (:numref:`sec_model_construction`, :numref:`sec_parameters`). Verificamos isso de ponta a ponta colocando `RMSNorm` entre duas camadas lineares, dando um passo de gradiente para afastar o ganho de um e copiando o estado completo para um clone recém-inicializado, após o que ambos os modelos devem produzir saídas idênticas (a :numref:`sec_read_write` estende isso a checkpoints em disco).

<!--en:f755d2ea-->
De fato, o ganho afasta-se de um e o clone coincide bit a bit com o modelo treinado, sem nenhum código repetitivo dentro de `RMSNorm` além do registro de `self.gain`.

<!--en:f0a7369f-->
### Comparação com Implementações dos Frameworks

<!--en:6765297f-->
Passar nos testes de integração comprova que nossa camada se conecta corretamente ao framework, mas não que sua matemática esteja livre de erros. Sempre que uma biblioteca oferecer um equivalente nativo, testar nossa implementação personalizada contra ele com pesos não triviais fornece uma verificação numérica imediata.

<!--en:8e4bad43-->
O Gluon fornece `nn.LayerNorm`, mas não traz RMSNorm nativa; portanto, nossa `RMSNorm` personalizada é a implementação a ser usada.

<!--en:f68182cb-->
Definimos um ganho não trivial (`linspace(0.5, 1.5, 8)`) tanto em nossa camada `RMSNorm` personalizada quanto na camada nativa `nn.RMSNorm` e verificamos que suas saídas coincidem:

<!--en:29091cf2-->
Definimos um ganho não trivial (`linspace(0.5, 1.5, 8)`) tanto em nossa camada `RMSNorm` personalizada quanto na camada nativa `tf.keras.layers.RMSNormalization` e verificamos que suas saídas coincidem:

<!--en:25f896ce-->
Definimos um ganho não trivial (`linspace(0.5, 1.5, 8)`) tanto em nossa camada `RMSNorm` personalizada quanto na camada nativa `nnx.RMSNorm` e verificamos que suas saídas coincidem:

<!--en:ae3304f5-->
Sempre que uma camada nativa da biblioteca atender à sua especificação, prefira-a em produção pela facilidade de manutenção e pela velocidade de kernels fundidos; escreva camadas personalizadas para operações inéditas ou modificações ausentes na biblioteca.

<!--en:27ce4ae6-->
## Camadas com Estado Fixo

<!--en:03ff3ec5-->
Algumas camadas dependem de arrays que não são aprendidos por descida de gradiente nem recalculados do zero a cada chamada: eles são gerados uma única vez na construção e devem permanecer fixos durante toda a vida útil do modelo. Um exemplo clássico é uma camada de *atributos aleatórios* :cite:`Rahimi.Recht.2007`, que projeta um minilote $\mathbf{X}$ por uma matriz normal padrão fixa $\mathbf{W} \in \mathbb{R}^{d \times D}$, desloca o resultado por fases aleatórias $\mathbf{b} \in \mathbb{R}^D$ sorteadas uniformemente de $[0, 2\pi]$ e aplica o cosseno elemento a elemento:

<!--en:4a230b3d-->
Cada linha de $\mathbf{Z}$ fornece $D$ atributos não lineares fixos — notavelmente, mesmo sem jamais atualizar $\mathbf{W}$ ou $\mathbf{b}$, uma única camada linear treinável colocada no topo consegue aproximar funções não lineares expressivas.

<!--en:a8ff0aeb-->
Assim como as estatísticas móveis em `Standardizer` (:numref:`subsec_params_buffers`), $\mathbf{W}$ e $\mathbf{b}$ devem permanecer fixos durante a otimização, mas acompanhar o modelo em checkpoints e entre dispositivos. Portanto, nós os registramos como buffers:

<!--en:a2a5cc02-->
Colocamos agora `RandomFeatures` em ação ajustando $y = \sin(3x)$ em 100 pontos igualmente espaçados em $[-2, 2]$, usando 500 atributos aleatórios que alimentam uma única camada linear treinada com o Adam. Como $\mathbf{W}$ e $\mathbf{b}$ são registrados como buffers em vez de parâmetros, entregar o modelo inteiro ao otimizador atualiza apenas a cabeça linear:

<!--en:09f4acb5-->
A combinação aprendida acompanha $\sin(3x)$ de perto, levando o erro quadrático médio para menos de 0.01 (contra 0.5 de um baseline constante igual a zero).

<!--en:1ccef5ce-->
Veja agora o que acontece se um checkpoint salvar apenas a cabeça linear treinada: um modelo recém-instanciado sorteia $\mathbf{W}$ e $\mathbf{b}$ completamente diferentes, entregando à camada linear atributos que ela nunca viu. Abaixo comparamos restaurar apenas a cabeça linear contra restaurar o estado completo, incluindo os buffers:

<!--en:6fd9c038-->
Carregar apenas os pesos lineares faz o MSE explodir em mais de duas ordens de grandeza (não sendo melhor do que prever zero), ao passo que restaurar o estado completo com os buffers recupera exatamente o ajuste treinado.

<!--en:6ac608ef-->
Exatamente esse mesmo mecanismo de buffers armazena tabelas não treináveis e estatísticas móveis nos capítulos seguintes, como a média e a variância móveis da normalização em lote (:numref:`sec_batch_norm`).

<!--en:3018e5db-->
## Funções com Gradientes Personalizados

<!--en:ef8a0dc2-->
Até aqui escrevemos passagens diretas e confiamos na diferenciação automática para fornecer a passagem reversa. O autograd diferencia cada operação fielmente, o que, ocasionalmente, é justamente o que nos atrapalha. Voltemos ao exemplo da quantização em 4 bits da abertura: arredondar pesos para inteiros na passagem direta é uma função constante por partes, de modo que sua derivada verdadeira é zero em quase toda parte — deixando todo peso situado atrás de um arredondamento com gradiente zero:

<!--en:c7d93d64-->
O TensorFlow declara o arredondamento como não diferenciável; assim, sem o argumento `unconnected_gradients`, a fita retorna `None`; esse argumento solicita os zeros que o cálculo fornece.

<!--en:3dc0468a-->
Matematicamente, um gradiente zero é exato; na prática, ele paralisa o aprendizado por completo. O *estimador direto* (STE, de *straight-through estimator*) :cite:`Bengio.Leonard.Courville.2013` contorna isso desacoplando as duas direções: a passagem direta continua arredondando para inteiros, enquanto a passagem reversa finge que o arredondamento era a função identidade e repassa o gradiente recebido sem alterações (derivada 1). Embora deliberadamente *não* seja a derivada verdadeira, ele funciona bem na prática porque a função em escada $\textrm{round}(x)$ nunca se afasta mais do que $1/2$ da identidade (:numref:`fig_bg_ste`). Como o autograd não pode inventar uma derivada substituta diferente da função direta, fornecemos explicitamente a regra reversa.

<!--en:e5146107-->
![O estimador direto (STE). Passagem direta: a função em escada round(x) permanece próxima da identidade (tracejada). Passagem reversa: a derivada verdadeira do arredondamento é zero em quase toda parte; o estimador usa, em vez disso, a derivada da identidade, 1.](../img/bg-ste.svg)

<!--en:2ee77b5e-->
No Gluon, a ferramenta é uma subclasse de `autograd.Function` com as duas direções como métodos:

<!--en:c98f8612-->
No PyTorch, a ferramenta é uma subclasse de `torch.autograd.Function` com as duas direções como métodos estáticos:

<!--en:49b5cb73-->
No TensorFlow, a ferramenta é o decorador `@tf.custom_gradient`: a função decorada retorna sua saída junto com sua regra reversa:

<!--en:454a60d8-->
No JAX, a ferramenta é `jax.custom_vjp`, que associa uma regra reversa escrita à mão, um produto vetor-jacobiano, a uma função comum:

<!--en:2b660eb1-->
Instancie um novo `RoundSTE()` a cada chamada (uma instância de `Function` é de uso único); se `backward` precisar de tensores da passagem direta, salve-os com `self.save_for_backward`.

<!--en:43efd269-->
Invoque sempre `RoundSTE.apply(X)` (chamar `forward` diretamente ignora o registro no autograd); se `backward` precisar de tensores da passagem direta, salve-os via `ctx.save_for_backward`.

<!--en:2b442889-->
`@tf.custom_gradient` retorna `(output, grad_fn)`, em que a função interna `grad(upstream)` pode capturar quaisquer tensores da passagem direta a partir do escopo envolvente.

<!--en:68796c57-->
`round_ste_fwd` retorna `(output, residuals)` (`None` quando nenhum valor da passagem direta é necessário), e `round_ste_bwd(residuals, grad_output)` retorna uma tupla de um elemento `(grad_output,)` correspondente aos argumentos de entrada.

<!--en:03a6e364-->
Verificamos nossa regra reversa personalizada multiplicando os pesos arredondados por $(1, 2, 3)$ e somando: o estimador direto deve entregar $(1, 2, 3)$ diretamente como o gradiente em relação a $\mathbf{w}$:

<!--en:0f66e764-->
O gradiente passa diretamente de volta para $\mathbf{w}$ como se o arredondamento fosse a identidade, enquanto a passagem direta continua operando com pesos arredondados para inteiros. A descida de gradiente consegue de fato aprender por meio desse substituto? Abaixo ajustamos um modelo linear de oito pesos cujos pesos são arredondados para inteiros durante a passagem direta em dados sintéticos gerados por pesos sorteados uniformemente de $[-7, 7]$ (a parte simétrica da faixa com sinal de 4 bits $[-8, 7]$). Partindo de $\mathbf{w} = \mathbf{0}$, comparamos o arredondamento puro contra o estimador direto, ao lado da perda inicial e da perda dos pesos verdadeiros arredondados como ponto de referência (arredondar cada peso separadamente não é o melhor ajuste inteiro):

<!--en:14b58c45-->
Com o arredondamento puro, todos os gradientes são nulos e a perda não sai do valor inicial. Com o estimador direto, a perda despenca de dezenas ou centenas para 1 ou 2, a um pequeno fator da perda dos pesos verdadeiros arredondados. Um gradiente substituto deliberadamente aproximado treina com sucesso um modelo quantizado.

<!--en:61fd37c6-->
A identidade é apenas um substituto possível. Um quantizador completo de 4 bits também satura suas entradas em $[-8, 7]$; por isso, implementações práticas costumam repassar gradientes apenas dentro da faixa representável e zerá-los na região externa saturada (veja os exercícios). Escolher o substituto adequado é uma decisão de modelagem adaptada à operação que ele aproxima.

<!--en:c96fb68c-->
Quando o substituto *é* a identidade, existe um truque elegante de uma única linha que dispensa escrever uma função personalizada no autograd — e é o que você encontrará com mais frequência em código de produção. Usando um operador *stop-gradient* (que atua como identidade na passagem direta e tem derivada zero na passagem reversa), escrever $X + \textrm{stop}(\textrm{round}(X) - X)$ avalia $\textrm{round}(X)$ na ida e diferencia unicamente através do primeiro termo $X$ na volta. Ainda precisamos do mecanismo completo de passagem reversa personalizada para substitutos diferentes da identidade, como quantizadores com truncamento, mas, para o arredondamento direto simples, ambas as definições coincidem identicamente em valores e gradientes:

<!--en:ce7c8011-->
No MXNet, a operação *stop-gradient* é `npx.stop_gradient`.

<!--en:1f97b86f-->
No PyTorch, a operação *stop-gradient* é o método `detach()`, que retorna um tensor com os mesmos valores tratado pelo autograd como constante.

<!--en:388b195a-->
No TensorFlow, a operação *stop-gradient* é `tf.stop_gradient`.

<!--en:6b775ebd-->
No JAX, a operação *stop-gradient* é `jax.lax.stop_gradient`.

<!--en:78a559be-->
Uma regra reversa escrita à mão pode estar errada, e nada na passagem direta acusará o erro. O teste padrão é uma *verificação de gradiente* (gradient check): perturbe levemente cada entrada, meça o quanto a saída muda e compare essa inclinação por diferenças finitas com o gradiente retornado pela regra. Abaixo verificamos uma função nativa suave e nossa regra direta:

<!--en:c9a34505-->
A função nativa passa e o estimador direto falha. Essa falha é proposital. A passagem direta é uma escada, cuja inclinação é zero onde quer que uma diferença finita possa medi-la, ao passo que nossa regra reversa informa inclinação igual a um. Uma verificação de gradiente nos diz, portanto, se uma regra é a derivada de sua passagem direta, e não se a regra é útil. Execute-a em toda regra que deva ser exata, como a operação de saturação nos exercícios.

<!--en:f0969e75-->
Tenha em mente que um gradiente personalizado substitui a derivada de uma expressão construída a partir de primitivas de tensores já existentes; escrever kernels de GPU personalizados do zero é uma disciplina de sistemas à parte, fora de nosso escopo, embora o :numref:`chap_performance` aborde como maximizar a velocidade usando as primitivas que os frameworks já oferecem.

<!--en:3ba34a95-->
Resta uma pergunta essencial sobre camadas como a `RMSNorm`: sua aritmética de ponto flutuante é realmente segura? Elevar ativações ao quadrado e somá-las pode facilmente sofrer *overflow* em formatos de 16 bits. Na :numref:`sec_numerics`, examinamos diretamente formatos numéricos e treinamento em precisão mista.

<!--en:30ac03ff-->
## Resumo

<!--en:732f25fb-->
Uma camada personalizada é simplesmente uma subclasse do módulo base do framework que implementa uma passagem direta; registrar seus tensores cuida automaticamente da otimização, dos contêineres, dos checkpoints e do posicionamento em dispositivos. Pesos aprendidos são registrados como parâmetros (como no ganho de `RMSNorm`), enquanto tensores fixos não treináveis (como as projeções aleatórias em `RandomFeatures`) são registrados como buffers para que os checkpoints os preservem sem expô-los ao otimizador. Quando a derivada verdadeira de uma operação não é informativa (como no arredondamento), uma regra reversa personalizada como o estimador direto (ou seu atalho de bloqueio de gradiente) permite que o treinamento prossiga. Sempre que uma camada nativa da biblioteca atender à sua especificação, prefira-a pela facilidade de manutenção e pela velocidade de kernels fundidos.

<!--en:2294243a-->
## Exercícios

<!--en:f425b8b5-->
1. [code] **Invariância de escala da RMSNorm.** ● Defina $\epsilon = 0$.
    1. Mostre que $\textrm{RMSNorm}(c\mathbf{x}) = \textrm{RMSNorm}(\mathbf{x})$
       para todo $c > 0$.
    1. Diferencie ambos os lados em relação a $c$ em $c = 1$ e conclua
       que a jacobiana $\mathbf{J}$ da RMSNorm em $\mathbf{x}$ satisfaz
       $\mathbf{J}\mathbf{x} = \mathbf{0}$.
    1. Conclua que o gradiente de qualquer perda em relação à entrada
       $\mathbf{x}$ da RMSNorm é ortogonal a $\mathbf{x}$, e verifique
       isso com diferenciação automática para um $\mathbf{x}$ aleatório e uma
       perda linear aleatória. O que um pequeno passo de gradiente faz com o
       comprimento de $\mathbf{x}$?

<!--en:5f38661c-->
2. [code] **Viés na RMSNorm.** Adicione um viés aprendido opcional $\mathbf{b}$ a
   `RMSNorm` (um deslocamento aplicado após o ganho, restaurando parte do que a
   normalização de camada tinha) e verifique que o arquivo gravado por
   `save_parameters` para um modelo que a contém cresce pelo elemento esperado.
   Em seguida, posicione a camada imediatamente antes de uma camada linear com peso
   $\mathbf{W}$ e viés $\mathbf{c}$, e mostre que $\mathbf{b}$ pode ser
   absorvido em $\mathbf{c}$ sem alterar as saídas. Qual é o
   viés absorvido?

<!--en:6813322e-->
2. [code] **Viés na RMSNorm.** Adicione um viés aprendido opcional $\mathbf{b}$ a
   `RMSNorm` (um deslocamento aplicado após o ganho, restaurando parte do que a
   normalização de camada tinha) e verifique que o dicionário de estado de um modelo que a
   contém cresce pelo elemento esperado. Em seguida, posicione a camada imediatamente antes de uma
   camada linear com peso $\mathbf{W}$ e viés $\mathbf{c}$, e mostre
   que $\mathbf{b}$ pode ser absorvido em $\mathbf{c}$ sem alterar as
   saídas. Qual é o viés absorvido?

<!--en:463044e2-->
2. [code] **Viés na RMSNorm.** Adicione um viés aprendido opcional $\mathbf{b}$ a
   `RMSNorm` (um deslocamento aplicado após o ganho, restaurando parte do que a
   normalização de camada tinha) e verifique que `get_weights` em um modelo que a
   contém cresce pelo elemento esperado. Em seguida, posicione a camada imediatamente antes de uma
   camada linear com peso $\mathbf{W}$ e viés $\mathbf{c}$, e mostre
   que $\mathbf{b}$ pode ser absorvido em $\mathbf{c}$ sem alterar as
   saídas. Qual é o viés absorvido?

<!--en:b70bb4ba-->
2. [code] **Viés na RMSNorm.** Adicione um viés aprendido opcional $\mathbf{b}$ a
   `RMSNorm` (um deslocamento aplicado após o ganho, restaurando parte do que a
   normalização de camada tinha) e verifique que o estado de parâmetros de um modelo
   que a contém cresce pelo elemento esperado. Em seguida, posicione a camada imediatamente
   antes de uma camada linear com peso $\mathbf{W}$ e viés $\mathbf{c}$,
   e mostre que $\mathbf{b}$ pode ser absorvido em $\mathbf{c}$ sem
   alterar as saídas. Qual é o viés absorvido?

<!--en:b0c1b606-->
3. [code] **Atributos aleatórios aproximam um kernel.** Seja $\mathbf{w}$ um vetor com
   elementos normais padrão independentes e seja $b$ uniforme em $[0, 2\pi]$.
    1. Usando
       $\cos\alpha\cos\beta = \frac{1}{2}(\cos(\alpha - \beta) + \cos(\alpha + \beta))$
       e $\mathbb{E}[\cos(\mathbf{w}^\top\mathbf{u})] = \exp(-\|\mathbf{u}\|^2/2)$,
       mostre que os atributos $\mathbf{z}(\mathbf{x})$ de `RandomFeatures`
       satisfazem
       $\mathbb{E}[\mathbf{z}(\mathbf{x})^\top \mathbf{z}(\mathbf{x}')] = \exp(-\|\mathbf{x} - \mathbf{x}'\|^2/2)$
       para qualquer número $D$ de atributos.
    1. Verifique isso numericamente para duas entradas à distância 1, com $D = 10$,
       100, 1000 e 10 000, calculando a média do erro sobre várias camadas para
       cada $D$. Como o erro diminui à medida que $D$ cresce?
    1. Repita o ajuste de $\sin(3x)$ desta seção com $D = 5$ e
       $D = 50$ atributos, e com um modelo linear apenas em $x$ no lugar dos
       atributos aleatórios. Que erro cada modelo atinge, e por quê?

    *Adaptado de :cite:`Rahimi.Recht.2007`.*

<!--en:9b142d6a-->
4. [code] **Limitação por faixa com gradiente personalizado.** Implemente uma
   `autograd.Function` cuja passagem direta seja `mnp.clip(X, lo, hi)` e cuja
   passagem reversa propague o gradiente apenas onde a entrada estiver estritamente dentro do
   intervalo de limitação; `forward` deve salvar `X` com `save_for_backward`. Compare
   seus gradientes com os da operação nativa `mnp.clip` para entradas dentro,
   fora e exatamente na fronteira. Qual convenção a operação nativa
   usa na fronteira?

    *Adaptado do tutorial do PyTorch
    [Learning PyTorch with Examples](https://docs.pytorch.org/tutorials/beginner/pytorch_with_examples.html)
    e do notebook do JAX
    [Custom derivative rules](https://docs.jax.dev/en/latest/notebooks/Custom_derivative_rules_for_Python_code.html).*

<!--en:3d848a36-->
4. [code] **Limitação por faixa com gradiente personalizado.** Implemente uma
   `autograd.Function` cuja passagem direta seja `X.clamp(lo, hi)` e cuja passagem reversa
   propague o gradiente apenas onde a entrada estiver estritamente dentro do intervalo de
   limitação. Compare seus gradientes com os da operação nativa `torch.clamp` para
   entradas dentro, fora e exatamente na fronteira. Qual convenção
   a operação nativa usa na fronteira?

    *Adaptado do tutorial do PyTorch
    [Learning PyTorch with Examples](https://docs.pytorch.org/tutorials/beginner/pytorch_with_examples.html)
    e do notebook do JAX
    [Custom derivative rules](https://docs.jax.dev/en/latest/notebooks/Custom_derivative_rules_for_Python_code.html).*

<!--en:1c134af0-->
4. [code] **Limitação por faixa com gradiente personalizado.** Implemente uma função com
   `@tf.custom_gradient` cuja passagem direta seja `tf.clip_by_value(X, lo,
   hi)` e cuja passagem reversa propague o gradiente apenas onde a entrada estiver
   estritamente dentro do intervalo de limitação; a clausura de gradiente deve capturar `X`.
   Compare seus gradientes com os da operação nativa `tf.clip_by_value` para
   entradas dentro, fora e exatamente na fronteira. Qual convenção
   a operação nativa usa na fronteira?

    *Adaptado do tutorial do PyTorch
    [Learning PyTorch with Examples](https://docs.pytorch.org/tutorials/beginner/pytorch_with_examples.html)
    e do notebook do JAX
    [Custom derivative rules](https://docs.jax.dev/en/latest/notebooks/Custom_derivative_rules_for_Python_code.html).*

<!--en:a3f294e2-->
4. [code] **Limitação por faixa com gradiente personalizado.** Implemente uma função com `custom_vjp`
   cuja passagem direta seja `jnp.clip(X, lo, hi)` e cuja passagem reversa propague
   o gradiente apenas onde a entrada estiver estritamente dentro do intervalo de limitação;
   a regra direta deve salvar `X` como resíduo. Compare seus gradientes com
   os da operação nativa `jnp.clip` para entradas dentro, fora e exatamente na
   fronteira. Qual convenção a operação nativa usa na
   fronteira?

    *Adaptado do tutorial do PyTorch
    [Learning PyTorch with Examples](https://docs.pytorch.org/tutorials/beginner/pytorch_with_examples.html)
    e do notebook do JAX
    [Custom derivative rules](https://docs.jax.dev/en/latest/notebooks/Custom_derivative_rules_for_Python_code.html).*

<!--en:37513a18-->
[Discussões](https://d2l.discourse.group/t/36755)

<!--en:fe4d8bc5-->
Camadas e Funções Personalizadas<br>**módulos sem estado · RMSNorm · RandomFeatures com buffers fixos · passagem reversa personalizada e estimador direto**

<!--en:ee5a19f5-->
::: {.slide title="Por Que Todo Profissional Precisa Estender a Biblioteca"}

<!--en:7a8cd49a-->
[Além das Primitivas Nativas]{.kicker}

<!--en:15df0653-->
- **Defasagem entre pesquisa e bibliotecas:** a *RMSNorm* foi publicada em 2019 e usada no Llama e no Gopher, mas só chegou a algumas das principais bibliotecas anos depois.

<!--en:defb959a-->
- **Composição de primeira classe:** camadas personalizadas precisam expor pesos treináveis aos otimizadores, serializar buffers em checkpoints e migrar entre dispositivos automaticamente.

<!--en:9ef66ea9-->
- **Operações diretas não diferenciáveis:** a quantização de pesos em 4 bits $\text{round}(w)$ tem derivada zero em quase toda parte, exigindo uma passagem reversa substituta personalizada.

<!--en:44b0ab39-->
::: {.slide title="Camadas Personalizadas sem Estado: Herdando do Módulo Base"}

<!--en:f65941c9-->
[Camadas sem Parâmetros]{.kicker}

<!--en:8160ffcd-->
- Uma camada sem estado persistente (`CenteredLayer`) só precisa herdar do módulo base e definir sua passagem direta:

<!--en:be4ebf48-->
::: {.slide title="Camadas sem Estado Compõem-se Dentro de Contêineres Sequenciais"}

<!--en:8d1d4d16-->
[Integração em Contêineres]{.kicker}

<!--en:f8be3352-->
- Como `CenteredLayer` herda a interface de módulo, ela se encaixa diretamente em pipelines sequenciais (`|output.mean()| ≲ 10⁻⁸`):

<!--en:a7e87a17-->
::: {.slide title="RMSNorm: Normalização de Camada pela Raiz Quadrática Média"}

<!--en:968fb60f-->
[Camadas Personalizadas Parametrizadas]{.kicker}

<!--en:4ce1f4b3-->
- **Invariância de escala:** mapeia tanto $(3, 4)$ quanto $(300, 400)$ em $(0.849, 1.131)$ quando $\mathbf{g} = \mathbf{1}$.

<!--en:db13f357-->
- **LayerNorm simplificada:** omite a centralização pela média e o deslocamento por viés em todos os 65 pontos de normalização do Llama 3 8B.

<!--en:3adbd33c-->
::: {.slide title="Visão Geométrica da RMSNorm em Duas Dimensões"}

<!--en:3a4e4bd7-->
[Preservação de Direção e Escalonamento de Eixos]{.kicker}

<!--en:eb7a5f86-->
- **Projeção sobre uma esfera:** dividir por $\text{RMS}(\mathbf{x}) = \|\mathbf{x}\|_2 / \sqrt{d}$ projeta toda semirreta que parte da origem sobre a esfera de raio $\sqrt{d}$ (à esquerda), após o que $\mathbf{g}$ estica a esfera em um elipsoide alinhado aos eixos (à direita).

<!--en:2b4c5e4e-->
::: {.slide title="Implementando a RMSNorm ao Registrar o Parâmetro de Ganho"}

<!--en:8bdb981e-->
[RMSNorm em Código]{.kicker}

<!--en:5c1ba3cc-->
::: {.slide title="O Registro Garante Composição de Ponta a Ponta"}

<!--en:2c265d8f-->
[Verificando Otimização e Serialização]{.kicker}

<!--en:67b158ea-->
- Um passo do SGD afasta `gain` de um; um clone carregado a partir do estado salvo reproduz as saídas bit a bit:

<!--en:a0bd0008-->
::: {.slide title="Verificando uma Camada Personalizada contra uma Implementação Nativa" except="mxnet"}

<!--en:ff2af144-->
[Verificação de Sanidade Numérica]{.kicker}

<!--en:e44bd121-->
- Teste camadas personalizadas contra a versão nativa do framework usando pesos não triviais (`linspace(0.5, 1.5, 8)`):

<!--en:6e946c52-->
::: {.slide title="Testando Camadas Personalizadas Quando Não Existe Equivalente Nativo" only="mxnet"}

<!--en:ff2af144-2-->
[Verificação de Sanidade Numérica]{.kicker}

<!--en:c8f365f4-->
- **Três verificações para qualquer camada inédita:**
  1. **Conferência analítica manual:** verifique a invariância de escala em $(3, 4)$ e $(300, 400) \mapsto (0.849, 1.131)$ com ganho unitário.
  2. **Fluxo de gradiente:** confirme que 1 passo do otimizador afasta todo parâmetro registrado de sua inicialização.
  3. **Ida e volta de serialização:** salve e recarregue em um novo clone e verifique a igualdade exata das saídas.

<!--en:f534a3d6-->
::: {.slide title="Camadas com Estado Fixo: Atributos Aleatórios de Fourier"}

<!--en:6b0c034d-->
[Buffers Não Treináveis em Camadas Personalizadas]{.kicker}

<!--en:2c2d5101-->
- **Aproximação de kernel (Rahimi & Recht, 2007):** $\mathbf{W} \sim \mathcal{N}(0, 1)$ e $\mathbf{b} \sim \mathcal{U}(0, 2\pi)$ fixos aproximam o kernel RBF gaussiano para que uma cabeça linear ajuste alvos não lineares.

<!--en:f4949bc0-->
- **Por que $\mathbf{W}, \mathbf{b}$ devem ser buffers:** o otimizador jamais deve alterá-los, mas os checkpoints precisam salvá-los.

<!--en:4d52d0dc-->
::: {.slide title="Implementando RandomFeatures com Buffers Registrados"}

<!--en:02fa69c4-->
[Buffers em Código]{.kicker}

<!--en:47021609-->
Registramos `W` e `b` como buffers não treináveis:

<!--en:b54a8aa1-->
::: {.slide title="Ajustando sin(3x) com 500 Atributos Aleatórios Fixos"}

<!--en:c4cbf17a-->
[Regressão Linear sobre Atributos Não Lineares]{.kicker}

<!--en:74c99878-->
Empilhar uma única camada linear treinável (`500 -> 1`) sobre `RandomFeatures(1, 500)` ajusta $y = \sin(3x)$ com MSE abaixo de $0.01$, enquanto o Adam mantém intocados os buffers da projeção aleatória:

<!--en:1845c3c9-->
::: {.slide title="Armadilha: Salvar Apenas a Cabeça Linear Destrói o Ajuste"}

<!--en:95028879-->
[Por Que Buffers Devem Entrar no Checkpoint]{.kicker}

<!--en:7a0d7179-->
- Recarregar apenas a cabeça linear em uma nova camada `RandomFeatures` (com $\mathbf{W}', \mathbf{b}'$ aleatórios diferentes) é mais de $100\times$ pior, enquanto carregar o estado completo restaura o ajuste treinado:

<!--en:6d5ffbee-->
::: {.slide title="Quando Derivadas Verdadeiras Falham: Quantização e Arredondamento"}

<!--en:88299513-->
[O Obstáculo do Gradiente Zero]{.kicker}

<!--en:78452938-->
- Como $\text{round}(w)$ é uma função degrau, sua derivada verdadeira é zero em toda parte exceto nos semiiinteiros, congelando os pesos situados atrás do arredondamento:

<!--en:d1a5765a-->
::: {.slide title="O Estimador Direto (STE)"}

<!--en:d4f8e439-->
[Passagens Reversas Substitutas]{.kicker}

<!--en:12e71b1b-->
O **estimador direto** (STE, Bengio et al., 2013) desacopla as passagens direta e reversa:

<!--en:1634f248-->
- **Passagem direta (discreta):** avalia exatamente a função em escada quantizada $y = \text{round}(x)$.

<!--en:badd18b1-->
- **Passagem reversa (substituto identidade):** substitui a derivada nula pela derivada da aplicação identidade ($\frac{\partial y}{\partial x} \gets 1$), repassando inalterados os gradientes recebidos:
  $$\nabla_{\mathbf{x}} L \gets \nabla_{\mathbf{y}} L$$

<!--en:c968979c-->
::: {.slide title="Definindo uma Função Reversa Personalizada"}

<!--en:c2f221d6-->
[Primitivas Personalizadas no Autograd]{.kicker}

<!--en:5dfdc939-->
Quando a regra reversa difere da derivada da passagem direta, definimos explicitamente ambas as direções:

<!--en:a7e71c16-->
::: {.slide title="Treinando Pesos Quantizados com o STE"}

<!--en:e50ed8dc-->
[Otimização Ciente da Quantização]{.kicker}

<!--en:3513c4f8-->
Ajustar um modelo linear de 8 pesos cujos pesos são arredondados para inteiros a cada passagem direta (`w_true` uniforme em $[-7, 7]$) mostra que o STE reduz a perda até próximo da perda dos pesos verdadeiros arredondados, enquanto o arredondamento puro permanece travado no passo 0:

<!--en:1b9fa3bd-->
- **A linha única com stop-gradient:** para um substituto identidade, escrever `X + stop_gradient(round(X) - X)` avalia `round(X)` na ida e diferencia através de `X` na volta sem precisar de uma classe personalizada.

<!--en:d9fa4700-->
::: {.slide title="O Atalho com Stop-Gradient para Substitutos Identidade"}

<!--en:6adb7e79-->
[Implementação do STE em Uma Linha]{.kicker}

<!--en:0976dd65-->
- Verificamos que `X + stop_gradient(round(X) - X)` coincide com nossa função personalizada `RoundSTE` tanto nas saídas diretas quanto nos gradientes reversos:

<!--en:a257c5e5-->
::: {.slide title="Teste de Conceitos: Camadas Personalizadas e Gradientes Substitutos"}

<!--en:26a317d8-->
[Teste de Conceitos]{.kicker}

<!--en:f060d63d-->
Responda a estas três questões de projeto:

<!--en:028570e3-->
1. No Llama 3 8B (32 blocos, largura oculta $d = 4096$), cada bloco possui duas camadas `RMSNorm` mais uma camada `RMSNorm` final antes da cabeça de saída. Quantos parâmetros no total pertencem aos ganhos das camadas `RMSNorm`, e que fração do modelo de 8B eles representam?

<!--en:4baf77c1-->
2. Se você armazenar a matriz aleatória `W` como um simples atributo em `RandomFeatures` em vez de registrá-la como buffer, quais duas falhas ocorrem ao salvar um checkpoint e mover o modelo para uma GPU?

<!--en:1165786c-->
3. Sob o arredondamento direto `round_ste`, qual é o gradiente de $L(\mathbf{w}) = \sum_i (\text{round\_ste}(w_i))^2$ em $\mathbf{w} = (0.9, 1.4, 2.6)$?

<!--en:557b98b6-->
**Respostas:**

<!--en:8917d87d-->
1. **$65 \times 4096 = 266{,}240$ parâmetros ($\approx 0.0033\%$ de 8B):** minúsculos em consumo de memória, mas cruciais para estabilizar cada ramo residual.

<!--en:3c243253-->
2. **Corrupção do checkpoint e falha na GPU:** `W` fica de fora do estado salvo (modelos recarregados sorteiam uma base incompatível) e permanece na CPU quando o modelo migra para a GPU.

<!--en:334a130d-->
3. **$\nabla_{\mathbf{w}} L = 2\,\text{round}(\mathbf{w}) = (2, 2, 6)$:** o quadrado externo usa os valores arredondados da passagem direta $(1, 1, 3)$, enquanto o STE substitui $\text{round}'(w_i) = 0$ por $1$.

<!--en:e2ea0c8f-->
::: {.slide title="Resumo: Camadas e Funções Personalizadas"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:78ece916-->
- **Camadas sem estado e parametrizadas:** herde de `Module` (`CenteredLayer`) e registre pesos treináveis como `Parameter` (`RMSNorm`).

<!--en:e65eab19-->
- **Buffers de estado fixo:** registre tensores não treináveis como buffers (`RandomFeatures`) para que sejam salvos em checkpoints e movidos para GPUs.

<!--en:c8590350-->
- **Gradientes substitutos:** implemente VJPs personalizados (`RoundSTE`) ou a expressão de uma linha `X + stop_gradient(f(X) - X)` para treinar através de operações discretas.
