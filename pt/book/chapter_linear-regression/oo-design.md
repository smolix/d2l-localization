<!--en:8386c2f6-->
# Projeto Orientado a Objetos para Implementação

<!--en:0b062db3-->
Na :numref:`sec_linear_scratch`, implementamos a regressão linear a partir de tensores brutos e a treinamos com uma função autônoma `train` de doze linhas, conectada diretamente a um único modelo e a um único conjunto de dados. À medida que avançarmos para perceptrons multicamadas, redes convolucionais, redes recorrentes e transformers, reescrever carregadores de dados, laços de épocas, acumuladores de médias de métricas e gráficos ao vivo em cada seção soterraria as novas ideias sob código repetitivo de infraestrutura.

<!--en:5bbb8438-->
Para manter o foco na modelagem sem deixar de manter cada linha da estrutura de treinamento transparente e modificável, organizamos a biblioteca `d2l` em torno de três abstrações limpas orientadas a objetos (:numref:`fig_oo_design`), inspiradas em frameworks como o PyTorch Lightning :cite:`Falcon.ea.2019`:

<!--en:2af4f292-->
1. **`Module` (modelos):** armazena parâmetros treináveis, define a passagem direta `forward`, calcula a perda `loss`, especifica `training_step` e `validation_step` e retorna seu otimizador via `configure_optimizers`.

<!--en:c0ea323f-->
2. **`DataModule` (dados):** encapsula o download, o pré-processamento e a divisão do conjunto de dados, expondo os iteráveis `train_dataloader()` e `val_dataloader()`.

<!--en:7565dc6c-->
3. **`Trainer` (laço de treinamento):** conecta qualquer `Module` a qualquer `DataModule`, executando época a época as passagens de treinamento e validação em minilotes, tirando a média das métricas ao longo dos lotes e traçando curvas de aprendizado ao vivo em um `ProgressBoard`.

<!--en:d9bad7a4-->
![As três classes centrais da estrutura de treinamento de `d2l`: `DataModule` fornece minilotes de treinamento e validação, `Module` define o modelo, a perda e o otimizador, e `Trainer` conduz os laços de treinamento e validação.](../img/mdl-linreg-oo-classes.svg)

<!--en:e0ac1db6-->
## Utilitários

<!--en:9605999e-->
Antes de construir as três classes centrais, apresentamos dois pequenos utilitários em Python que mantêm as definições em notebooks legíveis e autocontidas:

<!--en:1896af79-->
1. **`@add_to_class(Class)`:** em um livro-texto ou notebook, apresentar uma classe de 60 linhas em um único bloco gigante de código dificulta explicar cada método à medida que ele surge. O decorador `@add_to_class(Class)` permite definir primeiro o esqueleto da classe e anexar novos métodos a ela de forma incremental em células posteriores de código.

<!--en:96adce25-->
2. **`HyperParameters` (`save_hyperparameters()`):** escrever `self.a = a; self.b = b; ...` no topo de todo método `__init__` é puro código repetitivo. Herdar de `HyperParameters` e chamar `self.save_hyperparameters()` inspeciona o quadro de execução de quem chamou o método e vincula automaticamente cada argumento de `__init__` (exceto os listados em `ignore`) como um atributo em `self`.

<!--en:e994fee1-->
Vamos testá-lo em uma classe simples `A` e em um objeto `a` já instanciado:

<!--en:edd11414-->
Anexamos agora um novo método `do` em uma célula separada. Como o Python resolve métodos na classe no momento da chamada, nossa instância já existente `a` passa imediatamente a ter acesso a `do`:

<!--en:54bd4e3f-->
Nosso segundo utilitário elimina código repetitivo em construtores, que de outro modo ficariam cheios de atribuições como `self.lr = lr` e `self.batch_size = batch_size`. Como a maioria dos argumentos de construtores em aprendizado profundo representa hiperparâmetros, herdamos de `d2l.HyperParameters` e chamamos `self.save_hyperparameters()`, que vincula automaticamente todo argumento do construtor (exceto os listados em `ignore`) como um atributo em `self`. Nos bastidores, ele inspeciona o quadro da pilha de chamadas usando o módulo `inspect` do Python; sua implementação encontra-se na :numref:`sec_utils`.

<!--en:a7b9d20c-->
Todas as classes que construímos no restante desta seção herdam de `HyperParameters`.

<!--en:0281e568-->
## Modelos

<!--en:ce374478-->
A classe `Module` é a classe base de todos os modelos que implementamos. Ela herda tanto do contêiner nativo de redes neurais do framework quanto de `d2l.HyperParameters`. Por padrão:

<!--en:7667c9ac-->
- Chamar `model(X)` invoca `model.forward(X)`.

<!--en:8a22a3a6-->
- `training_step(batch)` passa as características `batch[:-1]` pelo modelo, compara as previsões com os rótulos `batch[-1]` e retorna a perda média do minilote (modelos posteriores poderão retornar um dicionário de métricas contendo `'loss'`).

<!--en:e03db1cb-->
- `validation_step(batch)` calcula a mesma perda em um minilote de dados de validação (e, na :numref:`sec_softmax_scratch`, `Classifier` sobrescreverá `validation_step` para informar tanto `'loss'` quanto `'acc'`).

<!--en:29615dca-->
- A função auxiliar `as_metrics` normaliza qualquer valor de retorno escalar ou dicionário em um dicionário de métricas, para que `Trainer` possa registrar quantidades nomeadas arbitrárias de maneira uniforme.

<!--en:9d0d26c2-->
No MXNet, o contêiner é `nn.Block`.

<!--en:e5df3e7f-->
No PyTorch, o contêiner é `nn.Module`.

<!--en:81762897-->
No TensorFlow, o contêiner é `tf.keras.Model`.

<!--en:1ef8561b-->
No JAX, o contêiner é `nnx.Module` do Flax.

<!--en:1646ff34-->
Por convenção, todo minilote é uma tupla cujo último elemento é o tensor de rótulos e cujos elementos anteriores são as entradas do modelo. Tanto `training_step` quanto `validation_step` desempacotam `*batch[:-1]` em `self(...)`, calculam a perda em relação a `batch[-1]` e simplesmente *retornam* o resultado — sem realizar por conta própria nenhuma impressão, gráfico ou registro. Manter os modelos completamente alheios ao treinador é uma decisão deliberada de projeto: significa que qualquer laço personalizado pode treinar ou avaliar um `Module` sem efeitos colaterais ocultos.

<!--en:1973420a-->
Neste capítulo, cada passo retorna um único escalar: a perda média no minilote. A partir da :numref:`sec_softmax_scratch`, os passos poderão retornar um dicionário que associa nomes de métricas às médias no minilote (incluindo sempre `'loss'`, ao lado de grandezas como `'acc'`). Nossa pequena função auxiliar `as_metrics` normaliza uma perda escalar simples em `{'loss': out}` para que o treinador trate ambos os casos de modo uniforme.

<!--en:af9c78fb-->
### Regressão Linear como um Module

<!--en:8be254f5-->
Para ver como `Module` funciona na prática antes de recorrermos às camadas nativas dos frameworks, encapsulemos nossos parâmetros da regressão linear do zero $(\mathbf{w}, b)$, a passagem direta, a perda quadrática e o atualizador `SGD` do zero em `LinearRegressionScratch(d2l.Module)`:

<!--en:cda42036-->
Em seguida, anexamos `forward` e `loss` — idênticos a `linreg` e `squared_loss` da :numref:`sec_linear_scratch`, lendo simplesmente `self.w` e `self.b` diretamente da instância do modelo.

<!--en:a6686047-->
Depois, encapsulamos nossa regra do zero de atualização do SGD em minilotes em uma classe reutilizável `SGD(d2l.HyperParameters)` e a retornamos a partir de `LinearRegressionScratch.configure_optimizers`:

<!--en:d89ef5f2-->
Por fim, `configure_optimizers` conecta o modelo ao nosso otimizador `SGD`:

<!--en:69e3dc6d-->
Passamos a `SGD` os arrays subjacentes retornados por `.data()`, cujos atributos `.grad` recebem os gradientes durante a retropropagação.

<!--en:864d49c6-->
## Dados

<!--en:44c6f214-->
A classe base `DataModule` é o equivalente de `Module` para conjuntos de dados. Cada subclasse concreta de conjunto de dados implementa `train_dataloader()` e `val_dataloader()` (normalmente delegando ambos a `get_dataloader(train=True/False)`):

<!--en:618e6ee5-->
Empacotemos nosso gerador sintético de regressão da :numref:`sec_synthetic-regression-data` em `SyntheticRegressionData(d2l.DataModule)`. Ele gera de antemão `num_train + num_val` exemplos (1000 de treinamento e 1000 de validação por padrão) para que `Trainer` possa acompanhar tanto a perda de treinamento quanto a perda retida de validação ao final de cada época:

<!--en:0bf27647-->
### Um Carregador para Cada Época

<!--en:1be1b249-->
Dentro de `get_dataloader`, queremos um objeto que possa ser percorrido uma vez por época — reembaralhando a divisão de treinamento no início de cada época enquanto lê a divisão de validação em ordem determinística. Um método `get_tensorloader` constrói esse objeto a partir dos tensores da divisão.

<!--en:906a7b29-->
Escrevemos esse objeto do zero como uma classe `ArrayLoader`, encapsulando nossa lógica de permutação de índices fatia a fatia da :numref:`sec_linear_scratch`:

<!--en:3f5404da-->
`TensorDataset` alinha os tensores ao longo de seu primeiro eixo (o dos exemplos), e `DataLoader` os fatia em minilotes, reembaralhando automaticamente a cada passagem sempre que `shuffle=True`.

<!--en:f3d180ce-->
`from_tensor_slices` pareia exemplos entre os tensores, `shuffle` amostra de um buffer (usando o tamanho total da divisão para embaralhamentos uniformes no treinamento e `1` para preservar a ordem na validação) e `batch` agrupa os exemplos em minilotes.

<!--en:8a44c864-->
`get_tensorloader` fatia a divisão solicitada e encapsula os tensores em um `ArrayLoader`.

<!--en:0c2236b3-->
`get_tensorloader` fatia a divisão solicitada e encapsula os tensores em um `ArrayLoader` (ao contrário de `DataLoader` do Gluon, que monta minilotes uma amostra por vez, `ArrayLoader` busca um lote inteiro com uma única fatia vetorizada por tensor).

<!--en:2fb4a44d-->
Agora `SyntheticRegressionData.get_dataloader` tem apenas duas linhas: fatia a divisão de treinamento ou a de validação e delega o restante a `get_tensorloader`:

<!--en:0e6b5e14-->
Instanciemos nosso conjunto de dados sintético e repitamos o teste de duas passagens que havia derrubado nosso gerador simples anteriormente:

<!--en:6b833440-->
Desta vez, ambas as passagens produzem todos os $32$ minilotes (terminando com o lote restante de $8$ exemplos), e cada passagem começa em uma nova ordem aleatória. Melhor ainda, podemos consultar `len(loader)` diretamente sem iterar pelo conjunto de dados:

<!--en:4723154f-->
## Treinamento

<!--en:0148ef68-->
### O Laço de Treinamento e o Histórico

<!--en:f912df6a-->
Construímos agora `Trainer`, o motor que conecta um `Module` a um `DataModule`. Chamar `trainer.fit(model, data)` prepara os carregadores de dados, conecta o modelo e seu otimizador e executa `max_epochs` passagens. Em cada época, `fit_epoch` percorre os minilotes de treinamento (atualizando os parâmetros e acumulando a média das métricas de treinamento) e chama em seguida `validate` sobre os minilotes de validação, registrando as médias da época em `self.history` e atualizando ao vivo um gráfico em `ProgressBoard`:

<!--en:7bbf9706-->
Para dar suporte a escalonadores de taxa de aprendizado na :numref:`sec_scheduler`, `prepare_optimizer` também desempacota uma tupla opcional `(optimizer, scheduler)` quando retornada por `configure_optimizers`.

<!--en:ff8d32c8-->
`prepare_model` cria duas visões do modelo que compartilham parâmetros — uma para treinamento e outra para avaliação — para que camadas como dropout e normalização em lote se comportem adequadamente em cada modo. `prepare_optimizer` encapsula a transformação de gradientes do Optax em `nnx.Optimizer`, armazenando em cache a estrutura da transformação para que chamadas repetidas de ajuste reutilizem kernels JIT compilados.

<!--en:14782a83-->
O método `fit(model, data)` implementa o mesmo laço externo da função `train` da :numref:`sec_linear_scratch`. Após executar os três métodos de preparação, ele percorre `max_epochs` épocas: em cada época, `fit_epoch()` varre o carregador de treinamento e retorna as métricas médias de treinamento, `validate()` avalia o carregador de validação (quando presente) e `record()` registra e traça ambas.

<!--en:31b6a56c-->
Observe que `fit` expõe o número da época corrente em `self.epoch` e nada retorna diretamente — todas as curvas registradas ficam em `trainer.history`, um dicionário de listas indexado pela divisão e pelo nome da métrica (`'train_loss'`, `'val_loss'` e, mais adiante, `'val_acc'`). Assim, `trainer.history['val_loss'][-1]` recupera de imediato a perda final de validação. Ordenar `'loss'` em primeiro lugar garante cores consistentes para as curvas no painel de progresso entre diferentes modelos.

<!--en:05d75079-->
As duas curvas não são desenhadas nas mesmas coordenadas horizontais, e a :numref:`fig_oo_epoch_timeline` mostra o porquê. A perda de treinamento da época $e$ é uma média sobre todos os passos de minilote daquela época, cada um avaliado com parâmetros diferentes; por isso, `fit` a desenha no meio da época, em $e + \frac{1}{2}$. Já a perda de validação é calculada uma única vez, com os parâmetros ao término da época, sendo desenhada em $e + 1$.

<!--en:632290d1-->
![Uma época no painel de progresso. As perdas dos minilotes individuais (cinza) caem conforme os parâmetros melhoram; sua média é a perda de treinamento, traçada em $e + \frac{1}{2}$. A perda de validação é calculada com os parâmetros do fim da época e traçada em $e + 1$.](../img/mdl-linreg-epoch-timeline.svg)

<!--en:2c64989a-->
### Médias da Época

<!--en:28577fae-->
Como o último minilote de uma época costuma ser menor que `batch_size` (por exemplo, $1{,}000 = 31 \times 32 + 8$), uma média simples não ponderada das perdas médias por lote daria aos 8 exemplos do lote final exatamente o mesmo peso que aos 32 exemplos de cada lote anterior. Nosso utilitário `Averager` acumula a métrica de cada lote ponderada pelo seu tamanho `n`, de modo que `avg.mean()` retorna sempre a média exata por exemplo em toda a divisão:

<!--en:b55ca022-->
### Passagens de Treinamento e Validação

<!--en:58703ff3-->
Em seguida, `validate` e `fit_epoch` executam os laços por lote de validação e treinamento em nossos quatro frameworks (já com corte opcional de gradiente `gradient_clip_val` pronto para as redes recorrentes no :numref:`chap_rnn`):

<!--en:b1645821-->
Como exatamente este treinador executará todos os modelos ao longo do restante do livro, ele é um pouco mais extenso do que a regressão linear pura exigiria — mas seu núcleo algorítmico continua sendo exatamente o ciclo de quatro etapas do SGD da :numref:`fig_linreg_sgd_cycle` (passagem direta, perda, passagem reversa e atualização dos parâmetros), acrescido de alguns ganchos voltados para capítulos futuros que permanecem inativos aqui.

<!--en:d6deb0fb-->
Os dois blocos `if` são ganchos para corte de gradiente e escalonadores de taxa de aprendizado. Chamar `.detach()` antes de passar métricas a `Averager` evita que a soma acumulada da perda retenha na memória o grafo computacional de cada minilote, e `model.train()`/`model.eval()` alternam o modo de camadas como dropout e normalização em lote quando as introduzirmos.

<!--en:d3592d43-->
`self.optim.step(1)` passa tamanho de lote `1` porque nossa perda já é uma média no minilote. Chamar `wait_to_read()` na perda do lote anterior mantém o Python no máximo um minilote à frente do backend assíncrono do MXNet, delimitando o uso de memória.

<!--en:afdeaf52-->
Como executar operações do TensorFlow imediatamente uma a uma a partir do Python gera alta sobrecarga, esta sobrescrita de `prepare_model` roda uma passagem direta auxiliar (para que o Keras materialize todas as variáveis das camadas) e encapsula `train_step` e `val_step` com `tf.function`, compilando-os em grafos fundidos rápidos.

<!--en:28744b54-->
Decorar `_trainer_train_step` e `_trainer_validation_step` com `@nnx.jit` compila a passagem direta, a perda, o gradiente e a atualização do otimizador em um único cálculo XLA fundido. Passar `has_aux=True` permite que `nnx.grad` diferencie `out['loss']` retornando simultaneamente o dicionário completo de métricas junto com os gradientes.

<!--en:7a93eb4e-->
### O Painel de Progresso

<!--en:66310bc6-->
Por fim, `ProgressBoard` renderiza ao vivo curvas de aprendizado época a época durante a execução do notebook (e pode ser silenciado via `trainer.board.display = False` sempre que executarmos varreduras silenciosas):

<!--en:765b63c7-->
## Treinando a Regressão Linear Novamente

<!--en:cc6c6283-->
Testemos de ponta a ponta nossas classes recém-montadas `Module`, `DataModule` e `Trainer` treinando `LinearRegressionScratch` em `SyntheticRegressionData` por 10 épocas e verificando os parâmetros recuperados:

<!--en:577e31cd-->
A perda de validação percorre exatamente a mesma trajetória que na :numref:`sec_linear_scratch`, caindo cerca de $7\times$ por época até atingir o piso de ruído perto de $5 \times 10^{-5}$, com a curva de treinamento sobreposta a ela (com apenas $3$ parâmetros e $1{,}000$ exemplos, o modelo praticamente não memoriza ruído dos rótulos). Verifiquemos numericamente a perda final de validação e os erros na recuperação dos parâmetros:

<!--en:592cd636-->
Tanto a perda de treinamento quanto a de validação caem suavemente até o piso de ruído de $0.00005$, e os parâmetros recuperados coincidem com $(\mathbf{w}^*, b^*)$ na casa do milésimo, confirmando que nossa estrutura orientada a objetos reproduz nosso laço autônomo do zero enquanto liberta os próximos capítulos de código repetitivo. Na :numref:`sec_linear_concise`, damos o próximo passo e substituímos nossos tensores manuais, a perda quadrática e a classe `SGD` pelas camadas, perdas e otimizadores nativos de cada framework.

<!--en:30ac03ff-->
## Resumo

<!--en:9fc407f6-->
Para manter os capítulos seguintes focados na modelagem em vez de código repetitivo de treinamento, a biblioteca `d2l` separa modelos (`Module`), conjuntos de dados (`DataModule`) e laços de otimização (`Trainer`), apoiados por `@add_to_class`, `HyperParameters`, `Averager` e `ProgressBoard`. `DataModule` retorna carregadores para múltiplas épocas que reembaralham os exemplos de treinamento a cada passagem sem se esgotarem após uma única época, enquanto `Averager` pondera a métrica de cada minilote pela sua contagem de exemplos para que lotes finais parciais nunca distorçam as médias da época. Como `Module` expõe um contrato limpo baseado em valores de retorno (`training_step`, `validation_step` e `configure_optimizers`), qualquer modelo — seja construído a partir de tensores brutos como `LinearRegressionScratch` ou a partir de camadas de frameworks — treina e valida por meio da mesma chamada `trainer.fit(model, data)`.

<!--en:2294243a-->
## Exercícios

<!--en:6a4b1d05-->
1. **Lendo as curvas de treinamento.** O treinador desenha a perda média de treinamento de cada época no meio da época e a perda de validação ao seu final.
    1. No início do treinamento, a curva de treinamento costuma ficar acima da curva de validação, embora ambos os conjuntos de exemplos venham da mesma distribuição. Explique o porquê a partir da maneira como as duas médias são calculadas.
    1. Suponha que `fit` calculasse a perda de treinamento como a de validação, usando os parâmetros do final de cada época. Quanto isso custaria por época, e o que mediria então a diferença entre as duas curvas?

<!--en:624bce41-->
1. [code] **Parada antecipada.** Treinar por um número fixo de épocas pode interromper cedo demais ou tarde demais. Escreva uma subclasse de `d2l.Trainer` cujo `fit` encerre o treinamento assim que a perda de validação não diminuir por `patience` épocas consecutivas, decidindo apenas com base em `self.history`. Explique por que nenhuma classe de modelo ou de conjunto de dados precisa mudar. Teste seu treinador nos dados sintéticos de regressão com um valor grande de `max_epochs`.

<!--en:2d23c93c-->
1. [code] **Lei de Planck.** ● Os mesmos `Module` e `Trainer` ajustam qualquer modelo cuja perda possa ser diferenciada, não apenas modelos lineares. Use a [lei de Planck](https://en.wikipedia.org/wiki/Planck%27s_law) para determinar a temperatura de um corpo negro a partir de medições de sua radiância espectral em diversos comprimentos de onda. A radiância espectral é

    $$B(\lambda, T) = \frac{2 hc^2}{\lambda^5} \cdot \left(\exp \frac{h c}{\lambda k T} - 1\right)^{-1},$$

    em que $\lambda$ é o comprimento de onda, $T$ é a temperatura, $c$ é a velocidade da luz, $h$ é a constante de Planck e $k$ é a constante de Boltzmann. Gere medições em uma temperatura $T$ conhecida; em seguida, escreva uma subclasse de `d2l.Module` cujo `forward` calcule $B(\lambda, T)$ tendo $T$ como único parâmetro e ajuste-a com `d2l.Trainer`. Escolha unidades nas quais $B$ e $T$ sejam de ordem um antes de ajustar.

<!--en:5d2b6e53-->
1. **Um último minilote parcial.** Com 1000 exemplos por divisão e `batch_size=32`, cada carregador encerra uma passagem com um minilote parcial de 8 exemplos. `ArrayLoader` o descarta quando recebe `drop_last=True`. O carregador de treinamento reembaralha a cada época, ao passo que o carregador de validação lê em ordem fixa. Para cada carregador, indique quais exemplos um minilote parcial descartado deixa de fora ao longo de muitas épocas, e decida para qual carregador o descarte é aceitável.

<!--en:33781f8f-->
1. **Um último minilote parcial.** Com 1000 exemplos por divisão e `batch_size=32`, cada carregador encerra uma passagem com um minilote parcial de 8 exemplos. `DataLoader` o descarta quando recebe `drop_last=True`. O carregador de treinamento reembaralha a cada época, ao passo que o carregador de validação lê em ordem fixa. Para cada carregador, indique quais exemplos um minilote parcial descartado deixa de fora ao longo de muitas épocas, e decida para qual carregador o descarte é aceitável.

<!--en:cce5d52f-->
1. **Um último minilote parcial.** Com 1000 exemplos por divisão e `batch_size=32`, cada carregador encerra uma passagem com um minilote parcial de 8 exemplos. `Dataset.batch` o descarta quando recebe `drop_remainder=True`. O carregador de treinamento reembaralha a cada época, ao passo que o carregador de validação lê em ordem fixa. Para cada carregador, indique quais exemplos um minilote parcial descartado deixa de fora ao longo de muitas épocas, e decida para qual carregador o descarte é aceitável.

<!--en:4b4306cb-->
1. **Um último minilote parcial.** Com 1000 exemplos por divisão e `batch_size=32`, cada carregador encerra uma passagem com um minilote parcial de 8 exemplos. `ArrayLoader` o descarta quando recebe `drop_last=True`.
    1. O carregador de treinamento reembaralha a cada época, ao passo que o carregador de validação lê em ordem fixa. Para cada carregador, indique quais exemplos um minilote parcial descartado deixa de fora ao longo de muitas épocas, e decida para qual carregador o descarte é aceitável.
    1. Um passo compilado é recompilado uma vez para cada nova forma de entrada. Conte as compilações dos passos de treinamento e de validação que manter o minilote parcial provoca ao longo de dez épocas, e compare seu custo com o de descartar 8 exemplos em cada época.

<!--en:3a961683-->
1. [code] **Geração sob demanda.** Escreva uma subclasse de `DataModule` que não armazene $\mathbf{X}$ nem $\mathbf{y}$. Em vez disso, seu carregador de treinamento sorteia cada minilote diretamente do processo gerador de dados no momento em que o minilote é solicitado.
    1. Um fluxo de novos minilotes não tem fim natural, mas `Trainer` só encerra uma época quando uma passagem pelo carregador de treinamento chega ao fim. Decida quantos minilotes uma época deve produzir, faça cada passagem parar ali e faça `len` retornar esse número.
    1. Decida se o carregador de validação também deve sortear novos exemplos a cada passagem e implemente sua escolha. Justifique-a com base na finalidade da perda de validação.

<!--en:5dc98cd0-->
[Discussões](https://d2l.discourse.group/t/6645)

<!--en:739cd97c-->
[Discussões](https://d2l.discourse.group/t/6646)

<!--en:44c2b62f-->
[Discussões](https://d2l.discourse.group/t/6647)

<!--en:08edde1e-->
[Discussões](https://d2l.discourse.group/t/17974)

<!--en:e5b5c54b-->
Projeto Orientado a Objetos para Aprendizado Profundo<br>
**Module · DataModule · Trainer · carregadores de dados reutilizáveis · médias por época ponderadas pelo tamanho**

<!--en:24b7cb33-->
::: {.slide title="Por Que Desacoplar Modelos, Conjuntos de Dados e Laços de Treinamento?"}

<!--en:2159915a-->
[Motivação de Arquitetura de Software]{.kicker}

<!--en:d6119c66-->
- **Separação de responsabilidades:** fatorar cada experimento em `DataModule`, `Module` e `Trainer` substitui $N \times M$ laços duplicados por uma única estrutura reutilizável.

<!--en:95f8802d-->
::: {.slide title="As Três Abstrações Centrais da Estrutura d2l"}

<!--en:3031be70-->
[Responsabilidades e Interfaces das Classes]{.kicker}

<!--en:0015a5f9-->
- **`DataModule` (dados):** armazena arrays/arquivos brutos e índices das divisões, expondo `train_dataloader()` e `val_dataloader()`.

<!--en:e7624856-->
- **`Module` (modelos):** armazena parâmetros e camadas treináveis, definindo `forward(X)`, `loss(y_hat, y)`, `training_step(batch)` e `configure_optimizers()`.

<!--en:bef8dc3f-->
- **`Trainer` (laço de treinamento):** conecta qualquer `Module` a qualquer `DataModule` via `fit(model, data)`, conduzindo `fit_epoch()`, `validate()` e `ProgressBoard`.

<!--en:382a5a0c-->
::: {.slide title="Utilitários para Notebooks: add_to_class e HyperParameters"}

<!--en:bc5c4d5b-->
[Código Literário Limpo]{.kicker}

<!--en:102beca0-->
- **Métodos incrementais e vinculação automática:** `@add_to_class(Class)` anexa métodos ao longo das células do notebook, enquanto `self.save_hyperparameters()` vincula automaticamente os argumentos de `__init__` em `self`.

<!--en:6c275772-->
::: {.slide title="O Contrato da Classe Base Module"}

<!--en:b212bab0-->
[Abstração de Modelos]{.kicker}

<!--en:d7992e53-->
- **Passagem direta e perda (`forward`, `loss`):** `forward(X)` delega a `self.net(X)` por padrão; `loss(y_hat, y)` calcula a função objetivo escalar por minilote.

<!--en:33b56be3-->
- **Ganchos de passo (`training_step`, `validation_step`):** desempacotam `*batch[:-1]` e `batch[-1]` e retornam uma perda escalar ou um dicionário de métricas (normalizado via `as_metrics`).

<!--en:e5f12b1c-->
- **Zero acoplamento com o treinador:** os modelos nunca imprimem, traçam gráficos nem alteram diretamente o estado do treinador.

<!--en:100fd718-->
::: {.slide title="Empacotando a Regressão Linear do Zero em um Module"}

<!--en:7bdb6108-->
[LinearRegressionScratch]{.kicker}

<!--en:24303e99-->
- **Registro de parâmetros:** registrar os tensores brutos como parâmetros do módulo os torna visíveis para cálculo de gradientes e transferência entre dispositivos.

<!--en:68c31b57-->
::: {.slide title="Empacotando Nossa Atualização SGD do Zero em um Otimizador"}

<!--en:5f6c4845-->
[A Interface do Otimizador]{.kicker}

<!--en:7e42a01e-->
::: {.slide title="DataModule e Carregadores Reutilizáveis para Múltiplas Épocas"}

<!--en:02d2af58-->
[Abstração do Pipeline de Dados]{.kicker}

<!--en:e65b50a9-->
- **Por que um carregador reutilizável supera um gerador simples:** um gerador `yield` do Python se esgota após a época 1, ao passo que o carregador retornado por `get_tensorloader` cria um novo iterador reembaralhado a cada época e oferece `len(loader)` em tempo $O(1)$.

<!--en:faca8514-->
::: {.slide title="Verificando o Reembaralhamento em Múltiplas Épocas nos Dados Sintéticos"}

<!--en:d02844cd-->
[Comportamento do Carregador]{.kicker}

<!--en:a3a581aa-->
Chamar `data.train_dataloader()` retorna um carregador reutilizável que produz $32$ minilotes (terminando com o lote restante de $8$ exemplos) em cada passagem, começando com uma nova permutação aleatória a cada época:

<!--en:bcb854fa-->
::: {.slide title="Armadilha: Médias Não Ponderadas de Lotes Distorcem as Médias da Época"}

<!--en:c009d88e-->
[Médias da Época Ponderadas pelo Tamanho]{.kicker}

<!--en:fdb261a1-->
- **Ponderação exata por exemplo:** como $1{,}000 = 31 \times 32 + 8$, uma média não ponderada dá peso $4\times$ maior aos últimos 8 exemplos; `Averager` pondera cada lote pelo seu tamanho $n_b$.

<!--en:edffc034-->
::: {.slide title="O Laço Externo de Trainer e o Histórico por Época"}

<!--en:1de2fa9e-->
[Conduzindo o Ciclo de Treinamento]{.kicker}

<!--en:b7167d82-->
::: {.slide title="Onde Caem os Pontos de Treinamento e de Validação"}

<!--en:1de2fa9e-2-->
[Conduzindo o Ciclo de Treinamento]{.kicker}

<!--en:302be3c1-->
- **Coordenadas no meio vs. no fim da época:** `fit_epoch()` tira a média da perda de treinamento ao longo das atualizações e a traça em $x = \text{epoch} + 0.5$, ao passo que `validate()` avalia os pesos do final da época em $x = \text{epoch} + 1.0$.

<!--en:2f1fd1ab-->
::: {.slide title="Dentro de fit_epoch e validate: O Núcleo de Quatro Etapas" only="pytorch"}

<!--en:8a0d2cde-->
[Execução por Minilote]{.kicker}

<!--en:6af99427-->
- **Desanexação do grafo:** chamar `.detach()` nas métricas registradas libera imediatamente o grafo de autograd de cada lote.

<!--en:3d542247-->
::: {.slide title="Dentro de fit_epoch e validate: O Núcleo de Quatro Etapas" only="tensorflow"}

<!--en:8a0d2cde-2-->
[Execução por Minilote]{.kicker}

<!--en:cb8e9d7a-->
- **Passo compilado:** `train_step` registra a passagem direta sob `tf.GradientTape`, calcula os gradientes e os aplica; `prepare_model` o encapsula em `tf.function`, executando todo o passo como um único grafo compilado.

<!--en:631dc0d5-->
- **Laço externo enxuto:** `fit_epoch` apenas alimenta os minilotes ao passo compilado e adiciona cada métrica retornada ao `Averager` ponderado pelo tamanho.

<!--en:5df5e3b0-->
::: {.slide title="Dentro de fit_epoch e validate: O Núcleo de Quatro Etapas" only="jax"}

<!--en:8a0d2cde-3-->
[Execução por Minilote]{.kicker}

<!--en:84f6b25e-->
- **Passo compilado:** `_trainer_train_step` calcula a perda e os gradientes com `nnx.grad(..., has_aux=True)` e atualiza o otimizador, tudo dentro de um único cálculo XLA compilado com `@nnx.jit`.

<!--en:631dc0d5-2-->
- **Laço externo enxuto:** `fit_epoch` apenas alimenta os minilotes ao passo compilado e adiciona cada métrica retornada ao `Averager` ponderado pelo tamanho.

<!--en:a9f2a183-->
::: {.slide title="Dentro de fit_epoch e validate: O Núcleo de Quatro Etapas" only="mxnet"}

<!--en:8a0d2cde-4-->
[Execução por Minilote]{.kicker}

<!--en:38b18b6b-->
- **Quatro etapas por minilote:** `fit_epoch` registra a passagem direta e a perda sob `autograd.record()`, chama `backward()` e aplica `self.optim.step(1)` (nossa perda já é uma média no minilote).

<!--en:af558fee-->
- **Assincronia delimitada:** aguardar a perda do lote anterior (`wait_to_read()`) mantém o Python no máximo um minilote à frente do backend assíncrono do MXNet.

<!--en:fcf6b2de-->
::: {.slide title="A Interface de Gráficos ao Vivo ProgressBoard"}

<!--en:6db02ea3-->
[Visualizando o Progresso do Treinamento]{.kicker}

<!--en:32e1a467-->
`ProgressBoard` redesenha no próprio local as curvas de treinamento e validação ao vivo:

<!--en:93e741a1-->
::: {.slide title="ProgressBoard: Coordenadas do Gráfico e Modo Silencioso"}

<!--en:6db02ea3-2-->
[Visualizando o Progresso do Treinamento]{.kicker}

<!--en:08aecc6d-->
- **Treinamento no meio da época vs. validação no fim da época:** traçar `'train_loss'` em $x = \text{epoch} + 0.5$ e `'val_loss'` em $x = \text{epoch} + 1.0$ alinha cada curva ao instante médio em que seus parâmetros foram avaliados.

<!--en:7ed3a992-->
- **Modo silencioso / varredura:** definir `trainer.board.display = False` desativa a renderização da figura enquanto continua preenchendo `trainer.history` em varreduras de hiperparâmetros.

<!--en:fa6aa5b5-->
::: {.slide title="Verificação de Ponta a Ponta: Treinando LinearRegressionScratch"}

<!--en:967cbd68-->
[Reproduzindo o Benchmark do Zero]{.kicker}

<!--en:d9af4fa1-->
`Trainer(max_epochs=10)` sobre `LinearRegressionScratch(2, lr=0.03)` reproduz a convergência de $7\times$ por época e a recuperação dos parâmetros dentro de cerca de $10^{-3}$:

<!--en:800146c7-->
- **Curvas sobrepostas de treinamento e validação:** com apenas $3$ parâmetros e $1{,}000$ exemplos, a memorização é impossível e a perda de validação acompanha a perda de treinamento até $\sigma^2/2 = 5 \times 10^{-5}$.

<!--en:02706483-->
- **Pronto para a implementação concisa:** a próxima seção substitui pelas camadas, perdas e otimizadores nativos sem alterar `SyntheticRegressionData` nem `Trainer`.

<!--en:e68e959b-->
::: {.slide title="Teste de Conceitos: Matemática de Averager, Instantes das Curvas e Projeto"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:3ae10682-->
Teste seu domínio da estrutura orientada a objetos de treinamento nestas três questões:

<!--en:9e3959c9-->
1. **Cálculo ponderado pelo tamanho em `Averager`:** em $1{,}000$ exemplos de validação divididos em minilotes de $32$ ($31$ lotes de $32$ e $1$ lote de $8$), suponha que os $31$ lotes completos tenham perda média $0.010$ cada um, enquanto o lote final de $8$ exemplos tenha perda média $0.050$. Qual média da época `Averager` informa, e qual valor informaria uma média não ponderada das $32$ médias por lote?

<!--en:fba5f9f5-->
2. **Por que a perda de treinamento fica acima da perda de validação no início:** na época 1, por que a perda de treinamento traçada costuma ficar *acima* da perda de validação mesmo quando ambas as divisões vêm exatamente da mesma distribuição?

<!--en:47c1a7fb-->
3. **Onde estender:** qual classe e qual método você modifica para (a) informar a acurácia de classificação junto com a perda, (b) trocar do SGD para o Adam ou (c) adicionar parada antecipada quando a perda de validação estabiliza?

<!--en:557b98b6-->
**Respostas:**

<!--en:e6257a93-->
1. `Averager` informa $(992 \times 0.010 + 8 \times 0.050) / 1000 = 0.01032$. A média não ponderada entre lotes informa $(31 \times 0.010 + 1 \times 0.050) / 32 = 0.01125$ — uma superestimação de $9\%$, pois os $8$ exemplos ruidosos recebem $4\times$ seu peso real.

<!--en:f59e697a-->
2. `fit_epoch()` tira a média da perda de treinamento ao longo da época (começando na perda inicial elevada do passo 1, traçada em $x = 0.5$), ao passo que `validate()` avalia o modelo *depois* que todos os $32$ passos de gradiente da época já reduziram a perda (traçada em $x = 1.0$).

<!--en:4b7f4aae-->
3. (a) Sobrescreva `Module.validation_step` para retornar `{'loss': ..., 'acc': ...}`; (b) altere `Module.configure_optimizers`; (c) crie uma subclasse de `Trainer.fit` uma única vez para inspecionar `self.history['val_loss']` — nenhuma classe de modelo ou de conjunto de dados precisa mudar.

<!--en:ba43a2dd-->
::: {.slide title="Resumo e Principais Conclusões"}

<!--en:d018528e-->
[Resumo]{.kicker}

<!--en:81abff0c-->
| Classe / utilitário | Responsabilidade central | Principal armadilha evitada | Contrato com o restante do livro |

<!--en:40fdfbb0-->
| **`@add_to_class` e `HyperParameters`** | Vinculação incremental de métodos; atribuição automática de `self.<arg>` | Elimina células monolíticas de 60 linhas e código repetitivo em construtores | Herdado por todo `Module`, `DataModule` e `Trainer` |

<!--en:259780c9-->
| **`d2l.Module`** | Armazena parâmetros, `forward`, `loss`, `training_step`, otimizador | Contrato puro de retorno (`as_metrics`) mantém modelos desacoplados do registro | Classe base de todas as redes neurais do livro |

<!--en:6c57f313-->
| **`d2l.DataModule`** | Encapsula divisões e retorna carregadores reutilizáveis para múltiplas épocas | Evita exaustão silenciosa de geradores de passagem única após a época 1 | Classe base para dados sintéticos, tabulares, de visão e sequenciais |

<!--en:1ab03b7c-->
| **`d2l.Averager`** | Acumula $\sum_b n_b \bar{L}_b / \sum_b n_b$ no dispositivo | Impede que minilotes finais parciais ($n_B < |\mathcal{B}|$) distorçam médias da época | Usado dentro de `fit_epoch` e `validate` em todas as tarefas |

<!--en:e5735b51-->
| **`d2l.Trainer`** | Executa laços de épocas, registra `history` e `ProgressBoard` | Impede que métricas registradas retenham o grafo de gradientes de cada lote | Ajusta qualquer `Module` a qualquer `DataModule` via `trainer.fit(model, data)` |
