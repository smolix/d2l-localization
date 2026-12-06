<!--en:38c9d41c-->
# Implementação da Regressão Softmax

<!--en:263d3f8d-->
Assim como implementamos a regressão linear tanto do zero quanto de forma concisa no :numref:`chap_regression`, construímos agora a regressão softmax no Fashion-MNIST das duas maneiras. Partimos de tensores brutos — implementando o softmax por linha, a perda de entropia cruzada vetorizada e os parâmetros de `SoftmaxRegressionScratch` ($\mathbf{W} \in \mathbb{R}^{784 \times 10}, \mathbf{b} \in \mathbb{R}^{10}$) ao lado da classe base reutilizável `Classifier(d2l.Module)` —, treinamos até aproximadamente $83\%$ de acurácia de validação e inspecionamos o que o modelo linear aprendeu por meio de sua matriz de confusão de $10 \times 10$ e de seus gabaritos de pesos de $28 \times 28$. Na :numref:`sec_softmax_concise`, substituímos em seguida os tensores manuais e a limitação (clamping) de probabilidades por uma camada linear nativa e uma perda de entropia cruzada *log-sum-exp* deslocada, calculada diretamente a partir dos logits brutos, eliminando de uma só vez o overflow e o underflow de ponto flutuante.

<!--en:bbc94b68-->
## O Softmax

<!--en:a55f96a7-->
### Normalizando Cada Linha

<!--en:22fbe1e5-->
Para um minilote de $n$ exemplos, os logits formam uma matriz $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$ de $n \times q$ (:numref:`subsec_softmax_vectorization`). O softmax normaliza cada linha de forma independente:

<!--en:02183d31-->
No código, exponenciamos `O`, somamos ao longo das colunas (`axis=1`) com `keepdims=True` para que as somas das linhas mantenham a forma `(n, 1)` e dividimos via broadcasting:

<!--en:5578b840-->
Façamos uma verificação rápida de `softmax` em duas linhas: os logits de gato/galinha/cachorro $(1.0, 2.2, 0.3)$ da :numref:`sec_softmax` e uma linha com três zeros idênticos.

<!--en:2156f2af-->
### Overflow

<!--en:eefbb4e0-->
Por que você nunca deve colocar essa fórmula de três linhas de `softmax` em produção? Porque, em ponto flutuante de 32 bits (`float32`), os números atingem o limite perto de $3.4 \times 10^{38}$, de modo que $\exp(o)$ sofre overflow para `inf` assim que $o > 88.7$. Passe a `softmax` os logits $(1000, 0, 0)$ e $\infty / \infty$ resulta em `NaN`, embora a distribuição de probabilidade verdadeira seja $(1, 0, 0)$ na precisão de máquina.

<!--en:ce8434c9-->
Como demonstramos na :numref:`sec_softmax`, o softmax é invariante ao deslocamento de todos os logits de uma linha pela mesma constante. Subtrair o máximo da linha $o_{\max} = \max_k o_k$ antes de exponenciar garante que cada expoente $o_j - o_{\max}$ seja $\leq 0$ (e que o maior seja $0$), tornando o overflow impossível. O softmax nativo de todos os frameworks aplica esse deslocamento internamente:

<!--en:6114b4ad-->
Em nossa execução do zero no Fashion-MNIST abaixo, os valores de pixel estão em $[0, 1]$ e os pesos permanecem pequenos, de modo que `softmax` não sofre overflow durante o treinamento; contudo, o deslocamento por si só ainda deixa logits muito negativos vulneráveis ao *underflow* ($\exp(-200) = 0.0$ em float32, transformando $\log 0$ em $-\infty$). Na :numref:`sec_softmax_concise` adiante, eliminamos ambos os riscos de forma permanente ao fundir o softmax e o logaritmo no espaço logarítmico.

<!--en:0860e30f-->
## Perda e Acurácia

<!--en:1fa8011d-->
### Dois Usos dos Logits

<!--en:72aa17fc-->
Enquanto a descida de gradiente otimiza a perda suave de entropia cruzada, avaliamos um classificador por sua *acurácia* — a fração de exemplos em que a classe de maior pontuação coincide com o rótulo verdadeiro $y^{(i)}$:

<!--en:c09debcf-->
Ambas as métricas fluem exatamente do mesmo vetor de logits (:numref:`fig_mdl-clf-loss-accuracy`), e acompanhar as duas durante a validação é essencial: se um modelo se tornar excessivamente confiante em alguns erros, sua perda de entropia cruzada de validação pode subir mesmo enquanto sua acurácia de validação ainda está aumentando.

<!--en:0a1e3bf9-->
![O treinamento (acima) mapeia os logits via softmax até a perda suave de entropia cruzada; a avaliação (abaixo) compara $\operatorname{argmax}_j o_j$ com o rótulo $y$ para calcular a acurácia discreta.](../img/mdl-clf-loss-accuracy.svg)

<!--en:396262d2-->
### A Classe `Classifier`

<!--en:be52e686-->
Empacotamos esse comportamento de validação com dupla métrica em `Classifier(d2l.Module)`, a classe base de todos os modelos de classificação do livro, começando com `validation_step` retornando tanto `'loss'` quanto `'acc'` em cada minilote de validação:

<!--en:43e91e35-->
Em seguida, anexamos `accuracy(self, Y_hat, Y, averaged=True)` a `Classifier`: o método achata `Y_hat` em uma linha de pontuações de classe por exemplo, encontra o índice da classe prevista via `argmax` ao longo de `axis=1`, converte-o para `Y.dtype` e retorna a média ou a máscara de igualdade em float32 por exemplo `preds == Y`:

<!--en:a6334316-->
Por fim, instalamos o SGD simples em minilotes com taxa de aprendizado `self.lr` como o método `configure_optimizers` padrão em `d2l.Module`, para que todo classificador já herde um otimizador funcional pronto para uso:

<!--en:12b218dc-->
## O Modelo e a Perda

<!--en:c720f4d1-->
### Os Parâmetros e a Passagem Direta

<!--en:d97dc202-->
Achatar cada imagem de $28 \times 28$ do Fashion-MNIST produz $d = 784$ características de entrada para $q = 10$ classes; por isso, `SoftmaxRegressionScratch` aloca $\mathbf{W} \in \mathbb{R}^{784 \times 10}$ (inicializada a partir de $\mathcal{N}(0, 0.01^2)$) e $\mathbf{b} \in \mathbb{R}^{10}$ (inicializado com $0$), totalizando $7{,}850$ parâmetros. Note uma verificação rápida: pesos iniciais próximos de zero produzem logits próximos de zero, de modo que o modelo não treinado começa perto de uma predição uniforme ($\hat{y}_j \approx 0.1$), com perda inicial de entropia cruzada próxima de $-\log(0.1) = \log 10 \approx 2.30$:

<!--en:b15da458-->
Em `forward(self, X)`, achatamos cada imagem do minilote em um vetor linha de comprimento `self.num_inputs` ($784$) via `d2l.reshape(X, (-1, self.num_inputs))` e passamos os logits afins $\mathbf{X}\mathbf{W} + \mathbf{b}$ por `softmax`:

<!--en:1b7fdcec-->
### A Perda de Entropia Cruzada

<!--en:85097c8c-->
Lembre-se da :numref:`subsec_softmax-regression-loss-func` de que $l(\mathbf{y}, \hat{\mathbf{y}}) = -\log \hat{y}_y$. Em vez de materializar matrizes one-hot e calcular produtos internos, extraímos a probabilidade da classe verdadeira $\hat{y}^{(i)}_{y^{(i)}}$ de cada linha $i$ em uma única etapa de indexação vetorizada:

<!--en:a7aa456e-->
O TensorFlow os coleta com `tf.gather(y_hat, y, batch_dims=1)`.

<!--en:04c0a6ba-->
Isso extrai 0.1 para o primeiro exemplo e 0.5 para o segundo. Encapsulando essa operação em `cross_entropy`, tiramos a média dos logaritmos negativos ao longo do minilote. Observe a limitação defensiva em $10^{-12}$ antes de aplicar o logaritmo: ela impede que uma probabilidade nula causada por underflow se torne $-\infty$, limitando a perda por exemplo a $27.6$, embora essa limitação também zere o gradiente sempre que é acionada. Mais adiante nesta seção (:numref:`sec_softmax_concise`), substituiremos esse paliativo por uma perda fundida calculada diretamente a partir dos logits.

<!--en:7f00ae20-->
Isso resulta na média de $-\log 0.1 \approx 2.30$ e $-\log 0.5 \approx 0.69$, ou aproximadamente 1.50. Vamos anexá-la como o método `loss` do modelo:

<!--en:e1f67b84-->
## Treinamento e Avaliação

<!--en:cd477beb-->
### A Execução do Treinamento

<!--en:d339a89c-->
Vamos treinar `SoftmaxRegressionScratch` no Fashion-MNIST por $10$ épocas com tamanho de minilote $256$ e taxa de aprendizado $\eta = 0.1$:

<!--en:a99437e8-->
Para avaliar um modelo treinado em uma divisão inteira do conjunto de dados sempre que quisermos, anexamos uma função auxiliar `evaluate(self, model, data, train=False)` a `d2l.Trainer`, que vincula `self.val_dataloader` ao carregador de validação ou de treinamento e executa `self.validate()`:

<!--en:aa8e4c77-->
Calculadas em média sobre todas as 10 000 imagens de validação, essas métricas coincidem com os pontos finais registrados em `trainer.history['val_loss'][-1]` e `trainer.history['val_acc'][-1]`.

<!--en:8220a90c-->
Nosso classificador acerta cerca de $83\%$ das imagens de validação; passar `train=True` avalia exatamente os mesmos pesos em todas as $60{,}000$ imagens de treinamento:

<!--en:4e93e02e-->
Após 10 épocas, a acurácia de validação estabiliza perto de $83\%$ (variando em $\pm 1\%$ entre sementes aleatórias) e a acurácia de treinamento fica perto de $84\%$. Essa pequena lacuna de generalização de $1\%$ reflete a capacidade restrita de um classificador linear: $7{,}850$ parâmetros não conseguem memorizar $60{,}000$ imagens (:numref:`chap_classification_generalization`).

<!--en:0aa5c03e-->
### Imagens Classificadas Incorretamente

<!--en:214bf662-->
Para ver *como* o modelo erra, vamos extrair o primeiro minilote de validação com $256$ imagens e contar os erros:

<!--en:9a1203fc-->
Exibamos as oito primeiras imagens classificadas incorretamente, mostrando o rótulo verdadeiro acima da predição do modelo (`true → pred`):

<!--en:5d960914-->
### A Matriz de Confusão

<!--en:1db75c21-->
Para resumir o padrão de erros em todas as $10{,}000$ imagens de validação, contabilizamos a *matriz de confusão* $\mathbf{N} \in \mathbb{R}^{q \times q}$ de $10 \times 10$, em que as linhas indexam a classe prevista $\hat{c}^{(m)} = \operatorname{argmax}_j o^{(m)}_j$ e as colunas indexam a classe verdadeira $y^{(m)}$:

<!--en:509f2b17-->
(Colocar as classes verdadeiras nas colunas e as classes previstas nas linhas faz com que as probabilidades condicionais normalizadas por coluna se multipliquem de forma limpa como $\boldsymbol{\mu} = \mathbf{C}\mathbf{p}$ quando estudarmos mudança de rótulo na :numref:`sec_environment-and-distribution-shift`.) Usando matrizes one-hot $\mathbf{P}, \mathbf{Y} \in \{0, 1\}^{n \times q}$ para as classes previstas e verdadeiras de um minilote, o produto $\mathbf{P}^\top\mathbf{Y}$ acumula todas as $100$ contagens em uma única multiplicação de matrizes por minilote:

<!--en:5771443b-->
Todas as 10 000 imagens de validação estão contabilizadas. Como as contagens brutas dependem da frequência de cada classe, normalizamos cada coluna de $\mathbf{N}$ por sua soma para obter $C_{ij} = N_{ij} / \sum_{i'} N_{i'j}$, uma estimativa empírica da probabilidade condicional $P(\hat{c} = i \mid y = j)$. Cada coluna mostra onde caem os exemplos da classe verdadeira $j$, enquanto a diagonal fornece as taxas de reconhecimento por classe. Vamos exibir $\mathbf{C}$ como um mapa de calor via `d2l.show_heatmaps`.

<!--en:21aabb93-->
Imprimamos também os cinco maiores elementos fora da diagonal para destacar as confusões mais frequentes:

<!--en:c5b79671-->
A matriz de confusão confirma o que nossa inspeção visual na :numref:`sec_fashion_mnist` previu: calças, bolsas e calçados são reconhecidos em $\sim 90\%$ das vezes ou mais, ao passo que as cinco maiores confusões fora da diagonal ocorrem todas entre as quatro peças superiores de aparência semelhante (camiseta, pulôver, casaco e camisa) — sendo as camisas reconhecidas apenas cerca da metade das vezes ou menos, pois sua silhueta fica bem no meio das outras três.

<!--en:69a4e73d-->
### Os Gabaritos Aprendidos

<!--en:8aad19ed-->
Como cada logit $o_j = \mathbf{w}_j^\top\mathbf{x} + b_j$ é um produto interno entre a imagem achatada $\mathbf{x}$ e a coluna $j$ de $\mathbf{W}$, remodelar cada coluna $\mathbf{w}_j$ de 784 elementos de volta para $28 \times 28$ permite enxergar o classificador inteiro como dez *gabaritos* visuais (vermelho = pesos positivos, azul = pesos negativos):

<!--en:dc7bfec3-->
Cada gabarito é uma silhueta difusa e reconhecível da respectiva peça: note o canal azul negativo entre as pernas da calça, que penaliza vestidos, e os formatos semelhantes do tronco das quatro peças superiores, que diferem sobretudo na região da gola e das mangas. Como uma camada linear só pode calcular um único produto escalar global fixo por classe, características locais sutis como golas ou botões não conseguem superar a sobreposição geral de silhuetas; ultrapassar $\sim 83\%$ exige camadas ocultas não lineares (:numref:`chap_perceptrons`) e convoluções espaciais (:numref:`chap_cnn`).

<!--en:d52bb9d8-->
## Implementação Concisa

<!--en:7116af25-->
Vejamos agora como os frameworks de aprendizado profundo simplificam a regressão softmax enquanto eliminam de vez os riscos de overflow e underflow do nosso `softmax` ingênuo e da `cross_entropy` com limitação.

<!--en:bd68577a-->
### Definindo o Modelo

<!--en:4f999f64-->
Em `SoftmaxRegression(d2l.Classifier)`, uma etapa de achatamento e uma única camada totalmente conectada nativa com $10$ saídas calculam os logits $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$ (inicializados com pesos $\mathcal{N}(0, 0.01^2)$ e vieses nulos para coincidir com nosso baseline do zero). De forma crucial, **`forward` retorna os logits brutos $\mathbf{O}$ diretamente, sem aplicar o softmax**:

<!--en:6e3ed5e8-->
### Uma Perda de Entropia Cruzada Estável

<!--en:cf70f535-->
Por que `SoftmaxRegression.forward` para nos logits em vez de retornar probabilidades? Lembre-se dos dois riscos gêmeos de ponto flutuante ao calcular primeiro $\hat{\mathbf{y}} = \mathrm{softmax}(\mathbf{o})$ e depois $-\log \hat{y}_y$ em `float32`:

<!--en:3063a6b6-->
1. **Overflow:** $\exp(o)$ sofre overflow para `inf` quando $o > 88.7$. Subtrair $o_{\max} = \max_k o_k$ de cada logit corrige o overflow porque todo expoente deslocado $o_k - o_{\max}$ satisfaz $\leq 0$.

<!--en:313d4476-->
2. **Underflow:** mesmo após deslocar por $o_{\max}$, qualquer classe cujo logit fique mais de $104$ abaixo de $o_{\max}$ (como a segunda classe, rótulo 1 no código, em $\mathbf{o} = (0, -200, 0)$) tem $\exp(o_y - o_{\max})$ sofrendo underflow para `0.0` exato em float32. Calcular $\log(0.0)$ produz então `-inf` (ou, com nossa limitação em `1e-12` na versão do zero, trava a perda em $27.6$ e **zera o gradiente**, impedindo o modelo de aprender com um erro grosseiro e confiante).

<!--en:1dbe5d34-->
Evitamos tanto o overflow quanto o underflow *sem jamais materializar probabilidades intermediárias*. Combinar algebricamente o logaritmo e o softmax deslocado por meio do *truque LogSumExp* transforma a divisão em uma subtração:

<!--en:01c1bb48-->
Como todo expoente deslocado $o_k - o_{\max}$ é $\leq 0$ e pelo menos um deles vale $0$, a soma dentro do logaritmo pertence a $[1, q]$, e seu logaritmo pertence a $[0, \log q]$. Nem overflow nem $\log 0$ podem ocorrer, e a diferenciação automática fornece o gradiente finito $\mathrm{softmax}(\mathbf{o}) - \mathbf{y}$.

<!--en:30b339cb-->
Todo framework oferece essa entropia cruzada log-sum-exp fundida. Nós a instalamos uma única vez em `d2l.Classifier.loss` para que todos os classificadores do restante do livro a herdem:

<!--en:bb9ae1d6-->
Testar `SoftmaxRegression.loss` nos logits extremos `O = [[1000.0, 0.0, 0.0], [1000.0, 0.0, 0.0]]` com rótulos verdadeiros `y = [0, 1]` confirma que a implementação LogSumExp fundida retorna as perdas exatas por exemplo `[0., 1000.]` sem overflow nem underflow:

<!--en:10ed2efe-->
(Cuidado com uma armadilha clássica: como `Classifier.loss` espera logits brutos e aplica log-softmax internamente, colocar por engano um softmax ao final de `forward` aplica o softmax *duas vezes*, prendendo a perda de treinamento acima de um piso positivo; veja o Exercício :exref:`ex_softmax-double-softmax` abaixo.)

<!--en:70d292d9-->
### Treinamento

<!--en:bb20c1d8-->
Treinar `SoftmaxRegression` com `d2l.Trainer` leva quatro linhas e reproduz nossa acurácia de validação de $\sim 83\%$ com sólida estabilidade numérica:

<!--en:30ac03ff-->
## Resumo

<!--en:76b3a150-->
Implementar a regressão softmax do zero introduz a classe base reutilizável `Classifier`, que combina a otimização suave da entropia cruzada durante o treinamento com a acurácia discreta de $\operatorname{argmax}$ durante a validação, alcançando cerca de $83\%$ de acurácia de validação no Fashion-MNIST em dez épocas. Acumular produtos one-hot $\mathbf{P}^\top\mathbf{Y}$ constrói a matriz de confusão de $10 \times 10$ e revela que os erros lineares se concentram entre as quatro peças superiores do vestuário cujos gabaritos de pesos aprendidos de $28 \times 28$ se sobrepõem fortemente. Como calcular `softmax` e `log` separadamente causa overflow para logits positivos grandes e underflow para $\log 0$ em logits negativos grandes, nossa implementação concisa retorna logits brutos de `forward` e avalia a entropia cruzada log-sum-exp deslocada $o_{\max} + \log\sum_k \exp(o_k - o_{\max}) - o_y$, garantindo valores finitos e gradientes intactos em todas as magnitudes de logits.

<!--en:2294243a-->
## Exercícios

<!--en:324d790f-->
1. [code] **Entropia cruzada a partir de rótulos one-hot.** A função `cross_entropy` desta seção seleciona a probabilidade da classe correta por indexação. Implemente uma alternativa que siga literalmente a definição $-\sum_j y_j \log \hat{y}_j$, convertendo `y` em uma matriz one-hot e calculando produtos internos por linha.
    1. Use-a como `loss` de `SoftmaxRegressionScratch` e confirme que o treinamento permanece inalterado.
    1. Meça o tempo de ambas as versões em matrizes de probabilidades aleatórias com $256$ linhas e $q \in \{10, 10^3, 10^5\}$ colunas, e indique como a memória alocada por cada versão cresce com $q$.
    1. Descreva um cenário em que a forma de produto interno se aplica, mas a forma por indexação não.

<!--en:ea83e057-->
1. **Vocabulários grandes.** Suponha que a regressão softmax preveja a próxima palavra a partir de um vetor de características de dimensão $d = 1024$. O vocabulário tem $V = 10^6$ palavras, e cada minilote contém $n = 256$ exemplos. Liste as operações de `forward` e `cross_entropy` cujo custo cresce com $V$. Calcule as operações de multiplicação e adição do produto matricial, a memória em float32 de `W` e a memória em float32 da matriz de probabilidades de $n \times V$, e compare cada número com o modelo para o Fashion-MNIST desta seção.

<!--en:58054d8a-->
1. [code] **Gabaritos e médias das classes.** Os gabaritos são o que o SGD em minilotes construiu a partir dos pixels que observou.
    1. Treine `SoftmaxRegressionScratch` novamente com `std=0`, de modo que cada peso comece em 0 e cada classe comece com o mesmo logit. Explique por que o treinamento funciona da mesma forma e compare a acurácia e os gabaritos com os do texto.
    1. Mostre que, após um único passo de SGD a partir de pesos nulos, a coluna $j$ de $\mathbf{W}$ é proporcional a $\sum_i \big(y^{(i)}_j - \tfrac{1}{10}\big)\, \mathbf{x}^{(i)}$ sobre o primeiro minilote: a soma das imagens da classe $j$ menos um décimo da soma de todas as imagens.
    1. Calcule a imagem média de cada classe no conjunto de treinamento e compare-a com o gabarito treinado daquela classe, visualmente e pela correlação de seus pixels. Onde eles concordam e onde o gabarito se afasta da média? Explique por que um gabarito que apenas copiasse a média da classe confundiria ainda mais as peças superiores.

<!--en:ab0c8640-->
1. [code] **Softmax duplo.** O método `loss` desta seção espera logits. Suponha que o `forward` de um modelo termine por engano com um softmax. A perda recebe então um vetor de probabilidades $\mathbf{p}$ no lugar dos logits e avalia $-\log \mathrm{softmax}(\mathbf{p})_y$.
    1. Encontre o menor valor que essa perda pode assumir sobre todos os vetores de probabilidades $\mathbf{p}$ e rótulos $y$, em função do número de classes $q$. Avalie esse valor para $q = 10$.
    1. Use a função `softmax` do zero definida anteriormente nesta seção, que não faz parte do pacote `d2l`. Crie uma subclasse de `SoftmaxRegression` para que `forward` aplique esse `softmax` aos logits. Treine-a com `lr=0.1`, `d2l.FashionMNIST(batch_size=256)` e `d2l.Trainer(max_epochs=10)`. Compare sua perda de treinamento e sua acurácia de validação com as de `SoftmaxRegression`, e relacione a perda final de treinamento ao valor obtido no item anterior.
   :exlabel:`ex_softmax-double-softmax`

<!--en:13ec7d45-->
1. [code] **Softplus estável.** Para duas classes com logits $(x, 0)$, o primeiro termo da perda é $\log(1 + e^x)$, o *softplus* de $x$.
    1. Trace os gráficos de $\log(1 + e^x)$ e $\max(x, 0)$ em $[-5, 5]$. Mostre que o primeiro excede o segundo por no máximo $\log 2$, em $x = 0$, e explique em uma frase por que log-sum-exp é chamado de máximo suave.
    1. Mostre que $\log(1 + e^x) = \max(x, 0) + \log(1 + e^{-|x|})$.
    1. Em precisão simples, avalie a expressão ingênua `log(1 + exp(x))`, a expressão reescrita e a expressão reescrita usando `log1p` no lugar de `log(1 + ...)`, para $x \in \{-100, -20, -5, 0, 5, 20, 100\}$. Compare cada valor com uma referência em precisão dupla e informe onde cada versão sofre overflow e onde perde toda a precisão relativa.
    1. Calcule a derivada da expressão ingênua em $x = -20$ por diferenciação automática. Explique por que ela é precisa embora o valor da expressão não o seja, e o que isso implica para o treinamento e para o registro da perda de exemplos classificados com alta confiança.

<!--en:8da8096a-->
1. [code] **O gradiente sobrevive.** Para os logits $(0, -200, 0)$ com rótulo verdadeiro 1, a probabilidade do softmax deslocado da classe 1 sofre underflow para $0$ em float32, de modo que a perda do zero com limitação `cross_entropy(softmax(O - O_max), y)` atinge o piso `1e-12` e tem gradiente nulo em relação aos logits. Passe os mesmos logits e o mesmo rótulo para a `loss` fundida de `SoftmaxRegression` e calcule o gradiente em relação aos logits por diferenciação automática. Compare-o com $\hat{\mathbf{y}} - \mathbf{y}$ da :numref:`sec_softmax` e explique por que a perda fundida move o logit da classe 1 enquanto a perda do zero com limitação não o faz.

<!--en:9877c042-->
1. **Formatos numéricos.** Formatos de meia precisão armazenam um número em 16 bits: o FP16 tem 5 bits de expoente e 10 bits de mantissa, o BFLOAT16 tem 8 e 7, e o FP32 tem 8 e 23. Determine, para cada formato, o maior logit $o$ para o qual $\exp(o)$ não sofre overflow. Em seguida, explique por que uma rede cujos logits chegam a 20 pode ser treinada em BFLOAT16, mas não em FP16, a menos que seu softmax seja calculado em FP32. Por fim, considere a soma deslocada da :eqref:`eq_softmax-concise-lse-loss` para $q = 10^5$ classes, cada termo valendo no máximo 1, acumulada em FP16: o que dá errado quando a soma acumulada ultrapassa 2048, e o que a mantissa de 10 bits tem a ver com isso?

<!--en:ab8a3a37-->
[Discussões](https://d2l.discourse.group/t/52)

<!--en:f5f4e50e-->
[Discussões](https://d2l.discourse.group/t/53)

<!--en:98b2688b-->
[Discussões](https://d2l.discourse.group/t/260)

<!--en:c431dd80-->
[Discussões](https://d2l.discourse.group/t/17983)

<!--en:cc4cdb12-->
Implementação da Regressão Softmax: Do Zero ao LogSumExp<br>**softmax por linha · overflow e underflow em float32 · classe base `Classifier` · matriz de confusão · gabaritos · perda LogSumExp fundida**

<!--en:9dcd72b1-->
::: {.slide title="Por Que o Softmax e a Entropia Cruzada Ingênuos Falham em Float32"}

<!--en:b1a22a93-->
[A Motivação Numérica e de Sistemas]{.kicker}

<!--en:39b1f531-->
Construir a regressão softmax no Fashion-MNIST ($d = 784$, $q = 10$, $7{,}850$ parâmetros) exige resolver dois problemas imediatos:

<!--en:70c80e09-->
- **Overflow e underflow em float32:** `float32` sofre overflow para `inf` acima de $\exp(88.7) \approx 3.4 \times 10^{38}$ ($\infty / \infty = \texttt{NaN}$) e underflow para $0.0$ abaixo de $\exp(-104)$ ($-\log 0 = +\infty$).

<!--en:359bbba0-->
- **Abstração de modelo com dupla métrica:** todo classificador otimiza a entropia cruzada suave durante a retropropagação enquanto registra a acurácia discreta de $\operatorname{argmax}$ em minilotes de validação de tamanho variável.

<!--en:3233af30-->
::: {.slide title="Softmax por Linha via Broadcasting"}

<!--en:c4146cde-->
[Softmax do Zero]{.kicker}

<!--en:482d3673-->
Dado um minilote de logits $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b} \in \mathbb{R}^{n \times q}$, o softmax normaliza cada linha de forma independente:

<!--en:84cf35a8-->
- **Mantendo o eixo reduzido (`keepdims=True`):** preserva a forma `(n, 1)` para que a divisão faça broadcasting da soma de cada linha por todas as $q$ colunas.

<!--en:74590981-->
::: {.slide title="Verificando o Softmax por Linha em Logits de Teste"}

<!--en:a7f9a231-->
[Verificação Rápida]{.kicker}

<!--en:6b6684c4-->
Testar `softmax` em nossos logits de gato/galinha/cachorro $(1.0, 2.2, 0.3)$ da §{sec_softmax} ao lado de uma linha de três zeros idênticos confirma a normalização por linha:

<!--en:d5a1f466-->
- **Saídas esperadas:** a primeira linha reproduz $(0.21, 0.69, 0.10)$, a segunda produz a distribuição uniforme $(1/3, 1/3, 1/3)$ e cada soma de linha é igual a $1.0$.

<!--en:a3293581-->
::: {.slide title="Subtraindo o Máximo da Linha para Evitar Overflow"}

<!--en:eda64bb1-->
[Proteção contra Overflow]{.kicker}

<!--en:7429e605-->
Subtrair o máximo da linha $o_{\max} = \max_k o_k$ garante que cada logit deslocado satisfaça $o_j - o_{\max} \le 0$ (e que o maior seja $0$):

<!--en:f013f89e-->
- **Por que o deslocamento sozinho não basta para a perda:** subtrair $o_{\max}$ elimina o overflow de `exp`, mas, se $o_y - o_{\max} < -104$, $\exp(o_y - o_{\max})$ ainda sofre underflow para $0.0$, fazendo $-\log \hat{y}_y = +\infty$.

<!--en:dbc6b1c7-->
::: {.slide title="Dois Ramos a Partir de um Único Vetor de Logits: Perda vs. Acurácia"}

<!--en:23393bdc-->
[Métricas de Treinamento vs. Avaliação]{.kicker}

<!--en:5e2cafd2-->
Tanto o treinamento quanto a avaliação consomem exatamente a mesma matriz de logits $\mathbf{O} \in \mathbb{R}^{n \times q}$, mas seguem ramos distintos:

<!--en:5aec2d08-->
- **Ramo de treinamento (acima):** passa os logits pelo softmax para calcular a perda de entropia cruzada suave e diferenciável $l(\mathbf{y}, \hat{\mathbf{y}})$.

<!--en:28dc4eb9-->
- **Ramo de avaliação (abaixo):** aplica $\operatorname{argmax}_j o_j$ diretamente para calcular a **acurácia** discreta:
  $$\mathrm{accuracy} = \frac{1}{n}\sum_{i=1}^n \mathbf{1}\!\Big(\operatorname*{argmax}_j o^{(i)}_j = y^{(i)}\Big)$$

<!--en:e04b0cb6-->
- **Por que acompanhar ambos?** Se um modelo ficar excessivamente confiante em alguns exemplos difíceis de validação, sua perda de validação pode subir mesmo enquanto a acurácia de validação continua melhorando.

<!--en:7787bcde-->
::: {.slide title="A Classe Base Classifier e a Acurácia Vetorizada"}

<!--en:87f9e309-->
[Abstração Orientada a Objetos Reutilizável]{.kicker}

<!--en:90d6a99f-->
Empacotamos a validação com dupla métrica em `Classifier(d2l.Module)`, a classe base de todas as redes de classificação do livro:

<!--en:e291e856-->
- **Comparação segura de tipos:** `accuracy` achata os eixos do lote para `(-1, q)`, converte `argmax(axis=1)` para `Y.dtype` e calcula a média do tensor indicador.

<!--en:04438baf-->
::: {.slide title="Otimizador SGD em Minilotes Padrão em Module"}

<!--en:455c6b5d-->
[Configuração do Otimizador]{.kicker}

<!--en:f0d3ca40-->
Como quase todo modelo de referência treina com descida de gradiente estocástica em minilotes com taxa de aprendizado `self.lr`, anexamos um método `configure_optimizers` padrão diretamente a `d2l.Module`:

<!--en:ac38f672-->
- **Descoberta automática de parâmetros:** o otimizador do framework coleta automaticamente todos os parâmetros aprendíveis registrados do modelo.

<!--en:45abb3b5-->
::: {.slide title="Registrando Parâmetros do Zero e a Passagem Direta"}

<!--en:03e89cbc-->
[7850 Parâmetros Aprendíveis]{.kicker}

<!--en:a4372d3e-->
Achatar uma imagem de $28 \times 28$ do Fashion-MNIST produz $d = 784$ características para $q = 10$ classes de vestuário ($\mathbf{W} \in \mathbb{R}^{784 \times 10}$ de $\mathcal{N}(0, 0.01^2)$, $\mathbf{b} = \mathbf{0} \in \mathbb{R}^{10}$):

<!--en:e7d3b354-->
::: {.slide title="Formas dos Parâmetros e Verificação da Perda Inicial"}

<!--en:03e89cbc-2-->
[7850 Parâmetros Aprendíveis]{.kicker}

<!--en:a31b3273-->
- **Contagem de parâmetros:** $784 \times 10$ pesos mais $10$ vieses resultam em $7{,}850$ parâmetros aprendíveis.

<!--en:e7d97693-->
- **Verificação da perda inicial:** com $\mathbf{W} \approx \mathbf{0}$, $\hat{y}_j \approx 0.1$ e a entropia cruzada inicial fica perto de $-\log(0.1) = \log 10 \approx 2.30\text{ nats}$.

<!--en:76e49703-->
::: {.slide title="Entropia Cruzada Vetorizada por Indexação Inteira"}

<!--en:2d6dbcc5-->
[Indexação O(n) vs. Produtos One-Hot O(nq)]{.kicker}

<!--en:83076378-->
Em vez de uma matriz one-hot de $n \times q$, uma única coleta por indexação inteira em $O(n)$ extrai $\hat{Y}_{i, y_i}$ de cada linha:

<!--en:e79e8936-->
::: {.slide title="Coleta vs. One-Hot e o Ponto Cego da Limitação"}

<!--en:2d6dbcc5-2-->
[Indexação O(n) vs. Produtos One-Hot O(nq)]{.kicker}

<!--en:6b840ec3-->
- **Custo linear:** a coleta acessa $n$ elementos, enquanto um produto one-hot multiplica todos os $nq$ elementos, quase todos iguais a zero.

<!--en:bc400a05-->
- **Por que a limitação em `1e-12` é apenas um paliativo:** sempre que $\max(\hat{y}_y, 10^{-12})$ é acionado, a derivada vale **zero**, anulando o gradiente nos piores erros.

<!--en:9a1a67b2-->
::: {.slide title="Treinando a Regressão Softmax do Zero"}

<!--en:f3f57318-->
[10 Épocas de SGD em Minilotes]{.kicker}

<!--en:6f53a8f1-->
Treinamos `SoftmaxRegressionScratch` por $10$ épocas no Fashion-MNIST com tamanho de minilote $n = 256$ e taxa de aprendizado $\eta = 0.1$:

<!--en:c3d95f43-->
- **Convergência rápida:** a acurácia de validação ultrapassa $75\%$ já na primeira época e estabiliza perto de $83\%$ na época $10$, enquanto a perda de entropia cruzada de validação cai de $\approx 2.30$ para $\approx 0.50$ (e a perda de treinamento para $\approx 0.46$).

<!--en:199f3c27-->
- **Avaliação nas divisões completas:** avaliar em todas as $10{,}000$ imagens de validação e nas $60{,}000$ imagens de treinamento revela uma pequena lacuna de generalização de $\sim 1\%$:

<!--en:d04d36ab-->
::: {.slide title="Inspecionando Peças Individuais Classificadas Incorretamente"}

<!--en:637372a8-->
[Análise Qualitativa de Erros]{.kicker}

<!--en:76a05556-->
No primeiro minilote de validação com $256$ imagens, cerca de $35$ a $40$ peças são classificadas incorretamente. Exibir os oito primeiros erros (`true → predicted`) revela um padrão visual claro:

<!--en:10c68a4f-->
- **Confusão de silhueta:** quase todo erro troca duas peças superiores (camisa, pulôver, casaco, camiseta) ou dois calçados que compartilham um contorno global semelhante de pixels.

<!--en:060a03f8-->
::: {.slide title="Acumulando a Matriz de Confusão 10 × 10"}

<!--en:01e1b510-->
[Decomposição Quantitativa de Erros]{.kicker}

<!--en:856e7760-->
Matrizes one-hot $\mathbf{P}, \mathbf{Y} \in \{0, 1\}^{n \times 10}$ contabilizam todas as predições via $\mathbf{N} \mathrel{+}= \mathbf{P}^\top\mathbf{Y}$:

<!--en:97ef660b-->
- **Colunas = classe verdadeira:** normalizar as colunas fornece $C_{ij} = P(\hat{c} = i \mid y = j)$.

<!--en:8aaea7bf-->
::: {.slide title="Visualizando a Matriz de Confusão Normalizada por Coluna"}

<!--en:f2094fcd-->
[Onde o Modelo Linear Encontra Dificuldade]{.kicker}

<!--en:d93253ab-->
Traçar $C_{ij} = N_{ij} / \sum_{i'} N_{i'j}$ como um mapa de calor de $10 \times 10$ mostra exatamente onde cai cada categoria verdadeira de vestuário:

<!--en:6136ada9-->
- **Classes de alta acurácia ($\ge 90\%$):** calças (`1`), bolsas (`8`), sandálias (`5`), tênis (`7`) e botas de cano curto (`9`) têm silhuetas distintas e células diagonais brilhantes.

<!--en:23041e01-->
- **O gargalo das peças superiores:** as cinco maiores confusões fora da diagonal ocorrem todas entre **camiseta (`0`), pulôver (`2`), casaco (`4`) e camisa (`6`)**.

<!--en:49eb8999-->
- **Camisas são reconhecidas apenas cerca da metade das vezes ou menos:** seu tronco retangular se sobrepõe às três peças superiores concorrentes.

<!--en:a60ea772-->
::: {.slide title="Visualizando as Colunas Aprendidas de W como Gabaritos"}

<!--en:221e8fef-->
[O Que um Classificador Linear Aprende]{.kicker}

<!--en:4595b023-->
Como $o_j = \mathbf{w}_j^\top\mathbf{x} + b_j$ é um produto interno entre a imagem $\mathbf{x}$ e a coluna $j$ de $\mathbf{W}$, remodelar cada coluna $\mathbf{w}_j$ de 784 elementos para $28 \times 28$ revela dez **gabaritos** espaciais (vermelho $> 0$, azul $< 0$):

<!--en:57df574b-->
**Casamento global de gabaritos:** observe o canal azul negativo entre as pernas da calça, que penaliza vestidos, e as manchas vermelhas quase idênticas no tronco das quatro peças superiores. Como uma camada linear calcula apenas *um único produto escalar global* por classe, detalhes locais de gola ou botões não conseguem superar a sobreposição geral de silhuetas.

<!--en:d92976b8-->
::: {.slide title="Modelo Conciso: Retornando Logits Brutos"}

<!--en:3dfbbc6e-->
[Implementação Concisa com Framework]{.kicker}

<!--en:853462e7-->
Em `SoftmaxRegression(d2l.Classifier)`, uma camada de achatamento e uma única camada linear nativa substituem o gerenciamento manual de parâmetros:

<!--en:0e575c7a-->
::: {.slide title="Por Que forward Para nos Logits"}

<!--en:3dfbbc6e-2-->
[Implementação Concisa com Framework]{.kicker}

<!--en:0d245fc2-->
- **Invariante crítico — `forward` retorna logits brutos $\mathbf{O}$:** tanto `Classifier.accuracy` ($\operatorname{argmax}_j O_{ij}$) quanto a entropia cruzada fundida consomem logits não normalizados diretamente. Colocar o softmax dentro de `forward` aplicaria o softmax **duas vezes**.

<!--en:6991c6d2-->
::: {.slide title="O Truque LogSumExp: Fundindo Softmax e Logaritmo"}

<!--en:5060ac47-->
[Eliminando Tanto o Overflow Quanto o Underflow]{.kicker}

<!--en:f90b62be-->
Fundindo algebricamente $\mathrm{softmax}(\mathbf{o})_y$ e $-\log(\cdot)$ no espaço logarítmico e deslocando por $o_{\max} = \max_k o_k$:

<!--en:d622d255-->
- **Overflow impossível:** todo $o_k - o_{\max} \le 0$, logo $\exp(o_k - o_{\max}) \in (0, 1]$.

<!--en:88730011-->
- **Underflow $\log(0)$ impossível:** em $k = \operatorname{argmax} o_k$, $\exp(0) = 1$, confinando a soma em $[1, q]$ e seu logaritmo em $[0, \log q]$, com gradiente exato $\mathrm{softmax}(\mathbf{o}) - \mathbf{y}$.

<!--en:5df1dacc-->
::: {.slide title="Instalando a Entropia Cruzada Fundida em Classifier"}

<!--en:ea226035-->
[Perdas de Logits no Framework]{.kicker}

<!--en:720ee151-->
Instalamos a entropia cruzada LogSumExp fundida do framework em `d2l.Classifier.loss` e a testamos em logits extremos $(1000, 0, 0)$:

<!--en:d08f62de-->
::: {.slide title="Execução Concisa de Treinamento no Fashion-MNIST"}

<!--en:fa641af1-->
[Verificação de Ponta a Ponta]{.kicker}

<!--en:6e151cf8-->
Treinar `SoftmaxRegression` com `d2l.Trainer` leva quatro linhas de código e reproduz $\sim 83\%$ de acurácia de validação com estabilidade numérica completa em todas as magnitudes de logits:

<!--en:dd51eff9-->
- **Trajetória matemática idêntica:** como os pesos partem de $\mathcal{N}(0, 0.01^2)$ e os vieses de $0$, o modelo conciso segue exatamente a mesma dinâmica de otimização de `SoftmaxRegressionScratch`.

<!--en:86e02b8b-->
- **Base para os Capítulos §{num:chap_perceptrons}–§{num:chap_rnn}:** substituir a única camada linear dentro de `self.net` por perceptrons multicamadas ou redes convolucionais exige zero alterações em `Classifier`, `loss` ou `Trainer`.

<!--en:736e8bb6-->
::: {.slide title="Teste de Conceitos: Underflow, Softmax Duplo e Escalonamento"}

<!--en:26a317d8-->
[Teste de Conceitos]{.kicker}

<!--en:b57533e0-->
Teste sua compreensão sobre estabilidade numérica e armadilhas de implementação:

<!--en:6c7c51ec-->
1. **Logits negativos extremos:** o que nosso `softmax` do zero sem deslocamento retorna em $\mathbf{o} = (-1000, -1000, -1000)$ em `float32`, e o que retorna a fórmula deslocada?

<!--en:fd9b1fd9-->
2. **O bug do softmax duplo:** suponha que um desenvolvedor coloque acidentalmente `softmax` ao final de `forward` antes de passar a saída para a perda de entropia cruzada do framework. Para $q = 10$ classes, qual é o menor valor de perda que o modelo pode atingir, mesmo quando prevê um vetor one-hot determinístico $\mathbf{p} = (1, 0, \ldots, 0)$?

<!--en:bb7ab0bf-->
3. **Escalonamento de vocabulário:** em um modelo de linguagem com dimensão oculta $d = 1024$, tamanho de lote $n = 256$ e vocabulário de $q = 10^6$ tokens, quanta memória em `float32` ocupam a matriz de pesos de saída $\mathbf{W} \in \mathbb{R}^{d \times q}$ e a matriz de logits $\mathbf{O} \in \mathbb{R}^{n \times q}$?

<!--en:4520b9d0-->
**Respostas:** **(1)** Sem deslocamento: $\exp(-1000) = 0.0$ nas três posições, resultando em $0.0 / 0.0 = \texttt{NaN}$; deslocado por $o_{\max} = -1000$: $\mathrm{softmax}(0, 0, 0) = (1/3, 1/3, 1/3)$. **(2)** Passar $\mathbf{p} = (1, 0, \ldots, 0)$ em $-\log\mathrm{softmax}(\mathbf{p})_1$ produz $-\log(e^1 / (e^1 + 9e^0)) = \log(e + 9) - 1 \approx 1.46\text{ nats}$, prendendo a perda de treinamento acima de $1.46$. **(3)** $\mathbf{W}$ ocupa $1024 \times 10^6 \times 4\text{ B} \approx 4.10\text{ GB}$, e um único lote de logits $\mathbf{O}$ ocupa $256 \times 10^6 \times 4\text{ B} \approx 1.02\text{ GB}$.

<!--en:22841c4a-->
::: {.slide title="Resumo: Regressão Softmax do Zero vs. Concisa"}

<!--en:27de615d-->
[Resumo da Seção]{.kicker}

<!--en:2b5426fe-->
| Componente | Implementação do zero | Implementação concisa com framework |

<!--en:9a3d2473-->
| **Parâmetros** | $\mathbf{W} \in \mathbb{R}^{784\times 10},\; \mathbf{b} \in \mathbb{R}^{10}$ manuais ($7{,}850$ parâmetros) | Camada linear nativa com $10$ saídas |

<!--en:1539197a-->
| **Saída da passagem direta** | Matriz de probabilidades $\hat{\mathbf{Y}} = \mathrm{softmax}(\mathbf{X}\mathbf{W}+\mathbf{b})$ | Matriz de logits brutos $\mathbf{O} = \mathbf{X}\mathbf{W}+\mathbf{b}$ (sem softmax) |

<!--en:bcf416da-->
| **Perda de entropia cruzada** | $-\log \max(\hat{Y}_{i, y_i}, 10^{-12})$ (indexação com limitação) | LogSumExp fundido: $o_{\max} + \log\sum_k \exp(o_k - o_{\max}) - o_y$ |

<!--en:6ab12091-->
| **Estabilidade numérica** | Sofre overflow para $o > 88.7$; limitação zera o gradiente em underflow | Imune a overflow e underflow; gradiente exato $\mathrm{softmax}(\mathbf{o}) - \mathbf{y}$ |

<!--en:ad434712-->
| **Classe base `Classifier`** | Registra `'loss'` e `'acc'` de validação; otimizador SGD padrão | Herdada sem alterações por todos os classificadores do livro |

<!--en:cfa7ed9a-->
| **Diagnósticos ($83\%$ val.)** | Matriz de confusão $10\times 10$ $\mathbf{N} = \sum \mathbf{P}^\top\mathbf{Y}$ e gabaritos $28\times 28$ | As confusões se concentram entre as $4$ peças superiores sobrepostas |
