<!--en:135a254d-->
# Regressão Softmax

<!--en:b3568888-->
A regressão é a ferramenta a que recorremos ao responder perguntas do tipo *quanto?* ou *quantos?*. Muitos problemas de aprendizado supervisionado, porém, perguntam *qual categoria?*: um filtro de spam classifica e-mails em duas classes, uma ferramenta clínica escolhe entre diagnósticos candidatos e um modelo de linguagem prevê o próximo token em um vocabulário de dezenas de milhares de palavras.

<!--en:d5763599-->
Suponha que um varejista on-line queira classificar fotos de produtos em dez categorias de vestuário: camiseta, calça, pulôver, vestido, casaco, sandália, camisa, tênis, bolsa e bota de cano curto. Por que não numerar essas categorias de $1$ a $10$ e aplicar a regressão linear diretamente? Porque códigos inteiros para categorias não ordenadas são nomes arbitrários, não grandezas numéricas: uma predição de $5.5$ colocaria uma foto a meio caminho entre um casaco e uma sandália, e o erro quadrático penalizaria confundir uma camiseta ($1$) com uma bota de cano curto ($10$) de forma $81$ vezes mais severa do que confundi-la com uma calça ($2$). Além disso, mesmo quando ao final precisamos de uma *atribuição rígida* (escolher uma única categoria), quase sempre queremos um modelo que produza *atribuições suaves* (uma probabilidade calibrada para cada classe candidata), para que decisões posteriores possam ponderar a confiança frente ao custo de um erro.

<!--en:398e0bfc-->
A *regressão softmax* (também chamada de *regressão logística multinomial*) resolve ambos os problemas de forma limpa: calcula uma pontuação afim por classe e mapeia essas pontuações em uma distribuição de probabilidade válida por meio do operador softmax. Seguindo a receita de máxima verossimilhança da :numref:`sec_linear_regression`, minimizar a log-verossimilhança negativa das categorias observadas produz a *perda de entropia cruzada*.

<!--en:91e0cf09-->
## O Modelo

<!--en:6a6c23aa-->
### Rótulos de Classe

<!--en:cd94455b-->
Comecemos com um problema concreto de classificação de imagens em tons de cinza de $2 \times 2$, com quatro características escalares de pixel $x_1, x_2, x_3, x_4$ e três categorias: gato ($1$), galinha ($2$) e cachorro ($3$). Em geral, com $q$ classes, o rótulo de um exemplo é um inteiro $y \in \{1, \ldots, q\}$.

<!--en:5d33f1c5-->
Para representar categorias não ordenadas sem impor uma falsa ordenação numérica, os estatísticos usam uma *codificação one-hot*: um vetor $\mathbf{y} \in \{0, 1\}^q$ com $1$ na coordenada da classe verdadeira ($y_y = 1$) e $0$ nas demais posições. Em nosso exemplo de três classes, um gato é $(1, 0, 0)$, uma galinha é $(0, 1, 0)$ e um cachorro é $(0, 0, 1)$. Cada par de classes distintas fica agora à mesma distância euclidiana $\sqrt{2}$, e $\mathbf{y}$ já é uma distribuição de probabilidade válida — a distribuição degenerada que concentra toda a massa na classe verdadeira — que podemos comparar diretamente com a distribuição prevista $\hat{\mathbf{y}}$ do nosso modelo. (Nas equações usamos o índice de classe baseado em $1$, $y$, e o vetor one-hot $\mathbf{y}$; no código Python armazenamos diretamente o índice inteiro baseado em $0$.)

<!--en:b17f8902-->
### Pontuações Lineares

<!--en:9ef9269c-->
Para pontuar todas as $q$ classes simultaneamente, a regressão softmax atribui a cada classe $j \in \{1, \ldots, q\}$ sua própria função afim das características de entrada. Escrevendo $w_{kj}$ para o peso que conecta a característica $k$ à classe $j$ e $b_j$ para o viés da classe $j$, nosso classificador de imagens de $2 \times 2$ calcula três pontuações não normalizadas (*logits*):

<!--en:4f63acd4-->
Vista como uma rede neural (:numref:`fig_softmaxreg`), a regressão softmax é uma rede totalmente conectada de uma única camada com $d$ entradas e $q$ unidades de saída ($d \cdot q$ pesos e $q$ vieses).

<!--en:027d9525-->
![Regressão softmax como uma rede neural totalmente conectada de uma única camada. Cada entrada $x_k$ se conecta a cada logit de saída $o_j$ por meio do peso $w_{kj}$.](../img/softmaxreg.svg)

<!--en:c266ab95-->
Reunindo os pesos em uma matriz $\mathbf{W} \in \mathbb{R}^{d \times q}$ (uma linha por característica, uma coluna $\mathbf{w}_j \in \mathbb{R}^d$ por classe) e os vieses em $\mathbf{b} \in \mathbb{R}^q$, o vetor de logits para uma entrada $\mathbf{x} \in \mathbb{R}^d$ escreve-se de forma compacta como

<!--en:15a1670a-->
em que $o_j = \mathbf{w}_j^\top \mathbf{x} + b_j$. Nas imagens de vestuário de $28 \times 28$ do Fashion-MNIST que classificamos na :numref:`sec_fashion_mnist`, temos $d = 784$ e $q = 10$, resultando em $7{,}840$ pesos e $10$ vieses.

<!--en:d9d9a684-->
### O Softmax

<!--en:ea21d0bc-->
Suponha que nossa camada linear produza os logits $\mathbf{o} = (1.0, 2.2, 0.3)$ para gato, galinha e cachorro. A galinha recebe a maior pontuação, mas logits brutos não são probabilidades: somam $3.5$ em vez de $1$, e nada impede que uma pontuação afim fique negativa ou ultrapasse $1$. Para converter qualquer vetor real $\mathbf{o} \in \mathbb{R}^q$ em uma distribuição de probabilidade válida $\hat{\mathbf{y}}$ ($q$ números positivos que somam $1$) preservando a ordenação das pontuações, a função *softmax* exponencia cada logit e divide pela soma de todas as exponenciais:

<!--en:7b347046-->
Para $\mathbf{o} = (1.0, 2.2, 0.3)$, as exponenciais são $(2.72, 9.03, 1.35)$ com soma $13.09$, fornecendo $\hat{\mathbf{y}} = (0.21, 0.69, 0.10)$: uma probabilidade prevista de $69\%$ para galinha. Como $\exp$ é estritamente crescente, o softmax preserva a ordem dos logits, de modo que a classe mais provável é sempre aquela com o maior logit:

<!--en:80340f80-->
Na inferência, se precisarmos apenas da categoria mais provável prevista, podemos dispensar completamente as exponenciais e calcular $\operatorname{argmax}_j o_j$.

<!--en:f3bed626-->
Por que usar a exponencial em vez de outra função positiva e crescente? Porque as exponenciais transformam adições em multiplicações, conferindo ao softmax três propriedades fundamentais:

<!--en:b6f95ccb-->
1. **Invariância a deslocamentos (apenas diferenças entre logits importam):** somar qualquer constante escalar $c$ a cada elemento de $\mathbf{o}$ multiplica tanto o numerador quanto o denominador da :eqref:`eq_softmax_y_and_o` por $\exp(c)$, deixando as probabilidades inalteradas: $\mathrm{softmax}(\mathbf{o} + c\mathbf{1}) = \mathrm{softmax}(\mathbf{o})$. De forma equivalente, a diferença entre dois logits quaisquer é a razão de log-chances (log-odds) de suas probabilidades previstas:
   $$o_i - o_j = \log \frac{\hat{y}_i}{\hat{y}_j}.$$
   Em nosso exemplo, $o_2 - o_1 = 1.2$, logo galinha é $e^{1.2} \approx 3.3$ vezes mais provável que gato ($0.69 / 0.21$). Essa invariância a deslocamentos também nos oferece uma proteção numérica essencial (:numref:`sec_softmax_scratch`): subtrair $o_{\max} = \max_k o_k$ antes de exponenciar evita o overflow de ponto flutuante sem alterar o resultado.

<!--en:929d9656-->
2. **Redução à regressão logística para $q = 2$:** com duas classes, as probabilidades dependem unicamente da diferença escalar $o = o_1 - o_2$:
   $$\hat{y}_1 = \frac{\exp(o_1)}{\exp(o_1) + \exp(o_2)} = \frac{1}{1 + \exp(-o)} = \sigma(o),$$
   :eqlabel:`eq_softmax_to_sigmoid`
   em que $\sigma(o)$ é a *sigmoide logística*. A regressão softmax de duas classes é, portanto, idêntica à clássica *regressão logística*, e $o = \log(\hat{y}_1 / \hat{y}_2)$ representa o log-chances — a origem histórica da palavra *logit*.

<!--en:6a5d56b2-->
3. **Gradientes limpos sob máxima verossimilhança:** como mostraremos a seguir, a exponencial no softmax se combina com o logaritmo na verossimilhança de modo que o gradiente da perda se reduz ao resíduo $\hat{\mathbf{y}} - \mathbf{y}$.

<!--en:5573628b-->
### Minilotes

<!--en:1b95bf4d-->
Para vetorizar sobre um minilote de $n$ exemplos com $d$ características, empilhamos as entradas em $\mathbf{X} \in \mathbb{R}^{n \times d}$, os pesos em $\mathbf{W} \in \mathbb{R}^{d \times q}$ e os vieses em $\mathbf{b} \in \mathbb{R}^{1 \times q}$:

<!--en:ddba6205-->
em que $\mathbf{b}$ sofre broadcasting ao longo das $n$ linhas de $\mathbf{O} \in \mathbb{R}^{n \times q}$ e $\mathrm{softmax}$ é aplicado *por linha* (exponenciando $\mathbf{O}$ e dividindo cada linha pela soma de seus próprios elementos).

<!--en:0b8f65ec-->
### Regiões de Decisão

<!--en:a53de328-->
Como o softmax preserva a ordenação dos logits afins $o_j = \mathbf{w}_j^\top\mathbf{x} + b_j$, a regressão softmax particiona o espaço de entrada $\mathbb{R}^d$ em poliedros convexos de faces planas (:numref:`fig_mdl-clf-decision-regions`). A classe $j$ vence onde quer que $o_j \geq o_k$ para todo $k \neq j$, o que corresponde à interseção de $q - 1$ semiespaços $(\mathbf{w}_j - \mathbf{w}_k)^\top\mathbf{x} + (b_j - b_k) \geq 0$, e classes vizinhas se encontram ao longo do hiperplano em que seus dois logits empatam. Assim como na regressão linear, as fronteiras entre classes são sempre hiperplanos *planos*; esculpir regiões de decisão curvas ou não convexas exige camadas ocultas (:numref:`chap_perceptrons`).

<!--en:c4d2f670-->
![Regiões de decisão da regressão softmax em $\mathbb{R}^2$. À esquerda: com três classes, o plano se divide em três regiões convexas que se encontram ao longo das retas onde pares de logits empatam. À direita: com duas classes, as curvas de nível de probabilidade constante $\hat{y}_1 = \sigma(o)$ são retas paralelas perpendiculares a $\mathbf{w}_1 - \mathbf{w}_2$, com a fronteira de decisão em $\hat{y}_1 = 1/2$.](../img/mdl-clf-decision-regions.svg)

<!--en:35de5731-->
Tenha em mente nossa hipótese estrutural central: cada exemplo pertence a *exatamente uma* classe de um conjunto *não ordenado*. Quando múltiplas etiquetas podem se aplicar simultaneamente à mesma entrada (*classificação multirrótulo*), usa-se uma sigmoide binária independente por etiqueta em vez de um softmax competitivo :cite:`Tsoumakas.Katakis.2007`; quando as classes seguem uma ordem natural (*regressão ordinal*), modelos especializados baseados em limiares exploram essa ordenação :cite:`Moon.Smola.Chang.ea.2010`.

<!--en:f85d63ca-->
## A Perda de Entropia Cruzada

<!--en:73a5f16e-->
### Máxima Verossimilhança

<!--en:bec5e510-->
Como devemos medir a discrepância entre nossa distribuição de probabilidade prevista $\hat{\mathbf{y}}$ e o rótulo observado $y$? Seguindo o princípio de máxima verossimilhança da :numref:`sec_linear_regression`, interpretamos $\hat{y}_j = P(y = j \mid \mathbf{x})$ como a probabilidade condicional da classe $j$. Usando o vetor one-hot $\mathbf{y} \in \{0, 1\}^q$, podemos escrever a probabilidade atribuída à classe observada $y$ como

<!--en:b1575305-->
Ao longo de $n$ exemplos de treinamento independentes, a log-verossimilhança negativa é a soma das perdas por exemplo:

<!--en:dc041fe5-->
Essa função objetivo é a *perda de entropia cruzada*. Observe como ela se comporta:

<!--en:c4f1123c-->
- Como $\hat{y}_y \in (0, 1)$, temos sempre $l(\mathbf{y}, \hat{\mathbf{y}}) > 0$. Ela se aproxima de $0$ quando $\hat{y}_y \to 1$ e diverge para $+\infty$ quando $\hat{y}_y \to 0$ (penalizando severamente erros confiantes).

<!--en:57d1ba10-->
- Em nossa imagem com logits $(1.0, 2.2, 0.3)$ e probabilidades $(0.21, 0.69, 0.10)$, se o rótulo verdadeiro for galinha ($y = 2$), a perda será $-\log 0.69 \approx 0.37$ nats; se na verdade a imagem for um cachorro ($y = 3$), a perda salta seis vezes, chegando a $-\log 0.10 \approx 2.30$ nats.

<!--en:699278a4-->
### O Gradiente

<!--en:1502b2dc-->
Vamos diferenciar a perda de entropia cruzada em relação aos logits $\mathbf{o}$. Substituindo a :eqref:`eq_softmax_y_and_o` na :eqref:`eq_l_cross_entropy` e usando $\sum_{j=1}^q y_j = 1$, expressamos a perda diretamente em termos de $\mathbf{o}$:

<!--en:7e4d9d6c-->
O primeiro termo, $\log \sum_{k=1}^q \exp(o_k)$, é a função *log-sum-exp* — um limite superior convexo e suave para $\max_k o_k$ que excede $\max_k o_k$ por no máximo $\log q$ (Exercício :exref:`ex_softmax-regression-realsoftmax`). Diferenciando em relação a $o_j$, obtemos

<!--en:416e2b45-->
Assim como na regressão linear sob perda quadrática, **o gradiente em relação aos parâmetros naturais $\mathbf{o}$ é simplesmente predição menos observação, $\hat{\mathbf{y}} - \mathbf{y}$** (uma propriedade universal dos modelos lineares generalizados da família exponencial; veja a :numref:`subsec_mdl-glm`). Em nossa imagem de galinha ($\mathbf{y} = (0, 1, 0)$), $\nabla_{\mathbf{o}}\, l = (0.21, -0.31, 0.10)$: um passo de descida de gradiente eleva o logit da galinha enquanto reduz os logits de gato e cachorro na exata proporção da massa de probabilidade que cada classe concorrente reivindicou indevidamente. Pela regra da cadeia através de $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$, o gradiente no minilote em relação a $\mathbf{W}$ é $\frac{1}{n}\mathbf{X}^\top(\hat{\mathbf{Y}} - \mathbf{Y})$, e a perda é globalmente *convexa* em $(\mathbf{W}, \mathbf{b})$ (sua hessiana em relação a $\mathbf{o}$ é a matriz de covariância de um sorteio categórico a partir de $\hat{\mathbf{y}}$; veja o Exercício :exref:`ex_softmax-regression-hessian`).

<!--en:b7ba2bb7-->
| | Regressão linear | Regressão softmax |

<!--en:cff595fd-->
| **Alvo** | contínuo $y \in \mathbb{R}$ | classe $y \in \{1, \ldots, q\}$, one-hot $\mathbf{y}$ |

<!--en:7393411a-->
| **Predição** | $\hat{y} = \mathbf{w}^\top \mathbf{x} + b$ | $\hat{\mathbf{y}} = \mathrm{softmax}(\mathbf{W}^\top \mathbf{x} + \mathbf{b})$ |

<!--en:43f0cefc-->
| **Modelo probabilístico** | gaussiano $\mathcal{N}(\hat{y}, \sigma^2)$ | categórico $\mathrm{Cat}(\hat{\mathbf{y}})$ |

<!--en:8b4b51c2-->
| **Perda (NLL)** | $\frac{1}{2}(\hat{y} - y)^2$ | $-\sum_{j=1}^q y_j \log \hat{y}_j = -\log \hat{y}_y$ |

<!--en:18bf6173-->
| **Gradiente** | $\hat{y} - y$ (em rel. a $\hat{y}$) | $\hat{\mathbf{y}} - \mathbf{y}$ (em rel. a $\mathbf{o}$) |

<!--en:f00586c1-->
### Entropia e Entropia Cruzada

<!--en:d6790b02-->
O nome *entropia cruzada* vem da teoria da informação de Claude Shannon (:numref:`sec_mdl-information_theory`). Quando ocorre um resultado de probabilidade $p$, Shannon definiu sua *surpresa* (*surprisal*, ou conteúdo de informação) como $-\log p$ (medida em *nats* ao usar logaritmos naturais, ou em *bits* ao usar $\log_2$, com $1\textrm{ nat} = 1/\log 2 \approx 1.44\textrm{ bits}$). Para uma distribuição verdadeira $\mathbf{p} = (p_1, \ldots, p_q)$ sobre $q$ classes, a surpresa esperada é sua *entropia*:

<!--en:a40ac07f-->
que varia de $0$ (quando um resultado é certo) até $\log q$ (quando todos os $q$ resultados são igualmente prováveis). Se, em vez disso, um observador codificar resultados sorteados de $\mathbf{p}$ usando um código otimizado para uma distribuição de modelo $\hat{\mathbf{p}}$, o comprimento médio de código (surpresa esperada) será a *entropia cruzada*:

<!--en:b3653eaa-->
Pela *desigualdade de Gibbs*, $H(\mathbf{p}, \hat{\mathbf{p}}) \geq H(\mathbf{p})$, com igualdade se e somente se $\hat{\mathbf{p}} = \mathbf{p}$ (a diferença entre elas é a divergência de Kullback–Leibler $D_{\mathrm{KL}}(\mathbf{p} \,\|\, \hat{\mathbf{p}}) = H(\mathbf{p}, \hat{\mathbf{p}}) - H(\mathbf{p}) \geq 0$). Comparando $H(\mathbf{p}, \hat{\mathbf{p}})$ com a :eqref:`eq_l_cross_entropy`, nossa perda por exemplo $l(\mathbf{y}, \hat{\mathbf{y}}) = H(\mathbf{y}, \hat{\mathbf{y}})$ é literalmente a entropia cruzada entre a distribuição empírica do rótulo $\mathbf{y}$ e a distribuição prevista $\hat{\mathbf{y}}$. Melhor ainda: quando uma entrada é inerentemente ambígua — digamos, uma foto borrada com $60\%$ de chance de ser uma camisa e $40\%$ de chance de ser uma camiseta —, a desigualdade de Gibbs garante que a perda esperada de entropia cruzada é minimizada de forma única quando o modelo informa as verdadeiras probabilidades calibradas $(0.6, 0.4)$, em vez de um palpite excessivamente confiante.

<!--en:59a25acf-->
## Acurácia e Confiança

<!--en:0fc2b5f0-->
### A Taxa de Erro

<!--en:a41b981a-->
Embora avaliemos classificadores pela *acurácia* (ou *taxa de erro* $= 1 - \textrm{accuracy}$), não podemos treinar diferenciando diretamente o erro zero-um. Defina a *margem* de um exemplo como o logit de sua classe verdadeira menos o maior logit concorrente:

<!--en:4897186e-->
O classificador comete um erro ($m < 0$) ou faz uma predição correta ($m > 0$) segundo uma função degrau descontínua de $m$ (:numref:`fig_mdl-clf-margin-losses`) cuja derivada vale zero em todos os pontos em que existe, privando a descida de gradiente de qualquer sinal de aprendizado. A entropia cruzada substitui esse degrau plano por um substituto convexo suave e estritamente decrescente ($\log(1 + e^{-m})$ para $q = 2$), que limita superiormente o erro zero-um (quando medido em bits dividindo-se por $\log 2$) e fornece um gradiente não nulo para todo exemplo.

<!--en:80eca7e9-->
![Erro de classificação zero-um e perda de entropia cruzada para duas classes (em bits, $\log_2(1 + e^{-m})$) em função da margem $m = o_y - \max_{j \neq y} o_j$.](../img/mdl-clf-margin-losses.svg)

<!--en:0ae5391e-->
### Calibração e Temperatura

<!--en:10acf908-->
Observe uma consequência da curva suave na :numref:`fig_mdl-clf-margin-losses`: a entropia cruzada continua diminuindo mesmo depois que $m > 0$ e a decisão de classificação já está correta. Se um conjunto de treinamento for *linearmente separável*, isto é, se algum par $(\mathbf{W}, \mathbf{b})$ classificar corretamente todos os exemplos de treinamento ($m^{(i)} > 0$ para todo $i$), então multiplicar $(\mathbf{W}, \mathbf{b})$ por qualquer fator de escala $c > 1$ multiplica todas as margens por $c$ e leva a perda de treinamento a zero sem limite (Exercício :exref:`ex_softmax-regression-separable`), empurrando todas as probabilidades previstas para perto de $0$ e $1$ sem mover a fronteira de decisão.

<!--en:6c19b57a-->
De forma mais geral, reescalonar todos os logits pelo inverso de uma *temperatura* positiva $T > 0$ antes de aplicar o softmax,

<!--en:26c6de6a-->
concentra a distribuição em direção a um argmax one-hot quando $T \to 0$ e a achata em direção à distribuição uniforme $(1/q, \ldots, 1/q)$ quando $T \to \infty$ (:numref:`fig_mdl-clf-temperature`), mantendo inalterada a ordenação dos logits (e, portanto, a acurácia do classificador). Saber se as probabilidades previstas de um modelo treinado correspondem à verdadeira acurácia empírica (*calibração*) é uma questão empírica que testamos em dados retidos na :numref:`sec_classification`.

<!--en:fca0e31e-->
![Probabilidades do softmax para os logits $\mathbf{o} = (1.0, 2.2, 0.3)$ em três temperaturas: $T = 0.25$ (concentradas), $T = 1$ (softmax padrão) e $T = 4$ (quase uniformes).](../img/mdl-clf-temperature.svg)

<!--en:30ac03ff-->
## Resumo

<!--en:3462b89d-->
A regressão softmax prevê categorias discretas não ordenadas calculando um logit afim por classe, $\mathbf{o} = \mathbf{W}^\top\mathbf{x} + \mathbf{b}$, e normalizando-os em probabilidades $\hat{y}_j = \exp(o_j)/\sum_k \exp(o_k)$, o que particiona o espaço de entrada em regiões de decisão poliédricas convexas delimitadas por hiperplanos. Como o operador softmax depende apenas das diferenças entre pares de logits $o_i - o_j = \log(\hat{y}_i/\hat{y}_j)$, ele é invariante a deslocamentos uniformes de $\mathbf{o}$ e se reduz à regressão logística binária quando $q = 2$. Maximizar a verossimilhança categórica de alvos one-hot $\mathbf{y}$ produz a perda convexa de entropia cruzada $l(\mathbf{y}, \hat{\mathbf{y}}) = -\log \hat{y}_y = \log\sum_k \exp(o_k) - o_y$, um limite superior suave para o erro de classificação zero-um cujo gradiente em relação aos logits se reduz ao resíduo $\hat{\mathbf{y}} - \mathbf{y}$. Dividir os logits por uma temperatura $T > 0$ ajusta a confiança das predições entre um argmax determinístico e uma distribuição uniforme sem alterar a ordenação das classes nem a acurácia.

<!--en:2294243a-->
## Exercícios

<!--en:82caaca3-->
1. **Softmax e sigmoide.** Pela :eqref:`eq_softmax_to_sigmoid`, a regressão logística equivale à regressão softmax com duas classes e um logit redundante removido. Um colega lhe entrega um modelo logístico ajustado $P(y = 1 \mid x) = \sigma(\hat\beta_0 + \hat\beta_1 x)$ com $\hat\beta_0 = 2$ e $\hat\beta_1 = -1$.
    1. Caracterize todos os coeficientes $(w_1, b_1)$ e $(w_2, b_2)$ do softmax de duas classes cujas predições coincidem com as do modelo logístico para todo $x$, e identifique o par com $o_2 \equiv 0$.
    1. Mostre que a descida de gradiente na perda de entropia cruzada do modelo softmax de duas classes nunca altera $w_1 + w_2$ nem $b_1 + b_2$. Suponha que a descida de gradiente parta de $w_1 = w_2 = b_1 = b_2 = 0$ nos dados de treinamento do colega e convirja para coeficientes que reproduzem o modelo logístico. Determine qual par ela atinge.

    *Adaptado de James, Witten, Hastie e Tibshirani, [An Introduction to Statistical Learning](https://www.statlearning.com/), Exercício 4.12.*

<!--en:727f8afa-->
1. **Hessiana do softmax.** Como na :numref:`subsec_softmax_and_derivatives`, escreva a perda de entropia cruzada como função dos logits, $l(\mathbf{y}, \mathbf{o}) = g(\mathbf{o}) - \mathbf{y}^\top \mathbf{o}$ com $g(\mathbf{o}) = \log \sum_k \exp(o_k)$.
    1. Calcule a hessiana $\partial^2_{\mathbf{o}}\, l(\mathbf{y}, \mathbf{o})$ e mostre que ela não depende de $\mathbf{y}$.
    1. Seja $\mathbf{e}_Y$ o vetor one-hot de uma classe $Y$ sorteada de $\mathrm{softmax}(\mathbf{o})$. Calcule a matriz de covariância de $\mathbf{e}_Y$ e mostre que ela é igual à hessiana obtida no item anterior.
    1. Conclua que $g$ é convexa e que a perda de entropia cruzada é convexa nos logits.
   :exlabel:`ex_softmax-regression-hessian`

<!--en:9bc244ce-->
1. **Modelo de Bradley–Terry.** O [Bradley--Terry model](https://en.wikipedia.org/wiki/Bradley%E2%80%93Terry_model) :cite:`Bradley.Terry.1952` usa um modelo logístico para capturar preferências. Um usuário que escolhe entre maçãs e laranjas seleciona cada item com a probabilidade dada pelo softmax de duas pontuações, $o_{\textrm{apple}}$ e $o_{\textrm{orange}}$. Adicione agora uma opção padrão de não escolher nenhum dos dois, com pontuação fixa $o_{\textrm{none}} = 0$.
    1. Determine se somar a mesma constante a $o_{\textrm{apple}}$ e $o_{\textrm{orange}}$ altera as probabilidades de escolha, primeiro sem e depois com a opção padrão. Conclua quais pontuações as escolhas observadas conseguem determinar em cada modelo.
    1. Compare a razão $P(\textrm{apple}) / P(\textrm{orange})$ com e sem a opção padrão. Descreva uma situação de escolha na qual usuários reais não manteriam essa razão fixa.

<!--en:7e67f4b0-->
1. **Log-sum-exp.** A função $\mathrm{lse}(a, b) = \log(\exp(a) + \exp(b))$ é o log-sum-exp da :numref:`subsec_softmax_and_derivatives` com dois argumentos, de modo que seu gradiente é o softmax de $(a, b)$.
    1. Demonstre que
       $$\max(a, b) < \mathrm{lse}(a, b) \leq \max(a, b) + \log 2,$$
       com igualdade à direita exatamente quando $a = b$, e mostre que a diferença para $\max(a, b)$ pode ser tornada arbitrariamente pequena. Dica: sem perda de generalidade, fixe $b = 0$ e $a \geq 0$.
    1. Demonstre que, para todo $\lambda > 0$,
       $$\max(a, b) < \lambda^{-1} \mathrm{lse}(\lambda a, \lambda b) \leq \max(a, b) + \lambda^{-1} \log 2,$$
       e conclua que $\lambda^{-1} \mathrm{lse}(\lambda a, \lambda b) \to \max(a, b)$ quando $\lambda \to \infty$.
    1. Construa um mínimo suave análogo.
    1. Estenda a definição e ambos os limites para $q$ números, mostrando que a diferença para $\max_i a_i$ é de no máximo $\log q$.
   :exlabel:`ex_softmax-regression-realsoftmax`

<!--en:d05ef142-->
1. **Temperatura.** Seja $P = \mathrm{softmax}(\mathbf{o})$, e seja $\mathrm{softmax}(\mathbf{o}/T)$ a distribuição na temperatura $T$. Suponha que escolhamos outra distribuição $Q$ com $Q(i) \propto P(i)^\alpha$ para $\alpha > 0$.
    1. Qual escolha de $\alpha$ corresponde a dobrar a temperatura? Qual escolha corresponde a reduzi-la pela metade?
    1. Suponha que exatamente $s$ dos $q$ logits atinjam o maior valor. Encontre o limite de $\mathrm{softmax}(\mathbf{o}/T)$ quando $T \to 0$.
    1. Seja $\bar{o} = \frac{1}{q}\sum_j o_j$ o logit médio. Mostre que, para $T$ grande,
       $$\mathrm{softmax}(\mathbf{o}/T)_i = \frac{1}{q} + \frac{o_i - \bar{o}}{qT} + O(T^{-2}).$$
    1. O escalonamento por temperatura ajusta um único $T$ minimizando a entropia cruzada em um conjunto retido mantendo fixos os logits do classificador. Mostre que essa entropia cruzada é uma função convexa de $\beta = 1/T$, de modo que o ajuste é um problema convexo unidimensional. Dica: use a convexidade de $g$ do Exercício :exref:`ex_softmax-regression-hessian`.
   :exlabel:`ex_softmax-regression-temperature`

<!--en:16f1b8ea-->
1. **Dados separáveis.** ● Suponha que certos parâmetros $(\mathbf{W}, \mathbf{b})$ classifiquem corretamente e sem empates todos os exemplos de treinamento: em cada exemplo, o logit da classe verdadeira supera estritamente todos os demais logits. Considere os parâmetros reescalonados $(c\mathbf{W}, c\mathbf{b})$ para $c > 0$.
    1. Mostre que a perda de entropia cruzada de cada exemplo de treinamento decresce estritamente à medida que $c$ cresce e tende a $0$ quando $c \to \infty$.
    1. Conclua que a perda de treinamento não possui minimizador e que toda sequência de parâmetros cuja perda de treinamento tende a $0$ tem norma ilimitada.
    1. Some à perda de treinamento a penalidade de decaimento de pesos da :numref:`sec_weight_decay`, aplicada tanto aos pesos quanto aos vieses, $\frac{\lambda}{2}(\|\mathbf{W}\|^2 + \|\mathbf{b}\|^2)$ com $\lambda > 0$. Mostre que a perda penalizada possui um minimizador.
   :exlabel:`ex_softmax-regression-separable`

<!--en:8b1b1974-->
1. **Erro quadrático sobre probabilidades.** Em vez da entropia cruzada, poderíamos ajustar as probabilidades previstas ao rótulo one-hot usando a perda quadrática $\frac{1}{2}\|\hat{\mathbf{y}} - \mathbf{y}\|^2$.
    1. Mostre que as derivadas do softmax são $\partial \hat{y}_k / \partial o_j = \hat{y}_k(\mathbf{1}(j = k) - \hat{y}_j)$, e use-as para calcular o gradiente da perda quadrática em relação aos logits.
    1. Para duas classes, escreva ambas as perdas como funções da margem $m$ e calcule suas derivadas em relação a $m$. Mostre que, quando $m \to -\infty$, isto é, em um erro confiante, a derivada da perda quadrática tende a 0 enquanto a da entropia cruzada tende a $-1$.
    1. Explique o que essa diferença significa para um modelo que inicia o treinamento com predições erradas porém confiantes.

<!--en:737c4e99-->
1. [code] **Truque Gumbel-max.** ● Suponha que um rótulo seja gerado perturbando cada logit com ruído independente e retornando a classe com a maior pontuação perturbada, $y = \operatorname*{argmax}_i \, (o_i + \gamma_i)$. O ruído gaussiano produz o modelo probit, cujas probabilidades de classe não têm forma fechada; outra distribuição de ruído reproduz exatamente as probabilidades do softmax. Sejam $\gamma_1, \ldots, \gamma_q$ sorteios i.i.d. da [distribuição de Gumbel](https://en.wikipedia.org/wiki/Gumbel_distribution) padrão, cuja FDA é $P(\gamma \leq z) = \exp(-\exp(-z))$.
    1. Mostre que $P(o_k + \gamma_k \leq z) = \exp(-\exp(o_k)\exp(-z))$.
    1. Mostre que $P\left(\operatorname{argmax}_i \, (o_i + \gamma_i) = k\right) = \mathrm{softmax}(\mathbf{o})_k$. Dica: condicione no valor de $o_k + \gamma_k$ e use a substituição $u = \exp(-z)$.
    1. Conclua que reescalonar o ruído, $\gamma_i \mapsto T\gamma_i$, amostra de $\mathrm{softmax}(\mathbf{o}/T)$.
    1. Verifique seu resultado numericamente: para $\mathbf{o} = (1.0, 2.2, 0.3)$ e $T \in \{0.25, 1, 4\}$, sorteie $10^5$ amostras de $\operatorname{argmax}_i (o_i + T\gamma_i)$ e confirme que as frequências dos rótulos coincidem com $\mathrm{softmax}(\mathbf{o}/T)$ a menos do erro de Monte Carlo.
   :exlabel:`ex_softmax-regression-gumbel-max-trick`

<!--en:50084103-->
[Discussões](https://d2l.discourse.group/t/46)

<!--en:36f0b13e-->
Regressão Softmax: Modelos Lineares para Probabilidades Categóricas<br>**codificação one-hot · logits afins · softmax · invariância a deslocamentos · entropia cruzada · gradiente $\hat{\mathbf{y}} - \mathbf{y}$ · temperatura**

<!--en:51e06648-->
::: {.slide title="Por Que a Regressão Escalar Falha em Categorias Não Ordenadas"}

<!--en:d152545d-->
[Motivação e Modo de Falha]{.kicker}

<!--en:030ddbb0-->
Classificar fotos de vestuário em $q = 10$ categorias não ordenadas via regressão escalar contínua falha de imediato:

<!--en:1e6a103a-->
- **Ordenação métrica arbitrária:** prever $\hat{y} = 5.5$ coloca uma foto a meio caminho entre casaco ($5$) e sandália ($6$), impondo uma falsa ordem numérica.

<!--en:1f91e0b4-->
- **Penalidades distorcidas de erro quadrático:** sob $\frac{1}{2}(\hat{y} - y)^2$, confundir camiseta ($1$) com bota de cano curto ($10$) custa $(10 - 1)^2 = 81\times$ mais do que confundi-la com calça ($2$).

<!--en:f8880c0c-->
- **Necessidade de distribuições calibradas:** decisões posteriores exigem um vetor completo de probabilidades $\hat{\mathbf{y}} \in \Delta^q$ sobre todas as $q$ classes candidatas.

<!--en:cf1d8eda-->
::: {.slide title="A Codificação One-Hot Representa Categorias como Distribuições"}

<!--en:6aeaf080-->
[Representação dos Alvos]{.kicker}

<!--en:7633bef6-->
Considere uma imagem em tons de cinza de $2 \times 2$ com quatro características de pixel $(x_1, x_2, x_3, x_4)$ e $q = 3$ classes: gato ($1$), galinha ($2$) e cachorro ($3$):

<!--en:8ff99205-->
- **Vetor de rótulo one-hot:** codifique a classe $y \in \{1, \ldots, q\}$ como $\mathbf{y} \in \{0, 1\}^q$ com $y_y = 1$ e $0$ nas demais posições: gato $(1, 0, 0)$, galinha $(0, 1, 0)$, cachorro $(0, 0, 1)$.

<!--en:4014c6b7-->
- **Vértices simétricos do simplex:** todo par de categorias distintas fica à distância euclidiana exata $\|\mathbf{e}_i - \mathbf{e}_j\|_2 = \sqrt{2}$, eliminando qualquer ordenação artificial.

<!--en:4dc9e57d-->
- **Convenção de memória:** a matemática usa o vetor one-hot $\mathbf{y} \in \{0, 1\}^q$; o código armazena o índice inteiro $y \in \{0, \ldots, q-1\}$ em espaço $O(1)$.

<!--en:28932788-->
::: {.slide title="Uma Pontuação Afim (Logit) por Classe Candidata"}

<!--en:21279914-->
[A Camada Linear]{.kicker}

<!--en:d750184d-->
A regressão softmax atribui a cada classe $j \in \{1, \ldots, q\}$ seu próprio vetor de pesos $\mathbf{w}_j \in \mathbb{R}^d$ e viés $b_j \in \mathbb{R}$:

<!--en:a0a2f725-->
- **Pontuações de classe não normalizadas (logits):** para a entrada $\mathbf{x} \in \mathbb{R}^d$, a classe $j$ recebe a pontuação afim $o_j = \mathbf{w}_j^\top\mathbf{x} + b_j$.

<!--en:db0b14f8-->
- **Forma matricial:** empilhar as colunas $\mathbf{w}_j$ em $\mathbf{W} \in \mathbb{R}^{d \times q}$ e os vieses em $\mathbf{b} \in \mathbb{R}^q$ fornece:
  $$\mathbf{o} = \mathbf{W}^\top \mathbf{x} + \mathbf{b}$$

<!--en:45cff44f-->
- **Contagem de parâmetros:** uma imagem de $2\times 2$ ($d=4, q=3$) usa $4\times 3 + 3 = 15$ parâmetros; uma imagem de $28\times 28$ do Fashion-MNIST ($d=784, q=10$) usa $7{,}840 + 10 = 7{,}850$ parâmetros.

<!--en:051da6b3-->
::: {.slide title="O Operador Softmax Mapeia Logits em Probabilidades"}

<!--en:2c199c46-->
[Normalização de Probabilidades]{.kicker}

<!--en:3cedb8df-->
O operador **softmax** exponencia cada logit e divide pela soma de partição:

<!--en:0b0aa5ec-->
- **Exemplo concreto:** os logits $\mathbf{o} = (1.0, 2.2, 0.3)$ produzem as exponenciais $(2.72, 9.03, 1.35)$ (soma $13.09$), resultando em $\hat{\mathbf{y}} = (0.21, 0.69, 0.10)$.

<!--en:16ee7dbc-->
- **Simplex válido e preservação de ordem:** todo $\hat{y}_j \in (0, 1)$, $\sum_j \hat{y}_j = 1$ e $\operatorname{argmax}_j \hat{y}_j = \operatorname{argmax}_j o_j$.

<!--en:e1392bd8-->
::: {.slide title="Invariância a Deslocamentos e Razões de Log-Chances"}

<!--en:c0b4c506-->
[Propriedades Estruturais do Softmax]{.kicker}

<!--en:172408ed-->
As exponenciais convertem deslocamentos aditivos em um fator comum que se cancela:

<!--en:0af42c52-->
- **Diferenças de logits são log-chances:** $o_i - o_j = \log(\hat{y}_i / \hat{y}_j)$, logo galinha ($2.2$) vs. gato ($1.0$) tem razão de chances $e^{1.2} \approx 3.3\times$.

<!--en:830d2ff2-->
- **Proteção contra overflow:** subtrair $c = \max_k o_k$ mantém todo expoente $\le 0$, evitando o overflow em `float32` ($o > 88.7$).

<!--en:fc9c5e25-->
::: {.slide title="O Softmax de Duas Classes Reduz-se à Regressão Logística"}

<!--en:59cb1be9-->
[Conexão com a Classificação Binária]{.kicker}

<!--en:295d155f-->
Quando $q = 2$, a invariância a deslocamentos implica que as duas probabilidades dependem apenas da diferença escalar $o = o_1 - o_2$:

<!--en:4cd53c4e-->
- **Equivalência com a sigmoide logística:** aqui $\sigma(o) = (1 + e^{-o})^{-1}$ e $\hat{y}_2 = 1 - \hat{y}_1 = \sigma(-o)$.

<!--en:5e011d26-->
- **Parametrização redundante:** os parâmetros $(\mathbf{w}_1, b_1), (\mathbf{w}_2, b_2)$ colapsam em um único vetor diferença $(\mathbf{w}_1 - \mathbf{w}_2, b_1 - b_2)$ com log-chances $o = \log(\hat{y}_1 / \hat{y}_2)$.

<!--en:b9f2713f-->
::: {.slide title="Vetorizando o Softmax ao Longo de um Minilote"}

<!--en:aea699a2-->
[Formulação Matricial em Lote]{.kicker}

<!--en:05d61d2a-->
No código, processamos um minilote de $n$ exemplos com $d$ características em uma única GEMM seguida de um softmax por linha:

<!--en:3db3eec2-->
- **Formas dos tensores:** $\mathbf{X} \in \mathbb{R}^{n \times d}$ vezes $\mathbf{W} \in \mathbb{R}^{d \times q}$ mais $\mathbf{b} \in \mathbb{R}^{1 \times q}$ por broadcasting produz $\mathbf{O} \in \mathbb{R}^{n \times q}$.

<!--en:40a5e5f4-->
- **Normalização por linha:** divida cada linha $i$ por sua própria soma de partição $\sum_{k=1}^q \exp(O_{ik})$ (`axis=1, keepdims=True`).

<!--en:eca08435-->
::: {.slide title="Geometria das Regiões de Decisão do Softmax"}

<!--en:a376ac07-->
[Fronteiras de Decisão Lineares]{.kicker}

<!--en:2387ae60-->
Como o softmax preserva a ordenação dos logits, a classe $j$ vence onde quer que $o_j \ge o_k$ para todo $k \neq j$:

<!--en:9a9bdfdf-->
- **Interseção de semiespaços:** a condição $o_j \ge o_k$ expande-se em $(\mathbf{w}_j - \mathbf{w}_k)^\top\mathbf{x} + (b_j - b_k) \ge 0$, de modo que cada região de decisão é um **poliedro convexo** de faces planas formado pela interseção de $q - 1$ semiespaços.

<!--en:fec20a2a-->
- **Fronteiras por hiperplanos entre pares:** classes vizinhas $j$ e $k$ se encontram ao longo do hiperplano plano onde seus logits empatam ($o_j = o_k$).

<!--en:cf1fd0c7-->
- **Hipótese de escopo:** saídas competitivas de softmax supõem classes *mutuamente exclusivas e não ordenadas* (tarefas multirrótulo usam sigmoides binárias independentes por etiqueta).

<!--en:215f86e4-->
::: {.slide title="A Máxima Verossimilhança Produz a Perda de Entropia Cruzada"}

<!--en:8661b186-->
[Dedução Probabilística da Perda]{.kicker}

<!--en:979f3d60-->
A log-verossimilhança negativa de observar a classe verdadeira $y$ (one-hot $\mathbf{y} \in \{0, 1\}^q$) sob $\hat{y}_j = P(y = j \mid \mathbf{x})$ é a **perda de entropia cruzada**:

<!--en:f5b7b7f0-->
- **Comportamento nos extremos:** $l \to 0$ quando $\hat{y}_y \to 1$ e diverge para $+\infty$ quando $\hat{y}_y \to 0$, penalizando fortemente erros confiantes.

<!--en:e0363296-->
- **Exemplo concreto em $(0.21, 0.69, 0.10)$:** galinha verdadeira ($y = 2$) custa $-\log 0.69 \approx 0.37\text{ nats}$; cachorro verdadeiro ($y = 3$) salta seis vezes para $-\log 0.10 \approx 2.30\text{ nats}$.

<!--en:53e48b49-->
::: {.slide title="Por Que o Erro Quadrático Falha em Probabilidades do Softmax"}

<!--en:cf6aff1d-->
[Armadilha de Otimização: Desaparecimento de Gradientes em Erros Grosseiros]{.kicker}

<!--en:c06df28a-->
Minimizar o erro quadrático $\frac{1}{2}\|\hat{\mathbf{y}} - \mathbf{y}\|_2^2$ nas saídas do softmax estagna diante de erros confiantes:

<!--en:430d20bf-->
- **Saturação do jacobiano do softmax:** como $\partial \hat{y}_k / \partial o_j = \hat{y}_k(\mathbf{1}_{j=k} - \hat{y}_j)$ carrega um fator $\hat{y}_k$, qualquer classe com $\hat{y}_y \to 0$ tem derivada em relação aos logits tendendo a zero.

<!--en:0fe7cb75-->
- **O log cancela a exp na entropia cruzada:** para a margem de duas classes $m = o_y - o_{\text{other}} \ll 0$, o gradiente da perda quadrática $-2\sigma(m)(1-\sigma(m))^2 \to 0$, enquanto o gradiente da entropia cruzada $-(1-\sigma(m)) \to -1$ fornece uma força restauradora unitária completa.

<!--en:80ede376-->
::: {.slide title="Forma Log-Sum-Exp e o Gradiente Residual"}

<!--en:b583b4e5-->
[Dedução do Gradiente Exato]{.kicker}

<!--en:e005eb53-->
Escrevendo a entropia cruzada diretamente em termos dos logits $\mathbf{o}$ por meio da função **log-sum-exp**:

<!--en:7c84373d-->
Diferenciar em relação a $o_j$ fornece o vetor residual exato:

<!--en:9da05788-->
- **Predição menos observação:** para $\hat{\mathbf{y}} = (0.21, 0.69, 0.10)$ e galinha verdadeira $\mathbf{y} = (0, 1, 0)$, $\nabla_{\mathbf{o}}\, l = (0.21, -0.31, 0.10)$ eleva galinha e suprime as concorrentes proporcionalmente.

<!--en:6e109b2e-->
::: {.slide title="Gradientes dos Pesos e Convexidade Global"}

<!--en:65b1925a-->
[Regra da Cadeia até os Parâmetros]{.kicker}

<!--en:d907fa48-->
Retropropagar por $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$ fornece os gradientes dos parâmetros no minilote:

<!--en:690f32bf-->
- **Ajuste dos gabaritos:** para um único exemplo $\mathbf{x}$, $-\nabla_{\mathbf{w}_j} l = (y_j - \hat{y}_j)\mathbf{x}$ puxa o gabarito da classe verdadeira $\mathbf{w}_y$ na direção de $\mathbf{x}$ e afasta os gabaritos concorrentes $\mathbf{w}_{j \neq y}$.

<!--en:6533be40-->
- **Convexidade global:** a hessiana nos logits $\nabla^2_{\mathbf{o}}\, l = \mathrm{diag}(\hat{\mathbf{y}}) - \hat{\mathbf{y}}\hat{\mathbf{y}}^\top \succeq \mathbf{0}$ é uma matriz de covariância categórica, tornando $L(\mathbf{W}, \mathbf{b})$ globalmente convexa.

<!--en:07b3daa1-->
::: {.slide title="Visão da Teoria da Informação: Surpresa, Entropia e KL"}

<!--en:aada7e2a-->
[Por Que Se Chama Entropia Cruzada]{.kicker}

<!--en:88616b71-->
Na teoria da informação de Shannon, um evento de probabilidade $p$ carrega **surpresa** $-\log p$:

<!--en:fa1a23c8-->
- **Decomposição em entropia + divergência KL:**
  $$H(\mathbf{p}, \hat{\mathbf{p}}) = -\sum_{j=1}^q p_j \log \hat{p}_j = H(\mathbf{p}) + D_{\mathrm{KL}}(\mathbf{p} \,\|\, \hat{\mathbf{p}})$$

<!--en:6f00544a-->
- **Desigualdade de Gibbs ($D_{\mathrm{KL}} \ge 0$):** como $D_{\mathrm{KL}}(\mathbf{p} \,\|\, \hat{\mathbf{p}}) = 0 \iff \hat{\mathbf{p}} = \mathbf{p}$, a entropia cruzada esperada é minimizada de forma única quando as probabilidades previstas coincidem com a verdadeira distribuição condicional $\hat{\mathbf{p}} = \mathbf{p}$ (regra de pontuação própria).

<!--en:6dd172eb-->
::: {.slide title="Entropia Cruzada como Substituto Suave para o Erro 0–1"}

<!--en:4912f6ba-->
[Acurácia vs. Treinamento Diferenciável]{.kicker}

<!--en:72cb2216-->
Defina a **margem** de classificação de um exemplo como o logit da classe verdadeira menos o maior logit concorrente, $m = o_y - \max_{j \neq y} o_j$:

<!--en:31c11dd5-->
- **O erro zero-um não é diferenciável:** o classificador erra quando $m < 0$ e acerta quando $m > 0$. Essa função degrau tem derivada $0$ em todo ponto em que existe, fornecendo sinal nulo de gradiente.

<!--en:011d2bcb-->
- **Limite superior convexo:** a entropia cruzada de duas classes em bits, $\log_2(1 + e^{-m})$, é um limite superior convexo, suave e estritamente decrescente para o erro $0\text{--}1$.

<!--en:950c63bb-->
- **Limite por erro:** todo exemplo classificado incorretamente ($m \le 0$) incorre em pelo menos $\log 2 \approx 0.693\text{ nats}$ ($1\text{ bit}$) de perda de entropia cruzada.

<!--en:e9b79c77-->
::: {.slide title="Dados Separáveis, Pesos Ilimitados e Temperatura"}

<!--en:e803cd61-->
[Confiança vs. Fronteiras de Decisão]{.kicker}

<!--en:00b8df06-->
Como a entropia cruzada continua diminuindo para $m > 0$, minimizá-la empurra as probabilidades previstas para perto de $0$ e $1$ mesmo depois que todas as decisões já estão corretas:

<!--en:48caf8af-->
- **Disparo dos pesos em dados linearmente separáveis:** se $(\mathbf{W}, \mathbf{b})$ classifica todos os pontos de treinamento corretamente ($m^{(i)} > 0$), reescalonar $(c\mathbf{W}, c\mathbf{b})$ com $c \to \infty$ leva a perda a $0$ sem limite mantendo inalterada a fronteira de decisão; o decaimento de pesos ($\frac{\lambda}{2}\|\mathbf{W}\|_F^2$) restaura um minimizador finito.

<!--en:2ab1d826-->
- **Escalonamento por temperatura:** dividir os logits por $T > 0$ antes do softmax:
  $$\hat{\mathbf{y}}(T) = \mathrm{softmax}(\mathbf{o} / T)$$
  concentra a distribuição em direção ao argmax quando $T \to 0$ e a achata em direção a $(1/q, \ldots, 1/q)$ quando $T \to \infty$, sem alterar $\operatorname{argmax}_j o_j$ nem a acurácia.

<!--en:a7ef2c68-->
::: {.slide title="Teste de Conceitos: Invariância do Softmax e Entropia Cruzada"}

<!--en:26a317d8-->
[Teste de Conceitos]{.kicker}

<!--en:289f582b-->
Resolva as três questões a seguir a partir das propriedades do softmax e da entropia cruzada:

<!--en:f8c9cf28-->
1. **Invariância a deslocamentos:** dado $\mathrm{softmax}(2, 0, 0) \approx (0.79, 0.11, 0.11)$ pois $e^2 \approx 7.39$, quanto vale $\mathrm{softmax}(102, 100, 100)$, e quantas vezes mais provável é a classe $1$ do que a classe $2$?

<!--en:99d4cc00-->
2. **Calibração honesta (desigualdade de Gibbs):** para imagens ambíguas que são camisas em $60\%$ das vezes e camisetas em $40\%$ das vezes, qual previsão constante atinge menor entropia cruzada esperada: $(0.6, 0.4)$ ou $(0.9, 0.1)$?

<!--en:bd9181db-->
3. **Limite pelo substituto de erro:** se um classificador atinge perda média de entropia cruzada de $0.10\text{ nats}$ em $60{,}000$ imagens de treinamento, no máximo quantas imagens de treinamento ele pode classificar incorretamente?

<!--en:19bc6c25-->
**Respostas:** **(1)** Subtrair $100$ de cada logit resulta em $\mathrm{softmax}(2, 0, 0) \approx (0.79, 0.11, 0.11)$, com razão $e^{102-100} = e^2 \approx 7.39$. **(2)** $(0.6, 0.4)$ fornece $H(\mathbf{p}) = -0.6\log 0.6 - 0.4\log 0.4 \approx 0.67\text{ nats}$, superando $(0.9, 0.1)$ com $-0.6\log 0.9 - 0.4\log 0.1 \approx 0.98\text{ nats}$. **(3)** A perda total é $60{,}000 \times 0.10 = 6{,}000\text{ nats}$, e cada erro ($m \le 0$) custa ao menos $\log 2 \approx 0.693\text{ nats}$, logo há no máximo $6{,}000 / 0.693 \approx 8{,}656$ erros ($14.4\%$).

<!--en:a25aa511-->
::: {.slide title="Resumo: Principais Conclusões sobre Regressão Softmax"}

<!--en:27de615d-->
[Resumo da Seção]{.kicker}

<!--en:4a627f54-->
| Conceito | Forma matemática | Propriedade principal / papel prático |

<!--en:3096746b-->
| **Alvo one-hot** | $\mathbf{y} \in \{0, 1\}^q,\; y_y = 1,\; \sum_j y_j = 1$ | Coloca todos os pares de classes à mesma distância $\sqrt{2}$; distribuição categórica válida |

<!--en:e01156b6-->
| **Logits afins em lote** | $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b} \in \mathbb{R}^{n \times q}$ | $d \cdot q + q$ parâmetros ($7{,}850$ no Fashion-MNIST); fronteiras são hiperplanos planos |

<!--en:d4656ee0-->
| **Operador softmax** | $\hat{y}_j = \exp(o_j) / \sum_{k=1}^q \exp(o_k)$ | Preserva a ordem ($\operatorname{argmax} \hat{y}_j = \operatorname{argmax} o_j$); invariante a deslocamentos ($\mathrm{softmax}(\mathbf{o}+c\mathbf{1}) = \mathrm{softmax}(\mathbf{o})$) |

<!--en:7550af2d-->
| **Log-chances e limite $q=2$** | $o_i - o_j = \log(\hat{y}_i / \hat{y}_j),\; \hat{y}_1 = \sigma(o_1 - o_2)$ | Diferenças de logits são log-chances; softmax de 2 classes equivale à regressão logística binária |

<!--en:65d6bb54-->
| **Perda de entropia cruzada** | $l(\mathbf{y}, \hat{\mathbf{y}}) = -\log \hat{y}_y = \log\sum_k \exp(o_k) - o_y$ | Log-verossimilhança negativa; convexa em $(\mathbf{W}, \mathbf{b})$; limita superiormente o erro $0\text{--}1$ ($\ge \log 2$ nos erros) |

<!--en:299a326f-->
| **Gradientes nos logits e pesos** | $\nabla_{\mathbf{o}} l = \hat{\mathbf{y}} - \mathbf{y},\; \nabla_{\mathbf{W}} L = \frac{1}{n}\mathbf{X}^\top(\hat{\mathbf{Y}}-\mathbf{Y})$ | Predição menos alvo; não se anula em erros confiantes (ao contrário do erro quadrático) |

<!--en:76b48bf1-->
| **Escalonamento por temperatura** | $\hat{\mathbf{y}}(T) = \mathrm{softmax}(\mathbf{o} / T),\; T > 0$ | Ajusta a confiança ($T \to 0$ argmax, $T \to \infty$ uniforme) sem alterar as classes previstas |
