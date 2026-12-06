<!--en:7b3eabfb-->
# Estatística

<!--en:3e4889cc-->
Todo modelo neste livro acaba sendo julgado por um número calculado em dados retidos: uma acurácia de teste, uma perda de validação ou uma pontuação em benchmark. Tendemos a tratar esse número como uma propriedade intrínseca do modelo, mas ele também reflete os exemplos específicos que por acaso caíram no conjunto de teste. Suponha que um classificador responda corretamente a 912 de 1000 questões de teste, resultando em uma acurácia de 91.2%. Em outro conjunto de 1000 questões da mesma fonte, ele pontuaria um pouco acima ou um pouco abaixo, de modo que 91.2% é na verdade uma única realização de uma variável aleatória. Suponha agora que um segundo modelo responda corretamente a 921 dessas mesmas questões. Ele é realmente melhor, ou esse lote específico de questões apenas o favoreceu por acaso?

<!--en:b700e944-->
A estatística responde a perguntas como essa investigando como uma estimativa flutuaria ao longo de todas as amostras alternativas que nunca sorteamos. Essas flutuações seguem uma distribuição, a *distribuição amostral* da estimativa, e todas as ferramentas desta seção são construídas para descrevê-la ou raciocinar com ela. Seu centro e sua dispersão informam se uma estimativa está sistematicamente deslocada do alvo e quão amplamente ela se espalha. Um teste de hipóteses verifica se uma diferença observada cabe confortavelmente dentro da dispersão que o puro acaso produziria. Um intervalo de confiança reúne todos os valores do parâmetro que os dados não conseguem descartar. E quando nenhuma fórmula em forma fechada descreve a distribuição amostral, o bootstrap a simula diretamente a partir dos dados disponíveis.

<!--en:44be3e11-->
No aprendizado profundo, essas ferramentas importam porque quase toda decisão de engenharia apoia-se na comparação de números ruidosos: qual modelo implantar, qual hiperparâmetro vence ou se uma nova ideia ajudou. Agir com base em uma diferença menor que seu próprio ruído não é melhor do que lançar uma moeda. Enquanto as seções anteriores deste capítulo descreveram como os dados se comportam quando a distribuição subjacente é conhecida, esta seção trabalha na direção oposta, convertendo dados observados em estimativas acompanhadas de barras de erro honestas. Os dados nem precisam vir do mundo externo. Quando aproximamos uma esperança pela média de amostras geradas no computador (uma estimativa de Monte Carlo), o resultado nada mais é que outra média amostral, de modo que a mesma teoria fornece sua barra de erro (:numref:`subsec_mdl-monte-carlo`). Da mesma forma, a acurácia de teste comporta-se como uma moeda lançada uma vez por questão, de modo que a moeda das seções anteriores (9 caras em 13 lançamentos) reaparecerá pelo caminho como verificação de coerência.

<!--en:9d7c5d8a-->
Se você guardar apenas três ideias desta seção, que sejam estas: o erro quadrático médio separa-se de forma limpa em viés ao quadrado mais variância; um valor-$p$ tem distribuição uniforme quando a hipótese nula é verdadeira; e um intervalo de confiança é simplesmente o conjunto de valores do parâmetro que um teste de hipóteses deixa de rejeitar. Em uma primeira leitura, você pode passar rapidamente pelas discussões sobre consistência e método delta. Mantenha apenas uma ressalva em mente o tempo todo: todas as garantias abaixo supõem que o estimador ou teste foi escolhido *antes* de olhar para os dados. Ao final da seção, veremos com que facilidade essas garantias se rompem quando isso não acontece.

<!--en:9627cba8-->
## Estimadores e Sua Distribuição Amostral

<!--en:43ee10e4-->
Antes de decidirmos o quanto confiar naquela acurácia de 91.2%, precisamos de um nome preciso para a regra que a produziu e de um modelo probabilístico simples para a chegada das questões de teste.

<!--en:14eb52b4-->
### Estimadores e a Proporção Amostral

<!--en:c27cf192-->
Um *estimador* é qualquer regra que transforma uma amostra $x_1,\ldots,x_n$ em um número $\hat\theta_n$ destinado a aproximar um parâmetro desconhecido $\theta$. A média amostral, a mediana amostral e a fração de respostas corretas em um conjunto de teste são todas estimadores. Como os dados são aleatórios, $\hat\theta_n$ também é aleatório, e sua distribuição ao longo de amostras repetidas de tamanho $n$ é sua *distribuição amostral*.

<!--en:fe018916-->
Para modelar a acurácia de teste de nosso classificador, seja $x_i=1$ se o modelo responde corretamente à questão $i$ e $x_i=0$ caso contrário. Supondo que as questões de teste sejam sorteadas independentemente de um grande acervo no qual a acurácia verdadeira do classificador é $\theta$, os indicadores $x_i$ são variáveis aleatórias i.i.d. de Bernoulli com média $\theta$. Nossa estimativa é a proporção amostral $\hat\theta$ de respostas corretas entre as $n$ questões. Pela linearidade da esperança, $\mathbb{E}[\hat\theta]=\theta$ e, como na :numref:`sec_prob`, sua variância é $\textrm{Var}(\hat\theta)=\theta(1-\theta)/n$. Em outras palavras, a proporção amostral centra-se exatamente na acurácia verdadeira, e seu erro típico encolhe à taxa $1/\sqrt n$. Substituir $\theta=0.912$ e $n=1{,}000$ fornece um desvio padrão de $\sqrt{0.912\cdot0.088/1000}\approx0.0090$, ou cerca de 0.9 ponto percentual. Pelo teorema central do limite, a distribuição amostral é bem aproximada por uma gaussiana, de modo que cerca de 95% dos conjuntos de teste produzem uma acurácia dentro de $\pm1.8$ ponto percentual de $\theta$.

<!--en:2374dd4c-->
Em vez de confiar apenas em fórmulas, podemos observar diretamente essa distribuição amostral. Vamos simular 10 000 conjuntos de teste independentes de 1000 questões para um classificador cuja acurácia verdadeira é $0.912$ e verificar a média e a dispersão das acurácias resultantes.

<!--en:3cf80c7f-->
Exatamente como previu a fórmula, as acurácias simuladas concentram-se em torno de $0.912$ com desvio padrão de $0.0090$. Essa nuvem de 10 000 números, representando acurácias em conjuntos de teste hipotéticos que nunca sorteamos, é o objeto sobre o qual raciocinam todas as ferramentas desta seção.

<!--en:4793216c-->
Voltemos agora ao nosso segundo modelo, que respondeu corretamente a 921 questões. Se sua pontuação tivesse sido medida em um conjunto de teste separado e independente de 1000 questões, a diferença observada de $0.009$ entre as duas acurácias teria desvio padrão $\sqrt{0.0090^2+0.0085^2}\approx0.012$, em que $0.0085$ vem de avaliar a mesma fórmula em $0.921$. Uma diferença de $0.009$ equivale a apenas cerca de 0.7 de seu próprio erro padrão, longe de bastar para separar os dois modelos. Aqui, porém, ambos os modelos foram avaliados nas *mesmas* 1000 questões. Na :numref:`subsec_mdl-paired-comparisons`, veremos quão mais nítida se torna a comparação quando aproveitamos esse conjunto de teste compartilhado.

<!--en:78261cde-->
### Viés e Variância

<!--en:1ce619a2-->
Um estimador pode errar o alvo verdadeiro de duas maneiras distintas: pode apontar fora do centro em média, ou pode espalhar-se amplamente em torno de sua própria média. O *viés* de $\hat\theta_n$ mede o primeiro tipo de erro, o deslocamento sistemático entre o valor médio do estimador e o parâmetro verdadeiro,

<!--en:f0deca55-->
em que a esperança é tomada sobre o sorteio aleatório da amostra. Quando o viés vale zero para todos os valores possíveis de $\theta$, dizemos que o estimador é *não viesado*. A *variância* mede o segundo tipo de erro, quão amplamente $\hat\theta_n$ flutua em torno de seu próprio centro, e sua raiz quadrada é o *erro padrão*,

<!--en:ee3ce9a8-->
Em termos simples, o viés informa onde as estimativas caem em média, enquanto o erro padrão informa quão longe dessa média costuma cair um sorteio típico. Em nosso exemplo de acurácia, a proporção amostral tem viés $0$ e erro padrão $0.009$. Observe que a variância é medida em torno da própria média do estimador, e não em torno de $\theta$: uma regra teimosa que ignora completamente os dados e sempre retorna $0.5$ tem variância zero, de modo que todo o seu erro provém do viés.

<!--en:3a027d2c-->
### A Variância Amostral

<!--en:93d6d93e-->
A proporção amostral é não viesada, o que poderia fazer a ausência de viés parecer automática. Contudo, um estimador viesado aparece imediatamente assim que tentamos calcular um erro padrão a partir dos dados. O erro padrão de uma média amostral depende da variância populacional $\sigma^2$, que quase nunca é conhecida e precisa ser estimada a partir da mesma amostra. A escolha mais natural é a *variância por substituição*, o desvio quadrático médio em relação à média amostral $\bar x$,

<!--en:0b64bdaa-->
Surpreendentemente, $s_0^2$ é sistematicamente pequena demais. Por quê? Porque $\bar x$ é o único ponto que minimiza a soma dos desvios quadráticos para *esta* amostra específica. Medir desvios em relação à média verdadeira $\mu$, um ponto diferente, sempre produz uma soma maior, de modo que substituir $\mu$ por $\bar x$ encolhe o numerador.

<!--en:082a5c5c-->
A menor amostra não trivial, $n=2$, torna evidente o tamanho desse encolhimento. Aqui a média amostral é simplesmente o ponto médio entre $x_1$ e $x_2$, de modo que ambos os desvios valem $\pm(x_1-x_2)/2$, fornecendo

<!--en:f07e6b6e-->
Como $x_1$ e $x_2$ são independentes com média $\mu$ e variância $\sigma^2$, sua diferença $x_1-x_2$ tem média $0$ e variância $2\sigma^2$. O lado direito tem, portanto, esperança $\sigma^2$. Se dividirmos por $n=2$, obteremos $\sigma^2/2$ em média, apenas metade da variância verdadeira. Dividir por $n-1=1$, em contrapartida, recupera $\sigma^2$ em média. Notavelmente, exatamente a mesma correção $n-1$ remove o viés para todo tamanho amostral $n$.

<!--en:64e20ec2-->
**Proposição (variância amostral não viesada).** *Sejam $x_1,\ldots,x_n$ variáveis i.i.d. com média $\mu$ e variância finita $\sigma^2$, e seja $n\ge2$. Então*

<!--en:44a6ea0b-->
**Demonstração.** Para comparar os desvios em torno de $\bar x$ com aqueles em torno de $\mu$, escreva $x_i-\bar x=(x_i-\mu)-(\bar x-\mu)$ e expanda o quadrado. Usar $\sum_i(x_i-\mu)=n(\bar x-\mu)$ para simplificar o termo cruzado fornece

<!--en:7ad3f523-->
O termo cruzado vale duas vezes o último termo com sinal oposto, de modo que centralizar em $\bar x$ em vez de $\mu$ subtrai $n(\bar x-\mu)^2$ da soma de quadrados. Tome agora a esperança de ambos os lados. Cada termo $\mathbb{E}[(x_i-\mu)^2]$ vale $\sigma^2$, logo a primeira soma tem esperança $n\sigma^2$. Enquanto isso, a média amostral tem variância $\sigma^2/n$, de modo que $\mathbb{E}[n(\bar x-\mu)^2]=\sigma^2$. A soma dos desvios quadráticos tem, portanto, esperança $(n-1)\sigma^2$, e dividir por $n-1$ produz $\mathbb{E}[s^2]=\sigma^2$. $\blacksquare$

<!--en:d4f11f51-->
Uma maneira útil de lembrar esse fator é por meio dos *graus de liberdade*. Os $n$ desvios $x_i-\bar x$ estão restritos a somar zero, de modo que apenas $n-1$ deles podem variar livremente: estimar $\bar x$ a partir dos dados consome um grau de liberdade. A variância por substituição $s_0^2$ tem viés $\frac{n-1}{n}\sigma^2-\sigma^2=-\sigma^2/n$, relevante para $n$ pequeno e nulo no limite à medida que a amostra cresce.

<!--en:8eb90549-->
Vale registrar uma ressalva: a ausência de viés não sobrevive a transformações não lineares. Pela desigualdade de Jensen aplicada à função côncava raiz quadrada, vale $\mathbb{E}[s]\le\sqrt{\mathbb{E}[s^2]}=\sigma$, com desigualdade estrita sempre que $s$ não é constante. Para dados gaussianos em $n=2$, o desvio padrão amostral é $s=|x_1-x_2|/\sqrt2$, cuja esperança vale $\mathbb{E}[s]=\sigma\sqrt{2/\pi}\approx0.80\,\sigma$. Assim, extrair a raiz quadrada de uma estimativa não viesada da variância ainda subestima o desvio padrão em 20% na média.

<!--en:b9cc5622-->
Em bibliotecas numéricas, escolhe-se entre esses dois denominadores por meio de um argumento de “delta de graus de liberdade”: `np.var(x, ddof=0)` divide por $n$, enquanto `np.var(x, ddof=1)` divide por $n-1$.

<!--en:76077a21-->
### A Decomposição de Viés–Variância

<!--en:3b8be72c-->
Para ver viés e variância interagirem, vamos construir um estimador que deliberadamente troca um pelo outro. Suponha que observemos $n=30$ medições ruidosas $x_i\sim\mathcal N(\theta,\sigma^2)$ com $\theta=1$ e $\sigma=4$. A média amostral usual $\bar x$ é não viesada, com variância $\sigma^2/n=16/30\approx0.533$ (erro padrão $0.73$). Considere agora a *média contraída* $c\,\bar x$ para um fator $0<c<1$, que puxa a média amostral na direção de $0$. Puxar para zero introduz um viés de $c\theta-\theta=(c-1)\theta$, mas também comprime a variância para $c^2\sigma^2/n$. Em $c=0.65$, o viés é $-0.35$, enquanto o erro padrão cai acentuadamente de $0.73$ para $0.47$. A :numref:`fig_mdl-sampling-distribution` mostra ambas as distribuições amostrais lado a lado.

<!--en:a261a77d-->
![Distribuições amostrais de dois estimadores de $\theta=1$ a partir de 30 sorteios de $\mathcal N(1,16)$. À esquerda: a média amostral $\bar x$, com viés 0 e erro padrão 0.73. À direita: a média contraída $0.65\,\bar x$, com viés $-0.35$ e erro padrão 0.47. O viés é o deslocamento do centro em relação a $\theta$; o erro padrão é a largura.](../img/mdl-prob-sampling-distribution.svg)

<!--en:e5f6cee1-->
Qual estimador é realmente melhor? A média contraída erra o alvo sistematicamente, mas, como se espalha muito menos, uma única realização sua frequentemente cai mais perto de $\theta$ do que $\bar x$. Para decidir a comparação, precisamos de um único critério que leve em conta ambos os erros simultaneamente. O *erro quadrático médio* (MSE) é a distância quadrática média do estimador até o parâmetro verdadeiro,

<!--en:583bd0ff-->
Convenientemente, o MSE se decompõe de forma limpa nas duas grandezas que acabamos de definir.

<!--en:d7c15436-->
**Proposição (decomposição de viés–variância).** *Se $\hat\theta_n$ tem variância finita, então*

<!--en:17beb657-->
**Demonstração.** Seja $m=\mathbb{E}[\hat\theta_n]$ o centro do estimador, e some e subtraia $m$ dentro do quadrado:

<!--en:53116c37-->
Tome agora a esperança termo a termo. O primeiro termo fornece $\textrm{Var}(\hat\theta_n)$, e o terceiro é a constante $\textrm{Bias}(\hat\theta_n)^2$. O termo cruzado se anula porque $m-\theta$ é constante e $\mathbb{E}[\hat\theta_n-m]=0$ pela definição de $m$. $\blacksquare$

<!--en:52a64ccb-->
Há uma bela maneira geométrica de visualizar essa identidade: trata-se do teorema de Pitágoras disfarçado. Se tratarmos variáveis aleatórias como vetores munidos do produto interno $\langle U,V\rangle=\mathbb{E}[UV]$, a flutuação de média zero $\hat\theta_n-m$ será ortogonal a toda constante $a$, pois $\langle\hat\theta_n-m,\,a\rangle=a\,\mathbb{E}[\hat\theta_n-m]=0$. Escrever o erro total $\hat\theta_n-\theta$ como soma dessa flutuação com o viés constante $m-\theta$ o decompõe, portanto, em dois catetos perpendiculares de comprimentos $\textrm{se}$ e $|\textrm{Bias}|$, cujos quadrados somam o quadrado da hipotenusa $\textrm{MSE}$. Desse ponto de vista, $\mathbb{E}[X]$ é a projeção ortogonal de $X$ sobre o subespaço das constantes, a mesma projeção que encontramos na :numref:`sec_mdl-geometry-linear-algebraic-ops`, com a esperança desempenhando o papel do produto escalar. A :numref:`fig_mdl-stat-mse-triangle` ilustra esse triângulo retângulo.

<!--en:9fec67e3-->
![A decomposição de viés–variância como teorema de Pitágoras para estimadores de $\theta=1$ a partir de 30 sorteios de $\mathcal N(1,16)$. Cada estimador ocupa a coordenada horizontal $|\textrm{bias}|$ e a coordenada vertical $\textrm{se}$, de modo que sua distância até a origem é $\sqrt{\textrm{MSE}}$. Contrair $\bar x$ para $0.65\,\bar x$ acrescenta um cateto horizontal de 0.35, mas reduz o cateto vertical de 0.73 para 0.47, diminuindo a hipotenusa para 0.59 e colocando-o dentro do círculo tracejado dos estimadores tão precisos quanto $\bar x$. A mediana amostral é não viesada, mas fica fora do círculo.](../img/mdl-prob-stat-mse-triangle.svg)

<!--en:4cc01fb7-->
Com a decomposição em mãos, podemos ordenar estimadores quantitativamente. Para nosso problema de 30 observações, a fórmula prevê um MSE de $0.533$ para a média amostral (inteiramente variância) e de $0.123+0.225=0.348$ para a média contraída $0.65\,\bar x$. E quanto à mediana amostral? Pela simetria da gaussiana, ela é não viesada, embora ainda não tenhamos uma fórmula para sua variância. Vamos simular 10 000 conjuntos de dados de tamanho 30 e comparar empiricamente os três estimadores.

<!--en:c57421f9-->
Para cada estimador em `estimates`, calculamos agora seu viés ao quadrado, sua variância e seu MSE total empíricos ao longo dos 10 000 conjuntos de dados simulados, comparando a soma $\textrm{Bias}^2 + \textrm{Var}$ com nossas previsões analíticas:

<!--en:e1edcad2-->
A simulação confirma as fórmulas: a média amostral tem MSE próximo de $0.53$, enquanto a média contraída fica em $0.12+0.23=0.35$. A mediana amostral fica atrás em cerca de $0.80$; embora seja não viesada, sua variância é cerca de uma vez e meia a de $\bar x$. Repare na lição principal: um estimador viesado pode claramente superar um estimador não viesado, e ser não viesado não é garantia de exatidão.

<!--en:8bbb1b7c-->
### A Média Contraída e a Contrapartida

<!--en:8071f20b-->
Essa comparação levanta imediatamente uma pergunta prática: quanto viés devemos aceitar em troca de menor variância? Para a média contraída $c\,\bar x$, podemos resolver essa contrapartida em forma fechada. Substituir seu viés e sua variância na :eqref:`eq_mdl-bias-variance` fornece

<!--en:7a17c401-->
Conforme encolhemos $c$ em direção a zero, o viés ao quadrado cresce enquanto a variância diminui. Diferenciar em relação a $c$ e impor $-2(1-c)\theta^2+2c\,\sigma^2/n=0$ produz o fator ótimo de contração e seu erro mínimo,

<!--en:5918f931-->
Observe que a contração ótima sempre supera a média amostral não contraída, e ajuda sobretudo quando o ruído $\sigma^2/n$ é grande em relação ao sinal $\theta^2$. Para os números de nosso exemplo ($\theta=1$, $\sigma=4$, $n=30$), a fórmula fornece $c^\star=1/1.533\approx0.65$, o fator que escolhemos antes, reduzindo o MSE de $0.533$ para $0.348$. A :numref:`fig_mdl-bias-variance-u-curve` traça ambos os componentes de erro e sua soma em função de $c$. Aqui a clássica curva em U é exata, pois nada mais é que a soma de uma parábola decrescente com uma crescente.

<!--en:7d91e984-->
![Viés ao quadrado e variância da média contraída $c\,\bar x$ em função de $c$, para $\theta=1$, $\sigma=4$ e $n=30$. Sua soma, o MSE, atinge o mínimo em $c^\star\approx0.65$, caindo para 0.35 em comparação com 0.53 para a média amostral não contraída em $c=1$.](../img/mdl-prob-bias-variance-u-curve.svg)

<!--en:d95323c6-->
Naturalmente, há um porém: $c^\star$ depende do parâmetro desconhecido $\theta$, de modo que não podemos calculá-lo diretamente dos dados. Pior ainda, escolher um fator fixo de contração sem conhecer $\theta$ pode sair caro. Se a média verdadeira fosse $\theta=10$, usar o mesmo $c=0.65$ incorreria em um viés de $-3.5$ e um MSE de $12.25+0.23\approx12.5$, mais de vinte vezes pior que o valor $0.533$ de $\bar x$. Contrair em direção a $0$ só ajuda quando a verdade realmente está próxima de $0$. O Exercício :exref:`ex_mdl-statistics-shrinking-mean` explora o que acontece quando substituímos uma estimativa de $\theta$ em $c^\star$, e o Exercício :exref:`ex_mdl-statistics-stein` revela uma famosa surpresa: em três ou mais dimensões, uma contração análoga guiada pelos dados supera a média amostral para *todos* os valores de $\theta$.

<!--en:f6ac78f2-->
Esse mesmo compromisso entre viés e variância governa a previsão supervisionada. Em qualquer entrada fixa $x$, a previsão $\hat f(x)$ de um modelo treinado em um conjunto de dados aleatório é um estimador da função verdadeira de regressão $f^*(x)$. Seu erro quadrático esperado em um novo rótulo é igual ao MSE desse estimador somado à variância irredutível do ruído nos rótulos (:numref:`sec_generalization_basics`). Em muitas famílias de modelos, acrescentar flexibilidade reduz o viés enquanto aumenta a variância, e a regularização age de modo muito semelhante ao fator de contração $c$ :cite:`Geman.Bienenstock.Doursat.1992`. Tenha em mente, contudo, que o erro de teste em modelos modernos sobreparametrizados nem sempre desenha uma simples curva em U: além do limiar de interpolação em que o modelo ajusta exatamente seus dados de treinamento, o erro de teste pode cair uma segunda vez (:numref:`subsec_mdl-double-descent-example`).

<!--en:5f5d149f-->
### Consistência e Eficiência

<!--en:8807af35-->
Viés e variância avaliam um estimador em um tamanho amostral fixo $n$. Outra questão distinta é o que acontece à medida que reunimos cada vez mais dados: a estimativa acaba cravando a verdade? Dizemos que um estimador $\hat\theta_n$ é *consistente* se *converge em probabilidade* para $\theta$, isto é,

<!--en:26b82330-->
o que escrevemos como $\hat\theta_n\xrightarrow{P}\theta$. Intuitivamente, para qualquer tolerância $\varepsilon>0$, a probabilidade de errar $\theta$ por mais de $\varepsilon$ encolhe até zero conforme a amostra cresce.

<!--en:53908f02-->
A decomposição de viés–variância oferece uma maneira rápida de verificar a consistência. Aplicar a desigualdade de Markov (:numref:`sec_mdl-random_variables`) à variável aleatória não negativa $(\hat\theta_n-\theta)^2$ com limiar $\varepsilon^2$ limita a probabilidade de um erro grande diretamente pelo MSE:

<!--en:13ec8c50-->
Consequentemente, se tanto o viés quanto a variância tenderem a zero quando $n\to\infty$, garante-se que o estimador seja consistente. Nenhuma das duas condições basta isoladamente. Manter apenas a primeira observação, $\hat\theta_n=x_1$, é não viesado para todo $n$, mas sua variância permanece presa em $\sigma^2$, de modo que ele nunca converge. Em sentido oposto, $\bar x+1$ tem variância $\sigma^2/n\to0$, mas converge para o valor errado. A variância por substituição $s_0^2$ ilustra o meio-termo feliz: embora seja viesada em todo $n$ finito, seu viés $-\sigma^2/n$ e sua variância (supondo quarto momento finito) desaparecem ambos conforme $n$ cresce, tornando-a consistente.

<!--en:4c98a95a-->
Aplicar essa cota à média amostral produz o resultado fundamental que faz o cálculo de médias funcionar.

<!--en:2822b65a-->
**Proposição (lei fraca dos grandes números).** *Se $x_1,\ldots,x_n$ são i.i.d. com média $\mu$ e variância finita $\sigma^2$, então a média amostral $\bar x_n=\frac1n\sum_{i=1}^n x_i$ satisfaz*

<!--en:f36d634f-->
**Demonstração.** Pela linearidade da esperança, $\mathbb{E}[\bar x_n]=\mu$, logo o viés é zero. Como as variáveis são independentes, a variância de sua soma é a soma de suas variâncias, fornecendo $\textrm{Var}(\bar x_n)=n\sigma^2/n^2=\sigma^2/n$. Substituir $\textrm{MSE}=\sigma^2/n$ na cota de Markov acima produz a desigualdade, cujo lado direito tende a zero quando $n\to\infty$. $\blacksquare$

<!--en:708e6d6f-->
De fato, a lei continua válida sob a hipótese mais fraca de média finita $\mathbb{E}|x_1|<\infty$, embora a demonstração seja mais longa :cite:`Wasserman.2013`. Esse simples teorema sustenta grande parte do aprendizado de máquina: explica por que uma estimativa de Monte Carlo de uma integral converge, por que a acurácia em um grande conjunto de teste reflete a acurácia verdadeira e por que a perda média de treinamento acompanha a perda esperada. Dito isso, a cota em si é bastante frouxa. Para nosso classificador com 91.2% de acurácia em 1000 questões, ele garante apenas que a acurácia de teste se afaste de $\theta$ por mais de 3 pontos percentuais com probabilidade de no máximo $0.0803/(1000\cdot0.03^2)\approx0.09$, enquanto a aproximação gaussiana coloca essa probabilidade perto de $0.001$. Sua verdadeira força é a generalidade: não exige nada além de variância finita. Na :numref:`sec_mdl-concentration-generalization`, deduziremos cotas muito mais apertadas sob hipóteses mais fortes sobre as caudas.

<!--en:b667d19f-->
A consistência é apenas um requisito mínimo; ela não distingue dois estimadores consistentes. Entre estimadores não viesados, aquele com menor variância é mais *eficiente*, o que significa que alcança a mesma precisão com menos amostras. Para dados gaussianos, tanto a média amostral quanto a mediana amostral são não viesadas para $\mu$, mas para $n$ grande a variância da mediana vale cerca de $\frac{\pi}{2}\,\sigma^2/n$ (Exercício :exref:`ex_mdl-statistics-median-se`). A mediana exige, portanto, cerca de $\pi/2\approx1.57$ vezes mais dados para igualar o erro padrão da média, o que lhe confere eficiência de $2/\pi\approx64\%$. Nossa simulação com $n=30$ já insinuava essa razão: $0.80$ contra $0.53$. Em contrapartida, a proporção amostral atinge a menor variância possível entre todos os estimadores não viesados de um parâmetro de Bernoulli, um limite inferior fundamental conhecido como limite de Cramér–Rao (:numref:`subsec_mdl-cramer-rao`).

<!--en:855dbc7b-->
### Estimação de Monte Carlo

<!--en:3fc181ac-->
Até aqui, nossas amostras vieram de dados externos: questões de teste, medições ruidosas ou execuções de treinamento. Contudo, a lei dos grandes números não se importa com a origem das amostras, o que transforma a média amostral em uma poderosa ferramenta computacional. A maioria das esperanças que encontramos no aprendizado profundo (uma perda esperada, uma constante normalizadora ou o gradiente de qualquer uma delas) são integrais sem forma fechada, muitas vezes em milhares de dimensões onde grades numéricas são proibitivamente caras. Mesmo quando não conseguimos construir uma grade, quase sempre conseguimos sortear amostras. A ideia remonta aos primeiros computadores eletrônicos :cite:`Metropolis.Ulam.1949`: para aproximar $\mathbb{E}[g(X)]$ de uma variável aleatória $X$ com densidade $p$, sorteie amostras independentes $x_1,\dots,x_n$ de $p$ e tire a média dos valores da função,

<!--en:791ea291-->
Você pode pensar em uma estimativa de **Monte Carlo** como uma soma de Riemann cujos pontos de avaliação são escolhidos aleatoriamente com peso igual $1/n$, concentrando automaticamente mais pontos onde a densidade $p$ é alta. Pela lei dos grandes números :eqref:`eq_mdl-lln`, essa média é não viesada e converge para $\mathbb{E}[g(X)]$ quando $n\to\infty$. Sua taxa de convergência é governada por sua variância: se $X_1,\dots,X_n$ são i.i.d. com densidade $p$ e $\sigma^2=\textrm{Var}(g(X))$ é finita, então

<!--en:9a72057b-->
Não há nada matematicamente novo aqui: trata-se apenas da variância $\sigma^2/n$ de uma média amostral proveniente da lei dos grandes números, com $g(X_i)$ no lugar de $x_i$ (:numref:`sec_mdl-joint-distributions`). O que impressiona é a consequência. A raiz do erro quadrático médio encolhe como $\sigma/\sqrt n$. À primeira vista, isso parece lento: ganhar mais um dígito decimal de exatidão exige 100 vezes mais amostras. No entanto, a dimensão de $x$ nunca aparece no expoente, e essa independência em relação à dimensão é toda a razão pela qual a amostragem funciona em altas dimensões. O único requisito essencial é variância finita; como vimos na :numref:`sec_mdl-random_variables`, caudas pesadas podem fazer uma média desandar (veja o Exercício :exref:`ex_mdl-random-variables-heavy-tail-averages`).

<!--en:bd13e2ba-->
Compare isso com uma grade determinística. Alcançar espaçamento de grade $\epsilon$ em $d$ dimensões exige $N=\epsilon^{-d}$ pontos de avaliação. A regra da extremidade esquerda da :numref:`sec_mdl-integral_calculus` tem erro proporcional a $\epsilon=N^{-1/d}$, e uma regra de segunda ordem como a *regra do ponto médio* (avaliando cada célula em seu centro) melhora essa taxa para $\epsilon^2=N^{-2/d}$. O método de Monte Carlo, por sua vez, mantém sua taxa $N^{-1/2}$ em qualquer dimensão. Em uma dimensão, a grade do ponto médio vence com facilidade; em $d=4$, os expoentes empatam; em $d=10$, a grade desacelera para $N^{-1/5}$ enquanto Monte Carlo continua convergindo a $N^{-1/2}$. Embora o numerador $\sigma$ ainda possa crescer com $d$, o expoente nunca se degrada (Exercício :exref:`ex_mdl-integral-calculus-grids-monte-carlo`).

<!--en:fc6c3a9c-->
Vamos ver essa taxa $1/\sqrt n$ em ação em uma integral concreta: $\int_0^1e^{-x^2}dx=\mathbb{E}[e^{-U^2}]$ para $U$ uniforme em $[0,1]$. Seu valor exato é $\tfrac{\sqrt\pi}2\operatorname{erf}(1)=0.746824$. Abaixo, acompanhamos a média acumulada ao longo de potências de dez, comparando o erro efetivo com a escala prevista $\sigma/\sqrt n$, em que $\sigma=\mathrm{sd}(e^{-U^2})\approx0.2$ é estimado pelas próprias amostras.

<!--en:1e476f83-->
Os erros observados acompanham de perto a escala prevista $\sigma/\sqrt n$, embora cada linha ainda seja apenas uma realização aleatória: um erro individual raramente excede $\sigma/\sqrt n$ por mais de um fator de dois ou três, e ocasionalmente cai bem abaixo dele. Para ver como o erro se comporta continuamente ao longo dos tamanhos amostrais, vamos traçar uma média acumulada em 200 valores de $n$ espaçados logaritmicamente ao lado da raiz do erro quadrático médio sobre 200 execuções independentes, que é exatamente a grandeza prevista pela :eqref:`eq_mdl-mc-variance`.

<!--en:1bb9ef08-->
Observe a diferença entre as duas curvas. Uma única média acumulada oscila acima e abaixo da reta teórica porque seus valores em tamanhos próximos de $n$ compartilham quase todas as mesmas amostras, e mergulha acentuadamente sempre que o erro cruza o zero. Em contrapartida, a raiz do erro quadrático médio calculada sobre 200 execuções independentes permanece dentro de cerca de 20% de $\sigma/\sqrt n$ em todo $n$, caindo de maneira firme com inclinação $-\tfrac12$ ao longo de todas as quatro ordens de grandeza.

<!--en:3eb1c7e2-->
## Testes de Hipóteses

<!--en:ae38a93e-->
Uma barra de erro informa quão incerta é uma única estimativa, mas a maioria das decisões no aprendizado de máquina compara duas estimativas: uma nova arquitetura, otimizador ou técnica de regularização realmente superou o baseline? Nesta subseção, primeiro construímos do zero um teste de comparação por simulação, depois deduzimos sua contrapartida em forma fechada e, por fim, perguntamos de quantos dados um experimento precisa para detectar com segurança um ganho real.

<!--en:5b2aff34-->
### Comparação de Dois Modelos

<!--en:65471322-->
Treinar uma rede neural é inerentemente aleatório: inicialização de pesos, embaralhamento dos dados e máscaras de dropout variam todos com a semente aleatória, de modo que executar exatamente o mesmo script de treinamento duas vezes produz acurácias de teste ligeiramente diferentes. Suponha que treinemos o modelo A e o modelo B em 20 sementes cada e registremos suas acurácias de teste. Imagine que o ruído entre sementes desloque uma única execução em cerca de um ponto percentual, enquanto o modelo B seja verdadeiramente superior em 0.8 ponto percentual. Dados apenas esses 40 números, conseguimos identificar que B é melhor? O resumo natural é a diferença entre as duas acurácias médias, que servirá como nossa *estatística de teste*.

<!--en:920bacf2-->
Todo teste de hipóteses começa formulando a afirmação cética que procura derrubar. Aqui, a *hipótese nula* $H_0$ afirma que ambas as listas de acurácias vêm da mesma distribuição, de modo que os dois modelos têm desempenho igual em média. A *hipótese alternativa* $H_A$ afirma que suas distribuições diferem. Perguntamos então: se $H_0$ fosse verdadeira, quão surpreendente seria observar uma diferença pelo menos tão grande quanto a nossa? Se a diferença fosse muito improvável apenas pelo acaso, *rejeitamos* $H_0$; caso contrário, *deixamos de rejeitá-la*. Essa formulação assimétrica é deliberada: deixar de rejeitar $H_0$ não prova que os modelos sejam iguais, assim como um veredito de “não culpado” em um tribunal não prova inocência.

<!--en:1f4c3ada-->
### O Teste de Permutação

<!--en:21d68828-->
Para julgar se uma diferença observada é surpreendente sob $H_0$, precisamos conhecer sua distribuição quando $H_0$ vale, chamada de *distribuição nula*. Notavelmente, podemos construir essa distribuição diretamente dos dados sem supor gaussianidade nem qualquer outra forma paramétrica, usando um *teste de permutação* :cite:`Fisher.1935`. A lógica é simples: se ambas as listas realmente vieram da mesma distribuição, os rótulos “A” e “B” não carregam informação alguma. Qualquer reatribuição dos 40 números em dois grupos de 20 teria sido tão provável quanto a divisão observada. Embaralhando os rótulos, recalculando a diferença entre médias e repetindo isso $R$ vezes, mapeamos a faixa de diferenças que o puro acaso produz. A função auxiliar abaixo vetoriza todos os $R$ embaralhamentos de uma só vez e conta com que frequência uma diferença embaralhada tem módulo pelo menos tão grande quanto a observada.

<!--en:8dc0739c-->
Incluir a rotulagem observada como um dos $R+1$ embaralhamentos fornece o *valor-$p$*,

<!--en:36c7221a-->
que estima a probabilidade, sob $H_0$, de observar uma diferença pelo menos tão extrema quanto aquela que realmente vimos. Um valor-$p$ minúsculo significa que uma diferença tão grande raramente ocorreria se os rótulos não tivessem significado. Observe que esse valor-$p$ é *bilateral*: diferenças grandes em qualquer direção contam contra $H_0$. (Se perguntássemos apenas se B supera A, um teste unilateral contaria somente diferenças embaralhadas pelo menos tão grandes quanto a diferença positiva observada.)

<!--en:882d0c79-->
Antes de olhar para os dados, comprometemo-nos com um *nível de significância* $\alpha$, convencionalmente $\alpha=0.05$, e concordamos em rejeitar $H_0$ sempre que $p\le\alpha$. Vamos executar um experimento simulado com os números acima para ver o teste em ação.

<!--en:ee82cc90-->
Como cada experimento sorteia novas sementes, a diferença observada flutua em torno do valor verdadeiro $0.008$ de uma execução para outra. Na maioria das execuções, $p$ fica abaixo de $0.05$ e o teste rejeita $H_0$, mas em uma minoria perceptível delas ele deixa de rejeitar, como pode acontecer aqui. Com um ponto percentual inteiro de ruído entre sementes, 20 sementes por modelo nem sempre bastam para flagrar um ganho de 0.8 ponto. Logo adiante mediremos com precisão a frequência com que isso ocorre e veremos que o fenômeno reflete o tamanho amostral do experimento, e não um defeito do teste.

<!--en:e0791c8d-->
Traçar um histograma das diferenças embaralhadas ao lado da diferença observada (e de sua imagem espelhada negativa) permite visualizar a distribuição nula.

<!--en:4cc8a21b-->
Embora o teste de permutação não tenha suposto nada sobre o formato dos dados, as diferenças embaralhadas acomodam-se em uma curva em sino bem comportada centrada em zero, com a diferença observada caindo tipicamente em uma das caudas. Melhor ainda, exatamente essa mesma receita funciona para *qualquer* estatística-resumo entre dois grupos: diferença de medianas, taxas de erro ou perdas de validação. (Ao comparar médias em forma fechada, sua contrapartida clássica é o teste $t$ de Welch.) Todo teste de hipóteses segue a mesma disciplina: enuncie $H_0$ e $H_A$, fixe $\alpha$ e escolha um tamanho amostral suficiente para detectar um efeito relevante, e só então colete os dados, calcule o valor-$p$ e rejeite $H_0$ se $p\le\alpha$.

<!--en:2ade0f15-->
### O Teste $z$

<!--en:951e309a-->
Enquanto o embaralhamento constrói empiricamente a distribuição nula, supor dados gaussianos com variância conhecida fornece fórmulas em forma fechada tanto para o valor-$p$ quanto para a taxa de detecção. Suponha que $x_1,\ldots,x_n$ sejam i.i.d. segundo $\mathcal N(\mu,\sigma^2)$ com $\sigma$ conhecido, e que desejemos testar $H_0\!:\mu=0$. Padronizamos a média amostral por seu erro padrão para formar a estatística de teste

<!--en:cca82d0e-->
Sob $H_0$, vale $\bar x\sim\mathcal N(0,\sigma^2/n)$, de modo que $T$ segue uma distribuição normal padrão. Escreva $\Phi$ para a CDF normal padrão e $z_q$ para seu quantil de ordem $q$, definido por $\Phi(z_q)=q$ (por exemplo, $z_{0.975}\approx1.96$). O valor-$p$ bilateral é $2(1-\Phi(|T|))$, de modo que a condição $p\le\alpha$ equivale a $|T|\ge z_{1-\alpha/2}$. Em $\alpha=0.05$, rejeitamos $H_0$ sempre que a média amostral cai a mais de $1.96$ erro padrão de $0$. A :numref:`fig_mdl-statistical_significance` destaca essas duas caudas de rejeição.

<!--en:922bf473-->
![Região de rejeição do teste $z$ bilateral em $\alpha=0.05$. Sob $H_0$, a estatística padronizada segue uma distribuição normal padrão: a região central concentra probabilidade $1-\alpha=0.95$, enquanto as duas caudas além de $\pm1.96$ somam $\alpha$. Observar uma estatística em qualquer uma das caudas seria raro sob $H_0$, razão pela qual rejeitamos $H_0$.](../img/mdl-prob-significance.svg)

<!--en:4d7732eb-->
Nossa comparação entre dois modelos tem uma versão direta de duas amostras para esse teste. Com $k$ sementes independentes por modelo e desvio padrão $\sigma$ por semente, a diferença média $\bar x_B-\bar x_A$ tem variância $2\sigma^2/k$, logo $T=(\bar x_B-\bar x_A)/(\sigma\sqrt{2/k})$ é normal padrão sob $H_0$. Substituir $\sigma=0.01$ e $k=20$ resulta em um erro padrão de $0.0032$ para a diferença. Uma melhoria verdadeira de $0.008$ situa-se, portanto, $2.5$ erros padrão acima de zero, além do limiar $1.96$, embora sem grande folga.

<!--en:827424d9-->
### Dois Tipos de Erro e Poder

<!--en:becf5cb2-->
Qualquer teste de hipóteses pode falhar de duas maneiras, e um bom planejamento experimental mantém ambas sob controle. Um *erro do tipo I* (ou falso positivo) ocorre quando rejeitamos uma $H_0$ verdadeira, proclamando uma melhoria que não existe. Um *erro do tipo II* (ou falso negativo) ocorre quando deixamos de rejeitar uma $H_0$ falsa, perdendo uma melhoria genuína. Suas probabilidades são

<!--en:27e11e54-->
em que $\beta$ é avaliada em uma alternativa específica, como uma diferença verdadeira de 0.8 ponto percentual. O complementar $1-\beta$ é chamado de *poder* do teste: a probabilidade de o experimento efetivamente detectar aquele efeito real. A :numref:`fig_mdl-type-i-ii-matrix` resume os quatro resultados possíveis.

<!--en:abc13f8b-->
![A matriz de decisão $2\times 2$ de um teste de hipóteses, mostrando decisões corretas na diagonal, erro do tipo I (taxa $\alpha$) e erro do tipo II (taxa $\beta$) fora da diagonal, e poder estatístico ($1-\beta$) na célula de rejeição correta.](../img/mdl-prob-type-i-ii-matrix.svg)

<!--en:ad311da2-->
Por que a regra simples “rejeite quando $p\le\alpha$” garante uma taxa de erro do tipo I exatamente igual a $\alpha$? Porque, sob $H_0$, o valor-$p$ tem distribuição uniforme em $[0,1]$. Vale demonstrar esse fato: além de explicar o significado do nível de significância, ele também é a chave para entender testes múltiplos mais adiante.

<!--en:1c5acfb3-->
**Proposição (valores-$p$ são uniformes sob a hipótese nula).** *Suponha que a estatística de teste $T$ tenha uma CDF contínua $F$ sob $H_0$, e seja $p=1-F(T)$ (unilateral) ou $p=2\min\{F(T),1-F(T)\}$ (bilateral). Então $P_{H_0}(p\le\alpha)=\alpha$ para todo $\alpha\in[0,1]$.*

<!--en:1e71fea8-->
**Demonstração.** Mostramos primeiro que $U=F(T)$ é uniforme em $[0,1]$. Para qualquer $u\in(0,1)$, seja $t_u$ o maior valor de $t$ tal que $F(t)=u$; tal valor existe porque $F$ é contínua e vai de $0$ até $1$. Como $F$ é não decrescente, $F(T)\le u$ vale se e somente se $T\le t_u$, o que fornece $P(U\le u)=F(t_u)=u$. Para o valor-$p$ unilateral, segue imediatamente que $P(1-U\le\alpha)=P(U\ge1-\alpha)=\alpha$. Para o valor-$p$ bilateral, o evento $2\min\{U,1-U\}\le\alpha$ significa $U\le\alpha/2$ ou $U\ge1-\alpha/2$; esses dois eventos disjuntos têm probabilidade $\alpha/2$ cada, logo sua união tem probabilidade $\alpha$. $\blacksquare$

<!--en:adbccce2-->
Para o valor-$p$ de permutação, um argumento de contagem ainda mais simples fornece a mesma garantia. Sob $H_0$, a rotulagem observada e os $R$ embaralhamentos aleatórios são completamente permutáveis, de modo que a diferença observada tem igual probabilidade de ocupar qualquer um dos $R+1$ postos. Consequentemente, $p\le\alpha$ ocorre apenas quando a diferença observada figura entre as $\lfloor\alpha(R+1)\rfloor$ maiores em módulo, produzindo $P_{H_0}(p\le\alpha)\le\alpha$ (empates só podem aumentar $p$). É por isso que o $+1$ no numerador e no denominador importa: ele assegura que um teste de nível $\alpha$ rejeite uma nula verdadeira em no máximo uma fração $\alpha$ das vezes.

<!--en:7ac76fb0-->
O que acontece com a distribuição dos valores-$p$ quando $H_0$ é falsa? Para ver o contraste, vamos simular 2000 testes $z$ de duas amostras com 20 sementes por modelo, primeiro sem diferença verdadeira e depois com nossa diferença verdadeira de $0.008$, e agrupar em histograma os valores-$p$ resultantes em dez faixas iguais.

<!--en:aa79aa03-->
Quando $H_0$ vale (diferença $0.000$), o histograma é plano: cerca de um décimo dos valores-$p$ cai em cada faixa, e cerca de 5% ficam em $0.05$ ou abaixo. Quando há uma diferença real de $0.008$, os valores-$p$ acumulam-se fortemente perto de zero: cerca de 80% ficam abaixo de $0.1$, e de 70% a 74% ficam em $0.05$ ou abaixo. Essa fração de rejeição é o poder do teste, que nossa fórmula em forma fechada abaixo prevê ser $0.72$.

<!--en:38e047ed-->
Antes de deduzir essa fórmula, convém prevenir contra duas leituras equivocadas clássicas do valor-$p$ :cite:`Wasserstein.Lazar.2016`. Primeiro, um valor-$p$ é a probabilidade de observar dados pelo menos tão extremos *supondo que $H_0$ seja verdadeira*; ele *não* é a probabilidade de $H_0$ ser verdadeira (o que exigiria uma distribuição a priori e a regra de Bayes). Segundo, um valor-$p$ grande não prova que $H_0$ valha; informa apenas que o experimento não detectou um efeito, talvez por não ter poder suficiente para tanto.

<!--en:5380804c-->
Vamos calcular explicitamente esse poder para o teste $z$ de uma amostra. Quando a média verdadeira é $\mu\ne0$, a estatística $T$ é normal com média $\sqrt n\,\mu/\sigma$ e variância 1. Definindo o *efeito padronizado* $\delta=|\mu|/\sigma$ (o tamanho do efeito medido em unidades do ruído), o teste rejeita sempre que $|T|\ge z_{1-\alpha/2}$, o que ocorre com probabilidade

<!--en:35d69eea-->
após descartar a cauda oposta desprezível $\Phi(-\delta\sqrt n-z_{1-\alpha/2})$. Assim, o poder cresce com o tamanho do efeito $\delta$ e com $\sqrt n$. Para um efeito grande $\delta=1$, até mesmo $n=8$ observações fornecem poder $\Phi(2.83-1.96)\approx0.81$.

<!--en:9cdad69b-->
Em nossa comparação entre dois modelos, a estatística tem média $\delta\sqrt{k/2}$ com $\delta=0.008/0.010=0.8$, de modo que o poder do teste $z$ com $k$ sementes por modelo é $\Phi(0.8\sqrt{k/2}-1.96)$: cerca de $0.72$ com 20 sementes, e apenas $0.24$ com 5 sementes. Como essa fórmula supõe $\sigma$ conhecido de antemão, vamos verificar como o teste de permutação, que nada estima previamente, se comporta ao longo de 400 novos experimentos simulados para cada orçamento de sementes.

<!--en:93e44433-->
Ao longo de 400 execuções, o teste de permutação rejeita em cerca de 70% dos experimentos com 20 sementes e em apenas cerca de 20% com 5 sementes (cada taxa oscila cerca de dois pontos percentuais de uma execução para outra). Ambos os números ficam ligeiramente abaixo da fórmula do teste $z$ porque o teste de permutação efetivamente estima o ruído a partir dos próprios dados, o que custa uma pequena fração de poder. Mesmo com 20 sementes, portanto, nosso experimento perde um ganho genuíno de 0.8 ponto cerca de três vezes em dez; com apenas 5 sementes, perde quatro vezes em cinco. Deixar de rejeitar com poder de $0.2$ não diz quase nada. Na prática, costuma-se planejar experimentos visando poder de pelo menos $0.8$.

<!--en:f53d258d-->
### Tamanho Amostral

<!--en:68ce6eb1-->
Em vez de descobrir tarde demais que um experimento tinha baixo poder, podemos planejar o tamanho amostral de antemão. Igualar a fórmula do poder a $1-\beta$ fornece $\delta\sqrt n-z_{1-\alpha/2}=z_{1-\beta}$, e isolar $n$ produz o tamanho amostral necessário para detectar um efeito padronizado $\delta$ ao nível de significância $\alpha$ com poder $1-\beta$:

<!--en:1df798ad-->
Observe o crescimento acentuado em $1/\delta^2$: cortar pela metade o efeito-alvo exige quatro vezes mais dados. Para a referência padrão de $\alpha=0.05$ e poder $0.8$, temos $z_{0.975}\approx1.960$ e $z_{0.8}\approx0.842$, o que se simplifica na regra prática $n\approx7.85/\delta^2$. A :numref:`fig_mdl-power` traça as curvas de poder resultantes para vários tamanhos de efeito.

<!--en:3554721a-->
![Poder do teste $z$ bilateral em $\alpha=0.05$ em função do tamanho amostral $n$, com uma curva por efeito padronizado $\delta$. Cada curva parte perto de $\alpha$ (linha pontilhada), onde o teste rejeita apenas por acaso, e sobe até $1$. A linha tracejada marca a meta de poder $0.8$, atingida em $n\propto 1/\delta^2$: cerca de 8 observações para $\delta=1$, subindo para cerca de 78 500 para $\delta=0.01$.](../img/mdl-prob-power.svg)

<!--en:cf257f58-->
Ao comparar dois grupos independentes de $k$ observações cada um com desvio padrão comum $\sigma$, a variância da diferença dobra para $\textrm{Var}(\bar x_B-\bar x_A)=2\sigma^2/k$. Por conseguinte, o tamanho amostral necessário por grupo também dobra:

<!--en:07f3e8f8-->
Para nossa comparação de modelos com $\delta=0.8$, alcançar 80% de poder exige $k=2\cdot7.85/0.64\approx25$ sementes por modelo, o que explica por que 20 sementes ficaram um pouco aquém da meta.

<!--en:1f74badb-->
### Comparações Pareadas

<!--en:e6d5e44d-->
Voltemos agora ao nosso problema inicial: dois classificadores que marcaram 912 e 921 em 1000. Observamos antes que tratar suas pontuações como independentes deixava a diferença submersa no ruído. Crucialmente, porém, ambos os modelos responderam às *mesmas* 1000 questões. Algumas questões são fáceis para ambos os modelos e outras são difíceis para ambos, e uma análise não pareada despeja toda essa dificuldade compartilhada dentro do ruído.

<!--en:863ae1d5-->
Uma comparação *pareada* remove essa variação compartilhada trabalhando diretamente com as diferenças por questão $d_i\in\{-1,0,1\}$, definidas como o acerto do modelo B menos o do modelo A na questão $i$. Sempre que ambos os modelos concordam, vale $d_i=0$. Suponha que eles discordem em 41 questões: apenas o modelo B acerta em 25, e apenas o modelo A acerta em 16, resultando na vantagem líquida de $+9$ (0.9 ponto percentual). Sob a hipótese nula de que os dois modelos são intercambiáveis, cada discordância funciona como o lançamento de uma moeda justa, igualmente propensa a favorecer A ou B. A simulação nula apropriada inverte, portanto, aleatoriamente o sinal de cada $d_i$ não nulo, procedimento conhecido como *teste de permutação por inversão de sinais*. Vamos executá-lo nessas 41 discordâncias.

<!--en:744450f8-->
O teste de inversão de sinais retorna $p\approx0.21$ (substituir inversões aleatórias de sinal pela probabilidade binomial exata fornece o teste de McNemar). Compare isso com uma análise não pareada exatamente das mesmas contagens, que resulta em uma diferença de apenas $0.7$ erro padrão e $p\approx0.47$. O pareamento corta pela metade o erro padrão da diferença, de $0.012$ para $\sqrt{41}/1000\approx0.006$, pois as 959 questões nas quais os modelos concordam deixam de injetar ruído. Ainda assim, uma divisão de 25 contra 16 em 41 discordâncias continua pequena demais para convencer: uma margem de nove questões em um teste de 1000 questões não estabelece que o modelo B seja melhor.

<!--en:022490bf-->
O pareamento faz maior diferença quando se planeja uma avaliação do zero. Suponha que dois modelos tenham acurácias verdadeiras de 90% e 91% e discordem em 4% das questões (apenas B acerta em 2.5%, apenas A em 1.5%). Então $d_i$ tem média $0.01$ e variância $\mathbb{E}[d_i^2]-0.01^2=0.04-0.0001=0.0399$, produzindo um efeito padronizado de $\delta=0.01/\sqrt{0.0399}\approx0.050$. Pela :eqref:`eq_mdl-power-sample-size`, um teste pareado atinge 80% de poder com cerca de $7.85\cdot0.0399/0.01^2\approx3{,}100$ questões. Em contrapartida, avaliar os dois modelos em conjuntos de teste separados e independentes deixa uma variância não pareada de $0.9\cdot0.1+0.91\cdot0.09=0.1719$ por par de questões, exigindo cerca de $7.85\cdot0.1719/0.01^2\approx13{,}500$ questões *por modelo*.

<!--en:95a533fa-->
Nesse exemplo, o pareamento reduz cada conjunto de teste por mais de um fator de quatro e diminui o esforço total de rotulagem por quase um fator de nove, e a economia cresce ainda mais quando os dois modelos concordam com maior frequência. A regra prática é clara: avalie sempre modelos concorrentes no mesmo conjunto de teste e analise as diferenças por questão. O mesmo princípio aplica-se a sementes aleatórias: quando dois modelos compartilham as mesmas sementes de treinamento, inverta os sinais das diferenças por semente (Exercício :exref:`ex_mdl-statistics-paired-comparisons`).

<!--en:450378e3-->
### Testes Múltiplos

<!--en:e3c7ede7-->
Todas as garantias de significância vistas até aqui, $P(\textrm{reject}\mid H_0)=\alpha$, supõem a execução de um *único* teste escolhido de antemão. No aprendizado de máquina, porém, buscas de hiperparâmetros rotineiramente executam dezenas de comparações ao mesmo tempo. Suponha que você compare 20 novas configurações contra um baseline quando nenhuma delas é de fato superior, testando cada uma em $\alpha=0.05$. Se os testes forem independentes, a probabilidade de pelo menos uma configuração parecer falsamente significativa será $1-0.95^{20}\approx0.64$. Selecionar apenas as vencedoras, ou ajustar repetidamente uma análise até obter $p\le\alpha$ (*$p$-hacking*), converte de forma previsível puro ruído em ganhos aparentemente publicáveis.

<!--en:4a4db39f-->
A salvaguarda mais simples é a *correção de Bonferroni* :cite:`Bonferroni.1936`: ao executar $m$ testes, reduza cada limiar individual para $\alpha/m$. Escrevendo $A_j$ para o evento em que o teste $j$ rejeita falsamente uma nula verdadeira, a cota da união fornece

<!--en:01e5ef4b-->
Observe quão notavelmente geral é essa cota: ele limita em $\alpha$ a probabilidade de cometer *qualquer* falsa descoberta sem nada supor sobre a correlação entre os $m$ testes. Para 20 testes independentes executados a $0.05/20$, a chance de ao menos um falso positivo cai de $0.64$ para $1-(1-0.0025)^{20}\approx0.049$.

<!--en:397c9b86-->
Infelizmente, quando $m$ chega às centenas ou milhares, dividir por $m$ torna o limiar de Bonferroni tão severo que descobertas genuínas acabam soterradas. Em triagens em larga escala, controla-se em vez disso a *taxa de falsas descobertas*, a fração esperada de falsos positivos entre as hipóteses rejeitadas. O procedimento de Benjamini–Hochberg :cite:`Benjamini.Hochberg.1995` mantém essa taxa em $\alpha$ ou abaixo sempre que os valores-$p$ são independentes ou positivamente dependentes; o Exercício :exref:`ex_mdl-statistics-multiple-comparisons` apresenta a regra e a testa em simulação.

<!--en:b5917577-->
## Intervalos de Confiança

<!--en:8d83ce42-->
Um valor-$p$ responde a uma pergunta binária sobre um único valor candidato do parâmetro. Na prática, quase sempre queremos mais: toda a faixa de valores do parâmetro compatíveis com os dados, informada diretamente como barra de erro em torno de nossa estimativa.

<!--en:6bbade3f-->
### Definição e Interpretação

<!--en:6fdf365e-->
Um *intervalo de confiança* é produzido por uma regra com garantia de capturar o parâmetro fixo e desconhecido em uma fração especificada de experimentos repetidos :cite:`Neyman.1937`. Formalmente, um intervalo de confiança de nível $1-\alpha$ é um intervalo aleatório $C_n$, calculado a partir dos dados, que satisfaz

<!--en:4365ef00-->
Escrevemos deliberadamente $C_n\ni\theta$ em vez de $\theta\in C_n$ para enfatizar onde reside a aleatoriedade: $\theta$ é um número fixo, enquanto o intervalo $C_n$ desloca-se de um conjunto de dados para o seguinte. A probabilidade $1-\alpha$ é uma propriedade do *procedimento*. Ao longo de muitos experimentos independentes, pelo menos 95% dos intervalos de confiança de 95% resultantes cobrirão $\theta$. Qualquer intervalo individual calculado ou contém $\theta$ ou o perde, e o intervalo em si não traz pista alguma sobre qual dos dois casos ocorreu. A :numref:`fig_mdl-prob-coverage` ilustra isso com 100 intervalos construídos a partir de 100 amostras independentes. Muitos intervalos usados na prática satisfazem essa garantia apenas no limite de grandes amostras: um intervalo *assintótico* de nível $1-\alpha$ satisfaz $\liminf_{n\to\infty}P_\theta(C_n\ni\theta)\ge1-\alpha$ para todo $\theta$.

<!--en:80e741db-->
![Cem intervalos de confiança de 95%, cada um construído a partir de sua própria amostra independente, traçados contra a média verdadeira fixa (linha tracejada). A maioria dos intervalos cobre o valor verdadeiro, enquanto os intervalos em laranja erram. A garantia de 95% descreve a taxa de acerto de longo prazo do procedimento; um intervalo individual não dá sinal algum de ter acertado ou não.](../img/mdl-prob-coverage.svg)

<!--en:b06b64ac-->
### O Intervalo Gaussiano

<!--en:a089bb5c-->
Comecemos pelo caso mais limpo, em que cada passo é exato. Suponha que $x_1,\ldots,x_n$ sejam i.i.d. segundo $\mathcal N(\mu,\sigma^2)$ com $\sigma$ conhecido. Como $\bar x\sim\mathcal N(\mu,\sigma^2/n)$, escolher a semilargura $h=z_{1-\alpha/2}\,\sigma/\sqrt n$ garante que $\bar x$ caia a uma distância de no máximo $h$ de $\mu$ com probabilidade $1-\alpha$. Inverta agora essa desigualdade para lê-la como uma afirmação sobre $\mu$:

<!--en:b3e94417-->
Logo $P_\mu(\mu\in[\bar x-h,\bar x+h])=1-\alpha$ para todo $\mu$. Essa simples inversão algébrica é toda a ideia por trás de um intervalo de confiança. Em $\alpha=0.05$, o intervalo é $\bar x\pm1.96\,\sigma/\sqrt n$.

<!--en:fe74aa78-->
Em problemas reais, $\sigma$ raramente é conhecido, de modo que o substituímos pelo desvio padrão amostral $s$ da :eqref:`eq_mdl-unbiased-var`. Uma vez estimado $s$ a partir dos dados, a estatística studentizada $T=(\bar x-\mu)/(s/\sqrt n)$ deixa de ser normal. Para dados gaussianos, ela segue a distribuição $t$ de Student com $n-1$ graus de liberdade :cite:`Student.1908`, que possui caudas mais pesadas que a normal para compensar a aleatoriedade adicional em $s$. (Aceitamos essa distribuição aqui sem demonstração; o Exercício :exref:`ex_mdl-distributions-student-t` deduz essa distribuição como uma gaussiana com precisão aleatória.) Substituir $z_{1-\alpha/2}$ pelo quantil-$t$ $t_{n-1,1-\alpha/2}$ produz

<!--en:3c86f07e-->
que atinge cobertura $1-\alpha$ para dados gaussianos em todo $n\ge2$. Em tamanhos amostrais pequenos, essa distinção faz enorme diferença: $t_{n-1,0.975}$ vale $12.71$ para $n=2$, $2.776$ para $n=5$ e $1.984$ para $n=100$, convergindo para $1.96$ conforme $n$ cresce. O intervalo padrão amplamente usado em trabalhos aplicados simplesmente substitui o limite de grandes amostras,

<!--en:d304f64c-->
um intervalo assintótico de 95% ligeiramente estreito demais em todo $n$ finito. Para dados gaussianos, sua cobertura real é $P(|t_{n-1}|\le1.96)$, próxima do nível nominal em $n=100$ ($0.947$), mas que cai para $0.878$ em $n=5$.

<!--en:d35d7447-->
E se os dados não forem gaussianos? Pelo teorema central do limite (:numref:`subsec_mdl-gaussian-clt`), $\sqrt n(\bar x-\mu)/\sigma$ converge para uma normal padrão sempre que a variância é finita, e $s$ converge para $\sigma$ pela lei dos grandes números. Consequentemente, a :eqref:`eq_mdl-gauss_confidence` continua sendo um intervalo assintótico de 95% para a média de *qualquer* distribuição com variância finita. Quão grande precisa ser $n$ depende da forma dos dados: distribuições assimétricas exigem mais amostras (Exercício :exref:`ex_mdl-statistics-coverage-small-n`), e acurácias próximas de 100% exigem muito mais, já que muitos conjuntos de teste produzem pontuação perfeita com variância amostral nula (Exercício :exref:`ex_mdl-statistics-delta-boundary`). Em todos os casos, a semilargura escala como $1/\sqrt n$, de modo que cortar uma barra de erro pela metade requer quatro vezes mais dados.

<!--en:70b1e2c5-->
Como uma acurácia de teste é a média de indicadores 0/1 com $s^2\approx\hat\theta(1-\hat\theta)$, a mesma fórmula fornece $\hat\theta\pm1.96\sqrt{\hat\theta(1-\hat\theta)/n}$, conhecido como *intervalo de Wald*. Vamos avaliá-lo para nosso classificador de 1000 questões e para nosso exemplo recorrente da moeda (9 caras em 13 lançamentos).

<!--en:54ee8e6e-->
Para o classificador, obtemos $91.2\%\pm1.8$ ponto percentual. Para a moeda, o intervalo $(0.44,0.94)$ inclui confortavelmente $\tfrac12$, confirmando que 13 lançamentos são poucos demais para concluir que a moeda é viesada. Determinar seu viés dentro de $\pm0.05$ exigiria cerca de $1.96^2\cdot0.69\cdot0.31/0.05^2\approx330$ lançamentos.

<!--en:9626b63a-->
É esclarecedor contrastar isso com um *intervalo de credibilidade* bayesiano para a mesma moeda. Uma análise bayesiana trata o próprio $\theta$ como aleatório, coloca uma distribuição a priori sobre ele e informa um intervalo que concentra probabilidade a posteriori $1-\alpha$ dados os lançamentos observados. Com distribuição a priori uniforme, a distribuição a posteriori é $\mathrm{Beta}(10,5)$ (:numref:`sec_mdl-exponential-family`), cujo intervalo central de credibilidade de 95% (entre os quantis a posteriori de 2.5% e 97.5%) é $(0.42,0.87)$. Embora os números pareçam semelhantes aqui, os dois intervalos fazem afirmações fundamentalmente diferentes. O intervalo de credibilidade afirma que, sob a distribuição a priori escolhida, $\theta$ pertence a $(0.42,0.87)$ com probabilidade $0.95$. O intervalo de confiança afirma que seu procedimento de construção captura o $\theta$ verdadeiro fixo em pelo menos 95% dos experimentos repetidos, independentemente do valor de $\theta$. Lembre-se também de que o intervalo de Wald cumpre sua garantia apenas assintoticamente: com 13 lançamentos, sua cobertura efetiva fica em torno de 91% para $\theta=\frac12$ e cai abaixo de 50% para $\theta=0.05$.

<!--en:7439411d-->
Como cobertura é uma frequência ao longo de experimentos repetidos, podemos testá-la diretamente por simulação. Vamos sortear 1000 conjuntos de dados independentes de $n=100$ observações normais padrão, calcular o intervalo assintótico :eqref:`eq_mdl-gauss_confidence` em cada um e contar quantos cobrem a média verdadeira $0$.

<!--en:67357641-->
O primeiro intervalo cobre $0$ em cerca de 95% das execuções, e a contagem total de acertos centra-se em torno de 947 (tipicamente dentro de $\pm14$) em vez de 950. Essa diferença de três acertos não é ruído aleatório. Em $n=100$, o quantil exato da distribuição $t$ é $t_{99,0.975}=1.984$ em vez de $1.96$, de modo que a cobertura verdadeira do intervalo com 1.96 é $P(|t_{99}|\le1.96)=0.947$. A dispersão de $\pm14$ em torno de 947 corresponde simplesmente a dois desvios padrão binomiais, $2\sqrt{1000\cdot0.947\cdot0.053}\approx14$. Essa mesma receita fornece a barra de erro de uma acurácia média ao longo de $k$ sementes de treinamento: divida o desvio padrão entre sementes por $\sqrt k$ e multiplique pelo quantil apropriado.

<!--en:fb282910-->
### Testes e Intervalos

<!--en:8b92aac1-->
Você deve ter reparado que o número $1.96$ acabou de aparecer duas vezes: primeiro como limiar de rejeição do teste $z$ e novamente como multiplicador no intervalo de confiança gaussiano. Isso não é coincidência; testes e intervalos de confiança são duas faces exatamente da mesma moeda.

<!--en:398dd4a9-->
Considere dados gaussianos com $\sigma$ conhecido. Um teste $z$ bilateral de $H_0\!:\mu=\mu_0$ deixa de rejeitar $H_0$ precisamente quando $|T|\le z_{1-\alpha/2}$, em que $T=\sqrt n(\bar x-\mu_0)/\sigma$. Rearranjar essa desigualdade fornece $|\bar x-\mu_0|\le h$ com $h=z_{1-\alpha/2}\,\sigma/\sqrt n$, o que simplesmente afirma que $\mu_0\in[\bar x-h,\,\bar x+h]$. Em resumo, *um intervalo de confiança de 95% é o conjunto de valores nulos que um teste de hipóteses de 5% mantém*. Sua garantia de cobertura decorre imediatamente da taxa de erro do tipo I do teste: para todo $\mu$, vale $P_\mu(\mu\in[\bar x-h,\bar x+h])=1-P_\mu(\textrm{the test of }H_0\!:\mu\textrm{ rejects})=1-\alpha$.

<!--en:5b739877-->
O que torna essa dualidade tão útil é que ela vale para *qualquer* família de testes de hipóteses. Se para cada candidato $\theta_0$ dispomos de um teste de nível $\alpha$ para $H_0\!:\theta=\theta_0$, reunir todos os valores $\theta_0$ não rejeitados pelo teste forma automaticamente um conjunto de confiança de nível $1-\alpha$ pelo mesmo argumento de uma linha. Sempre que uma fórmula explícita falhar ou se comportar mal, podemos inverter um teste. Por exemplo, se um modelo acerta 29 de 30 questões, o intervalo de Wald estende-se absurdamente além de uma acurácia igual a $1$, ao passo que inverter um teste binomial exato produz um intervalo válido contido em $[0,1]$ (Exercício :exref:`ex_mdl-statistics-delta-boundary`).

<!--en:5f7258e1-->
Essa dualidade também sugere um hábito melhor ao comparar dois modelos: reporte um intervalo de confiança para a diferença, como $\bar x_B-\bar x_A\pm1.96\,\sigma\sqrt{2/k}$ ao longo de $k$ sementes. Ele exclui $0$ se e somente se o teste de hipóteses rejeita, mostrando ao mesmo tempo quão grande a melhoria pode realmente ser.

<!--en:f0ab668e-->
### O Método Delta

<!--en:ad317554-->
Muitas vezes não nos interessa $\hat\theta$ em si, mas uma função suave $g(\hat\theta)$ dele: as log-chances de uma acurácia, a razão entre duas perdas ou uma redução relativa de erro. Como propagamos nossa barra de erro por $g$? Quando $g$ é diferenciável em $\theta$, uma expansão de Taylor de primeira ordem fornece

<!--en:8daad20d-->
Localmente em torno de $\theta$, a função $g$ simplesmente reescalona pequenos desvios por sua inclinação $|g'(\theta)|$. Tomar desvios padrão e substituir o $\theta$ desconhecido por $\hat\theta$ em $g'$ produz o *método delta* :cite:`Wasserman.2013`:

<!--en:1e68caed-->
Vamos testá-lo em um número concreto. Uma acurácia de $\hat\theta=0.90$ em $n=1{,}000$ questões tem erro padrão $\textrm{se}(\hat\theta)=\sqrt{0.9\cdot0.1/1000}\approx0.0095$. Suas log-chances $g(\hat\theta)=\log\frac{\hat\theta}{1-\hat\theta}\approx2.20$ têm derivada $g'(\hat\theta)=1/(\hat\theta(1-\hat\theta))\approx11.1$, de modo que o erro padrão das log-chances vale cerca de $11.1\cdot0.0095\approx0.105$.

<!--en:ecf0dc88-->
A mesma linearização estende-se diretamente a um vetor de estimativas $\hat{\boldsymbol\theta}$ com matriz de covariância $\boldsymbol\Sigma$, fornecendo $\textrm{Var}(g(\hat{\boldsymbol\theta}))\approx\nabla g^\top\boldsymbol\Sigma\,\nabla g$. Observe que as covariâncias fora da diagonal em $\boldsymbol\Sigma$ importam: se você tomar a razão entre duas perdas medidas no mesmo conjunto de teste, numerador e denominador flutuarão juntos.

<!--en:ef525813-->
Como toda aproximação linear, o método delta tem limites claros. Primeiro, exige $g'(\theta)\ne0$: em um ponto estacionário como $g(\theta)=(\theta-\frac12)^2$ avaliado em $\theta=\frac12$, o termo linear se anula e $g(\hat\theta)$ flutua à taxa mais rápida $1/n$ em vez de $1/\sqrt n$. Segundo, $\hat\theta$ precisa permanecer em uma região onde $g$ seja aproximadamente linear, o que falha para uma acurácia muito próxima de 100% (Exercício :exref:`ex_mdl-statistics-delta-boundary`). E quando uma estatística não possui derivada prática alguma, precisamos de uma abordagem completamente diferente: reamostragem.

<!--en:43400867-->
## O Bootstrap

<!--en:9fdf1c09-->
Todos os erros padrão que calculamos até aqui vieram de uma fórmula analítica. Contudo, muitas grandezas que importam na prática, como uma mediana amostral, uma AUC ou uma pontuação BLEU, flutuam de um conjunto de teste para outro exatamente como a acurácia, sem oferecer uma fórmula simples para sua variância. O bootstrap resolve isso simulando a distribuição amostral diretamente a partir dos dados. Abaixo, primeiro verificamos o método em um caso cuja resposta já conhecemos, depois o aplicamos onde não há fórmula simples disponível e, por fim, examinamos duas maneiras instrutivas pelas quais ele pode falhar.

<!--en:573bedc0-->
### O Princípio de Substituição

<!--en:3956cf74-->
Se conhecêssemos a verdadeira distribuição geradora dos dados $F$, encontrar a distribuição amostral de *qualquer* estatística seria imediato: bastaria sortear milhares de novos conjuntos de dados de $F$ e recalcular a estatística em cada um. Naturalmente, não conhecemos $F$. O *bootstrap* :cite:`Efron.1979` faz uma substituição ousada: troca a distribuição desconhecida $F$ pela *distribuição empírica* $\hat F_n$, que coloca probabilidade $1/n$ em cada um dos $n$ pontos observados. Sortear uma nova amostra de tamanho $n$ a partir de $\hat F_n$ equivale simplesmente a amostrar $n$ pontos de nossos dados *com reposição*. O algoritmo inteiro cabe em três passos:

<!--en:1baebcb1-->
1. Sorteie $n$ pontos da amostra observada com reposição para criar uma *reamostra bootstrap* (alguns pontos originais aparecem várias vezes, outros nenhuma).

<!--en:36ea29fa-->
2. Recalcule a estatística $\hat\theta^*$ nessa reamostra.

<!--en:62fb47b1-->
3. Repita $R$ vezes para reunir as réplicas $\hat\theta^*_1,\ldots,\hat\theta^*_R$.

<!--en:3f250d62-->
O desvio padrão dessas $R$ réplicas estima $\textrm{se}(\hat\theta)$, e seus quantis de ordens $\alpha/2$ e $1-\alpha/2$ formam o *intervalo de confiança percentílico*. A :numref:`fig_mdl-bootstrap` ilustra esse fluxo. Por trás de sua simplicidade estão duas hipóteses centrais: as observações são i.i.d. e a estatística varia suavemente sob pequenas perturbações dos dados.

<!--en:5f64c7ae-->
![O bootstrap usual. Partindo de uma única amostra observada (canto superior esquerdo), sorteamos muitas reamostras do mesmo tamanho com reposição (canto inferior esquerdo, onde a altura das marcas conta quantas vezes cada observação foi selecionada) e recalculamos a estatística, aqui a mediana. O histograma das réplicas (à direita) aproxima a distribuição amostral em torno de $\hat\theta$ (linha tracejada): seu desvio padrão estima o erro padrão, e seus quantis centrais formam um intervalo percentílico. O histograma parece irregular porque a mediana de qualquer reamostra deve coincidir com um entre poucos valores observados; essa leve granulosidade torna-se falha completa no caso do máximo.](../img/mdl-prob-bootstrap.svg)

<!--en:22c5f655-->
### Erros Padrão via Bootstrap

<!--en:872c5b08-->
Antes de confiar no bootstrap em uma estatística difícil, vamos conferi-lo contra uma fórmula que já conhecemos. Nosso conjunto de teste inicial tinha 912 respostas corretas e 88 incorretas, com erro padrão teórico de $0.0090$. Vamos reamostrar esses 1000 indicadores binários 5000 vezes e ver se o bootstrap recupera o mesmo número.

<!--en:77f544fe-->
As duas estimativas concordam dentro de poucos pontos percentuais. Passemos agora a uma estatística sem erro padrão prático em forma fechada: a mediana de 200 sorteios da distribuição exponencial de média 1, uma distribuição assimétrica à direita cuja mediana verdadeira $\log2\approx0.69$ fica abaixo da média. Existe de fato uma fórmula assintótica para o erro padrão da mediana, a saber, $1/(2f(m)\sqrt n)$, em que $f(m)$ é a densidade avaliada na mediana $m$ (Exercício :exref:`ex_mdl-statistics-median-se`), mas na vida real não conhecemos $f(m)$. Em nosso experimento sintético nós a *conhecemos*, $f(m)=e^{-\log2}=\frac12$, o que fornece a referência teórica $1/\sqrt{200}\approx0.071$ contra a qual podemos julgar o bootstrap.

<!--en:9d070250-->
Sem jamais receber a densidade, o bootstrap tipicamente cai perto de $0.07$. Entre diferentes conjuntos de dados, a mediana amostral flutua em torno de $\log2$ (geralmente dentro de $0.15$), e o próprio erro padrão bootstrap varia aproximadamente entre $0.05$ e $0.11$. Por que tanta variação? Porque a mediana de qualquer reamostra deve coincidir com um dos poucos pontos originais situados perto do centro da amostra, tornando a distribuição bootstrap granulosa e sensível aos espaçamentos aleatórios entre esses pontos. Consequentemente, o intervalo percentílico é um tanto grosseiro e ocasionalmente cobre $\log2$ por pouco. Ainda assim, a mediana é suave o bastante para que o bootstrap permaneça válido, já que a densidade subjacente na mediana é estritamente positiva.

<!--en:76da25c7-->
### Falhas do Bootstrap

<!--en:f592ff93-->
É igualmente importante saber quando o bootstrap falha. Ambas as suas hipóteses centrais, suavidade e independência, podem falhar na prática.

<!--en:7cd7f950-->
Primeiro, o bootstrap falha quando uma estatística depende de modo brusco demais de pontos extremos dos dados. O contraexemplo clássico é o máximo amostral. Sejam $x_1,\ldots,x_n$ i.i.d. uniformes em $[0,\theta]$, com estimador $\hat\theta=\max_i x_i$. Qualquer reamostra bootstrap atinge exatamente o mesmo máximo $\hat\theta$, a menos que todos os $n$ sorteios deixem escapar a única maior observação, o que fornece

<!--en:8a81c505-->
Assim, a distribuição bootstrap acumula 63% de sua massa de probabilidade em um único ponto, embora a distribuição amostral verdadeira de $\hat\theta$ seja contínua. Pior ainda, nenhuma reamostra pode jamais superar $\hat\theta$, que é estritamente menor que $\theta$, de modo que o intervalo percentílico tem chance zero de conter $\theta$.

<!--en:c0815b8f-->
Segundo, o bootstrap falha quando se reamostram unidades que não são independentes, uma armadilha comum em benchmarks modernos de PLN e visão computacional. Considere um benchmark de compreensão de leitura contendo $G$ passagens com $m$ questões por passagem. Se um modelo compreende mal uma passagem, tende a errar várias de suas questões de uma só vez. Suponha que os indicadores de acerto de duas questões sobre a mesma passagem tenham correlação $\rho$, enquanto passagens distintas sejam independentes. Então a acurácia global tem variância

<!--en:f54447ef-->
inflada por um fator de $1+(m-1)\rho$ em comparação com $Gm$ questões independentes. Um bootstrap ingênuo que reamostra questões individuais ignora essa correlação dentro da passagem e subestima o erro padrão por $\sqrt{1+(m-1)\rho}$. Mesmo com $m=20$ e uma correlação modesta $\rho=0.1$, isso subestima a barra de erro por um fator de $\sqrt{2.9}\approx1.7$ :cite:`Miller.2024`. A correção é direta: reamostre passagens inteiras em vez de questões individuais (Exercício :exref:`ex_mdl-statistics-clustered`).

<!--en:dbb196a0-->
Encerramos esta seção com duas perguntas importantes em aberto. Primeiro, estudamos como avaliar um estimador dado e atribuir-lhe barras de erro, mas ainda não perguntamos como *construir* um bom estimador desde o início, nem com que precisão máxima qualquer estimador consegue determinar um parâmetro; a :numref:`sec_mdl-maximum_likelihood` responde a ambas as questões por meio da função de verossimilhança e de sua curvatura. Segundo, todas as garantias desta seção supuseram um único estimador ou teste de hipóteses fixado *antes* de observar os dados. Um modelo escolhido por ter alcançado a maior pontuação em um conjunto de validação não satisfaz essa hipótese: escolher o vencedor entre muitos candidatos é teste múltiplo disfarçado. Na :numref:`sec_mdl-generalization-bounds`, perguntaremos quão grande precisa ser uma amostra para que nossas garantias valham simultaneamente em toda uma família de modelos.

<!--en:30ac03ff-->
## Resumo

<!--en:e854554b-->
Qualquer número calculado a partir de dados aleatórios é, ele próprio, uma variável aleatória, e sua distribuição amostral ao longo de conjuntos de dados alternativos hipotéticos determina até onde podemos confiar nele. Como o erro quadrático médio separa-se em viés ao quadrado mais variância, um estimador viesado como a média contraída pode superar a média amostral não viesada. Enxergar uma integral como esperança transforma a média amostral em estimação de Monte Carlo, cuja taxa de erro $\sigma/\sqrt n$ nunca se degrada com a dimensão, diferentemente das grades determinísticas. Um teste de hipóteses rejeita a hipótese nula quando uma diferença observada seria rara por puro acaso; como o valor-$p$ é uniforme sob a nula, rejeitar quando $p\le\alpha$ controla a taxa de falsos positivos em $\alpha$, enquanto o poder estatístico cresce com o efeito padronizado multiplicado por $\sqrt n$ e aumenta drasticamente quando modelos concorrentes são pareados nas mesmas questões. Um intervalo de confiança é simplesmente o conjunto de valores do parâmetro que um teste de hipóteses deixa de rejeitar. Por fim, quando não existe erro padrão analítico, o bootstrap simula a distribuição amostral reamostrando os dados, funcionando bem para estatísticas suaves de observações independentes, mas falhando para extremos como o máximo e para conjuntos de teste agrupados.

<!--en:2294243a-->
## Exercícios

<!--en:bdbee143-->
1. [code] **Contraindo a média amostral.** O texto mostrou que a média contraída $c\,\bar x$ de $x_1,\ldots,x_n$ i.i.d. segundo $\mathcal N(\theta,\sigma^2)$ atinge o menor MSE em $c^\star=\theta^2/(\theta^2+\sigma^2/n)$.
    1. Estenda a simulação do texto para a média amostral, a média contraída e a mediana a uma grade de fatores $c\in[0,1]$ com $\theta=1$, $\sigma=4$ e $n=30$. Trace o viés ao quadrado, a variância e o MSE contra $c$ usando `d2l.plot`, e compare o minimizador empírico com $c^\star$.
    1. Contraia em direção a um ponto $a$ em vez de $0$, usando o estimador $a+c(\bar x-a)$. Calcule seu MSE e seu fator ótimo. Qual $a$ você escolheria, e o que a resposta revela sobre a escolha de $0$ no texto?
    1. $c^\star$ não é um estimador, pois contém $\theta$. Substitua $\theta$ por $\bar x$ e $\sigma^2$ por $s^2$, obtendo $\hat c=\bar x^2/(\bar x^2+s^2/n)$, e meça o MSE de $\hat c\,\bar x$ por simulação em $\theta\in\{0,1,3,10\}$. Onde ele supera $\bar x$, e onde perde? O Exercício :exref:`ex_mdl-statistics-stein` mostra que, em três ou mais dimensões, uma substituição análoga vence para todo $\theta$.

   *Dica para o item (c):* em $\theta=0$, o próprio fator por substituição é ruidoso; examine sua distribuição.
   :exlabel:`ex_mdl-statistics-shrinking-mean`

<!--en:ecfe9faf-->
1. [code] **Comparações múltiplas.** Uma busca de hiperparâmetros compara muitas configurações com um mesmo baseline, executando portanto muitos testes ao mesmo tempo.
    1. Vinte modelos, nenhum deles superior ao baseline, são comparados um a um com ele por testes independentes em $\alpha=0.05$. Calcule a probabilidade de ao menos uma comparação dar resultado significativo, bem como a mesma probabilidade sob o limiar de Bonferroni $\alpha/20$. Mostre que a correção de Bonferroni mantém a probabilidade de ao menos um falso positivo em $\alpha$ ou abaixo mesmo quando os testes são dependentes.
    1. O procedimento de Benjamini–Hochberg :cite:`Benjamini.Hochberg.1995` ordena os $m$ valores-$p$, $p_{(1)}\le\cdots\le p_{(m)}$, encontra o maior $k$ tal que $p_{(k)}\le k\alpha/m$ e rejeita as $k$ hipóteses de menores valores-$p$. Simule uma busca com $m=200$ configurações, das quais $m_0=180$ não têm efeito algum. Sorteie as estatísticas $z$ de $\mathcal N(0,1)$ para essas configurações e de $\mathcal N(3,1)$ para as outras $20$, calculando os valores-$p$ bilaterais `2 * norm.sf(np.abs(z))`. Ao longo de $1{,}000$ repetições, informe os números médios de descobertas verdadeiras e falsas e a proporção média de falsas descobertas (a fração de rejeições que são falsas, ou $0$ quando não há rejeições) para o limiar sem correção $0.05$, para Bonferroni e para Benjamini–Hochberg. Para testes independentes, Benjamini–Hochberg garante proporção esperada de falsas descobertas de no máximo $\alpha m_0/m$. A simulação confirma isso?
   :exlabel:`ex_mdl-statistics-multiple-comparisons`

<!--en:152aca4a-->
1. [code] **Cobertura em $n$ pequeno.** O intervalo :eqref:`eq_mdl-gauss_confidence` usa o quantil gaussiano $1.96$ no lugar do quantil-$t$ e supõe médias amostrais aproximadamente gaussianas.
    1. Execute a simulação de cobertura do texto (1000 intervalos a partir de conjuntos de dados normais padrão) com $n\in\{2,5,10,30,100\}$ e $100{,}000$ ensaios, registrando a cobertura do intervalo. Em seguida, substitua $1.96$ pelo quantil de $97.5\%$ da distribuição $t$ com $n-1$ graus de liberdade, igual a $12.71$, $2.776$, $2.262$, $2.045$ e $1.984$ para esses valores de $n$, e registre novamente a cobertura.
    1. Defina $n=2$ e substitua $1.96$ por $1.0$, o quantil de $75\%$ da distribuição $t$ com um grau de liberdade, de modo que o intervalo tenha cobertura de $50\%$. Calcule separadamente a cobertura dos intervalos mais curtos e mais longos que a largura mediana. A diferença contradiz a :eqref:`eq_mdl-confidence`? Você interpretaria um intervalo curto como sinal de estimativa precisa?
    1. Sorteie os dados da distribuição exponencial de média $1$ em $n=10$, mantendo o quantil-$t$ $2.262$. Meça a cobertura e conte separadamente os intervalos situados inteiramente abaixo e inteiramente acima da média verdadeira. Explique a assimetria a partir do formato da distribuição.
   :exlabel:`ex_mdl-statistics-coverage-small-n`

<!--en:9c3b232b-->
1. [code] **Método delta perto de uma fronteira.** Pela :eqref:`eq_mdl-delta-method`, uma acurácia $\hat\theta=0.90$ medida em $n=1{,}000$ exemplos de teste tem log-chances $\log\frac{\hat\theta}{1-\hat\theta}$ com erro padrão aproximado de $0.105$.
    1. Simule $100{,}000$ conjuntos de teste sorteando o número de previsões corretas da distribuição binomial com $n=1{,}000$ e $\theta=0.9$. Compare o desvio padrão das log-chances com o valor fornecido pelo método delta.
    1. Repita com $\theta=0.999$. Estime a fração de conjuntos de teste com $\hat\theta=1$, compare-a com seu valor exato e informe as log-chances de tal conjunto de teste.
    1. Qual hipótese por trás da expansão de primeira ordem falha em $\theta=0.999$? Calcule o número esperado de respostas incorretas, $n(1-\theta)$, para ambos os valores de $\theta$, e explique por que essa contagem, e não apenas $n$, decide se podemos confiar no método delta e no intervalo de Wald.
    1. Um benchmark tem 30 questões, e um modelo acerta 29 delas. Calcule o intervalo de Wald $\hat\theta\pm1.96\sqrt{\hat\theta(1-\hat\theta)/30}$ e observe onde ele termina. Em seguida, inverta um teste: para cada $\theta_0$ em uma grade fina de $[0.5,1]$, calcule o valor-$p$ bilateral exato de $H_0\!:\theta=\theta_0$, dado por $\min\{1,\,2\min\{P_{\theta_0}(K\le29),\,P_{\theta_0}(K\ge29)\}\}$ com $K\sim\mathrm{Binomial}(30,\theta_0)$, e reúna os valores $\theta_0$ mantidos em $\alpha=0.05$. Compare os dois intervalos, bem como sua cobertura em $\theta=0.95$ ao longo de $100{,}000$ benchmarks simulados.
   :exlabel:`ex_mdl-statistics-delta-boundary`

<!--en:9447cb74-->
1. [code] **Comparações pareadas.** ● Dois modelos avaliados nos mesmos exemplos de teste ou nas mesmas sementes compartilham parte de seu ruído, e um teste pareado a remove.
    1. No texto, os dois modelos discordam em 41 questões, por 25 a 16. Sob $H_0$, o número de questões que apenas B acerta segue $\mathrm{Binomial}(41,\tfrac12)$. Calcule o valor-$p$ bilateral exato e compare-o com o valor de Monte Carlo da célula de inversão de sinais na :numref:`subsec_mdl-paired-comparisons`. Depois mantenha fixa a vantagem líquida em 9 e varie o número de discordâncias: calcule $p$ para 9 a 0, 17 a 8, 25 a 16 e 55 a 46. O que decide o veredito: a vantagem líquida ou o número de discordâncias?
    1. Modele as acurácias por semente com um efeito da semente compartilhado por ambos os modelos: para a semente $s$, as acurácias são $0.850+u_s+e_{A,s}$ e $0.858+u_s+e_{B,s}$, em que $u_s\sim\mathcal N(0,0.01^2)$ e $e_{A,s},e_{B,s}\sim\mathcal N(0,0.003^2)$ são independentes. Implemente o teste de inversão de sinais nas diferenças por semente como teste exato: com $k$ sementes, enumere todos os $2^k$ padrões de sinais em vez de sortear padrões aleatórios. Ao longo de $1{,}000$ experimentos com $10$ sementes, compare seu poder com o do teste de permutação não pareado `perm_p`.
    1. Repita com $5$ sementes. Qual é o menor valor-$p$ bilateral que o teste exato de inversão de sinais pode retornar, e o que isso implica em $\alpha=0.05$? Uma versão de Monte Carlo que sorteia $999$ padrões aleatórios de sinais, assim como `perm_p` sorteia embaralhamentos aleatórios, rejeita em alguns pontos percentuais desses experimentos. Por quê?
   :exlabel:`ex_mdl-statistics-paired-comparisons`

<!--en:96b6c1d2-->
1. **Erro padrão da mediana.** ● Sejam $x_1,\ldots,x_n$ i.i.d. com CDF $F$, mediana $m$ e densidade $f(m)>0$ na mediana. A mediana amostral $\hat m$ vale no máximo $m+t$ exatamente quando pelo menos metade das observações vale no máximo $m+t$.
    1. A CDF empírica $\hat F_n(m+t)$ tem média $F(m+t)$ e variância $F(m+t)\bigl(1-F(m+t)\bigr)/n$. Use o teorema central do limite para mostrar que $P(\hat m\le m+t)\approx\Phi\bigl(2\sqrt n\,f(m)\,t\bigr)$ para $t$ pequeno, e conclua que $\textrm{se}(\hat m)\approx 1/\bigl(2f(m)\sqrt n\bigr)$. Relacione o fator $1/f(m)$ à inclinação $g'$ na :eqref:`eq_mdl-delta-method`.
    1. Avalie a aproximação para a distribuição exponencial de média $1$ em $n=200$ e compare-a com o erro padrão bootstrap impresso por sua execução do bootstrap da mediana no texto. Execute novamente a célula várias vezes: o valor impresso oscila entre cerca de $0.05$ e $0.11$. Por que a estimativa bootstrap do erro padrão de uma mediana varia tanto de um conjunto de dados para outro, enquanto a estimativa bootstrap do erro padrão de uma média não varia?
    1. Calcule a razão $\textrm{Var}(\hat m)/\textrm{Var}(\bar x)$ para $n$ grande em dados gaussianos e em dados de Laplace. Qual estimador da localização você escolheria para dados de cauda pesada?

   *Dica para o item (b):* a mediana de uma reamostra é um entre poucos valores observados próximos de $\hat m$, e o espaçamento entre esses valores é aleatório.
   :exlabel:`ex_mdl-statistics-median-se`

<!--en:519fcf6b-->
1. [code] **Grades contra Monte Carlo.** ● A :numref:`subsec_mdl-monte-carlo` compara expoentes: com $N$ avaliações em $d$ dimensões, uma grade de segunda ordem tem erro de ordem $N^{-2/d}$ e Monte Carlo tem erro de ordem $N^{-1/2}$. Teste essa comparação em $f(\mathbf x)=\exp(-\|\mathbf x\|^2)$ sobre $[0,1]^d$, cuja integral vale $\bigl(\tfrac{\sqrt\pi}{2}\operatorname{erf}(1)\bigr)^d$ pela regra do produto de Fubini (:numref:`sec_mdl-integral_calculus`).
    1. Implemente a regra do ponto médio na grade completa de $m^d$ cubos e a média de Monte Carlo :eqref:`eq_mdl-monte-carlo` sobre $N=m^d$ amostras uniformes. Para $d\in\{1,2,4,5,6\}$ e $N$ até cerca de $10^6$, trace o erro relativo contra $N$ em eixos log-log, usando para Monte Carlo a raiz do erro quadrático médio ao longo de $20$ repetições. As inclinações coincidem com os expoentes previstos?
    1. Em $d=4$, os expoentes empatam. Qual método é mais preciso ali? O que determina a constante à frente de cada taxa, e como cada constante muda com $d$?
    1. Ambos os erros podem ser previstos. A soma do ponto médio de $f$ é um produto de somas unidimensionais do ponto médio. A raiz do erro quadrático médio de Monte Carlo vale $\mathrm{sd}\bigl(f(\mathbf U)\bigr)/\sqrt N$ pela :eqref:`eq_mdl-mc-variance`, para $\mathbf U$ uniforme em $[0,1]^d$, e a regra do produto fatora $\mathbb{E}\bigl[f(\mathbf U)^2\bigr]$ em integrais unidimensionais. Calcule ambos os erros relativos previstos para $d\in\{4,5,6\}$ em $N\approx 10^5$ e compare-os com suas medições. Em qual dimensão $d$ os dois métodos empatam em erro? Com que confiabilidade $20$ repetições decidem a comparação nesse $d$?
   :exlabel:`ex_mdl-integral-calculus-grids-monte-carlo`

<!--en:ab324b88-->
1. [code] **Conjuntos de teste agrupados.** ● Conjuntos de avaliação frequentemente consistem em grupos de itens relacionados, como várias questões sobre uma mesma passagem, caso em que o bootstrap i.i.d. subestima o erro padrão :cite:`Miller.2024`. Um conjunto de teste tem $G$ grupos de $m$ itens cada, sua acurácia esperada é $\theta$, os indicadores de acerto de dois itens no mesmo grupo têm correlação $\rho$ e itens em grupos distintos são independentes.
    1. Mostre que a média de $m$ variáveis com variância comum $v$ e correlação par a par $\rho$ tem variância $v\bigl(1+(m-1)\rho\bigr)/m$, e conclua que a acurácia $\hat\theta$ no conjunto de teste tem variância
       $$\textrm{Var}(\hat\theta)=\frac{\theta(1-\theta)}{Gm}\bigl(1+(m-1)\rho\bigr).$$
    1. Simule $G=100$ e $m=20$, sorteando uma acurácia de grupo $\theta_g\sim\mathrm{Beta}(6.3,2.7)$ para cada grupo e itens condicionalmente independentes dado $\theta_g$. Essas escolhas resultam em $\theta=0.7$ e $\rho=1/(6.3+2.7+1)=0.1$. Ao longo de $300$ conjuntos de teste, compare o desvio padrão de $\hat\theta$ com o erro padrão médio do bootstrap i.i.d., que reamostra itens individuais como no bootstrap da acurácia no texto, e com o erro padrão médio do bootstrap por grupos, que reamostra grupos inteiros, usando $R=1{,}000$ reamostras em cada caso. Por qual fator o bootstrap i.i.d. subestima o erro padrão? Compare esse fator com a previsão do item (a).
   :exlabel:`ex_mdl-statistics-clustered`

<!--en:abd24a90-->
1. [code] **Paradoxo de Stein.** ●● Observe $\mathbf x\sim\mathcal
   N(\boldsymbol\theta,\mathbf I_d)$ e avalie um estimador por seu risco $\mathbb{E}\|\hat{\boldsymbol\theta}-\boldsymbol\theta\|^2$, o MSE com quadrados substituídos por normas ao quadrado. O estimador $\mathbf x$ tem risco $d$ para todo $\boldsymbol\theta$. :citet:`James.Stein.1961` mostraram que, para $d\ge3$, o estimador
   $$\hat{\boldsymbol\theta}_{\textrm{JS}}=\left(1-\frac{d-2}{\|\mathbf x\|^2}\right)\mathbf x$$
   tem risco menor para todo $\boldsymbol\theta$.
    1. Demonstre o lema de Stein :cite:`Stein.1981`: se $z\sim\mathcal N(\theta,1)$ e $h$ é diferenciável com $\mathbb{E}|h'(z)|<\infty$, então $\mathbb{E}[(z-\theta)h(z)]=\mathbb{E}[h'(z)]$. Integre por partes.
    1. Para um estimador $\mathbf x+\mathbf g(\mathbf x)$ com $\mathbf g$ fracamente diferenciável (aqui: diferenciável fora da origem, com $\mathbb{E}\|\mathbf g(\mathbf x)\|^2<\infty$), mostre que seu risco é
       $$d+\mathbb{E}\|\mathbf g(\mathbf x)\|^2+2\sum_{i=1}^d\mathbb{E}\left[\frac{\partial g_i}{\partial x_i}(\mathbf x)\right].$$
       Use essa identidade para mostrar que $\hat{\boldsymbol\theta}_{\textrm{JS}}$ tem risco $d-(d-2)^2\,\mathbb{E}\bigl[1/\|\mathbf x\|^2\bigr]$. Onde o argumento requer $d\ge3$?
    1. Simule os riscos de $\mathbf x$, de $\hat{\boldsymbol\theta}_{\textrm{JS}}$ e do estimador de parte positiva $\max\bigl(0,1-(d-2)/\|\mathbf x\|^2\bigr)\mathbf x$ para $d=10$ e $\|\boldsymbol\theta\|\in\{0,1,2,5,10,20\}$, e trace-os contra $\|\boldsymbol\theta\|$.
    1. Escreva o fator ótimo $c^\star$ para $c\,\mathbf x$ em $d$ dimensões, análogo ao $c^\star$ do texto. Qual função dos dados substitui a grandeza desconhecida em $\hat{\boldsymbol\theta}_{\textrm{JS}}$, e por que esse substituto torna-se preciso conforme $d$ cresce? Compare com o Exercício :exref:`ex_mdl-statistics-shrinking-mean`c.
   :exlabel:`ex_mdl-statistics-stein`

<!--en:6818aac5-->
1. [extended] **Espiando um teste em andamento.** ●● Um teste A/B, ou uma avaliação durante o treinamento, frequentemente é acompanhado enquanto os dados chegam e interrompido assim que o resultado parece significativo :cite:`Johari.Koomen.Pekelis.ea.2017`. Sejam $x_1,x_2,\ldots$ i.i.d. segundo $\mathcal N(\mu,1)$, seja $H_0\!:\mu=0$ e seja $S_n=\sum_{i\le n}x_i$. O teste $z$ no instante $n$ rejeita quando $|S_n|/\sqrt n\ge1.96$.
    1. Simule $4{,}000$ execuções de comprimento $N=10{,}000$ sob $H_0$. Estime a probabilidade de ao menos uma entre $K$ inspeções igualmente espaçadas rejeitar, para $K\in\{1,2,5,10,100,1000,10000\}$. A lei do logaritmo iterado implica que essa probabilidade tende a um se o monitoramento prosseguir indefinidamente. Quão rápido ela cresce em sua tabela?
    1. Coloque a distribuição a priori $\mathcal N(0,\tau^2)$ sobre $\mu$ e defina a razão de verossimilhanças de mistura
       $$\Lambda_n=\int\prod_{i=1}^n\frac{p(x_i\mid\mu)}{p(x_i\mid0)}\,\mathcal N(\mu;0,\tau^2)\,d\mu.$$
       Mostre que $\Lambda_n=(1+n\tau^2)^{-1/2}\exp\bigl(\tau^2S_n^2/(2(1+n\tau^2))\bigr)$ e que, sob $H_0$, ela é um martingal: $\mathbb{E}[\Lambda_{n+1}\mid x_1,\ldots,x_n]=\Lambda_n$.
    1. A desigualdade de Ville, que aceitamos sem demonstração, afirma que um martingal não negativo com $\Lambda_0=1$ satisfaz $P(\sup_n\Lambda_n\ge1/\alpha)\le\alpha$. Conclua que rejeitar no primeiro $n$ tal que $\Lambda_n\ge1/\alpha$ tem erro do tipo I de no máximo $\alpha$, não importa quantas vezes os dados sejam inspecionados. Deduza a fronteira de rejeição para $|S_n|$ e compare seu crescimento em $n$ com o da fronteira fixa $1.96\sqrt n$.
    1. Verifique por simulação o erro do tipo I do teste sequencial para $\tau^2\in\{0.01,0.1,1\}$. Em seguida, defina $\mu=0.2$ e tome como referência o teste $z$ de amostra fixa cujo $n$ decorre da :eqref:`eq_mdl-power-sample-size` para poder $0.8$. Para cada um dos três valores de $\tau^2$, informe o poder do teste sequencial até esse $n$, seu tempo mediano de parada e seu poder até $N$. Como a escolha de $\tau^2$ afeta esses números? Do que abre mão um teste válido em toda inspeção, e o que ele ganha?
   :exlabel:`ex_mdl-statistics-peeking`

<!--en:512137e9-->
[Discussões](https://d2l.discourse.group/t/419)

<!--en:b6902b17-->
[Discussões](https://d2l.discourse.group/t/1102)

<!--en:faa63821-->
[Discussões](https://d2l.discourse.group/t/1103)

<!--en:faa63821-2-->
[Discussões](https://d2l.discourse.group/t/1103)

<!--en:3c3e83e3-->
Estimação Pontual, Testes de Hipóteses, Intervalos de Confiança e o Bootstrap<br>**distribuições amostrais · triângulo viés–variância · Monte Carlo · testes de permutação e $z$ · poder estatístico · intervalos de confiança · bootstrap**

<!--en:4e407765-->
::: {.slide title="921/1000 É Realmente Melhor que 912/1000?"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:03707427-->
- **O conjunto de teste de 1000 questões:** o Classificador A marca $912/1000$ ($91.2\%$) e o Classificador B marca $921/1000$ ($92.1\%$), com erro padrão individual $\mathrm{se} \approx 0.90\%$.

<!--en:bf7bada8-->
- **Comparação não pareada vs. pareada:** tratada como dois conjuntos de teste independentes, a diferença de $+0.9\%$ fica submersa em $\mathrm{se} = 1.24\%$; parear nas *mesmas* questões cancela a dificuldade compartilhada dos itens e, para um par de $90\%$ contra $91\%$ que discorda em $4\%$ das questões, reduz os rótulos necessários em cerca de $9\times$.

<!--en:0c5840a3-->
::: {.slide title="Estimadores e Sua Distribuição Amostral"}

<!--en:a14ea64e-->
[Flutuações entre Conjuntos de Dados Hipotéticos]{.kicker}

<!--en:2d463b78-->
Um **estimador** $\hat{\theta}_n = T(x_1, \dots, x_n)$ é qualquer regra que leva uma amostra aleatória de tamanho $n$ em uma estimativa do parâmetro. Sua distribuição em sorteios repetidos do conjunto de dados inteiro é sua **distribuição amostral**:

<!--en:8ae3f390-->
- **Acurácia de teste como proporção amostral:** seja $x_i \in \{0, 1\}$ o indicador de acerto na questão $i$ ($x_i \stackrel{\text{i.i.d.}}{\sim} \mathrm{Bernoulli}(\theta)$). A acurácia amostral $\hat{\theta}_n = \frac{1}{n}\sum_{i=1}^n x_i$ tem momentos exatos:
  $$\mathbb{E}[\hat{\theta}_n] = \theta, \qquad \mathrm{Var}(\hat{\theta}_n) = \frac{\theta(1 - \theta)}{n}, \qquad \mathrm{se}(\hat{\theta}_n) = \sqrt{\frac{\theta(1 - \theta)}{n}}$$

<!--en:97971079-->
- Simulando $10{,}000$ conjuntos de teste independentes de tamanho $n = 1{,}000$ na acurácia verdadeira $\theta = 0.912$:

<!--en:ade687ea-->
**O modelo mental fundamental da estatística frequentista:** observamos na prática apenas *um* conjunto de teste, mas avaliamos a confiabilidade de nossa regra analisando como ela se dispersa ao longo dos $10{,}000$ conjuntos de teste hipotéticos que não sorteamos.

<!--en:53c9e663-->
::: {.slide title="Viés e Erro Padrão: Deslocamento vs. Dispersão"}

<!--en:2e47a789-->
[Dois Modos Distintos de Erro de Estimação]{.kicker}

<!--en:85e72173-->
- **Viés (deslocamento sistemático do centro em relação a $\theta$):**
  $$\mathrm{Bias}(\hat{\theta}_n) = \mathbb{E}[\hat{\theta}_n] - \theta \quad (\text{unbiased if } \mathrm{Bias} = 0\ \forall\theta)$$

<!--en:62407025-->
- **Variância e erro padrão (largura em torno de $\mathbb{E}[\hat{\theta}_n]$):**
  $$\mathrm{Var}(\hat{\theta}_n) = \mathbb{E}\Bigl[\bigl(\hat{\theta}_n - \mathbb{E}[\hat{\theta}_n]\bigr)^2\Bigr], \quad \mathrm{se}(\hat{\theta}_n) = \sqrt{\mathrm{Var}(\hat{\theta}_n)}$$

<!--en:871aa989-->
- **Referência ($n = 30$ sorteios de $\mathcal{N}(1, 16)$):**
  - Média amostral $\bar{x}$: $\mathrm{Bias} = 0$, $\mathrm{se} = 4/\sqrt{30} \approx 0.73$.
  - Média contraída $0.65\,\bar{x}$: $\mathrm{Bias} = -0.35$, $\mathrm{se} = 0.65(0.73) \approx 0.47$.

<!--en:a8cde197-->
::: {.slide title="Por Que Dividir por n Subestima a Variância"}

<!--en:18a0dfca-->
[Correção n − 1 de Bessel e Graus de Liberdade]{.kicker}

<!--en:991fcaac-->
- **Por que $\bar{x}$ encolhe os resíduos:** a média amostral $\bar{x}$ minimiza $\sum_i (x_i - c)^2$ para a amostra disponível, tornando $\sum_i (x_i - \bar{x})^2$ menor que $\sum_i (x_i - \mu)^2$ por exatamente $n(\bar{x} - \mu)^2$.

<!--en:60bef330-->
- **Correção de Bessel (`ddof=1`):** dividir pelos $n - 1$ graus de liberdade torna $s^2 = \frac{1}{n-1}\sum_{i=1}^n (x_i - \bar{x})^2$ não viesada ($\mathbb{E}[s^2] = \sigma^2$).

<!--en:3c20f7f4-->
::: {.slide title="A Decomposição de Viés–Variância como Pitágoras"}

<!--en:216f68fa-->
[Decomposição Ortogonal do Erro]{.kicker}

<!--en:886b3925-->
- O **erro quadrático médio (MSE)** mede a distância quadrática total até a verdade $\theta$:
  $$\mathrm{MSE}(\hat{\theta}_n) = \mathbb{E}\bigl[(\hat{\theta}_n - \theta)^2\bigr] = \mathrm{Bias}(\hat{\theta}_n)^2 + \mathrm{Var}(\hat{\theta}_n)$$

<!--en:41825d2d-->
- **Demonstração e geometria:** defina $m = \mathbb{E}[\hat{\theta}_n]$ e separe $\hat{\theta}_n - \theta = (\hat{\theta}_n - m) + (m - \theta)$. Sob o produto interno $\langle U, V \rangle = \mathbb{E}[UV]$, a flutuação de média zero $\hat{\theta}_n - m$ é ortogonal ao viés constante $m - \theta$:
  $$\mathbb{E}\bigl[(\hat{\theta}_n - m)(m - \theta)\bigr] = (m - \theta)\,\underbrace{\mathbb{E}[\hat{\theta}_n - m]}_{0} = 0$$

<!--en:3ee89434-->
- **Hipotenusa pitagórica:** $\sqrt{\mathrm{MSE}} = \sqrt{\mathrm{Bias}^2 + \mathrm{se}^2}$ ($0.65\bar{x}$ tem hipotenusa $0.59 < 0.73$).

<!--en:bc59e313-->
::: {.slide title="Comparação Empírica: Contração Viesada Supera Não Viesados"}

<!--en:ae909843-->
[Não Viesado Não Significa Mais Preciso]{.kicker}

<!--en:d8a3761e-->
Comparando a média amostral $\bar{x}$, a média contraída $0.65\,\bar{x}$ e a mediana amostral ao longo de $10{,}000$ conjuntos de dados de $n = 30$ sorteios de $\mathcal{N}(1, 16)$:

<!--en:49ec8272-->
**Eficiência relativa da mediana em relação à média:** para dados gaussianos, a mediana amostral é não viesada por simetria, mas sua variância assintótica vale $\frac{\pi}{2}\frac{\sigma^2}{n} \approx 1.57\frac{\sigma^2}{n}$ ($0.80$ contra $0.53$ em $n=30$), o que lhe confere eficiência de $2/\pi \approx 64\%$.

<!--en:9faca0a6-->
::: {.slide title="Contração Ótima e o Compromisso entre Viés e Variância"}

<!--en:73bce54c-->
[Regularização em Miniatura]{.kicker}

<!--en:267298d2-->
- Para o estimador contraído $c\,\bar{x}$ ($0 < c < 1$), o MSE é uma soma de duas parábolas em $c$:
  $$\mathrm{MSE}(c) = (1 - c)^2\theta^2 + c^2\frac{\sigma^2}{n}$$

<!--en:8504d7fd-->
- Impor $\frac{d}{dc}\mathrm{MSE}(c) = 0$ produz a contração ótima:
  $$c^\star = \frac{\theta^2}{\theta^2 + \sigma^2/n} < 1, \quad \mathrm{MSE}(c^\star) = \frac{\theta^2\,\sigma^2/n}{\theta^2 + \sigma^2/n} < \frac{\sigma^2}{n}$$

<!--en:0c23623d-->
- **O porém:** $c^\star$ depende do $\theta$ desconhecido (em $\theta=1$, $c^\star \approx 0.65$ resulta em $\mathrm{MSE} = 0.35$; se $\theta=10$, $c=0.65$ resulta em $\mathrm{MSE} = 12.5 \gg 0.53$). Em $d \ge 3$ dimensões, a **contração de James–Stein** guiada pelos dados $\left(1 - \frac{d-2}{\|\mathbf{x}\|^2}\right)\mathbf{x}$ supera $\mathbf{x}$ para *todo* $\boldsymbol{\theta}$.

<!--en:c315a078-->
::: {.slide title="Consistência e a Lei Fraca dos Grandes Números"}

<!--en:67c2f1b9-->
[Convergência Assintótica Quando n → ∞]{.kicker}

<!--en:b4cfcd7b-->
Um estimador $\hat{\theta}_n$ é **consistente** ($\hat{\theta}_n \xrightarrow{P} \theta$) se $P(|\hat{\theta}_n - \theta| > \varepsilon) \to 0$ quando $n \to \infty$ para toda tolerância $\varepsilon > 0$. Aplicar a desigualdade de Markov a $(\hat{\theta}_n - \theta)^2 > \varepsilon^2$ liga a consistência diretamente ao MSE:

<!--en:0f2f0896-->
- **Condição suficiente para consistência:** se $\mathrm{Bias}(\hat{\theta}_n) \to 0$ e $\mathrm{Var}(\hat{\theta}_n) \to 0$ quando $n \to \infty$, então $\hat{\theta}_n \xrightarrow{P} \theta$.
  - *Consistente apesar do viés em $n$ finito:* a variância por substituição $s_0^2 = \frac{n-1}{n}s^2$ tem viés $-\sigma^2/n \to 0$ e variância $O(1/n) \to 0$.
  - *Inconsistente apesar do viés nulo:* a primeira observação $\hat{\theta}_n = x_1$ tem $\mathrm{Bias} = 0$, mas $\mathrm{Var} = \sigma^2 \not\to 0$.

<!--en:1b51fa4d-->
- **Proposição (lei fraca dos grandes números):** para $x_1, \dots, x_n$ i.i.d. com média $\mu$ e variância $\sigma^2 < \infty$, $\bar{x}_n$ tem $\mathrm{Bias} = 0$ e $\mathrm{Var}(\bar{x}_n) = \sigma^2/n$, logo
  $$P\bigl(|\bar{x}_n - \mu| > \varepsilon\bigr) \le \frac{\sigma^2}{n\,\varepsilon^2} \xrightarrow{n \to \infty} 0 \implies \bar{x}_n \xrightarrow{P} \mu$$

<!--en:172de98a-->
::: {.slide title="Estimação de Monte Carlo vs. Grades Determinísticas"}

<!--en:af920fdf-->
[Superando a Maldição da Dimensionalidade]{.kicker}

<!--en:66ac4047-->
- **Maldição da dimensionalidade em grades:** uma grade de ponto médio de segunda ordem com $N = \epsilon^{-d}$ pontos tem erro $O(\epsilon^2) = O(N^{-2/d})$, entrando em colapso em altas dimensões.

<!--en:098e702a-->
- **Monte Carlo livre de dimensão:** tirar a média de $N$ sorteios i.i.d. converge a $\sigma N^{-1/2}$ em *toda* dimensão $d$, empatando com grades de ponto médio em $d = 4$ e vencendo para todo $d > 4$.

<!--en:1372cfdd-->
::: {.slide title="Convergência de Monte Carlo: Execução Única vs. Erro RMS"}

<!--en:45fe54f7-->
[Verificação Empírica de σ / √n]{.kicker}

<!--en:4fdeeb8a-->
- Estimando $\int_0^1 e^{-x^2}\,dx = \mathbb{E}[e^{-U^2}] = \frac{\sqrt{\pi}}{2}\mathrm{erf}(1) \approx 0.746824$ com $U \sim \mathrm{Unif}(0, 1)$ ($\sigma = \mathrm{sd}(e^{-U^2}) \approx 0.201$):
  - $n = 10^2$: $\sigma/\sqrt{n} \approx 2.0 \times 10^{-2}$
  - $n = 10^4$: $\sigma/\sqrt{n} \approx 2.0 \times 10^{-3}$

<!--en:b61b3946-->
- **Execução única vs. RMS do conjunto:** uma única média acumulada oscila e mergulha acentuadamente sempre que seu erro cruza o zero, enquanto a raiz do erro quadrático médio sobre $200$ execuções independentes adere à reta teórica $\sigma/\sqrt{n}$ de inclinação $-1/2$ ao longo de quatro ordens de grandeza.

<!--en:9955a31a-->
::: {.slide title="Testes de Hipóteses: Distribuição Nula e Valores-p"}

<!--en:333a1bde-->
[Comparando Modelos entre Sementes Aleatórias]{.kicker}

<!--en:94acf86c-->
Suponha que treinemos o Modelo A e o Modelo B em $k = 20$ sementes aleatórias cada (desvio padrão entre sementes $\sigma = 1.0\%$, melhoria verdadeira $\mu_B - \mu_A = +0.8\%$). Conseguimos concluir pelos $40$ números que o Modelo B é superior?

<!--en:d44556dc-->
- **Hipótese nula ($H_0$):** ambos os conjuntos de acurácias vêm da mesma distribuição ($\mu_A = \mu_B$).

<!--en:e35bf283-->
- **Hipótese alternativa ($H_A$):** as distribuições diferem ($\mu_A \ne \mu_B$).

<!--en:fc1bc442-->
- **Teste de permutação (Fisher, 1935):** sob $H_0$, os rótulos de grupo `"A"` e `"B"` não têm significado. Reúna todas as $40$ pontuações, embaralhe-as em dois grupos de $20$ ao longo de $R$ permutações e calcule o **valor-$p$** bilateral:
  $$p = \frac{1 + \#\bigl\{r : |\text{gap}_r| \ge |\text{gap}_{\text{obs}}|\bigr\}}{R + 1}$$

<!--en:99939037-->
::: {.slide title="Teste de Permutação Vetorizado em Código"}

<!--en:cc438e6c-->
[Comparação de Modelos Livre de Distribuição]{.kicker}

<!--en:076ccef5-->
Vetorizando $R$ reatribuições aleatórias das acurácias reunidas e testando $k = 20$ sementes por modelo:

<!--en:e0cb3965-->
**Por que $+1$ no numerador e no denominador importa:** tratar a rotulagem observada como uma das $R + 1$ ordenações permutáveis sob $H_0$ garante que o posto da diferença observada seja uniforme em $\{1, \dots, R+1\}$, assegurando $P_{H_0}(p \le \alpha) \le \alpha$.

<!--en:b55a8d4c-->
::: {.slide title="O Teste z Paramétrico e as Regiões de Rejeição"}

<!--en:8abd4abf-->
[Teste de Hipóteses em Forma Fechada]{.kicker}

<!--en:94085212-->
- Para $x_1, \dots, x_n \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(\mu, \sigma^2)$ com $\sigma$ conhecido, testar $H_0 : \mu = 0$ usa a estatística padronizada:
  $$T = \frac{\bar{x}}{\sigma / \sqrt{n}} = \frac{\sqrt{n}\,\bar{x}}{\sigma} \;\underset{H_0}{\sim}\; \mathcal{N}(0, 1)$$

<!--en:fa9d8187-->
- **Valor-$p$ bilateral e limiar crítico:**
  $$p = 2\bigl(1 - \Phi(|T|)\bigr) \le \alpha \iff |T| \ge z_{1 - \alpha/2}$$
  Em $\alpha = 0.05$, $z_{0.975} \approx 1.96$: rejeitamos $H_0$ sempre que $\bar{x}$ fica a mais de $1.96$ erro padrão de $0$.

<!--en:4d3824c5-->
- **Comparação de duas amostras de sementes:** $T = \frac{\bar{x}_B - \bar{x}_A}{\sigma\sqrt{2/k}}$ tem $\mathrm{se} = 0.01\sqrt{2/20} \approx 0.00316$ ($+0.008$ equivale a $2.53\,\mathrm{se}$).

<!--en:11339572-->
::: {.slide title="Erro do Tipo I, Erro do Tipo II e Poder Estatístico"}

<!--en:9f2cee16-->
[A Matriz de Decisão 2×2 de um Experimento]{.kicker}

<!--en:31fea5d0-->
- **Erro do tipo I (falso positivo, taxa $\alpha$):** rejeitar $H_0$ quando $H_0$ é verdadeira (afirmar uma melhoria inexistente).

<!--en:4d11b122-->
- **Erro do tipo II (falso negativo, taxa $\beta$):** deixar de rejeitar $H_0$ quando $H_A$ é verdadeira (perder um ganho real).

<!--en:f45785af-->
- **Poder estatístico ($1 - \beta$):** probabilidade de detectar um efeito verdadeiro de tamanho $\delta$:
  $$1 - \beta = P(\text{reject } H_0 \mid H_A \text{ true})$$

<!--en:8b685596-->
- **Duas falácias clássicas sobre valores-$p$ a evitar:**
  1. $p$ é $P(\text{data this extreme} \mid H_0)$, **não** $P(H_0 \mid \text{data})$.
  2. $p > 0.05$ **não** prova que $H_0$ seja verdadeira: um teste com baixo poder ($k = 5$ sementes) perde rotineiramente ganhos reais.

<!--en:72953427-->
::: {.slide title="Por Que os Valores-p São Uniformes sob a Nula"}

<!--en:6c412572-->
[Calibração Exata da Taxa de Falsos Positivos]{.kicker}

<!--en:077187ae-->
**Proposição:** se $T$ tem uma CDF contínua $F$ sob $H_0$, então o valor-$p$ unilateral $p = 1 - F(T)$ e o valor-$p$ bilateral $p = 2\min\{F(T), 1 - F(T)\}$ seguem ambos $\mathrm{Unif}(0, 1)$ sob $H_0$, logo $P_{H_0}(p \le \alpha) = \alpha$.

<!--en:aa54b46a-->
- **Demonstração:** pela recíproca da amostragem por transformação inversa, $U = F(T)$ satisfaz $P(U \le u) = P(T \le F^{-1}(u)) = F(F^{-1}(u)) = u$, logo $U \sim \mathrm{Unif}(0, 1)$. Assim, $P(2\min\{U, 1-U\} \le \alpha) = P(U \le \alpha/2) + P(U \ge 1 - \alpha/2) = \alpha/2 + \alpha/2 = \alpha$. $\blacksquare$

<!--en:7d49a341-->
::: {.slide title="Análise de Poder e Planejamento do Tamanho Amostral"}

<!--en:36bf7723-->
[Por Que 5 Sementes Perdem Ganhos Reais e a Lei de Escala 1/δ²]{.kicker}

<!--en:c32c6ba3-->
- Sob $H_A$ com efeito padronizado $\delta = |\mu|/\sigma$, $T \sim \mathcal{N}(\delta\sqrt{n}, 1)$ rejeita quando $T \ge z_{1-\alpha/2}$, resultando em poder:
  $$1 - \beta \approx \Phi\bigl(\delta\sqrt{n} - z_{1-\alpha/2}\bigr)$$

<!--en:78eda780-->
- **Tamanho amostral para o poder desejado $1 - \beta$ ($\alpha = 0.05$, poder $0.80$ $\implies$ $z_{0.975} + z_{0.80} = 1.96 + 0.842 = 2.802$):**
  $$n = \frac{(z_{1-\alpha/2} + z_{1-\beta})^2}{\delta^2} \approx \frac{7.85}{\delta^2}$$
  (Dobrado para $k \approx \frac{15.7}{\delta^2}$ por grupo em um teste de duas amostras).

<!--en:69baef28-->
- Em $\delta = 0.8$, $80\%$ de poder exige $k = 25$ sementes por modelo ($k = 20$ fornece $72\%$ de poder; $k = 5$ fornece apenas $24\%$).

<!--en:89656cdb-->
::: {.slide title="Comparações Pareadas: Removendo o Ruído Compartilhado"}

<!--en:a3709aea-->
[Por Que Modelos Concorrentes Devem Compartilhar o Mesmo Conjunto de Teste]{.kicker}

<!--en:2a41f6e1-->
Avaliar o Classificador A ($912/1000$) e o Classificador B ($921/1000$) nas *mesmas* $1{,}000$ questões permite analisar a diferença por questão $d_i = x_{B,i} - x_{A,i} \in \{-1, 0, +1\}$. Quando $959$ concordâncias têm $d_i = 0$ e apenas $41$ questões discordam ($25$ para B, $16$ para A), o **teste de permutação por inversão de sinais** inverte sinais apenas nas $41$ discordâncias:

<!--en:40544343-->
- **Enorme economia de tamanho amostral ($9\times$ menos rótulos):** como $\mathrm{Var}(X_B - X_A) = \mathrm{Var}(X_B) + \mathrm{Var}(X_A) - 2\,\mathrm{Cov}(X_B, X_A)$, a correlação positiva nas questões compartilhadas reduz drasticamente o ruído. Detectar $91\%$ contra $90\%$ de acurácia quando os modelos discordam em $4\%$ das questões ($\mathrm{Var}(d_i) \approx 0.0399$) exige **$n \approx 3{,}100$ questões pareadas** contra **$13{,}500$ questões não pareadas por modelo** ($27{,}000$ no total).

<!--en:1b840b79-->
::: {.slide title="Testes Múltiplos, p-Hacking e Bonferroni"}

<!--en:a78a65f4-->
[Controlando Falsas Descobertas em Buscas de Hiperparâmetros]{.kicker}

<!--en:1897ab91-->
- **Inflação de falsos positivos:** testar $m = 20$ modelos nulos em $\alpha = 0.05$ produz ao menos uma falsa descoberta com probabilidade $1 - 0.95^{20} \approx \mathbf{64.2\%}$.

<!--en:ad5d1cd0-->
- **Correção de Bonferroni ($\alpha/m$):** rejeitar apenas quando $p_j \le \alpha/m$ garante $\mathrm{FWER} \le m(\alpha/m) = \alpha$ pela cota da união, mesmo para testes correlacionados.

<!--en:d9df1a6f-->
- **Benjamini–Hochberg (FDR $\le \alpha$):** ordenar $p_{(1)} \le \dots \le p_{(m)}$ e encontrar o maior $k$ com $p_{(k)} \le \frac{k}{m}\alpha$ preserva o poder em buscas amplas ($m \gg 100$).

<!--en:33745637-->
::: {.slide title="Intervalos de Confiança: Taxa de Acerto do Procedimento vs. Verdade"}

<!--en:77603ac8-->
[Garantia Frequentista de Cobertura]{.kicker}

<!--en:3e646292-->
- Um **intervalo de confiança de $1 - \alpha$** é um intervalo aleatório $C_n = [L(x_{1:n}), U(x_{1:n})]$ cujo procedimento de construção captura o parâmetro fixo $\theta$ com probabilidade de pelo menos $1 - \alpha$:
  $$P_\theta(C_n \ni \theta) \ge 1 - \alpha \quad \text{for every } \theta$$

<!--en:19560925-->
- **Onde vive a aleatoriedade:** $\theta$ é fixo; o intervalo $C_n$ desloca-se de amostra para amostra. Em $100$ experimentos independentes, $\sim 95$ intervalos cobrem $\theta$ e $\sim 5$ erram.

<!--en:4fd4e704-->
- **Confiança vs. credibilidade (moeda $9/13$):**
  - *IC frequentista de Wald de $95\%$ $(0.44, 0.94)$:* o procedimento visa cobrir o $\theta$ fixo em $95\%$ dos experimentos repetidos, mas apenas assintoticamente: com $13$ lançamentos ele cobre cerca de $91\%$ das vezes em $\theta = 1/2$.
  - *Intervalo bayesiano de credibilidade de $95\%$ $(0.42, 0.87)$:* sob distribuição a priori $\mathrm{Beta}(1,1)$, vale $P(\theta \in (0.42, 0.87) \mid x=9) = 0.95$.

<!--en:77b75a6a-->
::: {.slide title="Intervalos de Confiança Gaussiano, t de Student e de Wald"}

<!--en:8cf243c6-->
[Invertendo a Distribuição Amostral]{.kicker}

<!--en:d4036fae-->
Inverter a afirmação probabilística $|\bar{x} - \mu| \le h \iff \mu \in [\bar{x} - h, \bar{x} + h]$ fornece o intervalo de confiança:

<!--en:23a83e45-->
- **$\sigma$ conhecido vs. $s$ estimado:** com $\sigma$ conhecido, $h = z_{1-\alpha/2}\frac{\sigma}{\sqrt{n}}$ ($1.96\frac{\sigma}{\sqrt{n}}$ a $95\%$). Substituir $\sigma$ pelo desvio padrão amostral $s$ introduz ruído extra no denominador, de modo que $(\bar{x} - \mu)/(s/\sqrt{n}) \sim t_{n-1}$ requer o **quantil $t$ de Student** de caudas mais pesadas $t_{n-1, 0.975}$ ($12.71$ em $n=2$; $2.776$ em $n=5$; $1.984$ em $n=100 \to 1.96$).

<!--en:851910d2-->
- **Intervalo de Wald para acurácia ($\hat{\theta} \pm 1.96\sqrt{\hat{\theta}(1-\hat{\theta})/n}$)** e cobertura empírica em $1{,}000$ ensaios com $n = 100$:

<!--en:86b8f981-->
::: {.slide title="Dualidade Teste–Intervalo e o Método Delta"}

<!--en:a42d5c2f-->
[Invertendo Testes e Propagando Barras de Erro por Funções]{.kicker}

<!--en:ae8faeec-->
**1. Dualidade entre Testes e Conjuntos de Confiança**

<!--en:61bf988c-->
- Um teste bilateral de nível $\alpha$ para $H_0 : \mu = \mu_0$ deixa de rejeitar $H_0$ se e só se $|\bar{x} - \mu_0| \le 1.96\frac{\sigma}{\sqrt{n}} \iff \mu_0 \in [\bar{x} - h, \bar{x} + h]$.

<!--en:be52aa5a-->
- **Teorema universal de inversão:** para *qualquer* teste de nível $\alpha$ de $H_0 : \theta = \theta_0$, reunir todos os valores não rejeitados do parâmetro
  $$C_n = \bigl\{\theta_0 : \text{test of } H_0:\theta=\theta_0 \text{ does not reject}\bigr\}$$
  forma automaticamente um conjunto exato de confiança de nível $1 - \alpha$.

<!--en:8390ec66-->
- **Corrigindo extrapolação na fronteira ($29/30$ corretas):** o intervalo de Wald $(0.90, 1.03)$ ultrapassa $1.0$, enquanto inverter o teste binomial exato mantém $(0.83, 0.999) \subset [0, 1]$.

<!--en:a5cd39ba-->
**2. O Método Delta para Funções Suaves $g(\hat{\theta})$**

<!--en:5a846553-->
- Como a incerteza em $\hat{\theta}$ se propaga para $g(\hat{\theta})$ (p. ex., log-chances)? Linearizar $g(\hat{\theta}) \approx g(\theta) + g'(\theta)(\hat{\theta} - \theta)$ reescalona o erro padrão pela inclinação local:
  $$\mathrm{se}\bigl(g(\hat{\theta})\bigr) \approx \bigl|g'(\hat{\theta})\bigr|\,\mathrm{se}(\hat{\theta})$$
  (ou $\mathrm{Var}(g(\hat{\boldsymbol{\theta}})) \approx \nabla g^\top \boldsymbol{\Sigma}\nabla g$ para vetores).

<!--en:893def4d-->
- **Log-chances de $\hat{\theta} = 0.90$ ($n = 1{,}000$, $\mathrm{se} = 0.0095$):**
  como $g(\theta) = \log\frac{\theta}{1-\theta}$ tem derivada $g'(0.9) = \frac{1}{0.9 \times 0.1} \approx 11.11$, vale $\mathrm{se}(\text{log-odds}) \approx 11.11 \times 0.0095 \approx \mathbf{0.105}$.

<!--en:d87e18b0-->
::: {.slide title="O Bootstrap Não Paramétrico: Reamostragem por Substituição"}

<!--en:5f86a0c6-->
[Barras de Erro Onde Não Existe Fórmula em Forma Fechada]{.kicker}

<!--en:86640d5a-->
- **Princípio de substituição de Efron (1979):** substitua a distribuição verdadeira desconhecida $F$ pela distribuição empírica $\hat{F}_n$ (massa $1/n$ em cada ponto observado $x_i$).

<!--en:df620a7e-->
- **Algoritmo em três passos:**
  1. Sorteie $n$ pontos de $\{x_1, \dots, x_n\}$ **com reposição**.
  2. Recalcule a estatística $\hat{\theta}^*_r$ na reamostra $r$.
  3. Repita $R$ vezes; use $\mathrm{sd}(\hat{\theta}^*_{1:R})$ como $\mathrm{se}(\hat{\theta})$ e os quantis de $2.5\%$ e $97.5\%$ como IC percentílico de $95\%$.

<!--en:d584aebf-->
- Funciona automaticamente para métricas complexas (mediana, AUC, F1, BLEU) quando as observações são i.i.d. e o funcional é suave.

<!--en:80abbed3-->
::: {.slide title="Verificação do Bootstrap e Duas Falhas Clássicas"}

<!--en:917df73b-->
[Quando a Reamostragem Funciona e Quando Ela Falha]{.kicker}

<!--en:fe6fe719-->
- **Sucesso em estatísticas suaves:** recupera exatamente o erro padrão $0.0090$ da acurácia e estima o erro padrão da mediana de $\mathrm{Exp}(1)$ ($\approx 0.071$) sem conhecer a densidade $f(m)$:

<!--en:34938505-->
- **Falha 1: extremos não suaves ($\hat{\theta} = \max_i x_i$ em $U(0, \theta)$):** toda reamostra tem $\hat{\theta}^* \le \hat{\theta} < \theta$ ($0\%$ de cobertura do IC) e acumula massa no máximo amostral:
  $$P(\hat{\theta}^* = \hat{\theta}) = 1 - \left(1 - \frac{1}{n}\right)^n \xrightarrow{n \to \infty} 1 - \frac{1}{e} \approx 0.632$$

<!--en:e923e480-->
- **Falha 2: benchmarks agrupados ($G$ passagens $\times$ $m$ questões, correlação interna $\rho$):**
  $$\mathrm{Var}(\hat{\theta}) = \frac{\theta(1 - \theta)}{Gm}\bigl(1 + (m - 1)\rho\bigr)$$
  Em $m = 20, \rho = 0.1$, reamostrar questões individuais subestima $\mathrm{se}$ em $\sqrt{2.9} \approx \mathbf{1.7\times}$. **Correção:** aplique bootstrap por grupos às passagens inteiras.

<!--en:48d8fa51-->
::: {.slide title="Teste de Conceitos: Correção de Bessel, Poder e Bootstrap"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:36bf4d3d-->
Teste sua compreensão em três problemas práticos de planejamento estatístico:

<!--en:bc9846f7-->
1. **Tamanho amostral para um efeito-alvo:** usando $n \approx 7.85/\delta^2$ ($\alpha = 0.05$, $80\%$ de poder), quantas observações independentes são necessárias para detectar um efeito padronizado $\delta = 0.5$? E quantas se $\delta$ encolher cinco vezes para $\delta = 0.1$?

<!--en:35d602e6-->
2. **Barras de erro em benchmarks agrupados:** um benchmark de visão tem $G = 200$ vídeos com $m = 16$ quadros por vídeo. Previsões em quadros do mesmo vídeo têm correlação $\rho = 0.2$. Por qual fator um bootstrap ingênuo no nível de quadros subestima o erro padrão verdadeiro?

<!--en:502d61aa-->
3. **Por que o máximo amostral repete-se em $63.2\%$ das reamostras:** em uma amostra de $n$ pontos distintos, qual é a probabilidade de uma observação específica $x_i$ *nunca* ser selecionada em uma reamostra bootstrap de tamanho $n$ quando $n \to \infty$?

<!--en:557b98b6-->
**Respostas:**

<!--en:c0df709d-->
1. Em $\delta = 0.5$, $n \approx 7.85 / 0.25 \approx \mathbf{32}$ observações. Reduzir $\delta$ em $5\times$ para $0.1$ exige $5^2 = 25\times$ mais dados: $n \approx 7.85 / 0.01 = \mathbf{785}$ observações.

<!--en:8771e334-->
2. O fator de inflação da variância é $1 + (m - 1)\rho = 1 + 15(0.2) = 4.0$, de modo que o bootstrap ingênuo por quadro subestima o erro padrão verdadeiro em **$\sqrt{4.0} = 2.0\times$**.

<!--en:7aa09c20-->
3. Cada um dos $n$ sorteios deixa escapar $x_i$ com probabilidade $1 - 1/n$, logo todos os $n$ sorteios deixam escapar $x_i$ com probabilidade **$(1 - 1/n)^n \to e^{-1} \approx 36.8\%$** (o que significa que cada reamostra inclui $\approx 63.2\%$ dos pontos originais distintos).

<!--en:b2b06a82-->
::: {.slide title="Resumo: Estimação Estatística e Testes de Hipóteses"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:f1bb0327-->
| Ferramenta estatística | Fórmula / regra matemática | Valor de referência na §{sec_mdl-statistics} | Papel na engenharia de aprendizado profundo |

<!--en:76fe15f8-->
| **Proporção amostral $\hat{\theta}_n$** | $\mathbb{E}[\hat{\theta}_n] = \theta$, $\mathrm{se}(\hat{\theta}_n) = \sqrt{\theta(1-\theta)/n}$ | $912/1000 \implies 91.2\% \pm 0.90\%$ ($\mathrm{se}$) | Barras de erro na acurácia de teste em classificação |

<!--en:2abfd26e-->
| **Variância não viesada $s^2$** | $s^2 = \frac{1}{n-1}\sum_{i=1}^n (x_i - \bar{x})^2$ (`ddof=1`) | Dividir por $n$ tem viés $-\sigma^2/n$ | Estimativa da variância entre sementes em $k$ pequeno |

<!--en:249b9232-->
| **Triângulo viés–variância** | $\mathrm{MSE}(\hat{\theta}_n) = \mathrm{Bias}(\hat{\theta}_n)^2 + \mathrm{Var}(\hat{\theta}_n)$ | Média contraída $0.65\bar{x}$ ($0.35$) supera $\bar{x}$ ($0.53$) | Regularização, contração e complexidade de modelos |

<!--en:ade237bc-->
| **Integração de Monte Carlo** | $\mathrm{RMSE}(\frac{1}{N}\sum_{i=1}^N g(\mathbf{x}_i)) = \sigma / \sqrt{N}$ | Supera grades de $2$ª ordem ($N^{-2/d}$) para $d > 4$ | Estimação de perda, ELBO e gradientes em $d$ alto |

<!--en:1d8dcdce-->
| **Testes de permutação e pareados** | $p = \frac{1 + \#\{\|\text{gap}_r\| \ge \|\text{gap}_{\text{obs}}\|\}}{R+1}$; $P_{H_0}(p \le \alpha) \le \alpha$ | Pareamento corta orçamento de $90\%\text{ vs. }91\%$ em $9\times$ | Comparação de modelos no mesmo conjunto de teste/sementes |

<!--en:f5df41be-->
| **Poder e tamanho amostral** | $1 - \beta \approx \Phi(\delta\sqrt{n} - z_{1-\alpha/2})$; $n \approx 7.85/\delta^2$ | $\delta = 0.8$: $k=25$ sementes ($80\%$), $k=5$ ($24\%$) | Dimensionamento de ablações e Bonferroni ($\alpha/m$) |

<!--en:7d364e7e-->
| **Intervalos de confiança e bootstrap** | $P_\theta(C_n \ni \theta) \ge 1-\alpha$; reamostrar $n$ com reposição | $\bar{x} \pm t_{n-1, 0.975}s/\sqrt{n}$; reamostrar grupos | Incerteza válida para acurácia, log-chances e F1/BLEU |
