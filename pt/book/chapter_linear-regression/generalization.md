<!--en:7ea9f141-->
# Generalização

<!--en:b5997d01-->
Imagine duas estudantes universitárias, Ellie e Irene, preparando-se para uma prova final de estatística resolvendo provas anteriores. Ellie decora palavra por palavra cada questão antiga e sua resposta numérica exata; avaliada nessas provas de estudo, tira 100%. Irene, por sua vez, dedica-se a compreender os conceitos e fórmulas subjacentes; tira 92% nas questões de prática por causa de ocasionais deslizes aritméticos, mas, quando chega a prova final real com problemas inéditos, Irene alcança 90% enquanto Ellie não sabe por onde começar.

<!--en:9313bc46-->
Modelos de aprendizado de máquina enfrentam a mesma divisão. Nosso objetivo final nunca é simplesmente pontuar bem no *conjunto de treinamento* finito que já temos nas mãos, e sim fazer previsões precisas em exemplos inéditos sorteados da população mais ampla — propriedade chamada de *generalização*. Em nossa regressão linear sintética anterior, ajustamos 3 parâmetros a 1000 exemplos, de modo que a memorização era impossível e a perda de treinamento acompanhou de perto a perda de validação. Contudo, assim que uma classe de modelos se torna rica o suficiente para se curvar em torno de pontos individuais de dados, levar o erro de treinamento a zero pode tornar as previsões em novos dados *piores*. Nesta seção, formalizamos a distinção entre erro de treinamento e erro de generalização, demonstramos o *subajuste* e o *sobreajuste* por meio do ajuste de curvas polinomiais, abrimos a *decomposição viés–variância* e apresentamos os *conjuntos de validação* e a *validação cruzada em $K$ partições* para uma seleção criteriosa de modelos.

<!--en:cd72bf41-->
## Erro de Treinamento e Erro de Generalização

<!--en:2c48fcfa-->
No aprendizado supervisionado, supomos que tanto nossos exemplos de treinamento quanto os futuros exemplos de teste que encontraremos em produção sejam sorteados de forma independente da mesma distribuição de probabilidade subjacente $P(\mathbf{x}, y)$ — a hipótese de dados *independentes e identicamente distribuídos* (i.i.d.).

<!--en:1c5db665-->
Dado um conjunto de treinamento finito $\mathcal{D} = \{(\mathbf{x}^{(1)}, y^{(1)}), \ldots, (\mathbf{x}^{(n)}, y^{(n)})\}$ com $n$ exemplos sorteados i.i.d. de $P$, o *erro de treinamento* (ou *risco empírico*) de um preditor $f$ sob a perda $l$ é a média amostral sobre $\mathcal{D}$:

<!--en:4bb91793-->
Em contrapartida, o *erro de generalização* (ou *risco verdadeiro* / *risco populacional*) é a perda esperada em um novo exemplo $(\mathbf{x}, y)$ sorteado de $P$:

<!--en:c430f55b-->
Queremos encontrar uma função $f$ que minimize o risco verdadeiro $R[f]$, mas nunca temos acesso direto à distribuição $P$: observamos apenas a amostra finita $\mathcal{D}$, de modo que nosso algoritmo de treinamento minimiza $R_{\textrm{emp}}[f]$ em seu lugar (*minimização do risco empírico*).

<!--en:fc0cd05c-->
Por que $R_{\textrm{emp}}[\hat{f}]$ pode subestimar $R[\hat{f}]$ de maneira tão severa? Se escolhêssemos uma função *fixa* $f$ de antemão, antes de observar $\mathcal{D}$, então, pela lei dos grandes números, $R_{\textrm{emp}}[f]$ seria uma estimativa não viesada de $R[f]$ com flutuações da ordem de $1/\sqrt{n}$. No entanto, nosso modelo treinado $\hat{f}$ *não* é fixado independentemente de $\mathcal{D}$: ele foi selecionado especificamente dentro de toda uma classe de modelos $\mathcal{F}$ para minimizar o erro em $\mathcal{D}$. Sempre que $\mathcal{F}$ for flexível o bastante para se agarrar a caprichos acidentais do ruído em $\mathcal{D}$, o erro de treinamento $R_{\textrm{emp}}[\hat{f}]$ torna-se otimisticamente viesado para baixo em relação ao risco verdadeiro $R[\hat{f}]$ (Exercício :exref:`ex_generalization-optimism`). Para medir $R[\hat{f}]$ com honestidade, devemos avaliar $\hat{f}$ em um *conjunto de teste* (ou *conjunto de validação*) retido e independente $\mathcal{D}'$ que não tenha participado do ajuste de seus parâmetros.

<!--en:4a3f835e-->
## Subajuste e Sobreajuste

<!--en:a1bcfabb-->
Comparar o erro de treinamento com o erro de validação diagnostica dois modos opostos de falha:

<!--en:cd9d45aa-->
- **Subajuste (viés alto):** o modelo é rígido demais para capturar a tendência verdadeira subjacente aos dados, de modo que *tanto* o erro de treinamento *quanto* o erro de validação permanecem altos e próximos um do outro.

<!--en:634b0b44-->
- **Sobreajuste (variância alta):** o modelo é tão flexível em relação ao tamanho do conjunto de dados que ajusta o ruído aleatório dos exemplos de treinamento além do sinal; o erro de treinamento torna-se minúsculo enquanto o erro de validação sobe muito mais, abrindo uma grande *lacuna de generalização* $R[\hat{f}] - R_{\textrm{emp}}[\hat{f}]$.

<!--en:086d9497-->
### Ajuste de Curvas Polinomiais

<!--en:b34799c2-->
Podemos observar o subajuste, o ajuste equilibrado e o sobreajuste catastrófico acontecerem sem sair da regressão linear. Suponha que uma entrada escalar $x$ seja sorteada uniformemente em $[-1, 1]$ e que o rótulo verdadeiro seja gerado por uma curva suave somada a ruído gaussiano,

<!--en:91d838d4-->
com $\sigma = 0.1$. Note que o piso irredutível de ruído populacional para o erro quadrático $(\hat{y} - y)^2$ vale $\sigma^2 = 0.01$: mesmo a função verdadeira $f^*(x)$ incorre em um erro quadrático esperado de $0.01$ devido ao ruído imprevisível $\epsilon$.

<!--en:c2c23688-->
Para ajustar uma função curva usando regressão linear, mapeamos a entrada escalar $x$ em um vetor de *características polinomiais* monomiais $(1, x, x^2, \ldots, x^k)^\top \in \mathbb{R}^{k+1}$. Um polinômio de grau $k$

<!--en:c5d98834-->
é não linear em $x$, mas **linear nos pesos $\mathbf{w} = (w_0, \ldots, w_k)^\top$**. Assim, podemos ajustar qualquer polinômio de grau $k$ em $n$ pontos de treinamento construindo a matriz de projeto de Vandermonde $\mathbf{X} \in \mathbb{R}^{n \times (k+1)}$ com elementos $X_{ij} = (x^{(i)})^j$ e chamando `lstsq` (exatamente como fizemos na :numref:`subsec_linear-regression-analytic-solution`). Vamos gerar $n = 20$ pontos de treinamento e $1{,}000$ pontos de teste (o suficiente para estimar o erro de teste com precisão) e comparar três graus: $k = 1$ (uma reta), $k = 3$ (uma cúbica) e $k = 19$ (um polinômio de grau 19 com $20$ parâmetros para $20$ pontos):

<!--en:9b3ff767-->
Abaixo, `features(x, d)` constrói a matriz de projeto $[1, x, \ldots, x^d]$, `fit_degree` encontra os pesos exatos de mínimos quadrados e `mse` calcula o erro quadrático médio simples (omitindo o fator $\frac{1}{2}$ para que o piso de ruído fique exatamente em $\sigma^2 = 0.01$):

<!--en:9695510b-->
Vamos traçar os ajustes de graus $1$, $3$ e $19$ junto aos $20$ pontos ruidosos de treinamento e à cúbica verdadeira:

<!--en:1d9b90b0-->
Esses três painéis contam toda a história dos dois modos clássicos de falha do aprendizado supervisionado:

<!--en:d83a0a22-->
- **Grau $k = 1$ (subajuste):** uma reta não consegue se curvar para acompanhar a cúbica em formato de S; erra tanto nos pontos de treinamento quanto nos de teste.

<!--en:9091c11c-->
- **Grau $k = 3$ (bem ajustado):** uma cúbica tem exatamente a flexibilidade de $f^*$; seu ajuste é quase indistinguível da curva verdadeira.

<!--en:7c44acf5-->
- **Grau $k = 19$ (sobreajuste):** com $k + 1 = 20$ parâmetros e $n = 20$ pontos de treinamento distintos, o polinômio tem graus de liberdade suficientes para interpolar cada um dos pontos de treinamento (Exercício :exref:`ex_generalization-exact-polynomial`). Entre os pontos de dados, porém, a curva oscila violentamente, fazendo o erro de teste disparar em várias ordens de grandeza.

<!--en:7dafdefa-->
O que acontece com os próprios pesos aprendidos $w_j$ quando o polinômio sofre sobreajuste? Vamos imprimir o erro de treinamento, o erro de teste e a maior magnitude de peso $\max_j |\hat{w}_j|$ para cada um dos três graus:

<!--en:b0f77b78-->
Embora os números exatos variem ligeiramente a cada sorteio aleatório, o contraste é dramático. O grau $1$ sofre erros elevados em ambas as divisões (um MSE de teste em torno de $2$, cerca de $200\times$ o piso de ruído $\sigma^2 = 0.01$). O grau $3$ leva tanto o erro de treinamento quanto o de teste até o piso $\sigma^2 = 0.01$, com seu maior peso próximo ao verdadeiro coeficiente líder $5.6$. O grau $19$ reduz o erro de treinamento muito abaixo do piso de ruído — essencialmente a zero — enquanto seu erro de teste explode em muitas ordens de grandeza. Observe seus pesos para entender o mecanismo: o grau $19$ apoia-se em coeficientes positivos e negativos gigantescos que se cancelam delicadamente nas $20$ entradas de treinamento e explodem em todo o resto do intervalo.

<!--en:50796478-->
Varrer todos os graus de $1$ a $19$ revela toda a transição em escala logarítmica:

<!--en:331518a3-->
À medida que $k$ cresce, o erro de treinamento decresce monotonicamente (já que incluir $x^{k+1}$ apenas amplia o subespaço de funções disponível para os mínimos quadrados), mergulhando muito abaixo de $\sigma^2$ em $k = 19$. O erro de teste, em contrapartida, descreve uma clássica **curva em formato de U**: cai abruptamente até seu mínimo em $k = 3$ (ou em um grau vizinho) conforme o subajuste desaparece e, em seguida, sobe várias ordens de grandeza à medida que potências extras de $x$ passam a ajustar o ruído aleatório dos nossos 20 pontos de treinamento. Como $x^{17}$ e $x^{19}$ são quase idênticos em $[-1, 1]$, o ajuste de grau elevado cancela múltiplos positivos gigantescos de um contra múltiplos negativos gigantescos do outro para passar pelos 20 pontos ruidosos — uma instabilidade que curamos diretamente com decaimento de pesos na :numref:`sec_weight_decay`.

<!--en:78261cde-->
### Viés e Variância

<!--en:ab554fd4-->
Por que a complexidade do modelo produz uma curva de generalização em formato de U? Decomponhamos o erro quadrático esperado de um modelo $\hat{f}_{\mathcal{D}}$ treinado em um conjunto de dados aleatório $\mathcal{D}$ em um ponto de teste $x$ em que $y = f^*(x) + \epsilon$ (com $\mathbb{E}[\epsilon] = 0$, $\mathrm{Var}(\epsilon) = \sigma^2$ e $\epsilon$ independente de $\mathcal{D}$). Escreva $\bar{f}(x) = \mathbb{E}_{\mathcal{D}}[\hat{f}_{\mathcal{D}}(x)]$ para o preditor médio sobre todos os possíveis conjuntos de treinamento de tamanho $n$. Somar e subtrair $f^*(x)$ e $\bar{f}(x)$ dentro de $\mathbb{E}_{\mathcal{D}, \epsilon}[(\hat{f}_{\mathcal{D}}(x) - y)^2]$ e notar que os termos cruzados se anulam fornece a célebre *decomposição viés–variância*:

<!--en:35f2b920-->
O erro de teste esperado de todo modelo é a soma de três parcelas não negativas:

<!--en:79ddc690-->
1. **Viés ao quadrado $(\bar{f}(x) - f^*(x))^2$:** quão distante o modelo ajustado *médio* (mesmo fazendo a média sobre infinitos conjuntos de treinamento) fica da função verdadeira $f^*(x)$. Modelos rígidos (como uma reta $k = 1$ sobre uma cúbica) têm viés alto.

<!--en:2280d8c0-->
2. **Variância $\mathbb{E}_{\mathcal{D}}[(\hat{f}_{\mathcal{D}}(x) - \bar{f}(x))^2]$:** quão sensivelmente o modelo ajustado flutua de uma amostra aleatória de treinamento $\mathcal{D}$ para outra. Modelos excessivamente flexíveis ($k = 12$) oscilam drasticamente a cada novo sorteio de 20 pontos, sofrendo enorme variância.

<!--en:0310920f-->
3. **Ruído irredutível $\sigma^2$:** a variância do próprio rótulo $y$ em torno de $f^*(x)$, que nenhum preditor jamais pode superar.

<!--en:37273f6a-->
Em nosso experimento polinomial, podemos medir os três termos diretamente. Mantenhamos fixas as $20$ entradas de treinamento e sorteemos novamente apenas o ruído de seus rótulos. Como os pesos de mínimos quadrados dependem linearmente de $\mathbf{y}$ e o ruído tem média zero, o ajuste médio $\bar{f}$ é simplesmente o ajuste aos rótulos sem ruído $f^*(x^{(i)})$, o que fornece exatamente o viés ao quadrado; reajustar ao longo de $200$ sorteios independentes do ruído de treinamento estima a variância em cada ponto de teste:

<!--en:763db1e2-->
Veja com que clareza as curvas explicam o formato em U do erro de teste: o viés ao quadrado é elevado nos graus $1$ e $2$ e então cai a zero no grau $3$ (a primeira família rica o bastante para conter a cúbica). A variância, enquanto isso, cresce a cada grau adicionado, partindo de cerca de $\sigma^2(k+1)/n$ (a variância do ruído multiplicada pelo número de parâmetros por exemplo; veja o Exercício :exref:`ex_generalization-optimism`) e, por fim, subindo ordens de grandeza acima do piso de ruído. O subajuste é o erro dominado pelo *viés*; o sobreajuste é o erro dominado pela *variância*. O compromisso entre viés e variância idealizado mostrado na :numref:`fig_capacity_vs_error` reaparece por toda a estatística clássica e o aprendizado de máquina: o erro de treinamento cai continuamente com a complexidade, enquanto o erro de teste atinge seu mínimo em um ponto ideal intermediário (sem jamais cair abaixo de $\sigma^2$).

<!--en:4dd70eaf-->
![Erro de treinamento e de teste em função da complexidade do modelo. À esquerda da complexidade ótima, o modelo sofre subajuste e ambos os erros são altos; à direita, sofre sobreajuste, o erro de treinamento cai abaixo do nível de ruído e a lacuna de generalização aumenta.](../img/mdl-gen-capacity-error.svg)

<!--en:c3e400e7-->
### Complexidade do Modelo

<!--en:affdfaae-->
Como a :numref:`fig_capacity_vs_error` resume esquematicamente, aumentar a complexidade (capacidade) do modelo reduz o viés enquanto eleva a variância. O desempenho ótimo de generalização situa-se no ponto de equilíbrio em que a soma do viés ao quadrado e da variância atinge seu mínimo. Nos modelos paramétricos clássicos, a complexidade é governada pelo número de parâmetros $p$ e pela magnitude dos pesos $\|\mathbf{w}\|$; no aprendizado profundo (:numref:`sec_generalization_deep`), veremos como regularização, projeto arquitetural e escala dos dados remodelam essa curva.

<!--en:26c55598-->
### Tamanho do Conjunto de Dados

<!--en:496a1fa8-->
Além de restringir a complexidade do modelo, a forma mais direta de reduzir drasticamente a variância é coletar *mais dados de treinamento*. Para um grau polinomial fixo $k$, ajustar em $n = 1{,}000$ pontos em vez de $n = 20$ dilui o ruído aleatório na média e determina com precisão até coeficientes de grau elevado (com a variância de estimação decaindo como $(k + 1)\sigma^2 / n$). Vejamos como os graus $1$, $3$ e $19$ reagem conforme ampliamos um novo conjunto de treinamento de $n = 20$ para $n = 1{,}000$ exemplos:

<!--en:1c35303b-->
Observe o contraste. Aumentar o conjunto de dados resgata de forma impressionante o polinômio sobreajustado de grau 19: seu erro de teste despenca várias ordens de grandeza já em $n = 100$ e, em $n = 1{,}000$, iguala a cúbica verdadeira. Enquanto isso, a reta subajustada quase não se mexe (seu erro de teste permanece travado em torno de $2$): coletar mais dados encolhe a *variância*, mas jamais cura o *viés*. Um modelo nunca é “complexo demais” isoladamente; só é complexo demais *em relação ao sinal e aos dados disponíveis para restringi-lo*. Esse princípio de escalonamento é uma das principais razões pelas quais o aprendizado profundo decolou quando grandes conjuntos de dados digitais se tornaram comuns, embora redes profundas acrescentem reviravoltas importantes à curva clássica na :numref:`sec_generalization_deep`.

<!--en:74c55b18-->
## Seleção de Modelos

<!--en:c9b2f4f2-->
### Conjuntos de Validação

<!--en:1cc150eb-->
Em nosso experimento sintético, conhecíamos $f^*(x)$ e gerávamos 1000 pontos de teste à vontade. Em um problema real, como devemos escolher hiperparâmetros como o grau polinomial $k$, a taxa de aprendizado $\eta$ ou a intensidade do decaimento de pesos $\lambda$?

<!--en:07709ba8-->
Jamais podemos escolher hiperparâmetros minimizando o erro de treinamento, porque o erro de treinamento favorece sempre o modelo mais complexo e propenso à memorização ($k = 19$). Tampouco devemos ajustar hiperparâmetros consultando repetidamente o *conjunto de teste* final, o que faria vazar ruído do conjunto de teste para nossas decisões de projeto (:numref:`chap_classification_generalization`). Em vez disso, particionamos os dados disponíveis em três divisões disjuntas:

<!--en:f7043caa-->
1. **Conjunto de treinamento:** usado para ajustar os parâmetros do modelo $(\mathbf{w}, b)$ em cada configuração candidata de hiperparâmetros.

<!--en:5236b1b2-->
2. **Conjunto de validação:** usado para comparar configurações candidatas de hiperparâmetros e escolher a vencedora (*seleção de modelos*).

<!--en:e184c8d0-->
3. **Conjunto de teste:** guardado a sete chaves e avaliado *uma única vez* ao final para informar uma estimativa não viesada do erro de generalização do modelo selecionado.

<!--en:aeef62b2-->
### Validação Cruzada

<!--en:37bff4b9-->
Quando um conjunto de dados é pequeno (digamos, $n = 20$ ou $n = 100$ registros clínicos), reservar um conjunto fixo de validação de 20% deixa poucos exemplos para treinar e poucos para validar com confiabilidade. A *validação cruzada em $K$ partições* (:numref:`fig_kfold_cv`) faz cada exemplo cumprir dupla função. Particionamos aleatoriamente o conjunto de dados em $K$ subconjuntos disjuntos de mesmo tamanho (*partições*) $\mathcal{D}_1, \ldots, \mathcal{D}_K$ (tipicamente $K = 5$ ou $K = 10$). Na rodada $i \in \{1, \ldots, K\}$, treinamos o modelo do zero nas $K - 1$ partições $\mathcal{D} \setminus \mathcal{D}_i$ e avaliamos sua perda de validação na partição retida $\mathcal{D}_i$. A média das $K$ perdas retidas fornece a pontuação de validação cruzada em $K$ partições e, uma vez escolhido o hiperparâmetro vencedor, retreinamos o modelo em todos os $n$ exemplos. (No caso extremo $K = n$, chamado de *validação cruzada leave-one-out*, cada partição contém um único ponto de dados; em mínimos quadrados lineares, uma notável identidade algébrica calcula todos os $n$ resíduos *leave-one-out* a partir de um *único* ajuste, sem precisar retreinar $n$ vezes; veja o Exercício :exref:`ex_generalization-leave-one-out-shortcut`.)

<!--en:c6002132-->
![Na validação cruzada em $K$ partições ($K = 5$ ilustrada), o conjunto de dados é dividido em $K$ partições; cada rodada retém uma partição para validação (laranja) e treina nas $K - 1$ partições restantes.](../img/mdl-mlp-kfold.svg)

<!--en:61f923f5-->
As partições devem vir de uma permutação *aleatória*, pois conjuntos de dados reais frequentemente chegam ordenados e, com partições de apenas quatro pontos, uma única divisão é ruidosa. Por isso, `kfold_splits` abaixo sorteia dez partições aleatórias independentes em $K = 5$ blocos (validação cruzada *repetida*), e `cv_error` tira a média do erro de validação de um ajuste polinomial sobre todas as suas partições:

<!--en:81726eba-->
Vamos selecionar o grau polinomial usando estritamente os $20$ exemplos de treinamento, avaliando cada grau nas mesmas partições para uma comparação justa, e verificar quão perto essa escolha fica do verdadeiro ótimo no conjunto de teste (que a validação cruzada nunca vê):

<!--en:74e4b441-->
Tracemos a curva de validação cruzada em 5 partições lado a lado com a curva do erro de teste ao longo de todos os 19 graus:

<!--en:77649078-->
Sem sequer olhar para o conjunto de teste, a validação cruzada repetida em 5 partições localiza com confiabilidade o fundo do vale do erro de teste, selecionando geralmente o grau $3$ ou, ocasionalmente, um grau vizinho cujo erro de teste é quase indistinguível. Perto do mínimo, as duas curvas se acompanham dentro de um pequeno fator, sendo a validação cruzada naturalmente um pouco mais ruidosa por tirar a média sobre $20$ pontos em vez de $1{,}000$. Em graus elevados, ambas as curvas disparam em ordens de grandeza. A validação cruzada tem um motivo para subir ainda antes do erro de teste: cada partição treina em apenas $16$ pontos em vez de $20$, de modo que o grau $15$ já interpola todos os $16$ pontos de treinamento, e qualquer ponto de validação perto das extremidades de $[-1, 1]$ cai fora do intervalo ajustado, onde polinômios de grau elevado explodem. Em um único sorteio de $20$ pontos, contudo, qualquer uma das duas curvas pode subir primeiro.

<!--en:6198c14f-->
Como escolher $K$? Como cada partição treina em apenas uma fração $(K - 1) / K$ do conjunto de dados, o modelo ajustado é ligeiramente pior que um modelo treinado em todos os $n$ exemplos, conferindo à validação cruzada em $K$ partições um leve viés pessimista (o Exercício :exref:`ex_generalization-fold-cross-validation` o calcula com exatidão). Levar a $K = n$ (validação cruzada *leave-one-out*) praticamente elimina esse viés. Para um algoritmo de aprendizado geral, porém, isso exige $n$ ajustes separados por candidato. E, para um método instável como uma árvore de decisão, em que remover um único exemplo pode alterar o modelo inteiro, seus $n$ conjuntos de treinamento quase idênticos podem tornar a estimativa mais ruidosa do que a de uma divisão com menos partições. É por isso que $K = 5$ ou $K = 10$ costuma ser o padrão quando cada ajuste é custoso :cite:`Kohavi.1995`. Os mínimos quadrados não são nem custosos nem instáveis: um único ajuste fornece todos os $n$ resíduos *leave-one-out*, e a solução varia suavemente com os dados.

<!--en:8ae8eea5-->
Vamos medir o viés e o ruído para nossa cúbica. Em cada um de 500 novos conjuntos de treinamento de 20 pontos, ajustamos a cúbica a todos os 20 pontos e registramos seu erro de teste, juntamente com três estimativas desse erro que usam apenas os 20 pontos: *leave-one-out* ($K = 20$, um ponto por partição), 5 partições em uma única divisão aleatória e 5 partições repetidas ao longo de dez divisões:

<!--en:cab2d4c8-->
Em média, o *leave-one-out* fica próximo do erro de teste, diferindo dele por cerca de um décimo. Ambas as estimativas em 5 partições ficam acima da estimativa *leave-one-out*, refletindo o viés pessimista de treinar em 16 pontos em vez de 19. Entre as três estimativas de validação cruzada, o *leave-one-out* também apresenta o menor desvio padrão ao longo dos 500 sorteios, de modo que aqui a crença popular de que ele seria a estimativa mais ruidosa não se sustenta. Repetir a divisão em 5 partições dez vezes reduz sua dispersão, mas não até o nível do *leave-one-out*: boa parte da dispersão vem da sorte de quais 20 pontos foram sorteados, e não de como foram divididos. Para mínimos quadrados, portanto, o *leave-one-out* é ao mesmo tempo barato e o mais preciso dos três; para as redes dos próximos capítulos, em que um único ajuste leva minutos ou horas, uma divisão com menos partições continua sendo a escolha prática.

<!--en:0e4d0f3f-->
Selecionar um grau polinomial discreto funcionou aqui porque nossas características vinham em uma hierarquia natural $1, x, x^2, \ldots, x^k$. O que fazer quando um conjunto de dados chega com centenas de características não ordenadas e sem nenhuma maneira óbvia de descartar colunas uma a uma? Na :numref:`sec_weight_decay`, substituímos a seleção discreta de características por uma penalidade contínua sobre a norma dos pesos.

<!--en:30ac03ff-->
## Resumo

<!--en:3be107a9-->
O aprendizado supervisionado minimiza o risco empírico $R_{\textrm{emp}}[f]$ em uma amostra finita de treinamento visando obter baixo risco populacional $R[f] = \mathbb{E}[l(f(\mathbf{x}), y)]$ em dados inéditos. Como a otimização escolhe $\hat{f}$ especificamente para se ajustar ao conjunto de treinamento, $R_{\textrm{emp}}[\hat{f}]$ apresenta viés otimista para baixo sempre que a classe de modelos é flexível o bastante para absorver ruído dos rótulos. O erro quadrático esperado de teste se decompõe em viés ao quadrado, variância de estimação e ruído irredutível $\sigma^2$: modelos rígidos sofrem subajuste com viés alto, modelos excessivamente flexíveis em amostras pequenas sofrem sobreajuste com variância alta, e coletar mais dados de treinamento reduz a variância à taxa $1/n$ sem diminuir o viés. Como o erro de treinamento sempre favorece a memorização e consultas repetidas contaminam o conjunto de teste final, os hiperparâmetros devem ser escolhidos em uma divisão retida de validação ou por validação cruzada em $K$ partições.

<!--en:2294243a-->
## Exercícios

<!--en:f38db785-->
1. **Quando a hipótese IID falha.** Dê três exemplos em que observações dependentes tornam desaconselhável tratar um conjunto de dados como IID. Para cada um, indique se uma divisão aleatória entre treinamento e validação superestima ou subestima o erro de generalização, e descreva uma forma de divisão que evite o problema.

<!--en:84574531-->
1. **Regressão polinomial exata.** Mostre que, quando as $n$ entradas de treinamento $x^{(1)}, \ldots, x^{(n)}$ são distintas, um polinômio de grau $n-1$ ajusta exatamente os $n$ rótulos, e explique onde a hipótese de entradas distintas é usada. O que os mínimos quadrados retornam quando duas entradas coincidem, mas seus rótulos diferem?
   :exlabel:`ex_generalization-exact-polynomial`

<!--en:81da4550-->
1. [code] **Uma base melhor para o grau 19.** As potências altas $x^{17}$ e $x^{19}$ diferem por menos de 0.05 em todo o intervalo $[-1, 1]$, de modo que as colunas de `features(x, 19)` são quase paralelas. Os polinômios de Chebyshev $T_0, \ldots, T_{19}$ geram o mesmo espaço de funções, mas permanecem entre $-1$ e $1$ no intervalo.
    1. Faça primeiro uma previsão: se ajustarmos o grau 19 aos 20 pontos de treinamento na base de Chebyshev, quais dentre o erro de treinamento, o erro de teste e o maior peso mudarão, e em quanto?
    1. Verifique sua previsão ao longo de várias execuções: substitua `features(x, 19)` por `np.polynomial.chebyshev.chebvander(x, 19)` tanto nas entradas de treinamento quanto nas de teste, e compare os números de condicionamento (`np.linalg.cond`) das duas matrizes de projeto, os erros de treinamento e de teste e os maiores pesos.
    1. Explique por que os dois ajustes produzem o mesmo polinômio em aritmética exata, e quais de seus números diferem em float64 e por quê. A base melhor salva o grau 19 em 20 pontos? O que sua resposta diz sobre a magnitude dos pesos como medida de complexidade?
   :exlabel:`ex_generalization-chebyshev-basis`

<!--en:dd082c3f-->
1. **Otimismo do erro de treinamento.** ● Considere mínimos quadrados com uma matriz de projeto fixa $\mathbf{X}$ de $n \times p$ com posto coluna completo e rótulos $\mathbf{y} = \mathbf{X}\mathbf{w}^* + \boldsymbol{\epsilon}$, cujos termos de ruído são independentes com média zero e variância $\sigma^2$. As previsões ajustadas são $\hat{\mathbf{y}} = \mathbf{H}\mathbf{y}$ com $\mathbf{H} = \mathbf{X}(\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top$.
    1. Mostre que o erro esperado de treinamento é $\mathbb{E}[\|\mathbf{y} - \hat{\mathbf{y}}\|^2]/n = \sigma^2 (n - p)/n$. Dica: $\mathbf{y} - \hat{\mathbf{y}} = (\mathbf{I} - \mathbf{H})\boldsymbol{\epsilon}$, e o traço de $\mathbf{I} - \mathbf{H}$ vale $n - p$.
    1. Sorteie novos rótulos $\mathbf{y}' = \mathbf{X}\mathbf{w}^* + \boldsymbol{\epsilon}'$ nas mesmas entradas. Mostre que o erro esperado de $\hat{\mathbf{y}}$ neles é $\sigma^2 (n + p)/n$, de modo que o erro de treinamento o subestima em $2\sigma^2 p/n$. Mostre que $\sigma^2 p/n$ é a variância das previsões, em média sobre as $n$ entradas.
    1. Avalie ambas as expressões para o ajuste cúbico da :numref:`subsec_polynomial-curve-fitting` ($n = 20$, $p = 4$, $\sigma = 0.1$) e compare-as com os erros de treinamento e de teste do grau 3 ao longo de várias execuções do experimento. Explique as diferenças: quanto o erro de treinamento de uma única execução se dispersa em torno de sua esperança, e por que a fórmula do item (b), válida nas entradas de treinamento, não se aplica exatamente às entradas de teste?
   :exlabel:`ex_generalization-optimism`

<!--en:ba8184ec-->
1. **Validação cruzada em $K$ partições.**
    1. Suponha que um modelo treinado em $m$ exemplos tenha erro esperado de generalização $R(m) = R_\infty + c/m$ com $c > 0$. O modelo de cada partição treina em $(K-1)n/K$ exemplos. Calcule o viés da estimativa em $K$ partições em relação a $R(n)$, o erro do modelo treinado em todos os $n$ exemplos. Expresse o viés como fração de $R(n) - R_\infty$ e avalie essa fração para $K = 2$, $5$, $10$ e $n$.
    1. Após selecionar um hiperparâmetro por validação cruzada, o modelo final é retreinado em todos os $n$ exemplos. Explique por que um hiperparâmetro cujo valor ótimo depende do tamanho do conjunto de treinamento complica essa etapa, e dê um exemplo.
   :exlabel:`ex_generalization-fold-cross-validation`

<!--en:47c9e25c-->
1. **Atalho do leave-one-out.** ● A validação cruzada *leave-one-out* exige $n$ ajustes do modelo para um algoritmo geral de aprendizado. Considere mínimos quadrados com a matriz de projeto $\mathbf{X}$, cujas linhas são $\mathbf{x}^{(i)\top}$. Seja $\mathbf{A} = \mathbf{X}^\top\mathbf{X}$ e suponha que ela permaneça invertível quando qualquer linha de $\mathbf{X}$ é removida. Sejam $\hat{y}^{(i)}$ a previsão em $\mathbf{x}^{(i)}$ do ajuste em todos os $n$ exemplos, $\hat{y}^{(-i)}$ a previsão em $\mathbf{x}^{(i)}$ do ajuste que omite o exemplo $i$ e $h_i = \mathbf{x}^{(i)\top}\mathbf{A}^{-1}\mathbf{x}^{(i)}$. Use a identidade de Sherman–Morrison (:numref:`sec_mdl-linear-maps`)

   $$(\mathbf{A} - \mathbf{u}\mathbf{u}^\top)^{-1} = \mathbf{A}^{-1} + \frac{\mathbf{A}^{-1}\mathbf{u}\mathbf{u}^\top\mathbf{A}^{-1}}{1 - \mathbf{u}^\top\mathbf{A}^{-1}\mathbf{u}}$$

   com $\mathbf{u} = \mathbf{x}^{(i)}$ para mostrar que

   $$y^{(i)} - \hat{y}^{(-i)} = \frac{y^{(i)} - \hat{y}^{(i)}}{1 - h_i}.$$

   Indique quanto custa então a validação cruzada *leave-one-out* em mínimos quadrados em comparação com um único ajuste.
   :exlabel:`ex_generalization-leave-one-out-shortcut`

<!--en:28d26529-->
[Discussões](https://d2l.discourse.group/t/96)

<!--en:23a46fe2-->
[Discussões](https://d2l.discourse.group/t/97)

<!--en:95269eaa-->
[Discussões](https://d2l.discourse.group/t/234)

<!--en:05accb8d-->
[Discussões](https://d2l.discourse.group/t/17978)

<!--en:f767027c-->
Generalização, Viés–Variância e Seleção de Modelos<br>
**risco empírico vs. populacional · subajuste e sobreajuste · decomposição viés–variância · validação cruzada**

<!--en:a80eaca0-->
::: {.slide title="Memorizando Amostras vs. Aprendendo Padrões Populacionais"}

<!--en:a3151f50-->
[O Problema Central do Aprendizado Supervisionado]{.kicker}

<!--en:c5ee794c-->
Ajustar 20 pesos polinomiais a 20 pontos ruidosos de uma curva cúbica leva a perda de treinamento a zero enquanto falha de forma catastrófica em novas entradas:

<!--en:56b52286-->
- **Grau 1 (esquerda — subajuste):** rígido demais para curvar; erra tanto os pontos quanto a curva verdadeira.

<!--en:6e1b0671-->
- **Grau 3 (centro — equilibrado):** coincide com a família cúbica e acompanha a curva verdadeira tracejada.

<!--en:e4f6d8c4-->
- **Grau 19 (direita — sobreajuste):** $20$ parâmetros passam exatamente pelos $20$ pontos ruidosos, oscilando violentamente entre eles.

<!--en:08a2e3c6-->
::: {.slide title="Risco Empírico (Erro de Treinamento) vs. Risco Populacional"}

<!--en:0db3be39-->
[Fundamentos Estatísticos]{.kicker}

<!--en:ecd5e67a-->
- **Risco empírico ($R_{\textrm{emp}}[f]$):** perda média nos $n$ exemplos de treinamento $\mathcal{D}$; minimizado durante o treinamento.

<!--en:0a0d1324-->
- **Risco populacional ($R[f]$):** perda esperada em exemplos inéditos sorteados de $P(\mathbf{x}, y)$; governa o desempenho em produção.

<!--en:0bef1c71-->
- **Lacuna de generalização ($R[\hat{f}] - R_{\textrm{emp}}[\hat{f}]$):** mede o quanto $\hat{f}$ se sai pior em dados novos do que em $\mathcal{D}$.

<!--en:2873800f-->
::: {.slide title="Por Que o Erro de Treinamento Tem Viés Otimista para Baixo"}

<!--en:8b8cb0a6-->
[O Otimismo da Minimização do Risco Empírico]{.kicker}

<!--en:06a07257-->
- **Viés de seleção da otimização:** como $\hat{f}$ é escolhido para minimizar a perda *em $\mathcal{D}$*, cada parâmetro ajustado absorve $\sigma^2/n$ do ruído de treinamento.

<!--en:b05015f8-->
- **Interpolação exata em $p = n = 20$:** o MSE esperado de treinamento se anula ($\sigma^2(1 - 20/20) = 0$) mesmo ao ajustar puro ruído.

<!--en:55125c69-->
::: {.slide title="Regressão Polinomial: Ajuste Linear sobre Monômios"}

<!--en:fc98be7a-->
[Benchmark com Capacidade Controlada]{.kicker}

<!--en:96923815-->
- **Linear nos pesos $\mathbf{w}$:** mapear $x \in [-1, 1]$ em $[1, x, x^2, \ldots, x^d]$ transforma o ajuste polinomial de grau $d$ em mínimos quadrados lineares $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w}$ sobre $n = 20$ pontos de $f^*(x) = 5 + 1.2x - 3.4x^2 + 5.6x^3$ ($\sigma = 0.1$).

<!--en:af1359d9-->
::: {.slide title="Graus 1, 3 e 19: Erros e Explosão dos Pesos"}

<!--en:d089375c-->
[Diagnóstico Quantitativo]{.kicker}

<!--en:8606e48a-->
- **Por que os pesos explodem no grau 19:** potências altas como $x^{17}$ e $x^{19}$ são quase colineares em $[-1, 1]$, de modo que os mínimos quadrados cancelam coeficientes alternados gigantescos ($|\hat{w}_j| > 10^6$) para interpolar os 20 pontos.

<!--en:557b6dcf-->
::: {.slide title="A Curva em U do Erro de Teste ao Longo dos Graus 1 a 19"}

<!--en:9cdfe102-->
[Trajetória de Treinamento vs. Generalização]{.kicker}

<!--en:4ea7dcf9-->
Varrer o grau polinomial $d$ de $1$ a $19$ contrasta a queda monotônica do erro de treinamento com a trajetória em formato de U do erro de teste:

<!--en:3fa20c0f-->
- **Erro de treinamento monotônico:** como o grau $d+1$ contém estritamente o grau $d$ (basta tomar $w_{d+1} = 0$), adicionar monômios *jamais* pode aumentar o erro de treinamento de mínimos quadrados.

<!--en:d07b767c-->
- **Ponto ideal do erro de teste ($d = 3$):** o MSE de teste cai duas ordens de grandeza de $d = 1$ para $d = 3$ e depois sobe sem parar conforme parâmetros extras ajustam ruído.

<!--en:c839f5b2-->
- **Regra de diagnóstico:** erro de treinamento alto indica **subajuste**; erro de treinamento baixo combinado a uma grande lacuna de generalização indica **sobreajuste**.

<!--en:4a8bec10-->
::: {.slide title="A Decomposição Viés–Variância do Erro de Teste Esperado"}

<!--en:e0f68c0c-->
[Decomposição Teórica]{.kicker}

<!--en:d4eefabf-->
- **Viés ao quadrado:** erro sistemático de aproximação da família de modelos mesmo com dados infinitos (domina em modelos rígidos $d = 1, 2$).

<!--en:1ba9fa50-->
- **Variância e ruído $\sigma^2$:** sensibilidade de $\hat{f}_{\mathcal{D}}$ ao ruído aleatório da amostra de treinamento (domina em modelos flexíveis $d \gg 3$), acima do piso irredutível $\sigma^2$.

<!--en:0a3b1f63-->
::: {.slide title="Viés² e Variância Empíricos ao Longo dos Graus Polinomiais"}

<!--en:e27703c7-->
[Medindo a Decomposição]{.kicker}

<!--en:6990fe85-->
Sorteando novamente o ruído de treinamento dos 20 pontos $200$ vezes com entradas fixas, calculamos $\textrm{bias}^2$ (a partir do ajuste médio sem ruído) e $\textrm{variance}$ (a partir da dispersão entre os 200 ajustes) em cada grau:

<!--en:33ffb342-->
- **O viés ao quadrado colapsa em $d = 3$:** é enorme em $d = 1, 2$ (em que retas e parábolas não conseguem reproduzir uma cúbica) e cai a zero para todo $d \geq 3$, pois toda família $d \geq 3$ contém $f^*(x)$.

<!--en:d9dd2c86-->
- **A variância cresce monotonicamente:** escala como $\approx \sigma^2 (d + 1) / n$ em graus baixos antes de explodir conforme a matriz de Vandermonde se torna quase singular perto de $d = 19$.

<!--en:e9f91d15-->
- **Contrapartida ótima:** a soma $\textrm{bias}^2 + \textrm{variance} + \sigma^2$ atinge seu mínimo em $d = 3$.

<!--en:6d170059-->
::: {.slide title="Complexidade do Modelo e a Curva Clássica de Capacidade"}

<!--en:7c95bcd5-->
[Compromisso entre Viés e Variância]{.kicker}

<!--en:c22b41aa-->
Nas famílias clássicas de modelos paramétricos, aumentar a capacidade desloca o erro do viés para a variância:

<!--en:4c00590a-->
- **À esquerda do ótimo (subajuste):** a capacidade do modelo é baixa demais; o viés elevado mantém altos tanto o risco de treinamento quanto o risco populacional.

<!--en:7f907292-->
- **À direita do ótimo (sobreajuste):** a capacidade supera a informação contida em $n$ exemplos; o erro de treinamento cai abaixo do piso de ruído $\sigma^2$ enquanto a variância eleva o risco de teste.

<!--en:624a6044-->
- **Norma dos pesos como capacidade contínua:** mesmo no grau 19, funções com coeficientes pequenos $\|\mathbf{w}\|_2$ não conseguem oscilar violentamente — o que motiva o decaimento de pesos da próxima seção.

<!--en:4096a239-->
::: {.slide title="Escala dos Dados: Mais Dados Curam Variância, Nunca Viés"}

<!--en:9c5b6a25-->
[Complexidade Amostral]{.kicker}

<!--en:12a23c24-->
- **A variância decai como $O(p / n)$:** ampliar $n$ de $20$ para $1{,}000$ traz o MSE de teste do grau 19 diretamente para o piso $\sigma^2 = 0.01$, ao passo que a reta subajustada de grau 1 continua travada perto de $2$.

<!--en:eb53ea68-->
::: {.slide title="Seleção Criteriosa de Modelos: A Divisão Tripla dos Dados"}

<!--en:87009fb6-->
[Evitando Vazamento do Conjunto de Teste]{.kicker}

<!--en:debdfbc8-->
- **Nunca selecione pelo erro de treinamento:** o erro de treinamento favorece sempre o modelo mais complexo e propenso à memorização ($d = 19$).

<!--en:12ce1a69-->
- **Nunca ajuste hiperparâmetros no conjunto de teste:** consultar repetidamente o conjunto de teste ajusta hiperparâmetros ao ruído do próprio teste.

<!--en:0b6b670c-->
- **Partição em três partes:** ajuste $(\mathbf{w}, b)$ na **divisão de treinamento**, selecione hiperparâmetros $(d, \eta, \lambda)$ na **divisão de validação** e avalie o vencedor **uma única vez** na **divisão de teste**.

<!--en:ff85cd75-->
::: {.slide title="Validação Cruzada em K Partições Quando os Dados São Escassos"}

<!--en:2d8e0a6f-->
[Validação Eficiente em Amostras]{.kicker}

<!--en:ac7601b1-->
Quando o total de dados é escasso ($n = 20$), separar uma divisão fixa de validação desperdiça exemplos preciosos de treinamento. A **validação cruzada em $K$ partições** divide os $n$ exemplos em $K$ partições iguais:

<!--en:30ab67d3-->
- **Alterne a partição retida:** na rodada $k \in \{1, \ldots, K\}$, treine do zero em $K - 1$ partições ($\frac{K-1}{K}n$ exemplos) e valide na partição retida $k$; tire a média das $K$ pontuações de validação.

<!--en:2512e619-->
- **Reajuste o vencedor:** uma vez escolhido o melhor hiperparâmetro $d^*$, retreine o modelo final em todos os $n$ exemplos.

<!--en:c6067596-->
- **Escolhendo $K$ ($5$ ou $10$ vs. $K = n$):** um $K$ menor treina com menos exemplos por partição (leve viés pessimista); *leave-one-out* ($K = n$) é quase não viesado, mas exige $n$ ajustes em um algoritmo geral (apenas um em mínimos quadrados).

<!--en:f204b35d-->
::: {.slide title="Selecionando o Grau via Validação Cruzada em 5 Partições"}

<!--en:9cdd0844-->
[Validação Cruzada em Código]{.kicker}

<!--en:9844a1b9-->
Usando estritamente os $n = 20$ exemplos de treinamento ($K = 5$, de modo que cada partição treina em $16$ pontos e valida em $4$), a validação cruzada em 5 partições localiza o mínimo da curva do erro de teste sem jamais ver o conjunto de teste:

<!--en:8eebeba5-->
- **Seleção precisa de modelo:** a validação cruzada escolhe de forma consistente o grau $3$ (ou um grau vizinho cujo MSE de teste difere por uma fração mínima do ótimo).

<!--en:044aed6b-->
- **Por que a validação cruzada pode subir antes em graus altos:** cada partição treina em $16$ pontos em vez de $20$, de modo que o grau $15$ já interpola a partição e explode em pontos retidos na fronteira.

<!--en:9c510e18-->
::: {.slide title="Teste de Conceitos: Lacunas de Risco, Tamanho Amostral e Custo da Validação Cruzada"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:68409f50-->
Aplique os princípios de generalização e seleção de modelos a estes três problemas:

<!--en:4cf64398-->
1. **Significância estatística de uma lacuna:** um modelo obtém perda de treinamento $0.020$ e perda de validação $0.030$ em $n' = 400$ exemplos retidos, em que a perda por exemplo tem desvio padrão $\sigma_l = 0.04$. Essa diferença de $0.010$ poderia ser uma flutuação aleatória do conjunto de validação?

<!--en:4ae045cc-->
2. **Quando coletar mais dados:** o Modelo A tem erro de treinamento $1.9$ e erro de validação $2.0$. O Modelo B tem erro de treinamento $10^{-14}$ e erro de validação $10^4$. Para qual modelo coletar $10\times$ mais exemplos de treinamento melhorará o desempenho de validação?

<!--en:a221614a-->
3. **Atalho do leave-one-out:** a validação cruzada *leave-one-out* ingênua sobre $19$ graus polinomiais em $n = 20$ pontos exige $19 \times 20 = 380$ ajustes. Com a identidade $y^{(i)} - \hat{y}^{(-i)} = (y^{(i)} - \hat{y}^{(i)}) / (1 - H_{ii})$, $\mathbf{H} = \mathbf{X}(\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top$, quantos ajustes são necessários?

<!--en:557b98b6-->
**Respostas:**

<!--en:c66f09e5-->
1. O erro padrão é $\sigma_l / \sqrt{n'} = 0.04 / 20 = 0.002$, logo a lacuna de $0.010$ equivale a $5$ erros padrão: trata-se de uma lacuna genuína.

<!--en:a866d94e-->
2. **Modelo B** (sobreajuste, variância alta; mais dados reduzem drasticamente a variância). O Modelo A sofre subajuste (viés alto): mais dados o mantêm perto de $2.0$, portanto ele precisa de uma classe de modelos mais expressiva.

<!--en:cef60fdd-->
3. Apenas **$19$ ajustes** (um por grau): os resíduos de um único ajuste e a diagonal $H_{ii}$ fornecem os resíduos *leave-one-out* exatos em aritmética $O(n)$.

<!--en:ba43a2dd-->
::: {.slide title="Resumo e Principais Conclusões"}

<!--en:d018528e-->
[Resumo]{.kicker}

<!--en:e2056880-->
| Conceito / fenômeno | Expressão matemática | Escalonamento / comportamento | Ação prática / solução |

<!--en:5bb08370-->
| **Risco empírico vs. verdadeiro** | $R_{\textrm{emp}}[f] = \frac{1}{n}\sum_i l_i$ vs. $R[f] = \mathbb{E}[l]$ | $\mathbb{E}[R_{\textrm{emp}}] = \sigma^2(1 - p/n) < \mathbb{E}[R]$ | Nunca avalie nem selecione modelos pelo erro de treinamento |

<!--en:918aa186-->
| **Subajuste (viés alto)** | $\textrm{bias}^2(x) = (\bar{f}(x) - f^*(x))^2 \gg \sigma^2$ | Erros de treinamento e validação ambos altos ($d=1$) | Aumente a capacidade do modelo / adicione características (mais dados não ajudam) |

<!--en:ccb0de51-->
| **Sobreajuste (variância alta)** | $\operatorname{Var}(\hat{f}_{\mathcal{D}}(x)) \approx \sigma^2 p / n \gg \sigma^2$ | Erro de treinamento $\to 0$, erro de val. explode ($d=19$) | Adicione dados de treinamento ($n \uparrow$), reduza $p$ ou aplique decaimento de pesos (§{sec_weight_decay}) |

<!--en:d7bdba68-->
| **Identidade viés–variância** | $\mathbb{E}[(y - \hat{f}(x))^2] = \textrm{bias}^2 + \operatorname{Var} + \sigma^2$ | Risco de teste em U minimizado em um $d^*$ intermediário | Equilibre a capacidade de aproximação com o tamanho amostral $n$ |

<!--en:4ad79e5a-->
| **Validação e validação cruzada em $K$ partições** | Perda média sobre $K$ partições retidas $\mathcal{D}_k$ | Treina em $\frac{K-1}{K}n$ pontos por partição ($K=5$ ou $10$) | Ajuste todos os hiperparâmetros por validação/validação cruzada; acesse o conjunto de teste apenas uma vez |
