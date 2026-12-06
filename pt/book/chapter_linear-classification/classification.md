<!--en:7cc9ced7-->
# Medindo Classificadores

<!--en:121a3d5c-->
Nosso modelo de regressão softmax no Fashion-MNIST classifica corretamente cerca de $83\%$ das imagens de validação. Maior acurácia significa sempre um classificador melhor? Apenas quando todas as classes têm a mesma importância e cada tipo de erro acarreta exatamente o mesmo custo. Em implantações reais, três condições corriqueiras quebram essa simetria:

<!--en:7a43f517-->
1. **Desbalanceamento de classes:** quando a classe positiva de interesse é rara (digamos, $1\%$ dos pacientes têm uma doença ou $0.1\%$ das transações são fraudulentas), um classificador inútil que sempre prevê a classe majoritária alcança $99\%$ ou $99.9\%$ de acurácia sem detectar nenhum caso positivo.

<!--en:d8351fee-->
2. **Custos de erro assimétricos:** deixar passar uma doença potencialmente fatal (um falso negativo) é imensamente mais custoso do que solicitar um exame complementar (um falso positivo).

<!--en:a8597bfb-->
3. **Decisões guiadas por probabilidades:** regras de decisão subsequentes atuam diretamente sobre as probabilidades numéricas previstas $\hat{\mathbf{y}}$, que só são confiáveis se o classificador estiver *calibrado*.

<!--en:14a27c94-->
Nesta seção, desenvolvemos as métricas e os diagnósticos para essas três situações: *precisão* e *revocação*, *limiares de decisão sensíveis ao custo*, *diagramas de confiabilidade* e *erro de calibração esperado* (ECE), além de *escalonamento por temperatura* pós-hoc.

<!--en:a1da9ee3-->
## Os Limites da Acurácia

<!--en:417aa5c5-->
### Desbalanceamento de Classes

<!--en:2bd57e26-->
Suponha que façamos a triagem de $100{,}000$ pessoas para uma doença com prevalência de $1\%$ ($1{,}000$ doentes e $99{,}000$ saudáveis). Uma regra trivial que ignora todo resultado de exame e sempre prevê *saudável* atinge $99\%$ de acurácia sem detectar um único paciente doente. Compare-a agora com um teste real de triagem que detecta $90\%$ dos pacientes doentes enquanto sinaliza falsamente $5\%$ dos saudáveis:

<!--en:a1277acc-->
| | doente (positivo) | saudável (negativo) |

<!--en:604bf2a8-->
| **previsto doente** | $900$ (TP) | $4{,}950$ (FP) |

<!--en:1ec73e35-->
| **previsto saudável** | $100$ (FN) | $94{,}050$ (TN) |

<!--en:5177f649-->
Nessa matriz de confusão binária $2 \times 2$, as quatro células são *verdadeiros positivos* ($\textrm{TP} = 900$), *falsos positivos* ($\textrm{FP} = 4{,}950$), *falsos negativos* ($\textrm{FN} = 100$) e *verdadeiros negativos* ($\textrm{TN} = 94{,}050$). Somar a diagonal fornece $94{,}950 / 100{,}000 = 95\%$ de acurácia, de modo que a acurácia bruta classifica a regra inútil “sempre saudável” ($99\%$) acima de um teste capaz de salvar vidas ($95\%$).

<!--en:e532ec36-->
Para avaliar especificamente o desempenho na classe positiva, combinamos duas razões: a *revocação* (ou *sensibilidade* / *taxa de verdadeiros positivos*), a fração de verdadeiros positivos capturados, e a *precisão* (ou *valor preditivo positivo*), a fração de alertas positivos que são realmente positivos:

<!--en:7295cc2f-->
Lendo a primeira coluna de cima para baixo, obtemos $\textrm{recall} = 900 / 1{,}000 = 0.90$ (contra $0$ para “sempre saudável”). Lendo a primeira linha da esquerda para a direita, obtemos $\textrm{precision} = 900 / 5{,}850 \approx 0.15$: apenas $15\%$ das pessoas sinalizadas estão de fato doentes, porque os $5\%$ de alarmes falsos vindos da imensa maioria saudável ($4{,}950$) superam os $900$ verdadeiros positivos (o efeito do teorema de Bayes da :numref:`subsec_probability_hiv_app`). Em uma triagem clínica em duas etapas, $90\%$ de revocação com $15\%$ de precisão é o cenário ideal: o primeiro teste barato captura quase todos os pacientes doentes e encaminha apenas os $5{,}850$ pacientes sinalizados para um exame confirmatório definitivo.

<!--en:6e6fd21c-->
Vamos manter fixas a revocação intrínseca ($0.90$) e a taxa de alarmes falsos ($0.05$) do nosso teste enquanto varremos a prevalência da doença em $\{0.1\%, 1\%, 10\%, 50\%\}$:

<!--en:d197867b-->
Observe o que muda e o que permanece fixo: a revocação e a taxa de alarmes falsos são propriedades *exclusivas do classificador*, ao passo que a precisão depende fortemente da *prevalência populacional*.

<!--en:95def482-->
### Custos Assimétricos

<!--en:ba3b1ab3-->
Suponha que deixar passar um paciente doente custe $\kappa_{\textrm{FN}} = 100$, enquanto um alarme falso custe $\kappa_{\textrm{FP}} = 1$ (e decisões corretas custem $0$). Ponderada por essas penalidades, a regra “sempre saudável” incorre em um custo esperado de $100 \times 1{,}000 / 100{,}000 = 1.00$ por pessoa, ao passo que nosso teste de triagem custa $(100 \times 100 + 1 \times 4{,}950) / 100{,}000 \approx 0.15$ por pessoa, quase sete vezes menos.

<!--en:fb21cc52-->
De forma mais geral, se um classificador estima a probabilidade $p = P(\textrm{sick} \mid \mathbf{x})$ para um indivíduo, prever *saudável* tem custo esperado $p\,\kappa_{\textrm{FN}}$ e prever *doente* tem custo esperado $(1 - p)\,\kappa_{\textrm{FP}}$. Prever *doente* minimiza o custo esperado sempre que

<!--en:4be2540d-->
Custos iguais ($\kappa_{\textrm{FN}} = \kappa_{\textrm{FP}}$) recuperam o limiar familiar $1/2$ (classificação por argmax). Com $\kappa_{\textrm{FN}} = 100$ e $\kappa_{\textrm{FP}} = 1$, contudo, o limiar ótimo cai para $1/101 \approx 0.01$: mesmo um risco previsto de $2\%$ já justifica sinalizar o paciente. Reduzir o limiar eleva a revocação à custa da precisão (quando os custos não são especificados, costuma-se resumir a contrapartida pela média harmônica da precisão e da revocação, a *pontuação F1* $= 2\,\textrm{precision}\cdot\textrm{recall}/(\textrm{precision} + \textrm{recall})$, ou varrer todos os limiares por meio de curvas ROC e de precisão–revocação; veja os Exercícios :exref:`ex_classification-roc-curves` e :exref:`ex_classification-auc-ranking-probability`).

<!--en:fc7e81a1-->
## Calibração

<!--en:0901b61b-->
### Diagramas de Confiabilidade

<!--en:9a6aa76c-->
Regras de decisão sensíveis ao custo como a :eqref:`eq_cost-threshold` atuam diretamente sobre o valor numérico de $p$, o que significa que dependem de o classificador estar *calibrado*: entre todos os exemplos nos quais o classificador prevê confiança $\hat{p} \approx 0.80$, cerca de $80\%$ devem estar de fato corretos.

<!--en:7637c572-->
Em um problema com $q$ classes, verificamos a calibração da classe mais provável registrando a *confiança* $\hat{p}^{(i)} = \max_j \hat{y}^{(i)}_j$ e o indicador de acerto $c^{(i)} = \mathbf{1}(\operatorname{argmax}_j \hat{y}^{(i)}_j = y^{(i)})$ de cada previsão de validação, particionando os exemplos em faixas de confiança $[0, 0.1), [0.1, 0.2), \ldots, [0.9, 1.0]$ e comparando a confiança média $\bar{p}_b$ de cada faixa com sua acurácia empírica $a_b$. Traçar $a_b$ contra $\bar{p}_b$ produz um *diagrama de confiabilidade* (no qual um modelo perfeitamente calibrado repousa sobre a diagonal $a_b = \bar{p}_b$), e sua diferença média ponderada pelo número de amostras define o *erro de calibração esperado* (ECE):

<!--en:f2496eb4-->
Vamos treinar nosso modelo conciso `SoftmaxRegression` no Fashion-MNIST, coletar seus logits de validação `O` e seus rótulos `y`, e calcular suas estatísticas de confiabilidade por faixa, seu ECE e seu diagrama de confiabilidade:

<!--en:360c46ef-->
Para calcular a confiança de cada previsão, aplicamos o softmax numericamente deslocado (:numref:`sec_softmax_scratch`) aos logits no NumPy e tomamos a probabilidade máxima por linha.

<!--en:0fa013f2-->
Em seguida, `reliability(conf, correct, num_bins=10)` agrupa as previsões de validação em dez faixas de confiança de largura igual via `np.bincount`, retornando as contagens de amostras por faixa `n`, as confianças médias `mean_conf`, as acurácias empíricas `acc` e o `ece` ponderado pelas amostras:

<!--en:8dd1aa37-->
Filtrando para faixas bem povoadas com pelo menos $100$ previsões (`used = n >= 100`) a fim de que razões ruidosas de amostras pequenas não distorçam a curva, traçamos `acc[used]` contra `mean_conf[used]` ao lado da diagonal ideal $y = x$:

<!--en:568a4892-->
Em todas as faixas bem povoadas ($n_b \geq 100$), a acurácia empírica acompanha a confiança média dentro de oito pontos percentuais, ficando ligeiramente *acima* da diagonal (confiança média $\sim 81\%$ vs. acurácia $\sim 83\%$, resultando em um ECE abaixo de $0.03$). Diferentemente de redes profundas sobreparametrizadas, que com frequência se tornam severamente excessivas na confiança, a regressão softmax rasa no Fashion-MNIST já é bem calibrada (ligeiramente subconfiante).

<!--en:3b6a1d9b-->
### Escalonamento por Temperatura

<!--en:5d23e99b-->
Quando um diagrama de confiabilidade revela descalibração, o *escalonamento por temperatura* :cite:`Guo.Pleiss.Sun.Weinberger.2017` oferece uma correção pós-hoc de um único parâmetro: mantêm-se fixos os pesos treinados, dividem-se os logits por uma temperatura escalar $T > 0$ (:numref:`sec_softmax`) e ajusta-se $T$ para minimizar a entropia cruzada em uma divisão retida de validação. Como dividir por $T > 0$ preserva a ordenação dos logits, o escalonamento por temperatura jamais altera uma única previsão de classe nem muda a acurácia; ele apenas reescala a confiança ($T > 1$ atenua o excesso de confiança; $T < 1$ acentua a falta de confiança). Vamos ajustar $T$ na primeira metade do conjunto de validação do Fashion-MNIST e verificar o ECE na segunda metade:

<!--en:1fafa900-->
De modo coerente com nossa curva de confiabilidade ligeiramente subconfiante, a temperatura ajustada fica logo abaixo de $1$ ($T \approx 0.9$), deixando o já minúsculo ECE essencialmente inalterado.

<!--en:30ac03ff-->
## Resumo

<!--en:ac2f57c3-->
A acurácia bruta é uma medida de mérito adequada apenas quando as classes são balanceadas e todos os erros custam o mesmo. Quando exemplos positivos são raros, os verdadeiros negativos dominam a acurácia global, de modo que separamos a detecção positiva em *revocação* ($\textrm{TP}/(\textrm{TP}+\textrm{FN})$, uma propriedade intrínseca do classificador) e *precisão* ($\textrm{TP}/(\textrm{TP}+\textrm{FP})$, que escala com a prevalência populacional pelo teorema de Bayes). Quando falsos negativos e falsos positivos trazem custos desiguais $\kappa_{\textrm{FN}}$ e $\kappa_{\textrm{FP}}$, o custo esperado é minimizado ao prever positivo sempre que $p > \kappa_{\textrm{FP}}/(\kappa_{\textrm{FP}} + \kappa_{\textrm{FN}})$, regra que depende de as probabilidades previstas estarem calibradas. Diagramas de confiabilidade e o erro de calibração esperado auditam essa concordância, e ajustar uma única temperatura pós-hoc $T > 0$ em dados retidos reescala a confiança sem alterar a acurácia.

<!--en:2294243a-->
## Exercícios

<!--en:54de36c7-->
1. **Decisões ótimas e rejeição.** Em um problema multiclasse, seja $\kappa_{ij}$ o custo de prever a classe $i$ quando a classe verdadeira é $j$, e seja $p(j \mid x)$ a probabilidade da classe $j$ dada a entrada $x$.
    1. Escreva o custo esperado de prever $i$ em função dos custos e de $p(j \mid x)$, e enuncie a regra que seleciona o $i$ ótimo. Verifique que ela se reduz à :eqref:`eq_cost-threshold` para duas classes.
    1. Suponha que um palpite correto custe $0$ e um palpite errado custe $\lambda_s$, e permita que o classificador se *abstenha* em vez de arriscar, a um custo fixo $\lambda_r < \lambda_s$. Deduza o limiar sobre a probabilidade da classe mais provável acima do qual arriscar supera abster-se.
    1. No diagnóstico médico, encaminhar a um especialista é barato em relação a um erro diagnóstico, digamos $\lambda_r/\lambda_s = 0.05$. Calcule o limiar e indique o que o classificador deve fazer diante de uma previsão com confiança $0.9$. Em seguida, descreva um caso no qual informar a distribuição completa $p(y \mid x)$ serve melhor ao médico do que arriscar um rótulo ou abster-se.

    *Adaptado de Kevin Murphy, [Probabilistic Machine Learning: An Introduction](https://probml.github.io/pml-book/book1.html), Exercício 5.1.*

<!--en:172e14ac-->
1. **Perda ponderada por classe.** No exemplo de triagem da :numref:`subsec_beyond-accuracy`, deixar passar um paciente doente custa muito mais do que um alarme falso. Atribua a cada classe $j$ um peso $w_j > 0$ e treine $f$ na perda média ponderada por classe

   $$\frac{1}{n} \sum_{i=1}^n w_{y^{(i)}}\, l\big(f(\mathbf{x}^{(i)}), y^{(i)}\big),$$

   em que $l$ é a perda de entropia cruzada e $y^{(i)}$ é a classe do exemplo $i$, de modo que cada exemplo da classe $j$ conte $w_j$ vezes.
    1. Suponha que os exemplos de treinamento sejam sorteados com probabilidade a priori de classes $p(y)$ e densidades condicionais às classes $p(\mathbf{x} \mid y)$. Mostre que a perda esperada ponderada por classe é proporcional à perda esperada não ponderada sob a distribuição com as mesmas densidades condicionais às classes e probabilidade a priori de classes proporcional a $w_y\, p(y)$. Dê o nome da alteração nos dados de treinamento, em vez de na perda, que produz o mesmo efeito.
    1. Fixe uma entrada $\mathbf{x}$ com probabilidades de classe $p(j \mid \mathbf{x})$ e suponha que o modelo possa produzir qualquer distribuição $\hat{\mathbf{y}}$. Mostre que a perda ponderada esperada
       $$-\sum_j w_j\, p(j \mid \mathbf{x}) \log \hat{y}_j$$
       é minimizada por $\hat{y}_j \propto w_j\, p(j \mid \mathbf{x})$.
    1. Para as duas classes saudável e doente, encontre o limiar sobre $p(\textrm{sick} \mid \mathbf{x})$ acima do qual o $\arg\max$ desse $\hat{\mathbf{y}}$ é doente, e escolha os pesos para que o limiar coincida com o da :eqref:`eq_cost-threshold`. Explique por que escolher $w_\textrm{sick} > w_\textrm{healthy}$ eleva a revocação e o que isso faz com o número de falsos positivos.

<!--en:eacb1094-->
1. **Calibração e utilidade.** Um problema de dez classes tem o mesmo número de exemplos em todas as classes.
    1. Um classificador ignora sua entrada e produz a probabilidade $0.1$ para cada classe, desempatando ao acaso. Mostre que ele é calibrado e calcule sua acurácia.
    1. Outro classificador acerta em 95% dos exemplos e informa sempre confiança $1$. Desenhe seu diagrama de confiabilidade e calcule seu erro de calibração esperado.
    1. Explique por que calibração e acurácia medem coisas distintas e por que nenhuma das duas pode substituir a outra quando uma decisão usa o limiar da :eqref:`eq_cost-threshold`.

<!--en:c44b4167-->
1. [code] **Curvas ROC.** Um classificador binário que produz uma pontuação $s \in (0, 1)$ para a classe positiva pode usar qualquer limiar $\tau \in [0, 1]$, e não apenas $\frac{1}{2}$: preveja positivo sempre que $s > \tau$. A curva *característica de operação do receptor* (ROC) traça a taxa de verdadeiros positivos (revocação) contra a taxa de falsos positivos $\textrm{FP}/(\textrm{FP}+\textrm{TN})$ conforme $\tau$ varre de $1$ até $0$. Simule $1000$ exemplos positivos e $1000$ negativos com pontuações $s = \sigma(z)$, em que $\sigma(z) = 1/(1 + \exp(-z))$ é a sigmoide, $z \sim \mathcal{N}(\mu, 1)$ para os positivos e $z \sim \mathcal{N}(0, 1)$ para os negativos.
    1. Calcule e trace a curva ROC para $\mu \in \{0, 1, 2\}$, indicando quais pontos do gráfico os extremos $\tau = 1$ e $\tau = 0$ fornecem.
    1. Mostre que um classificador cujas pontuações são independentes dos rótulos percorre a diagonal em valor esperado.
    1. Para $\mu = 2$, trace a *curva de precisão–revocação*, precisão contra revocação conforme $\tau$ varia, uma vez com números iguais de positivos e negativos e outra com positivos compondo 1% dos exemplos (mantenha 1000 negativos e sorteie 10 positivos, ou repondere). Explique por que a curva ROC não muda com a prevalência enquanto a curva de precisão–revocação cai, e qual das duas descreve melhor o teste de triagem desta seção.
   :exlabel:`ex_classification-roc-curves`

<!--en:12f1181f-->
1. [code] **AUC como probabilidade de ranqueamento.** ● Este problema usa as curvas ROC e as pontuações simuladas do Exercício :exref:`ex_classification-roc-curves`.
    1. Mostre que, quando não há empates entre pontuações, a área sob a curva ROC é igual à probabilidade de um exemplo positivo escolhido aleatoriamente receber uma pontuação maior do que um exemplo negativo escolhido aleatoriamente, o que faz dela um resumo livre de limiar da qualidade do ranqueamento.
    1. Calcule essa probabilidade em forma fechada para as pontuações simuladas e compare-a com a área trapezoidal sob cada uma das curvas.
    1. Aplique a curva ROC e a AUC à regressão softmax treinada sobre as imagens de validação de duas classes $a$ e $b$, tomando $a$ como classe positiva e a pontuação $s = \sigma(o_a - o_b)$, a sigmoide da diferença entre os dois logits: tênis versus sandália, e camisa versus camiseta. Compare a ordenação das duas AUCs com os elementos da matriz de confusão $\mathbf{C}$ da :numref:`sec_softmax_scratch` para os mesmos pares, e explique por que os dois diagnósticos não precisam concordar.
   :exlabel:`ex_classification-auc-ranking-probability`

<!--en:a409f106-->
1. [code] **Escalonamento por temperatura.** O texto ajusta $T$ na primeira metade das imagens de validação.
    1. Desenhe os diagramas de confiabilidade da segunda metade antes e depois do escalonamento e mostre que a acurácia não muda.
    1. Ajuste $T$ nas imagens de treinamento em vez disso e compare-o com o $T$ do texto. Explique por que o ajuste deve usar dados nos quais o modelo não foi treinado.
    1. Calcule o erro de calibração esperado do modelo sem escalonamento com 5, 10 e 20 faixas. Quanto esse valor depende da escolha das faixas?

<!--en:9e600c28-->
[Discussões](https://d2l.discourse.group/t/6808)

<!--en:a3a9a641-->
[Discussões](https://d2l.discourse.group/t/6809)

<!--en:b6d8a399-->
[Discussões](https://d2l.discourse.group/t/6810)

<!--en:9edc49e3-->
[Discussões](https://d2l.discourse.group/t/17981)

<!--en:e439b3a5-->
Medindo Classificadores: Precisão, Revocação, Custos e Calibração<br>**desbalanceamento de classes · revocação e precisão · efeito da prevalência de Bayes · limiares sensíveis ao custo · diagramas de confiabilidade · ECE · escalonamento por temperatura**

<!--en:c21a7ab4-->
::: {.slide title="Quando Maior Acurácia Significa um Pior Classificador"}

<!--en:62a3c34a-->
[Os Limites da Acurácia Bruta]{.kicker}

<!--en:2dc8e637-->
Nosso classificador no Fashion-MNIST atingiu $\sim 83\%$ de acurácia em $10$ classes balanceadas nas quais todo erro custa o mesmo. Três condições quebram essa simetria:

<!--en:7f2be955-->
- **Forte desbalanceamento de classes:** com $1\%$ de prevalência da doença, prever sempre *saudável* marca $99\%$ de acurácia detectando **zero** casos positivos.

<!--en:b5c7af0a-->
- **Custos de erro assimétricos:** deixar passar uma doença ($\mathrm{FN}$) custa muito mais do que pedir um exame confirmatório ($\mathrm{FP}$).

<!--en:f5adff1c-->
- **Decisões guiadas por probabilidades:** regras de limiar atuam diretamente sobre $\hat{p} = P(y \mid \mathbf{x})$, exigindo que as confianças previstas correspondam à acurácia empírica (*calibração*).

<!--en:66b01190-->
::: {.slide title="A Matriz de Confusão Binária com Desbalanceamento de Classes"}

<!--en:4b57af78-->
[Referência com 1% de Prevalência da Doença]{.kicker}

<!--en:38dd4b89-->
Triando $100{,}000$ pessoas a $1\%$ de prevalência ($1{,}000$ doentes, $99{,}000$ saudáveis) com um teste que detecta $90\%$ dos doentes ($\mathrm{TP}=900, \mathrm{FN}=100$) e sinaliza falsamente $5\%$ dos saudáveis ($\mathrm{FP}=4{,}950, \mathrm{TN}=94{,}050$):

<!--en:90f3dd51-->
- **O paradoxo da acurácia:** somar a diagonal fornece $(900 + 94{,}050) / 100{,}000 = 94.95\%$ de acurácia, de modo que a acurácia bruta coloca a regra inútil *“sempre saudável”* ($99.0\%$) à frente de um teste que captura $90\%$ dos pacientes doentes.

<!--en:2a0dba2f-->
- **Por que a acurácia falha:** os verdadeiros negativos ($\mathrm{TN} = 94{,}050$) dominam o denominador enquanto os $1{,}000$ pacientes doentes contribuem com no máximo $1\%$.

<!--en:8780283e-->
::: {.slide title="Isolando a Detecção Positiva: Revocação e Precisão"}

<!--en:c641e01c-->
[Razões por Coluna vs. por Linha]{.kicker}

<!--en:5c68dd5e-->
Para avaliar a detecção positiva sem ser dominado por $\mathrm{TN}$, combinamos duas razões complementares:

<!--en:7da917ce-->
- **Revocação ($900/1{,}000 = 0.90$):** fração de pacientes realmente doentes capturados (vs. $0.00$ para *“sempre saudável”*).

<!--en:67d72881-->
- **Precisão ($900/5{,}850 \approx 0.154$):** fração de alertas positivos realmente doentes — encaminhando apenas $5.85\%$ da população ao teste confirmatório.

<!--en:af5f1a62-->
::: {.slide title="Como a Precisão Escala com a Prevalência Populacional"}

<!--en:333579bb-->
[O Teorema de Bayes na Avaliação de Classificadores]{.kicker}

<!--en:7f7cf0ff-->
Mantendo fixas a revocação intrínseca ($0.90$) e a taxa de alarmes falsos ($\mathrm{FPR} = 0.05$) ao varrer a prevalência da doença $\pi = P(\text{sick})$:

<!--en:59c56994-->
::: {.slide title="A Precisão Depende da Prevalência pela Regra de Bayes"}

<!--en:333579bb-2-->
[O Teorema de Bayes na Avaliação de Classificadores]{.kicker}

<!--en:0450a6a6-->
- **Intrínseca vs. dependente da prevalência:** revocação e $\mathrm{FPR}$ pertencem *apenas ao classificador*, enquanto a precisão
  $$P(\text{sick} \mid \text{flagged}) = \frac{\text{recall}\cdot\pi}{\text{recall}\cdot\pi + \mathrm{FPR}\cdot(1-\pi)}$$
  escala com a prevalência populacional $\pi$ pela regra de Bayes.

<!--en:85831bb4-->
::: {.slide title="Custos de Erro Assimétricos e Risco Esperado"}

<!--en:cb88d5b6-->
[Avaliação Sensível ao Custo]{.kicker}

<!--en:3a866b7c-->
Quando falsos negativos e falsos positivos trazem penalidades desiguais $\kappa_{\mathrm{FN}}$ e $\kappa_{\mathrm{FP}}$, avaliamos classificadores pelo **custo esperado por pessoa**:

<!--en:35b887c3-->
- **Comparação numérica ($\kappa_{\mathrm{FN}} = 100,\; \kappa_{\mathrm{FP}} = 1$):**
  - *“Sempre saudável”* ($\mathrm{FN} = 1{,}000,\; \mathrm{FP} = 0$): custa $1.00$ por pessoa.
  - *Teste de triagem* ($\mathrm{FN} = 100,\; \mathrm{FP} = 4{,}950$): custa $0.1495$ por pessoa, **custo $6.7\times$ menor** apesar de $4$ pontos a menos de acurácia.

<!--en:8e1b91e4-->
::: {.slide title="Deduzindo o Limiar de Decisão Ótimo de Bayes"}

<!--en:076d49bb-->
[De Probabilidades a Ações Ótimas]{.kicker}

<!--en:bbbca929-->
Dada uma probabilidade calibrada $p = P(\text{sick} \mid \mathbf{x})$, prever *saudável* custa $p\,\kappa_{\mathrm{FN}}$ em valor esperado, enquanto prever *doente* custa $(1 - p)\,\kappa_{\mathrm{FP}}$:

<!--en:ea54bb2a-->
- **Custos iguais ($\kappa_{\mathrm{FN}} = \kappa_{\mathrm{FP}}$):** recupera o limiar padrão $\tau^* = 1/2$ ($\operatorname{argmax}$).

<!--en:49482fe1-->
- **Razão de custos 100:1:** reduz o limiar para $\tau^* = 1/101 \approx 0.01$, de modo que até $2\%$ de risco previsto já justificam sinalizar.

<!--en:43f709e7-->
::: {.slide title="Contrapartidas do Limiar: Precisão, Revocação, F1 e ROC"}

<!--en:c13417d3-->
[Varrendo o Limiar de Decisão]{.kicker}

<!--en:e9f2b293-->
Variar o limiar de decisão $\tau \in [0, 1]$ contrapõe diretamente a revocação à precisão e aos alarmes falsos:

<!--en:591bc0a4-->
- **Reduzindo $\tau$ ($\tau \downarrow$):** **aumenta monotonicamente a revocação** ($\mathrm{TP} \uparrow$) enquanto **diminui a precisão** ($\mathrm{FP} \uparrow$).

<!--en:73bcfe64-->
- **Pontuação F1:** média harmônica $\mathrm{F1} = \frac{2\,\mathrm{precision}\cdot\mathrm{recall}}{\mathrm{precision} + \mathrm{recall}}$, que é pequena sempre que a precisão ou a revocação for pequena.

<!--en:1f622393-->
- **Curvas livres de limiar:** **ROC** ($\mathrm{TPR}$ vs. $\mathrm{FPR}$, com $\mathrm{AUC}$ invariante à prevalência) e **Precisão–Revocação** (muito mais informativa com desbalanceamento de $1\%$).

<!--en:2c5195d4-->
::: {.slide title="O Que Significa um Classificador Estar Calibrado?"}

<!--en:6537ad3b-->
[Estimativas Confiáveis de Probabilidade]{.kicker}

<!--en:a4dd37e4-->
Para um classificador com $q$ classes, defina a **confiança** e o **acerto** de cada previsão:

<!--en:a9c4539b-->
- **Calibração da classe mais provável:** entre os exemplos nos quais o modelo informa confiança $\hat{p} \approx \alpha$, a acurácia empírica satisfaz $P(c = 1 \mid \hat{p} = \alpha) = \alpha$.

<!--en:35cce9da-->
- **Ortogonal à acurácia:** prever a distribuição uniforme $(0.1, \ldots, 0.1)$ em $10$ classes balanceadas é perfeitamente calibrado ($10\%$ de acurácia com confiança $0.10$), mas nada informativo.

<!--en:727e01a7-->
::: {.slide title="Faixas de Confiabilidade e Erro de Calibração Esperado (ECE)"}

<!--en:75da51a1-->
[Quantificando a Descalibração]{.kicker}

<!--en:562bb15b-->
Particione $[0, 1]$ em $B = 10$ faixas de confiança $I_b = [\frac{b-1}{B}, \frac{b}{B})$ e compare a confiança média $\bar{p}_b$ de cada faixa com a acurácia empírica $a_b$:

<!--en:5d769cde-->
- **Faixas inferiores vazias:** pelo princípio da casa dos pombos, $\max_j \hat{y}_j \ge 1/10$, de modo que a faixa $[0, 0.1)$ tem sempre $n_1 = 0$.

<!--en:7c3b4d31-->
::: {.slide title="Calculando Faixas de Confiabilidade e ECE"}

<!--en:75da51a1-2-->
[Quantificando a Descalibração]{.kicker}

<!--en:ab55c32d-->
::: {.slide title="Auditando a Calibração da Regressão Softmax"}

<!--en:9383ef3c-->
[Tabela de Confiabilidade por Faixa no Fashion-MNIST]{.kicker}

<!--en:59705f61-->
Calculando `reliability(conf, correct)` ao longo das $10{,}000$ previsões de validação do Fashion-MNIST:

<!--en:2eea5ac8-->
::: {.slide title="Lendo a Tabela de Confiabilidade por Faixa"}

<!--en:9383ef3c-2-->
[Tabela de Confiabilidade por Faixa no Fashion-MNIST]{.kicker}

<!--en:b33beed6-->
- **Interpretando as contagens por faixa:** ao longo das faixas de $[0.4, 0.5)$ até $[0.9, 1.0]$ (cerca de $97\%$ das previsões), a acurácia empírica acompanha a confiança média dentro de cerca de $6$ pontos percentuais, resultando em um $\mathrm{ECE} < 0.03$ global.

<!--en:13df292b-->
::: {.slide title="Visualizando o Diagrama de Confiabilidade"}

<!--en:3ba326c5-->
[Excesso de Confiança vs. Falta de Confiança]{.kicker}

<!--en:3dfc2f94-->
- **Diagrama de confiabilidade:** traça $a_b$ contra $\bar{p}_b$ para todas as faixas com $n_b \ge 100$.

<!--en:6b4db8e0-->
- **Referência diagonal ($a_b = \bar{p}_b$):** um classificador perfeitamente calibrado fica sobre a diagonal pontilhada.

<!--en:2a0712af-->
- **Acima vs. abaixo da diagonal:** pontos *acima* da diagonal indicam um modelo **subconfiante** ($a_b > \bar{p}_b$); pontos *abaixo* indicam um modelo **superconfiante** ($a_b < \bar{p}_b$).

<!--en:817f3cb1-->
- **Redes rasas vs. profundas:** nosso modelo linear fica ligeiramente acima da diagonal (confiança $\approx 81\%$ vs. acurácia $\approx 83\%$); redes profundas tipicamente ficam bem abaixo dela (exigindo $T > 1$).

<!--en:ed540d09-->
::: {.slide title="Recalibração Pós-Hoc com Escalonamento por Temperatura"}

<!--en:e1319a8c-->
[Correção Convexa de Calibração com Um Parâmetro]{.kicker}

<!--en:7caab417-->
O **escalonamento por temperatura** (Guo et al., 2017) congela os pesos treinados e ajusta um único escalar $T > 0$ em uma divisão retida de validação para minimizar a NLL de validação de $\mathrm{softmax}(\mathbf{o} / T)$.

<!--en:98a62738-->
- **Por que usar dados retidos e perda zero de acurácia:** ajustar $T$ em dados de validação reflete as margens de generalização e, como $T > 0$ preserva a ordenação dos logits, todas as previsões de classe e a acurácia global permanecem **100% inalteradas**.

<!--en:8c3d38a9-->
::: {.slide title="Ajustando a Temperatura em Dados Retidos"}

<!--en:e1319a8c-2-->
[Correção Convexa de Calibração com Um Parâmetro]{.kicker}

<!--en:65f6cbbe-->
::: {.slide title="Teste de Conceitos: Precisão de Triagem, Opção de Rejeição e ECE"}

<!--en:26a317d8-->
[Teste de Conceitos]{.kicker}

<!--en:fa8481cd-->
Resolva estes três problemas de diagnóstico e tomada de decisão:

<!--en:d6457292-->
1. **Teste de triagem mais limpo:** em nosso exemplo de doença com $1\%$ de prevalência ($1{,}000$ doentes, $99{,}000$ saudáveis), suponha que um teste aprimorado mantenha $90\%$ de revocação ($\mathrm{TP} = 900$) enquanto reduz os alarmes falsos nos saudáveis de $5\%$ para $1\%$. Quais são sua nova acurácia e sua nova precisão, e sua acurácia supera *“sempre saudável”* ($99.0\%$)?

<!--en:6d0eab8e-->
2. **Abstenção / encaminhamento a especialista (Exercício 1):** suponha que um diagnóstico correto custe $0$, um diagnóstico incorreto custe $\lambda_s = 100$ e encaminhar um caso incerto a um especialista humano custe $\lambda_r = 5$. Acima de qual confiança $\hat{p}$ na classe mais provável o classificador automatizado deve emitir um diagnóstico em vez de se abster?

<!--en:917f4e5b-->
3. **Mudança de temperatura:** se dividirmos todos os logits do nosso modelo ligeiramente subconfiante no Fashion-MNIST por $T = 2$, o que acontece com sua acurácia de validação e com seu ECE?

<!--en:3ce78fc4-->
**Respostas:** **(1)** $\mathrm{FP} = 0.01 \times 99{,}000 = 990$ e $\mathrm{TN} = 98{,}010$, resultando em acurácia $(900 + 98{,}010)/100{,}000 = 98.91\%$ (ainda abaixo de $99.0\%$), enquanto a precisão salta de $15.4\%$ para $900 / (900 + 990) \approx 47.6\%$. **(2)** O custo esperado de erro ao arriscar é $(1 - \hat{p})\lambda_s$; arriscar supera abster-se quando $(1 - \hat{p})\lambda_s < \lambda_r$ $\iff$ $\hat{p} > 1 - \lambda_r/\lambda_s = 1 - 5/100 = 0.95$. **(3)** A acurácia não muda (a ordem dos logits é preservada), enquanto $T = 2$ empurra as confianças ainda mais para baixo em direção a $0.10$, agravando a falta de confiança e aumentando o ECE.

<!--en:7ea8b25c-->
::: {.slide title="Resumo: Métricas, Decisões e Calibração"}

<!--en:27de615d-->
[Resumo da Seção]{.kicker}

<!--en:ff2d443b-->
| Diagnóstico / ferramenta | Definição matemática | O que resolve |

<!--en:542b9593-->
| **Revocação (sensibilidade / TPR)** | $\mathrm{TP} / (\mathrm{TP} + \mathrm{FN}) = P(\hat{y}=1 \mid y=1)$ | Fração de verdadeiros positivos capturados; invariante à prevalência das classes |

<!--en:049239ba-->
| **Precisão (PPV)** | $\mathrm{TP} / (\mathrm{TP} + \mathrm{FP}) = P(y=1 \mid \hat{y}=1)$ | Fração de alertas positivos que são verdadeiros; escala com a prevalência pela regra de Bayes |

<!--en:50b503c3-->
| **Limiar de custo de Bayes** | Prever positivo se e somente se $p > \frac{\kappa_{\mathrm{FP}}}{\kappa_{\mathrm{FP}} + \kappa_{\mathrm{FN}}}$ | Minimiza o custo assimétrico esperado ($\kappa_{\mathrm{FN}}=100, \kappa_{\mathrm{FP}}=1$ $\implies$ $\tau^* = 1/101$) |

<!--en:4a4c17d5-->
| **Diagrama de confiabilidade e ECE** | $\mathrm{ECE} = \sum_{b=1}^B \frac{n_b}{n}\big|a_b - \bar{p}_b\big|$ | Audita se a confiança prevista $\bar{p}_b$ corresponde à acurácia empírica $a_b$ por faixa |

<!--en:5abb9706-->
| **Escalonamento por temperatura** | $\hat{\mathbf{y}}(T) = \mathrm{softmax}(\mathbf{o}/T),\; T^* = \operatorname{argmin}_T \mathrm{NLL}_{\mathrm{val}}(T)$ | Recalibração pós-hoc convexa 1D em dados retidos; nunca altera a acurácia |
