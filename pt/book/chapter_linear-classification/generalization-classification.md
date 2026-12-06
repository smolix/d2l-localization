<!--en:fed8961a-->
# Generalização em Classificação

<!--en:903e50a8-->
Nosso classificador no Fashion-MNIST alcançou cerca de $83\%$ de acurácia em $10{,}000$ imagens de validação. Até que ponto podemos confiar nesse número como garantia de desempenho em peças futuras? Dois obstáculos fundamentais se interpõem no caminho:

<!--en:1f7578d1-->
1. **Incerteza de amostra finita e reúso do conjunto de teste:** mesmo um conjunto de teste inédito de $n = 10{,}000$ imagens é apenas uma amostra aleatória finita e, pior ainda, no desenvolvimento real consultamos repetidamente a mesma divisão de avaliação conforme comparamos modelos e ajustamos hiperparâmetros.

<!--en:7875c791-->
2. **Memorização vs. aprendizado:** em altas dimensões, nas quais toda imagem de treinamento é distinta, um memorizador por tabela de consulta atinge $100\%$ de acurácia no treinamento enquanto chuta ao acaso em toda imagem nova. Por que um erro de treinamento baixo em um classificador *linear* certifica baixo erro populacional quando o erro de treinamento nulo de um memorizador não certifica nada?

<!--en:81b11a8a-->
Enquanto a :numref:`sec_generalization_basics` introduziu qualitativamente o sobreajuste e as divisões de validação para regressão, esta seção torna a generalização quantitativa na classificação: deduzimos intervalos de confiança exatos e assintóticos para um conjunto de teste de tamanho $n$, quantificamos como o viés de seleção e o sobreajuste adaptativo inflam pontuações sob o reúso do conjunto de teste e introduzimos a *dimensão de Vapnik–Chervonenkis (VC)* e a *convergência uniforme* da teoria estatística do aprendizado.

<!--en:a222c2a2-->
## O Conjunto de Teste

<!--en:d30250f2-->
### Erro Empírico e Erro Populacional

<!--en:9610918a-->
Fixe um único classificador $f$ *antes* de sortear um conjunto de teste independente $\mathcal{D} = \{(\mathbf{x}^{(i)}, y^{(i)})\}_{i=1}^n$ i.i.d. da distribuição populacional $P(X, Y)$. Seu *erro empírico* em $\mathcal{D}$ e seu verdadeiro *erro populacional* são

<!--en:b4bbb134-->
Como $f$ foi fixado de antemão, cada indicador de erro $\mathbf{1}(f(\mathbf{x}^{(i)}) \neq y^{(i)})$ é um lançamento independente de moeda $\mathrm{Bernoulli}(\epsilon(f))$ com média $\epsilon(f)$ e variância $\epsilon(f)(1 - \epsilon(f)) \leq 1/4$. Portanto, o erro de teste $\epsilon_{\mathcal{D}}(f)$ é um estimador não enviesado ($\mathbb{E}[\epsilon_{\mathcal{D}}(f)] = \epsilon(f)$) com erro padrão

<!--en:7c00662d-->
Para o nosso classificador no Fashion-MNIST ($\epsilon(f) \approx 0.17$) em $n = 10{,}000$ imagens de teste, o erro padrão é $\sqrt{0.17 \times 0.83 / 10{,}000} \approx 0.0038$ ($0.38$ ponto percentual). Observe a lei de escalonamento em $1/\sqrt{n}$: reduzir pela metade a incerteza da medição exige *quatro vezes* mais exemplos de teste.

<!--en:160e6ce3-->
### Intervalos de Confiança e Desigualdade de Hoeffding

<!--en:1e53d7f2-->
Para converter o erro padrão em um intervalo de confiança de $95\%$ da forma $\epsilon_{\mathcal{D}}(f) \pm r$, dispomos de duas ferramentas:

<!--en:a91d8c3b-->
1. **Intervalo normal assintótico (Teorema Central do Limite):** para $n$ grande, $\epsilon_{\mathcal{D}}(f)$ é aproximadamente normal, caindo dentro de $1.96$ erro padrão de $\epsilon(f)$ com probabilidade $\approx 0.95$:
   $$P\left(|\epsilon_\mathcal{D}(f) - \epsilon(f)| \leq 1.96\sqrt{\frac{\epsilon(f)(1 - \epsilon(f))}{n}}\right) \approx 0.95.$$
   Em $\epsilon \approx 0.17$ e $n = 10{,}000$, o raio normal de $95\%$ é $1.96 \times 0.0038 \approx 0.007$ ($\pm 0.7$ ponto percentual); no pior caso ($\epsilon = 1/2$), garantir um raio de $95\%$ $\leq 0.01$ exige $n \geq (1.96 \times 0.5 / 0.01)^2 = 9{,}604$ exemplos. Essa é uma boa maneira de interpretar os conjuntos de teste de $10{,}000$ exemplos do MNIST, do Fashion-MNIST e do CIFAR-10: eles fixam a acurácia em cerca de um ponto percentual.

<!--en:2a25c91b-->
2. **Intervalo de Hoeffding para amostras finitas:** como a aproximação normal pode subcobrir severamente quando $\epsilon(f)$ está muito próximo de $0$ (situação em que um conjunto de teste pequeno pode observar zero erros e colapsar o raio normal por substituição para $0$), a *desigualdade de Hoeffding* :cite:`Hoeffding.1963` usa apenas o fato de que cada erro pertence a $[0, 1]$ para fornecer uma cota exata válida para todo $n$ e toda distribuição (:numref:`sec_mdl-concentration-generalization`):
   $$
   P\left(|\epsilon_\mathcal{D}(f) - \epsilon(f)| \geq t\right) \leq 2\exp\left(-2nt^2\right).
   $$
   :eqlabel:`eq_generalization-classification-hoeffding`
   Igualar o lado direito a $\delta = 0.05$ fornece o raio de Hoeffding de $95\%$, $r = \sqrt{\log(2/\delta)/(2n)}$ (exigindo $n \geq \log(40)/(2 \times 0.01^2) \approx 18{,}445$ exemplos para $r \leq 0.01$, cerca do dobro da prescrição normal: ambos supõem a variância de pior caso $1/4$, mas a cota exponencial de cauda de Hoeffding vale para todo $n$ e é mais frouxa do que o quantil normal exato).

<!--en:24b3b403-->
Vamos simular $10{,}000$ conjuntos de teste independentes em tamanhos $n \in [100, 10{,}000]$ para dois classificadores (um com $\epsilon = 0.17$ e outro com $\epsilon = 0.01$) e traçar a cobertura empírica de ambos os intervalos de $95\%$:

<!--en:67475f41-->
Em $\epsilon = 0.17$, o intervalo normal por substituição permanece próximo de $95\%$ de cobertura em todo $n$; em $\epsilon = 0.01$ e $n$ pequeno, o intervalo normal cai para $\sim 63\%$ de cobertura sempre que ocorrem conjuntos de teste sem erros, ao passo que o intervalo conservador de Hoeffding supera $95\%$ de cobertura em toda a faixa.

<!--en:1494224d-->
## Reúso do Conjunto de Teste

<!--en:dfe8084b-->
### Seleção Entre Muitos Classificadores

<!--en:ac3fb4b5-->
O que acontece quando avaliamos $k$ classificadores candidatos fixos $f_1, \ldots, f_k$ no *mesmo* conjunto de teste $\mathcal{D}$ e divulgamos o vencedor? Mesmo que todos os $k$ candidatos tenham sido fixados antes de $\mathcal{D}$ ser sorteado, escolher a maior pontuação seleciona justamente o candidato que teve mais sorte em $\mathcal{D}$. Aplicar a *cota da união* (a probabilidade de ocorrer ao menos um entre $k$ eventos ruins é no máximo a soma de suas probabilidades individuais) à :eqref:`eq_generalization-classification-hoeffding` fornece

<!--en:16125953-->
Igualar o lado direito a $\delta$ mostra que garantir precisão simultânea $1 - \delta$ em todos os $k$ modelos alarga o raio de confiança para $\sqrt{\log(2k/\delta)/(2n)}$. Note o crescimento benigno em $\sqrt{\log k}$: comparar $k = 1{,}000$ modelos fixos aumenta o raio apenas por um fator logarítmico; ainda assim, em $n = 1{,}000$ rótulos de teste gerados por cara ou coroa avaliados por $k = 10{,}000$ chutadores puramente aleatórios (cada um com acurácia verdadeira $0.50$), a acurácia de teste do chutador mais sortudo sobe continuamente ao longo de $0.5 + \sqrt{\log(k)/(2n)}$ até $\sim 0.56$:

<!--en:80071a3e-->
### Sobreajuste Adaptativo

<!--en:cd305990-->
O viés de seleção torna-se muito mais perigoso quando novos candidatos são escolhidos *adaptativamente* com base em pontuações anteriores no teste :cite:`Dwork.Feldman.Hardt.ea.2015`. Assim que o retorno do conjunto de teste orienta o projeto do modelo, os classificadores deixam de ser independentes de $\mathcal{D}$ e a cota da união da :eqref:`eq_generalization-classification-union` deixa de valer por completo. Seguindo :citet:`Blum.Hardt.2015`, veja o que acontece se tomarmos apenas os primeiros $1{,}000$ chutadores aleatórios acima, selecionarmos somente aqueles que por acaso pontuaram acima de $0.50$ no conjunto de teste e tomarmos seu voto majoritário em cada exemplo de teste:

<!--en:b29a84a8-->
Sem jamais ver um único rótulo individual de teste, usando apenas $1{,}000$ consultas escalares de acurácia, o voto majoritário de puros lançadores de moeda salta para $\sim 70\%$ de acurácia no teste, embora continue tendo $50\%$ de acurácia populacional em quaisquer dados novos. (De fato, $O(n)$ consultas bastam para reconstruir todos os rótulos de teste; veja o Exercício :exref:`ex_generalization-classification-leaking-test-set`.) É por isso que o ajuste de hiperparâmetros e a exploração de arquiteturas pertencem a uma divisão de validação (Exercício :exref:`ex_generalization-classification-validation-split`), reservando o conjunto de teste para uma única avaliação final.

<!--en:a894358c-->
Quanto dano uma década de reúso causou aos benchmarks padrão? Quando :citet:`Recht.Roelofs.Schmidt.ea.2019` coletaram novos conjuntos de teste para o CIFAR-10 e o ImageNet, as acurácias caíram de $3$ a $15$ pontos, mas o ranqueamento dos modelos mal se alterou. O pior caso acima é possível, porém o desenvolvimento habitual de modelos havia sobreajustado esses conjuntos de teste muito menos do que a teoria permite. A queda em si é mais bem explicada por uma pequena mudança na distribuição dos dados, tema da :numref:`sec_environment-and-distribution-shift`.

<!--en:ac5d0d9e-->
## Teoria Estatística do Aprendizado

<!--en:f8c39c74-->
### Convergência Uniforme

<!--en:10f0f195-->
Como garantir *a priori* que um classificador $f_{\mathcal{S}}$ selecionado de uma classe de hipóteses $\mathcal{F}$ pela minimização do erro de treinamento $\epsilon_{\mathcal{S}}(f)$ em um conjunto de treinamento $\mathcal{S}$ de tamanho $n$ generalizará para a população? Como o algoritmo escolhe $f_{\mathcal{S}} \in \mathcal{F}$ após inspecionar $\mathcal{S}$, precisamos que o erro de treinamento permaneça próximo do erro populacional *simultaneamente para toda $f \in \mathcal{F}$* (*convergência uniforme*). Se $\mathcal{F}$ é finita ($|\mathcal{F}| < \infty$), aplicar a cota da união da :eqref:`eq_generalization-classification-union` sobre todas as $k = |\mathcal{F}|$ hipóteses em $\mathcal{S}$ fornece, com probabilidade de pelo menos $1 - \delta$,

<!--en:6fc7ac3c-->
### A Dimensão VC e a Cota VC

<!--en:c98e15eb-->
Para famílias contínuas de parâmetros como os semiespaços lineares $f(\mathbf{x}) = \operatorname{sign}(\mathbf{w}^\top\mathbf{x} + b)$ em $\mathbb{R}^d$, temos $|\mathcal{F}| = \infty$, o que torna a :eqref:`eq_generalization-classification-finite` vácua. Contudo, :citet:`Vapnik.Chervonenkis.1971` observaram que, em qualquer conjunto finito de $n$ pontos, dois classificadores que produzem exatamente a mesma rotulagem binária $\pm 1$ são indistinguíveis em $\mathcal{S}$. Dizemos que $\mathcal{F}$ *fragmenta* um conjunto de $m$ pontos se funções em $\mathcal{F}$ conseguem realizar todas as $2^m$ rotulagens binárias possíveis desses $m$ pontos. A *dimensão de Vapnik–Chervonenkis (VC)* $v = \mathrm{VC}(\mathcal{F})$ é o tamanho do maior conjunto de pontos que $\mathcal{F}$ consegue fragmentar:

<!--en:05281bbc-->
- **Retas no plano ($\mathbb{R}^2$) têm dimensão VC $3$ (:numref:`fig_mdl-clf-shattering`):** quaisquer três pontos não colineares podem ser fragmentados de todas as $2^3 = 8$ maneiras por uma reta, ao passo que nenhum conjunto de quatro pontos em $\mathbb{R}^2$ pode ser fragmentado (separar vértices opostos de um quadrilátero convexo exige cruzar diagonais, e um semiplano que contenha os três vértices de um triângulo contém automaticamente qualquer ponto em seu interior).

<!--en:1e20371c-->
- **Semiespaços lineares em $\mathbb{R}^d$ têm dimensão VC $d + 1$ (Exercício :exref:`ex_generalization-classification-linear-vc`):** eles fragmentam a origem e os $d$ vetores da base canônica e, pelo teorema de Radon, nenhum conjunto de $d + 2$ pontos em $\mathbb{R}^d$ pode ser fragmentado.

<!--en:92f4365d-->
- **Memorizadores irrestritos por tabela de consulta têm $v = \infty$:** eles fragmentam todo conjunto finito de pontos distintos.

<!--en:0afc182b-->
![Retas em $\mathbb{R}^2$ fragmentam três pontos não colineares (esquerda, todas as $2^3 = 8$ rotulagens), mas não conseguem fragmentar quatro pontos quaisquer (centro e direita).](../img/mdl-clf-shattering.svg)

<!--en:28f11a0e-->
Pelo *lema de Sauer*, uma vez que $n \geq v$, o número de rotulagens distintas que uma classe de dimensão VC $v$ pode induzir em $n$ pontos cresce apenas polinomialmente — no máximo $(en/v)^v$, em vez de $2^n$. Aplicar uma cota da união simetrizada sobre essas rotulagens (:numref:`sec_mdl-generalization-bounds`) conduz à *cota VC*: para uma constante absoluta $c$, com probabilidade de pelo menos $1 - \delta$ sobre o sorteio do conjunto de treinamento $\mathcal{S}$,

<!--en:f34cb051-->
Esse teorema responde ao nosso enigma conceitual: como classificadores lineares em $\mathbb{R}^d$ têm dimensão VC finita $v = d + 1$, levar o erro de treinamento a um valor baixo quando $n \gg d$ garante erro populacional baixo sob *qualquer* distribuição $P$, ao passo que um memorizador com dimensão VC infinita não goza de cota alguma. Ao mesmo tempo, como cotas de convergência uniforme de pior caso precisam valer até para distribuições adversárias, a :eqref:`eq_generalization-classification-vc` é numericamente frouxa em imagens naturais (para um único semiespaço um-contra-o-resto, $\sqrt{785 / 60{,}000} \approx 0.11$ antes da constante $c$, e a capacidade das dez classes juntas é maior ainda, frente à nossa diferença empírica treinamento–teste de $0.01$ no Fashion-MNIST) e torna-se vácua ($v \geq n$) para redes neurais profundas sobreparametrizadas capazes de memorizar rótulos aleatórios :cite:`zhang2021understanding`. Retornaremos a esse enigma na :numref:`sec_generalization_deep`, apoiando-nos por ora em conjuntos de teste retidos para medições empíricas precisas.

<!--en:30ac03ff-->
## Resumo

<!--en:21da077a-->
Em um conjunto de teste intocado de $n$ exemplos, o erro empírico $\epsilon_{\mathcal{D}}(f)$ de um classificador fixo tem erro padrão $\sqrt{\epsilon(1-\epsilon)/n} \leq 0.5/\sqrt{n}$, de modo que fixar a acurácia dentro de um ponto percentual com $95\%$ de confiança exige cerca de $10{,}000$ exemplos de teste sob a aproximação normal ou $18{,}500$ sob a cota de Hoeffding para amostras finitas. Reutilizar o mesmo conjunto de teste para escolher entre $k$ modelos fixos alarga essa incerteza lentamente segundo $\sqrt{\log(2k/\delta)/(2n)}$, ao passo que o projeto adaptativo guiado por pontuações anteriores no teste pode sobreajustar um conjunto de teste em muito menos consultas. Para limitar a generalização apenas a partir do erro de treinamento, a teoria estatística do aprendizado mede a capacidade de uma classe de hipóteses pela dimensão VC $v$ — o maior conjunto de pontos que a classe consegue fragmentar ($v = d + 1$ para semiespaços lineares em $\mathbb{R}^d$) — produzindo uma cota uniforme $O(\sqrt{v/n})$ que explica por que modelos lineares não conseguem memorizar grandes conjuntos de dados, embora permaneça vácua para redes profundas sobreparametrizadas.

<!--en:2294243a-->
## Exercícios

<!--en:81b67333-->
1. **Dois modelos, um conjunto de teste.** Um artigo relata que o modelo A atinge 91.2% e o modelo B 91.6% em um conjunto de teste de 10 000 imagens.
    1. Calcule o erro padrão de cada acurácia e o raio de 95% da aproximação normal. A diferença de 0.4 ponto é significativa se os dois modelos tiverem sido avaliados em dois conjuntos de teste independentes desse tamanho?
    1. Na realidade, ambos os modelos foram avaliados nas mesmas 10 000 imagens. Explique por que a questão agora diz respeito às imagens nas quais os dois modelos discordam e descreva como você decidiria a questão se o artigo informasse, para cada imagem de teste, quais modelos a acertaram.
    1. Qual deveria ser o tamanho de um conjunto de teste para que uma diferença de 0.4 ponto entre dois modelos avaliados independentemente ficasse fora do raio?

<!--en:92a83d64-->
1. **Zero erros no conjunto de teste.** Um classificador não comete nenhum erro em um conjunto de teste de $n$ exemplos.
    1. Indique o intervalo informado pela aproximação normal, usando $\epsilon_\mathcal{D}(f)$ no lugar de $\epsilon(f)$, bem como o intervalo de Hoeffding.
    1. Mostre que um classificador com erro populacional $\epsilon$ não comete erros em $n$ exemplos de teste independentes com probabilidade $(1 - \epsilon)^n \leq e^{-n\epsilon}$. Conclua que, se $\epsilon \geq 3/n$, um conjunto de teste sem erros ocorre com probabilidade inferior a 0.05 (a “regra do três”).
    1. Compare $3/n$ com o raio de Hoeffding para $n = 100$ e $n = 10{,}000$, e explique a diferença.

<!--en:004bc261-->
1. **Vazando um conjunto de teste.** Outra pessoa mantém um conjunto de teste $\mathcal{D}$ de $n$ exemplos com rótulos binários e divulga apenas as entradas. Você pode submeter qualquer modelo $f$, sem restrição sobre a classe de modelos, recebendo apenas seu erro de teste $\epsilon_\mathcal{D}(f)$.
    1. Apresente uma estratégia que recupere todos os rótulos de teste e, consequentemente, um modelo com erro de teste $0$ qualquer que seja seu erro populacional, contando o número de submissões utilizadas.
    1. Cada resposta $\epsilon_\mathcal{D}(f)$ assume um entre $n+1$ valores possíveis. Use esse fato para obter uma cota inferior para o número de submissões de que qualquer estratégia precisa para distinguir todas as $2^n$ rotulagens.
   :exlabel:`ex_generalization-classification-leaking-test-set`

<!--en:a64688b0-->
1. [code] **Uma divisão de validação para o Fashion-MNIST.** O capítulo selecionou modelos nas 10 000 imagens de teste. Retenha em vez disso 10 000 das 60 000 imagens de treinamento como divisão de validação e treine a regressão softmax nas 50 000 restantes.
    1. Escolha a taxa de aprendizado em $\{0.01, 0.03, 0.1, 0.3, 1\}$ segundo sua acurácia na divisão de validação.
    1. Avalie o modelo selecionado uma única vez nas imagens de teste e compare sua acurácia de teste com sua acurácia de validação. A diferença está dentro do raio do intervalo de 95% para 10 000 exemplos?
    1. Explique por que a acurácia de teste, medida uma vez após a escolha, é uma estimativa não enviesada para o modelo selecionado, enquanto a melhor acurácia de validação não é.
   :exlabel:`ex_generalization-classification-validation-split`

<!--en:e5b9e697-->
1. **Dimensão VC de classificadores lineares.** ● Considere os classificadores lineares $f(\mathbf{x}) = \operatorname{sign}(\mathbf{w}^\top \mathbf{x} + b)$ em $\mathbb{R}^d$.
    1. Mostre que eles fragmentam os $d+1$ pontos $\mathbf{0}, \mathbf{e}_1, \ldots, \mathbf{e}_d$. Dados rótulos arbitrários $y_0, y_1, \ldots, y_d \in \{\pm 1\}$, construa $b$ e $\mathbf{w}$ que os produzam. Dica: $f(\mathbf{0})$ depende apenas de $b$, portanto escolha $b$ primeiro.
    1. Sejam $\mathbf{x}_1, \ldots, \mathbf{x}_{d+2} \in \mathbb{R}^d$. Mostre que os $d + 2$ vetores $[\mathbf{x}_i, 1] \in \mathbb{R}^{d+1}$, cada $\mathbf{x}_i$ com um 1 anexado, são linearmente dependentes, de modo que $\sum_i a_i [\mathbf{x}_i, 1] = \mathbf{0}$ para coeficientes $a_i$ não todos nulos. Sejam $I$ os índices com $a_i > 0$ e $J$ aqueles com $a_i < 0$. Mostre que nenhum dos dois conjuntos é vazio e que nenhum classificador linear rotula os pontos em $I$ com $+1$ e os pontos em $J$ com $-1$. Dica: calcule $\sum_i a_i (\mathbf{w}^\top \mathbf{x}_i + b)$ de duas maneiras.
    1. Conclua que a dimensão VC é $d + 1$ e mostre que os fechos convexos de $\{\mathbf{x}_i : i \in I\}$ e $\{\mathbf{x}_j : j \in J\}$ se interceptam.
   :exlabel:`ex_generalization-classification-linear-vc`

<!--en:c95a590c-->
1. **Dimensão VC de polinômios.** Qual é a dimensão VC da classe de classificadores $f(x) = \operatorname{sign}(p(x))$, em que $p$ é um polinômio de grau no máximo cinco em $x \in \mathbb{R}$? E qual é o valor para $\mathbf{x} \in \mathbb{R}^d$? Dica: tal classificador é um classificador linear sobre os monômios de $\mathbf{x}$. Em seguida, diga o que a cota VC prevê para o erro de treinamento de um classificador polinomial de grau cinco no Fashion-MNIST e explique por que ninguém treina um modelo assim.

<!--en:a5698e8c-->
[Discussões](https://d2l.discourse.group/t/6829)

<!--en:f9b96ebe-->
Generalização em Classificação: Barras de Erro, Reúso de Teste e Teoria VC<br>**erro empírico vs. populacional · intervalos do TCL e de Hoeffding · cota da união · sobreajuste adaptativo · fragmentação e dimensão VC**

<!--en:f58e5766-->
::: {.slide title="Dois Obstáculos Entre a Acurácia Medida e a Verdadeira"}

<!--en:cf19954c-->
[Por Que a Generalização Precisa de Teoria Quantitativa]{.kicker}

<!--en:855e2278-->
Nosso classificador no Fashion-MNIST marcou $\sim 83\%$ em $10{,}000$ imagens de validação e $\sim 84\%$ em $60{,}000$ imagens de treinamento. Até que ponto podemos confiar em qualquer um desses números em peças futuras?

<!--en:526f9544-->
- **Incerteza amostral finita e reúso do teste:** mesmo um conjunto de teste intocado de $n = 10{,}000$ imagens tem barras de erro estatísticas — e consultar essa divisão repetidamente para selecionar modelos corrói essas garantias.

<!--en:c9bc5577-->
- **Memorização vs. aprendizado:** um memorizador por tabela de consulta atinge $100\%$ de acurácia no treinamento ($0\%$ de erro) enquanto chuta ao acaso em imagens novas. Por que um erro de treinamento baixo certifica um modelo *linear* quando o erro nulo de um memorizador não certifica nada?

<!--en:139e5e2a-->
::: {.slide title="Erro Empírico vs. Populacional de um Classificador Fixo"}

<!--en:41523816-->
[Erro de Teste como Média Binomial]{.kicker}

<!--en:4b317773-->
Fixe um único classificador $f$ **antes** de sortear um conjunto de teste i.i.d. $\mathcal{D} = \{(\mathbf{x}^{(i)}, y^{(i)})\}_{i=1}^n \sim P(X, Y)$:

<!--en:b8b8637e-->
- **Média de Bernoulli não enviesada:** cada indicador é um ensaio independente $\mathrm{Bernoulli}(\epsilon(f))$ com $\mathbb{E}[\epsilon_{\mathcal{D}}(f)] = \epsilon(f)$ e erro padrão:
  $$\mathrm{SE}\big(\epsilon_{\mathcal{D}}(f)\big) = \sqrt{\frac{\epsilon(f)(1 - \epsilon(f))}{n}} \le \frac{0.5}{\sqrt{n}}$$

<!--en:f2557567-->
- **Referência ($\epsilon \approx 0.17, n = 10\text{k}$):** $\mathrm{SE} \approx 0.38\%$; reduzi-lo pela metade exige $4\times$ mais dados de teste.

<!--en:86d1d0d4-->
::: {.slide title="Intervalos Assintóticos de 95% pelo Teorema Central do Limite"}

<!--en:63957883-->
[O Que n = 10 000 Exemplos de Teste Medem]{.kicker}

<!--en:d2ce999e-->
Pelo Teorema Central do Limite, $\epsilon_{\mathcal{D}}(f)$ fica dentro de $1.96$ erro padrão de $\epsilon(f)$ com probabilidade $\approx 0.95$:

<!--en:a729746a-->
- **Raio no Fashion-MNIST ($\epsilon = 0.17, n = 10\text{k}$):** $r_{\text{normal}} = 1.96 \times 0.0038 \approx \pm 0.7\%$.

<!--en:952fbd7f-->
- **Interpretando $n = 10{,}000$:** um raio de pior caso ($\epsilon = 1/2$) $\le \pm 1\%$ exige $n \ge (1.96 \times 0.5 / 0.01)^2 = 9{,}604$ imagens de teste, de modo que os conjuntos de teste de $10{,}000$ imagens do MNIST, do Fashion-MNIST e do CIFAR-10 fixam a acurácia em cerca de um ponto.

<!--en:6a035b84-->
::: {.slide title="Garantias em Amostras Finitas pela Desigualdade de Hoeffding"}

<!--en:65acd850-->
[Concentração Livre de Distribuição]{.kicker}

<!--en:b0400748-->
Quando $\epsilon_{\mathcal{D}}(f) = 0$ em um conjunto de teste pequeno, o raio normal por substituição colapsa para $0$. A **desigualdade de Hoeffding** fornece uma cota exata em amostras finitas para todo $n$ e todo $\epsilon(f) \in [0, 1]$:

<!--en:18299ba2-->
- **Raio de confiança exato $(1 - \delta)$:**
  $$r_{\text{Hoeffding}} = \sqrt{\frac{\log(2/\delta)}{2n}}$$

<!--en:fe60825b-->
- **Custo de uma garantia em amostra finita:** com $95\%$ de confiança ($\delta = 0.05$) e $r \le 0.01$, Hoeffding exige $n \ge 18{,}445$ ($\approx 2\times$ o tamanho amostral normal $9{,}604$; ambos supõem variância $1/4$, mas a cota exponencial de cauda é mais frouxa que o quantil normal).

<!--en:0ba3bbef-->
::: {.slide title="Cobertura Empírica: Intervalos Normais vs. de Hoeffding"}

<!--en:85cf3902-->
[Simulação de Monte Carlo em Vários Tamanhos de Teste]{.kicker}

<!--en:9aa86c3a-->
Simular $10{,}000$ conjuntos de teste independentes em cada tamanho $n \in [100, 10{,}000]$ para $\epsilon = 0.17$ e $\epsilon = 0.01$ compara a cobertura real dos intervalos de $95\%$:

<!--en:40aea809-->
- **Erro moderado ($\epsilon = 0.17$, azul):** o intervalo normal por substituição (contínuo) fica perto de $95\%$ de cobertura em todo $n$, enquanto Hoeffding (tracejado) é conservador (cobertura acima de $99.9\%$).

<!--en:9af34a50-->
- **Erro quase nulo ($\epsilon = 0.01$, laranja):** para $n \le 200$, $\sim 13\%\text{--}37\%$ dos conjuntos de teste observam zero erros ($\epsilon_{\mathcal{D}} = 0$), fazendo o intervalo normal por substituição subcobrir até $\sim 63\%$.

<!--en:52ec2579-->
- **Hoeffding vale em toda parte:** permanece sempre acima da linha pontilhada de $0.95$.

<!--en:8c575b0b-->
::: {.slide title="Comparando k Classificadores Fixos: A Cota da União"}

<!--en:0f8b499a-->
[Viés de Seleção em um Conjunto de Teste Compartilhado]{.kicker}

<!--en:1db6ed10-->
Avaliar $k$ modelos fixos $f_1, \ldots, f_k$ no *mesmo* conjunto de teste $\mathcal{D}$ multiplica a probabilidade de falha por no máximo $k$ (**cota da união** de Boole):

<!--en:f3ceab64-->
Igualar o lado direito a $\delta$ produz o raio de confiança simultâneo:

<!--en:5c827fce-->
- **Crescimento benigno em $\sqrt{\log k}$:** em $n = 10{,}000, \delta = 0.05$, o raio cresce suavemente de $1.36\%$ ($k = 1$) para $2.30\%$ ($k = 10^3$) e $2.96\%$ ($k = 10^6$).

<!--en:22651b46-->
::: {.slide title="Como o Viés de Seleção Infla o Melhor de k Lançadores de Moeda"}

<!--en:ad84eaa1-->
[Escolhendo a Dedo o Modelo Mais Sortudo]{.kicker}

<!--en:14cadb7c-->
Mesmo quando todos os $k$ modelos são fixados antes de inspecionar $\mathcal{D}$, divulgar $\max_{1 \le j \le k} \text{acc}_{\mathcal{D}}(f_j)$ escolhe a dedo o sorteio mais feliz:

<!--en:00596e8b-->
- **Experimento ($n = 1{,}000$ rótulos, $k = 10{,}000$ chutadores aleatórios):** cada classificador lança uma moeda honesta independente (acurácia populacional verdadeira $= 0.50$).

<!--en:097e731a-->
- **Inflação logarítmica:** a melhor pontuação de teste entre os primeiros $k$ chutadores aleatórios sobe continuamente ao longo de $0.5 + \sqrt{\frac{\log k}{2n}}$, atingindo **$\approx 0.56$** em $k = 10{,}000$ sem nenhum sinal real aprendido.

<!--en:2cfadfe8-->
::: {.slide title="O Sobreajuste Adaptativo Quebra a Cota da União"}

<!--en:d3c98ad0-->
[Quando Pontuações Passadas de Teste Guiam Novos Modelos]{.kicker}

<!--en:288dfc5c-->
Quando engenheiros usam o retorno do conjunto de teste para projetar o próximo modelo (*reúso adaptativo*), o sobreajuste rompe a cota em $\sqrt{\log k}$:

<!--en:5c87aca6-->
- **De $50\%$ para $\sim 70\%$ em $1{,}000$ consultas:** o voto majoritário dos lançadores de moeda que pontuaram $> 0.50$ no conjunto de teste atinge **$\sim 70\%$ de acurácia no teste** embora permaneça em $50\%$ em dados inéditos.

<!--en:e683c45c-->
- **Disciplina da divisão tripla:** treine em `train`, selecione em `val` e toque em `test` **uma única vez**.

<!--en:31371f15-->
::: {.slide title="Convergência Uniforme em uma Classe de Hipóteses"}

<!--en:4f546895-->
[Teoria Estatística do Aprendizado]{.kicker}

<!--en:d1b8d511-->
Como o modelo treinado $f_{\mathcal{S}} \in \mathcal{F}$ depende do conjunto de treinamento $\mathcal{S}$, certificar $\epsilon(f_{\mathcal{S}})$ exige limitar a diferença de pior caso sobre *todas* as $f \in \mathcal{F}$ simultaneamente (**convergência uniforme**):

<!--en:2534a8c8-->
- **Classes finitas de hipóteses ($|\mathcal{F}| < \infty$):** pela cota da união sobre $k = |\mathcal{F}|$, com probabilidade $\ge 1 - \delta$ para toda $f \in \mathcal{F}$:
  $$\epsilon(f) \le \epsilon_{\mathcal{S}}(f) + \sqrt{\frac{\log(2|\mathcal{F}|/\delta)}{2n}}$$

<!--en:411af2f0-->
::: {.slide title="De Classes Infinitas de Funções a Rotulagens Finitas"}

<!--en:c0868215-->
[Por Que Memorizadores Falham e Modelos Lineares Generalizam]{.kicker}

<!--en:f0fc2a88-->
E se $|\mathcal{F}| = \infty$, como nos semiespaços lineares contínuos $f(\mathbf{x}) = \operatorname{sign}(\mathbf{w}^\top\mathbf{x} + b)$ em $\mathbb{R}^d$?

<!--en:e164f8eb-->
- **Dicotomias finitas em $n$ pontos:** em quaisquer $n$ pontos $\mathbf{x}^{(1)}, \ldots, \mathbf{x}^{(n)}$, existem no máximo $2^n$ rotulagens binárias $\pm 1$ (Vapnik e Chervonenkis, 1971).

<!--en:769d64d2-->
- **Fragmentação e dimensão VC:** $\mathcal{F}$ **fragmenta** $m$ pontos se realiza todas as $2^m$ rotulagens binárias sobre eles; a **dimensão VC** $v = \mathrm{VC}(\mathcal{F})$ é o maior $m$ que $\mathcal{F}$ consegue fragmentar ($v = \infty$ para memorizadores irrestritos).

<!--en:9d0a6625-->
::: {.slide title="Fragmentando no Plano: Retas Têm Dimensão VC 3"}

<!--en:0899425e-->
[Intuição Geométrica da Dimensão VC]{.kicker}

<!--en:efcd8496-->
Considere semiplanos lineares orientados $f(\mathbf{x}) = \operatorname{sign}(w_1 x_1 + w_2 x_2 + b)$ em $\mathbb{R}^2$:

<!--en:96638d54-->
- **$\mathrm{VC} \ge 3$ (esquerda):** quaisquer $3$ pontos não colineares em $\mathbb{R}^2$ podem ser particionados de todas as $2^3 = 8$ maneiras por uma reta.

<!--en:96f2fe70-->
- **$\mathrm{VC} < 4$ (centro e direita):** *nenhum* conjunto de $4$ pontos em $\mathbb{R}^2$ pode ser fragmentado. Se os $4$ pontos formam um quadrilátero convexo (centro), uma reta não consegue separar vértices diagonalmente opostos (`+` vs. `-`); se um ponto está no interior do triângulo formado pelos outros três (direita), qualquer semiplano que contenha os três vértices contém o ponto interno. Logo, $\mathrm{VC} = 3$.

<!--en:3e944268-->
::: {.slide title="Dimensão VC de Classificadores Lineares em d Dimensões"}

<!--en:0e00b297-->
[Capacidade sem Contar Parâmetros Cegamente]{.kicker}

<!--en:8dab4b63-->
Em $\mathbb{R}^d$, os semiespaços lineares $f(\mathbf{x}) = \operatorname{sign}(\mathbf{w}^\top\mathbf{x} + b)$ têm dimensão VC exata:

<!--en:27298152-->
- **Cota inferior ($v \ge d + 1$):** a origem $\mathbf{0}$ e os $d$ vetores da base canônica $\mathbf{e}_1, \ldots, \mathbf{e}_d$ são fragmentados de forma independente.

<!--en:f6458173-->
- **Cota superior ($v \le d + 1$, teorema de Radon):** quaisquer $d + 2$ pontos elevados $[\mathbf{x}_i, 1] \in \mathbb{R}^{d+1}$ são linearmente dependentes, dividindo-se em dois subconjuntos cujos fechos convexos se interceptam e não podem ser separados por nenhum hiperplano.

<!--en:60dfb2eb-->
- **VC $\neq$ número de parâmetros:** $f_\omega(x) = \operatorname{sign}(\sin(\omega x))$ tem $1$ parâmetro, mas $v = \infty$.

<!--en:40cd4c21-->
::: {.slide title="Lema de Sauer e a Cota de Generalização VC"}

<!--en:5b4a6d22-->
[Crescimento Polinomial das Dicotomias]{.kicker}

<!--en:88c0594a-->
Por que uma dimensão VC finita $v < \infty$ garante convergência uniforme?

<!--en:a0bc6be6-->
- **Lema de Sauer–Shelah:** para $n \ge v$, o número de rotulagens binárias distintas que $\mathcal{F}$ pode induzir em *quaisquer* $n$ pontos é limitado por $\sum_{i=0}^v \binom{n}{i} \le (en/v)^v = O(n^v)$ em vez de $2^n$.

<!--en:e05cb2f2-->
- **Cota de generalização VC:** com probabilidade $\ge 1 - \delta$, simultaneamente para **toda** $f \in \mathcal{F}$:
  $$\epsilon(f) \;\le\; \epsilon_{\mathcal{S}}(f) + c\sqrt{\frac{v + \log(1/\delta)}{n}}$$

<!--en:0123cd33-->
::: {.slide title="Forças e Limites da Teoria VC no Aprendizado Profundo"}

<!--en:0d5e7de8-->
[Cotas Frouxas Livres de Distribuição vs. Avaliação Retida]{.kicker}

<!--en:4466992c-->
O que a cota VC nos diz sobre o Fashion-MNIST — e sobre redes profundas?

<!--en:0b9cc0d1-->
- **Por que modelos lineares não memorizam ($n \gg d$):** para um semiespaço com $d = 784, v = 785, n = 60{,}000$, $\sqrt{v/n} \approx 0.114$ limita a diferença sob *qualquer* distribuição, a menos da constante $c$ (a diferença observada é ainda menor, $\sim 0.01$).

<!--en:f1d76ac9-->
- **Vacuidade para redes profundas:** redes sobreparametrizadas conseguem ajustar rótulos aleatórios em $n$ pontos ($v \ge n, \sqrt{v/n} \ge 1$), de modo que certificados precisos em aprendizado profundo vêm **após o treinamento**, de um conjunto de teste retido intocado ($\pm 0.7\%$ em $n = 10{,}000$).

<!--en:9b37182e-->
::: {.slide title="Teste de Conceitos: Tamanho Amostral, Zero Erros e Teoria VC"}

<!--en:26a317d8-->
[Teste de Conceitos]{.kicker}

<!--en:b86a3cbe-->
Teste seu domínio sobre estatística de conjuntos de teste e teoria VC em três problemas:

<!--en:f5a9eb3d-->
1. **Reduzindo o raio de confiança:** quantos exemplos de teste $n$ são necessários para garantir um raio de confiança de $95\%$ de no máximo $\pm 0.5$ ponto percentual ($t = 0.005$) no pior caso ($\epsilon = 1/2$) sob a aproximação normal versus a desigualdade de Hoeffding?

<!--en:2c94a961-->
2. **A “regra do três” para zero erros no teste (Exercício 2):** se um classificador comete **$0$ erros** em um conjunto de teste de $n = 100$ exemplos, por que o intervalo normal por substituição $0 \pm 0$ é enganoso, e para qual erro populacional $\epsilon$ vale $(1 - \epsilon)^n \le e^{-n\epsilon} \le 0.05$?

<!--en:26cba7c6-->
3. **Fronteiras de decisão quadráticas:** qual é a dimensão VC dos classificadores quadráticos $f(\mathbf{x}) = \operatorname{sign}(w_0 + w_1 x_1 + w_2 x_2 + w_3 x_1^2 + w_4 x_1 x_2 + w_5 x_2^2)$ no plano $\mathbb{R}^2$?

<!--en:dedf2694-->
**Respostas:** **(1)** Reduzir o raio pela metade, de $0.01$ para $0.005$, multiplica $n$ por $4$: a aproximação normal exige $(1.96 \times 0.5 / 0.005)^2 = 38{,}416$ exemplos; Hoeffding exige $\log(40)/(2 \times 0.005^2) \approx 73{,}778$. **(2)** Com $0$ erros observados, a variância por substituição se anula; resolver $e^{-n\epsilon} \le 0.05$ $\iff$ $\epsilon \ge \frac{\log 20}{n} \approx \frac{3}{n}$ fornece a **regra do três $[0,\; 3/n]$** ($[0, 3\%]$ em $n = 100$, mais justa que a cota $O(1/\sqrt{n})$ de Hoeffding de $\approx 13.6\%$). **(3)** Trata-se de um semiespaço linear no mapa de características elevado de dimensão $5$, $\phi(x_1, x_2) = (x_1, x_2, x_1^2, x_1 x_2, x_2^2)$, mais o viés $w_0$, logo $\mathrm{VC} = 5 + 1 = 6$.

<!--en:f546fe7a-->
::: {.slide title="Resumo: Garantias de Generalização em Classificação"}

<!--en:27de615d-->
[Resumo da Seção]{.kicker}

<!--en:5db3ac71-->
| Regime / cenário | Cota / raio de erro ($95\%$ de confiança, $\delta = 0.05$) | Lei de escalonamento e lição prática |

<!--en:6139ddee-->
| **Modelo único fixo (TCL normal)** | $\big|\epsilon_{\mathcal{D}}(f) - \epsilon(f)\big| \le 1.96\sqrt{\epsilon(1-\epsilon)/n} \le 0.98/\sqrt{n}$ | $\pm 0.7\%$ no Fashion-MNIST ($n = 10\text{k}$); $n \ge 9{,}604$ para $\pm 1\%$ no pior caso |

<!--en:fdcdeefb-->
| **Modelo único fixo (Hoeffding)** | $\big|\epsilon_{\mathcal{D}}(f) - \epsilon(f)\big| \le \sqrt{\log(2/\delta)/(2n)}$ | Exata para todo $n, \epsilon \in [0, 1]$; $n \ge 18{,}445$ para $\pm 1\%$ ($\approx 2\times$ o $n$ normal) |

<!--en:0df281e3-->
| **Melhor de $k$ modelos fixos (união)** | $\max_{1\le j\le k}\big|\epsilon_{\mathcal{D}}(f_j) - \epsilon(f_j)\big| \le \sqrt{\log(2k/\delta)/(2n)}$ | Cresce lentamente como $\sqrt{\log k}$; o melhor de $10\text{k}$ chutadores honestos atinge $\approx 0.56$ |

<!--en:a82b325a-->
| **Reúso adaptativo do teste** | Quebra a cota da união (pode sobreajustar em $O(n)$ consultas) | Voto majoritário de $1\text{k}$ chutadores filtrados atinge $\sim 0.70$; ajuste apenas na validação |

<!--en:45886bd1-->
| **Classe finita de hipóteses $\mathcal{F}$** | $\sup_{f\in\mathcal{F}}\big|\epsilon_{\mathcal{S}}(f) - \epsilon(f)\big| \le \sqrt{\log(2|\mathcal{F}|/\delta)/(2n)}$ | Convergência uniforme em toda $f \in \mathcal{F}$, incluindo a $f_{\mathcal{S}}$ treinada |

<!--en:9308bae3-->
| **Dimensão VC $v = \mathrm{VC}(\mathcal{F})$** | $\epsilon(f) \le \epsilon_{\mathcal{S}}(f) + c\sqrt{(v + \log(1/\delta))/n}$ | $v = d + 1$ para classificadores lineares em $\mathbb{R}^d$; $v = \infty$ para memorizadores; vácua para redes profundas |
