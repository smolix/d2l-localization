<!--en:8fd1c5f0-->
# Descida de Gradiente Estocástica e em Minilote

<!--en:f655d9b5-->
Na :numref:`sec_gd`, cada atualização de parâmetros utilizava o gradiente exato da função objetivo, o que exige avaliar a perda sobre todo o conjunto de treinamento a cada passo. No aprendizado profundo, a descida de gradiente em lote completo é computacionalmente proibitiva: treinar a ResNet-50 nas $1.28$ milhão de imagens do ImageNet por $90$ épocas com minilotes de $256$ imagens exige $450{,}000$ atualizações :cite:`Goyal.Dollar.Girshick.ea.2017`, ao passo que $450{,}000$ passos em lote completo exigiriam $450{,}000$ passagens completas pelo conjunto de dados — $5{,}000$ vezes mais computação.

<!--en:446ef162-->
Em vez disso, a **descida de gradiente estocástica** (SGD) estima o gradiente a partir de um único exemplo sorteado aleatoriamente ou de um pequeno **minilote** de $b$ exemplos (:numref:`subsec_linear-regression-minibatch-sgd`). Essa estimativa é não viesada e sua variância cai com $1/b$, mas o ruído de amostragem altera fundamentalmente o comportamento final da otimização: com uma taxa de aprendizado constante $\eta$, as iteradas não convergem para um mínimo pontual, mas flutuam dentro de uma **bola de ruído** estacionária.

<!--en:a96a3133-->
Nesta seção, combinamos ruído de gradiente com curvatura desigual. Usando o vale bidimensional da :numref:`sec_optimization-intro`, deduzimos a variância estacionária do SGD com passo constante ao longo de cada direção de curvatura, testamos a previsão resultante de excesso de perda em um conjunto real de dados de regressão, examinamos como a amostragem sem reposição e o paralelismo de hardware moldam a seleção do minilote e motivamos o decaimento da taxa de aprendizado (:numref:`sec_scheduler`) e o momento (:numref:`sec_momentum`).

<!--en:726e1d90-->
## Descida de Gradiente Estocástica

<!--en:09ceefe5-->
### Gradientes Amostrados e o Vale

<!--en:70986b6a-->
Para um risco empírico $f(\mathbf{x}) = \frac{1}{n} \sum_{i=1}^n f_i(\mathbf{x})$ sobre $n$ exemplos de treinamento, o gradiente exato é a média dos gradientes por exemplo:

<!--en:8670e650-->
O SGD de exemplo único sorteia um índice $i \in \{1, \ldots, n\}$ uniformemente ao acaso a cada passo e atualiza

<!--en:6acd284e-->
Como $\mathbb{E}_i[\nabla f_i(\mathbf{x})] = \nabla f(\mathbf{x})$, o gradiente estocástico pode ser decomposto como $\nabla f_i(\mathbf{x}) = \nabla f(\mathbf{x}) + \boldsymbol{\xi}$, em que o ruído de gradiente $\boldsymbol{\xi}$ tem média zero.

<!--en:baf9cd19-->
Para ver como $\boldsymbol{\xi}$ interage com a curvatura, definimos primeiro `sgd_2d` para adicionar ruído gaussiano independente de média zero e variância unitária a ambas as coordenadas do gradiente:

<!--en:48ddbe2b-->
Executamos então $300$ passos de `sgd_2d` no vale $f(\mathbf{x}) = 0.1 x_1^2 + 2 x_2^2$ (:numref:`sec_optimization-intro`) em $\eta = 0.1$ a partir de $(-5, -2)$:

<!--en:445a78a4-->
Durante os primeiros $\sim 100$ passos, o gradiente determinístico domina e a iterada se aproxima da origem. Uma vez próxima à origem, $\|\nabla f(\mathbf{x})\|$ torna-se pequeno enquanto a amplitude do ruído permanece constante, aprisionando a iterada em uma nuvem alongada ao longo do eixo plano $x_1$.

<!--en:1f96e2a1-->
### A Bola de Ruído

<!--en:53bc1bf4-->
Podemos calcular analiticamente as dimensões dessa nuvem. Ao longo de um autovetor com curvatura $\lambda > 0$ e ruído de gradiente independente $\xi_t$ de média zero e variância $\sigma^2$, um único passo do SGD evolui segundo

<!--en:270b04d1-->
Elevando ambos os lados ao quadrado e tomando a esperança (usando $\mathbb{E}[x_t \xi_t] = 0$), obtemos a recursão do segundo momento

<!--en:1bbcbfde-->
Para qualquer tamanho de passo estável $0 < \eta < 2/\lambda$, a média $\mathbb{E}[x_t]$ decai até zero e o segundo momento converge para a variância estacionária na qual a contração determinística equilibra a injeção de ruído, $\mathbb{E}[x_\infty^2] = (1 - \eta\lambda)^2 \mathbb{E}[x_\infty^2] + \eta^2 \sigma^2$:

<!--en:c8f86ee2-->
A :eqref:`eq_sgd-noise-ball` caracteriza a **bola de ruído** (a :numref:`subsec_mdl-stochastic-gradients` deduz a trajetória completa em tempo finito):

<!--en:d5b94bb6-->
1. **Teto de estabilidade preservado:** conforme $\eta \to 2/\lambda$, o denominador $(2 - \eta\lambda) \to 0$ e a variância diverge.

<!--en:130b7049-->
2. **Escalonamento inverso com a curvatura:** a variância estacionária é inversamente proporcional à curvatura $\lambda$. No vale em $\eta = 0.1$ com $\sigma^2 = 1$, a variância estacionária é $0.1 / (0.2 \times 1.98) \approx 0.2525$ ao longo da coordenada plana $x_1$ ($\text{std} \approx 0.50$) e $0.1 / (4 \times 1.6) \approx 0.0156$ ao longo da coordenada íngreme $x_2$ ($\text{std} \approx 0.125$). Direções planas sofrem duplamente: convergem lentamente durante a fase transitória e flutuam amplamente no regime estacionário.

<!--en:fc91a634-->
3. **Escalonamento linear com o tamanho do passo:** para $\eta\lambda \ll 1$, reduzir pela metade a taxa de aprendizado $\eta$ reduz pela metade a variância estacionária em todas as direções, conforme confirmado pela simulação de $10{,}000$ trajetórias independentes:

<!--en:0affc5da-->
### Taxas de Aprendizado Decrescentes

<!--en:0ee29bdd-->
O SGD com passo constante enfrenta uma contrapartida fundamental: uma taxa de aprendizado $\eta$ menor encolhe a bola de ruído $\propto \eta$, mas desacelera a convergência inicial ao reduzir a taxa de contração por passo $\eta\lambda$. Eliminar o piso de ruído exige decair a taxa de aprendizado $\eta_t$ ao longo do tempo. :citet:`Robbins.Monro.1951` estabeleceram que, para funções objetivo suaves e fortemente convexas com variância de gradiente limitada, o SGD converge para o minimizador exato se os tamanhos de passo satisfizerem

<!--en:8f847d8f-->
A primeira condição garante que o orçamento acumulado de passos seja infinito, de modo que a iterada possa alcançar o ótimo a partir de qualquer inicialização, enquanto a segunda garante que a variância acumulada do ruído injetado $\propto \sum_t \eta_t^2$ permaneça finita. Cronogramas polinomiais como $\eta_t = c / (t + t_0)$ com $c > 1/(2\lambda_{\min})$ satisfazem ambas as condições e reduzem o erro quadrático esperado à taxa $\mathbb{E}[\|\mathbf{x}_t - \mathbf{x}^\star\|^2] = O(1/t)$ (:numref:`subsec_mdl-step-size-decay`; Exercício :exref:`ex_sgd-one-over-t`). Sob um orçamento fixo de treinamento de $T$ passos, o aprendizado profundo na prática substitui cronogramas assintóticos $1/t$ por cronogramas em cosseno, lineares ou de aquecimento–estável–decaimento (:numref:`sec_scheduler`).

<!--en:a300530f-->
## Minilotes

<!--en:1232eb14-->
### Variância do Gradiente e Tamanho do Lote

<!--en:d3b8bee2-->
Em vez de um único exemplo, o SGD em minilote calcula a média do gradiente sobre um subconjunto aleatório $\mathcal{B}_t$ de $b$ exemplos:

<!--en:179c1b29-->
Seja $\boldsymbol{\Sigma}(\mathbf{x}) = \mathbb{E}_i\big[(\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x}))(\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x}))^\top\big]$ a matriz de covariância do gradiente por exemplo, cujo traço $\operatorname{tr}\boldsymbol{\Sigma} = \mathbb{E}_i\|\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x})\|^2$ é a variância total do gradiente por exemplo. Para $b$ exemplos sorteados independentemente com reposição, o cálculo da média divide a covariância por $b$:

<!--en:cddb18dc-->
Substituir $\sigma^2 \leftarrow \sigma^2 / b$ na :eqref:`eq_sgd-noise-ball` fornece a variância estacionária em minilote ao longo da curvatura $\lambda$:

<!--en:7feea5a7-->
No regime de passos pequenos $\eta\lambda \ll 1$, a taxa de aprendizado e o tamanho do lote governam a bola de ruído estacionária exclusivamente por meio de sua razão **$\eta / b$**: dobrar o tamanho do lote $b$ tem o mesmo efeito sobre o piso de ruído que reduzir pela metade a taxa de aprendizado $\eta$.

<!--en:480d07a3-->
### O Excesso de Perda nos Dados

<!--en:b3dd1a58-->
Quanto a flutuação dentro da bola de ruído eleva a perda de treinamento acima de seu mínimo $f(\mathbf{x}^\star)$? Ao longo do $k$-ésimo autovetor da hessiana $\mathbf{H}$ (com autovalor $\lambda_k$ e variância de gradiente por exemplo $\sigma_k^2$), um deslocamento estacionário de variância $v_k \approx \frac{\eta \sigma_k^2}{2 \lambda_k b}$ contribui com $\frac{1}{2}\lambda_k v_k$ para a perda quadrática esperada:

<!--en:6c3053f2-->
Observe que a curvatura $\lambda_k$ se cancela: direções planas flutuam em um raio mais amplo ($\propto 1/\lambda_k$), mas um deslocamento unitário ao longo de uma direção plana eleva menos a perda ($\propto \lambda_k$). Somar sobre todos os $d$ autovetores ortogonais ($\sum_{k=1}^d \sigma_k^2 = \operatorname{tr}\boldsymbol{\Sigma}$) fornece o **excesso de perda** estacionário:

<!--en:9671d8be-->
Testamos a :eqref:`eq_sgd-excess-loss` no conjunto de dados de regressão de ruído próprio de aerofólios da NASA ($n = 1{,}500$ medições em túnel de vento com $5$ atributos padronizados e $1$ alvo padronizado de pressão sonora):

<!--en:ff97bc25-->
Para regressão linear com perda quadrática (representando o viés como um $6$-ésimo peso sobre um atributo constante), calculamos a hessiana exata $\mathbf{H} = \frac{1}{n}\mathbf{X}^\top\mathbf{X}$, o minimizador em forma fechada $\mathbf{w}^\star$, a maior curvatura $L = \lambda_{\max}(\mathbf{H}) \approx 2.10$ e a variância do gradiente por exemplo $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{w}^\star) \approx 3.24$:

<!--en:db43ec2e-->
Para medir o excesso empírico de perda em relação a essa previsão, `sgd_runs` simula `num_runs=400` trajetórias vetorizadas do SGD em minilote amostradas com reposição, e `excess_loss` avalia $\frac{1}{2}(\mathbf{w} - \mathbf{w}^\star)^\top \mathbf{H} (\mathbf{w} - \mathbf{w}^\star)$:

<!--en:e0c003da-->
Partindo de $\mathbf{w}^\star$ com tamanho de lote $b = 10$, calculamos a média de `excess_loss` ao longo da terceira época ($150$ passos) em $\eta \in \{0.05, 0.025\}$ e comparamos com $\eta\operatorname{tr}\boldsymbol{\Sigma}/(4b)$:

<!--en:836db8ca-->
Em $b = 10$, os excessos de perda medidos (cerca de $0.004$ em $\eta = 0.05$ e $0.002$ em $\eta = 0.025$) coincidem de perto com a previsão $\eta\operatorname{tr}\boldsymbol{\Sigma}/(4b)$. Observe o que acontece no **regime interpolador**, em que um modelo tem capacidade suficiente para ajustar exatamente cada exemplo de treinamento de modo que $\nabla f_i(\mathbf{x}^\star) = \mathbf{0}$ para todo $i$: nesse limite, $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star) = 0$, a bola de ruído desaparece à medida que a iterada se aproxima de $\mathbf{x}^\star$ e o SGD com passo constante converge geometricamente para o minimizador exato. Classificadores sobreparametrizados treinados por muitas épocas aproximam-se desse regime interpolador, ao passo que grandes modelos de linguagem treinados em uma única passagem sobre corpora massivos permanecem no regime limitado por ruído em que $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star) > 0$.

<!--en:197bb3a8-->
### Amostragem sem Reposição

<!--en:48966da6-->
Na prática, os carregadores de dados não amostram minilotes independentemente com reposição; em vez disso, permutam aleatoriamente o conjunto de dados no início de cada época e o particionam em minilotes disjuntos de tamanho $b$. Amostrar $b$ exemplos distintos sem reposição de uma população finita de tamanho $n$ introduz uma correlação negativa entre erros de gradiente por exemplo (já que $\sum_{i=1}^n (\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x})) = \mathbf{0}$), multiplicando a variância do gradiente em minilote da :eqref:`eq_sgd-variance` pelo fator de correção de população finita (Exercício :exref:`ex_sgd-finite-population`):

<!--en:d40c0ffd-->
Quando $b \ll n$ ($10$ em $1{,}500$), esse fator é praticamente unitário ($0.994$); quando $b = n$, a variância se anula conforme exigido para a descida de gradiente em lote completo. Ao longo de uma época inteira, o reembaralhamento aleatório também força os erros de gradiente dos minilotes nos $n/b$ passos da época a se cancelarem em primeira ordem, produzindo um erro estacionário menor do que a amostragem com reposição sob taxas de aprendizado pequenas :cite:`Mishchenko.Khaled.Richtarik.2020`.

<!--en:beedd71c-->
### Tamanho do Lote e Vazão de Hardware

<!--en:9ac2de5a-->
Quando $\eta\lambda \ll 1$ e $\eta / b$ é mantida constante, um único passo em um minilote de tamanho $b$ com taxa de aprendizado $\eta$ contrai o erro esperado por $(1 - \eta\lambda)$ e cai na mesma bola de ruído que $b$ passos de exemplo único com taxa de aprendizado $\eta / b$, pois $(1 - \eta\lambda / b)^b \approx 1 - \eta\lambda$. Contado puramente em avaliações de gradiente por exemplo, aumentar $b$ dentro desse regime linear não acelera nem desacelera o aprendizado.

<!--en:d3283d1c-->
O que torna os minilotes essenciais é a **amortização de hardware**. Cada atualização de parâmetros incorre em sobrecusto fixo de despacho em Python e lançamento de kernels independente de $b$, e processadores vetoriais (CPUs e GPUs) avaliam $b$ exemplos em paralelo lendo os pesos do modelo da memória apenas uma vez (:numref:`chap_performance`). Para medir tanto o tempo de relógio por época quanto a perda em função dos exemplos processados no conjunto de dados de aerofólios, `train_sgd` executa o SGD em minilote na regressão linear a partir de $\mathbf{w} = \mathbf{0}$ e retorna a perda no conjunto completo após cada atualização junto com os segundos por época:

<!--en:6ab9e743-->
Executamos agora `train_sgd` em $b \in \{1, 10, 100\}$ com razão fixa $\eta / b = 0.005$, ao lado da descida de gradiente em lote completo ($b = 1{,}500$ em $\eta = 0.9 < 2/L \approx 0.95$):

<!--en:70bea9ba-->
Traçar a perda de treinamento contra o total de exemplos processados ($b \times \text{updates}$) sobrepõe a eficiência amostral dos quatro tamanhos de lote:

<!--en:3d53bde8-->
Uma atualização em $b = 100$ exemplos leva aproximadamente o mesmo tempo de relógio que uma atualização em $b = 1$, tornando a época em $b = 100$ quase $50\text{--}100\times$ mais rápida enquanto acompanha exatamente a mesma curva de perda por exemplo processado. Observe também onde o escalonamento linear $\eta \propto b$ falha: manter $\eta / b = 0.005$ eleva a taxa de aprendizado em $b = 100$ para $\eta = 0.5$, ponto em que $\eta L = 0.5 \times 2.10 = 1.05$ já não é pequeno em comparação com $2$ (inflando o denominador $(2 - \eta\lambda)^{-1}$ na :eqref:`eq_sgd-noise-ball`), e qualquer tamanho de lote acima de $b \approx 190$ viola o teto de estabilidade $\eta < 2/L \approx 0.95$. Analisamos sistematicamente essa transição de tamanho crítico de lote na :numref:`sec_batch_size`.

<!--en:30ac03ff-->
## Resumo

<!--en:73a77c60-->
O SGD em minilote estima o gradiente a partir de $b$ exemplos, reduzindo a variância amostral a $\operatorname{tr}(\boldsymbol{\Sigma})/b$ (vezes $(n-b)/(n-1)$ na amostragem sem reposição) enquanto amortiza os custos de despacho por passo e de largura de banda de memória ao longo do minilote. Sob uma taxa de aprendizado constante $\eta$, as iteradas convergem para uma **bola de ruído** estacionária cuja variância por coordenada ao longo da curvatura $\lambda$ é $\frac{\eta\sigma^2}{b\lambda(2 - \eta\lambda)} \approx \frac{\eta\sigma^2}{2\lambda b}$, mais larga ao longo das direções mais planas. Somar as contribuições da perda quadrática em todos os modos cancela $\lambda$, deixando um **excesso de perda** estacionário esperado de $\mathbb{E}[f(\mathbf{x}_\infty)] - f(\mathbf{x}^\star) \approx \frac{\eta\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)}{4b}$ que se anula apenas quando o modelo interpola cada exemplo de treinamento no ótimo. Sempre que $\eta L \ll 1$, tanto o progresso transitório por exemplo quanto o piso estacionário de ruído dependem de $\eta$ e $b$ somente por meio de sua razão $\eta/b$, até que o aumento de $b$ com $\eta \propto b$ se aproxime do teto determinístico de curvatura $\eta < 2/L$.

<!--en:2294243a-->
## Exercícios

<!--en:62bf73a2-->
1. **Ruído como um conjunto aleatório de dados.** Mostre que `sgd_2d` em $f(\mathbf{x}) = 0.1 x_1^2 + 2x_2^2$ com ruído gaussiano de gradiente de variância unitária equivale ao SGD de exemplo único em $f(\mathbf{x}, \mathbf{w}) = 0.1 (x_1 - w_1)^2 + 2 (x_2 - w_2)^2$ com $\mathbf{w} \sim \mathcal{N}(\mathbf{0}, \mathbf{C})$, e determine a covariância $\mathbf{C}$.
   :exlabel:`ex_sgd-noise-dataset`

<!--en:7a1d1555-->
1. [code] **A constante de um cronograma $1/t$.** ● Para uma quadrática 1D de curvatura $\lambda$ sob ruído de gradiente de variância $\sigma^2$ e taxa de aprendizado $\eta_t = c / (t + t_0)$:
   :exlabel:`ex_sgd-one-over-t`
    1. Escreva a recursão exata para $e_t = \mathbb{E}[x_t^2]$ e substitua o ansatz assintótico $e_t \approx A/t$ para mostrar que $A = c^2 \sigma^2 / (2 c \lambda - 1)$ sempre que $c > 1/(2\lambda)$. Qual valor de $c$ minimiza $A$?
    1. Itere a recursão determinística para $e_t$ em $\lambda = 0.2, \sigma = 1$ a partir de $e_0 = 25$ com $t_0 = 20$ e $c \in \{1, 2.5, 5, 10\}$ até $t = 10^6$, traçando $t\,e_t$ contra $t$ em eixos log–log, e explique por que nenhum valor único de $c$ é simultaneamente ótimo tanto para $\lambda_1 = 0.2$ quanto para $\lambda_2 = 4$.

<!--en:f290484c-->
1. [code] **O fator de população finita e o reembaralhamento.**
    1. Seja $\mathbf{e}_i = \nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x})$. Usando $\sum_{i=1}^n \mathbf{e}_i = \mathbf{0}$, mostre que $\mathbb{E}_{i \neq j}[\mathbf{e}_i^\top \mathbf{e}_j] = -\operatorname{tr}\boldsymbol{\Sigma}/(n - 1)$ e deduza a :eqref:`eq_sgd-finite-population`. Verifique empiricamente a fórmula nos gradientes por exemplo `G` do conjunto de dados de aerofólios para $b \in \{10, 100, 500, 1000\}$ sorteados com e sem reposição.
       :exlabel:`ex_sgd-finite-population`
    1. Sorteie $n = 100$ vetores $\mathbf{w}_i$ da distribuição do Exercício :exref:`ex_sgd-noise-dataset` e compare trajetórias do SGD de 20 épocas amostradas com reposição contra o reembaralhamento por época em $\eta \in \{0.1, 0.01\}$.
       :exlabel:`ex_sgd-reshuffling`

<!--en:2ed4333a-->
1. [code] **Variância do gradiente durante o treinamento.** ●
   :exlabel:`ex_sgd-variance-training`
    1. No modelo linear de aerofólios, compare $\operatorname{tr}\boldsymbol{\Sigma}$ em $\mathbf{w} = \mathbf{0}$ contra $\mathbf{w} = \mathbf{w}^\star$.
    1. Treine um MLP ReLU de duas camadas ($64$ unidades ocultas) nos dados de aerofólios por $10$ épocas ($b = 10, \eta = 0.05$) e compare $\operatorname{tr}\boldsymbol{\Sigma}$ (decomposto entre `W1`, `b1`, `W2`, `b2`) na inicialização contra após o treinamento.

<!--en:9477e62a-->
1. [code] **Escalonamento do tamanho do lote e da taxa de aprendizado.** ● Fixe $\eta = 0.05$ em $b = 10$ no modelo de regressão linear de aerofólios e teste $b \in \{1, 10, 100, 1500\}$ tanto sob escalonamento linear ($\eta \propto b$) quanto sob escalonamento por raiz quadrada ($\eta \propto \sqrt{b}$). Explique quais configurações divergem usando $L = 2.10$, e calcule o excesso de perda estacionário exato ao longo de todos os $6$ autovetores de `H` usando a :eqref:`eq_sgd-noise-ball` para explicar por que $b = 100, \eta = 0.5$ apresenta um piso ligeiramente superior a $b = 10, \eta = 0.05$.
   :exlabel:`ex_sgd-batch-lr`

<!--en:4f71e3ad-->
[Discussões](https://d2l.discourse.group/t/497)

<!--en:57b439c6-->
[Discussões](https://d2l.discourse.group/t/1067)

<!--en:b0d9b1a2-->
Descida de Gradiente Estocástica e em Minilote<br>**gradientes amostrados · bola de ruído estacionária · decaimento de Robbins–Monro · variância em minilote · excesso de perda · vazão de hardware**

<!--en:f7d80d4e-->
::: {.slide title="Por Que a Descida de Gradiente em Lote Completo É Proibitiva"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:ecfa25ed-->
- **Explosão de custo em lote completo:** avaliar $\nabla f(\mathbf{x}) = \frac{1}{n}\sum_{i=1}^n \nabla f_i(\mathbf{x})$ no ImageNet ($n = 1.28\text{M}$) por $450{,}000$ atualizações exigiria $450{,}000$ passagens completas pelo conjunto de dados ($5{,}000\times$ mais computação do que $90$ épocas em $b = 256$).

<!--en:62baf0b6-->
- **Eficiência em minilote ($b = 256$):** estima a direção de descida a $1/5{,}000$ do custo por passo.

<!--en:bb8d9199-->
- **A contrapartida fundamental:** amostrar $b \ll n$ exemplos injeta **ruído de gradiente** que aprisiona iteradas com taxa constante em uma bola de ruído estacionária.

<!--en:4d9a9224-->
::: {.slide title="Gradientes Amostrados Não Viesados e a Decomposição do Ruído"}

<!--en:46ec1b9c-->
[Gradientes Estocásticos]{.kicker}

<!--en:b20edfdf-->
- **Estimador não viesado:** sortear $i \sim \text{Uniform}\{1, \ldots, n\}$ fornece $\mathbb{E}_i[\nabla f_i(\mathbf{x})] = \nabla f(\mathbf{x})$.

<!--en:4961d2a9-->
- **Decomposição sinal mais ruído:**
  $$\nabla f_i(\mathbf{x}_t) = \nabla f(\mathbf{x}_t) + \boldsymbol{\xi}_t, \qquad \mathbb{E}[\boldsymbol{\xi}_t \mid \mathbf{x}_t] = \mathbf{0}$$

<!--en:36725e0a-->
- **Ruído não nulo em $\mathbf{x}^\star$:** mesmo quando $\nabla f(\mathbf{x}^\star) = \mathbf{0}$, gradientes individuais têm $\nabla f_i(\mathbf{x}^\star) \neq \mathbf{0}$ sempre que os exemplos discordam, expulsando continuamente de $\mathbf{x}^\star$ as iteradas com taxa constante.

<!--en:9e8359a3-->
::: {.slide title="SGD no Vale: Descida Transitória rumo a uma Nuvem de Ruído"}

<!--en:b6f5ea38-->
[Simulação no Vale]{.kicker}

<!--en:d2043201-->
- Adicionar ruído gaussiano independente de variância unitária $\xi_1, \xi_2 \sim \mathcal{N}(0, 1)$ ao vale $f(\mathbf{x}) = 0.1x_1^2 + 2x_2^2$ ($\lambda_1 = 0.2, \lambda_2 = 4.0$) em $\eta = 0.1$ ao longo de $300$ passos revela duas fases:
  1. **Fase transitória (passos 1–100):** o gradiente determinístico $\|\nabla f(\mathbf{x})\|$ domina $\boldsymbol{\xi}$ e conduz a iterada de $(-5, -2)$ em direção a $(0, 0)$.
  2. **Fase estacionária (passos 100+):** perto da origem, $\|\nabla f(\mathbf{x})\|$ encolhe até o nível de ruído, aprisionando a iterada em uma nuvem alongada ao longo do eixo plano $x_1$.

<!--en:267e1984-->
::: {.slide title="Deduzindo a Variância Estacionária da Bola de Ruído"}

<!--en:d187213b-->
[Recursão do Segundo Momento]{.kicker}

<!--en:8dfc6501-->
- **Evolução ruidosa 1D ($x_{t+1} = (1 - \eta\lambda)x_t - \eta\xi_t$):** elevar ao quadrado e tomar a esperança ($\mathbb{E}[x_t\xi_t] = 0$) separa a contração determinística da injeção de ruído:
  $$\mathbb{E}\big[x_{t+1}^2\big] = (1 - \eta\lambda)^2\,\mathbb{E}\big[x_t^2\big] + \eta^2 \sigma^2$$

<!--en:d0335cd1-->
- **Equilíbrio estacionário ($0 < \eta < 2/\lambda$):** impor $\mathbb{E}[x_{t+1}^2] = \mathbb{E}[x_t^2] = \mathbb{E}[x_\infty^2]$ resulta na **bola de ruído**:
  $$\mathbb{E}\big[x_\infty^2\big] = \frac{\eta\,\sigma^2}{\lambda\,(2 - \eta\lambda)} \approx \frac{\eta\,\sigma^2}{2\lambda}$$

<!--en:0f26254b-->
::: {.slide title="Três Leis que Governam a Bola de Ruído Estacionária"}

<!--en:f3086122-->
[Interpretação Geométrica]{.kicker}

<!--en:ebec19d4-->
- **1. Teto de estabilidade preservado:** $(2 - \eta\lambda) \to 0$ quando $\eta \to 2/\lambda$; a variância explode no limite determinístico ($\eta < 0.5$ no vale).

<!--en:df1a209b-->
- **2. Escalonamento inverso com a curvatura ($\propto 1/\lambda$):** direções planas sofrem tanto decaimento transitório mais lento ($\eta\lambda$) quanto flutuações estacionárias mais amplas (variância $16\times$ maior ao longo de $\lambda_1 = 0.2$ do que de $\lambda_2 = 4.0$).

<!--en:48aa7909-->
- **3. Escalonamento linear em $\eta/b$:** para $\eta\lambda \ll 1$, a variância estacionária escala como $\frac{\eta\sigma^2}{2\lambda b}$; reduzir $\eta$ pela metade ou dobrar $b$ reduz a bola de ruído pela metade.

<!--en:bfa50525-->
::: {.slide title="Simulando 10 000 Execuções para Confirmar a Fórmula da Bola de Ruído"}

<!--en:63718f6d-->
[Verificação Empírica]{.kicker}

<!--en:2c6eef42-->
- Simulamos $10{,}000$ trajetórias independentes do SGD no vale ($\lambda_1 = 0.2, \lambda_2 = 4.0, \sigma^2 = 1$) por $2{,}000$ passos em $\eta = 0.1$ e $\eta = 0.05$:
  - Em $\eta = 0.1$: as variâncias medidas coincidem com $\frac{\eta}{\lambda(2-\eta\lambda)} = (0.2525, 0.0156)$ com erro inferior a $1\%$.
  - Em $\eta = 0.05$: a variância plana cai pela metade rumo a $0.1256$, enquanto a variância íngreme cai ligeiramente mais que a metade ($0.0156 \to 0.0069$) porque $2 - \eta\lambda_2$ aumenta de $1.6 \to 1.8$.

<!--en:b85b14de-->
::: {.slide title="Eliminando o Piso de Ruído: Condições de Robbins–Monro"}

<!--en:1ce1ae4f-->
[Tamanhos de Passo Decrescentes]{.kicker}

<!--en:ca14110b-->
- **Condições de Robbins–Monro (1951)** para convergência exata $\mathbf{x}_t \to \mathbf{x}^\star$ sob ruído:
  $$\sum_{t=1}^{\infty} \eta_t = \infty \qquad \text{and} \qquad \sum_{t=1}^{\infty} \eta_t^2 < \infty$$

<!--en:95f182c6-->
- **Orçamento infinito de deslocamento ($\sum \eta_t = \infty$):** alcança $\mathbf{x}^\star$ a partir de qualquer inicialização (violado pelo decaimento geométrico $\eta_0\gamma^t$, que congela precocemente).

<!--en:fc1a40a4-->
- **Ruído acumulado finito ($\sum \eta_t^2 < \infty$):** contrai a variância residual até zero (obtido por $\eta_t = \frac{c}{t+t_0}$ com decaimento $O(1/t)$ do EQM).

<!--en:f20670c4-->
::: {.slide title="Média em Minilote e a Lei 1/b de Redução de Variância"}

<!--en:9c96161c-->
[SGD em Minilote]{.kicker}

<!--en:198e994a-->
O SGD em minilote calcula a média do gradiente sobre $b$ exemplos $\mathcal{B}_t$ sorteados no passo $t$:

<!--en:147ba75f-->
- **Covariância do gradiente por exemplo:** seja $\boldsymbol{\Sigma}(\mathbf{x}) = \mathbb{E}_i\big[(\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x}))(\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x}))^\top\big]$ com variância total $\operatorname{tr}\boldsymbol{\Sigma} = \mathbb{E}_i\|\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x})\|^2$.

<!--en:9688de18-->
- **A variância escala como $1/b$:** para $b$ sorteios independentes com reposição, a covariância é dividida por $b$:
  $$\mathbb{E}\big\|\mathbf{g}_t - \nabla f(\mathbf{x}_t)\big\|^2 = \frac{\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}_t)}{b}$$

<!--en:d8e155e8-->
- **A invariância $\eta / b$ da bola de ruído:** substituir $\sigma^2 \leftarrow \sigma^2 / b$ na bola de ruído fornece $\mathbb{E}[x_\infty^2] \approx \frac{\eta}{b}\cdot\frac{\sigma^2}{2\lambda}$ para $\eta\lambda \ll 1$: **dobrar $b$ e reduzir $\eta$ pela metade produzem exatamente a mesma bola de ruído estacionária**.

<!--en:87dbd50d-->
::: {.slide title="Excesso de Perda Estacionário: Por Que a Curvatura se Cancela"}

<!--en:423e5cf1-->
[Onde o Treinamento Estagna]{.kicker}

<!--en:7f25f273-->
- **Variância por coordenada vs. curvatura da perda:** ao longo do autovetor $k$ (curvatura $\lambda_k$, variância de ruído $\sigma_k^2$), a variância estacionária dos parâmetros é $v_k \approx \frac{\eta\sigma_k^2}{2\lambda_k b}$.

<!--en:50224b03-->
- **Cancelamento exato de $\lambda_k$:** multiplicar por $\frac{1}{2}\lambda_k$ na perda quadrática cancela $\lambda_k$ em todos os modos: $\frac{1}{2}\lambda_k v_k = \frac{\eta\sigma_k^2}{4b}$.

<!--en:015bf6a1-->
- **Excesso de perda total livre de curvatura:** somar sobre todos os $d$ modos ($\sum_k \sigma_k^2 = \operatorname{tr}\boldsymbol{\Sigma}$) fornece:
  $$\mathbb{E}\big[f(\mathbf{x}_\infty)\big] - f(\mathbf{x}^\star) \approx \frac{\eta\,\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)}{4b}$$

<!--en:ffc1f205-->
::: {.slide title="Testando o Excesso de Perda no Conjunto de Dados de Aerofólios da NASA"}

<!--en:c4757c7b-->
[Medições Exatas em Dados]{.kicker}

<!--en:c6d27dc6-->
- No conjunto padronizado de dados de ruído próprio de aerofólios da NASA ($n = 1{,}500$ exemplos de túnel de vento, $5$ atributos $+ 1$ viés $= 6$ pesos), a regressão linear com perda quadrática possui hessiana e minimizador $\mathbf{w}^\star$ exatos em forma fechada:
  $$\mathbf{H} = \frac{1}{n}\mathbf{X}^\top\mathbf{X}$$

<!--en:df5be1be-->
- O maior autovalor é $L = \lambda_{\max}(\mathbf{H}) \approx 2.10$, e avaliar todos os $1{,}500$ gradientes por exemplo $\mathbf{g}_i = (\mathbf{x}_i^\top\mathbf{w}^\star - y_i)\mathbf{x}_i$ em $\mathbf{w}^\star$ fornece $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{w}^\star) \approx 3.24$.

<!--en:4d263c37-->
::: {.slide title="O Excesso de Perda Medido Coincide com η tr Σ / (4b) nos Dados"}

<!--en:1915288f-->
[Teoria vs. Experimento]{.kicker}

<!--en:42cb59b7-->
- Com tamanho de lote $b = 10$ e $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{w}^\star) = 3.24$, nossa fórmula prevê:
  - Em $\eta = 0.05$: $\frac{0.05 \times 3.24}{4 \times 10} \approx 0.0041$ acima de $f(\mathbf{w}^\star) \approx 0.242$.
  - Em $\eta = 0.025$: $\frac{0.025 \times 3.24}{4 \times 10} \approx 0.0020$.

<!--en:6ae7b80d-->
- A média sobre $400$ execuções independentes do SGD em minilote ao longo da terceira época confirma concordância dentro de $2 \times 10^{-4}$.

<!--en:c57986b6-->
::: {.slide title="O Regime Interpolador vs. o Regime Limitado por Ruído"}

<!--en:e1123082-->
[Quando a Bola de Ruído Desaparece?]{.kicker}

<!--en:85d7b249-->
A fórmula do excesso de perda $\mathbb{E}[f(\mathbf{x}_\infty)] - f(\mathbf{x}^\star) \approx \frac{\eta\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)}{4b}$ revela dois regimes de treinamento fundamentalmente distintos, dependendo de os exemplos concordarem ou não em $\mathbf{x}^\star$:

<!--en:bf8da6ba-->
| Regime de treinamento | Gradientes por exemplo em $\mathbf{x}^\star$ | Traço de ruído $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)$ | Comportamento do SGD com taxa constante | Exemplo em aprendizado profundo |

<!--en:6dc0a6f1-->
| **Regime subparametrizado / rótulos ruidosos** | Os exemplos discordam ($\nabla f_i(\mathbf{x}^\star) \neq \mathbf{0}$, apenas $\frac{1}{n}\sum_i \nabla f_i(\mathbf{x}^\star) = \mathbf{0}$) | $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star) > 0$ | Estagna no excesso de perda $\frac{\eta\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)}{4b}$; **exige decaimento $\eta_t \to 0$** | Regressão de aerofólios; pré-treinamento de LLMs em passagem única sobre corpora massivos |

<!--en:e7b9fa1b-->
| **Regime interpolador** | O modelo ajusta exatamente todos os exemplos de treinamento ($\nabla f_i(\mathbf{x}^\star) = \mathbf{0}$ para todo $i$) | $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star) = 0$ | A bola de ruído encolhe automaticamente quando $\mathbf{x}_t \to \mathbf{x}^\star$; **converge geometricamente** | Classificadores sobreparametrizados treinados por muitas épocas até perda zero |

<!--en:a7f174fd-->
::: {.slide title="Amostragem sem Reposição e Reembaralhamento Aleatório"}

<!--en:dfb30e84-->
[Carregadores Práticos de Dados]{.kicker}

<!--en:ac1fa555-->
Carregadores reais de dados não sorteiam minilotes com reposição; eles permutam aleatoriamente os $n$ exemplos a cada época e os fatiam em minilotes disjuntos de tamanho $b$:

<!--en:e094aaa5-->
- **Correção de variância para população finita:** como os $n$ erros de gradiente por exemplo somam zero ($\sum_{i=1}^n (\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x})) = \mathbf{0}$), exemplos distintos em um minilote apresentam leve correlação negativa ($\mathbb{E}_{i \neq j}[\mathbf{e}_i^\top \mathbf{e}_j] = -\frac{\operatorname{tr}\boldsymbol{\Sigma}}{n-1}$), escalando a variância por:
  $$\mathbb{E}\big\|\mathbf{g}_t - \nabla f(\mathbf{x}_t)\big\|^2 = \frac{\operatorname{tr}\boldsymbol{\Sigma}}{b}\cdot\frac{n - b}{n - 1}$$

<!--en:db5bdb52-->
- **Verificações nos limites:** em $b = 10, n = 1{,}500$, o fator vale $0.994 \approx 1$; em $b = n$, a variância se anula ($0$) conforme exigido para a descida de gradiente em lote completo.

<!--en:107558b7-->
- **Cancelamento no nível da época:** ao longo de uma passagem completa de $n/b$ passos, o reembaralhamento aleatório força os erros de gradiente de primeira ordem a somarem zero na época, encolhendo ainda mais a bola de ruído estacionária em valores pequenos de $\eta$ (Mishchenko et al., 2020).

<!--en:d3382b4a-->
::: {.slide title="Amortização de Hardware: 100 Exemplos Custam o Mesmo que 1"}

<!--en:c3911eda-->
[Benchmark de Vazão]{.kicker}

<!--en:90a213a1-->
- Cada atualização do otimizador paga sobrecustos fixos de despacho em Python, grafo de autograd e lançamento de kernels, além de leituras dos pesos na memória independentes de $b$.

<!--en:af3a9895-->
- No conjunto de dados de aerofólios de $1{,}500$ exemplos com $\eta / b = 0.005$ fixo:
  - $b = 1$ ($1{,}500$ atualizações/época) e $b = 100$ ($15$ atualizações/época) levam ambos cerca de um milissegundo *por atualização*, tornando $b = 100$ **$50\text{--}100\times$ mais rápido por época**.

<!--en:7298dff2-->
::: {.slide title="Eficiência Amostral e Onde o Escalonamento Linear η ∝ b Falha"}

<!--en:f1f4a44f-->
[Progresso por Exemplo]{.kicker}

<!--en:ac28137c-->
- **Por que as curvas de lote pequeno se sobrepõem:** com $\eta / b = 0.005$ fixo e $\eta\lambda \ll 1$, $b$ passos à taxa $\eta/b$ contraem por $(1 - \eta\lambda/b)^b \approx 1 - \eta\lambda$, igualando um passo de tamanho $\eta$ por exemplo processado.

<!--en:bc88d1be-->
- **Ruptura perto do teto de curvatura $2/L$:**
  - Em $b = 100$, $\eta = 0.5$ resulta em $\eta L = 0.5 \times 2.10 = 1.05$, inflando o denominador da bola de ruído $(2 - \eta L)^{-1}$ e elevando ligeiramente a perda da última época ($0.248$ vs. $0.246$).
  - Acima de $b_{\max} = \frac{2/L}{0.005} \approx 190$, o escalonamento linear viola $\eta < 2/L \approx 0.95$ e diverge.

<!--en:de4be7ab-->
::: {.slide title="Teste de Conceitos: Bola de Ruído, Excesso de Perda e Tamanho do Lote"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:fdbfa154-->
Calcule o resultado em cada cenário do SGD em minilote:

<!--en:31577dd3-->
1. **Quadruplicando o tamanho do lote:** no regime de passos pequenos ($\eta\lambda \ll 1$), se você aumentar o tamanho do lote de $b = 16$ para $b = 64$ mantendo $\eta$ fixa, por qual fator muda o excesso de perda estacionário? E se você também escalar $\eta$ em $4\times$?

<!--en:f0898de7-->
2. **Bola de ruído anisotrópica vs. excesso de perda isotrópico:** no vale ($\lambda_1 = 0.2, \lambda_2 = 4.0$) com variância igual de ruído de gradiente $\sigma_1^2 = \sigma_2^2 = 1$, qual é a razão entre as variâncias estacionárias das coordenadas $\mathbb{E}[x_{\infty,1}^2] / \mathbb{E}[x_{\infty,2}^2]$ para $\eta$ pequeno, e qual é a razão entre suas contribuições para o excesso de perda?

<!--en:9fba46c1-->
3. **Teto do escalonamento linear:** se uma superfície de perda tem curvatura máxima $L = 5.0$ e você calibra $\eta = 0.02$ em $b = 8$ ($\eta/b = 0.0025$), em qual tamanho de lote $b$ o escalonamento linear $\eta = 0.0025\,b$ atinge o limite determinístico de estabilidade $2/L$?

<!--en:7715016c-->
::: {.slide title="Teste de Conceitos: Bola de Ruído, Excesso de Perda e Tamanho do Lote (Respostas)"}

<!--en:929b7671-2-->
[Verifique Seu Entendimento]{.kicker}

<!--en:557b98b6-->
**Respostas:**

<!--en:3122394b-->
1. Manter $\eta$ fixa reduz o excesso de perda $\frac{\eta\operatorname{tr}\boldsymbol{\Sigma}}{4b}$ em **$4\times$**; escalar $\eta$ em $4\times$ mantém $\eta / b$ constante, deixando o excesso de perda **inalterado** (enquanto atinge o piso em $4\times$ menos atualizações).

<!--en:e619d524-->
2. A variância por coordenada escala como $1/\lambda$, logo $\mathbb{E}[x_{\infty,1}^2]/\mathbb{E}[x_{\infty,2}^2] \approx 4.0 / 0.2 =$ **$20\times$ mais ampla** ao longo de $x_1$; no excesso de perda $\frac{1}{2}\lambda_k \mathbb{E}[x_{\infty,k}^2] \approx \frac{\eta\sigma_k^2}{4b}$, $\lambda_k$ se cancela e ambos os eixos contribuem **igualmente ($1:1$)**.

<!--en:4cecfc85-->
3. O limite de estabilidade é $2/L = 2/5.0 = 0.4$, que o escalonamento linear atinge em **$b = 0.4 / 0.0025 = 160$ exemplos**.

<!--en:faf2dff9-->
::: {.slide title="Resumo: Descida de Gradiente Estocástica e em Minilote"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:65666ad7-->
| Grandeza / lei | Fórmula matemática | Dependência de escala | Implicação prática |

<!--en:c779ed4a-->
| **Variância do gradiente em minilote** | $\mathbb{E}\|\mathbf{g}_t - \nabla f\|^2 = \frac{\operatorname{tr}\boldsymbol{\Sigma}}{b}\frac{n-b}{n-1}$ | Variância $\propto 1/b$; desvio padrão $\propto 1/\sqrt{b}$ | Um lote $100\times$ maior reduz o desvio padrão do erro em $10\times$ |

<!--en:190a72fa-->
| **Bola de ruído estacionária** | $\mathbb{E}[x_\infty^2] = \frac{\eta\sigma^2}{b\lambda(2 - \eta\lambda)} \approx \frac{\eta\sigma^2}{2\lambda b}$ | Escala com a razão $\eta/b$ e inversamente com a curvatura $\lambda$ | Direções planas flutuam ao longo do maior raio nos parâmetros |

<!--en:4f616e47-->
| **Excesso de perda estacionário** | $\mathbb{E}[f(\mathbf{x}_\infty)] - f(\mathbf{x}^\star) \approx \frac{\eta\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)}{4b}$ | A curvatura $\lambda_k$ se cancela; proporcional a $\eta/b$ e $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)$ | Anula-se em modelos interpoladores ($\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)=0$); exige decaimento da taxa de aprendizado caso contrário |

<!--en:fb727913-->
| **Condições de Robbins–Monro** | $\sum_t \eta_t = \infty,\; \sum_t \eta_t^2 < \infty$ | $\eta_t = c/(t+t_0)$ resulta em $\mathbb{E}\|\mathbf{x}_t - \mathbf{x}^\star\|^2 = O(1/t)$ | Orçamento infinito de deslocamento + variância acumulada finita de ruído |

<!--en:1bb7e23e-->
| **Regime de escalonamento linear** | $\eta(b) \propto b$ para $\eta L \ll 2$ | Mesmo progresso por exemplo e mesmo piso de ruído com $\eta/b$ fixo | Amortiza o sobrecusto por passo no hardware paralelo até $b_{\text{crit}}$ (§{sec_batch_size}) |
