<!--en:641953e1-->
# Generalização em Aprendizado Profundo

<!--en:d6e3203f-->
Na :numref:`sec_generalization_basics`, um polinômio de grau 19 com $20$ parâmetros interpolou $20$ pontos ruidosos e explodiu nos dados de teste. Pela intuição clássica, nosso MLP no Fashion-MNIST na :numref:`sec_mlp-implementation`, com $203{,}530$ parâmetros para $60{,}000$ imagens de treinamento ($3.4$ parâmetros por imagem), deveria sofrer sobreajuste severo, especialmente se treinado até interpolar cada imagem de treinamento. Ainda assim, ele alcançou $\sim 87\%$ de acurácia em imagens não vistas. E, como veremos abaixo, a mesma arquitetura recebendo apenas $1{,}000$ imagens de treinamento e levada a $100\%$ de acurácia de treinamento ainda classifica corretamente cerca de $80\%$ das imagens não vistas.

<!--en:9eb3bf99-->
Compreender por que redes fortemente sobreparametrizadas generalizam é um dos problemas abertos centrais do aprendizado de máquina moderno. Nesta seção, combinamos experimentos controlados com resultados exatos em modelos tratáveis para desvendar quatro peças fundamentais desse quebra-cabeça:

<!--en:252d352b-->
1. **Memorização de rótulos aleatórios:** MLPs padrão atingem facilmente $100\%$ de acurácia de treinamento em rótulos completamente aleatórios :cite:`zhang2021understanding`, provando que cotas clássicas de capacidade independentes da distribuição (como a dimensão VC) não conseguem explicar sua generalização em rótulos reais.

<!--en:2960a683-->
2. **Descida dupla:** varrer a largura do modelo além do limiar de interpolação $h = n$ revela um pico no erro de teste em $h = n$ (em que a matriz de características é quase singular), seguido por uma *segunda descida* à medida que parâmetros extras permitem interpoladores de menor norma :cite:`Belkin.Hsu.Ma.ea.2019`.

<!--en:749683d0-->
3. **Viés implícito da descida de gradiente:** entre infinitas soluções de perda zero, a descida de gradiente seleciona automaticamente o interpolador de norma mínima sob perda quadrática e o separador de margem máxima sob perda logística :cite:`Soudry.Hoffer.Nacson.ea.2018`.

<!--en:847ab152-->
4. **Aprendizado limpo primeiro e parada antecipada:** em conjuntos de dados ruidosos, a descida de gradiente ajusta padrões estruturados limpos muito antes de memorizar rótulos corrompidos :cite:`Arpit.Jastrzebski.Ballas.ea.2017`, tornando a *parada antecipada* um regularizador potente.

<!--en:0083e8bb-->
## Memorização e Capacidade

<!--en:3ed959a8-->
### Rótulos Aleatórios

<!--en:ff98899d-->
Para testar a capacidade bruta de memorização seguindo :citet:`zhang2021understanding`, sorteamos $2{,}000$ imagens de treinamento do Fashion-MNIST ($1{,}000$ para treinamento e $1{,}000$ para validação) e $2{,}000$ imagens de teste, definimos os utilitários `ArrayData` e `Tracker` junto com um `MLP` de 256 unidades inicializado por He e treinamos por 200 épocas uma vez nos rótulos verdadeiros (`fraction=0`) e outra vez em rótulos completamente aleatórios (`fraction=1`):

<!--en:6639dbaf-->
Dois utilitários leves simplificam os experimentos a seguir: `ArrayData` encapsula arrays NumPy em minilotes embaralhados, e `Tracker` herda de `Trainer` para registrar a acurácia época a época em um dicionário arbitrário de conjuntos de dados nomeados.

<!--en:bee31f7e-->
Nosso modelo é o mesmo MLP ReLU de 256 unidades da :numref:`sec_mlp-implementation`, aprimorado com a inicialização de He (:numref:`subsec_he_init`) no lugar de `std=0.01` para que o treinamento avance de imediato desde a época 1 (com vieses nulos e entradas pré-achatadas).

<!--en:48189174-->
Agora definimos `corrupt(y, fraction, rng)` para substituir cada rótulo de treinamento por uma classe uniforme aleatória em $\{0, \ldots, 9\}$ com probabilidade `fraction`, treinamos `MLP(num_hiddens=256, lr=0.1)` por $200$ épocas em `fraction = 0` (rótulos verdadeiros) e `fraction = 1` (rótulos puramente aleatórios) e traçamos as trajetórias de acurácia de treinamento e de teste:

<!--en:03e58df0-->
Observe o que as duas execuções demonstram:

<!--en:18ad0d53-->
- Nos **rótulos verdadeiros**, a acurácia de treinamento atinge $100\%$ em 60–90 épocas enquanto a acurácia de teste se estabiliza acima de $80\%$ (mesmo com apenas $1{,}000$ imagens de treinamento).

<!--en:fd3c32cc-->
- Em **rótulos completamente aleatórios**, exatamente a mesma arquitetura e o mesmo otimizador ainda atingem $100\%$ de acurácia de treinamento (levando um pouco mais de tempo, $\sim 120$–$150$ épocas), enquanto a acurácia de teste permanece nos $10\%$ do acaso.

<!--en:43366802-->
### Limites das Cotas de Capacidade e Viés Indutivo

<!--en:a90b446d-->
Como nosso MLP alcança erro de treinamento zero ($\epsilon_{\mathcal{S}}(f) = 0$) em rótulos aleatórios onde o erro populacional verdadeiro é $\epsilon(f) = 0.90$, *qualquer* cota independente da distribuição da forma $\epsilon(f) \leq \epsilon_{\mathcal{S}}(f) + B(\mathcal{F}, n, \delta)$ que dependa apenas da classe de hipóteses $\mathcal{F}$ precisa satisfazer $B(\mathcal{F}, n, \delta) \geq 0.90$, tornando-se vácua também nos rótulos reais (Exercício :exref:`ex_generalization-deep-complexity`).

<!--en:f8ea95b9-->
Pelo *teorema do não há almoço grátis* :cite:`Wolpert.1996`, nenhum algoritmo de aprendizado pode generalizar em todas as distribuições; a generalização depende de o *viés indutivo* do algoritmo — qual função interpoladora ele prefere entre infinitas opções — corresponder à estrutura dos dados reais, assim como um classificador de 1-vizinho mais próximo interpola $100\%$ dos seus dados de treinamento e ainda assim generaliza bem sempre que entradas próximas compartilham rótulos :cite:`Cover.Hart.1967`.

<!--en:60598fcf-->
## Descida Dupla

<!--en:2b6cd1b4-->
### O Limiar de Interpolação e o Condicionamento

<!--en:c79c8e74-->
O que acontece quando aumentamos a largura $h$ do modelo logo além do tamanho amostral $n$? Vamos testar um modelo tratável de *características aleatórias* :cite:`Rahimi.Recht.2007`: congelamos uma primeira camada inicializada por He $\mathbf{W}^{(1)} \in \mathbb{R}^{784 \times 10000}$ sobre nossas $n = 1{,}000$ imagens de treinamento centralizadas para pré-computar $10{,}000$ características ReLU aleatórias `H` e `H_test`, codificamos os rótulos como uma matriz *one-hot* `Y` e definimos `error(H, W2, y)`:

<!--en:63bf0de5-->
Varremos agora a largura oculta `h` ao longo de 15 valores de $50$ a $10{,}000$, ajustando os pesos de saída $\mathbf{W}^{(2)} \in \mathbb{R}^{h \times 10}$ nas primeiras `h` colunas de características `H[:, :h]` por mínimos quadrados de norma mínima (`np.linalg.lstsq`), enquanto registramos o menor valor singular `s_min[h]` e a norma de Frobenius `norm[h]`:

<!--en:d3163073-->
Esta é a célebre curva de *descida dupla* :cite:`Belkin.Hsu.Ma.ea.2019`:

<!--en:693834c8-->
1. **Curva em U clássica ($h < n$):** o erro de teste cai de $\sim 30\%$ em $h = 50$ para $\sim 23\%$ por volta de $h = 200$, e então dispara para $\sim 90\%$ exatamente no *limiar de interpolação* $h = n = 1{,}000$.

<!--en:702d0898-->
2. **Segunda descida ($h > n$):** à medida que $h$ cresce além de $n = 1{,}000$ até $10{,}000$, todos os modelos interpolam o conjunto de treinamento e, ainda assim, o erro de teste despenca de volta para $\sim 20\%$, superando o melhor modelo subparametrizado.

<!--en:806231fe-->
Por que o erro de teste apresenta um pico tão abrupto em $h = n$ e se recupera para $h \gg n$? Vamos inspecionar o menor valor singular $s_{\min}$ de $\mathbf{H}_{:, :h}$ e a norma de Frobenius $\|\mathbf{W}^{(2)}\|_{\textrm{F}}$:

<!--en:f2d17f43-->
Em $h = n = 1{,}000$, $\mathbf{H}$ é uma matriz quadrada de $1000 \times 1000$ com um menor valor singular $s_{\min}$ minúsculo, de modo que a única inversa exata $\mathbf{H}^{-1}\mathbf{Y}$ divide o ruído de rótulos por $s_{\min}$ e faz $\|\mathbf{W}^{(2)}\|_{\textrm{F}}$ explodir para a casa das centenas ou mais. Para $h \gg n$, as colunas extras abrem um subespaço $(h - n)$-dimensional de interpoladores exatos, permitindo que a solução de *norma mínima* evite direções mal condicionadas e reduza $\|\mathbf{W}^{(2)}\|_{\textrm{F}}$ até $\sim 2$. De fato, mantendo $h = 1{,}000$ fixo, dobrar o conjunto de treinamento de $n = 500$ para $n = 1{,}000$ coloca o ajuste não regularizado exatamente sobre o precipício $h = n$ e eleva o erro de teste de $\sim 30\%$ para $85\text{--}90\%$:

<!--en:4cab65f5-->
## Viés Implícito da Descida de Gradiente

<!--en:407a21a4-->
A segunda descida acima dependeu de `lstsq` escolher o interpolador de *norma mínima* entre infinitas soluções de perda zero. Notavelmente, a descida de gradiente traz exatamente essa preferência embutida — um *viés implícito* (ou *regularização implícita*) que opera mesmo sem nenhum termo de penalidade explícito.

<!--en:e6918419-->
### Interpolação de Norma Mínima sob Perda Quadrática

<!--en:f0ff2f79-->
Para um sistema linear sobreparametrizado $\mathbf{H}\mathbf{w} = \mathbf{y}$ ($h > n$, posto de linha completo), o único interpolador de norma mínima é $\mathbf{w}^\star = \mathbf{H}^\top(\mathbf{H}\mathbf{H}^\top)^{-1}\mathbf{y}$.

<!--en:6f79f12a-->
**Proposição.** A descida de gradiente em $L(\mathbf{w}) = \frac{1}{2}\|\mathbf{H}\mathbf{w} - \mathbf{y}\|_2^2$ inicializada em $\mathbf{w}_0 = \mathbf{0}$ (com um tamanho de passo convergente) converge para o interpolador de norma mínima $\mathbf{w}^\star$.

<!--en:62e29c84-->
**Demonstração.** Todo gradiente $\nabla L(\mathbf{w}) = \mathbf{H}^\top(\mathbf{H}\mathbf{w} - \mathbf{y})$ pertence ao espaço-linha de $\mathbf{H}$. Partindo de $\mathbf{w}_0 = \mathbf{0}$, toda iterada $\mathbf{w}_t$, e portanto o limite $\mathbf{w}_{\infty} = \mathbf{H}^\top\mathbf{a}$, permanece no espaço-linha de $\mathbf{H}$ (:numref:`fig_mdl-mlp-min-norm`). Como $\mathbf{H}\mathbf{w}_{\infty} = \mathbf{H}\mathbf{H}^\top\mathbf{a} = \mathbf{y}$, temos $\mathbf{a} = (\mathbf{H}\mathbf{H}^\top)^{-1}\mathbf{y}$ e $\mathbf{w}_{\infty} = \mathbf{w}^\star$. Qualquer outro interpolador $\mathbf{w}^\star + \mathbf{v}$ satisfaz $\mathbf{H}\mathbf{v} = \mathbf{0}$ (logo $\mathbf{v} \perp \mathbf{w}^\star$) e possui norma estritamente maior $\|\mathbf{w}^\star\|_2^2 + \|\mathbf{v}\|_2^2$. $\blacksquare$

<!--en:3127daa2-->
![A descida de gradiente em uma equação linear subdeterminada $\mathbf{h}^\top\mathbf{w} = y$ move-se estritamente perpendicular ao hiperplano de soluções; assim, partir de $\mathbf{0}$ (azul) atinge a solução de norma mínima $\mathbf{w}^\star$, enquanto partir de $\mathbf{w}_0 \neq \mathbf{0}$ (laranja) preserva a componente no espaço nulo de $\mathbf{w}_0$.](../img/mdl-mlp-min-norm.svg)

<!--en:b74f1d51-->
Vamos verificar numericamente essa proposição em $20$ equações com $100$ incógnitas, comparando $\mathbf{w}_0 = \mathbf{0}$ com uma inicialização aleatória:

<!--en:f71ad080-->
### Classificação de Margem Máxima sob Perda Logística

<!--en:13a028a2-->
Em dados de classificação binária linearmente separáveis ($y_i \in \{-1, +1\}$) sob a perda logística (entropia cruzada) $\sum_i \log(1 + \exp(-y_i \mathbf{w}^\top\mathbf{x}_i))$, temos $\|\mathbf{w}_t\|_2 \to \infty$ quando $t \to \infty$, e :citet:`Soudry.Hoffer.Nacson.ea.2018` provaram que a *direção* $\mathbf{w}_t / \|\mathbf{w}_t\|_2$ converge (a uma taxa de $1/\log t$) para o *separador de margem máxima* da SVM de margem rígida (:numref:`fig_mdl-mlp-max-margin`), pois os vetores de suporte com as menores margens dominam a cauda com decaimento exponencial de $\log(1 + e^{-m})$ (veja o Exercício :exref:`ex_generalization-deep-implicit-bias` para entender como o reescalonamento entre camadas complica margens baseadas na norma dos parâmetros em redes ReLU multicamadas).

<!--en:15bbbbb2-->
![A descida de gradiente na regressão logística linearmente separável gira $\mathbf{w}_t / \|\mathbf{w}_t\|_2$ em direção ao hiperplano de margem máxima (esquerda) a uma taxa logarítmica que continua muito depois de a acurácia de treinamento atingir $100\%$ (direita).](../img/mdl-mlp-max-margin.svg)

<!--en:99fdd486-->
## Parada Antecipada

<!--en:fcf4a76f-->
Mesmo quando um MLP possui capacidade suficiente para memorizar rótulos corrompidos, a descida de gradiente aprende *padrões estruturados limpos primeiro* e memoriza o *ruído de rótulos muito depois* :cite:`Arpit.Jastrzebski.Ballas.ea.2017`. Vamos corromper $20\%$ dos rótulos em nosso conjunto de treinamento de $1{,}000$ imagens e acompanhar separadamente a acurácia nos exemplos de treinamento limpos, nos exemplos de treinamento com rótulo incorreto (avaliados contra seus rótulos corrompidos) e nas $1{,}000$ imagens limpas de validação ao longo de 200 épocas:

<!--en:e81d015c-->
Na época 20, o MLP acerta mais de $80\%$ das imagens de treinamento limpas enquanto memoriza menos de $20\%$ dos rótulos corrompidos, e a acurácia de validação atinge seu pico nessa janela inicial antes que a memorização de ruído nas épocas finais a derrube. A *parada antecipada*, que interrompe o treinamento assim que o desempenho de validação deixa de melhorar por uma janela de *paciência* especificada (Exercício :exref:`ex_generalization-deep-patience`) e restaura o melhor ponto de verificação de validação, recupera vários pontos percentuais de acurácia de teste enquanto economiza processamento (e, em mínimos quadrados lineares, atua de modo análogo ao decaimento de pesos $\ell_2$; veja o Exercício :exref:`ex_generalization-deep-early-stopping-ridge`):

<!--en:bb6d2653-->
Uma exceção célebre à parada antecipada é o *grokking* :cite:`Power.Burda.Edwards.ea.2022` (:numref:`fig_grokking`, Exercício :exref:`ex_generalization-deep-grokking`), em que redes treinadas com decaimento de pesos em pequenas tarefas algorítmicas (como adição modular) memorizam rapidamente a tabela de treinamento enquanto a acurácia de validação permanece próxima ao acaso por um tempo $100\times$ maior antes de saltar repentinamente para $100\%$.

<!--en:e316326b-->
![Grokking (:citet:`Power.Burda.Edwards.ea.2022`): na aritmética modular, a acurácia de treinamento satura em $\sim 10^3$ passos, enquanto a acurácia de validação salta para a generalização apenas após $\sim 10^5$ passos.](../img/mdl-mlp-grokking.svg)

<!--en:30ac03ff-->
## Resumo

<!--en:65b03958-->
Redes neurais sobreparametrizadas podem memorizar rótulos completamente aleatórios enquanto generalizam bem em dados estruturados, tornando vácuas as cotas de capacidade independentes da distribuição e transferindo o ônus da explicação para o viés indutivo. Em mínimos quadrados com características aleatórias, o erro de teste dispara no limiar de interpolação $h = n$, em que um menor valor singular $s_{\min}(\mathbf{H})$ minúsculo infla $\|\mathbf{W}^{(2)}\|$, e desce uma segunda vez para $h \gg n$ à medida que a interpolação de norma mínima distribui os pesos entre características redundantes. Notavelmente, a descida de gradiente a partir do zero encontra esse interpolador de norma mínima automaticamente sob perda quadrática e converge em direção para o separador de margem máxima sob perda logística. Como a descida de gradiente também ajusta padrões coerentes antes de memorizar rótulos corrompidos, a parada antecipada em um conjunto de validação funciona como um regularizador simples e eficaz.

<!--en:2294243a-->
## Exercícios

<!--en:6e0d4f0a-->
1. **Limites de medidas de complexidade.** Considere uma cota de generalização válida para toda distribuição de dados: com probabilidade de pelo menos $1 - \delta$ sobre o sorteio de $n$ exemplos de treinamento, todo classificador $f$ em uma classe $\mathcal{F}$ satisfaz

    $$\epsilon(f) \leq \epsilon_\mathcal{S}(f) + B(\mathcal{F}, n, \delta).$$

    Aqui $\epsilon(f)$ é o erro populacional, $\epsilon_\mathcal{S}(f)$ é o erro de treinamento e o termo $B$ depende apenas de $\mathcal{F}$, $n$ e $\delta$, tal como o termo $c\sqrt{(v + \log(1/\delta))/n}$ da cota VC. O texto aplicou o argumento dos rótulos aleatórios contra tal cota para 1000 imagens.
    1. Suponha que o treinamento também encontre um membro de $\mathcal{F}$ com erro de treinamento zero em todas as 60 000 imagens de treinamento do Fashion-MNIST quando seus rótulos são sorteados uniformemente ao acaso, como :citet:`zhang2021understanding` observaram para classificadores de imagens. Que cota inferior sobre $B(\mathcal{F}, 60{,}000, \delta)$ decorre disso, e o que a cota garante então para a rede treinada nos rótulos verdadeiros?
    1. Muitas cotas posteriores permitem que o segundo termo dependa do classificador retornado pelo treinamento, por exemplo por meio da norma de seus pesos ou de suas margens nos exemplos de treinamento. Qual etapa do argumento deixa de valer? O que tal grandeza precisa fazer na execução com rótulos aleatórios para que a cota diga algo útil sobre os rótulos verdadeiros?
   :exlabel:`ex_generalization-deep-complexity`

<!--en:6c2fa552-->
1. [code] **Parada baseada em paciência.** `FashionMNIST` utiliza o conjunto de teste do Fashion-MNIST como dados de validação; portanto, reserve em vez disso 10 000 imagens de treinamento como conjunto de validação. Treine um MLP com uma camada oculta de 256 unidades, como na :numref:`sec_mlp-implementation`, nas imagens restantes por um número fixo de épocas grande o suficiente para provocar sobreajuste, e registre a perda de validação e a acurácia de teste após cada época. Uma regra de paciência com tolerância $\theta$ e paciência $k$ interrompe assim que a perda de validação deixa de superar seu melhor valor por mais de $\theta$ durante $k$ épocas consecutivas. Em seguida, ela retém os parâmetros da época com a menor perda de validação até então.
    1. Fixe $\theta$ e aplique a regra às curvas registradas para $k \in \{1, 5, 20\}$. Para cada $k$, informe a época de parada, a época retida e a acurácia de teste em ambas.
    1. Como a acurácia de teste na época retida depende de $k$? Relacione essa dependência à flutuação época a época da perda de validação.

    *Adaptado de Michael Nielsen,
    [Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/chap3.html),
    Capítulo 3.*
   :exlabel:`ex_generalization-deep-patience`

<!--en:31c4eb74-->
1. [code] **Decaimento de pesos no limiar.** Substitua o ajuste de norma mínima do experimento de descida dupla pela solução *ridge* $\mathbf{W}^{(2)} = (\frac{1}{n}\mathbf{H}^\top\mathbf{H} + \lambda
   \mathbf{I})^{-1}\frac{1}{n}\mathbf{H}^\top\mathbf{Y}$ da :numref:`sec_weight_decay`, que, tal como lá, calcula a média do erro quadrático sobre os $n$ exemplos.
    1. Trace o erro de teste em função da largura para $\lambda \in \{10^{-5},
       10^{-3}, 10^{-1}\}$. O que acontece com o pico em $h = n$?
    1. Mostre que a solução *ridge* aproxima-se da solução de norma mínima quando $\lambda \to 0$ para $h > n$. Dica: escreva $(\frac{1}{n}\mathbf{H}^\top\mathbf{H} + \lambda
       \mathbf{I})^{-1}\frac{1}{n}\mathbf{H}^\top =
       \mathbf{H}^\top(\mathbf{H}\mathbf{H}^\top + n\lambda \mathbf{I})^{-1}$.
    1. Para cada largura, escolha $\lambda$ nas 1000 imagens de validação. A curva do modelo ajustado ainda desce duas vezes?

<!--en:2d7b934c-->
1. **Parada antecipada e decaimento de pesos.** ● A parada antecipada limita o número de épocas de treinamento enquanto o decaimento de pesos limita os pesos. Os mínimos quadrados lineares tornam isso preciso. Sejam $\mu_i > 0$ os autovalores de $\mathbf{X}^\top\mathbf{X}/n$, seja $\mathbf{w}^*$ o minimizador de $L(\mathbf{w}) = \frac{1}{2n}\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ e execute a descida de gradiente em $L$ a partir de $\mathbf{w}_0 = \mathbf{0}$ com taxa de aprendizado $\eta < 1/\max_i \mu_i$.
    1. Mostre que, após $t$ passos, a coordenada de $\mathbf{w}_t$ ao longo do $i$-ésimo autovetor é igual a $1 - (1 - \eta\mu_i)^t$ vezes a de $\mathbf{w}^*$.
    1. O minimizador de $L(\mathbf{w}) + \frac{\lambda}{2}\|\mathbf{w}\|^2$ multiplica essa mesma coordenada por $\mu_i/(\mu_i + \lambda)$ (:numref:`subsec_wd-shrinkage`). Para qual $\lambda$, em função de $\eta$ e $t$, os dois fatores concordam aproximadamente tanto nas direções com $\eta\mu_i t \ll 1$ quanto naquelas com $\eta\mu_i t \gg 1$?

    *Adaptado de Ian Goodfellow, Yoshua Bengio e Aaron Courville,
    [Deep Learning](https://www.deeplearningbook.org/contents/regularization.html),
    Seção 7.8.*
   :exlabel:`ex_generalization-deep-early-stopping-ridge`

<!--en:f73ebc79-->
1. **Viés implícito da perda logística.** ● Para dados linearmente separáveis, a descida de gradiente na perda logística converge em direção para o separador de margem máxima :cite:`Soudry.Hoffer.Nacson.ea.2018`. Tome rótulos $y_i \in \{-1, +1\}$.
    1. Para um preditor linear $f(\mathbf{x}) = \mathbf{w}^\top\mathbf{x}$, mostre que em dados separáveis a perda $\sum_i \log\left(1 + \exp(-y_i \mathbf{w}^\top\mathbf{x}_i)\right)$ é positiva para todo $\mathbf{w}$, mas tem ínfimo igual a zero. Conclua que $\|\mathbf{w}_t\|$ cresce ilimitadamente quando a descida de gradiente leva a perda a zero, de modo que apenas a direção $\mathbf{w}_t/\|\mathbf{w}_t\|$ pode convergir.
    1. Para uma rede ReLU de duas camadas $f(\mathbf{x}) = \sum_j v_j \max(0, \mathbf{w}_j^\top\mathbf{x})$, mostre que substituir $(\mathbf{w}_j, v_j)$ por $(c_j\mathbf{w}_j, v_j/c_j)$ com $c_j > 0$ deixa $f$ inalterada. Encontre o menor valor de $\sum_j (\|\mathbf{w}_j\|^2 + v_j^2)$ sobre esses reescalonamentos. Explique por que uma margem medida com a norma dos parâmetros da rede, diferentemente de uma medida com $\|\mathbf{w}\|$ no preditor linear, não é uma propriedade apenas da função $f$.
   :exlabel:`ex_generalization-deep-implicit-bias`

<!--en:17eab2c6-->
1. [extended] **Grokking.** ●● Reproduza o experimento de :citet:`Power.Burda.Edwards.ea.2022`: treine uma rede pequena (eles utilizam um transformer de duas camadas, mas um MLP largo sobre pares *one-hot* também funciona) para prever $c = (a + b) \bmod 97$ a partir do par $(a, b)$, usando 50% aleatórios de todos os pares para treinamento, com decaimento de pesos, por $10^5$ passos ou mais. Trace a acurácia de treinamento e a de validação contra o logaritmo da contagem de passos e compare com a :numref:`fig_grokking`. Como o atraso até a generalização varia com a fração de treinamento e com a intensidade do decaimento de pesos?
   :exlabel:`ex_generalization-deep-grokking`

<!--en:d3ba6d68-->
[Discussões](https://d2l.discourse.group/t/7473)

<!--en:9329a875-->
Generalização em Aprendizado Profundo<br>**memorização de rótulos aleatórios · descida dupla · viés implícito de norma mínima e margem máxima · parada antecipada e grokking**

<!--en:55236420-->
::: {.slide title="O Paradoxo da Sobreparametrização no Aprendizado Profundo"}

<!--en:553a1a5a-->
[Intuição Clássica vs. Moderna]{.kicker}

<!--en:ee76a4d4-->
- **Limiar clássico ($p / n = 1.0$):** um polinômio de grau 19 ($p = 20$) interpolando $n = 20$ pontos ruidosos oscila intensamente (MSE de teste $\geq 10^5$, contra $0.01$ da cúbica verdadeira).

<!--en:a290b741-->
- **MLPs sobreparametrizados ($p \gg n$):** nosso MLP de 256 unidades ($p = 203{,}530$) atinge $\sim 87\%$ de acurácia de teste em $n = 60{,}000$ imagens ($p/n = 3.4$) e $\approx 80\%$ de acurácia de teste em $n = 1{,}000$ imagens ($p/n = 203.5$) com $100\%$ de acurácia de treinamento.

<!--en:4194577f-->
- **O enigma:** explicar por que $p/n = 203.5$ generaliza exige testar capacidade, condicionamento em $h = n$ e o viés implícito do SGD.

<!--en:15f29f2f-->
::: {.slide title="Experimento 1: Memorizando Rótulos Aleatórios vs. Rótulos Verdadeiros"}

<!--en:7c5e26a4-->
[Memorização e Capacidade]{.kicker}

<!--en:38a596cb-->
Seguindo Zhang et al. (2017), treinamos nosso MLP de 256 unidades inicializado por He ($203{,}530$ parâmetros) por $200$ épocas em $n = 1{,}000$ imagens do Fashion-MNIST, uma vez com rótulos verdadeiros e outra com rótulos uniformemente aleatórios:

<!--en:45396116-->
- **Rótulos verdadeiros (`fraction = 0`):** atinge $100\%$ de acurácia de treinamento em 60–90 épocas enquanto a acurácia de teste estabiliza acima de $80\%$.

<!--en:d944e4ea-->
- **Rótulos aleatórios (`fraction = 1`):** exatamente a mesma rede e a mesma taxa de aprendizado do SGD ainda atingem **$100\%$ de acurácia de treinamento** (em $\sim 120$–$150$ épocas), com acurácia de teste nos $10\%$ do acaso.

<!--en:3bc6fc35-->
::: {.slide title="Por Que Cotas de Capacidade Independentes da Distribuição São Vácuas"}

<!--en:d950441c-->
[Memorização e Capacidade · Teoria]{.kicker}

<!--en:551d9ac6-->
- **A contagem ingênua de parâmetros falha:** aproximar a dimensão VC por $v \approx p = 203{,}530$ em $n = 60{,}000$ resulta em $\sqrt{p/n} \approx 1.84 > 1$.

<!--en:ca0aa3db-->
- **Rótulos aleatórios invalidam *toda* cota de classe cega aos rótulos:** como $B(\mathcal{F}, n, \delta)$ depende apenas da classe de funções $\mathcal{F}$ e do tamanho amostral $n$, alcançar $\epsilon_{\mathcal{S}}(f) = 0$ em rótulos aleatórios ($\epsilon(f) = 0.90$) força $B(\mathcal{F}, n, \delta) \ge 0.90$ também nos rótulos verdadeiros.

<!--en:0c3fa671-->
::: {.slide title="Não Há Almoço Grátis e o Papel do Viés Indutivo"}

<!--en:b7e2d2c7-->
[Viés Indutivo]{.kicker}

<!--en:16b4b38c-->
- **Não há almoço grátis (Wolpert, 1996):** calculando a média uniforme sobre todas as rotulações possíveis de entradas não vistas, todo algoritmo de aprendizado tem exatamente o mesmo erro de teste esperado.

<!--en:3fc66d3e-->
- **Interpolação $\neq$ sobreajuste:** o classificador de 1-vizinho mais próximo atinge $100\%$ de acurácia de treinamento e ainda assim tem erro de teste assintótico $\le 2\epsilon^\star$ via suavidade local de Voronoi.

<!--en:0c91e187-->
- **Viés indutivo do aprendizado profundo:** MLPs sobreparametrizados + SGD selecionam interpoladores de norma mínima / margem máxima que ajustam o sinal coerente antes do ruído.

<!--en:7d6c645e-->
::: {.slide title="Curva em U Clássica de Viés-Variância vs. Sobreparametrização"}

<!--en:3103dfad-->
[Do Regime Clássico ao Moderno]{.kicker}

<!--en:5b849fbd-->
No regime subparametrizado clássico ($h < n$), aumentar a capacidade reduz o erro de treinamento enquanto o erro de teste descreve uma curva em U:

<!--en:05bb43c4-->
- **Subajuste (esquerda do U):** características insuficientes para capturar o sinal verdadeiro.

<!--en:0424cf8d-->
- **Sobreajuste aproximando-se de $h = n$ (direita do U):** ter exatamente o número de parâmetros para interpolar todos os $n$ pontos ruidosos força oscilações bruscas entre os exemplos de treinamento.

<!--en:3a5469f7-->
- **A questão além do gráfico:** o que acontece quando a largura $h$ cresce *além* de $n$ ($h \gg n$), regime em que existem infinitos interpoladores de erro zero e selecionamos o de **norma mínima**?

<!--en:dee8e5b3-->
::: {.slide title="Descida Dupla em Mínimos Quadrados com Características Aleatórias"}

<!--en:b009b6bf-->
[Descida Dupla · Experimento]{.kicker}

<!--en:c567aad3-->
Congelamos uma camada ReLU aleatória inicializada por He $\mathbf{H} = \mathrm{ReLU}((\mathbf{X} - \bar{\mathbf{x}})\mathbf{W}^{(1)}) \in \mathbb{R}^{n \times h}$ em $n = 1{,}000$ imagens e ajustamos $\mathbf{W}^{(2)} \in \mathbb{R}^{h \times 10}$ por mínimos quadrados de norma mínima (`np.linalg.lstsq`) ao longo de larguras $h \in [50, 10{,}000]$:

<!--en:ca5a9411-->
- **Curva em U clássica ($h < 1{,}000$):** o erro de teste cai para $\sim 23\%$ em $h = 200$ e então dispara para $\sim 90\%$ exatamente no **limiar de interpolação** $h = n = 1{,}000$.

<!--en:2bd65166-->
- **Segunda descida ($h > 1{,}000$):** além de $h = n$, o erro de treinamento permanece em $0$, mas o erro de teste despenca para $\sim 20\%$ em $h = 10{,}000$, superando o melhor modelo com $h < n$.

<!--en:b8facbfc-->
::: {.slide title="Por Que o Erro de Teste Dispara em h = n: Condicionamento Singular"}

<!--en:80d3b2cd-->
[Descida Dupla · Condicionamento]{.kicker}

<!--en:0f3bdc78-->
Inspecionar o menor valor singular $s_{\min}(\mathbf{H})$ e a norma dos pesos $\|\mathbf{W}^{(2)}\|_{\textrm{F}}$ explica tanto o pico em $h = n$ quanto a recuperação em $h \gg n$:

<!--en:bb639f5f-->
- **Em $h = n = 1{,}000$:** $\mathbf{H}$ é uma matriz quadrada de $1000 \times 1000$ com uma única inversa exata $\mathbf{W}^{(2)} = \mathbf{H}^{-1}\mathbf{Y}$. Como características aleatórias possuem direções quase colineares ($s_{\min} \sim 10^{-4}\text{--}10^{-2}$), inverter $\mathbf{H}$ divide o ruído dos rótulos por $s_{\min}$ e faz $\|\mathbf{W}^{(2)}\|_{\textrm{F}}$ explodir.

<!--en:9aeadd02-->
- **Em $h = 10{,}000 \gg n$:** características extras fornecem um subespaço de dimensão $9{,}000$ de interpoladores exatos, permitindo que o ajuste de norma mínima distribua os pesos por direções bem condicionadas ($\|\mathbf{W}^{(2)}\|_{\textrm{F}} \approx 2.2\text{--}2.4$).

<!--en:29673f34-->
::: {.slide title="Quando Adicionar Mais Dados de Treinamento Prejudica a Acurácia de Teste"}

<!--en:7b7a8540-->
[Descida Dupla · Por Tamanho Amostral]{.kicker}

<!--en:3d8e85c3-->
Como o precipício mal condicionado situa-se ao longo da diagonal $h = n$, aumentar o tamanho amostral $n$ mantendo uma largura de modelo *fixa* $h = 1{,}000$ pode empurrar um modelo sobreparametrizado para o limiar de interpolação:

<!--en:c6b4cb7e-->
Com largura fixa em $h = 1{,}000$, treinar em $n = 500$ imagens permanece com segurança no regime sobreparametrizado ($h = 2n$, erro de teste $\sim 28\text{--}30\%$), enquanto dobrar o conjunto de dados para $n = 1{,}000$ cai exatamente sobre $h = n$ e degrada o erro de teste para $85\text{--}89\%$. A regularização (penalidade *ridge* $\ell_2$) amortece $1/s_{\min}$ e elimina esse pico.

<!--en:dc0cbaec-->
::: {.slide title="Viés Implícito 1: Ajuste de Norma Mínima em Mínimos Quadrados"}

<!--en:66eaebe6-->
[Viés Implícito · Perda Quadrática]{.kicker}

<!--en:aa3f1bc5-->
Por que a preferência de norma mínima de `lstsq` generalizou para $h \gg n$? Porque **a descida de gradiente a partir de $\mathbf{w}_0 = \mathbf{0}$ encontra automaticamente o interpolador de norma mínima**, sem nenhum regularizador explícito:

<!--en:6b37eda1-->
- **Invariância do espaço-linha:** cada passo de gradiente é uma combinação linear das linhas de $\mathbf{H}$. Partindo de $\mathbf{w}_0 = \mathbf{0}$, toda iterada $\mathbf{w}_t = \mathbf{H}^\top\mathbf{a}_t$ permanece ortogonal a $\mathrm{null}(\mathbf{H})$.

<!--en:f32160e9-->
- **Otimalidade pitagórica:** na convergência ($\mathbf{H}\mathbf{w}^\star = \mathbf{y}$), $\mathbf{w}^\star = \mathbf{H}^\top(\mathbf{H}\mathbf{H}^\top)^{-1}\mathbf{y}$. Qualquer outro interpolador $\mathbf{w}^\star + \mathbf{v}$ ($\mathbf{H}\mathbf{v} = \mathbf{0}$) tem norma estritamente maior $\|\mathbf{w}^\star\|_2^2 + \|\mathbf{v}\|_2^2$.

<!--en:fd37da4b-->
::: {.slide title="Verificação Numérica do Viés Implícito de Norma Mínima"}

<!--en:8b4ea807-->
[Viés Implícito · Verificação]{.kicker}

<!--en:159f438f-->
Executar $2{,}000$ passos de descida de gradiente sem regularização em um sistema subdeterminado de $20 \times 100$ confirma o papel da inicialização $\mathbf{w}_0$:

<!--en:bc89d438-->
- **Inicializada em $\mathbf{w}_0 = \mathbf{0}$:** converge para a solução exata de norma mínima $\mathbf{w}^\star$ (`distance to w* = 0.0`, norma abaixo de $1$).

<!--en:e8a032cd-->
- **Inicializada em $\mathbf{w}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ aleatório:** ainda interpola os dados (`residual` na ordem do erro de arredondamento), mas retém sua componente inicial no espaço nulo $\mathbf{v}_0 \in \mathrm{null}(\mathbf{H})$, terminando com uma norma de pesos mais de $10\times$ maior.

<!--en:cf945634-->
::: {.slide title="Viés Implícito 2: Direção de Margem Máxima em Classificação"}

<!--en:71c999ed-->
[Viés Implícito · Classificação]{.kicker}

<!--en:5c3129a8-->
Qual é o viés implícito da descida de gradiente em classificação linearmente separável ($y_i \in \{-1, +1\}$) sob a perda logística (entropia cruzada) $\sum_i \log(1 + e^{-y_i \mathbf{w}^\top\mathbf{x}_i})$?

<!--en:04fe0a0e-->
- **A norma diverge, a direção converge:** como $\log(1 + e^{-m}) > 0$ para todas as margens finitas, $\|\mathbf{w}_t\|_2 \to \infty$, enquanto $\mathbf{w}_t / \|\mathbf{w}_t\|_2$ gira em direção ao **separador de margem máxima** da SVM de margem rígida (Soudry et al., 2018).

<!--en:29a93567-->
- **Por que as margens continuam melhorando após $100\%$ de acurácia de treinamento:** exemplos de fronteira com as menores margens dominam o gradiente $\propto e^{-y_i\mathbf{w}^\top\mathbf{x}_i}$, reduzindo o erro de teste muito depois de o erro de treinamento atingir $0$.

<!--en:9db6eafb-->
::: {.slide title="Viés Temporal: O SGD Ajusta Estrutura Limpa Antes de Ruído"}

<!--en:a79ae95a-->
[Parada Antecipada · Dinâmica]{.kicker}

<!--en:8444ac05-->
Em conjuntos de dados ruidosos, a descida de gradiente exibe uma ordenação temporal marcante (Arpit et al., 2017). Corrompendo $20\%$ de nossos $1{,}000$ rótulos do Fashion-MNIST ($\sim 18\%$ incorretos), acompanhamos a acurácia nos exemplos de treinamento limpos, nos exemplos de treinamento com rótulo incorreto e nas imagens limpas de validação:

<!--en:8d9a2fe5-->
- **Épocas 1–20 (janela limpa primeiro):** gradientes coerentes entre imagens limpas elevam a acurácia de treinamento limpa acima de $80\%$ enquanto menos de $20\%$ dos rótulos incorretos são memorizados; a acurácia de validação atinge o pico aqui.

<!--en:77032a5d-->
- **Épocas 20–200 (fase de memorização):** à medida que os resíduos limpos encolhem, o SGD ajusta os rótulos conflitantes incorretos até $\sim 100\%$, derrubando a acurácia de validação em vários pontos.

<!--en:f4790bfe-->
::: {.slide title="Parada Antecipada e Sua Exceção: Grokking"}

<!--en:33b8ba30-->
[Parada Antecipada vs. Grokking]{.kicker}

<!--en:aecaebc9-->
Interromper o treinamento no melhor ponto de verificação de validação (*parada antecipada*) evita a memorização tardia de ruído, embora tarefas algorítmicas com decaimento de pesos possam exibir o fenômeno oposto (*grokking*, Power et al., 2022):

<!--en:12d0dddf-->
- **Parada antecipada como *ridge* implícito:** em mínimos quadrados lineares, parar após $t$ passos com taxa $\eta$ atua como decaimento de pesos $\ell_2$ com $\lambda \approx 1/(\eta t)$.

<!--en:682d8142-->
- **Exceção do grokking (direita):** na adição modular $(a + b) \bmod 97$ com decaimento de pesos, a acurácia de treinamento atinge $100\%$ em $10^3$ passos, enquanto a acurácia de validação permanece no nível do acaso até saltar para $100\%$ em $10^5$ passos.

<!--en:54ad670e-->
::: {.slide title="Teste de Conceitos: Capacidade, Condicionamento e Viés Implícito"}

<!--en:ffcb46a8-->
[Teste de Conceitos]{.kicker}

<!--en:aad3af10-->
Teste sua compreensão dos fenômenos modernos de generalização:

<!--en:7244ade2-->
1. **Aritmética de rótulos corrompidos:** quando $20\%$ de $1{,}000$ rótulos distribuídos em $10$ classes são sorteados novamente de forma uniforme ao acaso e a rede memoriza $100\%$ do conjunto de treinamento corrompido na época 200, qual é sua acurácia medida contra os rótulos de treinamento *verdadeiros* não corrompidos?

<!--en:5316a23b-->
2. **Descida de gradiente a partir de início não nulo:** para a única equação linear $w_1 + 2w_2 = 4$ ($\mathbf{h} = (1, 2)^\top$), para onde a descida de gradiente converge quando inicializada em $\mathbf{w}_0 = (0, 0)$ vs. $\mathbf{w}_0 = (1, 1)$?

<!--en:0a9321f8-->
3. **Eliminando o pico da descida dupla:** por que adicionar uma penalidade *ridge* $\ell_2$ igual a $\lambda\mathbf{I}$ elimina o pico do erro de teste no limiar de interpolação $h = n$?

<!--en:557b98b6-->
**Respostas:**

<!--en:343e5323-->
1. **$82\%$ de acurácia nos rótulos verdadeiros:** um rótulo sorteado novamente coincide por acaso com a classe verdadeira $1/10$ das vezes, de modo que $0.20 \times (9/10) = 18\%$ dos rótulos de treinamento são genuinamente incorretos e memorizados.

<!--en:955deb99-->
2. **Projeção sobre $w_1 + 2w_2 = 4$:** a partir de $(0, 0)$, atinge o ponto de norma mínima $\mathbf{w}^\star = \frac{4}{5}(1, 2) = (0.8, 1.6)$ (norma $1.79$). A partir de $(1, 1)$, caminha ao longo de $\mathbf{h}$ até $(1, 1) + \frac{4 - 3}{5}(1, 2) = (1.2, 1.4)$ (norma $1.84$).

<!--en:6ef97a64-->
3. **Amortecimento de $s_{\min}$:** a penalidade *ridge* substitui a inversão dos valores singulares $1/s_i$ por $s_i / (s_i^2 + n\lambda)$, limitando a amplificação de valores singulares minúsculos $s_{\min} \approx 0$ em $h = n$.

<!--en:30c7ea67-->
::: {.slide title="Resumo: Generalização em Aprendizado Profundo"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:a9db3c5f-->
- **Capacidade e descida dupla:** a memorização de rótulos aleatórios torna vácuas as cotas VC cegas aos rótulos; o erro de teste dispara em $h = n$ ($s_{\min}(\mathbf{H}) \approx 0$) e cai para $h \gg n$.

<!--en:b350eb56-->
- **Viés implícito espacial:** a descida de gradiente a partir de $\mathbf{w}_0 = \mathbf{0}$ encontra o interpolador de norma $\ell_2$ mínima sob perda quadrática e gira em direção ao separador SVM de margem máxima sob perda logística.

<!--en:bfa7a552-->
- **Viés implícito temporal:** o SGD ajusta rótulos limpos coerentes em $\sim 20$ épocas antes de memorizar ruído, fazendo a parada antecipada atuar como regularização *ridge* com $\lambda \approx 1/(\eta t)$.
