<!--en:619d9ce6-->
# Estabilidade Numérica e Inicialização

<!--en:6b4ccaff-->
Na :numref:`sec_mlp-implementation`, inicializar nosso MLP de uma camada oculta com pesos $\mathcal{N}(0, 0.01^2)$ causou uma primeira época lenta, mas a rede se recuperou e atingiu $87\%$ de acurácia. O que acontece se empilharmos *dez* camadas ocultas de largura $256$ com essa mesma inicialização $\mathcal{N}(0, 0.01^2)$? Dez épocas depois, a perda não saiu de $\log 10 \approx 2.30$ e a acurácia permanece nos $10\%$ de um palpite aleatório. Em contrapartida, se inicializarmos os pesos com $\mathcal{N}(0, 1)$, ativações e gradientes assumem valores astronomicamente grandes, e uma única atualização do SGD arremessa os pesos tão longe que a passagem direta seguinte transborda para `inf` e `NaN`.

<!--en:638f0ea2-->
Como vimos na :numref:`sec_backprop`, ativações diretas e gradientes reversos atravessam um produto de $K$ matrizes de pesos e de inclinações ao longo de uma rede de $K$ camadas. A menos que cada camada preserve a variância do sinal, mantendo seu fator multiplicativo próximo de $1$, os sinais *desaparecem* exponencialmente rumo a zero ou *explodem* exponencialmente rumo ao infinito. Nesta seção, quantificamos a propagação de variância por camada, deduzimos as inicializações de *Xavier* e de *He*, verificamo-las em um MLP de 10 camadas no Fashion-MNIST e demonstramos por que os pesos iniciais devem ser *aleatórios* para quebrar a simetria de permutação entre unidades ocultas.

<!--en:599549e0-->
## Desaparecimento e Explosão de Gradientes

<!--en:c29aeb4a-->
### Um Produto ao Longo das Camadas

<!--en:8a30052a-->
Em um MLP de $K$ camadas com camadas ocultas $\mathbf{Z}^{(k)} = \mathbf{H}^{(k-1)}\mathbf{W}^{(k)} + \mathbf{b}^{(k)}$ e $\mathbf{H}^{(k)} = \phi(\mathbf{Z}^{(k)})$ de largura $h$, a recorrência reversa da :numref:`sec_backprop` propaga os gradientes das ativações uma camada abaixo via

<!--en:b878e592-->
Desenrolar a :eqref:`eq_grad-step` desde a camada oculta superior $K - 1$ até a camada $k$ expressa o gradiente na camada $k$ como um produto de $K - 1 - k$ fatores matriz–inclinação:

<!--en:cdfd896b-->
Para um único exemplo com linha de gradiente a montante $\mathbf{g}'$ e linha de gradiente a jusante $\mathbf{g}$ através de uma camada de largura $h$ cujos pesos $w_{ij}$ são sorteados i.i.d. com média $0$ e variância $\tau^2$, cada coordenada $g_i = \sum_{j=1}^h w_{ij}\,\phi'(z_j)\,g'_j$ tem quadrado médio esperado (tratando pesos, inclinações e gradientes a montante como aproximadamente independentes na inicialização)

<!--en:d2d46673-->
Ao longo de $t$ camadas, o quadrado médio do gradiente é multiplicado por $\big(h\,\tau^2\,\mathbb{E}[\phi'(z)^2]\big)^t$. Para pré-ativações simétricas e ReLU, $\phi'(z) \in \{0, 1\}$ vale $1$ metade das vezes, logo $\mathbb{E}[\phi'(z)^2] = 1/2$ e o multiplicador por camada é $\frac{1}{2}h\tau^2$. Na largura $h = 256$:

<!--en:f73d5832-->
- Com $\tau = 0.01$: o multiplicador é $256 \times 10^{-4} / 2 = 0.0128$, o que após $9$ saltos encolhe o quadrado médio do gradiente por $0.0128^9 \approx 10^{-17}$ (**desaparecimento de gradientes**).

<!--en:3e2701a1-->
- Com $\tau = 1$: o multiplicador é $256 \times 1 / 2 = 128$, o que após $9$ saltos infla o quadrado médio do gradiente por $128^9 \approx 10^{19}$ (**explosão de gradientes**).

<!--en:e8d8a418-->
- Com ativações sigmoides ($\sigma'(z) \leq 1/4$, logo $\mathbb{E}[\sigma'(z)^2] \leq 1/16$): mesmo se $h\tau^2 = 1$, cada camada encolhe o quadrado médio do gradiente por pelo menos um fator de $16$ (:cite:`bengio1994learning`).

<!--en:ca9168f5-->
Vamos verificar essas três previsões diretamente em uma rede de 10 camadas e largura 256 na inicialização usando `moments`:

<!--en:137fee9b-->
Comparemos três configurações: ReLU com $\tau = 0.01$ (como na :numref:`sec_mlp-implementation`), ReLU com $\tau = 1$ e sigmoide com $\tau^2 = 1/256$ (de modo que $h\tau^2 = 1$, isolando a pura atenuação da ativação).

<!--en:f8e3de8f-->
Em um eixo vertical logarítmico, todas as três curvas são retas cujas inclinações coincidem com o nosso multiplicador analítico da :eqref:`eq_grad-factor` ($10^{-17}$, $10^{19}$ e $5 \times 10^{-12}$ na camada 1).

<!--en:0e079cbe-->
## Inicialização de Parâmetros

<!--en:5c833bd7-->
### Inicialização de Xavier

<!--en:77cbf842-->
Como escolher a variância inicial dos pesos $\tau^2$ para que o multiplicador de cada camada seja igual a $1$? Considere uma camada linear $o_j = \sum_{i=1}^{n_{\textrm{in}}} x_i w_{ij}$ com $n_{\textrm{in}}$ entradas (o *fan-in* da camada) e $n_{\textrm{out}}$ saídas (seu *fan-out*), em que os pesos $w_{ij}$ são i.i.d. com média $0$ e variância $\tau^2$ e as entradas $x_i$ são não correlacionadas com média $0$ e variância $\gamma^2$. Na passagem direta, $\mathbb{E}[o_j] = 0$ e

<!--en:e5af2726-->
Preservar a variância direta através da camada exige $n_{\textrm{in}}\tau^2 = 1$. Pela :eqref:`eq_grad-factor` com inclinação unitária, preservar a variância reversa do gradiente exige $n_{\textrm{out}}\tau^2 = 1$. Quando $n_{\textrm{in}} \neq n_{\textrm{out}}$, a *inicialização de Xavier* (ou *inicialização de Glorot*, :cite:`Glorot.Bengio.2010`) tira a média entre as duas contagens de conexões:

<!--en:ef2affa7-->
sorteando os pesos seja de $\mathcal{N}\!\left(0, \frac{2}{n_{\textrm{in}} + n_{\textrm{out}}}\right)$, seja do intervalo uniforme de mesma variância $U\!\left(-\sqrt{\frac{6}{n_{\textrm{in}} + n_{\textrm{out}}}},\, \sqrt{\frac{6}{n_{\textrm{in}} + n_{\textrm{out}}}}\right)$. A inicialização de Xavier é a escolha padrão para camadas lineares e ativações centradas em zero de inclinação unitária, como $\tanh$.

<!--en:f236de38-->
### Inicialização de He

<!--en:14da1bfc-->
Em camadas ReLU, zerar a metade negativa de uma pré-ativação simétrica de média zero $z$ reduz seu quadrado médio pela metade: $\mathbb{E}[\mathrm{ReLU}(z)^2] = \frac{1}{2}\mathbb{E}[z^2]$. Como $\mathbb{E}[o_j^2] = n_{\textrm{in}}\tau^2\,\mathbb{E}[x_i^2]$ vale para pesos independentes de média zero mesmo quando as entradas $x_i = \mathrm{ReLU}(z_i)$ têm média positiva, o quadrado médio das ativações $v^{(k)} = \mathbb{E}[(h_i^{(k)})^2]$ evolui através de uma camada ReLU como

<!--en:bd4df883-->
Manter $v^{(k)} = v^{(k-1)}$ constante ao longo da profundidade requer, portanto, dobrar a variância:

<!--en:edd302ce-->
Esta é a *inicialização de He* (ou *inicialização de Kaiming*, :cite:`He.Zhang.Ren.ea.2015`), o padrão para redes ReLU (observe que camadas padrão dos frameworks costumam adotar $1/(3n_{\textrm{in}})$, $1/n_{\textrm{in}}$ ou Xavier, a menos que a inicialização de He seja solicitada explicitamente).

<!--en:982ea333-->
### Ativações, Gradientes e Treinamento ao Longo da Profundidade

<!--en:9c31edf9-->
Vamos comparar primeiro $\mathcal{N}(0, 0.01^2)$, Xavier ($\tau^2 = 1/256$) e He ($\tau^2 = 2/256$) em nossa sonda sintética ReLU de 10 camadas `moments(*relu, ...)`:

<!--en:17810156-->
Observe como $\mathcal{N}(0, 0.01^2)$ esmaga as ativações da camada 10 até $\sim 10^{-19}$ e Xavier reduz pela metade o quadrado médio das ativações a cada camada ReLU ($\sim 2^{-10} \approx 10^{-3}$ na camada 10), enquanto a inicialização de He mantém tanto ativações quanto gradientes próximos de $O(1)$. Para ver como essa propagação de variância governa o treinamento real, definimos agora um classificador ReLU com 10 camadas ocultas, `DeepMLP`, parametrizado por uma regra de desvio padrão por camada `std(n_in, n_out)`:

<!--en:679f4878-->
As três execuções compartilham exatamente a mesma arquitetura e os mesmos hiperparâmetros, variando apenas `std(n_in, n_out)`. Vamos comparar suas curvas de treinamento e acurácias finais de validação.

<!--en:afdfdcfb-->
Veja quão de perto as curvas de treinamento de 10 épocas acompanham nossa análise de variância:

<!--en:2eb8e19b-->
- Sob $\mathcal{N}(0, 0.01^2)$, as ativações da camada 10 ($\sim 10^{-19}$) e os gradientes da camada 1 ($\sim 10^{-17}$) desaparecem por completo, deixando a perda de treinamento congelada em $\log 10 \approx 2.30$ e a acurácia de validação em $10\%$.

<!--en:d6e96f7a-->
- Sob Xavier, perder um fator de $2$ por camada ReLU encolhe os sinais por $2^{-10} \approx 10^{-3}$, causando uma primeira época mais lenta antes de o treinamento se recuperar acima de $80\%$ de acurácia.

<!--en:77545992-->
- Sob a inicialização de He, tanto as ativações quanto os gradientes permanecem próximos da ordem $1$ em todas as 10 camadas, e a perda de treinamento cai suavemente desde a primeira época.

<!--en:54c68d86-->
A inicialização não é toda a resposta para a profundidade, contudo. O argumento da variância descreve a rede apenas no passo $0$: uma vez que o SGD tenha movido os pesos, nada mantém próximo de $1$ o fator por camada da :eqref:`eq_grad-factor`. Redes com dezenas ou centenas de camadas dependem, por isso, de mecanismos que atuam ao longo de todo o treinamento. Camadas de normalização (:numref:`sec_batch_norm`) reescalonam as ativações a cada passo, conexões residuais (:numref:`sec_resnet`) oferecem aos sinais e aos gradientes um atalho ao redor de cada camada, e o truncamento de gradiente (:numref:`sec_rnn`) limita eventuais gradientes explosivos. Uma boa inicialização dá partida ao treinamento. Esses mecanismos mantêm os sinais bem escalonados dali em diante.

<!--en:e65a6e87-->
## Simetria entre Unidades Ocultas

<!--en:44ae8e55-->
Por que os pesos iniciais devem ser *aleatórios* em vez de definirmos todos os elementos de $\mathbf{W}^{(1)}$ iguais à constante determinística $c = \sqrt{2 / n_{\textrm{in}}}$? Porque as unidades ocultas dentro de uma camada são simétricas por permutação: se todas as colunas de $\mathbf{W}^{(1)}$ começam idênticas (e todas as linhas de $\mathbf{W}^{(2)}$ começam idênticas), então cada unidade oculta calcula a mesma ativação direta, recebe o mesmo gradiente reverso e dá o mesmo passo de atualização do SGD para sempre, colapsando uma camada de 256 unidades em um único neurônio efetivo. Vamos verificar em uma camada de 16 unidades que pesos constantes escalonados por He produzem colunas de gradiente idênticas (diferença `0.00` entre unidades), ao passo que pesos aleatórios escalonados por He atribuem a cada unidade uma direção de gradiente distinta:

<!--en:30ac03ff-->
## Resumo

<!--en:a3dd97c5-->
Ao longo de um MLP de $K$ camadas com largura $h$ e variância inicial dos pesos $\tau^2$, cada camada multiplica os quadrados médios das ativações e dos gradientes por aproximadamente $h\tau^2\,\mathbb{E}[\phi'(z)^2]$, fazendo os sinais desaparecerem ou explodirem exponencialmente com a profundidade a menos que esse fator permaneça próximo de $1$. A inicialização de Xavier define $\tau^2 = 2/(n_{\textrm{in}} + n_{\textrm{out}})$ para equilibrar a variância direta e a reversa em camadas lineares e $\tanh$, enquanto a inicialização de He dobra a variância para $\tau^2 = 2/n_{\textrm{in}}$ a fim de compensar o corte da semirreta negativa pela ReLU, permitindo que pilhas profundas de ReLU treinem de forma estável desde a primeira época. Como as unidades ocultas dentro de uma camada são simétricas por permutação, os pesos também devem ser sorteados independentemente ao acaso em vez de fixados em uma constante; caso contrário, todas as unidades recebem gradientes e atualizações idênticos durante todo o treinamento. Além do passo $0$, arquiteturas mais profundas combinam a inicialização que preserva a variância com camadas de normalização e conexões residuais para manter os sinais bem escalonados conforme os pesos evoluem.

<!--en:2294243a-->
## Exercícios

<!--en:48c5c491-->
1. **Cotas pela norma espectral.** Para um único exemplo, escrito como vetor-coluna, o passo da :eqref:`eq_grad-step` multiplica o gradiente $\mathbf{g}'$ acima da camada $k$ pela matriz $\mathbf{M}^{(k)} = \mathbf{W}^{(k)} \operatorname{diag}\bigl(\phi'(\mathbf{z}^{(k)})\bigr)$, em que $\operatorname{diag}(\cdot)$ posiciona os elementos de um vetor na diagonal de uma matriz nula nas demais posições, de modo que o gradiente na :eqref:`eq_grad-product` é um produto de $K - 1 - k$ matrizes desse tipo vezes o gradiente no topo. A norma espectral (o maior valor singular) é submultiplicativa: $\|\mathbf{A}\mathbf{B}\|_2 \le \|\mathbf{A}\|_2 \|\mathbf{B}\|_2$.
    1. Demonstre a submultiplicatividade a partir da definição $\|\mathbf{A}\|_2 = \max_{\mathbf{x} \neq 0} \|\mathbf{A}\mathbf{x}\| / \|\mathbf{x}\|$.
    1. Use-a para limitar a norma do gradiente em função das normas $\|\mathbf{M}^{(k)}\|_2$ dos fatores. Que condição sobre essas normas impede que a cota cresça geometricamente com a profundidade?
    1. Essa cota é apenas uma cota superior. Explique por que a condição do item anterior exclui a explosão de gradientes, mas não o seu desaparecimento, e exiba duas matrizes $2 \times 2$ que satisfaçam a condição com igualdade, mas cujo produto tenha norma espectral estritamente menor do que um.

<!--en:4e3099cf-->
1. **Outras simetrias.** Permutar as unidades ocultas não é a única mudança de parâmetros que deixa inalterada a função de um MLP. Considere um MLP com uma camada oculta no qual a unidade oculta $j$ possui pesos de entrada $\mathbf{w}_j$, viés $b_j$ e pesos de saída $\mathbf{v}_j$.
    1. Demonstre que $\textrm{ReLU}(\alpha z) = \alpha\, \textrm{ReLU}(z)$ para $\alpha > 0$. Use essa identidade para mostrar que substituir $(\mathbf{w}_j, b_j, \mathbf{v}_j)$ por $(\alpha \mathbf{w}_j, \alpha b_j, \mathbf{v}_j / \alpha)$ deixa inalterada a função de uma rede ReLU.
    1. Encontre uma transformação dos parâmetros de uma única unidade oculta que deixe inalterada a função de uma rede $\tanh$.
    1. Unidades ocultas idênticas constituem um ponto fixo da permutação, e a descida de gradiente iniciada nesse ponto fixo permanece nele. Encontre os parâmetros de uma unidade que a transformação do item anterior deixa inalterados. Em seguida, mostre que, se todos os pesos e vieses de uma rede $\tanh$ forem inicializados com zero, a descida de gradiente altera apenas o viés de saída, em todos os passos.

    *Adaptado de Simon Prince,
    [Understanding Deep Learning](https://udlbook.github.io/udlbook/),
    Problemas 3.5, 4.3 e 7.15.*

<!--en:baee39dd-->
1. **Fan-in versus média das conexões.** Seguindo :citet:`He.Zhang.Ren.ea.2015`, considere uma rede linear com $K$ camadas na qual a camada $k$ leva $n_{k-1}$ entradas em $n_k$ saídas e sorteia seus pesos com variância $\tau_k^2$. Pelo cálculo da :numref:`subsec_xavier`, a camada $k$ multiplica a variância do sinal direto por $n_{k-1}\tau_k^2$ e a do sinal reverso por $n_k\tau_k^2$.
    1. Defina $\tau_k^2 = 1/n_{k-1}$ em todas as camadas. Mostre que a variância direta é preservada e que a variância reversa muda pelo fator total $n_K / n_0$ em qualquer profundidade.
    1. Faça as larguras alternarem como $100, 400, 100, 400, \ldots$, e use inicialização de Xavier em todas as camadas. Calcule o fator pelo qual um par de camadas $100 \to 400 \to 100$ multiplica a variância direta e o fator após 50 pares desse tipo.
    1. Qual das duas regras mantém ambas as variâncias dentro de um fator independente da profundidade em relação aos seus valores iniciais para qualquer sequência de larguras?

<!--en:6086de9e-->
1. **Variância sob ReLU.** ● A dedução na :numref:`subsec_he_init` acompanha o quadrado médio $\mathbb{E}[\textrm{ReLU}(z)^2]$ em vez da variância, porque a pré-ativação da camada seguinte $o = \sum_i x_i w_i$, com entradas $x_i = \textrm{ReLU}(z_i)$ e pesos independentes de média zero, satisfaz $\textrm{Var}[o] = n_\textrm{in}\tau^2 \mathbb{E}[x_i^2]$ para qualquer média de $x_i$.
    1. Para $z \sim \mathcal{N}(0, \nu^2)$, calcule $\mathbb{E}[\textrm{ReLU}(z)]$ e $\textrm{Var}[\textrm{ReLU}(z)]$, e mostre que a variância é igual a $\left(\tfrac{1}{2} - \tfrac{1}{2\pi}\right)\nu^2$ em vez de $\tfrac{1}{2}\nu^2$.
    1. Um atalho tentador substitui $\mathbb{E}[x_i^2]$ por $\textrm{Var}[x_i]$ no cálculo de Xavier. Mostre que esse atalho prescreve $\tau^2 = 2 / \bigl(n_\textrm{in}(1 - 1/\pi)\bigr)$ em vez de $2/n_\textrm{in}$. Calcule o fator pelo qual cada camada ReLU inicializada dessa maneira realmente multiplica o quadrado médio, bem como o fator total ao longo de cinquenta camadas.

<!--en:88cff96b-->
1. [code] **Redes tanh.** ● Repita a medição da :numref:`subsec_variance_propagation` com $\tanh$ no lugar de ReLU, usando inicialização de Xavier e cinquenta camadas. Uma camada leva então o quadrado médio $m$ de sua entrada em $m' = \mathbb{E}[\tanh(z)^2]$, em que $z$ é aproximadamente $\mathcal{N}(0, m)$.
    1. Use $\tanh(z)^2 \approx z^2 - \tfrac{2}{3}z^4$ para $z$ pequeno a fim de mostrar que $m' \approx m - 2m^2$. Ao longo de muitas camadas, o quadrado médio permanece constante, decai geometricamente ou decai mais devagar? Mostre que o quadrado médio na camada $k$ é cerca de $1/(2k)$ para $k$ grande.
    1. Verifique a previsão traçando o quadrado médio medido contra a camada em eixos logarítmicos. O que acontece com o gradiente?

<!--en:8491e425-->
[Discussões](https://d2l.discourse.group/t/103)

<!--en:8a1e9085-->
[Discussões](https://d2l.discourse.group/t/104)

<!--en:343f3bc1-->
[Discussões](https://d2l.discourse.group/t/235)

<!--en:cf9d931e-->
[Discussões](https://d2l.discourse.group/t/17986)

<!--en:1e42f171-->
Estabilidade Numérica e Inicialização com Preservação de Variância<br>**produtos que desaparecem e explodem · escalonamento de variância por camada · inicializações de Xavier e de He · quebra de simetria**

<!--en:36794125-->
::: {.slide title="Por Que um MLP de 10 Camadas Falha com N(0, 0.01²) ou N(0, 1)"}

<!--en:c58ff381-->
[O Gargalo da Profundidade]{.kicker}

<!--en:34852d63-->
- **Pequeno demais ($\mathcal{N}(0, 0.01^2)$):** ao longo de $9$ saltos ocultos de largura $h = 256$, os quadrados médios dos gradientes encolhem por $10^{-17}$, deixando a perda congelada em $\log 10 \approx 2.30$ ($10\%$ de palpite aleatório).

<!--en:7f9873eb-->
- **Grande demais ($\mathcal{N}(0, 1)$):** ao longo de $9$ saltos, os quadrados médios dos gradientes explodem por $10^{19}$; pilhas mais profundas transbordam `float32` além de $3.4 \times 10^{38}$ para `inf`/`NaN` já no passo $1$.

<!--en:6afdc5ed-->
- **Princípio de preservação de variância:** tanto as ativações diretas quanto os gradientes reversos devem manter variância $O(1)$ em todas as camadas desde o passo $0$.

<!--en:63fbf695-->
::: {.slide title="O Gradiente Reverso É um Produto de Matrizes por Camada"}

<!--en:afa11a40-->
[Produtos que Desaparecem e Explodem]{.kicker}

<!--en:28b55daf-->
- **Produto matricial ao longo da profundidade:** desenrolar da camada $K-1$ até a camada $k$ multiplica $t = K - 1 - k$ operadores matriz-inclinação $\odot\,\phi'(\mathbf{Z}^{(l)})\mathbf{W}^{(l)\top}$.

<!--en:94c763b1-->
- **Sensibilidade exponencial:** mesmo um desvio de $10\%$ por camada acumula-se em $50$ camadas para $0.9^{50} \approx 0.005$ (desaparecimento) ou $1.1^{50} \approx 117$ (explosão).

<!--en:0a6509db-->
::: {.slide title="Multiplicador de Variância do Gradiente por Camada: hτ²𝔼[φ′(z)²]"}

<!--en:e56c9270-->
[Escalonamento Analítico da Variância]{.kicker}

<!--en:7fd2d082-->
- **ReLU ($\mathbb{E}[\phi'(z)^2] = 1/2$):** em $h = 256$, $\tau = 0.01$ multiplica a variância por $0.0128\times$ por camada ($10^{-17}$ após $9$ saltos), enquanto $\tau = 1$ multiplica por $128\times$ ($10^{19}$ após $9$ saltos).

<!--en:220b0a96-->
- **Sigmoide ($\mathbb{E}[\sigma'(z)^2] \le 1/16$):** mesmo com $h\tau^2 = 1$, a variância encolhe por pelo menos $16\times$ por camada ($\le 1.5 \times 10^{-11}$ após $9$ saltos).

<!--en:c5fffff4-->
::: {.slide title="Verificação Empírica ao Longo de 10 Camadas"}

<!--en:94c7300a-->
[Medindo Gradientes que Desaparecem e Explodem]{.kicker}

<!--en:af5e246f-->
- **Configuração:** quadrados médios das ativações e dos gradientes de uma rede de 10 camadas e largura 256 na inicialização, para os nossos três regimes.

<!--en:4a136dca-->
- **Retas exponenciais exatas em eixo logarítmico:** cada camada multiplica o quadrado médio por um fator constante, produzindo retas em um gráfico semilogarítmico.

<!--en:f3871358-->
- **Previsto vs. medido na camada 1:**
  - ReLU, $\tau = 0.01$: $\sim 10^{-17}$ (desapareceu)
  - ReLU, $\tau = 1$: $\sim 10^{19}$ (explodiu)
  - Sigmoide, $\tau = 1/16$: $\sim 5 \times 10^{-12}$

<!--en:edaf5129-->
::: {.slide title="Por Que a Sigmoide Desaparece Mesmo com Pesos Escalonados"}

<!--en:9c46fa1f-->
[Mecanismos de Desaparecimento e Explosão]{.kicker}

<!--en:81af88af-->
- **O *catch-22* da sigmoide:** como $\sigma'(z) \le 1/4$, definir $h\tau^2 = 1$ divide a variância do gradiente por $\ge 16$ a cada camada, e inflar os pesos ($h\tau^2 \ge 16$) empurra as pré-ativações $z$ para as caudas saturadas ($|z| \gg 3$), nas quais $\sigma'(z) \to 0$ ainda mais rápido.

<!--en:5ba738db-->
- **Gradientes explosivos arruínam o condicionamento do passo:** quando os gradientes da camada 1 são $10^9\times$ maiores do que os da camada 10, nenhuma taxa de aprendizado única $\eta$ consegue treinar ambas as camadas simultaneamente.

<!--en:0cc72979-->
::: {.slide title="Equilíbrio de Variância Direta e Reversa: Inicialização de Xavier"}

<!--en:76c01ec8-->
[Inicialização de Xavier (Glorot)]{.kicker}

<!--en:2aecfc5e-->
- **Critérios duplos de preservação:** preservar a variância direta exige $n_{\textrm{in}}\tau^2 = 1$; preservar o gradiente reverso exige $n_{\textrm{out}}\tau^2 = 1$.

<!--en:2cbfd82c-->
- **Compromisso de Xavier (Glorot e Bengio, 2010):** tirar a média entre as duas contagens $\frac{1}{2}(n_{\textrm{in}} + n_{\textrm{out}})\tau^2 = 1 \implies \tau^2 = \frac{2}{n_{\textrm{in}} + n_{\textrm{out}}}$.

<!--en:ef375c98-->
::: {.slide title="Inicialização de He (Kaiming) para Redes ReLU"}

<!--en:c732d6f8-->
[Inicialização de He]{.kicker}

<!--en:75161159-->
- **A ReLU corta o segundo momento pela metade:** zerar a metade negativa de uma pré-ativação simétrica de média zero $z$ fornece $\mathbb{E}[\mathrm{ReLU}(z)^2] = \frac{1}{2}\mathbb{E}[z^2]$.

<!--en:c6f37b02-->
- **Regra de He / Kaiming (He et al., 2015):** dobrar a variância dos pesos para $\tau^2 = 2 / n_{\textrm{in}}$ de modo que $\frac{1}{2}n_{\textrm{in}}\tau^2 = 1$ valha em pilhas ReLU arbitrariamente profundas.

<!--en:822722b9-->
::: {.slide title="Variância Medida das Ativações ao Longo de 10 Camadas ReLU"}

<!--en:df02c2d8-->
[Xavier vs. He em Profundidade]{.kicker}

<!--en:607b82f1-->
- **Configuração:** 10 camadas ReLU de largura $h = 256$ sob três inicializações; Xavier e He diferem por um fator de 2 por camada.

<!--en:178ca3f1-->
- **$\mathcal{N}(0, 0.01^2)$:** colapsa para $\sim 10^{-19}$ na camada 10.

<!--en:3c42d7f9-->
- **Xavier ($\tau^2 = 1/h$):** perde um fator de $1/2$ a cada camada ReLU, decaindo por $2^{-10} \approx 10^{-3}$ ao longo de 10 camadas.

<!--en:998fed5d-->
- **He ($\tau^2 = 2/h$):** mantém os quadrados médios tanto das ativações quanto dos gradientes reversos próximos de $1$, dentro de um fator de cerca de $2$, em todas as 10 camadas.

<!--en:b2b0a80f-->
::: {.slide title="Construindo um DeepMLP Parametrizado de 10 Camadas"}

<!--en:58b892f1-->
[Construção da Rede Profunda]{.kicker}

<!--en:396523d9-->
Para testar como a escala inicial dos pesos determina a treinabilidade, `DeepMLP(std, lr, depth=10, width=256)` empilha $10$ camadas ocultas ReLU ($784 \to 256 \times 10 \to 10$) e inicializa os pesos de cada camada com desvio padrão `std(n_in, n_out)`:

<!--en:0c33c1bf-->
::: {.slide title="Treinando um MLP de 10 Camadas no Fashion-MNIST"}

<!--en:e1f62e58-->
[Impacto no Treinamento Real]{.kicker}

<!--en:ff060616-->
- **Configuração:** um `DeepMLP` ReLU com 10 camadas ocultas ($784 \to 256 \times 10 \to 10$), 10 épocas no Fashion-MNIST com $\eta = 0.05$.

<!--en:a37fd9a7-->
- **$\mathcal{N}(0, 0.01^2)$:** completamente intreinável — a perda permanece plana em $\log 10 \approx 2.30$ ($10\%$ de acurácia).

<!--en:e075bf74-->
- **Xavier:** começa devagar na época 1 (devido à atenuação de sinal de $2^{-10}$) antes de se recuperar acima de $80\%$ de acurácia.

<!--en:da1becf4-->
- **Inicialização de He:** reduz acentuadamente a perda de treinamento desde a época 1 e alcança $85$–$87\%$ de acurácia de validação de forma estável.

<!--en:9cec53a9-->
::: {.slide title="Atenção: Inicializadores Padrão dos Frameworks Raramente São He" only="pytorch"}

<!--en:81d0cf5f-->
[Armadilha dos Padrões do Framework]{.kicker}

<!--en:0b5ea8d0-->
As camadas lineares padrão dos frameworks *não* usam inicialização de He por padrão — manter os padrões inalterados em uma pilha ReLU simples profunda provoca decaimento progressivo do sinal:

<!--en:70fe5b9b-->
| Camada do framework | Distribuição padrão nativa | Variância dos pesos $\tau^2$ | Multiplicador ReLU $\frac{1}{2}h\tau^2$ ($h = 256$) |

<!--en:d41ca2ae-->
| **PyTorch** `nn.Linear` | $U(-1/\sqrt{n_{\textrm{in}}}, 1/\sqrt{n_{\textrm{in}}})$ | $\frac{1}{3 n_{\textrm{in}}}$ | $\frac{1}{6} \approx 0.167$ por camada |

<!--en:a176ba22-->
| **He Normal explícito** | $\mathcal{N}(0, 2/n_{\textrm{in}})$ | $\frac{2}{n_{\textrm{in}}}$ | **$1.000$ por camada** |

<!--en:af974185-->
::: {.slide title="Atenção: Inicializadores Padrão dos Frameworks Raramente São He" only="tensorflow"}

<!--en:81d0cf5f-2-->
[Armadilha dos Padrões do Framework]{.kicker}

<!--en:0b5ea8d0-2-->
As camadas lineares padrão dos frameworks *não* usam inicialização de He por padrão — manter os padrões inalterados em uma pilha ReLU simples profunda provoca decaimento progressivo do sinal:

<!--en:70fe5b9b-2-->
| Camada do framework | Distribuição padrão nativa | Variância dos pesos $\tau^2$ | Multiplicador ReLU $\frac{1}{2}h\tau^2$ ($h = 256$) |

<!--en:99c8d8d8-->
| **TensorFlow** `Dense` | Glorot uniforme ($n_{\textrm{in}} = n_{\textrm{out}} = h$) | $\frac{1}{n_{\textrm{in}}}$ | $\frac{1}{2} = 0.500$ por camada |

<!--en:a176ba22-2-->
| **He Normal explícito** | $\mathcal{N}(0, 2/n_{\textrm{in}})$ | $\frac{2}{n_{\textrm{in}}}$ | **$1.000$ por camada** |

<!--en:d45ea19f-->
::: {.slide title="Atenção: Inicializadores Padrão dos Frameworks Raramente São He" only="jax"}

<!--en:81d0cf5f-3-->
[Armadilha dos Padrões do Framework]{.kicker}

<!--en:0b5ea8d0-3-->
As camadas lineares padrão dos frameworks *não* usam inicialização de He por padrão — manter os padrões inalterados em uma pilha ReLU simples profunda provoca decaimento progressivo do sinal:

<!--en:70fe5b9b-3-->
| Camada do framework | Distribuição padrão nativa | Variância dos pesos $\tau^2$ | Multiplicador ReLU $\frac{1}{2}h\tau^2$ ($h = 256$) |

<!--en:395606e2-->
| **JAX / Flax** `nnx.Linear` | LeCun normal $\mathcal{N}(0, 1/n_{\textrm{in}})$ | $\frac{1}{n_{\textrm{in}}}$ | $\frac{1}{2} = 0.500$ por camada |

<!--en:a176ba22-3-->
| **He Normal explícito** | $\mathcal{N}(0, 2/n_{\textrm{in}})$ | $\frac{2}{n_{\textrm{in}}}$ | **$1.000$ por camada** |

<!--en:7188d439-->
::: {.slide title="Atenção: Inicializadores Padrão dos Frameworks Raramente São He" only="mxnet"}

<!--en:81d0cf5f-4-->
[Armadilha dos Padrões do Framework]{.kicker}

<!--en:0b5ea8d0-4-->
As camadas lineares padrão dos frameworks *não* usam inicialização de He por padrão — manter os padrões inalterados em uma pilha ReLU simples profunda provoca decaimento progressivo do sinal:

<!--en:70fe5b9b-4-->
| Camada do framework | Distribuição padrão nativa | Variância dos pesos $\tau^2$ | Multiplicador ReLU $\frac{1}{2}h\tau^2$ ($h = 256$) |

<!--en:5f412ff8-->
| **MXNet** `nn.Dense` | Uniforme $U(-0.07, 0.07)$ | $\frac{0.07^2}{3} \approx 0.00163$ | $\approx 0.209$ por camada |

<!--en:a176ba22-4-->
| **He Normal explícito** | $\mathcal{N}(0, 2/n_{\textrm{in}})$ | $\frac{2}{n_{\textrm{in}}}$ | **$1.000$ por camada** |

<!--en:51a32fc7-->
::: {.slide title="Quebra de Simetria: Por Que os Pesos Não Podem Ser Constantes"}

<!--en:2eb43f08-->
[Simetria de Permutação]{.kicker}

<!--en:68a045b5-->
Por que não inicializar deterministicamente cada elemento de $\mathbf{W}^{(1)}$ com a constante $c = \sqrt{2/n_{\textrm{in}}}$, que possui exatamente o quadrado médio de He $c^2 = 2/n_{\textrm{in}}$?

<!--en:05f80feb-->
- **Invariância por permutação:** a saída de um MLP permanece inalterada se permutarmos as colunas de $\mathbf{W}^{(1)}$ e as linhas correspondentes de $\mathbf{W}^{(2)}$.

<!--en:cdd4e784-->
- **Ponto fixo determinístico do SGD:** se todas as colunas de $\mathbf{W}^{(1)}$ começam idênticas ($c$) e todas as linhas de $\mathbf{W}^{(2)}$ começam idênticas ($c_{\textrm{out}}$), cada unidade oculta recebe o mesmo gradiente (diferença `0.00` acima) e permanece idêntica para sempre, reduzindo a largura $h$ a $1$ unidade efetiva.

<!--en:e0e6ac62-->
::: {.slide title="O Que a Inicialização Isolada Não Resolve Durante o Treinamento"}

<!--en:62517a61-->
[Limites da Inicialização]{.kicker}

<!--en:afea9464-->
- **Deriva de correlação após o passo 1:** $\mathrm{Var}[o_j] = n_{\textrm{in}}\tau^2\gamma^2$ supõe pesos e entradas independentes no passo $0$; assim que o SGD atualiza $\mathbf{W}^{(k)}$, os ganhos por camada podem afastar-se de $1$.

<!--en:5864a9b8-->
- **Simetria de reescalonamento da ReLU:** como $\mathrm{ReLU}(\alpha z) = \alpha\,\mathrm{ReLU}(z)$ para $\alpha > 0$, multiplicar os pesos de entrada por $\alpha$ e os pesos de saída por $1/\alpha$ preserva a função mas distorce as normas dos gradientes.

<!--en:720b02ec-->
- **Estabilizadores arquiteturais profundos ($K \ge 50$):** combine a inicialização de He/Xavier com **BatchNorm / LayerNorm** e **conexões residuais de atalho**.

<!--en:d3f14a32-->
::: {.slide title="Teste de Conceitos: Escalas de Inicialização e Simetria"}

<!--en:ffcb46a8-->
[Teste de Conceitos]{.kicker}

<!--en:603c9650-->
Teste sua compreensão da propagação de variância e da quebra de simetria:

<!--en:8f97d295-->
1. **Cálculo da escala de He:** para a primeira camada do nosso MLP ReLU no Fashion-MNIST ($n_{\textrm{in}} = 784 \to n_{\textrm{out}} = 256$), qual desvio padrão dos pesos $\tau$ Xavier e He prescrevem?

<!--en:0979bfea-->
2. **Inicialização para Leaky ReLU:** suponha que uma camada oculta utilize Leaky ReLU $\phi(z) = \max(z, \alpha z)$ com $\alpha = 0.1$. Para $z$ simétrica de média zero, qual é $\mathbb{E}[\phi'(z)^2]$ e qual variância dos pesos $\tau^2$ preserva o quadrado médio?

<!--en:b0dab5ba-->
3. **Quebra de simetria pelo viés:** se todos os pesos começarem em zero ($\mathbf{W}^{(1)} = \mathbf{0}, \mathbf{W}^{(2)} = \mathbf{0}$), inicializar $\mathbf{b}^{(1)}$ com números aleatórios distintos quebra a simetria entre unidades ocultas no passo 1?

<!--en:557b98b6-->
**Respostas:**

<!--en:9e4a8204-->
1. **$\tau$ da primeira camada:** Xavier fornece $\tau = \sqrt{2/(784 + 256)} = \sqrt{2/1040} \approx 0.0439$; He fornece $\tau = \sqrt{2/784} = 1/19.8 \approx 0.0505$ ($5\times$ maior do que $0.01$).

<!--en:5ea0a7f4-->
2. **Leaky ReLU:** $\phi'(z)^2 = 1$ para $z > 0$ (probabilidade $1/2$) e $\alpha^2$ para $z < 0$ (probabilidade $1/2$), logo $\mathbb{E}[\phi'(z)^2] = \frac{1 + \alpha^2}{2}$ e $\tau^2 = \frac{2}{(1 + \alpha^2)n_{\textrm{in}}}$.

<!--en:3e6d2b8c-->
3. **Pesos nulos:** se $\mathbf{W}^{(2)} = \mathbf{0}$, então $\partial L / \partial \mathbf{H} = (\partial L / \partial \mathbf{O})\mathbf{W}^{(2)\top} = \mathbf{0}$, logo $\partial L / \partial \mathbf{W}^{(1)} = \mathbf{0}$ para *todas* as unidades ocultas no passo 1 independentemente de $\mathbf{b}^{(1)}$. Pesos aleatórios são indispensáveis.

<!--en:236a66ff-->
::: {.slide title="Resumo: Estabilidade Numérica e Inicialização"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:07434fe5-->
| Inicialização / regime | Variância dos pesos $\tau^2$ | Multiplicador por camada ($\text{ReLU}$) | Escala do sinal em 10 camadas | Papel e comportamento no aprendizado profundo |

<!--en:13dee1ec-->
| **Fixa pequena $\mathcal{N}(0, 0.01^2)$** | $10^{-4}$ | $\frac{1}{2}h(10^{-4}) = 0.0128$ | $\sim 10^{-17}$ (desaparece) | Congela camadas iniciais; MLP de 10 camadas fica preso em $\log 10$ |

<!--en:ecd409c2-->
| **Fixa grande $\mathcal{N}(0, 1)$** | $1$ | $\frac{1}{2}h(1) = 128$ | $\sim 10^{19}$ (explode) | Transborda `float32` para `inf`/`NaN` ou desestabiliza o SGD |

<!--en:a5df54e8-->
| **Sigmoide ($\sigma(z)$)** | $1/n_{\textrm{in}}$ | $\mathbb{E}[\sigma'(z)^2] \le 1/16$ | $\le 16^{-9} \approx 10^{-11}$ | Inclinação $\le 1/4$ mais saturação nas caudas causa desaparecimento de gradientes |

<!--en:334271e3-->
| **Xavier / Glorot** | $\frac{2}{n_{\textrm{in}} + n_{\textrm{out}}}$ | $\frac{1}{2}$ (em ReLU); $1$ (em $\tanh$) | $2^{-10} \approx 10^{-3}$ (em ReLU) | Padrão para camadas lineares, $\tanh$ e projeções de atenção |

<!--en:f10688e3-->
| **He / Kaiming** | $\frac{2}{n_{\textrm{in}}}$ | $\frac{1}{2}n_{\textrm{in}}\bigl(\frac{2}{n_{\textrm{in}}}\bigr) = 1$ | $\approx 1.0$ em todas as camadas | Padrão para redes ReLU/GELU; treina imediatamente em profundidade |

<!--en:9e2c6d60-->
| **Pesos constantes ($w_{ij} = c$)** | $c^2 = 2/n_{\textrm{in}}$ | Preserva norma, posto $1$ | Todas as colunas idênticas | Não quebra a simetria de permutação; $h$ unidades atuam como $1$ |
