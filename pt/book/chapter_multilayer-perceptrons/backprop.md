<!--en:dfe88535-->
# Retropropagação

<!--en:93f840b7-->
Na :numref:`sec_mlp-implementation`, treinamos todos os $203{,}530$ parâmetros de nosso MLP no Fashion-MNIST sem escrever uma única derivada à mão: a diferenciação automática calculou todos os gradientes para nós. Na :numref:`sec_autograd`, vimos o princípio geral — a diferenciação automática em modo reverso registra a passagem direta como um grafo computacional e percorre a regra da cadeia de trás para a frente a partir da perda escalar.

<!--en:3c8bfbcf-->
Nesta seção, abrimos essa caixa-preta para perceptrons multicamadas. Um MLP inteiro requer apenas **três regras locais de cálculo matricial**: multiplicação de matrizes, soma de vieses com broadcasting e ativação elemento a elemento. Percorrê-las responde a três perguntas essenciais de engenharia:

<!--en:6130e6f7-->
1. Como uma única passagem reversa calcula centenas de milhares de derivadas parciais por não mais que cerca de $2\times$ o custo aritmético de uma passagem direta?

<!--en:68bc102c-->
2. Por que o treinamento consome muito mais memória de GPU do que a inferência, e por que essa memória cresce linearmente com o tamanho do minilote $n$ e com a profundidade $K$?

<!--en:6ee47c78-->
3. Como unidades ReLU mortas e gradientes que desaparecem ou explodem surgem mecanicamente da recorrência reversa?

<!--en:7c4f2d09-->
## Grafos Computacionais

<!--en:f5edf441-->
### Um Grafo Pequeno

<!--en:113b7acd-->
Para revisar a diferenciação em modo reverso em sua forma mais elementar, considere a expressão de três escalares $e = (a + b)\,c$ em $a = 2, b = 1, c = -3$ (:numref:`fig_mdl-mlp-backprop-small`). A *passagem direta* (da esquerda para a direita) calcula $u = a + b = 3$ e $e = u\,c = -9$. A *passagem reversa* (da direita para a esquerda) inicializa $\partial e / \partial e = 1$ e aplica uma derivada local por nó:

<!--en:02aae982-->
- No nó de multiplicação $e = u\,c$: $\partial e / \partial u = c = -3$ e $\partial e / \partial c = u = 3$.

<!--en:34bcecc4-->
- No nó de adição $u = a + b$: $\partial u / \partial a = \partial u / \partial b = 1$, logo $\partial e / \partial a = \partial e / \partial b = -3$.

<!--en:d9319349-->
![Grafo computacional de $e = (a + b)\,c$ em $a = 2, b = 1, c = -3$, mostrando os valores diretos (em preto) e as derivadas em modo reverso $\partial e / \partial (\cdot)$ (em vermelho).](../img/mdl-mlp-backprop-small.svg)

<!--en:dc037565-->
Observe duas regras universais já visíveis aqui: (i) um nó de adição copia inalterado o gradiente recebido para cada parcela, ao passo que um nó de multiplicação multiplica o gradiente recebido pelo *outro* fator (exigindo que a passagem direta armazene em cache $u$ e $c$); e (ii) a passagem reversa percorre o grafo em *ordem topológica reversa*.

<!--en:2abc79ed-->
### O Grafo de um MLP

<!--en:f1ab404a-->
Considere agora nosso MLP de uma camada oculta (:numref:`fig_forward`) em um minilote $\mathbf{X} \in \mathbb{R}^{n \times d}$ com parâmetros $\mathbf{W}^{(1)} \in \mathbb{R}^{d \times h}$, $\mathbf{b}^{(1)} \in \mathbb{R}^h$, $\mathbf{W}^{(2)} \in \mathbb{R}^{h \times q}$, $\mathbf{b}^{(2)} \in \mathbb{R}^q$ e penalidade $\ell_2$ de decaimento de pesos $s = \frac{\lambda}{2}(\|\mathbf{W}^{(1)}\|_{\textrm{F}}^2 + \|\mathbf{W}^{(2)}\|_{\textrm{F}}^2)$:

<!--en:0d0c3a5d-->
em que $L$ é a perda média de entropia cruzada sobre o minilote e $\|\mathbf{W}\|_{\textrm{F}}^2 = \sum_{r,j} w_{rj}^2$ é o quadrado da norma de Frobenius.

<!--en:d0836c3f-->
![Grafo computacional da passagem direta de um MLP de uma camada oculta com decaimento de pesos ($d = 784, h = 256, q = 10$). Os nós de parâmetros estão sombreados; cada matriz de pesos alimenta tanto sua camada afim quanto a penalidade de regularização $s$.](../img/mdl-mlp-forward-graph.svg)

<!--en:17b008a9-->
## Retropropagação em um MLP

<!--en:798c3056-->
### Regras Locais para Matrizes

<!--en:0f7bdb09-->
Para qualquer matriz $\mathbf{A}$, escrevemos $\partial J / \partial \mathbf{A}$ para a matriz de derivadas parciais $(\partial J / \partial a_{ij})$ com *exatamente a mesma forma* de $\mathbf{A}$. Três regras locais vetor–jacobiano (:numref:`subsec_mdl-layer-vjp`) dão conta de todas as camadas de um MLP:

<!--en:7fd937bb-->
1. **Multiplicação de matrizes ($\mathbf{A} = \mathbf{X}\mathbf{W}$ com $\mathbf{X} \in \mathbb{R}^{n \times d}, \mathbf{W} \in \mathbb{R}^{d \times h}$):** dado o gradiente vindo de cima $\mathbf{G} = \partial J / \partial \mathbf{A} \in \mathbb{R}^{n \times h}$, como $a_{ij} = \sum_r x_{ir} w_{rj}$, a regra da cadeia produz $\partial J / \partial w_{rj} = \sum_i x_{ir} g_{ij}$ e $\partial J / \partial x_{ir} = \sum_j g_{ij} w_{rj}$, ou em forma matricial:
   $$
   \frac{\partial J}{\partial \mathbf{W}} = \mathbf{X}^\top \mathbf{G}, \qquad
   \frac{\partial J}{\partial \mathbf{X}} = \mathbf{G}\,\mathbf{W}^\top.
   $$
   :eqlabel:`eq_backprop-matmul`
   Observe como as formas se encaixam perfeitamente: $\mathbf{X}^\top\mathbf{G}$ tem dimensões $(d \times n)(n \times h) = d \times h$ (coincidindo com $\mathbf{W}$), e $\mathbf{G}\mathbf{W}^\top$ tem dimensões $(n \times h)(h \times d) = n \times d$ (coincidindo com $\mathbf{X}$). Exatamente como na multiplicação escalar, calcular $\partial J / \partial \mathbf{W}$ requer a entrada $\mathbf{X}$ armazenada em cache, enquanto calcular $\partial J / \partial \mathbf{X}$ propaga o sinal de erro de volta por meio de $\mathbf{W}^\top$.

<!--en:786b77d2-->
2. **Soma de vieses com broadcasting ($\mathbf{Z} = \mathbf{A} + \mathbf{b}$ com $\mathbf{b} \in \mathbb{R}^h$):** como $b_j$ é somado a cada linha $i$ da coluna $j$, $\partial J / \partial \mathbf{A} = \mathbf{G}$ passa diretamente sem alteração, enquanto $\partial J / \partial \mathbf{b} = \mathbf{G}^\top\mathbf{1}_n$ soma $\mathbf{G}$ ao longo dos $n$ exemplos (linhas).

<!--en:32d98056-->
3. **Ativação elemento a elemento ($\mathbf{H} = \phi(\mathbf{Z})$):** como $h_{ij} = \phi(z_{ij})$ depende apenas do elemento $(i, j)$, o gradiente vindo de cima é modulado elemento a elemento (produto de Hadamard $\odot$) pela inclinação local da ativação:
   $$\frac{\partial J}{\partial \mathbf{Z}} = \frac{\partial J}{\partial \mathbf{H}} \odot \phi'(\mathbf{Z}).$$

<!--en:e2e02f72-->
### A Passagem Reversa

<!--en:a55b8c8b-->
Partindo de $\partial J / \partial \mathbf{O} = \frac{1}{n}(\hat{\mathbf{Y}} - \mathbf{Y})$ (:numref:`subsec_softmax_and_derivatives`, em que $\hat{\mathbf{Y}} = \mathrm{softmax}(\mathbf{O})$ e $\mathbf{Y} \in \{0, 1\}^{n \times q}$ é a matriz de rótulos one-hot) e de $\partial s / \partial \mathbf{W}^{(k)} = \lambda \mathbf{W}^{(k)}$, aplicar nossas três regras em ordem topológica reversa da saída até a entrada fornece a passagem reversa completa do MLP:

<!--en:aa31ea54-->
Para um MLP geral de $K$ camadas ($\mathbf{Z}^{(k)} = \mathbf{H}^{(k-1)}\mathbf{W}^{(k)} + \mathbf{b}^{(k)}, \mathbf{H}^{(k)} = \phi(\mathbf{Z}^{(k)})$), cada camada $k = K-1, \ldots, 1$ executa exatamente o mesmo módulo em duas etapas:

<!--en:7bf4dd3f-->
### Um Exemplo Resolvido

<!--en:b248a355-->
Vamos acompanhar à mão a :eqref:`eq_backprop-mlp` em uma rede minúscula ($n = 1, d = h = 2, q = 1$, ativação ReLU, vieses nulos, $\lambda = 0$ e perda quadrática $L = \frac{1}{2}(o - y)^2$):

<!--en:46a61340-->
Na passagem direta (:numref:`fig_mdl-mlp-backprop-graph`), temos $\mathbf{Z} = \mathbf{X}\mathbf{W}^{(1)} = \begin{bmatrix} -1 & 2 \end{bmatrix}$, $\mathbf{H} = \mathrm{ReLU}(\mathbf{Z}) = \begin{bmatrix} 0 & 2 \end{bmatrix}$ (a unidade 1 está inativa), $o = \mathbf{H}\mathbf{W}^{(2)} = -2$ e $L = \frac{1}{2}(-2)^2 = 2$. Na passagem reversa, $\partial L / \partial o = o - y = -2$, e

<!--en:e83fafed-->
Observe que toda a primeira coluna de $\partial L / \partial \mathbf{W}^{(1)}$ vale zero: como $z_1 = -1 < 0$, $\phi'(z_1) = 0$ impede que o gradiente vindo de cima $\partial L / \partial h_1 = -4$ alcance qualquer peso conectado à unidade 1.

<!--en:2fd42c2f-->
![Valores diretos (em preto) e gradientes reversos (em vermelho) para o exemplo resolvido :eqref:`eq_backprop-example`. Como $z_1 = -1 < 0$, a porta ReLU zera $\partial L / \partial z_1$ e toda a primeira coluna de $\partial L / \partial \mathbf{W}^{(1)}$.](../img/mdl-mlp-backprop-graph.svg)

<!--en:4f5d3d74-->
### Verificando a Passagem Reversa em um Minilote

<!--en:70adbda6-->
Vamos implementar a :eqref:`eq_backprop-mlp` em `mlp_backward` e verificá-la em ponto flutuante de 64 bits contra a diferenciação automática de cada framework em um minilote aleatório $256 \times 784$ ($h = 256, q = 10, \lambda = 10^{-3}$):

<!--en:118d7b60-->
Vamos gerar um minilote aleatório de 256 exemplos com exatamente as dimensões e a inicialização da :numref:`sec_mlp-implementation` mais $\lambda = 10^{-3}$, comparando `mlp_backward` com a diferenciação automática nativa de cada framework. Seguindo as boas práticas de verificação de gradientes, executamos em ponto flutuante de 64 bits (cujo piso de arredondamento de ~$10^{-16}$ detecta com clareza até minúsculos erros algébricos) e informamos a discrepância relativa máxima por tensor de parâmetros.

<!--en:b1140cd7-->
Todos os gradientes de parâmetros coincidem com a diferenciação automática dentro de um erro relativo de $10^{-15}$, apenas algumas unidades do épsilon de máquina em precisão dupla $2.2 \times 10^{-16}$.

<!--en:08580c55-->
## Memória e Computação

<!--en:7fa4ab64-->
### Ativações Armazenadas vs. Memória de Parâmetros

<!--en:9269bfbf-->
Olhando para a :eqref:`eq_backprop-mlp`, calcular $\partial J / \partial \mathbf{W}^{(2)}$ e $\partial J / \partial \mathbf{W}^{(1)}$ durante a passagem reversa exige que a passagem direta retenha $\mathbf{X}$, $\mathbf{H}$ (que, para a ReLU, também codifica a máscara $\mathbf{Z} > 0$) e $\hat{\mathbf{Y}}$. Em nosso MLP do Fashion-MNIST ($d = 784, h = 256, q = 10$) com tamanho de minilote $n = 256$, esses tensores em cache armazenam

<!--en:266b7ecd-->
já superando os $203{,}530$ parâmetros ($\approx 0.8\textrm{ MB}$). Em uma rede de $K$ camadas, a memória de ativações cresce linearmente *tanto* com o tamanho do lote $n$ *quanto* com a profundidade $K$, ao passo que a inferência pode descartar as ativações de cada camada imediatamente após calcular a camada seguinte.

<!--en:bb419b69-->
### Custo Aritmético

<!--en:45c6d9f1-->
Na passagem direta, cada exemplo realiza $d h + h q = 784 \times 256 + 256 \times 10 = 203{,}264$ multiplicações-adições. Na passagem reversa, cada multiplicação matricial interna $\mathbf{H}^{(k-1)}\mathbf{W}^{(k)}$ gera *duas* multiplicações matriciais reversas do mesmo tamanho ($\mathbf{H}^{(k-1)\top}\mathbf{G}$ para os pesos e $\mathbf{G}\mathbf{W}^{(k)\top}$ para as ativações abaixo), enquanto a primeira camada precisa apenas de $\mathbf{X}^\top\mathbf{G}_Z$ (já que $\partial J / \partial \mathbf{X}$ não é necessário). Para nosso MLP de duas camadas, a passagem reversa realiza, portanto, $d h + 2 h q = 205{,}824$ multiplicações-adições, aproximadamente o mesmo que a passagem direta: a primeira camada concentra quase todo o trabalho e precisa de um único produto reverso. Em uma rede profunda, quase todas as camadas são internas, de modo que a passagem reversa custa $\sim 2\times$ a passagem direta e um passo completo de treinamento custa cerca de $3\times$ a inferência direta. De qualquer maneira, todas as $203{,}530$ derivadas custam apenas uma ou duas passagens diretas extras, ao passo que uma diferença finita unilateral gasta uma passagem direta extra para um *único* parâmetro escalar.

<!--en:30ac03ff-->
## Resumo

<!--en:c3f7335d-->
A retropropagação em um perceptron multicamadas reduz-se a três regras matriciais locais aplicadas em ordem topológica reversa: $\partial J / \partial \mathbf{W} = \mathbf{X}^\top\mathbf{G}$ e $\partial J / \partial \mathbf{X} = \mathbf{G}\mathbf{W}^\top$ para produtos matriciais $\mathbf{A} = \mathbf{X}\mathbf{W}$, soma das linhas $\mathbf{G}^\top\mathbf{1}$ para vieses com broadcasting e modulação elemento a elemento $\mathbf{G} \odot \phi'(\mathbf{Z})$ para ativações, somando os gradientes recebidos sempre que um parâmetro alimenta tanto a perda nos dados quanto o decaimento de pesos. Como $\mathbf{X}^\top\mathbf{G}$ depende das entradas diretas de cada camada, o treinamento precisa armazenar em cache as ativações intermediárias ao longo da varredura direta, exigindo memória $O(nKh)$ que cresce linearmente com o tamanho do lote e a profundidade. Em troca, uma única varredura reversa calcula todos os gradientes dos parâmetros em no máximo cerca do dobro dos FLOPs de uma passagem direta.

<!--en:2294243a-->
## Exercícios

<!--en:449eeca1-->
1. **Jacobiano de uma camada.** O gradiente do escalar $J$ em relação a $\mathbf{W}^{(2)} \in \mathbb{R}^{h \times q}$ tem a mesma forma de $\mathbf{W}^{(2)}$. A derivada da matriz $\mathbf{O} = \mathbf{H}\mathbf{W}^{(2)} \in \mathbb{R}^{n \times q}$ em relação a $\mathbf{W}^{(2)}$ é um objeto maior, com um elemento $\partial o_{ij} / \partial w_{rt}$ para cada combinação dos quatro índices.
    1. Quantos elementos tem $\partial \mathbf{O} / \partial \mathbf{W}^{(2)}$, e quantos deles podem ser não nulos?
    1. Avalie a regra da cadeia $\partial J / \partial w_{rt} = \sum_{i, j} (\partial J / \partial o_{ij})(\partial o_{ij} / \partial w_{rt})$ para recuperar $\mathbf{H}^\top \partial J / \partial \mathbf{O}$.
    1. Quanta memória $\partial \mathbf{O} / \partial \mathbf{W}^{(2)}$ ocuparia em ponto flutuante de 32 bits para o MLP da :numref:`sec_mlp-implementation` com $n = 256$? Explique por que a retropropagação nunca forma esse tensor.

<!--en:808a22a0-->
1. **Memória de uma rede mais profunda.** Considere um MLP com $d$ entradas, $q$ saídas e $K$ camadas, das quais as $K - 1$ camadas ocultas são camadas ReLU de largura $h$, treinado em minilotes de $n$ exemplos.
    1. Usando a fórmula para $K$ camadas apresentada no texto, liste os valores lidos pela passagem reversa e conte-os. Conte também os parâmetros.
    1. A previsão pode descartar cada valor assim que a camada seguinte o tiver utilizado. Conte o maior número de valores que a previsão mantém simultaneamente em qualquer instante.
    1. Para $d = 784$, $h = 256$ e $q = 10$, encontre o menor tamanho de minilote no qual os valores armazenados superam em número os parâmetros, para $K = 2$ e para $K = 11$.

<!--en:1db58f6f-->
1. [code] **Verificação de gradientes.** Antes da diferenciação automática, verificava-se uma passagem reversa escrita à mão comparando-a com diferenças finitas.
    1. Escolha um elemento $w$ de $\mathbf{W}^{(1)}$ e compare seu gradiente obtido por `mlp_backward` com a diferença central $\bigl(J(w + \epsilon) - J(w - \epsilon)\bigr) / (2\epsilon)$ para $\epsilon = 10^{-1}, 10^{-2}, \ldots, 10^{-7}$, uma vez em ponto flutuante de 32 bits e outra em 64 bits. Trace o erro relativo contra $\epsilon$ em eixos logarítmicos.
    1. Explique o formato das curvas. Qual erro diminui com $\epsilon$, qual aumenta, e onde eles se equilibram em cada precisão?
    1. A verificação pode acusar falha mesmo quando o gradiente está correto se uma pré-ativação estiver a menos de $\epsilon$ de zero. Explique por quê e como evitar esse problema.

<!--en:5fc8b664-->
1. **Modo direto.** A retropropagação inicializa $\partial J / \partial J = 1$ na saída e varre o grafo de trás para a frente. A diferenciação em modo direto, em vez disso, inicializa $\partial w / \partial w = 1$ em um parâmetro escalar escolhido $w$ e varre o grafo para a frente: cada nó calcula a derivada de seu valor em relação a $w$ a partir das derivadas de suas entradas.
    1. Use o modo direto para recalcular $\partial L / \partial \mathbf{W}^{(1)}$ para a rede na :eqref:`eq_backprop-example`, uma varredura por elemento de $\mathbf{W}^{(1)}$.
    1. De quantas varreduras cada modo precisa para obter todos os seis gradientes de pesos dessa rede? Quais produtos o modo direto recalcula em todas as varreduras e que o modo reverso calcula apenas uma vez?

    *Adaptado de Simon Prince, [Understanding Deep Learning](https://udlbook.github.io/udlbook/), Problemas 7.12 e 7.13.*

<!--en:346234ed-->
1. [extended] **Motor de autograd.** ● Construa um pequeno motor de diferenciação automática e use-o para recalcular os gradientes da rede na :eqref:`eq_backprop-example`.
    1. Escreva uma classe escalar `Value` que registre, para cada resultado, suas entradas e a operação que o produziu (o grafo computacional), oferecendo suporte a `+`, `*` e `relu`. (*Dica:* implemente `__add__` e `__mul__` de modo que cada método retorne um novo `Value` guardando referências aos seus pais e uma pequena função que propague o gradiente por um passo.)
    1. Implemente `backward()`: ordene o grafo topologicamente, inicialize o gradiente da saída com $1$ e visite os nós em ordem reversa, deixando cada nó repassar seu gradiente aos pais. Certifique-se de que os gradientes *se acumulem* (`+=`, e não `=`) quando um mesmo valor for usado mais de uma vez.
    1. Recalcule o grafo da :numref:`fig_mdl-mlp-backprop-small` e o exemplo resolvido :eqref:`eq_backprop-example` com seu motor (desdobrando os produtos matriciais em escalares) e compare os gradientes com aqueles deduzidos nesta seção.
    1. Considere a cadeia na qual uma entrada escalar $x$ produz $v_i = f_i(x)$ para $i = 1, 2, 3$, o valor intermediário $m = v_1 + v_2 + v_3$, os valores $p_j = g_j(m)$ para $j = 1, 2, 3$ e a perda $L = p_1 + p_2 + p_3$. Escreva $\alpha_i = f_i'(x)$ e $\beta_j = g_j'(m)$. A regra da cadeia escrita como soma sobre caminhos enumera $3 \times 3 = 9$ caminhos de $x$ até $L$, cada um contribuindo com o produto $\alpha_i \beta_j$. Mostre que seu motor, em vez disso, calcula $(\alpha_1 + \alpha_2 + \alpha_3)(\beta_1 + \beta_2 + \beta_3)$ acumulando o gradiente em $m$ uma única vez, e explique por que esse compartilhamento mantém a retropropagação viável em redes profundas.

    *Adaptado de Andrej Karpathy, [micrograd](https://github.com/karpathy/micrograd), `micrograd/engine.py`.*
   :exlabel:`ex_backprop-autograd-engine`

<!--en:d24f2249-->
[Discussões](https://d2l.discourse.group/t/102)

<!--en:cefa09b6-->
Retropropagação e Grafos Computacionais em MLPs<br>**DAGs em modo reverso · regras matriciais locais · passagem reversa de 5 linhas em MLP · memória de ativações e custo em FLOPs**

<!--en:ffe91e05-->
::: {.slide title="Por Que Uma Passagem Reversa Calcula Todos os 203 530 Gradientes"}

<!--en:00b9344a-->
[Abrindo a Caixa-Preta]{.kicker}

<!--en:150ba285-->
- **Diferenças finitas vs. modo reverso:** perturbar cada peso escalar $w \pm \epsilon$ exigiria $203{,}530$ passagens diretas por passo; a diferenciação em modo reverso calcula *todos* os gradientes de parâmetros em **no máximo $\sim 2\times$ os FLOPs de uma única passagem direta**.

<!--en:7dad2e69-->
- **Erros intermediários compartilhados:** a retropropagação calcula a sensibilidade superior de cada camada $\partial J / \partial \mathbf{Z}^{(k)}$ *uma única vez* do topo até a base e obtém $\partial J / \partial \mathbf{W}^{(k)}$ com um único produto matricial.

<!--en:dae56e1b-->
- **O preço de memória do treinamento:** formar $\mathbf{H}^{(k-1)\top}\mathbf{G}_{\mathbf{Z}^{(k)}}$ exige manter em cache as ativações diretas de todas as camadas ocultas, ocupando $O(nKh)$ de RAM na GPU.

<!--en:80281870-->
::: {.slide title="Um Grafo Computacional de Três Nós: Direto e Reverso"}

<!--en:c166b87e-->
[Grafos Computacionais · Anatomia Escalar]{.kicker}

<!--en:f8e88bd0-->
Para enxergar a diferenciação em modo reverso em sua forma mais elementar, acompanhe $e = (a + b)\,c$ em $a = 2, b = 1, c = -3$:

<!--en:1c1dfb36-->
- **Passagem direta (da esquerda para a direita):** avalia e armazena em cache os valores intermediários: $u = a + b = 3$ e depois $e = u\,c = -9$.

<!--en:7d09f9a6-->
- **Passagem reversa (da direita para a esquerda):** inicializa $\partial e / \partial e = 1$ e aplica uma derivada local por nó em ordem topológica reversa:
  - **Nó de multiplicação ($e = u\,c$):** troca e multiplica pela *outra* entrada armazenada em cache: $\partial e / \partial u = c = -3$ e $\partial e / \partial c = u = 3$.
  - **Nó de adição ($u = a + b$):** encaminha o gradiente recebido sem alteração para ambos os ramos: $\partial e / \partial a = \partial e / \partial b = -3$.

<!--en:31d7c373-->
::: {.slide title="Grafo Computacional de um MLP Regularizado"}

<!--en:c632b454-->
[Grafos Computacionais · DAG Matricial]{.kicker}

<!--en:eadc9beb-->
Para um minilote $\mathbf{X} \in \mathbb{R}^{n \times d}$, nosso MLP de uma camada oculta com decaimento de pesos $\ell_2$ $s = \frac{\lambda}{2}(\|\mathbf{W}^{(1)}\|_{\textrm{F}}^2 + \|\mathbf{W}^{(2)}\|_{\textrm{F}}^2)$ forma um grafo acíclico direcionado:

<!--en:5a589966-->
- **Cadeia da passagem direta:** $\mathbf{Z} = \mathbf{X}\mathbf{W}^{(1)} + \mathbf{b}^{(1)}$ $\to$ $\mathbf{H} = \phi(\mathbf{Z})$ $\to$ $\mathbf{O} = \mathbf{H}\mathbf{W}^{(2)} + \mathbf{b}^{(2)}$:
  $$J = L(\mathbf{O}, \mathbf{Y}) + s$$

<!--en:885d08d9-->
- **Nós de parâmetros ramificados (sombreados):** cada matriz de pesos $\mathbf{W}^{(k)}$ alimenta *dois* filhos — sua camada afim e a penalidade de Frobenius $s$.

<!--en:a7ab9a20-->
- **Regra da cadeia multivariada em ramificações:** sempre que um nó alimenta múltiplos caminhos adiante, seu gradiente reverso é a **soma** (`+=`) dos gradientes que retornam por todas as arestas de saída.

<!--en:fb6750af-->
::: {.slide title="Regra Local 1: Multiplicação de Matrizes A = XW"}

<!--en:304ee12b-->
[Cálculo Matricial Local]{.kicker}

<!--en:0c4a8f41-->
- **Expansão em coordenadas:** o elemento $w_{rj}$ influencia cada exemplo $i$ na coluna $j$ ($\sum_i x_{ir} g_{ij}$), enquanto o elemento $x_{ir}$ influencia cada unidade de saída $j$ na linha $i$ ($\sum_j g_{ij} w_{rj}$).

<!--en:8f36b97e-->
- **Verificação pelas formas:** $\mathbf{X}^\top\mathbf{G}$ é a *única* maneira de multiplicar $(n \times d)$ e $(n \times h)$ obtendo $(d \times h)$ — o que exige a entrada direta $\mathbf{X}$ armazenada em cache.

<!--en:00b8514b-->
::: {.slide title="Regras Locais 2 e 3: Vieses com Broadcasting e Ativações"}

<!--en:304ee12b-2-->
[Cálculo Matricial Local]{.kicker}

<!--en:e634be2f-->
- **Viés com broadcasting ($\mathbf{Z} = \mathbf{A} + \mathbf{b}$):** copia $\mathbf{G}$ inalterado para $\mathbf{A}$ e soma ao longo do eixo do lote (`G.sum(axis=0)`).

<!--en:93d29a19-->
- **Ativação elemento a elemento ($\mathbf{H} = \phi(\mathbf{Z})$):** modula o gradiente vindo de cima elemento a elemento (produto de Hadamard $\odot$) pela inclinação local $\phi'(z_{ij})$.

<!--en:b68ad3e4-->
::: {.slide title="A Passagem Reversa Completa de Cinco Linhas de um MLP"}

<!--en:f7d3012f-->
[Montando a Varredura Reversa]{.kicker}

<!--en:f545a8c8-->
- **Atribuição de crédito do topo à base:** inicializa $\mathbf{G}_{\mathbf{O}} = \frac{1}{n}(\hat{\mathbf{Y}} - \mathbf{Y})$ nos logits do softmax e obtém $\nabla\mathbf{W}^{(2)} = \mathbf{H}^\top\mathbf{G}_{\mathbf{O}} + \lambda\mathbf{W}^{(2)}$.

<!--en:08e384b5-->
- **Roteamento do erro oculto:** projeta $\mathbf{G}_{\mathbf{O}}\mathbf{W}^{(2)\top}$ de volta às unidades ocultas, modula por $\odot\,\phi'(\mathbf{Z})$ e forma $\nabla\mathbf{W}^{(1)} = \mathbf{X}^\top\mathbf{G}_{\mathbf{Z}} + \lambda\mathbf{W}^{(1)}$.

<!--en:21e3f219-->
::: {.slide title="Generalizando para K Camadas: A Recorrência Reversa"}

<!--en:66910ece-->
[Recorrência em MLPs Profundos]{.kicker}

<!--en:ae9382f3-->
- **Módulo de camada em duas etapas:** cada camada oculta $k = K - 1, \ldots, 1$ projeta os erros superiores por $\mathbf{W}^{(k+1)\top}$, modula por $\odot\,\phi'(\mathbf{Z}^{(k)})$ e calcula $\mathbf{H}^{(k-1)\top}\mathbf{G}_{\mathbf{Z}^{(k)}}$.

<!--en:2140e1df-->
- **Cadeia de produtos ao longo da profundidade:** multiplicar repetidamente por $\mathbf{W}^{(k)\top}$ e $\phi'(\mathbf{Z}^{(k)})$ explica por que os gradientes desaparecem ou explodem em redes profundas.

<!--en:0fe6ad9f-->
::: {.slide title="Exemplo Numérico Resolvido: Passagens Direta e Reversa à Mão"}

<!--en:0a27393b-->
[Exemplo Resolvido · Números]{.kicker}

<!--en:f5c368f1-->
- **Configuração ($2 \to 2 \to 1$ ReLU):** $\mathbf{X} = [1, 2]$, $\mathbf{W}^{(1)} = \begin{bmatrix} 1 & 0 \\ -1 & 1 \end{bmatrix}$, $\mathbf{W}^{(2)} = [2, -1]^\top$, $y = 0$, $L = \frac{1}{2}(o - y)^2$.

<!--en:de1aec6c-->
- **Passagem direta:** $\mathbf{Z} = [-1, 2] \to \mathbf{H} = [0, 2] \to o = -2 \to L = 2$.

<!--en:ad645a55-->
- **Passagem reversa:** $\partial L/\partial o = -2 \implies \nabla\mathbf{H} = [-4, 2] \implies \nabla\mathbf{Z} = [-4, 2] \odot [0, 1] = [0, 2]$, zerando a coluna 1 de $\nabla\mathbf{W}^{(1)}$.

<!--en:a3be2b57-->
::: {.slide title="Visualizando a Porta ReLU Morta no Grafo Reverso"}

<!--en:b9fee103-->
[Exemplo Resolvido · Grafo]{.kicker}

<!--en:d8c8e724-->
Inspecionar os valores diretos (em preto) e as derivadas em modo reverso (em vermelho) no grafo computacional explica mecanicamente como uma **unidade ReLU morta** congela o aprendizado:

<!--en:b0688692-->
- **Coluna de entrada zerada:** embora a unidade 1 tenha uma grande sensibilidade vinda de cima $\partial L / \partial h_1 = -4$, sua pré-ativação negativa $z_1 = -1 < 0$ define a inclinação da ReLU como $\phi'(z_1) = 0$.

<!--en:63815ea4-->
- **Travamento permanente se inativa em todo o conjunto de dados:** o bloqueio $\partial L / \partial z_1 = 0$ zera toda a primeira coluna de $\partial L / \partial \mathbf{W}^{(1)}$ ($\begin{bmatrix} 0 & 0 \end{bmatrix}^\top$), de modo que a coluna 1 de $\mathbf{W}^{(1)}$ nunca se atualiza.

<!--en:550d1a10-->
::: {.slide title="Implementando a Passagem Reversa de Cinco Linhas em Código"}

<!--en:871c4e3e-->
[Verificando a Retropropagação contra o Autograd]{.kicker}

<!--en:7cd802aa-->
Traduzimos diretamente nossas cinco equações matriciais em `mlp_backward(X, Y, W1, b1, W2, b2, lambd)`:

<!--en:ade79fab-->
Observe que, para a ReLU, armazenar $\mathbf{H}$ (ou $\mathbf{Z}$) basta para avaliar a máscara binária `(Z > 0)` na linha `G_Z = (G_O @ W2.T) * (Z > 0)`.

<!--en:5d96c8cb-->
::: {.slide title="Verificação de Gradiente em Float64: Coincidindo com o Autograd até 10⁻¹⁵"}

<!--en:871c4e3e-2-->
[Verificando a Retropropagação contra o Autograd]{.kicker}

<!--en:25b33e0d-->
Executar tanto `mlp_backward` quanto o `autograd` do framework em ponto flutuante de 64 bits (`float64`, épsilon de máquina $\approx 2.2 \times 10^{-16}$) em um minilote aleatório $256 \times 784$ verifica nossa dedução dentro de um erro relativo de $10^{-15}$:

<!--en:14347382-->
::: {.slide title="Por Que o Treinamento Usa Mais Memória que a Inferência"}

<!--en:24f0683f-->
[Custo de Sistemas · Memória de Ativações]{.kicker}

<!--en:cb40bdc7-->
- **Inferência ($O(nh)$ de RAM):** sobrescreve o buffer de ativações de cada camada assim que a camada seguinte termina.

<!--en:b197aa82-->
- **Treinamento ($O(nKh)$ de RAM):** precisa manter em cache $\mathbf{X}$ ($0.80\textrm{ MB}$), $\mathbf{H}$ ($0.26\textrm{ MB}$) e $\hat{\mathbf{Y}}$ ($0.01\textrm{ MB}$) até que a passagem reversa forme $\mathbf{H}^{(k-1)\top}\mathbf{G}_{\mathbf{Z}^{(k)}}$.

<!--en:27d97f97-->
- **Escala com o lote:** mesmo para um MLP de 1 camada oculta em $n = 256$, as ativações armazenadas em cache ($1.08\textrm{ MB}$) superam os parâmetros do modelo ($0.81\textrm{ MB}$).

<!--en:c5d73f20-->
::: {.slide title="Custo Aritmético: Por Que a Passagem Reversa Custa ~2× a Direta em Redes Profundas"}

<!--en:1848d3ca-->
[Custo de Sistemas · FLOPs]{.kicker}

<!--en:58a4b519-->
- **Passagem direta ($203{,}264$ MACs / imagem):** calcula um produto matricial por camada ($\mathbf{X}\mathbf{W}^{(1)}$ e $\mathbf{H}\mathbf{W}^{(2)}$).

<!--en:92762c7a-->
- **Passagem reversa ($205{,}824$ MACs / imagem):** toda multiplicação matricial interna direta $\mathbf{H}^{(k-1)}\mathbf{W}^{(k)}$ gera **duas** multiplicações matriciais reversas com a mesma contagem de FLOPs ($\mathbf{H}^{(k-1)\top}\mathbf{G}$ e $\mathbf{G}\mathbf{W}^{(k)\top}$).

<!--en:799c3afa-->
- **Regra prática de 3×:** em nosso MLP de 2 camadas, a passagem reversa ≈ passagem direta (a primeira camada dispensa $\partial J/\partial \mathbf{X}$); em redes profundas quase todas as camadas são internas, de modo que a passagem reversa custa $\approx 2\times$ os FLOPs da direta e um passo completo de treinamento custa $\approx 3\times$ os FLOPs da inferência.

<!--en:043907fd-->
::: {.slide title="Modo Reverso vs. Modo Direto e Diferenças Finitas"}

<!--en:9420b48e-->
[Custo de Sistemas · Comparação Algorítmica]{.kicker}

<!--en:54396114-->
Por que o aprendizado profundo apoia-se na retropropagação em modo reverso em vez da diferenciação em modo direto ou das diferenças finitas numéricas para uma perda escalar $J: \mathbb{R}^P \to \mathbb{R}$ ($P = 203{,}530$)?

<!--en:01373feb-->
| Método de diferenciação | O que uma varredura calcula | Varreduras necessárias para $\nabla J \in \mathbb{R}^P$ | Memória de ativações | FLOPs totais / passo ($P = 203{,}530$) |

<!--en:e3dcea2a-->
| **Diferenças finitas** $\frac{J(w+\epsilon)-J(w-\epsilon)}{2\epsilon}$ | $1$ derivada direcional escalar | $P$ (ou $2P$ centrais) | $O(nh)$ (sem cache) | $\sim 203{,}530 \times$ direta ($\sim 4 \times 10^{10}$) |

<!--en:c19f1d9c-->
| **Modo direto** (semente $\dot{w}_i = 1$) | Tangentes $\partial (\cdot) / \partial w_i$ para 1 peso | $P$ varreduras diretas | $O(nh)$ (sem cache) | $\sim 203{,}530 \times$ direta |

<!--en:ef868ba6-->
| **Modo reverso (Backprop)** (semente $\bar{J} = 1$) | Adjuntos $\partial J / \partial (\cdot)$ para **todos** os pesos | **$1$ varredura reversa** | **$O(nKh)$ em cache** | **$\sim 3 \times$ direta ($\sim 6 \times 10^5$)** |

<!--en:f75f89af-->
O modo reverso exige $O(1)$ varreduras para saídas escalares com muitas entradas ($P \gg 1$), ao passo que o modo direto só é preferível quando o número de saídas supera o de entradas ($q \gg P$).

<!--en:b73cda75-->
::: {.slide title="Teste de Conceitos: Formas, Escala de Memória e Jacobianos"}

<!--en:ffcb46a8-->
[Teste de Conceitos]{.kicker}

<!--en:4281f3c3-->
Teste seu domínio da mecânica da retropropagação e de seu custo computacional:

<!--en:3b454001-->
1. **Soma de produtos externos:** em nosso MLP do Fashion-MNIST com tamanho de lote $n = 256$, $\mathbf{X}^\top\mathbf{G}_{\mathbf{Z}}$ tem forma $(784, 256) \times (256, 256) = (784, 256)$. Escrita como soma sobre os exemplos $i = 1, \ldots, 256$, qual matriz de posto 1 cada exemplo contribui?

<!--en:16d46932-->
2. **Memória de ativações em 10 camadas:** se aprofundarmos nosso MLP para $10$ camadas ocultas de largura $256$ ($n = 256$), quantos megabytes de ativações em `float32` o treinamento deve armazenar em cache por minilote em comparação com a memória dos parâmetros?

<!--en:e6a84cac-->
3. **Por que não formar o jacobiano completo?** Quanta memória em `float32` ocuparia o tensor 4D completo $\partial \mathbf{O} / \partial \mathbf{W}^{(2)}$ de forma $(n, q, h, q) = (256, 10, 256, 10)$ se fosse materializado explicitamente?

<!--en:557b98b6-->
**Respostas:**

<!--en:53e1aa1d-->
1. **Soma de produtos externos:** $\mathbf{X}^\top\mathbf{G}_{\mathbf{Z}} = \sum_{i=1}^{256} \mathbf{x}_i \mathbf{g}_{\mathbf{z}, i}^\top$, em que $\mathbf{x}_i \in \mathbb{R}^{784}$ é a entrada do exemplo $i$ e $\mathbf{g}_{\mathbf{z}, i} \in \mathbb{R}^{256}$ é o gradiente de sua pré-ativação.

<!--en:f3de1c92-->
2. **Memória em profundidade 10:** $\mathbf{X}$ ($200{,}704$) + $10 \times \mathbf{H}^{(k)}$ ($10 \times 65{,}536$) + $\hat{\mathbf{Y}}$ ($2{,}560$) $= 858{,}624$ floats $\approx 3.43\textrm{ MB}$ (superando os $795{,}658$ parâmetros $\approx 3.18\textrm{ MB}$).

<!--en:d32644ad-->
3. **Explosão do jacobiano completo:** $256 \times 10 \times 256 \times 10 \times 4\textrm{ B} \approx 26.2\textrm{ MB}$ apenas para a pequena camada de saída. Produtos vetor–jacobiano contraem $\mathbf{H}^\top\mathbf{G}_{\mathbf{O}}$ diretamente em $256 \times 10$ ($10\textrm{ KB}$).

<!--en:d95790c1-->
::: {.slide title="Resumo: Retropropagação em Perceptrons Multicamadas"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:5df37c66-->
| Operação direta | Tensor(es) em cache | Gradiente reverso dos parâmetros | Gradiente reverso da entrada | Escala de FLOPs / memória |

<!--en:80ccfd86-->
| **Linear $\mathbf{A} = \mathbf{X}\mathbf{W}$** | $\mathbf{X} \in \mathbb{R}^{n \times d}$, $\mathbf{W} \in \mathbb{R}^{d \times h}$ | $\frac{\partial J}{\partial \mathbf{W}} = \mathbf{X}^\top\mathbf{G}$ | $\frac{\partial J}{\partial \mathbf{X}} = \mathbf{G}\mathbf{W}^\top$ | $2 \times n d h$ multiplicações-adições reversas |

<!--en:04c254f1-->
| **Viés com broadcasting $\mathbf{Z} = \mathbf{A} + \mathbf{b}$** | Nenhum | $\frac{\partial J}{\partial \mathbf{b}} = \mathbf{G}^\top\mathbf{1}_n$ (soma das linhas) | $\frac{\partial J}{\partial \mathbf{A}} = \mathbf{G}$ | Soma $O(nh)$; sem cache extra |

<!--en:6abceaea-->
| **Ativação $\mathbf{H} = \phi(\mathbf{Z})$** | $\mathbf{Z}$ (ou $\mathbf{H}$ para ReLU) | Nenhum | $\frac{\partial J}{\partial \mathbf{Z}} = \mathbf{G} \odot \phi'(\mathbf{Z})$ | $O(nh)$ elemento a elemento; morta se $\phi' = 0$ |

<!--en:05c831e6-->
| **Decaimento de pesos $s = \frac{\lambda}{2}\|\mathbf{W}\|_{\textrm{F}}^2$** | $\mathbf{W}$ | Soma $+\lambda\mathbf{W}$ a $\frac{\partial J}{\partial \mathbf{W}}$ | — | Ramificação no DAG soma gradientes recebidos |

<!--en:382af61b-->
| **Varredura completa do MLP de $K$ camadas** | $\mathbf{X}, \mathbf{H}^{(1 \dots K-1)}, \hat{\mathbf{Y}}$ | Todos os $\mathbf{W}^{(k)}, \mathbf{b}^{(k)}$ em 1 passagem reversa | Propaga $\mathbf{G}\mathbf{W}^{(k)\top} \odot \phi'$ | $\sim 2\times$ FLOPs diretos; $O(nKh)$ de RAM |
