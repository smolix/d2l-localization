<!--en:321a9f76-->
# Diferenciação Automática

<!--en:c6fa9d57-->
Na :numref:`sec_calculus`, deduzir à mão o gradiente $\nabla_{\mathbf{w}} L = \mathbf{X}^\top (2\mathbf{r}) = (2, 4)$ de nosso modelo linear de dois parâmetros foi simples, ao passo que fazê-lo ao longo de dezenas de camadas e bilhões de parâmetros seria inviável. Os frameworks modernos de aprendizado profundo automatizam essa tarefa por meio da *diferenciação automática* (*autograd*): à medida que um programa avalia uma perda escalar, o framework registra as operações elementares em um *grafo computacional* e percorre esse grafo em sentido reverso (*retropropagação*) para aplicar mecanicamente a regra da cadeia. Notavelmente, quer um modelo tenha dois parâmetros ou um bilhão, uma única varredura reversa calcula o gradiente exato em relação a *todos* eles a um custo de apenas um pequeno múltiplo constante da passagem direta.

<!--en:cf8ffdd8-->
## Calculando Gradientes

<!--en:9a7f0043-->
### A Passagem Direta

<!--en:e1a73137-->
Configuramos primeiro o modelo linear $L(\mathbf{w}) = \|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ em $\mathbf{w} = (1, 0)$ da :numref:`sec_calculus` usando tensores do framework, escrevendo apenas a passagem direta:

<!--en:24a843c5-->
Como registrar operações e salvar ativações intermediárias consome memória, o framework rastreia apenas operações que dependem de parâmetros explicitamente marcados para cálculo de gradientes.

<!--en:85210098-->
Chamar `w.attach_grad()` marca `w` para rastreamento de gradiente e aloca seu buffer de gradiente `w.grad` (inicializado com zeros):

<!--en:4291d98a-->
Chamar `w.requires_grad_(True)` marca `w` localmente para que o PyTorch rastreie operações envolvendo `w` e armazene o gradiente resultante em `w.grad`:

<!--en:c7aea1f1-->
Envolver `w` em `tf.Variable` o marca como um parâmetro treinável observado automaticamente pelas fitas de gradiente:

<!--en:117f3d1f-->
Avaliamos agora `L = loss(w)` dentro de um bloco `with autograd.record():` para que o MXNet registre as operações que conectam `w` a `L`:

<!--en:5a5f91b6-->
Avaliamos agora `L = loss(w)`, e o PyTorch registra automaticamente a sequência de operações que conectam `w` a `L`:

<!--en:9c74c5e4-->
Avaliamos agora `L = loss(w)` dentro de um bloco `with tf.GradientTape() as t:` para que o TensorFlow registre na fita `t` as operações que conectam `w` a `L`:

<!--en:26ef09db-->
O JAX adota uma abordagem puramente funcional: os arrays não carregam buffers mutáveis de gradiente, de modo que avaliar `loss(w)` isoladamente executa aritmética comum de arrays e retorna `1.0`. Em vez disso, `jax.grad(loss)` rastreará `loss` quando a diferenciarmos abaixo:

<!--en:5bee0d8c-->
Observe `grad_fn=<SumBackward0>` em `L`, registrando a operação final no grafo computacional.

<!--en:1dbba45a-->
O rastro registrado forma o *grafo computacional* mostrado na :numref:`fig_autograd_graph`, decompondo a perda em quatro operações primitivas: $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w}$, $\mathbf{r} = \hat{\mathbf{y}} - \mathbf{y}$, $\mathbf{s} = \mathbf{r} \odot \mathbf{r}$ e $L = \sum_i s_i$.

<!--en:77e38cac-->
![O grafo computacional de $L = \|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ em $\mathbf{w} = (1, 0)$, com um nó para $\mathbf{w}$ e para cada valor calculado a partir dele; as constantes $\mathbf{X}$ e $\mathbf{y}$ não são desenhadas, e $\mathbf{r} \odot \mathbf{r}$ é o quadrado elemento a elemento. Cada nó mostra seu valor (preto) e o gradiente de $L$ em relação a ele (vermelho). A passagem direta (azul) percorre da esquerda para a direita; a passagem reversa (vermelho) parte de $1$ em $L$ e aplica a regra local de cada operação, da direita para a esquerda.](../img/autograd-comp-graph.svg)

<!--en:e2e02f72-->
### A Passagem Reversa

<!--en:cab06b1c-->
Acionar a passagem reversa propaga sensibilidades a partir de $\partial L/\partial L = 1$ na saída de volta até $\mathbf{w}$ por meio da regra local de derivação de cada nó,

<!--en:687852ac-->
reproduzindo $(2, 4)$:

<!--en:1da3ec35-->
`L.backward()` executa a passagem reversa e armazena o gradiente em `w.grad`.

<!--en:d81950c1-->
`t.gradient(L, w)` calcula o gradiente de `L` em relação a `w` a partir da fita `t`.

<!--en:2e8dce24-->
`jax.grad(loss)(w)` avalia a função gradiente em `w`.

<!--en:dfdf2445-->
Como as regras locais reversas exigem ativações intermediárias da passagem direta (como $\mathbf{r}$ e $\mathbf{X}$), o treinamento consome substancialmente mais memória do que a inferência (:numref:`fig_autograd_memory`).

<!--en:67689383-->
![Memória durante uma passagem direta por quatro camadas com saídas $\mathbf{h}_1, \ldots, \mathbf{h}_4$. (a) Quando os gradientes são rastreados, cada saída é mantida porque a passagem reversa (vermelho) precisará dela. (b) Quando não são, como durante a inferência, uma saída pode ser liberada assim que a camada seguinte a tiver utilizado.](../img/autograd-activation-memory.svg)

<!--en:5bafdc1d-->
### Passagens Reversas Repetidas

<!--en:2fe9e585-->
O que acontece quando avaliamos o gradiente uma segunda vez no mesmo vetor de parâmetros $\mathbf{w}$?

<!--en:3a89e956-->
Como `jax.grad(loss)(w)` é uma função pura que retorna um novo array a cada chamada e não armazena estado em `w`, chamá-la repetidamente sempre retorna `(2, 4)` sem efeitos colaterais; para acumular gradientes entre microlotes, basta somar explicitamente os arrays retornados.

<!--en:93959838-->
O MXNet sobrescreve `w.grad` a cada nova passagem reversa por padrão, retornando `(2, 4)` novamente.

<!--en:8515fec6-->
No PyTorch, `w.grad` passa a valer `(4, 8)` porque o PyTorch *soma* cada novo gradiente em `w.grad` por padrão, o que facilita somar gradientes entre microlotes ou múltiplos termos de perda. Em um laço padrão de treinamento, limpe sempre o buffer antes do próximo passo via `w.grad.zero_()`.

<!--en:1a4fd689-->
`t.gradient(L, w)` retorna um novo tensor sem armazenar estado em `w`, produzindo `(2, 4)` novamente; para acumular gradientes entre microlotes, some explicitamente os tensores retornados.

<!--en:ea810815-->
### Funções com Valores Vetoriais

<!--en:685fbefd-->
Quando uma operação produz um vetor de $m$ saídas $\mathbf{u} \in \mathbb{R}^m$ a partir de $n$ entradas $\mathbf{x} \in \mathbb{R}^n$ com jacobiana $\mathbf{J}$ de $m \times n$, uma passagem reversa inicializada com um vetor de pesos $\mathbf{v} \in \mathbb{R}^m$ calcula o *produto vetor–jacobiana* transposto $\mathbf{J}^\top \mathbf{v} = \nabla_{\mathbf{x}}(\mathbf{v}^\top \mathbf{u})$ sem materializar $\mathbf{J}$. Passar $\mathbf{v} = \mathbf{1}$ sobre os erros quadráticos por exemplo $(r_1^2, r_2^2, r_3^2)$ diferencia sua soma:

<!--en:012c6d66-->
`losses.backward(v)` aceita $\mathbf{v}$ (usando $\mathbf{1}$ por padrão se omitido).

<!--en:6202f257-->
Chamar `backward()` em um tensor não escalar exige passar $\mathbf{v}$ explicitamente via `gradient=torch.ones(3)` (equivalente a `losses.sum().backward()`).

<!--en:c8b5621d-->
`t.gradient` aceita $\mathbf{v}$ via `output_gradients` (usando $\mathbf{1}$ por padrão se omitido).

<!--en:56f63dc5-->
`jax.vjp(losses, w)` retorna o valor direto e uma função que leva $\mathbf{v}$ em $(\mathbf{J}^\top\mathbf{v},)$.

<!--en:f5d36c16-->
## Controlando o Grafo

<!--en:5054076c-->
### Desacoplando Valores

<!--en:a12480a2-->
*Desacoplar* um tensor cria uma visualização ou cópia com os mesmos valores numéricos, mas sem vínculo com seus ancestrais no grafo computacional, de modo que a retropropagação o trata como constante. Considere $u = x^2$ e $z = u x$ em $\mathbf{x} = (0, 1, 2, 3)$ (:numref:`fig_autograd_detach`): quando $u$ permanece acoplado, o gradiente flui pelos dois caminhos e fornece $\partial z/\partial x = 3x^2$; quando $u$ é desacoplado em $c$, diferenciar $z = c x$ trata $c$ como constante e fornece $\partial z/\partial x = c = x^2$ (essencial sempre que uma rede calcula seu próprio alvo de bootstrap, como no Q-learning profundo, na :numref:`sec_dqn`).

<!--en:1fe60a00-->
![O produto $z = ux$ com $u = x^2$, (a) acoplado e (b) desacoplado. As setas azuis são operações da passagem direta; as setas vermelhas mostram a passagem reversa, rotuladas com as derivadas locais pelas quais ela multiplica. Desacoplar $u$ cria uma constante $c$ com o mesmo valor e sem conexão com $x$.](../img/autograd-detach.svg)

<!--en:d370327f-->
`u.detach()` retorna um tensor que compartilha os valores de `u`, mas sem seu histórico.

<!--en:eded9e78-->
`tf.stop_gradient(u)` propaga `u` adiante enquanto bloqueia os gradientes na passagem reversa.

<!--en:6537b7d4-->
`jax.lax.stop_gradient(u)` bloqueia gradientes dentro de uma função diferenciada.

<!--en:7d9d00fd-->
Em contrapartida, se calcularmos `z = u * x` diretamente sem desacoplar `u`, a retropropagação flui por ambos os fatores de $z = x^3$ e retorna $\partial z / \partial x = 3x^2 = (0, 3, 12, 27)$:

<!--en:0b77f7b8-->
### Desativando o Rastreamento de Gradiente

<!--en:44c4d108-->
Durante a validação, a inferência ou as atualizações de parâmetros $\mathbf{w} \leftarrow \mathbf{w} - \eta \nabla L(\mathbf{w})$, desativamos o rastreamento de gradiente para que essas operações não sejam registradas no grafo da perda:

<!--en:c6ef6e53-->
Código fora de `autograd.record()` roda sem registro; `w[:] = ...` atualiza `w` localmente preservando `w.grad`.

<!--en:3e99d3fa-->
`with torch.no_grad():` desativa o rastreamento (necessário ao modificar localmente um tensor folha com `requires_grad=True`).

<!--en:8f5847ed-->
Código fora de `tf.GradientTape` roda sem registro; `w.assign_sub(...)` atualiza `w` localmente.

<!--en:fd254edc-->
Fora de `jax.grad`, a aritmética de arrays roda sem rastreamento.

<!--en:9fa8f97b-->
Assim como na :numref:`sec_calculus`, um passo com $\eta = 0.1$ move $\mathbf{w}$ de $(1, 0)$ para $(0.8, -0.4)$ e reduz a perda de $1$ para $0.4$.

<!--en:cde7bea8-->
## Diferenciando Programas

<!--en:08cc83c2-->
### Fluxo de Controle

<!--en:6a4c84b4-->
Como o autograd registra a sequência de operações elementares que *de fato foi executada* em uma dada entrada, ele diferencia diretamente funções em Python que contêm laços `while` e desvios `if`/`else` dependentes dos dados:

<!--en:874ee0de-->
Para qualquer escalar não nulo $a$ (em $a = 0$ o laço `while` jamais terminaria), `f(a)` realiza uma sequência fixa de multiplicações por $2$ (e possivelmente por $100$), de modo que `f(a) = k * a` é linear por partes com inclinação local $k = f(a)/a$ (:numref:`fig_autograd_dynamic`). Especificamente, $a = 0.3$ dobra $12$ vezes até atingir $0.3 \times 2^{12} = 1228.8 \ge 1000$ e segue pelo ramo positivo ($k = 2^{12} = 4096$), ao passo que $a = -0.75$ dobra $11$ vezes até $-1536$ e segue pelo ramo `else` ($k = 100 \times 2^{11} = 204{,}800$). O autograd recupera ambas as inclinações:

<!--en:a609f90f-->
![Os grafos registrados por `f` para duas entradas. Para $a = 0.3$, `f` dobra $a$ $12$ vezes e o primeiro ramo é executado; para $a = -0.75$, ela dobra $a$ $11$ vezes e o segundo ramo é executado. Cada grafo é linear em $a$, com sua própria inclinação.](../img/autograd-dynamic.svg)

<!--en:d983e5f5-->
Tenha em mente que o autograd diferencia o *rastro executado* em vez da função matemática abstrata: em um ponto limiar em que o número de iterações do laço salta, $f(a)$ é descontínua, mas o autograd retorna a inclinação do ramo que efetivamente rodou.

<!--en:8dcc7309-->
## Modo Direto e Modo Reverso

<!--en:ec4a3859-->
Para um mapeamento $\mathbf{f} : \mathbb{R}^n \to \mathbb{R}^m$ com jacobiana $\mathbf{J}$ de $m \times n$, a regra da cadeia pode ser percorrida em qualquer uma das duas direções (:numref:`fig_autograd_fwd_rev`; veja :citet:`Wengert.1964,Linnainmaa.1970` e a :numref:`sec_mdl-matrix-calculus-autodiff`):

<!--en:2a33f32d-->
* **Modo reverso (produto vetor–jacobiana, VJP):** uma varredura reversa inicializada com $\mathbf{v} \in \mathbb{R}^m$ nas saídas calcula $\mathbf{J}^\top \mathbf{v}$; inicializar com o vetor da base canônica $j^\textrm{th}$, $\mathbf{v} = \mathbf{e}_j$, extrai a linha $j$ de $\mathbf{J}$ ($m$ varreduras para a jacobiana completa).

<!--en:66ded8ad-->
* **Modo direto (produto jacobiana–vetor, JVP):** uma varredura direta inicializada com uma tangente $\mathbf{d} \in \mathbb{R}^n$ nas entradas propaga derivadas adiante ao lado dos valores para calcular $\mathbf{J}\mathbf{d}$; inicializar com $\mathbf{d} = \mathbf{e}_i$ extrai a coluna $i$ de $\mathbf{J}$ ($n$ varreduras para a jacobiana completa, com sobrecusto constante de $2\times$ em memória).

<!--en:ffb242db-->
![Duas formas de preencher a jacobiana $\mathbf{J}$ de $m \times n$ de uma função com $n$ entradas e $m$ saídas: (a) modo direto, $n$ varreduras ao todo; (b) modo reverso, $m$ varreduras ao todo.](../img/autograd-fwd-vs-rev.svg)

<!--en:0a96d980-->
O MXNet implementa apenas diferenciação automática em modo reverso.

<!--en:2511c0e9-->
O PyTorch fornece `torch.func.vjp`, `torch.func.jvp`, `torch.func.jacrev` e `torch.func.jacfwd`.

<!--en:34a5499e-->
O TensorFlow fornece `GradientTape.jacobian` (modo reverso) e `tf.autodiff.ForwardAccumulator` (modo direto).

<!--en:911ee726-->
O JAX fornece `jax.vjp`, `jax.jvp`, `jax.jacrev` e `jax.jacfwd`.

<!--en:1621c5cb-->
Uma função de perda escalar possui $m = 1$ saída e $n$ parâmetros, de modo que sua jacobiana é uma única linha $\nabla_{\mathbf{w}} L^\top$. O modo reverso (*retropropagação*) calcula todas as $n$ componentes do gradiente em *uma única varredura*, ao passo que o modo direto exigiria $n$ varreduras, o que explica por que o modo reverso é universal no treinamento de redes profundas.

<!--en:30ac03ff-->
## Resumo

<!--en:5af680dd-->
A diferenciação automática registra as operações elementares de uma passagem direta em um grafo computacional e aplica regras locais de derivação em sentido reverso para calcular gradientes exatos, reproduzindo $\nabla_{\mathbf{w}} L = (2, 4)$ em nosso modelo linear sem código de derivadas escrito à mão. Desacoplar um valor intermediário corta seu histórico para que a retropropagação o trate como constante, enquanto desativar o rastreamento de gradiente mantém atualizações de parâmetros e avaliações de inferência fora do grafo e evita armazenar em cache as ativações da passagem direta. Como o grafo registra as operações que de fato foram executadas em uma dada entrada, o autograd diferencia sem dificuldade laços e condicionais do Python. Por fim, uma varredura em modo direto calcula um produto jacobiana–vetor $\mathbf{J}\mathbf{d}$ (uma coluna por semente da base), ao passo que uma varredura em modo reverso calcula um produto vetor–jacobiana $\mathbf{J}^\top\mathbf{v}$ (uma linha por semente da base), de modo que, para uma perda escalar ($m = 1$), uma única varredura reversa fornece todo o gradiente de $n$ parâmetros.

<!--en:2294243a-->
## Exercícios

<!--en:46543801-->
1. [code] **Valores intermediários desacoplados.** Sejam `u = x * x` e `c = u.detach()`, e considere `z = c * c`, `z = u * c` e `z = u * u`. Para cada `z`, recalcule `u`, `c` e `z` do zero dentro de um escopo `autograd.record()` e chame `z.backward()`. Antes de executar qualquer código, preveja o resultado de cada chamada, incluindo o `x.grad` resultante. Verifique suas previsões e explique a razão entre os gradientes para `z = u * c` e `z = u * u`.

<!--en:5ee70aef-->
2. [code] **Atualizações manuais de parâmetros.** Execute o passo de gradiente desta seção como `w = w - 0.1 * w.grad` em vez de `w[:] = w - 0.1 * w.grad`, e inspecione `w.grad`. Explique o que a reatribuição fez com o buffer alocado por `attach_grad`, preveja o que uma segunda passagem direta registrada seguida de `backward` faz e verifique.

<!--en:ba97f06b-->
1. [code] **Valores intermediários desacoplados.** Sejam `u = x * x` e `c = u.detach()`, e considere `z = c * c`, `z = u * c` e `z = u * u`. Para cada `z`, recalcule `u` e `c`, zere `x.grad` e chame `backward` sobre a soma dos elementos de `z`. Antes de executar qualquer código, preveja o resultado de cada chamada, incluindo o `x.grad` resultante. Verifique suas previsões e explique a razão entre os gradientes para `z = u * c` e `z = u * u`.

<!--en:70f8818c-->
2. [code] **Atualizações manuais de parâmetros.** Execute o passo de gradiente desta seção como `w = w - 0.1 * w.grad`, fora de `torch.no_grad()`, e inspecione `w.requires_grad`, `w.grad_fn`, `w.is_leaf` e `w.grad`. Explique o que a atualização fez com o grafo, preveja o que uma segunda passagem direta e reversa deixa em `w.grad` e verifique.

<!--en:145bfcd7-->
1. [code] **Valores intermediários desacoplados.** Sejam `u = x * x` e `c = tf.stop_gradient(u)` dentro de uma fita persistente `tf.GradientTape` `t`. Antes de executar qualquer código, preveja `t.gradient(z, x)` para cada um de `z = c * c`, `z = u * c` e `z = u * u`, todos calculados dentro de `t`. Verifique suas previsões e explique a razão entre os resultados para `z = u * c` e `z = u * u`.

<!--en:93468bd7-->
2. [code] **Atualizações manuais de parâmetros.** Execute o passo de gradiente desta seção como `w = w - 0.1 * g`, em que `g` é o gradiente retornado pela fita, em vez de usar `assign_sub`, e inspecione `type(w)`. Preveja o que `gradient` retorna em uma segunda passagem direta sob uma nova fita, verifique e explique por que um laço de treinamento atualiza variáveis com `assign_sub`.

<!--en:d8691d1d-->
1. [code] **Valores intermediários desacoplados.** Escreva três funções de `x` que calculem `u = x * x` e `c = jax.lax.stop_gradient(u)` e retornem `c * c`, `u * c` e `u * u`, respectivamente. Antes de executar qualquer código, preveja o gradiente da soma dos elementos de cada resultado em relação a `x`. Verifique suas previsões com `jax.grad` e explique a razão entre os resultados para `u * c` e `u * u`.

<!--en:8f79c6d8-->
2. [code] **Atualizações manuais de parâmetros.** Sejam `w = jnp.arange(4.0)` e `g = lambda x: (w * x).sum()`, que lê `w` do escopo externo. Preveja `jax.grad(g)(x)`, verifique e indique em relação a qual array `jax.grad` diferencia. Em seguida, reescreva `g` para que `jax.grad` retorne o gradiente de `(w * x).sum()` em relação a `w`, use-o em uma atualização de `w` com taxa de aprendizado 0.1 e explique o que isso implica sobre como um laço de treinamento em JAX deve passar os parâmetros para a função de perda.

<!--en:48f06460-->
3. [code] **De entrada escalar a entrada vetorial.** Substitua a entrada escalar `a` da função `f` definida na :numref:`subsec_autograd_control_flow` por um vetor aleatório de comprimento 5, e diferencie a soma dos elementos de `fa = f(a)` em relação a `a`.
    1. Expresse `f(a)` em termos de `a`, e apresente a jacobiana de `f` em `a` e o gradiente da soma dos elementos de `fa`.
    1. Calcule esse gradiente por diferenciação automática e verifique se ele ainda é igual a `fa / a` elemento a elemento.
    1. Descreva o conjunto de entradas `a` nas quais `f` apresenta saltos. Qual parte desse conjunto não possui análogo para uma entrada escalar?

<!--en:8a45abd7-->
1. [code] **Programas versus funções.** A diferenciação automática diferencia as operações que um programa executa, e não a função matemática que o programa calcula.
    1. As funções $|x|$ e $\sqrt{x^2}$ são iguais. Calcule a derivada de cada uma em $x = 0$ por diferenciação automática, usando o valor absoluto e a raiz quadrada do framework. Explique ambos os resultados a partir das derivadas locais das operações envolvidas. Nenhuma das duas funções possui derivada em $0$; qual dos dois resultados causa mais dano no treinamento, e por quê?
    1. Escreva um programa que retorne $x^2$ para toda entrada $x$, mas cuja derivada automática em $x = 0$ seja $1$ em vez de $0$. Explique por que a diferenciação automática não consegue detectar a diferença.

<!--en:7827b2eb-->
1. **Custo das derivadas segundas.** ● O argumento de contagem na :numref:`subsec_autograd_fwd_rev` situa o custo do gradiente de uma perda escalar com $n$ parâmetros em uma varredura reversa. Use o mesmo argumento para estimar, em unidades de avaliações da função, o custo da hessiana completa (a matriz $n \times n$ de derivadas segundas) e o custo de um único produto hessiana–vetor. Explique a diferença entre os dois custos.

<!--en:a0062c88-->
[Discussões](https://d2l.discourse.group/t/34)

<!--en:c6310535-->
[Discussões](https://d2l.discourse.group/t/35)

<!--en:aace7e50-->
[Discussões](https://d2l.discourse.group/t/200)

<!--en:e6d9297e-->
[Discussões](https://d2l.discourse.group/t/17970)

<!--en:882c7fed-->
Diferenciação Automática: Grafos Computacionais, Modo Reverso e Programas Dinâmicos<br>**modo direto e reverso · grafos computacionais · VJPs · desacoplamento e controle de memória · fluxo de controle dinâmico**

<!--en:e9d67459-->
::: {.slide title="Três Formas de Diferenciar Código: Por Que o Aprendizado Profundo Precisa de Autograd"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:402fd5d8-->
- **Álgebra simbólica:** explosão exponencial de expressões; falha em laços e desvios do Python.

<!--en:33486ca2-->
- **Diferenças finitas numéricas:** custam $O(n)$ avaliações diretas ($10^9$ por passo) e perdem metade da precisão de `float32` por cancelamento subtrativo.

<!--en:4a5e8037-->
- **Autograd em modo reverso:** aplica regras locais exatas de VJP ao longo do rastro de execução para calcular $\nabla_{\mathbf{w}} L \in \mathbb{R}^n$ em **uma única varredura reversa**.

<!--en:0932e548-->
::: {.slide title="Modo Direto vs. Modo Reverso de AD: A Assimetria n ≫ m"}

<!--en:3141b480-->
[Jacobianas e Varreduras]{.kicker}

<!--en:78720556-->
Para $\mathbf{f}: \mathbb{R}^n \to \mathbb{R}^m$ com jacobiana $\mathbf{J}$ de $m \times n$ ($J_{ji} = \partial f_j / \partial x_i$):

<!--en:b0152040-->
- **Modo direto (JVP, $\mathbf{d} \mapsto \mathbf{J}\mathbf{d}$):** inicializa a tangente de entrada $\dot{\mathbf{x}} = \mathbf{e}_i$ e propaga adiante, calculando **uma coluna de $\mathbf{J}$** por varredura ($n$ varreduras).

<!--en:5769e42a-->
- **Modo reverso (VJP, $\mathbf{v} \mapsto \mathbf{J}^\top \mathbf{v}$):** inicializa o adjunto de saída $\bar{\mathbf{y}} = \mathbf{e}_j$ e propaga em sentido reverso, calculando **uma linha de $\mathbf{J}$** por varredura ($m$ varreduras).

<!--en:2d5d550d-->
- **Por que a retropropagação escala:** uma perda escalar tem $m = 1 \ll n$, logo o modo reverso calcula todas as $n$ componentes de $\nabla_{\mathbf{w}} L$ em **uma única passagem reversa**.

<!--en:99ec0250-->
::: {.slide title="Definindo a Passagem Direta: Da Perda Matemática ao Código"}

<!--en:43bf2c56-->
[Rastro Direto]{.kicker}

<!--en:f01bea4b-->
- Nos frameworks de aprendizado profundo, escrevemos **apenas a passagem direta**; nenhuma fórmula de derivada escrita à mão aparece no código do modelo.

<!--en:7363c44c-->
- **Exemplo recorrente (§{sec_calculus}):** nosso modelo linear $L(\mathbf{w}) = \|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ com matriz de projeto $\mathbf{X} \in \mathbb{R}^{3 \times 2}$ e alvos $\mathbf{y} = [1, 1, 0]^\top$, avaliado em $\mathbf{w} = [1, 0]^\top$.

<!--en:8b4f3a81-->
- Cada operador primitivo em `loss(w)` (produto matriz–vetor, subtração, quadrado elemento a elemento e soma) carrega sua própria regra local reversa de VJP.

<!--en:87558343-->
::: {.slide title="Ativando o Rastreamento de Gradiente e Registrando o Rastro Direto" except="jax"}

<!--en:f39e2496-->
[Construção do Grafo]{.kicker}

<!--en:41f766b6-->
- **Ativação explícita economiza VRAM:** os frameworks só registram nós do DAG para parâmetros explicitamente marcados para rastreamento de gradiente.

<!--en:ef715e25-->
::: {.slide title="Diferenciação Funcional com jax.grad: Funções Puras, Sem Estado Mutável" only="jax"}

<!--en:f39e2496-2-->
[Construção do Grafo]{.kicker}

<!--en:d8b1a04f-->
- **Transformação funcional pura:** arrays do JAX não carregam estado `.grad`; `jax.grad(loss)` transforma `loss(w)` em uma função pura que retorna $\nabla_{\mathbf{w}} L(\mathbf{w}) = [2, 4]^\top$.

<!--en:953fe067-->
::: {.slide title="Por Dentro do Grafo Computacional: Valores Diretos e Adjuntos Reversos"}

<!--en:71b62cf0-->
[Como Funciona a Retropropagação]{.kicker}

<!--en:905933a9-->
- **Passagem direta (azul, esquerda $\to$ direita):** avalia e armazena em cache as ativações intermediárias em $\mathbf{w} = (1, 0)$:
  - $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} = (1,1,1)$ $\to$ $\mathbf{r} = \hat{\mathbf{y}} - \mathbf{y} = (0,0,1)$
  - $\mathbf{s} = \mathbf{r}^{\odot 2} = (0,0,1)$ $\to$ $L = \sum_i s_i = 1$

<!--en:dcc5557b-->
- **Passagem reversa (vermelho, direita $\to$ esquerda):** inicializa $\bar{L} = 1$ e aplica a regra local de VJP de cada nó:
  - $\bar{L}=1$ $\to$ $\bar{\mathbf{s}}=(1,1,1)$ $\to$ $\bar{\mathbf{r}} = 2\mathbf{r} \odot \bar{\mathbf{s}} = (0,0,2)$
  - $\bar{\hat{\mathbf{y}}} = \bar{\mathbf{r}} = (0,0,2)$ $\to$ $\bar{\mathbf{w}} = \mathbf{X}^\top \bar{\hat{\mathbf{y}}} = (2,4)$

<!--en:93808dc4-->
::: {.slide title="Executando a Passagem Reversa e Verificando os Gradientes Analíticos"}

<!--en:fe05ce94-->
[Passagem Reversa]{.kicker}

<!--en:a5b82d6f-->
- Acionar a passagem reversa percorre o grafo em ordem topológica reversa e recupera o gradiente analítico exato $\nabla_{\mathbf{w}} L = \mathbf{X}^\top(2\mathbf{r}) = [2, 4]^\top$.

<!--en:e67a5f1a-->
- **Verificação manual em $\mathbf{w} = [1, 0]^\top$:**
  - **Resíduos:** $\mathbf{r} = \mathbf{X}\mathbf{w} - \mathbf{y} = [1, 1, 1]^\top - [1, 1, 0]^\top = [0, 0, 1]^\top$.
  - **VJP reverso:** $\mathbf{X}^\top(2\mathbf{r}) = \begin{bmatrix} 1 & 1 & 1 \\ 0 & 1 & 2 \end{bmatrix} \begin{bmatrix} 0 \\ 0 \\ 2 \end{bmatrix} = \begin{bmatrix} 2 \\ 4 \end{bmatrix}$.

<!--en:71a68ca1-->
::: {.slide title="Acumulação de Gradientes: Por Que o PyTorch Soma em .grad por Padrão" only="pytorch"}

<!--en:8dbd01f1-->
[Buffers com Estado]{.kicker}

<!--en:7e78258e-->
- **Acumulação por padrão (`w.grad += g`):** permite somar gradientes entre microlotes quando um lote completo excede a memória da GPU.

<!--en:c723cd28-->
- **Bug clássico:** esquecer `w.grad.zero_()` antes do próximo passo soma sobre gradientes antigos (`(2, 4) + (2, 4) = (4, 8)`).

<!--en:ecb7d932-->
::: {.slide title="Uma Segunda Passagem Reversa Retorna um Novo Gradiente" only="tensorflow,mxnet"}

<!--en:7d59fdbd-->
[Gradientes sem Estado]{.kicker}

<!--en:7d72253e-->
- **Sem acumulação por padrão:** cada passagem reversa produz apenas o gradiente da perda atual, de modo que uma segunda passagem resulta em $(2, 4)$ novamente em vez de $(4, 8)$.

<!--en:32f3c2d5-->
- **Acumular entre microlotes** portanto exige somar explicitamente os gradientes retornados.

<!--en:8431ea91-->
::: {.slide title="Acumulação de Gradientes vs. Gradientes Funcionais Puros no JAX" only="jax"}

<!--en:7d59fdbd-2-->
[Gradientes sem Estado]{.kicker}

<!--en:5375bb6c-->
- **Sem estado armazenado de gradiente:** `jax.grad(loss)(w)` retorna um novo array a cada chamada, portanto não há buffer a zerar nem gradiente antigo capaz de corromper o próximo passo.

<!--en:ea5671d2-->
::: {.slide title="Modo Reverso para Saídas Não Escalares: Produtos Vetor–Jacobiana (VJPs)"}

<!--en:a9ce307a-->
[Saídas Vetoriais]{.kicker}

<!--en:705dd6ac-->
- Diferenciar $\mathbf{u}(\mathbf{w}) \in \mathbb{R}^m$ nunca forma uma jacobiana $m \times n$; uma passagem reversa inicializada com $\mathbf{v} \in \mathbb{R}^m$ calcula $\mathbf{J}^\top \mathbf{v} = \nabla_{\mathbf{w}}(\mathbf{v}^\top \mathbf{u})$ ($\mathbf{v} = \mathbf{1}$ soma os gradientes por exemplo).

<!--en:ca293c24-->
::: {.slide title="Desacoplando Subgrafos com detach e stop_gradient"}

<!--en:a5ae4216-->
[Cirurgia de Grafo]{.kicker}

<!--en:bbceca6c-->
- Para $u = x^2$ e $z = u \cdot x = x^3$:
  - **Acoplado (a):** os gradientes fluem por ambos os caminhos $\implies \frac{\partial z}{\partial x} = 2x^2 + x^2 = 3x^2$.
  - **Desacoplado (b):** `c = u.detach()` (`stop_gradient(u)`) congela $u$ como constante $x^2 \implies \frac{\partial z}{\partial x}\big|_c = c = x^2$.

<!--en:2587f097-->
- **Casos de uso em ML:** redes-alvo em DQN, ramos professor em BYOL/SimSiam e atualizações do discriminador em GANs.

<!--en:e4577fd5-->
::: {.slide title="Desacoplando em Código: Comparando Gradientes Acoplados (3x²) vs. Desacoplados (x²)"}

<!--en:af80e978-->
[Desacoplamento na Prática]{.kicker}

<!--en:45e0b126-->
- **Com `detach()` / `stop_gradient()` (`z = c * x`):**
  Em $\mathbf{x} = [0, 1, 2, 3]^\top$, $c = \mathbf{x}^2 = [0, 1, 4, 9]^\top$ atua como constante, produzindo $\nabla_{\mathbf{x}} \sum_i z_i = \mathbf{x}^2 = [0, 1, 4, 9]^\top$:

<!--en:18959810-->
- **Sem `detach()` (`z = u * x`):**
  Ambos os caminhos de $\mathbf{x}$ até $\mathbf{z}$ transportam gradientes, produzindo a derivada cúbica completa $\nabla_{\mathbf{x}} \sum_i z_i = 3\mathbf{x}^2 = [0, 3, 12, 27]^\top$:

<!--en:ca039c3c-->
::: {.slide title="Memória de Ativações e Desativando o Rastreamento de Gradiente"}

<!--en:7d907b49-->
[Memória e Inferência]{.kicker}

<!--en:eeba108d-->
- **O treinamento armazena $O(L)$ ativações em cache:** os VJPs reversos precisam dos valores intermediários da passagem direta ($\mathbf{r}$ para $2\mathbf{r}$, $\mathbf{X}$ para $\mathbf{X}^\top$), retendo na HBM as ativações de cada camada até a passagem reversa.

<!--en:506fd4e5-->
- **Inferência com rastreamento desligado:** libera imediatamente o buffer de cada camada (memória $O(1)$ na profundidade) e mantém os passos do SGD fora da fita.

<!--en:978f2682-->
::: {.slide title="Fluxo de Controle Dinâmico: Diferenciando Laços e Desvios em Python"}

<!--en:90325ab6-->
[Programas Diferenciáveis]{.kicker}

<!--en:47ac8bfd-->
- **Rastreamento define-by-run:** cada avaliação direta registra a sequência exata de operações primitivas sobre tensores que *de fato rodou* naquela entrada concreta.

<!--en:3d6dc927-->
- Considere `f(a)`:
  1. Dobra repetidamente `b` dentro de um laço `while` dependente dos dados até $\|\mathbf{b}\|_2 \ge 1000$ ($k$ duplicações ao todo).
  2. Desvia conforme `b.sum() > 0` para retornar `b` ou `100 * b`.

<!--en:a29efbab-->
- Para qualquer entrada escalar $a \neq 0$, o rastro executado é uma cadeia de multiplicações $f(a) = m \cdot 2^k \cdot a$ com $m \in \{1, 100\}$.

<!--en:43a07bc3-->
::: {.slide title="Cada Rastro de Execução Constrói Seu Próprio Grafo e Recupera Sua Inclinação Exata"}

<!--en:5f712abd-->
[Rastro vs. Função]{.kicker}

<!--en:745298a1-->
- Como $f(a) = k \cdot a$ é linear por partes ao longo de cada caminho de execução, sua derivada coincide com a inclinação exata $k = f(a) / a$:
  - $a = 0.3 > 0$: $12$ duplicações (ramo `if`) $\implies k = 2^{12} = 4096$.
  - $a = -0.75 < 0$: $11$ duplicações (ramo `else`) $\implies k = 100 \cdot 2^{11} = 204{,}800$.

<!--en:65b26457-->
- **Ressalva:** o autograd diferencia o *rastro executado* — em limiares de salto nos quais o número de iterações muda, ele retorna a inclinação do ramo que rodou.

<!--en:a215e57b-->
::: {.slide title="Teste de Conceitos: Memória de Ativações, Detach e Bugs de Acumulação" only="pytorch"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:63b829c1-->
Preveja o comportamento e o resultado do gradiente em cada cenário:

<!--en:fc1ad2fb-->
1. **Falta de zeragem:** você avalia 3 microlotes e chama `L.backward()` em cada um sem chamar `w.grad.zero_()`. O que `w.grad` contém?

<!--en:4d0ad23c-->
2. **Ramos desacoplados:** sejam `u = x * x` e `c = u.detach()` (ou `stop_gradient(u)`). Qual é $\nabla_{\mathbf{x}} \sum_i z_i$ para (a) `z = u * u`, (b) `z = u * c` e (c) `z = c * c`?

<!--en:173df157-->
3. **Varreduras diretas vs. reversas:** um simulador físico mapeia $n = 3$ parâmetros de formato de asa em $m = 10^6$ pressões de malha. Qual modo de AD calcula mais rápido a jacobiana completa $10^6 \times 3$, e em quantas varreduras?

<!--en:557b98b6-->
**Respostas:**

<!--en:fac9efca-->
1. **A soma dos gradientes dos 3 microlotes** ($\sum_{b=1}^3 \nabla_{\mathbf{w}} L_b$). É intencional na acumulação de gradientes entre microlotes; é um bug se você já deu passos no otimizador após os microlotes 1 e 2.

<!--en:1c7a1c21-->
2. (a) `z = u * u = x^4` $\implies$ **$4\mathbf{x}^3$**; (b) `z = u * c = c * x^2` $\implies$ **$2c\mathbf{x} = 2\mathbf{x}^3$** (metade de $4\mathbf{x}^3$, pois um fator está congelado); (c) `z = c * c` não possui caminho ativo até `x` $\implies$ **$0$** (ou sem `grad_fn`).

<!--en:299ddd4c-->
3. **O modo direto (JVP)** precisa de apenas **$n = 3$ varreduras** (uma por coluna), ao passo que o modo reverso precisa de $m = 10^6$ varreduras (uma por linha).

<!--en:3f5bca23-->
::: {.slide title="Teste de Conceitos: Memória de Ativações, Detach e Bugs de Acumulação" except="pytorch"}

<!--en:929b7671-2-->
[Verifique Seu Entendimento]{.kicker}

<!--en:63b829c1-2-->
Preveja o comportamento e o resultado do gradiente em cada cenário:

<!--en:8f5912e4-->
1. **Microlotes:** você executa a passagem reversa em 3 microlotes seguidos. O que o último gradiente contém, e como acumular todos os três?

<!--en:4d0ad23c-2-->
2. **Ramos desacoplados:** sejam `u = x * x` e `c = u.detach()` (ou `stop_gradient(u)`). Qual é $\nabla_{\mathbf{x}} \sum_i z_i$ para (a) `z = u * u`, (b) `z = u * c` e (c) `z = c * c`?

<!--en:173df157-2-->
3. **Varreduras diretas vs. reversas:** um simulador físico mapeia $n = 3$ parâmetros de formato de asa em $m = 10^6$ pressões de malha. Qual modo de AD calcula mais rápido a jacobiana completa $10^6 \times 3$, e em quantas varreduras?

<!--en:557b98b6-2-->
**Respostas:**

<!--en:b0a55fb5-->
1. **Apenas o gradiente do terceiro microlote** $\nabla_{\mathbf{w}} L_3$: nada é somado aos resultados anteriores, portanto você mesmo soma os três gradientes retornados.

<!--en:1c7a1c21-2-->
2. (a) `z = u * u = x^4` $\implies$ **$4\mathbf{x}^3$**; (b) `z = u * c = c * x^2` $\implies$ **$2c\mathbf{x} = 2\mathbf{x}^3$** (metade de $4\mathbf{x}^3$, pois um fator está congelado); (c) `z = c * c` não possui caminho ativo até `x` $\implies$ **$0$** (ou sem `grad_fn`).

<!--en:299ddd4c-2-->
3. **O modo direto (JVP)** precisa de apenas **$n = 3$ varreduras** (uma por coluna), ao passo que o modo reverso precisa de $m = 10^6$ varreduras (uma por linha).

<!--en:50e899fb-->
::: {.slide title="Resumo: Primitivas do Autograd, Efeitos de Memória e Casos de Uso em ML" only="pytorch"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:1d2b114b-->
| Operação / conceito | API | Comportamento do grafo e da memória | Papel principal em aprendizado profundo |

<!--en:5116f977-->
| **Ativação / rastro** | `w.requires_grad_(True)` | Armazena ativações diretas na VRAM para os VJPs reversos | Treinamento padrão de redes neurais (varredura reversa $O(1)$) |

<!--en:10f45677-->
| **Varredura reversa (VJP)** | `L.backward()` ou `u.backward(v)` | Libera os buffers de ativação após calcular $\mathbf{J}^\top \mathbf{v}$ | Retropropagação de perda escalar ($m = 1$) ou vetor a montante $\mathbf{v}$ |

<!--en:78a1bfc1-->
| **Zerar / acumular** | `w.grad.zero_()` (soma `+=` por padrão) | Define se um novo gradiente é somado ao anterior ou o substitui | Acumulação entre microlotes vs. novo passo do otimizador |

<!--en:9e0f8049-->
| **Desacoplar subgrafo** | `u.detach()` | Visualização constante sem cópia; corta a aresta reversa | Redes-alvo em RL, ramo professor em BYOL/SimSiam, passos de GAN |

<!--en:666da2dd-->
| **Inferência / sem gradiente** | `with torch.no_grad():` | Pula construção do grafo e cache de ativações ($3\text{--}10\times$ menos VRAM) | Laços de validação, inferência em produção, atualizações de parâmetros |

<!--en:9c45af02-->
::: {.slide title="Resumo: Primitivas do Autograd, Efeitos de Memória e Casos de Uso em ML" only="tensorflow"}

<!--en:c5a222f8-2-->
[Principais Conclusões]{.kicker}

<!--en:1d2b114b-2-->
| Operação / conceito | API | Comportamento do grafo e da memória | Papel principal em aprendizado profundo |

<!--en:dd331d1c-->
| **Ativação / rastro** | `tf.Variable` + `tf.GradientTape()` | Armazena ativações diretas na VRAM para os VJPs reversos | Treinamento padrão de redes neurais (varredura reversa $O(1)$) |

<!--en:99837903-->
| **Varredura reversa (VJP)** | `t.gradient(L, w)` ou `t.gradient(u, w, output_gradients=v)` | Libera os buffers de ativação após calcular $\mathbf{J}^\top \mathbf{v}$ | Retropropagação de perda escalar ($m = 1$) ou vetor a montante $\mathbf{v}$ |

<!--en:ddaaeaf3-->
| **Zerar / acumular** | Nenhum: retorna um novo tensor por chamada | Define se um novo gradiente é somado ao anterior ou o substitui | Acumulação entre microlotes vs. novo passo do otimizador |

<!--en:e2ffcd7f-->
| **Desacoplar subgrafo** | `tf.stop_gradient(u)` | Visualização constante sem cópia; corta a aresta reversa | Redes-alvo em RL, ramo professor em BYOL/SimSiam, passos de GAN |

<!--en:523fca08-->
| **Inferência / sem gradiente** | Fora de `GradientTape` | Pula construção do grafo e cache de ativações ($3\text{--}10\times$ menos VRAM) | Laços de validação, inferência em produção, atualizações de parâmetros |

<!--en:fc0d418a-->
::: {.slide title="Resumo: Primitivas do Autograd, Efeitos de Memória e Casos de Uso em ML" only="jax"}

<!--en:c5a222f8-3-->
[Principais Conclusões]{.kicker}

<!--en:1d2b114b-3-->
| Operação / conceito | API | Comportamento do grafo e da memória | Papel principal em aprendizado profundo |

<!--en:ee184a57-->
| **Ativação / rastro** | `jax.grad(f)` | Armazena ativações diretas na VRAM para os VJPs reversos | Treinamento padrão de redes neurais (varredura reversa $O(1)$) |

<!--en:295715f7-->
| **Varredura reversa (VJP)** | `jax.grad(loss)(w)` ou `jax.vjp(f, w)` | Libera os buffers de ativação após calcular $\mathbf{J}^\top \mathbf{v}$ | Retropropagação de perda escalar ($m = 1$) ou vetor a montante $\mathbf{v}$ |

<!--en:06df609b-->
| **Zerar / acumular** | Nenhum: retorna um novo array por chamada | Define se um novo gradiente é somado ao anterior ou o substitui | Acumulação entre microlotes vs. novo passo do otimizador |

<!--en:7ae527b9-->
| **Desacoplar subgrafo** | `jax.lax.stop_gradient(u)` | Visualização constante sem cópia; corta a aresta reversa | Redes-alvo em RL, ramo professor em BYOL/SimSiam, passos de GAN |

<!--en:cfb2ff22-->
| **Inferência / sem gradiente** | Fora de `jax.grad` | Pula construção do grafo e cache de ativações ($3\text{--}10\times$ menos VRAM) | Laços de validação, inferência em produção, atualizações de parâmetros |

<!--en:0768ef12-->
::: {.slide title="Resumo: Primitivas do Autograd, Efeitos de Memória e Casos de Uso em ML" only="mxnet"}

<!--en:c5a222f8-4-->
[Principais Conclusões]{.kicker}

<!--en:1d2b114b-4-->
| Operação / conceito | API | Comportamento do grafo e da memória | Papel principal em aprendizado profundo |

<!--en:4b2fa311-->
| **Ativação / rastro** | `w.attach_grad()` + `autograd.record()` | Armazena ativações diretas na VRAM para os VJPs reversos | Treinamento padrão de redes neurais (varredura reversa $O(1)$) |

<!--en:10f45677-2-->
| **Varredura reversa (VJP)** | `L.backward()` ou `u.backward(v)` | Libera os buffers de ativação após calcular $\mathbf{J}^\top \mathbf{v}$ | Retropropagação de perda escalar ($m = 1$) ou vetor a montante $\mathbf{v}$ |

<!--en:242c8227-->
| **Zerar / acumular** | Nenhum: sobrescreve `w.grad` por padrão | Define se um novo gradiente é somado ao anterior ou o substitui | Acumulação entre microlotes vs. novo passo do otimizador |

<!--en:9e0f8049-2-->
| **Desacoplar subgrafo** | `u.detach()` | Visualização constante sem cópia; corta a aresta reversa | Redes-alvo em RL, ramo professor em BYOL/SimSiam, passos de GAN |

<!--en:0bff2f9c-->
| **Inferência / sem gradiente** | Fora de `autograd.record()` | Pula construção do grafo e cache de ativações ($3\text{--}10\times$ menos VRAM) | Laços de validação, inferência em produção, atualizações de parâmetros |
