<!--en:a44c40a3-->
# Regressão Linear

<!--en:6c9e1436-->
A *regressão* é a principal ferramenta da previsão quantitativa sempre que o alvo é um número com significado próprio em vez de uma categoria discreta: estimar o preço de venda de um imóvel a partir de sua área útil e idade, prever o tempo de internação hospitalar de um paciente a partir de sinais vitais ou projetar a demanda de energia elétrica do próximo trimestre. Ela é também um campo de provas ideal para o aprendizado profundo. Quase todos os ingredientes do treinamento de redes neurais — passagens diretas parametrizadas, funções de perda fundamentadas em máxima verossimilhança, descida de gradiente estocástica em minilotes, estruturas reutilizáveis de treinamento, diagnósticos de generalização e regularização pela norma dos pesos — já aparecem em sua forma mais simples e transparente na *regressão linear*.

<!--en:6749e303-->
Começamos na :numref:`sec_linear_regression` formulando o modelo afim e a perda de erro quadrático, resolvendo o problema tanto em forma fechada via projeção ortogonal quanto iterativamente via descida de gradiente estocástica (SGD) em minilotes, e conectando a perda quadrática à máxima verossimilhança gaussiana. Antes de lidar com dados reais, a :numref:`sec_synthetic-regression-data` constrói um benchmark sintético com parâmetros verdadeiros conhecidos $(\mathbf{w}^*, b^*)$ e nível de ruído $\sigma$, oferecendo um alvo exato contra o qual testar nosso código. As três seções seguintes constroem o pipeline de treinamento em etapas: primeiro a partir de tensores brutos e diferenciação automática (:numref:`sec_linear_scratch`), depois fatorado nas classes reutilizáveis `Module`, `DataModule` e `Trainer` que sustentam o restante do livro (:numref:`sec_oo-design`) e, por fim, expresso em poucas linhas com camadas e otimizadores de alto nível dos frameworks (:numref:`sec_linear_concise`).

<!--en:210521c9-->
Ajustar os dados de treinamento é apenas metade do problema. Usando o ajuste de curvas polinomiais, a :numref:`sec_generalization_basics` separa o erro de treinamento do erro de generalização, decompõe o erro esperado de teste em viés ao quadrado, variância e ruído, e mostra como divisões de validação e validação cruzada em $K$ partições selecionam a complexidade do modelo sem espiar os dados de teste. Por fim, a :numref:`sec_weight_decay` controla o sobreajuste em altas dimensões adicionando uma penalidade $\ell_2$ quadrática, mostrando como o decaimento de pesos encolhe seletivamente as direções mal determinadas pelas entradas de treinamento.

<!--en:19c19f7b-->
Redes Neurais Lineares para Regressão<br>
**modelos afins · perda quadrática · equações normais · SGD em minilotes · generalização · decaimento de pesos**

<!--en:a5fce629-->
::: {.slide title="A Regressão Linear É o Aprendizado Profundo em Miniatura"}

<!--en:678b9332-->
[O Campo de Provas]{.kicker}

<!--en:2a45b287-->
- **Passagem direta parametrizada e perda:** preveja via $\hat{y} = \mathbf{w}^\top \mathbf{x} + b$ e meça o desajuste via $L(\mathbf{w}, b) = \frac{1}{2n}\|\mathbf{X}\mathbf{w} + b - \mathbf{y}\|_2^2$, fundamentada na máxima verossimilhança gaussiana.

<!--en:ade204c0-->
- **Forma fechada exata vs. iteração escalável:** as equações normais $\mathbf{X}^\top\mathbf{X}\mathbf{w}^* = \mathbf{X}^\top\mathbf{y}$ projetam $\mathbf{y}$ ortogonalmente em $O(nd^2 + d^3)$, ao passo que o SGD em minilotes atualiza em $O(|\mathcal{B}|d)$ por passo.

<!--en:03fa90b0-->
- **Dois modos recorrentes de falha:** um bug silencioso de forma ($(32,) - (32, 1) \to 32 \times 32$) ainda reduz a perda, e um polinômio de grau elevado que interpola 20 pontos ruidosos falha em dados novos.

<!--en:536c67b9-->
::: {.slide title="Dos Primeiros Princípios a um Pipeline de Treinamento Reutilizável"}

<!--en:c7d201c1-->
[Roteiro Arquitetural]{.kicker}

<!--en:4004a8f2-->
- **Teoria e oráculo sintético:** formule o modelo afim, a perda quadrática, as equações normais e o SGD em minilotes, verificando-os depois contra o ground truth conhecido $(\mathbf{w}^*, b^*)$ e o piso de ruído $\sigma^2/2$.

<!--en:ecdd1c6c-->
- **Três níveis de implementação:** construa o laço de autograd com tensores do zero, desacople em `Module` / `DataModule` / `Trainer` e substitua pelas camadas densas e otimizadores do framework.

<!--en:6686eb27-->
- **Generalização e decaimento de pesos:** diagnostique subajuste vs. sobreajuste via viés–variância e validação cruzada em $K$ partições, e amorteça ruído colinear com encolhimento *ridge* $\ell_2$.

<!--en:5b6075a6-->
::: {.slide title="Benchmarks Concretos ao Longo de Todo o Capítulo"}

<!--en:418d9f93-->
[Âncoras Quantitativas]{.kicker}

<!--en:acad204f-->
- **Projeção e banco de testes sintético:** a reta em 3 pontos $(0,1),(1,1),(2,0)$ produz $\hat{\mathbf{w}} = (7/6, -1/2)^\top$ com $\mathbf{X}^\top\mathbf{r} = \mathbf{0}$; em $n = 1{,}000$ exemplos, com $\mathbf{w}^* = (2, -3.4)^\top, b^* = 4.2, \sigma = 0.01$, a perda cai de $16.6$ para $\sigma^2/2 = 5 \times 10^{-5}$.

<!--en:f8c01af4-->
- **Ajuste de curvas polinomiais ($n = 20$):** amostras ruidosas de uma cúbica ($\sigma = 0.1$): o grau $1$ sofre subajuste, o grau $3$ atinge $\sigma^2 = 0.01$, o grau $19$ explode.

<!--en:7d373300-->
- **Regressão ridge em alta dimensão ($d = 200, n = 300$):** a penalidade a priori $\lambda = \sigma^2/(n\tau^2) = 1/3$ encolhe o número efetivo de parâmetros para $\operatorname{df} \approx 127$.

<!--en:5ce72ec9-->
::: {.slide title="O Ciclo Completo do Aprendizado Supervisionado"}

<!--en:33b69155-->
[Perspectiva de Ponta a Ponta]{.kicker}

<!--en:061cdd10-->
Todo modelo no restante deste livro — de perceptrons multicamadas a transformers — reutiliza exatamente o pipeline que construímos neste capítulo:

<!--en:9797c31e-->
- **Passagem direta e perda (`Module`):** mapeie entradas do minilote $\mathbf{X} \in \mathbb{R}^{|\mathcal{B}| \times d}$ em previsões $\hat{\mathbf{y}}$ e avalie a perda empírica penalizada $L_{\mathcal{B}}(\mathbf{w}, b) + \frac{\lambda}{2}\|\mathbf{w}\|_2^2$.

<!--en:b3aa3992-->
- **Passagem reversa e atualização (`Trainer`):** diferencie $L_{\mathcal{B}}$ via autograd em modo reverso e atualize os parâmetros via $(\mathbf{w}, b) \leftarrow (\mathbf{w}, b) - \eta \nabla L_{\mathcal{B}}$.

<!--en:40a2f71b-->
- **Validação e seleção (`DataModule`):** acompanhe o risco retido após cada época para ajustar hiperparâmetros $(\eta, |\mathcal{B}|, \lambda)$ sem vazar dados de teste.

<!--en:462821b0-->
Vista como uma rede neural, a regressão linear é uma única camada totalmente conectada com $d$ entradas e $1$ neurônio linear de saída.
