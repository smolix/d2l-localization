<!--en:216c2dac-->
# Implementação Concisa da Regressão Linear

<!--en:3cb13709-->
Na :numref:`sec_linear_scratch`, construímos cada peça da regressão linear a partir de tensores brutos: alocação de parâmetros, passagem direta afim, perda quadrática, diferenciação em modo reverso, gerador de minilotes e passo de atualização do SGD. Na :numref:`sec_oo-design`, organizamos esses componentes em classes base reutilizáveis (`d2l.Module`, `d2l.DataModule` e `d2l.Trainer`) e verificamos que `LinearRegressionScratch`, treinada via `trainer.fit(model, data)`, reproduziu os resultados do nosso benchmark.

<!--en:491c2121-->
Escrever e testar manualmente tensores brutos de parâmetros e regras de atualização foi direto para um modelo linear de 3 parâmetros, mas arquiteturas modernas como a ResNet-50 (:numref:`sec_resnet`) ou o GPT (:numref:`sec_gpt`) gerenciam de milhões a bilhões de parâmetros ao longo de dezenas de camadas e treinam com otimizadores adaptativos com estado. Os frameworks de aprendizado profundo — PyTorch :cite:`Paszke.Gross.Massa.ea.2019`, JAX :cite:`Frostig.Johnson.Leary.2018` (com Flax e Optax), TensorFlow :cite:`Abadi.Barham.Chen.ea.2016` e MXNet :cite:`Chen.Li.Li.ea.2015` — fornecem, portanto, camadas otimizadas para hardware, primitivas de perda testadas numericamente e otimizadores padrão prontos para uso. Nesta seção, veremos com que concisão podemos expressar a regressão linear conectando esses blocos de alto nível a `d2l.Module` e `d2l.Trainer`.

<!--en:4d13c0fd-->
## A Camada Totalmente Conectada

<!--en:64f7f409-->
Em nossa implementação concisa, uma subclasse `LinearRegression(d2l.Module)` encapsula uma única camada totalmente conectada nativa com uma unidade de saída, inicializando seus pesos a partir de $\mathcal{N}(0, 0.01^2)$ e seu viés com zero.

<!--en:a8c98ebc-->
`nn.LazyLinear(1)` do PyTorch exige apenas a dimensão de saída no momento da construção e infere automaticamente o número de características de entrada $d$ na primeira passagem direta.

<!--en:e7a2cb3c-->
`nn.Dense(1)` do Gluon também infere sua dimensão de entrada sob demanda quando o primeiro minilote passa por ela.

<!--en:39b2baee-->
`layers.Dense(1)` do Keras também infere sua largura de entrada sob demanda na primeira chamada.

<!--en:510d8f4e-->
As camadas do Flax NNX alocam parâmetros imediatamente na construção, de modo que `nnx.Linear` recebe tanto a dimensão de entrada (`num_inputs`, que definimos como `2`) quanto a dimensão de saída (`1`).

<!--en:0877220c-->
Observe que `LinearRegression` nem sequer precisa definir `forward`: ela herda `Module.forward` da :numref:`sec_oo-design`, que delega diretamente a `self.net(X)`.

<!--en:6f5e4337-->
## A Função de Perda

<!--en:94bd9db2-->
Em vez de escrever $(\hat{y} - y)^2 / 2$ à mão, delegamos `loss` à primitiva nativa de erro quadrático médio do framework. O erro quadrático médio padrão omite o fator $\frac{1}{2}$ da nossa perda do zero, de modo que vale o dobro do valor obtido do zero e estabiliza em $\sigma^2 = 10^{-4}$ em vez de $\sigma^2 / 2$.

<!--en:0d66f2a1-->
`gluon.loss.L2Loss` do MXNet já inclui o fator $\frac{1}{2}$, portanto multiplicamos seu valor por $2$ para coincidir com o erro quadrático médio padrão.

<!--en:8aa0af9a-->
## O Otimizador

<!--en:73e27925-->
De modo semelhante, `configure_optimizers` retorna o otimizador SGD em minilotes nativo do framework, conectado aos parâmetros registrados do módulo e à taxa de aprendizado `self.lr`:

<!--en:ae027837-->
## Treinando com Componentes do Framework

<!--en:a5c1ad1c-->
Com `LinearRegression` definida, o treinamento resume-se a instanciar o módulo de dados, o modelo (com taxa de aprendizado $\eta = 0.015$, reduzida à metade da nossa taxa do zero $\eta = 0.03$ para compensar o gradiente dobrado do MSE) e `d2l.Trainer(max_epochs=10)`, chamando em seguida `trainer.fit(model, data)`:

<!--en:0e49b824-->
A perda final de validação fica a cerca de $3\%$ do piso teórico de ruído $\sigma^2 = 10^{-4}$, espelhando nossa implementação do zero. Adicionemos um pequeno método auxiliar `get_w_b` para extrair o tensor de pesos aprendidos e o viés da camada do framework e compará-los com $(\mathbf{w}^*, b^*)$:

<!--en:89073002-->
Mais uma vez, os erros em $\hat{\mathbf{w}}$ e $\hat{b}$ ficam na casa de um milésimo, reproduzindo nossa execução do zero porque as fontes dominantes de erro (o ruído dos rótulos em $1{,}000$ exemplos e a distância restante após $10$ épocas) são idênticas independentemente de quem escreveu a camada.

<!--en:632d52e1-->
Tudo o que verificamos nas três últimas seções apoiou-se no conhecimento dos parâmetros verdadeiros, um luxo que nunca temos em conjuntos de dados reais; na :numref:`sec_generalization_basics`, abordamos como avaliar modelos estritamente a partir de dados retidos.

<!--en:30ac03ff-->
## Resumo

<!--en:5350d0e0-->
Usando APIs de alto nível dos frameworks, a regressão linear resume-se a uma única camada densa dentro de uma subclasse de `d2l.Module` que delega `loss` ao erro quadrático médio nativo e `configure_optimizers` ao SGD nativo. Como o erro quadrático médio padrão omite o fator $\frac{1}{2}$ da nossa função objetivo do zero, tanto a perda (estabilizando em $\sigma^2 = 10^{-4}$) quanto seu gradiente dobram, de modo que reduzir a taxa de aprendizado pela metade para $\eta = 0.015$ reproduz as atualizações de parâmetros da nossa implementação do zero. Como `LinearRegression` satisfaz o contrato de `d2l.Module`, `d2l.Trainer` a ajusta sem uma única alteração no pipeline de dados ou no laço de treinamento.

<!--en:2294243a-->
## Exercícios

<!--en:762c1537-->
1. [code] **Uma camada sem viés.** Construa `LinearRegression` com uma camada sem viés (a camada densa de todo framework possui um argumento que desativa o viés) e treine-a como nesta seção.
    1. Antes de treinar, preveja o valor em que a perda de validação estabilizará, usando a fórmula do erro quadrático esperado da :numref:`sec_linear_scratch` (levando em conta o fator $2$ no erro quadrático médio). Em seguida, verifique sua previsão.
    1. Preveja para onde os pesos convergem e quão distantes terminam de $\mathbf{w}^*$. Como as características têm média zero, a ausência do viés atua sobre os pesos como um ruído nos rótulos com desvio padrão $b^* = 4.2$; ela entra tanto no erro de estimação da :numref:`subsec_synthetic-regression-data-recovery` quanto na bola de ruído do SGD em minilotes (:numref:`sec_linear_regression`). Compare sua previsão com os erros dos pesos treinados.
   :exlabel:`ex_linear-regression-concise-no-bias`

<!--en:ca87da4a-->
1. [code] **Múltiplas saídas.** Altere a largura de saída da camada em `LinearRegression` de 1 para 2. Após construir `data`, anexe a `data.y` uma segunda coluna de rótulos $y_2 = \mathbf{x}^\top \mathbf{w}_2^* + b_2^* + \epsilon_2$, calculada a partir de `data.X` com parâmetros geradores à sua escolha e ruído de mesma magnitude.
    1. Mostre que a perda quadrática somada sobre as duas saídas se divide em duas regressões lineares independentes, uma por saída. Conclua que os parâmetros aprendidos para uma saída não dependem dos rótulos da outra.
    1. As perdas dos frameworks tiram a média sobre cada elemento da matriz de erros de $|\mathcal{B}| \times 2$ de um minilote $\mathcal{B}$, e não apenas sobre seus exemplos. Indique por qual fator o gradiente dos parâmetros de cada saída encolhe em relação ao modelo de saída única, e qual taxa de aprendizado reproduz a execução de treinamento com saída única. Confirme isso treinando ambos os modelos a partir dos mesmos parâmetros iniciais nos mesmos minilotes.

<!--en:7929096a-->
1. [code] **Escala das características e tamanho de passo.** Multiplique a primeira coluna de `data.X` por 100 após construir `data`, mantendo `data.y` inalterado, de modo que o peso gerador dessa característica passe a ser $0.02$. Lembre-se do Exercício :exref:`ex_linear-regression-scratch-stability` de que a descida de gradiente diverge assim que $\eta$ excede $2/\mu_{\max}$, em que $\mu_{\max}$ é o maior autovalor da hessiana $\mathbf{H}$ da perda.
    1. Calcule $\mathbf{H}$ para `LinearRegression.loss` e estime seus autovalores antes e depois do reescalonamento.
    1. Preveja a maior taxa de aprendizado para a qual o treinamento não diverge, antes e depois do reescalonamento, e verifique ambas as previsões treinando com taxas de aprendizado próximas a esses valores.
    1. Em uma taxa de aprendizado imediatamente abaixo do novo limite, preveja de quantas atualizações o segundo peso precisa para reduzir seu erro por um fator de 100, e compare a previsão com uma medição. Em seguida, padronize a característica reescalonada como na :numref:`sec_pandas` e mostre que `lr=0.015` volta a funcionar.

<!--en:532140ec-->
1. [code] **Erro de otimização versus erro de estimação.** ● Treine `LinearRegression` com `lr=0.015` e `max_epochs=10` em `SyntheticRegressionData` definindo `num_train` como cada um dos valores $5, 50, 500, 5{,}000$ e `batch_size=min(32, num_train)`. Em cada execução, compare a distância $\|\hat{\mathbf{w}} - \mathbf{w}^*\|_2$ dos pesos treinados até os pesos geradores $\mathbf{w}^*$, armazenados em `data.w`, com a mesma distância para a solução de mínimos quadrados nos mesmos dados de treinamento, calculada como na subseção de recuperação (:numref:`subsec_synthetic-regression-data-recovery`).
    1. Conte as atualizações de parâmetros em cada execução e explique a razão entre os dois erros para cada `num_train`.
    1. Encontre o número de épocas após o qual a execução com `num_train=5` chega a um fator de dois do seu erro de mínimos quadrados.

<!--en:0b6a5df3-->
[Discussões](https://d2l.discourse.group/t/44)

<!--en:7b39ab9d-->
[Discussões](https://d2l.discourse.group/t/45)

<!--en:08464b8d-->
[Discussões](https://d2l.discourse.group/t/204)

<!--en:f95ef81b-->
[Discussões](https://d2l.discourse.group/t/17977)

<!--en:cbdf3032-->
Implementação Concisa da Regressão Linear<br>
**camadas de framework · inferência sob demanda de formas · escala da perda MSE · otimizadores nativos · reutilização de Trainer**

<!--en:94d766df-->
::: {.slide title="Por Que Passar do Código do Zero para APIs Concisas de Framework?"}

<!--en:7b7950ad-->
[Escalando para Redes Profundas]{.kicker}

<!--en:63979fb0-->
- **Camadas otimizadas para hardware:** substitua a alocação manual de `w, b` e `matmul(X, w) + b` pela única camada densa do framework.

<!--en:58ce7236-->
- **Perdas e otimizadores testados:** substitua `squared_loss` manual e laços sobre parâmetros pelo MSE nativo e por `SGD` do framework.

<!--en:ec52a503-->
- **Zero alterações em Trainer:** reutiliza exatamente os mesmos `SyntheticRegressionData` e `d2l.Trainer` da seção de programação orientada a objetos.

<!--en:e139fa15-->
::: {.slide title="Modelo Conciso: Uma Única Camada Totalmente Conectada" except="jax"}

<!--en:352e813a-->
[API de Camadas do Framework]{.kicker}

<!--en:eb94e965-->
- **`forward` herdado e inferência sob demanda de formas:** `d2l.Module.forward(X)` delega diretamente a `self.net(X)`; a camada densa do framework infere automaticamente a dimensão de entrada $d = 2$ no primeiro minilote.

<!--en:8eac08be-->
::: {.slide title="Modelo Conciso: Uma Única Camada Totalmente Conectada" only="jax"}

<!--en:352e813a-2-->
[API de Camadas do Framework]{.kicker}

<!--en:ea7a10ee-->
- **`forward` herdado e formas imediatas:** `d2l.Module.forward(X)` delega diretamente a `self.net(X)`; `nnx.Linear` aloca seus parâmetros já na construção, por isso passamos explicitamente a dimensão de entrada $d = 2$.

<!--en:1b8d75bb-->
::: {.slide title="Inicialização de Parâmetros: Pesos Gaussianos Pequenos e Viés Nulo" only="pytorch"}

<!--en:eb1bfb15-->
[Inicialização de Pesos e Viés]{.kicker}

<!--en:ba3aa3e2-->
- **Camada sob demanda (`LazyLinear`):** materialize as formas com uma chamada auxiliar `model(data.X[:1])` e então aplique `normal_(0, 0.01)` aos pesos e `zeros_` ao viés.

<!--en:e2c9a444-->
::: {.slide title="Inicialização de Parâmetros: Pesos Gaussianos Pequenos e Viés Nulo" only="tensorflow"}

<!--en:eb1bfb15-2-->
[Inicialização de Pesos e Viés]{.kicker}

<!--en:003ab0e4-->
- **Inicializador adiado (`Dense`):** anexe `RandomNormal(stddev=0.01)` na construção; os pesos são materializados no primeiro minilote e o viés começa em zero.

<!--en:3c42279e-->
::: {.slide title="Inicialização de Parâmetros: Pesos Gaussianos Pequenos e Viés Nulo" only="mxnet"}

<!--en:eb1bfb15-3-->
[Inicialização de Pesos e Viés]{.kicker}

<!--en:f11542b9-->
- **Inicializador adiado (`Dense`):** anexe `init.Normal(0.01)` na construção; os pesos são materializados no primeiro minilote e o viés começa em zero.

<!--en:58574123-->
::: {.slide title="Inicialização de Parâmetros: Pesos Gaussianos Pequenos e Viés Nulo" only="jax"}

<!--en:eb1bfb15-4-->
[Inicialização de Pesos e Viés]{.kicker}

<!--en:b35203da-->
- **Camada imediata (`nnx.Linear`):** aloca os arrays na construção usando `num_inputs=2`, `kernel_init=normal(0.01)` e `rngs`; o viés começa em zero.

<!--en:3ea06a6a-->
::: {.slide title="Perda MSE do Framework e Redução da Taxa de Aprendizado pela Metade"}

<!--en:1f879c30-->
[Escala da Perda e Acoplamento de Hiperparâmetros]{.kicker}

<!--en:131b0402-->
- **Por que reduzir $\eta$ pela metade, de $0.03$ para $0.015$:** o MSE padrão do framework omite nosso fator $\frac{1}{2}$, dobrando tanto o valor da perda (piso $\sigma^2 = 10^{-4}$) quanto seu gradiente ($2\mathbf{g}$); usar $\eta = 0.015$ faz $-\eta(2\mathbf{g}) = -0.03\mathbf{g}$ coincidir exatamente com o passo do zero.

<!--en:bae01c36-->
::: {.slide title="Configurando o Otimizador Nativo do Framework"}

<!--en:291636bc-->
[Abstração do Otimizador]{.kicker}

<!--en:02937ffb-->
- **Descoberta automática de parâmetros:** o framework coleta todo parâmetro registrado percorrendo a árvore do módulo, de modo que o otimizador não precisa de uma lista manual de tensores.

<!--en:aa09aa3b-->
::: {.slide title="Treinamento e Recuperação de Parâmetros com Componentes do Framework"}

<!--en:ad59a9d8-->
[Execução Concisa de Ponta a Ponta]{.kicker}

<!--en:1ec8b0dd-->
Ajustar `LinearRegression(lr=0.015)` com `d2l.Trainer(max_epochs=10)` reproduz exatamente a convergência de $7\times$ por época e a recuperação de parâmetros dentro de cerca de $10^{-3}$:

<!--en:32f65357-->
- **Piso em $\sigma^2 = 10^{-4}$:** como o MSE do framework omite o fator $\frac{1}{2}$, a perda estabiliza em $\sigma^2 = 10^{-4}$ (cuja raiz quadrada $\sqrt{10^{-4}} = 0.01 = \sigma$ fornece a raiz do erro quadrático médio de previsão nas unidades do rótulo).

<!--en:e16d0b29-->
::: {.slide title="Extraindo e Verificando os Parâmetros Aprendidos da Camada"}

<!--en:7d61e8cc-->
[Inspecionando os Pesos da Camada no Framework]{.kicker}

<!--en:5f696322-->
- **Concordância com o ground truth:** tanto os pesos quanto o viés coincidem com $(\mathbf{w}^*, b^*)$ dentro de poucos múltiplos de $\sigma / \sqrt{n} \approx 3 \times 10^{-4}$.

<!--en:482f8a71-->
::: {.slide title="Três Níveis de Abstração: Do Zero → OO do Zero → Conciso"}

<!--en:8ec5c9f8-->
[A Progressão Pedagógica do Capítulo]{.kicker}

<!--en:431354f0-->
- **Funções puras:** tensores brutos `w, b`, `linreg` e `squared_loss` manuais, uma passagem reversa manual e um gerador `minibatches` de uso único.

<!--en:34d4069e-->
- **OO do zero (`LinearRegressionScratch`):** encapsula tensores brutos e `SGD(lr=0.03)` personalizado dentro de `d2l.Module`, treinada via `SyntheticRegressionData` e `d2l.Trainer`.

<!--en:8e0b237b-->
- **Conciso (`LinearRegression`):** substitui pelas camadas densas do framework, MSE nativo e `SGD(lr=0.015)` nativo, reutilizando `DataModule` e `Trainer` sem alterações.

<!--en:f0188e78-->
::: {.slide title="Teste de Conceitos: Escala da Perda, Ausência de Viés e Múltiplas Saídas"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:8a6cd163-->
Teste sua compreensão das convenções de camadas e perdas dos frameworks nestas três questões:

<!--en:8873dcbc-->
1. **Por que a perda concisa estabiliza no dobro do valor:** por que nossa execução concisa estabiliza perto de $10^{-4}$ enquanto a execução do zero estabilizou perto de $5 \times 10^{-5}$ exatamente no mesmo gerador sintético?

<!--en:3086bcab-->
2. **Omitindo o viés (`bias=False`):** se você desativar o viés em `LinearRegression` no nosso conjunto de dados ($b^* = 4.2$, características de média zero $\mathbf{x} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_2)$), em que valor o MSE de validação estabiliza?

<!--en:4fd74cfa-->
3. **Escala do MSE com duas saídas:** se `LinearRegression` previr $2$ saídas em vez de $1$, o MSE do framework tira a média sobre todos os $2|\mathcal{B}|$ elementos da matriz de resíduos. Como isso afeta o gradiente de cada saída e a taxa de aprendizado equivalente?

<!--en:557b98b6-->
**Respostas:**

<!--en:468759fe-->
1. O MSE do framework calcula $\frac{1}{|\mathcal{B}|}\|\hat{\mathbf{y}} - \mathbf{y}\|_2^2$ sem nosso fator $\frac{1}{2}$; assim, nos parâmetros verdadeiros, seu valor esperado é $\mathbb{E}[\epsilon^2] = \sigma^2 = (0.01)^2 = 10^{-4}$ em vez de $\frac{1}{2}\sigma^2 = 5 \times 10^{-5}$.

<!--en:11312eaf-->
2. Como $\mathbb{E}[\mathbf{x}] = \mathbf{0}$, os pesos ainda convergem para perto de $\mathbf{w}^* = (2, -3.4)^\top$, enquanto o intercepto não modelado $b^* = 4.2$ permanece em cada resíduo, elevando o piso do MSE para $(b^*)^2 + \sigma^2 = 4.2^2 + 10^{-4} \approx 17.64$.

<!--en:83067e78-->
3. Dividir por $2|\mathcal{B}|$ em vez de $|\mathcal{B}|$ reduz à metade o gradiente em relação aos parâmetros de cada saída; portanto, dobrar a taxa de aprendizado para $\eta = 0.03$ restaura o tamanho de passo do caso com saída única.

<!--en:ba43a2dd-->
::: {.slide title="Resumo e Principais Conclusões"}

<!--en:d018528e-->
[Resumo]{.kicker}

<!--en:f6e8f2c0-->
| Componente | Do zero | Conciso com framework | Invariante / conclusão principal |

<!--en:a6b92315-->
| **Modelo e parâmetros** | `LinearRegressionScratch` (`self.w`, `self.b`) | `LinearRegression` (camada densa do framework) | Herda `Module.forward(X) -> self.net(X)` |

<!--en:ddcf88cc-->
| **Função de perda** | $\frac{1}{2|\mathcal{B}|}\|\hat{\mathbf{y}} - \mathbf{y}\|_2^2$ | MSE nativo | Omite $1/2 \implies$ perda e gradiente ficam $2\times$ maiores |

<!--en:8b6518eb-->
| **Otimizador e passo** | `SGD` personalizado em $\eta = 0.03$ | `SGD` nativo em $\eta = 0.015$ | Reduzir $\eta$ pela metade preserva a atualização exata $-\eta\nabla L$ |

<!--en:91431fa0-->
| **Piso de ruído e recuperação** | Piso $\sigma^2/2 = 5 \times 10^{-5}$ | Piso $\sigma^2 = 10^{-4}$ ($\sqrt{\text{MSE}} = \sigma = 0.01$) | Ambos recuperam $(\mathbf{w}^*, b^*)$ dentro de $\sim 3\sigma/\sqrt{n} \approx 10^{-3}$ |
