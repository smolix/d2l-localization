<!--en:b65ff061-->
# Pré-Processamento de Dados

<!--en:ac629468-->
Até aqui, trabalhamos com dados sintéticos que já chegavam em tensores prontos com qualquer forma e tipo de dados que pedíssemos. Para aplicar aprendizado profundo no mundo real, porém, precisamos extrair dados desorganizados armazenados em formatos arbitrários de arquivo e pré-processá-los em tensores numéricos limpos. Transformar uma tabela bruta de registros em tensores prontos para o modelo envolve mais discernimento estatístico do que a modesta palavra *pré-processamento* sugere.

<!--en:ce41a30d-->
Considere nosso exemplo recorrente para esta seção: uma pequena tabela de dez vendas residenciais registrando o número de cômodos (`NumRooms`), o material do telhado (`RoofType`), a área construída em pés quadrados (`Area`) e o preço de venda em dólares (`Price`). Por menor que seja, essa tabela exibe os três obstáculos que impedem alimentar uma rede neural diretamente com dados tabulares brutos:

<!--en:aff6de83-->
1. **Valores ausentes:** três das dez casas não têm contagem de cômodos, e quatro não têm tipo de telhado.

<!--en:c8d5ad2d-->
2. **Campos categóricos de texto:** o tipo de telhado é registrado como uma palavra (`Slate` ou `Tile`), ao passo que redes neurais calculam exclusivamente com números.

<!--en:aee723ce-->
3. **Escalas incomensuráveis:** a área construída em pés quadrados é numericamente cerca de $500$ vezes maior do que o número de cômodos.

<!--en:466b0b25-->
Cada obstáculo exige uma decisão estatística: descartar linhas incompletas jogaria fora a maior parte da tabela, codificar tipos não ordenados de telhado como `0, 1, 2` inventaria uma ordenação falsa e deixar a área sem reescalonamento permitiria que ela dominasse distâncias e gradientes. A biblioteca [pandas](https://pandas.pydata.org/) :cite:`McKinney.2010` é a ferramenta padrão do Python para dados tabulares; a seguir percorremos o pipeline de pré-processamento na :numref:`fig_pandas_pipeline`, levando um arquivo CSV bruto até tensores `float32` de características e alvos.

<!--en:d1256220-->
![De um arquivo a tensores. `read_csv` carrega o arquivo de texto em um DataFrame com lacunas e colunas de texto; imputação, codificação e reescalonamento transformam cada elemento em número; `to_numpy` entrega o resultado ao framework na forma dos tensores `X` e `y`.](../img/pandas-pipeline.svg)

<!--en:0bec74d9-->
Começamos importando `pandas` sob seu apelido habitual `pd`, o módulo `os` do Python para manipulação de caminhos de arquivos e nosso framework de aprendizado profundo (necessário na etapa final quando convertemos a tabela limpa em tensores).

<!--en:40c8182f-->
Assim como na seção anterior, o módulo de arrays do MXNet é importado como `mnp` para que `np` continue denotando o NumPy padrão.

<!--en:6377cb64-->
## Carregando e Inspecionando

<!--en:8de79155-->
### Arquivos CSV

<!--en:85dceda1-->
Arquivos de *valores separados por vírgula* (CSV) armazenam dados tabulares em texto puro, com os cabeçalhos das colunas na primeira linha e um registro delimitado por vírgulas em cada linha subsequente. Gravamos nosso conjunto de dados de dez casas em `../data/house_tiny.csv`, no qual campos vazios entre vírgulas consecutivas (como `,Tile,2100,290000`) indicam valores não registrados:

<!--en:ac8cad5e-->
Chamar `pd.read_csv` analisa o arquivo e o carrega em um *DataFrame* do pandas, uma tabela bidimensional de colunas nomeadas e tipadas com um índice de linhas ($0$ a $9$) na margem esquerda:

<!--en:1a5030b3-->
Observe que `pandas` substituiu automaticamente cada campo vazio (bem como marcadores padrão como `NA`) por `NaN` (*not a number*), sua sentinela para um *valor ausente*.

<!--en:e795d840-->
### Tipos de Dados e Resumos

<!--en:10599656-->
Antes de modificar um conjunto de dados recém-carregado, inspecione suas contagens de linhas e colunas, elementos não ausentes e tipos inferidos com `data.info()`:

<!--en:a16d9825-->
Das $10$ linhas, `Area` e `Price` estão completas (`int64`), `NumRooms` possui $7$ elementos observados (`float64`) e `RoofType` possui $6$ (`str`, ou `object` em versões mais antigas do pandas). Observe que `NumRooms` conta cômodos inteiros, mas foi promovida a `float64`: no padrão IEEE 754, `NaN` é um padrão de bits de ponto flutuante, de modo que arrays inteiros padrão não conseguem representar elementos ausentes.

<!--en:d878a275-->
Para as colunas numéricas, `data.describe()` informa a contagem, a média, o desvio padrão amostral (`std`), o mínimo, os quartis e o máximo entre os elementos observados:

<!--en:4962ecbc-->
`NumRooms` varia de $2$ a $5$ (média $3.29$), ao passo que `Area` varia de $850$ a $2{,}600$ pés quadrados (média $1{,}654$) e `Price` varia de $\$127{,}500$ a $\$375{,}000$.

<!--en:d133bad8-->
### Separando Entradas e Alvos

<!--en:23501e3d-->
No aprendizado supervisionado, prevemos uma coluna designada como *alvo* (ou *rótulo*), aqui `Price`, a partir das demais colunas de *entrada* (*características*: `NumRooms`, `RoofType`, `Area`). Separar logo no início as características do alvo impede que transformações subsequentes sobre as características toquem ou vazem o alvo. Usando fatiamento posicional baseado em $0$ via `.iloc`, `data.iloc[:, :3]` seleciona as três primeiras colunas e `data.iloc[:, 3]` seleciona a quarta:

<!--en:f2898d23-->
O fatiamento posicional é compacto, mas em pipelines de produção uma coluna inserida ou reordenada no CSV faria `data.iloc[:, 3]` capturar silenciosamente o alvo errado; selecionar pelo nome (`targets = data['Price']` e `inputs = data.drop(columns='Price')`) evita esse risco (Exercício 1).

<!--en:6f99219b-->
## Limpando e Codificando

<!--en:5e41f017-->
### Valores Ausentes

<!--en:bfbfb570-->
Valores ausentes surgem rotineiramente quando sensores falham, respondentes pulam perguntas em pesquisas ou registros históricos deixam de ser anotados. Encadear `.isna()` com `.sum()` conta os elementos ausentes em cada coluna (`True` conta como $1$):

<!--en:46ff9ca1-->
Três estratégias são padrão, cada uma com uma contrapartida estatística distinta (:numref:`fig_pandas_missing`):

<!--en:1512aa37-->
* **Remoção** descarta toda linha (ou coluna) que contenha um valor ausente. É imediata de implementar, mas sacrifica dados e enviesa a amostra sobrevivente sempre que os valores não estão ausentes completamente ao acaso (por exemplo, se apartamentos do tipo estúdio omitirem desproporcionalmente a contagem de cômodos).

<!--en:b41df4a5-->
* **Imputação** substitui cada `NaN` por uma estimativa como a média ou a mediana da coluna, preservando todas as linhas ao custo de introduzir aproximações que reduzem a dispersão aparente da coluna.

<!--en:34d313dd-->
* **Indicadores de ausência** combinam a imputação com uma coluna binária extra ($0/1$) que registra *se* cada elemento estava originalmente ausente, permitindo ao modelo explorar ausências informativas (por exemplo, quando contagens não informadas de cômodos ocorrem sobretudo em mansões de luxo) ao custo de uma característica adicional por coluna imputada.

<!--en:31a6c28a-->
![Três tratamentos para uma contagem ausente de cômodos nas quatro primeiras linhas de `NumRooms`. A remoção descarta a linha. A imputação preenche com a média das sete contagens observadas, $23/7 \approx 3.29$. Um indicador de ausência preenche com a mesma média e adiciona uma coluna registrando onde estava a lacuna.](../img/pandas-missing.svg)

<!--en:39da6f9d-->
Em nossa tabela de dez casas, a remoção de linhas (`inputs.dropna()`) deixa pouquíssimos dados:

<!--en:da798ae3-->
Descartar linhas incompletas elimina $6$ de nossas $10$ casas ($60\%$ do conjunto de dados), portanto optamos pela imputação. Chamar `inputs.fillna(inputs.mean(numeric_only=True))` substitui cada `NaN` numérico pela média dos elementos observados daquela coluna (a mediana é preferível quando valores discrepantes distorcem a média), deixando a coluna textual `RoofType` para a etapa categórica a seguir:

<!--en:70c74629-->
As linhas $1$, $4$ e $8$ contêm agora $23/7 \approx 3.285714$, a média das sete contagens observadas de cômodos. Nenhuma casa física tem $3.29$ cômodos; a média imputada funciona como um marcador estatístico neutro.

<!--en:787d4116-->
### Características Categóricas

<!--en:8bb77bde-->
Incluindo elementos ausentes como um estado distinto, `RoofType` divide-se em três categorias não ordenadas: `Slate`, `Tile` ou `NaN`. Atribuir códigos inteiros isolados como $\textrm{Slate} = 0$, $\textrm{Tile} = 1$ e $\textrm{missing} = 2$ forçaria qualquer combinação linear de características a tratar `Tile` como ponto intermediário entre `Slate` e um telhado não registrado, impondo uma métrica e uma ordenação artificiais.

<!--en:8b5673cf-->
A *codificação one-hot* (*codificação por variáveis indicadoras*) evita essa armadilha substituindo uma coluna de $k$ categorias por $k$ colunas indicadoras binárias ($0/1$), definindo o elemento da categoria ativa como $1.0$ e os outros $k - 1$ elementos como $0.0$. No `pandas`, `pd.get_dummies` codifica todas as colunas de strings/categóricas mantendo intactas as colunas numéricas; `dummy_na=True` adiciona um indicador explícito de ausência `RoofType_nan`, e `dtype=float` armazena números de ponto flutuante $0.0/1.0$ em vez de booleanos:

<!--en:cc29cb56-->
Em todas as linhas, `RoofType_Slate`, `RoofType_Tile` e `RoofType_nan` somam $1.0$ (tornando uma coluna redundante na presença de um termo de viés; analogamente, uma coluna de dois estados sem valores ausentes precisa de apenas um indicador $0/1$). A codificação one-hot é adequada para quantidades modestas de categorias, ao passo que colunas com dezenas de milhares de categorias (como códigos postais, identificadores de usuários ou palavras de um vocabulário) são mapeadas em *embeddings* compactos treináveis (:numref:`sec_rnn`).

<!--en:17fe6280-->
## Escalonando e Convertendo

<!--en:06d1b556-->
### Padronização

<!--en:93ec79f7-->
Embora todas as colunas em `inputs` sejam agora numéricas, `NumRooms` e `Area` vivem em escalas de medida incompatíveis: nas unidades brutas, uma diferença de $2$ cômodos é numericamente menor do que $3$ pés quadrados. Sem escalonamento, a área em pés quadrados dominaria distâncias euclidianas e penalidades sobre pesos e, como veremos na :numref:`sec_linear_scratch` e no :numref:`chap_optimization`, diferenças de escala de várias ordens de grandeza esticam a superfície de perda em vales estreitos que desaceleram a descida de gradiente.

<!--en:bae88d00-->
A *padronização* (*normalização por escore-z*) coloca características contínuas em uma escala comum mapeando cada elemento $x$ em

<!--en:91bd0bce-->
em que $\mu$ é a média amostral da coluna e $\sigma = \sqrt{\frac{1}{n-1}\sum_{i=1}^n (x_i - \mu)^2}$ é seu desvio padrão amostral (o denominador $n - 1$ de Bessel é deduzido na :numref:`sec_prob`). Toda coluna padronizada passa a ter média $0$ e desvio padrão $1$, medindo as observações em desvios padrão adimensionais independentemente de a área ter sido registrada em pés quadrados ou em metros quadrados. Como nossos indicadores one-hot já estão em $\{0, 1\}$, padronizamos apenas `['NumRooms', 'Area']`:

<!--en:6aa7ee4b-->
A linha $6$ ($5$ cômodos, $2{,}600$ pés quadrados) vale agora $(1.89, 1.70)$, cerca de $1.7$ a $1.9$ desvios padrão acima da média em ambas as dimensões, enquanto as três contagens de cômodos imputadas pela média nas linhas $1$, $4$ e $8$ ficam em $0.0$. Observe o efeito colateral mostrado na :numref:`fig_pandas_imputation_spread`: posicionar três linhas imputadas em $\mu$ acrescenta zero ao numerador de $\sigma$ enquanto eleva $n$ de $7$ para $10$, encolhendo o desvio padrão da contagem de cômodos de $1.11$ para $0.91$ e inflando os escores-$z$ observados (de $1.54$ para $1.89$ na linha $6$).

<!--en:4b779329-->
![As contagens de cômodos antes e depois da imputação pela média. As três contagens imputadas (laranja) caem todas sobre a média $\mu$ das sete observadas, de modo que a coluna fica menos dispersa do que os dados de origem: seu desvio padrão cai de $1.11$ para $0.91$.](../img/pandas-imputation-spread.svg)

<!--en:d1b9fb70-->
Uma regra metodológica é primordial sempre que um conjunto de dados é dividido em *conjunto de treinamento* e *conjunto de teste*: **todas as estatísticas de pré-processamento, incluindo médias ou medianas de imputação, vocabulários de categorias e $(\mu, \sigma)$ da padronização, devem ser ajustadas exclusivamente no conjunto de treinamento** e aplicadas sem alteração ao conjunto de teste (:numref:`fig_pandas_leakage`). Ajustar estatísticas sobre o conjunto combinado vaza informação da partição de teste retida para o treinamento (*vazamento de dados*) e infla as pontuações de teste; aplicamos rigorosamente essa regra em um benchmark imobiliário completo na :numref:`sec_kaggle_house` (veja também o Exercício 4).

<!--en:ade36895-->
![A ordem entre ajustar e dividir. (a) Estatísticas ajustadas em todas as linhas já viram o conjunto de teste, de modo que a pontuação de teste sai otimista demais. (b) Estatísticas ajustadas apenas na partição de treinamento são aplicadas sem alteração a ambas as partições, mantendo o conjunto de teste inédito.](../img/pandas-leakage-split.svg)

<!--en:086d9872-->
### Conversão para Tensores

<!--en:8ece07d9-->
Por fim, `.to_numpy(dtype='float32')` extrai as colunas limpas como arrays contíguos do NumPy em ponto flutuante de 32 bits (reduzindo a precisão a partir do padrão `float64` do pandas), prontos para o construtor de tensores de nosso framework (:numref:`sec_ndarray`):

<!--en:d59833f0-->
A matriz de características `X` tem forma `(10, 5)` ($10$ casas por $2$ características numéricas padronizadas mais $3$ indicadores de tipo de telhado) e o vetor-alvo `y` tem forma `(10,)`, ambos em `float32`. Pipelines de produção frequentemente cruzam múltiplas tabelas relacionais e filtram registros corrompidos ou códigos sentinela (como `-9999` para uma coordenada desconhecida) antes de chegar a este estágio; uma vez reunidos em uma matriz de projeto $\mathbf{X}$, os dados seguem para as operações de álgebra linear da próxima seção.

<!--en:30ac03ff-->
## Resumo

<!--en:ce69806d-->
Conjuntos reais de dados tabulares quase sempre chegam com valores ausentes, campos categóricos de texto e colunas numéricas medidas em escalas radicalmente distintas, ao passo que redes neurais exigem tensores `float32` limpos. Usando `pandas`, carregamos arquivos CSV em um DataFrame com `read_csv`, inspecionamos tipos de coluna, contagens de valores ausentes e distribuições com `info()` e `describe()` e separamos logo no início a coluna-alvo das características de entrada. Valores ausentes podem ser tratados por remoção, imputação (como preencher lacunas numéricas com a média ou a mediana do conjunto de treinamento) ou colunas indicadoras de ausência. Colunas categóricas não ordenadas são convertidas em colunas indicadoras binárias ($0/1$) via codificação one-hot (`get_dummies`) para evitar fabricar uma ordem numérica, e colunas numéricas contínuas são padronizadas para média zero e variância unitária ($x \mapsto (x - \mu)/\sigma$) usando estatísticas calculadas exclusivamente na partição de treinamento. Por fim, `.to_numpy(dtype='float32')` conecta diretamente o DataFrame limpo aos tensores do framework de aprendizado profundo.

<!--en:2294243a-->
## Exercícios

<!--en:9dff5489-->
1. [code] **Selecionando colunas pelo nome versus pela posição.** Nesta seção, dividimos `data` em características e alvos pela posição inteira usando `data.iloc[:, :3]` e `data.iloc[:, 3]`. Suponha que uma versão atualizada de `house_tiny.csv` insira uma nova coluna `YearBuilt` entre `Area` e `Price`.
    1. O que a divisão posicional `data.iloc[:, :3]` e `data.iloc[:, 3]` colocará em `inputs` e `targets` no arquivo atualizado? Alguma linha subsequente de código nesta seção levantará uma exceção, ou o pipeline treinará silenciosamente um modelo para prever o alvo errado?
    1. Reescreva a divisão entre características e alvo usando os nomes das colunas (por exemplo, via `data['Price']` e `data.drop(...)`) para que `targets` sempre extraia `Price` e `inputs` preserve todas as demais colunas, independentemente da ordem das colunas ou de novas características adicionadas. Consulte o guia do usuário do pandas sobre [indexing and selecting data](https://pandas.pydata.org/docs/user_guide/indexing.html) para mais detalhes.

<!--en:cf8fb6ba-->
1. [code] **Comparando estratégias de imputação.** Impute os elementos ausentes em `NumRooms` sob três esquemas distintos: (i) imputação pela média, (ii) imputação pela mediana e (iii) imputação pela média acrescida de uma coluna indicadora binária `NumRooms_isna`.
    1. Tanto para a imputação pela média quanto para a imputação pela mediana, calcule a média amostral e o desvio padrão amostral da coluna `NumRooms` preenchida, compare-os com a média e o desvio padrão dos $7$ valores originalmente observados e explique por que o desvio padrão muda na direção observada.
    1. Suponha que, em um conjunto maior de dados imobiliários, `NumRooms` deixe de ser informado principalmente em mansões de luxo. Que contagem de cômodos um modelo enxerga para essas mansões sob a imputação simples pela média? Explique como um modelo linear (que prevê o preço como uma soma ponderada das colunas de entrada mais um viés) pode usar a coluna indicadora extra `NumRooms_isna` para compensar essa subestimação sistemática.
    1. Enuncie claramente que hipótese estatística cada um dos três tratamentos (remoção, imputação simples pela média e imputação com indicador) faz sobre o mecanismo que leva os valores a ficarem ausentes.

    *Adaptado de Kaggle Learn, [Intermediate Machine Learning](https://www.kaggle.com/learn/intermediate-machine-learning), Exercício 2.*

<!--en:ff4bddec-->
1. **Características categóricas de alta cardinalidade.** A codificação one-hot expande uma coluna categórica com $k$ categorias distintas em $k$ colunas binárias (ou $k + 1$ com `dummy_na=True`).
    1. Suponha que uma tabela de $n = 10^6$ imóveis contenha uma coluna `ZipCode` com $k = 10^4$ códigos postais distintos e nenhum valor ausente. Calcule quantos gigabytes a matriz resultante codificada em one-hot ocupa se armazenada de forma densa em ponto flutuante de 64 bits (`float64`), e indique qual fração de seus elementos é não nula.
    1. Suponha que a tabela também inclua uma coluna `ListingID` contendo uma string identificadora única para cada linha. Compare três formas possíveis de lidar com `ListingID`: (i) codificação one-hot, (ii) mapeamento de cada ID para um vetor de embedding treinável e (iii) remoção completa da coluna. Sob cada tratamento, o que um modelo pode aprender a partir de `ListingID` que generalize para um imóvel recém-anunciado cujo `ListingID` nunca apareceu no conjunto de treinamento? Qual tratamento você deve escolher?

    *Adaptado de Kaggle Learn, [Intermediate Machine Learning](https://www.kaggle.com/learn/intermediate-machine-learning), Exercício 3.*

<!--en:25e0610d-->
1. [code] **Quantificando o vazamento de dados.** No texto principal, imputamos os elementos ausentes de `NumRooms` e padronizamos `NumRooms` e `Area` usando a média amostral e o desvio padrão calculados sobre todas as $10$ linhas. Particione agora `data` em um conjunto de treinamento formado pelas primeiras $8$ linhas (`data.iloc[:8]`) e um conjunto de teste formado pelas $2$ linhas finais (`data.iloc[8:]`).
    1. Execute novamente o pipeline de pré-processamento de modo que a média de imputação e os parâmetros de padronização ($\mu$ e $\sigma$) sejam calculados *exclusivamente nas $8$ linhas de treinamento*, e em seguida aplique sem alteração esses parâmetros de treinamento para imputar e padronizar tanto a partição de treinamento quanto a partição de teste. Compare as linhas de teste padronizadas resultantes com os valores obtidos quando $\mu$ e $\sigma$ foram calculados sobre todas as $10$ linhas.
    1. Explique com precisão que informação sobre os imóveis retidos de teste vazou para as características de treinamento na receita sobre a tabela inteira.
    1. Suponha que uma característica categórica ou numérica assuma por acaso um valor constante em todas as linhas de treinamento (de modo que seu desvio padrão no treinamento seja $\sigma = 0$), mas varie nas linhas de teste. O que a fórmula de padronização ajustada apenas no treinamento $(x - \mu)/\sigma$ produz nas partições de treinamento e de teste, e como um pipeline robusto de pré-processamento deve tratar características de variância nula?

<!--en:c257ee4f-->
[Discussões](https://d2l.discourse.group/t/28)

<!--en:57ef34d9-->
[Discussões](https://d2l.discourse.group/t/29)

<!--en:0803c89b-->
[Discussões](https://d2l.discourse.group/t/195)

<!--en:f86cdb85-->
[Discussões](https://d2l.discourse.group/t/17967)

<!--en:c5c7fd28-->
De Dados Tabulares Brutos a Tensores Limpos<br>**inspeção de esquema · mecanismos de dados ausentes · codificação one-hot · padronização por escore-z · vazamento de dados**

<!--en:23c7040f-->
::: {.slide title="Por Que Dados Tabulares Brutos Não Podem Ir Direto para uma Rede Neural"}

<!--en:28312297-->
[O Pipeline de Pré-Processamento]{.kicker}

<!--en:50bae54b-->
- **Tipos heterogêneos e lacunas:** registros CSV reais misturam colunas numéricas (`int64`, `float64`), strings categóricas em texto livre (`"Slate"`, `"Tile"`) e elementos `NaN` não registrados — ao passo que kernels de tensores exigem buffers densos e homogêneos em ponto flutuante.

<!--en:c02a3a12-->
- **Escalas incomensuráveis:** em nosso conjunto de dados de preços de imóveis, `Area` ($\sim 10^3\text{ sq ft}$) é cerca de $500\times$ maior que `NumRooms` ($\sim 10^0$), distorcendo distâncias e gradientes se deixada sem escala.

<!--en:914ad08b-->
- **Julgamento estatístico, não burocracia:** cada escolha de pré-processamento (descartar vs. imputar `NaN`s, codificação inteira vs. one-hot, escalonamento na tabela inteira vs. apenas na partição de treinamento) impõe uma hipótese estatística explícita sobre o que o modelo subsequente pode aprender.

<!--en:154cefe4-->
::: {.slide title="Ingerindo Registros CSV Brutos em um DataFrame" layout="tall-output"}

<!--en:3f392d64-->
[Carregando Dados Tabulares]{.kicker}

<!--en:943e21a3-->
- **Armazenamento tabular em texto puro:** arquivos de valores separados por vírgula (CSV) guardam um registro por linha com campos delimitados por vírgulas; campos vazios entre vírgulas consecutivas (por exemplo, `,Tile,2100,290000`) indicam medições não registradas.

<!--en:324be320-->
- **Leitura automática de sentinelas:** `pd.read_csv` converte o arquivo de texto em um `DataFrame` 2D com colunas nomeadas e tipadas e substitui campos em branco por `NaN` (*Not a Number*).

<!--en:c90e1699-->
- **Conjunto de dados recorrente (`house_tiny.csv`):** 10 vendas residenciais registrando `NumRooms`, `RoofType`, área construída `Area` (pés quadrados) e preço de venda `Price` ($).

<!--en:e8ae1235-->
::: {.slide title="Auditando Tipos do Esquema e Estatísticas Descritivas"}

<!--en:7722b2cd-->
[Inspeção Exploratória]{.kicker}

<!--en:862ac963-->
- **`data.info()` revela um efeito do IEEE 754:** embora contagens de cômodos sejam números inteiros, `NumRooms` é promovida a `float64` porque arrays inteiros padrão não conseguem representar o padrão de bits `NaN` de ponto flutuante.

<!--en:7125bf5b-->
| Coluna | Não nulos | Dtype | Papel no pré-processamento |

<!--en:39fc4178-->
| `NumRooms` | 7 / 10 | `float64` | Característica contínua (3 `NaN`s) |

<!--en:07564b2a-->
| `RoofType` | 6 / 10 | `str` | Característica categórica (4 `NaN`s) |

<!--en:a7c3cb0d-->
| `Area` | 10 / 10 | `int64` | Característica contínua (completa) |

<!--en:ec418802-->
| `Price` | 10 / 10 | `int64` | Rótulo-alvo supervisionado $y$ |

<!--en:a9351fa4-->
- **`data.describe()` expõe disparidades de escala** entre os elementos observados ($\bar{x}_{\text{Area}} = 1{,}654\text{ sq ft}$ vs. $\bar{x}_{\text{Rooms}} = 3.29$):

<!--en:f2899e05-->
::: {.slide title="Separando Primeiro as Características de Entrada (X) dos Rótulos-Alvo (y)"}

<!--en:16837912-->
[Higiene de Pipeline]{.kicker}

<!--en:1be0cf1d-->
- **Isole $y$ antes de transformar $X$:** separe as características do alvo `Price` *antes* da imputação ou do escalonamento para que estatísticas do alvo jamais vazem para $\mathbf{X}$.

<!--en:1f4bdf0a-->
- **Selecione pelo nome da coluna, não pela posição:** `data.drop(columns='Price')` resiste a mudanças de esquema a montante que quebrariam `.iloc[:, :3]`.

<!--en:f6a66b75-->
::: {.slide title="Diagnosticando Valores Ausentes: Por Que Remover Linhas É Perigoso"}

<!--en:029aa6b8-->
[Dados Ausentes]{.kicker}

<!--en:42124db4-->
- **Contando lacunas (`isna().sum()`):** soma a máscara booleana de ausência por coluna (`NumRooms`: 3 ausentes, `RoofType`: 4 ausentes).

<!--en:97a15f12-->
- **Por que `dropna()` falha na prática:**
  1. **Destruição da amostra:** descartar linhas incompletas (`inputs.dropna()`) mantém apenas **4 de 10 casas**, jogando fora $60\%$ de nosso conjunto de dados.
  2. **Viés de seleção:** sempre que os valores *não* estão ausentes completamente ao acaso (por exemplo, estúdios ou mansões de luxo omitindo desproporcionalmente a contagem de cômodos), remover linhas enviesa a amostra sobrevivente.

<!--en:1897840c-->
::: {.slide title="Imputação Numérica e Características Indicadoras de Ausência" layout="tall-output"}

<!--en:4346bc26-->
[Estratégias de Imputação]{.kicker}

<!--en:6c7ea474-->
- **Imputação pela média / mediana:** preenche `NaN`s numéricos com $\mu_{\text{Rooms}} \approx 3.29$, mas concentrar linhas imputadas em $\mu$ encolhe a dispersão amostral $\sigma$ ($1.11 \to 0.91$).

<!--en:c4fe4c52-->
- **Indicador de ausência (`is_na`):** adicionar um marcador binário $0/1$ permite que pesos lineares desloquem as previsões quando valores não registrados carregam sinal (por exemplo, mansões de luxo).

<!--en:cb211df0-->
::: {.slide title="Codificando Características Categóricas como Vetores One-Hot Ortogonais"}

<!--en:5d81bef2-->
[Representação Categórica]{.kicker}

<!--en:66855c8b-->
- **Por que IDs inteiros falham em categorias não ordenadas:** atribuir $\textrm{Slate}=0, \textrm{Tile}=1, \textrm{missing}=2$ força qualquer camada linear $\mathbf{x}^\top \mathbf{w}$ a tratar `Tile` como ponto médio entre `Slate` e um telhado não registrado, inventando uma ordenação e uma distância métrica falsas.

<!--en:09097672-->
- **Vetores one-hot da base em $\mathbb{R}^K$:** `pd.get_dummies(..., dummy_na=True, dtype=float)` expande $K$ categorias em $K$ colunas ortogonais $0/1$ (incluindo `RoofType_nan` como canal dedicado de ausência), posicionando todas as categorias à mesma distância euclidiana $\sqrt{2}$.

<!--en:82d11788-->
::: {.slide title="A Tabela One-Hot Expandida e os Limites de Alta Cardinalidade"}

<!--en:5d81bef2-2-->
[Representação Categórica]{.kicker}

<!--en:bbab1b72-->
- **Invariante da soma por linha:** em cada linha, `Slate + Tile + nan = 1.0`, posicionando as categorias em vértices ortogonais de $\mathbb{R}^K$.

<!--en:26c8db4b-->
- **Limite de alta cardinalidade:** para $K = 50{,}000$ códigos postais ou tokens, vetores one-hot têm $99.99\%$ de zeros; use **embeddings** aprendidos $\mathbf{E} \in \mathbb{R}^{K \times d}$ ($d \ll K$).

<!--en:50b159e5-->
::: {.slide title="A Tabela One-Hot Expandida (cont.)"}

<!--en:78544ca5-->
[Codificação One-Hot em Código]{.kicker}

<!--en:812643a6-->
`pd.get_dummies` com `dummy_na=True` atribui a cada categoria de `RoofType`, inclusive `NaN`, sua própria coluna $0/1$:

<!--en:eedb1bec-->
::: {.slide title="Escalonamento de Características: Por Que Unidades sem Escala Distorcem a Otimização"}

<!--en:0cbb6873-->
[Padronização]{.kicker}

<!--en:d80d0a60-->
- **Incompatibilidade de unidades:** nas unidades brutas, $\Delta\text{Area} = 3\text{ sq ft}$ supera numericamente $\Delta\text{NumRooms} = 2\text{ rooms}$, distorcendo distâncias euclidianas, decaimento de pesos $L_2$ e gradientes.

<!--en:416262fe-->
- **Vales mal condicionados:** uma diferença de escala de $500\times$ alonga a hessiana da perda $\nabla^2 \mathcal{L}$, forçando a descida de gradiente a fazer zigue-zague com uma taxa de aprendizado minúscula.

<!--en:8bdbd096-->
- **Padronização por escore-z** centraliza cada coluna contínua para **média $0$** e **variância unitária ($1$)**:
  $$z_i = \frac{x_i - \mu}{\sigma}, \qquad \sigma = \sqrt{\frac{1}{n-1}\sum_{i=1}^n (x_i - \mu)^2}$$

<!--en:15459e60-->
::: {.slide title="Padronizando Características Contínuas Enquanto Preservamos Indicadores Binários"}

<!--en:bb0c84a3-->
[Padronização em Código]{.kicker}

<!--en:fdf2f195-->
- **Reescale apenas características contínuas:** padronizamos `['NumRooms', 'Area']` deixando intocadas em $\{0.0, 1.0\}$ as colunas one-hot `RoofType_*`, preservando assim a semântica binária de presença/ausência.

<!--en:51435f5d-->
- **Interpretando escores-$z$:** a linha 6 (5 cômodos, $2{,}600\text{ sq ft}$) é mapeada em $(+1.89, +1.70)$, mostrando que o imóvel está $\approx 1.7\text{--}1.9\sigma$ acima da média em ambas as dimensões.

<!--en:c9a33a59-->
- **Elementos imputados são mapeados em $0$:** as linhas 1, 4 e 8 foram preenchidas com $\mu_{\text{Rooms}}$, de modo que sua contagem padronizada de cômodos vale identicamente $0.0$.

<!--en:2fbd5b98-->
::: {.slide title="Padronizando Características Contínuas (cont.)"}

<!--en:e7dff884-->
[A Tabela Padronizada]{.kicker}

<!--en:e427e2e3-->
`NumRooms` e `Area` contêm agora escores-$z$; os indicadores `RoofType_*` mantêm seus valores $0/1$:

<!--en:74bfef84-->
::: {.slide title="A Regra de Ouro do Pré-Processamento: Ajuste no Treinamento, Aplique no Teste"}

<!--en:f4309661-->
[Invariante Metodológico]{.kicker}

<!--en:f153de7e-->
- **Como ocorre o vazamento:** calcular médias de imputação, esquemas de categorias ou $(\mu, \sigma)$ sobre a tabela inteira antes da divisão vaza estatísticas da distribuição de teste para as características de treinamento.

<!--en:b2a0f2ac-->
- **Ajuste apenas em $\mathcal{D}_{\text{train}}$:** congele $(\mu_{\text{train}}, \sigma_{\text{train}})$ e aplique sem alteração a $\mathcal{D}_{\text{val}}$ e $\mathcal{D}_{\text{test}}$.

<!--en:e553fc66-->
- **Proteção contra variância nula:** se $\sigma_{\text{train}} = 0$, limite inferiormente $\sigma \leftarrow \max(\sigma, \epsilon)$ para evitar divisão por zero.

<!--en:8c492ec8-->
::: {.slide title="Teste de Conceitos: Identificando Vazamento de Dados e Bugs de Codificação"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:ff3db804-->
Identifique o bug estatístico ou de sistemas em cada trecho de pré-processamento:

<!--en:8ae1abc8-->
1. **Trecho A:** padronizar o DataFrame completo `df[num] = (df[num] - df[num].mean()) / df[num].std()` e depois dividir `train, test = df.iloc[:800], df.iloc[800:]`.

<!--en:f41ce3e3-->
2. **Trecho B:** codificar `Neighborhood` (`"Downtown"`, `"Suburb"`, `"Rural"`) como os inteiros `0, 1, 2` antes de alimentar um modelo de regressão linear $\hat{y} = \mathbf{x}^\top \mathbf{w} + b$.

<!--en:ab960894-->
3. **Trecho C:** chamar `pd.get_dummies(train_df)` e `pd.get_dummies(test_df)` de forma independente quando `"Slate"` aparece em `train_df`, mas nunca em `test_df`.

<!--en:557b98b6-->
**Respostas:**

<!--en:357fefc8-->
1. **Vazamento de dados:** as linhas de teste $800\ldots N$ influenciaram $\mu$ e $\sigma$. Calcule `mu, sigma` apenas em `train` e transforme tanto `train` quanto `test` com esses parâmetros de treinamento.

<!--en:449bb554-->
2. **Ordenação métrica falsa:** um único peso $w_{\text{neigh}}$ força $\hat{y}(\text{Suburb}) - \hat{y}(\text{Downtown}) = \hat{y}(\text{Rural}) - \hat{y}(\text{Suburb})$. Use codificação one-hot em vez disso.

<!--en:c6f50498-->
3. **Incompatibilidade na dimensão de características:** `test_df` ficará sem a coluna `RoofType_Slate`, causando erro de forma (ou pesos desalinhados) na multiplicação matricial. Alinhe `test_df` às colunas de `train_df`.

<!--en:ee7b98bb-->
::: {.slide title="Conectando DataFrames Limpos a Tensores Contíguos float32"}

<!--en:c7e41231-->
[Conversão em Tensores]{.kicker}

<!--en:fe14a989-->
- **Redução `float64` $\to$ `float32`:** o pandas usa por padrão pontos flutuantes de 64 bits (8 B) ou colunas mistas `bool`/`object`; `.to_numpy(dtype='float32')` reduz a memória pela metade (4 B) e coincide com os pesos das camadas na GPU.

<!--en:09027f43-->
::: {.slide title="Resumo: De Tabelas Desorganizadas a Matrizes de Projeto Prontas para o Modelo"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:54c2f27e-->
| Etapa de pré-processamento | Primitiva do pandas / framework | Finalidade estatística | Invariante de produção e contra vazamento |

<!--en:a8e48da4-->
| **Auditoria de esquema e escala** | `df.info()`, `df.describe()` | Detectar promoção `NaN` para float, colunas de texto, disparidades de escala | Inspecionar distribuições e códigos sentinela antes de modelar |

<!--en:29abff42-->
| **Isolamento do alvo** | `df.drop(columns='Price')`, `df['Price']` | Separar a matriz de projeto $\mathbf{X}$ dos rótulos-alvo $\mathbf{y}$ | Selecionar pelo nome da coluna, nunca por posições frágeis em `.iloc` |

<!--en:92d5bde1-->
| **Numéricos ausentes** | `fillna(train_mean)` + marcador `isna()` | Preservar linhas sem viés de seleção; capturar sinal de ausência | Ajustar média/mediana de imputação **apenas em $\mathcal{D}_{\text{train}}$** |

<!--en:31b2cb67-->
| **Categorias não ordenadas** | `pd.get_dummies(..., dummy_na=True)` | Mapear $K$ categorias em vetores ortogonais da base em $\mathbb{R}^K$ | Fixar esquema de categorias em **$\mathcal{D}_{\text{train}}$**; usar embeddings se $K \gg 10^2$ |

<!--en:eba388f1-->
| **Escalonamento contínuo** | $(x - \mu_{\text{train}}) / \sigma_{\text{train}}$ | Equalizar unidades das características ($\mu=0, \sigma=1$); condicionar curvatura da perda | Ajustar $(\mu, \sigma)$ **apenas em $\mathcal{D}_{\text{train}}$**; não reescalar one-hots $0/1$ |

<!--en:cdf9598c-->
| **Construção de tensores** | `tensor(df.to_numpy(dtype='float32'))` | Empacotar colunas heterogêneas em buffer contíguo `float32` | Verificar formas `(N, D)` das características e `(N,)` dos alvos |
