<!--en:8b5b7d76-->
# Prevendo Preços de Imóveis no Kaggle

<!--en:86972bcd-->
Benchmarks limpos de imagens como o Fashion-MNIST chegam com grades uniformes de pixels em $[0, 1]$ e zero valores ausentes. Dados tabulares do mundo real raramente são tão organizados. Nesta seção integradora do capítulo, enfrentamos a competição do Kaggle [House Prices: Advanced Regression Techniques](https://www.kaggle.com/c/house-prices-advanced-regression-techniques), compilada por :citet:`De-Cock.2011` a partir de vendas de imóveis em Ames, Iowa (2006–2010): $1{,}460$ casas de treinamento rotuladas e $1{,}459$ casas de teste sem rótulo, cada uma descrita por $79$ atributos numéricos e categóricos heterogêneos cujas escalas abrangem cinco ordens de grandeza e com valores ausentes em $19$ colunas.

<!--en:143bd6dc-->
Percorrer esse pipeline tabular de ponta a ponta reúne as ferramentas do :numref:`chap_preliminaries` ao :numref:`chap_perceptrons`: pré-processamento em `pandas` sem vazamento de dados, transformação logarítmica do alvo, validação cruzada em $K$ partições sobre divisões compartilhadas, baselines de regressão linear e MLPs inicializados por He e regularizados com decaimento de pesos.

<!--en:0b0e4c29-->
## O Conjunto de Dados e a Métrica Log-RMSE

<!--en:1ccd247b-->
Baixamos e armazenamos em cache os arquivos CSV de treinamento e de teste via `d2l.download` e os carregamos em DataFrames do `pandas` (:numref:`sec_pandas`):

<!--en:ea077454-->
Chamar `read_house_prices()` carrega as duas tabelas em `raw_train` e `raw_test`, cujas formas confirmam $1{,}460$ casas de treinamento em $81$ colunas (incluindo `SalePrice`) e $1{,}459$ casas de teste em $80$ colunas:

<!--en:7140d33c-->
Inspecionar as quatro primeiras linhas em algumas colunas iniciais e finais de `raw_train` mostra uma mistura representativa de códigos inteiros (`Id`, `MSSubClass`), categorias em texto (`MSZoning`, `SaleType`, `SaleCondition`), medições contínuas (`LotFrontage`) e o alvo em dólares `SalePrice`:

<!--en:2f10f892-->
Dos $79$ atributos preditivos (após descartar o índice de linha não informativo `Id`), $36$ são armazenados como números e $43$ como strings, com valores ausentes frequentemente codificando a ausência de um recurso (como `PoolQC = NaN` para casas sem piscina).

<!--en:983b377c-->
Como os preços dos imóveis variam de $\$34{,}900$ a $\$755{,}000$, um erro de $\$50{,}000$ é catastrófico em um imóvel popular, mas modesto em uma mansão. Por isso, o Kaggle pontua as predições pela acurácia *relativa* por meio da raiz do erro quadrático médio dos *logaritmos* dos preços:

<!--en:7d17b4be-->
Para $\delta = |\log \hat{y} - \log y|$ pequeno, $\hat{y}/y = e^{\pm \delta} \approx 1 \pm \delta$; logo, um log-RMSE de $0.135$ corresponde aproximadamente a um erro percentual típico de $13.5\%$. Ao treinar nossos modelos para prever $\log y$ sob perda quadrática, otimizamos diretamente o quadrado da métrica da competição.

<!--en:89c3dba3-->
## Pré-processamento Livre de Vazamento

<!--en:01737d51-->
Transformar os DataFrames brutos em matrizes de características float32 exige quatro etapas cuidadosas, implementadas em `preprocess(train, *others)` abaixo:

<!--en:9c8615c1-->
1. **Converter códigos numéricos de categorias em strings:** `MSSubClass` usa números ($20, 60, 90, \ldots$) para identificar estilos de moradia (1 andar, 2 andares, duplex); convertê-la para `str` impede que o modelo trate o código $90$ como um múltiplo linear do código $20$.

<!--en:1412fb40-->
2. **Padronizar características numéricas usando apenas estatísticas do *conjunto de treinamento*:** calcular as médias $\mu$ e os desvios padrão $s$ exclusivamente em `train` e aplicar $(x - \mu)/s$ tanto às tabelas de treinamento quanto às de validação/teste coloca todas as características numéricas em escala unitária para o SGD e o decaimento de pesos, evitando ao mesmo tempo *vazamento de dados* das linhas de validação ou de teste.

<!--en:0ec41510-->
3. **Imputar valores numéricos ausentes com $0$ (a média de treinamento):** preencher os elementos `NaN` padronizados com `0` substitui medições numéricas ausentes pela média do conjunto de treinamento (Exercício :exref:`ex_kaggle-house-mean-imputation`).

<!--en:a86c491c-->
4. **Codificar variáveis categóricas em *one-hot* (`pd.get_dummies(..., dummy_na=True)`):** expande cada coluna categórica em indicadores binários (incluindo um indicador explícito para `NaN`) e alinha as colunas de validação/teste exatamente ao vocabulário de colunas do treinamento via `reindex(..., fill_value=0)`:

<!--en:668e94f2-->
Executar `preprocess(raw_train, raw_test)` nas tabelas completas da competição expande os $79$ atributos brutos nas matrizes de desenho `float32` alinhadas `X_train` e `X_test`, com $345$ características por casa:

<!--en:27200e13-->
Por fim, `KaggleHouse(d2l.DataModule)` combina `preprocess` com a centralização logarítmica do alvo, subtraindo o preço logarítmico médio da divisão de treinamento `self.offset` ($\approx 12.02$) de $\log(\textrm{SalePrice})$ para que a rede comece no patamar correto já no passo 1 (Exercício :exref:`ex_kaggle-house-scaling`):

<!--en:d2c4dcfb-->
## Seleção de Modelos via Validação Cruzada em $K$ Partições

<!--en:ad827284-->
### Divisões Compartilhadas em 5 Partições e o Baseline Linear

<!--en:cf5af55f-->
Com apenas $1{,}460$ casas rotuladas, uma única divisão de validação de $20\%$ ($292$ casas) apresenta erro padrão entre partições de vários centésimos em log-RMSE. Nosso utilitário `k_fold_data(raw, k)` particiona `raw` em $K$ partições aleatórias e constrói um módulo de dados `KaggleHouse` separado para cada rodada, de modo que as partições de validação nunca vazem para as estatísticas das características de treinamento:

<!--en:0b94ae91-->
Dada uma lista de `folds` pré-construídos e uma fábrica de modelos `make_model`, `k_fold` treina um modelo novo em cada partição por `max_epochs` épocas, calcula a média das cinco últimas épocas de perda quadrática antes de extrair a raiz quadrada para amortecer a oscilação de uma única época e exibe as médias de log-RMSE de treinamento e de validação nas cinco partições:

<!--en:09de5faa-->
Geramos agora uma única vez nossa divisão compartilhada em 5 partições `folds`, de modo que todo modelo candidato abaixo seja avaliado exatamente nas mesmas cinco divisões de treinamento e de validação:

<!--en:002090af-->
Primeiro, vamos definir `make_linear` para o nosso baseline `d2l.LinearRegression` ($100$ épocas, tamanho de lote $64$, taxa de aprendizado $\eta = 0.02$):

<!--en:26abd8a1-->
Executar `k_fold(folds, make_linear)` treina o baseline linear sem regularização nas cinco partições e registra seus vetores de log-RMSE de treinamento e de validação em `linear`:

<!--en:93525c5e-->
O baseline linear alcança um log-RMSE de validação em 5 partições de $\sim 0.15$ ($\sim 15\%$ de erro típico no preço) vs. $\sim 0.11$ de log-RMSE de treinamento.

<!--en:da553caa-->
### Um MLP com Decaimento de Pesos

<!--en:7d395a05-->
Vamos agora construir `HouseMLP`: um MLP com uma camada oculta de $64$ unidades ReLU ($\sim 22{,}000$ parâmetros, ou $\sim 19$ parâmetros por casa de treinamento em uma partição), pesos inicializados por He e decaimento de pesos $\ell_2$ `wd` aplicado exclusivamente às matrizes de pesos (excluindo vieses):

<!--en:7d0a3ca9-->
Varremos agora `wd` sobre `wds = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3]` em nossas divisões compartilhadas de 5 partições `folds` e traçamos as médias de RMSE de treinamento e de validação contra o baseline linear:

<!--en:8fa8c6bb-->
Selecionando o decaimento de pesos `best` com o menor RMSE médio de validação em 5 partições, podemos também inspecionar a diferença pareada por partição `mlp[best][1] - linear[1]`, na qual o ruído de amostragem entre partições se cancela:

<!--en:2889386f-->
A curva de validação cruzada descreve um formato em U clássico: decaimento de pesos fraco (`wd = 0.001`) sobreajusta as partições de treinamento (RMSE de treinamento $\sim 0.09$, RMSE de validação $\sim 0.15$–$0.18$, pior do que a regressão linear), decaimento de pesos intermediário (`wd = 0.03` ou `0.1`) atinge o ponto ideal em RMSE de validação $\sim 0.13$–$0.14$ (superando o baseline linear na maioria das partições) e decaimento excessivo (`wd = 0.3`) subajusta.

<!--en:6de16f63-->
## Submetendo Predições

<!--en:9c921ce6-->
Com o decaimento de pesos vencedor `best` selecionado pela validação cruzada em 5 partições, retreinamos `HouseMLP` em todas as $1{,}460$ casas rotuladas (ou formamos um comitê com os modelos das 5 partições; veja o Exercício :exref:`ex_kaggle-house-fold-ensemble`), somamos de volta a média do preço logarítmico de treinamento `data.offset`, aplicamos a exponencial para obter predições em dólares e salvamos `submission.csv`:

<!--en:30ac03ff-->
## Resumo

<!--en:a3455337-->
A regressão tabular no mundo real depende de um pré-processamento disciplinado e livre de vazamento: descartar identificadores arbitrários de linha, converter códigos numéricos de categorias em strings, padronizar colunas numéricas com médias e desvios padrão da divisão de treinamento antes de imputar com zero os elementos ausentes, codificar variáveis categóricas em *one-hot* com um indicador explícito de ausência e centralizar alvos transformados por logaritmo em torno da média de treinamento. Avaliar todos os modelos candidatos nas mesmas $K = 5$ partições de validação cruzada — cada uma reajustando seu próprio pré-processador nas quatro partições de treinamento correspondentes — cancela o ruído de amostragem das partições ao comparar modelos lado a lado. No Ames Housing, ajustar o decaimento de pesos $\ell_2$ leva um MLP ReLU de 22 000 parâmetros do sobreajuste ($\sim 0.15$–$0.18$ de log-RMSE) para além do baseline linear ($\sim 0.15$), alcançando $\sim 0.13$–$0.14$ de log-RMSE, embora árvores de decisão impulsionadas por gradiente continuem sendo um forte concorrente em características tabulares heterogêneas (Exercício :exref:`ex_kaggle-house-trees`).

<!--en:2294243a-->
## Exercícios

<!--en:7d839c80-->
1. [code] **Imputação pela média.** `preprocess` substitui cada valor numérico ausente pela média de sua coluna no conjunto de treinamento. Sua chamada a `pd.get_dummies` com `dummy_na=True` também adiciona uma coluna indicadora de valor ausente para cada característica categórica.
    1. Identifique uma característica numérica neste conjunto de dados cuja ausência não seja aleatória em relação ao preço de venda.
    1. Explique que viés a imputação pela média isoladamente introduziria para essa característica e em qual direção ela deslocaria as predições para as casas afetadas. Em seguida, determine se as colunas indicadoras que `preprocess` já cria permitem que um modelo linear remova esse viés.
    1. Substitua a imputação pela média pela imputação pela mediana e, separadamente, adicione uma coluna indicadora binária de ausência para cada característica imputada. Compare os erros de validação cruzada das três variantes.

    *Adaptado de Kaggle Learn,
    [Intermediate Machine Learning](https://www.kaggle.com/learn/intermediate-machine-learning),
    Exercício 2.*
   :exlabel:`ex_kaggle-house-mean-imputation`

<!--en:0395dfd0-->
1. [code] **Escalonando as características e o alvo.** Remova a padronização de `preprocess`. Como `fillna(0)` imputa a média da coluna apenas para colunas padronizadas, preencha explicitamente os valores numéricos ausentes com as médias das colunas no conjunto de treinamento.
    1. Execute novamente a validação cruzada do modelo linear com a taxa de aprendizado de $0.02$ desta seção e descreva a perda de treinamento.
    1. Encontre, dentro de um fator de dez, a maior taxa de aprendizado na qual o modelo linear não padronizado treina sem divergir. Compare seu erro de validação cruzada após $100$ épocas com o do pipeline padronizado e explique ambas as observações.
    1. Restaure a padronização, mas treine nos preços logarítmicos sem subtrair sua média. Compare o erro de validação cruzada após $100$ épocas com o dos alvos centralizados e explique a diferença.
    1. Com o pipeline desta seção, registre o RMSE de validação do modelo linear e a média de seus resíduos na partição de validação após cada época. Nas épocas em que o RMSE salta, o que se moveu? Toda casa possui exatamente 44 características *one-hot* iguais a 1 (45 entradas iguais a 1 se contarmos o viés). Explique por que um passo de SGD altera a predição média mais do que altera qualquer peso individual e verifique se reduzir a taxa de aprendizado pela metade elimina os saltos.
   :exlabel:`ex_kaggle-house-scaling`

<!--en:1aea780b-->
1. [code] **Árvores impulsionadas por gradiente.** Em dados tabulares como estes, comitês de árvores de decisão frequentemente preveem melhor do que redes neurais :cite:`Grinsztajn.Oyallon.Varoquaux.2022,Shwartz-Ziv.Armon.2022`. Ajuste um modelo de árvores impulsionadas por gradiente (por exemplo, `GradientBoostingRegressor` do scikit-learn, ou XGBoost ou LightGBM se instalados) aos preços logarítmicos centralizados das linhas de treinamento de cada partição em `folds` e calcule seu RMSE de validação em cada partição. Compare a média com as dos modelos desta seção. Quais propriedades dos dados favorecem árvores?
   :exlabel:`ex_kaggle-house-trees`

<!--en:592d3903-->
1. [code] **Vazamento do alvo.** Uma característica registrada apenas após o evento que está sendo previsto, ou em decorrência dele, infla as pontuações de validação sem ajudar um modelo em produção.
    1. Identifique pelo menos uma característica bruta neste conjunto de dados que poderia plausivelmente ser preenchida apenas após a venda e explique por que a validação cruzada não detecta o problema.
    1. Verifique o mecanismo empiricamente: adicione uma característica sintética igual ao preço logarítmico de venda mais um pequeno ruído gaussiano, execute novamente a validação cruzada e informe a mudança no RMSE de validação.

    *Adaptado de Kaggle Learn,
    [Intermediate Machine Learning](https://www.kaggle.com/learn/intermediate-machine-learning),
    Exercício 7.*

<!--en:c82b598b-->
1. [code] **Comitê de partições versus retreinamento.** A :numref:`subsec_kaggle_submission` retreina o MLP selecionado em todas as casas. Alternativamente, os cinco modelos treinados durante a validação cruzada poderiam prever individualmente as casas de teste, cada um com o pré-processamento de sua própria rodada, calculando-se a média de suas predições de preço logarítmico.
    1. Implemente esse comitê de partições e submeta tanto suas predições quanto as do modelo retreinado. Compare as duas pontuações no placar entre si e com o RMSE de validação cruzada.
    1. Cada modelo do comitê foi treinado em quatro quintos das casas. Por que o comitê pode ainda assim prever melhor do que o modelo retreinado em todas elas?
    1. Explique por que o erro de treinamento do modelo retreinado não substitui a estimativa obtida por validação cruzada.
   :exlabel:`ex_kaggle-house-fold-ensemble`

<!--en:625aa578-->
1. [code] **Codificação pelo alvo.** ● A *codificação pelo alvo* substitui cada categoria de uma coluna categórica pela média do preço logarítmico de venda das linhas de treinamento pertencentes àquela categoria, de modo que a característica ocupe uma única coluna em vez de uma coluna por categoria como `preprocess` cria.
    1. Codifique pelo alvo toda coluna categórica com mais de dez categorias em vez de usar codificação *one-hot*, calculando as médias das categorias a partir das linhas de treinamento de cada partição. Atribua a média global a qualquer categoria que não ocorra nessas linhas e padronize as colunas codificadas como as características numéricas. Compare o erro de validação cruzada com o da codificação *one-hot*.
    1. A codificação acima calcula o valor de cada linha de treinamento a partir de uma média que inclui o próprio rótulo daquela linha. Em vez disso, codifique as linhas de treinamento fora da partição: divida as linhas de treinamento de cada partição em cinco partes e codifique cada parte com médias por categoria calculadas nas outras quatro partes. Compare o erro de validação cruzada com o da codificação dentro da amostra e explique como o tamanho de uma categoria afeta a diferença entre as duas codificações.

<!--en:8f418750-->
1. **Média geométrica.** ● Um comitê de $K$ modelos que preveem os preços logarítmicos $z_1, \ldots, z_K$ de uma casa pode calcular a média deles antes de aplicar a exponencial, o que equivale a uma média geométrica no espaço de preços.
    1. Compare $\exp\bigl(\frac{1}{K}\sum_{k=1}^K z_k\bigr)$ com a média no espaço de preços $\frac{1}{K}\sum_{k=1}^K e^{z_k}$. Mostre qual das duas nunca excede a outra e indique quando elas coincidem.
    1. Seja $\log y$ o preço logarítmico verdadeiro da casa. Mostre que a média no espaço logarítmico satisfaz

       $$\Bigl(\log y - \frac{1}{K}\sum_{k=1}^K z_k\Bigr)^2 \leq \frac{1}{K}\sum_{k=1}^K \left(\log y - z_k\right)^2.$$

       Determine se o logaritmo da média no espaço de preços satisfaz a mesma cota para todas as predições $z_1, \ldots, z_K$.

<!--en:5c2a5e24-->
[Discussões](https://d2l.discourse.group/t/106)

<!--en:cdb2dfd6-->
[Discussões](https://d2l.discourse.group/t/107)

<!--en:4deadd74-->
[Discussões](https://d2l.discourse.group/t/237)

<!--en:80443f51-->
[Discussões](https://d2l.discourse.group/t/17988)

<!--en:4de4134e-->
Prevendo Preços de Imóveis no Kaggle: Aprendizado de Máquina Tabular de Ponta a Ponta<br>**métrica log-RMSE · pré-processamento sem vazamento · validação cruzada compartilhada em 5 partições · MLP com decaimento de pesos · submissão**

<!--en:9f443437-->
::: {.slide title="De Grades Limpas de Imagens a Dados Tabulares Desorganizados"}

<!--en:f17369c6-->
[O Desafio Integrador]{.kicker}

<!--en:47da4bd0-->
- **Dados escassos e heterogêneos:** apenas $1{,}460$ casas rotuladas de Ames ($+1{,}459$ casas de teste) em $79$ colunas mistas ($35$ numéricas variando de $10^0$–$10^5$ e $44$ categóricas após converter `MSSubClass`, com `NaN`s em $19$ colunas).

<!--en:d987567b-->
- **Métrica relativa de avaliação:** os preços de venda abrangem $\$34.9\textrm{k}$–$\$755\textrm{k}$ (faixa de $22\times$) e são avaliados por **log-RMSE**.

<!--en:95acc75a-->
- **Risco de sobreajuste ($\sim 19$ parâmetros/casa):** com $345$ características expandidas em *one-hot*, o pré-processamento sem vazamento, a validação cruzada em 5 partições e o decaimento de pesos $\ell_2$ são indispensáveis.

<!--en:8d47fe5d-->
::: {.slide title="Inspecionando a Tabela Bruta Ames Housing"}

<!--en:7bfee4f9-->
[Anatomia dos Dados Brutos]{.kicker}

<!--en:607cfb81-->
Carregar as tabelas CSV via `read_house_prices()` revela $1{,}460 \times 81$ linhas de treinamento (`Id`, $79$ características, `SalePrice`) e $1{,}459 \times 80$ linhas de teste:

<!--en:69a6a794-->
- **Códigos numéricos vs. categóricos disfarçados:** `LotFrontage` é um comprimento físico em pés (com $259$ linhas `NaN`), ao passo que `MSSubClass` usa inteiros ($20, 60, 90, \ldots$) para codificar o estilo da moradia (1 andar, 2 andares, duplex) e deve ser convertida para `str`.

<!--en:bafe2bf8-->
- **Ausência informativa:** em muitos atributos categóricos (como `PoolQC` ou `Alley`), `NaN` não é um erro de registro; ele codifica a ausência física de piscina ou viela.

<!--en:c2c492a8-->
- **Armadilha do identificador de linha:** a coluna `Id` ($1, 2, \ldots, 1460$) carrega sinal preditivo zero e deve ser descartada antes do treinamento para que o modelo não memorize índices de linha.

<!--en:3d1d6b06-->
::: {.slide title="Por Que o Kaggle Avalia Log-RMSE em Vez de RMSE em Dólares"}

<!--en:802cbaba-->
[A Métrica da Competição]{.kicker}

<!--en:db193024-->
- **Interpretação como erro percentual:** como $\log(\hat{y}/y) \approx (\hat{y} - y)/y$, um log-RMSE de $0.135$ significa que as predições tipicamente ficam dentro de $e^{\pm 0.135} \approx \pm 14\%$ do preço real em todas as faixas de valor.

<!--en:b0cc2d46-->
- **Alinhamento direto da perda:** prever $z_i = \log y_i$ sob erro quadrático médio otimiza exatamente o quadrado da métrica da competição.

<!--en:e396d7cc-->
::: {.slide title="Etapas 1 e 2: Padronização e Imputação pela Média"}

<!--en:e60639a6-->
[Pré-processamento Livre de Vazamento]{.kicker}

<!--en:66f52119-->
- **Escalonamento para variância unitária:** padronizar cada característica numérica para média zero e variância unitária coloca todos os pesos $w_j$ em pé de igualdade sob $\frac{\lambda}{2}\|\mathbf{W}\|_{\textrm{F}}^2$.

<!--en:6ad23529-->
- **Imputação com zero equivale à imputação pela média:** após padronizar por $\hat{\mu}_j, \hat{s}_j$, substituir elementos ausentes (`fillna(0)`) imputa exatamente a média do conjunto de treinamento sem vazamento.

<!--en:ab0607e1-->
::: {.slide title="Etapas 3 e 4: Codificação One-Hot com Coluna de Ausência"}

<!--en:e60639a6-2-->
[Pré-processamento Livre de Vazamento]{.kicker}

<!--en:a52d5912-->
- **Preservando `NaN`s informativos:** `pd.get_dummies(df, dummy_na=True)` cria colunas indicadoras binárias para cada categoria observada mais uma coluna explícita `_nan` (por exemplo, `PoolQC_nan = 1` para casas sem piscina).

<!--en:728baa2e-->
- **Alinhamento de vocabulário (`reindex`):** qualquer categoria do conjunto de teste nunca vista em `train` é descartada, e qualquer categoria de `train` ausente em `test` é preenchida com $0$ (`reindex(columns=train_cols, fill_value=0)`).

<!--en:7361cd56-->
::: {.slide title="O Pipeline Completo de Pré-processamento sem Vazamento"}

<!--en:99e67f6c-->
[Código de Pré-processamento]{.kicker}

<!--en:0a7f1905-->
Todas as quatro etapas são ajustadas exclusivamente em `train` e transformam `*others` (`val` ou `test`) de forma idêntica, expandindo $79$ atributos brutos em $345$ características `float32`:

<!--en:f09674d1-->
::: {.slide title="Centralização do Alvo em KaggleHouse"}

<!--en:ce8b981a-->
[Normalização do Alvo]{.kicker}

<!--en:6aed2a05-->
- **Por que centralizar $\log y \approx 12.02$?** Uma rede inicializada parte com saídas próximas de $0$. Se os alvos ficam em torno de $12.02$, o MSE inicial é $12^2 = 144$, desperdiçando as épocas iniciais apenas deslocando o viés de saída.

<!--en:e4b119f9-->
- **Alvos de média zero ($y_i - \bar{y}_{\textrm{train}}$):** subtrair `self.offset` inicia o RMSE no passo 0 em $\approx 0.40$; no momento da predição, somamos `self.offset` de volta antes de `np.exp(pred + data.offset)`.

<!--en:980c3863-->
::: {.slide title="Validação Cruzada Compartilhada em 5 Partições sem Vazamento"}

<!--en:984980b5-->
[Protocolo de Seleção de Modelos]{.kicker}

<!--en:7b09ca11-->
Com apenas $1{,}460$ casas rotuladas, uma única divisão de validação de $20\%$ ($292$ casas) tem erro padrão entre partições de vários centésimos em log-RMSE, maior do que a diferença entre modelos concorrentes.

<!--en:525a5238-->
- **Divisão em 5 partições (`k_fold_data`):** embaralha e divide `raw_train` uma única vez em $K = 5$ partições de $292$ casas cada.

<!--en:afc241b9-->
- **Pré-processamento local à partição:** cada partição instancia seu próprio `KaggleHouse(train_4_folds, val_1_fold)`, reajustando $\hat{\mu}, \hat{s}$, colunas indicadoras e `offset` apenas nas suas $1{,}168$ casas de treinamento.

<!--en:91644d16-->
- **Partições compartilhadas para comparação pareada:** avaliar todo modelo candidato nas *mesmas 5 partições exatas* cancela o ruído de amostragem entre partições ao calcular diferenças pareadas.

<!--en:d2db4767-->
::: {.slide title="Avaliando o Baseline de Regressão Linear"}

<!--en:74421b4b-->
[Modelo Baseline]{.kicker}

<!--en:53f34ce9-->
Antes de ajustar um MLP, avaliamos `d2l.LinearRegression` ao longo de nossas $5$ partições ($100$ épocas, tamanho de lote $64$, taxa de aprendizado $\eta = 0.02$, calculando a média das $5$ épocas finais para suavizar o ruído de época única do SGD):

<!--en:58669af3-->
- **Desempenho do baseline:** atinge $\sim 0.11$ de log-RMSE de treinamento e **$\sim 0.15$ de log-RMSE de validação** ($\sim 15\%$ de erro típico no preço), com partições individuais variando de $\sim 0.12$ a $\sim 0.19$ (devido a algumas mansões atípicas em uma partição).

<!--en:f385900e-->
::: {.slide title="Construindo HouseMLP: 64 Unidades ReLU com Decaimento de Pesos"}

<!--en:8cdff7d2-->
[Arquitetura de MLP Regularizado]{.kicker}

<!--en:aebf22db-->
`HouseMLP` ($345 \to 64 \to 1$, $\sim 22{,}200$ parâmetros): inicialização de He, decaimento de pesos apenas nos pesos:

<!--en:8a9eaca4-->
::: {.slide title="Ajustando o Decaimento de Pesos por Validação Cruzada: A Curva em U em Ação"}

<!--en:cb824272-->
[Varredura de Hiperparâmetros]{.kicker}

<!--en:a3775e69-->
- Varrer `wd` sobre $\{0.001, \ldots, 0.3\}$ em nossas $5$ partições compartilhadas descreve uma curva em U clássica:

<!--en:27e0649d-->
- **Sub-regularizado (`wd = 0.001`):** sobreajusta as $1{,}168$ casas de treinamento (RMSE de treinamento $\sim 0.09$), elevando o RMSE de validação para $\sim 0.15$–$0.18$, sem ganho frente à regressão linear.

<!--en:eeeacf0d-->
- **Ponto ideal (`wd = 0.03` ou `0.1`):** restringe as normas dos pesos para que o RMSE de validação caia para **$\sim 0.13$–$0.15$**, superando o baseline linear.

<!--en:1316d320-->
- **Sobre-regularizado (`wd = 0.3`):** encolhe os pesos de modo excessivo, subajustando tanto o treinamento quanto a validação ($\sim 0.17$).

<!--en:576b81ad-->
::: {.slide title="Ajustando o Decaimento de Pesos por Validação Cruzada (cont.)"}

<!--en:58e1e3ed-->
[A Varredura Impressa]{.kicker}

<!--en:c349da10-->
Para cada decaimento de pesos: RMSE médio de treinamento e de validação sobre as $5$ partições, e o intervalo do RMSE de validação por partição:

<!--en:f391de69-->
::: {.slide title="Comparação Pareada Partição a Partição vs. Baseline Linear"}

<!--en:db51a481-->
[Verificação Estatística]{.kicker}

<!--en:b9aa2924-->
Como ambos os modelos foram avaliados exatamente nas mesmas $5$ partições, podemos inspecionar a diferença pareada $\textrm{RMSE}_{\textrm{MLP}} - \textrm{RMSE}_{\textrm{linear}}$ em cada partição:

<!--en:97193fd9-->
- **Redução de variância por pareamento:** embora o RMSE de validação varie em $\pm 0.04$ entre partições (dependendo de qual partição retém vendas atípicas de luxo), a diferença pareada favorece o MLP regularizado em quase todas as partições, reduzindo o RMSE médio de validação em $\sim 0.006$–$0.014$.

<!--en:10a37373-->
- **Choque de realidade tabular:** embora nosso MLP regularizado de 64 unidades supere a regressão linear em $\sim 0.01$ de log-RMSE em média, em dados tabulares heterogêneos árvores de decisão impulsionadas por gradiente (XGBoost / LightGBM) continuam sendo concorrentes fortíssimos (veja os exercícios).

<!--en:9cdc40e4-->
::: {.slide title="Retreinando em Todas as 1460 Casas e Gravando submission.csv"}

<!--en:b4b68a78-->
[Pipeline de Submissão Final]{.kicker}

<!--en:224293f9-->
Assim que a validação cruzada em 5 partições seleciona o melhor decaimento de pesos `best`, ajustamos um novo pré-processador `KaggleHouse(raw_train, raw_test)` e retreinamos `HouseMLP` em **todas as $1{,}460$ casas rotuladas** por $100$ épocas:

<!--en:0b4e2d0f-->
- **Desfazendo a centralização e exponenciando:** somar `data.offset` de volta aos preços logarítmicos centralizados previstos e aplicar `np.exp(...)` converte as predições logarítmicas novamente em dólares para `submission.csv`.

<!--en:6fd28289-->
::: {.slide title="Teste de Conceitos: Vazamento, Log-RMSE e Viés de Seleção"}

<!--en:ffcb46a8-->
[Teste de Conceitos]{.kicker}

<!--en:2859bf3b-->
Teste seu domínio da modelagem tabular de ponta a ponta:

<!--en:2f8f67a5-->
1. **Natureza relativa do log-RMSE:** a Casa A é vendida por $\$100{,}000$ e prevista em $\$125{,}000$; a Casa B é vendida por $\$400{,}000$ e prevista em $\$500{,}000$. Compare seus erros quadráticos em dólares e seus erros quadráticos no preço logarítmico.

<!--en:7d9a3d92-->
2. **Bug sutil de vazamento de dados:** suponha que alguém execute `preprocess(raw_train)` uma única vez em todas as $1{,}460$ linhas *antes* de dividir nas $5$ partições de validação cruzada. Que duas estatísticas vazam da partição de validação para o treinamento?

<!--en:6aa8cfd3-->
3. **Maldição do vencedor na seleção de modelos:** quando escolhemos o menor RMSE de validação entre $M$ candidatos de hiperparâmetros em nossas 5 partições, essa pontuação vencedora é uma estimativa não viesada do RMSE no conjunto de teste?

<!--en:557b98b6-->
**Respostas:**

<!--en:775ee339-->
1. **Erro logarítmico igual:** os erros quadráticos em dólares diferem em $16\times$ ($\$25\textrm{k}^2$ vs. $\$100\textrm{k}^2$), mas ambos têm razão $\hat{y}/y = 1.25$, produzindo exatamente o mesmo erro quadrático logarítmico $(\log 1.25)^2 \approx 0.223^2 \approx 0.050$.

<!--en:d9ab4df1-->
2. **Estatísticas vazadas:** as médias e os desvios padrão das características da partição de validação ($\hat{\mu}_j, \hat{s}_j$ usados na padronização e na imputação pela média) e o vocabulário de categorias vazam para todas as partições de treinamento.

<!--en:c8a33cbd-->
3. **Viés de seleção para baixo:** não — $\mathbb{E}[\min_{m=1\dots M} \hat{R}_m] \le \min_m \mathbb{E}[\hat{R}_m]$. Com $M = 6$ candidatos em $5$ partições o viés otimista é minúsculo, mas em centenas de tentativas de hiperparâmetros é necessário manter uma divisão de teste retida separada.

<!--en:998426d4-->
::: {.slide title="Resumo: Pipeline Tabular de Ponta a Ponta no Kaggle"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:1d474969-->
| Etapa do pipeline | Escolha de implementação | Justificativa matemática / estatística | Armadilha evitada |

<!--en:a5818245-->
| **Métrica e alvo** | Prever $z_i = \log y_i - \bar{z}_{\textrm{train}}$ sob MSE | $\sqrt{\textrm{MSE}(\log y, \log \hat{y})} = \textrm{log-RMSE}$ (erro $\approx \%$) | O MSE em dólares dá peso excessivo a mansões; $\log y \approx 12$ não centralizado atrasa a época 1 |

<!--en:3f645e4b-->
| **Higiene de tipos** | Descartar `Id`; converter `MSSubClass` para `str` | IDs de linha são arbitrários; códigos numéricos são categorias nominais | Impede memorizar a ordem das linhas ou tratar o código duplex $90 = 4.5 \times 20$ |

<!--en:392784c1-->
| **Escala numérica** | $x_{ij} \leftarrow (x_{ij} - \hat{\mu}_{\textrm{train}}) / \hat{s}_{\textrm{train}}$, depois `fillna(0)` | Equaliza escalas para o SGD e a penalidade $\ell_2$; $0 =$ média de treinamento | Calcular $\hat{\mu}, \hat{s}$ na tabela inteira vaza a distribuição de validação/teste |

<!--en:a15be92c-->
| **Categóricas** | `get_dummies(dummy_na=True)` + `reindex` | Indicador binário por categoria + coluna explícita `_nan` ($345$ colunas) | Preserva ausência informativa (por exemplo, `PoolQC = NaN` indica sem piscina) |

<!--en:30d66bd0-->
| **Seleção de modelo** | Validação cruzada em 5 partições compartilhadas (`k_fold`) | Calcula a média de $5$ divisões de validação ($292$ casas cada); diferenças pareadas | Uma única divisão de $292$ casas varia em vários centésimos; MLP sem regularização sobreajusta ($0.16$) |

<!--en:390074be-->
| **Submissão** | Retreinar com `wd = best` em todas as $1{,}460$ casas | $\hat{y} = \exp(\hat{z} + \bar{z}_{\textrm{train}})$ restaura a escala em dólares | O erro de treinamento do modelo retreinado não é estimativa válida de generalização |
