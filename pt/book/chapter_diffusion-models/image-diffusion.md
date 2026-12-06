<!--en:27f116f9-->
# Difusão para Imagens

<!--en:9cb27159-->
A regressão de velocidade, a EDO de fluxo de probabilidade e a cadeia ancestral da :numref:`sec_diffusion-gaussian-paths` e da :numref:`sec_diffusion-integration` aplicam-se em qualquer dimensão $d$. Passar do plano ($d = 2$) para imagens $28 \times 28$ do Fashion-MNIST ($d = 784$) introduz quatro componentes práticos:

<!--en:25684d19-->
1. **Arquitetura:** uma U-Net multirresolução :cite:`Ronneberger.Fischer.Brox.2015,ho2020denoising` que combina um gargalo de baixa resolução $7 \times 7$ para a estrutura global da imagem com conexões de atalho em resolução total para detalhes espaciais finos, condicionada em embeddings de tempo e de classe em cada bloco residual.

<!--en:1503cba9-->
2. **Receita de treinamento:** média móvel exponencial (EMA) dos parâmetros do modelo e *dropout de rótulos* aleatório durante o treinamento, para que uma única rede aprenda tanto o campo de velocidade condicional quanto o incondicional.

<!--en:b70055c9-->
3. **Avaliação:** a distância de Fréchet (FD) :cite:`Heusel.Ramsauer.Unterthiner.ea.2017` entre distribuições de características reais e geradas extraídas por um classificador de domínio, calibrada contra seu piso de referência em amostra finita.

<!--en:579cb42d-->
4. **Orientação:** *orientação livre de classificador* (CFG) :cite:`Dhariwal.Nichol.2021,Ho.Salimans.2022`, que extrapola ao longo da diferença entre as previsões condicional e incondicional para trocar diversidade de amostras por tipicidade de classe.

<!--en:4b6d1696-->
Implementamos e medimos todos os quatro componentes no Fashion-MNIST usando uma U-Net de 1.2M de parâmetros treinável em uma única GPU.

<!--en:eaad75ed-->
## A U-Net de Remoção de Ruído

<!--en:bddf861d-->
### Conexões de Atalho, Resoluções e o Embedding de Tempo

<!--en:d786d18b-->
A rede da :numref:`sec_diffusion-gaussian-paths`, `TimeMLP`, recebia um ponto e um instante e retornava um ponto do mesmo tamanho. Uma rede para imagens mantém esse contrato: entra uma imagem ruidosa $\mathbf{x}_t$ e o instante $t$, sai uma previsão da mesma forma, aqui a velocidade. Convoluções são adequadas para imagens, mas uma pilha de convoluções $3 \times 3$ em resolução total faz cada pixel de saída depender de uma pequena janela da entrada, enquanto em alto ruído a rede precisa decidir a partir da imagem inteira se uma mancha borrada é um sapato ou uma bolsa.

<!--en:ad467f8a-->
A U-Net opera em várias resoluções. Um codificador reduz a resolução pela metade duas vezes, de $28 \times 28$ para $14 \times 14$ e para $7 \times 7$, e dobra o número de canais uma vez, de 64 para 128, de modo que uma convolução $3 \times 3$ na base enxerga quase toda a imagem; um decodificador aplica sobreamostragem de volta para $28 \times 28$. O gargalo sozinho perderia detalhes finos, como a borda de uma manga ou as listras de um tênis, por isso o decodificador em cada resolução também recebe as características do codificador naquela resolução, concatenados aos seus próprios. Essas *conexões de atalho* dão à rede sua forma em U (:numref:`fig_diffusion-unet`). Ronneberger et al. a projetaram para segmentar estruturas em imagens de microscópio, uma tarefa que pede um rótulo por pixel: uma saída do tamanho da entrada que depende tanto da imagem inteira quanto do detalhe em cada pixel. Um removedor de ruído pede o mesmo.

<!--en:74a12e60-->
![A U-Net desta seção. Dois estágios de subamostragem, um gargalo em $7 \times 7$ e dois estágios de sobreamostragem, com conexões de atalho que concatenam características do codificador às características do decodificador na mesma resolução. O tempo e o rótulo de classe recebem embeddings, passam por um pequeno MLP e são somados dentro de cada bloco.](../img/mdl-diffusion-unet.svg)

<!--en:ffc3e4b4-->
Uma única rede remove ruído em todos os níveis de ruído, e a melhor previsão muda conforme o nível: perto de $t = 0$, a imagem limpa é quase igual à entrada; em $t = 1$, ela só pode ser estimada como uma média sobre muitas imagens. O tempo entra, portanto, em todos os blocos. `d2l.time_embedding` da :numref:`sec_diffusion-denoising` mapeia $t$ para senos e cossenos em 64 frequências, espaçadas geometricamente de 1 a 64 radianos por unidade de tempo. Essa é a construção das codificações posicionais da :numref:`sec_positional-information`, com frequências escolhidas para tempos entre 0 e 1 em vez de posições na casa dos milhares, de modo que níveis próximos de ruído recebam características claramente distintas. Um MLP de duas camadas os transforma em um único vetor, e cada bloco soma uma projeção aprendida desse vetor aos seus mapas de características, um viés por canal.

<!--en:02724180-->
Cada bloco aplica duas convoluções $3 \times 3$ com normalização em grupo, soma uma projeção do embedding de condicionamento entre elas e mantém uma conexão residual em torno de ambas. A normalização em grupo calcula suas estatísticas sobre grupos de canais dentro de uma única imagem; assim, diferentemente da normalização em lote, ela não mistura estatísticas de imagens em diferentes níveis de ruído.

<!--en:eb29fac0-->
`d2l.Conv` corresponde a `nnx.Conv` com pesos e vieses sorteados de $U(-a, a)$, $a = 1/\sqrt{\textrm{fan-in}}$, assim como `d2l.Linear` faz para camadas densas, no lugar do padrão do Flax de pesos normais de LeCun e vieses nulos.

<!--en:bf715ecd-->
A U-Net desce até $7 \times 7$ com duas convoluções de stride 2 e sobe de volta por sobreamostragem por vizinho mais próximo até o tamanho de cada conexão de atalho.

<!--en:e36c3e4b-->
Onde uma rede dessas concentra seus parâmetros, e onde ela realiza o cálculo? Uma convolução $3 \times 3$ tem os mesmos pesos em qualquer resolução, mas executa uma vez por pixel, de modo que a mesma camada custa dezesseis vezes mais em $28 \times 28$ do que em $7 \times 7$. Construímos a rede com 64 canais na resolução total e dez classes, e contamos ambos em cada resolução.

<!--en:5f11c1a9-->
Os dois níveis inferiores concentram quatro quintos dos parâmetros e custam dois quintos da aritmética; o nível em resolução total guarda um sexto dos parâmetros e consome mais da metade do custo. Em $7 \times 7$, o gargalo reúne 38% dos pesos por 8% das operações de multiplicação e acumulação. Profundidade em baixa resolução é barata, razão pela qual uma U-Net coloca suas camadas mais largas na base. Uma única avaliação da rede custa cerca de um quarto de bilhão de multiplicações-acumulações, um número a ter em mente quando contarmos quantas avaliações uma amostra exige.

<!--en:7d6a41f2-->
Esta é uma U-Net deliberadamente enxuta. Seus 1.2 milhão de parâmetros correspondem a um trigésimo dos 35.7 milhões do modelo para CIFAR-10 de :citet:`ho2020denoising`. Aquele modelo opera em quatro resoluções com dois blocos residuais em cada uma e adiciona autoatenção em $16 \times 16$ e dropout; o código publicado também inicializa com zero a última convolução de cada bloco, de modo que cada bloco começa como seu caminho de atalho. Não usamos nada disso, e as amostras abaixo ainda são peças de vestuário reconhecíveis. Desde 2024, a maioria dos novos grandes geradores de imagens substituiu a U-Net por um transformer sobre patches de uma imagem comprimida, condicionado em um prompt de texto em vez de uma classe (:numref:`sec_diffusion-latent`); o restante desta seção se aplica sem alterações.

<!--en:8dbecdbc-->
### Condicionando em uma Classe

<!--en:bdc05c46-->
Um rótulo de classe é mais uma entrada, e a U-Net já dispõe de um lugar para entradas desse tipo: o embedding que cada bloco soma às suas características. Uma tabela com um vetor aprendido por classe fornece o vetor do rótulo, que é somado às características de tempo antes do MLP. A tabela possui uma linha extra, o *rótulo nulo* $\varnothing$ (índice 10 aqui), que representa “nenhuma classe fornecida”.

<!--en:c6f1203e-->
Durante o treinamento, substituímos cada rótulo pelo rótulo nulo com probabilidade $0.1$, etapa chamada *dropout de rótulos*. A mesma rede aprende então duas previsões: $\mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}_t, t, c)$, a velocidade das imagens da classe $c$, e $\mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}_t, t, \varnothing)$, a velocidade de todo o Fashion-MNIST, treinada em um exemplo a cada dez. Por que ensinar uma rede a ignorar o rótulo que recebe? A orientação, ao final desta seção (:numref:`subsec_diffusion-images-guided`), precisa da previsão sem rótulo como um baseline para a previsão com rótulo, e o dropout de rótulos a fornece na mesma rede quase sem custo. :citet:`Ho.Salimans.2022` verificaram que taxas de dropout de $0.1$ e $0.2$ funcionam melhor do que $0.5$: um baseline precisa de menos dados do que as previsões às quais serve.

<!--en:a9246ac1-->
Um amostrador integra um campo apenas de $(\mathbf{x}, t)$. `conditional` fixa os rótulos $c$ de um lote e transforma a rede no campo $(\mathbf{x}, t) \mapsto \mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t, c)$.

<!--en:da03adbc-->
## Treinamento e Amostragem

<!--en:d3627ede-->
### A Perda e o Custo

<!--en:675be86d-->
A perda é a da :numref:`sec_diffusion-gaussian-paths` com imagens no lugar de pontos. Sorteamos uma imagem limpa $\mathbf{x}_0$ em $[-1, 1]$ com seu rótulo, um instante $t$ uniforme em $[0, 1]$ e ruído $\boldsymbol{\epsilon}$, formando $\mathbf{x}_t = (1 - t)\, \mathbf{x}_0 + t\, \boldsymbol{\epsilon}$ no caminho linear. A saída da rede sofre regressão sobre a velocidade condicional $\boldsymbol{\epsilon} - \mathbf{x}_0$, com o erro quadrático mediado sobre os pixels. O único acréscimo é o dropout de rótulos, que `batch_fn` aplica a cada lote de 128 imagens.

<!--en:3a912870-->
`d2l.train_regression` da :numref:`sec_diffusion-denoising` executa o Adam nessa perda e retorna a rede treinada, uma média móvel de seus pesos e as perdas. Usamos uma taxa de aprendizado constante de $10^{-3}$ por 15 000 atualizações; :citet:`ho2020denoising` treinaram com $2 \cdot 10^{-4}$ por 800 000 atualizações, mais de cinquenta vezes mais.

<!--en:cc23ff34-->
O treinamento é a parte mais barata desta seção. Ele passa $15{,}000 \times 128
\approx 1.9$ milhão de imagens em passagem direta e passagem reversa pela rede. As amostras que geramos abaixo, algumas com mil passos cada, exigem cerca de 20 milhões de avaliações: três vezes e meia a aritmética do treinamento, contando uma passagem reversa como duas diretas. Gerar amostras de um modelo de difusão pode custar mais do que ensiná-lo a gerá-las, e boa parte do restante deste capítulo trata de reduzir esse custo. Em uma RTX 4090, a seção executa em menos de uma hora; em uma CPU, levaria muitas horas. Um leitor sem GPU pode avaliar 1000 amostras em vez de 5000 e comparar o resultado com o valor de referência para 1000 imagens, que calculamos abaixo.

<!--en:b3078e83-->
A perda por pixel, mediada em blocos de 100 atualizações, cai de cerca de 0.5 para cerca de 0.2, percorrendo quase todo o caminho nas primeiras mil atualizações. Ela se estabiliza bem acima de zero porque seu piso é a variância condicional do alvo de velocidade (:numref:`sec_diffusion-gaussian-paths`): para $t$ grande, muitas imagens limpas são compatíveis com uma mesma imagem ruidosa.

<!--en:04def3e0-->
### Amostras e Previsões

<!--en:5662be3d-->
Para amostrar, `d2l.make_pred` da :numref:`sec_diffusion-integration` transforma um campo em um preditor da imagem limpa e do ruído, e `d2l.ode_sample` integra a EDO de fluxo de probabilidade de $t = 1$ até $t = 0$, aqui com 50 passos de Euler. `generate` recebe o campo como argumento, `conditional` por padrão; a orientação passará outro. Ela gera $n$ imagens, a $i$-ésima da classe $i \bmod 10$, em blocos. Seu ruído inicial vem de uma semente, 0 salvo indicação em contrário, de modo que duas chamadas com a mesma semente diferem apenas no que mudamos entre elas.

<!--en:124974fe-->
Cada coluna contém quatro amostras de uma classe. A maioria é reconhecível como exemplar da classe solicitada, com formas, estampas e tons variados; algumas saem malformadas, e camisas, suéteres e casacos são difíceis de distinguir, assim como entre imagens reais.

<!--en:2edc7e6d-->
Um amostrador faz a mesma pergunta à rede em cada nível de ruído: qual imagem limpa está por trás desta? Para ver o que ela ainda consegue responder em cada nível, a primeira linha abaixo adiciona ruído a uma imagem de teste, uma bota de cano curto, em seis instantes no caminho linear. A segunda linha mostra a imagem limpa $\hat{\mathbf{x}}_0 = \mathbf{x}_t - t\, \mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}_t, t, c)$ que a rede implica em cada um deles, dado o rótulo. Podemos prever ambas as extremidades da segunda linha. Em $t = 0$, a entrada é a própria imagem. Em $t = 1$, é ruído puro, e uma rede treinada com erro quadrático prevê a média a posteriori (:numref:`sec_diffusion-denoising`) dado o que restou, o rótulo: a imagem média de treinamento da classe. As duas primeiras linhas impressas fornecem a distância quadrática média (raiz) por pixel de cada $\hat{\mathbf{x}}_0$ até a imagem e até essa média.

<!--en:b00d9f06-->
A terceira linha volta-se para o próprio amostrador. Ele parte de um novo ruído e executa os 50 passos de Euler de `euler50` rumo a uma bota de cano curto e, em $t = 1, 0.8, \ldots, 0.2$, registra a imagem limpa que a rede implica pelo caminho. A coluna $t = 0$ guarda a amostra finalizada, e a última linha impressa informa a distância de cada previsão até ela.

<!--en:ada20c17-->
Ambas as extremidades saem como previsto: em $t = 1$, a previsão fica a menos de 0.07 da bota de cano curto média e a mais de 0.4 da imagem. No meio do caminho, a rede enxerga melhor do que nossos olhos. Em $t = 0.6$, é difícil encontrar a bota no ruído, mas a previsão ainda preserva seu contorno e fica a menos de 0.2 dessa bota, contra mais de 0.4 da bota média. Os detalhes desaparecem primeiro e o contorno por último.

<!--en:0232c0a7-->
Um amostrador percorre os níveis na ordem inversa, e a terceira linha mostra o efeito dessa ordem. Em $t = 1$, a previsão é a bota média borrada, a uma distância de 0.3 a 0.4 da amostra em que se tornará. Já em $t = 0.6$, ela está a uma distância entre 0.12 e 0.14 dessa amostra e já apresenta seu contorno final, embora a imagem a partir da qual é calculada ainda tenha seis partes de ruído para quatro partes de bota. Os passos restantes refinam as bordas e acrescentam sombreamento e textura. Uma amostra define sua forma cedo e sua superfície tarde; o Exercício :exref:`ex_image-diffusion-guidance-interval` tira proveito disso.

<!--en:16751782-->
### A Média Móvel

<!--en:79b7a0c8-->
Amostramos a partir de `ema`, uma média móvel dos pesos, e não dos pesos da última atualização. Com uma taxa de aprendizado constante, os iterados do Adam não convergem para um ponto fixo: cada atualização carrega o ruído de seu minilote, de modo que os iterados vagam em uma nuvem em torno de uma boa região, e uma média de iterados recentes fica mais próxima do centro dela :cite:`Polyak.Juditsky.1992`. `d2l.EMA` da :numref:`sec_dcgan` mantém uma média móvel exponencial. Após cada atualização, ela desloca a média um pequeno passo em direção aos pesos atuais,

<!--en:7b84e9b9-->
de modo que os pesos de $n_{1/2}$ atualizações atrás pesam metade dos pesos atuais; $n_{1/2}$ é a *meia-vida*. Usamos $n_{1/2} = 1000$, o que fecha 0.07% da diferença a cada atualização. Artigos e bibliotecas especificam em seu lugar o *decaimento* $2^{-1/n_{1/2}}$, aqui 0.9993, de modo que convém saber converter entre os dois.

<!--en:cae34e39-->
A meia-vida precisa ser adequada à execução. Curta demais, a média retém o ruído dos últimos passos; longa demais, alcança pesos iniciais ainda distantes da boa região. :citet:`ho2020denoising` usam um decaimento de 0.9999, uma meia-vida de cerca de 7000 atualizações em uma execução de 800 000. O quanto a média ajuda é a primeira coisa que medimos assim que temos uma métrica.

<!--en:9492db63-->
## Medindo a Qualidade das Amostras

<!--en:d4afab61-->
### Distância de Fréchet em Características Aprendidas

<!--en:7f521943-->
Uma grade de quarenta amostras mostra se elas parecem plausíveis. Ela não diz se 5000 delas têm a variedade correta, se há bolsas demais e sandálias de menos, ou qual de dois modelos visualmente bons é superior. Para isso, precisamos de um número que compare a distribuição das amostras com a das imagens reais.

<!--en:ea00bf76-->
O espaço de pixels é inadequado para tal comparação: deslocar um tênis em dois pixels move a imagem para longe na distância euclidiana sem mudar o que ela mostra. Comparamos, portanto, imagens no espaço de características de um classificador, onde imagens de conteúdo semelhante ficam próximas. A *distância de Fréchet* (FD) de :citet:`Heusel.Ramsauer.Unterthiner.ea.2017` ajusta gaussianas $\mathcal{N}(\boldsymbol{\mu}_p, \boldsymbol{\Sigma}_p)$ e $\mathcal{N}(\boldsymbol{\mu}_q, \boldsymbol{\Sigma}_q)$ às características de imagens reais e geradas e reporta a distância de Wasserstein-2 ao quadrado entre elas, dada na :numref:`sec_dcgan`:

<!--en:21a52f9e-->
O primeiro termo cresce quando a amostra média difere da imagem real média, por exemplo quando uma classe é gerada com frequência excessiva; o segundo, quando a dispersão difere, por exemplo quando todos os casacos gerados se parecem. Ambos se anulam apenas se as duas gaussianas coincidirem.

<!--en:1fdd92fe-->
Pontuações publicadas, chamadas FID, usam as características de uma rede Inception treinada no ImageNet. Como na :numref:`sec_dcgan`, treinamos nossa própria rede em vez disso: `d2l.FeatureCNN` (:numref:`subsec_utils_feature_cnn`), um pequeno classificador convolucional com 128 características, treinado no Fashion-MNIST por 15 épocas com o canal em tons de cinza repetido três vezes. Como a rede de características é nossa, chamamos a pontuação de FD e nunca a comparamos com valores publicados. `fashion_feature_cnn` a treina, e `fd_features` calcula as características das imagens, 1000 por vez; a cabeça da rede atribui uma classe a cada imagem.

<!--en:97bde827-->
A rede de características classifica corretamente cerca de 93% das imagens de teste, de modo que suas características separam bem as classes. `fd_and_agreement` calcula a FD de um conjunto de amostras contra características de referência, juntamente com sua *concordância de classe*, a fração de amostras que a rede de características atribui à classe solicitada. Avaliamos 5000 amostras contra as primeiras 5000 imagens de teste.

<!--en:ee36f89d-->
As amostras obtêm uma FD de cerca de 0.8, e a rede de características atribui quase 90% delas à classe solicitada. Uma FD de 0.8 é boa? Esse número depende da rede de características e da quantidade de imagens e, isoladamente, não diz nada; a próxima subseção fornece uma escala.

<!--en:826428ab-->
### Um Valor de Referência para a Distância de Fréchet

<!--en:b9b4ebcb-->
Dois conjuntos de imagens reais também apresentam uma FD positiva. Suas médias e covariâncias amostrais diferem por acaso, e a estimativa por substituição da :eqref:`eq_diffusion-fd` tem viés positivo, sobretudo no termo do traço, de magnitude aproximadamente proporcional a $1/n$ para $n$ imagens por conjunto. Para ver o tamanho desse efeito, avaliamos cinco conjuntos disjuntos de imagens reais de treinamento contra as primeiras $n$ imagens de teste, o conjunto de referência das amostras, em $n = 1{,}000$ e em $n = 5{,}000$. Chamamos o resultado de *valor de referência* da FD naquele tamanho. Se o viés decai como $1/n$, o valor em 5000 imagens deve ser cerca de um quinto daquele em 1000. Ao lado dele, imprimimos a distância de Inception via kernel (KID) de :citet:`Binkowski.Sutherland.Arbel.ea.2018`, um estimador não viesado da discrepância média máxima ao quadrado com kernel cúbico sobre as mesmas características (:numref:`sec_dcgan`), cujo valor esperado para dois conjuntos de imagens reais é zero para qualquer $n$.

<!--en:cecc3788-->
A previsão se confirma: o valor de referência fica pouco abaixo de 0.9 em 1000 imagens e em cerca de 0.17 em 5000 imagens, cinco vezes menor. A KID não tem esse viés, mas é ruidosa: em 1000 imagens seus cinco valores se espalham por alguns centésimos de ambos os lados de zero, de modo que um único valor diz pouco, e em 5000 por alguns milésimos. Os artigos reportam a FD, por isso este capítulo faz o mesmo, corrigindo seu viés por comparação em vez de por fórmula.

<!--en:3a84d934-->
O restante do capítulo compara FDs apenas com o mesmo número de imagens e a mesma rede de características. Duas FDs de 5000 imagens que difiram por menos de cerca de 0.05, a dispersão dos cinco conjuntos reais, são tratadas como iguais; em 1000 imagens essa dispersão vai de 0.15 a 0.2. Seções posteriores imprimem o valor de referência ao lado de suas pontuações como o *piso*, a pontuação que um gerador perfeito alcançaria em média.

<!--en:3fba772a-->
Nossas amostras, em cerca de 0.8, ficam cerca de cinco vezes acima do valor de referência para 5000 imagens; a diferença corresponde ao erro do nosso modelo. Ainda assim, dois conjuntos de 1000 imagens reais atingem quase esse mesmo valor um contra o outro. Uma distância de Fréchet sem o número de imagens não tem significado.

<!--en:21555037-->
Com uma escala em mãos, podemos perguntar o quanto a média móvel ajuda e se um amostrador de mil passos supera cinquenta passos de Euler. O amostrador de mil passos é a cadeia ancestral da :numref:`sec_diffusion-integration`, executada no caminho com preservação de variância de :citet:`ho2020denoising`. Nossa rede foi treinada no caminho linear, mas isso não importa: `make_pred` encontra o instante no caminho da própria rede com a mesma razão sinal-ruído e reescala, de modo que qualquer rede treinada atende a qualquer caminho. A comparação é pareada: os três amostradores partem do mesmo ruído inicial, para que diferenças entre sorteios de ruído não interfiram, e repetimos o experimento para três sorteios.

<!--en:54aab2c8-->
Em três sementes compartilhadas de ruído inicial, geramos agora 5000 imagens a partir dos pesos EMA com `euler50`, dos pesos finais brutos `net` com `euler50` e dos pesos EMA com `ancestral1000`, comparando suas distâncias de Fréchet contra `f_test[:5000]`:

<!--en:942f7279-->
Nesta rede, os pesos da última atualização são piores do que sua média em todos os sorteios, por 0.4 a 0.6, enquanto a FD da média varia apenas alguns centésimos entre os sorteios. O quão piores depende de onde a última atualização calhou de parar em sua nuvem, e outra execução de treinamento pararia em outro ponto. Uma média sobre as últimas milhares de atualizações depende muito menos dessa sorte, razão pela qual amostramos a partir dela. A cadeia de mil passos pontua de 0.1 a 0.2 abaixo de cinquenta passos de Euler, novamente em todos os sorteios. Ela muda ao mesmo tempo o caminho, o amostrador e o número de passos, portanto mede a combinação, e não qualquer um dos três isoladamente. É um ganho modesto para vinte vezes mais avaliações e, daqui em diante, medimos com cinquenta passos de Euler.

<!--en:07cf17f8-->
## Orientação

<!--en:0dcbe776-->
### Regra de Bayes sobre Escores

<!--en:67bec9f5-->
Nossas amostras condicionais já pertencem às suas classes em quase 90% das vezes. Algumas não pertencem: camisas, suéteres e casacos mostraram-se difíceis de distinguir. O controle deslizante da introdução pede mais: um amostrador que siga o rótulo mais de perto do que a rede treinada o faz. Para entender de onde um amostrador assim poderia vir, vejamos o que um rótulo faz com um escore. A regra de Bayes no instante $t$ escreve-se $p_t(\mathbf{x} \mid c) = p_t(\mathbf{x})\, p_t(c \mid \mathbf{x})
/ p(c)$, em que $p_t(c \mid \mathbf{x})$ é a probabilidade de que uma imagem ruidosa $\mathbf{x}$ no instante $t$ tenha vindo de uma imagem limpa da classe $c$, e $p(c)$ desaparece no gradiente do logaritmo:

<!--en:ca5f46d7-->
O escore da classe é o escore de todos os dados mais o gradiente da log-probabilidade de um classificador. A *orientação por classificador* :cite:`Dhariwal.Nichol.2021` fornece o segundo termo por meio de um classificador separado $p_{\boldsymbol{\phi}}(c \mid \mathbf{x}, t)$ e o multiplica por uma *escala de orientação* $\gamma$:

<!--en:32135e85-->
Com $\gamma = 1$, isso é a regra de Bayes; :citet:`Dhariwal.Nichol.2021` descobriram que as amostras correspondiam muito melhor às suas classes com $\gamma > 1$. O classificador precisa ser treinado em imagens ruidosas, pois o amostrador avalia seu gradiente em $\mathbf{x}_t$, onde um classificador de imagens limpas fornece gradientes sem sentido. O apêndice analisa a regra em uma mistura unidimensional (:numref:`sec_mdl-ddim-guidance`); o Exercício :exref:`ex_image-diffusion-clean-classifier-guide` a executa em nossas imagens.

<!--en:22de41d2-->
### Orientação Livre de Classificador

<!--en:89b3fdea-->
A orientação por classificador exige uma segunda rede treinada em imagens ruidosas, com seus próprios erros. :citet:`Ho.Salimans.2022` leem a :eqref:`eq_diffusion-bayes-score` da direita para a esquerda em vez disso:

<!--en:b62c7d66-->
O gradiente do classificador é a diferença entre o escore condicional e o incondicional, e uma rede treinada com dropout de rótulos fornece ambos. Substituir seus dois escores $\mathbf{s}_c$ e $\mathbf{s}_\varnothing$ na :eqref:`eq_diffusion-classifier-guidance` resulta no escore guiado $\tilde{\mathbf{s}} = \mathbf{s}_\varnothing + \gamma(\mathbf{s}_c -
\mathbf{s}_\varnothing)$: orientação por classificador com o classificador implícito na própria rede.

<!--en:32b2b65f-->
Nossa rede prevê velocidades, não escores, mas em um ponto fixo $(\mathbf{x}, t)$ a velocidade é uma função afim do escore. No caminho linear, o dicionário da :numref:`sec_diffusion-gaussian-paths` fornece

<!--en:e4a1fedd-->
O termo $-\mathbf{x}/(1-t)$ não depende do rótulo, e os pesos $1 - \gamma$ e $\gamma$ somam um, de modo que ele atravessa a combinação inalterado, e a velocidade guiada é a mesma combinação das duas velocidades:

<!--en:c3eb457a-->
`cfg` calcula essa regra. Ela avalia a rede em um único lote duplicado, com as imagens uma vez acompanhadas de seus rótulos e uma vez com o rótulo nulo, de modo que uma amostra guiada custa duas avaliações por passo. Em $\gamma = 1$, a regra se reduz ao campo condicional, e `cfg` retorna `conditional(net, c)` sem a segunda metade do lote.

<!--en:6434549f-->
O argumento afim vale para todos os alvos do dicionário (Exercício :exref:`ex_image-diffusion-equivalent-guidance`). :citet:`Ho.Salimans.2022` escrevem a regra como $(1 + w)\, \mathbf{u}_c - w\, \mathbf{u}_\varnothing$, de modo que o $w$ deles equivale ao nosso $\gamma - 1$. A :numref:`fig_diffusion-guidance` ilustra a regra no exemplo recorrente: para $\gamma > 1$, a previsão guiada fica sobre a reta que passa pelas previsões incondicional e condicional, além da condicional.

<!--en:9d8b1dd2-->
![Orientação livre de classificador na mistura de três modas em um único nível de ruído. A partir de um ponto ruidoso $\mathbf{x}_t$, setas apontam para a média a posteriori $\hat{\mathbf{x}}_0^{\varnothing}$ de todos os dados, para a média a posteriori $\hat{\mathbf{x}}_0^{c}$ dada a moda superior e para a previsão guiada $\hat{\mathbf{x}}_0^{\varnothing} + \gamma(\hat{\mathbf{x}}_0^{c} - \hat{\mathbf{x}}_0^{\varnothing})$ em $\gamma = 2$, além de $\hat{\mathbf{x}}_0^{c}$. As curvas de nível mostram a densidade com ruído total e a densidade com ruído da moda superior.](../img/mdl-diffusion-guidance.svg)

<!--en:2677961d-->
Para ver o que $\gamma$ faz com as amostras, geramos 5000 amostras em cada uma de sete escalas a partir do mesmo ruído. A FD mede quão bem elas cobrem a distribuição de imagens reais; a concordância de classe mede quão bem elas seguem seus rótulos.

<!--en:a6f3d16a-->
Sem condicionamento de classe ($\gamma = 0$), a concordância de classe é de $10\%$ (nível do acaso) e a FD sobe para $2.7$–$2.8$, mais de três vezes a FD condicional em $\gamma = 1$ ($\approx 0.8$, com quase $90\%$ de concordância de classe). Para separar quanto do aumento da FD em $\gamma = 0$ decorre de proporções distorcidas de classes versus queda na qualidade das imagens dentro de cada classe, a próxima célula compara o termo da média $\|\boldsymbol{\mu}_p - \boldsymbol{\mu}_q\|^2$ da :eqref:`eq_diffusion-fd`, inspeciona o histograma de classes geradas e calcula a FD de 5000 imagens reais de treinamento reamostradas para reproduzir as proporções de classes de $\gamma = 0$.

<!--en:9db787f1-->
Embora o amostrador incondicional produza suéteres em excesso ($13\%$–$14\%$) e sandálias de menos ($6\%$–$7\%$), impor esse mesmo desbalanceamento de classes às imagens reais eleva a FD em apenas $0.2$–$0.3$ (de $0.19$ para $0.4$–$0.5$), respondendo por menos de um sexto da diferença de $1.9$ na FD entre $\gamma = 1$ e $\gamma = 0$. O restante da diferença surge porque o campo incondicional $\mathbf{u}_{\boldsymbol\theta}(\mathbf{x}_t, t, \varnothing)$, treinado em apenas $10\%$ dos minilotes sobre todas as dez classes simultaneamente, produz mais peças malformadas ou ambíguas. Como a :eqref:`eq_diffusion-cfg` pode ser reescrita como $\mathbf{u}_c + (\gamma - 1)(\mathbf{u}_c - \mathbf{u}_\varnothing)$, qualquer erro no baseline incondicional $\mathbf{u}_\varnothing$ entra nas amostras guiadas com peso $1 - \gamma$.

<!--en:547a8e94-->
Aumentar $\gamma$ acima de $1$ ilustra a contrapartida entre diversidade e tipicidade. Uma orientação moderada ($\gamma = 1.25$) eleva a concordância de classe em cerca de cinco pontos percentuais (para $93\%$–$94\%$) sem aumentar a FD além do ruído entre execuções. Para $\gamma \ge 1.5$, a concordância de classe ultrapassa $96\%$ (superando $99\%$ em $\gamma = 3$ e $4$, acima da acurácia do próprio classificador em imagens reais de teste), enquanto a FD sobe continuamente até $5.5$–$6$ conforme a diversidade intraclasse colapsa em protótipos canônicos de alto contraste:

<!--en:42aa12da-->
Na prática, sistemas de texto para imagem usam escalas fortes de orientação porque um usuário humano avalia imagens individuais quanto à aderência ao prompt e à nitidez visual, em vez de avaliar a covariância de um lote de 5000 amostras.

<!--en:776ca69c-->
### A Distribuição que um Amostrador Guiado Segue

<!--en:005395f5-->
Em $\gamma = 1$, o amostrador sorteia da classe e, em $\gamma = 0$, de todas as imagens; em qualquer outra escala, a regra da :eqref:`eq_diffusion-cfg` nunca foi deduzida a partir de uma distribuição. Ainda assim, procuremos uma. O escore guiado $\nabla \log p_t(\mathbf{x}) + \gamma\, \nabla \log p_t(c \mid \mathbf{x})$ é o gradiente do logaritmo da densidade *inclinada*

<!--en:cc8fa6e1-->
Para $\gamma > 1$, a probabilidade do classificador é elevada a uma potência, deslocando massa para as imagens sobre as quais o classificador tem maior certeza; de forma equivalente, parte da densidade incondicional é dividida, afastando as amostras de regiões que a classe compartilha com as demais.

<!--en:1a3ce173-->
Qual é o tamanho desse efeito? O menor caso possível responde em forma fechada. Suponha que as imagens da classe $c$ sigam $\mathcal{N}(\boldsymbol{\mu}_c, s^2\mathbf{I})$, e represente de forma simplificada todas as imagens juntas por uma gaussiana mais larga $\mathcal{N}(\mathbf{0}, S^2\mathbf{I})$, com $S^2 > s^2$. Essa é a suposição mais forte da seção, já que uma mistura de dez classes não é gaussiana; é também a que torna exata cada resposta. O logaritmo de uma gaussiana é uma forma quadrática, de modo que a inclinação das imagens limpas, $\gamma \log p(\mathbf{x} \mid c) + (1 - \gamma) \log
p(\mathbf{x})$ a menos de uma constante, é novamente o logaritmo de uma gaussiana. Agrupar seus termos quadrático e linear fornece a variância inversa $1/v$ e a média,

<!--en:2cdbfb4e-->
A variância inversa da classe é contada $\gamma$ vezes e a de todas as imagens é subtraída $\gamma - 1$ vezes. Para $\gamma > 1$, o resultado excede $1/s^2$ em $(\gamma - 1)(1/s^2 - 1/S^2) > 0$, e o fator diante de $\boldsymbol{\mu}_c$ excede um: a orientação estreita a classe e a afasta da média de todas as imagens. Em uma dimensão, com $\mu_c = 1$, $s = 0.5$ e $S^2 = 2$, a escala $\gamma = 4$ reduz o desvio padrão da classe de 0.5 para 0.26 e desloca sua média de 1 para 1.10. Essa é a troca de variedade por tipicidade, expressa em uma fórmula.

<!--en:0fe954d4-->
O amostrador guiado ao menos termina nessa gaussiana mais estreita? Não, e a diferença é grande. Em uma dimensão, a velocidade guiada desse exemplo é afim em $x$ para todo $t$, de modo que a EDO de fluxo de probabilidade leva uma gaussiana em outra gaussiana, e sua média e variância podem ser integradas exatamente. Verifica-se que o amostrador ultrapassa a própria inclinação: iniciado em ruído puro com $\gamma = 4$, ele termina com média 1.23 e desvio padrão 0.02, uma classe encolhida mais de vinte vezes, para menos de um décimo da largura da gaussiana inclinada.

<!--en:01b6eb13-->
A inclinação em $t = 0$ não é a distribuição que o amostrador segue, porque as densidades inclinadas em $t > 0$ não são as versões com ruído dela, nem de nenhuma outra distribuição limpa. Uma densidade obtida somando ruído gaussiano de variância $\sigma_t^2$ não pode curvar-se mais abruptamente do que o próprio ruído: nenhum autovalor de $-\nabla^2 \log p_t$ excede $1/\sigma_t^2$ (a :numref:`sec_mdl-denoising-score-matching` apresenta a demonstração). No caminho linear, $\sigma_t = t$, e as duas gaussianas permanecem gaussianas, com variâncias $(1 - t)^2 s^2 + t^2$ e $(1 - t)^2 S^2 + t^2$. O mesmo cálculo feito em $t = 0$ mostra que a inclinação viola esse limite perto de $t = 1$ sempre que $\gamma > S^2/(S^2 - s^2)$, que vale $8/7$ em nosso exemplo. Em $\gamma = 1.5$, isso ocorre para todo $t$ acima de 0.47 e, em $\gamma = 4$, para todo $t$ acima de 0.24 (Exercício :exref:`ex_image-diffusion-gaussian-guidance`). Durante grande parte do caminho, o amostrador guiado segue campos que puxam com mais força do que qualquer distribuição com ruído poderia puxar, e esse puxão se acumula de passo em passo. O apêndice encontra o mesmo fenômeno para duas classes em uma dimensão (:numref:`sec_mdl-ddim-guidance`).

<!--en:c4e169c6-->
Como o problema reside no alto ruído, :citet:`Kynkaanniemi.Aittala.Karras.ea.2024` desligam a orientação ali e guiam apenas em uma faixa intermediária de níveis de ruído, preservando a maior parte do ganho em concordância com menor perda de variedade; o Exercício :exref:`ex_image-diffusion-guidance-interval` testa isso em nosso modelo. :citet:`Karras.Aittala.Kynkaanniemi.ea.2024` mudam a base em vez disso: substituem a previsão incondicional por uma versão menor ou menos treinada do modelo condicional, cujos erros se assemelham aos do modelo guiado, de modo que extrapolar a partir dela remove erros em vez de variedade.

<!--en:6c1f8028-->
Tudo isso é caro. Cada amostra guiada acima custou cem avaliações da rede, cinquenta passos de um lote duplicado, e a cadeia de mil passos foi apenas ligeiramente superior a cinquenta passos. Quão poucas avaliações bastam é a questão da :numref:`sec_diffusion-samplers`.

<!--en:30ac03ff-->
## Resumo

<!--en:50d58468-->
Uma U-Net de remoção de ruído combina camadas de gargalo em baixa resolução, que capturam o contexto global com a maior parte dos parâmetros e uma fração da aritmética, com conexões de atalho em resolução total que preservam bordas espaciais nítidas, injetando embeddings de tempo e de classe em cada bloco residual. Amostrar a partir de uma média móvel exponencial (EMA) dos pesos reduz substancialmente a distância de Fréchet em comparação com o uso do último iterado do Adam, enquanto a própria distância de Fréchet carrega um viés positivo $O(1/n)$ em amostra finita e deve sempre ser lida em relação ao piso de referência entre conjuntos reais disjuntos de mesmo tamanho $n$. Por fim, o dropout aleatório de rótulos treina campos condicionais e incondicionais dentro de uma única rede para que a orientação livre de classificador $\tilde{\mathbf{u}} = \mathbf{u}_\varnothing + \gamma(\mathbf{u}_c - \mathbf{u}_\varnothing)$ possa direcionar a geração: escalas moderadas ($\gamma \approx 1.25$) elevam a concordância de classe sem prejudicar a FD, ao passo que escalas maiores ($\gamma > 1.5$) trocam diversidade amostral por tipicidade porque escores inclinados em alto ruído contraem a variância de forma mais acentuada do que qualquer densidade convoluída com gaussiana.

<!--en:2294243a-->
## Exercícios

<!--en:09f1c585-->
1. **Regras equivalentes de orientação.** Suponha que as duas velocidades da rede sejam exatas, de modo que, pelo dicionário da :numref:`sec_diffusion-gaussian-paths`, sejam funções afins dos escores $\nabla \log p_t(\mathbf{x} \mid c)$ e $\nabla \log p_t(\mathbf{x})$, e que o classificador seja a distribuição a posteriori exata de classe $p_t(c \mid \mathbf{x})$ das imagens ruidosas.
    1. Mostre que a orientação por classificador :eqref:`eq_diffusion-classifier-guidance` na escala $\gamma$ e a orientação livre de classificador :eqref:`eq_diffusion-cfg` no mesmo $\gamma$ produzem a mesma velocidade guiada.
    1. Todo alvo do dicionário (o ruído, a imagem limpa, o escore, $\mathbf{v}$ e a velocidade) é, em um $(\mathbf{x}, t)$ fixo, uma função afim $a(\mathbf{x}, t) + b(t)\, \hat{\mathbf{x}}_0$ da média a posteriori $\hat{\mathbf{x}}_0$. Mostre que aplicar a regra a qualquer um dos alvos e converter produz a mesma previsão guiada que aplicá-la a qualquer outro. Qual propriedade dos pesos $1 - \gamma$ e $\gamma$ o argumento utiliza?
    1. A regra continuaria sendo a mesma para todos os alvos se uma rede previsse $\hat{\mathbf{x}}_0$ truncado ao intervalo $[-1, 1]$?
   :exlabel:`ex_image-diffusion-equivalent-guidance`

<!--en:a99b47e4-->
1. [code] **Um classificador limpo como guia.** ● A orientação por classificador exige um classificador de imagens ruidosas, mas também é possível direcionar com um classificador de imagens limpas aplicado à estimativa de imagem limpa fornecida pela rede.
    1. Informe a acurácia da rede de características `cnn` em imagens de teste corrompidas até $\mathbf{x}_t$ em $t \in \{0.25, 0.5, 0.75\}$ do caminho linear. Como essas acurácias explicam por que o texto exige um classificador treinado em imagens ruidosas?
    1. Use em seu lugar a média a posteriori $\hat{\mathbf{x}}_0(\mathbf{x}_t)$ da previsão incondicional (`cfg(ema, c, 0.0)`) como entrada do classificador e some $\gamma\, \nabla_{\mathbf{x}_t} \log p_{\textrm{cnn}}(c \mid \hat{\mathbf{x}}_0(\mathbf{x}_t))$ ao escore incondicional, convertido em velocidade pelo dicionário. Gere 1000 imagens em $\gamma \in \{1, 3, 10\}$ com 50 passos de Euler.
    1. Avalie as amostras com `fd_and_agreement`. A concordância de classe passa agora a ser medida pela mesma rede que direcionou o amostrador. Treine uma segunda `d2l.FeatureCNN` com outra semente e avalie as amostras com ela também. O que essa comparação revela sobre usar um mesmo classificador tanto para guiar quanto para avaliar?
   :exlabel:`ex_image-diffusion-clean-classifier-guide`

<!--en:5d8c457d-->
1. [code] **Orientação em um intervalo limitado.** :citet:`Kynkaanniemi.Aittala.Karras.ea.2024` aplicam orientação apenas dentro de um intervalo de níveis de ruído e usam $\gamma = 1$ fora dele. Eles medem o nível de ruído por $\bar\sigma_t = \sigma_t / \alpha_t$ e encontraram $0.28 < \bar\sigma_t \leq 2.9$ como a melhor faixa para um de seus modelos no ImageNet.
    1. Encontre os instantes $t$ do caminho linear nos quais $\bar\sigma_t$ vale $0.28$ e $2.9$.
    1. Escreva uma versão de `cfg` que aplique a escala $\gamma$ apenas para $t$ em um intervalo dado. Em $\gamma = 4$, calcule a FD e a concordância de classe de 5000 amostras para orientação no intervalo de alto ruído, no intervalo intermediário e no intervalo de baixo ruído, comparando com orientação em todos os passos e com $\gamma = 1$.
    1. Qual intervalo responde pela maior parte do ganho em concordância, e qual responde pela maior parte do aumento na FD? Relacione a resposta ao instante em que uma amostra se compromete com sua classe, no Exercício :exref:`ex_gaussian-paths-commitment-time` da :numref:`sec_diffusion-integration`, e à terceira linha da faixa de previsões nesta seção. O Exercício :exref:`ex_mdl-score-matching-diffusion-flow-guidance-levels` da :numref:`sec_mdl-score-matching-diffusion-flow` faz a mesma pergunta para duas classes em uma dimensão.
   :exlabel:`ex_image-diffusion-guidance-interval`

<!--en:b2ffc7b5-->
1. [code] **Conexões de atalho.** Escreva uma variante de `UNet` sem suas duas conexões de atalho, na qual `up1` e `up0` recebam apenas as características sobreamostradas, de modo que suas larguras de entrada diminuam para `2 * ch` e `ch`.
    1. Antes de treinar, preveja em quais instantes $t$ as conexões de atalho mais importam e em quais elas quase não fazem diferença.
    1. Treine ambas as redes por 5000 atualizações. Para 1000 imagens de teste, calcule o erro quadrático da imagem limpa implícita pela velocidade de cada rede, $\hat{\mathbf{x}}_0 = \mathbf{x}_t - t\, \hat{\mathbf{u}}$, em $t \in \{0.1, 0.3, 0.5, 0.7, 0.9\}$, e trace ambas as curvas.
    1. Compare a FD de 5000 amostras de cada rede. A curva de erro do item (b) prevê essa diferença?
   :exlabel:`ex_image-diffusion-skip-connections`

<!--en:556a8987-->
1. [code] **Limiarização da imagem prevista.** ● A velocidade guiada implica uma imagem limpa $\hat{\mathbf{x}}_0 = \mathbf{x}_t - t\, \tilde{\mathbf{u}}$ no caminho linear. :citet:`saharia2022photorealistic` atribuem as amostras saturadas de grandes escalas de orientação a previsões $\hat{\mathbf{x}}_0$ fora da faixa dos dados.
    1. Para $\gamma \in \{1, 4, 16\}$, registre a cada passo de Euler a fração de pixels de $\hat{\mathbf{x}}_0$ fora de $[-1, 1]$ e trace-a em função de $t$. Em que parte do caminho a previsão sai da faixa, e como $\gamma$ altera isso?
    1. A *limiarização estática* trunca $\hat{\mathbf{x}}_0$ a $[-1, 1]$ antes do passo; a *limiarização dinâmica* define, para cada imagem, $m$ como o maior valor entre $1$ e o percentil 99.5 (isto é, 99 e meio por cento) de $|\hat{\mathbf{x}}_0|$, trunca a $[-m, m]$ e divide por $m$. Reescreva o passo de Euler para formar a velocidade a partir de um $\hat{\mathbf{x}}_0$ limiarizado e implemente ambos os métodos.
    1. Defina a *saturação* de um conjunto de imagens como a fração de seus pixels iguais a $1$ após o truncamento. Compare a saturação, a FD e a concordância de classe dos três amostradores em $\gamma \in \{4, 8, 16\}$.
   :exlabel:`ex_image-diffusion-thresholding`

<!--en:0281106a-->
1. **Orientação em classes gaussianas.** ● Considere as classes gaussianas desta seção: a classe $c$ distribuída como $\mathcal{N}(\boldsymbol{\mu}_c, s^2 \mathbf{I})$ e todas as imagens como $\mathcal{N}(\mathbf{0}, S^2 \mathbf{I})$ com $S^2 > s^2$, acrescidas de ruído no caminho linear.
    1. Deduza a variância inversa e a média da gaussiana inclinada em $t = 0$ apresentadas no texto. Em seguida, mostre que em todo $t$ o escore guiado $\gamma \nabla \log p_t(\mathbf{x} \mid c) + (1 - \gamma) \nabla \log p_t(\mathbf{x})$ é o escore de uma gaussiana, encontre sua variância e mostre que ela cai abaixo de $t^2$ perto de $t = 1$ exatamente quando $\gamma > S^2/(S^2 - s^2)$.
    1. Em uma dimensão, com $\mu_c = 1$, $s^2 = 0.25$ e $S^2 = 2$, a velocidade guiada é afim em $x$ para todo $t$. Escreva as EDOs para a média e a variância, integre-as a partir de $\mathcal{N}(0, 1)$ em $t = 0.999$ até $t = 0$ para $\gamma \in \{1, 2, 4\}$ e verifique o ponto final citado no texto em $\gamma = 4$ (média 1.23, desvio padrão 0.02). Compare cada ponto final com a gaussiana inclinada em $t = 0$ e explique a diferença usando o limite do texto.
    1. O truque de truncamento do Exercício :exref:`ex_conditional-biggan-s-truncation-trick` da :numref:`sec_gan_conditional`, aplicado ao gerador $\boldsymbol{\mu}_c + s \mathbf{z}$, e a amostragem de $p(\mathbf{x} \mid c)^{1/T}$ a uma temperatura $T < 1$ também estreitam a classe. Qual dos três métodos desloca também a média da classe, e por quê?
   :exlabel:`ex_image-diffusion-gaussian-guidance`

<!--en:9040a6a3-->
[Discussões](https://d2l.discourse.group/t/36822)

<!--en:9e3bef89-->
Arquiteturas de Difusão de Imagens, Avaliação e Orientação<br>**U-Net multiescala · condicionamento de tempo e classe · pesos EMA · distância de Fréchet e piso de 1/n · orientação livre de classificador (CFG)**

<!--en:25e570af-->
::: {.slide title="Escalando a Difusão do Plano 2D para Imagens 784-D"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:22e08607-->
- **1. U-Net multirresolução:** campo receptivo global de $28 \times 28$ em alto ruído ($t \to 1$) e conexões de atalho em resolução total em baixo ruído ($t \to 0$).

<!--en:7427e074-->
- **2. EMA dos pesos e dropout de rótulos:** a EMA amortece o ruído do SGD em minilotes; $10\%$ de dropout aleatório de rótulos treinam campos condicionais e incondicionais em uma única rede.

<!--en:1c29789e-->
- **3. FD calibrada e orientação livre de classificador (CFG):** compare $5{,}000$ amostras contra o piso real-vs.-real de $1/n$ e extrapole de $\mathbf{u}_\varnothing$ para $\mathbf{u}_c$ na escala $\gamma$.

<!--en:36c69910-->
::: {.slide title="A U-Net de Remoção de Ruído Condicionada em Tempo e Classe"}

<!--en:09abd9eb-->
[Backbone Multirresolução]{.kicker}

<!--en:86b2dd18-->
Uma pilha de convoluções $3 \times 3$ em resolução total precisaria de $14$ camadas apenas para que o campo receptivo de um pixel cobrisse $28$ pixels. A **U-Net** (Ronneberger et al., 2015; Ho et al., 2020) combina contexto global de baixa resolução com conexões espaciais finas de atalho:

<!--en:bb4570c4-->
- **Hierarquia codificador–decodificador:** duas convoluções de stride 2 reduzem a resolução pela metade duas vezes ($28 \times 28 \to 14 \times 14 \to 7 \times 7$) enquanto dobram os canais ($64 \to 128$), de modo que um kernel de $3 \times 3$ no gargalo enxerga a maior parte da imagem.

<!--en:38d191d7-->
- **Conexões de atalho em resolução total:** concatenar mapas de características do codificador aos estágios do decodificador preserva bordas nítidas que o gargalo de $7 \times 7$ borraria.

<!--en:55215043-->
- **Condicionamento por bloco (`UNetBlock`):** GroupNorm (8 grupos, evitando misturar diferentes níveis de ruído no lote) + SiLU + convolução de $3 \times 3$, somando uma projeção linear do embedding de tempo mais rótulo como viés por canal.

<!--en:98d1d8d2-->
::: {.slide title="Onde Vivem os Parâmetros vs. Onde os FLOPs São Gastos" layout="tight"}

<!--en:4c8ebbdd-->
[Perfil de Sistema da U-Net]{.kicker}

<!--en:10657333-->
- **A baixa resolução concentra a capacidade:** os estágios de $14 \times 14$ e $7 \times 7$ detêm **$80\%$ dos $1.20\text{M}$ parâmetros** ($38\%$ no gargalo de $7 \times 7$ para apenas $8\%$ do custo computacional).

<!--en:0fe553bc-->
- **A resolução total domina a aritmética:** os blocos de $28 \times 28$ detêm $18\%$ dos pesos, mas consomem **$57\%$ dos $266\text{M}$ MACs** (cerca de $15\times$ mais computação por peso do que em $7 \times 7$).

<!--en:5df76a3a-->
::: {.slide title="Onde Vivem os Parâmetros vs. Onde os FLOPs São Gastos (Código)" layout="tight"}

<!--en:4c8ebbdd-2-->
[Perfil de Sistema da U-Net]{.kicker}

<!--en:98dd7f3c-->
::: {.slide title="Condicionamento Conjunto via Dropout Aleatório de Rótulos"}

<!--en:0c4b2635-->
[Uma Rede, Dois Campos Vetoriais]{.kicker}

<!--en:25d3f0c2-->
- **Token de rótulo nulo ($\varnothing = 10$):** em cada minilote de $128$ imagens, $10\%$ dos rótulos de classe são substituídos aleatoriamente por $\varnothing = 10$, a linha 11 de uma tabela de embeddings de rótulos de $11 \times$ `emb_dim`.

<!--en:f9592cff-->
- **Representação compartilhada:** uma única U-Net aprende tanto a velocidade condicional à classe $\mathbf{u}_{\boldsymbol\theta}(\mathbf{x}_t, t, c)$ ($90\%$) quanto a velocidade incondicional $\mathbf{u}_{\boldsymbol\theta}(\mathbf{x}_t, t, \varnothing)$ ($10\%$) sem sobrecarga de parâmetros.

<!--en:6b50668d-->
::: {.slide title="Custo de Treinamento vs. Custo de Amostragem em Difusão de Imagens"}

<!--en:7d5862c2-->
[Dinâmica de Treinamento e Orçamento Computacional]{.kicker}

<!--en:fe621354-->
Treina-se a U-Net de $1.2\text{M}$ parâmetros com o Adam ($\text{lr} = 10^{-3}$, tamanho de lote $128$, meia-vida da EMA de $1{,}000$) por $15{,}000$ atualizações:

<!--en:7e73cb0f-->
- **Convergência rápida para o piso de velocidade:** o MSE de velocidade por pixel cai de $\approx 0.50$ para $\approx 0.20$ nos primeiros $1{,}000$ passos e estabiliza no piso de variância condicional.

<!--en:24926406-->
- **Por que amostrar pode custar mais que treinar:** $15{,}000$ atualizações processam $1.92\text{M}$ imagens de treinamento ($\approx 5.8\text{M}$ passagens equivalentes diretas), enquanto gerar as baterias de avaliação de $5{,}000$ imagens nesta seção exige **$\approx 20\text{M}$ avaliações da U-Net** ($3.5\times$ a aritmética do treinamento).

<!--en:25db1b55-->
::: {.slide title="Geração de Vestuário Condicionada por Classe em 50 Passos"}

<!--en:9f10895f-->
[Amostras da EDO por Euler]{.kicker}

<!--en:bf08903e-->
Integrar o campo de velocidade da U-Net com EMA usando $50$ passos de Euler (`ode_sample` no caminho linear) gera $40$ peças de vestuário condicionadas por classe (uma classe por coluna):

<!--en:70b9faee-->
::: {.slide title="Trajetória do Grosso ao Fino: Forma Cedo, Detalhe Tarde"}

<!--en:8ab5eb2b-->
[Inspecionando a Imagem Limpa Implícita ao Longo do Tempo]{.kicker}

<!--en:365fdf67-->
A velocidade implica uma média a posteriori de imagem limpa $\hat{\mathbf{x}}_0(\mathbf{x}_t) = \mathbf{x}_t - t\,\mathbf{u}_{\boldsymbol\theta}(\mathbf{x}_t, t, c)$; a adição direta de ruído (linhas 1–2) vs. uma trajetória reversa de 50 passos (linha 3) mostra quando a estrutura se forma:

<!--en:cb3268f5-->
- **Em ruído puro ($t = 1.0$):** conhecendo apenas o rótulo *“Ankle boot”*, a previsão ótima em MSE $\hat{\mathbf{x}}_0$ é a bota média borrada da classe ($\textrm{RMS} = 0.07$ até a média da classe).

<!--en:e64aeea2-->
- **O contorno se define até $t = 0.6$:** mesmo quando o estado $\mathbf{x}_{0.6}$ tem $60\%$ de ruído gaussiano, $\hat{\mathbf{x}}_0$ já fixou a silhueta da amostra final ($\textrm{RMS} \le 0.14$ até a amostra finalizada em $t = 0$).

<!--en:f8ee7c61-->
- **Passos finais ($t < 0.4$):** refinam bordas de alta frequência, sombreamento e textura.

<!--en:5de347cc-->
::: {.slide title="Média Móvel Exponencial (EMA) dos Pesos do Modelo"}

<!--en:98c991a7-->
[Estabilizando Iterados de Gradiente Estocástico]{.kicker}

<!--en:e5f7e7a0-->
- **Parametrização por meia-vida ($n_{1/2} = 1{,}000$):** pesos de $1{,}000$ atualizações atrás têm metade do peso do iterado atual ($\beta_{\textrm{EMA}} \approx 0.9993$), amortecendo oscilações aleatórias de $(t, \boldsymbol\epsilon)$ nos minilotes.

<!--en:18509400-->
- **Dimensionando $n_{1/2}$ conforme o orçamento:** curta demais retém o ruído do SGD; longa demais arrasta pesos iniciais ainda subajustados.

<!--en:31317eb0-->
::: {.slide title="Avaliando Distribuições de Amostras: Distância de Fréchet"}

<!--en:41fe8f78-->
[Distância de Wasserstein-2 em Características de Classificador]{.kicker}

<!--en:2fbbd520-->
A distância euclidiana no espaço de pixels não mede qualidade perceptual (deslocar um tênis em 2 pixels produz um enorme erro $L_2$). A **distância de Fréchet (FD)** (Heusel et al., 2017) ajusta gaussianas $\mathcal{N}(\boldsymbol\mu_p, \boldsymbol\Sigma_p)$ e $\mathcal{N}(\boldsymbol\mu_q, \boldsymbol\Sigma_q)$ a características $128$-D extraídos por um classificador de domínio (`FeatureCNN`, cerca de $93\%$ de acurácia de teste):

<!--en:75b2886b-->
::: {.slide title="Calibrando a FD: O Piso de Amostra Finita de 1/n" layout="tight"}

<!--en:3d3b2cd3-->
[Por Que Valores Brutos de FD Exigem uma Escala de Referência]{.kicker}

<!--en:041cac57-->
- **Por que conjuntos reais disjuntos pontuam $> 0$:** covariâncias amostrais flutuam por $O(1/\sqrt{n})$, criando um viés positivo $+O(1/n)$ através de $(\boldsymbol\Sigma_p^{1/2}\boldsymbol\Sigma_q\boldsymbol\Sigma_p^{1/2})^{1/2}$.

<!--en:32be8d4e-->
- **Duas regras de ouro:** (1) nunca compare FD entre tamanhos de amostra $n$ diferentes (o piso real cai $5\times$, de $0.87$ em $n = 1{,}000$ para $0.17$ em $n = 5{,}000$); (2) ignore diferenças menores que o piso de ruído entre sementes ($\pm 0.05$ em $n = 5{,}000$).

<!--en:e3c3ff6f-->
::: {.slide title="Calibrando a FD: O Piso de Amostra Finita de 1/n (Código)" layout="tight"}

<!--en:3d3b2cd3-2-->
[Por Que Valores Brutos de FD Exigem uma Escala de Referência]{.kicker}

<!--en:06e62637-->
::: {.slide title="Ablação Pareada: Pesos EMA vs. Cadeia de 1000 Passos"}

<!--en:998be979-->
[Medindo EMA e Número de Passos com Ruído Compartilhado]{.kicker}

<!--en:233c1a32-->
Em três sorteios compartilhados de $5{,}000$ tensores de ruído: 50 passos de Euler nos pesos EMA (`ema`) e no iterado final bruto (`net`), e 1000 passos ancestrais VP (via `make_pred`):

<!--en:1b1b39f0-->
- **A EMA proporciona um ganho expressivo de $\approx +0.5$ na FD:** em todos os sorteios, os pesos finais brutos marcam $\approx 1.3$–$1.5$ vs. $\approx 0.8$ para a EMA, enquanto a EMA varia apenas $\pm 0.02$ entre sementes de ruído.

<!--en:5cb91fc9-->
- **A cadeia ancestral de 1000 passos ganha $\approx 0.15$ na FD:** atinge $\approx 0.65$ de FD a **$20\times$ o custo computacional** de 50 passos de Euler (motivando os solucionadores rápidos de ordem superior da §{sec_diffusion-samplers}).

<!--en:f51c25ee-->
::: {.slide title="Regra de Bayes sobre Escores e Orientação por Classificador"}

<!--en:1d6f8365-->
[Direcionando a Geração para uma Classe]{.kicker}

<!--en:e2747968-->
Como empurrar amostras com mais força para a classe $c$ do que a distribuição condicional padrão $p_t(\mathbf{x} \mid c)$? Escrevendo a regra de Bayes no nível de ruído $t$, $p_t(\mathbf{x} \mid c) = p_t(\mathbf{x})\,p_t(c \mid \mathbf{x}) / p(c)$, e aplicando $\nabla_{\mathbf{x}} \log(\cdot)$, elimina-se a distribuição a priori $p(c)$:

<!--en:1a255709-->
- **Orientação por classificador (Dhariwal e Nichol, 2021):** amplifica o gradiente da log-verossimilhança de um classificador externo sensível ao ruído $p_{\boldsymbol\phi}(c \mid \mathbf{x}, t)$ por uma **escala de orientação** $\gamma \ge 0$:
  $$\tilde{\mathbf{s}}(\mathbf{x}, t, c) = \nabla_{\mathbf{x}} \log p_t(\mathbf{x}) + \gamma\,\nabla_{\mathbf{x}} \log p_{\boldsymbol\phi}(c \mid \mathbf{x}, t)$$

<!--en:63c46422-->
- **Desvantagem da orientação por classificador externo:** exige treinar um classificador separado condicionado em ruído $p_{\boldsymbol\phi}(c \mid \mathbf{x}_t, t)$ em todo $t \in [0, 1]$, e subir $\nabla_{\mathbf{x}} \log p_{\boldsymbol\phi}$ pode explorar direções adversários do classificador.

<!--en:4d6090d8-->
::: {.slide title="Orientação Livre de Classificador (CFG): Direcionamento Implícito"}

<!--en:bc98af52-->
[Eliminando o Classificador Externo]{.kicker}

<!--en:d5b0bfed-->
- **Gradiente implícito do classificador de Bayes (Ho e Salimans, 2022):** inverte a regra de Bayes de modo que $\nabla_{\mathbf{x}}\log p_t(c \mid \mathbf{x}) = \mathbf{s}_c(\mathbf{x}, t) - \mathbf{s}_\varnothing(\mathbf{x}, t)$.

<!--en:e3a4437b-->
- **Invariância universal no dicionário:** como $(1 - \gamma) + \gamma = 1$, exatamente a mesma extrapolação linear se aplica de forma idêntica às previsões de $\hat{\mathbf{x}}_0$, $\hat{\boldsymbol\epsilon}$, $\hat{\mathbf{v}}$, escore e velocidade.

<!--en:4726b46f-->
::: {.slide title="Geometria e Implementação em Lote da CFG"}

<!--en:ae0c2513-->
[Extrapolando Além da Média Condicional]{.kicker}

<!--en:0cb15296-->
Para $\gamma > 1$, $\hat{\mathbf{x}}_0^\gamma = \hat{\mathbf{x}}_0^\varnothing + \gamma(\hat{\mathbf{x}}_0^c - \hat{\mathbf{x}}_0^\varnothing)$ extrapola além da média a posteriori da classe:

<!--en:bf8f983a-->
- **Lote duplicado por passo:** para $\gamma \neq 1$, `cfg` concatena $[\mathbf{x}, \mathbf{x}]$ com rótulos $[c, \varnothing]$, dobrando o custo computacional por passo ($100$ passagens pela U-Net para $50$ passos de Euler).

<!--en:175d3d29-->
::: {.slide title="A Contrapartida da Orientação: Diversidade vs. Tipicidade"}

<!--en:960e6173-->
[5000 Amostras por Escala de Orientação γ, Ruído Compartilhado]{.kicker}

<!--en:31495441-->
A orientação troca cobertura (FD) por aderência à classe:

<!--en:d678f042-->
- **$\gamma = 0$:** concordância no nível do acaso (10%), FD próxima de $2.7$.

<!--en:1f1e380d-->
- **$\gamma \approx 1$:** menor FD (cerca de $0.8$); concordância próxima de $90\%$, perto dos $93\%$ da rede de características em imagens reais de teste.

<!--en:96589553-->
- **$\gamma \ge 3$:** concordância acima de $99\%$, mas a FD sobe para $4$–$6$ conforme as amostras colapsam em protótipos da classe.

<!--en:084d5e4a-->
::: {.slide title="Visualizando Incondicional (γ = 0) vs. Guiado (γ = 4)" layout="tight"}

<!--en:41a539e2-->
[Protótipos Canônicos vs. Amostras Ambíguas]{.kicker}

<!--en:96ef21b9-->
Os mesmos $40$ ruídos iniciais em $\gamma = 0$ (esquerda) e $\gamma = 4$ (direita) mostram por que frequentemente se prefere $\gamma$ alto apesar de sua FD pior:

<!--en:b5cc4ca2-->
::: {.slide title="Diagnosticando a Degradação da FD Incondicional (γ = 0)" layout="code"}

<!--en:f267ca21-->
[Desbalanceamento de Classes vs. Qualidade Intraclasse das Amostras]{.kicker}

<!--en:6ba71050-->
Por que a FD incondicional ($\gamma = 0$, $\mathrm{FD} \approx 2.75$) é mais de três vezes maior do que a FD condicional ($\gamma = 1$, $\mathrm{FD} \approx 0.82$)? Testa-se se proporções distorcidas de classes explicam a diferença:

<!--en:c773f584-->
- **O desbalanceamento de classes explica menos de um sexto da diferença:** embora $\gamma = 0$ produza suéteres demais ($13\%$–$14\%$) e sandálias de menos ($6\%$–$7\%$), reamostrar $5{,}000$ imagens reais segundo esse exato histograma distorcido eleva a FD real em apenas $0.2$–$0.3$ (de $0.19$ para $0.4$–$0.5$).

<!--en:4d2c2f69-->
- **A causa real (mais de cinco sextos da diferença):** treinado em apenas $10\%$ dos minilotes sem dicas de classe, $\mathbf{u}_{\boldsymbol\theta}(\mathbf{x}_t, t, \varnothing)$ produz peças mais ambíguas e misturadas — e seus erros entram em cada passo guiado com peso $(1 - \gamma)$.

<!--en:e7b6226a-->
::: {.slide title="Teoria: Por Que Trajetórias da EDO Guiada Ultrapassam a Inclinação"}

<!--en:5394b5a0-->
[Análise Exata em Classes Gaussianas]{.kicker}

<!--en:18771401-->
- **Inclinação estática vs. ultrapassagem dinâmica da EDO ($\mu_c = 1, s = 0.5, S^2 = 2, \gamma = 4$):**
  - A densidade inclinada estática em $t = 0$, $\tilde{p}_0 \propto p_0^{1-\gamma}p_0(\cdot \mid c)^\gamma$, estreita a largura em $2\times$ ($0.50 \to 0.26$) e desloca a média para $1.10$.
  - Integrar a EDO guiada de $t = 1 \to 0$ encolhe a largura em **cerca de $23\times$, para $0.02$**, e desloca a média para $1.23$.

<!--en:14115144-->
::: {.slide title="Por Que a Orientação em Alto Ruído Viola o Limite de Curvatura"}

<!--en:b9009d37-->
[Inconsistência de Caminho e Soluções Modernas]{.kicker}

<!--en:7561e99f-->
- **Teto de curvatura por convolução gaussiana:** qualquer densidade marginal válida $p_t = p_0 * \mathcal{N}(\mathbf{0}, \sigma_t^2\mathbf{I})$ obedece a $-\nabla^2\log p_t(\mathbf{x}) \preceq (1/\sigma_t^2)\mathbf{I}$.

<!--en:6dc208c6-->
- **Violação em alto ruído:** para $\gamma > S^2/(S^2 - s^2) = 8/7$, a precisão guiada $1/v_t$ excede $1/t^2$ perto de $t = 1$ (violando o limite em todo $t \in (0.24, 1]$ para $\gamma = 4$).

<!--en:3920e360-->
- **Soluções modernas:** aplicar $\gamma > 1$ apenas em um **intervalo intermediário de orientação** (Kynkäänniemi et al., 2024) ou usar **auto-orientação** contra um modelo condicional mais fraco (Karras et al., 2024).

<!--en:7ce32aa6-->
::: {.slide title="Teste de Conceitos: Campos Receptivos, Pisos de FD e CFG"}

<!--en:929b7671-->
[Teste de Conceitos]{.kicker}

<!--en:31f6717f-->
Teste seu domínio sobre o projeto da U-Net, a calibração da distância de Fréchet e a orientação livre de classificador:

<!--en:4574e17f-->
1. **Subamostragem na U-Net vs. campo receptivo:** cada convolução $3 \times 3$ expande o campo receptivo de um pixel em $2$ pixels ($1 + 2k$ após $k$ camadas). Quantas camadas $k$ são necessárias para cobrir $28$ pixels em resolução total vs. no gargalo $7 \times 7$?

<!--en:f1e25516-->
2. **Comparando FDs entre tamanhos de amostra:** o Modelo A atinge $\mathrm{FD} = 0.85$ avaliado em $n = 1{,}000$ imagens; o Modelo B atinge $\mathrm{FD} = 0.80$ avaliado em $n = 5{,}000$ imagens (usando a mesma `FeatureCNN`). Qual modelo está mais próximo da distribuição real?

<!--en:f5d5ea52-->
3. **Cálculo de orientação gaussiana:** para a classe $\mathcal{N}(1, 0.5^2)$ dentro de $\mathcal{N}(0, 2)$ na escala de orientação $\gamma = 2$, quais são a variância inclinada estática $v$, o desvio padrão $\sqrt{v}$ e a média?

<!--en:557b98b6-->
**Respostas:**

<!--en:164913dd-->
1. Em $28 \times 28$, $1 + 2k \ge 28 \implies \mathbf{k = 14}$ camadas. Em $7 \times 7$ (onde cada posição cobre um patch $4 \times 4$), $1 + 2k \ge 7 \implies \mathbf{k = 3}$ camadas.

<!--en:86297328-->
2. **O Modelo A é muito melhor:** em $n = 1{,}000$, o piso de referência real-vs.-real é $\approx 0.87$, logo o Modelo A ($0.85$) é indistinguível de dados reais. Em $n = 5{,}000$, o piso real é $\approx 0.17$, logo o Modelo B ($0.80$) está quase $5\times$ acima do piso.

<!--en:5ca8b4f9-->
3. $1/v = \gamma/s^2 - (\gamma - 1)/S^2 = 2/0.25 - 1/2 = 7.5 \implies v = 2/15 \approx 0.133$ (**largura $\sqrt{v} \approx \mathbf{0.37} < 0.5$**), e **$\text{mean} = \gamma v / s^2 = 2(2/15)/0.25 \approx \mathbf{1.07} > 1$**.

<!--en:3da1e225-->
::: {.slide title="Resumo: Difusão de Imagens, Avaliação e Orientação"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:70902993-->
| Componente | Mecanismo / fórmula | Resultado quantitativo no Fashion-MNIST | Diretriz prática |

<!--en:335f1564-->
| **U-Net de remoção de ruído** | Codificador–decodificador $28 \to 14 \to 7$ + atalhos | $80\%$ dos parâmetros em baixa resolução; $57\%$ dos MACs em $28 \times 28$ | Concentre capacidade de canais em baixa resolução; use GroupNorm |

<!--en:01ea7032-->
| **EMA dos pesos** | $\bar{\boldsymbol\theta} \leftarrow \bar{\boldsymbol\theta} + (1 - 2^{-1/n_{1/2}})(\boldsymbol\theta - \bar{\boldsymbol\theta})$ | Reduz a FD em **$0.4$–$0.6$** vs. iterado final | Sempre amostre a partir dos pesos EMA ($n_{1/2} \approx 10^3$–$10^4$) |

<!--en:b4ea6e86-->
| **Distância de Fréchet (FD)** | $\|\boldsymbol\mu_p - \boldsymbol\mu_q\|^2 + \operatorname{tr}(\boldsymbol\Sigma_p + \boldsymbol\Sigma_q - 2(\boldsymbol\Sigma_p^{1/2}\boldsymbol\Sigma_q\boldsymbol\Sigma_p^{1/2})^{1/2})$ | Piso real cai $5\times$, de $0.87$ ($1\text{k}$) para $0.17$ ($5\text{k}$) | Sempre informe o tamanho amostral $n$ e o piso real-vs.-real |

<!--en:6cf6f186-->
| **Dropout de rótulos** | Substitui o rótulo $c \leftarrow \varnothing$ com $p_{\textrm{drop}} = 0.1$ | Treina $\mathbf{u}_c$ ($90\%$) e $\mathbf{u}_\varnothing$ ($10\%$) conjuntamente | $p_{\textrm{drop}} \in [0.1, 0.2]$ basta para o baseline incondicional |

<!--en:917d3a02-->
| **Orientação livre de classificador** | $\tilde{\mathbf{u}} = \mathbf{u}_\varnothing + \gamma(\mathbf{u}_c - \mathbf{u}_\varnothing)$ | $\gamma = 1.25$ eleva a concordância $89\% \to 94\%$ mantendo a FD | $\gamma \approx 1.25$ moderado para FD da distribuição; $\gamma > 2$ para tipicidade |
