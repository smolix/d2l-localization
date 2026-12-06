<!--en:7902ddfd-->
# Leitura Complementar

<!--en:cb8b64be-->
As seções principais deste capítulo concentram-se em resultados que podemos demonstrar com clareza e verificar em exemplos pequenos. Cada nota curta abaixo retoma o fio de onde uma seção parou, abordando ideias vizinhas que ficaram fora do percurso central. Se você estiver com pouco tempo, comece pelos três tópicos que aparecem mais diretamente na prática cotidiana: calibração de modelos, a constante de perda irredutível nas leis de escala e o compromisso entre viés e variância em estimadores de informação mútua. A codificação bits-back também vale muito a leitura simplesmente pela engenhosidade do truque. Capacidade de canal e geometria da informação podem esperar tranquilamente, e nada mais adiante no livro depende desta página.

<!--en:198fec87-->
## Entropia e Perdas

<!--en:50387741-->
### Calibração após o Treinamento

<!--en:b874e174-->
Em princípio, minimizar a perda logarítmica populacional recupera as verdadeiras probabilidades condicionais de classe (:numref:`subsec_mdl-irreducible-loss`), que já são automaticamente calibradas. Redes neurais treinadas, contudo, raramente permanecem nesse ótimo. Como observaram de forma célebre :citet:`Guo.Pleiss.Sun.Weinberger.2017`, redes modernas tendem a errar em uma direção específica: são excessivamente confiantes. Rótulos de treinamento one-hot são um dos principais responsáveis. Como recompensam empurrar indefinidamente o logit vencedor para longe dos demais (:numref:`sec_mdl-information_theory`), assim que uma rede classifica perfeitamente o conjunto de treinamento, a única forma de continuar reduzindo a perda é afastar cada vez mais seus logits. Nas etapas finais do treinamento, os mesmos autores observam a perda logarítmica de validação começar a subir mesmo enquanto o erro de classificação permanece estável: a rede passa a sobreajustar suas estimativas de probabilidade em vez de suas decisões. O escalonamento por temperatura (:numref:`sec_classification`) corrige boa parte desse problema com um único escalar ajustado em um conjunto de validação retido. Trata-se do mesmo parâmetro de temperatura usado em destilação, reaproveitado aqui para suavizar previsões excessivamente confiantes.

<!--en:231481ef-->
Até onde pode chegar uma recalibração post-hoc desse tipo? Seja $\bar{\mathbf{p}}(\mathbf{q})$ o vetor das frequências empíricas reais das classes entre todas as entradas para as quais o modelo emite o vetor de probabilidades $\mathbf{q}$. Como toda entropia cruzada se decompõe em uma entropia somada a uma divergência KL, aplicar essa identidade condicionalmente a cada vetor previsto $\mathbf{q}$ divide a perda logarítmica fora da amostra em duas parcelas:

<!--en:9284eb3f-->
O primeiro termo mede a má calibração em nats: ele se anula se e somente se os eventos ocorrem exatamente com a frequência afirmada pelas probabilidades previstas pelo modelo. O segundo termo é a incerteza que ainda resta sobre o rótulo verdadeiro mesmo depois de conhecermos a previsão do modelo. Qualquer remapeamento post-hoc das probabilidades previstas pode levar o primeiro termo rumo a zero, mas jamais pode reduzir o segundo. O escalonamento por temperatura é simplesmente uma família de um parâmetro desses remapeamentos, o que o torna extremamente simples, embora um único escalar não consiga corrigir um modelo excessivamente confiante em algumas classes e pouco confiante em outras. De forma mais geral, toda regra de pontuação estritamente própria admite uma decomposição análoga em um termo de divergência e um termo de entropia :cite:`Gneiting.Raftery.2007`.

<!--en:e798f114-->
### Entropia Relativa a uma Referência

<!--en:dd615881-->
Na :numref:`subsec_mdl-differential-entropy`, vimos uma peculiaridade incômoda da entropia diferencial: trocar unidades de metros para centímetros desloca seu valor para cima em $\ln 100$. Uma divergência KL, em contrapartida, não se altera, porque ambas as densidades dentro da razão são reescalonadas pelo mesmo fator. Podemos conferir à entropia essa mesma invariância por mudança de coordenadas medindo-a em relação a uma densidade de referência $m$, definindo $-\int p \log(p/m)\,dx = -D_{\textrm{KL}}(p\|m)$. A entropia diferencial ordinária $h$ é apenas o caso particular $m = 1$ nas unidades que por acaso escolhemos. Como uma densidade uniforme de um por metro não representa a mesma medida que um por centímetro, aquele deslocamento de $\ln 100$ era, na verdade, uma mudança oculta de referência. :citet:`Jaynes.1968` deduz essa forma relativa como limite de entropias discretas em grades progressivamente mais finas; com ela, o princípio da máxima entropia assume a forma natural “permaneça tão próximo da medida de referência quanto permitirem as restrições”. A menos de um sinal, a penalidade KL em um autoencoder variacional (:numref:`subsec_mdl-variational-bottleneck`) é uma entropia desse tipo, na qual a distribuição a priori faz o papel de $m$, razão pela qual permanece invariante sob reparametrizações suaves do espaço latente.

<!--en:0b7a4e8f-->
## Códigos e Compressão

<!--en:ee8c3a56-->
### Compressão Sem Modelo Explícito

<!--en:ca28237f-->
Todo compressor estudado na :numref:`sec_mdl-coding-compression` apoia-se em um modelo probabilístico explícito para prever o próximo símbolo. A família Lempel–Ziv dispensa por completo essa exigência. O LZ77 :cite:`Ziv.Lempel.1977` substitui qualquer subsequência repetida por um ponteiro curto para uma ocorrência anterior, enquanto o LZ78 :cite:`Ziv.Lempel.1978` constrói dinamicamente um dicionário de frases à medida que percorre o arquivo. De modo notável, ambos os algoritmos são *universais*: para qualquer fonte estacionária e ergódica (grosso modo, uma fonte cujas estatísticas de longo prazo se revelam em uma única amostra longa), o comprimento médio de seu código aproxima-se da verdadeira taxa de entropia conforme o arquivo cresce, mesmo sem receber nenhuma informação prévia sobre a fonte. Na prática, porém, a convergência até esse limite é lenta. Em *The Time Machine*, o `zlib` (que combina LZ77 com codificação de Huffman) gasta $2.84$ bits por caractere, enquanto o simples modelo de contagem da :numref:`subsec_mdl-lm-compressor`, que prevê cada caractere a partir dos três anteriores, já desce para $2.55$.

<!--en:7e225c8f-->
### Codificação Bits-Back

<!--en:1bdf9c43-->
Um modelo de variáveis latentes como um autoencoder variacional não pode alimentar diretamente o codificador aritmético da :numref:`subsec_mdl-arithmetic-coding`. O codificador precisa da probabilidade marginal exata $p(x)$, ao passo que o modelo só fornece o ELBO (:numref:`sec_mdl-latent-em-elbo`), um limite inferior para $\log p(x)$ construída a partir de uma distribuição a posteriori aproximada $q(z \mid x)$. Surpreendentemente, esse limite inferior ainda corresponde a um tamanho de arquivo alcançável, graças a uma dualidade engenhosa: decodificar um fluxo comprimido é matematicamente idêntico a amostrar. Se você fornecer bits aleatórios a um decodificador projetado para $q(z \mid x)$, ele consome aproximadamente $\log_2 1/q(z \mid x)$ bits e devolve uma amostra latente $z$ sorteada segundo $q$.

<!--en:aedd0e83-->
*A codificação bits-back* transforma essa observação em um esquema prático. Suponha que o transmissor já disponha de um arquivo comprimido contendo exemplos anteriores; como uma boa compressão elimina redundâncias, os bits ao final desse arquivo parecem indistinguíveis de lançamentos honestos de moeda. Para codificar um novo exemplo $x$, o transmissor toma emprestados $\log_2 1/q(z \mid x)$ bits do final do arquivo e os “decodifica” usando $q(z \mid x)$ para sortear uma variável latente $z$. Em seguida, codifica $x$ usando $p(x \mid z)$ e $z$ usando a distribuição a priori $p(z)$, anexando ambos ao arquivo. Para recuperar $x$, o receptor reverte o processo: decodifica $z$ a partir da distribuição a priori, decodifica $x$ a partir de $p(x \mid z)$ e então *recodifica* $z$ usando $q(z \mid x)$, devolvendo os bits emprestados exatamente ao lugar de onde vieram. No balanço final, o arquivo cresceu $\log_2 1/p(x \mid z) + \log_2 1/p(z)$ bits e encolheu $\log_2 1/q(z \mid x)$ bits, de modo que seu crescimento líquido esperado sob $q$ é o ELBO negativo. Como o receptor precisa desfazer as operações do transmissor na ordem último a entrar, primeiro a sair, o codificador subjacente precisa comportar-se como uma pilha. O argumento bits-back remonta a :citet:`Wallace.1990` e :citet:`Hinton.Van-Camp.1993`, e :citet:`Frey.Hinton.1997` construíram o primeiro codificador funcional com base nele sobre a codificação aritmética tradicional, que funciona como uma fila. Sistemas numéricos assimétricos :cite:`Duda.2013` operam naturalmente como pilha, e com eles :citet:`Townsend.Bird.Barber.2019` demonstraram a compressão do MNIST com um pequeno autoencoder variacional a taxas muito próximas de seu ELBO negativo.

<!--en:71f3fe1f-->
### Comprimento de Descrição Além de Códigos em Duas Partes

<!--en:90b82ad3-->
O código em duas partes da :numref:`subsec_mdl-mdl` codifica explicitamente os parâmetros do modelo em alguma precisão escolhida, tornando o comprimento total de descrição sensível à finura com que discretizamos o espaço de parâmetros. Um código *prequencial* evita transmitir quaisquer parâmetros: em vez disso, codifica cada exemplo usando o modelo ajustado aos pontos vistos até aquele momento, exatamente como o modelo adaptativo de contagem da :numref:`subsec_mdl-lm-compressor`, de modo que o custo de aprender o modelo é absorvido diretamente no comprimento do código dos dados. :citet:`Blier.Ollivier.2018` usaram codificação prequencial para comprimir os rótulos de treinamento de redes neurais profundas e obtiveram códigos muito mais curtos do que códigos em duas partes ou códigos variacionais (que aplicam bits-back aos pesos da rede). Mesmo uma rede fortemente sobreparametrizada comprime seus rótulos quando avaliada dessa maneira. :citet:`Grunwald.2007` desenvolve tanto códigos prequenciais quanto a máxima verossimilhança normalizada, o código que minimiza o arrependimento no pior caso em relação ao melhor modelo da classe escolhido retrospectivamente. Levar essa visão de compressão ao seu extremo teórico conduz à complexidade de Kolmogorov — o comprimento do menor programa de computador que imprime os dados —, que unifica todas essas ideias, embora seja notoriamente não computável :cite:`Li.Vitanyi.2019`.

<!--en:aa0d5d2d-->
### A Constante de uma Lei de Escala

<!--en:8c0f0f75-->
Na :numref:`sec_scaling-laws`, a perda de validação de modelos de linguagem ao longo de várias escalas é modelada como uma constante $E$ somada a dois termos em lei de potência, um decaindo com o número de parâmetros e o outro com o número de tokens de treinamento :cite:`hoffmann2022training`. É tentador interpretar $E$ como a verdadeira entropia do texto natural e, no melhor caso, $E$ de fato corresponde à taxa de entropia por token (:numref:`subsec_mdl-entropy-rate`), o piso abaixo do qual nenhuma perda esperada pode cair. Na prática, contudo, $E$ é apenas uma constante de regressão extrapolada a partir de perdas que ainda ficam bem acima dela, e não uma medição direta da taxa de entropia. Trabalhos anteriores de :citet:`kaplan2020scaling` ajustaram curvas de escala semelhantes sem nenhuma constante aditiva, uma aproximação que por fim precisa falhar em escalas suficientemente grandes, pois a perda não pode descer abaixo do piso de entropia. Lembre-se também de que $E$ é medida por token: constantes ajustadas sob diferentes tokenizadores não podem ser comparadas diretamente antes de converter ambas para bits por byte (:numref:`subsec_bits-per-byte`).

<!--en:91d5bbee-->
## Comparando Distribuições

<!--en:41aa6e51-->
### Divergências de Rényi e Privacidade

<!--en:e2855dc6-->
Quanto um algoritmo aleatorizado revela sobre um único registro de treinamento quando o executamos repetidas vezes? A privacidade diferencial formaliza esse vazamento como uma divergência entre as distribuições de saída do algoritmo em dois conjuntos de dados que diferem apenas naquele registro. Como o SGD diferencialmente privado injeta ruído a cada passo de gradiente ao longo de milhares de iterações, precisamos de uma divergência que se componha de forma limpa ao longo de passos independentes. A divergência de Rényi de ordem $\alpha$ :cite:`Renyi.1961`,

<!--en:09037f16-->
possui exatamente essa propriedade. Observe que o logaritmo fica *fora* do somatório, ao passo que uma f-divergência aplica sua função convexa dentro dele. Como o somatório se fatora sobre coordenadas independentes, o logaritmo transforma esse produto em soma, fazendo $D_\alpha$ somar-se de forma limpa ao longo de passos independentes, tal como a divergência KL e diferentemente da divergência $\chi^2$ ou da distância de variação total. A privacidade diferencial de Rényi :cite:`Mironov.2017` limita $D_\alpha$ em um único passo ruidoso e então soma esse limite ao longo de todo o treinamento. Embora a divergência KL também se some entre passos, ela controla a razão logarítmica de densidades $\log(p(x)/q(x))$ apenas em média. Como $D_\alpha$ cresce monotonicamente com $\alpha$, interpolando da divergência KL quando $\alpha \to 1$ até a razão logarítmica no pior caso quando $\alpha \to \infty$, escolher uma ordem maior $\alpha$ protege também contra saídas raras de alto vazamento. :citet:`Van-Erven.Harremoes.2014` apresentam um catálogo detalhado desses limites e desigualdades, e o Exercício :exref:`ex_mdl-divergences-distances-recover-kl-reverse-kl`d da :numref:`sec_mdl-divergences-distances` conecta $D_\alpha$ às $\alpha$-divergências.

<!--en:61740827-->
### Geometria da Informação

<!--en:ca692b58-->
Na :numref:`sec_mdl-divergences-distances`, uma rápida expansão de Taylor mostrou que toda f-divergência suave entre $q_{\boldsymbol\theta + \mathbf{h}}$ e $q_{\boldsymbol\theta}$ reduz-se, em segunda ordem, à forma quadrática $\tfrac12 f''(1)\, \mathbf{h}^\top \mathbf{I}(\boldsymbol\theta)\, \mathbf{h}$ na matriz de informação de Fisher. Isso poderia parecer uma coincidência algébrica, mas o teorema de Chentsov mostra que não poderia ser de outra maneira. Uma forma quadrática definida positiva atribui comprimento a cada passo infinitesimal $\mathbf{h}$, transformando o espaço de distribuições em uma variedade riemanniana (medindo passos locais, ao passo que as métricas da :numref:`sec_mdl-what-is-a-divergence` medem distâncias globais entre duas distribuições). Para distribuições sobre conjuntos finitos, Chentsov demonstrou que a informação de Fisher é, a menos de uma constante positiva, a *única* métrica riemanniana que permanece invariante quando os dados brutos são substituídos por uma estatística suficiente :cite:`Cencov.1982`. Toda f-divergência compartilha essa invariância: como os dados podem ser reamostrados a partir de uma estatística suficiente sem conhecer $\boldsymbol\theta$, a desigualdade de processamento de dados da :numref:`subsec_mdl-f-div-data-processing` vale em ambos os sentidos, forçando a igualdade. Consequentemente, a aproximação quadrática local de qualquer f-divergência suave tem de ser um múltiplo da informação de Fisher. Dar passos de gradiente cujo comprimento é medido nessa geometria produz o gradiente natural, que o K-FAC aproxima com um produto de Kronecker por camada (:numref:`subsec_mdl-preconditioning-ladder`), e a região de confiança KL da :numref:`sec_ppo` é, em segunda ordem, uma bola exatamente nessa métrica. :citet:`Amari.2016` desenvolve essa perspectiva geométrica por completo, mostrando como a máxima verossimilhança e ambos os passos do algoritmo EM (:numref:`sec_mdl-latent-em-elbo`) podem ser compreendidos como projeções ortogonais.

<!--en:e66547a1-->
### Divergências de Sinkhorn e Wasserstein Fatiada

<!--en:ae9603d6-->
Transformar uma distância de transporte ótimo em uma perda prática sobre minilotes em alta dimensão esbarra em dois obstáculos: custo computacional e viés estatístico. A regularização entrópica (:numref:`subsec_mdl-sinkhorn`) resolve o problema computacional, mas introduz um viés sutil: o custo de transporte regularizado de uma distribuição para si mesma é estritamente não nulo, de modo que um modelo treinado para minimizá-lo tende a contrair-se rumo a uma distribuição mais estreita do que os dados. A divergência de Sinkhorn do Exercício :exref:`ex_mdl-divergences-distances-sinkhorn-divergences` na :numref:`sec_mdl-test-functions-transport` corrige isso subtraindo a média dos dois custos de autotransporte. Além daquele exercício encontra-se o teorema que faz dela um objetivo de treinamento confiável: em um domínio limitado, usando a distância euclidiana ou seu quadrado como custo de base, a divergência de Sinkhorn é não negativa, anula-se se e somente se as duas distribuições coincidem e converge para zero se e somente se o modelo converge em distribuição para os dados :cite:`Feydy.Sejourne.Vialard.ea.2019`.

<!--en:04881087-->
A distância de Wasserstein *fatiada* segue um caminho completamente diferente. Se projetarmos duas amostras de alta dimensão sobre uma única reta unidimensional, o transporte ótimo reduz-se simplesmente a ordenar os valores projetados (:numref:`sec_mdl-optimal-transport`). Calcular a média desse custo unidimensional sobre muitas direções aleatórias produz a distância de Wasserstein fatiada :cite:`Bonneel.Rabin.Peyre.ea.2015`. O senão em altas dimensões é que uma direção aleatória raramente se alinha com o subespaço onde duas distribuições de fato diferem. Para contornar isso, :citet:`Deshpande.Zhang.Schwing.2018` treinam um discriminador para extrair características informativas e calculam a distância de Wasserstein fatiada nesse espaço de características aprendido, em vez de diretamente nos pixels brutos.

<!--en:1f2dd48b-->
### Críticos de Lipschitz em GANs de Wasserstein

<!--en:295af25a-->
O dual de Kantorovich–Rubinstein na :numref:`sec_mdl-optimal-transport` otimiza sobre funções 1-Lipschitz, uma restrição que uma rede neural comum não satisfaz automaticamente. A :numref:`sec_gan_objectives` compara as três principais formas de impô-la (truncamento de pesos, normalização espectral e penalidades de gradiente), enquanto a :numref:`sec_gan_convergence` examina em detalhe as penalidades de gradiente. Em particular, a penalidade de :citet:`Gulrajani.Ahmed.Arjovsky.ea.2017` empurra a norma do gradiente do crítico para perto de um em pontos aleatórios interpolados entre amostras reais e geradas, refletindo o fato geométrico de que um crítico ótimo possui inclinação unitária ao longo dos raios de transporte que conectam pontos pareados (Exercício :exref:`ex_mdl-test-functions-transport-optimal-critics`d da :numref:`sec_mdl-test-functions-transport`).

<!--en:7f1cebf5-->
### Descida de Gradiente Variacional de Stein

<!--en:bb75a17e-->
Sortear amostras de uma distribuição $Q$ conhecida apenas por meio de seu escore $s_Q$ normalmente exige executar um longo passeio aleatório estocástico (:numref:`sec_mdl-scores`). Na :numref:`sec_mdl-ksd`, vimos que a discrepância de Stein kernelizada mede quão distante uma distribuição amostral $P$ está de tal modelo $Q$. A descida de gradiente variacional de Stein :cite:`Liu.Wang.2016` transforma essa discrepância em um algoritmo determinístico que transporta ativamente um conjunto de partículas em direção a $Q$. Partindo de qualquer nuvem inicial de pontos com distribuição $P$, cada partícula $y$ avança em pequenos passos ao longo do campo de velocidades

<!--en:c2cab908-->
Os dois termos dentro da esperança desempenham papéis complementares. O primeiro é uma média ponderada pelo kernel dos escores próximos a $y$, conduzindo as partículas ladeira acima para regiões de maior densidade de probabilidade. O segundo é uma força repulsiva que afasta $y$ de suas vizinhas, assumindo o papel desempenhado pelo ruído aleatório na dinâmica de Langevin; sem ele, todas as partículas colapsariam sobre um único modo. Quando normalizado na bola unitária do espaço de Hilbert com kernel reprodutor da :numref:`sec_mdl-ksd`, esse campo de velocidades fornece a direção de máxima descida para $D_{\textrm{KL}}(P\|Q)$, reduzindo a divergência KL à taxa $\|v\| = \mathrm{KSD}(P, Q)$. De forma notável, o mesmo operador de Stein serve tanto como teste de aderência quanto como regra de transporte de partículas. Embora as partículas ainda precisem de muitos passos pequenos, as atualizações são determinísticas e o espalhamento é cooperativo, tornando o método bem adaptado para aproximar uma distribuição a posteriori com apenas algumas dezenas de partículas, como os pesos de uma pequena rede neural no artigo original.

<!--en:0e8ee723-->
## Informação Mútua

<!--en:c8b9966a-->
### Códigos que se Aproximam da Capacidade

<!--en:5b7fc8fe-->
O teorema de codificação de canal de Shannon (:numref:`subsec_mdl-channel-capacity`) garante que é possível comunicar com confiabilidade em qualquer taxa abaixo da capacidade do canal, mas sua demonstração apoia-se em livros de códigos aleatórios cuja decodificação exige tempo exponencial. Cobrir a lacuna entre esse teorema de existência e o hardware prático levou décadas. Códigos de verificação de paridade de baixa densidade (LDPC), decodificados eficientemente por passagem de mensagens em um grafo de fatores esparso, chegam notavelmente perto da capacidade na prática :cite:`Richardson.Urbanke.2008`. Os códigos polares :cite:`Arikan.2009` vão um passo além: são a primeira família explícita de códigos que comprovadamente atinge a capacidade em canais simétricos de entrada binária, com codificação e decodificação em $O(n \log n)$ operações para comprimento de bloco $n$. Os padrões modernos de comunicação sem fio 5G empregam ambas as famílias.

<!--en:4cf7227a-->
### Compressão Aprendida com Perdas

<!--en:3a5bd207-->
Na :numref:`subsec_mdl-rate-distortion`, deduzimos a curva exata de taxa–distorção para uma fonte gaussiana. Para fotografias naturais, nenhuma função de taxa–distorção em forma fechada é conhecida, de modo que qualquer codec aprendido de imagens representa um ponto operacional prático em algum lugar acima dessa fronteira desconhecida. :citet:`Balle.Laparra.Simoncelli.2017` treinam três componentes conjuntamente: um codificador, um decodificador e um *modelo de entropia* que define uma distribuição de probabilidade aprendida sobre a representação latente quantizada. Como o arredondamento tem gradiente nulo em quase toda parte, os autores substituem a quantização por ruído uniforme aditivo durante o treinamento. O objetivo minimiza $R + \lambda D$, em que a taxa $R$ é o comprimento na codificação aritmética do latente sob o modelo de entropia (:numref:`sec_mdl-coding-compression`) e $D$ é a distorção de reconstrução da imagem decodificada; variar $\lambda$ percorre a curva de taxa–distorção do codec selecionando o ponto de inclinação $-\lambda$. Em trabalho subsequente, :citet:`Balle.Minnen.Singh.ea.2018` condicionam o modelo de entropia em uma segunda variável latente menor, chamada *hiperpriori*, que captura variações espaciais na complexidade da imagem e reduz substancialmente a taxa de bits mantendo a mesma qualidade visual.

<!--en:4071a501-->
## Estimando a Informação Mútua

<!--en:9164835c-->
### Limites Superiores

<!--en:d22a5b6d-->
Todo estimador variacional desenvolvido na :numref:`sec_mdl-mi-estimation` fornece um limite *inferior* para a informação mútua. Isso é útil quando se deseja maximizar a informação compartilhada, mas não consegue certificar que uma representação aprendida retenha *pouca* informação sobre um atributo sensível ou protegido que ela deveria descartar. Obter um limite superior genuíno exige acesso à densidade condicional $p(z \mid x)$, o que um codificador estocástico fornece. O gargalo de informação variacional (:numref:`subsec_mdl-variational-bottleneck`) é um desses limites superiores, usando uma aproximação marginal fixa $r(z)$. O limite superior contrastivo por razão logarítmica, ou CLUB :cite:`Cheng.Hao.Dai.ea.2020`, elimina por completo a necessidade de $r(z)$: ele calcula a média de $\log p(z \mid x)$ sobre pares correspondentes em um minilote e subtrai a média sobre pares desemparelhados. Quando $p(z \mid x)$ é a verdadeira densidade do codificador, o CLUB é um limite superior em esperança. Entre uma representação e um atributo protegido, contudo, não há densidade condicional analítica disponível, sendo necessário ajustar uma rede neural em seu lugar. O limite superior só permanece válido então se a condicional ajustada estiver mais próxima em divergência KL da verdadeira distribuição conjunta do que do produto das marginais — uma condição impossível de verificar sem justamente a densidade que nos faltava desde o início.

<!--en:5c8575b1-->
### Viés e Variância dos Limites

<!--en:c8d02af2-->
Mesmo dispondo do crítico ótimo exato, os limites variacionais enfrentam uma contrapartida acentuada: o limite NWJ é não viesado em média, mas sofre de alta variância, enquanto o InfoNCE tem baixa variância, mas fica limitado a $\log N$ (:numref:`subsec_mdl-exact-critics`). :citet:`Poole.Oord.Alemi.ea.2019` introduzem um único parâmetro de mistura que interpola suavemente entre os dois limites, permitindo ajustar essa contrapartida. Pior ainda, :citet:`Song.Ermon.2020b` demonstram que a explosão de variância é fundamental, e não artefato de um objetivo específico: tanto para o limite NWJ quanto para o de Donsker–Varadhan, a variância do estimador cresce exponencialmente com a verdadeira informação mútua, mesmo com um crítico exato. A correção proposta por eles trunca a razão de densidades do crítico, contendo a variância ao custo de introduzir viés. Em suma, todo remédio disponível apenas desloca o erro entre variância e viés, sem eliminá-lo.

<!--en:6ab2338b-->
Como a informação mútua exata raramente é conhecida em dados reais, os mesmos autores sugerem testes de autocoerência que dispensam resposta conhecida: um estimador confiável deve permanecer inalterado quando uma função determinística de uma variável é concatenada a essa variável, e deve dobrar quando um par $(X, Y)$ é substituído por duas cópias independentes de si mesmo. Em conjuntos de dados de imagens, os estimadores padrão avaliados por eles reprovam nesses testes básicos. Como regra prática, compare sempre uma estimativa reportada de vários nats com o logaritmo do tamanho do lote, e só confie em um estimador nos seus próprios dados depois de verificar que ele passa nesses testes de coerência.

<!--en:161096d4-->
### Redes com Ruído e a Visão do Gargalo

<!--en:9cf578d6-->
O debate sobre compressão da :numref:`subsec_mdl-compression-debate` começou quando :citet:`Tishby.Zaslavsky.2015` propuseram traçar cada camada de uma rede neural sobre a fronteira do gargalo de informação (:numref:`sec_mdl-information-bottleneck`), que acompanha o máximo $I(Y; Z)$ alcançável para um dado $I(X; Z)$. Como vimos naquela subseção, contudo, a ideia esbarra em um obstáculo matemático: em uma rede determinística alimentada por entradas contínuas, $I(X; Z)$ é formalmente infinito, sem deixar curva finita de compressão para acompanhar. :citet:`Goldfeld.Berg.Greenewald.ea.2019` tornam a pergunta bem-posta ao injetar pequeno ruído gaussiano nas ativações ocultas, o que torna $I(X; Z)$ finito. Sob esse modelo ruidoso, $I(X; Z)$ pode de fato diminuir durante o treinamento, e os autores atribuem essa queda ao agrupamento geométrico conforme representações ocultas de uma mesma classe se aproximam. Esse agrupamento, argumentam eles, é o que estimativas anteriores de informação mútua por discretização em caixas estavam na realidade captando em redes determinísticas.

<!--en:e8db4f80-->
## Recursos Gerais de Teoria da Informação

<!--en:f3e47eb0-->
**Livros**

<!--en:5d2dbe48-->
- [Elements of Information Theory — Cover & Thomas](https://onlinelibrary.wiley.com/doi/book/10.1002/047174882X): a referência clássica de pós-graduação que desenvolve entropia, divergência KL (ali chamada de entropia relativa), informação mútua e suas regras da cadeia a partir dos primeiros princípios, ao lado de codificação de fonte, capacidade de canal e teoria de taxa–distorção; acompanha a :numref:`sec_mdl-information_theory`, a :numref:`sec_mdl-coding-compression` e a :numref:`sec_mdl-mutual-information`.

<!--en:1c9c53df-->
- [Information Theory, Inference, and Learning Algorithms — David MacKay](https://www.inference.org.uk/mackay/itila/): disponível gratuitamente on-line; entrelaça teoria da informação e aprendizado de máquina do início ao fim, com capítulos sobre códigos de símbolos e códigos de fluxo (incluindo codificação aritmética) que acompanham a :numref:`sec_mdl-coding-compression`.

<!--en:1fa9ddc6-->
- [Information Theory: From Coding to Learning — Polyanskiy & Wu](https://www.cambridge.org/9781108832908): texto moderno de pós-graduação voltado para estatística e aprendizado de máquina, cujo tratamento de f-divergências, representações variacionais e processamento de dados acompanha a :numref:`sec_mdl-divergences-distances` e a :numref:`sec_mdl-mutual-information`; as [MIT 6.441 lecture notes](https://ocw.mit.edu/courses/6-441-information-theory-spring-2016/pages/lecture-notes/) que deram origem ao livro estão disponíveis gratuitamente.

<!--en:4940a6ad-->
- [Computational Optimal Transport — Peyré & Cuturi](https://optimaltransport.github.io/book/): cobre distâncias de Wasserstein, regularização entrópica e iterações de Sinkhorn para ciência de dados, apoiando a parte de transporte da :numref:`sec_mdl-test-functions-transport`; o texto completo também está no [arXiv](https://arxiv.org/abs/1803.00567).

<!--en:ae356d1b-->
- [The Minimum Description Length Principle — Peter Grünwald](https://mitpress.mit.edu/9780262072816/the-minimum-description-length-principle/): desenvolve o aprendizado estatístico como compressão de dados por meio de códigos em duas partes e códigos universais, aprofundando a :numref:`subsec_mdl-mdl`; as ideias centrais também são apresentadas em um [tutorial disponível gratuitamente](https://arxiv.org/abs/math/0406077).

<!--en:b4a79945-->
**Cursos, tutoriais e software**

<!--en:912d6a39-->
- [Stanford EE376A Information Theory — Tsachy Weissman](https://web.stanford.edu/class/ee376a/): curso acessível com [notas de aula](https://web.stanford.edu/class/ee376a/files/scribes/lecture_notes.pdf) públicas redigidas por estudantes cobrindo entropia, códigos de prefixo e conjuntos típicos, acompanhando a :numref:`sec_mdl-information_theory` e a :numref:`sec_mdl-coding-compression`.

<!--en:268070ac-->
- [Visual Information Theory — Christopher Olah](https://colah.github.io/posts/2015-09-Visual-Information/): introdução visual intuitiva que parte dos comprimentos de palavras-código até entropia, entropia cruzada e informação mútua; acompanha a :numref:`sec_mdl-information_theory`, a :numref:`sec_mdl-coding-compression` e a :numref:`sec_mdl-mutual-information`.

<!--en:ce625855-->
- [From GAN to WGAN — Lilian Weng](https://lilianweng.github.io/posts/2017-08-20-gan/): exposição clara comparando as perdas KL, Jensen–Shannon e de Wasserstein para modelos generativos, em paralelo à :numref:`sec_mdl-divergences-distances` e à :numref:`sec_mdl-test-functions-transport`.

<!--en:bc259aa4-->
- [POT: Python Optimal Transport — Flamary et al.](https://pythonot.github.io/): biblioteca Python de código aberto com resolvedores tanto para transporte ótimo exato quanto para iterações de Sinkhorn com regularização entrópica, útil para calcular as distâncias da :numref:`sec_mdl-optimal-transport` nos seus próprios conjuntos de dados.

<!--en:13e6eab6-->
- [Generative Modeling by Estimating Gradients of the Data Distribution — Yang Song](https://yang-song.net/blog/2021/score/): tutorial acessível explicando por que funções escore dispensam constantes normalizadoras e como o score matching as ajusta aos dados (cobrindo a :numref:`sec_mdl-scores`) antes de avançar para amostragem e modelos de difusão.

<!--en:d63f4e40-->
**Artigos fundamentais**

<!--en:ab57dafd-->
- [Language Modeling Is Compression — Delétang et al.](https://arxiv.org/abs/2309.10668): acopla um codificador aritmético às probabilidades do próximo token de um modelo de linguagem, exatamente a ideia demonstrada na :numref:`subsec_mdl-lm-compressor`.

<!--en:6a1067d6-->
- [f-GAN: Training Generative Neural Samplers using Variational Divergence Minimization — Nowozin et al.](https://arxiv.org/abs/1606.00709): mostra que qualquer f-divergência fornece um objetivo de treinamento adversarial por meio de seu limite inferior pela conjugada de Fenchel, como deduzido na :numref:`sec_mdl-f-gan-dual`.

<!--en:ebed8555-->
- [A Kernel Two-Sample Test — Gretton et al.](https://jmlr.org/papers/v13/gretton12a.html): introduz a discrepância média máxima, seu estimador não viesado de duas amostras e o teste de hipóteses correspondente da :numref:`sec_mdl-ipm-mmd`.

<!--en:ac6b4748-->
- [Wasserstein GAN — Arjovsky et al.](https://arxiv.org/abs/1701.07875): substitui a divergência de Jensen–Shannon pela distância de Wasserstein-1 para que os gradientes permaneçam informativos mesmo quando os suportes não se sobrepõem; acompanha a :numref:`sec_mdl-optimal-transport`.

<!--en:d6f3fa17-->
- [Estimation of Non-Normalized Statistical Models by Score Matching — Aapo Hyvärinen](https://jmlr.org/papers/v6/hyvarinen05a.html): ajusta modelos não normalizados igualando o gradiente da log-densidade ao dos dados e eliminando o escore desconhecido dos dados via integração por partes, os dois passos centrais da :numref:`sec_mdl-scores`.

<!--en:58989f40-->
- [A Kernelized Stein Discrepancy for Goodness-of-fit Tests — Liu, Lee & Jordan](https://proceedings.mlr.press/v48/liub16.html): testa se uma amostra provém de um modelo conhecido apenas por seu escore usando avaliações de kernel par a par, como apresentado na :numref:`sec_mdl-ksd`.

<!--en:9c21094d-->
- [The Information Bottleneck Method — Tishby, Pereira & Bialek](https://arxiv.org/abs/physics/0004057): formula o problema de comprimir $X$ preservando informação sobre $Y$, o arcabouço estudado na :numref:`sec_mdl-information-bottleneck`.

<!--en:a3fdafab-->
- [Estimating Mutual Information — Kraskov, Stögbauer & Grassberger](https://arxiv.org/abs/cond-mat/0305641): estima a informação mútua de variáveis contínuas a partir de distâncias aos vizinhos mais próximos, o estimador da :numref:`subsec_mdl-ksg` sobre o qual é construído [`mutual_info_regression`](https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.mutual_info_regression.html) do scikit-learn.

<!--en:9fed735f-->
- [On Variational Bounds of Mutual Information — Poole et al.](https://arxiv.org/abs/1905.06922): unifica os limites de Barber–Agakov, Donsker–Varadhan, NWJ e InfoNCE em um único arcabouço e analisa seus compromissos entre viés e variância, acompanhando a :numref:`sec_mdl-mi-variational-bounds`.

<!--en:e06d1664-->
- [Representation Learning with Contrastive Predictive Coding — van den Oord et al.](https://arxiv.org/abs/1807.03748): introduz a perda InfoNCE como limite inferior da informação mútua para aprendizado de representações autossupervisionado, conforme desenvolvido na :numref:`sec_mdl-infonce`.

<!--en:e67f7d89-->
[Discussões](https://d2l.discourse.group/t/36867)
