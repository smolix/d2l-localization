<!--en:dc36ac7b-->
# Trabalhando com Sequências

<!--en:61354138-->
Quando um cliente de e-mail vê o prefixo “Thank you for your”, ele propõe naturalmente continuações como “help” ou “time”. Da mesma forma, um serviço meteorológico que registra a temperatura a cada hora apoia-se nas leituras recentes para prever a próxima. Em ambas as situações, uma boa previsão depende não apenas do que apareceu antes, mas também da ordem em que apareceu: embaralhar as palavras para “your thank for you” muda completamente a continuação, e uma curva de temperatura em queda exige uma previsão bem diferente de uma em alta. Nenhum dos modelos dos capítulos anteriores consegue capturar essa estrutura diretamente, porque eles mapeiam uma única entrada de forma fixa — um vetor $\mathbf{x} \in \mathbb{R}^d$ — para uma saída e tratam cada exemplo como independente dos demais. Uma frase, uma gravação de áudio ou um fluxo de medições de sensores viola ambas as suposições: seu comprimento varia de uma instância para outra, e seus elementos dependem fortemente uns dos outros.

<!--en:8b55dc8b-->
Nesta seção, reformulamos a modelagem de sequências como um problema que já sabemos resolver: regressão. Prevemos cada elemento a partir dos elementos que o precedem, reduzindo o histórico crescente a uma entrada de tamanho fixo seja mantendo uma janela das observações mais recentes, seja preservando um resumo contínuo de tudo o que foi visto até então. Para testar essas ideias em um cenário no qual conhecemos exatamente a verdade fundamental, ajustamos um modelo autorregressivo linear em uma janela fixa a uma onda senoidal ruidosa. Como descobriremos, prever um único passo à frente é direto, ao passo que prever muitos passos à frente realimentando o modelo com suas próprias previsões é consideravelmente mais difícil. O restante do capítulo estende esses mesmos princípios para texto.

<!--en:f65a78d3-->
## Dados Sequenciais

<!--en:c68629c6-->
Uma *sequência* é uma lista ordenada de vetores de características $\mathbf{x}_1, \ldots, \mathbf{x}_T$ ou, no caso escalar, de valores $x_1, \ldots, x_T$, em que o índice $t \in \mathbb{Z}^+$ denota o *passo de tempo* e o comprimento $T$ pode variar de uma sequência para outra. Exemplos familiares abundam: texto é uma sequência de caracteres, subpalavras ou palavras; áudio (seja fala ou música) é uma sequência de amostras de forma de onda ou de quadros de espectrograma; e séries temporais como preços de ações, leituras de sensores e sinais vitais de pacientes chegam uma medição por vez.

<!--en:a982c6e3-->
Embora continuemos a supor que sequências *inteiras*, como documentos completos ou internações hospitalares completas, sejam sorteadas independentemente de uma única distribuição subjacente sobre sequências, certamente não podemos supor que os elementos *dentro* de uma sequência sejam independentes. A medicação que um paciente recebe no décimo dia de internação depende fortemente do que ocorreu nos nove dias anteriores. Longe de ser um estorvo, essa dependência interna é justamente o que torna o passado informativo: se elementos consecutivos fossem independentes, condicionar às observações anteriores nada nos diria sobre a próxima. Tampouco precisamos supor que cada posição em uma sequência compartilhe a mesma distribuição marginal; um documento normalmente tem aspecto bem diferente em seu parágrafo final em comparação com sua frase de abertura, e o quadro clínico de um paciente evolui ao longo do tratamento rumo à recuperação ou ao agravamento.

<!--en:894ca335-->
Tarefas de previsão em sequências surgem em várias formas distintas. Podemos querer atribuir um único rótulo a uma sequência inteira (como classificar o sentimento de uma crítica de filme), gerar uma sequência a partir de uma entrada fixa (como gerar a legenda de uma imagem) ou mapear uma sequência de entrada em uma sequência de saída (como traduzir uma frase ou transcrever fala). Antes de abordar alvos supervisionados de qualquer tipo, porém, é instrutivo modelar a própria sequência estimando sua probabilidade conjunta $P(x_1, \ldots, x_T)$. Estimar essa distribuição não exige rótulos externos, pois cada elemento serve naturalmente como alvo para os elementos que o precedem. Além disso, um modelo que atribui probabilidades a sequências pode tanto gerar novas sequências quanto classificar candidatas concorrentes — por exemplo, escolhendo a mais plausível entre duas transcrições para o mesmo trecho de áudio.

<!--en:e481b0b6-->
## Modelos Autorregressivos

<!--en:578125aa-->
Considere uma série numérica como um índice de ações ou um registro horário de temperatura. Quem precisa decidir como agir diante da próxima medição está interessado principalmente na distribuição condicional do próximo valor dadas todas as observações vistas até o momento:

<!--en:e8ba4994-->
Como o prefixo $x_1, \ldots, x_{t-1}$ aparece ao longo de todo este capítulo, nós o abreviamos como $x_{<t}$. Mesmo quando estimar a distribuição condicional completa é difícil, sua esperança condicional $\mathbb{E}[x_t \mid x_{<t}]$ já constitui um resumo útil — que podemos tentar ajustar com regressão linear (:numref:`sec_linear_regression`). Qualquer modelo que faz a regressão de um sinal sobre seus próprios valores passados é chamado de *modelo autorregressivo*, já que tanto as características quanto o alvo vêm da mesma série.

<!--en:63696e68-->
Há, contudo, um obstáculo imediato: o número de entradas condicionantes em $x_{<t}$ cresce com $t$, o que significa que cada passo de tempo apresenta um número diferente de características e não pode alimentar diretamente um modelo de entrada fixa. Duas estratégias gerais resolvem esse descompasso comprimindo o histórico em uma representação de tamanho fixo (:numref:`fig_ar-vs-latent`). Ambas permanecem autorregressivas, diferindo apenas em quanto do passado retêm.

<!--en:2b317836-->
### Janelas Fixas

<!--en:fb800885-->
A primeira estratégia condiciona apenas às $m$ observações mais recentes, $x_{t-m}, \ldots, x_{t-1}$, e descarta todo o histórico anterior. Para todo $t > m$, cada exemplo de treinamento tem exatamente $m$ características, de modo que qualquer arquitetura de entrada fixa — linear ou profunda — se aplica diretamente. Essa é a forma clássica de autorregressão, em que $m$ é chamado de *comprimento da janela*. Janelas fixas são simples de implementar e fáceis de paralelizar ao longo dos passos de tempo, porque cada previsão depende apenas de sua própria fatia local da série. Sua desvantagem é um horizonte rígido: qualquer evento ocorrido há mais de $m$ passos no passado fica completamente invisível para o modelo.

<!--en:0be973ac-->
### Resumos Latentes

<!--en:632e477a-->
A segunda estratégia mantém um resumo contínuo de tamanho fixo $\mathbf{h}_t$ de todas as observações $x_1, \ldots, x_t$, atualizando-o recursivamente à medida que cada novo valor chega via $\mathbf{h}_t = g(\mathbf{h}_{t-1}, x_t)$ e prevendo o próximo elemento a partir desse resumo via $\hat{x}_{t+1} = f(\mathbf{h}_t)$. Como $\mathbf{h}_t$ nunca é observado diretamente, tal modelo é chamado de *modelo autorregressivo latente*. O vetor de estado $\mathbf{h}_t$ ocupa a mesma quantidade fixa de memória independentemente do comprimento que a sequência atinja, permitindo que o modelo resuma um histórico arbitrariamente longo em espaço limitado. Redes neurais recorrentes (:numref:`sec_rnn`) são modelos autorregressivos latentes com uma função de transição aprendida $g$, assim como os modelos de espaço de estados do :numref:`chap_modern_rnn`. Decidir o que o estado oculto deve lembrar e como atualizá-lo de forma confiável são as questões centrais de projeto desses capítulos.

<!--en:3e444837-->
![Duas maneiras de fornecer uma entrada de tamanho fixo a um modelo de sequência. (esquerda) Uma janela fixa condiciona às últimas $m$ observações e descarta o restante. (direita) Um resumo latente mantém um estado $\mathbf{h}_t$ que resume todo o passado em tamanho fixo.](../img/mdl-rnn-ar-vs-latent.svg)

<!--en:56544633-->
### De Condicionais a Sequências

<!--en:b2ebf13c-->
Qualquer que seja a representação escolhida, as distribuições condicionais de um passo especificam completamente um modelo de probabilidade sobre toda a sequência. Pela *regra da cadeia da probabilidade*, qualquer distribuição conjunta se fatora em um produto de condicionais, uma por passo de tempo, cada qual condicionada a todos os elementos precedentes:

<!--en:da6c1542-->
Para $t = 1$, o prefixo $x_{<1}$ é vazio e o primeiro fator é simplesmente $P(x_1)$. Como essa identidade é exata para toda distribuição conjunta sobre sequências, modelar o próximo elemento equivale matematicamente a modelar a sequência inteira. Para uma expressão de três palavras, por exemplo,

<!--en:db4e2c4c-->
logo, se um modelo atribui probabilidades $0.05$, $0.01$ e $0.2$ a esses três fatores, a frase recebe probabilidade conjunta $10^{-4}$. Na prática, pontuamos uma sequência somando os logaritmos de suas condicionais em vez de multiplicá-las diretamente, evitando underflow numérico em sequências longas. Para gerar uma nova sequência, invertemos o processo: amostramos $x_1$, depois amostramos $x_2$ dado $x_1$ e continuamos alimentando cada valor recém-sorteado na próxima distribuição condicional.

<!--en:592d8204-->
Observe que a :eqref:`eq_chain_rule` faz uma escolha implícita de ordenação: fatoramos a sequência da esquerda para a direita. Em princípio, qualquer permutação dos índices produz uma fatoração matematicamente válida. Em domínios causais, contudo, a direção direta costuma ser muito mais fácil de modelar, pois prever um efeito a partir de suas causas tende a ser mais simples do que inverter o processo :cite:`Peters.Janzing.Scholkopf.2017`. Como prever o futuro a partir do passado também é o que desejamos na prática, fatoramos sequências da esquerda para a direita ao longo de todo este capítulo.

<!--en:1a1472de-->
Quando os elementos da sequência são tokens discretos, cada distribuição condicional é um classificador sobre o vocabulário, e estimar $P(x_1, \ldots, x_T)$ é conhecido como *modelagem de linguagem* (:numref:`sec_language-model`). No restante desta seção, permanecemos com valores contínuos para podermos focar diretamente na mecânica da previsão autorregressiva.

<!--en:cd034ab6-->
## Modelos de Markov e Estacionariedade

<!--en:12aecfa3-->
Usar uma janela fixa supõe implicitamente que observações mais antigas podem ser ignoradas com segurança, enquanto ajustar um único modelo em todos os passos de tempo supõe que a regra preditiva subjacente não muda ao longo do tempo. Ambas as suposições são conceitos clássicos em probabilidade e análise de séries temporais.

<!--en:435b801b-->
### A Condição de Markov

<!--en:455884ce-->
Quando condicionar aos $m$ passos mais recentes oferece exatamente o mesmo poder preditivo que condicionar a todo o histórico, dizemos que a sequência satisfaz uma *condição de Markov*: o futuro é condicionalmente independente do passado distante dado o passado recente. Quando $m = 1$, o processo é um modelo de Markov de *primeira ordem*; em geral, trata-se de um modelo de Markov de ordem $m^{\textrm{th}}$. Sob a condição de primeira ordem, cada fator na :eqref:`eq_chain_rule` depende unicamente de seu predecessor imediato, e a probabilidade conjunta se simplifica em um produto sobre pares adjacentes:

<!--en:0faf688e-->
Sequências do mundo real raramente obedecem a uma condição de Markov de forma exata. No texto natural, ampliar o contexto continua a fornecer informação útil, ainda que com retornos decrescentes a cada token adicional. Mesmo assim, supor uma condição de Markov de ordem $m^{\textrm{th}}$ é frequentemente uma necessidade prática, pois mantém o modelo tratável para cálculo e estimação a partir de dados finitos; até mesmo grandes modelos de linguagem modernos operam sobre uma janela de contexto limitada em vez de um histórico infinito. Para sequências discretas, o modelo de Markov mais simples estima $P(x_t \mid x_{t-1})$ diretamente contando com que frequência cada sucessor aparece após cada contexto — exatamente o princípio por trás dos modelos de linguagem de $n$-gramas que construímos na :numref:`sec_language-model`.

<!--en:93449f23-->
### Estacionariedade

<!--en:26549769-->
Ajustar um único preditor em todos os passos de tempo apoia-se em uma segunda suposição: a de que a *dinâmica* que gera cada elemento a partir de seus predecessores não muda ao longo do tempo. Processos com dinâmica invariante no tempo são chamados de *homogêneos no tempo* — ou, de modo mais flexível e muito mais comum em aprendizado de máquina, *estacionários*. Os próprios valores observados ainda podem flutuar amplamente; o que permanece constante é a distribuição condicional $P(x_t \mid x_{t-m}, \ldots, x_{t-1})$. De maneira crucial, uma regra de transição fixa não obriga os elementos a serem identicamente distribuídos: o final de um documento continua se comportando de forma diferente de seu início porque a mesma regra é avaliada em um contexto distinto. A estacionariedade é o que justifica agrupar exemplos de diferentes partes de uma única sequência, ou de muitas sequências, deslizando uma janela ao longo da série para montar um único conjunto de treinamento compartilhado.

<!--en:53e956e5-->
## Prevendo uma Onda Senoidal Ruidosa

<!--en:b18f8a64-->
Para ver esses conceitos em ação em um cenário no qual conhecemos exatamente a verdade fundamental, vamos ajustar um modelo autorregressivo simples a dados sintéticos e comparar a previsão de um passo à frente com rollouts de múltiplos passos.

<!--en:b283db49-->
### Dados e Modelo

<!--en:0bd5863f-->
Geramos uma série de $T = 1000$ passos de tempo a partir de uma onda senoidal ruidosa, $x_t = \sin(0.01\, t) + \epsilon_t$, em que o ruído aditivo $\epsilon_t \sim \mathcal{N}(0, 0.2^2)$ é sorteado independentemente em cada passo. Nessa frequência, um período completo abrange $2\pi / 0.01 \approx 628$ passos.

<!--en:78791433-->
Instanciar `Data` e traçar `data.x` em função de `data.time` mostra aproximadamente um período e meio da oscilação ruidosa.

<!--en:48f794ca-->
Para transformar essa série em exemplos supervisionados de treinamento, aplicamos a estratégia de janela fixa com comprimento de janela $m$: cada exemplo associa o vetor de características $(x_{t-m}, \ldots, x_{t-1})$ ao rótulo-alvo $y = x_t$. Isso produz $T - m$ exemplos ao todo, uma vez que os primeiros $m$ elementos não dispõem de histórico suficiente e são simplesmente descartados (o preenchimento com zeros é uma alternativa comum). O método `lag_features` constrói toda a matriz de características de uma só vez, com uma coluna por defasagem, e o carregador de dados utiliza os primeiros 600 exemplos — pouco menos de um período completo da onda senoidal — para o treinamento. A :numref:`fig_lag-matrix` mostra a tabela resultante para nossa configuração de $m = 4$ e $T = 1000$.

<!--en:536cd0d5-->
![Características de defasagem e rótulos para $m = 4$ e $T = 1000$. A linha $i$ associa os quatro valores $(x_i, \ldots, x_{i+3})$ ao rótulo $x_{i+4}$, de modo que as 996 linhas terminam em $x_{1000}$. As primeiras 600 linhas são usadas para treinamento e as 396 restantes para validação.](../img/mdl-rnn-lag-matrix.svg)

<!--en:9540c9ec-->
Como preditor, usamos regressão linear ordinária sobre as $m = 4$ características de defasagem — praticamente o modelo autorregressivo mais simples que se pode imaginar.

<!--en:34723083-->
### Previsão de Um Passo à Frente

<!--en:6ce4ef32-->
Começamos pelo caso fácil: prever $\hat{x}_t$ a partir dos $m$ valores precedentes *observados* em cada passo de tempo $t > m$.

<!--en:2049d6a6-->
Sobrepomos as previsões de um passo `onestep_preds` aos rótulos verdadeiros `labels` ao longo de todos os $T - m = 996$ passos de tempo.

<!--en:69295ffa-->
As previsões de um passo acompanham de perto a onda subjacente, mesmo além do passo 600, onde o modelo é avaliado em dados fora de sua divisão de treinamento.

<!--en:679aecbc-->
### Rollout de Múltiplos Passos

<!--en:4e234952-->
Prever múltiplos passos no futuro é consideravelmente mais desafiador. Suponha que as observações parem no passo de tempo $t$ e que desejemos prever $\hat{x}_{t+5}$. Não podemos avaliar diretamente o preditor de um passo, pois $x_{t+1}, \ldots, x_{t+4}$ não foram observados. Em vez disso, realimentamos o modelo com suas próprias previsões como se fossem observações verdadeiras, avançando um passo de tempo por vez:

<!--en:f16e4a8a-->
A partir do quinto passo, o modelo depende exclusivamente de suas próprias previsões anteriores. Chamamos $\hat{x}_{t+k}$ de *previsão de $k$ passos à frente*, e o processo de encadear previsões de um passo adiante de *rollout*. O código abaixo avança o modelo linear a partir de $t = 604$ — o último valor utilizado pela divisão de treinamento — até o final da série.

<!--en:4b2d52cc-->
Em JAX, um laço sobre passos de tempo é um `jax.lax.scan`: ele transporta a janela de um passo ao seguinte e empilha as previsões.

<!--en:bcdfab8c-->
O rollout falha completamente em acompanhar a oscilação: partindo próximo do nível da última janela observada, ele deriva gradualmente rumo a uma constante enquanto a onda verdadeira continua subindo e descendo. Como um modelo com erro de um passo tão baixo pode colapsar de modo tão completo? Inspecionar os pesos aprendidos explica imediatamente o motivo.

<!--en:2f3d04a5-->
Todos os quatro pesos ficam próximos de $1/4$, o que significa que o modelo simplesmente aprendeu a prever a próxima observação como a média das quatro anteriores. Para a previsão de um passo, essa é uma estratégia sensata: a onda senoidal varia no máximo $0.01$ por passo, ao passo que o ruído aditivo tem desvio padrão $0.2$. Tirar a média de quatro medições ruidosas reduz a variância do ruído por um fator de quatro (de $0.04$ para $0.01$), enquanto atrasar em um ou dois passos uma curva de variação lenta introduz viés desprezível. Contudo, quando alimentada com suas próprias saídas, uma média móvel só consegue perpetuar seu nível atual — e, como os pesos somam pouco menos que um, esse nível decai lentamente rumo ao ponto fixo do rollout $b / (1 - \sum_i w_i)$, em que $b$ é o viés (uma razão entre dois números pequenos, de modo que a assíntota exata varia de uma execução para outra). O modelo nunca aprendeu a curvatura da onda senoidal porque o objetivo de um passo mal recompensava isso e, em horizontes longos, essa omissão domina o erro. De forma importante, a linearidade em si não é a culpada. Sem ruído, uma onda senoidal satisfaz a recorrência exata de segunda ordem $x_t = 2\cos(0.01)\, x_{t-1} - x_{t-2}$, de modo que apenas duas defasagens com pesos próximos de $2$ e $-1$ reproduziriam a oscilação indefinidamente. Na presença de ruído, porém, esses pesos amplificariam a variância do ruído em cinco vezes, fazendo com que a minimização do erro quadrático de um passo empurre o ajuste para o cálculo da média (Exercício :exref:`ex_sequence-window-length`).

<!--en:085ddbf8-->
### Crescimento do Erro com o Horizonte

<!--en:405b0864-->
Para medir quão rapidamente a previsão se degrada à medida que o horizonte $k$ cresce, calculamos previsões de $k$ passos à frente partindo simultaneamente de todas as posições válidas da série. A função auxiliar `k_step_pred` mantém uma lista de colunas, com um elemento por índice inicial: ela começa com as $m$ defasagens observadas e, em seguida, anexa cada rodada de previsões calculada a partir das $m$ colunas mais recentes, retornando uma lista cujo elemento de índice $(j-1)^{\textrm{th}}$ contém as previsões de $j$ passos à frente.

<!--en:abe2f551-->
Usando `k_step_pred`, avançamos o modelo treinado em até $k = 64$ passos à frente a partir de cada janela inicial válida em `data.x`.

<!--en:f731a3f8-->
Traçamos agora as curvas de previsão resultantes nos horizontes $k \in \{1, 4, 16, 64\}$ a partir de `preds` para observar como os erros se acumulam com o comprimento do horizonte.

<!--en:a76ee624-->
As previsões de 1 passo e de 4 passos acompanham a série de perto, enquanto a previsão de 16 passos apresenta atraso perceptível e a previsão de 64 passos parece uma cópia da onda deslocada em cerca de 64 passos e visivelmente amortecida em amplitude (com o grau de encolhimento governado pelo quanto a soma dos pesos fica abaixo de um). Podemos quantificar essa degradação pelo erro quadrático médio em relação aos valores observados, usando a variância da série — o erro de uma previsão constante trivial igual à média — como baseline.

<!--en:53c3df48-->
Um passo à frente, o erro quadrático médio fica próximo de $0.05$: a variância irredutível do ruído $0.2^2 = 0.04$ somada à variância residual de ruído $0.01$ na média de quatro observações. O crescimento subsequente com $k$ explica-se quase inteiramente pelo atraso de fase. Como uma previsão de $k$ passos reproduz aproximadamente o nível da série $k$ passos antes, seu erro adicional equivale ao quanto a onda senoidal se desloca ao longo de $k$ passos. Tirando a média sobre a fase $a$ da onda, essa variação quadrática é

<!--en:7fbc9091-->
que resulta em $0.001$ para $k = 4$, $0.013$ para $k = 16$ e $0.20$ para $k = 64$. Somando o piso de referência de $0.05$, obtemos erros previstos de cerca de $0.05$, $0.05$, $0.065$ e $0.25$ — em estreita concordância com nossas medições. Em 64 passos à frente, o erro já é de quatro a seis vezes o erro de um passo e equivale a aproximadamente metade da variância de toda a série.

<!--en:77e3794b-->
Observe uma sutileza importante: nada desse erro decorreu de acúmulo descontrolado. Como o modelo de média amortece tudo o que lhe é realimentado, seu rollout decai suavemente para uma constante em vez de divergir; a previsão de $k$ passos erra o alvo porque a onda verdadeira seguiu adiante, e não porque pequenos erros tenham se composto exponencialmente. De modo mais amplo, um modelo treinado estritamente em um objetivo de um passo aprende apenas o que ajuda um passo à frente. Quando executado em rollout por muitos passos, o desempenho depende de capturar a verdadeira dinâmica subjacente, e uma perda baixa de um passo não oferece nenhuma garantia de que essa dinâmica tenha sido aprendida.

<!--en:519dd121-->
Rollouts de múltiplos passos também enfrentam um segundo modo de falha, mais famoso, que esse modelo linear amortecido não exibe: como cada erro de previsão se torna parte da entrada de todos os passos subsequentes, um modelo que amplifica perturbações em vez de amortecê-las pode se afastar progressivamente da distribuição dos dados. Em modelagem de linguagem, alguns poucos tokens amostrados de forma infeliz podem conduzir um gerador a construções artificiais diferentes de tudo o que foi visto no treinamento, desviando-o do tema ou levando-o a ciclos repetitivos; simuladores físicos aprendidos perdem estabilidade em trajetórias longas praticamente pela mesma razão. Duas estratégias gerais ajudam a mitigar esse descompasso. Durante o treinamento, o modelo pode ser exposto às suas próprias previsões ao lado de históricos verdadeiros, de modo que prefixos imperfeitos deixem de estar fora de distribuição. Na inferência, a regra de decodificação que converte cada distribuição prevista em uma saída concreta pode ser projetada para suprimir escolhas de baixa probabilidade que descarrilam um rollout — tema ao qual retornamos para texto na :numref:`sec_decoding`. Antes disso, porém, precisamos converter texto bruto em uma representação que modelos de sequência consigam processar.

<!--en:30ac03ff-->
## Resumo

<!--en:042a4f01-->
Modelos autorregressivos formulam a modelagem de sequências como predição supervisionada estimando cada elemento a partir de seus predecessores, usando seja uma janela fixa das $m$ observações mais recentes (o princípio por trás dos $n$-gramas), seja um estado latente de tamanho limitado que resume todo o passado (o princípio por trás das redes recorrentes). Pela regra da cadeia da probabilidade, multiplicar as distribuições condicionais de um passo produz um modelo probabilístico completo da sequência, capaz tanto de pontuar quanto de gerar sequências. Ajustar um único modelo em todos os passos de tempo apoia-se na estacionariedade — a suposição de que a regra condicional que gera cada elemento a partir de seu histórico não muda ao longo do tempo. Por fim, alta acurácia em um passo não garante boas previsões em múltiplos passos, porque o treinamento de um passo recompensa apenas características de curto alcance: em nossa onda senoidal ruidosa, um modelo linear de média aproxima-se do piso de ruído de um passo, mas incorre em erro de quatro a seis vezes maior 64 passos à frente, mesmo antes de considerar a deriva cumulativa que afeta modelos cujos erros se amplificam durante rollouts.

<!--en:2294243a-->
## Exercícios

<!--en:e17a120d-->
1. [code] **Comprimento da janela.** `Data` fornece `m=4` características de defasagem e `d2l.LinearRegression` as ajusta.
    1. Aumente `m` e retreine. Quantas observações passadas são necessárias até que o erro de validação pare de melhorar?
    1. Remova o termo de ruído em `Data` e ajuste `m=2`. Compare os dois pesos com $2\cos(0.01)$ e $-1$, e execute o rollout do modelo. Em seguida, restaure o ruído com desvios padrão entre $0.001$ e $0.2$. Em qual nível de ruído os pesos abandonam a curvatura e passam a calcular a média?
   :exlabel:`ex_sequence-window-length`

<!--en:c233aa95-->
1. [code] **Autorregressor não linear.** Substitua `d2l.LinearRegression` por um pequeno MLP sobre as mesmas quatro características de defasagem e retreine, possivelmente por mais épocas. Como mudam as previsões de um passo e de múltiplos passos?

<!--en:738ab061-->
1. [code] **Crescimento do erro com o horizonte.** Para cada $k$, o último elemento da lista retornada por `k_step_pred(model, data.x, data.m, k)` contém as previsões de $k$ passos à frente de `data.x[data.m+k-1:]`.
    1. Para $k \in \{1, 2, 4, \ldots, 256\}$, trace o erro quadrático médio de $k$ passos em função de $k$ em um eixo logarítmico. Onde a curva se inclina para cima, e como essa inflexão se relaciona ao amortecimento das previsões de 16 passos e de 64 passos?
    1. Encontre o menor $k$ no qual o erro quadrático médio de $k$ passos supera a variância da série. O que uma previsão além desse horizonte oferece em comparação com a previsão constante?

<!--en:67a27f26-->
1. [code] **Defasagens dilatadas e em média de blocos.** ● Mantenha quatro características para `d2l.LinearRegression`, mas faça-as alcançar mais longe no passado: uma vez como as defasagens $x_{t-1}, x_{t-2}, x_{t-4}, x_{t-8}$, e outra vez como as quatro médias em blocos $\frac{1}{4}\sum_{i=0}^{3} x_{t-4j+i}$ para $j = 1, \ldots, 4$. Compare seus erros de validação com os obtidos para $m = 4$ e $m = 16$. Qual construção ajuda, e por quê?

<!--en:49cb9c6e-->
1. [code] **Mudança de regime.** ● Substitua o seno único em `Data` por uma série que alterna entre $\sin(0.01\,t)$ e $\sin(0.05\,t)$ a cada 200 passos de tempo, mantendo o ruído aditivo. Assim, ambos os regimes ocorrem tanto nos exemplos de treinamento quanto nos de validação. A série alternada viola a suposição de estacionariedade da :numref:`subsec_stationarity`. Ainda assim, um único modelo linear com $m = 4$ se ajusta a ambos os regimes, e por quê? Reporte o erro de treinamento e de validação para cada regime separadamente e localize as posições ao longo da série onde o ajuste é pior.

<!--en:c2442f26-->
[Discussões](https://d2l.discourse.group/t/113)

<!--en:5e820f28-->
[Discussões](https://d2l.discourse.group/t/114)

<!--en:215d9bd1-->
[Discussões](https://d2l.discourse.group/t/1048)

<!--en:5fe44a9a-->
[Discussões](https://d2l.discourse.group/t/18010)

<!--en:3b45919c-->
Trabalhando com Sequências<br>**autorregressão · janelas fixas vs. estado latente · regra da cadeia · modelos de Markov · estacionariedade · erro de rollout em múltiplos passos**

<!--en:e638d5a8-->
::: {.slide title="Por Que Dados Sequenciais Quebram a Suposição i.i.d."}

<!--en:687ed302-->
[Motivação e Modelo Mental Central]{.kicker}

<!--en:98feba81-->
- **Comprimento variável e ordenação temporal estrita:** um documento, uma forma de onda de fala ou um fluxo de sinais vitais tem comprimento $T$ variável entre exemplos, e permutar a ordem (*“Thank you for your”* $\to$ *“your thank for you”*) destrói seu significado.

<!--en:bdd78ab7-->
- **Dependência estatística interna:** embora trajetórias distintas possam ser sorteadas independentemente, elementos consecutivos $x_t$ *dentro* de uma sequência dependem fortemente de seu prefixo $x_{<t} = (x_1, \ldots, x_{t-1})$.

<!--en:d1c851ad-->
- **A lacuna da previsão em múltiplos passos:** em $x_t = \sin(0.01t) + \epsilon_t$, um modelo linear sobre 4 valores passados atinge MSE de 1 passo quase ótimo ($\approx 0.05$), mas falha ao ser estendido em rollout por 64 passos à frente (MSE $\approx 0.25$).

<!--en:c7598575-->
::: {.slide title="Taxonomia de Problemas de Aprendizado em Sequências"}

<!--en:b245e065-->
[Formulação do Problema]{.kicker}

<!--en:830718db-->
- **Mapeamentos supervisionados em sequências:** tarefas podem mapear uma sequência de comprimento variável em uma única categoria (**sequência para rótulo**), expandir uma entrada fixa em uma sequência (**fixo para sequência**) ou transduzir uma sequência de entrada $\mathbf{x}_{1:T}$ em uma sequência-alvo não alinhada $\mathbf{y}_{1:T'}$ (**sequência para sequência**).

<!--en:332639bb-->
- **Estimação de densidade não supervisionada:** modelar a probabilidade conjunta $P(x_1, \ldots, x_T)$ exige **zero rótulos externos**, pois cada elemento $x_t$ serve como alvo supervisionado para seu próprio prefixo $x_{<t}$.

<!--en:788e499d-->
- **Dupla utilidade:** uma distribuição conjunta sobre sequências permite tanto classificar candidatos por verossimilhança (p. ex., reavaliação em ASR) quanto realizar geração ancestral.

<!--en:710ee506-->
::: {.slide title="Previsão Autorregressiva e Prefixos Crescentes"}

<!--en:2a007293-->
[Modelos Autorregressivos]{.kicker}

<!--en:950f935f-->
- **Por que “autorregressivo”:** tanto as características condicionantes $x_{<t}$ quanto o alvo de regressão $x_t$ provêm *exatamente da mesma* série subjacente.

<!--en:6de9991f-->
- **O obstáculo da dimensão variável:** em $t = 2$, $x_{<2}$ tem 1 característica; em $t = 500$, $x_{<500}$ tem 499 características. Preditores de entrada fixa exigem dimensão de características constante.

<!--en:aabfae73-->
- **Duas estratégias de compressão:** **truncar** $x_{<t}$ em uma janela fixa de $m$ passos recentes ou atualizar um **estado latente recursivo** $\mathbf{h}_{t-1}$.

<!--en:db51337e-->
::: {.slide title="Janelas Fixas vs. Estado Autorregressivo Latente"}

<!--en:8b8c5735-->
[Duas Estratégias de Compressão]{.kicker}

<!--en:4857d85a-->
Ambas as estratégias formulam a previsão de sequências como predição de entrada fixa, diferindo na forma como delimitam a memória:

<!--en:3da4c77d-->
- **Estratégia 1 — janela fixa de $m$ passos:** condicionar estritamente às $m$ observações mais recentes $(x_{t-m}, \ldots, x_{t-1})$ e descartar $x_{\le t-m-1}$:
  $$\hat{x}_t = f(x_{t-m}, \ldots, x_{t-1})$$
  Simples e paralelizável em todos os $t$, mas impõe um **horizonte rígido de memória** de $m$ passos (a base dos modelos de $n$-gramas).

<!--en:d0dbbf59-->
- **Estratégia 2 — resumo autorregressivo latente:** manter um vetor de dimensão fixa $\mathbf{h}_t \in \mathbb{R}^h$ atualizado recursivamente a cada passo:
  $$\mathbf{h}_t = g(\mathbf{h}_{t-1}, x_t)$$
  As previsões leem $\hat{x}_{t+1} = f(\mathbf{h}_t)$, resumindo históricos arbitrariamente longos em espaço $O(1)$ (a base das RNNs e dos modelos de espaço de estados).

<!--en:bf490b9c-->
::: {.slide title="A Regra da Cadeia Fatora Probabilidades Conjuntas de Sequências"}

<!--en:bbdb2912-->
[Fundamento Probabilístico]{.kicker}

<!--en:fe68b496-->
- **Equivalência exata:** modelar condicionais de um passo $P(x_t \mid x_{<t})$ especifica completamente a probabilidade conjunta sobre toda a sequência.

<!--en:3e497fd3-->
- **Pontuação no domínio logarítmico:** multiplicar centenas de probabilidades em $(0, 1)$ causa underflow em `float32` para $0.0$; em vez disso, somamos log-probabilidades $\sum_{t=1}^T \log P(x_t \mid x_{<t})$.

<!--en:b64a6cf9-->
- **Ordenação causal da esquerda para a direita:** fatorar avançando no tempo alinha-se à causalidade física e viabiliza a amostragem ancestral passo a passo.

<!--en:a3ae875f-->
::: {.slide title="A Condição de Markov: Horizontes de Memória Limitados"}

<!--en:1964c03e-->
[Suposições Estatísticas]{.kicker}

<!--en:e4ff6f51-->
- **Condição de Markov de ordem $m^\textrm{th}$:** o futuro $x_t$ é condicionalmente independente do passado distante $x_{\le t-m-1}$ dadas as $m$ observações mais recentes.

<!--en:9d2ab183-->
- **Caso de primeira ordem ($m = 1$):** cada elemento depende unicamente de seu predecessor imediato, $P(x_{1:T}) = P(x_1)\prod_{t=2}^T P(x_t \mid x_{t-1})$.

<!--en:feea4588-->
- **Aproximação vs. tratabilidade:** a linguagem natural nunca é estritamente markoviana, mas janelas limitadas tornam tabelas de contagem e modelos de contexto finito tratáveis.

<!--en:ab249fe0-->
::: {.slide title="Estacionariedade: Dinâmica de Transição Homogênea no Tempo"}

<!--en:1964c03e-2-->
[Suposições Estatísticas]{.kicker}

<!--en:051b6129-->
- **Lei condicional invariante no tempo:** ajustar um *único* preditor compartilhado $f$ em todos os passos $t \in \{m+1, \ldots, T\}$ supõe que a distribuição de transição $P(x_t \mid x_{t-m:t-1})$ não deriva com $t$.

<!--en:66ff44fe-->
- **Dinâmica estacionária vs. valores em evolução:** uma regra de transição fixa *não* obriga a marginal $P(x_t)$ a permanecer constante — o parágrafo final de um romance difere de sua linha de abertura porque a mesma regra é avaliada em um contexto diferente.

<!--en:9b988ba7-->
- **Agrupamento de janelas deslizantes:** a estacionariedade justifica extrair $T - m$ pares de treinamento de uma única trajetória de comprimento $T$.

<!--en:f6b56d59-->
::: {.slide title="Benchmark Sintético: Uma Onda Senoidal Ruidosa"}

<!--en:49abe507-->
[Experimento Controlado com Verdade Fundamental]{.kicker}

<!--en:fea9fcac-->
Para testar a autorregressão de janela fixa quando a dinâmica verdadeira é conhecida analiticamente, geramos $T = 1000$ passos de uma onda senoidal ruidosa com período $2\pi / 0.01 \approx 628$ passos:

<!--en:4a2054ca-->
- **Processo gerador dos dados:**
  $$x_t = \sin(0.01\,t) + \epsilon_t, \qquad \epsilon_t \stackrel{\textrm{i.i.d.}}{\sim} \mathcal{N}(0, 0.2^2)$$

<!--en:a840cb28-->
- **Escala sinal–ruído:** a onda sem ruído muda no máximo $0.01$ por passo ($|\cos(0.01t)| \cdot 0.01 \le 0.01$), ao passo que o ruído branco aditivo tem desvio padrão $\sigma = 0.2$ ($20\times$ maior que o incremento de sinal em um passo) e variância irredutível $\sigma^2 = 0.04$.

<!--en:7594587e-->
- **Divisão treino/validação:** as primeiras `num_train = 600` janelas (~1 período completo) formam o conjunto de treinamento; as janelas restantes testam a previsão fora da amostra.

<!--en:052fda9f-->
::: {.slide title="Transformando uma Série Temporal em Janelas Deslizantes de Defasagem"}

<!--en:f04c6d25-->
[Construção Supervisionada de Características]{.kicker}

<!--en:da2c398e-->
- **Empilhamento vetorizado de defasagens:** fatiar quatro vistas deslocadas de `self.x` constrói a matriz de características $(T - m) \times m = 996 \times 4$ pareada com a coluna-alvo $\mathbf{y} \in \mathbb{R}^{996 \times 1}$.

<!--en:3aad966d-->
- **Divisão cronológica:** as linhas $1\text{--}600$ ($t = 5\text{--}604$) treinam o modelo; as linhas $601\text{--}996$ ($t = 605\text{--}1000$) avaliam a previsão fora da amostra.

<!--en:b9f0c7f3-->
::: {.slide title="Treinando um Autorregressor Linear em Quatro Defasagens"}

<!--en:2a3892d1-->
[Modelo e Configuração da Avaliação de Um Passo]{.kicker}

<!--en:523c29c2-->
Ajustamos um modelo de regressão linear ordinária $\hat{x}_t = w_1 x_{t-4} + w_2 x_{t-3} + w_3 x_{t-2} + w_4 x_{t-1} + b$ minimizando o erro quadrático médio de 1 passo ao longo de 5 épocas do SGD em minilotes ($\eta = 0.01$, tamanho de lote $16$):

<!--en:3a05e635-->
**Protocolo de avaliação de um passo:** em `onestep_preds = model(features)`, cada previsão $\hat{x}_t$, mesmo na região de validação $t > 604$, é condicionada aos quatro valores **verdadeiros observados** $(x_{t-4}, x_{t-3}, x_{t-2}, x_{t-1})$ do conjunto de dados.

<!--en:91b01761-->
::: {.slide title="Previsões de Um Passo à Frente Acompanham a Verdade Fundamental"}

<!--en:2677fb3c-->
[Resultados de Um Passo à Frente]{.kicker}

<!--en:39032e4e-->
Condicionado às quatro medições precedentes verdadeiras em cada passo, o modelo linear acompanha com precisão a onda senoidal subjacente tanto na divisão de treinamento quanto na de validação:

<!--en:a8a43f4c-->
- **Suavização de ruído quase ótima em 1 passo:** ao longo de toda a trajetória $t \in [5, 1000]$, as previsões de 1 passo (curva tracejada magenta) suavizam as flutuações gaussianas de $\sigma = 0.2$ e seguem a fase verdadeira da onda.

<!--en:f92da609-->
- **Generalização além de $t = 604$:** como a dinâmica de transição da onda senoidal é estacionária, a regra linear ajustada nos primeiros 600 passos transfere-se diretamente para os passos $605\text{--}1000$ sempre que janelas de defasagem verdadeiras são fornecidas.

<!--en:77ea5e75-->
::: {.slide title="Rollout de Múltiplos Passos: Realimentando as Previsões"}

<!--en:07de0500-->
[Mecânica do Rollout Autorregressivo]{.kicker}

<!--en:220bbe27-->
Quando as observações verdadeiras cessam em $t = 604$, prever $\hat{x}_{605}, \ldots, \hat{x}_{1000}$ exige um **rollout** autorregressivo que substitui cada valor previsto $\hat{x}_{t+k}$ na janela de entrada de todos os passos subsequentes:

<!--en:af5894b8-->
- **Horizonte autocondicionado:** no passo $t + m + 1$ ($k = 5$ para $m = 4$), restam zero observações verdadeiras na janela; o modelo opera puramente sobre suas próprias saídas.

<!--en:2bcd2a8d-->
::: {.slide title="Falha Catastrófica do Rollout Além do Passo 604"}

<!--en:075d484e-->
[Resultados do Rollout de Múltiplos Passos]{.kicker}

<!--en:9fbe045a-->
Apesar de seu baixo erro de validação em 1 passo, avançar exatamente o mesmo modelo linear a partir de $t = 604$ sem novas observações falha por completo em reproduzir a onda senoidal:

<!--en:0651c91c-->
- **Ausência de oscilação:** partindo do nível da última janela observada $(x_{601}, x_{602}, x_{603}, x_{604})$, a curva de rollout (magenta) nunca se curva para cima ou para baixo junto com a onda.

<!--en:cef9d610-->
- **Decaimento exponencial lento para um ponto fixo:** em vez de oscilar com período $628$, a trajetória se achata imediatamente e deriva monotonicamente rumo a uma assíntota constante enquanto a série verdadeira completa mais meio ciclo.

<!--en:c02ec21d-->
::: {.slide title="Por Que o MSE de Um Passo Aprende uma Média Móvel"}

<!--en:af04a726-->
[Diagnóstico Estatístico da Falha]{.kicker}

<!--en:dccbba4f-->
- **O MSE de 1 passo recompensa o cálculo da média do ruído:** pesos $w_i \approx 0.25$ reduzem a variância do ruído branco em quatro vezes ($\sigma^2/4 = 0.01$) com viés de fase de 1 passo desprezível ($\sim 10^{-4}$).

<!--en:4781faeb-->
- **Por que o MSE de 1 passo rejeita o oscilador verdadeiro:** a recorrência exata sem ruído $x_t = 2\cos(0.01)x_{t-1} - x_{t-2}$ amplifica a variância do ruído em $5\times$ ($5\sigma^2 = 0.20$).

<!--en:552b06d7-->
- **Colapso do rollout em ponto fixo:** alimentada com suas próprias saídas, uma média móvel não consegue oscilar e decai para $x^* = b / (1 - \sum w_i)$.

<!--en:193ff8de-->
::: {.slide title="Rollout Vetorizado de k Passos à Frente em Todos os Inícios"}

<!--en:2e30c887-->
[Medindo a Degradação ao Longo dos Horizontes]{.kicker}

<!--en:b7c339bf-->
Para medir a qualidade da previsão em função do horizonte de antecedência $k \in \{1, 4, 16, 64\}$, `k_step_pred` avança o modelo por $k$ passos simultaneamente a partir de todos os índices iniciais válidos da série:

<!--en:618dd095-->
- **Atraso de fase e amortecimento de amplitude:** em $k = 1$ e $k = 4$, as previsões acompanham a onda; em $k = 16$ e $k = 64$, a previsão torna-se uma cópia visivelmente amortecida da série, atrasada em $\approx k$ passos de tempo.

<!--en:5197faa4-->
::: {.slide title="Crescimento Analítico do Erro por Atraso de Fase com o Horizonte k"}

<!--en:a6dd649e-->
[Análise Quantitativa de Horizonte]{.kicker}

<!--en:735308f8-->
Como a média móvel de 4 defasagens prevê aproximadamente o nível da série $k$ passos antes ($\hat{x}_{t+k} \approx \sin(0.01\,t)$), seu MSE de $k$ passos é igual ao piso de ruído de referência de 1 passo ($0.05$) somado à distância quadrática média percorrida pela onda senoidal ao longo de $k$ passos:

<!--en:9f022884-->
**Dois modos distintos de falha em rollout:**

<!--en:039a7e74-->
1. **Descompasso do objetivo de curto horizonte (visto aqui):** o modelo de média *amortece* perturbações ($\sum w_i < 1$), de modo que os erros não explodem; na verdade, o treinamento de 1 passo nunca recompensou aprender a curvatura necessária em $k = 64$.

<!--en:8d6e4f7c-->
2. **Deriva cumulativa em rollout (viés de exposição):** em modelos que *amplificam* perturbações (como geradores autorregressivos de texto ou simuladores físicos), o erro de previsão de cada passo desloca a distribuição de entrada no passo $t+1$, fazendo os erros se acumularem rapidamente em rollouts longos.

<!--en:823b1d97-->
::: {.slide title="Teste de Conceitos: Autorregressão e Dinâmica de Rollout"}

<!--en:929b7671-->
[Teste de Conceitos]{.kicker}

<!--en:e2b5af37-->
Resolva estes três cálculos para verificar seu domínio sobre a fatoração autorregressiva e o comportamento em rollout:

<!--en:e3b85cfc-->
1. **Regra da cadeia vs. fatoração de Markov:** escreva a fatoração exata de 4 passos de $P(x_1, x_2, x_3, x_4)$ sob (a) a regra geral da cadeia e (b) um modelo de Markov de ordem $2^\textrm{nd}$ ($m = 2$). Qual fator muda?

<!--en:5d5545be-->
2. **Limite exato do rollout por média móvel:** suponha que um modelo linear de 4 defasagens tenha pesos exatos $w_1 = w_2 = w_3 = w_4 = 1/4$ e viés $b = 0$, e que os últimos 4 valores observados sejam $(0.2, 0.4, 0.6, 0.8)$. Qual é a previsão de 1 passo $\hat{x}_{t+1}$, e para qual constante exata o rollout infinito converge?

<!--en:b0efc6ac-->
3. **Contrapartida entre ruído e curvatura:** se reduzirmos o desvio padrão do ruído de $\sigma = 0.2$ para $\sigma = 0$ e ajustarmos $m = 2$ defasagens, quais pesos $(w_1, w_2)$ sobre $(x_{t-2}, x_{t-1})$ a regressão linear aprenderá, e como seu rollout de 400 passos se comportará?

<!--en:557b98b6-->
**Respostas:**

<!--en:fbcd49f1-->
1. **(a)** $P(x_1)\,P(x_2 \mid x_1)\,P(x_3 \mid x_1, x_2)\,P(x_4 \mid x_1, x_2, x_3)$. **(b)** Apenas o quarto fator muda, descartando $x_1$ para se tornar $P(x_4 \mid x_2, x_3)$.

<!--en:4a1b7476-->
2. **$\hat{x}_{t+1} = 0.5$** (revertendo imediatamente a tendência de alta). Como $x_{t-3} + 2x_{t-2} + 3x_{t-1} + 4\hat{x}_t$ é um invariante conservado sob $\hat{x}_t = \frac{1}{4}\sum_{i=1}^4 x_{t-i}$, o rollout converge para $(1(0.2) + 2(0.4) + 3(0.6) + 4(0.8)) / 10 = 6.0 / 10 = 0.60$.

<!--en:2c0b1dc6-->
3. **Pesos exatos do oscilador:** com $\sigma = 0$, $w_1 = -1$ (sobre $x_{t-2}$) e $w_2 = 2\cos(0.01) \approx 1.9999$ (sobre $x_{t-1}$), alcançando erro zero em 1 passo e oscilando perfeitamente para sempre durante o rollout.

<!--en:292a1eaf-->
::: {.slide title="Resumo: Conceitos Essenciais em Modelagem de Sequências"}

<!--en:408fcbdb-->
[Principais Conclusões da Seção]{.kicker}

<!--en:aab36ff3-->
| Conceito | Forma matemática | Propriedade central / complexidade | Armadilha prática |

<!--en:42240681-->
| **Fatoração pela regra da cadeia** | $P(x_{1:T}) = \prod_{t=1}^T P(x_t \mid x_{<t})$ | Exata para qualquer distribuição conjunta; pontue via $\sum_t \log P(x_t \mid x_{<t})$ | Produto direto $\prod_t P(x_t \mid x_{<t})$ sofre underflow em `float32` em sequências longas |

<!--en:6d50482b-->
| **AR de Markov em janela fixa** | $P(x_t \mid x_{<t}) = P(x_t \mid x_{t-m:t-1})$ | Largura de entrada fixa $m$; paralelizável em todas as $T - m$ janelas | Cegueira total a dependências a mais de $m$ passos no passado |

<!--en:7d934a30-->
| **Estado autorregressivo latente** | $\mathbf{h}_t = g(\mathbf{h}_{t-1}, x_t)$, $\hat{x}_{t+1} = f(\mathbf{h}_t)$ | Dimensão de estado $O(1)$ igual a $h$ resume prefixo ilimitado $x_{\le t}$ | Dependência sequencial de atualização em $t$; gargalo de estado com perdas |

<!--en:de4e056b-->
| **Estacionariedade (homogeneidade temporal)** | $P(x_t \mid x_{t-m:t-1})$ independente de $t$ | Justifica agrupar janelas deslizantes de todo $t$ em um único conjunto de dados | Falha sob mudanças de regime se a dinâmica de transição derivar no tempo |

<!--en:db60c7d2-->
| **Rollout de 1 passo vs. $k$ passos** | $\hat{x}_{t+k} = f(\hat{x}_{t+k-m}, \ldots, \hat{x}_{t+k-1})$ | Após $k > m$ passos, o preditor opera apenas sobre entradas autogeradas | Baixa perda de 1 passo recompensa suavização local de ruído em detrimento da dinâmica de longo alcance |
