<!--en:d8eab9a9-->
# Camadas de Normalização

<!--en:e56249eb-->
Quando treinamos a LeNet na :numref:`sec_lenet`, a taxa de aprendizado que funcionava suavemente para um MLP falhou: em 0.1, a acurácia de validação permaneceu no nível do acaso por várias épocas e alcançou apenas cerca de 73% após dez épocas, obrigando-nos a aumentar a taxa de aprendizado em vinte vezes, para 2.0, e treinar por 30 épocas para atingir ~89%. Encontramos a mesma fragilidade na :numref:`sec_blocks`, em que uma taxa de aprendizado de pico de 0.1 treinou a VGG de forma limpa, mas fez a NiN e a GoogLeNet estagnarem ou divergirem. Uma rede de cinco camadas não deveria ser tão sensível ao tamanho do passo. Por que a taxa de aprendizado utilizável depende de modo tão delicado da arquitetura, e podemos inserir uma camada dentro da rede para eliminar essa fragilidade?

<!--en:e8b34625-->
A causa raiz é a deriva nas escalas de sinais e gradientes à medida que se propagam em profundidade. Cada uma das quatro camadas sigmoides da LeNet reduz os gradientes retropropagados por pelo menos um fator de $1/4$, deixando as primeiras camadas com atualizações minúsculas em comparação com as posteriores, de modo que nenhuma taxa de aprendizado única serve para a rede inteira. Aumentar a profundidade agrava o problema porque cada camada reescalona as ativações que entram na seguinte. Embora ativações ReLU e inicialização cuidadosa (:numref:`subsec_he_init`) equilibrem a variância das ativações no passo zero, nada mantém essas escalas alinhadas depois que as atualizações por gradiente começam a mover os pesos.

<!--en:e37f2d69-->
A *normalização em lote* :cite:`Ioffe.Szegedy.2015` resolve isso dinamicamente ao longo de todo o treinamento. Posicionada logo antes da não linearidade de uma camada, ela padroniza cada característica usando a média e a variância do minilote atual e, em seguida, aplica uma escala e um deslocamento aprendidos. Essa transformação simples estabiliza tanto as ativações na passagem direta quanto os gradientes na passagem reversa, além de tornar cada camada normalizada invariante ao reescalonamento dos pesos. Como observaremos a seguir, adicionar normalização em lote permite que a LeNet treine de forma limpa não apenas na taxa de aprendizado do MLP, mas ao longo de uma faixa de 300 vezes nos tamanhos de passo. Junto com as conexões residuais da próxima seção, a normalização em lote viabilizou redes com mais de cem camadas de profundidade — embora os pesquisadores ainda debatam os mecanismos exatos por trás de todo o seu poder empírico. Contudo, como a normalização em lote acopla os exemplos dentro de um minilote, seu desempenho degrada quando os minilotes são muito pequenos; na segunda metade desta seção introduzimos a *normalização de camada* e a *normalização em grupo*, que normalizam cada exemplo individualmente.

<!--en:22ec41e3-->
## Normalização em Lote

<!--en:8b3ff613-->
### Padronizando sobre um Minilote

<!--en:e224ffde-->
Considere uma única característica de pré-ativação calculada por uma camada totalmente conectada sobre um minilote $\mathcal{B}$ de $m$ exemplos, produzindo valores escalares $x_1, \ldots, x_m$. A normalização em lote calcula sua média amostral e sua variância amostral sobre o minilote,

<!--en:3cc0f4e3-->
e transforma cada valor segundo

<!--en:14583b99-->
A fração padroniza a característica sobre o minilote para média zero e variância $\hat{\sigma}^2_\mathcal{B} / (\hat{\sigma}^2_\mathcal{B} +
\epsilon)$, ligeiramente abaixo de 1. A pequena constante $\epsilon > 0$ (tipicamente $10^{-5}$) protege contra divisão por zero sempre que todos os elementos do minilote coincidem. Em uma camada com múltiplas características, cada característica é normalizada de forma independente usando sua própria média e variância no minilote.

<!--en:8a3b4680-->
Como verificação concreta, os quatro valores $(2, 4, 6, 8)$ têm média 5 e variância $(9 + 1 + 1 + 9)/4 = 5$, padronizando-se (a menos de $\epsilon$) para $(x_i - 5)/\sqrt{5} \approx (-1.34, -0.45, 0.45, 1.34)$. Observe que $(20, 40, 60, 80)$ e $(102, 104, 106, 108)$ são mapeados exatamente nos mesmos quatro números: a padronização remove tanto a escala arbitrária quanto o deslocamento da característica de entrada.

<!--en:9120362f-->
Média zero e variância unitária, porém, não são necessariamente ideais para toda função de ativação subsequente: uma sigmoide, por exemplo, comporta-se de modo quase linear sobre entradas de variância unitária. Para restaurar total liberdade de representação, a :eqref:`eq_batchnorm` introduz uma *escala* aprendível $\gamma$ e um *deslocamento* aprendível $\beta$ para cada característica, inicializados com $\gamma = 1$ e $\beta = 0$ e treinados junto com os pesos da rede. Como definir $\gamma$ e $\beta$ iguais ao desvio padrão e à média reais do conjunto de dados recupera a característica original não normalizada (a menos de flutuações amostrais do minilote), a normalização em lote não reduz o poder expressivo da rede.

<!--en:b651f2b7-->
### Invariância de Escala

<!--en:cf7aaf74-->
Remover a escala das características produz dois efeitos poderosos sobre a otimização. O primeiro é imediato e explica diretamente como a normalização em lote resgata a LeNet: sempre que uma característica varia muito pouco ao longo de um minilote (por exemplo, após passar por sigmoides saturantes concentradas perto de $1/2$), dividir por seu pequeno desvio padrão $\hat{\sigma}_\mathcal{B}$ restaura a variância unitária na passagem direta e, pela regra da cadeia, amplifica seu gradiente retropropagado pelo mesmo fator $1/\hat{\sigma}_\mathcal{B}$. Tanto sinais evanescentes quanto gradientes evanescentes são reescalonados automaticamente.

<!--en:23531496-->
O segundo efeito é mais sutil e atua sobre os próprios pesos da camada. Escreva $x_i = \mathbf{w}^\top \mathbf{h}_i + b$ para a pré-ativação do exemplo $i$. Multiplicar $\mathbf{w}$ e $b$ por qualquer constante positiva $a > 0$ multiplica cada $x_i$, sua média e seu desvio padrão por $a$, mantendo inalterada a saída normalizada (desprezando $\epsilon$):

<!--en:a30e3f63-->
Consequentemente, a perda depende apenas da *direção* de $\mathbf{w}$, e não de sua norma euclidiana. Diferenciando ambos os lados em relação a $\mathbf{w}$, verifica-se que o gradiente em $a \mathbf{w}$ é igual a $1/a$ vezes o gradiente em $\mathbf{w}$ :cite:`Ioffe.Szegedy.2015`: pesos pequenos recebem gradientes maiores, enquanto pesos grandes recebem gradientes menores.

<!--en:e2a9f2c0-->
Considere o que acontece se escolhermos uma taxa de aprendizado $\eta$ excessivamente agressiva. Como a perda é constante ao longo do raio radial de $\mathbf{w}$, o gradiente $\mathbf{g}$ é ortogonal a $\mathbf{w}$, de modo que cada passo do SGD aumenta estritamente a norma dos pesos: $\|\mathbf{w} - \eta \mathbf{g}\|^2 = \|\mathbf{w}\|^2 + \eta^2 \|\mathbf{g}\|^2$. Um passo excessivamente grande infla $\|\mathbf{w}\|$ rapidamente, o que por sua vez encolhe todos os gradientes subsequentes pelo mesmo fator — criando um ciclo embutido de retroalimentação autoestabilizante para taxas de aprendizado grandes :cite:`Arora.Li.Lyu.2019`.

<!--en:c1c22d9c-->
Tenha em mente as ressalvas dessa análise. Estritamente falando, ela supõe SGD puro sem decaimento de pesos (sob decaimento de pesos, as normas dos pesos atingem um equilíbrio em que o crescimento radial pelo gradiente compensa a contração do decaimento); aplica-se apenas a camadas imediatamente seguidas por normalização (e não à camada final de saída de um classificador); e não pode impedir a divergência nos primeiríssimos passos antes que as normas dos pesos cresçam. Mesmo com essas ressalvas, a invariância de escala fornece nossa explicação mais clara de por que redes normalizadas toleram faixas muito mais amplas de taxas de aprendizado.

<!--en:5a5aaace-->
### Camadas Totalmente Conectadas e Convolucionais

<!--en:6e69d93b-->
Em uma camada totalmente conectada com pesos $\mathbf{W}$, viés $\mathbf{b}$ e não linearidade $\phi$, a normalização em lote é posicionada entre a transformação afim e a função de ativação, conforme proposto por :citet:`Ioffe.Szegedy.2015`:

<!--en:5692d9dc-->
Aqui cada unidade de saída é tratada como uma característica separada com sua própria média no minilote, variância, $\gamma_j$ e $\beta_j$.

<!--en:0b65ca2f-->
Em uma camada convolucional, a normalização em lote respeita a equivariância à translação tratando cada *canal* de saída como uma única característica, calculando uma única média e variância tanto sobre os $m$ exemplos do minilote *quanto* sobre todas as $p \times q$ posições espaciais ($m \cdot p \cdot q$ valores por canal). Na primeira camada convolucional da LeNet (6 canais de $28 \times 28$ com tamanho de lote 128), as estatísticas de cada canal agregam $128 \cdot 28 \cdot 28 = 100{,}352$ elementos — muito mais estáveis do que os 128 elementos por unidade em uma camada densa. Cada canal também compartilha um único escalar $\gamma$ e $\beta$ por todas as coordenadas espaciais para que a camada normalizada permaneça equivariante a deslocamentos.

<!--en:8ac5cc0f-->
### Treinamento e Predição

<!--en:875adeaa-->
No momento da inferência, um modelo em produção frequentemente avalia uma imagem por vez, e sua predição para uma dada entrada precisa ser determinística em vez de depender de quaisquer outras imagens que porventura compartilhem seu minilote. A normalização em lote opera, portanto, em dois modos distintos. No *modo de treinamento*, ela normaliza usando as estatísticas do minilote atual como na :eqref:`eq_batchnorm`, enquanto atualiza médias móveis exponenciais $\hat{\mu}$ e $\hat{\sigma}^2$ (inicializadas com 0 e 1) após cada passo:

<!--en:07007bfa-->
O *decaimento* $\rho$ governa a janela efetiva dessas estatísticas móveis: um minilote de $k$ passos atrás recebe peso $(1 - \rho)\rho^k$. Em $\rho = 0.9$, os pesos caem pela metade aproximadamente a cada sete passos, calculando a média sobre aproximadamente os $1/(1 - \rho) = 10$ minilotes mais recentes (entre os 469 minilotes de tamanho 128 por época do Fashion-MNIST). No *modo de predição*, a camada congela essas estimativas móveis e normaliza cada entrada com elas, reduzindo a normalização em lote a uma transformação afim fixa e determinística. Assim como o dropout (:numref:`sec_dropout`), a normalização em lote comporta-se de maneira diferente durante o treinamento e a avaliação.

<!--en:7fa1e9f4-->
Cuidado com uma notória inconsistência de API entre bibliotecas: alguns frameworks chamam o parâmetro $\rho$ de `momentum`, enquanto outros chamam $1 - \rho$ de `momentum` — e nenhum dos dois tem qualquer relação com o momento de otimização. Ao longo deste capítulo padronizamos $\rho = 0.9$ e $\epsilon = 10^{-5}$, passando-os explicitamente sempre que os padrões de um framework diferirem.

<!--en:6275dcac-->
## Implementação do Zero

<!--en:82349654-->
Abaixo, `batch_norm` implementa tanto a :eqref:`eq_batchnorm` quanto a :eqref:`eq_bn_running` nos modos de treinamento e de predição, para entradas totalmente conectadas (2D) e convolucionais (4D).

<!--en:36418d60-->
As imagens são armazenadas como (exemplos, canais, altura, largura), de modo que o eixo de canais é 1.

<!--en:739885b6-->
As imagens são armazenadas como (exemplos, altura, largura, canais), de modo que o eixo de canais é o último.

<!--en:de3e3273-->
Envolver `batch_norm` em uma camada `BatchNorm` requer rastrear dois tipos distintos de estado: parâmetros aprendíveis (`gamma` e `beta`) atualizados pelo otimizador, e buffers não treináveis (`moving_mean` e `moving_var`) que o otimizador ignora, mas que o módulo ainda salva em disco e transfere para as GPUs junto com seus pesos.

<!--en:dcb6990a-->
`autograd.is_training()` é verdadeiro dentro de `autograd.record()` (o Trainer grava cada passo de treinamento), de modo que o modo não precisa de um indicador próprio. As estimativas móveis são parâmetros com `grad_req='null'`, que não recebem gradiente.

<!--en:1716b73d-->
`register_buffer` registra um tensor que `model.to(device)` move e `state_dict()` salva, mas que `parameters()` não retorna. O atributo `self.training` é definido por `model.train()` e `model.eval()`, que o Trainer chama antes do treinamento e da validação.

<!--en:02781d76-->
`add_weight(..., trainable=False)` cria variáveis que a camada salva, mas que o otimizador ignora. O Keras passa `training=True` para `call` durante os passos de treinamento.

<!--en:b37493b3-->
O NNX mantém as estimativas móveis em variáveis `BatchStat`, que o otimizador ignora por atualizar apenas objetos `Param`. O Trainer cria uma visão de treinamento do modelo com `deterministic=False` e uma visão de predição com `deterministic=True`; `set_view` recebe esse indicador.

<!--en:41d61185-->
Para verificar nossa implementação do zero, executamos tanto `BatchNorm` quanto a camada nativa do framework (cada qual com $\rho = 0.9$ e $\epsilon = 10^{-5}$) em um mesmo minilote de 128 mapas de características de seis canais e $28 \times 28$, sorteados com média 2 e desvio padrão 3. Abaixo verificamos que todo canal de saída tem média 0 e variância 1, que nossa saída coincide com a camada nativa do framework e que as médias móveis são atualizadas corretamente após um passo.

<!--en:a9c1549e-->
Cada canal tem agora média zero e variância unitária a menos de arredondamento em precisão simples, e nossa implementação coincide com a camada nativa dentro de $10^{-6}$. Após um único minilote, as médias móveis avançaram uma fração $1 - \rho = 0.1$ do caminho entre 0 e a média 2 do minilote.

<!--en:867943c9-->
`nn.BatchNorm2d(6)` usa o padrão `momentum=0.1` do PyTorch, que corresponde ao nosso $\rho = 0.9$.

<!--en:43014826-->
## LeNet com Normalização em Lote

<!--en:a445abe5-->
Voltemos agora à LeNet (:numref:`sec_lenet`) para colocar a normalização em lote à prova. Mantendo exatamente a mesma inicialização de Xavier, `BNLeNet` insere uma camada nativa de normalização em lote após cada uma das quatro camadas ocultas da LeNet (as convoluções de 6 e 16 canais e as camadas densas de 120 e 84 unidades), imediatamente antes de cada ativação sigmoide. Observe que desativamos os vieses nessas quatro camadas: subtrair a média do minilote cancela por completo qualquer viés aditivo imediatamente anterior à normalização em lote, enquanto $\beta$ assume seu papel. Ao longo de todas as $6 + 16 + 120 + 84 = 226$ características normalizadas, trocar 226 vieses por 226 pares $(\gamma, \beta)$ adiciona apenas 226 parâmetros treináveis aos 61 706 da LeNet.

<!--en:6a087edb-->
`BatchNorm` do Gluon usa por padrão `momentum=0.9`, que corresponde a $\rho$, e `epsilon=1e-5`. `init.Xavier()` sorteia os pesos das camadas convolucionais e densas da distribuição uniforme de Xavier e mantém a escala e o deslocamento de cada camada de normalização em lote em 1 e 0.

<!--en:42205d61-->
`LazyBatchNorm2d` normaliza cada canal de uma entrada de quatro eixos e `LazyBatchNorm1d` cada característica de uma entrada de dois eixos. Seus padrões, `momentum=0.1` e `eps=1e-5`, correspondem ao nosso $\rho = 0.9$ e $\epsilon$. `BNLeNet` reutiliza `weight_init` da LeNet; apenas a camada de saída tem um viés para ser zerado.

<!--en:5733f14b-->
`BatchNormalization` do Keras usa por padrão `momentum=0.99` e `epsilon=1e-3`, portanto passamos $\rho = 0.9$ e $\epsilon = 10^{-5}$. Seu `momentum` corresponde a $\rho$, como em nossa implementação. A inicialização de Xavier (`glorot_uniform`) e o viés zero para a camada de saída são os padrões do Keras.

<!--en:41658cf6-->
`nnx.BatchNorm` do Flax usa por padrão `momentum=0.99`, portanto passamos $\rho = 0.9$; seu `epsilon` tem padrão $10^{-5}$. Por padrão, ele também calcula a variância como a média dos quadrados menos o quadrado da média, o que perde precisão quando a média é grande em comparação ao desvio padrão; `use_fast_variance=False` subtrai a média antes de elevar ao quadrado, como faz nossa implementação. O Flax preenche com `'SAME'` por padrão, de modo que a segunda convolução solicita `'VALID'`, e a saída achatada tem $16 \cdot 5 \cdot 5 = 400$ elementos.

<!--en:e5fbde30-->
Antes de treinar, observe uma interação sutil entre o modo de predição e a taxa de aprendizado. Como as médias móveis têm um atraso de aproximadamente dez minilotes, sempre que os pesos da rede ainda estão mudando rapidamente essas médias descrevem um retrato ligeiramente defasado da rede. Isso não é meramente teórico: sob uma taxa de aprendizado constante de 0.1, a acurácia de validação de `BNLeNet` em modo de predição pode cair repentinamente em 10 pontos percentuais ou mais em épocas individuais, inclusive na última. Reduzir suavemente a taxa de aprendizado até zero resolve isso de forma limpa: conforme o tamanho do passo diminui, os pesos se estabilizam e as médias móveis convergem para a rede final. Reutilizamos, portanto, o escalonamento com aquecimento e cosseno da :numref:`sec_alexnet` (estudado em mais detalhes no :numref:`chap_optimization`), aquecendo ao longo do primeiro décimo de `num_steps`, e envolvemos `d2l.LeNet` em uma subclasse `CosineLeNet` para que ambos os modelos compartilhem exatamente o mesmo escalonamento.

<!--en:74f1f1c6-->
Vamos treinar `CosineLeNet` e `BNLeNet` sob configurações idênticas (taxa de aprendizado de pico 0.1, tamanho de lote 128 e 10 épocas) e acompanhar a acurácia de validação época a época.

<!--en:ac6f42a5-->
Traçar as trajetórias de acurácia de validação época a época armazenadas em `curves` contrasta diretamente a velocidade de convergência de `CosineLeNet` e `BNLeNet`.

<!--en:e5d7e7da-->
Imprimimos também a acurácia final de validação após 10 épocas `acc[-1]` de `curves` para ambos os modelos a fim de comparar seu desempenho final.

<!--en:a2d5d289-->
Sem normalização em lote, a LeNet fica estagnada no nível do acaso (10%) pelas primeiras duas a cinco épocas e atinge apenas cerca de 60% após dez (abaixo dos 73% na :numref:`sec_lenet`, plausivelmente porque o decaimento cosseno reduz pela metade o tamanho médio do passo). Com normalização em lote, exatamente a mesma arquitetura supera 70% logo na primeira época e sobe para ~88% após dez — quase igualando os 88–90% que a LeNet não normalizada precisou de vinte vezes a taxa de aprendizado e três vezes mais épocas para alcançar. Observe também a suavidade com que a curva se estabiliza nas épocas finais à medida que a taxa de aprendizado decai até zero. Adicionar apenas 226 parâmetros não expandiu a capacidade representacional da rede; apenas colocou as ativações e os gradientes de todas as camadas em uma escala saudável.

<!--en:356e3195-->
Comparar em uma única taxa de aprendizado, porém, deixa em aberto uma questão importante: a normalização em lote apenas deslocou o ponto ideal para outro tamanho de passo, ou realmente amplia a faixa de taxas de aprendizado viáveis? Para descobrir, varremos taxas de aprendizado de pico ao longo de um intervalo de 300 vezes, de 0.03 a 10, e traçamos a acurácia final de validação após 10 épocas para ambos os modelos.

<!--en:e97c29d2-->
A varredura fornece uma resposta decisiva. A LeNet simples funciona apenas em uma faixa estreita em torno de 1 a 3 (alcançando 84–87%): abaixo dessa janela ela aprende devagar demais em 10 épocas, e em 10 torna-se errática, às vezes estagnando no acaso. Em contraste, `BNLeNet` supera ~85% em *todas* as taxas de aprendizado de 0.03 a 10 e atinge ~91% em taxas de 1 ou mais (três pontos inteiros acima do resultado em 0.1). Onde a rede não normalizada precisa ser ajustada dentro de um fator de três, a rede normalizada funciona suavemente ao longo de um fator de 300 — exatamente como previu nossa análise de invariância de escala (embora esse teto não possa estender-se indefinidamente, já que a camada final de saída permanece não normalizada).

<!--en:736faea4-->
O motivo pelo qual a normalização em lote ajuda redes profundas de forma tão marcante vai além do deslocamento interno de covariáveis :cite:`Ioffe.Szegedy.2015`: estudos posteriores mostraram que ela suaviza a superfície de perda e os gradientes :cite:`Santurkar.Tsipras.Ilyas.ea.2018`, mantém as escalas de ativações e gradientes equilibradas ao longo da profundidade, torna os pesos ocultos invariantes à escala de modo que taxas de aprendizado grandes se autoestabilizam e injeta um leve ruído de minilote que regulariza como o dropout :cite:`Luo.Wang.Shao.ea.2018,brock2021nfnet`.

<!--en:172ed380-->
## Normalização sem Estatísticas de Lote

<!--en:02ca3136-->
Acoplar a saída de um exemplo aos demais exemplos de seu minilote é uma propriedade incomum para uma camada de rede neural e introduz duas fraquezas práticas. Primeiro, as estatísticas do minilote deterioram-se conforme o tamanho de lote diminui. No caso extremo de uma camada totalmente conectada com um minilote de um único exemplo, cada elemento é igual à sua própria média, forçando toda ativação padronizada a 0 de modo que a camada emite uma constante $\beta$ independentemente da entrada. Tarefas intensivas em memória, como detecção de objetos e segmentação semântica, muitas vezes comportam apenas uma ou duas imagens de alta resolução por GPU, justamente onde as estatísticas de lote são mais ruidosas. Segundo, a normalização em lote calcula duas funções diferentes nos modos de treinamento e de predição; sempre que as estimativas móveis ficam defasadas em relação às entradas de teste (por exemplo, após ajuste fino entre domínios), a acurácia pode degradar silenciosamente de formas notoriamente difíceis de depurar.

<!--en:97dc7ae3-->
Ambas as limitações desaparecem se calcularmos as estatísticas de normalização *dentro de cada exemplo de forma independente*. A :numref:`fig_norm_axes` compara a família resultante de camadas de normalização sobre um tensor de ativações convolucionais com eixo de lote $N$, eixo de canais $C$ e eixos espaciais $H \cdot W$: cada variante usa exatamente a mesma fórmula de padronização e difere apenas em quais elementos são agrupados para compartilhar uma média e uma variância.

<!--en:9204beca-->
![Métodos de normalização para ativações com exemplos $N$, canais $C$ e posições espaciais $H\cdot W$. Os números sombreados compartilham uma média e uma variância. A normalização em lote calcula a média de cada canal sobre o minilote e todas as posições; a normalização de camada calcula a média de cada exemplo sobre todos os canais e posições; a normalização em grupo, sobre um grupo de canais e todas as posições; a normalização de instância, sobre um único canal. A normalização de camada dos transformers e da ConvNeXt calcula a média sobre os canais em uma única posição.](../img/arch-norm-axes.svg)

<!--en:166c5c32-->
### Normalização de Camada

<!--en:c131c077-->
A *normalização de camada* :cite:`Ba.Kiros.Hinton.2016` padroniza todas as $n$ características $\mathbf{x} = (x_1, \ldots, x_n)$ de um único exemplo de forma independente:

<!--en:c45dacf4-->
Trata-se da :eqref:`eq_batchnorm` transposta: em vez de calcular a média de uma característica entre exemplos, calculamos a média de um exemplo entre suas características, mantendo a escala aprendível $\gamma_j$ e o deslocamento aprendível $\beta_j$ por característica. Como nenhum outro exemplo entra no cálculo, a normalização de camada comporta-se de maneira idêntica em qualquer tamanho de lote e tanto no modo de treinamento quanto no de predição, dispensando por completo estatísticas móveis. Observe que, na prática, os eixos exatos agregados pela “normalização de camada” dependem da arquitetura: em tensores convolucionais ela pode agregar todos os canais e posições espaciais de um exemplo (segundo painel da :numref:`fig_norm_axes`), enquanto Transformers normalizam o vetor de características de cada token de forma independente e a ConvNeXt (:numref:`sec_convnext`) normaliza de modo análogo o vetor de canais em cada pixel individual sem agregar pelo espaço (painel mais à direita).

<!--en:fdefa096-->
### Normalização em Grupo e de Instância

<!--en:a2b632d1-->
Projetada especificamente para camadas convolucionais, a *normalização em grupo* :cite:`wu2018groupnorm` particiona os $c$ canais em $G$ grupos de $c/G$ canais e padroniza cada exemplo sobre os $(c/G) \cdot p \cdot q$ elementos de cada grupo, seguida por uma escala e um deslocamento aprendidos por canal. Ela interpola suavemente entre dois extremos: $G = 1$ agrega todos os canais e posições (normalização de camada espacial na :numref:`fig_norm_axes`), enquanto $G = c$ normaliza cada canal de cada exemplo separadamente, o que é conhecido como *normalização de instância*. Escolhas intermediárias (tipicamente $G = 32$) fornecem elementos suficientes por grupo para estatísticas confiáveis sem forçar canais de características não relacionados a compartilhar uma única média e variância. Abaixo verificamos em um lote de 32 tensores (16 canais, 4 grupos) que cada fatia `(example, group)` é padronizada para média zero e variância unitária e que normalizar o primeiro exemplo isoladamente produz exatamente a mesma saída que normalizá-lo dentro do lote completo.

<!--en:66985a96-->
Como esperado, cada grupo atinge média zero e variância unitária a menos de arredondamento, e a saída do primeiro exemplo é estritamente independente do restante do lote. Essa independência traz alguma contrapartida em acurácia? Em tamanhos de lote grandes, apenas uma diferença mínima: no ImageNet com a ResNet-50 e 32 imagens por GPU, :citet:`wu2018groupnorm` reportam 23.6% de erro top-1 para a normalização em lote contra 24.1% para a normalização em grupo. Ao cair para 2 imagens por GPU, porém, o erro da normalização em lote salta para 34.7%, enquanto a normalização em grupo permanece estável em 24.1% — tornando a normalização em grupo a escolha padrão para modelos de detecção e segmentação treinados com lotes pequenos por GPU.

<!--en:7737984e-->
### Redes sem Normalizador

<!--en:1d14a901-->
A normalização de ativações não é a única maneira de manter as escalas de sinal bem-comportadas em redes convolucionais profundas. As *redes sem normalizador* (NFNets) :cite:`brock2021nfnet` treinaram arquiteturas profundas no estilo ResNet sem uma única camada de normalização até atingir acurácia de estado da arte no ImageNet (entre modelos treinados exclusivamente no ImageNet). Em vez de normalizar ativações, as NFNets padronizam diretamente os pesos de cada kernel convolucional, preservando ao longo de todo o treinamento o equilíbrio de variância que a inicialização (:numref:`subsec_he_init`) estabelece apenas no passo zero, e combinam isso com recorte adaptativo de gradiente relativo à norma de cada tensor de pesos. Embora não implementemos NFNets aqui, seu sucesso oferece uma evidência esclarecedora: o fato de redes convolucionais profundas treinarem tão bem quando a escala do sinal é controlada pelos pesos em vez das ativações reforça fortemente a visão de que o controle de escala é a função central de uma camada de normalização.

<!--en:30ac03ff-->
## Resumo

<!--en:3391a45d-->
A normalização em lote padroniza cada característica de uma camada densa, ou cada canal de uma camada convolucional, usando a média e a variância do minilote atual, seguida por uma escala e um deslocamento aprendidos. Ao manter os sinais diretos e os gradientes reversos adequadamente escalonados e tornar as camadas normalizadas invariantes às normas dos pesos, ela permite que a LeNet treine suavemente em taxas de aprendizado de pico de 0.03 a 10 (uma faixa de 300 vezes em comparação com uma faixa de 3 vezes sem ela), ainda que a explicação teórica completa para seus benefícios em redes profundas permaneça em aberto. No momento da inferência, a normalização em lote passa a usar médias móveis exponenciais congeladas das estatísticas de treinamento. Como o acoplamento entre exemplos falha em tamanhos de lote minúsculos, a normalização de camada e a normalização em grupo calculam suas estatísticas estritamente dentro de cada exemplo, eliminando tanto a sensibilidade ao tamanho de lote quanto a divisão entre os modos de treinamento e teste. Na próxima seção, combinamos normalização em lote com conexões residuais para levar a profundidade das redes além de cem camadas.

<!--en:2294243a-->
## Exercícios

<!--en:d11bcf56-->
1. **Viés antes da normalização em lote.** `BNLeNet` constrói suas quatro camadas normalizadas sem viés. Mostre a partir da :eqref:`eq_batchnorm` que adicionar um viés $\mathbf{b}$ antes da normalização em lote não altera nem a saída em modo de treinamento nem os gradientes dos pesos, e que $\partial L / \partial \mathbf{b} = \mathbf{0}$. O que acontece com esse viés em modo de predição?

<!--en:e2e993ff-->
1. [code] **Teto da taxa de aprendizado.** Na varredura desta seção, `BNLeNet` treinou de forma limpa em todas as taxas de pico até 10.
    1. Estenda a varredura de `BNLeNet` para taxas de pico de 30, 100 e 300. Em que ponto o treinamento falha?
    1. A camada linear de saída é a única camada com pesos não seguida por normalização em lote. Teste se é ela que define o teto fixando a taxa de aprendizado da camada de saída em 0.1 enquanto varre a taxa de pico das camadas normalizadas em 30, 100 e 300.
    1. Substitua as sigmoides em `CosineLeNet` e em `BNLeNet` por ReLUs (usando inicialização de He) e repita a varredura da taxa de aprendizado. Como muda a faixa viável da rede não normalizada, e por quê?

<!--en:e4dcb016-->
1. [code] **Médias móveis e estatísticas recalculadas.** O decaimento $\rho$ na :eqref:`eq_bn_running` determina sobre quantos minilotes recentes as estatísticas móveis calculam a média.
    1. Após quantos passos o peso de um minilote na média móvel cai abaixo de 1% do peso do minilote mais recente para $\rho = 0.9$ e $\rho = 0.99$? Compare ambos os horizontes com os 469 passos de uma época do Fashion-MNIST.
    1. Treine `BNLeNet` por 10 épocas com uma taxa de aprendizado constante de 0.1 (`d2l.Classifier.configure_optimizers`). Após cada época, avalie o modelo duas vezes: uma vez em modo de predição usando suas médias móveis, e outra após recalcular estatísticas novas sobre 100 minilotes de treinamento com os pesos congelados. Trace ambas as curvas de validação ao lado da curva com escalonamento cosseno e explique a diferença.

<!--en:0090525b-->
1. [code] **Acoplamento no minilote.** Como a normalização em lote acopla exemplos dentro de um minilote, avalie uma `BNLeNet` treinada no conjunto de validação de três maneiras (medindo primeiro o modo de predição para que passagens em modo de treinamento não sobrescrevam as estatísticas móveis): (i) modo de predição, (ii) modo de treinamento com tamanho de lote de validação 128 e (iii) modo de treinamento com tamanho de lote de validação 2 (ou 1). Explique as três acurácias resultantes.

<!--en:79dc5ec7-->
1. [code] **Treinamento com lotes pequenos: BatchNorm vs. GroupNorm/LayerNorm.** ● Construa uma variante de `BNLeNet` que substitua `BatchNorm` por normalização em grupo (2 grupos) após as duas camadas convolucionais e por normalização de camada (:numref:`subsec_layer-normalization-in-bn`) após as duas camadas densas ocultas. Treine tanto `BNLeNet` quanto essa variante por 2 épocas com tamanho de lote 4 e com tamanho de lote 128. Como muda a acurácia de validação de cada modelo quando o tamanho de lote cai de 128 para 4, e por quê?

<!--en:bb9c5cac-->
1. [code] **Passagem reversa da normalização em lote.** ● Como $\hat{\mu}_\mathcal{B}$ e $\hat{\sigma}^2_\mathcal{B}$ na :eqref:`eq_batchnorm` dependem de cada elemento do minilote, a passagem reversa da normalização em lote acopla todos os $m$ exemplos.
    1. Deduza à mão o gradiente $\partial L / \partial x_i$ de uma perda escalar $L$ em relação a cada entrada $x_i$ de uma camada de normalização em lote 1D e mostre a partir de sua fórmula que $\sum_{i=1}^m \partial L / \partial x_i = 0$ identicamente.
    1. Implemente sua fórmula reversa e verifique que ela coincide com a diferenciação automática até a precisão de máquina.

<!--en:47c258e3-->
[Discussões](https://d2l.discourse.group/t/83)

<!--en:53204b95-->
[Discussões](https://d2l.discourse.group/t/84)

<!--en:d0e38981-->
[Discussões](https://d2l.discourse.group/t/330)

<!--en:035119cf-->
[Discussões](https://d2l.discourse.group/t/18005)

<!--en:57d0028c-->
Camadas de Normalização<br>**padronização em minilote · invariância de escala e taxa de aprendizado autoestabilizante · modos de treinamento vs. avaliação · LayerNorm e GroupNorm**

<!--en:430c6eb6-->
::: {.slide title="Por Que Redes Não Normalizadas Têm Taxas de Aprendizado Frágeis"}

<!--en:d6899680-->
[Motivação e Deriva de Escala]{.kicker}

<!--en:1fb35e28-->
- **Deriva de escala em sigmoides e ReLUs:** a LeNet estagna em $\eta = 0.1$ ($\approx 60\%$) e só treina dentro de uma faixa estreita de $3\times$ ($\eta_0 \in [1, 3]$); a NiN e a GoogLeNet divergem em $\eta_0 = 0.1$.

<!--en:355c0085-->
- **A inicialização vale apenas no passo 0:** assim que os passos de gradiente atualizam os pesos, as escalas de ativações e gradientes das camadas se afastam, a menos que sejam normalizadas ativamente.

<!--en:ab784ce0-->
::: {.slide title="Normalização em Lote: Padronizando sobre um Minilote"}

<!--en:6f14e397-->
[Formulação Matemática]{.kicker}

<!--en:ac889cd0-->
- **Momentos do minilote:** $\hat{\mu}_\mathcal{B} = \frac{1}{m}\sum_{i=1}^m x_i$ e $\hat{\sigma}^2_\mathcal{B} = \frac{1}{m}\sum_{i=1}^m (x_i - \hat{\mu}_\mathcal{B})^2$ ($\epsilon = 10^{-5}$).

<!--en:b1a56146-->
- **Restauração afim ($\gamma, \beta$):** escala (inic. $1$) e deslocamento (inic. $0$) aprendíveis por característica preservam o poder expressivo.

<!--en:19d8c7d8-->
::: {.slide title="Padronização Concreta e Por Que Vieses Pré-BN Anulam-se"}

<!--en:b8b322d9-->
[Invariância a Deslocamentos Afins]{.kicker}

<!--en:a24eef5e-->
- **Invariância a deslocamento e escala:** $(2, 4, 6, 8)$, $(20, 40, 60, 80)$ e $(102, 104, 106, 108)$ padronizam-se todos para $(-1.34, -0.45, 0.45, 1.34)$.

<!--en:e0ad67ea-->
- **Por que usar `bias=False` antes de BN:** em $x_i = \mathbf{w}^\top \mathbf{h}_i + b$, o viés $b$ desloca $\hat{\mu}_\mathcal{B}$ em $+b$ e cancela-se identicamente em $x_i - \hat{\mu}_\mathcal{B}$ ($\partial L / \partial b = 0$).

<!--en:d718880e-->
::: {.slide title="Invariância de Escala e Taxas de Aprendizado Autoestabilizantes"}

<!--en:4fa35305-->
[Teoria de Otimização]{.kicker}

<!--en:6234647c-->
- **Gradientes ortogonais ($\mathbf{w}^\top \mathbf{g} = 0$):** por Pitágoras, $\|\mathbf{w} - \eta \mathbf{g}\|^2 = \|\mathbf{w}\|^2 + \eta^2 \|\mathbf{g}\|^2$.

<!--en:27414d8a-->
- **Taxa de aprendizado autoestabilizante:** um $\eta$ grande aumenta $\|\mathbf{w}\|$, o que amortece automaticamente os gradientes subsequentes por $1/\|\mathbf{w}\|$.

<!--en:1b3a4b35-->
::: {.slide title="Normalização em Lote em Camadas Densas vs. Convolucionais"}

<!--en:80a97033-->
[Equivariância Espacial]{.kicker}

<!--en:3bbb8e85-->
- **Camadas densas ($m \times d$):** agrega sobre o eixo `0` ($m$ exemplos por característica, forma $1 \times d$).

<!--en:c8cc1b00-->
- **Camadas convolucionais ($m$ exemplos, $c$ canais, $p \times q$ pixels):** agrega sobre o lote e ambos os eixos espaciais ($m \cdot p \cdot q$ valores por canal, uma estatística por canal) para preservar a equivariância à translação espacial ($100{,}352$ valores/canal na Conv1 da LeNet).

<!--en:46d80023-->
::: {.slide title="Modo de Treinamento vs. Modo de Predição e Médias Móveis"}

<!--en:e2c40921-->
[Dois Modos de Execução]{.kicker}

<!--en:8111d88a-->
- **Divisão entre treinamento e avaliação:** o treinamento usa estatísticas vivas do lote $(\hat{\mu}_\mathcal{B}, \hat{\sigma}^2_\mathcal{B})$ e atualiza buffers móveis; a avaliação congela $(\hat{\mu}, \hat{\sigma}^2)$ para pontuação determinística em $N=1$.

<!--en:a923807b-->
- **Armadilha:** camadas BatchNorm nos frameworks chamam o peso de mistura de `momentum`, mas algumas o definem como $1-\rho$ (ex.: $0.1$) e outras como $\rho$ (ex.: $0.9$), de modo que passamos valores explícitos sempre que os padrões diferem.

<!--en:9a2c3acb-->
::: {.slide title="Implementando a Normalização em Lote do Zero"}

<!--en:c8bf2621-->
[Implementação do Zero]{.kicker}

<!--en:16345209-->
Nossa função `batch_norm` ramifica conforme `training`, agregando sobre o eixo `0` em camadas densas e sobre os eixos `(0, 2, 3)` (ou `(0, 1, 2)` com canais por último) em camadas convolucionais:

<!--en:9e945765-->
::: {.slide title="Implementando a Camada BatchNorm com Estado"}

<!--en:e36546be-->
[Parâmetros Treináveis vs. Buffers Móveis]{.kicker}

<!--en:857d6950-->
`BatchNorm` separa os parâmetros aprendíveis `gamma`, `beta` dos buffers móveis `moving_mean`, `moving_var`:

<!--en:4f9f2937-->
::: {.slide title="Verificando contra a Camada Nativa do Framework"}

<!--en:1b718c47-->
[Verificação Numérica]{.kicker}

<!--en:bc7266f6-->
::: {.slide title="Adicionando Normalização em Lote à LeNet (BNLeNet)"}

<!--en:0854bfd4-->
[Implementação Concisa]{.kicker}

<!--en:87676cc6-->
A BatchNorm antes das quatro sigmoides ocultas da LeNet adiciona apenas $226$ parâmetros a $61{,}706$:

<!--en:f9435a20-->
::: {.slide title="Por Que o Decaimento Cosseno Estabiliza as Estatísticas Móveis"}

<!--en:224db193-->
[Interação entre Escalonamento e Estatísticas Móveis]{.kicker}

<!--en:e1d844af-->
Comparar `CosineLeNet` e `BNLeNet` ao longo de 10 épocas na taxa de aprendizado de pico $\eta_0 = 0.1$ demonstra tanto a convergência mais rápida quanto por que o decaimento da taxa de aprendizado é essencial para a normalização em lote:

<!--en:9dc5b527-->
- **Convergência imediata em $\eta_0 = 0.1$:** a LeNet simples estagna no acaso (10%) por várias épocas e termina perto de $\approx 60\%$, enquanto `BNLeNet` supera $70\%$ na época 1 e atinge **$\approx 88\%$**.

<!--en:d74675bf-->
- **Eliminando o atraso das estatísticas móveis:** sob $\eta = 0.1$ constante, os pesos continuam saltando enquanto as médias móveis atrasam $\sim 10$ passos, causando quedas de 10 pontos na validação. Decair $\eta_t \to 0$ estabiliza os pesos para que $(\hat{\mu}, \hat{\sigma}^2)$ convirjam para a rede final.

<!--en:993a9787-->
::: {.slide title="Uma Faixa Utilizável de 300 Vezes na Taxa de Aprendizado"}

<!--en:50374458-->
[Invariância de Escala Empírica]{.kicker}

<!--en:bd00240a-->
Varrer a taxa de aprendizado de pico $\eta_0 \in \{0.03, 0.1, 0.3, 1, 3, 10\}$ ao longo de 10 épocas confirma a previsão autoestabilizante da invariância de escala:

<!--en:ee5c1d97-->
- **LeNet não normalizada (faixa de $3\times$):** funciona apenas dentro de uma janela estreita em torno de $\eta_0 \in [1, 3]$ ($84\text{--}87\%$); abaixo de $1$ os gradientes são fracos demais, e em $10$ as execuções tornam-se erráticas ou estagnam no acaso.

<!--en:3b88f3fe-->
- **`BNLeNet` normalizada (faixa de $300\times$):** supera $\approx 85\%$ em **todas** as taxas de pico de $0.03$ a $10$, atingindo $\approx 91\%$ para $\eta_0 \ge 1$ (limitada em taxas ainda maiores apenas porque a camada linear final de saída não é normalizada).

<!--en:85f544ff-->
::: {.slide title="Quando Estatísticas de Lote Falham: Lotes Pequenos e Sequências"}

<!--en:cb93cc31-->
[Limites do Acoplamento no Minilote]{.kicker}

<!--en:94305245-->
- **Colapso em microlotes ($m \le 2$):** em uma camada densa com $m=1$, $x_1 = \hat{\mu}_\mathcal{B} \implies \textrm{BN}(x_1) \equiv \beta$ (gradiente zero). No ImageNet com 2 imagens/GPU, o erro da ResNet-50 com BN salta de $23.6\%$ para **$34.7\%$**.

<!--en:554f16a8-->
- **Deriva entre treinamento e teste e sequências:** estatísticas móveis derivam durante o ajuste fino entre domínios, e sequências autorregressivas causais não podem agregar entre tokens ou exemplos.

<!--en:47f93a49-->
::: {.slide title="Normalização de Camada, em Grupo e de Instância"}

<!--en:4de0874f-->
[Normalizadores por Exemplo Individual]{.kicker}

<!--en:1032c542-->
Todo normalizador alternativo aplica exatamente a mesma fórmula $\gamma (x - \hat{\mu})/\sqrt{\hat{\sigma}^2 + \epsilon} + \beta$, mas calcula $(\hat{\mu}, \hat{\sigma}^2)$ *estritamente dentro de cada exemplo individual* (eixo $N$ não agregado):

<!--en:e54f0cf6-->
- **Normalização de camada (LN):** normaliza dentro de um exemplo sobre todos os canais/características (em Transformers e ConvNeXt, sobre os $C$ canais em cada posição individual de token ou pixel).

<!--en:e4885e2f-->
- **Normalização em grupo (GN):** divide $C$ canais em $G$ grupos (tipicamente $G=32$) e agrega sobre $(C/G) \times H \times W$ por exemplo.

<!--en:9a7d90b8-->
- **Normalização de instância (IN):** o limite $G = C$, normalizando cada mapa espacial individual $(N, C)$ sobre $H \times W$.

<!--en:0da434fa-->
::: {.slide title="A Normalização em Grupo Mantém-se Estável com 2 Imagens por GPU"}

<!--en:9ea88d7b-->
[Independência do Tamanho de Lote]{.kicker}

<!--en:c304e362-->
Verificar `GroupNorm` em código e no ImageNet mostra por que normalizadores por exemplo individual não exigem médias móveis e nunca degradam em tamanhos de lote pequenos:

<!--en:2cfcf3f3-->
- **Invariância exata por exemplo individual:** avaliar `gn(X[:1])` produz exatamente o mesmo tensor que `gn(X)[:1]` (zero divisão entre treinamento e avaliação).

<!--en:6f56dd9b-->
- **Erro top-1 da ResNet-50 no ImageNet (Wu & He, 2018):**
  - Com **32 imagens/GPU:** BatchNorm $23.6\%$ vs. GroupNorm $24.1\%$ (vantagem de $0.5\%$ para o ruído de minilote da BN).
  - Com **2 imagens/GPU:** a BatchNorm salta para **$34.7\%$**, enquanto a GroupNorm permanece inalterada em **$24.1\%$**.

<!--en:c4df3146-->
::: {.slide title="Redes sem Normalizador e Escalonamento Direto de Pesos"}

<!--en:a43607cf-->
[Controle Alternativo de Escala]{.kicker}

<!--en:5a3958a2-->
- **NFNets (Brock et al., 2021):** padronizam diretamente os pesos dos filtros e aplicam recorte adaptativo de gradiente ($\|\mathbf{G}_l\|_F / \|\mathbf{W}_l\|_F \le \lambda$).

<!--en:2eec1f98-->
- **Conclusão:** confirma que preservar a escala do sinal ao longo da profundidade é o papel central da normalização.

<!--en:bf7bbaf0-->
::: {.slide title="Teste de Conceitos: Eixos, Buffers e Erros de Avaliação"}

<!--en:26a317d8-->
[Teste de Conceitos]{.kicker}

<!--en:aaceeb94-->
Resolva estes três problemas concretos de normalização:

<!--en:94b02109-->
1. **Contagem de elementos por média:** uma camada convolucional tem $N = 16$ exemplos, $C = 64$ canais e $H \times W = 32 \times 32$ posições espaciais. Quantas ativações escalares entram na média para calcular uma única média $\hat{\mu}$ em (a) normalização em lote 2D, (b) normalização em grupo ($G = 16$) e (c) normalização de camada por canal em cada pixel (como na ConvNeXt)?

<!--en:06591bb6-->
2. **Parâmetros treináveis vs. buffers:** quantos parâmetros treináveis e quantos buffers móveis não treináveis uma camada de normalização em lote 2D de 64 canais adiciona?

<!--en:f668323d-->
3. **Modo de treinamento em $N=1$:** o que acontece se você avaliar acidentalmente uma rede densa com normalização em lote 1D em modo de treinamento com tamanho de lote $N=1$?

<!--en:557b98b6-->
**Respostas:**

<!--en:92f01a3e-->
1. **(a) BatchNorm:** agrega sobre $(N, H, W) \implies 16 \cdot 32 \cdot 32 = 16{,}384$ elementos. **(b) GroupNorm($G=16$):** agrega sobre $(C/G, H, W) = (4, 32, 32) \implies 4{,}096$ elementos. **(c) LayerNorm por pixel:** agrega sobre $C \implies 64$ elementos.

<!--en:bd9a94bf-->
2. **128 parâmetros treináveis** ($\gamma, \beta \in \mathbb{R}^{64}$) e **128 buffers não treináveis** (`moving_mean`, `moving_var` $\in \mathbb{R}^{64}$).

<!--en:c9a2bc81-->
3. Cada característica é igual à sua própria média ($x_1 - \hat{\mu}_\mathcal{B} = 0$), de modo que toda camada normalizada emite a constante $\beta$ independentemente da imagem de entrada (ou levanta um `ValueError` no framework).

<!--en:af89cf6a-->
::: {.slide title="Resumo: Principais Conclusões sobre Camadas de Normalização"}

<!--en:d018528e-->
[Resumo]{.kicker}

<!--en:d137458d-->
- **BatchNorm (BN):** agrega $(N, H, W)$ por canal $C$; usa estatísticas móveis $(\hat{\mu}, \hat{\sigma}^2)$ na avaliação e funde-se aos pesos convolucionais ($N \ge 16$).

<!--en:4914ee94-->
- **GroupNorm (GN, $G=32$):** agrega $(C/G, H, W)$ por exemplo $N$; independente do tamanho de lote para detecção/segmentação ($N=1\text{--}2$).

<!--en:94e5df68-->
- **LN por pixel e InstanceNorm:** a LN agrega $(C,)$ por token/pixel (ViT, ConvNeXt); a IN agrega $(H, W)$ por canal (transferência de estilo).
