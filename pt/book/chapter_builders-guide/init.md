<!--en:8e665c76-->
# Inicialização

<!--en:5a0276f0-->
Toda rede neural que treinamos até agora partiu de pesos aleatórios, geralmente sorteados pelo inicializador padrão do framework. Ainda assim, a :numref:`sec_numerical_stability` mostrou o quão implacável esse ponto de partida pode ser: se cada camada amplificar ou atenuar ligeiramente as ativações, uma pilha profunda compõe esse fator exponencialmente, travando o treinamento antes mesmo de começar.

<!--en:6ce14970-->
Aquela seção também deduziu a solução para uma única camada: sortear pesos com desvio padrão $g/\sqrt{n_\textrm{in}}$, em que $n_\textrm{in}$ é a largura de entrada da camada e o *ganho* $g$ compensa a função de ativação seguinte: $g = \sqrt{2}$ antes de uma ReLU (inicialização de He, :numref:`subsec_he_init`) e $g = 1$ para uma saída linear. Sob essa regra, cada camada preserva o quadrado médio de sua entrada.

<!--en:290b36c7-->
Você poderia esperar que aplicar essa regra a todas as camadas resolvesse a inicialização de uma vez por todas. Surpreendentemente, não resolve. Em uma rede residual, as ativações continuam explodindo com a profundidade mesmo quando cada camada individual obedece à inicialização de He. Cada bloco residual soma a saída de seu corpo $f$ (:numref:`sec_model_construction`) à sua entrada. Se o corpo preserva o quadrado médio da entrada e produz uma saída descorrelacionada com a entrada, a soma delas tem o *dobro* do quadrado médio. Ao longo de 32 blocos residuais, o desvio padrão das ativações infla por um fator de $2^{16} \approx 65{,}000$ antes que um único passo de gradiente seja dado.

<!--en:9d316d5d-->
Uma boa inicialização depende, portanto, da *topologia de conexões da arquitetura*, e não apenas dos tipos individuais de camadas, e precisamos de mecanismos limpos para aplicar regras personalizadas em toda uma árvore de módulos. A primeira metade desta seção cobre essa mecânica: aplicar inicializadores em toda uma árvore de módulos, limitar sorteios extremos com normais truncadas, escrever inicializadores personalizados e editar pesos diretamente no local (in-place). Leia com calma a segunda metade, na qual analisamos o crescimento da variância ao longo de blocos residuais e o corrigimos reduzindo a escala ou zerando a projeção de saída de cada bloco.

<!--en:d794788b-->
## Aplicando Inicializadores

<!--en:9f3f4f2a-->
Como vimos na :numref:`sec_numerical_stability`, os inicializadores padrão de camadas lineares não aplicam a inicialização de He (:numref:`subsec_he_init`). Para aplicar a inicialização de He (ou o escalonamento residual dependente da profundidade que deduziremos em breve) em todo um modelo, percorremos a árvore de módulos (:numref:`sec_model_construction`). Abaixo, comparamos a inicialização padrão com a inicialização de He em uma pilha ReLU de 10 camadas de largura 256 (sem vieses) alimentada com 1024 entradas normais padrão.

<!--en:09971a39-->
O padrão do Gluon sorteia de $U(-0.07, 0.07)$. `net.initialize(init.MSRAPrelu(factor_type='in', slope=0), force_reinit=True)` aplica a inicialização de He ($g = \sqrt{2}$) em toda a árvore de blocos, sobrescrevendo os pesos existentes:

<!--en:2330a90c-->
O padrão do PyTorch sorteia de $U(-1/\sqrt{n_\textrm{in}}, 1/\sqrt{n_\textrm{in}})$ (um sexto da variância de He). `net.apply(init_he)` invoca `init_he` em cada submódulo, usando a função in-place `nn.init.kaiming_normal_` (com sublinhado final) para que as referências `nn.Parameter` existentes permaneçam intactas:

<!--en:90400139-->
O Keras usa por padrão a distribuição uniforme de Glorot. Para reinicializar um modelo Keras existente, percorremos `model.layers` e atribuímos (`assign`) um novo sorteio no local — instanciando uma nova `initializer_class()` por camada porque uma instância de inicializador Keras sem semente fixa repete os mesmos números se reutilizada:

<!--en:2509bf53-->
O NNX usa por padrão a normal de LeCun (metade da variância de He). Percorremos `nnx.iter_modules(model)`, dividimos uma nova chave aleatória para cada camada `nnx.Linear` e atualizamos `layer.kernel[...]` no local com `nnx.initializers.he_normal()`:

<!--en:f7fa322f-->
Com o inicializador padrão, o quadrado médio da saída colapsa em várias ordens de grandeza porque cada camada multiplica a variância por um fator estritamente menor do que um. Passar para a inicialização de He traz o quadrado médio da saída de volta para dentro de um fator de aproximadamente dois em torno de 1 (o quadrado médio da entrada), restando apenas a dispersão natural de flutuações aleatórias de largura finita acumuladas ao longo de dez camadas.

<!--en:a0c185f9-->
Esse padrão resume toda a interface. Os capítulos seguintes o empacotam em funções auxiliares, como `init_cnn` para redes convolucionais, mas cada uma delas é simplesmente uma função como `init_he` passada para `apply`.

<!--en:68e70fa3-->
### Normais Truncadas

<!--en:031a2497-->
Uma gaussiana padrão acerta a variância, mas suas caudas estendem-se até o infinito. Para uma camada minúscula isso raramente importa; entre os $10^8$ pesos de um modelo grande, porém, dezenas de elementos cairão quase certamente além de cinco desvios padrão. Para evitar valores discrepantes iniciais extremos, modelos modernos de linguagem e visão como o BERT e o Vision Transformer sorteiam de uma *normal truncada* que rejeita e sorteia novamente amostras fora de um múltiplo fixo de $\sigma$ :cite:`Devlin.Chang.Lee.ea.2018,Dosovitskiy.Beyer.Kolesnikov.ea.2021`. Cortar as caudas também reduz ligeiramente a variância, o que algumas implementações de frameworks compensam reescalonando e outras mantêm como está.

<!--en:dde7d87f-->
Como `mxnet.init` não possui normal truncada nativa, sorteamos novamente em um laço quaisquer elementos fora de $\pm 2\sigma$:

<!--en:865db9a3-->
`nn.init.trunc_normal_` recebe cortes *absolutos* `a` e `b` (por padrão $\pm 2$), de modo que truncar em $\pm 2\sigma$ para `std=0.02` exige passar `a=-0.04, b=0.04`:

<!--en:e7538756-->
`tf.keras.initializers.TruncatedNormal` trunca em $\pm 2\sigma$ sem reescalonar (ao passo que `HeNormal` trunca e reescalona para atingir a variância-alvo):

<!--en:c81d9fca-->
`nnx.initializers.truncated_normal` recebe cortes em múltiplos de $\sigma$ (`lower=-2.0, upper=2.0` por padrão):

<!--en:3070ac10-->
Em um milhão de sorteios normais padrão com $\sigma = 0.02$, pesos extremos aproximam-se de $5\sigma = 0.1$, enquanto a normal truncada garante $|w| \leq 0.04$. Cortar as caudas reduz o desvio padrão empírico de $0.02$ para cerca de $0.0176$. Receitas com $\sigma$ fixo como o BERT simplesmente aceitam essa leve redução, ao passo que esquemas que preservam a variância reescalonam os valores após o truncamento para atingir exatamente a variância-alvo.

<!--en:571b69e3-->
## Inicializadores Personalizados e Edições Diretas

<!--en:9cf8b1b0-->
Sempre que os inicializadores nativos não corresponderem ao que um artigo ou arquitetura exige, podemos escrever nosso próprio inicializador ou editar os tensores de parâmetros diretamente. Ambas as abordagens apoiam-se na interface de inicializadores de cada framework:

<!--en:6250ce76-->
No Gluon, um inicializador é uma subclasse de `init.Initializer` cujo método `_init_weight` preenche no local o array que recebe.

<!--en:a1fe1c6a-->
No PyTorch, um inicializador é uma função que sobrescreve um parâmetro no local.

<!--en:c8d611cc-->
No Keras, um inicializador é um objeto que mapeia `(shape, dtype)` em um tensor: crie uma subclasse de `tf.keras.initializers.Initializer` e implemente `__call__`. As camadas passam então a aceitar uma instância por meio de seus argumentos de inicializador.

<!--en:aa45a973-->
No NNX, um inicializador é qualquer função com a assinatura `(key, shape, dtype) -> array`.

<!--en:902e89a0-->
### Uma Regra com Ganho à Nossa Escolha

<!--en:e90c85b3-->
Implementamos agora a regra normal parametrizada por ganho apresentada na introdução: sortear pesos com desvio padrão $g/\sqrt{n_\textrm{in}}$ para qualquer ganho escolhido $g$. A inicialização de He corresponde a $g = \sqrt{2}$, e nossos experimentos com redes residuais abaixo também testarão $g = 1$, $g = 1/\sqrt{N}$ (para $N$ blocos) e $g = 0$ na projeção de saída de cada bloco. Escrever um único inicializador reutilizável trata os quatro casos de maneira limpa.

<!--en:3c1cfdd3-->
A subclasse armazena o ganho. Um peso no Gluon tem forma $(n_\textrm{out}, n_\textrm{in})$:

<!--en:d2114cd4-->
A função segue a convenção de `torch.nn.init`: sobrescreve o tensor recebido e seu nome termina com sublinhado. Um peso no PyTorch tem forma $(n_\textrm{out}, n_\textrm{in})$:

<!--en:708ae98b-->
A subclasse armazena o ganho. Um kernel no Keras tem forma $(n_\textrm{in}, n_\textrm{out})$:

<!--en:a166fe8a-->
Uma função do ganho retorna o inicializador. Um kernel no NNX tem forma $(n_\textrm{in}, n_\textrm{out})$:

<!--en:1621841d-->
### Edições Diretas

<!--en:394186ab-->
Ocasionalmente queremos modificar valores de parâmetros diretamente, seja logo após a inicialização, seja após carregar pesos. Como a ReLU é positivamente homogênea, dividir pela metade os pesos da última camada em nossa pilha de dez camadas reduz pela metade cada ativação de saída e deve, portanto, reduzir o quadrado médio da saída por um fator de quatro.

<!--en:d09c81f1-->
`weight.data()[:] *= 0.5` edita o array subjacente no local fora de `autograd.record()`.

<!--en:b59385f9-->
Envolva edições no local sobre tensores-folha `nn.Parameter` em `with torch.no_grad():` para que o autograd não as rejeite.

<!--en:1ca11600-->
`w.assign(0.5 * w)` atualiza a `tf.Variable` no local fora de qualquer `GradientTape`.

<!--en:f1fbd632-->
`kernel[...] *= 0.5` altera o array dentro da variável rastreada `nnx.Param`.

<!--en:fc0e538e-->
Como esperado, o quadrado médio da saída cai para exatamente um quarto de seu valor anterior.

<!--en:3a31b6a7-->
## Inicialização de Redes Residuais

<!--en:e05a429d-->
### Crescimento da Variância ao Longo dos Blocos

<!--en:675db8eb-->
Anteriormente afirmamos que uma pilha residual profunda explode na inicialização mesmo quando cada camada individual segue a regra de He. Para provar isso, note que um bloco residual calcula $\mathbf{x}_{k+1} = \mathbf{x}_k + f_k(\mathbf{x}_k)$. Tome o corpo de duas camadas da :numref:`sec_model_construction`, expandido quatro vezes no meio como em muitos blocos residuais modernos e transformers: uma camada linear da largura $d$ para $4d$, uma ReLU e uma *projeção de saída* linear de $4d$ de volta para $d$. Todos os vieses começam em zero. A primeira camada usa a inicialização de He ($g = \sqrt{2}$) porque é seguida por uma ReLU, enquanto a projeção de saída usa desvio padrão $g/\sqrt{4d}$ para um ganho $g$ que deixamos livre (sendo $g = 1$ a regra padrão para camadas lineares da :numref:`sec_numerical_stability`).

<!--en:666bb71c-->
![O quadrado médio do sinal em cada ponto de um bloco residual. A camada de He dobra $m_k$, a ReLU o divide pela metade novamente e a projeção de saída o multiplica por $g^2$. O caminho identidade transporta $m_k$ ao redor do corpo, e os dois quadrados médios somam-se na adição.](../img/bg-res-variance.svg)

<!--en:f9ef1c3c-->
Seja $m_k$ o quadrado médio dos elementos de $\mathbf{x}_k$; a :numref:`fig_bg_res-variance` acompanha sua evolução pelo bloco. Passar pela primeira camada linear dobra $m_k$, e a ReLU o reduz pela metade de volta para $m_k$ (:numref:`subsec_he_init`). Em seguida, a projeção de saída escalona o quadrado médio por $4d \cdot g^2/(4d) = g^2$, de modo que a saída do corpo $f_k(\mathbf{x}_k)$ tem quadrado médio $g^2 m_k$. Agora vem o passo crucial: como os pesos da projeção de saída têm média zero e são independentes de $\mathbf{x}_k$, a saída do corpo $f_k(\mathbf{x}_k)$ é descorrelacionada com o sinal de atalho $\mathbf{x}_k$. Portanto, seus quadrados médios somam-se:

<!--en:9558c174-->
Cada bloco infla o quadrado médio das ativações por $1 + g^2 > 1$ sempre que $g \neq 0$. Em $g = 1$, cada bloco dobra a variância; assim, ao longo de $N$ blocos, o desvio padrão das ativações cresce por $2^{N/2}$: $2\times$ após 2 blocos, $16\times$ após 8 blocos e $65{,}536\times$ após 32 blocos. Cada camada isolada respeitou a regra de variância de camada única, mas a rede como um todo explodiu porque essa regra local é cega à conexão de atalho que soma a entrada de volta em cada bloco.

<!--en:041f0e21-->
### Reduzindo a Escala da Projeção de Saída

<!--en:071c6ddb-->
Ao longo de $N$ blocos, o fator por bloco acumula-se em $(1 + g^2)^N$. Manter as ativações bem escalonadas em profundidade arbitrária exige, portanto, diminuir $g$ à medida que $N$ cresce. Escolher $g^2 = 1/N$, escalonando a projeção de saída de cada corpo por $1/\sqrt{N}$, limita esse acúmulo de forma limpa:

<!--en:647ea4c7-->
pois $(1 + 1/N)^N$ cresce monotonicamente até $e$. O desvio padrão das ativações agora cresce no máximo por $\sqrt{e} \approx 1.65$, independentemente da profundidade ($1.5$ após 2 blocos, $1.60$ após 8 e $1.64$ após 32). Esse mesmo escalonamento por $1/\sqrt{N}$ é amplamente utilizado na prática: o GPT-2 :cite:`Radford.Wu.Child.ea.2019`, por exemplo, reduz o desvio padrão inicial da projeção de saída de cada *ramo* residual por $1/\sqrt{N}$, em que $N$ é o número total de ramos residuais da rede. Seus blocos normalizam suas entradas, de modo que o crescimento é aditivo em vez de multiplicativo (veja os exercícios), e o mesmo escalonamento mantém a soma limitada. O método Fixup :cite:`Zhang.Dauphin.Ma.2019` deduz um escalonamento dependente da profundidade desse tipo para redes residuais sem nenhuma camada de normalização.

<!--en:688036a4-->
### Projeções de Saída Nulas

<!--en:d2050dd3-->
E se levarmos essa ideia ao limite e definirmos $g = 0$? À primeira vista, inicialização com zero parece perigosa: zerar *todos* os pesos prende todas as unidades ocultas em simetria idêntica para sempre (:numref:`sec_numerical_stability`). Zerar *apenas* a projeção de saída de cada corpo residual é completamente diferente. No passo zero, todo corpo produz zero, de modo que cada bloco atua como um mapeamento identidade exato e a rede inteira começa bem-comportada enquanto a profundidade entra em ação gradualmente durante o treinamento. A simetria nunca congela o aprendizado porque a primeira camada do corpo mantém seus pesos aleatórios: na primeira passagem reversa, a projeção de saída recebe um gradiente não nulo (já que suas entradas vindas da ReLU são não nulas), afastando-se de zero imediatamente, e do segundo passo em diante os gradientes fluem livremente também para a primeira camada. A :numref:`fig_bg_zero-out-proj` apresenta os três estágios e os contrasta com a armadilha de zerar todos os pesos.

<!--en:4fa35449-->
![Zerando apenas a projeção de saída $W_{\mathrm{out}}$ de um corpo residual. Na primeira passagem direta, o corpo produz $f = 0$, de modo que o bloco é a identidade, mas as ativações ocultas $\mathbf{h}$ são não nulas. Assim, a primeira passagem reversa entrega a $W_{\mathrm{out}}$ o gradiente não nulo $\boldsymbol{\delta}\mathbf{h}^\top$, em que $\boldsymbol{\delta}$ é o gradiente que chega à saída do corpo, enquanto $W_{\mathrm{in}}$ não recebe gradiente. A partir do passo seguinte, ambas as camadas treinam. Linha inferior: com ambas as camadas zeradas, $\mathbf{h} = 0$ e nenhuma camada jamais recebe gradiente.](../img/bg-zero-out-proj.svg)

<!--en:2bd65afb-->
Ramos inicializados com zero têm uma linhagem clara. :citet:`Goyal.Dollar.Girshick.ea.2017` zeraram o fator de escala final de cada bloco residual para treinar ResNets com minilotes grandes. O Fixup combina projeções de saída nulas com seu escalonamento dependente da profundidade. Trabalhos posteriores substituem a matriz nula por um único escalar aprendível por ramo que começa em zero :cite:`De.Smith.2020,Bachlechner.Majumder.Mao.ea.2021`.

<!--en:f4419e59-->
### Medindo a Variância ao Longo da Profundidade

<!--en:9f32ca44-->
Testamos agora empiricamente as três previsões. `WideResidualBlock` implementa nosso bloco residual $d \to 4d \to d$ usando nosso inicializador normal personalizado escalonado por ganho, com ganho $\sqrt{2}$ na camada de expansão e um `out_gain` configurável na projeção de saída:

<!--en:f6b03778-->
Em seguida, `std_across_depth` constrói uma pilha de `num_blocks` blocos de largura 64, alimenta-a com 256 entradas $\mathcal{N}(0, 1)$ e acompanha o desvio padrão das ativações na entrada e após cada bloco:

<!--en:b7b94990-->
Comparamos os três esquemas de ganho: sem escalonamento ($g = 1$), escalonado ($g = 1/\sqrt{N}$) e nulo ($g = 0$), imprimindo os desvios padrão finais para $N = 2, 8, 32$ e traçando o perfil completo ao longo da profundidade em $N = 32$:

<!--en:49d922c0-->
As curvas empíricas confirmam nossa análise. A pilha sem escalonamento cresce aproximadamente por $\sqrt{2}$ a cada bloco (uma reta na escala logarítmica), atingindo valores entre cerca de 20 000 e 200 000 após 32 blocos (a maioria das execuções individuais fica ligeiramente abaixo do valor teórico $\sqrt{\mathbb{E}[m_{32}]} = 65{,}536$ porque multiplicar fatores positivos aleatórios produz uma distribuição assimétrica à direita cuja mediana fica abaixo da raiz quadrada de sua média). Com ativações iniciais já na casa das dezenas de milhares, nem vale a pena tentar treinar a pilha sem escalonamento. Em contrapartida, a pilha escalonada por $1/\sqrt{N}$ permanece confortavelmente entre 1.4 e 1.9 em todas as profundidades, confirmando nossa previsão de 1.5–1.65, enquanto zerar as projeções de saída mantém o desvio padrão constante em 1 ao longo de todos os 32 blocos.

<!--en:86496eb7-->
Executar um diagnóstico rápido de passagem direta como esse captura inicializações defeituosas imediatamente, antes de desperdiçar tempo de GPU em treinamento. Note, contudo, que ele não pode dizer se o escalonamento por $1/\sqrt{N}$ ou a inicialização nula otimizará mais rápido quando o treinamento começar: ambos preservam a escala do sinal no passo zero, diferindo apenas em se os ramos residuais já partem ativos ou despertam ao longo das primeiras atualizações.

<!--en:b1cb85bb-->
Por fim, lembre-se de que a inicialização controla apenas o passo zero. À medida que os passos de gradiente atualizam os pesos, nada na inicialização por si só garante que as ativações permaneçam bem escalonadas; é aí que entram as camadas de normalização (:numref:`sec_batch_norm`).

<!--en:30ac03ff-->
## Resumo

<!--en:1d69c352-->
Os inicializadores padrão dos frameworks não usam a inicialização de He, de modo que redes profundas sem camadas de normalização exigem inicialização explícita (aplicada por argumentos de construtor, funções em toda a árvore ou edições diretas no local), e normais truncadas evitam raros valores discrepantes extremos em modelos grandes. Fundamentalmente, regras de variância por camada (:numref:`sec_numerical_stability`) não bastam para arquiteturas residuais: somar o corpo de cada bloco de volta à sua entrada multiplica o quadrado médio das ativações por $1 + g^2$, fazendo com que $g = 1$ exploda por um fator de $\sqrt{2}$ a cada bloco. Escalonar a projeção de saída de cada bloco por $1/\sqrt{N}$ limita o crescimento das ativações a $\sqrt{e}$ para qualquer profundidade $N$, enquanto zerar a projeção de saída inicia cada bloco como a identidade sem prender a rede na simetria.

<!--en:2294243a-->
## Exercícios

<!--en:0b8f0959-->
1. **Normal truncada.** Para uma distribuição normal truncada em
   $\pm 2\sigma$: qual fração dos sorteios o corte descarta, e em quanto
   ele reduz o desvio padrão? Nenhuma das duas grandezas possui forma fechada
   elementar; expresse ambas em termos da densidade e da função de distribuição
   acumulada da normal padrão e avalie-as usando valores tabelados.
   Verifique o desvio padrão comparando-o com a saída impressa da
   demonstração na :numref:`subsec_truncated_normals`, e a fração descartada
   contando os elementos do sorteio normal comum que caem além de $\pm 2\sigma$.

<!--en:e7513012-->
2. [code] **Entradas normalizadas.** Muitas redes residuais normalizam a
   entrada de cada corpo: o corpo lê $\mathbf{x}_k / r_k$, em que $r_k$
   é a raiz quadrática média dos elementos de $\mathbf{x}_k$ para cada
   exemplo, em vez de $\mathbf{x}_k$.
    1. Mostre que a saída do corpo passa então a ter quadrado médio $g^2$, qualquer que seja a
       escala de $\mathbf{x}_k$, e que para $m_0 = 1$ o quadrado médio
       após $N$ blocos é $1 + N g^2$. Como o crescimento com a profundidade
       se compara ao dos blocos não normalizados desta seção?
    1. Qual ganho mantém o quadrado médio ao final da pilha igual a 2
       para todo $N$? Compare-o com o escalonamento do GPT-2.
    1. Adicione a normalização a `WideResidualBlock`, meça o desvio padrão
       ao longo da profundidade para $g = 1$ e $g = 1/\sqrt{N}$ em $N = 32$,
       e compare os resultados com suas previsões e com o gráfico medido na
       :numref:`subsec_variance_across_depth`.

<!--en:8ea92892-->
3. [code] **Inicialização de Kaiming.** Implemente os inicializadores de Kaiming (He)
   da :numref:`subsec_he_init`, uniforme e normal, com um argumento
   explícito `nonlinearity` que alterne o ganho entre `'relu'`
   e `'linear'`.
    1. Verifique ambos no peso de uma camada com 512 entradas e 256
       saídas quanto à média, ao desvio padrão e ao intervalo: o inicializador
       normal contra o inicializador normal escalonado desta
       seção, e o inicializador uniforme contra seu
       limitante e seu desvio padrão previstos. Explique qualquer diferença no
       intervalo.
    1. Aplique seu inicializador normal à pilha da
       :numref:`subsec_variance_across_depth` usando o ganho `'relu'` em
       ambas as camadas de cada bloco. Preveja o fator pelo qual cada bloco
       multiplica o quadrado médio e confira-o contra uma curva medida
       adicionada ao gráfico da :numref:`subsec_variance_across_depth`.

    *Adaptado de CMU 10-714, [Homework 2](https://github.com/dlsyscourse/hw2)
    e [Homework 4](https://github.com/dlsyscourse/hw4).*

<!--en:87579008-->
4. [code] **Gradientes ao longo da profundidade.** ● A passagem reversa por um bloco
   multiplica o gradiente pela jacobiana transposta de
   $\mathbf{x} \mapsto \mathbf{x} + f(\mathbf{x})$.
    1. Repita o argumento desta seção para a passagem reversa. Mostre que
       o corpo multiplica o quadrado médio do gradiente por $g^2$,
       embora a passagem reversa some sobre as saídas de cada camada
       em vez de suas entradas, de modo que cada bloco volta a multiplicá-lo por
       $1 + g^2$.
    1. Verifique a previsão para as três escolhas de ganho em $N = 32$:
       calcule o gradiente da soma das saídas da pilha em
       relação à sua entrada e compare seu quadrado médio com o do
       gradiente na saída.

<!--en:4e24f4d9-->
5. [code] **Calibração orientada por dados.** ● Inicialize a pilha da
   :numref:`subsec_variance_across_depth` com a escolha não escalonada de
   ganho e, em seguida, calibre-a bloco a bloco em um minilote de
   entradas com variância unitária.
   Para cada bloco em sequência, propague o minilote até esse bloco,
   meça o desvio padrão da saída de seu corpo
   $f_k(\mathbf{x}_k)$ e reescalone a projeção de saída do bloco para que
   esse desvio padrão passe a ser $1/\sqrt{N}$. Isso adapta a
   inicialização sequencial por camada de variância unitária de
   :citet:`Mishkin.Matas.2016` a uma pilha residual.
    1. Explique por que os blocos devem ser calibrados em ordem, e não todos
       de uma só vez a partir de uma única passagem direta.
    1. Explique por que a calibração tem como alvo a saída do corpo em vez
       da saída completa do bloco $\mathbf{x}_k + f_k(\mathbf{x}_k)$.
    1. Preveja o desvio padrão ao final da pilha calibrada.
       Trace a curva calibrada de profundidade versus desvio padrão ao lado
       da curva da escolha escalonada de ganho, e explique a diferença.

<!--en:c9cd8213-->
[Discussões](https://d2l.discourse.group/t/36754)

<!--en:63ca25c0-->
Inicialização de Parâmetros<br>**padrões dos frameworks · inicializadores na árvore · normais truncadas · variância residual $(1 + g^2)^N$ · escalonamento por $1/\sqrt{N}$ e zero**

<!--en:ead987e9-->
::: {.slide title="Por Que a Inicialização de He por Camada Ainda Explode em ResNets"}

<!--en:4bb8ae0b-->
[O Paradoxo da Inicialização Residual]{.kicker}

<!--en:9f7049f6-->
- **Conexões de atalho aditivas:** cada bloco residual calcula $\mathbf{x}_{k+1} = \mathbf{x}_k + f_k(\mathbf{x}_k)$.

<!--en:99a6e699-->
- **Variâncias descorrelacionadas somam-se:** quando tanto $\mathbf{x}_k$ quanto $f_k(\mathbf{x}_k)$ têm quadrado médio unitário e são descorrelacionados, sua soma tem o **dobro** do quadrado médio ($2\times$ de variância por bloco).

<!--en:0950e4cd-->
- **Explosão exponencial com a profundidade:** ao longo de $N = 32$ blocos residuais, o desvio padrão das ativações acumula $2^{32/2} = 2^{16} = 65{,}536\times$ no passo $0$.

<!--en:3d87873d-->
::: {.slide title="Inicializadores Padrão Não Usam a Inicialização de He" only="pytorch"}

<!--en:c9f9870b-->
[Por Que os Padrões Colapsam Pilhas ReLU Profundas]{.kicker}

<!--en:3f3a2187-->
- **Multiplicador padrão de variância por camada ReLU ($\frac{1}{2}n_{\text{in}}\sigma^2$):** `nn.Linear` sorteia de $U(\pm 1/\sqrt{n_{\text{in}}})$, logo $\sigma^2 = \frac{1}{3n_{\text{in}}}$ e cada camada multiplica o quadrado médio por $\frac{1}{6}$ ($6^{-10} \approx 1.7 \times 10^{-8}$ após 10 camadas).

<!--en:0324cefa-->
- **A inicialização de He** ($\sigma^2 = 2/n_{\text{in}}$) mantém o multiplicador exatamente em $1$.

<!--en:48656355-->
::: {.slide title="Inicializadores Padrão Não Usam a Inicialização de He" only="tensorflow"}

<!--en:c9f9870b-2-->
[Por Que os Padrões Colapsam Pilhas ReLU Profundas]{.kicker}

<!--en:667b5732-->
- **Multiplicador padrão de variância por camada ReLU ($\frac{1}{2}n_{\text{in}}\sigma^2$):** `Dense` usa a uniforme de Glorot; para $n_{\text{in}} = n_{\text{out}}$ isso fornece $\sigma^2 = \frac{1}{n_{\text{in}}}$ e um multiplicador de $\frac{1}{2}$ ($2^{-10} \approx 9.8 \times 10^{-4}$ após 10 camadas).

<!--en:0324cefa-2-->
- **A inicialização de He** ($\sigma^2 = 2/n_{\text{in}}$) mantém o multiplicador exatamente em $1$.

<!--en:d12b2438-->
::: {.slide title="Inicializadores Padrão Não Usam a Inicialização de He" only="jax"}

<!--en:c9f9870b-3-->
[Por Que os Padrões Colapsam Pilhas ReLU Profundas]{.kicker}

<!--en:97d082c1-->
- **Multiplicador padrão de variância por camada ReLU ($\frac{1}{2}n_{\text{in}}\sigma^2$):** `nnx.Linear` usa a normal de LeCun, $\sigma^2 = \frac{1}{n_{\text{in}}}$, de modo que cada camada multiplica o quadrado médio por $\frac{1}{2}$ ($2^{-10} \approx 9.8 \times 10^{-4}$ após 10 camadas).

<!--en:0324cefa-3-->
- **A inicialização de He** ($\sigma^2 = 2/n_{\text{in}}$) mantém o multiplicador exatamente em $1$.

<!--en:cdc8aaf7-->
::: {.slide title="Inicializadores Padrão Não Usam a Inicialização de He" only="mxnet"}

<!--en:c9f9870b-4-->
[Por Que os Padrões Colapsam Pilhas ReLU Profundas]{.kicker}

<!--en:2e2cb1d0-->
- **Multiplicador padrão de variância por camada ReLU ($\frac{1}{2}n_{\text{in}}\sigma^2$):** `nn.Dense` sorteia de $U(-0.07, 0.07)$, um multiplicador de $0.21$ na largura $256$ ($\approx 1.6 \times 10^{-7}$ após 10 camadas).

<!--en:0324cefa-4-->
- **A inicialização de He** ($\sigma^2 = 2/n_{\text{in}}$) mantém o multiplicador exatamente em $1$.

<!--en:97915821-->
::: {.slide title="Aplicando a Inicialização de He em uma Árvore de 10 Camadas"}

<!--en:40fcfc2c-->
[Inicialização em Toda a Árvore]{.kicker}

<!--en:3327a490-->
- Percorrer a árvore de módulos para aplicar a inicialização de He ($\sigma = \sqrt{2 / n_{\text{in}}}$) restaura o quadrado médio de saída de uma pilha ReLU de 10 camadas para a ordem de um.

<!--en:6c981907-->
::: {.slide title="Percorrendo a Árvore para Aplicar a Inicialização de He"}

<!--en:40fcfc2c-2-->
[Inicialização em Toda a Árvore]{.kicker}

<!--en:bc871219-->
::: {.slide title="Normais Truncadas Eliminam Valores Discrepantes Extremos na Inicialização"}

<!--en:2e227be1-->
[Limitando Sorteios nas Caudas em Grande Escala]{.kicker}

<!--en:50d85ee0-->
- Entre $10^8$ pesos, uma gaussiana gera dezenas de valores extremos $>5\sigma$. O BERT e o ViT usam uma **normal truncada** que sorteia novamente amostras fora de $\pm 2\sigma$ (desvio padrão $\approx 0.88\times$):

<!--en:b382ea61-->
::: {.slide title="Escrevendo um Inicializador Personalizado Parametrizado por Ganho" only="pytorch,mxnet"}

<!--en:b3fa61f9-->
[Interface de Inicializador Personalizado]{.kicker}

<!--en:65b4a3cf-->
- Implementamos um inicializador normal reutilizável com desvio padrão $\sigma = g / \sqrt{n_{\text{in}}}$ (os pesos são armazenados como `(n_out, n_in)`):

<!--en:3c28b707-->
::: {.slide title="Escrevendo um Inicializador Personalizado Parametrizado por Ganho" only="tensorflow,jax"}

<!--en:b3fa61f9-2-->
[Interface de Inicializador Personalizado]{.kicker}

<!--en:aef389a6-->
- Implementamos um inicializador normal reutilizável com desvio padrão $\sigma = g / \sqrt{n_{\text{in}}}$ (os kernels são armazenados como `(n_in, n_out)`):

<!--en:9de1d271-->
::: {.slide title="Editando Tensores de Parâmetros Diretamente no Local"}

<!--en:f4dd4886-->
[Manipulação Direta de Pesos]{.kicker}

<!--en:32be834a-->
Também é possível reescalonar ou editar tensores de parâmetros diretamente no local. Como a ReLU é positivamente homogênea, dividir os pesos da camada final pela metade reduz o quadrado médio da saída a um quarto:

<!--en:52e8d812-->
::: {.slide title="Deduzindo o Crescimento da Variância em um Bloco Residual"}

<!--en:c82ffbad-->
[Análise de Variância do Bloco Residual]{.kicker}

<!--en:5cb33b84-->
1. **Expansão + ReLU preservam a escala de entrada:** a camada de He $d \to 4d$ ($\text{Var} = 2/d$) dobra o quadrado médio para $2m_k$, e a ReLU o reduz pela metade de volta a $m_k$.

<!--en:1e112da2-->
2. **A projeção de saída escalona por $g^2$:** a projeção $4d \to d$ ($\text{Var} = g^2/(4d)$) produz quadrado médio do corpo igual a $g^2 m_k$.

<!--en:024d4efc-->
3. **Atalho e corpo descorrelacionados somam-se:** $\mathbb{E}[\mathbf{x}_k^\top f_k(\mathbf{x}_k)] = 0 \implies m_N = (1 + g^2)^N m_0$.

<!--en:7fb08e55-->
::: {.slide title="Três Esquemas de Ganho para Pilhas Residuais de Profundidade N"}

<!--en:44f46334-->
[Controlando o Acúmulo ao Longo da Profundidade]{.kicker}

<!--en:125ac519-->
- **Sem escalonamento ($g = 1$):** dobra a variância por bloco ($m_N = 2^N m_0$), explodindo o desvio padrão das ativações em $2^{16} = 65{,}536\times$ para $N = 32$.

<!--en:e701b842-->
- **Escalonado pela profundidade ($g = 1/\sqrt{N}$, GPT-2):** multiplica a variância por $1 + 1/N$ por bloco, limitando $m_N \le e\,m_0$ ($\text{std} \le \sqrt{e} \approx 1.65\times$).

<!--en:6f339093-->
- **Inicializado com zero ($g = 0$, Fixup):** inicia cada bloco residual como um mapeamento identidade exato ($m_N = m_0$, $\text{std} = 1.00\times$).

<!--en:685cfc63-->
::: {.slide title="Por Que Escalonar por 1/√N Limita o Crescimento a √e em Qualquer Profundidade"}

<!--en:ccee0831-->
[A Regra de Escalonamento Residual do GPT-2]{.kicker}

<!--en:10773cc4-->
- **Limitante independente da profundidade:** como $(1 + 1/N)^N \nearrow e$, o desvio padrão das ativações nunca excede $\sqrt{e} \approx 1.65\times$ a escala da entrada — tenha o modelo 8, 32 ou 1000 blocos.

<!--en:7c37133f-->
- **Usado na prática:** o GPT-2 reduz por $1/\sqrt{N}$ o desvio padrão inicial da projeção de saída de cada ramo residual.

<!--en:781f5f9d-->
::: {.slide title="Por Que Zerar as Projeções de Saída Evita a Armadilha da Simetria"}

<!--en:75f1be44-->
[Projeções de Saída Nulas (g = 0)]{.kicker}

<!--en:0c83a622-->
- **Passo 0 (rede identidade):** zerar *apenas* a projeção de saída ($\mathbf{W}_{\text{out}} = \mathbf{0}$) define $f_k(\mathbf{x}_k) = \mathbf{0}$, de modo que $\mathbf{x}_{k+1} = \mathbf{x}_k$ com variância unitária.

<!--en:ed7d43e8-->
- **Passagem reversa do passo 1 (quebra do zero):** como a camada de expansão ($d \to 4d$) tem pesos de He aleatórios, suas ativações pós-ReLU $\mathbf{h}_k$ são não nulas e distintas.

<!--en:560efa37-->
- **Ativação imediata:** $\nabla_{\mathbf{W}_{\text{out}}} L = (\nabla_{\mathbf{x}_{k+1}} L)\mathbf{h}_k^\top \neq \mathbf{0}$ atualiza $\mathbf{W}_{\text{out}}$ já no passo 1, permitindo que os gradientes fluam para o corpo do passo 2 em diante.

<!--en:23468837-->
::: {.slide title="WideResidualBlock com Ganho de Saída Configurável"}

<!--en:5e7332f1-->
[Configuração Experimental]{.kicker}

<!--en:ca2d0705-->
Testamos os três esquemas em um bloco residual $d \to 4d \to d$ (`WideResidualBlock`, largura $d = 64$) usando inicialização de He ($g = \sqrt{2}$) na camada de expansão e `out_gain` na projeção de saída:

<!--en:cc2c4972-->
::: {.slide title="Medindo o Desvio Padrão das Ativações ao Longo da Profundidade"}

<!--en:70e4f6ac-->
[Diagnóstico de Passagem Direta]{.kicker}

<!--en:7901f818-->
`std_across_depth` empilha `num_blocks` blocos de largura $d = 64$, passa um minilote de 256 vetores $\mathcal{N}(0, 1)$ e registra o desvio padrão empírico após cada bloco:

<!--en:94131e87-->
::: {.slide title="Verificação Empírica ao Longo de 32 Blocos Residuais"}

<!--en:24d6ce89-->
[Teoria Encontra a Medição]{.kicker}

<!--en:bd9175e1-->
Medir $g = 1$, $1/\sqrt{N}$ e $0$ sobre $N \in \{2, 8, 32\}$ blocos confirma $(1+g^2)^N$:

<!--en:81229fdc-->
- **Sempre execute uma verificação direta no passo 0:** passar um único lote de variância unitária por uma nova arquitetura detecta explosões de variância em milissegundos.

<!--en:36c90c3c-->
::: {.slide title="Teste de Conceitos: Inicialização e Escalonamento Residual"}

<!--en:26a317d8-->
[Teste de Conceitos]{.kicker}

<!--en:4f7fedec-->
Calcule os multiplicadores de variância para estes três cenários de inicialização:

<!--en:3355259e-->
1. Um MLP ReLU de 10 camadas ($256 \to 256$, sem vieses) usa um inicializador $\mathcal{U}(-1/\sqrt{n_{\text{in}}}, 1/\sqrt{n_{\text{in}}})$. Por qual fator cada camada multiplica o quadrado médio das ativações, e o que acontece após 10 camadas?

<!--en:0c1c1141-->
2. Um inicializador sorteia de $\mathcal{N}(0, \sigma^2)$, trunca em $\pm 2\sigma$ (o que reduz o desvio padrão por $0.88$) e reescalona o resultado para que o desvio padrão final seja $\sigma = 0.02$. Qual é a magnitude máxima possível $|w|$ após o reescalonamento?

<!--en:ebce58c3-->
3. Qual é o maior ganho $g$ da projeção de saída que mantém o quadrado médio após $N = 100$ blocos residuais em até $3\times$ o quadrado médio de entrada?

<!--en:557b98b6-->
**Respostas:**

<!--en:c774da1f-->
1. **$\frac{1}{6}$ por camada ($6^{-10} \approx 1.7 \times 10^{-8}$ após 10 camadas):** $\text{Var}(w) = \frac{1}{3 n_{\text{in}}}$ multiplica a variância por $\frac{1}{3}$, e a ReLU a reduz pela metade para $\frac{1}{6}$.

<!--en:f2eadc11-->
2. **$|w|_{\max} = \frac{2\sigma}{0.88} \approx 2.27\sigma = 0.0455$:** o reescalonamento divide o corte de $\pm 0.04$ por $0.88$.

<!--en:547ac629-->
3. **$g \le \sqrt{3^{1/100} - 1} \approx \sqrt{\ln(3)/100} \approx 0.105$** (próximo de $1/\sqrt{100} = 0.10$, que resulta em $1.01^{100} \approx 2.70$).

<!--en:efdf9274-->
::: {.slide title="Resumo: Inicialização de Parâmetros"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:f2767a5e-->
- **Inicialização por camada e na árvore:** $\sigma = g/\sqrt{n_{\text{in}}}$ ($g = \sqrt{2}$ para ReLU) aplicada em toda a árvore de módulos impede o decaimento do sinal em redes profundas; normais truncadas cortam valores discrepantes $>2\sigma$.

<!--en:1e256ed2-->
- **Acúmulo de variância residual:** $m_{k+1} = (1 + g^2)m_k \implies m_N = (1 + g^2)^N m_0$ explode como $2^N$ quando $g = 1$.

<!--en:554487e1-->
- **Escalonamento de ramos residuais:** definir o ganho da projeção de saída como $g = 1/\sqrt{N}$ limita o crescimento do desvio padrão a $\sqrt{e} \approx 1.65\times$, enquanto $g = 0$ parte de um mapeamento identidade exato.
