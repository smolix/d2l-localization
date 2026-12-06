<!--en:1cfabb9f-->
# Introdução

<!--en:e76b887f-->
Até recentemente, quase todo programa de computador com o qual você interagia em um dia comum era codificado como um conjunto rígido de regras especificando como ele deveria se comportar. Digamos que quiséssemos escrever uma aplicação para administrar uma loja virtual. Depois de algumas horas reunidos em torno de um quadro branco, poderíamos definir as linhas gerais de um projeto funcional: os usuários interagem com a loja por meio de um navegador ou aplicativo móvel; um banco de dados acompanha estoques, carrinhos de clientes e pedidos anteriores; e, no coração do sistema, a *lógica de negócio* explicita regras que mapeiam cada evento previsto para a ação correspondente. Quando um cliente clica para adicionar um item ao carrinho, o programa insere uma linha vinculando o ID daquele usuário ao ID do produto. Percorremos casos extremos (o que acontece se alguém finalizar a compra com o carrinho vazio?), corrigimos alguns erros nos testes e lançamos o sistema *antes* mesmo de ver um cliente real. Quando é possível elaborar regras explícitas que funcionam $100\%$ das vezes, você não deveria se preocupar com aprendizado de máquina.

<!--en:55cc3f8d-->
Felizmente para a comunidade de aprendizado de máquina, muitas tarefas que adoraríamos automatizar não se curvam tão facilmente à engenhosidade humana. Imagine voltar àquele quadro branco com os programadores mais brilhantes que você conhece para enfrentar qualquer um dos problemas a seguir:

<!--en:3ec5ac63-->
* Escrever um programa que preveja o tempo de amanhã dadas informações geográficas, imagens de satélite e uma janela recente de observações passadas.

<!--en:5996621b-->
* Escrever um programa que receba uma pergunta em texto livre e a responda com precisão, escrevendo e executando código quando a resposta exigir um cálculo.

<!--en:9f64000b-->
* Escrever um programa que identifique cada pessoa e cada veículo em uma cena de rua e trace um contorno ao redor de cada um.

<!--en:733eb713-->
* Escrever um programa que recomende livros ou músicas de que um usuário vá gostar, escolhidos entre milhões de candidatos que ele jamais encontraria por conta própria.

<!--en:6f5db7ca-->
* Escrever um programa que preveja a estrutura tridimensional na qual uma proteína se dobra apenas a partir de sua sequência de aminoácidos.

<!--en:f002efdf-->
Para cada uma dessas tarefas, até programadores de elite teriam dificuldade em escrever regras explícitas do zero. Às vezes o padrão subjacente muda ao longo do tempo, de modo que qualquer sistema bem-sucedido precisa se adaptar continuamente. Com mais frequência, a relação entre entradas e saídas, seja entre pixels brutos e fronteiras de objetos ou entre sequências de aminoácidos e geometrias dobradas, depende de milhões de interações sutis cujas regras não conseguimos enunciar conscientemente, mesmo quando nossos próprios olhos e ouvidos resolvem a tarefa sem esforço.

<!--en:6691fdac-->
O *aprendizado de máquina* é o estudo de algoritmos que melhoram em uma tarefa por meio da experiência, tipicamente na forma de dados observacionais ou de interação com um ambiente. Enquanto uma loja baseada em regras se comporta de modo idêntico no milionésimo cliente e no primeiro até que um desenvolvedor reescreva o código, um sistema de aprendizado de máquina refina seu comportamento a partir de dados. Este livro ensina os fundamentos e a prática do *aprendizado profundo*: a família de métodos de aprendizado em múltiplas camadas que impulsiona os avanços modernos em linguagem, visão, fala, ciência e tomada de decisão.

<!--en:c49056db-->
## Um Exemplo Motivador

<!--en:b6eafc55-->
Suponha que você entre em um carro, diga *“Hey Siri”* e peça o caminho até a cafeteria mais próxima. Em um ou dois segundos, o telefone desperta, transcreve seu pedido, escolhe uma rota e estima seu horário de chegada. Essa breve troca já aciona vários modelos de aprendizado de máquina.

<!--en:212742dd-->
Considere apenas o primeiro passo: responder a uma *palavra de ativação* como *“Alexa”*, *“OK Google”* ou *“Hey Siri”* (:numref:`fig_wake_word`). Imagine sentar-se em uma sala silenciosa apenas com um computador e um editor de código para escrever um reconhecedor de palavra de ativação a partir dos primeiros princípios. A cada segundo, o microfone de um telefone grava cerca de $16{,}000$ números (ou $44{,}100$ em áudio com qualidade de CD), cada um medindo a amplitude da pressão do ar em um instante. Que regra explícita poderia mapear de forma confiável um array de um segundo com $16{,}000$ números brutos para $\{\textrm{yes}, \textrm{no}\}$ através de diferentes vozes, sotaques, ambientes e ruídos de trânsito ao fundo? Se você travou, não se preocupe. Ninguém sabe escrever essa regra manualmente tampouco.

<!--en:67d44c1b-->
![Os dois modelos por trás de uma solicitação por voz. Um pequeno modelo de palavra de ativação no telefone escuta continuamente e responde sim ou não. Quando ele dispara, um grande modelo assistente em um centro de dados processa a solicitação em si. Ambos são treinados pela mesma receita.](../img/wake-word.svg)

<!--en:75046faf-->
Eis o truque. Mesmo sem conseguirmos explicitar a regra que mapeia ondas sonoras em palavras, conseguimos rotular exemplos por conta própria sem esforço. Podemos, portanto, coletar um *conjunto de dados* com milhares de trechos de áudio pareados com rótulos indicando se cada trecho contém a palavra de ativação. Em vez de codificar rigidamente um reconhecedor, escrevemos um programa flexível cujo comportamento de entrada–saída é governado por *parâmetros* numéricos ajustáveis, que funcionam como botões que podemos girar. Uma vez fixados os parâmetros, chamamos o programa de *modelo*; o conjunto de todos os mapeamentos alcançáveis ao girar os botões é uma *família de modelos*; e o metaprograma que ajusta os botões usando dados é um *algoritmo de aprendizado*.

<!--en:8a6ee67e-->
Bem escolhida, a mesma família de modelos poderia reconhecer *“Alexa”* sob uma configuração de seus botões e *“Apricot”* sob outra. Com ajustes aleatórios dos botões, é claro, ela não reconhece nenhuma das duas. O *treinamento* é o laço iterativo pelo qual os dados guiam os botões rumo a valores úteis (:numref:`fig_ml_loop`):

<!--en:00ab0fb7-->
1. Inicialize os parâmetros do modelo aleatoriamente, de modo que ele comece sem saber nada.

<!--en:af8386a3-->
1. Amostre exemplos do conjunto de dados (trechos de áudio pareados com rótulos $\{\textrm{yes}, \textrm{no}\}$).

<!--en:3d939e9d-->
1. Ajuste ligeiramente os parâmetros para que as previsões do modelo correspondam melhor aos rótulos nesses exemplos.

<!--en:89b61ac8-->
1. Repita os Passos 2 e 3 até que o desempenho pare de melhorar.

<!--en:3d381678-->
![Um processo típico de treinamento.](../img/ml-loop.svg)

<!--en:cb8cdf62-->
Você pode pensar nesse paradigma como *programar com dados*. Notavelmente, voltando à :numref:`fig_wake_word`, exatamente essa mesma receita alimenta as duas pontas da sua solicitação por voz: o minúsculo detector de palavra de ativação que roda continuamente consumindo miliwatts no telefone (com cerca de cem mil parâmetros) e o assistente conversacional em um centro de dados (com centenas de bilhões de parâmetros), capaz de responder a perguntas abertas, traduzir idiomas ou depurar software.

<!--en:a48d4684-->
## Componentes Principais

<!--en:d1d8ad46-->
Prever rótulos conhecidos a partir de entradas, como na detecção de palavras de ativação, chama-se *aprendizado supervisionado*. Tanto no aprendizado supervisionado quanto em todos os demais paradigmas deste livro, quatro ingredientes centrais se repetem:

<!--en:d284bd84-->
1. **Dados** a partir dos quais aprender.

<!--en:afe3a480-->
1. Um **modelo** que especifica como as entradas são transformadas em saídas.

<!--en:51479f24-->
1. Uma **função objetivo** que quantifica quão bem o modelo desempenha a tarefa.

<!--en:12867292-->
1. Um **algoritmo de otimização** que ajusta os parâmetros do modelo para melhorar o objetivo.

<!--en:3e600d96-->
### Dados

<!--en:3140127f-->
Um conjunto de dados é uma coleção de *exemplos* (também chamados de *pontos de dados*, *instâncias* ou *amostras*). Cada exemplo traz atributos numéricos chamados de *características* (ou *entradas* / *covariáveis*) e, em problemas supervisionados, um alvo designado chamado de *rótulo*.

<!--en:29b09686-->
Às vezes, todos os exemplos têm o mesmo número de características, formando um vetor de comprimento fixo cujo tamanho é a *dimensionalidade* da entrada. Uma fotografia colorida $200 \times 200$ guarda $200 \times 200 \times 3 = 120{,}000$ valores de brilho nos canais vermelho, verde e azul; o prontuário de internação de um paciente hospitalar pode reunir um vetor fixo de sinais vitais, exames laboratoriais e diagnósticos para prever a sobrevivência em 30 dias. Vetores de comprimento fixo são convenientes, mas grande parte do mundo se recusa a caber perfeitamente em uma caixa fixa. Fotografias na web aparecem em todas as resoluções e proporções de tela, e avaliações de clientes variam de duas palavras (*“é péssimo!”*) a várias páginas. Na prática, dividimos textos em *tokens* discretos (palavras ou pedaços de subpalavras) e representamos cada documento como uma sequência de comprimento variável de IDs de tokens. Um ponto forte característico do aprendizado profundo é a naturalidade com que arquiteturas modernas lidam diretamente com imagens, áudios e textos de comprimento variável.

<!--en:499e4aaa-->
Tanto a quantidade quanto a qualidade dos dados importam. Redes profundas expressivas prosperam em escala: modelos de linguagem modernos são treinados em corpora da ordem de dez trilhões ($10^{13}$) de tokens, nos quais suposições simplificadoras rígidas podem dar lugar a ricas estruturas aprendidas. Ainda assim, volume nunca salva dados corrompidos ou pouco representativos (*entra lixo, sai lixo*). Um classificador de lesões cutâneas treinado exclusivamente em pele clara falhará de forma perigosa em pele escura, e um triador de currículos treinado em decisões históricas de contratação enviesadas automatizará inadvertidamente preconceitos passados sem que nenhum engenheiro tenha tido essa intenção. Perguntar o que um conjunto de dados cobre, e quem ele deixa de fora, faz parte da engenharia do sistema, e não de uma reflexão tardia.

<!--en:768d2c33-->
### Modelos

<!--en:e6dd3c3e-->
Um *modelo* é o mapeamento computacional parametrizado que transforma entradas de um tipo em previsões de outro. Modelos de aprendizado profundo encadeiam muitas camadas parametrizadas de transformações lineares e não lineares da base ao topo, dando nome ao aprendizado *profundo*, e variam em escala de dois números que especificam uma reta a centenas de bilhões de *pesos* em um modelo de linguagem de fronteira.

<!--en:b87496fa-->
### Funções Objetivo

<!--en:98becc78-->
Para falar matematicamente em “melhorar com a experiência”, precisamos de uma medida escalar de erro chamada de *função objetivo* (ou, como por convenção valores menores são melhores, de *função de perda*). Para alvos numéricos contínuos, a perda mais usada no dia a dia é o *erro quadrático*, o quadrado da diferença entre a previsão e o valor real. Na classificação, nosso interesse final costuma ser a taxa de erro (a fração de exemplos classificados incorretamente), que muda de forma descontínua conforme os parâmetros se movem e, portanto, não fornece uma inclinação suave a seguir. Em vez disso, minimizamos uma perda *substituta* suave, mais comumente a *entropia cruzada*, que penaliza o modelo sempre que ele atribui baixa probabilidade à classe verdadeira (:numref:`chap_mdl-information-theory`).

<!--en:c7585c80-->
Crucialmente, levar a perda a zero nos exemplos usados para ajustar os botões não garante acurácia em novas entradas. O que nos importa é a *generalização* para exemplos não vistos. Assim como um estudante que decora o simulado do ano anterior ainda pode ir mal em uma prova final com questões inéditas, um modelo de alta capacidade pode memorizar peculiaridades de seus exemplos de treinamento, uma falha chamada de *sobreajuste*. Por isso, particionamos os dados em um *conjunto de treinamento* usado para ajustar os parâmetros e um *conjunto de teste* retido (além de, na prática, um *conjunto de validação* para seleção de modelos), usado exclusivamente para medir quão bem o modelo aprendido generaliza.

<!--en:3167aa86-->
### Algoritmos de Otimização

<!--en:12a2d45d-->
Dados os dados, uma família de modelos e uma função de perda, precisamos de um algoritmo para buscar bons valores para os parâmetros. Quase todo modelo deste livro é treinado por variantes da *descida de gradiente*: a cada passo, calculamos como uma pequena perturbação em cada parâmetro mudaria a perda e damos um passo na direção de descida. Como calcular a média dessa quantidade sobre milhões ou trilhões de exemplos de treinamento por passo seria proibitivamente lento, nós a estimamos em um pequeno *minilote* de exemplos amostrados aleatoriamente a cada atualização. Esse algoritmo é a *descida de gradiente estocástica* (SGD), cujos parentes adaptativos modernos (:numref:`chap_optimization`) treinam todas as redes profundas que encontraremos. Quando o treinamento termina e os pesos são congelados, executar o modelo adiante sobre novas entradas chama-se *inferência*.

<!--en:0670d7f4-->
## Tipos de Problemas de Aprendizado de Máquina

<!--en:9ea154fa-->
Com esses quatro componentes em mãos, façamos um passeio pelas principais formulações de problemas que você encontrará ao longo do livro.

<!--en:5866c371-->
### Aprendizado Supervisionado

<!--en:aa1746c8-->
No aprendizado supervisionado, um conjunto de dados formado por pares característica–rótulo ensina um algoritmo de aprendizado a produzir um modelo que mapeia novas entradas em rótulos previstos (:numref:`fig_supervised_learning`) ou, em termos probabilísticos, a estimar a distribuição condicional do rótulo dadas as características. Uma variedade notavelmente ampla de decisões práticas se encaixa nesse molde, desde diagnosticar tumores em tomografias até prever a demanda de eletricidade da próxima hora.

<!--en:3ff881f1-->
![Aprendizado supervisionado.](../img/supervised-learning.svg)

<!--en:03dbe744-->
#### Regressão

<!--en:be771d9b-->
Sempre que o alvo é um número contínuo, respondendo *quanto?* ou *quantos?*, a tarefa é de *regressão*. Considere estimar o preço de venda de um imóvel a partir de `[square footage, bedrooms, bathrooms, walk-minutes to downtown]`: talvez `[600, 1, 1, 60]` em Manhattan contra `[3000, 4, 3, 10]` em Pittsburgh. Prever o tempo de internação hospitalar, a duração de uma cirurgia ou o volume de chuva em seis horas segue o mesmo modelo. Como fatores não medidos sempre introduzem variabilidade, as previsões raramente acertam os alvos na mosca; minimizar o erro quadrático corresponde, como veremos, a modelar esses resíduos como ruído gaussiano.

<!--en:d01a300d-->
#### Classificação

<!--en:09a4e4fd-->
Sempre que o alvo escolhe dentro de um conjunto discreto de categorias, respondendo *qual?*, a tarefa é de *classificação*: *binária* para duas classes (`{cat, dog}` ou `{benign, malignant}`) e *multiclasse* para mais de duas (como os dígitos `{0, ..., 9}`). Em vez de emitir um rótulo rígido e quebradiço, classificadores produzem uma distribuição de probabilidade sobre as classes, expressando confiança calibrada ($90\%$ gato, $10\%$ cachorro) que pode ser treinada de forma suave via entropia cruzada.

<!--en:6064a337-->
Probabilidades ainda não são decisões, contudo, porque erros diferentes acarretam custos drasticamente distintos. Suponha que você aviste um cogumelo no quintal (:numref:`fig_death_cap`) e um classificador de fotos estime uma probabilidade de $0.2$ de que se trate de um chapéu-da-morte letal ($80\%$ de chance de ser seguro).

<!--en:5d69aee3-->
![Chapéu-da-morte — não coma!](../img/death-cap.jpg)

<!--en:9eaef2d4-->
Escolher a classe mais provável diz *“coma”* — e seria tolice obedecer. Um jantar delicioso não compensa uma chance de $20\%$ de falência hepática: a perda esperada de comer ($0.2 \times \infty + 0.8 \times 0 = \infty$) ofusca por completo o pequeno arrependimento de descartar um bom cogumelo ($0.8$). Decisões racionais ponderam as probabilidades previstas pelos custos assimétricos das ações. Aqui essa cautela salva sua vida, pois a :numref:`fig_death_cap` é de fato um chapéu-da-morte.

<!--en:3987a4fa-->
A classificação multiclasse também escala para conjuntos imensos de rótulos. Em sua essência, um *modelo de linguagem* moderno é um classificador multiclasse sobre um vocabulário de cerca de $100{,}000$ tokens, respondendo repetidamente a uma única pergunta: *dado o texto até aqui, qual token vem a seguir?* (:numref:`fig_next_token`). Amostrar um token dessa distribuição, anexá-lo ao prompt e repetir o processo gera textos coerentes, equações ou código, um token por vez.

<!--en:5d3e8610-->
![Previsão do próximo token como classificação. Dado o texto até aqui, o modelo atribui uma probabilidade a cada token de seu vocabulário. Das cerca de 100 000 classes, são mostradas as cinco mais prováveis.](../img/intro-next-token.svg)

<!--en:04d35b6f-->
#### Detecção, Segmentação e Rotulagem

<!--en:453454ed-->
A classificação com rótulo único supõe que uma só categoria descreve toda a entrada. Até um classificador quase perfeito de gato versus cachorro entra em apuros quando recebe uma ilustração de *Os Músicos de Bremen* (:numref:`fig_stackedanimals`), mostrando um galo empoleirado sobre um gato em pé sobre um cachorro em pé sobre um burro.

<!--en:a502972b-->
![Um burro, um cachorro, um gato e um galo.](../img/stackedanimals.png)

<!--en:330dde0a-->
Que saída desejamos de fato diante de uma cena complexa? Se nos importa apenas *quais* categorias aparecem, sem considerar a localização, a *classificação multirrótulo* (ou *rotulagem*) prevê uma probabilidade binária independente para cada rótulo candidato (`donkey`, `dog`, `cat`, `rooster`). Na visão computacional (:numref:`chap_cv`), porém, geralmente também queremos estrutura espacial: a *detecção de objetos* prevê uma caixa delimitadora e uma categoria para cada animal individual, a *segmentação de instâncias* traça máscaras precisas em nível de pixel mesmo onde um animal se sobrepõe a outro, e modelos multimodais de visão–linguagem descrevem sua disposição diretamente em linguagem natural.

<!--en:ab022012-->
#### Busca, Ranqueamento e Recomendação

<!--en:d6f582f0-->
Em busca e recuperação de informação, o objetivo é pontuar candidatos frente a uma consulta e retornar os itens mais relevantes no topo, seja ranqueando páginas da web, seja recuperando trechos de referência de uma coleção de documentos para que um modelo de linguagem fundamente suas respostas[\ (:numref:`chap_lm_encoders`)]{.content-visible when-profile="staging"}. *Sistemas de recomendação* acrescentam *personalização*: combinando milhões de filmes, músicas ou produtos aos gostos individuais usando tanto retorno explícito (avaliações por estrelas) quanto sinais implícitos (cliques, tempo de exibição, faixas puladas).

<!--en:addcbf98-->
Recomendadores preditivos ingênuos escondem armadilhas sutis. O retorno é *censurado*, porque as pessoas avaliam filmes que amaram ou odiaram com frequência muito maior do que os medianos. Pior ainda, as recomendações implantadas alteram o que os usuários veem a seguir, criando *laços de retroalimentação* nos quais itens populares acumulam cliques simplesmente porque foram exibidos, o que por sua vez faz um modelo retreinado promovê-los com ainda mais força.

<!--en:ba4ada25-->
#### Aprendizado de Sequências

<!--en:13f22608-->
A regressão e a classificação de imagens tratam entradas sucessivas como independentes: uma vez pontuado um exemplo, o modelo o esquece. Entretanto, fluxos de fala, texto, vídeo e sinais vitais de UTI são *sequências de comprimento variável* cujo significado reside na ordem temporal e no contexto de longo alcance. Problemas *sequência a sequência* mapeiam uma sequência de entrada em uma sequência de saída cujo comprimento e cujo alinhamento podem diferir drasticamente:

<!--en:6ca186f5-->
* **Reconhecimento e síntese automáticos de fala.** Uma frase falada (:numref:`fig_speech`) abrange dezenas de milhares de amostras de áudio por segundo para apenas um punhado de caracteres de texto, sem alinhamento um a um entre amostras e letras; a conversão de texto em fala executa o mapeamento no sentido inverso.

<!--en:154c83e4-->
![Uma gravação de áudio e sua transcrição, amostrada 44 100 vezes por segundo como em um CD. Cada palavra falada abrange milhares de amostras de amplitude, de modo que não há correspondência um a um entre entrada e saída.](../img/intro-speech.svg)

<!--en:68973f62-->
* **Tradução automática e tarefas de linguagem.** Traduzir entre idiomas reordena orações de forma não monotônica. O alemão, por exemplo, é famoso por estacionar verbos no final da oração:

<!--en:fcf027e4-->
Enquanto há uma década transcrição de fala, tradução, sumarização e diálogo exigiam cada qual um fluxo sob medida, arquiteturas modernas de sequências (do :numref:`chap_rnn` ao :numref:`chap_modern_rnn`) permitem que um único modelo pré-treinado dê conta de todas elas.

<!--en:ea7fbd91-->
### Aprendizado Não Supervisionado e Autossupervisionado

<!--en:2eca5a1a-->
Rótulos anotados por humanos são caros e específicos para cada tarefa; textos brutos, imagens, áudios e medições científicas são abundantes. O *aprendizado não supervisionado* pergunta que estrutura podemos extrair apenas de dados não rotulados:

<!--en:cd243ed4-->
* **Agrupamento e estimação de subespaços:** agrupando fotos ou comportamentos de clientes em grupos coerentes sem categorias predefinidas, ou encontrando coordenadas de baixa dimensão (*análise de componentes principais* e variedades não lineares) que capturem os graus de liberdade essenciais de observações de alta dimensão.

<!--en:42c30caf-->
* **Aprendizado de representações:** incorporando símbolos discretos ou objetos multimodais em um espaço euclidiano de modo que relações semânticas se tornem geométricas, algo ilustrado classicamente por analogias vetoriais como `"Rome"` $-$ `"Italy"` $+$ `"France"` $\approx$ `"Paris"`.

<!--en:0a544d15-->
* **Modelagem generativa:** enquanto um modelo *discriminativo* mapeia dados de alta dimensão para um rótulo (entra uma foto, sai `"cat"`), um modelo *generativo* aprende a distribuição dos dados suficientemente bem para sintetizar novas amostras realistas (:numref:`fig_discriminative_generative`). Após os avanços pioneiros com *autoencoders variacionais* :cite:`Kingma.Welling.2014,rezende2014stochastic`, *redes adversariais generativas* :cite:`Goodfellow.Pouget-Abadie.Mirza.ea.2014` e *fluxos normalizadores* :cite:`dinh2014nice,dinh2017density`, modelos de *difusão* e de correspondência de fluxo :cite:`sohl2015deep,song2019generative,ho2020denoising,song2021score` hoje geram imagens de alta resolução, áudio, vídeo e estruturas moleculares aprendendo a transformar ruído aleatório, passo a passo, em dados estruturados.

<!--en:012ecf64-->
![Um modelo discriminativo mapeia dados para um rótulo; um modelo generativo mapeia uma descrição para dados.](../img/intro-generative.svg)

<!--en:33fede0b-->
Mais decisivo de todos tem sido o *aprendizado autossupervisionado*, que fabrica alvos de supervisão diretamente a partir de dados não rotulados: prever o próximo token em textos da web, preencher palavras mascaradas :cite:`Devlin.Chang.Lee.ea.2018` ou reconstruir patches de imagem mascarados :cite:`he2022masked`. Prever cada próximo token ao longo de trilhões de palavras obriga uma única rede a internalizar sintaxe, conhecimento de mundo, estrutura de código e padrões de raciocínio sem um único rótulo manual. Treinar um *modelo base* de propósito geral desse tipo uma única vez chama-se *pré-treinamento*; adaptá-lo em seguida por *ajuste fino* supervisionado, alinhamento por preferências humanas e acesso a ferramentas transforma uma mesma arquitetura pré-treinada em um classificador, um assistente ou um agente autônomo de programação (:numref:`fig_pretrain_adapt`).

<!--en:ed1bdfea-->
![Pré-treinar uma vez, adaptar muitas vezes. Um único modelo é pré-treinado em textos da web prevendo o próximo token, sem rótulos. O ajuste fino em exemplos rotulados, o aprendizado com preferências humanas e o acesso a ferramentas transformam o modelo base resultante em um classificador, um assistente ou um agente.](../img/intro-pretrain-adapt.svg)

<!--en:000d2863-->
### Interagindo com um Ambiente

<!--en:d74bea3c-->
O treinamento supervisionado e o pré-treinamento autossupervisionado operam *offline*: os dados são coletados uma vez do mundo, e o aprendizado transcorre dentro de uma sala fechada (:numref:`fig_data_collection`).

<!--en:93f15e40-->
![Coletando dados de um ambiente para aprendizado supervisionado.](../img/data-collection.svg)

<!--en:7f91dc0a-->
Uma vez que o modelo é implantado no mundo, contudo, essa separação arrumada se desfaz. Os ambientes mudam naturalmente ao longo do tempo, e adversários ou usuários reagem ao próprio modelo. Emissores de spam elaboram mensagens especificamente para escapar do filtro de spam de ontem, criando *mudança de distribuição* entre os dados de treinamento e os de implantação.

<!--en:9debc782-->
### Aprendizado por Reforço e Agentes

<!--en:7f5906fd-->
Quando um sistema precisa escolher *ações* cujas consequências alteram estados futuros do mundo, entramos no *aprendizado por reforço* (:numref:`fig_rl-environment`). A cada passo, um *agente* recebe uma *observação*, seleciona uma *ação* segundo sua *política* e recebe uma *recompensa* escalar enquanto o ambiente transita para um novo estado.

<!--en:0ead0ea0-->
![A interação entre aprendizado por reforço e um ambiente.](../img/rl-environment.svg)

<!--en:a32a08ed-->
O aprendizado por reforço profundo capturou pela primeira vez a imaginação do público ao dominar jogos de Atari a partir de pixels :cite:`mnih2015human` e derrotar o campeão mundial humano de Go :cite:`Silver.Huang.Maddison.ea.2016`. Hoje ele também está no cerne do pós-treinamento de modelos de linguagem: respostas candidatas são pontuadas tanto por modelos aprendidos de preferência humana :cite:`Christiano.Leike.Brown.ea.2017,ouyang2022training` quanto por verificadores automatizados que executam testes unitários ou conferem demonstrações matemáticas :cite:`DeepSeekAI.2025`. Equipado com *ferramentas* externas (executando comandos de shell, lendo arquivos, consultando mecanismos de busca) em um laço multiturno de observação–ação, um modelo de linguagem torna-se um *agente* autônomo[\ (:numref:`chap_lm_agents`)]{.content-visible when-profile="staging"}.

<!--en:00bf9ce3-->
O aprendizado por reforço enfrenta três desafios ausentes do aprendizado supervisionado padrão: *atribuição de crédito* (quando uma partida de xadrez termina em vitória ou derrota após 60 lances, qual lance anterior mereceu o crédito ou a culpa?), *observabilidade parcial* (as observações podem ocultar partes do verdadeiro estado do mundo) e a tensão entre *explotação* (colher recompensa da melhor estratégia conhecida) e *exploração* (experimentar ações pouco familiares que podem se revelar melhores). Casos especiais úteis surgem quando o estado completo é observado (*processos de decisão de Markov*), quando as ações não alteram estados futuros (*bandidos contextuais*) ou quando não há estado algum (*bandidos de múltiplos braços*).

<!--en:44c050db-->
## O Caminho até o Aprendizado Profundo

<!--en:ddfa0db6-->
Embora as arquiteturas modernas sejam recentes, o impulso matemático de aprender a partir de dados ruidosos tem raízes profundas na ciência: o cálculo de probabilidades de Bernoulli, o método dos mínimos quadrados de Legendre e Gauss :cite:`Legendre.1805`, a teoria da informação de Shannon, a formulação da inteligência de máquina proposta por Turing em 1950 :cite:`Turing.1950` e a hipótese de Hebb sobre o reforço sináptico :cite:`Hebb.1949`. Inspiradas de modo livre em circuitos biológicos :cite:`McCulloch.Pitts.1943`, as primeiras *redes neurais* estabeleceram dois pilares duradouros: alternar transformações lineares com não linearidades elemento a elemento ao longo de *camadas* empilhadas e diferenciar toda a pilha de ponta a ponta pela regra da cadeia, técnica conhecida como *retropropagação* :cite:`Rumelhart.Hinton.Williams.ea.1988`.

<!--en:cf1c96dc-->
Ainda assim, aproximadamente entre 1995 e 2005, as redes neurais perderam espaço em grande medida para métodos de kernel, árvores de decisão e modelos gráficos, que ofereciam garantias teóricas mais fortes e treinavam de forma confiável em conjuntos de dados pequenos (as 150 flores de íris de Fisher, de 1936, ainda apareciam regularmente em artigos, e 60 000 dígitos do MNIST contavam como “grandes”). O que reverteu esse veredito foi uma explosão, ao longo de várias décadas, de dados digitais vindos da Web e de sensores baratos, aliada à computação paralela em GPUs originalmente projetadas para videogames (:numref:`tab_intro_decade`). Como o poder computacional cresceu muito mais rápido do que a largura de banda ou a capacidade de memória, redes neurais ricas em parâmetros treinadas por muitas passagens de SGD em minilotes atingiram o ponto ideal do hardware, revivendo ideias centrais de redes convolucionais :cite:`LeCun.Bottou.Bengio.ea.1998`, recorrências com portas :cite:`Hochreiter.Schmidhuber.1997` e Q-learning :cite:`Watkins.Dayan.1992` em escala imensamente maior.

<!--en:f067db93-->
:Conjuntos de dados, os maiores modelos treinados neles e o custo computacional gasto em uma execução de treinamento, por ordem de grandeza. Os tamanhos dos conjuntos de dados estão em exemplos (flores, dígitos, imagens) ou tokens.

<!--en:fcb90698-->
|Ano|Conjunto de dados|Maior modelo treinado (parâmetros)|Computação por treinamento (operações de ponto flutuante)|

<!--en:08c499e6-->
|1970|Iris, $10^2$ flores|$10^1$|$10^5$|

<!--en:5c703224-->
|1998|MNIST, $10^5$ dígitos manuscritos|$10^5$|$10^{13}$|

<!--en:f280313d-->
|2012|ImageNet, $10^6$ imagens rotuladas|$10^8$|$10^{18}$|

<!--en:f9bbba85-->
|2020|Texto da web, $10^{11}$ tokens|$10^{11}$|$10^{23}$|

<!--en:6470e9b6-->
|2025|Texto da web, $10^{13}$ tokens|$10^{12}$|$10^{26}$|

<!--en:e62ce758-->
Escala bruta por si só não bastava; vários avanços algorítmicos e de sistemas destravaram o aprendizado profundo moderno:

<!--en:b8f6c47f-->
* **Hierarquias visuais de ponta a ponta.** Em 2012, a AlexNet, uma rede convolucional de oito camadas treinada em duas GPUs de jogos, reduziu a taxa de erro top-5 no ImageNet de cerca de $26\%$ para $15\%$ :cite:`Krizhevsky.Sutskever.Hinton.2012` (logo levada abaixo de $3\%$ :cite:`Hu.Shen.Sun.2018`). Filtros aprendidos diretamente sobre pixels superaram décadas de fluxos de visão projetados manualmente, auxiliados por técnicas de regularização como o *dropout* :cite:`Bishop.1995,Srivastava.Hinton.Krizhevsky.ea.2014`.

<!--en:35007a73-->
* **Atenção e o Transformer.** *Mecanismos de atenção* :cite:`Bahdanau.Cho.Bengio.2014` libertaram os modelos de sequências de comprimir entradas arbitrariamente longas em um único vetor de tamanho fixo, atuando em vez disso como uma busca aprendível baseada em conteúdo. Construído puramente em torno da atenção, o *Transformer* :cite:`Vaswani.Shazeer.Parmar.ea.2017` unificou a modelagem em linguagem :cite:`Devlin.Chang.Lee.ea.2018,brown2020language`, visão :cite:`Dosovitskiy.Beyer.Kolesnikov.ea.2021,liu2021swin`, fala :cite:`gulati2020conformer` e tomada de decisão :cite:`chen2021decision`.

<!--en:883d4d1b-->
* **Modelos de fundação, alinhamento e raciocínio.** O pré-treinamento de previsão do próximo token em corpora em escala da web :cite:`brown2020language,hoffmann2022training`, seguido de alinhamento por preferências :cite:`Christiano.Leike.Brown.ea.2017,ouyang2022training` e aprendizado por reforço contra verificadores de código e de matemática :cite:`DeepSeekAI.2025`, transformou modelos de linguagem em assistentes de propósito geral e agentes de raciocínio em múltiplos passos.

<!--en:bad8b7bc-->
* **Síntese generativa profunda.** O treinamento adversarial :cite:`Goodfellow.Pouget-Abadie.Mirza.ea.2014` e a remoção iterativa de ruído via *modelos de difusão* :cite:`sohl2015deep,ho2020denoising,song2021score` tornaram rotineira a síntese fotorrealista de imagens, áudio e vídeo a partir de descrições textuais :cite:`Rombach.Blattmann.Lorenz.ea.2022,ramesh2022hierarchical,saharia2022photorealistic`.

<!--en:d90bc2f3-->
* **Sistemas distribuídos e frameworks abertos.** Algoritmos de treinamento distribuído hoje coordenam milhares de aceleradores em uma única execução, enquanto frameworks imperativos ao estilo do NumPy com diferenciação automática e compilação (PyTorch, JAX e TensorFlow) comprimiram o que era um trabalho de doutorado de uma semana na Carnegie Mellon em 2014 em meia dúzia de linhas legíveis de Python.

<!--en:1aadffc1-->
## A Essência do Aprendizado Profundo

<!--en:c71bd424-->
O que em última análise diferencia o aprendizado profundo dos fluxos clássicos é o *aprendizado de representações de ponta a ponta*. Antes de 2012, aplicar aprendizado de máquina em visão ou fala significava passar anos projetando manualmente extratores de características específicos do domínio, como detectores de bordas de Canny :cite:`Canny.1987` ou descritores SIFT :cite:`Lowe.2004`, e alimentar suas saídas fixas a um classificador raso. O aprendizado profundo substitui todo o fluxo por camadas diferenciáveis ajustadas em conjunto rumo ao objetivo final. Eliminar a engenharia de características específica do domínio também dissolveu as barreiras entre áreas: variações das mesmas arquiteturas centrais hoje traduzem fala :cite:`Xiong.Wu.Alleva.ea.2018`, preveem o tempo global para dez dias em segundos e preveem estruturas tridimensionais para mais de duzentos milhões de proteínas catalogadas — um avanço reconhecido com metade do Prêmio Nobel de Química de 2024.

<!--en:95e8fd9f-->
Igualmente marcante é o *escalonamento previsível* (:numref:`fig_scaling_schematic`). À medida que o tamanho do modelo, o tamanho do conjunto de dados e o custo computacional de treinamento crescem em conjunto, a perda de entropia cruzada segue uma fronteira suave em lei de potência em eixos logarítmicos :cite:`kaplan2020scaling,hoffmann2022training`. Escalar tornou-se uma disciplina quantitativa de engenharia em vez de um tiro no escuro, ilustrando o que Rich Sutton (2019) chamou de *lição amarga*: métodos gerais de aprendizado e busca que escalam com a computação superam consistentemente abordagens construídas em torno de heurísticas humanas codificadas manualmente. Naturalmente, a escala não se projeta sozinha; elaborar arquiteturas que usem memória e computação com eficiência, bem como objetivos que induzam comportamentos confiáveis, motiva as partes Tópicos Avançados e Modelos de Linguagem deste livro.

<!--en:93f9240c-->
![Esquema de uma lei de escalonamento. Perda contra computação de treinamento em eixos logarítmicos para modelos de tamanho crescente; cada modelo estabiliza, e a envoltória da família, o melhor modelo para cada orçamento, é uma linha reta. Os eixos trazem apenas potências de dez porque a figura é um esboço; curvas medidas estão na :numref:`sec_scaling-laws`.](../img/intro-scaling.svg)

<!--en:b1396687-->
A implantação no mundo real, ainda assim, exige humildade. Mesmo com veículos autônomos operando comercialmente em diversas cidades, a autonomia plena em qualquer lugar continua difícil por causa da *cauda longa*: cenários de rua raros, de um em um milhão, sem precedente próximo nos registros de treinamento. De forma mais ampla, sistemas de IA não são mágicos nem incipientemente sencientes; são modelos estatísticos que otimizam objetivos escolhidos por humanos sobre dados finitos coletados por humanos. Quando modelos avaliam empréstimos, auxiliam médicos ou automatizam trabalho cognitivo rotineiro, as perguntas que importam são concretas: *quem escolheu o objetivo, o que os dados de treinamento cobriram e como o sistema se comporta ao receber uma entrada fora de sua experiência?*

<!--en:00317141-->
Desde o início, o progresso em aprendizado profundo foi acelerado por uma cultura de compartilhamento aberto: publicar arquiteturas, disponibilizar bibliotecas de código aberto e pesos de modelos e tornar código reprodutível acessível através de fronteiras acadêmicas e industriais. É nesse espírito que cada capítulo deste livro alia fundamentos matemáticos diretamente a notebooks executáveis. Vamos começar.

<!--en:30ac03ff-->
## Resumo

<!--en:0fb64fe8-->
O aprendizado de máquina constrói programas cujo comportamento melhora por meio de dados e interação em vez de regras escritas manualmente. Toda formulação combina quatro ingredientes: dados, um modelo parametrizado, uma função objetivo (de perda) e um algoritmo de otimização (quase sempre uma variante em minilotes da descida de gradiente estocástica), avaliados em dados retidos para testar a generalização. Ao longo do aprendizado supervisionado (regressão, classificação, percepção espacial estruturada, ranqueamento e transdução de sequências), do pré-treinamento não supervisionado e autossupervisionado, da modelagem generativa e do aprendizado por reforço, o aprendizado profundo se destaca por aprender representações em múltiplas camadas *de ponta a ponta* a partir de entradas brutas. Impulsionado por conjuntos de dados em escala da web, computação paralela em GPUs, leis de escalonamento previsíveis e frameworks de código aberto com diferenciação automática, um conjunto unificado de arquiteturas alimenta hoje a IA moderna em linguagem, visão, ciência e agentes autônomos.

<!--en:2294243a-->
## Exercícios

<!--en:f0b0f7cd-->
1. **Regras versus aprendizado.** Quais partes do código que você escreve atualmente poderiam ser “aprendidas”, isto é, aprimoradas ao aprender e determinar automaticamente escolhas de projeto feitas no seu código? Seu código inclui escolhas heurísticas de projeto (como um limiar ajustado manualmente ou uma regra de prioridade)?
    1. Formule uma dessas decisões como um mapeamento de entradas em saídas e descreva uma entrada na qual a heurística falha.
    1. Que dados e rótulos você poderia coletar para aprender o comportamento desejado em vez disso, qual função objetivo minimizaria durante o treinamento e como avaliaria o modelo aprendido frente à heurística?

<!--en:65eafc15-->
1. **Formulações de problemas.** Associe cada tarefa abaixo a uma das formulações deste capítulo (*regressão*, *classificação*, *classificação multirrótulo*, *detecção de objetos*, *aprendizado sequência a sequência*, *agrupamento* ou *aprendizado por reforço*) e indique se o modelo aprende a partir de um rótulo, de uma recompensa ou de nenhum dos dois:
    1. Estimar o valor de revenda de um carro usado a partir de sua idade, quilometragem e modelo.
    1. Desenhar uma caixa delimitadora e um rótulo de categoria ao redor de cada placa de trânsito em um quadro de câmera veicular.
    1. Atribuir a cada e-mail de suporte recebido todas as áreas de produto, dentro de uma lista fixa, às quais o e-mail diz respeito.
    1. Redigir um resumo de um parágrafo de uma notícia.
    1. Agrupar genes por seus padrões de expressão ao longo de muitos experimentos quando nenhum grupo é definido de antemão.
    1. Ajustar o aquecimento de um edifício a cada dez minutos para reduzir o consumo de energia mantendo as salas confortáveis, aprendendo apenas a partir das leituras de energia e das reclamações de conforto que se seguem a cada ajuste.

<!--en:b8824945-->
1. **Limiar de decisão.** Um classificador produz a probabilidade $p$ de que um cogumelo seja um chapéu-da-morte. Comer um chapéu-da-morte incorre em uma perda $L > 0$, e descartar um cogumelo comestível incorre em uma perda de $1$. Comer um cogumelo comestível e descartar um chapéu-da-morte não incorrem em perda.
    1. Deduza, em função de $L$, o limiar sobre $p$ acima do qual descartar o cogumelo tem perda esperada menor do que comê-lo.
    1. Calcule o limiar para $L = 1$ e para $L = 1000$, e compare cada limiar com a regra que simplesmente escolhe a classe mais provável.

<!--en:2ae58ead-->
1. **Algoritmos, dados e computação.** Usando a :numref:`tab_intro_decade`, em que $n$ é o tamanho do conjunto de dados (exemplos ou tokens), $p$ é a contagem de parâmetros do maior modelo e $c$ é o custo computacional de uma execução de treinamento em operações de ponto flutuante:
    1. Para cada linha, calcule os parâmetros por dado $p/n$ e a computação por parâmetro $c/p$, e descreva como essas razões evoluíram de 1970 a 2025.
    1. Um transformer denso que processa cada token uma vez gasta cerca de $6p$ operações por token ($2p$ na passagem direta e $4p$ na passagem reversa), ou cerca de $6pn$ operações por passagem sobre os dados. Verifique essa estimativa frente às linhas de 2020 e 2025 e explique por que ela subestima em várias ordens de grandeza a linha do ImageNet de 2012 (uma rede convolucional treinada por cerca de 90 passagens sobre as imagens).
    1. Um método que compara cada par de exemplos de treinamento (como fazem os métodos exatos de kernel) armazena uma matriz $n \times n$ e exige da ordem de $n^2$ operações. Para cada linha, calcule a memória necessária para armazenar uma matriz $n \times n$ a 4 bytes por elemento, encontre a primeira linha em que essa matriz deixa de caber em um terabyte ($10^{12}$ bytes) e explique por que essas tendências favoreceram redes neurais profundas.

<!--en:e37e9ae4-->
1. **Treinamento de ponta a ponta.** Considere um sistema de assistência ao motorista com três estágios: uma rede de percepção treinada para rotular cada pixel da câmera como veículo, pedestre ou fundo (avaliada pela fração de pixels rotulados incorretamente), seguida de um planejador de movimento e um controlador ajustados manualmente.
    1. Descreva um erro de rotulagem de pixels da rede de percepção que mal altera a fração global de pixels mal rotulados, mas faz o planejador escolher uma trajetória perigosa.
    1. Se o planejador e o controlador também fossem redes neurais treinadas conjuntamente de ponta a ponta com a rede de percepção, que dados e qual objetivo único seriam necessários, e por que engenheiros ainda poderiam preferir manter estágios modulares?

<!--en:5d56df07-->
1. **Previsão do próximo token e pré-treinamento.** Considere um modelo de linguagem com um vocabulário de $100{,}000$ tokens pré-treinado em textos da web.
    1. Indique a formulação do problema, a entrada, a saída e a função de perda na terminologia deste capítulo, e explique por que não foi necessária nenhuma rotulagem manual.
    1. Dê um exemplo de tarefa que o modelo consegue realizar apenas após o pré-treinamento e outro de tarefa que exige ajuste fino ou alinhamento por preferências subsequente.

<!--en:7a69672a-->
1. **Laços de retroalimentação em sistemas de recomendação.** Suponha que um sistema de recomendação seja treinado nos cliques do ano anterior, implantado por um ano e depois retreinado nos cliques coletados durante a implantação.
    1. Explique como os novos dados de treinamento diferem de uma amostra não enviesada das preferências dos usuários, dando um exemplo de item que os dados irão superestimar e outro que irão subestimar.
    1. Proponha um experimento online durante o ano de implantação capaz de detectar e medir esse laço de retroalimentação.

<!--en:50fa08d5-->
[Discussões](https://d2l.discourse.group/t/22)
