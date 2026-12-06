<!--en:b65ef9b9-->
# Modelos de Linguagem

<!--en:ea0d00aa-->
Um teclado de celular sugerindo a próxima palavra e um reconhecedor de fala
decidindo se alguém disse “to recognize speech” ou “to wreck a nice
beach” dependem exatamente da mesma capacidade: atribuir uma pontuação numérica que
reflita quão plausível é um trecho de texto. Como essas duas expressões soam
quase idênticas, apenas a acústica não consegue distingui-las; o que desfaz a
ambiguidade é saber que a primeira é inglês idiomático enquanto a segunda é
estapafúrdia. Um *modelo de linguagem* fornece esse julgamento: dada uma sequência de
tokens $x_1, \ldots, x_T$ extraídos de um vocabulário $\mathcal{V}$, como os
tokens BPE construídos na :numref:`sec_text-sequence`, ele estima a probabilidade
conjunta $P(x_1, \ldots, x_T)$.

<!--en:cf629f3b-->
À primeira vista, atribuir uma probabilidade a toda sequência possível parece
inviável: mesmo com nosso modesto vocabulário de 1024 tokens, já existem
$1024^{10} \approx 10^{30}$ sequências de comprimento dez. Felizmente, a regra da
cadeia da probabilidade (:numref:`sec_sequence`) converte sem aproximação essa distribuição
conjunta intratável em um produto de probabilidades condicionais do próximo token,
cada uma condicionada ao prefixo precedente $x_{<t} = x_1, \ldots, x_{t-1}$:

<!--en:941cbeb7-->
Um modelo de linguagem é, portanto, fundamentalmente um preditor do próximo token. As mesmas
distribuições condicionais permitem tanto *pontuar* uma sequência existente (multiplicando-as
ou somando seus logaritmos) quanto *gerar* texto novo (amostrando
$x_1$, depois amostrando $x_2$ dado $x_1$, e prosseguindo passo a passo).
De forma notável, uma ampla gama de tarefas pode ser formulada diretamente como continuação de texto:
completar o prompt “The novella The Time Machine was written by” responde a uma
pergunta factual, que é precisamente o paradigma por trás dos grandes modelos de linguagem
modernos (:numref:`sec_gpt`).

<!--en:1bba1592-->
Começamos pelo estimador mais simples possível para essas probabilidades
condicionais — contar ocorrências em um corpus — e investigamos por que ele entra em
colapso. Para avaliar melhorias objetivamente, introduzimos a perplexidade, comparamos
dois métodos clássicos de suavização e depois definimos bits por byte para que modelos
com diferentes tokenizadores possam ser comparados de forma justa. Por fim, construímos o
carregador de dados em minilotes que alimenta sequências tokenizadas nos modelos neurais de
linguagem das próximas seções.

<!--en:39db4a36-->
## Modelos de Linguagem de $n$-gramas

<!--en:a76b6357-->
### Modelos de Markov e Contagem

<!--en:60ddaf47-->
Como cada fator na :eqref:`eq_lm_factorization` condiciona sobre todo o
prefixo $x_{<t}$, o número de contextos distintos cresce ilimitadamente conforme $t$
aumenta. Invocar a condição de Markov (:numref:`subsec_markov-models`)
trunca o contexto aos $n-1$ tokens mais recentes:

<!--en:c737b2b1-->
Embora essa hipótese seja inegavelmente grosseira (uma frase dificilmente esquece seu
sujeito após duas palavras), ela reduz o conjunto de contextos possíveis a um número
finito. Um modelo sem contexto ($n=1$) chama-se modelo *unigrama*, um que
condiciona sobre um único token precedente ($n=2$) chama-se modelo *bigrama*, e um que
condiciona sobre dois tokens precedentes ($n=3$) chama-se modelo *trigrama*. Sob estimação de máxima
verossimilhança, cada probabilidade condicional reduz-se a uma razão entre
contagens no corpus. Escrevendo $N(\cdot)$ para o número de vezes que uma tupla de tokens
aparece no corpus de treinamento, obtemos

<!--en:546f719e-->
a fração empírica de vezes em que o contexto $(x_{t-n+1}, \ldots, x_{t-1})$ foi
seguido por $x_t$. Um modelo de linguagem de $n$-gramas nada mais é do que uma tabela de
consulta dessas frequências relativas condicionais.

<!--en:b9080919-->
Estimemos tabelas de unigramas, bigramas e trigramas em *The Time Machine*.
Embora os modelos neurais de linguagem mais adiante neste capítulo operem sobre tokens BPE,
aqui tokenizamos a novela em palavras para que os trechos gerados sejam fáceis de
inspecionar visualmente. Reutilizando a normalização simples para letras minúsculas da
:numref:`sec_text-sequence`, separamos por espaços em branco e reservamos os 10% finais
do texto para avaliação. O vocabulário consiste em todas as palavras que ocorrem na
divisão de treinamento; qualquer palavra do conjunto de avaliação ausente no treinamento é mapeada para o
token desconhecido `<unk>`.

<!--en:933be907-->
A classe `NGramLM` abaixo armazena, para cada contexto observado de $(n-1)$ tokens, um
contador dos tokens que o sucederam no treinamento — tudo o que é necessário para
avaliar a :eqref:`eq_ngram_mle` (o atributo `alpha` será usado em breve,
quando introduzirmos suavização). Seu método `sample` estende um dado prefixo
sorteando repetidamente o próximo token em proporção à sua contagem dados os $n-1$
tokens mais recentes.

<!--en:489e2b04-->
Para inspecionar o que essas tabelas realmente capturam, consultemos o modelo trigrama
no contexto `"the time"`, que aparece com frequência ao longo de uma novela
sobre viagem no tempo.

<!--en:188a391a-->
Na divisão de treinamento, `"the time"` ocorre 87 vezes e é seguido por
`"traveller"` em cerca de metade das vezes e por `"machine"` em cerca de um terço das
vezes — mostrando que a tabela captura prontamente as expressões centrais da obra.
Ainda assim, contextos frequentes como esse são a rara exceção: em mais de quatro de
cada cinco pares de palavras observados, a tabela de treinamento registra apenas uma única
continuação.

<!--en:4732c6df-->
### Amostrando de Modelos de $n$-gramas

<!--en:174fadf5-->
Gerar texto aplica diretamente a :eqref:`eq_lm_factorization`: sorteie o próximo
token da distribuição condicional dado o prefixo até o momento, anexe-o
e repita. Como uma saída aparentemente fluente pode facilmente mascarar memorização
literal, acompanhamos nossas amostras de uma função diagnóstica, `longest_copy`,
que mede a maior sequência contígua de palavras geradas que aparece
literalmente no conjunto de treinamento.

<!--en:85013ca3-->
Inicializamos cada modelo com o prefixo `"the time"` e geramos 25 palavras, deixando
o gerador de números aleatórios sem semente fixa para que cada execução produza novas
amostras.

<!--en:37b1df53-->
O modelo unigrama emite palavras segundo suas frequências no corpus sem qualquer coerência
gramatical; o modelo bigrama encadeia pares localmente plausíveis que
vagam sem rumo, já que cada palavra depende apenas de sua predecessora imediata;
e a amostra do trigrama já soa notavelmente parecida com H. G. Wells.

<!--en:816a4a7f-->
Em um corpus de 30 000 palavras, porém, o trigrama soa como Wells em grande parte
porque boa parte dele *é* Wells. O maior trecho copiado expõe esse comportamento de
imediato, subindo de duas ou três palavras no unigrama para algumas poucas no
bigrama e tipicamente de sete a doze palavras consecutivas no trigrama.
Sempre que o amostrador cai em um par de palavras que ocorreu com apenas um único
sucessor no treinamento, ele é forçado a seguir um trilho determinístico único,
reproduzindo literalmente orações inteiras da novela. Em vez de generalizar,
o modelo está costurando fragmentos memorizados. (Quando estimadas sobre
bilhões de palavras, tabelas de $n$-gramas de fato capturam rica sintaxe local do inglês, razão
pela qual sustentaram o reconhecimento de fala e a tradução automática estatística
por décadas.)

<!--en:301e40d4-->
### Esparsidade das Contagens

<!--en:7f06e922-->
Essa memorização é o sintoma visível de um gargalo estatístico mais profundo.
O número de $n$-gramas *possíveis* é $|\mathcal{V}|^n$, crescendo exponencialmente
com $n$, ao passo que o número de $n$-gramas efetivamente presentes em um corpus cresce
apenas linearmente com o tamanho do corpus. Podemos medir diretamente a esparsidade resultante
verificando que fração dos $n$-gramas do conjunto de avaliação jamais apareceu nem uma
única vez no treinamento.

<!--en:2abafb50-->
Cerca de uma em cada doze palavras de avaliação nunca apareceu no treinamento, metade de todos os
pares de palavras de avaliação é inédita e quase nove em cada dez trincas de palavras têm
contagem zero. Sob a estimativa de máxima verossimilhança da :eqref:`eq_ngram_mle`, todo
$n$-grama inédito recebe probabilidade zero — e um único fator nulo na
:eqref:`eq_lm_factorization` atribui probabilidade zero a todo um trecho válido
em inglês.

<!--en:d49ea02e-->
### Frequência de Palavras e a Lei de Zipf

<!--en:597eb530-->
Por que tabelas de contagem se tornam esparsas tão rapidamente? A causa subjacente é a
distribuição fortemente assimétrica das frequências de palavras na linguagem natural. Usando
a classe `Vocab` da :numref:`sec_text-sequence`, que ordena tokens por
frequência decrescente, inspecionemos as dez palavras mais comuns em *The Time
Machine*.

<!--en:3b9c2559-->
Essas dez palavras mais frequentes nada revelam sobre viagem no tempo: são
artigos, pronomes e preposições (frequentemente chamados de *palavras funcionais* ou *stop words*), e quase qualquer
romance vitoriano produziria uma lista praticamente idêntica. O que chama atenção é quão
abruptamente as frequências caem: a décima palavra mais comum já tem menos de
um quinto da frequência da primeira. Traçada em eixos log–log, a relação entre frequência e
posição segue de perto uma reta além das primeiras posições, o que é a
assinatura de uma lei de potência. Especificamente, a frequência $n_i$ da
palavra de ordem $i^\textrm{th}$ mais comum obedece à *lei de Zipf*:

<!--en:7713d3dc-->
para um expoente $s$ e uma constante $c$. A função auxiliar `zipf_fit` abaixo estima $s$
e $c$ ajustando uma reta no espaço log–log sobre as posições de 10 a
1000.

<!--en:ee26fdd4-->
Aplicando `zipf_fit` às frequências de palavras `freqs` vindas de `vocab.token_freqs`,
imprimimos o expoente ajustado $s$ e sobrepomos a reta da lei de potência às
contagens empíricas.

<!--en:1d29f40e-->
O expoente ajustado situa-se perto de 1, coincidindo com a observação clássica de Zipf
em línguas naturais. Distribuições em lei de potência têm cauda pesada: embora
qualquer palavra rara individual apareça poucas vezes, existem tantas palavras raras
distintas que, juntas, elas respondem por uma parcela substancial de qualquer texto. Para ver
se bigramas e trigramas se comportam de modo semelhante, calculamos suas curvas de
frequência, ajustamos seus expoentes de Zipf, medimos a fração de $n$-gramas distintos
que aparecem apenas uma vez e traçamos as três curvas juntas.

<!--en:1e359bbf-->
Pares e trincas de palavras também seguem leis de potência, embora com expoentes menores
(cerca de 0.7 e 0.5). De modo crucial para modelos baseados em contagem, a cauda torna-se
muito mais pesada conforme $n$ cresce: enquanto metade de todas as palavras distintas ocorre
apenas uma vez, mais de nove em cada dez trigramas distintos aparecem uma única vez, tendo suas
estimativas de probabilidade apoiadas em uma observação isolada. É essa cauda pesada que
produz a enxurrada de trigramas inéditos no texto de avaliação: qualquer modelo que
estime cada contexto de forma independente exige exponencialmente mais dados à medida que o
contexto se alonga.

<!--en:452c1ec1-->
## Perplexidade e Suavização

<!--en:0d595c81-->
### Perplexidade

<!--en:4780f5ab-->
A inspeção das tabelas de contagem revelou uma esparsidade severa que nossas gerações de
amostras haviam ocultado. Antes de tentar consertar essas tabelas, precisamos de uma
métrica quantitativa bem fundamentada para saber se uma modificação realmente
melhora a generalização. Avaliar a probabilidade conjunta de texto retido para teste é
um ponto de partida óbvio, mas probabilidades brutas de sequências encolhem exponencialmente
com o tamanho do documento: qualquer modelo atribui uma probabilidade imensamente menor a
*Guerra e Paz*, de Tolstói, do que a *O Pequeno Príncipe*, de Saint-Exupéry,
independentemente da qualidade do modelo. Precisamos de uma média por token.

<!--en:1192a422-->
A teoria da informação fornece exatamente isso. Na
:numref:`subsec_info_theory_basics`, vimos que a perda de entropia cruzada de um
classificador probabilístico é igual à *surpresa* do rótulo verdadeiro — o logaritmo
negativo da probabilidade a ele atribuída. Como um modelo de linguagem atua como um
classificador do próximo token em cada posição, nós o avaliamos por sua surpresa
média ao longo de todos os $T$ tokens da sequência:

<!--en:3af94cfa-->
em que $P$ é a distribuição preditiva do modelo e $x_t$ é o token real
no passo $t$. Como essa média normaliza pelo comprimento, documentos de diferentes
tamanhos tornam-se comparáveis. Em processamento de linguagem natural, é habitual
reportar a exponencial da :eqref:`eq_avg_ce_for_lm`, conhecida como *perplexidade*
:cite:`Jelinek.Mercer.Bahl.ea.1977`:

<!--en:0bcc4e89-->
De forma equivalente, a perplexidade é a média geométrica do inverso da probabilidade
atribuída a cada token observado. Um modelo que atribui probabilidade $1/4$ a
todo token-alvo atinge perplexidade igual a 4, reproduzindo a incerteza de uma
escolha uniforme entre quatro candidatos igualmente prováveis. A perplexidade é, portanto,
naturalmente interpretada como o *fator efetivo de ramificação* do modelo por token.
Três casos-limite ancoram essa escala:

<!--en:c12f668a-->
* Um modelo que prevê sempre o token verdadeiro com probabilidade 1 atinge a
  menor perplexidade possível, igual a 1.

<!--en:d7d203d9-->
* Um modelo que atribui probabilidade 0 a mesmo um único token observado incorre em
  perplexidade infinita.

<!--en:f8024e04-->
* Um modelo baseline que prevê a distribuição uniforme sobre o vocabulário
  atinge perplexidade $|\mathcal{V}|$, estabelecendo um limite superior que qualquer modelo
  útil precisa superar.

<!--en:b37ad5bc-->
Nossos $n$-gramas de máxima verossimilhança sem suavização esbarram imediatamente no segundo
caso: como atribuem probabilidade zero a todo $n$-grama inédito, um único
trigrama novo no texto de avaliação leva a perplexidade ao infinito. Para avaliar
e comparar modelos baseados em contagem de modo significativo, precisamos antes *suavizar* as contagens para
eliminar zeros.

<!--en:07b230ca-->
### Suavização de Laplace

<!--en:731a7653-->
A solução clássica é a *suavização de Laplace* (também chamada de suavização por soma de
$\alpha$), que adiciona uma constante positiva $\alpha > 0$ a cada contagem e
$\alpha |\mathcal{V}|$ ao denominador para que a distribuição resultante
permaneça normalizada:

<!--en:77add483-->
Todo $n$-grama inédito passa agora a receber uma pequena probabilidade positiva, e qualquer
contexto completamente inédito recai na distribuição uniforme
$1/|\mathcal{V}|$. A ideia antecede a modelagem de linguagem em dois séculos:
Laplace a introduziu com $\alpha = 1$ para estimar a probabilidade de o
sol nascer amanhã dado que nasceu todos os dias até hoje.

<!--en:9e5c7f0e-->
Adicionemos primeiro um método `prob` com suavização de Laplace a `NGramLM` que implemente
a :eqref:`eq_laplace_smoothing` usando a constante de suavização armazenada no modelo,
`alpha`.

<!--en:b62afb89-->
Com `prob` implementado, `eval_nll` soma a log-verossimilhança negativa ao longo de uma
sequência de tokens para calcularmos a perplexidade de avaliação em `words_val` em cada
ordem de $n$-grama.

<!--en:b397eda4-->
Sob suavização de Laplace, o modelo trigrama, cujas amostras geradas
pareciam as mais convincentes, sofre na verdade a *pior* perplexidade no conjunto de avaliação por
ampla margem, enquanto o bigrama mal supera o unigrama. A esparsidade das contagens
explica ambos os resultados: quando 87% dos trigramas de avaliação são inéditos, a imensa
maioria das predições do trigrama colapsa em chutes suavizados quase uniformes.
Tampouco ajustar $\alpha$ o salva: mesmo o $\alpha$ ótimo do Exercício
:exref:`ex_language-model-smoothing-constant` deixa a perplexidade do trigrama acima de
2400. Amostras fluentes revelaram-se um guia enganoso para a generalização.

<!--en:a909f686-->
Esses números expõem as duas falhas centrais da suavização de Laplace. Primeiro, ela
distribui a massa de probabilidade igualmente entre todos os sucessores inéditos, ignorando
quão plausível cada palavra é em geral. Segundo, ela deixa de recorrer a
contextos mais curtos: um trigrama inédito recebe a mesma estimativa achatada independentemente
de suas duas palavras finais formarem um bigrama frequente ou um par implausível.

<!--en:a56a15c9-->
### Suavização de Kneser–Ney

<!--en:e612c040-->
A suavização de Kneser–Ney :cite:`Kneser.Ney.1995`, na formulação interpolada
de :citet:`Chen.Goodman.1999`, corrige ambas as falhas e reinou como o
mais forte modelo de linguagem baseado em contagens por duas décadas. Denote por $u$ um contexto
de $n-1$ tokens, por $w$ o próximo token e por $u'$ o contexto mais curto
obtido ao descartar o token mais antigo de $u$. O método combina três
ideias interligadas.

<!--en:69ac1cd8-->
A primeira é o *desconto absoluto*. Contagens empíricas superestimam sistematicamente
as frequências reais de eventos raros: um $n$-grama observado uma única vez no
treinamento aparecerá, em média, menos de uma vez em uma nova amostra do
mesmo tamanho devido ao viés de seleção dentro do enorme conjunto de $n$-gramas raros.
Subtrair um desconto fixo $0 < D < 1$ de toda contagem não nula corrige
esse viés ascendente, com maior intensidade nas contagens pequenas em que a distorção é
maior, e libera uma massa total de probabilidade igual a $D\,S(u)/N(u)$ no contexto $u$,
em que $S(u)$ é o número de tipos distintos de tokens observados imediatamente após
$u$ no treinamento.

<!--en:ff6c7e41-->
A segunda ideia é a *interpolação*: em vez de espalhar uniformemente a massa descontada,
nós a alocamos à estimativa de ordem imediatamente inferior $P_\textrm{KN}(w \mid u')$,
definida recursivamente exatamente da mesma forma até atingir o piso uniforme
$1/|\mathcal{V}|$:

<!--en:507c0a9a-->
Sob essa recursão, um contexto observado com frequência apoia-se sobretudo em suas próprias
contagens empíricas, ao passo que um contexto observado com muitos sucessores diversos
transfere mais peso para o contexto mais curto — refletindo a intuição de que um
contexto que admitiu muitas continuações no passado também tem maior probabilidade de admitir novas.
Se um contexto $u$ jamais foi observado no treinamento, toda a massa de probabilidade
desce diretamente: $P_\textrm{KN}(w \mid u) = P_\textrm{KN}(w \mid u')$.

<!--en:01548614-->
A terceira ideia altera *o que* as ordens inferiores contam. Como a distribuição de ordem
inferior é acionada sobretudo para pontuar palavras que não apareceram no
contexto mais longo, ela deve medir a facilidade com que uma palavra entra em *novos* contextos,
e não sua frequência bruta no corpus. Em nosso texto de treinamento, `"traveller"`
aparece 49 vezes, mas sucede apenas duas palavras distintas (`"time"` 48 vezes e
`"real"` uma vez), ao passo que `"said"` aparece 76 vezes após 48 predecessoras
diferentes. A frequência unigrama bruta preveria erroneamente `"traveller"`
quase com o mesmo entusiasmo que `"said"` em um contexto desconhecido, enquanto contar
predecessores distintos reconhece que `"traveller"` raramente aparece sem
`"time"`. (O exemplo clássico em PLN é `"Francisco"`, frequente em textos jornalísticos,
mas quase exclusivamente precedido por `"San"`.) Kneser–Ney substitui, portanto,
$N(u, w)$ em toda ordem abaixo da mais alta pela *contagem de continuação*,
o número de tokens distintos que precedem $(u, w)$ no treinamento, com
$N(u)$ e $S(u)$ calculados de forma análoga a partir dessas contagens de continuação.

<!--en:6bda739e-->
Melhor ainda, o parâmetro de desconto $D$ possui uma estimativa fechada simples
deduzida por :citet:`Ney.Essen.Kneser.1994`: $D = c_1 / (c_1 + 2 c_2)$ em cada
ordem, em que $c_1$ e $c_2$ são os números de $n$-gramas distintos naquela
ordem que ocorrem exatamente uma e duas vezes, respectivamente (usando contagens de
continuação abaixo da ordem mais alta).

<!--en:ee9a8339-->
A função `kneser_ney` abaixo implementa integralmente a :eqref:`eq_kneser_ney`: ela
contabiliza os $n$-gramas de ordem máxima, obtém as contagens de continuação de cada
ordem inferior a partir das tuplas distintas uma ordem acima, calcula $N(u)$, $S(u)$
e $D$, e avalia a recursão ao longo de uma sequência de tokens, retornando a
log-probabilidade (em nats) de cada token dado seu prefixo disponível.

<!--en:4de59dac-->
Antes de pontuar toda a divisão de validação, observemos Kneser–Ney em ação em
nosso contexto familiar `"the time"`. A seguir, imprimimos o desconto do trigrama $D$
e comparamos as probabilidades que as suavizações de Kneser–Ney e de Laplace atribuem a
três continuações candidatas: `"traveller"`, que sucedeu `"the time"` em
47 de suas 87 ocorrências no treinamento, e duas palavras que nunca o sucederam no
treinamento, `"was"` e `"filby"`.

<!--en:2a2d8957-->
O desconto do trigrama fica em torno de $0.9$, subtraindo quase uma unidade inteira de
cada trigrama observado — um reflexo vívido de quão ruidosas são observações de contagem
única. Para um trigrama comum com contagem 47, subtrair $0.9$ mal
altera o valor, mantendo `"traveller"` próximo de sua frequência empírica de
$47/87$, ao passo que a suavização de Laplace desperdiça quase um terço dessa
massa de probabilidade espalhando-a pelo vocabulário. O contraste nas continuações inéditas
é ainda mais nítido: a suavização de Laplace trata `"was"` e `"filby"` de maneira idêntica,
enquanto Kneser–Ney reconhece que `"was"` sucede uma ampla variedade de contextos
ao passo que `"filby"` aparece em pouquíssimos, separando suas probabilidades por mais
de uma ordem de magnitude. Meçamos quanto isso rende no texto de
avaliação.

<!--en:de24ffdd-->
Kneser–Ney inverte completamente a classificação. Até mesmo seu unigrama supera o de Laplace,
seu bigrama reduz a perplexidade aproximadamente pela metade, e seu trigrama supera todos os
demais modelos de contagem porque trigramas inéditos recuam suavemente para estimativas bem
calibradas de continuação em bigramas e unigramas, em vez de colapsar para um chute
uniforme. Note, porém, que o trigrama melhora apenas modestamente sobre o
bigrama: como a maioria dos trigramas de avaliação permanece inédita, o modelo trigrama recorre
ao bigrama na maior parte das posições. Alcançar baixa perplexidade em
texto *inédito* é o teste definidor de um modelo de linguagem, e a perplexidade servirá
como nosso benchmark principal para os modelos neurais a seguir.

<!--en:902dd94e-->
Ainda assim, Kneser–Ney compartilha uma limitação fundamental com todo método baseado em
contagens: embora a suavização redistribua massa de probabilidade para longe dos zeros, ela
não consegue inferir quais combinações inéditas são semanticamente plausíveis. Como uma
tabela de contagem trata cada token como um símbolo atômico e isolado, não há como ela
saber que `"cat"` e `"feline"` compartilham papéis sintáticos e semânticos, ou
que `"I want to eat, grandma"` é inofensivo enquanto `"I want to eat grandma"` é
alarmante. Compartilhar força estatística entre palavras e contextos relacionados
exige representações contínuas aprendidas — exatamente a motivação para recorrermos a
redes neurais na :numref:`sec_rnn`.

<!--en:61bb8a82-->
### Bits por Byte

<!--en:2734e2e1-->
A perplexidade padece de uma limitação crucial: está atrelada à escolha da
tokenização. Como um modelo de caracteres escolhe entre 27 símbolos a cada passo
enquanto um modelo de palavras escolhe entre milhares, suas perplexidades brutas estão em
escalas completamente distintas e não podem ser comparadas diretamente. Ainda assim, a tokenização
é uma escolha interna de projeto (:numref:`sec_text-sequence`), e uma métrica justa de
avaliação precisa ser invariante a ela. Felizmente, a solução é simples:
substituir o denominador. Em vez de dividir a surpresa total pelo número de
tokens, dividimos pelo número de *bytes* do texto avaliado, uma grandeza
determinada exclusivamente pelo próprio texto. Medir a surpresa em bits (logaritmos na base
2) fornece *bits por byte* (bpb):

<!--en:32a6a3d4-->
em que $B$ é o comprimento do texto avaliado em bytes UTF-8. Bits por byte
possuem significado operacional imediato como taxa de compressão sem perdas: combinado
com um codificador aritmético, um modelo que alcança $\textrm{bpb}$ bits por byte
comprime o texto para $\textrm{bpb}/8$ de seu tamanho original em bytes.

<!--en:577da165-->
Para comparar diretamente perplexidade e bits por byte, ajustamos modelos trigrama, primeiro
com suavização de Laplace e depois com Kneser–Ney, sobre o mesmo texto normalizado
de treinamento sob três tokenizações: caracteres, palavras e um vocabulário BPE de 1024
tokens (treinado na divisão normalizada de treinamento usando o tokenizador
da :numref:`sec_text-sequence`). Uma sutileza é necessária para manter a
comparação honesta: sempre que o modelo de palavras prevê `<unk>`, ele ainda não
especificou *qual* palavra fora do vocabulário ocorreu. Para codificar sem perdas o texto
de avaliação, o modelo de palavras ainda precisa soletrar cada palavra desconhecida; por isso, somamos
$\log_2 27$ bits por letra mais o espaço final — o custo de codificar cada
caractere uniformemente dentre os 27 símbolos normalizados.

<!--en:70815cf7-->
Medidos pela perplexidade bruta, os três modelos com suavização de Laplace parecem separados
por mais de duas ordens de magnitude; medidos em bits por byte, situam-se a
menos de um terço de bit um do outro, e o modelo de caracteres, aparentemente muito à
frente em perplexidade, já não vence. Para uma ordem de Markov fixa $n$, tokens mais
granulares cobrem trechos mais longos de texto: duas palavras de contexto alcançam cerca de
dez caracteres para trás, enquanto dois caracteres mal cobrem uma sílaba. O modelo de
palavras lideraria se não fosse penalizado pelas palavras fora do vocabulário, cujo
custo de soletração acrescenta cerca de $0.6$ bits por byte e o derruba para o último lugar
sob suavização de Laplace. O BPE em nível de bytes não sofre nenhuma penalidade de OOV,
alcançando a compressão mais forte e fornecendo mais um motivo pelo qual modelos modernos
de linguagem adotam tokenização em subpalavras.

<!--en:9cbe8956-->
Na última coluna, Kneser–Ney corta mais de meio bit por byte tanto do trigrama BPE
quanto do trigrama de palavras, deixando o trigrama de caracteres praticamente
inalterado, já que com apenas 27 símbolos pouquíssimos trigramas de caracteres são inéditos
e a suavização tem pouco trabalho a fazer. Em cerca de $1.9$ bits por byte, o
trigrama BPE com Kneser–Ney é nosso baseline baseado em contagens mais forte.

<!--en:426b3e15-->
Bits por byte constituem, portanto, a métrica padrão ao comparar modelos modernos de
linguagem construídos sobre vocabulários diferentes (por exemplo, um modelo de 50 000 tokens
contra um modelo de 200 000 tokens). Três marcos ajudam a calibrar a escala:
os experimentos clássicos de predição humana de Shannon estimaram a entropia do
inglês impresso em cerca de 1 bit por caractere :cite:`Shannon.1951`; modelos neurais
modernos de linguagem comprimem texto variado da web para bem abaixo de 1 bit por byte;
e os modelos baseados em contagens desta seção situam-se aproximadamente entre $1.9$ e $2.8$
bits por byte.

<!--en:5a5d5b73-->
## Particionando Sequências

<!--en:ee371335-->
Os modelos neurais de linguagem nas próximas seções consomem minilotes de
subsequências de comprimento fixo de tokens BPE produzidos pelo tokenizador da
:numref:`sec_text-sequence`. Montemos agora esse pipeline de dados.

<!--en:004ac7b6-->
Imagine o corpus tokenizado como um único fluxo contíguo de identificadores de tokens
$x_1, x_2, x_3, \ldots$. Uma janela de entrada de comprimento $T$ iniciada no índice $t$
contém $x_t, \ldots, x_{t+T-1}$, e seu alvo pareado é a mesma janela
deslocada um token para a direita, $x_{t+1}, \ldots, x_{t+T}$. À medida que o modelo avança
pela janela de entrada, ele prevê o próximo token em cada posição, de modo que
cada janela fornece $T$ alvos supervisionados do próximo token. Todo deslocamento inicial
no corpus, exceto os $T$ tokens finais, define uma janela válida, com
janelas adjacentes sobrepondo-se em todos os tokens menos um
(:numref:`fig_lang_model_data`). Durante o treinamento, amostramos minilotes dessas
janelas aleatoriamente para garantir o embaralhamento exigido pela descida de gradiente
estocástica.

<!--en:ba53549f-->
![As duas primeiras janelas de entrada de comprimento $T = 5$ sobre os tokens BPE iniciais de *The Time Machine* (␣ indica um espaço inicial). Cada alvo corresponde à sua entrada deslocada um token para a frente, e janelas consecutivas sobrepõem-se em todos os tokens menos um; um minilote reúne janelas sorteadas aleatoriamente.](../img/mdl-rnn-partitioning.svg)

<!--en:1025ad20-->
O construtor `TimeMachine` abaixo reúne todo o pipeline: baixa a
novela, treina o tokenizador BPE da :numref:`sec_text-sequence`,
codifica o texto em identificadores inteiros e empilha todas as janelas sobrepostas de
comprimento `num_steps` em arrays alinhados de entrada (`X`) e de alvo (`Y`). O
tokenizador treinado é armazenado tanto em `data.tokenizer` quanto em `data.vocab`, permitindo
decodificar identificadores de volta em texto e consultar `len(data.vocab)` de maneira uniforme em todos os
modos de tokenização.

<!--en:0013d7d6-->
Os arrays do MXNet armazenam números float32 a menos que se especifique o contrário; por isso, o construtor
em MXNet solicita explicitamente identificadores inteiros de tokens.

<!--en:c72f1753-->
Reservamos as primeiras `num_train` janelas para treinamento e `num_val` janelas
subsequentes para validação. Como janelas adjacentes têm forte sobreposição, as janelas
imediatamente posteriores à divisão de treinamento conteriam tokens que já
apareceram como alvos de treinamento; descartar uma folga de `num_steps` janelas de
fronteira impede qualquer vazamento de dados entre treinamento e validação. Na
validação, os minilotes são percorridos sequencialmente sem embaralhamento.

<!--en:cdd0d6f8-->
Cada minilote consiste em dois tensores inteiros de forma
(`batch_size`, `num_steps`). Decodificar uma linha de exemplo confirma que `X` contém
a prosa de Wells e que `Y` está deslocado exatamente um token para a frente.

<!--en:11e057a8-->
Uma janela de tokens BPE fornece muito mais contexto do que qualquer tabela de contagem pode
aproveitar — nossas tabelas de palavras já esgotavam os dados com apenas duas palavras de histórico.
Na próxima seção, substituímos tabelas de consulta por uma rede neural que
comprime um prefixo arbitrariamente longo em um estado oculto aprendido.

<!--en:30ac03ff-->
## Resumo

<!--en:12388241-->
Um modelo de linguagem atribui probabilidades a sequências de tokens, e a regra da cadeia
da probabilidade reduz essa tarefa à predição do próximo token, permitindo que o mesmo
modelo tanto pontue quanto gere texto. Sob uma hipótese de Markov, modelos de $n$-gramas
estimam probabilidades do próximo token diretamente a partir de contagens no corpus; embora
simples de construir e capazes de gerar amostras localmente fluentes, sofrem com
espaços de contexto que crescem exponencialmente e caudas pesadas zipfianas, deixando a maioria
dos $n$-gramas observados com ocorrência única e levando os modelos a memorizar em vez de
generalizar. A perplexidade, exponencial da entropia cruzada média por token,
mede o fator efetivo de ramificação de um modelo e expõe por que
trigramas com suavização de Laplace têm mau desempenho em texto de avaliação. A suavização
interpolada de Kneser–Ney aplica desconto às contagens observadas e redistribui a massa
liberada para contagens de continuação de ordem inferior, produzindo os modelos mais fortes baseados
em contagens, mas ainda sem conseguir generalizar entre tokens semanticamente relacionados.
Como a perplexidade depende da granularidade do vocabulário, bits por byte fornecem
uma taxa de compressão invariante à tokenização para comparações justas entre modelos.
Por fim, para alimentar os modelos neurais de linguagem das próximas seções, convertemos o
corpus tokenizado em BPE em janelas sobrepostas entrada–alvo de comprimento fixo com uma
folga limpa que evita vazamento para a divisão de validação.

<!--en:2294243a-->
## Exercícios

<!--en:30a1fcba-->
1. **Armazenamento denso contra esparso.** Considere um modelo 5-grama sobre um
   vocabulário de $|\mathcal{V}| = 50{,}000$ tokens de palavras.
    1. Quantos elementos uma tabela densa das probabilidades condicionais
       da :eqref:`eq_ngram_mle` contém?
    1. Suponha, em vez disso, que apenas os 5-gramas observados em um corpus de um trilhão de
       tokens sejam armazenados, a 16 bytes por item. Quanta memória é necessária
       no máximo, e que fração de todos os 5-gramas possíveis é coberta?
    1. O vocabulário de palavras da :numref:`subsec_markov-models-and-n-grams`
       possui $|\mathcal{V}| = 4{,}316$ itens, e o código ali imprime o
       número de trigramas distintos de palavras no texto de treinamento. Que
       fração de todos os trigramas possíveis ocorre no treinamento? E que fração
       dos trigramas do conjunto de avaliação ocorre? A cobertura calculada em (b) é,
       portanto, uma boa estimativa da frequência com que uma consulta em texto novo encontra
       seu 5-grama na tabela?

<!--en:fcd0f1f2-->
1. [code] **Constante de suavização.** Faça uma varredura de $\alpha$ na
   :eqref:`eq_laplace_smoothing` sobre os 19 valores
   $\alpha = 10^{k/4}$ para $k = -16, -15, \ldots, 2$, nos modelos de palavras unigrama,
   bigrama e trigrama, e trace a perplexidade no conjunto de avaliação em função de
   $\alpha$ em eixo logarítmico.
    1. Como o melhor $\alpha$ muda com $n$, e por quê?
    1. Classifique os três modelos, cada qual em seu melhor $\alpha$, pela perplexidade
       de avaliação. Como essa classificação difere da impressa na
       :numref:`subsec_perplexity` com o padrão $\alpha = 0.01$ de
       `NGramLM`?
   :exlabel:`ex_language-model-smoothing-constant`

<!--en:1e5fc863-->
1. **Perplexidade sob assimetria.** Um corpus de treinamento sobre dez símbolos consiste
   em um símbolo 91% das vezes e cada um dos outros nove 1% das
   vezes.
    1. Calcule a perplexidade do modelo unigrama estimado a partir desse
       corpus em um longo texto de teste sorteado da mesma distribuição. Como
       ela se compara com o tamanho dez do vocabulário?
    1. O modelo unigrama em nível de palavras da :numref:`subsec_perplexity` escolhe
       entre milhares de tipos de palavras. Interprete sua perplexidade de avaliação como
       um número efetivo de escolhas equiprováveis e explique, usando a
       lei de Zipf da :eqref:`eq_zipf_law`, por que esse número fica muito abaixo de
       $|\mathcal{V}|$.

    *Adaptado de Daniel Jurafsky e James H. Martin,
    [Speech and Language Processing](https://web.stanford.edu/~jurafsky/slp3/),
    rascunho da 3ª ed., Exercício 3.12.*

<!--en:ab398937-->
1. **Janelas sobrepostas.** `d2l.TimeMachine` constrói uma linha de
   `num_steps + 1` tokens consecutivos para cada posição inicial possível
   no corpus. Os primeiros `num_steps` tokens de uma linha formam uma linha de `X`,
   e os últimos `num_steps` tokens formam a linha correspondente de `Y`. As primeiras
   `num_train` linhas vão para o treinamento, as próximas `num_steps` linhas são descartadas
   e as `num_val` linhas seguintes vão para a validação
   (:numref:`subsec_partitioning-seqs`). Tome `num_steps=32`,
   `num_train=10000` e `num_val=5000`.
    1. Contando juntos tokens de entrada e de alvo, quais posições do corpus
       as linhas de treinamento tocam, e quais as linhas de validação tocam?
       Quantas posições ambas tocariam se nenhuma linha fosse descartada, e
       por que isso inflaria a pontuação de validação?
    1. Quantas vezes por época um token no interior do
       intervalo de treinamento serve como alvo?
    1. Quantas janelas produz uma partição de todo o corpus de cerca de
       66 000 tokens em janelas não sobrepostas de 32 tokens? Compare
       essa partição com as 10 000 linhas sobrepostas de treinamento quanto ao
       número de janelas e ao número de posições distintas do corpus
       cobertas.

<!--en:79f73761-->
1. [code] **Normalização entre comprimentos.** ● `NGramLM` não possui
   token de fim de sequência. Treine um `NGramLM` bigrama com $\alpha = 1$ e
   `vocab_size=3` em uma cadeia curta sobre um vocabulário de três símbolos. Use
   `prob` e a regra da cadeia da :eqref:`eq_lm_factorization` para somar as
   probabilidades de todas as sequências de comprimento 2 e, separadamente, as de todas as
   sequências de comprimento 3.
    1. Quanto vale cada soma, e o que as duas somas dizem sobre o
       modelo enquanto distribuição sobre sequências cujo comprimento não é fixado de
       antemão?
    1. Adicione um token de fim de sequência ao vocabulário, fazendo
       `vocab_size=4`, e anexe-o ao final da cadeia de treinamento. Trate uma
       sequência como completa assim que ela emitir esse token. Mostre que as
       probabilidades de todas as sequências completas somam agora exatamente um.
       Qual propriedade do modelo exclui massa de probabilidade em
       sequências que nunca terminam?

    *Adaptado de Daniel Jurafsky e James H. Martin,
    [Speech and Language Processing](https://web.stanford.edu/~jurafsky/slp3/),
    rascunho da 3ª ed., Exercício 3.5.*

<!--en:8242db42-->
1. [code] **Trigramas vistos e inéditos.** ● Divida as posições do conjunto de avaliação
   a partir da terceira palavra segundo o fato de o trigrama de palavras encerrado naquela
   posição ter ocorrido ou não no treinamento. Tome os modelos de palavras bigrama e
   trigrama, cada um em seu melhor $\alpha$ obtido na varredura do
   Exercício :exref:`ex_language-model-smoothing-constant`,
   e calcule a log-verossimilhança negativa média de cada modelo
   em cada grupo. Em qual grupo o trigrama é o melhor modelo, e como
   Kneser–Ney na :eqref:`eq_kneser_ney` explora isso?

<!--en:d7dcec1c-->
[Discussões](https://d2l.discourse.group/t/117)

<!--en:7c88790f-->
[Discussões](https://d2l.discourse.group/t/118)

<!--en:561d9376-->
[Discussões](https://d2l.discourse.group/t/1049)

<!--en:08430c7a-->
[Discussões](https://d2l.discourse.group/t/18012)

<!--en:80d3c89f-->
Modelos de Linguagem, Perplexidade e Bits por Byte<br>**fatoração pela regra da cadeia · MLE de n-gramas · lei de Zipf · perplexidade · suavização de Laplace vs. Kneser–Ney · bits por byte · janelas deslizantes**

<!--en:eddb29b8-->
::: {.slide title="O Problema Central da Modelagem Estatística de Linguagem"}

<!--en:412fafa0-->
[Motivação e Formulação pela Regra da Cadeia]{.kicker}

<!--en:06fe742c-->
- **Superando a explosão de $10^{30}$ sequências:** sobre um vocabulário de 1024 tokens, existem $1024^{10} \approx 10^{30}$ sequências de comprimento 10, mas a regra da cadeia reduz a estimação de densidade conjunta à classificação do próximo token em cada passo $t$.

<!--en:3a388259-->
- **Uma distribuição, duas operações:** as condicionais $P(x_t \mid x_{<t})$ tanto **pontuam** trechos candidatos (por exemplo, desambiguando homófonos acústicos em ASR) quanto **geram** texto novo por amostragem ancestral da esquerda para a direita.

<!--en:1a7782c6-->
::: {.slide title="Truncamento de Markov e Máxima Verossimilhança de n-Gramas"}

<!--en:52a1f49e-->
[Modelos de Linguagem Baseados em Contagem]{.kicker}

<!--en:4068f894-->
Como o prefixo completo $x_{<t}$ cresce ilimitadamente, um **modelo de linguagem de $n$-gramas** aplica uma aproximação de Markov de ordem $(n - 1)^\textrm{th}$ e estima cada probabilidade condicional pela razão empírica de contagens no corpus de treinamento $N(\cdot)$:

<!--en:f991a26f-->
- **Ordens $n = 1, 2, 3$:** unigrama ($n = 1$, contexto zero), bigrama ($n = 2$, 1 token precedente) e trigrama ($n = 3$, 2 tokens precedentes).

<!--en:083c66bf-->
- **Captura de expressões locais vs. determinismo rígido:** após `"the time"` ($N = 87$), o trigrama de palavras atribui $0.54$ a `"traveller"` e $0.31$ a `"machine"`, mas **$84\%$ de todos os pares de palavras observados no treinamento são seguidos por apenas uma única continuação distinta**.

<!--en:72b9e203-->
::: {.slide title="Construindo e Amostrando Modelos de n-Gramas por Contagem"}

<!--en:c8bf2621-->
[Implementação do Zero]{.kicker}

<!--en:f6ad2b70-->
`NGramLM` associa cada contexto observado de $(n - 1)$ tokens a um `Counter` de seus sucessores:

<!--en:8a28df16-->
::: {.slide title="A Ilusão de Memorização em n-Gramas de Ordem Superior"}

<!--en:d03584e4-->
[Amostragem Qualitativa vs. Generalização Real]{.kicker}

<!--en:5a8f9715-->
Para testar se amostras aparentemente fluentes refletem generalização ou cópia literal, `longest_copy` mede o maior trecho contíguo de palavras geradas copiado diretamente do texto de treinamento:

<!--en:dfa57feb-->
**Por que inspecionar amostras pode enganar:** o unigrama emite uma salada desconexa de palavras; o bigrama encadeia pares localmente válidos; e o trigrama soa notavelmente como H. G. Wells — **porque copia literalmente de 7 a 12 palavras consecutivas** sempre que o amostrador cai em um dos $84\%$ de pares de palavras que tinham apenas uma única continuação no treinamento.

<!--en:53e06b39-->
::: {.slide title="A Barreira da Esparsidade: Crescimento Exponencial de Contextos"}

<!--en:160996a8-->
[Gargalo Estatístico das Tabelas de Contagem]{.kicker}

<!--en:8ad9398e-->
Por que $n$-gramas de ordem mais alta colapsam em memorização no texto de treinamento e falham no texto retido para avaliação? O número de $n$-gramas *possíveis* cresce exponencialmente como $|\mathcal{V}|^n$, enquanto o tamanho do corpus cresce apenas linearmente:

<!--en:57bbbada-->
- **Contagens zero catastróficas em texto de avaliação:** nos $10\%$ finais de *The Time Machine*, $8.4\%$ dos unigramas (mapeados para `<unk>`), $51.5\%$ dos bigramas de palavras e **$87.0\%$ dos trigramas de palavras** jamais ocorreram na divisão de treinamento.

<!--en:ed4c65be-->
- **Complexidade de armazenamento:** em vez de alocar um array denso de tamanho $|\mathcal{V}|^n$ ($4316^3 \approx 8 \times 10^{10}$ células), um mapa de hash aninhado `self.cont[ctx][token]` armazena apenas os $n$-gramas que de fato ocorrem com contagem não nula no treinamento.

<!--en:1370743d-->
- **Colapso de probabilidade zero:** sob estimação de máxima verossimilhança ($\hat{P} = N(\text{trigram}) / N(\text{bigram})$), qualquer $n$-grama inédito recebe probabilidade $0$, fazendo uma única trinca inédita de palavras atribuir $\prod_{t=1}^T \hat{P}(x_t \mid x_{<t}) = 0$ a todo o trecho de validação.

<!--en:4357e78e-->
::: {.slide title="A Lei de Potência de Zipf nas Frequências da Linguagem Natural"}

<!--en:05986183-->
[Estatística da Linguagem Natural]{.kicker}

<!--en:5e5f833c-->
Tabelas de contagem tornam-se esparsas tão rapidamente porque as frequências das palavras na linguagem natural são extremamente assimétricas, seguindo a **lei de potência de Zipf** ao longo das posições $i = 1, 2, \ldots, |\mathcal{V}|$:

<!--en:d5fef681-->
- **Dominância de palavras funcionais:** as 10 palavras mais frequentes (*the, I, and, of, a, to, was, in, that, my*) são palavras funcionais; a posição 10 (`'my'`, $440$) já é $5\times$ mais rara que a posição 1 (`'the'`, $2{,}261$).

<!--en:8c864e35-->
- **Inclinação linear em log–log:** ajustar sobre as posições $10\text{--}1000$ resulta no expoente de Zipf $s = 1.04 \approx 1$.

<!--en:a218c335-->
::: {.slide title="Caudas Pesadas de Ocorrência Única de Unigramas a Trigramas"}

<!--en:6fff9261-->
[Escalonamento da Esparsidade Zipfiana]{.kicker}

<!--en:4fc832a4-->
Traçar curvas de posição–frequência para unigramas, bigramas e trigramas de palavras nos mesmos eixos log–log revela como as caudas em lei de potência se achatam e passam a ser dominadas por itens de ocorrência única ($N = 1$) conforme $n$ aumenta:

<!--en:172bddaa-->
- **Achatamento dos expoentes de Zipf:** a inclinação da lei de potência cai de $s = 1.04$ (unigramas) para $s = 0.69$ (bigramas) e $s = 0.47$ (trigramas).

<!--en:272dd8a1-->
- **Explosão de ocorrências únicas:** **$52\%$ das palavras distintas**, **$82\%$ dos bigramas distintos** e **$95\%$ dos trigramas distintos** em *The Time Machine* ocorrem apenas *uma única vez* em todo o corpus.

<!--en:10bd0129-->
- **Implicação:** estimar cada tupla de contexto de forma independente exige corpora exponencialmente maiores para cada token adicional de contexto.

<!--en:97d19d6b-->
::: {.slide title="Perplexidade: Fator Efetivo de Ramificação por Token"}

<!--en:d2d03114-->
[Métrica de Avaliação Quantitativa]{.kicker}

<!--en:97c865eb-->
- **Fator efetivo de ramificação:** atribuir probabilidade $1/k$ a cada token-alvo resulta em $\textrm{PPL} = k$ — equivalendo à incerteza de lançar um dado honesto de $k$ faces a cada passo.

<!--en:66f0631d-->
- **Escala de calibração:** varia de $\textrm{PPL} = 1$ (oráculo determinístico) até $|\mathcal{V}|$ (chute uniforme) e $\infty$ sempre que qualquer token de teste recebe probabilidade $0$.

<!--en:8d42b5a7-->
::: {.slide title="Suavização de Laplace (Soma de α) e Seus Modos de Falha"}

<!--en:7a28ba67-->
[Suavização Clássica de Contagens]{.kicker}

<!--en:379af587-->
A **suavização de Laplace (soma de $\alpha$)** elimina probabilidades zero adicionando uma pseudocontagem $\alpha > 0$ a cada numerador de $n$-grama e $\alpha|\mathcal{V}|$ ao denominador do contexto:

<!--en:b3eb89a2-->
- **O paradoxo fluência vs. perplexidade:** sob suavização de Laplace ($\alpha = 0.01$), o trigrama, cujas amostras geradas mais se pareciam com Wells, sofre a **pior perplexidade de validação ($2{,}481.4$ vs. $753.6$ no bigrama)**.

<!--en:df1412c7-->
- **Por que a suavização de Laplace falha em $n = 3$:** como $87\%$ dos trigramas de validação são inéditos, a suavização de Laplace entrega à maioria das posições de teste um chute quase uniforme (exatamente $1/|\mathcal{V}|$ sempre que o próprio contexto de duas palavras é inédito, cerca de metade deles), ignorando tanto a frequência geral das palavras quanto o contexto observado de bigrama $(x_{t-1})$.

<!--en:f4873a7b-->
::: {.slide title="Kneser–Ney Interpolado: Desconto e Recuo"}

<!--en:7a929a77-->
[Suavização de Contagens no Estado da Arte]{.kicker}

<!--en:1cbf0dc6-->
- **Desconto absoluto ($D \approx 0.93$):** subtrai $D = c_1 / (c_1 + 2c_2)$ de toda contagem não nula para corrigir o viés de seleção de ocorrências únicas, liberando massa $D\,S(u)/N(u)$.

<!--en:9f5c2584-->
- **Interpolação recursiva:** aloca a massa liberada ao contexto sufixo de recuo $u' = u_{2:}$ até atingir o piso uniforme $1/|\mathcal{V}|$.

<!--en:89be6617-->
- **Contagens de continuação nas ordens inferiores:** ordens inferiores contam quantos *predecessores distintos* antecedem $w$ (recompensando a versátil `"said"` frente à restrita `"traveller"`).

<!--en:0ce350cf-->
::: {.slide title="Implementando o Kneser–Ney Interpolado em Python"}

<!--en:c8bf2621-2-->
[Implementação do Zero]{.kicker}

<!--en:08f97d4a-->
`kneser_ney` calcula as contagens de continuação, estima $D_k = c_1 / (c_1 + 2c_2)$ e avalia a recursão:

<!--en:e3eb5f91-->
::: {.slide title="Kneser–Ney vs. Laplace em Palavras Vistas e Inéditas"}

<!--en:18c4776a-->
[Comparação Empírica de Suavização]{.kicker}

<!--en:de8dbc27-->
Comparar Kneser–Ney com Laplace ($\alpha = 0.01$) após o contexto `"the time"` ($N = 87$) e em toda a divisão de validação demonstra por que Kneser–Ney dominou o PLN estatístico por duas décadas:

<!--en:e6e980b2-->
- **Preservando $n$-gramas frequentes:** para a palavra vista `"traveller"` ($N = 47$), subtrair $D \approx 0.93$ mantém $P_{\textrm{KN}} = 0.53 \approx 47/87$, enquanto Laplace desperdiça um terço da massa ($\hat{P}_\alpha = 0.36$) em $4{,}316 \times 0.01 = 43.16$ contagens fantasmas.

<!--en:c4fab331-->
- **Discriminando continuações inéditas:** Laplace atribui exatamente a mesma probabilidade ($7.7 \times 10^{-5}$) às inéditas `"was"` e `"filby"`, ao passo que Kneser–Ney pontua a versátil `"was"` **$16\times$ acima** da restrita `"filby"`, reduzindo a perplexidade do trigrama em $8\times$ ($2{,}481.4 \to 300.1$).

<!--en:36491e05-->
::: {.slide title="Por Que a Perplexidade Não Compara Tokenizadores Diferentes"}

<!--en:fdbd278b-->
[Avaliação Invariante ao Tokenizador]{.kicker}

<!--en:d3c5cfe4-->
- **O descompasso de escala:** a perplexidade divide pelo total de tokens $T$, de modo que um modelo de caracteres ($\textrm{PPL} \approx 6.4$), um modelo BPE-1024 ($\textrm{PPL} \approx 63$) e um modelo de palavras ($\textrm{PPL} \approx 300$) ficam em escalas incompatíveis.

<!--en:6cebe169-->
- **Bits por byte ($\textrm{bpb}$):** normalizar a surpresa total na base 2 pelo comprimento invariante em bytes UTF-8 $B$ mede a taxa exata de compressão sem perdas ($\textrm{bpb}/8$).

<!--en:96e41484-->
::: {.slide title="Comparando Caracteres, BPE e Palavras em Bits/Byte"}

<!--en:48f83f93-->
[Benchmark entre Granularidades]{.kicker}

<!--en:9c05b93b-->
Avaliar modelos trigrama nas tokenizações por caracteres, BPE-1024 e palavras exatamente sobre o mesmo texto de avaliação (somando $\log_2 27$ bits/letra para soletrar cada token `<unk>` no modelo de palavras) coloca os três em uma mesma escala:

<!--en:284cbfea-->
- **De uma diferença de $400\times$ em PPL para $0.2$ bpb:** enquanto as perplexidades de Laplace vão de $6.4$ a $2{,}481.4$, os bits por byte de Laplace ficam todos entre $2.58\text{--}2.81$ bpb.

<!--en:7515a26d-->
- **Por que o BPE-1024 vence ($1.90$ bpb com KN):** dois tokens BPE cobrem $\sim 6$ caracteres (contra 2 caracteres no trigrama de caracteres) sem incorrer em **nenhuma penalidade de soletração de `<unk>`** (que custa ao trigrama de palavras $\approx 0.6$ bpb).

<!--en:3b75e339-->
::: {.slide title="Janelas Deslizantes Entrada–Alvo para o Treinamento Neural"}

<!--en:67c7b5cb-->
[Particionamento de Dados Sequenciais]{.kicker}

<!--en:53e7a41d-->
Para treinar os modelos neurais de linguagem das §{sec_rnn}–§{sec_decoding} com o SGD em minilote, fatiamos o corpus codificado em BPE $x_1, x_2, \ldots$ em janelas sobrepostas de comprimento $T = \texttt{num\_steps}$:

<!--en:db8bb7a7-->
- **Entrada alinhada e alvo deslocado de 1 passo:** uma janela iniciada no índice $i$ forma a linha de entrada $\mathbf{X}_{i,:} = (x_i, \ldots, x_{i+T-1})$ e a linha-alvo $\mathbf{Y}_{i,:} = (x_{i+1}, \ldots, x_{i+T})$.

<!--en:67ddad03-->
- **Supervisão densa ($T$ alvos por linha):** cada passo $t \in \{1, \ldots, T\}$ dentro de uma janela prevê o próximo token $x_{i+t}$ a partir do prefixo $(x_i, \ldots, x_{i+t-1})$.

<!--en:451aa98f-->
- **Amostragem aleatória de minilotes:** embaralhar os índices iniciais das janelas em minilotes de forma `(batch_size, num_steps)` descorrelaciona os gradientes entre atualizações do SGD.

<!--en:e3911ef1-->
::: {.slide title="Evitando Vazamento entre Treinamento e Validação nas Janelas"}

<!--en:dee0267b-->
[Implementação do Pipeline de Dados e Proteção contra Vazamento]{.kicker}

<!--en:3e70d648-->
::: {.slide title="Evitando Vazamento entre Treinamento e Validação nas Janelas (cont.)"}

<!--en:dee0267b-2-->
[Implementação do Pipeline de Dados e Proteção contra Vazamento]{.kicker}

<!--en:2e8c089b-->
- **Por que descartar `num_steps` janelas de fronteira:** janelas adjacentes de comprimento $T$ sobrepõem-se em $T - 1$ tokens; pular `windows[num_train : num_train + num_steps]` garante que nenhum token de validação jamais tenha aparecido como alvo de treinamento.

<!--en:4f346b10-->
::: {.slide title="Inspecionando Minilotes do Carregador TimeMachine"}

<!--en:80c2718c-->
[Verificando Formas e Alinhamento dos Tensores]{.kicker}

<!--en:e5e99b0c-->
Cada minilote retornado por `data.train_dataloader()` produz dois tensores inteiros de IDs `(X, Y)` de forma `(batch_size, num_steps)`, em que cada elemento de `Y` corresponde a `X` deslocado uma coluna para a esquerda:

<!--en:154381af-->
::: {.slide title="Teste de Conceitos: Suavização, Perplexidade e Vazamento"}

<!--en:929b7671-->
[Teste de Conceitos]{.kicker}

<!--en:b5401de3-->
Resolva estas três questões quantitativas sobre suavização, bits por byte e particionamento em janelas:

<!--en:507a57ec-->
1. **Diluição por pseudocontagens de Laplace:** em *The Time Machine*, `"the time"` ocorre $N(u) = 87$ vezes e é seguido por `"traveller"` $N(u, w) = 47$ vezes ($|\mathcal{V}| = 4{,}316$). Calcule a probabilidade suavizada de Laplace $\hat{P}_\alpha(\textrm{traveller} \mid \textrm{the time})$ em $\alpha = 0.01$ e em $\alpha = 1.0$. Por que $\alpha = 1.0$ entra em colapso?

<!--en:1cbdf2ab-->
2. **De perplexidade para bits por byte:** um modelo neural de linguagem com BPE atinge perplexidade de validação $\textrm{PPL} = 64.0$ em um texto no qual cada token BPE tem em média $2.80$ bytes UTF-8. Qual é seu valor em bits por byte ($\textrm{bpb}$), e a qual porcentagem do tamanho original em bytes UTF-8 um codificador aritmético comprimiria o texto?

<!--en:b4347abb-->
3. **Contagens de continuação em Kneser–Ney:** a palavra `"Francisco"` tem frequência bruta elevada em corpora jornalísticos, mas aparece quase exclusivamente após `"San"`. Compare sua probabilidade unigrama por MLE com sua probabilidade unigrama de continuação de Kneser–Ney após um contexto inédito de bigrama como `"ate ___"`.

<!--en:b845d8e2-->
::: {.slide title="Teste de Conceitos: Suavização, Perplexidade e Vazamento (Respostas)"}

<!--en:929b7671-2-->
[Teste de Conceitos]{.kicker}

<!--en:557b98b6-->
**Respostas:**

<!--en:34b62cec-->
1. **$\alpha = 0.01$:** $(47 + 0.01) / (87 + 43.16) = 47.01 / 130.16 \approx 0.361$. **$\alpha = 1.0$:** $(47 + 1) / (87 + 4316) = 48 / 4403 \approx 0.0109$ — as $4{,}316$ pseudocontagens uniformes sufocam as $87$ observações reais em $50\times$.

<!--en:35caf3b6-->
2. **$\textrm{bpb} = \log_2(64.0) / 2.80 = 6.00 / 2.80 \approx 2.14\text{ bits/byte}$**, correspondendo a uma razão de compressão sem perdas de $2.14 / 8 \approx 26.8\%$ do tamanho original em bytes.

<!--en:6b05e7e2-->
3. **MLE unigrama vs. continuação:** a MLE unigrama bruta pontua `"Francisco"` alto com base no total de ocorrências, ao passo que a continuação de Kneser–Ney conta quantos *predecessores distintos* antecedem `"Francisco"` ($\approx 1$, `"San"`), atribuindo-lhe probabilidade quase nula após `"ate"`.

<!--en:9f7c66ab-->
::: {.slide title="Resumo: Modelagem de Linguagem e Métricas de Avaliação"}

<!--en:408fcbdb-->
[Principais Conclusões da Seção]{.kicker}

<!--en:846a9ff4-->
| Modelo / métrica | Definição matemática | Ponto forte central | Limitação fundamental |

<!--en:37da18ea-->
| **MLE de $n$-gramas** | $\hat{P}(x_t \mid u) = \frac{N(u, x_t)}{N(u)}$ para $\|u\| = n - 1$ | Contagem rápida em passagem única; captura expressões locais frequentes | $87\%$ dos trigramas de palavras de avaliação têm $N = 0 \implies \textrm{PPL} = \infty$ |

<!--en:fddeee29-->
| **Suavização de Laplace (soma de $\alpha$)** | $\hat{P}_\alpha(x_t \mid u) = \frac{N(u, x_t) + \alpha}{N(u) + \alpha \lvert\mathcal{V}\rvert}$ | Garante $\hat{P}_\alpha > 0$ em todo lugar | Dilui contagens vistas; recai em chute uniforme $1/\lvert\mathcal{V}\rvert$ em contextos inéditos |

<!--en:e19b430c-->
| **Kneser–Ney interpolado** | $\frac{\max(N(u,w)-D, 0)}{N(u)} + \frac{D\,S(u)}{N(u)} P_{\textrm{KN}}(w \mid u')$ | Desconta ocorrências únicas ($D \approx 0.9$); recua para contagens de continuação | Trata tokens como símbolos discretos ortogonais (`"cat"` $\perp$ `"feline"`) |

<!--en:fa707bc4-->
| **Perplexidade ($\textrm{PPL}$)** | $\exp\bigl(-\frac{1}{T}\sum_{t=1}^T \log P(x_t \mid x_{<t})\bigr)$ | Fator efetivo de ramificação por token normalizado pelo comprimento | Escala depende do tamanho do vocabulário $\lvert\mathcal{V}\rvert$ e da granularidade |

<!--en:2924c471-->
| **Bits por byte ($\textrm{bpb}$)** | $\frac{1}{B}\sum_{t=1}^T -\log_2 P(x_t \mid x_{<t}) = \frac{T}{B}\log_2 \textrm{PPL}$ | Taxa de compressão sem perdas invariante ao tokenizador ($\textrm{bpb}/8$) | Exige penalidade explícita de soletração para OOVs caso haja `<unk>` |
