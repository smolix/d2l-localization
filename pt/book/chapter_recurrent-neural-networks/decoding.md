<!--en:7d2738dd-->
# Decodificação e Geração

<!--en:08fb384c-->
Até aqui neste capítulo, avaliamos modelos de linguagem estritamente pela qualidade
com que atribuem probabilidades ao próximo token. Para *gerar* texto, contudo, um
modelo também precisa selecionar um token concreto em cada passo a partir de sua
distribuição prevista — e essa decisão importa muito mais do que se poderia imaginar, pois
regras de seleção diferentes levam exatamente o mesmo modelo a produzir prosas
radicalmente distintas. Na :numref:`sec_rnn-scratch`, vimos a regra mais simples
fracassar: escolher de forma gulosa o único token mais provável em cada passo logo
prende o gerador em laços repetitivos. Como, então, devemos converter distribuições
do próximo token em texto fluente?

<!--en:783cf422-->
O algoritmo que converte uma sequência de distribuições do próximo token em tokens
de saída chama-se *decodificação* :cite:`Graves.2013,Holtzman.Buys.Du.ea.2020`, e
as estratégias de decodificação dividem-se em duas grandes famílias. Algoritmos de *maximização*
buscam uma sequência de saída com alta probabilidade conjunta sob o modelo,
ao passo que algoritmos de *amostragem* sorteiam cada token estocasticamente após remodelar
ou podar a cauda pouco confiável da distribuição. A seguir, desenvolvemos e
comparamos ambas as famílias em sequência. De modo crucial, toda regra de decodificação interage com
o modelo de linguagem exclusivamente por meio de sua distribuição do próximo token, de modo que os
algoritmos construídos aqui aplicam-se sem alteração a qualquer modelo de linguagem
autorregressivo — seja uma RNN, um modelo de espaço de estados ou um Transformer.

<!--en:bb75ee22-->
## O Problema da Decodificação

<!--en:e8bcff04-->
Um modelo de linguagem treinado fornece distribuições condicionais do próximo token: dado
qualquer prefixo $x_{<t} = x_1, \ldots, x_{t-1}$, ele produz $P(x_t \mid x_{<t})$
e, pela regra da cadeia da probabilidade (:numref:`sec_sequence`), essas
condicionais definem a probabilidade conjunta de qualquer sequência completa via
$P(x_1, \ldots, x_T) = \prod_{t=1}^{T} P(x_t \mid x_{<t})$.

<!--en:1d6d7b00-->
A decodificação propõe o problema inverso: dadas essas condicionais, qual sequência
devemos emitir? À primeira vista, encontrar a sequência *mais provável* parece
o objetivo óbvio, mas a maximização exata é completamente intratável. Sobre
um vocabulário $\mathcal{V}$ e horizonte $T$, existem $|\mathcal{V}|^T$
continuações possíveis — para nosso vocabulário de 1027 tokens e uma continuação
de 50 tokens, $1027^{50} > 10^{150}$ candidatas, muito além de qualquer coisa que pudéssemos
enumerar. Todo decodificador prático precisa, portanto, explorar apenas uma ínfima
fatia da árvore de busca, decidindo em cada passo quais prefixos reter.

<!--en:2c25784d-->
Mesmo que a busca exata fosse viável, a única sequência de maior probabilidade com
frequência *não* é o que desejamos. Quando uma tarefa admite apenas uma faixa estreita de
saídas corretas, como transcrever fala ou traduzir uma frase
técnica, buscar uma sequência de alta probabilidade funciona bem. Em contrapartida, quando
muitas continuações são igualmente válidas — como em diálogo ou escrita criativa — cada
continuação individual carrega necessariamente uma massa de probabilidade minúscula, pois um
modelo bem calibrado distribui probabilidade por muitas trajetórias plausíveis.
Forçar o modelo a escolher o único caminho mais provável destrói essa variedade
natural, enquanto a amostragem a preserva ao sortear diretamente da distribuição
aprendida.

<!--en:020919dc-->
A :numref:`fig_decoding-taskmap` organiza as estratégias de decodificação segundo essa
divisão. Métodos de maximização (decodificação gulosa e busca em feixe) permanecem a
escolha padrão para tarefas restritas com poucas saídas válidas, ao passo que
métodos de amostragem combinados com escalonamento por temperatura ou truncamento são o
padrão para geração aberta.

<!--en:9442431c-->
![Duas famílias de regras de decodificação. Buscar sequências de alta probabilidade convém a tarefas com poucas saídas aceitáveis; amostrar preserva a diversidade na geração aberta.](../img/mdl-rnn-decoding-taskmap.svg)

<!--en:2dec320f-->
### Um Modelo para Decodificar

<!--en:2949d534-->
Em nossos experimentos, usamos o modelo de linguagem RNN conciso da
:numref:`sec_rnn-concise`: embeddings de 512 dimensões, 128 unidades ocultas,
dropout tanto nos embeddings quanto nos estados ocultos e uma camada de saída sobre os
1027 tokens BPE de *The Time Machine*. Começamos carregando as janelas de
treinamento e validação de 32 tokens de `d2l.TimeMachine`.

<!--en:534b9908-->
Em seguida, construímos a célula recorrente concisa `d2l.RNN` e o modelo de linguagem
`d2l.RNNLM` com $d = 512$, $h = 128$, dropout e taxa de aprendizado `lr=4`.

<!--en:411f46c6-->
Treinar `model` por 10 épocas com corte de gradiente em `gradient_clip_val=1`
reproduz uma perplexidade de validação próxima de 60 em *The Time Machine*.

<!--en:366c915e-->
Todo algoritmo de decodificação nesta seção acessa o modelo de linguagem por meio de uma
única interface independente de modelo `step_fn(ids)`, que recebe os identificadores dos tokens do prefixo
até o momento e retorna um vetor 1-D do NumPy com os logits do próximo token. Retornar arrays simples
do NumPy permite escrever cada decodificador uma única vez nos quatro frameworks, e
omitir qualquer estado oculto explícito é proposital: qualquer modelo autorregressivo,
recorrente ou Transformer, encaixa-se exatamente nessa assinatura.

<!--en:24cee4d5-->
`tf.function` com `jit_compile=True` compila a passagem direta com XLA
uma vez por forma de entrada; por isso, preenchemos cada prefixo com zeros até um múltiplo de 32
tokens e compilamos apenas algumas formas. A rede lê a sequência da
esquerda para a direita, de modo que o preenchimento não altera os logits na última posição
real, que é aquela que lemos.

<!--en:780a38f6-->
`nnx.jit` compila a passagem direta uma vez por forma de entrada; por isso, preenchemos cada
prefixo com zeros até um múltiplo de 32 tokens e compilamos apenas algumas formas.
A rede lê a sequência da esquerda para a direita, de modo que o preenchimento não
altera os logits na última posição real, que é aquela que lemos.

<!--en:d0f0069b-->
A contrapartida está na eficiência: cada chamada reavalia a rede ao longo de
*todo* o prefixo apenas para extrair um único vetor de logits. Para uma RNN, esse trabalho
extra é evitável, e retornaremos ao seu custo computacional ao final da
seção.

<!--en:820462cc-->
## Decodificação Gulosa

<!--en:9b9bef28-->
O decodificador mais simples possível compromete-se em cada passo com o único token de
maior probabilidade condicional:

<!--en:b61727ba-->
Pontue o prefixo, escolha o argmax, anexe-o e repita. A decodificação gulosa
exige apenas uma avaliação do modelo por token gerado e é completamente
determinística — o mesmo prefixo produz sempre exatamente a mesma continuação. A
função auxiliar `show` abaixo decodifica identificadores de tokens em uma cadeia entre aspas, exibindo quebras
de linha como `\n` e substituindo quaisquer bytes não imprimíveis por `U+FFFD`.

<!--en:6afb7af1-->
Assim como na :numref:`sec_rnn-scratch`, ambas as continuações colapsam rapidamente em
laços repetitivos. Duas fraquezas estruturais são inerentes à decodificação gulosa.
A primeira é a *miopia*: encadear escolhas localmente ótimas não
produz necessariamente a sequência globalmente ótima. Suponha que o modelo atribua ao
primeiro token probabilidades $P(A) = 0.5$ e $P(B) = 0.4$, seguidas de um
segundo passo incerto após $A$ (maior probabilidade de continuação igual a $0.3$), mas um
passo altamente confiante após $B$ (maior probabilidade igual a $0.9$). A decodificação gulosa
compromete-se imediatamente com $A$ e termina com probabilidade conjunta
$0.5 \times 0.3 = 0.15$, perdendo a sequência muito mais provável iniciada por
$B$, com $0.4 \times 0.9 = 0.36$ (:numref:`fig_greedy-myopia`).

<!--en:fb320ca7-->
![A miopia da decodificação gulosa em um exemplo de dois passos. A decodificação gulosa escolhe o primeiro token mais provável $A$ e termina na sequência $AC$ com probabilidade conjunta $0.5 \times 0.3 = 0.15$. O caminho por $B$, que ela nunca explora, atinge $0.4 \times 0.9 = 0.36$.](../img/mdl-rnn-greedy-myopia.svg)

<!--en:3cd4f59e-->
A segunda fraqueza é a própria repetição. Como a decodificação gulosa realimenta seu
próprio argmax determinístico na recorrência a cada passo, o próximo
estado oculto é uma função determinística do estado atual; assim que a
trajetória cai em um ciclo atrator, não há aleatoriedade capaz de tirá-la
de lá. Tampouco se trata apenas de uma peculiaridade de nossa pequena RNN:
:citet:`Holtzman.Buys.Du.ea.2020` demonstraram exatamente a mesma *degeneração neural
de texto* em modelos de linguagem mil vezes maiores, mostrando que a
maximização de verossimilhança em texto aberto produz sistematicamente prosa repetitiva e
insossa, nitidamente distinta da escrita humana.

<!--en:38fbc93f-->
## Busca em Feixe

<!--en:fefe0f47-->
Enquanto a decodificação gulosa compromete-se imediatamente com um único caminho e a busca
exaustiva retém todos os caminhos possíveis, a *busca em feixe* estabelece um meio-termo
controlado e parametrizado por um único hiperparâmetro — a *largura do feixe* $w$. Em cada
passo, a busca em feixe mantém vivos os $w$ prefixos mais bem pontuados. Partindo dos
$w$ primeiros tokens mais prováveis, cada passo subsequente expande todo
prefixo sobrevivente por todo o vocabulário, pontua todas as $w \cdot |\mathcal{V}|$
extensões candidatas por sua log-probabilidade cumulativa e poda de volta às
$w$ melhores sequências. Definir $w = 1$ recupera a decodificação gulosa, ao passo que
deixar $w$ crescer o suficiente para que nenhuma candidata seja podada recupera a
busca exaustiva.

<!--en:831a3bd7-->
![Busca em feixe com largura de feixe 2 sobre um vocabulário de cinco tokens. Em cada passo, cada prefixo sobrevivente é expandido por todo o vocabulário e apenas os dois prefixos mais bem pontuados são mantidos; os sobreviventes aqui são $A$ e $C$, depois $AB$ e $CE$, e então $ABD$ e $CED$.](../img/mdl-rnn-beam-tree.svg)

<!--en:eaf1d5c2-->
A :numref:`fig_beam-search` ilustra a busca em feixe com $w = 2$ sobre um
vocabulário de cinco tokens $\mathcal{V} = \{A, B, C, D, E\}$ ao longo de três passos
(omitindo da notação o prompt compartilhado). Suponha que $A$ e $C$ sejam os
dois primeiros tokens mais prováveis. No passo 2, pontuamos todas as dez extensões
$x' \in \mathcal{V}$,

<!--en:da32bd52-->
e retemos as duas melhores, digamos $AB$ e $CE$, repetindo a mesma expansão no passo
3 para manter $ABD$ e $CED$. Em vez de pontuar todas as $5^3 = 125$ sequências, a busca
em feixe avalia apenas $5 + 10 + 10 = 25$. Em geral, gerar $T$ tokens
custa $O(w |\mathcal{V}| T)$ — apenas $w$ vezes o custo da decodificação gulosa e
exponencialmente menos do que a busca exaustiva.

<!--en:9ad4f8c0-->
Quando as sequências podem terminar antecipadamente emitindo um token de fim de sequência,
comparar candidatas de comprimentos diferentes exige uma correção de comprimento.
Como toda log-probabilidade de token é não positiva, a log-probabilidade cumulativa
bruta diminui monotonicamente conforme a sequência cresce, favorecendo injustamente
hipóteses curtas. A solução padrão é a *normalização por comprimento*
:cite:`Wu.Schuster.Chen.ea.2016`, pontuando uma candidata que acrescenta $T$ tokens a
um prefixo de comprimento $t_0$ segundo

<!--en:3726c695-->
em que o expoente $\beta$ (tipicamente em torno de $0.75$) interpola entre a
log-probabilidade não normalizada ($\beta = 0$) e a log-probabilidade média por token
($\beta = 1$); no código abaixo, nomeamos esse argumento
`alpha` seguindo :citet:`Wu.Schuster.Chen.ea.2016`.

<!--en:d1f9e36b-->
A implementação `beam_search` abaixo mantém intocadas as hipóteses concluídas (aquelas
que terminam em `eos_id`), expandindo apenas os feixes ativos. Note
uma otimização elegante: como as $w$ melhores candidatas globais podem incluir no
máximo $w$ extensões de um mesmo prefixo, basta tomar os $w$ melhores
próximos tokens de cada feixe ativo em vez de ordenar todas as $|\mathcal{V}|$
extensões.

<!--en:854ff1b2-->
Decodifiquemos os mesmos dois prompts com $w = 1$ (reproduzindo a decodificação gulosa)
e $w = 4$, imprimindo a pontuação normalizada por comprimento da :eqref:`eq_beam-search-score`
da melhor hipótese. Como nosso corpus não possui token de fim de sequência, todas as
candidatas atingem o comprimento 30 e o denominador constante
$30^{0.75} \approx 12.8$ mantém inalterada sua classificação relativa.

<!--en:c38b9477-->
Ampliar o feixe geralmente descobre continuações mais prováveis do que a
decodificação gulosa — embora sem garantia absoluta, já que a poda aproximada ainda pode
descartar um prefixo que compensaria mais adiante. Ainda assim, maior probabilidade não
equivale automaticamente a prosa *melhor*: na geração aberta, a busca
em feixe em grandes modelos de linguagem produz texto nitidamente mais repetitivo do que a
escrita humana :cite:`Holtzman.Buys.Du.ea.2020`, um contraste que quantificaremos em breve.
Em contrapartida, em tarefas fortemente restritas como reconhecimento de fala e
tradução automática, a busca em feixe com largura moderada (tipicamente de 4 a 10)
permanece o decodificador padrão
:cite:`Sutskever.Vinyals.Le.2014,Wu.Schuster.Chen.ea.2016`.

<!--en:21d45b56-->
## Amostragem

<!--en:247e3da9-->
Se nosso modelo aprendeu uma distribuição razoável sobre continuações, a
alternativa mais natural à maximização é a *amostragem ancestral* direta: sorteie
$x_t \sim P(x_t \mid x_{<t})$, anexe-o e repita. A amostragem restaura a
rica variedade que a maximização suprime, mas a amostragem pura esbarra diretamente em
um problema de cauda. Como o softmax atribui probabilidade não nula a cada item
do vocabulário (mil tokens aqui, e mais de cem mil em
LLMs modernos), as probabilidades minúsculas espalhadas por milhares de tokens implausíveis somam
uma massa coletiva substancial em cada passo. Consequentemente, a amostragem pura
sorteia com regularidade um token francamente implausível, e realimentar esse token como
contexto pode desviar o restante do trecho — exatamente o acúmulo de erros em geração livre
discutido na :numref:`sec_sequence`. :citet:`Holtzman.Buys.Du.ea.2020` chamaram
isso de *cauda pouco confiável*: as probabilidades de um modelo de linguagem são bem
calibradas perto da cabeça da distribuição, porém ruidosas no fundo da cauda. A
solução prática consiste em remodelar ou truncar a distribuição antes de amostrar,
e quatro controles amplamente utilizados fazem isso de maneiras distintas.

<!--en:69a3e2c4-->
O **escalonamento por temperatura** divide cada logit $o_x$ por um escalar positivo
$\tau > 0$ antes do softmax:

<!--en:45022ec3-->
Reduzir $\tau$ abaixo de 1 concentra a distribuição (convergindo para a decodificação
gulosa quando $\tau \to 0$), enquanto elevar $\tau$ acima de 1 a achata em direção à
uniforme. Como a temperatura reescalona toda a distribuição uniformemente,
porém, trata-se de um instrumento pouco seletivo: resfriar o softmax o bastante para suprimir a
cauda pouco confiável suprime simultaneamente a diversidade legítima entre tokens plausíveis
da cabeça.

<!--en:26068160-->
A **amostragem top-$k$** trunca por posição no ranking, mantendo apenas os $k$ tokens mais
prováveis, renormalizando e amostrando
:cite:`Fan.Lewis.Dauphin.2018,Radford.Wu.Child.ea.2019`. A amostragem **top-$p$** (ou
*por núcleo*), em vez disso, trunca por massa cumulativa de probabilidade,
retendo o menor conjunto líder de tokens cujas probabilidades somem pelo menos $p$
(comumente $p = 0.9$) :cite:`Holtzman.Buys.Du.ea.2020`. Essa distinção
importa porque a entropia do modelo flutua drasticamente de token para
token: quando a próxima palavra é quase certa, um $k = 20$ fixo deixa entrar dezenove
candidatas ruins, ao passo que, quando dezenas de palavras são igualmente naturais, $k = 20$
pode cortar variedade genuína. O top-$p$ adapta-se dinamicamente, encolhendo seu conjunto
candidato em distribuições concentradas e ampliando-o nas achatadas, embora ainda possa
agir de forma excessivamente gulosa quando um único token líder supera $p$ (por exemplo, probabilidade
$0.95$ sob $p = 0.9$, excluindo um segundo colocado sólido).

<!--en:acb0f461-->
A **amostragem min-$p$** define o limiar relativamente à maior probabilidade do
modelo :cite:`Nguyen.Baker.Neo.ea.2025`, retendo todo token cuja
probabilidade seja pelo menos $p_{\min}$ vezes a do único token mais provável
(por exemplo, $p_{\min} = 0.05$). Quando o modelo está confiante, o corte
sobe automaticamente e admite apenas concorrentes fortes; quando o modelo está
incerto, o corte desce para permitir exploração mais ampla.
:citet:`Nguyen.Baker.Neo.ea.2025` mostram que esse limiar relativo se degrada
de forma muito mais suave que o top-$p$ em temperaturas elevadas, nas quais um limiar
absoluto de massa acaba varrendo grande parte da cauda achatada.

<!--en:7fba9ca8-->
### Um Amostrador Unificado

<!--en:32830180-->
Como temperatura, top-$k$, top-$p$ e min-$p$ operam todos exatamente sobre a
mesma distribuição do próximo token, uma única função compacta trata qualquer
combinação. Abaixo, `sample_next` retorna o argmax guloso quando
`temperature == 0` e, caso contrário, constrói $P_\tau$ via a :eqref:`eq_temperature`,
ordena os tokens em ordem decrescente de probabilidade, calcula quantos tokens iniciais
cada corte ativo permite, mantém o limite mais restritivo, renormaliza e sorteia
um token usando um gerador aleatório NumPy `rng`.

<!--en:6ffea234-->
A função encapsuladora `generate` empacota o laço de decodificação autorregressiva: chama
`step_fn`, sorteia o próximo token com `sample_next` (repassando quaisquer argumentos nomeados
de estratégia), anexa-o e encerra antecipadamente caso `eos_id` seja emitido.
Como a prosa aberta de *The Time Machine* não possui token de fim de sequência,
nossos exemplos geram um número fixo de tokens.

<!--en:02e37da8-->
Uma distribuição ilustrativa de cinco tokens com probabilidades $0.45, 0.25, 0.15, 0.10$ e
$0.05$ permite verificar diretamente cada corte: top-$k$ com $k = 2$ retém apenas os
tokens 0 e 1; top-$p$ com $p = 0.8$ retém os tokens 0, 1 e 2 (cuja
massa cumulativa atinge $0.85$); e min-$p$ com $p_{\min} = 0.5$ retém os
tokens com probabilidade de pelo menos $0.5 \times 0.45 = 0.225$, novamente os tokens 0
e 1. Sortear 1000 amostras sob cada regra confirma o suporte exato.

<!--en:f4ee7f40-->
Como esperado, cada regra amostra estritamente de seu suporte sobrevivente: tokens 0
e 1 para top-$k$ e min-$p$, e tokens de 0 a 2 para top-$p$.

<!--en:f8bd92cc-->
### Cortes em um Modelo Treinado

<!--en:4c4c2c5a-->
Para ver como essas três regras se comportam em um modelo de linguagem real, tracemos a
distribuição ordenada do próximo token de nossa RNN após `"The Time Traveller"` em
eixos log–log. Vista dessa maneira, cada regra de truncamento possui uma interpretação
geométrica clara: o top-$k$ traça uma linha vertical fixa na posição $k$ independentemente da
forma da curva; o top-$p$ traça uma linha vertical na posição que acumula
massa de probabilidade $p$; e o min-$p$ traça uma linha *horizontal* em $p_{\min}$
vezes a maior probabilidade, subindo e descendo conforme a confiança do modelo.
Tudo à direita de um corte vertical, ou abaixo do corte horizontal,
é podado.

<!--en:c1bb947f-->
Em eixos log–log, as probabilidades ordenadas caem continuamente de algo entre $0.1$ e
$0.25$ na posição 1 até cerca de $10^{-3}$ perto da posição 100, antes de despencar de forma mais íngreme
pelas centenas restantes de tokens — a vasta cauda de baixa probabilidade que o
truncamento remove. Para observar quão adaptativamente cada regra responde à confiança do
modelo, comparamos `"The Time Traveller"` com o prefixo mais curto
`"The Time"`, que é seguido por `" Traveller"` em 11 de suas 13 ocorrências
na novela e, portanto, produz uma distribuição fortemente concentrada.

<!--en:f5f10d10-->
Enquanto o top-$k$ retém rigidamente 20 tokens independentemente do contexto, ambas as regras
adaptativas contraem-se acentuadamente quando o modelo está confiante: após `"The Time"`, onde
o token líder domina, ambas podam de forma agressiva, com o min-$p$ mantendo apenas
um punhado de candidatos. Quando o modelo está incerto após `"The Time Traveller"`, contudo, as duas divergem: o top-$p$ precisa avançar fundo na cauda
para acumular 90% da massa — admitindo bem mais de cem tokens, a maioria
individualmente abaixo de 1% — ao passo que o min-$p$ se ancora unicamente no candidato líder,
retendo no máximo algumas dezenas de tokens dentro de um fator de vinte da maior
probabilidade.

<!--en:62eec77a-->
### Estratégias Comparadas em um Mesmo Prefixo

<!--en:50395db5-->
Inspecionemos as continuações efetivamente produzidas por cada estratégia, começando
pelo escalonamento puro por temperatura em $\tau = 0.5$, $1.0$ e $2.0$.

<!--en:d6bd7bf6-->
Em $\tau = 0.5$, o amostrador mantém-se conservadoramente próximo de tokens de alta
probabilidade; em $\tau = 1.0$, as saídas tornam-se visivelmente mais variadas e ocasionalmente
escorregam para palavras truncadas; e em $\tau = 2.0$, achatar a distribuição permite que
tokens da cauda dominem o fluxo, saindo do inglês e emitindo até mesmo
sequências de bytes que não formam caracteres UTF-8 válidos. Em seguida, comparamos nossas
principais estratégias de decodificação lado a lado no mesmo prompt em suas configurações
padrão.

<!--en:18aaf663-->
Naturalmente, uma pequena RNN de camada única treinada em uma única novela não pode produzir
prosa impecável sob nenhum decodificador, e uma única amostra por regra constitui evidência
ruidosa. Mesmo assim, o contraste qualitativo é inconfundível: a decodificação gulosa
é determinística e cai em um ciclo repetitivo, enquanto todos os amostradores
produzem texto novo e sem laços a cada chamada. Na prática, combinar uma
temperatura moderada com truncamento top-$p$ ou min-$p$ equilibra bem fluência e
diversidade, servindo como padrão para geração aberta.

<!--en:0e60f4c1-->
## Avaliação e Custo

<!--en:9b628c08-->
### A Qualidade do Texto Gerado

<!--en:9abb864c-->
Além da inspeção visual de trechos isolados, como podemos comparar estratégias de decodificação
de forma sistemática? A perplexidade não responde a essa pergunta: a perplexidade avalia
o *modelo* em texto humano retido para teste, e não uma regra específica de decodificação, e
pontuar amostras geradas por sua própria verossimilhança sob o modelo coroaria tautologicamente
a maximização como vencedora, embora a amostragem troque deliberadamente verossimilhança
máxima por diversidade.

<!--en:dd3e4cc7-->
Diagnósticos automatizados ainda assim conseguem apontar modos concretos de falha. Para
quantificar a repetição, usamos *distinct-3* — a razão entre 3-gramas únicos e o total
de 3-gramas em uma continuação gerada, igual a 1 quando nenhuma sequência de três tokens se
repete e próxima de 0 quando o texto trava em um ciclo. A seguir, geramos
continuações de 100 tokens a partir de 20 prefixos aleatórios de validação de seis tokens sob
decodificação gulosa, busca em feixe ($w = 4$) e cada amostrador, reportando tanto a log-probabilidade
média por token sob o modelo quanto a média de distinct-3.

<!--en:853abca4-->
As duas métricas puxam nitidamente em direções opostas. Ambas as estratégias de maximização
alcançam log-probabilidade por token muito superior à de qualquer amostrador
(com a busca em feixe tipicamente superando por pouco a decodificação gulosa), mas suas pontuações
de distinct-3 despencam porque elas repetem a maior parte de seus 3-gramas. Todos os quatro amostradores
atingem distinct-3 próximo de 1, reproduzindo em escala reduzida exatamente a
contrapartida entre verossimilhança e diversidade documentada por
:citet:`Holtzman.Buys.Du.ea.2020`.

<!--en:7dceee42-->
Dentro da família de amostragem, a diversidade fica quase saturada nas quatro
regras, enquanto a log-probabilidade por token as separa claramente. A amostragem ancestral
pura ($\tau = 1$) incorre na menor log-probabilidade média (em torno de $-4$
nats por token), ao passo que os três amostradores truncados elevam substancialmente a
verossimilhança sem sacrificar o distinct-3. Em consonância com nossas contagens anteriores
de corte, o top-$p$ ($0.9$) fica mais próximo da amostragem pura por
reter o suporte mais amplo, enquanto o top-$k$ ($20$) e o min-$p$ ($0.05$) podam
de modo mais agressivo e elevam a log-probabilidade por token em cerca de um
nat inteiro — demonstrando diretamente que o truncamento da cauda funciona como esperado.

<!--en:b390c2f2-->
Métricas automáticas como distinct-3 são valiosas para detectar modos concretos de falha,
mas não conseguem medir coerência, factualidade ou estilo. Em última instância,
a geração aberta de texto é julgada por leitores humanos (ou avaliadores substitutos
calibrados), enquanto tarefas restritas com referências conhecidas, como a
tradução, podem ser medidas contra saídas de referência. Em suma, a perplexidade
orienta a seleção de *modelos*, ao passo que a preferência humana — ou benchmarks específicos da
tarefa — orienta a seleção de *decodificadores*.

<!--en:caeb89ac-->
### O Custo da Geração

<!--en:4b9d2b19-->
Como mantivemos `step_fn` sem estado para que pudesse encapsular qualquer modelo
autorregressivo, cada novo token gerado reexecuta a RNN sobre *todo* o prefixo,
fazendo uma continuação de $T$ tokens custar $O(T^2)$ atualizações de célula. A geração
autorregressiva também é intrinsecamente *sequencial*: diferentemente do treinamento com ensino forçado,
em que todas as posições são conhecidas de antemão, o token $t + 1$ não pode ser pontuado até que o
token $t$ tenha sido escolhido. Embora essa dependência sequencial seja fundamental,
o recálculo quadrático é completamente desnecessário em uma RNN: como o
estado oculto já resume o prefixo, transportar esse estado adiante de um
passo para o seguinte (como fazia `predict` na :numref:`sec_rnn-scratch`) reduz o custo
para exatamente uma atualização de célula por token, independentemente do comprimento da sequência.
Modelos sem estado recorrente evitam o mesmo recálculo armazenando em cache o que
calcularam para cada token passado, a um custo de memória que cresce com o
comprimento do prefixo (:numref:`chap_attention`).

<!--en:6b36e163-->
Computação constante e memória constante por token gerado constituem as vantagens
definidoras de eficiência dos modelos de linguagem recorrentes. Ainda assim, esse mesmo estado de
tamanho fixo é também o gargalo de nosso modelo, forçando tudo o que é lembrado do
prefixo a passar por apenas 128 números de ponto flutuante
(:numref:`subsec_rnn-constant-memory`). Nenhum truque de decodificação consegue extrair sutileza
de um modelo cujas distribuições do próximo token não capturam estrutura de longo
alcance — embora, como nossos decodificadores tratam o modelo puramente como uma caixa-preta,
todos os algoritmos desenvolvidos aqui se transfiram sem alteração para modelos muito mais fortes.

<!--en:b8e3a8a0-->
Com isso, a Parte *Fundamentos* chega ao fim — e encerra-se exatamente sobre uma fronteira
arquitetural nítida. Nossa RNN prevê texto um token por vez a custo
constante, mas utiliza efetivamente apenas os dois ou três últimos tokens de histórico
(:numref:`sec_rnn-scratch`) e, com gradientes que desvanecem em poucos
passos (:numref:`sec_bptt`), tem pouca chance de aprender a explorar muitos
mais. Dois caminhos seguem adiante a partir daqui.
O primeiro preserva um estado de tamanho fixo enquanto reprojeta a recorrência para que os
gradientes sobrevivam por horizontes longos (:numref:`chap_modern_rnn`). O segundo
abandona por completo a compressão em tamanho fixo, retendo representações de todos os
tokens passados e aplicando atenção diretamente sobre elas a um custo que cresce com o
comprimento da sequência — o mecanismo de *atenção* (:numref:`chap_attention`) no
cerne dos grandes modelos de linguagem modernos. Qualquer que seja a arquitetura subjacente,
os tokenizadores de subpalavras, a avaliação em bits por byte e os algoritmos de decodificação
deste capítulo transferem-se diretamente.

<!--en:30ac03ff-->
## Resumo

<!--en:afbbd661-->
A decodificação converte as distribuições do próximo token de um modelo de linguagem em sequências
concretas de tokens. Métodos de maximização buscam saídas de alta probabilidade: a decodificação
gulosa compromete-se localmente em cada passo e sofre tanto de miopia quanto de
laços repetitivos, enquanto a busca em feixe acompanha as $w$ melhores hipóteses com $w$ vezes
o custo (usando normalização por comprimento quando candidatas podem terminar cedo) e
se destaca em tarefas restritas com espaços estreitos de saída. Na geração
aberta, a amostragem preserva a diversidade natural, enquanto o escalonamento por temperatura
(:eqref:`eq_temperature`) e o truncamento da cauda via top-$k$, top-$p$ ou min-$p$
impedem que tokens improváveis da cauda desviem a geração — produzindo texto
que iguala a amostragem pura na diversidade distinct-3 enquanto permanece
substancialmente mais provável. Por fim, a perplexidade avalia modelos e não
decodificadores, e manter um estado oculto recorrente evita o recálculo de $O(T^2)$
da decodificação ingênua sem estado.

<!--en:2294243a-->
## Exercícios

<!--en:7ab29bc8-->
1. **Propriedades da busca em feixe.**
    1. Tome largura de feixe 2, o vocabulário de cinco tokens da
       :numref:`fig_beam-search` e três passos. Atribua probabilidades
       condicionais para as quais a busca em feixe não retorne a sequência
       mais provável de três tokens, e calcule as probabilidades de
       ambas as sequências. O que sua construção implica sobre como a busca
       em feixe pode deixar escapar a sequência mais provável?
    1. Qual é a menor largura de feixe que garante que a busca em feixe
       ao longo de $T$ passos retorne a mais provável entre todas as
       $|\mathcal{V}|^T$ sequências, qualquer que seja o modelo?
    1. Seja $w \leq |\mathcal{V}|$, e suponha que nenhum token de fim de sequência
       ocorra. Conte as chamadas a `step_fn` que `beam_search`
       realiza ao longo de $T$ passos. Conte também as chamadas que a busca exaustiva
       realiza ao avaliar cada prefixo uma única vez. Avalie ambas as contagens
       para $|\mathcal{V}| = 1{,}027$, $T = 50$ e $w = 4$.

<!--en:48af1f40-->
1. [code] **Normalização por comprimento.** Execute `beam_search` com $w = 4$ por até
   40 tokens após `'The Time Traveller'` e `'It seemed to me that'`.
   Passe o identificador do caractere de quebra de linha, `data.tokenizer.encode('\n')[0]`,
   como `eos_id`, e varie $\beta$ (o argumento `alpha`) em
   $\{0, 0.75, 1.5\}$. Compare os comprimentos e as log-probabilidades totais
   das candidatas vencedoras, e explique a tendência usando a :eqref:`eq_beam-search-score`.

<!--en:253af518-->
1. **Truncamento sob temperatura.** `sample_next` aplica todos os
   cortes à distribuição escalonada por temperatura $P_\tau$
   da :eqref:`eq_temperature`. Escreva a condição do min-$p$,
   $P_\tau(x \mid x_{<t}) \geq p_{\min} \max_{x'} P_\tau(x' \mid x_{<t})$, como
   uma condição sobre as probabilidades sem temperatura. Para a distribuição de cinco
   tokens 0.45, 0.25, 0.15, 0.10, 0.05, calcule os conjuntos que
   top-$k$ com $k = 2$, top-$p$ com $p = 0.85$ e min-$p$ com
   $p_{\min} = 0.5$ mantêm em $\tau = 2$. Qual das três regras mantém o
   mesmo conjunto em qualquer temperatura?

<!--en:12cbddb1-->
1. [code] **Top-$p$ contra min-$p$.** ● Em $\tau = 1.5$, faça uma varredura de $p$ no
   top-$p$ e de $p_{\min}$ no min-$p$ sobre uma grade de valores. Para cada
   configuração, gere continuações de 50 tokens para cinco prefixos à sua
   escolha e registre duas médias sobre os tokens gerados: o número
   de tokens mantidos pela regra e a log-probabilidade do token sorteado
   sob o modelo sem temperatura. Trace a segunda média em função da
   primeira, uma curva por regra. Qual regra sorteia tokens mais prováveis para
   o mesmo número médio de tokens mantidos? Compare seu achado com
   os de :citet:`Nguyen.Baker.Neo.ea.2025`.

<!--en:059c475b-->
1. [code] **Custo constante por token.** ● `step_fn` reexecuta a rede sobre
   todo o prefixo a cada token gerado, de modo que uma continuação de $T$
   tokens custa $O(T^2)$ atualizações de
   célula (:numref:`subsec_cost-of-generation`).
    1. Escreva um substituto com estado para `step_fn` que mantenha o estado
       oculto de `model.rnn` e consuma apenas o token mais recente, de modo que
       cada chamada realize uma única atualização de célula. Verifique que `generate` produz
       a mesma continuação gulosa com ambas as versões.
    1. Cronometre `generate` para 50, 200 e 800 tokens com ambas as versões.
       Estime a partir das razões como cada tempo cresce com o número de
       tokens, e explique eventuais desvios em relação ao crescimento quadrático e linear
       previsto pela contagem de atualizações de célula.
    1. Por que essa mesma substituição não se aplica diretamente a
       `beam_search`, e qual controle adicional a faria funcionar?

<!--en:53a0047d-->
[Discussões](https://d2l.discourse.group/t/338)

<!--en:e51f0e77-->
Decodificação e Geração<br>**busca gulosa · busca em feixe e normalização por comprimento · escalonamento por temperatura · amostragem top-k, por núcleo (top-p) e min-p · distinct-n e complexidade**

<!--en:382a8777-->
::: {.slide title="O Problema da Decodificação: 10¹⁵⁰ Continuações Candidatas"}

<!--en:6a8b1bbc-->
[Motivação e Espaço Combinatório de Busca]{.kicker}

<!--en:733a6174-->
- **A maximização global exata é intratável:** sobre nosso vocabulário BPE de 1027 tokens e um horizonte de 50 tokens, existem $1027^{50} > 10^{150}$ continuações — nenhum decodificador consegue enumerar a árvore de busca.

<!--en:487ca1bd-->
- **O dilema maximização vs. amostragem:** o argmax guloso prende rapidamente o gerador em laços determinísticos de repetição, ao passo que a amostragem sem poda sorteia tokens improváveis da cauda que desviam a geração.

<!--en:e8e02fea-->
::: {.slide title="Duas Famílias de Decodificadores: Maximização vs. Amostragem"}

<!--en:84ed5415-->
[Seleção de Decodificador Guiada pela Tarefa]{.kicker}

<!--en:425a8216-->
Decidir entre buscar uma sequência de alta probabilidade ou amostrar estocasticamente depende fundamentalmente da **entropia da tarefa-alvo**:

<!--en:f3c1f84e-->
- **Decodificadores de maximização (busca gulosa e em feixe):** aproximam $\operatorname*{argmax}_{x_{1:T}} P(x_{1:T})$. Ideais para **tarefas restritas de baixa entropia** (reconhecimento de fala, tradução automática, OCR), em que a entrada admite apenas uma faixa estreita de saídas corretas.

<!--en:c3b39c67-->
- **Decodificadores de amostragem truncada (temperatura, top-$k$, top-$p$, min-$p$):** remodelam ou podam a cauda pouco confiável de baixa probabilidade de $P(x_t \mid x_{<t})$ e sorteiam estocasticamente. Padrão na **geração aberta** (diálogo, escrita criativa), em que um modelo bem calibrado espalha massa entre muitas continuações válidas.

<!--en:06a3d771-->
::: {.slide title="Uma Interface de Logits do Próximo Token Independente de Modelo"}

<!--en:a4cfca2d-->
[Fronteira Unificada de Decodificação]{.kicker}

<!--en:fec58a6a-->
Todo algoritmo de decodificação nesta seção interage com nosso modelo de linguagem RNN treinado (`RNNLM`, $d = 512, h = 128$, perplexidade de validação $\approx 60$) exclusivamente por meio de uma função caixa-preta `step_fn(ids) -> logits` que retorna um vetor NumPy 1D de comprimento $|\mathcal{V}| = 1{,}027$:

<!--en:b9eb8441-->
- **Invariância de arquitetura e framework:** como `step_fn` recebe uma lista de IDs inteiros de tokens e retorna os logits do próximo token como um array NumPy, exatamente o mesmo código de decodificação aciona uma RNN, um modelo de espaço de estados ou um Transformer em qualquer framework.

<!--en:6d5809a0-->
::: {.slide title="Decodificação Gulosa e a Armadilha da Miopia"}

<!--en:7e9b065b-->
[Família de Maximização I: Busca Gulosa]{.kicker}

<!--en:bf9249cd-->
- **Uma chamada ao modelo por token:** determinística e rápida, comprometendo-se irreversivelmente com o token líder em cada passo.

<!--en:86283f26-->
- **Por que o argmax local é míope:** comprometer-se com $A$ no passo 1 ($0.50 > 0.40$) conduz a um passo 2 difuso ($0.50 \times 0.30 = 0.15$), podando o ramo $B$ cuja continuação confiante atinge $0.40 \times 0.90 = 0.36$ ($2.4\times$ maior).

<!--en:1840bcec-->
::: {.slide title="Degeneração Neural de Texto: Ciclos-Limite Determinísticos"}

<!--en:b898b6fc-->
[Por Que Gerações Gulosas Entram em Laço]{.kicker}

<!--en:6dff4cdc-->
Executar a decodificação gulosa por 50 tokens após `'The Time Traveller'` e `'It seemed to me that'` expõe seu segundo e ainda mais grave modo de falha — **laços repetitivos**:

<!--en:0beb3d70-->
- **Atratores determinísticos no espaço de estados:** em uma RNN autorregressiva sob decodificação gulosa, tanto $\mathbf{H}_t = g(\mathbf{H}_{t-1}, x_t)$ quanto $x_t = \operatorname*{argmax} \mathbf{O}_{t-1}$ são transformações determinísticas. Assim que a trajetória passa perto de um estado oculto visitado poucos tokens antes, ela fica matematicamente presa para sempre em um ciclo-limite periódico.

<!--en:86dc4ffd-->
- **Não é apenas artefato de uma RNN pequena:** o estudo de Holtzman et al. (2020) demonstrou a mesma **degeneração neural de texto** no GPT-2 Large (774M de parâmetros) sempre que texto aberto é decodificado por maximização de verossimilhança.

<!--en:c195cb3a-->
::: {.slide title="Busca em Feixe: Retendo as Top-w Hipóteses Parciais"}

<!--en:c03324e3-->
[Família de Maximização II: Busca em Feixe]{.kicker}

<!--en:086e105d-->
A **busca em feixe** atenua a miopia gulosa mantendo um feixe com os $w$ prefixos parciais mais bem pontuados em cada passo (em que a **largura de feixe** $w = 1$ recupera a busca gulosa e $w \to \infty$ aproxima a busca exaustiva):

<!--en:b8a8db5a-->
- **Laço de expansão e poda (largura $w = 2$, $|\mathcal{V}| = 5$):**
  1. **Passo 1:** mantém os $w = 2$ primeiros tokens mais prováveis ($A$ e $C$).
  2. **Passo 2:** expande cada feixe ativo sobre todos os $|\mathcal{V}|$ tokens ($w|\mathcal{V}| = 10$ candidatos), pontua pela log-probabilidade cumulativa $\log P(x_1) + \log P(x_2 \mid x_1)$ e poda de volta aos $w = 2$ melhores ($AB$ e $CE$).
  3. **Passo $T$:** o total de avaliações escala linearmente como $O(w|\mathcal{V}|T)$ ($5 + 10 + 10 = 25$ em vez de $|\mathcal{V}|^3 = 125$).

<!--en:552f8d43-->
::: {.slide title="Normalização por Comprimento para Feixes com Parada Antecipada"}

<!--en:67f853f9-->
[Comparando Hipóteses de Comprimento Variável]{.kicker}

<!--en:157714a7-->
- **Por que a log-verossimilhança bruta ($\beta = 0$) favorece saídas curtas:** todo termo $\log P \le 0$ é não positivo, de modo que acrescentar tokens reduz monotonicamente a log-probabilidade cumulativa e favorece `<eos>` prematuro.

<!--en:9943224d-->
- **Expoente interpolador $\beta \in [0, 1]$ (Wu et al., 2016):** $\beta \approx 0.75$ equilibra a verossimilhança cumulativa e a média por token ($\beta = 1$).

<!--en:2645036f-->
::: {.slide title="Implementando a Busca em Feixe Normalizada por Comprimento"}

<!--en:98121462-->
[Implementação do Zero e Avaliação]{.kicker}

<!--en:ea32d07b-->
No máximo $w$ extensões por feixe podem sobreviver, de modo que cada feixe mantém apenas seus $w$ melhores tokens:

<!--en:6a78f7c7-->
::: {.slide title="Implementando a Busca em Feixe Normalizada por Comprimento (cont.)"}

<!--en:98121462-2-->
[Implementação do Zero e Avaliação]{.kicker}

<!--en:68b42c71-->
- **Maior verossimilhança sob o modelo, repetição persistente:** ampliar o feixe de $w = 1 \to 4$ encontra continuações com maiores log-probabilidades (pontuações normalizadas menos negativas), mas a prosa aberta ainda colapsa em orações repetitivas.

<!--en:3fdbf6ef-->
::: {.slide title="Amostragem Ancestral e o Problema da Cauda Pouco Confiável"}

<!--en:43fe5c69-->
[Família de Amostragem: Motivação]{.kicker}

<!--en:27761e91-->
- **Por que a amostragem pura desvia (Holtzman et al., 2020):** o softmax atribui probabilidade positiva a todos os $|\mathcal{V}| = 1{,}027$ tokens. Após `'The Time Traveller'`, os 140–174 tokens mais prováveis detêm $90\%$ da massa; os demais $\sim 850$–890 tokens implausíveis da cauda dividem **até $10\%$ em cada passo**.

<!--en:9d242715-->
- **Falha composta em 50 passos:** com uma taxa de sorteio na cauda de $10\%$ por passo, apenas $(1 - 0.1)^{50} \approx 0.005$ das gerações de 50 tokens evitam sortear um token da cauda que desvie o contexto subsequente.

<!--en:a50fdd45-->
::: {.slide title="Escalonamento por Temperatura: Remodelando a Entropia do Softmax"}

<!--en:deed951b-->
[Controle de Amostragem I: Temperatura]{.kicker}

<!--en:4ddd5f76-->
O **escalonamento por temperatura** divide o vetor de logits $\mathbf{o} \in \mathbb{R}^{|\mathcal{V}|}$ por $\tau > 0$ antes de aplicar o softmax:

<!--en:09de5c76-->
- **Três regimes:** $\tau \to 0^+$ converge para o argmax guloso determinístico; $\tau = 1$ recupera a amostragem ancestral inalterada; $\tau > 1$ achata a distribuição rumo à uniforme (em $\tau = 2.0$, bytes da cauda quebram o inglês e até o UTF-8 válido).

<!--en:bfc1116f-->
- **Por que a temperatura isolada é pouco seletiva:** reduzir $\tau$ (por exemplo, $\tau = 0.5$) suprime a cauda pouco confiável apenas ao esmagar simultaneamente a diversidade entre os 3–5 tokens plausíveis do topo.

<!--en:01ad918e-->
::: {.slide title="Três Regras de Truncamento da Cauda: Top-k, Top-p e Min-p"}

<!--en:d439d5db-->
[Controle de Amostragem II: Truncamento da Cauda]{.kicker}

<!--en:e83c25f2-->
Em vez de distorcer a cabeça da distribuição, **amostradores truncados** ordenam os tokens em ordem decrescente $P(x_{(1)}) \ge P(x_{(2)}) \ge \cdots \ge P(x_{(|\mathcal{V}|)})$, zeram tudo além de uma posição de corte $K$, renormalizam a cabeça sobrevivente e amostram:

<!--en:c37bbcaf-->
| Regra de truncamento | Conjunto de suporte sobrevivente $\mathcal{S}$ | Distribuição ilustrativa $(0.45, 0.25, 0.15, 0.10, 0.05)$ | Adaptação à entropia do modelo |

<!--en:ac77fc54-->
| **Top-$k$** (Fan et al., 2018) | Contagem fixa: $\{x_{(1)}, \ldots, x_{(k)}\}$ | $k = 2 \implies \{0, 1\}$ (massa $0.70$) | **Nenhuma (rígida):** mantém $k$ tokens quer a entropia seja quase $0$, quer seja alta |

<!--en:28486a6e-->
| **Top-$p$ / núcleo** (Holtzman et al., 2020) | Menor cabeça com $\sum_{i=1}^K P(x_{(i)}) \ge p$ | $p = 0.80 \implies \{0, 1, 2\}$ (massa acum. $0.85 \ge 0.80$) | **Massa cumulativa:** encolhe quando concentrada, alarga quando achatada |

<!--en:3e64fabe-->
| **Min-$p$** (Nguyen et al., 2025) | Piso relativo: $\{x : P(x) \ge p_{\min}\,P(x_{(1)})\}$ | $p_{\min} = 0.50 \implies P(x) \ge 0.225 \implies \{0, 1\}$ | **Relativa ao líder:** escala o limiar diretamente com a confiança máxima $P(x_{(1)})$ |

<!--en:f65aa0b3-->
::: {.slide title="Um Amostrador Componível Unificado em Quinze Linhas"}

<!--en:c8bf2621-->
[Implementação do Zero]{.kicker}

<!--en:bc8537c5-->
Cada regra reduz-se a escolher quantos tokens ordenados da cabeça `keep` sobrevivem à renormalização:

<!--en:76185249-->
::: {.slide title="Um Amostrador Componível Unificado em Quinze Linhas (cont.)"}

<!--en:c8bf2621-2-->
[Implementação do Zero]{.kicker}

<!--en:0d683c4f-->
::: {.slide title="Visão Geométrica dos Cortes em um Modelo Treinado"}

<!--en:15f6d797-->
[Visualizando o Truncamento em Eixos Log–Log]{.kicker}

<!--en:2d78347d-->
Traçar em eixos log–log as probabilidades ordenadas do próximo token de nossa RNN treinada após `'The Time Traveller'` confere a cada regra de truncamento um significado geométrico claro:

<!--en:3ce6ad75-->
- **Estrutura cabeça vs. cauda:** as probabilidades decaem suavemente ao longo das posições $1\text{--}100$ ($\approx 0.1 \to 10^{-3}$) antes de despencar em uma cauda ruidosa de 900 tokens.

<!--en:00c3c71b-->
- **Cortes verticais vs. horizontais:**
  - **Top-$k$ ($k = 20$, tracejado magenta):** barreira vertical fixa na posição 20.
  - **Top-$p$ ($p = 0.9$, verde):** barreira vertical posicionada dinamicamente onde a área acumulada atinge $90\%$.
  - **Min-$p$ ($p_{\min} = 0.05$, vermelho):** piso horizontal em $5\%$ do pico de posição 1 ($0.05\,P(x_{(1)})$); tudo abaixo da barra é podado.

<!--en:ccb91191-->
::: {.slide title="Como Cortes Adaptativos Respondem à Confiança do Modelo"}

<!--en:a769b164-->
[Contextos Concentrados vs. Incertos]{.kicker}

<!--en:03b551d9-->
Comparar o prefixo incerto `'The Time Traveller'` com o prefixo altamente previsível `'The Time'` (seguido por `' Traveller'` em 11 de 13 ocorrências na novela) evidencia como os três cortes se comportam em diferentes regimes de entropia:

<!--en:4d43d74a-->
- **Quando o modelo está confiante (`'The Time'`, $P_{\max}$ alta):** top-$k = 20$ admite indevidamente 19 tokens improváveis, enquanto tanto top-$p$ quanto min-$p$ se contraem para apenas poucos candidatos.

<!--en:ade848a3-->
- **Quando o modelo está incerto (`'The Time Traveller'`, cabeça achatada):** para acumular $90\%$ da massa de probabilidade, **top-$p = 0.9$ precisa manter cerca de 140–175 tokens, avançando fundo na cauda**, ao passo que **min-$p = 0.05$ mantém apenas tokens até $20\times$ abaixo do líder** (entre cerca de 10 e 30 escolhas plausíveis).

<!--en:5bd961bb-->
::: {.slide title="Geração Lado a Lado entre Estratégias de Decodificação" layout="tall-output"}

<!--en:3661dca8-->
[Comparação Qualitativa de Gerações]{.kicker}

<!--en:ad606adc-->
Gerar continuações de 50 tokens a partir de `'The Time Traveller'` sob decodificação gulosa, amostragem pura ($\tau = 1$) e nossos três amostradores truncados evidencia de imediato o ganho qualitativo:

<!--en:16aa8159-->
- **Rompendo o ciclo sem ruído da cauda:** a decodificação gulosa trava em um laço determinístico, a amostragem pura com $\tau = 1$ ocasionalmente tropeça em junções implausíveis de subpalavras, e `top-k=20`, `top-p=0.9` e `min-p=0.05` geram todos continuações diversas e sem laços.

<!--en:4978ff99-->
::: {.slide title="Quantificando Verossimilhança vs. Diversidade (Distinct-3)"}

<!--en:dee4a510-->
[Benchmark Sistemático em 20 Prompts]{.kicker}

<!--en:2be1a899-->
Para quantificar a contrapartida entre **verossimilhança sob o modelo** (log-probabilidade média por token gerado) e **diversidade lexical**, medimos **$\textrm{distinct-}3$** (a razão entre 3-gramas únicos e o total de 3-gramas, em que $1.00$ indica zero repetição) ao longo de 20 gerações aleatórias de 100 tokens:

<!--en:ff1fb113-->
- **O colapso da maximização:** a busca gulosa e a busca em feixe ($w = 4$) alcançam a maior log-probabilidade por token ($\approx -1.5$ a $-2.2$ nats, com o feixe acima da gulosa), mas suas pontuações de `distinct-3` desabam ($\approx 0.15\text{--}0.30$) porque mais de $70\%$ de sua saída consiste em 3-gramas repetidos.

<!--en:81167cad-->
- **O ponto ótimo da amostragem truncada:** a amostragem pura ($\tau = 1$) atinge `distinct-3` $\approx 0.99$, mas sofre com baixa verossimilhança ($\approx -4.0$ nats); `top-k=20` e `min-p=0.05` preservam diversidade quase idêntica (`distinct-3` $\approx 0.97\text{--}0.99$) enquanto elevam a log-probabilidade por token em um nat inteiro ($\approx -2.9$ nats).

<!--en:632b4a2f-->
::: {.slide title="Por Que a Perplexidade Avalia Modelos, e Não Decodificadores"}

<!--en:943cfd09-->
[Separando Qualidade do Modelo e Escolha do Decodificador]{.kicker}

<!--en:9f904d20-->
Uma armadilha comum na modelagem de linguagem consiste em tentar usar a perplexidade (ou a log-verossimilhança do texto gerado sob o modelo) para classificar algoritmos de decodificação:

<!--en:87baffb2-->
- **A perplexidade avalia o modelo em texto humano:** $\textrm{PPL} = \exp(-\frac{1}{T}\sum_t \log P(x_t \mid x_{<t}))$ mede quanta massa de probabilidade as distribuições do modelo atribuem a **trechos reais retidos para teste** — antes que qualquer decodificador seja chamado.

<!--en:59ed3865-->
- **Por que a verossimilhança do texto gerado é tautológica:** pontuar saídas geradas por $\frac{1}{T}\sum_t \log P(\hat{x}_t \mid \hat{x}_{<t})$ sempre coroará a busca gulosa ou em feixe como “vencedora”, mesmo quando o texto resultante é um laço degenerado (`"and the time traveller and the time traveller..."`).

<!--en:72463ab3-->
- **Avaliação adequada de decodificadores:** use diagnósticos superficiais (`distinct-n`, taxa de repetição) para detectar degeneração, métricas com referência (BLEU, COMET, WER) em tarefas restritas e preferência humana cega (ou juízes calibrados) na geração aberta.

<!--en:28fc4d68-->
::: {.slide title="Complexidade na Inferência: Sem Estado O(T²) vs. em Cache O(T)"}

<!--en:372b3dfb-->
[Custo de Sistemas da Geração Autorregressiva]{.kicker}

<!--en:c61c7b41-->
- **Reavaliação sem estado do prefixo (`step_fn(ids)`):** reexecutar a rede sobre $x_{1:t}$ no passo $t$ realiza $\sum_{t=1}^T t = O(T^2)$ atualizações de célula.

<!--en:88289b0e-->
- **Transporte recorrente com estado (`predict`):** passar $\mathbf{H}_{t-1} \in \mathbb{R}^h$ adiante custa **1 atualização de célula por token** ($O(T)$ no total) e um estado fixo de $512$ bytes em qualquer comprimento de sequência.

<!--en:1e1e25d2-->
- **Próximo horizonte (Capítulos §{num:chap_attention}–§{num:chap_modern_rnn}):** aprimorar $\mathbf{H}_t$ com portas/SSMs para que os gradientes sobrevivam em espaço $O(1)$ (§{chap_modern_rnn}), ou reter todos os vetores K/V passados via autoatenção com custo de memória $O(T)$ (§{chap_attention}–§{num:chap_transformers}).

<!--en:c7f49bfa-->
::: {.slide title="Teste de Conceitos: Busca em Feixe, Cortes e Complexidade"}

<!--en:929b7671-->
[Teste de Conceitos]{.kicker}

<!--en:0cb208d9-->
Teste seu domínio dos algoritmos de decodificação e de suas propriedades computacionais:

<!--en:a02a797a-->
1. **Avaliações de função na busca em feixe:** com tamanho de vocabulário $|\mathcal{V}| = 1{,}027$, comprimento de geração $T = 50$ e largura de feixe $w = 4$ (supondo ausência de `<eos>` antecipado), quantas vezes `beam_search` chama `step_fn` ao longo dos 50 passos, em comparação com a busca exaustiva sobre todas as $|\mathcal{V}|^T$ sequências?

<!--en:b0675967-->
2. **Top-$p$ vs. min-$p$ em uma distribuição concentrada:** suponha que no passo $t$ o token líder tenha probabilidade $P(x_{(1)}) = 0.95$, o segundo colocado tenha $P(x_{(2)}) = 0.04$ e os 1025 tokens restantes dividam $0.01$. Quais tokens exatos sobrevivem sob (a) top-$p$ com $p = 0.90$ contra (b) min-$p$ com $p_{\min} = 0.05$?

<!--en:bdbca0f0-->
3. **Invariância dos cortes à temperatura:** `sample_next` aplica top-$k$, top-$p$ e min-$p$ *após* o escalonamento por temperatura $P_\tau(x) \propto P(x)^{1/\tau}$. Qual das três regras mantém **exatamente o mesmo conjunto de suporte de tokens** em toda temperatura $\tau > 0$?

<!--en:ff395747-->
::: {.slide title="Teste de Conceitos: Busca em Feixe, Cortes e Complexidade (Respostas)"}

<!--en:929b7671-2-->
[Teste de Conceitos]{.kicker}

<!--en:557b98b6-->
**Respostas:**

<!--en:3491b2b0-->
1. **`beam_search` realiza $1 + 49 \times 4 = 197$ chamadas a `step_fn`** (1 chamada no prompt inicial no passo 1, seguida de $w = 4$ chamadas por passo nos passos $2, \ldots, 50$, pontuando $1027 + 49 \times 4 \times 1027 = 202{,}319$ extensões candidatas), contra $> 10^{150}$ sequências na busca exaustiva.

<!--en:3ed3a13a-->
2. **(a) Top-$p$ ($p = 0.90$) mantém apenas $1$ token ($x_{(1)}$)** porque $0.95 \ge 0.90$ já supera o limiar, agindo de forma puramente gulosa e excluindo o segundo colocado de $4\%$. **(b) Min-$p$ ($p_{\min} = 0.05$) mantém $1$ token ($x_{(1)}$)** pois o corte é $0.05 \times 0.95 = 0.0475 > 0.04$ (ou mantém $x_{(2)}$ também sempre que $P(x_{(2)}) \ge 0.0475$).

<!--en:d384d9c4-->
3. **O top-$k$ é invariante a $\tau > 0$:** como $p \mapsto p^{1/\tau}$ é estritamente crescente para todo $\tau > 0$, ela preserva a ordenação por posição de todos os tokens, de modo que os $k$ primeiros tokens nunca mudam (ao passo que top-$p$ e min-$p$ alteram o tamanho do suporte conforme $\tau$ achata ou concentra a distribuição).

<!--en:6f976ef6-->
::: {.slide title="Resumo: Comparação das Estratégias de Decodificação"}

<!--en:408fcbdb-->
[Principais Conclusões da Seção]{.kicker}

<!--en:a28594fa-->
| Estratégia | Regra de seleção / truncamento | Hiperparâmetro principal | Adaptação à forma da distribuição | Chamadas por passo | Caso de uso principal e modo de falha |

<!--en:88b79d39-->
| **Decodificação gulosa** | $x_t = \operatorname*{argmax}_{x} P(x \mid x_{<t})$ | Nenhum ($\tau = 0$) | Pico único determinístico | $1$ | Baseline rápido; míope e trava em laços determinísticos de repetição |

<!--en:92908a68-->
| **Busca em feixe** | Mantém top-$w$ prefixos por $\frac{1}{T^\beta}\sum \log P$ | Largura $w$, exp. compr. $\beta \approx 0.75$ | Acompanha $w$ caminhos em paralelo | $w$ | Padrão em tarefas restritas (MT, ASR); ainda entra em laço em texto aberto |

<!--en:891be1ca-->
| **Amostragem com temperatura** | Amostra $P_\tau(x) \propto \exp(o_x / \tau)$ | Temperatura $\tau > 0$ | Concentra ($\tau < 1$) ou achata ($\tau > 1$) uniformemente | $1$ | Remodela a entropia globalmente; resfriar a cauda destrói diversidade no topo |

<!--en:d211dd93-->
::: {.slide title="Resumo: Comparação das Estratégias de Decodificação (cont.)"}

<!--en:408fcbdb-2-->
[Principais Conclusões da Seção]{.kicker}

<!--en:a28594fa-2-->
| Estratégia | Regra de seleção / truncamento | Hiperparâmetro principal | Adaptação à forma da distribuição | Chamadas por passo | Caso de uso principal e modo de falha |

<!--en:de4e8616-->
| **Amostragem top-$k$** | Amostra das $k$ primeiras posições de $P_\tau$ | Contagem $k \in \{1, \ldots, \lvert\mathcal{V}\rvert\}$ | **Tamanho fixo $k$** independentemente da confiança | $1$ | Corta a cauda após a posição $k$; admite $k-1$ tokens ruins quando concentrada |

<!--en:f6e50e7f-->
| **Top-$p$ (núcleo)** | Menor cabeça com $\sum_{i=1}^K P_\tau(x_{(i)}) \ge p$ | Massa cumulativa $p \in (0, 1)$ (ex.: $0.9$) | **Adaptativa à massa** (encolhe se concentrada, alarga se achatada) | $1$ | Adapta-se à entropia; pode incluir centenas de tokens da cauda em $\tau$ alta |

<!--en:34b4d761-->
| **Amostragem min-$p$** | Mantém $\{x : P_\tau(x) \ge p_{\min} P_\tau(x_{(1)})\}$ | Piso relativo $p_{\min}$ (ex.: $0.05$) | **Adaptativa à confiança** (escala diretamente com a líder $P_{\max}$) | $1$ | Robusta entre temperaturas; impede distribuições achatadas de varrerem a cauda |
