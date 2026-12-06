<!--en:955d8db8-->
# Códigos, Compressão e Perplexidade

<!--en:b529caba-->
Na :numref:`sec_mdl-information_theory`, interpretamos a entropia e a entropia cruzada como comprimentos médios de palavras-código, sugerindo que um modelo que atinja perda de $x$ bits por símbolo deveria comprimir um texto em aproximadamente $x$ bits por símbolo. Contudo, verificamos essa afirmação apenas para uma fonte conveniente cujas surpresas calhavam de ser números inteiros de bits; nunca construímos um código para qualquer outra distribuição. Enquanto não construirmos de fato tal código, a conexão entre perda logarítmica e tamanho de arquivo permanece uma analogia. Esta seção fecha essa lacuna respondendo a duas perguntas: podemos construir um código cujo comprimento iguale a perda logarítmica de um modelo, e quão perto os compressores práticos chegam desse limite?

<!--en:ba75c91c-->
Os compressores do dia a dia já antecipam a resposta. Tome *The Time Machine*, o romance da :numref:`sec_text-sequence`, limpo para 173 428 caracteres sobre um alfabeto de 27 símbolos (as 26 letras minúsculas mais o espaço). O compressor de uso geral `zlib`, que substitui cadeias repetidas por referências retroativas e depois codifica símbolos individualmente, armazena o texto em $2.84$ bits por caractere. Em contrapartida, um minúsculo modelo de contagem que prevê cada caractere a partir dos três caracteres anteriores, atualizando suas contagens à medida que lê, comprime o mesmo texto em $2.55$ bits por caractere. Prever melhor produz um arquivo menor, e esta seção explica por quê. Uma vez que um código transforma perda logarítmica em tamanho de arquivo, uma perda como os $1.2$ nats por caractere da introdução do capítulo torna-se uma taxa concreta de armazenamento, e comparar dois modelos torna-se tão direto quanto comparar o tamanho dos arquivos que eles produzem.

<!--en:a6359cbd-->
Construímos esse resultado em quatro etapas. Primeiro, perguntamos quão curtas podem ser as palavras-código quando um receptor precisa decodificar um fluxo binário sem separadores entre símbolos. Segundo, medimos a penalidade de obrigar cada palavra-código a usar um número inteiro de bits e construímos um código de fluxo que evita pagar essa penalidade em todo símbolo. Terceiro, passamos ao texto real, em que cada caractere depende do passado, para descobrir quão curto um arquivo pode chegar a ser e como o custo de aprender um modelo entra no tamanho total. Por fim, conectamos esses comprimentos de código à perplexidade, a métrica reportada pelos modelos de linguagem em texto de avaliação. Ao longo de toda a seção trabalhamos em bits em vez de nats, pois palavras-código são sequências binárias; lembre-se de que $x$ bits equivalem a $x \ln 2$ nats.

<!--en:6ef38913-->
Além das importações padrão do livro, precisamos de `re` para o pré-processamento do texto e de `zlib` como nosso compressor de referência.

<!--en:d5e24735-->
## Códigos de Símbolos

<!--en:64cdf60f-->
Comecemos pelo problema de comunicação mais simples. Um transmissor observa um fluxo de símbolos sorteados independentemente de uma distribuição $P$ sobre $k$ resultados e deve transmiti-los como uma única cadeia binária sem separadores entre símbolos, enquanto o receptor precisa recuperar a sequência original sem ambiguidade.

<!--en:bf141446-->
### Códigos de Prefixo e a Desigualdade de Kraft

<!--en:4691b3f7-->
Em um código de símbolos, associa-se a cada resultado $i$ uma cadeia binária, sua *palavra-código*, de comprimento $\ell_i$. Como pode o receptor saber onde termina uma palavra-código e começa a seguinte sem um delimitador? A garantia mais simples é que nenhuma palavra-código seja prefixo de outra; um código assim é chamado de *livre de prefixo* ou simplesmente *código de prefixo*. Números de telefone seguem a mesma regra: assim que os dígitos discados coincidem com um número válido, nenhum número mais longo começa com aquela mesma sequência, de modo que a central sabe imediatamente que a discagem terminou. Para quatro símbolos, o código $0, 10, 110, 111$ é livre de prefixo, e o fluxo recebido `110010111` só pode ser segmentado de uma única maneira, como `110|0|10|111`.

<!--en:5f326970-->
![O código livre de prefixo $0, 10, 110, 111$ visto como árvore binária. Cada palavra-código é o caminho da raiz até uma folha (aresta esquerda $0$, aresta direita $1$), e nenhuma palavra-código atravessa outra. Uma folha na profundidade $\ell$ consome uma fração $2^{-\ell}$ da árvore; aqui as quatro folhas esgotam todo o orçamento, $2^{-1} + 2^{-2} + 2^{-3} + 2^{-3} = 1$. Os símbolos $a, b, c, d$ e suas probabilidades pertencem à fonte diádica da seção anterior.](../img/mdl-it-kraft-tree.svg)

<!--en:e86777f8-->
Visualizar um código de prefixo como uma árvore binária (:numref:`fig_mdl-kraft-tree`) revela de imediato a restrição sobre os comprimentos das palavras-código. Uma palavra-código de comprimento $\ell$ termina em uma folha de profundidade $\ell$ e elimina todos os descendentes abaixo dela, consumindo uma fração $2^{-\ell}$ da árvore inteira. Como palavras-código distintas não podem se sobrepor, as frações que consomem precisam caber dentro de uma única árvore — um orçamento total igual a $1$ —, o que torna caras as palavras-código curtas. Os comprimentos $(1, 2, 3, 3)$ da figura gastam $\tfrac12 + \tfrac14 + \tfrac18 + \tfrac18 = 1$, esgotando toda a árvore. Já quatro palavras-código de comprimento $1$ exigiriam um orçamento igual a $2$, o que é impossível, pois só existem duas cadeias binárias de comprimento $1$. Os comprimentos $(1, 2, 4)$ gastam $\tfrac12 + \tfrac14 + \tfrac1{16} = 0.8125$ e cabem com folga, por exemplo como $0, 10, 1100$.

<!--en:7f131411-->
A mesma árvore descreve também uma estratégia para o jogo de perguntas de sim ou não da :numref:`sec_mdl-information_theory`. Cada nó interno faz uma pergunta binária, e cada palavra-código registra a sequência de respostas que conduz a um símbolo. Tomando $0$ para sim, o código $0, 10, 110, 111$ pergunta “É o primeiro símbolo?”, depois “É o segundo?” e então “É o terceiro?”. A seção anterior usou $1$ para sim e obteve a imagem espelhada, $1, 01, 001, 000$.

<!--en:c86975af-->
**Proposição (desigualdade de Kraft).** *Existe um código binário livre de prefixo com comprimentos de palavras-código $\ell_1, \ldots, \ell_k$ se e somente se*

<!--en:b2696b2c-->
**Demonstração.** Associe cada palavra-código binária $c$ de comprimento $\ell$ ao intervalo semiaberto $[0.c,\, 0.c + 2^{-\ell})$, formado por todos os números reais em $[0, 1)$ cuja expansão binária começa com $c$. Por exemplo, a palavra-código $10$ corresponde a $[0.10_2, 0.11_2) = [\tfrac{1}{2},
\tfrac{3}{4})$, de largura $2^{-2}$. Na :numref:`fig_mdl-kraft-tree`, esse intervalo representa a folha de $b$ junto com toda a subárvore podada abaixo dela. Quaisquer dois intervalos *diádicos* desse tipo são encaixados ou disjuntos: se $c$ é prefixo de $c'$, todo número que começa com $c'$ também começa com $c$, logo os intervalos são encaixados; caso contrário, $c$ e $c'$ diferem em alguma posição dentro do menor comprimento, de modo que nenhum número pode começar com ambos e os intervalos são disjuntos. Um código livre de prefixo corresponde, portanto, a intervalos disjuntos dentro de $[0, 1)$, cuja largura total $\sum_i 2^{-\ell_i}$ pode ser no máximo $1$.

<!--en:4f90e716-->
Reciprocamente, suponha que os comprimentos satisfaçam a :eqref:`eq_mdl-kraft`. Ordene-os em ordem não decrescente, $\ell_1 \leq \cdots \leq \ell_k$, e disponha intervalos de largura $2^{-\ell_i}$ lado a lado a partir de $0$. O $i$-ésimo intervalo começa em $s_i = \sum_{m < i} 2^{-\ell_m}$ e termina em $s_i + 2^{-\ell_i} \leq 1$. Como todo comprimento anterior satisfaz $\ell_m \leq \ell_i$, cada parcela $2^{-\ell_m}$ em $s_i$ é um múltiplo inteiro de $2^{-\ell_i}$ e, portanto, o próprio $s_i$ é um múltiplo inteiro de $2^{-\ell_i}$. Assim, o $i$-ésimo intervalo é exatamente o intervalo diádico da palavra-código formada pelos primeiros $\ell_i$ dígitos binários de $s_i$. Como esses intervalos são disjuntos, a primeira parte da demonstração garante que nenhuma palavra-código é prefixo de outra. $\blacksquare$

<!--en:d699db34-->
Cabe notar que o orçamento de Kraft não é mero artefato de exigirmos códigos livres de prefixo. Um código é dito *unicamente decodificável* se toda concatenação de palavras-código puder ser segmentada de uma única maneira, mesmo que algumas palavras-código sejam prefixos de outras. McMillan demonstrou que todo código unicamente decodificável ainda precisa satisfazer a :eqref:`eq_mdl-kraft` :cite:`McMillan.1956` (Exercício :exref:`ex_mdl-coding-compression-mcmillan`). Assim, qualquer conjunto de comprimentos alcançável por um código unicamente decodificável já é alcançável por um código de prefixo, de modo que restringir nossa atenção aos códigos de prefixo não acarreta perda alguma.

<!--en:d56e45b1-->
### Comprimentos de Shannon e o Limite de Entropia

<!--en:d4dd8c9a-->
Conhecido o orçamento, podemos perguntar agora quais comprimentos de palavras-código minimizam o comprimento esperado $\mathbb{E}[\ell] = \sum_i p_i \ell_i$. Símbolos frequentes claramente merecem palavras-código mais curtas, mas atribuir uma palavra-código de comprimento $1$ já consome metade de todo o orçamento de Kraft.

<!--en:dd4cb698-->
Para encontrar o equilíbrio ideal, relaxemos temporariamente a restrição a inteiros e tratemos os comprimentos $\ell_i$ como números reais. Deixar orçamento sem uso nunca ajuda, pois encurtar qualquer palavra-código reduz estritamente $\mathbb{E}[\ell]$, de modo que o ótimo precisa satisfazer $\sum_i 2^{-\ell_i} = 1$. Pelo método dos multiplicadores de Lagrange para otimização com restrições de igualdade (:numref:`subsec_mdl-lagrange`), o gradiente do objetivo deve ser proporcional ao gradiente da restrição no ponto de mínimo. A derivada de $\mathbb{E}[\ell]$ em relação a $\ell_i$ é $p_i$, enquanto a derivada de $\sum_i 2^{-\ell_i}$ é $-2^{-\ell_i}\ln 2$. Logo, $2^{-\ell_i} = c\, p_i$ para uma mesma constante $c$ em todo $i$. Somar ambos os lados sobre $i$ força $c = 1$, fornecendo os comprimentos reais ótimos e o comprimento esperado resultante:

<!--en:459e951b-->
O comprimento ideal de cada símbolo é simplesmente sua *surpresa* $\log_2(1/p_i)$, a autoinformação da :numref:`sec_mdl-information_theory` medida em bits, e o comprimento esperado resultante é a entropia binária $H_2(P)$. Naturalmente, palavras-código reais precisam ter comprimentos inteiros. Para a fonte diádica $P = (\tfrac12, \tfrac14, \tfrac18, \tfrac18)$, as surpresas $1, 2, 3, 3$ já são inteiras, de modo que o código da :numref:`fig_mdl-kraft-tree` atinge $\mathbb{E}[\ell] = 1.75$ bits $= H_2(P)$ sem desperdício algum. Para $P = (0.6, 0.3, 0.1)$, a primeira distribuição do par recorrente deste capítulo, as surpresas são $0.74$, $1.74$ e $3.32$ bits. Arredondar cada uma para cima até o próximo inteiro produz os *comprimentos de Shannon* $1, 2, 4$, exatamente o perfil que cabia com folga na árvore binária. Sua soma de Kraft é $0.8125$ e seu comprimento esperado é $\mathbb{E}[\ell] = 0.6 + 0.6 + 0.4 = 1.6$ bits, em comparação com $H_2(P) = 1.295$.

<!--en:05aed058-->
Mesmo escolhendo comprimentos inteiros com cuidado, nenhum código de prefixo pode superar a entropia, e os comprimentos de Shannon jamais a excedem em mais de um bit. Ambos os limites decorrem de uma única identidade da :numref:`sec_mdl-information_theory`, a decomposição da entropia cruzada, reescrita aqui em bits (em que o subscrito $2$ e o sobrescrito $(2)$ indicam logaritmos na base $2$). A perda logarítmica esperada de um modelo $Q$ em dados sorteados de $P$ separa-se na entropia de $P$ mais a divergência de Kullback–Leibler de $P$ para $Q$:

<!--en:ede2f048-->
Aqui, a não negatividade da divergência KL é a desigualdade de Gibbs: nenhum modelo consegue obter perda logarítmica esperada menor do que a verdadeira entropia da fonte, valendo a igualdade apenas quando $Q = P$. Para nosso par recorrente, $P = (0.6, 0.3,
0.1)$ e $Q = (0.2, 0.5, 0.3)$, as três grandezas valem $1.867 = 1.295 + 0.571$ bits (a menos de arredondamento na última casa decimal).

<!--en:e8739e72-->
**Proposição (a entropia limita o comprimento do código).** *Seja $P$ uma distribuição com $p_i > 0$ para todo $i$ (símbolos de probabilidade zero não precisam de palavra-código). Todo código binário livre de prefixo satisfaz $\mathbb{E}[\ell] \geq H_2(P)$, com igualdade se e somente se $p_i = 2^{-\ell_i}$ para todo $i$. Reciprocamente, o* código de Shannon *com comprimentos $\ell_i = \lceil \log_2 (1/p_i) \rceil$ é livre de prefixo e satisfaz $\mathbb{E}[\ell] < H_2(P) + 1$.*

<!--en:80da588d-->
**Demonstração.** Para o limite inferior, comparamos o código com a distribuição de probabilidade que ele define implicitamente. Seja $Z = \sum_i 2^{-\ell_i}$, que satisfaz $Z \leq 1$ pela desigualdade de Kraft, e defina a distribuição normalizada $q_i = 2^{-\ell_i}/Z$. Isolar $\ell_i$ fornece $\ell_i = -\log_2 q_i - \log_2 Z$, e tomar a esperança sob $P$ resulta em

<!--en:d9cab754-->
Ambas as parcelas excedentes são não negativas: $D_{\textrm{KL}}^{(2)}(P \| Q) \geq 0$ pela desigualdade de Gibbs, e $-\log_2 Z \geq 0$ porque $Z \leq 1$. A igualdade exige que ambas se anulem, isto é, $Q = P$ e $Z = 1$, ou equivalentemente $p_i = 2^{-\ell_i}$ para todo $i$. Para o limite superior, os comprimentos de Shannon satisfazem $2^{-\ell_i} \leq p_i$, logo $\sum_i 2^{-\ell_i} \leq \sum_i p_i = 1$; eles passam, portanto, no teste de Kraft e definem um código de prefixo válido. Como cada função teto acrescenta estritamente menos de um bit, temos $\ell_i < \log_2(1/p_i) + 1$, e tomar a média sob $P$ fornece $\mathbb{E}[\ell] < H_2(P) + 1$. $\blacksquare$

<!--en:48a72520-->
A identidade da :eqref:`eq_mdl-code-length-decomp` é ainda mais informativa do que o limite que estabelece: mostra que um código de prefixo só pode desperdiçar bits de duas maneiras — implicando uma distribuição $Q$ diferente de $P$, ou deixando parte do orçamento de Kraft sem gastar ($Z < 1$). Para nossa distribuição recorrente $P$, o código de Shannon desperdiça $1.6 - 1.295 = 0.305$ bits por símbolo, dos quais apenas $0.005$ bits vêm do descasamento de distribuição, enquanto $0.300$ bits vêm de orçamento não utilizado.

<!--en:0c4d7300-->
Juntas, as duas partes da proposição enquadram o comprimento esperado ótimo de qualquer código de símbolos entre $H_2(P)$ e $H_2(P) + 1$ bits. Trata-se exatamente do limite para o número esperado de perguntas de sim ou não prometida na :numref:`sec_mdl-information_theory`. O piso de entropia só é atingido quando todas as probabilidades são potências exatas de $\tfrac12$.

<!--en:8ff84aed-->
Quanto dessa sobrecarga de um bit um código de símbolos mais inteligente consegue recuperar? O algoritmo de Huffman :cite:`Huffman.1952` constrói um código de prefixo ótimo fundindo repetidamente os dois símbolos menos prováveis em um único símbolo combinado (Exercício :exref:`ex_mdl-coding-compression-huffman`), sendo o codificador de símbolos usado dentro do `zlib`. Em nossa distribuição recorrente $P$, o algoritmo de Huffman escolhe os comprimentos $1, 2, 2$ e obtém média de $1.4$ bits, apenas $0.1$ bit acima da entropia, eliminando dois terços do desperdício do código de Shannon. Ainda assim, mesmo um código ótimo de símbolos esbarra em uma barreira inevitável: nenhuma palavra-código pode ter menos de $1$ bit e, em uma fonte fortemente assimétrica, esse piso de um bit engole quase toda a economia possível.

<!--en:2f06cde1-->
Considere uma fonte que emite `a` com probabilidade $0.9$ e `b` com probabilidade $0.1$. Sua entropia é de $0.47$ bits por símbolo, e cada `a` carrega apenas $\log_2(1/0.9) = 0.15$ bits de surpresa. Ainda assim, todo código de símbolos precisa gastar pelo menos um bit inteiro em cada `a`, mais de seis vezes seu conteúdo de informação. Se `a` ocorre com probabilidade $0.999$, a entropia cai para $0.011$ bits por símbolo, mas qualquer código de símbolos continua gastando $1$ bit. Essa penalidade “$+1$” é o custo de arredondar uma vez por símbolo. Codificar blocos de $n$ símbolos de uma só vez amortiza esse custo: tratar um bloco de $n$ símbolos como um único símbolo de um alfabeto maior arredonda para cima apenas uma vez por bloco, levando a sobrecarga por símbolo para menos de $1/n$. Mesmo codificar simples *pares* de símbolos `a`/`b` com o algoritmo de Huffman já reduz imediatamente a taxa de $1$ bit para $0.645$ bits por símbolo original.

<!--en:aca22a85-->
### Códigos Descasados e Entropia Cruzada

<!--en:4b029850-->
Na prática, raramente conhecemos a verdadeira distribuição dos dados $P$; em vez disso, construímos nosso código a partir de um modelo $Q$. O código de Shannon para $Q$ atribui comprimentos $\ell_i = \lceil \log_2 (1/q_i) \rceil$, o que exige $q_i > 0$ para todo símbolo que $P$ possa emitir. Quando esse código é aplicado a dados realmente gerados por $P$, seu comprimento esperado satisfaz

<!--en:9583aa69-->
porque $\log_2(1/q_i) \leq \ell_i < \log_2(1/q_i) + 1$ vale para cada símbolo $i$, e tomar a média sob $P$ preserva ambas as desigualdades. A entropia cruzada é, portanto, o comprimento esperado de um código projetado para o modelo $Q$, a menos de no máximo um bit de arredondamento, e pela :eqref:`eq_mdl-ce2-decomp` a divergência KL é exatamente a penalidade paga por usar $Q$ em vez da distribuição verdadeira $P$.

<!--en:73c6da0b-->
Verifiquemos esses limites numericamente. A célula abaixo constrói o código de Shannon para um modelo `q`, avalia seu comprimento esperado sob uma distribuição de dados `p` e informa a soma de Kraft ao lado da entropia cruzada. Testamos ambas as fontes desta seção sob códigos casados e descasados: a fonte diádica pareada com um modelo uniforme e nossa distribuição recorrente $P$ pareada com $Q = (0.2, 0.5, 0.3)$.

<!--en:cafef30b-->
As duas linhas casadas reproduzem nossos cálculos feitos à mão: nelas, `CE2` coincide com a entropia, e os comprimentos esperados são $1.75$ e $1.6$ bits. As linhas descasadas revelam o preço de usar o modelo errado. Construir um código de Shannon a partir de $Q$ resulta em comprimentos $3, 1, 2$, atribuindo inadvertidamente a palavra-código mais longa ao símbolo mais frequente de $P$. Em dados vindos de $P$, a média vai a $2.3$ bits por símbolo, caindo exatamente dentro do intervalo $1.867 \leq 2.3 < 2.867$ previsto pela :eqref:`eq_mdl-wrong-code-length`. O código uniforme atribui dois bits a cada símbolo da fonte diádica; como nada é arredondado, o limite inferior vale com igualdade, e $2.0 = 1.75 + 0.25$ bits divide-se de forma limpa na entropia somada a uma divergência KL de $0.25$ bits. Por fim, a coluna de Kraft mostra quanto orçamento cada código deixa sem uso: nada para a fonte diádica, $0.1875$ para o código de Shannon de $P$ e $0.125$ para o código construído a partir de $Q$.

<!--en:9a10ed87-->
Observe uma sutileza: o limite da :eqref:`eq_mdl-wrong-code-length` aplica-se especificamente ao código de Shannon de $Q$, e não a todo código que se possa construir a partir de $Q$. O código de Huffman para $Q$ tem comprimentos $2, 1, 2$, gasta todo o orçamento de Kraft e atinge média de apenas $1.2 + 0.3 + 0.2 = 1.7 < 1.867$ bits em dados de $P$. Não há contradição alguma: a distribuição implícita por ele é $(\tfrac14, \tfrac12, \tfrac14)$ em vez de $Q$, e essa distribuição diádica calha de estar mais próxima de $P$. Como mostrou a :eqref:`eq_mdl-code-length-decomp`, o comprimento excedente de um código depende apenas da distribuição que ele implica e do orçamento que deixa sem gastar; $Q$ importa apenas por meio dos comprimentos de palavras-código que produz.

<!--en:28b96ce2-->
## Códigos de Fluxo e Comprimento de Descrição

<!--en:7242c1d1-->
Um código de símbolos paga uma penalidade de arredondamento em cada símbolo. A seguir construímos um código que arredonda apenas uma vez por mensagem, conectamo-lo diretamente a um modelo de linguagem e então perguntamos como contabilizar o custo de descrever o próprio modelo.

<!--en:12d7fa0c-->
### Codificação Aritmética

<!--en:5949bb80-->
Codificar blocos de símbolos elimina a perda de arredondamento por símbolo, mas esbarra de frente em uma barreira combinatória: um livro de códigos para blocos de $100$ símbolos binários exigiria $2^{100}$ entradas, um número inviável de armazenar. O que realmente queremos é a eficiência de um código de blocos sem sua tabela de consulta: uma única palavra-código para toda a mensagem, calculada dinamicamente a partir da própria mensagem. Códigos desse tipo são chamados de *códigos de fluxo*, e a *codificação aritmética* :cite:`Rissanen.1976,Witten.Neal.Cleary.1987` é a construção clássica. Em vez de consultar uma tabela, a codificação aritmética representa a mensagem como um subintervalo de $[0, 1)$. A :numref:`fig_mdl-arith-intervals` ilustra a ideia na mensagem de dez símbolos `aaaaaaaaba`, gerada por nossa fonte assimétrica com $q(\texttt{a}) = 0.9$ e codificada sob o modelo verdadeiro.

<!--en:2c139e91-->
![Codificação aritmética da mensagem aaaaaaaaba sob o modelo $q(\texttt{a}) = 0.9$. (a) Cada símbolo estreita o intervalo atual para o subintervalo que o modelo lhe reserva; após dez símbolos, a largura restante é $w = 0.9^9 \cdot 0.1 = 0.0387$, exatamente a probabilidade da mensagem. (b) O intervalo final é codificado por um intervalo diádico inteiramente contido nele. Nenhum dos dois intervalos diádicos de comprimento $2^{-5}$ que o interceptam cabe por inteiro lá dentro, ao passo que o intervalo de comprimento $2^{-6}$ de $0.390625$ a $0.40625$ cabe. Seu endereço binário 011001 é a palavra-código: seis bits para uma mensagem cuja surpresa é de $4.69$ bits.](../img/mdl-it-arith-intervals.svg)

<!--en:cd063fac-->
O codificador mantém um intervalo atual, inicialmente $[0, 1)$. Para codificar o próximo símbolo $x_i$, ele particiona o intervalo atual em uma fatia para cada símbolo possível, com larguras proporcionais às probabilidades condicionais do modelo $q(\cdot \mid x_{<i})$, e conserva apenas a fatia correspondente ao símbolo que de fato ocorreu. Cada passo multiplica a largura do intervalo pela probabilidade do símbolo observado, de modo que após processar $x_1, \ldots, x_n$ o intervalo final tem largura

<!--en:b3446d4e-->
que é exatamente a probabilidade atribuída pelo modelo à mensagem inteira. Como mensagens distintas de comprimento $n$ caem em intervalos disjuntos, qualquer ponto dentro do intervalo final identifica a mensagem sem ambiguidade: um decodificador que reproduz o mesmo modelo verifica qual fatia contém o número transmitido, emite o símbolo correspondente e estreita seu próprio intervalo em sincronia. O decodificador também precisa saber quando parar, seja conhecendo $n$ de antemão, seja incluindo um símbolo dedicado de fim de mensagem, e deixamos de lado aqui esse custo de enquadramento. Tudo o que resta é especificar em binário um ponto dentro do intervalo final, e os intervalos diádicos da demonstração de Kraft fazem isso com elegância.

<!--en:883afea4-->
Qualquer intervalo de largura $w$ contém garantidamente um intervalo diádico de comprimento $2^{-\ell}$ assim que escolhemos $\ell = \lceil \log_2(1/w) \rceil + 1$. Por quê? Porque essa escolha garante $2^{-\ell} \leq w/2$, de modo que o primeiro múltiplo de $2^{-\ell}$ maior ou igual à extremidade esquerda do intervalo cai em sua metade esquerda, e o intervalo diádico de comprimento $2^{-\ell}$ iniciado ali não pode ultrapassar a extremidade direita. O painel (b) da :numref:`fig_mdl-arith-intervals` ilustra ambos os casos: os intervalos diádicos de comprimento $2^{-5}$ escapam pelas bordas do intervalo final, enquanto um de comprimento $2^{-6}$ cabe inteiramente dentro dele. Como $\ell < \log_2(1/w) + 2$, o comprimento da palavra-código resultante satisfaz

<!--en:0189a65d-->
o que significa que a mensagem é codificada em sua surpresa total sob o modelo acrescida de no máximo dois bits extras (para um comprimento conhecido $n$). O arredondamento ocorre agora uma única vez para a mensagem inteira, em vez de uma vez por símbolo. Além disso, palavras-código para mensagens distintas de comprimento $n$ identificam intervalos diádicos contidos em intervalos de mensagem disjuntos; logo, pela primeira parte da demonstração de Kraft, formam um código de prefixo sobre mensagens. O limite inferior da entropia aplica-se, portanto, a mensagens completas exatamente como se aplicava a símbolos individuais: qualquer que seja o modelo escolhido, o comprimento esperado do código nunca pode ficar abaixo da entropia da mensagem.

<!--en:1078c72e-->
Executemos esse procedimento de estreitamento de intervalos em `aaaaaaaaba` e comparemos seu comprimento com o do código de Shannon símbolo a símbolo. A célula abaixo acompanha o intervalo, extrai a palavra-código binária, verifica que seu intervalo diádico cabe dentro do intervalo final e imprime ambas as contagens de bits.

<!--en:ffb39522-->
A largura final $0.0387$ coincide com o produto $0.9^9 \cdot 0.1$, como esperado. A mensagem tem $4.69$ bits de surpresa, e a codificação aritmética armazena-a em $6$ bits (`011001`), enquanto o código de Shannon símbolo a símbolo precisa de $13$ bits porque gasta um bit inteiro em cada um dos nove `a` baratos. Como essa sequência específica apresenta exatamente a composição média da fonte (nove `a` e um `b`), sua surpresa coincide com $10\, H_2(0.9, 0.1) = 4.69$ bits; uma mensagem com dois `b` exigiria mais bits.

<!--en:954162c2-->
O estreitamento ingênuo em ponto flutuante só funciona para mensagens curtas. Como a largura encolhe por um fator $q$ a cada passo, após cerca de cem símbolos as duas extremidades tornam-se indistinguíveis dentro da mantissa de $53$ bits de um número em ponto flutuante de precisão dupla (Exercício :exref:`ex_mdl-information-theory-exact-arithmetic-coding`). Codificadores aritméticos práticos resolvem isso usando aritmética inteira de largura fixa e emitindo os bits iniciais assim que ambas as extremidades concordam neles, mantendo o intervalo de trabalho reescalonado em precisão total :cite:`Witten.Neal.Cleary.1987`. Com reescalonamento, a mensagem pode ser arbitrariamente longa e a sobrecarga de dois bits desaparece por símbolo: um texto de $n$ símbolos é armazenado em $n$ vezes a perda logarítmica média do modelo medida em bits.

<!--en:6df165bd-->
### Um Modelo de Linguagem como Compressor

<!--en:9fd24f67-->
Nada na codificação aritmética exigiu que os símbolos fossem independentes. Qualquer modelo condicional $q(\cdot \mid x_{<i})$ pode conduzir o estreitamento de intervalos, desde que codificador e decodificador calculem exatamente as mesmas probabilidades do próximo símbolo, bit a bit, em precisão finita. Acople um modelo de linguagem autorregressivo a um codificador aritmético e você terá um compressor sem perdas: compartilhados o tokenizador, o modelo e o codificador, qualquer documento comprime-se até sua surpresa total sob o modelo mais no máximo dois bits. (Um formato de arquivo prático acrescenta uma pequena sobrecarga de cabeçalho e, se o próprio modelo for fixado de antemão, ambos os lados já precisam possuí-lo.)

<!--en:4008e618-->
O modelo mais simples que aprende durante a leitura é um modelo de contagem. Um *modelo adaptativo de ordem $m$* prevê cada caractere a partir dos $m$ caracteres imediatamente anteriores, seu *contexto* $s$, usando

<!--en:e394b247-->
em que $c(s, x)$ conta quantas vezes $x$ seguiu $s$ até o momento, $c(s) = \sum_x c(s, x)$ é a contagem total do contexto $s$ e $k$ é o tamanho do alfabeto. Somar $\tfrac12$ a cada contagem garante que nenhum caractere receba probabilidade zero (o que custaria infinitos bits). Crucialmente, o modelo atualiza suas contagens *depois* de codificar cada caractere. Como o decodificador realiza as mesmas atualizações sobre os caracteres que já recuperou, codificador e decodificador permanecem em perfeita sincronia e nenhum parâmetro do modelo jamais precisa ser transmitido.

<!--en:2bab3136-->
Testemos esse compressor em *The Time Machine*. A primeira célula baixa e limpa o texto para letras minúsculas e espaços, definindo em seguida uma função que calcula o comprimento do código adaptativo em bits por caractere.

<!--en:aed24899-->
Em seguida, avaliamos contextos de comprimento zero a quatro e comparamo-los com o `zlib` em seu nível máximo de compressão. Contextos mais longos preveem melhor depois que suas contagens são preenchidas, mas também têm muito mais contagens para aprender; a saída mostra onde essa contrapartida se inverte.

<!--en:a03802d4-->
Adicionar contexto reduz o comprimento do código de $4.08$ bits por caractere sem contexto para $2.55$ bits por caractere com três caracteres de contexto, superando os $2.84$ do `zlib`. Acrescentar um quarto caractere, contudo, inverte o ganho: o modelo de ordem $4$ volta a subir para $2.78$ bits por caractere. A maioria de seus $27^4 \approx 530{,}000$ contextos possíveis aparece raramente demais no romance para que o modelo aprenda suas probabilidades do próximo caractere, e cada bit extra gasto enquanto essas contagens aquecem vai direto para o arquivo.

<!--en:3ac9df46-->
Em contrapartida, sem contexto algum há muito pouco para aprender. A primeira linha da saída informa a entropia das frequências empíricas das letras no romance, $4.078$ bits por caractere, exatamente a taxa que um codificador sem contexto alcançaria se conhecesse essas frequências de antemão. O modelo de ordem $0$ parte do zero, e a última linha mede o custo exato de aprendê-las: apenas $0.0011$ bits por caractere, ou $183$ bits ao longo do livro inteiro. Aprender $26$ frequências de letras sai barato; aprender meio milhão de contextos, não. (Voltaremos às colunas de nats e perplexidade na :numref:`subsec_mdl-perplexity`.)

<!--en:a0cf9fba-->
Um modelo adaptativo evita transmitir parâmetros, ao custo de prever mal no início do arquivo enquanto aprende. Um modelo pré-treinado assume a contrapartida oposta: comprime bem cada arquivo desde o primeiro byte, contanto que seus pesos já tenham sido compartilhados uma vez. :citet:`Deletang.Ruoss.Duquenne.ea.2023` demonstram essa contrapartida com um modelo de linguagem de 70 bilhões de parâmetros. Alimentar um codificador aritmético com suas probabilidades do próximo token comprime patches de imagens do ImageNet para $43.4\%$ do tamanho bruto (contra $58.5\%$ do PNG) e áudio do LibriSpeech para $16.4\%$ (contra $30.3\%$ do FLAC). Esses números excluem o próprio modelo: a dois bytes por parâmetro, os pesos ocupam $140$ GB contra $1$ GB de cada conjunto de dados, e assim que o tamanho do modelo entra na conta ele deixa de superar os codecs padrão.

<!--en:ee707b01-->
### Comprimento Mínimo de Descrição

<!--en:a2db1bd7-->
Em nosso experimento com *The Time Machine*, cada modelo adaptativo pagou pelo aprendizado de suas contagens ao longo da leitura. Remova essa cobrança e a classificação se inverte por completo: se primeiro coletarmos contagens no romance inteiro e depois avaliarmos o mesmo romance com essas contagens, a ordem $4$ vence a ordem $3$, a ordem $5$ vence a ordem $4$, e assim por diante, porque uma tabela maior pode simplesmente memorizar o texto (Exercício :exref:`ex_mdl-information-theory-adaptive-compression`). Julgado unicamente pelo ajuste aos dados em retrospectiva, um modelo mais rico nunca perde. No entanto, um receptor que ainda não possua o modelo precisa antes receber sua descrição. O princípio do *comprimento mínimo de descrição* (MDL) resolve esse impasse escolhendo o modelo $\mathcal{M}$ que minimiza o comprimento total do código do modelo e dos dados somados:

<!--en:024a6e2e-->
em que $L(\mathcal{M})$ é o número de bits necessários para especificar o modelo e $L(\mathcal{D}\mid\mathcal{M})$ é a perda logarítmica dos dados $\mathcal{D}$ sob esse modelo, que equivale ao comprimento de seu código em bits pelas subseções anteriores. Sob o MDL, um modelo mais elaborado só é preferido se economizar nos dados mais bits do que custa para ser descrito. Nesse sentido, o MDL é a navalha de Occam quantificada em bits. Além disso, quando a descrição do modelo provém de uma distribuição a priori via $L(\mathcal{M}) = -\log_2 P(\mathcal{M})$, minimizar a soma equivale a minimizar menos o logaritmo da distribuição a priori menos a log-verossimilhança, de modo que o MDL coincide com a estimação de máximo a posteriori (:numref:`subsec_mdl-map`).

<!--en:766e626a-->
Um exemplo simples de lançamentos de moeda torna concretos os dois termos. Suponha que $n = 1{,}000$ lançamentos produzam $600$ caras. A hipótese de moeda honesta $\mathcal{M}_0$ não tem parâmetros para transmitir e codifica cada lançamento em $1$ bit, resultando em $L(\mathcal{D} \mid \mathcal{M}_0) = 1{,}000$ bits. Já a hipótese de moeda viesada $\mathcal{M}_1$ precisa transmitir primeiro seu viés $\theta$, o que exige escolher uma precisão finita. Como a proporção amostral de caras em $n$ lançamentos flutua na escala de $1/\sqrt{n}$, enviar dígitos de $\theta$ mais finos que $1/\sqrt{n}$ desperdiça bits descrevendo ruído amostral (Exercício :exref:`ex_mdl-information-theory-two-part-coin`). Uma grade de espaçamento $1/\sqrt{n}$ em $(0, 1)$ tem $\sqrt{n}$ pontos, de modo que indicar o ponto mais próximo custa $L(\mathcal{M}_1) = \log_2 \sqrt{n} = \tfrac12 \log_2 1{,}000 \approx 5$ bits. Dado $\theta$, os dados exigem $L(\mathcal{D} \mid \mathcal{M}_1) \approx 1{,}000\, H_2(0.6, 0.4) = 971$ bits, totalizando $976 < 1{,}000$ bits. O MDL seleciona, portanto, a moeda viesada: gastar $5$ bits no parâmetro economiza $29$ bits nos dados. Se tivéssemos observado apenas $520$ caras, a economia nos dados seria de apenas $1.2$ bits, inferior ao custo de $5$ bits do parâmetro, e o MDL manteria a moeda honesta. Cobrar $\tfrac12 \log_2 n$ bits por parâmetro real dessa maneira é conhecido como *critério de informação bayesiano*.

<!--en:62628466-->
Na verdade, nosso experimento com *The Time Machine* já estava aplicando o MDL. O comprimento de um código adaptativo constitui uma descrição completa e válida dos dados, com o custo de aprender o modelo embutido diretamente no fluxo de bits. Para o modelo de ordem $0$, esse custo de aprendizado é minúsculo: cobrar $\tfrac12 \log_2 n \approx 8.7$ bits para cada uma das $26$ frequências livres de letras prevê cerca de $226$ bits, razoavelmente próximo dos $183$ bits efetivamente observados (o critério retém apenas o termo assintótico dominante). Já no modelo de ordem $4$, aprender uma distribuição separada para cada contexto observado custou mais bits do que o quarto caractere de contexto economizou, de modo que o comprimento do código adaptativo favoreceu automaticamente a ordem $3$.

<!--en:df77b7eb-->
Observe que uma contagem ingênua de parâmetros teria errado feio aqui. O modelo de ordem $4$ possui formalmente $27^4 \cdot 26 \approx 14$ milhões de frequências livres; a $8.7$ bits cada, o critério de informação bayesiano aplicaria uma penalidade de $120$ milhões de bits a um romance que ocupa apenas $1.4$ milhão de bits sem compressão a oito bits por caractere. A assintótica baseada na contagem de parâmetros pressupõe muito mais dados do que parâmetros. Na realidade, a maioria daqueles contextos de quatro caracteres jamais aparece, e o código adaptativo não cobra nada por eles. Sempre que um modelo tem mais parâmetros do que dados, o que inclui redes neurais modernas, o comprimento do código adaptativo é a noção de comprimento de descrição que continua fazendo sentido.

<!--en:10ecbb25-->
## Taxa de Entropia e Sequências Típicas

<!--en:f8fc4d86-->
Até aqui tomamos um modelo como dado e medimos o comprimento de seu código. Agora invertemos a pergunta: para uma fonte com memória, quão curto pode ser o código do *melhor modelo possível*?

<!--en:07d8aed1-->
### A Taxa de Entropia

<!--en:b2290da5-->
Para símbolos independentes, o piso fundamental de compressão é a entropia de um único símbolo. O texto real, porém, é repleto de dependências: depois de `q` vem `u`, e depois de `th` vêm `e` ou `a` com muito mais frequência do que `z`. Para analisar fontes com memória, suponha que a sequência $X_1, X_2, \ldots$ seja *estacionária*, o que significa que a distribuição conjunta de qualquer bloco de símbolos permanece inalterada sob deslocamentos no tempo.

<!--en:3470695a-->
Recorremos às entropias conjunta e condicional introduzidas na :numref:`subsec_mdl-joint-conditional-entropy`. No restante desta seção, $H$ denota entropia em bits para variáveis aleatórias, enquanto $H_2(p_1, \ldots, p_k)$ continua denotando a entropia binária de um vetor explícito de probabilidades. A entropia conjunta $H(X_1, \ldots, X_n)$ trata todo um bloco de $n$ símbolos como uma única variável aleatória, ao passo que a entropia condicional $H(X_n \mid X_{<n}) = \mathbb{E}\big[-\log_2 p(X_n \mid X_{<n})\big]$ mede a perda logarítmica esperada do melhor preditor possível do próximo símbolo, isto é, a própria fonte verdadeira. Aplicar repetidamente a regra da cadeia $H(X, Y) = H(X) + H(Y \mid X)$ decompõe a entropia do bloco em uma soma de entropias condicionais, $H(X_1, \ldots, X_n) = \sum_{i=1}^n H(X_i \mid X_{<i})$. A *taxa de entropia* da fonte é a entropia condicional limite ou, equivalentemente, a entropia limite por símbolo de blocos longos:

<!--en:26d85e27-->
Como a entropia do bloco é a soma de $n$ entropias condicionais, a primeira expressão é a média acumulada dos termos cujo limite aparece na segunda. Para qualquer fonte estacionária, ambos os limites existem e coincidem, e $\tfrac1n H(X_1, \ldots, X_n)$ decresce monotonicamente rumo a $H_{\textrm{rate}}$ :cite:`Cover.Thomas.1999`, fatos que admitimos sem demonstração. A intuição é imediata: condicionar nunca aumenta a entropia (:numref:`sec_mdl-information_theory`), de modo que cada símbolo adicional de contexto só pode reduzir a incerteza sobre o próximo símbolo, e a média acumulada de uma sequência não crescente também é não crescente. Quando os símbolos são independentes e identicamente distribuídos, ambos os limites reduzem-se de imediato a $H(X_1)$.

<!--en:110a8af0-->
Uma cadeia de Markov de dois estados mostra o quanto a memória reduz esse piso. Suponha que a cadeia emita `a` ou `b`, permanecendo no símbolo atual com probabilidade $0.9$ e alternando com probabilidade $0.1$. Por simetria, ambos os símbolos ocorrem com a mesma frequência, de modo que um único símbolo visto isoladamente tem entropia $H(X_1) = 1$ bit. Dado o símbolo anterior, porém, o próximo símbolo comporta-se como uma moeda viesada com probabilidade $0.1$ de alternar, logo $H(X_n \mid X_{n-1}) = H_2(0.9, 0.1) = 0.47$ bits, e olhar mais para trás não acrescenta informação alguma. Apenas a memória reduz o piso fundamental de $1$ bit por símbolo para $0.47$ (o Exercício :exref:`ex_mdl-coding-compression-markov-entropy-rate` analisa o caso geral assimétrico de dois estados).

<!--en:40b24564-->
Para qualquer fonte estacionária, nenhum código unicamente decodificável consegue atingir média inferior a $H_{\textrm{rate}}$ bits por símbolo. Com efeito, qualquer código para blocos de $n$ símbolos é um código de símbolos sobre o alfabeto de blocos de $n$ símbolos; pelo limite de entropia (estendida a códigos unicamente decodificáveis via teorema de McMillan), ele precisa gastar pelo menos $H(X_1, \ldots, X_n)$ bits por bloco, e a monotonicidade garante $H(X_1, \ldots, X_n) \geq n H_{\textrm{rate}}$.

<!--en:43464c11-->
De modo igualmente importante, esse piso é alcançável. Um codificador aritmético conduzido pelas verdadeiras probabilidades condicionais da fonte gasta estritamente menos do que a surpresa da mensagem mais dois bits pela :eqref:`eq_mdl-arith-bound`. Como a surpresa esperada de um bloco de $n$ símbolos sob sua própria distribuição vale $H(X_1, \ldots, X_n)$, o codificador obtém média inferior a $\tfrac1n H(X_1, \ldots, X_n) + \tfrac2n$ bits por símbolo, que converge para $H_{\textrm{rate}}$ à medida que $n$ cresce.

<!--en:185fc9ad-->
Em um experimento clássico, Shannon pediu a voluntários que adivinhassem a próxima letra de textos impressos em inglês e concluiu que sua taxa de entropia situa-se aproximadamente entre $0.6$ e $1.3$ bits por caractere :cite:`Shannon.1951`, muito abaixo dos $\log_2 27 = 4.75$ bits exigidos por letras e espaços uniformemente aleatórios. Note que qualquer compressor funcional estabelece um limite *superior* para a taxa de entropia: os $2.55$ bits por caractere do nosso modelo de contagem de ordem $3$ constituem um desses limites superiores, ao passo que nenhum compressor jamais pode provar um limite inferior. Voltando à introdução do capítulo, um modelo de linguagem com perda de $1.2$ nats por caractere atinge $1.73$ bits por caractere, bem abaixo dos $2.55$ do nosso modelo de contagem, mas ainda acima do topo da faixa estimada por Shannon.

<!--en:15c6674d-->
Os melhores limites superiores atuais vêm de grandes modelos de linguagem. Conduzindo um codificador aritmético, o modelo de :citet:`Deletang.Ruoss.Duquenne.ea.2023` comprime texto da Wikipédia para menos de um bit por byte, já dentro da faixa de Shannon. Três ressalvas aplicam-se antes de interpretarmos esse número como a taxa de entropia do inglês: o tamanho do modelo não foi contabilizado, parte do texto de teste pode ter sido vista durante o treinamento, e um byte de marcação da Wikipédia não equivale a um símbolo do alfabeto de $27$ letras de Shannon. Onde exatamente reside a taxa verdadeira abaixo desses limites, ninguém sabe.

<!--en:58e85772-->
### Sequências Típicas

<!--en:294b934f-->
Até aqui limitamos comprimentos *médios* de código. Mas qual é a aparência de uma única mensagem longa, e quantas mensagens prováveis realmente existem? Responder a isso ilumina a entropia sob um segundo ângulo: como o expoente que conta o conjunto das mensagens prováveis. Nada no restante da seção depende desta subseção, de modo que você pode pulá-la em uma primeira leitura. Para manter números concretos, considere símbolos binários independentes iguais a $1$ com probabilidade $0.3$, em mensagens de comprimento $n = 200$.

<!--en:20a6fea0-->
A sequência individual mais provável é composta apenas por zeros, com probabilidade $0.7^{200} = 2^{-103}$. Já uma mensagem com $60$ uns, a contagem esperada, tem probabilidade $0.3^{60}\, 0.7^{140} = 2^{-176.3}$, igual a $2^{-nH}$ para $H = H_2(0.3, 0.7) = 0.881$ bits; existem $\binom{200}{60} = 2^{172.2}$ mensagens desse tipo. Enquanto isso, o número total de cadeias atinge o pico em $100$ uns, com $2^{195.9}$ cadeias, mas cada uma delas tem probabilidade $2^{-225}$, de modo que todas juntas carregam apenas $2^{-29}$ da massa total de probabilidade. A maioria das mensagens é improvável, e a mensagem mais provável não é representativa.

<!--en:63c5375f-->
Escreva $x_{1:n}$ para a sequência $x_1, \ldots, x_n$. Como os símbolos são independentes, a surpresa por símbolo é uma média amostral de variáveis aleatórias i.i.d., cada uma com esperança $H = H_2(P)$. Pela lei dos grandes números, essa média amostral converge em probabilidade para sua esperança:

<!--en:eae91cc4-->
Para qualquer tolerância fixa $\delta > 0$, uma mensagem longa tem, portanto, surpresa a menos de $n\delta$ de $nH$ bits com probabilidade tendendo a um. Esse fenômeno é a *propriedade de equipartição assintótica* (AEP), e as mensagens que ela reúne formam o *conjunto típico* na tolerância $\delta$:

<!--en:0b29f1d0-->
**Proposição (AEP).** *Sejam $X_1, \ldots, X_n$ sorteios independentes de uma distribuição $P$ sobre um alfabeto finito com entropia binária $H$, e seja $\delta > 0$. Então: (i) $P(A_\delta) \to 1$ quando $n \to \infty$; (ii) toda sequência $x_{1:n} \in A_\delta$ satisfaz $2^{-n(H+\delta)} < P(x_{1:n}) < 2^{-n(H-\delta)}$; e (iii) $|A_\delta| \leq 2^{n(H+\delta)}$, enquanto $|A_\delta| \geq (1-\eta)\,2^{n(H-\delta)}$ sempre que $P(A_\delta) \geq 1-\eta$.*

<!--en:ab5df52d-->
**Demonstração.** O item (i) decorre imediatamente da :eqref:`eq_mdl-aep`, e o item (ii) apenas exponencia a desigualdade que define $A_\delta$. Para o item (iii), somar os limites de (ii) sobre todos os elementos de $A_\delta$ fornece $1 \geq P(A_\delta) > |A_\delta|\, 2^{-n(H+\delta)}$ e $1 - \eta \leq P(A_\delta) < |A_\delta|\, 2^{-n(H-\delta)}$, de onde seguem diretamente ambos os limites de cardinalidade. $\blacksquare$

<!--en:59f217fc-->
Na escala exponencial, portanto, quase toda a massa de probabilidade concentra-se em cerca de $2^{nH}$ sequências típicas, cada uma ocorrendo com probabilidade aproximada de $2^{-nH}$. Tenha em mente que “aproximada” esconde um fator de $2^{\pm n\delta}$, expressivo em comprimentos finitos: para $n = 200$ e $\delta = 0.1$, essa folga vale $2^{20}$.

<!--en:76eec4c5-->
A AEP conduz diretamente ao teorema de codificação de fonte de Shannon :cite:`Shannon.1948,Cover.Thomas.1999`. Para comprimir, atribua a cada sequência em $A_\delta$ um índice de comprimento fixo com $\lceil n(H+\delta) \rceil$ bits e declare falha em qualquer mensagem atípica. O número de bits gastos por símbolo da fonte é chamado de *taxa* do código; aqui a taxa vale $H + \delta$ (a menos de arredondamento), e a probabilidade de falha satisfaz $P(A_\delta^c) \to 0$. Como $\delta > 0$ pode ser escolhido arbitrariamente pequeno, toda taxa acima de $H$ é alcançável. (Prefixar um único bit sinalizador e recorrer a uma cópia sem compressão nas mensagens atípicas torna o código estritamente sem perdas com a mesma taxa assintótica.) Reciprocamente, qualquer código de comprimento fixo com taxa $R < H$ dispõe de apenas $2^{nR}$ palavras-código, podendo representar um conjunto $B$ de no máximo $2^{nR}$ mensagens. Escolhendo $\delta < H - R$, obtemos

<!--en:49e4c855-->
Logo, todo código de comprimento fixo operando a uma taxa abaixo de $H$ falha com probabilidade tendendo a um. O mesmo teorema vale para fontes estacionárias e ergódicas com $H_{\textrm{rate}}$ no lugar de $H$, generalização que admitimos sem demonstração :cite:`Cover.Thomas.1999`.

<!--en:e4a77ede-->
Para nossa fonte de Bernoulli, podemos contar o conjunto típico de forma *exata*, pois todas as mensagens com o mesmo número $j$ de uns compartilham a mesma probabilidade. A célula abaixo agrupa todas as $2^{200}$ cadeias binárias segundo $j$, soma as contagens e probabilidades dos grupos que satisfazem a condição de tipicidade em $\delta = 0.1$ e compara o tamanho resultante com a referência $2^{nH} = 2^{176.3}$.

<!--en:09a50fc0-->
As $2^{188.8}$ cadeias típicas, aquelas contendo entre $44$ e $76$ uns, representam apenas uma em cada $2^{11}$ de todas as cadeias binárias, mas juntas concentram probabilidade $0.989$. Sua contagem supera $2^{nH}$ por um fator de vários milhares porque $\delta = 0.1$ admite cadeias com até $76$ uns, muito mais numerosas do que aquelas próximas de $60$; ainda assim, o tamanho permanece confortavelmente dentro dos limites da proposição, $0.989 \cdot 2^{156.3}$ e $2^{196.3}$. Tracemos tanto a probabilidade quanto a fração de cadeias em função de $j$ para visualizar a nitidez com que ambas se separam.

<!--en:9416aadf-->
As duas curvas atingem o pico bem longe uma da outra. A massa de probabilidade atinge o pico em $j = 60$, em que as cadeias respondem por apenas uma fração $2^{-28}$ de todas as possibilidades; a contagem de cadeias atinge o pico em $j = 100$, em que sua probabilidade combinada é de apenas $2^{-29}$. A cadeia individual mais provável ($j = 0$, apenas zeros) tem probabilidade $2^{-103}$ e fica completamente fora da escala do gráfico. Sequências típicas não são nem as cadeias mais prováveis nem as mais numerosas; habitam a faixa estreita em que o produto entre quantidade e probabilidade individual é máximo.

<!--en:d41f6833-->
O conjunto típico é uma ferramenta poderosa para demonstrações, embora seja um codificador prático desajeitado. Indexá-lo diretamente gasta $189$ bits em toda cadeia típica, $13$ bits acima de $nH = 176.3$, e falha em cerca de uma mensagem a cada cem. Em contrapartida, a codificação aritmética com o modelo verdadeiro é estritamente sem perdas e tem média inferior a $nH + 2 = 178.3$ bits pela :eqref:`eq_mdl-arith-bound`. O que o conjunto típico nos oferece é intuição geométrica: uma mensagem longa quase certamente reflete a verdadeira composição da fonte, e cerca de $2^{nH}$ mensagens compartilham essa composição.

<!--en:3d4f72a2-->
## Perplexidade

<!--en:afae362e-->
Na prática, modelos de linguagem raramente informam seu desempenho como tamanho de arquivo. Em vez disso, reportam um único número em texto de avaliação, a *perplexidade*, que nada mais é do que o comprimento de código desta seção expresso em outra unidade.

<!--en:85ed9a5a-->
### A Perplexidade como Fator de Ramificação

<!--en:a9e52b6f-->
Dados um texto de $n$ tokens e um modelo que atribui probabilidades do próximo token $q(\cdot \mid x_{<i})$, a perda logarítmica média por token em nats e sua exponencial, a *perplexidade* :cite:`Jelinek.Mercer.Bahl.ea.1977`, são definidas por

<!--en:74789041-->
Escrito sem argumentos de distribuição, $\textrm{CE}$ denota a perda empírica do modelo nesse texto específico; sua esperança sobre textos sorteados da fonte é a entropia cruzada entre a fonte e o modelo. A segunda expressão mostra que a perplexidade é o inverso da média geométrica das probabilidades atribuídas aos tokens observados. Como introduzido na :numref:`subsec_perplexity`, a perplexidade tem interpretação imediata como um *fator efetivo de ramificação*: um modelo que distribui sua probabilidade uniformemente entre $k$ tokens a cada passo tem perplexidade $k$, enquanto um preditor perfeito sobre uma sequência determinística tem perplexidade $1$.

<!--en:360635d7-->
Os resultados em *The Time Machine* na :numref:`subsec_mdl-lm-compressor` tornam isso concreto em texto no nível de caracteres. Um modelo completamente desinformado chutaria uniformemente entre todos os $27$ símbolos, obtendo perplexidade $27$. Aprender apenas as frequências das letras reduz a perplexidade para $16.91$ (cerca de $17$ escolhas igualmente prováveis por caractere), e usar três caracteres de contexto baixa esse valor para $5.84$: em média, o modelo tem aproximadamente a mesma incerteza sobre o próximo caractere que você tem diante do lançamento de um dado de seis faces. Observe que nosso código calculou a perplexidade como $2$ elevado aos bits por caractere, ao passo que a :eqref:`eq_mdl-perplexity-def` usa $e$ elevado aos nats por caractere; ambos fornecem exatamente o mesmo número porque $\textrm{PPL} = b^{\textrm{CE}_b}$ para qualquer base logarítmica $b$ (Exercício :exref:`ex_mdl-information-theory-show-that-perplexity-does`).

<!--en:fd31f853-->
### O Piso de Perplexidade

<!--en:8315cbe8-->
Assim como o comprimento do código não pode cair abaixo da taxa de entropia, a perplexidade possui um piso fundamental: para uma fonte estacionária, a perplexidade esperada vale pelo menos $2^{H_{\textrm{rate}}}$. Como $\textrm{CE}$ é medida em nats enquanto $H_{\textrm{rate}}$ na :eqref:`eq_mdl-entropy_rate` é medida em bits, um fator $\ln 2$ faz a conversão entre as duas unidades.

<!--en:d2952965-->
**Proposição (piso de perplexidade).** *Sejam $X_1, \ldots, X_n$ sorteados de uma fonte estacionária, seja $q$ qualquer modelo e sejam $\textrm{CE}$ e $\textrm{PPL}$ a perda empírica e a perplexidade da :eqref:`eq_mdl-perplexity-def` nesse texto sob $q$. Então*

<!--en:66160501-->
**Demonstração.** Fixe qualquer prefixo $x_{<i}$. A perda esperada do próximo token do modelo dado $x_{<i}$ é a entropia cruzada entre a verdadeira distribuição condicional $p(\cdot \mid x_{<i})$ e $q(\cdot \mid x_{<i})$, que pela desigualdade de Gibbs é pelo menos a entropia condicional da fonte. Tomar a média sobre os prefixos fornece $\mathbb{E}[-\log q(X_i \mid X_{<i})] \geq \mathbb{E}[-\log p(X_i \mid
X_{<i})]$. Como a log-probabilidade de uma sequência se decompõe como $\log p(x_{1:n}) = \sum_i \log p(x_i \mid x_{<i})$, somar sobre $i$ e dividir por $n$ resulta em $\mathbb{E}[\textrm{CE}] \geq \tfrac{\ln 2}{n} H(X_1, \ldots, X_n) \geq
H_{\textrm{rate}} \ln 2$, em que a segunda desigualdade decorre da queda monótona da entropia de bloco por símbolo. Por fim, como $e^x$ é convexa, a desigualdade de Jensen fornece $\mathbb{E}[e^{\textrm{CE}}] \geq e^{\mathbb{E}[\textrm{CE}]}
\geq 2^{H_{\textrm{rate}}}$. $\blacksquare$

<!--en:57618e65-->
Em resumo, nenhum modelo pode ficar menos perplexo em média do que permite a aleatoriedade intrínseca da fonte. Para ter noção da escala, suponha que um texto tivesse taxa de entropia de um bit por caractere, valor situado dentro da faixa estimada por Shannon para o inglês. Nesse caso, nenhum modelo em nível de caractere poderia superar uma perplexidade esperada igual a $2$, equivalente a um lançamento de moeda honesta por letra, e o valor $5.84$ do nosso modelo de contagem de ordem $3$ ainda estaria bem acima do piso. Para texto real, o piso é tão incerto quanto a própria taxa de entropia, conhecida apenas por meio de limites superiores.

<!--en:278754d0-->
Note com atenção que a proposição limita uma *esperança*; a perplexidade de um único texto curto pode facilmente cair abaixo do piso. Considere novamente nossa fonte que emite `a` com probabilidade $0.9$, cujo piso vale $2^H = 1.38$. Mesmo sob o modelo verdadeiro, uma sequência de dez símbolos pontua abaixo de $1.38$ sempre que não contém nenhum `b`, o que ocorre com probabilidade $0.9^{10} = 35\%$. Até em um texto longo dessa fonte, a perplexidade ainda cai abaixo de $2^H$ quase metade das vezes, embora por uma margem que desaparece conforme o comprimento cresce. De modo mais geral, para uma fonte ergódica avaliada pelo modelo verdadeiro, a perplexidade de um único texto longo converge para $2^{H_{\textrm{rate}}}$ quando $n \to \infty$, resultado que admitimos aqui.

<!--en:9b221863-->
### Perplexidade entre Diferentes Tokenizadores

<!--en:d878f4b9-->
Como a perplexidade é calculada como média por token, seu valor depende diretamente do tokenizador, de modo que dois modelos só podem ser comparados pela perplexidade bruta quando compartilham o mesmo tokenizador. A :numref:`subsec_bits-per-byte` demonstra essa armadilha em três tokenizadores e a resolve dividindo a surpresa total pelo número de bytes do texto. Na linguagem desta seção, essa correção simplesmente converte a perplexidade de volta em um comprimento de código por unidade de texto bruto. Um texto de $n_{\textrm{char}}$ caracteres dividido em $n_{\textrm{tok}}$ tokens tem comprimento total de código $n_{\textrm{tok}} \log_2 \textrm{PPL}$ bits, fornecendo

<!--en:917b7ae8-->
em que o denominador depende exclusivamente do próprio texto. Quando cada caractere ocupa um byte, como em nosso texto de 27 símbolos, bits por caractere coincidem exatamente com os bits por byte usados no texto principal.

<!--en:ff43d975-->
Todas as grandezas desta seção, do comprimento do código à perplexidade, apoiam-se em uma exigência crucial: tanto o codificador quanto o decodificador precisam conseguir avaliar a probabilidade do modelo $q(x_i \mid x_{<i})$ para cada símbolo. Quando duas distribuições são acessíveis apenas por meio de amostras, como ao comparar as saídas de um modelo generativo com dados reais, não existe tal código. A :numref:`sec_mdl-divergences-distances` e a :numref:`sec_mdl-test-functions-transport` desenvolvem maneiras de comparar distribuições quando dispomos apenas de amostras.

<!--en:30ac03ff-->
## Resumo

<!--en:b533a5e5-->
A perda logarítmica de um modelo torna-se um tamanho de arquivo assim que a acoplamos ao código adequado. Qualquer código de prefixo símbolo a símbolo precisa arredondar cada palavra-código para um número inteiro de bits, situando seu comprimento esperado ótimo entre $H_2(P)$ e $H_2(P) + 1$ bits. A codificação aritmética elimina essa penalidade por símbolo ao arredondar apenas uma vez por mensagem: conduzida por qualquer modelo do próximo símbolo, inclusive um modelo de linguagem autorregressivo, ela comprime uma sequência até sua surpresa total mais no máximo dois bits. Sob um modelo descasado $Q$, o comprimento esperado do código é a entropia cruzada $\textrm{CE}_2(P, Q)$, e a divergência KL mede a sobrecarga de usar $Q$ em vez de $P$. Em *The Time Machine*, um modelo adaptativo de contagem de ordem $3$ comprime o texto para $2.55$ bits por caractere e supera o `zlib`, ao passo que a ordem $4$ piora o resultado porque os bits gastos aprendendo seus contextos mais raros superam a economia trazida pelo caractere extra, ilustrando o princípio do comprimento mínimo de descrição. Para fontes estacionárias com memória, nenhum código unicamente decodificável obtém média inferior à taxa de entropia $H_{\textrm{rate}}$ bits por símbolo. Por fim, a perplexidade nada mais é do que esse comprimento de código exponenciado: atua como um fator efetivo de ramificação, obedece ao limite inferior esperado $2^{H_{\textrm{rate}}}$ e só pode ser comparada entre diferentes tokenizadores após a conversão de volta para bits por caractere ou bits por byte.

<!--en:2294243a-->
## Exercícios

<!--en:20e68d49-->
1. **Teorema de McMillan.** Um código é unicamente decodificável se toda concatenação de palavras-código puder ser segmentada de uma única maneira.
    1. Mostre que o código $\{0, 01, 011\}$ é unicamente decodificável mas não é livre de prefixo, e verifique que ele satisfaz a desigualdade de Kraft.
    1. Demonstre que todo código unicamente decodificável satisfaz a desigualdade de Kraft da :eqref:`eq_mdl-kraft`. Dica: expanda $\big(\sum_i 2^{-\ell_i}\big)^m$ como soma sobre todas as sequências de $m$ palavras-código de $2^{-(\textrm{total length})}$ e agrupe as sequências pelo comprimento total $L$, em que $m \leq L \leq m \ell_{\max}$. A decodificabilidade única permite no máximo $2^L$ sequências de comprimento total $L$, de modo que a soma vale no máximo $m \ell_{\max}$. Extraia a raiz $m$-ésima e faça $m \to \infty$.
   :exlabel:`ex_mdl-coding-compression-mcmillan`

<!--en:87c2f9b7-->
1. **Códigos de Huffman.** O algoritmo de Huffman :cite:`Huffman.1952` constrói um código de prefixo fundindo repetidamente os dois símbolos menos prováveis em um único símbolo com a soma de suas probabilidades e atribuindo $0$ e $1$ aos dois membros de cada fusão.
    1. Execute-o em $P = (0.6, 0.3, 0.1)$ e em $(0.4, 0.3, 0.2, 0.1)$. Informe os comprimentos das palavras-código e o comprimento esperado de cada código ao lado do código de Shannon e de $H_2$.
    1. Demonstre que o código de Huffman possui o menor comprimento esperado entre todos os códigos de prefixo. Mostre primeiro que em um código ótimo $p_i > p_j$ implica $\ell_i \leq \ell_j$, e que as duas palavras-código mais longas têm o mesmo comprimento e podem ser escolhidas como irmãs na árvore. Em seguida, mostre que fundir os dois símbolos menos prováveis $i, j$ reduz o problema em um símbolo com $\mathbb{E}[\ell] = \mathbb{E}[\ell'] + p_i + p_j$, em que $\ell'$ são os comprimentos do código fundido. Conclua por indução. Dica: troque duas palavras-código e compare os comprimentos esperados.
    1. Para a fonte que emite `a` com probabilidade $0.9$, mostre que todo código de símbolos gasta pelo menos um bit por símbolo. Em seguida, codifique *pares* de símbolos como uma fonte de quatro símbolos usando o algoritmo de Huffman e confira o valor de $0.645$ bits por símbolo original citado no texto. Faça o mesmo para trincas. Como a folga acima da entropia se compara com o limite $1/n$ em cada caso?
    1. Considere o código de adivinhação linear com comprimentos $1, 2, \ldots, k-1, k-1$. Ordene as probabilidades, $p_1 \geq \cdots \geq p_k$, e mostre que o algoritmo de Huffman pode devolver esses comprimentos sempre que $p_i \geq \sum_{j > i} p_j$ para todo $i$, tornando a adivinhação linear um código de prefixo ótimo. A fonte $(0.4, 0.3, 0.2, 0.1)$ viola essa condição. A adivinhação linear é ótima para ela?
   :exlabel:`ex_mdl-coding-compression-huffman`

<!--en:8fbfa6d4-->
1. [code] **Codificação aritmética exata.** ● O estreitamento de intervalos da :numref:`subsec_mdl-arithmetic-coding` armazena `lo` e `hi` como números de ponto flutuante. Sorteie uma mensagem de $n = 1000$ símbolos, cada um igual a `a` com probabilidade $0.9$ e `b` caso contrário.
    1. Execute o estreitamento em ponto flutuante nessa mensagem com o modelo $q(\texttt{a}) = 0.9$. Após quantos símbolos `hi - lo` difere pela primeira vez do produto das probabilidades em mais de $0.1\%$, e após quantos símbolos torna-se zero? Relacione ambas as respostas à mantissa de $53$ bits de um número de precisão dupla.
    1. Repita o estreitamento usando números racionais exatos (`fractions.Fraction`). Especifique um ponto do intervalo final tal como faz a célula do texto, escreva um decodificador que reproduza o modelo para recuperar a mensagem e compare o comprimento do código com a surpresa da mensagem e com $n H_2(0.9, 0.1)$.
    1. Codifique a mesma mensagem usando o modelo descasado $q(\texttt{a}) = 0.7$. Compare o aumento no comprimento do código com $n D_{\textrm{KL}}^{(2)}(P \| Q)$. Por que os dois números diferem em uma única mensagem?
   :exlabel:`ex_mdl-information-theory-exact-arithmetic-coding`

<!--en:79ac6bd0-->
1. [extended] **Compressão adaptativa por modelos de contexto.** ●● A função `adaptive_bits` do texto calcula um comprimento completo de descrição no sentido da :eqref:`eq_mdl-mdl`, já embutindo o custo de aprender o modelo. Pela :eqref:`eq_mdl-arith-bound`, um codificador aritmético conduzido por suas previsões gasta no máximo dois bits a mais. :citet:`Blier.Ollivier.2018` usam códigos prequenciais desse tipo para medir o comprimento de descrição de redes profundas.
    1. Estenda o experimento do texto para $m = 0, 1, \ldots, 8$. Para cada $m$, compare o comprimento do código adaptativo com a entropia cruzada por caractere do modelo de ordem $m$ cujas contagens são extraídas do texto inteiro, e também com o `zlib`.
    1. Explique por que o comprimento do código adaptativo atinge um mínimo em função de $m$, enquanto a entropia cruzada do modelo ajustado continua caindo. Qual ordem o MDL seleciona? Qual termo da :eqref:`eq_mdl-mdl` a entropia cruzada do modelo ajustado deixa de fora?
    1. Projete um modelo adaptativo que combine contextos de várias ordens, por exemplo recorrendo a contextos mais curtos quando um contexto longo tiver poucas contagens. Apresente uma tabela com os bits por caractere de todos os modelos testados, junto com o `zlib`, e um parágrafo sobre a escolha de projeto que mais fez diferença.
   :exlabel:`ex_mdl-information-theory-adaptive-compression`

<!--en:47d4aee8-->
1. **Código em duas partes para uma moeda.** ● Uma sequência $\mathcal{D}$ de $n$ lançamentos de moeda contém $j$ caras, e $\hat\theta = j/n$. A hipótese $\mathcal{M}_0$ é a moeda honesta: não possui parâmetro para descrever e tem $L(\mathcal{D} \mid \mathcal{M}_0) = n$ bits. A hipótese $\mathcal{M}_1$ é uma moeda com viés $\theta$. Seu codificador envia o ponto $\theta_q$ mais próximo de $\hat\theta$ em uma grade de espaçamento $\Delta$ em $(0, 1)$, ao custo de $L(\mathcal{M}_1) = \log_2(1/\Delta)$ bits, sendo $n$ e $\Delta$ conhecidos pelo decodificador.
    1. Use a decomposição da :eqref:`eq_mdl-ce2-decomp` para mostrar que $L(\mathcal{D} \mid \mathcal{M}_1) = n H_2(\hat\theta, 1 - \hat\theta)
       + n D_{\textrm{KL}}^{(2)}(\hat\theta \,\|\, \theta_q)$, em que a divergência KL é a das distribuições de Bernoulli com esses parâmetros. Em nats, essa divergência KL vale $(\theta_q - \hat\theta)^2 / \big(2\hat\theta(1 - \hat\theta)\big)$ em segunda ordem. Deduza essa expansão e mostre que o comprimento total na :eqref:`eq_mdl-mdl` de $\mathcal{M}_1$ excede $n H_2(\hat\theta, 1 - \hat\theta)$ em no máximo cerca de $\log_2(1/\Delta) + n\Delta^2 /
       \big(8\hat\theta(1 - \hat\theta) \ln 2\big)$ bits.
    1. Qual espaçamento $\Delta$ minimiza esse limite? O decodificador precisa conhecer $\Delta$ antes de decodificar $\theta_q$. Por que o código não pode, portanto, usar esse minimizador? Mostre que o espaçamento $\Delta = 1/\sqrt{n}$, que depende apenas de $n$, produz um excesso de $\tfrac{1}{2}\log_2 n + O(1)$ bits sempre que $\hat\theta$ permanece afastado de $0$ e $1$.
    1. Tome $n = 1000$ e a aproximação $L(\mathcal{M}_1) + L(\mathcal{D} \mid \mathcal{M}_1) \approx
       n H_2(\hat\theta, 1 - \hat\theta) + \tfrac{1}{2}\log_2 n$ bits. O texto mostrou que $\mathcal{M}_1$ vence em $j = 600$ por $24$ bits. Qual hipótese vence em $j = 520$? Aproximadamente quão distante de $n/2$ deve ficar $j$ para que $\mathcal{M}_1$ vença, e a quantos desvios padrão $\sqrt{n}/2$ de $j$ sob a moeda honesta isso corresponde?
   :exlabel:`ex_mdl-information-theory-two-part-coin`

<!--en:729de451-->
1. **Taxa de entropia de uma cadeia de dois estados.** Uma cadeia em $\{\texttt{a},
   \texttt{b}\}$ transita de `a` para `b` com probabilidade $0.1$ e de `b` para `a` com probabilidade $0.3$, iniciando em sua distribuição estacionária.
    1. Encontre a distribuição estacionária e $H(X_1)$ em bits.
    1. Mostre que $H(X_n \mid X_{n-1}) = \sum_s \pi_s H_2(r_s, 1 - r_s)$ bits, em que $\pi$ é a distribuição estacionária e $r_s$ é a probabilidade de saída do estado $s$, e que a taxa de entropia coincide com esse valor. Calcule-o.
    1. Mostre que $\tfrac1n H(X_1, \ldots, X_n) = \tfrac1n\big(H(X_1) +
       (n-1) H_{\textrm{rate}}\big)$ e que essa expressão decresce até $H_{\textrm{rate}}$.
    1. Considere dois limites. Com ambas as probabilidades de saída iguais a $\tfrac12$, a cadeia é i.i.d. e a taxa vale $1$ bit. Com ambas iguais a $r$, a taxa tende a $0$ quando $r \to 0$, enquanto $H(X_1)$ permanece em $1$ bit. O que $H(X_1)$ informa sobre quão bem a cadeia pode ser comprimida?
    1. [code] Simule $10^5$ passos da primeira cadeia e codifique-os com `adaptive_bits` do texto nas ordens $0$, $1$ e $2$. Quais ordens atingem a taxa de entropia, e para qual valor converge o comprimento na ordem $0$?
   :exlabel:`ex_mdl-coding-compression-markov-entropy-rate`

<!--en:5273ed94-->
1. [code] **Conjuntos típicos e conjuntos de alta probabilidade.** ● O código da :numref:`subsec_mdl-aep` declara típica uma sequência binária de comprimento $n = 200$ de uma fonte de Bernoulli com $p = 0.3$ quando sua surpresa por símbolo dista até $\delta = 0.1$ bit da entropia $H$ em bits. Ele encontra $2^{188.8}$ sequências típicas, dentro dos limites $0.989 \cdot 2^{156.3} \leq |A_\delta| \leq 2^{196.3}$ da proposição da AEP e bem acima de $2^{nH} = 2^{176.3}$.
    1. Qual é a sequência mais provável? Calcule sua surpresa por símbolo e decida se ela é típica. Por que essa sequência não faz diferença para a compressão?
    1. Seja $A$ o conjunto típico e seja $B$ qualquer conjunto de sequências com $P(B) \geq 1 - \eta$. Mostre que $P(A \cap B) \geq 1 - \eta - P(A^c)$ e conclua que $|B| \geq \big(1 - \eta - P(A^c)\big)\, 2^{n(H - \delta)}$.
    1. O menor conjunto com probabilidade pelo menos $0.9$ reúne sequências em ordem decrescente de probabilidade. Agrupe as sequências pelo número $j$ de uns, tal como faz o código, e calcule $\tfrac{1}{n}\log_2$ do tamanho desse conjunto para $n = 200$, $1000$, $5000$ e $20000$. Compare o resultado com $H$ e com $\tfrac{1}{n}\log_2 |A_\delta|$ nos mesmos valores de $n$. Qual dos dois conjuntos cresce como $2^{nH}$, e por que o conjunto típico com $\delta$ fixo não cresce assim?

   *Adaptado de David Tse, [EE376A/Stats376A: Information Theory, Homework 2](https://web.stanford.edu/~kedart/ee376a_winter1617/hw2.pdf), Problema 6.*
   :exlabel:`ex_mdl-information-theory-typical-sets`

<!--en:066c53fb-->
1. **Perplexidade entre diferentes tokenizadores.** A perplexidade é calculada por token, logo depende de como um texto é segmentado em tokens.
    1. Mostre que $b^{\textrm{CE}_b}$ assume o mesmo valor para toda base logarítmica $b$, em que $\textrm{CE}_b$ é a entropia cruzada por token na base $b$.
    1. Dois modelos de linguagem são avaliados no mesmo texto de $10^6$ caracteres. O tokenizador do modelo A divide-o em $2.5 \times 10^5$ tokens, e A atinge perplexidade por token igual a $20$. O tokenizador do modelo B divide-o em $6.7 \times 10^5$ tokens, e B atinge perplexidade por token igual a $8$. Converta ambos os resultados para bits por caractere usando a :eqref:`eq_mdl-bpc`. Qual modelo prevê melhor o texto?
    1. Suponha que a taxa de entropia do texto seja de um bit por caractere, valor situado dentro da faixa estimada por :citet:`Shannon.1951` para o inglês. Pela :eqref:`eq_mdl-ppl-floor`, a perplexidade esperada por token é pelo menos $2^{H}$, em que $H$ é a taxa de entropia por *token* em bits. Qual é a menor perplexidade que qualquer modelo pode alcançar em esperança com o tokenizador de A, e com o de B? Quão distante cada modelo está de seu piso?
    1. Explique em duas frases por que as duas perplexidades não podem ser comparadas diretamente, enquanto os dois valores de bits por caractere podem.
   :exlabel:`ex_mdl-information-theory-show-that-perplexity-does`

<!--en:b609883f-->
[Discussões](https://d2l.discourse.group/t/36865)

<!--en:4f6d93c6-->
Códigos, Compressão e Perplexidade<br>**códigos de prefixo · desigualdade de Kraft · codificação aritmética · MDL · taxa de entropia · AEP · perplexidade**

<!--en:df5ebabc-->
::: {.slide title="Por Que uma Melhor Previsão Produz um Arquivo Menor?"}

<!--en:d0ab186a-->
[Motivação e Pergunta Central]{.kicker}

<!--en:689f618c-->
- **Comprimindo *The Time Machine* ($173{,}428$ caracteres, $27$ símbolos):** ASCII bruto gasta $8.00\text{ bpc}$, código fixo de 27 símbolos gasta $4.75\text{ bpc}$, `zlib -9` gasta $2.84\text{ bpc}$, e um minúsculo modelo adaptativo de caracteres de ordem 3 atinge **$2.55\text{ bpc}$**.

<!--en:b174d907-->
- **Previsão = compressão:** qualquer modelo causal $q(x_i \mid x_{<i})$ acoplado a um codificador aritmético armazena $n$ símbolos em $-\sum_{i=1}^n \log_2 q(x_i \mid x_{<i}) + 2$ bits.

<!--en:4d3f989f-->
::: {.slide title="Códigos Livres de Prefixo e Árvores Binárias de Codificação"}

<!--en:4082f2e0-->
[Segmentação Sem Ambiguidade]{.kicker}

<!--en:762adc7f-->
Como pode um receptor segmentar um fluxo binário concatenado sem caracteres delimitadores entre símbolos?

<!--en:7e11e393-->
- **Garantia livre de prefixo:** um código de símbolos é *livre de prefixo* se nenhuma palavra-código for prefixo de outra. O fluxo `110010111` sob $\{0, 10, 110, 111\}$ segmenta-se de forma única e instantânea como `110|0|10|111`.

<!--en:51955d5f-->
- **Geometria da árvore binária:** cada palavra-código de comprimento $\ell_i$ ocupa uma folha na profundidade $\ell_i$ e poda todos os descendentes abaixo dela, consumindo uma fração $2^{-\ell_i}$ da árvore binária completa.

<!--en:a2687b4e-->
- **Esgotando a árvore:** os comprimentos $(1, 2, 3, 3)$ gastam $\tfrac12 + \tfrac14 + \tfrac18 + \tfrac18 = 1$, sem deixar folhas livres.

<!--en:096af2be-->
::: {.slide title="Desigualdade de Kraft: A Demonstração por Intervalos Diádicos"}

<!--en:85a58c15-->
[Existência de Códigos de Prefixo]{.kicker}

<!--en:7c474ad8-->
Existe um código binário livre de prefixo com comprimentos inteiros $\ell_1, \ldots, \ell_k$ se e somente se:

<!--en:efb0a4e8-->
- **Necessidade ($\Rightarrow$):** uma palavra-código $c$ de comprimento $\ell$ corresponde ao intervalo diádico $[0.c, 0.c + 2^{-\ell}) \subset [0, 1)$. Livre de prefixo $\iff$ intervalos disjuntos $\implies$ largura total $\le 1$.

<!--en:ce01114c-->
- **Suficiência ($\Leftarrow$):** ordene $\ell_1 \le \cdots \le \ell_k$ e disponha larguras $2^{-\ell_i}$ da esquerda para a direita; cada início $s_i$ é múltiplo inteiro de $2^{-\ell_i}$.

<!--en:47480ced-->
::: {.slide title="Comprimentos Ótimos de Palavras-Código Igualam a Surpresa"}

<!--en:8f19752f-->
[Dedução por Multiplicadores de Lagrange]{.kicker}

<!--en:2d4b40a7-->
Dadas as probabilidades dos símbolos $P = (p_1, \ldots, p_k)$, quais comprimentos de palavras-código minimizam o comprimento esperado $\mathbb{E}[\ell] = \sum_{i=1}^k p_i \ell_i$ sujeito ao orçamento de Kraft $\sum_{i=1}^k 2^{-\ell_i} = 1$?

<!--en:b0b1fca3-->
- **Relaxação contínua via multiplicadores de Lagrange:** diferenciar o lagrangiano $\sum_i p_i \ell_i + \lambda(\sum_i 2^{-\ell_i} - 1)$ em relação a $\ell_i$ impõe $p_i - \lambda (\ln 2) 2^{-\ell_i} = 0$, logo $2^{-\ell_i} \propto p_i$. Somar sobre $i$ força $2^{-\ell_i} = p_i$:
  $$\ell_i^* = \log_2 \frac{1}{p_i}, \qquad \mathbb{E}[\ell^*] = \sum_{i=1}^k p_i \log_2 \frac{1}{p_i} = H_2(P)$$

<!--en:40fd5b07-->
- **Arredondamento inteiro (código de Shannon):** palavras-código reais exigem comprimentos inteiros. Arredondar cada comprimento ideal para cima fornece os **comprimentos de Shannon** $\ell_i = \lceil \log_2(1/p_i) \rceil$, que satisfazem automaticamente $2^{-\ell_i} \le p_i$ e passam no teste de Kraft ($\sum_i 2^{-\ell_i} \le \sum_i p_i = 1$).

<!--en:c27ed736-->
::: {.slide title="O Enquadramento Fundamental de Entropia para Códigos de Prefixo"}

<!--en:a472bb1d-->
[Limites de Codificação de Fonte de Shannon]{.kicker}

<!--en:1d4dbac1-->
Com orçamento de Kraft utilizado $Z = \sum_i 2^{-\ell_i} \le 1$ e distribuição implícita $q_i = 2^{-\ell_i}/Z$, o comprimento esperado divide-se em três termos:

<!--en:62fad30a-->
- **Enquadramento de Shannon:** escolher $\ell_i = \lceil \log_2(1/p_i) \rceil < \log_2(1/p_i) + 1$ garante $H_2(P) \le \mathbb{E}_P[\ell] < H_2(P) + 1$.

<!--en:a328b4e4-->
::: {.slide title="Códigos de Shannon vs. Huffman e o Piso de 1 Bit"}

<!--en:2f633b76-->
[Códigos Ótimos de Símbolos]{.kicker}

<!--en:1d6955b0-->
- **Fusão gulosa de Huffman:** funde repetidamente os dois símbolos mais raros de modo que $Z = 1$, reduzindo o comprimento esperado em $P = (0.6, 0.3, 0.1)$ dos $1.60$ bits de Shannon para $1.40$ bits ($H_2 = 1.295$).

<!--en:a0afcaaa-->
- **A barreira de 1 bit por símbolo:** como toda palavra-código tem $\ell_i \ge 1$, *nenhum código de símbolos* consegue baixar de $1.00$ bit/símbolo — mesmo quando $P(\texttt{a}) = 0.9$ tem $H_2(P) = 0.469$ bits.

<!--en:9f056d36-->
::: {.slide title="Códigos Descasados: A Entropia Cruzada É o Tamanho do Arquivo"}

<!--en:21aa5e6d-->
[Codificando sob um Modelo Q]{.kicker}

<!--en:809fc5c0-->
Quando construímos um código de Shannon $\ell_i = \lceil \log_2(1/q_i) \rceil$ a partir de um modelo $Q$ e o aplicamos a dados sorteados de $P$, seu comprimento esperado fica enquadrado pela entropia cruzada $\textrm{CE}_2(P, Q) = H_2(P) + D_{\textrm{KL}}^{(2)}(P \| Q)$:

<!--en:0fe7bec0-->
::: {.slide title="Codificação Aritmética: Um Único Intervalo por Mensagem"}

<!--en:76c9b6ec-->
[Códigos de Fluxo]{.kicker}

<!--en:90fe86e4-->
A **codificação aritmética** atinge a eficiência da codificação em blocos sem tabela de consulta ao mapear dinamicamente toda uma mensagem de $n$ símbolos $x_{1:n}$ em um subintervalo de $[0, 1)$ com largura $w = \prod_{i=1}^n q(x_i \mid x_{<i})$:

<!--en:398c375a-->
- No passo $i$, o codificador subdivide o intervalo atual $[lo, hi)$ em proporção a $q(\cdot \mid x_{<i})$ e retém a fatia correspondente ao símbolo observado $x_i$.

<!--en:e07c8192-->
::: {.slide title="O Limite de Sobrecarga de Dois Bits da Codificação Aritmética"}

<!--en:ad3980ce-->
[Seleção de Intervalo Diádico]{.kicker}

<!--en:be3a9948-->
Para especificar um intervalo diádico $[m 2^{-\ell}, (m+1)2^{-\ell})$ inteiramente contido em $[lo, hi)$ de largura $w = \prod_{i=1}^n q(x_i \mid x_{<i})$, defina $\ell = \lceil\log_2(1/w)\rceil + 1$ ($2^{-\ell} \le w/2$):

<!--en:5b3e0420-->
- **Arredondamento amortizado:** o arredondamento ocorre *uma única vez* para a mensagem inteira, de modo que a sobrecarga por símbolo $2/n \to 0$ quando $n \to \infty$.

<!--en:b6ea2d63-->
::: {.slide title="Codificação Aritmética em Código: 6 Bits vs. 13 Bits"}

<!--en:c8d0d138-->
[Demonstração Prática]{.kicker}

<!--en:d18a834c-->
Na mensagem de 10 símbolos `aaaaaaaaba` ($4.69$ bits de surpresa sob $q(\texttt{a}) = 0.9$), a codificação aritmética emite a palavra-código de 6 bits `011001`, enquanto a codificação de Shannon símbolo a símbolo gasta 13 bits:

<!--en:ee2c364b-->
**Armadilha de sistemas (underflow em ponto flutuante de 53 bits):** a precisão dupla ingênua IEEE-754 (`float64`) sofre underflow de `hi - lo` para zero após $\sim 100$ símbolos. Codificadores de produção usam registradores inteiros de largura fixa e emitem os bits mais significativos assim que `lo` e `hi` coincidem no bit de topo.

<!--en:8929d7fa-->
::: {.slide title="Qualquer Modelo de Linguagem Autorregressivo É um Compressor"}

<!--en:12794386-->
[Modelos Adaptativos e Pré-Treinados]{.kicker}

<!--en:0002b5ce-->
Como a codificação aritmética exige apenas probabilidades do próximo símbolo $q(\cdot \mid x_{<i})$, *qualquer* preditor causal (de uma tabela de n-gramas a um LLM Transformer) torna-se um compressor sem perdas:

<!--en:a8a09d86-->
- **Modelo adaptativo de contagem de ordem $m$:** prevê o caractere $x_i$ a partir do contexto anterior de $m$ caracteres $s = x_{i-m:i}$ usando contagens acumuladas suavizadas com soma de $\tfrac12$ (Krichevsky–Trofimov, $k = 27$):
  $$q(x \mid s) = \frac{c(s, x) + 1/2}{c(s) + k/2}$$

<!--en:da253bdd-->
- **Zero sobrecarga de transmissão de parâmetros:** as contagens são atualizadas *após* codificar cada caractere, de modo que o decodificador atualiza contagens idênticas em sincronia sem receber uma tabela no cabeçalho.

<!--en:9243f885-->
::: {.slide title="Qualquer Modelo de Linguagem Autorregressivo É um Compressor (cont.)"}

<!--en:12794386-2-->
[Modelos Adaptativos e Pré-Treinados]{.kicker}

<!--en:288fbc5c-->
::: {.slide title="Comprimindo The Time Machine: Contrapartida do Contexto"}

<!--en:34ccdfa8-->
[Benchmark Empírico de Compressão]{.kicker}

<!--en:1e616775-->
Avaliar comprimentos adaptativos de contexto $m \in \{0, 1, 2, 3, 4\}$ em *The Time Machine* ($173{,}428$ caracteres) revela um compromisso entre viés, variância e aquecimento:

<!--en:5b055b1d-->
- **Por que a ordem 3 vence ($2.55$ bpc vs. `zlib` $2.84$ bpc):** três caracteres capturam morfemas do inglês e ainda ocorrem com frequência suficiente para preencher rapidamente as contagens; a ordem 4 ($27^4 \approx 530{,}000$ contextos) gasta mais bits aquecendo contextos raros do que o 4.º caractere economiza.

<!--en:29e69773-->
::: {.slide title="LLMs Pré-Treinados como Compressores Universais"}

<!--en:991563eb-->
[Contrapartida Paramétrica vs. Adaptativa]{.kicker}

<!--en:f3e3782d-->
- **LLM congelado de 70B + codificador aritmético (Delétang et al., 2023):** comprime patches brutos do ImageNet para **$43.4\%$** (superando os $58.5\%$ do PNG) e áudio do LibriSpeech para **$16.4\%$** (superando os $30.3\%$ do FLAC).

<!--en:ae9fa077-->
- **A ressalva do MDL em duas partes:** se o receptor ainda não possuir os $140\text{ GB}$ de pesos ($2$ bytes/parâmetro), transmitir o modelo infla um conjunto de dados de $1\text{ GB}$ para $>14{,}000\%$.

<!--en:9fa1a219-->
::: {.slide title="Comprimento Mínimo de Descrição (MDL) e BIC"}

<!--en:b190758a-->
[A Navalha de Occam em Bits]{.kicker}

<!--en:780a8e39-->
O **Comprimento Mínimo de Descrição (MDL)** seleciona o modelo $\mathcal{M}$ que minimiza o tamanho total do arquivo em duas partes:

<!--en:0952e315-->
- **Regra do BIC ($\tfrac12\log_2 n$ bits/parâmetro):** a incerteza empírica dos parâmetros escala como $1/\sqrt{n}$, de modo que uma grade de tamanho $\sqrt{n}$ custa $\approx 5$ bits em $n = 1{,}000$.

<!--en:8d8779eb-->
- **Vantagem prequencial adaptativa:** paga apenas pelos contextos que efetivamente aparecem no fluxo de texto.

<!--en:dbed82b7-->
::: {.slide title="Taxa de Entropia de Fontes Estacionárias com Memória"}

<!--en:1b5f9ef6-->
[Limite Fundamental para Sequências]{.kicker}

<!--en:2858e40b-->
Para um processo estocástico estacionário $X_1, X_2, \ldots$ com memória, o piso fundamental de compressão por símbolo é a **taxa de entropia**:

<!--en:daacc86c-->
- **Queda monótona com o contexto:** pela regra da cadeia $H(X_{1:n}) = \sum_{i=1}^n H(X_i \mid X_{<i})$ e pelo fato de que condicionar nunca aumenta a entropia, $H(X_n \mid X_{<n})$ e sua média de Cesàro $\frac{1}{n}H(X_{1:n})$ decrescem monotonicamente até $H_{\textrm{rate}}$.

<!--en:1072edcf-->
- **Exemplo de cadeia de Markov persistente:** seja $X_n \in \{\texttt{a}, \texttt{b}\}$ capaz de permanecer no estado atual com probabilidade $0.9$ e alternar com probabilidade $0.1$. Por simetria, a marginal é uniforme ($H(X_1) = 1\text{ bit}$), mas dado $X_{n-1}$ a entropia de transição é $H_{\textrm{rate}} = H(X_n \mid X_{n-1}) = H_2(0.9, 0.1) = 0.469\text{ bits/symbol}$.

<!--en:c1efbf3f-->
::: {.slide title="Atingindo e Limitando a Taxa de Entropia"}

<!--en:df413568-->
[Escada de Compressão do Inglês]{.kicker}

<!--en:da818ec5-->
- **Piso fundamental:** nenhum código de blocos unicamente decodificável pode obter média inferior a $H_{\textrm{rate}}$ bits/símbolo, enquanto a codificação aritmética sob o modelo condicional verdadeiro atinge $\frac{1}{n}H(X_{1:n}) + \frac{2}{n} \to H_{\textrm{rate}}$.

<!--en:5d175a70-->
- **Progressão no inglês ($\textrm{PPL} = 2^{\textrm{bpc}}$):** cai do código uniforme de $4.75\text{ bpc}$ ($\textrm{PPL} = 27$) para unigramas em $4.08\text{ bpc}$, `zlib` em $2.84\text{ bpc}$, ordem 3 em $2.55\text{ bpc}$ ($\textrm{PPL} = 5.84$), modelo neural de linguagem em $1.73\text{ bpc}$ e os limites humanos de Shannon de $0.6\text{–}1.3\text{ bpc}$ ($\textrm{PPL} \approx 1.5\text{–}2.5$).

<!--en:2b047ccb-->
::: {.slide title="A Propriedade de Equipartição Assintótica (AEP)"}

<!--en:e40900fb-->
[Sequências Típicas]{.kicker}

<!--en:e5ccdfce-->
Para sorteios i.i.d. $X_1, \ldots, X_n \sim P$ com entropia binária $H = H_2(P)$, a lei fraca dos grandes números implica $-\frac{1}{n}\log_2 P(X_{1:n}) = -\frac{1}{n}\sum_{i=1}^n \log_2 P(X_i) \xrightarrow{P} H$. O **conjunto típico** com tolerância $\delta > 0$ é:

<!--en:bdf53575-->
- **1. Concentração ($P(A_\delta) \to 1$):** quase toda a massa de probabilidade concentra-se dentro de $A_\delta$ quando $n \to \infty$.

<!--en:bb0eafb6-->
- **2. Equipartição de probabilidade:** toda sequência típica $x_{1:n} \in A_\delta$ tem probabilidade $2^{-n(H+\delta)} < P(x_{1:n}) < 2^{-n(H-\delta)}$.

<!--en:76f57354-->
- **3. Cardinalidade exponencial ($|A_\delta| \approx 2^{nH}$):** somar os limites de probabilidade sobre $A_\delta$ fornece $(1-\eta)2^{n(H-\delta)} \le |A_\delta| \le 2^{n(H+\delta)}$, provando que indexar $A_\delta$ consome $n(H+\delta)$ bits, enquanto qualquer código de comprimento fixo com taxa $R < H$ falha com probabilidade $\to 1$.

<!--en:4278d2c7-->
::: {.slide title="Sequências Típicas Não São as Mais Prováveis"}

<!--en:8753fe86-->
[Geometria do Conjunto Típico]{.kicker}

<!--en:2d164132-->
Para $n = 200$ bits i.i.d. $\textrm{Bernoulli}(0.3)$ ($H = 0.881\text{ bits}$, $nH = 176.3\text{ bits}$, $\delta = 0.1$), o somatório binomial exato contabiliza o conjunto típico ($44 \le j \le 76$ uns):

<!--en:1e5a55c1-->
::: {.slide title="Separando Massa de Probabilidade e Contagem de Sequências"}

<!--en:f2c792d9-->
[Visualizando a Concentração da AEP]{.kicker}

<!--en:2501cbeb-->
Por que o conjunto típico concentra-se em torno de $j = np = 60$ uns, em vez de $j = 0$ ou $j = 100$?

<!--en:69b2c525-->
- **Sequência mais provável ($j = 0$, apenas zeros):** tem probabilidade individual $0.7^{200} = 2^{-103}$, mas existe apenas $\binom{200}{0} = 1$ sequência assim, logo ela é completamente atípica ($0.515\text{ bits/symbol} \notin H \pm \delta$).

<!--en:8c6494e7-->
- **Sequências mais numerosas ($j = 100$ uns):** existem $\binom{200}{100} = 2^{195.9}$ sequências, mas cada uma tem probabilidade minúscula $2^{-225}$, somando apenas $2^{-29}$.

<!--en:8b53fb2f-->
- **Faixa típica ($j \approx 60$):** o produto $\binom{n}{j} p^j (1-p)^{n-j}$ atinge o pico em que $2^{172.2}$ sequências carregam cada uma $\approx 2^{-176.3}$.

<!--en:00b96ff0-->
::: {.slide title="A Perplexidade É um Comprimento de Código Exponenciado"}

<!--en:577fed3b-->
[Avaliação de Modelos de Linguagem]{.kicker}

<!--en:4828e5e6-->
Modelos de linguagem reportam a perda de entropia cruzada fora da amostra $\textrm{CE} = -\frac{1}{n}\sum_{i=1}^n \log q(x_i \mid x_{<i})$ por meio de sua exponencial, a **perplexidade**:

<!--en:ac23732f-->
- **Invariância de base:** como $e^{\textrm{CE}} = 2^{\textrm{CE}/\ln 2} = b^{\textrm{CE}_b}$, a perplexidade é idêntica independentemente de a perda ser calculada em nats ou em bits.

<!--en:9f63982f-->
- **Fator efetivo de ramificação:** um modelo que espalha probabilidade uniformemente sobre $k$ próximos tokens plausíveis a cada passo tem $\textrm{CE}_2 = \log_2 k$ bits e $\textrm{PPL} = k$; um preditor determinístico perfeito tem $\textrm{PPL} = 1$.

<!--en:f398a658-->
- **Interpretabilidade em *The Time Machine*:** o contexto de ordem 3 reduz a incerteza sobre o próximo caractere de $27$ possibilidades para um fator efetivo de ramificação de $5.84$ (aproximadamente o lançamento de um dado de seis faces por caractere).

<!--en:d33fea00-->
::: {.slide title="O Piso da Perplexidade Esperada: 2 Elevado à Taxa"}

<!--en:40fb7551-->
[Dedução por Gibbs + Jensen]{.kicker}

<!--en:f9390466-->
Quão baixa pode ser a perplexidade esperada em sequências sorteadas de uma fonte estacionária com taxa de entropia $H_{\textrm{rate}}$ bits/token?

<!--en:0096fb46-->
**Proposição (piso de perplexidade):** para qualquer fonte estacionária $P$ e qualquer modelo autorregressivo $q$, valem $\mathbb{E}[\textrm{CE}] \ge H_{\textrm{rate}} \ln 2$ e $\mathbb{E}[\textrm{PPL}] = \mathbb{E}[e^{\textrm{CE}}] \ge 2^{H_{\textrm{rate}}}$.

<!--en:43fbbe6b-->
- **Passo 1 (desigualdade de Gibbs pontual):** condicionado ao prefixo $x_{<i}$, a perda esperada do modelo é pelo menos a entropia condicional verdadeira: $\mathbb{E}[-\log q(X_i \mid X_{<i})] \ge \mathbb{E}[-\log p(X_i \mid X_{<i})]$.

<!--en:72cc6028-->
- **Passo 2 (regra da cadeia e estacionariedade):** tomar a média sobre $i = 1, \ldots, n$ fornece $\mathbb{E}[\textrm{CE}] \ge \frac{\ln 2}{n}H(X_{1:n}) \ge H_{\textrm{rate}} \ln 2$.

<!--en:4276a7d9-->
- **Passo 3 (desigualdade de Jensen para $e^x$ convexa):** $\mathbb{E}[\textrm{PPL}] = \mathbb{E}[e^{\textrm{CE}}] \ge e^{\mathbb{E}[\textrm{CE}]} \ge e^{H_{\textrm{rate}}\ln 2} = 2^{H_{\textrm{rate}}}$. $\blacksquare$
  *(Atenção: o limite vale para a esperança $\mathbb{E}[\textrm{PPL}]$; uma única sequência sortuda de 10 caracteres formada apenas por $\texttt{a}$ sob $P(\texttt{a})=0.9$ pontua abaixo de $2^H = 1.38$ com probabilidade $0.9^{10} = 35\%$.)*

<!--en:6fb1241a-->
::: {.slide title="Comparando Perplexidade entre Diferentes Tokenizadores"}

<!--en:e07cd0b7-->
[Armadilha de Sistemas: Granularidade dos Tokens]{.kicker}

<!--en:0f533f6e-->
Como a perplexidade é definida *por token*, modelos com vocabulários diferentes devem ser comparados por meio de **bits por caractere (bpc)** ou **bits por byte (bpb)**:

<!--en:0c22ecff-->
- **Subpalavras longas vs. caracteres finos ($10^6$ caracteres):** o Modelo A ($2 \times 10^5$ tokens, $\textrm{PPL} = 32$) atinge **$1.00\text{ bpc}$**, superando o Modelo B ($5 \times 10^5$ tokens, $\textrm{PPL} = 8$, **$1.50\text{ bpc}$**) em $33\%$ apesar da perplexidade por token $4\times$ maior.

<!--en:f8bc10e9-->
::: {.slide title="Teste de Conceitos: Códigos de Prefixo, AEP e Perplexidade"}

<!--en:929b7671-->
[Teste de Conceitos]{.kicker}

<!--en:2c6482d1-->
Teste seu domínio sobre codificação de fonte e avaliação de modelos de linguagem:

<!--en:926f8480-->
1. **Comprimentos de Shannon vs. Huffman:** para $P = (0.6, 0.3, 0.1)$ ($H_2(P) = 1.295$ bits), quais comprimentos de palavras-código e comprimento esperado a regra de Shannon produz em comparação com o algoritmo de Huffman?

<!--en:08481864-->
2. **Indexação do conjunto típico vs. codificação aritmética:** para $n = 200$ sorteios de $\textrm{Bernoulli}(0.3)$ ($nH = 176.3$ bits), indexar o conjunto típico com $\delta = 0.1$ ($2^{188.8}$ sequências) gasta $189$ bits. Como a codificação aritmética se compara em comprimento esperado e taxa de falha?

<!--en:c24a41ca-->
3. **Referência de vocabulário uniforme:** um LLM recém-inicializado atribui probabilidade uniforme $1/50{,}000$ a cada token do vocabulário. Quais são sua perplexidade e sua perda em bits por token e em nats por token?

<!--en:557b98b6-->
**Respostas:**

<!--en:2ab0d8b7-->
1. **Códigos de símbolos:** Shannon arredonda as surpresas $(0.74, 1.74, 3.32)$ para cima até $(1, 2, 4)$, obtendo $\mathbb{E}[\ell] = 1.60\text{ bits}$ ($Z = 0.8125$). Huffman funde os dois símbolos mais raros para obter $(1, 2, 2)$, com $\mathbb{E}[\ell] = 1.40\text{ bits}$ ($Z = 1$).

<!--en:a976e473-->
2. **AEP vs. codificação aritmética:** indexar $A_{0.1}$ gasta $189\text{ bits}$ ($12.7$ bits acima de $nH$) e falha nos $1.1\%$ de mensagens fora de $A_{0.1}$; a codificação aritmética é estritamente sem perdas em *todas* as mensagens e tem média inferior a $nH + 2 = 178.3\text{ bits}$.

<!--en:1859996f-->
3. **LLM uniforme:** $\textrm{PPL} = 50{,}000$ (o fator de ramificação); a perda é $\log_2 50{,}000 \approx 15.61\text{ bits/token}$ ou $\ln 50{,}000 \approx 10.82\text{ nats/token}$.

<!--en:fa34cf5b-->
::: {.slide title="Resumo: Codificação de Fonte e Métricas de Compressão"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:8dfa436a-->
| Conceito / método | Fórmula matemática / limite | Sobrecarga por símbolo | Papel em aprendizado profundo / compressão |

<!--en:afb4b1b8-->
| **Desigualdade de Kraft** | $\sum_{i=1}^k 2^{-\ell_i} \le 1$ | Orçamento exato na árvore / diádico | Necessária e suficiente para códigos de prefixo / unicamente decodificáveis |

<!--en:e49b6b9d-->
| **Código de símbolos de Shannon** | $\ell_i = \lceil \log_2(1/q_i) \rceil$ | $\textrm{CE}_2(P, Q) \le \mathbb{E}_P[\ell] < \textrm{CE}_2 + 1$ | Conecta entropia cruzada e divergência KL ao comprimento das palavras-código |

<!--en:ee889380-->
| **Codificação aritmética** | Subintervalo de largura $w = \prod_i q(x_i \mid x_{<i})$ | $< \frac{2}{n}$ bits/símbolo ($\le 2$ bits no total) | Transforma qualquer LLM autorregressivo em um compressor universal |

<!--en:4be452fc-->
| **Princípio MDL** | $\min_{\mathcal{M}}[L(\mathcal{M}) + L(\mathcal{D} \mid \mathcal{M})]$ | $\approx \frac{1}{2}\log_2 n$ bits por parâmetro (BIC) | Penaliza diretamente em bits o sobreajuste de contexto e parâmetros |

<!--en:3d1e9406-->
| **Taxa de entropia** | $H_{\textrm{rate}} = \lim_{n\to\infty} H(X_n \mid X_{<n})$ | Piso irredutível para sequências estacionárias | Limite fundamental de compressão da linguagem ($\approx 1$ bpc) |

<!--en:d05d501a-->
| **Perplexidade e BPC** | $\textrm{PPL} = e^{\textrm{CE}} = 2^{\textrm{CE}_2}$, $\textrm{bpc} = \frac{n_{\textrm{tok}}}{n_{\textrm{char}}}\log_2 \textrm{PPL}$ | $\mathbb{E}[\textrm{PPL}] \ge 2^{H_{\textrm{rate}}}$ | Avalia LLMs; $\textrm{bpc}$ normaliza a comparação entre tokenizadores |
