<!--en:adf410d9-->
# Entropia, Entropia Cruzada e Divergência KL

<!--en:f457903e-->
Uma curva de perda é a primeira coisa que inspecionamos quando um classificador é treinado, e logo aprendemos a ler sua forma: uma curva decrescente é um bom sinal, enquanto uma curva plana levanta suspeitas. Os números em seu eixo vertical são mais difíceis de interpretar. Até agora, sabemos explicar apenas um deles. Um classificador recém-inicializado com dez classes apresenta uma perda em torno de $2.30$, valor que a :numref:`sec_mlp-implementation` usou como verificação básica em uma rede não treinada. Esse número é $\ln 10$, o custo de identificar um entre dez rótulos quando o modelo ainda considera todos os dez igualmente prováveis. A outra extremidade da curva levanta questões mais profundas. Uma perda final de $0.6$ é boa? Quando a curva se estabiliza, o platô indica um erro no treinamento ou uma propriedade inevitável dos dados? E, se alguns rótulos estiverem errados, quão baixo qualquer modelo pode esperar chegar?

<!--en:28fe09f3-->
A perda de entropia cruzada é a média de $-\log q(y)$, que mede o quão surpreso o modelo fica diante do rótulo $y$ que de fato ocorreu. Essa média divide-se naturalmente em duas partes. A primeira é a *entropia*: a surpresa média experimentada por alguém que já conhece a distribuição verdadeira dos rótulos. Como a entropia é fixada pelos próprios dados, nenhum modelo pode reduzi-la. A segunda parte é a *divergência de Kullback–Leibler (KL)*: a surpresa extra incorrida ao usar um modelo imperfeito em vez da verdade. Ela nunca é negativa e só se anula quando o modelo coincide com a distribuição verdadeira. Um valor de perda, portanto, só pode ser avaliado em relação a esse piso irredutível.

<!--en:0e108da0-->
Já encontramos duas dessas ideias no capítulo anterior: a máxima verossimilhança minimiza uma entropia cruzada (:numref:`subsec_mdl-nll-crossentropy`), e a divergência KL nunca é negativa (:numref:`subsec_mdl-max-entropy-derivation`), resultado conhecido como desigualdade de Gibbs. Enquanto lá esses fatos serviram como ferramentas, aqui eles são nosso tema principal. Começamos com um baralho de cartas e uma fonte de quatro símbolos, em que a entropia simplesmente conta perguntas de sim/não. A partir daí, comparamos pares de distribuições, retornamos ao nosso classificador para encontrar seu piso de perda e, por fim, examinamos o que muda quando os alvos são suavizados ou quando os resultados são números reais contínuos.

<!--en:7d145ddb-->
A base do logaritmo é apenas uma escolha de unidade: a base $2$ mede a informação em *bits*, enquanto a base $e$ a mede em *nats*. **Trabalhamos em nats ao longo de todo o texto**, acompanhando o logaritmo natural `log` usado nas bibliotecas numéricas e nas perdas de treinamento reportadas. Os bits são mais convenientes ao contar perguntas de sim/não, por isso marcamos grandezas em bits com um subscrito $2$, como em $H_2$ para a entropia. Um bit equivale a $\ln 2 \approx 0.693$ nats. A :numref:`tab_mdl-it-notation` reúne os símbolos utilizados ao longo deste capítulo.

<!--en:0c3e62aa-->
:Símbolos do capítulo de teoria da informação. A entropia binária $H_b(p)$ é uma função de um número, não de uma variável aleatória. A informação mútua $I(X;Y)$ e as cinco últimas linhas são definidas em seções posteriores.

<!--en:1f8afa60-->
| Símbolo | Significado | Unidade |

<!--en:a4ac8c20-->
| $I(x) = -\log p(x)$ | autoinformação (surpresa) do resultado $x$ (por convenção, a letra é compartilhada com a informação mútua $I(X;Y)$) | nats |

<!--en:ee222ec3-->
| $H(X)$, $H(P)$ | entropia de uma variável aleatória discreta ou distribuição; o subscrito $2$, como em $H_2$ e $\textrm{CE}_2$, indica bits | nats |

<!--en:7bbb2df2-->
| $H_b(p)$ | entropia binária de uma moeda com probabilidade de cara $p$ | nats |

<!--en:afd824fa-->
| $h(X)$ | entropia diferencial de uma variável aleatória contínua | nats, depende das unidades de $X$ |

<!--en:288cf38b-->
| $D_{\textrm{KL}}(P \Vert Q)$ | divergência KL de $P$ para $Q$ | nats |

<!--en:75c1fada-->
| $\textrm{CE}(P, Q)$ | entropia cruzada de $P$ para $Q$ | nats |

<!--en:c0862614-->
| $k$ | número de classes (tamanho do conjunto de resultados) | |

<!--en:b51256c3-->
| $n$ | número de exemplos, ou de símbolos em uma mensagem; a dimensão em $\mathbb{R}^n$ | |

<!--en:1561cbed-->
| $\mathbf{p}$, $\mathbf{q}$ | vetores de probabilidades sobre $k$ classes (verdade, modelo) | |

<!--en:51aa484c-->
| $\mathbf{z}$ | logits, com $\mathbf{q} = \mathrm{softmax}(\mathbf{z})$ | |

<!--en:841b4dfe-->
| $\epsilon$ | massa da suavização de rótulos (em seções posteriores, uma variável de ruído) | |

<!--en:3cc400e1-->
| $\tau$ | temperatura | |

<!--en:6f2a81a8-->
| $\rho$ | taxa de ruído nos rótulos: a probabilidade de um rótulo registrado não ser a classe limpa | |

<!--en:ad75907d-->
| $H(X \mid Y)$, $I(X;Y)$ | entropia condicional, informação mútua | nats |

<!--en:f4713f11-->
| $D_f(P \Vert Q)$ | f-divergência com função de divergência $f$ | |

<!--en:0b3c9cbe-->
| $T$ | crítico: função cujas médias sob duas distribuições delimitam uma divergência | |

<!--en:ef4a119e-->
| $g$ | função de teste de uma métrica de probabilidade integral | |

<!--en:80a4a113-->
| $\gamma$ | acoplamento (plano de transporte) entre duas distribuições | |

<!--en:da40b878-->
| $N$ | número de pontos em cada uma de duas amostras comparadas; número de candidatos em um lote contrastivo | |

<!--en:6d941be0-->
## Informação e Entropia

<!--en:af667dcc-->
### Autoinformação

<!--en:d09c1777-->
Considere quatro relatos sobre um baralho recém-embaralhado. “Vejo uma carta” não transmite nada, pois o evento é certo. “Vejo uma carta de copas” restringe o resultado a um de quatro naipes igualmente prováveis, “É o três de espadas” isola uma de $52$ cartas igualmente prováveis, e relatar a ordem do baralho inteiro identifica uma entre $52!$ ordenações possíveis. Quanto menos provável é um evento, mais aprendemos ao observá-lo. Shannon :cite:`Shannon.1948` quantificou essa ideia com a *autoinformação* de um resultado $x$ que ocorre com probabilidade $p(x)$,

<!--en:3873a44b-->
Essa grandeza também é chamada de *surpresa* (surprisal) do resultado, termo usado na :numref:`subsec_info_theory_basics`: quanto menos esperávamos um resultado, mais ele nos surpreende. Crucialmente, a surpresa pertence a quem atribuiu a probabilidade; assim, um modelo confiante e errado acha eventos comuns profundamente surpreendentes. Um evento certo carrega zero informação, e reduzir pela metade a probabilidade de um resultado acrescenta $\ln 2$ nats (um bit) à sua surpresa. Os três primeiros relatos sobre o baralho carregam $0$, $\ln 4 \approx 1.39$ e $\ln 52 \approx 3.95$ nats. Em bits, em que um bit é a informação obtida em um único lançamento de moeda justa, eles carregam $0$, $2$ e $5.70$.

<!--en:25909466-->
Por que escolher um logaritmo? Queremos três propriedades: um evento certo carrega zero informação, eventos mais raros carregam mais informação, e a informação de dois eventos independentes se soma. Como probabilidades independentes se multiplicam, a terceira exigência escreve-se $I(p_1 p_2) = I(p_1) + I(p_2)$. As únicas funções decrescentes que satisfazem essa identidade são múltiplos positivos de $-\log p$ (:citet:`Csiszar.2008`; o Exercício :exref:`ex_mdl-information-theory-show-that-self-information` desenvolve a demonstração). Escolher o fator constante equivale simplesmente a escolher a unidade.

<!--en:6835bc6a-->
![Autoinformação $I(x) = -\log p(x)$ em nats em função da probabilidade $p$. Eventos certos ($p = 1$) carregam zero informação, uma moeda justa ($p = \tfrac{1}{2}$) carrega $\ln 2 \approx 0.693$ nats, e a curva diverge quando $p \to 0$.](../img/mdl-it-self-info-curve.svg)

<!--en:68cafe39-->
A :numref:`fig_mdl-self-info-curve` traça a curva: ela é decrescente e convexa, atinge zero em $p = 1$ e diverge quando $p \to 0$. O quarto relato sobre o baralho, a ordem de todas as cartas, situa-se bem distante nessa curva, em $\ln 52!$. Podemos calcular seu valor por meio da função log-gama, $\ln 52! = \ln \Gamma(53)$, sem jamais formar o inteiro de 68 dígitos $52!$.

<!--en:e47ec18e-->
Especificar a ordem de um baralho embaralhado carrega $156$ nats, aproximadamente tanta informação quanto $226$ lançamentos de uma moeda justa.

<!--en:87229dba-->
### Entropia

<!--en:64fccc31-->
Só podemos calcular a surpresa depois que um resultado ocorre. Antes disso, podemos perguntar quão surpresos esperamos ficar em média. Seja $X$ uma variável aleatória discreta que assume o valor $x_i$ com probabilidade $p_i$. Sua *entropia* é a autoinformação esperada de seu resultado,

<!--en:92d985a1-->
com a convenção $0 \log 0 = 0$, justificada por continuidade ($t \log t \to 0$ quando $t \to 0$): um resultado impossível não contribui com nada. Como a entropia depende apenas da distribuição $P$ de $X$, escrevemos $H(P)$ e $H(X)$ indistintamente.

<!--en:7890b09e-->
Em um conjunto finito, a entropia em bits tem um significado operacional concreto: ela conta o número médio de perguntas de sim/não de que um bom inquiridor precisa para identificar o resultado. Tome a distribuição $P = (\tfrac12, \tfrac14, \tfrac18, \tfrac18)$ sobre quatro símbolos $a, b, c, d$. Levaremos esse exemplo ao longo da seção e o chamaremos de *fonte diádica*, já que todas as suas probabilidades são potências de $\tfrac12$. Um bom inquiridor pergunta primeiro “É $a$?”, resolvendo a questão na metade das vezes. Caso contrário, pergunta “É $b$?” e depois “É $c$?”, caso em que um “não” deixa apenas $d$. O número esperado de perguntas é

<!--en:25406378-->
o que coincide com a entropia em bits: $H_2(P) = \tfrac12 \log_2 2 + \tfrac14 \log_2 4 + 2 \cdot \tfrac18 \log_2 8
= 1.75$ bits, ou $1.213$ nats. Cada resultado é identificado em $\log_2(1/p_i)$ perguntas, que é sua autoinformação em bits.

<!--en:5f7a2ea5-->
Em contrapartida, um inquiridor que ignora as probabilidades pergunta “É $a$ ou $b$?” e depois “Qual dos dois?”, precisando sempre de $2$ perguntas. Observe que uma estratégia de perguntas é um código binário disfarçado: escreva $1$ para sim e $0$ para não, e a sequência de respostas que identifica um resultado torna-se sua palavra-código, aqui $1$, $01$, $001$ e $000$ para $a$, $b$, $c$ e $d$. A contagem média de perguntas coincidiu com a entropia aqui porque cada probabilidade era uma potência de $\tfrac12$. Na linguagem de códigos, a :numref:`sec_mdl-coding-compression` demonstra que essa contagem nunca fica longe: para qualquer distribuição em um conjunto finito, a melhor estratégia precisa, em média, de um número de perguntas entre $H_2$ e $H_2 + 1$.

<!--en:90789fe9-->
Em código, a função `entropy` mascara as probabilidades nulas, implementando $0 \log 0 = 0$. Vamos reutilizá-la ao longo de toda a seção, começando pela fonte diádica.

<!--en:d2e90601-->
Ela retorna os $1.75$ bits que contamos em perguntas.

<!--en:cdf9c16c-->
Como $0 \le p_i \le 1$, cada termo $-p_i \log p_i$ é não negativo, logo $H(X) \ge 0$, com igualdade apenas para uma massa pontual (uma variável cujo resultado é certo). Observe também que a entropia depende apenas da lista de probabilidades, e não dos valores numéricos ou nomes dos resultados. Uma variável que assuma os valores $1$, $100$, $10^6$ e $10^9$ com as probabilidades diádicas continua tendo uma entropia de $1.75$ bits.

<!--en:5c4e12c1-->
### Entropia Conjunta e Condicional

<!--en:6f122b6c-->
No aprendizado de máquina, um rótulo sempre vem pareado com uma entrada, e um caractere vem após o texto que o precede. Precisamos, portanto, tanto da entropia de duas variáveis tomadas em conjunto quanto da entropia que resta em uma variável quando a outra é conhecida. A primeira não exige nada de novo: um par $(X, Y)$ com função de massa de probabilidade conjunta $p(x, y)$ é simplesmente uma única variável aleatória cujos resultados são pares, de modo que sua *entropia conjunta* é $H(X, Y) = -\mathbb{E}[\log p(X, Y)]$. A *entropia condicional* é a surpresa média restante em $Y$ uma vez observado $X$,

<!--en:3f380818-->
em que $H(Y \mid X = x)$ é a entropia da distribuição condicional $p(\cdot \mid x)$. Como $\log p(x, y) = \log p(x) + \log p(y \mid x)$, tomar a esperança em ambos os lados produz a *regra da cadeia* para a entropia:

<!--en:a0115464-->
Em palavras, a entropia de um par é a entropia da primeira variável mais a incerteza que permanece na segunda uma vez conhecida a primeira. Aplicada repetidamente, a regra da cadeia fornece $H(X_1, \ldots, X_n) = \sum_{i=1}^n H(X_i \mid X_1, \ldots, X_{i-1})$: a entropia de uma sequência é a soma das entropias de seus símbolos, cada um condicionado a todos os símbolos anteriores. Um modelo de linguagem prevê texto nessa mesma ordem da esquerda para a direita, um símbolo por vez.

<!--en:68d4519e-->
O jogo de perguntas ilustra essa identidade diretamente. Seja $X$ a resposta à primeira pergunta, “É $a$?”, e seja $Y$ o resultado da fonte diádica. Como a resposta equivale a uma moeda justa, $H_2(X) = 1$ bit. Após “sim”, não resta nada a perguntar ($0$ bits). Após “não”, o resultado é $b$, $c$ ou $d$ com probabilidades $(\tfrac12, \tfrac14, \tfrac14)$, cuja entropia é $1.5$ bits. Tomando a média sobre as duas respostas, obtemos $H_2(Y \mid X) = \tfrac12 \cdot 0 + \tfrac12 \cdot 1.5 = 0.75$ bits. Pela regra da cadeia, $H_2(X, Y) = 1 + 0.75 = 1.75$ bits: a primeira resposta fornece um bit e as perguntas restantes fornecem o resto. Essa soma é igual a $H_2(Y)$, como deve ser: conhecer o resultado $Y$ determina por completo a resposta $X$, logo $H(X \mid Y) = 0$, e a regra da cadeia na ordem inversa escreve-se $H(X, Y) = H(Y) + 0$.

<!--en:d4d2990c-->
### Entropia Máxima em um Conjunto Finito

<!--en:f2d1aae7-->
Quão grande pode ser a entropia de uma variável com $k$ resultados? Comecemos pelo menor caso, um único lançamento de moeda. Uma variável de Bernoulli com probabilidade de cara $p$ tem a *entropia binária*

<!--en:58797f63-->
que é uma função do escalar $p$, e não de uma variável aleatória. A :numref:`fig_mdl-bernoulli-entropy` traça essa curva. A entropia anula-se em $p \in \{0, 1\}$, em que o resultado é certo, e atinge seu pico na moeda justa, $H_b(\tfrac12) = \ln 2 \approx 0.693$ nats (um bit). Uma moeda viesada com $p = 0.1$ tem $H_b(0.1) \approx 0.325$ nats, pois seu resultado é muito mais fácil de adivinhar.

<!--en:fa354ae4-->
![A entropia binária $H_b(p)$ em nats, simétrica em torno de $p = \tfrac{1}{2}$, onde atinge o pico de $\ln 2 \approx 0.693$ nats. Nos extremos determinísticos $p = 0$ e $p = 1$, o resultado não traz surpresa e a entropia se anula. A curva é côncava: qualquer corda fica abaixo dela.](../img/mdl-it-bernoulli-entropy.svg)

<!--en:afd29438-->
Observe que a curva é côncava: a corda que une quaisquer dois de seus pontos fica abaixo da curva. Ela atinge o pico na moeda uniforme, e o mesmo princípio vale para qualquer número finito de resultados. Se $X$ assume no máximo $k$ valores, então

<!--en:14279248-->
com igualdade se e somente se $X$ for uniforme sobre todos os $k$ valores. A distribuição uniforme espalha sua massa de probabilidade da forma mais equilibrada possível, tornando o resultado o mais difícil possível de adivinhar. Para quatro resultados, o limite superior é $\log_2 4 = 2$ bits, que fica $0.25$ bits acima dos $1.75$ bits da fonte diádica. Adiamos a demonstração por um instante até estabelecermos a desigualdade de Gibbs, ponto em que ela ocupará apenas uma linha. Como essa desigualdade compara duas distribuições, passamos agora à comparação de distribuições.

<!--en:9d469bf5-->
## Divergência KL e Entropia Cruzada

<!--en:3e606c39-->
### A Divergência de Kullback–Leibler

<!--en:d5e71d28-->
Suponha que queiramos medir quão mal um modelo $Q$ representa uma distribuição verdadeira $P$. A teoria da informação responde a isso com a *divergência de Kullback–Leibler (KL)*, também conhecida como *entropia relativa* :cite:`Kullback.Leibler.1951`: a surpresa extra média incorrida por alguém que acredita em $Q$ quando os resultados são na verdade sorteados de $P$. No jogo de perguntas, a divergência KL em bits é o número médio de perguntas extras de que uma estratégia projetada para $Q$ precisa em resultados sorteados de $P$, a menos do arredondamento para números inteiros de perguntas. Sejam $p$ e $q$ as funções de massa de probabilidade (ou densidades) de $P$ e $Q$. A divergência KL de $P$ para $Q$ é

<!--en:7257bc6e-->
A grandeza dentro da esperança é $\log p(x) - \log q(x) = (-\log q(x)) - (-\log p(x))$, que corresponde à surpresa de quem acredita em $Q$ menos a surpresa de quem acredita em $P$. Ela é positiva onde $Q$ subestima um resultado ($q(x) < p(x)$) e negativa onde $Q$ o superestima. A divergência KL calcula a média dessa diferença sob a distribuição verdadeira $P$.

<!--en:491eea98-->
Como $P$ fornece tanto as amostras quanto o numerador, a definição é assimétrica: em geral, $D_{\textrm{KL}}(P\|Q) \neq D_{\textrm{KL}}(Q\|P)$. Resultados com $p(x) = 0$ não contribuem com nada, seguindo a convenção $0 \log(0/q) = 0$. Se algum resultado tiver $p(x) > 0$ enquanto $q(x) = 0$, porém, então $D_{\textrm{KL}}(P\|Q) = +\infty$.

<!--en:0d345e6f-->
Um pequeno exemplo numérico torna a definição concreta, e o levaremos pelo restante da seção. Sejam $P = (0.6, 0.3, 0.1)$ a verdade e $Q = (0.2, 0.5, 0.3)$ um modelo sobre três resultados. Então

<!--en:d08211c5-->
enquanto a direção inversa fornece $D_{\textrm{KL}}(Q\|P) = 0.365$ nats. Em bits, as duas direções valem $0.571$ e $0.527$. Elas não apenas diferem, como o primeiro valor nos diz que um inquiridor que acredita em $Q$ faz $0.57$ pergunta a mais por resultado do que o necessário, na média ao longo de longas sequências de resultados sorteados de $P$.

<!--en:82b781df-->
Aqui está a divergência KL discreta em código, implementando $0 \log 0 = 0$ ao mascarar as probabilidades nulas de $P$, exatamente como fizemos em `entropy`. Nós a avaliamos em nosso par de exemplo nas duas direções, bem como em um modelo $Q' = (0.5, 0.5, 0)$ que declara o terceiro resultado impossível.

<!--en:443ec452-->
A segunda linha é a que devemos guardar. O modelo $Q'$ atribui probabilidade zero a um resultado que ocorre uma vez em dez, e sua divergência KL é infinita: um modelo que declara um evento impossível fica infinitamente surpreso quando esse evento acontece.

<!--en:0f9d1ad9-->
### Desigualdade de Gibbs

<!--en:767a295a-->
A surpresa extra média poderia algum dia ser negativa? Se pudesse, um modelo errado ficaria, em média, menos surpreso do que a própria verdade. A desigualdade de Gibbs :cite:`Gibbs.1902` descarta essa possibilidade: nenhum modelo supera a verdade em média. Como tudo o que se segue repousa sobre esse resultado, demonstramo-lo por completo como consequência de tomar a média de uma função côncava. Para qualquer função côncava $f$ e qualquer variável aleatória $X$ com média finita, a *desigualdade de Jensen* afirma que

<!--en:332c8906-->
Em palavras, calcular a média primeiro e aplicar $f$ depois produz o valor maior. Quando $X$ assume dois valores, isso é simplesmente a afirmação de que a corda fica abaixo da curva na :numref:`fig_mdl-bernoulli-entropy`. Se $f$ é estritamente côncava, a igualdade vale apenas quando $X$ é constante com probabilidade um (a :numref:`subsec_mdl-jensen` demonstra o caso geral). Precisamos da desigualdade de Jensen para uma única função, o logaritmo, que é estritamente côncavo: o logaritmo de uma média é pelo menos a média dos logaritmos.

<!--en:17cce663-->
**Proposição (desigualdade de Gibbs).** *Para quaisquer distribuições $P$ e $Q$ no mesmo espaço,*

<!--en:43ed68a2-->
*com igualdade se e somente se $P = Q$.*

<!--en:7c669841-->
**Demonstração.** Se $q(x) = 0$ para algum $x$ com $p(x) > 0$, então a divergência é $+\infty$ e não há nada a demonstrar; suponha, portanto, o contrário. Reescreva a divergência como menos a média de $\log(q(x)/p(x))$ sob $x \sim P$ e aplique a desigualdade de Jensen ao logaritmo:

<!--en:bbce3aab-->
O sinal de menos à frente inverte o “no máximo” de Jensen em “pelo menos”. O restante da demonstração ocorre na segunda linha. A esperança percorre o suporte de $P$, o conjunto de resultados com $p(x) > 0$. Os fatores $p(x)$ se cancelam, restando a probabilidade total segundo $Q$ desse suporte, um número no máximo igual a $1$, cujo logaritmo negativo é portanto não negativo. Para densidades contínuas, os mesmos passos valem com integrais no lugar de somas. Para que valha a igualdade, ambas as desigualdades devem ser exatas. Como o logaritmo é estritamente côncavo, a primeira só é uma igualdade quando $q(x)/p(x)$ é igual a uma constante $c$ para quase todo $x$ segundo $P$ (isto é, fora de um conjunto de probabilidade zero sob $P$), e a segunda exige $Q(\textrm{supp}\,P) = 1$. Somar (ou integrar) $q = c\,p$ sobre o suporte de $P$ força então $c = 1$, logo $q = p$ (novamente fora de um conjunto de probabilidade zero para densidades). $\blacksquare$

<!--en:cd80021e-->
A demonstração apoia-se em uma única ideia. Na média sobre a verdade, a razão $q/p$ vale no máximo $1$, de modo que a média de seu logaritmo vale no máximo $0$, com igualdade apenas quando $q/p$ não varia em nada (o que significa $q = p$). Um modelo só não incorre em surpresa extra quando está certo.

<!--en:47eed681-->
A desigualdade de Gibbs resolve de imediato o limite superior uniforme que deixamos sem demonstração. Para qualquer distribuição $P$ sobre $k$ resultados e a distribuição uniforme $U$ no mesmo conjunto, $D_{\textrm{KL}}(P\|U) = \sum_i p_i \log(k\,p_i) = \log k - H(P)$, que é não negativa e só se anula quando $P = U$.

<!--en:f0fcdff1-->
Ela também demonstra que o condicionamento não pode aumentar a entropia em média. Compare a distribuição conjunta de um par $(X, Y)$ com o produto de suas marginais. A razão logarítmica é $\log \frac{p(x, y)}{p(x)\,p(y)} = \log p(y \mid x) - \log p(y)$, cuja esperança sob a distribuição conjunta é $H(Y) - H(Y \mid X)$. Como essa esperança é uma divergência KL,

<!--en:edffd633-->
com igualdade se e somente se $X$ e $Y$ forem independentes. Em média, conhecer $X$ nunca torna $Y$ mais incerto. Uma observação *específica*, porém, pode fazê-lo. Suponha que $Y$ seja coroa com certeza quando $X = 0$, e uma moeda justa quando $X = 1$, em que $X = 1$ ocorre uma vez em cinco. No geral, $Y$ dá cara com probabilidade $0.1$, logo $H(Y) = H_b(0.1) \approx 0.325$ nats. Observar $X = 1$ eleva nossa incerteza sobre $Y$ para $\ln 2 \approx 0.693$ nats; ainda assim, a entropia condicional toma a média sobre ambos os resultados de $X$, resultando em $H(Y \mid X) = 0.2 \cdot 0.693 \approx 0.139$ nats, menos da metade de $H(Y)$.

<!--en:a20658a9-->
### Entropia Cruzada

<!--en:f5ee3160-->
Os classificadores são treinados com uma parente próxima da divergência KL. A *entropia cruzada* de $P$ para $Q$ é a surpresa média de quem acredita em $Q$ diante de resultados sorteados de $P$,

<!--en:cd24a0c6-->
Somar e subtrair $\log p(x)$ dentro da esperança, o que é válido sempre que $H(P)$ é finita, divide a surpresa do modelo na própria entropia da verdade mais o excesso de divergência:

<!--en:06c9ac1b-->
A entropia cruzada é, portanto, um piso de entropia irredutível mais um excesso não negativo: pela desigualdade de Gibbs, $\textrm{CE}(P, Q) \ge H(P)$, com igualdade se e somente se $Q = P$. Para o nosso par de exemplo, $\textrm{CE}(P, Q) = -(0.6 \ln 0.2 + 0.3 \ln 0.5 + 0.1 \ln 0.3) = 1.294$ nats e $H(P) = 0.898$ nats; a diferença entre eles, $0.396$ nats, é a divergência KL que calculamos anteriormente. Como $H(P)$ não depende de $Q$, minimizar a entropia cruzada em relação a $Q$ equivale a minimizar a divergência KL. A máxima verossimilhança em dados discretos faz exatamente isso: sua log-verossimilhança negativa média é a entropia cruzada da distribuição empírica dos dados para o modelo (:numref:`subsec_mdl-nll-crossentropy`).

<!--en:34d1a24b-->
A :numref:`fig_mdl-code-length-bars` ilustra essa decomposição no jogo de perguntas para a fonte diádica $P$ e o modelo uniforme $U = (\tfrac14, \tfrac14, \tfrac14, \tfrac14)$. Fazer perguntas adaptadas a $P$ exige $H_2(P) = 1.75$ perguntas em média. Fazer duas perguntas fixas sob a estratégia uniforme exige $\textrm{CE}_2(P, U) = 2$ perguntas, de modo que o desperdício é $D_{\textrm{KL}}(P\|U) = 0.25$ bits. Como uma estratégia de perguntas é um código binário, esses mesmos números representam comprimentos médios de palavras-código em bits por símbolo. (Para esse par específico, a divergência reversa $D_{\textrm{KL}}(U\|P)$ também coincide em $0.25$ bits, razão pela qual usamos outro par anteriormente para mostrar que a divergência KL é assimétrica.)

<!--en:a0762d01-->
![A decomposição da :eqref:`eq_mdl-ce_decomp` para a fonte diádica $P = (\tfrac{1}{2}, \tfrac{1}{4}, \tfrac{1}{8}, \tfrac{1}{8})$ e o modelo uniforme $U$, em bits. Fazer perguntas adaptadas a $P$ exige $H_2(P) = 1.75$ perguntas em média, fazer duas perguntas fixas exige $\textrm{CE}_2(P, U) = 2.0$, e o desperdício é $D_{\textrm{KL}}(P\|U) = 0.25$ bits.](../img/mdl-it-code-length-bars.svg)

<!--en:d7a5f8ef-->
### A Regra da Cadeia para a Divergência KL

<!--en:0e352f05-->
A entropia divide-se ao longo de um par: a surpresa em $(X, Y)$ é a surpresa em $X$ mais a surpresa restante em $Y$ (:numref:`subsec_mdl-joint-conditional-entropy`). A divergência KL divide-se da mesma maneira, e pelo mesmo motivo. Sejam $P_{X,Y}$ e $Q_{X,Y}$ duas distribuições conjuntas, fatoradas como $p(x, y) = p(x)\,p(y \mid x)$ e $q(x, y) = q(x)\,q(y \mid x)$. O logaritmo da razão $p(x, y)/q(x, y)$ é então uma soma de dois termos, e tomar a esperança sob $P_{X,Y}$ produz a *regra da cadeia* para a divergência KL:

<!--en:e75ed93a-->
Um modelo incorreto do par paga por seu erro sobre $X$ e depois, em média, por seu erro sobre $Y$ uma vez conhecido $X$. Note que a média é tomada sobre a verdade $P_X$, e não sobre o modelo. A identidade ocupa uma única linha de álgebra, mas o restante do livro apoia-se em três de suas consequências.

<!--en:d426c390-->
Primeiro, a divergência KL soma-se ao longo de coordenadas independentes. Se $X$ e $Y$ são independentes tanto sob $P$ quanto sob $Q$, o termo condicional deixa de depender de $x$, e a divergência do par é a soma das duas divergências. Dez sorteios independentes do nosso par de exemplo separam, assim, $P$ de $Q$ por $10 \cdot 0.396 = 3.96$ nats, razão pela qual amostras longas distinguem duas distribuições muito melhor do que amostras curtas. Segundo, a divergência entre duas distribuições conjuntas é pelo menos a divergência entre suas marginais, pois o termo condicional é não negativo pela desigualdade de Gibbs. Descartar uma variável só pode tornar duas distribuições mais difíceis de distinguir. Modelos de variáveis latentes apoiam-se nisso: a divergência conjunta sobre dados e variáveis latentes é, a menos de uma constante, o objetivo que eles conseguem calcular, e ela supera a divergência apenas sobre os dados pelo termo condicional, a lacuna do limite inferior da evidência (:numref:`sec_mdl-latent-em-elbo`). Terceiro, aplicar a regra repetidamente a uma sequência resulta em

<!--en:7bf29762-->
de modo que o excesso de perda de um modelo autorregressivo em uma sequência inteira é a soma de seus excessos de perda nos passos individuais. Prever bem cada próximo token é, portanto, a mesma tarefa que modelar bem a sequência inteira, e a :numref:`subsec_mdl-perplexity` usa essa decomposição para delimitar por baixo a perda de todo modelo de linguagem.

<!--en:996ce8b6-->
## A Perda de Classificação

<!--en:fce7da77-->
Em um problema de classificação com $k$ classes, o alvo para um único exemplo é a distribuição one-hot que concentra toda a sua massa no rótulo registrado $y$, enquanto o modelo produz uma distribuição prevista $\mathbf{q} = (q_1, \ldots, q_k)$. A entropia cruzada da :eqref:`eq_mdl-ce_def` entre elas reduz-se a um único termo, $-\log q_y$, que é simplesmente a surpresa do modelo diante do rótulo observado. Calculando a média sobre $n$ exemplos com rótulos $y_i$ e previsões $\mathbf{q}_i$, obtemos a *perda de entropia cruzada*

<!--en:4f10b806-->
medida em nats. Os frameworks de aprendizado profundo calculam essa perda diretamente a partir dos *logits* $\mathbf{z}$, as pontuações não normalizadas cujo softmax é $\mathbf{q}$. Eles aplicam internamente um log-softmax numericamente estável, pois formar primeiro as probabilidades pode gerar estouro superior para logits grandes e estouro inferior até $\log 0$ para logits muito negativos (:numref:`subsec_softmax-implementation-revisited`; a :numref:`subsec_mdl-stable-softmax` deduz a forma estável). Nas subseções a seguir, examinamos o que essa perda nos revela sobre ruído nos dados, calibração de probabilidades e alvos suavizados.

<!--en:0b39acbd-->
### A Perda Irredutível

<!--en:ccb51b6b-->
No início da seção, perguntamos quão baixo a perda pode chegar quando alguns rótulos estão errados. Em um conjunto de treinamento fixo, a resposta é pouco informativa: uma rede grande o bastante para memorizar o conjunto de dados consegue ajustar todos os rótulos registrados, inclusive os errados, levando a perda de treinamento para perto de zero. A pergunta só tem conteúdo real em exemplos novos que o modelo ainda não viu, e ali o alvo one-hot não é toda a verdade. Em dados reais, o rótulo raramente é uma função determinística da entrada: a mesma imagem pode receber rótulos diferentes por ambiguidade genuína ou erros de anotação. A verdade para uma entrada $\mathbf{x}$ é a distribuição condicional da qual seu rótulo é sorteado, e o rótulo registrado é uma única amostra dessa distribuição.

<!--en:b8998ea3-->
Suponha que a entrada $\mathbf{x}$ e o rótulo $y \in \{1, \ldots, k\}$ sigam uma distribuição conjunta, em que $p(\cdot \mid \mathbf{x})$ é a distribuição condicional verdadeira do rótulo e $q(\cdot \mid \mathbf{x})$ é a previsão de qualquer modelo. À medida que o número de novos exemplos cresce, sua perda média converge para a esperança sobre $(\mathbf{x}, y)$, à qual chamamos de *perda populacional*. Nenhum modelo consegue levar essa perda populacional abaixo da entropia média do rótulo dada a entrada.

<!--en:ab014162-->
**Proposição (a perda irredutível de classificação).** *A perda populacional de entropia cruzada de qualquer modelo satisfaz*

<!--en:5c9a8584-->
*com igualdade se e somente se $q(\cdot \mid \mathbf{x}) = p(\cdot \mid
\mathbf{x})$ para quase todo $\mathbf{x}$ (isto é, para todas as entradas fora de um conjunto de probabilidade zero).*

<!--en:18283561-->
**Demonstração.** Condicione em $\mathbf{x}$. A esperança interna sobre $y$ é a entropia cruzada $\textrm{CE}(p(\cdot \mid \mathbf{x}), q(\cdot \mid \mathbf{x}))$, de modo que a decomposição da :eqref:`eq_mdl-ce_decomp` vale pontualmente para todo $\mathbf{x}$ (todas as entropias são finitas, no máximo $\log k$). Tomar a esperança externa sobre $\mathbf{x}$ fornece a identidade. Pela desigualdade de Gibbs, cada termo KL é não negativo, e uma média de termos não negativos anula-se se e somente se quase todos eles forem zero. $\blacksquare$

<!--en:ea089feb-->
Esse piso é a entropia condicional do rótulo dada a entrada (:numref:`subsec_mdl-joint-conditional-entropy`). Trata-se de uma propriedade intrínseca dos dados: nenhuma arquitetura, quantidade extra de dados de treinamento ou cronograma mais longo de treinamento pode reduzi-lo. De todos os resultados desta seção, este é o que você deve ter em mente sempre que ler uma curva de perda. Três casos ilustram o que ele implica:

<!--en:e39c5dfb-->
* Um modelo que prevê a distribuição uniforme sofre uma entropia cruzada de $\ln k$ em toda entrada, independentemente dos rótulos, resultando nos conhecidos $2.30$ nats para $k = 10$.

<!--en:1941d01f-->
* Quando o rótulo é uma função determinística da entrada, todo $H(p(\cdot \mid \mathbf{x}))$ vale zero, e um modelo perfeito alcança perda igual a $0$.

<!--en:c3aabe82-->
* Sob ruído simétrico nos rótulos, a classe limpa é determinada pela entrada, enquanto o rótulo registrado coincide com a classe limpa com probabilidade $1 - \rho$ e com cada uma das $k - 1$ classes restantes com probabilidade $\rho/(k-1)$. Em cada entrada, a entropia condicional é $H = -(1-\rho)\log(1-\rho) - \rho\log\tfrac{\rho}{k-1} = H_b(\rho) + \rho\log(k-1)$. Para $\rho = 0.1$ e $k = 10$, esse piso vale $0.325 + 0.220 = 0.545$ nats. Enquanto $1 - \rho > \rho/(k-1)$, prever a classe limpa continua sendo ótimo, de modo que a maior acurácia alcançável é $1 - \rho$ (aqui, $90\%$).

<!--en:5e6488a0-->
Antes de executar a próxima célula, faça uma pausa e tente estimar a perda de um preditor confiante que atribui probabilidade $0.99$ à classe limpa nesse cenário ruidoso. Ele acerta nove vezes em dez e está quase certo todas as vezes. O código compara-o com o preditor uniforme e com o *preditor de Bayes*, que informa a distribuição condicional verdadeira $q = p$.

<!--en:c69a5e60-->
O preditor excessivamente confiante sofre uma perda de $0.689$, bem acima do piso: cada rótulo trocado o pega de surpresa, e sua alta confiança custa muito mais no décimo de rótulos trocados do que ganha no restante. Apenas o preditor de Bayes atinge o piso.

<!--en:afb0a593-->
Agora podemos responder à pergunta da abertura: uma perda final de $0.6$ é boa? Com rótulos limpos, em que o piso é zero, $0.6$ ainda deixa bastante espaço para um modelo melhor. Nesses rótulos ruidosos, contudo, ela fica a menos de $0.06$ nats do piso e quase não deixa margem alguma. Um platô no piso é simplesmente uma propriedade dos dados; apenas um platô acima do piso aponta para uma limitação do modelo ou de seu treinamento. Tenha em mente que tudo isso vale para dados novos. Em uma divisão retida, uma perda *abaixo* do piso não pode vir de um modelo melhor, e o Exercício :exref:`ex_mdl-information-theory-label-noise-floor` pergunta o que ela sinaliza em vez disso.

<!--en:2439503e-->
Até aqui deduzimos o piso de perda para uma única penalidade ($-\log q_y$), para rótulos one-hot não modificados e para resultados enumeráveis. No restante desta seção, relaxamos cada uma dessas três hipóteses por vez, examinando outras penalidades, alvos suavizados e resultados contínuos com valores reais.

<!--en:b6613594-->
### Regras de Pontuação Próprias

<!--en:0113616e-->
O piso de perda só é alcançado pelas probabilidades condicionais verdadeiras, exatamente a propriedade desejada se pretendemos interpretar as saídas de um classificador como probabilidades. A teoria da decisão dá um nome a essa propriedade. Uma *regra de pontuação* atribui uma penalidade $S(\mathbf{q}, y)$ ao relato do vetor de probabilidades $\mathbf{q}$ quando a classe $y$ de fato ocorre. A regra é *própria* se relatar a verdade for ótimo: quando os rótulos seguem $\mathbf{p}$, a penalidade esperada $\mathbb{E}_{y \sim \mathbf{p}}[S(\mathbf{q}, y)]$ é minimizada ao relatar $\mathbf{q} = \mathbf{p}$. Ela é *estritamente própria* se esse relato verdadeiro for o único minimizador. A perda de entropia cruzada é o *escore logarítmico* $S(\mathbf{q}, y) = -\log q_y$, e a desigualdade de Gibbs mostra que ele é estritamente próprio: sua penalidade esperada é $\textrm{CE}(\mathbf{p}, \mathbf{q})$, que possui mínimo único em $\mathbf{q} = \mathbf{p}$.

<!--en:5459c1ec-->
Consequentemente, no ótimo populacional sobre uma classe de modelos suficientemente rica para conter a verdade, um classificador treinado com entropia cruzada produz as probabilidades condicionais verdadeiras. Em particular, suas previsões são *calibradas*: entre todas as entradas para as quais o modelo prevê probabilidade $0.8$ para determinada classe, essa classe de fato ocorre em $80\%$ das vezes. (Um conjunto de treinamento finito ou uma classe restrita de modelos ainda pode deixar uma rede treinada descalibrada na prática.)

<!--en:6cf3c037-->
O escore logarítmico não é a única regra de pontuação estritamente própria. O *escore de Brier*, $S(\mathbf{q}, y) = \sum_j (q_j - \mathbf{1}(j = y))^2$, também é estritamente próprio e, diferentemente do escore logarítmico, impõe uma penalidade limitada a erros confiantes nos quais $-\log q_y$ diverge :cite:`Gneiting.Raftery.2007`. O Exercício :exref:`ex_mdl-information-theory-scoring-rule-is-strictly` calcula seu excesso de penalidade e examina uma regra aparentemente razoável que se revela imprópria.

<!--en:b3b9e624-->
### Suavização de Rótulos

<!--en:d5d86cc2-->
Até agora, nosso alvo de treinamento tem sido o rótulo one-hot. Substituí-lo por um alvo mais suave altera tanto o que a perda exige dos logits quanto a posição de seu piso, e há um motivo prático para fazer isso. Alvos one-hot exigem algo que uma camada softmax não consegue de fato produzir: atribuir probabilidade $1$ à classe verdadeira requer que seu logit seja infinitamente maior do que todos os demais. Em consequência, a perda não tem minimizador finito, e a descida de gradiente continua afastando cada vez mais os logits enquanto durar o treinamento. A *suavização de rótulos* :cite:`Szegedy.Vanhoucke.Ioffe.ea.2016` corrige isso misturando o alvo one-hot $\mathbf{e}_y$ com uma fração $\epsilon$ da distribuição uniforme sobre todas as $k$ classes:

<!--en:307f1981-->
Sob esse alvo, a classe verdadeira recebe probabilidade $1 - \epsilon +
\epsilon/k$ e cada outra classe recebe $\epsilon/k$. O objetivo de treinamento é a entropia cruzada usual $\textrm{CE}(\mathbf{p}^\epsilon, \mathbf{q})$ contra esse alvo suavizado (a mesma perda empregada na :numref:`sec_training_recipes`). Ele é minimizado em $\mathbf{q} = \mathbf{p}^\epsilon$, o que o softmax atinge com uma diferença finita entre o logit da classe verdadeira e cada logit concorrente:

<!--en:0285be0d-->
Para $k = 10$ classes e $\epsilon = 0.1$, essa diferença ótima entre logits é $\ln 91 \approx 4.51$, e a perda no ótimo iguala-se à entropia do alvo suavizado, $H(\mathbf{p}^\epsilon) = 0.500$ nats.

<!--en:ccc7fd3d-->
É instrutivo observar a rapidez com que os logits derivam sem suavização. Considere um único exemplo cujos logits começam em zero, atualizados por descida de gradiente com tamanho de passo $1$. O gradiente da entropia cruzada em relação aos logits é $\mathbf{q} - \mathbf{p}^\epsilon$. Com um alvo one-hot, todas as classes erradas permanecem empatadas, e cada passo amplia a diferença $g$ entre a classe verdadeira e as demais em $(1 - q_y) + q_j = k/(e^g + k - 1)$, que vale aproximadamente $k e^{-g}$ quando $g$ é grande. Incrementar $g$ em $k e^{-g}$ multiplica $e^g$ por $e^{k e^{-g}} \approx 1 + k e^{-g}$, somando cerca de $k$ a $e^g$ a cada passo. Após $t$ passos, esperamos portanto $e^g \approx kt$, ou $g \approx \ln(kt)$. A diferença nunca para de crescer, embora seu crescimento seja logarítmico: multiplicar por dez o número de passos acrescenta apenas $\ln 10 \approx 2.30$. Após $10{,}000$ passos, esperamos $g \approx \ln 10^5 \approx 11.51$. A próxima célula executa essa descida de gradiente sem e com suavização.

<!--en:5b2a77f6-->
Com alvos one-hot, a diferença entre logits atinge $4.29$, $6.87$, $9.21$ e $11.51$. Nossa aproximação $\ln(kt)$ prevê $4.61$, $6.91$, $9.21$ e $11.51$: a diferença real começa ligeiramente abaixo da estimativa (em que $k e^{-g}$ ainda é grosseira) e concorda em duas casas decimais de $1{,}000$ passos em diante. Enquanto isso, a perda continua caindo aos poucos sem jamais atingir zero. Em uma rede neural grande o suficiente para ajustar seu conjunto de treinamento, essa deriva ilimitada manifesta-se como pesos que continuam crescendo e probabilidades previstas próximas de $1$ em todos os exemplos de treinamento, inclusive nos rotulados incorretamente. Com $\epsilon = 0.1$, em contrapartida, a diferença estabiliza-se em $4.51$ já no passo $100$ e ali permanece, enquanto a perda estaciona em $0.500$.

<!--en:977615e9-->
O treinamento passa a ter um ótimo finito, embora um modelo suavizado deva ser interpretado com cuidado. Mesmo quando prevê o alvo suavizado sem erro, sua perda de treinamento estabiliza-se em $H(\mathbf{p}^\epsilon)$ em vez de zero. Além disso, suas saídas deixam de ser as probabilidades condicionais verdadeiras: nenhuma classe pode receber probabilidade superior a $1 - \epsilon + \epsilon/k$ (aqui, $0.91$). Na prática, $\epsilon = 0.1$ é a escolha padrão, adotada pela receita de treinamento da :numref:`sec_training_recipes`. O Exercício :exref:`ex_mdl-information-theory-label-smoothing` explora o que a suavização de rótulos faz com os logits das classes incorretas.

<!--en:19e6ffa3-->
### Destilação de Conhecimento

<!--en:9ca9621d-->
Alvos suaves também podem vir de outro modelo já treinado. A *destilação de conhecimento* :cite:`Hinton.Vinyals.Dean.2015` treina uma rede compacta, o *aluno*, para imitar uma rede maior, o *professor*[, abordagem aplicada a modelos de linguagem na :numref:`sec_lm_distillation`]{.content-visible when-profile="staging"}. Em vez de treinar com um rótulo one-hot, o aluno treina com a distribuição completa de probabilidades do professor sobre as classes. O fato de um “2” manuscrito parecer muito mais com um “7” do que com um “0” é uma informação que o rótulo one-hot descarta; ela reside nos logits do professor para as classes erradas. (O Exercício :exref:`ex_mdl-information-theory-label-smoothing` pergunta por que um professor treinado com suavização de rótulos transmite menos dessa informação.)

<!--en:052d96e4-->
Como ocorre com qualquer distribuição-alvo fixa, a perda é minimizada quando o aluno reproduz o próprio alvo, de modo que a decomposição da :eqref:`eq_mdl-ce_decomp` não acrescenta nada de novo aqui. O que pede explicação é a escala da perda, que traz um fator aparentemente arbitrário à primeira vista.

<!--en:c08a9951-->
Como as saídas softmax de um professor bem treinado são quase one-hot, as probabilidades que ele atribui às classes erradas costumam ser pequenas demais para exercer tração apreciável sobre o aluno. Por isso, *suavizamos* primeiro ambas as distribuições dividindo os logits por uma *temperatura* $\tau > 0$ antes de aplicar o softmax:

<!--en:a6a1e311-->
Escolher $\tau > 1$ comprime as diferenças entre logits e desloca massa de probabilidade para as classes erradas. A perda de destilação é a divergência KL entre essas distribuições suavizadas, multiplicada por $\tau^2$:

<!--en:7577611f-->
Essa perda anula-se se e somente se o aluno coincidir com o professor suavizado. Para entender por que o fator $\tau^2$ é necessário, diferenciemos o termo KL sem escala em relação a um logit do aluno. Apenas a parte de entropia cruzada $-\sum_j p_j^{(\tau)} \log q_j^{(\tau)}$ depende do aluno, e a derivada de um log-softmax na temperatura $\tau$ é a conhecida expressão softmax-menos-alvo reescalonada por $1/\tau$:

<!--en:28fdebbc-->
Cada logit do aluno é, portanto, ajustado pela diferença entre as probabilidades suavizadas do aluno e do professor para aquela classe, dividida por $\tau$.

<!--en:35d18054-->
Em temperaturas altas, essa diferença de probabilidades também encolhe. Subtrair o logit médio $\bar z$ deixa o softmax inalterado e, para $\tau$ grande, podemos expandir $e^{(z_j - \bar z)/\tau} \approx 1 + (z_j - \bar z)/\tau$ até primeira ordem. Como os desvios centralizados $z_j - \bar z$ somam zero, o denominador do softmax vale aproximadamente $k$, resultando em $\mathrm{softmax}(\mathbf{z}/\tau)_j \approx \tfrac{1}{k}\big(1 + (z_j - \bar z)/\tau\big)$. Consequentemente, $q_j^{(\tau)} - p_j^{(\tau)}$ decai como $1/\tau$, e o gradiente sem escala decai como $1/\tau^2$:

<!--en:b5e7b760-->
Multiplicar a perda por $\tau^2$ cancela esse decaimento e mantém a magnitude do gradiente aproximadamente constante conforme $\tau$ varia. Essa estabilidade é essencial na prática porque a perda de destilação raramente é usada isoladamente: ela costuma ser somada, com peso fixo, à perda padrão de entropia cruzada nos rótulos rígidos. Sem o fator $\tau^2$, ajustar $\tau$ alteraria inadvertidamente o peso relativo entre as duas perdas. Com ele, a temperatura controla apenas o quanto das pequenas probabilidades das classes erradas do professor o aluno enxerga.

<!--en:de80765b-->
Verifiquemos esse escalonamento numericamente usando logits do professor $(5, 2, -1)$ e logits do aluno $(3, 3, 0)$. Ambos os vetores têm média $2$, de modo que $\tau^2$ vezes o gradiente deve convergir para $\tfrac13\big((1, 1, -2) - (3, 0, -3)\big) = (-0.667, 0.333, 0.333)$, que tem norma $0.816$. Na célula abaixo, usamos diferenciação automática para calcular o gradiente do termo KL sem escala em cinco temperaturas e comparar sua norma antes e depois da multiplicação por $\tau^2$.

<!--en:b9baa118-->
Sem o fator $\tau^2$, o gradiente colapsa: sua norma cai de $0.64$ em $\tau = 1$ para $0.0021$ em $\tau = 20$, cerca de trezentas vezes menor, e a duplicação final de $\tau$ divide-a por cerca de quatro, exatamente como $1/\tau^2$ prevê. Com o fator incluído, a norma permanece entre $0.64$ e $0.92$. Ela ultrapassa ligeiramente o limite assintótico $0.816$, atinge o pico perto de $\tau = 5$ e depois retorna lentamente a uma taxa de ordem $1/\tau$ (marcando ainda $0.854$ em $\tau = 20$). Observe também que em $\tau = 1$ a perda reduz-se à divergência KL usual e, para um professor one-hot (cuja entropia é zero), torna-se a perda de entropia cruzada usual, de modo que o treinamento supervisionado padrão é um caso particular.

<!--en:113ca48a-->
## Entropia e Divergência KL para Densidades

<!--en:ca753667-->
Até aqui, todo resultado foi discreto e enumerável. Um alvo de regressão, em contrapartida, é um número real descrito por uma densidade de probabilidade, de modo que somas tornam-se integrais. A divergência KL atravessa essa transição intacta, ao passo que a entropia não: a entropia contínua pode tornar-se negativa e depende das unidades em que a variável é medida. Consequentemente, a perda de log-verossimilhança negativa de um modelo contínuo pode cair abaixo de zero, e seu piso desloca-se sempre que reescalonamos os dados. O que conserva significado absoluto é o excesso acima do piso e, com ele, a diferença de perda entre quaisquer dois modelos avaliados nos mesmos dados. (Em uma primeira leitura, você pode pular estas três subseções e retomar no parágrafo final da seção.)

<!--en:b3cc656e-->
### Entropia Diferencial

<!--en:e38956d6-->
Para uma variável aleatória contínua $X$ com densidade $p$, substituir a soma da entropia discreta por uma integral produz a *entropia diferencial*:

<!--en:88a68453-->
Trata-se do valor esperado da log-densidade negativa, e valores de densidade não são probabilidades: eles carregam unidades de $1/x$ e podem facilmente exceder $1$. Usamos $h$ minúsculo para distinguir a entropia diferencial do $H$ discreto, pois ambos se comportam de maneiras bem distintas.

<!--en:e85bb139-->
O exemplo mais simples já mostra o porquê. A densidade uniforme em $[0, a]$ vale $1/a$ em todo o intervalo, logo $h = -\int_0^a \tfrac1a \log \tfrac1a \,dx = \log a$. Quando $a = \tfrac12$, isso resulta em $-\ln 2 \approx -0.693$ nats, uma entropia negativa que nenhuma distribuição discreta jamais pode ter. Pior ainda: medir exatamente o mesmo comprimento em centímetros em vez de metros multiplica $a$ por $100$ e acrescenta $\ln 100 \approx 4.61$ nats a $h$, embora a incerteza subjacente não tenha mudado em nada.

<!--en:463498b7-->
O mesmo tipo de deslocamento ocorre sob qualquer mudança suave de variáveis. Se $y = g(x)$ é invertível com derivada $g'$, então a densidade de $Y$ em $g(x)$ é $p_X(x)/\lvert g'(x)\rvert$ e, portanto,

<!--en:16e0f1db-->
Para um vetor aleatório $\mathbf{x} \in \mathbb{R}^n$, tanto a definição quanto essa regra de transformação mantêm exatamente a mesma forma, com uma integral sobre $\mathbb{R}^n$ e o determinante jacobiano $\lvert\det \partial g/\partial \mathbf{x}\rvert$ no lugar de $\lvert g'\rvert$. Esticar uma variável aumenta sua entropia diferencial, enquanto comprimi-la leva a entropia para baixo sem limite. Como deduziremos na :numref:`subsec_mdl-gaussian-max-entropy`, uma gaussiana com desvio padrão $\sigma$ tem entropia diferencial $h = \tfrac12 \log(2\pi e \sigma^2)$, que se torna negativa assim que $\sigma < (2\pi e)^{-1/2} \approx 0.24$.

<!--en:e477902f-->
Felizmente, a divergência KL não compartilha dessa sensibilidade às unidades. Se aplicarmos a mesma mudança de variáveis tanto à densidade dos dados $p$ quanto à densidade do modelo $q$, ambas serão divididas pelo mesmo fator jacobiano, que se cancela na razão $p/q$. A divergência KL é, portanto, invariante a reparametrizações invertíveis. Para duas densidades uniformes $p_1$ em $[0, a_1]$ e $p_2$ em $[0, a_2]$ com $a_1 \le a_2$, por exemplo, $\int p_1 \log(p_1/p_2)\,dx = \log(a_2/a_1)$: para $a_1 = \tfrac12$ e $a_2 = 1$, isso vale $\ln 2 \approx 0.693$ nats, seja medido em metros ou em centímetros. A entropia cruzada $-\mathbb{E}_P[\log q]$ usada para treinar um modelo contínuo desloca-se pela mesma constante que $h$ e, como essa constante não depende do modelo, tanto os gradientes quanto o minimizador permanecem inalterados. Sempre que $h(p)$ for finita, a decomposição da :eqref:`eq_mdl-ce_decomp` continuará valendo com $h$ no lugar de $H$, de modo que a máxima verossimilhança para densidades minimiza $D_{\textrm{KL}}(p\|q_{\boldsymbol\theta})$ em nível populacional.

<!--en:0de1c3a5-->
Observe também que a entropia diferencial não é simplesmente o limite da entropia discreta sob discretização fina. Particione a reta real em células de largura $\Delta$ e seja $X_\Delta$ o índice da célula que contém $X$. Para um ponto $x_i$ dentro da célula $i$, $P(X_\Delta = i) \approx p(x_i)\Delta$, e

<!--en:995c2b26-->
sempre que $p$ for suficientemente regular para que as somas de Riemann convirjam para as integrais (por exemplo, quando $p$ é contínua e tanto $p$ quanto $p \log p$ são integráveis à Riemann). A própria entropia discreta $H(X_\Delta)$ diverge como $\log(1/\Delta)$, porque uma grade mais fina exige sempre mais perguntas de sim/não, e $h(X)$ é o deslocamento finito que resta após subtrair esse crescimento. Para a densidade uniforme em $[0, 1]$ com $\Delta = \tfrac18$, todas as oito células são igualmente prováveis, logo $H_2(X_\Delta) = 3$ bits e $\log_2 \Delta = -3$, cuja soma é $0 = h$. O Exercício :exref:`ex_mdl-information-theory-quantized-entropy` demonstra esse limite e o testa numericamente em uma gaussiana.

<!--en:772dd800-->
### Divergência KL entre Gaussianas

<!--en:29339f9e-->
Quando um modelo de regressão prevê um número real junto com sua incerteza, na maioria das vezes ele produz uma gaussiana: uma média e uma variância. Comparar tal modelo com os dados, ou comparar dois modelos gaussianos entre si, requer a divergência KL entre duas gaussianas, que possui uma forma fechada simples. Para $P = \mathcal{N}(\mu_1, \sigma_1^2)$ e $Q = \mathcal{N}(\mu_2, \sigma_2^2)$,

<!--en:44fe2e47-->
A fórmula combina o logaritmo da razão entre os desvios padrão com a variância e o erro quadrático entre as médias de $P$, ambos medidos em relação à variância $\sigma_2^2$ do modelo. Como garante a desigualdade de Gibbs, ela é não negativa e só se anula quando $\mu_1 = \mu_2$ e $\sigma_1 = \sigma_2$. Ela também é visivelmente assimétrica, pois $\sigma_1$ e $\sigma_2$ entram de maneiras distintas. O Exercício :exref:`ex_mdl-information-theory-gaussian-kl` deduz essa expressão diretamente a partir da definição.

<!--en:1472a758-->
Comece pelo caso mais simples: um deslocamento unitário na média com variâncias iguais, $P = \mathcal{N}(0, 1)$ e $Q = \mathcal{N}(1, 1)$. Aqui a fórmula reduz-se a $(\mu_1 - \mu_2)^2/(2\sigma^2) = \tfrac12$ nat em qualquer direção. Agora deixe as variâncias diferirem: tome $P = \mathcal{N}(0, 1)$ e $Q = \mathcal{N}(0, 4)$, de modo que $\sigma_2 = 2$. Substituindo na fórmula, obtemos $D_{\textrm{KL}}(P\|Q) = \ln 2 + \tfrac18 - \tfrac12 \approx 0.318$ nats, enquanto a direção inversa resulta em $D_{\textrm{KL}}(Q\|P) = -\ln 2 + 2 - \tfrac12 \approx 0.807$ nats, mais de $2.5$ vezes maior.

<!--en:91cb02d2-->
A :numref:`fig_mdl-kl-integrand` revela de onde vem cada divergência. Em ambas as direções, o integrando muda de sinal em $|x| = (8 \ln 2/3)^{1/2} \approx 1.36$, onde as duas densidades se cruzam. No painel (a), o modelo largo explica dados estreitos: ele fica excessivamente surpreso na região central ($|x| < 1.36$, contribuindo com $+0.424$) e ligeiramente menos surpreso do que a verdade nas caudas (contribuindo com $-0.106$). No painel (b), o modelo estreito precisa explicar dados largos: a região central contribui com $-0.240$, enquanto as caudas, nas quais o modelo estreito atribui probabilidade minúscula a resultados que de fato ocorrem, contribuem com expressivos $+1.046$.

<!--en:746d7dbb-->
![De onde vem a divergência KL entre $\mathcal{N}(0,1)$ e $\mathcal{N}(0,4)$. (a) A distribuição estreita explicada pelo modelo largo: uma região central positiva e caudas ligeiramente negativas somam $0.318$ nats. (b) A distribuição larga explicada pelo modelo estreito: as caudas, onde o modelo estreito atribui pouca probabilidade, contribuem com $1.05$ nats contra uma região central de $-0.24$, totalizando $0.807$. O sinal muda em $|x| = 1.36$ em ambas as direções.](../img/mdl-it-kl-integrand.svg)

<!--en:ae0a3365-->
Um modelo estreito fica muito mais surpreso diante de dados largos do que um modelo largo diante de dados estreitos. Em geral, a divergência KL penaliza severamente um modelo sempre que ocorrem resultados que ele praticamente havia descartado, mas permanece branda quando o modelo apenas espalha probabilidade extra sobre regiões onde não aparecem dados. O que essa assimetria significa ao ajustar modelos generativos em uma direção versus a outra é o tema da :numref:`sec_mdl-fwd-vs-rev-kl`.

<!--en:843e8264-->
A definição também sugere uma maneira geral de estimar uma divergência KL quando não existe forma fechada: amostrar de $P$ e tomar a média de $\log p(x) - \log q(x)$. Como recorreremos a estimativas baseadas em amostras mais adiante, vale verificar quão precisas elas são nesse par gaussiano. A próxima célula implementa tanto a forma fechada quanto o estimador de Monte Carlo acompanhado de seu erro padrão.

<!--en:757f5f39-->
Para o deslocamento na média, podemos prever de antemão a precisão do estimador. A razão logarítmica é $\log p(x) - \log q(x) = \tfrac12 - x$, que tem variância $1$ sob $P$, de modo que a média de $n = 2 \cdot 10^5$ amostras tem erro padrão $1/\sqrt{n} = 0.0022$.

<!--en:30101f12-->
Para o par com variâncias diferentes, contudo, as duas direções não são igualmente fáceis de estimar. A menos do sinal, ambas calculam a média da mesma função, $\ln 2 - \tfrac38 x^2$, mas uma amostra da gaussiana estreita enquanto a outra amostra da gaussiana larga, na qual $x^2$ flutua quatro vezes mais. Vamos estimar as três divergências e conferir.

<!--en:b2eb0f54-->
Os erros padrão resultam em $0.0022$, $0.0012$ e $0.0047$, e todas as estimativas caem a poucos erros padrão da forma fechada. Observe que a direção que amostra da gaussiana larga é quatro vezes mais ruidosa do que sua inversa, o que significa exigir dezesseis vezes mais amostras para atingir a mesma precisão. O painel (b) da :numref:`fig_mdl-kl-integrand` explica o motivo: a maior parte dessa divergência vem das caudas, onde a razão logarítmica é grande e as amostras são escassas. Encontraremos essa mesma dificuldade de amostragem em escala muito maior na :numref:`sec_mdl-mi-estimation`.

<!--en:4b8f970a-->
### Entropia Máxima e a Gaussiana

<!--en:e4c863ce-->
Em um conjunto finito, a distribuição uniforme maximiza a incerteza. Qual densidade na reta real desempenha o mesmo papel? Sem nenhuma restrição, nenhuma: não existe densidade uniforme em todo $\mathbb{R}$, e esticar uma densidade eleva sua entropia diferencial sem limite. Suponha, em vez disso, que fixemos os dois momentos informados por um modelo gaussiano: a média $\mu$ e a variância $\sigma^2$. Entre todas as densidades com esses dois momentos, a gaussiana possui a maior entropia diferencial. Nesse sentido preciso, um modelo de ruído gaussiano faz o menor número de suposições: compromete-se com uma média e uma variância, e com mais nada.

<!--en:bc1a80ec-->
A demonstração espelha nosso argumento de uma linha para o limite uniforme, com um único detalhe novo. No caso discreto, $-\log u(x) = \log k$ era constante em todos os resultados, de modo que toda distribuição $P$ tinha a mesma entropia cruzada $\log k$ em relação ao modelo uniforme. Aqui, seja $\varphi$ a densidade gaussiana com média $\mu$ e variância $\sigma^2$. Sua surpresa $-\log \varphi(x) = \tfrac{1}{2}\log(2\pi\sigma^2) + \tfrac{(x-\mu)^2}{2\sigma^2}$ já não é constante, mas é uma função quadrática de $x$, e a esperança de uma função quadrática depende de $P$ unicamente por meio dos dois momentos que fixamos. Para toda densidade $P$ com média $\mu$ e variância $\sigma^2$,

<!--en:5046add7-->
Notavelmente, a entropia cruzada em relação a $\varphi$ não depende de qual dessas densidades $P$ gerou os dados. Tomar $P = \varphi$ reduz a entropia cruzada à entropia, logo essa constante é a própria entropia diferencial da gaussiana, a forma fechada que citamos anteriormente. Para qualquer outra densidade $P$ com os mesmos momentos, a decomposição da :eqref:`eq_mdl-ce_decomp` (com $h$ no lugar de $H$) e a desigualdade de Gibbs fornecem

<!--en:13244b51-->
com igualdade se e somente se $P = \mathcal{N}(\mu, \sigma^2)$. (Se $h(P) = -\infty$, a desigualdade vale trivialmente.) A lacuna nesse limite, $D_{\textrm{KL}}(P\|\varphi)$, também tem interpretação direta: é o excesso de perda incorrido pelo melhor modelo gaussiano possível quando os dados não são gaussianos (Exercício :exref:`ex_mdl-information-theory-gaussian-excess`).

<!--en:fdf340d7-->
As distribuições uniforme e gaussiana são dois exemplos de um mesmo princípio. Sempre que a surpresa de uma densidade candidata tiver como média a mesma constante sob toda distribuição que satisfaça as restrições, essa candidata maximizará a entropia entre todas elas. A :numref:`subsec_mdl-max-entropy-derivation` estabelece esse resultado em total generalidade para restrições sobre as esperanças de estatísticas arbitrárias, caso em que as distribuições maximizadoras formam uma família exponencial. A distribuição geométrica nos inteiros não negativos $\{0, 1, 2, \ldots\}$ é um terceiro exemplo: sua surpresa é afim no resultado, de modo que ela maximiza a entropia entre todas as distribuições nos inteiros não negativos com uma média dada.

<!--en:e665849e-->
Demos um passo atrás para ver o que permanece em aberto. Mais cedo, o modelo discreto $Q'$ atribuiu probabilidade zero a um resultado que de fato ocorreu, tornando infinita sua divergência KL; a gaussiana estreita da :numref:`fig_mdl-kl-integrand` chegou perto disso, acumulando a maior parte de sua divergência em caudas que quase havia descartado. Um modelo generativo que mapeia alguns poucos números aleatórios em uma imagem concentra toda a sua massa de probabilidade sobre uma superfície fina dentro do espaço de pixels. Se os dados reais não estiverem exatamente sobre essa superfície, a divergência KL será infinita, quer a superfície passe bem ao lado dos dados, quer passe a quilômetros de distância. A :numref:`sec_mdl-divergences-distances` mostra que toda divergência construída a partir da razão de densidades $p/q$ compartilha dessa cegueira, e a :numref:`sec_mdl-test-functions-transport` desenvolve medidas de comparação capazes ainda assim de distinguir o perto do longe. Uma segunda questão está ainda mais próxima. Anteriormente contamos perguntas de sim/não e as lemos como palavras-código binárias, mas apenas para uma fonte diádica cujas surpresas eram números inteiros de bits. A :numref:`sec_mdl-coding-compression` constrói códigos para fontes arbitrárias e pergunta quão perto da entropia um compressor real consegue chegar.

<!--en:30ac03ff-->
## Resumo

<!--en:5e2d16a0-->
Uma perda de entropia cruzada mede a surpresa média de um modelo diante dos dados. Ela decompõe-se na entropia dos dados, que nenhum modelo consegue reduzir, somada à divergência KL dos dados para o modelo, que pela desigualdade de Gibbs nunca é negativa e só se anula para a distribuição verdadeira. Qualquer valor de perda deve, portanto, ser julgado em relação ao seu piso irredutível, a entropia condicional do rótulo dada a entrada, que em dados novos só pode ser atingido pelas probabilidades condicionais verdadeiras. Esse piso vale zero quando a entrada determina univocamente o rótulo e $H_b(\rho) + \rho \log(k-1)$ sob ruído simétrico nos rótulos à taxa $\rho$.

<!--en:638f85df-->
Em bits, a entropia de uma fonte finita iguala o número médio de perguntas de sim/não necessárias para identificar um resultado (a menos de uma pergunta) e vale no máximo $\log_2 k$ para $k$ resultados. Suavizar os alvos desloca o ótimo: a suavização de rótulos cria uma diferença ótima finita entre logits com um piso de perda positivo, enquanto a destilação de conhecimento ajusta um professor suavizado, com o fator $\tau^2$ mantendo estável a escala do gradiente conforme muda a temperatura. Para densidades contínuas, a entropia diferencial pode ser negativa e desloca-se com as unidades de medida, ao passo que tanto a divergência KL quanto o minimizador da entropia cruzada permanecem invariantes.

<!--en:2294243a-->
## Exercícios

<!--en:fe1ed2af-->
1. **Unicidade da autoinformação.** ● Mostre que a autoinformação é única a menos de escala: se uma função estritamente decrescente $I(p)$ em $(0, 1]$ satisfaz $I(1) = 0$ e $I(p_1 p_2) = I(p_1) + I(p_2)$ para todos $p_1, p_2 \in (0, 1]$, então $I(p) = -c \log p$ para alguma constante $c > 0$. Trabalhe com a função $g(t) = I(e^{-t})$ para $t \geq 0$.
   :exlabel:`ex_mdl-information-theory-show-that-self-information`

<!--en:d24c9049-->
1. [code] **O piso de ruído nos rótulos.** Os rótulos em $k$ classes estão corretos com probabilidade $1-\rho$ e, caso contrário, são uniformes sobre as outras $k-1$ classes, independentemente da entrada.
    1. Suponha que o rótulo limpo seja uma função da entrada. Mostre que a entropia cruzada populacional de qualquer classificador é pelo menos $H_b(\rho) + \rho\log(k-1)$, que a previsão ótima é a própria distribuição condicional ruidosa e que a acurácia ótima é $1-\rho$ sempre que $1 - \rho > \rho/(k-1)$.
    1. Calcule o piso para $k = 10$ e $\rho = 0.05, 0.1, 0.2$.
    1. Um colega relata uma perda de validação de $0.40$ nats em um conjunto de dados de 10 classes conhecido por ter $10\%$ desse ruído em todas as divisões. Liste possíveis explicações e indique quais delas o piso descarta e quais não descarta.
    1. Treine a regressão softmax da :numref:`sec_softmax_scratch` no Fashion-MNIST com $10\%$ dos rótulos de treinamento e de teste trocados dessa maneira. Compare a perda de teste com $0.545$ e a acurácia de teste com $90\%$. A diferença é grande. Qual hipótese de (a) o Fashion-MNIST viola, o que o próprio erro do modelo linear acrescenta e como você poderia estimar o piso que de fato se aplica?
   :exlabel:`ex_mdl-information-theory-label-noise-floor`

<!--en:89192a16-->
1. **Outras regras de pontuação.** Uma regra de pontuação $S(\mathbf{q}, y)$ é estritamente própria se a penalidade esperada $\mathbb{E}_{y \sim \mathbf{p}}[S(\mathbf{q}, y)]$ possui mínimo único em $\mathbf{q} = \mathbf{p}$. Para o escore logarítmico, essa propriedade é a desigualdade de Gibbs.
    1. Mostre que o escore de Brier esperado, com $S(\mathbf{q}, y) = \sum_j (q_j - \mathbf{1}(j = y))^2$, supera o escore de Brier esperado do relato verdadeiro em $\|\mathbf{q} - \mathbf{p}\|^2$, de modo que o escore de Brier é estritamente próprio :cite:`Gneiting.Raftery.2007`.
    1. O escore linear $S(\mathbf{q}, y) = -q_y$ recompensa a probabilidade atribuída à classe observada. Qual relato minimiza sua penalidade esperada? O escore linear é próprio? O que um classificador treinado com ele relata para uma entrada cujo rótulo é a classe $1$ com probabilidade $0.6$ e a classe $2$ com probabilidade $0.4$?
   :exlabel:`ex_mdl-information-theory-scoring-rule-is-strictly`

<!--en:67265319-->
1. **Suavização de rótulos em entradas ambíguas.** ● A suavização de rótulos treina com o alvo da :eqref:`eq_mdl-label-smoothing-target`.
    1. Na distribuição de treinamento, uma entrada $\mathbf{x}$ recebe o rótulo $y$ com probabilidade $p(y \mid \mathbf{x})$. Mostre que a perda suavizada esperada para essa entrada é minimizada por $\mathbf{q}^*(\cdot \mid \mathbf{x}) = (1 - \epsilon)\,
       p(\cdot \mid \mathbf{x}) + \tfrac{\epsilon}{k}\mathbf{1}$. Como $p(\cdot \mid \mathbf{x})$ pode ser recuperada a partir de $\mathbf{q}^*$? Qual é a maior probabilidade que o minimizador pode atribuir a uma classe?
    1. Para um exemplo com logits $\mathbf{z}$ e $\mathbf{q} = \mathrm{softmax}(\mathbf{z})$, o gradiente de $\textrm{CE}(\mathbf{p}^\epsilon, \mathbf{q})$ em relação a $z_j$ é $q_j - p^\epsilon_j$. Para $\epsilon > 0$, mostre que todos os logits das classes erradas são iguais em todo ponto estacionário.
    1. Com alvos one-hot ($\epsilon = 0$), o gradiente em relação ao logit de uma classe errada é $q_j$, e a perda não tem ponto estacionário. Mostre que a descida de gradiente nos logits de um exemplo ainda reduz a diferença entre dois logits de classes erradas e explique por que essa redução estagna quando $q_y \to 1$. Em uma rede, os logits de todos os exemplos são calculados a partir de características compartilhadas. Quais diferenças entre logits de classes erradas podem, portanto, sobreviver ao treinamento com $\epsilon = 0$? Por que treinar com $\epsilon > 0$ as elimina?
    1. :citet:`Muller.Kornblith.Hinton.2019` observam que professores treinados com suavização de rótulos produzem alunos piores sob a perda de destilação da :eqref:`eq_mdl-distill-loss`. Explique essa observação com os resultados de (b) e (c).
   :exlabel:`ex_mdl-information-theory-label-smoothing`

<!--en:720a9793-->
1. [code] **Destilação em alta temperatura.** ● :citet:`Hinton.Vinyals.Dean.2015` afirmam em sua Seção 2.1 que, em alta temperatura, a destilação reduz-se a ajustar logits de média zero por erro quadrático.
    1. Escreva $q_j = p_j(1 + u_j)$, de modo que $\sum_j p_j u_j = 0$, e expanda $D_{\textrm{KL}}(\mathbf{p} \| \mathbf{q}) = -\sum_j p_j \log(1 + u_j)$ até segunda ordem para obter

       $$
       D_{\textrm{KL}}(\mathbf{p} \| \mathbf{q}) =
       \frac{1}{2}\sum_j \frac{(q_j - p_j)^2}{p_j}
       + O\big(\|\mathbf{q} - \mathbf{p}\|^3\big).
       $$

       Combine essa expansão com a aproximação para $\tau$ grande de $\mathrm{softmax}(\mathbf{z}/\tau)$ na :numref:`subsec_mdl-distillation` para mostrar que, quando $\tau \to \infty$,

       $$
       \tau^2 D_{\textrm{KL}}\big(\mathbf{p}^{(\tau)} \,\|\, \mathbf{q}^{(\tau)}\big)
       \to \frac{1}{2k} \sum_{j=1}^k
       \Big(\big(z^{\textrm{stu}}_j - \bar z^{\textrm{stu}}\big)
       - \big(z^{\textrm{tea}}_j - \bar z^{\textrm{tea}}\big)\Big)^2.
       $$

    1. Calcule $\tau^2 D_{\textrm{KL}}(\mathbf{p}^{(\tau)} \| \mathbf{q}^{(\tau)})$ para $\tau = 1, 2, 5, 10, 100$ com os logits `z_tea` $= (5, 2, -1)$ e `z_stu` $= (3, 3, 0)$ da :numref:`subsec_mdl-distillation`, e compare o resultado com o limite.
    1. Em baixa temperatura, quais logits do professor quase não têm influência sobre a perda? :citet:`Hinton.Vinyals.Dean.2015` argumentam que isso pode ser tanto uma vantagem quanto uma desvantagem. Dê um argumento para cada lado, com base no que o próprio treinamento por entropia cruzada do professor faz com esses logits.
   :exlabel:`ex_mdl-information-theory-distillation-high-temperature`

<!--en:bd46fede-->
1. [code] **Entropia quantizada contra entropia diferencial.** Seja $X$ uma variável com densidade $p$, e seja $X_\Delta$ o índice da célula $[i\Delta, (i+1)\Delta)$ que contém $X$.
    1. Mostre que $H(X_\Delta) + \log \Delta \to h(X)$ quando $\Delta \to 0$ se $p$ é contínua e $p$ e $p \log p$ são integráveis à Riemann. Escreva $P(X_\Delta = i) = p(x_i)\Delta$ para algum $x_i$ na célula, pelo teorema do valor médio para integrais.
    1. Verifique o limite à mão para a densidade uniforme em $[0, 1]$ com $\Delta = \tfrac18$. O que acontece para uma largura de célula que não divide $1$, como $\Delta = 0.3$?
    1. Calcule $H(X_\Delta) + \log \Delta$ numericamente para $X \sim \mathcal{N}(0, 1)$ com $\Delta = 0.5, 0.1, 0.01$, usando a função de distribuição gaussiana para as probabilidades das células, e compare com $h = \tfrac12\log(2\pi e) \approx 1.4189$ nats. (Em $\Delta = 0.5$, você deve encontrar $1.4292$.)
    1. Por que a própria $H(X_\Delta)$ diverge quando $\Delta \to 0$? Um alvo de regressão é agrupado em células de largura $\Delta$ e previsto com um classificador softmax. De qual grandeza sua perda se aproxima no melhor caso, e o que deve ser somado a ela antes que possa ser comparada com a log-densidade negativa de um modelo contínuo?
   :exlabel:`ex_mdl-information-theory-quantized-entropy`

<!--en:9851aa0d-->
1. **Divergência KL gaussiana.** Seja $P = \mathcal{N}(\mu_1, \sigma_1^2)$.
    1. Deduza a forma fechada da :eqref:`eq_mdl-gaussian_kl` escrevendo $\mathbb{E}_{x\sim P}[\log p(x) - \log q(x)]$ por extenso e usando $\mathbb{E}_{x \sim P}[x] = \mu_1$ e $\mathbb{E}_{x\sim P}[(x-\mu_1)^2] = \sigma_1^2$.
    1. Seja $Q$ de média $\mu_1 + \delta$ e desvio padrão $\sigma_1 e^{\eta}$. Expanda tanto $D_{\textrm{KL}}(P\|Q)$ quanto $D_{\textrm{KL}}(Q\|P)$ até segunda ordem em $\delta$ e $\eta$. Em qual ordem as duas direções passam a diferir pela primeira vez?
    1. Calcule a aproximação de segunda ordem para $P = \mathcal{N}(0, 1)$ e $Q = \mathcal{N}(0, 4)$, e compare-a com os valores exatos $0.318$ e $0.807$ nats das duas direções.
   :exlabel:`ex_mdl-information-theory-gaussian-kl`

<!--en:ad8edede-->
1. **O excesso de perda de um modelo gaussiano.** Um modelo de regressão produz uma gaussiana $\mathcal{N}(m, s^2)$ para um alvo cuja densidade $P$ tem média $\mu$, variância $\sigma^2$ e entropia diferencial finita.
    1. Mostre que $\textrm{CE}(P, \mathcal{N}(m, s^2))$ é mínima em $m = \mu$ e $s^2 = \sigma^2$, e que esse melhor modelo gaussiano supera o piso $h(P)$ em $D_{\textrm{KL}}(P\|\varphi) = h(\varphi) - h(P)$, em que $\varphi$ é a densidade de $\mathcal{N}(\mu, \sigma^2)$.
    1. Calcule o excesso para a densidade uniforme em $[0, a]$, que tem variância $a^2/12$, e para a densidade de Laplace $\tfrac{1}{2b} e^{-|x|/b}$, que tem variância $2b^2$ e entropia diferencial $1 + \log(2b)$. (Você deve encontrar cerca de $0.176$ e $0.072$ nats.)
    1. Nenhuma das respostas depende da escala $a$ ou $b$. Explique o porquê sem fazer contas, a partir do que a :numref:`subsec_mdl-differential-entropy` afirma sobre mudança de unidades.
    1. A gaussiana tem a maior entropia para uma variância dada, logo nenhuma densidade tem piso mais alto. Existe também um maior excesso? Considere densidades que se concentram perto dos dois pontos $\mu \pm \sigma$. O que sua resposta diz sobre um modelo gaussiano para um alvo com dois modos bem separados?
   :exlabel:`ex_mdl-information-theory-gaussian-excess`

<!--en:0846e3a3-->
[Discussões](https://d2l.discourse.group/t/1104)

<!--en:231af68f-->
Entropia, Entropia Cruzada e Divergência KL<br>**autoinformação · entropia de Shannon · desigualdade de Gibbs · perda irredutível · suavização de rótulos · destilação**

<!--en:2747c0b4-->
::: {.slide title="O Que os Números em uma Curva de Perda Realmente Significam?"}

<!--en:d0ab186a-->
[Motivação e Pergunta Central]{.kicker}

<!--en:bf6b1c51-->
- **Baseline não treinado de 10 classes ($\ln 10 \approx 2.30$ nats):** um chute uniforme ($q_j = 1/10$) incorre em $2.30$ nats de surpresa por exemplo.

<!--en:31b00edb-->
- **Pisos limpo vs. ruidoso ($0$ vs. $0.545$ nats):** rótulos determinísticos limpos têm piso $0$, enquanto $10\%$ de ruído simétrico nos rótulos cria um piso irredutível $H(Y \mid X) = 0.545$ nats.

<!--en:b1547b3b-->
- **Diagnosticando platôs:** um platô em $0.60$ nats é ruim com rótulos limpos, mas fica a $0.055$ nats do ótimo de Bayes sob $10\%$ de ruído nos rótulos.

<!--en:214ee31a-->
::: {.slide title="A Autoinformação Quantifica a Surpresa de um Evento"}

<!--en:ea40a500-->
[Autoinformação]{.kicker}

<!--en:153b9b66-->
Quanta informação ganhamos ao observar um resultado $x$ de probabilidade $p(x)$?

<!--en:352711ee-->
- **Os três requisitos de Shannon:**
  1. Um evento certo ($p = 1$) traz zero surpresa: $I(1) = 0$.
  2. Eventos mais raros trazem estritamente mais surpresa: $I(p)$ decresce com $p$.
  3. Eventos independentes têm surpresa aditiva: $I(p_1 p_2) = I(p_1) + I(p_2)$.

<!--en:7b8c6f2f-->
- **Solução matemática única:** a menos de uma escolha de escala (a base do logaritmo), a única função que satisfaz esses axiomas é a **autoinformação** (ou *surpresa*):
  $$I(x) = -\log p(x)$$

<!--en:c4e40c65-->
- **Unidades:** a base $e$ mede informação em **nats**; a base $2$ a mede em **bits** ($1\text{ bit} = \ln 2 \approx 0.693\text{ nats}$).

<!--en:4982250d-->
::: {.slide title="Calculando a Surpresa em Várias Escalas: 52! Cartas"}

<!--en:76cb8e63-->
[Autoinformação na Prática]{.kicker}

<!--en:8af76847-->
A surpresa cresce logaritmicamente desde simples lançamentos de moeda até vastos espaços combinatórios sem estouro numérico:

<!--en:78135b6e-->
| Observação de um baralho embaralhado | Probabilidade $p(x)$ | Surpresa em nats ($-\ln p$) | Surpresa em bits ($-\log_2 p$) |

<!--en:ea9e5a05-->
| “Vejo uma carta” (evento certo) | $1$ | $0.00$ | $0.00$ |

<!--en:1bf22cbf-->
| “Vejo uma carta de copas” (1 de 4 naipes) | $1/4$ | $\ln 4 \approx 1.39$ | $2.00$ |

<!--en:6a4cd7d0-->
| “É o três de espadas” (1 de 52) | $1/52$ | $\ln 52 \approx 3.95$ | $5.70$ |

<!--en:26a23c69-->
| Ordenação completa do baralho de 52 cartas | $1/52!$ | $\ln \Gamma(53) \approx 156.36$ | $225.58$ |

<!--en:b46e4dba-->
::: {.slide title="A Entropia de Shannon É a Autoinformação Esperada"}

<!--en:423e0ace-->
[Entropia Discreta]{.kicker}

<!--en:6b02d1b8-->
Para uma variável aleatória discreta $X \sim P$ com probabilidades $p_i$, a **entropia de Shannon** é a surpresa esperada:

<!--en:269bc5a8-->
- **Regra de probabilidade zero ($0\log 0 = 0$):** eventos impossíveis contribuem com zero surpresa esperada.

<!--en:15ad163d-->
- **Intervalo e invariância:** $0 \le H(P) \le \log k$ ($0$ se e só se determinística, $\log k$ se e só se uniforme), dependendo apenas de $\mathbf{p}$ e nunca dos valores dos resultados.

<!--en:c92fdd5a-->
::: {.slide title="Significado Operacional: Perguntas Ótimas de Sim/Não"}

<!--en:b6e6576d-->
[Entropia e Códigos Binários]{.kicker}

<!--en:3ba89a05-->
Em um conjunto finito, $H_2(P)$ em bits conta o número médio de perguntas de sim/não de que uma estratégia ótima precisa para identificar um resultado:

<!--en:1c681f23-->
- **A fonte diádica:** tome $P = (\tfrac12, \tfrac14, \tfrac18, \tfrac18)$ sobre quatro símbolos $\{a, b, c, d\}$, cujas surpresas são $(1, 2, 3, 3)$ bits.

<!--en:7f743b89-->
- **Estratégia adaptativa de perguntas:** pergunte *“É $a$?”* primeiro (resolvendo o jogo em $50\%$ das vezes com $1$ pergunta), depois *“É $b$?”* e então *“É $c$?”* (gerando as palavras-código `1`, `01`, `001`, `000`):
  $$\mathbb{E}[\text{questions}] = \tfrac12 \cdot 1 + \tfrac14 \cdot 2 + \tfrac18 \cdot 3 + \tfrac18 \cdot 3 = 1.75\text{ bits} = H_2(P)$$

<!--en:fbbbc818-->
::: {.slide title="Entropia Conjunta, Entropia Condicional e Regra da Cadeia"}

<!--en:a3dae932-->
[Pares e Sequências]{.kicker}

<!--en:e267c4e6-->
Como $\log p(x, y) = \log p(x) + \log p(y \mid x)$, tomar a esperança decompõe a incerteza conjunta de forma aditiva:

<!--en:17e36b1d-->
- **Regra da cadeia para sequências autorregressivas:** $H(X_1, \ldots, X_n) = \sum_{i=1}^n H(X_i \mid X_{<i})$.

<!--en:89cf9a72-->
- **Verificação diádica:** perguntar *“É $a$?”* consome $H_2(X) = 1.00$ bit e deixa $H_2(Y \mid X) = \tfrac12(0) + \tfrac12(1.5) = 0.75$ bits, totalizando $1.75$ bits.

<!--en:3184a07a-->
::: {.slide title="Entropia Binária e o Limite Superior Uniforme"}

<!--en:f9b6fa37-->
[Entropia Discreta Máxima]{.kicker}

<!--en:d9f7276e-->
Quão incerta pode ser uma variável aleatória discreta sobre $k$ resultados?

<!--en:b446d1c2-->
- **Função de entropia binária:** para uma moeda de Bernoulli com probabilidade de cara $p \in [0, 1]$:
  $$H_b(p) = -p \log p - (1-p)\log(1-p)$$

<!--en:a7152e61-->
- **Concavidade estrita e pico:** $H_b(p)$ anula-se nos extremos determinísticos $p \in \{0, 1\}$ e atinge seu único pico em uma moeda justa $p = \tfrac12$, em que $H_b(\tfrac12) = \ln 2 \approx 0.693$ nats ($1$ bit).

<!--en:08faf7e5-->
- **Teto geral para $k$ resultados:** qualquer distribuição $P$ sobre $k$ resultados satisfaz $H(P) \le \log k$, com igualdade se e somente se $P$ for uniforme ($p_i = 1/k$).

<!--en:36d8d4ed-->
::: {.slide title="A Divergência KL Mede a Surpresa Extra Média"}

<!--en:09699190-->
[Divergência de Kullback–Leibler]{.kicker}

<!--en:1f496139-->
Suponha que os dados sejam sorteados da distribuição verdadeira $P$, mas avaliemos as probabilidades usando um modelo $Q$. A **divergência KL** (ou *entropia relativa*) calcula a média da nossa surpresa extra sob $P$:

<!--en:26c4dd28-->
- **Significado operacional em bits:** $D_{\textrm{KL}}^{(2)}(P \| Q)$ é o número esperado de perguntas *extras* de sim/não por símbolo incorrido ao projetar uma estratégia de perguntas para $Q$ quando os resultados na verdade seguem $P$.

<!--en:ec1ea8fa-->
- **Cálculo resolvido no par de exemplo:** para $P = (0.6, 0.3, 0.1)$ e $Q = (0.2, 0.5, 0.3)$:
  $$D_{\textrm{KL}}(P \| Q) = 0.6 \ln\frac{0.6}{0.2} + 0.3 \ln\frac{0.3}{0.5} + 0.1 \ln\frac{0.1}{0.3} = 0.659 - 0.153 - 0.110 = 0.396\text{ nats}$$

<!--en:132a9c8a-->
- **Assimetria inerente:** inverter os papéis da verdade e do modelo produz $D_{\textrm{KL}}(Q \| P) = 0.365\text{ nats} \neq D_{\textrm{KL}}(P \| Q)$.

<!--en:309abea8-->
::: {.slide title="Assimetria da KL e a Penalidade de Probabilidade Zero"}

<!--en:2889fd05-->
[Divergência KL em Código]{.kicker}

<!--en:d3ce88e9-->
Se $q'(x) = 0$ onde $p(x) > 0$, a surpresa $-\log q'(x)$ é infinita e $D_{\textrm{KL}}(P \| Q') = +\infty$:

<!--en:b27a8d8d-->
**Por que o softmax nunca produz zero:** como $e^{z_j} > 0$ para todos os logits finitos $z_j$, um classificador softmax garante $q_j > 0$ em toda parte e evita perda KL infinita.

<!--en:6ccb87ee-->
::: {.slide title="Desigualdade de Gibbs: Nenhum Modelo Supera a Verdade"}

<!--en:2a08e6cc-->
[Teorema Fundamental]{.kicker}

<!--en:47c40450-->
Para quaisquer distribuições $P$ e $Q$, a **desigualdade de Gibbs** afirma que $D_{\textrm{KL}}(P \| Q) \ge 0$, com igualdade se e só se $P = Q$:

<!--en:7c4015cb-->
- **Passo de Jensen:** a concavidade estrita de $\log$ delimita $-\mathbb{E}_P[\log(q/p)] \ge -\log\mathbb{E}_P[q/p] = -\log Q(\textrm{supp}\,P) \ge 0$.

<!--en:96b1bc61-->
- **Certificado de igualdade:** a concavidade estrita força $q(x)/p(x) = 1$ em todo $\textrm{supp}\,P$, logo $P = Q$.

<!--en:e950ac5b-->
::: {.slide title="Dois Corolários Imediatos da Desigualdade de Gibbs"}

<!--en:db351716-->
[Limite Uniforme e Condicionamento]{.kicker}

<!--en:cf547a8c-->
A desigualdade de Gibbs estabelece duas propriedades fundamentais da entropia em uma única linha cada:

<!--en:3c783b04-->
- **1. A distribuição uniforme maximiza a entropia discreta ($H(P) \le \log k$):**
  compare qualquer distribuição $P$ sobre $k$ resultados com a distribuição uniforme $U = (1/k, \ldots, 1/k)$:
  $$0 \le D_{\textrm{KL}}(P \| U) = \sum_{i=1}^k p_i \log\frac{p_i}{1/k} = \log k - H(P) \implies H(P) \le \log k$$

<!--en:8bb3fb03-->
- **2. O condicionamento nunca aumenta a entropia em média ($H(Y \mid X) \le H(Y)$):**
  compare a distribuição conjunta $p_{X,Y}$ com o produto independente das marginais $p_X p_Y$:
  $$H(Y) - H(Y \mid X) = \mathbb{E}_{p_{X,Y}}\!\left[\log\frac{p(x, y)}{p(x)p(y)}\right] = D_{\textrm{KL}}(p_{X,Y} \,\|\, p_X p_Y) \ge 0$$
  *(Nota: uma única realização $X = x$ ainda pode ter $H(Y \mid X = x) > H(Y)$, como quando um indicador raro $X=1$ revela que uma moeda normalmente determinística é justa.)*

<!--en:4387eed4-->
::: {.slide title="A Entropia Cruzada Decompõe-se em Entropia Mais KL"}

<!--en:0b7af27d-->
[A Decomposição da Perda]{.kicker}

<!--en:76c7f62f-->
A **entropia cruzada** de $P$ para $Q$ é a surpresa média experimentada por $Q$ em dados sorteados de $P$:

<!--en:f0122dde-->
- **Divisão aditiva exata:** somar e subtrair $\log p(x)$ dentro de $\textrm{CE}(P, Q) = -\mathbb{E}_P[\log q(x)]$ produz:
  $$\textrm{CE}(P, Q) = H(P) + D_{\textrm{KL}}(P \| Q)$$

<!--en:23de2e96-->
- **Por que a MLE minimiza a KL:** como a entropia dos dados $H(P)$ não depende dos parâmetros $\boldsymbol{\theta}$ do modelo, minimizar $\textrm{CE}(P, Q_{\boldsymbol{\theta}})$ é idêntico a minimizar $D_{\textrm{KL}}(P \| Q_{\boldsymbol{\theta}})$.

<!--en:13897af5-->
- **Exemplos do texto:** em $(P, Q)$, $1.294 = 0.898 + 0.396$ nats; na fonte diádica vs. uniforme $U$, $2.00 = 1.75 + 0.25$ bits.

<!--en:36ed8790-->
::: {.slide title="Classificação One-Hot e Log-Softmax Estável"}

<!--en:2ea46926-->
[Perda de Classificação Supervisionada]{.kicker}

<!--en:1014f8e1-->
Na classificação em $k$ classes, como a fórmula geral da entropia cruzada torna-se nossa perda de treinamento?

<!--en:ebf33364-->
- **Perda em um único exemplo:** para um rótulo registrado $y \in \{1, \ldots, k\}$, o alvo empírico é o vetor one-hot $\mathbf{e}_y$, logo $\textrm{CE}(\mathbf{e}_y, \mathbf{q}) = -\sum_{j=1}^k \mathbf{1}(j = y)\log q_j = -\log q_y$.

<!--en:412b6af3-->
- **NLL empírica no conjunto de dados:** tomando a média sobre $n$ exemplos de treinamento $\{(\mathbf{x}_i, y_i)\}_{i=1}^n$, obtemos:
  $$\mathcal{L}_{\textrm{CE}} = -\frac{1}{n}\sum_{i=1}^n \log q_{i, y_i}$$

<!--en:13badb2c-->
- **Estabilidade numérica via LogSumExp:** formar $q_j = e^{z_j}/\sum_\ell e^{z_\ell}$ primeiro causa estouro superior para logits grandes e estouro inferior para $\log 0 = -\infty$ em logits negativos. Os frameworks deslocam por $m = \max_\ell z_\ell$ diretamente no espaço logarítmico:
  $$\log q_y = (z_y - m) - \log \sum_{\ell=1}^k e^{z_\ell - m}$$

<!--en:94d3803f-->
::: {.slide title="O Piso Irredutível da Perda de Classificação"}

<!--en:e64ac5df-->
[Decomposição da Perda Populacional]{.kicker}

<!--en:6090a944-->
Em novos exemplos de teste $(\mathbf{x}, y) \sim P$, a entropia cruzada populacional divide-se em entropia condicional dos rótulos mais KL esperada:

<!--en:452e0aa6-->
- **Ótimo global único:** atinge $H(Y \mid X)$ se e só se $q(\cdot \mid \mathbf{x}) = p(\cdot \mid \mathbf{x})$ quase sempre.

<!--en:6db37113-->
- **Piso de ruído simétrico (taxa $\rho$, $k$ classes):** $H(Y \mid X) = H_b(\rho) + \rho\log(k - 1)$.

<!--en:adfa136f-->
::: {.slide title="Ruído Simétrico nos Rótulos e Custo do Excesso de Confiança"}

<!--en:a1ecbdd8-->
[Exemplo Resolvido: 10% de Ruído nos Rótulos]{.kicker}

<!--en:55195f9c-->
Com $k = 10$ classes e ruído nos rótulos $\rho = 0.1$, o piso é $H_b(0.1) + 0.1 \ln 9 = 0.325 + 0.220 = 0.545$ nats. Compare três preditores nessa distribuição ruidosa de teste:

<!--en:d99dbb04-->
**Por que o excesso de confiança prejudica:** um classificador que prevê $0.99$ na classe limpa atinge a acurácia máxima possível de $90\%$, mas sofre perda de $0.689$ nats porque cada um dos $10\%$ de rótulos trocados impõe $-\ln(0.01/9) = 6.80$ nats de surpresa.

<!--en:da17232c-->
::: {.slide title="Regras de Pontuação Estritamente Próprias e Calibração"}

<!--en:20e5bbeb-->
[Teoria da Decisão e Calibração]{.kicker}

<!--en:24b153a2-->
- **Regra de pontuação estritamente própria:** penalidade $S(\mathbf{q}, y)$ cujo escore esperado $\mathbb{E}_{y \sim \mathbf{p}}[S(\mathbf{q}, y)]$ possui mínimo único ao relatar $\mathbf{q} = \mathbf{p}$ (garantindo probabilidades calibradas).

<!--en:450a208e-->
- **Escore logarítmico ($-\log q_y$):** o excesso sobre a verdade é $D_{\textrm{KL}}(\mathbf{p} \| \mathbf{q}) \ge 0$; diverge quando $q_y \to 0$, punindo severamente erros confiantes.

<!--en:f643e758-->
- **Escore de Brier ($\sum_j(q_j - \mathbf{1}_{j=y})^2$):** o excesso sobre a verdade é $\|\mathbf{q} - \mathbf{p}\|_2^2 \ge 0$; limitado por $2$ mesmo quando $q_y = 0$.

<!--en:be2d474a-->
::: {.slide title="A Suavização de Rótulos Cria uma Diferença Ótima Finita"}

<!--en:a1a64269-->
[Alvos Suavizados]{.kicker}

<!--en:4887a82b-->
Com alvos one-hot ($\mathbf{e}_y$), alcançar $q_y = 1$ exige uma diferença infinita entre logits $z_y - z_j \to \infty$, causando crescimento ilimitado dos pesos e excesso de confiança. A **suavização de rótulos** mistura $\mathbf{e}_y$ com uma massa uniforme $\epsilon \in (0, 1)$:

<!--en:d89249ab-->
- **Diferença ótima finita entre logits:** minimizar $\textrm{CE}(\mathbf{p}^\epsilon, \mathbf{q})$ define $q_y = 1 - \epsilon + \epsilon/k$ e $q_j = \epsilon/k$ ($j \neq y$), o que o softmax atinge com uma diferença finita:
  $$z_y - z_j = \log\frac{1 - \epsilon + \epsilon/k}{\epsilon/k} = \log\!\left(1 + \frac{k(1 - \epsilon)}{\epsilon}\right)$$

<!--en:a768790a-->
- **Números concretos ($k = 10, \epsilon = 0.1$):** a diferença ótima entre logits é $\ln 91 \approx 4.51$, a probabilidade máxima prevista limita-se a $0.91$, e a perda de treinamento estabiliza-se em $H(\mathbf{p}^\epsilon) = 0.500$ nats em vez de $0$.

<!--en:b35c6005-->
::: {.slide title="Deriva dos Logits sob Alvos One-Hot vs. Suavizados"}

<!--en:1edfba85-->
[Dinâmica do Gradiente]{.kicker}

<!--en:2d529053-->
Sob descida de gradiente em um exemplo ($\nabla_{\mathbf{z}} \textrm{CE} = \mathbf{q} - \mathbf{p}^\epsilon$), um alvo one-hot ($\epsilon = 0$) amplia a diferença entre logits $g_t$ em $\approx k e^{-g_t}$ por passo, causando deriva logarítmica $g_t \approx \ln(kt)$, enquanto $\epsilon = 0.1$ trava a diferença em $\ln 91 = 4.51$:

<!--en:4d8f3e7d-->
::: {.slide title="Destilação de Conhecimento e Escalonamento por Temperatura"}

<!--en:20e325c8-->
[Destilação Professor-Aluno]{.kicker}

<!--en:aeb207dd-->
Na **destilação de conhecimento**, um modelo aluno compacto $\mathbf{z}^{\textrm{stu}}$ treina para reproduzir o conhecimento implícito nas probabilidades das classes erradas do professor, suavizando ambas com temperatura $\tau > 0$:

<!--en:a6111841-->
- **Por que multiplicar por $\tau^2$?** O gradiente de $D_{\textrm{KL}}(\mathbf{p}^{(\tau)} \| \mathbf{q}^{(\tau)})$ sem escala em relação ao logit do aluno $z_j^{\textrm{stu}}$ é $\frac{1}{\tau}(q_j^{(\tau)} - p_j^{(\tau)})$.

<!--en:719c4e82-->
- **Expansão de Taylor em alta temperatura ($\tau \gg 1$):** expandir $\mathrm{softmax}(\mathbf{z}/\tau)_j \approx \frac{1}{k}(1 + \frac{z_j - \bar{z}}{\tau})$ mostra que a diferença de probabilidades encolhe como $1/\tau$, logo o gradiente sem escala decai como $1/\tau^2$:
  $$\frac{\partial}{\partial z_j^{\textrm{stu}}} D_{\textrm{KL}}\!\left(\mathbf{p}^{(\tau)} \,\|\, \mathbf{q}^{(\tau)}\right) \approx \frac{1}{k\tau^2}\Big(\big(z_j^{\textrm{stu}} - \bar{z}^{\textrm{stu}}\big) - \big(z_j^{\textrm{tea}} - \bar{z}^{\textrm{tea}}\big)\Big)$$

<!--en:e2f2149f-->
::: {.slide title="Verificando o Escalonamento τ² do Gradiente em Código"}

<!--en:8d8183a3-->
[Numérica da Destilação]{.kicker}

<!--en:ec627a5b-->
Sem o fator $\tau^2$, elevar $\tau$ de $1$ para $20$ reduz a norma do gradiente de destilação em $300\times$ (de $0.64$ para $0.0021$); multiplicar por $\tau^2$ mantém a magnitude do gradiente estável perto do limite de ajuste de logits de média zero:

<!--en:40154215-->
::: {.slide title="A Entropia Diferencial Desloca-se com as Unidades"}

<!--en:005cc84b-->
[Variáveis Aleatórias Contínuas]{.kicker}

<!--en:87af9b7f-->
Para uma variável aleatória contínua $X$ com densidade $p(x)$, a **entropia diferencial** é $h(X) = -\int p(x)\log p(x)\,dx$. Ao contrário da entropia discreta $H(X)$, a entropia diferencial não é nem não negativa nem invariante à escala:

<!--en:61995073-->
- **Valores negativos e sensibilidade às unidades:** para $X \sim \mathrm{Unif}[0, a]$, $p(x) = 1/a$ fornece $h(X) = \log a$. Em $a = \tfrac12\text{ m}$, $h(X) = -\ln 2 \approx -0.693$ nats; registrar o mesmo comprimento em centímetros ($a = 50\text{ cm}$) soma $\ln 100 \approx 4.61$ nats.

<!--en:b41ed89e-->
- **Lei de mudança de variáveis:** sob qualquer bijeção suave $\mathbf{y} = g(\mathbf{x})$, o jacobiano desloca $h$:
  $$h(g(\mathbf{X})) = h(\mathbf{X}) + \mathbb{E}\big[\log |\det Dg(\mathbf{X})|\big]$$

<!--en:5d73723f-->
- **Limite de quantização e invariância da KL:** agrupar $X$ em células de largura $\Delta$ resulta em $H(X_\Delta) + \log \Delta \to h(X)$ quando $\Delta \to 0$. Em $D_{\textrm{KL}}(P \| Q) = \int p(x)\log\frac{p(x)}{q(x)}\,dx$, os fatores jacobianos se cancelam na razão $p/q$, portanto **a divergência KL é totalmente invariante ao reescalonamento de coordenadas**.

<!--en:0bf88c1c-->
::: {.slide title="Divergência KL entre Gaussianas Univariadas"}

<!--en:abb8289b-->
[Forma Fechada e Assimetria das Caudas]{.kicker}

<!--en:3442f48a-->
Comparar duas distribuições gaussianas $P = \mathcal{N}(\mu_1, \sigma_1^2)$ e $Q = \mathcal{N}(\mu_2, \sigma_2^2)$ produz uma forma fechada exata:

<!--en:b4b97bcb-->
- **Fórmula exata da KL gaussiana:**
  $$D_{\textrm{KL}}(P \| Q) = \log\frac{\sigma_2}{\sigma_1} + \frac{\sigma_1^2 + (\mu_1 - \mu_2)^2}{2\sigma_2^2} - \frac{1}{2}$$

<!--en:8b5e1fef-->
- **Modelo largo vs. dados estreitos:** $D_{\textrm{KL}}(\mathcal{N}(0, 1) \| \mathcal{N}(0, 4)) = \ln 2 + \tfrac18 - \tfrac12 \approx 0.318$ nats.

<!--en:9c3ee9ef-->
- **Modelo estreito vs. dados largos:** $D_{\textrm{KL}}(\mathcal{N}(0, 4) \| \mathcal{N}(0, 1)) = -\ln 2 + 2 - \tfrac12 \approx 0.807$ nats ($2.5\times$ maior devido à forte surpresa nas caudas para $|x| > 1.36$).

<!--en:af8b22e8-->
::: {.slide title="Estimação de Monte Carlo da KL e Entropia Máxima"}

<!--en:0c49d67f-->
[Variância Amostral e Otimalidade Gaussiana]{.kicker}

<!--en:1ecd928f-->
Estimar $D_{\textrm{KL}}(P \| Q)$ a partir de $n = 2 \times 10^5$ amostras é $4\times$ mais ruidoso ao amostrar a gaussiana larga ($16\times$ mais amostras necessárias para igual precisão) porque a divergência concentra-se nas caudas esparsas:

<!--en:e599512c-->
**Teorema da entropia máxima gaussiana:** como a surpresa gaussiana $-\log \varphi(x) = \tfrac12\log(2\pi\sigma^2) + \frac{(x-\mu)^2}{2\sigma^2}$ é quadrática, $\textrm{CE}(P, \varphi) = \tfrac12\log(2\pi e\sigma^2) = h(\varphi)$ para *toda* densidade $P$ com média $\mu$ e variância $\sigma^2$. Assim, $h(P) = h(\varphi) - D_{\textrm{KL}}(P \| \varphi) \le \tfrac12\log(2\pi e\sigma^2)$, com igualdade se e somente se $P = \mathcal{N}(\mu, \sigma^2)$.

<!--en:6d441018-->
::: {.slide title="Teste de Conceitos: Entropia, Pisos de Ruído e Unidades"}

<!--en:929b7671-->
[Teste de Conceitos]{.kicker}

<!--en:8a68ba3a-->
Resolva estes três cálculos diagnósticos:

<!--en:75723d69-->
1. **Baseline não treinado:** qual perda de entropia cruzada um classificador uniforme recém-inicializado apresenta em $3$ classes em nats, e em $10$ classes em bits?

<!--en:5bbf3a9e-->
2. **Perda de validação suspeita:** em um conjunto de dados de 10 classes no qual toda divisão tem $20\%$ de ruído simétrico nos rótulos, qual é o piso irredutível da perda populacional? O que você deve concluir se um colega relatar uma perda de validação de $0.40$ nats?

<!--en:47905f59-->
3. **Reescalonando alvos contínuos:** alturas de adultos são aproximadamente gaussianas com desvio padrão $\sigma = 0.07\text{ m}$. O que acontece com sua entropia diferencial $h(X)$ e com $D_{\textrm{KL}}(P \| Q)$ quando as alturas são convertidas para centímetros?

<!--en:557b98b6-->
**Respostas:**

<!--en:570cf6c8-->
1. **Baseline não treinado:** $\ln 3 \approx 1.10\text{ nats}$ para $3$ classes; $\log_2 10 = \frac{\ln 10}{\ln 2} \approx 3.32\text{ bits}$ ($2.30\text{ nats}$) para $10$ classes.

<!--en:2b8467bc-->
2. **Piso de ruído:** $H_b(0.2) + 0.2\ln 9 = 0.500 + 0.439 = 0.940\text{ nats}$ (acurácia máxima de $80\%$). Uma perda de validação de $0.40 < 0.940$ não pode vir de um modelo melhor: ela sinaliza vazamento de dados ou rótulos de validação limpos.

<!--en:727f5886-->
3. **Unidades:** em metros, $h = \tfrac12\ln(2\pi e) + \ln 0.07 = 1.42 - 2.66 = -1.24\text{ nats}$. Converter para centímetros multiplica $\sigma$ por $100$, somando $\ln 100 = 4.61\text{ nats}$ para resultar em $+3.36\text{ nats}$, enquanto $D_{\textrm{KL}}(P \| Q)$ permanece totalmente inalterada.

<!--en:ce4150a6-->
::: {.slide title="Resumo: Grandezas da Teoria da Informação"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:4f747513-->
| Grandeza | Definição matemática | Intervalo e invariância | Papel no aprendizado profundo |

<!--en:96643d3c-->
| **Autoinformação** | $I(x) = -\log p(x)$ | $[0, \infty]$; aditiva em eventos independentes | Perda de log-verossimilhança negativa de um exemplo |

<!--en:f2ee06ff-->
| **Entropia discreta** | $H(P) = -\sum_{i=1}^k p_i \log p_i$ | $[0, \log k]$; pico na uniforme $U$ | Piso de perda irredutível $H(Y \mid X)$; perguntas esperadas |

<!--en:74edb845-->
| **Entropia diferencial** | $h(P) = -\int p(x)\log p(x)\,dx$ | $(-\infty, \infty)$; desloca-se por $\mathbb{E}[\log|\det Dg|]$ | Entropia máxima gaussiana $\tfrac12\log(2\pi e\sigma^2)$ para variância fixa |

<!--en:41a5a6e6-->
| **Divergência KL** | $D_{\textrm{KL}}(P \| Q) = \mathbb{E}_P[\log(p/q)]$ | $[0, \infty]$; $0 \iff P = Q$; invariante à escala | Surpresa extra; penalidade por desajuste do modelo |

<!--en:ac8a245c-->
| **Entropia cruzada** | $\textrm{CE}(P, Q) = H(P) + D_{\textrm{KL}}(P \| Q)$ | $[H(P), \infty]$; escore logarítmico estritamente próprio | Objetivo padrão de treinamento para classificadores e LLMs |

<!--en:dda6b1e2-->
| **Suavização de rótulos** | $\mathbf{p}^\epsilon = (1-\epsilon)\mathbf{e}_y + (\epsilon/k)\mathbf{1}$ | Diferença ótima entre logits $\log(1 + k(1-\epsilon)/\epsilon)$ | Evita deriva ilimitada dos logits e excesso de confiança |

<!--en:ab9390b1-->
| **Perda de destilação** | $\tau^2 D_{\textrm{KL}}(\mathbf{p}^{(\tau)} \| \mathbf{q}^{(\tau)})$ | Escala de gradiente $\mathcal{O}(1)$ para todo $\tau > 0$ | Transfere conhecimento implícito das classes erradas do professor |
