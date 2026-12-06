<!--en:949c2ad4-->
# f-Divergências

<!--en:5590f6c1-->
Ao longo deste livro, sempre que ajustamos um modelo por máxima verossimilhança, medimos quão bem ele se aproxima dos dados com um único número: a divergência KL. Como vimos ao final da :numref:`sec_mdl-information_theory`, contudo, a divergência KL tem um ponto cego evidente: salta para o infinito no instante em que um modelo atribui probabilidade zero a um evento que de fato ocorre. Um classificador raramente esbarra nesse problema, pois uma camada softmax nunca emite um zero exato. Já uma rede generativa que mapeia um vetor de ruído de baixa dimensão no espaço de imagens esbarra nele de imediato, porque suas amostras vivem sobre uma superfície fina no espaço de imagens que pode errar por completo os dados reais. De que outras maneiras podemos comparar duas distribuições, e quais comparações ainda conseguem distinguir um modelo quase correto de outro completamente distante?

<!--en:680cfe59-->
O exemplo mais simples possível já revela o que pode dar errado. Suponha que os dados estejam concentrados em um único ponto, $P = \delta_0$, enquanto o modelo concentra toda a sua massa em um único ponto situado à distância $d$, $Q = \delta_d$. Intuitivamente, um modelo em $d = 0.01$ está quase certo e outro em $d = 100$ está muito longe, de modo que uma perda útil deveria diferenciar os dois. A :numref:`tab_mdl-point-mass-table` mostra o que cinco comparações padrão informam.

<!--en:bc775f45-->
:Cinco comparações das massas pontuais $\delta_0$ e $\delta_d$. A linha de MMD usa o kernel RBF com escala de comprimento $1$.

<!--en:6e8a594e-->
| comparação | $d = 0.01$ | $d = 1$ | $d = 100$ |

<!--en:aa88dc72-->
| divergência KL $D_{\textrm{KL}}(P\|Q)$ | $\infty$ | $\infty$ | $\infty$ |

<!--en:ba9a6195-->
| divergência de Jensen–Shannon | $\log 2$ | $\log 2$ | $\log 2$ |

<!--en:f1c9f3e1-->
| distância de variação total | $1$ | $1$ | $1$ |

<!--en:0e7c00fd-->
| discrepância média máxima $\textrm{MMD}^2$ | $0.0001$ | $0.79$ | $2.00$ |

<!--en:0c7949ed-->
| distância de Wasserstein $W_1$ | $0.01$ | $1$ | $100$ |

<!--en:b20f00b9-->
Observe a tabela com atenção: três das cinco linhas não se movem quando $d$ varia. Um modelo treinado com qualquer uma dessas três recebe exatamente a mesma perda em $d = 0.01$ e em $d = 100$ e, portanto, gradiente nulo em relação a $d$. A rede generativa adversarial (GAN) original do :numref:`chap_gans` encontrava-se exatamente nesse impasse, já que seu objetivo se reduz à linha de Jensen–Shannon a menos de constantes.

<!--en:8668418c-->
Essas três linhas congeladas pertencem a uma mesma família. A divergência KL compara $P$ e $Q$ por meio da razão $p/q$ entre suas densidades. Se mantivermos essa razão de densidades e variarmos a função convexa aplicada a ela, obteremos uma ampla família chamada de *f-divergências*. Todos os seus membros compartilham uma mesma demonstração de não negatividade, um mesmo método de estimação a partir de amostras e uma mesma razão estrutural para serem cegos à distância $d$. As duas linhas restantes, que de fato variam com $d$, evitam por completo a razão de densidades; estudaremos ambas na :numref:`sec_mdl-test-functions-transport`.

<!--en:7462d368-->
Uma vez estabelecida a família, responderemos a três perguntas recorrentes em todo o aprendizado profundo. Primeiro, importa qual distribuição vem primeiro na divergência KL — os dados, como na máxima verossimilhança, ou o modelo, como na inferência variacional (:numref:`sec_mdl-fwd-vs-rev-kl`)? Segundo, o que uma divergência pequena realmente garante a alguém que tenta distinguir $P$ de $Q$ (:numref:`sec_mdl-tv-pinsker`)? Terceiro, o que ainda conseguimos calcular quando ambas as distribuições são conhecidas apenas por meio de amostras (:numref:`sec_mdl-f-gan-dual`)? A :numref:`sec_mdl-coding-compression` terminou exatamente nessa última pergunta, e o treinamento adversarial apoia-se em sua resposta.

<!--en:eb807b32-->
Ao longo de toda esta seção, todos os logaritmos são naturais, de modo que as divergências KL e de Jensen–Shannon são medidas em nats. Escrevemos $P$ para a distribuição dos dados ou alvo e $Q$ para o modelo, $p$ e $q$ para suas funções de massa de probabilidade ou densidades, e $u = p/q$ para sua *razão de densidades*.

<!--en:d91be9ae-->
Podemos conferir diretamente em código cada entrada da :numref:`tab_mdl-point-mass-table`. A célula a seguir representa $\delta_0$ e $\delta_d$ como os vetores de probabilidade $(1, 0)$ e $(0, 1)$ sobre o suporte de dois pontos $\{0, d\}$ e avalia cada comparação a partir de sua definição. Três dessas definições aparecem nesta seção e as outras duas na próxima.

<!--en:ff87e4b2-->
## A Família das f-Divergências

<!--en:26ce30b4-->
Antes de generalizar a divergência KL, fixemos as propriedades mínimas que qualquer comparação entre duas distribuições deve satisfazer. A família das f-divergências surge então naturalmente quando perguntamos quais ingredientes a demonstração de não negatividade da KL realmente utiliza.

<!--en:82996d4e-->
### Divergências e Métricas

<!--en:99ce8e45-->
No mínimo, uma “distância entre distribuições” deve anular-se quando as duas distribuições coincidem e permanecer estritamente positiva quando diferem. Uma **divergência** é qualquer função de duas distribuições com essa propriedade:

<!--en:9ecde5d7-->
Nada além disso é exigido. Uma **métrica**, como a distância euclidiana $\|\mathbf{x} - \mathbf{y}\|$ entre dois vetores (:numref:`sec_linear-algebra`), precisa adicionalmente ser simétrica, $D(P, Q) = D(Q, P)$, e obedecer à desigualdade triangular, $D(P, R) \leq D(P, Q) + D(Q, R)$. A divergência KL é uma divergência: a desigualdade de Gibbs (:numref:`sec_mdl-information_theory`) garante que $D_{\textrm{KL}}(P\|Q) \geq 0$, com igualdade apenas quando $P = Q$. Ela viola, porém, ambos os axiomas de métrica, e um par de gaussianas univariadas exibe as duas falhas de imediato. Como calculamos naquela seção, a divergência KL entre duas gaussianas é

<!--en:f9bd0b20-->
Para $P = \mathcal{N}(0, 1)$ e $Q = \mathcal{N}(0, 4)$, essa fórmula fornece $D_{\textrm{KL}}(P\|Q) \approx 0.318$ nats em um sentido e $D_{\textrm{KL}}(Q\|P) \approx 0.807$ nats no outro, logo a KL não é simétrica. A desigualdade triangular falha por outro motivo. Tome três gaussianas de variância unitária centradas em $0$, $1$ e $2$: a fórmula fornece $D_{\textrm{KL}} = \tfrac{1}{2}$ para cada par adjacente, mas $2$ para o par extremo, e $2 > \tfrac{1}{2} + \tfrac{1}{2}$. Como a KL cresce com o *quadrado* da distância entre as médias, ela comporta-se como uma distância euclidiana ao quadrado, e não como um comprimento genuíno.

<!--en:bc19e042-->
Nenhuma das duas falhas precisa de conserto. Minimizar uma divergência não usa nem simetria nem desigualdade triangular, e a assimetria da KL revela-se uma genuína escolha de modelagem (:numref:`sec_mdl-fwd-vs-rev-kl`). Ainda assim, sempre que uma demonstração precisa encadear comparações de $P$ para $Q$ e de $Q$ para $R$, a desigualdade triangular torna-se indispensável. Felizmente, a família que estamos prestes a construir inclui também métricas verdadeiras.

<!--en:77fa242b-->
### O Modelo Geral de f-Divergência

<!--en:649f569c-->
A desigualdade de Gibbs é o que faz da KL uma divergência válida. Examinemos sua demonstração de perto, pois qualquer outra função que compartilhe as mesmas duas propriedades também produzirá uma divergência.

<!--en:f0c1afb4-->
Primeiro, reescreva a KL como a esperança sob $Q$ de uma função da razão de densidades $u(x) = p(x)/q(x)$:

<!--en:721b18fb-->
Vista assim, a KL pondera cada resultado por $Q$ e penaliza sua razão de densidades por meio da função $u \log u$. Confiramos essa fórmula em nosso exemplo recorrente da :numref:`sec_mdl-information_theory`, o par discreto $P = (0.6, 0.3, 0.1)$ e $Q = (0.2, 0.5, 0.3)$. Aqui as razões valem $u = 3$, $0.6$ e $\tfrac13$, ponderadas por $0.2$, $0.5$ e $0.3$:

<!--en:3220e14c-->
coincidindo com a divergência KL encontrada anteriormente.

<!--en:e72e2b7f-->
Segundo, observe a demonstração da não negatividade. Na :numref:`sec_mdl-information_theory`, aplicamos a desigualdade de Jensen uma vez a $-\log(q/p)$ sob $P$. Executado sob $Q$ sobre a função $u \log u$, esse mesmo argumento de um passo usa apenas dois fatos: a função é convexa e anula-se em $u = 1$. Nada nos impede de substituir $u \log u$ por qualquer função com essas duas propriedades. Seja $f : (0, \infty) \to \mathbb{R}$ convexa com $f(1) = 0$, e defina $f(0) = \lim_{u \downarrow 0} f(u)$, que pode ser $+\infty$. Suponha por ora que $p(x) = 0$ onde quer que $q(x) = 0$, o que escrevemos $P \ll Q$, de modo que uma esperança sob $Q$ enxergue toda $P$. A **f-divergência** de $P$ em relação a $Q$ é :cite:`Csiszar.1967`

<!--en:fb3f5742-->
Ponto a ponto, a razão $u = p/q$ mede o quanto $P$ sobre- ou sub-representa $x$ em relação a $Q$, e $f$ atribui uma penalidade que se anula quando $u = 1$. Chamamos $f$ de *função de divergência*. Boa parte da literatura chama-a de geradora da divergência, e nosso código abaixo armazena essas funções em um dicionário chamado `generators`. No texto, porém, reservamos a palavra *gerador* para uma rede que produz amostras, como na :numref:`sec_gan_objectives`.

<!--en:4541be03-->
Para precisar quando a divergência se anula, precisamos de um leve refinamento da convexidade: dizemos que $f$ é *estritamente convexa em $1$* se alguma reta passando por $(1, 0)$ permanecer estritamente abaixo de $f$ em todos os demais pontos, isto é, $f(u) > c\,(u - 1)$ para todo $u \neq 1$ e alguma inclinação $c$.

<!--en:8e09e209-->
**Proposição (não negatividade).** *Para qualquer $f$ convexa com $f(1) = 0$ e $P \ll Q$,*

<!--en:1020c70b-->
*e, se $f$ for estritamente convexa em $1$, então $D_f(P\|Q) = 0$ se e somente se $P = Q$.*

<!--en:cf32a969-->
**Demonstração.** A desigualdade de Jensen (:numref:`subsec_mdl-jensen`) afirma que $\mathbb{E}[f(U)] \geq f(\mathbb{E}[U])$ para qualquer função convexa $f$ e variável aleatória $U$. Aplique-a a $U = u(x)$ com $x \sim Q$. Tudo repousa sobre uma única identidade: a razão de densidades tem média igual a um sob $Q$, pois $\mathbb{E}_Q[u] = \sum_x q(x)\, p(x)/q(x) = \sum_x p(x) = 1$. Portanto,

<!--en:b1486db0-->
Para o caso de igualdade, tome a reta suporte $c\,(u - 1)$ estritamente abaixo de $f$ fora de $1$. Então $D_f(P\|Q) \geq \mathbb{E}_Q[c\,(u - 1)] = 0$, e a diferença é a esperança de $f(u) - c\,(u - 1)$, estritamente positiva onde quer que $u \neq 1$. Logo, $D_f(P\|Q) = 0$ força $u(x) = 1$ em todo $x$ com $q(x) > 0$, o que significa $P = Q$. $\blacksquare$

<!--en:1950d86f-->
A identidade $\mathbb{E}_Q[u] = 1$ que sustentou essa demonstração traz uma segunda consequência prática que usaremos repetidas vezes: somar qualquer múltiplo $c\,(u - 1)$ a $f$ deixa todas as divergências inalteradas, já que $\mathbb{E}_Q[c\,(u - 1)] = 0$. As funções $u \log u$ e $u \log u - u + 1$, por exemplo, definem exatamente a mesma divergência KL.

<!--en:1c818a77-->
Até aqui supusemos $P \ll Q$, mas nosso exemplo inicial de massas pontuais viola essa condição. Um modelo generativo inicia o treinamento exatamente nesse regime, com suas amostras e os dados ocupando regiões disjuntas, de modo que precisamos estender $D_f$ para lidar com zeros em $q$. Resultados com $p(x) = q(x) = 0$ não contribuem nada. Onde $p(x) = 0 < q(x)$, a contribuição é simplesmente $q(x)\, f(0)$, como já indica a definição. Onde $q(x) = 0 < p(x)$, a razão explode, portanto definimos a contribuição como o limite de $q\, f(p/q)$ quando $q \downarrow 0$. Substituir $t = p/q$ reescreve essa expressão como $p\, f(t)/t$, cujo limite é $p(x)\, f'(\infty)$ com $f'(\infty) := \lim_{t \to \infty} f(t)/t$. Para uma função convexa $f$, a secante $f(t)/t$ e a derivada $f'(t)$ compartilham o mesmo limite no infinito, o que explica a notação. Tanto $f(0)$ quanto $f'(\infty)$ podem valer $+\infty$.

<!--en:9704bf33-->
Aplique agora essa regra às massas pontuais $\delta_0$ e $\delta_d$ para qualquer $d \neq 0$. Em $x = 0$ temos $q = 0 < p = 1$, e em $x = d$ temos $p = 0 < q = 1$, logo

<!--en:f2fb3d0b-->
Observe que $d$ desapareceu do lado direito. Isso revela algo muito mais forte do que a :numref:`tab_mdl-point-mass-table` isoladamente mostrava: *toda* f-divergência é constante em suportes disjuntos. Ela não consegue distinguir um erro pequeno de um erro enorme, de modo que um modelo treinado sobre ela recebe gradiente nulo em relação à distância que separa os suportes. Para a KL, $f(u) = u \log u$ fornece $f(0) = 0$ e $f'(\infty) = \lim_{t \to \infty} \log t = \infty$, reproduzindo a primeira linha da :numref:`tab_mdl-point-mass-table`. As outras duas linhas congeladas decorrem assim que escrevemos suas funções de divergência.

<!--en:8092dc62-->
### Funções de Divergência Comuns

<!--en:f622d520-->
Cada linha da :numref:`tab_mdl-f-div-generators` corresponde a uma escolha de $f$, e a :numref:`fig_mdl-f-div-generators` traça seis dessas curvas lado a lado. A coluna $f''(1)$, que registra a curvatura em $u = 1$, terá papel central na próxima subseção.

<!--en:707a8742-->
:Funções de divergência comuns. Cada linha apresenta a função $f$ de uma divergência, sua curvatura em $u = 1$, se a divergência é simétrica e se ela (ou sua raiz quadrada) é uma métrica.

<!--en:8c37f10f-->
| Divergência | $f(u)$ | $f''(1)$ | Simétrica? | Métrica? |

<!--en:efbacb76-->
| Kullback–Leibler (direta) | $u \log u$ | $1$ | não | não |

<!--en:e6d7146a-->
| KL reversa | $-\log u$ | $1$ | não | não |

<!--en:e24bc821-->
| $\chi^2$ de Pearson | $(u - 1)^2$ | $2$ | não | não |

<!--en:7ec89116-->
| Hellinger ao quadrado $d_{\mathrm{H}}^2$ | $(\sqrt{u} - 1)^2$ | $\tfrac12$ | sim | $d_{\mathrm{H}}$ é métrica |

<!--en:359cffef-->
| variação total | $\tfrac{1}{2}\lvert u - 1 \rvert$ | não existe (quina) | sim | sim |

<!--en:10b5f4f5-->
| Jensen–Shannon | $\tfrac{u}{2} \log u - \tfrac{u+1}{2} \log \tfrac{u+1}{2}$ | $\tfrac14$ | sim | $\sqrt{\textrm{JS}}$ é métrica |

<!--en:d71b73d7-->
| $\alpha$-divergência ($\alpha \neq 0, 1$) | $\dfrac{u^\alpha-\alpha u+\alpha-1}{\alpha(\alpha-1)}$ | $1$ | apenas em $\alpha = \tfrac{1}{2}$ | raiz quadrada em $\alpha = \tfrac{1}{2}$ |

<!--en:a5fe3676-->
![Seis funções de divergência, com as curvas suaves deslocadas por $f'(1)(u-1)$ para que todas toquem o zero tangencialmente em $u=1$ sem alterar suas divergências. Perto de $u=1$, as curvas suaves são parábolas com as curvaturas $1, 1, 2, \tfrac12, \tfrac14$ listadas na tabela, enquanto a variação total apresenta uma quina aguda. Longe de $u=1$, elas penalizam discordâncias de modos muito distintos: a KL reversa explode quando $u \to 0$, a KL direta e a $\chi^2$ crescem superlinearmente, e a variação total cresce linearmente.](../img/mdl-it-f-div-generators.svg)

<!--en:46af4513-->
A **KL reversa** usa $f(u) = -\log u$, porque $\mathbb{E}_Q[-\log(p/q)] = \mathbb{E}_Q[\log(q/p)] = D_{\textrm{KL}}(Q\|P)$. Trocar os argumentos da KL equivale, portanto, apenas a outra escolha de $f$, razão pela qual ambas as direções aparecem lado a lado na mesma tabela. O Exercício :exref:`ex_mdl-divergences-distances-recover-kl-reverse-kl`a apresenta a receita geral para inverter os argumentos de qualquer f-divergência.

<!--en:9dedb414-->
A **variação total** usa $f(u) = \tfrac{1}{2}|u - 1|$, que se simplifica em $\sum_x q(x)\, \tfrac12 |p(x)/q(x) - 1| = \tfrac{1}{2}\sum_x |p(x) - q(x)|$. Escrevemo-la como $\textrm{TV}(P, Q)$. Trata-se da metade da distância $\ell_1$ entre os vetores de probabilidade; em nosso par recorrente, $\textrm{TV} = \tfrac12(0.4 + 0.2 + 0.2) = 0.4$. Explicaremos o que esse número significa para distinguir $P$ de $Q$ na :numref:`sec_mdl-tv-pinsker`. Nas massas pontuais, sua função de divergência fornece $f(0) + f'(\infty) = \tfrac12 + \tfrac12 = 1$, explicando a terceira linha da :numref:`tab_mdl-point-mass-table`.

<!--en:223f7b9d-->
A **divergência $\chi^2$ de Pearson** usa a parábola $f(u) = (u - 1)^2$, fornecendo $\chi^2(P\|Q) = \sum_x q(x)\,\big(p(x)/q(x) - 1\big)^2
= \sum_x (p(x) - q(x))^2 / q(x)$. No par recorrente, ela vale $0.16/0.2 + 0.04/0.5 + 0.04/0.3 = 1.0133$. Observe o peso severo atribuído a discrepâncias nos resultados em que $Q$ é pequeno: apenas o primeiro resultado, no qual $q = 0.2$, responde por $0.8$ do total.

<!--en:1f5b448a-->
A **divergência de Jensen–Shannon** :cite:`Lin.1991` simetriza a KL comparando ambas as distribuições com sua mistura igualitária $M = \tfrac{1}{2}(P + Q)$ (com função de massa $m$):

<!--en:29f6f94c-->
Como $M$ coloca massa onde quer que $P$ ou $Q$ coloquem, as razões $p/m$ e $q/m$ jamais explodem: $p/m = 2p/(p + q) \leq 2$, logo cada parcela de KL vale no máximo $\log 2$. Assim, a JS é simétrica e limitada, $0 \leq \textrm{JS}(P, Q) \leq \log 2$, atingindo seu teto $\log 2$ apenas quando $P$ e $Q$ têm suportes disjuntos (caso em que $p/m = 2$ sempre que $p > 0$). De forma notável, sua raiz quadrada é uma métrica verdadeira :cite:`Endres.Schindelin.2003`. Reescrever a :eqref:`eq_mdl-js-def` em termos da razão $u$ produz a função de divergência da tabela (Exercício :exref:`ex_mdl-divergences-distances-recover-kl-reverse-kl`c), que satisfaz $f(0) = f'(\infty) = \tfrac12 \log 2$. A soma vale $\log 2$, exatamente a segunda linha da :numref:`tab_mdl-point-mass-table`. Nossa identidade única $D_f(\delta_0\|\delta_d) = f(0) + f'(\infty)$ explicou agora as três linhas congeladas.

<!--en:c956e313-->
A **divergência de Hellinger ao quadrado** é $d_{\mathrm{H}}^2(P, Q) = \sum_x \big(\sqrt{p(x)} - \sqrt{q(x)}\big)^2$. Sua raiz quadrada $d_{\mathrm{H}}$ é simplesmente a distância euclidiana entre os vetores $\sqrt{p}$ e $\sqrt{q}$, o que torna $d_{\mathrm{H}}$ imediatamente uma métrica (Exercício :exref:`ex_mdl-divergences-distances-prove-that-total-variation`b).

<!--en:b34e944d-->
A última linha da tabela é uma família contínua dentro da família, as **$\alpha$-divergências** :cite:`Amari.2016`, geradas por

<!--en:f2e99370-->
Para todo $\alpha \neq 0, 1$, essa função é convexa com $f_\alpha(1) = 0$ e curvatura $f_\alpha''(1) = 1$. Quando $\alpha \to 1$, aproxima-se de $u\log u - u + 1$ e, quando $\alpha \to 0$, aproxima-se de $-\log u + u - 1$. Como somar um múltiplo de $u - 1$ não altera nenhuma divergência, os dois limites recuperam as divergências KL direta e reversa. A meio caminho entre elas, em $\alpha = \tfrac12$, obtemos $2(\sqrt{u} - 1)^2$ (o dobro de Hellinger ao quadrado), enquanto $\alpha = 2$ fornece metade de $\chi^2$. Um único parâmetro $\alpha$ interpola suavemente, portanto, da KL reversa até a KL direta passando por Hellinger, seguindo adiante até $\chi^2$ (o Exercício :exref:`ex_mdl-divergences-distances-recover-kl-reverse-kl`d conecta essa família à divergência de Rényi).

<!--en:1a4a0959-->
Avaliemos as seis primeiras linhas em nosso par recorrente em ambas as ordens dos argumentos. A KL deve imprimir $0.396$ e $0.365$ nats, coincidindo com a :numref:`sec_mdl-information_theory`, enquanto TV e $\chi^2(P\|Q)$ devem reproduzir os cálculos à mão acima.

<!--en:c4634e5f-->
Como esperado, a linha da KL é assimétrica, e a linha da KL reversa é simplesmente a linha da KL com as colunas trocadas. A linha de $\chi^2$ também é assimétrica ($1.0133$ contra $0.8000$). Em contrapartida, Hellinger ao quadrado ($0.1862$), TV ($0.4$) e JS são simétricas, ficando a JS em $0.0911$ nats, bem abaixo de seu teto $\log 2 \approx 0.693$. Seis divergências examinaram o mesmo par de distribuições e devolveram números que abrangem uma ordem de grandeza, de $0.09$ a $1.01$. Contudo, se multiplicarmos a KL por $2$, Hellinger ao quadrado por $4$ e JS por $8$, os três valores reescalonados passam a ser $0.79$, $0.74$ e $0.73$. Por que três funções tão diferentes da razão de densidades quase concordam entre si, e de onde vieram os fatores $2$, $4$ e $8$?

<!--en:148febe2-->
### A Forma Quadrática Local

<!--en:8e6b00c9-->
As curvas da :numref:`fig_mdl-f-div-generators` comportam-se de maneiras muito diferentes longe de $u = 1$. Perto de $u = 1$, porém, todas colapsam em uma única função a menos de um fator constante, talvez a propriedade mais surpreendente de toda a família. Nada mais adiante nesta seção depende desta subseção, de modo que você pode pulá-la em uma primeira leitura.

<!--en:fe3da86a-->
Como somar um termo linear $c\,(u - 1)$ deixa qualquer divergência inalterada, nem o valor $f(1) = 0$ nem a inclinação $f'(1)$ afetam $D_f$. A primeira propriedade que distingue uma função de divergência suave de outra é sua curvatura $f''(1)$. Perto de $u = 1$, toda $f$ suave parece-se com a parábola $\tfrac12 f''(1)(u - 1)^2$, e a esperança de $(u - 1)^2$ sob $Q$ não é outra senão a divergência $\chi^2$, $\mathbb{E}_Q[(u - 1)^2] = \sum_x (p(x) - q(x))^2/q(x)$. Seja $r = \max_x |u(x) - 1|$ a medida de quão longe a razão de densidades se afasta de $1$.

<!--en:ac01e00d-->
**Proposição (forma quadrática local).** *Sejam $P \ll Q$, $0 < r < 1$, $f$ três vezes diferenciável em $[1 - r, 1 + r]$ com $|f'''| \leq B$ nesse intervalo, e suponha que $|u(x) - 1| \leq r$ para todo $x$ com $q(x) > 0$. Então*

<!--en:232b9793-->
**Demonstração.** Como $f(1) = 0$, o teorema de Taylor com resto fornece $f(u) = f'(1)(u - 1) + \tfrac12 f''(1)(u - 1)^2 + R(u)$ com $|R(u)| \leq B |u - 1|^3 / 6$. Tome $\mathbb{E}_Q$ termo a termo. O termo linear anula-se porque $\mathbb{E}_Q[u - 1] = 0$, eliminando a única diferença de primeira ordem entre duas funções $f$. O termo quadrático torna-se $\tfrac12 f''(1)\, \chi^2(P\|Q)$, e o resto satisfaz $\mathbb{E}_Q|R| \leq \tfrac{B}{6}\,\mathbb{E}_Q|u - 1|^3 \leq \tfrac{B r}{6}\, \mathbb{E}_Q(u - 1)^2 = \tfrac{B r}{6}\,\chi^2$. $\blacksquare$

<!--en:a96be2ff-->
Em suma, $D_f \approx \tfrac12 f''(1)\, \chi^2$ com erro relativo proporcional a $r$: sempre que $P$ está próxima de $Q$, todas as f-divergências suaves são múltiplos escalares umas das outras. Os fatores $2$, $4$ e $8$ aplicados à KL, a Hellinger ao quadrado e à JS são simplesmente $2/f''(1)$, e o alvo que os três produtos aproximam é $\chi^2(P\|Q) = 1.013$. Em nosso par recorrente, eles ainda ficam cerca de um quarto abaixo desse valor, o que não surpreende: a maior razão vale $3$, logo $r = 2$, fora da hipótese $r < 1$ da proposição. Para observar a aproximação quadrática estreitar-se, deslizemos $P$ em direção a $Q$ ao longo do segmento $P_t = Q + t\,(P - Q)$. Isso multiplica cada $u - 1$ por $t$, produzindo $r = 2t$. Para quatro divergências suaves, imprimimos a razão $D_f(P_t\|Q) / \big(\tfrac12 f''(1)\, \chi^2(P_t\|Q)\big)$, que deve convergir para $1$ à taxa proporcional a $t$.

<!--en:01412936-->
Em $t = 0.5$, as quatro divergências situam-se entre cerca de $75\%$ e $85\%$ de suas aproximações quadráticas; em $t = 0.1$ superam $91\%$ e, em $t = 0.01$, superam $99\%$. Entre as duas últimas linhas, $t$ cai dez vezes e cada diferença relativa cai quase dez vezes também, confirmando o fator linear $r$ da proposição. O próprio limite é conservador: para a KL em $t = 0.1$, temos $r = 0.2$ e $|f'''(u)| = 1/u^2 \leq 1/0.8^2$, o que permite erro relativo de cerca de $10\%$, enquanto a discrepância real é de apenas $4\%$. A lição prática para otimização é direta: f-divergências suaves só discordam de forma relevante em distribuições distantes, exatamente o regime do início do treinamento, quando o modelo ainda está longe dos dados.

<!--en:76c088bc-->
Dentro de uma família paramétrica, essa forma quadrática local comum é governada pela matriz de informação de Fisher $\mathbf{I}(\boldsymbol{\theta}) = \mathbb{E}\big[\nabla_{\boldsymbol{\theta}}
\log q_{\boldsymbol{\theta}}\, \nabla_{\boldsymbol{\theta}} \log
q_{\boldsymbol{\theta}}^\top\big]$ da :numref:`sec_mdl-maximum_likelihood`. Para um pequeno passo de parâmetros $\mathbf{h}$, a razão de densidades entre $q_{\boldsymbol{\theta} + \mathbf{h}}$ e $q_{\boldsymbol{\theta}}$ expande-se como $u \approx 1 + \mathbf{h}^\top \nabla_{\boldsymbol{\theta}} \log q_{\boldsymbol{\theta}}$. Portanto, $\chi^2(q_{\boldsymbol{\theta} + \mathbf{h}}\| q_{\boldsymbol{\theta}}) =
\mathbb{E}[(u - 1)^2] \approx \mathbf{h}^\top \mathbf{I}(\boldsymbol{\theta})\,
\mathbf{h}$, de modo que toda $D_f$ suave possui hessiana $f''(1)\, \mathbf{I}(\boldsymbol{\theta})$ em $\mathbf{h} = \mathbf{0}$. O gradiente natural da :numref:`sec_mdl-adaptive-stochastic-methods`, embora costume ser motivado pela divergência KL, produziria a mesma atualização sob qualquer f-divergência suave. A variação total é a única exceção da nossa tabela: sua função de divergência tem uma quina em $u = 1$ e nenhuma segunda derivada ali, e o Exercício :exref:`ex_mdl-divergences-distances-sharpness-pinsker-coins-biases`b explora como isso altera seu comportamento quando $P$ se aproxima de $Q$.

<!--en:6e2603a2-->
## KL Direta e Reversa

<!--en:51e4536b-->
A máxima verossimilhança, critério de treinamento por trás da maioria dos modelos deste livro, minimiza a divergência KL com os dados no primeiro argumento. Já a inferência variacional minimiza a divergência KL com o modelo no primeiro argumento. Ambas as ordens aparecem em linhas separadas na :numref:`tab_mdl-f-div-generators` e, quando ajustamos um modelo $Q_{\boldsymbol{\theta}}$ (com densidade $q_{\boldsymbol{\theta}}$) a uma distribuição-alvo $P$ situada fora da família de modelos, elas puxam o modelo em direções opostas:

<!--en:08c69487-->
* A **KL direta**, $D_{\textrm{KL}}(P \,\|\, Q_{\boldsymbol{\theta}}) = \mathbb{E}_P[\log(p/q_{\boldsymbol{\theta}})]$, calcula a esperança sobre a *distribuição verdadeira*. Sempre que $q_{\boldsymbol{\theta}}(x) \to 0$ em um ponto onde $p(x) > 0$, a divergência explode. A KL direta portanto *evita zeros*, ou *cobre modos*: o modelo precisa esticar-se para cobrir todos os modos dos dados, isto é, todas as regiões onde $p$ se concentra, mesmo que isso o obrigue a espalhar massa sobre regiões vazias que $P$ jamais visita.

<!--en:00b76e57-->
* A **KL reversa**, $D_{\textrm{KL}}(Q_{\boldsymbol{\theta}} \,\|\, P) = \mathbb{E}_{Q_{\boldsymbol{\theta}}}[\log(q_{\boldsymbol{\theta}}/p)]$, calcula a esperança sobre o *modelo*. Aqui o modelo é severamente penalizado por colocar massa onde a distribuição verdadeira não tem nenhuma, enquanto qualquer modo ignorado pelo modelo contribui zero para o objetivo. A KL reversa portanto *força zeros*, ou *busca modos*: o modelo fixa-se na parcela do alvo que consegue explicar bem.

<!--en:32b740e5-->
Na prática, a escolha da direção muitas vezes é decidida pelo que conseguimos efetivamente calcular. A KL direta exige amostras de $P$ e a densidade do modelo, e minimizá-la é simplesmente máxima verossimilhança: a :numref:`subsec_mdl-nll-crossentropy` mostra que a log-verossimilhança negativa média coincide com a entropia cruzada da distribuição empírica para o modelo, que difere da KL direta apenas por uma constante independente de $\boldsymbol{\theta}$. A KL reversa exige amostras do modelo e a densidade do alvo, funcionando mesmo quando a densidade do alvo é conhecida apenas a menos de uma constante normalizadora. A inferência variacional (:numref:`sec_mdl-latent-em-elbo`) opera exatamente nesse cenário: seu alvo $P$ é uma distribuição a posteriori com normalizador intratável, razão pela qual ela minimiza $D_{\textrm{KL}}(Q_{\boldsymbol{\theta}}\|P)$ sobre aproximações tratáveis $Q_{\boldsymbol{\theta}}$.

<!--en:386d2ddd-->
Quando tanto amostras quanto densidades estão disponíveis em ambos os lados, contudo, a direção torna-se uma genuína escolha de projeto. Um modelo aluno destilado de um professor [(:numref:`sec_lm_distillation`)]{.content-visible when-profile="staging"} espalha-se para cobrir tudo o que o professor poderia dizer quando o professor vem primeiro, e concentra-se nas saídas mais prováveis do professor quando o aluno vem primeiro. De modo análogo, a penalidade KL na :numref:`sec_regularized` coloca a política aprendida no primeiro argumento, mantendo-a longe de ações que a política de referência nunca executa.

<!--en:96ffbb83-->
Se a família de modelos contém $P$, ambas as direções recuperam $P$. Elas se separam quando o modelo está *mal especificado*, e a ilustração mais clara consiste em ajustar uma única gaussiana a uma mistura bimodal. Para a KL direta, nem sequer é necessária otimização numérica. Como a KL direta equivale a uma constante menos $\mathbb{E}_P[\log q(X)]$, seu minimizador é a gaussiana de máxima verossimilhança com $P$ no lugar da distribuição empírica, e a máxima verossimilhança em uma família exponencial iguala as estatísticas suficientes esperadas (:numref:`subsec_mdl-moment-matching`): $\mu^* = \mathbb{E}_P[X]$ e $(\sigma^*)^2 = \textrm{Var}_P(X)$, desde que a variância seja finita. A KL reversa não tem solução em forma fechada desse tipo e pode apresentar mínimos locais separados perto de cada modo.

<!--en:1fdc9c50-->
Para a mistura bimodal $P = 0.7\,\mathcal{N}(-2, 0.6^2) + 0.3\,\mathcal{N}(2, 0.6^2)$, podemos prever de antemão o ajuste direto. Sua média é $0.7(-2) + 0.3(2) = -0.8$. Sua variância é a variância intracomponente somada à variância entre componentes, que para pesos $w_1$, $w_2$ e médias separadas por $\Delta$ vale $w_1 w_2 \Delta^2$, resultando em $0.36 + 0.7 \cdot 0.3 \cdot 4^2 = 3.72$. Para o ajuste reverso, executamos um otimizador sem derivadas sobre $\boldsymbol{\theta} = (\mu, \log\sigma)$ a partir de dois pontos iniciais — uma vez na origem e outra vez perto do modo menor —, avaliando cada divergência KL por quadratura numérica em uma grade. Para cada ajuste, a próxima célula informa a média, o desvio padrão e ambas as divergências.

<!--en:29f0588e-->
O ajuste direto confirma nosso cálculo: $\mu = -0.800$ e $\sigma = 1.929 \approx \sqrt{3.72}$. Trata-se de uma curva em sino larga estendida sobre ambos os modos, colocando massa expressiva no vale entre eles onde $P$ quase não tem nenhuma. O primeiro ajuste reverso pousa em $\mu = -1.998$, $\sigma = 0.603$: abraça a componente dominante e quase não deixa massa sobre a menor. Sua KL reversa, $0.356$ nats, fica próxima de $\log(1/0.7) \approx 0.357$, o preço de tratar a componente de $70\%$ como se fosse toda a distribuição. Iniciado perto do modo menor, o otimizador estaciona em $\mu = +1.995$, com KL reversa de $1.202$ nats, próxima de $\log(1/0.3) \approx 1.204$. Qual modo uma aproximação variacional captura depende, portanto, de sua inicialização.

<!--en:25fee1af-->
Como a KL reversa calcula a média sob o modelo, qualquer modo que o modelo deixa de visitar jamais é inspecionado. O objetivo nota apenas que o modo escolhido detém peso $0.7$ (ou $0.3$) em vez de $1$. É por isso que distribuições a posteriori variacionais são conhecidas por subestimar a incerteza: aqui o ajuste reverso tem desvio padrão $0.60$, enquanto o do alvo é $1.93$.

<!--en:9a119b4c-->
As duas últimas colunas evidenciam a intensidade com que os dois critérios discordam sobre um mesmo modelo. A KL direta, critério da máxima verossimilhança, penaliza o ajuste ao modo dominante em $5.98$ nats (mais de dez vezes os $0.558$ nats do ajuste largo) e o ajuste ao modo menor em $14.5$ nats. Em ambos os casos, o modo descartado fica a uma distância superior a seis desvios padrão do modelo em relação à sua média, região em que $\log q$ é fortemente negativo (Exercício :exref:`ex_mdl-divergences-distances-mode-dropping`c). A KL reversa ordena os dois primeiros ajustes na ordem oposta, $0.356$ nats contra $1.27$: o que ela não perdoa é a massa que o ajuste largo deposita no vale vazio entre os modos.

<!--en:c75a036a-->
Nossas regras de fronteira para densidades que se anulam capturam esse contraste no limite. Para a KL direta, $f(u) = u \log u$ tem $f'(\infty) = \infty$, de modo que atribuir massa nula do modelo onde $P$ tem massa positiva custa infinito, enquanto $f(0) = 0$ significa que colocar massa do modelo onde $P$ não tem nenhuma não adiciona termo de fronteira algum. Para a KL reversa, $f(u) = -\log u$, esses dois valores trocam de lugar.

<!--en:e09bb560-->
## Variação Total, Desigualdade de Pinsker e Processamento de Dados

<!--en:0dfac395-->
Saber que uma divergência vale $0.4$ diz muito pouco isoladamente enquanto não soubermos o que esse número garante na prática. Para a variação total, o significado operacional é completamente transparente, e a desigualdade de Pinsker transfere boa parte desse significado para a divergência KL.

<!--en:30ace03e-->
### Variação Total

<!--en:5a0b84ce-->
A função de divergência $\tfrac12|u - 1|$ é a entrada mais simples da :numref:`tab_mdl-f-div-generators`: penaliza apenas a distância absoluta entre a razão e $1$. Sua divergência, metade da distância $\ell_1$ entre $p$ e $q$, admite uma segunda forma equivalente que torna o número imediatamente interpretável. A variação total é a maior diferença possível entre as probabilidades que $P$ e $Q$ atribuem a qualquer evento $A$:

<!--en:b10f82d3-->
Se $\textrm{TV}(P, Q) = 0.03$, nenhum evento pode separar as duas distribuições por mais de três pontos percentuais. O supremo é atingido pelo evento $A^\star = \{x : p(x) > q(x)\}$ formado pelos resultados que $P$ favorece em relação a $Q$. Para verificar isso, escolha qualquer evento $A$. Então $P(A) - Q(A) = \sum_{x \in A} (p(x) - q(x)) \leq \sum_{x \in A^\star} (p(x) - q(x))$, pois trocar $A$ por $A^\star$ apenas acrescenta termos não negativos e descarta termos não positivos. Como $\sum_x (p(x) - q(x)) = 0$, as partes positiva e negativa de $p - q$ têm igual magnitude total, de modo que o lado direito vale $\tfrac12 \sum_x |p(x) - q(x)|$; o mesmo limite aplica-se a $Q(A) - P(A)$.

<!--en:acf01501-->
Em nosso par recorrente, $A^\star$ consiste apenas no primeiro resultado, fornecendo $\textrm{TV} = 0.6 - 0.2 = 0.4$, como já havíamos obtido. A :numref:`fig_mdl-tv-area` ilustra a mesma geometria para duas densidades contínuas. A variação total também é uma métrica verdadeira: ambas as formas são manifestamente simétricas, e a desigualdade triangular decorre diretamente da fórmula em $\ell_1$ (Exercício :exref:`ex_mdl-divergences-distances-prove-that-total-variation`a).

<!--en:69f00d14-->
![Duas densidades de mesma variância e as regiões onde discordam. O lóbulo onde $p > q$ e o lóbulo onde $q > p$ têm mesma área, e essa área comum é a distância de variação total. O evento que atinge o supremo é $A^\star = \{p > q\}$, aqui a semirreta à esquerda do cruzamento: chutar $P$ ali e $Q$ no restante constitui o teste ótimo de amostra única.](../img/mdl-it-tv-area.svg)

<!--en:1bf64935-->
A forma de supremo confere à TV um significado estatístico concreto. Imagine entregar a um testador uma única amostra, sorteada com igual probabilidade $\tfrac12$ de $P$ ou de $Q$, e perguntar qual distribuição a gerou. Qualquer teste determinístico responde “$P$” quando a amostra cai em alguma região $A$ e “$Q$” caso contrário, acertando com probabilidade

<!--en:64ad1ff1-->
com igualdade em $A = A^\star$. Todo teste assume essa forma para algum $A$ (um teste aleatorizado apenas faz a média de testes determinísticos e não pode superá-los), de modo que mesmo o testador ótimo supera o lançamento de uma moeda honesta em no máximo $\textrm{TV}/2$. Em nosso par recorrente, o teste ótimo responde “$P$” no primeiro resultado e acerta $70\%$ das vezes. Tanto o discriminador de uma GAN (tentando distinguir dados reais de amostras geradas) quanto um detector de texto gerado por máquina são testadores desse tipo, e a variação total impõe um teto intransponível para a acurácia de qualquer um deles a partir de uma única amostra.

<!--en:59b67f66-->
### A Desigualdade de Pinsker

<!--en:ea79c1e6-->
A variação total limita todo teste estatístico, enquanto a divergência KL é o que normalmente conseguimos calcular ou controlar na prática, já que as perdas de redes neurais são construídas a partir de log-probabilidades. A desigualdade de Pinsker faz a ponte entre as duas: uma divergência KL pequena certifica que nenhum teste consegue distinguir com confiabilidade $P$ de $Q$. As regiões de confiança para políticas na :numref:`sec_ppo` são um exemplo clássico: a garantia de melhoria monótona é demonstrada em termos de variação total, mas imposta por meio de um limite sobre a KL.

<!--en:dd4919eb-->
**Proposição (desigualdade de Pinsker).** :cite:`Pinsker.1964,Csiszar.1967` *Para distribuições $P$ e $Q$ sobre um conjunto finito ou enumerável,*

<!--en:660dbf0f-->
**Demonstração.** *Passo 1: dois resultados.* Escreva $\textrm{Ber}(a)$ para uma moeda com probabilidade de cara $a$. Para $a \in [0, 1]$ e $b \in (0, 1)$, temos $D_{\textrm{KL}}(\textrm{Ber}(a)\|\textrm{Ber}(b)) = a \log\frac{a}{b} + (1-a) \log\frac{1-a}{1-b}$ e $\textrm{TV}(\textrm{Ber}(a), \textrm{Ber}(b)) = |a - b|$. Precisamos mostrar, portanto, que $\rho(a) = D_{\textrm{KL}}(\textrm{Ber}(a)\|\textrm{Ber}(b)) - 2(a - b)^2$ é não negativa. Fixe $b$. Claramente $\rho(b) = 0$, a primeira derivada $\rho'(a) = \log\frac{a}{b} - \log\frac{1-a}{1-b} - 4(a - b)$ também se anula em $a = b$ e, para $0 < a < 1$, a segunda derivada é

<!--en:b1a61d77-->
pois $a(1-a) \leq \tfrac{1}{4}$. Uma função convexa com valor e inclinação nulos em $a = b$ é não negativa em todo $(0, 1)$ e, por continuidade (com $0 \log 0 = 0$), também nas extremidades $a = 0$ e $a = 1$. Se $b$ for $0$ ou $1$, a divergência KL é infinita a menos que $a = b$, de modo que a desigualdade vale trivialmente.

<!--en:c929925d-->
*Passo 2: redução a dois resultados.* Seja $A^\star = \{p > q\}$ e defina $a = P(A^\star)$ e $b = Q(A^\star)$, de modo que $\textrm{TV}(P, Q) = a - b$. Agrupar o espaço fundindo todos os resultados dentro de $A^\star$ em uma única categoria e todos os resultados fora de $A^\star$ em outra só pode *diminuir* a KL. Isso decorre da desigualdade log-soma: para números não negativos $v_i$ e $w_i$,

<!--en:08b6b7ed-->
que por sua vez é apenas uma aplicação da desigualdade de Jensen a $t \mapsto t\log t$. Aplicá-la separadamente a $A^\star$ e ao seu complementar fornece

<!--en:a186e1e1-->
que se rearranja na :eqref:`eq_mdl-pinsker`. $\blacksquare$

<!--en:2e33030b-->
Em nosso par recorrente, a desigualdade de Pinsker lê-se $0.4 \leq \sqrt{0.396/2} = 0.445$, e podemos acompanhar o Passo 2 à mão. Fundir o segundo e o terceiro resultados reduz o par a duas moedas, $(0.6, 0.4)$ e $(0.2, 0.8)$. Sua distância TV permanece $0.4$, sua divergência KL cai de $0.396$ para $0.6 \log 3 + 0.4 \log \tfrac12 = 0.382$ nats, e o Passo 1 limita-a inferiormente por $2\,(0.4)^2 = 0.32$.

<!--en:9306d0fc-->
Para uma moeda de viés $0.6$ comparada a uma moeda honesta, a KL vale $0.6 \log 1.2 + 0.4 \log 0.8 = 0.0201$ nats, enquanto $2\,(0.1)^2 = 0.02$: para moedas quase idênticas, a desigualdade de Pinsker é praticamente justa. Crucialmente, porém, não há recíproca útil. Um modelo que atribui $q = 0$ a um único resultado raro tem KL infinita mesmo quando sua distância TV é minúscula. O limite também se torna vazio para distribuições bem separadas, já que a TV nunca ultrapassa $1$: duas gaussianas de variância unitária separadas por $50$ têm $\textrm{TV} \approx 1$, enquanto a :eqref:`eq_mdl-dd-gaussian-kl` fornece KL $= 50^2/2 = 1250$ nats.

<!--en:01d859ab-->
Quão justo é o limite de Pinsker em distribuições típicas, e será possível melhorar a constante $\tfrac12$? Para investigar a primeira pergunta, amostramos uniformemente no simplex $10{,}000$ pares aleatórios de distribuições sobre cinco resultados. Para a segunda, fazemos duas moedas aproximarem-se uma da outra em $a = b = \tfrac12$: ali o Passo 1 não perdeu nada em segunda ordem, de modo que a razão $\textrm{TV}/\sqrt{\textrm{KL}/2}$ deve subir até $1$.

<!--en:22062bea-->
Todos os pontos do gráfico de dispersão ficam abaixo da curva $\sqrt{\textrm{KL}/2}$. O par mediano situa-se perto de $0.8$ do limite, e o mais justo entre os $10{,}000$ pares aleatórios chega a poucos centésimos de $1$. Assim que $\textrm{KL} > 2$, a curva passa acima de $1$ e o limite torna-se vazio. Para moedas quase honestas, a razão sobe por $0.9899$, $0.9999$ e $0.999999$, confirmando que a constante $\tfrac{1}{2}$ não pode ser melhorada (Exercício :exref:`ex_mdl-divergences-distances-sharpness-pinsker-coins-biases`c). A demonstração original de Pinsker obtinha uma constante mais fraca; o fator ótimo $\tfrac{1}{2}$ deve-se a :citet:`Csiszar.1967` e, independentemente, a Kullback e Kemperman.

<!--en:092dab87-->
### Processamento de Dados

<!--en:b40cdb54-->
Pode um extrator de características, um quantizador ou qualquer outra etapa de pós-processamento tornar duas distribuições mais fáceis de distinguir? Na demonstração de Pinsker, fundir resultados só podia diminuir a KL, e a regra da cadeia da :numref:`subsec_mdl-kl-chain-rule` mostrou o mesmo ao descartar uma variável de um par. O mesmo princípio vale para toda f-divergência e toda forma de processamento. Um *canal* $\kappa(y \mid x)$ é qualquer regra, determinística ou aleatorizada, que transforma uma entrada $x$ em uma saída $y$. Passar $P$ pelo canal produz a distribuição de saída $(P\kappa)(y) = \sum_x \kappa(y \mid x)\, p(x)$, e passar $Q$ produz $Q\kappa$ de modo análogo.

<!--en:34c174eb-->
**Proposição (processamento de dados para f-divergências).** *Para qualquer canal $\kappa$, função convexa $f$ com $f(1) = 0$ e $P \ll Q$ em um conjunto finito ou enumerável,*

<!--en:d748665a-->
**Demonstração.** Como $\sum_y \kappa(y \mid x) = 1$, podemos expandir $D_f(P\|Q) = \sum_y \sum_x \kappa(y \mid x)\, q(x)\, f\big(p(x)/q(x)\big)$. Fixe uma saída $y$ com $(Q\kappa)(y) > 0$. Os pesos normalizados $\kappa(y \mid x)\, q(x) / (Q\kappa)(y)$ somam um sobre $x$, e a média das razões de densidades $p(x)/q(x)$ sob esses pesos resulta em $(P\kappa)(y)/(Q\kappa)(y)$. Aplicar a desigualdade de Jensen à soma interna limita-a inferiormente por $(Q\kappa)(y)\, f\big((P\kappa)(y)/(Q\kappa)(y)\big)$, que é justamente o $y$-ésimo termo de $D_f(P\kappa\|Q\kappa)$. Qualquer saída $y$ com $(Q\kappa)(y) = 0$ tem necessariamente $\kappa(y \mid x) = 0$ sempre que $q(x) > 0$, logo $(P\kappa)(y) = 0$ também, sem contribuir nada em nenhum dos lados. Somar sobre $y$ conclui a demonstração. $\blacksquare$

<!--en:05a11642-->
Qualquer que seja a função de divergência escolhida, processar os dados jamais pode tornar duas distribuições mais distinguíveis. Em aprendizado profundo, essa desigualdade costuma ser lida no sentido inverso: uma divergência medida sobre características aprendidas, saídas quantizadas ou qualquer outro resumo dos dados é sempre um limite inferior para a divergência entre as entradas brutas. Fundir resultados na demonstração de Pinsker corresponde simplesmente ao canal determinístico $x \mapsto \mathbf{1}(x \in A^\star)$. Em nosso par recorrente, ele reduziu a KL de $0.396$ para $0.382$ e reduz $\chi^2$ de $1.013$ para $0.16/0.2 + 0.16/0.8 = 1$. O caso particular da KL é também o motor por trás da desigualdade de processamento de dados para a informação mútua na :numref:`subsec_mdl-dpi`.

<!--en:32d6d2da-->
Uma transformação invertível funciona como um canal nos dois sentidos, forçando a igualdade na :eqref:`eq_mdl-f-div-dpi`: toda f-divergência é invariante por rerrotulação dos resultados ou reescalonamento dos eixos. Em contrapartida, as duas últimas linhas da :numref:`tab_mdl-point-mass-table` mudam quando reescalonamos o eixo. O que essas distâncias ganham em sensibilidade geométrica a $d$, abrem mão em invariância de escala.

<!--en:a8ffb947-->
## A Conjugada de Fenchel e o Limite do Crítico

<!--en:5fc56f42-->
Suponha que tenhamos uma rede generativa que produz amostras de uma distribuição $Q$, ao lado de um conjunto de dados com amostras da distribuição verdadeira $P$. Nenhuma das duas coleções de amostras dá acesso direto à razão de densidades $p(x)/q(x)$ exigida pela :eqref:`eq_mdl-f-div-def`. Ainda assim, conseguimos estimar $D_f$ apenas a partir de amostras? Acontece que podemos limitar inferiormente qualquer f-divergência usando apenas esperanças sob $P$ e $Q$, e esse limite inferior transforma qualquer divergência em um objetivo de treinamento adversarial.

<!--en:2be8bfb9-->
### Dedução do Limite

<!--en:a3980efa-->
A ferramenta central é a conjugada convexa da :numref:`subsec_mdl-convex-conjugate`. Para uma função convexa $f$, sua conjugada é definida por

<!--en:fbcd0ec7-->
de modo que $-f^*(t)$ é o intercepto vertical da reta tangente a $f$ com inclinação $t$ (:numref:`fig_mdl-f-gan-tangent-bound`). Para $f(u) = u \log u$, o supremo ocorre em $\log u + 1 = t$, fornecendo $f^*(t) = e^{t-1}$. Como uma função convexa permanece sempre acima de todas as suas retas tangentes, obtemos a desigualdade de Fenchel–Young:

<!--en:feb71d18-->
com igualdade sempre que $t$ coincide com a inclinação de $f$ em $u$, isto é, $t = f'(u)$.

<!--en:44641f2d-->
![Uma função de divergência convexa, aqui $f(u)=u\log u$, é a envoltória superior de suas retas tangentes. A tangente de inclinação $t$ tem intercepto vertical $-f^*(t)$, aqui $-e^{t-1}$. Manter uma única tangente fornece o limite inferior de Fenchel–Young, e tomar o supremo sobre as inclinações recupera $f(u)$. Aplicar essa desigualdade ponto a ponto à razão de densidades produz o limite do crítico.](../img/mdl-it-f-gan-tangent-bound.svg)

<!--en:12dea593-->
Aplique agora a :eqref:`eq_mdl-fenchel-young` *ponto a ponto dentro da divergência*, deixando a inclinação variar com $x$. Especificamente, escolha qualquer função $T(x)$, chamada de **crítico**, e substitua $u = p(x)/q(x)$ e $t = T(x)$.

<!--en:432775c7-->
**Proposição (limite do crítico).** *Seja $f$ convexa e diferenciável com $f(1) = 0$, seja $P \ll Q$ e seja $T$ qualquer crítico com $\mathbb{E}_P|T| < \infty$ e $\mathbb{E}_Q|f^*(T)| < \infty$. Então*

<!--en:f2057d1b-->
*Além disso, o supremo do lado direito sobre todos os críticos é igual a $D_f(P\|Q)$, sendo atingido por $T^\star(x) = f'\big(p(x)/q(x)\big)$ onde quer que $T^\star$ seja finito* :cite:`Nguyen.Wainwright.Jordan.2010,Nowozin.Cseke.Tomioka.2016`.

<!--en:95e83cc5-->
**Demonstração.** Multiplique a :eqref:`eq_mdl-fenchel-young` avaliada em $u = p(x)/q(x)$ e $t = T(x)$ por $q(x) \geq 0$:

<!--en:275c6a9f-->
Somar (ou integrar) sobre $x$ produz a :eqref:`eq_mdl-f-gan-bound`. Como Fenchel–Young vale com igualdade em $t = f'(u)$, escolher $T^\star(x) = f'(p(x)/q(x))$ transforma a desigualdade em igualdade em todo $x$ e, portanto, também em esperança. $\blacksquare$

<!--en:7684a090-->
Ambos os termos no lado direito da :eqref:`eq_mdl-f-gan-bound` são esperanças simples — de $T$ sobre os dados reais e de $f^*(T)$ sobre as amostras geradas —, sem exigir densidades explícitas. Podemos, portanto, parametrizar $T$ como uma rede neural e treiná-la em minilotes para maximizar o limite. Para a divergência KL, o limite escreve-se $D_{\textrm{KL}}(P\|Q) \geq \mathbb{E}_P[T] - \mathbb{E}_Q[e^{T - 1}]$ para todo crítico $T$. A **f-GAN** de :citet:`Nowozin.Cseke.Tomioka.2016` (razão pela qual a :eqref:`eq_mdl-f-gan-bound` também é chamada de limite da f-GAN) transforma essa forma variacional em um jogo de dois jogadores: o crítico maximiza o limite para acompanhar a divergência, enquanto o gerador que produz $Q$ o minimiza. A :numref:`sec_gan_objectives` implementa e treina pares desse tipo.

<!--en:0bcb2e8f-->
### A GAN Original

<!--en:b0362136-->
A GAN original de :citet:`Goodfellow.Pouget-Abadie.Mirza.ea.2014` emerge diretamente desse arcabouço quando escolhemos $f(u) = u\log u - (u+1)\log(u+1)$. Sua conjugada convexa é $f^*(t) = -\log(1 - e^t)$ para $t < 0$. Se escrevermos o crítico como o logaritmo de um discriminador $D(x) \in (0, 1)$, definindo $T = \log D$, o limite do crítico transforma-se no conhecido jogo de entropia cruzada binária:

<!--en:1812c35f-->
O crítico ótimo $T^\star = f'(p/q) = \log\big(p/(p+q)\big)$ corresponde ao discriminador ótimo de Bayes $D^\star = p/(p + q)$. Comparando com a função da divergência de Jensen–Shannon $f_{\textrm{JS}}$ na :numref:`tab_mdl-f-div-generators`, obtemos $f(u) = 2 f_{\textrm{JS}}(u) - (u - 1)\log 2 - \log 4$: o dobro da função de Jensen–Shannon, mais um termo linear em $u - 1$ (que não altera nenhuma divergência) e a constante $f(1) = -\log 4$ (que apenas desloca o valor). Em $D^\star$, o jogo minimax atinge portanto $2\,\textrm{JS}(P, Q) - \log 4$, que em nosso par recorrente vale $2(0.0911) - 1.386 = -1.204$.

<!--en:a7be20cc-->
### Limitações do Limite

<!--en:70bec6aa-->
Na prática, o limite do crítico esbarra em duas limitações, e podemos medir a primeira diretamente. Como o limite só é justo em $T^\star$, um crítico subtreinado informa um valor menor do que a divergência verdadeira. Observemos como um crítico fecha essa diferença ao longo do treinamento.

<!--en:5211c233-->
Em nosso par discreto recorrente, esperanças são somas simples e um crítico é apenas um vetor de três números, um por resultado. Tome a divergência $\chi^2$, com $f(u) = (u-1)^2$, conjugada $f^*(t) = t + t^2/4$ e crítico ótimo $T^\star = 2(p/q - 1)$. (Aqui a conjugada toma o supremo sobre todo $u$ real; o Exercício :exref:`ex_mdl-divergences-distances-derive-convex-conjugate`a a deduz e verifica que nada se perde em $T^\star$.) Partindo de $T = 0$, em que o limite vale $0$, executamos subida de gradiente com passo $1$ sobre o limite, cuja derivada em relação a $T(x)$ é $p(x) - q(x)\,\big(1 + T(x)/2\big)$. Pela proposição, a subida deve aproximar-se por baixo de $\chi^2(P\|Q) = 1.0133$. Como verificação adicional, a linha final avalia também um crítico excessivamente confiante $2T^\star$, que aponta na direção certa mas exagera por um fator dois.

<!--en:c1300424-->
Após cinco passos, o crítico certifica $0.70$ de $1.01$ (cerca de $70\%$ da divergência verdadeira); após dez passos chega a $90\%$ e, após vinte passos, a $99\%$. Em nenhum momento o limite ultrapassa o valor verdadeiro. Mesmo o crítico exagerado $2T^\star$ reporta zero, não se saindo melhor do que um crítico sem treinamento. Com esperanças exatas, qualquer estimativa adversarial de divergência subestima o valor real, e o próprio número nunca revela quanto está faltando. Quando as esperanças são substituídas por médias em amostras finitas, a expressão permanece um limite inferior válido (em esperança) apenas em amostras novas que não foram usadas para treinar o crítico.

<!--en:1edf7ce9-->
A atualização por gradiente revela também onde se esconde a divergência faltante. Como $T(x)$ avança a uma taxa proporcional a $q(x)$, o crítico aprende mais devagar justamente onde as amostras do modelo são mais raras. Em nosso par recorrente, isso ocorre no primeiro resultado, onde a razão de densidades é máxima e onde vive a maior parte da divergência (Exercício :exref:`ex_mdl-divergences-distances-derive-convex-conjugate`b).

<!--en:bf99148e-->
A segunda limitação leva-nos de volta aos suportes disjuntos, vistos agora sob a ótica do crítico. Estendendo formalmente $T^\star = f'(p/q)$ para além da hipótese $P \ll Q$, a razão vale $\infty$ no suporte dos dados e $0$ no suporte do modelo, de modo que $T^\star$ assume o valor constante $f'(\infty)$ em um e $f'(0)$ no outro. Como o gerador atualiza seus parâmetros usando o gradiente do crítico avaliado em suas próprias amostras, um crítico localmente constante ali fornece gradiente nulo. O gerador não recebe sinal algum indicando para que lado se mover.

<!--en:9880b201-->
Ambas as limitações brotam da mesma raiz: a razão de densidades $p/q$. Amostras finitas nunca nos entregam $p/q$ diretamente e, sempre que os suportes se separam, a razão colapsa para $0$ ou $\infty$ e apaga todo vestígio da distância entre as distribuições. Na :numref:`sec_mdl-test-functions-transport`, passamos a comparações que não dependem de razões de densidades.

<!--en:30ac03ff-->
## Resumo

<!--en:84115fb8-->
A divergência KL é um membro de uma ampla família: uma f-divergência calcula a média sob $Q$ de uma função convexa da razão de densidades $p/q$. A desigualdade de Jensen garante a não negatividade de todos os membros, todos os membros suaves concordam a menos de sua curvatura $f''(1)$ quando $P$ e $Q$ estão próximas, e nenhum pós-processamento dos dados pode aumentar qualquer f-divergência. Escolher a direção da KL é uma decisão de modelagem: a KL direta (máxima verossimilhança) estica-se para cobrir todos os modos, ao passo que a KL reversa (inferência variacional) pode fixar-se em apenas um. Operacionalmente, o melhor teste de amostra única para distinguir $P$ de $Q$ acerta com probabilidade $\tfrac12(1 + \textrm{TV})$, e a desigualdade de Pinsker limita a TV por $\sqrt{D_{\textrm{KL}}/2}$. Usando a conjugada convexa, qualquer crítico limita inferiormente $D_f$ apenas por meio de esperanças sob $P$ e $Q$, mecanismo pelo qual o treinamento adversarial estima divergências a partir de amostras. Ainda assim, todos os membros compartilham o mesmo ponto cego da razão de densidades: em suportes disjuntos, $D_f$ congela na constante $f(0) + f'(\infty)$, independentemente de quão próximos ou distantes estejam os suportes.

<!--en:2294243a-->
## Exercícios

<!--en:27ef4aef-->
1. **Funções de divergência e ordem dos argumentos.** Cada linha da :numref:`tab_mdl-f-div-generators` corresponde a uma escolha de $f$ no modelo geral da :eqref:`eq_mdl-f-div-def`.
    1. Para uma função de divergência $f$, defina $f^\diamond(u) = u\, f(1/u)$. Mostre que $f^\diamond$ é convexa com $f^\diamond(1) = 0$ e que $D_f(Q\|P) = D_{f^\diamond}(P\|Q)$. Calcule $f^\diamond$ para a função da KL $u \log u$ e para a função de $\chi^2$, $(u - 1)^2$, escrevendo a divergência definida pela segunda como um somatório sobre $x$.
    1. Somar $c\,(u - 1)$ a $f$ não altera a divergência. Mostre que $D_f$ é simétrica sempre que $f^\diamond(u) = f(u) + c\,(u - 1)$ para alguma constante $c$. Verifique essa condição para as linhas assinaladas como simétricas na :numref:`tab_mdl-f-div-generators` e mostre que $D_{f_\alpha}(Q\|P) = D_{f_{1-\alpha}}(P\|Q)$ para a função da :eqref:`eq_mdl-alpha-generator`. Use essa identidade para confirmar a entrada da linha da $\alpha$-divergência na coluna “Simétrica?”.
    1. Expanda a :eqref:`eq_mdl-js-def` em termos da razão $u = p/q$ e recupere a função de Jensen–Shannon da :numref:`tab_mdl-f-div-generators`.
    1. *Divergência de Rényi.* Para $\alpha > 0$, $\alpha \neq 1$, defina $D_\alpha(P\|Q) = \frac{1}{\alpha - 1} \log \sum_x p(x)^\alpha\,
       q(x)^{1-\alpha}$ :cite:`Renyi.1961`. Mostre que $\sum_x p^\alpha q^{1-\alpha} = 1 + \alpha(\alpha - 1)\,
       D_{f_\alpha}(P\|Q)$ e que $D_\alpha$ é uma função crescente de $D_{f_\alpha}$. Deduza que $D_\alpha \geq 0$ e que $D_\alpha$ satisfaz a desigualdade de processamento de dados da :eqref:`eq_mdl-f-div-dpi`. Encontre $\lim_{\alpha \to 0} D_\alpha(P\|Q)$ e explique por que esse limite vale $0$ sempre que $p$ e $q$ são positivas nos mesmos resultados. Por que a família de Rényi, portanto, *não* alcança a KL reversa quando $\alpha \to 0$, enquanto $D_{f_\alpha}$ alcança?
   :exlabel:`ex_mdl-divergences-distances-recover-kl-reverse-kl`

<!--en:92bd821f-->
1. **Métricas entre as divergências.** A última coluna da :numref:`tab_mdl-f-div-generators` registra quais divergências são métricas.
    1. Demonstre a desigualdade triangular para a TV a partir de sua forma como metade da norma $\ell_1$.
    1. Mostre que a distância de Hellinger $d_{\mathrm{H}} = \sqrt{d_{\mathrm{H}}^2}$ é a distância euclidiana entre os vetores $\big(\sqrt{p(x)}\big)_x$ e $\big(\sqrt{q(x)}\big)_x$, concluindo que $d_{\mathrm{H}}$ é uma métrica. Encontre três distribuições sobre dois resultados para as quais tanto $d_{\mathrm{H}}^2$ quanto JS violam a desigualdade triangular.
   :exlabel:`ex_mdl-divergences-distances-prove-that-total-variation`

<!--en:495d33d7-->
1. **Custo de descartar um modo.** Um modelo $Q$ perde parte de uma distribuição de dados $P$.
    1. Seja $P = (1 - w)\, Q + w R$ com $0 < w < 1$, em que $R$ é uma distribuição concentrada em um conjunto ao qual $Q$ atribui probabilidade zero. Calcule $D_{\textrm{KL}}(P\|Q)$, $D_{\textrm{KL}}(Q\|P)$, $\textrm{TV}(P, Q)$ e $d_{\mathrm{H}}^2(P, Q)$ em função de $w$. Qual direção da KL penaliza a massa perdida? Como se comportam as divergências finitas quando $w \to 0$?
    1. Seja agora $P = w_1 \mathcal{N}(m_1, s^2) + w_2 \mathcal{N}(m_2, s^2)$ com separação $\Delta = |m_2 - m_1|$, e suponha que o modelo $Q = \mathcal{N}(m_1, s^2)$ retenha apenas a primeira componente. Mostre que $D_{\textrm{KL}}(Q\|P) \leq \log(1/w_1)$ para todo $\Delta$, com igualdade no limite $\Delta \to \infty$, e relacione esse limite ao item (a). Use o limite para explicar os dois valores de KL reversa, $0.356$ e $1.202$ nats, impressos no ajuste de uma gaussiana à mistura.
    1. Suponha que as componentes estejam bem separadas, de modo que quase todo $x$ tenha densidade não desprezível sob no máximo uma delas. Mostre que $D_{\textrm{KL}}(P\|Q) \approx w_2 \Delta^2 / (2 s^2)
       + w_1 \log w_1 + w_2 \log w_2$. Avalie essa aproximação para a mistura daquele experimento e confira-a com `kl(log_p(x), log_q(x, [-2.0, np.log(0.6)]), x)`. O experimento imprime dois valores na coluna da KL direta para comparação: $5.981$ nats no ajuste por KL reversa, cujos parâmetros $(-1.998, 0.603)$ não são exatamente $(-2, 0.6)$, e $0.558$ nats no ajuste direto.
   :exlabel:`ex_mdl-divergences-distances-mode-dropping`

<!--en:32ff2231-->
1. **Regime quadrático local.** A proposição da :eqref:`eq_mdl-f-div-local` limita a diferença entre $D_f$ e $\tfrac12 f''(1)\, \chi^2$.
    1. O Exercício :exref:`ex_mdl-information-theory-gaussian-kl`b da :numref:`sec_mdl-information_theory` determina a ordem em que as duas direções da divergência KL gaussiana diferem pela primeira vez. Qual propriedade das funções da KL direta e da KL reversa explica essa ordem? Leve a expansão de Taylor da demonstração um termo adiante e mostre que a razão impressa pelo experimento quadrático local vale $1 + c\, t\, f'''(1)/f''(1) + O(t^2)$ com $c = \mathbb{E}_Q[(u - 1)^3] / \big(3 \chi^2(P\|Q)\big)$, cerca de $0.49$ para o par recorrente. Calcule $f'''(1)/f''(1)$ para as quatro funções. Por que a diferença relativa da KL reversa em $t = 0.01$ é o dobro daquela da KL direta, e por que Hellinger ao quadrado e JS imprimem o mesmo valor ali?
    1. A função da variação total $\tfrac{1}{2}|u - 1|$ não possui segunda derivada em $1$. Seja $P_t = Q + t\,(P - Q)$ para $t \in (0, 1]$. Como escalam $\textrm{TV}(P_t, Q)$ e $\chi^2(P_t\|Q)$ com $t$? Explique a partir disso por que a desigualdade de Pinsker na :eqref:`eq_mdl-pinsker` limita a TV pela raiz quadrada da KL e não por um múltiplo da KL.
    1. Sejam $P$ e $Q$ moedas com probabilidades de cara $b$ e $b + \delta$. Use a proposição para mostrar que $D_{\textrm{KL}}(P\|Q) = \delta^2 / \big(2 b (1 - b)\big) + O(\delta^3)$. O Exercício :exref:`ex_mdl-information-theory-two-part-coin`a da :numref:`sec_mdl-coding-compression` obtém a mesma expansão diretamente da divergência KL de Bernoulli. O fator $1/\big(b(1-b)\big)$ é a informação de Fisher da moeda (:numref:`sec_mdl-maximum_likelihood`). Encontre o limite de $\textrm{TV}/\sqrt{D_{\textrm{KL}}/2}$ quando $\delta \to 0$ e os valores de $b$ para os quais a desigualdade de Pinsker é justa nesse limite. O experimento das moedas que segue a desigualdade de Pinsker toma $b = \tfrac{1}{2}$ e imprime uma razão de $0.999999$ em $\delta = 10^{-3}$. Por que a razão aproxima-se de $1$ à taxa $\delta^2$ e não $\delta$?
   :exlabel:`ex_mdl-divergences-distances-sharpness-pinsker-coins-biases`

<!--en:16f7f244-->
1. **Limites de Hellinger e testes de hipóteses.** ● A desigualdade de Pinsker torna-se vazia assim que $D_{\textrm{KL}} > 2$. Seja $\textrm{BC}(P, Q) = \sum_x \sqrt{p(x) q(x)} = 1 - \tfrac{1}{2} d_{\mathrm{H}}^2(P, Q)$ o coeficiente de Bhattacharyya.
    1. Demonstre que $\tfrac{1}{2} d_{\mathrm{H}}^2(P, Q) \leq \textrm{TV}(P, Q)$, usando $|p - q| = |\sqrt{p} - \sqrt{q}|\,(\sqrt{p} + \sqrt{q})$.
    1. Demonstre que $\textrm{TV}(P, Q) \leq d_{\mathrm{H}}(P, Q) \sqrt{1 - \tfrac{1}{4} d_{\mathrm{H}}^2(P, Q)}$ usando a desigualdade de Cauchy–Schwarz da :numref:`sec_mdl-geometry-linear-algebraic-ops`, e reescreva o limite como $\textrm{TV}^2 \leq 1 - \textrm{BC}^2$.
    1. Use a desigualdade de Jensen para mostrar que $\textrm{BC}(P, Q) \geq e^{-D_{\textrm{KL}}(P\|Q)/2}$ e deduza a desigualdade de Bretagnolle–Huber $\textrm{TV}(P, Q) \leq \sqrt{1 - e^{-D_{\textrm{KL}}(P\|Q)}}$ :cite:`Bretagnolle.Huber.1978,Canonne.2022`. Para quais valores de $D_{\textrm{KL}}$ ela é mais justa do que a :eqref:`eq_mdl-pinsker`?
    1. Um teste observa $n$ amostras independentes, todas vindas de $P$ ou todas vindas de $Q$, cada caso com probabilidade $\tfrac{1}{2}$. Use (c) e a aditividade da KL sobre amostras independentes da :numref:`subsec_mdl-kl-chain-rule` para mostrar que todo teste erra com probabilidade de pelo menos $\tfrac{1}{4} e^{-n D_{\textrm{KL}}(P\|Q)}$. De quantas amostras precisa um teste para atingir probabilidade de erro de no máximo $\eta$? Por que a desigualdade de Pinsker não consegue fornecer um limite desse tipo?
   :exlabel:`ex_mdl-divergences-distances-hellinger-bretagnolle-huber`

<!--en:984b47c7-->
1. **Conjugadas e críticos.** O limite do crítico da :eqref:`eq_mdl-f-gan-bound` utiliza a conjugada $f^*$ da função de divergência.
    1. Deduza a conjugada $f^*(t) = t + t^2/4$ da função de $\chi^2$, $f(u) = (u - 1)^2$, tomando o supremo sobre $u \in \mathbb{R}$, bem como seu crítico ótimo $T^\star = 2(p/q - 1)$. Refaça o cálculo sobre o domínio da função $u \in (0, \infty)$ e mostre que o supremo vale $t + t^2/4$ para $t \geq -2$ e $-1$ para $t \leq -2$.
    1. Use a conjugada sobre $\mathbb{R}$. Mostre que, para todo crítico $T$, a diferença entre $\chi^2(P\|Q)$ e o limite é igual a $\tfrac{1}{4} \mathbb{E}_Q\big[(T - T^\star)^2\big]$. Deduza que um crítico reescalonado $T = c\,T^\star$ certifica $\chi^2(P\|Q)\,(2c - c^2)$, explicando o valor impresso pelo experimento para $2T^\star$. Mostre que um passo de subida do experimento multiplica $T(x) - T^\star(x)$ por $1 - q(x)/2$. Qual resultado do par recorrente responde pela maior parte da diferença após dez passos, e por quê? Para quais tamanhos de passo a subida converge?
    1. Calcule a conjugada da função de variação total $f(u) = \tfrac{1}{2}|u - 1|$ sobre $u \in (0, \infty)$. Mostre que críticos com valores em $[-\tfrac{1}{2}, \tfrac{1}{2}]$ bastam para maximizar o limite e conclua que $\textrm{TV}(P, Q) = \sup_g \big(\mathbb{E}_P[g] - \mathbb{E}_Q[g]\big)$ sobre todas as funções $g$ com $|g| \leq \tfrac{1}{2}$, um supremo do mesmo tipo estudado na :numref:`sec_mdl-ipm-mmd`. Qual função $g$ atinge esse supremo?
   :exlabel:`ex_mdl-divergences-distances-derive-convex-conjugate`

<!--en:4d617747-->
[Discussões](https://d2l.discourse.group/t/36835)

<!--en:6ca3bb72-->
f-Divergências e Duais Variacionais<br>**razões de densidades · KL direta vs. reversa · variação total · desigualdade de Pinsker · dualidade de Fenchel · f-GAN**

<!--en:de78093a-->
::: {.slide title="Por Que Suportes Disjuntos Quebram Perdas por Razão de Densidades"}

<!--en:874e7af4-->
[Motivação: O Diagnóstico das Massas Pontuais]{.kicker}

<!--en:66714233-->
Compare duas massas pontuais $P = \delta_0$ e $Q = \delta_d$ separadas por uma distância $d > 0$:

<!--en:1ff9c940-->
- **$f$-divergências congeladas ($u = p/q$):** para todo $d > 0$, valem $D_{\textrm{KL}} = \infty$, $\textrm{JS} = \log 2 \approx 0.693$ e $\textrm{TV} = 1.000$, fornecendo **gradiente nulo** para puxar $Q$ em direção a $P$.

<!--en:156175fd-->
- **Métricas sensíveis à geometria:** $\textrm{MMD}^2 = 2(1 - e^{-d^2/(2\ell^2)})$ com kernel RBF fornece gradientes locais, e Wasserstein $W_1(\delta_0, \delta_d) = |d|$ fornece gradiente unitário $\pm 1$ em todas as distâncias.

<!--en:1afc5b3a-->
::: {.slide title="Conferindo o Diagnóstico das Massas Pontuais em Código"}

<!--en:def310aa-->
[Cinco Comparações em Átomos Disjuntos]{.kicker}

<!--en:674cc3ca-->
Representar $\delta_0$ e $\delta_d$ como os vetores de probabilidade $(1, 0)$ e $(0, 1)$ nos átomos $\{0, d\}$ reproduz diretamente a tabela:

<!--en:11386146-->
- Esta seção estuda a família baseada em razões de densidades (**$f$-divergências**) para responder a três perguntas: (1) como as divergências KL direta e reversa diferem em modelos mal especificados, (2) o que a variação total e a desigualdade de Pinsker garantem para detectores estatísticos e (3) como a dualidade convexa estima qualquer $D_f$ a partir de amostras por meio de uma rede crítica.

<!--en:c537fa59-->
::: {.slide title="Divergências Versus Métricas de Probabilidade Verdadeiras"}

<!--en:ae07c4b9-->
[Fundamentos Matemáticos]{.kicker}

<!--en:5a717e83-->
- **Axiomas de divergência:** $D(P, Q) \ge 0$ e $D(P, Q) = 0 \iff P = Q$.

<!--en:63dc5846-->
- **Axiomas de métrica verdadeira:** exigem também simetria $D(P, Q) = D(Q, P)$ e desigualdade triangular $D(P, R) \le D(P, Q) + D(Q, R)$ (satisfeitas por TV, $d_{\mathrm{H}}$, $\sqrt{\textrm{JS}}$, MMD e $W_1, W_2$).

<!--en:6b2741b1-->
- **Por que a KL não é uma métrica:** é assimétrica ($0.318 \neq 0.807$ em $\mathcal{N}(0,1)$ vs. $\mathcal{N}(0,4)$) e comporta-se como uma distância *ao quadrado* $\tfrac12(\mu_1 - \mu_2)^2$, violando a desigualdade triangular ($2 > \tfrac12 + \tfrac12$).

<!--en:52cdf097-->
::: {.slide title="O Modelo Geral de f-Divergência e a Não Negatividade"}

<!--en:ff368488-->
[Unificando Divergências por Razão de Densidades]{.kicker}

<!--en:de2eafc9-->
Reescrever a divergência KL como $\mathbb{E}_{x \sim Q}[u(x)\log u(x)]$, em que $u(x) = p(x)/q(x)$ é a razão de densidades, revela um modelo geral: substitua $u \log u$ por qualquer função convexa $f : (0, \infty) \to \mathbb{R}$ satisfazendo $f(1) = 0$ (supondo $P \ll Q$):

<!--en:64cc3cae-->
- **Demonstração de uma linha da não negatividade (desigualdade de Jensen):** como a razão de densidades tem média $1$ sob $Q$ ($\mathbb{E}_Q[u] = \sum_x q(x)\frac{p(x)}{q(x)} = \sum_x p(x) = 1$), a convexidade de $f$ fornece de imediato:
  $$D_f(P \| Q) = \mathbb{E}_Q[f(u)] \ge f(\mathbb{E}_Q[u]) = f(1) = 0$$

<!--en:85d021bd-->
- **Positividade estrita e invariância afim:** se $f$ for estritamente convexa em $u = 1$ ($f(u) > c(u-1)$ para todo $u \neq 1$), então $D_f(P \| Q) = 0 \iff u(x) = 1$ em toda parte ($P = Q$). Além disso, somar $c(u - 1)$ a $f(u)$ não altera nenhuma divergência, pois $\mathbb{E}_Q[c(u - 1)] = 0$.

<!--en:21402485-->
::: {.slide title="Funções de Divergência Comuns e Suas Propriedades"}

<!--en:27cec8d8-->
[O Catálogo das f-Divergências]{.kicker}

<!--en:83882999-->
- **Funções assimétricas:** a KL direta ($u\log u$, $f''(1)=1$), KL reversa ($-\log u$, $f''(1)=1$) e $\chi^2$ de Pearson ($(u-1)^2$, $f''(1)=2$).

<!--en:359a5925-->
- **Funções simétricas e métricas:** hellinger ao quadrado ($(\sqrt{u}-1)^2$, $f''(1)=1/2$), Jensen–Shannon ($f''(1)=1/4$, $\sqrt{\textrm{JS}} \le \sqrt{\log 2}$) e variação total ($\tfrac12|u-1|$, quina em V em $u=1$).

<!--en:3f9b0b7f-->
::: {.slide title="Geometria das Funções de Divergência Perto de u = 1"}

<!--en:5bbf20c8-->
[Comparando Formas de Penalidade]{.kicker}

<!--en:a6633afd-->
Deslocar cada função suave por $f'(1)(u - 1)$ para que todas as curvas toquem zero tangencialmente em $u = 1$ mostra como elas concordam localmente mas divergem nas caudas:

<!--en:e991c21f-->
- **Perto de $u = 1$ (concordância local):** toda curva suave é uma parábola $\tfrac12 f''(1)(u - 1)^2$, enquanto a variação total apresenta uma quina em forma de V.

<!--en:b0be3128-->
- **Quando $u \to 0$ ($p \ll q$, o modelo põe massa em regiões vazias):** a KL reversa ($-\log u$) explode para $+\infty$, penalizando fortemente modos espúrios do modelo.

<!--en:e81cf494-->
- **Quando $u \to \infty$ ($p \gg q$, o modelo perde dados):** a KL direta ($u \log u$) e $\chi^2$ ($(u-1)^2$) crescem superlinearmente, enquanto TV e JS crescem apenas linearmente.

<!--en:6c3c1492-->
::: {.slide title="Regras de Fronteira: Por Que Suportes Disjuntos Congelam D_f"}

<!--en:4b3708f9-->
[Medidas Singulares e Suportes Disjuntos]{.kicker}

<!--en:42e35a08-->
O que acontece com $D_f(P \| Q)$ quando $P$ e $Q$ colocam massa em regiões onde a outra se anula?

<!--en:a121db39-->
- **Limites de fronteira em $p = 0$ e $q = 0$:**
  - Onde $p(x) = 0 < q(x)$ ($u = 0$), a contribuição é $q(x)\,f(0)$ com $f(0) = \lim_{u \downarrow 0} f(u)$.
  - Onde $q(x) = 0 < p(x)$ ($u \to \infty$), tomar $\lim_{q \downarrow 0} q\,f(p/q) = p \lim_{t \to \infty} f(t)/t$ fornece $p(x)\,f'(\infty)$, em que $f'(\infty) = \lim_{t \to \infty} f(t)/t$.

<!--en:c13c8c08-->
- **Constante universal em massas pontuais disjuntas ($d \neq 0$):** em $x = 0$ ($p=1, q=0$) e $x = d$ ($p=0, q=1$):
  $$D_f(\delta_0 \| \delta_d) = f(0) + f'(\infty) \quad \text{for every } d \neq 0$$
  - **KL direta ($u\log u$):** $f(0) = 0$, $f'(\infty) = \infty$ $\implies$ $D_{\textrm{KL}}(\delta_0 \| \delta_d) = \infty$.
  - **Jensen–Shannon:** $f(0) = \tfrac12\log 2$, $f'(\infty) = \tfrac12\log 2$ $\implies$ $\textrm{JS}(\delta_0, \delta_d) = \log 2$.
  - **Variação total ($\tfrac12|u-1|$):** $f(0) = \tfrac12$, $f'(\infty) = \tfrac12$ $\implies$ $\textrm{TV}(\delta_0, \delta_d) = 1$.

<!--en:8bc73778-->
::: {.slide title="Avaliando Seis f-Divergências no Par Recorrente"}

<!--en:5dba7865-->
[Comparação Numérica]{.kicker}

<!--en:6d2b2ecb-->
Em $P = (0.6, 0.3, 0.1)$ e $Q = (0.2, 0.5, 0.3)$, as seis divergências abrangem uma ordem de grandeza ($0.091$ a $1.013$), mas reescalonar por $2/f''(1)$ faz $2\,\textrm{KL} = 0.79$, $4\,d_{\mathrm{H}}^2 = 0.74$ e $8\,\textrm{JS} = 0.73$ quase coincidirem:

<!--en:de0b39ff-->
::: {.slide title="Teorema da Forma Quadrática Local: Todas as D_f Suaves Concordam"}

<!--en:4e7b57e6-->
[Expansão de Taylor de Segunda Ordem]{.kicker}

<!--en:75673fae-->
Expandir $f(u)$ em torno de $u = 1$ e tomar $\mathbb{E}_Q$ aniquila o termo de primeira ordem $f'(1)\mathbb{E}_Q[u - 1] = 0$:

<!--en:6eab6dd2-->
- **Geometria local universal:** perto de $P = Q$, vale $2\,\textrm{KL} \approx 4\,d_{\mathrm{H}}^2 \approx 8\,\textrm{JS} \approx \chi^2$.

<!--en:ced83017-->
- **Métrica de informação de Fisher:** para $q_{\boldsymbol{\theta}+\mathbf{h}}$ vs. $q_{\boldsymbol{\theta}}$, vale $D_f(q_{\boldsymbol{\theta}+\mathbf{h}} \| q_{\boldsymbol{\theta}}) \approx \tfrac12 f''(1)\mathbf{h}^\top\mathbf{I}(\boldsymbol{\theta})\mathbf{h}$.

<!--en:e1a13ee1-->
::: {.slide title="Verificando a Convergência Quadrática Local em Código"}

<!--en:85e7b08c-->
[Concordância Assintótica]{.kicker}

<!--en:ed728bed-->
Deslizar $P_t = Q + t(P - Q)$ em direção a $Q$ escalona $r = 2t$; quando $t$ cai dez vezes de $0.1$ para $0.01$, a diferença relativa entre $D_f(P_t \| Q)$ e $\tfrac12 f''(1)\chi^2(P_t \| Q)$ cai dez vezes, ficando $< 1\%$:

<!--en:bfded807-->
::: {.slide title="KL Direta vs. Reversa: Cobertura vs. Busca de Modos"}

<!--en:82c756dd-->
[Assimetria como Escolha de Modelagem]{.kicker}

<!--en:b2b9ebe5-->
- **KL direta $D_{\textrm{KL}}(P \| Q_{\boldsymbol{\theta}})$ (evita zeros / cobre modos):** explode quando $q_{\boldsymbol{\theta}}(x) \to 0$ nos dados ($f'(\infty) = \infty$), esticando-se sobre todos os modos de $P$ (máxima verossimilhança).

<!--en:3e98d833-->
- **KL reversa $D_{\textrm{KL}}(Q_{\boldsymbol{\theta}} \| P)$ (força zeros / busca modos):** explode quando $p(x) \to 0$ nas amostras do modelo ($f(0) = \infty$), concentrando-se em um único modo de $P$ ao custo $-\log w_k$ (inferência variacional, RLHF).

<!--en:09a0577a-->
::: {.slide title="Ajustando uma Única Gaussiana a uma Mistura Bimodal"}

<!--en:c42c4b1c-->
[Comportamento sob Má Especificação]{.kicker}

<!--en:30d8b99c-->
Considere ajustar $Q_{\boldsymbol{\theta}} = \mathcal{N}(\mu, \sigma^2)$ à mistura bimodal assimétrica $P = 0.7\,\mathcal{N}(-2, 0.6^2) + 0.3\,\mathcal{N}(2, 0.6^2)$:

<!--en:3132f1ec-->
- **Ajuste exato sob KL direta (casamento de momentos):** minimizar $D_{\textrm{KL}}(P \| \mathcal{N}(\mu, \sigma^2))$ iguala a média e a variância de $P$:
  $$\mu^* = 0.7(-2) + 0.3(2) = -0.800, \qquad (\sigma^*)^2 = 0.6^2 + 0.7(0.3)(-2 - 2)^2 = 3.72 \implies \sigma^* = 1.929$$

<!--en:dd8619d7-->
- **Mínimos locais sob KL reversa (descarte de modos):** se $Q_{\boldsymbol{\theta}}$ coincide com uma única componente $\mathcal{N}(\mu_k, 0.6^2)$ de peso $w_k$, então $p(x) \approx w_k q_{\boldsymbol{\theta}}(x)$ ao longo desse modo, de modo que:
  $$D_{\textrm{KL}}(Q_{\boldsymbol{\theta}} \| P) \approx \mathbb{E}_{Q_{\boldsymbol{\theta}}}\!\left[\log\frac{q_{\boldsymbol{\theta}}(x)}{w_k q_{\boldsymbol{\theta}}(x)}\right] = \log\frac{1}{w_k}$$
  - Concentrar-se no modo de $70\%$ ($\mu \approx -2, \sigma \approx 0.6$) custa $\ln(1/0.7) \approx 0.357\text{ nats}$; concentrar-se no modo de $30\%$ ($\mu \approx +2$) custa $\ln(1/0.3) \approx 1.204\text{ nats}$.

<!--en:72e32557-->
::: {.slide title="Visualizando Ajustes de Cobertura e de Busca de Modos"}

<!--en:d03a91fc-->
[Demonstração de Otimização Numérica]{.kicker}

<!--en:cddb9623-->
Observe como a KL reversa subestima o desvio padrão do alvo em $>3\times$ ($\sigma = 0.603$ vs. $1.929$) e converge para o modo mais próximo da inicialização:

<!--en:f562d955-->
::: {.slide title="Variação Total e Testes Ótimos de Amostra Única"}

<!--en:5ea1228d-->
[Significado Operacional da TV]{.kicker}

<!--en:4a226d0e-->
O que uma distância de variação total $\textrm{TV}(P, Q) = 0.4$ garante concretamente?

<!--en:35fe36e8-->
- **Discrepância de eventos no pior caso:**
  $$\textrm{TV}(P, Q) = \frac{1}{2}\sum_x |p(x) - q(x)| = \sup_{A} |P(A) - Q(A)|$$

<!--en:affdb15d-->
- **Evento separador ótimo:** o supremo é atingido por $A^\star = \{x : p(x) > q(x)\}$, pois os lóbulos positivo e negativo de $p - q$ têm áreas iguais.

<!--en:83297bbe-->
- **Teto em testes de hipóteses:** dado um único sorteio igualmente provável de $P$ ou $Q$, *qualquer* detector (discriminador de GAN ou detector de texto de IA) acerta com probabilidade máxima $\tfrac12(1 + \textrm{TV}(P, Q))$.

<!--en:b5378fe9-->
::: {.slide title="Desigualdade de Pinsker: Limitando TV via KL"}

<!--en:996426ba-->
[Demonstração em Dois Passos via Log-Soma]{.kicker}

<!--en:7c094f5d-->
A **desigualdade de Pinsker** limita a maior mudança de probabilidade de eventos por meio da divergência em log-probabilidade:

<!--en:c70cf2da-->
- **Passo 1 (agrupar em $A^\star = \{p > q\}$):** com $a = P(A^\star), b = Q(A^\star)$ ($a - b = \textrm{TV}$), o processamento de dados fornece $D_{\textrm{KL}}(P \| Q) \ge D_{\textrm{KL}}(\textrm{Ber}(a) \| \textrm{Ber}(b))$.

<!--en:a5d8f31b-->
- **Passo 2 (curvatura de Bernoulli $\ge 4$):** $\frac{d^2}{da^2}D_{\textrm{KL}}(\textrm{Ber}(a)\|\textrm{Ber}(b)) = \frac{1}{a(1-a)} \ge 4 \implies D_{\textrm{KL}} \ge 2(a - b)^2$.

<!--en:398ee9f9-->
::: {.slide title="Justeza e Limites da Desigualdade de Pinsker"}

<!--en:7213e337-->
[Verificação de Monte Carlo]{.kicker}

<!--en:45cf88e7-->
Ao longo de $10{,}000$ pares aleatórios de 5 resultados, $\textrm{TV}/\sqrt{\textrm{KL}/2}$ tem mediana próxima de $0.78$ e nunca excede $1$, enquanto moedas quase honestas ($\delta \to 0$) provam que a constante $\tfrac12$ não pode ser melhorada:

<!--en:9f3e4b59-->
::: {.slide title="A Desigualdade de Processamento de Dados para f-Divergências"}

<!--en:92e120a0-->
[Monotonicidade sob Canais]{.kicker}

<!--en:87468d20-->
Pode um extrator de características, quantizador ou transformação aleatorizada tornar duas distribuições $P$ e $Q$ mais fáceis de distinguir?

<!--en:f6bf90dc-->
- **Transformação por canal de Markov:** seja $\kappa(y \mid x)$ qualquer kernel de transição levando $x \mapsto y$, produzindo distribuições de saída $(P\kappa)(y) = \sum_x \kappa(y \mid x)p(x)$ e $(Q\kappa)(y) = \sum_x \kappa(y \mid x)q(x)$.

<!--en:78178fc3-->
- **Teorema da contração universal:** aplicar a desigualdade de Jensen sob os pesos a posteriori $\frac{\kappa(y \mid x)q(x)}{(Q\kappa)(y)}$ em cada saída $y$ demonstra que, para *toda* $f$-divergência:
  $$D_f(P\kappa \,\|\, Q\kappa) \le D_f(P \| Q)$$

<!--en:17a147dd-->
- **Duas consequências centrais em aprendizado profundo:**
  1. Qualquer divergência medida em características extraídas $\phi(x)$ é um *limite inferior* para a divergência no espaço bruto $D_f(P \| Q)$.
  2. Qualquer transformação invertível $\phi$ atua como canal nos dois sentidos, forçando $D_f(\phi_\# P \| \phi_\# Q) = D_f(P \| Q)$ (**invariância por escala de coordenadas**).

<!--en:0f3c0d69-->
::: {.slide title="Conjugada de Legendre–Fenchel e Limites por Tangentes"}

<!--en:dd532c1c-->
[Fundamentos de Dualidade Convexa]{.kicker}

<!--en:9bb70ea3-->
Como estimar $D_f(P \| Q)$ quando dispomos apenas de amostras de $P$ e $Q$ e não conseguimos avaliar $p(x)/q(x)$?

<!--en:6e12250f-->
- **Conjugada convexa:** toda função convexa $f(u)$ é a envoltória superior de suas retas tangentes de inclinação $t$ e intercepto vertical $-f^*(t)$:
  $$f^*(t) = \sup_{u}\big(ut - f(u)\big)$$

<!--en:0c78ae36-->
- **Desigualdade de Fenchel–Young:** para todo $u$ e toda inclinação $t$:
  $$f(u) \ge ut - f^*(t)$$
  com igualdade em $t = f'(u)$.

<!--en:fc7e0846-->
- **Exemplos:** $f(u) = u\log u$ $\implies$ $f^*(t) = e^{t-1}$; $f(u) = (u-1)^2$ $\implies$ $f^*(t) = t + t^2/4$.

<!--en:c82e92cb-->
::: {.slide title="O Limite Variacional do Crítico e o Treinamento de f-GAN"}

<!--en:5f4a78ae-->
[Estimando Divergências a partir de Amostras]{.kicker}

<!--en:550d7b1b-->
Aplicar $f(p/q) \ge (p/q)T(x) - f^*(T(x))$ e tomar a média sob $Q$ elimina a razão de densidades desconhecida:

<!--en:0bec12ef-->
- **Crítico ótimo:** atinge a igualdade em $T^\star(x) = f'(p(x)/q(x))$ ($1 + \log(p/q)$ para KL; $2(p/q - 1)$ para $\chi^2$).

<!--en:3a60eb48-->
- **GAN original:** $T(x) = \log D(x)$ e $-f^*(T) = \log(1 - D(x))$ recuperam $2\,\textrm{JS}(P, Q) - \log 4$.

<!--en:4ed23151-->
::: {.slide title="Recuperando a GAN Original como Dual da Divergência JS"}

<!--en:ff411223-->
[Discriminador de Entropia Cruzada Binária]{.kicker}

<!--en:b4518337-->
O objetivo da GAN original de Goodfellow et al. (2014) é um caso particular do limite do crítico da $f$-GAN:

<!--en:5022494d-->
- **1. Escolha a função e sua conjugada:** tome $f(u) = u\log u - (u+1)\log(u+1)$, cuja conjugada para $t < 0$ é $f^*(t) = -\log(1 - e^t)$.

<!--en:5bcd9439-->
- **2. Parametrize o crítico por um discriminador sigmoide $D(x) \in (0, 1)$:** definir $T(x) = \log D(x)$ transforma $-f^*(T(x))$ em $\log(1 - D(x))$, produzindo o jogo de entropia cruzada binária:
  $$\mathbb{E}_{x \sim P}[T(x)] - \mathbb{E}_{x \sim Q}[f^*(T(x))] = \mathbb{E}_{x \sim P}[\log D(x)] + \mathbb{E}_{x \sim Q}[\log(1 - D(x))]$$

<!--en:f5f91702-->
- **3. Discriminador ótimo e valor de JS:** tomar $T^\star(x) = f'(p/q) = \log\frac{p(x)}{p(x)+q(x)}$ fornece o discriminador ótimo de Bayes $D^\star(x) = \frac{p(x)}{p(x)+q(x)}$. Como $f(u) = 2f_{\textrm{JS}}(u) - (u-1)\log 2 - \log 4$, o valor em $D^\star$ é exatamente $2\,\textrm{JS}(P, Q) - \log 4$.

<!--en:7a208edc-->
::: {.slide title="Armadilhas Práticas dos Limites Adversariais com Crítico"}

<!--en:db4d022c-->
[Subestimação e Desvanecimento de Gradientes]{.kicker}

<!--en:451e39b2-->
Treinar um crítico de $\chi^2$ por subida de gradiente em $P = (0.6, 0.3, 0.1)$ vs. $Q = (0.2, 0.5, 0.3)$ ($\chi^2 = 1.0133$) expõe duas limitações estruturais do limite variacional:

<!--en:56b2d661-->
::: {.slide title="Armadilhas Práticas dos Limites Adversariais com Crítico (cont.)"}

<!--en:db4d022c-2-->
[Subestimação e Desvanecimento de Gradientes]{.kicker}

<!--en:a8ecc767-->
- **Viés para baixo e saturação em suportes disjuntos:** qualquer crítico subótimo ($T \neq T^\star$, inclusive $2T^\star$) subestima $D_f$ em $\tfrac14\mathbb{E}_Q[(T - T^\star)^2]$; em suportes disjuntos, $T^\star$ é constante ($f'(\infty)$ nos dados, $f'(0)$ nas amostras do modelo), fornecendo gradiente nulo ao gerador.

<!--en:8a0fca79-->
::: {.slide title="Teste de Conceitos: f-Divergências, Pinsker e Críticos"}

<!--en:929b7671-->
[Teste de Conceitos]{.kicker}

<!--en:46195ee5-->
Resolva estes três cálculos:

<!--en:8607d451-->
1. **Cálculo à mão:** para $P = (0.6, 0.3, 0.1)$ e $Q = (0.2, 0.5, 0.3)$, calcule $\textrm{TV}(P, Q)$ e a $\chi^2(P \| Q)$ de Pearson. Qual resultado domina $\chi^2(P \| Q)$ e por quê?

<!--en:36c84f7d-->
2. **Teto para detector de texto de IA:** suponha que textos humanos $P$ e textos de um LLM $Q$ satisfaçam $D_{\textrm{KL}}(P \| Q) = 0.02\text{ nats}$. Qual é a maior acurácia que qualquer detector de amostra única pode alcançar em uma mistura $50/50$? Passar o texto por um extrator de características ajuda?

<!--en:1e76f097-->
3. **Interpretando a pontuação de um crítico:** um crítico treinado com a conjugada de $\chi^2$, $f^*(t) = t + t^2/4$, reporta $\mathbb{E}_P[T] - \mathbb{E}_Q[f^*(T)] = 0.70$ em um conjunto de teste novo. O que você pode concluir sobre o valor verdadeiro de $\chi^2(P \| Q)$?

<!--en:557b98b6-->
**Respostas:**

<!--en:74040711-->
1. **TV e $\chi^2$:** $\textrm{TV} = \tfrac12(0.4 + 0.2 + 0.2) = 0.40$ (atingido em $A^\star = \{1\}$). $\chi^2 = \frac{0.4^2}{0.2} + \frac{0.2^2}{0.5} + \frac{0.2^2}{0.3} = 0.80 + 0.08 + 0.133 = 1.0133$; o resultado $1$ contribui com $0.80$ porque $\chi^2$ divide por $q_1 = 0.2$.

<!--en:28134c63-->
2. **Teto do detector:** por Pinsker, $\textrm{TV}(P, Q) \le \sqrt{0.02/2} = 0.10$, logo a acurácia máxima é $\tfrac12(1 + \textrm{TV}) \le 55\%$. Pelo processamento de dados, nenhum extrator de características pode aumentar $D_{\textrm{KL}}$ nem $\textrm{TV}$.

<!--en:6b89d838-->
3. **Limite do crítico:** em amostras novas, $\chi^2(P \| Q) \ge 0.70$ em esperança — trata-se de um limite inferior certificado, mas o valor real pode ser bem maior se $T \neq T^\star$ (como no passo 5 da nossa subida, quando o valor verdadeiro era $1.0133$).

<!--en:9bc079c4-->
::: {.slide title="Resumo: A Família das f-Divergências e Seus Duais"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:ed3ddf33-->
| Conceito / ferramenta | Forma matemática | Propriedade / teorema central | Papel e ressalva em aprendizado profundo |

<!--en:55389cd3-->
| **$f$-divergência** | $D_f(P \| Q) = \mathbb{E}_Q[f(p/q)]$ | $D_f \ge 0$ por Jensen; $D_f \approx \tfrac12 f''(1)\chi^2$ localmente | Unifica KL, KL reversa, $\chi^2$, Hellinger, TV e JS; congela em $f(0)+f'(\infty)$ em suportes disjuntos |

<!--en:270c333f-->
| **KL direta vs. reversa** | $\mathbb{E}_P[\log(p/q)]$ vs. $\mathbb{E}_Q[\log(q/p)]$ | $f'(\infty) = \infty$ (direta) vs. $f(0) = \infty$ (reversa) | KL direta (MLE) cobre todos os modos; KL reversa (VI) fixa-se em um modo e subestima a variância |

<!--en:ebb109ef-->
| **Variação total (TV)** | $\tfrac12\|p-q\|_1 = \sup_A |P(A)-Q(A)|$ | Acurácia ótima de teste com 1 amostra é $\tfrac12(1 + \textrm{TV})$ | Métrica verdadeira em $[0, 1]$; satura em $1$ em suportes disjuntos |

<!--en:0cdbbbb2-->
| **Desigualdade de Pinsker** | $\textrm{TV}(P, Q) \le \sqrt{\tfrac12 D_{\textrm{KL}}(P \| Q)}$ | Constante ótima $1/2$ quando $P \to Q$; sem recíproca | Converte regiões de confiança KL (PPO) em limites de eventos no pior caso |

<!--en:ab02c584-->
| **Processamento de dados** | $D_f(P\kappa \| Q\kappa) \le D_f(P \| Q)$ | Contração sob qualquer canal $\kappa(y \mid x)$ | Divergências em características limitam inferiormente divergências na entrada; invariância de escala |

<!--en:f32d6c05-->
| **Limite do crítico de Fenchel** | $D_f(P \| Q) \ge \mathbb{E}_P[T] - \mathbb{E}_Q[f^*(T)]$ | Justo em $T^\star = f'(p/q)$; $2\,\textrm{JS} - \log 4$ na GAN | Viabiliza treinamento adversarial só com amostras ($f$-GAN), mas tem viés para baixo com $T$ imperfeito |
