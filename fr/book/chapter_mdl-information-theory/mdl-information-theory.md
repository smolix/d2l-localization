<!--en:adf410d9-->
# Entropie, entropie croisée et divergence KL

<!--en:f457903e-->
Une courbe de perte est la première chose que nous inspectons lors de l'entraînement d'un classifieur, et nous apprenons vite à en lire l'allure : une courbe décroissante est bon signe, tandis qu'une courbe plate est suspecte. Les valeurs portées sur l'axe vertical sont plus difficiles à interpréter. Jusqu'ici, nous ne savons en expliquer qu'une seule. Un classifieur fraîchement initialisé à dix classes affiche une perte d'environ $2.30$, valeur que la :numref:`sec_mlp-implementation` utilisait comme vérification de bon fonctionnement sur un réseau non entraîné. Ce nombre est $\ln 10$, le coût nécessaire pour désigner l'une des dix étiquettes lorsque le modèle les juge encore toutes équiprobables. L'autre extrémité de la courbe soulève des questions plus profondes. Une perte finale de $0.6$ est-elle satisfaisante ? Lorsqu'une courbe plafonne, ce palier trahit-il un bogue d'entraînement ou une propriété incontournable des données ? Et si certaines étiquettes sont erronées, jusqu'où un modèle, quel qu'il soit, peut-il espérer descendre ?

<!--en:28fe09f3-->
La perte d'entropie croisée est la moyenne de $-\log q(y)$, qui mesure à quel point le modèle est surpris par l'étiquette $y$ effectivement observée. Cette moyenne se décompose naturellement en deux termes. Le premier est l'*entropie* : la surprise moyenne éprouvée par un observateur qui connaît déjà la vraie distribution des étiquettes. Comme l'entropie est fixée par les données elles-mêmes, aucun modèle ne peut la réduire. Le second terme est la *divergence de Kullback-Leibler (KL)* : le surcroît de surprise encouru lorsqu'on utilise un modèle imparfait au lieu de la vérité. Elle n'est jamais négative et ne s'annule que lorsque le modèle coïncide avec la vraie distribution. Une valeur de perte ne peut donc s'apprécier qu'au regard de ce plancher irréductible.

<!--en:0e108da0-->
Nous avons déjà rencontré deux de ces idées au chapitre précédent : le maximum de vraisemblance minimise une entropie croisée (:numref:`subsec_mdl-nll-crossentropy`), et la divergence KL n'est jamais négative (:numref:`subsec_mdl-max-entropy-derivation`), résultat connu sous le nom d'inégalité de Gibbs. Alors que ces propriétés y servaient d'outils, elles constituent ici notre sujet principal. Nous commençons par un jeu de cartes et une source à quatre symboles, où l'entropie compte simplement des questions fermées (oui/non). De là, nous comparons des paires de distributions, revenons à notre classifieur pour déterminer son plancher de perte, et examinons enfin ce qui change lorsque les cibles sont adoucies ou lorsque les issues sont des nombres réels continus.

<!--en:7d145ddb-->
La base du logarithme n'est qu'un choix d'unité : la base $2$ mesure l'information en *bits*, tandis que la base $e$ la mesure en *nats*. **Nous travaillons en nats tout au long du chapitre**, conformément au logarithme népérien `log` utilisé dans les bibliothèques numériques et dans les pertes d'entraînement affichées. Les bits étant plus commodes pour compter des questions oui/non, nous signalons les grandeurs exprimées en bits par un indice $2$, comme dans $H_2$ pour l'entropie. Un bit équivaut à $\ln 2 \approx 0.693$ nat. Le :numref:`tab_mdl-it-notation` rassemble les symboles utilisés dans l'ensemble de ce chapitre.

<!--en:0c3e62aa-->
:Symboles du chapitre de théorie de l'information. L'entropie binaire $H_b(p)$ est une fonction d'un nombre, et non d'une variable aléatoire. L'information mutuelle $I(X;Y)$ et les cinq dernières lignes sont définies dans les sections suivantes.

<!--en:1f8afa60-->
| Symbole | Signification | Unité |

<!--en:a4ac8c20-->
| $I(x) = -\log p(x)$ | auto-information (surprise) de l'issue $x$ (par convention, la lettre est partagée avec l'information mutuelle $I(X;Y)$) | nats |

<!--en:ee222ec3-->
| $H(X)$, $H(P)$ | entropie d'une variable aléatoire ou d'une loi discrète ; l'indice $2$, comme dans $H_2$ et $\textrm{CE}_2$, indique des bits | nats |

<!--en:7bbb2df2-->
| $H_b(p)$ | entropie binaire d'une pièce donnant pile avec probabilité $p$ | nats |

<!--en:afd824fa-->
| $h(X)$ | entropie différentielle d'une variable aléatoire continue | nats, dépend des unités de $X$ |

<!--en:288cf38b-->
| $D_{\textrm{KL}}(P \Vert Q)$ | divergence KL de $P$ vers $Q$ | nats |

<!--en:75c1fada-->
| $\textrm{CE}(P, Q)$ | entropie croisée de $P$ vers $Q$ | nats |

<!--en:c0862614-->
| $k$ | nombre de classes (cardinal de l'ensemble des issues) | |

<!--en:b51256c3-->
| $n$ | nombre d'exemples, ou de symboles dans un message ; dimension dans $\mathbb{R}^n$ | |

<!--en:1561cbed-->
| $\mathbf{p}$, $\mathbf{q}$ | vecteurs de probabilités sur $k$ classes (vérité, modèle) | |

<!--en:51aa484c-->
| $\mathbf{z}$ | logits, avec $\mathbf{q} = \mathrm{softmax}(\mathbf{z})$ | |

<!--en:841b4dfe-->
| $\epsilon$ | masse de lissage des étiquettes (dans les sections suivantes, variable de bruit) | |

<!--en:3cc400e1-->
| $\tau$ | température | |

<!--en:6f2a81a8-->
| $\rho$ | taux de bruit sur les étiquettes : probabilité qu'une étiquette enregistrée ne soit pas la classe propre | |

<!--en:ad75907d-->
| $H(X \mid Y)$, $I(X;Y)$ | entropie conditionnelle, information mutuelle | nats |

<!--en:f4713f11-->
| $D_f(P \Vert Q)$ | f-divergence associée à la fonction de divergence $f$ | |

<!--en:0b3c9cbe-->
| $T$ | critique : fonction dont les moyennes sous deux distributions bornent une divergence | |

<!--en:ef4a119e-->
| $g$ | fonction test d'une métrique de probabilité intégrale | |

<!--en:80a4a113-->
| $\gamma$ | couplage (plan de transport) de deux distributions | |

<!--en:da40b878-->
| $N$ | nombre de points dans chacun des deux échantillons comparés ; nombre de candidats dans un lot contrastif | |

<!--en:6d941be0-->
## Information et entropie

<!--en:af667dcc-->
### Auto-information

<!--en:d09c1777-->
Considérons quatre annonces à propos d'un jeu de cartes fraîchement battu. « Je vois une carte » n'apprend rien, car l'événement est certain. « Je vois un cœur » restreint l'issue à l'une des quatre couleurs équiprobables, « C'est le trois de pique » désigne une carte parmi $52$ cartes équiprobables, et énoncer l'ordre du paquet tout entier identifie l'un des $52!$ ordres possibles. Moins un événement est probable, plus nous apprenons en l'observant. Shannon :cite:`Shannon.1948` a quantifié cette idée par l'*auto-information* (self-information) d'une issue $x$ se produisant avec probabilité $p(x)$,

<!--en:3873a44b-->
Cette grandeur est également appelée la *surprise* (surprisal) de l'issue, terme employé dans la :numref:`subsec_info_theory_basics` : moins nous nous attendions à une issue, plus elle nous surprend. Point essentiel, la surprise appartient à celui qui a attribué la probabilité, si bien qu'un modèle sûr de lui à tort trouve profondément surprenants des événements tout à fait ordinaires. Un événement certain ne véhicule aucune information, et diviser par deux la probabilité d'une issue ajoute $\ln 2$ nat (un bit) à sa surprise. Les trois premières annonces sur les cartes véhiculent $0$, $\ln 4 \approx 1.39$ et $\ln 52 \approx 3.95$ nats. En bits, où un bit correspond à l'information gagnée lors d'un unique lancer de pièce équilibrée, elles véhiculent $0$, $2$ et $5.70$ bits.

<!--en:25909466-->
Pourquoi choisir un logarithme ? Nous souhaitons réunir trois propriétés : un événement certain porte une information nulle, les événements plus rares portent davantage d'information, et l'information de deux événements indépendants s'additionne. Comme les probabilités d'événements indépendants se multiplient, la troisième exigence s'écrit $I(p_1 p_2) = I(p_1) + I(p_2)$. Les seules fonctions décroissantes vérifiant cette identité sont les multiples strictement positifs de $-\log p$ (:citet:`Csiszar.2008` ; l'exercice :exref:`ex_mdl-information-theory-show-that-self-information` détaille la démonstration). Choisir la constante multiplicative revient simplement à choisir l'unité.

<!--en:6835bc6a-->
![L'auto-information $I(x) = -\log p(x)$ en nats en fonction de la probabilité $p$. Les événements certains ($p = 1$) portent une information nulle, une pièce équilibrée ($p = \tfrac{1}{2}$) porte $\ln 2 \approx 0.693$ nat, et la courbe diverge lorsque $p \to 0$.](../img/mdl-it-self-info-curve.svg)

<!--en:68cafe39-->
La :numref:`fig_mdl-self-info-curve` trace cette courbe : elle est décroissante et convexe, s'annule en $p = 1$ et diverge lorsque $p \to 0$. La quatrième annonce, portant sur l'ordre du paquet tout entier, se situe très loin sur cette courbe, en $\ln 52!$. Nous pouvons calculer sa valeur au moyen de la fonction log-gamma, $\ln 52! = \ln \Gamma(53)$, sans jamais former l'entier à 68 chiffres $52!$.

<!--en:e47ec18e-->
Énoncer l'ordre d'un paquet de cartes battu véhicule $156$ nats, soit à peu près autant d'information que $226$ lancers d'une pièce équilibrée.

<!--en:87229dba-->
### Entropie

<!--en:64fccc31-->
Nous ne pouvons calculer la surprise qu'une fois l'issue connue. Auparavant, nous pouvons nous demander à quel point nous devons nous attendre à être surpris en moyenne. Soit $X$ une variable aléatoire discrète prenant la valeur $x_i$ avec probabilité $p_i$. Son *entropie* est l'auto-information espérée de son issue,

<!--en:92d985a1-->
avec la convention $0 \log 0 = 0$, justifiée par continuité ($t \log t \to 0$ lorsque $t \to 0$) : une issue impossible n'apporte aucune contribution. Comme l'entropie ne dépend que de la loi $P$ de $X$, nous écrivons indifféremment $H(P)$ et $H(X)$.

<!--en:7890b09e-->
Sur un ensemble fini, l'entropie exprimée en bits possède un sens opérationnel concret : elle compte le nombre moyen de questions oui/non dont un bon questionneur a besoin pour identifier l'issue. Prenons la loi $P = (\tfrac12, \tfrac14, \tfrac18, \tfrac18)$ sur quatre symboles $a, b, c, d$. Nous conserverons cet exemple tout au long de la section et l'appellerons la *source dyadique*, puisque toutes ses probabilités sont des puissances de $\tfrac12$. Un bon questionneur demande d'abord « Est-ce $a$ ? », réglant la question une fois sur deux. Dans la négative, il demande « Est-ce $b$ ? », puis « Est-ce $c$ ? », où un « non » ne laisse plus que $d$. Le nombre espéré de questions vaut

<!--en:25406378-->
ce qui correspond exactement à l'entropie en bits : $H_2(P) = \tfrac12 \log_2 2 + \tfrac14 \log_2 4 + 2 \cdot \tfrac18 \log_2 8
= 1.75$ bit, soit $1.213$ nat. Chaque issue est identifiée en $\log_2(1/p_i)$ questions, c'est-à-dire son auto-information en bits.

<!--en:5f7a2ea5-->
À l'inverse, un questionneur qui ignore les probabilités demande « Est-ce $a$ ou $b$ ? » puis « Lequel des deux ? », ayant toujours besoin de $2$ questions. Remarquons qu'une stratégie de questionnement n'est autre qu'un code binaire déguisé : en écrivant $1$ pour oui et $0$ pour non, la suite de réponses qui identifie une issue devient son mot de code, ici $1$, $01$, $001$ et $000$ pour $a$, $b$, $c$ et $d$. Le nombre moyen de questions coïncidait ici avec l'entropie parce que chaque probabilité était une puissance de $\tfrac12$. Dans le langage des codes, la :numref:`sec_mdl-coding-compression` démontre que ce nombre ne s'en écarte jamais beaucoup : pour toute loi sur un ensemble fini, la meilleure stratégie nécessite en moyenne entre $H_2$ et $H_2 + 1$ questions.

<!--en:90789fe9-->
Dans le code, la fonction `entropy` masque les probabilités nulles, implémentant ainsi $0 \log 0 = 0$. Nous la réutiliserons tout au long de la section, en commençant par la source dyadique.

<!--en:d2e90601-->
Elle renvoie bien la valeur de $1.75$ bit que nous avions obtenue en comptant les questions.

<!--en:cdf9c16c-->
Comme $0 \le p_i \le 1$, chaque terme $-p_i \log p_i$ est positif, de sorte que $H(X) \ge 0$, avec égalité uniquement pour une masse ponctuelle (une variable dont l'issue est certaine). Remarquons également que l'entropie ne dépend que de la liste des probabilités, et non des valeurs numériques ni des noms des issues. Une variable prenant les valeurs $1$, $100$, $10^6$ et $10^9$ avec les probabilités dyadiques possède toujours une entropie de $1.75$ bit.

<!--en:5c4e12c1-->
### Entropie conjointe et entropie conditionnelle

<!--en:6f122b6c-->
En apprentissage automatique, une étiquette s'accompagne toujours d'une entrée, et un caractère suit le texte qui le précède. Il nous faut donc à la fois l'entropie de deux variables prises ensemble et l'entropie qui subsiste dans une variable une fois l'autre connue. La première ne demande rien de nouveau : un couple $(X, Y)$ de loi conjointe discrète $p(x, y)$ est simplement une variable aléatoire unique dont les issues sont des couples, si bien que son *entropie conjointe* vaut $H(X, Y) = -\mathbb{E}[\log p(X, Y)]$. L'*entropie conditionnelle* est la surprise moyenne qui subsiste en $Y$ une fois $X$ observé,

<!--en:3f380818-->
où $H(Y \mid X = x)$ désigne l'entropie de la loi conditionnelle $p(\cdot \mid x)$. Comme $\log p(x, y) = \log p(x) + \log p(y \mid x)$, prendre l'espérance des deux membres fournit la *règle de chaînage* (chain rule) de l'entropie :

<!--en:a0115464-->
En d'autres termes, l'entropie d'un couple est égale à l'entropie de la première variable augmentée de l'incertitude qui demeure sur la seconde une fois la première connue. Appliquée de manière répétée, la règle de chaînage donne $H(X_1, \ldots, X_n) = \sum_{i=1}^n H(X_i \mid X_1, \ldots, X_{i-1})$ : l'entropie d'une séquence est la somme des entropies de ses symboles, chacun conditionné par tous les symboles qui le précèdent. Un modèle de langage prédit le texte exactement dans cet ordre de gauche à droite, un symbole à la fois.

<!--en:68d4519e-->
Le jeu des questions illustre directement cette identité. Soit $X$ la réponse à la première question, « Est-ce $a$ ? », et soit $Y$ l'issue de la source dyadique. Comme la réponse équivaut à un lancer de pièce équilibrée, $H_2(X) = 1$ bit. Après un « oui », il ne reste plus rien à demander ($0$ bit). Après un « non », l'issue est $b$, $c$ ou $d$ avec les probabilités $(\tfrac12, \tfrac14, \tfrac14)$, dont l'entropie vaut $1.5$ bit. La moyenne sur les deux réponses donne $H_2(Y \mid X) = \tfrac12 \cdot 0 + \tfrac12 \cdot 1.5 = 0.75$ bit. D'après la règle de chaînage, $H_2(X, Y) = 1 + 0.75 = 1.75$ bit : la première réponse fournit un bit et les questions suivantes fournissent le reste. Cette somme est bien égale à $H_2(Y)$, comme il se doit : connaître l'issue $Y$ détermine entièrement la réponse $X$, de sorte que $H(X \mid Y) = 0$, et la règle de chaînage appliquée dans l'ordre inverse s'écrit $H(X, Y) = H(Y) + 0$.

<!--en:d4d2990c-->
### Entropie maximale sur un ensemble fini

<!--en:f2d1aae7-->
Quelle valeur maximale l'entropie d'une variable à $k$ issues peut-elle atteindre ? Commençons par le cas le plus simple, un unique lancer de pièce. Une variable de Bernoulli donnant pile avec probabilité $p$ a pour *entropie binaire*

<!--en:58797f63-->
qui est une fonction du scalaire $p$ plutôt que d'une variable aléatoire. La :numref:`fig_mdl-bernoulli-entropy` trace cette courbe. L'entropie s'annule en $p \in \{0, 1\}$, où l'issue est certaine, et atteint son maximum pour une pièce équilibrée, $H_b(\tfrac12) = \ln 2 \approx 0.693$ nat (un bit). Une pièce biaisée avec $p = 0.1$ vérifie $H_b(0.1) \approx 0.325$ nat, car son issue est beaucoup plus facile à deviner.

<!--en:fa354ae4-->
![L'entropie binaire $H_b(p)$ en nats, symétrique autour de $p = \tfrac{1}{2}$, où elle culmine à $\ln 2 \approx 0.693$ nat. Aux extrémités déterministes $p = 0$ et $p = 1$, l'issue ne comporte aucune surprise et l'entropie s'annule. La courbe est concave : toute corde se situe au-dessous d'elle.](../img/mdl-it-bernoulli-entropy.svg)

<!--en:afd29438-->
Remarquons que cette courbe est concave : la corde reliant deux quelconques de ses points se situe au-dessous de la courbe. Elle culmine pour la pièce uniforme, et le même principe s'étend à tout nombre fini d'issues. Si $X$ prend au plus $k$ valeurs, alors

<!--en:14279248-->
avec égalité si et seulement si $X$ suit la loi uniforme sur les $k$ valeurs. La loi uniforme répartit sa masse de probabilité aussi équitablement que possible, rendant l'issue aussi difficile à deviner que possible. Pour quatre issues, le majorant vaut $\log_2 4 = 2$ bits, soit $0.25$ bit au-dessus des $1.75$ bit de la source dyadique. Nous différons un instant la démonstration jusqu'à ce que l'inégalité de Gibbs soit établie : elle tiendra alors en une seule ligne. Puisque cette inégalité compare deux distributions, passons maintenant à la comparaison de distributions.

<!--en:9d469bf5-->
## Divergence KL et entropie croisée

<!--en:3e606c39-->
### La divergence de Kullback-Leibler

<!--en:d5e71d28-->
Supposons que nous voulions mesurer à quel point un modèle $Q$ représente mal une vraie distribution $P$. La théorie de l'information répond à cette question au moyen de la *divergence de Kullback-Leibler (KL)*, également appelée *entropie relative* :cite:`Kullback.Leibler.1951` : le surcroît moyen de surprise éprouvé par un observateur qui croit en $Q$ lorsque les issues sont en réalité tirées selon $P$. Dans le jeu des questions, la divergence KL en bits correspond au nombre moyen de questions supplémentaires dont une stratégie conçue pour $Q$ a besoin sur des issues tirées selon $P$, à l'arrondi à un nombre entier de questions près. Soient $p$ et $q$ les fonctions de masse (ou les densités) respectives de $P$ et de $Q$. La divergence KL de $P$ vers $Q$ est définie par

<!--en:7257bc6e-->
La quantité sous l'espérance s'écrit $\log p(x) - \log q(x) = (-\log q(x)) - (-\log p(x))$, soit la surprise de celui qui croit en $Q$ diminuée de celle de celui qui connaît $P$. Elle est strictement positive là où $Q$ sous-estime une issue ($q(x) < p(x)$) et strictement négative là où $Q$ la surestime. La divergence KL calcule la moyenne de cet écart sous la vraie loi $P$.

<!--en:491eea98-->
Comme $P$ fournit à la fois les échantillons et le numérateur, la définition est asymétrique : en général, $D_{\textrm{KL}}(P\|Q) \neq D_{\textrm{KL}}(Q\|P)$. Les issues vérifiant $p(x) = 0$ n'apportent aucune contribution, selon la convention $0 \log(0/q) = 0$. En revanche, s'il existe la moindre issue telle que $p(x) > 0$ tandis que $q(x) = 0$, alors $D_{\textrm{KL}}(P\|Q) = +\infty$.

<!--en:0d345e6f-->
Un petit exemple numérique rend la définition concrète, et nous servira de fil conducteur dans toute la suite de la section. Soient $P = (0.6, 0.3, 0.1)$ la vérité et $Q = (0.2, 0.5, 0.3)$ un modèle sur trois issues. Alors

<!--en:d08211c5-->
tandis que le sens inverse donne $D_{\textrm{KL}}(Q\|P) = 0.365$ nat. En bits, les deux sens valent respectivement $0.571$ et $0.527$. Non seulement ils diffèrent, mais la première valeur nous indique qu'un questionneur qui se fie à $Q$ pose $0.57$ question de plus par issue qu'il n'est nécessaire, en moyenne sur de longues séries d'issues tirées selon $P$.

<!--en:82b781df-->
Voici la divergence KL discrète implémentée en code, où la convention $0 \log 0 = 0$ est assurée en masquant les probabilités nulles de $P$, tout comme dans `entropy`. Nous l'évaluons sur notre couple fil conducteur dans les deux sens, ainsi que sur un modèle $Q' = (0.5, 0.5, 0)$ qui déclare la troisième issue impossible.

<!--en:443ec452-->
C'est la seconde ligne qu'il faut retenir. Le modèle $Q'$ attribue une probabilité nulle à une issue qui survient une fois sur dix, et sa divergence KL est infinie : un modèle qui déclare un événement impossible éprouve une surprise infinie lorsque cet événement se produit.

<!--en:0f9d1ad9-->
### Inégalité de Gibbs

<!--en:767a295a-->
Le surcroît moyen de surprise pourrait-il jamais être négatif ? Si tel était le cas, un modèle erroné serait en moyenne moins surpris que la vérité elle-même. L'inégalité de Gibbs :cite:`Gibbs.1902` exclut cette possibilité : aucun modèle ne bat la vérité en moyenne. Comme toute la suite repose sur ce résultat, nous le démontrons intégralement comme conséquence de la moyenne d'une fonction concave. Pour toute fonction concave $f$ et toute variable aléatoire $X$ d'espérance finie, l'*inégalité de Jensen* énonce que

<!--en:332c8906-->
En d'autres termes, prendre d'abord la moyenne puis appliquer $f$ fournit la valeur la plus grande. Lorsque $X$ prend deux valeurs, cela exprime simplement le fait que la corde se situe sous la courbe sur la :numref:`fig_mdl-bernoulli-entropy`. Si $f$ est strictement concave, il n'y a égalité que lorsque $X$ est constante avec probabilité un (la :numref:`subsec_mdl-jensen` démontre le cas général). Nous n'avons besoin de l'inégalité de Jensen que pour une seule fonction, le logarithme, qui est strictement concave : le logarithme d'une moyenne est supérieur ou égal à la moyenne des logarithmes.

<!--en:17cce663-->
**Proposition (inégalité de Gibbs).** *Pour toutes lois $P$ et $Q$ définies sur le même espace,*

<!--en:43ed68a2-->
*avec égalité si et seulement si $P = Q$.*

<!--en:7c669841-->
**Démonstration.** Si $q(x) = 0$ pour un certain $x$ tel que $p(x) > 0$, la divergence vaut $+\infty$ et il n'y a rien à démontrer ; supposons donc le contraire. Réécrivons la divergence comme l'opposé de la moyenne de $\log(q(x)/p(x))$ sous $x \sim P$, puis appliquons l'inégalité de Jensen au logarithme :

<!--en:bbce3aab-->
Le signe moins placé devant renverse le « au plus » de Jensen en « au moins ». Le reste de la démonstration se joue à la deuxième ligne. L'espérance porte sur le support de $P$, c'est-à-dire l'ensemble des issues vérifiant $p(x) > 0$. Les facteurs $p(x)$ se simplifient, ne laissant que la probabilité totale selon $Q$ de ce support, un nombre au plus égal à $1$, dont l'opposé du logarithme est par conséquent positif. Pour des densités continues, les mêmes étapes restent valables en remplaçant les sommes par des intégrales. Pour qu'il y ait égalité, les deux inégalités doivent être saturées. Comme le logarithme est strictement concave, la première n'est une égalité que lorsque $q(x)/p(x)$ est égal à une constante $c$ pour $P$-presque tout $x$ (autrement dit, en dehors d'un ensemble de probabilité nulle sous $P$), et la seconde exige $Q(\textrm{supp}\,P) = 1$. En sommant (ou en intégrant) $q = c\,p$ sur le support de $P$, on obtient nécessairement $c = 1$, d'où $q = p$ (là encore hors d'un ensemble de probabilité nulle pour les densités). $\blacksquare$

<!--en:cd80021e-->
La démonstration repose sur une seule idée. En moyenne sous la vérité, le rapport $q/p$ vaut au plus $1$, de sorte que la moyenne de son logarithme vaut au plus $0$, avec égalité uniquement lorsque $q/p$ ne varie pas du tout (c'est-à-dire $q = p$). Un modèle n'évite tout surcroît de surprise que lorsqu'il a raison.

<!--en:47eed681-->
L'inégalité de Gibbs règle aussitôt la question du majorant uniforme que nous avions laissée en suspens. Pour toute loi $P$ sur $k$ issues et la loi uniforme $U$ sur le même ensemble, $D_{\textrm{KL}}(P\|U) = \sum_i p_i \log(k\,p_i) = \log k - H(P)$, quantité positive qui ne s'annule que lorsque $P = U$.

<!--en:f0fcdff1-->
Elle démontre également que le conditionnement ne peut pas accroître l'entropie en moyenne. Comparons la loi conjointe d'un couple $(X, Y)$ au produit de ses lois marginales. Le log-rapport s'écrit $\log \frac{p(x, y)}{p(x)\,p(y)} = \log p(y \mid x) - \log p(y)$, dont l'espérance sous la loi conjointe vaut $H(Y) - H(Y \mid X)$. Comme cette espérance est une divergence KL,

<!--en:edffd633-->
avec égalité si et seulement si $X$ et $Y$ sont indépendantes. En moyenne, connaître $X$ ne rend jamais $Y$ plus incertaine. Une observation *particulière* le peut toutefois. Supposons que $Y$ donne face à coup sûr lorsque $X = 0$, et soit une pièce équilibrée lorsque $X = 1$, où $X = 1$ survient une fois sur cinq. Globalement, $Y$ tombe sur pile avec probabilité $0.1$, de sorte que $H(Y) = H_b(0.1) \approx 0.325$ nat. Observer $X = 1$ élève notre incertitude sur $Y$ à $\ln 2 \approx 0.693$ nat, mais l'entropie conditionnelle fait la moyenne sur les deux issues de $X$, ce qui donne $H(Y \mid X) = 0.2 \cdot 0.693 \approx 0.139$ nat, soit moins de la moitié de $H(Y)$.

<!--en:a20658a9-->
### Entropie croisée

<!--en:f5ee3160-->
Les classifieurs sont entraînés à l'aide d'une proche parente de la divergence KL. L'*entropie croisée* de $P$ vers $Q$ est la surprise moyenne qu'éprouve un observateur croyant en $Q$ face à des issues tirées selon $P$,

<!--en:cd24a0c6-->
Ajouter et retrancher $\log p(x)$ sous l'espérance, opération licite dès que $H(P)$ est finie, scinde la surprise du modèle en l'entropie propre de la vérité augmentée de la divergence excédentaire :

<!--en:06c9ac1b-->
L'entropie croisée se compose donc d'un plancher d'entropie irréductible et d'un excédent positif : par l'inégalité de Gibbs, $\textrm{CE}(P, Q) \ge H(P)$, avec égalité si et seulement si $Q = P$. Pour notre couple fil conducteur, $\textrm{CE}(P, Q) = -(0.6 \ln 0.2 + 0.3 \ln 0.5 + 0.1 \ln 0.3) = 1.294$ nat et $H(P) = 0.898$ nat ; leur différence, $0.396$ nat, est précisément la divergence KL calculée plus haut. Comme $H(P)$ ne dépend pas de $Q$, minimiser l'entropie croisée par rapport à $Q$ équivaut à minimiser la divergence KL. C'est exactement ce que réalise le maximum de vraisemblance sur des données discrètes : sa log-vraisemblance négative moyenne est l'entropie croisée de la loi empirique des données vers le modèle (:numref:`subsec_mdl-nll-crossentropy`).

<!--en:34d1a24b-->
La :numref:`fig_mdl-code-length-bars` illustre cette décomposition dans le jeu des questions pour la source dyadique $P$ et le modèle uniforme $U = (\tfrac14, \tfrac14, \tfrac14, \tfrac14)$. Poser des questions adaptées à $P$ demande en moyenne $H_2(P) = 1.75$ question. Poser deux questions fixes selon la stratégie uniforme demande $\textrm{CE}_2(P, U) = 2$ questions, de sorte que le gaspillage s'élève à $D_{\textrm{KL}}(P\|U) = 0.25$ bit. Comme une stratégie de questionnement équivaut à un code binaire, ces mêmes nombres représentent des longueurs moyennes de mots de code en bits par symbole. (Pour ce couple particulier, il se trouve que la divergence inverse $D_{\textrm{KL}}(U\|P)$ vaut également $0.25$ bit, raison pour laquelle nous avons utilisé un autre couple plus haut afin d'illustrer l'asymétrie de la divergence KL.)

<!--en:a0762d01-->
![La décomposition de l':eqref:`eq_mdl-ce_decomp` pour la source dyadique $P = (\tfrac{1}{2}, \tfrac{1}{4}, \tfrac{1}{8}, \tfrac{1}{8})$ et le modèle uniforme $U$, en bits. Poser des questions adaptées à $P$ demande en moyenne $H_2(P) = 1.75$ question, poser deux questions fixes demande $\textrm{CE}_2(P, U) = 2.0$, et le gaspillage vaut $D_{\textrm{KL}}(P\|U) = 0.25$ bit.](../img/mdl-it-code-length-bars.svg)

<!--en:d7a5f8ef-->
### La règle de chaînage pour la divergence KL

<!--en:0e352f05-->
L'entropie se décompose le long d'un couple : la surprise contenue dans $(X, Y)$ est la surprise en $X$ augmentée de la surprise résiduelle en $Y$ (:numref:`subsec_mdl-joint-conditional-entropy`). La divergence KL se décompose de la même manière, et pour la même raison. Soient $P_{X,Y}$ et $Q_{X,Y}$ deux lois conjointes, factorisées sous la forme $p(x, y) = p(x)\,p(y \mid x)$ et $q(x, y) = q(x)\,q(y \mid x)$. Le logarithme du rapport $p(x, y)/q(x, y)$ est alors la somme de deux termes, et le passage à l'espérance sous $P_{X,Y}$ fournit la *règle de chaînage* pour la divergence KL :

<!--en:e75ed93a-->
Un modèle erroné du couple paie d'abord pour son erreur sur $X$, puis, en moyenne, pour son erreur sur $Y$ une fois $X$ connu. Notons que la moyenne est prise sous la vraie loi $P_X$, et non sous le modèle. L'identité tient en une ligne d'algèbre, mais la suite de l'ouvrage s'appuie sur trois de ses conséquences.

<!--en:d426c390-->
Premièrement, la divergence KL s'additionne sur des coordonnées indépendantes. Si $X$ et $Y$ sont indépendantes tant sous $P$ que sous $Q$, le terme conditionnel ne dépend plus de $x$, et la divergence du couple est la somme des deux divergences. Dix tirages indépendants de notre couple fil conducteur séparent ainsi $P$ de $Q$ de $10 \cdot 0.396 = 3.96$ nats, raison pour laquelle de longs échantillons permettent de départager deux distributions bien mieux que des échantillons courts. Deuxièmement, la divergence entre deux lois conjointes est au moins égale à la divergence entre leurs marginales, car le terme conditionnel est positif d'après l'inégalité de Gibbs. Écarter une variable ne peut que rendre deux distributions plus difficiles à distinguer. Les modèles à variables latentes s'appuient sur ce fait : la divergence conjointe sur les données et les variables latentes constitue, à une constante près, l'objectif qu'ils savent calculer, et elle excède la divergence sur les seules données du terme conditionnel, qui représente l'écart de la borne inférieure de la vraisemblance marginale (:numref:`sec_mdl-latent-em-elbo`). Troisièmement, appliquer la règle de manière répétée à une séquence donne

<!--en:7bf29762-->
si bien que l'excès de perte d'un modèle autorégressif sur une séquence entière est la somme de ses excès de perte à chacune des étapes. Bien prédire chaque jeton suivant revient donc exactement à bien modéliser la séquence dans son ensemble, et la :numref:`subsec_mdl-perplexity` exploite cette décomposition pour minorer la perte de tout modèle de langage.

<!--en:996ce8b6-->
## La perte de classification

<!--en:fce7da77-->
Dans un problème de classification à $k$ classes, la cible associée à un unique exemple est la distribution one-hot concentrant toute sa masse sur l'étiquette enregistrée $y$, tandis que le modèle produit une distribution prédite $\mathbf{q} = (q_1, \ldots, q_k)$. L'entropie croisée de l':eqref:`eq_mdl-ce_def` entre ces deux lois se réduit alors à un seul terme, $-\log q_y$, qui n'est autre que la surprise du modèle face à l'étiquette observée. Moyennée sur $n$ exemples d'étiquettes $y_i$ et de prédictions $\mathbf{q}_i$, elle fournit la *perte d'entropie croisée*

<!--en:4f10b806-->
mesurée en nats. Les frameworks d'apprentissage profond calculent cette perte directement à partir des *logits* $\mathbf{z}$, les scores non normalisés dont le softmax est $\mathbf{q}$. Ils appliquent en interne un log-softmax numériquement stable, car former d'abord les probabilités peut provoquer un dépassement de capacité pour de grands logits et un soupassement vers $\log 0$ pour des logits très négatifs (:numref:`subsec_softmax-implementation-revisited` ; la :numref:`subsec_mdl-stable-softmax` établit la forme stable). Dans les sous-sections qui suivent, nous analysons ce que cette perte révèle sur le bruit dans les données, la calibration des probabilités et les cibles adoucies.

<!--en:0b39acbd-->
### La perte irréductible

<!--en:ccb51b6b-->
Au début de la section, nous nous sommes demandé jusqu'où la perte peut descendre lorsque certaines étiquettes sont fausses. Sur un jeu d'entraînement fixe, la réponse n'apprend rien : un réseau assez grand pour mémoriser le jeu de données peut s'ajuster à chaque étiquette enregistrée, y compris les fausses, et faire tendre la perte d'entraînement vers zéro. La question ne prend tout son sens que sur de nouveaux exemples que le modèle n'a jamais vus, et là, la cible one-hot ne reflète pas toute la vérité. Dans les données réelles, l'étiquette est rarement une fonction déterministe de l'entrée : une même image peut recevoir des étiquettes différentes en raison d'une ambiguïté intrinsèque ou d'erreurs d'annotation. La vérité associée à une entrée $\mathbf{x}$ est la loi conditionnelle selon laquelle son étiquette est tirée, et l'étiquette enregistrée n'en est qu'une unique réalisation.

<!--en:b8998ea3-->
Supposons que l'entrée $\mathbf{x}$ et l'étiquette $y \in \{1, \ldots, k\}$ suivent une loi conjointe, où $p(\cdot \mid \mathbf{x})$ désigne la vraie loi conditionnelle de l'étiquette et $q(\cdot \mid \mathbf{x})$ la prédiction d'un modèle quelconque. À mesure que le nombre de nouveaux exemples augmente, leur perte moyenne converge vers son espérance sur $(\mathbf{x}, y)$, que nous appelons la *perte en population*. Aucun modèle ne peut abaisser cette perte en population sous l'entropie moyenne de l'étiquette sachant l'entrée.

<!--en:ab014162-->
**Proposition (la perte irréductible de classification).** *La perte d'entropie croisée en population de tout modèle vérifie*

<!--en:5c9a8584-->
*avec égalité si et seulement si $q(\cdot \mid \mathbf{x}) = p(\cdot \mid
\mathbf{x})$ pour presque tout $\mathbf{x}$ (c'est-à-dire pour toutes les entrées hors d'un ensemble de probabilité nulle).*

<!--en:18283561-->
**Démonstration.** Conditionnons par rapport à $\mathbf{x}$. L'espérance intérieure sur $y$ est l'entropie croisée $\textrm{CE}(p(\cdot \mid \mathbf{x}), q(\cdot \mid \mathbf{x}))$, de sorte que la décomposition de l':eqref:`eq_mdl-ce_decomp` s'applique point par point en tout $\mathbf{x}$ (toutes les entropies sont finies, au plus égales à $\log k$). Prendre l'espérance extérieure sur $\mathbf{x}$ fournit l'identité annoncée. D'après l'inégalité de Gibbs, chaque terme KL est positif, et une moyenne de termes positifs ne s'annule que si et seulement si presque tous ces termes sont nuls. $\blacksquare$

<!--en:ea089feb-->
Ce plancher est l'entropie conditionnelle de l'étiquette sachant l'entrée (:numref:`subsec_mdl-joint-conditional-entropy`). C'est une propriété intrinsèque des données : aucune architecture, aucun ajout de données d'entraînement ni aucun allongement de l'entraînement ne peut l'abaisser. De tous les résultats de cette section, c'est celui qu'il faut garder à l'esprit chaque fois que vous lisez une courbe de perte. Trois cas illustrent ce qu'il implique :

<!--en:e39c5dfb-->
* Un modèle qui prédit la loi uniforme subit une entropie croisée de $\ln k$ sur chaque entrée quelles que soient les étiquettes, ce qui redonne la valeur familière de $2.30$ nats pour $k = 10$.

<!--en:1941d01f-->
* Lorsque l'étiquette est une fonction déterministe de l'entrée, chaque $H(p(\cdot \mid \mathbf{x}))$ est nulle, et un modèle parfait atteint une perte égale à $0$.

<!--en:c3aabe82-->
* Sous un bruit d'étiquetage symétrique, la classe propre est déterminée par l'entrée, tandis que l'étiquette enregistrée coïncide avec la classe propre avec probabilité $1 - \rho$ et avec chacune des $k - 1$ autres classes avec probabilité $\rho/(k-1)$. En toute entrée, l'entropie conditionnelle vaut $H = -(1-\rho)\log(1-\rho) - \rho\log\tfrac{\rho}{k-1} = H_b(\rho) + \rho\log(k-1)$. Pour $\rho = 0.1$ et $k = 10$, ce plancher vaut $0.325 + 0.220 = 0.545$ nat. Tant que $1 - \rho > \rho/(k-1)$, prédire la classe propre reste optimal, de sorte que la meilleure exactitude atteignable vaut $1 - \rho$ (ici $90\%$).

<!--en:5e6488a0-->
Avant d'exécuter la cellule suivante, prenez un instant pour deviner la perte d'un prédicteur sûr de lui qui attribue une probabilité de $0.99$ à la classe propre dans ce cadre bruité. Il voit juste neuf fois sur dix, en étant presque certain à chaque fois. Le code le compare au prédicteur uniforme et au *prédicteur de Bayes*, qui renvoie la vraie loi conditionnelle $q = p$.

<!--en:c69a5e60-->
Le prédicteur trop confiant subit une perte de $0.689$, nettement au-dessus du plancher : chaque étiquette inversée le prend par surprise, et sa grande confiance lui coûte beaucoup plus cher sur le dixième d'étiquettes inversées qu'elle ne lui rapporte sur le reste. Seul le prédicteur de Bayes atteint le plancher.

<!--en:afb0a593-->
Nous pouvons désormais répondre à la question posée en ouverture : une perte finale de $0.6$ est-elle bonne ? Sur des étiquettes propres, où le plancher est nul, $0.6$ laisse encore une large marge de progression à un meilleur modèle. Sur ces étiquettes bruitées, en revanche, elle se situe à moins de $0.06$ nat du plancher et n'en laisse presque aucune. Un palier au niveau du plancher est simplement une propriété des données ; seul un palier situé au-dessus du plancher signale une limite du modèle ou de son entraînement. Gardez à l'esprit que tout cela s'applique à de nouvelles données. Sur un jeu de validation mis de côté, une perte *inférieure* au plancher ne peut pas provenir d'un meilleur modèle, et l'exercice :exref:`ex_mdl-information-theory-label-noise-floor` demande ce qu'elle révèle en réalité.

<!--en:2439503e-->
Jusqu'ici, nous avons établi le plancher de perte pour une pénalité particulière ($-\log q_y$), pour des étiquettes one-hot non modifiées et pour des issues dénombrables. Dans la suite de cette section, nous relâchons successivement chacune de ces trois hypothèses, en examinant d'autres pénalités, des cibles adoucies et des issues réelles continues.

<!--en:b6613594-->
### Règles de score propres

<!--en:0113616e-->
Le plancher de perte n'est atteint que par les vraies probabilités conditionnelles, ce qui est exactement la propriété souhaitée si nous voulons interpréter les sorties d'un classifieur comme des probabilités. La théorie de la décision donne un nom à cette propriété. Une *règle de score* (scoring rule) associe une pénalité $S(\mathbf{q}, y)$ au fait d'annoncer le vecteur de probabilités $\mathbf{q}$ lorsque la classe $y$ se réalise effectivement. La règle est *propre* s'il est optimal d'annoncer la vérité : lorsque les étiquettes suivent $\mathbf{p}$, la pénalité espérée $\mathbb{E}_{y \sim \mathbf{p}}[S(\mathbf{q}, y)]$ est minimisée en annonçant $\mathbf{q} = \mathbf{p}$. Elle est *strictement propre* si cette annonce sincère en est l'unique minimiseur. La perte d'entropie croisée correspond au *score logarithmique* $S(\mathbf{q}, y) = -\log q_y$, et l'inégalité de Gibbs montre qu'il est strictement propre : sa pénalité espérée vaut $\textrm{CE}(\mathbf{p}, \mathbf{q})$, dont l'unique minimum est atteint en $\mathbf{q} = \mathbf{p}$.

<!--en:5459c1ec-->
Par conséquent, à l'optimum en population sur une classe de modèles assez riche pour contenir la vérité, un classifieur entraîné avec l'entropie croisée produit les vraies probabilités conditionnelles. En particulier, ses prédictions sont *calibrées* : parmi toutes les entrées pour lesquelles le modèle prédit une probabilité de $0.8$ pour une classe donnée, cette classe survient effectivement $80\%$ du temps. (En pratique, un jeu d'entraînement fini ou une classe de modèles restreinte peut néanmoins laisser un réseau entraîné mal calibré.)

<!--en:6cf3c037-->
Le score logarithmique n'est pas la seule règle de score strictement propre. Le *score de Brier*, $S(\mathbf{q}, y) = \sum_j (q_j - \mathbf{1}(j = y))^2$, est lui aussi strictement propre et, contrairement au score logarithmique, il inflige une pénalité bornée aux erreurs commises avec certitude, là où $-\log q_y$ diverge :cite:`Gneiting.Raftery.2007`. L'exercice :exref:`ex_mdl-information-theory-scoring-rule-is-strictly` calcule sa pénalité excédentaire et étudie une règle d'apparence raisonnable qui s'avère impropre.

<!--en:b3b9e624-->
### Lissage des étiquettes

<!--en:d5d86cc2-->
Jusqu'à présent, notre cible d'entraînement était l'étiquette one-hot. La remplacer par une cible adoucie modifie à la fois ce que la perte exige des logits et la position de son plancher, et il existe une raison pratique d'y recourir. Les cibles one-hot réclament quelque chose qu'une couche softmax est incapable de produire : attribuer la probabilité $1$ à la vraie classe exige que son logit dépasse infiniment tous les autres. Il en résulte que la perte n'admet aucun minimiseur fini, et que la descente de gradient ne cesse d'écarter les logits aussi longtemps que dure l'entraînement. Le *lissage des étiquettes* (label smoothing) :cite:`Szegedy.Vanhoucke.Ioffe.ea.2016` corrige ce comportement en mélangeant la cible one-hot $\mathbf{e}_y$ avec une fraction $\epsilon$ de la loi uniforme sur les $k$ classes :

<!--en:307f1981-->
Sous cette cible, la vraie classe reçoit la probabilité $1 - \epsilon +
\epsilon/k$ et chacune des autres classes reçoit $\epsilon/k$. L'objectif d'entraînement est l'entropie croisée ordinaire $\textrm{CE}(\mathbf{p}^\epsilon, \mathbf{q})$ par rapport à cette cible lissée (la même perte que dans la :numref:`sec_training_recipes`). Il atteint son minimum en $\mathbf{q} = \mathbf{p}^\epsilon$, valeur qu'un softmax réalise avec un écart fini entre le logit de la vraie classe et chaque logit concurrent :

<!--en:0285be0d-->
Pour $k = 10$ classes et $\epsilon = 0.1$, cet écart optimal entre logits vaut $\ln 91 \approx 4.51$, et la perte à l'optimum est égale à l'entropie de la cible lissée, $H(\mathbf{p}^\epsilon) = 0.500$ nat.

<!--en:ccc7fd3d-->
Il est instructif d'observer à quelle vitesse les logits dérivent en l'absence de lissage. Considérons un unique exemple dont les logits partent de zéro, mis à jour par descente de gradient avec un pas égal à $1$. Le gradient de l'entropie croisée par rapport aux logits vaut $\mathbf{q} - \mathbf{p}^\epsilon$. Avec une cible one-hot, toutes les classes erronées restent ex æquo, et chaque itération élargit l'écart $g$ entre la vraie classe et les autres de $(1 - q_y) + q_j = k/(e^g + k - 1)$, soit environ $k e^{-g}$ dès que $g$ est grand. Accroître $g$ de $k e^{-g}$ multiplie $e^g$ par $e^{k e^{-g}} \approx 1 + k e^{-g}$, ajoutant ainsi environ $k$ à $e^g$ à chaque pas. Après $t$ pas, nous attendons donc $e^g \approx kt$, soit $g \approx \ln(kt)$. L'écart ne cesse jamais de croître, bien que cette croissance soit logarithmique : multiplier le nombre de pas par dix n'ajoute que $\ln 10 \approx 2.30$. Après $10{,}000$ pas, nous attendons $g \approx \ln 10^5 \approx 11.51$. La cellule suivante exécute cette descente de gradient sans puis avec lissage.

<!--en:5b2a77f6-->
Avec des cibles one-hot, l'écart entre logits atteint $4.29$, $6.87$, $9.21$ et $11.51$. Notre approximation $\ln(kt)$ prédit $4.61$, $6.91$, $9.21$ et $11.51$ : l'écart réel démarre légèrement sous l'estimation (tant que $k e^{-g}$ reste grossier) puis coïncide à deux décimales près à partir de $1{,}000$ pas. Pendant ce temps, la perte continue de grignoter vers zéro sans jamais l'atteindre. Dans un réseau de neurones assez vaste pour mémoriser son jeu d'entraînement, cette dérive non bornée se traduit par des poids qui croissent indéfiniment et des probabilités prédites proches de $1$ sur chaque exemple d'entraînement, y compris les exemples mal étiquetés. Avec $\epsilon = 0.1$, au contraire, l'écart se stabilise à $4.51$ dès le pas $100$ et n'en bouge plus, tandis que la perte s'immobilise à $0.500$.

<!--en:977615e9-->
L'entraînement dispose désormais d'un optimum fini, mais un modèle entraîné avec lissage doit s'interpréter avec précaution. Même lorsqu'il prédit sans erreur la cible lissée, sa perte d'entraînement plafonne à $H(\mathbf{p}^\epsilon)$ plutôt qu'à zéro. De plus, ses sorties ne sont plus les vraies probabilités conditionnelles : aucune classe ne peut recevoir une probabilité supérieure à $1 - \epsilon + \epsilon/k$ (ici $0.91$). En pratique, $\epsilon = 0.1$ est le choix standard, retenu par la recette d'entraînement de la :numref:`sec_training_recipes`. L'exercice :exref:`ex_mdl-information-theory-label-smoothing` examine l'effet du lissage des étiquettes sur les logits des classes incorrectes.

<!--en:19e6ffa3-->
### Distillation de connaissances

<!--en:9ca9621d-->
Des cibles adoucies peuvent également provenir d'un autre modèle entraîné. La *distillation de connaissances* (knowledge distillation) :cite:`Hinton.Vinyals.Dean.2015` entraîne un réseau *élève* compact à imiter un réseau *enseignant* plus vaste[, approche appliquée aux modèles de langage dans la :numref:`sec_lm_distillation`]{.content-visible when-profile="staging"}. Au lieu de s'entraîner sur une étiquette one-hot, l'élève s'entraîne sur la distribution de probabilité complète produite par l'enseignant sur l'ensemble des classes. Le fait qu'un « 2 » manuscrit ressemble bien davantage à un « 7 » qu'à un « 0 » est une information qu'une étiquette one-hot efface ; elle réside dans les logits attribués par l'enseignant aux classes erronées. (L'exercice :exref:`ex_mdl-information-theory-label-smoothing` demande pourquoi un enseignant entraîné avec lissage des étiquettes transmet une moindre part de cette information.)

<!--en:052d96e4-->
Comme pour toute distribution cible fixe, la perte est minimisée lorsque l'élève reproduit la cible elle-même, si bien que la décomposition de l':eqref:`eq_mdl-ce_decomp` n'apporte rien de nouveau ici. Ce qui appelle en revanche une explication, c'est l'échelle de la perte, affectée d'un facteur qui paraît arbitraire au premier abord.

<!--en:c08a9951-->
Comme les sorties softmax d'un enseignant bien entraîné sont presque one-hot, les probabilités qu'il attribue aux classes erronées sont généralement trop infimes pour exercer une attraction notable sur l'élève. Nous *adoucissons* donc au préalable les deux distributions en divisant les logits par une *température* $\tau > 0$ avant d'appliquer le softmax :

<!--en:a6a1e311-->
Choisir $\tau > 1$ comprime les écarts entre logits et transfère de la masse de probabilité vers les classes erronées. La perte de distillation est la divergence KL entre ces distributions adoucies, multipliée par $\tau^2$ :

<!--en:7577611f-->
Cette perte s'annule si et seulement si l'élève coïncide avec l'enseignant adouci. Pour comprendre pourquoi le facteur $\tau^2$ est nécessaire, dérivons le terme KL non rééchelonné par rapport à un logit de l'élève. Seule la partie d'entropie croisée $-\sum_j p_j^{(\tau)} \log q_j^{(\tau)}$ dépend de l'élève, et la dérivée d'un log-softmax à la température $\tau$ est l'expression familière « softmax moins cible » multipliée par $1/\tau$ :

<!--en:28fdebbc-->
Chaque logit de l'élève est ainsi poussé selon l'écart entre les probabilités adoucies de l'élève et de l'enseignant pour cette classe, divisé par $\tau$.

<!--en:35d18054-->
À haute température, cet écart de probabilités se contracte lui aussi. Retrancher la moyenne des logits $\bar z$ laisse le softmax inchangé et, pour $\tau$ grand, nous pouvons développer $e^{(z_j - \bar z)/\tau} \approx 1 + (z_j - \bar z)/\tau$ au premier ordre. Comme la somme des écarts centrés $z_j - \bar z$ est nulle, le dénominateur du softmax vaut approximativement $k$, ce qui donne $\mathrm{softmax}(\mathbf{z}/\tau)_j \approx \tfrac{1}{k}\big(1 + (z_j - \bar z)/\tau\big)$. Par conséquent, $q_j^{(\tau)} - p_j^{(\tau)}$ décroît en $1/\tau$, et le gradient non rééchelonné décroît en $1/\tau^2$ :

<!--en:b5e7b760-->
Multiplier la perte par $\tau^2$ compense cette décroissance et maintient l'ordre de grandeur du gradient à peu près constant lorsque $\tau$ varie. Cette stabilité est essentielle en pratique, car la perte de distillation est rarement utilisée seule : on l'ajoute généralement, avec un poids fixe, à la perte d'entropie croisée standard sur les étiquettes dures. Sans le facteur $\tau^2$, régler $\tau$ modifierait par inadvertance la pondération relative des deux pertes. Avec ce facteur, la température contrôle uniquement la visibilité accordée aux petites probabilités attribuées par l'enseignant aux classes erronées.

<!--en:de80765b-->
Vérifions numériquement cette loi d'échelle à l'aide des logits enseignants $(5, 2, -1)$ et des logits élèves $(3, 3, 0)$. Les deux vecteurs ayant pour moyenne $2$, le produit de $\tau^2$ par le gradient doit converger vers $\tfrac13\big((1, 1, -2) - (3, 0, -3)\big) = (-0.667, 0.333, 0.333)$, vecteur de norme $0.816$. Dans la cellule ci-dessous, nous utilisons la différenciation automatique pour calculer le gradient du terme KL non rééchelonné pour cinq températures et comparons sa norme avant et après multiplication par $\tau^2$.

<!--en:b9baa118-->
Sans le facteur $\tau^2$, le gradient s'effondre : sa norme chute de $0.64$ pour $\tau = 1$ à $0.0021$ pour $\tau = 20$, soit environ trois cents fois moins, et le dernier doublement de $\tau$ la divise par environ quatre, exactement comme le prédit la loi en $1/\tau^2$. Une fois le facteur inclus, la norme reste comprise entre $0.64$ et $0.92$. Elle dépasse légèrement la limite asymptotique $0.816$, culmine vers $\tau = 5$, puis redescend lentement à une vitesse d'ordre $1/\tau$ (affichant encore $0.854$ pour $\tau = 20$). Remarquons également qu'en $\tau = 1$ la perte se réduit à la divergence KL ordinaire, et que pour un enseignant one-hot (dont l'entropie est nulle) elle retrouve la perte d'entropie croisée ordinaire, dont l'entraînement supervisé standard constitue ainsi un cas particulier.

<!--en:113ca48a-->
## Entropie et divergence KL pour les densités

<!--en:ca753667-->
Jusqu'ici, toutes les issues considérées étaient discrètes et dénombrables. Une cible de régression, en revanche, est un nombre réel décrit par une densité de probabilité, de sorte que les sommes deviennent des intégrales. La divergence KL traverse cette transition intacte, mais pas l'entropie : l'entropie continue peut devenir négative et dépend des unités dans lesquelles la variable est mesurée. Par conséquent, la perte de log-vraisemblance négative d'un modèle continu peut descendre sous zéro, et son plancher se décale dès que nous changeons l'échelle des données. Ce qui conserve un sens absolu, c'est l'excédent au-dessus du plancher et, avec lui, l'écart de perte entre deux modèles évalués sur les mêmes données. (En première lecture, vous pouvez passer ces trois sous-sections et reprendre au dernier paragraphe de la section.)

<!--en:b3cc656e-->
### Entropie différentielle

<!--en:e38956d6-->
Pour une variable aléatoire continue $X$ de densité $p$, remplacer la somme de l'entropie discrète par une intégrale fournit l'*entropie différentielle* :

<!--en:88a68453-->
Il s'agit de l'espérance de l'opposé de la log-densité ; or les valeurs d'une densité ne sont pas des probabilités : elles portent l'unité de $1/x$ et peuvent aisément dépasser $1$. Nous employons un $h$ minuscule pour distinguer l'entropie différentielle de l'entropie discrète $H$, car leurs comportements diffèrent sensiblement.

<!--en:e85bb139-->
L'exemple le plus simple suffit déjà à comprendre pourquoi. La densité uniforme sur $[0, a]$ vaut $1/a$ sur tout l'intervalle, de sorte que $h = -\int_0^a \tfrac1a \log \tfrac1a \,dx = \log a$. Pour $a = \tfrac12$, on obtient $-\ln 2 \approx -0.693$ nat, une entropie strictement négative qu'aucune loi discrète ne peut jamais présenter. Pis encore, exprimer exactement la même longueur en centimètres plutôt qu'en mètres multiplie $a$ par $100$ et ajoute $\ln 100 \approx 4.61$ nats à $h$, alors même que l'incertitude sous-jacente n'a nullement changé.

<!--en:463498b7-->
Un décalage de même nature survient lors de tout changement de variable régulier. Si $y = g(x)$ est inversible de dérivée $g'$, la densité de $Y$ en $g(x)$ vaut $p_X(x)/\lvert g'(x)\rvert$, et par conséquent

<!--en:16e0f1db-->
Pour un vecteur aléatoire $\mathbf{x} \in \mathbb{R}^n$, tant la définition que cette règle de transformation conservent exactement la même forme, en remplaçant l'intégrale par une intégrale sur $\mathbb{R}^n$ et $\lvert g'\rvert$ par la valeur absolue du déterminant jacobien $\lvert\det \partial g/\partial \mathbf{x}\rvert$. Dilater une variable augmente son entropie différentielle, tandis que la contracter la fait descendre sans borne inférieure. Comme nous l'établirons à la :numref:`subsec_mdl-gaussian-max-entropy`, une gaussienne d'écart-type $\sigma$ a pour entropie différentielle $h = \tfrac12 \log(2\pi e \sigma^2)$, quantité qui devient négative dès que $\sigma < (2\pi e)^{-1/2} \approx 0.24$.

<!--en:e477902f-->
Heureusement, la divergence KL ne partage pas cette sensibilité aux unités. Si nous appliquons le même changement de variables à la densité des données $p$ et à la densité du modèle $q$, toutes deux sont divisées par le même facteur jacobien, lequel se simplifie dans le rapport $p/q$. La divergence KL est donc invariante par reparamétrage inversible. Pour deux densités uniformes $p_1$ sur $[0, a_1]$ et $p_2$ sur $[0, a_2]$ avec $a_1 \le a_2$, par exemple, $\int p_1 \log(p_1/p_2)\,dx = \log(a_2/a_1)$ : pour $a_1 = \tfrac12$ et $a_2 = 1$, cela vaut $\ln 2 \approx 0.693$ nat, que la mesure soit effectuée en mètres ou en centimètres. L'entropie croisée $-\mathbb{E}_P[\log q]$ utilisée pour entraîner un modèle continu est décalée de la même constante que $h$ ; comme cette constante ne dépend pas du modèle, tant les gradients que le minimiseur demeurent inchangés. Dès que $h(p)$ est finie, la décomposition de l':eqref:`eq_mdl-ce_decomp` reste valable en remplaçant $H$ par $h$, de sorte que le maximum de vraisemblance pour les densités minimise bien $D_{\textrm{KL}}(p\|q_{\boldsymbol\theta})$ à l'échelle de la population.

<!--en:0de1c3a5-->
Notons par ailleurs que l'entropie différentielle n'est pas simplement la limite de l'entropie discrète sous un découpage de plus en plus fin. Partitionnons la droite réelle en cellules de largeur $\Delta$, et notons $X_\Delta$ l'indice de la cellule qui contient $X$. Pour un point $x_i$ situé dans la cellule $i$, $P(X_\Delta = i) \approx p(x_i)\Delta$, et

<!--en:995c2b26-->
dès que $p$ est suffisamment régulière pour que les sommes de Riemann convergent vers les intégrales correspondantes (par exemple lorsque $p$ est continue et que $p$ ainsi que $p \log p$ sont intégrables au sens de Riemann). L'entropie discrète $H(X_\Delta)$ elle-même diverge en $\log(1/\Delta)$, car une grille plus fine exige toujours davantage de questions oui/non, et $h(X)$ représente le décalage fini qui subsiste une fois cette croissance retranchée. Pour la densité uniforme sur $[0, 1]$ avec $\Delta = \tfrac18$, les huit cellules sont équiprobables, si bien que $H_2(X_\Delta) = 3$ bits et $\log_2 \Delta = -3$, dont la somme vaut $0 = h$. L'exercice :exref:`ex_mdl-information-theory-quantized-entropy` démontre cette limite et la vérifie numériquement sur une loi gaussienne.

<!--en:772dd800-->
### Divergence KL entre lois gaussiennes

<!--en:29339f9e-->
Lorsqu'un modèle de régression prédit un nombre réel accompagné de son incertitude, il produit le plus souvent une loi gaussienne : une moyenne et une variance. Comparer un tel modèle aux données, ou comparer deux modèles gaussiens entre eux, requiert la divergence KL entre deux gaussiennes, qui possède une expression analytique remarquablement simple. Pour $P = \mathcal{N}(\mu_1, \sigma_1^2)$ et $Q = \mathcal{N}(\mu_2, \sigma_2^2)$,

<!--en:44fe2e47-->
Cette formule associe le logarithme du rapport des écarts-types à la variance de $P$ et au carré de l'écart des moyennes, tous deux rapportés à la variance $\sigma_2^2$ du modèle. Comme le garantit l'inégalité de Gibbs, elle est positive et ne s'annule que lorsque $\mu_1 = \mu_2$ et $\sigma_1 = \sigma_2$. Elle est en outre manifestement asymétrique, puisque $\sigma_1$ et $\sigma_2$ y interviennent de façons distinctes. L'exercice :exref:`ex_mdl-information-theory-gaussian-kl` établit directement cette expression à partir de la définition.

<!--en:1472a758-->
Commençons par le cas le plus simple : un décalage unité de la moyenne à variances égales, $P = \mathcal{N}(0, 1)$ et $Q = \mathcal{N}(1, 1)$. La formule se réduit alors à $(\mu_1 - \mu_2)^2/(2\sigma^2) = \tfrac12$ nat dans un sens comme dans l'autre. Faisons maintenant différer les variances : prenons $P = \mathcal{N}(0, 1)$ et $Q = \mathcal{N}(0, 4)$, soit $\sigma_2 = 2$. La substitution donne $D_{\textrm{KL}}(P\|Q) = \ln 2 + \tfrac18 - \tfrac12 \approx 0.318$ nat, tandis que le sens inverse donne $D_{\textrm{KL}}(Q\|P) = -\ln 2 + 2 - \tfrac12 \approx 0.807$ nat, soit plus de $2.5$ fois davantage.

<!--en:91cb02d2-->
La :numref:`fig_mdl-kl-integrand` révèle l'origine de chacune de ces deux divergences. Dans les deux sens, l'intégrande change de signe en $|x| = (8 \ln 2/3)^{1/2} \approx 1.36$, là où les deux densités se croisent. Dans le panneau (a), le modèle large explique des données étroites : il est trop surpris au cœur de la distribution ($|x| < 1.36$, contribuant pour $+0.424$) et légèrement moins surpris que la vérité dans les queues (contribuant pour $-0.106$). Dans le panneau (b), le modèle étroit doit expliquer des données larges : le cœur contribue pour $-0.240$, tandis que les queues, où le modèle étroit attribue une probabilité infime à des issues qui surviennent bel et bien, apportent une lourde contribution de $+1.046$.

<!--en:746d7dbb-->
![Origine de la divergence KL entre $\mathcal{N}(0,1)$ et $\mathcal{N}(0,4)$. (a) La loi étroite expliquée par le modèle large : un cœur positif et des queues légèrement négatives totalisent $0.318$ nat. (b) La loi large expliquée par le modèle étroit : les queues, où le modèle étroit attribue peu de probabilité, apportent $1.05$ nat face à un cœur de $-0.24$, pour un total de $0.807$. Le changement de signe a lieu en $|x| = 1.36$ dans les deux sens.](../img/mdl-it-kl-integrand.svg)

<!--en:ae0a3365-->
Un modèle étroit est bien plus surpris par des données larges qu'un modèle large ne l'est par des données étroites. De manière générale, la divergence KL pénalise sévèrement un modèle dès que surviennent des issues qu'il avait pratiquement exclues, mais reste indulgente lorsqu'il se contente d'étaler un surplus de probabilité sur des régions dépourvues de données. Les conséquences de cette asymétrie lorsqu'il s'agit d'ajuster des modèles génératifs dans un sens plutôt que dans l'autre font l'objet de la :numref:`sec_mdl-fwd-vs-rev-kl`.

<!--en:843e8264-->
La définition suggère également un procédé général pour estimer une divergence KL en l'absence de formule analytique : tirer des échantillons selon $P$ et calculer la moyenne de $\log p(x) - \log q(x)$. Comme nous nous appuierons plus loin sur de telles estimations par échantillonnage, il vaut la peine d'en vérifier la précision sur ce couple gaussien. La cellule suivante implémente à la fois la formule exacte et l'estimateur de Monte-Carlo assorti de son erreur type.

<!--en:757f5f39-->
Pour le décalage de moyenne, nous pouvons prédire à l'avance la précision de l'estimateur. Le log-rapport s'écrit $\log p(x) - \log q(x) = \tfrac12 - x$, de variance égale à $1$ sous $P$, si bien que la moyenne sur $n = 2 \cdot 10^5$ échantillons présente une erreur type de $1/\sqrt{n} = 0.0022$.

<!--en:30101f12-->
Pour le couple de variances différentes, en revanche, les deux sens ne sont pas aussi faciles à estimer l'un que l'autre. Au signe près, tous deux prennent la moyenne de la même fonction, $\ln 2 - \tfrac38 x^2$, mais l'un échantillonne la gaussienne étroite tandis que l'autre échantillonne la gaussienne large, sous laquelle $x^2$ fluctue quatre fois plus. Estimons les trois divergences pour le vérifier.

<!--en:b2eb0f54-->
Les erreurs types s'établissent à $0.0022$, $0.0012$ et $0.0047$, et chaque estimation tombe à quelques erreurs types de la valeur analytique. Remarquons que le sens qui échantillonne la gaussienne large est quatre fois plus bruité que son inverse, ce qui signifie qu'il exige seize fois plus d'échantillons pour atteindre la même précision. Le panneau (b) de la :numref:`fig_mdl-kl-integrand` en donne la raison : l'essentiel de cette divergence provient des queues, là où le log-rapport est grand et où les échantillons se font rares. Nous retrouverons exactement cette difficulté d'échantillonnage, à une tout autre échelle, dans la :numref:`sec_mdl-mi-estimation`.

<!--en:4b8f970a-->
### Entropie maximale et loi gaussienne

<!--en:e4c863ce-->
Sur un ensemble fini, la loi uniforme maximise l'incertitude. Quelle densité sur la droite réelle joue le même rôle ? En l'absence de toute contrainte, aucune : nulle densité ne peut être uniforme sur $\mathbb{R}$ tout entier, et étirer une densité élève son entropie différentielle sans limite. Supposons en revanche que nous fixions les deux moments qu'annonce un modèle gaussien, la moyenne $\mu$ et la variance $\sigma^2$. Parmi toutes les densités possédant ces deux moments, la gaussienne est celle dont l'entropie différentielle est la plus grande. En ce sens précis, un modèle de bruit gaussien est celui qui fait le moins d'hypothèses : il s'engage sur une moyenne et une variance, et sur rien d'autre.

<!--en:bc1a80ec-->
La démonstration reprend trait pour trait notre argument en une ligne pour le majorant uniforme, à une nuance près. Dans le cas discret, $-\log u(x) = \log k$ était constant sur toutes les issues, de sorte que toute loi $P$ présentait la même entropie croisée $\log k$ vis-à-vis du modèle uniforme. Ici, notons $\varphi$ la densité gaussienne de moyenne $\mu$ et de variance $\sigma^2$. Sa surprise $-\log \varphi(x) = \tfrac{1}{2}\log(2\pi\sigma^2) + \tfrac{(x-\mu)^2}{2\sigma^2}$ n'est plus constante, mais c'est une fonction quadratique de $x$, et l'espérance d'une forme quadratique ne dépend de $P$ qu'à travers les deux moments que nous avons fixés. Pour toute densité $P$ de moyenne $\mu$ et de variance $\sigma^2$,

<!--en:5046add7-->
Fait remarquable, l'entropie croisée vers $\varphi$ ne dépend pas de la densité $P$ (parmi celles ayant ces moments) qui a engendré les données. En posant $P = \varphi$, l'entropie croisée se réduit à l'entropie, de sorte que cette constante n'est autre que l'entropie différentielle propre de la gaussienne, c'est-à-dire l'expression analytique citée plus haut. Pour toute autre densité $P$ partageant les mêmes moments, la décomposition de l':eqref:`eq_mdl-ce_decomp` (avec $h$ au lieu de $H$) et l'inégalité de Gibbs donnent

<!--en:13244b51-->
avec égalité si et seulement si $P = \mathcal{N}(\mu, \sigma^2)$. (Si $h(P) = -\infty$, l'inégalité est trivialement vérifiée.) L'écart dans cette borne, $D_{\textrm{KL}}(P\|\varphi)$, admet en outre une interprétation directe : c'est l'excès de perte subi par le meilleur modèle gaussien possible lorsque les données ne sont pas gaussiennes (exercice :exref:`ex_mdl-information-theory-gaussian-excess`).

<!--en:fdf340d7-->
Les lois uniforme et gaussienne constituent deux manifestations d'un même principe général. Chaque fois que la surprise d'une densité candidate possède la même espérance constante sous toutes les lois vérifiant les contraintes imposées, cette candidate maximise l'entropie parmi l'ensemble de ces lois. La :numref:`subsec_mdl-max-entropy-derivation` établit ce résultat en toute généralité pour des contraintes portant sur l'espérance de statistiques arbitraires, auquel cas les lois maximisantes forment une famille exponentielle. La loi géométrique sur les entiers naturels $\{0, 1, 2, \ldots\}$ en offre un troisième exemple : sa surprise étant affine par rapport à l'issue, elle maximise l'entropie parmi toutes les lois sur les entiers naturels de moyenne fixée.

<!--en:e665849e-->
Prenons un instant de recul pour mesurer ce qui reste en suspens. Plus haut, le modèle discret $Q'$ attribuait une probabilité nulle à une issue qui survenait effectivement, rendant sa divergence KL infinie ; la gaussienne étroite de la :numref:`fig_mdl-kl-integrand` s'en approchait, accumulant l'essentiel de sa divergence dans des queues qu'elle avait presque exclues. Or un modèle génératif qui transforme quelques nombres aléatoires en une image concentre toute sa masse de probabilité sur une fine surface plongée dans l'espace des pixels. Si les données réelles ne reposent pas exactement sur cette surface, la divergence KL est infinie, que la surface passe tout près des données ou à des kilomètres. La :numref:`sec_mdl-divergences-distances` montre que toute divergence construite à partir du rapport de densités $p/q$ souffre de cette même cécité, et la :numref:`sec_mdl-test-functions-transport` développe des mesures de comparaison capables malgré tout de distinguer le proche du lointain. Une seconde question se pose plus immédiatement encore. Plus haut, nous avons compté des questions oui/non et les avons interprétées comme des mots de code binaires, mais uniquement pour une source dyadique dont les surprises étaient des nombres entiers de bits. La :numref:`sec_mdl-coding-compression` construit des codes pour des sources quelconques et examine jusqu'à quel point un compresseur réel peut s'approcher de l'entropie.

<!--en:30ac03ff-->
## Résumé

<!--en:5e2d16a0-->
Une perte d'entropie croisée mesure la surprise moyenne d'un modèle sur les données. Elle se décompose en l'entropie des données, qu'aucun modèle ne peut abaisser, augmentée de la divergence KL des données vers le modèle, laquelle, en vertu de l'inégalité de Gibbs, n'est jamais négative et ne s'annule que pour la vraie distribution. Toute valeur de perte doit donc s'apprécier au regard de son plancher irréductible, l'entropie conditionnelle de l'étiquette sachant l'entrée, que seules les vraies probabilités conditionnelles peuvent atteindre sur de nouvelles données. Ce plancher est nul lorsque l'entrée détermine l'étiquette de manière unique, et vaut $H_b(\rho) + \rho \log(k-1)$ en présence d'un bruit d'étiquetage symétrique de taux $\rho$.

<!--en:638f85df-->
Exprimée en bits, l'entropie d'une source finie est égale au nombre moyen de questions oui/non nécessaires pour identifier une issue (à une question près) et vaut au plus $\log_2 k$ pour $k$ issues. Adoucir les cibles déplace l'optimum : le lissage des étiquettes crée un écart optimal fini entre logits assorti d'un plancher de perte strictement positif, tandis que la distillation de connaissances ajuste un enseignant adouci, le facteur $\tau^2$ maintenant constante l'échelle des gradients lorsque la température varie. Pour des densités continues, l'entropie différentielle peut être négative et se décale avec les unités de mesure, tandis que la divergence KL et le minimiseur de l'entropie croisée demeurent tous deux invariants.

<!--en:2294243a-->
## Exercices

<!--en:fe1ed2af-->
1. **Unicité de l'auto-information.** ● Montrez que l'auto-information est unique à un facteur d'échelle près : si une fonction strictement décroissante $I(p)$ sur $(0, 1]$ vérifie $I(1) = 0$ et $I(p_1 p_2) = I(p_1) + I(p_2)$ pour tous $p_1, p_2 \in (0, 1]$, alors $I(p) = -c \log p$ pour une certaine constante $c > 0$. Travaillez avec la fonction $g(t) = I(e^{-t})$ pour $t \geq 0$.
   :exlabel:`ex_mdl-information-theory-show-that-self-information`

<!--en:d24c9049-->
1. [code] **Le plancher de bruit sur les étiquettes.** Les étiquettes sur $k$ classes sont correctes avec probabilité $1-\rho$ et suivent sinon la loi uniforme sur les $k-1$ autres classes, indépendamment de l'entrée.
    1. Supposons que l'étiquette propre soit une fonction déterministe de l'entrée. Montrez que l'entropie croisée en population de tout classifieur est au moins égale à $H_b(\rho) + \rho\log(k-1)$, que la prédiction optimale est la loi conditionnelle bruitée elle-même, et que l'exactitude optimale vaut $1-\rho$ dès que $1 - \rho > \rho/(k-1)$.
    1. Évaluez ce plancher pour $k = 10$ et $\rho = 0.05, 0.1, 0.2$.
    1. Un collègue annonce une perte de validation de $0.40$ nat sur un jeu de données à 10 classes dont on sait que chaque découpage comporte $10\%$ d'un tel bruit. Énumérez les explications possibles, en précisant lesquelles sont exclues par le plancher et lesquelles ne le sont pas.
    1. Entraînez la régression softmax de la :numref:`sec_softmax_scratch` sur Fashion-MNIST après avoir inversé de cette manière $10\%$ des étiquettes d'entraînement et de test. Comparez la perte de test à $0.545$ et l'exactitude de test à $90\%$. L'écart est important. Quelle hypothèse de la question (a) Fashion-MNIST met-il en défaut, qu'ajoute l'erreur propre du modèle linéaire, et comment pourriez-vous estimer le plancher qui s'applique réellement ?
   :exlabel:`ex_mdl-information-theory-label-noise-floor`

<!--en:89192a16-->
1. **Autres règles de score.** Une règle de score $S(\mathbf{q}, y)$ est strictement propre si la pénalité espérée $\mathbb{E}_{y \sim \mathbf{p}}[S(\mathbf{q}, y)]$ admet $\mathbf{q} = \mathbf{p}$ pour unique minimiseur. Pour le score logarithmique, cette propriété n'est autre que l'inégalité de Gibbs.
    1. Montrez que le score de Brier espéré, pour $S(\mathbf{q}, y) = \sum_j (q_j - \mathbf{1}(j = y))^2$, excède le score de Brier espéré de l'annonce sincère de $\|\mathbf{q} - \mathbf{p}\|^2$, de sorte que le score de Brier est strictement propre :cite:`Gneiting.Raftery.2007`.
    1. Le score linéaire $S(\mathbf{q}, y) = -q_y$ récompense la probabilité attribuée à la classe observée. Quelle annonce minimise sa pénalité espérée ? Le score linéaire est-il propre ? Qu'annonce un classifieur entraîné avec ce score pour une entrée dont l'étiquette est la classe $1$ avec probabilité $0.6$ et la classe $2$ avec probabilité $0.4$ ?
   :exlabel:`ex_mdl-information-theory-scoring-rule-is-strictly`

<!--en:67265319-->
1. **Lissage des étiquettes sur des entrées ambiguës.** ● Le lissage des étiquettes entraîne le modèle avec la cible de l':eqref:`eq_mdl-label-smoothing-target`.
    1. Dans la loi d'entraînement, une entrée $\mathbf{x}$ porte l'étiquette $y$ avec probabilité $p(y \mid \mathbf{x})$. Montrez que la perte lissée espérée pour cette entrée est minimisée par $\mathbf{q}^*(\cdot \mid \mathbf{x}) = (1 - \epsilon)\,
       p(\cdot \mid \mathbf{x}) + \tfrac{\epsilon}{k}\mathbf{1}$. Comment retrouver $p(\cdot \mid \mathbf{x})$ à partir de $\mathbf{q}^*$ ? Quelle est la plus grande probabilité que le minimiseur puisse attribuer à une classe ?
    1. Pour un exemple de logits $\mathbf{z}$ avec $\mathbf{q} = \mathrm{softmax}(\mathbf{z})$, le gradient de $\textrm{CE}(\mathbf{p}^\epsilon, \mathbf{q})$ par rapport à $z_j$ vaut $q_j - p^\epsilon_j$. Pour $\epsilon > 0$, montrez que tous les logits des classes erronées sont égaux en tout point stationnaire.
    1. Avec des cibles one-hot ($\epsilon = 0$), le gradient par rapport au logit d'une classe erronée vaut $q_j$, et la perte n'admet aucun point stationnaire. Montrez que la descente de gradient sur les logits d'un unique exemple réduit tout de même l'écart entre les logits de deux classes erronées, et expliquez pourquoi cette réduction s'arrête à mesure que $q_y \to 1$. Dans un réseau, les logits de tous les exemples sont calculés à partir de caractéristiques partagées. Quelles différences entre les logits des classes erronées peuvent dès lors survivre à un entraînement avec $\epsilon = 0$ ? Pourquoi un entraînement avec $\epsilon > 0$ les élimine-t-il ?
    1. :citet:`Muller.Kornblith.Hinton.2019` observent que des enseignants entraînés avec lissage des étiquettes produisent de moins bons élèves sous la perte de distillation de l':eqref:`eq_mdl-distill-loss`. Expliquez cette observation à l'aide des résultats des questions (b) et (c).
   :exlabel:`ex_mdl-information-theory-label-smoothing`

<!--en:720a9793-->
1. [code] **Distillation à haute température.** ● :citet:`Hinton.Vinyals.Dean.2015` affirment à la sous-section 2.1 de leur article qu'à haute température, la distillation se ramène à ajuster les logits centrés au sens des moindres carrés.
    1. Écrivez $q_j = p_j(1 + u_j)$, de sorte que $\sum_j p_j u_j = 0$, et développez $D_{\textrm{KL}}(\mathbf{p} \| \mathbf{q}) = -\sum_j p_j \log(1 + u_j)$ au second ordre pour obtenir

       $$
       D_{\textrm{KL}}(\mathbf{p} \| \mathbf{q}) =
       \frac{1}{2}\sum_j \frac{(q_j - p_j)^2}{p_j}
       + O\big(\|\mathbf{q} - \mathbf{p}\|^3\big).
       $$

       Combinez ce développement avec l'approximation à grand $\tau$ de $\mathrm{softmax}(\mathbf{z}/\tau)$ établie à la :numref:`subsec_mdl-distillation` pour montrer que, lorsque $\tau \to \infty$,

       $$
       \tau^2 D_{\textrm{KL}}\big(\mathbf{p}^{(\tau)} \,\|\, \mathbf{q}^{(\tau)}\big)
       \to \frac{1}{2k} \sum_{j=1}^k
       \Big(\big(z^{\textrm{stu}}_j - \bar z^{\textrm{stu}}\big)
       - \big(z^{\textrm{tea}}_j - \bar z^{\textrm{tea}}\big)\Big)^2.
       $$

    1. Évaluez $\tau^2 D_{\textrm{KL}}(\mathbf{p}^{(\tau)} \| \mathbf{q}^{(\tau)})$ pour $\tau = 1, 2, 5, 10, 100$ avec les logits `z_tea` $= (5, 2, -1)$ et `z_stu` $= (3, 3, 0)$ de la :numref:`subsec_mdl-distillation`, et comparez les résultats à la limite théorique.
    1. À basse température, quels logits de l'enseignant n'ont pratiquement aucune influence sur la perte ? :citet:`Hinton.Vinyals.Dean.2015` font valoir que cela peut constituer aussi bien un avantage qu'un inconvénient. Donnez un argument dans chaque sens, en vous appuyant sur l'effet du propre entraînement par entropie croisée de l'enseignant sur ces logits.
   :exlabel:`ex_mdl-information-theory-distillation-high-temperature`

<!--en:bd46fede-->
1. [code] **Entropie quantifiée face à l'entropie différentielle.** Soit $X$ une variable de densité $p$, et soit $X_\Delta$ l'indice de la cellule $[i\Delta, (i+1)\Delta)$ qui contient $X$.
    1. Montrez que $H(X_\Delta) + \log \Delta \to h(X)$ lorsque $\Delta \to 0$ dès lors que $p$ est continue et que $p$ ainsi que $p \log p$ sont intégrables au sens de Riemann. Écrivez $P(X_\Delta = i) = p(x_i)\Delta$ pour un certain $x_i$ de la cellule, en appliquant le théorème de la moyenne pour les intégrales.
    1. Vérifiez cette limite à la main pour la densité uniforme sur $[0, 1]$ avec $\Delta = \tfrac18$. Que se passe-t-il pour une largeur de cellule qui ne divise pas $1$, telle que $\Delta = 0.3$ ?
    1. Calculez numériquement $H(X_\Delta) + \log \Delta$ pour $X \sim \mathcal{N}(0, 1)$ avec $\Delta = 0.5, 0.1, 0.01$, en utilisant la fonction de répartition gaussienne pour évaluer les probabilités des cellules, et comparez le résultat à $h = \tfrac12\log(2\pi e) \approx 1.4189$ nat. (Pour $\Delta = 0.5$, vous devriez obtenir $1.4292$.)
    1. Pourquoi $H(X_\Delta)$ diverge-t-elle elle-même lorsque $\Delta \to 0$ ? Une cible de régression est discrétisée en cellules de largeur $\Delta$ et prédite par un classifieur softmax. Vers quelle grandeur sa perte tend-elle dans le meilleur des cas, et que faut-il lui ajouter avant de pouvoir la comparer à l'opposé de la log-densité d'un modèle continu ?
   :exlabel:`ex_mdl-information-theory-quantized-entropy`

<!--en:9851aa0d-->
1. **Divergence KL gaussienne.** Soit $P = \mathcal{N}(\mu_1, \sigma_1^2)$.
    1. Établissez l'expression analytique de l':eqref:`eq_mdl-gaussian_kl` en développant $\mathbb{E}_{x\sim P}[\log p(x) - \log q(x)]$ et en utilisant $\mathbb{E}_{x \sim P}[x] = \mu_1$ ainsi que $\mathbb{E}_{x\sim P}[(x-\mu_1)^2] = \sigma_1^2$.
    1. Soit $Q$ la gaussienne de moyenne $\mu_1 + \delta$ et d'écart-type $\sigma_1 e^{\eta}$. Développez $D_{\textrm{KL}}(P\|Q)$ et $D_{\textrm{KL}}(Q\|P)$ au second ordre en $\delta$ et $\eta$. À quel ordre les deux sens commencent-ils à différer ?
    1. Évaluez l'approximation du second ordre pour $P = \mathcal{N}(0, 1)$ et $Q = \mathcal{N}(0, 4)$, puis comparez-la aux valeurs exactes $0.318$ et $0.807$ nat des deux sens.
   :exlabel:`ex_mdl-information-theory-gaussian-kl`

<!--en:ad8edede-->
1. **L'excès de perte d'un modèle gaussien.** Un modèle de régression prédit une loi gaussienne $\mathcal{N}(m, s^2)$ pour une cible dont la densité $P$ a pour moyenne $\mu$, pour variance $\sigma^2$ et possède une entropie différentielle finie.
    1. Montrez que $\textrm{CE}(P, \mathcal{N}(m, s^2))$ atteint son minimum en $m = \mu$ et $s^2 = \sigma^2$, et que ce meilleur modèle gaussien excède le plancher $h(P)$ de $D_{\textrm{KL}}(P\|\varphi) = h(\varphi) - h(P)$, où $\varphi$ désigne la densité de $\mathcal{N}(\mu, \sigma^2)$.
    1. Évaluez cet excès pour la densité uniforme sur $[0, a]$, de variance $a^2/12$, ainsi que pour la densité de Laplace $\tfrac{1}{2b} e^{-|x|/b}$, de variance $2b^2$ et d'entropie différentielle $1 + \log(2b)$. (Vous devriez trouver environ $0.176$ et $0.072$ nat.)
    1. Aucune de ces deux valeurs ne dépend du paramètre d'échelle $a$ ou $b$. Expliquez pourquoi sans calcul, à partir de ce qu'établit la :numref:`subsec_mdl-differential-entropy` au sujet d'un changement d'unités.
    1. La gaussienne possédant la plus grande entropie à variance donnée, aucune densité n'a un plancher plus élevé. Existe-t-il également un excès maximal ? Considérez des densités qui se concentrent au voisinage des deux points $\mu \pm \sigma$. Que dit votre réponse au sujet d'un modèle gaussien ajusté à une cible présentant deux modes bien séparés ?
   :exlabel:`ex_mdl-information-theory-gaussian-excess`

<!--en:0846e3a3-->
[Discussions](https://d2l.discourse.group/t/1104)

<!--en:231af68f-->
Entropie, entropie croisée et divergence KL<br>**auto-information · entropie de Shannon · inégalité de Gibbs · perte irréductible · lissage des étiquettes · distillation**

<!--en:2747c0b4-->
::: {.slide title="Que signifient réellement les valeurs d'une courbe de perte ?"}

<!--en:d0ab186a-->
[Motivation et question centrale]{.kicker}

<!--en:bf6b1c51-->
- **Référence non entraînée à 10 classes ($\ln 10 \approx 2.30$ nats) :** une prédiction uniforme ($q_j = 1/10$) engendre $2.30$ nats de surprise par exemple.

<!--en:31b00edb-->
- **Planchers propre et bruité ($0$ contre $0.545$ nat) :** des étiquettes déterministes propres ont un plancher nul $0$, tandis qu'un bruit symétrique de $10\%$ sur les étiquettes crée un plancher irréductible $H(Y \mid X) = 0.545$ nat.

<!--en:b1547b3b-->
- **Diagnostiquer les paliers :** un palier à $0.60$ nat est médiocre sur des étiquettes propres, mais se situe à $0.055$ nat de l'optimum de Bayes sous $10\%$ de bruit d'étiquetage.

<!--en:214ee31a-->
::: {.slide title="L'auto-information quantifie la surprise d'un événement"}

<!--en:ea40a500-->
[Auto-information]{.kicker}

<!--en:153b9b66-->
Quelle quantité d'information gagne-t-on en observant une issue $x$ de probabilité $p(x)$ ?

<!--en:352711ee-->
- **Les trois axiomes de Shannon :**
  1. Un événement certain ($p = 1$) n'apporte aucune surprise : $I(1) = 0$.
  2. Les événements plus rares apportent strictement plus de surprise : $I(p)$ décroît avec $p$.
  3. Les événements indépendants ont des surprises additives : $I(p_1 p_2) = I(p_1) + I(p_2)$.

<!--en:7b8c6f2f-->
- **Unique solution mathématique :** à un facteur d'échelle près (la base du logarithme), la seule fonction vérifiant ces axiomes est l'**auto-information** (ou *surprise*) :
  $$I(x) = -\log p(x)$$

<!--en:c4e40c65-->
- **Unités :** la base $e$ mesure l'information en **nats** ; la base $2$ la mesure en **bits** ($1\text{ bit} = \ln 2 \approx 0.693\text{ nats}$).

<!--en:4982250d-->
::: {.slide title="Calculer la surprise à toutes les échelles : 52 ! cartes"}

<!--en:76cb8e63-->
[L'auto-information en pratique]{.kicker}

<!--en:8af76847-->
La surprise croît logarithmiquement, du simple lancer de pièce aux vastes espaces combinatoires, sans dépassement de capacité :

<!--en:78135b6e-->
| Observation sur un paquet battu | Probabilité $p(x)$ | Surprise en nats ($-\ln p$) | Surprise en bits ($-\log_2 p$) |

<!--en:ea9e5a05-->
| « Je vois une carte » (événement certain) | $1$ | $0.00$ | $0.00$ |

<!--en:1bf22cbf-->
| « Je vois un cœur » (1 couleur sur 4) | $1/4$ | $\ln 4 \approx 1.39$ | $2.00$ |

<!--en:6a4cd7d0-->
| « C'est le trois de pique » (1 sur 52) | $1/52$ | $\ln 52 \approx 3.95$ | $5.70$ |

<!--en:26a23c69-->
| Ordre complet du paquet entier de 52 cartes | $1/52!$ | $\ln \Gamma(53) \approx 156.36$ | $225.58$ |

<!--en:b46e4dba-->
::: {.slide title="L'entropie de Shannon est l'auto-information espérée"}

<!--en:423e0ace-->
[Entropie discrète]{.kicker}

<!--en:6b02d1b8-->
Pour une variable aléatoire discrète $X \sim P$ de probabilités $p_i$, l'**entropie de Shannon** est la surprise espérée :

<!--en:269bc5a8-->
- **Convention de probabilité nulle ($0\log 0 = 0$) :** les événements impossibles contribuent pour zéro à la surprise espérée.

<!--en:15ad163d-->
- **Domaine et invariance :** $0 \le H(P) \le \log k$ ($0$ ssi déterministe, $\log k$ ssi uniforme), ne dépendant que de $\mathbf{p}$ et jamais de la valeur des issues.

<!--en:c92fdd5a-->
::: {.slide title="Sens opérationnel : questions oui/non optimales"}

<!--en:b6e6576d-->
[Entropie et codes binaires]{.kicker}

<!--en:3ba89a05-->
Sur un ensemble fini, $H_2(P)$ en bits compte le nombre moyen de questions oui/non nécessaires à une stratégie optimale pour identifier une issue :

<!--en:1c681f23-->
- **La source dyadique :** soit $P = (\tfrac12, \tfrac14, \tfrac18, \tfrac18)$ sur quatre symboles $\{a, b, c, d\}$, dont les surprises valent $(1, 2, 3, 3)$ bits.

<!--en:7f743b89-->
- **Stratégie de questionnement adaptative :** demander d'abord *« Est-ce $a$ ? »* (réglant le jeu dans $50\%$ des cas en $1$ question), puis *« Est-ce $b$ ? »*, puis *« Est-ce $c$ ? »* (produisant les mots de code `1`, `01`, `001`, `000`) :
  $$\mathbb{E}[\text{questions}] = \tfrac12 \cdot 1 + \tfrac14 \cdot 2 + \tfrac18 \cdot 3 + \tfrac18 \cdot 3 = 1.75\text{ bits} = H_2(P)$$

<!--en:fbbbc818-->
::: {.slide title="Entropie conjointe, entropie conditionnelle et règle de chaînage"}

<!--en:a3dae932-->
[Couples et séquences]{.kicker}

<!--en:e267c4e6-->
Comme $\log p(x, y) = \log p(x) + \log p(y \mid x)$, le passage à l'espérance décompose additivement l'incertitude conjointe :

<!--en:17e36b1d-->
- **Règle de chaînage autorégressive sur une séquence :** $H(X_1, \ldots, X_n) = \sum_{i=1}^n H(X_i \mid X_{<i})$.

<!--en:89cf9a72-->
- **Vérification sur la source dyadique :** demander *« Est-ce $a$ ? »* consomme $H_2(X) = 1.00$ bit et laisse $H_2(Y \mid X) = \tfrac12(0) + \tfrac12(1.5) = 0.75$ bit, soit un total de $1.75$ bit.

<!--en:3184a07a-->
::: {.slide title="Entropie binaire et majorant uniforme"}

<!--en:f9b6fa37-->
[Entropie discrète maximale]{.kicker}

<!--en:d9f7276e-->
Quelle incertitude maximale une variable aléatoire discrète à $k$ issues peut-elle présenter ?

<!--en:b446d1c2-->
- **Fonction d'entropie binaire :** pour une pièce de Bernoulli donnant pile avec probabilité $p \in [0, 1]$ :
  $$H_b(p) = -p \log p - (1-p)\log(1-p)$$

<!--en:a7152e61-->
- **Concavité stricte et maximum :** $H_b(p)$ s'annule aux extrémités déterministes $p \in \{0, 1\}$ et atteint son unique maximum pour une pièce équilibrée $p = \tfrac12$, où $H_b(\tfrac12) = \ln 2 \approx 0.693$ nat ($1$ bit).

<!--en:08faf7e5-->
- **Plafond général à $k$ issues :** toute loi $P$ sur $k$ issues vérifie $H(P) \le \log k$, avec égalité si et seulement si $P$ est uniforme ($p_i = 1/k$).

<!--en:36d8d4ed-->
::: {.slide title="La divergence KL mesure le surcroît moyen de surprise"}

<!--en:09699190-->
[Divergence de Kullback-Leibler]{.kicker}

<!--en:1f496139-->
Soient des données tirées selon la vraie loi $P$, dont les probabilités sont évaluées à l'aide d'un modèle $Q$. La **divergence KL** (ou *entropie relative*) mesure la moyenne sous $P$ du surcroît de surprise :

<!--en:26c4dd28-->
- **Sens opérationnel en bits :** $D_{\textrm{KL}}^{(2)}(P \| Q)$ est le nombre moyen de questions oui/non *supplémentaires* par symbole qu'entraîne une stratégie de questionnement conçue pour $Q$ lorsque les issues suivent en réalité $P$.

<!--en:ec1ea8fa-->
- **Calcul détaillé sur le couple fil conducteur :** pour $P = (0.6, 0.3, 0.1)$ et $Q = (0.2, 0.5, 0.3)$ :
  $$D_{\textrm{KL}}(P \| Q) = 0.6 \ln\frac{0.6}{0.2} + 0.3 \ln\frac{0.3}{0.5} + 0.1 \ln\frac{0.1}{0.3} = 0.659 - 0.153 - 0.110 = 0.396\text{ nats}$$

<!--en:132a9c8a-->
- **Asymétrie intrinsèque :** inverser les rôles de la vérité et du modèle donne $D_{\textrm{KL}}(Q \| P) = 0.365\text{ nats} \neq D_{\textrm{KL}}(P \| Q)$.

<!--en:309abea8-->
::: {.slide title="Asymétrie de KL et pénalité de probabilité nulle"}

<!--en:2889fd05-->
[La divergence KL en code]{.kicker}

<!--en:d3ce88e9-->
Si $q'(x) = 0$ là où $p(x) > 0$, la surprise $-\log q'(x)$ est infinie et $D_{\textrm{KL}}(P \| Q') = +\infty$ :

<!--en:b27a8d8d-->
**Pourquoi un softmax ne produit jamais zéro :** comme $e^{z_j} > 0$ pour tout logit fini $z_j$, un classifieur softmax garantit $q_j > 0$ partout et évite ainsi une perte KL infinie.

<!--en:6ccb87ee-->
::: {.slide title="Inégalité de Gibbs : aucun modèle ne bat la vérité"}

<!--en:2a08e6cc-->
[Théorème fondamental]{.kicker}

<!--en:47c40450-->
Pour toutes lois $P$ et $Q$, l'**inégalité de Gibbs** énonce que $D_{\textrm{KL}}(P \| Q) \ge 0$, avec égalité ssi $P = Q$ :

<!--en:7c4015cb-->
- **Étape de Jensen :** la concavité stricte de $\log$ donne $-\mathbb{E}_P[\log(q/p)] \ge -\log\mathbb{E}_P[q/p] = -\log Q(\textrm{supp}\,P) \ge 0$.

<!--en:96b1bc61-->
- **Condition d'égalité :** la concavité stricte impose $q(x)/p(x) = 1$ sur tout $\textrm{supp}\,P$, d'où $P = Q$.

<!--en:e950ac5b-->
::: {.slide title="Deux corollaires immédiats de l'inégalité de Gibbs"}

<!--en:db351716-->
[Majorant uniforme et conditionnement]{.kicker}

<!--en:cf547a8c-->
L'inégalité de Gibbs établit en une seule ligne chacune deux propriétés fondamentales de l'entropie :

<!--en:3c783b04-->
- **1. La loi uniforme maximise l'entropie discrète ($H(P) \le \log k$) :**
  comparer toute loi $P$ sur $k$ issues à la loi uniforme $U = (1/k, \ldots, 1/k)$ :
  $$0 \le D_{\textrm{KL}}(P \| U) = \sum_{i=1}^k p_i \log\frac{p_i}{1/k} = \log k - H(P) \implies H(P) \le \log k$$

<!--en:8bb3fb03-->
- **2. Le conditionnement n'augmente jamais l'entropie en moyenne ($H(Y \mid X) \le H(Y)$) :**
  comparer la loi conjointe $p_{X,Y}$ au produit indépendant des marginales $p_X p_Y$ :
  $$H(Y) - H(Y \mid X) = \mathbb{E}_{p_{X,Y}}\!\left[\log\frac{p(x, y)}{p(x)p(y)}\right] = D_{\textrm{KL}}(p_{X,Y} \,\|\, p_X p_Y) \ge 0$$
  *(Remarque : une réalisation particulière $X = x$ peut tout de même vérifier $H(Y \mid X = x) > H(Y)$, par exemple lorsqu'un indicateur rare $X=1$ révèle qu'une pièce par ailleurs déterministe est équilibrée.)*

<!--en:4387eed4-->
::: {.slide title="L'entropie croisée se décompose en entropie plus divergence KL"}

<!--en:0b7af27d-->
[Décomposition de la perte]{.kicker}

<!--en:76c7f62f-->
L'**entropie croisée** de $P$ vers $Q$ est la surprise moyenne éprouvée par $Q$ sur des données tirées selon $P$ :

<!--en:f0122dde-->
- **Décomposition additive exacte :** ajouter et retrancher $\log p(x)$ dans $\textrm{CE}(P, Q) = -\mathbb{E}_P[\log q(x)]$ donne :
  $$\textrm{CE}(P, Q) = H(P) + D_{\textrm{KL}}(P \| Q)$$

<!--en:23de2e96-->
- **Pourquoi le MV minimise KL :** comme l'entropie des données $H(P)$ ne dépend pas des paramètres $\boldsymbol{\theta}$ du modèle, minimiser $\textrm{CE}(P, Q_{\boldsymbol{\theta}})$ revient exactement à minimiser $D_{\textrm{KL}}(P \| Q_{\boldsymbol{\theta}})$.

<!--en:13897af5-->
- **Exemples fil conducteur :** sur $(P, Q)$, $1.294 = 0.898 + 0.396$ nat ; sur la source dyadique face à la loi uniforme $U$, $2.00 = 1.75 + 0.25$ bits.

<!--en:36ed8790-->
::: {.slide title="Classification à encodage one-hot et log-softmax stable"}

<!--en:2ea46926-->
[Perte de classification supervisée]{.kicker}

<!--en:1014f8e1-->
En classification à $k$ classes, comment la formule générale d'entropie croisée devient-elle la perte d'entraînement ?

<!--en:ebf33364-->
- **Perte sur un seul exemple :** pour une étiquette observée $y \in \{1, \ldots, k\}$, la cible empirique est le vecteur one-hot $\mathbf{e}_y$, de sorte que $\textrm{CE}(\mathbf{e}_y, \mathbf{q}) = -\sum_{j=1}^k \mathbf{1}(j = y)\log q_j = -\log q_y$.

<!--en:412b6af3-->
- **Log-vraisemblance négative empirique sur le jeu de données :** la moyenne sur $n$ exemples d'entraînement $\{(\mathbf{x}_i, y_i)\}_{i=1}^n$ donne :
  $$\mathcal{L}_{\textrm{CE}} = -\frac{1}{n}\sum_{i=1}^n \log q_{i, y_i}$$

<!--en:13badb2c-->
- **Stabilité numérique par LogSumExp :** former d'abord $q_j = e^{z_j}/\sum_\ell e^{z_\ell}$ provoque un dépassement de capacité pour de grands logits et un soupassement vers $\log 0 = -\infty$ pour des logits très négatifs. Les frameworks décalent par $m = \max_\ell z_\ell$ directement dans l'espace logarithmique :
  $$\log q_y = (z_y - m) - \log \sum_{\ell=1}^k e^{z_\ell - m}$$

<!--en:94d3803f-->
::: {.slide title="Le plancher irréductible de la perte de classification"}

<!--en:e64ac5df-->
[Décomposition de la perte en population]{.kicker}

<!--en:6090a944-->
Sur de nouveaux exemples de test $(\mathbf{x}, y) \sim P$, l'entropie croisée en population se scinde en l'entropie conditionnelle des étiquettes augmentée de la divergence KL espérée :

<!--en:452e0aa6-->
- **Unique optimum global :** atteint $H(Y \mid X)$ ssi $q(\cdot \mid \mathbf{x}) = p(\cdot \mid \mathbf{x})$ presque partout.

<!--en:6db37113-->
- **Plancher sous bruit symétrique (taux $\rho$, $k$ classes) :** $H(Y \mid X) = H_b(\rho) + \rho\log(k - 1)$.

<!--en:adfa136f-->
::: {.slide title="Bruit symétrique sur les étiquettes et coût de l'excès de confiance"}

<!--en:a1ecbdd8-->
[Exemple détaillé : 10 % de bruit sur les étiquettes]{.kicker}

<!--en:55195f9c-->
Avec $k = 10$ classes et un bruit d'étiquetage $\rho = 0.1$, le plancher vaut $H_b(0.1) + 0.1 \ln 9 = 0.325 + 0.220 = 0.545$ nat. Comparer trois prédicteurs sur cette loi de test bruitée :

<!--en:d99dbb04-->
**Pourquoi l'excès de confiance nuit :** un classifieur prédisant $0.99$ sur la classe propre atteint l'exactitude maximale possible de $90\%$, mais subit une perte de $0.689$ nat car chaque étiquette inversée ($10\%$ des cas) inflige $-\ln(0.01/9) = 6.80$ nats de surprise.

<!--en:da17232c-->
::: {.slide title="Règles de score strictement propres et calibration"}

<!--en:20e5bbeb-->
[Théorie de la décision et calibration]{.kicker}

<!--en:24b153a2-->
- **Règle de score strictement propre :** une pénalité $S(\mathbf{q}, y)$ dont le score espéré $\mathbb{E}_{y \sim \mathbf{p}}[S(\mathbf{q}, y)]$ admet pour unique minimum l'annonce sincère $\mathbf{q} = \mathbf{p}$ (garantissant des probabilités calibrées).

<!--en:450a208e-->
- **Score logarithmique ($-\log q_y$) :** l'excédent par rapport à la vérité vaut $D_{\textrm{KL}}(\mathbf{p} \| \mathbf{q}) \ge 0$ ; diverge lorsque $q_y \to 0$, pénalisant sévèrement les erreurs commises avec certitude.

<!--en:f643e758-->
- **Score de Brier ($\sum_j(q_j - \mathbf{1}_{j=y})^2$) :** l'excédent par rapport à la vérité vaut $\|\mathbf{q} - \mathbf{p}\|_2^2 \ge 0$ ; reste borné par $2$ même lorsque $q_y = 0$.

<!--en:be2d474a-->
::: {.slide title="Le lissage des étiquettes crée un écart optimal fini"}

<!--en:a1a64269-->
[Cibles adoucies]{.kicker}

<!--en:4887a82b-->
Avec des cibles one-hot ($\mathbf{e}_y$), atteindre $q_y = 1$ exige un écart infini entre logits $z_y - z_j \to \infty$, entraînant une croissance non bornée des poids et un excès de confiance. Le **lissage des étiquettes** mélange $\mathbf{e}_y$ avec une masse uniforme $\epsilon \in (0, 1)$ :

<!--en:d89249ab-->
- **Écart optimal fini entre logits :** minimiser $\textrm{CE}(\mathbf{p}^\epsilon, \mathbf{q})$ impose $q_y = 1 - \epsilon + \epsilon/k$ et $q_j = \epsilon/k$ ($j \neq y$), ce que le softmax réalise pour un écart fini :
  $$z_y - z_j = \log\frac{1 - \epsilon + \epsilon/k}{\epsilon/k} = \log\!\left(1 + \frac{k(1 - \epsilon)}{\epsilon}\right)$$

<!--en:a768790a-->
- **Valeurs concrètes ($k = 10, \epsilon = 0.1$) :** l'écart optimal entre logits vaut $\ln 91 \approx 4.51$, la probabilité prédite maximale est plafonnée à $0.91$, et la perte d'entraînement se stabilise à $H(\mathbf{p}^\epsilon) = 0.500$ nat au lieu de $0$.

<!--en:b35c6005-->
::: {.slide title="Dérive des logits sous cibles one-hot ou cibles lissées"}

<!--en:1edfba85-->
[Dynamique des gradients]{.kicker}

<!--en:2d529053-->
Par descente de gradient sur un exemple ($\nabla_{\mathbf{z}} \textrm{CE} = \mathbf{q} - \mathbf{p}^\epsilon$), une cible one-hot ($\epsilon = 0$) élargit l'écart $g_t$ entre logits de $\approx k e^{-g_t}$ par itération, causant une dérive logarithmique $g_t \approx \ln(kt)$, tandis que $\epsilon = 0.1$ bloque l'écart à $\ln 91 = 4.51$ :

<!--en:4d8f3e7d-->
::: {.slide title="Distillation de connaissances et mise à l'échelle par température"}

<!--en:20e325c8-->
[Distillation enseignant-élève]{.kicker}

<!--en:aeb207dd-->
En **distillation de connaissances**, un réseau élève compact $\mathbf{z}^{\textrm{stu}}$ apprend à reproduire l'information implicite contenue dans les probabilités attribuées aux classes erronées par un enseignant, en adoucissant les deux lois par une température $\tau > 0$ :

<!--en:a6111841-->
- **Pourquoi multiplier par $\tau^2$ ?** Le gradient de la divergence non rééchelonnée $D_{\textrm{KL}}(\mathbf{p}^{(\tau)} \| \mathbf{q}^{(\tau)})$ par rapport au logit élève $z_j^{\textrm{stu}}$ vaut $\frac{1}{\tau}(q_j^{(\tau)} - p_j^{(\tau)})$.

<!--en:719c4e82-->
- **Développement de Taylor à haute température ($\tau \gg 1$) :** développer $\mathrm{softmax}(\mathbf{z}/\tau)_j \approx \frac{1}{k}(1 + \frac{z_j - \bar{z}}{\tau})$ montre que l'écart de probabilités décroît en $1/\tau$, de sorte que le gradient non rééchelonné décroît en $1/\tau^2$ :
  $$\frac{\partial}{\partial z_j^{\textrm{stu}}} D_{\textrm{KL}}\!\left(\mathbf{p}^{(\tau)} \,\|\, \mathbf{q}^{(\tau)}\right) \approx \frac{1}{k\tau^2}\Big(\big(z_j^{\textrm{stu}} - \bar{z}^{\textrm{stu}}\big) - \big(z_j^{\textrm{tea}} - \bar{z}^{\textrm{tea}}\big)\Big)$$

<!--en:e2f2149f-->
::: {.slide title="Vérifier en code la mise à l'échelle du gradient par τ²"}

<!--en:8d8183a3-->
[Calcul numérique en distillation]{.kicker}

<!--en:ec627a5b-->
Sans le facteur $\tau^2$, faire passer $\tau$ de $1$ à $20$ réduit la norme du gradient de distillation d'un facteur $300\times$ (de $0.64$ à $0.0021$) ; multiplier par $\tau^2$ maintient l'amplitude du gradient stable au voisinage de la limite d'appariement des logits centrés :

<!--en:40154215-->
::: {.slide title="L'entropie différentielle se décale avec les unités de coordonnées"}

<!--en:005cc84b-->
[Variables aléatoires continues]{.kicker}

<!--en:87af9b7f-->
Pour une variable aléatoire continue $X$ de densité $p(x)$, l'**entropie différentielle** est $h(X) = -\int p(x)\log p(x)\,dx$. Contrairement à l'entropie discrète $H(X)$, l'entropie différentielle n'est ni positive ni invariante d'échelle :

<!--en:61995073-->
- **Valeurs négatives et sensibilité aux unités :** pour $X \sim \mathrm{Unif}[0, a]$, $p(x) = 1/a$ donne $h(X) = \log a$. En $a = \tfrac12\text{ m}$, $h(X) = -\ln 2 \approx -0.693$ nat ; exprimer la même longueur en centimètres ($a = 50\text{ cm}$) ajoute $\ln 100 \approx 4.61$ nats.

<!--en:b41ed89e-->
- **Loi de changement de variables :** sous tout difféomorphisme $\mathbf{y} = g(\mathbf{x})$, le jacobien décale $h$ :
  $$h(g(\mathbf{X})) = h(\mathbf{X}) + \mathbb{E}\big[\log |\det Dg(\mathbf{X})|\big]$$

<!--en:5d73723f-->
- **Limite de quantification et invariance de KL :** discrétiser $X$ en cellules de largeur $\Delta$ donne $H(X_\Delta) + \log \Delta \to h(X)$ lorsque $\Delta \to 0$. Dans $D_{\textrm{KL}}(P \| Q) = \int p(x)\log\frac{p(x)}{q(x)}\,dx$, les jacobiens se simplifient dans le rapport $p/q$, si bien que **la divergence KL est totalement invariante par changement d'échelle des coordonnées**.

<!--en:0bf88c1c-->
::: {.slide title="Divergence KL entre lois gaussiennes univariées"}

<!--en:abb8289b-->
[Formule analytique et asymétrie des queues]{.kicker}

<!--en:3442f48a-->
La comparaison de deux lois gaussiennes $P = \mathcal{N}(\mu_1, \sigma_1^2)$ et $Q = \mathcal{N}(\mu_2, \sigma_2^2)$ admet une expression analytique exacte :

<!--en:b4b97bcb-->
- **Formule exacte de la divergence KL gaussienne :**
  $$D_{\textrm{KL}}(P \| Q) = \log\frac{\sigma_2}{\sigma_1} + \frac{\sigma_1^2 + (\mu_1 - \mu_2)^2}{2\sigma_2^2} - \frac{1}{2}$$

<!--en:8b5e1fef-->
- **Modèle large face à des données étroites :** $D_{\textrm{KL}}(\mathcal{N}(0, 1) \| \mathcal{N}(0, 4)) = \ln 2 + \tfrac18 - \tfrac12 \approx 0.318$ nat.

<!--en:9c3ee9ef-->
- **Modèle étroit face à des données larges :** $D_{\textrm{KL}}(\mathcal{N}(0, 4) \| \mathcal{N}(0, 1)) = -\ln 2 + 2 - \tfrac12 \approx 0.807$ nat ($2.5\times$ plus élevée en raison de la forte surprise dans les queues pour $|x| > 1.36$).

<!--en:af8b22e8-->
::: {.slide title="Estimation de KL par Monte-Carlo et entropie maximale"}

<!--en:0c49d67f-->
[Variance d'échantillonnage et optimalité gaussienne]{.kicker}

<!--en:1ecd928f-->
Estimer $D_{\textrm{KL}}(P \| Q)$ à partir de $n = 2 \times 10^5$ échantillons est $4\times$ plus bruité lorsqu'on échantillonne la gaussienne large ($16\times$ plus d'échantillons requis à précision égale), car la divergence réside dans les queues peu peuplées :

<!--en:e599512c-->
**Théorème d'entropie maximale gaussienne :** comme la surprise gaussienne $-\log \varphi(x) = \tfrac12\log(2\pi\sigma^2) + \frac{(x-\mu)^2}{2\sigma^2}$ est quadratique, $\textrm{CE}(P, \varphi) = \tfrac12\log(2\pi e\sigma^2) = h(\varphi)$ pour *toute* densité $P$ de moyenne $\mu$ et de variance $\sigma^2$. Ainsi $h(P) = h(\varphi) - D_{\textrm{KL}}(P \| \varphi) \le \tfrac12\log(2\pi e\sigma^2)$, avec égalité si et seulement si $P = \mathcal{N}(\mu, \sigma^2)$.

<!--en:6d441018-->
::: {.slide title="Vérification des acquis : entropie, planchers de bruit et unités"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:8a68ba3a-->
Effectuer ces trois calculs de diagnostic :

<!--en:75723d69-->
1. **Référence non entraînée :** quelle perte d'entropie croisée un classifieur uniforme fraîchement initialisé affiche-t-il sur $3$ classes en nats, et sur $10$ classes en bits ?

<!--en:5bbf3a9e-->
2. **Perte de validation suspecte :** sur un jeu de données à 10 classes dont chaque découpage comporte $20\%$ de bruit d'étiquetage symétrique, quel est le plancher irréductible de perte en population ? Que faut-il conclure si un collègue annonce une perte de validation de $0.40$ nat ?

<!--en:47905f59-->
3. **Changement d'échelle de cibles continues :** la taille des adultes suit approximativement une loi gaussienne d'écart-type $\sigma = 0.07\text{ m}$. Qu'advient-il de l'entropie différentielle $h(X)$ et de $D_{\textrm{KL}}(P \| Q)$ lorsque les tailles sont converties en centimètres ?

<!--en:557b98b6-->
**Réponses :**

<!--en:570cf6c8-->
1. **Référence non entraînée :** $\ln 3 \approx 1.10\text{ nats}$ pour $3$ classes ; $\log_2 10 = \frac{\ln 10}{\ln 2} \approx 3.32\text{ bits}$ ($2.30\text{ nats}$) pour $10$ classes.

<!--en:2b8467bc-->
2. **Plancher de bruit :** $H_b(0.2) + 0.2\ln 9 = 0.500 + 0.439 = 0.940\text{ nats}$ (exactitude maximale $80\%$). Une perte de validation de $0.40 < 0.940$ ne peut pas provenir d'un meilleur modèle : elle trahit une fuite de données ou des étiquettes de validation nettoyées.

<!--en:727f5886-->
3. **Unités :** en mètres, $h = \tfrac12\ln(2\pi e) + \ln 0.07 = 1.42 - 2.66 = -1.24\text{ nats}$. La conversion en centimètres multiplie $\sigma$ par $100$, ajoutant $\ln 100 = 4.61\text{ nats}$ pour donner $+3.36\text{ nats}$, tandis que $D_{\textrm{KL}}(P \| Q)$ reste totalement inchangée.

<!--en:ce4150a6-->
::: {.slide title="Résumé : grandeurs de théorie de l'information"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:4f747513-->
| Grandeur | Définition mathématique | Domaine et invariance | Rôle en apprentissage profond |

<!--en:96643d3c-->
| **Auto-information** | $I(x) = -\log p(x)$ | $[0, \infty]$ ; additive sur événements indépendants | Perte de log-vraisemblance négative par exemple |

<!--en:f2ee06ff-->
| **Entropie discrète** | $H(P) = -\sum_{i=1}^k p_i \log p_i$ | $[0, \log k]$ ; maximale pour la loi uniforme $U$ | Plancher irréductible $H(Y \mid X)$ ; nombre espéré de questions |

<!--en:74edb845-->
| **Entropie différentielle** | $h(P) = -\int p(x)\log p(x)\,dx$ | $(-\infty, \infty)$ ; décalée de $\mathbb{E}[\log|\det Dg|]$ | Maximum gaussien $\tfrac12\log(2\pi e\sigma^2)$ à variance fixée |

<!--en:41a5a6e6-->
| **Divergence KL** | $D_{\textrm{KL}}(P \| Q) = \mathbb{E}_P[\log(p/q)]$ | $[0, \infty]$ ; $0 \iff P = Q$ ; invariante d'échelle | Surcroît de surprise ; pénalité de désaccord du modèle |

<!--en:ac8a245c-->
| **Entropie croisée** | $\textrm{CE}(P, Q) = H(P) + D_{\textrm{KL}}(P \| Q)$ | $[H(P), \infty]$ ; score logarithmique strictement propre | Objectif d'entraînement standard des classifieurs et LLM |

<!--en:dda6b1e2-->
| **Lissage des étiquettes** | $\mathbf{p}^\epsilon = (1-\epsilon)\mathbf{e}_y + (\epsilon/k)\mathbf{1}$ | Écart optimal entre logits $\log(1 + k(1-\epsilon)/\epsilon)$ | Empêche la dérive non bornée des logits et l'excès de confiance |

<!--en:ab9390b1-->
| **Perte de distillation** | $\tau^2 D_{\textrm{KL}}(\mathbf{p}^{(\tau)} \| \mathbf{q}^{(\tau)})$ | Échelle de gradient en $\mathcal{O}(1)$ pour tout $\tau > 0$ | Transfère l'information des classes erronées de l'enseignant |
