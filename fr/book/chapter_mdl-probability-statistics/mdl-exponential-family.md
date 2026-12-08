<!--en:8bc79012-->
# La famille exponentielle

<!--en:2b826c43-->
La régression linéaire, la régression logistique et la régression softmax minimisent chacune une fonction de perte différente. Pourtant, lorsque nous dérivons ces pertes par rapport aux poids du modèle, toutes trois livrent très exactement la même règle d'entraînement : l'entrée multipliée par la différence entre la prédiction et l'observation. Lorsque trois calculs en apparence distincts convergent vers une même formule, une structure unique se cache généralement en dessous. Le catalogue de la :numref:`sec_mdl-distributions`, où l'espérance et la variance de chaque loi semblaient exiger leur propre astuce algébrique, éveille le même soupçon.

<!--en:87ff74cf-->
Reprenons la pièce de monnaie qui sert de fil conducteur à ce chapitre, tombée sur face 9 fois en 13 lancers. L'estimation naturelle de son biais est $9/13\approx0.69$. Si nous ajustons un modèle de régression logistique réduit à un seul biais sur ces mêmes 13 lancers, il aboutit à $9/13$ par une voie détournée : sa couche finale calcule la *log-cote* (log-odds) $\log(9/4)\approx0.81$, puis une fonction sigmoïde ramène ce nombre à $9/13$. Pourquoi faire ce détour par la log-cote au lieu de travailler directement avec la probabilité ?

<!--en:eabb1d2a-->
Une seule idée résout ces deux énigmes. Presque toutes les distributions de notre catalogue peuvent s'écrire sous une unique forme canonique, dans laquelle les paramètres n'interviennent qu'à travers l'exponentielle d'une combinaison linéaire de quelques statistiques des données. Les lois dotées de cette structure forment la *famille exponentielle*, et pour une pièce de monnaie, le paramètre logé dans l'exposant est précisément la log-cote. Fait remarquable, quatre propriétés centrales découlent de cette seule écriture : l'espérance et la variance ne sont autres que les deux premières dérivées d'une même fonction ; le maximum de vraisemblance devient un problème d'optimisation convexe dont le gradient vaut toujours prédiction moins observation ; le softmax émerge automatiquement dès que nous modélisons des étiquettes de classe ; et une distribution a priori de même forme se met à jour par simple addition de comptages.

<!--en:07fb0f7f-->
Pour l'apprentissage profond, la deuxième propriété constitue le résultat central, et c'est la première qui la démontre (:numref:`subsec_mdl-moment-matching` et :numref:`subsec_mdl-glm`). Ensemble, elles nous indiquent quelle fonction de perte associer à un nouveau type d'étiquette, tel qu'un comptage, et dans quels cas un ajustement par maximum de vraisemblance n'admet aucune solution finie, comme lorsqu'une pièce tombe sur face à chaque lancer. Deux parties de cette section peuvent être laissées de côté en première lecture : l'établissement par entropie maximale (:numref:`subsec_mdl-max-entropy-derivation`), qui explique d'où provient la forme exponentielle, et les déductions parallèles du softmax à partir de choix bruités et de la physique statistique.

<!--en:c1b046d8-->
## Une même forme pour de nombreuses lois

<!--en:2db131ca-->
Commençons par la loi la plus simple de notre catalogue, un seul lancer de pièce, et réécrivons-la jusqu'à faire apparaître la log-cote d'elle-même. Ce bref calcul algébrique nous montrera l'allure que doit revêtir la forme générale.

<!--en:3b52c6d0-->
### La loi de Bernoulli sous forme exponentielle

<!--en:b576acb9-->
Une pièce de biais $p$ tombe sur face ($x=1$) avec la probabilité $p$ et sur pile ($x=0$) avec la probabilité $1-p$. À la section précédente, nous avions réuni les deux cas en une seule expression, $p^x(1-p)^{1-x}$. Pour voir comment le résultat $x$ et le paramètre $p$ interagissent, prenons le logarithme et regroupons les termes qui contiennent $x$ :

<!--en:b91082d3-->
Remarquez avec quelle netteté les deux rôles se séparent : l'issue n'intervient qu'à travers $x$ multiplié par la log-cote $\log\frac{p}{1-p}$, tandis que le second terme ne dépend que de $p$. Donnons un nom à la log-cote, $\eta=\log\frac{p}{1-p}$, et réécrivons le second terme en fonction de $\eta$. En résolvant par rapport à $p$, on obtient $p=e^\eta/(1+e^\eta)$, d'où $1-p=1/(1+e^\eta)$ et $\log(1-p)=-\log(1+e^\eta)$. En repassant à l'exponentielle des deux côtés, il vient

<!--en:1ef41930-->
La probabilité de la pièce s'écrit désormais comme l'exponentielle d'une fonction linéaire de $x$, diminuée d'un terme qui ne dépend pas du tout de $x$. Ce second terme est simplement le normalisateur : les deux poids non normalisés valent $e^{0}=1$ et $e^\eta$, et leur somme est $1+e^\eta$.

<!--en:f9561e8e-->
Trois ingrédients de cette expression reviendront tout au long de la section. La *statistique* $T(x)=x$ est la part du résultat qui compte. Le *paramètre naturel* $\eta$ la multiplie ; pour la loi de Bernoulli, c'est la log-cote, également appelée *logit*. Enfin, la *fonction de log-partition* (log-partition function) $A(\eta)=\log(1+e^\eta)$ est le logarithme de la constante de normalisation, fonction que vous reconnaîtrez peut-être sous le nom de *softplus*. En relisant à rebours notre substitution précédente,

<!--en:0cc4b161-->
La sigmoïde de la régression logistique n'est donc rien d'autre que l'application qui ramène le paramètre naturel de la pièce à sa moyenne. Personne n'a eu besoin de l'inventer.

<!--en:4e89b38b-->
Pour notre fil conducteur, le biais empirique $9/13$ correspond au paramètre naturel

<!--en:42a0731c-->
et la sigmoïde le ramène aussitôt à sa valeur : $\operatorname{sigmoid}(\log\frac94)=\frac{9/4}{1+9/4}=\frac{9}{13}$. Nous verrons sous peu pourquoi $\hat\eta$ est l'estimation du maximum de vraisemblance de la log-cote, et ce que la courbure de la perte autour de $\hat\eta$ nous révèle sur l'incertitude de cette estimation.

<!--en:536cf90c-->
### Définition et membres de la famille

<!--en:86e7a195-->
Notre réécriture de la loi de Bernoulli comportait trois rouages : une statistique des données, un paramètre qui la multiplie et une constante de normalisation. En généralisant à plusieurs statistiques simultanément, tout en autorisant un poids fixe indépendant des paramètres sur chaque issue, on obtient un gabarit unique qui englobe l'essentiel de notre catalogue.

<!--en:18de9a23-->
Une famille de distributions est une *famille exponentielle* si sa fonction de masse de probabilité ou sa densité de probabilité peut s'écrire

<!--en:df4eb014-->
Sous cette forme, les données et les paramètres n'interagissent qu'à travers le produit scalaire $\boldsymbol\eta^\top T(\mathbf x)$. La *mesure de base* $h(\mathbf x)\ge0$ attribue à chaque issue un poids fixe indépendant des paramètres, et l'ensemble où $h>0$ définit le support de la distribution. Les *paramètres naturels* $\boldsymbol\eta\in\mathbb R^d$ sont les paramètres ajustables, et les *statistiques suffisantes* $T(\mathbf x)\in\mathbb R^d$ sont les caractéristiques des données qu'ils multiplient. La *fonction de log-partition* est le logarithme de la constante de normalisation,

<!--en:f677e5c1-->
avec une intégrale pour les densités continues et une somme pour un $\mathbf x$ discret. En termes simples, $A$ est la constante qui fait en sorte que l'intégrale ou la somme de l':eqref:`eq_mdl-exp_family` vaille un, et les paramètres naturels admissibles sont ceux pour lesquels $A(\boldsymbol\eta)$ est finie. La loi de Bernoulli correspond au cas particulier $h(x)=1$, $T(x)=x$ et $A(\eta)=\log(1+e^\eta)$.

<!--en:47709c82-->
Pourquoi les caractéristiques $T(\mathbf x)$ sont-elles dites *suffisantes* ? Parce qu'elles renferment tout ce que les données peuvent nous apprendre sur $\boldsymbol\eta$. Pour $n$ observations indépendantes, la vraisemblance conjointe se factorise en

<!--en:9bd2ca60-->
Les paramètres ne touchent aux données qu'à travers la somme $\sum_i T(\mathbf x_i)$. Deux jeux de données partageant la même somme produisent des vraisemblances qui ne diffèrent que par un facteur constant indépendant de $\boldsymbol\eta$, et conduisent donc aux mêmes estimations des paramètres. Pour une pièce, cette somme est simplement le nombre total de faces. N'importe quelle permutation des 13 lancers a la même probabilité sous tout biais ; dès lors que nous savons que 9 lancers ont donné face, l'ordre dans lequel ils sont apparus n'apporte plus rien sur la pièce.

<!--en:146d02a0-->
L'identification terme à terme avec l':eqref:`eq_mdl-exp_family` permet de reconnaître rapidement les autres membres de la famille. Pour une loi de Poisson d'intensité $\lambda$, la probabilité de $k$ événements s'écrit $\frac{\lambda^k e^{-\lambda}}{k!}=\frac{1}{k!}\exp(k\log\lambda-\lambda)$, où l'on lit directement $h(k)=1/k!$, $T(k)=k$, $\eta=\log\lambda$ et $A(\eta)=e^\eta=\lambda$. Une gaussienne de moyenne et de variance inconnues exige deux statistiques. En développant le carré dans l'exposant et en regroupant les termes en $x$ et en $x^2$, on obtient

<!--en:ff94da24-->
d'où $T(x)=(x,x^2)^\top$ et $h(x)=1/\sqrt{2\pi}$. Remarquez que le second paramètre naturel doit être strictement négatif : lorsque $\eta_2<0$, le facteur $e^{\eta_2 x^2}$ assure la décroissance rapide des queues de la gaussienne, tandis que pour $\eta_2\ge0$ l'intégrale de normalisation définissant $A$ diverge. Le :numref:`tab_mdl-exp-family-members` rassemble ces lois ainsi que plusieurs autres membres usuels.

<!--en:cfaffde1-->
:Membres de la famille exponentielle. Sur chaque ligne, la probabilité ou la densité s'écrit $h(\mathbf x)\exp(\boldsymbol\eta^\top T(\mathbf x)-A(\boldsymbol\eta))$ ; la loi binomiale suppose fixé le nombre d'épreuves $n$ et la loi de Laplace le paramètre de position $\mu$.

<!--en:a55d4b51-->
| distribution | $h(\mathbf x)$ | $T(\mathbf x)$ | $\boldsymbol\eta$ | $A(\boldsymbol\eta)$ |

<!--en:8db143d3-->
| Bernoulli($p$) | $1$ | $x$ | $\log\frac{p}{1-p}$ | $\log(1+e^\eta)$ |

<!--en:dc56212e-->
| Binomiale($n,p$) | $\binom nx$ | $x$ | $\log\frac{p}{1-p}$ | $n\log(1+e^\eta)$ |

<!--en:21b7fc9d-->
| Poisson($\lambda$) | $1/k!$ | $k$ | $\log\lambda$ | $e^\eta$ |

<!--en:8c9ad817-->
| Catégorielle, $\mathbf y$ one-hot | $1$ | $\mathbf y$ | logits $\mathbf z$ | $\log\sum_k e^{z_k}$ |

<!--en:bbbfc8e0-->
| Exponentielle($\lambda$) | $1$ pour $x\ge0$ | $x$ | $-\lambda$ | $-\log(-\eta)$ |

<!--en:0ee9af8a-->
| Laplace($\mu,b$) | $1$ | $\lvert x-\mu\rvert$ | $-1/b$ | $\log(-2/\eta)$ |

<!--en:9ec2eb22-->
La ligne catégorielle exprime les probabilités de classe au moyen des logits, faisant ainsi émerger le softmax, dont nous étudierons les origines à la :numref:`subsec_mdl-softmax-origins`. Deux autres membres vivent en dimension supérieure : la gaussienne multivariée, de statistiques suffisantes $\mathbf x$ et $\mathbf x\mathbf x^\top$ et de paramètres naturels $\boldsymbol\Sigma^{-1}\boldsymbol\mu$ et $-\frac12\boldsymbol\Sigma^{-1}$, ainsi que la loi multinomiale à nombre de tirages fixé. Gardez à l'esprit que la répartition entre $h$, $\boldsymbol\eta$ et $T$ n'est pas unique. La seule redondance qui comptera par la suite se trouve sur la ligne catégorielle : comme la somme des $K$ éléments d'un vecteur one-hot vaut toujours un, l'un des $K$ logits est redondant (:numref:`subsec_mdl-moment-matching`).

<!--en:28675ccd-->
### Distributions hors de la famille

<!--en:a3f2c92c-->
Toutes les lois n'entrent pas dans le moule de l':eqref:`eq_mdl-exp_family`, et les deux contre-exemples classiques y échappent pour des raisons instructives et bien distinctes.

<!--en:3051d62e-->
Considérons d'abord la loi uniforme $U(0,\theta)$, dont la densité vaut $1/\theta$ sur $[0,\theta]$ et zéro ailleurs. Ici, le support lui-même se déplace avec le paramètre $\theta$. À l'inverse, toute famille exponentielle possède un support fixe, l'ensemble où $h>0$, puisque le facteur exponentiel ne s'annule jamais. Un support mobile transforme radicalement l'estimation. Supposons que nous observions trois tirages : $0.1$, $0.2$ et $0.9$. La vraisemblance vaut $\theta^{-3}$ dès que $\theta\ge0.9$ et $0$ lorsque $\theta<0.9$ (un $\theta$ plus petit n'aurait jamais pu engendrer $0.9$), si bien que l'estimation du maximum de vraisemblance est le maximum de l'échantillon, $\hat\theta=\max_i x_i=0.9$.

<!--en:01d0b203-->
Au sein d'une famille exponentielle, comme nous l'établirons sous peu, le maximum de vraisemblance égale toujours l'espérance théorique de la statistique suffisante à sa moyenne empirique. Appliquer cette recette ici égalerait l'espérance $\theta/2$ à $\bar x=0.4$, ce qui donnerait $\theta=0.8$, valeur sous laquelle le tirage observé $0.9$ est impossible. Comme la vraisemblance uniforme dépend des données par leur maximum et non par une somme, l'outillage de cette section ne s'applique pas. L'exercice :exref:`ex_mdl-maximum-likelihood-moving-support` de la :numref:`sec_mdl-maximum_likelihood` compare le comportement de ces deux estimateurs lorsque la taille de l'échantillon grandit.

<!--en:5d7dce8a-->
Les distributions à queues lourdes sortent de la famille pour une seconde raison. La loi *$t$ de Student* s'obtient en prenant une gaussienne dont la précision $1/\sigma^2$ est elle-même aléatoire ; intégrer sur cette précision remplace la décroissance rapide des queues en $e^{-x^2}$ par des queues polynomiales (l'exercice :exref:`ex_mdl-distributions-student-t` établit sa densité). À échelle unitaire et pour $\nu$ degrés de liberté, la vraisemblance de $n$ observations est un produit de facteurs $\bigl(1+(x_i-\mu)^2/\nu\bigr)^{-(\nu+1)/2}$, qui ne peut être résumé par aucun nombre fixé de sommes portant sur les données. De fait, un théorème classique de Pitman, Koopman et Darmois affirme que, parmi les familles régulières à support fixe, seules les familles exponentielles possèdent une statistique suffisante de dimension finie fixée :cite:`Darmois.1935,Koopman.1936,Pitman.1936`.

<!--en:4faaf7be-->
Conséquence pratique : la convexité de la log-vraisemblance négative, dont nous allons prouver qu'elle vaut pour toute famille exponentielle, peut tomber en défaut en dehors de celle-ci. Pour une loi $t$ de Student, lorsque les données se répartissent en deux nuages bien séparés, la log-vraisemblance négative du paramètre de position $\mu$ développe un minimum local distinct au voisinage de chaque nuage.

<!--en:d5404ca4-->
## Entropie maximale

<!--en:af6bb889-->
Jusqu'ici, la forme exponentielle est apparue simplement en réécrivant des lois familières. Une question plus profonde consiste à demander d'où provient cette forme au départ. Supposons que tout ce que nous sachions d'une grandeur aléatoire soit la valeur moyenne de quelques-unes de ses statistiques. Quelle distribution devons-nous choisir ? Fait remarquable, la distribution qui ne suppose rien au-delà de ces moyennes appartient toujours à la famille exponentielle.

<!--en:7663b62d-->
### Entropie et dé pipé

<!--en:a73fb297-->
Pour donner un sens précis à l'idée de « ne rien supposer au-delà des moyennes », il nous faut un moyen de mesurer à quel point une distribution est étalée, ou peu engagée. Pour une distribution $p=(p_1,\dots,p_K)$ sur un ensemble fini, l'*entropie* vaut

<!--en:1e129d82-->
mesurée en nats, avec la convention $0\log0=0$. Chaque terme pondère la surprise $-\log p_k$ de l'issue $k$ par sa probabilité, de sorte que l'entropie n'est autre que la surprise moyenne. Un dé équilibré à six faces attribue à chaque face une surprise de $\log6$, ce qui donne une entropie de $\log6\approx1.79$ nats. Un dé qui tombe toujours sur six ne réserve aucune surprise et a une entropie égale à $0$. Parmi toutes les distributions sur $K$ issues, la loi uniforme atteint la plus grande entropie possible, $\log K$, propriété que nous allons démontrer dans un instant.

<!--en:e3ee0141-->
E. T. Jaynes a formulé le problème à l'aide d'une énigme concrète :cite:`Jaynes.1957`. Supposons que l'on vous indique qu'un dé à six faces obtient en moyenne $4.5$ au lieu de $3.5$, et rien d'autre. De nombreuses distributions sur $\{1,\dots,6\}$ ont pour moyenne $4.5$. Attribuer la probabilité $1/2$ à $3$ et $1/2$ à $6$ en est une, mais elle affirme avec aplomb que $1$, $2$, $4$ et $5$ ne peuvent jamais sortir, assertion que rien ne justifie dans ce qui nous a été dit. Son entropie n'est que de $\log2\approx0.69$.

<!--en:5f173b7d-->
Le *principe d'entropie maximale* de Jaynes retient, parmi toutes les distributions qui respectent les moyennes connues, celle dont l'entropie est la plus élevée, c'est-à-dire le choix le moins engagé compatible avec notre information. Énonçons la réponse avant de la démontrer. L'unique maximum est une *déformation exponentielle* (exponential tilt) de la loi uniforme,

<!--en:115b6a04-->
où $\eta$ est ajusté de sorte que la moyenne vaille $4.5$. La distribution concentrée sur le trois et le six a sacrifié $\log6-\log2\approx1.10$ des $1.79$ nats du dé équilibré pour atteindre cette moyenne. Avant d'exécuter le code ci-dessous, prenez un instant pour deviner quelle quantité d'entropie la déformation exponentielle doit céder. Comme la moyenne de cette loi croît de façon monotone avec $\eta$, une simple dichotomie trouve la valeur exacte de $\eta$.

<!--en:9396c2f1-->
La distribution obtenue est géométrique le long des faces : chaque face est $e^{0.371}\approx1.45$ fois plus probable que la face immédiatement inférieure. Son entropie s'élève à $1.61$ nats, ne cédant que $0.18$ nat par rapport au dé équilibré, et poser $\eta=0$ redonne le dé équilibré. La :numref:`fig_mdl-prob-maxent-die` compare les déformations exponentielles associées à trois moyennes imposées différentes.

<!--en:729f115b-->
![Distributions d'entropie maximale d'un dé dont le lancer moyen est fixé à $3.5$, $4.5$ et $5.5$ (triangles noirs). Chacune est une déformation exponentielle $p_k\propto e^{\eta k}$ de la loi uniforme ; à mesure que la moyenne imposée augmente, l'inclinaison $\eta$ croît et l'entropie $H$ diminue.](../img/mdl-prob-maxent-die.svg)

<!--en:6460058c-->
Remarquez que cette déformation revêt déjà la forme de la famille exponentielle donnée par l':eqref:`eq_mdl-exp_family`, avec $h\equiv1$ sur les six faces, la statistique $T(k)=k$ et le paramètre naturel $\eta$. Fixer l'espérance d'une statistique et maximiser l'entropie nous a conduits tout droit à l'exponentielle d'un multiple de cette statistique. Ce n'est pas une coïncidence propre au dé.

<!--en:b412bcee-->
### La proposition d'entropie maximale

<!--en:3b915aec-->
Pour énoncer le théorème général, il nous faut une légère extension de l'entropie, car certains espaces de résultats portent des poids de référence naturels. Pour une distribution $q$ et une mesure de base $h$, l'*entropie relative à* $h$ est

<!--en:8b1b8fd5-->
pour des issues discrètes, une intégrale remplaçant la somme dans le cas des densités continues. Poser $h\equiv1$ redonne l'entropie ordinaire définie plus haut.

<!--en:cd9c22a7-->
La démonstration compare directement toute distribution candidate $q$ à un membre $p$ de la famille exponentielle. Étant donné deux distributions $p$ et $q$ sur le même espace, telles que $p(\mathbf x)>0$ partout où $q(\mathbf x)>0$, la *divergence de Kullback-Leibler* de $q$ par rapport à $p$ vaut $D_{\textrm{KL}}(q\|p)=\sum q\log(q/p)$, sommée sur les issues où $q>0$, ou l'intégrale correspondante pour des densités :cite:`Cover.Thomas.1999`. La :numref:`sec_mdl-information_theory` étudie en détail l'entropie et cette divergence. Nous n'avons besoin ici que d'une inégalité élémentaire, démontrée par une simple tangente : comme le logarithme est concave, $\log u\le u-1$ pour tout $u>0$, avec égalité uniquement en $u=1$ (:numref:`fig_mdl-prob-gibbs-tangent`).

<!--en:5256800a-->
![La majoration par la tangente $\log u\le u-1$. Le logarithme concave (en bleu) demeure sous sa tangente en $u=1$ (en orange) pour tout $u>0$ et ne la touche qu'en ce point.](../img/mdl-prob-gibbs-tangent.svg)

<!--en:d3831096-->
**Lemme (inégalité de Gibbs).** *La divergence de Kullback-Leibler est toujours positive ou nulle,*

<!--en:3ad9ecc7-->
*avec égalité si et seulement si $q=p$.*

<!--en:006d5240-->
**Démonstration.** Appliquons la majoration par la tangente $\log u \le u-1$ en $u=p(\mathbf x)/q(\mathbf x)$ et sommons sur toutes les issues telles que $q(\mathbf x)>0$ :

<!--en:1831a734-->
L'égalité dans la première inégalité exige $p=q$ partout où $q>0$. Cela impose $\sum_{q>0}p=1$, ce qui ne laisse à $p$ aucune masse de probabilité en dehors du support de $q$, d'où $p=q$ partout. $\blacksquare$

<!--en:3094e2ff-->
**Proposition (entropie maximale).** *Soient $p(\mathbf x)=h(\mathbf x)\exp(\boldsymbol\eta^\top T(\mathbf x)-A(\boldsymbol\eta))$ un membre d'une famille exponentielle, et $q$ n'importe quelle distribution (dotée d'une densité dans le cas continu) qui s'annule partout où $h$ s'annule, admet une moyenne finie $\mathbb{E}_q[T(\mathbf x)]$ pour la statistique et s'accorde avec $p$ sur cette moyenne : $\mathbb{E}_q[T(\mathbf x)]=\mathbb{E}_p[T(\mathbf x)]$. Alors $H_h[q]\le H_h[p]$, avec égalité si et seulement si $q=p$.*

<!--en:34e90e8d-->
**Démonstration.** Décomposons le logarithme dans $H_h[q]$ en insérant $p$ : $\log\frac qh=\log\frac qp+\log\frac ph$. Le premier terme fournit $-D_{\textrm{KL}}(q\|p)\le0$ d'après l'inégalité de Gibbs, qui s'applique car $p>0$ partout où $h>0$. Le second terme est linéaire en la statistique suffisante, $\log\frac ph=\boldsymbol\eta^\top T-A(\boldsymbol\eta)$, de sorte que $q$ n'y intervient qu'à travers son espérance de $T$ :

<!--en:f1011b40-->
L'égalité centrale utilise la contrainte de moyenne, et la dernière répète le même calcul avec $p$ à la place de $q$. En réunissant les deux termes, il vient $H_h[q]=H_h[p]-D_{\textrm{KL}}(q\|p)\le H_h[p]$, avec égalité uniquement lorsque $q=p$. $\blacksquare$

<!--en:998eab3a-->
L'étape décisive est la seconde : comme $\log(p/h)$ est linéaire en $T$, le terme croisé ne dépend de $q$ qu'à travers $\mathbb{E}_q[T]$, que la contrainte maintient fixée. En termes simples, *chaque fois qu'un membre de la famille exponentielle satisfait les contraintes de moyenne, il est l'unique distribution d'entropie maximale parmi toutes celles qui les vérifient*. Fait remarquable, aucun multiplicateur de Lagrange n'est requis, et la démonstration certifie un maximum global plutôt qu'un simple point stationnaire.

<!--en:f0f1a02a-->
Pour le dé pipé, la déformation associée à $\eta\approx0.371$ appartient à la famille correspondant à $h\equiv1$ et $T(k)=k$, et a pour moyenne $4.5$ : c'est donc l'unique maximum. Trois distributions classiques s'en déduisent aussitôt comme corollaires :

<!--en:3798277c-->
* *Aucune contrainte* ($T\equiv0$) : toute loi $q$ est admissible, et le maximum est atteint en $p\propto h$, pourvu que $h$ soit de somme finie. Sur un ensemble fini avec $h\equiv1$, c'est la loi uniforme d'entropie $\log K$ ; le dé équilibré correspond au cas $K=6$.

<!--en:374039aa-->
* *Moyenne et variance fixées sur $\mathbb R$* : avec $T(x)=(x,x^2)$ et $h$ constante, l'optimum est la loi gaussienne. Comme une constante $h$ ne fait que décaler $H_h$ d'une constante fixe, la gaussienne possède la plus grande entropie parmi toutes les densités de moyenne et de variance prescrites.

<!--en:cedb4cf7-->
* *Moyenne fixée sur les comptages* $\{0,1,2,\dots\}$ avec $T(k)=k$ : prendre $h(k)=1/k!$ fait de la loi de Poisson d'intensité $\lambda=m$ le maximum de $H_h$ sous la contrainte de moyenne $m$, tandis que prendre $h\equiv1$ donne la loi géométrique $p_k=(1-r)r^k$ avec $r=m/(1+m)$. C'est la mesure de base qui décide quelle distribution émerge, comme l'explore l'exercice :exref:`ex_mdl-distributions-max-entropy-integers`.

<!--en:4477359b-->
Prenez garde à ne pas omettre l'hypothèse selon laquelle un membre de la famille vérifie effectivement les contraintes. Supposons que nous ne fixions que la moyenne $m$ sur tout $\mathbb R$, avec $h\equiv1$. La densité candidate $e^{\eta x}$ n'est intégrable sur $\mathbb R$ pour aucun $\eta$, si bien qu'aucun membre n'existe. Aucun maximum d'entropie n'existe d'ailleurs non plus : la gaussienne $\mathcal N(m,s^2)$ a pour moyenne $m$ et pour entropie $\frac12\log(2\pi e s^2)$, qui croît sans borne lorsque $s\to\infty$.

<!--en:a2e4d3cd-->
## La fonction de log-partition

<!--en:6a878855-->
Dans le catalogue de la :numref:`sec_mdl-distributions`, chaque espérance et chaque variance semblaient réclamer leur propre astuce : $X^2=X$ pour la loi de Bernoulli, une somme de lancers indépendants pour la loi binomiale, un décalage d'indice dans la série pour la loi de Poisson et une intégration par parties pour la gaussienne. Au sein de la famille exponentielle, tous ces calculs se ramènent à une seule opération : dériver la fonction de log-partition $A$. La dérivée première livre l'espérance, la dérivée seconde livre la variance, et cette même fonction gouverne le maximum de vraisemblance.

<!--en:b49a1e74-->
### La propriété des moments

<!--en:2e519c27-->
Rappelons que $A(\boldsymbol\eta)$ est le logarithme d'une intégrale ou d'une somme d'exponentielles $\exp(\boldsymbol\eta^\top T(\mathbf x))$. Dériver un tel logarithme fait descendre un facteur $T(\mathbf x)$ pondéré par la probabilité de $\mathbf x$, c'est-à-dire tout simplement l'espérance de $T$.

<!--en:7bd98881-->
**Proposition (espérance des statistiques suffisantes).** *Pour une distribution de la famille exponentielle donnée par l':eqref:`eq_mdl-exp_family`,*

<!--en:d509ff8f-->
**Démonstration.** Dérivons l':eqref:`eq_mdl-log_partition` sous le signe intégral. Cette interversion est justifiée à l'intérieur de l'ensemble des paramètres naturels où $A(\boldsymbol\eta)<\infty$ :cite:`Folland.1999` ; cet ensemble est convexe (d'après l'inégalité de Hölder), et nous prenons désormais $\boldsymbol\eta$ dans son intérieur. En posant $Z(\boldsymbol\eta)=e^{A(\boldsymbol\eta)}=\int h(\mathbf x)e^{\boldsymbol\eta^\top T(\mathbf x)}d\mathbf x$, la règle de dérivation en chaîne donne $\nabla A = (\nabla Z)/Z$, où

<!--en:88381bad-->
La division par $Z=e^{A}$ fait entrer le facteur $e^{-A}$ sous l'intégrale, reconstituant ainsi la densité de l':eqref:`eq_mdl-exp_family` :

<!--en:86caf876-->
En dérivant $\nabla A=(\nabla Z)/Z$ une seconde fois, sous la même interversion, on obtient la matrice de covariance des statistiques suffisantes :

<!--en:7d832733-->
En résumé, la pente de $A$ est l'espérance de $T$, et sa courbure est la covariance de $T$. Comme toute matrice de covariance est semi-définie positive ($\mathbf v^\top\textrm{Cov}(T)\mathbf v=\textrm{Var}(\mathbf v^\top T)\ge0$ pour tout $\mathbf v$ ; voir :numref:`subsec_mdl-psd`), la fonction de log-partition $A$ est toujours convexe.

<!--en:81ac625a-->
Vérifions-le sur deux exemples familiers. Pour la pièce, $A(\eta)=\log(1+e^\eta)$ donne $A'(\eta)=\operatorname{sigmoid}(\eta)=p$, l'espérance de Bernoulli, et $A''(\eta)=\operatorname{sigmoid}(\eta)\bigl(1-\operatorname{sigmoid}(\eta)\bigr)=p(1-p)$, sa variance. En $\hat\eta=\log\frac94$, ces expressions valent $9/13\approx0.692$ et $\frac{9}{13}\cdot\frac{4}{13}=\frac{36}{169}\approx0.213$. Pour la loi de Poisson, $A(\eta)=e^\eta$ est sa propre dérivée, de sorte qu'en $\lambda=4$ ($\eta=\log4$), $A'$ et $A''$ valent toutes deux $4$. Comme les moments ne sont que des dérivées, la différentiation automatique les calcule directement pour toute fonction $A$ que nous savons écrire en code. Vérifions ces deux cas.

<!--en:1682f1da-->
Les deux dérivées coïncident avec l'espérance et la variance analytiques jusqu'à la quatrième décimale affichée. Remarquez comment la célèbre égalité entre espérance et variance de la loi de Poisson, qui exigeait un calcul de série entière dans le catalogue, tient désormais en une seule ligne : $A=A'=A''$ pour $A(\eta)=e^\eta$.

<!--en:3d6bc368-->
### Le maximum de vraisemblance comme égalisation des moments

<!--en:ef636d4f-->
La propriété des moments transforme le maximum de vraisemblance en une condition remarquablement limpide sur les espérances : le modèle ajusté doit reproduire la moyenne empirique des statistiques suffisantes. Étant donné des observations indépendantes $\mathbf x_1,\dots,\mathbf x_n$, prendre l'opposé du logarithme de la vraisemblance produit issue de l':eqref:`eq_mdl-exp_family` donne

<!--en:bc1d398e-->
Ici, les données n'interviennent qu'à travers la somme $\sum_{i=1}^n T(\mathbf x_i)$. Comme $A$ est convexe et que le deuxième terme est linéaire en $\boldsymbol\eta$, la log-vraisemblance négative est convexe en $\boldsymbol\eta$. En annulant son gradient et en appliquant la propriété des moments de l':eqref:`eq_mdl-exp_family_moment`, il vient

<!--en:a9492f94-->
Le maximum de vraisemblance égale donc l'espérance théorique de la statistique suffisante sous le modèle à sa moyenne empirique observée, principe appelé *égalisation des moments* (moment matching). Et comme la fonction objectif est convexe, toute solution de cette équation est automatiquement un minimum global.

<!--en:e8072e76-->
Voyons ce que cela donne pour notre pièce tombée 9 fois sur face en 13 lancers. Sa log-vraisemblance négative s'écrit $13A(\eta)-9\eta=13\log(1+e^\eta)-9\eta$. La dérivée $13\operatorname{sigmoid}(\eta)-9$ s'annule précisément lorsque $\operatorname{sigmoid}(\hat\eta)=9/13$, ce qui donne $\hat\eta=\log\frac94\approx0.811$. En ce minimum, la perte vaut

<!--en:80f9bd29-->
soit 13 fois l'entropie d'une pièce de biais $9/13$, $-\frac9{13}\log\frac9{13}-\frac4{13}\log\frac4{13}\approx0.617$. À l'optimum, la perte moyenne par lancer est égale à l'entropie de la pièce ajustée.

<!--en:87945294-->
Cette identité vaut pour toute famille exponentielle telle que $h\equiv1$ : la log-vraisemblance négative moyenne en $\hat{\boldsymbol\eta}$ s'écrit $A(\hat{\boldsymbol\eta})-\hat{\boldsymbol\eta}^\top\bar T$, tandis que l'entropie de la loi ajustée vaut $A(\hat{\boldsymbol\eta})-\hat{\boldsymbol\eta}^\top\nabla A(\hat{\boldsymbol\eta})$. Puisque $\nabla A(\hat{\boldsymbol\eta})=\bar T$, ces deux nombres coïncident.

<!--en:f459688d-->
La dérivée seconde de la perte au minimum vaut $13A''(\hat\eta)=13\cdot\frac{36}{169}=\frac{36}{13}\approx2.77$. Une forte courbure signifie que la perte grimpe rapidement dès que l'on s'écarte de $\hat\eta$, fixant ainsi étroitement la log-cote. Treize lancers laissent une marge appréciable : s'éloigner de $1/\sqrt{2.77}\approx0.60$ par rapport à $\hat\eta\approx0.81$ n'accroît la perte que d'environ un demi-nat. La :numref:`sec_mdl-maximum_likelihood` identifie cette courbure à l'information de Fisher et la convertit en barre d'erreur. La :numref:`fig_mdl-prob-log-partition` illustre à la fois la tangente à $A$ en $\hat\eta$ et l'allure de la log-vraisemblance négative.

<!--en:1b322e5c-->
![À gauche : la fonction de log-partition de Bernoulli $A(\eta)=\log(1+e^\eta)$ avec ses asymptotes et sa tangente en $\hat\eta=\log(9/4)$, dont la pente vaut la moyenne $9/13$. À droite : la log-vraisemblance négative $13A(\eta)-x\eta$ pour $x=9$ faces en 13 lancers, qui atteint son minimum en $\hat\eta$, et pour $x=13$ faces, qui décroît pour tout $\eta$ et n'admet aucun minimiseur fini.](../img/mdl-prob-log-partition.svg)

<!--en:d41a3653-->
Une réserve importante s'impose : l'équation d'égalisation des moments $\nabla A(\hat{\boldsymbol\eta})=\bar T$ n'admet de solution que si $\bar T$ est une espérance qu'un membre de la famille peut effectivement atteindre. Pour une pièce de Bernoulli, les moyennes atteignables sont les valeurs $\operatorname{sigmoid}(\eta)$ pour $\eta$ réel, à savoir l'intervalle ouvert $(0,1)$. Si les 13 lancers donnent tous face, alors $\bar T=1$ se situe sur le bord et n'est pas atteignable. La log-vraisemblance négative devient $13A(\eta)-13\eta=13\log(1+e^{-\eta})$, qui décroît de façon monotone pour tout $\eta$ : elle vaut $9.01$ en $\eta=0$, $0.087$ en $\eta=5$ et $0.0006$ en $\eta=10$. Elle tend vers $0$ sans jamais l'atteindre, de sorte qu'il n'existe aucun minimiseur fini ; la probabilité ajustée tend vers $1$ lorsque $\hat\eta\to\infty$.

<!--en:109e606c-->
La régression logistique se heurte exactement au même mur dès qu'un hyperplan sépare les deux classes du jeu d'entraînement : la perte continue de diminuer à mesure que l'on amplifie les poids, les poussant vers l'infini. Ajouter une distribution a priori sur les paramètres (que nous introduirons à la fin de cette section) ou recourir à la décroissance des poids restaure un optimum fini ; l'exercice :exref:`ex_mdl-maximum-likelihood-small-samples-boundary` de la :numref:`sec_mdl-maximum_likelihood` en développe les détails.

<!--en:73696a36-->
Lorsqu'un minimiseur existe, il est unique dès que la log-vraisemblance négative est strictement convexe. C'est le cas si $\textrm{Cov}(T)$ est définie positive, ce qui signifie qu'aucune combinaison linéaire non triviale des statistiques suffisantes n'est constante sur le support. Une telle paramétrisation est dite *minimale*. La loi catégorielle paramétrée par l'ensemble des $K$ logits n'est pas minimale : la somme des $K$ coordonnées one-hot vaut toujours un, si bien qu'ajouter une même constante à chaque logit laisse toutes les probabilités inchangées. Par conséquent, sa log-vraisemblance négative est plate suivant la direction $\mathbf 1$, et ses minimiseurs forment une droite plutôt qu'un point. Les bibliothèques d'apprentissage profond conservent malgré tout les $K$ logits et exploitent cette invariance par translation pour retrancher le plus grand logit avant le passage à l'exponentielle, garantissant ainsi la stabilité numérique (:numref:`sec_softmax_concise`).

<!--en:88369871-->
### Modèles linéaires généralisés

<!--en:ea490941-->
Les modèles d'apprentissage supervisé prédisent une distribution conditionnelle sur une étiquette $y$ sachant une entrée $\mathbf x$. Un *modèle linéaire généralisé* choisit cette distribution dans une famille exponentielle décrite par l':eqref:`eq_mdl-exp_family` et fait intervenir l'entrée par l'intermédiaire d'une application linéaire $\mathbf W^\top\mathbf x$ (en absorbant tout terme de biais dans une caractéristique constante). Le choix le plus naturel consiste à égaler directement cette application linéaire au paramètre naturel, $\boldsymbol\eta = \mathbf W^\top\mathbf x$, couplage connu sous le nom de *lien canonique* (canonical link). En notant $\boldsymbol\mu(\mathbf x) = \nabla A(\boldsymbol\eta) = \mathbb{E}[T(y)\mid\mathbf x]$ l'espérance de la statistique suffisante prédite par le modèle, la log-vraisemblance négative d'un seul exemple s'écrit $A(\boldsymbol\eta) - \boldsymbol\eta^\top T(y) - \log h(y)$. D'après la propriété des moments de l':eqref:`eq_mdl-exp_family_moment`, son gradient par rapport à $\boldsymbol\eta$ vaut simplement $\boldsymbol\mu(\mathbf x) - T(y)$. La dérivation en chaîne à travers $\boldsymbol\eta = \mathbf W^\top\mathbf x$ donne immédiatement

<!--en:e085ef9d-->
Quelle que soit la famille exponentielle, le gradient est toujours égal à l'entrée multipliée par l'erreur de prédiction : espérance prédite moins statistique observée. Une fois la propriété des moments acquise, le mystère soulevé en ouverture de cette section se résout en deux lignes. De plus, la perte est convexe en $\mathbf W$, puisqu'elle compose la fonction convexe $A$ avec une application linéaire de $\mathbf W$ et lui ajoute un terme linéaire. Remarquez que ce gradient épuré est propre au lien canonique : le modèle probit de la :numref:`subsec_mdl-softmax-origins` injecte le même score linéaire dans la fonction de répartition gaussienne, et son gradient recueille un facteur supplémentaire qui varie avec la prédiction. Quatre modèles familiers apparaissent simplement en changeant de famille exponentielle :

<!--en:8675ed42-->
| étiquette $y$ | famille | $T(y)$ | moyenne $\boldsymbol\mu(\mathbf x)$ | modèle |

<!--en:7c7f0de8-->
| nombre réel | gaussienne, variance 1 | $y$ | $\eta$ | régression linéaire |

<!--en:01e50342-->
| oui ou non | Bernoulli | $y \in \{0, 1\}$ | $\operatorname{sigmoid}(\eta)$ | régression logistique |

<!--en:a24cb1ac-->
| une classe parmi $K$ | catégorielle | $\mathbf y$ one-hot | $\mathrm{softmax}(\boldsymbol\eta)$ | régression softmax |

<!--en:a99e5965-->
| comptage | Poisson | $y$ | $e^{\eta}$ | régression de Poisson |

<!--en:6e359d6e-->
Pour observer cette règle sur une étiquette moins courante, considérons un modèle de Poisson pour des données de comptage. Si le modèle prédit pour une entrée une moyenne $e^\eta=3$ alors que le comptage observé vaut $y=5$, le gradient de la perte par rapport à $\eta$ est $3-5=-2$. Un pas de descente de gradient augmente donc $\eta$ et pousse la moyenne prédite vers le haut en direction de $5$.

<!--en:03db5103-->
Sur la première ligne, fixer la variance gaussienne à $1$ fait passer le terme quadratique $e^{-y^2/2}$ dans la mesure de base $h(y)$, de sorte que la log-vraisemblance négative se ramène à la perte quadratique de la :numref:`sec_linear_regression` à une constante additive près. Un réseau de neurones profond conserve telle quelle cette couche finale (une application linéaire vers les paramètres naturels suivie de la log-vraisemblance négative de la famille), tout en remplaçant l'entrée brute $\mathbf x$ par des représentations apprises. Bien que la perte globale ne soit plus convexe par rapport aux poids du réseau, son gradient par rapport aux paramètres naturels de la couche de sortie demeure égal à prédiction moins observation :cite:`Bishop.2006`.

<!--en:33ee911f-->
## Origines du softmax

<!--en:5b50a897-->
Tout au long du texte principal, les classifieurs transforment un vecteur $\mathbf z$ de $K$ logits en probabilités de classe au moyen de la fonction *softmax*,

<!--en:5393518e-->
Nous venons de voir cette application émerger de la ligne catégorielle de nos tableaux de la famille exponentielle. Elle jouit de propriétés manifestement souhaitables : chaque probabilité croît avec son propre logit, et toutes sont strictement positives et de somme égale à un. Bien d'autres applications partagent cependant ces qualités ; normaliser $\log(1+e^{z_k})$ au lieu de $e^{z_k}$, par exemple, produit également des probabilités strictement positives qui préservent l'ordre des logits. Ce qui distingue le softmax, c'est que les différences de logits sont des log-cotes : $z_i-z_j=\log(p_i/p_j)$. Fait remarquable, trois arguments indépendants issus de trois domaines distincts convergent vers cette formule exacte : un modèle de choix humains bruités, la loi de Boltzmann de la physique statistique et la famille exponentielle. Le troisième est le plus court, et c'est le seul sur lequel s'appuie la suite de cette section.

<!--en:a1f7832c-->
### Choix bruités et bruit de Gumbel

<!--en:a7bad269-->
Le premier argument modélise la manière même dont les étiquettes discrètes sont engendrées. Imaginons un décideur, tel un acheteur choisissant un produit ou un annotateur étiquetant une image, qui attribue à chaque option $k$ un score sous-jacent $z_k$ mais commet parfois des erreurs. Une façon naturelle de modéliser une sélection bruitée consiste à ajouter un bruit aléatoire indépendant $\epsilon_k$ à chaque score et à retenir l'option ayant le plus grand score perturbé :

<!--en:2e74d1c1-->
Sous ce modèle, la probabilité de la classe $k$ est la probabilité que l'option $k$ remporte ce concours bruité ; sa formule est donc déterminée par la loi du bruit. Le bruit gaussien est la première idée que l'on essaie en général. Avec deux options et $\epsilon_k\sim\mathcal N(0,s^2)$, l'option 1 l'emporte dès que $\epsilon_2-\epsilon_1<z_1-z_2$. Comme la différence $\epsilon_2-\epsilon_1$ est elle-même gaussienne de variance $2s^2$, la probabilité de victoire vaut

<!--en:adcf4f10-->
où $\Phi$ désigne la fonction de répartition de la loi normale centrée réduite (et $\phi$ sa densité). C'est le modèle *probit* : la probabilité de choix ne dépend que de l'écart de score, mesuré en unités de l'échelle du bruit.

<!--en:27834be4-->
Malheureusement, le modèle probit perd toute expression analytique fermée dès qu'il y a plus de deux options. La probabilité que l'option $k$ batte ses $K-1$ rivales devient l'intégrale d'un produit de $K-1$ fonctions de répartition gaussiennes, qui n'admet aucune formule élémentaire et devrait être intégrée numériquement, tout comme son gradient, pour chaque exemple d'entraînement à chaque pas.

<!--en:55934ac7-->
Remplacer le bruit gaussien par un bruit de Gumbel élimine entièrement cette intégrale. La loi de *Gumbel* standard a pour fonction de répartition $G(x)=\exp(-e^{-x})$. Elle apparaît naturellement en théorie des valeurs extrêmes comme loi limite, après translation et mise à l'échelle appropriées, du maximum d'un grand nombre de tirages indépendants issus d'une queue à décroissance exponentielle, telle qu'une loi gaussienne ou exponentielle :cite:`Gumbel.1954`, et :citet:`McFadden.1974` l'a introduite pour modéliser les choix économiques.

<!--en:cabb008d-->
**Proposition (le bruit de Gumbel donne le softmax).** *Si $\epsilon_1,\dots,\epsilon_K$ sont des variables aléatoires de Gumbel standard indépendantes, alors l'argmax bruité suit la distribution softmax,*

<!--en:a2153339-->
**Démonstration.** Posons $S=\sum_j e^{z_j}$. Chaque score perturbé $z_j+\epsilon_j$ a pour fonction de répartition $G(t-z_j)=\exp(-e^{z_j}e^{-t})$. Conditionnellement au fait que l'option $k$ réalise le score $t=z_k+\epsilon_k$, l'indépendance implique que les $K-1$ autres options restent inférieures à $t$ avec la probabilité $\prod_{j\ne k}\exp(-e^{z_j}e^{-t})=\exp\bigl(-(S-e^{z_k})e^{-t}\bigr)$. En multipliant par la densité $e^{z_k}e^{-t}\exp(-e^{z_k}e^{-t})$ de $t=z_k+\epsilon_k$, en intégrant sur $t$ et en posant $v=e^{-t}$, on obtient

<!--en:b1ca4a39-->
Le calcul aboutit parce qu'un produit de fonctions de répartition de Gumbel reste une fonction de répartition de Gumbel. Sur l'ensemble des $K$ options, le score maximal vérifie $P\bigl(\max_j(z_j+\epsilon_j)\le t\bigr)=\exp(-Se^{-t})=G(t-\log S)$, ce qui signifie que le score gagnant est simplement une variable de Gumbel standard translatée du log-sum-exp $\log\sum_j e^{z_j}$. Vu sous cet angle, le log-sum-exp agit comme un maximum lisse des logits, et son gradient, le softmax, donne la probabilité que chaque option atteigne ce maximum. L'exercice :exref:`ex_mdl-distributions-exponential-races` propose une seconde démonstration de cette même identité au moyen de temps d'attente exponentiels en compétition.

<!--en:892b68b7-->
Lue en sens inverse, la proposition fournit du même coup un algorithme d'échantillonnage : pour tirer une catégorie selon $\mathrm{softmax}(\mathbf z)$, ajoutez un bruit de Gumbel standard indépendant à chaque logit et prenez l'argmax. C'est la célèbre *astuce de Gumbel-max* (Gumbel-max trick).

<!--en:9a99b6f2-->
Dans la suite de la :numref:`subsec_mdl-softmax-origins`, nous suivons le texte principal et notons $T$ une température plutôt qu'une statistique suffisante. Comme $\operatorname{argmax}_k(z_k+T\epsilon_k)=\operatorname{argmax}_k(z_k/T+\epsilon_k)$ pour tout $T>0$, multiplier le bruit de Gumbel par $T$ revient à échantillonner selon $\mathrm{softmax}(\mathbf z/T)$ : des décisions plus bruitées correspondent à des températures plus élevées. Testons directement l'astuce de Gumbel-max en tirant $10^5$ choix sur quatre logits pour $T=1$ et $T=2$, puis en comparant les fréquences empiriques de victoire aux probabilités softmax exactes.

<!--en:25c0fed9-->
Les fréquences empiriques s'accordent avec $\mathrm{softmax}(\mathbf z/T)$ à quelques millièmes près, tout juste au plancher de bruit de Monte-Carlo pour $10^5$ tirages. Doubler l'échelle du bruit aplatit les taux de victoire exactement de la même manière que diviser les logits par deux.

<!--en:2962e934-->
Avec deux options, la différence de deux variables de Gumbel standard indépendantes suit la loi logistique, de fonction de répartition $\operatorname{sigmoid}(x)=1/(1+e^{-x})$, de sorte que ce modèle *logit* donne $P(y=1)=\operatorname{sigmoid}(z_1-z_2)$. Comme la sigmoïde suit de très près une fonction de répartition gaussienne remise à l'échelle ($|\operatorname{sigmoid}(1.7x)-\Phi(x)|<0.01$ pour tout $x$), des modèles probit et logit ajustés produisent des probabilités presque identiques sur les exemples ordinaires. C'est dans les queues qu'ils divergent : sur une valeur aberrante mal étiquetée avec forte confiance, la perte logit ne croît que linéairement avec l'écart de score, tandis que la perte probit croît de façon quadratique, ce qui permet aux valeurs aberrantes de dévier bien plus fortement un ajustement probit (exercice :exref:`ex_mdl-distributions-probit-logit`).

<!--en:73c2844b-->
### Température et loi de Boltzmann

<!--en:59ec1010-->
Le deuxième argument vient de la physique statistique, où exactement la même loi exponentielle régit les états d'énergie. Un système physique en équilibre thermique à la température $T$, telle une molécule dans un gaz, occupe un état $k$ d'énergie $E_k$ avec la probabilité

<!--en:5852bb1f-->
où $k_{\mathrm B}$ est la constante de Boltzmann. Les états de basse énergie sont plus probables, et la température $T$ règle la netteté avec laquelle la probabilité se concentre sur eux. Boltzmann a découvert cette loi pour les molécules d'un gaz, et :citet:`Gibbs.1902` a bâti la mécanique statistique sur elle. Si nous mesurons la température en unités d'énergie (en posant $k_{\mathrm B}=1$) et identifions les énergies à l'opposé des logits ($E_k=-z_k$), la loi de Boltzmann devient $\mathrm{softmax}(\mathbf z/T)$. Dans ce langage, un logit est l'opposé d'une énergie, et la classe la plus probable n'est autre que l'état de plus basse énergie.

<!--en:e52f6dd0-->
Notre proposition d'entropie maximale établit la même formule sans faire appel à la physique. Un physicien fixe l'énergie moyenne sans rien supposer de plus ; en classification, la contrainte analogue fixe le logit moyen $\sum_k p_k z_k$. Prenons les $K$ classes comme issues avec $h\equiv1$ et traitons le logit $z_k$ comme la statistique. Parmi toutes les distributions sur les $K$ classes atteignant un logit moyen prescrit (strictement compris entre le plus petit et le plus grand élément de $\mathbf z$), la distribution d'entropie maximale est $p_k\propto e^{\eta z_k}$. Dès que la moyenne cible dépasse la moyenne non pondérée des logits, on a $\eta>0$, et poser $T=1/\eta$ redonne $\mathrm{softmax}(\mathbf z/T)$. Lorsque $T$ refroidit de $\infty$ vers $0$, le logit moyen s'élève continûment de la moyenne arithmétique des logits jusqu'à leur maximum. Pour les logits $\mathbf z=(2,1,0.1,-1)$ de notre simulation, le softmax standard ($T=1$) atteint un logit moyen de $1.49$, compris entre la moyenne non pondérée $0.525$ et le maximum $2$.

<!--en:2eb0108f-->
### La loi catégorielle comme famille exponentielle

<!--en:8b88ca6f-->
Le troisième argument est celui que nous avons déjà mis au jour plus haut dans cette section. En encodant une étiquette de classe sous la forme d'un vecteur one-hot $\mathbf y$, la loi catégorielle s'écrit $P(\mathbf y)=\exp\bigl(\mathbf z^\top\mathbf y-A(\mathbf z)\bigr)$ avec pour fonction de log-partition $A(\mathbf z)=\log\sum_k e^{z_k}$, soit une famille exponentielle dont les paramètres naturels sont les logits. D'après la propriété des moments, sa moyenne vaut $\nabla A(\mathbf z)=\mathrm{softmax}(\mathbf z)=\mathbb{E}[\mathbf y]$. Sa log-vraisemblance négative est automatiquement convexe en $\mathbf z$ et, d'après l':eqref:`eq_mdl-glm-gradient`, son gradient vaut tout simplement $\mathrm{softmax}(\mathbf z)-\mathbf y$.

<!--en:85ae35e7-->
Ces trois arguments aboutissent à la même fonction, mais chacun en éclaire une facette différente : les choix bruités nous fournissent un échantillonneur exact, la loi de Boltzmann explique le réglage de température et la famille exponentielle nous offre une perte convexe assortie d'un gradient immédiat.

<!--en:878705db-->
## Distributions a priori conjuguées

<!--en:7099f5dc-->
Le maximum de vraisemblance résume 9 faces en 13 lancers en un seul nombre, $9/13$. À elle seule, une estimation ponctuelle ne dit rien de la confiance qu'on peut lui accorder : 9 faces en 13 lancers et 900 faces en 1300 lancers donnent exactement le même rapport. Représenter notre connaissance sous la forme d'une distribution de probabilité sur le biais de la pièce saisit directement cette incertitude et devrait, idéalement, absorber chaque nouveau lancer par une mise à jour simple sans repartir de zéro.

<!--en:2451d40c-->
Désormais, nous traitons le biais lui-même comme une grandeur aléatoire inconnue et le notons $\theta$, conformément aux notations des sections suivantes. Une distribution sur $\theta$ avant l'observation des données est une *distribution a priori*. La formule de Bayes multiplie la loi a priori par la vraisemblance puis normalise le produit, $p(\theta\mid x)\propto p(\theta)\,P(x\mid\theta)$, produisant ainsi la *distribution a posteriori*. Une loi a priori est dite *conjuguée* à une vraisemblance lorsque la loi a posteriori appartient à la même famille de distributions que la loi a priori, de sorte que l'observation des données se contente d'en mettre à jour les paramètres.

<!--en:f8b6497e-->
### La loi a priori bêta sur une pièce

<!--en:9fe2b8c2-->
Une distribution a priori sur le biais d'une pièce doit être une densité portée par $[0,1]$. Vue comme fonction de $\theta$, la vraisemblance de $x$ faces en $n$ lancers est proportionnelle à $\theta^x(1-\theta)^{n-x}$, si bien qu'une loi a priori dotée de la même structure algébrique se combine avec elle par simple addition des exposants. Sa constante de normalisation fait appel à la fonction gamma $\Gamma(z)=\int_0^\infty t^{z-1}e^{-t}\,dt$ de la :numref:`sec_mdl-distributions`, qui généralise la factorielle via $\Gamma(z+1)=z\,\Gamma(z)$ et $\Gamma(n+1)=n!$. La *loi bêta* de paramètres $a,b>0$ a pour densité

<!--en:633edf0f-->
où la constante de normalisation $B(a,b)=\int_0^1\theta^{a-1}(1-\theta)^{b-1}d\theta$ vaut $\Gamma(a)\Gamma(b)/\Gamma(a+b)$. L'espérance découle sans effort de ce normalisateur, puisque multiplier la densité par $\theta$ revient simplement à incrémenter $a$ d'une unité :

<!--en:0c227b31-->
où nous avons utilisé $\Gamma(a+1)=a\,\Gamma(a)$ et $\Gamma(a+b+1)=(a+b)\Gamma(a+b)$ pour simplifier les facteurs Gamma. En appliquant la même astuce deux fois, on obtient la variance ; en notant $m=a/(a+b)$ la moyenne,

<!--en:73a35dad-->
De plus grandes valeurs de $a+b$ concentrent davantage la densité autour de sa moyenne, tandis que $a=b=1$ redonne la densité uniforme plate sur $[0,1]$.

<!--en:828727da-->
Supposons maintenant que nous observions $x$ faces en $n$ lancers. Multiplier la loi a priori par la vraisemblance additionne directement les exposants,

<!--en:9d60fd08-->
ce qui, après normalisation, reste une densité bêta dont les paramètres sont décalés des comptages observés :

<!--en:800066a4-->
Cette mise à jour admet une interprétation limpide en termes de *pseudo-comptages* (pseudo-counts) : $a$ et $b$ jouent le rôle d'effectifs initiaux de faces et de piles, et observer $x$ faces ainsi que $n-x$ piles revient simplement à les ajouter au décompte. La moyenne a posteriori,

<!--en:c43bdeb0-->
est la proportion de faces une fois ces pseudo-comptages incorporés. Elle se situe entre la moyenne a priori $a/(a+b)$ et l'estimation du maximum de vraisemblance $x/n$, et converge vers $x/n$ lorsque $n$ devient grand.

<!--en:6718f61f-->
Prenez garde à une nuance subtile : le nombre de lancers auquel équivaut la loi a priori dépend du résumé que vous calculez. Lorsque les deux paramètres a posteriori dépassent $1$, le mode a posteriori vaut $(a+x-1)/(a+b+n-2)$, de sorte que la loi a priori contribue pour $a-1$ faces et $b-1$ piles au mode. Pour fixer la convention une bonne fois pour toutes : *$a$ et $b$ sont les pseudo-comptages de la moyenne a posteriori, tandis que $a-1$ et $b-1$ sont ceux du mode a posteriori*. Sous la loi a priori uniforme $\mathrm{Beta}(1,1)$, la moyenne incorpore une face fictive et un pile fictif, alors que le mode n'en incorpore aucune.

<!--en:0e08e91e-->
Si nous revenons à la pièce du chapitre munie de la loi a priori uniforme, 9 faces en 13 lancers transforment $\mathrm{Beta}(1,1)$ en $\mathrm{Beta}(10,5)$. Sa moyenne a posteriori vaut $10/15=2/3$, formule classique connue sous le nom de *règle de succession de Laplace*, $(x+1)/(n+2)$ :cite:`Laplace.1814`. Son mode $9/13$ coïncide avec l'estimation du maximum de vraisemblance, et son écart-type vaut $\sqrt{(2/3)(1/3)/16}\approx0.118$.

<!--en:4eab466e-->
Si nous observons plutôt 90 faces en 130 lancers, la loi a posteriori se resserre en $\mathrm{Beta}(91,41)$, de moyenne $0.689$ et d'écart-type $0.040$. Recueillir dix fois plus de lancers divise l'écart-type par un facteur $2.9\approx\sqrt{133/16}$ : l'incertitude a posteriori diminue à la vitesse $1/\sqrt n$, la même loi d'échelle que nous retrouverons pour les erreurs types à la :numref:`sec_mdl-statistics`.

<!--en:d17a6c8c-->
Quelle probabilité devons-nous attribuer au fait que le prochain lancer tombe sur face ? Sachant $\theta$, cette probabilité vaut $\theta$ ; moyenner selon nos croyances a posteriori donne $P(\text{heads}\mid x)=\int_0^1\theta\,p(\theta\mid x)\,d\theta=\mathbb{E}[\theta\mid x]$. Pour notre pièce, cette probabilité prédictive vaut $2/3$ : la règle de Laplace livre directement la probabilité de la prochaine face.

<!--en:9b62746d-->
La conjugaison nous a épargné le calcul de l'intégrale de normalisation dans la formule de Bayes. Que faire lorsque notre loi a priori n'est pas conjuguée ? En dimension un, il suffit d'évaluer le produit de la loi a priori et de la vraisemblance sur une grille fine de valeurs de $\theta$, puis de normaliser la somme. Considérons une loi a priori gaussienne sur le paramètre naturel, $\eta\sim\mathcal N(0,1)$, analogue aux lois a priori que la :numref:`sec_mdl-bayesian-computation` place sur les poids d'une régression logistique. Elle exprime la croyance que la pièce est probablement presque équilibrée, et elle n'est pas conjuguée à la vraisemblance de Bernoulli : par changement de variables, sa densité en $\theta$ s'écrit $\phi(\eta)/\bigl(\theta(1-\theta)\bigr)$, où $\phi$ est la densité de la loi normale centrée réduite, ce qui n'est pas une densité bêta. Calculons la loi a posteriori sous ces deux lois a priori sur la même grille et comparons leurs résumés.

<!--en:4c3d0be0-->
Sous la loi a priori uniforme, la grille retrouve les moments exacts de $\mathrm{Beta}(10,5)$ : moyenne $0.667$, écart-type $0.118$ et mode $9/13\approx0.692$. Placer une loi a priori gaussienne sur la log-cote rapproche la distribution a posteriori d'une pièce équilibrée, abaissant la moyenne à $0.644$, le mode à $0.665$ et légèrement l'écart-type à $0.111$. Une grille traite une loi a priori non conjuguée aussi aisément qu'une loi conjuguée, mais uniquement parce que $\theta$ est scalaire ; la :numref:`sec_mdl-bayesian-computation` développe des méthodes qui passent à l'échelle de vecteurs de paramètres de grande dimension. La :numref:`fig_mdl-prob-beta-posterior` montre comment la loi a posteriori bêta s'affine à mesure que les lancers s'accumulent.

<!--en:cddbce70-->
![Mise à jour bayésienne du biais $\theta$ d'une pièce. À gauche : la loi a priori plate $\mathrm{Beta}(1,1)$. Au centre : la loi a posteriori $\mathrm{Beta}(10,5)$ après 9 faces en 13 lancers d'une pièce de vrai biais $\theta^\ast=0.7$ (en tirets), de moyenne $2/3$ et d'écart-type $0.12$. À droite : la loi a posteriori $\mathrm{Beta}(91,41)$ après 130 lancers, d'écart-type $0.04$. Chaque mise à jour ajoute les faces et piles observés aux pseudo-comptages, et la largeur a posteriori décroît en $1/\sqrt{n}$.](../img/mdl-prob-beta-posterior.svg)

<!--en:3809838a-->
### Conjugaison pour toute famille exponentielle

<!--en:82c4ff89-->
À première vue, la mise à jour bêta ressemble à une heureuse coïncidence algébrique. C'est en réalité une propriété universelle des familles exponentielles : toute famille exponentielle admet une distribution a priori conjuguée, et sa mise à jour consiste toujours à additionner les statistiques suffisantes.

<!--en:5e3c2112-->
**Proposition (distribution a priori conjuguée).** *Considérons une vraisemblance de la forme de l':eqref:`eq_mdl-exp_family` et la loi a priori sur ses paramètres naturels*

<!--en:1dd6cab9-->
*où $\boldsymbol\nu\in\mathbb R^d$ et $\kappa\in\mathbb R$ sont choisis de sorte que la densité soit normalisable. Après $n$ observations indépendantes $\mathbf x_1,\dots,\mathbf x_n$, la loi a posteriori conserve exactement la même forme, $\boldsymbol\nu$ étant remplacé par $\boldsymbol\nu+\sum_i T(\mathbf x_i)$ et $\kappa$ par $\kappa+n$.*

<!--en:8873285a-->
**Démonstration.** En écartant les facteurs qui ne dépendent pas de $\boldsymbol\eta$, la vraisemblance apporte la contribution $\exp\bigl(\boldsymbol\eta^\top\sum_i T(\mathbf x_i)-nA(\boldsymbol\eta)\bigr)$. Sa multiplication par la loi a priori réunit les exposants en une seule ligne :

<!--en:0c68e38d-->
La normalisation de ce produit fournit la distribution a posteriori, qui appartient donc à la même famille avec les paramètres mis à jour $\boldsymbol\nu+\sum_i T(\mathbf x_i)$ et $\kappa+n$. $\blacksquare$

<!--en:7092ed76-->
Les paramètres $\boldsymbol\nu$ et $\kappa$ de la loi a priori, appelés *hyperparamètres*, se comportent comme des *pseudo-données* : $\boldsymbol\nu$ joue le rôle d'une somme initiale de statistiques suffisantes et $\kappa$ celui d'une taille d'échantillon initiale :cite:`Bishop.2006`. Pour la pièce de Bernoulli, cette loi a priori est écrite en fonction du logit $\eta=\log\frac{\theta}{1-\theta}$ ; le changement de variable de $\eta$ vers $\theta$ la transforme en $\mathrm{Beta}(\nu,\kappa-\nu)$, et la mise à jour générale $\nu\to\nu+x$, $\kappa\to\kappa+n$ reproduit la mise à jour bêta $a\to a+x$, $b\to b+n-x$. L'exercice :exref:`ex_mdl-distributions-conjugate-recipe` détaille ce changement de variable, déterminant jacobien compris.

<!--en:043d51e3-->
### Couples Gamma-Poisson et Dirichlet-multinomial

<!--en:7b679fb7-->
Deux autres couples conjugués très répandus obéissent au même schéma, l'un pour les taux d'événements et l'autre pour les probabilités catégorielles sur des mots ou des classes. Vue comme fonction de l'intensité $\lambda$, la vraisemblance de $n$ comptages de Poisson $x_1,\dots,x_n$ est proportionnelle à $\lambda^{\sum_i x_i}e^{-n\lambda}$. La loi a priori conjuguée correspondante est la loi *Gamma* de paramètre de forme $a>0$ et de paramètre d'intensité $b>0$, de densité $\mathrm{Gamma}(\lambda\mid a,b)=\frac{b^a}{\Gamma(a)}\lambda^{a-1}e^{-b\lambda}$ pour $\lambda>0$ (et de moyenne $a/b$). Le produit de la loi a priori et de la vraisemblance donne la loi a posteriori $\mathrm{Gamma}\bigl(a+\sum_i x_i,\ b+n\bigr)$ : la loi a priori encode ainsi $a$ événements fictifs répartis sur $b$ intervalles de temps fictifs. L'exercice :exref:`ex_mdl-distributions-conjugate-recipe` déduit directement ce couple de la proposition générale.

<!--en:ef9a8d64-->
Pour généraliser la loi a priori bêta de deux issues à $K$ catégories, nous utilisons la loi de *Dirichlet*, densité portée par les vecteurs de probabilités $\mathbf p$ tels que $p_k\ge0$ et $\sum_k p_k=1$. Munie des paramètres de concentration $a_k>0$, sa densité s'écrit

<!--en:fa121c8f-->
qui a pour moyenne $\mathbb{E}[p_k]=a_k/\sum_j a_j$ et se réduit à la loi bêta lorsque $K=2$. L'observation des effectifs par catégorie $x_1,\dots,x_K$ donne une vraisemblance proportionnelle à $\prod_k p_k^{x_k}$, de sorte que la loi a posteriori est $\mathrm{Dir}(\mathbf a+\mathbf x)$ : l'effectif observé de chaque catégorie s'ajoute à son pseudo-comptage.

<!--en:6281e28b-->
Pour mesurer l'intérêt pratique de cette propriété, supposons qu'un vocabulaire de trois mots produise les comptages $(3,0,1)$. L'estimation du maximum de vraisemblance $(0.75,0,0.25)$ attribue une probabilité nulle au deuxième mot non observé, ce qui ferait paraître impossible tout document futur contenant ce mot. Placer une loi a priori uniforme $\mathrm{Dir}(1,1,1)$ sur $\mathbf p$ conduit à la loi a posteriori $\mathrm{Dir}(4,1,2)$, dont la moyenne vaut $(4/7,1/7,2/7)\approx(0.571,0.143,0.286)$. Ajouter un à chaque comptage avant de normaliser, procédé appelé *lissage additif d'ordre un* (add-one smoothing), n'est autre que la moyenne a posteriori associée à cette loi a priori de Dirichlet ; le classifieur bayésien naïf de la :numref:`sec_mdl-naive_bayes` en exploite le cas à deux classes.

<!--en:a3d30cc9-->
Les distributions a posteriori explicites restent l'exception plutôt que la règle : en dehors des couples conjugués, l'inférence bayésienne requiert une approximation numérique (:numref:`sec_mdl-bayesian-computation`). Avant d'en arriver là, il nous faut toutefois répondre à une question plus élémentaire sur les estimations ponctuelles. À partir de 13 lancers, nous avons obtenu $9/13$, un simple nombre dépourvu de barre d'erreur : à quelle distance du vrai biais ce $9/13$ peut-il se trouver, et une pièce donnant 11 faces en 13 lancers diffère-t-elle vraiment d'une pièce qui en donne 9 ? La :numref:`sec_mdl-statistics` s'attaque à ces questions.

<!--en:30ac03ff-->
## Résumé

<!--en:9552448f-->
Presque toutes les distributions de notre catalogue partagent la forme canonique de la famille exponentielle $h(\mathbf x)\exp(\boldsymbol\eta^\top T(\mathbf x)-A(\boldsymbol\eta))$, où données et paramètres n'interagissent qu'à travers le produit scalaire $\boldsymbol\eta^\top T(\mathbf x)$, et la maximisation de l'entropie sous contraintes de moyennes fixées produit exactement cette écriture. La dérivation de la fonction de log-partition $A$ engendre les moments : $\nabla A$ est l'espérance de $T$ et $\nabla^2 A$ est sa matrice de covariance, ce qui prouve immédiatement la convexité de $A$. En conséquence, le maximum de vraisemblance est un problème d'optimisation convexe qui égale les statistiques suffisantes attendues sous le modèle à leurs moyennes empiriques, et qui admet une solution finie chaque fois que cette moyenne empirique est atteignable. Coupler une famille exponentielle avec son lien canonique donne un modèle linéaire généralisé dont le gradient vaut toujours l'entrée multipliée par la différence entre prédiction et observation, unifiant ainsi les régressions linéaire, logistique, softmax et de Poisson tout en expliquant pourquoi les liens non canoniques tels que le probit se comportent différemment. Le softmax apparaît comme l'application moyenne de la famille catégorielle (ainsi qu'à partir du bruit de Gumbel et de la loi de Boltzmann). Enfin, toute famille exponentielle admet une distribution a priori conjuguée qui se met à jour par simple addition des statistiques suffisantes ; pour une pièce, $\mathrm{Beta}(a,b)$ apporte des pseudo-comptages $a$ et $b$ à la moyenne a posteriori et $a-1$ ainsi que $b-1$ au mode.

<!--en:2294243a-->
## Exercices

<!--en:a1640575-->
1. **Courses d'exponentielles.** Soient $X_1,\dots,X_m$ des variables indépendantes telles que $X_i\sim\mathrm{Exp}(\lambda_i)$, par exemple les temps d'attente du prochain événement dans $m$ flux d'événements indépendants.
    1. Montrez que $\min_i X_i\sim\mathrm{Exp}\bigl(\sum_i\lambda_i\bigr)$.
    1. Montrez que le $j$-ième flux se déclenche en premier avec la probabilité $P\bigl(X_j=\min_i X_i\bigr)=\lambda_j/\sum_i\lambda_i$.
    1. Soient $V_1,\dots,V_K$ des variables indépendantes de loi $\mathrm{Exp}(1)$ et $\mathbf z\in\mathbb R^K$ un vecteur de logits. Utilisez la question (b) pour montrer que $\operatorname{argmax}_k\,(z_k-\log V_k)$ suit la distribution des probabilités softmax de l':eqref:`eq_mdl-exp_family_softmax`. Comme $-\log V_k$ suit la loi de Gumbel standard, cela fournit une seconde démonstration du fait que le bruit de Gumbel engendre le softmax.
   :exlabel:`ex_mdl-distributions-exponential-races`

<!--en:7dcf7bc5-->
1. **Entropie maximale sur les entiers.** Considérons les distributions $(p_0,p_1,p_2,\dots)$ sur $\{0,1,2,\dots\}$ de moyenne fixée $m>0$.
    1. Maximisez l'entropie de Shannon $H[p]=-\sum_k p_k\log p_k$ sous les contraintes $\sum_k p_k=1$ et $\sum_k k\,p_k=m$, à l'aide des multiplicateurs de Lagrange (:numref:`subsec_mdl-lagrange-multipliers`). Montrez que le point stationnaire est une loi géométrique $p_k=(1-r)\,r^k$, et exprimez $r$ en fonction de $m$.
    1. Reprenez ce calcul pour l'entropie relative à $h(k)=1/k!$, $H_h[p]=-\sum_k p_k\log\bigl(p_k/h(k)\bigr)$, et montrez que le point stationnaire est la loi $\mathrm{Poisson}(m)$.
    1. Pour $m=4$, calculez numériquement l'entropie de Shannon de ces deux distributions. Laquelle est la plus grande, et pourquoi doit-il en être ainsi ? Comparez $P(X\ge15)$ sous les deux lois. Quelle hypothèse sur les grands comptages le choix de la mesure de base encode-t-il ?
    1. Un point stationnaire d'un lagrangien n'est pas nécessairement un maximum. Utilisez la proposition d'entropie maximale pour démontrer que les deux distributions des questions (a) et (b) sont bien les maximums globaux, en exhibant chacune comme membre d'une famille exponentielle de moyenne $m$.
   :exlabel:`ex_mdl-distributions-max-entropy-integers`

<!--en:e793a596-->
1. **Moments déduits de la log-partition.** La propriété des moments de l':eqref:`eq_mdl-exp_family_moment` et sa forme du second ordre $\nabla^2A=\textrm{Cov}(T)$ ramènent les calculs de moments à de simples dérivations.
    1. Pour la loi de Poisson, $A(\eta)=e^\eta$. Déduisez l'espérance et la variance à partir de $A$. Quelle propriété de la fonction $A$ les rend égales ?
    1. Pour la loi gaussienne, les paramètres naturels sont $\eta_1=\mu/\sigma^2$ et $\eta_2=-1/(2\sigma^2)$. Montrez que $A=-\eta_1^2/(4\eta_2)-\frac12\log(-2\eta_2)$, puis dérivez cette expression pour retrouver $\mathbb{E}[x]$, $\mathbb{E}[x^2]$, $\textrm{Var}(x)$ et $\textrm{Cov}(x,x^2)$.
    1. La loi de Laplace de position fixée $\mu$ et d'échelle $b$ a pour statistique suffisante $T(x)=|x-\mu|$. Écrivez-la sous la forme de l':eqref:`eq_mdl-exp_family`, et utilisez $A$ pour calculer $\mathbb{E}\,|x-\mu|$ et $\textrm{Var}|x-\mu|$. Vérifiez la cohérence du résultat avec la variance $2b^2$ de la loi de Laplace.
    1. Pour $n$ observations gaussiennes, écrivez les deux équations d'égalisation des moments $\nabla A(\hat{\boldsymbol\eta})=\bar T$ et résolvez-les en $\hat\mu$ et $\hat\sigma^2$. Que se passe-t-il pour $n=1$ ? Reliez votre réponse à la condition selon laquelle $\bar T$ doit être une espérance atteignable.
   :exlabel:`ex_mdl-distributions-log-partition-moments`

<!--en:b67b2ede-->
1. [code] **Modèles probit et logit.** Pour deux classes dont l'écart de score vaut $m=z_1-z_2$, le modèle logit donne $P(y=1)=\operatorname{sigmoid}(m)$ et le modèle probit d'échelle de bruit $s$ donne $P(y=1)=\Phi\bigl(m/(\sqrt2\,s)\bigr)$.
    1. Montrez que la différence de deux variables de Gumbel standard indépendantes admet pour fonction de répartition $\operatorname{sigmoid}(x)$. La loi de Gumbel standard a pour variance $\pi^2/6$. Trouvez le facteur d'échelle $c$ pour lequel la loi de fonction de répartition $\operatorname{sigmoid}(cx)$ est de variance 1, comme la loi normale centrée réduite.
    1. Trouvez numériquement l'échelle $c$ qui minimise $\max_x|\operatorname{sigmoid}(cx)-\Phi(x)|$, ainsi que la valeur de ce maximum. Pourquoi cette échelle est-elle plus petite que celle de la question (a) ?
    1. Un exemple de la classe 2 se situe du mauvais côté de la frontière de décision, avec $m>0$. Montrez que sa log-vraisemblance négative $-\log\operatorname{sigmoid}(-m)$ sous le modèle logit est comprise entre $m$ et $m+e^{-m}$, et que sa dérivée par rapport à $m$ est strictement inférieure à 1. Utilisez l'encadrement $\frac{x}{1+x^2}\,\phi(x)\le1-\Phi(x)\le\frac{\phi(x)}{x}$ pour $x>0$ afin de montrer que sa log-vraisemblance négative $-\log\Phi\bigl(-m/(\sqrt2\,s)\bigr)$ sous le modèle probit croît comme $m^2/(4s^2)$, et que sa dérivée croît linéairement en $m$.
    1. Tirez 100 entrées $x\sim\mathcal N(1,1)$ de la classe 1 et 100 entrées $x\sim\mathcal N(-1,1)$ de la classe 2, et posez $m=wx+b$. Ajustez $(w,b)$ par maximum de vraisemblance sous chacun des deux modèles. Ajoutez ensuite trois exemples en $x=6$ étiquetés comme appartenant à la classe 2, puis réajustez. Pour chaque modèle, calculez le rapport entre la pente $w$ obtenue avec ces exemples mal étiquetés et la pente obtenue sans eux, et expliquez la différence entre les deux modèles à l'aide de la question (c). Calculez $\log\Phi$ avec une routine numériquement stable telle que `scipy.special.log_ndtr`.
   :exlabel:`ex_mdl-distributions-probit-logit`

<!--en:51ae1622-->
1. **Famille catégorielle minimale.** ● Encodez une issue catégorielle par un vecteur one-hot $\mathbf x\in\{0,1\}^K$ de probabilités de classe $\mathbf p=\mathrm{softmax}(\mathbf z)$, écrit sous forme de famille exponentielle avec $T(\mathbf x)=\mathbf x$, les paramètres naturels $\mathbf z$ et $A(\mathbf z)=\log\sum_ke^{z_k}$.
    1. Calculez $\nabla^2 A(\mathbf z)$ et montrez qu'elle est égale à la matrice de covariance $\operatorname{diag}(\mathbf p)-\mathbf p\mathbf p^\top$ du vecteur one-hot $\mathbf x$. Tout vecteur one-hot vérifie $\mathbf x\mathbf x^\top=\operatorname{diag}(\mathbf x)$. Montrez que $\nabla^2A(\mathbf z)\,\mathbf 1=\mathbf 0$, et que le gradient de la log-vraisemblance négative d'un jeu de données est orthogonal à $\mathbf 1$ en tout $\mathbf z$. On exécute une descente de gradient à petit pas sur les logits à partir d'un point initial $\mathbf z_0$, chaque classe apparaissant dans les données. Quelle fonction de $\mathbf z$ la descente de gradient ne modifie-t-elle jamais ? Vers lequel des minimiseurs converge-t-elle par conséquent ?
    1. Fixez $z_K=0$. On obtient ainsi une représentation minimale de paramètres $\boldsymbol\eta=(z_1,\dots,z_{K-1})$ et de statistique $T(\mathbf x)=(x_1,\dots,x_{K-1})$. Montrez que $\nabla^2A(\boldsymbol\eta)$ est définie positive dès que chaque $p_k>0$. Étant donné les effectifs par classe $n_1,\dots,n_K$, résolvez la condition d'égalisation des moments $\nabla A(\hat{\boldsymbol\eta})=\bar T$ pour obtenir l'estimateur du maximum de vraisemblance $\hat{\boldsymbol\eta}$. Que se passe-t-il lorsqu'une classe a un effectif $n_k=0$ ?
   :exlabel:`ex_mdl-distributions-minimal-categorical`

<!--en:194c095c-->
1. [code] **Régression de Poisson.** ● Un modèle linéaire généralisé pour données de comptage fait du paramètre naturel d'une loi de Poisson une fonction affine des caractéristiques : $y_i\mid\mathbf x_i\sim\mathrm{Poisson}(e^{\eta_i})$ avec $\eta_i=\mathbf w^\top\mathbf x_i+b$.
    1. À partir de la log-vraisemblance négative de l':eqref:`eq_mdl-exp_family_nll`, écrivez la perte en fonction de $(\mathbf w,b)$, puis calculez son gradient et sa hessienne. Montrez que la perte est convexe. Quelles équations l'annulation du gradient impose-t-elle aux moyennes ajustées $\hat m_i=e^{\hat\eta_i}$ ?
    1. Engendrez $n=1000$ exemples avec $\mathbf x_i\sim\mathcal N(\mathbf 0,\mathbf I_2)$, $\mathbf w=(-0.3,1.0)$ et $b=0.5$. En partant de zéro, ajustez $\mathbf u=(\mathbf w,b)$ par la méthode de Newton, qui itère le pas $\mathbf u\leftarrow\mathbf u-\bigl(\nabla^2L(\mathbf u)\bigr)^{-1}\nabla L(\mathbf u)$ pour la perte $L$, et vérifiez les équations de la question (a) en la solution obtenue.
    1. Multipliez chaque intensité par une variable indépendante $g_i\sim\mathrm{Gamma}(1,1)$, de moyenne $1$, de sorte que les comptages deviennent surdispersés tandis que leurs moyennes conditionnelles restent égales à $e^{\eta_i}$. Ajustez le modèle de Poisson sur $200$ jeux de données ainsi construits et sur $200$ jeux de données sans multiplicateur. Comparez la moyenne et l'écart-type des estimations sur l'ensemble des jeux de données. Expliquez le comportement de la moyenne à l'aide des équations de la question (a).
   :exlabel:`ex_mdl-distributions-poisson-regression`

<!--en:a682c82f-->
1. **Lois a priori conjuguées à partir des paramètres naturels.** ● Pour un paramètre naturel scalaire $\eta$, la loi a priori conjuguée de l':eqref:`eq_mdl-exp_family_conjugate` s'écrit $p(\eta)\propto\exp\bigl(\nu\,\eta-\kappa\,A(\eta)\bigr)$, et $n$ observations la mettent à jour selon $\nu\to\nu+\sum_i T(x_i)$ et $\kappa\to\kappa+n$.
    1. Pour la loi de Poisson, $\eta=\log\lambda$ et $A(\eta)=e^\eta$. Effectuez le changement de variable de $\eta$ vers $\lambda$, déterminant jacobien inclus, et montrez que la loi a priori induite sur $\lambda$ est une loi Gamma. Identifiez ses paramètres de forme et d'intensité, et vérifiez que la mise à jour reproduit la loi a posteriori Gamma de la :numref:`subsec_mdl-other-conjugate-pairs`.
    1. Pour la loi de Bernoulli, $\eta=\log\frac{\theta}{1-\theta}$ et $A(\eta)=\log(1+e^\eta)$. Montrez que la loi a priori sur $\theta$ est $\mathrm{Beta}(\nu,\kappa-\nu)$, et déterminez les valeurs de $(\nu,\kappa)$ pour lesquelles elle est normalisable.
    1. Prenez la loi a priori plate sur le logit, $\nu=\kappa=0$. Quelle densité induit-elle sur $\theta$, et cette densité est-elle normalisable ? Après $x$ faces en $n$ lancers, quand la loi a posteriori est-elle normalisable, et quelle est sa moyenne ? Comparez-la à la moyenne de la loi a posteriori de l':eqref:`eq_mdl-beta_posterior` obtenue sous la loi a priori uniforme $\mathrm{Beta}(1,1)$ sur $\theta$. Qu'enseigne cette comparaison sur l'expression « une loi a priori plate » ?
   :exlabel:`ex_mdl-distributions-conjugate-recipe`

<!--en:2a77e68d-->
[Discussions](https://d2l.discourse.group/t/36862)

<!--en:c3ce7f3d-->
La famille exponentielle : statistiques suffisantes, cumulants, entropie maximale et conjugaison<br>**forme canonique $h(\mathbf{x})\exp(\boldsymbol{\eta}^\top T(\mathbf{x}) - A(\boldsymbol{\eta}))$ · entropie maximale · $\nabla A = \mathbb{E}[T]$ et $\nabla^2 A = \mathrm{Cov}(T)$ · GLM · origines du softmax · lois a priori conjuguées**

<!--en:75ed21f2-->
::: {.slide title="Quatre régressions, quatre pertes, un seul gradient"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:07628c5b-->
- **Une règle d'entraînement universelle :** les régressions linéaire, logistique, softmax et de Poisson partagent exactement la même formule de gradient parce que leurs distributions cibles appartiennent à la **famille exponentielle**.

<!--en:0a86fbf5-->
- **Quatre bénéfices de la forme canonique :** dérivées génératrices des cumulants ($\nabla A = \mathbb{E}[T]$, $\nabla^2 A = \mathrm{Cov}(T)$), maximum de vraisemblance convexe par égalisation des moments, entropie maximale et lois a priori conjuguées additives.

<!--en:e5f2fc89-->
::: {.slide title="Réécrire la loi de Bernoulli sous forme exponentielle"}

<!--en:734253f8-->
[Émergence de la log-cote et de la fonction softplus]{.kicker}

<!--en:803e3459-->
- **Paramètre naturel (fonction logit) :** $\eta = \log\frac{p}{1-p} \in \mathbb{R}$, inversé par la sigmoïde logistique $p = \mathrm{sigmoid}(\eta) = (1 + e^{-\eta})^{-1}$.

<!--en:4d7d6788-->
- **Log-partition (fonction softplus) :** $A(\eta) = -\log(1-p) = \log(1 + e^\eta)$ normalise $P(X = x) = \exp(\eta x - A(\eta))$.

<!--en:c7a6e133-->
::: {.slide title="La famille exponentielle canonique"}

<!--en:a89b98d4-->
[Définition générale et statistiques suffisantes]{.kicker}

<!--en:63a52229-->
- **Quatre briques :** mesure de base sans paramètre $h(\mathbf{x}) \ge 0$, statistique suffisante $T(\mathbf{x}) \in \mathbb{R}^d$, paramètre naturel $\boldsymbol{\eta} \in \mathbb{R}^d$ et fonction de log-partition normalisatrice $A(\boldsymbol{\eta}) = \log \int h(\mathbf{x})e^{\boldsymbol{\eta}^\top T(\mathbf{x})}\,d\mathbf{x}$.

<!--en:36fd2bb8-->
- **Pourquoi $T(\mathbf{x})$ est suffisante :** sur $n$ tirages i.i.d., $\boldsymbol{\eta}$ n'interagit avec le jeu de données qu'à travers la somme de taille fixe $\sum_{i=1}^n T(\mathbf{x}_i)$.

<!--en:b9c0432b-->
::: {.slide title="Catalogue des membres de la famille exponentielle"}

<!--en:fed34223-->
[Unification des distributions discrètes et continues]{.kicker}

<!--en:cf9c1f3a-->
Chaque ligne ci-dessous s'écrit $p(\mathbf{x} \mid \boldsymbol{\eta}) = h(\mathbf{x})\exp(\boldsymbol{\eta}^\top T(\mathbf{x}) - A(\boldsymbol{\eta}))$ :

<!--en:44cc99cc-->
| Distribution | Mesure de base $h(\mathbf{x})$ | Statistique suffisante $T(\mathbf{x})$ | Paramètre naturel $\boldsymbol{\eta}$ | Log-partition $A(\boldsymbol{\eta})$ |

<!--en:6e12c38f-->
| **$\mathrm{Binomial}(n, p)$** ($n$ fixé) | $\binom{n}{x}$ | $x \in \{0, \dots, n\}$ | $\log\frac{p}{1-p}$ | $n\log(1 + e^\eta)$ |

<!--en:d6b14db7-->
| **$\mathrm{Categorical}(\mathbf{p})$** | $1$ | Vecteur one-hot $\mathbf{y} \in \{0, 1\}^K$ | Logits $\mathbf{z} \in \mathbb{R}^K$ | $\log \sum_{k=1}^K e^{z_k}$ |

<!--en:2ae19f18-->
| **$\mathrm{Laplace}(\mu, b)$** ($\mu$ fixé) | $1$ | $\|x - \mu\|$ | $-1/b < 0$ | $\log(-2/\eta)$ |

<!--en:5bf456a9-->
::: {.slide title="Qu'est-ce qui échappe à la famille exponentielle ?"}

<!--en:dbc1f862-->
[Support mobile et non-convexité à queues lourdes]{.kicker}

<!--en:de238aa4-->
- **Support mobile ($\mathrm{Unif}(0, \theta)$) :** comme le support $[0, \theta]$ dépend de $\theta$, l'estimateur du maximum de vraisemblance est l'extrême empirique $\hat{\theta}_{\mathrm{MLE}} = \max_i x_i$ plutôt qu'une moyenne égalisant les moments.

<!--en:bdb460e7-->
- **Queues lourdes algébriques (loi $t_\nu(\mu)$ de Student) :** le produit $\prod_{i=1}^n \bigl(1 + (x_i-\mu)^2/\nu\bigr)^{-(\nu+1)/2}$ ne possède pas de statistique suffisante de dimension fixe (théorème de Pitman-Koopman-Darmois), ce qui rend sa log-vraisemblance négative **non convexe** avec plusieurs minimums locaux.

<!--en:aaa0ffca-->
::: {.slide title="Le dé pipé de Jaynes et l'entropie maximale"}

<!--en:656a1723-->
[D'où provient la forme exponentielle]{.kicker}

<!--en:8c2e5588-->
- **L'entropie de Shannon** mesure la surprise moyenne (en nats) :
  $$H[p] = -\sum_{k=1}^K p_k \log p_k \quad (\text{fair die: } H = \log 6 \approx 1.792)$$

<!--en:aab796fa-->
- **L'énigme de Jaynes :** un dé à 6 faces donne en moyenne $\mathbb{E}[k] = 4.5$ au lieu de $3.5$. Placer une masse $1/2$ sur $\{3, 6\}$ atteint la moyenne $4.5$, mais postule que les faces $\{1, 2, 4, 5\}$ sont impossibles ($H = \log 2 \approx 0.693$).

<!--en:eb855354-->
- **Principe d'entropie maximale :** la distribution la moins engagée compatible avec $\mathbb{E}[k] = 4.5$ est la **déformation exponentielle** :
  $$p_k = \frac{e^{\eta k}}{\sum_{j=1}^6 e^{\eta j}}, \quad \eta \approx 0.371 \quad (H \approx 1.614)$$

<!--en:97aff252-->
::: {.slide title="Trouver la déformation d'entropie maximale par dichotomie"}

<!--en:5edd62b5-->
[Monotonie de la statistique moyenne]{.kicker}

<!--en:bbd439f7-->
Le lancer moyen $\sum_k k\,p_k(\eta)$ croît strictement avec $\eta$ (dérivée $\mathrm{Var}_\eta(k) > 0$), si bien que 50 pas de dichotomie trouvent $\eta \approx 0.371$ :

<!--en:a21bdc60-->
**Perte minimale d'entropie :** la déformation exponentielle ne cède que $\log 6 - 1.614 \approx 0.18\text{ nats}$ d'entropie pour déplacer la moyenne de $3.5$ à $4.5$, contre $1.10\text{ nats}$ perdus par la distribution à deux points sur $\{3, 6\}$.

<!--en:ff20300f-->
::: {.slide title="Inégalité de Gibbs : la divergence KL est positive ou nulle"}

<!--en:95148b1d-->
[Une seule tangente prouve l'optimalité globale]{.kicker}

<!--en:ad550695-->
- **Démonstration par la tangente ($\log u \le u - 1$) :** substituer $u = p(\mathbf{x})/q(\mathbf{x})$ donne $-D_{\mathrm{KL}}(q \| p) \le \sum_{q>0} q(\mathbf{x})\bigl(\frac{p(\mathbf{x})}{q(\mathbf{x})} - 1\bigr) = \sum_{q>0} p(\mathbf{x}) - 1 \le 0$.

<!--en:fe5c60d1-->
- **Unicité :** l'égalité $\log u = u - 1$ n'a lieu qu'en $u = 1$, ce qui impose $p(\mathbf{x}) = q(\mathbf{x})$ partout.

<!--en:1d938266-->
::: {.slide title="Le théorème d'entropie maximale et ses corollaires"}

<!--en:0a73a7e9-->
[Pourquoi toute loi MaxEnt sous contraintes de moments appartient à la famille exponentielle]{.kicker}

<!--en:b1997ea0-->
On définit l'entropie relative à la mesure de base $h(\mathbf{x})$ par $H_h[q] = -\sum_{\mathbf{x}} q(\mathbf{x})\log\frac{q(\mathbf{x})}{h(\mathbf{x})}$.

<!--en:12a9ed25-->
**Proposition (entropie maximale) :** soit $p(\mathbf{x}) = h(\mathbf{x})\exp(\boldsymbol{\eta}^\top T(\mathbf{x}) - A(\boldsymbol{\eta}))$, et soit $q$ *n'importe quelle* distribution ayant les mêmes statistiques moyennes, $\mathbb{E}_q[T(\mathbf{x})] = \mathbb{E}_p[T(\mathbf{x})]$. Alors :

<!--en:fda14fd8-->
- **Démonstration en deux lignes :** décomposer $\log\frac{q}{h} = \log\frac{q}{p} + \log\frac{p}{h}$. La première somme vaut $-D_{\mathrm{KL}}(q \| p) \le 0$. Comme $\log\frac{p}{h} = \boldsymbol{\eta}^\top T(\mathbf{x}) - A(\boldsymbol{\eta})$ est linéaire en $T$, la seconde somme ne dépend de $q$ qu'à travers sa moyenne contrainte : $-\boldsymbol{\eta}^\top\mathbb{E}_q[T] + A(\boldsymbol{\eta}) = -\boldsymbol{\eta}^\top\mathbb{E}_p[T] + A(\boldsymbol{\eta}) = H_h[p]$. $\blacksquare$

<!--en:c635a798-->
- **Corollaires classiques :**
  * **Aucune contrainte ($T \equiv 0$, $h \equiv 1$ sur $K$ issues) :** loi uniforme ($H = \log K$).
  * **Moyenne $\mu$ et variance $\sigma^2$ fixées sur $\mathbb{R}$ ($T(x) = (x, x^2)$, $h \equiv 1$) :** loi gaussienne $\mathcal{N}(\mu, \sigma^2)$.
  * **Moyenne $m$ fixée sur $\{0, 1, 2, \dots\}$ ($T(k) = k$) :** $\mathrm{Poisson}(m)$ si $h(k) = 1/k!$, ou loi géométrique $\mathrm{Geometric}$ si $h(k) = 1$.

<!--en:4e96a6de-->
::: {.slide title="Propriété des moments : dérivées de A(η)"}

<!--en:41fb24d5-->
[Génération des cumulants et convexité]{.kicker}

<!--en:c1912d00-->
- **Génération des moments par dérivation :** dériver une fois $A(\boldsymbol{\eta}) = \log \int h(\mathbf{x})e^{\boldsymbol{\eta}^\top T(\mathbf{x})}\,d\mathbf{x}$ livre l'espérance de $T(\mathbf{x})$ ; la dériver deux fois livre sa matrice de covariance.

<!--en:c930c4ce-->
- **Convexité universelle :** toute matrice de covariance étant semi-définie positive, $A(\boldsymbol{\eta})$ et la log-vraisemblance négative sont **toujours convexes** en $\boldsymbol{\eta}$.

<!--en:3b5cd594-->
::: {.slide title="Calculer les moments par différentiation automatique"}

<!--en:53c763aa-->
[Vérification analytique et par autograd]{.kicker}

<!--en:cd4e1500-->
- **Bernoulli ($A(\eta) = \log(1 + e^\eta)$) :** $A'(\eta) = \mathrm{sigmoid}(\eta) = p$ et $A''(\eta) = \mathrm{sigmoid}(\eta)(1 - \mathrm{sigmoid}(\eta)) = p(1 - p)$.

<!--en:77a2b94a-->
- **Poisson ($A(\eta) = e^\eta$ avec $\eta = \log\lambda$) :** comme $e^\eta$ est sa propre dérivée, $A'(\eta) = A''(\eta) = e^\eta = \lambda$, ce qui explique en une ligne pourquoi l'espérance d'une loi de Poisson égale sa variance.

<!--en:1e4d1412-->
::: {.slide title="Calculer les moments par différentiation automatique (suite)"}

<!--en:53c763aa-2-->
[Vérification analytique et par autograd]{.kicker}

<!--en:61ce9ed5-->
::: {.slide title="Maximum de vraisemblance et égalisation convexe des moments"}

<!--en:27e361ad-->
[Optimisation globale de la log-vraisemblance]{.kicker}

<!--en:db81be44-->
- Pour $n$ observations i.i.d. $\mathbf{x}_1, \dots, \mathbf{x}_n$, la log-vraisemblance négative est convexe en $\boldsymbol{\eta}$ :
  $$\mathcal{L}(\boldsymbol{\eta}) = n\,A(\boldsymbol{\eta}) - \boldsymbol{\eta}^\top \sum_{i=1}^n T(\mathbf{x}_i) - \sum_{i=1}^n \log h(\mathbf{x}_i)$$

<!--en:c7596c75-->
- **Condition d'optimalité par égalisation des moments ($\nabla_{\boldsymbol{\eta}} \mathcal{L} = \mathbf{0}$) :**
  $$\nabla A(\hat{\boldsymbol{\eta}}) = \bar{T} = \frac{1}{n}\sum_{i=1}^n T(\mathbf{x}_i)$$

<!--en:05776037-->
- **Pièce ($9/13$ faces) :** $\mathrm{sigmoid}(\hat{\eta}) = \frac{9}{13} \implies \hat{\eta} = \log\frac{9}{4} \approx 0.811$. En $\hat{\eta}$, la perte moyenne par lancer égale l'entropie de la pièce ajustée ($0.617\text{ nats/flip}$).

<!--en:01bf27d6-->
::: {.slide title="Divergence au bord et logits redondants"}

<!--en:51edc476-->
[Quand l'égalisation des moments n'a pas de solution finie ou unique]{.kicker}

<!--en:9b86decc-->
- **Moyennes de bord inatteignables ($13/13$ faces) :** comme $\mathrm{sigmoid}(\eta) \in (0, 1)$ est ouvert, $\bar{T} = 1$ n'admet aucune solution finie ($\hat{\eta} \to +\infty$, tout comme une régression logistique linéairement séparable sans décroissance des poids).

<!--en:cd60726f-->
- **Logits softmax non minimaux :** la somme des coordonnées one-hot valant $\mathbf{1}^\top \mathbf{y} = 1$, la translation $\mathbf{z} \to \mathbf{z} + c\mathbf{1}$ laisse les probabilités inchangées, propriété exploitée par `logsumexp` ($c = \max_k z_k$) pour éviter tout dépassement de capacité.

<!--en:a9728f43-->
::: {.slide title="Modèles linéaires généralisés et liens canoniques"}

<!--en:62f2d42e-->
[Pourquoi toute perte standard a pour gradient Entrée × (Prédiction − Cible)]{.kicker}

<!--en:f87ef7f3-->
- **Lien canonique ($\boldsymbol{\eta} = \mathbf{W}^\top\mathbf{x}$) :** la dérivation en chaîne via $\nabla_{\boldsymbol{\eta}} A(\boldsymbol{\eta}) = \boldsymbol{\mu}(\mathbf{x})$ produit l'entrée multipliée par l'erreur de prédiction pour toute perte de la famille exponentielle.

<!--en:7c5982ff-->
- **Quatre têtes de GLM :** identité $\eta$ (régression linéaire), $\mathrm{sigmoid}(\eta)$ (logistique), $\mathrm{softmax}(\boldsymbol{\eta})$ (multiclasse) et $e^\eta$ (régression de comptage de Poisson).

<!--en:a589a4e3-->
::: {.slide title="Origines du softmax : utilité bruitée et Gumbel-max"}

<!--en:5ecb751d-->
[Théorie du choix discret et échantillonnage catégoriel exact]{.kicker}

<!--en:c0eb245f-->
Supposons qu'un décideur retienne la classe ayant le plus grand score perturbé par du bruit, $y = \operatorname{argmax}_{k \in \{1,\dots,K\}}(z_k + \epsilon_k)$ :

<!--en:6ea75f09-->
- **Pourquoi le bruit gaussien ($\epsilon_k \sim \mathcal{N}(0, s^2)$) bloque dès $K > 2$ :** le modèle **probit** $P(y=1) = \Phi\!\left(\frac{z_1 - z_2}{\sqrt{2}s}\right)$ requiert une intégrale numérique de dimension $(K-1)$ sans forme analytique dès que $K \ge 3$.

<!--en:76138d81-->
- **Proposition (le bruit de Gumbel engendre le softmax) :** si $\epsilon_1, \dots, \epsilon_K$ sont des variables de **Gumbel** standard i.i.d. de fonction de répartition $G(t) = \exp(-e^{-t})$, alors $z_j + \epsilon_j$ a pour fonction de répartition $\exp(-e^{z_j}e^{-t})$. L'intégration sur le score gagnant $t = z_k + \epsilon_k$ avec $S = \sum_{j=1}^K e^{z_j}$ et $v = e^{-t}$ se calcule analytiquement :
  $$P\Bigl(\operatorname*{argmax}_j (z_j + \epsilon_j) = k\Bigr) = \int_{-\infty}^{\infty} e^{z_k}e^{-t}\exp(-Se^{-t})\,dt = e^{z_k}\int_0^{\infty} e^{-Sv}\,dv = \frac{e^{z_k}}{\sum_{j=1}^K e^{z_j}}$$

<!--en:1c51e145-->
- **Log-sum-exp comme maximum lisse :** le score gagnant vérifie lui-même $\max_j(z_j + \epsilon_j) \sim \mathrm{Gumbel}(\log \sum_j e^{z_j})$, et son gradient par rapport à $\mathbf{z}$ est le vecteur softmax.

<!--en:8e1ea261-->
::: {.slide title="L'astuce de Gumbel-max et l'échelle de température"}

<!--en:57e1ad1c-->
[Trois visions convergentes du softmax]{.kicker}

<!--en:269a405a-->
- **1. Échantillonneur de Gumbel-max :** puisque $\operatorname{argmax}_k(z_k + T\epsilon_k) = \operatorname{argmax}_k(z_k/T + \epsilon_k)$, ajouter un bruit de Gumbel d'échelle $T > 0$ et prendre l'argmax tire des échantillons exacts selon $\mathrm{softmax}(\mathbf{z}/T)$.

<!--en:7e204b39-->
- **2. Physique statistique (loi de Boltzmann) :** à la température $T$ pour des énergies d'état $E_k = -z_k$, l'équilibre thermique attribue $p_k \propto e^{-E_k/T} = e^{z_k/T}$ (qui est aussi la loi d'entropie maximale à logit moyen $\sum_k p_k z_k$ fixé).

<!--en:9a5c56e1-->
- **3. Queues probit et logit :** bien que $|\mathrm{sigmoid}(1.7x) - \Phi(x)| < 0.01$, sur une valeur aberrante mal étiquetée ($m \gg 0$) la perte logit croît linéairement ($\sim m$) tandis que la perte probit croît de façon quadratique ($\sim m^2/4s^2$).

<!--en:12909654-->
::: {.slide title="L'astuce de Gumbel-max et l'échelle de température (suite)"}

<!--en:57e1ad1c-2-->
[Trois visions convergentes du softmax]{.kicker}

<!--en:8d5ec2cc-->
Vérification de l'échantillonneur de Gumbel-max sur $\mathbf{z} = (2, 1, 0.1, -1)$ à travers $10^5$ essais pour $T = 1$ et $T = 2$ :

<!--en:2e0f165e-->
::: {.slide title="Mise à jour bayésienne et loi a priori conjuguée bêta"}

<!--en:b1539098-->
[Des estimations ponctuelles aux distributions a posteriori]{.kicker}

<!--en:17bd9033-->
- **Pseudo-comptages additifs :** les paramètres a priori $(a, b)$ agissent comme des faces et des piles virtuels ajoutés directement aux comptages observés $(x, n-x)$.

<!--en:8399a6e0-->
- **Moyenne et mode :** la moyenne a posteriori $\frac{a+x}{a+b+n}$ utilise les pseudo-comptages $(a, b)$ (donnant la règle de Laplace $\frac{x+1}{n+2} = \frac{2}{3}$ sous $\mathrm{Beta}(1,1)$), tandis que le mode $\frac{a+x-1}{a+b+n-2}$ utilise $(a-1, b-1)$.

<!--en:c0f2cdd9-->
::: {.slide title="Contraction a posteriori et lois a priori non conjuguées sur grille"}

<!--en:fdd53a3b-->
[Mise à jour bêta analytique et intégration numérique 1D]{.kicker}

<!--en:d506b15b-->
- **Contraction à la vitesse $1/\sqrt{n}$ :** en partant de $\mathrm{Beta}(1, 1)$, $9/13$ faces donnent $\mathrm{Beta}(10, 5)$ ($\mathrm{sd} \approx 0.118$) ; $90/130$ faces donnent $\mathrm{Beta}(91, 41)$ ($\mathrm{sd} \approx 0.040$, réduit d'un facteur $\sqrt{133/16} \approx 2.9\times$).

<!--en:4d084765-->
- **Loi a priori non conjuguée ($\eta \sim \mathcal{N}(0, 1)$ sur la log-cote) :** par changement de variables, $p(\theta) = \frac{\phi(\eta)}{\theta(1-\theta)}$ n'est pas une densité bêta, mais en 1D une grille fine normalise directement $p(\theta)P(x\mid\theta)$ :

<!--en:7801c83b-->
::: {.slide title="Conjugaison universelle et lissage de Dirichlet"}

<!--en:2fbb70db-->
[Lois a priori générales de la famille exponentielle]{.kicker}

<!--en:988f871a-->
**Proposition (loi a priori conjuguée universelle) :** toute vraisemblance de la famille exponentielle $p(\mathbf{x} \mid \boldsymbol{\eta}) = h(\mathbf{x})\exp(\boldsymbol{\eta}^\top T(\mathbf{x}) - A(\boldsymbol{\eta}))$ admet une loi a priori conjuguée paramétrée par une pseudo-somme de statistiques $\boldsymbol{\nu} \in \mathbb{R}^d$ et une pseudo-taille d'échantillon $\kappa > 0$ :

<!--en:8906cc36-->
| Couple conjugué | Densité a priori | Données observées ($n$ tirages) | Mise à jour a posteriori | Application pratique en AA |

<!--en:7f97e97a-->
| **Bêta-binomial** | $\mathrm{Beta}(\theta \mid a, b)$ | $x$ faces, $n - x$ piles | $\mathrm{Beta}(a + x,\ b + n - x)$ | Exactitude binaire et taux de clics A/B |

<!--en:fcf0ad5f-->
| **Gamma-Poisson** | $\mathrm{Gamma}(\lambda \mid a, b)$ | Comptage total $\sum_{i=1}^n x_i$ | $\mathrm{Gamma}(a + \sum_i x_i,\ b + n)$ | Estimation de taux d'arrivée ($a$ événements sur $b$ fenêtres) |

<!--en:3aae0783-->
| **Dirichlet-multinomial** | $\mathrm{Dir}(\mathbf{p} \mid \mathbf{a}) \propto \prod_{k=1}^K p_k^{a_k - 1}$ | Vecteur d'effectifs $\mathbf{x}$ | $\mathrm{Dir}(\mathbf{a} + \mathbf{x})$ | **Lissage +1 :** effectifs $(3,0,1)$ avec $\mathrm{Dir}(\mathbf{1}) \to$ moyenne $(4/7, 1/7, 2/7) \ne 0$ |

<!--en:19d0e625-->
::: {.slide title="Vérification des acquis : cumulants, GLM et conjugaison"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:cad67d0d-->
Vérifiez la maîtrise de la famille exponentielle sur trois exercices :

<!--en:f7aba96d-->
1. **Moments issus de la log-partition :** la loi exponentielle $\mathrm{Exp}(\lambda)$ a pour statistique $T(x) = x$, pour paramètre naturel $\eta = -\lambda < 0$ et pour log-partition $A(\eta) = -\log(-\eta)$. Calculer $A'(\eta)$ et $A''(\eta)$ pour retrouver $\mathbb{E}[X]$ et $\mathrm{Var}(X)$.

<!--en:dc5fd1c0-->
2. **Pas de gradient d'un GLM de Poisson :** un modèle de régression de Poisson à lien canonique ($\hat{\lambda} = e^\eta$ avec $\eta = \mathbf{w}^\top\mathbf{x}$) prédit $\hat{\lambda} = 3$ pour l'entrée $\mathbf{x}$ et observe le comptage $y = 5$. Quel est le gradient de la log-vraisemblance négative par rapport à $\eta$ et à $\mathbf{w}$ ?

<!--en:834924b9-->
3. **Lissage additif de Dirichlet :** un vocabulaire de 4 mots présente les comptages observés $\mathbf{x} = (5, 0, 1, 0)$ ($n = 6$). Quel est le vecteur de probabilités du maximum de vraisemblance par rapport à la moyenne a posteriori sous une loi a priori uniforme $\mathrm{Dir}(1, 1, 1, 1)$ ?

<!--en:557b98b6-->
**Réponses :**

<!--en:a54dffd4-->
1. $A'(\eta) = -\frac{1}{\eta} = \mathbf{\frac{1}{\lambda} = \mathbb{E}[X]}$ et $A''(\eta) = \frac{1}{\eta^2} = \mathbf{\frac{1}{\lambda^2} = \mathrm{Var}(X)}$.

<!--en:3dcfc7a4-->
2. D'après $\nabla_\eta \mathcal{L} = \mu - T(y)$, le gradient par rapport à $\eta$ vaut **$3 - 5 = -2$**, et par rapport à $\mathbf{w}$ vaut **$-2\mathbf{x}$** (un pas de descente de gradient accroît donc $\eta$ et pousse $\hat{\lambda}$ vers $5$).

<!--en:a3bdbeb2-->
3. $\hat{\mathbf{p}}_{\mathrm{MLE}} = (5/6, 0, 1/6, 0)$ attribue une probabilité nulle aux mots absents. La loi a posteriori associée à $\mathrm{Dir}(1,1,1,1)$ est $\mathrm{Dir}(6, 1, 2, 1)$, de moyenne a posteriori **$(0.6, 0.1, 0.2, 0.1)$**.

<!--en:4f655948-->
::: {.slide title="Résumé : la famille exponentielle"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:0b8311d5-->
| Propriété clé | Énoncé mathématique | Résultat sur la pièce / repère | Portée en apprentissage profond |

<!--en:8b294cd7-->
| **Forme canonique** | $p(\mathbf{x}\mid\boldsymbol{\eta}) = h(\mathbf{x})\exp(\boldsymbol{\eta}^\top T(\mathbf{x}) - A(\boldsymbol{\eta}))$ | Bernoulli : $\eta = \log\frac{p}{1-p}$, $A(\eta) = \log(1+e^\eta)$ | Unifie Bernoulli, catégorielle, gaussienne, Poisson |

<!--en:316cb7d6-->
| **Statistiques suffisantes** | $\prod_{i=1}^n p(\mathbf{x}_i\mid\boldsymbol{\eta}) \propto \exp(\boldsymbol{\eta}^\top \sum_i T(\mathbf{x}_i) - nA(\boldsymbol{\eta}))$ | Le total de faces $\sum_i x_i = 9$ résume toute l'information | Compresse tout jeu de données en sommes de taille fixe |

<!--en:695d4855-->
| **Entropie maximale** | $H_h[q] = H_h[p] - D_{\mathrm{KL}}(q \| p) \le H_h[p]$ si $\mathbb{E}_q[T]=\mathbb{E}_p[T]$ | Dé pipé ($\mathbb{E}=4.5$) : loi $p_k \propto e^{0.371k}$ | Explique l'émergence des lois gaussienne, Poisson et Boltzmann |

<!--en:388932f6-->
| **Dérivées des cumulants** | $\nabla A(\boldsymbol{\eta}) = \mathbb{E}[T(\mathbf{x})]$ ; $\nabla^2 A(\boldsymbol{\eta}) = \mathrm{Cov}(T(\mathbf{x})) \succeq \mathbf{0}$ | Poisson $A(\eta) = e^\eta \implies \text{mean} = \text{var} = \lambda$ | Prouve la convexité globale de $A(\boldsymbol{\eta})$ et de la NLL |

<!--en:ad1b747e-->
| **Égalisation des moments et GLM** | $\nabla A(\hat{\boldsymbol{\eta}}) = \bar{T}$ ; $\nabla_{\mathbf{W}}\mathcal{L} = \mathbf{x}(\boldsymbol{\mu}(\mathbf{x}) - T(y))^\top$ | $\mathrm{sigmoid}(\hat{\eta}) = 9/13$ ; diverge si $\bar{T} \in \{0, 1\}$ | Gradient universel en sortie pour toutes les pertes canoniques |

<!--en:6e7283ad-->
| **Softmax et conjugaison** | $\operatorname{argmax}_k(z_k + T\epsilon_k) \sim \mathrm{softmax}(\mathbf{z}/T)$ ; $\boldsymbol{\nu} \to \boldsymbol{\nu}+\sum_i T_i$ | $\mathrm{Beta}(1,1) \to \mathrm{Beta}(10,5)$, moyenne $2/3$ | Échantillonnage de Gumbel-max, température et lissage de Laplace |
