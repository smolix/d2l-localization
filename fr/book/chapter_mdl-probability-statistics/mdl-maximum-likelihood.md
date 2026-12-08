<!--en:3644fdb1-->
# Maximum de vraisemblance

<!--en:e92cc6a3-->
Supposons que nous lancions une pièce treize fois et que nous observions neuf faces et quatre piles. N'importe qui estimerait la probabilité d'obtenir face à $9/13\approx 0.69$. Pourtant, deux questions naturelles surgissent aussitôt : pourquoi ce nombre précis, et quel crédit devons-nous lui accorder ? La pièce pourrait-elle malgré tout être équilibrée ?

<!--en:c68c9c18-->
Un seul principe répond à ces deux questions : choisir les paramètres sous lesquels les données observées sont les plus probables. C'est le principe du *maximum de vraisemblance*, et il sous-tend presque toutes les fonctions de perte d'entraînement de ce livre. Pour la pièce, il renvoie $9/13$. Pour un réseau de neurones, il convertit une hypothèse sur le bruit affectant les cibles en la perte que nous minimisons : l'erreur quadratique et l'entropie croisée, que les chapitres précédents avaient adoptées parce qu'elles fonctionnent bien, découlent toutes deux de cette démarche. Fait remarquable, cette même perte nous indique aussi avec quelle précision les données cernent les paramètres. Plus la perte s'incurve fortement autour de son minimum, plus la barre d'erreur est étroite ; pour notre pièce, cette courbure nous dira si treize lancers suffisent à écarter l'hypothèse d'une pièce équilibrée.

<!--en:cc540d0a-->
Précédemment, la :numref:`sec_mdl-statistics` a mesuré l'erreur d'estimateurs donnés sous forme analytique, tels qu'une moyenne empirique ou une proportion empirique. Ici, l'estimateur est défini par un problème d'optimisation, et sa barre d'erreur découle directement de la perte elle-même. Nous montrons d'abord comment les pertes usuelles des chapitres antérieurs procèdent du maximum de vraisemblance. Nous abordons ensuite le cœur de la section : quelle est la précision de l'estimateur du maximum de vraisemblance ? Son résultat principal – à savoir que l'erreur d'estimation devient gaussienne lorsque l'échantillon grandit, avec une variance fixée par la courbure de la perte – est celui qu'il faut retenir. Enfin, l'observation de trois faces d'affilée montrera ce qui se dérègle lorsque les données sont rares, et comment une croyance a priori formulée avant de voir les données se traduit par un terme de régularisation. Les modèles dans lesquels une partie de chaque observation demeure cachée suivront à la :numref:`sec_mdl-latent-em-elbo`.

<!--en:41bbec26-->
## Le principe du maximum de vraisemblance

<!--en:00296956-->
Un modèle probabiliste attribue une probabilité à chaque jeu de données qu'il aurait pu engendrer. Une fois les données recueillies, nous inversons ce point de vue : nous maintenons les données observées fixes et demandons quelle était leur probabilité sous chaque choix candidat des paramètres.

<!--en:08a25fd0-->
Notons $\boldsymbol{\theta}$ les paramètres d'un modèle et $X$ le jeu de données observé. La **vraisemblance** est la probabilité des données observées (ou, pour des données continues, leur densité) vue comme une fonction des paramètres, $P(X\mid\boldsymbol{\theta})$. L'**estimation du maximum de vraisemblance** (MLE) est la valeur des paramètres qui maximise cette fonction :

<!--en:87107ceb-->
Parmi tous les paramètres candidats, l'estimateur du maximum de vraisemblance est celui sous lequel ce que nous avons effectivement observé était le plus probable. Remarquez que cette règle traite $\boldsymbol{\theta}$ comme une constante inconnue et non comme une variable aléatoire : elle attribue des probabilités aux jeux de données, jamais aux valeurs des paramètres. Cette distinction prendra toute son importance lorsque nous introduirons les distributions a priori à la :numref:`subsec_mdl-map`.

<!--en:9de53f69-->
### La pièce de monnaie

<!--en:72271f94-->
Une pièce biaisée constitue le modèle le plus simple sur lequel dérouler ce principe jusqu'au bout. Son unique paramètre est la probabilité $\theta$ d'obtenir face. À la :numref:`sec_mdl-distributions`, nous notions ce nombre $p$ ; maintenant qu'il s'agit d'une inconnue à estimer, nous le notons $\theta$. Comme les lancers sont indépendants, leurs probabilités se multiplient, de sorte qu'une suite précise comportant $n_H$ faces et $n_T$ piles a pour probabilité

<!--en:b9162c58-->
Vue comme fonction de $\theta$, cette expression est la vraisemblance. Pour notre suite de treize lancers HHHTHTTHHHHHT, qui compte $n_H=9$ faces et $n_T=4$ piles, elle vaut $\theta^9(1-\theta)^4$. Une pièce équilibrée attribue à cette suite la probabilité $2^{-13}\approx 1.2\times10^{-4}$, tandis qu'une pièce de paramètre $\theta=9/13$ lui attribue $3.3\times10^{-4}$, soit environ $2.7$ fois plus.

<!--en:e8a8035e-->
Pour localiser le maximum, commençons par prendre le logarithme. Comme le logarithme est strictement croissant, il ne modifie pas l'emplacement du maximum tout en transformant le produit en une somme immédiate à dériver. Annuler la dérivée donne

<!--en:f845be7a-->
Les bornes $\theta=0$ et $\theta=1$ attribuent une probabilité nulle à toute suite contenant à la fois des faces et des piles ; le maximum se trouve donc nécessairement à l'intérieur $(0,1)$, et ce point stationnaire est bien le maximiseur global. Répéter le même calcul pour la vraisemblance générale de l':eqref:`eq_mdl-coin-like` fournit

<!--en:99261961-->
L'estimation du maximum de vraisemblance du biais d'une pièce est tout simplement la fréquence observée de faces, conformément à l'intuition. Regardons toutefois la dérivée de plus près : en codant chaque lancer par $x\in\{0,1\}$ (avec $x=1$ pour face et $x=0$ pour pile), la dérivée s'écrit comme une somme d'un terme par lancer, $x/\theta-(1-x)/(1-\theta)$. Chaque terme est le gradient de la log-probabilité d'une observation isolée, et il jouera le premier rôle lorsque nous mesurerons la précision de $\hat\theta$.

<!--en:cc6aa2b7-->
Supposons maintenant que la même fréquence provienne de dix fois plus de lancers, soit $90$ faces sur $130$. L'estimation ponctuelle ne peut pas changer, puisqu'elle ne dépend que du rapport. Ce qui change, c'est la netteté avec laquelle les données la désignent. Ci-dessous, nous traçons les deux vraisemblances en divisant chacune par son maximum afin que les deux courbes partagent la même échelle verticale.

<!--en:725f24b2-->
Les deux courbes culminent en $9/13\approx 0.69$, mais la seconde est environ trois fois plus étroite. Plus loin dans cette section, nous convertirons la largeur de ce pic en une barre d'erreur précise.

<!--en:621112da-->
### La log-vraisemblance négative

<!--en:90c51331-->
La pièce nous a livré une solution analytique. Un modèle doté de millions de paramètres n'en possède aucune : il nous faut donc optimiser numériquement, or en arithmétique à virgule flottante la vraisemblance brute est inutilisable. Avec $n$ points de données indépendants, c'est un produit de $n$ probabilités,

<!--en:c899d086-->
chacune comprise dans $[0,1]$. Un milliard de facteurs proches de $1/2$ ont pour produit environ $(1/2)^{10^9}$, qui s'annule par soupassement dans tous les formats à virgule flottante bien avant que nous puissions calculer le moindre gradient.

<!--en:2f3b9197-->
Prendre le logarithme transforme ce produit en une somme qui demeure confortablement dans les bornes représentables :

<!--en:422baa99-->
Maximiser la vraisemblance équivaut donc à maximiser la *log-vraisemblance* $\log P(X\mid\boldsymbol{\theta})$. Comme les routines d'optimisation sont conçues pour minimiser des pertes plutôt que pour maximiser des objectifs, nous inversons le signe et définissons la **log-vraisemblance négative** (NLL) :

<!--en:bd443aad-->
La NLL est une somme d'un terme par observation, qui mesure la surprise du modèle devant chaque point de données. Pour la pièce, elle s'écrit $\ell(\theta) = -\big(n_H\log\theta + n_T\log(1-\theta)\big)$, et rien ne nous empêche de la minimiser par descente de gradient comme s'il n'existait aucune formule explicite. Ci-dessous, nous exécutons la descente de gradient sur près de neuf millions de lancers et comparons le résultat à $n_H/(n_H+n_T)$.

<!--en:f3aa628c-->
La descente de gradient atterrit en $0.9713$, en accord avec la fréquence observée sur toutes les décimales affichées. Le taux d'apprentissage $10^{-9}$ paraît minuscule, et c'est le fait de sommer la perte qui nous l'impose : le gradient d'une perte sommée sur près de neuf millions de lancers porte un facteur $n$, de sorte que le plus grand pas stable se réduit en proportion (:numref:`subsec_mdl-quadratic-model`). C'est la raison pour laquelle, tout au long de ce livre, les pertes sur mini-lots prennent la moyenne sur les exemples au lieu de les sommer.

<!--en:12d31a22-->
Le passage au logarithme confère également au gradient une forme additive limpide,

<!--en:1514f5ea-->
à raison d'un terme indépendant par exemple, alors qu'appliquer directement la règle de dérivation d'un produit à la vraisemblance engendrerait $n$ produits de $n-1$ facteurs. En conséquence, un mini-lot aléatoire d'exemples fournit un estimateur sans biais de $\nabla\ell$, ce qui rend possible la descente de gradient stochastique.

<!--en:9dab9615-->
## Les pertes comme log-vraisemblances négatives

<!--en:c6d5823b-->
Pour la pièce, nous avons établi la NLL directement à partir d'un modèle probabiliste. Dans les chapitres précédents, en revanche, nous avons posé directement des pertes d'entraînement telles que l'erreur quadratique et l'entropie croisée et nous les avons utilisées parce qu'elles fonctionnaient. La plupart de ces pertes classiques se révèlent être des log-vraisemblances négatives déguisées, ce qui signifie que choisir une fonction de perte revient à choisir un modèle probabiliste des données.

<!--en:c902b856-->
### Entropie croisée et plancher d'entropie

<!--en:0b93d8d9-->
La perte d'entraînement d'un classifieur est une NLL moyenne, et sa courbe d'entraînement se stabilise souvent à une valeur strictement positive au lieu d'atteindre zéro. Pour comprendre ce que représente cette valeur et jusqu'où elle peut descendre, réécrivons la NLL moyenne comme une somme sur les résultats distincts plutôt que sur les exemples individuels. Soit $\hat p_{\textrm{data}}$ la *distribution empirique* de l'échantillon : un résultat $x$ qui apparaît $n_x$ fois parmi les $n$ observations reçoit la probabilité $\hat p_{\textrm{data}}(x) = n_x/n$, sa fréquence observée. Pour notre séquence de lancers de pièce, $\hat p_{\textrm{data}}(\textrm{H}) = 9/13$ et $\hat p_{\textrm{data}}(\textrm{T}) = 4/13$.

<!--en:aae716fc-->
Regroupons maintenant la somme sur les points de données en une somme sur les *résultats distincts*, en réunissant toutes les observations vérifiant $x_i = x$. Pour la pièce, les neuf faces se regroupent en neuf exemplaires de $\log p_{\boldsymbol{\theta}}(\textrm{H})$, de sorte que face intervient dans la moyenne avec le poids $9/13$ et pile avec le poids $4/13$. En général,

<!--en:5b13c9f0-->
Le membre de droite est l'*entropie croisée* de la distribution empirique vers le modèle, $\textrm{CE}(p,q)=-\sum_x p(x)\log q(x)$. Comme la multiplication par la constante strictement positive $1/n$ ne déplace pas le minimiseur, le maximum de vraisemblance pour des résultats discrets équivaut à minimiser l'entropie croisée. Une seule ligne de regroupement explique pourquoi une perte de classification porte ce nom.

<!--en:c1ecf05e-->
Jusqu'où cette entropie croisée peut-elle descendre ? Elle se décompose nettement en un terme fixé par les données et un terme contrôlé par le modèle. Rappelons, d'après la :numref:`subsec_mdl-max-entropy-derivation`, que l'entropie d'une distribution $p$ sur un ensemble fini vaut $H(p) = -\sum_x p(x)\log p(x)$, soit sa surprise moyenne. La divergence de Kullback-Leibler (KL) $D_{\textrm{KL}}(p\,\|\,q) = \sum_x p(x)\log\frac{p(x)}{q(x)}$ mesure le surcroît moyen de surprise lié à l'emploi de $q$ lorsque $p$ est la vraie loi (comme le développe en détail la :numref:`sec_mdl-information_theory`). Dans toute la suite, nous utilisons le logarithme népérien, si bien que ces trois quantités s'expriment en *nats*. En ajoutant et en retranchant $\sum_x p(x)\log p(x)$, on obtient

<!--en:cb90934e-->
Remarquons que l'entropie ne dépend que de $p$ ; seule la divergence de KL dépend du modèle $q$. D'après l'inégalité de Gibbs (:numref:`subsec_mdl-max-entropy-derivation`), la divergence de KL ne prend jamais de valeur strictement négative et ne s'annule que lorsque $q=p$.

<!--en:1f720c5e-->
En posant $p=\hat p_{\textrm{data}}$ et $q=p_{\boldsymbol{\theta}}$, nous voyons que la perte d'entraînement ne peut jamais descendre sous l'entropie des fréquences observées, et qu'elle n'atteint ce plancher que si la famille de modèles peut reproduire exactement ces fréquences. Tout ce que l'entraînement peut réduire, c'est la divergence de KL des fréquences empiriques vers le modèle. Pour notre pièce, le plancher vaut $H(9/13) = -\tfrac{9}{13}\log\tfrac{9}{13}-\tfrac{4}{13}\log\tfrac{4}{13} =
0.617$ nat. Un modèle de pièce équilibrée a une entropie croisée de $\log 2 = 0.693$ nat, laissant un écart de KL de $0.076$ nat ; un modèle avec $\theta=0.9$ laisse un écart de $0.164$ nat. La :numref:`fig_mdl-mle-kl` trace la courbe complète.

<!--en:6969a66f-->
![Entropie croisée par lancer pour les données de la pièce ($9$ faces et $4$ piles) en fonction du biais $\theta$ du modèle. La perte ne descend jamais sous l'entropie des fréquences observées, $0.617$ nat (ligne pointillée), touche ce plancher au MLE $9/13$ et le dépasse pour tout autre $\theta$ d'une quantité égale à la divergence de KL des fréquences empiriques vers le modèle (courbe orangée) : $0.076$ nat en $\theta=1/2$ et $0.164$ nat en $\theta=0.9$.](../img/mdl-prob-mle-kl.svg)

<!--en:1fcb2650-->
La même identité s'applique à un classifieur. Un classifieur modélise $p_{\boldsymbol{\theta}}(y\mid\mathbf x)$, et sa NLL moyenne fait la moyenne de $-\log p_{\boldsymbol{\theta}}(y_i\mid\mathbf x_i)$ sur le jeu d'entraînement. Regrouper les exemples selon leur entrée restitue la décomposition de l'entropie croisée en chaque entrée distincte, les fréquences empiriques des étiquettes pour cette entrée jouant le rôle de $\hat p_{\textrm{data}}$ (exercice :exref:`ex_mdl-maximum-likelihood-cross-entropy-floor`). Pour des étiquettes encodées en one-hot et une sortie softmax, cette NLL moyenne est très exactement la perte d'entropie croisée softmax de la :numref:`sec_softmax`. Dans un jeu de données typique, chaque entrée d'entraînement n'apparaît qu'une seule fois, de sorte que la distribution empirique des étiquettes en chaque entrée est one-hot et que le plancher de la perte d'entraînement est nul, quel que soit le bruit affectant les étiquettes. Le plancher irréductible auquel se heurtent les praticiens apparaît sur des données mises de côté, où l'espérance de la perte ne peut descendre sous l'entropie conditionnelle des étiquettes sachant les entrées (:numref:`subsec_mdl-irreducible-loss`).

<!--en:60cc2b99-->
Un modèle de langage est ce même classifieur muni d'un très grand ensemble d'étiquettes : l'entrée est le texte produit jusque-là, l'étiquette est le jeton suivant, et l'entraînement minimise la NLL moyenne par jeton. On la présente généralement par son exponentielle, la *perplexité* (:numref:`subsec_perplexity`), qui correspond au nombre de jetons équiprobables produisant la même surprise moyenne. Ici, le plancher hors échantillon est loin d'être nul. La plupart des phrases peuvent se poursuivre de nombreuses manières plausibles, si bien que l'entropie conditionnelle du jeton suivant est élevée, et aucun modèle, aussi vaste soit-il, ne peut abaisser sa perte hors échantillon en deçà de cette valeur.

<!--en:b83d2ebc-->
### Densités

<!--en:238fc373-->
Pour des données continues, définir la vraisemblance demande une étape supplémentaire. La probabilité d'observer un nombre réel exact donné étant nulle, la vraisemblance prise au pied de la lettre vaudrait $0$ pour tout $\boldsymbol{\theta}$ et ne pourrait distinguer un jeu de paramètres d'un autre. Nous demandons donc seulement que chaque observation coïncide à une petite tolérance $\epsilon$ près, puis nous constatons que $\epsilon$ disparaît lors de l'optimisation.

<!--en:d5142451-->
Pour des observations i.i.d. $x_1,\ldots,x_n$ de densité $p(x\mid\boldsymbol{\theta})$, la probabilité que chaque $X_i$ tombe dans un intervalle de largeur $\epsilon$ autour de $x_i$ vaut, au premier ordre en $\epsilon$,

<!--en:674e2ec1-->
En prenant l'opposé du logarithme, on obtient

<!--en:7ccc9105-->
La tolérance $\epsilon$ n'intervient qu'à travers la constante additive $-n\log\epsilon$, qui ne dépend pas de $\boldsymbol{\theta}$. Exiger quatre chiffres de précision ou quatre cents décale cette constante sans déplacer le minimiseur ; nous l'omettons donc et minimisons $-\sum_i \log p(x_i\mid\boldsymbol{\theta})$, tout comme dans le cas discret. Gardons à l'esprit qu'une valeur de densité n'est pas elle-même une probabilité : seul le produit $\epsilon\, p(x_i\mid\boldsymbol{\theta})$ approche une probabilité, de sorte que $p$ porte l'unité inverse de celle de $x$ et peut dépasser $1$.

<!--en:f9e9c160-->
La forme en population de l'identité d'entropie croisée se transpose directement aux données continues. L'opposé moyen de la log-densité sur l'échantillon demeure notre objectif, et son espérance sous la vraie densité génératrice des données $p_\star$ s'écrit

<!--en:dd145cb3-->
par le même argument d'ajout et de soustraction, les intégrales remplaçant les sommes. Comme l'*entropie différentielle* $h(p_\star)$ ne dépend pas de $\boldsymbol{\theta}$, le maximum de vraisemblance à l'échelle de la population minimise toujours une divergence de KL. L'identité à échantillon fini du cas discret n'a pas d'équivalent continu, car la distribution empirique de $n$ nombres réels distincts n'est pas une densité.

<!--en:665fce96-->
### Bruit gaussien et erreur quadratique

<!--en:8e29cb4f-->
La perte standard de régression découle du même principe dès que nous spécifions un modèle de bruit sur les cibles. La :numref:`subsec_normal_distribution_and_squared_loss` a établi ce lien pour la régression linéaire, et rien dans ce calcul ne repose sur la linéarité du modèle. Supposons que chaque cible soit égale à la prédiction du modèle augmentée d'un bruit gaussien de variance *fixée*, $y_i \sim \mathcal{N}(\hat y_i, \sigma^2)$ avec $\hat y_i = f_{\boldsymbol{\theta}}(\mathbf{x}_i)$. En sommant l'opposé du logarithme de la densité gaussienne $(2\pi\sigma^2)^{-1/2}\exp\!\big(-(y-\hat y)^2/(2\sigma^2)\big)$ sur $n$ exemples indépendants, il vient

<!--en:e23d34d0-->
Comme la variance $\sigma^2$ est fixée, le second terme est constant par rapport à $\boldsymbol{\theta}$ et le facteur préfixe $1/(2\sigma^2)$ est une constante strictement positive. Minimiser cette NLL équivaut donc à minimiser $\sum_i (y_i-\hat y_i)^2$ : la régression par moindre carré correspond au maximum de vraisemblance sous l'hypothèse de résidus gaussiens. La même démarche relie de nombreuses pertes familières, dont les quatre recensées ci-dessous, à la NLL d'une loi conditionnelle $p(y\mid\mathbf x)$. Chaque ligne s'obtient en prenant l'opposé du logarithme de la loi et en écartant les constantes qui ne dépendent pas de $\boldsymbol{\theta}$.

<!--en:6c9dfe37-->
| Modèle de bruit $p(y\mid\mathbf x)$ | Log-vraisemblance négative $-\log p(y\mid\mathbf x)$ | Perte en apprentissage profond |

<!--en:e8053d92-->
| Gaussien, variance fixée $\sigma^2$ | $\tfrac{1}{2\sigma^2}(y-\hat y)^2 + \textrm{const}$ | erreur quadratique moyenne (MSE) |

<!--en:7165db82-->
| Bernoulli | $-\,y\log\hat p - (1-y)\log(1-\hat p)$ | entropie croisée binaire (BCE) |

<!--en:3b1b3acf-->
| Catégoriel ($y$ encodé en one-hot) | $-\sum_k y_k \log \hat p_k$ | entropie croisée softmax |

<!--en:a5eb476b-->
| Laplace, échelle fixée $s$ | $\tfrac{1}{s}\lvert y-\hat y\rvert + \textrm{const}$ | erreur absolue moyenne (MAE) |

<!--en:1f419ee2-->
Pour toutes ces pertes, choisir une fonction de perte revient à choisir un modèle de bruit. Toute perte utile ne procède toutefois pas ainsi : la perte charnière des machines à vecteurs de support ne possède pas de constante de normalisation indépendante de la sortie du modèle, si bien qu'elle n'est la NLL d'aucune distribution conditionnelle, pas même à une constante additive près (exercice :exref:`ex_mdl-maximum-likelihood-losses-not-likelihoods`).

<!--en:94c9ee22-->
Le choix du modèle de bruit devient déterminant dès qu'une valeur aberrante s'introduit dans les données. Supposons que nous ajustions une constante unique $c$ à cinq relevés de capteur $\{1,2,3,4,100\}$, dont le dernier provient d'un capteur défaillant. Sous un bruit gaussien, nous minimisons $\tfrac12\sum_i(y_i-c)^2$, dont la dérivée $-\sum_i(y_i-c)$ s'annule à la moyenne empirique, $c=22$. Sous un bruit de Laplace, nous minimisons $\sum_i\lvert y_i-c\rvert$, une somme de courbes en V dont la pente en $c$ vaut le nombre de relevés inférieurs à $c$ moins le nombre de relevés supérieurs. Cette pente est strictement négative à gauche de la médiane et strictement positive à droite, de sorte que le minimum se situe à la médiane, $c=3$. Si le cinquième relevé avait valu $5$, les deux modèles de bruit auraient renvoyé $3$. Comme l'illustre la :numref:`fig_mdl-mle-gauss-laplace`, le relevé aberrant entraîne l'ajustement gaussien jusqu'à $22$ tout en laissant l'ajustement de Laplace intact.

<!--en:e811a738-->
![Ajustement d'une constante unique $c$ aux relevés $1, 2, 3, 4, 100$. (a) Log-vraisemblance négative par exemple en fonction du résidu : quadratique pour un bruit gaussien, en forme de V pour un bruit de Laplace. (b) La somme des pertes quadratiques forme une parabole dont le minimum, la moyenne $22$, est fortement attiré vers la valeur aberrante. (c) La somme des pertes absolues présente un point anguleux à chaque relevé (repères noirs) et atteint son minimum à la médiane $3$ ; chaque point tire sur $c$ avec une pente unitaire, quelle que soit sa distance.](../img/mdl-prob-mle-gauss-laplace.svg)

<!--en:1d135791-->
## Précision de l'estimation du maximum de vraisemblance

<!--en:85d0ff97-->
Nous pouvons maintenant revenir à notre question initiale : quel degré de certitude accorder à $9/13$ ? Pour une proportion empirique, la :numref:`sec_mdl-statistics` a fourni l'erreur type $\sqrt{\hat\theta(1-\hat\theta)/n}$, qui estime l'écart-type de $\hat\theta$ sur des échantillons répétés. Dans un modèle général, toutefois, le MLE n'est pas une simple moyenne empirique ; il nous faut donc une méthode générale permettant de lire une barre d'erreur directement sur la perte. Deux ingrédients suffisent : le gradient par exemple rencontré pour la pièce et la courbure de la NLL.

<!--en:c3704833-->
### Le score et l'information de Fisher

<!--en:17c5aa23-->
Le **score** d'une observation unique est le gradient de sa log-probabilité par rapport aux paramètres,

<!--en:8a3dd1d6-->
Cela généralise le gradient par lancer de la pièce à tout modèle probabiliste, et l'équation $\sum_i s(x_i;\hat{\boldsymbol{\theta}}) = \mathbf 0$ constitue la condition d'optimalité du premier ordre qui caractérise le MLE.

<!--en:007dc6c1-->
Une propriété remarquable du score est qu'au vrai paramètre, son espérance est nulle. Pour le voir, dérivons sous le signe intégral la condition de normalisation $\int p(x\mid\boldsymbol{\theta})\,dx = 1$ :

<!--en:2943a4e2-->
où la troisième égalité utilise l'identité de la dérivée logarithmique $\nabla_{\boldsymbol{\theta}}\, p = p\,\nabla_{\boldsymbol{\theta}} \log p = p\,s$. Autrement dit, en moyenne sur des données tirées du modèle, le gradient de la log-vraisemblance s'annule au paramètre qui a engendré les données. Comme le score est centré, sa matrice de covariance coïncide avec son moment d'ordre deux. Cette covariance est l'**information de Fisher** :cite:`Fisher.1925`,

<!--en:9e397d6f-->
L'égalité centrale traduit la propriété de moyenne nulle. La dernière égalité est l'*identité d'information* : la variance du score est égale à la courbure espérée de la NLL. Elle s'obtient en dérivant une seconde fois $\mathbb{E}_{\boldsymbol{\theta}}[s]=\mathbf 0$, en faisant de nouveau passer la dérivée sous l'intégrale. La règle du produit scinde la dérivée en deux termes,

<!--en:f4f453b5-->
En substituant $\nabla_{\boldsymbol{\theta}}\, p = p\,s$ dans la seconde intégrale, celle-ci devient $\mathbb{E}_{\boldsymbol{\theta}}[\,s\,s^\top]$, ce qui laisse

<!--en:fe6e04fd-->
qui se réarrange directement pour donner la dernière égalité de l':eqref:`eq_mdl-fisher`. Intuitivement, une NLL fortement incurvée cerne étroitement le paramètre, tandis qu'une NLL plate le laisse faiblement déterminé. L'information de Fisher mesure la courbure de la NLL d'une observation unique, moyennée sur des données tirées du modèle.

<!--en:f0f4b148-->
Ces deux calculs ont permuté dérivation et intégration sans commentaire. Les résultats qui suivent reposent sur une courte liste de *conditions de régularité*, que nous regroupons ici une fois pour toutes :

<!--en:8a183e75-->
- la densité est deux fois continûment différentiable par rapport à $\boldsymbol{\theta}$ ;

<!--en:83e9392f-->
- son support, c'est-à-dire l'ensemble des $x$ tels que $p(x\mid\boldsymbol{\theta})>0$, ne dépend pas de $\boldsymbol{\theta}$ ;

<!--en:969da502-->
- dérivation et intégration peuvent être permutées (l'outil de la :numref:`sec_mdl-expectation-gradients`), ce qui justifie la deuxième égalité de chacun des calculs ci-dessus et constitue précisément l'étape qu'un support mobile mettrait en défaut ;

<!--en:92987ba2-->
- le vrai paramètre appartient à l'intérieur de l'espace des paramètres ;

<!--en:2aede1c9-->
- l'information de Fisher est finie et inversible.

<!--en:a26379ff-->
Les exercices :exref:`ex_mdl-maximum-likelihood-relu-symmetries` et :exref:`ex_mdl-maximum-likelihood-moving-support` montrent concrètement ce qui tombe en défaut lorsque l'information de Fisher est singulière ou lorsque le support se déplace avec le paramètre.

<!--en:c9a42c40-->
Calculons $I(\theta)$ sur trois modèles de richesse croissante. Premièrement, pour la pièce, un lancer unique $x\in\{0,1\}$ a pour log-vraisemblance $\log p(x\mid\theta) = x\log\theta + (1-x)\log(1-\theta)$, si bien que son score et sa dérivée seconde valent

<!--en:f2ddbe7f-->
En prenant $-\mathbb{E}[\,\cdot\,]$ avec $\mathbb{E}[x]=\theta$, on obtient l'information de Fisher par lancer ainsi que son inverse divisé par $n$,

<!--en:09263b4b-->
Remarquons que l'information par lancer est minimale en $\theta = 1/2$ : une pièce équilibrée est la plus difficile à cerner, car chaque lancer apporte le moins d'information possible sur le biais.

<!--en:672e7d8f-->
Ensuite, un modèle à deux paramètres illustre la forme matricielle. Pour une loi gaussienne de moyenne $\mu$ et d'écart-type $\sigma$, la NLL d'une observation vaut $\log\sigma + (x-\mu)^2/(2\sigma^2)$ à une constante près. Sa dérivée seconde par rapport à $\mu$ vaut $1/\sigma^2$, tandis que sa dérivée seconde par rapport à $\sigma$ vaut $-1/\sigma^2+3(x-\mu)^2/\sigma^4$, d'espérance $2/\sigma^2$. La dérivée croisée $2(x-\mu)/\sigma^3$ est d'espérance nulle, de sorte que les termes hors diagonale s'annulent et que $I(\mu,\sigma)=\operatorname{diag}(1/\sigma^2,\,2/\sigma^2)$. La NLL s'incurve deux fois plus fortement suivant $\sigma$ que suivant $\mu$, ce qui signifie que les données cernent l'échelle plus étroitement que la moyenne. La :numref:`fig_mdl-prob-mle-fisher` représente cette cuvette pour $30$ tirages.

<!--en:e968da41-->
![Log-vraisemblance négative des paramètres $(\mu,\sigma)$ d'une loi gaussienne pour $n=30$ tirages issus de $\mathcal{N}(1, 1.5^2)$, le MLE étant marqué par un point. L'ellipse pointillée représente $I(\hat\mu,\hat\sigma)^{-1}/n$ : elle épouse étroitement la courbe de niveau intérieure, où la NLL se situe une demi-unité au-dessus de son minimum, et elle est plus large selon $\mu$ que selon $\sigma$.](../img/mdl-prob-mle-fisher.svg)

<!--en:0d3907fc-->
Tant pour la pièce que pour la loi gaussienne, le MLE est une moyenne empirique, de sorte que nous aurions pu calculer sa dispersion sans recourir à l'information de Fisher. Un modèle dont le MLE n'est pas une moyenne montre ce qu'apporte la théorie. Le *modèle de position de Cauchy* a pour densité

<!--en:941293b1-->
une cloche symétrique centrée en $\theta$ dont les queues sont si lourdes que, comme l'a montré la :numref:`sec_mdl-random_variables`, son espérance n'existe pas. En posant $u = x-\theta$, le score s'écrit $s = 2u/(1+u^2)$ et sa dérivée vaut $\partial_\theta s = -2(1-u^2)/(1+u^2)^2$. Nous pouvons déterminer l'information de Fisher à vue grâce à un changement de variable trigonométrique : posons $u=\tan\varphi$. Comme $d\varphi = du/(1+u^2)$, l'angle $\varphi$ d'une variable de Cauchy standard suit une loi uniforme sur $(-\pi/2,\pi/2)$, et

<!--en:740bd074-->
Chaque observation de Cauchy apporte ainsi une demi-unité d'information sur son centre, exactement comme une observation gaussienne de variance $\sigma^2=2$. Remarquons également que le score ne dépasse jamais $1$ en valeur absolue et décroît vers zéro pour les points éloignés, raison pour laquelle les valeurs aberrantes extrêmes déplacent à peine le MLE.

<!--en:a4df8732-->
Même lorsqu'aucune astuce analytique n'existe, la différentiation automatique calcule directement les deux formes de $I$. La cellule ci-dessous tire $10{,}000$ observations de Cauchy en $\theta^\star=0$ et affiche la moyenne du score, la variance du score et l'opposé de la courbure moyenne. En utilisant la représentation par angle uniforme, les erreurs types de Monte-Carlo de ces trois estimations valent environ $0.007$, $0.004$ et $0.008$.

<!--en:7aad83b8-->
Le module autograd de MXNet ne pouvant dériver ce score une seconde fois, la cellule approche la courbure par une différence centrée de deux scores différenciés automatiquement, évalués en $\theta\pm10^{-3}$.

<!--en:e8ddb529-->
La fonction `torch.func.grad` dérive la log-densité d'une observation, et `vmap` l'applique en parallèle aux $10{,}000$ observations ; appliquer `grad` deux fois fournit la courbure.

<!--en:da2443cf-->
Chaque observation reçoit sa propre copie de $\theta$, de sorte que le gradient de la somme des log-densités par rapport à ce vecteur fournit le vecteur des scores par exemple ; une seconde bande d'enregistrement dérive ces scores une fois de plus.

<!--en:732cb94b-->
La fonction `jax.grad` dérive la log-densité d'une observation, et `vmap` l'applique en parallèle aux $10{,}000$ observations ; appliquer `grad` deux fois fournit la courbure.

<!--en:c431135e-->
Les trois estimations empiriques tombent à moins de deux ou trois erreurs types de leurs valeurs théoriques $0$, $0.5$ et $0.5$.

<!--en:e527287c-->
### La barre d'erreur de la pièce

<!--en:05279c70-->
L'information de Fisher nous livre la barre d'erreur sur $9/13$ demandée au début de la section. Dans la sous-section suivante, nous montrerons que, pour $n$ grand, le MLE a une variance proche de $1/\big(nI(\theta)\big)$. En admettant provisoirement ce résultat, nous pouvons l'appliquer aussitôt. Pour la pièce, $1/(nI)=\theta(1-\theta)/n$ d'après l':eqref:`eq_mdl-coin-fisher`, et remplacer le paramètre inconnu $\theta$ par $\hat\theta$ fournit l'erreur type estimée

<!--en:549ebac3-->
Ainsi, $\hat\theta = 0.69 \pm 0.13$. L'intervalle de confiance approché à $95\%$ donné par $\hat\theta\pm1.96\,\widehat{\textrm{se}}=[0.44,\,0.94]$ contient largement $1/2$, si bien que treize lancers ne permettent pas de distinguer cette pièce d'une pièce équilibrée. Cerner $\theta$ à $\pm0.05$ près au niveau de confiance de $95\%$ exigerait environ $1.96^2\,\hat\theta(1-\hat\theta)/0.05^2 = 1.96^2\cdot 0.213/0.05^2\approx 330$ lancers.

<!--en:d1204c35-->
Point essentiel, exactement le même nombre ressort directement de la perte elle-même. La dérivée seconde de la NLL de la pièce évaluée en $\hat\theta$ vaut

<!--en:b1166d15-->
et $1/\sqrt{61.0} = 0.128$. Pour la pièce, cette coïncidence est exacte : comme $n_H=n\hat\theta$ et $n_T=n(1-\hat\theta)$, la courbure observée vaut $n/\big(\hat\theta(1-\hat\theta)\big) = nI(\hat\theta)$. Pour tout modèle vérifiant nos conditions de régularité, la même relation reste approximativement vraie lorsque $n$ est grand. Après avoir ajusté un modèle, nous pouvons calculer la courbure de la NLL en son minimum (sa matrice hessienne) et prendre l'inverse de sa racine carrée comme barre d'erreur. Pour un vecteur de paramètres, les barres d'erreur individuelles sont les racines carrées des éléments diagonaux de l'inverse de la hessienne. Un réseau de neurones profond transgresse ces conditions de régularité, et la :numref:`subsec_mdl-mle-limits` explique ce qui subsiste de cette recette dans ce cadre. La courbure éclaire également le tracé de vraisemblance présenté au début de la section : multiplier la quantité de données par dix multiplie la courbure par dix et resserre le pic d'un facteur $\sqrt{10}\approx 3.2$.

<!--en:2e0c278a-->
### Convergence et normalité asymptotique

<!--en:4c58fd2b-->
Pourquoi la variance du MLE vaut-elle approximativement $1/(nI)$ ? Pour répondre à cette question, il nous faut d'abord l'assurance que le MLE se dirige bien vers la bonne valeur, puis une description de la manière dont il fluctue autour de cette cible. Trois outils issus des sections précédentes accomplissent ce travail. De la :numref:`sec_mdl-statistics`, nous utilisons la convergence en probabilité d'un estimateur convergent ($\hat{\boldsymbol{\theta}}\xrightarrow{P}\boldsymbol{\theta}^\star$) ainsi que la loi faible des grands nombres. De la :numref:`sec_mdl-distributions`, nous utilisons le théorème central limite, selon lequel une somme de $n$ variables i.i.d. centrées de variance $v$, divisée par $\sqrt n$, converge en loi ($\xrightarrow{d}$) vers $\mathcal N(0,v)$.

<!--en:98d30528-->
L'identité d'entropie croisée de la :numref:`subsec_mdl-nll-crossentropy` explique pourquoi le MLE s'approche du vrai paramètre. Supposons les données tirées du modèle associé au vrai paramètre $\boldsymbol{\theta}^\star$. Comme la NLL moyenne est une moyenne de termes i.i.d., la loi des grands nombres implique qu'elle converge vers la NLL en population,

<!--en:cdb956b6-->
l'entropie différentielle $h$ remplaçant $H$ pour les densités continues (:numref:`subsec_mdl-mle-densities`). D'après l'inégalité de Gibbs (:numref:`subsec_mdl-max-entropy-derivation`), cet objectif atteint son minimum là où la divergence de KL s'annule, à savoir en $\boldsymbol{\theta}=\boldsymbol{\theta}^\star$. Ce minimiseur est unique si le modèle est **identifiable**, c'est-à-dire si des vecteurs de paramètres distincts définissent toujours des distributions distinctes. Les réseaux de neurones ne sont pas identifiables : permuter les unités cachées d'une couche ainsi que leurs poids entrants et sortants modifie le vecteur de paramètres sans changer la fonction calculée. Pour de tels modèles, la convergence porte sur la distribution ajustée, ou sur la classe d'équivalence des paramètres qui la produisent, plutôt que sur un vecteur de paramètres unique.

<!--en:e038f6fc-->
Nous énonçons la garantie de convergence sans démonstration :cite:`Wasserman.2013`. Le MLE est convergent lorsque quatre conditions sont réunies : les données sont tirées de façon i.i.d. selon $p_{\boldsymbol{\theta}^\star}$ ; le modèle est identifiable ; l'optimum en population est bien séparé, de sorte qu'aucun $\boldsymbol{\theta}$ éloigné de $\boldsymbol{\theta}^\star$ ne s'approche arbitrairement près de la valeur optimale (sur un espace de paramètres compact muni d'un objectif continu, l'unicité suffit) ; enfin, la NLL moyenne converge vers la NLL en population uniformément en $\boldsymbol{\theta}$. L'uniformité est la condition subtile que l'on oublie facilement : la loi des grands nombres garantit la convergence en chaque $\boldsymbol{\theta}$ fixé, mais la convergence simple à elle seule ne force pas les minimiseurs à converger. Pour la pièce, bien entendu, aucun théorème n'est requis : $\hat\theta = n_H/n\to\theta^\star$ directement par la loi des grands nombres.

<!--en:1c4a0656-->
La convergence nous indique où atterrit $\hat{\boldsymbol{\theta}}$. Pour obtenir une barre d'erreur, il nous faut l'amplitude et la forme de ses fluctuations autour de $\boldsymbol{\theta}^\star$. Pour un paramètre scalaire $\theta$, le calcul tient en trois courtes étapes, et sa seule idée astucieuse consiste à effectuer un développement de Taylor de la condition d'optimalité du premier ordre plutôt que de la NLL elle-même. Notons $S_n(\theta)=\sum_i s(x_i;\theta)$ le score total.

<!--en:e173c53d-->
**I.** Par définition, le MLE vérifie $S_n(\hat\theta)=0$. En développant $S_n(\hat\theta)$ au premier ordre autour de $\theta^\star$, il vient

<!--en:02743cae-->
**II.** En résolvant par rapport à l'erreur d'estimation et en multipliant par $\sqrt n$, on l'écrit comme le quotient de deux moyennes,

<!--en:74f6a75c-->
**III.** Le numérateur est une somme de $n$ scores i.i.d., chacun de moyenne nulle et de variance $I(\theta^\star)$, divisée par $\sqrt n$ ; d'après le théorème central limite, il converge en loi vers $\mathcal N\big(0, I(\theta^\star)\big)$. Le dénominateur est la moyenne de $n$ termes i.i.d. $-\partial_\theta s(x_i;\theta^\star)$ dont l'espérance vaut $I(\theta^\star)$ en vertu de l'identité d'information ; d'après la loi des grands nombres, il converge vers $I(\theta^\star)$. Diviser une variable gaussienne de variance $I$ par la constante $I$ produit une variable gaussienne de variance $I/I^2=1/I$.

<!--en:194d1a4d-->
Remarquons avec quelle élégance les deux formes de l'information de Fisher se rejoignent ici : le numérateur fait appel à la variance du score, tandis que le dénominateur utilise la courbure espérée. L'identité d'information rend ces deux quantités égales au même nombre $I$, d'où la simplicité de la formule finale. Le cas vectoriel suit exactement le même calcul algébrique sous forme matricielle, aboutissant à la covariance $I^{-1}II^{-1}=I^{-1}$. Une démonstration rigoureuse borne également le reste de Taylor ; c'est le rôle de la borne intégrable sur la courbure dans la proposition ci-dessous.

<!--en:89a847ed-->
**Proposition (normalité asymptotique).** *Sous les conditions de régularité, les conditions de convergence ci-dessus et une borne $\lVert\nabla^2_{\boldsymbol{\theta}}\log p(x\mid\boldsymbol{\theta})\rVert\le M(x)$ telle que $\mathbb{E}_{\boldsymbol{\theta}^\star}[M(x)]<\infty$ pour tout $\boldsymbol{\theta}$ au voisinage de $\boldsymbol{\theta}^\star$,*

<!--en:29e86e25-->
:cite:`Wasserman.2013`. Nous n'irons pas au-delà des trois étapes ci-dessus pour la démonstration, mais c'est le résultat central de la section : la barre d'erreur, l'efficacité du MLE et les limites de la théorie reposent toutes sur lui. En termes simples, l'erreur d'estimation du MLE est approximativement gaussienne, décroît à la vitesse $1/\sqrt n$ et possède une matrice de covariance donnée par l'inverse de l'information de Fisher. À taille d'échantillon finie $n$, nous employons l'approximation $\textrm{Cov}(\hat{\boldsymbol{\theta}})\approx I(\boldsymbol{\theta}^\star)^{-1}/n$, qui est précisément la barre d'erreur appliquée à la pièce. En particulier, diviser par deux la barre d'erreur exige quatre fois plus de données. Lorsque le modèle est mal spécifié, les formulations de $I$ par la variance et par la courbure ne coïncident plus, et la covariance prend la forme « sandwich » de la :numref:`subsec_mdl-mle-limits`.

<!--en:dea29a37-->
Pour tester la normalité asymptotique dans un cadre non trivial, il nous faut un modèle dont le MLE ne se réduise pas à une moyenne empirique, et le modèle de position de Cauchy remplit parfaitement ce rôle. Son équation de vraisemblance $\sum_i 2u_i/(1+u_i^2)=0$ n'admet pas de solution analytique ; nous la résolvons donc numériquement par la **méthode du score de Fisher**, qui correspond à la méthode de Newton dans laquelle la courbure espérée $nI=n/2$ remplace la courbure observée :

<!--en:114265e4-->
Remplacer la courbure observée par $nI$ est bien plus qu'une commodité : la courbure espérée est toujours strictement positive, tandis que la courbure observée d'une NLL de Cauchy peut devenir strictement négative loin du minimum, poussant un pas de Newton ordinaire à remonter la pente. Nous initialisons chaque exécution à la médiane empirique, déjà proche de la solution, et ajustons $4{,}000$ jeux de données de $n=100$ observations en $\theta^\star=0$ à l'aide de dix pas de score chacun. Si l'approximation asymptotique est déjà précise pour $n=100$, l'histogramme de $\sqrt n\,\hat\theta$ doit épouser $\mathcal N(0, 1/I)=\mathcal N(0,2)$.

<!--en:d9e232f8-->
L'histogramme suit fidèlement la courbe prédite par son centre, sa largeur et sa hauteur. D'une exécution à l'autre, l'écart-type de $\sqrt n\,\hat\theta$ se situe entre environ $1.40$ et $1.47$, tout près de la limite asymptotique $\sqrt2\approx 1.41$ ; pour $n=100$, la variance demeure encore supérieure de quelques pour cent à sa valeur limite.

<!--en:b312e6ed-->
### La borne de Cramér-Rao

<!--en:97cd0695-->
Une variance de $1/(nI)$ est-elle satisfaisante, ou un estimateur plus astucieux pourrait-il faire mieux ? Il s'avère que l'information de Fisher fixe également un plancher infranchissable qu'aucun estimateur exact en moyenne ne peut abaisser. Rappelons, d'après la :numref:`sec_mdl-statistics`, qu'un estimateur $\tilde\theta$ est *sans biais* si $\mathbb{E}_\theta[\tilde\theta]=\theta$ pour tout $\theta$.

<!--en:c89ef2c6-->
**Proposition (borne de Cramér-Rao).** *Sous les conditions de régularité, tout estimateur sans biais $\tilde\theta$ d'un paramètre scalaire fondé sur $n$ observations i.i.d. vérifie*

<!--en:ba5ad86f-->
:cite:`Cramer.1946,Radhakrishna-Rao.1945`. Autrement dit, aucun estimateur sans biais ne peut être plus précis que ne l'autorise la courbure de la vraisemblance. La démonstration tient en trois lignes à peine, et son unique idée consiste à corréler l'estimateur avec le score.

<!--en:80c84bc8-->
**Démonstration.** Soit $S_n=\partial_\theta\log P(X\mid\theta)$ le score du jeu de données complet, somme de $n$ scores indépendants par exemple ; il est d'espérance nulle et de variance $nI(\theta)$. L'absence de biais s'écrit $\int\tilde\theta(X)\,P(X\mid\theta)\,dX=\theta$. En dérivant les deux membres sous le signe intégral et en substituant $\partial_\theta P = P\,S_n$, on obtient

<!--en:ae413624-->
où la dernière égalité utilise $\mathbb{E}[S_n]=0$. L'inégalité de Cauchy-Schwarz appliquée aux covariances donne alors $1\le\textrm{Var}(\tilde\theta)\textrm{Var}(S_n)=\textrm{Var}(\tilde\theta)\,nI(\theta)$. $\blacksquare$

<!--en:ea09bd10-->
L'absence de biais intervient par le « $1$ » du membre de gauche, tandis que la fixité du support intervient lors de la dérivation sous le signe intégral ; l'exercice :exref:`ex_mdl-maximum-likelihood-moving-support` exhibe un estimateur sans biais qui bat la borne lorsque le support se déplace avec $\theta$. Pour un paramètre vectoriel, la borne se généralise en $\textrm{Cov}(\tilde{\boldsymbol{\theta}}) \succeq I(\boldsymbol{\theta})^{-1}/n$ au sens de l'ordre des matrices semi-définies positives.

<!--en:f529d604-->
La variance asymptotique du MLE donnée par l':eqref:`eq_mdl-asymptotic-normality` coïncide exactement avec ce plancher, ce qui rend le MLE *asymptotiquement efficace* : dans la limite des grands échantillons, aucun estimateur sans biais n'atteint une variance plus faible. Pour la pièce, ce plancher est atteint pour tout $n$ fini, et non seulement à la limite, car $n_H/n$ est une moyenne empirique sans biais de variance $\theta(1-\theta)/n = 1/(nI)$. En général, toutefois, le MLE n'atteint ce plancher que lorsque $n\to\infty$. À $n$ fini, il peut être biaisé, auquel cas la borne ne s'y applique pas, comme nous allons le constater pour la variance gaussienne.

<!--en:aaf76e30-->
Quelle est l'importance pratique de l'efficacité asymptotique ? Sur le modèle de position de Cauchy, la médiane empirique constitue un concurrent naturel et la moyenne empirique le concurrent naïf ; par symétrie, le MLE comme la médiane sont sans biais. Le plancher de Cramér-Rao pour $n$ fois la variance vaut $1/I=2$, tandis que la théorie asymptotique de la médiane prédit $\pi^2/4\approx 2.47$. Avant de lire la sortie ci-dessous, prenez un instant pour deviner le comportement de la moyenne empirique. La cellule réutilise nos $4{,}000$ jeux de données.

<!--en:ae7d8aa4-->
Le MLE se situe entre environ $1.9$ et $2.2$, tout près du plancher égal à $2$, tandis que la médiane avoisine $2.5$ ; le MLE atteint donc la même barre d'erreur avec environ $20\%$ d'observations en moins. La moyenne empirique, quant à elle, présente une variance gigantesque qui fluctue violemment d'une exécution à l'autre : la moyenne de $n$ variables de Cauchy indépendantes suit encore une loi de Cauchy, de sorte que moyenner n'aide absolument jamais.

<!--en:865e4dff-->
### Limites de la théorie

<!--en:5fa48a4b-->
Les garanties ci-dessus valent sous les conditions de régularité énoncées et dans la limite $n\to\infty$. Chacun des quatre premiers cas ci-dessous met en défaut l'une de ces conditions et fait l'objet d'un exercice. Le cinquième cas, celui d'un modèle mal spécifié, correspond au régime quotidien de tout praticien de l'apprentissage profond ; nous l'examinons donc ici.

<!--en:bf3ab6c1-->
- *Biais à échantillon fini.* Le MLE de la variance d'une loi gaussienne divise la somme des carrés des résidus par $n$, sous-estimant $\sigma^2$ en moyenne d'un facteur $(n-1)/n$ (:numref:`sec_mdl-statistics`). Le MLE est optimal à la limite, mais pas nécessairement sans biais pour tout $n$.

<!--en:484090d7-->
- *La frontière.* Lorsqu'un vrai paramètre se situe près du bord de son domaine, comme pour une pièce de biais $0.95$, l'approximation gaussienne réclame beaucoup plus de données pour devenir précise : ce qui la gouverne est l'effectif espéré du résultat rare, et non $n$ seul. Sur la frontière elle-même, le MLE peut même ne pas exister (exercice :exref:`ex_mdl-maximum-likelihood-small-samples-boundary`).

<!--en:5f8cb019-->
- *Un support qui se déplace avec le paramètre.* Pour la loi uniforme sur $[0,\theta]$, le MLE vaut $\max_i x_i$. Son erreur décroît à la vitesse $1/n$ au lieu de $1/\sqrt n$, et un rééchelonnement sans biais bat le plancher de Cramér-Rao (exercice :exref:`ex_mdl-maximum-likelihood-moving-support`).

<!--en:40f2c419-->
- *Information singulière.* La symétrie de rééchelonnement d'un réseau ReLU confère un vecteur nul à la matrice de Fisher $I$, de sorte que $I^{-1}$ n'existe pas (exercice :exref:`ex_mdl-maximum-likelihood-relu-symmetries`).

<!--en:f8a74e93-->
*Mauvaise spécification.* Lorsqu'aucun membre $p_{\boldsymbol{\theta}}$ de la famille de modèles ne coïncide avec la vraie loi génératrice des données, le MLE converge vers le paramètre qui minimise la divergence de KL par rapport à la vérité :cite:`White.1982`. L'espérance du score s'annule toujours en cette limite, mais la variance du score, $B$, et la courbure espérée de la NLL, $A$, ne coïncident plus. L'étape III de notre calcul conduit alors à une variance $B/A^2$ au lieu de $1/I$, soit sous forme matricielle à la matrice de covariance *sandwich* $\mathbf A^{-1}\mathbf B\mathbf A^{-1}$ (exercice :exref:`ex_mdl-maximum-likelihood-sandwich`). Considérons, par exemple, l'ajustement d'un modèle de Poisson de paramètre $\lambda$ à des comptages surdispersés de moyenne $m$ et de variance $m+m^2/\alpha$. Comme le MLE de Poisson est la moyenne empirique, il retrouve bien $m$, avec une variance réelle égale à $(m+m^2/\alpha)/n$. Pourtant, l'information de Fisher $I=1/\lambda$ du modèle de Poisson prédit une variance $m/n$, trop faible d'un facteur $1+m/\alpha$, lequel vaut $3$ lorsque $m=4$ et $\alpha=2$.

<!--en:c9fa697c-->
Un réseau de neurones profond étant à la fois mal spécifié et non identifiable, nous ne pouvons pas attacher de barres d'erreur classiques à ses poids individuels. Ce que la théorie continue d'étayer, ce sont les énoncés portant sur la distribution prédictive ajustée, que les symétries de paramétrisation laissent invariante. La matrice de Fisher elle-même réapparaîtra à deux reprises dans la suite de cet ouvrage : comme courbure locale (hessienne) de la divergence de KL entre distributions voisines d'une famille paramétrique (:numref:`sec_mdl-divergences-distances`), et comme préconditionneur utilisé par l'optimisation par gradient naturel (:numref:`sec_mdl-adaptive-stochastic-methods`).

<!--en:faa31af0-->
## Estimation MAP et régularisation

<!--en:5097e874-->
Treize lancers nous ont fourni une estimation raisonnable ; trois lancers peuvent mettre le maximum de vraisemblance totalement en échec. Supposons que trois lancers donnent HHH. Le MLE vaut $\hat\theta=3/3=1$, ce qui attribue une probabilité nulle à pile, de sorte que le tout premier pile observé par la suite engendre une NLL infinie. Tout classifieur fondé sur des comptages qui rencontre une combinaison attribut-classe jamais vue durant l'entraînement se heurte exactement à la même pathologie. Quiconque a déjà manipulé une pièce sait bien que trois faces ne prouvent nullement que pile est impossible. Il nous faut un moyen rigoureux d'exprimer, avant même d'observer la moindre donnée, qu'une pièce n'est presque jamais entièrement biaisée d'un seul côté.

<!--en:6115d930-->
Une distribution de probabilité sur les paramètres traduit une telle connaissance préalable. Le maximum de vraisemblance ne lui laissait aucune place, car il n'attribuait de probabilités qu'aux jeux de données. En introduisant une **loi a priori** $p(\boldsymbol{\theta})$, la règle de Bayes combine la loi a priori et la vraisemblance pour produire une distribution sur les paramètres sachant les données observées :

<!--en:3699ef1e-->
Le membre de gauche est la **loi a posteriori**, qui représente notre croyance mise à jour après observation des données. Le dénominateur est l'**évidence**, c'est-à-dire la probabilité marginale des données moyennée sur toutes les valeurs possibles des paramètres ; point crucial, elle ne dépend pas de $\boldsymbol{\theta}$. L'estimation du **maximum a posteriori** (MAP) est le mode (le pic) de la loi a posteriori. Comme l'évidence est constante par rapport à $\boldsymbol{\theta}$, maximiser la loi a posteriori revient, en prenant l'opposé du logarithme, à écrire

<!--en:9ad20b90-->
L'estimation MAP minimise donc la NLL habituelle augmentée d'une pénalité additive, l'opposé de la log-densité a priori. Une loi a priori qui attribue une faible probabilité aux valeurs extrêmes des paramètres les pénalise, jouant exactement le rôle d'un régularisateur. Pour HHH, une loi a priori équivalant à l'ajout d'une face fictive et d'un pile fictif (la loi a priori $\mathrm{Beta}(2,2)$ ci-dessous) donne $\hat\theta_{\textrm{MAP}}=(3+1)/(3+2)=4/5$. Un pile ultérieur coûte alors $-\log(1/5)=1.6$ nat, soit une surprise finie plutôt qu'infinie.

<!--en:2f0247a8-->
### Loi a priori gaussienne et décroissance des poids

<!--en:6cc7c691-->
La décroissance des poids, régularisateur standard de l'apprentissage profond, correspond à la pénalité MAP issue d'une loi a priori gaussienne. Cela vaut pour la décroissance des poids sous sa forme de pénalité $L_2$ ; la variante découplée employée avec Adam (:numref:`sec_adamw`) n'est plus exactement une pénalité MAP. La :numref:`sec_weight_decay` a établi cette correspondance pour la régression linéaire ; nous la reformulons ici avec les notations de cette section pour tout modèle à bruit cible gaussien. Supposons chaque paramètre petit a priori et indépendant des autres, $\theta_j \sim \mathcal{N}(0,\tau^2)$, où $\tau$ reflète l'ordre de grandeur typique attendu. La densité a priori est proportionnelle à $\exp\!\big(-\lVert\boldsymbol{\theta}\rVert_2^2/(2\tau^2)\big)$, de sorte que l'opposé de son logarithme vaut $\lVert\boldsymbol{\theta}\rVert_2^2/(2\tau^2)$ à une constante près. En combinant ce terme avec la NLL gaussienne de l':eqref:`eq_mdl-gaussian-nll`, l'objectif MAP de l':eqref:`eq_mdl-map` devient

<!--en:b9013ff1-->
Multiplier l'ensemble par la constante strictement positive $\sigma^2/n$ laisse le minimiseur inchangé et restitue l'objectif avec décroissance des poids de la :numref:`sec_weight_decay`,

<!--en:7828932e-->
Ne pas pénaliser le biais $b$, comme le fait habituellement cet ouvrage, correspond à une loi a priori uniforme impropre sur $b$. Remarquons que le coefficient de pénalisation $\lambda$ dans la perte moyennée décroît en $1/n$ : la loi a priori pèse surtout lorsque les données sont rares et s'efface à mesure que l'échantillon grandit. La :numref:`subsec_mdl-weight-decay-duality` interprète de manière équivalente cette même pénalité comme une contrainte sur la norme des poids.

<!--en:08ed1622-->
Remplacer la loi a priori gaussienne par une loi a priori de *Laplace* $p(\boldsymbol{\theta})\propto e^{-\lVert\boldsymbol{\theta}\rVert_1/s}$ d'échelle $s$ produit la pénalité $L_1$ égale à $\lVert\boldsymbol{\theta}\rVert_1/s$, dont le point anguleux marqué en zéro favorise des zéros exacts et donc des vecteurs de paramètres parcimonieux. La :numref:`fig_mdl-prob-map-prior` illustre cet équilibre de forces en une dimension : la NLL tire vers le MLE, l'opposé de la log-densité a priori tire vers la moyenne a priori, et l'estimation MAP se stabilise entre les deux.

<!--en:0a294a35-->
![Le maximum a posteriori réalise un compromis entre les données et la loi a priori. La log-vraisemblance négative (bleu) atteint son minimum au MLE ; lui ajouter l'opposé du logarithme d'une loi a priori gaussienne centrée sur la moyenne a priori (orangé, en pointillés) produit l'objectif MAP (vert), attirant le minimum depuis le MLE vers la moyenne a priori. Une loi a priori plus resserrée ($\tau$ plus petit) tire plus fortement, tandis que lorsque $\tau\to\infty$ la loi a priori s'aplatit et le MAP se réduit au MLE.](../img/mdl-prob-map-prior.svg)

<!--en:11276f71-->
Ce même schéma rend immédiats les deux cas limites. Lorsque la loi a priori s'aplatit ($\tau\to\infty$ ou $s\to\infty$), la pénalité disparaît ; et lorsque la taille d'échantillon $n$ augmente, la NLL se creuse proportionnellement à $n$ tandis que la loi a priori reste fixe. Dans l'une et l'autre limite, le MAP reconverge vers le MLE.

<!--en:4deca5c6-->
### Loi a priori bêta et pseudo-comptages

<!--en:9dfaa1a8-->
Pour la pièce, le paramètre $\theta$ vit sur $[0,1]$, ce qui fait de la famille bêta la loi a priori naturelle. Une loi a priori $\mathrm{Beta}(a,b)$ avec $a,b>0$ a une densité proportionnelle à $\theta^{a-1}(1-\theta)^{b-1}$. La multiplier par la vraisemblance de la pièce de l':eqref:`eq_mdl-coin-like` ajoute simplement les effectifs observés aux exposants, de sorte que la loi a posteriori demeure dans la famille bêta, conformément à la mise à jour conjuguée de la :numref:`sec_mdl-exponential-family` :

<!--en:c4ec064a-->
Cette loi a posteriori présente exactement la forme fonctionnelle d'une vraisemblance de pièce associée à $n_H+a-1$ faces et $n_T+b-1$ piles. Dès que ces deux exposants sont strictement positifs, la maximiser revient exactement à calculer le MLE de la pièce, selon la règle « exposant de face divisé par exposant total » :

<!--en:652cccfe-->
Pour le mode a posteriori, la loi a priori agit donc comme $a-1$ faces fictives et $b-1$ piles fictifs ajoutés à l'échantillon avant le calcul de la fréquence empirique. Cela rejoint la convention de la :numref:`sec_mdl-exponential-family` : $a$ et $b$ sont les *pseudo-comptages* de la moyenne a posteriori, tandis que $a-1$ et $b-1$ sont ceux du mode a posteriori. Une loi a priori $\mathrm{Beta}(2,2)$ ajoute au mode un lancer fictif de chaque issue, déplaçant notre $9/13\approx 0.692$ vers $(9+1)/(13+2) = 2/3$ et HHH vers $4/5$. Une loi a priori forte $\mathrm{Beta}(30,30)$ ancre l'estimation MAP près de $1/2$ tant que les lancers observés ne l'emportent pas sur ses $58$ lancers fictifs.

<!--en:371e2b3f-->
Ces deux résumés se rejoignent dans une formule classique. Sous la loi a priori uniforme $\mathrm{Beta}(1,1)$, la moyenne a posteriori est la règle de succession de Laplace, $(n_H+1)/(n+2)$ :cite:`Laplace.1814`, bien connue dans les classifieurs fondés sur des comptages sous le nom de lissage par ajout de un. Ce même rapport correspond à l'estimation MAP sous $\mathrm{Beta}(2,2)$, alors que le MAP sous la loi a priori uniforme $\mathrm{Beta}(1,1)$ redonne simplement le MLE ordinaire. Le lissage par ajout de un est donc une moyenne a posteriori sous loi a priori uniforme, et non une estimation MAP sous loi a priori uniforme.

<!--en:02094966-->
### Mode a posteriori et distribution a posteriori

<!--en:78e21cf6-->
Le mode a posteriori souffre d'une faiblesse subtile : il dépend de la manière dont nous paramétrons le modèle. Lors d'un changement de variable non linéaire, une densité de probabilité est multipliée par un facteur jacobien, ce qui déplace son pic bien que les probabilités de toutes les régions restent identiques. Une loi a priori $\mathrm{Beta}(1,1)$ est uniforme en $\theta$, mais exactement la même croyance exprimée en fonction de la log-cote $\eta=\log\frac{\theta}{1-\theta}$ n'est plus uniforme, et calculer l'estimation MAP en $\eta$ conduit à $10/15$ au lieu de $9/13$ (exercice :exref:`ex_mdl-maximum-likelihood-map-log-odds`). La vraisemblance ne comporte aucun jacobien, car ses valeurs sont des probabilités de données directement rattachées aux points de l'espace des paramètres. Par conséquent, le MLE est **équivariant** : si $\hat\theta$ est le MLE de $\theta$, alors $g(\hat\theta)$ est le MLE de $g(\theta)$ pour toute transformation bijective $g$ :cite:`Wasserman.2013`. Par exemple, le MLE de la log-cote de la pièce vaut simplement $\log\frac{9/13}{4/13}=\log\frac94$. C'est pourquoi le maximum de vraisemblance est défini sans loi a priori, plutôt que comme « un MAP sous loi a priori uniforme », dont le résultat changerait à chaque réécriture du paramètre. L'équivariance a elle aussi sa contrepartie : comme le montre ce même exercice, aucun estimateur ne peut être à la fois équivariant et sans biais sous toute reparamétrisation.

<!--en:271a8c86-->
Une limite plus profonde encore tient au fait que le MAP, tout comme le MLE, résume toute notre connaissance en un unique vecteur de paramètres. La distribution a posteriori complète $p(\boldsymbol{\theta}\mid X)$ décrit l'incertitude qui subsiste sur les paramètres après observation des données. Effectuer des prédictions en moyennant sur cette incertitude, $\int p(x\mid\boldsymbol{\theta})\,p(\boldsymbol{\theta}\mid X)\,d\boldsymbol{\theta}$, prend en compte l'incertitude paramétrique, tandis qu'y substituer simplement le mode l'ignore. Comme de telles intégrales admettent rarement une expression analytique, leur approximation constitue l'objet de la :numref:`sec_mdl-bayesian-computation`.

<!--en:039d9c59-->
Un obstacle plus immédiat se présente auparavant. Tout dans cette section supposait que nous pouvions écrire directement la probabilité de chaque observation comme fonction des paramètres. Lorsque chaque point de données provient de l'une de plusieurs sources cachées sans que nous sachions laquelle, cette probabilité devient une somme sur les possibilités latentes, et le logarithme d'une somme ne se sépare plus proprement en termes simples. La :numref:`sec_mdl-latent-em-elbo` montre quel objectif optimiser à la place.

<!--en:30ac03ff-->
## Résumé

<!--en:72ca6440-->
Le maximum de vraisemblance sélectionne les paramètres sous lesquels les données observées sont les plus probables ; en pratique, cela revient à minimiser la log-vraisemblance négative (NLL), somme des surprises individuelles par exemple. La plupart des fonctions de perte usuelles découlent ainsi du choix d'un modèle de bruit : l'erreur quadratique d'un bruit gaussien, l'erreur absolue d'un bruit de Laplace et l'entropie croisée de résultats discrets, cas dans lequel la perte moyenne ne peut jamais descendre sous l'entropie des fréquences empiriques. La courbure de cette même perte quantifie la précision de l'estimation : sous des conditions de régularité, l'erreur de l'estimateur du maximum de vraisemblance (MLE) est approximativement gaussienne de variance $1/(nI)$, où l'information de Fisher $I$ est à la fois la variance du score et la courbure moyenne de la NLL, atteignant la borne inférieure de Cramér-Rao pour les estimateurs sans biais. Ces garanties classiques tombent en défaut lorsqu'un modèle est mal spécifié ou non identifiable, or les réseaux de neurones profonds cumulent ces deux traits. Enfin, introduire une distribution a priori transforme l'estimation du maximum a posteriori (MAP) en la somme de la NLL et d'un terme de régularisation : une distribution a priori gaussienne conduit à la décroissance des poids et une distribution a priori bêta ajoute des pseudo-comptages, bien que l'estimateur MAP réduise toujours la distribution a posteriori à un unique point.

<!--en:2294243a-->
## Exercices

<!--en:7607c3bb-->
1. **Le plancher de l'entropie croisée.** Pour des résultats discrets, la NLL moyenne vaut $H(\hat p_{\textrm{data}})+D_{\textrm{KL}}(\hat p_{\textrm{data}}\,\|\,p_{\boldsymbol{\theta}})$ d'après la :numref:`subsec_mdl-nll-crossentropy`, et ne peut donc pas descendre sous l'entropie empirique.
    1. Évaluez ce plancher en nats pour la séquence de lancers de pièce comptant $9$ faces et $4$ piles, ainsi que l'écart KL du modèle de pièce équilibrée $\theta=1/2$.
    1. Un classifieur modélise $p(y\mid\mathbf x)$ et peut représenter séparément n'importe quelle loi sur les étiquettes pour chaque entrée distincte. Montrez que la plus petite NLL moyenne qu'il puisse atteindre sur un jeu d'entraînement est l'entropie conditionnelle empirique $\sum_{\mathbf x}\hat p_{\textrm{data}}(\mathbf x)\,H\big(\hat p_{\textrm{data}}(\cdot\mid\mathbf x)\big)$. Évaluez-la pour une tâche binaire dans laquelle chacune de $100$ entrées distinctes apparaît $10$ fois et porte une étiquette erronée lors d'exactement une de ses occurrences.
    1. Supposons maintenant que chaque entrée d'entraînement n'apparaisse qu'une seule fois, comme dans un jeu de données d'images typique. Que vaut alors le plancher de la question (b) ? Pourquoi une perte d'entraînement proche de zéro ne dit-elle plus rien du niveau de bruit affectant les étiquettes ? Quelle grandeur mesurable a pour plancher l'entropie conditionnelle théorique $H(Y\mid X)$ ?
   :exlabel:`ex_mdl-maximum-likelihood-cross-entropy-floor`

<!--en:d1599121-->
1. **Variance du bruit apprise.** La NLL gaussienne de l':eqref:`eq_mdl-gaussian-nll` maintient la variance $\sigma^2$ fixe. Ici, la variance est elle aussi apprise.
    1. Supposons qu'une variance commune $\sigma^2$ soit un paramètre au même titre que $\boldsymbol{\theta}$. Minimisez la NLL par rapport à $\sigma^2$ à $\boldsymbol{\theta}$ fixé et montrez que l'objectif restant s'écrit $\tfrac n2\log\big(\tfrac1n\sum_i(y_i-\hat y_i)^2\big)$ à une constante additive près. Le minimiseur en $\boldsymbol{\theta}$ demeure-t-il l'ajustement des moindres carrés ?
    1. Un réseau prédit une moyenne $\hat y(\mathbf x)$ et une variance $\hat\sigma^2(\mathbf x)>0$ pour chaque entrée. À une constante additive près, sa NLL sur le jeu d'entraînement vaut

       $$\sum_{i=1}^n\Big[\frac{(y_i-\hat y(\mathbf x_i))^2}{2\hat\sigma^2(\mathbf x_i)}+\frac12\log\hat\sigma^2(\mathbf x_i)\Big].$$

       Montrez que cet objectif n'est pas minoré si le réseau parvient à ajuster exactement un point d'entraînement tout en faisant tendre sa variance vers zéro. Quelle propriété de la vraisemblance d'un mélange de gaussiennes à la :numref:`sec_mdl-latent-em-elbo` découle de la même cause ?
    1. Calculez le gradient du terme associé à l'exemple $i$ par rapport à $\hat y(\mathbf x_i)$. Supposons que la variance prédite suive le carré du résidu, $\hat\sigma^2(\mathbf x_i)\approx r_i^2$ avec $r_i=y_i-\hat y(\mathbf x_i)$. Comment l'amplitude du gradient dépend-elle alors de $|r_i|$, et comment cela se compare-t-il à l'erreur quadratique ? Quel effet cette pondération produit-elle sur l'ajustement de la moyenne dans les régions où l'ajustement est encore médiocre :cite:`Seitzer.Tavakoli.Antic.ea.2022` ?
   :exlabel:`ex_mdl-maximum-likelihood-learned-noise-variance`

<!--en:d5526387-->
1. **Des pertes qui ne sont pas des vraisemblances.** Soit $\phi(y,o)$ une fonction de perte portant sur une étiquette $y$ et une sortie du modèle $o$, et posons $Z(o)=\sum_y e^{-\phi(y,o)}$. Si $Z(o)$ ne dépend pas de $o$, alors $e^{-\phi(y,o)}/Z$ définit une distribution conditionnelle de $y$ sachant $o$ dont la NLL vaut $\phi$ à une constante près, de sorte que minimiser $\phi$ revient à maximiser la vraisemblance.
    1. Pour des étiquettes $y\in\{-1,+1\}$, montrez que la perte logistique $\phi(y,o)=\log(1+e^{-yo})$ vérifie $Z(o)=1$, et identifiez la probabilité que le modèle attribue à $y=+1$.
    1. Calculez $Z(o)$ pour la perte charnière $\phi(y,o)=\max(0,1-yo)$ des machines à vecteurs de support, séparément pour $|o|\le1$ et pour $|o|>1$. Concluez que la perte charnière n'est la NLL, à une constante près, d'aucune distribution conditionnelle de $y$ sachant $o$. Quel terme faut-il ajouter à la perte charnière pour obtenir la NLL de $e^{-\phi(y,o)}/Z(o)$, et comment ce terme se comporte-t-il lorsque $|o|$ croît ?
    1. Pour une cible réelle $y$ et une prédiction $\hat y$, prenons une perte quelconque ne dépendant que du résidu, $\phi(y,\hat y)=\rho(y-\hat y)$ avec $\int e^{-\rho(r)}\,dr<\infty$, telle que la perte de Huber. Montrez que $Z(\hat y)=\int e^{-\rho(y-\hat y)}\,dy$ ne dépend pas de $\hat y$. Pourquoi la condition étudiée dans cet exercice est-elle automatiquement vérifiée pour de telles pertes de régression, mais contraignante pour des pertes de classification ?
   :exlabel:`ex_mdl-maximum-likelihood-losses-not-likelihoods`

<!--en:d6d0aec3-->
1. [code] **Effets de bord : données séparables et événements rares.** Le maximum de vraisemblance se comporte mal lorsque le meilleur paramètre se situe au bord de son domaine.
    1. Deux points étiquetés, $x=-1$ avec $y=0$ et $x=+1$ avec $y=1$, sont ajustés par une régression logistique sans biais $P(y=1\mid x)=\operatorname{sigmoid}(wx)$. Montrez que la NLL vaut $2\log(1+e^{-w})$, qu'elle décroît pour tout $w$ en tendant vers $0$, et qu'aucun $w$ fini n'atteint cette borne inférieure. Quelle séquence de lancers de pièce étudiée dans le texte présente le même défaut, et que prédit la limite $w\to\infty$ pour un nouveau point en $x=0.1$ ?
    1. Ajoutez la distribution a priori $w\sim\mathcal N(0,\tau^2)$. Montrez que l'estimation MAP est solution de $2\operatorname{sigmoid}(-w)=w/\tau^2$, et résolvez numériquement cette équation pour $\tau=1$. Généralisez : pour tout jeu de données linéairement séparable, la NLL logistique a pour infimum $0$ sans admettre de minimiseur, tandis qu'une distribution a priori gaussienne restaure une estimation MAP finie.
    1. Pour la pièce de monnaie, le coefficient d'asymétrie de $\hat\theta=n_H/n$ vaut $(1-2\theta)/\sqrt{n\theta(1-\theta)}$. Évaluez-le pour $\theta=0.7$ et pour $\theta=0.95$ en $n=400$, puis déterminez la taille d'échantillon $n$ à laquelle $\theta=0.95$ retrouve la même asymétrie que $\theta=0.7$ en $n=400$. Pour $\theta$ proche de $1$, exprimez cette asymétrie en fonction du nombre espéré de piles $n(1-\theta)$. Pourquoi est-ce cet effectif, et non $n$, qui détermine si l'approximation gaussienne est précise ?
    1. Simulez $20{,}000$ jeux de données de $n=400$ lancers (`rng.binomial(n, theta, 20000) / n`), et tracez l'histogramme de $\sqrt n(\hat\theta-\theta)$ pour $\theta=0.7$ et $\theta=0.95$ en regard de $\mathcal N\big(0,\theta(1-\theta)\big)$. Décrivez comment l'histogramme obtenu pour $\theta=0.95$ s'écarte de la courbe théorique.
   :exlabel:`ex_mdl-maximum-likelihood-small-samples-boundary`

<!--en:01364979-->
1. **Estimation MAP en log-cote.** Paramétrez la pièce par sa log-cote $\eta=\log\frac{\theta}{1-\theta}$, de sorte que $\theta=\operatorname{sigmoid}(\eta)$ et $\frac{d\theta}{d\eta}=\theta(1-\theta)$. Conservez la distribution a priori uniforme $\mathrm{Beta}(1,1)$ sur $\theta$ ainsi que la séquence comptant $9$ faces et $4$ piles.
    1. À l'aide de la formule de changement de variable pour les densités, $p_\eta(\eta)=p_\theta(\theta)\,\lvert d\theta/d\eta\rvert$, établie à la :numref:`sec_mdl-joint-distributions`, déterminez la densité a priori sur $\eta$ qu'implique cette croyance initiale. Montrez qu'il s'agit de la densité logistique $e^{-\eta}/(1+e^{-\eta})^2$, loi de $\log\frac{U}{1-U}$ pour une variable uniforme $U$, et expliquez ce résultat par l'échantillonnage par inversion de la fonction de répartition, sans calcul.
    1. Déterminez l'estimation MAP de $\eta$ et ramenez-la dans l'espace de $\theta$. Comparez-la à l'estimation MAP dans la paramétrisation en $\theta$, au MLE $\log\frac94$ de la :numref:`subsec_mdl-map-vs-posterior`, ainsi qu'à la règle de succession de Laplace.
    1. Répétez la question (b) pour une distribution a priori générale $\mathrm{Beta}(a,b)$ et des effectifs $n_H,n_T$. Quelle caractéristique résumée de la distribution a posteriori sur $\theta$ l'estimation MAP en log-cote reproduit-elle ?
    1. Le MLE est équivariant : le MLE de $\theta^2$ est donc $\hat\theta^2$. Montrez que son biais vaut $\mathbb{E}[\hat\theta^2]-\theta^2=\textrm{Var}(\hat\theta)=\theta(1-\theta)/n$, et évaluez-le pour $\theta=9/13$ et $n=13$. Déduisez-en qu'aucun estimateur ne peut être simultanément équivariant sous toute reparamétrisation bijective lisse et sans biais pour chacune d'elles.
   :exlabel:`ex_mdl-maximum-likelihood-map-log-odds`

<!--en:444bc986-->
1. **Symétries d'un réseau ReLU.** ● Considérons le réseau $f_{\boldsymbol{\theta}}(x)=\sum_{j=1}^h a_j\,\mathrm{ReLU}(w_jx)$ d'entrée scalaire $x$ et de paramètres $\boldsymbol{\theta}=(a_1,w_1,\ldots,a_h,w_h)$, associé au modèle de régression $y\sim\mathcal N(f_{\boldsymbol{\theta}}(x),\sigma^2)$ à variance $\sigma^2$ fixée. L'identifiabilité est définie à la :numref:`subsec_mdl-mle-estimator-theory`.
    1. Montrez que remplacer $(a_j,w_j)$ par $(c\,a_j,\,w_j/c)$ pour tout $c>0$ laisse $f_{\boldsymbol{\theta}}$ inchangée. Combien de vecteurs de paramètres distincts définissant la même fonction les permutations des neurones cachés engendrent-elles lorsqu'aucune paire de neurones ne coïncide ?
    1. Montrez à partir de l':eqref:`eq_mdl-fisher` que la matrice d'information de Fisher de ce modèle s'écrit $I(\boldsymbol{\theta})=\mathbb{E}_x\big[\nabla_{\boldsymbol{\theta}}f_{\boldsymbol{\theta}}(x)\,\nabla_{\boldsymbol{\theta}}f_{\boldsymbol{\theta}}(x)^\top\big]/\sigma^2$. Dérivez le changement d'échelle de la question (a) par rapport à $c$ en $c=1$ pour exhiber un vecteur non nul $\mathbf v$ vérifiant $I(\boldsymbol{\theta})\mathbf v=\mathbf 0$. Quelle hypothèse sous-jacente à l':eqref:`eq_mdl-asymptotic-normality` est ainsi mise en défaut ?
    1. Le coefficient diagonal de la hessienne de l'erreur quadratique moyenne $\tfrac1n\sum_i(y_i-f_{\boldsymbol{\theta}}(x_i))^2$ relatif à $a_j$ vaut $\tfrac2n\sum_i\mathrm{ReLU}(w_jx_i)^2$. Comment ce coefficient varie-t-il sous le changement d'échelle de la question (a) ? Calculez le coefficient correspondant pour $w_j$ et expliquez pourquoi, pour un neurone ReLU, il ne comporte aucun terme lié au résidu (en dehors des coudes $w_jx_i=0$). Comment évolue-t-il sous ce même changement d'échelle ? Qu'est-ce que cela implique pour les mesures de platitude d'un minimum fondées sur les valeurs propres de la hessienne :cite:`Dinh.Pascanu.Bengio.ea.2017` ?
   :exlabel:`ex_mdl-maximum-likelihood-relu-symmetries`

<!--en:4923ca9c-->
1. **Un support dépendant du paramètre.** ● Soient $x_1,\ldots,x_n$ indépendantes et uniformes sur $[0,\theta]$, où $\theta>0$ est inconnu. Ce modèle viole l'une des conditions de régularité de la :numref:`subsec_mdl-mle-estimator-theory`.
    1. Écrivez la vraisemblance comme fonction de $\theta$ et montrez que le MLE est $\hat\theta=\max_i x_i$. Pourquoi annuler une dérivée ne permet-il pas de le trouver ?
    1. Montrez que $P\big(n(\theta-\hat\theta)>t\big)=\big(1-\tfrac{t}{n\theta}\big)^n$ pour $0\le t\le n\theta$, et déterminez la limite lorsque $n\to\infty$. À quelle vitesse en fonction de $n$ l'erreur décroît-elle, et la loi limite est-elle gaussienne ?
    1. Sur le support, le score vaut $s(x;\theta)=-1/\theta$. Calculez $\mathbb{E}_\theta[s]$. Quelle étape de la démonstration établissant que le score est d'espérance nulle tombe en défaut (comparez à l'exercice :exref:`ex_mdl-integral-calculus-moving-support` de la :numref:`sec_mdl-expectation-gradients`) ?
    1. L'estimateur sans biais $\tfrac{n+1}{n}\hat\theta$ a pour variance $\theta^2/(n(n+2))$. Comparez cette variance à la valeur $1/(n\,\mathbb{E}_\theta[s^2])$ que l':eqref:`eq_mdl-cramer-rao` donnerait comme borne inférieure. Quelle étape de la démonstration de cette borne échoue ici ?
   :exlabel:`ex_mdl-maximum-likelihood-moving-support`

<!--en:f136f1ae-->
1. [extended] **Mauvaise spécification et covariance sandwich.** ●● Cet exercice établit heuristiquement la normalité asymptotique lorsque les deux expressions de l'information de Fisher diffèrent. Lorsqu'aucun membre de la famille de modèles ne coïncide avec la vraie loi génératrice des données, le MLE converge vers le paramètre pseudo-vrai $\boldsymbol{\theta}^\dagger$ qui minimise la divergence KL dans la population (:numref:`subsec_mdl-mle-limits`), et sa dispersion n'est plus donnée par $I^{-1}/n$ :cite:`White.1982`. Posons $\mathbf A=-\mathbb{E}\big[\nabla^2_{\boldsymbol{\theta}}\log p(x\mid\boldsymbol{\theta}^\dagger)\big]$ et $\mathbf B=\mathbb{E}\big[s(x;\boldsymbol{\theta}^\dagger)\,s(x;\boldsymbol{\theta}^\dagger)^\top\big]$, les espérances étant prises sous la vraie loi des données.
    1. Développez la condition du premier ordre $\sum_i s(x_i;\hat{\boldsymbol{\theta}})=\mathbf 0$ au premier ordre autour de $\boldsymbol{\theta}^\dagger$, puis appliquez le théorème central limite à $\tfrac{1}{\sqrt n}\sum_i s(x_i;\boldsymbol{\theta}^\dagger)$ pour justifier que

       $$\sqrt n\,\big(\hat{\boldsymbol{\theta}}-\boldsymbol{\theta}^\dagger\big)\xrightarrow{d}\mathcal N\big(\mathbf 0,\ \mathbf A^{-1}\mathbf B\mathbf A^{-1}\big).$$

       Pourquoi la relation $\mathbb{E}\big[s(x;\boldsymbol{\theta}^\dagger)\big]=\mathbf 0$ reste-t-elle vraie alors même que le modèle est faux ? Montrez que la matrice de covariance se réduit à celle de l':eqref:`eq_mdl-asymptotic-normality` lorsque le modèle est bien spécifié.
    1. Ajustez un modèle de Poisson d'intensité $\lambda$ à des comptages issus d'une loi binomiale négative de moyenne $m$ et de paramètre de forme $\alpha$, dont la variance vaut $m+m^2/\alpha$. Déterminez $\hat\lambda$, $\lambda^\dagger$, $\mathbf A$ et $\mathbf B$. De quel facteur l'inverse de l'information de Fisher sous-estime-t-elle la variance de $\hat\lambda$ ?
    1. Ajustez la régression de Poisson $\log\lambda(x)=w_0+w_1x$ à une seule caractéristique par la méthode de Newton, dont la mise à jour s'écrit pour ce modèle $\mathbf w\leftarrow\mathbf w+(\mathbf Z^\top\operatorname{diag}(\lambda_i)\mathbf Z)^{-1}\mathbf Z^\top(\mathbf y-\boldsymbol\lambda)$, où $\mathbf Z$ a pour lignes $(1, x_i)$ et $\lambda_i=\lambda(x_i)$. Une observation est désormais un couple $(x_i,y_i)$, et $\log p(y_i\mid x_i,\mathbf w)$ remplace $\log p(x\mid\boldsymbol{\theta})$ dans $\mathbf A$ et $\mathbf B$ ; estimez ces deux matrices par des moyennes empiriques évaluées en $\hat{\mathbf w}$. Engendrez $2{,}000$ jeux de données de $n=500$ couples avec $x\sim\mathcal N(0,1)$, $\mathbf w=(1,0.5)$ et des comptages binomiaux négatifs de paramètre $\alpha=2$ : tirez d'abord une intensité selon la loi Gamma de forme $\alpha$ et de moyenne $\lambda(x)$, puis un comptage de Poisson de cette intensité. Comparez trois erreurs types de $\hat w_1$ : celle tirée de l'inverse de l'information de Fisher, celle fournie par la formule sandwich et l'écart-type empirique de $\hat w_1$ à travers les jeux de données. Quelle fraction des intervalles nominaux à $95\%$ des deux premières méthodes recouvre effectivement $w_1=0.5$ ? Répétez l'expérience pour $\alpha=10^6$.
    1. L'exercice :exref:`ex_mdl-distributions-poisson-regression`c de la :numref:`sec_mdl-exponential-family` montre que l'ajustement de Poisson reconstitue malgré tout $\mathbf w$ lorsque les comptages sont surdispersés. Quel élément du modèle devrait être erroné pour que $\mathbf w^\dagger$ diffère de $\mathbf w$ ? Quel paramètre l'intervalle sandwich de la question (c) recouvre-t-il dans ce cas ?
   :exlabel:`ex_mdl-maximum-likelihood-sandwich`

<!--en:229f8652-->
[Discussions](https://d2l.discourse.group/t/416)

<!--en:2b46c1c0-->
[Discussions](https://d2l.discourse.group/t/1096)

<!--en:8f59a3a0-->
[Discussions](https://d2l.discourse.group/t/1097)

<!--en:8f59a3a0-2-->
[Discussions](https://d2l.discourse.group/t/1097)

<!--en:3d2f153d-->
Maximum de vraisemblance, information de Fisher et estimation MAP<br>**vraisemblance et NLL · plancher de KL · modèles de bruit · score et information de Fisher · borne de Cramér-Rao · MAP et lois a priori**

<!--en:819eec5a-->
::: {.slide title="Neuf faces en treize lancers : pourquoi 9/13 ?"}

<!--en:25d9aa8a-->
[Motivation et problème central]{.kicker}

<!--en:dd32f200-->
- **Quel principe désigne $\hat{\theta} = 9/13 \approx 0.692$ ?** Pourquoi la fréquence empirique est-elle le bon estimateur, et comment ce même principe définit-il les pertes de réseaux à $10^9$ paramètres ?

<!--en:d46913ac-->
- **Avec quelle finesse $13$ lancers cernent-ils $\theta$ ?** La courbure $1/\sqrt{nI(\hat{\theta})} \approx 0.128$ produit un intervalle à $95\%$ $[0.44, 0.94]$ qui englobe encore une pièce équilibrée ($\theta = 0.5$).

<!--en:a4f1dd57-->
- **Et si $3$ lancers donnent $\mathrm{HHH}$ ?** Les lois a priori (MAP) régularisent les petits échantillons afin que pile ne soit jamais déclaré impossible ($\hat{\theta} = 1$).

<!--en:76db6728-->
::: {.slide title="Le principe du maximum de vraisemblance"}

<!--en:08cb5ebf-->
[La fonction de vraisemblance]{.kicker}

<!--en:6a2951d3-->
- **Probabilité contre vraisemblance :** fixer $\boldsymbol{\theta}$ et faire varier $X$ donne une loi normalisée sur les jeux de données ; fixer l'échantillon observé $X$ et faire varier $\boldsymbol{\theta}$ donne la **vraisemblance** (dont l'intégrale en $\boldsymbol{\theta}$ ne vaut pas $1$).

<!--en:514f665e-->
- **Point de vue fréquentiste :** $\boldsymbol{\theta}$ est une constante fixe inconnue ; le MLE retient le vecteur de paramètres sous lequel le jeu de données observé $X$ était le plus probable.

<!--en:62572eb6-->
::: {.slide title="Exemple détaillé : la vraisemblance d'une pièce"}

<!--en:b7088e6c-->
[Maximum de vraisemblance de Bernoulli]{.kicker}

<!--en:8ba05e61-->
- **Les lancers indépendants se multiplient :** pour $n_H$ faces et $n_T$ piles, la vraisemblance vaut $P(X \mid \theta) = \theta^{n_H}(1-\theta)^{n_T}$.

<!--en:26625088-->
- **Le logarithme conserve le sommet :** dériver $\log P(X \mid \theta) = n_H \log \theta + n_T \log(1-\theta)$ donne :
  $$\frac{n_H}{\theta} - \frac{n_T}{1-\theta} = 0 \implies \hat{\theta} = \frac{n_H}{n_H + n_T}$$

<!--en:2ea82a51-->
- **La taille d'échantillon accentue la courbure :** passer de $9/13$ à $90/130$ laisse le pic en $\hat{\theta} = 9/13 \approx 0.69$, mais resserre la courbe de vraisemblance d'un facteur $\sqrt{10} \approx 3.2\times$.

<!--en:c0ee66eb-->
::: {.slide title="Soupassement en virgule flottante et log-vraisemblance négative"}

<!--en:78345ec6-->
[Stabilité numérique]{.kicker}

<!--en:73d58e61-->
- **Soupassement des produits :** multiplier $10^9$ facteurs proches de $1/2$ donne $(1/2)^{10^9} = \texttt{0.0}$ en `float32` et `float64`, détruisant tout signal de gradient.

<!--en:e3b71d02-->
- **NLL additive et SGD :** prendre $-\log$ transforme les produits en une somme bien conditionnée dont le gradient se découple en moyennes sans biais sur des mini-lots.

<!--en:1593669b-->
::: {.slide title="Minimiser la NLL par descente de gradient"}

<!--en:7233da4b-->
[Optimisation numérique]{.kicker}

<!--en:adf19569-->
Même lorsqu'il existe une solution analytique, on peut minimiser numériquement la NLL de la pièce $\ell(\theta) = -\bigl(n_H \log \theta + n_T \log(1-\theta)\bigr)$ sur $n_H = 8{,}675{,}309$ faces et $n_T = 256{,}245$ piles :

<!--en:d9b90987-->
**Écueil système (perte sommée contre perte moyennée) :** comme $\ell(\theta)$ est *sommée* sur $n \approx 8.9 \times 10^6$ lancers, son gradient porte un facteur $n$, ce qui impose un minuscule taux d'apprentissage `lr = 1e-9`. Diviser par $n$ pour minimiser la NLL *moyenne* $\frac{1}{n}\ell(\boldsymbol{\theta})$ rend le pas stable indépendant de la taille du lot ou du jeu de données.

<!--en:27157b8f-->
::: {.slide title="Entropie croisée et plancher de l'entropie empirique"}

<!--en:aeb9f79b-->
[Point de vue de la théorie de l'information]{.kicker}

<!--en:062b578f-->
- **Pourquoi les courbes d'entraînement plafonnent au-dessus de zéro :** l'entropie empirique $H(\hat{p}_{\mathrm{data}})$ est fixée par les données ($0.617$ nat pour $9/13$ faces).

<!--en:410a2cc3-->
- **Le MLE comme projection de KL directe :** minimiser la NLL moyenne équivaut à rapprocher $D_{\mathrm{KL}}(\hat{p}_{\mathrm{data}} \,\|\, p_{\boldsymbol{\theta}}) \ge 0$ de zéro autant que le permet la famille de modèles.

<!--en:07c976a5-->
::: {.slide title="Le MLE vu comme minimisation de la divergence KL directe"}

<!--en:3f7996e5-->
[Géométrie de l'entropie croisée]{.kicker}

<!--en:a63971ae-->
- **Plancher irréductible des données :** pour $9$ faces et $4$ piles, le plancher d'entropie empirique vaut $H(9/13) = 0.617$ nat, atteint uniquement en $\hat{\theta} = 9/13$.

<!--en:6b2fa11d-->
- **Pénalité de KL de paramètres mal spécifiés :** une pièce équilibrée ($\theta = 0.5$) atteint $\log 2 = 0.693$ nat ($0.076$ nat de divergence KL) ; $\theta = 0.9$ subit un écart de KL de $0.164$ nat.

<!--en:61b705b3-->
- **Plancher d'entraînement contre plancher de test en classification :** lorsque chaque entrée d'entraînement $\mathbf{x}_i$ est unique, sa loi empirique d'étiquettes est encodée à chaud ($H = 0$), de sorte que les réseaux surparamétrés peuvent ramener la NLL d'entraînement à $0$ tandis que la NLL de test reste minorée par $H(Y \mid X)$.

<!--en:3992e64f-->
::: {.slide title="Données continues et entropie différentielle"}

<!--en:c401684a-->
[Vraisemblances continues]{.kicker}

<!--en:6d4e4879-->
Pour des observations continues $x_1, \dots, x_n$ tirées selon une densité $p(x \mid \boldsymbol{\theta})$, la probabilité d'atteindre exactement un nombre réel donné est nulle. On exige plutôt une coïncidence à une petite tolérance $\epsilon > 0$ près :

<!--en:7808da11-->
- **La tolérance de mesure s'élimine :** la constante additive $-n\log\epsilon$ ne dépend pas de $\boldsymbol{\theta}$, si bien que minimiser la log-densité négative $-\sum_i \log p(x_i \mid \boldsymbol{\theta})$ est indépendant de $\epsilon$.

<!--en:7096be43-->
- **Une densité peut dépasser $1$ (et la NLL peut être négative) :** comme seule la quantité $\epsilon\,p(x \mid \boldsymbol{\theta})$ est une probabilité sans dimension, une densité étroite de petite variance $\sigma^2 \ll 1$ vérifie $p(x \mid \boldsymbol{\theta}) > 1$ et $\log p > 0$.

<!--en:f6a9b791-->
- **Objectif de KL en population :** au niveau de la population de vraie densité $p_\star$, $\mathbb{E}_{x \sim p_\star}[-\log p(x \mid \boldsymbol{\theta})] = h(p_\star) + D_{\mathrm{KL}}(p_\star \,\|\, p_{\boldsymbol{\theta}})$, où $h(p_\star) = -\int p_\star(x)\log p_\star(x)\,dx$ est l'entropie différentielle.

<!--en:4f0f1566-->
::: {.slide title="Les modèles de bruit dictent les pertes d'entraînement"}

<!--en:584eb32f-->
[Fonctions de perte probabilistes]{.kicker}

<!--en:7b9f58ee-->
Supposer que les cibles vérifient $y_i = f_{\boldsymbol{\theta}}(\mathbf{x}_i) + \varepsilon_i$ avec un bruit gaussien $\varepsilon_i \sim \mathcal{N}(0, \sigma^2)$ donne $-\log \prod_i \mathcal{N}(y_i; \hat{y}_i, \sigma^2) = \frac{1}{2\sigma^2}\sum_i (y_i - \hat{y}_i)^2 + \frac{n}{2}\log(2\pi\sigma^2)$. Chaque perte d'entraînement usuelle correspond à une loi conditionnelle de bruit $p(y \mid \mathbf{x})$ :

<!--en:c3c72eab-->
| Modèle de bruit $p(y \mid \mathbf{x})$ | NLL par exemple $-\log p(y \mid \mathbf{x})$ | Perte en apprentissage profond |

<!--en:2ba27c3f-->
| **Gaussien** ($\sigma^2$ fixe) | $\tfrac{1}{2\sigma^2}(y - \hat{y})^2 + \tfrac{1}{2}\log(2\pi\sigma^2)$ | Erreur quadratique moyenne (MSE) |

<!--en:c77be15a-->
| **Bernoulli** ($y \in \{0, 1\}$) | $-y\log \hat{p} - (1-y)\log(1-\hat{p})$ | Entropie croisée binaire (BCE) |

<!--en:530135ec-->
| **Catégoriel** ($\mathbf{y}$ encodé à chaud) | $-\sum_{k=1}^K y_k \log \hat{p}_k$ | Entropie croisée softmax |

<!--en:3c9cda8a-->
| **Laplace** (échelle $s$ fixe) | $\tfrac{1}{s}\lvert y - \hat{y}\rvert + \log(2s)$ | Erreur absolue moyenne (MAE / $L_1$) |

<!--en:fdd22e54-->
Toute perte n'est pas une log-vraisemblance négative : la perte charnière des SVM $\max(0, 1 - y\hat{y})$ ne possède pas de constante de normalisation finie $Z(\hat{y}) = \sum_{y \in \{\pm 1\}} e^{-\phi(y,\hat{y})}$ indépendante de la sortie $\hat{y}$ du modèle.

<!--en:01416f6e-->
::: {.slide title="Bruit gaussien face au bruit de Laplace en présence de valeurs aberrantes"}

<!--en:8e715395-->
[Robustesse et comportement des queues]{.kicker}

<!--en:a63edbfa-->
- **Relevés de capteur $\{1, 2, 3, 4, 100\}$ :** supposons que l'on ajuste une constante unique $c$ alors que le cinquième relevé est une valeur aberrante corrompue.

<!--en:fa00789e-->
- **NLL gaussienne (quadratique) :** minimiser $\frac{1}{2}\sum_i (y_i - c)^2$ impose $\sum_i (c - y_i) = 0$, tirant l'estimation jusqu'à la **moyenne empirique** $c = 22$ parce que le gradient croît linéairement avec le résidu.

<!--en:dbc12220-->
- **NLL de Laplace (affine par morceaux) :** minimiser $\sum_i \lvert y_i - c\rvert$ attribue à chaque point une pente unité $\pm 1$ quelle que soit sa distance, ancrant l'estimation à la **médiane empirique** $c = 3$.

<!--en:95f926bf-->
::: {.slide title="La fonction de score est d'espérance nulle"}

<!--en:1bcd4dc3-->
[Optimalité du premier ordre]{.kicker}

<!--en:95b15fd5-->
- **Optimalité du premier ordre :** le MLE $\hat{\boldsymbol{\theta}}$ résout $\sum_{i=1}^n s(x_i; \hat{\boldsymbol{\theta}}) = \mathbf{0}$.

<!--en:764abaa9-->
- **Pourquoi le score moyen s'annule en $\boldsymbol{\theta}^\star$ :** grâce à $\nabla_{\boldsymbol{\theta}} p = p\,\nabla_{\boldsymbol{\theta}} \log p$, dériver $\int p(x \mid \boldsymbol{\theta})\,dx = 1$ sous le signe somme donne $\mathbb{E}_{\boldsymbol{\theta}}[s(x; \boldsymbol{\theta})] = \nabla_{\boldsymbol{\theta}} 1 = \mathbf{0}$.

<!--en:7cbc2e5d-->
::: {.slide title="Information de Fisher et identité de courbure"}

<!--en:5dac73e9-->
[Géométrie du second ordre]{.kicker}

<!--en:e49f0bf3-->
- **L'identité d'information :** dériver une seconde fois $\int s(x;\boldsymbol{\theta})p(x\mid\boldsymbol{\theta})\,dx = \mathbf{0}$ par la règle du produit établit $\mathbb{E}[\nabla^2 \log p] + \mathbb{E}[s\,s^\top] = \mathbf{0}$.

<!--en:35dbd72d-->
- **Dualité :** l'information de Fisher est simultanément égale à la **variance du gradient par exemple** et à la **courbure espérée (hessienne) de la NLL**.

<!--en:ec050c55-->
::: {.slide title="Information de Fisher pour trois modèles"}

<!--en:2988cf19-->
[Matrices de Fisher concrètes]{.kicker}

<!--en:493ea609-->
- **Pièce de Bernoulli :** $s(x;\theta) = \frac{x}{\theta} - \frac{1-x}{1-\theta}$ et $-s'(x;\theta) = \frac{x}{\theta^2} + \frac{1-x}{(1-\theta)^2}$, de sorte que passer à l'espérance avec $\mathbb{E}[x] = \theta$ donne :
  $$I(\theta) = \frac{1}{\theta(1-\theta)}$$

<!--en:22f3b576-->
- **Loi gaussienne $\mathcal{N}(\mu, \sigma^2)$ :** $I(\mu, \sigma) = \operatorname{diag}\bigl(\frac{1}{\sigma^2},\, \frac{2}{\sigma^2}\bigr)$, si bien que la NLL s'incurve deux fois plus fortement suivant $\sigma$ que suivant $\mu$.

<!--en:5bef0488-->
- **Paramètre de position de Cauchy :** pour $p(x\mid\theta) = \frac{1}{\pi(1+(x-\theta)^2)}$, poser $x-\theta = \tan\varphi$ donne $s = \sin 2\varphi$ et $I(\theta) = \mathbb{E}[\sin^2 2\varphi] = \frac{1}{2}$.

<!--en:e7a80930-->
::: {.slide title="Vérifier l'identité d'information par différentiation automatique"}

<!--en:641f1d8b-->
[Différentiation automatique]{.kicker}

<!--en:fa75d2ec-->
Lorsque l'intégration analytique est fastidieuse, la différentiation automatique par exemple du score et de sa dérivée évalue directement les deux formes de l'information de Fisher sur $10{,}000$ tirages de Cauchy en $\theta^\star = 0$ :

<!--en:baef6490-->
Bien que la loi de Cauchy possède des queues si lourdes que sa moyenne et sa variance n'existent pas, son score $s(x;\theta) = \frac{2(x-\theta)}{1+(x-\theta)^2}$ reste borné dans $[-1, 1]$, ce qui confère une information de Fisher finie $I = 0.5$ et pondère automatiquement à la baisse les valeurs aberrantes extrêmes.

<!--en:f1768641-->
::: {.slide title="Lire les barres d'erreur sur la courbure de la NLL"}

<!--en:1b605a05-->
[Incertitude en pratique]{.kicker}

<!--en:7d5641f9-->
- **Règle de la courbure observée :** en $\hat{\theta} = 9/13$, $\ell''(\hat{\theta}) = 61.0 \implies \widehat{\mathrm{se}} = 1/\sqrt{61.0} = 0.128$.

<!--en:c9bd95c6-->
- **La pièce équilibrée n'est pas exclue :** l'intervalle de confiance à $95\%$ $[0.44, 0.94]$ contient $\theta = 0.5$ ; réduire la demi-largeur à $\pm 0.05$ exige $n \approx 330$ lancers.

<!--en:0de79a1e-->
::: {.slide title="Convergence de l'estimateur du maximum de vraisemblance"}

<!--en:82b1d939-->
[Convergence à grand échantillon]{.kicker}

<!--en:50bedfea-->
Avant d'analyser les fluctuations autour de $\boldsymbol{\theta}^\star$, il faut s'assurer que $\hat{\boldsymbol{\theta}}_n \xrightarrow{P} \boldsymbol{\theta}^\star$ lorsque $n \to \infty$. D'après la loi des grands nombres, la NLL moyenne empirique converge vers l'entropie croisée en population :

<!--en:5c798d68-->
- **Quatre conditions de convergence :** (1) données i.i.d. issues de $p_{\boldsymbol{\theta}^\star}$, (2) **identifiabilité** ($p_{\boldsymbol{\theta}} = p_{\boldsymbol{\theta}^\star} \implies \boldsymbol{\theta} = \boldsymbol{\theta}^\star$), (3) un minimum en population bien séparé et (4) **convergence uniforme** de $\frac{1}{n}\ell(\boldsymbol{\theta})$ par rapport à $\boldsymbol{\theta}$.

<!--en:c2688de7-->
- **Pourquoi la convergence simple ne suffit pas :** la loi des grands nombres s'applique en chaque $\boldsymbol{\theta}$ fixé, mais garantir que le *minimiseur* de la courbe aléatoire converge vers le minimiseur de la courbe limite exige la convergence uniforme.

<!--en:5d79dd2f-->
- **Non-identifiabilité dans les réseaux profonds :** permuter des unités cachées ou rééchelonner des couches ReLU modifie $\boldsymbol{\theta}$ sans changer la distribution prédictive $p_{\boldsymbol{\theta}}(y \mid \mathbf{x})$.

<!--en:05a3ec98-->
::: {.slide title="Normalité asymptotique du MLE"}

<!--en:817b730c-->
[Le calcul en trois étapes]{.kicker}

<!--en:70781d40-->
- **1. Linéarisation du score en $\boldsymbol{\theta}^\star$ :** $0 = S_n(\hat{\theta}) \approx S_n(\theta^\star) + S_n'(\theta^\star)(\hat{\theta} - \theta^\star)$.

<!--en:b26529b7-->
- **2. TCL sur LGN :** par le théorème central limite, $S_n(\theta^\star)/\sqrt{n} \xrightarrow{d} \mathcal{N}(0, I(\theta^\star))$ ; par la loi des grands nombres, $-S_n'(\theta^\star)/n \xrightarrow{P} I(\theta^\star)$, ce qui donne une variance $I / I^2 = 1/I$.

<!--en:e22043fe-->
::: {.slide title="Méthode du score de Fisher sur le modèle de position de Cauchy"}

<!--en:63718f6d-->
[Vérification empirique]{.kicker}

<!--en:031c5195-->
- **Pourquoi la méthode de Newton ordinaire échoue sur Cauchy :** loin du minimum, la dérivée seconde observée de Cauchy $\frac{2(1-u^2)}{(1+u^2)^2}$ devient strictement négative dès que $\lvert u\rvert > 1$, envoyant les pas de Newton vers le haut de la pente.

<!--en:ad5f0517-->
- **Méthode du score de Fisher :** remplacer la courbure observée par la courbure espérée $nI = n/2 > 0$ fournit la mise à jour stable $\theta \leftarrow \theta + \frac{2}{n}S_n(\theta)$.

<!--en:42dc726c-->
- **Accord étroit dès $n = 100$ :** sur $4{,}000$ jeux de données, l'histogramme de $\sqrt{n}(\hat{\theta} - \theta^\star)$ épouse $\mathcal{N}(0, 1/I) = \mathcal{N}(0, 2)$ ($\mathrm{sd} \approx 1.40$ à $1.47$ selon les exécutions, contre la limite $\sqrt{2} \approx 1.41$).

<!--en:a07ce1bd-->
::: {.slide title="Borne inférieure de Cramér-Rao et efficacité"}

<!--en:f9549d60-->
[Optimalité du MLE]{.kicker}

<!--en:f1aa0b99-->
Un estimateur sans biais ($\mathbb{E}_\theta[\tilde{\theta}] = \theta$ pour tout $\theta$) peut-il atteindre une variance strictement inférieure à $\frac{1}{nI(\theta)}$ ? En dérivant $\int \tilde{\theta}(X)\,P(X \mid \theta)\,dX = \theta$ sous le signe intégral avec $\partial_\theta P = P\,S_n$, on obtient :

<!--en:62f80413-->
Élever les deux membres au carré établit la **borne de Cramér-Rao** $\operatorname{Var}(\tilde{\theta}) \ge \frac{1}{nI(\theta)}$, prouvant que le MLE est **asymptotiquement efficace**. La comparaison de trois estimateurs de position de Cauchy sur les $4{,}000$ jeux de données confirme l'écart :

<!--en:6cd224c6-->
::: {.slide title="Quand la théorie classique du MLE tombe en défaut"}

<!--en:9424be2e-->
[Écueils statistiques et mauvaise spécification]{.kicker}

<!--en:f9943472-->
Chacune des conditions de régularité sous-jacentes à la normalité asymptotique et à la borne de Cramér-Rao peut tomber en défaut en pratique :

<!--en:4efaa4d9-->
- **Biais à échantillon fini et frontières :** le MLE de la variance gaussienne divise par $n$ ($\mathbb{E}[\hat{\sigma}^2] = \frac{n-1}{n}\sigma^2$) ; sur des données linéairement séparables en régression logistique ou des lancers $\mathrm{HHH}$, la borne inférieure de la NLL se situe en $\pm\infty$ ou sur la frontière.

<!--en:adc36530-->
- **Support dépendant du paramètre :** pour $\mathrm{Uniform}(0, \theta)$, $\hat{\theta} = \max_i x_i$ converge à la vitesse $1/n$ au lieu de $1/\sqrt{n}$, et $\frac{n+1}{n}\hat{\theta}$ atteint une variance en $O(1/n^2)$, battant la formule formelle de Cramér-Rao parce que la dérivation sous le signe intégral échoue à la frontière mobile $x = \theta$.

<!--en:8a4aa2f4-->
- **Matrice de Fisher singulière dans les réseaux ReLU :** le rééchelonnement $(a_j, w_j) \mapsto (c a_j, w_j/c)$ laisse $a_j \mathrm{ReLU}(w_j x)$ invariant, créant des valeurs propres nulles dans $I(\boldsymbol{\theta})$ si bien que $I(\boldsymbol{\theta})^{-1}$ n'existe pas.

<!--en:eb28f169-->
- **Mauvaise spécification et covariance sandwich :** lorsque la vraie loi des données vérifie $p_\star \notin \{p_{\boldsymbol{\theta}}\}$, le MLE converge vers la projection de KL $\boldsymbol{\theta}^\dagger$, mais la variance du score $\mathbf{B} = \mathbb{E}[s\,s^\top]$ n'égale plus la courbure espérée $\mathbf{A} = -\mathbb{E}[\nabla^2 \log p]$, ce qui conduit à la **covariance sandwich de Huber-White** $\sqrt{n}(\hat{\boldsymbol{\theta}} - \boldsymbol{\theta}^\dagger) \xrightarrow{d} \mathcal{N}(\mathbf{0}, \mathbf{A}^{-1}\mathbf{B}\mathbf{A}^{-1})$.

<!--en:411ad2b6-->
::: {.slide title="Pathologie à petit échantillon et estimation MAP"}

<!--en:ce677c5b-->
[Les lois a priori comme régularisateurs]{.kicker}

<!--en:25920106-->
- **Effondrement du MLE en présence d'effectifs nuls :** sur $3$ faces ($\mathrm{HHH}$), $\hat{\theta}_{\mathrm{MLE}} = 3/3 = 1$, ce qui attribue une NLL infinie ($-\log 0 = \infty$) au premier pile ultérieur.

<!--en:772c6878-->
- **Régularisation MAP :** une loi a priori $\mathrm{Beta}(2,2)$ ajoute $1$ face virtuelle et $1$ pile virtuel, ramenant $\hat{\theta}_{\mathrm{MAP}}$ à $4/5 = 0.80$ ($1.61$ nat lors d'un pile futur).

<!--en:d94b19cb-->
::: {.slide title="Les lois a priori gaussienne et de Laplace produisent les pénalités L2 et L1"}

<!--en:0be53040-->
[Décroissance des poids et parcimonie]{.kicker}

<!--en:083e7f88-->
- **Loi a priori gaussienne $\to$ décroissance des poids $L_2$ :** une loi a priori isotrope $\theta_j \sim \mathcal{N}(0, \tau^2)$ ajoute $-\log p(\boldsymbol{\theta}) = \frac{1}{2\tau^2}\|\boldsymbol{\theta}\|_2^2 + \mathrm{const}$. Combinée à un bruit cible gaussien $\mathcal{N}(\hat{y}_i, \sigma^2)$ et multipliée par $\sigma^2 / n$ :
  $$\frac{1}{n}\sum_{i=1}^n \frac{1}{2}(y_i - \hat{y}_i)^2 + \frac{\lambda}{2}\|\boldsymbol{\theta}\|_2^2, \quad \lambda = \frac{\sigma^2}{n\tau^2}$$

<!--en:3fd7ff2f-->
- **Loi a priori de Laplace $\to$ parcimonie $L_1$ :** $p(\boldsymbol{\theta}) \propto e^{-\|\boldsymbol{\theta}\|_1 / s}$ ajoute $\frac{1}{s}\|\boldsymbol{\theta}\|_1$, dont le point anguleux en $0$ ramène les petits poids exactement à zéro.

<!--en:ed0b06e8-->
- **Effacement asymptotique :** lorsque $n \to \infty$ ou $\tau \to \infty$, $\lambda \to 0$ et l'estimateur MAP reconverge vers le MLE.

<!--en:d960c3de-->
::: {.slide title="Lois a priori bêta, pseudo-comptages et reparamétrisation"}

<!--en:3f4ee11a-->
[Lois a priori conjuguées et équivariance]{.kicker}

<!--en:d4ff8d2c-->
Multiplier la vraisemblance de la pièce $\theta^{n_H}(1-\theta)^{n_T}$ par une loi a priori conjuguée $\mathrm{Beta}(a,b)$ $\propto \theta^{a-1}(1-\theta)^{b-1}$ donne la loi a posteriori $\mathrm{Beta}(n_H + a,\, n_T + b)$ $\propto \theta^{n_H+a-1}(1-\theta)^{n_T+b-1}$ :

<!--en:4ea2cc29-->
- **Le lissage par ajout de un est une moyenne a posteriori :** sous la loi a priori uniforme $\mathrm{Beta}(1,1)$, la moyenne a posteriori est la règle de succession de Laplace $\frac{n_H+1}{n+2}$, tandis que l'estimation MAP sous loi a priori uniforme se réduit au MLE brut $\frac{n_H}{n}$ (il faut $\mathrm{Beta}(2,2)$ pour obtenir $\frac{n_H+1}{n+2}$).

<!--en:51a8ff31-->
- **Le MAP n'est pas invariant par reparamétrisation :** lors d'un changement de variable $\eta = g(\theta)$, la densité a posteriori acquiert le facteur jacobien $\lvert d\theta / d\eta\rvert$. Une loi a priori uniforme $\mathrm{Beta}(1,1)$ en $\theta$ devient la densité logistique $e^{-\eta}/(1+e^{-\eta})^2$ en log-cote $\eta = \log\frac{\theta}{1-\theta}$, déplaçant l'estimation MAP associée à $9/13$ vers $10/15 = 2/3$.

<!--en:422904c8-->
- **Le MLE est équivariant :** comme la vraisemblance ne comporte aucun facteur jacobien, le MLE de $g(\theta)$ est toujours $g(\hat{\theta}_{\mathrm{MLE}})$.

<!--en:219d94cd-->
::: {.slide title="Vérification des acquis : maximum de vraisemblance, Fisher et MAP"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:a02997fc-->
1. **Taille d'échantillon à partir de la courbure de Fisher :** une pièce donne $9$ faces en $13$ lancers ($\hat{\theta} \approx 0.69$). Combien de lancers faut-il pour réduire l'intervalle de confiance à $95\%$ $\hat{\theta} \pm 1.96/\sqrt{nI(\hat{\theta})}$ à une demi-largeur de $\pm 0.05$ ?

<!--en:4bfd5378-->
2. **Trois estimateurs après $\mathrm{HHH}$ :** pour $3$ faces en $3$ lancers, quels sont le MLE, l'estimation MAP sous $\mathrm{Beta}(2,2)$ et la moyenne a posteriori sous $\mathrm{Beta}(1,1)$ ?

<!--en:8cc4f300-->
3. **Information de Fisher sous mauvaise spécification :** on ajuste un modèle de Poisson ($\operatorname{Var}(X) = \lambda$) à des comptages surdispersés de vraie moyenne $m = 4$ et de variance $m + m^2/\alpha = 12$ ($\alpha = 2$). De quel facteur $(nI)^{-1}$ sous-estime-t-il $\operatorname{Var}(\hat{\lambda}_{\mathrm{MLE}})$ ?

<!--en:557b98b6-->
**Réponses :**

<!--en:a0a2d9b2-->
1. Poser $1.96\sqrt{0.69(0.31)/n} = 0.05$ donne $n = \frac{1.96^2 \cdot 0.2139}{0.05^2} \approx 329$ lancers, soit environ $25\times$ plus de données pour réduire la barre d'erreur d'un facteur $5\times$.

<!--en:e6e2f15a-->
2. $\hat{\theta}_{\mathrm{MLE}} = 1$ ; $\hat{\theta}_{\mathrm{MAP}} = \frac{3+2-1}{3+2+2-2} = \frac{4}{5}$ ; et $\mathbb{E}[\theta \mid X] = \frac{3+1}{3+1+1} = \frac{4}{5}$ (règle de succession de Laplace).

<!--en:d96ad901-->
3. Le MLE de Poisson est $\bar{X}$, de variance réelle $12/n$, tandis que l'information de Fisher de Poisson $I = 1/\lambda$ prédit $4/n$, sous-estimant ainsi la variance réelle d'un facteur $1 + m/\alpha = 3$ (corrigé par la variance sandwich $B/A^2$).

<!--en:1d771dd2-->
::: {.slide title="Résumé : maximum de vraisemblance, Fisher et MAP"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:f932efc8-->
| Concept | Forme mathématique | Rôle en statistique et en apprentissage profond |

<!--en:a9205731-->
| **Log-vraisemblance négative** | $\ell(\boldsymbol{\theta}) = -\sum_{i=1}^n \log p(x_i \mid \boldsymbol{\theta})$ | Évite le soupassement ; transforme les produits en pertes additives sur mini-lots |

<!--en:9993fdb3-->
| **Décomposition entropie–KL** | $\frac{1}{n}\ell(\boldsymbol{\theta}) = H(\hat{p}_{\mathrm{data}}) + D_{\mathrm{KL}}(\hat{p}_{\mathrm{data}} \,\|\, p_{\boldsymbol{\theta}})$ | Le MLE minimise la divergence de KL directe au-dessus du plancher d'entropie des données |

<!--en:94f674c7-->
| **Bruit $\to$ perte d'entraînement** | $\mathcal{N}(\hat{y}, \sigma^2) \to \mathrm{MSE}$ ; $\mathrm{Laplace}(\hat{y}, s) \to \mathrm{MAE}$ | Le choix de la fonction de perte encode une hypothèse sur les queues des résidus cibles |

<!--en:700ebf4b-->
| **Score et information de Fisher** | $I(\boldsymbol{\theta}) = \operatorname{Var}[s] = -\mathbb{E}[\nabla^2 \log p(x \mid \boldsymbol{\theta})]$ | Relie les fluctuations du gradient à la courbure espérée de la cuvette de perte |

<!--en:dc4aaa96-->
| **Normalité asymptotique et borne de Cramér-Rao** | $\sqrt{n}(\hat{\boldsymbol{\theta}} - \boldsymbol{\theta}^\star) \xrightarrow{d} \mathcal{N}\bigl(\mathbf{0}, I(\boldsymbol{\theta}^\star)^{-1}\bigr)$ | Le MLE atteint la borne inférieure de variance de Cramér-Rao lorsque $n \to \infty$ |

<!--en:21953d12-->
| **Estimation MAP** | $\operatorname{argmin}_{\boldsymbol{\theta}} [\ell(\boldsymbol{\theta}) - \log p(\boldsymbol{\theta})]$ | Une loi a priori gaussienne donne la décroissance des poids $L_2$ ($\lambda = \frac{\sigma^2}{n\tau^2}$) ; une loi bêta ajoute des pseudo-comptages |
