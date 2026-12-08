<!--en:7902ddfd-->
# Lectures complémentaires

<!--en:02430e52-->
Cette section ouvre des pistes au-delà du chapitre, et tous les sujets abordés
ne revêtent pas la même urgence. Cinq d'entre eux touchent directement à
l'entraînement des réseaux de neurones, raison pour laquelle nous les plaçons
en tête de leurs rubriques respectives : le bord de stabilité, le moyennage des
itérés, l'interpolation, la matrice de Fisher et les méthodes de point selle.
Les autres thèmes relèvent de l'optimisation classique et de l'analyse
numérique, suivis d'ouvrages généraux, de cours et d'articles de synthèse ; la
:numref:`sec_optimization-further-reading` passe quant à elle en revue le
versant pratique de l'entraînement. Aucune autre partie du livre ne dépend de
cette section : libre à vous de la parcourir à la carte.

<!--en:7edc1d9b-->
## Méthodes de gradient

<!--en:192ccab0-->
### Autostabilisation au bord de stabilité

<!--en:15ea91fa-->
Lorsque vous entraînez un réseau de neurones par descente de gradient sur lot
complet, un phénomène surprenant se produit : l'acuité de la perte (plus grande
valeur propre de sa hessienne) grimpe jusqu'au seuil de stabilité $2/\eta$,
puis oscille juste autour de cette valeur au lieu de diverger
:cite:`Cohen.Kaur.Li.ea.2021`. Le modèle quadratique de la
:numref:`subsec_mdl-edge-of-stability` explique la première moitié de ce
comportement en montrant pourquoi le mode propre dominant s'amplifie dès que
l'acuité franchit $2/\eta$, mais un modèle purement quadratique prédit une
divergence non bornée et ne saurait expliquer ce qui ramène l'acuité vers le
bas. :citet:`Damian.Nichani.Lee.2023` résolvent cette énigme en conservant un
terme supplémentaire dans le développement de Taylor : le terme cubique suivant
le vecteur propre dominant. Dès que des oscillations se développent le long de
cette direction, ce couplage cubique pousse l'itéré dans le sens opposé au
gradient de l'acuité elle-même. Cela fait redescendre l'acuité sous $2/\eta$,
permettant à l'oscillation de s'amortir jusqu'à ce que le cycle recommence. En
l'absence de ce terme cubique, l'oscillation croîtrait indéfiniment.

<!--en:949ee687-->
### Polynômes optimaux et gradient conjugué

<!--en:17086891-->
Considérons la minimisation d'une forme quadratique
$f = \tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ dont les valeurs propres
appartiennent à $[\mu, L]$ et dont le minimiseur est $\mathbf{0}$. Toute
méthode du premier ordre dont le $k$-ième pas demeure dans le sous-espace
engendré par les gradients observés jusque-là produit un itéré de la forme
$\mathbf{x}_k = p_k(\mathbf{A})\mathbf{x}_0$, où $p_k$ est un polynôme de degré
au plus $k$ vérifiant $p_k(0) = 1$. Sous cet angle, concevoir une méthode de
gradient rapide sur les formes quadratiques revient à choisir un polynôme aussi
petit que possible sur tout l'intervalle $[\mu, L]$. Le polynôme qui minimise
le maximum sur l'intervalle entier est un polynôme de Tchebychev rééchelonné,
dont l'amplitude maximale vaut $2\rho^k/(1 + \rho^{2k}) \approx 2\rho^k$, avec
exactement le même facteur de contraction
$\rho = (\sqrt\kappa - 1)/(\sqrt\kappa + 1)$ que celui obtenu pour la méthode
de la boule lourde (:numref:`subsec_mdl-momentum-acceleration`). Lorsque la
dimension $d$ est grande devant $k$, les valeurs propres peuvent balayer tout
l'intervalle, de sorte qu'aucune méthode de cette famille ne peut battre cette
vitesse dans le pire des cas. En pratique, la méthode du gradient conjugué fait
encore mieux : à chaque étape, elle détermine automatiquement le polynôme qui
minimise $f$ pour la matrice $\mathbf{A}$ et le point initial $\mathbf{x}_0$
*effectifs*, sans jamais avoir besoin de connaître $\mu$ ni $L$, et en
arithmétique exacte elle se termine en au plus $d$ pas.
:citet:`Nocedal.Wright.2006` (chap. 5) établissent aussi bien la méthode
standard que sa variante préconditionnée.

<!--en:35b51398-->
### Vitesses certifiées par programmation semi-définie

<!--en:085b6ec1-->
Établir à la main des vitesses de convergence optimales est notoirement
délicat. Notre démonstration manuelle de la
:numref:`subsec_mdl-convergence-rates` fournissait un facteur de contraction
par pas de $1 - \mu/L$, alors que la section citait le facteur exact
$(1 - \mu/L)^2$, qui divise par deux le nombre d'itérations requis. Cette borne
plus fine provient d'une technique appelée *estimation de performance*. Au lieu
de chercher à la main une identité algébrique astucieuse,
:citet:`Drori.Teboulle.2014` formulent la performance dans le pire des cas d'un
algorithme sur l'ensemble des fonctions convexes $L$-lisses comme un problème
d'optimisation portant sur la matrice de Gram (table de tous les produits
scalaires mutuels) de ses itérés et de ses gradients. Majorer ce problème
conduit à un petit programme semi-défini dont la solution duale livre
littéralement une démonstration vérifiable à la main. :citet:`Taylor.Hendrickx.Glineur.2018` obtiennent précisément ainsi le facteur au carré.
Adoptant le point de vue de l'automatique,
:citet:`Lessard.Recht.Packard.2016` interprètent le gradient comme une
non-linéarité inconnue insérée dans un système dynamique linéaire contraint
uniquement par $\mu$ et $L$, certifiant les taux de convergence au moyen d'un
programme semi-défini de taille fixe, indépendant du nombre de pas. Fait
remarquable, le même dispositif met aussi au jour des contre-exemples : c'est
par ce biais qu'ils ont découvert la fonction sur laquelle la méthode de la
boule lourde ne converge pas (:numref:`subsec_mdl-momentum-acceleration`).

<!--en:eaaf3ff2-->
## Méthodes stochastiques et adaptatives

<!--en:3b625f59-->
### Moyennage à pas constant

<!--en:34a54772-->
Comme nous l'avons vu à la :numref:`subsec_mdl-stochastic-gradients`, la SGD à
pas constant se stabilise sur un plancher de bruit proportionnel au pas
d'apprentissage $\eta$. Réduire $\eta$ au fil du temps supprime ce plancher,
mais ralentit aussi la progression tardive et rend la décroissance du pas
délicate à régler. Moyenner les itérés offre une issue plus nette : les itérés
individuels continuent d'osciller autour du minimum, tandis que leur moyenne
empirique annule le bruit centré. :citet:`Polyak.Juditsky.1992` montrent que le
moyennage d'itérés obtenus avec des pas décroissant plus lentement que $1/k$
atteint la covariance asymptotiquement optimale. Pour les moindres carrés,
:citet:`Bach.Moulines.2013` vont plus loin en montrant qu'un pas *constant*
suffit déjà : l'itéré moyenné atteint une erreur d'ordre $1/n$ après $n$
exemples, même sans forte convexité.

<!--en:d7549745-->
### Interpolation

<!--en:1535d3a4-->
L'optimisation stochastique classique suppose qu'à l'optimum, les différents
exemples d'entraînement tirent les paramètres dans des directions opposées,
créant un plancher de bruit irréductible. Les réseaux de neurones modernes
surparamétrés fonctionnent souvent dans un tout autre régime : lorsqu'un modèle
ajuste exactement chaque exemple d'entraînement, tous les gradients individuels
s'annulent simultanément au minimiseur. Le plancher de bruit disparaît alors,
et sur une perte fortement convexe la SGD à pas constant converge linéairement
sans aucune réduction de variance (:numref:`sec_mdl-variance-reduction`).
:citet:`Ma.Bassily.Belkin.2018` analysent ce régime d'interpolation pour les
moindres carrés et mettent en évidence la taille du lot critique au-delà
de laquelle agrandir les mini-lots cesse d'accélérer l'entraînement ; fait
remarquable, ce seuil est gouverné par le rapport entre courbure individuelle
et courbure sur lot complet plutôt que par le bruit de gradient. Sous une
*condition de croissance forte* apparentée, dans laquelle la variance du
gradient décroît proportionnellement au carré de la norme du gradient complet,
la SGD peut même être accélérée jusqu'à retrouver les vitesses des méthodes à
momentum :cite:`Vaswani.Bach.Schmidt.2019`.

<!--en:dda69add-->
### Matrices de Fisher et de Gauss-Newton

<!--en:a1e581a9-->
Les approximations du second ordre telles que K-FAC
(:numref:`subsec_mdl-preconditioning-ladder`) visent à approcher la matrice
d'information de Fisher
$\mathbf{F} = \mathbb{E}[\nabla\log p\,\nabla\log p^\top]$, où l'espérance tire
les étiquettes selon la propre loi prédictive du modèle
:cite:`Amari.1998,Martens.Grosse.2015`. Pour les fonctions de perte usuelles
comme l'entropie croisée avec softmax et l'erreur quadratique, $\mathbf{F}$
coïncide avec la matrice de Gauss-Newton
$\mathbf{J}^\top\mathbf{H}_{\mathrm{out}}\mathbf{J}$, où
$\mathbf{H}_{\mathrm{out}}$ désigne la hessienne de la perte par rapport à la
sortie du réseau. Plus généralement, cette identité a lieu chaque fois que la
sortie du réseau paramètre le paramètre naturel d'une vraisemblance de la
famille exponentielle (:numref:`sec_mdl-exponential-family`). Un écueil fréquent
en pratique consiste à lui substituer la matrice de Fisher *empirique*, qui
moyenne ce même produit dyadique sur les étiquettes réelles du jeu de données
au lieu d'échantillonner selon le modèle. Bien que moins coûteuse à calculer et
souvent baptisée « Fisher » dans les bibliothèques logicielles, elle ne
coïncide en général ni avec la véritable matrice de Fisher ni avec la matrice
de Gauss-Newton :cite:`Martens.2020`.

<!--en:afea960d-->
### Descente miroir

<!--en:e4c6580f-->
Dans l'interprétation métrique d'AdaGrad (:numref:`subsec_mdl-per-coordinate`),
la longueur des pas est mesurée dans une norme euclidienne quadratique. Cette
géométrie convient aux espaces sans contrainte comme $\mathbb{R}^d$, où toutes
les directions se ressemblent, mais se révèle maladroite sur le simplexe des
probabilités, où les coordonnées doivent rester positives ou nulles et de somme
égale à un, et où des mises à jour multiplicatives sont bien plus naturelles.
La descente miroir adapte la géométrie de la descente de gradient en remplaçant
la distance quadratique $\tfrac12\|\mathbf{x} - \mathbf{y}\|^2$ dans la
formulation proximale du pas de gradient par une divergence de Bregman
$D_\phi(\mathbf{x}, \mathbf{y}) = \phi(\mathbf{x}) - \phi(\mathbf{y}) - \nabla\phi(\mathbf{y})^\top(\mathbf{x} - \mathbf{y})$
:cite:`Nemirovski.Yudin.1983,Beck.Teboulle.2003`. Choisir pour $\phi$
l'opposée de l'entropie transforme la mise à jour en la règle du gradient
exponentié $x_i \leftarrow x_i e^{-\eta g_i} / \sum_j x_j e^{-\eta g_j}$.
Lorsque les gradients sont bornés coordonnée par coordonnée, ce choix améliore
le regret défini à la :numref:`subsec_mdl-per-coordinate` sur le simplexe de
dimension $d$, faisant passer la dépendance en $\sqrt{d}$ de la descente de
gradient projetée à un facteur bien plus doux en $\sqrt{\log d}$.

<!--en:6cf784ca-->
## Contraintes et dualité

<!--en:ee84a291-->
### Méthodes de point selle

<!--en:4952e533-->
Les points selles rencontrés en dualité lagrangienne
(:numref:`subsec_mdl-strong-duality`) apparaissent aussi directement comme
équilibres de jeux à deux joueurs, notamment dans l'entraînement des GAN
(:numref:`sec_basic_gan`). Malheureusement, la stratégie naïve combinant
simultanément une descente de gradient pour l'un des joueurs et une montée de
gradient pour l'autre se comporte mal : sur le simple jeu bilinéaire $xy$, elle
s'éloigne du point selle en spirale pour tout pas strictement positif (exercice
:exref:`ex_mdl-lagrangian-duality-descent-ascent`). La méthode de
l'extragradient brise cette spirale en regardant un pas en avant : elle
effectue un pas d'essai, évalue le gradient en ce point anticipé, puis applique
ce gradient à partir de l'itéré initial. Sur les problèmes convexes-concaves à
gradients lipschitziens, la moyenne de ses itérés converge à la vitesse
$O(1/k)$ :cite:`Nemirovski.2004`. Les méthodes optimistes produisent un effet
stabilisateur analogue pour un coût en gradients divisé par deux en réutilisant
le gradient du pas précédent comme approximation économique du gradient
d'essai, une idée appliquée avec succès par
:citet:`Daskalakis.Ilyas.Syrgkanis.ea.2018` pour stabiliser l'entraînement des
GAN.

<!--en:abb5d03e-->
### Classes de problèmes et méthodes de points intérieurs

<!--en:f31a59a4-->
Les problèmes duaux résolus à la main à la :numref:`subsec_mdl-worked-duals`
sont des programmes quadratiques, qui s'inscrivent dans une hiérarchie
classique emboîtée de classes d'optimisation convexe : programmes linéaires,
programmes quadratiques, programmes du cône du second ordre et programmes
semi-définis. Les méthodes modernes de points intérieurs résolvent toutes ces
classes avec une haute exactitude en temps polynomial. Plutôt que de traiter
directement les inégalités $g_i(\mathbf{x}) \le 0$, elles ajoutent à l'objectif
une barrière logarithmique lisse $-\tfrac1s\sum_i \log(-g_i(\mathbf{x}))$
et suivent les minimiseurs sans contrainte à mesure que $s$ croît, décrivant
ainsi le *chemin central* jusqu'à la frontière. En chaque point de ce chemin,
les quantités $-1/(s\,g_i(\mathbf{x}))$ forment automatiquement des
multiplicateurs duaux réalisables qui certifient un écart de dualité égal à
$m/s$ pour $m$ contraintes. On obtient de la sorte une version automatisée des
certificats d'optimalité construits à la main à la
:numref:`sec_mdl-lagrangian-duality` :cite:`Boyd.Vandenberghe.2004,Nesterov.2018`.

<!--en:26a2b22f-->
### Éclatement d'opérateurs et ADMM

<!--en:e35817f6-->
Les pas de gradient proximal de la :numref:`subsec_mdl-proximal-operators`
traitent la somme d'une perte lisse et d'une unique pénalité non lisse simple.
De nombreux problèmes structurés revêtent plutôt la forme composée
$\min_{\mathbf{x}} f(\mathbf{x}) + h(\mathbf{A}\mathbf{x})$, où les deux termes
sont convexes et éventuellement non lisses ; son dual de Fenchel s'écrit
$\max_{\mathbf{y}} -f^*(-\mathbf{A}^\top\mathbf{y}) - h^*(\mathbf{y})$
:cite:`Rockafellar.1970`. Pour découpler les deux termes afin de les traiter
séparément, nous introduisons une variable auxiliaire
$\mathbf{z} = \mathbf{A}\mathbf{x}$ et ajoutons au lagrangien une pénalité
quadratique $\tfrac{\tau}{2}\|\mathbf{A}\mathbf{x} - \mathbf{z}\|^2$. Minimiser
alternativement par rapport à $\mathbf{x}$, puis par rapport à $\mathbf{z}$ (ce
qui se ramène à un pas proximal sur $h$), avant d'effectuer un pas de montée
duale sur $\mathbf{y}$ conduit à la méthode des directions alternées des
multiplicateurs (ADMM), qui converge pour tout $\tau > 0$.
:citet:`Boyd.Parikh.Chu.ea.2011` montrent comment cet éclatement répartit
naturellement de vastes problèmes d'optimisation sur plusieurs machines, et
:citet:`Parikh.Boyd.2014` dressent un catalogue commode d'opérateurs proximaux
explicites pour les régularisateurs et contraintes usuels.

<!--en:a5d96aa1-->
### La méthode de Frank-Wolfe

<!--en:023bffd4-->
La descente de gradient projetée impose de projeter sur l'ensemble des
contraintes à chaque itération. Cette opération est immédiate sur un pavé ou
sur une boule $\ell_2$, mais sur une boule pour la norme nucléaire (matrices
dont la somme des valeurs singulières ne dépasse pas un seuil donné) une seule
projection coûte une SVD complète. La méthode de Frank-Wolfe
:cite:`Frank.Wolfe.1956` évite toute projection en minimisant à la place une
approximation linéaire de l'objectif sur l'ensemble des contraintes : elle
calcule
$\mathbf{s}_k = \operatorname{argmin}_{\mathbf{s} \in C} \nabla f(\mathbf{x}_k)^\top\mathbf{s}$
puis forme la combinaison convexe
$\mathbf{x}_{k+1} = (1 - \gamma_k)\mathbf{x}_k + \gamma_k\mathbf{s}_k$ avec le
pas $\gamma_k = 2/(k + 2)$. Sur la boule de la norme nucléaire, ce
sous-problème linéaire ne requiert que le couple de vecteurs singuliers
dominants du gradient, et sur le simplexe des probabilités il se réduit à
repérer l'unique plus petite coordonnée. La méthode converge à la vitesse
$O(LD^2/k)$ sur un ensemble de diamètre $D$ et, en prime, la quantité
$\nabla f(\mathbf{x}_k)^\top(\mathbf{x}_k - \mathbf{s}_k)$ fournit à chaque pas
un majorant de $f(\mathbf{x}_k) - f^\star$ sans aucun calcul supplémentaire
:cite:`Jaggi.2013`.

<!--en:a567f2b2-->
## Virgule flottante

<!--en:ae19a077-->
### Analyse probabiliste des erreurs d'arrondi

<!--en:0c9c491c-->
Les bornes de sommation dans le pire des cas établies à la
:numref:`subsec_mdl-catastrophic-cancellation` croissent linéairement comme
$nu$ lorsqu'on additionne séquentiellement $n$ termes, alors que les erreurs
d'arrondi mesurées en pratique sont généralement bien plus faibles. La raison
en est que l'analyse dans le pire des cas suppose que chaque erreur d'arrondi
pousse dans le même sens défavorable. :citet:`Higham.Mary.2019` modélisent au
contraire les erreurs d'arrondi élémentaires par des variables aléatoires
indépendantes centrées et démontrent des bornes d'ordre $\sqrt{n}\,u$ valables
avec grande probabilité, conformes à la compensation de type marche aléatoire
observée expérimentalement. Tout aussi utilement, leur analyse éclaire les
situations où ce régime optimiste en $\sqrt{n}\,u$ est mis en défaut : dès que
les erreurs d'arrondi sont fortement corrélées, comme dans la somme de $10^7$
exemplaires de $0.1$ étudiée dans cette sous-section, où de longues plages
d'additions s'arrondissent toutes dans le même sens.

<!--en:8f03209a-->
### Facteurs de croissance et raffinement itératif

<!--en:9bbef36c-->
À la :numref:`subsec_mdl-conditioning-revisited`, nous avions souligné que la
factorisation LU avec pivotage partiel est stable au sens rétrograde en pratique. À la
rigueur, son erreur rétrograde est majorée par le produit d'un polynôme de bas
degré en $n$ et de $\rho_n u$, où le *facteur de croissance* $\rho_n$ mesure le
rapport entre le plus grand coefficient intermédiaire apparu lors de
l'élimination et le plus grand coefficient initial de $\mathbf{A}$. Dans le
pire des cas, la célèbre matrice pathologique de Wilkinson pousse $\rho_n$
jusqu'à $2^{n-1}$. Pourtant, pour presque toutes les matrices rencontrées dans
les calculs réels, $\rho_n$ demeure modéré, et lorsqu'une garantie absolue est
requise, la factorisation QR élimine toute croissance exponentielle pour un
coût arithmétique environ double :cite:`Higham.2002,Trefethen.Bau.1997`. Afin
de retrouver une haute exactitude sans payer partout le prix de la double
précision, le raffinement itératif en précision mixte factorise $\mathbf{A}$ à
moindre coût en fp32, évalue le résidu en fp64, puis résout le système de
correction à l'aide des facteurs en basse précision ; le dernier exercice de la
:numref:`sec_mdl-numerical-stability-conditioning` détermine jusqu'à quel
mauvais conditionnement de $\mathbf{A}$ cette boucle élémentaire parvient à
converger avant de stagner. Utiliser plutôt ces facteurs en basse précision
comme préconditionneur au sein de GMRES, solveur itératif pour systèmes
linéaires généraux, étend le raffinement en précision mixte à des matrices
beaucoup plus sévèrement mal conditionnées :cite:`Carson.Higham.2018`.

<!--en:06ac78b6-->
## Ressources générales en optimisation

<!--en:f3e47eb0-->
**Ouvrages**

<!--en:416818bc-->
- [Convex Optimization — Boyd & Vandenberghe](https://web.stanford.edu/~boyd/cvxbook/) : ensembles et fonctions convexes, dualité et méthodes de points intérieurs, avec un [PDF](https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf) gratuit ; ouvrage de référence pour la :numref:`sec_mdl-convexity`, la :numref:`sec_mdl-constrained-optimization-duality` et la :numref:`sec_mdl-lagrangian-duality`.

<!--en:3bf8eea1-->
- [Numerical Optimization — Nocedal & Wright (2nd ed., Springer)](https://doi.org/10.1007/978-0-387-40065-5) : recherche linéaire, régions de confiance, méthodes de quasi-Newton et de gradient conjugué, ainsi qu'optimisation sous contraintes, développés plus en profondeur que dans la :numref:`sec_mdl-gradient-based-optimization`, la :numref:`sec_mdl-curvature-methods` et la :numref:`sec_mdl-constrained-optimization-duality`.

<!--en:520d06d2-->
- [Lectures on Convex Optimization — Nesterov (2nd ed., Springer)](https://doi.org/10.1007/978-3-319-91578-4) : bornes de complexité et méthodes accélérées du premier ordre, contenant les démonstrations générales citées par la :numref:`sec_mdl-gradient-based-optimization` et la :numref:`sec_mdl-convexity`.

<!--en:27dd5000-->
- [Optimization for Data Analysis — Wright & Recht (Cambridge, 2022)](https://www.cambridge.org/core/books/optimization-for-data-analysis/C02C3708905D236AA354D1CE1739A6A2) : méthodes de gradient, accélérées, stochastiques et par coordonnées pour l'analyse de données, en complément des sections allant de la :numref:`sec_mdl-gradient-based-optimization` à la :numref:`sec_mdl-adaptive-stochastic-methods`.

<!--en:59b32a2b-->
- [Accuracy and Stability of Numerical Algorithms — Higham (2nd ed., SIAM)](https://doi.org/10.1137/1.9780898718027) : analyse des erreurs d'arrondi, sommation et conditionnement des systèmes linéaires et des moindres carrés (:numref:`sec_mdl-numerical-stability-conditioning`).

<!--en:83560036-->
- [Mathematics for Machine Learning — Deisenroth, Faisal & Ong](https://mml-book.github.io/) : chapitre autonome en libre accès sur la descente de gradient, l'optimisation sous contraintes et la convexité.

<!--en:b3edb95b-->
**Cours et vidéos de cours**

<!--en:f47090d9-->
- [Stanford EE364a: Convex Optimization I — Boyd](https://web.stanford.edu/class/ee364a/) : diapositives, devoirs et logiciels associés au manuel de Boyd et Vandenberghe, accompagnés des [vidéos du cours de 2023](https://www.youtube.com/playlist?list=PLoROMvodv4rMJqxxviPa4AmDClvcbHi6h) (:numref:`sec_mdl-convexity`, :numref:`sec_mdl-lagrangian-duality`).

<!--en:f78d1b4d-->
- [CMU 10-725: Convex Optimization — Tibshirani](https://www.stat.cmu.edu/~ryantibs/convexopt/) : diapositives et notes de cours orientées apprentissage automatique sur les sous-gradients, les méthodes proximales et stochastiques, la dualité et l'ADMM, accompagnées des [vidéos du cours de l'automne 2016](https://www.youtube.com/playlist?list=PLjbUi5mgii6AVdvImLB9-Hako68p9MpIC) (:numref:`sec_mdl-stochastic-gradient-methods`, :numref:`sec_mdl-constrained-optimization-duality`, :numref:`sec_mdl-lagrangian-duality`).

<!--en:ec1d8b8a-->
**Tutoriels, notes et articles de synthèse**

<!--en:acdfd421-->
- [Why Momentum Really Works — Goh (Distill)](https://distill.pub/2017/momentum/) : figures interactives illustrant le momentum sur les formes quadratiques convexes (:numref:`subsec_mdl-momentum-acceleration`).

<!--en:698eab79-->
- [Optimization Methods for Large-Scale Machine Learning — Bottou, Curtis & Nocedal](https://arxiv.org/abs/1606.04838) : théorie des méthodes de gradient stochastique pour l'apprentissage à grande échelle (:numref:`sec_mdl-stochastic-gradient-methods`).

<!--en:444c6f03-->
- [An overview of gradient descent optimization algorithms — Ruder](https://www.ruder.io/optimizing-gradient-descent/) : panorama comparatif du momentum, de l'accélération de Nesterov, d'AdaGrad, de RMSProp et d'Adam (:numref:`sec_mdl-adaptive-stochastic-methods`).

<!--en:8f9c5162-->
- [What Every Computer Scientist Should Know About Floating-Point Arithmetic — Goldberg](https://doi.org/10.1145/103162.103163) : norme IEEE, arrondis et annulation catastrophique (:numref:`sec_mdl-numerical-stability-conditioning`).

<!--en:1370a5e9-->
- [Optimization (Chapter 5), Patterns, Predictions, and Actions — Hardt & Recht](https://mlstory.org/optimization.html) : présentation concise de l'optimisation en apprentissage supervisé (:numref:`sec_mdl-gradient-based-optimization`, :numref:`sec_mdl-stochastic-gradient-methods`).

<!--en:cce82a9e-->
[Discussions](https://d2l.discourse.group/t/36861)
