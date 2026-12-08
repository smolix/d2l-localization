<!--en:a44c40a3-->
# Régression linéaire

<!--en:1fb08372-->
Supposons que vous souhaitiez estimer le prix de vente d'une maison à partir de sa surface habitable et de son ancienneté. Contrairement à la classification, qui affecte une entrée à une catégorie discrète, la *régression* prédit une grandeur numérique continue. La recherche d'une règle reliant des entrées quantitatives à une sortie numérique possède une illustre histoire de deux siècles. En 1805, Adrien-Marie Legendre publia la *méthode des moindres carrés* afin de déterminer les orbites des comètes à partir d'observations astronomiques bruitées :cite:`Legendre.1805` ; quatre ans plus tard, Carl Friedrich Gauss fonda les moindres carrés sur le calcul des probabilités en cherchant quelle loi d'erreurs de mesure rendait l'ajustement des moindres carrés le plus probable, aboutissant ainsi à la loi gaussienne :cite:`Gauss.1809` (après avoir déjà utilisé la méthode dès 1801 pour retrouver la planète naine Cérès, récemment découverte, lorsqu'elle eut disparu dans l'éclat du Soleil).

<!--en:efe96852-->
Aujourd'hui, la régression alimente aussi bien l'évaluation du risque clinique et la prévision de la demande que les têtes de boîtes englobantes des détecteurs d'objets. Mieux encore, la *régression linéaire*, dans laquelle la prédiction est une combinaison affine des entrées, introduit presque tous les concepts fondamentaux de l'apprentissage profond dans un cadre assez simple pour s'analyser entièrement à la main. Vue comme un graphe de calcul, la régression linéaire se résume à un unique neurone artificiel : une *couche entièrement connectée* dotée d'une seule unité de sortie. Dans cette section, nous formulons le modèle et la perte quadratique, résolvons le problème à la fois analytiquement grâce aux équations normales et itérativement par *descente de gradient stochastique par mini-lots* (l'optimiseur de référence de l'apprentissage profond), comparons la vitesse des opérations vectorisées sur tableaux à celle de boucles Python, et relions la fonction de perte à l'estimation par maximum de vraisemblance sous différentes lois de bruit.

<!--en:12b218dc-->
## Le modèle et la perte

<!--en:2d4aff8a-->
### Caractéristiques et étiquettes

<!--en:aa614115-->
Pour estimer le prix de vente d'une maison à partir de sa surface (en mètres carrés) et de son ancienneté (en années), nous constituons un *jeu de données d'entraînement* recensant des ventes passées. Chaque maison de ce relevé est un *exemple* (ou *point de données*, *échantillon* ou *observation*). La grandeur que nous cherchons à prédire, ici le prix, est l'*étiquette* (ou *cible*), tandis que les attributs mesurables sur lesquels repose la prédiction (la surface et l'ancienneté) sont les *caractéristiques* (ou *covariables*).

<!--en:09a4dd4d-->
Supposons que notre jeu de données comporte $n$ exemples. Nous les indexons par $i \in \{1, \ldots, n\}$, en notant $\mathbf{x}^{(i)} = (x_1^{(i)}, x_2^{(i)})^\top \in \mathbb{R}^2$ le vecteur de caractéristiques de la maison d'indice $i^{\textrm{th}}$ et $y^{(i)} \in \mathbb{R}$ son prix de vente observé. Plus généralement, lorsque chaque exemple est décrit par $d$ caractéristiques, $\mathbf{x}^{(i)} \in \mathbb{R}^d$, et le jeu de données complet est la famille de couples $\{(\mathbf{x}^{(1)}, y^{(1)}), \ldots, (\mathbf{x}^{(n)}, y^{(n)})\}$.

<!--en:80932ea8-->
### Le modèle linéaire

<!--en:c7eea090-->
Toute méthode d'apprentissage supervisé part d'une *classe de modèles* : une famille paramétrée de fonctions associant des prédictions aux caractéristiques. L'hypothèse linéaire postule que la cible peut être approchée par une somme pondérée des caractéristiques augmentée d'un décalage constant :

<!--en:868111f1-->
Ici, $w_{\textrm{area}}$ et $w_{\textrm{age}}$ sont les *poids*, et $b$ est le *biais* (également appelé *décalage* ou *ordonnée à l'origine*). Chaque poids fixe l'influence marginale de sa caractéristique – de combien varie le prix prédit par mètre carré supplémentaire à ancienneté constante – tandis que le biais $b$ ancre la prédiction lorsque toutes les caractéristiques sont nulles. Même si aucune maison réelle n'a une surface nulle, conserver $b$ est indispensable : sans lui, le plan ajusté serait contraint de passer par l'origine, restreignant sévèrement les fonctions que notre modèle peut exprimer. À strictement parler, l':eqref:`eq_price-area` définit une fonction *affine* des caractéristiques (une transformation linéaire augmentée d'une translation constante), bien qu'en apprentissage automatique on la désigne universellement sous le nom de modèle linéaire.

<!--en:a2a0b3c9-->
Avec $d$ caractéristiques, la prédiction $\hat{y}$ du modèle (où l'accent circonflexe distingue une estimation de l'étiquette observée $y$) prend la forme

<!--en:0c9479d2-->
où $\mathbf{w} = (w_1, \ldots, w_d)^\top \in \mathbb{R}^d$ regroupe les poids en un unique vecteur colonne. Chaque fois que nous évaluons simultanément le modèle sur l'ensemble des $n$ exemples, nous empilons les vecteurs de caractéristiques $\mathbf{x}^{(i)}$ en lignes de la *matrice de design* $\mathbf{X} \in \mathbb{R}^{n \times d}$ et les prédictions $\hat{y}^{(i)}$ dans le vecteur colonne $\hat{\mathbf{y}} \in \mathbb{R}^n$ :

<!--en:4a372166-->
où le biais scalaire $b$ est ajouté à chaque composante de $\mathbf{X}\mathbf{w}$ par broadcasting (:numref:`subsec_broadcasting`). La :numref:`fig_linreg_design_matrix` illustre les dimensions mises en jeu. Chercher le meilleur prédicteur linéaire se ramène dès lors à déterminer les paramètres $(\mathbf{w}, b) \in \mathbb{R}^d \times \mathbb{R}$ qui rapprochent autant que possible $\hat{\mathbf{y}}$ des étiquettes observées $\mathbf{y} = (y^{(1)}, \ldots, y^{(n)})^\top$. Même lorsque la relation véritable entre caractéristiques et étiquettes n'est qu'approximativement linéaire et se trouve brouillée par des facteurs non mesurés et du bruit de mesure, un modèle linéaire fournit très souvent une référence rapide, interprétable et étonnamment compétitive.

<!--en:e6dfb56a-->
![Les formes dans $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b$, représentées pour $n = 6$ exemples et $d = 3$ caractéristiques. Chaque ligne de $\mathbf{X}$ correspond à un exemple et produit un coefficient de $\hat{\mathbf{y}}$ (grisé) ; $\mathbf{w}$ contient un poids par colonne, et le scalaire $b$ est étendu par broadcasting aux $n$ composantes.](../img/mdl-linreg-design-matrix.svg)

<!--en:99405d98-->
### La perte quadratique

<!--en:6bbf30e3-->
Avant de pouvoir rechercher les meilleurs paramètres, il nous faut une mesure quantitative de l'écart entre un couple candidat $(\mathbf{w}, b)$ et les étiquettes observées. Une *fonction de perte* associe une pénalité positive ou nulle à l'écart entre la prédiction $\hat{y}$ et la vérité $y$, pénalité qui s'annule lorsque les deux coïncident. En régression, le choix standard est l'*erreur quadratique* :

<!--en:84734df4-->
Le facteur $\frac{1}{2}$ n'est qu'une commodité d'écriture : il simplifie le facteur $2$ qui apparaît lorsqu'on dérive le carré, sans modifier l'emplacement du minimum. Comme la différence $\hat{y}^{(i)} - y^{(i)}$ est élevée au carré, les surestimations et sous-estimations de même amplitude sont pénalisées symétriquement, tandis que les gros écarts sont beaucoup plus lourdement sanctionnés que les petits : une prédiction erronée de $3$ unités subit une perte neuf fois supérieure à celle d'une prédiction erronée de $1$ unité. Géométriquement (:numref:`fig_fit_linreg`), chaque résidu $\hat{y}^{(i)} - y^{(i)}$ représente la distance verticale entre le point de données et la droite de régression, et $2\,l^{(i)}$ est l'aire du carré construit sur ce segment vertical.

<!--en:be0f99a5-->
![Ajustement d'une droite aux données par minimisation de la somme des carrés des résidus verticaux.](../img/fit-linreg.svg)

<!--en:1f3914e9-->
Pour évaluer $(\mathbf{w}, b)$ sur l'ensemble du jeu d'entraînement de $n$ exemples, nous moyennons les pertes individuelles afin de former la *perte* empirique (ou *coût* / *fonction objectif*) :

<!--en:972a26e2-->
Diviser par $n$ ramène la fonction objectif à une échelle par exemple, de sorte que doubler la taille du jeu de données ne double pas l'ordre de grandeur numérique de la perte ni de ses gradients. Entraîner le modèle revient alors à résoudre le problème d'optimisation

<!--en:08c6aeae-->
Comme les erreurs sont élevées au carré, une prédiction décalée de $10$ subit une pénalité cent fois supérieure à celle d'une prédiction décalée de $1$, si bien qu'une seule étiquette corrompue peut dominer tout l'ajustement. Pour en mesurer l'ampleur, plaçons vingt points sur la droite $y = 2x$, corrompons une unique étiquette en $y^{(6)} = 10{,}000$ (comme le ferait une faute de saisie), puis ajustons une droite passant par l'origine $\hat{y} = wx$ de deux manières : d'abord par le minimiseur analytique de la perte quadratique $w = \sum_i x^{(i)} y^{(i)} / \sum_i (x^{(i)})^2$, et ensuite en minimisant l'*erreur absolue moyenne* $\frac{1}{n}\sum_i |w x^{(i)} - y^{(i)}|$ sur une grille fine de pentes candidates :

<!--en:5520ff09-->
Un seul point corrompu sur vingt tire brutalement la pente de la perte quadratique de $2.00$ jusqu'à $22.88$, tandis que la pente de l'erreur absolue ne bouge pas de $2.00$. Sous perte quadratique, une unique erreur de près de $10{,}000$ submerge l'attraction combinée des dix-neuf points sains ; sous erreur absolue, son attraction ne croît que linéairement, si bien que les dix-neuf points sains l'emportent sans difficulté. Savoir lequel de ces deux comportements est souhaitable dépend du type de bruit attendu sur nos étiquettes, question à laquelle nous répondrons à partir des premiers principes à la :numref:`subsec_normal_distribution_and_squared_loss`.

<!--en:c632279b-->
## Minimisation de la perte

<!--en:d165ae79-->
Comment déterminer $(\mathbf{w}^*, b^*)$ en présence de $d$ caractéristiques et de $n$ exemples ? La régression linéaire est l'un des très rares modèles d'apprentissage automatique qui admette à la fois une formule analytique exacte et un optimiseur itératif passant à l'échelle. Comparer les deux met en lumière les raisons pour lesquelles l'apprentissage profond privilégie massivement les méthodes itératives à base de gradient.

<!--en:e0f552db-->
### Les équations normales

<!--en:336a4300-->
Tout d'abord, nous pouvons absorber le biais scalaire $b$ dans le vecteur de poids en accolant une colonne constante composée de $1$ à la matrice de design : chaque entrée devient $(\mathbf{x}^{(i)}, 1)^\top \in \mathbb{R}^{d+1}$ et le vecteur de paramètres devient $(\mathbf{w}, b)^\top \in \mathbb{R}^{d+1}$ (de façon équivalente, on peut centrer à la fois $\mathbf{X}$ et $\mathbf{y}$ en leur retranchant leurs moyennes empiriques ; voir l'exercice :exref:`ex_linear-regression-centering`). En écrivant $\mathbf{X}$ et $\mathbf{w}$ selon cette notation augmentée, la perte se réduit simplement à

<!--en:767b83e5-->
Nous pouvons trouver son minimum global par pure algèbre, par mise sous forme canonique sans calculer la moindre dérivée, dès lors que $\mathbf{X}^\top\mathbf{X}$ est inversible (ce qui a lieu si et seulement si les colonnes de $\mathbf{X}$ sont linéairement indépendantes, condition qui requiert $n \geq d$). Posons $\hat{\mathbf{w}} = (\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top\mathbf{y}$, de sorte que $\mathbf{X}^\top\mathbf{X}\hat{\mathbf{w}} = \mathbf{X}^\top\mathbf{y}$. Ajouter et retrancher $\mathbf{X}\hat{\mathbf{w}}$ à l'intérieur de la norme puis développer le carré donne

<!--en:3ea1556e-->
Examinons le terme croisé final :

<!--en:9d1e0b82-->
Il s'annule identiquement pour *tout* $\mathbf{w}$. Il ne reste alors que la somme de deux normes au carré positives ou nulles. Le premier terme, $\|\mathbf{y} - \mathbf{X}\hat{\mathbf{w}}\|_2^2$, ne dépend aucunement de $\mathbf{w}$ ; le second terme, $\|\mathbf{X}(\hat{\mathbf{w}} - \mathbf{w})\|_2^2$, s'annule si et seulement si $\mathbf{w} = \hat{\mathbf{w}}$ (puisque $\mathbf{X}$ est de plein rang colonne). Par conséquent, $\hat{\mathbf{w}}$ est l'unique minimiseur global. Nous parviendrions à la même relation par le calcul différentiel en annulant le gradient $\nabla_{\mathbf{w}} L(\mathbf{w}) = -\frac{1}{n}\mathbf{X}^\top(\mathbf{y} - \mathbf{X}\mathbf{w})$, ce qui fournit les classiques *équations normales* :

<!--en:c69aa201-->
Lorsque les colonnes de $\mathbf{X}$ sont linéairement dépendantes (par exemple lorsque deux caractéristiques sont redondantes ou lorsque $d > n$), $\mathbf{X}^\top\mathbf{X}$ est singulière : un minimiseur au sens des moindres carrés existe toujours, mais une infinité de vecteurs de poids atteignent la même perte minimale (exercice :exref:`ex_linear-regression-singular-design-matrix`).

<!--en:9b7f0e80-->
En code, il ne faut presque jamais former explicitement $(\mathbf{X}^\top\mathbf{X})^{-1}$ ; les solveurs dédiés aux moindres carrés (`lstsq`) recourent à des factorisations QR ou par décomposition en valeurs singulières (SVD) bien plus stables numériquement pour un coût similaire. Vérifions les équations normales sur le modèle linéaire à trois points de la :numref:`sec_calculus`, d'entrées $0, 1, 2$, d'étiquettes $1, 1, 0$ et de lignes augmentées $(1, \textrm{input})$, de sorte que $\hat{\mathbf{w}} = (w_1, w_2)^\top = (7/6, -1/2)^\top$ contient l'ordonnée à l'origine en premier et la pente en second. Vérifions également que le vecteur des résidus $\mathbf{r} = \mathbf{X}\hat{\mathbf{w}} - \mathbf{y} = (1/6, -1/3, 1/6)^\top$ satisfait $\mathbf{X}^\top\mathbf{r} = \mathbf{0}$ à la précision `float32` près :

<!--en:0e7c244a-->
### Les moindres carrés comme projection

<!--en:73ad7360-->
Pourquoi appelle-t-on ces relations les équations *normales* ? L'identité de l':eqref:`eq_linreg-pythagoras` au terme croisé nul n'est autre que le théorème de Pythagore dans $\mathbb{R}^n$ (:numref:`fig_linreg_projection`). Lorsque $\mathbf{w}$ décrit $\mathbb{R}^d$, l'ensemble des vecteurs de prédiction possibles $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w}$ engendre un sous-espace de dimension $d$ de $\mathbb{R}^n$ : l'espace colonne (ou sous-espace engendré par les colonnes) de $\mathbf{X}$. En général, le vecteur des étiquettes observées $\mathbf{y} \in \mathbb{R}^n$ n'appartient pas à ce sous-espace, car aucune combinaison linéaire des $d$ colonnes de caractéristiques ne reproduit exactement les $n$ observations bruitées.

<!--en:86d49cf6-->
![Les moindres carrés vus comme une projection orthogonale dans $\mathbb{R}^n$. L'espace colonne de $\mathbf{X}$ contient tous les vecteurs de prédiction $\mathbf{X}\mathbf{w}$ ; le point le plus proche de $\mathbf{y}$ est la projection orthogonale $\hat{\mathbf{y}} = \mathbf{X}\hat{\mathbf{w}}$, dont le résidu $\mathbf{y} - \hat{\mathbf{y}}$ est perpendiculaire (normal) à chaque colonne de $\mathbf{X}$.](../img/mdl-linreg-projection.svg)

<!--en:d6457e04-->
Minimiser $\|\mathbf{y} - \mathbf{X}\mathbf{w}\|_2^2$ revient à chercher le point $\hat{\mathbf{y}} = \mathbf{X}\hat{\mathbf{w}}$ de l'espace colonne de $\mathbf{X}$ qui se situe le plus près de $\mathbf{y}$ au sens de la distance euclidienne. Par géométrie élémentaire, le point le plus proche au sein d'un sous-espace affine plat est la *projection orthogonale* de $\mathbf{y}$ sur ce sous-espace : l'unique point dont le vecteur différence $\mathbf{y} - \mathbf{X}\hat{\mathbf{w}}$ est perpendiculaire, ou *normal*, à chaque colonne de $\mathbf{X}$. Exiger que $\mathbf{y} - \mathbf{X}\hat{\mathbf{w}}$ soit orthogonal à toutes les colonnes de $\mathbf{X}$ s'écrit $\mathbf{X}^\top(\mathbf{y} - \mathbf{X}\hat{\mathbf{w}}) = \mathbf{0}$, ce qui redonne exactement les équations normales.

<!--en:f52725f6-->
### Descente de gradient stochastique par mini-lots

<!--en:0732eeac-->
Si la régression linéaire admet une solution analytique en une ligne, pourquoi ne pas s'en tenir là ? Deux obstacles excluent toute solution analytique explicite dans l'apprentissage profond moderne :

<!--en:dc824a33-->
1. **Passage à l'échelle du calcul :** former $\mathbf{X}^\top\mathbf{X} \in \mathbb{R}^{d \times d}$ coûte $O(nd^2)$ opérations et résoudre le système de taille $d \times d$ en coûte $O(d^3)$. Lorsqu'un jeu de données compte des millions d'exemples et qu'un modèle possède des millions ou des milliards de paramètres, stocker ou inverser une matrice $d \times d$ est totalement hors de portée.

<!--en:8908cc97-->
2. **Non-linéarité :** dès que nous remplaçons la perte quadratique par une autre fonction objectif (telle que l'entropie croisée au :numref:`chap_classification`) ou que nous empilons des couches cachées non linéaires (:numref:`chap_perceptrons`), il n'existe plus aucune solution analytique explicite.

<!--en:e7daf21a-->
À la place, nous entraînons la quasi-totalité des modèles d'apprentissage profond de manière itérative au moyen de la *descente de gradient* et de ses variantes stochastiques. Rappelons de la :numref:`sec_calculus` que le gradient $\nabla L(\mathbf{w}, b)$ pointe dans la direction de plus forte croissance de la perte. Avancer dans la direction *opposée* fait diminuer la perte, mais évaluer le gradient complet $\nabla L(\mathbf{w}, b) = \frac{1}{n}\sum_{i=1}^n \nabla l^{(i)}(\mathbf{w}, b)$ exige de parcourir la totalité des $n$ exemples d'entraînement avant de pouvoir effectuer un seul pas sur les paramètres. Pour $n = 10^7$, la descente de gradient sur lot complet est d'une lenteur rédhibitoire et gaspille l'information statistique, car le gradient moyen calculé sur 100 exemples tirés au hasard constitue déjà une estimation exploitable de la moyenne sur 10 millions d'exemples. La précision de cette estimation dépend de la taille de l'échantillon prélevé, et non de la taille totale du jeu de données dont il est issu.

<!--en:78262fff-->
La *descente de gradient stochastique par mini-lots* (SGD par mini-lots) tire parti de cette redondance statistique. À chaque pas $t$, nous tirons un petit *mini-lot* aléatoire $\mathcal{B}_t \subset \{1, \ldots, n\}$ composé de $|\mathcal{B}|$ exemples, moyennons les gradients de la perte sur le seul sous-ensemble $\mathcal{B}_t$, puis mettons à jour les paramètres à l'aide d'un *taux d'apprentissage* (taille de pas) strictement positif $\eta > 0$ :

<!--en:b6a9571e-->
Comme $\mathcal{B}_t$ est échantillonné uniformément dans le jeu d'entraînement, le gradient sur mini-lot est un *estimateur sans biais* du vrai gradient sur lot complet, avec une erreur type décroissant en $1/\sqrt{|\mathcal{B}|}$. Pour la régression linéaire sous la perte quadratique de l':eqref:`eq_mse`, dériver explicitement $l^{(i)} = \frac{1}{2}(\mathbf{w}^\top\mathbf{x}^{(i)} + b - y^{(i)})^2$ conduit à la règle de mise à jour

<!--en:c4521f1e-->
Observons le rôle de chaque terme : le scalaire $\mathbf{w}^\top\mathbf{x}^{(i)} + b - y^{(i)}$ est l'erreur algébrique de prédiction commise sur l'exemple $i$. Si le modèle surestime la cible ($\hat{y}^{(i)} > y^{(i)}$), la mise à jour retranche un multiple de $\mathbf{x}^{(i)}$ à $\mathbf{w}$ et abaisse légèrement $b$, rapprochant la prédiction suivante de $y^{(i)}$. Notons également la distinction conceptuelle : $\mathbf{w}$ et $b$ sont des *paramètres du modèle* appris par optimisation, tandis que la taille du mini-lot $|\mathcal{B}|$ et le taux d'apprentissage $\eta$ sont des *hyperparamètres* fixés avant le début de l'entraînement (et réglés sur des données de validation mises de côté, comme nous l'expliquons à la :numref:`sec_generalization_basics`).

<!--en:8d67b747-->
### Bruit du gradient et taux d'apprentissage

<!--en:949f19e0-->
Comment la trajectoire de la SGD par mini-lots se compare-t-elle à celle de la descente de gradient sur lot complet ? Considérons les lignes de niveau de la perte empirique $L(\mathbf{w})$ autour de la solution des moindres carrés $\hat{\mathbf{w}}$ (:numref:`fig_linreg_gd_sgd`). La descente de gradient sur lot complet évalue le gradient de $L$ sur les $n$ exemples à chaque pas, progressant régulièrement à travers les lignes de niveau elliptiques jusqu'au minimum $\hat{\mathbf{w}}$ (à condition que $\eta$ ne soit pas grand au point de provoquer un dépassement et une divergence).

<!--en:3dcf5ae0-->
La SGD par mini-lots suit un chemin différent. Même au minimum global $\hat{\mathbf{w}}$, où le gradient moyen sur les $n$ exemples s'annule, les exemples individuels bruités conservent des résidus non nuls $\hat{y}^{(i)} - y^{(i)} \neq 0$. Dans un mini-lot aléatoire $\mathcal{B}_t$, les gradients individuels ne se compensent presque jamais exactement. En conséquence, à taux d'apprentissage constant $\eta$, la SGD par mini-lots descend rapidement dans un petit voisinage de $\hat{\mathbf{w}}$ puis fluctue indéfiniment à l'intérieur d'une *boule de bruit* autour de $\hat{\mathbf{w}}$ dont le rayon au carré varie en $\eta / |\mathcal{B}|$.

<!--en:2656cc7a-->
![La descente de gradient sur lot complet (en noir) progresse régulièrement le long du gradient de $L$ jusqu'au minimum $\hat{\mathbf{w}}$, au prix d'un passage sur les $n$ exemples à chaque pas. La SGD par mini-lots (en couleur) effectue $n/|\mathcal{B}|$ pas peu coûteux par passage à l'aide d'estimations bruitées du gradient, descendant rapidement vers une petite boule de bruit autour de $\hat{\mathbf{w}}$ ; diviser le taux d'apprentissage par quatre (à droite) réduit cette boule.](../img/mdl-linreg-gd-sgd.svg)

<!--en:d36fbf7d-->
Diviser $\eta$ par deux ou doubler $|\mathcal{B}|$ contracte cette boule de bruit finale, et faire décroître $\eta \to 0$ au cours de l'entraînement permet aux itérés de converger vers $\hat{\mathbf{w}}$ (:numref:`chap_optimization`). En pratique, toutefois, atteindre le fond de la perte d'entraînement à dix décimales près est rarement souhaitable : notre objectif final est d'obtenir une faible erreur sur des données *inédites*, et comme $\hat{\mathbf{w}}$ s'écarte lui-même des vrais paramètres de la population d'une erreur statistique d'estimation d'ordre $1/\sqrt{n}$, une légère agitation d'optimisation contenue dans cette incertitude statistique ne coûte rien en généralisation.

<!--en:8723eb32-->
### Vectorisation pour la vitesse

<!--en:98621d3d-->
Lorsqu'on implémente les mises à jour par mini-lots de l':eqref:`eq_linreg_batch_update`, il ne faut jamais parcourir les exemples $i \in \mathcal{B}_t$ un par un dans une boucle Python. Au lieu de cela, nous *vectorisons* le calcul en exprimant toute la passe avant et le pas de gradient sur le mini-lot sous forme d'opérations sur tableaux et matrices déléguées à des bibliothèques C++/CUDA qui s'exécutent en parallèle sur des unités de vecteurs SIMD ou des cœurs de GPU.

<!--en:f02b9c5e-->
Pour en mesurer directement l'effet, comparons le temps nécessaire pour prédire les étiquettes de $n = 1{,}000$ exemples avec les poids $\mathbf{w} = (2, -3.4)^\top$ et le biais $b = 4.2$ : d'abord un exemple à la fois dans une boucle `for` en Python, puis simultanément sur les $1{,}000$ exemples au moyen d'un unique produit matriciel `X @ w + b` :

<!--en:8ba88358-->
Notre utilitaire de chronométrage `seconds` effectue d'abord un appel d'échauffement (afin d'absorber les coûts initiaux de mise en place et de compilation à la volée JIT) et appelle `wait` avant d'arrêter l'horloge, car les frameworks sur GPU et accélérateurs lancent leurs opérations de façon asynchrone et peuvent rendre la main à Python pendant que le matériel calcule encore.

<!--en:30075075-->
Bien que les deux approches exécutent exactement les mêmes opérations arithmétiques, calculer les $1{,}000$ prédictions en un seul appel vectorisé est plusieurs centaines de fois plus rapide. La boucle paie à chaque exemple le surcoût de l'interpréteur Python et la latence de lancement de noyau, tandis que la multiplication matricielle n'acquitte ce surcoût qu'une seule fois avant de confier le lot entier à une unique routine compilée d'algèbre linéaire. Tout au long de cet ouvrage, vectoriser les calculs sur des mini-lots – transformer $n$ produits scalaires $\mathbf{w}^\top\mathbf{x}^{(i)}$ en un seul produit matrice-vecteur $\mathbf{X}\mathbf{w}$ – constitue l'habitude la plus importante pour écrire du code d'apprentissage profond rapide.

<!--en:928a6b07-->
## Perte quadratique et bruit gaussien

<!--en:5060e633-->
Jusqu'ici, nous avons motivé la perte d'erreur quadratique $\frac{1}{2}(\hat{y} - y)^2$ par sa commodité géométrique et la simplicité de ses dérivées. Posons à présent la question plus profonde soulevée par Gauss : *quelle hypothèse probabiliste sur les données fait de la minimisation de l'erreur quadratique la démarche statistiquement optimale ?*

<!--en:72bae4b6-->
### La loi normale

<!--en:e56cf8da-->
Rappelons la loi normale (ou gaussienne) d'espérance $\mu$ et de variance $\sigma^2$ (écart-type $\sigma$), dont la densité de probabilité s'écrit

<!--en:2630cf8a-->
Cette densité trace une courbe en cloche symétrique centrée en $\mu$, dont la largeur est fixée par l'écart-type $\sigma$ (environ 68 % de la masse de probabilité se concentre à moins de $\sigma$ de l'espérance et environ 95 % à moins de $2\sigma$). Comme l'écart *au carré* $(x - \mu)^2$ figure dans l'exponentielle négative, les écarts extrêmes sont infimes : une valeur située à $5\sigma$ de la moyenne possède une densité égale à $e^{-12.5} \approx 4 \times 10^{-6}$ fois celle du sommet. Nous notons $\epsilon \sim \mathcal{N}(\mu, \sigma^2)$ une variable aléatoire suivant une loi normale. Comme la somme d'un grand nombre de petites perturbations indépendantes converge vers une loi normale (:numref:`subsec_mdl-gaussian-clt`), la gaussienne constitue le modèle par défaut naturel d'un bruit de mesure régulier.

<!--en:0bcbd8c4-->
Formellement, la régression linéaire avec bruit gaussien additif suppose que chaque étiquette observée est la somme du signal linéaire et d'un terme de bruit normal indépendant :

<!--en:2fefe4bb-->
Sous ce modèle, l'espérance conditionnelle $\mathbb{E}[y \mid \mathbf{x}]$ vaut bien $\mathbf{w}^\top \mathbf{x} + b$ (conformément à la :numref:`subsec_linear_model`), et les étiquettes se dispersent symétriquement autour de la droite avec la même échelle de bruit $\sigma$ en chaque entrée $\mathbf{x}$ (:numref:`fig_linreg_gaussian_noise`).

<!--en:2201da38-->
![Le modèle de bruit gaussien. Pour chaque entrée $x$, l'étiquette $y$ est tirée d'une densité normale $p(y \mid x)$ centrée sur la droite $wx + b$, de même largeur partout.](../img/mdl-linreg-gaussian-noise.svg)

<!--en:73a5f16e-->
### Maximum de vraisemblance

<!--en:bde000ad-->
Sous ce modèle de bruit gaussien additif, à caractéristiques $\mathbf{x}$ données, la loi conditionnelle de l'étiquette observée $y$ est une loi normale d'espérance $\mathbf{w}^\top\mathbf{x} + b$ et de variance $\sigma^2$ :

<!--en:9e960224-->
D'après le principe du *maximum de vraisemblance*, nous devons choisir $(\mathbf{w}, b)$ de manière à maximiser la densité de probabilité conditionnelle d'observer l'intégralité du jeu de données $\{y^{(1)}, \ldots, y^{(n)}\}$ sachant $\{\mathbf{x}^{(1)}, \ldots, \mathbf{x}^{(n)}\}$. En supposant les exemples tirés indépendamment, la vraisemblance du jeu de données se factorise en le produit $\prod_{i=1}^n P(y^{(i)} \mid \mathbf{x}^{(i)})$. Maximiser un produit strictement positif équivaut à minimiser l'opposé de son logarithme, la *log-vraisemblance négative* :

<!--en:075e341c-->
Examinons attentivement les deux termes du membre de droite. Le premier terme, $\frac{n}{2}\log(2\pi\sigma^2)$, ne dépend ni de $\mathbf{w}$ ni de $b$. Le second terme n'est autre que $\frac{n}{\sigma^2} L(\mathbf{w}, b)$, soit notre perte d'erreur quadratique moyenne multipliée par la constante strictement positive $n/\sigma^2$. Par conséquent, minimiser la perte d'erreur quadratique fournit l'*estimateur du maximum de vraisemblance* de $(\mathbf{w}, b)$ sous bruit gaussien homoscédastique indépendant, quelle que soit la valeur de $\sigma^2$.

<!--en:994708f3-->
### Choix d'une fonction de perte à partir d'un modèle de bruit

<!--en:d0a5fce2-->
Que fait la perte quadratique lorsque le bruit n'est *pas* gaussien ? La réponse ne fait appel à aucune vraisemblance. Fixons une entrée $\mathbf{x}$ et cherchons quel nombre $c$ minimise l'erreur quadratique espérée $\mathbb{E}[(y - c)^2 \mid \mathbf{x}]$. Annuler la dérivée $2(c - \mathbb{E}[y \mid \mathbf{x}])$ donne l'espérance conditionnelle $c = \mathbb{E}[y \mid \mathbf{x}]$, pour toute loi de bruit de variance finie. L'erreur absolue espérée $\mathbb{E}[|y - c| \mid \mathbf{x}]$ est quant à elle minimisée par la *médiane* conditionnelle. Si l'on incline cette pénalité afin que chaque unité de sous-estimation coûte $q$ et chaque unité de surestimation coûte $1 - q$, le minimiseur devient le quantile d'ordre $q$ ; les prévisionnistes, qui ont plus souvent besoin d'un seuil de demande à 90 % que d'une moyenne, appellent cette fonction la *perte flipper* (pinball loss). L'étiquette corrompue de la :numref:`subsec_linear-regression-loss-function` illustrait déjà cet écart : une moyenne suit une unique valeur démesurée, tandis qu'une médiane l'ignore. Choisir une fonction de perte revient donc à choisir quelle caractéristique statistique de $y$ le modèle prédit, quelle que soit la nature véritable du bruit.

<!--en:5c0b6ed5-->
Le lien avec le maximum de vraisemblance y ajoute une méthode systématique pour concevoir des fonctions de perte chaque fois que le bruit gaussien n'est *pas* le bon modèle de la réalité (:numref:`fig_linreg-loss-menu`) :

<!--en:0f1fd16e-->
| Type de sortie | Modèle de bruit | Perte (log-vraisemblance négative) | Statistique prédite |

<!--en:63c4f684-->
| réelle, bruit régulier | gaussien | erreur quadratique (cette section) | moyenne de $y$ |

<!--en:bb73e177-->
| réelle, valeurs aberrantes ou queues lourdes | Laplace | erreur absolue (exercice :exref:`ex_linear-regression-laplace-noise`) | médiane de $y$ |

<!--en:58dcb058-->
| strictement positive, fluctuations multiplicatives (prix) | gaussien sur $\log y$ | erreur quadratique sur $\log y$ (exercice :exref:`ex_linear-regression-beyond-gaussian-noise`) | moyenne de $\log y$ |

<!--en:8dde0231-->
| comptages (ventes, arrivées) | loi de Poisson | $\nu(\mathbf{x}) - y \log \nu(\mathbf{x})$ (exercice :exref:`ex_linear-regression-counting-apples`) | moyenne de $y$ |

<!--en:0c768553-->
- **Valeurs aberrantes à queues lourdes (bruit de Laplace $\rightarrow$ perte $\ell_1$) :** lorsque des mesures occasionnellement corrompues engendrent de fortes valeurs aberrantes, la croissance quadratique de $(\hat{y} - y)^2$ permet à un unique point erroné d'attirer vers lui la droite ajustée. Modéliser le bruit avec des queues exponentielles plus lourdes grâce à la loi de Laplace $p(\epsilon) = \frac{1}{2\tau}\exp(-|\epsilon|/\tau)$ transforme la log-vraisemblance négative en perte d'*erreur absolue* ($\ell_1$) $|\hat{y} - y|$ (exercice :exref:`ex_linear-regression-laplace-noise`), dont le gradient garde une amplitude constante $\pm 1$ quelle que soit la distance à laquelle se situe une valeur aberrante.

<!--en:e2e5578b-->
- **Concilier régularité à l'optimum et robustesse aux valeurs aberrantes (perte de Huber) :** comme $|\hat{y} - y|$ présente un point anguleux en zéro où sa dérivée saute de $-1$ à $+1$, les praticiens recourent souvent à la *perte de Huber*, qui raccorde une cuvette quadratique pour les petits résidus ($|\hat{y} - y| \leq \delta$) à des pentes linéaires pour les grands résidus ($|\hat{y} - y| > \delta$).

<!--en:dc8379fd-->
- **Données de comptage (bruit de Poisson) :** lorsque la cible $y \in \{0, 1, 2, \ldots\}$ est un effectif discret (tel que le nombre quotidien d'arrivées de clients), une vraisemblance suivant une loi de Poisson conduit à sa propre log-vraisemblance négative convexe (exercice :exref:`ex_linear-regression-counting-apples`).

<!--en:76fe0f6d-->
![Trois fonctions de perte pour la régression (à droite) et les densités de bruit $p(\epsilon) \propto \exp(-l(\epsilon))$ auxquelles correspondent les deux premières par maximum de vraisemblance (à gauche) : erreur quadratique (gaussienne) et erreur absolue (Laplace), la perte de Huber se situant entre les deux. L'encart en échelle logarithmique met en évidence les queues plus lourdes de la loi de Laplace.](../img/mdl-linreg-loss-menu.svg)

<!--en:f32be0ae-->
## La régression linéaire comme réseau de neurones

<!--en:795cd6b5-->
Pour relier la régression linéaire aux architectures profondes des chapitres suivants, nous pouvons la représenter sous la forme d'un réseau de neurones monocouche (:numref:`fig_single_neuron`). Le schéma figure les caractéristiques d'entrée $x_1, \ldots, x_d$ comme des nœuds de la *couche d'entrée*, reliés chacun par son propre poids synaptique $w_1, \ldots, w_d$ à une unique unité de calcul $o_1$ dans la *couche de sortie*, qui somme les entrées pondérées, ajoute le biais $b$ et émet $\hat{y} = o_1$.

<!--en:886e9ec2-->
![La régression linéaire est un réseau de neurones monocouche (un unique neurone artificiel).](../img/singleneuron.svg)

<!--en:a61d2166-->
Par convention, nous ne comptons que les couches dotées de paramètres ajustables : la régression linéaire est donc un réseau à *une seule couche*. Comme chaque caractéristique d'entrée est reliée au nœud de sortie, cette couche est appelée *couche entièrement connectée* (ou *couche dense*). Les neurones individuels du cortex intègrent de manière analogue des signaux pondérés issus de milliers de synapses sur leurs dendrites, analogie qui inspira les premiers pionniers tels que McCulloch et Pitts :cite:`McCulloch.Pitts.1943`, même si notre propos tout au long de cet ouvrage portera sur les mathématiques et l'ingénierie permettant de composer de telles couches en réseaux profonds.

<!--en:30ac03ff-->
## Résumé

<!--en:e0306239-->
La régression linéaire prédit une cible continue au moyen d'une combinaison affine des caractéristiques, $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b$, et mesure l'erreur d'ajustement par l'erreur quadratique moyenne $L(\mathbf{w}, b) = \frac{1}{2n}\|\mathbf{X}\mathbf{w} + b - \mathbf{y}\|_2^2$. Géométriquement, les équations normales explicites $\mathbf{X}^\top\mathbf{X}\mathbf{w}^* = \mathbf{X}^\top\mathbf{y}$ projettent orthogonalement $\mathbf{y}$ sur l'espace colonne de $\mathbf{X}$, mais former et résoudre ce système $d \times d$ coûte $O(nd^2 + d^3)$ opérations et ne se généralise pas aux réseaux non linéaires. La descente de gradient stochastique par mini-lots met au contraire à jour les paramètres par des opérations matricielles vectorisées sur de petits lots aléatoires $\mathcal{B}_t$, descendant rapidement en $O(|\mathcal{B}|d)$ opérations par pas vers une petite boule de bruit autour de l'optimum. Sur le plan statistique, minimiser l'erreur quadratique revient à estimer les paramètres par maximum de vraisemblance sous bruit gaussien additif ; remplacer le modèle gaussien par des lois à queues plus lourdes ou discrètes conduit à d'autres fonctions de perte telles que l'erreur absolue ou la log-vraisemblance négative de la loi de Poisson.

<!--en:2294243a-->
## Exercices

<!--en:f495c64b-->
1. **Ordonnée à l'origine et centrage.** Accoler une caractéristique constante égale à $1$ à chaque entrée transforme le modèle affine $\mathbf{w}^\top \mathbf{x} + b$ en un modèle linéaire en $(\mathbf{x}, 1)$. Centrer les données élimine le biais d'une autre manière. Notons $\bar{\mathbf{x}}$ et $\bar{y}$ les moyennes des caractéristiques et des étiquettes sur le jeu d'entraînement.
    1. Montrez que tout minimiseur $(\hat{\mathbf{w}}, \hat{b})$ de la perte quadratique vérifie $\hat{b} = \bar{y} - \hat{\mathbf{w}}^\top \bar{\mathbf{x}}$, et déduisez-en que la somme des erreurs $\hat{y}^{(i)} - y^{(i)}$ d'un ajustement des moindres carrés avec biais est nulle.
    1. Montrez que $\hat{\mathbf{w}}$ est une solution des moindres carrés sans biais ajustée sur les données centrées $(\mathbf{x}^{(i)} - \bar{\mathbf{x}},\, y^{(i)} - \bar{y})$.
   :exlabel:`ex_linear-regression-centering`

<!--en:9959b933-->
1. **Bruit de Laplace.** Supposons que le bruit additif $\epsilon$ suive la loi de Laplace d'échelle $1$ (voir la :numref:`sec_mdl-distributions`), c'est-à-dire $p(\epsilon) = \frac{1}{2} \exp(-|\epsilon|)$.
    1. Exprimez la log-vraisemblance négative des données sous ce modèle, $-\log p(\mathbf y \mid \mathbf X)$.
    1. Déterminez s'il existe une solution analytique explicite.
    1. Écrivez la mise à jour de descente de gradient stochastique par mini-lots de $(\mathbf{w}, b)$ sous cette perte sous la forme de l':eqref:`eq_linreg_batch_update`, en prenant $0$ là où $|\cdot|$ n'est pas dérivable, en zéro, et ailleurs sa pente $\operatorname{sign}(\cdot) = \pm 1$. Un tel substitut s'appelle un *sous-gradient*. Comparez la manière dont l'amplitude de la contribution de chaque exemple dépend de son erreur sous cette perte et sous la perte quadratique.
    1. [code] Appliquez cette mise à jour aux données à étiquette corrompue de la :numref:`subsec_linear-regression-loss-function`, pour une droite passant par l'origine, en utilisant l'intégralité du jeu de données à chaque pas, le taux d'apprentissage 0,002 et 2000 pas à partir de $w = 0$. Le minimiseur de l'erreur absolue vaut exactement $w = 2$. Où aboutissent les itérés ? Expliquez pourquoi ils ne se stabilisent pas au minimiseur et proposez un correctif.
   :exlabel:`ex_linear-regression-laplace-noise`

<!--en:d43e1c94-->
1. **Au-delà du bruit gaussien.** Supposons que vous utilisiez la régression pour estimer le prix de maisons ou d'actions boursières.
    1. Modélisez directement le prix par $y = \mathbf{w}^\top \mathbf{x} + b + \epsilon$ avec $\epsilon \sim \mathcal{N}(0, \sigma^2)$, et prenez $\sigma = 100{,}000$ dollars. Calculez la probabilité que le modèle attribue à un prix négatif pour une maison dont le prix prédit est de $50{,}000$ dollars. Expliquez pourquoi aucune valeur unique de $\sigma$ ne convient simultanément à cette maison et à une maison dont le prix prédit est de $5{,}000{,}000$ de dollars.
    1. Effectuez maintenant la régression sur le logarithme du prix, $\log \textrm{price} = \mathbf{w}^\top \mathbf{x} + b + \epsilon$, où $\epsilon \sim \mathcal{N}(0, \sigma^2)$ agit désormais à l'échelle logarithmique. Calculez l'espérance conditionnelle et l'écart-type conditionnel du prix et montrez que leur rapport ne dépend pas de $\mathbf{x}$. Déterminez si $\exp(\mathbf{w}^\top \mathbf{x} + b)$ constitue une prédiction sans biais du prix. Ce même choix de modélisation sous-tend le modèle d'évaluation d'options de Black-Scholes :cite:`Black.Scholes.1973`.
   :exlabel:`ex_linear-regression-beyond-gaussian-noise`

<!--en:dcaedd89-->
1. **Compter des pommes.** Supposons que nous souhaitions utiliser la régression pour estimer le *nombre* de pommes vendues dans une épicerie.
    1. Identifiez les difficultés posées par un modèle de bruit gaussien additif pour une telle cible.
    1. La [loi de Poisson](https://en.wikipedia.org/wiki/Poisson_distribution) modélise des comptages. Elle est définie par $p(k \mid \nu) = \nu^k e^{-\nu}/k!$, où $\nu > 0$ désigne le taux et $k \in \{0, 1, 2, \ldots\}$ le comptage observé. Démontrez que $\mathbb{E}[k] = \nu$.
    1. Établissez la log-vraisemblance négative d'un comptage $k$ pour un taux $\nu(\mathbf{x})$ dépendant des caractéristiques, en omettant les termes indépendants des paramètres, et vérifiez qu'elle concorde avec le tableau de la :numref:`subsec_linreg-loss-menu`.
    1. Comparez les paramétrisations $\nu(\mathbf{x}) = \mathbf{w}^\top \mathbf{x} + b$ et $\log \nu(\mathbf{x}) = \mathbf{w}^\top \mathbf{x} + b$. Déterminez pour chacune si $\nu(\mathbf{x}) > 0$ est vérifié pour tous les paramètres et toutes les entrées, et précisez-en la conséquence sur la perte obtenue à la question précédente. Exprimez cette perte en fonction de $(\mathbf{w}, b)$ pour la seconde paramétrisation.
   :exlabel:`ex_linear-regression-counting-apples`

<!--en:6eb7459c-->
1. [code] **Taille de la boule de bruit.** Engendrez $n = 1{,}000$ exemples à deux caractéristiques tirées de $\mathcal{N}(0, 1)$ et d'étiquettes $y = \mathbf{x}^\top \mathbf{w}^* + \epsilon$, où $\mathbf{w}^* = (2, -3.4)$ et $\epsilon \sim \mathcal{N}(0, 1)$, puis calculez la solution des moindres carrés $\hat{\mathbf{w}}$ à l'aide de `lstsq`.
    1. Exécutez la descente de gradient stochastique par mini-lots sans biais, en partant de $\hat{\mathbf{w}}$, avec des mini-lots de taille 10 et $\eta = 0.1$ pendant 20 000 pas. Estimez la distance quadratique moyenne $\mathbb{E}\|\mathbf{w} - \hat{\mathbf{w}}\|^2$ des itérés à $\hat{\mathbf{w}}$.
    1. Répétez l'expérience pour $\eta \in \{0.05, 0.025\}$ ainsi que pour des tailles de mini-lots égales à 20 et 40. Vérifiez que la distance quadratique moyenne est approximativement proportionnelle à $\eta / |\mathcal{B}|$.
    1. Pourquoi cette distance ne dépend-elle pas de l'écart entre $\hat{\mathbf{w}}$ et $\mathbf{w}^*$ ? Que changerait l'absence totale de bruit sur les étiquettes ?

<!--en:fbf14b38-->
1. **Matrice de design singulière.** ● Le plein rang colonne assure l'unicité du minimiseur des moindres carrés. Supposons au contraire que $\mathbf{X}^\top \mathbf{X}$ soit singulière.
    1. Montrez qu'un minimiseur de $\|\mathbf{y} - \mathbf{X}\mathbf{w}\|^2$ existe malgré tout et caractérisez l'ensemble de tous les minimiseurs.
    1. Écrivez la décomposition en valeurs singulières sous la forme $\mathbf{X} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ avec $\mathbf{U}$ et $\mathbf{V}$ orthogonales et $\boldsymbol{\Sigma}$ diagonale rectangulaire à valeurs singulières positives ou nulles. La pseudo-inverse de Moore-Penrose est donnée par

       $$\mathbf{X}^{\dagger} = \mathbf{V}\boldsymbol{\Sigma}^{\dagger}\mathbf{U}^\top,$$

       où $\boldsymbol{\Sigma}^{\dagger}$ s'obtient à partir de la transposée de $\boldsymbol{\Sigma}$ en inversant ses coefficients non nuls. Montrez que $\mathbf{X}^{\dagger}\mathbf{y}$ est le minimiseur de plus petite norme au sein de l'ensemble caractérisé à la première question.
    1. En partant de $\mathbf{w} = \mathbf{0}$, vers quel minimiseur converge la descente de gradient ? Précisez si la réponse change pour la descente de gradient stochastique par mini-lots.
   :exlabel:`ex_linear-regression-singular-design-matrix`

<!--en:d3b799d2-->
[Discussions](https://d2l.discourse.group/t/40)

<!--en:d23194e9-->
[Discussions](https://d2l.discourse.group/t/258)

<!--en:6b5d1ed8-->
[Discussions](https://d2l.discourse.group/t/259)

<!--en:6a82bf78-->
[Discussions](https://d2l.discourse.group/t/17973)

<!--en:c362f1f2-->
Régression linéaire : théorie, géométrie et optimisation stochastique<br>
**modèle affine · perte quadratique · équations normales · projection orthogonale · SGD par mini-lots · maximum de vraisemblance gaussien**

<!--en:a4930c50-->
::: {.slide title="Prédire des grandeurs continues à partir de caractéristiques"}

<!--en:c6ba802c-->
[Motivation et formulation du problème]{.kicker}

<!--en:6a260407-->
La régression prédit une cible numérique continue à partir de covariables observées :

<!--en:9c582b5e-->
- **Tâche concrète :** estimer le prix de vente $y \in \mathbb{R}$ d'une maison ($150\text{ m}^2$, construite il y a $20\text{ years}$) à partir d'un relevé d'entraînement de $n$ ventes historiques $\{(\mathbf{x}^{(i)}, y^{(i)})\}_{i=1}^n$.

<!--en:1c298496-->
- **Caractéristiques et étiquettes :** chaque exemple $i$ est décrit par un vecteur de caractéristiques $\mathbf{x}^{(i)} = (x_1^{(i)}, \ldots, x_d^{(i)})^\top \in \mathbb{R}^d$ et une cible scalaire observée $y^{(i)} \in \mathbb{R}$.

<!--en:74986b90-->
- **Hypothèse centrale :** en moyenne, la cible varie comme une combinaison affine des caractéristiques augmentée d'un bruit de mesure non modélisé.

<!--en:b375a749-->
Ajuster un plan aux ventes passées fournit une règle analytique de tarification immédiatement généralisable à toute nouvelle maison $\mathbf{x}$.

<!--en:1eb82e9e-->
::: {.slide title="Le modèle affine : poids et biais"}

<!--en:9a30ca2b-->
[La classe de modèles]{.kicker}

<!--en:20d43693-->
- **Pentes marginales ($\mathbf{w} \in \mathbb{R}^d$) :** avec $w_{\textrm{area}} = 3{,}000\text{ \$/m}^2$ et $w_{\textrm{age}} = -1{,}000\text{ \$/yr}$, chaque mètre carré supplémentaire ajoute $\$3{,}000$ tandis que chaque année d'ancienneté retranche $\$1{,}000$.

<!--en:b367a0e9-->
- **Ordonnée à l'origine / biais ($b \in \mathbb{R}$) :** avec $b = \$50{,}000$, une maison de $150\text{ m}^2$ âgée de $20$ ans est évaluée à $\$480{,}000$ ; conserver $b$ libère l'hyperplan ajusté de l'origine $\mathbf{x} = \mathbf{0}$.

<!--en:3ad7d4ac-->
::: {.slide title="Vectoriser sur un jeu de données grâce à la matrice de design"}

<!--en:a276c29b-->
[Formulation matricielle]{.kicker}

<!--en:f6d5945c-->
- **Alignement des formes :** multiplier la matrice de design $\mathbf{X} \in \mathbb{R}^{n \times d}$ par le vecteur colonne $\mathbf{w} \in \mathbb{R}^{d \times 1}$ donne $\mathbf{X}\mathbf{w}$ de forme $(n, 1)$, puis le broadcasting ajoute $b$ aux $n$ lignes.

<!--en:835ae5b7-->
- **Absorption du biais :** accoler une colonne de uns $\tilde{\mathbf{X}} = [\mathbf{X}, \mathbf{1}] \in \mathbb{R}^{n \times (d+1)}$ ramène la transformation affine à un unique produit matriciel $\tilde{\mathbf{X}}\tilde{\mathbf{w}}$.

<!--en:1f79084f-->
::: {.slide title="La fonction de perte d'erreur quadratique"}

<!--en:39883335-->
[Mesurer l'écart d'ajustement]{.kicker}

<!--en:6fec90e6-->
L'écart entre les prédictions $\hat{y}^{(i)}$ et les cibles observées $y^{(i)}$ se quantifie en moyennant la moitié du carré des résidus verticaux sur le jeu d'entraînement :

<!--en:9373ca6a-->
- **Résidu ($r^{(i)} = \hat{y}^{(i)} - y^{(i)}$) :** l'écart vertical algébrique entre le point prédit sur la droite et le point de données observé.

<!--en:33aba9b8-->
- **Pourquoi le facteur $1/2$ :** pure commodité algébrique, il simplifie le facteur $2$ issu de la dérivation sans modifier $\operatorname{argmin}_{\mathbf{w}, b} L(\mathbf{w}, b)$.

<!--en:9c1433cd-->
- **Pourquoi diviser par $n$ :** normaliser par la taille de l'échantillon rend l'amplitude numérique de la perte et de ses gradients invariante lorsque la taille du jeu de données change.

<!--en:07265484-->
::: {.slide title="Écueil : sensibilité de la perte quadratique aux valeurs aberrantes"}

<!--en:d1e48a27-->
[Mode de défaillance statistique]{.kicker}

<!--en:5d02493e-->
- **Attraction quadratique contre vote unitaire :** corrompre une seule étiquette à $10{,}000$ tire la pente des moindres carrés de $2.00$ à $22.88$, tandis que l'erreur absolue moyenne ($\frac{1}{n}\sum_i |\hat{y}^{(i)} - y^{(i)}|$) borne le sous-gradient de toute valeur aberrante à $\pm 1$ et préserve $w = 2.00$.

<!--en:426b58f6-->
::: {.slide title="Solution analytique explicite : les équations normales"}

<!--en:22c3b826-->
[Optimisation analytique]{.kicker}

<!--en:dd62b50a-->
En notation augmentée $\tilde{\mathbf{X}} = [\mathbf{X}, \mathbf{1}] \in \mathbb{R}^{n \times (d+1)}$, la perte empirique forme une cuvette quadratique convexe $L(\tilde{\mathbf{w}}) = \frac{1}{2n}\|\tilde{\mathbf{X}}\tilde{\mathbf{w}} - \mathbf{y}\|_2^2$ :

<!--en:73692f61-->
- **Décomposition pythagoricienne :** pour tout candidat $\tilde{\mathbf{w}}$, développer $\|\mathbf{y} - \tilde{\mathbf{X}}\tilde{\mathbf{w}}\|_2^2$ autour d'une solution $\hat{\tilde{\mathbf{w}}}$ donne $\|\mathbf{y} - \tilde{\mathbf{X}}\hat{\tilde{\mathbf{w}}}\|_2^2 + \|\tilde{\mathbf{X}}(\hat{\tilde{\mathbf{w}}} - \tilde{\mathbf{w}})\|_2^2$, car le terme croisé $(\mathbf{y} - \tilde{\mathbf{X}}\hat{\tilde{\mathbf{w}}})^\top\tilde{\mathbf{X}}$ est identiquement nul.

<!--en:97280049-->
- **Condition d'unicité :** lorsque les $d + 1$ colonnes de $\tilde{\mathbf{X}}$ sont linéairement indépendantes (ce qui exige $n \geq d + 1$), la matrice de Gram $\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}}$ est définie positive et $\hat{\tilde{\mathbf{w}}} = (\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}})^{-1}\tilde{\mathbf{X}}^\top\mathbf{y}$ est unique.

<!--en:e1970266-->
- **Colinéarité ($d > n$ ou caractéristiques dupliquées) :** lorsque $\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}}$ est singulière, une infinité de vecteurs de poids atteignent exactement la même perte minimale ; `lstsq` renvoie la solution de norme minimale $\tilde{\mathbf{X}}^\dagger \mathbf{y}$ par factorisation QR ou décomposition en valeurs singulières (SVD).

<!--en:dd979125-->
::: {.slide title="Exemple résolu et écueil numérique de l'inversion matricielle"}

<!--en:caa0b322-->
[Équations normales en code]{.kicker}

<!--en:1e14db6d-->
- **Pourquoi ne jamais former `inv(X.T @ X)` :** calculer le produit $\mathbf{X}^\top\mathbf{X}$ élève au carré le nombre de conditionnement $\kappa(\mathbf{X}^\top\mathbf{X}) = \kappa(\mathbf{X})^2$ ; les solveurs dédiés (`lstsq`) factorisent directement $\mathbf{X}$ par QR ou décomposition en valeurs singulières (SVD) en $O(nd^2)$ opérations flottantes.

<!--en:b703ae1b-->
::: {.slide title="Point de vue géométrique : les moindres carrés comme projection orthogonale"}

<!--en:8117e0d0-->
[Pourquoi parle-t-on d'équations « normales » ?]{.kicker}

<!--en:edbc804a-->
Dans l'espace des observations $\mathbb{R}^n$, faire varier $\tilde{\mathbf{w}} \in \mathbb{R}^{d+1}$ engendre un sous-espace plat de dimension $(d+1)$, l'espace colonne $\operatorname{col}(\tilde{\mathbf{X}})$ :

<!--en:2e76abe9-->
- **Point le plus proche dans un sous-espace :** le vecteur bruité $\mathbf{y} \in \mathbb{R}^n$ n'appartient presque jamais à $\operatorname{col}(\tilde{\mathbf{X}})$ ; minimiser $\|\mathbf{y} - \tilde{\mathbf{X}}\tilde{\mathbf{w}}\|_2^2$ détermine le point le plus proche $\hat{\mathbf{y}} = \tilde{\mathbf{X}}\hat{\tilde{\mathbf{w}}}$.

<!--en:29dceb9a-->
- **Orthogonalité du résidu :** le segment le plus court reliant $\mathbf{y}$ au sous-espace lui est perpendiculaire, c'est-à-dire *normal*, de sorte que $\mathbf{r} = \hat{\mathbf{y}} - \mathbf{y}$ vérifie :
  $$\tilde{\mathbf{X}}^\top \mathbf{r} = \mathbf{0}$$

<!--en:fa193c3d-->
- **Résidus de somme nulle :** comme la colonne de biais $\mathbf{1}$ appartient à $\operatorname{col}(\tilde{\mathbf{X}})$, l'égalité $\mathbf{1}^\top\mathbf{r} = \sum_{i=1}^n r^{(i)} = 0$ est vérifiée pour tout ajustement des moindres carrés comportant une ordonnée à l'origine.

<!--en:1037f102-->
::: {.slide title="Pourquoi l'apprentissage profond utilise plutôt la SGD par mini-lots"}

<!--en:433872aa-->
[De la solution analytique à l'optimisation itérative]{.kicker}

<!--en:92d06aa5-->
- **Coût cubique en nombre de paramètres ($O(nd^2 + d^3)$) :** pour $d = 10^8$ paramètres, stocker une matrice de Gram $d \times d$ exigerait $40\text{ petabytes}$ de mémoire vive.

<!--en:74092151-->
- **Redondance du jeu de données ($n \gg |\mathcal{B}|$) :** la descente de gradient sur lot complet parcourt les $n = 10^7$ exemples avant d'avancer d'un pas, alors que $|\mathcal{B}| = 64$ exemples aléatoires indiquent déjà presque la même direction de descente.

<!--en:75bff399-->
- **Modèles profonds sans solution analytique :** l'entropie croisée et les couches cachées non linéaires n'admettent aucune équation normale explicite.

<!--en:ec5f0e38-->
::: {.slide title="Mécanisme de la descente de gradient stochastique par mini-lots"}

<!--en:f067ead7-->
[La règle de mise à jour de référence]{.kicker}

<!--en:e9cb879b-->
- **Correction guidée par l'erreur :** chaque exemple $i \in \mathcal{B}_t$ tire $\mathbf{w}$ selon $-\mathbf{x}^{(i)}$ proportionnellement à son résidu $r^{(i)} = \hat{y}^{(i)} - y^{(i)}$.

<!--en:92995534-->
- **Estimateur sans biais :** l'échantillonnage uniforme assure $\mathbb{E}[\nabla L_{\mathcal{B}_t}] = \nabla L$ avec une erreur type $\propto 1/\sqrt{|\mathcal{B}|}$ ; $(\mathbf{w}, b)$ sont des *paramètres* appris tandis que $(\eta, |\mathcal{B}|)$ sont des *hyperparamètres*.

<!--en:aca87dd4-->
::: {.slide title="Boule de bruit du gradient et échelle du taux d'apprentissage"}

<!--en:ae9d4454-->
[Dynamique stochastique]{.kicker}

<!--en:a0b4445f-->
Même au minimiseur empirique exact $\hat{\mathbf{w}}$ où le gradient complet vérifie $\nabla L(\hat{\mathbf{w}}) = \mathbf{0}$, les exemples individuels bruités conservent des résidus non nuls $r^{(i)} \neq 0$ :

<!--en:36fdc64a-->
- **Descente sur lot complet (en noir) :** calcule le gradient exact sur les $n$ exemples à chaque pas et progresse régulièrement à travers les lignes de niveau elliptiques jusqu'à $\hat{\mathbf{w}}$.

<!--en:bb83bc42-->
- **SGD par mini-lots (en couleur) :** descend rapidement en $n / |\mathcal{B}|$ pas économiques par époque, puis fluctue indéfiniment dans une **boule de bruit** finale autour de $\hat{\mathbf{w}}$ :
  $$\mathbb{E}\bigl[\|\mathbf{w}_t - \hat{\mathbf{w}}\|_2^2\bigr] \propto \frac{\eta\,\sigma^2}{|\mathcal{B}|}$$

<!--en:2f1571a1-->
- **Contrôle du rayon :** diviser $\eta$ par quatre (panneau de droite) ou multiplier $|\mathcal{B}|$ par quatre réduit de moitié le rayon de la boule de bruit ; faire décroître $\eta_t \to 0$ assure la convergence vers $\hat{\mathbf{w}}$.

<!--en:93fa4585-->
::: {.slide title="Vectorisation : boucles Python contre noyaux matriciels"}

<!--en:4a0103de-->
[Performances système]{.kicker}

<!--en:8e9180bf-->
- **Suppression du surcoût d'ordonnancement :** une boucle Python paie 1000 fois la latence de l'interpréteur et du lancement de noyau, tandis que `X @ w + b` lance un unique noyau BLAS/GPU compilé (penser à synchroniser les flux GPU asynchrones lors du chronométrage).

<!--en:66f50582-->
::: {.slide title="Fondement probabiliste : le modèle de bruit gaussien"}

<!--en:e113601a-->
[Pourquoi l'erreur quadratique ?]{.kicker}

<!--en:51d21ae0-->
En 1809, Gauss s'est demandé quelle distribution de probabilité des erreurs de mesure $\epsilon$ faisait des moindres carrés l'estimation de paramètres la plus probable :

<!--en:4d9e2c78-->
- **Bruit gaussien additif ($y = \mathbf{w}^\top \mathbf{x} + b + \epsilon$ avec $\epsilon \sim \mathcal{N}(0, \sigma^2)$) :**
  $$p(y \mid \mathbf{x}; \mathbf{w}, b) = \frac{1}{\sqrt{2\pi\sigma^2}} \exp\Bigl(-\frac{(y - \mathbf{w}^\top \mathbf{x} - b)^2}{2\sigma^2}\Bigr)$$

<!--en:4425bea4-->
- **Dispersion normale homoscédastique :** chaque densité conditionnelle $p(y \mid \mathbf{x})$ est une courbe en cloche gaussienne centrée sur la droite de régression $\mathbf{w}^\top\mathbf{x} + b$ d'écart-type constant $\sigma$.

<!--en:4f363537-->
- **Queues quadratiques légères :** comme $(y - \hat{y})^2$ figure dans $\exp(-\cdot / 2\sigma^2)$, un résidu à $5\sigma$ possède une densité égale à $e^{-12.5} \approx 4 \times 10^{-6}$ fois celle du sommet.

<!--en:0c9d61a6-->
::: {.slide title="Le maximum de vraisemblance gaussien conduit aux moindres carrés"}

<!--en:7467c2a2-->
[Établissement statistique]{.kicker}

<!--en:73e52668-->
Pour $n$ observations indépendantes $\{(\mathbf{x}^{(i)}, y^{(i)})\}_{i=1}^n$, la vraisemblance conditionnelle du jeu de données se factorise en $\prod_{i=1}^n p(y^{(i)} \mid \mathbf{x}^{(i)}; \mathbf{w}, b)$. Maximiser la vraisemblance équivaut à minimiser la log-vraisemblance négative (LVN) :

<!--en:707bbd16-->
- **Invariance par rapport à $\sigma^2$ :** le premier terme $\frac{n}{2}\log(2\pi\sigma^2)$ est une constante indépendante de $(\mathbf{w}, b)$.

<!--en:7b598a7e-->
- **Équivalence exacte :** le second terme vaut $\frac{n}{\sigma^2} L(\mathbf{w}, b)$, soit la perte empirique d'erreur quadratique multipliée par la constante strictement positive $n / \sigma^2$.

<!--en:6c234556-->
**Principe de perte par maximum de vraisemblance :** minimiser la perte d'erreur quadratique fournit exactement l'estimateur du maximum de vraisemblance $(\hat{\mathbf{w}}_{\textrm{MLE}}, \hat{b}_{\textrm{MLE}})$ sous bruit gaussien additif homoscédastique, quelle que soit la variance du bruit $\sigma^2$.

<!--en:c5f5b271-->
::: {.slide title="Concevoir des fonctions de perte à partir d'autres lois de bruit"}

<!--en:dc6329d9-->
[Au-delà du bruit gaussien]{.kicker}

<!--en:efe7a1c2-->
Remplacer la densité de bruit gaussien $p(\epsilon) \propto \exp(-l(\epsilon))$ permet d'établir systématiquement des pertes de régression robustes ou adaptées au domaine via $-\log p(y \mid \mathbf{x})$ :

<!--en:c7196f25-->
- **Bruit de Laplace $\to$ erreur absolue $\ell_1$ :** des queues exponentielles lourdes $p(\epsilon) = \frac{1}{2\tau}e^{-|\epsilon|/\tau}$ donnent $l(\hat{y}, y) = |\hat{y} - y|$, dont le sous-gradient $\operatorname{sign}(\hat{y} - y) \in \{\pm 1\}$ borne l'attraction exercée par toute valeur aberrante.

<!--en:33325d51-->
- **Perte de Huber (lisse et robuste) :** raccorde une cuvette quadratique $\frac{1}{2}r^2$ pour les petits résidus ($|r| \leq \delta$) à des pentes linéaires $\delta(|r| - \delta/2)$ pour les grands résidus ($|r| > \delta$).

<!--en:094347f1-->
- **Comptages de Poisson ($y \in \{0, 1, \ldots\}$) :** modéliser le taux par $\log \nu(\mathbf{x}) = \mathbf{w}^\top\mathbf{x} + b$ conduit à la log-vraisemblance négative convexe $l = \nu(\mathbf{x}) - y\log\nu(\mathbf{x})$.

<!--en:b0e2814e-->
::: {.slide title="La régression linéaire vue comme un réseau de neurones monocouche"}

<!--en:5491dcb0-->
[Pont vers l'apprentissage profond]{.kicker}

<!--en:993159c2-->
Dans le langage des réseaux de neurones, la régression linéaire se réduit à un unique neurone artificiel, soit une **couche entièrement connectée (couche dense)** à $d$ entrées et $1$ unité linéaire de sortie :

<!--en:503cf8b6-->
- **Couche d'entrée ($x_1, \ldots, x_d$) :** contient les $d$ coordonnées brutes de caractéristiques (non comptée dans la profondeur en couches car dépourvue de paramètres ajustables).

<!--en:4931dcb8-->
- **Poids synaptiques et sortie ($o_1$) :** chaque nœud d'entrée $x_j$ est relié au nœud de sortie $o_1$ par le poids $w_j$, calculant $o_1 = \sum_{j=1}^d w_j x_j + b$.

<!--en:b263a641-->
- **Pourquoi empiler des couches par la suite :** composer plusieurs couches affines sans non-linéarité se réduit à une unique application affine ; insérer des fonctions d'activation terme à terme dans le chapitre sur les perceptrons multicouches ouvre la voie à l'approximation universelle.

<!--en:bae3fa0a-->
::: {.slide title="Vérification des acquis : orthogonalité, boules de bruit et vraisemblance"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:bc0b0d8f-->
Résoudre ces trois questions à partir des premiers principes avant d'examiner les solutions :

<!--en:28805c1b-->
1. **Résidus de somme nulle :** pourquoi les résidus $r^{(i)} = \hat{y}^{(i)} - y^{(i)}$ de *tout* ajustement des moindres carrés comportant un biais $b$ vérifient-ils $\sum_{i=1}^n r^{(i)} = 0$ ?

<!--en:bc66f459-->
2. **Taille du lot et boule de bruit :** en faisant passer la taille du lot d'un mini-lot de $|\mathcal{B}| = 32$ à $|\mathcal{B}| = 128$ à taux d'apprentissage fixé $\eta$, comment évolue la distance quadratique stationnaire $\mathbb{E}[\|\mathbf{w}_t - \hat{\mathbf{w}}\|_2^2]$, et quel taux d'apprentissage rétablit la boule de bruit initiale ?

<!--en:179659b0-->
3. **Rapport de vraisemblance d'une valeur aberrante :** sous un bruit d'échelle unité, combien de fois un résidu $\epsilon = 10$ est-il moins vraisemblable qu'un résidu $\epsilon = 1$ sous $\mathcal{N}(0, 1)$ par rapport à la loi de Laplace $p(\epsilon) = \frac{1}{2}e^{-|\epsilon|}$ ?

<!--en:557b98b6-->
**Réponses :**

<!--en:e4ed34ca-->
1. La matrice de design augmentée $\tilde{\mathbf{X}} = [\mathbf{X}, \mathbf{1}]$ contient la colonne constante $\mathbf{1}$, si bien que les équations normales $\tilde{\mathbf{X}}^\top\mathbf{r} = \mathbf{0}$ imposent $\mathbf{1}^\top\mathbf{r} = \sum_{i=1}^n r^{(i)} = 0$.

<!--en:dbbab666-->
2. Comme $\mathbb{E}[\|\mathbf{w}_t - \hat{\mathbf{w}}\|_2^2] \propto \eta / |\mathcal{B}|$, quadrupler $|\mathcal{B}|$ divise la distance quadratique par $4\times$ (réduisant de moitié le rayon de la boule) ; porter linéairement le taux d'apprentissage à $4\eta$ rétablit le rapport initial $\eta / |\mathcal{B}|$.

<!--en:a007591a-->
3. Rapport gaussien : $e^{-(10^2 - 1^2)/2} = e^{-49.5} \approx 3 \times 10^{-22}$ (pratiquement impossible, forçant la droite à basculer). Rapport de Laplace : $e^{-(10 - 1)} = e^{-9} \approx 1.2 \times 10^{-4}$ (rare mais plausible, si bien que la pente ignore la valeur aberrante).

<!--en:ba43a2dd-->
::: {.slide title="Résumé et points clés"}

<!--en:d018528e-->
[Résumé]{.kicker}

<!--en:d8eae15c-->
| Concept | Forme mathématique | Coût de calcul / échelle | Rôle et enseignement pratique |

<!--en:be3ea6ce-->
| **Modèle affine** | $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b = \tilde{\mathbf{X}}\tilde{\mathbf{w}}$ | $O(nd)$ opérations par passage complet sur le jeu de données | Unique couche entièrement connectée ; le biais $b$ libère l'hyperplan de l'origine |

<!--en:efb15270-->
| **Perte d'erreur quadratique** | $L(\mathbf{w}, b) = \frac{1}{2n}\|\mathbf{X}\mathbf{w} + b - \mathbf{y}\|_2^2$ | Réduction en $O(n)$ sur les résidus | EMV exact sous bruit $\mathcal{N}(0, \sigma^2)$ ; sensible aux valeurs aberrantes à queues lourdes |

<!--en:1d045464-->
| **Équations normales** | $\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}}\hat{\tilde{\mathbf{w}}} = \tilde{\mathbf{X}}^\top\mathbf{y}$ | $O(nd^2 + d^3)$ via QR/SVD (`lstsq`) | Projection orthogonale de $\mathbf{y}$ sur $\operatorname{col}(\tilde{\mathbf{X}})$ ; impraticable à grand $d$ |

<!--en:f3d0a309-->
| **SGD par mini-lots** | $\tilde{\mathbf{w}} \leftarrow \tilde{\mathbf{w}} - \frac{\eta}{|\mathcal{B}|}\tilde{\mathbf{X}}_{\mathcal{B}}^\top(\tilde{\mathbf{X}}_{\mathcal{B}}\tilde{\mathbf{w}} - \mathbf{y}_{\mathcal{B}})$ | $O(|\mathcal{B}|d)$ opérations par pas, indépendant de $n$ | Gradient sans biais de variance $\propto 1/|\mathcal{B}|$ ; converge dans une boule $\propto \eta/|\mathcal{B}|$ |

<!--en:8d329c26-->
| **Variantes robustes** | $\ell_1$ : $\|\hat{\mathbf{y}} - \mathbf{y}\|_1 / n$ ; Huber $l_\delta$ | $O(|\mathcal{B}|d)$ par pas de sous-gradient | Issue de l'EMV de Laplace ; borne à $\pm 1$ la contribution de toute valeur aberrante |
