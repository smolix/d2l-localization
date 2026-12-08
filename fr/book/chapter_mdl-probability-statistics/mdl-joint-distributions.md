<!--en:56381601-->
# Lois conjointes et transformations

<!--en:2474da82-->
Dans la :numref:`sec_mdl-random_variables`, nous avions réduit notre fléchette lancée sur une cible de rayon $1$ à un unique nombre : sa distance $R$ au centre, de densité $2r$. En réalité, une fléchette atterrit en un point muni à la fois d'une abscisse $X$ et d'une ordonnée $Y$. La plupart des grandeurs que nous modélisons en apprentissage automatique se présentent ainsi par groupes. Une image comporte des milliers de pixels dont les valeurs dépendent les unes des autres, et tout problème d'apprentissage supervisé associe une entrée à une cible. Connaître la densité de chaque variable prise isolément ne suffit pas, car des densités séparées ne disent rien de la façon dont les variables évoluent conjointement.

<!--en:15bbcff8-->
Deux questions nous guident tout au long de cette section. La première porte sur ce qu'une variable nous apprend au sujet d'une autre. Si la fléchette atterrit près du sommet de la cible, en $Y=0.9$, alors $X$ doit se situer à moins de $0.44$ de l'axe vertical central ; observer $Y$ nous renseigne donc indéniablement sur $X$. Pourtant, fait surprenant, nous verrons que notre meilleure estimation ponctuelle de $X$ demeure $0$ quelle que soit la valeur de $Y$, et que la covariance entre les deux coordonnées est nulle. Dépendance, prévisibilité et corrélation sont trois notions distinctes, et la densité conjointe du couple est indispensable pour les démêler. La seconde question porte sur ce qu'il advient d'une densité lorsque nous transformons une variable aléatoire, comme lorsqu'une couche de réseau de neurones agit sur son entrée ou qu'un échantillonneur remodèle un bruit uniforme. Nous avons déjà vu que la distance de la fléchette au centre peut être simulée sous la forme $R=\sqrt U$ à partir d'une variable uniforme $U$, et que le passage à la racine carrée transforme une densité plate en la densité linéaire $2r$. Manifestement, une transformation ne se contente pas de renommer l'axe d'une densité.

<!--en:b591a8fe-->
Trois résultats établis dans cette section joueront un rôle prépondérant dans la suite du livre : la formule de la variance totale (:eqref:`eq_mdl-tower`), l'espérance conditionnelle comme meilleur prédicteur au sens de l'erreur quadratique (:eqref:`eq_mdl-best_predictor`) et la formule de changement de variables (:eqref:`eq_mdl-cov_density`). La matrice de covariance ainsi que la remarque géométrique interprétant une corrélation comme un cosinus peuvent être laissées de côté en première lecture.

<!--en:e6724ecb-->
## Densités conjointes et conditionnelles

<!--en:a253ea56-->
Tout ce que nous pouvons souhaiter savoir sur un couple de variables aléatoires continues est résumé par une unique fonction de deux arguments. Définissons cette fonction, puis voyons comment en extraire trois grandeurs essentielles : la loi d'une coordonnée prise isolément, la loi d'une coordonnée une fois l'autre observée, et la moyenne de l'une sachant l'autre, qui est précisément ce qu'estime un modèle de régression.

<!--en:1debf484-->
### Densités conjointes et marginales

<!--en:fcbb61a4-->
Tout comme une densité unidimensionnelle mesure une probabilité par unité de longueur sur de petits intervalles, son analogue bidimensionnel mesure une probabilité par unité d'aire sur de petits carrés. La *densité conjointe* $p_{X,Y}$ d'un couple $(X,Y)$ exprime la probabilité d'atterrir dans un petit carré de côté $\epsilon$ situé en $(x,y)$ comme approximativement égale au produit de son aire par la densité,

<!--en:cd5b1892-->
Comme en dimension un, le pavage d'un domaine $\mathcal D$ du plan par de tels carrés conduit à la propriété que nous prenons pour définition formelle : $p_{X,Y}\ge0$ et $P((X,Y)\in\mathcal{D})=\iint_{\mathcal{D}} p_{X,Y}(x,y)\,dx\,dy$, de sorte que le volume total sous la densité conjointe sur le plan entier vaut $1$. Pour $n$ variables, la même définition s'étend à l'aide de pavés de dimension $n$ et d'intégrales $n$-uples.

<!--en:ef023486-->
Pour notre fléchette, toutes les régions du disque unité sont équiprobables et la cible est d'aire $\pi$, si bien que la densité conjointe vaut $p_{X,Y}(x,y)=1/\pi$ à l'intérieur du disque et $0$ à l'extérieur. Remarquons que, bien que cette densité soit constante sur le disque, elle ne peut pas s'écrire comme le produit d'une fonction de $x$ par une fonction de $y$ : le bord circulaire de la cible lie les deux coordonnées entre elles.

<!--en:00669453-->
Bien souvent, nous connaissons une densité conjointe alors que seule nous intéresse la loi d'une coordonnée prise isolément, appelée sa *loi marginale*. Une fine bande verticale $X\in[x,x+\epsilon]$ a une probabilité voisine de $\epsilon\,p_X(x)$. En découpant cette bande en petits carrés le long de $y$ et en additionnant leurs probabilités, nous obtenons

<!--en:7811ed48-->
En simplifiant par un facteur $\epsilon$ et en reconnaissant dans la somme restante une somme de Riemann en $y$, il vient

<!--en:07fa231a-->
Autrement dit, la densité marginale en $x$ s'obtient en intégrant la densité conjointe le long de la bande verticale d'abscisse $x$, comme l'illustre la :numref:`fig_mdl-prob-marginal` : nous *intégrons* simplement par rapport à la variable dont nous n'avons pas besoin. Pour la fléchette, la bande verticale en $x$ traverse la cible de $-\sqrt{1-x^2}$ à $\sqrt{1-x^2}$, ce qui donne

<!--en:04bde322-->
qui décrit un demi-cercle. En guise de vérification rapide, $\int_{-1}^1\sqrt{1-x^2}\,dx$ représente l'aire d'un demi-disque unité, soit $\pi/2$, de sorte que l'intégrale de $p_X$ vaut bien $1$. Bien que la densité conjointe soit plate, la densité marginale est incurvée : une bande verticale passant par le milieu de la cible est plus longue qu'une bande proche du bord.

<!--en:73138f70-->
![Une densité conjointe continue $p_{X,Y}(x,y)$ représentée par ses lignes de niveau, avec une bande verticale en $x$ mise en évidence. L'intégration de la densité conjointe le long de cette bande, sur tout $y$, fournit la hauteur de la densité marginale $p_X(x)$ tracée le long de l'axe des $\mathit{x}$ ci-dessous. Le balayage de la bande suivant $x$ décrit toute la densité marginale.](../img/mdl-prob-marginal.svg)

<!--en:7a29a033-->
### Densités conditionnelles et indépendance

<!--en:72fa3869-->
Une fois observé l'événement $Y=y$, comment notre densité pour $X$ doit-elle évoluer ? Pour des variables discrètes, la réponse est simplement $P(X=x\mid Y=y)=P(X=x,Y=y)/P(Y=y)$. Avec des densités continues, toutefois, cette formule divise zéro par zéro puisque $P(Y=y)=0$. L'issue repose sur le même passage à la limite que celui qui a servi à définir la densité : nous conditionnons par rapport à une fine bande horizontale $Y\in[y,y+\epsilon]$, dont la probabilité est strictement positive, puis nous faisons tendre l'épaisseur de la bande vers zéro. En appliquant notre approximation par petits carrés au numérateur et la règle à une variable au dénominateur, nous obtenons

<!--en:91106c9f-->
À l'intérieur de la bande, la probabilité d'un petit intervalle en $x$ vaut sa longueur $\epsilon$ multipliée par $p_{X,Y}(x,y)/p_Y(y)$. Ce quotient représente la probabilité par unité de longueur de $X$ sachant $Y=y$, ce qui nous conduit à définir la *densité conditionnelle* par

<!--en:87c8fc54-->
Pour tout $y$ fixé vérifiant $p_Y(y)>0$, il s'agit bien d'une densité valide en $x$ : elle est positive et, d'après la règle de marginalisation (:eqref:`eq_mdl-marginal`), son intégrale vaut $p_Y(y)/p_Y(y)=1$. Géométriquement, nous découpons la densité conjointe suivant la droite horizontale $Y=y$ et renormalisons cette section transversale pour lui conférer une aire unité. Pour la fléchette, la droite horizontale $Y=y$ coupe la cible suivant la corde $[-\sqrt{1-y^2},\sqrt{1-y^2}]$, d'où

<!--en:2d9b9396-->
Sachant $Y=y$, l'abscisse $X$ suit une loi uniforme sur la corde située à la hauteur $y$. Comme cette corde rétrécit à mesure que $|y|$ augmente, l'observation de $Y$ modifie la loi de $X$.

<!--en:edaa42ce-->
En réarrangeant l':eqref:`eq_mdl-cond_density`, nous obtenons la *règle de décomposition en produit* $p_{X,Y}(x,y)=p_{X\mid Y}(x\mid y)\,p_Y(y)$. En écrivant la densité conjointe des deux manières, $p_{X\mid Y}\,p_Y=p_{Y\mid X}\,p_X$, puis en résolvant en $p_{X\mid Y}$, il vient la *formule de Bayes pour les densités*,

<!--en:123add04-->
Tout comme le théorème de Bayes dans le cas discret à la :numref:`sec_prob`, cette identité convertit un modèle décrivant la génération de $Y$ à partir de $X$ en une loi sur $X$ après observation de $Y$.

<!--en:ba1fbb35-->
Dans le cas particulier où l'observation de $Y$ n'apporte aucune information nouvelle sur $X$, c'est-à-dire où $p_{X\mid Y}(x\mid y)=p_X(x)$ dès que $p_Y(y)>0$, nous disons que les deux variables sont *indépendantes* et nous notons $X\perp Y$. D'après la règle du produit, l'indépendance équivaut à la factorisation de la densité conjointe, $p_{X,Y}(x,y)=p_X(x)\,p_Y(y)$ (à des ensembles de probabilité nulle près) : il suffit de multiplier par $p_Y(y)$ dans un sens et de diviser par elle dans l'autre.

<!--en:f9d096af-->
Intuitivement, l'indépendance signifie que la densité conditionnelle de $X$ reste la même fonction de $x$, avec la même position et la même forme, à chaque hauteur $y$. Considérons la densité conjointe $p_{X,Y}(x,y)=4xy$ sur le carré unité $[0,1]^2$. Sa marginale vaut $p_Y(y)=\int_0^1 4xy\,dx=2y$, ce qui donne $p_{X\mid Y}(x\mid y)=4xy/(2y)=2x$ indépendamment de $y$, d'où $X\perp Y$. La fléchette illustre la situation opposée : sa densité conditionnelle est uniforme pour tout $y$, mais elle est portée par une corde dont la longueur dépend de $y$.

<!--en:7ed1524b-->
Comme le montre la :numref:`fig_mdl-prob-conditional-slice`, partager la même forme ne suffit pas à garantir l'indépendance. Pour un couple corrélé, les densités conditionnelles à trois hauteurs distinctes possèdent la même forme mais des centres décalés, si bien que le couple est dépendant ; ce n'est que lorsque la densité conjointe se factorise que les trois coupes se superposent exactement.

<!--en:58117802-->
![Conditionner revient à découper en tranches. À gauche : une densité conjointe munie de trois coupes horizontales en $y_0=-1,0,1$. À droite : chaque coupe renormalisée à une aire unité donne la densité conditionnelle $p(x\mid y_0)$. En haut : un couple corrélé ; les trois lois conditionnelles partagent la même forme mais ont des centres décalés, de sorte que la loi conditionnelle dépend de $y_0$ et que le couple est dépendant. En bas : un couple dont la densité conjointe se factorise ; les trois lois conditionnelles coïncident, ce qui caractérise l'indépendance.](../img/mdl-prob-conditional-slice.svg)

<!--en:3f2fe5b1-->
L'indépendance fournit également une formule élégante pour la densité d'une somme. Lorsque $X\perp Y$, le couple $(X,X+Y)$ admet pour densité conjointe $p_X(x)\,p_Y(s-x)$ au point $(x,s)$, et l'intégration par rapport à $x$ via l':eqref:`eq_mdl-marginal` donne le *produit de convolution* $p_{X+Y}(s)=\int p_X(x)\,p_Y(s-x)\,dx$.

<!--en:10cd18d3-->
### Espérance conditionnelle

<!--en:582e3abf-->
Un modèle de régression prédit une cible à partir d'une entrée. Par souci de cohérence avec la sous-section précédente, nous conservons $X$ pour désigner la cible et $Y$ pour l'entrée observée (alors que le corps du livre adopte la convention inverse). L'entraînement avec la perte quadratique recherche une fonction $h$ qui rende $\mathbb{E}[(X-h(Y))^2]$ aussi petit que possible. Quelle est la meilleure fonction ? À l'intérieur de toute fine bande $Y\approx y$, le modèle doit prédire un unique nombre pour toute une distribution de cibles possibles. Or, pour toute variable aléatoire $X$, la constante $c$ qui en est la plus proche en distance quadratique moyenne est son espérance $\mu_X$, puisque le développement du carré autour de $\mu_X$ donne $\mathbb{E}[(X-c)^2]=\textrm{Var}(X)+(\mu_X-c)^2$. Cela suggère de prédire la moyenne de $X$ à l'intérieur de chaque bande. En conséquence, l'*espérance conditionnelle* de $X$ sachant $Y=y$ est définie comme la moyenne de la densité conditionnelle,

<!--en:5a4ecc3d-->
Il s'agit tout simplement de la moyenne de $X$ parmi toutes les réalisations vérifiant $Y=y$. Lorsque $y$ varie, $\mathbb{E}[X\mid Y{=}y]$ décrit une fonction de $y$ ; évaluée en la variable aléatoire $Y$, elle devient une variable aléatoire $\mathbb{E}[X\mid Y]$ qui ne dépend que de $Y$. La même moyenne par bande définit $\mathbb{E}[g(X,Y)\mid Y{=}y]=\int g(x,y)\,p_{X\mid Y}(x\mid y)\,dx$ pour toute fonction $g$. Comme un facteur $h(Y)$ est constant à l'intérieur de chaque bande, il sort directement de l'espérance conditionnelle :

<!--en:2859c454-->
De même, la dispersion de $X$ au sein d'une bande est mesurée par la *variance conditionnelle* $\textrm{Var}(X\mid Y)=\mathbb{E}[X^2\mid Y]-(\mathbb{E}[X\mid Y])^2$, qui n'est autre que la formule de König-Huygens établie dans la :numref:`sec_mdl-random_variables`, appliquée à l'intérieur de chaque bande.

<!--en:f7bad574-->
Intuitivement, moyenner les moyennes par bande doit redonner la moyenne globale, et la variance globale doit se décomposer en la dispersion moyenne à l'intérieur des bandes augmentée de la dispersion entre les bandes. Ces deux affirmations sont exactes, et la seconde s'avère particulièrement féconde.

<!--en:9035992c-->
**Proposition (formules de l'espérance totale et de la variance totale).** *Soient $X,Y$ admettant une densité conjointe, avec $X$ de variance finie (pour des couples discrets, les mêmes identités valent en remplaçant les intégrales par des sommes). Alors*

<!--en:5037c2b1-->
**Démonstration.** Pour la première identité, appelée *propriété d'emboîtement* (tower property), explicitons l'espérance intérieure et appliquons la règle du produit $p_{X\mid Y}(x\mid y)\,p_Y(y)=p_{X,Y}(x,y)$ afin de réassembler les bandes en la densité conjointe :

<!--en:957b0169-->
Les valeurs de $y$ telles que $p_Y(y)=0$, où la densité conditionnelle n'est pas définie, ne contribuent ni à un membre ni à l'autre car $Y$ y tombe avec probabilité nulle. Le même calcul en remplaçant $x$ par $g(x,y)$ donne $\mathbb{E}\bigl[\mathbb{E}[g(X,Y)\mid Y]\bigr]=\mathbb{E}[g(X,Y)]$. Pour la seconde identité, développons chacun des deux termes du membre de droite. En appliquant la propriété d'emboîtement à $X^2$, il vient

<!--en:a167c9e7-->
En appliquant l'identité $\textrm{Var}(Z)=\mathbb{E}[Z^2]-(\mathbb{E}[Z])^2$ (:numref:`sec_mdl-random_variables`) à la variable aléatoire $\mathbb{E}[X\mid Y]$, dont l'espérance vaut $\mathbb{E}[X]$ d'après la propriété d'emboîtement, nous obtenons

<!--en:486712b7-->
En additionnant les deux lignes, le terme intermédiaire $\mathbb{E}[(\mathbb{E}[X\mid Y])^2]$ s'élimine et il reste $\mathbb{E}[X^2]-\mathbb{E}[X]^2=\textrm{Var}(X)$. $\blacksquare$

<!--en:8c199b27-->
La seconde identité est souvent surnommée *loi d'Ève* (Eve's law), d'après l'alternance des initiales E, V, V, E dans son membre de droite. Elle scinde la variance totale de $X$ en deux parts : la variance moyenne à l'intérieur de chaque bande, que la connaissance de $Y$ ne pourra jamais éliminer, et la variance des moyennes par bande elles-mêmes, qui représente la fraction expliquée par $Y$. En statistique, cette décomposition sert à attribuer la variabilité des données à différents groupes sous le nom d'analyse de la variance. Comme nous allons le montrer, cette même décomposition tranche également notre problème de régression.

<!--en:1ef63c3b-->
**Proposition (l'espérance conditionnelle est le meilleur prédicteur en erreur quadratique).** *Soit $X$ de variance finie, et soit $h$ une fonction quelconque vérifiant $\mathbb{E}[h(Y)^2]<\infty$. Alors*

<!--en:5a6743c0-->
**Démonstration.** Posons $m(Y)=\mathbb{E}[X\mid Y]$ et décomposons l'erreur de prédiction en deux termes, $X-h(Y)=(X-m(Y))+(m(Y)-h(Y))$. L'élévation au carré produit deux carrés et un double produit, et seul ce terme croisé demande de l'attention. L'espérance du premier carré vaut $\mathbb{E}[\textrm{Var}(X\mid Y)]$ par la propriété d'emboîtement. Quant au terme croisé $2(X-m(Y))(m(Y)-h(Y))$, son espérance conditionnelle est nulle : le facteur $m(Y)-h(Y)$ ne dépend que de $Y$ et sort de la moyenne par bande, laissant $\mathbb{E}[X-m(Y)\mid Y]=m(Y)-m(Y)=0$. Par la propriété d'emboîtement, son espérance globale est donc nulle elle aussi. $\blacksquare$

<!--en:90709fae-->
Examinons les deux termes du membre de droite. Le premier ne dépend nullement de $h$, tandis que le second est positif et s'annule lorsque $h(Y)=\mathbb{E}[X\mid Y]$. Ainsi, l'espérance conditionnelle est le prédicteur optimal au sens de l'erreur quadratique, et aucun prédicteur ne peut atteindre une erreur quadratique moyenne inférieure à la variance moyenne intra-bande. Un réseau entraîné avec la perte quadratique estime donc $\mathbb{E}[\textrm{target}\mid\textrm{input}]$, ce qui correspond exactement à l'interprétation adoptée dans la :numref:`sec_linear_regression` (notée là-bas $\mathbb{E}[y\mid\mathbf x]$).

<!--en:07ca21b7-->
Deux exemples rendent cette décomposition concrète. Revenons d'abord à la fléchette et cherchons à prédire $X$ à partir de $Y$. Sachant $Y=y$, l'abscisse $X$ est uniforme sur une corde symétrique par rapport à $0$, de sorte que $\mathbb{E}[X\mid Y=y]=0$. Une variable uniforme sur un intervalle de demi-largeur $w$ a pour variance $w^2/3$, ce qui donne $\textrm{Var}(X\mid Y=y)=(1-y^2)/3$. Par symétrie, $\mathbb{E}[X^2]=\mathbb{E}[Y^2]=\tfrac12\mathbb{E}[R^2]=\tfrac14$, si bien que la loi d'Ève fournit

<!--en:13234ce1-->
Toute la variance demeure dans le terme inexpliqué. Connaître $Y$ resserre l'intervalle des valeurs possibles de $X$ sans jamais en déplacer le centre, de sorte que le meilleur prédicteur de $X$ à partir de $Y$ au sens de l'erreur quadratique reste la constante $0$, bien que $X$ et $Y$ soient dépendantes.

<!--en:0dc9e2c4-->
Comme second exemple, tirons une étiquette binaire $Z$ valant $1$ avec probabilité $0.2$ et $0$ avec probabilité $0.8$. Sachant $Z=1$, tirons $X$ selon la loi normale $\mathcal N(3,1)$ de moyenne $3$ et de variance $1$ ; sachant $Z=0$, tirons $X$ selon $\mathcal N(-1,1)$. Ce mélange engendre la densité bimodale représentée dans la :numref:`fig_mdl-prob-pdf-area`. Sa moyenne globale vaut $0.2\cdot3+0.8\cdot(-1)=-0.2$. Au sein de chaque composante, la variance est égale à $1$, d'où $\mathbb{E}[\textrm{Var}(X\mid Z)]=1$. Entre les composantes, $\mathbb{E}[X\mid
Z]$ prend les valeurs $3$ et $-1$, dont la variance vaut $0.2\cdot0.8\cdot(3-(-1))^2=2.56$. La variance totale s'élève donc à $3.56$, et l'étiquette $Z$ en explique $2.56/3.56=72\%$. Sur un échantillon d'un million de tirages, les termes empiriques intra-composante et inter-composantes s'établiront au voisinage de $1$ et $2.56$. Avant d'exécuter le code, posez-vous la question : leur somme coïncidera-t-elle avec la variance empirique seulement de façon approchée, ou exactement ?

<!--en:a52a0cbd-->
Exactement. Chaque terme tombe près de sa valeur théorique ($1$ et $2.56$), avec un bruit d'échantillonnage à la troisième décimale, mais leur somme est égale à la variance empirique à chaque exécution, aux erreurs d'arrondi près sur le dernier chiffre affiché. La loi d'Ève est une identité exacte sur l'échantillon lui-même, dans laquelle les proportions et variances empiriques des groupes jouent le rôle des probabilités et des variances conditionnelles.

<!--en:ff696632-->
## Covariance et corrélation

<!--en:2a06d896-->
L'espérance conditionnelle décrit la manière dont la moyenne de $X$ évolue avec $Y$, ce qui en fait toute une fonction. Bien souvent, nous lui préférons un unique nombre résumé : $X$ et $Y$ ont-elles tendance à prendre simultanément de grandes valeurs, ou l'une tend-elle à être grande lorsque l'autre est petite ? La covariance fournit ce nombre. Elle présente deux limites que la suite de cette section corrige ou met en lumière : elle porte les unités des deux variables, ce que supprime la corrélation, et elle ne détecte que les tendances rectilignes, ce qu'aucun changement d'échelle ne saurait corriger.

<!--en:a98ec867-->
### Covariance

<!--en:726f2b3e-->
La :numref:`sec_prob` a défini la *covariance* comme l'espérance du produit des écarts des deux variables à leurs moyennes respectives. Pour des variables discrètes $X,Y$ prenant les valeurs $(x_i,y_j)$ avec probabilité $p_{ij}$, elle s'écrit

<!--en:84c48a11-->
où la seconde expression s'obtient en développant le produit, tout comme dans la formule de König-Huygens pour la variance. En particulier, $\textrm{Cov}(X,X)=\textrm{Var}(X)$. Dans toute cette section, nous supposons les deux variances finies ; comme $|xy|\le(x^2+y^2)/2$, l'existence de l'espérance de $XY$ est alors garantie.

<!--en:7c52a5eb-->
À titre d'exemple concret, prenons $X\in\{1,3\}$ et $Y\in\{-1,3\}$ munies des probabilités conjointes

<!--en:2b28a8d8-->
pour un paramètre $\theta\in[0,1]$. Nous appellerons ce modèle l'*exemple à quatre cases*. Chaque variable prend ses deux valeurs avec probabilité $\tfrac12$, d'où $\mu_X=2$ et $\mu_Y=1$. L'espérance du produit vaut

<!--en:bc3285a4-->
ce qui donne $\textrm{Cov}(X,Y)=4\theta-2$ : elle vaut $+2$ en $\theta=1$, $-2$ en $\theta=0$ et $0$ en $\theta=\tfrac12$.

<!--en:eb468ba1-->
Pour des variables continues admettant une densité conjointe, la somme cède la place à une intégrale double,

<!--en:2c8bb2ea-->
qui moyenne le produit des écarts par rapport à la densité conjointe. Pour notre fléchette, les deux coordonnées sont de moyenne $0$ et $\textrm{Cov}(X,Y)=\mathbb{E}[XY]=\frac1\pi\iint_{\textrm{disk}}xy\,dx\,dy=0$, car l'intégrande est impaire en $x$ tandis que le disque est symétrique. Pourtant, $X$ et $Y$ sont dépendantes, comme l'a montré le rétrécissement des cordes. La covariance ne recherche qu'une tendance linéaire, or la dépendance circulaire de la fléchette n'en présente aucune ; une covariance nulle n'implique donc pas l'indépendance (la :numref:`sec_prob` en donne un exemple discret, $Y=X^2$). La :numref:`fig_mdl-prob-dart-three-questions` illustre ces deux propriétés sur le disque.

<!--en:28d5f140-->
![Les coordonnées de la fléchette sont dépendantes, mais imprévisibles en moyenne et non corrélées. (a) La corde à la hauteur $Y=0.9$ confine $X$ à $|X|\le0.44$, tandis qu'une corde proche du centre est bien plus longue, si bien que $X$ dépend de $Y$. Chaque corde est centrée en $x=0$ (points verts), d'où $\mathbb{E}[X\mid Y]=0$. (b) Le produit $xy$ est strictement positif sur deux quadrants et strictement négatif sur les deux autres, tous d'aires égales, d'où $\mathrm{Cov}(X,Y)=0$.](../img/mdl-prob-dart-three-questions.svg)

<!--en:e772bdfc-->
La covariance porte également les unités des deux variables. Dans la :numref:`fig_mdl-prob-covariance`, la ligne du bas représente exactement les mêmes tirages que la ligne du haut, mais en exprimant $Y$ en centimes plutôt qu'en dollars. Chaque covariance empirique est multipliée par un facteur $100$, alors qu'aucun des nuages de points ne change de forme. Sans précision des unités, seul le signe d'une covariance a un sens intrinsèque ; le coefficient de corrélation introduit ci-dessous s'affranchit complètement des unités.

<!--en:816b821d-->
![Ligne du haut : nuages de points de couples $(X,Y)$ de covariance réglée respectivement négative, nulle et positive (de gauche à droite), avec $Y$ exprimé en dollars : une covariance négative incline le nuage en bas à droite, une covariance nulle le laisse circulaire, une covariance positive l'incline en haut à droite. Ligne du bas : les mêmes tirages avec $Y$ exprimé en centimes. Chaque covariance empirique est multipliée par $100$, tandis que la corrélation $\rho$ de chaque panneau (dans son coin supérieur) reste inchangée : la valeur absolue de la covariance porte des unités, seul son signe est invariant d'échelle.](../img/mdl-prob-covariance.svg)

<!--en:750af7e0-->
La covariance est linéaire par rapport à chacun de ses arguments. Ajouter une constante décale d'autant la variable et son espérance, de sorte que les translations disparaissent des écarts à la moyenne, tandis que les facteurs multiplicatifs sortent directement : $\textrm{Cov}(cX+d,Y)=c\,\textrm{Cov}(X,Y)$. De même, l'écart à la moyenne d'une somme est la somme des écarts, d'où $\textrm{Cov}(X+Z,Y)=\textrm{Cov}(X,Y)+\textrm{Cov}(Z,Y)$ par linéarité de l'espérance, et les mêmes règles valent pour le second argument. En outre, deux variables indépendantes ont toujours une covariance nulle : dès que la densité conjointe se factorise, l'intégrale double donnant $\mathbb{E}[XY]$ se scinde en $\mathbb{E}[X]\,\mathbb{E}[Y]$.

<!--en:313a8bc3-->
La covariance complète également la formule donnant la variance d'une somme. Posons $\tilde X=X-\mu_X$ et $\tilde Y=Y-\mu_Y$. Par linéarité, $X+Y$ a pour moyenne $\mu_X+\mu_Y$ et donc pour écart à la moyenne $\tilde X+\tilde Y$. En développant $\mathbb{E}[(\tilde X+\tilde Y)^2]=\mathbb{E}[\tilde X^2]+2\,\mathbb{E}[\tilde X\tilde Y]+\mathbb{E}[\tilde Y^2]$, on obtient

<!--en:e96298d3-->
Lorsque $X$ et $Y$ sont indépendantes, la covariance s'annule et les variances s'additionnent simplement.

<!--en:b629c7a5-->
La conséquence la plus importante de cette identité concerne la moyenne d'un grand nombre de tirages. En développant de la même manière le carré d'une somme de $n$ écarts, il vient $\textrm{Var}(\sum_i X_i)=\sum_i\sum_j\textrm{Cov}(X_i,X_j)$. Supposons que $X_1,\ldots,X_n$ soient indépendantes et de même variance $\sigma^2$. Tous les termes croisés s'annulent, si bien que la somme est de variance $n\sigma^2$, et la multiplication par $c=1/n$ divise cette variance par $n^2$. La moyenne empirique $\bar X_n=\frac1n\sum_{i=1}^n X_i$ a par conséquent pour variance

<!--en:863fd8b9-->
Moyenner $n$ tirages indépendants divise la variance par $n$ et l'écart-type par $\sqrt n$ : pour diviser par deux l'erreur typique, il faut quatre fois plus de tirages. Cette loi d'échelle en $\sigma/\sqrt n$ sous-tend toute estimation de *Monte-Carlo*, où une moyenne d'échantillons simulés remplace une espérance (:numref:`subsec_mdl-monte-carlo`). Pour notre fléchette, la distance moyenne sur $n$ lancers indépendants est de variance $1/(18n)$, de sorte que $556$ fléchettes suffisent à ramener son écart-type à $0.01$. Notons que cette vitesse en $\sigma/\sqrt n$ requiert une variance finie. La *loi des grands nombres* elle-même, qui affirme que $\bar X_n$ converge vers l'espérance, n'exige qu'une espérance finie (:numref:`sec_mdl-statistics`). La loi de Cauchy ne possède ni l'une ni l'autre, et la moyenne de ses tirages ne se stabilise jamais, aussi grand que devienne $n$.

<!--en:41986c8e-->
### Corrélation

<!--en:e20db842-->
Savoir si la covariance $4\theta-2$ de notre exemple à quatre cases doit être jugée élevée dépend des unités de $X$ et de $Y$. Pour éliminer les unités, nous divisons par le produit des deux écarts-types, qui porte exactement les mêmes unités. Le *coefficient de corrélation* est défini par

<!--en:ede3a592-->
La :numref:`sec_prob` affirmait que $\rho$ est toujours compris entre $-1$ et $1$. Démontrons cet encadrement et caractérisons précisément les cas d'égalité.

<!--en:f64523fb-->
**Proposition (encadrement de la corrélation).** *Pour toutes variables aléatoires $X,Y$ de variances finies et non nulles, on a $-1\le\rho(X,Y)\le 1$. Il y a égalité si et seulement si $Y=cX+d$ avec probabilité un pour des constantes $c\ne0$ et $d$, avec $\rho=1$ lorsque $c>0$ et $\rho=-1$ lorsque $c<0$.*

<!--en:a6e1aa68-->
**Démonstration.** Une variance étant toujours positive, on a $\textrm{Var}(tX+Y)\ge 0$ pour tout réel $t$. En appliquant la formule de la variance d'une somme et la propriété de changement d'échelle affine, nous obtenons un trinôme du second degré en $t$,

<!--en:b48674cd-->
Un trinôme du second degré à coefficient dominant strictement positif qui reste toujours positif possède au plus une racine réelle ; son discriminant est donc négatif ou nul :

<!--en:537f55d7-->
En divisant les deux membres par $\sigma_X^2\sigma_Y^2$, il vient $\rho^2\le 1$. Si $\rho^2=1$, le discriminant s'annule et le trinôme admet une racine double $t^\star$ vérifiant $\textrm{Var}(t^\star X+Y)=0$. Or une variable aléatoire de variance nulle est constante avec probabilité un, d'où $Y=-t^\star X+d$ avec probabilité un, avec $t^\star\ne0$ puisque $\textrm{Var}(Y)>0$. Réciproquement, si $Y=cX+d$ avec $c\ne0$, alors $\textrm{Cov}(X,Y)=c\,\textrm{Var}(X)$ et $\sigma_Y=|c|\sigma_X$, ce qui donne $\rho=c/|c|=\pm1$. $\blacksquare$

<!--en:527cc035-->
La corrélation mesure à quel point $X$ et $Y$ se resserrent autour d'une droite, ainsi que le signe de la pente de cette droite, mais elle ignore la valeur absolue de cette pente : $Y=0.5X$ et $Y=2X$ vérifient toutes deux $\rho=1$. Dans l'exemple à quatre cases, $\sigma_X=1$ et $\sigma_Y=2$, d'où $\rho=(4\theta-2)/2=2\theta-1$, qui parcourt l'intervalle de $-1$ à $1$ lorsque $\theta$ varie de $0$ à $1$. La :numref:`fig_mdl-prob-correlation` illustre deux angles morts de $\rho$ : deux nuages de points présentant la même corrélation mais des pentes différentes, et un nuage porté par une parabole dont la corrélation est nulle.

<!--en:e110444f-->
![La corrélation mesure le resserrement et le signe d'une relation linéaire, non sa pente : (a) et (b) ont la même corrélation $\rho\approx0.9$ pour des pentes $0.5$ et $2$. Elle ignore aussi les relations non linéaires : en (c), $Y$ est fonction de $X$ et $\rho\approx0$.](../img/mdl-prob-correlation.svg)

<!--en:0a865223-->
Remarquons que la démonstration ci-dessus n'est autre que la démonstration classique de l'inégalité de Cauchy-Schwarz $|\mathbf u^\top\mathbf v|\le\|\mathbf u\|\,\|\mathbf v\|$, et ce n'est nullement une coïncidence : une corrélation est littéralement un cosinus. Sur l'espace des variables aléatoires centrées de variance finie, l'espérance du produit définit un produit scalaire (en identifiant deux variables lorsqu'elles coïncident avec probabilité un). Pour les variables centrées $\tilde X$ et $\tilde Y$, ce produit scalaire s'écrit $\langle \tilde X,\tilde Y\rangle=\mathbb{E}[\tilde X\tilde Y]=\textrm{Cov}(X,Y)$, la norme induite est l'écart-type $\|\tilde X\|=\sqrt{\mathbb{E}[\tilde X^2]}=\sigma_X$, et la corrélation est le cosinus $\langle \tilde X,\tilde Y\rangle/(\|\tilde X\|\,\|\tilde Y\|)$. Géométriquement, deux variables non corrélées sont orthogonales, et $\rho=\pm1$ signifie qu'elles sont colinéaires.

<!--en:886db974-->
### La matrice de covariance

<!--en:b0501049-->
Lorsque nous suivons simultanément $n$ variables, il existe une covariance pour chaque paire, et la manière naturelle de les organiser consiste à former une matrice. Pour un vecteur aléatoire $\mathbf X=(X_1,\ldots,X_n)^\top$ d'espérance $\boldsymbol\mu$, la *matrice de covariance* est l'espérance du produit dyadique de l'écart à la moyenne par lui-même,

<!--en:36a0bb8b-->
Sa diagonale rassemble les variances individuelles, tandis que les coefficients hors diagonale contiennent les covariances deux à deux. Comme $\textrm{Cov}(X_i,X_j)=\textrm{Cov}(X_j,X_i)$, cette matrice est symétrique. Elle est également semi-définie positive : pour tout vecteur fixé $\mathbf a$, la projection scalaire $\mathbf a^\top\mathbf X=\sum_i a_iX_i$ a pour écart à la moyenne $\mathbf a^\top(\mathbf X-\boldsymbol\mu)$, de sorte que

<!--en:3eb12e1b-->
Autrement dit, la forme quadratique $\mathbf a^\top\boldsymbol\Sigma\,\mathbf a$ n'est autre que la variance des données projetées suivant la direction $\mathbf a$, et une variance est toujours positive. Pour la fléchette, $\boldsymbol\Sigma=\operatorname{diag}(\tfrac14,\tfrac14)$ : ses coordonnées sont non corrélées et de même dispersion. Plus loin dans le livre, les vecteurs propres de $\boldsymbol\Sigma$ apparaîtront comme les directions de l'analyse en composantes principales (:numref:`sec_mdl-svd-low-rank`) ainsi que comme les axes des lignes de niveau elliptiques de la loi normale multivariée (:numref:`sec_mdl-distributions`).

<!--en:e6e593f6-->
## Transformations de variables aléatoires

<!--en:9f747979-->
L'apprentissage automatique transforme sans cesse des variables aléatoires : une fonction d'activation agit sur une pré-activation, un échantillonneur remodèle un bruit uniforme et un flot normalisant déforme une simple gaussienne en une loi de données complexe. Si $X$ admet une densité connue et que nous posons $Y=g(X)$, quelle est la densité de $Y$ ?

<!--en:f2fd984e-->
### La règle en dimension un

<!--en:70961cd6-->
La première idée qui pourrait vous venir à l'esprit, $p_Y(y)=p_X(g^{-1}(y))$, est fausse, et notre fléchette montre déjà pourquoi. Sa distance au centre peut être engendrée par $R=\sqrt U$ avec $U$ uniforme sur $[0,1]$, et pourtant cette transformation change la densité plate de $U$ en la densité inclinée $2r$. La raison en est qu'une transformation conserve la masse de probabilité, et non la hauteur de la densité. Un petit intervalle de largeur $\Delta x$ autour de $x$ porte une probabilité d'environ $p_X(x)\,\Delta x$, et $g$ l'envoie sur un intervalle de largeur d'environ $\Delta y=|g'(x)|\,\Delta x$ autour de $y=g(x)$, qui doit porter la même probabilité :

<!--en:2737084e-->
Partout où $g$ dilate la droite, une même probabilité s'étale sur un intervalle plus large, de sorte que la densité doit s'amincir du facteur d'étirement $|g'(x)|$ ; partout où $g$ comprime la droite, la densité doit s'élever. La :numref:`fig_mdl-prob-change-of-variables` illustre ces deux bandes de même aire pour $Y=e^X$.

<!--en:179dff8f-->
![Changement de variables. Un intervalle de largeur $\Delta x$ sous $p_X$ (en bas) est envoyé par $g$ sur un intervalle de largeur $\Delta y=g'(x)\,\Delta x$ sous $p_Y$ (à gauche). Les deux aires grisées représentent la même probabilité : là où $g$ dilate ($\Delta y>\Delta x$), la densité $p_Y$ doit donc être divisée par le facteur $|g'(x)|$. Ici $X\sim\mathcal N(0,1)$ et $Y=e^X$.](../img/mdl-prob-change-of-variables.svg)

<!--en:08601335-->
**Proposition (changement de variables en dimension un).** *Soit $X$ une variable aléatoire admettant une densité $p_X$ continue sur un intervalle ouvert $I$ tel que $P(X\in I)=1$, et soit $g:I\to\mathbb{R}$ une application continûment dérivable telle que $g'\ne0$ sur $I$, de sorte que $g$ est strictement monotone et bijective sur son image. Alors $Y=g(X)$ admet la densité*

<!--en:c5c32fc8-->
*sur l'intervalle $g(I)$, et $0$ en dehors.*

<!--en:bdb7ea7b-->
**Démonstration.** Supposons d'abord $g$ strictement croissante. Alors $g(X)\le y$ a lieu exactement lorsque $X\le g^{-1}(y)$, de sorte que les fonctions de répartition vérifient $F_Y(y)=F_X(g^{-1}(y))$ pour tout $y\in g(I)$. En dérivant à l'aide de la règle de la chaîne et de la relation $F_X' = p_X$ (:numref:`sec_mdl-random_variables`), nous obtenons $p_Y(y)=p_X(g^{-1}(y))\,\frac{dg^{-1}}{dy}(y)$. Si $g$ est au contraire strictement décroissante, alors $g(X)\le y$ a lieu lorsque $X\ge g^{-1}(y)$, d'où $F_Y(y)=1-F_X(g^{-1}(y))$. Sa dérivée fait apparaître un signe moins qui compense le signe négatif de $dg^{-1}/dy$ ; passer à la valeur absolue couvre d'un coup les deux cas. Dans un cas comme dans l'autre, $F_Y$ est continûment dérivable sur $g(I)$, qui porte toute la probabilité ; d'après le théorème fondamental de l'analyse, sa dérivée est donc une densité de $Y$. $\blacksquare$

<!--en:93dc33ff-->
En termes simples, la nouvelle densité en $y$ est l'ancienne densité évaluée au point envoyé sur $y$, multipliée par le facteur local de compression de l'application réciproque. Comme $dg^{-1}/dy=1/g'(x)$ en $x=g^{-1}(y)$, nous retrouvons exactement le facteur $1/|g'(x)|$ fourni par l'argument d'étirement.

<!--en:8eecd991-->
L'échantillonnage par inversion est un changement de variables, et cette règle restitue immédiatement la densité de la distance de la fléchette à partir de son échantillonneur. Prenons $X=U$ uniforme sur $I=(0,1)$ et $g(u)=\sqrt u$, d'où $g^{-1}(r)=r^2$ et $|dg^{-1}/dr|=2r$. L':eqref:`eq_mdl-cov_density_1d` donne $p_R(r)=1\cdot 2r$, qui est bien la densité de la distance de la fléchette.

<!--en:0c493b73-->
Lorsque $g$ n'est pas injective, plusieurs points d'entrée peuvent être envoyés sur la même sortie $y$, et leurs contributions en probabilité s'additionnent simplement :

<!--en:a4578f88-->
pour les valeurs $y$ possédant un nombre fini d'antécédents vérifiant chacun $g'(x)\ne0$. Pour $Y=X^2$ et $y>0$, les deux antécédents $\pm\sqrt y$ vérifient tous deux $|g'|=2\sqrt y$, de sorte que $p_Y(y)=[p_X(\sqrt y)+p_X(-\sqrt y)]/(2\sqrt y)$. L'hypothèse $g'\ne0$ est réellement indispensable. L'activation ReLU a une dérivée $g'=0$ sur toute la demi-droite négative $(-\infty,0)$, écrasant toute cette masse sur l'unique point $0$ et engendrant un atome ponctuel plutôt qu'une densité pure (exercice :exref:`ex_mdl-random-variables-rectified-gaussian`).

<!--en:de8b3d37-->
À titre d'exemple détaillé, prenons $X\sim\mathcal N(0,1)$ suivant la loi normale centrée réduite de densité $p_X(x)=e^{-x^2/2}/\sqrt{2\pi}$, et posons $Y=e^X$. Ici $g^{-1}(y)=\log y$ et $|dg^{-1}/dy|=1/y$ pour $y>0$, si bien que la formule de changement de variables produit la densité *log-normale*

<!--en:d034beba-->
Le préfacteur $1/y$ est la correction issue du changement de variables. Annuler la dérivée de $\log p_Y(y)=-\log y-\tfrac12(\log y)^2+\textrm{const}$ donne $\log y=-1$, de sorte que la vraie densité culmine en $y=e^{-1}\approx0.368$. À l'inverse, l'expression naïve $p_X(\log y)$ culmine en $y=1$ et n'est même pas une densité valide : en posant $y=e^x$, son aire totale vaut $\int p_X(x)\,e^x\,dx=\mathbb{E}[e^X]=e^{1/2}\approx1.65$ (la mise sous forme canonique donne $x-x^2/2=\tfrac12-\tfrac12(x-1)^2$).

<!--en:c2636c59-->
Le même calcul livre tous les moments $\mathbb{E}[Y^k]=\mathbb{E}[e^{kX}]=e^{k^2/2}$, tous finis. Malgré cela, la queue supérieure $P(Y>t)=P(X>\log t)$ décroît plus lentement que toute exponentielle en $t$. La loi log-normale est donc à queue lourde, tout en possédant, contrairement à la loi de Cauchy, des moments finis à tout ordre.

<!--en:1320db2a-->
Traçons un histogramme de $10^5$ échantillons de $e^X$ aux côtés des deux courbes candidates. Nous savons déjà que la courbe naïve enferme une aire excédentaire de $0.65$ ; avant de regarder la figure, essayez de deviner où se loge cet excédent.

<!--en:329a728b-->
Au bruit d'échantillonnage près, l'histogramme épouse étroitement la densité log-normale, avec un pic situé nettement à gauche de $y=1$, au voisinage de $e^{-1}$. La courbe naïve place le pic au mauvais endroit : comme elle vaut $y$ fois la vraie densité, elle passe sous les données pour $y<1$ et au-dessus pour $y>1$, d'un facteur qui ne cesse de croître dans la queue.

<!--en:79b80949-->
### La règle multivariée

<!--en:81674f5d-->
En plusieurs dimensions, une transformation dilate des aires et des volumes plutôt que des longueurs, de sorte que le facteur d'étirement devient un déterminant. Commençons par le cas le plus simple, une application linéaire $\mathbf Y=\mathbf A\mathbf X$ avec $\mathbf A=\operatorname{diag}(2,3)$. Cette application transforme un carré unité en un rectangle $2\times3$ d'aire $6=\det\mathbf A$. Comme ce rectangle doit porter la même probabilité que le carré initial, la densité de $\mathbf Y$ doit valoir un sixième de celle de $\mathbf X$ au point correspondant : $p_{\mathbf Y}(\mathbf y)=p_{\mathbf X}(\mathbf A^{-1}\mathbf y)/6$.

<!--en:38bbf485-->
Pour une application non linéaire, l'étirement local varie d'un point à l'autre, ce dont rend compte le théorème de changement de variables pour les intégrales multiples (:numref:`sec_mdl-integral_calculus`). Soit $g$ une bijection continûment différentiable entre deux ouverts de $\mathbb{R}^n$, de réciproque continûment différentiable, et notons $J_{g^{-1}}$ la matrice jacobienne des dérivées partielles de la réciproque. Localement, $g^{-1}$ multiplie les volumes par $|\det J_{g^{-1}}|$, de sorte que le changement de variables $\mathbf x=g^{-1}(\mathbf y)$ dans une intégrale sur l'image réciproque d'un domaine $\mathcal D$ donne

<!--en:01b39b8d-->
Posons maintenant $\mathbf Y=g(\mathbf X)$. L'événement $\mathbf Y\in\mathcal D$ coïncide avec l'événement $\mathbf X\in g^{-1}(\mathcal D)$ ; appliquer le théorème avec $f=p_{\mathbf X}$ fournit donc

<!--en:922bb96c-->
L'intégrande du membre de droite est par conséquent la densité de $\mathbf Y$ :

<!--en:72f6d9cf-->
La seconde ligne utilise l'identité $J_{g^{-1}}(\mathbf y)=J_g(\mathbf x)^{-1}$. Faire passer un échantillon à travers $g$ retranche simplement à sa log-densité le logarithme de l'étirement local de volume. Comme $\log|\det(J_2 J_1)| = \log|\det J_1| + \log|\det J_2|$, une composition d'applications retranche la somme de leurs log-déterminants. C'est précisément par ce mécanisme que les *flots normalisants* calculent des vraisemblances exactes : ils empilent des couches inversibles dont les log-déterminants sont peu coûteux à évaluer :cite:`rezende2015variational`, et la :numref:`sec_mdl-continuous-normalizing-flows` en construit un dont les couches sont les pas d'une équation différentielle. L'exercice :exref:`ex_mdl-random-variables-affine-coupling` implémente de zéro une couche de couplage.

<!--en:7014b062-->
Notre fléchette offre une dernière illustration. Décrivons sa position en coordonnées polaires, à savoir la distance $R$ et l'angle $\Theta$, via $(x,y)=(r\cos\theta,r\sin\theta)$. Le déterminant jacobien de cette application de $(r,\theta)$ vers $(x,y)$ vaut $\cos\theta\cdot r\cos\theta-(-r\sin\theta)\sin\theta=r$, si bien que la règle multivariée donne

<!--en:592f35e2-->
La densité conjointe se factorise nettement. L'angle $\Theta$ est uniforme sur $[0,2\pi)$, la distance $R$ retrouve une fois encore la densité $2r$ (obtenue ici directement à partir d'un déterminant jacobien) et les deux variables sont indépendantes. En coordonnées cartésiennes, les coordonnées $X$ et $Y$ de la fléchette étaient dépendantes ; dans le bon système de coordonnées, exactement la même fléchette est décrite par deux variables indépendantes.

<!--en:94f299eb-->
Cette section laisse ouverte une question centrale sur les moyennes. Nous savons désormais que la moyenne de $n$ tirages indépendants a pour variance $\sigma^2/n$ selon l':eqref:`eq_mdl-var_mean`, mais nous ignorons encore sa loi. L'inégalité de Tchebychev (:numref:`sec_mdl-random_variables`) convertit cette variance en une borne en $\sigma^2/(n\epsilon^2)$ sur la probabilité que la moyenne s'écarte d'au moins $\epsilon$, mais pour des tirages bornés ou gaussiens cette borne est beaucoup trop pessimiste : la vraie probabilité d'erreur décroît exponentiellement vite avec $n$. Nous déterminerons vers quelle loi tend une moyenne à la :numref:`subsec_mdl-gaussian-clt`, et nous établirons cette vitesse de décroissance exponentielle à la :numref:`sec_mdl-concentration-generalization`. Avant d'aborder l'un ou l'autre point, il nous faut toutefois un catalogue de lois plus riche que la seule fléchette.

<!--en:30ac03ff-->
## Résumé

<!--en:7fb01995-->
Les densités marginales s'obtiennent en intégrant les variables superflues, et les densités conditionnelles en découpant la densité conjointe le long d'une fine tranche puis en renormalisant. L'espérance conditionnelle est le prédicteur optimal au sens de l'erreur quadratique, et la formule de la variance totale partage la variance d'une variable entre la part expliquée par la variable de conditionnement et la part qui lui échappe. La covariance et la corrélation mesurent une liaison linéaire plutôt qu'une dépendance générale, et faire la moyenne de $n$ tirages indépendants de variance finie réduit la variance à $\sigma^2/n$. Sous l'effet d'une bijection régulière, une densité est divisée par l'étirement local de volume, donné par la valeur absolue du déterminant jacobien. Notre fléchette rassemble toutes ces idées : ses coordonnées cartésiennes sont dépendantes bien que non corrélées, tandis qu'en coordonnées polaires elles deviennent deux variables indépendantes.

<!--en:2294243a-->
## Exercices

<!--en:6d404002-->
1. **Non corrélées mais dépendantes.** Le blanchiment, par exemple à l'aide des composantes principales de la :numref:`sec_mdl-svd-low-rank`, rend les coordonnées non corrélées. Le couple suivant possède des coordonnées gaussiennes et une covariance nulle. Soit $X \sim \mathcal{N}(0, 1)$, soit $S$ un signe aléatoire indépendant de $X$ tel que $P(S = 1) = P(S = -1) = \tfrac12$, et posons $Y = SX$.
    1. Montrez que $Y \sim \mathcal{N}(0, 1)$ en calculant sa fonction de répartition, et que $\textrm{Cov}(X, Y) = 0$.
    1. Comparez $P(|X| \le 1, |Y| \le 1)$ à $P(|X| \le 1)\,P(|Y| \le 1)$. Les variables $X$ et $Y$ sont-elles indépendantes ?
    1. Montrez que $X + Y$ possède un atome en $0$, de sorte que $X + Y$ n'est pas gaussienne. Avec probabilité un, le point $(X, Y)$ appartient à l'une des deux droites $y = \pm x$, or une intégrale double sur une droite est nulle car une droite est d'aire nulle. Déduisez-en que le couple $(X, Y)$ n'admet pas de densité conjointe, bien que chaque coordonnée en possède une.
   :exlabel:`ex_mdl-random-variables-uncorrelated-dependent`

<!--en:75527cf1-->
1. **Moyenne d'estimations corrélées.** Le texte établit $\textrm{Var}(\bar X_n) = \sigma^2/n$ pour des tirages indépendants. Les moyennes d'estimations dépendantes se comportent autrement.
    1. Supposons que $Y_1, \ldots, Y_n$ aient chacune pour variance $\sigma^2$, avec une corrélation $\rho$ entre chaque paire, à l'image des prédictions de $n$ membres d'un ensemble entraînés sur les mêmes données. Montrez que

       $$\textrm{Var}\Bigl(\frac1n\sum_{i=1}^n Y_i\Bigr) = \sigma^2\Bigl(\rho + \frac{1-\rho}{n}\Bigr).$$

       Que procure la prise de moyenne lorsque $n \to \infty$ ?
    1. Utilisez l'inégalité $\mathbf{a}^\top \boldsymbol\Sigma\, \mathbf{a} \ge 0$ vérifiée par la matrice de covariance $\boldsymbol\Sigma$ de $Y_1, \ldots, Y_n$ pour montrer que $\rho \ge -1/(n-1)$. Exhibez des variables atteignant cette borne.
   :exlabel:`ex_mdl-random-variables-using-textrmvar-x-y`

<!--en:82ac0693-->
1. [code] **Sigmoïde d'une gaussienne.** Soit $X \sim \mathcal{N}(0, s^2)$ la pré-activation d'une unité sigmoïde, et posons $Y = \operatorname{sigmoid}(X)$, dont la réciproque est $\operatorname{logit}(y) = \log\bigl(y/(1-y)\bigr)$.
    1. Utilisez l':eqref:`eq_mdl-cov_density_1d` pour déterminer la densité $p_Y$ sur $(0, 1)$.
    1. Pour quelles valeurs de $s$ le point $y = \tfrac12$ est-il un minimum local de $p_Y$ ? Écrire $\log p_Y$ en fonction de $z = \operatorname{logit}(y)$ simplifie le calcul.
    1. Modifiez la cellule `#random-variables-change-of-variables` afin de comparer un histogramme de $Y$ à $p_Y$ pour $s \in \{1, \sqrt{2}, 3\}$. Qu'implique l'histogramme obtenu en $s = 3$ pour la dérivée $\operatorname{sigmoid}'(X) = Y(1 - Y)$, à travers laquelle la rétropropagation fait passer le gradient de ces unités ?
   :exlabel:`ex_mdl-random-variables-sigmoid-gaussian`

<!--en:bcd94d31-->
1. **Variance expliquée.** ● Un modèle de régression $h$ prédit une cible $X$ à partir d'une entrée $Y$. La fraction de variance qu'il explique est $R^2 = 1 - \mathbb{E}\bigl[(X - h(Y))^2\bigr]/\textrm{Var}(X)$.
    1. Utilisez l':eqref:`eq_mdl-best_predictor` et la formule de la variance totale de l':eqref:`eq_mdl-tower` pour montrer que tout prédicteur vérifie $R^2 \le \textrm{Var}\bigl(\mathbb{E}[X \mid Y]\bigr)/\textrm{Var}(X)$. Évaluez ce plafond pour le mélange à deux composantes du texte lorsqu'on prédit $X$ à partir de l'étiquette $Z$, ainsi que pour la fléchette lorsqu'on prédit $X$ à partir de $Y$.
    1. Sachant l'entrée, la cible vaut $-1$ ou $+1$ avec probabilité $\tfrac12$ chacune. Quelle prédiction minimise l'erreur quadratique espérée, et à quelle fréquence la cible prend-elle cette valeur ? Quelles prédictions minimisent l'erreur absolue espérée $\mathbb{E}\bigl[|X - h(Y)|\bigr]$ ?
   :exlabel:`ex_mdl-random-variables-best-predictor`

<!--en:c4dd321f-->
1. [code] **Couche de couplage affine et méthode de Box-Muller.** ● Les flots normalisants empilent des applications inversibles dont les log-déterminants dans l':eqref:`eq_mdl-cov_density` sont peu coûteux à évaluer. La couche de couplage affine de RealNVP :cite:`dinh2017density` envoie $\mathbf{x} \in
   \mathbb{R}^2$ sur

   $$y_1 = x_1, \qquad y_2 = x_2\, e^{s(x_1)} + t(x_1),$$

   où $s$ et $t$ sont des fonctions arbitraires, par exemple de petits réseaux de neurones.
    1. Écrivez l'application réciproque ainsi que la matrice jacobienne $J_g(\mathbf{x})$. Montrez que $\log|\det J_g(\mathbf{x})| = s(x_1)$, aussi complexes que soient $s$ et $t$.
    1. Soient $X_1$ et $X_2$ deux variables indépendantes suivant la loi normale centrée réduite, et prenons $s(x_1) = \tanh(x_1)$ et $t(x_1) = x_1^2/2$. Utilisez l':eqref:`eq_mdl-cov_density` pour écrire $\log p_{\mathbf{Y}}(\mathbf{y})$ sous forme explicite. À l'aide de NumPy, évaluez $p_{\mathbf{Y}}$ sur une grille couvrant $[-6, 6] \times [-12, 24]$ au pas $0.02$ et vérifiez que sa somme de Riemann est proche de $1$. Vérifiez également le log-déterminant par rapport au déterminant d'une jacobienne par différences finies en quelques points aléatoires.
    1. La première coordonnée traverse la couche sans modification. Quelle est la loi de $Y_1$, quelles que soient $s$ et $t$ ? Comment faut-il disposer une seconde couche de couplage pour que la composée puisse modifier les deux lois marginales, et quel est le log-déterminant de cette composée ?
    1. Les flots peuvent aussi transformer un bruit uniforme en gaussiennes. Soient $U_1, U_2$ indépendantes et uniformes sur $(0, 1)$, et posons $R = \sqrt{-2\log U_1}$, $\Theta = 2\pi U_2$ et $(Z_1, Z_2) = (R\cos\Theta, R\sin\Theta)$. Déterminez la densité de $R$ à l'aide de la règle unidimensionnelle, puis la densité conjointe de $(R, \Theta)$, et passez en coordonnées cartésiennes grâce au déterminant jacobien polaire du texte pour montrer que $Z_1$ et $Z_2$ sont deux variables indépendantes suivant la loi normale centrée réduite. C'est la méthode de Box-Muller. Vérifiez sur $10^5$ échantillons que la matrice de covariance empirique de $(Z_1, Z_2)$ est proche de l'identité.
   :exlabel:`ex_mdl-random-variables-affine-coupling`

<!--en:b526d670-->
[Discussions](https://d2l.discourse.group/t/36880)

<!--en:15cc7cd3-->
Lois conjointes et transformations : conditionnement, covariance et jacobiens<br>**densités conjointes et marginales · découpage conditionnel · loi d'Ève · prédicteur MSE optimal · covariance et corrélation · changement de variables jacobien**

<!--en:b0049432-->
::: {.slide title="Dépendance, prévisibilité et corrélation diffèrent"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:4338afb3-->
- **Dépendantes ($p_{X,Y} \ne p_X p_Y$) :** sur le disque unité, observer $Y = 0.9$ restreint $|X| \le \sqrt{1 - 0.9^2} \approx 0.44$.

<!--en:fcc63a7c-->
- **Imprévisibles en moyenne ($\mathbb{E}[X \mid Y = y] = 0$) :** chaque corde horizontale est symétrique autour de $0$, de sorte que connaître $Y$ réduit l'étendue de $X$ sans déplacer son centre.

<!--en:3d6cf199-->
- **Non corrélées ($\mathrm{Cov}(X, Y) = 0$) :** l'indépendance implique $\mathbb{E}[X \mid Y] = \mathbb{E}[X]$, ce qui implique $\mathrm{Cov}(X, Y) = 0$, mais **aucune de ces flèches ne s'inverse**.

<!--en:4e7f515e-->
::: {.slide title="Densités conjointes : probabilité par unité d'aire"}

<!--en:4bdfe6fd-->
[Densités multivariées]{.kicker}

<!--en:4e19c66b-->
- **Densité conjointe de la fléchette :** constante $p_{X,Y}(x, y) = 1/\pi$ à l'intérieur du disque unité $x^2 + y^2 \le 1$ (aire $\pi$) et $0$ à l'extérieur.

<!--en:6ad82b1b-->
- **Pourquoi plate $\ne$ factorisée :** même si $1/\pi$ est constante sur le disque, l'indicatrice du support circulaire $\mathbf{1}_{x^2 + y^2 \le 1}$ ne peut pas se factoriser sous la forme $a(x)\,b(y)$.

<!--en:ce9d4ca6-->
::: {.slide title="Densités marginales : intégrer les variables inutilisées"}

<!--en:ba44c9fe-->
[La règle de la somme pour les densités continues]{.kicker}

<!--en:b927876b-->
- Pour retrouver la densité de $X$ seule, additionner les probabilités des petits carrés $\epsilon^2 p_{X,Y}(x, \epsilon i)$ le long de la bande verticale en $x$ et simplifier par $\epsilon$ :
  $$p_X(x) = \int_{-\infty}^{\infty} p_{X,Y}(x, y)\,dy$$

<!--en:b2ccc0a9-->
- **La marginale de la fléchette est un demi-cercle :** à l'abscisse $x \in [-1, 1]$, la bande verticale traverse le disque de $y = -\sqrt{1-x^2}$ à $+\sqrt{1-x^2}$ :
  $$p_X(x) = \int_{-\sqrt{1-x^2}}^{\sqrt{1-x^2}} \frac{1}{\pi}\,dy = \frac{2}{\pi}\sqrt{1 - x^2}$$

<!--en:e232389e-->
- Une densité conjointe plate engendre une densité marginale incurvée car les cordes passant près du centre sont plus longues que celles proches du bord.

<!--en:dffbbf46-->
::: {.slide title="Densités conditionnelles : découper et renormaliser"}

<!--en:fa630499-->
[Conditionner par des événements de probabilité nulle]{.kicker}

<!--en:98d4d46c-->
- Comme $P(Y = y) = 0$, la formule discrète $P(X, Y)/P(Y)$ divise zéro par zéro. Conditionner sur une fine bande $Y \in [y, y+\epsilon]$ puis faire tendre $\epsilon \downarrow 0$ donne la **densité conditionnelle** :
  $$p_{X \mid Y}(x \mid y) = \frac{p_{X,Y}(x, y)}{p_Y(y)} \quad \text{for } p_Y(y) > 0$$

<!--en:78b7673a-->
- **Interprétation géométrique :** découper la surface conjointe $p_{X,Y}$ suivant la droite horizontale $Y = y$ et diviser par l'aire de la coupe $p_Y(y)$ afin que le profil s'intègre à $1$.

<!--en:fe1228dc-->
- **Loi conditionnelle de la fléchette :** sachant $Y = y$, $X$ est uniforme sur la corde $[-\sqrt{1-y^2}, \sqrt{1-y^2}]$ de densité $\frac{1}{2\sqrt{1-y^2}}$.

<!--en:4856a900-->
::: {.slide title="Règle du produit, formule de Bayes et indépendance"}

<!--en:8597ed3e-->
[Factorisation et somme de variables indépendantes]{.kicker}

<!--en:6610dcf4-->
- **Indépendance ($X \perp Y$) :** vérifiée ssi $p_{X,Y}(x, y) = p_X(x)\,p_Y(y)$ (p. ex. $4xy = (2x)(2y)$ sur $[0, 1]^2$, contrairement à $1/\pi$ sur le disque).

<!--en:54e15681-->
- **Convolution d'une somme :** lorsque $X \perp Y$, marginaliser $(X, X+Y)$ fournit $p_{X+Y}(s) = \int_{-\infty}^\infty p_X(x)\,p_Y(s - x)\,dx$.

<!--en:bbc37509-->
::: {.slide title="Espérance conditionnelle et propriété d'emboîtement"}

<!--en:1f4270a2-->
[Moyenner à l'intérieur des bandes]{.kicker}

<!--en:e491b297-->
L'**espérance conditionnelle** $\mathbb{E}[X \mid Y = y]$ est le centre de masse de la densité conditionnelle sur la coupe $Y = y$ :

<!--en:1e05aa85-->
- **Extraction des facteurs connus :** à l'intérieur de la bande $Y = y$, toute fonction $h(Y)$ se comporte comme une constante :
  $$\mathbb{E}\bigl[h(Y)\,g(X, Y) \mid Y\bigr] = h(Y)\,\mathbb{E}\bigl[g(X, Y) \mid Y\bigr]$$

<!--en:458ec80f-->
- **Formule de l'espérance totale (propriété d'emboîtement) :** moyenner les moyennes par bande redonne la moyenne globale :
  $$\mathbb{E}\bigl[\mathbb{E}[X \mid Y]\bigr] = \int \left(\int x\,p_{X \mid Y}(x \mid y)\,dx\right) p_Y(y)\,dy = \iint x\,p_{X,Y}(x, y)\,dx\,dy = \mathbb{E}[X]$$

<!--en:e9c045fd-->
::: {.slide title="La formule de la variance totale (loi d'Ève)"}

<!--en:453d5f49-->
[Décomposer la variance en parts intra-bande et inter-bandes]{.kicker}

<!--en:0b61eb6a-->
- **Part inexpliquée (intra-bande) :** $\mathbb{E}[\mathrm{Var}(X \mid Y)] = \mathbb{E}[X^2] - \mathbb{E}[(\mathbb{E}[X \mid Y])^2]$ mesure la dispersion résiduelle moyenne au sein de chaque coupe $Y = y$.

<!--en:08cb816c-->
- **Part expliquée (inter-bandes) :** $\mathrm{Var}(\mathbb{E}[X \mid Y]) = \mathbb{E}[(\mathbb{E}[X \mid Y])^2] - (\mathbb{E}[X])^2$ mesure l'amplitude de déplacement des centres des coupes lorsque $Y$ varie.

<!--en:1c3ad360-->
::: {.slide title="L'espérance conditionnelle minimise l'erreur quadratique"}

<!--en:4c5f8b1e-->
[Fondement théorique de la régression]{.kicker}

<!--en:97614d92-->
- **Décomposition orthogonale :** en écrivant $X - h(Y) = (X - m(Y)) + (m(Y) - h(Y))$ avec $m(Y) = \mathbb{E}[X \mid Y]$, le terme croisé s'annule dans chaque bande $Y = y$.

<!--en:93be25d7-->
- **Unique minimiseur de la MSE et plafond du $R^2$ :** poser $h(Y) = \mathbb{E}[X \mid Y]$ annule le second terme et permet d'expliquer au plus une fraction $R^2 \le \frac{\mathrm{Var}(\mathbb{E}[X \mid Y])}{\mathrm{Var}(X)}$ de $\mathrm{Var}(X)$.

<!--en:9c4674c5-->
::: {.slide title="La loi d'Ève en pratique : fléchette et mélange gaussien"}

<!--en:45d13783-->
[Décomposition analytique et empirique de la variance]{.kicker}

<!--en:5516c273-->
- **Fléchette sur le disque ($0\%$ expliqué) :** chaque corde à la hauteur $y$ est symétrique ($\mathbb{E}[X \mid Y=y] = 0$) et de variance uniforme $(1 - y^2)/3$. Comme $\mathbb{E}[Y^2] = \frac{1}{2}\mathbb{E}[R^2] = \frac{1}{4}$ :
  $$\mathrm{Var}(X) = \frac{1 - 1/4}{3} + \mathrm{Var}(0) = \frac{1}{4} + 0$$

<!--en:c4671428-->
- **Mélange à deux composantes ($72\%$ expliqués) :** l'étiquette $Z \sim \mathrm{Bernoulli}(0.2)$ sélectionne $\mathcal{N}(3, 1)$ ou $\mathcal{N}(-1, 1)$. La variance intra-groupe vaut $1$ ; la variance inter-groupes vaut $0.2(0.8)(3 - (-1))^2 = 2.56$ (total $3.56$).

<!--en:3ea5825c-->
Simuler $10^6$ tirages du mélange confirme que la loi d'Ève s'applique *exactement* à l'échantillon empirique lui-même :

<!--en:ca632152-->
::: {.slide title="Covariance : mesurer la co-variation linéaire"}

<!--en:e1f22bb2-->
[Moment d'ordre deux bivarié]{.kicker}

<!--en:65852c40-->
- La **covariance** moyenne le produit des écarts aux deux moyennes :
  $$\sigma_{XY} = \mathrm{Cov}(X, Y) = \mathbb{E}\bigl[(X - \mu_X)(Y - \mu_Y)\bigr] = \mathbb{E}[XY] - \mu_X\mu_Y$$

<!--en:fa987398-->
- **Bilinéarité et invariance par translation :**
  * $\mathrm{Cov}(X, X) = \mathrm{Var}(X)$
  * $\mathrm{Cov}(cX + d, Y) = c\,\mathrm{Cov}(X, Y)$
  * $\mathrm{Cov}(X + Z, Y) = \mathrm{Cov}(X, Y) + \mathrm{Cov}(Z, Y)$

<!--en:58f9b227-->
- **Sensibilité à l'échelle :** convertir $Y$ de dollars en centimes multiplie $\mathrm{Cov}(X, Y)$ par $100$ sans modifier la forme du nuage de points.

<!--en:834f2d65-->
::: {.slide title="Variance d'une somme et vitesse de Monte-Carlo en 1/√n"}

<!--en:53d6e699-->
[Pourquoi la prise de moyenne réduit le bruit]{.kicker}

<!--en:75c2caf3-->
- **Tirages indépendants ($\mathrm{Cov} = 0$) :** $\mathrm{Var}(\bar{X}_n) = \sigma^2/n \implies \sigma_{\bar{X}_n} = \sigma/\sqrt{n}$ (réduire l'erreur de moitié exige $4\times$ plus d'échantillons).

<!--en:03b7789d-->
- **Ensemble corrélé ($\mathrm{Corr} = \rho$) :** $\mathrm{Var}(\bar{Y}_n) = \sigma^2\bigl(\rho + \frac{1-\rho}{n}\bigr) \to \rho\sigma^2$, laissant un plancher irréductible dû à la corrélation.

<!--en:ed0e8d0b-->
::: {.slide title="Coefficient de corrélation et géométrie du cosinus"}

<!--en:40a17cbd-->
[Association linéaire invariante d'échelle]{.kicker}

<!--en:b755e695-->
- Diviser par les deux écarts-types élimine les unités physiques et définit le **coefficient de corrélation** :
  $$\rho(X, Y) = \frac{\mathrm{Cov}(X, Y)}{\sigma_X \sigma_Y} \in [-1, 1]$$

<!--en:1baac071-->
- **Démonstration de $|\rho| \le 1$ (Cauchy-Schwarz) :** pour tout $t \in \mathbb{R}$,
  $$\mathrm{Var}(tX + Y) = \sigma_X^2 t^2 + 2\,\mathrm{Cov}(X, Y)t + \sigma_Y^2 \ge 0$$
  Un trinôme du second degré toujours positif a un discriminant $\Delta \le 0$, d'où $\mathrm{Cov}(X,Y)^2 \le \sigma_X^2\sigma_Y^2$, avec $\rho = \pm 1 \iff Y = cX + d$.

<!--en:00325cd2-->
- **Point de vue hilbertien :** muni du produit scalaire $\langle \tilde{X}, \tilde{Y} \rangle = \mathbb{E}[\tilde{X}\tilde{Y}]$, le coefficient de corrélation s'identifie à $\cos\angle(\tilde{X}, \tilde{Y})$.

<!--en:9b59911a-->
::: {.slide title="Piège classique : non corrélé ne veut pas dire indépendant"}

<!--en:2ee40c19-->
[Trois contre-exemples classiques]{.kicker}

<!--en:c41a5a9e-->
- **Pourquoi $\mathrm{Cov}(X, Y) = 0$ est plus faible que $X \perp Y$ :** une covariance nulle n'exclut qu'une pente *linéaire* ; un couplage non linéaire symétrique préserve $\mathbb{E}[XY] = \mathbb{E}[X]\mathbb{E}[Y]$.

<!--en:2b5376b4-->
- **Trois contre-exemples :** le disque circulaire ($x^2+y^2 \le 1$), la parabole ($Y = X^2$) et la gaussienne à signe aléatoire ($Y = SX$ avec $|Y| = |X|$).

<!--en:e3bdfde7-->
- **Conséquence pour l'apprentissage de représentations :** le blanchiment linéaire par analyse en composantes principales ($\boldsymbol{\Sigma} = \mathbf{I}$) supprime les corrélations linéaires, mais ne rend pas les caractéristiques indépendantes sauf si elles sont *conjointement* gaussiennes.

<!--en:3f7d28dc-->
::: {.slide title="La matrice de covariance et la variance directionnelle"}

<!--en:54563a61-->
[Moments d'ordre deux des vecteurs aléatoires]{.kicker}

<!--en:ce4fdf05-->
Pour un vecteur aléatoire $\mathbf{X} = (X_1, \dots, X_n)^\top$ de vecteur moyen $\boldsymbol{\mu} = \mathbb{E}[\mathbf{X}]$, la **matrice de covariance** de taille $n \times n$ rassemble les variances sur sa diagonale et les covariances deux à deux hors diagonale :

<!--en:d68df033-->
- **Symétrie :** $\boldsymbol{\Sigma}^\top = \boldsymbol{\Sigma}$ car $\mathrm{Cov}(X_i, X_j) = \mathrm{Cov}(X_j, X_i)$.

<!--en:4af6ccf7-->
- **Semi-définie positivité ($\boldsymbol{\Sigma} \succeq \mathbf{0}$) :** projeter $\mathbf{X}$ sur un vecteur directionnel fixé quelconque $\mathbf{a} \in \mathbb{R}^n$ produit une variable aléatoire scalaire $\mathbf{a}^\top \mathbf{X}$ dont la variance est la forme quadratique :
  $$\mathrm{Var}(\mathbf{a}^\top \mathbf{X}) = \mathbb{E}\bigl[\mathbf{a}^\top (\mathbf{X} - \boldsymbol{\mu})(\mathbf{X} - \boldsymbol{\mu})^\top \mathbf{a}\bigr] = \mathbf{a}^\top \boldsymbol{\Sigma}\mathbf{a} \ge 0$$

<!--en:e1903941-->
- **Interprétation spectrale :** les vecteurs propres de $\boldsymbol{\Sigma}$ pointent suivant les axes principaux de variance (analyse en composantes principales), tandis que pour la fléchette symétrique sur le disque unité, $\boldsymbol{\Sigma} = \mathrm{diag}(1/4, 1/4)$.

<!--en:db475f56-->
::: {.slide title="Changement de variables en 1D : conservation de la probabilité"}

<!--en:f55ac4bd-->
[Comment les transformations remodèlent une densité]{.kicker}

<!--en:01f8d489-->
- Si $X$ admet pour densité $p_X$ et que $Y = g(X)$ pour une application régulière strictement monotone $g$, pourquoi a-t-on $p_Y(y) \ne p_X(g^{-1}(y))$ ?

<!--en:048de1b2-->
- **C'est la masse de probabilité, et non la hauteur de la densité, qui se conserve :** un intervalle de largeur $\Delta x$ porte une probabilité $p_X(x)\Delta x$ et s'étire en un intervalle de largeur $\Delta y \approx |g'(x)|\Delta x$ :
  $$p_Y(y)\,\Delta y \approx p_X(x)\,\Delta x \implies p_Y(y) = \frac{p_X(x)}{|g'(x)|}$$

<!--en:f12fc474-->
- **Formule formelle en 1D :** sur l'intervalle image $g(I)$,
  $$p_Y(y) = p_X\bigl(g^{-1}(y)\bigr)\left|\frac{dg^{-1}}{dy}(y)\right|$$

<!--en:999ea26a-->
::: {.slide title="Exemple détaillé : loi log-normale face à la substitution naïve"}

<!--en:98f6229e-->
[Pourquoi le facteur jacobien 1/y décale le pic]{.kicker}

<!--en:42b21652-->
- Soient $X \sim \mathcal{N}(0, 1)$ et $Y = e^X > 0$. Ici $g^{-1}(y) = \log y$ et $\left|\frac{dg^{-1}}{dy}\right| = \frac{1}{y}$, ce qui donne la densité **log-normale** :
  $$p_Y(y) = \frac{1}{y\sqrt{2\pi}}\exp\!\left(-\frac{(\log y)^2}{2}\right), \quad y > 0$$

<!--en:1cc2b201-->
- **Décalage du pic :** dériver $\log p_Y(y) = -\log y - \frac{1}{2}(\log y)^2 + C$ place le mode en **$y = e^{-1} \approx 0.368$**.

<!--en:6c8d3b92-->
- **Échec de l'expression naïve $p_X(\log y)$ :** oublier $1/y$ place le pic en $y = 1$ et enferme une aire totale $\int p_X(x)e^x\,dx = \mathbb{E}[e^X] = e^{1/2} \approx 1.65 \ne 1$.

<!--en:4921b61c-->
::: {.slide title="Changement de variables multivarié et flots normalisants"}

<!--en:bf9e1d7d-->
[Déterminants jacobiens dans les modèles génératifs profonds]{.kicker}

<!--en:93b71244-->
- **Dilatation locale des volumes :** une application inversible $\mathbf{y} = g(\mathbf{x})$ dilate les volumes d'un facteur $|\det J_g(\mathbf{x})|$, de sorte qu'empiler $L$ couches de flot retranche $\sum_{\ell=1}^L \log|\det J_{g_\ell}|$.

<!--en:6aec98ee-->
- **Couplage affine triangulaire (RealNVP) :** poser $y_1 = x_1$ et $y_2 = x_2 e^{s(x_1)} + t(x_1)$ rend $J_g$ triangulaire inférieure, de log-déterminant $s(x_1)$ calculable en $O(1)$.

<!--en:33f16e0f-->
::: {.slide title="Choix de coordonnées : la fléchette en coordonnées polaires"}

<!--en:0ba0afbc-->
[Dénouer la dépendance grâce à un déterminant jacobien]{.kicker}

<!--en:cbf6bb36-->
Exprimons la position cartésienne $(x, y)$ de la fléchette en coordonnées polaires $(r, \theta)$ via $(x, y) = (r\cos\theta, r\sin\theta)$ :

<!--en:7fa24fdb-->
- **Application de la règle multivariée de changement de variables** de $(x, y)$ (où $p_{X,Y} = 1/\pi$) vers $(r, \theta) \in [0, 1] \times [0, 2\pi)$ :
  $$p_{R,\Theta}(r, \theta) = p_{X,Y}(r\cos\theta, r\sin\theta)\,\bigl|\det J_g(r, \theta)\bigr| = \frac{1}{\pi}\cdot r = \underbrace{2r}_{p_R(r)} \cdot \underbrace{\frac{1}{2\pi}}_{p_\Theta(\theta)}$$

<!--en:41aa91ae-->
- **Factorisation en coordonnées indépendantes :** en coordonnées cartésiennes, $X$ et $Y$ étaient couplées par le bord circulaire ; en coordonnées polaires, la densité conjointe se factorise proprement en $R \perp \Theta$ avec $p_R(r) = 2r$ et $\Theta \sim \mathrm{Unif}[0, 2\pi)$.

<!--en:962322f8-->
::: {.slide title="Vérification des acquis : conditionnement, variance et jacobiens"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:6486c975-->
Vérifier la maîtrise des lois conjointes et des transformations de densités sur trois problèmes :

<!--en:7fa350b5-->
1. **Plafond de variance expliquée ($R^2$) :** à l'aide de la formule de la variance totale et de la décomposition du prédicteur optimal, quel est le maximum de $R^2 = 1 - \frac{\mathbb{E}[(X - h(Y))^2]}{\mathrm{Var}(X)}$ qu'un modèle $h(Y)$ peut atteindre lorsqu'il prédit l'abscisse $X$ de la fléchette à partir de $Y$ ?

<!--en:0032e632-->
2. **Corrélation minimale de $n$ variables échangeables :** si $Y_1, \dots, Y_n$ ont chacune pour variance $\sigma^2$ et une corrélation deux à deux égale à $\rho$, utiliser $\mathrm{Var}(\sum_{i=1}^n Y_i) \ge 0$ pour déterminer la plus petite corrélation négative $\rho$ possible.

<!--en:9256bd60-->
3. **Densité transformée non bornée :** si $U \sim \mathrm{Unif}(0, 1)$, quelle est la densité $p_Y(y)$ de $Y = U^2$ sur $(0, 1)$ ? Pourquoi diverge-t-elle près de $y = 0$ tout en conservant une intégrale égale à $1$ ?

<!--en:557b98b6-->
**Réponses :**

<!--en:e7bfca7d-->
1. $R^2 \le \frac{\mathrm{Var}(\mathbb{E}[X \mid Y])}{\mathrm{Var}(X)}$. Pour la fléchette, $\mathbb{E}[X \mid Y] = 0$ est constante, donc $\mathrm{Var}(\mathbb{E}[X \mid Y]) = 0$ et le plafond vaut **$R^2 = 0$** pour *tout* prédicteur $h(Y)$.

<!--en:9713c9b2-->
2. $\mathrm{Var}(\sum_{i=1}^n Y_i) = n\sigma^2(1 + (n-1)\rho) \ge 0 \implies \boldsymbol{\rho \ge -\frac{1}{n-1}}$ (atteint lorsque $\sum_{i=1}^n Y_i = 0$, p. ex. $Y_2 = -Y_1$ donne $\rho = -1$ pour $n=2$).

<!--en:4bc2abf6-->
3. $g^{-1}(y) = \sqrt{y}$ a pour dérivée $\frac{1}{2\sqrt{y}}$, d'où **$p_Y(y) = \frac{1}{2\sqrt{y}}$** sur $(0, 1)$. L'élévation au carré comprime fortement les intervalles proches de $0$, accumulant la densité de probabilité jusqu'à $\infty$ quand $y \downarrow 0$, alors même que $\int_0^1 \frac{1}{2\sqrt{y}}\,dy = [\sqrt{y}]_0^1 = 1$.

<!--en:c9d5841f-->
::: {.slide title="Résumé : lois conjointes et transformations"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:ec071c21-->
| Opération / théorème | Formule mathématique | Fléchette / exemple repère | Rôle en apprentissage profond |

<!--en:bf9dc3dc-->
| **Marginalisation** | $p_X(x) = \int_{-\infty}^\infty p_{X,Y}(x, y)\,dy$ | Disque plat $1/\pi \to$ demi-cercle $\frac{2}{\pi}\sqrt{1-x^2}$ | Intégration des variables latentes |

<!--en:b21f57ff-->
| **Conditionnement et indépendance** | $p_{X\mid Y}(x\mid y) = \frac{p_{X,Y}(x,y)}{p_Y(y)}$ ; $X \perp Y \iff p_{X,Y} = p_X p_Y$ | Uniforme sur la corde $\|x\| \le \sqrt{1-y^2}$ (dépendance) | Modèles discriminatifs et autorégressifs |

<!--en:fd457a2f-->
| **Prédicteur MSE optimal** | $\mathbb{E}[(X-h(Y))^2] = \mathbb{E}[\mathrm{Var}(X\mid Y)] + \mathbb{E}[(\mathbb{E}[X\mid Y]-h(Y))^2]$ | Meilleur prédicteur $h^\star(Y) = \mathbb{E}[X \mid Y]$ | Réseaux de neurones entraînés sous perte $L_2$ |

<!--en:cca8909e-->
::: {.slide title="Résumé : lois conjointes et transformations (suite)"}

<!--en:c5a222f8-2-->
[Points clés]{.kicker}

<!--en:ec071c21-2-->
| Opération / théorème | Formule mathématique | Fléchette / exemple repère | Rôle en apprentissage profond |

<!--en:43b91bb6-->
| **Formule de la variance totale** | $\mathrm{Var}(X) = \mathbb{E}[\mathrm{Var}(X \mid Y)] + \mathrm{Var}(\mathbb{E}[X \mid Y])$ | Mélange : $1.00\text{ (within)} + 2.56\text{ (between)} = 3.56$ | ANOVA, plafond de $R^2$ et décomposition du bruit |

<!--en:67f30abd-->
| **Covariance et variance d'une somme** | $\mathrm{Cov}(X,Y) = \mathbb{E}[XY]-\mu_X\mu_Y$ ; $\mathrm{Var}(\bar{X}_n) = \sigma^2/n$ | $\mathrm{Cov}(X,Y)=0$ sur le disque malgré la dépendance | Monte-Carlo en $\sigma/\sqrt{n}$ et diversité d'ensembles |

<!--en:d9aba8ea-->
| **Matrice de covariance $\boldsymbol{\Sigma}$** | $\boldsymbol{\Sigma} = \mathbb{E}[(\mathbf{X}-\boldsymbol{\mu})(\mathbf{X}-\boldsymbol{\mu})^\top]$ ; $\mathrm{Var}(\mathbf{a}^\top\mathbf{X}) = \mathbf{a}^\top\boldsymbol{\Sigma}\mathbf{a} \ge 0$ | Disque : $\boldsymbol{\Sigma} = \mathrm{diag}(1/4, 1/4)$ | ACP, blanchiment et distance de Mahalanobis |

<!--en:2997e9d5-->
| **Règle jacobienne des densités** | $\log p_{\mathbf{Y}}(\mathbf{y}) = \log p_{\mathbf{X}}(\mathbf{x}) - \log\|\det J_g(\mathbf{x})\|$ | Pic log-normal en $e^{-1}$ ; polaire $p_{R,\Theta} = 2r \cdot \frac{1}{2\pi}$ | Flots normalisants et densités reparamétrées |
