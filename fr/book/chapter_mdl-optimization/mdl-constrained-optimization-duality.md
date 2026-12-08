<!--en:2867bcfd-->
# Optimisation sous contraintes

<!--en:0e94fa30-->
Jusqu'ici, chaque paramètre que nous optimisions était libre de prendre n'importe quelle valeur réelle, si bien que chercher un minimum revenait à traquer un point où le gradient s'annule. Nombre de grandeurs en apprentissage profond n'ont pas cette liberté. Les poids d'attention doivent être positifs et de somme égale à un, l'écrêtage du gradient plafonne la norme d'une mise à jour à un seuil, un budget de norme limite la taille d'un vecteur de poids, et une machine à vecteurs de support impose que chaque marge d'entraînement soit au moins égale à un. Lorsque les variables doivent demeurer dans un ensemble réalisable, le gradient s'annule rarement à l'optimum, et le critère de gradient nul des sections précédentes devient caduc. Comment reconnaître un point optimal sous contraintes, et comment le calculer ?

<!--en:40c9fac7-->
L'écrêtage du gradient offre l'exemple concret le plus simple. Supposons que nous voulions écrêter le vecteur $\mathbf{y} = (3, 4)$ afin que sa norme vaille au plus $1$. Le ramener à une longueur unité renvoie $(0.6, 0.8)$, qui est le point du disque unité le plus proche de $\mathbf{y}$. Autrement dit, $(0.6, 0.8)$ minimise la distance au carré $f(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{y}\|^2$ sur le disque $\|\mathbf{x}\| \le 1$, atteignant la valeur optimale $f = 8$. Pourtant, le gradient y vaut $(-2.4, -3.2)$, bien loin de zéro. Ce qui rend $(0.6, 0.8)$ optimal, c'est qu'aucune direction *autorisée* ne fait diminuer $f$ : tout déplacement conservant $\|\mathbf{x}\| \le 1$ augmente $f$ ou la laisse inchangée au premier ordre. Pour traiter de tels problèmes, il nous faut à la fois un substitut à la condition de gradient nul et un substitut à la descente de gradient ordinaire, qui à elle seule sortirait immédiatement de l'ensemble réalisable.

<!--en:e2aca00f-->
Le substitut à l'énoncé « le gradient est nul » introduit un scalaire par contrainte, appelé son *multiplicateur*, qui mesure la force avec laquelle l'optimum appuie contre cette contrainte. En $(0.6, 0.8)$, le bord repousse avec une intensité $4$ le long de la normale sortante, de sorte que $(-2.4, -3.2) + 4\,(0.6, 0.8) = \mathbf{0}$. Les multiplicateurs nous fournissent les conditions d'optimalité du premier ordre : la condition de Lagrange pour les contraintes d'égalité, et les conditions de Karush–Kuhn–Tucker (KKT) pour les inégalités. Parallèlement, la projection qui a envoyé $(3, 4)$ sur $(0.6, 0.8)$ suggère un algorithme direct : effectuer un pas de gradient ordinaire, puis reprojeter sur le point réalisable le plus proche. Et lorsqu'une frontière rigide est remplacée par une pénalité anguleuse, telle que la pénalité en valeur absolue que le lasso applique à chaque poids, la projection se généralise en un *pas proximal*, qui amène les petits poids exactement à zéro. Tout au long de la section, c'est la convexité (:numref:`sec_mdl-convexity`) qui transforme ces conditions en garanties d'optimalité globale et assure la convergence de nos algorithmes.

<!--en:c13c2743-->
Trois idées portent cette section : les conditions KKT et leur caractère suffisant pour les problèmes convexes, l'inégalité de l'angle obtus qui caractérise une projection, et le seuillage doux.

<!--en:44420906-->
## Contraintes d'égalité et multiplicateurs de Lagrange

<!--en:4d911d1c-->
### Tangence et condition de Lagrange

<!--en:22daf9e8-->
Les contraintes d'égalité étant plus simples que les inégalités, commençons par remplacer le disque plein de l'exemple d'écrêtage par son bord : minimiser $f(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{y}\|^2$ avec $\mathbf{y} = (3, 4)$ sur le cercle unité, écrit sous la forme $h(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|^2 - 1) = 0$. Plus généralement, nous cherchons à minimiser un objectif différentiable $f : \mathbb{R}^n \to \mathbb{R}$ sous une unique contrainte d'égalité,

<!--en:e4132a97-->
Comme l'ensemble réalisable est une surface (une courbe en dimension deux) plutôt qu'une région de pleine dimension, tout déplacement réalisable doit demeurer sur cette surface.

<!--en:2cdfffbb-->
La :numref:`fig_mdl-opt-lagrange-tangency` illustre la signature géométrique d'un optimum. Supposons que nous nous trouvions en un point réalisable où une ligne de niveau de $f$ *traverse* le cercle. Alors $\nabla f$ possède une composante non nulle le long du cercle, de sorte que glisser sur le cercle en sens opposé à cette composante diminue $f$ sans quitter l'ensemble réalisable. Un tel point ne saurait être optimal. Un optimum ne peut apparaître que là où la ligne de niveau est *tangente* au cercle, afin que tout déplacement le long du cercle laisse $f$ inchangée au premier ordre. Deux courbes tangentes partageant des vecteurs normaux colinéaires, $\nabla f$ doit être un multiple scalaire de $\nabla h$ à l'optimum.

<!--en:c119099e-->
![Minimisation de $f=\tfrac12\|\mathbf{x}-\mathbf{y}\|^2$ avec $\mathbf{y}=(3,4)$ sur le cercle unité $h(\mathbf{x})=0$. Là où une ligne de niveau traverse le cercle, $\nabla f$ possède une composante le long de la contrainte, fournissant une direction de descente réalisable. En $\mathbf{x}^\star=(0.6,0.8)$, la ligne de niveau est tangente au cercle et $\nabla f=-4\,\nabla h$. Le point antipodal $(-0.6,-0.8)$ vérifie lui aussi la condition de tangence, avec $\nu=-6$, et réalise le maximum.](../img/mdl-opt-lagrange-tangency.svg)

<!--en:00542f2e-->
**Proposition (condition de Lagrange).** *Soit $\mathbf{x}^\star$ un minimum local de $f$ sur $\{\mathbf{x} : h(\mathbf{x}) = 0\}$. Supposons que $f$ soit différentiable en $\mathbf{x}^\star$, que $h$ soit continûment différentiable au voisinage de $\mathbf{x}^\star$ et que $\nabla h(\mathbf{x}^\star) \neq \mathbf{0}$. Alors il existe un unique scalaire $\nu^\star$, le **multiplicateur de Lagrange**, tel que*

<!--en:a8e53cd0-->
En d'autres termes, le gradient de l'objectif est équilibré par un multiple du vecteur normal à la contrainte. Il s'agit de la même condition de Lagrange que celle démontrée dans la :numref:`subsec_mdl-lagrange`, où la contrainte est écrite $g(\mathbf{x}) = c$ et la condition $\nabla f = \mu\,\nabla g$. Poser $h = g - c$ et $\nu = -\mu$ réconcilie les deux écritures ; nous employons ici le signe plus parce qu'il s'accorde avec le signe du lagrangien introduit ci-après.

<!--en:8c81616a-->
En vérifiant le point de tangence $(0.6, 0.8)$ sur la :numref:`fig_mdl-opt-lagrange-tangency`, nous trouvons $\nabla f = \mathbf{x} - \mathbf{y} = (-2.4, -3.2)$ et $\nabla h = \mathbf{x} = (0.6, 0.8)$. Les deux vecteurs sont bien colinéaires, avec $\nabla f = -4\,\nabla h$, ce qui donne $\nu^\star = 4$.

<!--en:45f64196-->
L'hypothèse $\nabla h(\mathbf{x}^\star) \neq \mathbf{0}$ est notre premier exemple de **qualification des contraintes**, et elle est essentielle plutôt que purement technique. Considérons la minimisation de $f(\mathbf{x}) = x_1$ sous la contrainte $h(\mathbf{x}) = x_1^2 + x_2^2 = 0$. L'ensemble réalisable se réduit au seul point $\mathbf{0}$, qui est automatiquement le minimum. Pourtant, $\nabla f(\mathbf{0}) = (1, 0)$ tandis que $\nabla h(\mathbf{0}) = \mathbf{0}$, de sorte qu'aucun multiplicateur $\nu^\star$ ne peut vérifier l':eqref:`eq_mdl-opt-lagrange-condition`. Comme l'ensemble réalisable s'est écrasé en un point unique dépourvu de directions tangentes, l'argument de tangence n'a plus aucune prise.

<!--en:9cb507a0-->
### Le lagrangien

<!--en:075d0b3e-->
Remarquons que nous avons deux inconnues, $\mathbf{x}$ et $\nu$, et deux exigences : la colinéarité des gradients et la réalisabilité. Ces deux exigences peuvent être regroupées en la stationnarité d'une seule fonction de $(\mathbf{x}, \nu)$, appelée **lagrangien**, qui ajoute à l'objectif la contrainte pondérée par son multiplicateur :

<!--en:d2e34577-->
Annuler toutes les dérivées partielles de $\mathcal{L}$ donne

<!--en:0e95aa19-->
ce qui restitue simultanément l':eqref:`eq_mdl-opt-lagrange-condition` et la contrainte d'égalité. De cette façon, un problème d'optimisation sous contrainte en $\mathbf{x}$ devient un problème de stationnarité sans contrainte en $(\mathbf{x}, \nu)$.

<!--en:150fe69f-->
Résolvons le problème du cercle unité à l'aide du lagrangien. La stationnarité par rapport à $\mathbf{x}$ donne $\nabla_{\mathbf{x}}\mathcal{L} = (\mathbf{x} - \mathbf{y}) + \nu\mathbf{x} = \mathbf{0}$, si bien que $\mathbf{x} = \mathbf{y}/(1 + \nu)$ doit appartenir à la droite passant par l'origine et $\mathbf{y}$. Imposer la réalisabilité, $\|\mathbf{x}\| = 1$, exige alors $|1 + \nu| = \|\mathbf{y}\| = 5$, ce qui produit deux solutions :

<!--en:ee3fa255-->
* $\nu = 4$ : $\mathbf{x} = (0.6, 0.8)$, à distance $4$ de $\mathbf{y}$, avec $f = 8$ ;

<!--en:8446d07f-->
* $\nu = -6$ : $\mathbf{x} = (-0.6, -0.8)$, à distance $6$ de $\mathbf{y}$, avec $f = 18$.

<!--en:d9631d07-->
La seconde solution est le point du cercle le *plus éloigné* de $\mathbf{y}$. Cela met en lumière une réserve importante : la condition de Lagrange est nécessaire, mais non suffisante, car elle est vérifiée en tout point stationnaire de $f$ le long de la surface, y compris les maximums et les points selles. Ici, le signe du multiplicateur distingue le minimum du maximum. Lorsque nous passerons aux contraintes d'inégalité à la sous-section suivante, les conditions KKT feront de ce signe une règle générale.

<!--en:6b4aea98-->
En présence de plusieurs contraintes d'égalité $h_j(\mathbf{x}) = 0$ pour $j = 1, \ldots, p$, chaque contrainte reçoit son propre multiplicateur et le lagrangien devient $\mathcal{L} = f + \sum_j \nu_j h_j$. Pourvu que les gradients des contraintes $\nabla h_j(\mathbf{x}^\star)$ soient linéairement indépendants, le même raisonnement montre que $\nabla f(\mathbf{x}^\star)$ appartient au *sous-espace engendré* par les normales aux contraintes : autrement dit, le gradient de l'objectif est équilibré par une combinaison linéaire des gradients des contraintes.

<!--en:290942e6-->
### Le point le plus proche sur un hyperplan

<!--en:a7816eb9-->
Le problème sous contrainte linéaire le plus simple cherche le point d'un hyperplan le plus proche de l'origine : minimiser $f(\mathbf{x}) = \tfrac12\|\mathbf{x}\|^2$ sous la contrainte $h(\mathbf{x}) = \mathbf{a}^\top\mathbf{x} - b = 0$. Annuler le gradient de $\mathcal{L} = \tfrac12\|\mathbf{x}\|^2 + \nu(\mathbf{a}^\top\mathbf{x} - b)$ donne $\mathbf{x} + \nu\mathbf{a} = \mathbf{0}$, de sorte que le point le plus proche est nécessairement colinéaire au vecteur normal $\mathbf{a}$. En reportant $\mathbf{x} = -\nu\mathbf{a}$ dans la contrainte, nous obtenons $-\nu\|\mathbf{a}\|^2 = b$, ce qui fixe $\nu^\star = -b/\|\mathbf{a}\|^2$. La solution et la valeur optimale valent donc

<!--en:904be79b-->
Géométriquement, le point le plus proche se situe à la distance $b/\|\mathbf{a}\|$ le long de la normale unitaire $\mathbf{a}/\|\mathbf{a}\|$, retrouvant la formule de projection de la :numref:`sec_mdl-geometry-linear-algebraic-ops`.

<!--en:d86f540d-->
Pour $\mathbf{a} = (3, 4)$ et $b = 5$, nous retombons une fois de plus sur $(0.6, 0.8)$, cette fois avec $\nu^\star = -0.2$ et $p^\star = \tfrac12$ : la droite $3x_1 + 4x_2 = 5$ est tangente au cercle unité en $(0.6, 0.8)$. Remarquons que le multiplicateur est bien plus qu'un auxiliaire algébrique. Si nous décalons légèrement $b$ de $5$ à $5.1$, éloignant un peu la droite de l'origine, la valeur optimale augmente d'environ $0.02 = -\nu^\star \cdot 0.1$. Comme le montrera en toute généralité la :numref:`subsec_mdl-shadow-prices`, c'est toujours ce que mesure un multiplicateur : la sensibilité de la valeur optimale à un déplacement de sa contrainte.

<!--en:845d66e9-->
## Contraintes d'inégalité et conditions KKT

<!--en:6d439bac-->
### Contraintes actives et inactives

<!--en:a58f414a-->
La plupart des contraintes en apprentissage automatique sont unilatérales : une norme doit valoir au plus $r$, une probabilité au moins $0$, ou un budget de ressources ne pas être dépassé. Nous écrivons les contraintes d'inégalité sous la forme canonique

<!--en:a2168a9b-->
de sorte que chaque $g_i$ est strictement négative à l'intérieur strict de son domaine et nulle sur sa frontière. En une solution $\mathbf{x}^\star$, chaque inégalité relève de l'un de ces deux régimes. Si $g_i(\mathbf{x}^\star) < 0$, la contrainte est **inactive** : la solution se trouve strictement à l'intérieur de la région, si bien que localement la contrainte n'exerce aucun effet. Si $g_i(\mathbf{x}^\star) = 0$, la contrainte est **active** : la solution repose directement sur le bord, où l'inégalité agit comme une égalité.

<!--en:a34f5462-->
L'écrêtage du gradient illustre nettement les deux régimes. Supposons que nous projetions un vecteur $\mathbf{y}$ sur la boule euclidienne de rayon $r$ en minimisant $f(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{y}\|^2$ sous la contrainte $g(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|^2 - r^2) \le 0$. En introduisant un multiplicateur $\lambda$, la stationnarité de $f + \lambda g$ donne $(\mathbf{x} - \mathbf{y}) + \lambda\mathbf{x} = \mathbf{0}$, de sorte que $\mathbf{x} = \mathbf{y}/(1 + \lambda)$ est toujours un rééchelonnement radial de $\mathbf{y}$. Le régime applicable dépend de $\|\mathbf{y}\|$ :

<!--en:9c6e1853-->
* Si $\|\mathbf{y}\| \le r$, alors $\mathbf{y}$ est déjà réalisable et minimise directement $f$. La contrainte est inactive, $\lambda^\star = 0$ et $\mathbf{x}^\star = \mathbf{y}$ ; par exemple, $\mathbf{y} = (0.3, 0.4)$ avec $r = 1$ demeure inchangé.

<!--en:4e5d4527-->
* Si $\|\mathbf{y}\| > r$, aucun point intérieur ne peut être optimal, car tout minimum intérieur devrait être un minimum sans contrainte de $f$, or l'unique minimum sans contrainte est le point non réalisable $\mathbf{y}$. La contrainte est donc nécessairement active, et $\|\mathbf{x}^\star\| = r$ impose $\lambda^\star = \|\mathbf{y}\|/r - 1 > 0$. Pour $\mathbf{y} = (3, 4)$ et $r = 1$, nous obtenons $\lambda^\star = 4$, $\mathbf{x}^\star = (0.6, 0.8)$ et $p^\star = \tfrac12 \cdot 4^2 = 8$.

<!--en:85e5d559-->
Ces deux cas se résument en une formule unique,

<!--en:7b0983c6-->
qui laisse intacts les vecteurs courts et ramène les vecteurs longs à la norme $r$. Appliquée à un vecteur de gradient, c'est l'*écrêtage du gradient* :cite:`Pascanu.Mikolov.Bengio.2013`. En code, la disjonction de cas devient un simple `max`, et nous pouvons vérifier directement qu'au point écrêté le gradient de $f$ est compensé par $\lambda^\star$ fois le gradient de la contrainte $\nabla g(\mathbf{x}) = \mathbf{x}$.

<!--en:84fda57e-->
La stationnarité est vérifiée bien que $\nabla f$ soit loin d'être nul : le gradient de l'objectif $(-2.4, -3.2)$ et la poussée de la frontière $(2.4, 3.2)$ sont de somme nulle, le multiplicateur $\lambda^\star = 4$ donnant le rapport de leurs normes.

<!--en:c8995615-->
Observons la signification géométrique du signe du multiplicateur. Comme $g(\mathbf{x})$ croît lorsqu'on sort de la boule, son gradient $\nabla g = \mathbf{x}$ pointe vers l'extérieur. La stationnarité écrite $-\nabla f = \lambda\nabla g$ avec $\lambda > 0$ exprime que la direction de descente $-\nabla f$ tire vers l'extérieur, tandis que la paroi frontière repousse vers l'intérieur. Si $-\nabla f$ pointait au contraire vers l'intérieur, nous pourrions faire un pas à l'intérieur de la boule pour diminuer $f$, de sorte que le point ne pourrait pas être optimal. Un multiplicateur strictement négatif est donc exclu : $\lambda = -6$ sélectionnerait le point éloigné $(-0.6, -0.8)$ sur le cercle, qui est un maximum plutôt qu'un minimum sur le disque. À la différence d'une contrainte d'égalité, une paroi d'inégalité ne pousse que dans un seul sens.

<!--en:1430fa5b-->
### Les conditions de Karush–Kuhn–Tucker

<!--en:3d991241-->
Réunir contraintes d'inégalité et contraintes d'égalité donne le problème général d'optimisation

<!--en:cd35ba8a-->
Son **lagrangien** associe un multiplicateur à chaque contrainte, ceux des inégalités devant être positifs :

<!--en:06da237d-->
En tout minimum local $\mathbf{x}^\star$ où une condition de qualification des contraintes est satisfaite (nous préciserons lesquelles à la sous-section suivante), il existe des multiplicateurs vérifiant les quatre **conditions de Karush–Kuhn–Tucker (KKT)** :cite:`Karush.1939,Kuhn.Tucker.1951` :

<!--en:abfae1b8-->
Nous avons déjà rencontré les trois premières conditions dans nos exemples : un équilibre des gradients, le respect des contraintes elles-mêmes et la restriction de signe unilatérale sur les multiplicateurs d'inégalité. La quatrième, la **complémentarité** (ou écart complémentaire), stipule que pour chaque $i$ l'un au moins des deux nombres $\lambda_i^\star$ et $g_i(\mathbf{x}^\star)$ doit s'annuler. Par conséquent, toute contrainte inactive ($g_i(\mathbf{x}^\star) < 0$) reçoit automatiquement $\lambda_i^\star = 0$ et disparaît de l'équation de stationnarité. Gardons à l'esprit une subtile asymétrie : un multiplicateur strictement positif garantit qu'une contrainte est active, mais une contrainte active peut tout de même avoir $\lambda_i^\star = 0$ s'il lui arrive d'effleurer $\mathbf{x}^\star$ sans exercer aucune force. Dans l'exemple de projection sur la boule, la complémentarité encode exactement la disjonction de cas que nous avons effectuée à la main, et en $(0.6, 0.8)$ nous avons $\lambda^\star g(\mathbf{x}^\star) = 4 \cdot 0 = 0$.

<!--en:bbd23a40-->
La :numref:`fig_mdl-opt-kkt-active-set` illustre conjointement la géométrie de la stationnarité et de la réalisabilité duale. À l'optimum, la direction de descente $-\nabla f$ doit être une combinaison linéaire à coefficients positifs des normales sortantes des contraintes actives. De façon équivalente, $-\nabla f$ appartient au cône engendré par ces normales sortantes (le *cône normal*), tandis que les contraintes inactives n'apportent aucune contribution.

<!--en:426e7ac3-->
![Géométrie des conditions KKT sur un domaine réalisable défini par deux contraintes d'inégalité. En (a), une contrainte est active en $\mathbf{x}^\star$ et l'autre est inactive : $-\nabla f$ s'aligne sur la normale sortante active avec $\lambda_1 > 0$, tandis que $\lambda_2 = 0$. En (b), les deux contraintes sont actives en un coin, de sorte que $-\nabla f$ doit appartenir au cône normal grisé engendré par les deux normales sortantes. Les arcs orangés montrent les lignes de niveau de $f$ autour de son minimiseur sans contrainte (+).](../img/mdl-opt-kkt-active-set.svg)

<!--en:98f28c69-->
Tout comme la condition de Lagrange, les conditions KKT sont du premier ordre et ne sont pas suffisantes à elles seules. Considérons la minimisation de $f(x) = -x^2$ sur $[-1, 1]$, écrite sous la forme $x - 1 \le 0$ et $-1 - x \le 0$. En $x = 0$, le gradient s'annule, les deux contraintes sont inactives, et fixer les deux multiplicateurs à zéro satisfait les quatre conditions KKT ; pourtant, $x = 0$ est le *maximum*. Les vrais minimums $x = \pm 1$ sont eux aussi des points KKT, chacun doté du multiplicateur $2$ sur sa contrainte de bord active.

<!--en:3ee3f851-->
### Qualification des contraintes et caractère suffisant

<!--en:7a5416b2-->
Il reste donc deux questions complémentaires. Premièrement, quand un minimum local est-il *assuré* de satisfaire les conditions KKT ? Deuxièmement, quand un point KKT est-il *assuré* d'être un minimum ?

<!--en:166c0f5e-->
Pour la première question, la réponse est analogue au cas des égalités : un minimum doit satisfaire les conditions KKT dès qu'une qualification des contraintes a lieu. La condition générale la plus courante est la *qualification des contraintes par indépendance linéaire* (LICQ). Supposons que $\mathbf{x}^\star$ soit un minimum local de l':eqref:`eq_mdl-opt-standard-problem` avec $f$, $g_i$ et $h_j$ continûment différentiables. Si les gradients de toutes les contraintes d'inégalité actives réunis à ceux de toutes les contraintes d'égalité, $\{\nabla g_i(\mathbf{x}^\star) : g_i(\mathbf{x}^\star) = 0\} \cup \{\nabla h_j(\mathbf{x}^\star) : j = 1, \ldots, p\}$, sont linéairement indépendants, alors l'existence de multiplicateurs vérifiant l':eqref:`eq_mdl-opt-kkt` est garantie (:citet:`Nocedal.Wright.2006`, chapitre 12). La condition LICQ généralise directement $\nabla h(\mathbf{x}^\star) \neq \mathbf{0}$, et l'exercice :exref:`ex_mdl-constrained-degenerate-constraints` illustre ce qui peut se produire lorsqu'elle tombe en défaut.

<!--en:98df1be5-->
Pour les problèmes convexes, il existe un critère beaucoup plus simple qui ne demande que de trouver un unique point réalisable plutôt que d'examiner les gradients en la solution inconnue. Disons que le problème de l':eqref:`eq_mdl-opt-standard-problem` est *convexe* lorsque $f$ et chaque $g_i$ sont convexes et que chaque $h_j$ est affine. Un problème convexe vérifie la **condition de Slater** :cite:`Slater.1950` s'il existe un point $\bar{\mathbf{x}}$ tel que

<!--en:4aad0c89-->
En termes simples, $\bar{\mathbf{x}}$ doit être réalisable et se situer strictement à l'intérieur de chaque contrainte d'inégalité non affine ; si toutes les contraintes sont affines, la simple réalisabilité suffit déjà à vérifier la condition de Slater. (Lorsque $f$ ou l'une des $g_i$ n'est définie que sur un sous-ensemble de $\mathbb{R}^n$, cas qui ne se présentera pas ici, $\bar{\mathbf{x}}$ doit en outre appartenir à l'intérieur relatif de ce domaine.) Pour la boule euclidienne, $\bar{\mathbf{x}} = \mathbf{0}$ convient immédiatement car $g(\mathbf{0}) = -r^2/2 < 0$. Dès que la condition de Slater est vérifiée par un problème convexe avec $f$ et $g_i$ différentiables, tout minimum est un point KKT :cite:`Boyd.Vandenberghe.2004`. La raison profonde en est la dualité forte, que la :numref:`subsec_mdl-strong-duality` établit à partir de cette même condition.

<!--en:aa6929d5-->
La convexité tranche également la seconde question, fournissant le résultat le plus utile de toute cette section.

<!--en:e34b34f1-->
**Proposition (caractère suffisant des conditions KKT sous convexité).** *Dans le problème de l':eqref:`eq_mdl-opt-standard-problem`, supposons que $f$ et chaque $g_i$ soient convexes et différentiables et que chaque $h_j$ soit affine. Si $(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ vérifie les conditions KKT de l':eqref:`eq_mdl-opt-kkt`, alors $\mathbf{x}^\star$ est un minimum global.*

<!--en:5342166d-->
**Démonstration.** Posons $\varphi(\mathbf{x}) = \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$. Comme $\lambda_i^\star \ge 0$, $\varphi$ est une combinaison à coefficients positifs de fonctions convexes augmentée de termes affines, donc $\varphi$ est convexe. La stationnarité s'écrit $\nabla\varphi(\mathbf{x}^\star) = \mathbf{0}$, ce qui signifie que $\mathbf{x}^\star$ est un minimiseur *global* de $\varphi$ sur $\mathbb{R}^n$ tout entier. Prenons maintenant un point réalisable quelconque $\mathbf{x}$. Puisque $\lambda_i^\star \ge 0$, $g_i(\mathbf{x}) \le 0$ et $h_j(\mathbf{x}) = 0$, nous avons

<!--en:9c7ce807-->
où la dernière égalité découle de la complémentarité ($\sum_i \lambda_i^\star g_i(\mathbf{x}^\star) = 0$) et de la réalisabilité primale ($h_j(\mathbf{x}^\star) = 0$). $\blacksquare$

<!--en:5fe45b2c-->
Remarquons un principe plus vaste niché au cœur de cette courte démonstration. Pour *n'importe quels* multiplicateurs fixés vérifiant $\boldsymbol{\lambda} \ge 0$, la première inégalité reste vraie pour tout $\mathbf{x}$ réalisable, de sorte que minimiser le lagrangien par rapport à $\mathbf{x}$ fournit toujours un minorant de l'optimum sous contraintes ; aux multiplicateurs KKT, ce minorant est exact. La :numref:`sec_mdl-lagrangian-duality` bâtit toute la théorie de la dualité sur ce constat. Pour les problèmes convexes, les conditions KKT sont donc toujours suffisantes, et sous la condition de Slater elles sont également nécessaires, caractérisant ainsi complètement les minimums globaux.

<!--en:1763ee2b-->
## Projections et descente de gradient projetée

<!--en:bf130831-->
Les conditions KKT nous indiquent comment *reconnaître* un optimum et, pour des contraintes simples, elles permettent de le calculer à la main. Pour *calculer* des solutions plus généralement, nous associons la descente de gradient à l'opération du point réalisable le plus proche : effectuer un pas de gradient usuel et, chaque fois qu'il sort de l'ensemble réalisable, l'y reprojeter aussitôt.

<!--en:84098937-->
### Projection sur un ensemble convexe

<!--en:8c34800f-->
Pour un ensemble convexe fermé non vide $C \subseteq \mathbb{R}^n$, la **projection** d'un point $\mathbf{y}$ sur $C$ est l'unique point de $C$ le plus proche de $\mathbf{y}$,

<!--en:a4eeda9a-->
Pourquoi un unique minimiseur existe-t-il toujours ? Parce que nous pouvons intersecter $C$ avec une grande boule fermée centrée en $\mathbf{y}$ sans exclure l'optimum ; cette intersection est fermée et bornée (donc compacte), de sorte que l'objectif continu y atteint son minimum. La stricte convexité de la distance au carré écarte ensuite tout ex æquo, faisant de $\Pi_C$ une application bien définie.

<!--en:78c5d641-->
Nous avons déjà calculé deux projections sous forme explicite : sur un hyperplan (le problème du point le plus proche) et sur une boule (la formule d'écrêtage). La projection sur un demi-espace $\{\mathbf{x} : \mathbf{a}^\top\mathbf{x} \ge b\}$ découle immédiatement de la formule de l'hyperplan. Si $\mathbf{y}$ vérifie déjà l'inégalité, nous n'y touchons pas ; s'il la viole, nous nous déplaçons droit selon $\mathbf{a}$ jusqu'à l'hyperplan frontière :

<!--en:a472c276-->
Les projections sur les convexes fermés obéissent à une caractérisation géométrique remarquablement nette. Soit $\hat{\mathbf{x}} = \Pi_C(\mathbf{y})$ le minimiseur de $\tfrac12\|\mathbf{x} - \mathbf{y}\|^2$ sur $C$. Pour tout autre point $\mathbf{x} \in C$, la convexité garantit que le segment entier reliant $\hat{\mathbf{x}}$ à $\mathbf{x}$ demeure dans $C$. Se déplacer de $\hat{\mathbf{x}}$ vers $\mathbf{x}$ ne peut donc pas faire décroître l'objectif au premier ordre, si bien que sa dérivée directionnelle est positive : $(\hat{\mathbf{x}} - \mathbf{y})^\top(\mathbf{x} - \hat{\mathbf{x}}) \ge 0$. Inverser le signe donne l'**inégalité de l'angle obtus** (ou inégalité variationnelle) :

<!--en:d655ce84-->
Géométriquement, le vecteur *résiduel* $\mathbf{y} - \Pi_C(\mathbf{y})$ forme un angle d'au moins $90^\circ$ avec le vecteur reliant $\Pi_C(\mathbf{y})$ à tout point $\mathbf{x} \in C$ (:numref:`fig_mdl-opt-projection-inequality`, panneau (a)). Autrement dit, l'hyperplan passant par $\Pi_C(\mathbf{y})$ de normale $\mathbf{y} - \Pi_C(\mathbf{y})$ est un *hyperplan d'appui* de $C$, qui maintient l'ensemble $C$ tout entier de l'autre côté.

<!--en:d2333d33-->
![(a) Le résidu $\mathbf{y}-\Pi_C(\mathbf{y})$ forme un angle d'au moins $90^\circ$ avec toute direction entrant dans $C$, de sorte que $C$ se situe entièrement de l'autre côté de la droite d'appui passant par $\Pi_C(\mathbf{y})$. (b) La projection sur un convexe fermé n'augmente jamais les distances : $\|\mathbf{u}-\mathbf{v}\|\le\|\mathbf{x}-\mathbf{x}'\|$.](../img/mdl-opt-projection-inequality.svg)

<!--en:b44cc86a-->
Vérifions cette inégalité sur notre fil conducteur. Pour $\mathbf{y} = (3, 4)$ projeté sur le disque unité, le résidu vaut $(2.4, 3.2) = 4\,(0.6, 0.8)$ : une fois encore, le multiplicateur multiplié par la normale sortante. Pour tout $\mathbf{x}$ vérifiant $\|\mathbf{x}\| \le 1$,

<!--en:9d0550fe-->
où la première inégalité utilise l'inégalité de Cauchy–Schwarz, $\mathbf{u}^\top\mathbf{v} \le \|\mathbf{u}\|\,\|\mathbf{v}\|$. La droite d'appui est ici $3x_1 + 4x_2 = 5$, précisément l'hyperplan de notre exemple du point le plus proche.

<!--en:e201122f-->
Fait tout aussi important, l'inégalité de l'angle obtus est également *suffisante*. Supposons qu'un point $\hat{\mathbf{x}} \in C$ vérifie l':eqref:`eq_mdl-opt-proj-variational`, et posons $\varphi(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{y}\|^2$, dont le gradient en $\hat{\mathbf{x}}$ vaut $\hat{\mathbf{x}} - \mathbf{y}$. Comme une fonction convexe différentiable se situe toujours au-dessus de ses hyperplans tangents (:numref:`sec_mdl-convexity`), nous avons $\varphi(\mathbf{x}) \ge \varphi(\hat{\mathbf{x}}) + (\hat{\mathbf{x}} - \mathbf{y})^\top(\mathbf{x} - \hat{\mathbf{x}})$. Le dernier terme étant positif pour tout $\mathbf{x} \in C$ par hypothèse, il vient $\varphi(\mathbf{x}) \ge \varphi(\hat{\mathbf{x}})$ sur tout $C$, ce qui prouve que $\hat{\mathbf{x}} = \Pi_C(\mathbf{y})$. Ainsi, l':eqref:`eq_mdl-opt-proj-variational` *caractérise complètement* la projection. Toutes les propriétés dont nous avons besoin pour les algorithmes projetés en découlent directement, à commencer par le fait que les projections ne dilatent jamais les distances.

<!--en:642a6c04-->
**Proposition (les projections sont non expansives).** *Pour un ensemble convexe fermé non vide $C$ et tous $\mathbf{x}, \mathbf{y} \in \mathbb{R}^n$,*

<!--en:2d947fd4-->
**Démonstration.** Posons $\mathbf{u} = \Pi_C(\mathbf{x})$ et $\mathbf{v} = \Pi_C(\mathbf{y})$. En appliquant deux fois l':eqref:`eq_mdl-opt-proj-variational`, d'abord en $\mathbf{x}$ avec $\mathbf{v} \in C$, puis en $\mathbf{y}$ avec $\mathbf{u} \in C$, nous obtenons

<!--en:f0a903c8-->
Additionner ces deux inégalités donne $(\mathbf{x} - \mathbf{y} - (\mathbf{u} - \mathbf{v}))^\top(\mathbf{v} - \mathbf{u}) \le 0$, qui se réécrit

<!--en:13a2457c-->
d'après l'inégalité de Cauchy–Schwarz. Diviser par $\|\mathbf{u} - \mathbf{v}\|$ achève la démonstration (et lorsque $\|\mathbf{u} - \mathbf{v}\| = 0$, l'énoncé est immédiat). $\blacksquare$

<!--en:002a81d0-->
Le panneau (b) de la :numref:`fig_mdl-opt-projection-inequality` l'illustre visuellement : deux points extérieurs au disque sont toujours au moins aussi éloignés l'un de l'autre que leurs projections. La convexité de $C$ est ici indispensable. Prenons l'ensemble non convexe à deux points $C = \{-1, 1\}$ : alors $y = 0.01$ se projette sur $1$ tandis que $y = -0.01$ se projette sur $-1$, transformant un écart d'entrée de $0.02$ en un écart de sortie de $2$, et en $y = 0$ la projection n'est même pas unique. La projection sur un ensemble non convexe peut être à la fois discontinue et multivoque.

<!--en:a93e0f23-->
### Descente de gradient projetée

<!--en:6b02b539-->
La **descente de gradient projetée** (PGD) transforme la projection en méthode itérative de résolution en projetant après chaque pas de gradient :

<!--en:5fab0a77-->
Chaque itéré demeure réalisable par construction. Mieux encore, les points fixes de la PGD sont exactement les points stationnaires sous contraintes. Pour toute fonction différentiable $f$, tout convexe fermé $C$ et tout pas $\eta > 0$, l'équation de point fixe $\mathbf{x}^\star = \Pi_C(\mathbf{x}^\star - \eta \nabla f(\mathbf{x}^\star))$ a lieu si et seulement si $\mathbf{x}^\star \in C$ vérifie l'inégalité de l'angle obtus de l':eqref:`eq_mdl-opt-proj-variational` pour $\mathbf{y} = \mathbf{x}^\star - \eta\nabla f(\mathbf{x}^\star)$. Après simplification de $\mathbf{x}^\star$ et division par $\eta > 0$, cette inégalité devient

<!--en:e01cc0fe-->
En termes simples, aucune direction réalisable n'est une direction de descente. C'est la condition générale du premier ordre sous contraintes, qui se réduit à $\nabla f(\mathbf{x}^\star) = \mathbf{0}$ lorsque $C = \mathbb{R}^n$. Lorsque $f$ est convexe, l'inégalité de l'hyperplan tangent rend aussitôt cette condition suffisante pour garantir un minimum global ; lorsque $f$ n'est pas convexe, elle certifie la stationnarité. Et lorsque $C = \{\mathbf{x} : g_i(\mathbf{x}) \le 0\}$ pour des fonctions convexes différentiables $g_i$ vérifiant la condition de Slater, elle équivaut aux conditions KKT.

<!--en:8764d31a-->
L'étape supplémentaire de projection ralentit-elle la descente de gradient ? Remarquablement non, et la non-expansivité en fournit une démonstration en trois lignes.

<!--en:7a541b5f-->
**Proposition (la PGD contracte au moins aussi vite que la descente de gradient).** *Soient $C$ un ensemble convexe fermé non vide, $f$ une fonction deux fois continûment différentiable vérifiant $\mu\mathbf{I} \preceq \nabla^2 f \preceq L\mathbf{I}$ pour certains $0 < \mu \le L$, $\mathbf{x}^\star$ le minimiseur de $f$ sur $C$ et $\eta > 0$. Alors les itérés de l':eqref:`eq_mdl-opt-pgd` vérifient*

<!--en:203438c2-->
**Démonstration.** (i) Comme $\mathbf{x}^\star$ est un point fixe de la PGD, nous pouvons écrire $\mathbf{x}^\star = \Pi_C(\mathbf{b})$ avec $\mathbf{b} = \mathbf{x}^\star - \eta\nabla f(\mathbf{x}^\star)$. (ii) Ce choix de $\mathbf{b}$ constitue l'étape clé : appliquer la non-expansivité à $\mathbf{x}_k - \eta\nabla f(\mathbf{x}_k)$ et à $\mathbf{b}$ efface purement et simplement la projection,

<!--en:ad13a624-->
(iii) D'après le théorème fondamental de l'analyse le long du segment joignant $\mathbf{x}^\star$ à $\mathbf{x}_k$, nous avons $\nabla f(\mathbf{x}_k) - \nabla f(\mathbf{x}^\star) = \bar{\mathbf{H}}(\mathbf{x}_k - \mathbf{x}^\star)$, où $\bar{\mathbf{H}} = \int_0^1 \nabla^2 f(\mathbf{x}^\star + t(\mathbf{x}_k - \mathbf{x}^\star))\,dt$. Cette hessienne moyennée est symétrique et toutes ses valeurs propres appartiennent à $[\mu, L]$, si bien que chaque valeur propre de $\mathbf{I} - \eta\bar{\mathbf{H}}$ est de la forme $1 - \eta h$ avec $h \in [\mu, L]$ et de valeur absolue au plus $\rho$. Le membre de droite vaut donc au plus $\rho\,\|\mathbf{x}_k - \mathbf{x}^\star\|$. $\blacksquare$

<!--en:79b0690d-->
Une fois la projection éliminée à l'étape (ii), il ne reste plus que la contraction de la descente de gradient sans contrainte. Pour une forme quadratique $f = \tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$, nous avons $\bar{\mathbf{H}} = \mathbf{A}$, et l'étape (iii) restitue exactement le facteur mode par mode $|1 - \eta\lambda_i(\mathbf{A})|$ de la :numref:`sec_mdl-gradient-based-optimization`, strictement inférieur à $1$ dès que $0 < \eta < 2/L$. Pour une fonction convexe $L$-lisse $f$ qui n'est pas fortement convexe, la PGD de pas $\eta = 1/L$ conserve de même la vitesse en $O(1/k)$ sur la valeur de l'objectif de la descente de gradient :cite:`Nesterov.2018`.

<!--en:732dfb84-->
Testons à quel point le facteur de contraction $\rho$ est serré en pratique. Considérons la forme quadratique mal conditionnée $f(\mathbf{x}) = \tfrac12(x_1^2 + 1000\,x_2^2)$, de nombre de conditionnement $\kappa = 10^3$, minimisée sur le demi-espace $x_1 + x_2 \ge 1$ (écrit $g(\mathbf{x}) = 1 - x_1 - x_2 \le 0$). Nous pouvons résoudre les conditions KKT à la main : le minimiseur sans contrainte $\mathbf{0}$ n'étant pas réalisable, la contrainte est nécessairement active. La stationnarité, $(x_1, 1000\,x_2) - \lambda(1, 1) = \mathbf{0}$, donne $x_1 = \lambda$ et $x_2 = \lambda/1000$, et leur substitution dans $x_1 + x_2 = 1$ fournit $\lambda^\star = 1000/1001 \approx 0.999$, $\mathbf{x}^\star = (1000/1001,\; 1/1001) \approx (0.999, 0.001)$ et $p^\star = 500/1001 \approx 0.4995$.

<!--en:91a77350-->
Exécutons maintenant la PGD avec le pas $\eta = 0.0015$, largement sous la limite de stabilité $2/L = 0.002$. La proposition garantit un facteur par pas de $\rho = \max(1 - \eta,\ |1 - 1000\,\eta|) = 0.9985$. En partant de $(3, 4)$, à distance $4.47$ de $\mathbf{x}^\star$, cette borne prédit jusqu'à $\log(4.47 \times 10^6)/\log(1/\rho) \approx 10{,}200$ pas pour atteindre la distance $10^{-6}$. Le code ci-dessous exécute la PGD et examine le pire rapport sur un pas, le nombre réel de pas, l'instant à partir duquel chaque pas heurte le bord, le taux de contraction le long du bord et le gradient final.

<!--en:c50285cf-->
Le plus grand rapport observé sur un pas, $0.9977$, s'approche de $\rho = 0.9985$, de sorte que la borne dans le pire cas par pas est presque atteinte. Le nombre total de pas réserve toutefois une bonne surprise : $738$ pas au lieu de $10{,}200$. Les indicateurs affichés en révèlent la raison : la trajectoire se déroule en deux phases bien distinctes. Durant la première phase, la contrainte reste inactive après le pas initial : la coordonnée raide $x_2$ s'effondre en quelques dizaines d'itérations, tandis que la coordonnée plate $x_1$ rampe vers l'intérieur d'un facteur $1 - \eta$ par pas, exactement comme en descente de gradient sans contrainte. Atteindre la droite frontière depuis $x_1 = 3$ demande environ $\log 3 / \eta \approx 730$ pas. À partir du pas $733$, chaque mise à jour franchit la frontière et est projetée sur la droite $x_1 + x_2 = 1$. Le long de cette droite, la forme quadratique présente une courbure $(1 + 1000)/2 = 500.5$, de sorte que la distance à $\mathbf{x}^\star$ se contracte d'un facteur $1 - 500.5\,\eta = 0.249$ par pas, vitesse exacte d'une descente de gradient unidimensionnelle le long de la droite, et une poignée de pas supplémentaires suffit à achever le calcul. Alors que $\rho$ doit se prémunir contre la pire courbure dans tout le plan, une fois la contrainte devenue active seule importe la courbure *le long de la frontière*. Observons enfin le gradient à la terminaison : $(0.999, 0.999) = \lambda^\star(1, 1) = -\lambda^\star\nabla g$. Loin de s'annuler, il nous restitue directement le multiplicateur $\lambda^\star = 1000/1001$ que nous avions établi à la main.

<!--en:1be411be-->
La PGD est un outil de référence dès que $\Pi_C$ se calcule à faible coût. Les contraintes de positivité projettent sur l'orthant positif en annulant simplement les éléments négatifs, et les contraintes de norme maximale sur les lignes d'une matrice de poids ramènent chaque ligne sur une boule après chaque mise à jour. L'application sans doute la plus célèbre en apprentissage profond est la génération d'exemples antagonistes par montée de gradient projetée sur une perturbation d'entrée $\boldsymbol{\delta}$ vérifiant $\|\boldsymbol{\delta}\|_\infty \le \epsilon$, où la projection se contente d'écrêter chaque élément sur $[-\epsilon, \epsilon]$ :cite:`Madry.Makelov.Schmidt.ea.2018`. Gardons à l'esprit que l'écrêtage du gradient utilise lui aussi une projection sur une boule, mais qu'il projette le *vecteur de gradient* plutôt que les paramètres : ce n'est donc la PGD d'aucune contrainte sur les poids (l'exercice :exref:`ex_mdl-constrained-projected-fixed-points` met en évidence cette différence). Ce qu'assure en revanche l'écrêtage, c'est un pas qui demeure sûr là où la courbure croît avec le gradient (:numref:`subsec_mdl-relaxed-smoothness`).

<!--en:09ad72b6-->
### Projection sur le simplexe

<!--en:80593b7c-->
Les poids d'attention et les probabilités de classes vivent sur le **simplexe des probabilités** $\Delta = \{\mathbf{x} : \mathbf{x} \ge 0,\; \sum_i x_i = 1\}$. Étant donné un vecteur de scores réels $\mathbf{y}$, comment trouver le point de $\Delta$ qui en est le plus proche ? Le problème

<!--en:e2a099d1-->
est un petit **programme quadratique** (QP), c'est-à-dire un objectif quadratique convexe soumis à des contraintes affines, et les conditions KKT le ramènent à la recherche d'un unique scalaire. Introduisons un multiplicateur $\tau$ pour la contrainte de somme et des multiplicateurs $\lambda_i \ge 0$ pour les contraintes de positivité $-x_i \le 0$. La stationnarité donne $x_i - y_i + \tau - \lambda_i = 0$, et la complémentarité sépare les coordonnées en deux groupes. Partout où $x_i > 0$, nous devons avoir $\lambda_i = 0$ et donc $x_i = y_i - \tau$. Partout où $x_i = 0$, la stationnarité donne $\lambda_i = \tau - y_i$, et la réalisabilité duale $\lambda_i \ge 0$ impose $y_i \le \tau$. En réunissant les deux cas, nous obtenons

<!--en:a7567159-->
Autrement dit, projeter sur le simplexe consiste simplement à translater chaque score vers le bas d'un même seuil $\tau$ et à tronquer à zéro les valeurs négatives. Fait remarquable, cette formule de seuillage satisfait automatiquement la stationnarité, la complémentarité, la réalisabilité duale et la positivité pour *tout* $\tau$ ; le seul budget de somme unité $\sum_i x_i = 1$ suffit à déterminer $\tau$. Comme le membre de gauche $\varphi(\tau) = \sum_i \max(y_i - \tau, 0)$ est continu, affine par morceaux et strictement décroissant partout où il est strictement positif, il existe un unique $\tau$ solution de $\varphi(\tau) = 1$.

<!--en:511c9c0a-->
Un rapide calcul à la main montre comment trouver $\tau$. Prenons le vecteur déjà trié $\mathbf{y} = (0.9, 0.5, -0.2)$ et supposons que les $k$ plus grands scores survivent strictement au-dessus de zéro. Le budget $\sum_{j \le k}(y_j - \tau) = 1$ prédit alors le seuil candidat $\tau_k = (\sum_{j \le k} y_j - 1)/k$, qui n'est cohérent que si le $k$-ième score demeure strictement supérieur à $\tau_k$ :

<!--en:4174c0d5-->
* $k = 1$ : $\tau_1 = -0.1$, et $y_1 = 0.9 > \tau_1$ ;

<!--en:458a2c11-->
* $k = 2$ : $\tau_2 = 0.2$, et $y_2 = 0.5 > \tau_2$ ;

<!--en:ab7ce4bb-->
* $k = 3$ : $\tau_3 \approx 0.067$, mais $y_3 = -0.2 < \tau_3$.

<!--en:caabe2a3-->
Le plus grand choix valide est $k = 2$, ce qui donne $\tau = 0.2$ et $\mathbf{x}^\star = (0.7, 0.3, 0)$ (:numref:`fig_mdl-opt-simplex-threshold`). À titre de comparaison, le softmax appliqué aux mêmes scores renvoie $(0.50, 0.33, 0.17)$, laissant chaque élément strictement positif.

<!--en:88237bd5-->
![Projection de $\mathbf{y}=(0.9,0.5,-0.2)$ sur le simplexe des probabilités en (a) : chaque score est abaissé du seuil $\tau=0.2$ puis tronqué à zéro, $\tau$ étant déterminé de façon unique par $\sum_i x_i=1$. Le softmax sur les mêmes scores en (b) maintient chaque coordonnée strictement positive.](../img/mdl-opt-simplex-threshold.svg)

<!--en:4054936f-->
Deux constats simples transforment cette vérification manuelle en algorithme général. Premièrement, le *support* $\{i : x_i^\star > 0\}$ est toujours formé des plus grands scores : si $y_i > y_j$ et $x_j^\star > 0$, alors $x_i^\star \ge y_i - \tau > y_j - \tau = x_j^\star > 0$. (Les contraintes de signe *actives* correspondent aux coordonnées nulles restantes.) Deuxièmement, une fois les scores triés selon $u_1 \ge \cdots \ge u_n$, le test $u_k > \tau_k$ est vérifié pour tout $k$ jusqu'à la vraie taille du support et échoue au-delà. En effet, réarranger $u_k > \tau_k$ donne $\sum_{j < k}(u_j - u_k) < 1$, ce qui n'est autre que $\varphi(u_k) < 1 = \varphi(\tau)$ ; comme $\varphi$ est strictement décroissante, cela équivaut à $u_k > \tau$. Nous trions donc $\mathbf{y}$, retenons le plus grand $k$ tel que $u_k > \tau_k$ et posons $\tau = \tau_k$, en temps $O(n \log n)$ :cite:`Held.Wolfe.Crowder.1974,Duchi.Shalev-Shwartz.Singer.ea.2008`.

<!--en:460011a7-->
Appliquée à des scores d'attention, cette projection sur le simplexe est connue sous le nom de *sparsemax* :cite:`Martins.Astudillo.2016`, car elle attribue un poids exactement nul aux positions de faible score. Le softmax et le sparsemax ne diffèrent que par un terme de régularisation : développer le carré de la distance montre que le sparsemax maximise $\mathbf{y}^\top\mathbf{x} - \tfrac12\|\mathbf{x}\|^2$ sur $\Delta$, tandis que le softmax maximise $\mathbf{y}^\top\mathbf{x} + H(\mathbf{x})$, remplaçant la pénalité quadratique par l'entropie de Shannon (:numref:`sec_mdl-lagrangian-duality`).

<!--en:8734eafe-->
Chaque fois que nous implémentons une projection, il est de bonne méthode d'en vérifier la sortie. Les résidus KKT constituent le premier test naturel, encore faut-il prendre garde à ceux qui sont réellement discriminants. La cellule ci-dessous teste six scores aléatoires à la fois pour la valeur calculée de $\tau$ et pour une valeur perturbée $\tau + 0.3$, puis contrôle le certificat d'optimalité issu de l'inégalité de l'angle obtus de l':eqref:`eq_mdl-opt-proj-variational`. Comme le membre de gauche de l':eqref:`eq_mdl-opt-proj-variational` est affine en $\mathbf{x}$, son maximum sur $\Delta$ est atteint en un sommet, de sorte qu'il suffit de tester les $n$ vecteurs de la base canonique $\mathbf{e}_i$ pour certifier tout le simplexe.

<!--en:b2effafc-->
En général, trois à cinq des six coordonnées sont mises exactement à zéro ; ce sont les contraintes de positivité actives, chacune portant le multiplicateur strictement positif $\tau - y_i$. Remarquons le piège de diagnostic : la stationnarité, la complémentarité et la réalisabilité duale sont toutes vérifiées aux erreurs d'arrondi près *aussi bien* pour la bonne valeur de $\tau$ que pour la mauvaise. Seule la contrainte de somme décèle l'erreur, si bien que vérifier ces trois seuls résidus ne permet pas de valider la solution. Le certificat aux sommets, lui, le permet : constater que $\max_i (\mathbf{y} - \mathbf{x}^\star)^\top(\mathbf{e}_i - \mathbf{x}^\star) \le 0$ aux erreurs d'arrondi près prouve qu'aucun point du simplexe n'est plus proche de $\mathbf{y}$.

<!--en:1529c3d8-->
## Opérateurs proximaux et descente par coordonnées

<!--en:3f65a794-->
### Seuillage doux et opérateur proximal

<!--en:c18103f7-->
Une frontière rigide n'est pas le seul moyen de maîtriser les poids. Le **lasso** :cite:`Tibshirani.1996` remplace une paroi rigide par une pénalité $\ell_1$ anguleuse ajoutée à une perte des moindres carrés,

<!--en:3f97adc0-->
dont le minimiseur annule typiquement exactement de nombreuses coordonnées. Nous notons à dessein $\lambda$ le poids de la pénalité, car il joue le rôle d'un multiplicateur de Lagrange associé à une contrainte de norme $\|\mathbf{w}\|_1 \le c$ : tout minimiseur de $F$ minimise également la perte des moindres carrés sous le budget $\ell_1$ égal à $c$ qu'il consomme, et réciproquement tout budget $c > 0$ correspond à une certaine pénalité $\lambda$. La :numref:`subsec_mdl-weight-decay-duality` démontre les deux sens, aussi bien pour le lasso que pour la décroissance des poids $\ell_2$.

<!--en:97537f1d-->
Pour observer numériquement ce qu'il se passe, implantons un vecteur creux $\mathbf{w}$ dans $\mathbb{R}^8$ comportant cinq coordonnées nulles, générons $n = 100$ observations linéaires bruitées et fixons $\lambda = 3$. Nous choisissons le pas $\eta = 1/L$, où $L = \lambda_{\max}(\mathbf{A}^\top\mathbf{A})$ est la plus grande valeur propre de $\mathbf{A}^\top\mathbf{A}$ et la constante de régularité du terme des moindres carrés.

<!--en:06eb0212-->
Ici, $L$ tombe généralement entre $130$ et $190$, tandis que les carrés des normes des colonnes $\|\mathbf{a}_j\|^2$ de $\mathbf{A}$ se situent autour de $100$.

<!--en:d8237e1b-->
L'algorithme le plus naïf à essayer est la descente de sous-gradient. Rappelons d'après la :numref:`sec_mdl-convexity` que les sous-gradients de $|w|$ valent $\mathrm{sign}(w)$ pour $w \neq 0$ et l'intervalle entier $[-1, 1]$ au point anguleux $w = 0$. Retenir $\mathrm{sign}(\mathbf{w})$ à chaque pas donne la mise à jour $\mathbf{w} \leftarrow \mathbf{w} - \eta\left(\mathbf{A}^\top(\mathbf{A}\mathbf{w} - \mathbf{b}) + \lambda\,\mathrm{sign}(\mathbf{w})\right)$. Retrouve-t-elle les cinq zéros ?

<!--en:bd403d4e-->
Elle échoue complètement à produire des zéros exacts. Aucune coordonnée ne tombe sur zéro, et les cinq coordonnées *nulles* (celles implantées à zéro) changent de signe à presque chaque itération, oscillant de part et d'autre avec une amplitude d'environ $\eta\lambda$. Le coupable est le point anguleux en zéro. En la vraie solution du lasso, le gradient de la partie lisse sur une coordonnée nulle est de module strictement inférieur à $\lambda$. Près de zéro, le terme de pénalité $-\eta\lambda\,\mathrm{sign}(w_j)$ domine donc le pas et projette systématiquement la coordonnée de l'autre côté de zéro d'environ $\eta\lambda$. Comme la descente de sous-gradient choisit à chaque pas une unique pente dans l'intervalle $[-\lambda, \lambda]$, un pas fixe ne peut jamais s'arrêter sur la pente exacte qui compense le gradient lisse.

<!--en:2a6d8839-->
Le remède est simple : au lieu de linéariser la pénalité anguleuse, traitons-la *exactement*. Commençons en dimension un en minimisant $\lambda|x| + \tfrac12(x - z)^2$ sur $x \in \mathbb{R}$. L'objectif étant convexe, $x$ est optimal si et seulement si $0$ appartient à l'ensemble de ses sous-gradients :

<!--en:2b775dc5-->
* Si $x \neq 0$, l'objectif est différentiable en $x$, de sorte que $\lambda\,\mathrm{sign}(x) + x - z = 0$. Lorsque $x > 0$, cela donne $x = z - \lambda$, ce qui exige $z > \lambda$ ; lorsque $x < 0$, cela donne $x = z + \lambda$, ce qui exige $z < -\lambda$.

<!--en:1e8a04c0-->
* Si $x = 0$, les sous-gradients forment l'intervalle $[-\lambda, \lambda] - z$, qui contient $0$ si et seulement si $|z| \le \lambda$.

<!--en:88aca6e5-->
Ces deux cas partitionnent la droite réelle et se réunissent en l'opérateur de **seuillage doux**,

<!--en:4cb4e898-->
Toute entrée de module au plus $\lambda$ est ramenée exactement à zéro, tandis que les entrées plus grandes sont rapprochées de zéro d'une quantité $\lambda$. Par exemple, pour $\lambda = 0.7$, $z = 0.5$ a pour image $0$, $z = 2$ a pour image $1.3$ et $z = -2$ a pour image $-1.3$ (:numref:`fig_mdl-opt-soft-threshold`). Cette zone morte $[-\lambda, \lambda]$ est précisément le mécanisme par lequel la régularisation $\ell_1$ engendre une parcimonie exacte, alors que la régularisation $\ell_2$ ne fait que contracter les poids vers zéro sans jamais les annuler.

<!--en:124f61ce-->
![Seuillage doux $\mathrm{prox}_{\lambda|\cdot|}(z)$ pour $\lambda = 0.7$ (trait plein). Les entrées situées dans la zone morte $[-\lambda, \lambda]$ sont envoyées sur $0$, comme $z = 0.5$, et toute autre entrée est rapprochée de $0$ d'une quantité $\lambda$, comme $z = 2$. La droite en tirets représente l'identité. La droite en pointillés montre l'application analogue pour la pénalité quadratique $\tfrac12 x^2$, qui divise chaque entrée par deux et n'envoie sur zéro que $z = 0$.](../img/mdl-opt-soft-threshold.svg)

<!--en:ba42acd8-->
Le seuillage doux est un cas particulier d'une opération beaucoup plus générale. L'**opérateur proximal** d'une fonction $\psi$ arbitre entre la diminution de $\psi(\mathbf{x})$ et la proximité à un point de référence $\mathbf{z}$ :

<!--en:6ceb6e5b-->
Cette application est bien définie pour toute fonction *convexe fermée propre* $\psi$, c'est-à-dire convexe, à valeurs dans $\mathbb{R} \cup \{+\infty\}$, finie en au moins un point et d'épigraphe fermé. Sous ces conditions, l'objectif de l':eqref:`eq_mdl-opt-prox` est $1$-fortement convexe et admet par conséquent un unique minimiseur :cite:`Parikh.Boyd.2014`.

<!--en:93a4d220-->
Trois cas particuliers montrent comment l'opérateur proximal unifie des notions que nous connaissons déjà :

<!--en:88cc9f1d-->
* Lorsque $\psi = 0$, l'opérateur proximal est simplement l'application identité.

<!--en:3c483480-->
* Lorsque $\psi$ est la *fonction indicatrice* d'un convexe fermé $C$ (égale à $0$ sur $C$ et à $+\infty$ ailleurs), tout minimiseur appartient nécessairement à $C$, de sorte que l'opérateur proximal se réduit à la projection euclidienne $\mathrm{prox}_\psi = \Pi_C$. Les opérateurs proximaux généralisent les projections des ensembles aux fonctions.

<!--en:d11e8a0c-->
* Lorsque $\psi = \lambda\|\cdot\|_1$, l'objectif se sépare entièrement selon les coordonnées, si bien que l'opérateur proximal applique le seuillage doux de l':eqref:`eq_mdl-opt-soft-threshold` coordonnée par coordonnée.

<!--en:a61c63d7-->
L'exercice :exref:`ex_mdl-constrained-group-lasso-prox` calcule l'opérateur proximal de la norme euclidienne, qui annule tout un bloc de poids d'un seul coup, et l'exercice :exref:`ex_mdl-convexity-moreau-decomposition` montre que la somme de l'opérateur proximal d'une norme et de la projection sur sa boule duale égale l'identité.

<!--en:62e1f35c-->
### Descente de gradient proximale

<!--en:bdb3a728-->
L'objectif du lasso présente la forme composite $F = s + \psi$, associant une perte lisse $s$ à une pénalité non lisse $\psi$ dont l'opérateur proximal s'évalue à faible coût. Supposons $s$ convexe à gradient $L$-lipschitzien, $\psi$ convexe fermée propre et $0 < \eta \le 1/L$. D'après le lemme de descente (:numref:`sec_mdl-gradient-based-optimization`, avec $1/\eta \ge L$), $s$ est majorée par le modèle quadratique $s(\mathbf{x}_k) + \nabla s(\mathbf{x}_k)^\top(\mathbf{x} - \mathbf{x}_k) + \tfrac{1}{2\eta}\|\mathbf{x} - \mathbf{x}_k\|^2$. Plutôt que de linéariser aussi $\psi$, nous minimisons la somme de ce majorant quadratique de $s$ et de la fonction $\psi$ *exacte*. La mise sous forme canonique montre que le minimiseur s'écrit

<!--en:35f13d69-->
soit un pas de gradient ordinaire sur la partie lisse suivi d'un pas proximal sur la partie anguleuse. L'itération de cette mise à jour,

<!--en:e22965fb-->
donne la **descente de gradient proximale**, connue sous le nom d'**ISTA** (algorithme itératif de contraction et seuillage, iterative shrinkage-thresholding algorithm) lorsque $\psi = \lambda\|\cdot\|_1$. Elle englobe à la fois la descente de gradient projetée (en prenant pour $\psi$ l'indicatrice de $C$) et la descente de gradient ordinaire (en prenant $\psi = 0$).

<!--en:ede157e7-->
Bien que $F$ ne soit pas différentiable, la descente de gradient proximale de pas $\eta = 1/L$ atteint la même vitesse en $O(1/k)$ que la descente de gradient lisse : $F(\mathbf{x}_k) - F^\star \le L\|\mathbf{x}_0 - \mathbf{x}^\star\|^2/(2k)$ (:citet:`Beck.Teboulle.2009`, théorème 3.1). En outre, si $s$ est deux fois continûment différentiable et $\mu$-fortement convexe ($\mu\mathbf{I} \preceq \nabla^2 s$), notre démonstration de contraction de la PGD se transpose mot pour mot, car elle n'utilise que le fait que $\mathbf{x}^\star$ est un point fixe et que $\mathrm{prox}_{\eta\psi}$ est non expansif tout comme $\Pi_C$ (l'exercice :exref:`ex_mdl-convexity-accelerated-proximal-gradient` le démontre).

<!--en:d427314f-->
Pour le lasso, le pas proximal est un seuillage doux de seuil $\eta\lambda$, qui rabat directement à zéro toute coordonnée située à moins de $\eta\lambda$ de zéro. Ce seuil correspond exactement à l'amplitude des oscillations parasites de la descente de sous-gradient ; ISTA devrait donc maintenir proprement à zéro les coordonnées nulles. Vérifions-le.

<!--en:fce9cfda-->
Au bout des mêmes cinquante itérations, et pour le même coût par pas que la descente de sous-gradient, ISTA retrouve exactement le vrai support, mettant à zéro les cinq coordonnées nulles et laissant non nulles les trois coordonnées actives. Ces trois éléments se situent à environ $0.05$ des valeurs implantées ; ils ne peuvent guère s'en approcher davantage, car la pénalité $\ell_1$ contracte même la vraie solution du lasso vers zéro d'environ $\lambda/\|\mathbf{a}_j\|^2 \approx 0.03$.

<!--en:4d9571de-->
### Descente par coordonnées

<!--en:d78978af-->
Vous pouvez omettre cette sous-section en première lecture : la descente par coordonnées est le solveur de référence pour le lasso, bien que ce ne soit pas ainsi que l'on entraîne les réseaux de neurones.

<!--en:d357e652-->
Sur le lasso, minimiser suivant une seule coordonnée $w_j$ en maintenant toutes les autres fixes ramène exactement au problème unidimensionnel que nous venons de résoudre. Soit $\mathbf{r}_{-j} = \mathbf{b} - \sum_{i \neq j}\mathbf{a}_i w_i$ le résidu calculé sans la coordonnée $j$. Le $j$-ième sous-problème, $\tfrac12\|\mathbf{a}_j w_j - \mathbf{r}_{-j}\|^2 + \lambda|w_j|$, est égal à $\|\mathbf{a}_j\|^2\left(\tfrac12(w_j - c_j/\|\mathbf{a}_j\|^2)^2 + (\lambda/\|\mathbf{a}_j\|^2)|w_j|\right)$ à une constante additive près, où $c_j = \mathbf{a}_j^\top\mathbf{r}_{-j}$. Le seuillage doux de seuil $\lambda/\|\mathbf{a}_j\|^2$ le résout sous forme explicite :

<!--en:c804bd73-->
Dès que la corrélation $c_j$ d'une caractéristique avec le résidu courant est de module au plus $\lambda$, son poids est immédiatement mis à zéro. Balayer cycliquement les coordonnées avec cette mise à jour constitue l'algorithme au cœur de la bibliothèque largement répandue `glmnet` :cite:`Friedman.Hastie.Tibshirani.2010`. En mettant à jour le résidu de manière incrémentale après chaque modification de coordonnée, un balayage complet des $d$ coordonnées a le même coût qu'une seule évaluation du gradient.

<!--en:e2cf5614-->
Le même principe s'applique à tout objectif différentiable $f$ doté de constantes de régularité par coordonnée $L_j$,

<!--en:a3a5856d-->
où la minimisation du majorant quadratique par rapport à $t$ produit la mise à jour de **descente par coordonnées**

<!--en:fef6bcd5-->
Comme $L_j$ mesure la courbure le long d'un seul axe, elle peut être nettement inférieure à la constante globale de régularité $L$, autorisant des pas plus grands : dans notre problème de lasso, $L_j = \|\mathbf{a}_j\|^2 \approx 100$, contre $L \in [130, 190]$. Pour une forme quadratique définie positive $f(\mathbf x)=\tfrac12\mathbf x^\top\mathbf{A}\mathbf x-\mathbf b^\top\mathbf x$, le majorant est exact avec $L_j = A_{jj}$, et la mise à jour

<!--en:af85d9c1-->
minimise exactement $f$ le long de la coordonnée $j$. Balayer cycliquement toutes les coordonnées redonne l'itération classique de Gauss–Seidel pour $\mathbf{A}\mathbf x = \mathbf b$.

<!--en:3ac6ec87-->
De combien un balayage par coordonnées est-il plus rapide qu'un pas d'ISTA de même coût ? Comptons combien de passages sur les données demande chaque méthode pour faire descendre l'écart d'objectif $F(\mathbf{w}) - F^\star$ sous $10^{-8}$ sur notre problème de lasso.

<!--en:a811257b-->
Sur le graphique logarithmique, les deux méthodes tracent des droites, signe d'une convergence linéaire, mais la descente par coordonnées plonge beaucoup plus vite, atteignant typiquement un écart de $10^{-8}$ en quatre à six balayages contre une douzaine à vingt-cinq pas pour ISTA. Rien de ce que nous avons démontré dans cette section ne prédit cette accélération exacte. Les vitesses théoriques les plus fines pour la descente par coordonnées sont établies lorsque les coordonnées sont tirées au hasard :cite:`Nesterov.2012` ; les balayages cycliques comme le nôtre convergent eux aussi à une vitesse garantie, mais avec des constantes moins favorables :cite:`Beck.Tetruashvili.2013`.

<!--en:4bd45453-->
La descente par coordonnées souffre toutefois d'une limite importante. Si un point anguleux non lisse ne se sépare pas selon les coordonnées, la descente par coordonnées peut rester bloquée loin de l'optimum : pour $f(x, y) = \max(|x|, |y|)$ en $(1, 1)$, se déplacer suivant $x$ seul ou suivant $y$ seul ne peut diminuer $f$, bien que le minimum global $0$ se trouve à l'origine. La descente par coordonnées réussit sur le lasso précisément parce que sa pénalité non lisse $\lambda\sum_j |w_j|$ est séparable selon les coordonnées :cite:`Tseng.2001`. Pour les modèles linéaires parcimonieux et la minimisation alternée par blocs, elle demeure la méthode de choix. Pour l'entraînement des réseaux de neurones denses, en revanche, elle ne joue aucun rôle, car les accélérateurs matériels modernes sont conçus pour des multiplications matricielles parallèles plutôt que pour des mises à jour scalaires séquentielles.

<!--en:7d63bb3a-->
Notons enfin un motif récurrent dans tout ce que nous avons fait au fil de cette section : chaque fois que nous cherchions un multiplicateur, nous commencions par résoudre en $\mathbf{x}$. Dans la :numref:`sec_mdl-lagrangian-duality`, nous renversons la perspective et demandons comment calculer *directement* les multiplicateurs, et comment n'importe quel choix de multiplicateurs fournit un certificat prouvant qu'aucun point réalisable ne peut battre un minorant donné. Notre exemple d'écrêtage, avec $\lambda^\star = 4$ et $p^\star = 8$, en constituera le point de départ.

<!--en:30ac03ff-->
## Résumé

<!--en:b098ac35-->
En un optimum sous contraintes, le gradient n'a aucune raison de s'annuler ; c'est plutôt qu'aucune direction réalisable ne peut faire diminuer l'objectif. Pour une unique contrainte d'égalité vérifiant $\nabla h(\mathbf{x}^\star) \neq \mathbf{0}$, cela se traduit par $\nabla f + \nu\nabla h = \mathbf{0}$ pour un multiplicateur de Lagrange $\nu$ qui mesure l'intensité avec laquelle la solution appuie contre la contrainte. L'ajout de contraintes d'inégalité conduit aux quatre conditions KKT, où la réalisabilité duale ($\lambda_i \ge 0$) impose des parois unilatérales et où la complémentarité ($\lambda_i g_i = 0$) annule le multiplicateur de toute contrainte inactive. Pour les problèmes convexes, tout point KKT est un minimum global, et sous une condition de qualification des contraintes (telle que LICQ ou la condition de Slater), tout minimum est un point KKT.

<!--en:6f2ced4d-->
Pour calculer des solutions sous contraintes de manière itérative, la descente de gradient projetée fait suivre chaque pas de gradient d'une projection euclidienne $\Pi_C$. Comme la projection sur un convexe fermé est unique, caractérisée par l'inégalité de l'angle obtus et non expansive, la descente de gradient projetée conserve la vitesse de convergence de la descente de gradient sans contrainte. Les projections sur une boule, un demi-espace et le simplexe des probabilités se ramènent chacune à la détermination d'un unique multiplicateur scalaire. Enfin, l'opérateur proximal généralise la projection des ensembles aux fonctions non lisses : le seuillage doux est l'opérateur proximal de $\lambda|\cdot|$, et tant ISTA que la descente par coordonnées s'en servent pour résoudre le lasso avec des zéros exacts hors de portée de la descente de sous-gradient.

<!--en:2294243a-->
## Exercices

<!--en:f75c9832-->
1. **Contraintes dégénérées.** La condition de Lagrange de l':eqref:`eq_mdl-opt-lagrange-condition` et les conditions KKT de l':eqref:`eq_mdl-opt-kkt` ne sont garanties en un minimum que sous une condition de qualification des contraintes. Chacun des problèmes suivants en viole une.
    1. Minimisez $f(\mathbf{x}) = x_1 + x_2^2$ sur $\mathbb{R}^3$ sous les contraintes $h_1(\mathbf{x}) = x_3 = 0$ et $h_2(\mathbf{x}) = x_3 - x_1^2 = 0$. Montrez que l'ensemble réalisable est une droite, trouvez le minimiseur et montrez que les deux gradients de contraintes sont non nuls partout. Montrez qu'aucun couple de multiplicateurs $\nu_1, \nu_2$ ne vérifie $\nabla f + \nu_1 \nabla h_1 + \nu_2 \nabla h_2 = \mathbf{0}$ au minimiseur. Décrivez cette même droite par deux autres contraintes d'égalité pour lesquelles des multiplicateurs existent. Une qualification des contraintes est-elle une propriété de l'ensemble réalisable ou des fonctions qui le décrivent ?
    1. Minimisez $f(x) = x$ sur $\mathbb{R}$ sous la contrainte $x^2 \le 0$. Trouvez $p^\star$ et montrez qu'aucun $\lambda \ge 0$ ne vérifie la condition de stationnarité KKT au minimiseur. Laquelle des conditions LICQ et de Slater est mise en défaut ? Expliquez pourquoi pour chacune d'elles.
    1. Minimisez $f(x) = x$ sur $\mathbb{R}$ sous la contrainte $-x \le 0$ écrite deux fois, $g_1(x) = g_2(x) = -x$. Montrez que LICQ échoue tandis que la condition de Slater est vérifiée. Trouvez tous les couples $(\lambda_1^\star, \lambda_2^\star)$ satisfaisant les conditions KKT au minimiseur. Sous les contraintes relaxées $-x \le u_1$ et $-x \le u_2$, calculez la valeur optimale $p^\star(u_1, u_2)$ et vérifiez que tout couple KKT satisfait $p^\star(\mathbf{u}) \ge p^\star(\mathbf{0}) - \boldsymbol{\lambda}^{\star\top}\mathbf{u}$ pour tout $\mathbf{u}$. La fonction $p^\star$ est-elle différentiable en $\mathbf{0}$, et qu'est-ce qui remplace la relation $\boldsymbol{\lambda}^\star = -\nabla p^\star(\mathbf{0})$ ?
   :exlabel:`ex_mdl-constrained-degenerate-constraints`

<!--en:ad250440-->
1. **Points fixes projetés.** Pour un convexe fermé $C$, les points fixes de la descente de gradient projetée de l':eqref:`eq_mdl-opt-pgd` sont les points stationnaires sous contraintes, quel que soit le pas $\eta > 0$.
    1. Soit $C = \{\mathbf{x} : \mathbf{x} \ge 0\}$. Montrez que $\mathbf{x}^\star$ est un point fixe si et seulement si, pour chaque coordonnée $i$, ou bien $\partial f / \partial x_i (\mathbf{x}^\star) = 0$ et $x_i^\star \ge 0$, ou bien $\partial f / \partial x_i (\mathbf{x}^\star) > 0$ et $x_i^\star = 0$. Montrez que ces conditions sont les conditions KKT associées aux contraintes $-x_i \le 0$, et exprimez les multiplicateurs à l'aide de $\nabla f(\mathbf{x}^\star)$.
    1. L'écrêtage du gradient effectue la mise à jour $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\,\Pi_{B_c}(\nabla f(\mathbf{x}_k))$, où $B_c = \{\mathbf{z} : \|\mathbf{z}\| \le c\}$. Trouvez les points fixes de cette mise à jour et comparez-les à ceux de la descente de gradient projetée sur la boule des paramètres $\{\mathbf{x} : \|\mathbf{x}\| \le r\}$. Laquelle de ces deux mises à jour résout un problème sous contrainte ?
    1. Des poids binaires restreignent un paramètre à l'ensemble non convexe $C = \{-1, 1\}$, et projeter sur $C$ arrondit à l'élément le plus proche (à $1$ en cas d'égalité). Soit $f(x) = \tfrac12 (x - a)^2$ avec $0 < a < 1$. Pour quels pas $x = 1$ est-il un point fixe de l':eqref:`eq_mdl-opt-pgd`, et pour quels pas $x = -1$ en est-il un ? Que font les itérés lorsque $\eta$ dépasse ces deux plages ? Quel point minimise $f$ sur $C$ ? L'un des deux points vérifie-t-il $f'(x^\star)(x - x^\star) \ge 0$ pour tout $x \in C$ ? Quelle étape du raisonnement sur les points fixes tombe en défaut pour cet ensemble ?
    1. Exécutez la cellule de PGD sur le demi-espace avec $\eta = 2.2/1000$ au lieu de $0.0015$. La projection est non expansive ; pourquoi l'exécution diverge-t-elle malgré tout ? Quel facteur de la proposition de contraction dépasse $1$ ?
   :exlabel:`ex_mdl-constrained-projected-fixed-points`

<!--en:96f784cf-->
1. [code] **Sparsemax et boule $\ell_1$.** La fonction `project_simplex` calcule la projection sur le simplexe de l':eqref:`eq_mdl-opt-simplex`, qui correspond au sparsemax ; sa première sortie est le vecteur projeté.
    1. Montrez qu'ajouter une même constante à tous les scores laisse la projection inchangée. Divisez les scores par une température $T > 0$, et soient $u_1 > u_2$ les deux plus grands éléments de $\mathbf{y}$. Montrez que la projection de $\mathbf{y} / T$ ne compte qu'un seul élément non nul exactement lorsque $T \le u_1 - u_2$, et trouvez sa limite lorsque $T \to \infty$. Tracez le nombre d'éléments non nuls de la projection de $\mathbf{y} / T$ en fonction de $T$ pour dix scores tirés selon une loi normale centrée réduite.
    1. Soit $S$ le support de $\mathbf{x}^\star$, et supposez qu'aucun $y_i$ ne soit égal au seuil $\tau$. Établissez la jacobienne $\partial \mathbf{x}^\star / \partial \mathbf{y}$ à partir de l':eqref:`eq_mdl-opt-simplex` :cite:`Martins.Astudillo.2016` et vérifiez-la par différences finies centrées. Combien d'opérations arithmétiques demande la passe arrière à travers sparsemax pour une entrée de longueur $n$ ?
    1. Montrez que la projection sur la boule $\ell_1$ définie par $\{\mathbf{x} : \|\mathbf{x}\|_1 \le z\}$ conserve les signes de $\mathbf{y}$ et, lorsque $\|\mathbf{y}\|_1 > z$, vaut $\mathrm{sign}(\mathbf{y}) \odot z\,\Pi_\Delta(|\mathbf{y}| / z)$ :cite:`Duchi.Shalev-Shwartz.Singer.ea.2008`. Implémentez-la à l'aide de `project_simplex`. Certifiez le résultat au moyen de l'inégalité variationnelle $(\mathbf{y} - \hat{\mathbf{x}})^\top(\mathbf{x} - \hat{\mathbf{x}}) \le 0$, testée aux $2n$ points $\pm z\,\mathbf{e}_i$. Pourquoi ces points suffisent-ils ?

<!--en:4f2ce876-->
1. **Conditions du second ordre sur la sphère.** ● La condition de Lagrange est du premier ordre et ne permet pas de distinguer les minimums des points selles. Un critère du second ordre doit tenir compte de la courbure de la contrainte.
    1. Soient $f$ et $h$ deux fois continûment différentiables, et supposez que $\mathbf{x}^\star$ vérifie l':eqref:`eq_mdl-opt-lagrange-condition` avec le multiplicateur $\nu^\star$. Pour toute courbe $\mathbf{x}(t)$ tracée sur $\{h = 0\}$ telle que $\mathbf{x}(0) = \mathbf{x}^\star$ et $\dot{\mathbf{x}}(0) = \mathbf{v}$, montrez que

       $$\left.\frac{d^2}{dt^2} f(\mathbf{x}(t))\right|_{t=0} = \mathbf{v}^\top \nabla^2_{\mathbf{x}} \mathcal{L}(\mathbf{x}^\star, \nu^\star)\, \mathbf{v},$$

       avec le lagrangien de l':eqref:`eq_mdl-opt-lagrangian-eq`. Déduisez-en que $\mathbf{v}^\top \nabla^2_{\mathbf{x}} \mathcal{L}\, \mathbf{v} \ge 0$ pour toute direction tangente $\mathbf{v}$ en un minimum local. Pourquoi la seule hessienne de $f$ n'est-elle pas la bonne matrice pour ce test ? Réciproquement, le caractère défini positif sur l'espace tangent implique un minimum local strict (:citet:`Nocedal.Wright.2006`, chapitre 12).
    1. Soit $\mathbf{A}$ une matrice symétrique de valeurs propres distinctes $a_1 < a_2 < \cdots < a_n$ et de vecteurs propres unitaires $\mathbf{q}_1, \ldots, \mathbf{q}_n$, et minimisez $f(\mathbf{x}) = \mathbf{x}^\top \mathbf{A} \mathbf{x}$ sous la contrainte $\mathbf{x}^\top \mathbf{x} = 1$. Montrez que les points de Lagrange sont $\pm \mathbf{q}_i$ avec $\nu^\star = -a_i$, et trouvez les valeurs propres de $\nabla^2_{\mathbf{x}} \mathcal{L}$ sur l'espace tangent en $\mathbf{q}_i$. Quels points de Lagrange sont des minimums locaux, lesquels sont des maximums locaux et lesquels sont des points selles ? Combien de directions de descente indépendantes possède $\mathbf{q}_i$ ?
    1. La descente de gradient projetée sur la sphère, $\mathbf{x} \leftarrow (\mathbf{x} - \eta \nabla f(\mathbf{x})) / \|\mathbf{x} - \eta \nabla f(\mathbf{x})\|$, projette sur un ensemble non convexe. Montrez que pour cette fonction $f$ elle coïncide avec la méthode de la puissance itérée appliquée à $\mathbf{I} - 2\eta \mathbf{A}$. Supposez $a_1 + a_n > 0$. À partir d'une initialisation aléatoire, quel est le comportement des itérés $\mathbf{x}_k$ et des valeurs $f(\mathbf{x}_k)$ ? Comment la réponse dépend-elle de $\eta > 0$ ?

<!--en:d77d2b57-->
1. **Seuillage doux par blocs (le group lasso).** La pénalité $\lambda\|\mathbf{w}\|_2$ portant sur un vecteur entier n'est anguleuse qu'en $\mathbf{w} = \mathbf{0}$. Ses sous-gradients sont $\mathbf{w}/\|\mathbf{w}\|$ pour $\mathbf{w} \neq \mathbf{0}$ et tous les vecteurs de la boule unité en $\mathbf{0}$ (multipliés par $\lambda$).
    1. Montrez que $\mathrm{prox}_{\lambda\|\cdot\|_2}(\mathbf{z}) = \max\left(0,\; 1 - \lambda/\|\mathbf{z}\|\right)\mathbf{z}$.
    1. Comparez la structure des zéros obtenus à celle du seuillage doux coordonnée par coordonnée de l':eqref:`eq_mdl-opt-soft-threshold`. Quand l'opérateur proximal par bloc renvoie-t-il exactement $\mathbf{0}$, et peut-il annuler une seule coordonnée au sein d'un bloc ?
    1. Quel est l'effet sur un réseau de la pénalité $\lambda\sum_u\|\mathbf{w}_u\|_2$, sommée sur les vecteurs $\mathbf{w}_u$ des poids sortants des unités cachées $u$ ?
    1. [code] Vérifiez (a) par rapport à une minimisation par recherche exhaustive sur une grille à 2 dimensions pour $\mathbf{z} = (0.3, 0.4)$ et $\mathbf{z} = (3, 4)$ avec $\lambda = 1$. Les réponses sont $\mathbf{0}$ et $(2.4, 3.2)$ ; où le vecteur $(2.4, 3.2)$ est-il déjà apparu dans cette section ?
   :exlabel:`ex_mdl-constrained-group-lasso-prox`

<!--en:48a48c5d-->
1. **Décomposition de Moreau.** ● La *conjuguée convexe* (ou transformée de Legendre–Fenchel) de $\psi$ est $\psi^*(\mathbf{y}) = \sup_{\mathbf{x}}\left(\mathbf{y}^\top\mathbf{x} - \psi(\mathbf{x})\right)$. Pour une fonction convexe fermée propre $\psi$, deux propriétés la relient à l'opérateur proximal de l':eqref:`eq_mdl-opt-prox` : $\mathbf{x} = \mathrm{prox}_\psi(\mathbf{z})$ exactement lorsque $\mathbf{z} - \mathbf{x} \in \partial \psi(\mathbf{x})$ (l'ensemble des sous-gradients), et $\mathbf{y} \in \partial \psi(\mathbf{x})$ exactement lorsque $\mathbf{x} \in \partial \psi^*(\mathbf{y})$ :cite:`Parikh.Boyd.2014`.
    1. Établissez la décomposition de Moreau $\mathbf{z} = \mathrm{prox}_\psi(\mathbf{z}) + \mathrm{prox}_{\psi^*}(\mathbf{z})$.
    1. La conjuguée de $\psi = \lambda\|\cdot\|_1$ est la fonction indicatrice du pavé $\{\mathbf{y} : \|\mathbf{y}\|_\infty \le \lambda\}$. Montrez que cette décomposition exprime le seuillage doux de l':eqref:`eq_mdl-opt-soft-threshold` comme $\mathbf{z}$ diminué d'une copie écrêtée de $\mathbf{z}$.
    1. La conjuguée de $\psi = \lambda\|\cdot\|_2$ est l'indicatrice de la boule $\ell_2$ de rayon $\lambda$, dont l'opérateur proximal est la projection sur cette boule, c'est-à-dire l'écrêtage en norme du gradient. Utilisez la décomposition pour retrouver la formule de seuillage doux par bloc de l'exercice précédent à partir de la formule d'écrêtage. Pour $\mathbf{z} = (3, 4)$ et $\lambda = 1$, quels deux vecteurs rencontrés dans cette section ont pour somme $\mathbf{z}$ ?
   :exlabel:`ex_mdl-convexity-moreau-decomposition`

<!--en:78145982-->
1. [code] **Gradient proximal accéléré.** ● FISTA :cite:`Beck.Teboulle.2009` ajoute du momentum à la mise à jour d'ISTA de l':eqref:`eq_mdl-opt-ista` pour $F = s + \psi$. En posant $\mathbf{v}_1 = \mathbf{x}_0$ et $t_1 = 1$, il itère pour $k \ge 1$

   $$\begin{aligned}\mathbf{x}_k &= \mathrm{prox}_{\eta \psi}\bigl(\mathbf{v}_k - \eta \nabla s(\mathbf{v}_k)\bigr), \\ t_{k+1} &= \tfrac12\Bigl(1 + \sqrt{1 + 4t_k^2}\Bigr), \\ \mathbf{v}_{k+1} &= \mathbf{x}_k + \frac{t_k - 1}{t_{k+1}}\,(\mathbf{x}_k - \mathbf{x}_{k-1}).\end{aligned}$$

   Avec $\eta = 1/L$, son écart sur l'objectif vérifie $F(\mathbf{x}_k) - F^\star \le 2L\|\mathbf{x}_0 - \mathbf{x}^\star\|^2/(k+1)^2$, contre $O(1/k)$ pour ISTA.
    1. Montrez que l'opérateur proximal est non expansif, $\|\mathrm{prox}_{\eta\psi}(\mathbf{u}) - \mathrm{prox}_{\eta\psi}(\mathbf{v})\| \le \|\mathbf{u} - \mathbf{v}\|$, en additionnant les deux inégalités de sous-gradient qui caractérisent $\mathrm{prox}_{\eta\psi}(\mathbf{u})$ et $\mathrm{prox}_{\eta\psi}(\mathbf{v})$, comme dans la démonstration relative aux projections.
    1. Ajoutez FISTA à la cellule d'ISTA, sur le même problème de lasso, et tracez $F(\mathbf{x}_k) - F^\star$ pour les deux méthodes sur 100 pas en échelle logarithmique, en prenant $F^\star$ issu de $10^4$ pas d'ISTA. Quelle méthode est en tête après 10 pas, et laquelle après 30 ? Expliquez la droite tracée par ISTA à l'aide de la proposition de contraction de la PGD et de la question (a).
    1. La suite $F(\mathbf{x}_k)$ est-elle monotone le long des itérés de FISTA ?
    1. Remplacez $\mathbf{A}$ par une matrice gaussienne $30 \times 100$, implantez les trois mêmes coefficients non nuls et exécutez les deux méthodes pendant 1000 pas. Sur quelle plage de $k$ FISTA est-il désormais en tête ? Pourquoi ISTA termine-t-il malgré tout par une phase linéaire rapide, alors que $\mathbf{A}^\top\mathbf{A}$ est singulière ?
   :exlabel:`ex_mdl-convexity-accelerated-proximal-gradient`

<!--en:6b68d4f6-->
[Discussions](https://d2l.discourse.group/t/36831)

<!--en:27bad0b5-->
Optimisation sous contraintes<br>**Multiplicateurs de Lagrange · conditions KKT · projections euclidienne et sur le simplexe · opérateurs proximaux et ISTA · descente par coordonnées**

<!--en:3fc41ac8-->
::: {.slide title="Quand l'optimum possède un gradient non nul"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:97a948a1-->
Projeter $\mathbf{y} = (3, 4)$ sur le disque unité $g(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|_2^2 - 1) \le 0$ minimise $f(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{y}\|_2^2$ :

<!--en:a15989bd-->
- **Gradient non nul en $\mathbf{x}^\star = (0.6, 0.8)$ :** $\nabla f(\mathbf{x}^\star) = (-2.4, -3.2) \neq \mathbf{0}$.

<!--en:672eed55-->
- **Équilibre des forces :** aucun déplacement réalisable ne fait baisser $f$ car la normale sortante au bord $\nabla g(\mathbf{x}^\star)$ repousse avec le multiplicateur $\lambda^\star = 4$.

<!--en:e9075685-->
::: {.slide title="Contraintes d'égalité et tangence des ensembles de niveau"}

<!--en:b87e66e5-->
[Multiplicateurs de Lagrange]{.kicker}

<!--en:e1612161-->
On considère la minimisation d'un objectif différentiable $f(\mathbf{x})$ sur une surface d'égalité $h(\mathbf{x}) = 0$ (telle que le cercle unité $h(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|^2 - 1) = 0$) :

<!--en:63c21f14-->
- **Des lignes de niveau sécantes ne peuvent être optimales :** si un ensemble de niveau de $f$ coupe $\{h = 0\}$, alors $\nabla f$ possède une composante non nulle tangente à la surface, offrant une direction de descente réalisable.

<!--en:76fdca57-->
- **Condition de tangence :** en tout extremum local $\mathbf{x}^\star$ où $\nabla h(\mathbf{x}^\star) \neq \mathbf{0}$, l'ensemble de niveau de $f$ est tangent à $\{h = 0\}$, de sorte que leurs vecteurs normaux sont colinéaires :
  $$\nabla f(\mathbf{x}^\star) + \nu^\star\,\nabla h(\mathbf{x}^\star) = \mathbf{0}$$

<!--en:75a136d9-->
::: {.slide title="Le lagrangien et la stationnarité sur le cercle"}

<!--en:b87e66e5-2-->
[Multiplicateurs de Lagrange]{.kicker}

<!--en:6e363a63-->
On regroupe ces deux exigences, normales colinéaires et réalisabilité $h(\mathbf{x}) = 0$, en une unique fonction de $(\mathbf{x}, \nu)$, le **lagrangien** :

<!--en:942b48ff-->
- **Résolution du problème sur le cercle unité ($\mathbf{y} = (3, 4)$) :**
  1. La stationnarité $\nabla_{\mathbf{x}}\mathcal{L} = (\mathbf{x} - \mathbf{y}) + \nu\mathbf{x} = \mathbf{0}$ place $\mathbf{x} = \frac{\mathbf{y}}{1 + \nu}$ sur la demi-droite passant par $\mathbf{y}$.
  2. La réalisabilité $\|\mathbf{x}\|_2 = 1$ impose $|1 + \nu| = \|\mathbf{y}\|_2 = 5$, donnant deux solutions :
     - **$\nu^\star = +4$ :** $\mathbf{x}^\star = (0.6, 0.8)$ à distance $4$ de $\mathbf{y}$ ($f = 8$, le **minimum global**).
     - **$\nu = -6$ :** $\mathbf{x} = (-0.6, -0.8)$ à distance $6$ de $\mathbf{y}$ ($f = 18$, le **maximum global**).

<!--en:5c616901-->
- **Pourquoi $\nabla h(\mathbf{x}^\star) \neq \mathbf{0}$ est indispensable :** pour $\min x_1$ sous $h(x_1, x_2) = x_1^2 + x_2^2 = 0$, l'unique point réalisable $\mathbf{0}$ vérifie $\nabla f(\mathbf{0}) = (1, 0)$ mais $\nabla h(\mathbf{0}) = \mathbf{0}$, si bien qu'aucun multiplicateur $\nu$ n'existe.

<!--en:71a31778-->
::: {.slide title="Point le plus proche sur un hyperplan et prix fictifs"}

<!--en:b87e66e5-3-->
[Multiplicateurs de Lagrange]{.kicker}

<!--en:f3911b8f-->
Minimiser $f(\mathbf{x}) = \tfrac12\|\mathbf{x}\|_2^2$ sur l'hyperplan $h(\mathbf{x}) = \mathbf{a}^\top\mathbf{x} - b = 0$ donne $\mathbf{x} = -\nu\mathbf{a}$ et :

<!--en:235ccc85-->
- **Prix fictif :** dériver $p^\star(b)$ par rapport au seuil $b$ révèle que $\frac{\partial p^\star(b)}{\partial b} = -\nu^\star$.

<!--en:0b83bc9f-->
::: {.slide title="Contraintes d'inégalité : parois actives contre parois inactives"}

<!--en:337be85b-->
[Contraintes d'inégalité]{.kicker}

<!--en:1a5c79be-->
La minimisation de $\tfrac12\|\mathbf{x} - \mathbf{y}\|_2^2$ sur la boule pleine $g(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|_2^2 - r^2) \le 0$ se scinde en deux régimes :

<!--en:2b5a606c-->
- **Inactif ($g(\mathbf{x}^\star) < 0$, $\|\mathbf{y}\| < r$) :** $\mathbf{x}^\star = \mathbf{y}$ se situe à l'intérieur de la boule et $\lambda^\star = 0$.

<!--en:46fd58d2-->
- **Actif ($g(\mathbf{x}^\star) = 0$, $\|\mathbf{y}\| \ge r$) :** $\mathbf{x}^\star = r\mathbf{y}/\|\mathbf{y}\|$ se trouve sur la sphère frontière avec $\lambda^\star \ge 0$.

<!--en:2ba6b73b-->
::: {.slide title="Vérifier l'équilibre des forces dans l'écrêtage du gradient"}

<!--en:337be85b-2-->
[Contraintes d'inégalité]{.kicker}

<!--en:4f206d35-->
Pour $\mathbf{y} = (3, 4)$ et le rayon $r = 1$, la formule de contrainte active donne $\lambda^\star = 5/1 - 1 = 4$ et $\mathbf{x}^\star = (0.6, 0.8)$ :

<!--en:a3f667c5-->
**Pourquoi les multiplicateurs d'inégalité doivent être positifs ($\lambda^\star \ge 0$) :** comme $\nabla g(\mathbf{x}^\star)$ pointe *vers l'extérieur* de l'ensemble réalisable $\{g \le 0\}$, la stationnarité $-\nabla f(\mathbf{x}^\star) = \lambda^\star \nabla g(\mathbf{x}^\star)$ avec $\lambda^\star \ge 0$ garantit que la direction de descente $-\nabla f$ tire vers l'extérieur contre la paroi. Si $\lambda^\star < 0$, $-\nabla f$ pointerait *vers l'intérieur*, de sorte qu'un pas vers l'intérieur ferait diminuer $f$.

<!--en:e2295582-->
::: {.slide title="Les quatre conditions de Karush–Kuhn–Tucker (KKT)"}

<!--en:03246263-->
[Conditions KKT]{.kicker}

<!--en:5e79d6f2-->
Pour $\min_{\mathbf{x}} f(\mathbf{x})$ sous les contraintes $g_i(\mathbf{x}) \le 0$ et $h_j(\mathbf{x}) = 0$, on forme $\mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu}) = f(\mathbf{x}) + \sum_i \lambda_i g_i(\mathbf{x}) + \sum_j \nu_j h_j(\mathbf{x})$ :

<!--en:b2d6f59f-->
- **Réalisabilité :** primale ($g_i(\mathbf{x}^\star) \le 0, h_j(\mathbf{x}^\star) = 0$) et duale ($\lambda_i^\star \ge 0$).

<!--en:93edc294-->
- **Complémentarité :** $\lambda_i^\star g_i(\mathbf{x}^\star) = 0$ pour tout $i$ (les parois inactives n'exercent aucune force).

<!--en:88c8e0a1-->
::: {.slide title="Géométrie du cône normal des contraintes actives"}

<!--en:03246263-2-->
[Conditions KKT]{.kicker}

<!--en:6148fd1d-->
Par complémentarité, les contraintes inactives ($g_i(\mathbf{x}^\star) < 0$) ont $\lambda_i^\star = 0$ et disparaissent de la somme de stationnarité. Soit $\mathcal{A}(\mathbf{x}^\star) = \{i : g_i(\mathbf{x}^\star) = 0\}$ l'ensemble actif, avec $\lambda_i^\star \ge 0$ :

<!--en:de7c92a7-->
- **Le cône normal :** à l'optimum, la direction de plus forte descente $-\nabla f(\mathbf{x}^\star)$ doit appartenir au cône convexe engendré par les normales sortantes $\nabla g_i(\mathbf{x}^\star)$ des parois actives.

<!--en:0f8b3ad5-->
- **Réserve en cas non convexe :** pour $\min_{x \in [-1, 1]} -x^2$, le point intérieur $x = 0$ vérifie les quatre conditions KKT avec $\lambda_1 = \lambda_2 = 0$, alors que $x = 0$ est le *maximum* global.

<!--en:00a52566-->
::: {.slide title="Qualification des contraintes : LICQ et règle de Slater"}

<!--en:449fc0b5-->
[Nécessité et suffisance de KKT]{.kicker}

<!--en:561d1d6d-->
Deux conditions de régularité garantissent que tout minimum local est un point KKT (en écartant les rebroussements dégénérés du bord où les gradients des contraintes s'effondrent) :

<!--en:5ab442db-->
- **1. Qualification par indépendance linéaire (LICQ, problèmes lisses généraux) :**
  Les gradients de toutes les inégalités actives et de toutes les égalités en $\mathbf{x}^\star$,
  $$\big\{\nabla g_i(\mathbf{x}^\star) : i \in \mathcal{A}(\mathbf{x}^\star)\big\} \cup \big\{\nabla h_j(\mathbf{x}^\star) : j = 1, \ldots, p\big\},$$
  sont linéairement indépendants.

<!--en:3174f87d-->
- **2. Condition de Slater (problèmes convexes : $f, g_i$ convexes, $h_j$ affines) :**
  Il existe un unique point strictement réalisable $\bar{\mathbf{x}}$ vérifiant :
  $$g_i(\bar{\mathbf{x}}) < 0 \;\text{ (for all non-affine } g_i\text{)}, \qquad g_i(\bar{\mathbf{x}}) \le 0 \;\text{ (for affine } g_i\text{)}, \qquad h_j(\bar{\mathbf{x}}) = 0 \;\forall\,j$$
  Vérifier la condition de Slater ne demande que de trouver un seul point intérieur (p. ex. $\bar{\mathbf{x}} = \mathbf{0}$ pour toute boule de norme de rayon $r > 0$), sans connaître $\mathbf{x}^\star$ à l'avance.

<!--en:6d26d651-->
::: {.slide title="Démontrer la suffisance de KKT sous convexité"}

<!--en:449fc0b5-2-->
[Nécessité et suffisance de KKT]{.kicker}

<!--en:71287f67-->
Pour les problèmes convexes ($f$ et $g_i$ convexes et différentiables, $h_j$ affines), les conditions KKT sont **toujours suffisantes** pour assurer l'optimalité globale, sans aucune qualification des contraintes :

<!--en:048fea72-->
- **Proposition :** si $(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ vérifie les conditions KKT d'un problème convexe, alors $f(\mathbf{x}^\star) \le f(\mathbf{x})$ pour tout $\mathbf{x}$ réalisable.

<!--en:ea213e18-->
- **Démonstration en trois lignes :**
  1. Fixer les multiplicateurs KKT et poser $\varphi(\mathbf{x}) = \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star) = f(\mathbf{x}) + \sum_i \lambda_i^\star g_i(\mathbf{x}) + \sum_j \nu_j^\star h_j(\mathbf{x})$. Comme $\lambda_i^\star \ge 0$, $\varphi(\mathbf{x})$ est une somme pondérée à poids positifs de fonctions convexes augmentée de fonctions affines, donc $\varphi$ est convexe sur $\mathbb{R}^n$.
  2. Par stationnarité KKT, $\nabla\varphi(\mathbf{x}^\star) = \mathbf{0}$, de sorte que $\mathbf{x}^\star$ est un minimiseur global sans contrainte de $\varphi$ : $\varphi(\mathbf{x}) \ge \varphi(\mathbf{x}^\star)$ pour tout $\mathbf{x} \in \mathbb{R}^n$.
  3. Pour tout $\mathbf{x}$ réalisable ($g_i(\mathbf{x}) \le 0, h_j(\mathbf{x}) = 0$), la complémentarité ($\lambda_i^\star g_i(\mathbf{x}^\star) = 0$) donne :
     $$f(\mathbf{x}) \ge f(\mathbf{x}) + \sum_{i=1}^m \lambda_i^\star g_i(\mathbf{x}) + \sum_{j=1}^p \nu_j^\star h_j(\mathbf{x}) = \varphi(\mathbf{x}) \ge \varphi(\mathbf{x}^\star) = f(\mathbf{x}^\star)$$

<!--en:c81b9aec-->
::: {.slide title="Projection euclidienne sur un convexe fermé"}

<!--en:ffb1cc92-->
[Projections]{.kicker}

<!--en:db2b6ee0-->
Pour tout ensemble convexe fermé non vide $C \subseteq \mathbb{R}^n$, la **projection euclidienne** $\Pi_C(\mathbf{y})$ associe à $\mathbf{y} \in \mathbb{R}^n$ l'unique point de $C$ le plus proche :

<!--en:874ec675-->
- **Existence et unicité :** intersecter $C$ avec une boule fermée centrée en $\mathbf{y}$ crée un ensemble compact (assurant l'existence par continuité), et la $1$-forte convexité de $\tfrac12\|\mathbf{x} - \mathbf{y}\|^2$ garantit l'unicité.

<!--en:f497f485-->
- **Formulaire explicite de projections élémentaires :**
  - *Boule euclidienne $\{ \|\mathbf{x}\|_2 \le r \}$ :* $\Pi_C(\mathbf{y}) = \frac{\mathbf{y}}{\max(1,\, \|\mathbf{y}\|_2 / r)}$.
  - *Pavé aligné sur les axes $[a_i, b_i]$ :* $\Pi_C(\mathbf{y})_i = \min\big(b_i, \max(a_i, y_i)\big)$ (écrêtage coordonnée par coordonnée).
  - *Demi-espace $\{ \mathbf{a}^\top\mathbf{x} \ge b \}$ :* $\Pi_C(\mathbf{y}) = \mathbf{y} + \frac{\max(0,\, b - \mathbf{a}^\top\mathbf{y})}{\|\mathbf{a}\|_2^2}\,\mathbf{a}$.

<!--en:ba489448-->
::: {.slide title="L'inégalité variationnelle de l'angle obtus"}

<!--en:ffb1cc92-2-->
[Projections]{.kicker}

<!--en:9c649b53-->
Un point $\hat{\mathbf{x}} \in C$ est la projection $\Pi_C(\mathbf{y})$ si et seulement si le vecteur résiduel $\mathbf{y} - \hat{\mathbf{x}}$ forme un angle obtus (ou droit) $\ge 90^\circ$ avec toute corde réalisable $\mathbf{x} - \hat{\mathbf{x}}$ entrant dans $C$ ($\forall\,\mathbf{x} \in C$) :

<!--en:48925e4e-->
- **Condition nécessaire :** se déplacer le long de $(1-\theta)\hat{\mathbf{x}} + \theta\mathbf{x} \in C$ ne peut abaisser $\varphi(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{y}\|^2$, d'où $\nabla\varphi(\hat{\mathbf{x}})^\top(\mathbf{x} - \hat{\mathbf{x}}) = (\hat{\mathbf{x}} - \mathbf{y})^\top(\mathbf{x} - \hat{\mathbf{x}}) \ge 0$.

<!--en:5a320c57-->
- **Condition suffisante :** par la minoration tangente de la fonction convexe $\varphi$, $\varphi(\mathbf{x}) \ge \varphi(\hat{\mathbf{x}}) + (\hat{\mathbf{x}} - \mathbf{y})^\top(\mathbf{x} - \hat{\mathbf{x}}) \ge \varphi(\hat{\mathbf{x}})$.

<!--en:19d25f80-->
::: {.slide title="Démontrer que les projections sont non expansives"}

<!--en:ffb1cc92-3-->
[Projections]{.kicker}

<!--en:eafd7bae-->
Projeter deux points sur un convexe fermé $C$ n'augmente jamais la distance euclidienne qui les sépare :

<!--en:ba347460-->
- **Démonstration en trois lignes :** additionner les inégalités de l'angle obtus $(\mathbf{x} - \mathbf{u})^\top(\mathbf{v} - \mathbf{u}) \le 0$ et $(\mathbf{y} - \mathbf{v})^\top(\mathbf{u} - \mathbf{v}) \le 0$ (où $\mathbf{u} = \Pi_C(\mathbf{x}), \mathbf{v} = \Pi_C(\mathbf{y})$) pour obtenir $\|\mathbf{u} - \mathbf{v}\|_2^2 \le (\mathbf{x} - \mathbf{y})^\top(\mathbf{u} - \mathbf{v})$, puis appliquer l'inégalité de Cauchy–Schwarz.

<!--en:f7328b02-->
::: {.slide title="Descente de gradient projetée et points fixes"}

<!--en:a5da397f-->
[Descente de gradient projetée]{.kicker}

<!--en:9457b46a-->
La **descente de gradient projetée (PGD)** alterne un pas de gradient et une projection euclidienne sur $C$ :

<!--en:aadb6a96-->
- **Certificat de point fixe :** $\mathbf{x}^\star = \Pi_C(\mathbf{x}^\star - \eta\nabla f(\mathbf{x}^\star))$ si et seulement si $\nabla f(\mathbf{x}^\star)^\top(\mathbf{x} - \mathbf{x}^\star) \ge 0$ pour tout $\mathbf{x} \in C$ (aucune direction de descente réalisable ; optimum global lorsque $f$ est convexe).

<!--en:618d29f5-->
::: {.slide title="Pourquoi la PGD contracte aussi vite que la descente de gradient sans contrainte"}

<!--en:a5da397f-2-->
[Descente de gradient projetée]{.kicker}

<!--en:407b2fae-->
Ajouter une étape de projection après chaque mise à jour de gradient ralentit-il la convergence ? Sur une fonction $\mu$-fortement convexe et $L$-lisse ($\mu\mathbf{I} \preceq \nabla^2 f(\mathbf{x}) \preceq L\mathbf{I}$), le caractère non expansif garantit *exactement le même* facteur de contraction dans le pire cas $\rho = \max(|1 - \eta\mu|, |1 - \eta L|)$ que la descente de gradient sans contrainte :

<!--en:8502c261-->
- **Étape 1 : écrire $\mathbf{x}^\star$ comme point fixe :** $\mathbf{x}^\star = \Pi_C\big(\mathbf{x}^\star - \eta\nabla f(\mathbf{x}^\star)\big)$.

<!--en:4e5e3f43-->
- **Étape 2 : éliminer $\Pi_C$ par non-expansivité :**
  $$\|\mathbf{x}_{k+1} - \mathbf{x}^\star\| = \big\|\Pi_C(\mathbf{x}_k - \eta\nabla f(\mathbf{x}_k)) - \Pi_C(\mathbf{x}^\star - \eta\nabla f(\mathbf{x}^\star))\big\| \le \big\|(\mathbf{x}_k - \mathbf{x}^\star) - \eta\big(\nabla f(\mathbf{x}_k) - \nabla f(\mathbf{x}^\star)\big)\big\|$$

<!--en:52b8d0d8-->
- **Étape 3 : appliquer le théorème fondamental de l'analyse :** avec $\bar{\mathbf{H}} = \int_0^1 \nabla^2 f(\mathbf{x}^\star + t(\mathbf{x}_k - \mathbf{x}^\star))\,dt$ ($\mu\mathbf{I} \preceq \bar{\mathbf{H}} \preceq L\mathbf{I}$),
  $$\|\mathbf{x}_{k+1} - \mathbf{x}^\star\| \le \big\|(\mathbf{I} - \eta\bar{\mathbf{H}})(\mathbf{x}_k - \mathbf{x}^\star)\big\| \le \max\big(|1 - \eta\mu|,\, |1 - \eta L|\big)\,\|\mathbf{x}_k - \mathbf{x}^\star\|$$

<!--en:09fb2a26-->
::: {.slide title="Dynamique en deux phases de la PGD sur la vallée κ = 1000"}

<!--en:a5da397f-3-->
[Descente de gradient projetée]{.kicker}

<!--en:f3d08a2a-->
Minimiser $f(\mathbf{x}) = \tfrac12(x_1^2 + 1000\,x_2^2)$ sur le demi-espace $x_1 + x_2 \ge 1$ ($\mathbf{x}^\star = (\frac{1000}{1001}, \frac{1}{1001})$, $\lambda^\star = \frac{1000}{1001}$) par PGD avec $\eta = 1.5 \times 10^{-3}$ à partir de $(3, 4)$ :

<!--en:b2b5a5ad-->
- **Pourquoi $738$ pas au lieu de $10{,}200$ ?** Après un premier pas projeté, l'itéré dérive à l'intérieur jusqu'au pas $732$ au taux lent $1 - \eta = 0.9985$. Dès qu'il touche la droite frontière $x_1 + x_2 = 1$ au pas $733$, la forme quadratique restreinte à cette droite a pour courbure $500.5$ et se contracte au taux $1 - 500.5\eta = 0.249$ par pas.

<!--en:8745beec-->
::: {.slide title="Projection sur le simplexe des probabilités (sparsemax)"}

<!--en:8ffaa442-->
[Projection sur le simplexe]{.kicker}

<!--en:80f6d60d-->
Pour projeter un vecteur de scores $\mathbf{y} \in \mathbb{R}^n$ sur le simplexe des probabilités $\Delta = \{\mathbf{x} \succeq \mathbf{0} : \mathbf{1}^\top\mathbf{x} = 1\}$, résoudre $\min_{\mathbf{x} \in \Delta}\tfrac12\|\mathbf{x} - \mathbf{y}\|^2$ :

<!--en:538d112d-->
- **Stationnarité et complémentarité KKT :** avec le multiplicateur $\tau$ sur $\sum_i x_i = 1$ et $\lambda_i \ge 0$ sur $-x_i \le 0$, la stationnarité $x_i - y_i + \tau - \lambda_i = 0$ et $\lambda_i x_i = 0$ se résument à $x_i^\star = \max(y_i - \tau,\, 0)$, où $\tau$ est déterminé de manière unique par le budget de somme unité :
  $$\sum_{i=1}^n \max(y_i - \tau,\, 0) = 1$$

<!--en:b39abe67-->
- **Tri et seuillage exacts en $O(n\log n)$ :** trier $u_1 \ge \cdots \ge u_n$, former $\tau_k = \frac{1}{k}\big(\sum_{j=1}^k u_j - 1\big)$ et retenir le plus grand $k$ vérifiant $u_k > \tau_k$.

<!--en:b3b793df-->
::: {.slide title="Certifier les projections sur le simplexe par test aux sommets"}

<!--en:8ffaa442-2-->
[Projection sur le simplexe]{.kicker}

<!--en:9338f552-->
Comme $x_i(\tau) = \max(y_i - \tau, 0)$ et $\lambda_i(\tau) = \max(0, \tau - y_i)$ vérifient la stationnarité, la réalisabilité duale et la complémentarité pour *tout* scalaire $\tau$, contrôler uniquement ces trois résidus KKT peut être trompé par un $\tau$ erroné :

<!--en:a3bd6bd8-->
- Seuls le budget de somme unité $\sum_i x_i = 1$ et le certificat de l'angle obtus testé aux $n$ sommets $\mathbf{e}_i$ du simplexe, $\max_{1 \le i \le n}(\mathbf{y} - \mathbf{x}^\star)^\top(\mathbf{e}_i - \mathbf{x}^\star) \le 0$, certifient que $\mathbf{x}^\star = \Pi_\Delta(\mathbf{y})$.

<!--en:a7174e79-->
::: {.slide title="Pourquoi la descente de sous-gradient ne produit pas de parcimonie"}

<!--en:f48e9910-->
[Opérateurs proximaux]{.kicker}

<!--en:b9c976c0-->
Le **lasso** minimise $F(\mathbf{w}) = \tfrac12\|\mathbf{A}\mathbf{w} - \mathbf{b}\|_2^2 + \lambda\|\mathbf{w}\|_1$ ($\mathbf{A} \in \mathbb{R}^{100 \times 8}$, $5$ poids nuls implantés, $\lambda = 3$). Que se passe-t-il lorsqu'on exécute la descente de sous-gradient $\mathbf{w}_{k+1} = \mathbf{w}_k - \eta\big(\mathbf{A}^\top(\mathbf{A}\mathbf{w}_k - \mathbf{b}) + \lambda\,\mathrm{sign}(\mathbf{w}_k)\big)$ au pas $\eta = 1/L$ ?

<!--en:a33a045c-->
**Pourquoi les pas de sous-gradient oscillent autour de zéro :** sur une coordonnée implantée à zéro, le gradient lisse est de module $< \lambda$, de sorte que l'impulsion du sous-gradient $\pm\eta\lambda$ l'emporte et fait basculer le signe de la coordonnée à presque chaque pas, ne laissant $0$ zéro exact.

<!--en:f53f0da1-->
::: {.slide title="Seuillage doux et opérateur proximal"}

<!--en:f48e9910-2-->
[Opérateurs proximaux]{.kicker}

<!--en:d30e774d-->
L'**opérateur proximal** minimise une pénalité convexe non lisse $\psi(\mathbf{x})$ face à un rappel quadratique vers $\mathbf{z}$ :

<!--en:ea1bbf69-->
- **Seuillage doux 1D ($\psi(x) = \lambda|x|$) :** par la règle de Fermat $0 \in \lambda\partial|x| + (x - z)$, $\mathrm{prox}_{\lambda|\cdot|}(z) = \mathrm{sign}(z)\max(|z| - \lambda, 0)$, avec une **zone morte** exactement nulle pour $|z| \le \lambda$.

<!--en:e65d17ab-->
::: {.slide title="La descente de gradient proximale (ISTA) retrouve des zéros exacts"}

<!--en:f48e9910-3-->
[Opérateurs proximaux]{.kicker}

<!--en:e94d170e-->
Pour des objectifs composites $F(\mathbf{w}) = s(\mathbf{w}) + \psi(\mathbf{w})$ où $s$ est convexe et $L$-lisse et $\psi$ est convexe fermée propre, la **descente de gradient proximale** minimise le majorant quadratique de $L$-régularité de $s$ augmenté de la pénalité *exacte* $\psi$ :

<!--en:1e49517a-->
- Lorsque $\psi(\mathbf{w}) = \lambda\|\mathbf{w}\|_1$, cette mise à jour est **ISTA** : sa zone morte $[-\eta\lambda, \eta\lambda]$ absorbe exactement l'amplitude d'oscillation de la descente de sous-gradient, retrouvant proprement les $5$ zéros implantés.

<!--en:32fc2098-->
::: {.slide title="Descente cyclique par coordonnées sur le lasso"}

<!--en:07d2c9a4-->
[Descente par coordonnées]{.kicker}

<!--en:81f2c977-->
Comme $\|\mathbf{w}\|_1 = \sum_{j=1}^d |w_j|$ se sépare selon les coordonnées, minimiser le lasso suivant un seul poids $w_j$ (avec résidu partiel $\mathbf{r}_{-j} = \mathbf{b} - \sum_{i \neq j}\mathbf{a}_i w_i$ et corrélation $c_j = \mathbf{a}_j^\top\mathbf{r}_{-j}$) admet une forme fermée exacte :

<!--en:a4b62c49-->
- **Pourquoi les balayages par coordonnées battent ISTA :** chaque pas par coordonnée utilise la courbure propre à sa colonne $L_j = \|\mathbf{a}_j\|_2^2 \approx 100$ plutôt que le plafond global des valeurs propres $L = \lambda_{\max}(\mathbf{A}^\top\mathbf{A}) \approx 160$, atteignant $10^{-8}$ en $4$ à $6$ passages contre $12$ à $25$ pour ISTA.

<!--en:6e44ef82-->
::: {.slide title="Vérification des acquis : KKT, projection sur le simplexe et opérateur proximal"}

<!--en:26a317d8-->
[Vérification des acquis]{.kicker}

<!--en:e713842f-->
Effectuer ces trois calculs à l'aide des règles KKT et proximales :

<!--en:1b806048-->
1. On projette $\mathbf{y}_1 = (1.5, 2.0)$ et $\mathbf{y}_2 = (0.3, 0.4)$ sur le disque unité $g(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|_2^2 - 1) \le 0$. Quels sont le point optimal $\mathbf{x}^\star$ et le multiplicateur KKT $\lambda^\star$ dans chaque cas ?

<!--en:9426e669-->
2. Projeter le vecteur de scores $\mathbf{y} = (0.9, 0.5, -0.2)$ sur le simplexe des probabilités $\Delta$ : combien de coordonnées survivent ($k$), quel est le seuil $\tau$ et que vaut $\Pi_\Delta(\mathbf{y})$ ?

<!--en:66611403-->
3. Évaluer l'opérateur de seuillage doux $\mathrm{prox}_{\lambda|\cdot|}(z)$ de paramètre $\lambda = 0.7$ en $z = 0.5$ et en $z = -2.0$.

<!--en:59d4060d-->
**Réponses :** **(1)** $\|\mathbf{y}_1\|_2 = 2.5 > 1$ (active) : $\lambda^\star = 2.5 - 1 = \mathbf{1.5}$ et $\mathbf{x}^\star = \mathbf{y}_1 / 2.5 = \mathbf{(0.6, 0.8)}$. $\|\mathbf{y}_2\|_2 = 0.5 < 1$ (inactive) : $\lambda^\star = \mathbf{0}$ et $\mathbf{x}^\star = \mathbf{(0.3, 0.4)}$. **(2)** Seuils candidats $\tau_k = (\sum_{j \le k} y_j - 1)/k$ : $\tau_1 = -0.1 < 0.9$ (valide), $\tau_2 = (1.4 - 1)/2 = 0.2 < 0.5$ (valide), $\tau_3 = 0.2/3 \approx 0.067 \not< -0.2$ (invalide). Ainsi $k = 2$, $\tau = \mathbf{0.2}$ et $\Pi_\Delta(\mathbf{y}) = \mathbf{(0.7, 0.3, 0.0)}$. **(3)** En $z = 0.5$, $|0.5| \le 0.7$ tombe dans la zone morte, donc $\mathrm{prox}_{0.7|\cdot|}(0.5) = \mathbf{0}$. En $z = -2.0$, $\mathrm{prox}_{0.7|\cdot|}(-2.0) = -(2.0 - 0.7) = \mathbf{-1.3}$.

<!--en:c6788622-->
::: {.slide title="Résumé : optimisation sous contraintes et opérateurs"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:fc612d2e-->
| Problème / méthode | Condition mathématique / mise à jour | Garantie d'optimalité / vitesse | Rôle en apprentissage profond et automatique |

<!--en:f2b24e1f-->
| **Égalité de Lagrange** | $\nabla f(\mathbf{x}^\star) + \sum_j \nu_j^\star \nabla h_j(\mathbf{x}^\star) = \mathbf{0}$, $h_j = 0$ | Nécessaire sous LICQ ; $\nu_j^\star = -\partial p^\star/\partial b_j$ | Projections sur hyperplan, contraintes de normalisation |

<!--en:5747d380-->
| **Inégalités KKT** | Stationnarité, réalisabilité primale/duale ($\lambda_i^\star \ge 0$), $\lambda_i^\star g_i(\mathbf{x}^\star) = 0$ | Suffisant en convexe ; nécessaire sous Slater | Écrêtage du gradient, SVM, régularisation par budget de norme |

<!--en:82ba748b-->
| **Projection euclidienne $\Pi_C$** | $(\mathbf{y} - \Pi_C(\mathbf{y}))^\top(\mathbf{x} - \Pi_C(\mathbf{y})) \le 0\;\forall\mathbf{x}\in C$ | Unique et non expansive ($\|\Pi_C(\mathbf{x}) - \Pi_C(\mathbf{y})\| \le \|\mathbf{x}-\mathbf{y}\|$) | La PGD $\mathbf{x}_{k+1} = \Pi_C(\mathbf{x}_k - \eta\nabla f(\mathbf{x}_k))$ contracte au moins aussi vite que la GD (même $\rho$) |

<!--en:950ef665-->
| **Projection sur le simplexe** | $x_i^\star = \max(y_i - \tau, 0)$ avec $\sum_i x_i^\star = 1$ | Tri et seuillage exacts en $O(n\log n)$ | Poids d'attention `sparsemax` à éléments exactement nuls |

<!--en:4db68f42-->
| **Gradient proximal (ISTA)** | $\mathbf{w}_{k+1} = \mathrm{prox}_{\eta\psi}(\mathbf{w}_k - \eta\nabla s(\mathbf{w}_k))$ | $O(1/k)$ convexe, linéaire $(1-\mu/L)^k$ fortement convexe | Le seuillage doux $\mathrm{prox}_{\lambda\|\cdot\|_1}$ crée une parcimonie exacte des poids |
