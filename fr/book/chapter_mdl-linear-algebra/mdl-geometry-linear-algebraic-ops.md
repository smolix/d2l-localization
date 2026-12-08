<!--en:9c9d630d-->
# Vecteurs, angles et projections

<!--en:5bc50d68-->
Tout au long des chapitres de la partie Fondamentaux, nous avons représenté chaque entrée par un vecteur : une image est devenue une liste d'intensités de pixels, et un mot un *plongement* (embedding). Fondamentalement, les modèles d'apprentissage automatique effectuent trois opérations géométriques sur ces vecteurs. Ils les *comparent*, comme lorsque nous mesurons si deux plongements sont similaires ; ils les *ajustent*, comme lorsque nous cherchons la combinaison de caractéristiques qui approche au mieux un jeu de cibles ; et ils les *séparent*, comme lorsqu'un classifieur décide de quel côté d'une frontière tombe une entrée. Dans le plan à deux dimensions, chacune de ces opérations renvoie à une image familière de longueurs, d'angles et d'ombres portées. Les entrées réelles vivent toutefois dans des espaces comptant des centaines ou des milliers de dimensions que personne ne peut dessiner. Ces intuitions géométriques y conservent-elles le moindre sens ?

<!--en:7ee4d288-->
Distinguer des t-shirts et des pantalons offre un banc d'essai concret. Chaque image Fashion-MNIST de taille $28 \times 28$ (:numref:`sec_fashion_mnist`) est une liste de $784$ intensités de pixels, donc un point de $\mathbb{R}^{784}$. Considérons la règle la plus simple que l'on puisse imaginer : calculer le t-shirt moyen et le pantalon moyen, puis affecter chaque nouvelle image à la moyenne qui en est la plus proche. Dans le plan, « plus proche » se vérifie à l'œil nu ; dans $\mathbb{R}^{784}$, cela devient un calcul ne nécessitant qu'un seul produit scalaire par image. Sur les $2{,}000$ images de test issues de ces deux classes, cette règle voit juste environ $92\%$ du temps. Qu'une règle aussi élémentaire fonctionne aussi bien nous apprend que les deux nuages de points sont nettement séparés, et que des notions géométriques telles que la distance gardent toute leur pertinence là même où nos yeux ne portent plus.

<!--en:cbcdeee9-->
Ce qui transporte la géométrie du plan vers une dimension quelconque, c'est le produit scalaire. Les longueurs sont des racines carrées de produits scalaires, l'ombre d'un vecteur sur un autre est un quotient de produits scalaires, et l'angle entre deux vecteurs se définit directement à partir d'eux. Nous développons cette géométrie en trois temps. Premièrement, nous étudions un couple de vecteurs : la projection sur une droite, l'angle qu'ils forment et l'inégalité de Cauchy–Schwarz, démontrée algébriquement à la :numref:`sec_linear-algebra` et que nous redémontrons ici à partir d'un triangle rectangle. Deuxièmement, nous introduisons le vocabulaire des sous-espaces (espace engendré, indépendance linéaire, base et dimension) sur lequel s'appuie le reste du chapitre, et nous résolvons les moindres carrés comme un problème de projection, avec la factorisation QR pour outil de calcul. Troisièmement, nous appliquons ces notions à des images de grande dimension, en nous demandant à quel point deux vecteurs sans lien entre eux sont similaires dans $\mathbb{R}^d$ et en interprétant un classifieur linéaire comme un hyperplan.

<!--en:0182e39c-->
Trois résultats dominent l'ensemble : le résidu d'une projection est orthogonal à la droite ou au sous-espace sur lequel nous projetons, propriété qui fait précisément de la projection le point le plus proche ; l'inégalité de Cauchy–Schwarz, qui garantit que les angles demeurent bien définis en toute dimension ; et l'ordre de grandeur typique en $1/\sqrt{d}$ du cosinus entre directions aléatoires dans $\mathbb{R}^d$. Hormis le chargement du jeu de données, tout le code de cette section s'écrit en pur NumPy et s'exécute à l'identique quel que soit le framework.

<!--en:43823348-->
## Les vecteurs et leur géométrie

<!--en:d7802703-->
### Points et directions

<!--en:cb61033d-->
Nous pouvons nous représenter un vecteur de deux manières complémentaires. Vu comme un *point*, $\mathbf{v} = (3, 2)$ repère la position située $3$ unités à droite de l'*origine* et $2$ unités vers le haut. Ce point de vue transforme tout un jeu de données en un nuage de points, ramenant une tâche de classification telle que la séparation entre t-shirts et pantalons au problème géométrique de la séparation de deux nuages. Vu comme une *direction* (ou un déplacement), ce même vecteur prescrit d'avancer de $3$ pas vers la droite et de $2$ pas vers le haut. Comme un déplacement peut partir de n'importe quel point, toutes les flèches parallèles tracées sur la :numref:`fig_mdl-la-vectors` représentent le même vecteur.

<!--en:95cb6fca-->
![Deux façons de lire un vecteur : comme un *point* de coordonnées $(x, y)$ (à gauche), ou comme une *direction*, une flèche pouvant partir de n'importe où, de sorte que toutes les flèches tracées représentent le même vecteur $(3, 2)$ (à droite).](../img/mdl-la-vectors.svg)

<!--en:6427ec43-->
Le point de vue directionnel rend l'addition vectorielle immédiate : suivre la première flèche, puis emprunter la seconde à partir de la pointe de la première, comme l'illustre la :numref:`fig_mdl-la-vector-add`.

<!--en:32984767-->
![Addition de vecteurs mise bout à bout : suivre la première flèche, puis suivre la seconde à partir de l'extrémité de la première.](../img/mdl-la-vector-add.svg)

<!--en:5e069ed1-->
La soustraction s'interprète de la même manière. Puisque $\mathbf{u} = \mathbf{v} + (\mathbf{u}-\mathbf{v})$, la différence $\mathbf{u}-\mathbf{v}$ est tout simplement la flèche de déplacement qui mène du point $\mathbf{v}$ au point $\mathbf{u}$.

<!--en:63536ed4-->
Tout le reste de cette section découle d'une unique opération, le *produit scalaire* introduit à la :numref:`sec_linear-algebra`. Étant donné deux vecteurs $\mathbf{u}, \mathbf{v} \in \mathbb{R}^d$, il multiplie leurs coordonnées homologues et additionne les résultats :

<!--en:d4c9e49e-->
Comme le produit scalaire est symétrique, $\mathbf{u}^\top\mathbf{v} = \mathbf{v}^\top\mathbf{u}$, nous le notons souvent $\mathbf{u}\cdot\mathbf{v}$ : avec le point lorsque nous pensons à deux flèches géométriques, et avec la transposée lorsque le produit s'insère dans une expression matricielle. Pour $\mathbf{u} = (1, 3)$ et $\mathbf{v} = (2, 1)$, nous avons $\mathbf{u}\cdot\mathbf{v} = 2 + 3 = 5$, et le carré de la longueur de $\mathbf{u}$ vaut $\mathbf{u}\cdot\mathbf{u} = 1 + 9 = 10$.

<!--en:4f07e707-->
### Projection sur une droite

<!--en:fb98743b-->
Quelle part d'un vecteur $\mathbf{v}$ pointe dans la direction d'un autre vecteur $\mathbf{w}$ ? De façon équivalente, quel multiple scalaire $t\mathbf{w}$ s'approche le plus de $\mathbf{v}$ ? C'est le problème d'ajustement le plus élémentaire de l'algèbre linéaire : nous approchons $\mathbf{v}$ à l'aide d'une seule direction et cherchons le meilleur coefficient $t$.

<!--en:7fb2c9c3-->
Testons cette idée sur le couple $\mathbf{v} = (1, 3)$ et $\mathbf{w} = (2, 1)$ en essayant quelques valeurs de $t$. Pour $t = 1$, l'erreur $\mathbf{v} - t\mathbf{w} = (-1, 2)$ a une longueur au carré égale à $5$. Pour $t = 0.5$, l'erreur vaut $(0, 2.5)$, de longueur au carré $6.25$ ; pour $t = 1.5$, elle vaut $(-2, 1.5)$, à nouveau de longueur au carré $6.25$. Le minimum est atteint en $t = 1$, ce qui donne le point le plus proche $(2, 1)$. Nous appelons *résidu* l'erreur restante. Ici, le résidu est $\mathbf{r} = (-1, 2)$ ; observons son produit scalaire avec $\mathbf{w}$ : $\mathbf{r}\cdot\mathbf{w} = -2 + 2 = 0$. Le plus court vecteur d'erreur rejoint la droite à angle droit. Mieux encore, les carrés des longueurs vérifient la relation d'un triangle rectangle : $\|\mathbf{v}\|^2 = 10$, le point le plus proche est de longueur au carré $5$, le résidu est de longueur au carré $5$, et $10 = 5 + 5$.

<!--en:78ef8837-->
Cette configuration se vérifie en toute dimension.

<!--en:f11f6e46-->
**Proposition (projection orthogonale).** *Soit $\mathbf{w} \neq \mathbf{0}$. Le multiple de $\mathbf{w}$ le plus proche de $\mathbf{v}$ est*

<!--en:b4cb8a0e-->
*et le résidu $\mathbf{r} = \mathbf{v} - \operatorname{proj}_{\mathbf{w}}\mathbf{v}$ vérifie $\mathbf{r}\cdot\mathbf{w} = 0$.*

<!--en:7392742b-->
**Démonstration.** Nous minimisons le carré de l'erreur vu comme fonction de $t$. Développer le produit scalaire de $\mathbf{v} - t\mathbf{w}$ avec lui-même donne un trinôme du second degré en $t$,

<!--en:ad464355-->
Comme son coefficient dominant $\|\mathbf{w}\|^2$ est strictement positif, $q(t)$ admet un unique minimum là où sa dérivée $q'(t) = 2\|\mathbf{w}\|^2 t - 2\,\mathbf{v}\cdot\mathbf{w}$ s'annule, à savoir en $t^\star = (\mathbf{v}\cdot\mathbf{w}) / (\mathbf{w}\cdot\mathbf{w})$. Reporter $t^\star$ fournit l':eqref:`eq_mdl-projection`. En testant le résidu, nous trouvons $\mathbf{r}\cdot\mathbf{w} = \mathbf{v}\cdot\mathbf{w} - t^\star\,\mathbf{w}\cdot\mathbf{w} = 0$. $\blacksquare$

<!--en:64f6be81-->
Sur notre exemple, $q(t) = 5t^2 - 10t + 10$, qui atteint sa valeur minimale $5$ en $t^\star = 5/5 = 1$, confirmant nos essais numériques. Nous appelons $\operatorname{proj}_{\mathbf{w}}\mathbf{v}$ la *projection*, ou l'*ombre*, de $\mathbf{v}$ sur $\mathbf{w}$. La projection retient la composante de $\mathbf{v}$ alignée sur $\mathbf{w}$, tandis que le résidu retient la composante perpendiculaire. Remarquons pourquoi nous avons exigé $\mathbf{w} \neq \mathbf{0}$ : le vecteur nul ne définit aucune direction, et poser $\mathbf{w} = \mathbf{0}$ conduirait à diviser par zéro.

<!--en:3c8c7e7e-->
C'est cet angle droit qui permet aux carrés des longueurs de s'additionner sans terme parasite. Deux vecteurs $\mathbf{a}$ et $\mathbf{b}$ sont *orthogonaux* dès que $\mathbf{a}\cdot\mathbf{b} = 0$. Développer le carré de la longueur de leur somme donne alors le *théorème de Pythagore*,

<!--en:17fcc80b-->
En toute dimension, des composantes orthogonales additionnent les carrés de leurs longueurs sans terme croisé. Appliqué à la décomposition $\mathbf{v} = \operatorname{proj}_{\mathbf{w}}\mathbf{v} + \mathbf{r}$, ce résultat donne $\|\mathbf{v}\|^2 = \|\operatorname{proj}_{\mathbf{w}}\mathbf{v}\|^2 + \|\mathbf{r}\|^2$, soit $10 = 5 + 5$ dans notre exemple.

<!--en:6bd8ab0a-->
Nous aurons également besoin de la longueur de l'ombre munie d'un signe indiquant si elle pointe dans le même sens que $\mathbf{w}$ ou en sens opposé. Multiplier le coefficient $t^\star$ par $\|\mathbf{w}\|$ fournit cette *longueur algébrique* :

<!--en:e2b6348d-->
Dans notre exemple, elle vaut $5/\sqrt{5} = \sqrt{5}$, la longueur de $(2, 1)$. Cette longueur algébrique réapparaîtra à la fin de la section sous la forme de la distance algébrique d'un point à un hyperplan. La :numref:`fig_mdl-la-projection` résume toute cette géométrie.

<!--en:68c6ab69-->
![(a) La projection (ombre) de $\mathbf{v}=(1, 3)$ sur $\mathbf{w}=(2, 1)$ vaut $(2, 1)$ ; le résidu $(-1, 2)$ rencontre $\mathbf{w}$ à angle droit, de sorte que $\|\mathbf{v}\|^2 = 10 = 5 + 5$. (b) Cas d'égalité de Cauchy–Schwarz : $\mathbf{v}$ est colinéaire à $\mathbf{w}$ et le résidu s'annule.](../img/mdl-la-projection.svg)

<!--en:5157fe18-->
### Inégalité de Cauchy–Schwarz et angle

<!--en:5034ed7d-->
En dimension $784$, nous ne disposons d'aucun rapporteur. L'expression « l'angle entre deux images » peut-elle néanmoins garder un sens ? De façon inattendue, la réponse découle d'une question beaucoup plus élémentaire : l'ombre d'un vecteur peut-elle être plus longue que le vecteur lui-même ? Le panneau (a) de la :numref:`fig_mdl-la-projection` répond par la négative, car l'ombre est un côté de l'angle droit d'un triangle rectangle dont $\mathbf{v}$ est l'hypoténuse. Le théorème de Pythagore transforme cette figure en une démonstration valable en toute dimension.

<!--en:20fd32c9-->
**Proposition (Cauchy–Schwarz).** *Pour tous vecteurs $\mathbf{v}, \mathbf{w}$,*

<!--en:c2873e0f-->
*avec égalité si et seulement si $\mathbf{v}$ et $\mathbf{w}$ sont colinéaires (l'un est un multiple scalaire de l'autre).*

<!--en:9c1f295e-->
**Démonstration.** Si $\mathbf{w} = \mathbf{0}$, les deux membres sont nuls et les vecteurs sont colinéaires. Sinon, décomposons $\mathbf{v}$ en sa projection sur $\mathbf{w}$ et son résidu orthogonal $\mathbf{r}$. D'après le théorème de Pythagore de l':eqref:`eq_mdl-pythagoras`,

<!--en:cd096625-->
Multiplier les deux membres par $\|\mathbf{w}\|^2$ puis passer à la racine carrée donne l'inégalité. Il y a égalité précisément lorsque $\mathbf{r} = \mathbf{0}$, c'est-à-dire $\mathbf{v} = t^\star\mathbf{w}$. Réciproquement, si $\mathbf{v} = t\mathbf{w}$, alors $|\mathbf{v}\cdot\mathbf{w}| = |t|\,\|\mathbf{w}\|^2 = \|\mathbf{v}\|\,\|\mathbf{w}\|$. $\blacksquare$

<!--en:fa7a1120-->
En termes simples, l'ombre d'un vecteur n'est jamais plus longue que le vecteur lui-même, et n'égale sa longueur que lorsqu'il ne reste rien dans le résidu. Là où la :numref:`sec_linear-algebra` démontrait l'inégalité de Cauchy–Schwarz par voie algébrique, elle découle ici directement du panneau (a) de la :numref:`fig_mdl-la-projection`, le panneau (b) illustrant le cas d'égalité.

<!--en:ad1703e5-->
Nous pouvons désormais définir les angles en toute dimension. Dans le plan, la formule d'Al-Kashi (loi des cosinus) donne $\mathbf{v}\cdot\mathbf{w} = \|\mathbf{v}\|\|\mathbf{w}\|\cos\theta$ (:numref:`sec_linear-algebra`). Dans $\mathbb{R}^d$, faute de triangle matériel à mesurer, nous érigeons cette identité en définition. Pour deux vecteurs non nuls $\mathbf{v}, \mathbf{w} \in \mathbb{R}^d$, l'*angle* qu'ils forment est défini par

<!--en:6d39c8db-->
Comme la fonction $\arccos$ n'est définie que sur $[-1, 1]$, cette formule n'a de sens que si le quotient appartient toujours à cet intervalle, ce que garantit précisément l'inégalité de Cauchy–Schwarz. L'angle est ainsi bien défini en toute dimension, et la formule plane du produit scalaire s'étend partout en conséquence immédiate :

<!--en:e027dd9b-->
Les deux cas d'égalité de Cauchy–Schwarz correspondent à $\theta = 0$ (vecteurs de même sens) et à $\theta = \pi$ (vecteurs de sens opposés).

<!--en:fd46839c-->
Une objection naturelle surgit alors : cette définition algébrique coïncide-t-elle avec l'angle que mesurerait effectivement un rapporteur ? Oui. Deux vecteurs quelconques sont toujours contenus dans un même plan (ou une même droite s'ils sont colinéaires), à l'intérieur duquel la géométrie plane ordinaire s'applique. La projection fournit justement un repère orthonormé de ce plan : posons $\mathbf{q}_1 = \mathbf{w}/\|\mathbf{w}\|$ et, lorsque $\mathbf{r} \neq \mathbf{0}$, $\mathbf{q}_2 = \mathbf{r}/\|\mathbf{r}\|$. Ces deux vecteurs sont unitaires et orthogonaux, de sorte que le produit scalaire de leurs combinaisons linéaires se comporte exactement comme le produit scalaire canonique de $\mathbb{R}^2$. Dans ce système de coordonnées, $\mathbf{w} = (\|\mathbf{w}\|, 0)$ et $\mathbf{v} = (\mathbf{v}\cdot\mathbf{w}/\|\mathbf{w}\|,\ \|\mathbf{r}\|)$. L'angle qu'un rapporteur mesure entre ces deux flèches du plan a pour cosinus $(\mathbf{v}\cdot\mathbf{w}/\|\mathbf{w}\|)/\|\mathbf{v}\|$, en parfait accord avec l':eqref:`eq_mdl-angle_formula`. Pour notre couple d'exemple $\mathbf{v} = (1, 3)$ et $\mathbf{w} = (2, 1)$, nous obtenons $\cos\theta = 5/(\sqrt{10}\sqrt{5}) = 1/\sqrt{2}$, soit $\theta = 45^\circ$.

<!--en:c37d00ee-->
Pour des vecteurs non nuls, l'orthogonalité équivaut à $\theta = \pi/2$. Définir l'orthogonalité par la condition $\mathbf{v}\cdot\mathbf{w} = 0$ présente la commodité mineure d'inclure également le vecteur nul : il est orthogonal à tout vecteur, bien qu'aucun angle ne soit défini pour lui.

<!--en:5ee71a04-->
Traduire l':eqref:`eq_mdl-angle_formula` en code ne prend que deux lignes, assorties d'une précaution numérique qui mérite d'être relevée. Testons cette fonction sur notre couple filé ainsi que sur un couple colinéaire volontairement piégeux, $\mathbf{v} = (10^8 + 1, 3, 7)$ et $3\mathbf{v}$, dont le vrai cosinus vaut $1$ et le vrai angle $0$. Pour le couple colinéaire, nous affichons également le cosinus brut diminué de $1$ ainsi que la valeur de `arccos` sans écrêtage.

<!--en:3f9251d9-->
La première valeur vaut $0.785 = \pi/4$, ce qui correspond bien à l'angle de $45^\circ$ de notre exemple. Les trois valeurs suivantes montrent pourquoi `np.clip` est indispensable. En arithmétique exacte, l'inégalité de Cauchy–Schwarz maintient le quotient dans $[-1, 1]$. En arithmétique à virgule flottante, un arrondi peut le faire déborder d'une unité sur le dernier chiffre significatif : ici, le couple colinéaire produit $1 + 2.2 \times 10^{-16}$, amenant `np.arccos` à renvoyer `nan`. Écrêter dans $[-1, 1]$ rétablit la bonne réponse, $0$.

<!--en:7e89e81d-->
L'inégalité de Cauchy–Schwarz montre également que la longueur d'une somme ne dépasse jamais la somme des longueurs. Développer $\|\mathbf{v} + \mathbf{w}\|^2$ et majorer le terme croisé $2\,\mathbf{v}\cdot\mathbf{w}$ par $2\,\|\mathbf{v}\|\|\mathbf{w}\|$ grâce à l':eqref:`eq_mdl-cauchy-schwarz` donne l'*inégalité triangulaire*, $\|\mathbf{v} + \mathbf{w}\| \le \|\mathbf{v}\| + \|\mathbf{w}\|$, tout comme à la :numref:`sec_linear-algebra`.

<!--en:1b1046c8-->
## Sous-espaces et moindres carrés

<!--en:d3495f0e-->
### Espace engendré, bases et sous-espaces

<!--en:419d5f9e-->
Supposons que nous mesurions une grandeur à trois instants, en $t = 0, 1, 2$, et que nous souhaitions ajuster la meilleure droite $C + Dt$ à nos données. Empilons les mesures dans un vecteur $\mathbf{y} \in \mathbb{R}^3$, regroupons les instants dans $\mathbf{t} = (0, 1, 2)$ et posons $\mathbf{1} = (1, 1, 1)$. Évaluer la droite aux trois instants produit le vecteur $C\mathbf{1} + D\mathbf{t}$. Trouver la meilleure droite revient donc à trouver le vecteur de la forme $C\mathbf{1} + D\mathbf{t}$ le plus proche de $\mathbf{y}$. Lorsque $C$ et $D$ décrivent l'ensemble des nombres réels, ces vecteurs candidats balaient un plan passant par l'origine dans $\mathbb{R}^3$. La projection sur une droite gérait une seule direction ; pour traiter des plans et leurs analogues de dimension supérieure, il nous faut un petit bagage terminologique classique. Les lecteurs déjà familiers des notions d'espace engendré, de base et de sous-espace peuvent passer directement à la sous-section suivante, où nous achevons l'ajustement de cette droite.

<!--en:bef40482-->
Une somme pondérée $a_1\mathbf{v}_1 + \cdots + a_k\mathbf{v}_k$ est appelée *combinaison linéaire* des vecteurs $\mathbf{v}_1, \ldots, \mathbf{v}_k$. L'ensemble de toutes ces combinaisons est leur *espace engendré* (ou *sous-espace engendré*),

<!--en:a9e21417-->
Dans $\mathbb{R}^2$ (:numref:`fig_mdl-la-span`), l'espace engendré par un unique vecteur non nul est la droite passant par l'origine dirigée par ce vecteur, tandis que l'espace engendré par deux vecteurs non portés par une même droite passant par l'origine est le plan tout entier. Dans notre problème d'ajustement linéaire, l'ensemble de tous les ajustements candidats est $\operatorname{span}(\mathbf{1}, \mathbf{t})$.

<!--en:e12cb16d-->
![À gauche : l'espace engendré par un unique vecteur non nul $\mathbf{v}$ est l'ensemble de tous ses multiples scalaires, qui forme une droite passant par l'origine et donc un sous-espace de dimension un. À droite : deux vecteurs non portés par une même droite passant par l'origine engendrent tout le plan ; le parallélogramme en pointillés décompose $\mathbf{x}$ sous la forme $2\mathbf{u} + \mathbf{w}$, avec unicité des coordonnées car $\mathbf{u}$ et $\mathbf{w}$ sont linéairement indépendants.](../img/mdl-la-span.svg)

<!--en:b5eefee7-->
Remarquons qu'un espace engendré est toujours stable par addition et par multiplication scalaire : additionner deux combinaisons linéaires, ou multiplier l'une d'elles par un réel, produit encore une combinaison linéaire. Tout ensemble non vide de vecteurs vérifiant ces deux propriétés de stabilité est appelé un *sous-espace vectoriel* (ou simplement *sous-espace*). Tout sous-espace contient nécessairement le vecteur nul $\mathbf{0}$ (il suffit de multiplier n'importe quel élément par $0$), ce qui implique qu'une droite ou un plan ne passant pas par l'origine n'est pas un sous-espace. Dans $\mathbb{R}^2$, les seuls sous-espaces sont l'origine seule, les droites passant par l'origine et $\mathbb{R}^2$ lui-même ; dans $\mathbb{R}^3$, les plans passant par l'origine viennent s'ajouter à la liste.

<!--en:db1a9cbc-->
Une famille de vecteurs qui engendre un sous-espace peut comporter des redondances. Dès qu'un vecteur appartient déjà à l'espace engendré par les autres, nous pouvons le retirer sans réduire l'espace engendré. Une famille de vecteurs est dite *linéairement indépendante* (ou *libre*) lorsqu'elle ne présente aucune redondance de ce type, autrement dit lorsque la seule combinaison linéaire $a_1\mathbf{v}_1 + \cdots + a_k\mathbf{v}_k$ égale à $\mathbf{0}$ est la combinaison triviale où chaque $a_i = 0$. Nos vecteurs $\mathbf{1}$ et $\mathbf{t}$ sont linéairement indépendants : $a_1\mathbf{1} + a_2\mathbf{t} = (a_1,\, a_1 + a_2,\, a_1 + 2a_2)$ ne s'annule que lorsque $a_1 = a_2 = 0$.

<!--en:67c38f91-->
Une *base* d'un sous-espace est une famille linéairement indépendante de vecteurs qui l'engendre. Les vecteurs familiers $\mathbf{e}_1 = (1, 0)$ et $\mathbf{e}_2 = (0, 1)$ forment la *base canonique* de $\mathbb{R}^2$, bien que le couple incliné de la :numref:`fig_mdl-la-span` constitue une base tout aussi légitime. Un théorème fondamental de l'algèbre linéaire (que nous admettons) établit que toutes les bases d'un même sous-espace possèdent le même nombre de vecteurs ; cet effectif commun est la *dimension* du sous-espace. Voilà qui donne un sens précis au $d$ de « espace de dimension $d$ » : $\mathbb{R}^d$ est de dimension $d$ parce que $\mathbf{e}_1, \ldots, \mathbf{e}_d$ en est une base. De même, nos droites candidates forment un sous-espace de dimension deux de $\mathbb{R}^3$.

<!--en:317ca8f8-->
C'est l'indépendance linéaire qui confère à chaque point d'un sous-espace des coordonnées uniques. Si $\mathbf{v}_1, \ldots, \mathbf{v}_k$ est une base d'un sous-espace $S$, alors tout $\mathbf{x} \in S$ s'écrit d'une manière et d'une seule sous la forme $\mathbf{x} = a_1\mathbf{v}_1 + \cdots + a_k\mathbf{v}_k$. Il existe au moins une décomposition puisque la base engendre $S$. S'il en existait deux, de coefficients $a_i$ et $b_i$, leur différence donnerait $\sum_i (a_i - b_i)\,\mathbf{v}_i = \mathbf{0}$, et la liberté impose alors $a_i = b_i$ pour tout $i$.

<!--en:ad2b1e90-->
Une fois une base fixée, un sous-espace de dimension $k$ se comporte exactement comme $\mathbb{R}^k$ : chaque point est désigné de façon unique par l'uplet de ses coordonnées $(a_1, \ldots, a_k)$. Dans notre ajustement linéaire, ces coordonnées ne sont autres que l'ordonnée à l'origine $C$ et la pente $D$.

<!--en:629b53ef-->
### Projection sur un sous-espace

<!--en:381ab7b6-->
Revenons à l'ajustement de notre droite pour les mesures concrètes $\mathbf{y} = (6, 0, 0)$. Nous cherchons le point $C\mathbf{1} + D\mathbf{t}$ du plan $\operatorname{span}(\mathbf{1}, \mathbf{t})$ le plus proche de $\mathbf{y}$. Lorsque nous projetions sur une droite, le point le plus proche laissait un résidu orthogonal à cette droite. Projeter sur un plan doit laisser un résidu orthogonal au plan tout entier, et par conséquent orthogonal à la fois à $\mathbf{1}$ et à $\mathbf{t}$ (propriété que nous démontrons dans un instant). Annuler ces deux produits scalaires fournit un système linéaire de deux équations à deux inconnues :

<!--en:223d0bdd-->
Retrancher la première équation à la seconde donne $2D = -6$, soit $D = -3$ et $C = 5$. La droite de meilleur ajustement est donc $5 - 3t$. Les valeurs qu'elle prédit en $t = 0, 1, 2$ forment le vecteur $(5, 2, -1)$, laissant pour résidu $\mathbf{r} = \mathbf{y} - (5, 2, -1) = (1, -2, 1)$. Les deux conditions d'orthogonalité sont bien vérifiées : $\mathbf{r}\cdot\mathbf{1} = 1 - 2 + 1 = 0$ et $\mathbf{r}\cdot\mathbf{t} = 0 - 2 + 2 = 0$. Le théorème de Pythagore scinde à nouveau proprement le carré de la norme de $\mathbf{y}$ : $36 = 30 + 6$. À titre de comparaison, projeter $\mathbf{y}$ sur la seule direction $\mathbf{1}$ donne l'ajustement constant $\mathbf{y}\cdot\mathbf{1}/\mathbf{1}\cdot\mathbf{1} = 2$ (la moyenne empirique), dont le résidu $(4, -2, -2)$ a pour carré de norme $24$. Autoriser une pente selon $\mathbf{t}$ fait chuter l'erreur quadratique de $24$ à $6$. La :numref:`fig_mdl-la-least-squares` représente cette projection dans $\mathbb{R}^3$.

<!--en:5881c1fd-->
![Les moindres carrés vus comme une projection : le vecteur des mesures $\mathbf{y}=(6, 0, 0)$ se situe hors du plan des droites candidates $C\mathbf{1}+D\mathbf{t}$ ; le point du plan le plus proche est $(5, 2, -1)$ (la droite $5-3t$), et le résidu $(1, -2, 1)$ est perpendiculaire à la fois à $\mathbf{1}$ et à $\mathbf{t}$.](../img/mdl-la-least-squares.svg)

<!--en:806b6db2-->
Pour énoncer et démontrer simplement le résultat général, il est commode de choisir une base dont les vecteurs sont deux à deux orthogonaux et de longueur unité. Une base $\mathbf{q}_1, \ldots, \mathbf{q}_k$ d'un sous-espace $S \subseteq \mathbb{R}^n$ est dite *orthonormée* lorsque chaque vecteur vérifie $\|\mathbf{q}_i\| = 1$ et que deux vecteurs distincts vérifient $\mathbf{q}_i\cdot\mathbf{q}_j = 0$. Tout sous-espace engendré par une famille finie possède une telle base : la :numref:`subsec_mdl-gram-schmidt` en construit une à l'aide de la seule projection sur une droite. Si nous rangeons ces vecteurs de base en colonnes d'une matrice $\mathbf{Q}$ de taille $n \times k$, l'orthonormalité s'écrit sous la forme compacte $\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}_k$, puisque le coefficient $(i, j)$ de $\mathbf{Q}^\top\mathbf{Q}$ vaut $\mathbf{q}_i\cdot\mathbf{q}_j$. Dans tout ce chapitre, nous réservons la lettre $\mathbf{Q}$ aux matrices à colonnes orthonormées. La proposition suivante est le résultat fondamental que la suite du chapitre sollicitera le plus souvent.

<!--en:1065ae07-->
**Proposition (projection sur un sous-espace).** *Soit $\mathbf{Q}$ une matrice à colonnes orthonormées engendrant $S$, et posons $\mathbf{P} =
\mathbf{Q}\mathbf{Q}^\top$. Alors, pour tout $\mathbf{x} \in \mathbb{R}^n$ :*
(i) *$\mathbf{P}\mathbf{x} \in S$, et le résidu $\mathbf{x} -
\mathbf{P}\mathbf{x}$ est orthogonal à tout vecteur de $S$ ;*
(ii) *$\mathbf{P}\mathbf{x}$ est l'unique point de $S$ le plus proche de $\mathbf{x}$ ;*
(iii) *$\mathbf{P}^2 = \mathbf{P}$ et $\mathbf{P}^\top = \mathbf{P}$.*

<!--en:ac543032-->
**Démonstration.** Pour (i), $\mathbf{P}\mathbf{x} = \mathbf{Q}(\mathbf{Q}^\top\mathbf{x})$ est une combinaison linéaire des colonnes de $\mathbf{Q}$, donc appartient à $S$. Multiplier le résidu à gauche par $\mathbf{Q}^\top$ donne

<!--en:0d321c20-->
de sorte que le résidu est orthogonal à chaque colonne $\mathbf{q}_i$, et par suite à toute combinaison linéaire de ces colonnes. Pour (ii), prenons un vecteur quelconque $\mathbf{s} \in S$ et écrivons $\mathbf{x} - \mathbf{s} = (\mathbf{x} - \mathbf{P}\mathbf{x}) + (\mathbf{P}\mathbf{x} - \mathbf{s})$. Comme $\mathbf{P}\mathbf{x} - \mathbf{s}$ appartient à $S$ tandis que $\mathbf{x} - \mathbf{P}\mathbf{x}$ est orthogonal à $S$, le théorème de Pythagore de l':eqref:`eq_mdl-pythagoras` donne

<!--en:70de726d-->
avec égalité uniquement lorsque $\mathbf{s} = \mathbf{P}\mathbf{x}$. Pour (iii), $\mathbf{P}^2 = \mathbf{Q}(\mathbf{Q}^\top\mathbf{Q})\mathbf{Q}^\top =
\mathbf{Q}\mathbf{Q}^\top = \mathbf{P}$, et $\mathbf{P}^\top = (\mathbf{Q}^\top)^\top\mathbf{Q}^\top = \mathbf{P}$. $\blacksquare$

<!--en:bbf24b27-->
Réciproquement, la condition d'orthogonalité du point (i) caractérise de manière unique le point le plus proche. Si un vecteur $\mathbf{s} \in S$ laisse un résidu $\mathbf{x} - \mathbf{s}$ orthogonal à $S$, alors la différence $\mathbf{P}\mathbf{x} - \mathbf{s} = (\mathbf{x} - \mathbf{s}) - (\mathbf{x} - \mathbf{P}\mathbf{x})$ appartient à la fois à $S$ et à l'orthogonal de $S$ ; elle est donc orthogonale à elle-même, ce qui impose $\mathbf{s} = \mathbf{P}\mathbf{x}$. C'est la raison pour laquelle la résolution des deux équations d'orthogonalité dans notre ajustement linéaire fournissait à coup sûr le point le plus proche.

<!--en:6b0a66d2-->
Chacune des deux moitiés de la propriété (iii) possède une interprétation géométrique limpide. L'identité $\mathbf{P}^2 = \mathbf{P}$ exprime que projeter une seconde fois ne change plus rien, puisque la première projection a déjà atterri dans $S$. La symétrie, $\mathbf{P}^\top = \mathbf{P}$, est ce qui rend la projection *orthogonale*. Une matrice vérifiant $\mathbf{P}^2 = \mathbf{P}$ sans être symétrique est un projecteur *oblique* : elle rabat les vecteurs sur son espace des colonnes parallèlement à une direction inclinée et manque en général le point le plus proche (:exref:`ex_mdl-geometry-linear-algebraic-ops-projectors`). En dimension un ($k = 1$), prendre l'unique colonne unitaire $\mathbf{q} = \mathbf{w}/\|\mathbf{w}\|$ ramène directement $\mathbf{P} = \mathbf{q}\mathbf{q}^\top$ à notre formule antérieure de projection sur une droite de l':eqref:`eq_mdl-projection`.

<!--en:b116e9c4-->
Notre ajustement de droite est un cas particulier des *moindres carrés*, le problème d'optimisation au cœur de la régression linéaire. Soit $\mathbf{A}$ une matrice de données dont les lignes sont les exemples et les colonnes les caractéristiques, et soit $\mathbf{y}$ le vecteur des cibles. La méthode des moindres carrés cherche le vecteur de coefficients $\mathbf{x}$ qui minimise l'erreur quadratique :

<!--en:2ea316d1-->
Lorsque $\mathbf{x}$ décrit l'ensemble des vecteurs de coefficients, $\mathbf{A}\mathbf{x}$ décrit l'espace engendré par les colonnes de $\mathbf{A}$, appelé son *espace des colonnes* $\operatorname{col}(\mathbf{A})$. Le problème des moindres carrés demande donc le point de $\operatorname{col}(\mathbf{A})$ le plus proche de $\mathbf{y}$. D'après notre proposition sur la projection, ce point est celui dont le résidu $\mathbf{y} - \mathbf{A}\hat{\mathbf{x}}$ est orthogonal à chaque colonne de $\mathbf{A}$. Écrire cette condition d'orthogonalité sous la forme $\mathbf{A}^\top(\mathbf{y} - \mathbf{A}\hat{\mathbf{x}}) = \mathbf{0}$ fournit les *équations normales*,

<!--en:24a0a268-->
Il s'agit de l'écriture matricielle du système $2 \times 2$ que nous avons résolu à la main : pour l'ajustement de droite, $\mathbf{A} = [\mathbf{1}\ \mathbf{t}]$ donne $\mathbf{A}^\top\mathbf{A} = \left(\begin{smallmatrix}3&3\\3&5\end{smallmatrix}\right)$ et $\mathbf{A}^\top\mathbf{y} = (6, 0)$. Dès que les colonnes de $\mathbf{A}$ sont linéairement indépendantes, $\mathbf{A}^\top\mathbf{A}$ est inversible et le vecteur optimal des coefficients $\hat{\mathbf{x}}$ est unique. Même lorsque les colonnes sont liées, le vecteur ajusté $\mathbf{A}\hat{\mathbf{x}}$ demeure unique puisqu'il reste le point le plus proche dans $\operatorname{col}(\mathbf{A})$, bien que plusieurs vecteurs de coefficients $\hat{\mathbf{x}}$ puissent le réaliser.

<!--en:e863250c-->
En code, nous disposons ainsi de deux voies pour calculer l'ajustement $5 - 3t$ : résoudre directement les équations normales, ou projeter à l'aide de $\mathbf{P} = \mathbf{Q}\mathbf{Q}^\top$. Pour obtenir $\mathbf{Q}$, nous faisons appel à `np.linalg.qr`, qui construit une base orthonormée de l'espace des colonnes d'une matrice à colonnes indépendantes (nous allons en construire une à la main dans la sous-section suivante).

<!--en:9b7ccddf-->
Les deux voies retrouvent notre calcul manuel : les coefficients $C = 5$ et $D = -3$, les valeurs projetées $(5, 2, -1)$ et le résidu $(1, -2, 1)$. Les deux normes de contrôle affichées à la seconde ligne s'annulent aux erreurs d'arrondi près, confirmant $\mathbf{P}^2 = \mathbf{P}$ et $\mathbf{Q}^\top\mathbf{r} = \mathbf{0}$.

<!--en:f30c7218-->
Sur un minuscule problème bien conditionné comme celui-ci, les deux méthodes s'accordent parfaitement. Lorsque les colonnes de $\mathbf{A}$ sont presque liées, en revanche, former $\mathbf{A}^\top\mathbf{A}$ élève au carré le nombre de conditionnement du problème, c'est-à-dire sa sensibilité aux erreurs d'arrondi (comme nous l'établirons à la :numref:`subsec_mdl-condition-number`). Pour cette raison, les solveurs de moindres carrés utilisés en production évitent les équations normales et travaillent directement avec une base orthonormée de l'espace des colonnes.

<!--en:1e921c1c-->
### Procédé de Gram–Schmidt et factorisation QR

<!--en:96f1ccae-->
Comment construit-on concrètement une base orthonormée ? Par projections successives. Étant donné deux vecteurs linéairement indépendants, conservons la direction du premier et retranchons au second son ombre portée sur le premier. D'après notre proposition de projection, ce qu'il en reste est orthogonal au premier vecteur.

<!--en:792335e2-->
Exécutons ce calcul sur $\mathbf{a}_1 = (3, 4)$ et $\mathbf{a}_2 = (1, 0)$. Normaliser $\mathbf{a}_1$ donne $\mathbf{q}_1 = \mathbf{a}_1/5 = (0.6, 0.8)$. L'ombre de $\mathbf{a}_2$ sur $\mathbf{q}_1$ vaut $(\mathbf{q}_1\cdot\mathbf{a}_2)\,\mathbf{q}_1 = 0.6\,(0.6, 0.8) = (0.36, 0.48)$. En la retranchant, il reste $(1, 0) - (0.36, 0.48) = (0.64, -0.48)$, un vecteur de longueur $0.8$ qui est effectivement orthogonal à $\mathbf{q}_1$ ($0.384 - 0.384 = 0$). Normaliser ce reste donne $\mathbf{q}_2 = (0.8, -0.6)$. Relire ces étapes à rebours exprime chacun des vecteurs initiaux dans la nouvelle base orthonormée :

<!--en:c1400eeb-->
En écriture matricielle, cela se résume à $\mathbf{A} = \mathbf{Q}\mathbf{R}$, où $\mathbf{A} = [\mathbf{a}_1\ \mathbf{a}_2]$, $\mathbf{Q} = [\mathbf{q}_1\ \mathbf{q}_2]$ et $\mathbf{R} = \left(\begin{smallmatrix}5&0.6\\0&0.8\end{smallmatrix}\right)$ regroupe les produits scalaires $\mathbf{q}_i\cdot\mathbf{a}_j$. Remarquons pourquoi $\mathbf{R}$ est triangulaire supérieure : par construction, chaque vecteur $\mathbf{a}_j$ ne dépend que de $\mathbf{q}_1, \ldots, \mathbf{q}_j$.

<!--en:bf691021-->
Étendre cette construction à une famille libre quelconque $\mathbf{a}_1, \ldots, \mathbf{a}_k$ donne le *procédé de Gram–Schmidt*. Nous traitons les vecteurs dans l'ordre : pour chaque $\mathbf{a}_j$, nous retranchons ses projections de l':eqref:`eq_mdl-projection` sur les vecteurs unitaires $\mathbf{q}_1, \ldots, \mathbf{q}_{j-1}$ déjà construits, puis nous normalisons le reste afin d'obtenir $\mathbf{q}_j$. Il en résulte à la fois une base orthonormée de l'espace engendré $\operatorname{span}(\mathbf{a}_1, \ldots, \mathbf{a}_k)$ et la *factorisation QR* $\mathbf{A} = \mathbf{Q}\mathbf{R}$, où $\mathbf{Q}$ est à colonnes orthonormées et $\mathbf{R}$ est triangulaire supérieure à coefficients diagonaux strictement positifs. L'indépendance linéaire est indispensable à cette factorisation, car un vecteur appartenant déjà à l'espace engendré par ses prédécesseurs laisse un reste nul impossible à normaliser. Si nous cherchons uniquement une base orthonormée de l'espace engendré, il suffit d'ignorer tout vecteur dont le reste est nul et de poursuivre. Toute famille génératrice finie fournit ainsi une base orthonormée, ce qui justifie l'affirmation d'existence invoquée plus haut.

<!--en:9979f561-->
Les bibliothèques numériques calculent la factorisation QR au moyen d'un autre algorithme fondé sur des réflexions, bien plus stable en arithmétique à virgule flottante. Sa sortie ne coïncide avec celle de Gram–Schmidt qu'au signe près : changer le signe d'une colonne de $\mathbf{Q}$ ainsi que de la ligne correspondante de $\mathbf{R}$ laisse le produit $\mathbf{Q}\mathbf{R}$ inchangé. Lorsque $\mathbf{A}$ est à colonnes indépendantes, ces inversions de signe constituent la seule ambiguïté. Comparons notre calcul de Gram–Schmidt en deux étapes à `np.linalg.qr` et vérifions qu'ils produisent bien les mêmes colonnes au signe près.

<!--en:78f737a8-->
Gram–Schmidt produit $(0.6, 0.8)$ et $(0.8, -0.6)$, tandis que `np.linalg.qr` renvoie l'opposé de ces deux colonnes accompagné des termes diagonaux $-5$ et $-0.8$ dans $\mathbf{R}$ : c'est la même base et, au signe près, les mêmes produits scalaires $5$, $0.6$ et $0.8$ que ceux trouvés à la main. En virgule flottante, l'ordre dans lequel les soustractions sont exécutées a lui aussi son importance. Sur des colonnes presque liées, la formulation ci-dessus, dite de Gram–Schmidt *classique*, perd peu à peu l'orthogonalité (:exref:`ex_mdl-geometry-linear-algebraic-ops-gram-schmidt`).

<!--en:fb799edf-->
## Similarité en grande dimension

<!--en:3e11721f-->
Jusqu'ici, chaque résultat s'accompagnait d'une figure dans $\mathbb{R}^2$ ou $\mathbb{R}^3$. Nous passons maintenant à des espaces où plus aucun dessin n'est possible, en nous demandant à quel point deux images réelles sont similaires et quelle similarité attendre par pur hasard entre deux vecteurs sans rapport entre eux. Nous chargeons le jeu de données Fashion-MNIST (:numref:`sec_fashion_mnist`) via `d2l.FashionMNIST` sous forme de tableaux NumPy, en aplatissant chaque image en une ligne de $784$ pixels ramenés dans $[0, 1]$.

<!--en:9a18cdc3-->
Chacune de ces $70{,}000$ images est désormais un point de $\mathbb{R}^{784}$.

<!--en:cdacda60-->
### Similarité cosinus

<!--en:baaf30d4-->
Le quotient figurant dans l':eqref:`eq_mdl-angle_formula` est la *similarité cosinus* (:numref:`sec_linear-algebra`),

<!--en:dd159002-->
La similarité cosinus compare les directions en ignorant les longueurs : une image et sa copie assombrie à $10\%$ de luminosité sont très éloignées au sens de la distance euclidienne, et pourtant leur similarité cosinus vaut toujours $1$.

<!--en:f92b2d05-->
Cette invariance d'échelle fait de la similarité cosinus la mesure de référence pour la recherche des plus proches voisins parmi des plongements ainsi que pour les objectifs d'apprentissage contrastif tels que SimCLR :cite:`Chen.Kornblith.Norouzi.ea.2020`, qui alignent les directions des plongements produits à partir de deux vues d'une même image. La couche d'attention du transformeur original fait un choix différent : elle utilise le produit scalaire *non normalisé* mis à l'échelle par $1/\sqrt{d}$ (pour des raisons que nous établissons sous peu), de sorte que la longueur des vecteurs y reste porteuse d'information. De nombreux modèles ultérieurs normalisent d'abord les requêtes et les clés (:numref:`subsec_qk-norm`), ce qui ramène le score à un cosinus mis à l'échelle.

<!--en:1aa17ceb-->
### Quasi-orthogonalité de directions aléatoires

<!--en:301e8003-->
Supposons que nous tirions deux images ou deux plongements sans aucun lien entre eux. Quelle similarité cosinus devons-nous attendre sous le seul effet du hasard ? Sans référence, impossible de juger si un cosinus observé est significativement élevé. La référence la plus nette consiste à choisir une direction uniformément au hasard sur la sphère unité, sans privilégier aucune région de l'espace.

<!--en:3b1a9ff9-->
**Proposition (quasi-orthogonalité).** *Fixons un vecteur unitaire $\mathbf{u} \in
\mathbb{R}^d$ et tirons $\mathbf{v}$ selon la loi uniforme sur la sphère unité de $\mathbb{R}^d$. Alors $\cos\theta = \mathbf{u}\cdot\mathbf{v}$ vérifie*

<!--en:fe1ec783-->
**Démonstration.** Comme la loi uniforme sur la sphère est invariante par rotation, nous pouvons tourner le repère de façon que $\mathbf{u} = \mathbf{e}_1$ ; on a alors $\cos\theta = v_1$. La loi est également invariante par changement de signe $\mathbf{v} \mapsto -\mathbf{v}$, d'où $\mathbb{E}[v_1] = 0$. Par symétrie entre les axes, toutes les coordonnées ont même moment d'ordre deux $\mathbb{E}[v_i^2]$. Puisque $\sum_{i=1}^d v_i^2 = \|\mathbf{v}\|^2 = 1$, le passage à l'espérance donne $d\,\mathbb{E}[v_1^2] = \mathbb{E}\bigl[\sum_{i=1}^d v_i^2\bigr] = 1$, et par conséquent $\textrm{Var}(\cos\theta) = \mathbb{E}[v_1^2] = 1/d$. La borne de queue découle immédiatement de l'inégalité de Bienaymé-Tchebychev, $\Pr(|X - \mathbb{E}[X]| \ge \varepsilon) \le \textrm{Var}(X)/\varepsilon^2$ (:numref:`sec_prob`). $\blacksquare$

<!--en:caf824ff-->
Le cosinus typique entre deux directions aléatoires est donc d'ordre $1/\sqrt{d}$. En dimension $d = 784$, l'écart-type vaut $1/28 \approx 0.036$, ce qui signifie que deux directions tirées au hasard dans l'espace des images forment presque toujours un angle qui ne s'écarte de l'angle droit que de quelques degrés. L'inégalité de Tchebychev majore la probabilité d'observer $|\cos\theta| \ge 0.1$ par $1/(784 \cdot 0.01) \approx 0.13$, alors que la vraie probabilité est inférieure à $0.01$. Tchebychev reste lâche car elle n'exploite que la variance ; des bornes exponentielles bien plus fines sont établies à la :numref:`sec_mdl-concentration-generalization`.

<!--en:9f0ccbbb-->
Les basses dimensions offrent un visage radicalement différent (:numref:`fig_mdl-la-cosine-highd`). Dans le plan ($d = 2$), l'angle entre une direction fixe et une direction aléatoire suit la loi uniforme sur $[0, \pi]$, de sorte que tomber à moins de $0.1$ radian de l'orthogonalité est tout aussi probable que tomber à moins de $0.1$ radian de la colinéarité (environ $6\%$ dans chaque cas). Pourtant, le *cosinus* s'accumule au voisinage de $\pm 1$, car la fonction $\cos\theta$ s'aplatit près de $\theta = 0$ et de $\theta = \pi$ : la probabilité d'avoir $|\cos\theta| > 0.9$ vaut environ $0.29$, contre seulement $0.06$ pour $|\cos\theta| < 0.1$. En dimension $d = 3$, le cosinus est uniforme sur $[-1, 1]$, résultat classique déjà connu d'Archimède. À partir de $d = 4$, la densité présente un pic en $0$ ; dès $d = 10$, elle dessine une cloche de largeur $1/\sqrt{10} \approx 0.32$, et en $d = 1000$ elle s'est resserrée en un pic étroit de largeur voisine de $0.03$.

<!--en:bacff0e4-->
![Histogrammes du cosinus entre deux vecteurs unitaires aléatoires indépendants en dimensions $d = 2$, $10$ et $1000$. En $d = 2$, le cosinus s'accumule près de $\pm 1$ bien que l'angle soit uniforme. Dès $d = 10$, il forme une cloche autour de $0$, et en $d = 1000$ il se concentre en un pic étroit de largeur $\approx 1/\sqrt{d}$, conformément à la proposition.](../img/mdl-la-cosine-highd.svg)

<!--en:3d0eff3b-->
Vérifions par simulation cette référence isotrope en dimension $d = 784$. Comme la loi d'un vecteur gaussien centré réduit est invariante par rotation, le diviser par sa norme produit un vecteur unitaire uniforme sur la sphère. Dans la même cellule, nous estimons également une variance dont nous aurons besoin dans un instant pour l'attention : la variance de $\mathbf{q}\cdot\mathbf{k}$ pour deux vecteurs indépendants suivant la loi normale centrée réduite en dimension $64$.

<!--en:d5b6876d-->
L'écart-type empirique coïncide bien avec $1/\sqrt{784} \approx 0.036$, et la variance du produit scalaire non normalisé est proche de $64$, la dimension.

<!--en:a55c9d3d-->
Les données réelles, toutefois, sont rarement isotropes. Deux images Fashion-MNIST sans rapport entre elles se comportent-elles comme des vecteurs quasi orthogonaux ? Tirons au sort $5{,}000$ paires d'images de test et mesurons leurs cosinus, d'abord sur les pixels bruts, puis après soustraction de l'image moyenne d'entraînement.

<!--en:bdc7c618-->
Nous en sommes très loin. Les images brutes présentent un cosinus moyen voisin de $0.6$ avec un écart-type d'environ $0.18$, bien loin de $0 \pm 0.036$. La raison est élémentaire : les intensités de pixels étant positives ou nulles, toutes les images résident dans le même orthant positif de $\mathbb{R}^{784}$, ce qui interdit tout produit scalaire négatif. Soustraire l'image moyenne recentre les cosinus en $0$, mais leur écart-type, d'environ $0.34$, demeure près de dix fois supérieur à la valeur isotrope. D'après notre proposition, une dispersion de $0.34$ correspond à des directions aléatoires dans un espace de huit ou neuf dimensions seulement ($1/0.34^2$ est compris entre $8$ et $9$). Jugées à l'aune de leurs cosinus, les images centrées se comportent comme un nuage vivant dans moins de dix dimensions plutôt que dans $784$, premier aperçu de la structure de bas rang que nous étudierons à la :numref:`sec_mdl-svd-low-rank`. En pratique, cela signifie qu'un cosinus ne peut être jugé grand que s'il se détache au-dessus de la dispersion des paires non apparentées issues du *même* jeu de données ; entraîner un modèle de plongement sert précisément à hisser les paires apparentées au-dessus de ce bruit de fond.

<!--en:c078f0e2-->
### L'échelle des scores d'attention

<!--en:aa1c0d22-->
L'attention par produit scalaire (:numref:`sec_attention-scoring-functions`) évalue une requête $\mathbf{q} \in \mathbb{R}^d$ face à des clés $\mathbf{k}_1, \mathbf{k}_2, \ldots$ au moyen du quotient $\mathbf{q}\cdot\mathbf{k}_j/\sqrt{d}$ avant de faire passer ces scores dans un softmax :cite:`Vaswani.Shazeer.Parmar.ea.2017`. Un bref calcul de variance explique l'origine du facteur $\sqrt{d}$. Supposons les $2d$ coordonnées de $\mathbf{q}$ et de $\mathbf{k}$ mutuellement indépendantes, de moyenne $0$ et de variance $1$. Chaque produit $q_i k_i$ est alors de moyenne $0$ et de variance $\mathbb{E}[q_i^2]\,\mathbb{E}[k_i^2] = 1$, et deux termes distincts sont non corrélés puisque $\mathbb{E}[(q_i k_i)(q_j k_j)] = \mathbb{E}[q_i]\,\mathbb{E}[k_i]\,\mathbb{E}[q_j]\,\mathbb{E}[k_j] = 0$ pour $i \neq j$. Les variances des $d$ termes s'additionnent donc :

<!--en:b15a3f27-->
Ainsi, les produits scalaires bruts ont un écart-type égal à $\sqrt{d}$, qui croît avec la dimension de la tête ; diviser par $\sqrt{d}$ rétablit une variance unité. Sans cette mise à l'échelle, le softmax sature en produisant des poids quasi binaires (one-hot). Pour $d = 64$, les scores bruts ont un écart-type de $8$, et deux scores séparés de $8$ reçoivent les poids softmax $0.9997$ et $0.0003$ ; diviser par $\sqrt{d} = 8$ ramène ces poids à des valeurs équilibrées de $0.73$ et $0.27$. La géométrie livre exactement le même facteur d'échelle : chaque vecteur a une norme de l'ordre de $\sqrt{d}$, tandis que le cosinus entre deux directions indépendantes est de l'ordre de $1/\sqrt{d}$, de sorte que leur produit scalaire a pour grandeur typique $\sqrt{d}\cdot\sqrt{d}\cdot (1/\sqrt{d}) = \sqrt{d}$.

<!--en:4e03ff86-->
La quasi-orthogonalité ne rend cependant pas inoffensives les clés non pertinentes lorsqu'elles sont très nombreuses. Bien qu'un cosinus isolé entre vecteurs sans lien soit d'ordre $1/\sqrt{d}$, le *plus grand* cosinus parmi $n$ clés indépendantes croît, au premier ordre, comme $\sqrt{2\ln n / d}$. Dans un grand index de recherche documentaire, cette meilleure coïncidence fortuite vaut plusieurs fois $1/\sqrt{d}$ : une clé réellement pertinente doit donc franchir un seuil nettement plus élevé, ce que l'entraînement se charge d'organiser (l'exercice :exref:`ex_mdl-geometry-linear-algebraic-ops-random-cosines` chiffre concrètement cet effet).

<!--en:f9f996c7-->
## Hyperplans et frontières de décision

<!--en:09326fa0-->
Un classifieur linéaire pose deux questions géométriques à propos d'une entrée $\mathbf{x}$ : de quel côté d'une frontière de décision tombe-t-elle, et à quelle distance de cette frontière se trouve-t-elle ? Tout au long de cette section, nous écrivons la frontière sous la forme $\mathbf{w}\cdot\mathbf{x} + b = 0$.

<!--en:267a7007-->
### Hyperplans et distance algébrique

<!--en:ded15950-->
Dans le plan, cette équation définit une droite, et un bref exemple met en évidence les rôles respectifs de $\mathbf{w}$ et de $b$. Prenons $\mathbf{w} = (2, 1)$ et $b = -1$. Les points vérifiant $2x + y - 1 = 0$ forment la droite $y = 1 - 2x$. Tout point $\mathbf{x}$ de cette droite vérifie $\mathbf{w}\cdot\mathbf{x} = -b$, de sorte que son ombre sur $\mathbf{w}$ a toujours la même longueur algébrique au sens de l':eqref:`eq_mdl-signed-length` :

<!--en:de579ee2-->
Géométriquement, la droite est perpendiculaire à $\mathbf{w}$ et coupe sa direction à l'abscisse algébrique $-b/\|\mathbf{w}\|$, soit à la distance $|b|/\|\mathbf{w}\| = 1/\sqrt{5} \approx 0.45$ de l'origine.

<!--en:5b710d5e-->
Rien ne change en dimension supérieure. Un *hyperplan* de $\mathbb{R}^d$ est un ensemble de la forme $\{\mathbf{x} : \mathbf{w}\cdot\mathbf{x} + b = 0\}$ avec $\mathbf{w} \neq \mathbf{0}$ ; nous appelons $\mathbf{w}$ son vecteur *normal* et $b$ son *biais* (ou *décalage*). Ce n'est rien d'autre qu'un translaté du sous-espace $\mathbf{w}\cdot\mathbf{x} = 0$, qui est de dimension $d - 1$ (:numref:`subsec_mdl-rank`) : une droite dans $\mathbb{R}^2$, un plan dans $\mathbb{R}^3$ et une feuille plate de dimension $783$ dans l'espace des images. L'hyperplan partage $\mathbb{R}^d$ en deux *demi-espaces*, $\mathbf{w}\cdot\mathbf{x} + b > 0$ et $\mathbf{w}\cdot\mathbf{x} + b < 0$. Faire varier $b$ translate l'hyperplan parallèlement à lui-même le long de $\mathbf{w}$ sans l'incliner.

<!--en:b183d8d7-->
À quelle distance de l'hyperplan se situe un point quelconque $\mathbf{x}$ ? Choisissons un point arbitraire $\mathbf{x}_0$ appartenant à l'hyperplan, de sorte que $\mathbf{w}\cdot\mathbf{x}_0 = -b$. La distance de $\mathbf{x}$ à l'hyperplan est la longueur algébrique de l'ombre du déplacement $\mathbf{x} - \mathbf{x}_0$ sur la normale $\mathbf{w}$, ce qui fournit la *distance algébrique*

<!--en:6df46c96-->
Remarquons que $\mathbf{x}_0$ s'élimine complètement : la distance algébrique ne dépend que de $\mathbf{x}$, $\mathbf{w}$ et $b$. Elle est strictement positive du côté vers lequel pointe $\mathbf{w}$, strictement négative du côté opposé, et nulle sur l'hyperplan lui-même. Dans notre exemple plan, l'origine se trouve à la distance algébrique $-1/\sqrt{5}$, tandis que le point $(1, 1)$ obtient le score $\mathbf{w}\cdot\mathbf{x} + b = 2$, ce qui le place à la distance algébrique $+2/\sqrt{5} \approx 0.89$ du côté positif ; son point le plus proche sur la droite est $(1, 1) - (2/5)(2, 1) = (0.2, 0.6)$. Le point $(0, 1)$ obtient un score de $0$ et appartient directement à la droite (:numref:`fig_mdl-la-hyperplane`).

<!--en:9318899b-->
![L'hyperplan $\mathbf{w}\cdot\mathbf{x}+b=0$ de normale $\mathbf{w}$. À gauche : pour $\mathbf{w}=(2, 1)$ et $b=-1$, l'hyperplan est la droite $2x+y=1$ située à la distance $1/\sqrt{5}$ de l'origine ; le point $(1, 1)$ se trouve à la distance algébrique $2/\sqrt{5}$ du côté vers lequel pointe $\mathbf{w}$, et le demi-plan grisé correspond à $\mathbf{w}\cdot\mathbf{x}+b>0$. À droite : en trois dimensions, la même équation définit un plan.](../img/mdl-la-hyperplane.svg)

<!--en:07751cce-->
Pour un exemple étiqueté $(\mathbf{x}, y)$ avec $y \in \{-1, +1\}$, nous souhaitons également savoir s'il tombe du *bon* côté. Multiplier la distance algébrique par l'étiquette définit la *marge*, $y\,(\mathbf{w}\cdot\mathbf{x} + b)/\|\mathbf{w}\|$, qui est strictement positive lorsque le classement est correct et d'autant plus grande que le point s'enfonce profondément dans son propre demi-espace. Remettre à l'échelle $(\mathbf{w}, b) \to (c\mathbf{w}, cb)$ pour un réel $c > 0$ quelconque laisse invariants tant l'hyperplan que la marge, tout en multipliant le score brut $\mathbf{w}\cdot\mathbf{x} + b$ par $c$. Tout objectif d'apprentissage qui maximise le score brut doit par conséquent contraindre l'échelle de $\mathbf{w}$.

<!--en:18cd2177-->
### Le classifieur de la moyenne la plus proche

<!--en:894b69eb-->
Quel hyperplan choisir pour séparer deux classes ? La règle la plus simple ne demande aucun entraînement itératif : affecter $\mathbf{x}$ à la classe dont la moyenne est la plus proche. Fait remarquable, cette règle se ramène elle-même à un unique hyperplan. Notons $\bar{\mathbf{x}}_0$ et $\bar{\mathbf{x}}_1$ les moyennes des deux classes. En développant le carré des deux distances, le terme quadratique $\|\mathbf{x}\|^2$ se simplifie de part et d'autre :

<!--en:9317fa38-->
À l'aide de l'identité $\|\mathbf{a}\|^2 - \|\mathbf{c}\|^2 = (\mathbf{a} - \mathbf{c})\cdot(\mathbf{a} + \mathbf{c})$, la dernière inégalité s'écrit $\mathbf{w}\cdot\mathbf{x} + b > 0$ en posant

<!--en:3f565447-->
La règle de la « moyenne la plus proche » n'est donc rien d'autre que l'hyperplan médiateur : sa normale pointe d'une moyenne vers l'autre, et il coupe exactement leur milieu. Il n'y a aucun seuil à régler à la main, et la règle est invariante par changement d'échelle uniforme des pixels : multiplier chaque pixel par $c > 0$ envoie $\mathbf{w} \to c\mathbf{w}$ et $b \to c^2 b$, multipliant chaque score par $c^2$ sans modifier la moindre prédiction (l'exercice :exref:`ex_mdl-geometry-linear-algebraic-ops-nearest-centroid` étend cette invariance aux rotations et aux translations, et construit une remise à l'échelle pixel par pixel qui, elle, *modifie* les prédictions).

<!--en:bed05b0b-->
Avant de tester ce classifieur sur les t-shirts et les pantalons, examinons les deux moyennes de classe et calculons l'angle qu'elles forment.

<!--en:caaa38a9-->
Les deux images moyennes sont floues mais immédiatement reconnaissables. Elles ne sont séparées que d'environ $33^\circ$ (un cosinus de $0.84$), bien loin de l'orthogonalité, car les deux vêtements occupent le centre lumineux du cadre. Voir les deux moyennes former un angle aussi faible pourrait nous rendre pessimistes, mais le classifieur de la moyenne la plus proche n'exige nullement des moyennes orthogonales ; il ne s'appuie que sur leur *différence*. Évaluons-le sur l'ensemble des $2{,}000$ images de test de t-shirts et de pantalons.

<!--en:25abcf77-->
Cette règle classe correctement environ $92\%$ des images de test, n'en plaçant que $169$ sur $2{,}000$ du mauvais côté. Tout ce que nous avons fait a consisté à prendre la moyenne de chaque classe et à vérifier de quel côté d'un unique hyperplan tombe chaque image de test.

<!--en:302a4735-->
Pour comprendre d'où proviennent les erreurs restantes, résumons chaque image de test à un seul nombre, sa distance algébrique de l':eqref:`eq_mdl-signed-distance` à la frontière, et traçons l'histogramme correspondant pour chacune des deux classes.

<!--en:ede3ffaa-->
Les deux classes forment des modes bien distincts dont les queues franchissent la frontière. Les t-shirts dessinent une large bosse centrée vers $-4$, tandis que les pantalons forment un pic plus étroit près de $+4$ prolongé par une longue queue s'étirant vers zéro. En moyenne, chaque classe se situe au voisinage de la distance algébrique de sa moyenne d'entraînement, $\mp\|\mathbf{w}\|/2 \approx \mp 3.2$. Quantifions cette figure en calculant l'écart-type de chaque classe le long de $\mathbf{w}$ et en comptant combien d'exemples tombent du mauvais côté.

<!--en:f7018da8-->
Le long de $\mathbf{w}$, les t-shirts présentent un écart-type d'environ $2.4$ et les pantalons d'environ $1.7$, avec $101$ t-shirts et $68$ pantalons mal classés. Comme le centre de chaque classe se trouve à moins de deux écarts-types de la frontière, un taux d'erreur de quelques pour cent n'a rien de surprenant. Notons la limite intrinsèque de cette règle du milieu : elle ne regarde que les deux moyennes de classe et n'a aucun moyen de tenir compte de la taille ou de la forme de chacun des deux nuages. Que se passe-t-il lorsque nous l'appliquons à des paires plus difficiles qui se ressemblent davantage, telles que t-shirts contre chemises ou pulls contre manteaux ?

<!--en:12d45569-->
L'exactitude chute nettement : t-shirts contre chemises descend à environ $79\%$, et pulls contre manteaux tombe à environ $72\%$. Les autres colonnes expliquent pourquoi. Chaque moyenne d'entraînement se situe à la distance $\|\mathbf{w}\|/2$ de la frontière, et ce qui gouverne le chevauchement est cette distance exprimée en unités de l'écart-type de chaque classe le long de $\mathbf{w}$. Pour les t-shirts et les pantalons, cet écart représente de $1.4$ à $1.9$ écarts-types. Pour les deux paires plus ardues, il se réduit à tout juste $0.6$ à $1.0$ écart-type, de sorte qu'une frontière placée au milieu tranche en plein cœur des deux classes. Le remède consiste à incliner $\mathbf{w}$ pour l'écarter des directions le long desquelles les classes présentent une forte variance, idée qui fonde l'analyse discriminante linéaire de Fisher (:exref:`ex_mdl-geometry-linear-algebraic-ops-fisher-direction`). La régression softmax va un pas plus loin en apprenant directement à partir des données tant l'inclinaison que le biais, tandis qu'un réseau profond transforme les entrées elles-mêmes en une représentation où les classes deviennent presque linéairement séparables par un seul hyperplan.

<!--en:9e773092-->
### Les couches vues comme des hyperplans empilés

<!--en:dba2c88b-->
Une couche linéaire de réseau de neurones exécute de nombreux tests d'hyperplans en parallèle. La composante $i$ du produit matrice-vecteur $\mathbf{A}\mathbf{x}$ est le produit scalaire de la ligne $i$ de $\mathbf{A}$ avec $\mathbf{x}$, soit un score $\mathbf{a}_i\cdot\mathbf{x}$ relatif à la normale $\mathbf{a}_i$, et l'ajout d'un vecteur de biais transforme chaque composante en un score d'hyperplan. Par exemple, la couche softmax à dix classes de la :numref:`sec_softmax` sur Fashion-MNIST stocke dix normales $\mathbf{w}_1, \ldots, \mathbf{w}_{10}$ et dix biais. Comme elle prédit la classe ayant le score le plus élevé, la frontière de décision séparant les classes $i$ et $j$ est l'hyperplan $(\mathbf{w}_i - \mathbf{w}_j)\cdot\mathbf{x} + (b_i - b_j) = 0$ le long duquel leurs deux scores sont à égalité.

<!--en:f52205a0-->
Pour le voir concrètement, reprenons la matrice fil rouge du chapitre $\mathbf{A} = \left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$ et l'entrée $\mathbf{x} = (2, -1)$. La première ligne donne $1\cdot 2 + 2\cdot(-1) = 0$, ce qui signifie que $\mathbf{x}$ appartient directement à l'hyperplan passant par l'origine de normale $(1, 2)$. La seconde ligne donne $-2 - 3 = -5$, plaçant $\mathbf{x}$ du côté négatif de l'hyperplan de normale $(-1, 3)$, à la distance algébrique $-5/\sqrt{10} \approx -1.58$. Empiler ces deux résultats fournit $\mathbf{A}\mathbf{x} = (0, -5)$.

<!--en:18123cee-->
Lire $\mathbf{A}\mathbf{x}$ ligne par ligne révèle ainsi qu'une couche linéaire est un empilement de tests par hyperplans, mais laisse deux questions essentielles en suspens : quelles entrées la transformation écrase-t-elle sur zéro, et à quelle condition son action peut-elle être inversée ? Relire ce même produit colonne par colonne répond à ces deux questions dans la :numref:`sec_mdl-linear-maps`.

<!--en:30ac03ff-->
## Résumé

<!--en:95f216a3-->
Le produit scalaire étend les longueurs, les angles et les projections du plan à n'importe quelle dimension au moyen des mêmes formules exactes. Projeter sur une droite ou sur un sous-espace fournit l'unique point le plus proche, caractérisé par un résidu orthogonal à l'espace cible ; de ce seul fait géométrique découlent l'inégalité de Cauchy–Schwarz (qui rend les angles bien définis en grande dimension) ainsi que les équations normales des moindres carrés. Le procédé de Gram–Schmidt convertit toute famille génératrice en une base orthonormée, fournissant le facteur $\mathbf{Q}$ de la factorisation QR. Si des directions aléatoires de $\mathbb{R}^d$ sont presque orthogonales, avec des cosinus typiques d'ordre $1/\sqrt{d}$, les jeux de données d'images réelles sont en revanche loin d'être isotropes, si bien qu'un cosinus observé n'a de sens que rapporté aux paires non apparentées issues de la même loi. Enfin, le classifieur de la moyenne la plus proche définit un unique hyperplan médiateur entre les moyennes de deux classes : il atteint environ $92\%$ d'exactitude entre t-shirts et pantalons, mais redescend à $72\%$–$79\%$ sur des paires visuellement proches où la dispersion des classes le long de la normale à la frontière devient déterminante.

<!--en:2294243a-->
## Exercices

<!--en:2f3f25a5-->
1. [code] **Cosinus entre vecteurs aléatoires.**
    1. Tirez $1{,}000$ paires de vecteurs unitaires aléatoires indépendants en dimension $d = 10{,}000$ en normalisant des vecteurs gaussiens centrés réduits, et calculez le cosinus de chaque paire. Comparez l'écart-type empirique à la prédiction $1/\sqrt{d} = 0.01$ fournie par la proposition de quasi-orthogonalité, et relevez la plus grande valeur de $|\cos\theta|$ observée.
    1. Un système de recherche compare une requête à $n$ clés et renvoie la clé présentant le plus grand cosinus. Modélisez la requête et les clés par des vecteurs unitaires aléatoires indépendants en dimension $d = 256$. Calculez le maximum des $n$ cosinus pour $n = 10$, $10^3$ et $10^5$, puis comparez-le à $\sqrt{2\ln n / d}$, l'estimation au premier ordre du maximum de $n$ variables gaussiennes indépendantes de variance $1/d$. Quel niveau de cosinus une clé sans aucun lien atteint-elle en tête de classement parmi $10^5$ clés ? Comment un seuil destiné à déclarer deux plongements apparentés doit-il dépendre de $n$ et de $d$ ?
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-random-cosines`

<!--en:ea01aada-->
1. **Moyenne la plus proche et invariances.** La règle de la moyenne la plus proche affecte $\mathbf{x}$ à la classe $1$ lorsque $\mathbf{w}\cdot\mathbf{x} + b > 0$, où $\mathbf{w} = \bar{\mathbf{x}}_1 - \bar{\mathbf{x}}_0$ et $b = -\mathbf{w}\cdot\tfrac12(\bar{\mathbf{x}}_0 + \bar{\mathbf{x}}_1)$.
    1. Supposez que chaque image d'entraînement et de test subisse la même transformation $\mathbf{x} \mapsto c\mathbf{Q}\mathbf{x} + \mathbf{z}$, où $c > 0$, $\mathbf{Q}$ est carrée et vérifie $\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}$, et $\mathbf{z}$ est un vecteur fixe, puis que vous recalculiez les moyennes de classe ainsi que $b$. Montrez qu'aucune prédiction ne change, et reliez ce résultat à la mise à l'échelle $\mathbf{w} \to c\mathbf{w}$, $b \to c^2 b$ discutée dans le texte.
    1. Standardiser chaque pixel à une variance unité remplace $\mathbf{x}$ par $\mathbf{D}\mathbf{x}$ pour une matrice diagonale $\mathbf{D}$ à coefficients strictement positifs. Construisez dans $\mathbb{R}^2$ deux moyennes de classe et un point de test dont la classe prédite bascule sous l'effet d'une telle matrice $\mathbf{D}$.
    1. En présence de $q$ classes sous la règle de la moyenne la plus proche, montrez que la région attribuée à la classe $i$ est l'intersection des $q - 1$ demi-espaces $(\bar{\mathbf{x}}_i - \bar{\mathbf{x}}_j)\cdot\mathbf{x} + b_{ij} > 0$ pour $j \neq i$, et explicitez $b_{ij}$. Comparez cette géométrie aux frontières deux à deux $(\mathbf{w}_i - \mathbf{w}_j)\cdot\mathbf{x} + (b_i - b_j) = 0$ d'une couche softmax : quel choix de poids et de biais permet à une couche softmax de reproduire exactement le classifieur de la moyenne la plus proche ?
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-nearest-centroid`

<!--en:21bae1e5-->
1. **Projecteurs orthogonaux et obliques.**
    1. Soit $\mathbf{P}$ une matrice vérifiant $\mathbf{P}^2 = \mathbf{P}$ et $\mathbf{P}^\top = \mathbf{P}$. Montrez que, pour tout $\mathbf{x}$, $\mathbf{P}\mathbf{x}$ appartient à l'espace des colonnes de $\mathbf{P}$ et que $\mathbf{x} - \mathbf{P}\mathbf{x}$ lui est orthogonal. Déduisez-en par le théorème de Pythagore que $\mathbf{P}\mathbf{x}$ est le point le plus proche dans l'espace des colonnes, sans faire appel à une base orthonormée.
    1. La matrice $\mathbf{P}_{\mathrm{o}} = \left(\begin{smallmatrix}1&1\\0&0\end{smallmatrix}\right)$ vérifie $\mathbf{P}_{\mathrm{o}}^2 = \mathbf{P}_{\mathrm{o}}$ mais n'est pas symétrique. Pour $\mathbf{x} = (1, 1)$, calculez $\mathbf{P}_{\mathrm{o}}\mathbf{x}$ ainsi que la projection orthogonale de $\mathbf{x}$ sur le même espace des colonnes (le premier axe de coordonnées), accompagnés de leur distance respective à $\mathbf{x}$. Parallèlement à quelle direction $\mathbf{P}_{\mathrm{o}}$ projette-t-elle les points ?
    1. Montrez que toute matrice $\mathbf{P}$ vérifiant $\mathbf{P}^2 = \mathbf{P}$ décompose chaque vecteur $\mathbf{x}$ en $\mathbf{P}\mathbf{x} + (\mathbf{x} - \mathbf{P}\mathbf{x})$, le premier terme appartenant à l'espace des colonnes de $\mathbf{P}$ et le second à son noyau $\{\mathbf{z} : \mathbf{P}\mathbf{z} = \mathbf{0}\}$. Montrez que ces deux sous-espaces sont orthogonaux si et seulement si $\mathbf{P}^\top = \mathbf{P}$.
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-projectors`

<!--en:eef7d563-->
1. [code] **Incliner la frontière.** ● La normale formée par la différence des moyennes $\boldsymbol{\Delta} = \bar{\mathbf{x}}_1 - \bar{\mathbf{x}}_0$ ignore la façon dont les images de chaque classe se dispersent autour de leur moyenne. Notez $\mathbf{C}$ la moyenne des deux matrices de covariance intra-classe sur le jeu d'entraînement. Le discriminant linéaire de Fisher :cite:`Fisher.1936` sélectionne la normale $\mathbf{w}$ qui maximise

   $$
   J(\mathbf{w}) = \frac{(\mathbf{w}\cdot\boldsymbol{\Delta})^2}{\mathbf{w}^\top\mathbf{C}\mathbf{w}},
   $$

   soit le carré de l'écart entre les moyennes de classe projetées divisé par la variance intra-classe des projections. Lorsque $\mathbf{C}$ est définie positive ($\mathbf{v}^\top\mathbf{C}\mathbf{v} > 0$ pour tout $\mathbf{v} \neq \mathbf{0}$), son inverse $\mathbf{C}^{-1}$ existe et le maximiseur vérifie $\mathbf{w} \propto \mathbf{C}^{-1}\boldsymbol{\Delta}$. (Cet exercice fait appel à l'inverse matricielle de la :numref:`subsec_mdl-inverses`, à la définie positivité de la :numref:`subsec_mdl-psd` et au nombre de conditionnement de la :numref:`subsec_mdl-condition-number`.)
    1. Montrez que $J(c\mathbf{w}) = J(\mathbf{w})$ pour tout $c \neq 0$. Lorsque $\mathbf{C} = s^2\mathbf{I}$, appliquez l'inégalité de Cauchy–Schwarz pour montrer que $\boldsymbol{\Delta}$ maximise $J$.
    1. À partir des tableaux `X0` et `X1` des t-shirts et des pantalons du texte, calculez $\mathbf{C}$ et posez $\bar s^2 = \operatorname{tr}(\mathbf{C})/784$, la variance moyenne par pixel. Sur ces images, $\mathbf{C}$ présente un nombre de conditionnement de l'ordre de $10^9$ car certains pixels du bord restent presque constants. Pour $\gamma \in \{10^{-4}, 10^{-2}, 1, 10^{2}, 10^{4}\}$, formez la normale régularisée $\mathbf{w}_\gamma = (\mathbf{C} + \gamma\bar s^2\mathbf{I})^{-1}\boldsymbol{\Delta}$, placez la frontière au milieu des deux moyennes et évaluez l'exactitude en entraînement comme en test. Mettez ensuite de côté $1{,}000$ images d'entraînement par classe, recalculez $\mathbf{C}$ et les moyennes de classe sur les images restantes, sélectionnez $\gamma$ selon l'exactitude de validation sur l'ensemble mis de côté, puis tracez à nouveau l'histogramme des distances algébriques obtenu avec ce vecteur $\mathbf{w}_\gamma$.
    1. Pourquoi $\mathbf{w}_\gamma$ s'aligne-t-il sur $\boldsymbol{\Delta}$ lorsque $\gamma \to \infty$ ? Pourquoi mettre le terme de régularisation à l'échelle par $\bar s^2$ plutôt que d'ajouter un multiple fixe de $\mathbf{I}$ ?
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-fisher-direction`

<!--en:a770551a-->
1. [code] **Gram–Schmidt en virgule flottante.** ● Le procédé de Gram–Schmidt peut être exécuté selon deux ordres algébriquement équivalents. L'algorithme de Gram–Schmidt classique (CGS) calcule $\mathbf{q}_j$ en normalisant $\mathbf{a}_j - \sum_{i<j}(\mathbf{q}_i\cdot\mathbf{a}_j)\,\mathbf{q}_i$, comme dans l'exemple à deux vecteurs du cours. L'algorithme de Gram–Schmidt modifié (MGS) initialise $\mathbf{v} = \mathbf{a}_j$, met à jour séquentiellement $\mathbf{v} \leftarrow \mathbf{v} - (\mathbf{q}_i\cdot\mathbf{v})\,\mathbf{q}_i$ pour $i = 1, \ldots, j-1$, puis normalise $\mathbf{v}$.
    1. Montrez que CGS et MGS produisent des vecteurs identiques en arithmétique exacte.
    1. Implémentez les deux algorithmes et exécutez-les sur les matrices de Hilbert $\mathbf{H}_n$ de coefficients $1/(i + j - 1)$ pour $n = 4, 6, 8, 10, 12$, dont les colonnes sont presque linéairement liées. Tracez la norme de Frobenius $\|\mathbf{Q}^\top\mathbf{Q} - \mathbf{I}\|_F$ en fonction de $n$ pour CGS, MGS et `np.linalg.qr`. Pour chaque méthode, à partir de quel $n$ la matrice $\mathbf{P} = \mathbf{Q}\mathbf{Q}^\top$ cesse-t-elle d'agir comme un projecteur au sens de $\|\mathbf{P}^2 - \mathbf{P}\|_F$ ?
    1. Appliquez deux fois l'étape de soustraction de CGS à chaque colonne, en exécutant la seconde passe sur le vecteur issu de la première. À quel point les colonnes obtenues sont-elles proches de l'orthonormalité par rapport à une seule passe de CGS et par rapport à MGS ? Expliquez ce gain en comparant la taille des composantes selon $\mathbf{q}_1, \ldots, \mathbf{q}_{j-1}$ à l'entrée de la première passe et à l'entrée de la seconde.
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-gram-schmidt`

<!--en:582ab067-->
1. [extended] **Empilement de directions presque orthogonales.** ●● Bien que $\mathbb{R}^d$ ne puisse accueillir qu'au plus $d$ directions mutuellement orthogonales, on peut y loger un nombre bien supérieur de directions dont les cosinus mutuels restent petits. :citet:`Elhage.Hume.Olsson.ea.2022` s'appuient sur cette géométrie pour expliquer comment une couche de largeur $d$ parvient à représenter plus de $d$ caractéristiques en *superposition* sous forme de directions quasi orthogonales. Leurs caractéristiques sont *parcimonieuses* : chacune ne s'active que sur une faible fraction des entrées, de sorte que seules quelques-unes doivent être lues simultanément. Soient $\mathbf{u}_1, \ldots, \mathbf{u}_n$ des vecteurs unitaires de $\mathbb{R}^d$, empilés en lignes d'une matrice $\mathbf{U} \in \mathbb{R}^{n \times d}$, et notez $\mu = \max_{i \neq j}|\mathbf{u}_i\cdot\mathbf{u}_j|$ leur pire interférence mutuelle.
    1. Développez $\sum_{i,j}(\mathbf{u}_i\cdot\mathbf{u}_j)^2$ en coordonnées et montrez que cette somme est égale à $\sum_{k,l}\bigl(\sum_i u_{ik}u_{il}\bigr)^2$, soit la somme des carrés des coefficients de la matrice $\mathbf{U}^\top\mathbf{U}$ de taille $d \times d$. Minorez cette somme à l'aide de ses $d$ termes diagonaux et de l'inégalité de Cauchy–Schwarz sous la forme $\sum_{k=1}^d a_k^2 \ge \bigl(\sum_k a_k\bigr)^2/d$, en remarquant que $\sum_k (\mathbf{U}^\top\mathbf{U})_{kk} = n$. Majorez par ailleurs la somme initiale par $n + n(n-1)\mu^2$ afin d'établir la *borne de Welch* :cite:`Welch.1974` :

       $$
       \mu^2 \ge \frac{n - d}{d\,(n - 1)}.
       $$

       Évaluez cette borne pour $d = 32$ lorsque $n = 64$ et lorsque $n = 512$.
    1. Une borne de l'union sur toutes les paires montre que des directions aléatoires indépendantes maintiennent $\mu \le \varepsilon$ jusqu'à un nombre $n$ de l'ordre de $e^{d\varepsilon^2/4}$ (:numref:`sec_mdl-concentration-generalization`). Pour $d = 32$ et $n \in \{64, 128, 256, 512\}$, calculez $\mu$ sur des vecteurs unitaires aléatoires et comparez-le à la borne de Welch.
    1. Réduisez directement $\mu$ par optimisation : minimisez $\sum_{i \neq j}(\mathbf{u}_i\cdot\mathbf{u}_j)^{p}$ pour un exposant pair tel que $p = 10$ par descente de gradient sur $\mathbf{U}$, en renormalisant chaque ligne après chaque pas. Pour $d \in \{16, 32, 48, 64\}$ et $n \in \{d, 2d, 4d, 8d, 16d\}$, tracez $\mu$ en fonction de $n$ pour les vecteurs aléatoires, les vecteurs optimisés et la borne de Welch.
    1. À partir de ces courbes, estimez pour chaque $d$ le plus grand $n$ pour lequel les directions optimisées maintiennent $\mu \le 0.2$. Comment cette capacité croît-elle avec $d$ par rapport au régime aléatoire en $e^{d\varepsilon^2/4}$ ? En quoi vos conclusions changeraient-elles si certaines caractéristiques étaient plus importantes que d'autres, ou si de nombreuses caractéristiques s'activaient simultanément ?
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-packing-directions`

<!--en:95b92a21-->
[Discussions](https://d2l.discourse.group/t/410)

<!--en:c42dea04-->
[Discussions](https://d2l.discourse.group/t/1084)

<!--en:b4721c01-->
[Discussions](https://d2l.discourse.group/t/1085)

<!--en:b4721c01-2-->
[Discussions](https://d2l.discourse.group/t/1085)

<!--en:15467fc6-->
Vecteurs, angles et projections<br>**produits scalaires · ombres orthogonales · Cauchy–Schwarz · sous-espaces et QR · cosinus en grande dimension · hyperplans**

<!--en:a9c1ec6a-->
::: {.slide title="Un seul produit scalaire classe 92 % des images de test"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:47056570-->
- **Trois opérations géométriques en apprentissage automatique :** les modèles *comparent* des représentations (similarité), *ajustent* des cibles (projection des moindres carrés) et *séparent* des classes (frontières par hyperplans).

<!--en:fa0bc20e-->
- **Un test concret dans $\mathbb{R}^{784}$ :** chaque image Fashion-MNIST de taille $28 \times 28$ est un point d'un espace de dimension $784$ qu'aucun dessin ne peut représenter.

<!--en:415ac22a-->
- **Le classifieur le plus simple :** calculer la moyenne de tous les t-shirts et de tous les pantalons d'entraînement, puis affecter chaque image de test à la moyenne la plus proche ; cette règle se réduit à un unique produit scalaire et atteint **$92\%$ d'exactitude en test**.

<!--en:cd796efe-->
::: {.slide title="Les vecteurs vus comme points et comme déplacements"}

<!--en:bbf06bea-->
[Géométrie vectorielle]{.kicker}

<!--en:4b544592-->
- **Point de vue ponctuel :** un vecteur $\mathbf{v} = (3, 2)$ désigne une position fixe repérée par rapport à l'origine $\mathbf{0}$, transformant un jeu de données de $n$ exemples en un nuage de $n$ points dans $\mathbb{R}^d$.

<!--en:c0b51f40-->
- **Point de vue directionnel :** ce même vecteur représente un déplacement ($3$ pas à droite, $2$ pas vers le haut) pouvant partir de n'importe quel point ; toutes les flèches parallèles de même longueur représentent le même vecteur.

<!--en:ec195854-->
- **Le moteur du produit scalaire :** toute grandeur géométrique dans $\mathbb{R}^d$ découle d'une unique opération symétrique ($|\mathbf{u}| = \sqrt{\mathbf{u}\cdot\mathbf{u}}$) :
  $$\mathbf{u}^\top\mathbf{v} = \mathbf{u}\cdot\mathbf{v} = \sum_{i=1}^d u_i v_i$$

<!--en:6a5e329f-->
::: {.slide title="Addition bout à bout et déplacement relatif"}

<!--en:bbf06bea-2-->
[Géométrie vectorielle]{.kicker}

<!--en:721efa3d-->
- **Addition vectorielle ($\mathbf{u} + \mathbf{v}$) :** en termes de déplacements, additionner deux vecteurs consiste à parcourir la flèche $\mathbf{u}$, puis la flèche $\mathbf{v}$ à partir de son extrémité.

<!--en:8ee882f2-->
- **Soustraction vectorielle ($\mathbf{u} - \mathbf{v}$) :** puisque $\mathbf{u} = \mathbf{v} + (\mathbf{u} - \mathbf{v})$, la différence $\mathbf{u} - \mathbf{v}$ est exactement la flèche de déplacement qui mène du point $\mathbf{v}$ au point $\mathbf{u}$.

<!--en:be628cf2-->
- **Distance euclidienne :** la distance entre deux points de données $\mathbf{u}, \mathbf{v} \in \mathbb{R}^d$ est simplement la norme de leur flèche différence, $\|\mathbf{u} - \mathbf{v}\| = \sqrt{(\mathbf{u} - \mathbf{v})\cdot(\mathbf{u} - \mathbf{v})}$.

<!--en:99d89c25-->
::: {.slide title="Projection sur une droite : le multiple le plus proche"}

<!--en:0b4c6a7e-->
[Projection orthogonale]{.kicker}

<!--en:51eb74eb-->
- **Problème d'ajustement 1D :** étant donné $\mathbf{v} = (1, 3)$ et une direction $\mathbf{w} = (2, 1)$, quel multiple scalaire $t\mathbf{w}$ est le plus proche de $\mathbf{v}$ ?

<!--en:7481d346-->
- **Courbe d'erreur quadratique :** développer le carré de l'erreur donne une parabole convexe en $t$ :
  $$q(t) = \|\mathbf{v} - t\mathbf{w}\|^2 = \|\mathbf{w}\|^2 t^2 - 2(\mathbf{v}\cdot\mathbf{w})t + \|\mathbf{v}\|^2$$

<!--en:eb149cb2-->
- **Minimum unique ($q'(t^\star) = 0$) :** poser $2\|\mathbf{w}\|^2 t - 2(\mathbf{v}\cdot\mathbf{w}) = 0$ donne $t^\star = (\mathbf{v}\cdot\mathbf{w})/(\mathbf{w}\cdot\mathbf{w})$. Pour ce couple, $t^\star = 5/5 = 1$, d'où l'ombre $(2, 1)$ et le résidu $\mathbf{r} = (-1, 2)$.

<!--en:aa1da602-->
::: {.slide title="Orthogonalité et théorème de Pythagore en toute dimension"}

<!--en:0b4c6a7e-2-->
[Projection orthogonale]{.kicker}

<!--en:32adf452-->
- **Formule de projection orthogonale :** le multiple de $\mathbf{w} \neq \mathbf{0}$ le plus proche de $\mathbf{v}$ est $\operatorname{proj}_{\mathbf{w}}\mathbf{v} = \frac{\mathbf{v}\cdot\mathbf{w}}{\mathbf{w}\cdot\mathbf{w}}\mathbf{w}$, laissant un résidu $\mathbf{r} = \mathbf{v} - \operatorname{proj}_{\mathbf{w}}\mathbf{v} \perp \mathbf{w}$.

<!--en:75c44c55-->
- **Théorème de Pythagore ($\mathbf{a}\cdot\mathbf{b} = 0$) :** les termes croisés s'annulent, de sorte que $\|\mathbf{v}\|^2 = \|\operatorname{proj}_{\mathbf{w}}\mathbf{v}\|^2 + \|\mathbf{r}\|^2$ ($10 = 5 + 5$).

<!--en:dd179828-->
- **Longueur algébrique de l'ombre :** multiplier $t^\star$ par $\|\mathbf{w}\|$ donne $(\mathbf{v}\cdot\mathbf{w})/\|\mathbf{w}\|$.

<!--en:e74383dd-->
::: {.slide title="L'inégalité de Cauchy–Schwarz issue d'un triangle rectangle"}

<!--en:3dda3eba-->
[Angles en grande dimension]{.kicker}

<!--en:735768a9-->
- **Inégalité de Cauchy–Schwarz :** pour tous $\mathbf{v}, \mathbf{w} \in \mathbb{R}^d$, $|\mathbf{v}\cdot\mathbf{w}| \le \|\mathbf{v}\|\,\|\mathbf{w}\|$, avec égalité ssi $\mathbf{v}$ et $\mathbf{w}$ sont colinéaires.

<!--en:c9875454-->
- **Démonstration en une ligne :** minorer $\|\mathbf{r}\|^2 \ge 0$ par zéro dans Pythagore donne $\|\mathbf{v}\|^2 \ge \|\operatorname{proj}_{\mathbf{w}}\mathbf{v}\|^2 = (\mathbf{v}\cdot\mathbf{w})^2/\|\mathbf{w}\|^2$.

<!--en:56b84b5e-->
- **Inégalité triangulaire :** majorer $2\mathbf{v}\cdot\mathbf{w} \le 2\|\mathbf{v}\|\|\mathbf{w}\|$ établit $\|\mathbf{v} + \mathbf{w}\| \le \|\mathbf{v}\| + \|\mathbf{w}\|$.

<!--en:0ad26fec-->
::: {.slide title="Définir les angles et se prémunir contre les erreurs d'arrondi"}

<!--en:3dda3eba-2-->
[Angles en grande dimension]{.kicker}

<!--en:b9cf4381-->
- **Angle en grande dimension :** Cauchy–Schwarz maintient le cosinus dans $[-1, 1]$, définissant $\theta = \arccos\!\left(\frac{\mathbf{v}\cdot\mathbf{w}}{\|\mathbf{v}\|\|\mathbf{w}\|}\right) \in [0, \pi]$.

<!--en:468639e4-->
- **Garde-fou en virgule flottante :** des vecteurs colinéaires peuvent s'arrondir à $1 + 2.2\times 10^{-16}$ ; toujours encadrer le quotient par `np.clip(cos, -1, 1)`.

<!--en:964e9d13-->
::: {.slide title="Espace engendré, indépendance linéaire, base et dimension"}

<!--en:7ad73785-->
[Sous-espaces]{.kicker}

<!--en:9fdf5347-->
- **Espace engendré et sous-espaces :** l'ensemble des combinaisons linéaires $\operatorname{span}(\mathbf{v}_1, \ldots, \mathbf{v}_k) = \{\sum_{i=1}^k a_i \mathbf{v}_i\}$ est stable par addition et multiplication scalaire, formant un *sous-espace* passant par l'origine $\mathbf{0}$.

<!--en:0d82d0cf-->
- **Indépendance linéaire :** des vecteurs $\mathbf{v}_1, \ldots, \mathbf{v}_k$ sont indépendants lorsqu'aucun n'est redondant : l'unique combinaison vérifiant $\sum_i a_i \mathbf{v}_i = \mathbf{0}$ est $a_1 = \cdots = a_k = 0$.

<!--en:72814f4c-->
- **Base et unicité des coordonnées :** une base d'un sous-espace $S$ est une famille génératrice libre ; son nombre de vecteurs est la *dimension* $\dim S$, et tout $\mathbf{x} \in S$ admet d'uniques coordonnées $(a_1, \ldots, a_k)$.

<!--en:6a09de9d-->
::: {.slide title="Ajuster une droite revient à projeter sur un plan"}

<!--en:9d5ad7d6-->
[Moindres carrés]{.kicker}

<!--en:acc27e82-->
- **Sous-espace candidat dans $\mathbb{R}^3$ :** ajuster $C + Dt$ à $\mathbf{y} = (6, 0, 0)$ aux instants $\mathbf{t} = (0, 1, 2)$ revient à chercher le vecteur $C\mathbf{1} + D\mathbf{t}$ le plus proche dans le plan 2D $S = \operatorname{span}(\mathbf{1}, \mathbf{t})$.

<!--en:a3266051-->
- **Équations d'orthogonalité :** le résidu $\mathbf{r} = \mathbf{y} - C\mathbf{1} - D\mathbf{t}$ doit être perpendiculaire à tout le plan $S$, donc aux deux vecteurs de base ($\mathbf{1}\cdot\mathbf{r} = 6 - 3C - 3D = 0$ et $\mathbf{t}\cdot\mathbf{r} = -3C - 5D = 0$) :
  $$3C + 3D = 6 \implies C = 5, \; D = -3$$

<!--en:331334c2-->
- **Solution et décomposition de l'erreur :** la meilleure droite $5 - 3t$ prédit le vecteur $(5, 2, -1)$ et laisse le résidu $\mathbf{r} = (1, -2, 1)$ avec $\|\mathbf{y}\|^2 = 36 = 30 + 6$.

<!--en:a60abbaa-->
::: {.slide title="Matrice de projection sur un sous-espace P = QQᵀ"}

<!--en:9d5ad7d6-2-->
[Moindres carrés]{.kicker}

<!--en:37ced6b3-->
- **Matrice de base orthonormée $\mathbf{Q} \in \mathbb{R}^{n \times k}$ :** les colonnes $\mathbf{q}_1, \ldots, \mathbf{q}_k$ engendrent $S$ avec $\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}_k$.

<!--en:642e838f-->
- **Unique point le plus proche :** $\mathbf{P} = \mathbf{Q}\mathbf{Q}^\top$ projette sur $S$ avec $\mathbf{x} - \mathbf{P}\mathbf{x} \perp S$, minimisant $\|\mathbf{x} - \mathbf{s}\|^2 = \|\mathbf{x} - \mathbf{P}\mathbf{x}\|^2 + \|\mathbf{P}\mathbf{x} - \mathbf{s}\|^2$.

<!--en:cac1d6b3-->
- **Algèbre des projecteurs :** idempotente ($\mathbf{P}^2 = \mathbf{P}$) et symétrique ($\mathbf{P}^\top = \mathbf{P}$).

<!--en:e0ac8e4d-->
::: {.slide title="Équations normales face à la projection en base orthonormée"}

<!--en:9d5ad7d6-3-->
[Moindres carrés]{.kicker}

<!--en:7568ce8f-->
- **Équations normales :** $\mathbf{A}^\top(\mathbf{y} - \mathbf{A}\hat{\mathbf{x}}) = \mathbf{0} \implies \mathbf{A}^\top\mathbf{A}\hat{\mathbf{x}} = \mathbf{A}^\top\mathbf{y}$.

<!--en:8bc4ca03-->
- **Pourquoi les solveurs préfèrent QR :** former $\mathbf{A}^\top\mathbf{A}$ élève $\kappa(\mathbf{A})$ au carré, tandis que $\mathbf{A} = \mathbf{Q}\mathbf{R}$ préserve le conditionnement.

<!--en:ff4ca9b1-->
::: {.slide title="Procédé de Gram–Schmidt et factorisation QR"}

<!--en:3c63ed48-->
[Orthonormalisation]{.kicker}

<!--en:7a6282f0-->
- **Projections séquentielles :** retrancher les projections sur $\mathbf{q}_1, \ldots, \mathbf{q}_{j-1}$ puis normaliser : $\mathbf{v}_j = \mathbf{a}_j - \sum_{i<j}(\mathbf{q}_i\cdot\mathbf{a}_j)\mathbf{q}_i$, $\mathbf{q}_j = \mathbf{v}_j/\|\mathbf{v}_j\|$.

<!--en:daa4d4fb-->
- **Exemple $2 \times 2$ :** $\mathbf{a}_1 = (3, 4) \implies \mathbf{q}_1 = (0.6, 0.8)$ ; $\mathbf{a}_2 = (1, 0) \implies \mathbf{v}_2 = (0.64, -0.48) \implies \mathbf{q}_2 = (0.8, -0.6)$.

<!--en:6da00f6f-->
- **Factorisation triangulaire supérieure $\mathbf{A} = \mathbf{Q}\mathbf{R}$ :** relire les étapes à l'envers donne $r_{ij} = \mathbf{q}_i\cdot\mathbf{a}_j$ ($i \le j$).

<!--en:286e457d-->
::: {.slide title="Gram–Schmidt à la main face à la factorisation QR de Householder"}

<!--en:3c63ed48-2-->
[Orthonormalisation]{.kicker}

<!--en:7b10f373-->
Comparer l'orthogonalisation de Gram–Schmidt en deux étapes à `np.linalg.qr` confirme que les deux construisent la même base orthonormée aux inversions de signe des colonnes près :

<!--en:b997392c-->
**Réflexions en virgule flottante :** les bibliothèques numériques calculent $\mathbf{A} = \mathbf{Q}\mathbf{R}$ par réflexions de Householder plutôt que par les soustractions classiques de Gram–Schmidt, préservant ainsi l'orthogonalité à la précision machine même lorsque les colonnes sont presque colinéaires.

<!--en:dad93edf-->
::: {.slide title="Similarité cosinus en grande dimension"}

<!--en:2c8c006e-->
[Géométrie en grande dimension]{.kicker}

<!--en:fcad341a-->
- **Mesure directionnelle invariante d'échelle :** la similarité cosinus $\cos\theta = (\mathbf{v}\cdot\mathbf{w})/(\|\mathbf{v}\|\|\mathbf{w}\|) \in [-1, 1]$ mesure le pur alignement des directions.

<!--en:58e0fc94-->
- **Invariance à la luminosité :** assombrir une image à $10\%$ modifie la distance euclidienne mais laisse $\cos\theta = 1$.

<!--en:bbc6f58c-->
- **Recherche documentaire face à l'attention :** l'apprentissage contrastif (SimCLR, CLIP) normalise les vecteurs, tandis que l'attention utilise $\mathbf{q}\cdot\mathbf{k}/\sqrt{d}$.

<!--en:f448c7b3-->
::: {.slide title="Des directions aléatoires de ℝᵈ sont presque orthogonales"}

<!--en:b61e1bca-->
[Concentration de la mesure]{.kicker}

<!--en:4ad33aaa-->
- **Référence isotrope :** fixons un vecteur unitaire $\mathbf{u} \in \mathbb{R}^d$ et tirons $\mathbf{v}$ uniformément sur la sphère unité. Par invariance par rotation, prenons $\mathbf{u} = \mathbf{e}_1$, d'où $\cos\theta = v_1$.

<!--en:6c0b2989-->
- **Moyenne et variance :** la symétrie de signe donne $\mathbb{E}[\cos\theta] = \mathbb{E}[v_1] = 0$, et la symétrie des coordonnées dans $\sum_{i=1}^d v_i^2 = 1$ impose $d\,\mathbb{E}[v_1^2] = 1$ :
  $$\operatorname{Var}(\cos\theta) = \mathbb{E}[v_1^2] = \frac{1}{d}$$

<!--en:f6f01709-->
- **Pic de concentration :** les cosinus aléatoires typiques varient en $1/\sqrt{d}$ ($\approx 0.036$ dans $\mathbb{R}^{784}$), se resserrant en un pic étroit autour de $0$ ($90^\circ$).

<!--en:da8845d5-->
::: {.slide title="Simuler les cosinus aléatoires face aux cosinus d'images réelles"}

<!--en:b61e1bca-2-->
[Concentration de la mesure]{.kicker}

<!--en:9e0232b9-->
Normaliser des vecteurs gaussiens centrés réduits confirme la dispersion en $1/\sqrt{784} \approx 0.036$, tandis que les vraies images de test de Fashion-MNIST se comportent tout autrement :

<!--en:0b9f0e27-->
::: {.slide title="Simuler les cosinus aléatoires face aux cosinus d'images réelles (suite)"}

<!--en:b61e1bca-3-->
[Concentration de la mesure]{.kicker}

<!--en:afc91a62-->
::: {.slide title="Pourquoi les données réelles s'écartent de la référence isotrope"}

<!--en:dd90cc28-->
[Géométrie des données]{.kicker}

<!--en:e90f7b36-->
- **Décalage lié à l'orthant positif ($\approx 0.60 \pm 0.18$) :** les pixels bruts dans $[0, 1]^{784}$ résident dans l'orthant positif où les produits scalaires ne sont jamais strictement négatifs.

<!--en:ec842e69-->
- **Faible dimension effective après centrage ($\approx 0.00 \pm 0.34$) :** soustraire l'image moyenne recentre les cosinus en $0$, mais la dispersion de $0.34$ correspond à $d_{\text{eff}} = 1/0.34^2 \approx 8.6$ dimensions.

<!--en:d4d1d8aa-->
- **Règle d'étalonnage en recherche de voisins :** toujours rapporter un cosinus à la distribution de paires aléatoires issues de la *même* loi de données.

<!--en:7afc305b-->
::: {.slide title="Pourquoi l'attention par produit scalaire divise par √d"}

<!--en:ab6d2e14-->
[Géométrie du transformeur]{.kicker}

<!--en:eab1533c-->
- **Croissance de la variance ($\operatorname{Var}(\mathbf{q}\cdot\mathbf{k}) = d$) :** pour des coordonnées indépendantes de variance unité, $d$ produits non corrélés $q_i k_i$ s'additionnent pour donner un écart-type $\sqrt{d}$.

<!--en:1120da0b-->
- **Éviter la saturation du softmax :** en $d = 64$, les scores bruts ont $\sigma = 8$, poussant un écart de $1\sigma$ vers $(0.9997, 0.0003)$ ; diviser par $\sqrt{d} = 8$ rétablit $(0.73, 0.27)$.

<!--en:6e319573-->
- **Seuil de détection parmi $n$ clés :** le cosinus parasite maximal parmi $n$ clés aléatoires varie en $\sqrt{2\ln n / d}$.

<!--en:eb0e7757-->
::: {.slide title="Hyperplans et distance algébrique à la frontière"}

<!--en:a376ac07-->
[Frontières de décision linéaires]{.kicker}

<!--en:2e7febb2-->
- **Équation d'un hyperplan :** dans $\mathbb{R}^d$, $\{\mathbf{x} : \mathbf{w}\cdot\mathbf{x} + b = 0\}$ de normale $\mathbf{w} \neq \mathbf{0}$ et de biais $b$ est une feuille plate de dimension $(d-1)$ partageant l'espace en deux demi-espaces ($\gtrless 0$).

<!--en:c2267dda-->
- **Formule de la distance algébrique :** choisir un point $\mathbf{x}_0$ sur l'hyperplan ($\mathbf{w}\cdot\mathbf{x}_0 = -b$) et projeter $\mathbf{x} - \mathbf{x}_0$ sur $\mathbf{w}$ donne :
  $$\text{dist}(\mathbf{x}) = \frac{\mathbf{w}\cdot(\mathbf{x} - \mathbf{x}_0)}{\|\mathbf{w}\|} = \frac{\mathbf{w}\cdot\mathbf{x} + b}{\|\mathbf{w}\|}$$

<!--en:09a59ef3-->
- **Marge géométrique :** pour une étiquette $y \in \{-1, +1\}$, la marge $y(\mathbf{w}\cdot\mathbf{x} + b)/\|\mathbf{w}\|$ est strictement positive lorsque le point est bien classé et invariante d'échelle sous $(\mathbf{w}, b) \mapsto (c\mathbf{w}, cb)$.

<!--en:82739b85-->
::: {.slide title="Le classifieur de la moyenne la plus proche se réduit à un hyperplan"}

<!--en:61e48d66-->
[Classifieurs linéaires]{.kicker}

<!--en:8dbf045f-->
- **Simplification du terme quadratique :** dans $\|\mathbf{x} - \bar{\mathbf{x}}_1\|^2 < \|\mathbf{x} - \bar{\mathbf{x}}_0\|^2$, le terme $\|\mathbf{x}\|^2$ s'élimine des deux côtés.

<!--en:5eb1a43a-->
- **Hyperplan médiateur :** la normale $\mathbf{w} = \bar{\mathbf{x}}_1 - \bar{\mathbf{x}}_0$ et le biais médian $b = -\mathbf{w}\cdot\tfrac{1}{2}(\bar{\mathbf{x}}_0 + \bar{\mathbf{x}}_1)$ atteignent $92\%$ d'exactitude entre t-shirts et pantalons.

<!--en:5470f574-->
::: {.slide title="Histogramme des distances algébriques et chevauchement des classes"}

<!--en:445e312d-->
[Analyse des erreurs]{.kicker}

<!--en:c26972f0-->
- **Projection 1D le long de $\mathbf{w}$ :** projeter les $2{,}000$ images de test sur la normale $\mathbf{w} = \bar{\mathbf{x}}_1 - \bar{\mathbf{x}}_0$ résume chaque image de $784$ pixels à sa distance algébrique $(\mathbf{w}\cdot\mathbf{x} + b)/\|\mathbf{w}\|$ à la frontière.

<!--en:981006e8-->
- **Moyennes de classe en $\mp\|\mathbf{w}\|/2 \approx \mp 3.2$ (pics près de $\mp 4$) :** les t-shirts forment une large bosse ($\sigma \approx 2.4$) du côté négatif et les pantalons un pic plus étroit ($\sigma \approx 1.7$) du côté positif.

<!--en:5ac9a725-->
- **Chevauchement des queues ($169$ erreurs) :** la frontière se situant entre $1.4\sigma$ et $1.9\sigma$ du centre de chaque classe, les queues franchissent zéro ($101$ t-shirts et $68$ pantalons mal classés).

<!--en:2e2673f0-->
::: {.slide title="Pourquoi la moyenne la plus proche échoue à forte variance"}

<!--en:fecb6f23-->
[Limites du classifieur]{.kicker}

<!--en:6621ae01-->
- **Rapport signal sur dispersion :** la règle du milieu ne regarde que les centroïdes $\bar{\mathbf{x}}_0, \bar{\mathbf{x}}_1$ des classes et ignore l'étalement de chaque nuage le long de $\mathbf{w}$ :

<!--en:36b1ca05-->
- **De $92\%$ à $72\%$ :** sur des vêtements visuellement proches (t-shirt contre chemise, pull contre manteau), la demi-distance $\|\mathbf{w}\|/2$ se réduit à $0.6\sigma$–$1.0\sigma$, tranchant en plein dans les deux nuages.

<!--en:f189fd46-->
- **Couches comme hyperplans empilés :** une couche linéaire $\mathbf{A}\mathbf{x} + \mathbf{b}$ évalue $m$ scores d'hyperplans en parallèle (un par ligne), et l'apprentissage par discriminant de Fisher, régression softmax ou représentations profondes écarte les normales des directions de forte variance.

<!--en:7ed1e7fb-->
::: {.slide title="Vérification des acquis : projections, cosinus et hyperplans"}

<!--en:26a317d8-->
[Vérification des acquis]{.kicker}

<!--en:6bb59b70-->
1. **Projection et Pythagore :** projeter $\mathbf{v} = (3, 2)$ sur $\mathbf{w} = (2, 1)$, déterminer le résidu $\mathbf{r}$ et vérifier que $\|\mathbf{v}\|^2 = \|\operatorname{proj}_{\mathbf{w}}\mathbf{v}\|^2 + \|\mathbf{r}\|^2$.

<!--en:327acaa2-->
2. **Normalisation dans l'attention :** dans une tête de transformeur de dimension $d = 100$ dont les coordonnées des requêtes et des clés sont de variance unité, quel est l'écart-type des produits scalaires bruts $\mathbf{q}\cdot\mathbf{k}$ avant mise à l'échelle ?

<!--en:fc0cdb87-->
3. **Lecture par lignes en termes d'hyperplans :** pour $\mathbf{A} = \left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$ et $\mathbf{x} = (2, -1)$, à quelles distances algébriques se situe $\mathbf{x}$ par rapport aux deux hyperplans passant par l'origine définis par les lignes de $\mathbf{A}$ ?

<!--en:c334d885-->
**Réponses :**
**1.** $t^\star = \frac{8}{5} = 1.6$, d'où $\operatorname{proj}_{\mathbf{w}}\mathbf{v} = (3.2, 1.6)$ et $\mathbf{r} = (-0.2, 0.4)$, avec $\mathbf{r}\cdot\mathbf{w} = 0$ et $13 = 12.8 + 0.2$.
**2.** $\operatorname{Std}(\mathbf{q}\cdot\mathbf{k}) = \sqrt{d} = 10$, raison pour laquelle l'attention divise les scores par $\sqrt{100} = 10$.
**3.** La ligne 1 donne $\mathbf{a}_1\cdot\mathbf{x} = 0$ (le point appartient directement à l'hyperplan 1) ; la ligne 2 donne $\mathbf{a}_2\cdot\mathbf{x} = -5$, soit une distance algébrique de $-5/\sqrt{10} \approx -1.58$.

<!--en:a1a0ae70-->
::: {.slide title="Résumé : vecteurs, angles et projections"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:f51ab8b6-->
| Concept | Formule mathématique | Propriété clé / rôle en apprentissage profond |

<!--en:c3d67178-->
| **Projection sur une droite** | $\operatorname{proj}_{\mathbf{w}}\mathbf{v} = \frac{\mathbf{v}\cdot\mathbf{w}}{\mathbf{w}\cdot\mathbf{w}}\mathbf{w}$ | Résidu $\mathbf{r} = \mathbf{v} - \operatorname{proj}_{\mathbf{w}}\mathbf{v} \perp \mathbf{w}$ ; Pythagore $\|\mathbf{v}\|^2 = \|\operatorname{proj}\|^2 + \|\mathbf{r}\|^2$ |

<!--en:f162a735-->
| **Cauchy–Schwarz et angle** | $|\mathbf{v}\cdot\mathbf{w}| \le \|\mathbf{v}\|\|\mathbf{w}\|$, $\cos\theta = \frac{\mathbf{v}\cdot\mathbf{w}}{\|\mathbf{v}\|\|\mathbf{w}\|}$ | Maintient le cosinus dans $[-1, 1]$ en toute dimension ; écrêter dans $[-1, 1]$ en virgule flottante |

<!--en:8937a78b-->
| **Projecteur sur un sous-espace** | $\mathbf{P} = \mathbf{Q}\mathbf{Q}^\top$ ($\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}_k$) | Unique point le plus proche dans $S$ ; idempotent ($\mathbf{P}^2 = \mathbf{P}$) et symétrique ($\mathbf{P}^\top = \mathbf{P}$) |

<!--en:e358e2c3-->
| **Moindres carrés et QR** | $\mathbf{A}^\top\mathbf{A}\hat{\mathbf{x}} = \mathbf{A}^\top\mathbf{y}$, $\mathbf{A} = \mathbf{Q}\mathbf{R}$ | Gram–Schmidt / Householder QR évite d'élever $\kappa(\mathbf{A})$ au carré dans les équations normales |

<!--en:70268dc5-->
| **Cosinus aléatoires dans $\mathbb{R}^d$** | $\mathbb{E}[\cos\theta] = 0$, $\operatorname{Var}(\cos\theta) = 1/d$ | Deux directions aléatoires sont orthogonales à $\pm 1/\sqrt{d}$ près ; l'attention met à l'échelle par $1/\sqrt{d}$ |

<!--en:fc4fcee6-->
| **Hyperplan et moyenne la plus proche** | $\text{dist}(\mathbf{x}) = \frac{\mathbf{w}\cdot\mathbf{x} + b}{\|\mathbf{w}\|}$, $\mathbf{w} = \bar{\mathbf{x}}_1 - \bar{\mathbf{x}}_0$ | L'hyperplan médiateur atteint $92\%$ entre t-shirts et pantalons ; une couche linéaire empile $m$ hyperplans |
