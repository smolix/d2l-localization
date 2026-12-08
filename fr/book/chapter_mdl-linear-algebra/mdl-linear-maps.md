<!--en:ec9b42f4-->
# Les matrices comme applications linéaires

<!--en:8d05172a-->
Dans la :numref:`sec_mdl-geometry-linear-algebraic-ops`, nous avons lu un produit matrice-vecteur $\mathbf{A}\mathbf{x}$ ligne par ligne : l'élément $i$ est le produit scalaire de la ligne $i$ avec $\mathbf{x}$, soit un test d'hyperplan unique. Cette lecture par lignes nous indique ce qu'une matrice calcule pour un vecteur d'entrée donné, mais elle masque ce que la matrice fait simultanément à tout l'espace d'entrée. En particulier, elle ne nous dit pas si l'application préserve l'information ou la détruit, ni si son effet peut jamais être inversé.

<!--en:7ea5b28d-->
Cette question se pose dès qu'une couche de réseau de neurones est plus étroite que son entrée. Une couche entièrement connectée qui envoie les 784 pixels d'une image Fashion-MNIST vers 256 caractéristiques cachées est une matrice $256 \times 784$. Comme sa sortie contient moins de nombres que son entrée, elle écrase nécessairement l'espace : d'après un décompte que nous préciserons sous peu, au moins $784 - 256 = 528$ directions d'entrée indépendantes sont envoyées sur zéro, de sorte que des images distinctes peuvent produire des caractéristiques identiques avant même d'atteindre la moindre non-linéarité.

<!--en:bc99ff47-->
Même une matrice carrée peut perdre de l'information. Considérons la matrice fil rouge de ce chapitre, $\mathbf{A} = \left(\begin{smallmatrix}1 & 2\\ -1 & 3\end{smallmatrix}\right)$. Elle envoie $(2, -1)$ sur $(0, -5)$, et il existe une autre matrice qui renvoie directement $(0, -5)$ sur $(2, -1)$. En réalité, cette seconde matrice annule l'effet de $\mathbf{A}$ sur toute entrée, de sorte que $\mathbf{A}$ ne perd rien. Comparons cela avec $\mathbf{B} = \left(\begin{smallmatrix}2 & 1\\ 4 & 2\end{smallmatrix}\right)$, qui envoie à la fois $(1, 1)$ et $(0, 3)$ sur $(3, 6)$. Au seul vu de la sortie $(3, 6)$, nous n'avons aucun moyen de savoir quelle entrée l'a produite ; aucune matrice ne peut donc inverser $\mathbf{B}$.

<!--en:bdcd5eb9-->
Savoir si une application linéaire peut être inversée détermine si une couche perd de l'information, si un système linéaire admet une solution unique et comment une densité de probabilité se remet à l'échelle lors d'un changement de variables (:numref:`subsec_mdl-change-of-variables`). Pour répondre clairement à cette question, nous passons des lignes aux colonnes. La colonne $j$ d'une matrice est simplement l'endroit où elle envoie le $j$-ième axe de coordonnées, et ces seules images fixent l'application tout entière. Compter combien de colonnes sont linéairement indépendantes nous indique combien de dimensions d'entrée survivent à l'application, tandis que mesurer le volume algébrique du cube unité transformé fournit un nombre unique qui détecte si une dimension a été perdue. Nous développons d'abord ces deux idées en deux dimensions, où chaque énoncé correspond à une figure, avant de les étendre à $n$ dimensions.

<!--en:7ed4149e-->
Trois résultats structurent cette section : l'équilibre entre dimensions préservées et dimensions écrasées, les conditions exactes sous lesquelles une matrice carrée admet un inverse et la règle décrivant le facteur d'échelle des volumes lorsque deux applications sont composées. La construction générale du déterminant en dimension $n$ (:numref:`subsec_mdl-determinant-general`) constitue la partie la plus technique et peut être parcourue rapidement en première lecture.

<!--en:0aa5f6f0-->
## Applications linéaires

<!--en:d7834f5d-->
### Les colonnes comme images des axes

<!--en:2c4655a8-->
Une matrice agit sur une infinité de vecteurs d'entrée, tout en étant stockée sous la forme d'un tableau fini de nombres. Comment quatre nombres seulement peuvent-ils fixer la sortie pour chaque vecteur du plan ? Prenons une matrice $\mathbf{A}$ de taille $2 \times 2$ d'éléments $p, q, r, s$ et appliquons-la à $\mathbf{x} = (x, y)$. En regroupant les termes qui multiplient $x$ et ceux qui multiplient $y$, on obtient

<!--en:4c9c261d-->
Ainsi, $\mathbf{A}\mathbf{x}$ est simplement une somme pondérée des deux colonnes de $\mathbf{A}$, avec les coordonnées de $\mathbf{x}$ pour coefficients. Comme $\mathbf{A}\mathbf{e}_1 = (p, r)$ et $\mathbf{A}\mathbf{e}_2 = (q, s)$, les colonnes sont les images des vecteurs de la base canonique $\mathbf{e}_1 = (1, 0)$ et $\mathbf{e}_2 = (0, 1)$. Dès que nous savons où atterrissent ces deux axes, l'image de tout autre vecteur du plan est entièrement déterminée.

<!--en:9a5dd830-->
Pour notre matrice fil rouge ($p = 1$, $q = 2$, $r = -1$, $s = 3$), les deux axes sont envoyés sur $\mathbf{A}\mathbf{e}_1 = (1, -1)$ et $\mathbf{A}\mathbf{e}_2 = (2, 3)$. Comme l'entrée $\mathbf{v} = (2, -1)$ s'écrit $2\mathbf{e}_1 - \mathbf{e}_2$, son image est exactement la même combinaison linéaire des colonnes :

<!--en:de1ab8bb-->
Une vérification par lignes confirme le résultat : $(1, 2)\cdot(2, -1) = 0$ et $(-1, 3)\cdot(2, -1) = -5$. Les deux points de vue calculent le même produit, mais la lecture par colonnes nous permet de visualiser d'un seul coup l'action de $\mathbf{A}$ sur le plan tout entier. La :numref:`fig_mdl-la-linear-map` illustre cette géométrie : le carré unité engendré par $\mathbf{e}_1$ et $\mathbf{e}_2$ est envoyé sur le parallélogramme engendré par les deux colonnes, et le nœud du quadrillage $\mathbf{v}$ atterrit sur le point correspondant $\mathbf{A}\mathbf{v}$ du quadrillage transformé.

<!--en:b98fd90b-->
![La matrice fil rouge $\mathbf{A} = \left(\begin{smallmatrix}1 & 2\\ -1 & 3\end{smallmatrix}\right)$ agissant sur le plan. (a) Le quadrillage d'entrée, le carré unité grisé, les vecteurs de base et l'entrée $\mathbf{v} = (2, -1)$. (b) Son image : $\mathbf{e}_1$ va sur $(1, -1)$, $\mathbf{e}_2$ sur $(2, 3)$ et $\mathbf{v}$ sur $(0, -5)$. Les droites restent des droites, l'origine reste fixe et des points régulièrement espacés le demeurent. Le carré grisé est envoyé sur le parallélogramme grisé, dont l'aire conduit au déterminant. Le panneau (b) est tracé à un tiers de l'échelle de (a).](../img/mdl-la-linear-map.svg)

<!--en:77bad75b-->
Cette même interprétation par colonnes vaut en toute dimension. Une matrice $m \times n$ envoie les vecteurs de $\mathbb{R}^n$ sur des vecteurs de $\mathbb{R}^m$, et elle est *linéaire* :

<!--en:9256b810-->
Autrement dit, l'image d'une somme pondérée est la même somme pondérée des images. Écrire toute entrée sous la forme $\mathbf{x} = \sum_j x_j \mathbf{e}_j$ donne $\mathbf{A}\mathbf{x} = \sum_j x_j\,\mathbf{A}\mathbf{e}_j$, où la multiplication par $\mathbf{e}_j$ extrait la colonne $j$. Réciproquement, toute application $f : \mathbb{R}^n \to \mathbb{R}^m$ qui vérifie cette règle de linéarité peut s'écrire comme une matrice dont la $j$-ième colonne est $f(\mathbf{e}_j)$, puisque $f(\mathbf{x}) = f(\sum_j x_j\mathbf{e}_j) = \sum_j x_j f(\mathbf{e}_j)$. Les applications linéaires de $\mathbb{R}^n$ dans $\mathbb{R}^m$ et les matrices $m \times n$ sont donc deux façons de décrire le même objet.

<!--en:9027c71d-->
C'est aussi la linéarité qui préserve l'aspect de quadrillage dans la :numref:`fig_mdl-la-linear-map`. Toute droite $\mathbf{p} + t\mathbf{u}$ est envoyée sur $\mathbf{A}\mathbf{p} + t\,\mathbf{A}\mathbf{u}$, qui est encore une droite (ou un point unique si $\mathbf{A}\mathbf{u} = \mathbf{0}$), et l'origine ne bouge jamais : $\mathbf{A}\mathbf{0} = \mathbf{0}$.

<!--en:07b295aa-->
Rien ici n'exige que la matrice soit carrée. Une matrice $2 \times 3$ envoie $\mathbb{R}^3$ dans le sous-espace engendré par ses trois colonnes dans $\mathbb{R}^2$, remplissant tout le plan de sortie dès qu'au moins deux colonnes sont linéairement indépendantes. En sens inverse, une matrice $3 \times 2$ envoie le plan dans $\mathbb{R}^3$, où ses sorties forment un plan passant par l'origine, une droite ou l'origine seule, selon ses deux colonnes. Chaque couche entièrement connectée d'un réseau de neurones est une application rectangulaire de ce type, suivie d'un décalage par un biais et d'une non-linéarité.

<!--en:29ed95bc-->
Pour forger l'intuition visuelle, la :numref:`fig_mdl-la-map-gallery` présente six matrices $2 \times 2$ à travers leur effet sur le carré unité. Une rotation de $90^\circ$ dans le sens trigonométrique envoie $\mathbf{e}_1$ sur $\mathbf{e}_2$ et $\mathbf{e}_2$ sur $-\mathbf{e}_1$ ; ses colonnes sont donc $(0, 1)$ et $(-1, 0)$. Un cisaillement horizontal laisse $\mathbf{e}_1$ inchangé et incline $\mathbf{e}_2$ vers $(1, 1)$, faisant glisser latéralement chaque droite horizontale proportionnellement à sa hauteur. Les deux derniers panneaux sont qualitativement différents : ils perdent une dimension, aplatissant le carré entier, et avec lui tout le plan, sur une seule droite.

<!--en:670bef09-->
![Six façons dont une matrice $2 \times 2$ peut transformer le carré unité (en tirets). Dans chaque panneau, les flèches représentent les colonnes, images de $\mathbf{e}_1$ (en bleu) et de $\mathbf{e}_2$ (en orange), et la région grisée est l'image du carré. Les panneaux (e) et (f) écrasent le plan sur une droite ; en (f), les deux colonnes valent $(1, 1)$.](../img/mdl-la-map-gallery.svg)

<!--en:66696db6-->
Une opération familière brille par son absence dans cette galerie : une translation $\mathbf{x} \mapsto \mathbf{x} + \mathbf{c}$ avec $\mathbf{c} \neq \mathbf{0}$. Comme elle déplace l'origine, elle n'est pas linéaire. Une couche affine $\mathbf{W}\mathbf{x} + \mathbf{b}$ dans un réseau de neurones est par conséquent une application linéaire suivie d'une translation.

<!--en:1ff253c3-->
### Composition

<!--en:e33bdbbe-->
Deux couches linéaires placées bout à bout, sans non-linéarité intermédiaire, fusionnent en une seule application linéaire. Quelle matrice représente cette application composée ? Testons cela sur deux applications concrètes de la :numref:`fig_mdl-la-map-gallery` : la rotation de $90^\circ$ notée $\mathbf{R}_{90}$ et le cisaillement $\mathbf{T}$ (ainsi nommé pour la manière dont il incline l'axe vertical),

<!--en:8c001347-->
Ces deux matrices réapparaîtront tout au long du chapitre. Suivons l'image des vecteurs de la base canonique selon l'ordre choisi. Si nous appliquons d'abord le cisaillement, $\mathbf{e}_1$ reste en $(1, 0)$ puis la rotation l'envoie en $(0, 1)$ ; pendant ce temps, $\mathbf{e}_2$ est cisaillé en $(1, 1)$ puis tourné en $(-1, 1)$. L'application « cisailler, puis tourner » a donc pour colonnes $(0, 1)$ et $(-1, 1)$. Dans l'ordre opposé, la rotation envoie $\mathbf{e}_1$ en $(0, 1)$, que le cisaillement déplace en $(1, 1)$, et envoie $\mathbf{e}_2$ en $(-1, 0)$, que le cisaillement laisse inchangé. Les deux composées s'écrivent donc

<!--en:f81e810c-->
Il ne s'agit pas de la même application, comme le montre clairement la :numref:`fig_mdl-la-composition`.

<!--en:f255d43c-->
![L'ordre de composition importe. (a) Appliquer le cisaillement $\mathbf{T}$ (contour en pointillés) suivi de la rotation $\mathbf{R}_{90}$ produit $\mathbf{R}_{90}\mathbf{T}$. (b) Appliquer la rotation (contour en pointillés) suivie du cisaillement produit $\mathbf{T}\mathbf{R}_{90}$. Les étiquettes indiquent les images finales de $\mathbf{e}_1$ (en bleu) et de $\mathbf{e}_2$ (en orange). Les produits matriciels se lisent toujours de droite à gauche.](../img/mdl-la-composition.svg)

<!--en:55b4de63-->
La multiplication matricielle est la règle algébrique qui calcule ces composées. Pour deux matrices quelconques $\mathbf{A}$ et $\mathbf{B}$ de dimensions compatibles, appliquons $\mathbf{B}$ à $\mathbf{v}$, puis $\mathbf{A}$ au résultat, et examinons l'élément $i$ :

<!--en:5d2f384c-->
Appliquer successivement les deux applications revient exactement à appliquer l'unique matrice $\mathbf{A}\mathbf{B}$, dont l'élément $(i, k)$ est le produit scalaire de la ligne $i$ de $\mathbf{A}$ avec la colonne $k$ de $\mathbf{B}$. Remarquez l'ordre : le produit $\mathbf{A}\mathbf{B}$ signifie « appliquer d'abord $\mathbf{B}$, puis $\mathbf{A}$ », et se lit de droite à gauche tout comme la composition de fonctions $f(g(x))$. Poser $\mathbf{v} = \mathbf{e}_j$ dans l':eqref:`eq_mdl-composition` fournit également une règle utile sur les colonnes : la colonne $j$ de $\mathbf{A}\mathbf{B}$ vaut $\mathbf{A}\mathbf{b}_j$, c'est-à-dire l'image par $\mathbf{A}$ de la colonne $j$ de $\mathbf{B}$. Nous nous appuierons sur ce fait pour étudier le déterminant.

<!--en:e63e4e3e-->
Interpréter la multiplication comme une composition éclaire sa définition à première vue déroutante. La formule ligne-fois-colonne n'a rien d'une convention arbitraire : c'est tout simplement le résultat de la composition de deux applications linéaires. Les propriétés algébriques en découlent immédiatement. La multiplication matricielle est associative, $(\mathbf{A}\mathbf{B})\mathbf{C} = \mathbf{A}(\mathbf{B}\mathbf{C})$, car la composition des fonctions l'est : les deux membres appliquent $\mathbf{C}$, puis $\mathbf{B}$, puis $\mathbf{A}$. Et elle n'est pas commutative en général, car effectuer deux opérations géométriques dans l'ordre inverse conduit habituellement à des résultats différents. Dans NumPy, la multiplication matricielle s'écrit avec l'opérateur `@`. Vérifions qu'il reproduit bien les deux composées de la rotation et du cisaillement (stockés ci-dessous dans `R90` et `S`).

<!--en:38117d12-->
Bien entendu, certaines paires de matrices commutent. Deux rotations du plan commutent, puisque tourner d'un angle $\phi$ puis d'un angle $\psi$ donne une rotation d'angle $\phi + \psi$ quel que soit l'ordre. Deux matrices diagonales commutent également, chacune mettant à l'échelle les axes de coordonnées indépendamment. L'exercice :exref:`ex_mdl-linear-maps-commute-rotation` caractérise toutes les matrices $2 \times 2$ qui commutent avec $\mathbf{R}_{90}$.

<!--en:3972634c-->
### Matrices orthogonales

<!--en:de43d63c-->
Certaines applications linéaires déplacent l'espace de manière rigide, en laissant chaque longueur et chaque angle intacts. Quelles matrices possèdent cette propriété ? Considérons une rotation d'angle $\phi$ dans le sens trigonométrique dans le plan. Elle envoie $\mathbf{e}_1$ sur $(\cos\phi, \sin\phi)$ et $\mathbf{e}_2$ sur $(-\sin\phi, \cos\phi)$, de sorte que sa matrice s'écrit

<!--en:298911c8-->
Ses colonnes sont de norme unité, $\sqrt{\cos^2\phi + \sin^2\phi} = 1$, et de produit scalaire nul, $-\cos\phi\sin\phi + \sin\phi\cos\phi = 0$. Elles sont orthonormées, condition que nous avons écrite dans la :numref:`sec_mdl-geometry-linear-algebraic-ops` sous la forme $\mathbf{R}_\phi^\top\mathbf{R}_\phi = \mathbf{I}$. Poser $\phi = 90^\circ$ redonne $\mathbf{R}_{90}$, qui envoie $(3, 2)$ sur $(-2, 3)$ ; ces deux vecteurs ont pour longueur $\sqrt{13}$. La réflexion $\operatorname{diag}(1, -1)$ par rapport à l'axe des $x$ possède elle aussi des colonnes orthonormées.

<!--en:9bea61dc-->
En toute dimension, une matrice carrée $\mathbf{Q}$ est dite *orthogonale* lorsque ses colonnes sont orthonormées, c'est-à-dire

<!--en:479c4f8d-->
Deux subtilités de cette définition méritent d'être soulignées. Premièrement, il ne suffit pas que les colonnes soient simplement perpendiculaires : $\operatorname{diag}(1, 10)$ a des colonnes perpendiculaires de longueurs $1$ et $10$, mais elle déforme l'angle de $90^\circ$ entre $(1, 1)$ et $(1, -1)$ en un angle de $\arccos(-99/101) \approx 169^\circ$ (:exref:`ex_mdl-geometry-linear-algebraic-ops-angle-preserving`). Deuxièmement, le terme « orthogonale » est réservé aux matrices carrées. Une matrice haute de taille $n \times k$ avec $k < n$ colonnes orthonormées préserve certes les longueurs, mais elle plonge $\mathbb{R}^k$ dans un espace plus grand $\mathbb{R}^n$ et n'admet donc pas d'inverse bilatère (:numref:`subsec_mdl-inverses`).

<!--en:9cf2615b-->
Une application orthogonale préserve tout produit scalaire :

<!--en:cb5fdbe3-->
En posant $\mathbf{y} = \mathbf{x}$, on obtient $\|\mathbf{Q}\mathbf{x}\| = \|\mathbf{x}\|$, de sorte que les longueurs sont conservées ; et comme les angles ne dépendent que des produits scalaires et des longueurs, ils sont eux aussi conservés. Si vous faites tourner tout un ensemble de vecteurs de *plongement* (embedding) par une même matrice orthogonale, toutes les similarités cosinus deux à deux restent identiques.

<!--en:b044b8c2-->
L'équation de définition $\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}$ exprime qu'appliquer $\mathbf{Q}^\top$ *après* $\mathbf{Q}$ annule son action. Pour une matrice carrée $\mathbf{Q}$, il s'avère que $\mathbf{Q}^\top$ annule également $\mathbf{Q}$ lorsqu'on l'applique *avant* elle, $\mathbf{Q}\mathbf{Q}^\top = \mathbf{I}$, ce qui signifie que les lignes de $\mathbf{Q}$ sont elles aussi orthonormées et que $\mathbf{Q}^{-1} =
\mathbf{Q}^\top$. Cela ne découle pas immédiatement de la seule définition, mais d'un théorème général sur les matrices carrées que nous démontrons à la :numref:`subsec_mdl-inverses`.

<!--en:95304685-->
En deux dimensions, les rotations et les réflexions sont les seules matrices orthogonales. La première colonne doit être un vecteur unitaire $(\cos\phi, \sin\phi)$, ce qui ne laisse que deux vecteurs unitaires perpendiculaires possibles pour la seconde colonne : $\pm(-\sin\phi, \cos\phi)$. Le signe plus donne la rotation $\mathbf{R}_\phi$. Le signe moins donne $\mathbf{R}_\phi\operatorname{diag}(1, -1)$, une réflexion par rapport à l'axe des $x$ suivie d'une rotation, qui est elle-même une réflexion par rapport à une droite passant par l'origine. Plus loin, le signe du déterminant distinguera d'un coup d'œil les rotations des réflexions (:numref:`subsec_mdl-multiplicativity`).

<!--en:41701e97-->
### Tenseurs et sommation d'Einstein

<!--en:e42e6072-->
Dans un transformeur, l'auto-attention compare chaque requête à chaque clé, à travers toutes les têtes d'attention et toutes les séquences d'un lot. En notant $b$ le lot, $h$ la tête, $i$ la position de la requête, $t$ la position de la clé et $j$ la dimension des caractéristiques au sein d'une tête, les scores d'attention valent

<!--en:7728644c-->
où $q_{bhij}$ et $k_{bhtj}$ sont les éléments des tenseurs de requêtes et de clés à quatre axes (:numref:`sec_ndarray`). Chaque score est un produit scalaire le long de l'axe des caractéristiques $j$, évalué pour chaque combinaison des quatre autres indices. La notation matricielle usuelle n'offre aucun moyen limpide d'écrire cette contraction à quatre indices ; la qualifier de « multiplication matricielle par lots avec transposition sur les deux derniers axes » occulte l'axe sur lequel porte réellement la somme.

<!--en:245002e0-->
Prenons du recul et remarquons que tous les produits rencontrés jusqu'ici suivent exactement le même schéma. Le produit scalaire, le produit matrice-vecteur, le produit matriciel et la *trace* $\operatorname{tr}(\mathbf{A})$ (somme des éléments diagonaux d'une matrice carrée) s'écrivent tous

<!--en:6ab0e659-->
La trace apparaît ici pour la première fois et reviendra à la :numref:`sec_mdl-eigendecompositions` comme somme des valeurs propres d'une matrice. Chacune de ces quatre formules multiplie des éléments entre eux et somme sur un indice répété deux fois. La *notation d'Einstein* érige ce schéma en convention : on omet le symbole de sommation et l'on somme automatiquement sur tout indice répété. Selon cette règle, $\mathbf{v}\cdot\mathbf{w} = v_i w_i$ et $(\mathbf{A}\mathbf{B})_{ik} = a_{ij}b_{jk}$.

<!--en:35c936fa-->
Les scores d'attention révèlent la limite de la convention classique : les indices de lot et de tête $b$ et $h$ figurent dans les deux facteurs, mais nous voulons les conserver plutôt que sommer dessus. Les bibliothèques numériques résolvent ce point dans `einsum` en vous faisant nommer explicitement les indices conservés. Vous passez une chaîne énumérant les indices d'entrée, une flèche `->` et les indices de sortie ; la somme porte sur tout indice absent du membre de droite. Exprimons ainsi nos quatre produits élémentaires et vérifions-les sur nos matrices fil rouge.

<!--en:5dac6180-->
Chaque sortie coïncide avec nos calculs à la main précédents, y compris $\operatorname{tr}\mathbf{A} = 1 + 3 = 4$. Dans cette même notation, les scores d'attention tiennent en une seule ligne. Ci-dessous, nous les calculons avec `einsum`, vérifions qu'ils concordent avec un produit matriciel par lots contre les clés transposées et comptons le nombre total de multiplications-additions.

<!--en:7d187bba-->
La sortie est de forme $(2, 3, 4, 5)$, soit une table de scores $4 \times 5$ par séquence et par tête. Les deux expressions concordent, et la contraction demande $2 \cdot 3 \cdot 4 \cdot 5 \cdot 8 = 960$ multiplications-additions, c'est-à-dire simplement le produit des tailles des cinq indices.

<!--en:1e54b0a7-->
Au-delà du code, la notation indicielle fournit sans effort des démonstrations en une ligne. Pour toutes matrices $\mathbf{A} \in \mathbb{R}^{m \times n}$ et $\mathbf{B} \in \mathbb{R}^{n \times m}$, les produits $\mathbf{A}\mathbf{B}$ et $\mathbf{B}\mathbf{A}$ sont tous deux carrés, et leurs traces vérifient

<!--en:bd2c4877-->
L'étape intermédiaire permute simplement deux scalaires sans toucher aux indices. Fait remarquable, la trace d'un produit ne dépend pas de l'ordre des deux facteurs, même lorsque $\mathbf{A}\mathbf{B} \neq \mathbf{B}\mathbf{A}$ et même lorsque les deux produits n'ont pas les mêmes dimensions. Une conséquence immédiate jouera un rôle clé dans l'étude des valeurs propres : si $\mathbf{V}$ admet un inverse $\mathbf{V}^{-1}$ (:numref:`subsec_mdl-inverses`), alors $\operatorname{tr}(\mathbf{V}\mathbf{A}\mathbf{V}^{-1}) =
\operatorname{tr}(\mathbf{A}\mathbf{V}^{-1}\mathbf{V}) =
\operatorname{tr}(\mathbf{A})$. Comme $\mathbf{V}\mathbf{A}\mathbf{V}^{-1}$ représente la même application linéaire $\mathbf{A}$ exprimée dans un autre système de coordonnées, la trace est une propriété intrinsèque de l'application et non un artefact du repère choisi. Nous verrons que le déterminant partage cette invariance (:numref:`subsec_mdl-multiplicativity`).

<!--en:33c60a7f-->
Une mise en garde pratique s'impose : lorsqu'une expression `einsum` combine trois tenseurs ou davantage, la chaîne spécifie le résultat mathématique mais pas l'ordre dans lequel sont effectuées les contractions deux à deux, or cet ordre peut changer considérablement le temps de calcul. Pour des matrices $n \times n$, évaluer $(\mathbf{A}\mathbf{B})\mathbf{v}$ demande environ $n^3$ multiplications-additions, tandis qu'évaluer $\mathbf{A}(\mathbf{B}\mathbf{v})$ n'en demande que $2n^2$.

<!--en:b62cae67-->
## Rang et inversibilité

<!--en:81442481-->
### Espace des colonnes et noyau

<!--en:6520a88f-->
Quelles sorties une matrice peut-elle effectivement produire, et quelles entrées efface-t-elle ? Pour observer les deux phénomènes simultanément, examinons notre exemple singulier

<!--en:8ddfbd47-->
Ses colonnes sont $\mathbf{b}_1 = (2, 4)$ et $\mathbf{b}_2 = (1, 2)$, de sorte que l'une est simplement le double de l'autre : $\mathbf{b}_1 = 2\mathbf{b}_2$. Comme toute sortie de $\mathbf{B}$ est une somme pondérée de ses colonnes, chaque sortie se réduit à un multiple scalaire de $\mathbf{b}_2$ :

<!--en:dfd3a224-->
Ainsi, $\mathbf{B}$ envoie le plan bidimensionnel tout entier sur l'unique droite $y = 2x$ passant par $(1, 2)$. Inévitablement, des entrées distinctes entrent en collision sur cette droite : $(1, 1)$ et $(0, 3)$ atterrissent tous deux sur $(3, 6)$. Par linéarité, leur différence $(1, -2)$ est nécessairement envoyée sur la différence de leurs sorties, $\mathbf{B}(1, -2) = \mathbf{0}$. La lecture par lignes offre une seconde explication : les deux lignes de $\mathbf{B}$, $(2, 1)$ et $(4, 2)$, sont perpendiculaires à $(1, -2)$, si bien que les deux tests d'hyperplans renvoient zéro. La :numref:`fig_mdl-la-null-collapse` représente ces deux droites côte à côte.

<!--en:cffb5146-->
![La matrice $\mathbf{B} = \left(\begin{smallmatrix}2 & 1\\ 4 & 2\end{smallmatrix}\right)$ écrasant le plan. (a) Dans le plan d'entrée, la droite du noyau en tirets passant par $(1, -2)$ est perpendiculaire à la direction des lignes $(2, 1)$ ; trois entrées sont repérées : $\mathbf{x}_1 = (1, 1)$, $\mathbf{x}_2 = (0, 3)$ et $\mathbf{x}_3 = (1, -2)$ sur la droite du noyau. (b) Dans le plan de sortie (même échelle), chaque sortie atterrit sur l'espace des colonnes, la droite $y = 2x$ engendrée par $\mathbf{b}_1$ et $\mathbf{b}_2$ ; $\mathbf{x}_1$ et $\mathbf{x}_2$ sont tous deux envoyés sur $(3, 6)$, tandis que $\mathbf{x}_3$ s'écrase sur l'origine. Comme des entrées distinctes partagent la même image, aucun inverse ne peut exister.](../img/mdl-la-null-collapse.svg)

<!--en:b18cd841-->
Cet exemple illustre deux sous-espaces fondamentaux attachés à toute matrice $\mathbf{A}$ de taille $m \times n$. L'*espace des colonnes*, noté $\operatorname{col}\mathbf{A}$, est le sous-espace engendré par les colonnes de $\mathbf{A}$. Comme $\mathbf{A}\mathbf{x}$ est une combinaison pondérée des colonnes affectée des coefficients $x_1, \ldots, x_n$, l'espace des colonnes coïncide exactement avec l'ensemble de toutes les sorties atteignables. L'*espace nul*, également appelé *noyau* et noté $\ker\mathbf{A}$, est l'ensemble de toutes les entrées que $\mathbf{A}$ envoie sur zéro :

<!--en:8e1d0ad9-->
C'est un sous-espace vectoriel de $\mathbb{R}^n$ : si $\mathbf{A}\mathbf{x} = \mathbf{A}\mathbf{y} = \mathbf{0}$, alors $\mathbf{A}(\alpha\mathbf{x} + \beta\mathbf{y}) = \alpha\mathbf{A}\mathbf{x} +
\beta\mathbf{A}\mathbf{y} = \mathbf{0}$. Pour $\mathbf{B}$, l'espace des colonnes est la droite $y = 2x$ du plan de sortie, et le noyau est la droite passant par $(1, -2)$ dans le plan d'entrée. (Le fait que les deux vivent dans $\mathbb{R}^2$ tient simplement au caractère carré de $\mathbf{B}$ ; en général, $\ker\mathbf{A} \subseteq
\mathbb{R}^n$ et $\operatorname{col}\mathbf{A} \subseteq \mathbb{R}^m$.)

<!--en:b1f0e692-->
Trois propriétés générales découlent directement de cet exemple :

<!--en:66a70d10-->
1. *Le noyau est formé de toutes les entrées perpendiculaires à chaque ligne.* Dans la lecture par lignes, $(\mathbf{A}\mathbf{x})_i$ est le produit scalaire de la ligne $i$ avec $\mathbf{x}$, de sorte que tous les éléments de $\mathbf{A}\mathbf{x}$ s'annulent si et seulement si $\mathbf{x}$ est orthogonal à chaque ligne.

<!--en:1dd63d5f-->
2. *Les colonnes sont linéairement dépendantes si et seulement si le noyau contient un vecteur non nul.* Une relation de dépendance non triviale $\sum_j x_j\mathbf{a}_j = \mathbf{0}$ entre les colonnes $\mathbf{a}_j$ exprime simplement que $\mathbf{A}\mathbf{x} = \mathbf{0}$ pour un vecteur non nul $\mathbf{x}$, et lire l'équation en sens inverse donne la réciproque. Pour $\mathbf{B}$, la relation $\mathbf{b}_1 - 2\mathbf{b}_2 = \mathbf{0}$ fournit le vecteur du noyau $(1, -2)$.

<!--en:26344982-->
3. *Deux entrées produisent la même sortie si et seulement si elles diffèrent d'un vecteur du noyau.* En effet, $\mathbf{A}\mathbf{x} = \mathbf{A}\mathbf{y}$ équivaut à $\mathbf{A}(\mathbf{x} - \mathbf{y}) = \mathbf{0}$. L'ensemble des entrées que $\mathbf{B}$ envoie sur $(3, 6)$ est la droite affine $(1, 1) + t(1, -2)$, qui passe par $(0, 3)$ en $t = -1$. Dès que $\ker\mathbf{A}$ contient un vecteur non nul, des entrées distinctes entrent en collision et aucun inverse ne peut exister.

<!--en:95d5b50a-->
### Rang

<!--en:d2570392-->
Combien de dimensions d'entrée survivent à une application linéaire ? Le *rang* d'une matrice est la dimension de son espace des colonnes, ou de manière équivalente le nombre maximal de colonnes linéairement indépendantes :

<!--en:af8230d1-->
Notre matrice $\mathbf{B}$ est de rang $1$ : ses deux colonnes sont liées et aucune des deux n'est nulle. Pour un exemple plus riche, considérons la matrice $4 \times 5$

<!--en:83f02ff8-->
qui est de rang $2$ : ses deux premières colonnes sont linéairement indépendantes, mais chacun des $\binom{5}{3} = 10$ triplets de colonnes est linéairement dépendant.

<!--en:6ba10b7a-->
Fait remarquable, le nombre de dimensions qui survivent à l'application et le nombre de dimensions écrasées sur zéro ont toujours pour somme la dimension de l'espace d'entrée.

<!--en:dba456de-->
**Proposition (théorème du rang).** *Pour une matrice $\mathbf{A}$ de taille $m \times n$,*

<!--en:8a3871ca-->
**Démonstration.** Choisissons une base $\mathbf{w}_1, \ldots, \mathbf{w}_k$ de $\ker\mathbf{A}$ et complétons-la en une base $\mathbf{w}_1, \ldots,
\mathbf{w}_k, \mathbf{u}_1, \ldots, \mathbf{u}_{n-k}$ de $\mathbb{R}^n$. (Le fait que toute famille libre puisse être complétée en une base et que toutes les bases d'un sous-espace aient le même cardinal sont des résultats classiques que nous utilisons sans démonstration.) Les images $\mathbf{A}\mathbf{u}_1, \ldots,
\mathbf{A}\mathbf{u}_{n-k}$ engendrent $\operatorname{col}\mathbf{A}$, car toute entrée $\mathbf{x} \in \mathbb{R}^n$ s'écrit comme combinaison de la base complète et les $\mathbf{w}_j$ s'annulent par $\mathbf{A}$. Elles sont également linéairement indépendantes : si $\sum_i c_i \mathbf{A}\mathbf{u}_i = \mathbf{0}$, alors $\sum_i c_i \mathbf{u}_i$ appartient à $\ker\mathbf{A}$ et s'écrit donc comme combinaison linéaire de $\mathbf{w}_1, \ldots, \mathbf{w}_k$. Au sein d'une base, cela est impossible sauf si chaque $c_i = 0$. Par conséquent, $\operatorname{col}\mathbf{A}$ est de dimension $n - k$. $\blacksquare$

<!--en:62aaeace-->
La :numref:`fig_mdl-la-rank-nullity` illustre la base construite dans la démonstration. Chacun de ses $n$ vecteurs soit s'annule sous l'action de $\mathbf{A}$, soit apporte une dimension à l'espace des colonnes, et aucun vecteur ne fait les deux.

<!--en:b3dd1291-->
![La base de la démonstration du théorème du rang. Les $k$ vecteurs $\mathbf{w}_1, \ldots, \mathbf{w}_k$ engendrent $\ker\mathbf{A}$ et sont envoyés sur $\mathbf{0}$. Les $n-k$ vecteurs $\mathbf{u}_1, \ldots, \mathbf{u}_{n-k}$ les complètent en une base de $\mathbb{R}^n$, et leurs images forment une base de $\operatorname{col}\mathbf{A}$.](../img/mdl-la-rank-nullity.svg)

<!--en:dbe21616-->
Vérifions cette conservation des dimensions sur nos exemples. Pour $\mathbf{B}$, nous obtenons $1 + 1 = 2$. Pour la couche Fashion-MNIST de taille $256 \times 784$ de l'introduction, le rang ne peut dépasser les $256$ coordonnées de sortie, de sorte que le noyau est nécessairement de dimension au moins $784 - 256 = 528$. Pour $\mathbf{C}$, le noyau doit être de dimension $5 - 2 = 3$, ce qui signifie que trois vecteurs linéairement indépendants quelconques du noyau forment une base de $\ker\mathbf{C}$. Ci-dessous, nous vérifions que $(3, -1, 3, 0, 0)$, $(1, 0, 0, 1, 0)$ et $(0, 0, 1, 0, 1)$ ont tous une image nulle par $\mathbf{C}$ et contrôlons le rang de la matrice `Z` qui les regroupe en colonnes.

<!--en:fd672a89-->
Les rangs de $\mathbf{B}$ et $\mathbf{C}$ valent respectivement $1$ et $2$, le plus grand élément de $|\mathbf{C}\mathbf{Z}|$ est nul et les trois colonnes de `Z` sont de rang $3$, confirmant $2 + 3 = 5$.

<!--en:f24b82e8-->
Que se passe-t-il si nous lisons une matrice par lignes plutôt que par colonnes ? Son *rang des lignes*, c'est-à-dire le nombre maximal de lignes linéairement indépendantes, compte combien de tests d'hyperplans indépendants effectue la matrice. Dans $\mathbf{C}$, la ligne 3 est la somme des lignes 1 et 2 et la ligne 4 est la différence de la ligne 1 et de la ligne 2 ; le rang des lignes vaut donc $2$, égal au rang des colonnes. Cette égalité est universelle.

<!--en:4459dcaf-->
**Proposition (égalité du rang des lignes et du rang des colonnes).** *Pour toute matrice $\mathbf{A}$, le nombre maximal de lignes linéairement indépendantes est égal au nombre maximal de colonnes linéairement indépendantes.*

<!--en:bb6e9dc3-->
**Démonstration.** Posons $r = \operatorname{rank}\mathbf{A}$ et rangeons une base de $\operatorname{col}\mathbf{A}$ dans les colonnes d'une matrice $\mathbf{G}$ de taille $m \times r$. Comme chaque colonne de $\mathbf{A}$ est combinaison linéaire des colonnes de $\mathbf{G}$, stocker les coefficients de la colonne $j$ de $\mathbf{A}$ dans la colonne $j$ d'une matrice $\mathbf{H}$ de taille $r \times n$ fournit la factorisation

<!--en:06c0e30f-->
Lisons maintenant ce même produit par lignes. La ligne $i$ de $\mathbf{A}$ vaut $\sum_k g_{ik}\,(\textrm{row } k \textrm{ of } \mathbf{H})$, de sorte que chaque ligne de $\mathbf{A}$ appartient au sous-espace engendré par les $r$ lignes de $\mathbf{H}$. Le rang des lignes de $\mathbf{A}$ est donc au plus $r$. En répétant le raisonnement pour $\mathbf{A}^\top$, dont les colonnes sont les lignes de $\mathbf{A}$, on montre que le rang des colonnes est au plus égal au rang des lignes ; les deux sont par conséquent égaux. $\blacksquare$

<!--en:a38c1a44-->
La factorisation $\mathbf{A} = \mathbf{G}\mathbf{H}$ est bien plus qu'un artifice de démonstration. Elle révèle que toute matrice de rang $r$ fait passer son entrée par un goulet d'étranglement de largeur $r$ : $\mathbf{H}$ comprime $\mathbf{x} \in \mathbb{R}^n$ en $r$ nombres, puis $\mathbf{G}$ redéploie ces $r$ nombres dans $\mathbb{R}^m$. Lorsque $r$ est très inférieur à $m$ et $n$, stocker $\mathbf{G}$ et $\mathbf{H}$ ne requiert que $r(m + n)$ paramètres au lieu de $mn$, idée maîtresse des mises à jour de faible rang de la :numref:`subsec_mdl-low-rank-updates`.

<!--en:1e9b5d6d-->
En pratique, déterminer le rang en testant des sous-ensembles de colonnes prendrait un temps exponentiel. À la main, on recourt au pivot de Gauss (que ce chapitre n'aborde pas). Les bibliothèques numériques telles que `np.linalg.matrix_rank` comptent plutôt combien de *valeurs singulières* (:numref:`sec_mdl-svd-low-rank`) dépassent une petite tolérance. Une tolérance est inévitable car le rang n'est pas une fonction continue des éléments de la matrice : une perturbation infime peut faire sauter une matrice d'un rang déficient au plein rang (:numref:`subsec_mdl-det-limits`).

<!--en:ac9be38f-->
### Inverses

<!--en:4a94a451-->
Étant donné une sortie $\mathbf{A}\mathbf{x}$, quand pouvons-nous retrouver de manière fiable l'entrée $\mathbf{x}$ ? Un *inverse* d'une matrice carrée $\mathbf{A}$ est une matrice $\mathbf{A}^{-1}$ qui annule l'effet de $\mathbf{A}$ des deux côtés :

<!--en:15deea9f-->
de sorte que $\mathbf{x} = \mathbf{A}^{-1}(\mathbf{A}\mathbf{x})$ pour toute entrée $\mathbf{x}$. Pour une matrice $2 \times 2$ d'éléments $p, q, r, s$ vérifiant $ps - qr \neq 0$, il existe une formule explicite :

<!--en:cd540cf2-->
Une multiplication rapide le confirme : multiplier $\left(\begin{smallmatrix}s & -q\\ -r & p\end{smallmatrix}\right)$ par $\mathbf{A}$ dans un ordre ou dans l'autre donne $(ps - qr)\,\mathbf{I}$, et diviser par $ps - qr$ laisse $\mathbf{I}$. La condition $ps - qr \neq 0$ est indispensable. Si $ps - qr = 0$, ce produit est la matrice nulle ; multiplier les deux membres par un inverse hypothétique $\mathbf{A}^{-1}$ imposerait $\left(\begin{smallmatrix}s & -q\\ -r & p\end{smallmatrix}\right) =
\mathbf{0}$, et donc $\mathbf{A} = \mathbf{0}$, qui n'admet manifestement aucun inverse. Nous retrouverons la quantité $ps - qr$ sous la forme d'une aire algébrique à la :numref:`subsec_mdl-parallelogram-area`. Pour notre matrice fil rouge, $ps - qr = 3 + 2 = 5$, d'où

<!--en:dae5ae27-->
Comme attendu, $\mathbf{A}^{-1}$ inverse bien l'exemple détaillé de la :numref:`subsec_mdl-column-view`.

<!--en:6affe084-->
Lorsqu'un inverse existe, il est unique. Mieux encore, tout inverse à gauche et tout inverse à droite d'une même matrice coïncident nécessairement : si $\mathbf{L}\mathbf{A} = \mathbf{I}$ et $\mathbf{A}\mathbf{X} = \mathbf{I}$, alors par associativité,

<!--en:5f4903b1-->
Quand un inverse existe-t-il dans le cas général ? Pour une matrice carrée, la réponse ne fait appel qu'au noyau et au théorème du rang, et la suite de ce chapitre s'appuie sur ce résultat plus que sur tout autre énoncé de cette section.

<!--en:4dbfadfc-->
**Proposition (matrices inversibles).** *Pour une matrice $\mathbf{A}$ de taille $n \times n$, les assertions suivantes sont équivalentes :*
(i) *$\mathbf{A}$ est inversible ;*
(ii) *les colonnes de $\mathbf{A}$ sont linéairement indépendantes ;*
(iii) *$\ker\mathbf{A} = \{\mathbf{0}\}$ ;*
(iv) *$\operatorname{rank}\mathbf{A} = n$.*

<!--en:080621ee-->
**Démonstration.** Les assertions (ii) et (iii) sont équivalentes d'après la propriété 2 de la :numref:`subsec_mdl-column-null-space`, et (iii) et (iv) sont équivalentes d'après le théorème du rang. Si $\mathbf{A}$ est inversible et $\mathbf{A}\mathbf{x} =
\mathbf{0}$, multiplier à gauche par $\mathbf{A}^{-1}$ donne $\mathbf{x} = \mathbf{A}^{-1}\mathbf{A}\mathbf{x} = \mathbf{0}$, de sorte que (i) implique (iii).

<!--en:57fd92da-->
La réciproque demande davantage de travail car nous devons construire effectivement l'inverse. D'après (iv), l'espace des colonnes est un sous-espace de dimension $n$ de $\mathbb{R}^n$, qui est nécessairement $\mathbb{R}^n$ tout entier : adjoindre un vecteur extérieur à une base de $\operatorname{col}\mathbf{A}$ produirait $n + 1$ vecteurs linéairement indépendants dans $\mathbb{R}^n$, ce qui est impossible. Tout vecteur cible de $\mathbb{R}^n$ est donc atteint. D'après (iii) et la propriété 3, deux entrées distinctes ne donnent jamais la même sortie. Nous pouvons par conséquent définir la colonne $j$ d'une matrice $\mathbf{X}$ comme l'unique solution de $\mathbf{A}\mathbf{x} =
\mathbf{e}_j$. Par construction, $\mathbf{A}\mathbf{X} = \mathbf{I}$. Pour vérifier que $\mathbf{X}$ convient aussi à gauche, prenons un vecteur quelconque $\mathbf{x} \in
\mathbb{R}^n$ : puisque $\mathbf{A}(\mathbf{X}\mathbf{A}\mathbf{x}) =
(\mathbf{A}\mathbf{X})\mathbf{A}\mathbf{x} = \mathbf{A}\mathbf{x}$ et que deux entrées distinctes n'entrent jamais en collision, nous avons nécessairement $\mathbf{X}\mathbf{A}\mathbf{x} = \mathbf{x}$. Ainsi $\mathbf{X}\mathbf{A} = \mathbf{I}$ également, et $\mathbf{X} =
\mathbf{A}^{-1}$. $\blacksquare$

<!--en:1a3131cd-->
Cela règle immédiatement le point laissé en suspens à la :numref:`subsec_mdl-orthogonal-matrices`. Pour une matrice orthogonale carrée $\mathbf{Q}$ (vérifiant $\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}$), si $\mathbf{Q}\mathbf{c} = \mathbf{0}$, alors $\mathbf{c} = \mathbf{Q}^\top\mathbf{Q}\mathbf{c} = \mathbf{0}$, d'où $\ker\mathbf{Q} = \{\mathbf{0}\}$. D'après la proposition, $\mathbf{Q}$ est inversible, son inverse à gauche $\mathbf{Q}^\top$ est nécessairement égal à $\mathbf{Q}^{-1}$ et par conséquent $\mathbf{Q}\mathbf{Q}^\top = \mathbf{I}$.

<!--en:80f54214-->
Une matrice carrée dépourvue d'inverse est dite *singulière* ; $\mathbf{B}$ en est notre exemple type. Les matrices rectangulaires n'admettent jamais d'inverse bilatère. Le rang d'une matrice $m \times n$ vaut au plus $\min(m, n)$. Lorsque $m > n$, l'espace des colonnes est de dimension au plus $n < m$, si bien que l'application n'est pas *surjective* : certaines cibles de $\mathbb{R}^m$ ne sont jamais atteintes. Lorsque $n > m$, le théorème du rang impose un noyau de dimension au moins $n - m > 0$, si bien que l'application n'est pas *injective* : des entrées distinctes entrent en collision. Remonter une application à rebours exige ces deux propriétés, et toute l'élégance de la proposition ci-dessus tient au fait que, pour une matrice carrée, l'une quelconque des deux garantit l'autre.

<!--en:80ba2e75-->
### Résolution pratique des systèmes linéaires

<!--en:93ac79a0-->
L'inverse matriciel est un outil indispensable en algèbre et dans les démonstrations, mais en calcul numérique nous ne le formons presque jamais explicitement. Lorsque vous devez résoudre $\mathbf{A}\mathbf{x} = \mathbf{b}$, utilisez `np.linalg.solve(A, b)` plutôt que `np.linalg.inv(A) @ b`.

<!--en:afc834f5-->
Il y a à cela deux raisons principales : la rapidité et l'exactitude. Premièrement, `solve` factorise une seule fois $\mathbf{A}$ en matrices triangulaires (une *factorisation LU*, qui coûte environ $n^3/3$ multiplications-additions) puis résout deux systèmes triangulaires rapides. Former explicitement $\mathbf{A}^{-1}$ coûte environ $n^3$ multiplications-additions, soit trois fois plus de travail, avant même de multiplier par $\mathbf{b}$. Deuxièmement, `solve` est *rétro-stable* : la solution calculée est la solution exacte d'un système légèrement perturbé dont les éléments ne diffèrent de ceux de $\mathbf{A}$ et $\mathbf{b}$ qu'à l'échelle de l'arrondi en virgule flottante. En conséquence, son résidu $\|\mathbf{A}\mathbf{x} - \mathbf{b}\|$ demeure de l'ordre de la précision machine multipliée par $\|\mathbf{A}\|\,\|\mathbf{x}\|$ (en norme spectrale, voir la :numref:`subsec_lin-algebra-norms`). Évaluer `inv(A) @ b` n'offre aucune garantie de ce genre ; son résidu peut être amplifié d'un facteur allant jusqu'au *nombre de conditionnement* $\kappa(\mathbf{A})$, qui mesure la proximité de $\mathbf{A}$ avec une matrice singulière (:numref:`subsec_mdl-condition-number`).

<!--en:e22b1ab1-->
La proximité d'une matrice avec la singularité est une propriété du problème lui-même et non de l'algorithme. En double précision (environ seize chiffres décimaux), les deux méthodes peuvent perdre jusqu'à environ $\log_{10}\kappa(\mathbf{A})$ chiffres significatifs d'exactitude sur la solution $\mathbf{x}$. Il s'agit d'une borne dans le pire des cas plutôt que d'une prédiction exacte pour un second membre donné ; voyons donc jusqu'où s'en approche un exemple célèbre. La *matrice de Hilbert*, d'éléments $h_{ij} = 1/(i + j - 1)$, est un cas d'école classique de matrice presque singulière. Prenons $\mathbf{x}_{\textrm{true}} = \mathbf{1}$, formons $\mathbf{b} = \mathbf{H}\mathbf{1}$ pour la matrice de Hilbert $\mathbf{H}$ de taille $10 \times 10$ et tentons de retrouver $\mathbf{x}$ par les deux approches.

<!--en:38fe2c05-->
Le nombre de conditionnement vaut $\kappa(\mathbf{H}) \approx 1.6 \cdot 10^{13}$, nous avertissant que jusqu'à treize chiffres peuvent disparaître. Comme annoncé, `solve` maintient son résidu au voisinage de la précision machine, tandis que `inv` subit un résidu supérieur d'environ onze ordres de grandeur, conformément au facteur $\kappa$. Remarquons toutefois qu'un résidu minuscule ne garantit nullement une solution précise. Les deux méthodes perdent au moins douze des seize chiffres significatifs, s'approchant de la borne du pire cas, `inv` restant pire de plus d'un ordre de grandeur.

<!--en:54f467c6-->
Les matrices creuses ajoutent une troisième raison décisive de ne jamais inverser. Une matrice d'un million par un million ne comptant que cinq millions d'éléments non nuls tient aisément en mémoire, alors que son inverse est généralement tout à fait pleine et exige environ $10^{12}$ éléments.

<!--en:9bb07281-->
## Le déterminant

<!--en:5ebbc395-->
### Aire d'un parallélogramme

<!--en:f15aecbb-->
Par quel facteur une matrice dilate-t-elle les aires ? Revenons à la
:numref:`fig_mdl-la-linear-map` : notre matrice fil rouge $\mathbf{A}$ envoie
le carré unité (d'arêtes $\mathbf{e}_1$ et $\mathbf{e}_2$, d'aire $1$) sur le
parallélogramme d'arêtes $\mathbf{a}_1 = (1, -1)$ et $\mathbf{a}_2 = (2, 3)$
et de sommets $(0, 0)$, $(1, -1)$, $(3, 2)$ et $(2, 3)$. Ce parallélogramme
s'inscrit exactement dans la boîte englobante $[0, 3] \times [-1, 3]$ d'aire
$12$. La partie inutilisée de la boîte se compose de quatre triangles
rectangles de côtés de l'angle droit $1$ et $1$, $2$ et $3$, $1$ et $1$, puis
$2$ et $3$, dont la somme des aires vaut $\tfrac12 + 3 + \tfrac12 + 3 = 7$.
Par soustraction, il reste une aire de $12 - 7 = 5$
(:numref:`fig_mdl-la-parallelogram-area`, panneau (a)). La matrice $\mathbf{A}$
multiplie donc l'aire du carré unité par $5$.

<!--en:129271ae-->
![L'image du carré unité par $\mathbf{A}$ a pour aire $5$. (a) Méthode de la boîte englobante : la boîte $[0, 3] \times [-1, 3]$ d'aire $12$ moins quatre triangles rectangles d'aire totale $7$. (b) Base fois hauteur : la base $\mathbf{a}_1 = (1, -1)$ est de longueur $\sqrt{2}$, la normale unitaire $\mathbf{n} = (1, 1)/\sqrt{2}$ lui est perpendiculaire et la hauteur de $\mathbf{a}_2 = (2, 3)$ au-dessus de la droite de base vaut $\mathbf{a}_2\cdot\mathbf{n} = 5/\sqrt{2}$.](../img/mdl-la-parallelogram-area.svg)

<!--en:c6b28fb4-->
Découper des triangles fonctionne sur une figure donnée, mais chaque nouvelle
disposition des sommets exigerait un nouveau schéma. La formule base fois
hauteur traite tous les cas d'un seul coup. Soit un parallélogramme d'arêtes
$\mathbf{u} = (p, r)$ et $\mathbf{w} = (q, s)$, les deux colonnes d'une
matrice générale $2 \times 2$. Sa base a pour longueur $\|\mathbf{u}\|$. La
rotation de $\mathbf{u}$ de $90^\circ$ dans le sens antihoraire donne
$\mathbf{R}_{90}\mathbf{u} = (-r, p)$, de sorte que

<!--en:a641a54d-->
est un vecteur unitaire perpendiculaire à la base. D'après la
:numref:`sec_mdl-geometry-linear-algebraic-ops`, la composante algébrique de
$\mathbf{w}$ le long d'un vecteur unitaire $\mathbf{n}$ est le produit scalaire
$\mathbf{w}\cdot\mathbf{n}$. Géométriquement, c'est la hauteur du
parallélogramme au-dessus de sa base, munie d'un signe : strictement positive
lorsque $\mathbf{w}$ se trouve du côté antihoraire de $\mathbf{u}$ et
strictement négative lorsqu'il se trouve du côté horaire. Multiplier la base
par la hauteur algébrique donne

<!--en:1922899e-->
Commodément, les longueurs $\|\mathbf{u}\|$ se simplifient, laissant un
polynôme épuré dans les quatre coefficients de la matrice sans disjonction de
cas sur les signes. Pour notre matrice fil rouge, $\|\mathbf{u}\| = \sqrt{2}$,
$\mathbf{n} = (1, 1)/\sqrt{2}$ et $\mathbf{w}\cdot\mathbf{n} = 5/\sqrt{2}$, ce
qui donne une aire algébrique de $5$ (panneau (b)), strictement positive car
$\mathbf{a}_2$ est situé dans le sens antihoraire par rapport à $\mathbf{a}_1$.

<!--en:de3a2cca-->
Nous définissons le *déterminant* d'une matrice $2 \times 2$ comme cette aire
algébrique de l'image du carré unité :

<!--en:0d456609-->
Sa valeur absolue $|\det\mathbf{A}|$ est le facteur par lequel l'application
dilate les aires, et son signe indique si les images de $\mathbf{e}_1$ et
$\mathbf{e}_2$ conservent leur orientation antihoraire. Pour $\mathbf{A}$, nous
obtenons $1 \cdot 3 - 2 \cdot (-1) = 5$. Échanger les deux colonnes de
$\mathbf{A}$ produit $\left(\begin{smallmatrix}2 & 1\\ 3 & -1\end{smallmatrix}\right)$,
qui engendre exactement le même parallélogramme avec ses arêtes énumérées dans
l'ordre inverse, et son déterminant change de signe pour devenir $-2 - 3 = -5$.
Pour la matrice singulière $\mathbf{B}$, nous obtenons
$2 \cdot 2 - 1 \cdot 4 = 0$ : le carré unité s'aplatit sur le segment de droite
reliant $\mathbf{0}$ à $(3, 6)$, dont l'aire est nulle.

<!--en:848ef966-->
La :numref:`fig_mdl-la-determinant` met en regard ces trois régimes : un
déterminant strictement positif préserve l'orientation, un déterminant
strictement négatif l'inverse et un déterminant nul écrase le carré.

<!--en:4a9f4d35-->
![Le déterminant vu comme aire algébrique pour les trois exemples $2 \times 2$. Le carré unité (en tirets) est envoyé sur la région engendrée par les colonnes. (a) $\mathbf{A}$, de déterminant $5$ : les colonnes conservent leur ordre antihoraire (flèche courbe). (b) $\mathbf{A}$ aux colonnes échangées, de déterminant $-5$ : le même parallélogramme avec une orientation inversée. (c) $\mathbf{B}$, de déterminant $0$ : le carré s'écrase sur un segment de la droite $y = 2x$. Le panneau (c) est tracé à une échelle réduite de moitié par rapport à (a) et (b).](../img/mdl-la-determinant.svg)

<!--en:17e36f2d-->
La formule base fois hauteur règle le cas du plan. Pour passer en dimension
$n$, il nous faut le volume algébrique d'un parallélépipède de dimension $n$.

<!--en:19deaac8-->
### Le déterminant dans le cas général

<!--en:50bf9252-->
Comment définir le volume algébrique de la boîte engendrée par $n$ colonnes
dans $\mathbb{R}^n$ ? Plutôt que d'essayer de calculer des volumes en grande
dimension en découpant des formes géométriques, nous empruntons une voie plus
nette : nous énonçons les trois propriétés géométriques que tout volume
algébrique doit vérifier, et laissons ces propriétés déterminer la formule de
manière unique. Vu comme fonction des colonnes
$\mathbf{a}_1, \ldots, \mathbf{a}_n$ d'une matrice $n \times n$, le déterminant
est :

<!--en:01dbaee4-->
1. **Multilinéaire** : linéaire par rapport à chaque colonne prise séparément
   lorsque les autres colonnes sont maintenues fixes. (Multiplier une arête
   d'une boîte par un facteur multiplie son volume par le même facteur ; écrire
   une arête comme une somme décompose le volume en conséquence.)

<!--en:e03a4d28-->
2. **Alterné** : nul dès que deux colonnes sont identiques. (Lorsque deux
   arêtes coïncident, la boîte s'écrase en une tranche de dimension inférieure
   et de volume nul.)

<!--en:956b805b-->
3. **Normalisé** : $\det \mathbf{I} = 1$. (Le cube unité a pour volume $1$.)

<!--en:b6e0b864-->
Vérifions que notre formule $ps - qr$ en dimension $2 \times 2$ satisfait ces
trois axiomes : elle est linéaire en $(p, r)$ et en $(q, s)$, s'annule dès que
$(p, r) = (q, s)$ et vaut $1$ en $\mathbf{I}$. Deux conséquences puissantes
découlent immédiatement de ces trois seuls axiomes : une règle d'échange des
colonnes et une formule explicite prouvant qu'au plus une fonction peut les
satisfaire simultanément.

<!--en:e81896dc-->
Premièrement, **échanger deux colonnes quelconques change le signe du
déterminant**. Pour le voir, plaçons $\mathbf{u} + \mathbf{w}$ dans deux
positions de colonnes et développons par multilinéarité :

<!--en:fb1d0fad-->
Le membre de gauche, le premier terme et le dernier terme possèdent tous deux
colonnes identiques, et s'annulent donc par le caractère alterné. Il reste

<!--en:1985a9c6-->
Échanger deux arêtes de la boîte inverse son orientation, tout comme nous
l'avons constaté dans le panneau (b) de la :numref:`fig_mdl-la-determinant`.

<!--en:d0745cfc-->
Deuxièmement, les trois propriétés déterminent entièrement une formule.
Décomposons chaque colonne dans la base canonique sous la forme
$\mathbf{a}_j = \sum_i a_{ij}\,\mathbf{e}_i$ et appliquons la multilinéarité
colonne par colonne. Cela transforme $\det\mathbf{A}$ en une vaste somme de
termes
$a_{i_1 1} a_{i_2 2} \cdots a_{i_n n}\, \det(\mathbf{e}_{i_1}, \ldots,
\mathbf{e}_{i_n})$, un pour chaque choix d'un indice de ligne $i_j$ dans chaque
colonne $j$. Dès que deux indices de ligne choisis sont égaux, le terme
s'annule par le caractère alterné. Lorsque les $n$ indices de ligne sont tous
distincts, la liste $\mathbf{e}_{i_1}, \ldots, \mathbf{e}_{i_n}$ n'est autre
qu'un réordonnancement des colonnes de $\mathbf{I}$, de sorte que des échanges
successifs de colonnes ramènent
$\det(\mathbf{e}_{i_1}, \ldots, \mathbf{e}_{i_n})$ à $\pm 1$.

<!--en:5410d3d0-->
Dans le cas $2 \times 2$, avec les colonnes $\mathbf{a}_1 = p\,\mathbf{e}_1 +
r\,\mathbf{e}_2$ et $\mathbf{a}_2 = q\,\mathbf{e}_1 + s\,\mathbf{e}_2$, le
développement comporte quatre termes. Les deux qui répètent un même vecteur de
base disparaissent, laissant

<!--en:6c7fa41c-->
ce qui redonne l'aire algébrique établie à la main. En général,
$\det\mathbf{A}$ est une somme signée portant sur toutes les manières de
choisir un coefficient dans chaque ligne et dans chaque colonne. En notant
$\sigma(j)$ la ligne choisie dans la colonne $j$, nous obtenons la *formule des
permutations* :

<!--en:b9681263-->
où $\sigma$ parcourt les $n!$ permutations de $\{1, \ldots, n\}$, et
$\operatorname{sgn}(\sigma) = \det(\mathbf{e}_{\sigma(1)}, \ldots,
\mathbf{e}_{\sigma(n)})$ vaut $+1$ si $\sigma$ s'obtient par un nombre pair
d'échanges et $-1$ si elle en exige un nombre impair. Puisque toute fonction
vérifiant les trois axiomes doit coïncider avec cette formule, il ne peut
exister au plus qu'un seul déterminant.

<!--en:51ea03c0-->
Nous ne démontrons pas ici l'existence dans tous ses détails. Le point délicat
est que la signature $\operatorname{sgn}(\sigma)$ est bien définie (aucune
permutation ne peut s'écrire à la fois comme composée d'un nombre pair et d'un
nombre impair d'échanges), un résultat classique que nous empruntons à
:cite:`Horn.Johnson.2012`. Une fois cette propriété de parité acquise, la
formule vérifie les trois axiomes : chaque terme contient exactement un
coefficient de chaque colonne (d'où la multilinéarité), seule la permutation
identité survit pour $\mathbf{I}$ (d'où la normalisation), et le caractère
alterné découle du même argument de parité (que nous omettons).

<!--en:2a8a6a19-->
Remarquons que la normalisation n'est intervenue qu'à la toute fin du calcul.
Cette observation nous fournit un outil plus affûté dont nous nous servirons à
la sous-section suivante : si $f$ est *n'importe quelle* fonction multilinéaire
et alternée des colonnes, la même règle d'échange et le même développement
s'appliquent, transformant chaque facteur
$f(\mathbf{e}_{\sigma(1)}, \ldots, \mathbf{e}_{\sigma(n)})$ en
$\operatorname{sgn}(\sigma)\,f(\mathbf{I})$. Par conséquent,

<!--en:4377af8b-->
En bref, toute fonction multilinéaire alternée des colonnes n'est autre qu'un
multiple scalaire du déterminant.

<!--en:17f8019e-->
Pour de petits calculs à la main, regrouper les termes de
l':eqref:`eq_mdl-det-permutation` selon la ligne choisie dans la colonne $1$
fournit le *développement suivant les cofacteurs* : chaque coefficient $a_{i1}$
multiplie le déterminant de la sous-matrice de taille $(n-1) \times (n-1)$
obtenue en supprimant la ligne $i$ et la colonne $1$, pondéré par le signe
alterné $(-1)^{i+1}$. Pour la matrice $3 \times 3$

<!--en:651fa5cf-->
le développement par rapport à la première colonne donne

<!--en:4d867e72-->
Ainsi, $\mathbf{M}$ envoie le cube unité de $\mathbb{R}^3$ sur un
parallélépipède de volume $8$.

<!--en:438e7575-->
Pour une matrice triangulaire, le déterminant se simplifie spectaculairement :
ce n'est autre que le produit des coefficients diagonaux. De toutes les règles
de calcul des déterminants, c'est celle qu'il faut retenir. Supposons
$\mathbf{U}$ triangulaire supérieure, de sorte que $u_{ij} = 0$ dès que
$i > j$. Dans la formule des permutations, un terme non nul doit prélever un
coefficient dans chaque colonne, tous sur des lignes distinctes. Dans la
colonne $1$, le seul coefficient non nul se trouve à la ligne $1$. Dans la
colonne $2$, la ligne $1$ est déjà prise et les lignes $3, \ldots, n$ sont
nulles, ce qui nous oblige à choisir la ligne $2$. En poursuivant de colonne en
colonne, seule la permutation diagonale survit, et elle nécessite zéro échange,
si bien que

<!--en:bffb2d81-->
Reprendre le même raisonnement à rebours depuis la colonne $n$ couvre les
matrices triangulaires inférieures. Mieux encore, il s'étend aux matrices par
blocs. Considérons une matrice *triangulaire supérieure par blocs*
$\left(\begin{smallmatrix}\mathbf{D}_1 & *\\ \mathbf{0} &
\mathbf{D}_2\end{smallmatrix}\right)$ dont les blocs diagonaux carrés
$\mathbf{D}_1$ et $\mathbf{D}_2$ ne sont pas nécessairement eux-mêmes
triangulaires. Tout terme non nul de la somme sur les permutations doit
prélever ses coefficients situés dans les colonnes de $\mathbf{D}_1$ parmi les
lignes de $\mathbf{D}_1$, car tout ce qui se trouve en dessous est nul. Cela
épuise toutes les lignes de $\mathbf{D}_1$, forçant les colonnes restantes à
puiser dans les lignes de $\mathbf{D}_2$ ; le bloc hors diagonale $*$
n'intervient jamais. Chaque permutation survivante se scinde en un couple de
permutations indépendantes sur les deux blocs, leurs signatures se multiplient
et la somme se factorise proprement :

<!--en:3f8d92cb-->
La :numref:`fig_mdl-la-triangular-det` met en évidence les coefficients qui
survivent dans chaque cas.

<!--en:b0f5f31c-->
![Coefficients intervenant dans le déterminant. (a) Dans une matrice triangulaire supérieure, les zéros situés sous la diagonale éliminent toutes les permutations sauf la permutation diagonale, de sorte que le déterminant est le produit des coefficients diagonaux. (b) Dans une matrice triangulaire supérieure par blocs, le bloc nul cantonne chaque permutation survivante aux blocs diagonaux $\mathbf{D}_1$ et $\mathbf{D}_2$. Les coefficients marqués $*$ n'interviennent jamais.](../img/mdl-la-triangular-det.svg)

<!--en:fb686b2e-->
Ces deux règles sont essentielles en apprentissage automatique moderne, et pas
seulement pour les calculs à la main. Un flot normalisant transforme une
variable aléatoire simple à travers un réseau de neurones inversible et doit
évaluer le log-déterminant de la matrice jacobienne du réseau à chaque étape,
car un changement de variables divise la densité de probabilité par le facteur
local de dilatation des volumes (:numref:`subsec_mdl-change-of-variables`). Les
flots sont donc conçus pour que chaque couche possède une jacobienne
triangulaire ou triangulaire par blocs : le log-déterminant se ramène alors à
une somme de $n$ logarithmes scalaires, évitant les quelque $n^3/3$
multiplications-additions requises pour une matrice quelconque.

<!--en:35df33fe-->
Une autre symétrie utile est l'invariance du déterminant par transposition :
$\det\mathbf{A}^\top = \det\mathbf{A}$. Dans la formule des permutations
appliquée à $\mathbf{A}^\top$, chaque terme s'écrit
$\operatorname{sgn}(\sigma)\prod_j a_{j\sigma(j)}$. Poser
$j = \sigma^{-1}(i)$ réécrit ce produit sous la forme
$\prod_i a_{\sigma^{-1}(i)\, i}$, qui est précisément le terme de $\mathbf{A}$
associé à la permutation réciproque $\sigma^{-1}$. Comme annuler une suite
d'échanges demande exactement le même nombre d'échanges,
$\operatorname{sgn}(\sigma^{-1}) = \operatorname{sgn}(\sigma)$. Les deux sommes
contiennent donc exactement les mêmes termes, ce qui signifie que tout énoncé
portant sur les colonnes d'un déterminant vaut tout autant pour ses lignes.

<!--en:d9c2034b-->
Avec ses $n!$ termes, la formule des permutations est un outil strictement
théorique qui n'est jamais employé numériquement au-delà de très petites
matrices. Les bibliothèques calculent les déterminants en décomposant la
matrice en facteurs triangulaires (comme dans `solve`) puis en multipliant
leurs coefficients diagonaux, tout en ajustant le signe selon les échanges de
lignes, pour un coût d'environ $n^3/3$ multiplications-additions.

<!--en:7bcbc3b1-->
### Multiplicativité

<!--en:baa6705a-->
Si $\mathbf{B}$ multiplie les aires par $\det\mathbf{B}$ et $\mathbf{A}$ les
multiplie par $\det\mathbf{A}$, alors appliquer $\mathbf{B}$ suivie de
$\mathbf{A}$ devrait multiplier les aires par le produit de ces deux facteurs.
Vérifions-le sur deux exemples. Pour notre matrice fil rouge, $\mathbf{A}^2 =
\left(\begin{smallmatrix}-1 & 8\\ -4 & 7\end{smallmatrix}\right)$, dont le
déterminant vaut $\det\mathbf{A}^2 = -7 + 32 = 25 = 5^2$. Pour la composée de
la :numref:`subsec_mdl-composition`, $\det(\mathbf{R}_{90}\mathbf{T}) = 0 \cdot
1 - (-1) \cdot 1 = 1$, ce qui concorde avec $\det\mathbf{R}_{90} \cdot \det\mathbf{T} =
1 \cdot 1$.

<!--en:b1af69b0-->
Une simple image de pavage explique pourquoi cette propriété doit être vraie en
général. Recouvrons une région quelconque du plan par un fin quadrillage de
minuscules carrés. Comme une application linéaire agit uniformément dans tout
l'espace, elle envoie chaque carré sur un parallélogramme dont l'aire vaut
$|\det\mathbf{A}|$ fois celle du carré initial. Par conséquent, une application
linéaire multiplie l'aire de *toute* figure par $|\det\mathbf{A}|$. Appliquer
$\mathbf{B}$ à une région d'aire $V$ produit une aire $|\det\mathbf{B}|\,V$, et
appliquer ensuite $\mathbf{A}$ la porte à
$|\det\mathbf{A}|\,|\det\mathbf{B}|\,V$. Comme la composée
$\mathbf{A}\mathbf{B}$ est elle-même une unique application linéaire, son
facteur d'échelle est nécessairement égal à ce produit. Grâce à la
caractérisation de la :numref:`subsec_mdl-determinant-general`, nous pouvons
transformer cette intuition en une démonstration de trois lignes qui prend
aussi en charge les signes.

<!--en:d7840a6a-->
**Proposition (multiplicativité du déterminant).** *Pour deux matrices carrées
$\mathbf{A}$ et $\mathbf{B}$ de même taille,*

<!--en:4f47ae0f-->
**Démonstration.** Fixons $\mathbf{A}$ et considérons
$D(\mathbf{B}) = \det(\mathbf{A}\mathbf{B})$ comme une fonction des colonnes de
$\mathbf{B}$. D'après la :numref:`subsec_mdl-composition`, la colonne $j$ de
$\mathbf{A}\mathbf{B}$ est $\mathbf{A}\mathbf{b}_j$. Comme $\mathbf{A}$ est
linéaire et que $\det$ est multilinéaire, $D$ est multilinéaire par rapport aux
colonnes de $\mathbf{B}$. Si deux colonnes de $\mathbf{B}$ coïncident, les
colonnes correspondantes de $\mathbf{A}\mathbf{B}$ coïncident également, de
sorte que $D(\mathbf{B}) = 0$ et que $D$ est alternée. Toute fonction
multilinéaire alternée des colonnes est un multiple scalaire du déterminant
(:numref:`subsec_mdl-determinant-general`), ce qui donne

<!--en:1260df23-->
Quatre conséquences de l':eqref:`eq_mdl-det-multiplicative` reviennent sans
cesse dans la suite de ce chapitre :

<!--en:7f4c4709-->
1. *Les déterminants commutent même lorsque les matrices ne commutent pas.*
   Comme les déterminants sont de simples scalaires, $\det(\mathbf{A}\mathbf{B}) =
   \det\mathbf{A}\,\det\mathbf{B} = \det\mathbf{B}\,\det\mathbf{A} =
   \det(\mathbf{B}\mathbf{A})$. Pour notre rotation et notre cisaillement,
   $\mathbf{R}_{90}\mathbf{T} \neq \mathbf{T}\mathbf{R}_{90}$, et pourtant les
   deux produits ont pour déterminant $1$.

<!--en:9a085680-->
2. *Invariance par similitude.* Pour toute matrice inversible $\mathbf{V}$,
   appliquer la conséquence 1 aux facteurs $\mathbf{V}\mathbf{A}$ et
   $\mathbf{V}^{-1}$ donne $\det(\mathbf{V}\mathbf{A}\mathbf{V}^{-1}) =
   \det(\mathbf{V}^{-1}\mathbf{V}\mathbf{A}) = \det\mathbf{A}$. La matrice
   $\mathbf{V}\mathbf{A}\mathbf{V}^{-1}$ représente simplement l'application
   $\mathbf{A}$ écrite dans le système de coordonnées dont les axes sont les
   colonnes de $\mathbf{V}^{-1}$, et un changement de coordonnées ne saurait
   modifier le facteur de dilatation des volumes.

<!--en:b785ed27-->
3. *Inverses.* Si $\mathbf{A}$ est inversible, poser $\mathbf{B} =
   \mathbf{A}^{-1}$ fournit $\det\mathbf{A}\,\det\mathbf{A}^{-1} =
   \det\mathbf{I} = 1$. Par conséquent, toute matrice inversible vérifie
   $\det\mathbf{A} \neq 0$ et $\det\mathbf{A}^{-1} = 1/\det\mathbf{A}$ (pour
   notre matrice fil rouge, $1/5 = 0.2$).

<!--en:e90cc334-->
4. *Matrices orthogonales.* Combiner la multiplicativité avec
   $\det\mathbf{Q}^\top = \det\mathbf{Q}$ sur $\mathbf{Q}^\top\mathbf{Q} =
   \mathbf{I}$ donne

   $$
   \det(\mathbf{Q})^2 = \det(\mathbf{Q}^\top)\det(\mathbf{Q})
    = \det(\mathbf{Q}^\top\mathbf{Q}) = \det(\mathbf{I}) = 1,
   $$

   d'où $\det\mathbf{Q} = \pm 1$. Les déplacements rigides et antidéplacements
   ne modifient jamais les volumes, et le signe distingue dans le plan les
   rotations qui préservent l'orientation ($\det = +1$) des symétries qui
   l'inversent ($\det = -1$) (:numref:`subsec_mdl-orthogonal-matrices`).

<!--en:12aa97d1-->
### Inversibilité et déterminant

<!--en:d5dc1dea-->
Le déterminant ajoute une cinquième condition équivalente au théorème
d'inversibilité de la :numref:`subsec_mdl-inverses`, et c'est la seule qui
s'exprime par un unique nombre. En dimension deux, l'équivalence est immédiate :
l'aire algébrique $ps - qr$ s'annule si et seulement si les deux colonnes sont
portées par une même droite passant par l'origine (ou si l'une d'elles vaut
$\mathbf{0}$), autrement dit si et seulement si les colonnes sont linéairement
dépendantes. Il en va de même en toute dimension.

<!--en:e980c79b-->
**Proposition (inversibilité et déterminant).** *Une matrice $\mathbf{A}$ de
taille $n \times n$ est inversible si et seulement si $\det\mathbf{A} \neq 0$.
De manière équivalente, $\det\mathbf{A} = 0$ si et seulement si les colonnes de
$\mathbf{A}$ sont linéairement dépendantes.*

<!--en:b77b5779-->
**Démonstration.** Si $\mathbf{A}$ est inversible, alors
$\det\mathbf{A}\,\det\mathbf{A}^{-1} = 1$ d'après la conséquence 3 de la
multiplicativité, donc $\det\mathbf{A} \neq 0$. Réciproquement, supposons que
$\mathbf{A}$ ne soit pas inversible. D'après la proposition de la
:numref:`subsec_mdl-inverses`, ses colonnes sont linéairement dépendantes, de
sorte que l'une d'elles est combinaison linéaire des autres :
$\mathbf{a}_j = \sum_{i \neq j} c_i\mathbf{a}_i$. En développant la colonne $j$
par multilinéarité, il vient
$\det\mathbf{A} = \sum_{i \neq j} c_i\det(\ldots, \mathbf{a}_i, \ldots)$, où
$\mathbf{a}_i$ figure désormais à la fois en position $i$ et en position $j$.
Chaque terme possède deux colonnes identiques et s'annule donc par le caractère
alterné. $\blacksquare$

<!--en:b934f937-->
Pour notre matrice fil rouge, $\det\mathbf{A} = 5 \neq 0$ certifie
l'inversibilité ; pour $\mathbf{B}$, $\det\mathbf{B} = 0$ confirme la
singularité. Gardons toutefois à l'esprit ce que ce théorème ne promet *pas* :
un déterminant non nul garantit que $\mathbf{A}^{-1}$ existe mathématiquement,
mais non qu'il soit sûr de la calculer numériquement
(:numref:`subsec_mdl-det-limits`).

<!--en:66d12e21-->
### Matrices par blocs et mises à jour de faible rang

<!--en:b05022a0-->
Bien souvent, nous connaissons déjà l'inverse d'une partie d'une matrice :
celle d'un bloc, ou celle de la matrice telle qu'elle était avant une petite
modification. Pouvons-nous la réutiliser ? La réponse provient d'une unique
étape d'élimination, effectuée sur des blocs plutôt que sur des scalaires.
Découpons une matrice carrée $\mathbf{M}$ en quatre blocs $\mathbf{M}_{11}$,
$\mathbf{M}_{12}$, $\mathbf{M}_{21}$ et $\mathbf{M}_{22}$, avec
$\mathbf{M}_{11}$ carré et inversible. Retrancher
$\mathbf{M}_{21}\mathbf{M}_{11}^{-1}$ fois la première ligne de blocs à la
seconde annule le bloc inférieur gauche, et l'opération analogue sur les
colonnes annule le bloc supérieur droit. Sous forme de produit, cela s'écrit

<!--en:bdd5a9e5-->
comme le confirme le produit des trois facteurs. La matrice $\mathbf{S}$ est le
*complément de Schur* de $\mathbf{M}_{11}$ : c'est ce qu'il reste de
$\mathbf{M}_{22}$ une fois le premier bloc éliminé. Pour notre matrice fil
rouge découpée en blocs $1 \times 1$, $\mathbf{S} = 3 - (-1) \cdot 1^{-1} \cdot 2
= 5$.

<!--en:8ef1edc6-->
Les deux facteurs extérieurs sont triangulaires avec des uns sur la diagonale,
de sorte que chacun a pour déterminant $1$. La multiplicativité et la règle des
blocs donnent alors $\det\mathbf{M} = \det\mathbf{M}_{11}\,\det\mathbf{S}$
(dans l'exemple, $1 \cdot 5$), et $\mathbf{M}$ est inversible si et seulement
si $\mathbf{S}$ l'est. On inverse chacun des facteurs extérieurs en changeant
le signe de son bloc hors diagonale. Inverser les trois facteurs dans l'ordre
inverse fournit donc

<!--en:a6773a5a-->
Le bloc inférieur droit de $\mathbf{M}^{-1}$ est tout simplement
$\mathbf{S}^{-1}$, et son bloc supérieur gauche vaut $\mathbf{M}_{11}^{-1} +
\mathbf{M}_{11}^{-1}\mathbf{M}_{12}\mathbf{S}^{-1}\mathbf{M}_{21}\mathbf{M}_{11}^{-1}$.
Rien ne nous oblige cependant à commencer par le coin supérieur gauche.
Éliminer d'abord $\mathbf{M}_{22}$ échange les rôles des blocs, et le bloc
supérieur gauche de $\mathbf{M}^{-1}$ apparaît alors comme l'inverse de l'autre
complément de Schur, $\mathbf{M}_{11} -
\mathbf{M}_{12}\mathbf{M}_{22}^{-1}\mathbf{M}_{21}$. Cette matrice réapparaît
comme covariance conditionnelle d'une loi gaussienne dans la
:numref:`subsec_mdl-mvn-conditioning`.

<!--en:6a979864-->
Les deux expressions du bloc supérieur gauche doivent coïncider, ce qui se
révèle étonnamment fructueux. Supposons que nous connaissions $\mathbf{A}^{-1}$
pour une matrice $\mathbf{A}$ de taille $n \times n$, puis que $\mathbf{A}$
soit modifiée par l'ajout d'une matrice de rang $k$, que nous écrivons
$\mathbf{U}\mathbf{W}^\top$ avec
$\mathbf{U}, \mathbf{W} \in \mathbb{R}^{n \times k}$. Choisissons les blocs
$\mathbf{M}_{11} = \mathbf{A}$, $\mathbf{M}_{12} = -\mathbf{U}$,
$\mathbf{M}_{21} = \mathbf{W}^\top$ et $\mathbf{M}_{22} = \mathbf{I}_k$. L'un
des compléments de Schur vaut alors $\mathbf{A} + \mathbf{U}\mathbf{W}^\top$,
et l'autre est la matrice $k \times k$ égale à $\mathbf{I}_k +
\mathbf{W}^\top\mathbf{A}^{-1}\mathbf{U}$. Égaler les deux blocs supérieurs
gauches fournit l'*identité de Woodbury*

<!--en:adcadb91-->
Une modification de rang $k$ apportée à une matrice modifie son inverse par une
matrice de rang au plus $k$, et déterminer cette correction ne requiert qu'une
inversion de taille $k \times k$. Lorsque $\mathbf{A}^{-1}$ est déjà connue, la
mise à jour coûte de l'ordre de $n^2k$ multiplications-additions au lieu des
$n^3$ d'une inversion complète. Lorsque $\mathbf{A}$ est diagonale, résoudre un
système associé à $\mathbf{A} + \mathbf{U}\mathbf{W}^\top$ ne coûte que de
l'ordre de $nk^2$. Les deux éliminations livrent aussi deux expressions de
$\det\mathbf{M}$, d'où $\det(\mathbf{A} + \mathbf{U}\mathbf{W}^\top)
= \det\mathbf{A}\,\det(\mathbf{I}_k +
\mathbf{W}^\top\mathbf{A}^{-1}\mathbf{U})$.
Pour $k = 1$, l'inverse intérieure se réduit à une division scalaire et
l'identité prend le nom de *formule de Sherman-Morrison* :

<!--en:303f7d9e-->
C'est grâce à cette formule qu'un ajustement par moindres carrés peut intégrer
ou retirer un exemple à la fois : chaque exemple modifie
$\mathbf{X}^\top\mathbf{X}$ par un terme de rang un. L'exercice
:exref:`ex_mdl-geometry-linear-algebraic-ops-det-rank-one-update` applique à la
fois le déterminant et l'inverse à un flot normalisant.

<!--en:0d8038f6-->
### Limites du déterminant

<!--en:2e9891f6-->
Savoir que $\det\mathbf{A} \neq 0$ nous apprend qu'une matrice est inversible,
mais ne dit rien de sa *proximité* avec un écrasement de l'espace, ni des
directions concernées. Deux exemples frappants l'illustrent par deux extrêmes
opposés. D'une part, le multiple de l'identité $0.1\,\mathbf{I}_{400}$ est une
matrice aussi bien conditionnée qu'on puisse le souhaiter, d'inverse
$10\,\mathbf{I}_{400}$, et pourtant son déterminant $10^{-400}$ est si
minuscule qu'il subit un soupassement en deçà du plus petit nombre flottant
double précision strictement positif. D'autre part, le cisaillement extrême
$\left(\begin{smallmatrix}1 & 10^8\\ 0 & 1\end{smallmatrix}\right)$ a pour
déterminant $1$, alors qu'il suffit de modifier son coefficient inférieur
gauche de seulement $10^{-8}$ pour le rendre singulier
(:exref:`ex_mdl-geometry-linear-algebraic-ops-det-near-singular`).

<!--en:ee7d19fe-->
Ci-dessous, nous calculons ces deux déterminants (en recourant à `slogdet` pour
le premier afin d'obtenir sans risque son signe et le logarithme de sa valeur
absolue) ainsi que les valeurs singulières du cisaillement. Avant d'exécuter la
cellule, devinez quel rang NumPy annoncera pour le cisaillement *non modifié*.

<!--en:7f5e9e4c-->
Comme prévu, `det` appliqué à $0.1\,\mathbf{I}_{400}$ s'annule par
soupassement en `0.0`, tandis que `slogdet` calcule sans peine
$400 \ln 0.1 \approx -921.03$. Le cisaillement non modifié a pour déterminant
$1$ et le cisaillement perturbé a pour déterminant $0$ aux erreurs d'arrondi
près, mais `matrix_rank` renvoie le rang $1$ pour *les deux*. En arithmétique
exacte, le cisaillement non modifié est de rang $2$, mais ses deux valeurs
singulières valent environ $10^8$ et $10^{-8}$. NumPy assimile toute valeur
singulière à zéro dès qu'elle passe sous le produit de la plus grande valeur
singulière par la taille de la matrice et par la précision machine, soit ici
$10^8 \cdot 2 \cdot 2.2 \cdot 10^{-16} \approx 4 \cdot
10^{-8}$. Même si les
coefficients du cisaillement sont représentés exactement en mémoire,
l'arithmétique en virgule flottante sur des nombres de l'ordre de $10^8$
introduit des erreurs d'arrondi de l'ordre de $10^{-8}$, rendant numériquement
ce cisaillement indiscernable d'une matrice singulière.

<!--en:9b1a240e-->
Un seul nombre ne peut tout simplement pas résumer la manière dont une matrice
étire et comprime l'espace selon différentes directions. Pour observer ces
directions, nous avons besoin des valeurs propres et des valeurs singulières.
Pour notre matrice fil rouge $\mathbf{A}$, les valeurs propres sont $2 \pm i$,
dont le produit vaut $5 = \det\mathbf{A}$ (:numref:`sec_mdl-eigendecompositions`),
et les valeurs singulières valent environ $3.618$ et $1.382$, dont le produit
vaut $5 = |\det\mathbf{A}|$ (:numref:`sec_mdl-svd-low-rank`). De fait, pour
toute matrice carrée, le déterminant est le produit des valeurs propres
(comptées avec multiplicité, y compris les paires complexes conjuguées), et
$|\det\mathbf{A}|$ est le produit des valeurs singulières. C'est le *rapport*
entre la plus grande et la plus petite valeur singulière, et non le
déterminant, qui mesure à quel point une matrice est proche d'écraser l'espace ;
déterminer ces facteurs directionnels constitue notre prochaine étape.

<!--en:30ac03ff-->
## Résumé

<!--en:fe527adf-->
Une matrice est une application linéaire entièrement déterminée par ses
colonnes, qui indiquent où atterrissent les axes de coordonnées canoniques, et
la multiplication matricielle n'est autre que la composition d'applications
linéaires lue de droite à gauche. La notation d'Einstein et `einsum` unifient
produits scalaires, produits matriciels, traces et contractions tensorielles
multi-axes telles que l'attention des transformeurs sous une unique règle
d'indices.

<!--en:65a75cea-->
Toute matrice $m \times n$ définit un espace des colonnes formé des sorties
atteignables et un noyau formé des entrées envoyées sur zéro, reliés par le
théorème du rang $\operatorname{rank}\mathbf{A} + \dim\ker\mathbf{A} = n$ : une
couche de taille $256 \times 784$ efface nécessairement au moins $528$
dimensions d'entrée. Pour une matrice carrée, avoir des colonnes linéairement
indépendantes, un noyau trivial, un plein rang, un déterminant non nul et une
matrice inverse sont cinq propriétés équivalentes. Le déterminant mesure le
facteur algébrique par lequel une application dilate les volumes ; il se
multiplie par composition et vaut le produit des coefficients diagonaux pour
toute matrice triangulaire. Une étape d'élimination par blocs produit le
complément de Schur, qui livre le déterminant et l'inverse d'une matrice par
blocs ainsi que, par l'identité de Woodbury, l'inverse d'une matrice après une
modification de faible rang. Néanmoins, si un déterminant non nul garantit
l'existence d'une inverse, il ne peut nous dire à quel point une matrice est
proche de la singularité, une question qui mène directement aux valeurs propres
et aux valeurs singulières.

<!--en:2294243a-->
## Exercices

<!--en:ef3b01db-->
1. **Applications préservant les angles.** Faire tourner chaque vecteur de
   plongement par une même matrice orthogonale laisse inchangées toutes les
   similarités cosinus. Cet exercice détermine toutes les applications
   linéaires possédant cette propriété.
    1. Trouvez la condition sur les colonnes d'une matrice carrée $\mathbf{A}$
       pour que $\mathbf{A}\mathbf{e}_1$ et $\mathbf{A}\mathbf{e}_2$ soient
       orthogonaux. Montrez que $\mathbf{A} = \operatorname{diag}(1, 10)$ la
       vérifie mais modifie l'angle entre $(1, 1)$ et $(1, -1)$.
    1. Supposez qu'une matrice inversible $\mathbf{A}$ préserve l'angle entre
       toute paire de vecteurs non nuls. Appliquez cette propriété aux paires
       $\mathbf{e}_i, \mathbf{e}_j$ et
       $\mathbf{e}_i + \mathbf{e}_j, \mathbf{e}_i - \mathbf{e}_j$ pour
       $i \neq j$ afin de montrer que $\mathbf{A}^\top\mathbf{A} =
       c^2\mathbf{I}$ pour un certain $c > 0$, de sorte que
       $\mathbf{A} = c\mathbf{Q}$ avec $\mathbf{Q}$ orthogonale.
       Réciproquement, montrez que toute matrice de cette forme préserve toutes
       les similarités cosinus.
    1. Supposez à présent que $\|\mathbf{A}\mathbf{x}\| = \|\mathbf{x}\|$ pour
       tout $\mathbf{x}$. Développez $\|\mathbf{x} + \mathbf{y}\|^2$ et
       $\|\mathbf{x} - \mathbf{y}\|^2$ pour montrer que $\mathbf{A}$ préserve
       tout produit scalaire, et concluez que $\mathbf{A}$ est orthogonale.
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-angle-preserving`

<!--en:a04e760e-->
1. **Rang d'un produit.** Un autoencodeur linéaire fait passer une entrée de
   dimension $d$ à travers une couche cachée de largeur $k < d$,
   $\mathbf{x} \mapsto \mathbf{W}_2\mathbf{W}_1\mathbf{x}$ avec
   $\mathbf{W}_1 \in \mathbb{R}^{k \times d}$ et
   $\mathbf{W}_2 \in \mathbb{R}^{d \times k}$.
    1. Soient $\mathbf{A}$ une matrice $m \times n$ et $\mathbf{B}$ une matrice
       $n \times p$. Montrez que l'espace des colonnes de
       $\mathbf{A}\mathbf{B}$ est inclus dans l'espace des colonnes de
       $\mathbf{A}$, et que le noyau de $\mathbf{B}$ est inclus dans le noyau
       de $\mathbf{A}\mathbf{B}$. Déduisez de la première inclusion, puis du
       théorème du rang appliqué à la seconde, que
       $\operatorname{rank}(\mathbf{A}\mathbf{B}) \le
       \min(\operatorname{rank}\mathbf{A}, \operatorname{rank}\mathbf{B})$.
    1. Concluez que $\mathbf{W}_2\mathbf{W}_1$ est de rang au plus $k$. Quelle
       est la plus petite dimension possible de son noyau ? Quelle est la plus
       grande dimension d'un sous-espace sur lequel l'autoencodeur reconstruit
       exactement toute entrée ?
    1. Construisez une matrice $2 \times 3$ et une matrice $3 \times 2$, toutes
       deux de rang deux, dont le produit $2 \times 2$ est de rang un.
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-rank-of-product`

<!--en:7cb82b50-->
1. **Matrices commutant avec une rotation.** Les produits matriciels ne
   commutent pas en général. Cet exercice détermine les exceptions pour
   $\mathbf{R}_{90}$.
    1. Trouvez toutes les matrices $\mathbf{X}$ de taille $2 \times 2$ telles
       que $\mathbf{X}\mathbf{R}_{90} = \mathbf{R}_{90}\mathbf{X}$, et montrez
       qu'elles sont de la forme
       $\left(\begin{smallmatrix}p & -q\\ q & p\end{smallmatrix}\right)
       = p\mathbf{I} + q\mathbf{R}_{90}$.
    1. En utilisant $\mathbf{R}_{90}^2 = -\mathbf{I}$, montrez que
       $(p\mathbf{I} + q\mathbf{R}_{90})(r\mathbf{I} + s\mathbf{R}_{90}) =
       (pr - qs)\,\mathbf{I} + (ps + qr)\,\mathbf{R}_{90}$, de sorte que ces
       matrices se multiplient comme les nombres complexes $p + qi$.
    1. Pour $(p, q) \neq (0, 0)$, montrez que $p\mathbf{I} + q\mathbf{R}_{90} =
       \sqrt{p^2 + q^2}\,\mathbf{R}_\phi$ pour l'angle $\phi$ vérifiant
       $(\cos\phi, \sin\phi) = (p, q)/\sqrt{p^2 + q^2}$, c'est-à-dire une
       similitude directe (rotation composée avec une homothétie). Calculez son
       déterminant et concluez qu'elle est inversible sauf si $p = q = 0$.
    1. La matrice fil rouge $\mathbf{A}$ commute-t-elle avec $\mathbf{R}_{90}$ ?
       Calculez les deux produits.
   :exlabel:`ex_mdl-linear-maps-commute-rotation`

<!--en:05419465-->
1. **Symétries de Householder.** Soient $\mathbf{u}$ un vecteur unitaire de
   $\mathbb{R}^n$ et $\mathbf{H} = \mathbf{I} - 2\mathbf{u}\mathbf{u}^\top$.
    1. Montrez que $\mathbf{H}$ est symétrique et orthogonale, que
       $\mathbf{H}\mathbf{u} = -\mathbf{u}$ et que $\mathbf{H}\mathbf{x} =
       \mathbf{x}$ pour tout $\mathbf{x}$ orthogonal à $\mathbf{u}$, de sorte
       que $\mathbf{H}$ est la symétrie orthogonale par rapport à l'hyperplan
       de normale $\mathbf{u}$.
    1. Écrivez $\mathbf{H} = \mathbf{I} - 2\mathbf{P}$ avec
       $\mathbf{P} = \mathbf{u}\mathbf{u}^\top$, et interprétez cette formule à
       l'aide de la projection sur $\mathbf{u}$ vue à la
       :numref:`sec_mdl-geometry-linear-algebraic-ops` : quel est l'effet de
       $\mathbf{x} - 2\mathbf{P}\mathbf{x}$ sur la composante de $\mathbf{x}$
       selon $\mathbf{u}$ ?
    1. Démontrez que $\det\mathbf{H} = -1$. Complétez $\mathbf{u}$ en une base
       orthonormée formant les colonnes d'une matrice orthogonale
       $\mathbf{Q} = [\mathbf{u}\
       \mathbf{q}_2 \cdots \mathbf{q}_n]$, calculez
       $\mathbf{Q}^\top\mathbf{H}\mathbf{Q}$ et utilisez la multiplicativité.
    1. Trouvez le vecteur unitaire $\mathbf{u}$ dont la symétrie associée
       envoie $(3, 4)$ sur $(5, 0)$ (indication : $\mathbf{u}$ est colinéaire à
       $(3, 4) - (5, 0)$), écrivez explicitement $\mathbf{H}$ et vérifiez que
       $\det\mathbf{H} = -1$. C'est en appliquant de telles symétries colonne
       par colonne que les bibliothèques décomposent une matrice en produit
       d'un facteur orthogonal et d'un facteur triangulaire.
   :exlabel:`ex_mdl-linear-maps-householder`

<!--en:c1a671fe-->
1. [code] **Déterminant et quasi-singularité.** Une matrice carrée est
   inversible si et seulement si son déterminant est non nul. Dans quelle
   mesure l'ordre de grandeur du déterminant indique-t-il à quel point une
   matrice est proche d'être singulière ?
    1. Utilisez la multilinéarité pour démontrer que $\det(c\mathbf{A}) =
       c^n\det\mathbf{A}$ pour une matrice $\mathbf{A}$ de taille $n \times n$
       et un scalaire $c$, puis vérifiez cette identité en code sur la matrice
       $\mathbf{M}$ de l':eqref:`eq_mdl-det-3x3` avec $c = 2$.
    1. Tirez aléatoirement une matrice triangulaire inférieure $n \times n$ à
       coefficients gaussiens centrés réduits indépendants sur et sous la
       diagonale, pour $n = 20$, $100$ et $1000$. Comparez le logarithme
       renvoyé par `np.linalg.slogdet` avec la somme des logarithmes des
       valeurs absolues des coefficients diagonaux, que la règle des matrices
       triangulaires rend exacte aux erreurs d'arrondi près. À partir de quel
       $n$ les deux valeurs divergent-elles, et de combien pour $n = 1000$ ?
       Calculez `np.linalg.cond` pour $n = 20$ et $n = 100$, puis expliquez
       cet échec. (La routine ignore que la matrice est triangulaire : elle la
       factorise avec échanges de lignes, comme n'importe quelle autre
       matrice.)
    1. Le cours affirme qu'une variation de $10^{-8}$ du coefficient inférieur
       gauche rend singulier le cisaillement
       $\left(\begin{smallmatrix}1 & 10^8\\ 0 &
       1\end{smallmatrix}\right)$.
       Vérifiez-le et montrez qu'aucune modification plus petite portant sur un
       seul coefficient n'y parvient.
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-det-near-singular`

<!--en:054f5081-->
1. **Déterminant d'une mise à jour de rang un.** ● Un *flot planaire*
   :cite:`rezende2015variational` transforme $\mathbf{z} \in \mathbb{R}^d$ selon
   $f(\mathbf{z}) = \mathbf{z} + \mathbf{u}\,h(\mathbf{w}\cdot\mathbf{z} + b)$
   pour des vecteurs $\mathbf{u}, \mathbf{w}$, un scalaire $b$ et une non-linéarité
   scalaire $h$. Calculer la densité de $f(\mathbf{z})$ requiert le déterminant
   de la jacobienne
   $\mathbf{I} + h'(\mathbf{w}\cdot\mathbf{z} + b)\,\mathbf{u}\mathbf{w}^\top$.
    1. Utilisez la multilinéarité et le caractère alterné pour montrer que
       $\det(\mathbf{u}\mathbf{w}^\top) = 0$ pour toute matrice $n \times n$
       avec $n \ge 2$.
    1. Vérifiez les deux factorisations
       $$\begin{aligned}\begin{bmatrix}\mathbf{I} & -\mathbf{u}\\ \mathbf{w}^\top & 1\end{bmatrix} &= \begin{bmatrix}\mathbf{I} & \mathbf{0}\\ \mathbf{w}^\top & 1\end{bmatrix}\begin{bmatrix}\mathbf{I} & -\mathbf{u}\\ \mathbf{0}^\top & 1 + \mathbf{w}\cdot\mathbf{u}\end{bmatrix} \\ &= \begin{bmatrix}\mathbf{I} & -\mathbf{u}\\ \mathbf{0}^\top & 1\end{bmatrix}\begin{bmatrix}\mathbf{I} + \mathbf{u}\mathbf{w}^\top & \mathbf{0}\\ \mathbf{w}^\top & 1\end{bmatrix}.\end{aligned}$$
       Utilisez la formule des permutations de l':eqref:`eq_mdl-det-permutation`
       pour montrer qu'une matrice dont la dernière colonne est
       $\mathbf{e}_{n+1}$ a même déterminant que son bloc supérieur gauche de
       taille $n \times n$. Déduisez-en
       $\det(\mathbf{I} + \mathbf{u}\mathbf{w}^\top) = 1 + \mathbf{w}\cdot\mathbf{u}$
       à partir de l':eqref:`eq_mdl-det-multiplicative` et de la règle des
       matrices triangulaires.
    1. Écrivez le logarithme de la valeur absolue du déterminant jacobien d'un
       flot planaire et comparez le coût de son évaluation à celui d'un
       déterminant général de taille $d \times d$. Pour $h = \tanh$, quelles
       valeurs de $\mathbf{u}\cdot\mathbf{w}$ maintiennent la jacobienne
       inversible en tout point $\mathbf{z}$ ?
    1. Utilisez la formule de Sherman-Morrison de l':eqref:`eq_mdl-sherman-morrison`
       pour écrire l'inverse de la jacobienne
       $\mathbf{I} + c\,\mathbf{u}\mathbf{w}^\top$, où
       $c = h'(\mathbf{w}\cdot\mathbf{z} + b)$. Vérifiez que la formule cesse
       d'être valide exactement pour les valeurs de $c$ qui annulent le
       déterminant, et comptez le nombre de multiplications-additions
       nécessaires pour appliquer cette inverse à un vecteur. L'inverse de la
       jacobienne n'inverse pas $f$ elle-même : montrez que retrouver
       $\mathbf{z}$ à partir de $f(\mathbf{z})$ se ramène à résoudre une unique
       équation scalaire en $\mathbf{w}\cdot\mathbf{z}$.
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-det-rank-one-update`

<!--en:55a1533f-->
1. [code] **Sommation d'Einstein pour l'attention.** Soient les tenseurs de
   requêtes, de clés et de valeurs de formes respectives
   $(n_b, n_h, n_q, d_h)$, $(n_b, n_h, n_k, d_h)$ et $(n_b, n_h, n_k, d_h)$.
    1. Écrivez les chaînes `einsum` calculant les scores $s_{bhit} = \sum_j
       q_{bhij}k_{bhtj}$ et la somme pondérée des valeurs $o_{bhij} =
       \sum_t p_{bhit}\,v_{bhtj}$, où $p_{bhit}$ désignent les poids
       d'attention, puis vérifiez les deux résultats par comparaison avec `@`
       combiné à `swapaxes`.
    1. Comptez les multiplications-additions de chaque contraction sous forme
       de produit des dimensions. Comparez-les au nombre de
       multiplications-additions requis pour appliquer une application linéaire
       $d_h \times d_h$ à chaque requête, et déterminez le nombre de clés $n_k$
       au-delà duquel le calcul des scores devient plus coûteux.
    1. Écrivez $\operatorname{tr}(\mathbf{A}^\top\mathbf{A})$,
       $\operatorname{tr}(\mathbf{A}\mathbf{A}^\top)$ et $\sum_{ij}
       a_{ij}^2$ sous la forme d'un appel `einsum` chacun pour une matrice
       aléatoire $3 \times 5$, et vérifiez qu'ils coïncident. Laquelle des deux
       égalités est un cas particulier de l':eqref:`eq_mdl-trace-cyclic`, et
       pourquoi l'autre est-elle vérifiée ?
   :exlabel:`ex_mdl-linear-maps-einsum-attention`

<!--en:883f609c-->
[Discussions](https://d2l.discourse.group/t/36855)

<!--en:3a462572-->
Les matrices comme applications linéaires<br>**géométrie des colonnes · composition et einsum · théorème du rang · inversibilité · déterminants et mise à l'échelle des volumes**

<!--en:2ccd0091-->
::: {.slide title="Quand une couche linéaire détruit-elle de l'information ?"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:a4515305-->
- **Des lignes aux colonnes :** lire $\mathbf{A}\mathbf{x}$ par lignes montre $m$ tests d'hyperplans, tandis que lire par colonnes montre où atterrissent les axes de coordonnées d'entrée.

<!--en:7dd06f83-->
- **Goulets d'étranglement dimensionnels :** une couche Fashion-MNIST $256 \times 784$ produit moins de nombres qu'elle n'en reçoit, écrasant au moins $784 - 256 = 528$ directions sur zéro.

<!--en:f88f65a6-->
- **Inversible ou singulière :** la matrice fil rouge $\mathbf{A} = \left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$ est réversible, tandis que $\mathbf{B} = \left(\begin{smallmatrix}2&1\\4&2\end{smallmatrix}\right)$ fusionne $(1, 1)$ et $(0, 3)$ sur $(3, 6)$.

<!--en:7a50eed7-->
::: {.slide title="Les colonnes sont les images des axes de coordonnées"}

<!--en:7378b465-->
[Géométrie des colonnes]{.kicker}

<!--en:c95d81c5-->
- **Action sur les vecteurs de base :** écrire $\mathbf{x} = x\mathbf{e}_1 + y\mathbf{e}_2$ montre que $\mathbf{A}\mathbf{x}$ est une combinaison pondérée des colonnes de $\mathbf{A}$ :
  $$\mathbf{A}\mathbf{x} = x\,\mathbf{A}\mathbf{e}_1 + y\,\mathbf{A}\mathbf{e}_2$$

<!--en:5c606fcd-->
- **Matrice fil rouge $\mathbf{A}$ :** la colonne 1 vaut $\mathbf{A}\mathbf{e}_1 = (1, -1)$ et la colonne 2 vaut $\mathbf{A}\mathbf{e}_2 = (2, 3)$, donc $\mathbf{v} = (2, -1)$ a pour image $2(1, -1) - (2, 3) = (0, -5)$.

<!--en:f7483625-->
- **Préservation du quadrillage :** comme $\mathbf{A}(\alpha\mathbf{x} + \beta\mathbf{y}) = \alpha\mathbf{A}\mathbf{x} + \beta\mathbf{A}\mathbf{y}$, les droites restent des droites, l'origine reste fixe ($\mathbf{A}\mathbf{0} = \mathbf{0}$) et le carré unité est envoyé sur un parallélogramme.

<!--en:6856f3c0-->
::: {.slide title="Six actions géométriques sur le carré unité"}

<!--en:0dc7da6f-->
[Galerie d'applications linéaires]{.kicker}

<!--en:0e50d297-->
- **Applications de plein rang ou de rang déficient :** changement d'échelle, rotation $\mathbf{R}_{90} = \left(\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right)$, cisaillement $\mathbf{T} = \left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$ et réflexion envoient le carré unité sur un parallélogramme 2D, tandis que la projection (e) et les colonnes liées (f) écrasent tout le plan sur une droite 1D.

<!--en:cde0f5df-->
- **Couches affines ($\mathbf{W}\mathbf{x} + \mathbf{b}$) :** une translation par un biais non nul déplace l'origine ($\mathbf{0} \mapsto \mathbf{b}$), faisant d'une couche affine une application linéaire suivie d'un décalage.

<!--en:92d5d6a9-->
::: {.slide title="La multiplication matricielle correspond à la composition"}

<!--en:bfe139b3-->
[Composition]{.kicker}

<!--en:997c5c2b-->
- **Composition de droite à gauche :** appliquer d'abord $\mathbf{B}$ puis $\mathbf{A}$ à $\mathbf{v}$ équivaut à appliquer le produit $\mathbf{A}\mathbf{B}$, dont la $j$-ième colonne est $\mathbf{A}\mathbf{b}_j$ :
  $$\bigl(\mathbf{A}(\mathbf{B}\mathbf{v})\bigr)_i = \sum_k \Bigl(\sum_j a_{ij} b_{jk}\Bigr) v_k = \bigl((\mathbf{A}\mathbf{B})\mathbf{v}\bigr)_i$$

<!--en:1c505a47-->
- **L'ordre compte ($\mathbf{R}_{90}\mathbf{T} \neq \mathbf{T}\mathbf{R}_{90}$) :** cisailler puis tourner envoie $\mathbf{e}_1 \mapsto (0, 1)$, tandis que tourner puis cisailler envoie $\mathbf{e}_1 \mapsto (1, 1)$.

<!--en:3dc4cd27-->
- **Associativité :** $(\mathbf{A}\mathbf{B})\mathbf{C} = \mathbf{A}(\mathbf{B}\mathbf{C})$ découle automatiquement de l'associativité de la composition des fonctions.

<!--en:de1a609b-->
::: {.slide title="Les matrices orthogonales préservent longueurs et angles"}

<!--en:06b2e4b5-->
[Déplacements rigides]{.kicker}

<!--en:a4cbebd2-->
- **Colonnes orthonormées ($\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}$) :** une matrice carrée $\mathbf{Q}$ préserve les produits scalaires $(\mathbf{Q}\mathbf{x})\cdot(\mathbf{Q}\mathbf{y}) = \mathbf{x}^\top\mathbf{Q}^\top\mathbf{Q}\mathbf{y} = \mathbf{x}\cdot\mathbf{y}$, les longueurs et les angles.

<!--en:a02cd1ee-->
- **Inverse bilatère ($\mathbf{Q}^{-1} = \mathbf{Q}^\top$) :** dans $\mathbb{R}^2$, seules les rotations $\mathbf{R}_\phi$ et les réflexions sont orthogonales.

<!--en:d8d9bdc3-->
- **L'égalité des longueurs est essentielle :** $\operatorname{diag}(1, 10)$ a des colonnes perpendiculaires mais déforme $90^\circ$ en $169^\circ$.

<!--en:ce3a1bc9-->
::: {.slide title="La sommation d'Einstein unifie les contractions tensorielles"}

<!--en:a85bae55-->
[Notation indicielle]{.kicker}

<!--en:c58ab825-->
- **Une règle unique pour chaque produit :** multiplier les éléments et sommer sur les indices omis après `->`.

<!--en:ceabed54-->
- **Invariance cyclique de la trace :** $\operatorname{tr}(\mathbf{A}\mathbf{B}) = \sum_{i,j} a_{ij}b_{ji} = \operatorname{tr}(\mathbf{B}\mathbf{A})$, d'où $\operatorname{tr}(\mathbf{V}\mathbf{A}\mathbf{V}^{-1}) = \operatorname{tr}(\mathbf{A})$.

<!--en:303d5503-->
::: {.slide title="Contractions d'attention multi-têtes avec einsum"}

<!--en:1a9930ea-->
[Notation indicielle en pratique]{.kicker}

<!--en:5bfc4938-->
- **Axes conservés et axes sommés :** `'bhij,bhtj->bhit'` conserve le lot $b$, la tête $h$, la requête $i$ et la clé $t$, et somme sur la largeur de caractéristiques $j$.

<!--en:a865184c-->
- **Piège de l'ordre de contraction :** évaluer $\mathbf{A}(\mathbf{B}\mathbf{v})$ demande $2n^2$ opérations contre $n^3$ pour $(\mathbf{A}\mathbf{B})\mathbf{v}$.

<!--en:9fa0b371-->
::: {.slide title="Espace des colonnes et noyau d'une matrice"}

<!--en:43a8f470-->
[Sous-espaces fondamentaux]{.kicker}

<!--en:5dac562f-->
- **Espace des colonnes ($\operatorname{col}\mathbf{A} \subseteq \mathbb{R}^m$) :** le sous-espace engendré par les colonnes de $\mathbf{A}$, soit exactement l'ensemble des sorties atteignables $\{\mathbf{A}\mathbf{x} : \mathbf{x} \in \mathbb{R}^n\}$.

<!--en:fffa38c6-->
- **Espace nul ou noyau ($\ker\mathbf{A} \subseteq \mathbb{R}^n$) :** le sous-espace des entrées écrasées sur zéro, $\{\mathbf{x} \in \mathbb{R}^n : \mathbf{A}\mathbf{x} = \mathbf{0}\}$, formé de tous les vecteurs orthogonaux à chaque ligne de $\mathbf{A}$.

<!--en:9562901d-->
- **Exemple singulier $\mathbf{B} = \left(\begin{smallmatrix}2&1\\4&2\end{smallmatrix}\right)$ :** comme $\mathbf{b}_1 = 2\mathbf{b}_2$, $\operatorname{col}\mathbf{B}$ est la droite $y = 2x$ et $\ker\mathbf{B}$ est la droite passant par $(1, -2)$ ; les entrées $(1, 1)$ et $(0, 3)$ diffèrent de $(1, -2)$ et entrent en collision en $(3, 6)$.

<!--en:4f686ff0-->
::: {.slide title="Le théorème du rang : conservation de la dimension"}

<!--en:dcd9166e-->
[Rang et dimension]{.kicker}

<!--en:510fc8af-->
- **Conservation de la dimension :** pour toute matrice $\mathbf{A} \in \mathbb{R}^{m \times n}$, $\operatorname{rank}\mathbf{A} + \dim\ker\mathbf{A} = n$.

<!--en:0daece81-->
- **Démonstration par théorème de la base incomplète :** compléter une base $\mathbf{w}_1, \ldots, \mathbf{w}_k$ de $\ker\mathbf{A}$ par $\mathbf{u}_1, \ldots, \mathbf{u}_{n-k}$ fournit des images indépendantes $\mathbf{A}\mathbf{u}_i$ qui engendrent $\operatorname{col}\mathbf{A}$.

<!--en:0fe5068b-->
- **Couches à goulet d'étranglement :** une couche $256 \times 784$ vérifie $\operatorname{rank}\mathbf{A} \le 256$, ce qui impose $\dim\ker\mathbf{A} \ge 528$.

<!--en:feed87e7-->
::: {.slide title="Égalité des rangs lignes-colonnes et facteurs de goulet d'étranglement"}

<!--en:68730bc0-->
[Rang et goulets d'étranglement]{.kicker}

<!--en:666c3ae6-->
- **Factorisation de rang $r$ ($\mathbf{A} = \mathbf{G}\mathbf{H}$) :** $\mathbf{G} \in \mathbb{R}^{m \times r}$ contient une base de l'espace des colonnes et $\mathbf{H} \in \mathbb{R}^{r \times n}$ contient les coefficients dans une base de l'espace des lignes, démontrant l'égalité du rang des lignes et du rang des colonnes.

<!--en:da617ab1-->
- **Stockage de faible rang :** $\mathbf{G}\mathbf{H}$ stocke $r(m+n)$ nombres au lieu de $mn$.

<!--en:a677fb01-->
::: {.slide title="Inverses matriciels et formule explicite 2×2"}

<!--en:f61c5022-->
[Inversibilité]{.kicker}

<!--en:2a2425ac-->
- **Inverse bilatère ($\mathbf{A}^{-1}\mathbf{A} = \mathbf{A}\mathbf{A}^{-1} = \mathbf{I}$) :** retrouve de façon unique les entrées via $\mathbf{x} = \mathbf{A}^{-1}(\mathbf{A}\mathbf{x})$.

<!--en:3803a2fc-->
- **Règle explicite $2 \times 2$ :** lorsque $ps - qr \neq 0$, $\mathbf{A}^{-1} = \frac{1}{ps - qr}\left(\begin{smallmatrix}s & -q \\ -r & p\end{smallmatrix}\right)$.

<!--en:2273acbd-->
- **Matrice fil rouge $\mathbf{A}$ :** $ps - qr = 5$ donne $\mathbf{A}^{-1} = \frac{1}{5}\left(\begin{smallmatrix}3&-2\\1&1\end{smallmatrix}\right)$, envoyant $(0, -5) \mapsto (2, -1)$.

<!--en:c0c943b4-->
::: {.slide title="Théorème des matrices inversibles pour les applications carrées"}

<!--en:f61c5022-2-->
[Inversibilité]{.kicker}

<!--en:67096cfd-->
Pour une matrice carrée $\mathbf{A}$ de taille $n \times n$, être injective et être surjective sur $\mathbb{R}^n$ sont deux propriétés équivalentes, reliant toutes les conditions sur les sous-espaces :

<!--en:41657c37-->
**Proposition (matrices inversibles).** Pour une matrice $\mathbf{A}$ de taille $n \times n$, les assertions suivantes sont équivalentes :
(i) $\mathbf{A}$ est inversible ; (ii) les colonnes de $\mathbf{A}$ sont linéairement indépendantes ; (iii) $\ker\mathbf{A} = \{\mathbf{0}\}$ ; (iv) $\operatorname{rank}\mathbf{A} = n$.

<!--en:b4af9dcc-->
- **Construire $\mathbf{A}^{-1}$ colonne par colonne :** lorsque $\operatorname{rank}\mathbf{A} = n$, $\operatorname{col}\mathbf{A} = \mathbb{R}^n$ et $\ker\mathbf{A} = \{\mathbf{0}\}$, donc $\mathbf{A}\mathbf{x} = \mathbf{e}_j$ admet une solution unique $\mathbf{x}_j$ pour chaque axe ; assembler $\mathbf{X} = [\mathbf{x}_1 \cdots \mathbf{x}_n]$ donne $\mathbf{A}\mathbf{X} = \mathbf{I}$ et $\mathbf{X}\mathbf{A} = \mathbf{I}$.

<!--en:75e16ae6-->
- **Pourquoi une matrice rectangulaire n'a pas d'inverse bilatère :** si $m > n$ (matrice haute), $\operatorname{rank}\mathbf{A} \le n < m$ donc l'application n'est jamais surjective ; si $n > m$ (matrice large), $\dim\ker\mathbf{A} \ge n - m > 0$ donc des entrées distinctes entrent toujours en collision.

<!--en:f6ba87ed-->
::: {.slide title="Règle numérique : résoudre les systèmes linéaires sans inverser"}

<!--en:23e7d6f0-->
[Algèbre linéaire numérique]{.kicker}

<!--en:6014bc63-->
- **Rapidité et rétro-stabilité :** `np.linalg.solve(A, b)` factorise $\mathbf{A}$ par décomposition LU en $\sim n^3/3$ opérations et garantit un résidu $\|\mathbf{A}\hat{\mathbf{x}} - \mathbf{b}\|$ à la précision machine, tandis que `np.linalg.inv(A) @ b` coûte $\sim n^3$ opérations et gonfle le résidu d'un facteur pouvant atteindre $\kappa(\mathbf{A})$ :

<!--en:bf2bbb4a-->
**Conditionnement et stabilité :** sur la matrice de Hilbert $10 \times 10$ mal conditionnée ($\kappa \approx 1.6 \times 10^{13}$), `solve` atteint un résidu en $10^{-16}$ alors que `inv` laisse un résidu en $10^{-5}$ ; de plus, pour les matrices creuses, `inv` détruit la structure creuse en saturant la mémoire d'éléments pleins.

<!--en:ba3adce1-->
::: {.slide title="Le déterminant 2×2 comme aire algébrique du parallélogramme"}

<!--en:a2f35155-->
[Le déterminant]{.kicker}

<!--en:f86ef4d2-->
- **Base fois hauteur algébrique :** pour des colonnes $\mathbf{u} = (p, r)$ et $\mathbf{w} = (q, s)$, tourner $\mathbf{u}$ de $+90^\circ$ donne la normale unitaire $\mathbf{n} = (-r, p)/\|\mathbf{u}\|$.

<!--en:4928f5e1-->
- **Simplification exacte des longueurs :** projeter $\mathbf{w}$ sur $\mathbf{n}$ donne la hauteur algébrique, d'où l'aire :
  $$\det\begin{bmatrix}p & q \\ r & s\end{bmatrix} = \|\mathbf{u}\|(\mathbf{w}\cdot\mathbf{n}) = ps - qr$$

<!--en:1410ea70-->
- **Matrice fil rouge ($\det\mathbf{A} = 5$) :** boîte englobante $12$ moins triangles rectangles extérieurs $7$ donne $5$, en accord avec $1(3) - 2(-1) = 5$.

<!--en:d63303c8-->
::: {.slide title="Signe d'orientation et écrasement du volume"}

<!--en:fd5c72fe-->
[Régimes géométriques]{.kicker}

<!--en:5e7fd4a8-->
- **Trois régimes géométriques :** $|\det\mathbf{A}|$ est le facteur d'échelle des aires ; $\det > 0$ conserve l'orientation trigonométrique (a), $\det < 0$ renverse l'orientation lors de l'échange des colonnes (b) et $\det = 0$ écrase le carré sur un segment d'aire nulle (c).

<!--en:fd5eae36-->
::: {.slide title="Trois axiomes définissent le déterminant en dimension n"}

<!--en:ca855df1-->
[Déterminant général]{.kicker}

<!--en:db49ba99-->
- **1. Multilinéaire par rapport à chaque colonne :** dilater ou additionner dans la colonne $j$ dilate ou additionne le volume algébrique.

<!--en:8598049d-->
- **2. Alterné ($\det = 0$ pour deux colonnes égales) :** des colonnes confondues aplatissent le parallélotope ; échanger deux colonnes change le signe.

<!--en:b22da505-->
- **3. Normalisé ($\det\mathbf{I} = 1$) :** impose de manière unique la somme sur les $n!$ permutations $\det\mathbf{A} = \sum_\sigma \operatorname{sgn}(\sigma)\prod_j a_{\sigma(j)j}$.

<!--en:da3abd08-->
::: {.slide title="Matrices triangulaires, règles par blocs et cofacteurs"}

<!--en:7b3213d5-->
[Calcul des déterminants]{.kicker}

<!--en:21a305e5-->
- **Raccourci triangulaire :** seule l'identité $\sigma(j) = j$ évite les zéros, d'où $\det\mathbf{U} = \prod_i u_{ii}$ et $\det\left(\begin{smallmatrix}\mathbf{D}_1 & * \\ \mathbf{0} & \mathbf{D}_2\end{smallmatrix}\right) = \det\mathbf{D}_1\det\mathbf{D}_2$.

<!--en:41328772-->
- **Symétrie par transposition :** $\det\mathbf{A}^\top = \det\mathbf{A}$.

<!--en:70de0145-->
- **Flots normalisants :** des jacobiennes triangulaires ramènent $\log|\det\mathbf{J}| = \sum_i \log|J_{ii}|$ à une somme en $O(d)$ au lieu de $O(d^3)$.

<!--en:3f46eb86-->
::: {.slide title="Multiplicativité : facteurs d'échelle des volumes par composition"}

<!--en:17bc2979-->
[Multiplicativité]{.kicker}

<!--en:b86c4527-->
- **Multiplicativité ($\det(\mathbf{A}\mathbf{B}) = \det\mathbf{A}\det\mathbf{B}$) :** $D(\mathbf{B}) = \det(\mathbf{A}\mathbf{B})$ est multilinéaire et alternée par rapport aux colonnes de $\mathbf{B}$, d'où $D(\mathbf{B}) = D(\mathbf{I})\det\mathbf{B}$.

<!--en:453372a8-->
- **Corollaires clés :** commutativité scalaire $\det(\mathbf{A}\mathbf{B}) = \det(\mathbf{B}\mathbf{A})$, invariance par similitude $\det(\mathbf{V}\mathbf{A}\mathbf{V}^{-1}) = \det\mathbf{A}$, $\det(\mathbf{A}^{-1}) = 1/\det\mathbf{A}$ et $\det\mathbf{Q} = \pm 1$.

<!--en:c27bee65-->
::: {.slide title="Critère d'inversibilité : det A ≠ 0"}

<!--en:49dee9dc-->
[Inversibilité et volume]{.kicker}

<!--en:2639c398-->
**Proposition (inversibilité par le déterminant).** Une matrice $\mathbf{A}$ de taille $n \times n$ est inversible si et seulement si $\det\mathbf{A} \neq 0$. De manière équivalente, $\det\mathbf{A} = 0$ si et seulement si les colonnes de $\mathbf{A}$ sont linéairement dépendantes.

<!--en:70050730-->
- **Démonstration (double implication) :**
  - Si $\mathbf{A}$ est inversible, $\det(\mathbf{A})\det(\mathbf{A}^{-1}) = \det\mathbf{I} = 1$, ce qui rend $\det\mathbf{A} = 0$ impossible.
  - Si $\mathbf{A}$ n'est pas inversible, l'une des colonnes est combinaison linéaire des autres, $\mathbf{a}_j = \sum_{i \neq j} c_i \mathbf{a}_i$ ; développer la colonne $j$ par multilinéarité produit une somme de déterminants ayant chacun deux colonnes identiques $\mathbf{a}_i$, donc tous nuls.

<!--en:74baa303-->
- **Cinq équivalences unifiées pour les matrices $n \times n$ :** inversible $\iff$ colonnes indépendantes $\iff$ $\ker\mathbf{A} = \{\mathbf{0}\}$ $\iff$ $\operatorname{rank}\mathbf{A} = n$ $\iff$ $\det\mathbf{A} \neq 0$.

<!--en:3db4b4b5-->
::: {.slide title="Pourquoi la taille du déterminant ne mesure pas le conditionnement"}

<!--en:a6dc8563-->
[Pièges numériques]{.kicker}

<!--en:4503e8cf-->
- **Deux modes de défaillance opposés :** un déterminant minuscule ne signifie pas nécessairement que la matrice est presque singulière, et $\det = 1$ ne garantit pas qu'elle soit bien conditionnée :

<!--en:53e7fd3c-->
- **Soupassement contre mauvais conditionnement :** $0.1\,\mathbf{I}_{400}$ est parfaitement conditionnée ($\kappa = 1$, inverse $10\,\mathbf{I}_{400}$) alors que `det` subit un soupassement vers `0.0` ($10^{-400}$, nécessitant `slogdet`), tandis que le cisaillement extrême $\left(\begin{smallmatrix}1&10^8\\0&1\end{smallmatrix}\right)$ vérifie $\det = 1$ avec des valeurs singulières $10^8$ et $10^{-8}$, à seulement $10^{-8}$ de la singularité.

<!--en:281d13cb-->
::: {.slide title="Aperçu : valeurs propres et valeurs singulières"}

<!--en:84a4f31e-->
[Perspectives]{.kicker}

<!--en:bd5b86d1-->
- **Pourquoi un seul scalaire ne suffit pas :** le déterminant regroupe les étirements directionnels le long des $n$ dimensions en un unique produit, masquant si la matrice dilate tous les axes uniformément ou écrase un axe tout en en faisant exploser un autre.

<!--en:6919740e-->
- **Matrice fil rouge $\mathbf{A} = \left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$ :**
  - Ses valeurs propres sont $\lambda_{1,2} = 2 \pm i$, dont le produit vaut $(2+i)(2-i) = 5 = \det\mathbf{A}$ (§{sec_mdl-eigendecompositions}).
  - Ses valeurs singulières sont $\sigma_1 \approx 3.618$ et $\sigma_2 \approx 1.382$, dont le produit vaut $3.618 \times 1.382 = 5 = |\det\mathbf{A}|$ (§{sec_mdl-svd-low-rank}).

<!--en:d5ad3b48-->
- **Véritable proximité de la singularité :** le rapport $\kappa(\mathbf{A}) = \sigma_1/\sigma_n$, et non $\det\mathbf{A}$, mesure à quel point une matrice est proche d'écraser l'espace.

<!--en:bb2516b3-->
::: {.slide title="Vérification des acquis : applications linéaires, rang et déterminants"}

<!--en:26a317d8-->
[Vérification des acquis]{.kicker}

<!--en:104562fe-->
1. **Test de commutativité :** la matrice $\mathbf{D} = \operatorname{diag}(2, 1)$ et la rotation de $90^\circ$ notée $\mathbf{R}_{90} = \left(\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right)$ commutent-elles ? Tester les deux produits sur $\mathbf{e}_1 = (1, 0)$.

<!--en:1dff751f-->
2. **Théorème du rang en pratique :** pour $\mathbf{M} = \left(\begin{smallmatrix}1&1\\2&2\end{smallmatrix}\right)$, quels sont son espace des colonnes, un vecteur de base de son noyau, son rang et son déterminant ?

<!--en:099cff9e-->
3. **Goulot d'étranglement d'un autoencodeur :** un autoencodeur linéaire $\mathbf{W}_2\mathbf{W}_1$ envoie $\mathbb{R}^{100} \to \mathbb{R}^{16} \to \mathbb{R}^{100}$. Quelle est la dimension minimale possible de $\ker(\mathbf{W}_2\mathbf{W}_1)$ ?

<!--en:7cbf5152-->
**Réponses :**
**1.** Non : $\mathbf{R}_{90}\mathbf{D}\mathbf{e}_1 = \mathbf{R}_{90}(2, 0) = (0, 2)$, tandis que $\mathbf{D}\mathbf{R}_{90}\mathbf{e}_1 = \mathbf{D}(0, 1) = (0, 1)$.
**2.** Les deux colonnes valent $(1, 2)$, donc $\operatorname{col}\mathbf{M}$ est la droite $y = 2x$, $\ker\mathbf{M} = \operatorname{span}\{(1, -1)\}$, $\operatorname{rank}\mathbf{M} = 1$ et $\det\mathbf{M} = 2 - 2 = 0$.
**3.** L'espace intermédiaire est de dimension $16$, donc $\operatorname{rank}(\mathbf{W}_2\mathbf{W}_1) \le 16$ et $\dim\ker(\mathbf{W}_2\mathbf{W}_1) \ge 100 - 16 = 84$.

<!--en:1d9ec1c6-->
::: {.slide title="Résumé : les matrices comme applications linéaires"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:af6f9890-->
| Concept | Règle mathématique | Interprétation géométrique et rôle en apprentissage profond |

<!--en:629cc03b-->
| **Point de vue des colonnes** | $\mathbf{A}\mathbf{x} = \sum_{j=1}^n x_j \mathbf{a}_j$, $\mathbf{a}_j = \mathbf{A}\mathbf{e}_j$ | Les colonnes sont les images des axes de coordonnées ; détermine l'action sur toute la grille d'entrée |

<!--en:8bfd1242-->
| **Composition et `einsum`** | $(\mathbf{A}\mathbf{B})_{ik} = \sum_j a_{ij}b_{jk}$ | Applique $\mathbf{B}$ puis $\mathbf{A}$ ; `einsum` généralise les contractions aux tenseurs d'attention 4D |

<!--en:2e0f8046-->
| **Matrice orthogonale** | $\mathbf{Q}^\top\mathbf{Q} = \mathbf{I} \iff \mathbf{Q}^{-1} = \mathbf{Q}^\top$ | Rotation ou symétrie rigide préservant produits scalaires, normes euclidiennes et angles |

<!--en:b3423e44-->
| **Théorème du rang** | $\operatorname{rank}\mathbf{A} + \dim\ker\mathbf{A} = n$ | Dimensions survivantes ($\operatorname{col}\mathbf{A}$) plus dimensions effacées ($\ker\mathbf{A}$) égalent la largeur d'entrée $n$ |

<!--en:43c9ccb4-->
| **Inversibilité et `solve`** | $\ker\mathbf{A} = \{\mathbf{0}\} \iff \operatorname{rank}\mathbf{A} = n \iff \det\mathbf{A} \neq 0$ | Application carrée injective et surjective ; toujours utiliser `solve(A, b)` ($n^3/3$), jamais `inv(A)` |

<!--en:291b4b39-->
| **Volume et déterminant** | $\det(\mathbf{A}\mathbf{B}) = \det\mathbf{A}\det\mathbf{B}$, $\det\mathbf{U} = \prod_i u_{ii}$ | Facteur algébrique de dilatation des volumes ; les jacobiennes triangulaires donnent un `slogdet` en $O(n)$ dans les flots |
