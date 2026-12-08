<!--en:b363e5df-->
# Pooling

<!--en:310052b4-->
Les couches convolutives répondent à des questions locales (savoir si un contour se trouve au pixel $(i, j)$), tandis qu'un classifieur doit répondre à une question globale portant sur l'image tout entière. Passer de cartes de caractéristiques locales à une prédiction globale exige à la fois une large portée spatiale (:numref:`subsec_stride_rf`) et une robustesse aux infimes décalages spatiaux, afin qu'un tremblement d'appareil photo d'un pixel ne modifie pas la prédiction.

<!--en:35e7fd65-->
Une *couche de pooling* répond à ces deux objectifs sans ajouter le moindre paramètre apprenable : elle fait glisser une fenêtre indépendamment sur chaque canal et résume chaque patch par son *maximum* ou sa *moyenne*. Comme le maximum sur un petit bloc demeure inchangé tant que le pic de réponse reste à l'intérieur de ce bloc, le pooling local procure une *tolérance* aux petits décalages, tandis que le *pooling global* sur l'ensemble de la carte de caractéristiques condense les coordonnées spatiales en un unique vecteur par canal.

<!--en:70a2ce9e-->
## Max-pooling et pooling moyen

<!--en:96f50ea3-->
À l'image d'une couche convolutive, un opérateur de pooling fait glisser une fenêtre de forme fixe (la *fenêtre de pooling*) sur son entrée et calcule un unique scalaire de sortie en chaque position. Contrairement à une convolution, cependant, une couche de pooling ne possède aucun poids de noyau apprenable : elle applique une réduction déterministe fixe aux éléments contenus dans la fenêtre. Le *pooling par maximum* (*max-pooling* en abrégé) renvoie le plus grand élément de la fenêtre, tandis que le *pooling moyen* renvoie leur moyenne arithmétique.

<!--en:aacb14ad-->
![Max-pooling avec une fenêtre de pooling de forme $2\times 2$. Les parties grisées représentent le premier élément de sortie ainsi que les éléments du tenseur d'entrée utilisés pour ce calcul : $\max(0, 1, 3, 4)=4$.](../img/pooling.svg)

<!--en:e1debe05-->
Dans la :numref:`fig_pooling`, une fenêtre $2\times2$ glisse sur une entrée $3\times3$ avec un pas de 1, de gauche à droite et de haut en bas. Comme la fenêtre loge en deux positions le long de chaque axe, la sortie est de forme $2\times2$, ses éléments étant donnés par le maximum de chaque fenêtre :

<!--en:0b6c9c44-->
Observons que cinq des neuf éléments d'entrée (0, 1, 2, 3 et 6) n'atteignent jamais le maximum d'aucune fenêtre. Les perturber légèrement laisse la sortie strictement inchangée, car le max-pooling ne dépend que de l'élément gagnant au sein de chaque fenêtre. Cette même construction par fenêtre glissante se généralise immédiatement à toute fenêtre de pooling $k_\textrm{h} \times k_\textrm{w}$.

<!--en:a0a332c0-->
Nous implémentons ci-dessous la passe avant du pooling bidimensionnel dans `pool2d`. Ses boucles imbriquées reprennent la structure de `corr2d` de la :numref:`sec_conv_layer`, en remplaçant le produit scalaire pondéré par `max` ou `mean`. Nous prévoyons également un argument `stride` afin d'examiner ensuite le sous-échantillonnage.

<!--en:1969ade8-->
Tester `pool2d` sur le tenseur $3\times3$ de la :numref:`fig_pooling` confirme que le max-pooling renvoie 4, 5, 7 et 8.

<!--en:37f39316-->
Passer au pooling moyen sur la même entrée renvoie les quatre moyennes locales : 2, 3, 5 et 6.

<!--en:058c2abb-->
## Tolérance aux petits décalages

<!--en:f35d56eb-->
Quelle amplitude de décalage spatial le pooling peut-il réellement absorber ? Testons le cadre le plus simple possible. Une couche de pooling $2\times2$ de pas 2 découpe son entrée en blocs $2\times2$ disjoints et résume chaque bloc par une valeur unique. Imaginons une carte de caractéristiques $4\times4$ ne contenant qu'une seule réponse non nulle égale à 1 (à l'image d'un détecteur de contours s'activant sur un contour isolé), et faisons glisser cette réponse d'un pixel à la fois le long de la ligne 1. Nous comparons ci-dessous les sorties obtenues par max-pooling et par pooling moyen sur trois positions de colonnes consécutives.

<!--en:09dd1ba4-->
Décaler la réponse de la colonne 0 à la colonne 1 laisse les deux sorties de pooling strictement inchangées, car ces deux positions tombent dans le même bloc $2\times2$. La décaler d'un pixel supplémentaire vers la colonne 2 franchit la frontière du bloc, ce qui fait sauter la réponse agrégée vers la cellule de sortie adjacente. Ainsi, un décalage horizontal d'un pixel est absorbé chaque fois que la réponse demeure à l'intérieur de son bloc (soit pour la moitié des colonnes de départ) et décale la sortie d'une position dans le cas contraire. Le pooling local rend donc une représentation *tolérante* à certains petits décalages, mais non strictement invariante à ceux-ci. La :numref:`fig_pooling_shift` illustre les sorties du max-pooling pour les quatre positions de colonne.

<!--en:2d8be369-->
![Une réponse isolée déplacée à travers les quatre colonnes d'une carte de caractéristiques $4\times4$ (en haut), sa carte issue d'un max-pooling $2\times2$ de pas 2 (au milieu) et son maximum global (en bas). Les traits épais délimitent les blocs de pooling. La réponse agrégée reste fixe tant que l'activation demeure dans son bloc et saute lorsqu'elle passe dans le bloc suivant ; le maximum global ne bouge jamais.](../img/pooling-shift.svg)

<!--en:40e6884e-->
Observons également la manière différente dont le max-pooling et le pooling moyen résument un bloc. Le max-pooling conserve intégralement l'intensité de l'activation (1) où qu'elle se situe dans le bloc, demandant en somme si la caractéristique apparaît quelque part dans ce voisinage. Le pooling moyen renvoie 0,25 parce que la caractéristique n'occupe qu'une cellule sur quatre : il mesure le taux de couverture spatiale de la caractéristique et dilue une réponse forte isolée parmi ses voisins nuls.

<!--en:7df4381e-->
Sous-échantillonner avec un pas de 2 introduit en outre un subtil écueil de traitement du signal dès qu'une caractéristique franchit une frontière d'échantillonnage. Dans le cas extrême, ne retenir qu'un échantillon sur deux d'un signal alterné de haute fréquence $1, 0, 1, 0, \ldots$ produit soit uniquement des uns, soit uniquement des zéros à la suite d'un simple décalage d'un pixel. Cette distorsion, qui survient chaque fois qu'un signal varie plus vite que la fréquence d'échantillonnage ne peut le résoudre, s'appelle le *repliement spectral* (aliasing), et affecte tout opérateur de sous-échantillonnage de pas 2, qu'il procède par pooling ou par convolution. Appliquer un léger filtre de lissage avant le sous-échantillonnage atténue ce repliement spectral :cite:`zhang2019making`, technique explorée dans les exercices en fin de section.

<!--en:42aa14cd-->
Historiquement, la tolérance aux décalages fut la motivation première du pooling. Le Neocognitron de Fukushima :cite:`Fukushima.1980` associait à chaque couche de cellules détectrices de caractéristiques des cellules analogues au pooling qui s'activaient dès qu'une caractéristique apparaissait n'importe où dans un voisinage local. Une première forme de max-pooling est apparue en reconnaissance vocale :cite:`Yamaguchi.Sakamoto.Akabane.ea.1990`, avant que le max-pooling ne soit proposé en neurosciences computationnelles comme modèle d'agrégation hiérarchique d'indices dans le cortex visuel :cite:`Riesenhuber.Poggio.1999`.

<!--en:0c7ed5da-->
## Pooling global

<!--en:81a09bc1-->
Qu'en est-il de la pleine invariance par translation recherchée à la :numref:`sec_why-conv` lorsqu'il s'agissait de savoir si Charlie apparaît *quelque part* dans une image ? Comme nous venons de le constater, une petite fenêtre fixe ne saurait la garantir. Étendre la fenêtre de pooling à *l'intégralité* de l'étendue spatiale de chaque carte de caractéristiques le permet : le maximum ou la moyenne sur toutes les positions spatiales produit exactement le même scalaire quel que soit l'emplacement de la réponse (ligne inférieure de la :numref:`fig_pooling_shift`). Cette opération s'appelle le *pooling global* et réduit chaque canal à un nombre unique.

<!--en:b33d7dbc-->
Au sein d'un CNN complet, toutefois, le pooling global repose sur des couches convolutives complétées par des zéros, lesquelles ne sont strictement équivariantes par translation que loin des bords de l'image (:numref:`sec_why-conv`). Comme nous l'avons vu dans la :numref:`subsec_padding_values`, un pixel intérieur participe aux neuf fenêtres d'un noyau $3 \times 3$, alors qu'un pixel de bord ne participe qu'à six d'entre elles (et un pixel de coin à quatre) ; ainsi, tandis que le maximum global d'une réponse isolée reste constant d'une colonne à l'autre, la moyenne globale diminue lorsqu'une caractéristique s'approche du bord complété. Des piles convolutives de pas 1 terminées par un pooling global sont donc strictement invariantes aux décalages qui maintiennent le contenu saillant à distance des bords, et approximativement invariantes sinon. Des couches à pas supérieur à un affaiblissent cette garantie : en raison du repliement spectral rencontré plus haut, l'invariance n'est alors exacte que pour des décalages multiples du produit des pas.

<!--en:89e11729-->
Dans les architectures modernes du :numref:`chap_modern_cnn`, les deux fonctions du pooling sont fréquemment dissociées. Le sous-échantillonnage spatial intermédiaire est souvent confié à des convolutions de pas 2, qui apprennent à pondérer chaque fenêtre au lieu de s'en tenir à un maximum ou à une moyenne figés, tandis que le réseau se termine par un *pooling moyen global* :cite:`Lin.Chen.Yan.2013` juste avant le classifieur linéaire final. LeNet, l'architecture classique que nous construisons à la section suivante, est antérieur à ces deux conventions.

<!--en:c93fd141-->
## Remplissage et pas

<!--en:033a3b60-->
Comme le pooling fait glisser une fenêtre sur des grilles spatiales exactement de la même manière que la convolution, les frameworks d'apprentissage profond paramètrent les couches de pooling à l'aide des mêmes arguments de forme de fenêtre, de remplissage et de pas, et la forme de sortie obéit à la même formule qu'à la :numref:`sec_padding` : un remplissage de $p$ pixels de chaque côté d'un axe de longueur $n$, avec une taille de fenêtre $k$ et un pas $s$, produit $\lfloor(n+2p-k)/s\rfloor+1$ sorties le long de cet axe. La seule nuance subtile porte sur la *valeur* qui remplit la bordure ajoutée. Pour illustrer ces comportements à l'aide des couches de pooling intégrées, nous construisons d'abord un tenseur quadridimensionnel contenant une unique carte de caractéristiques $4\times4$ aux éléments allant de 0 à 15.

<!--en:7f76be93-->
Le pooling servant habituellement à résumer des régions disjointes, la plupart des frameworks fixent par défaut le pas à la taille de la fenêtre de pooling, afin que les fenêtres pavent l'entrée sans chevauchement. Sur notre entrée $4\times4$, une fenêtre $3\times3$ de pas 3 ne loge qu'une seule fois et renvoie le maximum du bloc $3\times3$ supérieur gauche (10). Le pooling ne comportant aucun poids apprenable, la couche ne nécessite aucune initialisation de paramètres.

<!--en:0a4a16a1-->
La fonction `nnx.max_pool`, toutefois, utilise par défaut un pas de 1 ; nous lui passons donc explicitement `strides`.

<!--en:adf5335d-->
Nous pouvons remplacer ces valeurs par défaut dès que nous souhaitons des fenêtres chevauchantes ou un remplissage explicite. Fixer le remplissage à 1 et le pas à 2 produit une sortie de taille $\lfloor(4+2-3)/2\rfloor+1 = 2$ tant en hauteur qu'en largeur.

<!--en:0bb2fdd0-->
Quelle valeur doit remplir la bordure ajoutée autour d'une couche de pooling ? Dans une convolution, zéro est l'élément neutre naturel, car multiplier par zéro n'apporte aucune contribution à une somme pondérée. Pour le max-pooling, en revanche, l'élément neutre est $-\infty$ : les cellules de remplissage ne peuvent jamais surpasser une véritable activation, ce qui garantit que chaque sortie est égale au maximum des seuls éléments réels de l'entrée situés dans sa fenêtre. Dans notre exemple ci-dessus, les fenêtres recouvrent les lignes et colonnes réelles $\{0, 1\}$ et $\{1, 2, 3\}$, produisant 5, 7, 13 et 15. Remplir par $-\infty$ préserve également l'équivariance par décalage en *valeur* : ajouter une constante à chaque élément d'entrée décale chaque sortie du pooling d'exactement cette même constante. Nous pouvons le vérifier sur `X - 16`, dont tous les éléments sont strictement négatifs.

<!--en:728b7c1d-->
Chaque sortie diminue exactement de 16, comme attendu. Si la couche avait rempli la bordure par des zéros, les trois fenêtres touchant le bord auraient renvoyé 0, faussant le résultat pour la simple raison que 0 se trouve être supérieur à toutes les entrées négatives.

<!--en:c490c62c-->
Le pooling moyen ne possède pas de constante neutre analogue. Inclure les zéros de remplissage au dénominateur biaise les moyennes de bord vers 0 ; l'option la plus propre consiste à ne diviser que par le nombre d'éléments réels de l'entrée tombant dans chaque fenêtre.

<!--en:4a3217eb-->
Ici, le pooling moyen comptabilise par défaut les zéros de remplissage (`count_include_pad=True`) ; passer `count_include_pad=False` ne moyenne que les éléments réels.

<!--en:70d6b165-->
`tf.keras.layers.AvgPool2D` avec `padding='same'` ne moyenne que les éléments réels situés sous chaque fenêtre.

<!--en:ec7f4e81-->
## Canaux multiples

<!--en:f45817df-->
Tandis qu'une couche convolutive mélange l'information entre tous les canaux d'entrée en sommant sur ceux-ci (:numref:`sec_channels`), une couche de pooling opère indépendamment sur chaque canal. Par conséquent, la sortie possède toujours exactement le même nombre de canaux que l'entrée. Pour vérifier ce comportement, nous concaténons `X` et `X + 1` le long de l'axe des canaux afin de former un tenseur à deux canaux.

<!--en:179c9726-->
L'application de notre opération de pooling précédente (remplissage de 1, pas de 2) produit deux canaux de sortie : le premier restitue 5, 7, 13 et 15, tandis que le second renvoie ces mêmes valeurs augmentées de 1.

<!--en:1fddc623-->
Le résultat adopte la disposition canaux en dernier, de sorte que les deux canaux apparaissent côte à côte sur le dernier axe.

<!--en:ef68dcb8-->
Le pooling ne possédant aucun poids apprenable, il ne découvre aucun motif par lui-même ; il ne fait que résumer les caractéristiques détectées par les couches convolutives précédentes. Disposant désormais des convolutions, du remplissage, du pas, de la dilatation, des cartes de caractéristiques multicanaux et du pooling, nous avons en main toutes les briques nécessaires pour assembler et entraîner un réseau de neurones convolutif complet et le comparer directement à nos précédents MLP.

<!--en:30ac03ff-->
## Résumé

<!--en:dd1d2041-->
Les couches de pooling résument chaque fenêtre spatiale d'une carte de caractéristiques d'entrée par son maximum ou sa moyenne. Elles n'introduisent aucun paramètre apprenable, traitent chaque canal indépendamment et obéissent exactement aux mêmes règles de forme de sortie liées au remplissage et au pas que les convolutions ; le max-pooling complète les bords avec $-\infty$ afin que les positions ajoutées n'affectent jamais le maximum. Une couche de pooling $2\times2$ de pas 2 divise par deux la résolution spatiale le long de chaque axe et absorbe les petits décalages qui demeurent à l'intérieur d'un bloc, tout en sautant lorsqu'une réponse franchit la frontière d'un bloc. Le max-pooling préserve le pic d'activation dans un voisinage, tandis que le pooling moyen dilue les pics isolés sur l'étendue de la fenêtre. Enfin, le pooling global condense chaque carte de caractéristiques entière en un unique scalaire. Placé au sommet de couches de pas 1, il assure une pleine invariance par translation pour les motifs intérieurs (et une invariance approchée près des bords complétés) ; en présence de couches à pas supérieur à un, cette invariance n'est exacte que pour des décalages multiples du produit des pas.

<!--en:2294243a-->
## Exercices

<!--en:2a8148cd-->
1. **Variantes de pooling.**
    1. Faut-il définir une couche distincte de pooling par minimum, ou peut-on l'exprimer à l'aide d'une opération déjà présentée dans cette section ?
    1. Le *pooling softmax* de température $\tau > 0$ remplace les éléments de la fenêtre $x_1, \ldots, x_m$ par leur moyenne pondérée par softmax :
       $$\sum_{i=1}^m x_i \frac{\exp(x_i / \tau)}{\sum_{j=1}^m \exp(x_j / \tau)}.$$
       Déterminez ses limites lorsque $\tau \to 0$ et lorsque $\tau \to \infty$. Indiquez un surcoût qu'introduit le pooling softmax par rapport au max-pooling.

<!--en:726decd1-->
2. **Repliement spectral et BlurPool.** Un sous-échantillonnage naïf de pas 2 conserve un élément sur deux de son entrée. Mesurez la fréquence en cycles par échantillon d'entrée, de sorte que les signaux unidimensionnels $(1, 0, 1, 0, 1, 0)$ et $(0, 1, 0, 1, 0, 1)$ aient tous deux pour fréquence $\tfrac{1}{2}$.
    1. Appliquez le sous-échantillonnage naïf de pas 2 à ces deux signaux, qui ne diffèrent que d'un décalage d'une position, et comparez les deux sorties. Pourquoi qualifie-t-on ce phénomène de *repliement spectral* ?
    1. Quelles fréquences d'entrée un sous-échantillonneur de pas 2 peut-il représenter fidèlement ?
    1. La méthode BlurPool :cite:`zhang2019making` combat le repliement spectral en appliquant un petit filtre moyenneur avant le sous-échantillonnage. Calculez ce que produit BlurPool muni d'un filtre moyenneur à deux coefficients $(\tfrac{1}{2}, \tfrac{1}{2})$ sur les deux signaux ci-dessus. Avec quelle opération de pooling étudiée dans cette section coïncide-t-il ?

<!--en:786ccf6e-->
3. [code] **Passe arrière du max-pooling.** Établissez le gradient du max-pooling bidimensionnel par rapport à son entrée, pour une fenêtre $k_\textrm{h} \times k_\textrm{w}$ et un pas égal à la taille de la fenêtre, puis implémentez-le sans différenciation automatique. Vérifiez votre résultat par rapport au gradient calculé par différenciation automatique à travers l'opération de max-pooling intégrée de cette section sur un petit tenseur aléatoire, avec une erreur relative inférieure à $10^{-4}$.

    *Adapté du cours CS231n de Stanford, [Assignment 2](https://cs231n.github.io/assignments2024/assignment2/), ConvolutionalNetworks, passe arrière naïve du max-pooling.*

<!--en:aa5dc1e5-->
4. **Max-pooling via ReLU.** ● Une convolution étant linéaire, elle ne peut pas calculer un maximum à elle seule.
    1. Exprimez $\max(a, b)$ en n'utilisant que des opérations affines et $\textrm{ReLU}(x) = \max(0, x)$.
    1. Déduisez-en une implémentation du max-pooling sous la forme d'un empilement de convolutions et de couches ReLU.
    1. Comptez le nombre de canaux par couche ainsi que le nombre de couches ReLU qu'emploie votre construction pour une fenêtre $2 \times 2$ et pour une fenêtre $3 \times 3$. Comment le nombre de couches ReLU croît-il en fonction du nombre d'éléments contenus dans la fenêtre ?

<!--en:ca3b0d45-->
[Discussions](https://d2l.discourse.group/t/71)

<!--en:a34e1b18-->
[Discussions](https://d2l.discourse.group/t/72)

<!--en:886c76c6-->
[Discussions](https://d2l.discourse.group/t/274)

<!--en:427755e2-->
[Discussions](https://d2l.discourse.group/t/17999)

<!--en:a8baa677-->
Couches de pooling<br>**max-pooling et pooling moyen · tolérance locale aux décalages · repliement spectral · pooling global · remplissage par −∞**

<!--en:a65bc89b-->
::: {.slide title="Pourquoi les cartes de caractéristiques équivariantes exigent une agrégation spatiale"}

<!--en:3c60aaa5-->
[Motivation et problème de sensibilité aux décalages]{.kicker}

<!--en:e1508917-->
- **L'équivariance reste sensible au pixel près :** décaler une image d'entrée de 1 pixel décale de 1 pixel chaque activation de contour dans chaque carte de caractéristiques.

<!--en:b71ac0b2-->
- **Tolérance et sous-échantillonnage :** les classifieurs ont besoin d'une stabilité locale aux décalages et d'une réduction spatiale progressive.

<!--en:222e735f-->
- **Pooling sans paramètres :** résume chaque patch $k \times k$ par canal au moyen de son **maximum** ou de sa **moyenne** ($0$ poids apprenable).

<!--en:471a5a3b-->
::: {.slide title="Max-pooling et pooling moyen"}

<!--en:9a9125e4-->
[Réductions déterministes sur fenêtre glissante]{.kicker}

<!--en:9387a0db-->
Une fenêtre de pooling $k_\textrm{h} \times k_\textrm{w}$ glisse sur la grille d'entrée exactement comme `corr2d`, mais applique une réduction fixe (`max` ou `mean`) au lieu d'un produit scalaire pondéré :

<!--en:97bd32d4-->
- **Max-pooling $2 \times 2$ ($s=1$) sur une entrée $3 \times 3$ :**
  $\max(0,1,3,4) = 4$, $\max(1,2,4,5) = 5$, $\max(3,4,6,7) = 7$, $\max(4,5,7,8) = 8$.

<!--en:cc6074fe-->
- **Routage du gradient en rétropropagation :** le max-pooling transmet 100 % du gradient amont à l'unique élément gagnant de chaque fenêtre ; le pooling moyen le répartit uniformément ($1 / (k_\textrm{h} k_\textrm{w})$).

<!--en:2869a7aa-->
::: {.slide title="Implémenter le pooling 2D à partir de zéro"}

<!--en:819c2547-->
[Remplacer le produit scalaire du noyau par le maximum ou la moyenne]{.kicker}

<!--en:cffee92f-->
La fonction `pool2d` reprend la structure de `corr2d`, en avançant le coin supérieur gauche selon `stride` et en réduisant chaque fenêtre $k_\textrm{h} \times k_\textrm{w}$ avec `.max()` ou `.mean()` :

<!--en:ef77fef7-->
::: {.slide title="Comparer les sorties du max-pooling et du pooling moyen"}

<!--en:44bb56d5-->
[Préservation des pics d'activation et moyennage spatial]{.kicker}

<!--en:6861c156-->
::: {.slide title="Tester la tolérance aux décalages sur une impulsion mobile"}

<!--en:97844879-->
[Réponse d'un pooling 2×2 de pas 2 à des décalages de 1 pixel]{.kicker}

<!--en:dc8e9cf4-->
- **Absorption à l'intérieur du bloc ($j=0 \to 1$) :** la sortie reste inchangée à $100\%$.

<!--en:91f16320-->
- **Saut au franchissement de frontière ($j=1 \to 2$) :** le pic entre dans le bloc $2 \times 2$ de droite.

<!--en:3f1cb0f0-->
::: {.slide title="Tolérance locale aux décalages et invariance globale"}

<!--en:8531bc94-->
[Pourquoi le pooling local absorbe la moitié des décalages de 1 pixel]{.kicker}

<!--en:f5e5c8dc-->
Suivre l'impulsion à travers les quatre colonnes de la grille $4 \times 4$ met en regard le pooling local $2 \times 2$ de pas 2 (au milieu) et le pooling global sur toute la grille (en bas) :

<!--en:bb265c92-->
- **Pooling local ($k \times k$, pas $k$) :** absorbe un décalage horizontal de 1 pixel tant que le pic ne se situe pas dans la colonne la plus à droite de son bloc, soit une fraction $(k - 1)/k$ des colonnes de départ ($50\%$ pour $k = 2$, $67\%$ pour $k = 3$).

<!--en:2aaeb04a-->
- **Intensité du signal entre maximum et moyenne :** le max-pooling préserve toute l'amplitude de l'impulsion ($1.0$) n'importe où dans le bloc (*« La caractéristique est-elle apparue ? »*), tandis que le pooling moyen dilue une réponse isolée d'un facteur $1/k^2 = 0.25$ (*« Quelle fraction du bloc a-t-elle recouverte ? »*).

<!--en:e0e8ce9f-->
::: {.slide title="Écueil de traitement du signal : sous-échantillonnage et repliement spectral"}

<!--en:59b20ed5-->
[Pourquoi un sous-échantillonnage de pas 2 peut inverser les hautes fréquences]{.kicker}

<!--en:39119cd4-->
- **Repliement de Nyquist :** sur $\mathbf{x} = (1,0,1,0,1,0)$, un sous-échantillonnage naïf de pas 2 renvoie $(1,1,1)$, alors qu'un décalage de 1 pixel $T_1 \mathbf{x} = (0,1,0,1,0,1)$ fait basculer la sortie à $(0,0,0)$.

<!--en:083ee9ea-->
- **Correctif BlurPool (Zhang, 2019) :** un filtrage passe-bas moyenneur $[\tfrac{1}{2}, \tfrac{1}{2}]$ avant le sous-échantillonnage de pas 2 (c.-à-d. un AvgPool $2 \times 2$) envoie les deux signaux sur $(0.5, 0.5, 0.5)$.

<!--en:dbe2f66d-->
::: {.slide title="Pooling global et précautions aux bords"}

<!--en:818eee33-->
[Réduire chaque carte de caractéristiques à un unique scalaire]{.kicker}

<!--en:97f0696b-->
- **Pooling global ($H \times W \to 1 \times 1$) :** condense chaque canal en un unique scalaire (vecteur de taille $c_\textrm{o}$), éliminant les poids spatiaux d'une tête dense.

<!--en:6ec45b91-->
- **Invariance intérieure exacte :** le maximum global vaut $1$ quelles que soient les coordonnées de l'impulsion.

<!--en:94f337bf-->
- **Réserve liée aux bords complétés par des zéros :** les convolutions précédentes avec remplissage échantillonnent les pixels intérieurs dans 9 fenêtres contre 6 sur les bords (moyenne $9/16$ contre $6/16$).

<!--en:27c279ca-->
::: {.slide title="Couches de pooling intégrées : pas disjoint par défaut"}

<!--en:beb0ee8b-->
[Valeurs par défaut des frameworks et tenseurs d'entrée 4D]{.kicker}

<!--en:f5e29b7a-->
::: {.slide title="Remplissage et pas personnalisés dans les couches de pooling"}

<!--en:643e4e39-->
[Exactement la même formule de forme de sortie que les convolutions]{.kicker}

<!--en:fd1bd384-->
Remplacer les valeurs par défaut par `padding=1` et `stride=2` sur une fenêtre $3 \times 3$ produit une sortie de taille $\lfloor (n + 2p - k)/s \rfloor + 1 = \lfloor (4 + 2 - 3)/2 \rfloor + 1 = 2 \times 2$ :

<!--en:c1c9ad15-->
::: {.slide title="Écueil système : pourquoi le max-pooling complète les bords avec −∞"}

<!--en:07d6c6b2-->
[Éléments neutres et équivariance par décalage des valeurs d'activation]{.kicker}

<!--en:5d00534b-->
- **Élément neutre $-\infty$ :** garantit que les cellules ajoutées au bord ne surpassent jamais des activations réelles négatives ($\max(\mathbf{X}-16) = \max(\mathbf{X})-16$).

<!--en:0daf6482-->
- **Option AvgPool :** utiliser `count_include_pad=False` afin de ne diviser que par le nombre de pixels réels.

<!--en:9dcbe32a-->
::: {.slide title="Indépendance des canaux dans les couches de pooling"}

<!--en:bd620028-->
[Une réduction spatiale par canal, aucun mélange entre canaux]{.kicker}

<!--en:61d8fd10-->
::: {.slide title="Évolution moderne : convolutions de pas > 1 et pooling moyen global"}

<!--en:603d9a1a-->
[Comment les architectures contemporaines dissocient sous-échantillonnage et invariance]{.kicker}

<!--en:29ac716d-->
- **Sous-échantillonnage intermédiaire :** les CNN modernes (ResNet, ConvNeXt) remplacent le pooling local fixe entre étages par des **convolutions de pas 2** qui apprennent leurs poids de sous-échantillonnage.

<!--en:e4d95220-->
- **Agrégation en tête :** le **pooling moyen global** ($c \times h \times w \to c$) suivi d'une unique couche linéaire remplace les têtes denses multicouches après aplatissement, supprimant $>75\%$ des paramètres.

<!--en:0e2f10cd-->
::: {.slide title="Vérification des acquis : mécanismes du pooling et invariance"}

<!--en:26a317d8-->
[Vérification des acquis]{.kicker}

<!--en:ec87df8e-->
Questions de synthèse sur les formes du pooling, son coût de calcul et sa tolérance aux décalages :

<!--en:a593fc8c-->
1. **Première couche de pooling de LeNet :** reçoit une carte de caractéristiques de forme $6 \times 28 \times 28$ et applique un pooling $2 \times 2$ de pas $2$ et de remplissage $0$. Quels sont la forme de sortie, le nombre de paramètres et le nombre total de comparaisons deux à deux (dans le cas du max-pooling) ?

<!--en:e74475df-->
2. **Probabilité d'absorption d'un décalage :** un pic d'activation isolé occupe un pixel $(i, j)$ tiré uniformément au hasard dans une grande carte de caractéristiques, puis se décale de $+1$ ligne et $+1$ colonne (en diagonale). Quelle fraction des positions de départ laisse inchangée la sortie d'une couche de max-pooling $3 \times 3$ de pas 3 ?

<!--en:62ca5ac3-->
3. **Exprimer le pooling par minimum et le pooling softmax :** comment calculer le pooling par minimum $\min_{x \in W} x$ uniquement à l'aide du max-pooling, et que redonnent les limites de température $\tau \to 0^+$ et $\tau \to \infty$ du pooling softmax $\sum_i x_i e^{x_i/\tau} / \sum_j e^{x_j/\tau}$ ?

<!--en:942b6cee-->
**Réponses :**
(1) Forme de sortie : $6 \times 14 \times 14$ ($1{,}176$ valeurs). Paramètres : **$0$**. Comparaisons : chaque fenêtre $2 \times 2$ de 4 nombres exige $3$ comparaisons, soit $1{,}176 \times 3 = 3{,}528$ comparaisons (contre $117{,}600$ MAC dans la couche convolutive précédente).
(2) Le pic reste dans son bloc $3 \times 3$ si et seulement si sa ligne appartient à $\{0, 1\} \pmod 3$ et sa colonne à $\{0, 1\} \pmod 3$, ce qui se produit pour $(2/3) \times (2/3) = 4/9 \approx 44.4\%$ des positions.
(3) $\min(\mathbf{X}) = -\max(-\mathbf{X})$. Lorsque $\tau \to 0^+$, les poids softmax se concentrent sur le plus grand élément (**max-pooling**) ; lorsque $\tau \to \infty$, tous les poids tendent vers $1/m$ (**pooling moyen**).

<!--en:ba43a2dd-->
::: {.slide title="Résumé et points clés"}

<!--en:ce12e85f-->
[Synthèse de la section]{.kicker}

<!--en:1df0d637-->
| Variante de pooling | Réduction sur la fenêtre | Règle de remplissage | Règle sur les paramètres et canaux | Rôle architectural |

<!--en:284410c6-->
| **Max-pooling ($k \times k$)** | $\max_{(a,b) \in W} X_{i\cdot s+a, j\cdot s+b}$ | Remplit avec $-\infty$ | $0$ paramètre ; $c_\textrm{o} = c_\textrm{i}$ (par canal) | Préserve le pic d'activation ; achemine le gradient vers le gagnant |

<!--en:8aaeb1a1-->
| **Pooling moyen ($k \times k$)** | $\frac{1}{|W|}\sum_{(a,b) \in W} X_{i\cdot s+a, j\cdot s+b}$ | Diviser par l'effectif réel (`count_include_pad=False`) | $0$ paramètre ; $c_\textrm{o} = c_\textrm{i}$ (par canal) | Lisse le repliement haute fréquence ; mesure la surface couverte |

<!--en:9cfcc27f-->
| **Pooling local de pas $k$** | Tuiles $k \times k$ disjointes | Taille de sortie $\lfloor (n+2p-k)/k \rfloor + 1$ | Divise par $k^2$ le nombre de positions spatiales | Absorbe $(k-1)/k$ des décalages de 1 pixel par axe (tolérance locale) |

<!--en:090b3f84-->
| **Pooling global ($H \times W$)** | $\max$ ou $\textrm{mean}$ sur tous les $(i,j)$ | Aucun remplissage requis | Forme de sortie $(c_\textrm{i}, 1, 1) \to \mathbb{R}^{c_\textrm{i}}$ | Remplace la tête dense aplatie ; invariant aux décalages intérieurs |

<!--en:fd8eb11c-->
**Suite (§{sec_lenet}) :** assemblage des convolutions, du remplissage, des cartes de caractéristiques multicanaux et du pooling au sein d'un CNN complet de bout en bout, **LeNet**, et confrontation avec le MLP sur des images Fashion-MNIST ordonnées et aux pixels mélangés.
