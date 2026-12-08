<!--en:e207b0fd-->
# Remplissage, pas et dilatation

<!--en:2a517bb8-->
Une convolution $k \times k$ sans remplissage réduit son entrée de $k - 1$ pixels le long de chaque axe (:numref:`sec_conv_layer`). À travers dix couches $5 \times 5$, une image $240 \times 240$ se contracte en $200 \times 200$, perdant 30 % de sa surface le long des bords. Inversement, conserver chaque couche à pleine résolution avec un pas de 1 soulève le problème opposé : chaque couche $3 \times 3$ n'élargit le champ récepteur d'une unité que de deux pixels, ce qui exige plus d'une centaine de couches pour couvrir une image $224 \times 224$. Or, dans les tâches de prédiction dense telles que la segmentation sémantique, nous souhaitons *à la fois* un large champ de vision et une pleine résolution spatiale, sans payer le coût quadratique de grands noyaux.

<!--en:d0e92128-->
Trois réglages géométriques permettent d'arbitrer ces compromis : le *remplissage* (padding) entoure l'entrée d'une bordure afin que les noyaux puissent se centrer sur les pixels de bord et préserver les dimensions spatiales ; le *pas* (stride) déplace la fenêtre de plus d'un pixel à la fois pour sous-échantillonner les cartes de caractéristiques et accélérer la croissance du champ récepteur ; et la *dilatation* espace les poids du noyau afin qu'un petit noyau couvre une empreinte plus large à pleine résolution.

<!--en:d305fe05-->
## Remplissage

<!--en:4924faaf-->
### Pixels de bord

<!--en:b78ebdc5-->
Même avant que les couches successives ne rognent le périmètre d'une image, les pixels proches du bord sont largement sous-exploités. La :numref:`img_conv_reuse` compte combien de fenêtres glissantes recouvrent chaque pixel lors d'une convolution sans remplissage. Avec un noyau $k\times k$, tout pixel intérieur situé à au moins $k-1$ pas de chaque bord participe à $k^2$ fenêtres, tandis qu'un pixel de bord apparaît dans au plus $k$ fenêtres et un pixel de coin dans une seule. Pour un noyau $5\times 5$, un pixel intérieur contribue à 25 positions de sortie alors qu'un pixel de coin ne contribue qu'à une seule, ce qui signifie qu'un objet situé près d'un coin est à peine pris en compte dans la couche suivante. Sans intervention, chaque couche puise de manière disproportionnée au centre de son entrée.

<!--en:ab749495-->
![Nombre de fenêtres contenant chaque pixel lorsqu'un noyau $1\times 1$, $2\times 2$ ou $3\times 3$ glisse sur une grande entrée sans remplissage. Les pixels intérieurs sont recouverts $k^2$ fois, les pixels des coins une seule fois. Chaque cellule étirée représente tous les pixels situés à cette distance du bord, quel que soit leur nombre.](../img/conv-reuse.svg)

<!--en:1bcae6d2-->
### Remplissage par des zéros

<!--en:c54c2692-->
Le remède le plus simple consiste à entourer l'entrée d'une bordure de pixels supplémentaires (typiquement des zéros) avant d'y faire glisser le noyau, technique appelée *remplissage*. Dans la :numref:`img_conv_pad`, ajouter une ligne de zéros en haut et en bas ainsi qu'une colonne à gauche et à droite étend une entrée $3\times 3$ en une grille $5\times 5$, permettant à un noyau $2\times 2$ de produire une sortie $4\times 4$ au lieu de $2\times 2$. L'élément de sortie grisé en haut à gauche combine trois zéros de remplissage avec le coin de l'entrée initiale : $0\times0+0\times1+0\times2+0\times3=0$.

<!--en:b2d4bab4-->
![Corrélation croisée bidimensionnelle avec un pixel de remplissage par des zéros de chaque côté.](../img/conv-pad.svg)

<!--en:9bddf95d-->
Conformément à la convention adoptée par les frameworks d'apprentissage profond, nous comptons le remplissage par côté : $p_\textrm{h}$ lignes ajoutées au-dessus et $p_\textrm{h}$ au-dessous de l'entrée, ainsi que $p_\textrm{w}$ colonnes ajoutées à gauche et à droite. L'entrée complétée a alors pour forme $(n_\textrm{h}+2p_\textrm{h})\times(n_\textrm{w}+2p_\textrm{w})$, ce qui produit une sortie de forme

<!--en:22b35f8b-->
Chaque ligne de remplissage de part et d'autre ajoute une ligne à la sortie, et chaque colonne ajoute une colonne. Comme le noyau retire $k_\textrm{h}-1$ lignes et $k_\textrm{w}-1$ colonnes, poser $p_\textrm{h}=(k_\textrm{h}-1)/2$ et $p_\textrm{w}=(k_\textrm{w}-1)/2$ conserve exactement la hauteur et la largeur d'entrée. C'est de loin le choix le plus courant en pratique : une pile de couches préservant la forme maintient la même résolution spatiale à chaque profondeur, ce qui simplifie grandement la conception et l'analyse des architectures de réseaux.

<!--en:ca96b71a-->
Remarquons que diviser $k-1$ par deux explique pourquoi les CNN emploient presque toujours des tailles de noyau impaires, telles que 1, 3, 5 ou 7, associées à des remplissages de 0, 1, 2 ou 3. Un noyau impair possède un pixel central bien défini, de sorte qu'un remplissage symétrique centre directement la fenêtre calculant la sortie `Y[i, j]` sur le pixel d'entrée `X[i, j]`, maintenant l'alignement entre les grilles d'entrée et de sortie. Pour un noyau pair, $k_\textrm{h}-1$ est impair : préserver les dimensions spatiales impose alors un remplissage asymétrique (une ligne de plus d'un côté que de l'autre) et décale la grille de sortie d'un demi-pixel par rapport à l'entrée.

<!--en:e1dd1834-->
Afin de vérifier ces formules de forme de sortie en code, nous définissons d'abord une petite fonction auxiliaire. Comme les couches convolutives intégrées attendent des entrées quadridimensionnelles portant les axes de lot et de canal, `comp_conv2d` insère deux dimensions unitaires autour d'une entrée 2D, applique la couche, puis retire ces dimensions supplémentaires du résultat.

<!--en:d7eff6ba-->
Pour un noyau $3\times 3$, un remplissage préservant la forme requiert $p = (3-1)/2 = 1$ (`padding=1` dans le code). Appliquer cette couche à une entrée $8\times 8$ doit laisser la forme spatiale inchangée à $8\times 8$.

<!--en:12bf77dd-->
Dans Keras, `Conv2D` accepte `padding='valid'` (aucun remplissage) ou `padding='same'` (taille de sortie $\lceil n/s \rceil$, ce qui équivaut au remplissage symétrique $(k-1)/2$ au pas 1 pour $k$ impair) ; des largeurs de remplissage personnalisées s'obtiennent avec `ZeroPadding2D` suivi de `padding='valid'`. Les entrées adoptent la disposition canaux en dernier : `(batch, height, width, channel)`.

<!--en:8b11f2c1-->
`nnx.Conv` utilise par défaut `padding='SAME'` et accepte également `'VALID'`, un entier (ou un n-uplet par axe), `'REFLECT'` ou `'CIRCULAR'`. Les entrées adoptent la disposition canaux en dernier : `(batch, height, width, channel)`.

<!--en:093e8cb5-->
### Valeurs de remplissage

<!--en:8a2b4aa3-->
Le remplissage par des zéros suppose implicitement que l'image est entourée de pixels noirs hors de son cadre. Plus formellement, le remplissage définit une *condition aux limites* : une règle fournissant des valeurs au-delà du bord de l'image, là où aucune mesure n'existe. Pour observer l'effet du remplissage par des zéros sur la sortie, entourons une image uniforme $5\times 5$ remplie de uns d'un pixel de zéros de chaque côté et calculons sa corrélation croisée avec un noyau $3\times 3$ rempli de uns à l'aide de `corr2d` de la :numref:`sec_conv_layer`. Chaque élément de sortie compte alors combien de vrais pixels de l'image tombent dans sa fenêtre.

<!--en:ea31b813-->
Les sorties intérieures valent 9, celles des bords tombent à 6 et celles des coins à 4 : bien que l'image initiale soit parfaitement uniforme, la couche perçoit un cadre sombre tout autour. Ce cadre artificiel se propage vers l'intérieur au fil des couches suivantes, qui peuvent apprendre à s'en servir comme repère de position implicite ; parallèlement, ces artefacts de bord peuvent créer des angles morts près du périmètre où le réseau répond faiblement :cite:`Alsallakh.Kokhlikyan.Miglani.ea.2020`. Deux variantes courantes évitent d'introduire des zéros : le *remplissage par réflexion* reflète les pixels en miroir par rapport au bord, tandis que le *remplissage par répétition* prolonge vers l'extérieur les valeurs du bord. Tous deux transforment une image constante en une sortie constante, ce qui les rend prisés dans les réseaux de génération et de restauration d'images, où un assombrissement des bords apparaîtrait directement dans les pixels générés. Dans les réseaux de classification, toutefois, le remplissage par des zéros demeure le choix standard, car il est simple et peut être appliqué implicitement par des noyaux rapides sans allouer un tenseur élargi.

<!--en:d3ceace8-->
## Pas

<!--en:03c515ae-->
### Convolution à pas supérieur à un

<!--en:27f9c895-->
Conserver une image $224\times 224$ à pleine résolution d'un bout à l'autre d'un réseau est à la fois coûteux et lent pour agréger le contexte global : chaque canal contient 50 176 positions spatiales par couche et, comme chaque convolution $3\times 3$ n'élargit le champ de vision d'une unité que de deux pixels, il faudrait plus de 100 couches avant qu'une unité isolée ne puisse voir l'image entière. Déplacer la fenêtre de convolution sur l'entrée par incréments plus grands résout ces deux problèmes d'un coup, en réduisant la résolution spatiale ainsi que la profondeur nécessaire pour capter le contexte global.

<!--en:e072585d-->
Jusqu'ici, notre fenêtre glissante avançait d'un pixel à la fois le long de chaque ligne et de chaque colonne. Nous appelons la taille de ce déplacement en hauteur et en largeur le *pas*. Avec un pas vertical $s_\textrm{h}$ et un pas horizontal $s_\textrm{w}$, la couche n'évalue le noyau qu'une ligne sur $s_\textrm{h}$ et une colonne sur $s_\textrm{w}$, divisant le nombre d'éléments de sortie par un facteur d'environ $s_\textrm{h} s_\textrm{w}$. La :numref:`img_conv_stride` illustre un pas vertical de 3 et un pas horizontal de 2 sur l'entrée complétée de la :numref:`img_conv_pad` (un choix asymétrique qui permet de distinguer aisément les deux axes). Chaque sortie colorée reprend la couleur de la fenêtre qui l'a produite : l'élément bleu vaut $0\times0+0\times1+1\times2+2\times3=8$ à partir d'une fenêtre décalée de deux colonnes à droite de la première, et l'élément orange vaut $0\times0+6\times1+0\times2+0\times3=6$ à partir d'une fenêtre décalée de trois lignes vers le bas. Avancer de deux colonnes supplémentaires vers la droite ferait sortir la fenêtre du bord droit de l'entrée complétée, ce qui laisse deux sorties par ligne.

<!--en:cc8e31e5-->
![Corrélation croisée avec des pas de 3 et de 2 en hauteur et en largeur, respectivement. Chaque sortie colorée reprend la couleur de la fenêtre qui la produit.](../img/conv-stride.svg)

<!--en:fa2e28db-->
Pour déterminer la hauteur de sortie dans le cas général, notons que la fenêtre démarre à la ligne 0 de l'entrée complétée et doit tenir entièrement dans les $n_\textrm{h}+2p_\textrm{h}$ lignes. Ses lignes de départ valides sont $0, s_\textrm{h}, 2s_\textrm{h}, \ldots$ jusqu'à $n_\textrm{h}+2p_\textrm{h}-k_\textrm{h}$. En appliquant le même raisonnement à la largeur, on obtient une forme de sortie égale à

<!--en:e7574d4d-->
Ici, la partie entière par défaut compte combien de pas complets la fenêtre peut effectuer après son placement initial, et le terme $+1$ comptabilise cette position de départ. La vérification sur la :numref:`img_conv_stride` donne $\lfloor 3/3\rfloor+1=2$ lignes et $\lfloor 3/2\rfloor+1=2$ colonnes, tandis que poser $s_\textrm{h}=s_\textrm{w}=1$ redonne notre formule précédente avec remplissage. Lorsque nous associons un pas à un remplissage préservant la forme ($2p_\textrm{h}=k_\textrm{h}-1$), la hauteur de sortie se simplifie en $\lfloor (n_\textrm{h}-1)/s_\textrm{h}\rfloor+1=\lceil n_\textrm{h}/s_\textrm{h}\rceil$ : un pas $s$ divise la résolution spatiale par $s$, en arrondissant à l'entier supérieur.

<!--en:c84b7c96-->
Une couche de sous-échantillonnage très répandue, employée dans toute la famille ResNet (:numref:`sec_resnet`), est une convolution $3\times 3$ de remplissage 1 et de pas 2. Appliquée à notre entrée $8\times 8$, elle divise par deux les deux dimensions spatiales pour donner $4\times 4$.

<!--en:b8c52bcd-->
Au pas 2 sur une entrée de taille paire, `padding='same'` ajoute une ligne et une colonne en bas et à droite mais aucune en haut ni à gauche, de sorte que la sortie $i$ est centrée sur le pixel d'entrée $2i+1$ plutôt que $2i$. Utiliser `ZeroPadding2D(1)` suivi de `padding='valid'` ajoute un remplissage de 1 des deux côtés.

<!--en:1fa12c06-->
La hauteur et la largeur n'ont pas besoin de partager la même taille de noyau, le même remplissage ni le même pas ; la formule de forme de sortie s'applique indépendamment sur chaque axe.

<!--en:1efa53f7-->
Un cas particulier important se présente lorsque le pas est égal à la taille du noyau et que le remplissage est nul : les fenêtres partitionnent alors l'entrée en tuiles disjointes. Par exemple, une convolution $16\times 16$ de pas 16 découpe une image $224\times 224$ en une grille $14\times 14$ de patchs et projette chaque patch sur un vecteur de canaux de sortie. Cet étage de découpage en patchs (patchify) est la manière dont les transformeurs de vision convertissent des images en séquences de jetons, et plusieurs CNN modernes s'ouvrent sur cette même opération.

<!--en:3615417b-->
Lorsque la hauteur et la largeur partagent les mêmes réglages, nous omettons les indices et notons simplement $p$ et $s$. Sauf mention contraire, une couche convolutive utilise par défaut un pas de 1 et un remplissage nul ($p=0$).

<!--en:0dd739bf-->
Dans `nnx.Conv`, en revanche, le réglage par défaut est `padding='SAME'`.

<!--en:1754b416-->
### Le pas et le champ récepteur

<!--en:f1d9d49c-->
Dans la :numref:`sec_conv_layer`, nous avons vu qu'au pas 1 chaque couche $k\times k$ élargit le champ récepteur de $k-1$ pixels par axe, ne produisant qu'une croissance linéaire avec la profondeur. Le pas accélère considérablement cette croissance. Après une couche de pas 2, deux éléments adjacents de sa sortie correspondent à des positions distantes de deux pixels dans l'image initiale ; par conséquent, un noyau $3\times 3$ ultérieur élargit le champ récepteur de $(3-1)\cdot 2=4$ pixels d'entrée au lieu de

<!--en:ed79abf2-->
2. Plus généralement, un seul déplacement dans l'entrée de la couche $i$ couvre $\prod_{j<i} s_j$ pixels de l'image initiale, de sorte qu'une unité située au sommet d'une pile de $L$ couches de tailles de noyau $k_i$ et de pas $s_i$ possède un champ récepteur de largeur

<!--en:0575ddb9-->
où le produit vide pour $i = 1$ vaut 1 par convention. Chaque couche apporte l'étendue de son noyau mesurée en pixels de l'image initiale ; fixer tous les pas à 1 ramène chaque terme à $k_i-1$, retrouvant la croissance linéaire de la :numref:`sec_conv_layer`. Remarquons que le remplissage n'intervient pas dans la formule : il détermine quelles positions de sortie existent, et non la largeur du patch qu'observe chaque unité. En comparant deux piles de trois couches convolutives $3\times 3$, des pas $(1, 1, 1)$ donnent $r = 1+2+2+2 = 7$, tandis que des pas $(2, 2, 1)$ font plus que doubler la portée à $r = 1+2+4+8 = 15$.

<!--en:a1f9471a-->
Comme chaque pas multiplie la portée effective de toutes les couches situées au-dessus de lui, le champ récepteur croît géométriquement tant que le sous-échantillonnage se poursuit. Après cinq étages de pas 2 (architecture typique des classifieurs d'images opérant sur des entrées $224\times 224$), un unique déplacement dans la carte de caractéristiques couvre 32 pixels d'entrée, permettant aux unités supérieures d'embrasser l'image entière en une poignée de couches seulement.

<!--en:551ff1e1-->
## Dilatation

<!--en:6059ce21-->
### Convolution dilatée

<!--en:8bcefe89-->
Les convolutions à pas supérieur à un achètent un vaste champ récepteur au prix d'une perte de résolution spatiale. Pour certaines tâches, cependant, nous voulons à la fois un large contexte et une sortie en chaque pixel d'entrée. Agrandir simplement le noyau offrirait une vue plus large, mais son nombre de paramètres et son coût de calcul croissent quadratiquement avec la taille du noyau. Tandis que le remplissage et le pas contrôlent *l'endroit* où est placé le noyau, la dilatation modifie *l'espacement interne du noyau lui-même* : une *convolution dilatée* :cite:`yu2016dilated` insère des intervalles entre poids adjacents afin de les évaluer à une distance de $d$ pixels les uns des autres, où $d$ désigne le taux de *dilatation*. Un noyau $k\times k$ de dilatation $d$ ne comporte toujours que $k^2$ poids apprenables, mais couvre une *taille de noyau effective* de

<!--en:74641642-->
pixels le long de chaque axe, en sautant $d-1$ pixels entre deux prises consécutives. Poser $d=1$ redonne la convolution dense ordinaire. La :numref:`fig_conv_dilation` compare un noyau $3\times 3$ pour $d=1$ et $d=2$ : avec une dilatation de 2, les mêmes neuf poids couvrent une empreinte $5\times 5$ en échantillonnant un pixel sur deux, tout en n'exigeant toujours que neuf multiplications par position de sortie.

<!--en:23b2b719-->
![Un noyau $3\times 3$ de dilatation 1 et de dilatation 2. À la dilatation 2, ses neuf poids couvrent une empreinte $5\times 5$.](../img/arch-conv-dilation.svg)

<!--en:51ef77b5-->
Du point de vue des dimensions de sortie, un noyau dilaté se comporte exactement comme un noyau dense de taille $k'$. En remplaçant $k$ par $k' = d(k-1)+1$ dans notre formule avec pas, nous obtenons une expression unifiée de la taille de sortie le long d'un axe pour un remplissage, un pas et une dilatation quelconques :

<!--en:86ea3af7-->
qui s'applique indépendamment en hauteur et en largeur avec leurs paramètres respectifs $n$, $k$, $p$, $s$ et $d$. Poser $d=1$ redonne la formule avec pas, et poser $s=1$ ainsi que $p=0$ nous ramène jusqu'à $n-k+1$. Sur notre entrée $8\times 8$, un noyau $3\times 3$ de dilatation 2 doit donc produire la même forme de sortie $4\times 4$ qu'un noyau dense $5\times 5$.

<!--en:91f42d5c-->
### La dilatation et le champ récepteur

<!--en:b3e58ac7-->
Au pas 1, une couche dilatée élargit le champ récepteur de $k'-1 = d(k-1)$ pixels, de sorte que l':eqref:`eq_receptive_field` reste valable dès lors que chaque $k_i$ est remplacé par sa taille effective $k'_i$. Si nous doublons le taux de dilatation à chaque couche, $d_i = 1, 2, 4, \ldots, 2^{L-1}$, une pile de $L$ couches à noyaux $3\times 3$ atteint un champ récepteur de largeur $1 + 2(1 + 2 + \cdots + 2^{L-1}) = 2^{L+1}-1$. Tout comme une pile à pas supérieur à un, son champ récepteur croît exponentiellement avec la profondeur, alors même que chaque couche conserve la pleine résolution spatiale de l'entrée.

<!--en:f861b4b8-->
La :numref:`fig_conv_rf_towers` illustre côte à côte ces deux stratégies. Le panneau (a) montre notre empilement à pas $(2, 2, 1)$ : les trois couches ajoutent $2$, $4$ et $8$ pixels au champ de vision de l'unité supérieure, atteignant 15 pixels d'entrée au total. Le panneau (b) obtient exactement le même champ récepteur de 15 pixels avec un pas de 1 et des dilatations $(1, 2, 4)$, reliant l'unité supérieure à l'entrée par le même schéma exact de connexions. L'unique différence réside dans la densité spatiale : la pile à pas > 1 ne retient qu'une position spatiale sur quatre, tandis que la pile dilatée les évalue toutes. En effet, sans remplissage et à poids partagés, la sortie de la pile à pas > 1 coïncide simplement avec un élément sur quatre de la sortie de la pile dilatée, même lorsqu'une non-linéarité élément par élément est appliquée après chaque couche. Cela rend les convolutions dilatées particulièrement précieuses pour les tâches de *prédiction dense* telles que la segmentation sémantique, où nous devons attribuer une étiquette de classe à chaque pixel tout en exploitant un large contexte environnant :cite:`yu2016dilated`. La contrepartie réside dans le coût en calcul et en mémoire, puisque chaque couche doit traiter des cartes de caractéristiques à pleine résolution ; une autre approche consiste à sous-échantillonner par le pas, puis à restaurer ultérieurement la résolution spatiale au moyen de couches de sur-échantillonnage apprises telles que la convolution transposée de la :numref:`sec_transposed_conv`.

<!--en:5f14ab5c-->
![Champ récepteur de l'unité supérieure de trois couches empilées à noyau de taille 3, en dimension un. Les cellules représentent les positions calculées par chaque couche, les cellules grisées celles dont dépend l'unité supérieure et les traits les prises du noyau. (a) Pas 2, 2, 1 : la couche 1 conserve une position sur deux, les couches 2 et 3 une sur quatre. (b) Pas 1 avec dilatations 1, 2, 4 : chaque couche conserve toutes les positions. Les deux unités supérieures voient les mêmes 15 pixels d'entrée.](../img/conv-rf-towers.svg)

<!--en:282a444e-->
Jusqu'à présent, tous les exemples de cette section ont opéré sur une entrée monocanal avec un seul noyau. Les images réelles comportent plusieurs canaux de couleur, et des couches cachées utiles détectent simultanément des dizaines ou des centaines de motifs distincts. Nous levons ces deux restrictions à la :numref:`sec_channels`.

<!--en:30ac03ff-->
## Résumé

<!--en:68ea0e27-->
Sans remplissage, une convolution réduit son entrée de $k-1$ pixels le long de chaque axe et échantillonne les pixels de bord dans bien moins de fenêtres que les pixels intérieurs. Ajouter $(k-1)/2$ pixels de remplissage de chaque côté d'un noyau impair préserve la forme d'entrée et maintient chaque sortie centrée sur son pixel d'entrée correspondant, bien que le remplissage par des zéros introduise une condition aux limites que les couches profondes peuvent détecter. Employer un pas $s > 1$ n'évalue qu'une position de fenêtre sur $s$, réduisant la résolution spatiale et le volume de calcul d'un facteur d'environ $s$ par axe tout en faisant croître géométriquement le champ récepteur des couches supérieures. Enfin, une dilatation $d$ espace les poids d'un noyau sur une empreinte effective de taille $d(k-1)+1$, faisant croître exponentiellement le champ récepteur à pleine résolution sans ajouter de paramètres. Ces trois mécanismes sont réunis au sein d'une unique formule de forme de sortie, l':eqref:`eq_conv_output_shape`.

<!--en:2294243a-->
## Exercices

<!--en:a4611816-->
1. [code] **Remplissage miroir.** Le remplissage miroir, également appelé remplissage par réflexion, prolonge un tenseur en reflétant ses éléments par rapport au bord sans répéter l'élément du bord : compléter le vecteur $(1, 2, 3)$ d'un élément de chaque côté donne $(2, 1, 2, 3, 2)$.
    1. Implémentez un remplissage miroir d'un élément sur chaque côté d'un tenseur bidimensionnel et vérifiez le résultat à la main sur un tenseur $3 \times 3$ à coefficients distincts.
    1. Reprenez le calcul de la :numref:`subsec_padding_values` avec un remplissage miroir au lieu du remplissage par des zéros, puis expliquez le résultat obtenu.
    1. Considérez la rampe $5\times 5$ définie par $x_{ij} = j$ et le noyau $3\times 3$ dont tous les coefficients valent $\frac{1}{9}$. Montrez qu'à l'intérieur, la sortie est égale à l'entrée. Calculez les sorties de la première et de la dernière colonne sous remplissage par des zéros et sous remplissage miroir, puis trouvez un mode de remplissage reproduisant exactement la rampe.

<!--en:5b3a3c91-->
2. **Dilatation et quadrillage.** Un réseau empile quatre convolutions $3 \times 3$ de pas 1. La progression de dilatations par doublement $(1, 2, 4, 8)$ confère à un élément de sortie un champ récepteur de côté $31$. Comparez-la à la progression constante $(4, 4, 4, 4)$.
    1. Utilisez l':eqref:`eq_receptive_field`, en remplaçant chaque noyau par sa taille effective, afin de calculer le champ récepteur de la progression constante.
    1. Pour chacune des deux progressions, déterminez de quels pixels situés à l'intérieur du champ récepteur dépend réellement la sortie, et dénombrez-les. Une progression dont la sortie ne dépend que d'un sous-réseau clairsemé au sein de son champ récepteur est dite présenter un effet de *quadrillage*.
    1. Donnez une raison pour laquelle cet effet de quadrillage est nuisible aux tâches de prédiction dense telles que la segmentation.
    1. ● Énoncez une condition sur les dilatations $d_1, \ldots, d_L$ d'une pile de convolutions $3 \times 3$ de pas 1 garantissant que la sortie dépend de chaque pixel de son champ récepteur, et démontrez que cette condition est suffisante.

<!--en:47f1579b-->
3. **Pas face aux dilatations.** Considérez les deux empilements unidimensionnels de la :numref:`fig_conv_rf_towers`, sans remplissage, partageant les mêmes noyaux $\mathbf{w}_1, \mathbf{w}_2, \mathbf{w}_3$ de taille 3 et dotés d'une non-linéarité élément par élément après chaque couche.
    1. Écrivez la sortie de chaque pile à la position $i$ en fonction de l'entrée, et montrez que la sortie de la pile à pas > 1 en position $i$ est égale à la sortie de la pile dilatée en position $4i$.
    1. Pour une entrée de longueur $n$, comptez le nombre de multiplications effectuées par chaque pile, en négligeant les effets de bord.
    1. Généralisez la première question : quelles dilatations reproduisent une pile de pas $s_1, \ldots, s_L$ ?

<!--en:f87c6e0f-->
4. **Formes à travers un étage d'entrée.** Une image $224\times 224$ traverse quatre couches : une convolution $7\times 7$ de remplissage 3 et de pas 2, une convolution $3\times 3$ de remplissage 1 et de pas 2, puis deux convolutions $3\times 3$ de remplissage 1 et de pas 1.
    1. Indiquez la hauteur de sortie de chaque couche.
    1. Utilisez l':eqref:`eq_receptive_field` pour calculer le champ récepteur d'une unité de la dernière couche. Quelle fraction de la largeur de l'image voit-elle ?
    1. Remplacez les deux premières couches par une unique convolution $4\times 4$ de pas 4 sans remplissage, la couche de découpage en patchs étudiée dans cette section. Donnez de nouveau la hauteur de sortie et le champ récepteur. Deux fenêtres voisines de la première couche se chevauchent-elles encore ?

<!--en:9c565944-->
[Discussions](https://d2l.discourse.group/t/67)

<!--en:da98f5a3-->
[Discussions](https://d2l.discourse.group/t/68)

<!--en:5f479630-->
[Discussions](https://d2l.discourse.group/t/272)

<!--en:3dee25a1-->
[Discussions](https://d2l.discourse.group/t/17997)

<!--en:6d38b3e3-->
Remplissage, pas et dilatation<br>**contrôle des bords · sous-échantillonnage spatial · empreintes dilatées · croissance du champ récepteur**

<!--en:3dea6ae0-->
::: {.slide title="Trois dilemmes géométriques des convolutions élémentaires"}

<!--en:bf18c1e6-->
[Motivation et compromis spatiaux]{.kicker}

<!--en:3bb2a0d7-->
- **Érosion des bords $\to$ Remplissage ($p$) :** dix couches $5 \times 5$ sans remplissage réduisent une image $240 \times 240$ à $200 \times 200$ (perdant 30 % de sa surface) ; le remplissage $p = (k-1)/2$ préserve la résolution.

<!--en:70fb56da-->
- **Croissance linéaire lente du champ récepteur $\to$ Pas ($s$) :** des couches $3 \times 3$ de pas 1 exigent $>110$ couches pour couvrir $224 \times 224$ ; un pas $s > 1$ fait croître la portée géométriquement.

<!--en:bc39ba1f-->
- **Contexte à pleine résolution $\to$ Dilatation ($d$) :** espace les prises du noyau de $d$ pixels sans ajouter de paramètres.

<!--en:f589c777-->
::: {.slide title="Pourquoi les convolutions sans remplissage sous-échantillonnent les bords"}

<!--en:9339a7d9-->
[Exploitation des pixels de bord]{.kicker}

<!--en:06442400-->
Même au sein d'une unique couche $k \times k$ sans remplissage, les pixels proches du bord du cadre participent à bien moins de fenêtres glissantes que les pixels intérieurs :

<!--en:4eb9a971-->
- **Écart entre intérieur et coins :** tout pixel intérieur situé à une distance $\ge k-1$ du bord participe à $k^2$ fenêtres ($25$ fenêtres pour un noyau $5 \times 5$), un pixel de bord apparaît dans au plus $k$ fenêtres et un pixel de coin n'apparaît que dans **1 seule fenêtre**.

<!--en:6d4d3d27-->
- **Biais cumulatif vers le centre :** au fil des couches empilées, les convolutions sans remplissage sous-pondèrent exponentiellement l'information située près du périmètre de l'image.

<!--en:f3365d64-->
::: {.slide title="Le remplissage par des zéros restaure les bords et les dimensions de sortie"}

<!--en:0d99853e-->
[Remplissage symétrique par côté]{.kicker}

<!--en:117a0d0a-->
Entourer l'entrée de $p_\textrm{h}$ lignes de zéros en haut comme en bas et de $p_\textrm{w}$ colonnes à gauche comme à droite étend la grille d'entrée effective à $(n_\textrm{h} + 2p_\textrm{h}) \times (n_\textrm{w} + 2p_\textrm{w})$ :

<!--en:977dd02e-->
- **Remplissage préservant la forme (« same ») :** poser $p_\textrm{h} = (k_\textrm{h}-1)/2$ et $p_\textrm{w} = (k_\textrm{w}-1)/2$ compense la réduction de $k - 1$ afin que la sortie conserve la taille $n_\textrm{h} \times n_\textrm{w}$.

<!--en:5646658d-->
- **Exemple (entrée $3 \times 3$, $p=1$, noyau $2 \times 2$) :** le remplissage étend $3 \times 3 \to 5 \times 5$, donnant une sortie $4 \times 4$ au lieu de $2 \times 2$.

<!--en:93818bda-->
::: {.slide title="Pourquoi les noyaux convolutifs sont presque toujours impairs"}

<!--en:bb86dc3f-->
[Alignement des grilles sous remplissage symétrique]{.kicker}

<!--en:7b285dec-->
- **Taille impaire $k \in \{1, 3, 5, 7\}$ :** $k - 1$ est pair, de sorte que $p = (k-1)/2$ complète les deux côtés à parts égales et centre chaque fenêtre sur le pixel d'entrée $(i, j)$.

<!--en:6e568516-->
- **Inconvénient d'un $k$ pair :** $k - 1$ est impair, imposant un remplissage asymétrique ($p_{\textrm{left}} \ne p_{\textrm{right}}$) et un décalage de coordonnées d'un demi-pixel entre les couches.

<!--en:557484f9-->
::: {.slide title="Vérifier en code le remplissage préservant la forme"}

<!--en:5c731266-->
[Fonction auxiliaire d'ajout des axes de lot et de canal]{.kicker}

<!--en:62ed7b52-->
Les couches convolutives 2D intégrées attendent des tenseurs 4D comportant les axes de lot et de canal. La fonction auxiliaire `comp_conv2d` entoure une matrice 2D $(H, W)$ de dimensions unitaires de lot et de canal, puis renvoie la sortie spatiale 2D :

<!--en:ced56228-->
::: {.slide title="Écueils aux bords : le remplissage par des zéros comme cadre sombre"}

<!--en:7fd77227-->
[Fuite positionnelle implicite et remplissage par réflexion ou répétition]{.kicker}

<!--en:aac66a79-->
- **Assombrissement des bords ($9 \to 6 \to 4$) :** le remplissage par des zéros crée un cadre sombre artificiel qui divulgue la position spatiale absolue aux couches profondes.

<!--en:35f2275d-->
- **Solution générative :** le remplissage par réflexion ou par répétition maintient une intensité constante jusqu'au bord.

<!--en:df9ca757-->
::: {.slide title="Convolutions à pas supérieur à un : sous-échantillonner la grille"}

<!--en:29df5332-->
[Déplacer la fenêtre glissante de s > 1 pixels]{.kicker}

<!--en:b707d505-->
Au lieu d'évaluer le noyau en chaque pixel ($s = 1$), un pas vertical $s_\textrm{h}$ et un pas horizontal $s_\textrm{w}$ décalent la fenêtre de $s_\textrm{h}$ lignes et $s_\textrm{w}$ colonnes à chaque étape :

<!--en:1a429866-->
- **Exemple ($s_\textrm{h} = 3$, $s_\textrm{w} = 2$ sur une entrée $3 \times 3$ complétée) :**
  - Fenêtre supérieure gauche (gris) : $0\cdot 0 + 0\cdot 1 + 0\cdot 2 + 0\cdot 3 = 0$.
  - Décalage de 2 colonnes vers la droite (bleu) : $0\cdot 0 + 0\cdot 1 + 1\cdot 2 + 2\cdot 3 = 8$.
  - Décalage de 3 lignes vers le bas (orange) : $0\cdot 0 + 6\cdot 1 + 0\cdot 2 + 0\cdot 3 = 6$.

<!--en:e66b8254-->
- **Économie de calcul :** n'évaluer qu'une ligne et une colonne sur $s$ réduit les activations de sortie et les multiplications-additions d'un facteur $s_\textrm{h} s_\textrm{w}$.

<!--en:9dd2c78f-->
::: {.slide title="Établir la formule de forme de sortie avec pas"}

<!--en:03440481-->
[Compter les pas valides plus la position de départ]{.kicker}

<!--en:aaa04f58-->
- **Décompte des pas :** après avoir placé la première fenêtre de taille $k$ à l'indice $0$, les $n + 2p - k$ pixels restants accueillent $\lfloor (n+2p-k)/s \rfloor$ déplacements de pas $s$.

<!--en:1319c338-->
- **Avec un remplissage « same » ($2p = k - 1$) :** se simplifie en $h_\textrm{o} = \lceil n / s \rceil$, divisant proprement la résolution par $s$.

<!--en:b3420b9f-->
::: {.slide title="Sous-échantillonnage par le pas en code et schémas d'architecture"}

<!--en:1987095f-->
[Trois régimes canoniques de remplissage et de pas]{.kicker}

<!--en:c6bd4b18-->
- **Trois régimes standard :** préserver la résolution ($k=3, p=1, s=1$), diviser la résolution par deux aux transitions d'étages ($k=3, p=1, s=2$), ou découper en jetons disjoints ($p=0, s=k$).

<!--en:02004b37-->
::: {.slide title="Croissance géométrique du champ récepteur avec le pas"}

<!--en:648e90dc-->
[Comment les premiers pas multiplient tous les noyaux en aval]{.kicker}

<!--en:67c223c5-->
- **Multiplicateur cumulatif $\prod_{j < i} s_j$ :** chaque pas précoce multiplie la portée spatiale de toutes les couches situées au-dessus de lui (et ne dépend pas du remplissage $p$).

<!--en:438b240d-->
- **Portée linéaire face à la portée géométrique :** trois couches $3 \times 3$ couvrent $r = 7$ pour $s=(1,1,1)$, contre $r = 15$ pour $s=(2,2,1)$.

<!--en:305a4fe8-->
::: {.slide title="Convolutions dilatées : élargir l'empreinte au pas 1"}

<!--en:bb3c4876-->
[Espacer les prises du noyau selon le taux de dilatation d]{.kicker}

<!--en:1b40ed45-->
Lorsqu'une tâche exige un large champ récepteur *sans* perte de résolution spatiale (p. ex. en segmentation sémantique par pixel), la **dilatation** insère des intervalles de $d - 1$ pixels entre les prises adjacentes du noyau :

<!--en:512b62ba-->
- **Taille de noyau effective $k'$ :** un noyau $k \times k$ de taux de dilatation $d$ s'étend sur :
  $$k' = k + (k - 1)(d - 1) = d(k - 1) + 1$$

<!--en:f173637d-->
- **Zéro paramètre ni FLOP supplémentaire :** pour $d = 2$, un noyau $3 \times 3$ couvre une empreinte $5 \times 5$ ($k' = 2(2)+1 = 5$) avec seulement **$9$ poids et $9$ multiplications-additions** par pixel au lieu de $25$.

<!--en:85bc43f9-->
::: {.slide title="Formule unifiée de forme : remplissage, pas et dilatation"}

<!--en:4618cf50-->
[Substituer la taille de noyau effective k' = d(k - 1) + 1]{.kicker}

<!--en:e0579832-->
Remplacer $k$ par $k' = d(k - 1) + 1$ dans la formule de taille de sortie avec pas fournit une unique équation générale régissant toute couche convolutive le long d'un axe :

<!--en:fc33cfa0-->
- **Vérification élémentaire :** sur une entrée $8 \times 8$ sans remplissage ($p=0, s=1$), un noyau $3 \times 3$ de dilatation $d=2$ possède une taille effective $k' = 5$ et produit exactement la même forme de sortie $4 \times 4$ qu'un noyau dense $5 \times 5$.

<!--en:4d83de10-->
::: {.slide title="Piles à pas > 1 ou dilatées : portée et densité"}

<!--en:beaa7f85-->
[Comparer des pas (2, 2, 1) à des dilatations (1, 2, 4)]{.kicker}

<!--en:d81317fb-->
Remplacer $k_i - 1$ par $k'_i - 1 = d_i(k_i - 1)$ dans la formule du champ récepteur montre que doubler les taux de dilatation $d_i = 2^{i-1}$ au pas 1 fait croître le champ récepteur **exponentiellement** ($r = 2^{L+1} - 1$ pour des noyaux $3 \times 3$) :

<!--en:3e852a96-->
- **(a) Pile à pas > 1 ($s = 2, 2, 1$, $d = 1, 1, 1$) :** atteint $r = 1 + 2 + 4 + 8 = 15$ pixels d'entrée, en sous-échantillonnant à 1 position spatiale sur 4 ($16\times$ moins coûteux en 2D).

<!--en:36154d31-->
- **(b) Pile dilatée ($s = 1, 1, 1$, $d = 1, 2, 4$) :** atteint exactement la même portée $r = 1 + 2(1) + 2(2) + 2(4) = 15$ pixels d'entrée via le même câblage de prises, tout en évaluant **chaque position spatiale** à pleine résolution.

<!--en:652eda86-->
::: {.slide title="Écueil système : artefacts de quadrillage de la dilatation"}

<!--en:9567807f-->
[Pourquoi des dilatations constantes créent des réseaux aveugles]{.kicker}

<!--en:c8829717-->
- **Le risque de quadrillage :** une dilatation constante $d = (4, 4, 4, 4)$ n'échantillonne que les décalages $(i+4a, j+4b)$, ne lisant que $81$ pixels sur $1{,}089$ ($7.4\%$) dans sa boîte $33 \times 33$.

<!--en:1f0f86cf-->
- **Aveugle aux structures fines :** de petits objets tombant entre les lignes espacées de $4$ pixels du réseau ne touchent jamais un poids.

<!--en:b7405c20-->
- **Remède exponentiel :** une progression par doublement $d = (1, 2, 4, 8)$ comble chaque intervalle et assure une couverture dense à $100\%$ ($r = 31$).

<!--en:8c9c2da1-->
::: {.slide title="Vérification des acquis : formes et champs récepteurs"}

<!--en:26a317d8-->
[Vérification des acquis]{.kicker}

<!--en:a52334f7-->
Questions de synthèse sur les équations unifiées de forme et de champ récepteur :

<!--en:93bcee8a-->
1. **Pile sans remplissage ou avec remplissage :** quelle forme de sortie obtient-on lorsqu'une image $28 \times 28$ traverse trois couches $5 \times 5$ sans remplissage au pas 1 ? Quel remplissage par côté $p$ préserve la forme $28 \times 28$ à travers les trois couches ?

<!--en:7a44956c-->
2. **Étage d'entrée de type ResNet :** une image $224 \times 224$ traverse une conv $7 \times 7$ ($p=3, s=2$) suivie d'une conv $3 \times 3$ ($p=1, s=2$). Quelle est la forme spatiale de sortie après chaque couche, et quel est le champ récepteur $r$ d'une unité après la seconde couche ?

<!--en:06207387-->
3. **Remplissage préservant la forme sous dilatation :** pour un noyau $3 \times 3$ de dilatation $d = 4$ et de pas $s = 1$, quel remplissage par côté $p$ préserve la hauteur et la largeur d'entrée ?

<!--en:d7036035-->
**Réponses :**
(1) Chaque couche $5 \times 5$ sans remplissage retranche $4$ pixels : $28 \to 24 \to 20 \to 16$ ($16 \times 16$). Un remplissage $p = (5-1)/2 = 2$ de chaque côté maintient $28 \times 28$.
(2) Sortie de la couche 1 : $\lfloor(224+6-7)/2\rfloor + 1 = 112 \times 112$. Sortie de la couche 2 : $\lfloor(112+2-3)/2\rfloor + 1 = 56 \times 56$. Champ récepteur après la couche 2 : $r = 1 + (7-1)(1) + (3-1)(2) = 1 + 6 + 4 = 11$ pixels.
(3) La taille effective du noyau vaut $k' = 4(3-1)+1 = 9$, de sorte qu'un remplissage préservant la forme exige $p = (k'-1)/2 = 4$ pixels par côté.

<!--en:ba43a2dd-->
::: {.slide title="Résumé et points clés"}

<!--en:ce12e85f-->
[Synthèse de la section]{.kicker}

<!--en:5c38ee2c-->
| Hyperparamètre | Effet sur la taille de sortie $n_\textrm{out}$ | Effet sur le champ récepteur $r$ | Rôle système et architectural |

<!--en:b8c6b292-->
| **Remplissage ($p$ par côté)** | Ajoute $2p$ à la longueur d'entrée effective | Aucun ($r$ ne dépend pas de $p$) | Évite l'érosion des bords ; $p = (k-1)/2$ préserve $H \times W$ pour $s=1$ |

<!--en:b8219f6e-->
| **Pas ($s$)** | Divise la longueur de sortie par $s$ ($\approx \lceil n/s \rceil$) | Multiplie par $s$ la portée de toutes les couches suivantes | Réduit les activations et les MAC d'un facteur $s^2$ ; croissance géométrique du champ récepteur |

<!--en:53776224-->
| **Dilatation ($d$)** | Étend le noyau $k \to k' = d(k-1)+1$ | Ajoute $d(k-1) \prod_{j<i} s_j$ à $r$ | Croissance exponentielle du champ récepteur à pleine résolution ($0$ paramètre en plus) |

<!--en:5c6bc7dd-->
| **Formule générale** | $\lfloor (n + 2p - d(k-1) - 1)/s \rfloor + 1$ | $1 + \sum_{i=1}^L d_i(k_i - 1)\prod_{j<i} s_j$ | Régit toutes les couches convolutives et couches de pooling 1D, 2D et 3D |

<!--en:5ec9d0bc-->
**Suite (§{sec_channels}) :** extension des convolutions des grilles 2D monocanal aux piles 3D de canaux d'entrée et de sortie, analyse du coût mémoire et calcul en $c_\textrm{i} c_\textrm{o}$, et construction de couches goulots d'étranglement $1 \times 1$.
