<!--en:de6402d5-->
# Des couches entièrement connectées aux convolutions

<!--en:eef99ec7-->
Les perceptrons multicouches du :numref:`chap_perceptrons` aplatissent chaque image en un vecteur non ordonné de nombres : ce choix convient aux données tabulaires, mais s'avère dispendieux pour les images, car l'aplatissement efface quels pixels sont voisins les uns des autres. Sur une photographie d'un mégapixel ($1000 \times 1000$) en niveaux de gris, même une modeste couche cachée de 1000 unités exige $10^6 \times 10^3 = 10^9$ poids (4 Go en fp32), et une carte cachée à pleine résolution $1000 \times 1000$ exige $10^{12}$ poids. Or les images naturelles n'ont rien de vecteurs quelconques de dimension un million : les pixels voisins sont fortement corrélés (*localité*), et un motif visuel tel qu'une moustache conserve la même signification où qu'il apparaisse dans le cadre (*équivariance par translation*).

<!--en:9ac408b5-->
Que se passe-t-il si nous imposons directement ces deux principes géométriques à une couche dense reliant une grille 2D de pixels à une grille cachée 2D ? L'équivariance par translation ramène à elle seule $10^{12}$ poids à environ $4 \times 10^6$, et restreindre chaque unité cachée à un petit voisinage local les réduit encore à quelques centaines. Ce qui survit à ces deux contraintes est une *couche convolutive*.

<!--en:11b632d3-->
## Équivariance et invariance

<!--en:12014b14-->
Le jeu pour enfants « Où est Charlie ? » (:numref:`img_waldo`) résume exactement le défi de la perception visuelle. Chaque scène fourmille de distractions et Charlie s'y dissimule à un endroit inattendu, mais *l'apparence de Charlie* ne dépend pas de *l'endroit où il se trouve*. Nous pouvons donc faire glisser un unique détecteur de Charlie sur l'ensemble de l'image, en évaluant la ressemblance de chaque patch avec Charlie selon exactement la même règle en toute position. Les pipelines modernes de détection d'objets :cite:`Girshick.Donahue.Darrell.ea.2014` et de segmentation sémantique :cite:`Long.Shelhamer.Darrell.2015` reposent directement sur cette idée.

<!--en:9adfb91b-->
![Où se cache Charlie (image reproduite avec l'aimable autorisation de William Murphy (Infomatique)) ?](../img/waldo-football.jpg)

<!--en:78a61406-->
Cette intuition dégage deux principes directeurs pour les premières couches d'un réseau de vision :

<!--en:0d9b406b-->
1. Elles doivent répondre de façon identique à un même patch local quel que soit l'endroit où il apparaît, de sorte qu'un décalage de l'entrée décale la sortie de la même quantité.

<!--en:57981b65-->
1. Elles ne doivent porter attention qu'à de petits voisinages locaux sans se soucier des régions éloignées de l'image : c'est le principe de *localité*.

<!--en:cff4ba40-->
Les couches suivantes peuvent alors composer ces réponses locales en motifs progressivement plus vastes et plus abstraits, jusqu'à produire une prédiction portant sur l'image entière.

<!--en:32911ddc-->
Pour formaliser le premier principe, notons $T_v$ l'opérateur de translation qui décale une image d'un vecteur $v = (v_1, v_2)$, déplaçant le pixel $(i, j)$ en $(i + v_1, j + v_2)$ de telle sorte que $[T_v \mathbf{X}]_{i,j} = [\mathbf{X}]_{i-v_1, j-v_2}$. Une application d'image à image $f$ est *équivariante par translation* si décaler son entrée décale sa sortie d'exactement le même vecteur, tandis qu'une application associant une étiquette à une image est *invariante par translation* si décaler son entrée laisse sa sortie strictement inchangée :

<!--en:a03a79ee-->
La :numref:`fig_why_conv_equivariance` illustre l'équivariance par translation sous la forme d'un diagramme commutatif. Ici, $f$ compare un petit gabarit à chaque fenêtre de l'image, soit exactement l'opération que nous allons établir. Décaler d'abord puis comparer ensuite produit exactement la même carte que comparer d'abord puis décaler ensuite.

<!--en:4bcbf106-->
![Équivariance par translation. L'entrée contient un patch $2\times 2$ de uns, et $f$ compare chaque fenêtre $2\times 2$ à ce patch, de sorte que la réponse vaut 4 là où une fenêtre recouvre tout le patch. Décaler l'entrée de $v = (3, 2)$ puis appliquer $f$ (ligne du bas) produit la même carte qu'appliquer $f$ puis décaler la réponse (colonne de droite).](../img/why-conv-equivariance.svg)

<!--en:62983fa5-->
Notons la répartition limpide des rôles : l'*équivariance* préserve *l'endroit* où un motif apparaît, tandis que l'*invariance* fait abstraction de sa position. Un détecteur de Charlie doit être équivariant afin que sa carte de scores suive Charlie à travers la scène ; répondre par oui ou par non à la question « Charlie figure-t-il sur cette image ? » doit en revanche être invariant, ce que l'on obtient à la fin en agrégeant spatialement la carte équivariante (par exemple en prenant son maximum).

<!--en:173ce326-->
## Contraintes sur la couche entièrement connectée

<!--en:687768a8-->
Ces deux contraintes deviennent parfaitement transparentes en dimension un, où nous pouvons représenter la matrice de poids tout entière. Considérons un signal à huit échantillons $x_0, \ldots, x_7$ envoyé par une couche entièrement connectée sur huit unités cachées, $h_i = u_i + \sum_k W_{i,k} x_k$. Sa matrice de poids $8 \times 8$ comporte 64 coefficients indépendants, représentés dans le panneau (a) de la :numref:`fig_why_conv_weight_sharing`.

<!--en:7c15e517-->
![Poids d'une couche linéaire qui envoie un signal unidimensionnel de 8 échantillons (colonnes) sur 8 unités cachées (lignes). Des couleurs identiques indiquent des poids égaux ; le blanc représente zéro. (a) Entièrement connectée : chaque poids est libre. (b) Équivariante par translation : un poids ne dépend que du décalage entre l'entrée et la sortie, si bien que la matrice est constante le long de chaque diagonale. (c) Équivariante et locale : seuls les décalages $-1$, $0$ et $1$ possèdent des poids non nuls.](../img/why-conv-weight-sharing.svg)

<!--en:50da4510-->
Qu'impose l'équivariance par translation à $\mathbf{W}$ ? En laissant provisoirement de côté les biais (notre démonstration ci-dessous montre que tous les biais doivent être égaux), injectons une impulsion unitaire comportant un unique 1 à l'échantillon $k$ : la couche renvoie la colonne $k$ de $\mathbf{W}$. Décalons cette impulsion en $k + 1$ : la couche renvoie alors la colonne $k + 1$. L'équivariance exige que la colonne $k + 1$ soit égale à la colonne $k$ décalée d'une ligne vers le bas, c'est-à-dire $W_{i+1, k+1} = W_{i, k}$. Par conséquent, $\mathbf{W}$ doit être constante le long de chaque diagonale (une matrice de *Toeplitz*), comme dans le panneau (b). Chaque diagonale correspond à un unique décalage relatif $a = k - i$, réduisant 64 poids libres à seulement 15 (les décalages de $-7$ à $7$).

<!--en:d1306670-->
La localité élague la quasi-totalité de ces 15 poids restants. Imposer à chaque unité cachée de ne consulter que ses voisins situés à une distance inférieure ou égale à 1 annule tout décalage hors de $\{-1, 0, 1\}$, ne laissant que 3 poids partagés répétés sur chaque ligne dans le panneau (c). La couche fait désormais glisser un minuscule gabarit à 3 poids sur l'ensemble du signal. Voilà toute la construction en miniature ; passer aux images 2D ajoute simplement un second indice spatial.

<!--en:c40f013b-->
Pour les images, tant l'entrée $\mathbf{X}$ que la représentation cachée $\mathbf{H}$ sont des grilles bidimensionnelles, avec le pixel d'entrée $[\mathbf{X}]_{k,l}$ en $(k, l)$ et l'unité cachée $[\mathbf{H}]_{i,j}$ en $(i, j)$. Relier chaque unité cachée à chaque pixel fait des poids un tenseur d'ordre quatre $\mathsf{W}$, accompagné d'une matrice de biais $\mathbf{U}$ :

<!--en:509475b9-->
Comme nos deux contraintes dépendent de la position d'un pixel *relativement* à l'unité cachée $(i, j)$, nous réindexons la somme par les décalages $a = k - i$ et $b = l - j$, en posant $[\mathsf{V}]_{i, j, a, b} = [\mathsf{W}]_{i, j, i+a, j+b}$ :

<!--en:82c1d42a-->
Ici, $a$ et $b$ parcourent des décalages tant positifs que négatifs. Cette réindexation est purement formelle : nous nous contentons de lire $\mathsf{W}$ le long de ses diagonales sans encore réduire le nombre de paramètres. Sur une image $1000 \times 1000$ envoyée sur une grille cachée $1000 \times 1000$, cette unique couche exige toujours $10^6 \times 10^6 = 10^{12}$ poids.

<!--en:c60a638e-->
### Équivariance par translation

<!--en:4b50c132-->
Tout comme en dimension un, une couche de la forme de l':eqref:`eq_mlp_fourth_order` est équivariante par translation si et seulement si ses poids et son biais sont indépendants de la position $(i, j)$. Vérifier que des poids partagés entraînent l'équivariance tient en une ligne ; c'est la réciproque qui rend la convolution incontournable, puisque l'équivariance ne laisse aucune autre possibilité linéaire.

<!--en:4758f4ad-->
Afin de traiter proprement les bords (là où une translation pousserait des pixels hors d'un cadre fini), nous plongeons l'image dans une grille infinie complétée par des zéros en dehors de son support, de sorte qu'aucune information ne quitte jamais la grille. Sur des images finies, l'équivariance est vérifiée strictement loin des bords, point que nous précisons à la :numref:`sec_padding`.

<!--en:227468d0-->
**Proposition.** Supposons que l'entrée (ne comportant qu'un nombre fini de pixels non nuls) et la représentation cachée vivent sur la grille infinie. La couche définie par l':eqref:`eq_mlp_fourth_order` est équivariante par translation pour tout décalage $v$ si et seulement s'il existe un scalaire $u$ et une matrice $\mathbf{K}$ tels que $[\mathbf{U}]_{i,j} = u$ et $[\mathsf{V}]_{i,j,a,b} = [\mathbf{K}]_{a,b}$ pour tous $i, j, a, b$.

<!--en:80c83d83-->
**Démonstration.** Si ni les poids ni le biais ne dépendent de $(i, j)$, alors translater l'entrée de $v$ translate directement la sortie de $v$ :

<!--en:df55eda6-->
Réciproquement, supposons la couche équivariante. L'image identiquement nulle est invariante par toute translation et a pour image $\mathbf{U}$, ce qui impose $\mathbf{U} = T_v \mathbf{U}$ pour tout $v$ : le biais est donc nécessairement une constante $u$. En retranchant $u$ des deux membres, on voit que la partie linéaire seule est également équivariante. Injectons une image comportant un unique 1 en $(k, l)$ et des zéros partout ailleurs : sa réponse en $(i, j)$ vaut $[\mathsf{W}]_{i,j,k,l}$. Translater cette impulsion de $v$ la déplace en $(k + v_1, l + v_2)$, et l'équivariance exige $[\mathsf{W}]_{i, j, k+v_1, l+v_2} = [\mathsf{W}]_{i-v_1, j-v_2, k, l}$. En posant $(k, l) = (a, b)$ et $v = (i, j)$, on obtient $[\mathsf{V}]_{i,j,a,b} = [\mathsf{W}]_{i,j,i+a,j+b} = [\mathsf{W}]_{0,0,a,b}$, qui ne dépend pas de $(i, j)$. $\blacksquare$

<!--en:159b4f9b-->
En résumé, sonder la couche à l'aide d'un unique pixel lumineux contraint toutes les positions à partager exactement les mêmes poids, réduisant la couche à

<!--en:f4f8e981-->
Chaque unité cachée applique désormais le même motif $\mathbf{K}$ centré sur ses propres coordonnées. Sur une image $1000 \times 1000$ complétée par des zéros, seuls les décalages $a, b \in [-999, 999]$ rencontrent un pixel non nul, ramenant $10^{12}$ poids à $1999^2 \approx 4 \times 10^6$.

<!--en:5d2de8a7-->
### Localité

<!--en:c55c08b0-->
Quatre millions de poids pour un seul filtre reste encore considérable, et la plupart de ces poids relient une unité cachée à des pixels situés à l'autre bout de l'image. Imposer la *localité* (en exigeant que $[\mathbf{H}]_{i,j}$ ne dépende que des pixels situés à une distance au plus $\Delta$ le long de chaque axe) annule $[\mathbf{K}]_{a, b} = 0$ dès que $|a| > \Delta$ ou $|b| > \Delta$, ce qui donne

<!--en:76bc2a3e-->
Chaque unité cachée calcule désormais une somme pondérée sur une fenêtre locale $(2\Delta+1) \times (2\Delta+1)$ centrée en $(i, j)$, à l'aide de seulement $(2\Delta+1)^2$ poids partagés et d'un biais : 9 poids pour $\Delta = 1$ (une fenêtre $3 \times 3$), ou 121 pour $\Delta = 5$. Comme $\Delta$ est typiquement bien inférieur à 10, quelques dizaines ou centaines de poids remplacent $4 \times 10^6$ tout en préservant la pleine résolution spatiale de la carte cachée.

<!--en:cc0521a8-->
L':eqref:`eq_conv-layer` définit une *couche convolutive*, brique élémentaire des *réseaux de neurones convolutifs* (CNN). La matrice partagée $\mathbf{K}$ est appelée *noyau de convolution* ou *filtre*. Parmi les premiers travaux pionniers sur le partage spatial et temporel des poids figurent les réseaux à retards temporels pour la reconnaissance vocale :cite:`Waibel.Hanazawa.Hinton.ea.1989` ainsi que les réseaux invariants par décalage proposés par :citet:`Zhang.ea.1988`.

<!--en:1eac75f5-->
Point essentiel, le nombre de paramètres est passé de $10^{12}$ à $(2\Delta + 1)^2$ en restreignant la classe d'hypothèses aux applications locales et équivariantes par translation. Ce *biais inductif* intégré (:numref:`sec_generalization_deep`) améliore spectaculairement l'efficacité d'échantillonnage chaque fois que les caractéristiques pertinentes sont locales et indépendantes de la position (comme les contours et les textures), bien qu'une couche isolée ne puisse distinguer deux patchs identiques par leur seule position absolue (par exemple un œil dans le haut d'une photo d'identité par rapport à une narine plus bas). Empiler plusieurs couches munies de non-linéarités permet aux unités plus profondes d'intégrer le contexte sur des régions progressivement plus étendues.

<!--en:e5caaa8c-->
## Convolution et corrélation croisée

<!--en:2685cbd7-->
À strictement parler, le terme de « convolution » employé en apprentissage profond est un léger abus de langage. En mathématiques, la *convolution* discrète de deux fonctions 1D vaut $(f * g)(i) = \sum_a f(a) g(i-a)$ (avec une intégrale sur $\mathbb{R}^d$), mesurant le recouvrement entre $f$ et une copie *retournée* et décalée de $g$. En deux dimensions,

<!--en:6d41e24f-->
Comparons cette expression à l':eqref:`eq_conv-layer`, qui indexe $\mathbf{X}$ en $(i + a, j + b)$ plutôt qu'en $(i - a, j - b)$. Remplacer $a$ par $-a$ et $b$ par $-b$ révèle que l':eqref:`eq_conv-layer` est la convolution mathématique de $\mathbf{X}$ avec le noyau retourné $[\mathbf{K}']_{a,b} = [\mathbf{K}]_{-a,-b}$ :

<!--en:dc12f185-->
Le retournement inverse le noyau le long des deux axes, de sorte que son poids supérieur gauche devient le poids inférieur droit (:numref:`fig_conv_flipped_kernel`).

<!--en:80c9ec72-->
![Un noyau $3 \times 3$ $\mathbf{K}$ et sa copie retournée $\mathbf{K}'$, dont les lignes et colonnes sont indexées par les décalages $a$ et $b$. Le retournement inverse les deux axes : les deux poids grisés passent des décalages $(-1, -1)$ et $(-1, 0)$ à $(1, 1)$ et $(1, 0)$. La corrélation croisée avec $\mathbf{K}$ équivaut à la convolution avec $\mathbf{K}'$.](../img/conv-flipped-kernel.svg)

<!--en:5ee1bcc7-->
L'opération sans retournement s'appelle proprement la *corrélation croisée*. Comme les noyaux des CNN sont appris à partir des données, cette distinction n'a aucun effet sur le pouvoir d'expression : une couche calculant la corrélation croisée avec $\mathbf{K}$ apprend exactement la même famille de fonctions qu'une couche convoluant avec $\mathbf{K}'$. Les frameworks d'apprentissage profond calculent une corrélation croisée et l'appellent convolution, et nous adoptons cette convention usuelle dans tout cet ouvrage.

<!--en:a2c36647-->
## Canaux

<!--en:2da7a27a-->
Jusqu'ici, nous avons traité aussi bien les entrées que les cartes cachées comme de simples grilles en niveaux de gris. Les photographies couleur réelles comportent trois valeurs d'intensité par pixel (rouge, vert et bleu), de sorte qu'une image est un tenseur d'ordre trois $\mathsf{X}$ de forme $3 \times \textrm{height} \times \textrm{width}$ et de coefficients $[\mathsf{X}]_{c,i,j}$. Ce premier axe de *canaux* associe un vecteur de caractéristiques à chaque pixel spatial, et un noyau somme à la fois sur la fenêtre spatiale locale et sur l'ensemble des canaux d'entrée.

<!--en:054e1f79-->
Point tout aussi important, un noyau unique ne produit qu'une seule carte de réponse (comme la carte de scores de Charlie dans la :numref:`fig_waldo_mask`), ne capturant qu'un seul motif visuel. Des représentations visuelles riches exigent de détecter de nombreux motifs en parallèle (contours orientés, coins, contrastes de couleur, textures), si bien que la représentation cachée $\mathsf{H}$ devient elle aussi un tenseur d'ordre trois empilé le long d'un axe de *canaux de sortie*. Chaque canal de sortie $o$ possède sa propre tranche de noyau apprise et son propre biais $u_o$, faisant de $\mathsf{K}$ un tenseur d'ordre quatre :

<!--en:65beb6c1-->
Ici, $c$ indexe les canaux d'entrée et $o$ les canaux de sortie ; nous conservons cette convention plaçant la sortie avant l'entrée tout au long du chapitre. Comme chaque canal de sortie localise où apparaît sur la grille une caractéristique apprise particulière, les canaux cachés sont également appelés *cartes de caractéristiques*, et l'ensemble de la pile alimente la couche suivante. Avec $c_\textrm{i}$ canaux d'entrée et $c_\textrm{o}$ canaux de sortie, la couche requiert $(2\Delta+1)^2 c_\textrm{i} c_\textrm{o}$ poids et $c_\textrm{o}$ biais. Une couche $3 \times 3$ envoyant une image RVB sur 64 cartes de caractéristiques ne comporte ainsi que $9 \cdot 3 \cdot 64 + 64 = 1{,}792$ paramètres, indépendamment de la résolution de l'image.

<!--en:be185e73-->
![Un détecteur de Charlie : la réponse d'un noyau correspondant à Charlie atteint un pic à son emplacement (image reproduite avec l'aimable autorisation de William Murphy (Infomatique)).](../img/waldo-mask.jpg)

<!--en:daa61dce-->
Rien dans ce raisonnement n'est propre à la dimension deux : exactement le même raisonnement conduit aux convolutions 1D glissant sur des échantillons audio ou des jetons textuels, ainsi qu'aux convolutions 3D glissant sur des trames vidéo ou des volumes d'imagerie médicale.

<!--en:904f7cf3-->
L':eqref:`eq_conv-layer-channels` constitue le socle de toute la suite de ce chapitre. Comme nous l'avons établie sur une grille infinie idéalisée, trois questions pratiques subsistent : traiter les bords d'une image finie, élargir la portion d'image visible par les unités profondes, et agréger les cartes de caractéristiques spatiales en une décision globale à l'échelle de l'image (comme savoir si Charlie apparaît *quelque part* dans la scène). Commençons toutefois par donner vie en code à l':eqref:`eq_conv-layer`.

<!--en:30ac03ff-->
## Résumé

<!--en:e36b09e5-->
Aplatir une image en un vecteur non structuré rend les couches denses d'une taille prohibitive ($10^{12}$ poids pour envoyer une image d'un mégapixel sur une grille cachée de même taille). Deux hypothèses naturelles sur les images ramènent ce décompte à quelques centaines : l'*équivariance par translation* contraint toutes les positions spatiales à partager un même noyau (comme démontré sur la grille infinie), et la *localité* restreint ce noyau à une petite fenêtre. La couche obtenue calcule une corrélation croisée (universellement appelée convolution en apprentissage profond), et l'empilement de multiples canaux d'entrée et de sortie permet à une même couche de détecter simultanément de nombreux motifs visuels tout en gardant un nombre de paramètres indépendant de la taille de l'image. Ces gains découlent directement du biais inductif : une couche convolutive renonce aux transformations quelconques dépendant de la position au profit d'une forte généralisation sur les données spatialement structurées.

<!--en:2294243a-->
## Exercices

<!--en:994fc53e-->
1. **Partage des poids sur un anneau.** Reprenez le raisonnement de la :numref:`fig_why_conv_weight_sharing` pour un signal de quatre échantillons sur une grille périodique, où l'échantillon qui suit le dernier est de nouveau le premier, de sorte qu'un décalage ne perd aucune information.
    1. Injectez tour à tour dans la couche un unique 1 en chaque échantillon et écrivez la matrice de poids $4 \times 4$ d'une couche équivariante par translation. Combien de poids libres comporte-t-elle ? Comparez avec les $2 \cdot 4 - 1 = 7$ décalages obtenus pour quatre échantillons entourés de zéros.
    1. Imposez la localité avec les décalages $-1$, $0$ et $1$. Quels coefficients de la matrice sont non nuls, et lesquels d'entre eux n'ont pas d'équivalent dans le panneau (c) de la figure ?

<!--en:21deb4f8-->
2. **Commutativité de la convolution.**
    1. Démontrez que la convolution de l':eqref:`eq_2d-conv-discrete` est commutative, c'est-à-dire $f * g = g * f$.
    1. Définissez la corrélation croisée $(f \star g)(i, j) = \sum_a \sum_b f(i+a, j+b)\, g(a, b)$, opération de l':eqref:`eq_conv-layer` d'entrée $f$ et de noyau $g$. Exprimez $(g \star f)(i, j)$ à l'aide de valeurs de $f \star g$, puis déduisez de cette expression si la corrélation croisée est commutative.

<!--en:7773c061-->
3. **Convolutions pour l'audio.** Les données audio sont souvent représentées sous la forme d'une séquence unidimensionnelle d'échantillons.
    1. Établissez l'analogue unidimensionnel de l':eqref:`eq_conv-layer`.
    1. Citez une tâche audio pour laquelle une couche locale et équivariante par translation dans le temps est bien adaptée, et une autre pour laquelle elle ne l'est pas. Justifiez chaque choix.
    1. Un spectrogramme représente un enregistrement sous la forme d'un tableau bidimensionnel dont les axes sont le temps et la fréquence, la fréquence étant exprimée sur une échelle linéaire en hertz. Pour chaque axe, indiquez si l'équivariance par translation constitue une hypothèse raisonnable et justifiez votre réponse d'après l'effet sur le son d'un décalage le long de cet axe. Répondez ensuite à la même question lorsque l'axe fréquentiel suit une échelle logarithmique.

<!--en:68319090-->
4. **Équivariance face à l'invariance.** Un classifieur convolutif calcule des cartes de caractéristiques $h(\mathsf{X})$ à l'aide d'un empilement de couches de l':eqref:`eq_conv-layer-channels` séparées par des non-linéarités, puis produit une prédiction $g(h(\mathsf{X}))$ au moyen d'une tête $g$.
    1. Supposez une grille périodique qui se referme sur elle-même, de sorte que la colonne suivant la dernière est de nouveau la première ; sur celle-ci, $h$ est équivariante par translation d'après le raisonnement de la proposition. Soit $g$ l'opération qui moyenne chaque canal de $h(\mathsf{X})$ sur toutes les positions. À l'aide de l':eqref:`eq_equivariance_invariance`, montrez que la prédiction est invariante par translation.
    1. Une image présente un unique chiffre dans l'une des neuf cases d'une grille $3 \times 3$, et la tâche consiste à identifier cette case. Expliquez pourquoi le classifieur de la première question ne peut pas résoudre cette tâche. Décrivez une tête $g$ capable de la résoudre à partir des mêmes cartes de caractéristiques $h(\mathsf{X})$.

<!--en:a755c6d5-->
5. **Équivariance par rotation.** ● La proposition de cette section a déduit le partage des poids de l'équivariance aux translations. Posez la même question pour les rotations. Sur la grille infinie de la proposition, soit $R$ la rotation d'une image de $90^\circ$ autour de l'origine, $[R\mathbf{X}]_{i,j} = [\mathbf{X}]_{-j,i}$.
    1. Montrez que la couche convolutive de l':eqref:`eq_conv-layer` vérifie $f(R\mathbf{X}) = R f(\mathbf{X})$ pour toute image $\mathbf{X}$ si et seulement si $[\mathbf{K}]_{a,b} = [\mathbf{K}]_{-b,a}$ pour tout couple de décalages $(a, b)$.
    1. Pour $\Delta = 1$, combien de poids libres possède un tel noyau ? Montrez que sa réponse à une image ne change pas lorsque l'image subit une rotation de $90^\circ$ autour du pixel évalué, si bien qu'il ne peut pas distinguer un contour vertical d'un contour horizontal.
    1. Au lieu de contraindre un seul noyau, utilisez quatre canaux de sortie dont les noyaux sont des copies d'un même noyau non contraint $\mathbf{K}$ tournées de $0^\circ$, $90^\circ$, $180^\circ$ et $270^\circ$. Montrez qu'une rotation de l'entrée fait tourner chaque carte de sortie tout en permutant circulairement les quatre canaux. Que conserve cette couche que le noyau contraint de la première question perdait ?

<!--en:ad409fba-->
[Discussions](https://d2l.discourse.group/t/64)

<!--en:23eb38f8-->
Des couches entièrement connectées aux convolutions<br>**équivariance par translation · localité · partage de poids · corrélation croisée · canaux**

<!--en:3b89280e-->
::: {.slide title="Pourquoi les couches denses échouent sur les images haute résolution"}

<!--en:c1155a99-->
[Le goulot d'étranglement du passage à l'échelle]{.kicker}

<!--en:3a97f384-->
- **Explosion quadratique du tout-à-tout :** envoyer une image $1000 \times 1000$ sur une grille cachée de même taille exige $10^{12}$ poids (**4 To** en niveaux de gris, **36 To** en RVB).

<!--en:87917efb-->
- **Même une projection étroite échoue :** projeter une image RVB de 1 mégapixel sur seulement 300 unités cachées requiert $9 \times 10^8$ poids (**3,6 Go**).

<!--en:a642b4ad-->
- **Cause profonde :** les couches denses attribuent des poids distincts à chaque couple de coordonnées entrée-sortie et ignorent la proximité spatiale 2D.

<!--en:aae17c5f-->
::: {.slide title="La perception visuelle repose sur deux symétries spatiales"}

<!--en:50ccdc3d-->
[L'intuition d'« Où est Charlie ? »]{.kicker}

<!--en:5183f8a0-->
Rechercher un motif cible au sein d'une scène visuelle encombrée illustre les deux principes géométriques qui régissent les premières couches de vision :

<!--en:51cf2a23-->
- **Apparence indépendante de la position :** l'aspect de Charlie ne dépend pas de l'endroit où il se tient, si bien qu'un même gabarit local peut balayer chaque patch de la scène.

<!--en:fa9adf73-->
- **Équivariance par translation :** décaler l'image d'entrée décale la carte de réponse du détecteur d'exactement le même vecteur.

<!--en:33378b1f-->
- **Localité :** les premiers détecteurs de caractéristiques n'ont besoin d'examiner qu'un petit voisinage autour de chaque pixel, laissant aux couches plus profondes le soin d'agréger le contexte global.

<!--en:cc3cedc3-->
::: {.slide title="Équivariance par translation et invariance par translation"}

<!--en:00a942ee-->
[Formaliser les symétries spatiales]{.kicker}

<!--en:6794dc13-->
- **Opérateur de translation $T_v$ :** décale une image de $v = (v_1, v_2)$ selon $[T_v \mathbf{X}]_{i,j} = [\mathbf{X}]_{i-v_1, j-v_2}$.

<!--en:05db6145-->
- **Équivariance ($f(T_v \mathbf{X}) = T_v f(\mathbf{X})$) :** les cartes de caractéristiques se décalent avec l'entrée, préservant *l'emplacement* des motifs pour la localisation.

<!--en:20bc109d-->
- **Invariance ($f(T_v \mathbf{X}) = f(\mathbf{X})$) :** les classifieurs d'images entières agrègent spatialement les cartes équivariantes afin que l'étiquette finale ne dépende plus des translations.

<!--en:0a7c2355-->
::: {.slide title="L'équivariance vue comme diagramme commutatif"}

<!--en:8b462a97-->
[Translater puis filtrer équivaut à filtrer puis translater]{.kicker}

<!--en:b2560476-->
Lorsque $f$ compare chaque fenêtre $2 \times 2$ à un patch $2 \times 2$ de uns, les deux chemins du diagramme produisent exactement la même grille de sortie :

<!--en:a41b1c52-->
**Invariant de commutation :** décaler l'entrée de $v = (3, 2)$ puis appliquer le filtre $f$ (chemin du bas) donne exactement la même carte de réponse qu'appliquer d'abord $f$ puis décaler la sortie de $v$ (chemin de droite).

<!--en:bcda1502-->
::: {.slide title="Intuition 1D : de 64 poids à 15, puis à 3"}

<!--en:5df8652b-->
[Structure de Toeplitz et localité en 1D]{.kicker}

<!--en:8371d424-->
Sur un signal 1D à 8 échantillons envoyé sur 8 unités cachées ($h_i = u_i + \sum_k W_{i,k} x_k$), chaque contrainte géométrique élague la matrice de poids $8 \times 8$ $\mathbf{W}$ :

<!--en:9fc3fee7-->
- **(a) Entièrement connectée (64 poids) :** chaque coefficient $W_{i,k}$ est indépendant.

<!--en:f27032e2-->
- **(b) Équivariante / Toeplitz (15 poids) :** décaler une impulsion unitaire de $k$ à $k+1$ décale la sortie d'une ligne vers le bas ($W_{i+1,k+1} = W_{i,k}$), rendant $\mathbf{W}$ constante sur chaque diagonale $a = k - i \in \{-7,\dots,7\}$.

<!--en:19279bc2-->
- **(c) Équivariante + locale (3 poids) :** restreindre chaque unité aux voisins situés à une distance $\Delta = 1$ annule toutes les diagonales vérifiant $|a| > 1$, ne laissant qu'un noyau à 3 coefficients balayant chaque ligne.

<!--en:80c82f1a-->
::: {.slide title="Réindexer une couche dense 2D par décalages relatifs"}

<!--en:b43a1599-->
[Des tenseurs de poids 4D aux décalages spatiaux]{.kicker}

<!--en:a1a9adfb-->
- **Changement de variables :** poser le décalage relatif $(a, b) = (k - i, l - j)$ et définir $[\mathsf{V}]_{i, j, a, b} = [\mathsf{W}]_{i, j, i+a, j+b}$.

<!--en:7f68aafc-->
- **Aucune réduction à ce stade :** la réindexation se contente de lire $\mathsf{W}$ le long des diagonales spatiales ($10^{12}$ poids libres tant que la dépendance en $(i,j)$ n'est pas supprimée).

<!--en:20da5483-->
::: {.slide title="Proposition : le partage des poids entraîne l'équivariance"}

<!--en:6ad2acb3-->
[Démonstration de la condition suffisante sur la grille infinie]{.kicker}

<!--en:786a2fa5-->
- **Grille infinie complétée par des zéros :** garantit qu'aucune translation ne tronque de pixels non nuls sur un bord fini.

<!--en:d019a06a-->
- **Condition suffisante :** imposer $[\mathbf{U}]_{i,j} = u$ et $[\mathsf{V}]_{i,j,a,b} = [\mathbf{K}]_{a,b}$ fait commuter $f$ avec toute translation $T_v$.

<!--en:30b86525-->
::: {.slide title="Réciproque : l'équivariance impose le partage des poids"}

<!--en:a1745b09-->
[Démonstration de la condition nécessaire par impulsion unitaire]{.kicker}

<!--en:f574c4a1-->
- **1. Biais constant :** $T_v \mathbf{0} = \mathbf{0} \implies \mathbf{U} = T_v \mathbf{U}$, d'où $[\mathbf{U}]_{i,j} = u$.

<!--en:46b9cb0b-->
- **2. Sondage par impulsion :** injecter un unique $1$ en $(k,l)$ et translater de $v = (i,j)$ impose $[\mathsf{V}]_{i,j,a,b} = [\mathsf{W}]_{0,0,a,b} \equiv [\mathbf{K}]_{a,b}$.

<!--en:15bdabe2-->
- **Théorème d'équivariance :** une couche linéaire commute avec les translations $\iff$ elle partage un unique noyau $\mathbf{K}$ et un biais scalaire $u$ ($10^{12} \to 4 \times 10^6$ poids).

<!--en:f2e54e5e-->
::: {.slide title="Imposer la localité conduit à la couche convolutive"}

<!--en:531bb03c-->
[Élaguer les décalages lointains vers une fenêtre $(2\Delta+1) \times (2\Delta+1)$]{.kicker}

<!--en:962baced-->
- **Fenêtre locale $|a|, |b| \le \Delta$ :** annule les décalages lointains afin que chaque unité n'examine qu'un voisinage $(2\Delta+1) \times (2\Delta+1)$.

<!--en:c8865c5f-->
- **Réduction de 11 ordres de grandeur :** pour $\Delta = 1$ (noyau $3 \times 3$), $10^{12}$ poids (**4 To**) se réduisent à seulement **9 poids partagés** (**36 octets**).

<!--en:10e6b66f-->
::: {.slide title="Biais inductif : efficacité d'échantillonnage et expressivité"}

<!--en:096cde0b-->
[Ce qui est gagné et ce qui est cédé]{.kicker}

<!--en:5902303e-->
- **Efficacité d'échantillonnage :** mutualiser l'information sur toutes les positions $H \times W$ évite le surapprentissage sur les structures visuelles locales équivariantes par translation.

<!--en:35076420-->
- **Angle mort d'une couche isolée :** des poids partagés ne peuvent pas distinguer deux patchs locaux identiques par leur seule position absolue (p. ex. un œil par rapport à une narine).

<!--en:3060526f-->
- **Récupération en profondeur :** empiler des couches avec des non-linéarités élargit le champ récepteur afin de capter l'agencement global des objets.

<!--en:17ef3020-->
::: {.slide title="Convolution mathématique et corrélation croisée"}

<!--en:e31fd85a-->
[Pourquoi les bibliothèques d'apprentissage profond omettent le retournement du noyau]{.kicker}

<!--en:d171eefe-->
- **Convention de signe :** la convolution mathématique utilise $(i-a, j-b)$ ; la corrélation croisée utilise $(i+a, j+b)$.

<!--en:1e766698-->
- **Même classe d'hypothèses :** comme $[\mathbf{K}']_{a,b} = [\mathbf{K}]_{-a,-b}$ n'est qu'un retournement à 180° de poids appris, les frameworks implémentent la corrélation croisée et l'appellent couche convolutive.

<!--en:21c579c9-->
::: {.slide title="Des grilles en niveaux de gris aux tenseurs 3D de canaux"}

<!--en:b139de3c-->
[Entrées multicanaux et cartes de caractéristiques]{.kicker}

<!--en:8e9fdf8c-->
Les images réelles portent plusieurs valeurs par pixel (p. ex. rouge, vert, bleu), et les couches cachées doivent détecter des dizaines de motifs visuels distincts en parallèle :

<!--en:a13814a6-->
- **Tenseur d'entrée $\mathsf{X} \in \mathbb{R}^{c_\textrm{i} \times H \times W}$ :** associe un vecteur de dimension $c_\textrm{i}$ à chaque pixel spatial $(i, j)$ ($c_\textrm{i} = 3$ en RVB).

<!--en:d78a6236-->
- **Limite du monocanal :** un seul noyau ne produit qu'une seule carte de scores (comme l'unique carte d'activation de Charlie à droite).

<!--en:a19d9807-->
- **Tenseur de sortie $\mathsf{H} \in \mathbb{R}^{c_\textrm{o} \times H \times W}$ :** empile $c_\textrm{o}$ **cartes de caractéristiques** parallèles, détectant chacune un motif appris différent (contours orientés, contrastes chromatiques, textures).

<!--en:be6bd6b3-->
::: {.slide title="Le noyau convolutif 4D et le décompte des paramètres"}

<!--en:0a4cbd46-->
[Câblage complet entre canaux avec partage spatial des poids]{.kicker}

<!--en:e8a33ab5-->
- **Noyau 4D $\mathsf{K} \in \mathbb{R}^{c_\textrm{o} \times c_\textrm{i} \times k_\textrm{h} \times k_\textrm{w}}$ :** nombre total de paramètres $= c_\textrm{o} c_\textrm{i} k_\textrm{h} k_\textrm{w} + c_\textrm{o}$.

<!--en:b7d8816e-->
- **Indépendance en résolution :** une couche $3 \times 3$ de RVB vers 64 canaux utilise $1{,}792$ paramètres aussi bien sur des images $28 \times 28$ que sur des images $4000 \times 4000$.

<!--en:4ea517b7-->
::: {.slide title="Convolutions au-delà des images 2D : 1D, 2D et 3D"}

<!--en:6e5465b7-->
[Le même principe de symétrie à travers les modalités]{.kicker}

<!--en:978fc8f2-->
- **Grilles 1D, 2D et 3D :** équivariance + localité produisent des convolutions 1D sur le temps $(c_\textrm{i}, T)$, 2D sur les images $(c_\textrm{i}, H, W)$ et 3D sur les vidéos ou volumes $(c_\textrm{i}, D, H, W)$.

<!--en:773ee4fb-->
- **Quand l'équivariance est mise en défaut :** dans un spectrogramme linéaire en Hz, un décalage fréquentiel modifie les rapports harmoniques, ce qui impose un axe fréquentiel logarithmique (mel) avant d'appliquer des convolutions 2D.

<!--en:a4a422e7-->
::: {.slide title="Vérification des acquis : établir et dénombrer les convolutions"}

<!--en:26a317d8-->
[Vérification des acquis]{.kicker}

<!--en:e09e9983-->
Résoudre ces trois questions à partir des premiers principes :

<!--en:ee05fe7a-->
1. **Réduction des poids en 28×28 :** sur une image monocanal $28 \times 28$ envoyée sur une grille $28 \times 28$, combien de poids possède une couche dense, combien survivent à l'équivariance par translation (avec remplissage nul hors du cadre) et combien en reste-t-il avec une fenêtre locale $5 \times 5$ ($\Delta = 2$) ?

<!--en:80e529a3-->
2. **Résolution et nombre de paramètres :** une couche $3 \times 3$ envoie $c_\textrm{i}=3$ sur $c_\textrm{o}=64$ canaux. Combien de paramètres possède-t-elle sur une image $224 \times 224$ par rapport à une image $1024 \times 1024$ ? Comparer aux $200{,}704$ poids de la première couche du MLP Fashion-MNIST ($784 \to 256$).

<!--en:dcfaf507-->
3. **Anneau périodique :** sur un anneau périodique 1D de 4 échantillons (où l'indice 4 boucle sur 0), combien de poids libres comporte une matrice $4 \times 4$ équivariante avant d'imposer la localité ?

<!--en:382d96cc-->
**Réponses :**
(1) Dense : $784^2 = 614{,}656$ ; équivariante (décalages $-27 \dots 27$) : $55^2 = 3{,}025$ ; locale $5 \times 5$ : $25$ poids ($+1$ biais).
(2) Les deux résolutions utilisent $64 \times 3 \times 9 + 64 = 1{,}792$ paramètres ($< 0.9\%$ de la première couche du MLP).
(3) Exactement $4$ poids libres (matrice circulante dont chaque ligne est décalée circulairement de 1, contre $2(4)-1 = 7$ sur une ligne complétée par des zéros).

<!--en:ba43a2dd-->
::: {.slide title="Résumé et points clés"}

<!--en:ce12e85f-->
[Synthèse de la section]{.kicker}

<!--en:39e6da9f-->
| Principe ou mécanisme | Forme mathématique | Nombre de paramètres ($c_\textrm{i} \to c_\textrm{o}$, grille $H \times W$) | Rôle en apprentissage profond |

<!--en:f859eddc-->
| **Couche dense sur grille 2D** | $[\mathbf{H}]_{i,j} = [\mathbf{U}]_{i,j} + \sum_{a,b} [\mathsf{V}]_{i,j,a,b}[\mathbf{X}]_{i+a,j+b}$ | $c_\textrm{o} c_\textrm{i} H^2 W^2 + c_\textrm{o} HW$ | Câblage spatial arbitraire ; prohibitif à haute résolution |

<!--en:271fa928-->
| **Équivariance par translation** | $f(T_v \mathbf{X}) = T_v f(\mathbf{X}) \iff [\mathsf{V}]_{i,j,a,b} = [\mathbf{K}]_{a,b}$ | $c_\textrm{o} c_\textrm{i} (2H-1)(2W-1) + c_\textrm{o}$ | Partage les poids afin que les cartes de caractéristiques suivent l'entrée |

<!--en:33d2f4b2-->
| **Localité ($\|a\|, \|b\| \le \Delta$)** | $[\mathbf{K}]_{a,b} = 0$ hors de $(2\Delta+1) \times (2\Delta+1)$ | $c_\textrm{o} c_\textrm{i} (2\Delta+1)^2 + c_\textrm{o}$ | Restreint chaque unité aux voisinages locaux ; indépendant de $H, W$ |

<!--en:81a41628-->
| **Corrélation croisée et conv.** | $(\mathbf{X} \star \mathbf{K})_{i,j} = (\mathbf{K}' * \mathbf{X})_{i,j}$ | Identique | Indexation non retournée $(i+a, j+b)$ implémentée par tous les frameworks |

<!--en:1d647a79-->
**Suite (§{sec_conv_layer}) :** implémentation en code de la corrélation croisée 2D, conception manuelle puis *apprentissage* d'un noyau détecteur de contours par descente de gradient, reformulation de la convolution en multiplication matricielle via im2col et analyse des champs récepteurs multicouches.
