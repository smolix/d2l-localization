<!--en:33d3b96b-->
# Convolutions pour les images

<!--en:852f5868-->
Dans la :numref:`sec_why-conv`, nous avons établi la couche convolutive sur le papier à partir de deux principes géométriques : l'équivariance par translation et la localité. Voyons maintenant ce que cette formule calcule concrètement sur une image, et si la descente de gradient peut découvrir automatiquement des noyaux utiles à partir des données.

<!--en:55f0a41b-->
Considérons la localisation de contours verticaux là où une région claire rencontre une région sombre. Soustraire à chaque pixel son voisin de droite ($[\mathbf{X}]_{i,j} - [\mathbf{X}]_{i,j+1}$) donne zéro à l'intérieur des régions uniformes, $+1$ là où le blanc passe au noir et $-1$ là où le noir revient au blanc. Faire glisser ce détecteur à deux poids $(1, -1)$ sur chaque position valide de l'image produit une *carte de contours*. Dans cette section, nous implémentons la corrélation croisée bidimensionnelle, testons notre détecteur de contours conçu à la main, laissons la descente de gradient *apprendre* $(1, -1)$ directement à partir des données, montrons comment une convolution se ramène à une unique multiplication matricielle (im2col) et établissons comment l'empilement de couches élargit le champ récepteur d'une unité.

<!--en:47958ed8-->
## Corrélation croisée

<!--en:5e4296fe-->
### L'opération

<!--en:ae7e906d-->
En laissant provisoirement les canaux de côté, soient l'entrée $\mathbf{X}$ une matrice $n_\textrm{h} \times n_\textrm{w}$ et le noyau $\mathbf{K}$ une matrice $k_\textrm{h} \times k_\textrm{w}$. Le noyau définit une *fenêtre* glissante de forme $k_\textrm{h} \times k_\textrm{w}$. En plaçant le coin supérieur gauche de la fenêtre en $(i, j)$, nous multiplions élément par élément le patch d'entrée recouvert par $\mathbf{K}$ et sommons les produits pour obtenir l'élément de sortie en $(i, j)$ :

<!--en:3688b38b-->
Il s'agit de la *corrélation croisée bidimensionnelle* de $\mathbf{X}$ avec $\mathbf{K}$, notée $\mathbf{Y} = \mathbf{X} \star \mathbf{K}$ avec des indices commençant à zéro comme dans le code. Alors que la :numref:`sec_why-conv` centrait les décalages symétriquement de $-\Delta$ à $\Delta$, l'ancrage au coin supérieur gauche n'en diffère que par un décalage fixe de $\Delta$ tout en gérant naturellement les noyaux de taille paire (tels qu'un noyau $2 \times 2$ ou notre détecteur de contours $1 \times 2$), qui n'ont pas de pixel central.

<!--en:fa1b7da9-->
![Corrélation croisée bidimensionnelle. Les parties grisées correspondent au premier élément de sortie ainsi qu'aux éléments d'entrée et du noyau utilisés pour le calculer : $0\times0+1\times1+3\times2+4\times3=19$.](../img/correlation.svg)

<!--en:2f8e5deb-->
Dans la :numref:`fig_correlation`, nous faisons glisser un noyau $2 \times 2$ sur une entrée $3 \times 3$ d'un pixel à la fois, de gauche à droite et de haut en bas. La fenêtre s'ajuste exactement à quatre positions, ce qui donne la sortie $2 \times 2$ :

<!--en:4741e012-->
Remarquons que la sortie rétrécit légèrement le long de chaque axe, car le noyau doit rester entièrement à l'intérieur de l'entrée. Placer une fenêtre de largeur $k$ dans une longueur $n$ laisse $n - k + 1$ positions valides, de sorte que la forme de sortie vaut

<!--en:12d81c14-->
Ainsi, une entrée $3 \times 3$ avec un noyau $2 \times 2$ produit une sortie $2 \times 2$, une image $6 \times 8$ avec un noyau $1 \times 2$ produit $6 \times 7$, et une image Fashion-MNIST $28 \times 28$ avec un noyau $5 \times 5$ produit $24 \times 24$. Chaque fois que nous souhaitons préserver les dimensions spatiales, nous entourons l'entrée d'une bordure de zéros appelée *remplissage* (padding), que nous étudions avec le pas et la dilatation à la :numref:`sec_padding`.

<!--en:869d223f-->
### Implémentation

<!--en:6a869f7c-->
Nous implémentons directement l':eqref:`eq_corr2d` dans `corr2d` à l'aide d'une double boucle parcourant chaque coordonnée de sortie.

<!--en:81e1f383-->
Afin de vérifier `corr2d` par rapport à notre calcul à la main de la :numref:`fig_correlation`, nous construisons le tenseur d'entrée $3 \times 3$ `X` ainsi que le noyau $2 \times 2$ `K`, puis évaluons `corr2d(X, K)`.

<!--en:f567e1b2-->
La sortie reproduit la :numref:`fig_correlation` élément par élément (et, comme établi à la :numref:`sec_why-conv`, la convolution mathématique stricte avec un noyau retourné $\mathbf{K}'$ apprend exactement la même famille de couches ; nous suivons donc la terminologie usuelle de l'apprentissage profond et appelons la corrélation croisée « convolution »).

<!--en:bfe11c62-->
## Couches convolutives

<!--en:2cdc020d-->
### La couche

<!--en:c6371ece-->
Une couche convolutive bidimensionnelle calcule la corrélation croisée de son entrée avec un noyau appris et y ajoute un biais scalaire. Tout comme pour les poids de notre MLP au :numref:`chap_perceptrons`, nous initialisons le noyau selon $\mathcal{N}(0, 0.01^2)$ et le biais à zéro. Ci-dessous, `Conv2D` enregistre ces deux paramètres et appelle `corr2d` lors de sa passe avant ; une couche dotée d'un noyau de hauteur $h$ et de largeur $w$ est appelée couche convolutive $h \times w$.

<!--en:29cd9061-->
Contrairement à une couche dense, une couche convolutive n'est pas figée à une résolution d'entrée fixe, car ses paramètres ne dépendent que de la taille du noyau. Exactement la même couche $2 \times 2$ (5 paramètres au total) traite aussi bien notre tenseur $3 \times 3$ `X` qu'une image $6 \times 8$, en renvoyant des sorties de formes respectives $2 \times 2$ et $5 \times 7$ :

<!--en:c9e5aa07-->
### Détection de contours

<!--en:3d9a357b-->
Nous testons à présent le détecteur de contours verticaux de l'introduction sur une image synthétique $6 \times 8$ dont les quatre colonnes centrales sont noires (`0`) et les colonnes extérieures blanches (`1`).

<!--en:68513ff0-->
Nous définissons le noyau $1 \times 2$

<!--en:eb45803b-->
En chaque position $(i, j)$, cela calcule la *différence finie* horizontale $[\mathbf{X}]_{i,j} - [\mathbf{X}]_{i,j+1}$, approximation discrète (au signe près) de la dérivée horizontale de la luminosité, qui s'annule sur les régions uniformes et présente un pic partout où l'intensité saute brusquement.

<!--en:e810b3a9-->
La corrélation croisée de l'image à bande $6 \times 8$ `X` avec le noyau de différence horizontale $1 \times 2$ `K` via `corr2d(X, K)` produit la carte de contours $6 \times 7$ `Y` :

<!--en:568358e4-->
Effectivement, `Y` vaut `+1` le long de la frontière blanc-noir, `-1` le long de la frontière noir-blanc et `0` partout ailleurs. Appliquer exactement le même noyau à l'image transposée (ce qui transforme la bande verticale en bande horizontale) ne produit que des zéros :

<!--en:71c591a4-->
De toute évidence, `[1, -1]` répond strictement aux contours verticaux. Détecter des contours horizontaux, des diagonales, des coins ou des textures exige tout autres noyaux.

<!--en:f0af4887-->
### Apprentissage d'un noyau

<!--en:61cacfaf-->
Concevoir `[1, -1]` à la main est facile lorsque nous connaissons la caractéristique exacte recherchée, mais aucun ingénieur ne peut spécifier manuellement des milliers de filtres intermédiaires à travers un réseau profond. La descente de gradient peut-elle retrouver le noyau `[1, -1]` à partir du seul couple entrée-sortie `(X, Y)` ? Nous le vérifions à l'aide de la couche convolutive 2D intégrée de chaque framework (sans biais et avec des poids initialisés selon $\mathcal{N}(0, 0.01^2)$), en minimisant l'erreur quadratique sommée sur les 42 éléments de sortie durant 10 pas de gradient au taux d'apprentissage $0.03$. Comme les couches intégrées attendent des tenseurs 4D comportant les axes de lot et de canal (:numref:`sec_channels`), nous redimensionnons `X` et `Y` en conséquence.

<!--en:c29c5d61-->
Initialement, la perte avoisine 12 (le noyau aléatoire proche de zéro manque chacun des 12 pixels de contour $\pm 1$ d'environ 1), et en seulement neuf pas elle passe sous 0,01. L'inspection du noyau appris confirme ce qu'il a trouvé :

<!--en:67d25b0b-->
Les deux éléments se situent à environ 0,02 près de `[1, -1]`. Rien dans cette boucle ne savait quoi que ce soit des contours : guidée par un signal de perte, la descente de gradient a découvert le filtre d'elle-même. Ici, nous avons supervisé l'unique couche directement avec `Y` ; dans un CNN profond, la rétropropagation apprend les noyaux de chaque couche de bout en bout à partir de la seule perte finale de la tâche.

<!--en:0b85caf9-->
## La convolution comme multiplication matricielle

<!--en:5bdffcd7-->
Si les boucles imbriquées de `corr2d` rendent les mathématiques limpides, parcourir un pixel de sortie à la fois en Python est beaucoup trop lent pour des charges de travail réelles. Une solution classique, qui compte toujours parmi les algorithmes retenus par les bibliothèques, consiste à reformuler la corrélation croisée comme une unique grande multiplication matricielle, soit précisément l'opération que les GPU exécutent à vitesse maximale. Observons que chaque élément de sortie de la :numref:`fig_correlation` n'est autre que le produit scalaire du noyau aplati à $k_\textrm{h} k_\textrm{w}$ éléments avec la fenêtre d'entrée aplatie correspondante. Extraire l'ensemble des $(n_\textrm{h}-k_\textrm{h}+1)(n_\textrm{w}-k_\textrm{w}+1)$ fenêtres et les empiler sous forme de lignes donne une matrice de patchs ; la multiplier par le noyau aplati calcule toute la corrélation croisée d'un seul coup. Cette transformation classique de disposition mémoire s'appelle *im2col* (« image en colonnes », ou en lignes ici). La :numref:`fig_conv_im2col` l'illustre sur l'exemple de la :numref:`fig_correlation`.

<!--en:107554a5-->
![La corrélation croisée de la :numref:`fig_correlation` sous forme d'un seul produit matriciel. Chacune des quatre fenêtres $2 \times 2$ de l'entrée devient une ligne de la matrice de patchs, et la multiplication par le noyau aplati fournit la sortie aplatie. Les cellules grisées suivent la première fenêtre jusqu'à sa ligne et jusqu'à la sortie 19. Le pixel central 4 appartient aux quatre fenêtres, de sorte qu'il apparaît sur chaque ligne.](../img/conv-im2col.svg)

<!--en:76713479-->
La contrepartie est un surcoût en mémoire de travail, puisque chaque pixel intérieur est dupliqué dans jusqu'à $k_\textrm{h} k_\textrm{w}$ patchs. Nous vérifions ci-dessous sur la :numref:`fig_correlation` que cette unique multiplication matricielle reproduit exactement `corr2d` :

<!--en:3bcd7d8a-->
L'écart est identiquement nul : un seul produit matriciel reproduit `corr2d` à la perfection.

<!--en:c30f2dea-->
De manière équivalente, nous pouvons dérouler le *noyau* plutôt que l'entrée sous la forme d'une matrice bande creuse $\mathbf{W}$ multipliant l'image aplatie, exact analogue 2D du panneau (c) de la :numref:`fig_why_conv_weight_sharing`, où chaque ligne répète la même poignée de poids du noyau. Interpréter une convolution comme une couche dense structurée boucle la boucle avec la construction établie à la :numref:`sec_why-conv` (et les exercices construisent explicitement $\mathbf{W}$).

<!--en:ad4fc956-->
## Cartes de caractéristiques et champs récepteurs

<!--en:e7983df8-->
Une couche convolutive isolée ne voit qu'un patch de la taille de son noyau, tandis que la reconnaissance d'objets entiers exige d'intégrer le contexte sur des régions bien plus vastes. Rappelons, d'après la :numref:`subsec_why-conv-channels`, que la sortie d'une couche convolutive est appelée *carte de caractéristiques* (à l'image de notre carte de contours verticaux `Y`). Pour tout élément $x$ d'une carte de caractéristiques, son *champ récepteur* désigne la région de l'image d'entrée (ou d'une couche antérieure) dont les valeurs peuvent influencer $x$ lors de la passe avant, empruntant ce terme de neurophysiologie à la :numref:`field_visual`.

<!--en:b36f221e-->
### Couches empilées

<!--en:24a25ec4-->
Dans la :numref:`fig_correlation`, la sortie grisée `19` possède un champ récepteur $2 \times 2$ couvrant les quatre pixels supérieurs gauches de $\mathbf{X}$. Empilons maintenant une *seconde* couche convolutive $2 \times 2$ au-dessus de la sortie $2 \times 2$ $\mathbf{Y}$ afin de produire un unique scalaire $z$ : $z$ dépend des quatre éléments de $\mathbf{Y}$, qui dépendent ensemble des neuf éléments de $\mathbf{X}$. Empiler des couches élargit progressivement le champ récepteur avec la profondeur.

<!--en:f95c9394-->
À quelle vitesse croît-il ? Chaque couche convolutive $k \times k$ s'étend de $k - 1$ pixels plus loin qu'un élément isolé de son entrée ; ainsi, empiler $L$ couches de tailles de noyau $k_1, \ldots, k_L$ produit un champ récepteur de côté

<!--en:b302e3ef-->
Pour une pile de $L$ couches consécutives $3 \times 3$, chaque couche ajoute 2 pixels, couvrant $(2L + 1) \times (2L + 1)$ entrées : $5 \times 5$ après deux couches et $7 \times 7$ après trois (:numref:`fig_conv_receptive_field`). Cette croissance linéaire est en réalité un atout plutôt qu'une raison de recourir à d'immenses noyaux : trois couches $3 \times 3$ empilées atteignent le même champ récepteur $7 \times 7$ qu'une seule couche $7 \times 7$ en utilisant nettement moins de paramètres ($3 \times 9 = 27$ poids contre 49 par paire de canaux) tout en intercalant trois non-linéarités au lieu d'une seule.

<!--en:39917513-->
![Champ récepteur d'une unité après trois couches unidimensionnelles à noyau de taille 3. Les cellules grisées sont les unités dont dépend l'unité supérieure, et les traits relient chacune d'elles à ses entrées. Chaque couche élargit le champ récepteur de 2, jusqu'à 7 entrées.](../img/conv-receptive-field.svg)

<!--en:48e4c9cc-->
### Champs récepteurs effectifs

<!--en:77d044db-->
Gardons à l'esprit que $r$ mesure le champ récepteur *théorique* (tout pixel d'entrée relié par *au moins un* chemin à une unité de sortie) sans indiquer avec quelle intensité chaque pixel contribue réellement. En mesurant directement les gradients par rapport à l'entrée, :citet:`Luo.Li.Urtasun.ea.2016` ont montré que le champ récepteur *effectif* décroît rapidement à mesure qu'on s'éloigne du centre selon une courbe en cloche approximativement gaussienne, aussi bien dans les réseaux non entraînés que dans les réseaux entraînés. Les unités profondes peuvent théoriquement voir loin à travers l'image, mais leur sensibilité reste fortement concentrée près du centre.

<!--en:eed4e2a0-->
Le dénombrement des chemins explique cette forme en cloche. Une entrée située au bord du champ récepteur n'atteint l'unité de sortie que par une unique chaîne de connexions, tandis que l'entrée centrale dispose de nombreux itinéraires à travers les couches intermédiaires. La :numref:`fig_conv_rf_paths` les dénombre pour l'empilement de la :numref:`fig_conv_receptive_field` : l'entrée centrale compte sept chemins vers l'unité supérieure, alors que chaque entrée du bord n'en compte qu'un seul. Si tous les poids ont un ordre de grandeur similaire, l'influence d'une entrée croît avec son nombre de chemins.

<!--en:b92775ee-->
![Nombre de chemins reliant chaque unité à l'unité supérieure de la :numref:`fig_conv_receptive_field` (trois couches unidimensionnelles à noyau de taille 3). Chaque effectif est la somme des effectifs des unités que la cellule alimente. Les cellules plus foncées comptent davantage de chemins que les autres cellules de leur couche, et les barres reprennent les effectifs de la ligne d'entrée : 1, 3, 6, 7, 6, 3, 1.](../img/conv-rf-paths.svg)

<!--en:405695e8-->
Deux limites pratiques subsistent dans notre couche élémentaire : chaque convolution sans remplissage réduit les dimensions spatiales tout en sous-échantillonnant les pixels de bord, et un noyau unique ne détecte qu'un seul motif. Nous traitons le dimensionnement spatial et les bords dès la :numref:`sec_padding`, puis les cartes de caractéristiques multicanaux à la :numref:`sec_channels`.

<!--en:30ac03ff-->
## Résumé

<!--en:92688a0c-->
Une couche convolutive applique une corrélation croisée bidimensionnelle avec un noyau appris augmenté d'un biais scalaire, en faisant glisser le noyau sur chaque fenêtre valide de l'entrée. Un simple noyau de différence finie $1 \times 2$ `[1, -1]` détecte les contours verticaux n'importe où dans une image, et la descente de gradient retrouve exactement ces poids à partir des seules données entrée-sortie, tout comme les CNN profonds apprennent de bout en bout des hiérarchies entières de filtres. La convolution mathématique retourne le noyau, ce qui ne change rien dès lors que les noyaux sont appris. Une convolution peut s'évaluer comme une unique multiplication matricielle via la transformation *im2col*, et empiler $L$ couches convolutives élargit linéairement le champ récepteur de chaque unité de $k_i - 1$ par couche.

<!--en:2294243a-->
## Exercices

<!--en:6f4ddec6-->
1. [code] **Noyaux conçus à la main.** Concevez quelques noyaux manuellement.
    1. Étant donné un vecteur directionnel $\mathbf{v} = (v_1, v_2)$, établissez un noyau de détection de contours qui détecte les contours orthogonaux à $\mathbf{v}$, c'est-à-dire orientés dans la direction $(v_2, -v_1)$.
    1. Établissez un opérateur aux différences finies pour la dérivée seconde. Quelles structures d'une image y répondent le plus fortement ?
    1. Quelle est la taille minimale d'un noyau permettant d'obtenir une dérivée d'ordre $d$ ?
    1. Comment concevriez-vous un noyau de flou ? Pourquoi voudriez-vous utiliser un tel noyau ?
    1. Chargez une photographie, convertissez-la en un seul canal et sous-échantillonnez-la à environ $100 \times 100$ pixels (`corr2d` effectue ses boucles en Python). Appliquez le détecteur de contours, le noyau de flou ainsi que le noyau de rehaussement « deux fois l'identité moins le flou », et affichez chaque résultat à côté de l'original. Que révèle la carte de contours d'une photographie que la carte de contours de la bande noire ne pouvait pas montrer ?

    *Adapté du cours CS231n de Stanford, [Assignment 2](https://cs231n.github.io/assignments2024/assignment2/), notebook ConvolutionalNetworks.*

<!--en:ec8621f8-->
2. [code] **La convolution comme matrice bande.** La matrice de patchs de la :numref:`subsec_conv_matmul` déplie l'entrée. La construction inverse déroule le noyau. Soient $\mathbf{X}$ une entrée $4 \times 4$, $\mathbf{K}$ un noyau $3 \times 3$ et $\textrm{vec}(\cdot)$ l'aplatissement ligne par ligne.
    1. Construisez la matrice $4 \times 16$ $\mathbf{W}$ telle que $\mathbf{W}\,\textrm{vec}(\mathbf{X}) = \textrm{vec}(\mathbf{Y})$, où $\mathbf{Y}$ est la corrélation croisée de $\mathbf{X}$ avec $\mathbf{K}$. Combien d'éléments non nuls comporte chaque ligne, et combien de valeurs distinctes apparaissent dans $\mathbf{W}$ ?
    1. Construisez $\mathbf{W}$ en code à partir de `K` et vérifiez que le produit reproduit `corr2d(X, K)`.
    1. Pour une entrée $n \times n$ et un noyau $k \times k$, comptez les éléments de $\mathbf{W}$ stockée sous forme de tableau dense, les éléments non nuls de $\mathbf{W}$ et les éléments de la matrice de patchs. Comment chacun de ces effectifs croît-il avec $n$ ?
    1. Conservez la structure creuse de $\mathbf{W}$ mais attribuez à chaque ligne ses propres $k^2$ valeurs. On obtient une couche localement connectée : le tenseur d'ordre quatre $\mathsf{V}$ de la :numref:`sec_why-conv` dans $[\mathbf{H}]_{i,j} = [\mathbf{U}]_{i,j} + \sum_{a,b} [\mathsf{V}]_{i,j,a,b}[\mathbf{X}]_{i+a,j+b}$, restreint à une fenêtre $k \times k$ de décalages $(a, b)$ avant que l'équivariance par translation ne lie les poids. Pour une entrée $n \times n$, comptez les paramètres de cette couche, d'une couche entièrement connectée ayant les mêmes formes d'entrée et de sortie, et de la convolution.

    *Adapté du cours 11-785 de CMU, [Homework 2 Part 1](https://deeplearning.cs.cmu.edu/S21/index.html).*

<!--en:54bcee26-->
3. [code] **Champ récepteur effectif.** ● Le champ récepteur théorique $r$ de cette section délimite quelles entrées *peuvent* influencer une sortie ; le champ récepteur effectif mesure dans quelle mesure elles le font réellement :cite:`Luo.Li.Urtasun.ea.2016`. Construisez une pile de $L$ couches convolutives monocanal $3 \times 3$ sans remplissage, sans biais et sans non-linéarité sur une entrée $32 \times 32$, en utilisant la couche intégrée de la :numref:`subsec_learning_kernel`. Tirez chaque élément des noyaux indépendamment selon une loi normale centrée réduite.
    1. Pour $L = 3$ et un unique tirage des noyaux, rétropropagez un gradient unitaire depuis une unité de sortie proche du centre de la dernière couche jusqu'à l'entrée et tracez l'amplitude du gradient par rapport à l'entrée. Comparez son support au champ récepteur théorique $7 \times 7$ et précisez où cette amplitude est maximale.
    1. Moyennez le carré du gradient par rapport à l'entrée sur 500 tirages des noyaux, pour $L = 3$ et pour $L = 10$. Sommez chaque carte moyennée sur ses lignes et normalisez le profil par colonne obtenu pour que sa somme vaille un. Comment évolue le rapport entre l'écart-type du profil et la longueur théorique du côté $2L + 1$ avec la profondeur ?
    1. La :numref:`fig_conv_rf_paths` dénombre les chemins pour $L = 3$ en dimension un. Montrez que, pour un $L$ quelconque, l'espérance du carré du gradient par rapport à l'entrée, sommée sur les lignes, est proportionnelle à la convolution de $L$ copies du vecteur $(1, 1, 1)$. Établissez comment l'écart-type du profil normalisé croît avec $L$.

<!--en:6ab5b67c-->
4. [code] **Passe arrière d'une convolution.** ● Soient $\mathbf{Y}$ la corrélation croisée monocanal d'une entrée $\mathbf{X}$ avec un noyau $\mathbf{K}$, telle que calculée par `corr2d`, et $\ell$ une perte scalaire qui ne dépend de $\mathbf{X}$ et de $\mathbf{K}$ qu'à travers $\mathbf{Y}$.
    1. Établissez $\partial \ell/\partial \mathbf{K}$ et $\partial \ell/\partial \mathbf{X}$ en fonction de $\partial \ell/\partial \mathbf{Y}$, dans l'esprit des équations de rétropropagation de la :numref:`sec_backprop`.
    1. Implémentez votre expression de $\partial \ell/\partial \mathbf{K}$ sans différenciation automatique pour la perte $\ell = \sum_{i,j} G_{ij} Y_{ij}$, où $\mathbf{G}$ est une matrice aléatoire fixée de même forme que $\mathbf{Y}$. Comparez-la à un gradient par différences finies centrées de pas $10^{-2}$ sur de petits tenseurs aléatoires `X` et `K`, et indiquez la plus grande erreur relative.
    1. Vérifiez votre expression de $\partial \ell/\partial \mathbf{K}$ par rapport au gradient du noyau calculé par différenciation automatique lors de l'expérience de la :numref:`subsec_learning_kernel`.

    *Adapté de Michael Nielsen, [Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/chap6.html), chapitre 6, et du cours CS231n de Stanford, [Assignment 2](https://cs231n.github.io/assignments2024/assignment2/), notebook ConvolutionalNetworks.*

<!--en:657a396a-->
[Discussions](https://d2l.discourse.group/t/65)

<!--en:63c44b48-->
[Discussions](https://d2l.discourse.group/t/66)

<!--en:00b73d0b-->
[Discussions](https://d2l.discourse.group/t/271)

<!--en:b79af65b-->
[Discussions](https://d2l.discourse.group/t/17996)

<!--en:91b0010d-->
Convolutions pour les images<br>**corrélation croisée 2D · détection de contours · noyaux appris · im2col · champs récepteurs**

<!--en:1d94295a-->
::: {.slide title="Détecter les contours locaux dans une image"}

<!--en:687ed302-->
[Motivation et modèle mental central]{.kicker}

<!--en:05fceed0-->
- **Image de test synthétique $6 \times 8$ :** colonnes extérieures blanches (`1`) entourant une bande verticale noire de 4 colonnes (`0`).

<!--en:71e700b3-->
- **Différence finie horizontale :** balayer avec $\mathbf{K} = [1, -1]$ calcule $[\mathbf{X}]_{i,j} - [\mathbf{X}]_{i,j+1}$, valant `+1` aux contours blanc-noir et `-1` aux contours noir-blanc.

<!--en:957dc033-->
- **Apprentissage face à la conception manuelle :** les CNN profonds découvrent automatiquement des milliers de noyaux de ce type par descente de gradient.

<!--en:cb1045e1-->
::: {.slide title="L'opération de corrélation croisée 2D"}

<!--en:17bcece5-->
[Produits scalaires sur fenêtre glissante]{.kicker}

<!--en:8d45aae8-->
Étant donné une matrice d'entrée $\mathbf{X}$ de taille $n_\textrm{h} \times n_\textrm{w}$ et un noyau $\mathbf{K}$ de taille $k_\textrm{h} \times k_\textrm{w}$, la corrélation croisée 2D $\mathbf{Y} = \mathbf{X} \star \mathbf{K}$ place le coin supérieur gauche de la fenêtre en $(i, j)$ et somme les produits élément par élément :

<!--en:e484380c-->
- **Ancrage en haut à gauche :** les indices commençant à zéro $a, b \ge 0$ correspondent à l'indexation des tableaux dans le code et gèrent proprement les noyaux de taille paire (comme $2 \times 2$ ou $1 \times 2$).

<!--en:137c0980-->
- **Sortie grisée en haut à gauche $(0,0)$ :**
  $0\cdot 0 + 1\cdot 1 + 3\cdot 2 + 4\cdot 3 = 19$.

<!--en:575c4aea-->
::: {.slide title="Positions valides de la fenêtre et forme spatiale de sortie"}

<!--en:7eda4531-->
[Pourquoi les convolutions sans remplissage réduisent la grille]{.kicker}

<!--en:891243ae-->
- **Placements valides de la fenêtre :** une fenêtre $k_\textrm{h} \times k_\textrm{w}$ tient dans une grille $n_\textrm{h} \times n_\textrm{w}$ en $n - k + 1$ positions par axe.

<!--en:55cc8c32-->
- **Exemples de formes :** $3 \times 3 \star 2 \times 2 \to 2 \times 2$ ($19, 25, 37, 43$) ; $28 \times 28 \star 5 \times 5 \to 24 \times 24$.

<!--en:1e3463da-->
::: {.slide title="Implémenter la corrélation croisée 2D en code"}

<!--en:07566992-->
[Implémentation directe par boucles imbriquées]{.kicker}

<!--en:202aa5d3-->
La fonction `corr2d` alloue le tenseur de sortie $(n_\textrm{h} - k_\textrm{h} + 1) \times (n_\textrm{w} - k_\textrm{w} + 1)$ et calcule chaque élément comme la somme de `X[i:i+h, j:j+w] * K` :

<!--en:bef130ba-->
Chaque itération extrait une sous-fenêtre $k_\textrm{h} \times k_\textrm{w}$ de `X`, la multiplie élément par élément par `K`, puis réduit le résultat via `sum`.

<!--en:4ee9f6b1-->
::: {.slide title="Vérifier corr2d et l'équivalence du noyau retourné"}

<!--en:2b0be423-->
[Corrélation croisée et convolution mathématique]{.kicker}

<!--en:74b9b745-->
- **Noyau retourné à 180° $\mathbf{K}'$ :** la corrélation croisée avec $\mathbf{K}$ équivaut à la convolution avec $[\mathbf{K}']_{a,b} = [\mathbf{K}]_{-a,-b}$.

<!--en:5c8af7cd-->
- **Même classe apprise :** les frameworks calculent une corrélation croisée et l'appellent convolution.

<!--en:a69e29b5-->
::: {.slide title="Construire un module de couche convolutive 2D"}

<!--en:55763603-->
[Poids de noyau apprenables et biais scalaire]{.kicker}

<!--en:5b8bad24-->
Une couche convolutive encapsule `corr2d` avec un paramètre de poids apprenable de taille $k_\textrm{h} \times k_\textrm{w}$ (initialisé selon $\mathcal{N}(0, 0.01^2)$) et un biais scalaire (initialisé à $0$) :

<!--en:c16d97d6-->
::: {.slide title="Indépendance en résolution des couches convolutives"}

<!--en:a7d1e48f-->
[Paramètres fixes quelle que soit la taille d'entrée]{.kicker}

<!--en:53a2bce7-->
- **Découplée de $H \times W$ :** exactement les mêmes 5 paramètres (noyau $2 \times 2$ + 1 biais) traitent des entrées $3 \times 3$, $6 \times 8$ ou mégapixels sans redimensionner les poids.

<!--en:017fec24-->
::: {.slide title="Construire une image synthétique à contours verticaux"}

<!--en:896e641c-->
[Un motif binaire de test 6×8]{.kicker}

<!--en:0a4b456b-->
Construction de l'image de test $6 \times 8$ `X` comportant des uns sur les bords gauche et droit et des zéros sur les quatre colonnes centrales (`X[:, 2:6] = 0`) :

<!--en:dfc7e3e3-->
- **Colonnes constantes par morceaux :** l'intensité reste constante (`1` ou `0`) sur les colonnes $0\text{--}1$, $2\text{--}5$ et $6\text{--}7$, ne sautant qu'entre les colonnes $1 \to 2$ et $5 \to 6$.

<!--en:3ce31cbe-->
::: {.slide title="Appliquer le noyau de différence finie horizontale"}

<!--en:b37a1029-->
[Détecter les contours verticaux avec K = [1, -1]]{.kicker}

<!--en:9be85019-->
La corrélation croisée de `X` avec le noyau $1 \times 2$ $\mathbf{K} = \begin{bmatrix} 1 & -1 \end{bmatrix}$ calcule $[\mathbf{Y}]_{i,j} = [\mathbf{X}]_{i,j} - [\mathbf{X}]_{i,j+1}$ pour chaque paire horizontale :

<!--en:f649cfae-->
- **Carte de contours signée :** la colonne 1 produit `+1` (transition blanc-noir), la colonne 5 produit `-1` (transition noir-blanc), et toutes les colonnes intérieures constantes valent `0`.

<!--en:e6d155be-->
::: {.slide title="Sélectivité en orientation des noyaux de contours"}

<!--en:b525cde4-->
[Pourquoi un seul noyau ne peut pas détecter toutes les orientations]{.kicker}

<!--en:38159de6-->
- **Aveugle aux contours horizontaux :** transposer `X` (`X.T`) rend les voisins horizontaux identiques, si bien que $[1, -1]$ ne renvoie que des zéros.

<!--en:f0f30f76-->
- **Bancs de filtres (§{sec_channels}) :** les couches de vision apprennent des canaux parallèles pour les orientations horizontales, verticales et diagonales.

<!--en:b755e31b-->
::: {.slide title="Apprendre un détecteur de contours par descente de gradient"}

<!--en:86bbeea7-->
[Superviser une couche convolutive intégrée sur (X, Y)]{.kicker}

<!--en:a569780c-->
- **Tenseurs 4D du framework :** redimensionner `X` et `Y` en tenseurs 4D (un exemple, un canal) et minimiser $\mathcal{L} = \|\hat{\mathbf{Y}} - \mathbf{Y}\|_2^2$ avec $\eta = 0.03$.

<!--en:2489ce6e-->
::: {.slide title="Inspecter les poids appris du noyau"}

<!--en:e49eaf11-->
[Pourquoi la perte initiale vaut 12 et le noyau converge vers [1, -1]]{.kicker}

<!--en:9cd1c645-->
- **Pourquoi la perte démarre à $12.0$ :** des poids proches de zéro prédisent $\hat{Y} \approx 0$, manquant les douze pixels de contour $\pm 1$ de `Y` ($12 \times 1^2 = 12$).

<!--en:04d69b68-->
- **Convergence en 10 pas :** la descente de gradient retrouve automatiquement $[0.99, -0.99]$ à partir des données.

<!--en:3ba929d2-->
::: {.slide title="Exécution rapide : la convolution par multiplication matricielle"}

<!--en:1711f812-->
[La transformation im2col (image en colonnes)]{.kicker}

<!--en:a040f3d7-->
- **Une seule GEMM dense :** aplatir chaque fenêtre $k_\textrm{h} \times k_\textrm{w}$ en une ligne de `patches` $\in \mathbb{R}^{(h_\textrm{o} w_\textrm{o}) \times (k_\textrm{h} k_\textrm{w})}$ et multiplier par $\textrm{vec}(\mathbf{K})$.

<!--en:1fb18ec4-->
- **Compromis :** vitesse maximale des cœurs tensoriels GPU au prix d'une duplication mémoire de travail d'un facteur $k_\textrm{h} k_\textrm{w}\times$ pour les patchs.

<!--en:0d757cf6-->
::: {.slide title="Point de vue dual : dérouler le noyau en une matrice bande"}

<!--en:7f0defaa-->
[Multiplication par une matrice de poids de Toeplitz]{.kicker}

<!--en:5898ba57-->
Au lieu de déplier l'image d'entrée en patchs dupliqués, on peut dérouler le *noyau* en une matrice bande creuse $\mathbf{W}$ qui multiplie le vecteur d'entrée aplati $\textrm{vec}(\mathbf{X})$ :

<!--en:dae51741-->
- **Forme matrice-vecteur :** $\textrm{vec}(\mathbf{Y}) = \mathbf{W}\,\textrm{vec}(\mathbf{X})$, où $\mathbf{W}$ possède $(n_\textrm{h}-k_\textrm{h}+1)(n_\textrm{w}-k_\textrm{w}+1)$ lignes et $n_\textrm{h} n_\textrm{w}$ colonnes.

<!--en:f0e86ee3-->
- **Lien avec §{sec_why-conv} et la rétropropagation :** chaque ligne de $\mathbf{W}$ contient les mêmes $k_\textrm{h} k_\textrm{w}$ coefficients du noyau décalés le long des colonnes (panneau c), ce qui réduit la passe arrière par rapport à $\mathbf{X}$ à une simple multiplication par $\mathbf{W}^\top$ (une convolution transposée).

<!--en:af8cf19a-->
::: {.slide title="Cartes de caractéristiques et champs récepteurs en profondeur"}

<!--en:4eb965f3-->
[Croissance linéaire du champ récepteur dans les couches empilées]{.kicker}

<!--en:5599a6e9-->
Le **champ récepteur** d'une unité est la région de l'image d'entrée initiale dont les pixels peuvent influencer l'activation de cette unité lors de la passe avant :

<!--en:eba74f75-->
- **Couche unique ($L=1$) :** un noyau $k_1 \times k_1$ voit un patch d'entrée $k_1 \times k_1$.

<!--en:01c175bf-->
- **Empilement de $L$ couches de pas 1 :** la couche $i$ à noyau de taille $k_i$ s'étend de $k_i - 1$ pixels plus loin sur chaque axe qu'un élément isolé de la couche $i-1$ :
  $$r = 1 + \sum_{i=1}^{L} (k_i - 1)$$

<!--en:2bde5822-->
- **$L$ couches $3 \times 3$ empilées :** chaque couche ajoute $3 - 1 = 2$ pixels, donnant un côté $r = 2L + 1$ ($3 \to 5 \to 7$).

<!--en:cbb9e97a-->
::: {.slide title="Pourquoi des piles profondes de noyaux 3×3 surpassent un grand noyau"}

<!--en:95e46e70-->
[Efficacité paramétrique et expressivité non linéaire]{.kicker}

<!--en:bd1d7cc0-->
- **Même champ récepteur $7 \times 7$ :** trois couches $3 \times 3$ empilées ($r = 1 + 2 + 2 + 2 = 7$) voient exactement le même patch $7 \times 7$ qu'une seule couche $7 \times 7$.

<!--en:755ac11a-->
- **45 % de paramètres en moins :** $3 \times 9 c^2 = 27 c^2$ poids au lieu de $49 c^2$ sur $c$ canaux.

<!--en:e3aa1086-->
- **Expressivité accrue :** compose **3 activations non linéaires** au lieu de 1 (règle de conception fondamentale de VGG au §{sec_blocks}).

<!--en:9ec83bf6-->
::: {.slide title="Champ récepteur théorique et champ récepteur effectif"}

<!--en:72a52c3b-->
[Décroissance gaussienne de la sensibilité loin du centre]{.kicker}

<!--en:33bb377d-->
- **Champ récepteur théorique ($r = 2L+1$) :** boîte englobante de tous les pixels reliés par *au moins un* chemin à l'unité de sortie.

<!--en:293436eb-->
- **Théorème central limite :** les pixels centraux sont reliés par un nombre exponentiel de chemins, alors que les pixels des coins ne sont reliés que par **1 chemin**.

<!--en:f47d181e-->
- **Champ récepteur effectif (Luo et al., 2016) :** l'amplitude du gradient d'entrée $\partial y / \partial \mathbf{X}$ décroît selon une cloche gaussienne d'écart-type $\sigma \propto \sqrt{L}$.

<!--en:fac792d0-->
::: {.slide title="Vérification des acquis : corrélation croisée et champs récepteurs"}

<!--en:26a317d8-->
[Vérification des acquis]{.kicker}

<!--en:8fe554e5-->
Questions de synthèse sur les formes de sortie, `im2col` et l'arithmétique du champ récepteur :

<!--en:281c7c78-->
1. **Dimensions matricielles im2col :** on applique un noyau monocanal $3 \times 3$ sans remplissage à une image $10 \times 10$ via `im2col`. Quelle est la forme spatiale de sortie, et quelles sont les dimensions exactes de la matrice `patches` et du vecteur noyau aplati ?

<!--en:16976d18-->
2. **Profondeur pour couvrir Fashion-MNIST :** avec un pas de 1, combien de couches $3 \times 3$ empilées faut-il pour que le champ récepteur théorique d'une unité couvre entièrement une image $28 \times 28$ ? Et avec des couches $5 \times 5$ ?

<!--en:ab2e0d6a-->
3. **Décalage de bord et perte sur les contours :** dans l'expérience d'apprentissage de contours verticaux $6 \times 8$, pourquoi la perte démarrait-elle à $\approx 12$, et quelle serait la perte initiale si la bande noire s'étendait jusqu'au bord droit (`X[:, 2:8] = 0`) ?

<!--en:250d6877-->
**Réponses :**
(1) La forme de sortie est $(10-3+1) \times (10-3+1) = 8 \times 8$ ($64$ sorties). La matrice `patches` est de forme $(64, 9)$ et multiplie le vecteur noyau $(9, 1)$.
(2) Pour $3 \times 3$ : $2L + 1 \ge 28 \implies L = 14$ couches. Pour $5 \times 5$ : $4L + 1 \ge 28 \implies L = 7$ couches.
(3) Chacune des 6 lignes comportait deux contours $\pm 1$ ($6 \times 2 \times 1^2 = 12$). Prolonger la bande noire jusqu'au bord droit supprime le contour noir-blanc de droite, ne laissant qu'un contour par ligne et divisant par deux la perte initiale à $\approx 6$.

<!--en:ba43a2dd-->
::: {.slide title="Résumé et points clés"}

<!--en:ce12e85f-->
[Synthèse de la section]{.kicker}

<!--en:ebc1b04f-->
- **Corrélation croisée 2D et apprentissage de contours :** fait glisser $\mathbf{K}$ sur les fenêtres valides ($(n_\textrm{h}-k_\textrm{h}+1)\times(n_\textrm{w}-k_\textrm{w}+1)$) ; la descente de gradient apprend $[1, -1]$ en 10 pas.

<!--en:09efe4f0-->
- **Produit matriciel im2col :** échange une duplication de patchs d'un facteur $k_\textrm{h} k_\textrm{w}\times$ contre un débit GEMM maximal sur GPU.

<!--en:3af8acd0-->
- **Champs récepteurs empilés :** $r = 1 + \sum (k_i - 1) = 2L+1$ pour des piles $3 \times 3$, avec une sensibilité gaussienne concentrée au centre.
