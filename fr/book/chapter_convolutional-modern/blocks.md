<!--en:14015428-->
# Blocs, goulots d'étranglement et branches : VGG, NiN, GoogLeNet

<!--en:734692bf-->
AlexNet (:numref:`sec_alexnet`) avait été façonné couche par couche : un noyau $11 \times 11$ ici, 384 canaux là, et un max-pooling après la première, la deuxième et la cinquième convolution. Ajuster chaque couche à la main reste gérable pour un modèle à huit couches, mais passer à vingt couches ou davantage exige des règles de conception systématiques. Fait tout aussi frappant, AlexNet concentre 92 % de ses 47 millions de paramètres dans sa tête de classification entièrement connectée, où ils ne contribuent qu'à hauteur de 5 % au calcul arithmétique et nécessitent un fort dropout pour ne pas mémoriser le jeu d'entraînement. Entre 2013 et 2014, trois architectures marquantes se sont attaquées tour à tour à ces verrous. Même si ces modèles précis sont rarement déployés tels quels aujourd'hui, les idées structurelles qu'ils ont introduites figurent dans presque tous les réseaux convolutifs modernes.

<!--en:59f11b2c-->
Premièrement, *VGG* :cite:`Simonyan.Zisserman.2014` a déplacé l'unité de conception des couches individuelles vers des *blocs* répétables composés de petites convolutions $3 \times 3$ suivies d'un pooling, ramenant toute une architecture à une liste concise de spécifications de blocs. Deuxièmement, *Network in Network* (NiN) :cite:`Lin.Chen.Yan.2013` a supprimé purement et simplement l'imposante tête entièrement connectée, en mélangeant les canaux en chaque pixel au moyen de convolutions $1 \times 1$ et en réduisant directement les dernières cartes de caractéristiques aux scores de classes grâce à un pooling global par moyenne. Troisièmement, *GoogLeNet* :cite:`Szegedy.Liu.Jia.ea.2015` a évité de s'engager sur une taille de noyau unique en exécutant plusieurs tailles de filtres en parallèle au sein de chaque bloc, tout en maintenant un coût raisonnable pour les grandes convolutions grâce à des goulots d'étranglement $1 \times 1$ réduisant le nombre de canaux. Nous construisons ci-dessous ces trois architectures, dénombrons leurs paramètres et leurs multiplications-additions comme pour AlexNet, puis les entraînons sur Fashion-MNIST avec le même calendrier cosinus afin de les comparer côte à côte.

<!--en:debe1453-->
## VGG : le bloc comme unité de conception

<!--en:dd8fad6a-->
### Empilements de convolutions $3 \times 3$

<!--en:3f6b9c8a-->
Si chaque couche convolutive était suivie d'un pooling de pas 2, une entrée de largeur $d$ ne pourrait admettre au plus que $\lfloor\log_2 d\rfloor$ couches avant de se réduire à $1 \times 1$ ($224 \to 112 \to 56 \to 28 \to 14 \to 7 \to 3 \to 1$). Pour aller plus en profondeur, il faut empiler plusieurs convolutions de pas 1 préservant la forme à chaque résolution spatiale avant de sous-échantillonner.

<!--en:71ea682c-->
VGG :cite:`Simonyan.Zisserman.2014` a adopté uniformément des noyaux $3 \times 3$, le plus petit filtre symétrique capable de capter les voisins gauche-droite et haut-bas. Deux couches $3 \times 3$ empilées couvrent le même champ récepteur $5 \times 5$ qu'une seule couche $5 \times 5$ en utilisant $2 \cdot 9c^2 = 18c^2$ poids au lieu de $25c^2$ ; trois couches $3 \times 3$ empilées couvrent une fenêtre $7 \times 7$ avec $27c^2$ poids au lieu de $49c^2$, tout en insérant trois non-linéarités ReLU au lieu d'une seule. Un *bloc VGG* empile `num_convs` convolutions $3 \times 3$ avec remplissage et activation ReLU, suivies d'un max-pooling $2 \times 2$ de pas 2 :

<!--en:0dbd5afd-->
### Le réseau VGG

<!--en:76991338-->
Un réseau VGG complet enchaîne une suite de blocs de ce type et y greffe la tête de classification dense d'AlexNet : deux couches cachées de 4096 unités avec dropout suivies de la couche de sortie. La :numref:`fig_vgg` met en regard VGG-11 et AlexNet. Cinq étapes de pooling divisent successivement par deux une entrée $224 \times 224$ jusqu'à $7 \times 7$, tandis que le nombre de canaux double d'une étape à la suivante jusqu'à atteindre 512.

<!--en:078f5220-->
![AlexNet (à gauche) et VGG-11 (à droite) pour des images monocanal $224 \times 224$ et dix classes ; l'entrée se trouve en bas. Les couches d'AlexNet sont choisies une par une ; VGG répète un même bloc, plusieurs convolutions $3 \times 3$ suivies d'un max-pooling, pour un nombre croissant de canaux.](../img/arch-vgg.svg)

<!--en:eb54da00-->
Comme chaque bloc VGG est entièrement décrit par deux entiers (son nombre de convolutions et son nombre de canaux de sortie), tout le corps convolutif peut être transmis sous la forme d'une liste de couples `(num_convs, out_channels)` (`arch`). Plutôt que de figer une architecture unique, VGG définit une *famille paramétrée* : VGG-11, VGG-16 et VGG-19 partagent exactement la même classe et ne diffèrent que par `arch`. Traiter la topologie du réseau comme une donnée modulaire plutôt que comme du code câblé à la main constitue l'héritage le plus durable de VGG. Comme à la :numref:`sec_alexnet`, nous initialisons tous les réseaux de cette section avec des poids normaux selon He et des biais nuls.

<!--en:4da14f49-->
Comme pour AlexNet, les réseaux sont construits à partir de conteneurs `HybridSequential` et de `HybridBlock`, puis compilés en un seul graphe par `hybridize()`. La couche `Dense` de Gluon aplatit son entrée, de sorte que la tête n'a besoin d'aucune couche d'aplatissement dédiée.

<!--en:6bf815dd-->
Comme pour AlexNet, le `Trainer` appelle `weight_init` sur chaque couche une fois que le premier mini-lot a fixé les formes des couches paresseuses.

<!--en:c38ad8f5-->
`he()` attribue à chaque couche son propre initialiseur, car un initialiseur Keras sans graine fixée renvoie les mêmes valeurs à chaque appel.

<!--en:29e469ea-->
Le dictionnaire `init` transmet l'initialiseur des poids et les flux de nombres aléatoires à chaque couche.

<!--en:211ab761-->
`VGG` reçoit la taille de l'image via `input_shape`, car les couches NNX ont besoin de connaître leur taille d'entrée dès leur construction : la première couche entièrement connectée lit $h w c$ nombres pour une carte de caractéristiques finale de $h \times w$ pixels et $c$ canaux.

<!--en:ce5d79ce-->
VGG-11, la plus petite variante de l'article original, empile cinq blocs comportant (1, 1, 2, 2, 2) couches convolutives et (64, 128, 256, 512, 512) canaux, soit huit couches convolutives et trois couches denses, pour un total de 11 couches paramétrées. Inspectons les formes des tenseurs intermédiaires sur une image $224 \times 224$.

<!--en:c53876b3-->
Le dernier bloc convolutif produit un tenseur $512 \times 7 \times 7$, qui s'aplatit en 25 088 caractéristiques à l'entrée de la tête dense. Un décompte couche par couche analogue à celui d'AlexNet montre que VGG-11 compte 128,8 millions de paramètres et effectue 7,5 milliards de multiplications-additions par image, soit huit fois le volume de calcul d'AlexNet. Une fois encore, paramètres et calculs résident à des endroits totalement différents : la tête dense concentre 93 % de tous les poids, sa première matrice $25{,}088 \times 4096$ représentant à elle seule 103 millions de paramètres.

<!--en:70d292d9-->
### Entraînement

<!--en:7fb7b362-->
Exécuter huit fois le volume de calcul d'AlexNet étant inutilement lourd pour une démonstration sur Fashion-MNIST, nous entraînons un VGG-11 de largeur réduite d'un facteur quatre, doté de 16, 32, 64, 128 et 128 canaux, qui effectue 512 millions de multiplications-additions par image, soit environ la moitié des 938 millions d'AlexNet. Tous les autres réglages d'entraînement reprennent ceux de la :numref:`sec_alexnet` : images suréchantillonnées en $224 \times 224$, taille du lot égale à 128 et 10 époques de SGD avec le calendrier cosinus à échauffement de la :numref:`sec_alexnet`, en réutilisant `configure_optimizers` d'AlexNet.

<!--en:bec8842c-->
Le seul hyperparamètre qui varie d'un réseau à l'autre dans cette section est le taux d'apprentissage de crête. À une valeur de crête de 0,1 plusieurs des architectures non normalisées ci-dessous frôlent l'instabilité, divergeant parfois ou stagnant au niveau du hasard ; ces modèles sont donc entraînés à 0,03. Notre VGG à largeur réduite d'un quart s'entraîne régulièrement à 0,1 et gagne 1,5 à 2 points de pourcentage par rapport à 0,03 ; nous l'exécutons donc à 0,1.

<!--en:be5ef793-->
Une fois le calendrier cosinus à échauffement associé, nous entraînons notre `VGG` à largeur réduite d'un quart sur Fashion-MNIST en $224 \times 224$ pendant 10 époques et enregistrons sa trajectoire de validation dans `val_acc['VGG']`.

<!--en:53d06342-->
Notre VGG à largeur réduite d'un quart atteint environ 93 % d'exactitude de validation, soit deux points de pourcentage de mieux qu'AlexNet avec environ moitié moins d'opérations arithmétiques. À dire vrai, une bonne part de cette avance tient au taux d'apprentissage plus élevé : au taux de crête de 0,03 utilisé pour AlexNet, ce même VGG termine juste en dessous de 92 %, comme nous le vérifierons sous peu. Remarquons toutefois ce que le rétrécissement du corps convolutif n'a pas corrigé : bien que les convolutions aient fondu à seulement 0,6 million de paramètres, la tête dense projette toujours $128 \times 7 \times 7 = 6272$ activations vers 4096 unités cachées, concentrant 42,5 millions des 43,1 millions de paramètres du modèle, soit une proportion stupéfiante de 99 %. Les blocs ont structuré le corps du réseau, tout en laissant sa tête aussi hypertrophiée qu'auparavant.

<!--en:bfb24bf3-->
## NiN : convolutions $1 \times 1$ et pooling global par moyenne

<!--en:6abc2384-->
Une tête de classification dense consomme des dizaines de millions de paramètres parce qu'elle attribue un poids distinct reliant chaque coordonnée spatiale de chaque canal à chaque unité cachée. Toute cette capacité ne sert pourtant qu'une seule tâche : résumer les dernières cartes de caractéristiques en logits de classes. *Network in Network* (NiN) pose la question de savoir si l'on peut se passer entièrement de cette tête dense tout en enrichissant la non-linéarité interne à chaque bloc convolutif. Rappelons qu'une convolution standard suivie d'une fonction ReLU n'applique qu'un filtre linéaire seuillé à chaque patch local. Pour calculer une fonction non linéaire plus riche sur la même fenêtre spatiale sans élargir le noyau, nous pouvons empiler des couches de mélange de canaux pixel par pixel : exactement les convolutions $1 \times 1$ présentées à la :numref:`subsec_1x1`.

<!--en:4831b688-->
### Blocs NiN

<!--en:195f8123-->
Comme une convolution $1 \times 1$ applique indépendamment la même couche entièrement connectée en chaque pixel, faire suivre une convolution spatiale de deux convolutions $1 \times 1$ (chacune associée à une activation ReLU) revient à placer un mini-MLP à une couche cachée en chaque position spatiale, d'où le nom *network in network* (« réseau dans le réseau »). La :numref:`fig_nin` met en regard la tête dense de VGG et la partie terminale de NiN.

<!--en:4eb38e1a-->
![La tête de VGG (à gauche) et la fin de NiN (à droite), toutes deux pour dix classes ; l'entrée se trouve en bas. VGG aplatit sa dernière carte de caractéristiques vers des couches entièrement connectées. Après un dropout, le dernier bloc de NiN, composé d'une convolution $3 \times 3$ et de deux convolutions $1 \times 1$ sans ReLU après la dernière, émet un canal par classe, puis un pooling global par moyenne transforme chaque canal en un score.](../img/arch-nin.svg)

<!--en:7d7f64a2-->
### Pooling global par moyenne

<!--en:84f24cf0-->
Pour son architecture dorsale, NiN reprend les tailles de noyaux et nombres de canaux initiaux d'AlexNet : des blocs débutant par des convolutions $11 \times 11$, $5 \times 5$ et $3 \times 3$ de largeurs 96, 256 et 384, chacun suivi d'un max-pooling $3 \times 3$ de pas 2. Au sommet du réseau, en revanche, NiN rompt nettement avec AlexNet et VGG. Après un dropout, un quatrième bloc NiN à 384 canaux se termine par une convolution $1 \times 1$ dont le nombre de canaux de sortie est égal au nombre de classes (10 pour Fashion-MNIST), puis un *pooling global par moyenne* calcule la moyenne de chacune de ces dix cartes de caractéristiques sur toutes les coordonnées spatiales afin de produire directement les dix logits de classes. En l'absence totale de paramètres dans cette tête de pooling, c'est le dernier bloc lui-même qui doit apprendre à produire une forte réponse spatiale moyenne dans le canal correspondant à la vraie classe.

<!--en:4b90a4d9-->
Relevons un détail d'implémentation important : lorsque `num_classes` est passé à `nin_block`, cette dernière convolution $1 \times 1$ omet l'activation ReLU parce que ses sorties sont des logits bruts de classes. Placer une activation ReLU sur les logits risquerait de tuer définitivement une classe : si toutes les positions spatiales du canal d'une classe devenaient négatives sur l'ensemble du jeu de données, son logit et son gradient s'annuleraient identiquement, empêchant à jamais la SGD de la réactiver.

<!--en:9700d406-->
Le pooling global par moyenne apporte un second avantage conceptuel en plus de l'économie de paramètres. Comme les convolutions sont équivariantes par translation et que la moyenne sur toutes les coordonnées spatiales est invariante par permutation, les scores de classes obtenus ne dépendent pas de l'*endroit* où un objet apparaît dans l'image (aux effets de bord et de pas près). À l'inverse, une tête dense aplatie affecte des poids distincts à chaque cellule spatiale et doit réapprendre chaque objet à chaque position.

<!--en:c178d69b-->
Suivons les formes des tenseurs sur une entrée $224 \times 224$.

<!--en:f99ca3ba-->
Exactement comme dans AlexNet, les dimensions spatiales décroissent de 224 à 54, 26, 12 et 5, après quoi le dernier bloc NiN émet dix cartes de scores $5 \times 5$ que le pooling global par moyenne réduit à dix logits. La suppression de la tête dense fait chuter le nombre de paramètres à seulement 3,4 millions (à peine 7 % de l'empreinte d'AlexNet), tandis que le volume total de calcul reste comparable, à 798 millions de multiplications-additions par image (contre 938 millions pour AlexNet), car les convolutions $1 \times 1$ ajoutées déplacent le calcul vers le corps convolutif.

<!--en:513da5f5-->
### Entraînement de NiN

<!--en:def88d1b-->
Nous entraînons NiN avec le même calendrier d'optimiseur que VGG, en retenant un taux d'apprentissage de crête de 0,03 car les exécutions à 0,1 divergent parfois.

<!--en:385f30aa-->
Après 10 époques, NiN atteint environ 89 % d'exactitude de validation, soit environ deux points de moins qu'AlexNet et quatre de moins que notre VGG réduit d'un quart. Sa perte d'entraînement termine autour de 0,30 (contre environ 0,22 pour AlexNet) et sa perte de validation la suit de près, ce qui indique qu'en 10 époques NiN est en léger sous-apprentissage sans surapprentissage. Prise isolément, l'architecture NiN offre des performances modestes au regard de son coût arithmétique ; son influence durable tient aux deux primitives réutilisables qu'elle a popularisées : les convolutions $1 \times 1$ de mélange de canaux et les têtes à pooling global par moyenne.

<!--en:e79ddcb0-->
### Une tête de pooling pour VGG

<!--en:09a0e42f-->
Comme NiN modifie simultanément le corps convolutif et la tête de classification, son score ne suffit pas à mesurer la contribution réelle de la tête dense. Pour isoler proprement l'effet de la tête, nous conservons exactement le même corps VGG réduit d'un quart et ne redéfinissons que `VGG.head`. Dans `PooledVGG`, un pooling global par moyenne résume les 128 canaux de sortie du dernier bloc, puis une unique couche linéaire projette directement ces 128 caractéristiques sur les dix classes, supprimant ainsi 42,5 millions des 43,1 millions de paramètres du réseau (et autant de multiplications-additions).

<!--en:52776463-->
Comme `PooledVGG`, à l'instar de `NiN`, peut diverger ou s'effondrer à 0,1 nous entraînons `VGG` et `PooledVGG` au même taux d'apprentissage de crête `lr=0.03` et enregistrons leurs exactitudes finales de validation dans `heads`.

<!--en:54984f27-->
`PooledVGG` termine entre 89 et 90 % d'exactitude de validation, soit environ deux points de pourcentage derrière le `VGG` à tête dense (de 91 à 92 % au même taux de crête 0,03), avec une perte d'entraînement plus élevée (environ 0,25 contre environ 0,20). Ainsi, pour ce corps convolutif étroit entraîné pendant 10 époques sur Fashion-MNIST, la capacité supplémentaire de la tête dense rapporte environ deux points d'exactitude, au prix de 99 % des paramètres du modèle.

<!--en:ad6b848c-->
## GoogLeNet : blocs multi-branches

<!--en:91b674ce-->
Toutes les architectures étudiées jusqu'ici obligeaient le concepteur à choisir une unique taille de noyau à chaque couche : $1 \times 1$ mélange localement les canaux, $3 \times 3$ capte les textures fines et $5 \times 5$ couvre des voisinages plus étendus, alors même que les objets d'une photographie réelle apparaissent à toutes les échelles. GoogLeNet contourne complètement ce dilemme : son *bloc Inception* traite la même entrée à travers plusieurs tailles de noyaux en parallèle et concatène leurs sorties le long de l'axe des canaux. Exécuter plusieurs tailles de filtres simultanément ferait exploser naïvement tant les paramètres que les calculs ; GoogLeNet emprunte donc la convolution $1 \times 1$ de NiN comme goulot d'étranglement de réduction de dimension en amont de chaque filtre spatial coûteux.

<!--en:c0b25dcc-->
### Le bloc Inception

<!--en:de521f68-->
Comme l'illustre la :numref:`fig_inception`, chaque bloc Inception répartit son entrée sur quatre branches parallèles : (1) une convolution $1 \times 1$ ; (2) une réduction du nombre de canaux en $1 \times 1$ suivie d'une convolution $3 \times 3$ ; (3) une réduction du nombre de canaux en $1 \times 1$ suivie d'une convolution $5 \times 5$ ; et (4) un max-pooling $3 \times 3$ de pas 1 suivi d'une convolution $1 \times 1$. Chaque branche applique un remplissage préservant la hauteur et la largeur spatiales afin que les quatre sorties puissent être concaténées proprement le long de la dimension des canaux. Les nombres de canaux par branche jouent le rôle de boutons de réglage répartissant la capacité entre les différentes échelles spatiales. (Le nom du bloc fait un clin d'œil au film *Inception* et au mème de l'apprentissage profond « il faut aller plus profond ».)

<!--en:fd7b1972-->
![Le bloc Inception ; l'entrée se trouve en bas. Quatre branches parallèles lisent la même entrée avec différentes tailles de noyaux ; des convolutions $1 \times 1$ réduisent le nombre de canaux avant les convolutions $3 \times 3$ et $5 \times 5$ ; les sorties des branches sont concaténées le long de la dimension des canaux. Les formes indiquées sont celles du premier bloc Inception de GoogLeNet sur une entrée $224 \times 224$.](../img/arch-inception-block.svg)

<!--en:9c4879f5-->
Le premier bloc Inception de GoogLeNet illustre de façon éloquente les économies procurées par la réduction de canaux en $1 \times 1$. Sur une entrée $224 \times 224$, il reçoit 192 canaux à la résolution $28 \times 28$ (:numref:`fig_inception`). Avec des largeurs de branches $c_1 = 64$, $c_2 = (96, 128)$, $c_3 = (16, 32)$ et $c_4 = 32$, il produit $64 + 128 + 32 + 32 = 256$ canaux à la même résolution $28 \times 28$. Appliquer directement une convolution $5 \times 5$ faisant passer de 192 à 32 canaux exigerait $25 \cdot 192 \cdot 32 = 153{,}600$ poids. Projeter d'abord les 192 canaux sur 16 ne coûte que $192 \cdot 16 = 3{,}072$ poids pour la réduction $1 \times 1$, plus $25 \cdot 16 \cdot 32 = 12{,}800$ pour le filtre $5 \times 5$, soit 15 872 poids au total : une réduction d'un facteur presque dix tant en paramètres qu'en multiplications-additions. Placer une projection $1 \times 1$ étroite en amont d'une convolution spatiale coûteuse s'appelle un *goulot d'étranglement* (bottleneck), devenu l'une des primitives les plus répandues en vision profonde et que nous retrouverons à la :numref:`subsec_resnext` et à la :numref:`sec_efficient_cnns`.

<!--en:95ddcd32-->
### Module d'entrée, corps et tête

<!--en:8fbced55-->
À l'échelle globale, GoogLeNet a instauré le schéma tripartite *module d'entrée–corps–tête* partagé par presque toutes les architectures dorsales modernes de vision. Le *module d'entrée* (stem) ingère les pixels bruts à travers un court empilement de convolutions classiques et de couches de pooling (ici trois convolutions et deux max-poolings), réduisant rapidement la résolution spatiale d'un facteur huit tout en portant la largeur à 192 canaux. Le *corps* (body) enchaîne neuf blocs Inception organisés en trois étapes de deux, cinq et deux blocs, séparées par un max-pooling de pas 2. Enfin, la *tête* (head) adopte l'architecture compacte de NiN : un pooling global par moyenne suivi d'une unique couche linéaire de classification.

<!--en:e6d43d32-->
Les largeurs par branche des neuf blocs Inception ont été ajustées à la main dans l'article original plutôt que déduites d'une formule simple. Tout comme pour VGG, nous encodons l'ensemble de ce schéma sous forme de données structurées : un n-uplet d'étapes contenant chacune un n-uplet de configuration par bloc Inception :

<!--en:5edb9d08-->
Passer `arch` à `GoogLeNet` assemble le module d'entrée, les trois étapes Inception séparées par du max-pooling et la tête de pooling global.

<!--en:3e671361-->
Avec cinq opérations de sous-échantillonnage de pas 2 au total, dont trois dans le module d'entrée (la convolution initiale $7 \times 7$ plus deux max-poolings) et deux entre les étapes Inception, GoogLeNet divise la résolution spatiale par 32. Pour que l'entraînement sur Fashion-MNIST reste rapide, nous redimensionnons les entrées en $96 \times 96$, de sorte que les trois étapes Inception opèrent aux résolutions $12 \times 12$, $6 \times 6$ et $3 \times 3$ tandis que le nombre de canaux grimpe de 192 après le module d'entrée à 480, 832 et 1024.

<!--en:a9a0d159-->
GoogLeNet est de loin l'architecture la plus profonde de cette section, avec 22 couches paramétrées le long de son plus long chemin (trois dans le module d'entrée, deux par bloc Inception sur neuf blocs, et la tête linéaire). Comme pour NiN, nous l'entraînons à un taux d'apprentissage de crête de 0,03 car certaines exécutions à 0,1 stagnent au niveau du hasard. Gardons un détail expérimental à l'esprit pour la comparaison qui suit : comme l'entraînement s'effectue sur des entrées $96 \times 96$ plutôt que $224 \times 224$, les 6,0 millions de paramètres de GoogLeNet n'exigent que 276 millions de multiplications-additions par image.

<!--en:86c504cb-->
Après 10 époques, GoogLeNet termine autour de 91 % d'exactitude de validation, égalant AlexNet au même taux d'apprentissage de crête, avec une perte d'entraînement légèrement inférieure (juste sous 0,20) et une perte de validation équivalente (environ 0,25).

<!--en:8c8caa4a-->
## Comparaison des réseaux

<!--en:76ffc31a-->
Comme le calendrier cosinus fait décroître régulièrement le taux d'apprentissage jusqu'à zéro, l'exactitude de validation à la dernière époque est stable pour les quatre modèles et nous permet de les comparer directement :

<!--en:ec6e9425-->
Le :numref:`tab_blocks_scoreboard` réunit LeNet, AlexNet et les quatre architectures de cette section, en indiquant la résolution d'entrée, le nombre de paramètres, les multiplications-additions par image, le taux d'apprentissage de crête et l'exactitude de validation sur Fashion-MNIST.

<!--en:2bf8fec3-->
:Paramètres, multiplications-additions et exactitude de validation sur Fashion-MNIST des réseaux de la :numref:`sec_lenet`, de la :numref:`sec_alexnet` et de cette section. Les multiplications-additions sont comptées par image à la taille d'entrée utilisée pour l'entraînement. Les exactitudes sont mesurées après 10 époques au taux d'apprentissage de crête indiqué, sous forme de plages sur plusieurs exécutions ; une valeur unique signifie que les exécutions concordent à un demi-point près. Celles de LeNet sont mesurées après 30 époques à taux d'apprentissage constant.

<!--en:802f11e3-->
| réseau | entrée | paramètres | multiplications-additions | taux de crête | exactitude de validation |

<!--en:66e6fc81-->
| LeNet | $28 \times 28$ | 0,06M | 0,4M | 2,0 | 88–90 % (30 époques) |

<!--en:4595ffc4-->
| AlexNet | $224 \times 224$ | 46,8M | 938M | 0,03 | 91 % |

<!--en:59c5d0fe-->
| VGG, quart de largeur | $224 \times 224$ | 43,1M | 512M | 0,1 | 93 % |

<!--en:8209b159-->
| VGG, quart de largeur | $224 \times 224$ | 43,1M | 512M | 0,03 | 91–92 % |

<!--en:fe2927cf-->
| VGG, quart de largeur, tête de pooling | $224 \times 224$ | 0,6M | 470M | 0,03 | 89–90 % |

<!--en:addf48a5-->
| NiN | $224 \times 224$ | 3,4M | 798M | 0,03 | 89 % |

<!--en:8b2c2564-->
| GoogLeNet | $96 \times 96$ | 6,0M | 276M | 0,03 | 91 % |

<!--en:21d8f540-->
Trois enseignements se dégagent du :numref:`tab_blocks_scoreboard` :

<!--en:4ea9280a-->
1. **Le volume brut de calcul ne dicte pas l'exactitude :** le VGG réduit d'un quart obtient la meilleure exactitude avec la moitié des multiplications-additions d'AlexNet, tandis que NiN dépense presque autant de calcul qu'AlexNet tout en terminant deux points plus bas.

<!--en:0cf9f67e-->
2. **Les goulots d'étranglement et le sous-échantillonnage du module d'entrée réduisent drastiquement les budgets de paramètres et de pixels :** GoogLeNet égale l'exactitude de 91 % d'AlexNet avec $8\times$ moins de paramètres (6,0M contre 46,8M) et des entrées $96 \times 96$ (276M de multiplications-additions, même si en $224 \times 224$ GoogLeNet effectue environ 1,5B de multiplications-additions).

<!--en:24622eca-->
3. **Le pooling global par moyenne échange une légère marge d'exactitude sur des corps étroits contre une économie massive de paramètres :** remplacer la tête dense de `VGG` par un pooling global par moyenne (`PooledVGG`) supprime 99 % de ses paramètres (43,1M $\to$ 0,6M) au prix d'environ 2 points de pourcentage sur Fashion-MNIST, tandis que sur ImageNet le corps plus profond de GoogLeNet associé à une tête de pooling a nettement battu des modèles VGG de 144M de paramètres.

<!--en:af1f2655-->
Relevons également un plafond commun à ces quatre réseaux : aucun ne normalise les activations intermédiaires, aucun ne dépasse environ 22 couches sans têtes auxiliaires ni préentraînement par étapes, et NiN, `PooledVGG` ainsi que GoogLeNet deviennent tous instables lorsque le taux d'apprentissage de crête passe de 0,03 à 0,1. À la :numref:`sec_batch_norm`, nous remédions directement à cette fragilité d'échelle.

<!--en:30ac03ff-->
## Résumé

<!--en:87cbece4-->
Après AlexNet, la vision profonde est passée de la conception artisanale de couches isolées à l'assemblage de blocs modulaires. VGG a introduit des empilements répétables de convolutions $3 \times 3$ avec remplissage et de pooling, montrant que de petits noyaux empilés couvrent de larges champs récepteurs avec moins de poids et davantage de non-linéarités tout en faisant de la topologie du réseau une donnée. NiN a introduit le mélange de canaux pixel par pixel en $1 \times 1$ et remplacé les imposantes têtes de classification denses (qui concentrent plus de 90 % des poids dans AlexNet et VGG) par un pooling global par moyenne dépourvu de paramètres. GoogLeNet a combiné des branches parallèles multi-échelles et des goulots d'étranglement $1 \times 1$ au sein d'une organisation claire en module d'entrée–corps–tête. Sur Fashion-MNIST avec un calendrier cosinus à échauffement commun, le VGG réduit d'un quart arrive en tête en exactitude, GoogLeNet égale AlexNet avec un huitième de ses paramètres, et le remplacement de la tête dense de VGG par un pooling global par moyenne économise 99 % de ses paramètres au prix d'environ deux points de pourcentage.

<!--en:2294243a-->
## Exercices

<!--en:e377c9ef-->
1. **VGG-16 à partir de sa configuration.** VGG-16 empile 13 couches convolutives réparties en cinq blocs selon `arch=((2, 64), (2, 128), (3, 256), (3, 512), (3, 512))` et trois couches entièrement connectées de 4096, 4096 et 1000 unités sur des images RVB $224 \times 224$.
    1. Dénombrez à la main ses paramètres et ses multiplications-additions, séparément pour le corps convolutif et pour la tête entièrement connectée, et comparez votre total aux 138 millions de paramètres annoncés par :citet:`Simonyan.Zisserman.2014`.
    1. Quelle couche unique contient le plus de paramètres ? Quelles couches effectuent le plus de multiplications-additions, et pourquoi plusieurs couches convolutives arrivent-elles ex æquo ?

<!--en:3e0b32bf-->
1. [code] **Résolution native.** Les images de Fashion-MNIST sont de taille $28 \times 28$, de sorte qu'un suréchantillonnage en $224 \times 224$ dépense du calcul sans ajouter d'information.
    1. Entraînez le `VGG` réduit d'un quart (`arch=((1, 16), (1, 32), (2, 64), (2, 128), (2, 128))`, `lr=0.1`) sur des images redimensionnées en $56 \times 56$ et en $84 \times 84$. Indiquez la taille spatiale de la carte de caractéristiques entrant dans la tête dense à chaque résolution, et comparez l'exactitude de validation ainsi que le temps par époque à l'exécution en $224 \times 224$.
    1. Tel qu'il est écrit, `GoogLeNet` accepte directement une entrée $28 \times 28$, car chaque opération de pas 2 applique un remplissage divisant la résolution par deux (arrondie à l'entier supérieur). Calculez la résolution spatiale à laquelle opère chacune des trois étapes Inception sur une entrée $28 \times 28$. Que calculent les branches $3 \times 3$ et $5 \times 5$ lors de la dernière étape ?

<!--en:f0cb83fb-->
1. **D'où viennent les économies.** ● À l'aide des décomptes par couche de cette section et du :numref:`tab_alexnet_cost` :
    1. Pour VGG-11, `NiN` et `GoogLeNet` sur une image monocanal $224 \times 224$ à 10 classes, séparez les paramètres et les multiplications-additions entre les couches convolutives et la tête de classification.
    1. Par rapport à VGG-11, `NiN` économise-t-il davantage de paramètres dans son corps ou dans sa tête ? Qu'en est-il de `GoogLeNet` ? Répondez aux mêmes questions pour les multiplications-additions et nommez le choix de conception responsable de chaque économie.

<!--en:ab640df9-->
1. [code] **Ablation d'Inception à une seule branche.** ● Construisez une variante de `GoogLeNet` dont les blocs Inception ne conservent que la branche $3 \times 3$ précédée de sa réduction $1 \times 1$ : faites émettre à la convolution $3 \times 3$ autant de canaux que le bloc complet à quatre branches, et choisissez la largeur de la réduction $1 \times 1$ de manière que le nombre de paramètres de chaque bloc reste à moins de 10 % de l'original. Entraînez les deux réseaux sur Fashion-MNIST en $96 \times 96$ et comparez leurs exactitudes de validation. Que nous apprend ce résultat sur le mélange de plusieurs tailles de noyaux au sein d'un même bloc ?

<!--en:432ec46c-->
[Discussions](https://d2l.discourse.group/t/77)

<!--en:0d4deb7f-->
[Discussions](https://d2l.discourse.group/t/78)

<!--en:f7aec69c-->
[Discussions](https://d2l.discourse.group/t/277)

<!--en:fbf2271e-->
[Discussions](https://d2l.discourse.group/t/18002)

<!--en:a4f10707-->
Blocs, goulots d'étranglement et branches : VGG, NiN, GoogLeNet<br>**blocs $3\times 3$ répétables · mélange de canaux $1\times 1$ · pooling global par moyenne · Inception multi-branches**

<!--en:bd6fc5c8-->
::: {.slide title="Deux défauts structurels de la conception couche par couche d'AlexNet"}

<!--en:b8c6532e-->
[Motivation et verrous de conception]{.kicker}

<!--en:5399ca25-->
- **Listes de couches ad hoc :** choisir des noyaux $11 \times 11$, $5 \times 5$ et $3 \times 3$ couche par couche n'offre aucun modèle systématique pour des réseaux de 20 couches et plus.

<!--en:1829027e-->
- **Tête dense de 43 M de paramètres :** concentre 92 % des poids d'AlexNet pour seulement 5 % de ses MAC.

<!--en:0d7a223e-->
- **Trois solutions :** **VGG** (blocs $3 \times 3$), **NiN** (convolutions $1 \times 1$ + pooling global par moyenne) et **GoogLeNet** (goulots d'étranglement $1 \times 1$ multi-branches dans une organisation module d'entrée–corps–tête).

<!--en:58f86fd8-->
::: {.slide title="Pourquoi empiler d'étroites convolutions 3×3 plutôt que de grands noyaux ?"}

<!--en:2a75b96a-->
[VGG : champ récepteur par FLOP]{.kicker}

<!--en:19b10211-->
- **Champ récepteur équivalent :** deux couches $3 \times 3$ couvrent $5 \times 5$ ; trois couches $3 \times 3$ couvrent $7 \times 7$ ($r = 2k+1$).

<!--en:5394399f-->
- **Moins de poids et de MAC :** deux couches $3 \times 3$ utilisent $18c^2$ contre $25c^2$ (**28 % de moins**) ; trois couches $3 \times 3$ utilisent $27c^2$ contre $49c^2$ (**45 % de moins**).

<!--en:0eb07bd0-->
- **Non-linéarité enrichie :** insère $k$ activations ReLU au lieu de 1.

<!--en:229acbd5-->
::: {.slide title="Implémenter un bloc VGG réutilisable" except="tensorflow"}

<!--en:d80dad6b-->
[VGG : code du bloc modulaire]{.kicker}

<!--en:9808143d-->
Un bloc VGG répète `num_convs` convolutions $3\times 3$ avec remplissage ($p=1$, préservant hauteur et largeur) suivies d'un max-pooling $2\times 2$ de pas 2 qui divise par deux les dimensions spatiales :

<!--en:59b4c445-->
::: {.slide title="Implémenter un bloc VGG réutilisable" only="tensorflow"}

<!--en:d80dad6b-2-->
[VGG : code du bloc modulaire]{.kicker}

<!--en:1a7057c8-->
Un bloc VGG répète `num_convs` convolutions $3\times 3$ avec remplissage (`padding='same'`, préservant hauteur et largeur) suivies d'un max-pooling $2\times 2$ de pas 2 qui divise par deux les dimensions spatiales :

<!--en:d51ddf7d-->
::: {.slide title="La topologie du réseau comme donnée : la famille VGG"}

<!--en:020c4f87-->
[VGG : architecture paramétrée]{.kicker}

<!--en:cbea8bf4-->
Comme chaque bloc VGG est défini par un couple `(num_convs, out_channels)`, toute une famille d'architectures se spécifie en passant une liste `arch` à une unique classe :

<!--en:3169cc16-->
- **Spécification de VGG-11 :** `arch = ((1, 64), (1, 128), (2, 256), (2, 512), (2, 512))` (8 convolutions + 3 couches denses = 11 couches).

<!--en:970c1bb9-->
- **Invariant résolution-largeur :** cinq poolings de pas 2 divisent par deux $224$ $\to$ $112$ $\to$ $56$ $\to$ $28$ $\to$ $14$ $\to$ $7$ tandis que les canaux doublent $64$ $\to$ $128$ $\to$ $256$ $\to$ $512$, gardant le coût par couche $h w c^2$ presque constant d'une étape à l'autre.

<!--en:202e9168-->
- **VGG-16 et VGG-19 :** il suffit de passer `arch` à `(2, 2, 3, 3, 3)` ou `(2, 2, 4, 4, 4)` blocs sans modifier le code de la classe.

<!--en:8441c2d9-->
::: {.slide title="Formes de VGG-11 et goulot dense à 103 M de paramètres" layout="tall-output"}

<!--en:93979781-->
[VGG : bilan des ressources]{.kicker}

<!--en:d2880844-->
L'inspection de VGG-11 sur une entrée $224\times 224$ montre que la modularisation du corps convolutif a laissé la tête de classification encore plus lourde que celle d'AlexNet :

<!--en:b49e37da-->
- **Corps convolutif :** 8 couches contiennent $9.2\text{M}$ de paramètres (7 %) et exécutent $7.43\text{G}$ de multiplications-additions (98 % du calcul, soit $8\times$ AlexNet).

<!--en:73437086-->
- **Tête dense aplatie :** la carte finale $512 \times 7 \times 7$ s'aplatit en $25{,}088$ caractéristiques, portant la première matrice dense à $25{,}088 \times 4096 = 102.8\text{M}$ de poids ($119.6\text{M}$ sur les trois couches denses, soit **93 % des 128,8M de paramètres de VGG-11**).

<!--en:87522563-->
::: {.slide title="Entraîner VGG-11 à largeur réduite d'un quart sur Fashion-MNIST"}

<!--en:2483d5f2-->
[VGG : résultats expérimentaux]{.kicker}

<!--en:47015710-->
Réduire d'un facteur quatre le nombre de canaux à `(16, 32, 64, 128, 128)` abaisse le calcul à $512\text{M}$ de multiplications-additions (la moitié d'AlexNet) et permet un entraînement stable au taux d'apprentissage de crête $\eta_0 = 0.1$ :

<!--en:3ef4e79c-->
- **Exactitude et calcul :** ce VGG réduit d'un quart atteint **$\approx 93\%$** d'exactitude de validation en 10 époques, soit 2 points devant AlexNet pour moitié moins de calcul (et $91\text{--}92\%$ au taux $\eta_0 = 0.03$ d'AlexNet).

<!--en:ff585b8a-->
- **Le problème de la tête persiste :** rétrécir le corps ramène les poids convolutifs à $0.6\text{M}$, mais la tête dense ($6272$ $\to$ $4096$ $\to$ $4096$ $\to$ $10$) détient encore **$42.5\text{M}$ des $43.1\text{M}$ de paramètres (99 %)**.

<!--en:ff1f6ff2-->
::: {.slide title="NiN : mélange des canaux par pixel avec des convolutions 1×1"}

<!--en:5f7fef73-->
[Network in Network (NiN)]{.kicker}

<!--en:c9b91b19-->
- **MLP partagé par pixel :** fait suivre chaque convolution spatiale $k \times k$ de deux convolutions $1 \times 1$ + ReLU sur les canaux en chaque position $(x, y)$.

<!--en:a1d6cc2e-->
::: {.slide title="Le pooling global par moyenne élimine la tête à 43 M de paramètres"}

<!--en:cdcf1228-->
[NiN : tête de classification sans paramètres]{.kicker}

<!--en:dd7c2fa2-->
Au lieu d'aplatir les cartes de caractéristiques vers d'immenses couches denses, NiN projette directement le dernier bloc sur $K$ canaux de classes et moyenne spatialement chaque canal :

<!--en:a30a4c7e-->
- **Agrégation spatiale sans paramètre :** le dernier bloc NiN émet une carte de caractéristiques $h \times w$ par classe ($K=10$), puis le *pooling global par moyenne* calcule la moyenne de chaque carte $5\times 5$ pour fournir directement les $10$ logits de classes :
  $$z_k = \frac{1}{h w} \sum_{x=1}^h \sum_{y=1}^w X_{k, x, y}$$

<!--en:c3881a33-->
- **Invariance par translation intégrée :** moyenner sur toutes les coordonnées $(x,y)$ rend les scores de classes invariants à la position de l'objet.

<!--en:a9d7a3bf-->
- **Réduction de 14× des paramètres :** le nombre total de paramètres chute de $46.8\text{M}$ pour AlexNet à **$3.4\text{M}$** ($798\text{M}$ de MAC).

<!--en:05cae7ad-->
::: {.slide title="Piège critique : ne jamais placer de ReLU sur les cartes finales de logits"}

<!--en:ae734a52-->
[NiN : piège d'implémentation et d'entraînement]{.kicker}

<!--en:862014d0-->
Lorsque `num_classes` est fourni au dernier `nin_block`, omettre l'activation ReLU après la dernière convolution $1\times 1$ est indispensable à l'entraînement :

<!--en:e84c07b7-->
- **Mode de défaillance par classe morte :** si une ReLU suivait la dernière couche $1\times 1$, tout canal de classe dont les entrées spatiales $5\times 5$ deviendraient toutes négatives serait tronqué à $0$ partout, produisant identiquement un logit $z_k = 0$ et un gradient $\partial L / \partial W = 0$, ce qui éteindrait définitivement cette classe.

<!--en:bd649a11-->
- **Entraînement de NiN sur Fashion-MNIST :** au taux d'apprentissage de crête $\eta_0 = 0.03$, NiN atteint $\approx 89\%$ d'exactitude de validation (perte d'entraînement $\approx 0.30$, léger sous-apprentissage en 10 époques sans surapprentissage).

<!--en:d93000b9-->
::: {.slide title="Ablation contrôlée : pooling global par moyenne sur VGG"}

<!--en:b89d56ef-->
[Ablation de la tête : VGG face à PooledVGG]{.kicker}

<!--en:4895dc28-->
::: {.slide title="Ablation contrôlée : pooling global par moyenne sur VGG (suite)"}

<!--en:b89d56ef-2-->
[Ablation de la tête : VGG face à PooledVGG]{.kicker}

<!--en:69982f19-->
Entraîner `VGG` à tête dense au taux de crête 0,03 :

<!--en:c079cd65-->
::: {.slide title="Ablation contrôlée : pooling global par moyenne sur VGG (résultat)"}

<!--en:b89d56ef-3-->
[Ablation de la tête : VGG face à PooledVGG]{.kicker}

<!--en:1953351b-->
Entraîner `PooledVGG` au même taux, puis comparer les deux exactitudes finales de validation :

<!--en:8193bca6-->
::: {.slide title="GoogLeNet : branches parallèles multi-échelles et goulots d'étranglement"}

<!--en:59573d68-->
[GoogLeNet et le bloc Inception]{.kicker}

<!--en:ef3a7052-->
Dans les images naturelles, les objets apparaissent à des échelles spatiales très variées. Plutôt que d'imposer une taille de noyau unique par couche, le *bloc Inception* de GoogLeNet exécute quatre branches parallèles et concatène leurs sorties le long de l'axe des canaux :

<!--en:9026cd16-->
- **Quatre échelles spatiales en parallèle :**
  1. conv. $1\times 1$ ($c_1$ canaux) : caractéristiques de canaux par pixel.
  2. réduction $1\times 1$ $\to$ conv. $3\times 3$ ($c_{2,1} \to c_{2,2}$ canaux).
  3. réduction $1\times 1$ $\to$ conv. $5\times 5$ ($c_{3,1} \to c_{3,2}$ canaux).
  4. max-pooling $3\times 3$ de pas 1 $\to$ conv. $1\times 1$ ($c_4$ canaux).

<!--en:87beead4-->
- **Goulots d'étranglement 1×1 de réduction de dimension :** compriment les $c_{\textrm{i}}$ canaux d'entrée dans un sous-espace intermédiaire étroit avant les coûteux filtres $3\times 3$ et $5\times 5$.

<!--en:beedde80-->
::: {.slide title="Implémenter le bloc Inception à quatre branches"}

<!--en:e93e07a5-->
[GoogLeNet : code du bloc]{.kicker}

<!--en:39cf5573-->
Un remplissage conservant la taille (« same ») maintient les quatre branches aux mêmes dimensions spatiales en vue de leur concaténation par canaux :

<!--en:2e7f69b8-->
::: {.slide title="Pourquoi les goulots 1×1 divisent par dix le coût des filtres spatiaux"}

<!--en:28a40e4d-->
[GoogLeNet : arithmétique du goulot d'étranglement]{.kicker}

<!--en:68a442e2-->
- **Branche $5 \times 5$ directe ($192 \to 32$) :** coûte $25 \cdot 192 \cdot 32 = 153{,}600$ poids ($120.4\textrm{M}$ de MAC en $28 \times 28$).

<!--en:5c6a6e7e-->
- **Avec goulot d'étranglement $1 \times 1$ ($192 \to 16 \to 32$) :** coûte $3{,}072 + 12{,}800 = 15{,}872$ poids ($12.4\textrm{M}$ de MAC), soit une **réduction d'un facteur $9.7\times$** tant en paramètres qu'en calcul.

<!--en:174728c3-->
::: {.slide title="Le plan directeur module d'entrée–corps–tête"}

<!--en:d2d1987e-->
[GoogLeNet : architecture globale]{.kicker}

<!--en:764dd9cd-->
GoogLeNet a fixé le schéma global en trois parties repris par ResNet, MobileNet, ConvNeXt et RegNet :

<!--en:4f9ebdce-->
- **Module d'entrée à sous-échantillonnage rapide :** une conv. $7\times 7$ de pas 2, un max-pooling de pas 2, une conv. $1\times 1$, une conv. $3\times 3$ et un second max-pooling de pas 2 divisent la résolution spatiale par $8\times$ tout en portant la largeur à 192 canaux.

<!--en:b3ed955f-->
- **Corps Inception en trois étapes :** empile 2, 5 et 2 blocs Inception séparés par un max-pooling de pas 2 ($192$ $\to$ $480$ $\to$ $832$ $\to$ $1024$ canaux sur 22 couches pondérées au total).

<!--en:8bdd7497-->
- **Tête à pooling global par moyenne :** moyenne les $1024$ derniers canaux en un vecteur de taille 1024 alimentant une couche linéaire $1024 \to 10$.

<!--en:3ae062cf-->
::: {.slide title="Entraîner GoogLeNet et comparer les cinq architectures"}

<!--en:343fa0a9-->
[Comparaison empirique]{.kicker}

<!--en:ca5a43d2-->
Entraîné sur Fashion-MNIST en $96\times 96$ à $\eta_0 = 0.03$, GoogLeNet égale l'exactitude de validation de 91 % d'AlexNet avec $8\times$ moins de paramètres ($6.0\text{M}$ face à $46.8\text{M}$) :

<!--en:bb820883-->
| Modèle | Entrée | Paramètres | MAC | Crête $\eta_0$ | Exact. val. |

<!--en:f35a92ba-->
| LeNet (30 ép.) | $28^2$ | 0,06M | 0,4M | 2,0 | 88–90 % |

<!--en:9ddbff60-->
| AlexNet | $224^2$ | 46,8M | 938M | 0,03 | 91 % |

<!--en:ac4046db-->
| Quarter-VGG | $224^2$ | 43,1M | 512M | 0,1 / 0,03 | 93 % / 91–92 % |

<!--en:cda69361-->
| PooledVGG | $224^2$ | 0,6M | 470M | 0,03 | 89–90 % |

<!--en:248691f0-->
| NiN | $224^2$ | 3,4M | 798M | 0,03 | 89 % |

<!--en:a66d24a1-->
| GoogLeNet | $96^2$ | 6,0M | 276M | 0,03 | 91 % |

<!--en:df4bc07a-->
::: {.slide title="Vérification des acquis : conception de blocs et arithmétique des goulots"}

<!--en:26a317d8-->
[Vérification des acquis]{.kicker}

<!--en:4b021d66-->
Vérifier la maîtrise des blocs, des goulots d'étranglement et des têtes de pooling :

<!--en:fb2aa204-->
1. **Empilement $3\times 3$ face à $7\times 7$ :** une étape opère sur $c = 256$ canaux. Combien de paramètres exige un empilement de trois convolutions $3\times 3$ par rapport à une unique convolution $7\times 7$ (en négligeant les biais), et quel champ récepteur couvrent-ils tous deux ?

<!--en:b826971a-->
2. **Goulot d'étranglement $3\times 3$ d'Inception :** dans le premier bloc Inception de GoogLeNet ($c_{\textrm{i}} = 192$), la branche 2 réduit $192 \to 96$ par une conv. $1\times 1$ avant une conv. $3\times 3$ émettant $128$ canaux. Par quel facteur cette réduction $1\times 1$ diminue-t-elle le nombre de poids de la branche par rapport à une conv. $3\times 3$ directe $192 \to 128$ ?

<!--en:557b98b6-->
**Réponses :**

<!--en:fe0bdd62-->
1. Tous deux couvrent un **champ récepteur $7\times 7$**. Trois couches $3\times 3$ emploient $3 \cdot 9 \cdot 256^2 = 1{,}769{,}472$ poids contre $49 \cdot 256^2 = 3{,}211{,}264$ pour une seule couche $7\times 7$, économisant $1.44\text{M}$ de poids ($45\%$) tout en ajoutant deux non-linéarités ReLU supplémentaires.

<!--en:51ab2409-->
2. Convolution $3\times 3$ directe : $9 \cdot 192 \cdot 128 = 221{,}184$ poids. Avec le goulot d'étranglement $1\times 1$ : $192 \cdot 96 + 9 \cdot 96 \cdot 128 = 18{,}432 + 110{,}592 = 129{,}024$ poids (une **réduction d'un facteur $1.71\times$**).

<!--en:1c83799f-->
::: {.slide title="Résumé : points clés à retenir sur VGG, NiN et GoogLeNet"}

<!--en:d018528e-->
[Résumé]{.kicker}

<!--en:6f02fc7f-->
- **VGG (blocs $3 \times 3$) :** paramètre la topologie du réseau au moyen de couples d'étapes `(num_convs, c)`.

<!--en:7ca3dde1-->
- **NiN ($1 \times 1$ + GAP) :** mélange les canaux par pixel et élimine $>90\%$ des poids en remplaçant les têtes denses par un pooling global par moyenne.

<!--en:a3997cb8-->
- **GoogLeNet (module d'entrée–corps–tête) :** branches Inception multi-échelles dotées de goulots d'étranglement $1 \times 1$ au sein de l'architecture dorsale universelle en 3 parties.
