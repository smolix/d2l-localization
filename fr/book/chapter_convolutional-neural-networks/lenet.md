<!--en:6e254baa-->
# LeNet

<!--en:629af925-->
Nous disposons désormais de toutes les briques constitutives d'un réseau de neurones convolutif : les couches convolutives (:numref:`sec_conv_layer`), le remplissage et le pas (:numref:`sec_padding`), les canaux multiples (:numref:`sec_channels`) ainsi que le pooling (:numref:`sec_pooling`). Il est temps de les assembler pour former un classifieur d'images complet et de mettre nos arguments précédents à l'épreuve : respecter la structure spatiale bidimensionnelle permet-il réellement de surpasser un MLP standard ?

<!--en:59500680-->
Notre référence est le MLP de la :numref:`sec_mlp-implementation`, qui atteint environ 87 % d'exactitude en validation sur Fashion-MNIST au bout de 30 époques. Tandis que le MLP aplatit chaque image en 784 nombres non ordonnés (:numref:`sec_why-conv`), un CNN préserve la grille de pixels et applique des noyaux locaux partagés en chaque position spatiale. Pour comparer équitablement les deux architectures, nous entraînons notre CNN avec la même perte d'entropie croisée, le même optimiseur SGD et le même budget de 30 époques. Comme un simple chiffre d'exactitude ne dit jamais tout, nous inspecterons également les filtres appris par la première couche convolutive et mènerons une expérience contrôlée sur des images aux pixels mélangés afin de vérifier d'où provient l'avantage du CNN.

<!--en:87a8f03e-->
L'architecture que nous implémentons est *LeNet*, baptisée d'après Yann LeCun, qui l'a mise au point avec ses collègues aux laboratoires AT&T Bell pour reconnaître des chiffres manuscrits :cite:`LeCun.Bottou.Bengio.ea.1998`. Elle a marqué l'aboutissement d'une décennie de recherches amorcées avec l'un des tout premiers réseaux convolutifs entraînés de bout en bout par rétropropagation :cite:`LeCun.Boser.Denker.ea.1989`. Dès 1998, LeNet-5 atteignait des taux d'erreur inférieurs à 1 % sur les chiffres manuscrits, rivalisant avec les machines à vecteurs de support qui dominaient alors l'apprentissage automatique, et certaines de ses variantes furent déployées commercialement pour lire les montants manuscrits sur les chèques bancaires et aux guichets automatiques. LeNet a fourni très tôt une démonstration convaincante qu'un réseau appris de bout en bout pouvait remplacer des pipelines de vision minutieusement conçus à la main.

<!--en:83a13027-->
## L'architecture LeNet

<!--en:3c5b9eb4-->
À haut niveau, LeNet se divise nettement en deux étages, illustrés dans la :numref:`img_lenet` : un *encodeur convolutif* composé de deux blocs convolutifs, suivi d'une *tête de classification dense* formée de trois couches entièrement connectées.

<!--en:b734da0c-->
![Flux de données dans LeNet sur une image Fashion-MNIST $28\times28$, avec les cartes de caractéristiques dessinées à l'échelle. Chaque fenêtre grisée produit l'unité foncée vers laquelle elle pointe dans la couche suivante. Les trois couches entièrement connectées possèdent 120, 84 et 10 sorties.](../img/lenet.svg)

<!--en:9c8ccaf1-->
Chaque bloc convolutif associe une couche convolutive $5\times5$ et une activation sigmoïde à une couche de pooling moyen $2\times2$ de pas 2. La première couche convolutive produit 6 canaux et la seconde en produit 16.

<!--en:e1eac88f-->
La sortie de l'encodeur a la forme canaux en premier `(batch_size, channels, height, width)`.

<!--en:faa798a0-->
La sortie de l'encodeur a la forme canaux en dernier `(batch_size, height, width, channels)`.

<!--en:2385e032-->
Pour relier l'encodeur convolutif au bloc dense, nous aplatissons les cartes de caractéristiques spatiales de chaque exemple en un vecteur unique, produisant une matrice bidimensionnelle comportant une ligne par exemple du mini-lot. Trois couches entièrement connectées projettent ensuite ce vecteur à travers 120 puis 84 unités cachées jusqu'à 10 logits de sortie, un par classe, exactement comme dans la régression softmax.

<!--en:918076a4-->
Notons qu'il s'agit ici de la version pédagogique standard de LeNet-5 plutôt que d'une réplique historique à l'identique. Elle conserve l'alternance de convolutions et de pooling du réseau de 1998 ainsi que les largeurs de ses couches (6, 16, 120 et 84), tout en simplifiant des détails historiques rarement employés aujourd'hui (tels qu'une activation $\tanh$ mise à l'échelle, des facteurs d'échelle et des biais apprenables dans le pooling, un câblage creux des canaux entre les deux convolutions et des unités de sortie à fonctions de base radiale). Un détail historique demeure toutefois visible dans notre code : le réseau LeNet-5 original prenait des entrées $32\times32$. Les chiffres de MNIST étant de taille $28\times28$, l'article de 1998 les entourait de deux pixels d'arrière-plan de chaque côté afin que les traits proches du bord d'un chiffre tombent à l'intérieur des champs récepteurs des détecteurs de caractéristiques supérieurs. Deux pixels de remplissage dans notre première couche convolutive remplissent exactement ce rôle, et la première convolution $5\times5$ produit de nouveau une sortie $28\times28$.

<!--en:0d5281e2-->
Avant de définir le réseau, nous écrivons `init_cnn` afin d'initialiser tous les poids convolutifs et linéaires selon l'initialisation uniforme de Xavier (:numref:`subsec_xavier`).

<!--en:a66f8205-->
Avec les frameworks modernes d'apprentissage profond, assembler `LeNet` ne demande qu'un seul bloc `Sequential` `self.net` enchaînant les deux étages convolution-pooling avec les trois couches entièrement connectées, en initialisant tous les biais à zéro.

<!--en:f459d050-->
## Formes des couches

<!--en:b0274796-->
Comme une seule valeur de remplissage erronée ou l'oubli d'une couche d'aplatissement décale toutes les formes tensorielles en aval, il est de bonne pratique de vérifier les formes intermédiaires avant de lancer l'entraînement. La :numref:`img_lenet_vert` schématise LeNet en notation condensée avec la forme attendue du tenseur à chaque interface. Pour vérifier que notre implémentation correspond à ce schéma, nous faisons passer un tenseur factice monocanal $28 \times 28$ à travers le modèle et affichons la forme de sortie après chaque couche. Nous encapsulons ce diagnostic sous la forme d'une méthode `layer_summary` sur `d2l.Classifier` afin de pouvoir la réutiliser pour des architectures plus profondes au chapitre suivant.

<!--en:1867a293-->
![Notation condensée de LeNet. À côté de chaque flèche figure la forme du tenseur qu'elle transporte, notée canaux@hauteur×largeur.](../img/lenet-vert.svg)

<!--en:2122c23a-->
Les formes affichées correspondent exactement à la :numref:`img_lenet_vert` et découlent de nos règles de calcul de forme de la :numref:`sec_padding`. Un noyau $5\times5$ sans remplissage réduit la hauteur et la largeur de 4 : notre première couche convolutive ajoute 2 pixels de remplissage de chaque côté pour préserver la résolution $28\times28$, tandis que la seconde n'utilise aucun remplissage et ramène $14\times14$ à $10\times10$. Chaque couche de pooling moyen $2\times2$ divise par deux les deux dimensions spatiales ($28 \to 14$ et $10 \to 5$). Parallèlement, le nombre de canaux passe de 1 à 6 puis à 16 à mesure que l'encodeur échange de la résolution spatiale contre des représentations de caractéristiques plus riches. L'aplatissement du tenseur final $16 \times 5 \times 5$ produit un vecteur de dimension 400, que le bloc dense comprime progressivement jusqu'aux 10 logits de classes.

<!--en:f6e676b8-->
## Paramètres et multiplications-additions

<!--en:713fe72e-->
La forme de sortie de chaque couche étant vérifiée, nous pouvons maintenant comptabiliser la mémoire occupée par les paramètres et le coût arithmétique. Rappelons, d'après la :numref:`subsec_multi-output-channels`, qu'une couche convolutive comportant $c_\textrm{i}$ canaux d'entrée, $c_\textrm{o}$ canaux de sortie et un noyau $k\times k$ stocke $c_\textrm{i} c_\textrm{o} k^2$ poids ainsi que $c_\textrm{o}$ biais, et réutilise chaque poids une fois par position spatiale de sortie. À l'inverse, une couche entièrement connectée n'utilise chaque poids qu'une seule fois par exemple. Le :numref:`tab_lenet_cost` détaille ces chiffres pour l'ensemble de LeNet.

<!--en:2bc4477b-->
:Paramètres et multiplications-additions par exemple des couches de LeNet. Les couches de pooling et d'activation n'ont aucun paramètre.

<!--en:ca5784dc-->
| couche | sortie | paramètres | multiplications-additions |

<!--en:bc4602f5-->
| convolution $5\times5$, 1 à 6 canaux | 6@28×28 | $150 + 6 = 156$ | $150 \times 784 = 117{,}600$ |

<!--en:6c059c52-->
| convolution $5\times5$, 6 à 16 canaux | 16@10×10 | $2{,}400 + 16 = 2{,}416$ | $2{,}400 \times 100 = 240{,}000$ |

<!--en:8d330626-->
| entièrement connectée, 400 à 120 | 120 | $48{,}000 + 120 = 48{,}120$ | $48{,}000$ |

<!--en:bcec0073-->
| entièrement connectée, 120 à 84 | 84 | $10{,}080 + 84 = 10{,}164$ | $10{,}080$ |

<!--en:26c8e770-->
| entièrement connectée, 84 à 10 | 10 | $840 + 10 = 850$ | $840$ |

<!--en:4dfec91a-->
| total | | $61{,}706$ | $416{,}520$ |

<!--en:12fbcf12-->
Ce décompte met en évidence une asymétrie frappante entre mémoire et calcul que l'on retrouve dans toute la conception des CNN. Les deux couches convolutives ne représentent que 4 % des paramètres de LeNet mais effectuent 86 % de ses multiplications-additions, car chaque poids du noyau est évalué sur toute une grille spatiale. À l'inverse, la première couche entièrement connectée concentre à elle seule 78 % des paramètres tout en ne contribuant qu'à hauteur de 12 % au calcul arithmétique. Comparé à notre précédent MLP pour Fashion-MNIST (203 530 paramètres et environ 203 000 multiplications-additions par image), LeNet utilise moins d'un tiers des paramètres tout en effectuant environ deux fois plus de calculs.

<!--en:4723154f-->
## Entraînement

<!--en:775533ff-->
Tout comme pour le MLP, nous entraînons LeNet en minimisant la perte d'entropie croisée par descente de gradient stochastique par mini-lots sur 30 époques, avec une taille du lot de 128 (la moitié des 256 du MLP). Un hyperparamètre doit cependant changer radicalement : le taux d'apprentissage. Comme la dérivée de la fonction d'activation sigmoïde ne dépasse jamais $1/4$ (:numref:`subsec_activation-functions`), les gradients rétropropagés jusqu'à la première couche convolutive sont atténués par quatre sigmoïdes successives. Au taux d'apprentissage de 0,1 du MLP, l'entraînement se traîne : l'exactitude en validation stagne au niveau du hasard pendant deux à quatre époques et n'atteint qu'environ 73 % au bout de 10 époques. Nous portons donc le taux d'apprentissage à 2,0 (un facteur vingt réglé empiriquement, qui reflète la plus faible échelle des gradients).

<!--en:ffc3de5f-->
Comme dans la :numref:`subsec_device_aware_trainer`, `d2l.Trainer` déporte automatiquement l'entraînement sur un GPU lorsqu'il y en a un de disponible.

<!--en:b2055964-->
Au bout de 30 époques, LeNet atteint environ 88 à 90 % d'exactitude en validation, surpassant les quelque 87 % du MLP bien qu'il compte moins d'un tiers de ses paramètres.

<!--en:225296ea-->
Observons également de près le début de la courbe d'entraînement. Selon la seule initialisation aléatoire, l'exactitude grimpe parfois immédiatement, tandis que lors d'autres exécutions elle stagne au niveau du hasard (10 %) avec une perte figée près de $\ln 10 \approx 2.3$ pendant quelques époques avant de décoller soudainement. Durant ce plateau initial, le réseau prédit des probabilités uniformes presque identiques pour chaque image : après la traversée de quatre couches sigmoïdes, les variations des logits dépendant de l'entrée sont initialement trop infimes pour séparer les classes. Nous quantifions cet effet d'atténuation du signal dans un exercice ci-dessous, et nous verrons ce même plateau réapparaître lors de notre expérience de mélange des pixels.

<!--en:3b95e448-->
### Les caractéristiques apprises

<!--en:8652eca9-->
Pour la régression softmax, nous pouvions visualiser directement les poids de chaque classe sous la forme d'une image gabarit $28\times28$ (:numref:`sec_softmax_scratch`), et de même chaque unité cachée d'un MLP pondérait des positions de pixels fixes (:numref:`sec_mlp-implementation`). Un noyau convolutif, en revanche, n'est lié à aucun pixel particulier : il ne s'agit que d'un patch $5\times5$ de poids difficile à interpréter isolément. Afin de comprendre ce que la première couche convolutive a découvert, nous extrayons d'abord d'un mini-lot de validation une chaussure de sport (classe 7) et une chemise (classe 6) dans un tenseur à deux images `X`.

<!--en:eebfd86c-->
Nous faisons ensuite passer `X` à travers la première couche convolutive et son activation sigmoïde pour en extraire les six cartes de caractéristiques $28 \times 28$ `maps` ainsi que les `kernels` $5 \times 5$ appris.

<!--en:2a6b26c1-->
Nous pouvons maintenant afficher les six `kernels` sur la ligne supérieure, au-dessus des `images` d'entrée et de leurs six cartes de caractéristiques `maps` après sigmoïde, en mettant chaque panneau à l'échelle indépendamment entre son minimum (noir) et son maximum (blanc).

<!--en:84a317cb-->
D'une exécution d'entraînement à l'autre, deux familles distinctes de cartes de caractéristiques émergent systématiquement. Certains canaux agissent comme des détecteurs locaux de luminosité ou d'avant-plan, reproduisant la silhouette pleine du vêtement (en clair sur fond sombre ou en négatif). Les autres canaux s'allument sélectivement le long des contours du vêtement, en particulier sur ses bords gauche ou droit. L'examen de leurs noyaux $5\times5$ révèle comment ils y parviennent : des colonnes claires associées à des colonnes sombres adjacentes, formant des cousins appris sur plusieurs lignes du noyau de contours verticaux $(1, -1)$ conçu à la main dans la :numref:`subsec_edge_detection`. Précédemment, nous avions dû fournir une carte de contours cible explicite pour que la descente de gradient apprenne un filtre de contours ; ici, à partir des seuls pixels bruts des vêtements et des étiquettes de classes, LeNet découvre de lui-même que contours et silhouettes constituent des briques utiles pour la classification visuelle. (La répartition exacte des rôles entre les six canaux varie d'une exécution à l'autre.)

<!--en:4a8cca01-->
### Pixels mélangés

<!--en:b6768043-->
Quel crédit accorder à un gain de 1 à 3 points de pourcentage par rapport au MLP ? Pris isolément, une telle marge pourrait relever du bruit : l'exactitude en validation du MLP fluctue d'environ un point d'une époque à l'autre (:numref:`sec_mlp-implementation`), et LeNet diffère aussi par sa profondeur, sa fonction d'activation et son taux d'apprentissage. Une expérience contrôlée plus rigoureuse supprime l'unique source d'information que seules les convolutions exploitent : l'adjacence spatiale. En reprenant l'expérience de pensée de l'introduction du chapitre, nous tirons une unique permutation aléatoire fixe des 784 positions de pixels et appliquons exactement ce même réordonnancement à chaque image d'entraînement et de validation.

<!--en:bfb39243-->
Nous appliquons maintenant `shuffle_pixels` avec cette permutation partagée `perm` à chaque image des jeux d'entraînement et de validation de `data_shuffled`.

<!--en:fa4a499d-->
La visualisation d'un mini-lot de validation issu de `data_shuffled` confirme que permuter les 784 coordonnées de pixels détruit tout contour reconnaissable de vêtement, ne laissant que des motifs qui ressemblent à un pur bruit visuel pour l'œil humain.

<!--en:ab4a5b04-->
Un MLP est totalement aveugle à cette permutation, et nous n'avons même pas besoin de le réentraîner pour démontrer pourquoi : permuter les coordonnées d'entrée ne fait que réordonner les lignes de sa première matrice de poids $\mathbf{W}^{(1)}$. Comme chaque poids est initialisé de façon indépendante et identiquement distribuée, l'entraînement sur pixels mélangés est statistiquement identique à l'entraînement sur les images originales et produit la même exactitude d'environ 87 %. Pour LeNet, en revanche, le mélange détruit la localité spatiale : chaque noyau $5\times5$ lit désormais 25 pixels dispersés aléatoirement à travers le vêtement initial. Réentraînons LeNet avec exactement les mêmes réglages sur le jeu de données mélangé et traçons côte à côte les deux courbes de validation.

<!--en:8e6425cd-->
Sur les pixels mélangés, LeNet perd plusieurs points de pourcentage pour redescendre autour de 85 à 86 % lors d'une exécution typique, soit au niveau du MLP ou légèrement en dessous. Une fois la structure de voisinage spatial détruite, l'avantage de LeNet disparaît, ce qui confirme que son avance sur le MLP découle directement de son biais inductif convolutif.

<!--en:313a1350-->
Remarquons que le plateau initial au niveau du hasard peut réapparaître ici aussi, de manière tout aussi imprévisible. Alors qu'il dépasse rarement quelques époques sur des images ordonnées, sur des images mélangées une initialisation défavorable peut parfois laisser le modèle bloqué près du hasard pendant une grande partie des 30 époques, dégradant encore davantage l'exactitude finale. Cette instabilité provient de l'empilement de quatre activations sigmoïdes plutôt que de l'ordre des pixels lui-même ; même lors des exécutions qui échappent immédiatement au plateau, LeNet sur pixels mélangés ne surpasse jamais le MLP.

<!--en:eab348fa-->
Relions enfin LeNet aux principes de symétrie de la :numref:`sec_why-conv`. Un classifieur d'images idéalisé posséderait des couches de caractéristiques strictement équivariantes par translation et une sortie strictement invariante par translation ; or LeNet ne réalise exactement ni l'une ni l'autre : les convolutions avec remplissage brisent l'équivariance près des bords, le pooling n'absorbe que les décalages qui restent à l'intérieur d'un même bloc de pooling (:numref:`sec_pooling`), et l'aplatissement des cartes finales $5\times5$ attribue des poids denses distincts à chaque cellule spatiale. La tolérance aux décalages de LeNet n'est donc que partielle : suffisante pour Fashion-MNIST, où chaque vêtement est soigneusement centré, mais insuffisante pour des scènes naturelles non contraintes.

<!--en:783e6248-->
Prises ensemble, nos deux expériences démontrent qu'un CNN peut égaler puis surpasser un MLP avec moins d'un tiers de ses paramètres, précisément parce que le partage des poids permet à chaque noyau d'apprendre un motif visuel local une seule fois et de le détecter n'importe où sur la grille. Sur de minuscules images $28\times28$, cette efficacité constitue un bonus appréciable ; sur les photographies mégapixels évoquées dans la :numref:`sec_why-conv`, où une seule couche dense exige un milliard de poids, ce même principe détermine si le modèle peut tout simplement être construit. Rendre les réseaux convolutifs profonds *faciles à entraîner* à grande échelle représente le prochain défi, et la convergence lente et irrégulière des quatre couches sigmoïdes de LeNet laisse déjà entrevoir pourquoi les architectures modernes ont dû évoluer bien au-delà de 1998.

<!--en:30ac03ff-->
## Résumé

<!--en:48f23353-->
LeNet associe un encodeur convolutif (qui échange progressivement de la résolution spatiale contre des représentations plus profondes en canaux) à une tête de classification entièrement connectée à trois couches. Ses couches convolutives ne renferment que 4 % des paramètres mais effectuent 86 % des multiplications-additions, tandis que la première couche dense concentre à elle seule 78 % des paramètres. Entraîné selon le même protocole SGD de 30 époques que le MLP de la :numref:`sec_mlp-implementation`, LeNet atteint environ 88 à 90 % d'exactitude en validation sur Fashion-MNIST (contre environ 87 % pour le MLP) avec moins d'un tiers des paramètres, apprenant automatiquement des filtres de silhouettes et de contours verticaux à partir des seules étiquettes de classes. Mélanger la position des pixels efface ce gain, confirmant que la localité spatiale en est bien l'origine. En parallèle, rétropropager des gradients à travers quatre couches sigmoïdes impose un taux d'apprentissage beaucoup plus élevé (2,0 au lieu de 0,1) et provoque d'imprévisibles plateaux en début d'entraînement.

<!--en:c044f774-->
Si le schéma général associant un encodeur à une tête demeure fondamental, presque chaque brique individuelle de LeNet a depuis été modernisée : les ReLU ont remplacé les sigmoïdes, le max-pooling et les convolutions à pas supérieur à un ont remplacé le pooling moyen, le pooling moyen global suivi d'une unique couche linéaire a remplacé les lourdes têtes denses, et les couches de normalisation ont stabilisé l'entraînement profond. Au chapitre suivant, à partir d'AlexNet (:numref:`sec_alexnet`), nous retraçons une à une ces avancées architecturales à mesure que les réseaux gagnent en profondeur, en largeur et en résolution.

<!--en:2294243a-->
## Exercices

<!--en:13b58d32-->
1. [code] **Composants modernes.** Réentraînez `LeNet` avec les modifications ci-dessous, en conservant les réglages d'entraînement de cette section, et comparez l'exactitude en validation de chaque variante au bout de 30 époques à celle de `LeNet`.
    1. Remplacez le pooling moyen par du max-pooling.
    1. Remplacez les activations sigmoïdes par des ReLU. Si la perte diverge ou si l'exactitude reste bloquée au niveau du hasard, abaissez le taux d'apprentissage jusqu'à ce que l'entraînement aboutisse et indiquez le taux d'apprentissage retenu.
    1. Appliquez simultanément ces deux modifications et appelez le modèle obtenu le LeNet modernisé. Laquelle des deux modifications explique l'essentiel de l'écart d'exactitude ?
    1. ● Avec les poids que possède le modèle au tout début de l'entraînement, mesurez pour `LeNet` et pour le LeNet modernisé la norme du gradient de la perte par rapport au premier noyau convolutif, ainsi que l'écart-type des logits sur un mini-lot. L'établissement de l'initialisation de Xavier dans la :numref:`subsec_xavier` suppose des entrées centrées et l'absence de non-linéarité. Utilisez la moyenne de la sortie de la sigmoïde ainsi que sa pente $\sigma'(0) = 1/4$ pour expliquer vos mesures, le taux d'apprentissage requis par `LeNet` et les premières époques passées au niveau du hasard.
   :exlabel:`ex_lenet-modern-components`

<!--en:01889a98-->
2. [code] **MNIST original.** Écrivez une classe de données `MNIST` en adaptant `d2l.FashionMNIST`, puis entraînez sur ce jeu de données à la fois `LeNet` et le MLP de la :numref:`sec_mlp-implementation`, avec les réglages respectifs utilisés pour Fashion-MNIST. :citet:`LeCun.Bottou.Bengio.ea.1998` rapportent un taux d'erreur en test inférieur à 1 % pour LeNet-5 sur MNIST.
    1. Comparez le taux d'erreur en validation de `LeNet` à cette valeur. Les deux sont mesurés sur les mêmes images : comme pour Fashion-MNIST, notre jeu de validation correspond au jeu de test officiel du jeu de données.
    1. Pour chaque jeu de données, calculez la différence et le rapport des taux d'erreur en validation des deux réseaux. La :numref:`sec_fashion_mnist` affirme que MNIST rend moins visibles les écarts entre classes de modèles. Chacune de ces deux mesures corrobore-t-elle cette affirmation ?

<!--en:acca566c-->
3. [code] **Cartes de caractéristiques plus profondes.** Le texte a représenté les cartes de caractéristiques de la première couche convolutive.
    1. Affichez les 16 cartes de caractéristiques de la seconde couche convolutive du modèle `LeNet` entraîné, après sa sigmoïde, pour des images de validation appartenant à deux classes faciles à confondre, par exemple les pulls et les manteaux. Pouvez-vous encore qualifier ce à quoi répond chaque canal ? Quels canaux diffèrent le plus entre les deux classes ?
    1. Entraînez le LeNet modernisé de l'exercice :exref:`ex_lenet-modern-components` et mesurez l'activation maximale de chacune de ses deux couches convolutives, prise après la ReLU, sur des images de validation Fashion-MNIST, sur des photographies hors distribution telles qu'un chat ou une voiture, ainsi que sur un bruit aléatoire uniforme. Convertissez chaque photographie en une image en niveaux de gris $28 \times 28$ et maintenez chaque entrée dans $[0, 1]$, la plage de valeurs des pixels de `d2l.FashionMNIST`. Les maximums obtenus pour les photographies et le bruit tombent-ils à l'intérieur ou nettement en dehors de la plage observée sur les images de validation ?

<!--en:6490782e-->
4. [code] **Vêtements décalés.** Le texte a soutenu que `LeNet` n'est que partiellement tolérant aux translations.
    1. Décalez chaque image de validation d'un, deux puis quatre pixels vers la droite, en remplissant de zéros les colonnes libérées, et mesurez l'exactitude en validation du modèle `LeNet` entraîné sur chacun de ces jeux décalés. Quels décalages le réseau tolère-t-il ? Reliez vos observations aux deux couches de pooling et à la tête dense.
    1. Expliquez pourquoi entraîner `LeNet` sur des copies translatées de ses images d'entraînement peut améliorer l'exactitude sur des images de validation décalées, bien que ses couches convolutives partagent déjà leurs poids entre toutes les positions.

    *Adapté de Michael Nielsen, [Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/chap6.html), chapitre 6.*

<!--en:f636dc67-->
5. [code] **La tête dense.** ● Le :numref:`tab_lenet_cost` montre que la première couche entièrement connectée contient 78 % des paramètres de LeNet.
    1. Remplacez l'intégralité de la tête dense, de l'aplatissement jusqu'à la couche de sortie, par un pooling moyen global suivi d'une unique couche linéaire de 16 vers 10 unités. Combien de paramètres le réseau compte-t-il désormais ? Avant l'entraînement, prédisez si l'exactitude en validation variera de plus d'un point de pourcentage par rapport à `LeNet`, puis réentraînez et comparez.
    1. Reliez plutôt directement la sortie convolutive aplatie de dimension 400 à une couche linéaire de sortie à dix classes. Combien de paramètres ce réseau possède-t-il ? Réentraînez-le et comparez l'exactitude des deux têtes réduites entre elles ainsi qu'avec votre prédiction. Qu'indique cette comparaison sur l'endroit où est employée la capacité de LeNet ?

    *Adapté de Michael Nielsen, [Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/chap6.html), chapitre 6.*

<!--en:882b13af-->
[Discussions](https://d2l.discourse.group/t/73)

<!--en:c3a0473c-->
[Discussions](https://d2l.discourse.group/t/74)

<!--en:5d436cd1-->
[Discussions](https://d2l.discourse.group/t/275)

<!--en:65c2bcd0-->
[Discussions](https://d2l.discourse.group/t/18000)

<!--en:d77a1722-->
Réseaux de neurones convolutifs (LeNet)<br>**encodeur convolutif · tête dense · répartition paramètres / FLOP · filtres appris · test des pixels mélangés**

<!--en:492c0a27-->
::: {.slide title="Confronter un CNN spatial au MLP sur entrée aplatie"}

<!--en:81cd2726-->
[Motivation et banc d'essai Fashion-MNIST]{.kicker}

<!--en:c4ed34fa-->
- **MLP du chapitre §{num:chap_perceptrons} ($784 \to 256 \to 10$) :** aplatit les images $28 \times 28$ et utilise **$203{,}530$ paramètres** pour atteindre $\approx 87\%$ d'exactitude en validation.

<!--en:b1c34e5d-->
- **CNN spatial LeNet-5 :** préserve la localité 2D et partage des noyaux $5 \times 5$ dans l'espace, atteignant **$\approx 88\text{--}90\%$** avec **$3.3\times$ moins de paramètres** ($61{,}706$).

<!--en:8759dcc1-->
- **Test contrôlé :** permutation des 784 pixels afin d'isoler le biais inductif spatial.

<!--en:e50f452a-->
::: {.slide title="L'architecture LeNet : encodeur et tête dense"}

<!--en:c5f70411-->
[Deux blocs convolutifs suivis de trois couches denses]{.kicker}

<!--en:22a096cd-->
LeNet se divise en un **encodeur convolutif** (échangeant la résolution spatiale $28 \to 14 \to 10 \to 5$ contre la profondeur en canaux $1 \to 6 \to 16$) et une **tête de classification dense** ($400 \to 120 \to 84 \to 10$) :

<!--en:bb36daae-->
- **Bloc convolutif 1 :** conv $5 \times 5$ ($1 \to 6$ canaux, $p=2, s=1$) $\to$ Sigmoïde $\to$ AvgPool $2 \times 2$ ($s=2$).

<!--en:04c80968-->
- **Bloc convolutif 2 :** conv $5 \times 5$ ($6 \to 16$ canaux, $p=0, s=1$) $\to$ Sigmoïde $\to$ AvgPool $2 \times 2$ ($s=2$).

<!--en:11db2e6e-->
- **Tête dense :** Aplatissement ($16 \times 5 \times 5 = 400$) $\to$ Dense ($120$) $\to$ Sigmoïde $\to$ Dense ($84$) $\to$ Sigmoïde $\to$ Dense ($10$).

<!--en:307e5639-->
::: {.slide title="LeNet-5 historique (1998) et version pédagogique"}

<!--en:9b1af922-->
[Pourquoi la première couche utilise un remplissage p = 2 sur des images 28×28]{.kicker}

<!--en:fcb91f01-->
- **Remplissage $p = 2$ sur Conv1 :** étend les images Fashion-MNIST $28 \times 28$ à $32 \times 32$ pour retrouver la grille d'entrée $32 \times 32$ de l'article de 1998.

<!--en:7781f7c1-->
- **Primitives simplifiées :** utilise la sigmoïde standard $\sigma(x)$, un AvgPool $2 \times 2$ sans paramètres, un câblage complet $6 \to 16$ dans Conv2 et une sortie linéaire avec entropie croisée softmax au lieu d'unités RBF euclidiennes.

<!--en:bacd5e5b-->
::: {.slide title="Implémenter LeNet comme module séquentiel"}

<!--en:e3a9c3b8-->
[Initialisation uniforme de Xavier des poids et pile séquentielle de couches]{.kicker}

<!--en:e20fcc30-->
Initialisation uniforme de Xavier de tous les poids et empilement de l'encodeur et de la tête dense dans un unique bloc `Sequential` :

<!--en:b6da03f3-->
::: {.slide title="Suivre les formes des tenseurs à travers LeNet" layout="tall-output"}

<!--en:4f849f5f-->
[Réduction spatiale et expansion des canaux, couche par couche]{.kicker}

<!--en:dc839126-->
::: {.slide title="Où résident les paramètres et où s'effectuent les FLOP"}

<!--en:6b0789e3-->
[L'asymétrie fondamentale mémoire-calcul des CNN]{.kicker}

<!--en:6fe2c2f9-->
- **Convolutions ($4.2\%$ des paramètres, $85.9\%$ des MAC) :** Conv1 ($156$ paramètres) et Conv2 ($2{,}416$ paramètres) réutilisent chaque poids sur $784$ et $100$ positions spatiales ($357{,}600$ MAC).

<!--en:b2f786a6-->
- **Tête dense ($95.8\%$ des paramètres, $14.1\%$ des MAC) :** `Dense1` ($400 \to 120$) concentre **$78\%$ de tous les poids** ($48{,}120$), mais ne s'exécute qu'une fois par image.

<!--en:0cef38df-->
::: {.slide title="Écueil : quatre sigmoïdes et disparition du gradient"}

<!--en:4f83174a-->
[Pourquoi LeNet exige un taux d'apprentissage de 2,0 au lieu de 0,1 pour le MLP]{.kicker}

<!--en:e11c7a95-->
- **Plafond de la dérivée $\sigma'(x) \le \tfrac{1}{4}$ :** le gradient arrivant à Conv1 subit quatre facteurs $\sigma'$, dont le produit vaut au plus $(1/4)^4 = 1/256$.

<!--en:2080985e-->
- **Plateau initial à $\ln 10 \approx 2.30$ :** les sigmoïdes se concentrent près de $0.5$, écrasant la variance des logits en début d'entraînement.

<!--en:3ff26384-->
- **Compensation :** LeNet classique nécessite $\eta = 2.0$ ($20\times$ plus élevé que $\eta = 0.1$ pour le MLP à ReLU).

<!--en:0a3764ba-->
::: {.slide title="Entraîner LeNet sur Fashion-MNIST"}

<!--en:07c0ec53-->
[30 époques de SGD par mini-lots (taille du lot 128, taux d'apprentissage = 2,0)]{.kicker}

<!--en:7679eaff-->
- **Trajectoire :** après un plateau dépendant de l'initialisation à $\mathcal{L} \approx 2.30$ (de zéro à quelques époques), l'exactitude en validation atteint **$\approx 88\text{--}90\%$** ($3.3\times$ moins de paramètres que le MLP).

<!--en:57cf3c2b-->
::: {.slide title="Extraire les noyaux et cartes de caractéristiques de la première couche"}

<!--en:b780b779-->
[Sonder Conv1 sur une chaussure de sport et une chemise de validation]{.kicker}

<!--en:dbb9208b-->
Contrairement aux gabarits globaux $28 \times 28$ d'une couche dense, Conv1 apprend six noyaux locaux $5 \times 5$. Pour observer ce que chaque canal détecte, on extrait les $6$ noyaux $5 \times 5$ appris ainsi que leurs cartes de caractéristiques $28 \times 28$ après sigmoïde sur une chaussure de sport et une chemise :

<!--en:056731f1-->
::: {.slide title="Visualiser les filtres de contours et de silhouettes appris par LeNet"}

<!--en:22ed13d5-->
[Émergence de détecteurs de contours orientés à partir des seules étiquettes de classes]{.kicker}

<!--en:443367df-->
::: {.slide title="Expérience contrôlée : le test des pixels mélangés"}

<!--en:942bfcb7-->
[Détruire l'adjacence spatiale par une permutation aléatoire fixe]{.kicker}

<!--en:b2578795-->
- **Invariance du MLP :** $(\mathbf{X}\mathbf{P})\mathbf{W}^{(1)} = \mathbf{X}(\mathbf{P}\mathbf{W}^{(1)})$ ne fait que permuter des lignes initiales i.i.d. ($\approx 87\%$).

<!--en:710cd6d1-->
- **Localité du CNN brisée :** chaque fenêtre $5 \times 5$ lit 25 pixels dispersés.

<!--en:4b2870ea-->
::: {.slide title="Visualiser des vêtements Fashion-MNIST aux pixels mélangés"}

<!--en:8561407b-->
[Même contenu informationnel, aucune géométrie locale]{.kicker}

<!--en:e6fdf370-->
Chaque image permutée conserve exactement les mêmes 784 intensités de pixels dans un ordre de coordonnées cohérent, mais ressemble à un pur bruit blanc pour la vision humaine :

<!--en:39c8f583-->
::: {.slide title="Pixels ordonnés face aux pixels mélangés : l'a priori spatial"}

<!--en:a08e4c47-->
[Réentraîner LeNet sur Fashion-MNIST mélangé]{.kicker}

<!--en:8a230a85-->
::: {.slide title="Pixels ordonnés face aux pixels mélangés : l'a priori spatial (suite)"}

<!--en:a08e4c47-2-->
[Réentraîner LeNet sur Fashion-MNIST mélangé]{.kicker}

<!--en:2338f6dd-->
- **Biais inductif isolé :** détruire la localité spatiale 2D fait chuter LeNet de $3\text{--}4$ points ($\approx 85\text{--}86\%$), effaçant son gain par rapport au MLP.

<!--en:e114d365-->
::: {.slide title="Pourquoi LeNet n'est pas strictement invariant par translation"}

<!--en:7de759d8-->
[Effets de bord, blocs de pooling local et tête dense aplatie]{.kicker}

<!--en:66464491-->
- **1. Bords avec remplissage :** un décalage près du cadre modifie le nombre de zéros dans Conv1 ($p=2$).

<!--en:98278698-->
- **2. Blocs de pooling local :** AvgPool $2 \times 2$ saute dès qu'un pic franchit la frontière d'un bloc.

<!--en:8b5d249d-->
- **3. Tête dense aplatie ($400 \to 120$) :** attribue des poids distincts à chacune des cellules spatiales $5 \times 5$.

<!--en:a07c408a-->
::: {.slide title="Trente ans d'évolution : de LeNet aux CNN modernes"}

<!--en:68b00a4d-->
[Même schéma encodeur et tête, composants modernisés]{.kicker}

<!--en:749d9fe0-->
- **Propagation du signal :** les CNN modernes remplacent Sigmoïde + Xavier par **ReLU/GELU + init de He + BatchNorm/LayerNorm + connexions résiduelles**, éliminant l'atténuation du gradient en $(1/4)^L$.

<!--en:f466586f-->
- **Sous-échantillonnage et tête :** des convolutions de pas 2 et le **pooling moyen global** remplacent le pooling moyen et la tête dense à 3 couches.

<!--en:65ec60bc-->
::: {.slide title="Vérification des acquis : architecture et coût de LeNet"}

<!--en:26a317d8-->
[Vérification des acquis]{.kicker}

<!--en:99d3198b-->
- **1. Tête à pooling moyen global :** remplacer `Flatten + 3 Dense` ($59{,}134$ paramètres) par un GAP ($16 \times 5 \times 5 \to 16$) suivi d'une couche linéaire $16 \to 10$ ($170$ paramètres) réduit le total des paramètres de LeNet d'un facteur $22.5\times$ ($61{,}706 \to 2{,}742$).

<!--en:16a674c6-->
- **2. Taux d'apprentissage plus bas avec ReLU :** ReLU possède une pente unitaire ($\sigma' = 1$ pour $x>0$), ce qui supprime les quatre facteurs $\sigma' \le \tfrac{1}{4}$, de sorte que $\eta = 2.0$ diverge.

<!--en:de9914b4-->
::: {.slide title="Résumé et points clés : MLP face à LeNet"}

<!--en:c686688d-->
[Synthèse de la section et du chapitre]{.kicker}

<!--en:f04be9cc-->
| Mesure ou composant | MLP du chapitre §{num:chap_perceptrons} ($784 \to 256 \to 10$) | LeNet classique (schéma de 1998) | CNN modernes (aperçu du chapitre §{num:chap_modern_cnn}) |

<!--en:57607b42-->
| **Paramètres** | $203{,}530$ ($98.6\%$ dans la couche 1) | **$61{,}706$** ($4.2\%$ conv, $95.8\%$ dense) | Goulots d'étranglement + tête de pooling moyen global |

<!--en:9bb9d68b-->
| **Multiplications-additions / image** | $\approx 203{,}000$ | **$416{,}520$** ($85.9\%$ dans les couches conv) | Dominées par les couches convolutives spatiales |

<!--en:ba7a8c1b-->
| **Activation et taux d'apprentissage** | ReLU, $\eta = 0.1$ | Sigmoïde ($\sigma' \le 1/4$), $\eta = 2.0$ | ReLU / GELU + BatchNorm / LayerNorm |

<!--en:408688a4-->
| **Sous-échantillonnage et tête** | Aucun (aplatit l'entrée dès le départ) | AvgPool $2 \times 2$ + tête dense à 3 couches | Conv à pas > 1 / MaxPool + pooling moyen global |

<!--en:dd2223d0-->
| **Fashion-MNIST (ordonné)** | $\approx 87\%$ | **$\approx 88\text{--}90\%$** ($3.3\times$ moins de paramètres) | $> 92\%$ avec des étages résiduels plus profonds |

<!--en:10033a07-->
| **Fashion-MNIST (mélangé)** | $\approx 87\%$ (invariant par permutation) | **$\approx 85\text{--}86\%$** (localité détruite) | Chute nettement sans grille spatiale |
