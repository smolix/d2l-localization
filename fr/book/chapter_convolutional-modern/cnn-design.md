<!--en:dd7e5485-->
# Espaces de conception de réseaux convolutifs

<!--en:85727b90-->
La plupart des réseaux construits jusqu'ici dans ce chapitre ont été conçus à la main, en fixant un petit jeu d'hyperparamètres structurels à chaque étape : combien de blocs empiler, combien de canaux chaque étape émet et quelle topologie de bloc retenir. D'où viennent ces nombres, et obéissent-ils à des principes généraux ? Un regard rétrospectif sur nos modèles n'apporte étonnamment guère d'indications : ResNet-18 emploie $(2, 2, 2, 2)$ blocs par étape, ResNet-50 utilise $(3, 4, 6, 3)$ et ConvNeXt-T adopte $(3, 3, 9, 3)$, emprunté à Swin et validé une seule fois. Pis encore, ces paramètres interagissent étroitement : à budget de calcul fixé, approfondir une étape oblige à la rétrécir, tandis que les convolutions groupées libèrent du calcul au profit de canaux plus larges. Une recherche exhaustive est hors de question : avec quatre nombres par étape sur quatre étapes, même deux choix possibles par nombre engendrent $2^{16} = 65{,}536$ réseaux distincts nécessitant chacun son propre entraînement. Et même si la force brute dénichait un réseau gagnant, une estimation ponctuelle isolée ne saurait révéler *quels* choix de conception ont compté ni comment les adapter à un nouveau budget de calcul ou à un nouveau bloc élémentaire.

<!--en:b7db15b5-->
La *recherche d'architecture neuronale* (neural architecture search, NAS) :cite:`zoph2016neural,liu2018darts`, dont est issu EfficientNet (:numref:`sec_efficient_cnns`), automatise la sélection d'un modèle individuel mais renvoie, tout comme l'ingénierie manuelle, une solution ponctuelle plutôt que des règles scientifiques réutilisables. :citet:`Radosavovic.Kosaraju.Girshick.ea.2020` ont emprunté une voie fondamentalement différente : comparer des *espaces de conception* (design spaces) entiers, c'est-à-dire des populations de réseaux engendrées par un gabarit commun et un petit ensemble de contraintes. En tirant aléatoirement des réseaux dans un espace de conception, en les entraînant brièvement puis en vérifiant si une contrainte proposée améliore la *distribution d'erreur* de toute la population, ils ont dégagé des règles de conception simples et généralisables qui définissent la famille *RegNet*. Ci-dessous, nous implémentons leur gabarit AnyNet, parcourons leurs résultats de population sur ImageNet (500 modèles par espace), testons nous-mêmes leur règle la plus forte sur deux petites populations entraînées sur Fashion-MNIST, puis confrontons directement un RegNet compact à ResNet-18.

<!--en:651c2162-->
## L'espace de conception AnyNet

<!--en:674b68e4-->
Tout au long de ce chapitre, les réseaux convolutifs modernes ont convergé vers le schéma tripartite module d'entrée–corps–tête introduit à la :numref:`sec_googlenet`. Le *module d'entrée* traite les pixels bruts par une ou quelques convolutions et sous-échantillonne généralement d'emblée ; le *corps* réalise l'essentiel des calculs à travers une suite d'*étapes*, chacune répétant un *bloc* uniforme à résolution fixe tout en divisant par deux les dimensions spatiales et en élargissant les canaux à chaque frontière d'étape ; enfin, la *tête* projette le dernier tenseur de caractéristiques sur les logits de classes au moyen d'un pooling global par moyenne suivi d'une couche linéaire. Les quatre étapes de ResNet émettent des caractéristiques à $1/4$, $1/8$, $1/16$ et $1/32$ de la résolution d'entrée : une pyramide multi-échelle qui a perduré jusqu'à ConvNeXt en grande partie parce que les têtes aval de détection d'objets et de segmentation exploitent simultanément ces quatre échelles (:numref:`sec_multiscale-object-detection`).

<!--en:15d398df-->
### Paramètres d'étapes des réseaux conçus à la main

<!--en:2705380d-->
Le :numref:`tab_hand_designed_stages` compare côte à côte quatre architectures marquantes de ce chapitre. Remarquons que, si le nombre de canaux double régulièrement d'une étape à la suivante sur chaque ligne, les profondeurs des étapes ne suivent aucune règle évidente.

<!--en:de7f42b3-->
:Profondeurs et largeurs des étapes de quatre réseaux conçus à la main (versions ImageNet).

<!--en:f6b660ee-->
| Réseau | Blocs par étape | Canaux de sortie par étape | Bloc |

<!--en:b851f020-->
| ResNet-18 (:numref:`sec_resnet`) | 2, 2, 2, 2 | 64, 128, 256, 512 | deux convolutions $3 \times 3$ |

<!--en:17d80dc6-->
| ResNet-50 :cite:`He.Zhang.Ren.ea.2016` | 3, 4, 6, 3 | 256, 512, 1024, 2048 | goulot d'étranglement $1 \times 1$, $3 \times 3$, $1 \times 1$ |

<!--en:2c183258-->
| ResNeXt-50 (:numref:`subsec_resnext`) | 3, 4, 6, 3 | 256, 512, 1024, 2048 | goulot d'étranglement à 32 groupes |

<!--en:d4ff45dc-->
| ConvNeXt-T (:numref:`sec_convnext`) | 3, 3, 9, 3 | 96, 192, 384, 768 | convolution par canal $7 \times 7$, goulot d'étranglement inversé |

<!--en:147fcec6-->
L'espace de conception *AnyNet* proposé par :citet:`Radosavovic.Kosaraju.Girshick.ea.2020` fige cette organisation globale tout en laissant libres les hyperparamètres de chaque étape (:numref:`fig_anynet_full`). Son module d'entrée est une unique convolution $3 \times 3$ de pas 2 émettant $c_0 = 32$ canaux, suivie d'une normalisation par lots et d'une activation ReLU (lisant des images RVB sur ImageNet et un seul canal en niveaux de gris sur Fashion-MNIST). Son corps comprend quatre étapes, où l'étape $i$ empile $d_i$ blocs ResNeXt (:numref:`fig_resnext_block`) : une convolution $1 \times 1$ projette $c_i$ canaux sur $c_i / b_i$, une convolution groupée $3 \times 3$ traite des groupes de $g_i$ canaux, et une seconde convolution $1 \times 1$ rétablit $c_i$ canaux, avec une normalisation par lots après chaque convolution et un raccourci résiduel. (Attention à la notation de l'article : $b_i$ désigne le *rapport de goulot d'étranglement*, de sorte que la largeur du goulot notée $b$ à la :numref:`subsec_resnext` vaut ici $c_i / b_i$.) Le premier bloc de chaque étape divise par deux la résolution spatiale avec un pas de 2 et projette le raccourci par une convolution $1 \times 1$ de pas 2. Un pooling global par moyenne et un classifieur linéaire forment la tête.

<!--en:de87ac6d-->
![L'espace de conception AnyNet : un module d'entrée, un corps de quatre étapes et une tête. L'étape $\mathit{i}$ répète $\mathit{d_i}$ fois un bloc ResNeXt ; le premier bloc de chaque étape divise la résolution par deux. Les annotations indiquent le nombre de canaux et la résolution après chaque partie pour une entrée $\mathit{r} \times \mathit{r}$ ; la tête émet $\mathit{n}$ scores de classes. Les paramètres libres par étape sont la profondeur $\mathit{d_i}$, la largeur $\mathit{c_i}$, la largeur de groupe $\mathit{g_i}$ et le rapport de goulot d'étranglement $\mathit{b_i}$.](../img/arch-anynet.svg)

<!--en:543f804e-->
Chaque étape expose donc quatre degrés de liberté : la profondeur $d_i$, la largeur de sortie $c_i$, le rapport de goulot d'étranglement $b_i \geq 1$ et la *largeur de groupe* $g_i$ (le nombre de canaux par groupe ; à ne pas confondre avec le *nombre de groupes* $g$ de la :numref:`subsec_resnext`, qui reste la signification de l'argument `groups` dans `d2l.ResNeXtBlock`). Sur l'ensemble des quatre étapes, ces 16 nombres libres (en tirant des profondeurs jusqu'à 16, des largeurs jusqu'à 1024 par pas de 8, des rapports de goulot dans $\{1, 2, 4\}$ et des largeurs de groupe en puissances de deux jusqu'à 32) couvrent environ $(16 \cdot 128 \cdot 3 \cdot 6)^4 \approx 2 \times 10^{18}$ architectures candidates : impossibles à énumérer, mais immédiates à échantillonner aléatoirement. Sur des entrées ImageNet $224 \times 224$, le module d'entrée et les quatre étapes effectuent cinq divisions spatiales par deux, pour aboutir à $224 / 2^5 = 7 \times 7$.

<!--en:8c3a694a-->
### Implémentation d'AnyNet

<!--en:257d0a51-->
Pour explorer cet espace en code, nous construisons un constructeur général `AnyNet` piloté par des n-uplets d'étapes, en commençant par son module d'entrée à trois couches.

<!--en:0bd64da6-->
Chaque étape empile `depth` instances de `d2l.ResNeXtBlock` (:numref:`subsec_resnext`) paramétrées par la largeur de sortie $c_i$, le nombre de groupes et `bot_mul` $= 1/b_i$ (de sorte que la largeur de groupe vaut $(c_i/b_i)/\text{groups}$), un pas de 2 n'étant appliqué qu'au premier bloc.

<!--en:f1c5f25e-->
L'assemblage du module d'entrée, d'une étape par entrée `(depth, num_channels, groups, bot_mul)` de `arch` et de la tête à pooling global complète `AnyNet`. Comme à la :numref:`sec_resnet`, tous les poids convolutifs et linéaires utilisent l'initialisation de He (:numref:`subsec_he_init`), et les convolutions omettent leurs biais avant la normalisation par lots.

<!--en:8b298540-->
Comme chaque modèle tiré dans un espace de conception doit être évalué selon exactement le même protocole d'entraînement, nous rattachons directement l'optimiseur à `AnyNet`, conformément au protocole utilisé par :citet:`Radosavovic.Kosaraju.Girshick.ea.2020` (et à la recette A de la :numref:`sec_training_recipes`) : SGD avec un momentum de 0,9 (:numref:`sec_efficient_cnns`, :numref:`chap_optimization`), décroissance des poids couplée (:numref:`sec_weight_decay`) et notre calendrier `d2l.cosine_warmup` commun au chapitre (:numref:`sec_alexnet`, avec échauffement sur les 10 premiers % de `num_steps` jusqu'à `lr` puis décroissance en demi-cosinus jusqu'à zéro). Tandis que l'article fixe la décroissance des poids à $5 \times 10^{-5}$ pour 100 époques sur ImageNet, nous retenons $10^{-3}$ pour nos entraînements plus courts sur Fashion-MNIST, valeur optimale pour `RegNetX32` (:numref:`subsec_regnet`) et tout aussi performante pour `ResNet18`.

<!--en:6d5b44d4-->
L'argument `weight_decay` d'un optimiseur Keras réduit directement les poids, en dehors du tampon de momentum. `CoupledSGD`, comme à la :numref:`sec_training_recipes`, ajoute au contraire la décroissance au gradient.

<!--en:b1969d0f-->
## Comparer des espaces de conception

<!--en:14c71ec1-->
Comment comparer deux vastes espaces de conception sans jamais chercher la meilleure architecture individuelle de chacun d'eux ? :citet:`radosavovic2019network` s'appuient sur quatre hypothèses de travail afin qu'un échantillon de taille modeste, composé de modèles entraînés brièvement, représente fidèlement tout un espace :

<!--en:be3dded9-->
1. **Les bons principes abondent.** De nombreux réseaux respectant de bonnes règles de conception obtiennent de bons résultats (la botte de foin contient beaucoup de bonnes aiguilles), de sorte qu'il est pertinent d'optimiser une *distribution* d'architectures.

<!--en:a3a3da84-->
1. **Le classement à court terme se conserve.** L'exactitude de validation après un entraînement court est fortement corrélée à l'exactitude finale à convergence (ce qui autorise des exécutions de 10 époques sur ImageNet dans l'article et de 1 époque sur Fashion-MNIST ci-dessous).

<!--en:d4635cf1-->
1. **Les conclusions à petite échelle s'extrapolent.** Les règles découvertes à faible budget de calcul demeurent valables lorsqu'on passe à de grands modèles (ce qui est vérifié à grande échelle en fin d'étude).

<!--en:fe4e9df4-->
1. **Les facteurs de conception se découplent approximativement.** Les contraintes structurelles individuelles peuvent être évaluées séquentiellement sans fortes interactions cachées.

<!--en:545673bb-->
Aucune de ces quatre hypothèses n'est garantie a priori (la deuxième et la troisième sont particulièrement fortes), et les exercices en fin de section les testent directement à petite échelle.

<!--en:76c030ba-->
En admettant ces hypothèses, nous tirons au hasard $n$ réseaux dans un espace, entraînons brièvement chacun d'eux et relevons leurs erreurs de validation $e_1, \ldots, e_n$. La *fonction de répartition empirique* (empirical cumulative distribution function, CDF) donne, pour tout seuil d'erreur $e$, la proportion de modèles échantillonnés dont l'erreur est au plus $e$ :

<!--en:ddfa313d-->
Plus une courbe de répartition s'élève haut et vers la gauche, plus l'espace est riche en réseaux précis. Lorsque la fonction de répartition d'un espace se situe uniformément au-dessus de celle d'un autre, un modèle tiré au hasard dans le premier espace bat n'importe quel seuil d'erreur avec une probabilité plus élevée, même si le meilleur modèle individuel des deux espaces devait coïncider.

<!--en:1d6667d3-->
Sous cet angle, :citet:`Radosavovic.Kosaraju.Girshick.ea.2020` ont tiré 500 réseaux par espace autour de 400 millions de multiplications-additions (400 MFLOP), entraîné chacun pendant 10 époques sur ImageNet et tracé les fonctions de répartition obtenues à la :numref:`fig_regnet-fig`, en resserrant l'espace non contraint AnyNetX$_A$ une règle après l'autre. Partager un même rapport de goulot d'étranglement $b$ sur les quatre étapes (AnyNetX$_B$), puis partager une même largeur de groupe $g$ (AnyNetX$_C$), laisse la distribution d'erreur intacte (erreur moyenne d'environ 49 %), ce qui constitue déjà un gain majeur en éliminant 6 des 16 hyperparamètres libres sans perte d'exactitude. L'avancée décisive provient de la contrainte sur les *largeurs des étapes* : imposer des largeurs croissantes au sens large ($c_{i+1} \geq c_i$) abaisse l'erreur moyenne de la population de six points complets jusqu'à environ 43 %, tandis que des largeurs constantes ou décroissantes la dégradent à 56 % et 63 %. Imposer des profondeurs croissantes au sens large ($d_{i+1} \geq d_i$) fait encore gagner un demi-point, alors que des profondeurs constantes ou décroissantes restent en retrait.

<!--en:f3c273f3-->
![Fonctions de répartition empiriques d'erreur des espaces de conception, reproduites d'après :citet:`Radosavovic.Kosaraju.Girshick.ea.2020` : 500 réseaux tirés dans chaque espace, entraînés chacun pendant 10 époques sur ImageNet à environ 400 millions de multiplications-additions. Les légendes indiquent l'erreur top-1 minimale et moyenne en pourcentage ; $w_i$ est la notation de l'article pour la largeur $c_i$. En haut : un rapport de goulot d'étranglement unique pour toutes les étapes (AnyNetX$_B$) face à l'absence de contrainte (AnyNetX$_A$), puis une largeur de groupe unique également (AnyNetX$_C$). En bas : des largeurs croissantes, constantes ou décroissantes d'une étape à l'autre ; puis des profondeurs variant de même au sein de l'espace à largeurs croissantes (AnyNetX$_D$).](../img/regnet-fig.png)

<!--en:01ed24d5-->
Comme les règles empiriques dépendent du jeu de données, du budget de calcul et du type de bloc, il est instructif d'appliquer exactement cette même méthodologie de population à Fashion-MNIST pour la règle la plus marquée : largeurs croissantes contre largeurs décroissantes. Nous définissons deux espaces à deux étapes dotés d'un module d'entrée à 32 canaux et de blocs ResNeXt ($b = 1$, largeur de groupe 16), en tirant des profondeurs d'étapes $d_i \in \{1, \ldots, 8\}$ et des largeurs $c_i \in \{16, 32, \ldots, 256\}$ soumises à $c_1 < c_2$ dans le premier espace et à $c_1 > c_2$ dans le second. Exactement comme dans l'article, nous alignons les budgets de calcul en totalisant les multiplications-additions sur le module d'entrée, chaque bloc et tous les raccourcis de projection (:numref:`sec_alexnet`).

<!--en:a3bf3cf4-->
Pour tirer un modèle candidat, nous échantillonnons deux profondeurs et deux largeurs distinctes, trions les largeurs selon la contrainte de l'espace considéré et n'acceptons le tirage que si son nombre de multiplications-additions s'écarte de moins de 20 % de notre budget de 112M par image $96 \times 96$ (identique à celui du modèle `RegNetX32` entraîné à la :numref:`subsec_regnet`).

<!--en:150c4d5a-->
À budget de calcul égal, les modèles à largeurs décroissantes dépensent leurs canaux sur les premières cartes à haute résolution avant de se rétrécir vers le sommet. Nous entraînons ci-dessous chaque architecture échantillonnée pendant une époque (un dixième de nos exécutions complètes de la :numref:`subsec_regnet`) à l'aide de l'optimiseur de `AnyNet` et relevons son erreur de validation.

<!--en:090eb88b-->
Nous tirons et entraînons 12 modèles par espace (soit 24 exécutions d'une époque au total).

<!--en:0a3a9764-->
Le tracé de la fonction de répartition empirique :eqref:`eq_edf` produit une fonction en escalier présentant un saut de $1/n$ à chaque erreur de validation triée.

<!--en:bab61b88-->
Ici, les deux fonctions de répartition se chevauchent largement : sur des tirages répétés, les erreurs moyennes oscillent autour de 12 % et diffèrent de moins d'un point de pourcentage (penchant le plus souvent légèrement en faveur des largeurs croissantes), tandis que les meilleurs modèles des deux espaces se situent autour de 11 %. Une contrainte qui valait vingt points complets d'erreur moyenne sur ImageNet se réduit à moins d'un point sur Fashion-MNIST, un écart trop ténu pour que 12 échantillons par espace suffisent à les séparer nettement. Ce constat aussi modérateur qu'éclairant s'explique aisément : sur un jeu de données simple à dix classes où presque n'importe quel réseau convolutif raisonnable atteint environ 88 % en une seule époque, les contraintes architecturales ont peu de marge pour départager des populations. Les règles de conception ne sont jamais des lois universelles ; leur ampleur dépend directement de la complexité de la tâche sur laquelle elles ont été mises en évidence.

<!--en:e3803591-->
## RegNet

<!--en:0fc767f0-->
### Principes de conception

<!--en:c3b3c8cc-->
La réunion des contraintes retenues sur ImageNet définit l'espace de conception compact AnyNetX$_E$ :

<!--en:079fb53d-->
* un unique rapport de goulot d'étranglement $b$ partagé par toutes les étapes ;

<!--en:186bb35a-->
* une unique largeur de groupe $g$ partagée par toutes les étapes ;

<!--en:bf4495e3-->
* des largeurs d'étapes croissantes au sens large, $c_{i} \leq c_{i+1}$ ;

<!--en:948823d2-->
* des profondeurs d'étapes croissantes au sens large, $d_{i} \leq d_{i+1}$.

<!--en:7612532d-->
L'examen des meilleurs réseaux au sein de AnyNetX$_E$ fait apparaître une régularité supplémentaire remarquable. En indexant séquentiellement les blocs par $j = 0, 1, \ldots$ de bas en haut, les largeurs optimales des blocs suivent une simple rampe linéaire,

<!--en:76ca4139-->
paramétrée par une largeur initiale $u_0$ et une pente $a > 0$. Comme tous les blocs d'une même étape partagent la même largeur, RegNet quantifie chaque $u_j$ sur une grille géométrique, à l'image du doublement des largeurs des réseaux conçus à la main dans le :numref:`tab_hand_designed_stages`, en regroupant dans une même étape les blocs consécutifs rabattus sur un même palier quantifié afin de former un escalier régulier. La :numref:`fig_regnet_staircase` représente l'escalier d'un RegNet, et l'exercice :exref:`ex_cnn-design-quantized-widths` vous invite à en calculer un autre. De façon surprenante, les auteurs ont également constaté que $b = 1$ (aucune compression interne par goulot d'étranglement) surpasse systématiquement les goulots d'étranglement $b = 4$ de ResNet-50 et ResNeXt-50. L'association de largeurs linéaires quantifiées et de $b = 1$ définit la famille *RegNetX*, ramenant 16 paramètres d'étapes arbitraires à quelques paramètres interprétables par budget de calcul.

<!--en:622424c3-->
![Largeurs linéaires quantifiées pour RegNetX-200MF, un réseau de 13 blocs. La largeur de chaque bloc le long de la rampe linéaire $u_j = u_0 + a j$ (points) est rabattue sur le niveau le plus proche de la grille géométrique $u_0, u_0 m, u_0 m^2, \ldots$ (lignes pointillées), et les blocs consécutifs partageant un même niveau forment une étape. Avec $u_0 = 24$, $a = 36.44$ et $m = 2.49$, on obtient quatre étapes de profondeurs 1, 1, 4 et 7, dont les largeurs valent 24, 56, 152 et 368 canaux après arrondi au multiple de 8.](../img/arch-regnet-staircase.svg)

<!--en:cd355eb5-->
### RegNetX32 sur Fashion-MNIST

<!--en:b4a7cf95-->
Construisons maintenant un réseau compact de type RegNet respectant ces règles et comparons-le directement à ResNet-18. Comme les images Fashion-MNIST suréchantillonnées en $96 \times 96$ proviennent de vignettes $28 \times 28$, l'emploi de quatre étapes (cinq divisions par deux) réduirait les dernières étapes à de minuscules grilles $6 \times 6$ et $3 \times 3$ ; nous utilisons donc deux étapes opérant en $24 \times 24$ et $12 \times 12$ (l'exercice :exref:`ex_cnn-design-four-stages` teste quatre étapes). Derrière un module d'entrée à 32 canaux, nous choisissons des profondeurs et des largeurs croissantes (étape 1 avec $d_1 = 4$, $c_1 = 64$ et étape 2 avec $d_2 = 6$, $c_2 = 160$) associées à $b = 1$ et à une largeur de groupe partagée $g = 16$ (soit $64/16 = 4$ et $160/16 = 10$ groupes). Une convolution d'entrée, dix blocs à trois couches et un classifieur linéaire totalisent 32 couches, ce qui donne `RegNetX32`.

<!--en:86f84044-->
L'inspection de `layer_summary` confirme que la résolution spatiale diminue régulièrement selon $96 \to 48 \to 24 \to 12$ à mesure que le nombre de canaux augmente.

<!--en:3e8d7f3c-->
En dénombrant les opérations arithmétiques comme à la :numref:`sec_alexnet`, `RegNetX32` exécute 112 millions de multiplications-additions par image $96 \times 96$, soit près de trois fois moins que les 319 millions de ResNet-18.

<!--en:5c0758b0-->
Entraînons `RegNetX32` sur Fashion-MNIST en $96 \times 96$ pendant 10 époques avec une taille du lot de 128 à l'aide de l'optimiseur SGD avec momentum de `AnyNet` au taux de crête de 0,1 (avec une époque d'échauffement).

<!--en:8a4c475c-->
Une fois l'entraînement de 10 époques terminé, nous appelons `d2l.num_params(model)` pour afficher le nombre total de paramètres de `RegNetX32` à côté de son exactitude finale de validation `trainer.history["val_acc"][-1]`.

<!--en:0be8cdc7-->
Pour maintenir une comparaison rigoureusement contrôlée, nous entraînons ResNet-18 avec exactement le même optimiseur `AnyNet`. Comme ResNet-18 partage la même organisation en module d'entrée–corps–tête, il nous suffit de créer une sous-classe de `AnyNet` et de redéfinir `stem` et `stage` à l'aide de `d2l.Residual` (:numref:`sec_resnet`), en passant `(depth, width, stride)` pour chaque étape.

<!--en:a941e187-->
Entraînons maintenant `ResNet18` sur exactement les mêmes données pendant 10 époques.

<!--en:85bd46bd-->
Comme précédemment, nous affichons `d2l.num_params(model)` et l'exactitude finale de validation `trainer.history["val_acc"][-1]` afin de comparer directement `ResNet18` à `RegNetX32`.

<!--en:f652903e-->
Les deux architectures terminent près de 94 % d'exactitude de validation (de 93,7 à 94,2 % selon les exécutions), mais `RegNetX32` n'utilise que 519 658 paramètres contre 11 175 370 pour ResNet-18, soit moins de 5 % des poids et un tiers des multiplications-additions (112M contre 319M). Trois nuances éclairent ce résultat :

<!--en:77157e85-->
1. **Couplage architecture–optimiseur :** avec une SGD simple sans momentum ni décroissance des poids (:numref:`sec_resnet`), `RegNetX32` redescend à environ 91 % tandis que ResNet-18 atteint environ 93 % ; `RegNetX32` ne fait jeu égal qu'avec le protocole à momentum et décroissance des poids sur lequel l'espace RegNet a été calibré.

<!--en:d62d4759-->
2. **Plafond du jeu de données :** passer à des RegNet à quatre étapes (RegNetX-400MF, -800MF, -1.6GF ; de 4,8 à 8,3M de paramètres) plafonne au même niveau de 93 à 94 % sur Fashion-MNIST.

<!--en:4c1a0c24-->
3. **Arithmétique et latence GPU :** une époque de `RegNetX32` dure environ $1.5\times$ plus longtemps qu'une époque de ResNet-18 malgré trois fois moins de multiplications-additions. Les multiplications-additions mesurent l'arithmétique et non le temps (:numref:`sec_efficient_cnns`) : `RegNetX32` est presque deux fois plus profond, et ses nombreuses couches étroites et groupées écrivent environ $2.5\times$ plus d'activations par image, si bien que le trafic mémoire plutôt que le calcul fixe la cadence. Les auteurs de RegNet ont fait le même constat sur ImageNet :cite:`Radosavovic.Kosaraju.Girshick.ea.2020` : le temps d'exécution GPU suit le volume d'activations bien plus fidèlement que les multiplications-additions, les modèles RegNetX s'entraînent et s'exécutent à peu près aussi vite que des ResNet comptant autant d'activations, et à nombre comparable de multiplications-additions les RegNet s'exécutent jusqu'à $5\times$ plus vite que les EfficientNet, dont le volume d'activations croît linéairement avec les multiplications-additions.

<!--en:30ac03ff-->
## Résumé

<!--en:8710da22-->
La comparaison d'*espaces de conception* déplace l'analyse architecturale des estimations ponctuelles isolées vers des distributions d'erreur mesurées sur des populations tirées d'un gabarit paramétré (`AnyNet`). Sur 500 échantillons entraînés brièvement sur ImageNet par espace, partager un unique rapport de goulot d'étranglement $b$ et une unique largeur de groupe $g$ entre les étapes ne coûte rien en exactitude, tandis qu'imposer des largeurs d'étapes croissantes au sens large ($u_j = u_0 + a j$ quantifiées en escalier) ainsi que des profondeurs croissantes abaisse l'erreur moyenne de la population de 49 % à 43 %, donnant naissance à la famille RegNetX. Sur Fashion-MNIST, `RegNetX32` égale l'exactitude d'environ 94 % de ResNet-18 avec moins de 5 % de ses paramètres et un tiers de ses multiplications-additions. À l'échelle de tout le chapitre, un petit noyau de primitives structurelles (blocs répétables, normalisation des activations et raccourcis résiduels), associé à la discipline consistant à séparer les gains architecturaux de ceux liés à la recette d'entraînement, constitue le socle des architectures dorsales modernes de vision.

<!--en:2294243a-->
## Exercices

<!--en:fc80b192-->
1. [code] **Quatre étapes à budget égal.** `RegNetX32` utilise deux étapes sur Fashion-MNIST en $96 \times 96$. Étendez-le aux quatre étapes de la :numref:`fig_anynet_full`, en maintenant des largeurs et des profondeurs croissantes au sens large d'une étape à l'autre et un nombre total de paramètres à moins de 10 % de celui de `RegNetX32`. Comparez l'exactitude de validation et le temps par époque à ceux de `RegNetX32`, et indiquez la résolution spatiale des cartes de caractéristiques à laquelle opère chacune des quatre étapes.
   :exlabel:`ex_cnn-design-four-stages`

<!--en:a971943b-->
1. **Largeurs linéaires quantifiées.** :citet:`Radosavovic.Kosaraju.Girshick.ea.2020` paramètrent les largeurs des blocs d'un réseau de $d$ blocs par la rampe linéaire $u_j = u_0 + a\, j$ ($j = 0, \ldots, d-1$) de la :numref:`subsec_regnet`, puis rabattent chaque bloc sur une grille géométrique de raison $m$ :
   $$s_j = \operatorname{round}\left(\frac{\log(u_j / u_0)}{\log m}\right), \qquad \tilde{u}_j = u_0\, m^{s_j},$$
   en regroupant dans une même étape les blocs ayant même $\tilde{u}_j$.
    1. La :numref:`fig_regnet_staircase` illustre le résultat obtenu pour RegNetX-200MF. Reprenez ce calcul pour RegNetX-400MF, défini par $d = 22$, $u_0 = 24$, $a = 24.48$ et $m = 2.54$ (notés $w_0, w_a, w_m$ dans l'article) : déterminez le nombre d'étapes, la profondeur $d_i$ de chaque étape et les largeurs des étapes arrondies au multiple de 8 le plus proche.
    1. Comment évoluent le nombre d'étapes et l'approximation en escalier $\tilde{u}_j \approx u_j$ lorsque $m \to 1$ par rapport au cas où $m$ devient grand ?
    1. Lesquelles de vos largeurs d'étapes arrondies obtenues en (a) ne sont pas divisibles par une largeur de groupe partagée $g = 16$, et comment faut-il les ajuster ?
   :exlabel:`ex_cnn-design-quantized-widths`

<!--en:ae53ac4a-->
1. [code] **RegNetY (ajout de compression-excitation).** RegNetY insère la porte de compression-excitation `SE` (:numref:`subsec_se`, avec un rapport de réduction $r = 4$) dans chaque `ResNeXtBlock` juste après sa convolution groupée $3 \times 3$ :cite:`Radosavovic.Kosaraju.Girshick.ea.2020`.
    1. Construisez `RegNetY32` avec la configuration d'étapes de `RegNetX32`. Prédisez le nombre de paramètres ajoutés à l'aide de la formule $2c^2/r$ et vérifiez-le avec `d2l.num_params`.
    1. Entraînez `RegNetY32` sur Fashion-MNIST en $96 \times 96$ et comparez son exactitude de validation ainsi que son temps par époque à ceux de `RegNetX32`. Pourquoi `SE` ajoute-t-il un temps réel mesurable alors qu'il n'ajoute quasiment aucune multiplication-addition ?
   :exlabel:`ex_cnn-design-regnety`

<!--en:832b94b8-->
1. [code] **Enfreindre les règles de RegNet.** ● Implémentez trois variantes de `RegNetX32` à nombre de paramètres approximativement constant qui violent chacune une règle de AnyNetX$_E$ (:numref:`subsec_regnet`) : (i) des profondeurs d'étapes décroissantes ($d_1 > d_2$), (ii) des largeurs de groupe inégales selon les étapes, et (iii) une compression par goulot d'étranglement $b_i > 1$ variable d'une étape à l'autre. Entraînez trois fois chaque variante sur Fashion-MNIST, comparez-les à `RegNetX32` et mettez vos observations en regard des fonctions de répartition de population de la :numref:`fig_regnet-fig`. Pourquoi tester un seul réseau choisi à la main par violation fournit-il une preuve plus faible que la comparaison de deux fonctions de répartition empiriques ?
   :exlabel:`ex_cnn-design-vionet`

<!--en:3c984cf9-->
1. [extended] **Un espace de conception ConvNeXt.** ● Construisez un espace de conception AnyNet à deux étapes utilisant `ConvNeXtBlock` (:numref:`sec_convnext`, en ajoutant le rapport d'expansion $t \in \{2, 4\}$ comme argument) ainsi que le module d'entrée et les couches de sous-échantillonnage de `ConvNeXt`, en tirant des profondeurs d'étapes $d_i \in \{1, 2, 4\}$ et des largeurs $c_i \in \{32, 64, 128\}$.
    1. Lesquels des quatre degrés de liberté par étape d'AnyNet ($d_i, c_i, g_i, b_i$) possèdent un équivalent direct dans `ConvNeXtBlock`, et lesquels sont fixés par la séparabilité par canal ?
    1. Échantillonnez 16 réseaux dans l'espace non contraint, 16 avec un rapport d'expansion partagé $t_1 = t_2$, et 16 imposant $c_1 \le c_2$ et $d_1 \le d_2$. Entraînez chacun pendant 2 époques sur Fashion-MNIST en $96 \times 96$, tracez les trois fonctions de répartition empiriques d'erreur :eqref:`eq_edf` et vérifiez quels principes de RegNet se transposent aux blocs ConvNeXt.
   :exlabel:`ex_cnn-design-convnext-space`

<!--en:31f866eb-->
[Discussions](https://d2l.discourse.group/t/7462)

<!--en:d418b2a7-->
[Discussions](https://d2l.discourse.group/t/7463)

<!--en:d1c5dfb3-->
[Discussions](https://d2l.discourse.group/t/8738)

<!--en:0e4642d5-->
[Discussions](https://d2l.discourse.group/t/18009)

<!--en:ab210935-->
Espaces de conception de réseaux convolutifs (RegNet)<br>**le gabarit AnyNet · fonctions de répartition d'erreur · raffinement progressif de l'espace · largeurs linéaires quantifiées · RegNetX32**

<!--en:31761307-->
::: {.slide title="Des modèles conçus à la main aux espaces de conception de populations"}

<!--en:a5c18c67-->
[Motivation et limites de la recherche d'un modèle unique]{.kicker}

<!--en:148aec12-->
- **Limites de la recherche ponctuelle :** le réglage manuel et la NAS cherchent un unique modèle à budget fixé dans une botte de foin de taille $1.8 \times 10^{18}$, produisant des profondeurs d'étapes opaques comme $(3,4,6,3)$ ou $(3,3,9,3)$.

<!--en:87454ec3-->
- **Distillation d'espaces de conception (RegNet, Radosavovic et al., 2020) :** échantillonner $n=500$ modèles par espace paramétré et comparer les fonctions de répartition empiriques d'erreur $\hat{F}(e)$ pour dégager des règles structurelles simples valables à tous les régimes de FLOP.

<!--en:275ed874-->
::: {.slide title="L'espace de conception AnyNet : 16 degrés de liberté"}

<!--en:9610a108-->
[Le gabarit non contraint]{.kicker}

<!--en:5ae161b3-->
Le gabarit *AnyNet* fige l'organisation globale module d'entrée–corps–tête tout en laissant quatre hyperparamètres libres dans chacune de ses quatre étapes $(i = 1, 2, 3, 4)$ :

<!--en:5518916a-->
- **Module d'entrée et tête fixes :** un module d'entrée $3\times 3$ de pas 2 ($c_0 = 32$ canaux, BN, ReLU) et une tête à pooling global par moyenne + couche linéaire.

<!--en:8799cfe4-->
- **Quatre nombres libres par étape ($d_i, c_i, b_i, g_i$) :** l'étape $i$ empile $d_i$ blocs ResNeXt (§{sec_resnet}) avec $c_i$ canaux de sortie, un rapport de compression du goulot $b_i \in \{1, 2, 4\}$ (largeur du goulot $c_i / b_i$) et une *largeur de groupe* $g_i \in \{1, 2, \ldots, 32\}$ (nombre de groupes $(c_i / b_i)/g_i$).

<!--en:edc510e6-->
- **$1.8 \times 10^{18}$ modèles candidats :** tirer $d_i \le 16$ et $c_i \le 1024$ (multiples de 8) donne $(16 \cdot 128 \cdot 3 \cdot 6)^4 \approx 1.8 \times 10^{18}$ architectures distinctes.

<!--en:eed2b063-->
::: {.slide title="Implémenter l'architecture dorsale paramétrée AnyNet"}

<!--en:30e13891-->
[Gabarit de code modulaire]{.kicker}

<!--en:82957f13-->
Dans `AnyNet`, chaque étape est décrite par un 4-uplet `(depth, num_channels, groups, bot_mul)` où `bot_mul` $= 1/b_i$, et le premier bloc de chaque étape sous-échantillonne avec `strides=2` :

<!--en:9cf07d72-->
::: {.slide title="Comparer des espaces de conception via les fonctions de répartition d'erreur"}

<!--en:2c0f30e4-->
[Méthodologie statistique]{.kicker}

<!--en:3f9ed38f-->
- **Dominance stochastique :** si $\hat{F}_1(e)$ se situe au-dessus et à gauche de $\hat{F}_2(e)$, un réseau tiré au hasard dans l'espace 1 bat tout seuil d'erreur $e$ avec une probabilité supérieure.

<!--en:b12ae4d6-->
- **Point de vue populationnel :** évalue la distribution complète des architectures valides plutôt que des optimums ponctuels bruités.

<!--en:d4f49cf3-->
::: {.slide title="Raffinement de l'espace de conception : de AnyNetXA à AnyNetXE"}

<!--en:f9f0dc24-->
[Résultats de population sur ImageNet]{.kicker}

<!--en:1dcfb984-->
L'échantillonnage de $n = 500$ modèles par espace à $\approx 400\text{M}$ de multiplications-additions (10 époques sur ImageNet) dégage quatre règles structurelles :

<!--en:11e7c4b7-->
- **$\text{AnyNetX}_A \to \text{AnyNetX}_B$ ($b_i = b$ partagé) :** imposer un même rapport de goulot à toutes les étapes préserve la fonction de répartition ($49.0\% \to 49.2\%$ d'erreur moyenne) et élimine 3 paramètres.

<!--en:6b19ae37-->
- **$\text{AnyNetX}_B \to \text{AnyNetX}_C$ ($g_i = g$ partagé) :** partager une même largeur de groupe entre étapes préserve aussi la distribution ($49.4\%$, éliminant 3 paramètres de plus).

<!--en:f07e0462-->
- **$\text{AnyNetX}_C \to \text{AnyNetX}_D$ (largeurs croissantes $c_{i+1} \ge c_i$) :** réduit l'erreur moyenne de **6 points à $43.2\%$** (des largeurs décroissantes $c_{i+1} < c_i$ dégradent l'erreur à $63.2\%$).

<!--en:2817b177-->
- **$\text{AnyNetX}_D \to \text{AnyNetX}_E$ (profondeurs croissantes $d_{i+1} \ge d_i$) :** ramène l'erreur moyenne à **$42.7\%$** ($16 \to 10$ paramètres d'étapes contraints).

<!--en:ced90e17-->
::: {.slide title="Dénombrer les multiplications-additions d'une instance AnyNet"}

<!--en:8365710d-->
[Comptabilité du budget de FLOP]{.kicker}

<!--en:1aafb36f-->
- **Coût linéaire de la convolution groupée $3 \times 3$ :** avec $b=1$ et une largeur de groupe $g$, le nombre de groupes $= c/g$, de sorte que le nombre de MAC $= 9 r^2 g c$ par bloc pour la convolution groupée $3 \times 3$.

<!--en:93056b14-->
::: {.slide title="Échantillonner des architectures candidates à budget de calcul égal"}

<!--en:f4579ce1-->
[Échantillonnage par rejet à 112M de MAC]{.kicker}

<!--en:f3933ad9-->
`sample_arch` tire des profondeurs aléatoires $d_i \in \{1,\ldots,8\}$ et des largeurs distinctes $c_i \in \{16, 32, \ldots, 256\}$, trie les largeurs pour imposer $c_1 < c_2$ (`increasing=True`) ou $c_1 > c_2$ (`increasing=False`), et accepte les modèles situés à $\pm 20\%$ du budget de $112\text{M}$ de multiplications-additions :

<!--en:68553b1e-->
::: {.slide title="Tester des largeurs croissantes ou décroissantes sur Fashion-MNIST"}

<!--en:d8398283-->
[Expérience de population à petite échelle]{.kicker}

<!--en:6743c5d1-->
Échantillonnage de $n = 12$ réseaux à deux étapes à largeurs croissantes ($c_1 < c_2$) et $12$ à largeurs décroissantes ($c_1 > c_2$) à $112\text{M} \pm 20\%$ de multiplications-additions, chacun entraîné pendant 1 époque sur Fashion-MNIST en $96\times 96$ :

<!--en:e9af2c80-->
- **Sensibilité à la complexité de la tâche :** alors que $c_{i+1} \ge c_i$ sépare les moyennes de populations sur ImageNet de **20 points de pourcentage** ($43\%$ face à $63\%$), sur Fashion-MNIST à 10 classes les deux courbes diffèrent de **moins de 1 point de pourcentage** (erreur moyenne $\approx 12\%$, meilleure $\approx 11\%$).

<!--en:b1c9f1bd-->
- **Enseignement scientifique :** sur un jeu simple en niveaux de gris où presque tout réseau convolutif raisonnable atteint $\approx 88\%$ en une époque, élargir les premières étapes haute résolution n'affame pas la capacité sémantique finale. Les règles de conception dépendent toujours du jeu de données.

<!--en:02e53641-->
::: {.slide title="La famille RegNetX : escaliers de largeurs linéaires quantifiées"}

<!--en:7a2d70e6-->
[De AnyNetXE à RegNetX]{.kicker}

<!--en:81bd99ac-->
- **Escalier linéaire quantifié :** les largeurs de blocs suivent une rampe linéaire $(u_0, a)$ rabattue sur des paliers géométriques $s_j = \operatorname{round}(\log(u_j/u_0)/\log m)$.

<!--en:9d3a264c-->
- **Sans goulot d'étranglement ($b = 1$) :** réduit 16 hyperparamètres d'étapes à $(d, u_0, a, m, g)$.

<!--en:ecdf1c7f-->
::: {.slide title="Construire RegNetX32 pour Fashion-MNIST"}

<!--en:9bafa7c7-->
[Implémentation de RegNetX32]{.kicker}

<!--en:cc240e25-->
En appliquant les règles RegNetX ($b = 1$, largeur de groupe partagée $g = 16$, profondeurs croissantes $d_1 < d_2$, largeurs croissantes $c_1 < c_2$), construction d'un `RegNetX32` de 32 couches à deux étapes ($1\text{ stem} + (4 + 6) \times 3\text{ block convs} + 1\text{ head} = 32\text{ layers}$) :

<!--en:024e1392-->
::: {.slide title="Comparaison contrôlée : RegNetX32 face à ResNet-18"}

<!--en:3078e51d-->
[Résultats expérimentaux]{.kicker}

<!--en:fa285b89-->
Entraînement de `RegNetX32` et `ResNet18` pendant 10 époques sur Fashion-MNIST en $96\times 96$ avec exactement le même optimiseur `AnyNet` (SGD avec momentum $0.9$, décroissance des poids couplée $10^{-3}$, échauffement linéaire de 1 époque jusqu'à $\eta_0 = 0.1$ + décroissance cosinus) :

<!--en:5fe60df9-->
| Modèle ($96^2$, 10 ép.) | Paramètres | Multiplications-additions | Exactitude val. |

<!--en:b2c62a49-->
| **ResNet-18** (4 étapes) | $11.18\text{M}$ | $319\text{M}$ | $\approx 94.0\%$ |

<!--en:a83336e5-->
| **RegNetX32** (2 étapes) | **$0.52\text{M}$** | **$112\text{M}$** | **$\approx 94.0\%$** |

<!--en:bb08ea48-->
| **RegNetX-400MF..1.6GF** | $4.8\text{--}8.3\text{M}$ | $70\text{--}290\text{M}$ | $93\text{--}94\%$ |

<!--en:8eb721d8-->
- **$21\times$ moins de poids, $3\times$ moins de MAC :** `RegNetX32` égale l'exactitude $\approx 94\%$ de ResNet-18 avec $<5\%$ de ses paramètres.

<!--en:2f9ee3e7-->
::: {.slide title="Sous-classer AnyNet pour comparer équitablement ResNet-18"}

<!--en:78c9556c-->
[Référence à protocole aligné]{.kicker}

<!--en:a0e85c98-->
Comme ResNet-18 partage le gabarit module d'entrée–corps–tête, créer une sous-classe de `AnyNet` en redéfinissant `stem` et `stage` avec `d2l.Residual` fait hériter aux deux modèles exactement du même optimiseur SGD avec momentum et décroissance des poids :

<!--en:30ce10d1-->
::: {.slide title="Trois nuances : couplage à l'optimiseur, plafond et latence"}

<!--en:d0da1ad0-->
[Pièges systèmes et expérimentaux]{.kicker}

<!--en:e35aadea-->
- **1. Couplage architecture–optimiseur :** sans momentum ni décroissance des poids, `RegNetX32` redescend à $\approx 91\%$ face à $\approx 93\%$ pour ResNet-18.

<!--en:e64462a6-->
- **2. Plafond du jeu de données :** de plus grands RegNet à 4 étapes plafonnent au même niveau $\approx 94\%$ sur Fashion-MNIST.

<!--en:c5af6b4e-->
- **3. Latence GPU :** `RegNetX32` (32 couches, groupées) prend environ $1.5\times$ plus de temps par époque que ResNet-18 (18 couches, denses) malgré un tiers des multiplications-additions : le temps d'exécution suit les activations et non les FLOP. À FLOP comparables, les RegNet s'exécutent **jusqu'à $5\times$ plus vite** que les EfficientNet.

<!--en:72e12ebf-->
::: {.slide title="Vérification des acquis : escaliers quantifiés, groupes et répartitions"}

<!--en:26a317d8-->
[Vérification des acquis]{.kicker}

<!--en:071b5283-->
Vérifier la maîtrise des espaces de conception et de la paramétrisation RegNet :

<!--en:cb4d12bb-->
1. **Nombre de groupes et largeur de groupe :** dans `RegNetX32`, l'étape 1 a une largeur $c_1 = 64$ et l'étape 2 une largeur $c_2 = 160$, toutes deux avec un rapport de goulot $b = 1$ et une *largeur de groupe* partagée $g = 16$. Combien de groupes (`groups = (c_i / b) // g`) la convolution $3\times 3$ utilise-t-elle à l'étape 1 et à l'étape 2 ?

<!--en:9cef72d6-->
2. **Escalier linéaire quantifié :** soit un RegNet de largeur initiale $u_0 = 24$, de pente $a = 36$ et de raison géométrique $m = 2.5$. Pour le bloc $j = 2$, quelle est la largeur linéaire non quantifiée $u_2$, sur quel indice d'étape $s_2 = \operatorname{round}(\log(u_2/u_0)/\log m)$ est-elle rabattue, et que vaut $\tilde{u}_2 = u_0 m^{s_2}$ ?

<!--en:cb48bc48-->
3. **Lecture des fonctions de répartition empiriques :** soit un espace $\mathcal{A}$ contenant un unique modèle atypique à $18\%$ d'erreur pour une erreur moyenne de $52\%$, tandis que l'espace $\mathcal{B}$ a une erreur minimale de $19\%$ et une erreur moyenne de $42\%$ avec $\hat{F}_\mathcal{B}(e) > \hat{F}_\mathcal{A}(e)$ pour tout $e > 20\%$. Pourquoi la méthodologie des espaces de conception préfère-t-elle $\mathcal{B}$ ?

<!--en:f0f4dccf-->
::: {.slide title="Vérification des acquis : escaliers quantifiés, groupes et répartitions (réponses)"}

<!--en:26a317d8-2-->
[Vérification des acquis]{.kicker}

<!--en:557b98b6-->
**Réponses :**

<!--en:d3a65c3a-->
1. **Étape 1 :** $64 / 16 = \mathbf{4\text{ groups}}$. **Étape 2 :** $160 / 16 = \mathbf{10\text{ groups}}$. Garder une largeur de groupe constante $g = 16$ oblige le nombre de groupes parallèles (la cardinalité) à croître proportionnellement à la largeur de l'étape.

<!--en:8b6e7bac-->
2. $u_2 = 24 + 36(2) = 96$. Comme $\log(96/24) / \log(2.5) = \log(4) / \log(2.5) \approx 1.386 / 0.916 \approx 1.513$, l'arrondi donne l'indice d'étape $s_2 = \mathbf{2}$ et la largeur quantifiée $\tilde{u}_2 = 24 \times 2.5^2 = \mathbf{150}$ (arrondie à $152$ comme multiple de 8).

<!--en:0f27bf18-->
3. Un unique tirage ponctuel chanceux est bruité et non transférable à d'autres budgets de calcul ; la dominance stochastique uniforme ($\hat{F}_\mathcal{B} > \hat{F}_\mathcal{A}$) prouve que la contrainte structurelle enrichit systématiquement toute la distribution des réseaux valides.

<!--en:bcc25f39-->
::: {.slide title="Résumé : points clés sur les espaces de conception de réseaux"}

<!--en:d018528e-->
[Résumé]{.kicker}

<!--en:d819240e-->
| Espace / concept | Contrainte / règle mathématique | Effet sur la population et enseignement |

<!--en:e0e705a5-->
| **AnyNet ($\text{AnyNetX}_A$)** | 4 étapes $\times$ 4 nombres libres $(d_i, c_i, b_i, g_i) \implies 16$ paramètres | Couvre $\sim 1.8 \times 10^{18}$ réseaux de type ResNeXt ; erreur moyenne à 10 époques sur ImageNet : $49.0\%$ |

<!--en:f30c9ab7-->
| **Fonction de répartition d'erreur** | $\hat{F}(e) = \frac{1}{n}\sum_{j=1}^n \mathbf{1}(e_j \le e)$ sur $n=500$ modèles à FLOP alignés | Évalue des distributions complètes d'architectures plutôt que des optimums ponctuels bruités |

<!--en:d75d9eb7-->
| **$b$ et $g$ partagés ($\text{AnyNetX}_C$)** | $b_i = b$ et $g_i = g$ sur les 4 étapes ($16 \to 10$ paramètres) | **Aucune perte d'exactitude** ($49.4\%$ d'erreur moyenne) ; réduit de moitié la recherche d'hyperparamètres |

<!--en:218037fe-->
| **Étapes monotones ($\text{AnyNetX}_E$)** | Largeurs $c_{i+1} \ge c_i$ et profondeurs $d_{i+1} \ge d_i$ croissantes | Réduit l'erreur moyenne sur ImageNet d'**environ 6 points** ($49\% \to 43\%$) ; gain $<1$ pt sur Fashion-MNIST |

<!--en:f40fbf15-->
| **Famille RegNetX** | $b = 1$ (sans goulot) + rampe linéaire quantifiée $u_j = u_0 + a j$ | Réduit 16 paramètres d'étapes à $(d, u_0, a, m, g)$ ; `RegNetX32` égale ResNet-18 ($\approx 94\%$) avec $21\times$ moins de poids |
