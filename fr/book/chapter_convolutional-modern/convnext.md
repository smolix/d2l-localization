<!--en:30d49f41-->
# ConvNeXt : moderniser un ResNet pas à pas

<!--en:c5cc31ab-->
Toutes les architectures étudiées jusqu'ici dans ce chapitre étaient convolutives et, jusqu'en 2020, les réseaux convolutifs dominaient tous les grands classements de classification d'images. Puis des architectures bâties autour de l'*attention*, dépourvues de la moindre convolution spatiale recouvrante, ont pris la tête. Le premier transformeur de vision y est parvenu fin 2020 grâce à un jeu de préentraînement bien plus vaste qu'ImageNet. En 2021, le *Swin Transformer* :cite:`liu2021swin` n'a plus eu besoin d'un tel appui : entraîné sur ImageNet seul, il a atteint 81,3 % d'exactitude top-1, contre 76,1 % pour un ResNet-50 de taille similaire. L'attention était-elle à elle seule la cause de ce bond de cinq points et, dans l'affirmative, les réseaux convolutifs étaient-ils devenus obsolètes ?

<!--en:b3b4f1d4-->
Un bref aperçu des transformeurs de vision suffit ici (nous les développerons en détail au :numref:`chap_transformers`). Un *transformeur de vision* (vision transformer) :cite:`Dosovitskiy.Beyer.Kolesnikov.ea.2021` découpe une image en une grille de patchs, plonge chaque patch sous la forme d'un vecteur de caractéristiques et traite la séquence obtenue à travers un empilement de blocs identiques. Chaque bloc comporte deux sous-couches : une couche d'*attention* qui permet à chaque patch de calculer une moyenne pondérée dépendante des données sur les autres patchs, suivie d'un MLP ponctuel appliqué indépendamment au vecteur de chaque patch. Swin rétablit une structure hiérarchique analogue à celle des réseaux convolutifs en calculant l'attention à l'intérieur de fenêtres locales $7 \times 7$ et en sous-échantillonnant entre les étapes.

<!--en:b3e0ff6f-->
Après la :numref:`sec_training_recipes`, nous devons immédiatement nous garder d'attribuer cet écart de cinq points à la seule attention. Swin diffère d'un ResNet de 2015 sur au moins une douzaine de points indépendants de l'attention : il est entraîné selon une recette moderne de 300 époques, découpe les images par un module d'entrée en patchs, répartit différemment la profondeur entre les étapes et adopte d'autres fonctions d'activation et de normalisation. Pour démêler ces facteurs, :citet:`liu2022convnet` ont mené une expérience contrôlée exemplaire : en partant d'un ResNet-50 standard, ils ont introduit une par une des modernisations inspirées de Swin, en mesurant l'exactitude top-1 sur ImageNet après chaque modification sans jamais ajouter d'attention. Le réseau purement convolutif qui en résulte, *ConvNeXt*, atteint 82,0 %, dépassant légèrement Swin-T à l'aide de primitives que nous avons déjà construites dans ce chapitre : des recettes d'entraînement modernes (:numref:`sec_training_recipes`), des convolutions par canal et des goulots d'étranglement inversés (:numref:`sec_efficient_cnns`), ainsi que la normalisation de couche (:numref:`sec_batch_norm`). Comme chaque ligne de leur étude d'ablation nécessite un entraînement complet sur ImageNet, nous parcourons pas à pas leur feuille de route publiée, implémentons ConvNeXt à partir de zéro, puis réalisons notre propre modernisation compacte en trois étapes sur Fashion-MNIST à partir d'un ResNet-18 à nombre de paramètres équivalent.

<!--en:2b70bd1e-->
## La feuille de route de modernisation

<!--en:9e563797-->
Le :numref:`tab_convnext_roadmap` retrace la suite exacte de modifications testées par :citet:`liu2022convnet`. Chaque ligne cumule toutes les modifications qui la précèdent tout en maintenant le volume de calcul ancré près du budget de Swin-T, soit environ 4,5 milliards de multiplications-additions par image (indiqué comme 4,5 GFLOP dans l'article).

<!--en:539829c1-->
:La feuille de route de modernisation de ConvNeXt :cite:`liu2022convnet`. Exactitude top-1 sur ImageNet d'un ResNet-50 à mesure que les changements de conception s'accumulent ; chaque ligne inclut toutes les lignes situées au-dessus d'elle, à coût approximativement constant. Swin-T, un transformeur de coût comparable, atteint 81,3 %.

<!--en:7514b4e5-->
| Modification | Signification | Top-1 |

<!--en:048500dc-->
| (point de départ) | ResNet-50 avec sa recette de 2015 | 76,1 % |

<!--en:ee1bdb96-->
| Recette d'entraînement moderne | 300 époques, AdamW, Mixup, lissage des étiquettes, profondeur stochastique (:numref:`sec_training_recipes`) | 78,8 % |

<!--en:f7c6bf8e-->
| Répartition des étapes | blocs par étape $(3, 4, 6, 3) \to (3, 3, 9, 3)$ | 79,4 % |

<!--en:a1c9b63f-->
| Module d'entrée en patchs | convolution $7 \times 7$ de pas 2 plus pooling $\to$ une convolution $4 \times 4$ de pas 4 | 79,5 % |

<!--en:ef74bc05-->
| Convolutions par canal | la convolution $3 \times 3$ devient par canal ; la largeur passe de 64 à 96 canaux | 80,5 % |

<!--en:89578dea-->
| Goulot d'étranglement inversé | étendre d'un facteur $4\times$ à l'intérieur du bloc au lieu de comprimer | 80,6 % |

<!--en:71f13a8d-->
| Grands noyaux | convolution par canal déplacée en tête du bloc et élargie à $7 \times 7$ | 80,6 % |

<!--en:aae0b946-->
| ReLU $\to$ GELU | une activation lisse, comme dans les transformeurs | 80,6 % |

<!--en:cd521e70-->
| Moins d'activations | une seule activation par bloc au lieu de trois | 81,3 % |

<!--en:525058ea-->
| Moins de normalisations | une seule normalisation par bloc au lieu de trois | 81,4 % |

<!--en:34d162d0-->
| BN $\to$ LN | normalisation de couche sur les canaux en chaque position | 81,5 % |

<!--en:73b38d26-->
| Sous-échantillonnage séparé | une LN suivie d'une convolution $2 \times 2$ de pas 2 entre les étapes | 82,0 % |

<!--en:45a10c81-->
D'emblée, la toute première ligne procure le plus grand gain individuel, sans toucher à la moindre couche du réseau. En écho à la :numref:`sec_training_recipes`, la seule modernisation de la recette d'entraînement fait progresser un ResNet-50 inchangé de 2,7 points de pourcentage. Sur le gain total de 5,9 points qui sépare le ResNet-50 de 2015 de ConvNeXt, 2,7 points proviennent de l'entraînement et 3,2 de l'architecture (selon cet ordre d'application), ce qui confirme qu'opposer un transformeur moderne à un ResNet entraîné avec une recette de 2015 mêlait effets de recette et effets d'architecture.

<!--en:bba128fc-->
### Conception globale

<!--en:831bbb6a-->
Les deux lignes suivantes remodèlent l'organisation globale du réseau. Swin-T répartit ses blocs sur quatre étapes selon un rapport $1{:}1{:}3{:}1$, concentrant la profondeur dans l'étape 3 où les cartes de caractéristiques sont compactes et le calcul peu coûteux ; faire passer ResNet-50 de $(3, 4, 6, 3)$ à $(3, 3, 9, 3)$ rapporte 0,6 point. Vient ensuite le module d'entrée. Tandis que ResNet s'ouvre par une convolution recouvrante $7 \times 7$ de pas 2 suivie d'un max-pooling pour sous-échantillonner d'un facteur quatre, un transformeur de vision découpe l'image en patchs disjoints et projette chaque patch à travers une couche linéaire partagée, ce qui est algébriquement identique à une convolution non recouvrante $4 \times 4$ de pas 4 (:numref:`sec_padding`). L'adoption de ce module d'entrée de *découpage en patchs* (patchify stem) préserve l'exactitude (79,5 %) tout en produisant un vecteur de jeton par patch $4 \times 4$, exactement comme dans un transformeur.

<!--en:e27dd1f8-->
### Convolutions par canal et goulot d'étranglement inversé

<!--en:6a1aeed8-->
Un bloc transformeur factorise nettement le calcul en deux temps : l'attention mélange l'information *entre positions spatiales*, puis le MLP mélange l'information *entre canaux* en chaque position. Comme nous l'avons vu à la :numref:`sec_depthwise_separable`, un réseau convolutif peut réaliser exactement la même factorisation : une convolution *par canal* (depthwise convolution) mélange l'espace au sein de chaque canal, et des convolutions $1 \times 1$ mélangent les canaux en chaque pixel. Remplacer la couche dense $3 \times 3$ du goulot d'étranglement de ResNet par une convolution par canal réduit suffisamment les calculs pour élargir l'étape 1 de 64 à 96 canaux (comme dans Swin-T), faisant bondir l'exactitude à 80,5 %.

<!--en:cc700527-->
Dès lors que la convolution spatiale opère par canal et non plus de manière dense, son coût croît linéairement plutôt que quadratiquement avec la largeur, ce qui fait disparaître la raison de comprimer les canaux avant le filtrage. ConvNeXt adopte par conséquent le *goulot d'étranglement inversé* de MobileNetV2 (:numref:`sec_efficient_cnns`), conservant un flux résiduel étroit et élargissant d'un facteur $4\times$ à l'intérieur du bloc (la même géométrie $1\times \to 4\times \to 1\times$ qu'un MLP de transformeur), ce qui porte l'exactitude à 80,6 %.

<!--en:818d022d-->
Le filtrage spatial étant devenu très léger, il devient aussi facile d'agrandir la taille du noyau. Déplacer d'abord la convolution par canal en tête du bloc afin qu'elle agisse sur $c$ canaux au lieu de $4c$ fait reculer l'exactitude de 0,7 point (à 79,9 %, l'unique baisse de toute la feuille de route) ; élargir son noyau de $3 \times 3$ à $7 \times 7$ rattrape aussitôt ce terrain. Un filtre $7 \times 7$ couvre le même champ récepteur que trois couches $3 \times 3$ empilées (:numref:`sec_padding`). Si tous deux couvrent la même fenêtre, pourquoi un grand noyau unique aiderait-il ? L'empilement couvre sa fenêtre de façon inégale : bien plus de chemins relient un pixel central à la sortie qu'un pixel situé au bord, de sorte que le champ récepteur *effectif* d'un empilement suit approximativement une gaussienne bien plus étroite que la fenêtre nominale :cite:`Luo.Li.Urtasun.ea.2016`. Un unique noyau $7 \times 7$ peut au contraire attribuer librement en une seule couche le poids appris à chaque position de la fenêtre. Dans VGG (:numref:`sec_vgg`), des noyaux denses $7 \times 7$ étaient d'un coût prohibitif ($k^2 c_\textrm{i} c_\textrm{o}$) ; pour un noyau par canal ($k^2 c$), passer de $3 \times 3$ à $7 \times 7$ ne multiplie par $49/9 \approx 5$ qu'une infime fraction du calcul du bloc. L'exactitude sature précisément à $7 \times 7$, soit exactement la taille de fenêtre de l'attention locale de Swin.

<!--en:b33cc02e-->
### Conception interne du bloc

<!--en:98b3b5d6-->
Le dernier groupe de modifications affine les couches individuelles à l'intérieur du bloc. Remplacer ReLU par *GELU* :cite:`Hendrycks.Gimpel.2016`, l'activation régulière privilégiée par les transformeurs, laisse à lui seul l'exactitude inchangée (80,6 %). Ce qui fait en revanche nettement progresser le score est la réduction du *nombre* d'activations et de normalisations. Un goulot d'étranglement classique de ResNet place une normalisation et une activation après chacune des trois convolutions, alors qu'un bloc transformeur n'emploie qu'une seule activation au sein de son MLP et moins de normalisations. Supprimer deux des trois GELU pour ne conserver que celle située entre les deux couches $1 \times 1$ fait bondir l'exactitude de 0,7 point, le plus fort gain de conception locale du tableau. (Il n'existe toujours pas de démonstration théorique tranchée expliquant pourquoi la suppression de deux non-linéarités améliore l'exactitude ; mieux vaut y voir un constat empirique net.) Ramener les trois normalisations à une seule ajoute 0,1 point, et remplacer cette unique normalisation par lots par une *normalisation de couche* par position sur les canaux (:numref:`subsec_layer-normalization-in-bn`) ajoute encore 0,1 point (81,5 %). La :numref:`fig_resnet_vs_convnext_block` compare le goulot d'étranglement original de ResNet au bloc ConvNeXt ainsi obtenu (en incluant le facteur d'échelle de couche apprenable par canal $\boldsymbol{\gamma}$ décrit plus loin).

<!--en:bf78d4e3-->
![Le bloc goulot d'étranglement de ResNet-50 et le bloc ConvNeXt auquel conduit la feuille de route. Trois normalisations et trois activations se réduisent à une de chaque ; le goulot compression-traitement-expansion devient un goulot d'étranglement inversé précédé d'une convolution par canal $7 \times 7$, et un facteur d'échelle de couche apprenable par canal $\boldsymbol{\gamma}$ multiplie la branche avant l'addition.](../img/arch-resnet-vs-convnext-block.svg)

<!--en:42161037-->
Enfin, tandis que ResNet sous-échantillonne à l'intérieur du premier bloc de chaque étape par une convolution de pas 2, Swin insère des couches dédiées de fusion de patchs entre les étapes. L'adoption de couches de sous-échantillonnage séparées (une normalisation de couche suivie d'une convolution $2 \times 2$ de pas 2 entre les étapes, complétée par des normalisations après le module d'entrée et avant la tête linéaire pour stabiliser l'entraînement) parachève la feuille de route à 82,0 %. La :numref:`fig_convnext` présente l'architecture dorsale ConvNeXt-T complète, qui empile $(3, 3, 9, 3)$ blocs de largeurs $(96, 192, 384, 768)$ selon l'organisation classique en module d'entrée–corps–tête (:numref:`sec_googlenet`).

<!--en:c73b5217-->
![ConvNeXt-T. Un module d'entrée en patchs remplace l'enchaînement convolution-plus-pooling ; des étapes de 3, 3, 9 et 3 blocs sont reliées par des couches de sous-échantillonnage séparées composées d'une LN et d'une convolution $2 \times 2$ de pas 2 ; il n'y a aucun pooling dans le corps.](../img/arch-convnext.svg)

<!--en:fb705e5d-->
À budget de calcul égal, ConvNeXt-T surpasse Swin-T sans la moindre couche d'attention. La leçon à retenir n'est pas que les convolutions soient intrinsèquement supérieures à l'attention, mais que l'écart d'exactitude observé en 2021 provenait des recettes d'entraînement et de l'hygiène de conception architecturale plutôt que de l'attention seule : à réglage équivalent, les deux paradigmes passent à l'échelle de façon comparable.

<!--en:50c31334-->
## Implémentation

<!--en:956d50c7-->
Comme la feuille de route de modernisation a retiré davantage de couches qu'elle n'en a ajouté, le bloc ConvNeXt s'implémente de façon remarquablement épurée.

<!--en:87a6e561-->
### Le bloc ConvNeXt

<!--en:fa3d9c60-->
Chaque bloc applique une convolution par canal $7 \times 7$, une normalisation de couche par position, une expansion $1 \times 1$ ($c \to 4c$), une activation GELU et une projection $1 \times 1$ ($4c \to c$), avant d'ajouter l'entrée résiduelle. Deux stabilisateurs d'entraînement issus de l'article accompagnent le bloc. L'*échelle de couche* (layer scale) :cite:`touvron2021cait` multiplie la branche résiduelle par un vecteur apprenable par canal $\boldsymbol{\gamma}$ initialisé à $10^{-6}$ (distinct du facteur d'échelle de la normalisation par lots), garantissant que chaque bloc démarre presque comme l'identité afin que l'optimisation profonde s'amorce en douceur. Elle joue, pour un bloc doté de normalisation de couche, le même rôle que l'initialisation à zéro du dernier facteur d'échelle de normalisation par lots d'une branche résiduelle dans un ResNet (:numref:`subsec_residual-blks`). La *profondeur stochastique* (stochastic depth) désactive aléatoirement des branches résiduelles entières à l'entraînement via `d2l.drop_path` (:numref:`sec_training_recipes`).

<!--en:99c3d4f8-->
Comme la normalisation de couche opère sur le vecteur des canaux en chaque position spatiale, sur un tenseur à canaux en dernier `(batch, height, width, channels)` elle se réduit à une `LayerNorm` standard sur le dernier axe, et les deux convolutions $1 \times 1$ deviennent de simples couches linéaires sur ce même axe. Suivant :citet:`liu2022convnet`, nous initialisons tous les poids convolutifs et linéaires selon $\mathcal{N}(0, 0.02^2)$ avec des biais nuls.

<!--en:10cd6d69-->
Les images sont stockées avec les canaux en premier ; le bloc normalise donc sur `axis=1` et conserve ses convolutions $1 \times 1$ sous forme de convolutions.

<!--en:2a72720c-->
Les images sont stockées avec les canaux en premier ; `LayerNorm2d` permute donc les axes pour placer les canaux en dernier le temps de la normalisation puis revient à l'ordre initial, et le bloc procède de même autour de ses deux couches linéaires.

<!--en:2e5c3cbe-->
Les images sont stockées avec les canaux en dernier ; le bloc utilise donc directement la normalisation de couche et les couches denses de la bibliothèque.

<!--en:9076b3b8-->
### Le réseau complet

<!--en:d3acc2b1-->
Comme dans VGG (:numref:`sec_vgg`), l'architecture complète parcourt un n-uplet de spécifications d'étapes `(depth, channels)`, en s'ouvrant par le module d'entrée en patchs suivi d'une normalisation de couche et en insérant des couches dédiées de sous-échantillonnage entre les étapes, sans aucun pooling spatial dans le corps. Les probabilités d'abandon par profondeur stochastique croissent linéairement de 0 dans le premier bloc jusqu'à `drop_path_max` dans le dernier. Pour Fashion-MNIST, nous adoptons le profil compact *ConvNeXt-atto*, de largeurs $(40, 80, 160, 320)$ et de profondeurs d'étapes $(2, 2, 6, 2)$, conservant une troisième étape plus profonde exactement comme dans ConvNeXt-T. Exposer `norm` comme argument et `stem` comme méthode rend leur remplacement immédiat dans notre étude d'ablation ci-dessous.

<!--en:7ac5c063-->
Sur des entrées Fashion-MNIST de taille $64 \times 64$, le module d'entrée en patchs produit une grille $16 \times 16$, puis les trois couches de sous-échantillonnage abaissent la résolution à $8 \times 8$, $4 \times 4$ et $2 \times 2$ avant le pooling global par moyenne. Vérifions la forme de sortie et comptons les paramètres entraînables.

<!--en:2bad9a37-->
Notre modèle ConvNeXt-atto contient exactement 3 376 450 paramètres, soit environ un tiers des 11,2 millions de ResNet-18 (:numref:`sec_resnet`). Comme la moindre erreur de largeur ou de taille de noyau modifie immédiatement ce nombre exact, retrouver ce décompte constitue une vérification de cohérence fiable pour toute réimplémentation.

<!--en:d5dc597f-->
## Une feuille de route réduite sur Fashion-MNIST

<!--en:fb403840-->
Chacun des choix du :numref:`tab_convnext_roadmap` a été validé sur 1,3 million de photographies ImageNet en $224 \times 224$. Ces mêmes décisions architecturales se transposent-elles à de petites images de vêtements en niveaux de gris de taille $64 \times 64$ ? Pour le savoir, nous menons notre propre feuille de route cumulative compacte : en partant d'un témoin à nombre de paramètres aligné, un ResNet-18 rétréci d'une largeur de base de 64 à 35 canaux (3,35M de paramètres), nous appliquons les modifications de ConvNeXt en trois étapes cumulatives. Chaque modèle est entraîné pendant 20 époques sur l'ensemble de Fashion-MNIST selon la recette moderne compacte de la :numref:`sec_training_recipes` (AdamW avec décroissance découplée des poids, échauffement linéaire sur 10 % suivi d'une décroissance cosinus, lissage des étiquettes et Mixup ; le :numref:`chap_optimization` étudie AdamW en détail). Pour isoler proprement l'effet de l'architecture, nous fixons le taux de profondeur stochastique de ConvNeXt à 0 afin que les deux familles partagent une régularisation identique.

<!--en:a3efe332-->
Regrouper la procédure d'entraînement dans une classe mixin `ModernRecipe` permet à chaque modèle de la feuille de route d'hériter exactement du même optimiseur, du même calendrier et de la même itération d'entraînement avec mélange, tout en conservant l'entropie croisée simple comme perte de validation.

<!--en:897adc24-->
Notre modèle de référence `CompactResNet18` empile des blocs `d2l.Residual` (:numref:`sec_resnet`) de largeurs 35, 70, 140 et 280 derrière le module d'entrée standard de ResNet composé d'une convolution $7 \times 7$ de pas 2 et d'un max-pooling.

<!--en:ae3af592-->
Nous regroupons les modifications de l'article en trois étapes nettes par région architecturale : (1) remplacer les blocs et les étapes de ResNet par les goulots d'étranglement inversés $7 \times 7$ de ConvNeXt, la répartition d'étapes $(2, 2, 6, 2)$, l'unique couple GELU/normalisation, l'échelle de couche et le sous-échantillonnage séparé tout en conservant le module d'entrée de ResNet et la normalisation par lots (couvrant huit lignes du :numref:`tab_convnext_roadmap`) ; (2) remplacer la normalisation par lots par la normalisation de couche ; et (3) remplacer le module d'entrée de ResNet par le module d'entrée en patchs $4 \times 4$ pour aboutir à ConvNeXt complet. (Bien que l'article original ait remplacé le module d'entrée plus tôt, l'architecture finale ne dépend pas de l'ordre choisi, même si les gains attribués à chaque étape intermédiaire peuvent varier légèrement.) Redéfinir `stem` dans `ResNetStemConvNeXt` et basculer `norm` suffit à implémenter proprement les quatre modèles.

<!--en:a96fac67-->
Entraînons successivement ces quatre modèles et relevons leur nombre de paramètres ainsi que leur exactitude finale de validation.

<!--en:bdb0ba0d-->
Parcourons maintenant `results` pour afficher le nombre de paramètres et l'exactitude de validation à 20 époques à chaque étape de `roadmap`.

<!--en:91750d9c-->
:Feuille de route sur Fashion-MNIST mise en regard de celle de l'article. La dernière colonne donne l'exactitude de validation après 20 époques de la recette moderne en $64 \times 64$, arrondie selon la stabilité d'exécutions répétées ; la colonne de l'article additionne les gains top-1 sur ImageNet des lignes du :numref:`tab_convnext_roadmap` couvertes par chaque étape.

<!--en:dfbf7dc3-->
| Étape | Lignes de l'article | Gain sur ImageNet | Paramètres | Exactitude de validation |

<!--en:569dbb99-->
| ResNet-18 compact | (ResNet-50 avec la recette moderne) | | 3,35M | ≈ 94 % |

<!--en:da372328-->
| Blocs et étapes ConvNeXt, BN | répartition des étapes jusqu'à moins de normalisations, sous-échantillonnage séparé | +3,0 | 3,38M | ≈ 94 % |

<!--en:bb2785fb-->
| BN $\to$ LN | BN $\to$ LN | +0,1 | 3,38M | ≈ 94 % |

<!--en:7b866602-->
| Module d'entrée en patchs (notre ConvNeXt) | module d'entrée en patchs | +0,1 | 3,38M | ≈ 92 % |

<!--en:df64c61a-->
Les résultats du :numref:`tab_convnext_local` montrent précisément ce qui se transpose à Fashion-MNIST en $64 \times 64$ et ce qui ne s'y transpose pas. Tant que l'on conserve le module d'entrée recouvrant de ResNet, les blocs modernisés de ConvNeXt, sa répartition d'étapes et sa normalisation de couche font jeu égal avec notre témoin `CompactResNet18` à nombre de paramètres aligné (environ 94 %, pour environ 43 à 46M de multiplications-additions par image). La totalité du recul d'environ 2 points vers 92 % provient de l'unique étape qui était neutre sur ImageNet en $224 \times 224$ : le module d'entrée non recouvrant en patchs $4 \times 4$ de pas 4, qui saute directement à une grille grossière $16 \times 16$ en une seule projection linéaire. Des choix architecturaux réglés à la résolution d'ImageNet ne se transfèrent pas aveuglément aux domaines basse résolution, et une ablation cumulative désigne aussitôt le composant à adapter.

<!--en:89c23ea2-->
## Limites et questions ouvertes

<!--en:445b387f-->
Si ConvNeXt a montré que des réseaux purement convolutifs égalent les transformeurs de vision hiérarchiques en classification supervisée à recette d'entraînement équivalente, deux chantiers actifs demeurent ouverts :

<!--en:da5732b3-->
1. **Préentraînement autosupervisé masqué :** supprimer aléatoirement des patchs d'image comme dans les autoencodeurs masqués :cite:`he2022masked` est immédiat pour une séquence de jetons de patchs, alors que des convolutions glissantes denses débordent sur les trous masqués. *ConvNeXt V2* :cite:`woo2023convnextv2` comble cet écart au moyen de convolutions creuses et de la normalisation globale de réponse (exercice :exref:`ex_convnext-global-response-normalization`).

<!--en:dacf6f37-->
2. **Contexte global :** même un filtre par canal $7 \times 7$ demeure local, laissant ouverte la comparaison à très grande échelle entre noyaux par canal très larges :cite:`ding2022replknet`, convolutions déformables et empilements hybrides mêlant convolution et attention.

<!--en:30ac03ff-->
## Résumé

<!--en:1ca2bb4d-->
En partant d'un ResNet-50 standard, ConvNeXt a appliqué une par une des améliorations inspirées de Swin : une recette moderne sur 300 époques (+2,7 points), une répartition des étapes en $1{:}1{:}3{:}1$, un module d'entrée en patchs $4 \times 4$ de pas 4, une convolution par canal $7 \times 7$ placée en tête d'un goulot d'étranglement inversé $4\times$, une unique activation GELU et une unique LayerNorm par bloc, une échelle de couche et des couches séparées de sous-échantillonnage $2 \times 2$ de pas 2. Réunies, ces modifications atteignent 82,0 % sur ImageNet sans attention. Sur Fashion-MNIST en $64 \times 64$, le corps et la LayerNorm de ConvNeXt égalent un ResNet-18 de même nombre de paramètres (environ 94 %), tandis que le module d'entrée grossier en patchs $4 \times 4$ coûte environ 2 points.

<!--en:2294243a-->
## Exercices

<!--en:c936467e-->
1. **Arithmétique du déplacement de la convolution par canal et de l'élargissement du noyau.** Dans le :numref:`tab_convnext_roadmap`, juste avant la ligne « Grands noyaux », chaque bloc étend $c \to 4c$ par une convolution $1 \times 1$, filtre les $4c$ canaux par une convolution par canal $3 \times 3$ et projette $4c \to c$ par une seconde convolution $1 \times 1$. L'étape « Grands noyaux » déplace d'abord la convolution par canal en *tête* du bloc (où elle agit sur $c$ canaux au lieu de $4c$), puis élargit son noyau à $7 \times 7$.
    1. Comptez les multiplications-additions par pixel spatial de la couche par canal avant le déplacement ($3 \times 3$ sur $4c$), après le déplacement ($3 \times 3$ sur $c$) et après l'élargissement à $7 \times 7$ sur $c$. Comparez la variation nette à ce qu'aurait coûté un élargissement à $7 \times 7$ *sur place* sur $4c$ canaux.
    1. Quelle fraction des multiplications-additions par pixel de l'ensemble du `ConvNeXtBlock` ($49c + 8c^2$) la convolution par canal $7 \times 7$ représente-t-elle pour $c = 96$ et pour $c = 384$ ?

<!--en:c3ea99ca-->
1. **Où résident les paramètres de ConvNeXt.**
    1. Pour le modèle `ConvNeXt` de cette section ($3{,}376{,}450$ paramètres), calculez la fraction exacte des paramètres contenue dans (i) les convolutions par canal $7 \times 7$, (ii) les couches d'expansion et de projection $1 \times 1$, (iii) les vecteurs de normalisation et d'échelle de couche internes aux blocs, (iv) les couches de sous-échantillonnage, et (v) le module d'entrée et la tête.
    1. Exprimez le nombre de paramètres d'un `ConvNeXtBlock` et d'un bloc `Residual` à deux couches (:numref:`sec_resnet`, sans raccourci $1 \times 1$) en fonction de la largeur $c$. De quel facteur asymptotique `ConvNeXtBlock` est-il plus économe en paramètres lorsque $c$ est grand, et quel choix de conception explique ce facteur ?

<!--en:d1bd7ee0-->
1. [code] **Échelle de couche face à la profondeur stochastique.** Avec la recette de la feuille de route du :numref:`tab_convnext_local`, entraînez `ConvNeXt` avec une initialisation d'échelle de couche $\gamma_0 = 10^{-6}$ (valeur par défaut), avec $\gamma_0 = 1$ et en supprimant complètement l'échelle de couche, puis comparez leurs courbes d'entraînement. L'échelle de couche initialisée à $10^{-6}$ et la profondeur stochastique (:numref:`sec_training_recipes`) rendent toutes deux un réseau profond effectivement moins profond au début de l'entraînement : comparez le mode d'action de chaque mécanisme, le moment de l'entraînement où il agit et son effet éventuel sur le réseau au moment de l'évaluation.

<!--en:cbfe078b-->
1. [code] **Normalisation globale de réponse (ConvNeXt V2).** ConvNeXt V2 :cite:`woo2023convnextv2` supprime l'échelle de couche et insère une normalisation globale de réponse (Global Response Normalization, GRN) juste après l'activation GELU à l'intérieur de chaque bloc. Pour une carte de caractéristiques $\mathbf{X}$ à $C$ canaux, notons $g_c = \|\mathbf{X}_c\|_2$ la norme spatiale $\ell_2$ du canal $c$ et $\bar{g} = \frac{1}{C}\sum_{c=1}^C g_c$. La GRN remet chaque canal à l'échelle selon sa réponse relative au moyen d'une transformation affine apprenable assortie d'un résidu :
   $$\mathrm{GRN}(\mathbf{X})_c = \gamma_c \frac{g_c}{\bar{g} + \epsilon} \mathbf{X}_c + \beta_c + \mathbf{X}_c,$$
   où $\epsilon = 10^{-6}$ et $\boldsymbol{\gamma}, \boldsymbol{\beta}$ sont initialisés à zéro afin que la GRN débute comme l'identité. Implémentez la GRN en quelques lignes de code, insérez-la dans `ConvNeXtBlock` à la place de l'échelle de couche et comparez l'exactitude de validation obtenue avec la recette du :numref:`tab_convnext_local`.
   :exlabel:`ex_convnext-global-response-normalization`

<!--en:efc082d2-->
1. [code] **Balayage de la taille du noyau par canal.** ● Avec la recette du :numref:`tab_convnext_local`, entraînez `ConvNeXt` pour des noyaux par canal de tailles $3 \times 3$, $7 \times 7$ et $11 \times 11$ (remplissages 1, 3 et 5) et comparez le nombre de paramètres, les multiplications-additions, le temps réel par époque et l'exactitude de validation. Pourquoi le temps réel par époque augmente-t-il beaucoup plus vite entre $7 \times 7$ et $11 \times 11$ que ne le laisserait penser le nombre total de multiplications-additions ?

<!--en:f083bf2d-->
1. [code] **Ablation croisée 2×2 entre architecture et recette.** ● La première et la dernière ligne du :numref:`tab_convnext_local` comparent `CompactResNet18` et `ModernConvNeXt` sous la recette moderne combinant AdamW, Mixup et lissage des étiquettes. Complétez le carré d'ablation $2 \times 2$ en entraînant ces deux architectures sous la recette A de la :numref:`sec_training_recipes` (SGD avec momentum, décroissance par paliers, sans Mixup ni lissage des étiquettes, en réajustant le taux d'apprentissage de crête). La recette d'entraînement moderne améliore-t-elle également les deux architectures ?

<!--en:edb361f4-->
[Discussions](https://d2l.discourse.group/t/36762)

<!--en:839b6fcc-->
ConvNeXt : moderniser un ResNet pas à pas<br>**ablation contrôlée face à Swin-T · conv. par canal $7\times 7$ + goulot inversé $4\times$ · GELU et LayerNorm uniques · piège du découpage en patchs**

<!--en:a413214a-->
::: {.slide title="L'auto-attention a-t-elle rendu les réseaux convolutifs obsolètes en 2021 ?"}

<!--en:b8129b07-->
[Motivation et défi de Swin-T]{.kicker}

<!--en:745bfbf6-->
- **Le défi Swin-T de 2021 :** Swin-T ($4.5\textrm{G}$ de MAC) atteignait **$81.3\%$** en top-1 sur ImageNet face à **$76.1\%$** pour le ResNet-50 de 2015.

<!--en:aa02b7da-->
- **Variables confondues :** Swin-T modifiait aussi la recette AdamW à 300 époques, la répartition des étapes, le module d'entrée, la géométrie du goulot et la normalisation.

<!--en:b0d0a715-->
- **ConvNeXt (Liu et al., 2022) :** moderniser ResNet-50 pas à pas permet d'atteindre **$82.0\%$** avec *zéro couche d'attention*.

<!--en:18e6e279-->
::: {.slide title="La feuille de route de modernisation ConvNeXt en onze étapes"}

<!--en:df528262-->
[Ablation cumulative sur ImageNet]{.kicker}

<!--en:b2d2e4e6-->
- **Étape 1 – Recette moderne sur 300 époques (+2,7 %) :** porte un ResNet-50 inchangé de $76.1\% \to 78.8\%$ (46 % du gain total).

<!--en:a72818cf-->
- **Étapes 2–6 – Macro-architecture et goulot inversé $7 \times 7$ (+1,8 %) :** étapes $(3,3,9,3)$, entrée en patchs $4 \times 4_{s4}$, conv. par canal $7 \times 7$ en tête d'un goulot inversé $4\times$ ($80.6\%$).

<!--en:ce2447a8-->
- **Étapes 7–11 – Hygiène interne (+1,4 %) :** 1 GELU, 1 LayerNorm, échelle de couche et sous-échantillonneurs $2 \times 2_{s2}$ séparés (**$82.0\%$**).

<!--en:70abae3c-->
::: {.slide title="Conception globale : recette, étapes 1:1:3:1 et entrée en patchs"}

<!--en:971aa8b6-->
[Étapes 1–3 : structure globale]{.kicker}

<!--en:8e16de5b-->
- **Rapport des étapes $(3,4,6,3) \to (3,3,9,3)$ (+0,6 %) :** concentre 50 % des blocs dans l'étape 3 (résolution $14 \times 14$).

<!--en:5433ef7d-->
- **Module d'entrée en patchs (+0,1 % sur $224^2$) :** remplace $7 \times 7_{s2}$ recouvrant + MaxPool par une conv. non recouvrante $4 \times 4$ de pas 4 (identique au plongement de patchs d'un ViT, bien que trop grossière sur des vignettes $64 \times 64$).

<!--en:0c3eb298-->
::: {.slide title="Géométrie du bloc : conv. par canal + 1×1 en miroir des transformeurs"}

<!--en:c3eba31e-->
[Étapes 4–6 : factorisation et noyaux 7×7]{.kicker}

<!--en:90679531-->
- **Placer la convolution par canal en tête :** positionner $\textrm{DWConv}_{7\times 7}$ *avant* l'expansion $c \to 4c$ filtre $c$ canaux au lieu de $4c$ ($49c$ contre $196c$ MAC/pixel).

<!--en:629e58bd-->
- **Un grand noyau spatial pour $<6\%$ des MAC du bloc :** le coût du bloc vaut $49c + 8c^2$ par pixel ; à $c=96$, le filtre spatial $7 \times 7$ ne pèse que **$6.0\%$** des MAC du bloc ($1.6\%$ à $c=384$).

<!--en:6d4d09ac-->
::: {.slide title="Conception locale : pourquoi moins d'activations et de normalisations gagnent"}

<!--en:c52f312f-->
[Étapes 7–11 : hygiène du bloc]{.kicker}

<!--en:7f3fd738-->
La comparaison du goulot d'étranglement de ResNet-50 et du bloc ConvNeXt montre comment l'élimination des activations et normalisations redondantes fait gagner $+1.4$ point d'exactitude :

<!--en:92a62e2a-->
- **Une seule GELU par bloc ($+0.7\%$) :** un ResNet classique place une ReLU après chaque conv. (3 par bloc). Ne garder qu'une *unique* GELU entre les deux couches $1\times 1$ (comme dans un MLP de transformeur) produit le plus grand gain local de la feuille de route.

<!--en:7b1301e4-->
- **Une seule LayerNorm par bloc ($+0.2\%$) :** conserve une unique `LayerNorm` par pixel sur les canaux juste après la conv. par canal $7\times 7$.

<!--en:2901ed94-->
- **Échelle de couche $\boldsymbol{\gamma} \in \mathbb{R}^c$ (init. $10^{-6}$) :** multiplie la branche résiduelle avant l'addition afin que les blocs profonds démarrent près de l'identité.

<!--en:8de6e316-->
::: {.slide title="Sous-échantillonnage séparé et architecture complète ConvNeXt-T"}

<!--en:ca6f2a60-->
[Topologie complète du réseau]{.kicker}

<!--en:c2f554c2-->
Tandis que ResNet sous-échantillonne *à l'intérieur* du premier bloc résiduel de chaque étape par une conv. de pas 2, ConvNeXt insère des couches dédiées de fusion de patchs $\textrm{LayerNorm} + 2\times 2\text{ stride-2 conv}$ *entre* les étapes ($+0.5\%$) :

<!--en:92f8dd11-->
- **Aucun pooling dans le corps :** le sous-échantillonnage repose entièrement sur des convolutions non recouvrantes de pas 4 (module d'entrée $4\times 4$) et de pas 2 ($2\times 2$ inter-étapes).

<!--en:07569a9f-->
- **Normalisations stabilisatrices :** placer `LayerNorm` avant chaque conv. $2\times 2$ de pas 2, après le module d'entrée et après le pooling global par moyenne évite les sauts d'échelle lors de la fusion spatiale des jetons.

<!--en:aef0235d-->
- **Score final sur ImageNet :** **82,0 %** (82,1 % avec EMA ajustée), devant les 81,3 % de Swin-T à FLOP égaux et avec un débit supérieur.

<!--en:9525227f-->
::: {.slide title="Implémenter le bloc ConvNeXt"}

<!--en:a4fbb6b9-->
[Implémentation en code]{.kicker}

<!--en:79705590-->
::: {.slide title="Assembler la classe complète ConvNeXt"}

<!--en:7fd9e4ea-->
[Implémentation du réseau complet]{.kicker}

<!--en:cdf6505c-->
`ConvNeXt` sous-échantillonne entre les étapes et fait croître linéairement la probabilité d'abandon de branche d'un bloc à l'autre :

<!--en:979e2f41-->
::: {.slide title="Vérifier les formes et le nombre de paramètres de ConvNeXt-Atto"}

<!--en:bfee07a2-->
[Vérification de cohérence : 3 376 450 paramètres]{.kicker}

<!--en:48f0018e-->
- **Pyramide Atto compacte :** les profondeurs $(2, 2, 6, 2)$ et les largeurs $(40, 80, 160, 320)$ totalisent $3.38\textrm{M}$ de paramètres ($1/3$ de ResNet-18).

<!--en:cfd6719c-->
::: {.slide title="La classe mixin partagée ModernRecipe pour une ablation équitable"}

<!--en:d4c97741-->
[Protocole d'entraînement contrôlé]{.kicker}

<!--en:442240ba-->
`ModernRecipe` fixe l'optimiseur et la régularisation à chaque étape de la feuille de route :

<!--en:52dc538f-->
::: {.slide title="Ablation contrôlée en trois étapes sur Fashion-MNIST en 64×64"}

<!--en:5b3f4289-->
[Feuille de route locale de modernisation]{.kicker}

<!--en:526101a8-->
Avec `ModernRecipe` fixé, trois étapes transforment un `CompactResNet18` de même taille en `ConvNeXt` :

<!--en:7baaece1-->
::: {.slide title="Quand les choix calibrés sur ImageNet pénalisent les petites images"}

<!--en:793b88f8-->
[Résultats d'ablation et piège de résolution]{.kicker}

<!--en:958965a4-->
- **Égalité du corps + LN à $\approx 94.0\%$ :** égale `CompactResNet18` tant que le module d'entrée recouvrant est conservé.

<!--en:b531a4ca-->
- **Piège du découpage en patchs ($\approx -2$ points) :** le module d'entrée non recouvrant $4 \times 4_{s4}$ est trop grossier sur des vignettes $64 \times 64$.

<!--en:32e76c34-->
::: {.slide title="Perspectives : préentraînement masqué et normalisation globale de réponse"}

<!--en:638a8d0c-->
[ConvNeXt V2 et questions ouvertes]{.kicker}

<!--en:b8c74fb7-->
- **Préentraînement MAE creux :** des convolutions creuses sur sous-variété empêchent la diffusion des zéros hors des zones masquées.

<!--en:79e05660-->
- **Global Response Norm (GRN) :** normalise les normes L2 par canal $g_c = \|\mathbf{X}_c\|_2$ par rapport à leur moyenne de couche $\bar{g}$ pour éviter l'effondrement ou l'extinction de canaux.

<!--en:a17b64a1-->
::: {.slide title="Vérification des acquis : FLOP du bloc, paramètres et échelle de couche"}

<!--en:26a317d8-->
[Vérification des acquis]{.kicker}

<!--en:fef1ccdc-->
- **1. Répartition des MAC du bloc ($c=96$) :** la conv. par canal $7 \times 7$ coûte $49c = 4{,}704$ MAC/px (**seulement 6,0 %**) face à $8c^2 = 73{,}728$ pour les deux couches $1 \times 1$.

<!--en:28079747-->
- **2. Pourquoi placer la conv. par canal en tête :** filtrer $c$ canaux au lieu de $4c$ économise un facteur $4\times$ ($49c$ face à $196c$).

<!--en:ec52d9fe-->
- **3. LayerScale et DropPath :** LayerScale ($\gamma_0 = 10^{-6}$) est un multiplicateur déterministe conservé à l'évaluation ; DropPath est une porte aléatoire désactivée ($b \equiv 1$) à l'évaluation.

<!--en:b818de07-->
::: {.slide title="Résumé : points clés à retenir sur ConvNeXt"}

<!--en:d018528e-->
[Résumé]{.kicker}

<!--en:aca28f12-->
| Axe de conception | ResNet-50 classique (2015) | ConvNeXt-T modernisé (2022) | Impact sur ImageNet et principe |

<!--en:fa318c3e-->
| **Recette d'entraînement** | 90 ép., SGD + paliers, recadrages/miroirs | 300 ép., AdamW, Mixup/CutMix, lissage, EMA | **$+2.7\%$** ($76.1\% \to 78.8\%$) ; représente près de la moitié de l'écart avec ViT |

<!--en:c3a556f1-->
| **Étapes et module d'entrée** | Étapes $(3, 4, 6, 3)$ ; $7\times 7_{s2}$ + max-pooling | Étapes $(3, 3, 9, 3)$ ; conv. en patchs $4\times 4_{s4}$ | **$+0.7\%$** sur ImageNet en $224^2$ (mais $4\times 4_{s4}$ perd $\approx 2\%$ sur des vignettes $64^2$) |

<!--en:7cb7faf6-->
| **Mélange spatial et par canal** | $3\times 3$ dense dans un goulot comprimé $4\times$ | Conv. par canal $7\times 7$ en tête + goulot inversé $4\times$ | **$+1.1\%$** ; le coût par canal $49c$ pèse $\approx 6\%$ des $49c + 8c^2$ MAC du bloc à $c=96$ |

<!--en:d29f0747-->
| **Activations et normalisations** | 3 ReLU et 3 BatchNorm par bloc | **1 GELU** et **1 LayerNorm par pixel** par bloc | **$+0.9\%$** ; retirer 2 non-linéarités par bloc apporte $+0.7\%$ à lui seul |

<!--en:9cdffe32-->
| **Sous-échantillonnage et échelle** | Conv. de pas 2 dans le bloc 1 de l'étape | Conv. séparée $\textrm{LN} + 2\times 2_{s2}$ ; échelle $\boldsymbol{\gamma}=10^{-6}$ | **$+0.5\%$** (atteignant **$82.0\%$** face aux $81.3\%$ de Swin-T sans attention) |
