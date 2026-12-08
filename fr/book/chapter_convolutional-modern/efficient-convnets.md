<!--en:d1b764e3-->
# Réseaux convolutifs efficaces

<!--en:a3a1ebfa-->
Les architectures étudiées jusqu'ici ont été conçues pour occuper la tête des classements académiques d'exactitude à l'aide de GPU de centres de données. En déploiement réel, toutefois, d'innombrables réseaux convolutifs s'exécutent sur des téléphones, des caméras intelligentes, des véhicules autonomes et des cartes embarquées où la latence, l'empreinte mémoire et la consommation de batterie constituent des budgets stricts : un modèle qui dépasse son budget ne peut tout simplement pas être mis en production, quelle que soit son exactitude sur banc d'essai. Songeons à un téléphone classant en temps réel les images de sa caméra. VGG-16 exige 15,3 milliards de multiplications-additions pour une seule image $224 \times 224$, ce qui, à 30 images par seconde, représente 460 milliards de multiplications-additions chaque seconde, tandis que ses 138 millions de paramètres en simple précision occupent 550 Mo de mémoire vive aux côtés de toutes les autres applications de l'appareil. Comment réduire le coût d'un réseau convolutif d'un ordre de grandeur, et quel compromis sur l'exactitude cela implique-t-il ?

<!--en:c3fd22ce-->
Dans cette section, nous explorons trois grandes idées à la base de la conception de réseaux convolutifs efficaces. La *factorisation* décompose chaque convolution dense en un léger filtre spatial par canal associé à un mélangeur de canaux $1 \times 1$. La *mise à l'échelle et la recherche* fixent un bloc élémentaire performant et optimisent systématiquement la profondeur des étapes, leur largeur et la résolution d'entrée. La *reparamétrisation structurelle* entraîne une architecture multi-branches facile à optimiser, puis fusionne algébriquement ces branches en une unique convolution rapide pour le déploiement. Chemin faisant, nous évaluons directement la factorisation tant en exactitude qu'en temps réel, et dégageons une leçon salutaire : le nombre théorique de multiplications-additions reflète rarement toute la réalité de la vitesse d'exécution, et l'avantage de la factorisation par rapport au simple rétrécissement d'un modèle dense dépend fortement de l'échelle de la tâche.

<!--en:df769c4e-->
## Réseaux séparables par canal

<!--en:76f7fabc-->
Comme les convolutions spatiales denses absorbent l'essentiel du calcul arithmétique d'un réseau convolutif, la voie la plus directe vers l'efficacité consiste à factoriser la couche convolutive elle-même.

<!--en:03abecf8-->
### Convolutions séparables par canal

<!--en:0423d65d-->
Le coût d'une convolution dense standard croît en $c_\textrm{i} c_\textrm{o}$ parce que chaque canal de sortie lit chaque canal d'entrée à travers son propre filtre spatial. À la :numref:`subsec_resnext`, la convolution groupée de ResNeXt a rompu ce couplage complet en partitionnant les canaux en $g$ groupes disjoints, limitant chaque groupe de sortie au groupe d'entrée correspondant et divisant ainsi par $g$ tant les poids que les multiplications-additions. Comme l'illustre la :numref:`fig_conv_groups`, ce regroupement transforme la matrice dense de connectivité entre canaux en une structure diagonale par blocs.

<!--en:644d83f5-->
![Canaux d'entrée lus par chaque canal de sortie, pour 8 canaux d'entrée et 8 canaux de sortie. Chaque case grisée représente un noyau $k_\textrm{h}\times k_\textrm{w}$ ; $g$ groupes n'en conservent qu'une fraction $1/g$.](../img/conv-groups.svg)

<!--en:768dd916-->
Poussons maintenant ce regroupement jusqu'à sa limite extrême : $g = c_\textrm{i} = c_\textrm{o}$, de sorte que chaque groupe ne contient plus qu'un seul canal. Cette *convolution par canal* (depthwise convolution) applique indépendamment un filtre spatial $k\times k$ à chaque canal d'entrée sans aucun mélange entre canaux : le complément exact d'une convolution $1\times 1$ (:numref:`subsec_1x1`), qui mélange tous les canaux en chaque pixel sans aucune interaction spatiale. Enchaîner une convolution par canal $k\times k$ et une *convolution ponctuelle* (pointwise convolution) $1\times 1$ rétablit à la fois le filtrage spatial et le mélange des canaux en deux étapes peu coûteuses, formant une *convolution séparable par canal* (depthwise-separable convolution) :cite:`chollet2017xception,howard2017mobilenet`. La :numref:`fig_conv_depthwise` met en regard cette factorisation en deux étapes et la convolution dense qu'elle remplace.

<!--en:67555a41-->
![Trois canaux d'entrée et trois canaux de sortie avec des noyaux $3\times 3$. En haut : une convolution dense, où chaque canal de sortie lit chaque canal d'entrée à travers son propre empilement de noyaux. En bas : une convolution par canal filtre chaque canal séparément, une seule fois pour tous les canaux de sortie, puis une convolution ponctuelle mélange les canaux au moyen d'un empilement de noyaux $1\times 1$ par canal de sortie.](../img/arch-conv-depthwise.svg)

<!--en:43a201dd-->
Quantifions l'économie réalisée. Pour une sortie de taille $h\times w$ et un noyau $k\times k$, une convolution dense exige $hw\cdot c_\textrm{i} c_\textrm{o} k^2$ multiplications-additions, tandis que la paire séparable par canal requiert $hw\cdot c_\textrm{i} k^2$ opérations pour le filtrage spatial plus $hw\cdot c_\textrm{i} c_\textrm{o}$ pour le mélange ponctuel. Leur rapport vaut

<!--en:b265e527-->
et exactement le même rapport s'applique au nombre de paramètres. Dans la :numref:`fig_conv_depthwise` ($c_\textrm{i} = c_\textrm{o} = k = 3$), la couche dense emploie $3 \cdot 27 = 81$ poids contre $27 + 9 = 36$ pour la paire séparable (rapport $1/3 + 1/9 = 4/9$). Ajouter un canal de sortie supplémentaire coûte 27 nouveaux poids dans la couche dense contre seulement 3 dans la couche séparable. Dès que $c_\textrm{o}$ est grand et $k = 3$, ce rapport tend vers $1/9$, soit une réduction d'un facteur presque neuf tant en poids qu'en opérations arithmétiques.

<!--en:363f2411-->
Bien entendu, cette économie n'est pas gratuite : elle découle d'une contrainte structurelle imposée au tenseur de filtres effectif. Comme la paire séparable applique un unique filtre spatial $\mathbf{D}_c$ au canal d'entrée $c$ puis combine linéairement ces cartes filtrées à l'aide de poids ponctuels scalaires $P_{o,c}$, elle équivaut à une convolution dense dont les noyaux sont contraints à la forme factorisée $\mathbf{K}_{o,c} = P_{o,c}\,\mathbf{D}_c$. Tous les canaux de sortie doivent partager le même filtre spatial sur le canal d'entrée $c$ (à un facteur scalaire près), alors qu'une convolution dense peut apprendre un filtre $k\times k$ indépendant quelconque pour chaque couple $(o, c)$. Les réseaux efficaces acceptent cette restriction de rang 1 et réinvestissent le budget libéré dans des étapes plus profondes ou plus larges.

<!--en:d08249f7-->
Vérifions ce rapport de paramètres en code sur une couche $3\times 3$ sans biais projetant 128 canaux sur 128 canaux, où l':eqref:`eq_depthwise_sep_ratio` prédit un facteur de réduction égal à $(1/128 + 1/9)^{-1} \approx 8.4$.

<!--en:d3afba07-->
Les couches Keras reçoivent des entrées avec les canaux en dernier ; `X` ci-dessous a donc pour forme $(1, 32, 32, c_\textrm{i})$.

<!--en:b1dd828c-->
Les couches Flax reçoivent des entrées avec les canaux en dernier ; `X` ci-dessous a donc pour forme $(1, 32, 32, c_\textrm{i})$.

<!--en:9f0aa01c-->
La couche dense utilise 147 456 poids contre 17 536 pour la paire séparable, soit exactement une réduction d'un facteur $8.4\times$.

<!--en:55a23717-->
Dans Gluon, `groups=c_i` transforme `nn.Conv2D` en une convolution par canal.

<!--en:46aab459-->
Dans PyTorch, `groups=c_i` transforme `nn.Conv2d` en une convolution par canal ; toute valeur de `groups` qui divise les deux nombres de canaux donne une convolution groupée.

<!--en:02da8b14-->
Keras dispose d'une couche dédiée `DepthwiseConv2D` ; les convolutions groupées utilisent l'argument `groups` de `Conv2D`.

<!--en:87f5ad0a-->
Dans Flax, `feature_group_count=c_i` transforme `nnx.Conv` en une convolution par canal ; il s'agit du nombre de groupes $g$.

<!--en:692d2590-->
### MobileNet

<!--en:2e418b6b-->
*MobileNet* :cite:`howard2017mobilenet` a passé les convolutions séparables par canal à l'échelle d'une architecture dorsale complète adaptée au mobile. Après une unique convolution dense d'entrée, chaque couche utilise le bloc de la :numref:`fig_dws_block` : une convolution par canal $3 \times 3$ suivie d'une convolution ponctuelle $1 \times 1$, chacune associée à une normalisation par lots et à une activation ReLU. Le sous-échantillonnage spatial est pris en charge directement par des convolutions par canal de pas 2 (évitant des couches de pooling séparées), et le modèle se termine par le pooling global par moyenne de NiN suivi d'une unique couche linéaire (:numref:`sec_nin`). Le gain sur ImageNet fut spectaculaire : MobileNet s'est approché à moins d'un point de pourcentage de VGG-16 (70,6 % contre 71,5 % d'exactitude top-1) avec seulement 0,57 milliard de multiplications-additions et 4,2 millions de paramètres, soit $27\times$ moins de calculs et $33\times$ moins de paramètres.

<!--en:7d025d59-->
![Un bloc séparable par canal allant de $c_\textrm{i}$ à $c_\textrm{o}$ canaux. La convolution par canal $3 \times 3$ filtre chaque canal d'entrée séparément ; la convolution ponctuelle $1 \times 1$ mélange les canaux en chaque position ; une normalisation par lots et une activation ReLU suivent chaque convolution.](../img/arch-dws-block.svg)

<!--en:4e6314e8-->
### Le goulot d'étranglement inversé

<!--en:8f1af9d0-->
Rappelons qu'un goulot d'étranglement classique de ResNet ou ResNeXt (:numref:`subsec_resnext`) *comprime* les canaux avant son filtre spatial : une couche $1 \times 1$ resserre une représentation large dans un sous-espace étroit afin que la coûteuse convolution dense $3 \times 3$ reste abordable, puis une seconde couche $1 \times 1$ rétablit la largeur initiale. Lorsque la couche $3 \times 3$ opère *par canal*, toutefois, cette logique s'inverse complètement. Une convolution par canal reste peu coûteuse même sur de larges cartes de caractéristiques et, comme elle n'apprend qu'un seul filtre spatial par canal, elle gagne au contraire à s'exécuter à grande largeur.

<!--en:a8fa9a28-->
*MobileNetV2* :cite:`sandler2018mobilenetv2` *inverse* donc le goulot d'étranglement. La voie résiduelle principale reste étroite (disons 24 canaux) ; à l'intérieur du bloc, une expansion $1 \times 1$ la multiplie par six pour la porter à 144 canaux, une convolution par canal $3 \times 3$ filtre cet espace élargi, puis une projection linéaire $1 \times 1$ la ramène à 24 canaux. Point essentiel, cette projection finale omet l'activation ReLU : appliquer une ReLU à un goulot très étroit annule les coordonnées négatives et détruit irrémédiablement de l'information que les couches ultérieures ne peuvent plus récupérer. La :numref:`fig_inverted_bottleneck` met côte à côte le goulot d'étranglement standard et le goulot d'étranglement inversé.

<!--en:e017f202-->
![Un bloc goulot d'étranglement de ResNet (à gauche) et un goulot d'étranglement inversé de MobileNetV2 (à droite) ; l'entrée se trouve en bas. Le goulot standard resserre 256 canaux à 64 pour une convolution dense $3 \times 3$ avant de les réélargir. Le goulot inversé élargit 24 canaux à 144 pour une convolution par canal $3 \times 3$, qui apprend un filtre par canal, puis reprojette vers 24 sans ReLU ; la connexion résiduelle relie les extrémités étroites.](../img/arch-inverted-bottleneck.svg)

<!--en:9fe940b3-->
Comme le raccourci résiduel relie les extrémités étroites plutôt que les intérieurs élargis, seuls des tenseurs compacts persistent en mémoire entre les blocs : un atout majeur sur les processeurs mobiles, où la mémoire vive disponible pour les activations est souvent plus contrainte que la mémoire flash stockant les poids. Nous retrouverons exactement cette géométrie de goulot d'étranglement inversé (avec un noyau par canal élargi à $7 \times 7$ déplacé en tête du bloc) dans ConvNeXt (:numref:`sec_convnext`).

<!--en:2137ad92-->
### Un Mini-MobileNet

<!--en:92cf26f6-->
Pour tester directement la factorisation séparable par canal sur Fashion-MNIST, nous construisons un réseau compact de style MobileNetV1 fondé sur le bloc épuré de la :numref:`fig_dws_block`, afin que la factorisation elle-même demeure au premier plan. Comme chaque convolution est suivie d'une normalisation par lots, toutes les convolutions omettent leurs biais, et tous les poids convolutifs et linéaires utilisent l'initialisation de He (:numref:`sec_numerical_stability`).

<!--en:27895821-->
Comme dans VGG (:numref:`sec_vgg`), l'architecture est décrite sobrement par une liste de couples `(out_channels, stride)`. Un module d'entrée $3 \times 3$ de pas 2 porte l'entrée monocanal à 32 canaux à demi-résolution ; sept blocs séparables par canal doublent ensuite les canaux et divisent trois fois par deux la résolution spatiale ; enfin, un pooling global par moyenne et une tête linéaire émettent les dix logits de classes.

<!--en:2ce722e9-->
Nous faisons également évoluer ici l'optimiseur vers la SGD avec un momentum de 0,9 qui accumule une moyenne mobile pondérée exponentiellement des gradients passés de sorte que la taille de pas effective peut atteindre jusqu'à dix fois celle d'un pas de SGD simple au même taux d'apprentissage (:numref:`sec_momentum`). En raison de ce changement d'optimiseur, il ne faut pas comparer directement les exactitudes brutes obtenues ici à celles des exécutions de ResNet-18 en SGD simple de la :numref:`sec_resnet`. Comme précédemment, le taux d'apprentissage décroît régulièrement vers zéro selon un demi-cosinus (:numref:`sec_alexnet`) sur l'ensemble des `num_steps` itérations d'entraînement (4690 mini-lots pour 10 époques), en utilisant ici le planificateur cosinus intégré de chaque framework sans échauffement.

<!--en:ba2d0b68-->
Comptons les paramètres entraînables de `MiniMobileNet` et comparons-les à un équivalent dense ; nous enregistrons `num_params` dans `d2l` afin de le réutiliser dans les sections suivantes.

<!--en:3fc40ed4-->
`MiniMobileNet` compte 542 474 paramètres entraînables. Remplacer chaque bloc séparable par une convolution dense ordinaire $3 \times 3$ entre les mêmes largeurs exigerait $9 \sum_l c_{\textrm{i},l}\, c_{\textrm{o},l} = 4{,}663{,}296$ poids dans les sept blocs à eux seuls, soit $8.8\times$ les 530 528 poids de nos couches séparables, s'approchant du plafond asymptotique de $9\times$ lorsque la largeur atteint 512 canaux.

<!--en:99381c15-->
### Arithmétique, exactitude et temps d'exécution

<!--en:e9057bcb-->
Quelle part d'exactitude la factorisation cède-t-elle, et quel gain réel en temps d'exécution procure-t-elle ? Pour le savoir, nous construisons d'abord `VGGSmall`, un réseau dense de type VGG (:numref:`sec_vgg`) aligné sur le *nombre de paramètres* de `MiniMobileNet`. Comme chaque couche dense $3 \times 3$ utilise environ neuf fois plus de poids qu'un bloc séparable, l'alignement du budget de paramètres plafonne `VGGSmall` à 128 canaux là où `MiniMobileNet` monte à 512. Les deux modèles partagent la normalisation par lots, l'initialisation de He, une tête à pooling global par moyenne et exactement le même calendrier d'entraînement. Gardons à l'esprit qu'aligner le nombre de paramètres fait varier simultanément le type de couche et la largeur en canaux.

<!--en:42b473c7-->
Avant de lancer l'entraînement, dénombrons exactement les multiplications-additions sur des entrées $96 \times 96$. Avec un remplissage conservant la taille (« same ») et un pas $s$, une entrée $h \times h$ produit une carte de côté $\lceil h/s \rceil$, et une convolution groupée $k \times k$ à $g$ groupes coûte $k^2 c_\textrm{i} / g$ multiplications-additions par élément de sortie.

<!--en:9bb59df6-->
À nombre de paramètres égal, `VGGSmall` exécute pourtant 385 millions de multiplications-additions par image alors que `MiniMobileNet` n'en demande que 50 millions, soit $7.7\times$ moins d'opérations arithmétiques. Cet écart reflète *l'endroit* où chaque modèle place ses poids : `VGGSmall` applique des filtres denses sur des cartes de caractéristiques haute résolution allant de $96 \times 96$ à $24 \times 24$, tandis que près des trois quarts des poids de `MiniMobileNet` résident dans ses deux dernières couches ponctuelles agissant sur de petites grilles $6 \times 6$.

<!--en:f0b54cc4-->
Sur du matériel embarqué, toutefois, la comparaison décisive se fait à *volume de calcul égal*. Pour ramener `VGGSmall` aux 50 millions de multiplications-additions de `MiniMobileNet`, nous divisons chaque nombre de canaux par un facteur d'environ 2,8 pour passer à `(11, 23, 46, 46)` (`narrow` ci-dessus), ce qui ne laisse que 76 000 paramètres, soit un septième des poids de `MiniMobileNet`. Entraînons ces trois modèles pendant 10 époques sur Fashion-MNIST en $96 \times 96$.

<!--en:5877a09f-->
Le nombre d'opérations mesure l'arithmétique et non le temps écoulé. Pour observer comment les multiplications-additions se traduisent en latence réelle, nous chronométrons des passes avant d'inférence sur des lots de 128 images sur GPU, après une passe de préchauffage et en synchronisant le périphérique avant chaque lecture d'horloge (:numref:`subsec_async_dispatch`).

<!--en:65b3d15b-->
Le :numref:`tab_dws_vs_dense` résume le comportement des trois modèles sur des exécutions répétées, en indiquant l'exactitude de validation aux côtés de la latence de passe avant normalisée par rapport à `MiniMobileNet`.

<!--en:afc4bc70-->
:Comparaison de Mini-MobileNet avec un réseau dense de type VGG comptant environ le même nombre de paramètres et un réseau étroit comptant environ le même nombre de multiplications-additions (Fashion-MNIST en $96 \times 96$, 10 époques ; exactitude de validation et rapport de temps de passe avant sur des exécutions répétées).

<!--en:3f3239aa-->
| Modèle | Paramètres | Multiplications-additions | Exactitude de validation | Temps de passe avant |

<!--en:5accfe08-->
| Mini-MobileNet | 542 474 | 50,3 millions | 91–92 % | 1 |

<!--en:84a10f56-->
| Style VGG | 583 594 | 384,9 millions | 93,5–94 % | 2–3,5 |

<!--en:e0caa43a-->
| Style VGG, étroit | 75 854 | 49,1 millions | 93 % | 0,5–0,8 |

<!--en:a54a2084-->
Trois enseignements ressortent immédiatement du :numref:`tab_dws_vs_dense` :

<!--en:47dec844-->
1. **Aligner les paramètres ne revient pas à aligner le calcul :** autour de 550K paramètres, `VGGSmall` devance `MiniMobileNet` d'environ 2 points de pourcentage tout en effectuant $7.7\times$ plus de multiplications-additions (en conservant la pleine résolution $96 \times 96$ lors de sa première étape et en apprenant des noyaux denses sans contrainte).

<!--en:350d827e-->
2. **À calcul égal sur un petit jeu de données, rétrécir bat la factorisation :** ramener `VGGSmall` à 50M de multiplications-additions (`VGG-style, narrow`, 76K paramètres) surpasse `MiniMobileNet` d'environ 1 point *et* s'exécute plus vite. D'après l':eqref:`eq_depthwise_sep_ratio`, la factorisation par canal est surtout rentable pour un grand nombre de canaux (économisant un facteur $5\times$ à $c = 11$ contre près de $9\times$ à $c = 512$) ; Fashion-MNIST à 10 classes tient aisément dans d'étroites couches denses, tandis qu'ImageNet à 1000 classes exige de larges étapes où le rétrécissement d'un réseau convolutif dense bride sa capacité.

<!--en:1e9eb4dd-->
3. **Les multiplications-additions sont un indicateur imparfait de la latence réelle sur GPU :** une réduction arithmétique d'un facteur $7.7\times$ ne procure qu'une accélération de $2\text{--}3.5\times$, car une couche dense $3 \times 3$ effectue $9c_\textrm{o}$ multiplications-additions par lecture d'entrée (forte intensité arithmétique), tandis qu'une couche par canal $3 \times 3$ n'en effectue que 9 par lecture d'entrée, laissant le GPU limité par la bande passante mémoire.

<!--en:cd448cb3-->
## Mise à l'échelle et recherche d'architecture

<!--en:a3ca54f7-->
MobileNet fixe un bloc élémentaire efficace et choisit à la main les largeurs de ses étapes. Deux questions naturelles s'ensuivent : comment faire croître une architecture de base lorsque davantage de puissance de calcul devient disponible, et une optimisation automatisée peut-elle choisir les largeurs, profondeurs et résolutions des étapes mieux que des essais et erreurs humains ?

<!--en:af2c2a66-->
### Mise à l'échelle composée

<!--en:be09a483-->
Dénombrer les opérations clarifie aussitôt la question du passage à l'échelle : le coût arithmétique d'un réseau convolutif croît linéairement avec la profondeur, quadratiquement avec le nombre de canaux (via $c_\textrm{i} c_\textrm{o}$) et quadratiquement avec la résolution d'entrée (via $hw$). Pousser isolément une seule de ces dimensions se heurte vite à des rendements décroissants : un modèle très profond sur de minuscules vignettes manque de détails fins à analyser, tandis que des images haute résolution réclament davantage de couches pour que les champs récepteurs couvrent les grands objets. La *mise à l'échelle composée* (compound scaling) :cite:`tan2019efficientnet` fait croître de concert ces trois dimensions : chaque cran multiplie la profondeur par 1,2 ; la largeur par 1,1 et la résolution par 1,15 (doublant approximativement le volume total de calcul , puisque $1.2 \cdot 1.1^2 \cdot 1.15^2 \approx 1.92$). Un unique paramètre entier engendre dès lors toute une famille : trois crans produisent un réseau $1.7\times$ plus profond et $1.3\times$ plus large sur des images $1.5\times$ plus grandes, pour environ $7\times$ plus de calcul.

<!--en:2c425c8f-->
### Recherche d'architecture

<!--en:147c0036-->
Pour concevoir le réseau de base lui-même, EfficientNet a recouru à la *recherche d'architecture neuronale* (NAS) sur des empilements de blocs à goulot d'étranglement inversé, en optimisant un objectif arbitrant entre exactitude et nombre de multiplications-additions. Comme vient de le montrer notre mesure de latence GPU, optimiser des multiplications-additions théoriques peut induire en erreur sur du matériel réel. *EfficientNetV2* :cite:`tan2021efficientnetv2` a remplacé les multiplications-additions par la vitesse d'entraînement mesurée et le nombre de paramètres dans son objectif de recherche ; fait notable, la recherche a automatiquement remplacé les blocs par canal des premières étapes haute résolution par des convolutions denses standard $3 \times 3$, plus rapides sur les accélérateurs bien qu'elles effectuent davantage d'opérations arithmétiques. Dans les deux générations, l'ingénierie humaine a conçu les primitives fondamentales tandis que la recherche automatisée a réparti les largeurs, profondeurs et résolutions entre les étapes.

<!--en:64310170-->
### Portes de compression-excitation

<!--en:41fc5d22-->
Les blocs à goulot d'étranglement inversé sélectionnés par EfficientNet comportent un module léger supplémentaire placé juste après la convolution par canal : une porte de *compression-excitation* (squeeze-and-excitation, SE) :cite:`Hu.Shen.Sun.2018`. Alors qu'une convolution n'agrège l'information que sur une fenêtre spatiale locale, une porte SE permet au réseau de repondérer dynamiquement des canaux entiers de caractéristiques à partir du contexte global de l'image. Elle *comprime* chacun des $c$ canaux en un unique scalaire par pooling global par moyenne, fait passer ce résumé de dimension $c$ dans un minuscule MLP goulot d'étranglement à deux couches (largeur cachée $c/r$ avec ReLU, largeur de sortie $c$ avec sigmoïde, l'*excitation*), puis multiplie chaque canal de la carte de caractéristiques par sa porte prédite dans $(0, 1)$. Pour un rapport de réduction $r$, ce MLP n'ajoute qu'environ $2c^2/r$ paramètres et n'agit que sur un seul vecteur par image plutôt qu'en chaque pixel, ce qui rend son coût arithmétique négligeable. Sur le plan conceptuel, SE agit comme un mécanisme simple d'attention par canal, préfigurant les couches d'attention générales du :numref:`chap_attention`.

<!--en:b40dde8f-->
Comme les portes SE procurent des gains d'exactitude réguliers pour un coût de calcul quasi nul, on les retrouve partout dans MobileNetV3 et RegNetY (:numref:`sec_cnn-design`, où l'exercice :exref:`ex_cnn-design-regnety` ajoute SE à RegNet). L'implémentation d'un bloc SE ne tient qu'en quelques lignes : un pooling global, deux couches linéaires et une remise à l'échelle par canal.

<!--en:d04b00ef-->
Pour $c = 32$ et $r = 4$, le module SE n'ajoute que $2 \cdot 32^2 / 4 = 512$ poids et 40 biais tout en préservant exactement la forme du tenseur, ce qui permet de l'insérer sans effort dans n'importe quel bloc.

<!--en:3816b7ca-->
## Reparamétrisation structurelle

<!--en:f5df6932-->
### Le bloc RepVGG

<!--en:a63a231f-->
ResNet (:numref:`sec_resnet`) a établi que des blocs multi-branches dotés de raccourcis sont considérablement plus faciles à optimiser que de simples empilements séquentiels. Lors de l'inférence, toutefois, les branches parallèles induisent un réel surcoût système : chaque branche doit être lancée séparément et maintenue en mémoire jusqu'au point de sommation, ce qui abaisse le taux d'utilisation du matériel. À l'inverse, un simple empilement séquentiel de convolutions $3 \times 3$ est idéal pour les accélérateurs : un seul noyau dense hautement optimisé par couche et un unique tampon d'activations actif. *RepVGG* :cite:`ding2021repvgg` réunit le meilleur des deux mondes en découplant la topologie d'entraînement de la topologie d'inférence. Pendant l'entraînement, chaque couche additionne trois branches parallèles avant l'activation ReLU : une convolution $3 \times 3$, une convolution $1 \times 1$ et une branche identité, chacune munie de sa propre normalisation par lots (:numref:`fig_repvgg_reparam`). Une fois l'entraînement achevé, chaque branche est purement linéaire par rapport à son entrée, si bien que les trois se *fusionnent algébriquement en une seule convolution $3 \times 3$* qui calcule exactement la même fonction. Nous entraînons un réseau résiduel multi-branches et déployons un empilement VGG direct et rapide.

<!--en:224c6169-->
![Reparamétrisation structurelle. À l'entraînement, chaque couche RepVGG additionne trois branches : une convolution $3 \times 3$, une convolution $1 \times 1$ et une identité, chacune suivie d'une normalisation par lots. Pour l'inférence, ces branches sont repliées en une unique convolution $3 \times 3$ avec biais ; les deux réseaux calculent exactement la même fonction.](../img/arch-repvgg-reparam.svg)

<!--en:0eb460b2-->
### Fusion des branches

<!--en:cb473a65-->
Replier les trois branches en une seule convolution ne demande que trois opérations élémentaires d'algèbre linéaire. Premièrement, en mode d'inférence, la normalisation par lots est une transformation affine fixe par canal : soustraire la moyenne mobile $\mu_o$, diviser par $\sqrt{\sigma_o^2 + \epsilon}$, multiplier par $\gamma_o$ et ajouter $\beta_o$. Absorber directement cette transformation affine dans la convolution précédente de noyau $\mathbf{W}$ et de biais $b_o$ (indexés par le canal de sortie $o$) fournit un noyau et un biais fusionnés équivalents :

<!--en:cde7613e-->
Le noyau de chaque canal de sortie est simplement multiplié par son facteur de normalisation tandis que le biais fusionné absorbe tous les décalages indépendants de l'entrée (par exemple, $\gamma_o = 2$, $\sigma_o^2 + \epsilon = 16$, $\mu_o = 1$, $\beta_o = 1$ et $b_o = 0$ donnent $\hat{\mathbf{W}}_o = \mathbf{W}_o / 2$ et $\hat{b}_o = 1 - 0.5 = 0.5$). Comme les convolutions de `RepVGGBlock` ne portent pas de biais, `fuse_bn` ci-dessous implémente le cas $b_o = 0$. Remarquons que cette absorption de la normalisation par lots est tout à fait générale et systématiquement appliquée par les compilateurs d'inférence à toute paire `Conv + BN`.

<!--en:3a411048-->
Deuxièmement, nous exprimons les deux autres branches comme des convolutions $3 \times 3$ : un noyau $1 \times 1$ n'est autre qu'un noyau $3 \times 3$ entouré d'un remplissage par des zéros d'un pixel autour de son centre, et l'application identité est une convolution $3 \times 3$ dont le noyau $\mathbf{W}^{\textrm{id}}_{o,i}$ vaut 1 au coefficient central lorsque $i = o$ et 0 partout ailleurs. Troisièmement, par linéarité de la convolution, additionner les sorties de trois convolutions parallèles appliquées à la même entrée revient exactement à effectuer une unique convolution dont le noyau est la somme des trois noyaux repliés et dont le biais est la somme des trois biais repliés (:numref:`fig_repvgg_kernels`).

<!--en:888fb74f-->
![Noyaux d'un canal de sortie $o$ appliqués au canal d'entrée $i = o$, après absorption de la normalisation par lots dans chaque branche (valeurs illustratives ; après repliement, le coefficient central de l'identité vaut $\gamma_o/\sqrt{\sigma_o^2+\epsilon}$ et non 1). Le noyau $1 \times 1$ complété de zéros et le noyau identité ne sont non nuls qu'au centre, de sorte que le noyau fusionné ne diffère de la branche $3 \times 3$ qu'en cet emplacement. Pour $i \neq o$, le noyau identité est nul.](../img/arch-repvgg-kernels.svg)

<!--en:2359a2f7-->
Comme la fusion repose sur les statistiques mobiles du mode d'inférence, nous testons rigoureusement `fuse_block` : nous faisons d'abord passer plusieurs lots d'entraînement (de moyenne 1 et d'écart-type

<!--en:eefd35e9-->
2) à travers `RepVGGBlock` afin que ses statistiques mobiles s'écartent de 0 et 1, tirons aléatoirement $\gamma_o$ et $\beta_o$ pour solliciter chaque terme de l':eqref:`eq_bn_fold`, puis mesurons l'écart absolu maximal entre le bloc multi-branches en mode d'inférence et l'unique convolution fusionnée sur de nouvelles données.

<!--en:bb4f4ead-->
Sur les GPU NVIDIA récents, TensorFlow exécute par défaut les convolutions float32 au format TF32 à précision réduite (:numref:`sec_numerics`). Nous désactivons TF32 afin que la vérification mesure bien la fusion elle-même et non l'arrondi de la convolution.

<!--en:1dc72969-->
L'écart maximal est de l'ordre de $10^{-6}$ (le simple bruit d'arrondi en virgule flottante simple précision), confirmant une équivalence fonctionnelle exacte. Si le nombre de poids ne diminue que d'un dixième (de $10c^2$ à $9c^2$), l'exécution à l'inférence se simplifie radicalement : une unique convolution dense et un seul tenseur d'activations actif remplacent deux convolutions, trois normalisations, deux additions et trois tampons de caractéristiques simultanés.

<!--en:29e6fc49-->
### Quantification après fusion

<!--en:d7545c91-->
Le déploiement en conditions réelles introduit une subtilité importante qu'ignore l'algèbre exacte en virgule flottante. Pour économiser l'énergie et la bande passante mémoire, les accélérateurs embarqués quantifient couramment les poids et les activations sur des entiers 8 bits, projetant la plage dynamique de chaque tenseur sur seulement 256 niveaux uniformément espacés. Comme le noyau fusionné de RepVGG additionne trois branches normalisées indépendamment dont les échelles après repliement peuvent différer de plusieurs ordres de grandeur, les poids et activations fusionnés présentent souvent des distributions à queues lourdes mal représentées par 256 intervalles discrets. L'effet peut être catastrophique : une quantification naïve sur 8 bits après entraînement fait chuter un RepVGG-B0 fusionné de 75,1 % à 40,2 % d'exactitude top-1 sur ImageNet, alors qu'un ResNet standard ne perd qu'une fraction de point :cite:`chu2024qarepvgg`. Régulariser les échelles des branches pendant l'entraînement résout ce problème et laisse une leçon d'ingénierie essentielle : l'équivalence algébrique exacte en FP32 ne garantit nullement l'équivalence après quantification à faible précision.

<!--en:30ac03ff-->
## Résumé

<!--en:50fe9e47-->
Les réseaux convolutifs efficaces érigent la latence, la mémoire et la consommation d'énergie au rang d'objectifs de conception de premier ordre, au même titre que l'exactitude. Les convolutions séparables par canal dissocient le filtrage spatial du mélange des canaux, ramenant le coût d'une couche à une fraction $1/c_\textrm{o} + 1/k^2$ de celui d'une convolution dense, tandis que le goulot d'étranglement inversé de MobileNetV2 maintient une voie résiduelle étroite afin de minimiser le pic de mémoire des activations. Sur Fashion-MNIST, `MiniMobileNet` accuse un retard d'environ deux points sur un réseau dense à nombre de paramètres équivalent tout en effectuant $7.7\times$ moins de multiplications-additions, mais ne s'exécute que $2\text{--}3.5\times$ plus vite parce que les couches par canal de faible intensité arithmétique sont limitées par la bande passante mémoire ; de plus, rétrécir le réseau dense au même budget arithmétique surpasse `MiniMobileNet` à la fois en exactitude et en vitesse sur cette petite tâche. Au-delà de la factorisation des couches, la mise à l'échelle composée et la recherche d'architecture sensible à la latence répartissent la profondeur, la largeur et la résolution entre les étapes, les portes de compression-excitation ajoutent une repondération globale des canaux pour un coût arithmétique négligeable, et la reparamétrisation structurelle entraîne des blocs multi-branches qui se replient en de simples convolutions rapides au moment de l'inférence (avec des précautions nécessaires pour la quantification post-fusion). Après avoir étudié l'efficacité par conception manuelle et par recherche sur un modèle individuel, nous passons maintenant aux recettes d'entraînement, à la modernisation systématique de ResNet et aux espaces de conception d'architectures à l'échelle de populations.

<!--en:2294243a-->
## Exercices

<!--en:0e537f07-->
1. **Permutation des canaux entre groupes (ShuffleNet).** ● Des convolutions groupées peuvent être mélangées sans poids denses $1 \times 1$ :cite:`Zhang.Zhou.Lin.ea.2018`. Faites suivre une convolution groupée $k \times k$ ($c_\textrm{i} \to c_\textrm{o}$ canaux, $g$ groupes) d'une permutation fixe des $c_\textrm{o}$ canaux intermédiaires puis d'une seconde convolution groupée ($c_\textrm{o} \to c_\textrm{o}$, $g$ groupes). Trouvez la condition sur $g$ et $c_\textrm{o}$ sous laquelle une permutation permet à chaque canal de sortie de la seconde couche de dépendre de l'ensemble des $c_\textrm{i}$ canaux d'entrée, et construisez explicitement cette permutation.

<!--en:b8d1a2e9-->
1. [code] **Multiplicateur de largeur.** Ajoutez à `MiniMobileNet` un multiplicateur de largeur $m$ qui met à l'échelle le nombre de canaux de chaque étape d'un facteur $m$ :cite:`howard2017mobilenet`. Prédisez comment le nombre de paramètres et le nombre de multiplications-additions évoluent en fonction de $m$, puis vérifiez votre prédiction en $m = 0.5$ à l'aide de `num_params` et `mobilenet_macs`.
   :exlabel:`ex_efficient-convnets-width-multiplier`

<!--en:25356823-->
1. [code] **Repliement de la normalisation par lots avec biais.** Étendez `fuse_bn` au cas où la convolution précédente comporte un biais non nul $b_o$ à l'aide de l':eqref:`eq_bn_fold`, et vérifiez numériquement que la paire `Conv + BN` en mode inférence coïncide avec l'unique convolution repliée à $10^{-6}$ près. Pourquoi aucun couple fixe de noyau et de biais ne peut-il reproduire la sortie de `Conv + BN` lorsque la normalisation par lots fonctionne en mode *entraînement* ?

<!--en:9393b933-->
1. [code] **Le goulot d'étranglement inversé de MobileNetV2.** ● MobileNetV2 :cite:`sandler2018mobilenetv2` remplace le bloc de la :numref:`fig_dws_block` par un goulot d'étranglement inversé : une expansion $1 \times 1$ d'un facteur $t = 6$, une convolution par canal $3 \times 3$, une projection $1 \times 1$ *linéaire* (sans ReLU) et un raccourci résiduel chaque fois que les formes d'entrée et de sortie coïncident.
    1. Implémentez le bloc à goulot d'étranglement inversé avec $t = 6$ et remplacez par celui-ci les blocs de `MiniMobileNet`, en choisissant les largeurs des étapes de sorte que le nombre total de paramètres reste proche de 542 474. Entraînez ce réseau selon le protocole du :numref:`tab_dws_vs_dense` et comparez l'exactitude de validation ainsi que la latence de propagation avant à celles de `MiniMobileNet`.
    1. Ajoutez une ReLU après la projection finale $1 \times 1$, entraînez trois fois chacune des variantes linéaire et ReLU, et vérifiez si la projection linéaire surpasse la projection avec ReLU à cette échelle.
    1. Pour une entrée $96 \times 96$, dressez le tableau du nombre d'éléments dans le tenseur d'entrée, le tenseur de sortie et le tenseur intérieur étendu de chaque bloc. Expliquez pourquoi un moteur d'inférence qui fusionne ou découpe en tuiles l'expansion et le filtrage par canal, canal après canal, n'a jamais besoin de matérialiser l'intégralité du tenseur étendu en mémoire vive.

<!--en:0ed4abbf-->
1. [code] **Intensité arithmétique et taille du lot.** ● `MiniMobileNet` effectue $7.7\times$ moins de multiplications-additions que `VGGSmall`, et pourtant sa passe avant sur GPU dans le :numref:`tab_dws_vs_dense` n'est que $2\text{--}3.5\times$ plus rapide.
    1. Définissez l'intensité arithmétique d'une couche comme le quotient de ses multiplications-additions par le nombre total d'éléments tensoriels qu'elle lit et écrit (poids + activations d'entrée + activations de sortie). Calculez l'intensité arithmétique de la convolution par canal, de la convolution ponctuelle et d'une convolution dense $3 \times 3$ équivalente pour chaque étape de `MiniMobileNet`. Dans quelles étapes l'intensité arithmétique par canal est-elle la plus faible, et comment cela explique-t-il le fait qu'EfficientNetV2 :cite:`tan2021efficientnetv2` remplace les premières étapes par canal par des convolutions denses ?
    1. Mesurez `forward_ms` pour `MiniMobileNet` et `VGGSmall` pour des tailles du lot $B \in \{1, 16, 128, 512\}$ et tracez la latence par image en fonction de $B$. Comment leur rapport de vitesse évolue-t-il avec $B$, et pourquoi ?

<!--en:a8076f23-->
1. [code] **Entraînement et quantification des blocs RepVGG.** ● Pourquoi entraîner un `RepVGGBlock` à trois branches s'il fusionne en une seule convolution $3 \times 3$ au moment de l'inférence ?
    1. Étendez `RepVGGBlock` et `fuse_block` afin de prendre en charge les blocs de sous-échantillonnage de pas 2 qui modifient le nombre de canaux (en ne conservant que les branches $3 \times 3$ et $1 \times 1$ lorsque les formes d'entrée et de sortie diffèrent :cite:`ding2021repvgg`). Construisez un petit réseau convolutif composé de `RepVGGBlock` ainsi qu'un réseau convolutif simple apparié qui ne conserve que l'unique branche $3 \times 3$ pendant l'entraînement. Entraînez les deux modèles sur Fashion-MNIST, comparez leur convergence et vérifiez que la fusion du réseau RepVGG entraîné laisse son exactitude de validation inchangée.
    1. Repliez les normalisations par lots du réseau simple à l'aide de `fuse_bn`, puis quantifiez les poids des deux réseaux déployés en entiers sur 8 bits par mise à l'échelle symétrique par tenseur ($\hat{w} = s \cdot \mathrm{round}(w / s)$ avec $s = \max |w| / 127$). Comparez la perte d'exactitude du réseau RepVGG fusionné à celle du réseau simple et reliez ce constat à l'analyse de la distribution des poids menée par :citet:`chu2024qarepvgg`.

<!--en:2733dd2c-->
[Discussions](https://d2l.discourse.group/t/36760)

<!--en:1b9d3dea-->
Réseaux convolutifs efficaces<br>**factorisation séparable par canal · goulots inversés · FLOP et latence · mise à l'échelle composée · fusion RepVGG**

<!--en:58314379-->
::: {.slide title="Budgets embarqués stricts : pourquoi 15B de MAC ne sont pas déployables"}

<!--en:f0e670cc-->
[Motivation et contraintes de déploiement]{.kicker}

<!--en:62dd1f60-->
- **Centre de données face à l'embarqué :** VGG-16 exige $15.3\textrm{B}$ de MAC/image et $550\textrm{ MB}$ de poids fp32 ; MobileNetV1 atteint $70.6\%$ en top-1 sur ImageNet ($-0.9\%$) avec **$27\times$ moins de MAC** ($0.57\textrm{B}$) et **$33\times$ moins de poids** ($4.2\textrm{M}$).

<!--en:d96b6e16-->
- **Trois piliers :** factorisation séparable par canal, mise à l'échelle composée + portes SE et fusion de branches RepVGG entre entraînement et inférence.

<!--en:1b0f625e-->
::: {.slide title="Des convolutions groupées à la limite par canal"}

<!--en:7aedd311-->
[Matrice de connectivité des canaux]{.kicker}

<!--en:5e2de1a2-->
Une convolution standard $k \times k$ croît quadratiquement avec la largeur ($c_{\textrm{i}} c_{\textrm{o}} k^2$), car chaque canal de sortie convolue chaque canal d'entrée avec un filtre spatial indépendant :

<!--en:0b190196-->
- **Convolution groupée ($g$ groupes) :** partitionne les canaux en $g$ blocs disjoints $c_{\textrm{i}}/g \to c_{\textrm{o}}/g$, rendant la matrice de connectivité diagonale par blocs et réduisant poids et MAC à $c_{\textrm{i}} c_{\textrm{o}} k^2 / g$.

<!--en:7acb2031-->
- **La limite par canal ($g = c_{\textrm{i}} = c_{\textrm{o}}$) :** chaque groupe contient un **unique canal**. Chacun des $c_{\textrm{i}}$ canaux est filtré par son propre noyau dédié $k \times k$ ($c_{\textrm{i}} k^2$ poids) sans aucun mélange entre canaux.

<!--en:5149dafa-->
::: {.slide title="Convolutions séparables par canal : factoriser espace et canaux"}

<!--en:17304bef-->
[Factorisation en deux étapes]{.kicker}

<!--en:ad551ea1-->
Enchaîner un filtre spatial par canal $k \times k$ et un mélangeur ponctuel de canaux $1 \times 1$ décompose une convolution dense en deux étapes légères :

<!--en:fdb7b3a7-->
- **Étape 1 – Par canal ($k \times k$, $g = c_{\textrm{i}}$) :** filtre indépendamment les voisinages spatiaux dans chaque canal d'entrée : $h w c_{\textrm{i}} k^2$ multiplications-additions.

<!--en:415a4090-->
- **Étape 2 – Ponctuelle ($1 \times 1$, $c_{\textrm{i}} \to c_{\textrm{o}}$) :** combine linéairement les $c_{\textrm{i}}$ canaux filtrés en chaque pixel : $h w c_{\textrm{i}} c_{\textrm{o}}$ multiplications-additions.

<!--en:5f6baf27-->
- **Restriction expressive (factorisation de rang 1 du noyau) :** équivaut à contraindre chaque filtre dense $k\times k$ du couple $(o, c)$ à la forme factorisée $\mathbf{K}_{o,c} = P_{o,c}\,\mathbf{D}_c$.

<!--en:d87a183c-->
::: {.slide title="Rapport de FLOP et de paramètres d'une couche séparable par canal"}

<!--en:aefbeeb4-->
[Économies quantitatives]{.kicker}

<!--en:c70202d8-->
Diviser le coût séparable en deux étapes par le coût dense standard fournit le rapport exact de réduction pour les paramètres comme pour les multiplications-additions :

<!--en:1145c70e-->
- **Gain asymptotique en $k^2$ :** lorsque $c_{\textrm{o}} \gg k^2$, le terme $1/c_{\textrm{o}}$ devient négligeable et une couche séparable $3\times 3$ coûte **$\approx 1/9$** ($8\text{--}9\times$ moins cher) d'une couche dense $3\times 3$ ; une couche séparable $7\times 7$ (ConvNeXt) coûte $\approx 1/49$.

<!--en:d1fda345-->
- **Vérification pour $c_{\textrm{i}} = c_{\textrm{o}} = 128, k = 3$ :** $(1/128 + 1/9)^{-1} = 147{,}456 / 17{,}536 \approx \mathbf{8.41\times}$ moins de poids :

<!--en:177d1957-->
::: {.slide title="MobileNetV1 et le bloc séparable par canal"}

<!--en:9cb76810-->
[Architecture MobileNet]{.kicker}

<!--en:599b5ec7-->
MobileNetV1 remplace chaque couche convolutive standard après le module d'entrée par un bloc `Depthwise 3×3 -> BN -> ReLU -> Pointwise 1×1 -> BN -> ReLU` :

<!--en:ab3a7868-->
- **Sous-échantillonnage par canal à pas 2 :** fixer `stride=2` sur la convolution par canal $3\times 3$ divise la résolution par deux sans couche de pooling distincte.

<!--en:0e5df5cd-->
- **Mini-MobileNet sur Fashion-MNIST en $96\times 96$ :** un module d'entrée $3\times 3$ de pas 2 à 32 canaux suivi de 7 blocs séparables grimpant jusqu'à 512 canaux emploie **$542{,}474$ paramètres** (contre $4.66\text{M}$ de poids si ces 7 blocs étaient des convolutions denses $3\times 3$, soit une réduction de $8.8\times$).

<!--en:436878ba-->
::: {.slide title="Implémenter un bloc séparable par canal en code"}

<!--en:2e26dadc-->
[Bloc Mini-MobileNet]{.kicker}

<!--en:0a4ee8f1-->
Une convolution par canal $3\times 3$ (un filtre par canal), suivie d'un mélangeur ponctuel de canaux $1\times 1$ :

<!--en:74fbe6b0-->
::: {.slide title="Assembler Mini-MobileNet et compter ses paramètres"}

<!--en:e7d7882e-->
[Architecture complète Mini-MobileNet]{.kicker}

<!--en:76763efd-->
::: {.slide title="MobileNetV2 : goulot d'étranglement inversé et projection linéaire"}

<!--en:3d34459c-->
[Goulots d'étranglement inversés]{.kicker}

<!--en:3cc26e9d-->
Lorsque le filtre $3\times 3$ opère par canal plutôt que de façon dense, il est déjà peu coûteux et, n'apprenant qu'un filtre par canal, il a besoin d'un espace de canaux *large* pour rester expressif :

<!--en:2f48a61d-->
- **Goulot classique de ResNet (à gauche) :** comprime $256 \xrightarrow{1\times 1} 64$ $\to$ $\text{dense } 3\times 3$ $\to$ $64 \xrightarrow{1\times 1} 256$ afin d'exécuter la coûteuse couche dense $3\times 3$ à faible largeur.

<!--en:a093c0fc-->
- **Goulot inversé (à droite, MobileNetV2) :** garde un flux résiduel étroit ($24$ canaux), *élargit* d'un facteur $6\times$ via $1\times 1$ ($24 \to 144$), applique la conv. par canal $3\times 3$ sur $144$ canaux puis projette $144 \to 24$.

<!--en:2d5c7a4c-->
- **Pourquoi la projection finale $1\times 1$ omet ReLU :** appliquer ReLU sur un goulot étroit à 24 canaux détruit les coordonnées négatives ; garder une projection étroite *linéaire* préserve l'information tandis que des raccourcis fins minimisent le trafic SRAM entre blocs.

<!--en:a19c00b2-->
::: {.slide title="Comparaison contrôlée : à paramètres égaux ou à FLOP égaux"}

<!--en:fd01f7e0-->
[Comparaison à trois modèles]{.kicker}

<!--en:75e96104-->
Comparaison de `MiniMobileNet` ($542\text{K}$ param., $50.3\text{M}$ de MAC) avec deux références denses de style VGG sur Fashion-MNIST en $96\times 96$ : `VGGSmall` aligné en *paramètres* ($584\text{K}$ param., largeur jusqu'à 128) et `VGG-style, narrow` aligné en *multiplications-additions* ($49.1\text{M}$ de MAC, largeur $\div 2.8$, $76\text{K}$ param.) :

<!--en:95ae5244-->
::: {.slide title="Pourquoi 7,7× moins de FLOP n'accélèrent le GPU que de 2 à 3,5×"}

<!--en:4103de9d-->
[Analyse système : intensité arithmétique]{.kicker}

<!--en:7362d81c-->
- **À paramètres alignés (`VGGSmall`, 385M de MAC) :** $7.7\times$ plus de MAC que `MiniMobileNet` ($50.3\textrm{M}$), mais seulement $2\text{--}3.5\times$ plus lent sur GPU ($93.8\%$ contre $91.5\%$ d'exactitude).

<!--en:af9cadc9-->
- **À FLOP alignés (`VGG-style, narrow`, 49,1M de MAC) :** surpasse `MiniMobileNet` en exactitude ($93\%$) *et* s'exécute plus vite ($0.5\text{--}0.8\times$ le temps).

<!--en:2bed1aa9-->
- **Verrou du modèle roofline :** une conv. par canal $3 \times 3$ n'effectue que $9$ MAC par lecture contre $9c_\textrm{o}$ pour une conv. dense $3 \times 3$.

<!--en:f772c259-->
::: {.slide title="Mise à l'échelle composée et recherche d'architecture guidée par la latence"}

<!--en:2f40a7f0-->
[EfficientNet et EfficientNetV2]{.kicker}

<!--en:4de6e61c-->
- **Mise à l'échelle composée (Tan et Le, 2019) :** chaque cran $\phi$ met à l'échelle $(d, w, r)$ selon $(1.2^\phi, 1.1^\phi, 1.15^\phi)$, multipliant le calcul par $\approx 1.92^\phi$.

<!--en:f77313f2-->
- **NAS tenant compte de la latence (EfficientNetV2) :** remplace les premières étapes par canal à haute résolution par des convolutions denses $3 \times 3$ fusionnées à plus forte intensité arithmétique sur GPU.

<!--en:43835e8c-->
::: {.slide title="Compression-excitation (SE) : attention globale par canal"}

<!--en:4bc9f364-->
[Portes de compression-excitation]{.kicker}

<!--en:bed3fb4c-->
- **Comprimer $\to$ Exciter $\to$ Repondérer :** agrège $(C, H, W) \to (C, 1, 1)$ et applique un MLP de pondération $C \to C/r \to C$ ($\sigma$) pour $<0.03\%$ de MAC supplémentaires.

<!--en:6359e329-->
::: {.slide title="RepVGG : entraînement multi-branches, inférence à chemin unique"}

<!--en:86db09c5-->
[Reparamétrisation structurelle]{.kicker}

<!--en:2bc40b68-->
Les topologies résiduelles multi-branches s'optimisent aisément à l'entraînement, tandis que les empilements directs $3\times 3$ à chemin unique maximisent l'efficacité mémoire et calcul à l'inférence. *RepVGG* (Ding et al., 2021) réunit les deux par fusion algébrique :

<!--en:d709b6fd-->
- **Bloc à l'entraînement :** additionne trois branches parallèles normalisées par lots avant l'activation ReLU :
  $$\mathbf{Y} = \textrm{ReLU}\bigl(\textrm{BN}_3(\textrm{Conv}_{3\times 3}(\mathbf{X})) + \textrm{BN}_1(\textrm{Conv}_{1\times 1}(\mathbf{X})) + \textrm{BN}_0(\mathbf{X})\bigr)$$

<!--en:76e6755d-->
- **Fusion au déploiement :** comme les trois branches internes à $\textrm{ReLU}(\cdot)$ sont des opérateurs linéaires à l'inférence, elles se replient algébriquement en **une unique convolution $3\times 3$ avec biais**, supprimant deux branches et deux tampons d'activations actifs.

<!--en:b5dc86c5-->
::: {.slide title="Les trois étapes d'algèbre linéaire de la fusion de branches"}

<!--en:d4659533-->
[Repliement algébrique de BN et somme des noyaux]{.kicker}

<!--en:e6870553-->
Replier un `RepVGGBlock` entraîné en une unique couche $3\times 3$ $(\hat{\mathbf{W}}, \hat{\mathbf{b}})$ repose sur trois transformations exactes par canal de sortie $o$ :

<!--en:3cb97bb7-->
- **1. Absorber la BatchNorm d'inférence dans chaque branche :** avec les statistiques mobiles figées $(\mu_o, \sigma_o^2)$ et les paramètres $(\gamma_o, \beta_o)$ :
  $$\hat{\mathbf{W}}_o = \frac{\gamma_o}{\sqrt{\sigma_o^2 + \epsilon}}\,\mathbf{W}_o, \qquad \hat{b}_o = \beta_o + \frac{\gamma_o(b_o - \mu_o)}{\sqrt{\sigma_o^2 + \epsilon}}$$

<!--en:ba81a543-->
- **2. Plonger le noyau $1\times 1$ et l'identité dans des noyaux $3\times 3$ :** entourer le noyau $1\times 1$ d'un remplissage par des zéros de 1 pixel ; écrire l'identité sur le canal $o$ comme un noyau $3\times 3$ valant $1$ au centre $(i=o, 1, 1)$ et $0$ ailleurs.

<!--en:d66a0b6d-->
- **3. Additionner par linéarité :** $\hat{\mathbf{W}}_{\text{fused}} = \hat{\mathbf{W}}^{(3)} + \hat{\mathbf{W}}^{(1)} + \hat{\mathbf{W}}^{(0)}$ et $\hat{\mathbf{b}}_{\text{fused}} = \hat{\mathbf{b}}^{(3)} + \hat{\mathbf{b}}^{(1)} + \hat{\mathbf{b}}^{(0)}$.

<!--en:486821bc-->
::: {.slide title="Implémenter la fusion de branches (`fuse_bn` et `fuse_block`)"}

<!--en:880813c7-->
[Code de fusion RepVGG]{.kicker}

<!--en:db01073f-->
Absorber la BatchNorm de chaque branche dans un noyau $3\times 3$, puis additionner les trois en une seule convolution :

<!--en:1f50b2a3-->
::: {.slide title="Équivalence exacte en FP32 et piège de la quantification INT8"}

<!--en:f02f2aab-->
[Vérification en code et piège de déploiement]{.kicker}

<!--en:24eda2a4-->
Implémentation de `fuse_bn` et `fuse_block`, vérification de l'équivalence exacte en `float32` et mise en évidence d'un risque critique lors de la quantification post-entraînement :

<!--en:b18025f2-->
- **Exactitude à l'arrondi FP32 près ($\sim 10^{-6}$) :** après mise à jour des statistiques mobiles et tirage aléatoire de $(\gamma, \beta)$, la couche $3\times 3$ fusionnée concorde avec le bloc à 3 branches à $10^{-6}$ près.

<!--en:e72d5886-->
- **Piège – équivalence FP32 $\neq$ équivalence INT8 (Chu et al., 2024) :** comme le coefficient central de $\hat{\mathbf{W}}_{\text{fused}}$ additionne trois branches normalisées indépendamment à des échelles très différentes ($\gamma_o / \sqrt{\sigma_o^2 + \epsilon}$), les poids fusionnés développent des valeurs extrêmes à queues lourdes. Une quantification uniforme naïve sur 8 bits (256 niveaux) fait chuter RepVGG-B0 fusionné sur ImageNet de **$75.1\%$ à $40.2\%$** (récupérable par QAT ou régularisation d'échelle des branches).

<!--en:09253856-->
::: {.slide title="Vérification des acquis : gain séparable, coût SE et repliement BN"}

<!--en:26a317d8-->
[Vérification des acquis]{.kicker}

<!--en:f9fb00e6-->
Effectuer ces trois vérifications quantitatives d'efficacité :

<!--en:f606a35e-->
1. **Économie d'une couche séparable $7\times 7$ :** dans ConvNeXt (§{sec_convnext}), un bloc enchaîne une convolution par canal $7\times 7$ et une convolution $1\times 1$ à la largeur $c_{\textrm{i}} = c_{\textrm{o}} = 96$. De quel facteur cette paire séparable par canal est-elle moins coûteuse qu'une convolution dense $7\times 7$ à $c = 96$ ?

<!--en:9b68d009-->
2. **Surcoût de la compression-excitation :** sur une étape à $c = 256$ canaux et de résolution $14\times 14$, comparer les multiplications-additions d'une porte SE ($r = 4$) à celles d'une convolution dense $3\times 3$ ($256 \to 256$).

<!--en:c3c0d55f-->
3. **Repliement de BN à la main :** un canal convolutif sans biais ($b_o = 0$) possède un noyau $\mathbf{W}_o$ suivi d'une BatchNorm de moyenne mobile $\mu_o = 0.5$, de variance mobile $\sigma_o^2 + \epsilon = 0.25$, de facteur d'échelle $\gamma_o = 1$ et de décalage $\beta_o = 0$. Quels sont le noyau replié $\hat{\mathbf{W}}_o$ et le biais replié $\hat{b}_o$ ?

<!--en:557b98b6-->
**Réponses :**

<!--en:81bc8be9-->
1. Rapport de réduction : $1/c_{\textrm{o}} + 1/k^2 = 1/96 + 1/49 \approx 0.0308$, soit **$32.4\times$ moins coûteux** (tendant vers $49\times$ lorsque $c_{\textrm{o}}$ grandit).

<!--en:968327b3-->
2. **Porte SE :** $2 c^2 / r = 2(256^2)/4 = 32{,}768$ MAC (sur un vecteur agrégé $1\times 1$). **Convolution dense $3\times 3$ :** $14^2 \cdot 9 \cdot 256^2 \approx 115.6\text{M}$ de MAC. La porte SE n'ajoute que **$0.028\%$** de surcoût arithmétique.

<!--en:730748a7-->
3. Facteur d'échelle $\gamma_o / \sqrt{\sigma_o^2 + \epsilon} = 1 / \sqrt{0.25} = 2$. D'où $\hat{\mathbf{W}}_o = 2\mathbf{W}_o$ et $\hat{b}_o = 0 + 2(0 - 0.5) = -1$.

<!--en:75d81987-->
::: {.slide title="Résumé : points clés sur les réseaux convolutifs efficaces"}

<!--en:d018528e-->
[Résumé]{.kicker}

<!--en:a8e09fc7-->
| Technique | Forme mathématique / structurelle | Gain d'efficacité et mise en garde pratique |

<!--en:88758c7b-->
| **Convolution séparable par canal** | Par canal $k\times k$ ($g=c_{\textrm{i}}$) + ponctuelle $1\times 1$ ($c_{\textrm{i}}\to c_{\textrm{o}}$) | Réduit poids et MAC à $1/c_{\textrm{o}} + 1/k^2$ ($\approx 1/9$ en $3\times 3$), mais l'étape par canal a une faible intensité arithmétique ($9$ MAC/lecture) |

<!--en:5c41767d-->
| **Goulot inversé (MBConv)** | Résidu fin ($c$) $\to$ $1\times 1$ ($tc$) $\to$ $\text{DW } 3\times 3$ ($tc$) $\to$ $1\times 1$ linéaire ($c$) | Garde des tenseurs inter-blocs étroits en SRAM ; omet la ReLU finale pour éviter l'effondrement de rang dans le goulot étroit |

<!--en:256d7589-->
| **Mise à l'échelle composée** | Échelle $(d, w, r) \leftarrow (\alpha^\phi d, \beta^\phi w, \gamma^\phi r)$ avec $\alpha\beta^2\gamma^2 \approx 2$ | Équilibre simultanément champ récepteur, capacité en caractéristiques et finesse d'image (EfficientNet) |

<!--en:62f9a8b9-->
| **Compression-excitation (SE)** | $\mathbf{X} \odot \sigma(\mathbf{W}_2\,\textrm{ReLU}(\mathbf{W}_1\,\textrm{GAP}(\mathbf{X})))$ | Attention globale par canal pour $2c^2/r$ poids et $<0.1\%$ des FLOP |

<!--en:cd2f0df5-->
| **Reparamétrisation RepVGG** | Absorbe $\textrm{BN}$ dans les branches $3\times 3, 1\times 1, \mathbf{I}$ et les somme en une conv. $3\times 3$ | Entraînabilité multi-branches + vitesse d'inférence FP32 à chemin unique ; exige de contrôler l'échelle des branches en INT8 |
