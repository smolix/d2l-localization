<!--en:d8eab9a9-->
# Couches de normalisation

<!--en:e56249eb-->
Lorsque nous avons entraîné LeNet à la :numref:`sec_lenet`, le taux d'apprentissage qui fonctionnait sans encombre pour un MLP a cessé d'être adapté : à 0,1 l'exactitude de validation stagnait au niveau du hasard pendant plusieurs époques et n'atteignait qu'environ 73 % après dix époques, ce qui nous a obligés à multiplier par vingt le taux d'apprentissage pour le porter à 2,0 et à entraîner pendant 30 époques afin d'atteindre environ 89 %. Nous avons rencontré la même fragilité à la :numref:`sec_blocks`, où un taux d'apprentissage de crête de 0,1 entraînait proprement VGG mais faisait stagner ou diverger NiN et GoogLeNet. Un réseau à cinq couches ne devrait pas être aussi sensible à sa taille de pas. Pourquoi la plage de taux d'apprentissage utilisables dépend-elle aussi délicatement de l'architecture, et pouvons-nous insérer une couche à l'intérieur du réseau pour éliminer cette fragilité ?

<!--en:e8b34625-->
La cause profonde réside dans la dérive des échelles des signaux et des gradients à mesure qu'ils traversent la profondeur du réseau. Chacune des quatre couches sigmoïdes de LeNet contracte les gradients rétropropagés d'au moins un facteur $1/4$, ne laissant aux premières couches que de minuscules mises à jour par rapport aux couches finales, si bien qu'aucun taux d'apprentissage unique ne convient à l'ensemble du réseau. L'ajout de profondeur aggrave le phénomène, car chaque couche remet à l'échelle les activations transmises à la suivante. Bien que les activations ReLU et une initialisation soignée (:numref:`subsec_he_init`) équilibrent la variance des activations à l'itération zéro, rien ne maintient cet alignement d'échelle dès que les mises à jour par gradient commencent à déplacer les poids.

<!--en:e37f2d69-->
La *normalisation par lots* (batch normalization) :cite:`Ioffe.Szegedy.2015` résout dynamiquement ce problème tout au long de l'entraînement. Placée juste avant la non-linéarité d'une couche, elle centre et réduit chaque caractéristique à l'aide de la moyenne et de la variance du mini-lot courant, puis applique un facteur d'échelle et un décalage appris. Cette simple transformation stabilise à la fois les activations lors de la passe avant et les gradients lors de la passe arrière, tout en rendant chaque couche normalisée invariante par changement d'échelle de ses poids. Comme nous le constaterons plus loin, l'ajout de la normalisation par lots permet d'entraîner proprement LeNet non seulement au taux d'apprentissage du MLP, mais aussi sur une plage de tailles de pas couvrant un facteur 300. Associée aux connexions résiduelles de la section suivante, la normalisation par lots a ouvert la voie à des réseaux de plus de cent couches, même si les mécanismes exacts expliquant toute son efficacité empirique font encore l'objet de débats. Comme la normalisation par lots couple toutefois les exemples au sein d'un même mini-lot, ses performances se dégradent lorsque les mini-lots sont très petits ; dans la seconde moitié de cette section, nous introduirons la *normalisation de couche* (layer normalization) et la *normalisation par groupes* (group normalization), qui normalisent chaque exemple individuellement.

<!--en:22ec41e3-->
## Normalisation par lots

<!--en:8b3ff613-->
### Centrage et réduction sur un mini-lot

<!--en:e224ffde-->
Considérons une unique caractéristique de préactivation calculée par une couche entièrement connectée sur un mini-lot $\mathcal{B}$ de $m$ exemples, produisant les valeurs scalaires $x_1, \ldots, x_m$. La normalisation par lots calcule leur moyenne empirique et leur variance empirique sur le mini-lot,

<!--en:3cc0f4e3-->
puis transforme chaque valeur selon

<!--en:14583b99-->
Ce quotient centre et réduit la caractéristique sur le mini-lot pour lui donner une moyenne nulle et une variance égale à $\hat{\sigma}^2_\mathcal{B} / (\hat{\sigma}^2_\mathcal{B} +
\epsilon)$, très légèrement inférieure à 1. La petite constante $\epsilon > 0$ (en général $10^{-5}$) protège contre la division par zéro lorsque tous les éléments du mini-lot coïncident. Dans une couche comportant plusieurs caractéristiques, chacune est normalisée indépendamment à l'aide de sa propre moyenne et de sa propre variance sur le mini-lot.

<!--en:8a3b4680-->
À titre de vérification concrète, les quatre valeurs $(2, 4, 6, 8)$ ont pour moyenne 5 et pour variance $(9 + 1 + 1 + 9)/4 = 5$, ce qui donne après centrage et réduction (à $\epsilon$ près) $(x_i - 5)/\sqrt{5} \approx (-1.34, -0.45, 0.45, 1.34)$. Remarquons que $(20, 40, 60, 80)$ et $(102, 104, 106, 108)$ sont envoyés exactement sur ces quatre mêmes nombres : le centrage-réduction élimine à la fois l'échelle arbitraire et le décalage de la caractéristique entrante.

<!--en:9120362f-->
Une moyenne nulle et une variance unitaire ne sont cependant pas nécessairement idéales pour toute fonction d'activation située en aval : une sigmoïde, par exemple, se comporte de manière presque linéaire sur des entrées de variance unitaire. Pour restituer toute la liberté de représentation, l':eqref:`eq_batchnorm` introduit un *facteur d'échelle* $\gamma$ et un *décalage* $\beta$ apprenables pour chaque caractéristique, initialisés à $\gamma = 1$ et $\beta = 0$ puis entraînés conjointement avec les poids du réseau. Comme le choix de $\gamma$ et $\beta$ égaux à l'écart-type et à la moyenne véritables du jeu de données restitue la caractéristique initiale non normalisée (aux fluctuations d'échantillonnage du mini-lot près), la normalisation par lots ne réduit pas le pouvoir expressif du réseau.

<!--en:b651f2b7-->
### Invariance d'échelle

<!--en:cf7aaf74-->
La suppression de l'échelle des caractéristiques produit deux effets majeurs sur l'optimisation. Le premier est immédiat et explique directement comment la normalisation par lots sauve LeNet : chaque fois qu'une caractéristique varie très peu au sein d'un mini-lot (par exemple à la sortie de sigmoïdes saturantes concentrées autour de $1/2$), la division par son très petit écart-type $\hat{\sigma}_\mathcal{B}$ rétablit une variance unitaire lors de la passe avant et, par la règle de dérivation en chaîne, amplifie son gradient rétropropagé du même facteur $1/\hat{\sigma}_\mathcal{B}$. L'évanouissement des signaux comme celui des gradients se trouvent tous deux automatiquement compensés.

<!--en:23531496-->
Le second effet est plus subtil et agit sur les poids mêmes de la couche. Notons $x_i = \mathbf{w}^\top \mathbf{h}_i + b$ la préactivation de l'exemple $i$. Multiplier $\mathbf{w}$ et $b$ par une constante strictement positive quelconque $a > 0$ multiplie chaque $x_i$, leur moyenne et leur écart-type par $a$, ce qui laisse la sortie normalisée inchangée (en négligeant $\epsilon$) :

<!--en:a30e3f63-->
Par conséquent, la perte ne dépend que de la *direction* de $\mathbf{w}$, et non de sa norme euclidienne. En dérivant les deux membres par rapport à $\mathbf{w}$, on constate que le gradient en $a \mathbf{w}$ est égal à $1/a$ fois le gradient en $\mathbf{w}$ :cite:`Ioffe.Szegedy.2015` : des poids de faible norme reçoivent des gradients plus grands, tandis que des poids de grande norme reçoivent des gradients plus petits.

<!--en:e2a9f2c0-->
Voyons ce qui se produit lorsque nous choisissons un taux d'apprentissage $\eta$ trop élevé. Comme la perte est constante le long de la demi-droite radiale portée par $\mathbf{w}$, le gradient $\mathbf{g}$ est orthogonal à $\mathbf{w}$, de sorte que chaque pas de SGD accroît strictement la norme des poids : $\|\mathbf{w} - \eta \mathbf{g}\|^2 = \|\mathbf{w}\|^2 + \eta^2 \|\mathbf{g}\|^2$. Un pas excessif fait croître rapidement $\|\mathbf{w}\|$, ce qui réduit à son tour tous les gradients ultérieurs du même facteur, créant ainsi une boucle de rétroaction autostabilisatrice intégrée face aux grands taux d'apprentissage :cite:`Arora.Li.Lyu.2019`.

<!--en:c1c22d9c-->
Gardons toutefois à l'esprit les limites de cette analyse. À strictement parler, elle suppose une SGD simple sans décroissance des poids (en présence de décroissance des poids, la norme des poids atteint un équilibre où la croissance radiale induite par le gradient compense la contraction vers l'origine) ; elle ne s'applique qu'aux couches immédiatement suivies d'une normalisation (et non à la couche de sortie finale d'un classifieur) ; enfin, elle ne peut empêcher une divergence dès les toutes premières itérations, avant que la norme des poids n'ait eu le temps de croître. Même avec ces réserves, l'invariance d'échelle fournit l'explication la plus claire de la tolérance des réseaux normalisés à des plages de taux d'apprentissage considérablement plus larges.

<!--en:5a5aaace-->
### Couches entièrement connectées et couches convolutives

<!--en:6e69d93b-->
Pour une couche entièrement connectée de poids $\mathbf{W}$, de biais $\mathbf{b}$ et de non-linéarité $\phi$, la normalisation par lots s'insère entre la transformation affine et la fonction d'activation, comme proposé par :citet:`Ioffe.Szegedy.2015` :

<!--en:5692d9dc-->
Chaque unité de sortie est alors traitée comme une caractéristique distincte dotée de sa propre moyenne sur le mini-lot, de sa variance, de son $\gamma_j$ et de son $\beta_j$.

<!--en:0b65ca2f-->
Pour une couche convolutive, la normalisation par lots respecte l'équivariance par translation en traitant chaque *canal* de sortie comme une unique caractéristique : elle calcule une seule moyenne et une seule variance à la fois sur les $m$ exemples du mini-lot *et* sur l'ensemble des $p \times q$ positions spatiales ($m \cdot p \cdot q$ valeurs par canal). Dans la première couche convolutive de LeNet (6 canaux de taille $28 \times 28$ avec une taille du lot de 128), les statistiques de chaque canal agrègent $128 \cdot 28 \cdot 28 = 100{,}352$ éléments, ce qui est bien plus stable que les 128 éléments par unité d'une couche dense. Chaque canal partage de même un unique couple scalaire $\gamma$ et $\beta$ sur toutes les coordonnées spatiales afin que la couche normalisée demeure équivariante par décalage.

<!--en:8ac5cc0f-->
### Entraînement et prédiction

<!--en:875adeaa-->
Lors de l'inférence, un modèle déployé évalue souvent une seule image à la fois, et sa prédiction pour une entrée donnée doit être déterministe plutôt que dépendre des autres images qui partageraient éventuellement son mini-lot. La normalisation par lots fonctionne donc selon deux modes distincts. En *mode d'entraînement*, elle normalise à l'aide des statistiques du mini-lot courant conformément à l':eqref:`eq_batchnorm`, tout en mettant à jour à chaque itération des moyennes mobiles exponentielles $\hat{\mu}$ et $\hat{\sigma}^2$ (initialisées à 0 et 1) :

<!--en:07007bfa-->
Le coefficient de *décroissance* $\rho$ régit la fenêtre effective de ces statistiques mobiles : un mini-lot observé $k$ itérations plus tôt porte le poids $(1 - \rho)\rho^k$. Pour $\rho = 0.9$, les poids diminuent de moitié environ toutes les sept itérations, ce qui revient à moyenner approximativement sur les $1/(1 - \rho) = 10$ mini-lots les plus récents (sur les 469 mini-lots de taille 128 que compte une époque de Fashion-MNIST). En *mode de prédiction*, la couche fige ces estimations mobiles et s'en sert pour normaliser chaque entrée, réduisant ainsi la normalisation par lots à une transformation affine fixe et déterministe. Tout comme le dropout (:numref:`sec_dropout`), la normalisation par lots se comporte donc différemment à l'entraînement et à l'évaluation.

<!--en:7fa1e9f4-->
Prenez garde à une incohérence notoire des API entre bibliothèques : certains frameworks nomment `momentum` le paramètre $\rho$, tandis que d'autres donnent le nom `momentum` à $1 - \rho$, sans que ni l'un ni l'autre n'ait le moindre rapport avec le momentum d'optimisation. Tout au long de ce chapitre, nous adoptons uniformément $\rho = 0.9$ et $\epsilon = 10^{-5}$, en les passant explicitement chaque fois que les valeurs par défaut d'un framework diffèrent.

<!--en:6275dcac-->
## Implémentation de zéro

<!--en:82349654-->
Ci-dessous, `batch_norm` implémente à la fois l':eqref:`eq_batchnorm` et l':eqref:`eq_bn_running` dans les modes d'entraînement et de prédiction, tant pour des entrées entièrement connectées (2D) que convolutives (4D).

<!--en:36418d60-->
Les images sont stockées sous la forme (exemples, canaux, hauteur, largeur), de sorte que l'axe des canaux est 1.

<!--en:739885b6-->
Les images sont stockées sous la forme (exemples, hauteur, largeur, canaux), de sorte que l'axe des canaux est le dernier.

<!--en:de3e3273-->
Pour encapsuler `batch_norm` dans une couche `BatchNorm`, il faut suivre deux types d'état bien distincts : des paramètres apprenables (`gamma` et `beta`) mis à jour par l'optimiseur, et des tampons non entraînables (`moving_mean` et `moving_var`) que l'optimiseur ignore mais que le module sauvegarde malgré tout sur disque et transfère sur GPU avec ses poids.

<!--en:dcb6990a-->
`autograd.is_training()` vaut vrai à l'intérieur de `autograd.record()` (le Trainer enregistre chaque itération d'entraînement) ; le mode n'a donc besoin d'aucun indicateur propre. Les estimations mobiles sont des paramètres déclarés avec `grad_req='null'`, qui ne reçoivent aucun gradient.

<!--en:1716b73d-->
`register_buffer` enregistre un tenseur que `model.to(device)` déplace et que `state_dict()` sauvegarde, mais que `parameters()` ne renvoie pas. L'attribut `self.training` est positionné par `model.train()` et `model.eval()`, que le Trainer appelle avant l'entraînement et la validation.

<!--en:02781d76-->
`add_weight(..., trainable=False)` crée des variables que la couche sauvegarde mais que l'optimiseur ignore. Keras passe `training=True` à `call` lors des itérations d'entraînement.

<!--en:b37493b3-->
NNX conserve les estimations mobiles dans des variables `BatchStat`, ignorées par l'optimiseur puisque celui-ci ne met à jour que les `Param`. Le Trainer crée une vue d'entraînement du modèle avec `deterministic=False` et une vue de prédiction avec `deterministic=True` ; `set_view` reçoit cet indicateur.

<!--en:41d61185-->
Pour vérifier notre implémentation de zéro, nous exécutons à la fois `BatchNorm` et la couche intégrée du framework (chacune avec $\rho = 0.9$ et $\epsilon = 10^{-5}$) sur un même mini-lot de 128 cartes de caractéristiques $28 \times 28$ à six canaux tirées avec une moyenne égale à 2 et un écart-type égal à 3. Nous vérifions ci-dessous que chaque canal de sortie a une moyenne égale à 0 et une variance égale à 1, que notre sortie coïncide avec celle de la couche intégrée du framework et que les moyennes mobiles se mettent correctement à jour après une itération.

<!--en:a9c1549e-->
Chaque canal présente désormais une moyenne nulle et une variance unitaire aux erreurs d'arrondi en simple précision près, et notre implémentation concorde avec la couche intégrée à $10^{-6}$ près. Après un seul mini-lot, les moyennes mobiles ont parcouru une fraction $1 - \rho = 0.1$ du chemin séparant 0 de la moyenne 2 du mini-lot.

<!--en:867943c9-->
`nn.BatchNorm2d(6)` utilise la valeur par défaut `momentum=0.1` de PyTorch, qui correspond à notre $\rho = 0.9$.

<!--en:43014826-->
## LeNet avec normalisation par lots

<!--en:a445abe5-->
Revenons maintenant à LeNet (:numref:`sec_lenet`) pour mettre la normalisation par lots à l'épreuve. En conservant exactement la même initialisation de Xavier, `BNLeNet` insère une couche intégrée de normalisation par lots après chacune des quatre couches cachées de LeNet (les convolutions à 6 et 16 canaux ainsi que les couches denses à 120 et 84 unités), juste avant chaque activation sigmoïde. Remarquons que nous désactivons les biais sur ces quatre couches : la soustraction de la moyenne du mini-lot annule entièrement tout biais additif précédant immédiatement la normalisation par lots, tandis que $\beta$ reprend ce rôle. Sur l'ensemble des $6 + 16 + 120 + 84 = 226$ caractéristiques normalisées, le remplacement de 226 biais par 226 couples $(\gamma, \beta)$ n'ajoute que 226 paramètres entraînables aux 61 706 paramètres de LeNet.

<!--en:6a087edb-->
Dans Gluon, `BatchNorm` utilise par défaut `momentum=0.9`, qui correspond à $\rho$, et `epsilon=1e-5`. `init.Xavier()` tire les poids des couches convolutives et denses selon la loi uniforme de Xavier et laisse le facteur d'échelle et le décalage de chaque couche de normalisation par lots à 1 et 0.

<!--en:42205d61-->
`LazyBatchNorm2d` normalise chaque canal d'une entrée à quatre axes et `LazyBatchNorm1d` chaque caractéristique d'une entrée à deux axes. Leurs valeurs par défaut, `momentum=0.1` et `eps=1e-5`, correspondent à nos paramètres $\rho = 0.9$ et $\epsilon$. `BNLeNet` réutilise `weight_init` de LeNet ; seule la couche de sortie possède encore un biais à initialiser à zéro.

<!--en:5733f14b-->
Dans Keras, `BatchNormalization` utilise par défaut `momentum=0.99` et `epsilon=1e-3` ; nous passons donc explicitement $\rho = 0.9$ et $\epsilon = 10^{-5}$. Son argument `momentum` correspond à $\rho$, comme dans notre implémentation. L'initialisation de Xavier (`glorot_uniform`) et un biais nul pour la couche de sortie sont les choix par défaut de Keras.

<!--en:41658cf6-->
Dans Flax, `nnx.BatchNorm` utilise par défaut `momentum=0.99`, de sorte que nous passons $\rho = 0.9$ ; son argument `epsilon` vaut déjà $10^{-5}$ par défaut. Par défaut, il calcule aussi la variance comme la moyenne des carrés diminuée du carré de la moyenne, ce qui fait perdre de la précision lorsque la moyenne est grande devant l'écart-type ; `use_fast_variance=False` soustrait la moyenne avant d'élever au carré, comme le fait notre implémentation. Flax applique un remplissage `'SAME'` par défaut, si bien que la seconde convolution demande `'VALID'`, et la sortie aplatie comporte $16 \cdot 5 \cdot 5 = 400$ éléments.

<!--en:e5fbde30-->
Avant de lancer l'entraînement, relevons une interaction subtile entre le mode de prédiction et le taux d'apprentissage. Comme les moyennes mobiles accusent un retard d'environ dix mini-lots, chaque fois que les poids du réseau évoluent encore rapidement, ces moyennes décrivent un instantané légèrement obsolète du réseau. Ce phénomène n'a rien de purement théorique : sous un taux d'apprentissage constant de 0,1 l'exactitude de validation de `BNLeNet` en mode de prédiction peut chuter brusquement de 10 points de pourcentage ou davantage lors de certaines époques, y compris la dernière. Faire décroître régulièrement le taux d'apprentissage jusqu'à zéro règle net ce problème : à mesure que la taille du pas diminue, les poids se stabilisent et les moyennes mobiles se calent sur le réseau final. Nous réutilisons donc le calendrier cosinus avec échauffement de la :numref:`sec_alexnet` (étudié plus en détail au :numref:`chap_optimization`), avec un échauffement sur le premier dixième de `num_steps`, et nous encapsulons `d2l.LeNet` dans une sous-classe `CosineLeNet` afin que les deux modèles partagent exactement le même calendrier.

<!--en:74f1f1c6-->
Entraînons `CosineLeNet` et `BNLeNet` dans des conditions identiques (taux d'apprentissage de crête de 0,1 ; taille du lot 128 et 10 époques) et suivons l'exactitude de validation époque après époque.

<!--en:ac6f42a5-->
Le tracé des trajectoires d'exactitude de validation époque par époque enregistrées dans `curves` met directement en regard la vitesse de convergence de `CosineLeNet` et celle de `BNLeNet`.

<!--en:e5d7e7da-->
Nous affichons également l'exactitude finale de validation à 10 époques `acc[-1]` issue de `curves` pour les deux modèles afin de comparer leurs performances finales.

<!--en:a2d5d289-->
Sans normalisation par lots, LeNet stagne au niveau du hasard (10 %) pendant deux à cinq époques et n'atteint qu'environ 60 % au bout de dix époques (moins que les 73 % de la :numref:`sec_lenet`, vraisemblablement parce que la décroissance cosinus divise par deux la taille moyenne du pas). Avec normalisation par lots, exactement la même architecture franchit 70 % dès la toute première époque et grimpe jusqu'à environ 88 % après dix époques, rejoignant presque les 88 à 90 % pour lesquels le LeNet non normalisé exigeait un taux d'apprentissage vingt fois supérieur et trois fois plus d'époques. Remarquons aussi avec quelle régularité la courbe s'aplanit sur les dernières époques à mesure que le taux d'apprentissage tend vers zéro. L'ajout de seulement 226 paramètres n'a pas accru la capacité de représentation du réseau ; il a simplement ramené les activations et les gradients de chaque couche à une échelle bien conditionnée.

<!--en:356e3195-->
Une comparaison menée à un seul taux d'apprentissage laisse toutefois ouverte une question importante : la normalisation par lots s'est-elle contentée de déplacer l'optimum vers une autre taille de pas, ou élargit-elle réellement la plage des taux d'apprentissage exploitables ? Pour le savoir, nous balayons des taux d'apprentissage de crête sur un rapport de 300, de 0,03 à 10, et traçons l'exactitude finale de validation à 10 époques pour les deux modèles.

<!--en:e97c29d2-->
Ce balayage apporte une réponse sans appel. LeNet seul ne réussit que dans une bande étroite comprise entre 1 et 3 (atteignant de 84 à 87 %) : en deçà de cette fenêtre, il apprend trop lentement en 10 époques, et à 10 il devient instable, stagnant parfois au niveau du hasard. À l'inverse, `BNLeNet` dépasse environ 85 % pour *chaque* taux d'apprentissage de 0,03 à 10, et atteint environ 91 % pour des taux égaux ou supérieurs à 1 (soit trois points complets de mieux qu'à 0,1). Là où le réseau non normalisé doit être réglé à un facteur trois près, le réseau normalisé fonctionne sans heurt sur un facteur 300, exactement comme le prédisait notre analyse d'invariance d'échelle (même si ce plafond ne peut s'étendre indéfiniment, puisque la couche de sortie finale demeure non normalisée).

<!--en:736faea4-->
Les raisons pour lesquelles la normalisation par lots aide aussi spectaculairement les réseaux profonds vont au-delà du décalage interne des covariables :cite:`Ioffe.Szegedy.2015` : des travaux ultérieurs ont montré qu'elle lisse le paysage de la fonction de perte et les gradients :cite:`Santurkar.Tsipras.Ilyas.ea.2018`, maintient l'équilibre des échelles d'activations et de gradients à travers la profondeur, rend les poids cachés invariants d'échelle de sorte que les grands taux d'apprentissage s'autostabilisent, et injecte un léger bruit de mini-lot dont l'effet régularisateur s'apparente au dropout :cite:`Luo.Wang.Shao.ea.2018,brock2021nfnet`.

<!--en:172ed380-->
## Normalisation sans statistiques de lot

<!--en:02ca3136-->
Coupler la sortie d'un exemple aux autres exemples de son mini-lot est une propriété inhabituelle pour une couche de réseau de neurones, et elle entraîne deux faiblesses pratiques. Premièrement, les statistiques de mini-lot se dégradent lorsque la taille du lot diminue. Dans le cas extrême d'une couche entièrement connectée recevant un mini-lot d'un seul exemple, chaque élément est égal à sa propre moyenne, ce qui ramène toutes les activations centrées-réduites à 0 de sorte que la couche renvoie la constante $\beta$ quelle que soit l'entrée. Or les tâches gourmandes en mémoire telles que la détection d'objets et la segmentation sémantique ne font souvent tenir qu'une ou deux images haute résolution par GPU, précisément là où les statistiques de lot sont les plus bruitées. Deuxièmement, la normalisation par lots calcule deux fonctions distinctes en mode d'entraînement et en mode de prédiction ; dès que les estimations mobiles se désynchronisent des entrées rencontrées au moment du test (par exemple après un réglage fin entre domaines différents), l'exactitude peut se dégrader silencieusement d'une manière notoirement difficile à déboguer.

<!--en:97dc7ae3-->
Ces deux limites disparaissent dès lors que nous calculons les statistiques de normalisation *indépendamment à l'intérieur de chaque exemple*. La :numref:`fig_norm_axes` compare la famille de couches de normalisation qui en découle sur un tenseur d'activations convolutives doté d'un axe de lot $N$, d'un axe de canaux $C$ et d'axes spatiaux $H \cdot W$ : chaque variante emploie exactement la même formule de centrage-réduction et ne diffère que par le sous-ensemble d'éléments regroupés pour partager une moyenne et une variance.

<!--en:9204beca-->
![Méthodes de normalisation pour des activations d'exemples $N$, de canaux $C$ et de positions spatiales $H\cdot W$. Les éléments colorés partagent une même moyenne et une même variance. La normalisation par lots moyenne chaque canal sur le mini-lot et toutes les positions ; la normalisation de couche moyenne chaque exemple sur tous les canaux et toutes les positions ; la normalisation par groupes sur un groupe de canaux et toutes les positions ; la normalisation par instance sur un seul canal. La normalisation de couche des transformeurs et de ConvNeXt moyenne sur les canaux en une seule position.](../img/arch-norm-axes.svg)

<!--en:166c5c32-->
### Normalisation de couche

<!--en:c131c077-->
La *normalisation de couche* :cite:`Ba.Kiros.Hinton.2016` centre et réduit indépendamment l'ensemble des $n$ caractéristiques $\mathbf{x} = (x_1, \ldots, x_n)$ d'un seul exemple :

<!--en:c45dacf4-->
Il s'agit de la transposée de l':eqref:`eq_batchnorm` : au lieu de moyenner une caractéristique sur l'ensemble des exemples, nous moyennons un exemple sur l'ensemble de ses caractéristiques tout en conservant un facteur d'échelle $\gamma_j$ et un décalage $\beta_j$ apprenables par caractéristique. Comme aucun autre exemple n'intervient dans le calcul, la normalisation de couche se comporte exactement de la même façon quelle que soit la taille du lot, aussi bien en entraînement qu'en prédiction, et ne requiert aucune statistique mobile. Remarquons qu'en pratique les axes exacts agrégés sous le nom de « normalisation de couche » dépendent de l'architecture : sur des tenseurs convolutifs, elle peut agréger l'ensemble des canaux et des positions spatiales d'un exemple (deuxième panneau de la :numref:`fig_norm_axes`), tandis que les transformeurs normalisent indépendamment le vecteur de caractéristiques de chaque jeton et que ConvNeXt (:numref:`sec_convnext`) normalise de même le vecteur des canaux en chaque pixel individuel sans agréger dans l'espace (panneau le plus à droite).

<!--en:fdefa096-->
### Normalisation par groupes et par instance

<!--en:a2b632d1-->
Conçue spécifiquement pour les couches convolutives, la *normalisation par groupes* :cite:`wu2018groupnorm` partitionne les $c$ canaux en $G$ groupes de $c/G$ canaux et centre-réduit chaque exemple sur les $(c/G) \cdot p \cdot q$ éléments de chaque groupe, avant d'appliquer un facteur d'échelle et un décalage appris par canal. Elle interpole continûment entre deux cas extrêmes : $G = 1$ agrège l'ensemble des canaux et des positions (la normalisation de couche spatiale de la :numref:`fig_norm_axes`), tandis que $G = c$ normalise séparément chaque canal de chaque exemple, ce que l'on appelle la *normalisation par instance* (instance normalization). Des choix intermédiaires (en général $G = 32$) fournissent assez d'éléments par groupe pour estimer des statistiques fiables sans contraindre des canaux de caractéristiques sans rapport à partager une seule moyenne et une seule variance. Nous vérifions ci-dessous sur un lot de 32 tenseurs (16 canaux, 4 groupes) que chaque tranche `(example, group)` est bien centrée et réduite à une moyenne nulle et une variance unitaire, et que la normalisation du premier exemple pris isolément produit exactement la même sortie que lorsqu'il est normalisé au sein du lot complet.

<!--en:66985a96-->
Comme attendu, chaque groupe présente une moyenne nulle et une variance unitaire aux erreurs d'arrondi près, et la sortie du premier exemple est strictement indépendante du reste du lot. Cette indépendance s'accompagne-t-elle d'un compromis sur l'exactitude ? Pour de grandes tailles du lot, l'écart reste minime : sur ImageNet avec ResNet-50 et 32 images par GPU, :citet:`wu2018groupnorm` rapportent 23,6 % d'erreur top-1 pour la normalisation par lots contre 24,1 % pour la normalisation par groupes. Dès que l'on descend à 2 images par GPU, en revanche, l'erreur de la normalisation par lots bondit à 34,7 % tandis que celle de la normalisation par groupes demeure stable à 24,1 %, ce qui fait de la normalisation par groupes le choix standard pour les modèles de détection et de segmentation entraînés avec de petits lots par GPU.

<!--en:7737984e-->
### Réseaux sans couche de normalisation

<!--en:1d14a901-->
La normalisation des activations n'est pas le seul moyen de maîtriser l'échelle des signaux dans les réseaux convolutifs profonds. Les *réseaux sans normalisation* (normalizer-free networks, NFNets) :cite:`brock2021nfnet` ont entraîné des architectures profondes de type ResNet dépourvues de la moindre couche de normalisation jusqu'à une exactitude à l'état de l'art sur ImageNet (parmi les modèles entraînés uniquement sur ImageNet). Au lieu de normaliser les activations, les NFNets centrent et réduisent directement les poids de chaque noyau convolutif, préservant ainsi tout au long de l'entraînement l'équilibre des variances que l'initialisation (:numref:`subsec_he_init`) n'établit qu'à l'itération zéro, et associent ce mécanisme à un écrêtage adaptatif du gradient proportionnel à la norme de chaque tenseur de poids. Bien que nous n'implémentions pas les NFNets ici, leur réussite apporte un éclairage instructif : le fait que des réseaux convolutifs profonds s'entraînent tout aussi bien lorsque l'échelle du signal est contrôlée via les poids plutôt que via les activations conforte fortement l'idée que le contrôle d'échelle constitue la mission essentielle d'une couche de normalisation.

<!--en:30ac03ff-->
## Résumé

<!--en:3391a45d-->
La normalisation par lots centre et réduit chaque caractéristique d'une couche dense, ou chaque canal d'une couche convolutive, à l'aide de la moyenne et de la variance du mini-lot courant, suivies d'un facteur d'échelle et d'un décalage appris. En maintenant les signaux de la passe avant et les gradients de la passe arrière à une échelle appropriée et en rendant les couches normalisées invariantes à la norme de leurs poids, elle permet d'entraîner régulièrement LeNet sur des taux d'apprentissage de crête allant de 0,03 à 10 (une plage d'un facteur 300 contre un facteur 3 sans elle), même si l'explication théorique complète de ses bénéfices dans les réseaux profonds demeure ouverte. Lors de l'inférence, la normalisation par lots bascule sur des moyennes mobiles exponentielles figées des statistiques d'entraînement. Comme le couplage entre exemples échoue pour de très petites tailles du lot, la normalisation de couche et la normalisation par groupes calculent leurs statistiques strictement au sein de chaque exemple, supprimant à la fois la sensibilité à la taille du lot et la dualité entre entraînement et test. Dans la section suivante, nous associerons la normalisation par lots aux connexions résiduelles afin de pousser la profondeur des réseaux au-delà d'une centaine de couches.

<!--en:2294243a-->
## Exercices

<!--en:d11bcf56-->
1. **Biais placé avant la normalisation par lots.** `BNLeNet` construit ses quatre couches normalisées sans biais. Montrez à partir de l':eqref:`eq_batchnorm` que l'ajout d'un biais $\mathbf{b}$ avant la normalisation par lots ne modifie ni la sortie en mode d'entraînement ni les gradients par rapport aux poids, et que $\partial L / \partial \mathbf{b} = \mathbf{0}$. Qu'advient-il d'un tel biais en mode de prédiction ?

<!--en:e2e993ff-->
1. [code] **Plafond du taux d'apprentissage.** Lors du balayage effectué dans cette section, `BNLeNet` s'est entraîné proprement à tous les taux de crête jusqu'à 10.
    1. Étendez le balayage de `BNLeNet` aux taux de crête 30, 100 et 300. À partir d'où l'entraînement échoue-t-il ?
    1. La couche linéaire de sortie est la seule couche pondérée qui ne soit pas suivie d'une normalisation par lots. Vérifiez si c'est elle qui fixe ce plafond en bloquant le taux d'apprentissage de la couche de sortie à 0,1 tout en balayant le taux de crête des couches normalisées sur 30, 100 et 300.
    1. Remplacez les sigmoïdes de `CosineLeNet` et de `BNLeNet` par des ReLU (avec initialisation de He) et répétez le balayage du taux d'apprentissage. Comment évolue la plage utilisable du réseau non normalisé, et pourquoi ?

<!--en:e4dcb016-->
1. [code] **Moyennes mobiles et statistiques recalculées.** Le coefficient de décroissance $\rho$ de l':eqref:`eq_bn_running` détermine le nombre de mini-lots récents sur lesquels portent les statistiques mobiles.
    1. Au bout de combien d'itérations le poids d'un mini-lot dans la moyenne mobile passe-t-il sous 1 % du poids du mini-lot le plus récent pour $\rho = 0.9$ et pour $\rho = 0.99$ ? Comparez ces deux horizons aux 469 itérations d'une époque sur Fashion-MNIST.
    1. Entraînez `BNLeNet` pendant 10 époques à un taux d'apprentissage constant de 0,1 (`d2l.Classifier.configure_optimizers`). À la fin de chaque époque, évaluez deux fois le modèle : une première fois en mode de prédiction à l'aide de ses moyennes mobiles, et une seconde fois après avoir recalculé des statistiques fraîches sur 100 mini-lots d'entraînement à poids figés. Tracez ces deux courbes de validation à côté de celle du calendrier cosinus et expliquez l'écart observé.

<!--en:0090525b-->
1. [code] **Couplage par mini-lot.** Comme la normalisation par lots couple les exemples d'un même mini-lot, évaluez un `BNLeNet` entraîné sur le jeu de validation de trois manières (en mesurant d'abord le mode de prédiction afin que les passes en mode d'entraînement n'écrasent pas les statistiques mobiles) : (i) en mode de prédiction, (ii) en mode d'entraînement avec une taille du lot de validation égale à 128, et (iii) en mode d'entraînement avec une taille du lot de validation égale à 2 (ou 1). Expliquez les trois exactitudes obtenues.

<!--en:79dc5ec7-->
1. [code] **Entraînement à petits lots : BatchNorm face à GroupNorm et LayerNorm.** ● Construisez une variante de `BNLeNet` qui remplace `BatchNorm` par une normalisation par groupes (2 groupes) après les deux couches convolutives et par une normalisation de couche (:numref:`subsec_layer-normalization-in-bn`) après les deux couches denses cachées. Entraînez `BNLeNet` ainsi que cette variante pendant 2 époques pour une taille du lot de 4 et pour une taille du lot de 128. Comment évolue l'exactitude de validation de chaque modèle lorsque la taille du lot passe de 128 à 4, et pourquoi ?

<!--en:bb9c5cac-->
1. [code] **Passe arrière de la normalisation par lots.** ● Comme $\hat{\mu}_\mathcal{B}$ et $\hat{\sigma}^2_\mathcal{B}$ dans l':eqref:`eq_batchnorm` dépendent de chaque élément du mini-lot, la passe arrière de la normalisation par lots couple l'ensemble des $m$ exemples.
    1. Établissez à la main le gradient $\partial L / \partial x_i$ d'une perte scalaire $L$ par rapport à chaque entrée $x_i$ d'une couche de normalisation par lots 1D, et montrez à partir de votre formule que $\sum_{i=1}^m \partial L / \partial x_i = 0$ identiquement.
    1. Implémentez votre formule de passe arrière et vérifiez qu'elle coïncide avec la différenciation automatique à la précision machine près.

<!--en:47c258e3-->
[Discussions](https://d2l.discourse.group/t/83)

<!--en:53204b95-->
[Discussions](https://d2l.discourse.group/t/84)

<!--en:d0e38981-->
[Discussions](https://d2l.discourse.group/t/330)

<!--en:035119cf-->
[Discussions](https://d2l.discourse.group/t/18005)

<!--en:57d0028c-->
Couches de normalisation<br>**centrage-réduction par mini-lot · invariance d'échelle et taux autostabilisant · modes entraînement et évaluation · LayerNorm et GroupNorm**

<!--en:430c6eb6-->
::: {.slide title="Pourquoi les réseaux non normalisés ont des taux d'apprentissage fragiles"}

<!--en:d6899680-->
[Motivation et dérive d'échelle]{.kicker}

<!--en:1fb35e28-->
- **Dérive d'échelle avec sigmoïde et ReLU :** LeNet stagne à $\eta = 0.1$ ($\approx 60\%$) et ne s'entraîne que dans une bande étroite d'un facteur $3\times$ ($\eta_0 \in [1, 3]$) ; NiN et GoogLeNet divergent à $\eta_0 = 0.1$.

<!--en:355c0085-->
- **L'initialisation ne vaut qu'à l'itération 0 :** dès que les pas de gradient modifient les poids, les échelles des activations et des gradients divergent d'une couche à l'autre faute de normalisation active.

<!--en:ab784ce0-->
::: {.slide title="Normalisation par lots : centrer et réduire sur un mini-lot"}

<!--en:6f14e397-->
[Formulation mathématique]{.kicker}

<!--en:ac889cd0-->
- **Moments sur le mini-lot :** $\hat{\mu}_\mathcal{B} = \frac{1}{m}\sum_{i=1}^m x_i$ et $\hat{\sigma}^2_\mathcal{B} = \frac{1}{m}\sum_{i=1}^m (x_i - \hat{\mu}_\mathcal{B})^2$ ($\epsilon = 10^{-5}$).

<!--en:b1a56146-->
- **Restitution affine ($\gamma, \beta$) :** un facteur d'échelle (init. $1$) et un décalage (init. $0$) apprenables par caractéristique préservent le pouvoir expressif.

<!--en:19d8c7d8-->
::: {.slide title="Exemple concret et annulation des biais placés avant BN"}

<!--en:b8b322d9-->
[Invariance aux transformations affines]{.kicker}

<!--en:a24eef5e-->
- **Invariance au décalage et à l'échelle :** $(2, 4, 6, 8)$, $(20, 40, 60, 80)$ et $(102, 104, 106, 108)$ donnent tous $(-1.34, -0.45, 0.45, 1.34)$ après centrage et réduction.

<!--en:e0ad67ea-->
- **Pourquoi régler `bias=False` avant BN :** dans $x_i = \mathbf{w}^\top \mathbf{h}_i + b$, le biais $b$ décale $\hat{\mu}_\mathcal{B}$ de $+b$ et s'élimine identiquement dans $x_i - \hat{\mu}_\mathcal{B}$ ($\partial L / \partial b = 0$).

<!--en:d718880e-->
::: {.slide title="Invariance d'échelle et taux d'apprentissage autostabilisants"}

<!--en:4fa35305-->
[Théorie de l'optimisation]{.kicker}

<!--en:6234647c-->
- **Gradients orthogonaux ($\mathbf{w}^\top \mathbf{g} = 0$) :** par le théorème de Pythagore, $\|\mathbf{w} - \eta \mathbf{g}\|^2 = \|\mathbf{w}\|^2 + \eta^2 \|\mathbf{g}\|^2$.

<!--en:27414d8a-->
- **Taux d'apprentissage autostabilisant :** un grand $\eta$ accroît $\|\mathbf{w}\|$, ce qui amortit automatiquement les gradients suivants d'un facteur $1/\|\mathbf{w}\|$.

<!--en:1b3a4b35-->
::: {.slide title="Normalisation par lots dans les couches denses et convolutives"}

<!--en:80a97033-->
[Équivariance spatiale]{.kicker}

<!--en:3bbb8e85-->
- **Couches denses ($m \times d$) :** agrégation sur l'axe `0` ($m$ exemples par caractéristique, forme $1 \times d$).

<!--en:c8cc1b00-->
- **Couches convolutives ($m$ exemples, $c$ canaux, $p \times q$ pixels) :** agrégation sur le lot et les deux axes spatiaux ($m \cdot p \cdot q$ valeurs par canal, une statistique par canal) afin de préserver l'équivariance spatiale par translation ($100{,}352$ valeurs/canal dans Conv1 de LeNet).

<!--en:46d80023-->
::: {.slide title="Mode d'entraînement, mode de prédiction et moyennes mobiles"}

<!--en:e2c40921-->
[Deux modes d'exécution]{.kicker}

<!--en:8111d88a-->
- **Séparation entraînement / évaluation :** l'entraînement utilise les statistiques courantes du lot $(\hat{\mu}_\mathcal{B}, \hat{\sigma}^2_\mathcal{B})$ et met à jour les tampons mobiles ; l'évaluation fige $(\hat{\mu}, \hat{\sigma}^2)$ pour une prédiction déterministe à $N=1$.

<!--en:a923807b-->
- **Piège courant :** les couches BatchNorm des frameworks nomment `momentum` le poids de lissage, mais certains le définissent comme $1-\rho$ (p. ex. $0.1$) et d'autres comme $\rho$ (p. ex. $0.9$) ; des valeurs explicites s'imposent dès que les réglages par défaut diffèrent.

<!--en:9a2c3acb-->
::: {.slide title="Implémenter la normalisation par lots de zéro"}

<!--en:c8bf2621-->
[Implémentation de zéro]{.kicker}

<!--en:16345209-->
La fonction `batch_norm` bifurque selon `training`, en agrégeant sur l'axe `0` pour les couches denses et sur les axes `(0, 2, 3)` (ou `(0, 1, 2)` lorsque les canaux sont en dernier) pour les couches convolutives :

<!--en:9e945765-->
::: {.slide title="Implémenter la couche BatchNorm à état"}

<!--en:e36546be-->
[Paramètres entraînables et tampons mobiles]{.kicker}

<!--en:857d6950-->
`BatchNorm` sépare les paramètres apprenables `gamma`, `beta` des tampons mobiles `moving_mean`, `moving_var` :

<!--en:4f9f2937-->
::: {.slide title="Vérifier l'accord avec la couche intégrée du framework"}

<!--en:1b718c47-->
[Vérification numérique]{.kicker}

<!--en:bc7266f6-->
::: {.slide title="Ajouter la normalisation par lots à LeNet (BNLeNet)"}

<!--en:0854bfd4-->
[Implémentation concise]{.kicker}

<!--en:87676cc6-->
Placer BatchNorm avant les quatre sigmoïdes cachées de LeNet n'ajoute que $226$ paramètres aux $61{,}706$ existants :

<!--en:f9435a20-->
::: {.slide title="Pourquoi la décroissance cosinus stabilise les statistiques mobiles"}

<!--en:224db193-->
[Interaction calendrier et statistiques mobiles]{.kicker}

<!--en:e1d844af-->
La comparaison de `CosineLeNet` et `BNLeNet` sur 10 époques au taux de crête $\eta_0 = 0.1$ met en évidence à la fois l'accélération de la convergence et la nécessité de faire décroître le taux d'apprentissage avec la normalisation par lots :

<!--en:9dc5b527-->
- **Convergence immédiate à $\eta_0 = 0.1$ :** LeNet sans normalisation stagne au hasard (10 %) pendant plusieurs époques et termine vers $\approx 60\%$, alors que `BNLeNet` franchit $70\%$ dès l'époque 1 et atteint **$\approx 88\%$**.

<!--en:d74675bf-->
- **Suppression du retard des statistiques mobiles :** à $\eta = 0.1$ constant, les poids continuent d'osciller tandis que les moyennes mobiles retardent de $\sim 10$ pas, provoquant des chutes de validation de 10 points. Réduire $\eta_t \to 0$ stabilise les poids pour que $(\hat{\mu}, \hat{\sigma}^2)$ se calent sur le réseau final.

<!--en:993a9787-->
::: {.slide title="Une plage de taux d'apprentissage utilisables élargie d'un facteur 300"}

<!--en:50374458-->
[Invariance d'échelle empirique]{.kicker}

<!--en:bd00240a-->
Le balayage du taux d'apprentissage de crête $\eta_0 \in \{0.03, 0.1, 0.3, 1, 3, 10\}$ sur 10 époques confirme la prédiction d'autostabilisation issue de l'invariance d'échelle :

<!--en:ee5c1d97-->
- **LeNet non normalisé (plage $3\times$) :** ne réussit que dans une fenêtre étroite autour de $\eta_0 \in [1, 3]$ ($84\text{--}87\%$) ; sous $1$, les gradients sont trop faibles, et à $10$ l'entraînement devient erratique ou stagne au hasard.

<!--en:3b88f3fe-->
- **`BNLeNet` normalisé (plage $300\times$) :** dépasse $\approx 85\%$ pour **chaque** taux de crête de $0.03$ à $10$, atteignant $\approx 91\%$ pour $\eta_0 \ge 1$ (limité aux taux encore plus grands uniquement parce que la couche linéaire de sortie finale n'est pas normalisée).

<!--en:85f544ff-->
::: {.slide title="Quand les statistiques de lot échouent : petits lots et séquences"}

<!--en:cb93cc31-->
[Limites du couplage par mini-lot]{.kicker}

<!--en:94305245-->
- **Effondrement sur micro-lots ($m \le 2$) :** dans une couche dense à $m=1$, $x_1 = \hat{\mu}_\mathcal{B} \implies \textrm{BN}(x_1) \equiv \beta$ (gradient nul). Sur ImageNet à 2 images/GPU, l'erreur d'un ResNet-50 avec BN bondit de $23.6\%$ à **$34.7\%$**.

<!--en:554f16a8-->
- **Dérive entraînement–test et séquences :** les statistiques mobiles dérivent lors d'un réglage fin hors domaine, et les séquences autorégressives causales ne peuvent agréger ni entre jetons futurs ni entre exemples.

<!--en:47f93a49-->
::: {.slide title="Normalisations de couche, par groupes et par instance"}

<!--en:4de0874f-->
[Normalisations par exemple individuel]{.kicker}

<!--en:1032c542-->
Toutes ces variantes appliquent exactement la même formule $\gamma (x - \hat{\mu})/\sqrt{\hat{\sigma}^2 + \epsilon} + \beta$, mais calculent $(\hat{\mu}, \hat{\sigma}^2)$ *strictement à l'intérieur de chaque exemple individuel* (sans agrégation sur l'axe $N$) :

<!--en:e54f0cf6-->
- **Normalisation de couche (LN) :** normalise au sein d'un exemple sur l'ensemble des canaux ou caractéristiques (dans les transformeurs et ConvNeXt, sur les $C$ canaux de chaque jeton ou pixel individuel).

<!--en:e4885e2f-->
- **Normalisation par groupes (GN) :** divise les $C$ canaux en $G$ groupes (souvent $G=32$) et agrège sur $(C/G) \times H \times W$ par exemple.

<!--en:9a7d90b8-->
- **Normalisation par instance (IN) :** cas limite $G = C$, qui normalise séparément chaque carte spatiale $(N, C)$ sur $H \times W$.

<!--en:0da434fa-->
::: {.slide title="La normalisation par groupes reste stable à 2 images par GPU"}

<!--en:9ea88d7b-->
[Indépendance à la taille du lot]{.kicker}

<!--en:c304e362-->
La vérification de `GroupNorm` en code et sur ImageNet explique pourquoi les normalisations par exemple individuel se passent de moyennes mobiles et ne se dégradent jamais pour une petite taille du lot :

<!--en:2cfcf3f3-->
- **Invariance exacte par exemple :** évaluer `gn(X[:1])` produit exactement le même tenseur que `gn(X)[:1]` (aucun écart entre entraînement et évaluation).

<!--en:6f56dd9b-->
- **Erreur top-1 de ResNet-50 sur ImageNet (Wu et He, 2018) :**
  - À **32 images/GPU :** BatchNorm $23.6\%$ face à GroupNorm $24.1\%$ (avantage de $0.5\%$ lié au bruit de mini-lot de BN).
  - À **2 images/GPU :** BatchNorm bondit à **$34.7\%$**, tandis que GroupNorm reste inchangée à **$24.1\%$**.

<!--en:c4df3146-->
::: {.slide title="Réseaux sans normalisation et mise à l'échelle directe des poids"}

<!--en:a43607cf-->
[Contrôle d'échelle alternatif]{.kicker}

<!--en:5a3958a2-->
- **NFNets (Brock et al., 2021) :** centrent et réduisent directement les poids des filtres et appliquent un écrêtage adaptatif du gradient ($\|\mathbf{G}_l\|_F / \|\mathbf{W}_l\|_F \le \lambda$).

<!--en:2eec1f98-->
- **À retenir :** confirme que la préservation de l'échelle du signal à travers la profondeur constitue le rôle central de la normalisation.

<!--en:bf7bbaf0-->
::: {.slide title="Vérification des acquis : axes de normalisation, tampons et pièges d'évaluation"}

<!--en:26a317d8-->
[Vérification des acquis]{.kicker}

<!--en:aaceeb94-->
Résoudre ces trois problèmes concrets sur la normalisation :

<!--en:94b02109-->
1. **Nombre d'éléments par moyenne :** une couche convolutive comporte $N = 16$ exemples, $C = 64$ canaux et $H \times W = 32 \times 32$ positions spatiales. Sur combien d'activations scalaires calcule-t-on une moyenne $\hat{\mu}$ dans (a) la normalisation par lots 2D, (b) la normalisation par groupes ($G = 16$), et (c) la normalisation de couche par pixel sur les canaux (comme dans ConvNeXt) ?

<!--en:06591bb6-->
2. **Paramètres entraînables et tampons :** combien de paramètres entraînables et combien de tampons mobiles non entraînables ajoute une couche de normalisation par lots 2D à 64 canaux ?

<!--en:f668323d-->
3. **Mode d'entraînement à $N=1$ :** que se passe-t-il lorsqu'un réseau dense 1D avec normalisation par lots est évalué par erreur en mode d'entraînement avec une taille du lot $N=1$ ?

<!--en:557b98b6-->
**Réponses :**

<!--en:92f01a3e-->
1. **(a) BatchNorm :** agrège sur $(N, H, W) \implies 16 \cdot 32 \cdot 32 = 16{,}384$ éléments. **(b) GroupNorm($G=16$) :** agrège sur $(C/G, H, W) = (4, 32, 32) \implies 4{,}096$ éléments. **(c) LayerNorm par pixel :** agrège sur $C \implies 64$ éléments.

<!--en:bd9a94bf-->
2. **128 paramètres entraînables** ($\gamma, \beta \in \mathbb{R}^{64}$) et **128 tampons non entraînables** (`moving_mean`, `moving_var` $\in \mathbb{R}^{64}$).

<!--en:c9a2bc81-->
3. Chaque caractéristique est égale à sa propre moyenne ($x_1 - \hat{\mu}_\mathcal{B} = 0$), si bien que chaque couche normalisée renvoie la constante $\beta$ quelle que soit l'image d'entrée (ou déclenche une `ValueError` du framework).

<!--en:af89cf6a-->
::: {.slide title="Résumé : points clés sur les couches de normalisation"}

<!--en:d018528e-->
[Résumé]{.kicker}

<!--en:d137458d-->
- **BatchNorm (BN) :** agrège $(N, H, W)$ par canal $C$ ; utilise les statistiques mobiles $(\hat{\mu}, \hat{\sigma}^2)$ à l'évaluation et se fusionne dans les poids convolutifs ($N \ge 16$).

<!--en:4914ee94-->
- **GroupNorm (GN, $G=32$) :** agrège $(C/G, H, W)$ par exemple $N$ ; indépendante de la taille du lot pour la détection et la segmentation ($N=1\text{--}2$).

<!--en:94e5df68-->
- **LN par pixel et InstanceNorm :** LN agrège $(C,)$ par jeton ou pixel (ViT, ConvNeXt) ; IN agrège $(H, W)$ par canal (transfert de style).
