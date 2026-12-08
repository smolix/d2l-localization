<!--en:63e3e111-->
# Réseaux résiduels

<!--en:d871a8ba-->
Jusqu'à ce stade sur ImageNet, des réseaux plus profonds allaient systématiquement de pair avec une meilleure exactitude, des 8 couches d'AlexNet aux 22 de GoogLeNet, et la normalisation par lots (:numref:`sec_batch_norm`) semblait lever le dernier obstacle à une augmentation supplémentaire de la profondeur. Naturellement, on s'attendrait à ce qu'empiler encore davantage de couches continue d'abaisser l'erreur d'entraînement, au pire jusqu'à l'apparition du surapprentissage. Pourtant, lorsque :citet:`He.Zhang.Ren.ea.2016` ont mis cette intuition à l'épreuve en entraînant à des profondeurs croissantes des empilements *simples* de convolutions de type VGG dotés de normalisation par lots et de ReLU, ils ont découvert exactement l'inverse. Sur CIFAR-10, un réseau simple à 56 couches terminait avec une erreur d'*entraînement* nettement plus élevée qu'un réseau à 20 couches. Comme il ajuste moins bien l'ensemble d'entraînement lui-même, ce *problème de dégradation* n'est pas du surapprentissage ; c'est un échec d'optimisation. Le paradoxe est saisissant : en principe, le réseau à 56 couches pourrait simplement recopier la solution à 20 couches et agir comme l'application identité sur ses 36 couches restantes, garantissant ainsi une perte d'entraînement au moins aussi faible. Pourquoi la SGD échoue-t-elle à trouver une telle solution, et comment repenser le bloc élémentaire pour qu'elle y parvienne ?

<!--en:9a2a4300-->
Les *réseaux résiduels* (ResNets) résolvent ce paradoxe par une reparamétrisation d'une simplicité trompeuse. Au lieu de demander à chaque bloc d'apprendre une transformation complète de la sortie à partir de zéro, un bloc résiduel ajoute à son entrée une correction apprise, de sorte qu'annuler cette correction restitue immédiatement l'application identité. Cet unique raccourci a ouvert la voie à des profondeurs inédites : sur ImageNet, là où un réseau simple à 34 couches restait en retrait d'un modèle à 18 couches, un ResNet à 34 couches a devancé son homologue à 18 couches de près de trois points de pourcentage, et des ResNets à 152 couches ont remporté la compétition ImageNet 2015.

<!--en:d3cad837-->
Dans cette section, nous formulons d'abord le rôle de la profondeur à travers les classes de fonctions emboîtées et concevons le bloc résiduel. Ensuite, nous reproduisons directement le phénomène de dégradation sur Fashion-MNIST en entraînant côte à côte des réseaux simples et résiduels à 20 et 56 couches, observant la dégradation apparaître puis disparaître sous nos yeux. Nous assemblons et entraînons alors ResNet-18, avant de conclure par deux descendants influents : *ResNeXt*, qui recourt aux convolutions groupées pour élargir les blocs à coût égal, et *DenseNet*, qui concatène les cartes de caractéristiques au lieu de les additionner.

<!--en:27aff704-->
## Classes de fonctions et profondeur

<!--en:2398692e-->
Considérons la *classe de fonctions* $\mathcal{F}$ d'une architecture, c'est-à-dire l'ensemble des applications entrée-sortie réalisables lorsque ses paramètres varient. À quelle condition une architecture plus vaste $\mathcal{F}'$ contient-elle à coup sûr une solution dont la perte d'entraînement est au moins aussi faible que celle de la meilleure fonction de $\mathcal{F}$ ? Chaque fois que les classes sont *emboîtées*, $\mathcal{F} \subseteq \mathcal{F}'$ (:numref:`fig_functionclasses`). Si $\mathcal{F} \not\subseteq \mathcal{F}'$, une classe plus grande peut s'éloigner de la cible $f^*$.

<!--en:7724569d-->
![Classes de fonctions de taille croissante. À gauche, les classes ne sont pas emboîtées : une classe plus vaste ne contient pas nécessairement les fonctions d'une classe plus petite et ne s'approche pas forcément davantage de la cible $f^*$. À droite, chaque classe contient les précédentes, de sorte que la meilleure fonction disponible ne peut que s'améliorer à mesure que la classe s'agrandit.](../img/functionclasses.svg)

<!--en:9205c011-->
Ajouter une couche emboîte les classes de fonctions dès lors que la couche ajoutée peut représenter l'application identité $f(\mathbf{x}) = \mathbf{x}$. Un bloc simple $\mathbf{x} \mapsto \textrm{ReLU}(\textrm{BN}(\mathbf{W}\mathbf{x} + \mathbf{b}))$ *peut* représenter l'identité sur des entrées positives, de sorte que les réseaux simples relèvent déjà du panneau de droite à classes emboîtées de la :numref:`fig_functionclasses` : leur dégradation n'est donc pas un défaut de capacité, mais un échec d'optimisation, car la SGD peine à approcher l'identité à travers des dizaines de couches non linéaires. Un bloc résiduel reparamètre la couche afin que l'identité se trouve à l'origine $g(\mathbf{x}) = 0$, là où les poids de la branche résiduelle s'annulent.

<!--en:413d44c4-->
## Blocs résiduels

<!--en:fc8e39f3-->
Au lieu d'apprendre directement une application cible $f(\mathbf{x})$, un bloc résiduel (:numref:`fig_residual_block`) apprend le *résidu* $g(\mathbf{x}) = f(\mathbf{x}) - \mathbf{x}$ et réinjecte l'entrée par addition via une connexion de *raccourci* (ou *connexion de saut*), produisant en sortie $\mathbf{x} + g(\mathbf{x})$. Ramener le bloc à l'identité ne demande plus qu'à annuler la dernière couche de $g$.

<!--en:9c8f5f4b-->
![Un bloc ordinaire (à gauche) doit apprendre directement l'application $f(\mathbf{x})$. Un bloc résiduel (à droite) apprend l'application résiduelle $g(\mathbf{x}) = f(\mathbf{x}) - \mathbf{x}$ et lui réajoute l'entrée, de sorte que l'application identité $f(\mathbf{x}) = \mathbf{x}$ correspond à $g(\mathbf{x}) = 0$.](../img/arch-residual-concept.svg)

<!--en:b6ceb837-->
Les raccourcis transforment également la propagation des gradients. Pour deux blocs empilés $\mathbf{x}_1 = \mathbf{x}_0 + g_1(\mathbf{x}_0)$ et $\mathbf{x}_2 = \mathbf{x}_1 + g_2(\mathbf{x}_1)$, la jacobienne $\partial \mathbf{x}_2 / \partial \mathbf{x}_0 = (\mathbf{I} + \partial g_2 / \partial \mathbf{x}_1)(\mathbf{I} + \partial g_1 / \partial \mathbf{x}_0)$ se développe en la matrice identité $\mathbf{I}$ augmentée de termes de branches, si bien que les gradients de la perte atteignent les premiers blocs sans être multipliés par chacune des matrices de poids intermédiaires. (D'un point de vue continu en temps, $\mathbf{x}_{l+1} = \mathbf{x}_l + g_l(\mathbf{x}_l)$ constitue une discrétisation d'Euler à pas unité d'une EDO $\dot{\mathbf{x}} = g(\mathbf{x}, t)$, voir la :numref:`sec_mdl-neural-odes-cnf`.)

<!--en:9d828a45-->
Il est tentant d'en conclure que les réseaux simples se dégradent parce que leurs gradients disparaissent. Il n'en est rien : :citet:`He.Zhang.Ren.ea.2016` ont vérifié que les réseaux simples dotés de normalisation par lots conservent des normes de gradient saines à toute profondeur. Le dysfonctionnement est plus subtil, et des études ultérieures en donnent deux éclairages complémentaires. Dans un réseau simple profond, les gradients calculés en des entrées voisines se décorrèlent à mesure que la profondeur augmente jusqu'à ressembler à un bruit blanc, privant la SGD de direction cohérente à suivre, alors qu'avec des raccourcis cette corrélation décroît beaucoup plus lentement :cite:`Balduzzi.Frean.Leary.ea.2017`. Vue depuis l'espace des poids, la surface de perte d'un réseau simple profond est rugueuse et chaotique, tandis que les raccourcis la maintiennent lisse au voisinage du minimiseur :cite:`Li.Xu.Taylor.ea.2018`. La jacobienne ci-dessus en suggère la raison. Développé sur $L$ blocs, le produit des facteurs $\mathbf{I} + \partial g_l / \partial \mathbf{x}_{l-1}$ s'écrit comme une somme sur $2^L$ chemins dont l'essentiel du gradient emprunte les plus courts, de sorte qu'un ResNet s'entraîne à la manière d'un ensemble de réseaux relativement peu profonds :cite:`Veit.Wilber.Belongie.2016`. Retirer un seul bloc d'un tel ensemble ne cause guère de dommage, propriété que la profondeur stochastique de la :numref:`sec_training_recipes` met à profit comme régularisateur.

<!--en:d7c8289b-->
Concrètement, le bloc `Residual` élémentaire de ResNet empile deux convolutions $3 \times 3$ sans biais avec normalisation par lots et une ReLU intermédiaire, ajoute l'entrée du raccourci $\mathbf{x}$ à la sortie de la seconde normalisation par lots, puis applique une ReLU finale. Fixer $\gamma = \beta = 0$ dans la seconde normalisation par lots annule la branche et restitue $\textrm{ReLU}(\mathbf{x}) = \mathbf{x}$ sur les entrées positives. Les recettes à grande échelle s'en servent comme initialisation : elles initialisent à 0 le dernier paramètre $\gamma$ de chaque branche résiduelle afin que chaque bloc réalise l'identité au premier pas et qu'un réseau profond commence son entraînement comme un réseau peu profond dont les branches s'activent progressivement :cite:`Goyal.Dollar.Girshick.ea.2017,He.Zhang.Zhang.ea.2019`. Nos réseaux sont suffisamment peu profonds pour s'entraîner avec la valeur par défaut $\gamma = 1$, que nous conservons. Dès que `use_1x1conv=True` ou `strides != 1` modifie le nombre de canaux ou la résolution spatiale, le raccourci applique une convolution $1 \times 1$ de même pas suivie d'une normalisation par lots afin que l'addition soit bien définie.

<!--en:6e7fd0da-->
Les couches NNX ont besoin du nombre de canaux d'entrée lors de leur construction ; la classe `Residual` en JAX accepte donc un argument `in_channels`, qui prend par défaut la valeur `num_channels`.

<!--en:a886ef60-->
La :numref:`fig_resnet_block` schématise ces deux configurations ; passer `use_1x1conv=True` ou fixer un pas strictement supérieur à 1 active le raccourci de projection représenté à droite.

<!--en:a7125e94-->
![Les deux variantes du bloc ResNet : avec un raccourci identité lorsque les formes d'entrée et de sortie coïncident (à gauche), et avec une convolution $1 \times 1$ ainsi qu'une normalisation par lots sur le raccourci pour ajuster le nombre de canaux et la résolution afin que l'addition soit définie (à droite).](../img/arch-resnet-block.svg)

<!--en:c74c34c3-->
Vérifions les formes de sortie. Lorsque les nombres de canaux d'entrée et de sortie coïncident avec un pas de 1, le bloc préserve la forme `(4, 3, 6, 6)` du tenseur.

<!--en:30a7a02f-->
Fixer `num_channels=6`, `use_1x1conv=True` et `strides=2` double le nombre de canaux tout en divisant par deux la hauteur et la largeur : c'est exactement le bloc de sous-échantillonnage qui ouvre ci-dessous les étapes 2, 3 et 4 de ResNet.

<!--en:186dc197-->
## Comparaison des réseaux simples et résiduels

<!--en:ca806a63-->
Pouvons-nous reproduire le problème de dégradation directement sur Fashion-MNIST et observer les raccourcis résiduels l'éliminer ? Pour mener un test contrôlé rigoureux, nous construisons deux familles de réseaux qui ne diffèrent *que* par la présence ou l'absence de connexions de raccourci. Adapter la conception CIFAR-10 proposée par :citet:`He.Zhang.Ren.ea.2016` aux images $28 \times 28$ d'origine de Fashion-MNIST permet un entraînement profond rapide. Un *bloc simple* reproduit `Residual` couche pour couche sans l'addition de contournement : deux convolutions $3 \times 3$, suivies chacune d'une normalisation par lots et d'une ReLU.

<!--en:cac4eb24-->
Chaque réseau débute par un module d'entrée (stem) formé d'une convolution $3 \times 3$ à 16 canaux, d'une normalisation par lots et d'une ReLU, suivi de trois étapes de $n$ blocs à 16, 32 et 64 canaux (où le premier bloc des étapes 2 et 3 sous-échantillonne avec un pas de 2), et se termine par un pooling global par moyenne et un classifieur linéaire. En comptant le module d'entrée, deux convolutions par bloc et la tête linéaire, on obtient $6n + 2$ couches au total : 20 couches pour $n = 3$ et 56 couches pour $n = 9$. Passer `plain_block` ou `Residual` comme argument `block` construit la paire appariée. Comme précédemment, nous initialisons tous les poids avec l'initialisation de He (:numref:`subsec_he_init`) et entraînons les réseaux à l'aide de `d2l.cosine_warmup` (:numref:`sec_alexnet`) avec un taux d'apprentissage de crête de 0,1 : un taux qui déstabilisait les réseaux non normalisés de la :numref:`sec_blocks`, mais qui s'entraîne ici sans difficulté grâce à la normalisation par lots placée après chaque convolution (:numref:`sec_batch_norm`).

<!--en:40b85248-->
`init.MSRAPrelu('in', 0)` désigne l'initialisation de He dans MXNet. Le réseau est assemblé à partir de modules `HybridBlock`, et `hybridize()` le compile en un graphe unique que MXNet exécute plusieurs fois plus vite qu'un opérateur à la fois.

<!--en:18c9df80-->
Comme pour LeNet dans la :numref:`sec_lenet`, l'objet Trainer appelle `weight_init` sur le modèle une fois que le premier mini-lot a fixé les formes des couches paresseuses. Il applique l'initialisation de He (`kaiming_normal_`) à chaque couche convolutive et entièrement connectée, y compris celles situées à l'intérieur des blocs `Residual`.

<!--en:b98f6e97-->
`VarianceScaling(2.0, 'fan_in', 'untruncated_normal')` correspond à l'initialisation de He. Les initialiseurs Keras dépourvus de graine répètent leurs valeurs lorsqu'une même instance est partagée, si bien que chaque couche reçoit la sienne ; `Residual` procède de même en interne.

<!--en:4da82e81-->
Les couches NNX tirent leurs poids dès leur construction ; chaque couche, y compris celles internes à `Residual`, reçoit donc l'initialisation de He (`variance_scaling(2.0, 'fan_in', 'normal')`) via son argument `kernel_init`.

<!--en:26832912-->
Nous entraînons les quatre configurations (simple face à résiduel à 20 et 56 couches) pendant cinq époques avec une taille du lot de 128 et enregistrons l'intégralité de leurs historiques d'entraînement.

<!--en:dd7231ea-->
Superposons les quatre courbes de perte d'entraînement sur un axe vertical logarithmique (en bleu pour 20 couches, en rouge pour 56 couches ; en tirets pour les réseaux simples, en trait plein pour les réseaux résiduels).

<!--en:5bed84df-->
Nous inspectons également les valeurs `train_loss` et `val_acc` de la dernière époque enregistrées dans `history` pour chacune des quatre configurations à 20 et 56 couches.

<!--en:734feddf-->
Le phénomène de dégradation apparaît sans ambiguïté dans les réseaux simples. Le réseau simple à 56 couches termine avec une perte d'entraînement comprise entre 0,25 et 0,30 environ, supérieure à celle d'environ 0,20 du réseau simple à 20 couches, et demeure strictement *au-dessus* de la courbe moins profonde à chaque époque. Comme sa perte d'entraînement est moins bonne, tout surapprentissage est exclu. Activer les raccourcis résiduels inverse complètement cet ordre : le réseau résiduel à 56 couches descend autour de 0,15–0,17 et surpasse les deux réseaux à 20 couches (qui terminent près de 0,19 avec ou sans raccourcis). À 20 couches, les raccourcis ont un effet à peine perceptible ; à 56 couches, ils déterminent si 36 couches supplémentaires entravent l'optimisation ou l'améliorent. Puisque ces quatre exécutions ne font varier que la profondeur et les connexions de raccourci, le raccourci en est indubitablement responsable. L'exactitude de validation reflète cette tendance de façon plus atténuée : le réseau simple à 56 couches reste en retrait à 88–90 %, tandis que les trois autres se regroupent étroitement autour de 90,5–91,5 % après cinq époques.

<!--en:3c0403d7-->
## ResNet-18

<!--en:d43a6c8c-->
### Module d'entrée, étapes et tête

<!--en:35145558-->
À la pleine échelle d'ImageNet, ResNet adopte l'architecture module d'entrée–corps–tête établie par GoogLeNet (:numref:`sec_googlenet`). Son *module d'entrée* s'ouvre sur une convolution $7 \times 7$ à 64 canaux de pas 2, une normalisation par lots, une ReLU et un max-pooling $3 \times 3$ de pas 2, divisant d'emblée par quatre les dimensions spatiales. Ci-dessous, `ResNet.stem` construit ce module d'entrée.

<!--en:77b9068d-->
Le *corps* se compose de quatre *étapes*, chacune empilant `num_residuals` blocs résiduels à nombre de canaux constant. Comme le module d'entrée a déjà sous-échantillonné l'entrée d'un facteur quatre, l'étape 1 conserve sa résolution et ses 64 canaux intacts ; chaque étape suivante débute par un bloc de projection de pas 2 qui divise par deux la hauteur et la largeur tout en doublant le nombre de canaux. La méthode `stage` construit une telle étape.

<!--en:8345e519-->
Pour parachever le modèle, la *tête* reprend le schéma de NiN et GoogLeNet : un pooling global par moyenne suivi d'une unique couche linéaire de classification. Tout comme dans `VGG`, l'argument `arch` précise `(num_residuals, num_channels)` pour chaque étape, tous les poids convolutifs et linéaires utilisent l'initialisation de He, et l'unique biais de la couche de sortie est initialisé à zéro.

<!--en:4b5dad34-->
Placer deux blocs résiduels dans chacune des quatre étapes donne *ResNet-18* : quatre étapes $\times$ quatre convolutions $3 \times 3$ (sans compter les projections $1 \times 1$ des raccourcis), auxquelles s'ajoutent la convolution $7 \times 7$ du module d'entrée et la couche linéaire finale, totalisent 18 couches paramétrées. ResNet-34 utilise `(3, 4, 6, 3)` blocs par étape, tandis que les variantes plus profondes (ResNet-50, -101 et -152) leur substituent des blocs à *goulot d'étranglement* à trois couches ($1 \times 1 \to 3 \times 3 \to 1 \times 1$), qui coïncident avec le cas à un seul groupe du bloc ResNeXt présenté plus loin. La :numref:`fig_resnet18` schématise ResNet-18 de bout en bout.

<!--en:dbec9ebe-->
![ResNet-18 : un module d'entrée convolutif $7\times 7$, quatre étapes de deux blocs résiduels chacune, où le premier bloc des étapes 2, 3 et 4 divise par deux la résolution et double le nombre de canaux, et une tête composée d'un pooling global par moyenne et d'une couche entièrement connectée. Les formes indiquées correspondent à une entrée $96 \times 96$.](../img/arch-resnet18.svg)

<!--en:6aafeea6-->
Suivons les formes tensorielles d'une image monocanal $96 \times 96$ à travers ResNet-18 à mesure que la résolution diminue par paliers et que le nombre de canaux s'élargit jusqu'au pooling global par moyenne.

<!--en:70d292d9-->
### Entraînement

<!--en:ce91f088-->
Pour entraîner `ResNet18`, nous lui associons d'abord le calendrier SGD à échauffement et décroissance cosinus de `DeepNet` via `configure_optimizers`.

<!--en:b890539e-->
Nous ajustons maintenant `ResNet18` sur Fashion-MNIST redimensionné en $96 \times 96$ pendant 10 époques avec une taille du lot de 128 et un taux d'apprentissage de crête `lr=0.1`.

<!--en:9974eeb8-->
La lecture de la dernière entrée de `trainer.history['val_acc']` fournit l'exactitude de validation au terme du calendrier cosinus de 10 époques.

<!--en:c451ee49-->
Après 10 époques, ResNet-18 atteint environ 93 % d'exactitude de validation (avec une variation inférieure à un point sur les trois dernières époques), égalant le VGG de largeur réduite au quart de la :numref:`sec_blocks` avec quatre fois moins de paramètres et en $96 \times 96$ au lieu de $224 \times 224$ pixels. Comme toujours, gardons-nous de surinterpréter une comparaison unique entre familles distinctes où l'architecture, la normalisation et la résolution d'entrée ont toutes changé simultanément ; la démonstration rigoureuse de l'apport de la connexion résiduelle réside dans l'expérience appariée à 20 et 56 couches de la :numref:`subsec_plain_residual`.

<!--en:2d188fba-->
Observons également un signe classique de surapprentissage : ResNet-18 abaisse la perte d'entraînement sous 0,01 tandis que la perte de validation plafonne autour de 0,27 après les toutes premières époques. Avec 11,2 millions de paramètres entraînés sur 60 000 images de vêtements en niveaux de gris, mémoriser l'ensemble d'entraînement est aisé ; refermer cet écart de généralisation exige une augmentation de données et une régularisation plus poussées, ce que nous abordons méthodiquement dans la :numref:`sec_training_recipes`.

<!--en:6792a7b4-->
## ResNeXt et DenseNet

<!--en:b73dedb5-->
Les connexions résiduelles précisent *comment* un bloc transmet son entrée : en l'ajoutant à la transformation apprise par le bloc. Deux successeurs majeurs conservent l'esprit du câblage par raccourci tout en modifiant le bloc lui-même : *ResNeXt* repense les convolutions internes du bloc afin d'accroître le nombre de canaux sans augmenter le volume de calcul, tandis que *DenseNet* remplace les raccourcis additifs par une concaténation de canaux. Nous retrouverons le bloc ResNeXt lors de l'exploration systématique des espaces de conception de réseaux dans la :numref:`sec_cnn-design`.

<!--en:6c893887-->
### ResNeXt

<!--en:a173d36b-->
Des couches plus larges apprennent des représentations plus riches, mais le coût d'une convolution standard projetant $c_\textrm{i}$ canaux vers $c_\textrm{o}$ canaux croît en $c_\textrm{i} c_\textrm{o}$ (:numref:`sec_channels`), si bien que doubler la largeur quadruple à la fois les poids et les opérations arithmétiques. *ResNeXt* :cite:`Xie.Girshick.Dollar.ea.2017` adapte l'idée multi-branches Inception de GoogLeNet (:numref:`sec_googlenet`) en une structure entièrement uniforme où chaque branche possède exactement la même topologie.

<!--en:8c7b6b5b-->
Plus précisément, une *convolution groupée* divise les $c_\textrm{i}$ canaux d'entrée en $g$ groupes disjoints de $c_\textrm{i}/g$ canaux et convolue indépendamment chaque groupe en $c_\textrm{o}/g$ canaux de sortie (en supposant que $g$ divise à la fois $c_\textrm{i}$ et $c_\textrm{o}$). Chaque groupe requiert un noyau de taille $(c_\textrm{i}/g) \times (c_\textrm{o}/g) \times k \times k$, ce qui divise d'un facteur $g$ le nombre total de paramètres et de multiplications-additions sur l'ensemble des $g$ groupes, le ramenant de $c_\textrm{i} c_\textrm{o} k^2$ à $c_\textrm{i} c_\textrm{o} k^2 / g$. (En pratique, le gain en temps réel est généralement inférieur à $g$ parce que les transferts mémoire ne diminuent pas au même rythme que le calcul arithmétique, distinction que nous étudions dans la :numref:`sec_efficient_cnns`.) Historiquement, les convolutions groupées ont fait leur apparition dans AlexNet :cite:`Krizhevsky.Sutskever.Hinton.2012`, qui répartissait trois de ses cinq couches convolutives en deux groupes afin de tenir sur deux GPU.

<!--en:0cdd3ac3-->
Comme des groupes indépendants ne peuvent pas échanger d'information par eux-mêmes, le bloc ResNeXt (:numref:`fig_resnext_block`) encadre une convolution groupée $3 \times 3$ entre deux convolutions denses $1 \times 1$ : la première projette $c$ canaux d'entrée sur $b$ canaux de *goulot d'étranglement*, et la seconde reprojette vers $c$ canaux en mélangeant l'ensemble des groupes. Les deux couches $1 \times 1$ emploient $2cb$ poids et la couche $3 \times 3$ groupée en utilise $9b^2/g$. Lors d'un sous-échantillonnage, le pas de 2 est porté par la convolution $3 \times 3$ plutôt que par la première projection $1 \times 1$, et le raccourci suit la même structure que `Residual`.

<!--en:d785bcfb-->
Pour mesurer numériquement ce que signifie « plus large à coût égal », comparons un bloc à goulot d'étranglement standard de ResNet-50 ($c = 256$, $b = 64$, $g = 1$), qui emploie $2 \cdot 256 \cdot 64 + 9 \cdot 64^2 = 69{,}632$ poids, au bloc ResNeXt de la :numref:`fig_resnext_block` ($b = 128$, $g = 32$), qui utilise $2 \cdot 256 \cdot 128 + 9 \cdot 128^2/32 = 70{,}144$ poids : la largeur interne du goulot d'étranglement double pour moins de 1 % de poids supplémentaires. Sur ImageNet, ce simple compromis abaisse l'erreur top-1 de ResNet-50 de 23,9 % à 22,2 % :cite:`Xie.Girshick.Dollar.ea.2017`.

<!--en:b595fbd7-->
![Le bloc ResNeXt : une convolution $3 \times 3$ groupée comportant $\mathit{g}$ groupes, encadrée par deux convolutions $1 \times 1$ qui mélangent l'information entre les groupes. Le bloc illustré possède $\mathit{c} = 256$ canaux, $\mathit{b} = 128$ canaux de goulot d'étranglement et $\mathit{g} = 32$ groupes de quatre canaux.](../img/arch-resnext-block.svg)

<!--en:f08337d9-->
Ci-dessous, `ResNeXtBlock` reçoit la largeur de sortie `num_channels` ($c$), le nombre de groupes `groups` ($g$) et le rapport de goulot d'étranglement `bot_mul` ($b/c$). Tout comme dans `Residual`, passer `strides=2` divise par deux la hauteur et la largeur et active automatiquement la projection $1 \times 1$ sur le raccourci.

<!--en:ce969008-->
Vérifions qu'un bloc à 32 canaux doté de 16 groupes et de `bot_mul=1` préserve la forme de son tenseur d'entrée.

<!--en:43536b51-->
### DenseNet

<!--en:307785f8-->
Tandis qu'un bloc résiduel additionne sa sortie à son entrée ($\mathbf{x}_k = \mathbf{x}_{k-1} + g_k(\mathbf{x}_{k-1})$), gardant fixe le nombre de canaux et fusionnant caractéristiques anciennes et nouvelles, *DenseNet* (réseau convolutif dense) :cite:`Huang.Liu.Van-Der-Maaten.ea.2017` *concatène* au contraire la sortie de chaque couche à son entrée le long de l'axe des canaux :

<!--en:88f97c2c-->
où $[\cdot, \cdot]$ désigne la concaténation selon les canaux. Rien n'est jamais écrasé : $\mathbf{x}_k$ conserve l'entrée initiale du bloc ainsi que les sorties des $k$ couches précédentes, reliant directement chaque couche à toutes les couches antérieures du bloc. La :numref:`fig_densenet_block` illustre un bloc dense à deux couches.

<!--en:0759dfd9-->
![Un bloc dense à deux couches et taux de croissance 32. Chaque couche ajoute ses 32 canaux de sortie à son entrée, de sorte qu'une entrée à 64 canaux passe à 96 puis à 128 canaux, et chaque couche voit les sorties de toutes les couches qui la précèdent.](../img/arch-densenet-block.svg)

<!--en:faec3e00-->
À l'intérieur d'un bloc dense, chaque convolution adopte l'ordre à pré-activation (normalisation par lots $\to$ ReLU $\to$ convolution sans biais), étudié pour ResNet dans les exercices ci-dessous. Le nombre de nouveaux canaux ajoutés par chaque couche (32 dans la :numref:`fig_densenet_block`) est appelé le *taux de croissance*. Comme le nombre de canaux croît linéairement au sein de chaque bloc dense, DenseNet insère une *couche de transition* entre deux blocs consécutifs, appliquant une convolution $1 \times 1$ pour compresser le nombre de canaux et un pooling par moyenne de pas 2 pour diviser par deux la hauteur et la largeur. Un DenseNet complet empile quatre blocs denses séparés par des couches de transition, à l'image des quatre étapes de ResNet-18 (l'exercice :exref:`ex_resnet-densenet` détaille sa construction et son entraînement).

<!--en:4ef70d83-->
DenseNet a égalé l'exactitude de ResNet sur ImageNet avec moins de paramètres, succès que ses auteurs ont attribué à une réutilisation poussée des caractéristiques. Son inconvénient pratique réside toutefois dans la mémoire des activations. Bien que le nombre de cartes de caractéristiques *distinctes* croisse linéairement avec la profondeur du bloc, une implémentation directe alloue à chaque couche un nouveau tenseur concaténé plus large (ainsi que sa copie normalisée) et les conserve en cache pour la rétropropagation, ce qui fait croître la consommation mémoire de façon *quadratique* avec la profondeur, à moins que des implémentations spécialisées ne recalculent les tenseurs intermédiaires lors de la passe arrière :cite:`pleiss2017memory`. Les raccourcis résiduels additifs évitent entièrement ce surcoût mémoire, l'une des raisons majeures pour lesquelles les connexions de saut additives se sont imposées comme norme universelle en apprentissage profond.

<!--en:c29e608b-->
Les connexions de saut par concaténation demeurent néanmoins centrales dans une grande famille architecturale : le *U-Net* :cite:`Ronneberger.Fischer.Brox.2015` pour la segmentation d'images, qui sous-échantillonne une image étape par étape avant de la sur-échantillonner jusqu'à sa pleine résolution, en concaténant chaque carte de caractéristiques sur-échantillonnée avec la carte haute résolution correspondante issue de la branche d'encodage. Comme la concaténation n'intervient qu'une seule fois par échelle spatiale plutôt qu'à chaque couche, l'empreinte mémoire reste modérée ; cette même ossature U-Net a ensuite propulsé les modèles modernes de diffusion d'images (:numref:`sec_diffusion-images`).

<!--en:30ac03ff-->
## Résumé

<!--en:6208eea3-->
De façon surprenante, empiler davantage de couches dans un réseau simple doté de normalisation par lots peut *accroître* la perte d'entraînement par rapport à un modèle moins profond, alors même que la classe de fonctions de l'architecture plus profonde contient strictement celle du modèle moins profond. Les blocs résiduels résolvent ce problème de dégradation en apprenant une correction additive $\mathbf{x} + g(\mathbf{x})$ : l'application identité se trouve désormais en $g = 0$, et le raccourci maintient la cohérence des gradients ainsi que la régularité de la surface de perte lorsque la profondeur augmente. Sur Fashion-MNIST, un réseau simple à 56 couches s'entraîne moins bien qu'un modèle à 20 couches, tandis qu'avec des raccourcis résiduels le modèle à 56 couches s'entraîne mieux. Organisés en quatre étapes avec normalisation par lots, les blocs résiduels donnent ResNet-18 (environ 93 % d'exactitude de validation sur Fashion-MNIST en 10 époques) et passent sans difficulté au-delà de 150 couches. ResNeXt élargit les blocs à goulot d'étranglement à coût constant grâce aux convolutions groupées, tandis que DenseNet troque les raccourcis additifs contre la concaténation de caractéristiques au prix d'une consommation mémoire plus élevée. Les connexions résiduelles sont depuis devenues une ossature incontournable de presque toutes les architectures modernes, y compris les transformeurs du :numref:`chap_transformers`.

<!--en:2294243a-->
## Exercices

<!--en:1cfa2051-->
1. **Blocs Inception et blocs résiduels.** Dans l'argument `arch` de GoogLeNet (:numref:`sec_googlenet`), le deuxième bloc de l'étape médiane présente des largeurs de branches $c_1 = 160$, $c_2 = (112, 224)$, $c_3 = (24, 64)$ et $c_4 = 64$, projetant 512 canaux d'entrée sur 512 canaux de sortie. Comparez-le à un bloc `Residual` à 512 canaux doté d'un raccourci identité :
    1. Comptez les poids convolutifs et les multiplications-additions par pixel de sortie pour chacun des deux blocs (en ignorant les biais et les paramètres de normalisation par lots).
    1. Un bloc `Residual` dont la branche produit zéro calcule l'identité sur des entrées positives (ce qui est vérifié dès que le bloc suit une ReLU) ; vérifiez ce que produit `bn2` en mode entraînement et en mode prédiction lorsque `conv2` est annulée, et indiquez quels paramètres de `bn2` rendent le bloc exactement égal à l'identité dans les deux modes. Existe-t-il un choix de paramètres permettant au bloc Inception à quatre branches de calculer l'identité sur des entrées positives ?

<!--en:3d66c141-->
1. **Ordre à pré-activation.** :citet:`He.Zhang.Ren.ea.2016*1` ont placé la normalisation par lots et la ReLU *avant* chaque convolution ($\textrm{BN} \to \textrm{ReLU} \to \textrm{Conv}$) et supprimé la ReLU après addition, de sorte que chaque bloc calcule $\mathbf{x}_k = \mathbf{x}_{k-1} + g_k(\mathbf{x}_{k-1})$ avec une voie identité intacte (le même ordre que celui employé au sein des blocs DenseNet de la :numref:`sec_densenet`).
    1. Pour $K$ blocs empilés à pré-activation, exprimez $\mathbf{x}_K$ en fonction de $\mathbf{x}_0$ et des sorties des branches, puis montrez que la jacobienne $\partial \mathbf{x}_K / \partial \mathbf{x}_0$ contient la matrice identité exacte $\mathbf{I}$ comme terme additif.
    1. Pour $K$ blocs `Residual` standard à post-activation (chacun appliquant une ReLU après l'addition), quel facteur remplace $\mathbf{I}$ dans $\partial \mathbf{x}_K / \partial \mathbf{x}_0$ ?

<!--en:75ba313b-->
1. [code] **Gradients des réseaux simples.** ● :citet:`He.Zhang.Ren.ea.2016` ont observé que les réseaux simples dotés de normalisation par lots ne souffrent pas de disparition du gradient bien qu'ils se dégradent avec la profondeur. Vérifiez cette affirmation sur les quatre réseaux à 20 et 56 couches de la :numref:`subsec_plain_residual` :
    1. À l'initialisation puis après 1 époque d'entraînement, calculez le gradient de la perte sur un mini-lot et tracez la norme de Frobenius du gradient des poids de chaque couche convolutive en fonction de son indice de couche pour les quatre réseaux. Les gradients du réseau simple à 56 couches s'annulent-ils vers l'entrée ?
    1. Entraînez le réseau simple à 56 couches pendant 20 époques au lieu de 5. Sa perte d'entraînement rattrape-t-elle celle du réseau simple à 20 couches ?

<!--en:c8b7e14f-->
1. [code] **ResNet-34 et les goulots d'étranglement de ResNet-50.** ● Le tableau 1 présenté par :citet:`He.Zhang.Ren.ea.2016` définit ResNet-18 jusqu'à ResNet-152 selon la profondeur de chaque étape et le type de bloc.
    1. Construisez ResNet-34 (`arch=((3, 64), (4, 128), (6, 256), (3, 512))`) à l'aide de `ResNet` et comparez son nombre de paramètres à celui de `ResNet18`.
    1. ResNet-50 remplace le bloc `Residual` à deux couches par un bloc à goulot d'étranglement à trois couches ($1 \times 1$ réduisant la largeur d'un facteur $4\times$, $3 \times 3$, puis $1 \times 1$ rétablissant la largeur, implémenté par `ResNeXtBlock` avec `groups=1, bot_mul=0.25`) pour des sorties d'étape $4\times$ plus larges `(256, 512, 1024, 2048)`. Comparez le nombre de paramètres et de multiplications-additions d'un bloc à goulot d'étranglement de ResNet-50 de largeur $4c$ à ceux d'un bloc `Residual` de ResNet-34 de largeur $c$, puis redéfinissez `stage` dans une sous-classe de `ResNet` pour construire ResNet-50 et vérifiez son nombre total de paramètres.

<!--en:0bb65924-->
1. [code] **Raccourci de sous-échantillonnage ResNet-D.** Dans un bloc `Residual` de pas 2, la convolution $1 \times 1$ de pas 2 du raccourci n'échantillonne qu'une position spatiale sur quatre et ignore les trois autres. :citet:`He.Zhang.Zhang.ea.2019` la remplacent par un pooling par moyenne $2 \times 2$ de pas 2 suivi d'une convolution $1 \times 1$ de pas 1 et d'une normalisation par lots. Implémentez ce raccourci ResNet-D dans une sous-classe de `Residual`, vérifiez qu'il laisse inchangés les formes de sortie et le nombre de paramètres, puis comparez son exactitude de validation à 10 époques sur Fashion-MNIST à celle de `ResNet18` sur plusieurs exécutions.

<!--en:9e4e8c78-->
1. [code] **ResNet-18 à pré-activation.** ● Implémentez le bloc à pré-activation introduit par :citet:`He.Zhang.Ren.ea.2016*1` sous forme de variante de `Residual`, redéfinissez `stage` dans une sous-classe de `ResNet` pour l'empiler et comparez sa courbe d'entraînement à celle de `ResNet18`.

<!--en:fecf63c0-->
1. [code] **DenseNet.** ● Construisez et entraînez le DenseNet de la :numref:`sec_densenet`, puis comptabilisez ses paramètres et sa mémoire des activations.
    1. Implémentez un `DenseBlock` qui applique `num_convs` unités de forme $(\textrm{BN} \to \textrm{ReLU} \to \textrm{Conv}_{3\times 3}\text{ without bias})$ et concatène chaque sortie de `growth_rate` canaux à son entrée le long de l'axe des canaux, ainsi qu'une couche de transition $(\textrm{BN} \to \textrm{ReLU} \to \textrm{Conv}_{1\times 1}\text{ without bias} \to \textrm{AvgPool}_{2\times 2, s=2})$. Vérifiez sur une entrée à 3 canaux qu'un bloc dense de 2 convolutions et de taux de croissance 10 renvoie $3 + 10 + 10 = 23$ canaux, et qu'une couche de transition à 10 canaux les ramène à 10 tout en divisant par deux la hauteur et la largeur.
    1. Assemblez un DenseNet à partir du module d'entrée de `ResNet`, de quatre blocs denses de 4 convolutions chacun avec un taux de croissance de 32, de couches de transition qui divisent par deux le nombre de canaux entre deux blocs denses consécutifs, et d'un module $\textrm{BN} \to \textrm{ReLU}$ placé avant la tête de `ResNet`. Entraînez-le sur Fashion-MNIST en $96 \times 96$ et comparez son nombre de paramètres, son exactitude de validation et son temps par époque à ceux de `ResNet18`.
    1. Considérez un bloc dense dont les $n$ convolutions émettent chacune $r$ canaux à partir d'une entrée à $c$ canaux, face à $n$ blocs `Residual` de largeur constante $c$. Dans une implémentation naïve qui conserve chaque tenseur d'entrée concaténé pour la passe arrière, combien de canaux la $i$-ème convolution consomme-t-elle, et quelle est leur somme pour $i = 1, \ldots, n$ ? Comparez cette somme aux $2nc$ canaux conservés par $n$ blocs résiduels ainsi qu'aux $c + nr$ canaux distincts stockés par :citet:`pleiss2017memory` pour $c = 64, r = 32, n = 6$.
   :exlabel:`ex_resnet-densenet`

<!--en:a60bc53b-->
[Discussions](https://d2l.discourse.group/t/85)

<!--en:3813142b-->
[Discussions](https://d2l.discourse.group/t/86)

<!--en:8ff75b28-->
[Discussions](https://d2l.discourse.group/t/8737)

<!--en:21ad2648-->
[Discussions](https://d2l.discourse.group/t/18006)

<!--en:b6e21988-->
Réseaux résiduels : ResNet, ResNeXt et DenseNet<br>**paradoxe de la dégradation · classes de fonctions emboîtées · raccourcis additifs · ResNet-18 · convolutions groupées et concaténation**

<!--en:2270986f-->
::: {.slide title="Le paradoxe de la dégradation dans les réseaux simples profonds"}

<!--en:0156804f-->
[Motivation et énigme d'optimisation]{.kicker}

<!--en:2fdab455-->
- **Les réseaux simples plus profonds ajustent moins bien les données d'entraînement :** un réseau convolutif simple à 56 couches termine avec une perte d'*entraînement* plus élevée ($\approx 0.28$) qu'un réseau simple à 20 couches ($0.20$), ce qui exclut tout surapprentissage.

<!--en:0abde548-->
- **Démonstration constructive d'existence :** recopier le réseau à 20 couches et fixer les 36 couches restantes à l'identité $f(\mathbf{x}) = \mathbf{x}$ prouve qu'une solution plus profonde de perte $\le 0.20$ existe ; la SGD échoue simplement à approcher $f(\mathbf{x}) = \mathbf{x}$ à travers des couches simples non linéaires.

<!--en:312c253c-->
::: {.slide title="Les classes de fonctions emboîtées garantissent une amélioration monotone"}

<!--en:5e8a4952-->
[Cadre théorique]{.kicker}

<!--en:d926bdde-->
Soit une suite de familles de modèles $\mathcal{F}_1, \mathcal{F}_2, \ldots, \mathcal{F}_K$ cherchant à approcher une application cible $f^*$ :

<!--en:148e4bc2-->
- **Classes non emboîtées ($\mathcal{F} \not\subseteq \mathcal{F}'$) :** agrandir une couche sans préserver les applications existantes peut éloigner toute la classe de $f^*$.

<!--en:e5cc70df-->
- **Classes emboîtées ($\mathcal{F} \subseteq \mathcal{F}'$) :** garantissent que la meilleure perte atteignable ne se dégrade jamais avec la profondeur :
  $$\mathcal{F} \subseteq \mathcal{F}' \implies \min_{f \in \mathcal{F}'} L(f) \le \min_{f \in \mathcal{F}} L(f)$$

<!--en:87f897b9-->
- **Le fossé d'optimisation :** une couche simple $\textrm{ReLU}(\textrm{BN}(\mathbf{W}\mathbf{x}))$ *peut* représenter $\mathbf{x}$ sur $\mathbf{x} \ge 0$, si bien que les classes simples sont emboîtées en théorie, mais l'identité correspond à une configuration intérieure délicate des poids que la SGD ne parvient pas à atteindre.

<!--en:6d68295f-->
::: {.slide title="Blocs résiduels : apprendre des corrections à l'identité"}

<!--en:836521cf-->
[Le bloc résiduel]{.kicker}

<!--en:352c74d5-->
Au lieu de contraindre un bloc empilé à paramétrer directement l'application voulue $f(\mathbf{x})$, un bloc résiduel apprend la correction *résiduelle* $g(\mathbf{x}) = f(\mathbf{x}) - \mathbf{x}$ et réajoute l'entrée via une connexion de raccourci :

<!--en:cba7621a-->
- **L'identité se situe à l'origine ($g(\mathbf{x}) = \mathbf{0}$) :**
  $$f(\mathbf{x}) = \mathbf{x} + g(\mathbf{x})$$

<!--en:19a9f8bd-->
- **Réduction triviale d'un bloc à l'identité :** ramener la transformation du bloc à $\mathbf{x}$ exige seulement de pousser vers zéro les poids (ou les paramètres finaux $\gamma_2, \beta_2$ de BatchNorm) de la branche résiduelle $g$.

<!--en:f107f1ae-->
- **Préconditionnement autour de l'identité :** même lorsque $g(\mathbf{x}) \neq \mathbf{0}$, apprendre de petits raffinements perturbatifs autour de $\mathbf{x}$ est beaucoup mieux conditionné qu'apprendre à partir de zéro une transformation complète proche de l'identité.

<!--en:ede30e22-->
::: {.slide title="L'autoroute identité des gradients à travers la profondeur"}

<!--en:45a1a20f-->
[Analyse de la jacobienne rétropropagée]{.kicker}

<!--en:958253b1-->
- **Identité additive $\mathbf{I}$ :** déroule $\mathbf{x}_L = \mathbf{x}_\ell + \sum g_k$, acheminant directement les gradients amont $\partial L / \partial \mathbf{x}_L$ vers les premières couches $\mathbf{x}_\ell$ sans multiplication à travers les matrices de poids intermédiaires.

<!--en:dbc5ca70-->
::: {.slide title="Raccourcis identité et raccourcis de projection 1×1"}

<!--en:c92c7fa9-->
[Topologie du bloc]{.kicker}

<!--en:5d018d98-->
Le bloc `Residual` élémentaire de ResNet empile deux convolutions $3\times 3$ sans biais avec normalisation par lots, ajoute le raccourci avant la seconde ReLU et recourt à une projection $1\times 1$ dès que les dimensions changent :

<!--en:e249fb2e-->
- **Raccourci identité (à gauche, même forme) :** lorsque $c_{\textrm{o}} = c_{\textrm{i}}$ et que le pas vaut $s = 1$, $\mathbf{x}$ est ajouté directement avec **zéro paramètre supplémentaire**.

<!--en:d69c0764-->
- **Raccourci de projection (à droite, sous-échantillonnage) :** lorsque $c_{\textrm{o}} \neq c_{\textrm{i}}$ ou que le pas vaut $s = 2$, une convolution $1\times 1$ de pas $s$ suivie de BatchNorm projette $\mathbf{x}$ pour adapter la taille spatiale et le nombre de canaux.

<!--en:878951c7-->
- **Condition d'annulation de la branche :** fixer $\gamma_2 = \beta_2 = 0$ dans la seconde BatchNorm annule la branche résiduelle tant en mode entraînement qu'en mode évaluation, restituant $\textrm{ReLU}(\mathbf{x}) = \mathbf{x}$ pour $\mathbf{x} \ge 0$.

<!--en:b75c468c-->
::: {.slide title="Implémenter le bloc résiduel" except="jax"}

<!--en:a4fbb6b9-->
[Implémentation en code]{.kicker}

<!--en:7238f9e5-->
Activer `use_1x1conv` ou fixer `strides != 1` met en service le raccourci de projection $1\times 1$ composé de `conv3` + `bn3` :

<!--en:cb5c1623-->
::: {.slide title="Implémenter le bloc résiduel : convolutions" only="jax"}

<!--en:a4fbb6b9-2-->
[Implémentation en code]{.kicker}

<!--en:7238f9e5-2-->
Activer `use_1x1conv` ou fixer `strides != 1` met en service le raccourci de projection $1\times 1$ composé de `conv3` + `bn3` :

<!--en:376dc88d-->
::: {.slide title="Implémenter le bloc résiduel : raccourci et propagation avant" only="jax"}

<!--en:fd54fe25-->
::: {.slide title="Vérifier la préservation de forme et le sous-échantillonnage de pas 2"}

<!--en:b1e57915-->
[Vérification des formes du bloc]{.kicker}

<!--en:f80f8026-->
::: {.slide title="Test contrôlé : réseaux simples et ResNets à 20 et 56 couches"}

<!--en:609d293c-->
[Reproduction de la dégradation]{.kicker}

<!--en:a6240732-->
Pour tester proprement la dégradation sur Fashion-MNIST en $28\times 28$, construction de `DeepNet` ($6n+2$ couches : un module d'entrée $3\times 3$ à 16 canaux, trois étapes de $n$ blocs de largeurs 16, 32, 64 et une tête linéaire après pooling) et comparaison de `plain_block` face à `Residual` pour $n=3$ (20 couches) et $n=9$ (56 couches) :

<!--en:9489ec14-->
- **Les réseaux simples se dégradent (perte $56 > 20$) :** le réseau simple à 56 couches (tirets rouges) reste strictement *au-dessus* du réseau simple à 20 couches (tirets bleus) à chaque époque, terminant à une perte d'entraînement de **$0.25\text{--}0.30$ contre $0.20$**.

<!--en:4b933554-->
- **Les raccourcis résiduels inversent l'ordre (perte $56 < 20$) :** l'ajout de raccourcis sans aucun paramètre supplémentaire dans le tronc abaisse le ResNet à 56 couches (trait plein rouge) à **$0.15\text{--}0.17$**, battant les deux modèles à 20 couches ($\approx 0.19$).

<!--en:bd41cc28-->
::: {.slide title="Architecture de ResNet-18 : module d'entrée, quatre étapes et tête avec pooling"}

<!--en:1cb9acb5-->
[Architecture de ResNet-18]{.kicker}

<!--en:4d7d3831-->
À pleine échelle, ResNet inscrit quatre étapes résiduelles dans le gabarit module d'entrée–corps–tête de GoogLeNet :

<!--en:cb9e0c1b-->
- **Module d'entrée de sous-échantillonnage 4× (1 couche de poids) :** une convolution $7\times 7$ à 64 canaux de pas 2 ($p=3$) + BatchNorm + ReLU + max-pooling $3\times 3$ de pas 2 ($p=1$) projette $96\times 96 \to 24\times 24$.

<!--en:7402d91d-->
- **Quatre étapes résiduelles (16 couches de poids) :** chaque étape empile 2 blocs `Residual` de largeurs $(64, 128, 256, 512)$. L'étape 1 maintient $24\times 24$ ; les étapes 2–4 s'ouvrent sur un bloc de projection de pas 2 ($24$ $\to$ $12$ $\to$ $6$ $\to$ $3$).

<!--en:f029ef7a-->
- **Tête avec pooling (1 couche de poids) :** pooling global par moyenne + couche linéaire $512 \to 10$ ($1 + 16 + 1 = 18$ couches, **11,18M de paramètres**).

<!--en:9bfa17c0-->
::: {.slide title="Construction des étapes et suivi des formes dans ResNet-18" layout="tall-output"}

<!--en:a1b2534c-->
[Gabarit d'étape et formes]{.kicker}

<!--en:d50d524c-->
Dans `ResNet.stage`, le premier bloc des étapes 2, 3 et 4 (`not first_block`) divise par deux la hauteur et la largeur tout en doublant le nombre de canaux :

<!--en:906819fe-->
::: {.slide title="Entraîner ResNet-18 sur Fashion-MNIST"}

<!--en:3078e51d-->
[Résultats expérimentaux]{.kicker}

<!--en:e48c6213-->
Comme une normalisation par lots suit chaque convolution, ResNet-18 s'entraîne de manière fiable au taux d'apprentissage de crête $\eta_0 = 0.1$ sur 10 époques sur Fashion-MNIST en $96\times 96$ :

<!--en:653412df-->
- **Haute exactitude avec $4\times$ moins de poids que VGG :** atteint **$\approx 93\%$** d'exactitude de validation avec $11.2\text{M}$ de paramètres ($319\text{M}$ de multiplications-additions en $96\times 96$), égalant le VGG de largeur réduite au quart ($43.1\text{M}$ de paramètres en $224\times 224$).

<!--en:de20ae78-->
- **Écart de mémorisation sans régularisation moderne :** ResNet-18 abaisse la perte d'entraînement sous $0.01$ tandis que la perte de validation plafonne près de $0.27$, ce qui motive les recettes d'augmentation de données et de régularisation de la §{sec_training_recipes}.

<!--en:3f3fd74a-->
::: {.slide title="ResNeXt : goulots d'étranglement élargis par convolutions groupées"}

<!--en:ce700238-->
[ResNeXt et cardinalité]{.kicker}

<!--en:fb7cd37a-->
Doubler le nombre de canaux quadruple le coût d'une convolution dense ($c_{\textrm{i}} c_{\textrm{o}} k^2$). *ResNeXt* (Xie et al., 2017) élargit le goulot d'étranglement interne à coût constant en partitionnant la convolution $3\times 3$ en $g$ groupes indépendants (*cardinalité*) :

<!--en:63b8636d-->
- **Économie de la couche $3\times 3$ groupée :** diviser $b$ canaux de goulot d'étranglement en $g$ groupes de $b/g$ canaux réduit le nombre de poids $3\times 3$ d'un facteur $g$, passant de $9b^2$ à $9(b/g)^2 \cdot g = 9b^2/g$.

<!--en:dbeabe0f-->
- **Mélange complet $1\times 1$ :** encadre la couche $3\times 3$ groupée entre deux convolutions denses $1\times 1$ ($c \to b$ et $b \to c$, coûtant $2cb$ poids) afin que les groupes échangent de l'information à chaque bloc.

<!--en:60e6ed72-->
- **Plus large à coût égal :** ResNet-50 ($c=256, b=64, g=1$) utilise $2(256)(64) + 9(64^2) = 69{,}632$ poids ; ResNeXt-50 ($b=128, g=32$) double la largeur du goulot d'étranglement à $128$ en utilisant $2(256)(128) + 9(128^2)/32 = 70{,}144$ poids (+0,7 %), ramenant l'erreur top-1 sur ImageNet de **23,9 % à 22,2 %**.

<!--en:498b2b8d-->
::: {.slide title="Implémenter le bloc ResNeXt" except="jax,tensorflow"}

<!--en:9b7d005a-->
[Code de ResNeXt]{.kicker}

<!--en:3a085d5d-->
`ResNeXtBlock` généralise `Residual` et le goulot d'étranglement de ResNet-50 en un unique module réutilisable :

<!--en:ab635393-->
::: {.slide title="Implémenter le bloc ResNeXt : convolutions" only="jax"}

<!--en:9b7d005a-2-->
[Code de ResNeXt]{.kicker}

<!--en:3a085d5d-2-->
`ResNeXtBlock` généralise `Residual` et le goulot d'étranglement de ResNet-50 en un unique module réutilisable :

<!--en:ff43aa48-->
::: {.slide title="Implémenter le bloc ResNeXt : raccourci et propagation avant" only="jax"}

<!--en:9bbd7673-->
::: {.slide title="Implémenter le bloc ResNeXt : convolutions" only="tensorflow"}

<!--en:9b7d005a-3-->
[Code de ResNeXt]{.kicker}

<!--en:3a085d5d-3-->
`ResNeXtBlock` généralise `Residual` et le goulot d'étranglement de ResNet-50 en un unique module réutilisable :

<!--en:f2c5645c-->
::: {.slide title="Implémenter le bloc ResNeXt : raccourci et propagation avant" only="tensorflow"}

<!--en:d23096d6-->
::: {.slide title="DenseNet : concaténation et mémoire quadratique des activations"}

<!--en:f60f1971-->
[DenseNet et topologies de saut]{.kicker}

<!--en:8cd321fd-->
Au lieu de sommer $\mathbf{x}_k = \mathbf{x}_{k-1} + g_k(\mathbf{x}_{k-1})$, *DenseNet* (Huang et al., 2017) concatène la sortie de chaque couche, de *taux de croissance* $r$ canaux, à l'ensemble des cartes de caractéristiques précédentes :

<!--en:7394b097-->
- **Réutilisation explicite des caractéristiques :**
  $$\mathbf{x}_k = [\mathbf{x}_{k-1},\; f_k(\mathbf{x}_{k-1})]$$
  Après $n$ couches sur une entrée à $c$ canaux, le tenseur compte $c + n r$ canaux, et des couches de transition (convolution $1\times 1$ + pooling par moyenne $2\times 2$) compressent la largeur entre blocs denses.

<!--en:074c3fd7-->
- **Pourquoi les raccourcis additifs se sont imposés en pratique (écueil mémoire) :** un DenseNet naïf alloue à chaque couche $i=1,\ldots,n$ un nouveau tampon concaténé de largeur $c + (i-1)r$ pour la rétropropagation, coûtant $\sum_{i=1}^n (c + (i-1)r) = nc + \frac{n(n-1)}{2}r = \Theta(n^2 r)$ en mémoire des activations (par exemple $10{,}368$ canaux contre $3{,}072$ pour ResNet avec $n=24, c=64, r=32$).

<!--en:939e954f-->
::: {.slide title="ResNets à pré-activation et connexions de saut U-Net"}

<!--en:274d47c8-->
[Variantes et extensions]{.kicker}

<!--en:80eceb16-->
- **ResNet à pré-activation (He et al., 2016b) :** déplace $\textrm{BN} \to \textrm{ReLU} \to \textrm{Conv}$ à l'intérieur de $g(\mathbf{x})$ et supprime la ReLU après addition pour obtenir un terme jacobien identité $\mathbf{I}$ exact à toute profondeur.

<!--en:c258091b-->
- **Raccourci ResNet-D (He et al., 2019) :** place un AvgPool $2 \times 2$ de pas 2 avant une convolution $1 \times 1$ de pas 1 afin que 100 % des pixels soient échantillonnés au lieu de 25 %.

<!--en:207e858a-->
::: {.slide title="Vérification des acquis : raccourcis, coût de ResNeXt et mémoire de DenseNet"}

<!--en:26a317d8-->
[Vérification des acquis]{.kicker}

<!--en:475a3a2c-->
Effectuer ces trois calculs de conception :

<!--en:2d7fb78f-->
1. **Écueil du raccourci de pas 2 (ResNet-D) :** dans un bloc `Residual` de pas 2 appliqué à une carte de caractéristiques $24\times 24$, `conv3` est une convolution $1\times 1$ de pas 2. Quelle fraction des positions spatiales d'entrée $24\times 24$ `conv3` lit-elle réellement, et comment ResNet-D corrige-t-il cela ?

<!--en:25b2759a-->
2. **FLOP de bloc entre ResNet-50 et ResNeXt-50 :** pour $c = 512$, vérifier qu'un goulot d'étranglement de ResNet-50 ($b = 128, g = 1$) et un bloc de ResNeXt-50 ($b = 256, g = 32$) possèdent des nombres de paramètres quasi identiques.

<!--en:24782c56-->
3. **Croissance des canaux dans DenseNet :** un bloc dense reçoit $c = 64$ canaux et exécute $n = 4$ couches avec un taux de croissance $r = 32$. Combien de canaux de sortie en résultent, et combien de canaux d'entrée au total sont lus par l'ensemble des 4 convolutions ?

<!--en:557b98b6-->
**Réponses :**

<!--en:17dd4b9e-->
1. Un noyau $1\times 1$ de pas 2 n'échantillonne qu'une ligne et une colonne paires sur deux, soit **$1/4$ (25 %) des pixels spatiaux**, en ignorant les $75\%$ restants. ResNet-D place en amont une couche sans paramètres de pooling par moyenne $2\times 2$ de pas 2 avant une convolution $1\times 1$ de pas 1 afin que tous les pixels contribuent.

<!--en:f2aecbad-->
2. **ResNet-50 :** $2(512)(128) + 9(128^2) = 131{,}072 + 147{,}456 = 278{,}528$ poids. **ResNeXt-50 :** $2(512)(256) + 9(256^2)/32 = 262{,}144 + 18{,}432 = 280{,}576$ poids ($<0.8\%$ d'écart pour une largeur de goulot d'étranglement doublée d'un facteur $2\times$).

<!--en:c55fdc02-->
3. La largeur de sortie vaut $64 + 4(32) = 192$ canaux. Les 4 couches lisent $64 + 96 + 128 + 160 = 448$ canaux d'entrée concaténés.

<!--en:3f4e4f9a-->
::: {.slide title="Résumé : points clés sur les réseaux résiduels"}

<!--en:d018528e-->
[Résumé]{.kicker}

<!--en:277a8607-->
- **ResNet ($\mathbf{x} + g(\mathbf{x})$) :** place l'identité en $g=0$ ($\mathcal{F} \subseteq \mathcal{F}'$), éliminant la dégradation des réseaux simples profonds pour une mémoire des activations en $O(n \cdot c)$.

<!--en:08978f77-->
- **ResNeXt ($g$ groupes) :** réduit les poids $3 \times 3$ à $9b^2/g$, doublant la largeur $b$ du goulot d'étranglement à nombre de FLOP égal.

<!--en:7fab2417-->
- **DenseNet ($[\mathbf{x}, f(\mathbf{x})]$) :** concatène les caractéristiques avec un taux de croissance $r$ pour une mémoire naïve des activations en $O(n^2 r)$.
