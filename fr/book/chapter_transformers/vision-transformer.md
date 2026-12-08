<!--en:7fa7f22f-->
# Transformeur de vision (ViT)

<!--en:c6fa6769-->
Les réseaux de neurones convolutifs (:numref:`chap_cnn`, :numref:`chap_modern_cnn`) inscrivent directement dans leur architecture deux a priori géométriques sur les images : la **localité spatiale** (un noyau $k \times k$ ne couple que des pixels voisins) et l'**équivariance par translation** (les mêmes poids de noyau glissent sur chaque position $(r, c)$). Un encodeur transformeur bidirectionnel standard (:numref:`sec_transformer`), dépourvu de *toute* notion intégrée de voisinage sur une grille 2D ou d'équivariance par décalage, peut-il classer des images de manière compétitive ?

<!--en:53060e18-->
L'application directe de l'auto-attention aux pixels individuels présente un coût quadratique en nombre de pixels : même une image de taille $96 \times 96$ compte $9{,}216$ pixels ($9216^2 \approx 8.5 \times 10^7$ paires d'attention par tête). :citet:`Dosovitskiy.Beyer.Kolesnikov.ea.2021` ont introduit le **transformeur de vision** (vision transformer, **ViT**) (:numref:`fig_vit`) en segmentant une image en jetons selon une grille de **patchs** disjoints de taille $p \times p$ : une image $96 \times 96$ découpée avec une taille de patch $p = 16$ devient une courte séquence de $m = (96 / 16)^2 = 36$ jetons de patchs. Chaque patch est projeté vers une largeur $d$, un jeton apprenable `<cls>` est placé en tête, des plongements positionnels 1D appris sont ajoutés, puis les 37 jetons traversent $L$ blocs de transformeur bidirectionnels pré-normalisés.

<!--en:87b0b119-->
## Les patchs comme jetons (`PatchEmbedding`)

<!--en:a07ebd71-->
Découper un tenseur d'image de forme $(B, C, H, W)$ en patchs disjoints de taille $p \times p$ et appliquer à chaque patch une projection linéaire partagée $\mathbb{R}^{C p^2} \to \mathbb{R}^d$ équivaut exactement à une **convolution 2D de noyau $p \times p$, de pas $p$ et à $d$ canaux de sortie**, suivie de l'aplatissement de la grille spatiale 2D de hauteur $H/p$ et de largeur $W/p$ en une séquence de $m = (H/p)(W/p)$ vecteurs de jetons :

<!--en:3ac60a92-->
Sur un mini-lot de quatre images monocanal de taille $96 \times 96$ avec une taille de patch $p = 16$, `PatchEmbedding` produit $(96 / 16)^2 = 36$ jetons de patchs de largeur $d = 512$ :

<!--en:14fec1c0-->
## L'architecture du transformeur de vision

<!--en:4bc4497f-->
![Le transformeur de vision sur une image $96 \times 96$. Une convolution à pas transforme la grille $6 \times 6$ de patchs $16 \times 16$ en 36 jetons. Un jeton appris « &lt;cls&gt ; » est ajouté en tête et des plongements positionnels appris sont additionnés ; $L$ blocs de transformeur pré-normalisés traitent l'ensemble des 37 jetons, puis une tête linéaire classe la représentation finale du jeton « &lt;cls&gt ; ».](../img/mdl-transformers-vit.svg)

<!--en:c5faa4f9-->
### Le bloc encodeur (`ViTBlock`)

<!--en:a7eda102-->
Suivant :citet:`Dosovitskiy.Beyer.Kolesnikov.ea.2021`, `ViTBlock` hérite de notre bloc configurable `d2l.TransformerBlock` (:numref:`sec_transformer-block`) avec `LayerNorm` en pré-normalisation et un MLP `GELU` à deux couches de largeur cachée paramétrable `mlp_num_hiddens`. Les projections d'attention n'ont pas de biais par défaut (`use_bias=False`), tandis que les deux couches linéaires du MLP et la `LayerNorm` conservent les leurs :

<!--en:147edaf3-->
### Le jeton `<cls>`, les plongements positionnels et `ViT`

<!--en:47ddf104-->
Pour agréger les $m$ représentations de patchs en un unique vecteur à l'échelle de l'image sans privilégier d'emplacement spatial particulier, `ViT` préfixe à l'indice $0$ un vecteur de paramètres apprenable `cls_token` de forme $(1, 1, d)$, ajoute une table apprenable de plongements positionnels `pos_embedding` de forme $(1, m + 1, d)$ sur les $m + 1$ positions, exécute $L$ couches `ViTBlock`, normalise par `LayerNorm` et transmet l'indice $0$ (`X[:, 0]`) à une tête linéaire de classification :

<!--en:f22fafe5-->
## Entraînement sur Fashion-MNIST

<!--en:4f512446-->
### Une première exécution

<!--en:ff8ef1e7-->
Nous entraînons un `ViT` à 2 blocs ($d = 512, d_{\textrm{mlp}} = 2048, H = 8, L = 2, p = 16$, $\approx 6.5\textrm{M}$ de paramètres) sur Fashion-MNIST redimensionné en $96 \times 96$ pendant 10 époques à l'aide d'AdamW ($\lambda = 0.05$) avec échauffement linéaire et décroissance cosinusoïdale du taux d'apprentissage :

<!--en:865738b7-->
Avant l'entraînement, nous instancions `model = vit()` et sauvegardons une copie de ses plongements positionnels aléatoires initiaux de patchs `pos_init` afin de mesurer ultérieurement quelle structure spatiale l'entraînement apporte au-delà de l'initialisation :

<!--en:c6cefe6e-->
L'ajustement de `model` pendant 10 époques avec `d2l.Trainer` atteint environ $89\%$ d'exactitude de validation sur les images Fashion-MNIST suréchantillonnées en $96 \times 96$ :

<!--en:952c0308-->
### Rôle de la position spatiale et topologie apprise de la grille 2D

<!--en:6073c5ae-->
Sans `pos_embedding`, `ViT` est **invariant par permutation** sur les $m = 36$ patchs : toute permutation des 36 patchs ne fait que permuter les lignes $1 \dots 36$ de chaque matrice d'attention et laisse la ligne $0$ (`<cls>`) strictement inchangée. Avec `pos_embedding` appris, le patch $k$ reçoit le vecteur positionnel $\mathbf{p}_k$ associé à l'emplacement $k$ où il atterrit. Nous pouvons évaluer à quel point le `ViT` entraîné s'appuie sur l'agencement spatial en permutant les 36 patchs de chaque image de validation selon 5 permutations aléatoires au moment du test (`shuffled_accuracy`) :

<!--en:7f33e8c4-->
L'évaluation de `shuffled_accuracy` sur cinq permutations aléatoires fixées des $36$ patchs mesure l'ampleur de la chute d'exactitude lorsque la disposition spatiale est brouillée au moment du test :

<!--en:3d7fc488-->
Brouiller l'agencement $6 \times 6$ des patchs fait chuter l'exactitude de validation d'environ 0,89 à environ 0,25–0,45 selon la permutation : le `ViT` entraîné dépend donc fortement de l'emplacement de chaque patch. Le score demeure néanmoins bien au-dessus du niveau aléatoire de 0,1 car les textures locales des patchs $16 \times 16$, telles qu'un talon de chaussure ou la découpe d'un col, suffisent déjà à identifier plusieurs grandes classes de vêtements à la manière d'un « sac de patchs ».

<!--en:72056fdd-->
La table positionnelle 1D non structurée `pos_embedding` ($36 \times d$) découvre-t-elle véritablement la géométrie 2D de la grille d'image $6 \times 6$ ? Le calcul de la similarité cosinus moyenne entre vecteurs de position de patchs en fonction de leur distance 2D $\max(|r - r'|, |c - c'|)$ sur la grille $6 \times 6$ (`grid_similarity`) répond à cette question ; à titre de référence, nous calculons la même courbe pour un code sinusoïdal 2D, qui encode la grille par construction, ainsi que pour des vecteurs aléatoires, qui ne l'encodent pas :

<!--en:bdde23ef-->
Au bout de dix époques, la réponse est : à peine. Les patchs adjacents (distance 1) et les patchs situés sur des bords opposés (distance 5) ressortent légèrement plus similaires que des vecteurs aléatoires (environ $+0.05$ contre $-0.03$) ; entre les deux, la courbe apprise demeure légèrement négative, et ce que l'entraînement a ajouté au bruit initial est maximal à la distance 5. Le code sinusoïdal 2D, en revanche, décroît d'environ $0.75$ à la distance 1 jusqu'à des valeurs nettement négatives. La structure 2D très nette observée par :citet:`Dosovitskiy.Beyer.Kolesnikov.ea.2021` dans les plongements positionnels de ViT n'émerge qu'au terme d'entraînements beaucoup plus longs sur des jeux de données bien plus vastes.

<!--en:03bd98aa-->
## Comparaison avec un réseau convolutif à nombre égal de paramètres

<!--en:ce0809f3-->
Comment notre `ViT` de 6,5M de paramètres se comporte-t-il sur ce jeu de données de 60 000 images face à un réseau convolutif de référence de type ResNet à nombre égal de paramètres (`CompactResNet`, $\approx 6.5\textrm{M}$ de paramètres) entraîné pendant 10 époques avec exactement le même programme cosinusoïdal AdamW ?

<!--en:dc9fe370-->
Nous créons une fabrique `compact_cnn` et instancions `cnn` avec un taux d'apprentissage maximal de $10^{-3}$ :

<!--en:5a68eccd-->
L'entraînement de `CompactResNet` pendant 10 époques (accompagné d'une seconde graine tant pour `CompactResNet` que pour `ViT` afin de vérifier la stabilité entre exécutions) compare les deux architectures sous le même budget exact de $6.5\textrm{M}$ de paramètres :

<!--en:bbbe1ed4-->
La superposition des trajectoires d'exactitude de validation sur 10 époques de `ViT` et de `CompactResNet` met en lumière l'écart d'efficacité en données tout au long de l'entraînement :

<!--en:72ac6143-->
Sur un petit jeu de données de 60 000 images sans augmentation de données ni préentraînement à grande échelle, `CompactResNet` converge plus vite et termine avec environ 5 points de pourcentage d'avance sur `ViT`. Ce constat illustre le compromis fondamental mis en évidence par :citet:`Dosovitskiy.Beyer.Kolesnikov.ea.2021` : la localité 2D et l'équivariance par translation câblées en dur dans un CNN procurent un puissant **biais inductif** (inductive bias) en régime de peu de données, tandis qu'un transformeur de vision apprend de manière souple les relations spatiales à partir des données, restant en retrait par rapport aux CNN sur de petits ensembles non augmentés mais les égalant ou les surpassant lorsqu'il est préentraîné sur des dizaines de millions d'images (ou entraîné avec une forte augmentation de données, de la distillation :cite:`touvron2021training` ou de la reconstruction de patchs masqués :cite:`he2022masked`).

<!--en:30ac03ff-->
## Résumé

<!--en:a0fe5dc4-->
Les **transformeurs de vision (ViT)** convertissent une image de forme $(C, H, W)$ en une séquence de $m = (H/p)(W/p)$ jetons au moyen d'une convolution de pas $p$ (`PatchEmbedding`), placent un jeton `<cls>` en tête, ajoutent des plongements positionnels 1D appris et appliquent un encodeur transformeur bidirectionnel pré-normalisé (:numref:`fig_vit`). Sans plongements positionnels, un ViT est strictement invariant par permutation de ses patchs ; muni de plongements positionnels 1D appris, le modèle entraîné s'appuie fortement sur la disposition des patchs, bien que dix époques sur Fashion-MNIST n'impriment que faiblement la grille 2D dans sa table de positions. Comme ViT ne possède ni la localité 2D ni l'équivariance par translation intégrées aux convolutions, un ResNet de même nombre de paramètres le surpasse lorsqu'il est entraîné de zéro sur de petits jeux de données non augmentés, tandis que ViT dépasse les CNN aux grandes échelles de préentraînement et offre une interface par jetons unifiée pour les modèles multimodaux.

<!--en:2294243a-->
## Exercices

<!--en:189817e5-->
1. **Taille de patch $p$, nombre de paramètres et FLOP d'attention.** Dans le modèle `ViT` en $96 \times 96$, la taille de patch vaut $p = 16$ ($m = 36$ patchs).
   1. Comment évoluent le nombre de paramètres de `PatchEmbedding`, celui de `pos_embedding` et celui des $L$ couches `ViTBlock` lorsque vous réduisez la taille de patch de moitié à $p = 8$ ($m = 144$) ou du quart à $p = 4$ ($m = 576$) ?
   2. Par quel facteur la taille $(m + 1)^2$ de la matrice des scores d'attention par couche croît-elle en passant de $p = 16$ à $p = 8$ puis à $p = 4$ ? Entraînez le `ViT` avec $p = 8$ pendant 10 époques et comparez son temps réel d'exécution ainsi que son exactitude de validation au cas $p = 16$.
   :exlabel:`ex_vision-transformer-parameters-compute`

<!--en:a373a571-->
2. **Lecture sur `<cls>` face au pooling par moyenne globale.** Remplacez la lecture sur le jeton `<cls>` dans `ViT` par un pooling par moyenne globale sur les $m = 36$ jetons de patchs (`self.head(X[:, 1:].mean(1))`, ou en supprimant complètement `cls_token` et en prenant la moyenne des 36 jetons). Entraînez le modèle pendant 10 époques sur Fashion-MNIST et comparez l'exactitude de validation à celle de la lecture sur `<cls>`.

<!--en:d14dd4ce-->
3. **Invariance exacte par permutation sans plongements positionnels.** Fixez `model.pos_embedding` identiquement à zéro et passez `model` en mode évaluation (désactivant le dropout). Démontrez algébriquement, puis vérifiez numériquement sur un lot de validation à $10^{-6}$ près, que l'application de `shuffle_patches(X, perm)` pour toute permutation `perm` de $\{0, \dots, 35\}$ laisse les logits de sortie `model(X)` strictement inchangés.
   :exlabel:`ex_vision-transformer-position-information`

<!--en:dd9df7c7-->
4. **Test statistique de permutation pour la découverte de la grille 2D.** Soit $\Delta$ l'écart de `grid_similarity` entre les patchs adjacents (distance 1 sur la grille) et les patchs à une distance sur la grille $\ge 4$ pour la table entraînée `model.pos_embedding`. Calculez la distribution sous l'hypothèse nulle de $\Delta$ sur 1000 permutations aléatoires des 36 lignes de `pos_embedding`, et indiquez la valeur-$p$ empirique. La structure de grille ténue des plongements positionnels appris se distingue-t-elle significativement du hasard ?
   :exlabel:`ex_vision-transformer-grid-test`

<!--en:676e510d-->
5. **Sensibilité aux translations inférieures au patch face aux translations d'un patch entier.** Dans un CNN, décaler une image d'entrée de $s$ pixels décale les cartes de caractéristiques internes de $s$ pixels (au pas de pooling près). Dans `ViT` ($p = 16$), décaler une image de $s = 16$ pixels (la largeur complète d'un patch) décale simplement chaque patch vers l'emplacement adjacent, tandis qu'un décalage de $s = 8$ pixels (un demi-patch) coupe à travers chaque frontière de patch $16 \times 16$. Évaluez l'exactitude de validation des modèles entraînés `ViT` et `CompactResNet` sur des images de validation décalées vers la droite de $s \in \{0, 2, 4, 8, 12, 16\}$ pixels (avec remplissage par des zéros sur le bord gauche). Pourquoi `ViT` présente-t-il un creux non monotone en $s = 8$ par rapport à $s = 16$ ?

<!--en:2f521364-->
6. **Distance moyenne d'attention au fil de la profondeur.** :citet:`Dosovitskiy.Beyer.Kolesnikov.ea.2021` définissent la **distance moyenne d'attention** d'une tête comme la moyenne pondérée par l'attention de la distance euclidienne 2D en pixels $\sum_{i,j=1}^{36} \alpha_{ij} \, d_{\textrm{pixel}}(i, j) / 36$ entre le patch requête $i$ et le patch clé $j$. Calculez la distance moyenne d'attention de chacune des 8 têtes dans les blocs 1 et 2 du modèle `ViT` entraîné. Les têtes de la première couche portent-elles une attention plus locale que celles de la couche plus profonde, à l'image de la croissance du champ récepteur d'un CNN ?

<!--en:28963ddf-->
[Discussions](https://d2l.discourse.group/t/36778)

<!--en:8981109a-->
Transformeurs pour la vision (ViT)<br>**patchs comme jetons · module d'entrée convolutif à pas · `<cls>` et plongements positionnels · sondage de grille 2D · comparaison CNN à paramètres égaux**

<!--en:108e2d3e-->
::: {.slide title="Pourquoi l'auto-attention au niveau du pixel explose quadratiquement"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:e72d1820-->
- **Jetons de pixels ($96 \times 96$) :** $m = 9{,}216$ jetons $\to$ $m^2 = 84.9\text{M}$ de paires d'attention par tête et par couche ($2.52\text{B}$ de paires sur ImageNet en $224 \times 224$).

<!--en:c5de31ae-->
- **Jetons de patchs $16 \times 16$ (`ViT`) :** découper une image en patchs disjoints $p \times p$ divise la longueur de séquence par $p^2$ ($256\times$) et le nombre de scores d'attention par $p^4$ (**$65{,}536\times$ moins de paires**).

<!--en:89db0573-->
::: {.slide title="Biais inductif : localité des CNN face au mélange global de patchs"}

<!--en:2cd89814-->
[Compromis architectural]{.kicker}

<!--en:6441d104-->
- **Réseaux convolutifs (CNN) :** intègrent la localité spatiale 2D (filtres glissants $k \times k$) et l'équivariance par translation ; le champ récepteur s'élargit progressivement avec la profondeur.

<!--en:3bf3359f-->
- **Transformeurs de vision (ViT) :** champ récepteur global entre toutes les paires dès la couche 1 (attention $m \times m$), mais aucun a priori intégré de grille 2D sans plongements positionnels.

<!--en:5799703e-->
::: {.slide title="Anatomie du transformeur de vision (ViT)"}

<!--en:c12b0ef7-->
[Vue d'ensemble de l'architecture]{.kicker}

<!--en:6f578e53-->
- **1. Module d'entrée de découpage en patchs (`PatchEmbedding`) :** projette une image $96 \times 96$ avec taille de patch $p = 16$ en une grille $6 \times 6$ de $m = 36$ vecteurs de patchs dans $\mathbb{R}^d$.

<!--en:724be03b-->
- **2. Jeton `<cls>` et table de positions :** préfixe 1 vecteur apprenable `<cls>` et ajoute des plongements positionnels 1D appris sur les $m + 1 = 37$ emplacements.

<!--en:eed762ac-->
- **3. Encodeur bidirectionnel + tête :** fait passer les 37 jetons à travers $L$ couches `ViTBlock` pré-normalisées non masquées et classe le vecteur `<cls>` final `X[:, 0]`.

<!--en:36eb8456-->
::: {.slide title="Découper en patchs et projeter en une seule convolution à pas"}

<!--en:621fc398-->
[Le module d'entrée de plongement de patchs]{.kicker}

<!--en:61dc082b-->
- Découper une image $(H, W, C)$ en $m = (H/p)(W/p)$ patchs disjoints $p \times p$ et multiplier chacun par $\mathbf{W}_E \in \mathbb{R}^{C p^2 \times d}$ équivaut exactement à une **convolution 2D avec `kernel_size=p, stride=p`**.

<!--en:fd210403-->
- Redimensionner la sortie convolutive $(B, d, H/p, W/p)$ en $(B, m, d)$ produit la séquence de jetons en un seul noyau GPU fusionné.

<!--en:d081e713-->
::: {.slide title="Implémenter et vérifier PatchEmbedding"}

<!--en:65ee4e26-->
[Implémentation du module d'entrée]{.kicker}

<!--en:64cf8649-->
`PatchEmbedding` vérifie `96 % 16 == 0` et projette quatre images $96 \times 96$ vers `(4, 36, 512)` :

<!--en:bee85e49-->
::: {.slide title="Vérifier PatchEmbedding sur quatre images"}

<!--en:65ee4e26-2-->
[Implémentation du module d'entrée]{.kicker}

<!--en:319f2d20-->
::: {.slide title="Le bloc encodeur de ViT (ViTBlock)"}

<!--en:96ecf918-->
[Bloc encodeur]{.kicker}

<!--en:afff07f5-->
Suivant Dosovitskiy et al. (2021), `ViTBlock` configure `d2l.TransformerBlock` (§{sec_transformer-block}) avec `LayerNorm` en pré-normalisation, une auto-attention multi-têtes non masquée et un MLP à deux couches avec `GELU` exacte :

<!--en:0ca42c37-->
Pourquoi ViT emploie-t-il `LayerNorm` et `GELU` plutôt que `RMSNorm` et `SwiGLU` ? Uniquement par fidélité historique à l'article ViT de 2020 : les architectures visuelles récentes adoptent les briques des LLM, telles que `RMSNorm` et `SwiGLU` dans AIMv2 ou `RoPE` 2D dans DINOv3.

<!--en:a1032097-->
::: {.slide title="Le jeton de lecture `<cls>` et la passe avant de ViT" only="pytorch"}

<!--en:90f2d159-->
[Lecture et passe avant]{.kicker}

<!--en:f3140bb0-->
Pour agréger $m = 36$ jetons de patchs en une unique représentation d'image sans favoriser d'emplacement particulier, `ViT` préfixe `self.cls_token` à l'indice $0$ et lit `X[:, 0]` après $L$ blocs :

<!--en:49827e40-->
Un pooling par moyenne globale sur les $m$ sorties de patchs (`X[:, 1:].mean(dim=1)`) donne des performances comparables en pratique ; `<cls>` constitue une convention épurée héritée de BERT.

<!--en:3c54726a-->
::: {.slide title="Le jeton de lecture `<cls>` et la passe avant de ViT" only="jax"}

<!--en:90f2d159-2-->
[Lecture et passe avant]{.kicker}

<!--en:f3140bb0-2-->
Pour agréger $m = 36$ jetons de patchs en une unique représentation d'image sans favoriser d'emplacement particulier, `ViT` préfixe `self.cls_token` à l'indice $0$ et lit `X[:, 0]` après $L$ blocs :

<!--en:29290362-->
Un pooling par moyenne globale sur les $m$ sorties de patchs (`X[:, 1:].mean(axis=1)`) donne des performances comparables en pratique ; `<cls>` constitue une convention épurée héritée de BERT.

<!--en:c9a0f98c-->
::: {.slide title="Encoder une position spatiale 2D dans une séquence 1D"}

<!--en:2f80ed13-->
[Encodages positionnels sur grille]{.kicker}

<!--en:9df0869b-->
- **Table 1D apprise (ViT original) :** vecteur libre $\mathbf{p}_k \in \mathbb{R}^d$ pour chaque indice de balayage $k \in \{0, \dots, m\}$ ; doit découvrir la topologie 2D de la grille à partir des données.

<!--en:d64d0b17-->
- **Code sinusoïdal 2D :** concatène un code de ligne $\mathbf{s}_r$ de dimension $d/2$ et un code de colonne $\mathbf{s}_c$ de dimension $d/2$.

<!--en:f5dedde4-->
- **RoPE axial 2D :** fait tourner la moitié des canaux requêtes/clés selon la ligne $r$ et l'autre moitié selon la colonne $c$ (utilisé dans DINOv3).

<!--en:b93b7db6-->
::: {.slide title="Sensibilité à l'optimiseur : pourquoi les ViT exigent AdamW"}

<!--en:821003f6-->
[Recette d'optimisation]{.kicker}

<!--en:8e1f839b-->
- Contrairement aux ResNet (qui s'entraînent de façon fiable sous SGD + momentum), les ViT s'entraînent nettement moins bien sous SGD car les projections d'attention ($\mathbf{W}_q, \mathbf{W}_k$) et les MLP présentent des échelles de gradient très différentes.

<!--en:c6a60229-->
- **Recette ViT :** AdamW ($\eta_{\max} = 3 \times 10^{-4}$), décroissance des poids sélective ($\lambda = 0.05$ sur les seuls poids 2D/4D), échauffement linéaire sur 1 époque + décroissance cosinusoïdale.

<!--en:7086b512-->
::: {.slide title="Entraîner le ViT à 6,5M de paramètres sur Fashion-MNIST"}

<!--en:14def771-->
[Première exécution d'entraînement]{.kicker}

<!--en:1e6ec4fe-->
- **Configuration du modèle :** images $96 \times 96$, taille de patch $p = 16$ ($m = 36$ patchs), largeur $d = 512$, largeur MLP $d_{\text{mlp}} = 2{,}048$, $H = 8$ têtes, $L = 2$ blocs ($\mathbf{6.46\text{M}}$ de paramètres).

<!--en:f90e7eca-->
- **Trajectoire sur 10 époques :** l'exactitude de validation monte régulièrement jusqu'à **$\approx 89\%$** ($0.888\text{--}0.892$ selon la graine) en $10$ époques de mini-lots de $128$ images.

<!--en:d249e1a4-->
::: {.slide title="Le ViT entraîné dépend-il de l'agencement des patchs ?"}

<!--en:9ba06f49-->
[Sondage par permutation spatiale]{.kicker}

<!--en:45fd7828-->
On évalue l'intensité de la dépendance du `ViT` entraîné à l'agencement spatial 2D en permutant les $36$ patchs de chaque image de validation selon cinq permutations aléatoires (`shuffle_patches`) au moment du test :

<!--en:dd06c2da-->
- **Forte dépendance spatiale ($89\% \to 25\%\text{--}45\%$) :** brouiller la position des patchs ampute l'exactitude d'environ **45 à 65 points de pourcentage**, prouvant que le classifieur s'appuie fortement sur la position des patchs.

<!--en:af71198f-->
- **Plancher du sac de patchs ($\gg 10\%$ de tirage aléatoire) :** même brouillées, les images restent $2.5\text{--}4.5\times$ au-dessus du hasard ($10\%$) car les textures locales $16 \times 16$ (semelles de bottes, découpes de cols) identifient plusieurs classes de vêtements sans géométrie globale.

<!--en:c112abed-->
::: {.slide title="Les plongements positionnels appris découvrent-ils la grille 2D ?"}

<!--en:175f74a3-->
[Sondage de la géométrie positionnelle]{.kicker}

<!--en:8fe65723-->
- **Similarité cosinus selon la distance de Tchebychev sur la grille $k = \max(|r - r'|, |c - c'|)$ :** comparaison de la table de positions $36 \times 512$ entraînée avec une grille sinusoïdale 2D explicite et des vecteurs aléatoires.

<!--en:39b3df14-->
- **Structure locale ténue après 10 époques :** seuls $k = 1$ et $k = 5$ (bords opposés) affichent un excédent de similarité strictement positif ($\approx +0.05$ contre $-0.03$ pour du bruit aléatoire), tandis que le code sinusoïdal 2D chute nettement de $+0.76$ à $-0.46$.

<!--en:a39b3e9f-->
- **Pourquoi ?** Découvrir toute la topologie d'une grille 2D à partir d'indices linéaires 1D exige de grands jeux de données et des centaines d'époques (Dosovitskiy et al., 2021).

<!--en:1d907085-->
::: {.slide title="Similarité de position selon la distance sur la grille"}

<!--en:175f74a3-2-->
[Sondage de la géométrie positionnelle]{.kicker}

<!--en:d367ee5d-->
::: {.slide title="Comparaison contrôlée : ViT face à un ResNet apparié"}

<!--en:0663da23-->
[Protocole expérimental]{.kicker}

<!--en:b1718875-->
- Afin d'isoler équitablement le biais inductif convolutif, `CompactResNet` (7 blocs résiduels) s'aligne sur `ViT` ($L = 2, d = 512, p = 16$) selon les quatre axes expérimentaux :

<!--en:0c453e25-->
- **Budget identique :** $6.46\text{M}$ contre $6.45\text{M}$ de paramètres, $0.48$ contre $0.55\text{ GFLOPs/image}$, 10 époques sur Fashion-MNIST $96 \times 96$, et AdamW ($\lambda = 0.05$) avec échauffement + décroissance cosinusoïdale.

<!--en:50877f48-->
::: {.slide title="En régime de peu de données, le CNN mène de 5 points"}

<!--en:436d3895-->
[Résultats ViT face au CNN]{.kicker}

<!--en:9111f2fe-->
- **Avantage constant de 5 points pour le CNN :** sur deux exécutions chacun (dispersion entre graines d'au plus un demi-point environ), `CompactResNet` atteint **$\approx 94\%$** d'exactitude de validation contre **$\approx 89\%$** pour `ViT`.

<!--en:d180e70b-->
- **Convergence initiale plus rapide :** la localité 2D et l'équivariance par translation intégrées procurent au CNN plusieurs points d'avance dès l'époque 1, écart qui persiste jusqu'à l'époque 10.

<!--en:cdbbe9b0-->
::: {.slide title="Quand ViT dépasse-t-il les CNN ? Échelle et préentraînement"}

<!--en:058a0b2b-->
[Lois d'échelle en vision]{.kicker}

<!--en:7592c382-->
- **Croisement selon la taille du jeu de données (Dosovitskiy et al. 2021) :** les ResNet dominent en deçà de $10\text{M}$ d'images, mais les ViT les dépassent entre $30\text{M}\text{--}300\text{M}$ d'images, là où l'attention globale l'emporte sur des filtres locaux figés.

<!--en:2bc5aec2-->
- **Interface multimodale unifiée :** comme ViT convertit les images en vecteurs de jetons standards, injecter des patchs visuels dans un LLM ou un rééchantillonneur Perceiver ne requiert **aucune modification architecturale**.

<!--en:be2dcdbe-->
::: {.slide title="Vérification des acquis : taille des patchs, FLOP et invariance"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:175ccaf7-->
Traiter ces trois questions quantitatives :

<!--en:88c71ef3-->
1. **Réduction de moitié de la taille de patch :** dans le `ViT` $96 \times 96$ ($d = 512, L = 2$), si l'on ramène la taille de patch de $p = 16$ à $p = 8$, qu'advient-il (a) du nombre de jetons de patchs $m$, (b) du nombre de paramètres des $L$ couches `ViTBlock` et (c) des FLOP en passe avant par image ?

<!--en:c5aee1f6-->
2. **Nombre de jetons sur ImageNet :** combien de jetons de patchs $m$ et de scores d'attention par tête $m^2$ une image ImageNet $224 \times 224$ produit-elle pour $p = 16$ par rapport à $p = 8$ ?

<!--en:c7c1d11e-->
3. **Plongements positionnels mis à zéro :** en fixant `model.pos_embedding.zero_()` au moment du test et en évaluant `shuffled_accuracy(model, data, perm)` sur 5 permutations aléatoires distinctes `perm`, de combien les 5 exactitudes différeront-elles les unes des autres ?

<!--en:09b92175-->
::: {.slide title="Vérification des acquis : taille des patchs, FLOP et invariance (réponses)"}

<!--en:929b7671-2-->
[Vérification des acquis]{.kicker}

<!--en:557b98b6-->
**Réponses :**

<!--en:afeed5a0-->
1. (a) Le nombre de jetons de patchs quadruple : **$m = 36 \to 144$** (grille $12 \times 12$). (b) Le nombre de paramètres des `ViTBlock` ($12 L d^2$) reste **strictement inchangé** (et le total des paramètres baisse de $<1\%$ lorsque la convolution d'entrée passe de $16 \times 16$ à $8 \times 8$). (c) Les FLOP en passe avant **quadruplent** ($0.48 \to 1.92\text{ GFLOPs}$).

<!--en:135cbdc3-->
2. Pour $p = 16$ : **$m = 14^2 = 196$ jetons** ($38{,}416$ scores/tête). Pour $p = 8$ : **$m = 28^2 = 784$ jetons** ($614{,}656$ scores/tête, soit **$16\times$ plus de scores d'attention**).

<!--en:55a51afa-->
3. **Différence nulle (identiques à l'arrondi flottant près) :** sans plongements positionnels, l'auto-attention est strictement équivariante par permutation et la lecture sur `<cls>` est strictement invariante par permutation.

<!--en:55f782ca-->
::: {.slide title="Résumé : transformeurs de vision face aux réseaux convolutifs"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:19eacaf6-->
- **Module d'entrée de patchs de pas $p$ :** projette $(C, H, W) \to m = HW / p^2$ jetons en une couche convolutive tout en gardant les paramètres des blocs ($12 L d^2$) indépendants de $m$.

<!--en:dcd36d6f-->
- **Biais inductif spatial :** sans plongements positionnels, ViT est invariant par permutation des patchs ; brouiller les patchs au test fait chuter l'exactitude de $89\%$ à $25\%\text{--}45\%$.

<!--en:04007229-->
- **Peu de données face à la grande échelle :** un ResNet apparié mène de $5\%$ de zéro sur peu de données, tandis que les ViT préentraînés dominent à l'échelle des modèles de fondation.
