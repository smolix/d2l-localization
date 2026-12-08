<!--en:ef761b00-->
# Réseaux de neurones convolutifs

<!--en:029944cc-->
Tous les classifieurs d'images que nous avons construits jusqu'ici ont ignoré la géométrie spatiale des images, en aplatissant une grille bidimensionnelle de pixels en un vecteur unidimensionnel. Le MLP du :numref:`chap_perceptrons` traite une photo Fashion-MNIST $28 \times 28$ comme une liste non ordonnée de 784 nombres : si nous appliquions la même permutation aléatoire fixe aux pixels de chaque image avant de réentraîner le réseau, le MLP atteindrait exactement la même exactitude, alors même que ces images brouillées ressembleraient à un pur bruit visuel pour l'œil humain. Un être humain reconnaît une chaussure de sport à sa silhouette et à ses textures, qui sont des motifs formés par des pixels *voisins*, et un contour conserve la même signification quel que soit l'endroit du cadre où il apparaît.

<!--en:9838d1c2-->
Les neurosciences ont très tôt fourni une piste. Dans des expériences classiques menées sur le chat et le singe, Hubel et Wiesel ont découvert que les neurones des premières aires du cortex visuel répondent à des contours et des barres orientés situés dans de petits patchs localisés du champ visuel : le *champ récepteur* de chaque neurone :cite:`Hubel.Wiesel.1959,Hubel.Wiesel.1962,Hubel.Wiesel.1968`. Plus tard, :citet:`Field.1987` a modélisé ces réponses sur des images naturelles au moyen d'un petit banc de filtres locaux balayant chaque position de l'image (:numref:`field_visual`).

<!--en:fb4f9a8d-->
![Six filtres de champs récepteurs et leurs réponses à une image naturelle, adaptés des travaux publiés par :citet:`Field.1987`. Le panneau de gauche montre les filtres, le panneau central l'image d'entrée et le panneau de droite les réponses filtrées échantillonnées à des intervalles proportionnels à la taille de chaque filtre. Différents filtres répondent à différents motifs locaux de contours.](../img/field-visual.png)

<!--en:b6ce82d4-->
Inspiré par ces découvertes, le Neocognitron de Fukushima :cite:`Fukushima.1980` a organisé des détecteurs locaux en couches hiérarchiques répétées dans l'espace, puis LeCun et ses collaborateurs ont montré comment entraîner de telles architectures de bout en bout par rétropropagation afin de reconnaître des codes postaux manuscrits :cite:`LeCun.Boser.Denker.ea.1989,LeCun.Jackel.Bottou.ea.1995`. Les couches plus profondes des réseaux de vision entraînés présentent même des parallèles de représentation avec les étages supérieurs de la voie visuelle des primates :cite:`Kuzovkin.Vicente.Petton.ea.2018`, bien que la biologie ait servi d'inspiration architecturale plutôt que de plan de fabrication pour le calcul sur silicium.

<!--en:65cf35a0-->
Au cœur de ces architectures se trouve la *couche convolutive*, qui fait glisser un petit noyau partagé de poids sur chaque voisinage d'une image. Chaque unité de sortie ne dépend que des pixels proches, et décaler l'entrée décale simplement la sortie, ce qui inscrit directement la localité et l'équivariance par translation dans le réseau tout en réduisant le nombre de paramètres de plusieurs ordres de grandeur. Ces *réseaux de neurones convolutifs* (CNN) ont été le moteur de la percée décisive sur ImageNet :cite:`Deng.Dong.Socher.ea.2009,Krizhevsky.Sutskever.Hinton.2012` et demeurent une pierre angulaire de la vision par ordinateur aux côtés des transformeurs de vision (:numref:`chap_transformers`).

<!--en:d976ee85-->
Ce chapitre établit et construit les CNN à partir des premiers principes en trois étapes. Nous commençons par montrer qu'imposer la localité et l'équivariance par translation à une couche dense fait de la convolution l'unique choix linéaire (:numref:`sec_why-conv`), puis nous implémentons la corrélation croisée bidimensionnelle, apprenons un noyau détecteur de contours par descente de gradient, reformulons la convolution en multiplication matricielle (im2col) et suivons la manière dont l'empilement de couches élargit les champs récepteurs (:numref:`sec_conv_layer`). Ensuite, nous contrôlons la résolution spatiale, le champ de vision et la capacité de représentation grâce au remplissage, au pas et à la dilatation (:numref:`sec_padding`), aux bancs de filtres multicanaux et aux goulots d'étranglement $1 \times 1$ (:numref:`sec_channels`), ainsi qu'au pooling local et global (:numref:`sec_pooling`). Enfin, nous assemblons ces briques pour former LeNet (:numref:`sec_lenet`), le comparons à notre MLP sur Fashion-MNIST, inspectons les filtres appris par sa première couche et réentraînons LeNet sur des images aux pixels mélangés, opération qui, par symétrie, laisse inchangée l'exactitude du MLP, afin d'isoler la contribution du biais inductif spatial. Les architectures convolutives profondes modernes suivent au :numref:`chap_modern_cnn`.

<!--en:5dd576ec-->
## Ressources et lectures complémentaires {.unnumbered}

<!--en:a64691d2-->
Les ressources ci-dessous accompagnent les sections de ce chapitre ; chacune indique la section à laquelle elle se rapporte. Toutes sont librement accessibles en ligne, sauf mention contraire.

<!--en:f3e47eb0-->
**Ouvrages**

<!--en:e68aa4cd-->
- [Deep Learning (Goodfellow, Bengio & Courville)](https://www.deeplearningbook.org/) : HTML gratuit ; le chapitre 9 développe en détail les interactions creuses, le partage de paramètres et l'équivariance (:numref:`sec_why-conv`, :numref:`sec_pooling`).

<!--en:e398d41c-->
- [Understanding Deep Learning (Simon J. D. Prince)](https://udlbook.github.io/udlbook/) : PDF gratuit ; le chapitre 10 couvre les convolutions, le pas, la dilatation et les champs récepteurs à l'aide de figures géométriques claires (:numref:`sec_conv_layer`, :numref:`sec_padding`).

<!--en:2ca5481e-->
- [Neural Networks and Deep Learning (Michael Nielsen)](http://neuralnetworksanddeeplearning.com/chap6.html) : gratuit en ligne ; le chapitre 6 introduit les couches convolutives, le partage des poids et le pooling à partir des premiers principes (:numref:`sec_conv_layer`, :numref:`sec_pooling`).

<!--en:51311a3d-->
**Cours et conférences vidéo**

<!--en:3911fa8a-->
- [Stanford CS231n: Deep Learning for Computer Vision](https://cs231n.github.io/convolutional-networks/) : notes gratuites ; le module « Convolutional Networks » (arithmétique des couches, décompte des paramètres, schémas d'assemblage) constitue un complément en ligne largement utilisé pour ce chapitre (:numref:`sec_padding`, :numref:`sec_channels`).

<!--en:ffafa570-->
- [Michigan EECS 498-007: Deep Learning for Computer Vision (Justin Johnson)](https://web.eecs.umich.edu/~justincj/teaching/eecs498/) : vidéos de cours gratuites détaillant l'arithmétique de la convolution et du pooling au rythme de ce chapitre (:numref:`sec_conv_layer`, :numref:`sec_pooling`).

<!--en:b24c3731-->
**Tutoriels, notes et outils interactifs**

<!--en:40460908-->
- [A guide to convolution arithmetic for deep learning (Dumoulin & Visin, 2016)](https://arxiv.org/abs/1603.07285) : gratuit, accompagné d'[animations](https://github.com/vdumoulin/conv_arithmetic) ; référence visuelle en apprentissage profond sur le remplissage, le pas, la dilatation et les convolutions transposées (:numref:`sec_padding`).

<!--en:058c280d-->
- [CNN Explainer (Wang et al., Polo Club)](https://poloclub.github.io/cnn-explainer/) : réseau convolutif interactif dans le navigateur permettant d'inspecter les activations, les noyaux et les champs récepteurs (:numref:`sec_channels`, :numref:`sec_lenet`).

<!--en:a492243e-->
- [Computing Receptive Fields of Convolutional Neural Networks (Araujo, Norris & Sim, 2019, *Distill*)](https://distill.pub/2019/computing-receptive-fields/) : établit sous forme fermée l'arithmétique des champs récepteurs introduite à la :numref:`sec_conv_layer`, y compris les cas à pas supérieur à un et à chemins multiples.

<!--en:6e881d9e-->
- [Conv Nets: A Modular Perspective (Chris Olah)](https://colah.github.io/posts/2014-07-Conv-Nets-Modular/) : court texte classique développant l'intuition de la convolution comme partage structuré de poids (:numref:`sec_why-conv`).

<!--en:f65c5934-->
- [Image Kernels Explained Visually (Victor Powell)](https://setosa.io/ev/image-kernels/) : outil interactif permettant de faire glisser des noyaux conçus à la main sur une image, en complément de la :numref:`sec_conv_layer`.

<!--en:0c736337-->
- [Feature Visualization (Olah, Mordvintsev & Schubert, 2017, *Distill*)](https://distill.pub/2017/feature-visualization/) : exploration visuelle des motifs auxquels répondent les unités d'un réseau convolutif, accompagnant la :numref:`sec_lenet`.

<!--en:d63f4e40-->
**Articles fondateurs**

<!--en:d85d5677-->
- [Gradient-Based Learning Applied to Document Recognition (LeCun, Bottou, Bengio & Haffner, 1998, *Proc. IEEE*)](http://yann.lecun.com/exdb/publis/pdf/lecun-98.pdf) : PDF gratuit ; l'article sur LeNet-5 à la base de la :numref:`sec_lenet`.

<!--en:d46d3469-->
- [Backpropagation Applied to Handwritten Zip Code Recognition (LeCun et al., 1989, *Neural Computation*)](https://doi.org/10.1162/neco.1989.1.4.541) : le premier réseau convolutif entraîné de bout en bout par rétropropagation (accès payant) (:numref:`sec_lenet`).

<!--en:9410a7b8-->
- [Neocognitron (Fukushima, 1980, *Biological Cybernetics*)](https://doi.org/10.1007/BF00344251) : l'ancêtre, antérieur à la rétropropagation, des étages alternant convolution et pooling (accès payant) (:numref:`sec_pooling`).

<!--en:fe39f3f3-->
- [Receptive fields, binocular interaction and functional architecture in the cat's visual cortex (Hubel & Wiesel, 1962, *J. Physiology*)](https://pmc.ncbi.nlm.nih.gov/articles/PMC1359523/) : gratuit (PMC) ; l'origine biologique des champs récepteurs locaux et de la détection hiérarchique de caractéristiques (:numref:`sec_why-conv`).

<!--en:49541e54-->
Réseaux de neurones convolutifs : couches de vision sensibles à la géométrie<br>**localité · équivariance par translation · corrélation croisée · remplissage · canaux · pooling · LeNet**

<!--en:67402ace-->
::: {.slide title="Aplatir les images détruit la géométrie spatiale"}

<!--en:ae166c83-->
[Motivation et biais inductif]{.kicker}

<!--en:d1c67e2f-->
- **Cécité aux permutations :** brouiller les 784 pixels de Fashion-MNIST avec une permutation fixe laisse l'exactitude d'un MLP inchangée ($\approx 87\%$).

<!--en:874a0bc3-->
- **Explosion des paramètres à grande échelle :** une couche dense RVB de 1 mégapixel exige $(3 \times 10^6)^2 = 9 \times 10^{12}$ poids (**36 To** en `float32`).

<!--en:bdbc2d1f-->
- **A priori géométrique :** imposer la **localité** et l'**équivariance par translation** ramène des milliers de milliards de poids à un noyau partagé de quelques centaines de paramètres.

<!--en:c2ffd101-->
::: {.slide title="Champs récepteurs en vision biologique et artificielle"}

<!--en:3ae29bb0-->
[Du cortex visuel aux réseaux convolutifs]{.kicker}

<!--en:49025cdd-->
Hubel et Wiesel ont découvert que les neurones des premières aires du cortex visuel répondent à des contours orientés au sein de *champs récepteurs* localisés, inspirant des bancs hiérarchiques de filtres balayant l'espace :

<!--en:02cc4043-->
- **Banc de filtres locaux (gauche $\to$ droite) :** six filtres de contours orientés convolués avec une image naturelle produisent des cartes d'activation parcimonieuses mettant en évidence les contours locaux à différentes orientations et échelles.

<!--en:1169bf6b-->
- **Apprentissage de bout en bout :** plutôt que de concevoir des bancs de filtres à la main, les réseaux de neurones convolutifs (CNN) apprennent simultanément les poids des noyaux de toutes les couches par rétropropagation.

<!--en:39d2dfa9-->
::: {.slide title="Feuille de route mathématique et architecturale du chapitre §{num:chap_cnn}"}

<!--en:00be04d1-->
[Architecture du chapitre]{.kicker}

<!--en:6e6c72e3-->
- **§§{sec_why-conv}–§{num:sec_conv_layer} (Symétrie et couche convolutive) :** l'équivariance par translation et la localité conduisent à la corrélation croisée 2D $\mathbf{Y} = \mathbf{X} \star \mathbf{K}$, exécutée par GEMM `im2col`.

<!--en:e2d5e914-->
- **§§{sec_padding}–§{num:sec_channels} (Géométrie et canaux) :** remplissage $p$, pas $s$, dilatation $d$, bancs de filtres 4D $(c_\textrm{o}, c_\textrm{i}, k_\textrm{h}, k_\textrm{w})$ et goulots d'étranglement $1 \times 1$.

<!--en:67976edf-->
- **§§{sec_pooling}–§{num:sec_lenet} (Pooling et LeNet) :** pooling sans paramètres et validation de bout en bout de LeNet face au MLP.

<!--en:d8bc79ea-->
::: {.slide title="Repères quantitatifs à travers le chapitre §{num:chap_cnn}"}

<!--en:418d9f93-->
[Ancrages quantitatifs]{.kicker}

<!--en:f9c20798-->
- **Poids indépendants de la résolution :** un étage d'entrée $3 \times 3$ de RVB vers 64 canaux utilise $1{,}792$ paramètres à n'importe quelle résolution d'image ; les goulots d'étranglement $1 \times 1$ réduisent le coût des couches profondes $3 \times 3$ d'un facteur $8.5\times$.

<!--en:f4667bb8-->
- **Portée géométrique et tolérance aux décalages :** des pas $(2,2,1)$ ou des dilatations $(1,2,4)$ doublent la portée à 3 couches de $r=7$ à $r=15$ ; un pooling $2 \times 2$ absorbe $50\%$ des décalages de 1 px.

<!--en:e3569e2a-->
- **Répartition des ressources dans LeNet :** les convolutions ne contiennent que $4.2\%$ des poids mais effectuent $85.9\%$ des MAC.

<!--en:2caa5954-->
::: {.slide title="Vérification des acquis et stratégie d'étude du chapitre"}

<!--en:6a3f295c-->
[Vérification et synthèse]{.kicker}

<!--en:3ed99e5d-->
- **1. Passage à l'échelle en résolution ($224^2 \to 448^2$) :** comment évoluent le nombre de paramètres, les MAC et la mémoire vive des activations lorsque la hauteur et la largeur doublent ?

<!--en:81f49b72-->
- **2. Test du biais inductif :** pourquoi un CNN surpasse-t-il un MLP sur des images naturelles, mais perd-il cet avantage sous une permutation aléatoire fixe des pixels ?

<!--en:e6db9f74-->
- **Réponse :** les paramètres restent à **$1\times$** (fixés par $c_\textrm{o}, c_\textrm{i}, k$), tandis que les MAC et les activations sont multipliées par **$4\times$** avec l'aire $H \times W$. Le mélange des pixels détruit la localité 2D.
