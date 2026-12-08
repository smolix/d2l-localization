<!--en:d4c58907-->
# Canaux multiples d'entrée et de sortie

<!--en:7ff92f27-->
Jusqu'ici, nos convolutions ont projeté une unique grille 2D sur une unique grille 2D. Les images réelles et les représentations cachées comportent plusieurs *canaux* des deux côtés : une photographie RVB est un tenseur $3 \times h \times w$ (nécessitant des comparaisons entre canaux pour détecter une frontière rouge sur vert de même luminance), et une couche cachée extrait en parallèle des dizaines ou des centaines de cartes de caractéristiques distinctes.

<!--en:117785bc-->
Comme nous l'avons établi dans la :numref:`sec_why-conv`, une couche dotée de $c_\textrm{i}$ canaux d'entrée et de $c_\textrm{o}$ canaux de sortie entretient un noyau $c_\textrm{i} \times k_\textrm{h} \times k_\textrm{w}$ par canal de sortie, effectue une corrélation croisée sur l'ensemble des canaux d'entrée et additionne les résultats. Dans cette section, nous implémentons les convolutions multicanaux, comptabilisons leurs coûts en paramètres, en FLOP et en mémoire des activations (régis par le produit $c_\textrm{i} c_\textrm{o}$), et introduisons les convolutions $1 \times 1$ de goulot d'étranglement.

<!--en:c36b8301-->
## Canaux d'entrée multiples

<!--en:df7b8e0b-->
Commençons du côté de l'entrée. Lorsque l'entrée comporte $c_\textrm{i}$ canaux, le noyau doit fournir un filtre $k_\textrm{h}\times k_\textrm{w}$ pour chaque canal d'entrée, formant ainsi un tenseur de noyau d'ordre trois et de forme $c_\textrm{i}\times k_\textrm{h}\times k_\textrm{w}$. Nous appliquons à chaque canal d'entrée $\mathbf{X}_c$ et à sa tranche de noyau associée $\mathbf{K}_c$ la corrélation croisée bidimensionnelle (:numref:`sec_conv_layer`, calculée par `corr2d`), puis sommons les $c_\textrm{i}$ grilles intermédiaires :

<!--en:acfd3e45-->
Chaque coefficient de la sortie bidimensionnelle résultante est donc une somme pondérée prise sur la même fenêtre spatiale à travers tous les canaux d'entrée, combinant $c_\textrm{i} k_\textrm{h} k_\textrm{w}$ produits scalaires élémentaires. La :numref:`fig_conv_multi_in` illustre ce calcul pour deux canaux d'entrée, où le coefficient grisé en haut à gauche de la sortie vaut $(1\times1+2\times2+4\times3+5\times4)+(0\times0+1\times1+3\times2+4\times3)=56$.

<!--en:9bf57c84-->
![Corrélation croisée à deux canaux d'entrée : une corrélation croisée par canal, suivie d'une somme.](../img/conv-multi-in.svg)

<!--en:2cb504fd-->
Additionner sur les canaux est précisément ce qui permet à un noyau de comparer les informations portées par différents canaux, comme la couleur. Considérons un noyau $1\times 1$ affecté du poids $+1$ sur le canal rouge et $-1$ sur le canal vert : en chaque pixel, il calcule la différence rouge moins vert, produisant des valeurs strictement positives dans les régions rouges, strictement négatives dans les régions vertes et nulles dans les régions grises neutres, quelle que soit leur luminosité. Partout où son signe s'inverse entre deux pixels adjacents, une zone rouge jouxte une zone verte, même lorsque les deux zones présentent exactement la même luminance, situation dans laquelle un filtre de luminosité en niveaux de gris ne discernerait aucun contour.

<!--en:28706580-->
Implémenter la corrélation croisée à entrées multiples traduit directement cette formule en Python : nous appelons `corr2d` une fois par canal et additionnons les résultats.

<!--en:c6e41198-->
Vérifions cette implémentation sur les tenseurs d'entrée et de noyau de la :numref:`fig_conv_multi_in` ; le coefficient supérieur gauche de la sortie doit valoir 56.

<!--en:cbcc9b57-->
## Canaux de sortie multiples

<!--en:f137bf78-->
Quel que soit le nombre de canaux d'entrée qu'il lit, un unique noyau multi-entrées ne produit qu'une seule *carte de caractéristiques* bidimensionnelle (:numref:`subsec_why-conv-channels`). Pour extraire simultanément $c_\textrm{o}$ cartes de caractéristiques distinctes, une couche convolutive entretient $c_\textrm{o}$ noyaux de ce type, chacun de forme $c_\textrm{i}\times k_\textrm{h}\times k_\textrm{w}$. Les empiler le long d'un nouvel axe donne un tenseur de noyau d'ordre quatre et de forme $c_\textrm{o}\times c_\textrm{i}\times k_\textrm{h}\times k_\textrm{w}$, où le canal de sortie $o$ est défini par

<!--en:2c0b4ddd-->
Remarquons que chaque canal de sortie est relié à *chaque* canal d'entrée par sa propre tranche $k_\textrm{h}\times k_\textrm{w}$ notée $\mathbf{K}_{o,c}$ ; ce câblage dense complet entre canaux est le principal moteur du coût de calcul de la couche. Ajouter un biais scalaire $u_o$ par canal de sortie restitue la couche convolutive multicanal établie dans la :numref:`sec_why-conv`. Dans les architectures usuelles de CNN, le nombre de canaux augmente à mesure que la résolution spatiale diminue sous l'effet des pas ou du pooling, échangeant une disposition spatiale fine contre des descriptions conjointes plus riches des caractéristiques en chaque position.

<!--en:7cadb75c-->
Gluon stocke les noyaux avec les canaux en premier sous la forme $(c_\textrm{o}, c_\textrm{i}, k_\textrm{h}, k_\textrm{w})$.

<!--en:c92f279b-->
PyTorch stocke les noyaux avec les canaux en premier sous la forme $(c_\textrm{o}, c_\textrm{i}, k_\textrm{h}, k_\textrm{w})$.

<!--en:eda768f2-->
Keras stocke les noyaux avec les canaux en dernier sous la forme $(k_\textrm{h}, k_\textrm{w}, c_\textrm{i}, c_\textrm{o})$.

<!--en:034fcca0-->
Flax stocke les noyaux avec les canaux en dernier sous la forme $(k_\textrm{h}, k_\textrm{w}, c_\textrm{i}, c_\textrm{o})$.

<!--en:95ef245a-->
Pour implémenter la corrélation croisée à canaux de sortie multiples, nous parcourons les noyaux de sortie, appliquons `corr2d_multi_in` à chacun d'eux et empilons les cartes de caractéristiques obtenues le long de l'axe 0.

<!--en:09d93357-->
Testons cette fonction en empilant `K`, `K + 1` et `K + 2` afin de former un tenseur de noyau à trois canaux de sortie.

<!--en:560c5457-->
Appliquer `corr2d_multi_in_out` à notre entrée `X` à deux canaux et au noyau empilé `K` de dimensions $3 \times 2 \times 2 \times 2$ produit un tenseur de sortie à trois canaux de forme $(3, 2, 2)$.

<!--en:51ee9067-->
Le premier canal de sortie coïncide avec notre résultat précédent puisque son noyau est le tenseur `K` initial. Nous pouvons vérifier le deuxième canal par calcul mental : ajouter 1 à chaque poids du noyau augmente chaque coefficient de sortie de la somme de tous les éléments contenus dans sa fenêtre réceptive sur les deux canaux d'entrée. Pour la fenêtre supérieure gauche, cette somme vaut 20, de sorte que le deuxième canal débute à $56 + 20 = 76$.

<!--en:b34f2951-->
### Paramètres et coût

<!--en:0c564b8d-->
Multiplier les canaux accroît la capacité d'expression d'un réseau, mais fait également croître rapidement l'empreinte mémoire et le volume de calcul. En comptant un biais scalaire par canal de sortie, une couche convolutive renferme

<!--en:8d9a71a1-->
paramètres entraînables. Près de l'entrée d'un réseau, ce nombre reste modeste : la couche $3\times 3$ projetant 3 canaux RVB sur 64 canaux dans la :numref:`sec_why-conv` ne compte que 1792 paramètres. Plus profondément dans le réseau, en revanche, le nombre de canaux devient important : une couche $3\times 3$ projetant 256 canaux sur 256 canaux exige 589 824 poids auxquels s'ajoutent 256 biais.

<!--en:2827b201-->
Du côté du coût de calcul, chaque élément de sortie requiert une multiplication-addition pour chaque poids de son canal de sortie ($c_\textrm{i} k_\textrm{h} k_\textrm{w}$ au total). Sur l'ensemble d'une carte de caractéristiques de sortie de taille spatiale $h_\textrm{o}\times w_\textrm{o}$ et de $c_\textrm{o}$ canaux de sortie, la couche exécute

<!--en:4acec263-->
multiplications-additions. Appliquée à une carte de caractéristiques $56\times 56$, notre couche de 256 vers 256 canaux effectue $56^2\cdot 589{,}824 \approx 1.8\times 10^9$ multiplications-additions pour une seule image. Tant le nombre de paramètres que le coût arithmétique évoluent proportionnellement au produit $c_\textrm{i} c_\textrm{o}$, ce qui signifie que doubler la largeur de chaque couche quadruple ces deux grandeurs. Comme les mêmes poids sont réutilisés en chaque position spatiale, le coût arithmétique croît également proportionnellement à l'aire de sortie $h_\textrm{o} w_\textrm{o}$.

<!--en:25258d98-->
Un troisième coût matériel est tout aussi déterminant lors de l'entraînement bien qu'aisément négligé : la *mémoire des activations*. Pour calculer les gradients lors de la passe arrière, le framework doit conserver les activations de sortie de chaque couche, en stockant $h_\textrm{o} w_\textrm{o} c_\textrm{o}$ valeurs numériques par exemple d'entraînement (:numref:`subsec_memory_during_training`). Contrairement à la mémoire des paramètres, la mémoire des activations culmine dans les *toutes premières* couches, là où la résolution spatiale est la plus élevée alors même que le nombre de paramètres est infime. Ainsi, une couche de 3 vers 64 canaux produisant une sortie $224\times 224$ doit mettre en cache $224^2\cdot 64 \approx 3.2\times 10^6$ activations par exemple, soit près de deux mille fois plus de nombres que ses 1792 paramètres.

<!--en:b8045b4b-->
## La convolution $1\times 1$

<!--en:f9996044-->
Au premier abord, une convolution $1\times 1$ ($k_\textrm{h} = k_\textrm{w} = 1$) pourrait sembler dénuée d'intérêt : comme sa fenêtre spatiale ne couvre qu'un seul pixel, elle ne peut détecter ni contours, ni coins, ni aucun autre motif s'étendant sur des positions voisines. En présence de plusieurs canaux, elle réalise pourtant une opération fort précieuse, à l'image de notre filtre chromatique rouge moins vert présenté plus haut. En chaque coordonnée spatiale $(i, j)$, une convolution $1\times 1$ multiplie le vecteur des canaux de dimension $c_\textrm{i}$ par une matrice de poids partagée de taille $c_\textrm{o}\times c_\textrm{i}$ afin de produire un vecteur de sortie de dimension $c_\textrm{o}$. Autrement dit, elle agit comme une couche entièrement connectée appliquée indépendamment en chaque pixel avec des poids liés sur toutes les positions spatiales. La :numref:`fig_conv_1x1` représente une convolution $1\times 1$ projetant 3 canaux d'entrée sur 2 canaux de sortie tout en laissant intactes la hauteur et la largeur.

<!--en:331016e1-->
![Une convolution $1\times 1$ à trois canaux d'entrée et deux canaux de sortie. Chaque élément de sortie est une combinaison linéaire des éléments d'entrée situés à la même position.](../img/conv-1x1.svg)

<!--en:18b53dd9-->
Comme exactement la même application linéaire est appliquée en chaque pixel, nous pouvons évaluer l'intégralité de la convolution $1\times 1$ à l'aide d'un unique produit matriciel : nous redimensionnons l'entrée en une matrice $c_\textrm{i}\times hw$, la multiplions à gauche par la matrice de noyau $c_\textrm{o}\times c_\textrm{i}$, puis redimensionnons la sortie au format $(c_\textrm{o}, h, w)$.

<!--en:acf19fca-->
Vérifions sur des entrées aléatoires que cette formulation par produit matriciel coïncide avec `corr2d_multi_in_out`.

<!--en:cb5fbe75-->
Comme attendu, les deux résultats concordent aux erreurs d'arrondi en virgule flottante près.

<!--en:3bc0704b-->
Pourquoi les convolutions $1\times 1$ sont-elles si omniprésentes dans les architectures modernes ? Leur principal atout consiste à ajuster à moindre coût la dimension des canaux afin que les coûteuses convolutions spatiales opèrent sur des représentations plus étroites. Revenons à notre couche $3\times 3$ de 256 vers 256 canaux. Au lieu d'appliquer directement des noyaux $3\times 3$ aux 256 canaux, nous pouvons recourir à une convolution $1\times 1$ pour projeter 256 canaux vers 64, appliquer la convolution $3\times 3$ sur ces 64 canaux, puis utiliser une seconde convolution $1\times 1$ pour revenir à 256 canaux. Ensemble, ces trois couches n'utilisent que $16{,}384 + 36{,}864 + 16{,}384 = 69{,}632$ poids au lieu de $589{,}824$, soit une réduction d'un facteur environ $8.5\times$ tant en paramètres qu'en multiplications-additions. Un tel *goulot d'étranglement* restreint le mélange spatial intermédiaire à un sous-espace de 64 canaux, compromis que des architectures telles que ResNet (:numref:`sec_resnet`) acceptent volontiers en échange d'une profondeur nettement accrue. Placer une fonction d'activation après une convolution $1\times 1$ la transforme en un petit MLP non linéaire évalué en chaque pixel :cite:`Lin.Chen.Yan.2013` ; sans non-linéarité, des convolutions linéaires consécutives se réduiraient simplement à une unique application linéaire.

<!--en:83ff5562-->
Deux autres mécanismes architecturaux réduisent le facteur $c_\textrm{i} c_\textrm{o}$ en limitant les canaux d'entrée qui alimentent chaque canal de sortie : les *convolutions groupées*, popularisées par ResNeXt (:numref:`subsec_resnext`), et les *convolutions séparables par canal*, qui sous-tendent les modèles légers destinés aux appareils mobiles (:numref:`sec_depthwise_separable`). Nous présenterons chacun d'eux au chapitre suivant à mesure que nous construirons les architectures qui s'y appuient.

<!--en:83bd0b3f-->
Remarquons que la présence de plusieurs canaux laisse inchangée une propriété fondamentale : les sorties convolutives se décalent toujours pixel pour pixel lorsque l'entrée se décale. Dans la :numref:`sec_pooling`, nous introduisons les couches de pooling afin de résumer les voisinages locaux et d'acquérir une tolérance aux petits décalages spatiaux.

<!--en:30ac03ff-->
## Résumé

<!--en:ecfa5438-->
Pour traiter des entrées multicanaux, une couche convolutive applique à chaque canal d'entrée une corrélation croisée avec son propre noyau spatial puis additionne les résultats, permettant à un unique filtre d'intégrer des indices répartis entre canaux tels que la couleur. Pour produire $c_\textrm{o}$ cartes de caractéristiques de sortie, la couche empile $c_\textrm{o}$ noyaux multi-entrées de ce type en un tenseur de forme $c_\textrm{o}\times c_\textrm{i}\times k_\textrm{h}\times k_\textrm{w}$, mobilisant $c_\textrm{o} c_\textrm{i} k_\textrm{h} k_\textrm{w} + c_\textrm{o}$ paramètres et $h_\textrm{o} w_\textrm{o} c_\textrm{o} c_\textrm{i} k_\textrm{h} k_\textrm{w}$ multiplications-additions (tous deux proportionnels à $c_\textrm{i} c_\textrm{o}$), tandis que l'entraînement doit également stocker $h_\textrm{o} w_\textrm{o} c_\textrm{o}$ activations par exemple. Une convolution $1\times 1$ agit comme une couche entièrement connectée partagée en chaque pixel, permettant aux architectures de mélanger les canaux et de construire des goulots d'étranglement économes en paramètres comme en calcul.

<!--en:2294243a-->
## Exercices

<!--en:4c55fece-->
1. **Composition de convolutions.** Deux couches convolutives de pas 1, sans remplissage et sans non-linéarité intermédiaire, possèdent des noyaux de formes $c_\textrm{m} \times c_\textrm{i} \times k_1 \times k_1$ et $c_\textrm{o} \times c_\textrm{m} \times k_2 \times k_2$.
    1. Démontrez que leur composée est une unique convolution et donnez la forme de son noyau.
    1. Comparez le nombre de poids de la paire à celui de l'unique convolution. Pour quelles largeurs intermédiaires $c_\textrm{m}$ la paire est-elle plus économique ?
    1. Comme l'a montré la :numref:`sec_conv_layer`, trois noyaux monocanaux $3 \times 3$ empilés possèdent un champ récepteur $7 \times 7$. Déterminez si tout noyau monocanal $7 \times 7$ peut s'écrire comme la composée de trois noyaux $3 \times 3$, et justifiez votre réponse.

<!--en:47dc79e1-->
1. **Trois coûts, trois couches.** Un réseau conçu pour des images RVB $224\times 224$ débute par quatre convolutions $3\times 3$ de remplissage 1 : de 3 vers 64 canaux au pas 1, de 64 vers 128 au pas 2, de 128 vers 128 au pas 1, puis de 128 vers 256 au pas 2.
    1. Pour chaque couche, donnez la forme de sortie, le nombre de poids, le nombre de multiplications-additions par image et le nombre de valeurs de sortie que l'entraînement doit conserver pour la passe arrière.
    1. Quelle couche possède le plus de poids, laquelle effectue le plus de multiplications-additions et laquelle conserve le plus de valeurs de sortie ? Expliquez pourquoi il s'agit de trois couches distinctes.
    1. On remplace les images par des images $448\times 448$. Lesquels de ces trois coûts changent, et de quel facteur ?

<!--en:4917601d-->
1. [code] **Opération im2col multicanal.** Étendez la matrice de patchs de la :numref:`subsec_conv_matmul` au cas de plusieurs canaux d'entrée et de sortie. Reconstruisez l'entrée `X` à deux canaux de la :numref:`fig_conv_multi_in` et le noyau `K` à trois canaux de sortie de la :numref:`subsec_multi-output-channels`, car les cellules ultérieures de cette section écrasent ces deux variables. Construisez la matrice de patchs, dont les lignes sont les patchs d'entrée de forme $c_\textrm{i} \times k_\textrm{h} \times k_\textrm{w}$ aplatis dans cet ordre, et réorganisez `K` en une matrice de noyaux de taille $c_\textrm{i} k_\textrm{h} k_\textrm{w} \times c_\textrm{o}$ dont les lignes suivent le même ordre. Vérifiez que leur produit, redimensionné aux dimensions de la sortie, reproduit `corr2d_multi_in_out(X, K)`.

    *Adapté de Simon Prince, [Understanding Deep Learning](https://udlbook.github.io/udlbook/), exercice 10.6 et exercice 10.7.*

<!--en:23645f35-->
[Discussions](https://d2l.discourse.group/t/69)

<!--en:b7d28c4f-->
[Discussions](https://d2l.discourse.group/t/70)

<!--en:3df6a369-->
[Discussions](https://d2l.discourse.group/t/273)

<!--en:d46791c7-->
[Discussions](https://d2l.discourse.group/t/17998)

<!--en:adcd2a94-->
Canaux multiples d'entrée et de sortie<br>**noyaux multicanaux · cartes de caractéristiques · passage à l'échelle en calcul et mémoire · goulots d'étranglement 1×1**

<!--en:eb89328a-->
::: {.slide title="Pourquoi les réseaux de vision ont besoin de tenseurs multicanaux"}

<!--en:0f618e37-->
[Motivation et mur quadratique du nombre de canaux]{.kicker}

<!--en:483bd06e-->
- **Entrées multicanaux ($c_\textrm{i}$) :** les images RVB portent 3 canaux par pixel ; les étapes cachées entretiennent $64\text{--}512$ cartes de caractéristiques parallèles ($c_\textrm{o}$).

<!--en:a3b9493c-->
- **Le mur d'échelle en $c_\textrm{i} c_\textrm{o}$ :** comme chaque canal de sortie est relié à chaque canal d'entrée, une seule couche $3 \times 3$ de $256 \to 256$ exige **$590{,}080$ paramètres** et **$1.85 \times 10^9$ MAC** en $56 \times 56$.

<!--en:6263b39a-->
- **Aperçu de la solution :** les projections $1 \times 1$ à goulot d'étranglement divisent ces deux coûts par $8.5\times$.

<!--en:c449b1cb-->
::: {.slide title="Corrélation croisée avec plusieurs canaux d'entrée"}

<!--en:ffdeab82-->
[Une tranche de filtre spatial par canal d'entrée, puis une somme]{.kicker}

<!--en:cafb904b-->
Lorsque l'entrée $\mathsf{X}$ possède $c_\textrm{i}$ canaux de forme $(c_\textrm{i}, n_\textrm{h}, n_\textrm{w})$, le noyau $\mathsf{K}$ d'un unique canal de sortie doit avoir pour forme $(c_\textrm{i}, k_\textrm{h}, k_\textrm{w})$. Chaque canal $\mathbf{X}_c$ est corrélé de manière croisée avec sa tranche de filtre $\mathbf{K}_c$, puis la somme est effectuée sur l'ensemble des $c_\textrm{i}$ canaux :

<!--en:d23a6827-->
- **Produits scalaires par pixel de sortie :** chaque coefficient $[\mathbf{Y}]_{i,j}$ agrège $c_\textrm{i} k_\textrm{h} k_\textrm{w}$ produits sur l'espace et les canaux.

<!--en:c4a50dc7-->
- **Sortie grisée en haut à gauche $(0,0)$ ($c_\textrm{i}=2$) :**
  - Canal 0 : $0{\cdot}0 + 1{\cdot}1 + 3{\cdot}2 + 4{\cdot}3 = 19$.
  - Canal 1 : $1{\cdot}1 + 2{\cdot}2 + 4{\cdot}3 + 5{\cdot}4 = 37$.
  - Somme : $19 + 37 = 56$.

<!--en:3fe01a6f-->
::: {.slide title="Comment la sommation entre canaux détecte l'opposition chromatique"}

<!--en:aba6d6f4-->
[Pourquoi le filtrage spatial seul est aveugle aux contours d'égale luminance]{.kicker}

<!--en:0e97af97-->
- **Pondération par opposition de couleurs :** associer $+1$ au rouge et $-1$ au vert produit $+1$ sur le rouge, $-1$ sur le vert et $0$ sur un gris neutre de luminosité quelconque.

<!--en:f30c84ce-->
- **Contours isoluminants :** détecte les frontières rouge sur vert là où la luminance en niveaux de gris est totalement uniforme.

<!--en:c84b01ea-->
::: {.slide title="Implémenter en code la corrélation croisée multi-entrées"}

<!--en:486329f7-->
[Sommation de corrélations croisées 2D le long de l'axe des canaux]{.kicker}

<!--en:723cfe5e-->
En Python, `corr2d_multi_in` associe deux à deux les tranches de canaux de `X` et `K`, appelle `d2l.corr2d(x, k)` sur chaque paire et additionne les grilles 2D obtenues :

<!--en:599bb492-->
::: {.slide title="Canaux de sortie multiples : le tenseur de noyau 4D"}

<!--en:ff61ad3f-->
[Extraire c_o cartes de caractéristiques parallèles]{.kicker}

<!--en:b4e99e35-->
- **Banc de filtres 4D $\mathsf{K} \in \mathbb{R}^{c_\textrm{o} \times c_\textrm{i} \times k_\textrm{h} \times k_\textrm{w}}$ :** empile $c_\textrm{o}$ noyaux 3D indépendants pour produire $c_\textrm{o}$ cartes de caractéristiques de sortie.

<!--en:cd7c35c1-->
- **Dispositions mémoire :** selon le framework, l'axe des canaux est placé en premier, $(B, C, H, W)$, ou en dernier, $(B, H, W, C)$ ; l'arithmétique reste identique.

<!--en:f35c6f53-->
::: {.slide title="Implémenter la convolution multi-entrées et multi-sorties"}

<!--en:fe4131c7-->
[Empiler les cartes de caractéristiques de sortie le long de l'axe 0]{.kicker}

<!--en:f63ff0cd-->
Appliquer `corr2d_multi_in(X, k)` à chaque noyau 3D `k` du tenseur 4D `K` et empiler les résultats le long de l'axe 0 produit le tenseur de sortie 3D $(c_\textrm{o}, h_\textrm{o}, w_\textrm{o})$ :

<!--en:392772ee-->
::: {.slide title="Vérification par calcul mental des sorties multicanaux"}

<!--en:46657185-->
[Pourquoi ajouter +1 à tous les poids du noyau en position 0,0, en haut à gauche, ajoute 20]{.kicker}

<!--en:01da81d9-->
- **Linéarité par rapport au noyau :** décaler chaque poids de $\mathsf{K}$ de $+c$ ajoute $c$ fois la somme de tous les éléments d'entrée situés dans la fenêtre.

<!--en:f1b73f6a-->
- **Somme de la fenêtre $2 \times 2$ en haut à gauche :** $(0+1+3+4) + (1+2+4+5) = 20$.

<!--en:b84b2e43-->
- **Sorties exactes en $(0,0)$ :** le canal 0 donne $56$, le canal 1 ($\mathsf{K}+1$) donne $56 + 20 = 76$ et le canal 2 ($\mathsf{K}+2$) donne $56 + 40 = 96$.

<!--en:a17c1d9b-->
::: {.slide title="Trois coûts matériels distincts d'une couche convolutive"}

<!--en:d11dd2d7-->
[Paramètres, multiplications-additions (MAC) et mémoire des activations]{.kicker}

<!--en:f000c0f0-->
- **1. Paramètres :** $c_\textrm{o} c_\textrm{i} k_\textrm{h} k_\textrm{w} + c_\textrm{o}$ (indépendant de $H \times W$).

<!--en:884729d6-->
- **2. Multiplications-additions (MAC) :** $h_\textrm{o} w_\textrm{o} \cdot c_\textrm{o} c_\textrm{i} k_\textrm{h} k_\textrm{w}$ (croît comme l'aire de sortie $\times$ le nombre de poids).

<!--en:505e0f46-->
- **3. Mémoire vive des activations :** $B \cdot h_\textrm{o} w_\textrm{o} c_\textrm{o}$ mise en cache lors de la passe avant pour la rétropropagation.

<!--en:c9d0b865-->
::: {.slide title="Écueil système : où résident réellement la mémoire et le calcul"}

<!--en:a1fec68d-->
[Premières couches d'entrée et couches profondes riches en canaux]{.kicker}

<!--en:eca5f817-->
- **Module d'entrée précoce ($3 \to 64$ en $224^2$) :** poids minuscules ($1{,}792$ paramètres = $7\textrm{ KB}$), énormes activations mises en cache ($3.21\textrm{M}$ = **12,8 MB/image**).

<!--en:93b55dbe-->
- **Étape profonde ($256 \to 256$ en $56^2$) :** poids massifs ($590\textrm{K}$ paramètres = **2,36 MB**), activations $4\times$ plus petites ($3.2\textrm{ MB/image}$).

<!--en:0e5dca4e-->
- **Règle de saturation mémoire à l'entraînement :** la mémoire vidéo du GPU est dominée par **taille du lot $\times$ premières cartes de caractéristiques haute résolution**.

<!--en:e1143667-->
::: {.slide title="La convolution 1×1 : un MLP de canaux par pixel"}

<!--en:e3fcb98d-->
[Mélanger les canaux sans agrégation spatiale]{.kicker}

<!--en:cfb5d8de-->
Pour $k_\textrm{h} = k_\textrm{w} = 1$, la fenêtre spatiale ne couvre qu'un unique pixel $(i, j)$ : que calcule donc exactement une convolution $1 \times 1$ ?

<!--en:cdce3af1-->
- **Couche dense partagée dans l'espace :** en chaque pixel $(i, j)$, elle multiplie le vecteur à $c_\textrm{i}$ canaux d'entrée par la même matrice de poids $\mathbf{K}$ de taille $c_\textrm{o} \times c_\textrm{i}$.

<!--en:d96a2a05-->
- **Rôles :** mélange de caractéristiques entre canaux, projection à la hausse ou à la baisse du nombre de canaux ($c_\textrm{i} \to c_\textrm{o}$) et ajout de non-linéarité par pixel (lorsqu'elle est suivie d'une ReLU).

<!--en:519a917e-->
::: {.slide title="Implémenter la convolution 1×1 comme un unique produit matriciel"}

<!--en:dd506663-->
[Redimensionner (c_i, H, W) en (c_i, H*W) sans duplication im2col]{.kicker}

<!--en:7073f7c0-->
::: {.slide title="Goulots d'étranglement 1×1 : 8,5× moins de paramètres et de MAC"}

<!--en:8243e380-->
[Briser le coût c_i * c_o des convolutions 3×3 larges]{.kicker}

<!--en:458f4642-->
- **Couche $3 \times 3$ directe ($256 \to 256$) :** coûte $589{,}824$ poids et $1.85 \times 10^9$ MAC en $56 \times 56$.

<!--en:fa0351f2-->
- **Goulot d'étranglement ($256 \xrightarrow{1\times 1} 64 \xrightarrow{3\times 3} 64 \xrightarrow{1\times 1} 256$) :** n'utilise que $16{,}384 + 36{,}864 + 16{,}384 = 69{,}632$ poids (**réduction d'un facteur $8.5\times$**).

<!--en:f6ba3d9c-->
- **Non-linéarités indispensables :** intercaler des ReLU empêche les 3 couches linéaires de s'effondrer en une unique matrice de rang 64.

<!--en:ec1d20c1-->
::: {.slide title="Au-delà des goulots d'étranglement 1×1 : convolutions groupées et par canal"}

<!--en:7f00cbed-->
[Factoriser le câblage complet entre canaux dans les CNN modernes]{.kicker}

<!--en:73317876-->
- **Convolution groupée ($g$ groupes) :** divise les canaux en $g$ groupes indépendants, réduisant poids et MAC d'un facteur $g\times$ (ResNeXt, RegNet).

<!--en:7ff32900-->
- **Séparable par canal ($g = c_\textrm{i}$ + $1 \times 1$) :** découple le filtrage spatial ($c_\textrm{i} k^2$) du mélange des canaux ($c_\textrm{o} c_\textrm{i}$), économisant $\approx 8\text{--}9\times$ sur les couches $3 \times 3$ (MobileNet, ConvNeXt).

<!--en:fa526291-->
::: {.slide title="Vérification des acquis : arithmétique multicanal et passage à l'échelle"}

<!--en:26a317d8-->
[Vérification des acquis]{.kicker}

<!--en:fe04b7e4-->
Effectuer ces trois calculs :

<!--en:911e1641-->
1. **Corrélation croisée à la main :** pour l'entrée $3 \times 3$ à deux canaux et le noyau $2 \times 2$ de l'exemple détaillé précédent, le résultat était $[\mathbf{Y}]_{0,0} = 19 + 37 = 56$. Calculer le coefficient de la première ligne et deuxième colonne $[\mathbf{Y}]_{0,1}$.

<!--en:b55b74ef-->
2. **Deuxième couche convolutive de LeNet :** projette $c_\textrm{i} = 6$ vers $c_\textrm{o} = 16$ canaux avec des noyaux $5 \times 5$ sans remplissage sur une entrée $14 \times 14$. Quels sont la forme de sortie, le nombre de paramètres et le nombre de multiplications-additions ?

<!--en:020b07fd-->
3. **Test du doublement de résolution :** en doublant la résolution de l'image d'entrée de $224 \times 224$ à $448 \times 448$, par quel facteur exact varient (a) les paramètres, (b) les multiplications-additions et (c) la mémoire des activations d'une couche convolutive ?

<!--en:2bc32333-->
**Réponses :**
(1) Fenêtre supérieure droite du canal 0 : $1{\cdot}0 + 2{\cdot}1 + 4{\cdot}2 + 5{\cdot}3 = 25$. Fenêtre supérieure droite du canal 1 : $2{\cdot}1 + 3{\cdot}2 + 5{\cdot}3 + 6{\cdot}4 = 47$. Somme : $25 + 47 = 72$.
(2) Forme de sortie : $16 \times 10 \times 10$. Paramètres : $16 \times 6 \times 25 + 16 = 2{,}416$. MAC : $10^2 \times 2{,}400 = 240{,}000$.
(3) (a) Paramètres : **$1\times$** (inchangé) ; (b) Multiplications-additions : **$4\times$** ($h_\textrm{o} w_\textrm{o}$ quadruple) ; (c) Mémoire des activations : **$4\times$**.

<!--en:ba43a2dd-->
::: {.slide title="Résumé et points clés"}

<!--en:ce12e85f-->
[Synthèse de la section]{.kicker}

<!--en:ec7742dc-->
| Concept ou mécanisme | Forme mathématique ou tensorielle | Coût de passage à l'échelle | Rôle architectural |

<!--en:e0bc0b35-->
| **Convolution multi-entrées** | $\mathbf{Y} = \sum_{c=1}^{c_\textrm{i}} \mathbf{X}_c \star \mathbf{K}_c$ | $\mathsf{K} \in \mathbb{R}^{c_\textrm{i} \times k_\textrm{h} \times k_\textrm{w}}$ | Fusionne les indices chromatiques ou multi-caractéristiques entre canaux |

<!--en:54409a32-->
| **Convolution multi-sorties** | $\mathbf{Y}_o = u_o + \sum_{c=1}^{c_\textrm{i}} \mathbf{X}_c \star \mathbf{K}_{o,c}$ | $c_\textrm{o} c_\textrm{i} k_\textrm{h} k_\textrm{w} + c_\textrm{o}$ paramètres | Extrait $c_\textrm{o}$ cartes de caractéristiques parallèles ; croît quand $H, W$ diminuent |

<!--en:e86127d9-->
| **Calcul et mémoire** | $\textrm{MACs} = h_\textrm{o} w_\textrm{o} c_\textrm{o} c_\textrm{i} k_\textrm{h} k_\textrm{w}$ | $\textrm{Activations} = h_\textrm{o} w_\textrm{o} c_\textrm{o}$ | Les premières couches dominent la RAM ; les couches profondes larges dominent les paramètres |

<!--en:fab47780-->
| **Convolution $1 \times 1$** | $\mathbf{Y} = \textrm{reshape}(\mathbf{K}\,\textrm{reshape}(\mathsf{X}))$ | $c_\textrm{o} c_\textrm{i} + c_\textrm{o}$ paramètres | MLP de canaux par pixel ; les projections à goulot d'étranglement divisent le coût par $8.5\times$ |

<!--en:59564370-->
**Suite (§{sec_pooling}) :** comment résumer les voisinages locaux, absorber les petites fluctuations spatiales et contracter les cartes de caractéristiques spatiales en vecteurs invariants par translation grâce aux **couches de pooling**.
