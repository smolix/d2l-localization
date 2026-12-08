<!--en:daab1405-->
# Perceptrons multicouches

<!--en:b74a442d-->
Au :numref:`chap_classification`, la régression softmax évaluait chaque catégorie de vêtement au moyen d'une somme pondérée affine des pixels d'entrée, $o_j = \sum_{i=1}^d x_i w_{ij} + b_j$. Cette forme linéaire enferme le modèle dans deux restrictions sévères :

<!--en:f0655a23-->
1. **Monotonie :** augmenter la caractéristique $x_i$ pousse toujours $o_j$ dans le même sens (vers le haut si $w_{ij} > 0$, vers le bas si $w_{ij} < 0$). Or de nombreuses relations réelles ne sont pas monotones : le risque pour la santé humaine s'élève dès que la température corporelle s'écarte de $37^\circ\textrm{C}$ dans *un sens comme dans l'autre*.

<!--en:e544564f-->
2. **Absence d'interactions entre caractéristiques :** augmenter $x_i$ d'une unité fait varier $o_j$ de $w_{ij}$ quelles que soient les valeurs de toutes les autres coordonnées. Dans une image, pourtant, un pixel lumineux en $(13, 17)$ a une signification radicalement différente selon que les pixels voisins forment un col, une manche ou la bandoulière d'un sac à main.

<!--en:165d6340-->
La :numref:`fig_mdl-mlp-temperature-risk` illustre l'exemple de la température. Le meilleur score linéaire croît de bout en bout avec la température, classant ainsi un patient en hypothermie comme le plus hors de danger de tous.

<!--en:8b60c68f-->
![Risque sanitaire en fonction de la température corporelle. Le risque est minimal près de $37^\circ\textrm{C}$ et s'élève des deux côtés, tandis qu'un score linéaire ne peut que croître ou décroître. La droite en tirets représente l'ajustement linéaire aux moindres carrés sur la plage tracée.](../img/mdl-mlp-temperature-risk.svg)

<!--en:15108105-->
Un *perceptron multicouche* (MLP) surmonte ces deux limites en insérant une ou plusieurs *couches cachées* qui transforment les entrées brutes en représentations intermédiaires apprises, en appliquant une transformation affine suivie d'une *fonction d'activation* non linéaire avant qu'une couche de sortie linéaire ne produise la prédiction finale. Dans cette section, nous démontrons qu'aucun modèle linéaire ne peut résoudre le problème XOR à quatre points, résolvons explicitement XOR à l'aide de deux unités cachées ReLU, examinons quelles fonctions peuvent représenter les réseaux peu profonds et profonds, puis comparons les fonctions d'activation employées dans l'apprentissage profond moderne.

<!--en:4ea3043f-->
## Limites des modèles linéaires : le problème XOR

<!--en:bc5dfcbc-->
La démonstration la plus éclatante d'une interaction entre caractéristiques n'utilise que quatre points de données : les sommets du carré unité $\{0, 1\}^2$ étiquetés par leur *OU exclusif* (XOR), où $y = 1$ si et seulement si *exactement une* coordonnée vaut $1$ :

<!--en:72e5ed0e-->
Remarquez l'interaction : faire passer $x_1$ de $0$ à $1$ augmente $y$ lorsque $x_2 = 0$, mais diminue $y$ lorsque $x_2 = 1$.

<!--en:d2974410-->
**Proposition.** Quels que soient $w_1, w_2, b \in \mathbb{R}$, la règle de décision linéaire « prédire la classe 1 si $w_1 x_1 + w_2 x_2 + b > 0$ » classe mal au moins l'un des quatre points de XOR.

<!--en:da2de205-->
**Démonstration.** Supposons par l'absurde qu'il existe $w_1, w_2, b$ classant correctement les quatre sommets. Les deux points de classe 1, $(0, 1)$ et $(1, 0)$, imposent $w_2 + b > 0$ et $w_1 + b > 0$, dont la somme donne $w_1 + w_2 + 2b > 0$. Parallèlement, les deux points de classe 0, $(0, 0)$ et $(1, 1)$, imposent $b \leq 0$ et $w_1 + w_2 + b \leq 0$, dont la somme donne $w_1 + w_2 + 2b \leq 0$, contradiction immédiate. $\blacksquare$

<!--en:a68fed3e-->
Géométriquement, les deux diagonales du carré unité partagent le même milieu $(1/2, 1/2)$ (:numref:`fig_mdl-mlp-xor-diagonals`), point où toute fonction affine est égale à la moyenne de ses valeurs aux extrémités de l'une ou l'autre diagonale ; aucune droite ne peut donc séparer les deux diagonales.

<!--en:615b49f2-->
![Les quatre points de XOR, étiquetés selon leur classe. Chaque diagonale relie les deux points d'une même classe, et les deux diagonales se coupent en $(1/2, 1/2)$, de sorte qu'aucune droite ne sépare les classes.](../img/mdl-mlp-xor-diagonals.svg)

<!--en:042165d3-->
## Les couches cachées

<!--en:61903b5f-->
### Le modèle

<!--en:11de8134-->
Pour échapper à la linéarité, un MLP insère une ou plusieurs *couches cachées* entre les caractéristiques d'entrée et la couche de sortie (:numref:`fig_mlp`). Pour une matrice de design d'un mini-lot $\mathbf{X} \in \mathbb{R}^{n \times d}$ ($n$ exemples, $d$ caractéristiques d'entrée), une unique couche cachée de largeur $h$ contient les poids $\mathbf{W}^{(1)} \in \mathbb{R}^{d \times h}$ et les biais $\mathbf{b}^{(1)} \in \mathbb{R}^h$, tandis que la couche de sortie contient les poids $\mathbf{W}^{(2)} \in \mathbb{R}^{h \times q}$ et les biais $\mathbf{b}^{(2)} \in \mathbb{R}^q$. Le MLP à deux couches (une couche cachée) calcule

<!--en:10a4ad8a-->
où les biais sont diffusés sur les lignes et où la *fonction d'activation* non linéaire $\phi$ agit élément par élément sur les *pré-activations* $\mathbf{Z} = \mathbf{X}\mathbf{W}^{(1)} + \mathbf{b}^{(1)}$ pour produire les *activations* cachées $\mathbf{H} \in \mathbb{R}^{n \times h}$. Notez le nombre de paramètres : $(d + 1)h + (h + 1)q$. Sur Fashion-MNIST ($d = 784, q = 10$), une couche cachée de $h = 256$ unités possède $785 \times 256 + 257 \times 10 = 203{,}530$ paramètres, soit 26 fois les $7{,}850$ paramètres de la régression softmax.

<!--en:016af59b-->
![Un MLP comportant 4 entrées, 1 couche cachée de 5 unités cachées et 3 sorties. Les deux couches paramétrées sont entièrement connectées.](../img/mlp.svg)

<!--en:b9cb8e41-->
### Le rôle de la non-linéarité

<!--en:92f084c4-->
Pourquoi l'activation non linéaire $\phi$ est-elle indispensable ? Supposons que nous omettions $\phi$ (en posant $\phi(z) = z$), de sorte que $\mathbf{H} = \mathbf{X}\mathbf{W}^{(1)} + \mathbf{b}^{(1)}$. Reporter $\mathbf{H}$ dans l'équation de sortie replie les deux couches en une unique transformation affine :

<!--en:3dba74a7-->
Sans non-linéarité, empiler un nombre quelconque de couches entièrement connectées n'élargit jamais la famille de fonctions au-delà d'une simple couche linéaire (et si une couche cachée est plus étroite que $\min(d, q)$, elle restreint même $\mathbf{W}$ à un rang faible ; voir l'exercice :exref:`ex_mlp-linear-networks`). Insérer une non-linéarité élément par élément telle que l'*unité linéaire rectifiée* (ReLU),

<!--en:627baa15-->
empêche cet effondrement algébrique.

<!--en:a8ea99a7-->
### Résoudre XOR avec deux unités ReLU

<!--en:4329186c-->
Avec des activations ReLU, une couche cachée de seulement $h = 2$ unités résout proprement XOR :cite:`Goodfellow.Bengio.Courville.2016`. Posons

<!--en:4ed0c703-->
Les deux unités cachées dépendent de la somme des coordonnées $s = x_1 + x_2$ : l'unité 1 calcule $h_1 = \mathrm{ReLU}(s) = s$, tandis que l'unité 2 calcule $h_2 = \mathrm{ReLU}(s - 1)$, qui ne s'active *que* lorsque $s = 2$ (en $(1, 1)$), de sorte que $o = h_1 - 2h_2$ retranche $2$ et ramène la sortie à $0$ :

<!--en:89b7f5f3-->
Observons la géométrie sur la :numref:`fig_mdl-mlp-xor` : la couche cachée envoie *les deux* sommets de classe 1, $(0, 1)$ et $(1, 0)$, exactement sur le même point caché $(1, 0)$, ce qui permet à la droite $h_1 - 2h_2 = 1/2$ dans l'espace caché (à droite) de découper dans l'espace d'entrée (à gauche) la bande diagonale $1/2 < x_1 + x_2 < 3/2$, qui n'est pas un demi-espace.

<!--en:6615ddbc-->
![Résolution de XOR à l'aide de deux unités cachées ReLU. À gauche : dans l'espace d'entrée $(x_1, x_2)$, le réseau prédit la classe 1 à l'intérieur de la bande diagonale $1/2 < x_1 + x_2 < 3/2$. À droite : dans l'espace caché $(h_1, h_2)$, les deux points de classe 1 sont envoyés sur $(1, 0)$, où une unique droite $h_1 - 2h_2 = 1/2$ sépare les classes.](../img/mdl-mlp-xor.svg)

<!--en:1495041a-->
### Réseaux plus profonds

<!--en:f87c329f-->
Plus généralement, un MLP à $K$ couches empile $K - 1$ couches cachées au-dessus de $\mathbf{H}^{(0)} = \mathbf{X}$,

<!--en:940dfe47-->
construisant ainsi une hiérarchie compositionnelle de représentations allant des entrées brutes jusqu'aux logits des classes.

<!--en:44232d7e-->
## Pouvoir expressif

<!--en:11613b98-->
### Approximation universelle

<!--en:5bdd0f99-->
Quelle est la richesse de la classe de fonctions calculables par une unique couche cachée ($K = 2$) ? Sur la droite réelle ($d = 1$), chaque unité cachée ReLU $a_j\,\mathrm{ReLU}(x - t_j)$ apporte une *charnière* plate à gauche de son nœud $t_j$ et modifiant la pente de $a_j$ à droite (:numref:`fig_mdl-mlp-uat-hinges`). Additionner $h$ charnières et une constante produit n'importe quelle ligne polygonale continue affine par morceaux comportant $h$ nœuds intérieurs ; comme toute fonction continue sur un intervalle fermé borné $[a, b]$ peut être approchée uniformément à $\epsilon > 0$ près par une ligne polygonale suffisamment fine, une unique couche cachée ReLU assez large approche toute fonction continue unidimensionnelle avec une précision arbitraire.

<!--en:ec348c07-->
![Approximation d'une courbe lisse sur un intervalle par une somme de charnières ReLU $a_j\,\mathrm{ReLU}(x - t_j)$, à raison d'une unité cachée par changement de pente.](../img/mdl-mlp-uat-hinges.svg)

<!--en:95678bcc-->
Le *théorème d'approximation universelle* généralise cette propriété à une dimension d'entrée $d$ quelconque : un MLP à une seule couche cachée peut approcher *toute* fonction continue sur tout sous-ensemble compact de $\mathbb{R}^d$ avec une exactitude uniforme arbitraire à l'aide de *n'importe quelle* fonction d'activation continue non polynomiale $\phi$ :cite:`Cybenko.1989,Leshno.Lin.Pinkus.ea.1993` (voir l'exercice :exref:`ex_mlp-one-hidden-layer` pour une démonstration en 2D fondée sur les fonctions de crête et le théorème de Stone-Weierstrass).

<!--en:ea3212a1-->
### Profondeur et repliement de l'espace

<!--en:85c8124e-->
Si une seule couche cachée peut déjà tout approcher, pourquoi construire des réseaux *profonds* ? Parce que l'approximation universelle ne dit rien du *nombre d'unités* dont une couche unique a besoin (qui peut croître exponentiellement avec $d$), ni de la capacité de la descente de gradient à apprendre ou à généraliser à partir de données finies.

<!--en:8e740a37-->
La profondeur procure une efficacité exponentielle en paramètres en *composant* des applications qui replient l'espace :cite:`Telgarsky.2016`. Considérons la fonction tente 1D sur $[0, 1]$ calculée par deux unités ReLU :

<!--en:851128a6-->
qui monte de $0$ à $1$ sur $[0, 1/2]$ puis redescend à $0$ sur $[1/2, 1]$ (:numref:`fig_mdl-mlp-depth-folding`). Composer $g$ avec elle-même replie $[0, 1]$ en deux à chaque couche : $g \circ g$ comporte $4$ morceaux affines, $g \circ g \circ g$ en comporte $8$, et la composée $m$ fois $g^{\circ m}$, calculée par $m$ couches cachées de $2$ unités ReLU ($2m$ unités au total), produit une onde en dents de scie à $2^m$ morceaux affines. Représenter cette même onde en dents de scie à $2^m$ morceaux à l'aide d'une *unique* couche cachée exige au moins $2^m - 1$ unités cachées ($1{,}023$ unités sur une seule couche contre $20$ unités réparties sur $10$ couches lorsque $m = 10$).

<!--en:76aa9b96-->
![Composer $m$ fois avec elle-même la fonction tente $g$ à deux unités ReLU double le nombre de segments affines à chaque couche, produisant $2^m$ segments avec seulement $2m$ unités cachées.](../img/mdl-mlp-depth-folding.svg)

<!--en:675c3560-->
## Fonctions d'activation

<!--en:9cf309ab-->
Si presque n'importe quelle fonction non polynomiale $\phi$ suffit pour l'approximation universelle, l'optimisation par descente de gradient dépend de manière cruciale de la dérivée $\phi'(z)$. Pour l'unité cachée $j$ de pré-activation $z_j = \sum_i x_i w^{(1)}_{ij} + b^{(1)}_j$ et d'activation $h_j = \phi(z_j)$, la règle de la chaîne multiplie chaque gradient de poids entrant par la pente locale $\phi'(z_j)$ :

<!--en:c0464431-->
Partout où $\phi'(z_j) \approx 0$, la circulation du gradient s'enlise. La :numref:`fig_mdl-mlp-activations` compare les quatre principales fonctions d'activation et leurs dérivées.

<!--en:9eff52d6-->
![Quatre fonctions d'activation $\phi(z)$ (à gauche) et leurs dérivées $\phi'(z)$ (à droite) : ReLU et GELU (en haut), sigmoïde et $\tanh$ (en bas).](../img/mdl-mlp-activations.svg)

<!--en:9ac318dd-->
- **ReLU et ReLU à fuite :** $\mathrm{ReLU}(z) = \max(z, 0)$ a pour dérivée $1$ lorsque $z > 0$ et $0$ lorsque $z < 0$ (par convention $0$ en $z = 0$). Comme sa pente vaut identiquement $1$ sur toute la demi-droite strictement positive, les unités ReLU actives n'atténuent jamais les gradients lorsque $z$ grandit :cite:`Nair.Hinton.2010,Glorot.Bordes.Bengio.2011`. Si toutefois les poids d'une unité basculent de telle sorte que $z < 0$ sur toutes les entrées d'entraînement, son gradient s'annule définitivement (une *ReLU morte*) ; la *ReLU à fuite* (leaky ReLU), $\max(z, \alpha z)$ avec $\alpha \approx 0.01$, conserve une petite pente strictement positive pour $z < 0$ afin que les unités éteintes puissent récupérer.

<!--en:1a5fba5c-->
- **GELU et SiLU (Swish) :** l'*unité linéaire à erreur gaussienne* $\mathrm{GELU}(z) = z\,\Phi(z)$ (où $\Phi$ désigne la fonction de répartition de la loi normale centrée réduite) et sa cousine $\mathrm{SiLU}(z) = z\,\sigma(z)$ lissent le coude de ReLU à l'origine (en passant par $z = 0$ avec une pente de $1/2$ et un léger creux négatif vers $z \approx -0.75$) et constituent les fonctions d'activation par défaut des transformeurs modernes :cite:`Hendrycks.Gimpel.2016`.

<!--en:841d5af1-->
- **Sigmoïde et tanh :** la sigmoïde logistique $\sigma(z) = 1/(1 + e^{-z}) \in (0, 1)$ a pour dérivée $\sigma'(z) = \sigma(z)(1 - \sigma(z)) \leq 1/4$, tandis que la tangente hyperbolique centrée en zéro $\tanh(z) = (1 - e^{-2z})/(1 + e^{-2z}) = 2\sigma(2z) - 1 \in (-1, 1)$ (exercice :exref:`ex_mlp-sigmoid-tanh`) a pour dérivée $1 - \tanh^2(z) \leq 1$. Toutes deux saturent vers des asymptotes horizontales plates ($\phi'(z) \to 0$) dès que $|z|$ dépasse $\sim 3$, et multiplier $\sigma'(z) \leq 1/4$ à travers $K$ couches contracte les gradients d'au moins $4^{-K}$ (*disparition du gradient*, analysée à la :numref:`sec_numerical_stability`). Aujourd'hui, la sigmoïde et $\tanh$ servent principalement de *portes* bornées et de fonctions de compression d'état au sein des architectures récurrentes (:numref:`chap_modern_rnn`).

<!--en:30ac03ff-->
## Résumé

<!--en:901c964b-->
Les modèles linéaires sont monotones selon chaque coordonnée et ne peuvent capturer des interactions de caractéristiques telles que XOR. Les perceptrons multicouches lèvent ces deux limites en insérant des couches cachées $\mathbf{H}^{(k)} = \phi(\mathbf{H}^{(k-1)}\mathbf{W}^{(k)} + \mathbf{b}^{(k)})$ avant la couche de sortie linéaire ; sans fonction d'activation non linéaire $\phi$, un empilement de transformations affines se replie en une unique application linéaire. Une seule couche cachée suffisamment large munie de n'importe quelle activation continue non polynomiale peut approcher toute fonction continue sur un compact, tandis que la composition de $m$ couches cachées replie l'espace à répétition pour engendrer $2^m$ régions affines avec seulement $O(m)$ unités. Parmi les fonctions d'activation, les rectificateurs tels que ReLU ($\max(z, 0)$) et GELU ($z\Phi(z)$) conservent une pente unité ou quasi unité sur les entrées strictement positives, évitant la saturation des queues qui atténue les gradients à travers les empilements profonds d'unités sigmoïdes ou $\tanh$.

<!--en:2294243a-->
## Exercices

<!--en:6d21cc54-->
1. **Réseaux linéaires.** En l'absence de fonctions d'activation, empiler des couches compose des applications affines en une autre application affine. Considérez un tel réseau de dimension d'entrée $d$, de dimension de sortie $q$ et de largeurs cachées $h_1, \ldots, h_{K-1}$. Montrez qu'il représente exactement les applications affines $\mathbf{X}\mathbf{W} + \mathbf{b}$ dont la matrice de poids $\mathbf{W}$ est de rang au plus $\min(h_1, \ldots, h_{K-1})$. Déduisez-en un exemple dans lequel ajouter une couche cachée à un modèle linéaire restreint strictement sa classe de fonctions.
   :exlabel:`ex_mlp-linear-networks`

<!--en:4e88943e-->
1. **XOR à la main.** La :numref:`fig_mdl-mlp-xor` présente un réseau ReLU à deux unités qui calcule XOR en envoyant les deux entrées de classe 1 sur le même point caché.
    1. Trouvez des poids pour un réseau ReLU à deux unités qui calcule lui aussi XOR mais envoie les deux entrées de classe 1 sur des points cachés *distincts*, et vérifiez votre solution sur les quatre entrées.
    1. Montrez qu'aucun réseau comportant une unique unité cachée ReLU et une sortie linéaire ne classe correctement XOR, quel que soit le seuil appliqué à sa sortie.

<!--en:593b0620-->
1. **Sigmoïde et tanh.** Les deux fonctions d'écrasement sont étroitement liées.
    1. Montrez que $\tanh(z) = 2\sigma(2z) - 1$.
    1. Montrez que, pour tout MLP à activations cachées tanh, il existe un MLP de même architecture à activations cachées sigmoïdes qui calcule exactement la même fonction, et réciproquement. Précisez comment se transforment les poids et les biais.
   :exlabel:`ex_mlp-sigmoid-tanh`

<!--en:14d854db-->
1. **Profondeur et morceaux affines.** ● Sur la droite réelle, un réseau ReLU à une couche cachée de $h$ unités comporte au plus $h + 1$ morceaux affines, tandis que chaque composition par la fonction tente à deux unités de la :numref:`fig_mdl-mlp-depth-folding` double ce nombre de morceaux. Cet exercice rend exact le gain apporté par la profondeur pour un réseau à trois unités par couche.
    1. Prenez trois unités cachées $\mathrm{ReLU}(w_j x + b_j)$ de poids d'entrée $w_1 = w_2 = 1$ et $w_3 = -1$, dont les articulations $-b_j/w_j$ se situent en $1/6$, $2/6$ et $4/6$. Choisissez les poids et le biais de sortie pour que la sortie $f$ du réseau prenne les valeurs $0, 1, 0, 1, 0$ en $x = 0, 1/6, 2/6, 4/6, 1$.
    1. Comptez les morceaux affines de $f \circ f$ sur $[0, 1]$, puis ceux de la composée $m$ fois $f \circ \cdots \circ f$. Expliquez, à partir de la façon dont la composition par $f$ replie le graphe, pourquoi chaque composition multiplie le nombre de morceaux au lieu d'en ajouter.
    1. La composée $m$ fois est calculée par un réseau de $m$ couches cachées à trois unités chacune. De combien d'unités cachées un réseau à une seule couche cachée aurait-il besoin pour représenter la même fonction ? Comparez le nombre de paramètres des deux réseaux.

    *Adapté de Simon Prince, [Understanding Deep Learning](https://udlbook.github.io/udlbook/), exercice 4.8.*

<!--en:796303ed-->
1. **Une seule couche cachée suffit.** ● Sur la droite réelle, une unique couche cachée approche une fonction continue par une ligne polygonale, à raison d'une charnière par articulation. Dans le plan, il n'y a plus d'articulations ponctuelles à placer et la démonstration requiert une autre idée : utiliser des fonctions qui ne varient que suivant une seule direction.
    1. Soit $\psi$ une fonction continue sur $\mathbb{R}$ et soit $\mathbf{w} \in \mathbb{R}^2$. Montrez qu'une unique couche cachée approche uniformément, sur tout sous-ensemble compact du plan, la *fonction de crête* $\psi(\mathbf{w}^\top \mathbf{x})$, qui est constante le long de toute droite orthogonale à $\mathbf{w}$.
    1. Le théorème de Stone-Weierstrass affirme ceci : si un ensemble de fonctions continues sur un compact est stable par somme, produit et multiplication par un scalaire, contient les constantes et contient, pour tout couple de points distincts, une fonction prenant des valeurs différentes en ces deux points, alors toute fonction continue sur ce compact est limite uniforme de fonctions de cet ensemble. Montrez que les combinaisons linéaires finies de $\cos(\boldsymbol{\omega}^\top \mathbf{x})$ et $\sin(\boldsymbol{\omega}^\top \mathbf{x})$, avec $\boldsymbol{\omega} \in \mathbb{R}^2$, forment un tel ensemble.
    1. Déduisez-en qu'une unique couche cachée approche toute fonction continue sur un sous-ensemble compact du plan.
   :exlabel:`ex_mlp-one-hidden-layer`

    *Adapté de Michael Nielsen, [Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/chap4.html), chapitre 4.*

<!--en:5eb13fea-->
[Discussions](https://d2l.discourse.group/t/90)

<!--en:28d2bc2f-->
[Discussions](https://d2l.discourse.group/t/91)

<!--en:efa9eb92-->
[Discussions](https://d2l.discourse.group/t/226)

<!--en:69a8331d-->
[Discussions](https://d2l.discourse.group/t/17984)

<!--en:f744bb21-->
Perceptrons multicouches : couches cachées et non-linéarité<br>**XOR et interactions de caractéristiques · représentations cachées · approximation universelle · repliement en profondeur · dérivées d'activation**

<!--en:a72d7daf-->
::: {.slide title="Deux limites structurelles des modèles linéaires"}

<!--en:777ade46-->
[Pourquoi la linéarité échoue]{.kicker}

<!--en:5cf723dc-->
- **Monotonie selon chaque coordonnée :** augmenter la caractéristique $x_i$ pousse toujours $o_j = \sum_i x_i w_{ij} + b_j$ dans le même sens, alors que des grandeurs réelles comme le risque sanitaire en fonction de la température corporelle s'élèvent des *deux* côtés de $37^\circ\textrm{C}$.

<!--en:1530da0d-->
- **Aucune interaction entre caractéristiques :** augmenter $x_i$ de $1$ décale $o_j$ de $w_{ij}$ quelle que soit la valeur des autres caractéristiques, tandis que le sens d'un pixel clair dépend du fait que ses voisins forment un col ou une manche.

<!--en:40147df7-->
- **Caractéristiques intermédiaires apprises :** énumérer à la main les interactions entre pixels sur $d = 784$ pixels est impraticable ; les couches cachées les apprennent directement à partir des données.

<!--en:6df5945f-->
::: {.slide title="Le problème XOR : quatre points qu'aucune droite ne sépare"}

<!--en:76b62535-->
[Interactions de caractéristiques]{.kicker}

<!--en:1a53cc02-->
- **Inversion du sens sur $\{0, 1\}^2$ :** faire passer $x_1$ de $0$ à $1$ *augmente* $y = x_1 \oplus x_2$ lorsque $x_2 = 0$, mais *diminue* $y$ lorsque $x_2 = 1$.

<!--en:55d8e2ec-->
- **Démonstration algébrique d'impossibilité :** la classe $1$ en $(0, 1), (1, 0)$ impose $w_1 + w_2 + 2b > 0$, tandis que la classe $0$ en $(0, 0), (1, 1)$ impose $w_1 + w_2 + 2b \le 0$, d'où une contradiction. $\blacksquare$

<!--en:17e81d52-->
- **Milieu commun des diagonales :** les deux diagonales se coupent en $(1/2, 1/2)$, si bien que tout classifieur linéaire classe mal au moins un sommet.

<!--en:45b028ee-->
::: {.slide title="Couches cachées : applications affines suivies d'une non-linéarité"}

<!--en:ee7c2c3b-->
[L'architecture MLP]{.kicker}

<!--en:b55afcd2-->
Un MLP dépasse la linéarité en insérant une ou plusieurs *couches cachées* qui transforment un mini-lot $\mathbf{X} \in \mathbb{R}^{n \times d}$ en représentations apprises $\mathbf{H} \in \mathbb{R}^{n \times h}$ avant la couche de sortie :

<!--en:f3394ccd-->
- **Paramètres de première couche :** $\mathbf{W}^{(1)} \in \mathbb{R}^{d \times h}$ et le biais ligne diffusé $\mathbf{b}^{(1)} \in \mathbb{R}^h$ calculent les pré-activations $\mathbf{Z} \in \mathbb{R}^{n \times h}$.

<!--en:2975f9f5-->
- **Activation élément par élément $\phi$ :** applique une non-linéarité scalaire (telle que $\mathrm{ReLU}(z) = \max(z, 0)$) à chaque élément.

<!--en:892ac331-->
- **Couche de sortie :** $\mathbf{W}^{(2)} \in \mathbb{R}^{h \times q}$ et $\mathbf{b}^{(2)} \in \mathbb{R}^q$ projettent les caractéristiques cachées $\mathbf{H}$ vers les logits $\mathbf{O} \in \mathbb{R}^{n \times q}$.

<!--en:d4744a44-->
::: {.slide title="Pourquoi empiler des couches linéaires sans φ s'effondre"}

<!--en:592b0463-->
[Le rôle de la non-linéarité]{.kicker}

<!--en:519ca1dc-->
- **Gain nul en pouvoir expressif :** sans $\phi$, tout empilement de couches linéaires se réduit par produit à une unique application affine $d \times q$ qui échoue toujours sur XOR.

<!--en:0c358352-->
- **Goulot d'étranglement de rang faible :** si $h_k < \min(d, q)$, alors $\mathrm{rank}(\mathbf{W}) \le h_k$, ce qui *restreint* strictement la classe de modèles linéaires.

<!--en:2c1b984d-->
- **La non-linéarité bloque l'associativité :** l'activation élément par élément $\mathrm{ReLU}(z) = \max(z, 0)$ empêche de factoriser $\mathrm{ReLU}(\mathbf{X}\mathbf{W}^{(1)})\mathbf{W}^{(2)}$ en $\mathbf{X}(\mathbf{W}^{(1)}\mathbf{W}^{(2)})$.

<!--en:37bf730c-->
::: {.slide title="Résoudre explicitement XOR avec deux unités cachées ReLU"}

<!--en:d9f29e36-->
[Exemple constructif]{.kicker}

<!--en:3ca8bbe7-->
Avec $h = 2$ unités cachées ReLU, on peut résoudre analytiquement XOR en faisant lire aux deux unités la somme des coordonnées $s = x_1 + x_2$ avec des seuils en $0$ et en $1$ :

<!--en:00930b57-->
- **Unité 1 ($h_1 = \mathrm{ReLU}(x_1 + x_2)$) :** suit la somme $s \in \{0, 1, 2\}$ sur les quatre sommets.

<!--en:0c635cba-->
- **Unité 2 ($h_2 = \mathrm{ReLU}(x_1 + x_2 - 1)$) :** reste à $0$ en $(0, 0), (0, 1), (1, 0)$ et ne s'allume ($h_2 = 1$) *qu'*en $(1, 1)$, de sorte que $o = h_1 - 2h_2$ retranche $2$ et replie $(1, 1)$ à $0$.

<!--en:bb3c51a6-->
::: {.slide title="Autres poids pour XOR et limites d'une unité unique"}

<!--en:eab2b661-->
[Exemple constructif · Unicité]{.kicker}

<!--en:32fd6f9a-->
- **Points cachés distincts :** poser $h_1 = \mathrm{ReLU}(x_1 - x_2)$ et $h_2 = \mathrm{ReLU}(x_2 - x_1)$ envoie $(1, 0) \mapsto (1, 0)$ et $(0, 1) \mapsto (0, 1)$, tout en écrasant les deux sommets de classe 0, $(0, 0)$ et $(1, 1)$, sur $(0, 0)$ afin que $o = h_1 + h_2$ résolve exactement XOR.

<!--en:a0d650b2-->
- **Pourquoi 1 seule unité ReLU ne peut pas résoudre XOR :** une unité unique $h_1 = \mathrm{ReLU}(w_1 x_1 + w_2 x_2 + b)$ est monotone suivant $(w_1, w_2)$ et ne peut découper qu'un seul demi-espace ; $h \ge 2$ est donc minimal.

<!--en:c1a071b6-->
::: {.slide title="Géométrie de XOR : replier l'espace jusqu'à le rendre séparable"}

<!--en:5630e7d3-->
[Apprentissage de représentations]{.kicker}

<!--en:3caa76ff-->
Visualiser l'espace d'entrée $(x_1, x_2)$ à côté de l'espace caché appris $(h_1, h_2)$ révèle comment les couches cachées classent des ensembles non linéairement séparables :

<!--en:7691ec0c-->
- **Espace d'entrée (à gauche) :** le réseau découpe la bande diagonale $1/2 < x_1 + x_2 < 3/2$ par intersection de deux demi-espaces.

<!--en:b5591653-->
- **Espace caché (à droite) :** l'application $(x_1, x_2) \mapsto (h_1, h_2)$ replie le carré unité le long de $x_1 + x_2 = 1$, envoyant *les deux* sommets de classe 1, $(0, 1)$ et $(1, 0)$, sur l'unique point caché $(1, 0)$.

<!--en:3ece3ca8-->
- **Lecture linéaire :** dans l'espace caché, l'unique droite $h_1 - 2h_2 = 1/2$ sépare nettement la classe $1$ de la classe $0$.

<!--en:5838a916-->
::: {.slide title="Échelle des paramètres et hiérarchies compositionnelles profondes"}

<!--en:fafe39f2-->
[De 2 couches à K couches]{.kicker}

<!--en:1558fef5-->
- **Nombre général de paramètres à 1 couche cachée :** $(d + 1)h + (h + 1)q = dh + h + hq + q$ paramètres et $dh + hq$ multiplications-additions par exemple.

<!--en:c306c86e-->
- **Prépondérance de la première couche sur Fashion-MNIST ($d = 784, h = 256, q = 10$) :** $\mathbf{W}^{(1)}, \mathbf{b}^{(1)}$ concentrent $785 \times 256 = 200{,}960$ des $203{,}530$ paramètres, soit près de $99\%$ du modèle.

<!--en:bfd7bde0-->
- **Ajout d'une seconde couche cachée ($256 \to 256$) :** ajoute $257 \times 256 = 65{,}792$ paramètres ($269{,}322$ au total).

<!--en:75d00da2-->
::: {.slide title="Approximation universelle 1D : une somme de charnières ReLU"}

<!--en:6f77220b-->
[Pouvoir expressif · Largeur]{.kicker}

<!--en:6ba146f7-->
Quelles fonctions une unique couche cachée ($K = 2$) peut-elle représenter ? Sur la droite réelle ($d = 1$), chaque unité ReLU $a_j\,\mathrm{ReLU}(x - t_j)$ agit comme une *charnière* au nœud $t_j$ :

<!--en:7a38b314-->
- **Lignes polygonales affines par morceaux :** l'unité $j$ vaut $0$ pour $x \le t_j$ et modifie la pente totale de $a_j$ pour $x > t_j$. Additionner $h$ charnières et un biais de sortie construit *n'importe quelle* ligne polygonale continue à $h$ nœuds intérieurs ($h + 1$ segments affines).

<!--en:a63f14d0-->
- **Approximation uniforme sur $[a, b]$ :** toute fonction continue sur un segment fermé borné pouvant être approchée à $\epsilon > 0$ près par une ligne polygonale assez fine, une unique couche ReLU assez large approche toute fonction continue 1D.

<!--en:1d80d496-->
::: {.slide title="Le théorème d'approximation universelle et ses limites"}

<!--en:f067cafb-->
[Pouvoir expressif · Garanties face à la réalité]{.kicker}

<!--en:5d6319af-->
- **Approximation universelle (Cybenko, 1989 ; Leshno et al., 1993) :** pour toute fonction continue non polynomiale $\phi$ et toute fonction continue $f$ sur un compact $K \subset \mathbb{R}^d$, il existe un MLP à 1 couche cachée $g(\mathbf{x}) = \sum_{j=1}^h v_j\phi(\mathbf{w}_j^\top\mathbf{x} + b_j) + b^{(2)}$ vérifiant $\sup_{\mathbf{x} \in K}|f(\mathbf{x}) - g(\mathbf{x})| < \epsilon$.

<!--en:14428f82-->
- **Fléau exponentiel de la largeur :** approcher des fonctions oscillantes dans $\mathbb{R}^d$ avec une seule couche cachée peut exiger $h = \Omega(\epsilon^{-d})$ unités.

<!--en:ef37f232-->
- **Aucune garantie d'apprenabilité :** le théorème prouve que de bons poids *existent*, mais non que la SGD les trouve ni qu'elle généralise à partir d'un échantillon fini.

<!--en:99e8375d-->
::: {.slide title="Pourquoi la profondeur compte : composer des plis multiplie les morceaux"}

<!--en:4cf6aebb-->
[Pouvoir expressif · Efficacité de la profondeur]{.kicker}

<!--en:4dbd856f-->
Tandis qu'ajouter des unités à une *unique* couche cachée ajoute des charnières une par une ($h + 1$ morceaux affines), empiler des couches *compose* des applications de repliement d'espace et **multiplie** le nombre de morceaux affines (Telgarsky, 2016) :

<!--en:9e3085d6-->
- **L'application tente à 2 ReLU :** sur $[0, 1]$, deux unités ReLU calculent la fonction tente symétrique :
  $$g(z) = 2\,\mathrm{ReLU}(z) - 4\,\mathrm{ReLU}(z - 1/2)$$

<!--en:34bd0548-->
- **Repliement exponentiel en profondeur :** chaque composition par $g$ replie $[0, 1]$ en deux en doublant les segments affines : $g^{\circ m}$ comporte $2^m$ morceaux affines avec seulement $m$ couches cachées de $2$ unités ($2m$ unités au total).

<!--en:811c3435-->
- **10 couches contre 1 couche :** pour $m = 10$, un réseau profond de $20$ unités ReLU produit $2^{10} = 1{,}024$ morceaux ; l'égaler avec une seule couche cachée exige $2^{10} - 1 = 1{,}023$ unités.

<!--en:46b23265-->
::: {.slide title="Fonctions d'activation et circulation du gradient"}

<!--en:59a66cec-->
[Fonctions d'activation · Vue d'ensemble]{.kicker}

<!--en:8c5f46ca-->
Si n'importe quelle fonction non polynomiale $\phi$ suffit à l'approximation universelle, l'entraînement par descente de gradient dépend de la dérivée $\phi'(z)$, qui module chaque gradient entrant par la règle de la chaîne :

<!--en:83ad9e2c-->
- **Activations rectifiantes (en haut) :** ReLU conserve une pente égale à $1$ pour les pré-activations strictement positives et GELU une pente proche de $1$ dès que $z \gtrsim 1$, laissant passer les gradients sans atténuation à travers les empilements profonds.

<!--en:0eb4ee53-->
- **Activations écrasantes (en bas) :** la sigmoïde et $\tanh$ compriment $\mathbb{R}$ dans des intervalles bornés, de sorte que leurs dérivées $\phi'(z) \to 0$ saturent dans les deux queues ($|z| \gtrsim 3$).

<!--en:c948752f-->
::: {.slide title="Activations rectifiantes : ReLU, ReLU à fuite et GELU"}

<!--en:51bfab6e-->
[Fonctions d'activation · Non saturantes]{.kicker}

<!--en:0eb29c6f-->
Les réseaux profonds modernes adoptent par défaut des non-linéarités rectifiantes dans leurs couches cachées car elles ne saturent jamais sur les entrées strictement positives :

<!--en:4c46b30a-->
- **ReLU ($\mathrm{ReLU}(z) = \max(z, 0)$) :** dérivée égale à $1$ pour $z > 0$ et à $0$ pour $z < 0$ ($0$ en $z = 0$ par convention). S'évalue en une seule comparaison et transmet les gradients sans atténuation sur les unités actives.

<!--en:a3affb0c-->
- **Écueil des ReLU mortes et ReLU à fuite :** si un grand pas de gradient repousse les poids d'une unité de telle sorte que $z_j < 0$ sur *tous* les exemples d'entraînement, $\phi'(z_j) = 0$ annule définitivement les gradients de ses poids. La *ReLU à fuite*, $\max(z, \alpha z)$ avec $\alpha \approx 0.01$, conserve une légère pente négative permettant aux unités inactives de récupérer.

<!--en:f2e3aa81-->
- **GELU ($z\,\Phi(z)$) et SiLU ($z\,\sigma(z)$) :** pondèrent $z$ par la fonction de répartition de la loi normale centrée réduite $\Phi(z)$ (ou la sigmoïde logistique $\sigma(z)$), lissant le coude de ReLU en $z = 0$ (où $\mathrm{GELU}'(0) = 1/2$) avec un léger creux négatif près de $z \approx -0.75$. Choix standard des transformeurs modernes.

<!--en:78491279-->
::: {.slide title="Activations écrasantes : sigmoïde, tanh et saturation"}

<!--en:2555b79b-->
[Fonctions d'activation · Portes bornées]{.kicker}

<!--en:00deba3d-->
Les réseaux de neurones classiques employaient des courbes en S lisses qui compriment $\mathbb{R}$ dans $(0, 1)$ ou $(-1, 1)$, mais souffrent d'une forte atténuation du gradient en profondeur :

<!--en:b3822f9b-->
- **Sigmoïde logistique :** $\sigma(z) = \frac{1}{1 + e^{-z}} \in (0, 1)$ a pour dérivée $\sigma'(z) = \sigma(z)(1 - \sigma(z)) \le 1/4$ (maximale en $z = 0$). Même près de $z = 0$, empiler $K = 10$ couches sigmoïdes contracte les gradients d'au moins $4^{-10} \approx 10^{-6}$.

<!--en:88fc9e3c-->
- **Tangente hyperbolique :** $\tanh(z) = \frac{1 - e^{-2z}}{1 + e^{-2z}} = 2\sigma(2z) - 1 \in (-1, 1)$ est centrée en zéro et de dérivée $1 - \tanh^2(z) \le 1$ en $z = 0$, évitant la pénalité d'un facteur $1/4$ près de l'origine.

<!--en:c1458931-->
- **Saturation des queues en $|z| = 4$ :** en $z = \pm 4$, $\sigma'(\pm 4) \approx 0.018$ et $\tanh'(\pm 4) \approx 0.0013$, écrasant toutes deux les gradients de $>98\%$. Aujourd'hui, $\sigma$ et $\tanh$ servent de sorties probabilistes ou de *portes* multiplicatives dans les LSTM et GRU plutôt que d'activations cachées profondes.

<!--en:5f9e5edd-->
::: {.slide title="Comparaison quantitative des dérivées d'activation"}

<!--en:3962e33b-->
[Fonctions d'activation · Face-à-face]{.kicker}

<!--en:c1c560ad-->
- **Queue positive ($z = +4$) :** ReLU, ReLU à fuite et GELU maintiennent toutes une pente unité ($\phi'(+4) = 1.000$), tandis que la sigmoïde ($0.018$) et $\tanh$ ($0.0013$) atténuent les gradients de $>98\%$.

<!--en:0a999595-->
- **Origine ($z = 0$) :** la sigmoïde culmine à $\sigma'(0) = 0.25$ (contraction de $4\times$ par couche même sans saturation) ; $\tanh'(0) = 1.00$ et $\mathrm{GELU}'(0) = 0.50$.

<!--en:675eeaad-->
- **Queue négative ($z = -4$) :** ReLU vaut $0$ (morte si $z < 0$ sur toutes les entrées) ; la ReLU à fuite conserve une pente de $0.01$ permettant la récupération.

<!--en:a448b9bb-->
::: {.slide title="Vérification des acquis : paramètres, morceaux et survie du gradient"}

<!--en:ffcb46a8-->
[Vérification]{.kicker}

<!--en:cb0b984a-->
Vérifier la maîtrise des mécanismes des MLP sur trois calculs rapides :

<!--en:e9dbe500-->
1. **Nombre de paramètres à deux couches cachées :** sur Fashion-MNIST ($d = 784, q = 10$), combien de paramètres au total comporte un MLP à deux couches cachées de largeur $256$ ($784 \to 256 \to 256 \to 10$, avec biais) ? Et que se passe-t-il si l'on supprime toutes les fonctions $\phi$ ?

<!--en:ea5b00c8-->
2. **Morceaux en profondeur contre largeur :** pour une entrée et une sortie 1D, combien de morceaux affines $12$ unités ReLU peuvent-elles créer dans $1$ couche cachée de $12$ unités contre $6$ couches cachées de $2$ unités ?

<!--en:1a9521bd-->
3. **Produit des pentes sur 5 couches :** le long d'une chaîne de $5$ unités cachées à poids unités ($w = 1$), quelle fraction du gradient amont survit si chaque unité se situe en $z = 0$ sous sigmoïde contre $z = 4$ sous ReLU ?

<!--en:557b98b6-->
**Réponses :**

<!--en:a352614e-->
1. **Paramètres :** $785 \times 256 + 257 \times 256 + 257 \times 10 = 200{,}960 + 65{,}792 + 2{,}570 = 269{,}322$. Sans $\phi$, tout le réseau s'effondre en une unique application affine $784 \times 10$ ($7{,}850$ paramètres effectifs).

<!--en:b14b19c9-->
2. **Morceaux :** une couche de $12$ unités produit au plus $12 + 1 = 13$ morceaux ; $6$ couches de $2$ unités ($g^{\circ 6}$) produisent $2^6 = 64$ morceaux.

<!--en:3625fc60-->
3. **Survie du gradient :** la sigmoïde en $z = 0$ conserve $(1/4)^5 = 1/1024 \approx 0.1\%$ ; ReLU en $z = 4$ conserve $1^5 = 100\%$.

<!--en:c8be603c-->
::: {.slide title="Résumé : perceptrons multicouches et fonctions d'activation"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:e933cf29-->
| Concept / opération | Forme mathématique | Propriété clé / complexité | Rôle en apprentissage profond |

<!--en:04c2e87e-->
| **MLP à 1 couche cachée** | $\mathbf{H} = \phi(\mathbf{X}\mathbf{W}^{(1)} + \mathbf{b}^{(1)})$, $\mathbf{O} = \mathbf{H}\mathbf{W}^{(2)} + \mathbf{b}^{(2)}$ | $(d + 1)h + (h + 1)q$ paramètres | Apprend des interactions non linéaires (p. ex. XOR, parties d'image) |

<!--en:34ab9199-->
| **Effondrement linéaire ($\phi = \mathrm{id}$)** | $\mathbf{O} = \mathbf{X}(\mathbf{W}^{(1)}\mathbf{W}^{(2)}) + \mathbf{b}$ | Rang $\le \min(d, h, q)$ | Prouve que la non-linéarité $\phi$ est indispensable dans chaque couche cachée |

<!--en:a6318691-->
| **Approximation universelle** | $\sum_{j=1}^h v_j\,\phi(\mathbf{w}_j^\top\mathbf{x} + b_j) + b^{(2)}$ | Approche toute $f$ continue sur un compact $K \subset \mathbb{R}^d$ | Garantit l'existence pour $K = 2$, mais la largeur $h$ peut croître en $\Omega(\epsilon^{-d})$ |

<!--en:bc7e9144-->
| **Repliement d'espace en profondeur** | $g^{\circ m}(z)$ avec la tente $g$ à 2 ReLU | $2^m$ morceaux avec $2m$ unités ($O(m)$ contre $O(2^m)$) | Explique pourquoi les compositions profondes atteignent une efficacité exponentielle |

<!--en:6e74a524-->
| **ReLU / GELU** | $\max(z, 0)$ / $z\,\Phi(z)$ | $\phi'(z) = 1$ pour $z \gg 0$ ; $\phi'(z) = 0$ pour $z \ll 0$ | Activations par défaut des couches cachées ; évitent la saturation des queues |

<!--en:45b6af7f-->
| **Sigmoïde / Tanh** | $\frac{1}{1+e^{-z}}$ / $2\sigma(2z) - 1$ | $\sigma'(0) = 1/4$, $\tanh'(0) = 1$ ; $\phi'(\pm 4) < 0.02$ | Portes bornées, probabilités binaires et compression d'états récurrents |
