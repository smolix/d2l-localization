<!--en:dfe88535-->
# Rétropropagation

<!--en:93f840b7-->
Dans la :numref:`sec_mlp-implementation`, nous avons entraîné les $203{,}530$ paramètres de notre MLP sur Fashion-MNIST sans écrire la moindre dérivée à la main : la différenciation automatique a calculé chaque gradient pour nous. Dans la :numref:`sec_autograd`, nous en avons vu le principe général : la différenciation automatique en mode inverse enregistre la passe avant sous la forme d'un graphe de calcul, puis applique la règle de la chaîne à rebours à partir de la perte scalaire.

<!--en:3c8bfbcf-->
Dans cette section, nous ouvrons cette boîte noire pour les perceptrons multicouches. Un MLP entier ne requiert que **trois règles locales de calcul matriciel** : la multiplication matricielle, l'addition d'un biais diffusé et l'activation élément par élément. Les parcourir permet de répondre à trois questions d'ingénierie essentielles :

<!--en:6130e6f7-->
1. Comment une unique passe arrière calcule-t-elle des centaines de milliers de dérivées partielles pour un coût arithmétique ne dépassant pas environ $2\times$ celui d'une passe avant ?

<!--en:68bc102c-->
2. Pourquoi l'entraînement consomme-t-il beaucoup plus de mémoire GPU que l'inférence, et pourquoi cette mémoire croît-elle linéairement avec la taille du mini-lot $n$ et la profondeur $K$ ?

<!--en:6ee47c78-->
3. Comment les unités ReLU mortes ainsi que la disparition et l'explosion des gradients découlent-elles mécaniquement de la récurrence arrière ?

<!--en:7c4f2d09-->
## Graphes de calcul

<!--en:f5edf441-->
### Un petit graphe

<!--en:113b7acd-->
Pour revoir la différenciation en mode inverse sous sa forme la plus dépouillée, considérons l'expression à trois scalaires $e = (a + b)\,c$ en $a = 2, b = 1, c = -3$ (:numref:`fig_mdl-mlp-backprop-small`). La *passe avant* (de gauche à droite) calcule $u = a + b = 3$ et $e = u\,c = -9$. La *passe arrière* (de droite à gauche) initialise $\partial e / \partial e = 1$ et applique une dérivée locale par nœud :

<!--en:02aae982-->
- Au nœud de multiplication $e = u\,c$ : $\partial e / \partial u = c = -3$ et $\partial e / \partial c = u = 3$.

<!--en:34bcecc4-->
- Au nœud d'addition $u = a + b$ : $\partial u / \partial a = \partial u / \partial b = 1$, d'où $\partial e / \partial a = \partial e / \partial b = -3$.

<!--en:d9319349-->
![Graphe de calcul de $e = (a + b)\,c$ en $a = 2, b = 1, c = -3$, montrant les valeurs de la passe avant (en noir) et les dérivées en mode inverse $\partial e / \partial (\cdot)$ (en rouge).](../img/mdl-mlp-backprop-small.svg)

<!--en:dc037565-->
Remarquez deux règles universelles déjà visibles ici : (i) un nœud d'addition recopie tel quel son gradient entrant vers chaque terme de la somme, tandis qu'un nœud de multiplication multiplie le gradient entrant par l'*autre* facteur (ce qui oblige la passe avant à mettre en cache $u$ et $c$) ; et (ii) la passe arrière parcourt le graphe dans l'*ordre topologique inverse*.

<!--en:2abc79ed-->
### Le graphe d'un MLP

<!--en:f1ab404a-->
Considérons maintenant notre MLP à une couche cachée (:numref:`fig_forward`) sur un mini-lot $\mathbf{X} \in \mathbb{R}^{n \times d}$, de paramètres $\mathbf{W}^{(1)} \in \mathbb{R}^{d \times h}$, $\mathbf{b}^{(1)} \in \mathbb{R}^h$, $\mathbf{W}^{(2)} \in \mathbb{R}^{h \times q}$ et $\mathbf{b}^{(2)} \in \mathbb{R}^q$, muni de la pénalité $\ell_2$ de décroissance des poids $s = \frac{\lambda}{2}(\|\mathbf{W}^{(1)}\|_{\textrm{F}}^2 + \|\mathbf{W}^{(2)}\|_{\textrm{F}}^2)$ :

<!--en:0d0c3a5d-->
où $L$ désigne la perte d'entropie croisée moyenne sur le mini-lot et $\|\mathbf{W}\|_{\textrm{F}}^2 = \sum_{r,j} w_{rj}^2$ le carré de la norme de Frobenius.

<!--en:d0836c3f-->
![Graphe de calcul de la passe avant d'un MLP à une couche cachée avec décroissance des poids ($d = 784, h = 256, q = 10$). Les nœuds de paramètres sont grisés ; chaque matrice de poids alimente à la fois sa couche affine et la pénalité de régularisation $s$.](../img/mdl-mlp-forward-graph.svg)

<!--en:17b008a9-->
## Rétropropagation à travers un MLP

<!--en:798c3056-->
### Règles locales pour les matrices

<!--en:0f7bdb09-->
Pour toute matrice $\mathbf{A}$, nous notons $\partial J / \partial \mathbf{A}$ la matrice des dérivées partielles $(\partial J / \partial a_{ij})$ ayant *exactement la même forme* que $\mathbf{A}$. Trois règles locales de produits vecteur-jacobienne (:numref:`subsec_mdl-layer-vjp`) suffisent à traiter chaque couche d'un MLP :

<!--en:7fd937bb-->
1. **Multiplication matricielle ($\mathbf{A} = \mathbf{X}\mathbf{W}$ avec $\mathbf{X} \in \mathbb{R}^{n \times d}, \mathbf{W} \in \mathbb{R}^{d \times h}$) :** étant donné le gradient amont $\mathbf{G} = \partial J / \partial \mathbf{A} \in \mathbb{R}^{n \times h}$, puisque $a_{ij} = \sum_r x_{ir} w_{rj}$, la règle de la chaîne donne $\partial J / \partial w_{rj} = \sum_i x_{ir} g_{ij}$ et $\partial J / \partial x_{ir} = \sum_j g_{ij} w_{rj}$, soit sous forme matricielle :
   $$
   \frac{\partial J}{\partial \mathbf{W}} = \mathbf{X}^\top \mathbf{G}, \qquad
   \frac{\partial J}{\partial \mathbf{X}} = \mathbf{G}\,\mathbf{W}^\top.
   $$
   :eqlabel:`eq_backprop-matmul`
   Remarquez comme les dimensions s'emboîtent exactement : $\mathbf{X}^\top\mathbf{G}$ est de taille $(d \times n)(n \times h) = d \times h$ (celle de $\mathbf{W}$), et $\mathbf{G}\mathbf{W}^\top$ est de taille $(n \times h)(h \times d) = n \times d$ (celle de $\mathbf{X}$). Tout comme pour la multiplication scalaire, le calcul de $\partial J / \partial \mathbf{W}$ requiert l'entrée mise en cache $\mathbf{X}$, tandis que le calcul de $\partial J / \partial \mathbf{X}$ rétropropage le signal d'erreur à travers $\mathbf{W}^\top$.

<!--en:786b77d2-->
2. **Addition d'un biais diffusé ($\mathbf{Z} = \mathbf{A} + \mathbf{b}$ avec $\mathbf{b} \in \mathbb{R}^h$) :** comme $b_j$ est ajouté à chaque ligne $i$ de la colonne $j$, $\partial J / \partial \mathbf{A} = \mathbf{G}$ traverse le nœud sans modification, tandis que $\partial J / \partial \mathbf{b} = \mathbf{G}^\top\mathbf{1}_n$ somme $\mathbf{G}$ sur les $n$ exemples (lignes).

<!--en:32d98056-->
3. **Activation élément par élément ($\mathbf{H} = \phi(\mathbf{Z})$) :** puisque $h_{ij} = \phi(z_{ij})$ ne dépend que de l'élément $(i, j)$, le gradient amont est modulé élément par élément (produit de Hadamard $\odot$) par la pente locale de l'activation :
   $$\frac{\partial J}{\partial \mathbf{Z}} = \frac{\partial J}{\partial \mathbf{H}} \odot \phi'(\mathbf{Z}).$$

<!--en:e2e02f72-->
### La passe arrière

<!--en:a55b8c8b-->
En partant de $\partial J / \partial \mathbf{O} = \frac{1}{n}(\hat{\mathbf{Y}} - \mathbf{Y})$ (:numref:`subsec_softmax_and_derivatives`, où $\hat{\mathbf{Y}} = \mathrm{softmax}(\mathbf{O})$ et $\mathbf{Y} \in \{0, 1\}^{n \times q}$ est la matrice d'étiquettes one-hot) et de $\partial s / \partial \mathbf{W}^{(k)} = \lambda \mathbf{W}^{(k)}$, l'application de nos trois règles dans l'ordre topologique inverse, de la sortie vers l'entrée, livre la passe arrière complète du MLP :

<!--en:aa31ea54-->
Pour un MLP général à $K$ couches ($\mathbf{Z}^{(k)} = \mathbf{H}^{(k-1)}\mathbf{W}^{(k)} + \mathbf{b}^{(k)}, \mathbf{H}^{(k)} = \phi(\mathbf{Z}^{(k)})$), chaque couche $k = K-1, \ldots, 1$ exécute exactement le même module en deux étapes :

<!--en:7bf4dd3f-->
### Un exemple détaillé

<!--en:b248a355-->
Déroulons l':eqref:`eq_backprop-mlp` à la main sur un minuscule réseau ($n = 1, d = h = 2, q = 1$, activation ReLU, biais nuls, $\lambda = 0$ et perte quadratique $L = \frac{1}{2}(o - y)^2$) :

<!--en:46a61340-->
Lors de la passe avant (:numref:`fig_mdl-mlp-backprop-graph`), $\mathbf{Z} = \mathbf{X}\mathbf{W}^{(1)} = \begin{bmatrix} -1 & 2 \end{bmatrix}$, $\mathbf{H} = \mathrm{ReLU}(\mathbf{Z}) = \begin{bmatrix} 0 & 2 \end{bmatrix}$ (l'unité 1 est inactive), $o = \mathbf{H}\mathbf{W}^{(2)} = -2$ et $L = \frac{1}{2}(-2)^2 = 2$. Lors de la passe arrière, $\partial L / \partial o = o - y = -2$, et

<!--en:e83fafed-->
Remarquez que toute la première colonne de $\partial L / \partial \mathbf{W}^{(1)}$ est nulle : comme $z_1 = -1 < 0$, $\phi'(z_1) = 0$ empêche le gradient amont $\partial L / \partial h_1 = -4$ d'atteindre le moindre poids alimentant l'unité 1.

<!--en:2fd42c2f-->
![Valeurs de la passe avant (en noir) et gradients de la passe arrière (en rouge) pour l'exemple détaillé de l':eqref:`eq_backprop-example`. Comme $z_1 = -1 < 0$, la porte ReLU annule $\partial L / \partial z_1$ ainsi que la première colonne de $\partial L / \partial \mathbf{W}^{(1)}$.](../img/mdl-mlp-backprop-graph.svg)

<!--en:4f5d3d74-->
### Vérification de la passe arrière sur un mini-lot

<!--en:70adbda6-->
Implémentons l':eqref:`eq_backprop-mlp` dans `mlp_backward` et vérifions-la en virgule flottante 64 bits par rapport à la différenciation automatique de chaque framework sur un mini-lot aléatoire de taille $256 \times 784$ ($h = 256, q = 10, \lambda = 10^{-3}$) :

<!--en:118d7b60-->
Générons un mini-lot aléatoire de 256 exemples ayant exactement les dimensions et l'initialisation de la :numref:`sec_mlp-implementation` avec $\lambda = 10^{-3}$, puis comparons `mlp_backward` à la différenciation automatique intégrée de chaque framework. Conformément aux bonnes pratiques de vérification de gradients, nous travaillons en virgule flottante 64 bits (dont le plancher d'arrondi vers ~$10^{-16}$ détecte nettement le moindre bogue algébrique) et rapportons l'écart relatif maximal par tenseur de paramètres.

<!--en:b1140cd7-->
Chaque gradient de paramètre coïncide avec la différenciation automatique à moins de $10^{-15}$ d'erreur relative près, soit quelques unités de l'epsilon machine en double précision $2.2 \times 10^{-16}$.

<!--en:08580c55-->
## Mémoire et calcul

<!--en:7fa4ab64-->
### Activations stockées face à la mémoire des paramètres

<!--en:9269bfbf-->
Au vu de l':eqref:`eq_backprop-mlp`, le calcul de $\partial J / \partial \mathbf{W}^{(2)}$ et de $\partial J / \partial \mathbf{W}^{(1)}$ lors de la passe arrière impose à la passe avant de conserver $\mathbf{X}$, $\mathbf{H}$ (qui, pour ReLU, encode également le masque $\mathbf{Z} > 0$) et $\hat{\mathbf{Y}}$. Sur notre MLP Fashion-MNIST ($d = 784, h = 256, q = 10$) avec une taille de mini-lot $n = 256$, ces tenseurs mis en cache occupent

<!--en:266b7ecd-->
ce qui dépasse déjà les $203{,}530$ paramètres ($\approx 0.8\textrm{ MB}$). Dans un réseau à $K$ couches, la mémoire des activations croît linéairement à la fois avec la taille du lot $n$ et avec la profondeur $K$, tandis que l'inférence peut libérer les activations de chaque couche sitôt la couche suivante calculée.

<!--en:bb419b69-->
### Coût arithmétique

<!--en:45c6d9f1-->
Lors de la passe avant, chaque exemple effectue $d h + h q = 784 \times 256 + 256 \times 10 = 203{,}264$ multiplications-additions. Lors de la passe arrière, chaque produit matriciel intérieur $\mathbf{H}^{(k-1)}\mathbf{W}^{(k)}$ engendre *deux* produits matriciels arrière de même taille ($\mathbf{H}^{(k-1)\top}\mathbf{G}$ pour les poids et $\mathbf{G}\mathbf{W}^{(k)\top}$ pour les activations situées au-dessous), tandis que la première couche n'a besoin que de $\mathbf{X}^\top\mathbf{G}_Z$ (puisque $\partial J / \partial \mathbf{X}$ est inutile). Pour notre MLP à deux couches, la passe arrière demande donc $d h + 2 h q = 205{,}824$ multiplications-additions, soit sensiblement autant que la passe avant : la première couche concentre la quasi-totalité du calcul et ne requiert qu'un seul produit arrière. Dans un réseau profond, presque chaque couche est intérieure, de sorte que la passe arrière coûte $\sim 2\times$ la passe avant et qu'un pas d'entraînement complet coûte environ $3\times$ l'inférence avant. Quoi qu'il en soit, l'ensemble des $203{,}530$ dérivées ne coûte qu'une ou deux passes avant supplémentaires, alors qu'une différence finie unilatérale dépense une passe avant supplémentaire pour un *unique* paramètre scalaire.

<!--en:30ac03ff-->
## Résumé

<!--en:c3f7335d-->
La rétropropagation à travers un perceptron multicouche se ramène à trois règles matricielles locales appliquées dans l'ordre topologique inverse : $\partial J / \partial \mathbf{W} = \mathbf{X}^\top\mathbf{G}$ et $\partial J / \partial \mathbf{X} = \mathbf{G}\mathbf{W}^\top$ pour les produits matriciels $\mathbf{A} = \mathbf{X}\mathbf{W}$, la sommation par lignes $\mathbf{G}^\top\mathbf{1}$ pour les biais diffusés et la modulation élément par élément $\mathbf{G} \odot \phi'(\mathbf{Z})$ pour les activations, en additionnant les gradients entrants chaque fois qu'un paramètre alimente à la fois la perte sur les données et la décroissance des poids. Comme $\mathbf{X}^\top\mathbf{G}$ dépend des entrées avant de chaque couche, l'entraînement doit mettre en cache les activations intermédiaires tout au long du balayage avant, ce qui requiert une mémoire en $O(nKh)$ croissant linéairement avec la taille du lot et la profondeur. En contrepartie, un unique balayage arrière calcule tous les gradients des paramètres en au plus environ deux fois les FLOP d'une passe avant.

<!--en:2294243a-->
## Exercices

<!--en:449eeca1-->
1. **Jacobienne d'une couche.** Le gradient du scalaire $J$ par rapport à $\mathbf{W}^{(2)} \in \mathbb{R}^{h \times q}$ a la même forme que $\mathbf{W}^{(2)}$. La dérivée de la matrice $\mathbf{O} = \mathbf{H}\mathbf{W}^{(2)} \in \mathbb{R}^{n \times q}$ par rapport à $\mathbf{W}^{(2)}$ est un objet plus vaste, comportant un élément $\partial o_{ij} / \partial w_{rt}$ pour chaque combinaison des quatre indices.
    1. Combien d'éléments possède $\partial \mathbf{O} / \partial \mathbf{W}^{(2)}$, et combien d'entre eux peuvent être non nuls ?
    1. Évaluez la règle de la chaîne $\partial J / \partial w_{rt} = \sum_{i, j} (\partial J / \partial o_{ij})(\partial o_{ij} / \partial w_{rt})$ afin de retrouver $\mathbf{H}^\top \partial J / \partial \mathbf{O}$.
    1. Quelle quantité de mémoire $\partial \mathbf{O} / \partial \mathbf{W}^{(2)}$ occuperait-elle en virgule flottante 32 bits pour le MLP de la :numref:`sec_mlp-implementation` avec $n = 256$ ? Expliquez pourquoi la rétropropagation ne la forme jamais.

<!--en:808a22a0-->
1. **Mémoire d'un réseau plus profond.** Considérez un MLP ayant $d$ entrées, $q$ sorties et $K$ couches, dont les $K - 1$ couches cachées sont des couches ReLU de largeur $h$, entraîné sur des mini-lots de $n$ exemples.
    1. À l'aide de l'étape à $K$ couches décrite dans le texte, énumérez les valeurs lues par la passe arrière et comptez-les. Comptez les paramètres.
    1. Lors de la prédiction, chaque valeur peut être libérée dès que la couche suivante l'a utilisée. Comptez le nombre maximal de valeurs que la prédiction conserve à un instant donné.
    1. Pour $d = 784$, $h = 256$ et $q = 10$, déterminez la plus petite taille de mini-lot à partir de laquelle les valeurs stockées deviennent plus nombreuses que les paramètres, pour $K = 2$ et pour $K = 11$.

<!--en:1db58f6f-->
1. [code] **Vérification des gradients.** Avant la différenciation automatique, on vérifiait une passe arrière écrite à la main par rapport à des différences finies.
    1. Choisissez un élément $w$ de $\mathbf{W}^{(1)}$ et comparez son gradient issu de `mlp_backward` à la différence centrée $\bigl(J(w + \epsilon) - J(w - \epsilon)\bigr) / (2\epsilon)$ pour $\epsilon = 10^{-1}, 10^{-2}, \ldots, 10^{-7}$, une fois en virgule flottante 32 bits et une fois en 64 bits. Tracez l'erreur relative en fonction de $\epsilon$ sur des axes logarithmiques.
    1. Expliquez l'allure des courbes. Quelle erreur diminue avec $\epsilon$, laquelle augmente, et où s'équilibrent-elles dans chaque précision ?
    1. La vérification peut échouer alors même que le gradient est exact lorsqu'une pré-activation se situe à moins de $\epsilon$ de zéro. Expliquez pourquoi et comment l'éviter.

<!--en:5fc8b664-->
1. **Mode direct.** La rétropropagation initialise $\partial J / \partial J = 1$ à la sortie et parcourt le graphe à rebours. La différenciation en mode direct initialise au contraire $\partial w / \partial w = 1$ en un paramètre scalaire choisi $w$ et parcourt le graphe vers l'avant : chaque nœud calcule la dérivée de sa valeur par rapport à $w$ à partir des dérivées de ses entrées.
    1. Utilisez le mode direct pour recalculer $\partial L / \partial \mathbf{W}^{(1)}$ pour le réseau de l':eqref:`eq_backprop-example`, à raison d'un balayage par élément de $\mathbf{W}^{(1)}$.
    1. De combien de balayages chaque mode a-t-il besoin pour obtenir les six gradients des poids de ce réseau ? Quels produits le mode direct recalcule-t-il à chaque balayage alors que le mode inverse ne les calcule qu'une seule fois ?

    *Adapté de Simon Prince, [Understanding Deep Learning](https://udlbook.github.io/udlbook/), exercice 7.12 et exercice 7.13.*

<!--en:346234ed-->
1. [extended] **Moteur de différenciation automatique.** ● Construisez un moteur miniature de différenciation automatique et utilisez-le pour recalculer les gradients du réseau de l':eqref:`eq_backprop-example`.
    1. Écrivez une classe scalaire `Value` qui enregistre, pour chaque résultat, ses entrées ainsi que l'opération qui l'a produit (le graphe de calcul), en prenant en charge `+`, `*` et `relu`. (*Indication :* implémentez `__add__` et `__mul__` de sorte que chacune renvoie un nouvel objet `Value` conservant des références vers ses parents et une petite fonction qui propage le gradient d'un pas.)
    1. Implémentez `backward()` : triez le graphe dans l'ordre topologique, initialisez le gradient de la sortie à $1$ et parcourez les nœuds en sens inverse en laissant chaque nœud transmettre son gradient à ses parents. Veillez à ce que les gradients *s'accumulent* (`+=`, et non `=`) lorsqu'une valeur est utilisée plus d'une fois.
    1. Recalculez le graphe de la :numref:`fig_mdl-mlp-backprop-small` ainsi que l'exemple détaillé de l':eqref:`eq_backprop-example` à l'aide de votre moteur (déroulez les produits matriciels en opérations scalaires), puis comparez les gradients à ceux établis dans cette section.
    1. Considérez la chaîne dans laquelle une entrée scalaire $x$ produit $v_i = f_i(x)$ pour $i = 1, 2, 3$, la valeur intermédiaire $m = v_1 + v_2 + v_3$, les valeurs $p_j = g_j(m)$ pour $j = 1, 2, 3$ et la perte $L = p_1 + p_2 + p_3$. Posez $\alpha_i = f_i'(x)$ et $\beta_j = g_j'(m)$. La règle de la chaîne vue comme somme sur les chemins énumère $3 \times 3 = 9$ chemins reliant $x$ à $L$, chacun apportant le produit $\alpha_i \beta_j$. Montrez que votre moteur calcule au contraire $(\alpha_1 + \alpha_2 + \alpha_3)(\beta_1 + \beta_2 + \beta_3)$ en accumulant une seule fois le gradient en $m$, et expliquez pourquoi cette mutualisation maintient le coût de la rétropropagation abordable dans les réseaux profonds.

    *Adapté d'Andrej Karpathy, [micrograd](https://github.com/karpathy/micrograd), `micrograd/engine.py`.*
   :exlabel:`ex_backprop-autograd-engine`

<!--en:d24f2249-->
[Discussions](https://d2l.discourse.group/t/102)

<!--en:cefa09b6-->
Rétropropagation et graphes de calcul dans les MLP<br>**graphes orientés acycliques en mode inverse · règles matricielles locales · passe arrière d'un MLP en 5 lignes · mémoire des activations et coût en FLOP**

<!--en:ffe91e05-->
::: {.slide title="Pourquoi une seule passe arrière calcule les 203 530 gradients"}

<!--en:00b9344a-->
[Ouvrir la boîte noire]{.kicker}

<!--en:150ba285-->
- **Différences finies contre mode inverse :** perturber chaque poids scalaire $w \pm \epsilon$ exigerait $203{,}530$ passes avant par pas ; la différenciation en mode inverse calcule *tous* les gradients des paramètres en **au plus $\sim 2\times$ les FLOP d'une passe avant**.

<!--en:7dad2e69-->
- **Partage des erreurs intermédiaires des couches :** la rétropropagation calcule la sensibilité amont $\partial J / \partial \mathbf{Z}^{(k)}$ de chaque couche *une seule fois* de haut en bas et en déduit $\partial J / \partial \mathbf{W}^{(k)}$ par un unique produit matriciel.

<!--en:dae56e1b-->
- **Le prix mémoire de l'entraînement :** former $\mathbf{H}^{(k-1)\top}\mathbf{G}_{\mathbf{Z}^{(k)}}$ impose de mettre en cache l'activation avant de chaque couche cachée dans $O(nKh)$ de mémoire vive GPU.

<!--en:80281870-->
::: {.slide title="Un graphe de calcul à trois nœuds : passes avant et arrière"}

<!--en:c166b87e-->
[Graphes de calcul · Anatomie scalaire]{.kicker}

<!--en:f8e88bd0-->
Pour observer la différenciation en mode inverse sous sa forme la plus simple, dérouler $e = (a + b)\,c$ en $a = 2, b = 1, c = -3$ :

<!--en:1c1dfb36-->
- **Passe avant (de gauche à droite) :** évalue et met en cache les valeurs intermédiaires : $u = a + b = 3$, puis $e = u\,c = -9$.

<!--en:7d09f9a6-->
- **Passe arrière (de droite à gauche) :** initialise $\partial e / \partial e = 1$ et applique une dérivée locale par nœud dans l'ordre topologique inverse :
  - **Nœud produit ($e = u\,c$) :** échange et multiplie par l'*autre* entrée mise en cache : $\partial e / \partial u = c = -3$ et $\partial e / \partial c = u = 3$.
  - **Nœud somme ($u = a + b$) :** achemine son gradient entrant tel quel vers les deux branches : $\partial e / \partial a = \partial e / \partial b = -3$.

<!--en:31d7c373-->
::: {.slide title="Graphe de calcul d'un MLP régularisé"}

<!--en:c632b454-->
[Graphes de calcul · Graphe matriciel]{.kicker}

<!--en:eadc9beb-->
Pour un mini-lot $\mathbf{X} \in \mathbb{R}^{n \times d}$, le MLP à une couche cachée muni de la décroissance des poids $\ell_2$ $s = \frac{\lambda}{2}(\|\mathbf{W}^{(1)}\|_{\textrm{F}}^2 + \|\mathbf{W}^{(2)}\|_{\textrm{F}}^2)$ forme un graphe orienté acyclique :

<!--en:5a589966-->
- **Chaîne de la passe avant :** $\mathbf{Z} = \mathbf{X}\mathbf{W}^{(1)} + \mathbf{b}^{(1)}$ $\to$ $\mathbf{H} = \phi(\mathbf{Z})$ $\to$ $\mathbf{O} = \mathbf{H}\mathbf{W}^{(2)} + \mathbf{b}^{(2)}$ :
  $$J = L(\mathbf{O}, \mathbf{Y}) + s$$

<!--en:885d08d9-->
- **Nœuds de paramètres ramifiés (grisés) :** chaque matrice de poids $\mathbf{W}^{(k)}$ alimente *deux* enfants : sa couche affine et la pénalité de Frobenius $s$.

<!--en:a7ab9a20-->
- **Règle de la chaîne multivariée aux embranchements :** chaque fois qu'un nœud alimente plusieurs chemins aval, son gradient arrière est la **somme** (`+=`) des gradients revenant le long de toutes les arêtes sortantes.

<!--en:fb6750af-->
::: {.slide title="Règle locale 1 : multiplication matricielle A = XW"}

<!--en:304ee12b-->
[Calcul matriciel local]{.kicker}

<!--en:0c4a8f41-->
- **Développement par coordonnées :** l'élément $w_{rj}$ influe sur chaque exemple $i$ de la colonne $j$ ($\sum_i x_{ir} g_{ij}$), tandis que l'élément $x_{ir}$ influe sur chaque unité de sortie $j$ de la ligne $i$ ($\sum_j g_{ij} w_{rj}$).

<!--en:8f36b97e-->
- **Vérification par les dimensions :** $\mathbf{X}^\top\mathbf{G}$ est l'*unique* façon de multiplier $(n \times d)$ et $(n \times h)$ pour obtenir $(d \times h)$, ce qui exige l'entrée avant $\mathbf{X}$ mise en cache.

<!--en:00b8514b-->
::: {.slide title="Règles locales 2 et 3 : biais diffusés et activations"}

<!--en:304ee12b-2-->
[Calcul matriciel local]{.kicker}

<!--en:e634be2f-->
- **Biais diffusé ($\mathbf{Z} = \mathbf{A} + \mathbf{b}$) :** copie $\mathbf{G}$ sans modification vers $\mathbf{A}$ et somme le long de l'axe du lot (`G.sum(axis=0)`).

<!--en:93d29a19-->
- **Activation élément par élément ($\mathbf{H} = \phi(\mathbf{Z})$) :** module le gradient amont élément par élément (produit de Hadamard $\odot$) par la pente locale $\phi'(z_{ij})$.

<!--en:b68ad3e4-->
::: {.slide title="La passe arrière complète en cinq lignes d'un MLP"}

<!--en:f7d3012f-->
[Assemblage du balayage arrière]{.kicker}

<!--en:f545a8c8-->
- **Attribution descendante du crédit :** initialise $\mathbf{G}_{\mathbf{O}} = \frac{1}{n}(\hat{\mathbf{Y}} - \mathbf{Y})$ aux logits du softmax et lit directement $\nabla\mathbf{W}^{(2)} = \mathbf{H}^\top\mathbf{G}_{\mathbf{O}} + \lambda\mathbf{W}^{(2)}$.

<!--en:08e384b5-->
- **Routage de l'erreur cachée :** projette $\mathbf{G}_{\mathbf{O}}\mathbf{W}^{(2)\top}$ vers les unités cachées, module par $\odot\,\phi'(\mathbf{Z})$ et forme $\nabla\mathbf{W}^{(1)} = \mathbf{X}^\top\mathbf{G}_{\mathbf{Z}} + \lambda\mathbf{W}^{(1)}$.

<!--en:21e3f219-->
::: {.slide title="Généraliser à K couches : la récurrence arrière"}

<!--en:66910ece-->
[Récurrence des MLP profonds]{.kicker}

<!--en:ae9382f3-->
- **Module de couche en deux étapes :** chaque couche cachée $k = K - 1, \ldots, 1$ projette les erreurs amont à travers $\mathbf{W}^{(k+1)\top}$, les module par $\odot\,\phi'(\mathbf{Z}^{(k)})$ et calcule $\mathbf{H}^{(k-1)\top}\mathbf{G}_{\mathbf{Z}^{(k)}}$.

<!--en:2140e1df-->
- **Chaîne de produits en profondeur :** la multiplication répétée par $\mathbf{W}^{(k)\top}$ et $\phi'(\mathbf{Z}^{(k)})$ explique pourquoi les gradients s'évanouissent ou explosent dans les réseaux profonds.

<!--en:0fe6ad9f-->
::: {.slide title="Exemple numérique détaillé : passes avant et arrière à la main"}

<!--en:0a27393b-->
[Exemple détaillé · Calcul numérique]{.kicker}

<!--en:f5c368f1-->
- **Configuration (ReLU $2 \to 2 \to 1$) :** $\mathbf{X} = [1, 2]$, $\mathbf{W}^{(1)} = \begin{bmatrix} 1 & 0 \\ -1 & 1 \end{bmatrix}$, $\mathbf{W}^{(2)} = [2, -1]^\top$, $y = 0$, $L = \frac{1}{2}(o - y)^2$.

<!--en:de1aec6c-->
- **Passe avant :** $\mathbf{Z} = [-1, 2] \to \mathbf{H} = [0, 2] \to o = -2 \to L = 2$.

<!--en:ad645a55-->
- **Passe arrière :** $\partial L/\partial o = -2 \implies \nabla\mathbf{H} = [-4, 2] \implies \nabla\mathbf{Z} = [-4, 2] \odot [0, 1] = [0, 2]$, annulant la colonne 1 de $\nabla\mathbf{W}^{(1)}$.

<!--en:a3be2b57-->
::: {.slide title="Visualiser la porte ReLU morte dans le graphe arrière"}

<!--en:b9fee103-->
[Exemple détaillé · Graphe]{.kicker}

<!--en:d8c8e724-->
L'examen des valeurs avant (en noir) et des dérivées en mode inverse (en rouge) sur le graphe de calcul explique mécaniquement comment une **unité ReLU morte** fige l'apprentissage :

<!--en:b0688692-->
- **Colonne entrante annulée :** bien que l'unité 1 présente une forte sensibilité amont $\partial L / \partial h_1 = -4$, sa pré-activation négative $z_1 = -1 < 0$ fixe la pente ReLU à $\phi'(z_1) = 0$.

<!--en:63815ea4-->
- **Blocage permanent en cas d'inactivité sur tout le jeu de données :** le masquage $\partial L / \partial z_1 = 0$ annule toute la première colonne de $\partial L / \partial \mathbf{W}^{(1)}$ ($\begin{bmatrix} 0 & 0 \end{bmatrix}^\top$), si bien que la colonne 1 de $\mathbf{W}^{(1)}$ n'est jamais mise à jour.

<!--en:550d1a10-->
::: {.slide title="Implémenter la passe arrière en cinq lignes de code"}

<!--en:871c4e3e-->
[Vérifier la rétropropagation face à autograd]{.kicker}

<!--en:7cd802aa-->
Traduction directe des cinq équations matricielles dans `mlp_backward(X, Y, W1, b1, W2, b2, lambd)` :

<!--en:ade79fab-->
Pour ReLU, stocker $\mathbf{H}$ (ou $\mathbf{Z}$) suffit à évaluer le masque binaire `(Z > 0)` à la ligne `G_Z = (G_O @ W2.T) * (Z > 0)`.

<!--en:5d96c8cb-->
::: {.slide title="Vérification des gradients en float64 : accord à 10⁻¹⁵ avec autograd"}

<!--en:871c4e3e-2-->
[Vérifier la rétropropagation face à autograd]{.kicker}

<!--en:25b33e0d-->
Exécuter `mlp_backward` et le module `autograd` du framework en virgule flottante 64 bits (`float64`, epsilon machine $\approx 2.2 \times 10^{-16}$) sur un mini-lot aléatoire $256 \times 784$ vérifie le calcul analytique à moins de $10^{-15}$ d'erreur relative près :

<!--en:14347382-->
::: {.slide title="Pourquoi l'entraînement consomme plus de mémoire que l'inférence"}

<!--en:24f0683f-->
[Coût système · Mémoire des activations]{.kicker}

<!--en:cb40bdc7-->
- **Inférence ($O(nh)$ de RAM) :** écrase le tampon d'activation de chaque couche dès que la couche suivante a terminé.

<!--en:b197aa82-->
- **Entraînement ($O(nKh)$ de RAM) :** doit mettre en cache $\mathbf{X}$ ($0.80\textrm{ MB}$), $\mathbf{H}$ ($0.26\textrm{ MB}$) et $\hat{\mathbf{Y}}$ ($0.01\textrm{ MB}$) jusqu'à ce que la passe arrière forme $\mathbf{H}^{(k-1)\top}\mathbf{G}_{\mathbf{Z}^{(k)}}$.

<!--en:27d97f97-->
- **Échelle en fonction du lot :** même pour un MLP à 1 couche cachée avec $n = 256$, les activations mises en cache ($1.08\textrm{ MB}$) dépassent les paramètres du modèle ($0.81\textrm{ MB}$).

<!--en:c5d73f20-->
::: {.slide title="Coût arithmétique : pourquoi la passe arrière coûte ~2× la passe avant"}

<!--en:1848d3ca-->
[Coût système · FLOP]{.kicker}

<!--en:58a4b519-->
- **Passe avant ($203{,}264$ multiplications-additions par image) :** calcule un produit matriciel par couche ($\mathbf{X}\mathbf{W}^{(1)}$ et $\mathbf{H}\mathbf{W}^{(2)}$).

<!--en:92762c7a-->
- **Passe arrière ($205{,}824$ multiplications-additions par image) :** chaque multiplication matricielle intérieure avant $\mathbf{H}^{(k-1)}\mathbf{W}^{(k)}$ engendre **deux** multiplications matricielles arrière ayant exactement le même nombre de FLOP ($\mathbf{H}^{(k-1)\top}\mathbf{G}$ et $\mathbf{G}\mathbf{W}^{(k)\top}$).

<!--en:799c3afa-->
- **Règle empirique du facteur 3× :** dans ce MLP à 2 couches, la passe arrière équivaut environ à la passe avant (la première couche omet $\partial J/\partial \mathbf{X}$) ; dans les empilements profonds, presque chaque couche est intérieure, de sorte que la passe arrière coûte $\approx 2\times$ les FLOP de la passe avant et qu'un pas d'entraînement complet coûte $\approx 3\times$ les FLOP de l'inférence.

<!--en:043907fd-->
::: {.slide title="Mode inverse face au mode direct et aux différences finies"}

<!--en:9420b48e-->
[Coût système · Comparaison algorithmique]{.kicker}

<!--en:54396114-->
Pourquoi l'apprentissage profond s'appuie-t-il sur la rétropropagation en mode inverse plutôt que sur la différenciation en mode direct ou les différences finies numériques pour une perte scalaire $J: \mathbb{R}^P \to \mathbb{R}$ ($P = 203{,}530$) ?

<!--en:01373feb-->
| Méthode de différenciation | Ce que calcule un balayage | Balayages requis pour $\nabla J \in \mathbb{R}^P$ | Mémoire des activations | FLOP totaux par pas ($P = 203{,}530$) |

<!--en:e3dcea2a-->
| **Différences finies** $\frac{J(w+\epsilon)-J(w-\epsilon)}{2\epsilon}$ | $1$ dérivée directionnelle scalaire | $P$ (ou $2P$ centrées) | $O(nh)$ (sans cache) | $\sim 203{,}530 \times$ passe avant ($\sim 4 \times 10^{10}$) |

<!--en:c19f1d9c-->
| **Mode direct** (graine $\dot{w}_i = 1$) | Tangentes $\partial (\cdot) / \partial w_i$ pour 1 poids | $P$ balayages avant | $O(nh)$ (sans cache) | $\sim 203{,}530 \times$ passe avant |

<!--en:ef868ba6-->
| **Mode inverse (rétroprop.)** (graine $\bar{J} = 1$) | Adjoints $\partial J / \partial (\cdot)$ pour **tous** les poids | **$1$ balayage arrière** | **$O(nKh)$ en cache** | **$\sim 3 \times$ passe avant ($\sim 6 \times 10^5$)** |

<!--en:f75f89af-->
Le mode inverse ne demande que $O(1)$ balayage pour une sortie scalaire à nombreuses entrées ($P \gg 1$), tandis que le mode direct n'est préférable que lorsque les sorties sont bien plus nombreuses que les entrées ($q \gg P$).

<!--en:b73cda75-->
::: {.slide title="Vérification des acquis : dimensions, mémoire et jacobiennes"}

<!--en:ffcb46a8-->
[Vérification]{.kicker}

<!--en:4281f3c3-->
Vérifier la maîtrise des mécanismes de rétropropagation et des lois d'échelle système :

<!--en:3b454001-->
1. **Somme de produits dyadiques :** dans le MLP Fashion-MNIST avec la taille du lot $n = 256$, $\mathbf{X}^\top\mathbf{G}_{\mathbf{Z}}$ est de forme $(784, 256) \times (256, 256) = (784, 256)$. Écrite comme une somme sur les exemples $i = 1, \ldots, 256$, quelle matrice de rang 1 chaque exemple apporte-t-il ?

<!--en:16d46932-->
2. **Mémoire des activations à 10 couches :** si l'on approfondit le MLP à $10$ couches cachées de largeur $256$ ($n = 256$), combien de mégaoctets d'activations `float32` l'entraînement doit-il mettre en cache par mini-lot par rapport à la mémoire des paramètres ?

<!--en:e6a84cac-->
3. **Pourquoi ne pas former la jacobienne complète ?** Quelle quantité de mémoire `float32` le tenseur 4D complet $\partial \mathbf{O} / \partial \mathbf{W}^{(2)}$ de forme $(n, q, h, q) = (256, 10, 256, 10)$ occuperait-il s'il était matérialisé explicitement ?

<!--en:557b98b6-->
**Réponses :**

<!--en:53e1aa1d-->
1. **Somme de produits dyadiques :** $\mathbf{X}^\top\mathbf{G}_{\mathbf{Z}} = \sum_{i=1}^{256} \mathbf{x}_i \mathbf{g}_{\mathbf{z}, i}^\top$, où $\mathbf{x}_i \in \mathbb{R}^{784}$ est l'entrée de l'exemple $i$ et $\mathbf{g}_{\mathbf{z}, i} \in \mathbb{R}^{256}$ le gradient par rapport à sa pré-activation.

<!--en:f3de1c92-->
2. **Mémoire à profondeur 10 :** $\mathbf{X}$ ($200{,}704$) + $10 \times \mathbf{H}^{(k)}$ ($10 \times 65{,}536$) + $\hat{\mathbf{Y}}$ ($2{,}560$) $= 858{,}624$ flottants $\approx 3.43\textrm{ MB}$ (dépassant les $795{,}658$ paramètres $\approx 3.18\textrm{ MB}$).

<!--en:d32644ad-->
3. **Explosion de la jacobienne complète :** $256 \times 10 \times 256 \times 10 \times 4\textrm{ B} \approx 26.2\textrm{ MB}$ rien que pour la petite couche de sortie. Les produits vecteur-jacobienne contractent directement $\mathbf{H}^\top\mathbf{G}_{\mathbf{O}}$ en $256 \times 10$ ($10\textrm{ KB}$).

<!--en:d95790c1-->
::: {.slide title="Résumé : la rétropropagation dans les perceptrons multicouches"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:5df37c66-->
| Opération avant | Tenseurs mis en cache | Gradient arrière des paramètres | Gradient arrière de l'entrée | Coût FLOP et mémoire |

<!--en:80ccfd86-->
| **Linéaire $\mathbf{A} = \mathbf{X}\mathbf{W}$** | $\mathbf{X} \in \mathbb{R}^{n \times d}$, $\mathbf{W} \in \mathbb{R}^{d \times h}$ | $\frac{\partial J}{\partial \mathbf{W}} = \mathbf{X}^\top\mathbf{G}$ | $\frac{\partial J}{\partial \mathbf{X}} = \mathbf{G}\mathbf{W}^\top$ | $2 \times n d h$ multiplications-additions arrière |

<!--en:04c254f1-->
| **Biais diffusé $\mathbf{Z} = \mathbf{A} + \mathbf{b}$** | Aucun | $\frac{\partial J}{\partial \mathbf{b}} = \mathbf{G}^\top\mathbf{1}_n$ (somme des lignes) | $\frac{\partial J}{\partial \mathbf{A}} = \mathbf{G}$ | Somme en $O(nh)$ ; aucun cache supplémentaire |

<!--en:6abceaea-->
| **Activation $\mathbf{H} = \phi(\mathbf{Z})$** | $\mathbf{Z}$ (ou $\mathbf{H}$ pour ReLU) | Aucun | $\frac{\partial J}{\partial \mathbf{Z}} = \mathbf{G} \odot \phi'(\mathbf{Z})$ | $O(nh)$ élément par élément ; morte si $\phi' = 0$ |

<!--en:05c831e6-->
| **Décroissance des poids $s = \frac{\lambda}{2}\|\mathbf{W}\|_{\textrm{F}}^2$** | $\mathbf{W}$ | Ajoute $+\lambda\mathbf{W}$ à $\frac{\partial J}{\partial \mathbf{W}}$ | – | L'embranchement du graphe somme les gradients |

<!--en:382af61b-->
| **Balayage complet d'un MLP à $K$ couches** | $\mathbf{X}, \mathbf{H}^{(1 \dots K-1)}, \hat{\mathbf{Y}}$ | Tous les $\mathbf{W}^{(k)}, \mathbf{b}^{(k)}$ en 1 passe arrière | Propage $\mathbf{G}\mathbf{W}^{(k)\top} \odot \phi'$ | $\sim 2\times$ FLOP avant ; $O(nKh)$ de RAM |
