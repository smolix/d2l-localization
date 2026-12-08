<!--en:5a7d784a-->
# Algèbre linéaire

<!--en:a2ee5897-->
Diviser un mini-lot d'images par $255$ remet chaque pixel à l'échelle isolément, tandis qu'un modèle prédictif doit combiner des centaines ou des milliers de caractéristiques d'entrée en une décision. L'*algèbre linéaire* est le langage mathématique de ces combinaisons pondérées : elle nous permet d'exprimer la passe avant d'une couche entière sur un mini-lot en une seule équation compacte et d'en lire à l'avance la forme de sortie ainsi que le coût en virgule flottante.

<!--en:461edbe0-->
Considérons un classifieur linéaire d'images triant des images de vêtements en niveaux de gris de $28 \times 28$ (:numref:`chap_classification`) en $10$ catégories. Aplatir chaque photographie donne $28 \times 28 = 784$ pixels. En empilant un mini-lot de $256$ images aplaties comme lignes d'une matrice de données $\mathbf{X} \in \mathbb{R}^{256 \times 784}$, en disposant les $784$ poids de chacune des $10$ catégories comme colonnes de $\mathbf{W} \in \mathbb{R}^{784 \times 10}$ et en regroupant les $10$ biais de catégorie dans $\mathbf{b} \in \mathbb{R}^{10}$ ($7{,}850$ paramètres au total), les $256 \times 10 = 2{,}560$ scores de catégorie sur l'ensemble du mini-lot sont donnés par

<!--en:81a6ff34-->
où $\mathbf{b}$ est ajouté à chaque ligne par broadcasting (:numref:`fig_la_matmul`).

<!--en:937a7676-->
![Scores d'un classifieur linéaire pour un mini-lot de 256 images et 10 catégories. La ligne $i$ de $\mathbf{X}$ contient l'image $i$, la colonne $j$ de $\mathbf{W}$ contient les poids de la catégorie $j$, et les deux se rencontrent dans le score $o_{ij}$.](../img/linear-algebra-matmul.svg)

<!--en:d4361331-->
Dans cette section, nous progressons jusqu'à $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$ en partant des scalaires, des vecteurs, des matrices et des tenseurs, en passant par les réductions, les produits scalaires et les produits matriciels, pour conclure avec les *normes* et les *valeurs propres* (les conventions de notation sont résumées dans la page :numref:`chap_notation`).

<!--en:2a9f53fc-->
## Scalaires, vecteurs, matrices et tenseurs

<!--en:c7b8c99c-->
Nous avons déjà créé et redimensionné des tableaux d'ordres $0^\textrm{th}$, $1^\textrm{st}$, $2^\textrm{nd}$ et $4^\textrm{th}$ dans la :numref:`sec_ndarray` ; ici, nous associons chaque ordre (`ndim` dans le code) à son nom et à sa notation mathématiques standard.

<!--en:3899e623-->
### Scalaires

<!--en:3968eed2-->
Les nombres isolés sont appelés *scalaires* et notés par des lettres minuscules ordinaires en italique ($x, y, z$). Écrire $x \in \mathbb{R}$ indique que $x$ est un nombre réel. Dans le code, un scalaire est un tenseur d'ordre $0^\textrm{th}$ de forme vide `()` :

<!--en:c5566523-->
### Vecteurs

<!--en:051856e6-->
Un *vecteur* est un tableau 1D de longueur fixe composé de scalaires (ses *éléments* ou *composantes*), noté par des lettres minuscules en gras ($\mathbf{x}, \mathbf{y}, \mathbf{w}$). Nous écrivons $\mathbf{x} \in \mathbb{R}^n$ pour un vecteur réel de dimension $n$, traité par défaut comme un *vecteur colonne* :

<!--en:51083aca-->
ou écrit en ligne sous la forme $\mathbf{x} = (x_1, \ldots, x_n)$. Dans le code, un vecteur est un tenseur d'ordre $1^\textrm{st}$ :

<!--en:ccce12fe-->
Tandis que la notation mathématique utilise une indexation commençant à 1 ($x_1, \ldots, x_n$), Python utilise une indexation commençant à 0, de sorte que la troisième composante $x_3$ est accessible via `x[2]` :

<!--en:4a1cb6f9-->
La *dimension* $n$ d'un vecteur (son nombre de composantes) est renvoyée par la fonction intégrée `len(x)` de Python ou comme unique entrée de sa forme en 1-uplet `x.shape` :

<!--en:4d0ee512-->
Pour éviter toute confusion lorsque le terme « dimension » est employé de façon informelle, nous réservons *ordre* (`ndim`) au nombre d'axes d'un tenseur et *dimension* au nombre de composantes d'un vecteur.

<!--en:ffb9bb37-->
### Matrices

<!--en:12b176ce-->
Les *matrices* sont des tenseurs d'ordre $2^\textrm{nd}$, notés par des lettres majuscules en gras ($\mathbf{A}, \mathbf{X}, \mathbf{W}$). Écrire $\mathbf{A} \in \mathbb{R}^{m \times n}$ indique $m$ lignes et $n$ colonnes (lorsque $m = n$, $\mathbf{A}$ est *carrée*), avec le coefficient $a_{ij}$ à la ligne $i$ et à la colonne $j$ :

<!--en:5c7f3f90-->
Les matrices de données tabulaires et de mini-lots aplatis $\mathbf{X} \in \mathbb{R}^{n \times d}$ stockent un exemple par ligne et une caractéristique par colonne. Ci-dessous, nous construisons une matrice `A` de taille $2 \times 3$ :

<!--en:fd02dfe6-->
Échanger les lignes et les colonnes d'une matrice donne sa *transposée* $\mathbf{A}^\top \in \mathbb{R}^{n \times m}$, avec $[\mathbf{A}^\top]_{ij} = a_{ji}$, accessible dans le code via `.T` :

<!--en:ca183af4-->
Dans TensorFlow, utilisez `tf.transpose(A)`.

<!--en:1907be66-->
Une matrice carrée est *symétrique* si $\mathbf{S} = \mathbf{S}^\top$ ($s_{ij} = s_{ji}$ pour tous $i, j$) :

<!--en:643e0fff-->
### Tenseurs d'ordre supérieur

<!--en:0a1e06b5-->
Les tenseurs comportant trois axes ou plus sont notés par des lettres majuscules sans empattement ($\mathsf{X}, \mathsf{Y}, \mathsf{Z}$). Ci-dessous, nous générons un mini-lot d'images 4D synthétique `images` de forme $(256, 1, 28, 28)$ à valeurs dans $[0, 1]$ et aplatissons chaque image pour former la matrice 2D $\mathbf{X} \in \mathbb{R}^{256 \times 784}$ :

<!--en:0311aff7-->
## Opérations élément par élément et réductions

<!--en:0c83abb3-->
### Opérations élément par élément et produit de Hadamard

<!--en:cff3b51a-->
Le produit élément par élément de deux matrices de même forme $\mathbf{A}, \mathbf{B} \in \mathbb{R}^{m \times n}$ est leur *produit de Hadamard* $\mathbf{A} \odot \mathbf{B}$, de coefficients $[\mathbf{A} \odot \mathbf{B}]_{ij} = a_{ij} b_{ij}$, calculé dans le code avec `*` :

<!--en:73c269a9-->
### Réductions le long d'axes

<!--en:6efc58b8-->
Passer `axis=0` à `.sum()` effectue la somme sur les lignes pour produire un vecteur de sommes par colonne ($\sum_{i=1}^m a_{ij}$), tandis que `axis=1` effectue la somme sur les colonnes pour produire un vecteur de sommes par ligne ($\sum_{j=1}^n a_{ij}$) ; omettre `axis` additionne tous les coefficients (:numref:`fig_la_reduce`) :

<!--en:acbfb0a9-->
![Réductions d'une matrice $2 \times 3$. Sommer sur l'axe 0 laisse une somme par colonne, et sommer sur l'axe 1 laisse une somme par ligne ; l'axe réduit disparaît de la forme. Avec `keepdims=True`, les sommes par ligne conservent la forme $(2, 1)$, de sorte que le broadcasting les étire sur les trois colonnes et que la division `A / sum_A` met chaque ligne à l'échelle pour que sa somme vaille 1.](../img/linear-algebra-reduce-axes.svg)

<!--en:474bb3c2-->
### Conservation de l'axe réduit pour le broadcasting

<!--en:0e6ab631-->
Pour normaliser chaque ligne de `A` (de forme `(2, 3)`) par la somme de ses éléments, `A.sum(axis=1)` (de forme `(2,)`) ne peut pas faire l'objet d'un broadcasting avec `(2, 3)` car les dernières dimensions $2$ et $3$ sont incompatibles. Passer `keepdims=True` conserve l'axe réduit avec une longueur $1$ afin que `sum_A` ait la forme `(2, 1)` :

<!--en:8140f768-->
PyTorch accepte aussi bien `dim`/`keepdim` que les alias NumPy `axis`/`keepdims`.

<!--en:7ffcb41b-->
Les tenseurs TensorFlow n'ont pas de méthode `.sum` ni `.mean` : utilisez plutôt `tf.reduce_sum(A, axis=1)` et `tf.reduce_mean(X, axis=1)`.

<!--en:5519a55b-->
Comme `sum_A` a la forme `(2, 1)`, la division `A / sum_A` étend par broadcasting la somme de chaque ligne sur les trois colonnes, de sorte que la somme de chaque ligne de la matrice $2 \times 3$ obtenue vaut $1$ :

<!--en:0e6774b4-->
Sur notre mini-lot $\mathbf{X}$ de taille $256 \times 784$, soustraire les moyennes des colonnes par pixel (`axis=0`, forme `(784,)`) s'applique directement par broadcasting, tandis que soustraire les moyennes des lignes par image (`axis=1`) exige `keepdims=True` (forme `(256, 1)`) :

<!--en:f4df3712-->
Attention : si $\mathbf{X}$ se trouve être carrée ($784 \times 784$), omettre `keepdims=True` dans `X - X.mean(axis=1)` ne lève aucune erreur et soustrait silencieusement la moyenne de l'image $j$ à la colonne $j$ de chaque image (exercice :exref:`ex_linear-algebra-shape-prediction`).

<!--en:a7d9b6e0-->
## Produits

<!--en:e3d2789e-->
### Produits scalaires

<!--en:7ffcd610-->
Étant donné deux vecteurs $\mathbf{x}, \mathbf{y} \in \mathbb{R}^d$, leur *produit scalaire* (dot product) $\mathbf{x}^\top \mathbf{y}$ (aussi noté $\langle \mathbf{x}, \mathbf{y} \rangle$) additionne les produits des coefficients correspondants :

<!--en:d52c7195-->
Dans le code, nous calculons directement le produit scalaire de deux vecteurs 1D `x` et `y` avec la fonction `dot` du cadre logiciel :

<!--en:c060483d-->
TensorFlow le calcule avec `tf.tensordot(x, y, axes=1)`.

<!--en:0c4b0fe5-->
De façon équivalente, nous pouvons multiplier `x * y` élément par élément et additionner les produits obtenus avec `sum` (ce qui renvoie $\sum_i x_i = 0 + 1 + 2 = 3$ lorsque $\mathbf{y} = \mathbf{1}$) :

<!--en:ca72f865-->
### Produits matrice-vecteur

<!--en:d2aaa11d-->
En partitionnant $\mathbf{A} \in \mathbb{R}^{m \times n}$ selon ses $m$ vecteurs lignes $\mathbf{a}_1^\top, \ldots, \mathbf{a}_m^\top \in \mathbb{R}^n$, le *produit matrice-vecteur* $\mathbf{A}\mathbf{x}$ avec $\mathbf{x} \in \mathbb{R}^n$ est le vecteur de taille $m$ formé des produits scalaires avec chaque ligne (:numref:`fig_la_matvec`) :

<!--en:b9b0d86b-->
![Le produit matrice-vecteur $\mathbf{A}\mathbf{x}$ calcule un produit scalaire par ligne de $\mathbf{A}$, de sorte qu'une matrice $2\times3$ envoie un vecteur de longueur 3 sur un vecteur de longueur 2. La première ligne donne $0 \cdot 0 + 1 \cdot 1 + 2 \cdot 2 = 5$.](../img/linear-algebra-matvec.svg)

<!--en:6932d4c5-->
En Python, l'opérateur infixe `@` calcule aussi bien les produits matrice-vecteur que les produits matrice-matrice :

<!--en:eae97a09-->
Dans TensorFlow, `@` exige des matrices 2D ; les produits matrice-vecteur utilisent donc `tf.linalg.matvec(A, x)` :

<!--en:4376ef49-->
Vu colonne par colonne, $\mathbf{A}\mathbf{x} = \sum_{j=1}^n x_j (\mathbf{A}\mathbf{e}_j)$ est une combinaison linéaire des colonnes de $\mathbf{A}$, où la colonne d'indice $j^\textrm{th}$, $\mathbf{A}\mathbf{e}_j$, est l'image du vecteur de la base canonique d'indice $j^\textrm{th}$, $\mathbf{e}_j$. Dans $\mathbb{R}^2$, une matrice $2 \times 2$ envoie le carré unité engendré par $\mathbf{e}_1, \mathbf{e}_2$ sur le parallélogramme engendré par ses colonnes (:numref:`fig_la_maps`).

<!--en:329f7bbe-->
![Une matrice $2 \times 2$ envoie le carré unité (en tirets) sur le parallélogramme engendré par ses colonnes $\mathbf{A}\mathbf{e}_1$ et $\mathbf{A}\mathbf{e}_2$. De gauche à droite : une rotation de $90^\circ$, une mise à l'échelle d'un facteur 2 le long de $\mathbf{e}_1$ et d'un facteur $1/2$ le long de $\mathbf{e}_2$, puis un cisaillement.](../img/mdl-prelim-linear-maps.svg)

<!--en:0ecd0b86-->
### Produits matrice-matrice

<!--en:9c0abb6f-->
Étant donné $\mathbf{A} \in \mathbb{R}^{m \times k}$ et $\mathbf{B} \in \mathbb{R}^{k \times n}$, leur produit matriciel $\mathbf{C} = \mathbf{A}\mathbf{B} \in \mathbb{R}^{m \times n}$ a pour coefficient $(i, j)$ le produit scalaire de la ligne $i$ de $\mathbf{A}$ avec la colonne $j$ de $\mathbf{B}$ :

<!--en:32fdda9b-->
Nous pouvons maintenant évaluer notre classifieur linéaire à 10 classes $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$ sur le mini-lot `X` de taille $256 \times 784$ et sélectionner la catégorie de score maximal de chaque image via `argmax` le long de l'axe $1$ :

<!--en:38effaa7-->
Multiplier une matrice $m \times k$ par une matrice $k \times n$ calcule $mn$ produits scalaires de longueur $k$, ce qui coûte $\approx 2mkn$ FLOP ($2 \times 256 \times 784 \times 10 \approx 4 \times 10^6$ FLOP pour `X @ W`, ou $2n^3$ FLOP pour seulement $3n^2$ entrées en mémoire pour deux matrices $n \times n$ ; voir le :numref:`chap_performance`). Deux matrices carrées particulières reviennent sans cesse en algèbre linéaire : la *matrice identité* $\mathbf{I} \in \mathbb{R}^{n \times n}$ (des $1$ sur la diagonale principale et des $0$ ailleurs), qui laisse chaque vecteur inchangé ($\mathbf{I}\mathbf{x} = \mathbf{x}$), et l'*inverse* $\mathbf{A}^{-1}$ d'une matrice inversible $\mathbf{A}$, définie par $\mathbf{A}^{-1}\mathbf{A} = \mathbf{A}\mathbf{A}^{-1} = \mathbf{I}$ (:numref:`subsec_mdl-inverses`).

<!--en:7e144df5-->
Les modèles ultérieurs multiplient toute une pile de matrices à la fois, une pour chaque exemple du mini-lot. L'opérateur `@` l'effectue sans boucle : sur des tenseurs de plus de deux axes, il multiplie selon les deux derniers axes et applique le broadcasting sur les premiers (:numref:`subsec_broadcasting`). Là où `@` ne suffit pas, `einsum` nous permet d'écrire la somme de l':eqref:`eq_matmul` indice par indice. La chaîne `'bil,lj->bij'` nomme les axes de chaque facteur et du résultat, et tout indice absent du résultat, ici `l`, fait l'objet d'une sommation. Nous empilons trois multiples de `A` et les multiplions tous par `B` :

<!--en:de5eb4a1-->
Le résultat contient trois produits de taille $2 \times 4$, un par matrice de la pile, et `einsum` coïncide avec `@` pour chaque coefficient.

<!--en:5c071cc4-->
## Normes

<!--en:9cdebe33-->
Les *normes* mesurent l'amplitude d'un vecteur ou d'une matrice, servant en apprentissage automatique à la fois de *fonctions de perte* (pour mesurer l'erreur de prédiction $\hat{\mathbf{y}} - \mathbf{y}$) et de *pénalités de régularisation* (pour contraindre l'amplitude des poids).

<!--en:5343bea0-->
### Longueur euclidienne et angle

<!--en:b17eba08-->
La *norme $\ell_2$* (ou *norme euclidienne*) de $\mathbf{x} \in \mathbb{R}^n$ vaut

<!--en:fc956649-->
souvent abrégée en $\|\mathbf{x}\|$. Pour deux vecteurs du plan $\mathbf{x}, \mathbf{y}$ formant un angle $\theta$, égaler la loi des cosinus $\|\mathbf{x} - \mathbf{y}\|^2 = \|\mathbf{x}\|^2 + \|\mathbf{y}\|^2 - 2\|\mathbf{x}\|\|\mathbf{y}\|\cos\theta$ au développement bilinéaire $(\mathbf{x} - \mathbf{y})^\top(\mathbf{x} - \mathbf{y}) = \|\mathbf{x}\|^2 - 2\mathbf{x}^\top\mathbf{y} + \|\mathbf{y}\|^2$ donne (:numref:`fig_la_dot`)

<!--en:9894b2b0-->
En dimension quelconque $d$, nous lisons l':eqref:`eq_dot_cos` à rebours pour définir la *similarité cosinus* entre vecteurs non nuls :

<!--en:a0f8c0a5-->
qui ne dépend que de la direction et varie de $+1$ (alignés) à $-1$ (opposés) en passant par $0$ (orthogonaux) (:numref:`fig_la_cosine`).

<!--en:86550ed3-->
![Le produit scalaire $\mathbf{x}^\top\mathbf{y} = \|\mathbf{x}\|\|\mathbf{y}\|\cos\theta$ est le produit de la longueur de $\mathbf{x}$ par la longueur algébrique $\|\mathbf{y}\|\cos\theta$ de la projection de $\mathbf{y}$ sur la droite dirigée par $\mathbf{x}$.](../img/linear-algebra-dot.svg)

<!--en:c8ee7197-->
![Deux vecteurs unitaires formant un angle $\theta$ : leur produit scalaire vaut $\cos\theta$, variant de $1$ (alignés) à $-1$ (opposés) en passant par $0$ (perpendiculaires).](../img/mdl-prelim-cosine.svg)

<!--en:d016a4b3-->
L'*inégalité de Cauchy-Schwarz* garantit que $|\mathbf{x}^\top\mathbf{y}| \leq \|\mathbf{x}\|\|\mathbf{y}\|$ (et donc $\cos\theta \in [-1, 1]$) : pour les vecteurs unitaires $\mathbf{u} = \mathbf{x}/\|\mathbf{x}\|$ et $\mathbf{v} = \mathbf{y}/\|\mathbf{y}\|$, développer $0 \leq \|\mathbf{u} \mp \mathbf{v}\|^2 = 2 \mp 2\mathbf{u}^\top\mathbf{v}$ donne $|\mathbf{u}^\top\mathbf{v}| \leq 1$.

<!--en:b97a9d32-->
### Normes $\ell_1$, $\ell_p$ et de Frobenius

<!--en:9ffe2932-->
La *norme $\ell_1$* (ou *distance de Manhattan*) additionne les valeurs absolues des composantes (:numref:`fig_la_norms`) :

<!--en:1f37d52b-->
![La norme $\ell_2$ de $\mathbf{x}$ est la longueur du chemin en ligne droite jusqu'à $\mathbf{x}$ ; la norme $\ell_1$ est la longueur du chemin le long de la grille.](../img/linear-algebra-norms.svg)

<!--en:626727cd-->
Comme la norme $\ell_2$ élève les composantes au carré tandis que la norme $\ell_1$ ne le fait pas, la perte $\ell_1$ est plus robuste aux grandes erreurs aberrantes, et les pénalités $\ell_1$ sur les poids ramènent ceux-ci exactement à zéro (parcimonie). Toutes deux appartiennent à la famille des *normes $\ell_p$* $\|\mathbf{x}\|_p = (\sum_{i=1}^n |x_i|^p)^{1/p}$ ($p \geq 1$), avec $\|\mathbf{x}\|_\infty = \max_i |x_i|$ lorsque $p \to \infty$. Toute norme vérifie (i) l'homogénéité absolue $\|\alpha\mathbf{x}\| = |\alpha|\|\mathbf{x}\|$, (ii) l'inégalité triangulaire $\|\mathbf{x} + \mathbf{y}\| \leq \|\mathbf{x}\| + \|\mathbf{y}\|$ et (iii) la séparation ($\|\mathbf{x}\| > 0$ pour $\mathbf{x} \neq \mathbf{0}$).

<!--en:2913f1cb-->
Pour une matrice $\mathbf{A}$ de taille $m \times n$, la *norme de Frobenius* calcule la norme $\ell_2$ de ses $mn$ coefficients :

<!--en:3f7ac19a-->
PyTorch distingue `torch.linalg.vector_norm` de `torch.linalg.matrix_norm` ; cette dernière traite un tenseur 3D comme un lot de matrices 2D.

<!--en:6149495a-->
## Vecteurs propres et valeurs propres

<!--en:d5e0b636-->
Que se passe-t-il lorsqu'un réseau à 50 couches multiplie de façon répétée un vecteur d'entrée $\mathbf{x}$ par des matrices ? Un vecteur non nul $\mathbf{v} \neq \mathbf{0}$ est un *vecteur propre* (eigenvector) de $\mathbf{A} \in \mathbb{R}^{n \times n}$ associé à la *valeur propre* (eigenvalue) scalaire $\lambda$ si la multiplication par $\mathbf{A}$ se contente de mettre $\mathbf{v}$ à l'échelle sans le faire tourner :

<!--en:e072f8c3-->
Pour notre matrice symétrique $\mathbf{S} = \left[\begin{smallmatrix} 2 & 1 \\ 1 & 2 \end{smallmatrix}\right]$, $(1, 1)$ est un vecteur propre associé à $\lambda = 3$ et $(-1, 1)$ est un vecteur propre associé à $\lambda = 1$ (:numref:`fig_la_eigen`).

<!--en:248b1828-->
![À gauche : $\mathbf{S}$ envoie le cercle unité (en tirets) sur une ellipse dont les axes sont ses vecteurs propres, étirés par $\lambda = 3$ et $\lambda = 1$, tandis que $\mathbf{e}_1$ est envoyé sur $\mathbf{S}\mathbf{e}_1 = (2, 1)$. À droite : les directions de $\mathbf{S}^k\mathbf{e}_1$ pour $k = 0, \ldots, 4$ se rapprochent du vecteur propre $(1, 1)$ associé à la plus grande valeur propre.](../img/mdl-prelim-eigen.svg)

<!--en:d62cfc4f-->
Nous calculons les valeurs propres et les vecteurs propres unitaires d'une matrice symétrique réelle à l'aide de `linalg.eigh` :

<!--en:ef21e9f5-->
D'après le *théorème spectral* (:numref:`sec_mdl-eigendecompositions`), toute matrice symétrique réelle $\mathbf{A}$ de taille $n \times n$ possède $n$ valeurs propres réelles et une base orthonormée complète de vecteurs propres $\mathbf{v}_1, \ldots, \mathbf{v}_n$. Développer un vecteur quelconque $\mathbf{x} = \sum_{i=1}^n c_i \mathbf{v}_i$ (avec $c_i = \mathbf{v}_i^\top \mathbf{x}$) donne

<!--en:9921cce4-->
À mesure que $k$ croît, le terme ayant le plus grand $|\lambda_i|$ domine : $\mathbf{A}^k\mathbf{x}$ s'aligne sur le vecteur propre dominant et croît d'un facteur $\max_i |\lambda_i|$ à chaque étape (*méthode de la puissance itérée*, power iteration). Pour une matrice symétrique, ce taux de croissance est aussi le plus grand facteur par lequel la matrice peut étirer un vecteur, appelé sa *norme spectrale* $\|\mathbf{A}\|_2 = \max_{\mathbf{x}\neq\mathbf{0}} \|\mathbf{A}\mathbf{x}\|/\|\mathbf{x}\|$.

<!--en:3abbe95e-->
Revenons à notre expérience de pensée à 50 couches : pour $\mathbf{M} = \left[\begin{smallmatrix} 1 & 0.1 \\ 0.1 & 1 \end{smallmatrix}\right]$, dont les valeurs propres $\lambda_1 = 1.1$ et $\lambda_2 = 0.9$ ne s'écartent de $1$ que de $10\%$, multiplier ses deux vecteurs propres unitaires par $\mathbf{M}$ à $50$ reprises amplifie le premier d'un facteur $1.1^{50} \approx 117.4$ et contracte le second à $0.9^{50} \approx 0.0052$ :

<!--en:dd011050-->
Les matrices de poids d'un réseau ne sont pas symétriques, et la plupart ne sont même pas carrées. Les valeurs propres nous indiquent-elles encore de combien une telle matrice étire un vecteur ? Non. Les deux valeurs propres de $\mathbf{A} = \left[\begin{smallmatrix} 0 & 2 \\ 0 & 0 \end{smallmatrix}\right]$ valent $0$, et $\mathbf{A}^2 = \mathbf{0}$, mais $\mathbf{A}$ envoie pourtant $\mathbf{e}_2$ sur $2\mathbf{e}_1$ et double ainsi sa longueur. Comme $\|\mathbf{A}\mathbf{x}\|_2^2 = \mathbf{x}^\top\mathbf{A}^\top\mathbf{A}\mathbf{x}$, l'étirement est gouverné par la matrice symétrique $\mathbf{A}^\top\mathbf{A}$. Les racines carrées de ses valeurs propres, $\sigma_i = \sqrt{\lambda_i(\mathbf{A}^\top\mathbf{A})}$, sont les *valeurs singulières* de $\mathbf{A}$, et elles existent pour toute matrice, carrée ou non. Nous les calculons pour $\mathbf{S}$ et pour $\mathbf{A}$ :

<!--en:01e9fe22-->
Pour la matrice symétrique $\mathbf{S}$, les valeurs singulières valent $3$ et $1$ (aux erreurs d'arrondi près), soit les valeurs absolues de ses valeurs propres : pour une matrice symétrique, les deux notions coïncident. Pour $\mathbf{A}$, elles valent $2$ et $0$, et les valeurs propres de $\mathbf{A}^\top\mathbf{A}$ redonnent ces deux mêmes nombres par ordre croissant. La plus grande valeur singulière est la norme spectrale de toute matrice. Le nombre de valeurs singulières non nulles est son *rang*, c'est-à-dire le nombre de directions indépendantes qui survivent à la multiplication, ce qui vaut un pour $\mathbf{A}$. Ces deux résultats découlent de la décomposition en valeurs singulières (:numref:`sec_mdl-svd-low-rank`).

<!--en:4f7d783d-->
À moins que la matrice de poids de chaque couche ne maintienne la longueur des vecteurs proche de $1$ en moyenne, les activations et les gradients *explosent* ou *disparaissent* exponentiellement avec la profondeur (:numref:`sec_numerical_stability`).

<!--en:30ac03ff-->
## Résumé

<!--en:2339a129-->
L'algèbre linéaire exprime de façon compacte les modèles opérant sur des mini-lots entiers : empiler $256$ images aplaties dans $\mathbf{X} \in \mathbb{R}^{256 \times 784}$ calcule les $2{,}560$ scores de catégorie via $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$. Les réductions agrègent les valeurs le long d'axes donnés (`keepdims=True` conserve l'axe avec une longueur $1$ pour le broadcasting). Les produits scalaires $\mathbf{x}^\top\mathbf{y} = \sum_i x_i y_i$ servent de brique aux produits matrice-vecteur $\mathbf{A}\mathbf{x}$ et aux produits matrice-matrice $\mathbf{A}\mathbf{B}$ (d'un coût de $\approx 2mkn$ FLOP). Les normes ($\ell_2$, $\ell_1$, $\ell_p$, de Frobenius et spectrale) mesurent l'amplitude des vecteurs et des matrices, les produits scalaires normalisés donnent la similarité cosinus $\cos\theta = \mathbf{x}^\top\mathbf{y}/(\|\mathbf{x}\|\|\mathbf{y}\|)$, et les vecteurs propres ($\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$) expliquent pourquoi les multiplications matricielles répétées mettent les composantes à l'échelle en $\lambda^k$. Pour une matrice non symétrique, ce sont les valeurs singulières qui mesurent l'étirement, et la plus grande d'entre elles est la norme spectrale.

<!--en:2294243a-->
## Exercices

<!--en:e403b4d6-->
1. **Transposées et produits matriciels.** Démontrez les identités algébriques suivantes :
    1. Montrez que la transposée d'un produit matriciel inverse l'ordre des facteurs : $(\mathbf{A}\mathbf{B})^\top = \mathbf{B}^\top\mathbf{A}^\top$ dès que $\mathbf{A}\mathbf{B}$ est défini. (Explicitez le coefficient $(i, j)$ des deux membres à l'aide de l':eqref:`eq_matmul`.)
    1. Montrez que pour *toute* matrice rectangulaire $\mathbf{X} \in \mathbb{R}^{m \times n}$, le produit $\mathbf{X}\mathbf{X}^\top$ est toujours carré et symétrique (et de même pour $\mathbf{X}^\top\mathbf{X}$). Pour notre mini-lot d'images $\mathbf{X}$ de taille $256 \times 784$, quelle est la forme de $\mathbf{X}\mathbf{X}^\top$, et que mesure son coefficient $(i, j)$ ?

<!--en:6a7bcb2e-->
2. [code] **Prédire les formes de réduction et de broadcasting.** Sans exécuter de code, prédisez la forme (ou l'erreur) de chacune des expressions ci-dessous pour `images` de forme $(256, 1, 28, 28)$ et `X` de forme $(256, 784)$, puis vérifiez vos réponses dans le code :
    1. Que renvoie `len(images)` ? Quelles sont les formes de `images.sum(axis=(2, 3))` avec `keepdims=False` par rapport à `keepdims=True` ? Laquelle des deux permet de diviser directement `images` par broadcasting, et que calcule `images / images.sum(axis=(2, 3), keepdims=True)` ?
    1. Que se passe-t-il lorsque vous évaluez `X - X.mean(axis=1)` sur notre matrice `X` de taille $256 \times 784$, et comment `keepdims=True` corrige-t-il le problème ?
    1. Supposons maintenant que votre mini-lot contienne $n = 784$ images, de sorte que `X` soit une matrice carrée de taille $784 \times 784$. Montrez que `X - X.mean(axis=1)` s'exécute *sans lever la moindre erreur*. Écrivez ce que calcule réellement le coefficient $(i, j)$ de `X - X.mean(axis=1)` en fonction des coefficients de `X`, et expliquez pourquoi un bogue silencieux de broadcasting sur une matrice carrée est bien plus dangereux qu'une erreur de forme.
   :exlabel:`ex_linear-algebra-shape-prediction`

<!--en:16b2fba5-->
2. [code] **Prédire les formes de réduction et de broadcasting.** Sans exécuter de code, prédisez la forme (ou l'erreur) de chacune des expressions ci-dessous pour `images` de forme $(256, 1, 28, 28)$ (converti en `float32`) et `X` de forme $(256, 784)$, puis vérifiez vos réponses dans le code :
    1. Que renvoie `len(images)` ? Quelles sont les formes de `tf.reduce_sum(images, axis=(2, 3))` avec `keepdims=False` par rapport à `keepdims=True` ? Laquelle des deux permet de diviser directement `images` par broadcasting, et que calcule `images / tf.reduce_sum(images, axis=(2, 3), keepdims=True)` ?
    1. Que se passe-t-il lorsque vous évaluez `X - tf.reduce_mean(X, axis=1)` sur notre matrice `X` de taille $256 \times 784$, et comment `keepdims=True` corrige-t-il le problème ?
    1. Supposons maintenant que votre mini-lot contienne $n = 784$ images, de sorte que `X` soit une matrice carrée de taille $784 \times 784$. Montrez que `X - tf.reduce_mean(X, axis=1)` s'exécute *sans lever la moindre erreur*. Écrivez ce que calcule réellement le coefficient $(i, j)$ de `X - tf.reduce_mean(X, axis=1)` en fonction des coefficients de `X`, et expliquez pourquoi un bogue silencieux de broadcasting sur une matrice carrée est bien plus dangereux qu'une erreur de forme.
   :exlabel:`ex_linear-algebra-shape-prediction`

<!--en:ea2255e8-->
3. **À quel point des vecteurs peuvent-ils former des angles mutuellement obtus ?** Les questions suivantes explorent jusqu'où tous les produits scalaires deux à deux parmi $k$ vecteurs peuvent être simultanément négatifs.
    1. Trois vecteurs $\mathbf{u}, \mathbf{v}, \mathbf{w} \in \mathbb{R}^2$ du plan peuvent-ils vérifier simultanément $\mathbf{u}^\top\mathbf{v} < 0$, $\mathbf{v}^\top\mathbf{w} < 0$ et $\mathbf{u}^\top\mathbf{w} < 0$ ? Donnez un exemple numérique concret, ou démontrez qu'il n'en existe aucun.
    1. Supposons que $k \geq 2$ vecteurs unitaires $\mathbf{u}_1, \ldots, \mathbf{u}_k \in \mathbb{R}^d$ ($d \geq k - 1$) soient disposés symétriquement de sorte que chaque paire de vecteurs distincts ait exactement le même produit scalaire $\mathbf{u}_i^\top\mathbf{u}_j = c$ pour tous $i \neq j$. En développant $0 \leq \|\mathbf{u}_1 + \cdots + \mathbf{u}_k\|_2^2$, démontrez que $c \geq -\frac{1}{k - 1}$. Qu'implique cette borne pour la similarité cosinus deux à deux de $10$ vecteurs modèles de classe unitaires dans un classifieur à 10 classes lorsque les $10$ modèles sont séparés par des angles égaux ?

    *Adapté du cours MIT version 18.06, [Problem Set 1](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/22297c2a6dcf06d82e93ee4af115e91a_MIT18_06S10_pset1_s10_soln.pdf), section 1.2, problème 28.*

<!--en:24c49717-->
1. [code] **Normes sur plusieurs tenseurs de paramètres.** Les routines de norme vectorielle présentées dans cette section s'appliquent également aux tenseurs d'ordre supérieur.
    1. Évaluez la norme vectorielle avec ses arguments par défaut sur un tenseur 3D de forme $(2, 3, 4)$, formulez avec des mots l'expression mathématique qu'elle calcule, et confirmez votre réponse en élevant au carré, en additionnant puis en prenant la racine carrée des coefficients manuellement.
    1. Un réseau de neurones profond stocke ses paramètres entraînables dans une liste de tenseurs de poids et de biais d'ordres et de formes variés. Lors du suivi de l'entraînement ou de l'écrêtage des gradients (:numref:`sec_rnn-scratch`), nous avons souvent besoin de l'unique norme $\ell_2$ globale de tous les paramètres concaténés en un seul vecteur géant. Exprimez cette norme $\ell_2$ globale en fonction des normes individuelles de chaque tenseur sans aplatir ni concaténer les tenseurs, et vérifiez votre formule dans le code sur trois tenseurs de formes $(3, 4)$, $(4,)$ et $(2, 3, 5)$.

<!--en:d06354fd-->
1. **Associativité de la multiplication matricielle et coût de calcul.** Bien que la multiplication matricielle soit associative, c'est-à-dire que $(\mathbf{A}\mathbf{B})\mathbf{C} = \mathbf{A}(\mathbf{B}\mathbf{C})$ mathématiquement, l'ordre dans lequel vous parenthésez une chaîne de produits matriciels peut modifier son coût de calcul de plusieurs ordres de grandeur. Étant donné $\mathbf{A} \in \mathbb{R}^{1000 \times 50000}$, $\mathbf{B} \in \mathbb{R}^{50000 \times 20}$ et $\mathbf{C} \in \mathbb{R}^{20 \times 10000}$, calculez le nombre total de FLOP ainsi que le nombre de coefficients de la matrice produit intermédiaire pour $(\mathbf{A}\mathbf{B})\mathbf{C}$ et pour $\mathbf{A}(\mathbf{B}\mathbf{C})$. De quels facteurs ces deux ordres d'évaluation diffèrent-ils en travail arithmétique et en mémoire intermédiaire ?

<!--en:561876fb-->
1. [code] **Matrice des distances euclidiennes entre toutes les paires sans boucle.** ● Étant donné deux collections de $50$ vecteurs de $\mathbb{R}^8$ empilées comme lignes de $\mathbf{X} \in \mathbb{R}^{50 \times 8}$ et $\mathbf{Y} \in \mathbb{R}^{50 \times 8}$, nous souhaitons calculer la matrice $\mathbf{D}$ de taille $50 \times 50$ des distances euclidiennes au carré $D_{ij} = \|\mathbf{x}_i - \mathbf{y}_j\|_2^2$ sans boucle Python :
    1. Calculez d'abord $\mathbf{D}$ par broadcasting 3D : remodelez $\mathbf{X}$ en $(50, 1, 8)$ et $\mathbf{Y}$ en $(1, 50, 8)$, soustrayez, élevez au carré et sommez le long du dernier axe. Calculez ensuite $\mathbf{D}$ via le développement quadratique $\|\mathbf{x}_i - \mathbf{y}_j\|_2^2 = \|\mathbf{x}_i\|_2^2 + \|\mathbf{y}_j\|_2^2 - 2\mathbf{x}_i^\top\mathbf{y}_j$, qui ne requiert que des réductions de normes par ligne, un broadcasting 2D et une seule multiplication matricielle $\mathbf{X}\mathbf{Y}^\top$. Vérifiez que les deux résultats coïncident à la précision en virgule flottante près.
    1. Lorsque $\mathbf{X}$ et $\mathbf{Y}$ contiennent chacune $10{,}000$ vecteurs de $\mathbb{R}^{128}$, combien de nombres flottants intermédiaires la méthode par broadcasting 3D doit-elle allouer par rapport à la méthode par produit matriciel ? Quelle méthode devez-vous utiliser à grande échelle ?
    1. Expliquez pourquoi les arrondis en virgule flottante dans $\|\mathbf{x}_i\|_2^2 + \|\mathbf{y}_j\|_2^2 - 2\mathbf{x}_i^\top\mathbf{y}_j$ peuvent parfois produire de très petits nombres négatifs (tels que $-10^{-7}$) lorsque $\mathbf{x}_i = \mathbf{y}_j$, et montrez comment borner inférieurement la sortie à zéro avant d'en prendre la racine carrée.

    *Adapté de Stanford CS231n, [Assignment 1](https://cs231n.github.io/assignments2026/assignment1/) (distances des $k$ plus proches voisins), et de fast.ai, [Deep Learning from the Foundations](https://github.com/fastai/course-v3/blob/master/files/dl-2019/notes/notes-2-8.md), leçon 8.*

<!--en:ffed3a72-->
1. [code] **Méthode de la puissance itérée et vitesse de convergence.** ● Implémentez la méthode de la puissance itérée normalisée, en mettant à jour de façon répétée $\mathbf{v}_{k+1} = \mathbf{A}\mathbf{v}_k / \|\mathbf{A}\mathbf{v}_k\|_2$ à partir d'un vecteur unitaire aléatoire $\mathbf{v}_0$, sur la matrice symétrique $3 \times 3$

   $$\mathbf{A} = \begin{bmatrix} 1 & 2 & 3 \\ 2 & 0 & 4 \\ 3 & 4 & 5 \end{bmatrix}.$$

    1. Relevez la première itération $k$ à laquelle la similarité cosinus en valeur absolue $|\mathbf{v}_k^\top \mathbf{v}_{k-1}|$ entre deux itérés consécutifs dépasse $0.999$. Comparez votre vecteur convergé $\mathbf{v}_k$ au vecteur propre dominant renvoyé par `eigh(A)`, et expliquez pourquoi les deux vecteurs peuvent différer d'un signe global $\pm 1$.
    1. À chaque étape, mesurez le sinus de l'angle entre $\mathbf{v}_k$ et le vrai vecteur propre dominant $\mathbf{u}_{\max}$, $\sin\theta_k = \sqrt{1 - (\mathbf{v}_k^\top \mathbf{u}_{\max})^2}$, et calculez le rapport de contraction par étape $\sin\theta_{k+1} / \sin\theta_k$. Exprimez ce rapport asymptotique en fonction des valeurs propres de $\mathbf{A}$ à l'aide de l':eqref:`eq_matrix_power`, et déduisez-en pourquoi la méthode de la puissance itérée a convergé en si peu d'étapes.
    1. Exécutez maintenant la méthode de la puissance itérée sur la matrice décalée $\mathbf{B} = \mathbf{A} - 9\mathbf{I}$. Vers quels valeur propre et vecteur propre de $\mathbf{A}$ la méthode de la puissance itérée converge-t-elle désormais, qu'advient-il du signe des itérés consécutifs $\mathbf{v}_k$ et $\mathbf{v}_{k+1}$, et pourquoi ?

    *Adapté du cours MIT version 18.06, [Problem Set 1](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/22297c2a6dcf06d82e93ee4af115e91a_MIT18_06S10_pset1_s10_soln.pdf), section 2.1, problèmes 29–30.*

<!--en:1743a7e9-->
[Discussions](https://d2l.discourse.group/t/30)

<!--en:d3a8635e-->
[Discussions](https://d2l.discourse.group/t/31)

<!--en:a8812ecb-->
[Discussions](https://d2l.discourse.group/t/196)

<!--en:cf6c98e6-->
[Discussions](https://d2l.discourse.group/t/17968)

<!--en:375e7c9a-->
Algèbre linéaire : le moteur de calcul de l'apprentissage profond<br>**tenseurs et symétrie · réductions d'axes · projections et produits matriciels · normes · dynamique spectrale**

<!--en:e3ca9289-->
::: {.slide title="Pourquoi l'algèbre linéaire propulse l'apprentissage profond"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:17e9bb10-->
- **Alternance d'applications linéaires et non linéaires :** chaque couche dense, convolutive et d'attention alterne entre **transformations linéaires** ($\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$) et **activations non linéaires**.

<!--en:4d810f12-->
- **Des vecteurs isolés aux lots matériels :** empiler $256$ images Fashion-MNIST aplaties dans $\mathbf{X} \in \mathbb{R}^{256 \times 784}$ et $10$ modèles de classe dans $\mathbf{W} \in \mathbb{R}^{784 \times 10}$ exécute $256$ évaluations en **un seul produit matriciel** sur les Tensor Cores des GPU.

<!--en:3eae8dd3-->
- **Formes et coûts prévisibles :** la forme de sortie $(256, 10)$ et la charge de calcul ($2 \times 256 \times 784 \times 10 \approx 4.0 \times 10^6\text{ FLOPs}$) sont connues avant l'exécution.

<!--en:5ee600cb-->
::: {.slide title="Scalaires, vecteurs et dimension face à l'ordre d'un tenseur"}

<!--en:b47479c8-->
[Briques de base]{.kicker}

<!--en:3cca4604-->
- **Scalaires ($x \in \mathbb{R}$) :** tenseurs d'ordre $0^\textrm{th}$ de forme vide `()` (par exemple, la perte $\mathcal{L}$ ou le taux d'apprentissage $\eta$).

<!--en:a2ecb13e-->
- **Vecteurs ($\mathbf{x} \in \mathbb{R}^d$) :** tenseurs d'ordre $1^\textrm{st}$ de forme `(d,)`, traités mathématiquement comme des vecteurs colonnes $\mathbf{x} = [x_1, \ldots, x_d]^\top$.

<!--en:e6868c4a-->
- **Piège terminologique :** la **dimension** $d$ d'un vecteur est sa longueur le long de l'axe 0 (`len(x)`), tandis que l'**ordre** d'un tenseur est son nombre d'axes (`ndim`). Un vecteur de dimension $784$ est un tenseur d'ordre $1^\textrm{st}$.

<!--en:b2da0c9f-->
::: {.slide title="Matrices, transposition et symétrie"}

<!--en:a1481f02-->
[Représentations 2D]{.kicker}

<!--en:1815c456-->
- **Matrices de données ($\mathbf{X} \in \mathbb{R}^{n \times d}$) :** stockent un exemple par ligne $i$ et une caractéristique par colonne $j$.

<!--en:889ecfb2-->
- **Transposée ($[\mathbf{A}^\top]_{ij} = a_{ji}$) :** reflète les coefficients par rapport à la diagonale principale, transformant $(m, n) \to (n, m)$.

<!--en:daf1a779-->
- **Matrice symétrique ($\mathbf{S} = \mathbf{S}^\top$) :** covariances $\frac{1}{n}\mathbf{X}^\top\mathbf{X}$ et hessiennes $\nabla^2 \mathcal{L}$.

<!--en:36dfe6ca-->
::: {.slide title="Tenseurs d'ordre supérieur et arithmétique élément par élément (Hadamard)"}

<!--en:8b9aed76-->
[Tenseurs et produit de Hadamard]{.kicker}

<!--en:52cb22fd-->
- **Tenseurs d'ordre supérieur :** les séquences de jetons 3D `(B, T, d)` et les images 4D `(256, 1, 28, 28)` se déroulent en matrices 2D via `reshape(256, -1)`.

<!--en:d579cab2-->
- **Produit de Hadamard ($\mathbf{A} \odot \mathbf{B}$, `A * B`) :** multiplie les coefficients correspondants $[\mathbf{A} \odot \mathbf{B}]_{ij} = a_{ij} b_{ij}$ pour les mécanismes de portes (les LSTM, SwiGLU), à distinguer du produit matriciel `A @ B`.

<!--en:57b5e3d0-->
::: {.slide title="Réductions d'axes : contracter des dimensions"}

<!--en:412006fb-->
[Réductions]{.kicker}

<!--en:5350aca3-->
- Les réductions (`.sum()`, `.mean()`) agrègent les coefficients le long d'un axe choisi et **suppriment cet axe de la forme** :
  - **Tous les axes (`A.sum()`) :** contracte `(2, 3) -> ()`, un scalaire.
  - **Sur les lignes (`axis=0`) :** $c_j = \sum_{i=1}^m a_{ij}$ laisse des totaux par colonne de forme **`(3,)`**.
  - **Sur les colonnes (`axis=1`) :** $r_i = \sum_{j=1}^n a_{ij}$ laisse des totaux par ligne de forme **`(2,)`**.

<!--en:4d4b8410-->
::: {.slide title="Sommes sans réduction (keepdims=True) et normalisation par broadcasting"}

<!--en:de5a2274-->
[Réduction + broadcasting]{.kicker}

<!--en:a3d926ef-->
- **Pourquoi `A / A.sum(axis=1)` échoue :** diviser `(2, 3)` par `(2,)` aligne à droite `(2, 3)` face à `(1, 2)` ; les dernières dimensions $3 \neq 2$ entrent en conflit.

<!--en:89e78bf5-->
- **`keepdims=True` conserve la longueur 1 (`(2, 1)`) :** désormais, `A / sum_A` s'applique par broadcasting sur les colonnes afin que la somme de chaque ligne vaille $1$ (**softmax**, **attention**).

<!--en:92140e49-->
- **Centrer $\mathbf{X} \in \mathbb{R}^{256 \times 784}$ :** les moyennes par pixel (`axis=0`, `(784,)`) s'appliquent directement par broadcasting ; les moyennes par image (`axis=1`, `(256, 1)`) exigent `keepdims=True` (**LayerNorm**).

<!--en:4a076fd7-->
::: {.slide title="Le produit scalaire : sommes pondérées et projection géométrique"}

<!--en:fc1c769f-->
[Produits scalaires]{.kicker}

<!--en:7f04b0d4-->
- Étant donné $\mathbf{x}, \mathbf{y} \in \mathbb{R}^d$, leur **produit scalaire** additionne les produits des coordonnées correspondantes :
  $$\mathbf{x}^\top \mathbf{y} = \langle \mathbf{x}, \mathbf{y} \rangle = \sum_{i=1}^{d} x_i y_i = \|\mathbf{x}\|_2 \|\mathbf{y}\|_2 \cos\theta$$

<!--en:57eda7b1-->
- **Rôle en apprentissage profond :** la pré-activation $\mathbf{w}^\top \mathbf{x} + b$ d'un neurone individuel est un produit scalaire décalé ; lorsque $w_i \geq 0$ et $\sum_i w_i = 1$, $\mathbf{w}^\top \mathbf{x}$ calcule une moyenne pondérée convexe.

<!--en:a866b490-->
::: {.slide title="Similarité cosinus et inégalité de Cauchy-Schwarz"}

<!--en:3dda3eba-->
[Angles en grande dimension]{.kicker}

<!--en:5e1a83b4-->
- Diviser par les longueurs euclidiennes définit la **similarité cosinus** en toute dimension $d$ :
  $$\cos\theta = \frac{\mathbf{x}^\top \mathbf{y}}{\|\mathbf{x}\|_2 \|\mathbf{y}\|_2} \in [-1, 1]$$

<!--en:3a97012c-->
- **Invariance d'échelle :** remettre à l'échelle la luminosité ou l'amplitude d'un plongement (`2 * x`) laisse $\cos\theta$ inchangé, ce qui en fait le score de similarité de référence pour les plongements de jetons, d'images et de recherche d'information.

<!--en:2e7af27c-->
- **Cauchy-Schwarz ($|\mathbf{x}^\top\mathbf{y}| \leq \|\mathbf{x}\|_2\|\mathbf{y}\|_2$) :** découle directement de $0 \leq \|\mathbf{u} \mp \mathbf{v}\|_2^2 = 2 \mp 2\mathbf{u}^\top\mathbf{v}$ sur des vecteurs unitaires $\mathbf{u}, \mathbf{v}$.

<!--en:5361ae52-->
::: {.slide title="Produits matrice-vecteur : applications linéaires sur les espaces de caractéristiques"}

<!--en:43ed7a0c-->
[Produits matrice-vecteur]{.kicker}

<!--en:d0b78abd-->
- Une matrice $\mathbf{A} \in \mathbb{R}^{m \times n}$ définit une application linéaire $\mathbb{R}^n \to \mathbb{R}^m$, selon deux points de vue complémentaires :
  1. **Par ligne ($m$ produits scalaires parallèles) :** $[\mathbf{A}\mathbf{x}]_i = \mathbf{a}_i^\top \mathbf{x}$ projette l'entrée $\mathbf{x}$ sur chacun des $m$ motifs lignes de $\mathbf{A}$.
  2. **Par colonne (combinaison de base) :** $\mathbf{A}\mathbf{x} = \sum_{j=1}^n x_j \mathbf{a}_{:,j}$ forme une combinaison linéaire des colonnes de $\mathbf{A}$ pondérée par les coordonnées de $\mathbf{x}$.

<!--en:c18351a7-->
::: {.slide title="Point de vue géométrique : comment les matrices transforment l'espace"}

<!--en:34234143-->
[Géométrie linéaire]{.kicker}

<!--en:f40b1d19-->
- Comme $\mathbf{A}\mathbf{e}_j$ extrait la colonne d'indice $j^\textrm{th}$ de $\mathbf{A}$, les colonnes indiquent où atterrissent les vecteurs de la base canonique $\mathbf{e}_1, \mathbf{e}_2$ :
  - **Rotations, mises à l'échelle d'axes et cisaillements** déforment le carré unité en tirets en le parallélogramme engendré par $\mathbf{A}\mathbf{e}_1$ et $\mathbf{A}\mathbf{e}_2$.
  - Au fil des couches d'un réseau de neurones, chaque matrice de poids $\mathbf{W}$ fait tourner, étire et projette l'espace des caractéristiques afin que des classes enchevêtrées deviennent linéairement séparables.

<!--en:5a5f4987-->
::: {.slide title="Multiplication matrice-matrice : traitement par lots des couches linéaires"}

<!--en:ec5e4916-->
[Produits matrice-matrice]{.kicker}

<!--en:44e5aac2-->
- Pour $\mathbf{A} \in \mathbb{R}^{m \times k}$ et $\mathbf{B} \in \mathbb{R}^{k \times n}$, $\mathbf{C} = \mathbf{A}\mathbf{B} \in \mathbb{R}^{m \times n}$ (`A @ B`) calcule $mn$ produits scalaires de longueur $k$ :
  $$c_{ij} = \mathbf{a}_i^\top \mathbf{b}_{:,j} = \sum_{l=1}^{k} a_{il}\, b_{lj}$$

<!--en:14b7fe90-->
- **Règle de forme :** $(m, k) \times (k, n) \to (m, n)$ ; les dimensions internes $k$ doivent coïncider et se contractent.

<!--en:a67cd923-->
- **Mise en lot d'un classifieur à 10 classes ($\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$) :** `(256, 784) @ (784, 10) + (10,) -> (256, 10)` évalue les $2{,}560$ logits d'un coup ; `argmax` le long de l'axe 1 prédit la classe de chaque image :

<!--en:0bdf452c-->
::: {.slide title="Complexité de calcul et intensité arithmétique de la multiplication matricielle"}

<!--en:e7fe691c-->
[Systèmes et FLOP]{.kicker}

<!--en:311c2dee-->
- **Nombre de FLOP :** multiplier $(m, k) \times (k, n)$ calcule $mn$ produits scalaires de longueur $k$, pour un coût de **$\approx 2mkn\text{ FLOPs}$**.

<!--en:8d62184e-->
- **$O(n^2)$ octets contre $O(n^3)$ FLOP :** les opérations élément par élément ($0.33\text{ FLOP/el}$) et les produits matrice-vecteur isolés ($2\text{ FLOP/el}$) sont limités par la bande passante HBM.

<!--en:652c5047-->
- **Pourquoi regrouper en lots :** regrouper des vecteurs en une matrice $\mathbf{X}\mathbf{W}$ élève l'intensité arithmétique en $O(n)$ ($2{,}730\text{ FLOP/el}$ pour $n=4096$), saturant les Tensor Cores du GPU.

<!--en:8631da31-->
::: {.slide title="Vérification des acquis : prédire les formes de réduction, de broadcasting et de produit matriciel"}

<!--en:929b7671-->
[Vérification des acquis]{.kicker}

<!--en:2d84dbac-->
Étant donné un mini-lot aplati `X` de forme `(256, 784)` et une matrice de poids `W_T` stockée par ligne de forme `(10, 784)` :

<!--en:5fc52908-->
1. Pourquoi `X @ W_T` échoue-t-il, et quelle expression calcule la matrice de logits `(256, 10)` ?

<!--en:0788f94f-->
2. Quelles sont les formes de `X.sum(axis=0)` et de `X.sum(axis=1, keepdims=True)` ?

<!--en:304dc4e8-->
3. Soit un mini-lot contenant $n = 784$ images, de sorte que `X` soit carrée de forme `(784, 784)`. Que se passe-t-il lors de l'évaluation de `X - X.mean(axis=1)` *sans* `keepdims=True` ?

<!--en:557b98b6-->
**Réponses :**

<!--en:1039b8e9-->
1. Les dimensions internes $784 \neq 10$ ne concordent pas ; transposer via **`X @ W_T.T`** aligne `(256, 784) @ (784, 10) -> (256, 10)`.

<!--en:e627917e-->
2. `X.sum(axis=0)` a la forme **`(784,)`** (totaux par pixel) ; `X.sum(axis=1, keepdims=True)` a la forme **`(256, 1)`** (totaux par image).

<!--en:4c5a1955-->
3. **Bogue silencieux de broadcasting :** `X.mean(axis=1)` a la forme `(784,)`, qui s'aligne à droite en `(1, 784)` et soustrait *la moyenne de l'image $j$ au pixel $j$ de chaque image* sans lever d'erreur.

<!--en:7d06e264-->
::: {.slide title="Normes vectorielles et matricielles : mesurer l'amplitude"}

<!--en:b39d105e-->
[Normes]{.kicker}

<!--en:a19b37a7-->
- Toute norme $\|\cdot\|$ vérifie $\|\alpha\mathbf{x}\| = |\alpha|\|\mathbf{x}\|$, $\|\mathbf{x} + \mathbf{y}\| \leq \|\mathbf{x}\| + \|\mathbf{y}\|$ et $\|\mathbf{x}\| > 0$ pour $\mathbf{x} \neq \mathbf{0}$ :
  - **Euclidienne ($\ell_2$) :** $\|\mathbf{x}\|_2 = \sqrt{\sum_i x_i^2}$ (pour $(3, -4)$, $\|\mathbf{x}\|_2 = 5$).
  - **Manhattan ($\ell_1$) :** $\|\mathbf{x}\|_1 = \sum_i |x_i|$ (pour $(3, -4)$, $\|\mathbf{x}\|_1 = 7$).
  - **$\ell_p$ et Frobenius :** $\|\mathbf{x}\|_p = (\sum_i |x_i|^p)^{1/p}$, $\|\mathbf{A}\|_\textrm{F} = \sqrt{\sum_{i,j} a_{ij}^2}$.

<!--en:e2f67264-->
::: {.slide title="Pourquoi le choix de la norme compte : valeurs aberrantes, décroissance des poids et parcimonie"}

<!--en:e6689021-->
[Normes en apprentissage automatique]{.kicker}

<!--en:25657f5a-->
- **Valeurs aberrantes (perte $\ell_2^2$ face à $\ell_1$) :** sur $\mathbf{r} = (1, -1, 1, -1, 10)$, l'unique valeur aberrante $10$ représente **$96\%$** de $\|\mathbf{r}\|_2^2$ (pente $2r$), contre **$71\%$** de $\|\mathbf{r}\|_1$ (pente bornée $\pm 1$).

<!--en:f2189057-->
- **Décroissance des poids ($\frac{\lambda}{2}\|\mathbf{W}\|_\textrm{F}^2$) :** la boule $\ell_2$ arrondie contracte régulièrement les poids vers zéro.

<!--en:130d50e6-->
- **Parcimonie ($\lambda\|\mathbf{w}\|_1$) :** les sommets saillants sur les axes du losange $\ell_1$ ramènent les poids non pertinents **exactement à zéro**.

<!--en:a04776c7-->
::: {.slide title="Décomposition en éléments propres : directions invariantes et théorème spectral"}

<!--en:54cce930-->
[Décomposition spectrale]{.kicker}

<!--en:1465fe79-->
- Un vecteur non nul $\mathbf{v}$ est un **vecteur propre** de $\mathbf{A} \in \mathbb{R}^{n \times n}$ associé à la **valeur propre** $\lambda$ si $\mathbf{A}\mathbf{v} = \lambda \mathbf{v} \Longrightarrow \mathbf{A}^k \mathbf{v} = \lambda^k \mathbf{v}$.

<!--en:d2bdf815-->
- **Théorème spectral :** toute matrice symétrique réelle $\mathbf{S} = \mathbf{S}^\top$ possède $n$ **valeurs propres réelles** et une **base propre orthonormée** (`linalg.eigh`).

<!--en:8efc277b-->
::: {.slide title="Méthode de la puissance itérée et norme spectrale"}

<!--en:bfa75699-->
[Multiplications matricielles répétées]{.kicker}

<!--en:5ef7357f-->
- Développer toute entrée $\mathbf{x} = \sum_{i=1}^n c_i \mathbf{v}_i$ dans la base propre orthonormée montre l'évolution des multiplications répétées :
  $$\mathbf{A}^k \mathbf{x} = \sum_{i=1}^n c_i \lambda_i^k \mathbf{v}_i$$

<!--en:4bc6f80d-->
- **Méthode de la puissance itérée :** lorsque $k$ croît, le terme de plus grand $|\lambda_i|$ domine, alignant $\mathbf{A}^k\mathbf{x}$ sur le vecteur propre dominant et étirant sa norme d'un facteur $\max_i |\lambda_i|$ par étape.

<!--en:345f04ce-->
- Pour une matrice symétrique $\mathbf{A}$, $\max_i |\lambda_i|$ est égal à la **norme spectrale** $\|\mathbf{A}\|_2 = \max_{\mathbf{x}\neq\mathbf{0}} \|\mathbf{A}\mathbf{x}\|_2 / \|\mathbf{x}\|_2$ (facteur d'étirement maximal).

<!--en:ca91fb4d-->
::: {.slide title="Dynamique spectrale dans les réseaux profonds : explosion et disparition des signaux"}

<!--en:e4de5c27-->
[Pourquoi l'initialisation et la normalisation comptent]{.kicker}

<!--en:e5f6e025-->
- Sur $L = 50$ couches, même un écart de $10\%$ sur les valeurs propres ($\lambda_1 = 1.1$, $\lambda_2 = 0.9$) explose en $1.1^{50} \approx \mathbf{117.4\times}$ ou disparaît en $0.9^{50} \approx \mathbf{0.0052\times}$.

<!--en:4e5674a7-->
- Maintenir les facteurs d'étirement de chaque couche (ses valeurs singulières) proches de $1$ motive l'**initialisation de Xavier/He**, les **connexions résiduelles** et **LayerNorm**.

<!--en:dc9c827f-->
::: {.slide title="Résumé : opérations d'algèbre linéaire, formes et rôles"}

<!--en:c5a222f8-->
[Points clés]{.kicker}

<!--en:78c9afef-->
| Opération | Forme analytique | Règle de forme | FLOP | Rôle en apprentissage profond |

<!--en:34b7c196-->
| **Produit de Hadamard** | $\mathbf{A} \odot \mathbf{B}$ (`A * B`) | $(m, n) \to (m, n)$ | $mn$ | Portes dans les LSTM, SwiGLU, masques |

<!--en:df28d43e-->
| **Réduction d'axe** | `sum(axis=1, keepdims=True)` | $(m, n) \to (m, 1)$ | $mn$ | Normalisation softmax, LayerNorm |

<!--en:27eb2724-->
| **Produit scalaire et cosinus** | $\mathbf{x}^\top\mathbf{y} = \|\mathbf{x}\|_2\|\mathbf{y}\|_2\cos\theta$ | $(d,), (d,) \to ()$ | $2d$ | Logit d'un neurone, similarité requête-clé |

<!--en:b49749e0-->
| **Matrice-vecteur** | $\mathbf{A}\mathbf{x}$ (`A @ x`) | $(m, n) \times (n,) \to (m,)$ | $2mn$ | Application linéaire sur un exemple |

<!--en:20ce1c9b-->
| **Matrice-matrice** | $\mathbf{C} = \mathbf{X}\mathbf{W}$ (`X @ W`) | $(n, k) \times (k, m) \to (n, m)$ | $2nkm$ | Couches denses et d'attention par lots |

<!--en:2b77318a-->
| **Normes ($\ell_2, \ell_1, \textrm{F}$)** | $\|\mathbf{x}\|_2, \|\mathbf{x}\|_1, \|\mathbf{W}\|_\textrm{F}$ | Tout tenseur $\to ()$ | $2N$ | Perte EQM/EAM, décroissance des poids, écrêtage |

<!--en:555bc743-->
| **Décomposition spectrale** | $\mathbf{A}\mathbf{v} = \lambda\mathbf{v} \Rightarrow \mathbf{A}^k\mathbf{v} = \lambda^k\mathbf{v}$ | $(n, n) \to (\lambda_i, \mathbf{v}_i)$ | $O(n^3)$ | Signaux qui explosent ou disparaissent, courbure |
