<!--en:5a7d784a-->
# Algèbre linéaire

<!--en:0c6eb0f1-->
Chaque réseau de neurones de ce livre est bâti à partir de produits matriciels : une couche linéaire multiplie son entrée par une matrice de poids, l'attention multiplie des requêtes par des clés, et un réseau récurrent multiplie son état caché par la même matrice à chaque pas. Dans la :numref:`sec_linear-algebra`, nous avons calculé ces produits sans nous demander ce qu'une matrice *fait* réellement aux vecteurs sur lesquels elle agit. Ce chapitre facultatif s'empare de cette question géométrique, démonstrations comprises ; rien dans le corps principal du livre n'en dépend, mais percevoir la géométrie à l'œuvre derrière les produits matriciels transforme la lecture de presque tous les modèles de l'ouvrage.

<!--en:11da4ad8-->
Considérons une image Fashion-MNIST de 784 pixels envoyée sur 256 caractéristiques. À quel point deux images sont-elles similaires, quelle part d'information la couche élimine-t-elle, et que se passe-t-il si nous appliquons cinquante fois de suite la même application linéaire ? Comme nous ne pouvons pas dessiner en dimension 784, nos réponses viendront d'une algèbre qui transporte la géométrie plane en toute dimension.

<!--en:cde83739-->
Une matrice compliquée devient limpide dès qu'on l'observe le long des bonnes directions. Vers 1810, Gauss ajusta l'orbite de l'astéroïde Pallas à plus d'observations que d'inconnues au moyen des moindres carrés, un problème que résout notre première section et sur lequel revient la dernière. Dans des axes orthonormés, longueurs et angles se réduisent à des produits scalaires ; le long de ses vecteurs propres, une matrice carrée dilate chaque direction d'un simple facteur scalaire ; et dans un couple de bases singulières, *n'importe quelle* matrice se décompose en étirements indépendants. Ces idées expliquent pourquoi l'attention divise les scores par $\sqrt{d}$ (:numref:`sec_attention-scoring-functions`), dans quelles conditions les gradients récurrents explosent (:numref:`sec_bptt`), et ce qu'un adaptateur de bas rang est capable de représenter.

<!--en:f7f9125b-->
Le chapitre progresse en deux étapes. Dans un premier temps, nous appliquons une matrice une seule fois : la :numref:`sec_mdl-geometry-linear-algebraic-ops` étend les longueurs, les angles et les projections orthogonales (qui fournissent le point le plus proche dans un sous-espace), tandis que la :numref:`sec_mdl-linear-maps` repère quelles directions s'écrasent sur zéro et à quelle condition une application est inversible. Dans un second temps, nous choisissons des coordonnées adaptées à la matrice : vecteurs propres et théorème spectral pour les matrices symétriques (:numref:`sec_mdl-eigendecompositions`), comportements non normaux qui échappent aux seules valeurs propres (:numref:`sec_mdl-spectra-in-practice`), et vecteurs singuliers accompagnés de la troncature optimale de bas rang pour toute forme de matrice (:numref:`sec_mdl-svd-low-rank`). Deux petites matrices nous servent de garde-fous tout au long du chapitre : $\mathbf{A}=\left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$, aux valeurs propres complexes, et le cisaillement $\mathbf{T}=\left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$, dont les vecteurs propres n'engendrent pas le plan.

<!--en:3796f690-->
En première lecture, n'hésitez pas à survoler les déterminants en dimension $n$ ainsi que les développements consacrés aux disques de Gershgorin, à PageRank et aux pseudospectres dans la :numref:`sec_mdl-spectra-in-practice`. Les solveurs spectraux et linéaires numériques sont passés en revue à la :numref:`sec_mdl-linear-algebra-further-reading`.

<!--en:21595c10-->
Algèbre linéaire : géométrie, spectres et structure de bas rang<br>**projections · applications linéaires · décompositions spectrales · stabilité spectrale · décomposition en valeurs singulières**

<!--en:8e674e67-->
::: {.slide title="Pourquoi l'apprentissage profond a besoin d'une algèbre linéaire géométrique"}

<!--en:e02fdbdc-->
[Motivation]{.kicker}

<!--en:499aa373-->
- **Au-delà de la multiplication mécanique :** interpréter géométriquement $\mathbf{X}\mathbf{W}$ révèle ce qu'une couche préserve, écrase ou amplifie dans $\mathbb{R}^d$.

<!--en:fe24de8c-->
- **Intuition en grande dimension :** le produit scalaire étend longueurs, angles et ombres orthogonales aux images de 784 pixels comme aux plongements de dimension 4096.

<!--en:b186d65d-->
- **Choisir des axes naturels :** une matrice devient transparente dans des bases orthonormées de sous-espaces, de vecteurs propres ou de vecteurs singuliers.

<!--en:e9eba208-->
::: {.slide title="Feuille de route en deux étapes : d'une application unique aux axes naturels"}

<!--en:ddfd1d8f-->
[Structure du chapitre]{.kicker}

<!--en:a8f4aa03-->
- **Étape 1 : coordonnées canoniques (§§{sec_mdl-geometry-linear-algebraic-ops}–§{num:sec_mdl-linear-maps}) :** mesurer la similarité, projeter sur des sous-espaces ($\mathbf{P} = \mathbf{Q}\mathbf{Q}^\top$, $\mathbf{A} = \mathbf{Q}\mathbf{R}$) et suivre les dimensions préservées face aux dimensions écrasées ($\operatorname{rank}\mathbf{A} + \dim\ker\mathbf{A} = n$, $\det\mathbf{A}$).

<!--en:39983e36-->
- **Étape 2 : coordonnées adaptées à la matrice (§§{sec_mdl-eigendecompositions}–§{num:sec_mdl-svd-low-rank}) :** diagonaliser des applications carrées itérées ($\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1}$), analyser la méthode de la puissance itérée et la croissance non normale, et factoriser toute matrice $m \times n$ par SVD ($\mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$).

<!--en:632b51b4-->
::: {.slide title="Trois théorèmes phares du chapitre §{num:chap_mdl-linear-algebra}"}

<!--en:2c5478a1-->
[Cœur théorique]{.kicker}

<!--en:af4f3570-->
- **1. Projection orthogonale ($\mathbf{P} = \mathbf{Q}\mathbf{Q}^\top$) :** le point le plus proche dans $S$ laisse un résidu $\mathbf{y} - \mathbf{P}\mathbf{y} \perp S$, ramenant les moindres carrés à un triangle rectangle.

<!--en:5fa31978-->
- **2. Théorème spectral ($\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top$) :** toute matrice symétrique réelle admet des valeurs propres réelles et une base orthonormée de vecteurs propres.

<!--en:824da38e-->
- **3. Eckart–Young–Mirsky ($\mathbf{A}_k$) :** tronquer la SVD au rang $k$ fournit la meilleure approximation de rang $k$ en norme spectrale comme en norme de Frobenius.

<!--en:f71b0cda-->
::: {.slide title="Matrices fil rouge et bancs d'essai empiriques"}

<!--en:05adf916-->
[Fil conducteur pédagogique]{.kicker}

<!--en:3662cffc-->
- **Matrices tests concrètes $2 \times 2$ :** matrice fil rouge $\mathbf{A}$ (valeurs propres complexes $\lambda = 2 \pm i$, $\det = 5$), cisaillement défectif $\mathbf{T}$ ($g = 1 < a = 2$, dérive linéaire) et matrice singulière de rang 1 $\mathbf{B}$.

<!--en:14c9a2bf-->
- **Données réelles de grande dimension :** Fashion-MNIST dans $\mathbb{R}^{784}$ ($92\%$ par hyperplan de la moyenne la plus proche ; cosinus non isotropes) et photo de chat $400 \times 500$ ($9\%$ de stockage par SVD de rang 20 pour $8\%$ d'erreur).

<!--en:15d021a2-->
::: {.slide title="Comment parcourir ce chapitre"}

<!--en:123f19cf-->
[Guide d'étude]{.kicker}

<!--en:8bad973b-->
- **L'essentiel en première lecture :** se concentrer sur les projections orthogonales et la normalisation d'attention en $1/\sqrt{d}$ (§{sec_mdl-geometry-linear-algebraic-ops}), l'espace des colonnes, le noyau et le théorème du rang (§{sec_mdl-linear-maps}), le théorème spectral et la définie positivité (§{sec_mdl-eigendecompositions}), la méthode de la puissance itérée et la croissance transitoire (§{sec_mdl-spectra-in-practice}), ainsi que la SVD complète, LoRA et le conditionnement (§{sec_mdl-svd-low-rank}).

<!--en:17f74952-->
- **Ce qu'on peut survoler en première lecture :** le déterminant axiomatique par permutations en dimension $n$ (§{sec_mdl-linear-maps}), les disques de Gershgorin, PageRank et les $\varepsilon$-pseudospectres (§{sec_mdl-spectra-in-practice}) peuvent être omis sans perdre le fil directeur.

<!--en:fc711756-->
- **Espaces réels et espaces complexes :** on travaille partout dans des espaces vectoriels réels $\mathbb{R}^d$, en n'introduisant les nombres complexes $\mathbb{C}$ que lorsque des matrices réelles telles que les rotations ou $\mathbf{A}$ imposent des valeurs propres complexes.

<!--en:67b05a19-->
- **Réflexe numérique :** chaque section associe théorèmes exacts et réalités de la virgule flottante : pourquoi écrêter les cosinus dans $[-1, 1]$, préférer QR ou la SVD aux équations normales, appeler `solve` plutôt que `inv` et seuiller les très petites valeurs singulières.

<!--en:43c83f81-->
**À suivre (§{sec_mdl-geometry-linear-algebraic-ops} Vecteurs, angles et projections) :** comment le produit scalaire étend les longueurs, les angles, les ombres orthogonales et les hyperplans séparateurs du plan jusqu'à la dimension 784.
